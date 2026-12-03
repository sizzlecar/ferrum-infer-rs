#include "abi.h"
#include <cuda_runtime.h>

namespace {
constexpr unsigned threads = 256;
constexpr unsigned register_width = 5120;

__device__ __forceinline__ float decode(uint16_t input) {
    return __uint_as_float(uint32_t(input) << 16);
}

__device__ __forceinline__ uint16_t round_bf16(float value) {
    const uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffU) > 0x7f800000U)
        return uint16_t((bits >> 16) | 0x0040U);
    return uint16_t((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

// Keep the same lane order and binary tree as the CUDA full-F32 LayerNorm.
__device__ __forceinline__ float row_sum(float partial, float* sums) {
    const unsigned lane = threadIdx.x;
    sums[lane] = partial;
    __syncthreads();
    for (unsigned stride = threads / 2; stride; stride /= 2) {
        if (lane < stride) sums[lane] = __fadd_rn(sums[lane], sums[lane + stride]);
        __syncthreads();
    }
    return sums[0];
}

__device__ __forceinline__ float apply_affine(float centered, float inverse, float scale, float bias) {
    return __fadd_rn(__fmul_rn(__fmul_rn(centered, inverse), scale), bias);
}

template <unsigned width>
__device__ void fixed_row(const uint16_t* input, const float* scale, const float* bias,
                          uint16_t* output, float epsilon, float* sums) {
    static_assert(width % threads == 0);
    float values[width / threads];
    float partial = 0.0f;
    #pragma unroll
    for (unsigned i = 0; i < width / threads; ++i) {
        values[i] = decode(input[threadIdx.x + i * threads]);
        partial = __fadd_rn(partial, values[i]);
    }
    const float mean = __fdiv_rn(row_sum(partial, sums), float(width));
    // All lanes must read the old total before reusing the reduction buffer.
    __syncthreads();
    partial = 0.0f;
    #pragma unroll
    for (unsigned i = 0; i < width / threads; ++i) {
        values[i] = __fsub_rn(values[i], mean);
        partial = __fadd_rn(partial, __fmul_rn(values[i], values[i]));
    }
    const float variance = __fdiv_rn(row_sum(partial, sums), float(width));
    const float inverse = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(variance, epsilon)));
    #pragma unroll
    for (unsigned i = 0; i < width / threads; ++i) {
        const unsigned c = threadIdx.x + i * threads;
        output[c] = round_bf16(apply_affine(values[i], inverse, scale[c], bias[c]));
    }
}

__device__ void variable_row(const uint16_t* input, const float* scale, const float* bias,
                             uint16_t* output, unsigned width, float epsilon, float* sums) {
    float partial = 0.0f;
    for (unsigned c = threadIdx.x; c < width; c += threads)
        partial = __fadd_rn(partial, decode(input[c]));
    const float mean = __fdiv_rn(row_sum(partial, sums), float(width));
    __syncthreads();
    partial = 0.0f;
    for (unsigned c = threadIdx.x; c < width; c += threads) {
        const float d = __fsub_rn(decode(input[c]), mean);
        partial = __fadd_rn(partial, __fmul_rn(d, d));
    }
    const float variance = __fdiv_rn(row_sum(partial, sums), float(width));
    const float inverse = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(variance, epsilon)));
    for (unsigned c = threadIdx.x; c < width; c += threads) {
        const float d = __fsub_rn(decode(input[c]), mean);
        output[c] = round_bf16(apply_affine(d, inverse, scale[c], bias[c]));
    }
}

bool valid_span(const FerrumLayerNormF32AffineBf16IoSpanV1& s, uint64_t bytes) {
    return s.address != 0 && s.address % 16 == 0 && s.bytes == bytes &&
           bytes <= UINT64_MAX - s.address;
}

bool overlap(const FerrumLayerNormF32AffineBf16IoSpanV1& a,
             const FerrumLayerNormF32AffineBf16IoSpanV1& b) {
    return a.address < b.address + b.bytes && b.address < a.address + a.bytes;
}
}  // namespace

extern "C" __global__ void ferrum_vnext_layer_norm_f32_affine_bf16_io(
    const uint16_t* input, const float* scale, const float* bias, uint16_t* output,
    uint64_t rows, unsigned width, float epsilon) {
    __shared__ float sums[threads];
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t offset = row * width;
        if (width == register_width) {
            fixed_row<register_width>(input + offset, scale, bias, output + offset, epsilon, sums);
        } else {
            variable_row(input + offset, scale, bias, output + offset, width, epsilon, sums);
        }
        __syncthreads();
    }
}

extern "C" __attribute__((visibility("default"))) int
ferrum_layer_norm_f32_affine_bf16_io_launch(const FerrumLayerNormF32AffineBf16IoRequestV1* r,
                                          const FerrumLayerNormF32AffineBf16IoBindingsV1* b,
                                          void* stream) noexcept {
    if (!r || !b || r->abi != 1 || r->size != sizeof(*r) || r->reserved != 0 ||
        !r->rows || !r->width || r->width > (1U << 24) ||
        !(r->epsilon >= 1e-12f && r->epsilon <= 1.0f) ||
        r->rows > uint64_t(INT64_MAX) / (r->width * sizeof(uint16_t))) return -1;
    const uint64_t matrix_bytes = r->rows * r->width * sizeof(uint16_t);
    const uint64_t affine_bytes = r->width * sizeof(float);
    if (!valid_span(b->input, matrix_bytes) || !valid_span(b->output, matrix_bytes) ||
        !valid_span(b->scale, affine_bytes) || !valid_span(b->bias, affine_bytes) ||
        overlap(b->output, b->input) || overlap(b->output, b->scale) || overlap(b->output, b->bias))
        return -2;
    const unsigned blocks = unsigned(r->rows < 65535 ? r->rows : 65535);
    ferrum_vnext_layer_norm_f32_affine_bf16_io<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint16_t*>(b->input.address), reinterpret_cast<const float*>(b->scale.address),
        reinterpret_cast<const float*>(b->bias.address), reinterpret_cast<uint16_t*>(b->output.address),
        r->rows, unsigned(r->width), r->epsilon);
    return int(cudaGetLastError());
}
