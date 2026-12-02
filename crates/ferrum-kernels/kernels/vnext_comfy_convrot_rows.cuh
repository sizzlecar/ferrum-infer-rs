// Row-wise BF16/INT8 cache coding. All tiles, scales and output extents are
// bounded by the caller's checked geometry; there is no allocation in-kernel.
#pragma once
// All 256 threads enter together, and every stage has a shared-memory fence.
__device__ __forceinline__ float ferrum_comfy_row_rotate256(
    float value, float* left, float* right) {
    const unsigned i = threadIdx.x;
    left[i] = value;
    __syncthreads();
    for (unsigned stride = 1; stride < 256; stride *= 4) {
        const unsigned digit = (i / stride) & 3;
        const unsigned base = i - digit * stride;
        right[i] = __fmul_rn(0.5f, ferrum_comfy_h4(digit, left[base],
            left[base + stride], left[base + 2 * stride], left[base + 3 * stride]));
        __syncthreads();
        float* swap = left; left = right; right = swap;
    }
    const float result = left[i];
    __syncthreads();
    return result;
}
extern "C" __global__ void ferrum_comfy_pack_rows_bf16(
    const uint16_t* input, int8_t* codes, float* scales, uint64_t rows, uint64_t width) {
    __shared__ float left[256], right[256];
    const unsigned i = threadIdx.x;
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        float local_max = 0.0f;
        for (uint64_t col = i; col < width; col += 256) {
            const float v = ferrum_comfy_row_rotate256(
                ferrum_bf16_decode(input[row * width + col]), left, right);
            local_max = fmaxf(local_max, fabsf(v));
        }
        left[i] = local_max;
        __syncthreads();
        for (unsigned stride = 128; stride; stride /= 2) {
            if (i < stride) left[i] = fmaxf(left[i], left[i + stride]);
            __syncthreads();
        }
        const float scale = fmaxf(__fmul_rn(fminf(left[0], ferrum_bf16_decode(0x7f7f)),
            1.0f / 127.0f), 1.0e-30f);
        if (i == 0) scales[row] = scale;
        const float denominator = ferrum_bf16_decode(ferrum_bf16_rne(scale));
        __syncthreads();
        for (uint64_t col = i; col < width; col += 256) {
            const uint64_t index = row * width + col;
            const float v = ferrum_comfy_row_rotate256(ferrum_bf16_decode(input[index]), left, right);
            const float numerator = ferrum_bf16_decode(ferrum_bf16_rne(v));
            const float q = ferrum_bf16_decode(ferrum_bf16_rne(__fdiv_rn(numerator, denominator)));
            codes[index] = static_cast<int8_t>(fminf(127.0f, fmaxf(-128.0f, nearbyintf(q))));
        }
    }
}
extern "C" __global__ void ferrum_comfy_unpack_rows_bf16(
    const int8_t* codes, const float* scales, uint16_t* output, uint64_t rows, uint64_t width) {
    __shared__ float left[256], right[256];
    const uint64_t groups_per_row = width / 256;
    for (uint64_t group = blockIdx.x; group < rows * groups_per_row; group += gridDim.x) {
        const uint64_t index = group * 256 + threadIdx.x;
        const float value = __fmul_rn(float(codes[index]), scales[group / groups_per_row]);
        output[index] = ferrum_bf16_rne(ferrum_comfy_row_rotate256(value, left, right));
    }
}
