#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;

// Match eager BF16 storage boundaries between elementwise torch operations.
static __device__ __forceinline__ float rounded(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

static __device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void hc_expand(const bf16* input, bf16* output,
                                     int width, int streams, uint64_t elements) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements)
        output[i] = input[(i / width / streams) * width + i % width];
}

// One block per (token, stream), with weights distinct for each stream.
extern "C" __global__ void hc_norm(const bf16* input, const bf16* weight,
                                   bf16* output, int width, int streams, float epsilon) {
    __shared__ float partial[256];
    const uint64_t start = (uint64_t)blockIdx.x * width;
    const uint64_t weights = (blockIdx.x % streams) * (uint64_t)width;
    float sum = 0.0f;
    for (int64_t i = threadIdx.x; i < width; i += blockDim.x) {
        float x = __bfloat162float(input[start + i]);
        sum += x * x;
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int n = blockDim.x / 2; n > 0; n /= 2) {
        if (threadIdx.x < n) partial[threadIdx.x] += partial[threadIdx.x + n];
        __syncthreads();
    }
    const float inv = rsqrtf(partial[0] / (float)width + epsilon);
    for (int64_t i = threadIdx.x; i < width; i += blockDim.x) {
        const float x = __bfloat162float(input[start + i]) * inv;
        output[start + i] = __float2bfloat16_rn(x * (1.0f + __bfloat162float(weight[weights + i])));
    }
}

extern "C" __global__ void hc_lowrank_silu(bf16* data, int streams, uint64_t count) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float x = rounded(__bfloat162float(data[i]) / (float)streams);
        data[i] = __float2bfloat16_rn(x * sigmoid(x));
    }
}

extern "C" __global__ void hc_mix(const bf16* normalized, const bf16* logits,
                                  bf16* mixed, int width, int streams, uint64_t count) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint64_t row = (i / width) * width * streams;
    float sum = 0.0f;
    for (int s = 0; s < streams; ++s) {
        const uint64_t src = row + (uint64_t)s * width + i % width;
        sum += rounded(__bfloat162float(normalized[src]) * rounded(sigmoid(__bfloat162float(logits[src]))));
    }
    mixed[i] = __float2bfloat16_rn(sum / (float)streams);
}

extern "C" __global__ void hc_injection_gate(bf16* gates, int streams, uint64_t count) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float logit = rounded(__bfloat162float(gates[i]) / (float)streams);
        gates[i] = __float2bfloat16_rn(2.0f * rounded(sigmoid(logit)));
    }
}

extern "C" __global__ void hc_apply(const bf16* residual, const bf16* block,
                                    const bf16* gates, bf16* output,
                                    int width, int streams, uint64_t count) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint64_t token = i / width / streams;
    const float update = __bfloat162float(block[token * width + i % width]);
    const float gate = __bfloat162float(gates[i / width]);
    output[i] = __float2bfloat16_rn(__bfloat162float(residual[i]) + rounded(update * gate));
}
