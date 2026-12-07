// One BF16 activation row, row-major BF16 weights, FP32 accumulation and
// BF16 RNE output. Each lane reads eight elements in one aligned transaction.
// The caller must provide 16-byte aligned X/W and a positive K divisible by 8.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ float2 accumulate_pair(uint32_t x, uint32_t w, float2 sum) {
    // Widen the two BF16 bit patterns independently, including subnormals.
    sum.x = __fmaf_rn(__uint_as_float(x << 16), __uint_as_float(w << 16), sum.x);
    sum.y = __fmaf_rn(__uint_as_float(x & 0xffff0000u),
                      __uint_as_float(w & 0xffff0000u), sum.y);
    return sum;
}

extern "C" __global__ void dense_gemv_bf16_warp(
    const uint4* __restrict__ x, const uint4* __restrict__ w,
    __nv_bfloat16* __restrict__ y, int outputs, int inputs) {
    constexpr int Lanes = 32;
    const int row = blockIdx.x * (blockDim.x / Lanes) + threadIdx.x / Lanes;
    const unsigned mask = __ballot_sync(0xffffffffu, row < outputs);
    if (row >= outputs) return;
    const int lane = threadIdx.x % Lanes;
    const int packs = inputs / 8;
    const uint4* weight_row = w + int64_t(row) * packs;
    float2 a = {}, b = {}, c = {}, d = {};
    for (int i = lane; i < packs; i += Lanes) {
        const uint4 input = x[i];
        const uint4 weight = weight_row[i];
        a = accumulate_pair(input.x, weight.x, a);
        b = accumulate_pair(input.y, weight.y, b);
        c = accumulate_pair(input.z, weight.z, c);
        d = accumulate_pair(input.w, weight.w, d);
    }
    float sum = ((a.x + b.x) + (c.x + d.x)) + ((a.y + b.y) + (c.y + d.y));
    #pragma unroll
    for (int distance = Lanes / 2; distance > 0; distance >>= 1) {
        sum += __shfl_down_sync(mask, sum, distance, Lanes);
    }
    if (lane == 0) y[row] = __float2bfloat16_rn(sum);
}
