// Round a BF16 activation row to MX E4M3/UE8M0 group32, then expand it
// for GEMM against the same weight values materialized as BF16.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ int mxfp8_exponent(float x) {
    float maximum = fabsf(x);
    for (int delta = 16; delta > 0; delta /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, delta));
    int exponent = 0;
    if (maximum > 0.f) {
        int e;
        const float fraction = frexpf(maximum, &e);
        // 448 = 0.875 * 2^9. This implements ceil(log2(amax / 448))
        // exactly at the representable E8M0 powers, including an all-zero group.
        exponent = max(-127, min(127, e - (fraction <= 0.875f ? 9 : 8)));
    }
    return exponent;
}

extern "C" __global__ void mxfp8_round_group32(const __nv_bfloat16* input,
                                               __nv_bfloat16* output,
                                               uint64_t elements) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    // Both the row width and the block size are warp multiples.
    if (i >= elements) return;
    const float x = __bfloat162float(input[i]);
    const int exponent = mxfp8_exponent(x);
    const __nv_fp8_e4m3 q(ldexpf(x, -exponent));
    output[i] = __float2bfloat16_rn(ldexpf((float)q, exponent));
}


__device__ __forceinline__ uint64_t mxfp8_scale_address(uint64_t row, uint64_t group, int groups) {
    const uint64_t tile = row / 128 * (groups / 4) + group / 4;
    return tile * 512 + (row % 32) * 16 + (row % 128 / 32) * 4 + group % 4;
}

// cuBLASLt TN block-scaled matrices take row-major FP8 values and 128x4
// swizzled UE8M0 scale tiles. Rows outside the activation matrix are padding.
extern "C" __global__ void mxfp8_pack_group32(const __nv_bfloat16* input,
                                              uint8_t* values, uint8_t* scales,
                                              int rows, int width) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int groups = width / 32;
    const uint64_t pad = (uint64_t)((128 - rows % 128) % 128) * groups;
    for (uint64_t p = i; p < pad; p += (uint64_t)blockDim.x * gridDim.x)
        scales[mxfp8_scale_address(rows + p / groups, p % groups, groups)] = 127;
    if (i >= (uint64_t)rows * width) return;
    const float x = __bfloat162float(input[i]);
    const int exponent = mxfp8_exponent(x);
    values[i] = __nv_fp8_e4m3(ldexpf(x, -exponent)).__x;
    if ((threadIdx.x & 31) == 0) {
        const uint64_t row = i / width, group = (i % width) / 32;
        scales[mxfp8_scale_address(row, group, groups)]
            = (uint8_t)(exponent + 127);
    }
}

// Preserve group-scaled execution for admitted matrices when Lt has no
// workspace-free algorithm for a particular token count.
extern "C" __global__ void mxfp8_project_group32(const uint8_t* weight, const uint8_t* ws,
        const uint8_t* input, const uint8_t* xs, __nv_bfloat16* output,
        int rows, int outputs, int width, int stride) {
    const uint64_t idx = (uint64_t)blockIdx.x * 8 + threadIdx.x / 32;
    if (idx >= (uint64_t)rows * outputs) return;
    const int lane = threadIdx.x & 31;
    const int row = idx / outputs, col = idx % outputs, groups = width / 32;
    float sum = 0.f;
    for (int g = 0; g < groups; ++g) {
        const int i = g * 32 + lane;
        __nv_fp8_e4m3 w, x;
        w.__x = weight[(uint64_t)col * width + i];
        x.__x = input[(uint64_t)row * width + i];
        const float a = ldexpf((float)w, (int)ws[mxfp8_scale_address(col, g, groups)] - 127);
        const float b = ldexpf((float)x, (int)xs[mxfp8_scale_address(row, g, groups)] - 127);
        sum = fmaf(a, b, sum);
    }
    for (int delta = 16; delta; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) output[(uint64_t)row * stride + col] = __float2bfloat16_rn(sum);
}
