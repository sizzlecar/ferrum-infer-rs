// Round a BF16 activation row to MX E4M3/UE8M0 group32, then expand it
// for GEMM against the same weight values materialized as BF16.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

extern "C" __global__ void mxfp8_round_group32(const __nv_bfloat16* input,
                                               __nv_bfloat16* output,
                                               uint64_t elements) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    // Both the row width and the block size are warp multiples.
    if (i >= elements) return;
    const float x = __bfloat162float(input[i]);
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
    const __nv_fp8_e4m3 q(ldexpf(x, -exponent));
    output[i] = __float2bfloat16_rn(ldexpf((float)q, exponent));
}
