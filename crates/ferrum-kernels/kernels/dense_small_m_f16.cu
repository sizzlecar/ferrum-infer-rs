// Experimental dense F16 projections. The ordered_rows kernels below share
// read-only weights across isolated rows in a packed decode wave.
// The original m1/m2 diagnostic has its own half2 layout and reduction order.
//
// W is contiguous [outputs, inputs], X is [Rows, inputs], Y is [Rows, outputs].
// One warp owns an output column. For Rows=2 each loaded weight pair feeds both
// independent F32 dot products. This is not an activation/weight quantizer.
// Preconditions: positive extents, even inputs, 4-byte aligned X/W, disjoint Y,
// and exactly four warps per block. All extents/owners are checked by the caller.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

template <int Rows>
__device__ __forceinline__ void dense_small_m_f16(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y,
    const int outputs,
    const int inputs
) {
    const int lane = threadIdx.x & 31;
    const int output = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (output >= outputs) return;  // Uniform within this warp.

    const int pairs = inputs / 2;
    const __half2* wr = reinterpret_cast<const __half2*>(
        w + static_cast<int64_t>(output) * inputs);
    const __half2* x0 = reinterpret_cast<const __half2*>(x);
    const __half2* x1 = reinterpret_cast<const __half2*>(x + inputs);
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (int pair = lane; pair < pairs; pair += 32) {
        const float2 weight = __half22float2(wr[pair]);
        const float2 input0 = __half22float2(x0[pair]);
        sum0 = __fmaf_rn(weight.x, input0.x, sum0);
        sum0 = __fmaf_rn(weight.y, input0.y, sum0);
        if (Rows == 2) {
            const float2 input1 = __half22float2(x1[pair]);
            sum1 = __fmaf_rn(weight.x, input1.x, sum1);
            sum1 = __fmaf_rn(weight.y, input1.y, sum1);
        }
    }
    // This explicit F32 reduction tree may differ from cuBLAS. The operation's
    // F16 stores are retained; bit equality for arbitrary sums is not promised.
    for (int offset = 16; offset != 0; offset >>= 1) {
        sum0 = __fadd_rn(sum0, __shfl_down_sync(0xffffffffu, sum0, offset));
        if (Rows == 2) {
            sum1 = __fadd_rn(sum1, __shfl_down_sync(0xffffffffu, sum1, offset));
        }
    }
    if (lane == 0) {
        y[output] = __float2half_rn(sum0);
        if (Rows == 2) y[static_cast<int64_t>(outputs) + output] = __float2half_rn(sum1);
    }
}

extern "C" __global__ void dense_small_m_f16_m1(
    const __half* x, const __half* w, __half* y, int outputs, int inputs
) {
    dense_small_m_f16<1>(x, w, y, outputs, inputs);
}

extern "C" __global__ void dense_small_m_f16_m2(
    const __half* x, const __half* w, __half* y, int outputs, int inputs
) {
    dense_small_m_f16<2>(x, w, y, outputs, inputs);
}

// Match the isolated SM120 F16 dot products for the shapes selected by Rust.
// Each half-warp or warp owns one output column. Every lane reads one scalar
// weight once and updates independent F32 accumulators in single-row order.
template <unsigned Width, unsigned Rows>
__device__ __forceinline__ void ordered_rows_f16(
    const __half* x, const __half* w, __half* y, unsigned outputs, unsigned inputs
) {
    static_assert(Width == 16 || Width == 32, "expected a half or full warp");
    static_assert(Rows >= 2 && Rows <= 8, "unsupported decode row count");
    const unsigned column = (blockIdx.x * blockDim.x + threadIdx.x) / Width;
    // The unrolled loop needs complete tiles. Both halves must participate
    // together when using a full shuffle mask with two columns per warp.
    if (inputs % (8 * Width) || outputs % (32 / Width) || column >= outputs) return;
    const unsigned lane = threadIdx.x % Width;
    const __half* weights = w + static_cast<uint64_t>(column) * inputs;
    float sums[Rows] = {};
    for (unsigned base = lane; base < inputs; base += 8 * Width) {
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const unsigned i = base + j * Width;
            const float v = __half2float(weights[i]);
            #pragma unroll
            for (unsigned r = 0; r < Rows; ++r) {
                sums[r] = __fmaf_rn(v, __half2float(x[r * inputs + i]), sums[r]);
            }
        }
    }
    #pragma unroll
    for (unsigned stride = Width / 2; stride; stride >>= 1) {
        #pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            sums[r] = __fadd_rn(sums[r], __shfl_down_sync(0xffffffffu, sums[r], stride, Width));
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            y[r * outputs + column] = __float2half_rn(sums[r]);
        }
    }
}

#define ORDERED_ROWS_F16(W, R)                                                       \
extern "C" __global__ void ordered_rows_f16_##W##_##R(                               \
    const __half* x, const __half* w, __half* y, unsigned outputs, unsigned inputs   \
) { ordered_rows_f16<W, R>(x, w, y, outputs, inputs); }
#define ORDERED_WIDTH(R) ORDERED_ROWS_F16(16, R) ORDERED_ROWS_F16(32, R)
ORDERED_WIDTH(2)
ORDERED_WIDTH(3)
ORDERED_WIDTH(4)
ORDERED_WIDTH(5)
ORDERED_WIDTH(6)
ORDERED_WIDTH(7)
ORDERED_WIDTH(8)
#undef ORDERED_WIDTH
#undef ORDERED_ROWS_F16

// One thread block produces adjacent columns. Each column uses one or two
// teams of four participants. Stage F32 activations once and preserve
// the individual F16 GEMV accumulation and reduction order in each team.
template<unsigned Rows>
__device__ __forceinline__ void interleave(
    const __half* __restrict__ x, float* __restrict__ out, unsigned inputs
) {
    static_assert(Rows == 4 || Rows == 7 || Rows == 8);
    const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= inputs) return;
    #pragma unroll
    for (unsigned row = 0; row < Rows; row += 4) {
        float f[4];
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            f[j] = row + j < Rows ? __half2float(x[(row+j)*inputs+k]) : 0.0f;
        }
        *reinterpret_cast<float4*>(out + row * inputs + k * 4) =
            make_float4(f[0], f[1], f[2], f[3]);
    }
}

template<unsigned Width, unsigned Rows>
__device__ __forceinline__ void projection_tile(
    const float* __restrict__ x, const __half* __restrict__ weights,
    __half* __restrict__ out, unsigned n, unsigned k
) {
    static_assert(Rows == 4 || Rows == 7 || Rows == 8);
    static_assert(Width == 16 || Width == 32);
    constexpr unsigned teams = (Rows + 3) / 4;
    const unsigned team = blockDim.x / teams;
    const unsigned row = (threadIdx.x / team) * 4;
    const unsigned lane = threadIdx.x % Width;
    const unsigned column = (blockIdx.x * team + threadIdx.x % team) / Width;
    if (n % (32 / Width) || k % Width || column >= n) return;
    float sum[4] = {};
    const __half* w = weights + static_cast<uint64_t>(column) * k;
    #pragma unroll 4
    for (unsigned i = lane; i < k; i += Width) {
        const float v = __half2float(w[i]);
        const float4 z = *reinterpret_cast<const float4*>(x + row * k + 4 * i);
        sum[0] = __fmaf_rn(v, z.x, sum[0]);
        sum[1] = __fmaf_rn(v, z.y, sum[1]);
        sum[2] = __fmaf_rn(v, z.z, sum[2]);
        sum[3] = __fmaf_rn(v, z.w, sum[3]);
    }
    #pragma unroll
    for (unsigned d = Width/2; d; d >>= 1) {
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            sum[j] = __fadd_rn(sum[j], __shfl_down_sync(0xffffffffu, sum[j], d, Width));
    }
    if (lane == 0) {
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if (row+j < Rows) out[(row+j) * n + column] = __float2half_rn(sum[j]);
        }
    }
}

#define TILE(W,R) \
extern "C" __global__ void projection_tile_##W##_##R( \
    const float* x, const __half* w, __half* y, unsigned n, unsigned k \
) { projection_tile<W,R>(x, w, y, n, k); }
#define TILES(R) \
extern "C" __global__ void interleave_##R(const __half* x, float* out, unsigned inputs) { \
    interleave<R>(x,out,inputs); } \
TILE(16,R) TILE(32,R)
TILES(4)
TILES(7)
TILES(8)
#undef TILES
#undef TILE
