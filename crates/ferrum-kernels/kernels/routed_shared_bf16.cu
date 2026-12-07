// The checkpoint stores E2M1 pairs with the first value in the low nibble,
// and one E4M3 scale for 16 consecutive input columns in each expert row.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>
using bf16 = __nv_bfloat16;
constexpr unsigned mask = 0xffffffffu;

static __device__ __forceinline__ float rounded(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}
static __device__ __forceinline__ float swish(float x) { return x / (1.0f + expf(-x)); }
static __device__ __forceinline__ float fp8(uint8_t bits) {
    __nv_fp8_e4m3 v; v.__x = bits; return float(v);
}
// A signed E2M1 nibble represents 0, .5, 1, 1.5, 2, 3, 4 or 6.
// Expand four nibbles to signed bytes in half units for an exact DP4A dot.
static __device__ __forceinline__ int fp4_quartet(unsigned packed) {
    const unsigned select = packed & 0x7777u;
    const unsigned positive = __byte_perm(0x03020100u, 0x0c080604u, select);
    const unsigned negative = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, select);
    const unsigned signs = __byte_perm(0, 0xffffffffu, (packed >> 1) & 0x4444u);
    return (positive & ~signs) | (negative & signs);
}

template<bool Aligned>
static __device__ __forceinline__ uint2 load_fp4_group(const uint8_t* bytes) {
    if (Aligned)
        return *reinterpret_cast<const uint2*>(bytes);
    // The tensor contract also accepts byte-aligned views. Preserve byte
    // accesses here: nvcc can fold a fixed-size memcpy into an aligned LDG.
    const volatile uint8_t* unaligned = bytes;
    uint2 group = make_uint2(0, 0);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        group.x |= unsigned(unaligned[i]) << (8*i);
        group.y |= unsigned(unaligned[i+4]) << (8*i);
    }
    return group;
}

template<bool Aligned>
static __device__ __forceinline__ float fp4_dot(const uint8_t* x_bytes, const uint8_t* w_bytes,
        const float* x_scales, const uint8_t* w_scales, int groups, unsigned lane) {
    float sum = 0.f;
    for (int group=lane; group<groups; group+=32) {
        const uint2 x = load_fp4_group<Aligned>(x_bytes + 8*group);
        const uint2 y = load_fp4_group<Aligned>(w_bytes + 8*group);
        int dot = __dp4a(fp4_quartet(x.x), fp4_quartet(y.x), 0);
        dot = __dp4a(fp4_quartet(x.x >> 16), fp4_quartet(y.x >> 16), dot);
        dot = __dp4a(fp4_quartet(x.y), fp4_quartet(y.y), dot);
        dot = __dp4a(fp4_quartet(x.y >> 16), fp4_quartet(y.y >> 16), dot);
        // Both arguments were doubled before the integer dot.
        sum = fmaf(float(dot) * .25f, x_scales[group] * fp8(w_scales[group]), sum);
    }
    return sum;
}

static __device__ __noinline__ float unaligned_fp4_dot(const uint8_t* x, const uint8_t* w,
        const float* x_scales, const uint8_t* w_scales, int groups, unsigned lane) {
    return fp4_dot<false>(x, w, x_scales, w_scales, groups, lane);
}
static __device__ __forceinline__ unsigned quant_fp4(float x) {
    const float a = fabsf(x);
    // Round to nearest, ties to the code with an even least-significant bit.
    const unsigned code = a <= .25f ? 0 : a < .75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3 :
                          a <= 2.5f ? 4 : a < 3.5f ? 5 : a <= 5.f ? 6 : 7;
    return code | (signbit(x) ? 8 : 0);
}
static __device__ __forceinline__ float warp_sum(float x) {
    for (int d=16; d; d/=2) x += __shfl_down_sync(mask,x,d);
    return x;
}

// One warp owns each token and overwrites its private router logits after
// each selection. IDs are deterministic for exact ties.
extern "C" __global__ void qmoe_topk(bf16* logits, int* ids, bf16* coeffs,
                                      int experts, int k, int normalize, int tokens) {
    const int lane = threadIdx.x & 31;
    const int row = (uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/32;
    if (row >= tokens) return;
    logits += uint64_t(row)*experts; ids += uint64_t(row)*k; coeffs += uint64_t(row)*k;
    float maximum = -INFINITY;
    bool has_nan = false;
    for (int i=lane; i<experts; i+=32) {
        const float score = float(logits[i]);
        has_nan |= isnan(score);
        maximum = fmaxf(maximum, score);
    }
    for (int d=16; d; d/=2) maximum=fmaxf(maximum,__shfl_xor_sync(mask,maximum,d));
    // Softmax is undefined for a NaN, +infinity, or an all -infinity row.
    // Keep every downstream gather in bounds while propagating the NaN.
    if (__any_sync(mask, has_nan) || !isfinite(maximum)) {
        for (int slot=lane; slot<k; slot+=32) {
            ids[slot] = slot;
            coeffs[slot] = __float2bfloat16_rn(NAN);
        }
        return;
    }
    float denominator=0;
    if (!normalize) {
        for (int i=lane;i<experts;i+=32) denominator+=expf(float(logits[i])-maximum);
        denominator=__shfl_sync(mask,warp_sum(denominator),0);
    }
    // Store the selected logits in BF16 first; those are already BF16 results
    // of the router GEMM. Never round an unnormalized softmax weight to BF16.
    for (int slot=0;slot<k;++slot) {
        float best=-INFINITY; int id=INT_MAX;
        for (int i=lane;i<experts;i+=32) {
            const float v=float(logits[i]);
            if (v>best || (v==best && i<id)) {best=v; id=i;}
        }
        for (int d=16;d;d/=2) {
            float other=__shfl_xor_sync(mask,best,d);
            int index=__shfl_xor_sync(mask,id,d);
            if (other>best || (other==best && index<id)) {best=other; id=index;}
        }
        // NaN marks a consumed expert and loses every comparison, including
        // against unselected experts whose genuine score is -infinity.
        if (lane==0) { ids[slot]=id; coeffs[slot]=__float2bfloat16_rn(best); logits[id]=__float2bfloat16_rn(NAN); }
        if (normalize) denominator+=expf(best-maximum);
        __syncwarp();
    }
    for (int slot=lane;slot<k;slot+=32)
        coeffs[slot]=__float2bfloat16_rn(expf(float(coeffs[slot])-maximum)/denominator);
}

extern "C" __global__ void qmoe_swiglu(const bf16* gate, const bf16* up, bf16* out,
                                        int width, uint64_t row_stride, uint64_t elements) {
    uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=elements) return;
    uint64_t src=(i/width)*row_stride+i%width;
    out[i]=__float2bfloat16_rn(rounded(swish(float(gate[src])))*float(up[src]));
}

// Each 16-lane subgroup quantizes one activation block in the selected
// expert's input scale. Keep the common dequantization factor once per block.
extern "C" __global__ void qmoe_quant(const bf16* input, const int* ids,
                                      const float* global, uint8_t* packed, float* scales,
                                      int width, int routes_per_input, uint64_t elements) {
    uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const unsigned active=__ballot_sync(mask,i<elements);
    if (i>=elements) return;
    uint64_t route=i/width;
    const float x=float(input[(route/routes_per_input)*width+i%width]);
    float amax=fabsf(x);
    for(int d=8;d;d/=2) amax=fmaxf(amax,__shfl_xor_sync(active,amax,d,16));
    const float g=global[ids[route]];
    const float block=float(__nv_fp8_e4m3(amax/(6.f*g)))*g;
    unsigned code=quant_fp4(block>0.f ? x/block : 0.f);
    const unsigned hi=__shfl_down_sync(active,code,1,16);
    if (!(i&1)) packed[i/2]=uint8_t(code|(hi<<4));
    if (!(i&15)) scales[i/16]=block;
}

extern "C" __global__ void qmoe_project(const bf16* input, const int* ids, const void* weight,
     const uint8_t* weight_scales, const float* weight_global, const uint8_t* packed_input,
     const float* input_scales, bf16* output, int nvfp4, int width, int out_width,
     int routes_per_input, uint64_t expert_stride, uint64_t elements) {
    const uint64_t i=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/32;
    if (i>=elements) return;
    const unsigned lane=threadIdx.x&31;
    const uint64_t route=i/out_width;
    const int expert=ids[route];
    const uint64_t w=uint64_t(expert)*expert_stride+(i%out_width)*width;
    float sum=0.f;
    if (nvfp4) {
        const uint8_t* weights=static_cast<const uint8_t*>(weight)+w/2;
        const uint8_t* scales=weight_scales+w/16;
        const uint64_t a=route*width;
        const uint8_t* x = packed_input + a/2;
        const float* x_scales = input_scales + a/16;
        const uintptr_t addresses = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(weights);
        if ((addresses & (alignof(uint2) - 1)) == 0)
            sum = fp4_dot<true>(x, weights, x_scales, scales, width/16, lane);
        else
            sum = unaligned_fp4_dot(x, weights, x_scales, scales, width/16, lane);
        sum*=weight_global[expert];
    } else {
        const bf16* weights=static_cast<const bf16*>(weight)+w;
        const bf16* x=input+(route/routes_per_input)*width;
        for (int c=lane;c<width;c+=32) sum=fmaf(float(x[c]),float(weights[c]),sum);
    }
    sum=warp_sum(sum);
    if (lane==0) output[i]=__float2bfloat16_rn(sum);
}

extern "C" __global__ void qmoe_combine(const bf16* routed, const bf16* coeffs,
        const bf16* shared, const bf16* gate, bf16* out, int k, int width, uint64_t elements) {
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=elements) return;
    const uint64_t row=i/width, column=i%width;
    float sum=0.f;
    for(int j=0;j<k;++j) {
        const uint64_t route=row*k+j;
        sum+=rounded(float(routed[route*width+column])*float(coeffs[route]));
    }
    const float p=rounded(1.f/(1.f+expf(-float(gate[row]))));
    out[i]=__float2bfloat16_rn(rounded(sum)+rounded(float(shared[i])*p));
}
