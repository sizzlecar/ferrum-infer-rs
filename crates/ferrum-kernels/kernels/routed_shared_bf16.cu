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

static __device__ __forceinline__ int fp4_group_dot(uint2 x, uint2 y) {
        int dot = __dp4a(fp4_quartet(x.x), fp4_quartet(y.x), 0);
        dot = __dp4a(fp4_quartet(x.x >> 16), fp4_quartet(y.x >> 16), dot);
        dot = __dp4a(fp4_quartet(x.y), fp4_quartet(y.y), dot);
        dot = __dp4a(fp4_quartet(x.y >> 16), fp4_quartet(y.y >> 16), dot);
    return dot;
}

// Small batches use the original DP4A dot and reduction order, gathering the
// same group of sixteen columns from the installed native A packets.
template<bool Paired>
static __device__ __forceinline__ float2 fragment_dot(const uint8_t* x_bytes,
        const float* x_scales, const uint32_t* w, const uint8_t* ws,
        uint64_t row, int groups, unsigned lane,
        const uint32_t* up=nullptr, const uint8_t* up_scales=nullptr) {
    float2 sum=make_float2(0.f,0.f);
    const uint64_t tile_base=(row/16)*(groups/4);
    for (int group=lane; group<groups; group+=32) {
        const uint64_t tile=tile_base+group/4;
        const unsigned first_lane=(row%8)*4+(group%2)*2;
        const unsigned reg=(group%4)/2*2+(row%16)/8;
        const uint64_t word=(tile*32+first_lane)*4+reg;
        const uint64_t scale=(tile*16+row%16)*4+group%4;
        const uint2 y=make_uint2(w[word],w[word+4]);
        const uint2 x=load_fp4_group<true>(x_bytes+8*group);
        const float xs=x_scales[group];
        sum.x=fmaf(float(fp4_group_dot(x,y))*.25f,xs*fp8(ws[scale]),sum.x);
        if constexpr (Paired) {
            const uint2 u=make_uint2(up[word],up[word+4]);
            sum.y=fmaf(float(fp4_group_dot(x,u))*.25f,xs*fp8(up_scales[scale]),sum.y);
        }
    }
    return sum;
}

template<bool Aligned>
static __device__ __forceinline__ float fp4_dot(const uint8_t* x_bytes, const uint8_t* w_bytes,
        const float* x_scales, const uint8_t* w_scales, int groups, unsigned lane) {
    float sum = 0.f;
    for (int group=lane; group<groups; group+=32) {
        const uint2 x = load_fp4_group<Aligned>(x_bytes + 8*group);
        const uint2 y = load_fp4_group<Aligned>(w_bytes + 8*group);
        const int dot=fp4_group_dot(x,y);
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
template<bool RawScale>
static __device__ __forceinline__ void quantize_routes(const bf16* input, const int* ids,
                                      const float* global, uint8_t* packed, void* scales,
                                      int width, int routes_per_input, uint64_t elements) {
    uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const unsigned active=__ballot_sync(mask,i<elements);
    if (i>=elements) return;
    uint64_t route=i/width;
    const float x=float(input[(route/routes_per_input)*width+i%width]);
    float amax=fabsf(x);
    for(int d=8;d;d/=2) amax=fmaxf(amax,__shfl_xor_sync(active,amax,d,16));
    const float g=global[ids[route]];
    const __nv_fp8_e4m3 raw(amax/(6.f*g));
    const float block=float(raw)*g;
    unsigned code=quant_fp4(block>0.f ? x/block : 0.f);
    const unsigned hi=__shfl_down_sync(active,code,1,16);
    if (!(i&1)) packed[i/2]=uint8_t(code|(hi<<4));
    if (!(i&15)) {
        if (RawScale) static_cast<uint8_t*>(scales)[i/16]=raw.__x;
        else static_cast<float*>(scales)[i/16]=block;
    }
}

extern "C" __global__ void qmoe_quant(const bf16* input, const int* ids,
        const float* global, uint8_t* packed, float* scales, int width, int routes_per_input,
        uint64_t elements) {
    quantize_routes<false>(input,ids,global,packed,scales,width,routes_per_input,elements);
}

extern "C" __global__ void qmoe_quant_raw(const bf16* input, const int* ids,
        const float* global, uint8_t* packed, uint8_t* scales, int width, int routes_per_input,
        uint64_t elements) {
    quantize_routes<true>(input,ids,global,packed,scales,width,routes_per_input,elements);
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
        // A negative packed format selects one packed input row per token.
        const uint64_t a=(nvfp4<0 ? route/routes_per_input : route)*width;
        const uint8_t* x = packed_input + a/2;
        const float* x_scales = input_scales + a/16;
        const uintptr_t addresses = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(weights);
        if (nvfp4 == 2 || nvfp4 == -2)
            sum=fragment_dot<false>(x,x_scales,static_cast<const uint32_t*>(weight),weight_scales,w/width,width/16,lane).x;
        else if ((addresses & (alignof(uint2) - 1)) == 0)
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

// The two projections use the same token pack. Keep the scalar projection's
// lane order and both BF16 projection boundaries before applying SwiGLU.
extern "C" __global__ void qmoe_gate_up_scalar_swiglu(const int* ids,
        const uint32_t* gate, const uint8_t* gate_scales, const float* gate_global,
        const uint32_t* up, const uint8_t* up_scales, const float* up_global,
        const uint8_t* input, const float* input_scales, bf16* output,
        int width, int out_width, int routes_per_token, uint64_t elements) {
    const uint64_t i=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/32;
    if (i>=elements) return;
    const unsigned lane=threadIdx.x&31;
    const uint64_t route=i/out_width;
    const int expert=ids[route];
    const uint64_t row=uint64_t(expert)*out_width+i%out_width;
    const uint64_t offset=(route/routes_per_token)*width;
    const float2 sums=fragment_dot<true>(input+offset/2,input_scales+offset/16,
        gate,gate_scales,row,width/16,lane,up,up_scales);
    const float g=warp_sum(sums.x*gate_global[expert]);
    const float u=warp_sum(sums.y*up_global[expert]);
    if (lane==0)
        output[i]=__float2bfloat16_rn(rounded(swish(rounded(g)))*rounded(u));
}

// Produce padded 16-route tiles with one expert per tile. Each real route
// keeps its original index, so the pointwise SwiGLU and combine still read
// the original token/top-k layout. The three projections share this directory.
template<int TileSize>
static __device__ __forceinline__ void group_routes(const int* ids, int* owners, int* routes,
                                                    int count, int experts, int tiles) {
    __shared__ int cursors[256];
    __shared__ int next_tile;
    const int tid = threadIdx.x;
    cursors[tid] = 0;
    if (tid == 0) next_tile = 0;
    for (int i = tid; i < tiles; i += blockDim.x) owners[i] = -1;
    for (int i = tid; i < TileSize * tiles; i += blockDim.x) routes[i] = -1;
    __syncthreads();
    for (int r = tid; r < count; r += blockDim.x) atomicAdd(&cursors[ids[r]], 1);
    __syncthreads();
    if (tid < experts) {
        const int n = (cursors[tid] + TileSize-1) / TileSize;
        const int first = atomicAdd(&next_tile, n);
        for (int j = 0; j < n; ++j) owners[first + j] = tid;
        cursors[tid] = TileSize * first;
    }
    __syncthreads();
    for (int r = tid; r < count; r += blockDim.x) routes[atomicAdd(&cursors[ids[r]], 1)] = r;
}

extern "C" __global__ void qmoe_group_routes(const int* ids, int* owners, int* routes,
        int count, int experts, int tiles) {
    group_routes<16>(ids,owners,routes,count,experts,tiles);
}

extern "C" __global__ void qmoe_group_routes8(const int* ids, int* owners, int* routes,
        int count, int experts, int tiles) {
    group_routes<8>(ids,owners,routes,count,experts,tiles);
}

extern "C" __global__ void qmoe_group_routes2(const int* ids, int* owners, int* routes,
        int count, int experts, int tiles) {
    group_routes<2>(ids,owners,routes,count,experts,tiles);
}

static __device__ __forceinline__ float paired_dot(uint2 x,int w0,int w1,int w2,int w3) {
    int d=__dp4a(fp4_quartet(x.x),w0,0);
    d=__dp4a(fp4_quartet(x.x>>16),w1,d);
    d=__dp4a(fp4_quartet(x.y),w2,d);
    d=__dp4a(fp4_quartet(x.y>>16),w3,d);
    return float(d)*.25f;
}

extern "C" __global__ void qmoe_project_pairs(const int* owners,const int* routes,
        const uint8_t* weights,const uint8_t* scales,const float* weight_global,
        const uint8_t* input,const float* input_scales,const float*,bf16* output,
        int width,int out_width) {
    const uint64_t warp=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/32;
    const unsigned lane=threadIdx.x&31;
    const int tile=warp/out_width, column=warp%out_width;
    const int expert=owners[tile];
    if(expert<0) return;
    const int first=routes[tile*2], second=routes[tile*2+1];
    const int groups=width/16;
    const size_t wbase=(size_t(expert)*out_width+column)*groups;
    const size_t abase=size_t(first)*groups;
    const float global=weight_global[expert];
    float a=0.f, b=0.f;
    if(second<0) {
        a=fp4_dot<true>(input+8*abase,weights+8*wbase,input_scales+abase,scales+wbase,groups,lane);
    } else {
        const size_t bbase=size_t(second)*groups;
        for(int g=lane;g<groups;g+=32) {
            const uint2 y=load_fp4_group<true>(weights+8*(wbase+g));
            const int w0=fp4_quartet(y.x), w1=fp4_quartet(y.x>>16);
            const int w2=fp4_quartet(y.y), w3=fp4_quartet(y.y>>16);
            const float scale=fp8(scales[wbase+g]);
            a=fmaf(paired_dot(load_fp4_group<true>(input+8*(abase+g)),w0,w1,w2,w3),
                   input_scales[abase+g]*scale,a);
            b=fmaf(paired_dot(load_fp4_group<true>(input+8*(bbase+g)),w0,w1,w2,w3),
                   input_scales[bbase+g]*scale,b);
        }
    }
    a=warp_sum(a*global);
    b=warp_sum(b*global);
    if(lane==0) {
        output[size_t(first)*out_width+column]=__float2bfloat16_rn(a);
        if(second>=0)output[size_t(second)*out_width+column]=__float2bfloat16_rn(b);
    }
}

static __device__ __forceinline__ int quartet_at(const uint8_t* p) {
    return fp4_quartet(unsigned(p[0]) | (unsigned(p[1]) << 8));
}

// A warp computes 16 routed rows by 8 output channels. Integer MMA exactly
// represents the E2M1 dot within each group, including subnormal half units.
// The FP32 input scale already includes this route's activation global scale.
extern "C" __global__ void qmoe_project_grouped(const int* owners, const int* routes,
        const uint8_t* weight, const uint8_t* weight_scales, const float* weight_global,
        const uint8_t* input, const float* input_scales, bf16* output, int width, int out_width) {
    const unsigned warps = blockDim.x / 32;
    const unsigned stripes = (out_width / 8 + warps - 1) / warps;
    const unsigned tile = blockIdx.x / stripes;
    const int expert = owners[tile];
    const unsigned n = (blockIdx.x % stripes * warps + threadIdx.x / 32) * 8;
    if (expert < 0 || n >= out_width) return;
    const unsigned lane = threadIdx.x & 31, row = lane / 4, part = lane % 4;
    const int r0 = routes[tile*16 + row], r1 = routes[tile*16 + row + 8];
    const int groups = width / 16;
    const size_t a0base = size_t(r0 < 0 ? 0 : r0) * groups;
    const size_t a1base = size_t(r1 < 0 ? 0 : r1) * groups;
    const size_t wbase = (size_t(expert)*out_width + n) * groups;
    const size_t bbase = wbase + row * size_t(groups);
    const size_t scale_base = wbase + 2*part * size_t(groups);
    float c[4] = {};
    for (int g = 0; g < groups; ++g) {
        const int a0 = quartet_at(input + (a0base + g)*8 + part*2);
        const int a1 = quartet_at(input + (a1base + g)*8 + part*2);
        const int b = quartet_at(weight + (bbase + g)*8 + part*2);
        int d[4];
#if __CUDA_ARCH__ >= 800
        asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5}, {%6}, {0,0,0,0};"
            : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
            : "r"(a0), "r"(a1), "r"(b));
#else
        d[0] = d[1] = d[2] = d[3] = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int x0 = __shfl_sync(mask, a0, 4*row+j);
            const int x1 = __shfl_sync(mask, a1, 4*row+j);
            const int y0 = __shfl_sync(mask, b, 8*part+j);
            const int y1 = __shfl_sync(mask, b, 8*part+4+j);
            d[0] = __dp4a(x0,y0,d[0]); d[1] = __dp4a(x0,y1,d[1]);
            d[2] = __dp4a(x1,y0,d[2]); d[3] = __dp4a(x1,y1,d[3]);
        }
#endif
        const float sa0 = input_scales[a0base+g], sa1 = input_scales[a1base+g];
        const float sb0 = fp8(weight_scales[scale_base+g]);
        const float sb1 = fp8(weight_scales[scale_base+groups+g]);
        c[0] = fmaf(.25f*d[0], sa0*sb0, c[0]); c[1] = fmaf(.25f*d[1], sa0*sb1, c[1]);
        c[2] = fmaf(.25f*d[2], sa1*sb0, c[2]); c[3] = fmaf(.25f*d[3], sa1*sb1, c[3]);
    }
    const float scale = weight_global[expert];
    if (r0 >= 0) {
        bf16* y = output + size_t(r0)*out_width + n + 2*part;
        y[0] = __float2bfloat16_rn(c[0]*scale); y[1] = __float2bfloat16_rn(c[1]*scale);
    }
    if (r1 >= 0) {
        bf16* y = output + size_t(r1)*out_width + n + 2*part;
        y[0] = __float2bfloat16_rn(c[2]*scale); y[1] = __float2bfloat16_rn(c[3]*scale);
    }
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
