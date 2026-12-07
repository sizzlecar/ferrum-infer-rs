#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

// Only the architecture-specific module contains block-scaled MMA. A generic
// build keeps the other expert projection kernels usable on older GPUs.
#ifdef FERRUM_HAS_NVFP4_MMA
#include <cuda_fp8.h>
using bf16 = __nv_bfloat16;
static __device__ __forceinline__ uint32_t word(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

// Two lanes share one E4M3 scale for 16 BF16 activations. Input and packed
// output are vector-aligned by the caller; either lane pair owns a full group.
extern "C" __global__ void qmoe_quant_raw_vector(const bf16* input, const int* ids,
        const float* global, uint32_t* packed, uint8_t* scales, int width,
        int routes_per_input, uint64_t elements) {
    const uint64_t lane = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t offset = lane * 8;
    const unsigned active = __ballot_sync(0xffffffffu, offset < elements);
    if (offset >= elements) return;
    const uint64_t route = offset / width;
    const uint64_t source = (route / routes_per_input) * width + offset % width;
    union alignas(16) Eight { uint4 bits; __nv_bfloat162 pairs[4]; } data;
    data.bits = *reinterpret_cast<const uint4*>(input + source);
    float values[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 pair = __bfloat1622float2(data.pairs[j]);
        values[2*j] = pair.x;
        values[2*j+1] = pair.y;
    }
    float maximum = fabsf(values[0]);
    #pragma unroll
    for (int j = 1; j < 8; ++j) maximum = fmaxf(maximum, fabsf(values[j]));
    maximum = fmaxf(maximum, __shfl_xor_sync(active, maximum, 1));
    const float g = global[ids[route]];
    const __nv_fp8_e4m3 raw(maximum / (6.f * g));
    const float block = float(raw) * g;
    if (!(lane & 1)) scales[offset / 16] = raw.__x;
    if (!(block > 0.f)) {
        packed[lane] = 0;
        return;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float q = __fdiv_rn(values[j], block);
        // quant_fp4 saturates an unordered magnitude and retains its sign.
        values[j] = isnan(q) ? copysignf(INFINITY, q) : q;
    }
    uint32_t codes;
    asm("{ .reg .b8 a,b,c,d;\n"
        "cvt.rn.satfinite.e2m1x2.f32 a,%2,%1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b,%4,%3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 c,%6,%5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 d,%8,%7;\n"
        "mov.b32 %0,{a,b,c,d}; }" : "=r"(codes) :
        "f"(values[0]), "f"(values[1]), "f"(values[2]), "f"(values[3]),
        "f"(values[4]), "f"(values[5]), "f"(values[6]), "f"(values[7]));
    packed[lane] = codes;
}

// Each warp consumes 16 checkpoint rows by up to 8 routes to one expert.
// Native E2M1 pairs and 4 successive group-16 E4M3 scale bytes form one K64
// fragment. Checkpoint weights are A so even a single route uses all M rows.
template<bool Fragments, bool TokenInputs=false>
static __device__ __forceinline__ void project_grouped(const int* owners, const int* routes,
        const uint8_t* weights, const uint8_t* scales, const float* weight_global,
        const uint8_t* input, const uint8_t* input_scales, const float* input_global,
        bf16* output, int width, int out_width, int routes_per_token=1) {
    constexpr int Splits = 4;
    const unsigned warps = blockDim.x / (32*Splits);
    const unsigned split = threadIdx.x / 32 % Splits;
    const unsigned stripes = (out_width / 16 + warps - 1) / warps;
    const unsigned tile = blockIdx.x / stripes;
    const int expert = owners[tile];
    const unsigned m = (blockIdx.x % stripes * warps + threadIdx.x / (32*Splits)) * 16;
    if (expert < 0) return;
    const unsigned lane = threadIdx.x & 31, row = lane / 4, part = lane % 4;
    const int route = routes[tile*8 + row];
    const int slot = route < 0 ? 0 : route;
    const size_t input_row = TokenInputs ? slot/routes_per_token : slot;
    const size_t weight_row = size_t(expert)*out_width + (m < out_width ? m : 0) + row;
    const int groups = width / 16, packed_width = width / 2;
    const uint8_t* a = weights + weight_row*packed_width + part*4 + 32*split;
    const uint8_t* b = input + input_row*packed_width + part*4 + 32*split;
    // With thread-id-a=0, lanes 0 and 1 of each quad provide the scales
    // of rows row and row+8. Lane 0 provides the four B scale bytes.
    const uint8_t* as = scales + (weight_row + 8*(part & 1)) * groups + 4*split;
    const uint8_t* bs = input_scales + input_row * groups + 4*split;
    float c[4] = {};
    for (int k = split; k < width / 64; k+=Splits) {
        uint4 av;
        uint32_t sa;
        if constexpr (Fragments) {
            const size_t tile = ((size_t(expert)*out_width + (m<out_width?m:0))/16)*(width/64) + k;
            av = reinterpret_cast<const uint4*>(weights)[tile*32+lane];
            sa = reinterpret_cast<const uint32_t*>(scales)[tile*16+row+8*(part&1)];
        } else {
            av = make_uint4(word(a),word(a+8*packed_width),word(a+16),word(a+8*packed_width+16));
            sa = word(as);
        }
        const uint32_t b0=word(b), b1=word(b+16), sb=word(bs);
        asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(av.x), "r"(av.y), "r"(av.z), "r"(av.w), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
        a += 32*Splits; b += 32*Splits; as += 4*Splits; bs += 4*Splits;
    }
    __shared__ float4 partial[256];
    partial[threadIdx.x] = make_float4(c[0],c[1],c[2],c[3]);
    __syncthreads();
    if (split) return;
    #pragma unroll
    for (int i=1; i<Splits; ++i) {
        float4 other=partial[threadIdx.x+32*i];
        c[0]+=other.x; c[1]+=other.y; c[2]+=other.z; c[3]+=other.w;
    }
    if (m>=out_width) return;
    const float g = weight_global[expert]*input_global[expert];
    #pragma unroll
    for (int j=0; j<2; ++j) {
        const int dest = routes[tile*8 + 2*part + j];
        if (dest >= 0) {
            bf16* y = output + size_t(dest)*out_width + m + row;
            y[0] = __float2bfloat16_rn(c[j]*g);
            y[8] = __float2bfloat16_rn(c[j+2]*g);
        }
    }
}

extern "C" __global__ void qmoe_nvfp4_grouped(const int* owners, const int* routes,
        const uint8_t* weights, const uint8_t* scales, const float* weight_global,
        const uint8_t* input, const uint8_t* input_scales, const float* input_global,
        bf16* output, int width, int out_width) {
    project_grouped<false>(owners,routes,weights,scales,weight_global,input,input_scales,input_global,output,width,out_width);
}

extern "C" __global__ void qmoe_nvfp4_fragments(const int* owners, const int* routes,
        const uint8_t* weights, const uint8_t* scales, const float* weight_global,
        const uint8_t* input, const uint8_t* input_scales, const float* input_global,
        bf16* output, int width, int out_width) {
    project_grouped<true>(owners,routes,weights,scales,weight_global,input,input_scales,input_global,output,width,out_width);
}

extern "C" __global__ void qmoe_nvfp4_token_fragments(const int* owners, const int* routes,
        const uint8_t* weights, const uint8_t* scales, const float* weight_global,
        const uint8_t* input, const uint8_t* input_scales, const float* input_global,
        bf16* output, int width, int out_width, int routes_per_token) {
    project_grouped<true,true>(owners,routes,weights,scales,weight_global,input,input_scales,
        input_global,output,width,out_width,routes_per_token);
}

static __device__ __forceinline__ void apply_mma(float4& c,uint4 a,uint32_t b0,uint32_t b1,uint32_t sa,uint32_t sb) {
    asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}
// Match the two BF16 GEMM outputs and the BF16 SiLU boundary of qmoe_swiglu.
static __device__ __forceinline__ bf16 activate(float gval, float uval) {
    const float g=float(__float2bfloat16_rn(gval));
    const float u=float(__float2bfloat16_rn(uval));
    const float gact=float(__float2bfloat16_rn(g/(1.0f+expf(-g))));
    return __float2bfloat16_rn(gact*u);
}
// A token activation fragment is shared by both gate and up MMAs. Keep their
// independent calibrated weight factors, then hand just the SwiGLU result to down.
extern "C" __global__ void qmoe_gate_up_token_swiglu(
        const int* owners,const int* routes,
        const uint4* gate,const uint32_t* gate_scales,const float* gate_global,
        const uint4* up,const uint32_t* up_scales,const float* up_global,
        const uint8_t* input,const uint8_t* input_scales,const float* input_global,
        bf16* output,int width,int out_width,int routes_per_token) {
    constexpr unsigned splits=4;
    const unsigned warps=blockDim.x/(32*splits), split=threadIdx.x/32%splits;
    const unsigned stripes=(out_width/16+warps-1)/warps;
    const unsigned tile=blockIdx.x/stripes, m=(blockIdx.x%stripes*warps+threadIdx.x/(32*splits))*16;
    const int expert=owners[tile];
    if(expert<0) return;
    const unsigned lane=threadIdx.x%32,row=lane/4,part=lane%4;
    const int route=routes[tile*8+row];
    const size_t token=(route<0?0:route)/routes_per_token;
    const uint8_t* x=input+token*size_t(width/2)+part*4+32*split;
    const uint8_t* xs=input_scales+token*size_t(width/16)+4*split;
    size_t wt=((size_t(expert)*out_width+(m<out_width?m:0))/16)*(width/64)+split;
    float4 g={},u={};
    for(int col=split;col<width/64;col+=splits) {
        uint32_t x0=*reinterpret_cast<const uint32_t*>(x),x1=*reinterpret_cast<const uint32_t*>(x+16);
        uint32_t sx=*reinterpret_cast<const uint32_t*>(xs);
        size_t a=wt*32+lane,sa=wt*16+row+8*(part%2);
        apply_mma(g,gate[a],x0,x1,gate_scales[sa],sx);
        apply_mma(u,up[a],x0,x1,up_scales[sa],sx);
        x+=32*splits;xs+=4*splits;wt+=splits;
    }
    __shared__ float4 pg[256],pu[256];
    pg[threadIdx.x]=g;pu[threadIdx.x]=u;__syncthreads();
    if(split || m>=out_width)return;
    #pragma unroll
    for(int j=1;j<splits;j++){
        float4 a=pg[threadIdx.x+32*j],b=pu[threadIdx.x+32*j];
        g.x+=a.x;g.y+=a.y;g.z+=a.z;g.w+=a.w;
        u.x+=b.x;u.y+=b.y;u.z+=b.z;u.w+=b.w;
    }
    const float sg=gate_global[expert]*input_global[expert];
    const float su=up_global[expert]*input_global[expert];
    const int a=routes[tile*8+2*part],b=routes[tile*8+2*part+1];
    if(a>=0){bf16* dst=output+size_t(a)*out_width+m+row;dst[0]=activate(g.x*sg,u.x*su);dst[8]=activate(g.z*sg,u.z*su);}
    if(b>=0){bf16* dst=output+size_t(b)*out_width+m+row;dst[0]=activate(g.y*sg,u.y*su);dst[8]=activate(g.w*sg,u.w*su);}
}

#include "routed_grouped_nvfp4_16.cuh"
#endif
