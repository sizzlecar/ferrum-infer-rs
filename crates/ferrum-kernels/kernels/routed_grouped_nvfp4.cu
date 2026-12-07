#include <cuda_bf16.h>
#include <stdint.h>

// Only the architecture-specific module contains block-scaled MMA. A generic
// build keeps the other expert projection kernels usable on older GPUs.
#ifdef FERRUM_HAS_NVFP4_MMA
using bf16 = __nv_bfloat16;
static __device__ __forceinline__ uint32_t word(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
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

#endif
