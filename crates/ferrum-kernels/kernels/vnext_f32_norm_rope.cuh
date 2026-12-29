// Independent precise F32 operations; the BF16 kernels retain their old ABI.
#pragma once

// For D=64 the 256-lane tree adds zero at strides 128 and 64.
// Keep its (0,32)..(31,63) pairs and the same 16,8,4,2,1 reduction.
// Each warp owns an entire head, including any unrotated suffix.
__device__ __forceinline__ void ferrum_unit_head_rms_partial_rope_64(
    const float* input, const float* cosine, const float* sine, float* output,
    uint64_t groups, uint64_t columns, uint32_t rotary, float epsilon) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warps = blockDim.x >> 5;
    for (uint64_t group = uint64_t(blockIdx.x) * warps + (threadIdx.x >> 5);
         group < groups; group += uint64_t(gridDim.x) * warps) {
        const uint64_t start = group * 64;
        const float a = input[start + lane];
        const float b = input[start + lane + 32];
        float sum = __fadd_rn(__fmul_rn(a, a), __fmul_rn(b, b));
        #pragma unroll
        for (unsigned d = 16; d; d >>= 1) {
            const float other = __shfl_down_sync(0xffffffff, sum, d);
            if (lane < d) sum = __fadd_rn(sum, other);
        }
        float inverse = 0;
        if (lane == 0) {
            const float mean = __fdiv_rn(sum, 64.0f);
            inverse = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, epsilon)));
        }
        inverse = __shfl_sync(0xffffffff, inverse, 0);
        const uint64_t row = (start / columns) * rotary;
        #pragma unroll
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t col = lane + 32 * half;
            float value = __fmul_rn(half == 0 ? a : b, inverse);
            if (col < rotary) {
                const bool negate = col < rotary / 2;
                const uint32_t other = negate ? col + rotary / 2 : col - rotary / 2;
                const float partner = __fmul_rn(input[start + other], inverse);
                value = __fadd_rn(__fmul_rn(value, cosine[row + col]),
                                  __fmul_rn(negate ? -partner : partner, sine[row + col]));
            }
            output[start + col] = value;
        }
    }
}

extern "C" __global__ void ferrum_vnext_unit_head_rms_partial_rope_f32(
    const float* input,const float* cosine,const float* sine,float* output,
    uint64_t groups,uint64_t columns,uint32_t width,uint32_t rotary,float epsilon){
    if (width == 64) {
        ferrum_unit_head_rms_partial_rope_64(
            input, cosine, sine, output, groups, columns, rotary, epsilon);
        return;
    }
    __shared__ float sums[256];__shared__ float inverse;
    const unsigned lane=threadIdx.x;
    for(uint64_t group=blockIdx.x;group<groups;group+=gridDim.x){
        const uint64_t start=group*width;float sum=0.0f;
        for(uint32_t c=lane;c<width;c+=256){const float x=input[start+c];sum=__fadd_rn(sum,__fmul_rn(x,x));}
        sums[lane]=sum;__syncthreads();
        for(unsigned stride=128;stride!=0;stride/=2){if(lane<stride)sums[lane]=__fadd_rn(sums[lane],sums[lane+stride]);__syncthreads();}
        if(lane==0){const float mean=__fdiv_rn(sums[0],static_cast<float>(width));inverse=__fdiv_rn(1.0f,__fsqrt_rn(__fadd_rn(mean,epsilon)));}
        __syncthreads();
        for(uint32_t c=lane;c<width;c+=256){
            const float normalized=__fmul_rn(input[start+c],inverse);
            if(c<rotary){
                const uint64_t frequency=(start/columns)*rotary+c;
                const float partner=c<rotary/2?-__fmul_rn(input[start+c+rotary/2],inverse):__fmul_rn(input[start+c-rotary/2],inverse);
                output[start+c]=__fadd_rn(__fmul_rn(normalized,cosine[frequency]),__fmul_rn(partner,sine[frequency]));
            }else output[start+c]=normalized;
        }
        __syncthreads();
    }
}
extern "C" __global__ void ferrum_vnext_head_rms_norm_f32(
    const float* input,const float* gamma,float* output,uint64_t groups,uint32_t width,float epsilon){
    __shared__ float sums[256];__shared__ float inverse;
    const unsigned lane=threadIdx.x;
    for(uint64_t group=blockIdx.x;group<groups;group+=gridDim.x){
        const uint64_t start=group*width;float sum=0.0f;
        for(uint32_t c=lane;c<width;c+=256){const float x=input[start+c];sum=__fadd_rn(sum,__fmul_rn(x,x));}
        sums[lane]=sum;__syncthreads();
        for(unsigned stride=128;stride!=0;stride/=2){if(lane<stride)sums[lane]=__fadd_rn(sums[lane],sums[lane+stride]);__syncthreads();}
        if(lane==0){const float mean=__fdiv_rn(sums[0],static_cast<float>(width));inverse=__fdiv_rn(1.0f,__fsqrt_rn(__fadd_rn(mean,epsilon)));}
        __syncthreads();
        for(uint32_t c=lane;c<width;c+=256)output[start+c]=__fmul_rn(__fmul_rn(input[start+c],inverse),gamma[c]);
        __syncthreads();
    }
}
extern "C" __global__ void ferrum_vnext_half_split_rope_f32(
    const float* input,const float* cosine,const float* sine,float* output,uint64_t elements,uint64_t columns,uint64_t head_dim){
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<elements;i+=stride){
        const uint64_t local=i%columns%head_dim;
        const uint64_t frequency=(i/columns)*head_dim+local;
        const float partner=local<head_dim/2?-input[i+head_dim/2]:input[i-head_dim/2];
        const float p=__fmul_rn(input[i],cosine[frequency]);
        const float q=__fmul_rn(partner,sine[frequency]);
        output[i]=__fadd_rn(p,q);
    }
}

// Adjacent BF16 pairs use one supplied F32 row per axis coordinate.
// One block walks a whole token row; the compact table is common to all heads.
template <typename Index, bool wan128>
__device__ __forceinline__ void ferrum_axial_adjacent_rope_rows(
    const uint16_t* input, const float* table, uint16_t* output,
    Index rows, Index columns, Index frames, Index height, Index width,
    Index head_dim, Index temporal_pairs, Index vertical_pairs) {
    for (Index row = blockIdx.x; row < rows; row += gridDim.x) {
        const Index line = row / width;
        const Index x = row % width;
        const Index y = line % height;
        const Index t = wan128 ? line / height : (line / height) % frames;
        for (Index column = threadIdx.x; column < columns / 2; column += blockDim.x) {
            const Index pair = wan128 ? column % 64 : column % (head_dim / 2);
            const Index axis = pair < temporal_pairs ? t
                             : pair < temporal_pairs + vertical_pairs ? y : x;
            const Index frequency = axis * head_dim + 2 * pair;
            const uint64_t start = uint64_t(row) * columns + 2 * column;
            const float a = ferrum_bf16_decode(input[start]);
            const float b = ferrum_bf16_decode(input[start + 1]);
            const float c = table[frequency];
            const float s = table[frequency + 1];
            output[start] = ferrum_bf16_rne(__fmaf_rn(a, c, -__fmul_rn(b, s)));
            output[start + 1] = ferrum_bf16_rne(__fmaf_rn(b, c, __fmul_rn(a, s)));
        }
    }
}

extern "C" __global__ void ferrum_vnext_axial_adjacent_rope_bf16(
    const uint16_t* input, const float* table, uint16_t* output,
    uint64_t rows, uint64_t columns, uint64_t frames, uint64_t height, uint64_t width,
    uint64_t head_dim, uint64_t temporal_pairs, uint64_t vertical_pairs) {
    ferrum_axial_adjacent_rope_rows<uint64_t, false>(input, table, output,
        rows, columns, frames, height, width, head_dim, temporal_pairs, vertical_pairs);
}

extern "C" __global__ void ferrum_vnext_axial_adjacent_rope_128_bf16(
    const uint16_t* input, const float* table, uint16_t* output,
    uint32_t rows, uint32_t columns, uint32_t height, uint32_t width) {
    ferrum_axial_adjacent_rope_rows<uint32_t, true>(input, table, output,
        rows, columns, 1, height, width, 128, 22, 21);
}
