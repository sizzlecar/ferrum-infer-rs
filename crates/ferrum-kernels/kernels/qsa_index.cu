// BF16 text-only QSA index. One request's ring and compressed cache are
// addressed separately from every other request, including packed prefills.
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
using bf = __nv_bfloat16;
static __device__ float round_bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// All 256 threads must enter. The reference casts the normalized vector and
// the rotary coefficients to BF16 before rotating the two half-split lanes.
static __device__ void norm_rope(float x, const bf* norm, bf* out, int dim, int rope,
                                 int position, float theta, float eps) {
    __shared__ float sums[256];
    __shared__ float v[256];
    int i = threadIdx.x;
    sums[i] = x*x;
    __syncthreads();
    for (int stride=128; stride!=0; stride/=2) {
        if (i<stride) sums[i] += sums[i+stride];
        __syncthreads();
    }
    if (i<dim) v[i] = round_bf(x * rsqrtf(sums[0]/dim+eps) * (1.f+__bfloat162float(norm[i])));
    __syncthreads();
    if (i>=dim) return;
    float y=v[i];
    if (i<rope) {
        int half=rope/2, freq=i%half;
        float angle=position * powf(theta, -2.f*freq/rope);
        float other=i<half ? -v[i+half] : v[i-half];
        y=round_bf(y*round_bf(cosf(angle)))+round_bf(other*round_bf(sinf(angle)));
    }
    out[i]=__float2bfloat16_rn(y);
}

extern "C" __global__ void qsa_index_queries(bf* qk, const bf* norm, int heads, int dim,
                                              int rope, int start, float theta, float eps) {
    int row=blockIdx.x/heads, head=blockIdx.x%heads;
    bf* q=qk+((int64_t)row*(heads+1)+head)*dim;
    float x=threadIdx.x<dim ? __bfloat162float(q[threadIdx.x]) : 0.f;
    norm_rope(x,norm,q,dim,rope,start+row,theta,eps);
}

extern "C" __global__ void qsa_index_compress(const bf* qk, const bf* norm, bf* cache,
                                              int heads, int dim, int ratio, int rope,
                                              int start, float theta, float eps) {
    int group=start/ratio+blockIdx.x, i=threadIdx.x;
    float sum=0.f;
    if (i<dim) for (int j=0; j<ratio; ++j) {
        int pos=group*ratio+j;
        const bf* key=pos<start ? cache+(int64_t)j*dim
                               : qk+((int64_t)(pos-start)*(heads+1)+heads)*dim;
        sum += __bfloat162float(key[i]);
    }
    norm_rope(round_bf(sum/ratio),norm,cache+((int64_t)ratio+group)*dim,dim,rope,
              group*ratio,theta,eps);
}

// Only newly arrived keys in the unfinished group must survive the boundary.
extern "C" __global__ void qsa_index_commit_tail(const bf* qk, bf* cache, int heads, int dim,
                                                 int ratio, int start, int rows) {
    int end=start+rows, group_start=end-end%ratio, pos=max(group_start,start)+blockIdx.x;
    if (pos>=end) return;
    int i=threadIdx.x;
    if (i<dim) cache[(int64_t)(pos%ratio)*dim+i]=qk[((int64_t)(pos-start)*(heads+1)+heads)*dim+i];
}

// One warp per visible group. Rows for which all groups fit need no scores.
extern "C" __global__ void qsa_index_scores(const bf* qk, const bf* cache, float* scores,
                                             int heads, int dim, int ratio, int group_budget,
                                             int stride, int start, int first_row, int scored_rows) {
    int row=first_row+blockIdx.x%scored_rows;
    int group=(blockIdx.x/scored_rows)*(blockDim.x/32)+threadIdx.x/32;
    int complete=(start+row+1)/ratio, lane=threadIdx.x%32;
    if (group>=complete || complete<=group_budget) return;
    const bf* q=qk+(int64_t)row*(heads+1)*dim;
    const bf* key=cache+((int64_t)ratio+group)*dim;
    float score=0;
    for (int h=0;h<heads;++h) {
        float dot=0;
        for (int i=lane;i<dim;i+=32) dot=fmaf(__bfloat162float(q[h*dim+i]),__bfloat162float(key[i]),dot);
        for(int s=16;s!=0;s/=2) dot+=__shfl_down_sync(0xffffffffu,dot,s);
        score+=fmaxf(0.f,dot);
    }
    if (lane==0) scores[(int64_t)row*stride+group]=score*rsqrtf((float)dim);
}

static __device__ uint64_t rank_key(float score, int group) {
    // Nonnegative scores sort by their IEEE bits. Exact ties keep the earlier group.
    return ((uint64_t)__float_as_uint(score)<<32) | (0xffffffffu-(uint32_t)group);
}

// Find the exact kth group by radix selection. Storage is linear in the
// admitted context, with no power-of-two or fixed top-k sorting limit.
extern "C" __global__ void qsa_index_select(const float* scores, uint32_t* mask, int ratio,
                                              int group_budget, int stride, int words, int start) {
    int row=blockIdx.x, t=threadIdx.x, complete=(start+row+1)/ratio;
    const float* row_scores=scores+(int64_t)row*stride;
    __shared__ unsigned histogram[256];
    __shared__ uint64_t prefix;
    __shared__ int kth;
    if (t==0) {prefix=0; kth=group_budget;}
    __syncthreads();
    if (complete>group_budget) {
        uint64_t prefix_mask=0;
        for (int shift=56;shift>=0;shift-=8) {
            histogram[t]=0;
            __syncthreads();
            for(int g=t;g<complete;g+=256){
                uint64_t key=rank_key(row_scores[g],g);
                if ((key & prefix_mask)==prefix) atomicAdd(&histogram[(key>>shift)&255],1u);
            }
            __syncthreads();
            if(t==0) {
                for(int d=255;d>=0;--d){
                    if(kth<=(int)histogram[d]) {prefix |= (uint64_t)d<<shift;break;}
                    kth-=histogram[d];
                }
            }
            prefix_mask |= (uint64_t)255<<shift;
            __syncthreads();
        }
    }
    for(int word=t;word<words;word+=256) {
        uint32_t bits=0;
        for(int j=0;j<32;++j) {
            int g=word*32+j;
            if(g<complete && (complete<=group_budget || rank_key(row_scores[g],g)>=prefix)) bits |= 1u<<j;
        }
        mask[(int64_t)row*words+word]=bits;
    }
}
