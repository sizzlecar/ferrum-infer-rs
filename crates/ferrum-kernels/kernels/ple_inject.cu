#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;
static __device__ __forceinline__ float read_bf16(bf16 x) { return __bfloat162float(x); }
static __device__ __forceinline__ float rn_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// All callers use 256 threads per block. Each call returns a block-wide sum.
static __device__ float block_sum(float x, float* shared) {
    shared[threadIdx.x] = x;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
        __syncthreads();
    }
    const float y = shared[0];
    __syncthreads();
    return y;
}

// One block per (token,stream). key_gated is the projected key on entry and
// the unnormalized gated value on exit. All weights use HF's 1+weight norm.
extern "C" __global__ void ple_gate(const bf16* streams_in, bf16* key_gated,
                                    const bf16* value, const bf16* norm_key,
                                    const bf16* norm_query, const bf16* norm_conv,
                                    bf16* normalized, int width, int streams, float eps) {
    __shared__ float shared[256];
    const uint64_t base = (uint64_t)blockIdx.x * width;
    const uint64_t coeff = (uint64_t)(blockIdx.x % streams) * width;
    const uint64_t val = (uint64_t)(blockIdx.x / streams) * width;
    float kk = 0, qq = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float k = read_bf16(key_gated[base+i]), q = read_bf16(streams_in[base+i]);
        kk += k*k;
        qq += q*q;
    }
    float ki = rsqrtf(block_sum(kk, shared) / width + eps);
    float qi = rsqrtf(block_sum(qq, shared) / width + eps);
    float dot = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float k = rn_bf16(read_bf16(key_gated[base+i]) * ki * (1.f + read_bf16(norm_key[coeff+i])));
        float q = rn_bf16(read_bf16(streams_in[base+i]) * qi * (1.f + read_bf16(norm_query[coeff+i])));
        dot += rn_bf16(k*q);
    }
    const float score = rn_bf16(rn_bf16(block_sum(dot,shared)) / sqrtf((float)width));
    const float magnitude = rn_bf16(sqrtf(fmaxf(fabsf(score), rn_bf16(1e-6f))));
    const float gate = rn_bf16(1.f / (1.f + expf(-(score == 0.f ? 0.f : copysignf(magnitude,score)))));
    float vv = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float v = rn_bf16(gate * read_bf16(value[val+i]));
        key_gated[base+i] = __float2bfloat16_rn(v);
        vv += v*v;
    }
    float vi = rsqrtf(block_sum(vv,shared) / width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float v = read_bf16(key_gated[base+i]) * vi * (1.f + read_bf16(norm_conv[coeff+i]));
        normalized[base+i] = __float2bfloat16_rn(v);
    }
}

// State is channel-major, oldest value first. Only this sequence's previous
// history and its current normalized rows participate in the convolution.
extern "C" __global__ void ple_convolve(const bf16* residual, const bf16* gated,
                                        const bf16* normalized, const bf16* weight,
                                        const bf16* state, bf16* output, int hyper,
                                        int taps, int dilation, int history, uint64_t count) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint64_t c = i % hyper;
    const int64_t row = i / hyper;
    float sum = 0;
    for (int k = 0; k < taps; k++) {
        const int64_t t = row - history + k * (int64_t)dilation;
        bf16 x = t < 0 ? state[c*history + (history+t)] : normalized[(uint64_t)t*hyper + c];
        sum += read_bf16(x) * read_bf16(weight[c*taps+k]);
    }
    sum = rn_bf16(sum);
    const float activation = rn_bf16(sum / (1.f + expf(-sum)));
    const float update = rn_bf16(activation + read_bf16(gated[i]));
    output[i] = __float2bfloat16_rn(read_bf16(residual[i]) + update);
}

// A lane owns a whole channel, so advancing a partial history in place is safe.
extern "C" __global__ void ple_commit(const bf16* normalized, bf16* state, int hyper,
                                      int history, int rows) {
    const uint64_t c = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= (uint64_t)hyper) return;
    bf16* channel = state + c * history;
    for (int j = 0; j < history; j++) {
        const int64_t position = (int64_t)rows + j - history;
        channel[j] = position < 0 ? channel[history + position] : normalized[(uint64_t)position * hyper+c];
    }
}

// Each row belongs to a different sequence. One lane reads, then advances,
// one channel of that sequence's history. The binding table is renewed per wave.
extern "C" __global__ void ple_decode(const bf16* residual, const bf16* gated,
                                      const bf16* normalized, const bf16* weight,
                                      bf16* const* histories, bf16* output, int hyper,
                                      int taps, int dilation, int history, uint64_t count) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint64_t c = i % hyper;
    bf16* channel = histories[i / hyper] + c * history;
    const bf16 current = normalized[i];
    float sum = 0;
    for (int k = 0; k < taps; ++k) {
        const bf16 x = k == taps - 1 ? current : channel[(uint64_t)k * dilation];
        sum += read_bf16(x) * read_bf16(weight[c * taps + k]);
    }
    sum = rn_bf16(sum);
    const float activation = rn_bf16(sum / (1.f + expf(-sum)));
    const float update = rn_bf16(activation + read_bf16(gated[i]));
    output[i] = __float2bfloat16_rn(read_bf16(residual[i]) + update);
    for (int j = 1; j < history; ++j) channel[j - 1] = channel[j];
    channel[history - 1] = current;
}
