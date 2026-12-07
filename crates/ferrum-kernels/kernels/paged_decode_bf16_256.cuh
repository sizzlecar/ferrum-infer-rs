// Included in the BF16 namespace of the addressed, 16-token KV layout.
struct EightBf16 {
    uint4 data;

    __device__ __forceinline__ float2 pair(int index) const {
        return __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&data)[index]);
    }
};

__device__ __forceinline__ EightBf16 load_eight_bf16(const CausalScalar* ptr) {
    return {*reinterpret_cast<const uint4*>(ptr)};
}

// One CTA owns a single query head for one sequence. Every sequence keeps its
// own block-address table and may have a different live length or packed row.
extern "C" __global__ void vnext_paged_decode_256_addressed_bf16(
    const CausalScalar* __restrict__ queries,
    const int* __restrict__ control,
    const uint64_t* __restrict__ blocks,
    CausalScalar* __restrict__ output,
    int query_heads, int kv_heads, float scale, uint64_t binding_slot_bytes)
{
    constexpr int dim = 256;
    constexpr int block_tokens = 16;
    const uint64_t binding_offset = blockIdx.z * binding_slot_bytes;
    control = reinterpret_cast<const int*>(
        reinterpret_cast<const char*>(control) + binding_offset);
    blocks = reinterpret_cast<const uint64_t*>(
        reinterpret_cast<const char*>(blocks) + binding_offset);
    const int length = control[3];
    // A standalone launch receives tensor pointers already sliced to its row.
    const int row = binding_slot_bytes ? control[4] : 0;
    const int page_count = (length + block_tokens - 1) / block_tokens;
    if (control[2] != 1 || control[1] != length - 1 || length <= 0 ||
        page_count > control[0]) return;

    const int head = blockIdx.x;
    const int kv_head = head / (query_heads / kv_heads);
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const long long output_row = ((long long)row * query_heads + head) * dim;
    const CausalScalar* query = queries + output_row;
    extern __shared__ float scores[];
    __shared__ float max_score, inverse_sum;

    // Each half warp covers the sixteen time slots of one K page. A lane
    // reads eight adjacent BF16 channels per load and joins its other half-dot.
    float local_max = -CUDART_INF_F;
    for (int page = warp; page < page_count; page += blockDim.x / 32) {
        const auto* key = reinterpret_cast<const CausalScalar*>(blocks[page])
            + kv_head * dim * block_tokens;
        const int token = lane % block_tokens;
        float dot = 0.0f;
#pragma unroll
        for (int chunk = lane / block_tokens; chunk < dim / 8; chunk += 2) {
            const EightBf16 k = load_eight_bf16(key + (chunk * block_tokens + token) * 8);
            const EightBf16 q = load_eight_bf16(query + chunk * 8);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 x = k.pair(i), y = q.pair(i);
                dot = fmaf(x.x, y.x, dot);
                dot = fmaf(x.y, y.y, dot);
            }
        }
        const int position = page * block_tokens + token;
        dot = (dot + __shfl_xor_sync(0xffffffff, dot, 16)) * scale;
        if (lane < block_tokens && position < length) {
            scores[position] = dot;
            local_max = fmaxf(local_max, dot);
        }
    }
    const float maximum = block_reduce_max(local_max);
    if (threadIdx.x == 0) max_score = maximum;
    __syncthreads();
    float partial_sum = 0.0f;
    for (int pos = threadIdx.x; pos < page_count * block_tokens; pos += blockDim.x) {
        const float weight = pos < length ? expf(scores[pos] - max_score) : 0.0f;
        scores[pos] = weight;
        partial_sum += weight;
    }
    const float total = block_reduce_sum(partial_sum);
    if (threadIdx.x == 0) inverse_sum = 1.0f / total;
    __syncthreads();

    // For V, two neighboring lanes read the sixteen time slots of one
    // channel. Exclude invalid tail values even when a recycled slot holds NaN.
    for (int channel = warp * 16 + lane / 2; channel < dim; channel += blockDim.x / 2) {
        float weighted = 0.0f;
        for (int page = 0; page < page_count; ++page) {
            const auto* values = reinterpret_cast<const CausalScalar*>(blocks[page])
                + (kv_heads + kv_head) * dim * block_tokens;
            const int first = (lane % 2) * 8;
            const EightBf16 v = load_eight_bf16(values + channel * block_tokens + first);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 value = v.pair(i);
                const int pos = page * block_tokens + first + i * 2;
                if (pos < length) weighted = fmaf(value.x, scores[pos], weighted);
                if (pos + 1 < length) weighted = fmaf(value.y, scores[pos + 1], weighted);
            }
        }
        weighted += __shfl_xor_sync(0xffffffff, weighted, 1);
        if (lane % 2 == 0) output[output_row + channel] = causal_round(weighted * inverse_sum);
    }
}
