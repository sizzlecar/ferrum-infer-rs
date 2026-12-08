// Addressed BF16 QSA with a separate four-token-group selection mask per query.
// A decode partition holds 256 physical positions. Prefill uses one CTA per query/head.
__device__ __forceinline__ bool qsa_indexed_visible(int pos, int length, const uint32_t* words) {
  if (pos >= length) return false;
  const int group = pos / 4;
  return group >= length / 4 || (words[group / 32] & (1u << (group % 32)));
}

__device__ __forceinline__ EightBf16 qsa_indexed_load(const CausalScalar* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0) return load_eight_bf16(p);
  EightBf16 value;
  auto* dst = reinterpret_cast<CausalScalar*>(&value.data);
#pragma unroll
  for (int i = 0; i < 8; ++i) dst[i] = p[i];
  return value;
}

extern "C" __global__ void qsa_indexed_paged_256(const CausalScalar* __restrict__ queries,
                                                 const int* control, const uint64_t* blocks,
                                                 const uint32_t* selections, CausalScalar* output,
                                                 float* partials, int query_heads, int kv_heads,
                                                 int mask_words, float scale) {
  constexpr int dim = 256, page_tokens = 16, partition_tokens = 256;
  const int row = blockIdx.y, head = blockIdx.x, part = blockIdx.z;
  const int length = control[1] + row + 1, kv_head = head / (query_heads / kv_heads);
  if (row >= control[2] || length > control[3] || (length + 15) / 16 > control[0] ||
      (length + 127) / 128 > mask_words)
    return;
  const long long origin = ((long long)row * query_heads + head) * dim;
  const int first = gridDim.z > 1 ? part * partition_tokens : 0;
  const int stop = gridDim.z > 1 ? min(first + partition_tokens, length) : length;
  const uint32_t* mask = selections + (long long)row * mask_words;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  extern __shared__ float scores[];
  __shared__ float maximum, total;
  float local_max = -CUDART_INF_F;
  for (int page = first / 16 + warp; page * 16 < stop; page += blockDim.x / 32) {
    const int pos = page * page_tokens + lane % 16;
    const bool selected = qsa_indexed_visible(pos, length, mask);
    const auto* address = reinterpret_cast<const CausalScalar*>(blocks[page]);
    float dot = 0.f;
    if (selected && address) {
#pragma unroll
      for (int c = lane / 16; c < dim / 8; c += 2) {
        const EightBf16 q = qsa_indexed_load(queries + origin + c * 8);
        const EightBf16 k =
            qsa_indexed_load(address + (kv_head * dim / 8 + c) * page_tokens * 8 + (lane % 16) * 8);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 a = q.pair(i), b = k.pair(i);
          dot = fmaf(a.x, b.x, dot);
          dot = fmaf(a.y, b.y, dot);
        }
      }
    }
    dot = (dot + __shfl_xor_sync(~0u, dot, 16)) * scale;
    if (lane < 16 && pos < stop) {
      scores[pos - first] = selected ? dot : -CUDART_INF_F;
      if (selected) local_max = fmaxf(local_max, dot);
    }
  }
  const float block_max = block_reduce_max(local_max);
  if (threadIdx.x == 0) maximum = block_max;
  __syncthreads();
  float weight_sum = 0.f;
  for (int pos = first + threadIdx.x; pos < stop; pos += blockDim.x) {
    const float weight =
        qsa_indexed_visible(pos, length, mask) ? expf(scores[pos - first] - maximum) : 0.f;
    scores[pos - first] = weight;
    weight_sum += weight;
  }
  const float block_sum = block_reduce_sum(weight_sum);
  if (threadIdx.x == 0) total = block_sum;
  __syncthreads();
  const int index = (row * query_heads + head) * gridDim.z + part;
  if (gridDim.z > 1 && threadIdx.x == 0) {
    partials[index * (dim + 2)] = maximum;
    partials[index * (dim + 2) + 1] = total;
  }
  for (int c = warp * 16 + lane / 2; c < dim; c += blockDim.x / 2) {
    float result = 0.f;
    for (int page = first / 16; page * 16 < stop; ++page) {
      const int base = page * 16 + (lane % 2) * 8;
      const auto* address = reinterpret_cast<const CausalScalar*>(blocks[page]);
      if (!address || base >= stop) continue;
      const bool lower = qsa_indexed_visible(base, length, mask);
      const bool upper = qsa_indexed_visible(base + 4, length, mask);
      if (!lower && !upper) continue;
      const auto values =
          qsa_indexed_load(address + ((kv_heads + kv_head) * dim + c) * 16 + (lane % 2) * 8);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (!(i < 2 ? lower : upper)) continue;
        const int pos = base + 2 * i;
        const float2 pair = values.pair(i);
        if (pos < stop) result = fmaf(pair.x, scores[pos - first], result);
        if (pos + 1 < stop) result = fmaf(pair.y, scores[pos + 1 - first], result);
      }
    }
    result += __shfl_xor_sync(~0u, result, 1);
    if ((lane & 1) == 0) {
      if (gridDim.z > 1)
        partials[index * (dim + 2) + 2 + c] = result;
      else
        output[origin + c] = causal_round(result / total);
    }
  }
}

extern "C" __global__ void qsa_indexed_paged_256_merge(const float* partials, CausalScalar* output,
                                                       int partitions) {
  constexpr int width = 256, stride = 258;
  const int row = blockIdx.x, dim = threadIdx.x;
  const float* partial = partials + (long long)row * partitions * stride;
  float maximum = -CUDART_INF_F;
  for (int p = 0; p < partitions; ++p)
    if (partial[p * stride + 1] != 0.f) maximum = fmaxf(maximum, partial[p * stride]);
  float sum = 0.f, output_sum = 0.f;
  for (int p = 0; p < partitions; ++p) {
    const float* stripe = partial + p * stride;
    if (stripe[1] == 0.f) continue;
    const float rescale = expf(stripe[0] - maximum);
    sum = fmaf(stripe[1], rescale, sum);
    output_sum = fmaf(stripe[2 + dim], rescale, output_sum);
  }
  output[(long long)row * width + dim] = causal_round(output_sum / sum);
}
