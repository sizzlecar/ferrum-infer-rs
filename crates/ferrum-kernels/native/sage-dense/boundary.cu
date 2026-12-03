#include "abi.h"
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <initializer_list>
#include <limits>
#include <math_constants.h>
#include <mma.h>

namespace {
namespace wmma = nvcuda::wmma;
using Request = FerrumSageDenseRequestV1;
using Span = FerrumSageDenseSpanV1;
constexpr unsigned D = 128, QB = 128, KB = 64, M = 64, THREADS = 256;

struct Layout {
  uint64_t qblocks, kblocks, q_bytes, k_bytes, v_bytes, q_scale_bytes,
      k_scale_bytes, total;
};

bool layout(const Request *r, Layout &l) {
  if (!r || r->abi != 1 || r->size != sizeof(Request) || r->dimension != D ||
      !r->batches || r->batches > 65535 || !r->heads || r->heads > 65535 ||
      !r->queries || !r->keys || !std::isfinite(r->scale) || r->scale <= 0)
    return false;
  const uint64_t bh = uint64_t(r->batches) * r->heads;
  l.qblocks = (uint64_t(r->queries) + QB - 1) / QB;
  l.kblocks = (uint64_t(r->keys) + KB - 1) / KB;
  // Bound every padded raw or workspace term before multiplication; one
  // invocation must fit a signed device pointer displacement.
  const uint64_t bound = uint64_t(INT64_MAX) / 8;
  if (bh > bound / l.qblocks / QB / D || bh > bound / l.kblocks / KB / D)
    return false;
  l.q_bytes = bh * l.qblocks * QB * D;
  l.k_bytes = bh * l.kblocks * KB * D;
  l.v_bytes = 2 * l.k_bytes;
  l.q_scale_bytes = bh * l.qblocks * sizeof(float);
  l.k_scale_bytes = bh * l.kblocks * sizeof(float);
  l.total =
      l.q_bytes + l.k_bytes + l.v_bytes + l.q_scale_bytes + l.k_scale_bytes;
  return true;
}

bool span(Span s, uint64_t bytes, unsigned alignment) {
  return s.address && !(s.address % alignment) && s.bytes == bytes &&
         bytes <= UINT64_MAX - s.address;
}
bool overlap(Span a, Span b) {
  return a.address < b.address + b.bytes && b.address < a.address + a.bytes;
}

// The frozen Triton PTX uses div.full.f32 for both quantizer divisions.
__device__ __forceinline__ float div_full(float a, float b) {
  float result;
  asm("div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
  return result;
}

__device__ __forceinline__ float warp_max(float v) {
  for (int i = 16; i; i /= 2)
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, i));
  return v;
}
__device__ __forceinline__ float warp_sum(float v) {
  for (int i = 16; i; i /= 2)
    v += __shfl_xor_sync(0xffffffffu, v, i);
  return v;
}

// One scale per [block, D] and head. BF16 B,N,H,D inputs are packed
// consecutively by head. Each block has explicit zero tail storage.
template <unsigned BLOCK, bool PACK_V, bool GROUP_TAIL = false>
__global__ void quantize(const __nv_bfloat16 *input, const __nv_bfloat16 *value,
                         signed char *codes, __half *packed_v, float *scales,
                         unsigned length, unsigned heads, float multiplier,
                         const __nv_bfloat16 *suffix_k = nullptr,
                         const __nv_bfloat16 *suffix_v = nullptr,
                         unsigned suffix_rows = 0) {
  const uint64_t bh = uint64_t(blockIdx.z) * heads + blockIdx.y;
  const unsigned first = blockIdx.x * BLOCK;
  const uint64_t b = blockIdx.z, h = blockIdx.y;
  const unsigned prefix_blocks = (uint64_t(length) + BLOCK - 1) / BLOCK;
  const uint64_t tile =
      GROUP_TAIL ? uint64_t(heads) * prefix_blocks + bh * gridDim.x + blockIdx.x
                 : bh * gridDim.x + blockIdx.x;
  const uint64_t off = tile * BLOCK * D;
  float values[BLOCK * D / THREADS];
  float maximum = 0;
#pragma unroll
  for (unsigned i = 0; i < BLOCK * D / THREADS; ++i) {
    const unsigned j = threadIdx.x + i * THREADS, row = first + j / D;
    const unsigned prefix_remainder = length % BLOCK;
    const bool from_prefix = GROUP_TAIL && row < prefix_remainder;
    const bool valid = GROUP_TAIL
                           ? row < uint64_t(prefix_remainder) + suffix_rows
                           : row < length;
    uint64_t source_row = uint64_t(b) * length + row;
    if constexpr (GROUP_TAIL) {
      source_row = from_prefix ? length - prefix_remainder + row
                               : b * suffix_rows + row - prefix_remainder;
    }
    const auto *k_src = GROUP_TAIL && !from_prefix ? suffix_k : input;
    const auto *v_src = GROUP_TAIL && !from_prefix ? suffix_v : value;
    const uint64_t source = (source_row * heads + h) * D + j % D;
    const float x = valid ? __bfloat162float(k_src[source]) * multiplier : 0.f;
    values[i] = x;
    maximum = fmaxf(maximum, fabsf(x));
    if (PACK_V)
      packed_v[off + j] = valid
                              ? __float2half_rn(__bfloat162float(v_src[source]))
                              : __float2half(0.f);
  }
  __shared__ float partial[THREADS / 32];
  maximum = warp_max(maximum);
  if ((threadIdx.x % 32) == 0)
    partial[threadIdx.x / 32] = maximum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float m = threadIdx.x < THREADS / 32 ? partial[threadIdx.x] : 0.f;
    m = warp_max(m);
    if (!threadIdx.x) {
      partial[0] = div_full(m, 127.f);
      scales[tile] = partial[0];
    }
  }
  __syncthreads();
  const float scale = partial[0];
#pragma unroll
  for (unsigned i = 0; i < BLOCK * D / THREADS; ++i) {
    const float z = scale == 0.f ? 0.f : div_full(values[i], scale);
    codes[off + threadIdx.x + i * THREADS] =
        static_cast<signed char>(__float2int_rz(z + (z >= 0 ? 0.5f : -0.5f)));
  }
}

// Each warp subsequently reads the same K/V block for a different query
// tile. Cooperatively load one packed copy per CTA before the MMA phase.
template <typename T, unsigned STRIDE>
__device__ __forceinline__ void stage_kv(const T *source, T (&tile)[KB][STRIDE]) {
  constexpr unsigned elements = sizeof(uint4) / sizeof(T);
  constexpr unsigned chunks = D / elements;
  static_assert(D % elements == 0 && STRIDE % elements == 0);
#pragma unroll
  for (unsigned i = threadIdx.x; i < KB * chunks; i += THREADS) {
    const unsigned row = i / chunks, column = (i % chunks) * elements;
    *reinterpret_cast<uint4 *>(&tile[row][column]) =
        *reinterpret_cast<const uint4 *>(source + row * D + column);
  }
}

// Sage 1.0.6 noncausal attention: INT8 MMA to INT32, block-scaled FP32
// exp2 softmax, FP16 P/V MMA result per 64 keys, FP32 across key blocks.
// Query quantization granularity (128) is independent of this CTA tile (64).
template <bool GROUPED = false>
__global__ void
attention(const signed char *q, const signed char *k, const __half *v,
          const float *qs, const float *ks, __nv_bfloat16 *out,
          unsigned queries, unsigned heads, unsigned qblocks, unsigned kblocks,
          unsigned full_prefix_blocks = 0, unsigned tail_blocks = 0) {
  const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const uint64_t bh = uint64_t(blockIdx.z) * heads + blockIdx.y;
  const unsigned first = blockIdx.x * M;
  q += (bh * qblocks * QB + first) * D;
  const unsigned group = blockIdx.z;
  const unsigned visible_blocks =
      (GROUPED && group > 0) ? full_prefix_blocks + tail_blocks : kblocks;
  const float qscale = qs[bh * qblocks + first / QB];
  __shared__ __align__(32) union {
    int logits[M][KB];
    __half product[M][D];
  } tile;
  __shared__ __align__(32) __half probability[M][KB];
  __shared__ float maxima[M], denominator[M], alpha[M];
  if (threadIdx.x < M) {
    maxima[threadIdx.x] = -CUDART_INF_F;
    denominator[threadIdx.x] = 1.f;
  }
  // Every adjacent pair of warps owns 16 query rows. Their two disjoint
  // key-column tiles share the same query fragments for every key block.
  constexpr unsigned K_STRIDE = D + 32, V_STRIDE = D + 16;
  __shared__ __align__(32) union {
    signed char key[KB][K_STRIDE];
    __half value[KB][V_STRIDE];
  } staged;
  const unsigned query_row = (warp / 2) * 16;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major>
      query[D / 16];
#pragma unroll
  for (unsigned d = 0; d < D; d += 16)
    wmma::load_matrix_sync(query[d / 16], q + query_row * D + d, D);
  float carry[M * D / THREADS] = {};
  __syncthreads();
  for (unsigned block = 0; block < visible_blocks; block++) {
    uint64_t tile_index = bh * kblocks + block;
    if constexpr (GROUPED) {
      if (group == 0 || block < full_prefix_blocks) {
        tile_index = uint64_t(blockIdx.y) * kblocks + block;
      } else {
        tile_index = uint64_t(heads) * kblocks +
                     (uint64_t(group - 1) * heads + blockIdx.y) * tail_blocks +
                     (block - full_prefix_blocks);
      }
    }

    stage_kv(k + tile_index * KB * D, staged.key);
    __syncthreads();
#pragma unroll
    for (unsigned part = 0; part < KB / 32; ++part) {
      const unsigned col = (warp % 2 + 2 * part) * 16;
      wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc;
      wmma::fill_fragment(acc, 0);
#pragma unroll
      for (unsigned d = 0; d < D; d += 16) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major>
            keys;
        wmma::load_matrix_sync(keys, &staged.key[col][d], K_STRIDE);
        wmma::mma_sync(acc, query[d / 16], keys, acc);
      }
      wmma::store_matrix_sync(&tile.logits[query_row][col], acc, KB,
                              wmma::mem_row_major);
    }
    __syncthreads();
    stage_kv(v + tile_index * KB * D, staged.value);
    for (unsigned row = warp; row < M; row += THREADS / 32) {
      float a =
          __int2float_rn(tile.logits[row][lane]) * qscale * ks[tile_index];
      float b =
          __int2float_rn(tile.logits[row][32 + lane]) * qscale * ks[tile_index];
      float m = fmaxf(maxima[row], warp_max(fmaxf(a, b)));
      a = exp2f(a - m);
      b = exp2f(b - m);
      const float prior = exp2f(maxima[row] - m);
      const float sum = warp_sum(a + b);
      if (!lane) {
        maxima[row] = m;
        alpha[row] = prior;
        denominator[row] = denominator[row] * prior + sum;
      }
      probability[row][lane] = __float2half_rn(a);
      probability[row][32 + lane] = __float2half_rn(b);
    }
    __syncthreads();
    for (unsigned task = warp; task < (M / 16) * (D / 16);
         task += THREADS / 32) {
      const unsigned row = (task / (D / 16)) * 16, col = (task % (D / 16)) * 16;
      wmma::fragment<wmma::accumulator, 16, 16, 16, __half> acc;
      wmma::fill_fragment(acc, __float2half(0.f));
#pragma unroll
      for (unsigned i = 0; i < KB; i += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
        wmma::load_matrix_sync(a, &probability[row][i], KB);
        wmma::load_matrix_sync(b, &staged.value[i][col], V_STRIDE);
        wmma::mma_sync(acc, a, b, acc);
      }
      wmma::store_matrix_sync(&tile.product[row][col], acc, D,
                              wmma::mem_row_major);
    }
    __syncthreads();
#pragma unroll
    for (unsigned i = 0; i < M * D / THREADS; ++i) {
      const unsigned j = threadIdx.x + i * THREADS;
      carry[i] =
          carry[i] * alpha[j / D] + __half2float(tile.product[j / D][j % D]);
    }
    __syncthreads();
  }
#pragma unroll
  for (unsigned i = 0; i < M * D / THREADS; ++i) {
    const unsigned j = threadIdx.x + i * THREADS, row = first + j / D;
    if (row < queries)
      out[((uint64_t(blockIdx.z) * queries + row) * heads + blockIdx.y) * D +
          j % D] = __float2bfloat16_rn(div_full(carry[i], denominator[j / D]));
  }
}
} // namespace
extern "C" int
ferrum_sage_dense_prepare_v1(const Request *r,
                             FerrumSageDenseInfoV1 *out) noexcept {
  Layout l{};
  if (!out || !layout(r, l))
    return -1;
  *out = {1, sizeof(*out), l.total};
  return 0;
}
extern "C" int ferrum_sage_dense_run_v1(const Request *r,
                                        const FerrumSageDenseBindingsV1 *b,
                                        void *stream) noexcept {
  Layout l{};
  if (!b || !stream || !layout(r, l))
    return -1;
  const uint64_t width = uint64_t(r->batches) * r->heads * D * 2;
  if (!span(b->q, width * r->queries, 16) ||
      !span(b->y, width * r->queries, 16) || !span(b->k, width * r->keys, 16) ||
      !span(b->v, width * r->keys, 16) || !span(b->workspace, l.total, 32))
    return -2;
  for (const Span in : {b->q, b->k, b->v})
    if (overlap(in, b->y) || overlap(in, b->workspace))
      return -2;
  if (overlap(b->y, b->workspace))
    return -2;
  auto *qi = reinterpret_cast<signed char *>(b->workspace.address);
  auto *ki = qi + l.q_bytes;
  auto *pv = reinterpret_cast<__half *>(ki + l.k_bytes);
  auto *qs =
      reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(pv) + l.v_bytes);
  auto *ks = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(qs) +
                                       l.q_scale_bytes);
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid(l.qblocks, r->heads, r->batches);
  quantize<QB, false><<<grid, THREADS, 0, s>>>(
      reinterpret_cast<const __nv_bfloat16 *>(b->q.address), nullptr, qi,
      nullptr, qs, r->queries, r->heads, float(double(r->scale) * 1.44269504));
  if (auto e = cudaGetLastError())
    return int(e);
  grid.x = l.kblocks;
  quantize<KB, true><<<grid, THREADS, 0, s>>>(
      reinterpret_cast<const __nv_bfloat16 *>(b->k.address),
      reinterpret_cast<const __nv_bfloat16 *>(b->v.address), ki, pv, ks,
      r->keys, r->heads, 1.f);
  if (auto e = cudaGetLastError())
    return int(e);
  grid.x = (uint64_t(r->queries) + M - 1) / M;
  attention<false><<<grid, THREADS, 0, s>>>(
      qi, ki, pv, qs, ks, reinterpret_cast<__nv_bfloat16 *>(b->y.address),
      r->queries, r->heads, l.qblocks, l.kblocks);
  return int(cudaGetLastError());
}

// Pack common prefix tiles once. The prefix-only query needs the last, padded
// tile; other groups have independently quantized boundary tiles with suffix.
namespace {
using Group = FerrumSageDenseGroupRequestV1;
bool grouped_layout(const Group *g, Layout &l, uint64_t &tail_blocks) {
  if (!g || g->abi != 1 || g->size != sizeof(Group) || g->groups < 2 ||
      !g->suffix || uint64_t(g->prefix) + g->suffix > UINT32_MAX)
    return false;
  Request q{1,          sizeof(Request), g->groups,    g->heads,
            g->queries, g->prefix,       g->dimension, g->scale};
  if (!layout(&q, l))
    return false;
  tail_blocks = (uint64_t(g->prefix % KB) + g->suffix + KB - 1) / KB;
  const uint64_t blocks = uint64_t(g->heads) *
                          (l.kblocks + (uint64_t(g->groups) - 1) * tail_blocks);
  if (blocks > uint64_t(INT64_MAX) / 8 / (KB * D))
    return false;
  l.k_bytes = blocks * KB * D;
  l.v_bytes = 2 * l.k_bytes;
  l.k_scale_bytes = blocks * sizeof(float);
  l.total =
      l.q_bytes + l.k_bytes + l.v_bytes + l.q_scale_bytes + l.k_scale_bytes;
  return true;
}
} // namespace
extern "C" int
ferrum_sage_dense_group_prepare_v1(const Group *g,
                                   FerrumSageDenseInfoV1 *out) noexcept {
  Layout l{};
  uint64_t tail = 0;
  if (!out || !grouped_layout(g, l, tail))
    return -1;
  *out = {1, sizeof(*out), l.total};
  return 0;
}

extern "C" int
ferrum_sage_dense_group_run_v1(const Group *g,
                               const FerrumSageDenseGroupBindingsV1 *b,
                               void *stream) noexcept {
  Layout l{};
  uint64_t tail = 0;
  if (!b || !stream || !grouped_layout(g, l, tail))
    return -1;
  const uint64_t row = uint64_t(g->heads) * D * 2,
                 qbytes = row * g->groups * g->queries,
                 pbytes = row * g->prefix,
                 sbytes = row * (g->groups - 1) * g->suffix;
  if (!span(b->q, qbytes, 16) || !span(b->y, qbytes, 16) ||
      !span(b->prefix_k, pbytes, 16) || !span(b->prefix_v, pbytes, 16) ||
      !span(b->suffix_k, sbytes, 16) || !span(b->suffix_v, sbytes, 16) ||
      !span(b->workspace, l.total, 32))
    return -2;
  for (const Span in :
       {b->q, b->prefix_k, b->prefix_v, b->suffix_k, b->suffix_v}) {
    if (overlap(in, b->y) || overlap(in, b->workspace))
      return -2;
  }
  if (overlap(b->y, b->workspace))
    return -2;
  auto *qi = reinterpret_cast<signed char *>(b->workspace.address);
  auto *ki = qi + l.q_bytes;
  auto *pv = reinterpret_cast<__half *>(ki + l.k_bytes);
  auto *qs =
      reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(pv) + l.v_bytes);
  auto *ks = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(qs) +
                                       l.q_scale_bytes);
  auto ptr = [](Span x) {
    return reinterpret_cast<const __nv_bfloat16 *>(x.address);
  };
  auto s = static_cast<cudaStream_t>(stream);
  dim3 grid(l.qblocks, g->heads, g->groups);
  quantize<QB, false>
      <<<grid, THREADS, 0, s>>>(ptr(b->q), nullptr, qi, nullptr, qs, g->queries,
                                g->heads, float(double(g->scale) * 1.44269504));
  if (auto e = cudaGetLastError())
    return int(e);
  grid.x = l.kblocks;
  grid.z = 1;
  quantize<KB, true><<<grid, THREADS, 0, s>>>(
      ptr(b->prefix_k), ptr(b->prefix_v), ki, pv, ks, g->prefix, g->heads, 1.f);
  if (auto e = cudaGetLastError())
    return int(e);
  grid.x = tail;
  grid.z = g->groups - 1;
  quantize<KB, true, true><<<grid, THREADS, 0, s>>>(
      ptr(b->prefix_k), ptr(b->prefix_v), ki, pv, ks, g->prefix, g->heads, 1.f,
      ptr(b->suffix_k), ptr(b->suffix_v), g->suffix);
  if (auto e = cudaGetLastError())
    return int(e);
  grid.x = (uint64_t(g->queries) + M - 1) / M;
  grid.z = g->groups;
  attention<true><<<grid, THREADS, 0, s>>>(
      qi, ki, pv, qs, ks, reinterpret_cast<__nv_bfloat16 *>(b->y.address),
      g->queries, g->heads, l.qblocks, l.kblocks, g->prefix / KB, tail);
  return int(cudaGetLastError());
}
