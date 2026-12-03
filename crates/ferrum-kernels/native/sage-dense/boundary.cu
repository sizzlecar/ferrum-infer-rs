#include "abi.h"
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <initializer_list>
#include <limits>
#include <math_constants.h>

namespace {
using Request = FerrumSageDenseRequestV1;
using Span = FerrumSageDenseSpanV1;
constexpr unsigned D = 128, QB = 128, KB = 64, M = 128, THREADS = 256;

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

// Shared banks hold identical packed K/V blocks for eight independent query
// warps. Swizzle 16-byte sectors by row for both cp.async and fragment reads.
struct __align__(16) PackedTile {
  signed char key[KB][D];
  __half value[KB][D];
};

template <typename T>
__device__ __forceinline__ unsigned physical_column(unsigned row, unsigned col) {
  constexpr unsigned elements = 16 / sizeof(T);
  constexpr unsigned sectors = D / elements;
  return col ^ ((row & (sectors - 1)) * elements);
}

template <typename T>
__device__ __forceinline__ void copy_tile(const T *src, T (&dst)[KB][D]) {
  constexpr unsigned elements = 16 / sizeof(T);
#pragma unroll
  for (unsigned v = threadIdx.x; v < KB * D / elements; v += THREADS) {
    const unsigned row = v / (D / elements), col = (v * elements) % D;
    const unsigned address = __cvta_generic_to_shared(
        &dst[row][physical_column<T>(row, col)]);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(address), "l"(src + v * elements) : "memory");
  }
}

__device__ __forceinline__ unsigned half_pair(float lo, float hi) {
  unsigned pair;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(pair) : "f"(lo), "f"(hi));
  return pair;
}

__device__ __forceinline__ void dot_qk(int (&c)[4], const unsigned (&a)[4],
                                       unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void dot_pv(unsigned (&c)[2], const unsigned (&a)[4],
                                       const __half *row) {
  unsigned b0, b1;
  const unsigned address = __cvta_generic_to_shared(row);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
               : "=r"(b0), "=r"(b1) : "r"(address) : "memory");
  asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
      : "+r"(c[0]), "+r"(c[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <bool GROUPED>
__device__ __forceinline__ float probability_exp2(float x) {
  if constexpr (GROUPED) {
    // SageAttention 1.0.6 uses this instruction in its online softmax.
    float result;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(x));
    return result;
  }
  return exp2f(x);
}

// Each warp owns 16 query rows. The PTX accumulator layout places adjacent
// columns in pairs and the same row across four lanes. The QK accumulators
// are already in the order needed for the next FP16 MMA's A operand.
template <bool GROUPED = false>
__global__ __launch_bounds__(THREADS, GROUPED ? 2 : 1)
void attention(const signed char *q, const signed char *k, const __half *v,
               const float *qs, const float *ks, __nv_bfloat16 *out,
               unsigned queries, unsigned heads, unsigned qblocks,
               unsigned kblocks, unsigned full_prefix_blocks = 0,
               unsigned tail_blocks = 0) {
  const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const unsigned quad = lane >> 2, lane_in_quad = lane & 3;
  const unsigned group = blockIdx.z, head = blockIdx.y;
  const uint64_t bh = uint64_t(group) * heads + head;
  const unsigned first = blockIdx.x * M;
  const unsigned query_row = warp * 16 + quad;
  const uint64_t qbase = (bh * qblocks * QB + first + query_row) * D;
  const float qscale = qs[bh * qblocks + first / QB];
  unsigned query[D / 32][4];
#pragma unroll
  for (unsigned d = 0; d < D / 32; ++d) {
#pragma unroll
    for (unsigned a = 0; a < 4; ++a) {
      const unsigned offset = (a & 1) * 8 * D + d * 32 +
                              (a / 2) * 16 + lane_in_quad * 4;
      query[d][a] = *reinterpret_cast<const unsigned *>(q + qbase + offset);
    }
  }

  const unsigned blocks = GROUPED && group ? full_prefix_blocks + tail_blocks : kblocks;
  auto tile_index = [&](unsigned b) -> uint64_t {
    if constexpr (GROUPED) {
      if (group && b >= full_prefix_blocks)
        return uint64_t(heads) * kblocks + (bh - heads) * tail_blocks +
               (b - full_prefix_blocks);
      return uint64_t(head) * kblocks + b;
    }
    return bh * kblocks + b;
  };
  __shared__ PackedTile shared[2];
  auto prefetch = [&](unsigned b) {
    const uint64_t off = tile_index(b) * KB * D;
    copy_tile(k + off, shared[b & 1].key);
    copy_tile(v + off, shared[b & 1].value);
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  prefetch(0);
  float maxima[2] = {-CUDART_INF_F, -CUDART_INF_F};
  float denominator[2] = {1.f, 1.f};
  float carry[D / 8][2][2] = {};
  for (unsigned b = 0; b < blocks; ++b) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (b + 1 < blocks) prefetch(b + 1);
    const PackedTile &tile = shared[b & 1];
    const float kscale = ks[tile_index(b)];
    float logits[2][KB / 8][2];
#pragma unroll
    for (unsigned n = 0; n < KB / 8; ++n) {
      int score[4] = {};
      const unsigned kr = n * 8 + quad;
#pragma unroll
      for (unsigned d = 0; d < D / 32; ++d) {
        const unsigned col = d * 32 + lane_in_quad * 4;
        const unsigned k0 = *reinterpret_cast<const unsigned *>(
            &tile.key[kr][physical_column<signed char>(kr, col)]);
        const unsigned k1 = *reinterpret_cast<const unsigned *>(
            &tile.key[kr][physical_column<signed char>(kr, col + 16)]);
        dot_qk(score, query[d], k0, k1);
      }
#pragma unroll
      for (unsigned j = 0; j < 4; ++j)
        logits[j / 2][n][j & 1] = __int2float_rn(score[j]) * qscale * kscale;
    }
    unsigned probability[KB / 16][4];
    float alpha[2];
#pragma unroll
    for (unsigned r = 0; r < 2; ++r) {
      float m = maxima[r];
#pragma unroll
      for (unsigned n = 0; n < KB / 8; ++n)
        m = fmaxf(m, fmaxf(logits[r][n][0], logits[r][n][1]));
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
      alpha[r] = probability_exp2<GROUPED>(maxima[r] - m);
      maxima[r] = m;
#pragma unroll
      for (unsigned n = 0; n < KB / 8; ++n) {
        logits[r][n][0] = probability_exp2<GROUPED>(logits[r][n][0] - m);
        logits[r][n][1] = probability_exp2<GROUPED>(logits[r][n][1] - m);
        probability[n / 2][(n & 1) * 2 + r] =
            half_pair(logits[r][n][0], logits[r][n][1]);
      }
      // Match the original 64-key reduction, adding positions separated by
      // 32, 16, 8, 4, 2 and finally 1, independently in every query row.
      float partial[2];
#pragma unroll
      for (unsigned j = 0; j < 2; ++j) {
        const float even = (logits[r][0][j] + logits[r][4][j]) +
                           (logits[r][2][j] + logits[r][6][j]);
        const float odd = (logits[r][1][j] + logits[r][5][j]) +
                          (logits[r][3][j] + logits[r][7][j]);
        float sum = even + odd;
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        partial[j] = sum + __shfl_xor_sync(0xffffffffu, sum, 1);
      }
      denominator[r] = denominator[r] * alpha[r] + (partial[0] + partial[1]);
    }
#pragma unroll
    for (unsigned n = 0; n < D / 8; ++n) {
      unsigned product[2] = {};
#pragma unroll
      for (unsigned d = 0; d < KB / 16; ++d) {
        const unsigned vr = d * 16 + (lane & 15);
        dot_pv(product, probability[d],
               &tile.value[vr][physical_column<__half>(vr, n * 8)]);
      }
#pragma unroll
      for (unsigned r = 0; r < 2; ++r) {
        carry[n][r][0] = carry[n][r][0] * alpha[r] +
                          __half2float(__ushort_as_half(product[r] & 0xffffu));
        carry[n][r][1] = carry[n][r][1] * alpha[r] +
                          __half2float(__ushort_as_half(product[r] >> 16));
      }
    }
  }
#pragma unroll
  for (unsigned r = 0; r < 2; ++r) {
    const unsigned row = first + query_row + r * 8;
    if (row < queries) {
      const uint64_t base = ((uint64_t(group) * queries + row) * heads + head) * D;
#pragma unroll
      for (unsigned n = 0; n < D / 8; ++n) {
#pragma unroll
        for (unsigned j = 0; j < 2; ++j)
          out[base + n * 8 + lane_in_quad * 2 + j] =
              __float2bfloat16_rn(div_full(carry[n][r][j], denominator[r]));
      }
    }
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
