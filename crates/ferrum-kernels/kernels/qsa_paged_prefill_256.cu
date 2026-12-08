#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
namespace {
using namespace nvcuda;
using BF = __nv_bfloat16;
constexpr int D = 256, Q = 16, K = 64, Page = 16, Warps = 8;
struct alignas(32) SoftmaxTile {
  float output[Q][D];
  BF hi[Q][K], lo[Q][K];
  BF unaligned_values[Warps][Page * 16];
};
union alignas(32) SharedTile {
  BF key[K][D + 8];
  SoftmaxTile attention;
};
__device__ void copy_eight(BF *dest, const BF *src) {
  if (!src) {
    *reinterpret_cast<uint4 *>(dest) = uint4{0, 0, 0, 0};
  } else if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
    *reinterpret_cast<uint4 *>(dest) = *reinterpret_cast<const uint4 *>(src);
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      dest[i] = src[i];
  }
}
__device__ float warp_max(float a) {
#pragma unroll
  for (int step = 16; step; step >>= 1)
    a = fmaxf(a, __shfl_xor_sync(~0u, a, step));
  return a;
}
__device__ float warp_sum(float a) {
#pragma unroll
  for (int step = 16; step; step >>= 1)
    a += __shfl_xor_sync(~0u, a, step);
  return a;
}
} // namespace

// The address table stores whole [K,V] pages. K is grouped in eight BF16s,
// values are contiguous across the 16 slots of each page for a given dimension.
extern "C" __global__ void
qsa_paged_prefill_256(const BF *query, const int *control,
                      const uint64_t *addresses, BF *output, int q_heads,
                      int kv_heads, int head_dim, float scale) {
  const int prefix = control[1], rows = control[2], final_len = control[3];
  const int tile_q = blockIdx.y * Q, q_head = blockIdx.x;
  if (head_dim != D || q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads ||
      prefix < 0 || tile_q >= rows ||
      static_cast<long long>(prefix) + rows > final_len ||
      (static_cast<long long>(final_len) + Page - 1) / Page > control[0])
    return;
  const int kv_head = q_head / (q_heads / kv_heads);
  const int valid_rows = min(Q, rows - tile_q),
            key_end = prefix + tile_q + valid_rows;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  __shared__ __align__(32) BF queries[Q][D + 8];
  // At most two pages straddle the diagonal of a 16-query tile. Keep their
  // logits for a masked scalar PV tail so invalid cache slots are never read.
  const int edge_begin = (prefix + tile_q + 1) / Page * Page;
  __shared__ float edge[Q][2 * Page];
  __shared__ __align__(32) float scores[Q][K];
  __shared__ SharedTile tile;
  __shared__ float max_score[Q], denominator[Q];
  for (int j = tid; j < Q * (D / 8); j += blockDim.x) {
    const int r = j / (D / 8), d = (j % (D / 8)) * 8;
    copy_eight(&queries[r][d],
               r < valid_rows
                   ? query + ((tile_q + r) * q_heads + q_head) * D + d
                   : nullptr);
  }
  if (tid < Q) {
    max_score[tid] = -CUDART_INF_F;
    denominator[tid] = 0.f;
  }
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
  wmma::fill_fragment(acc[0], 0.f);
  wmma::fill_fragment(acc[1], 0.f);
  for (int base = 0; base < key_end; base += K) {
    const int pages = min(K / Page, (key_end - base + Page - 1) / Page);
    // Tile copies read native paged-key vectors in coalesced groups.
    for (int i = tid; i < pages * Page * (D / 8); i += blockDim.x) {
      const int p = i / (Page * (D / 8)), slot = i % Page,
                fragment = (i / Page) % (D / 8);
      const BF *address =
          reinterpret_cast<const BF *>(addresses[base / Page + p]);
      copy_eight(&tile.key[p * Page + slot][fragment * 8],
                 address && base + p * Page + slot < key_end
                     ? address + kv_head * Page * D +
                           (fragment * Page + slot) * 8
                     : nullptr);
    }
    __syncthreads();
    if (warp < pages) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> dot;
      wmma::fill_fragment(dot, 0.f);
#pragma unroll
      for (int d = 0; d < D; d += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, BF, wmma::row_major> q;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, BF, wmma::col_major> k;
        wmma::load_matrix_sync(q, &queries[0][d], D + 8);
        wmma::load_matrix_sync(k, &tile.key[warp * Page][d], D + 8);
        wmma::mma_sync(dot, q, k, dot);
      }
      wmma::store_matrix_sync(&scores[0][warp * Page], dot, K,
                              wmma::mem_row_major);
    }
    __syncthreads();
#pragma unroll
    for (int r = warp; r < Q; r += Warps) {
      const int visible = min(key_end, prefix + tile_q + r + 1);
      float s[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int pos = base + lane + j * 32;
        s[j] = pos < visible ? scores[r][lane + j * 32] * scale : -CUDART_INF_F;
        if (pos >= edge_begin && pos < key_end)
          edge[r][pos - edge_begin] = s[j];
      }
      const float m = fmaxf(max_score[r], warp_max(fmaxf(s[0], s[1])));
      const float carry = expf(max_score[r] - m);
      float total = 0.f;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float p = expf(s[j] - m);
        total += p;
        const BF hi = __float2bfloat16_rn(p);
        tile.attention.hi[r][lane + j * 32] = hi;
        tile.attention.lo[r][lane + j * 32] =
            __float2bfloat16_rn(p - __bfloat162float(hi));
      }
      total = warp_sum(total);
      // A row has one carry. Loading the replicated values as an
      // accumulator fragment gives exactly the same lane/element layout as
      // the output without depending on warp-fragment register numbering.
      if (lane < 16)
        tile.attention.output[r][lane] = carry;
      if (lane == 0) {
        denominator[r] = denominator[r] * carry + total;
        max_score[r] = m;
      }
    }
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> carry;
    wmma::load_matrix_sync(carry, &tile.attention.output[0][0], D,
                           wmma::mem_row_major);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int d = (warp + Warps * half) * 16;
#pragma unroll
      for (int i = 0; i < acc[half].num_elements; ++i)
        acc[half].x[i] *= carry.x[i];
      for (int p = 0; p < pages && base + p * Page < edge_begin; ++p) {
        const BF *address =
            reinterpret_cast<const BF *>(addresses[base / Page + p]);
        if (!address)
          continue;
        const BF *v = address + kv_heads * D * Page + (kv_head * D + d) * Page;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, BF, wmma::col_major> values;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, BF, wmma::row_major> hi, lo;
        if ((reinterpret_cast<uintptr_t>(v) & 31u) != 0) {
          BF *aligned = tile.attention.unaligned_values[warp];
          for (int i = lane; i < 16 * Page; i += 32)
            aligned[i] = v[i];
          __syncwarp();
          v = aligned;
        }
        wmma::load_matrix_sync(values, v, Page);
        wmma::load_matrix_sync(hi, &tile.attention.hi[0][p * Page], K);
        wmma::load_matrix_sync(lo, &tile.attention.lo[0][p * Page], K);
        wmma::mma_sync(acc[half], hi, values, acc[half]);
        wmma::mma_sync(acc[half], lo, values, acc[half]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int d = (warp + Warps * half) * 16;
    wmma::store_matrix_sync(&tile.attention.output[0][d], acc[half], D,
                            wmma::mem_row_major);
  }
  __syncthreads();
  for (int i = tid; i < valid_rows * 2 * Page; i += blockDim.x) {
    const int row = i / (2 * Page), slot = i % (2 * Page);
    if (edge_begin + slot < prefix + tile_q + row + 1)
      edge[row][slot] = expf(edge[row][slot] - max_score[row]);
  }
  __syncthreads();
  for (int i = tid; i < valid_rows * D; i += blockDim.x) {
    const int r = i / D, d = i % D;
    float sum = tile.attention.output[r][d];
    const int visible = prefix + tile_q + r + 1;
    for (int page = edge_begin / Page; page * Page < visible; ++page) {
      const BF *block = reinterpret_cast<const BF *>(addresses[page]);
      if (!block)
        continue;
      const BF *values = block + kv_heads * D * Page + (kv_head * D + d) * Page;
      const int count = min(Page, visible - page * Page);
      for (int slot = 0; slot < count; ++slot)
        sum = fmaf(edge[r][page * Page + slot - edge_begin],
                   __bfloat162float(values[slot]), sum);
    }
    output[((tile_q + r) * q_heads + q_head) * D + d] =
        __float2bfloat16_rn(sum / denominator[r]);
  }
}
#endif
