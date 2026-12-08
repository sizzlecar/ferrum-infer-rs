#include <cuda_runtime.h>
#include <mma.h>
#include <type_traits>
using namespace nvcuda;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
namespace {
constexpr int C = 32;
constexpr int Width = 128;
constexpr int Tile = 16;
constexpr int Coefficients = 2 * C * C + 3 * C;

// Preserve a low-order component for each TF32 operand. Accumulate high-high
// plus both high-low cross products; all public vectors, states and sums are
// FP32.
template <class Fragment>
__device__ void split_tf32(Fragment &high, Fragment &low) {
#pragma unroll
  for (int i = 0; i < Fragment::num_elements; ++i) {
    const float original = high.x[i];
    high.x[i] = wmma::__float_to_tf32(original);
    low.x[i] = wmma::__float_to_tf32(original - high.x[i]);
  }
}

template <int Inner, class ALayout = wmma::row_major>
__device__ void compensated_gemm(const float *a, const int lda, const float *b,
                                 const int ldb, float *destination,
                                 const int ldd,
                                 const bool accumulate_existing = false) {
  wmma::fragment<wmma::accumulator, Tile, Tile, 8, float> main, correction;
  wmma::fill_fragment(correction, 0.f);
  if (accumulate_existing) {
    wmma::load_matrix_sync(main, destination, ldd, wmma::mem_row_major);
  } else {
    wmma::fill_fragment(main, 0.f);
  }
#pragma unroll
  for (int k = 0; k < Inner; k += 8) {
    wmma::fragment<wmma::matrix_a, Tile, Tile, 8, wmma::precision::tf32,
                   ALayout>
        ah, al;
    wmma::fragment<wmma::matrix_b, Tile, Tile, 8, wmma::precision::tf32,
                   wmma::row_major>
        bh, bl;
    constexpr bool transposed = std::is_same<ALayout, wmma::col_major>::value;
    wmma::load_matrix_sync(ah, a + (transposed ? k * lda : k), lda);
    wmma::load_matrix_sync(bh, b + k * ldb, ldb);
    split_tf32(ah, al);
    split_tf32(bh, bl);
    wmma::mma_sync(correction, al, bh, correction);
    wmma::mma_sync(correction, ah, bl, correction);
    wmma::mma_sync(main, ah, bh, main);
  }
#pragma unroll
  for (int i = 0; i < main.num_elements; ++i)
    main.x[i] += correction.x[i];
  wmma::store_matrix_sync(destination, main, ldd, wmma::mem_row_major);
}
} // namespace

// grid=(max chunks,value_heads,sequences); block=256. Workers independently
// construct (I+L)^-1, causal QK coefficients, and positive decay products per
// chunk/head.
extern "C" __global__ void gated_delta_chunk32_coefficients(
    const float *q, const float *k, const float *g, const float *beta,
    float *workspace, const unsigned int *cu_seqlens, int scratch_stride,
    int key_heads, int value_heads, float query_scale, int min_chunked_tokens) {
  __shared__ float qtile[C][Width + 1], ktile[C][Width + 1];
  __shared__ float gates[C], betas[C], lower[C][C + 1], inverse[C][C + 1];
  const int h = blockIdx.y, kh = h / (value_heads / key_heads);
  const int seq = blockIdx.z, start = cu_seqlens[seq],
            end = cu_seqlens[seq + 1];
  const int begin = start + blockIdx.x * C;
  if (end - start < min_chunked_tokens || begin >= end)
    return;
  const int active = min(C, end - begin);
  const int tid = threadIdx.x;
  float *meta =
      workspace + static_cast<size_t>(start) * scratch_stride +
      static_cast<size_t>(blockIdx.x * value_heads + h) * Coefficients;
  float *projection = meta + C * C, *prefix = projection + C * C;
  float *tail = prefix + C, *gate_beta = tail + C;
  for (int j = tid; j < C * Width; j += blockDim.x) {
    const int t = j / Width, d = j % Width;
    const int i = ((begin + t) * key_heads + kh) * Width + d;
    qtile[t][d] = t < active ? q[i] : 0.f;
    ktile[t][d] = t < active ? k[i] : 0.f;
  }
  if (tid < C) {
    gates[tid] = tid < active ? g[(begin + tid) * value_heads + h] : 0.f;
    betas[tid] = tid < active ? beta[(begin + tid) * value_heads + h] : 0.f;
  }
  __syncthreads();
  if (tid < C) {
    float a = 0.f, b = 0.f;
    for (int j = 0; j <= tid; ++j)
      a += gates[j];
    for (int j = tid + 1; j < active; ++j)
      b += gates[j];
    prefix[tid] = expf(a);
    tail[tid] = expf(b);
    gate_beta[tid] = betas[tid];
  }
  // Each lane owns the same key column across its four output rows. Use
  // independent dot accumulators to share the key load and preserve FMA order.
  constexpr int RowGroups = 4;
  constexpr int RowStep = C / RowGroups;
  const int c = tid % C, r0 = tid / C;
  float kk[RowGroups] = {}, qk[RowGroups] = {};
  if (c < active && c <= r0 + (RowGroups - 1) * RowStep) {
#pragma unroll 4
    for (int d = 0; d < Width; ++d) {
      const float key = ktile[c][d];
#pragma unroll
      for (int group = 0; group < RowGroups; ++group) {
        const int r = r0 + group * RowStep;
        if (r < active && c <= r) {
          kk[group] = fmaf(ktile[r][d], key, kk[group]);
          qk[group] = fmaf(qtile[r][d], key, qk[group]);
        }
      }
    }
  }
#pragma unroll
  for (int group = 0; group < RowGroups; ++group) {
    const int r = r0 + group * RowStep;
    float decay = 0.f;
    if (r < active && c <= r) {
      float log_pair = 0.f;
      for (int j = c + 1; j <= r; ++j)
        log_pair += gates[j];
      decay = expf(log_pair);
    }
    lower[r][c] = r > c ? betas[r] * decay * kk[group] : 0.f;
    projection[r * C + c] = query_scale * decay * qk[group];
  }
  __syncthreads();
  // Each column of the inverse is one independent forward triangular solve.
  if (tid < C) {
    for (int r = 0; r < C; ++r) {
      float x = (r == tid) ? 1.f : 0.f;
      for (int c = tid; c < r; ++c)
        x = fmaf(-lower[r][c], inverse[c][tid], x);
      inverse[r][tid] = x;
      meta[r * C + tid] = x;
    }
  }
}

// grid=(value_width/16,value_heads,sequences); block=256. Each CTA carries one
// 16-column tile of one head's FP32 state across all chunks of one participant.
// Padded tail tokens have zero Q/K/beta and leave the final state intact.
extern "C" __global__ void gated_delta_chunk32_scan(
    const float *q, const float *k, const float *v,
    const unsigned long long *state_bindings, const float *workspace,
    const unsigned int *cu_seqlens, float *out, int scratch_stride,
    int key_heads, int value_heads, float query_scale, int min_chunked_tokens) {
  __shared__ __align__(32) float query[C * Width], key[C * Width],
      state[Width * Tile];
  __shared__ __align__(32) float predicted[C * Tile], output[C * Tile],
      delta[C * Tile];
  const int h = blockIdx.y, kh = h / (value_heads / key_heads),
            v0 = blockIdx.x * Tile;
  const int tid = threadIdx.x, warp = tid / 32;
  const int seq = blockIdx.z, start = cu_seqlens[seq],
            end = cu_seqlens[seq + 1];
  if (end - start < min_chunked_tokens)
    return;
  float *durable_state = reinterpret_cast<float *>(state_bindings[seq * 2 + 1]);
  const float *coefficients =
      workspace + static_cast<size_t>(start) * scratch_stride;
  for (int j = tid; j < Width * Tile; j += blockDim.x) {
    const int vd = j / Width, kd = j % Width;
    state[kd * Tile + vd] = durable_state[(h * Width + v0 + vd) * Width + kd];
  }
  for (int begin = start; begin < end; begin += C) {
    const int active = min(C, end - begin);
    const float *meta =
        coefficients +
        static_cast<size_t>(((begin - start) / C) * value_heads + h) *
            Coefficients;
    const float *projection = meta + C * C, *prefix = projection + C * C;
    const float *tail = prefix + C, *gate_beta = tail + C;
    for (int j = tid; j < C * Width; j += blockDim.x) {
      const int t = j / Width, d = j % Width,
                i = ((begin + t) * key_heads + kh) * Width + d;
      query[j] = t < active ? q[i] : 0.f;
      key[j] = t < active ? k[i] : 0.f;
    }
    __syncthreads();
    if (warp < 2) {
      compensated_gemm<Width>(key + warp * Tile * Width, Width, state, Tile,
                              predicted + warp * Tile * Tile, Tile);
    } else if (warp < 4) {
      const int row = (warp - 2) * Tile;
      compensated_gemm<Width>(query + row * Width, Width, state, Tile,
                              output + row * Tile, Tile);
    }
    __syncthreads();
    for (int j = tid; j < C * Tile; j += blockDim.x) {
      const int t = j / Tile, vd = j % Tile;
      const float val =
          t < active ? v[((begin + t) * value_heads + h) * Width + v0 + vd]
                     : 0.f;
      predicted[j] = gate_beta[t] * (val - prefix[t] * predicted[j]);
      output[j] *= query_scale * prefix[t];
    }
    __syncthreads();
    if (warp < 2) {
      const int row = warp * Tile;
      compensated_gemm<C>(meta + row * C, C, predicted, Tile,
                          delta + row * Tile, Tile);
    }
    __syncthreads();
    if (warp < 2) {
      const int row = warp * Tile;
      compensated_gemm<C>(projection + row * C, C, delta, Tile,
                          output + row * Tile, Tile, true);
    }
    __syncthreads();
    for (int j = tid; j < C * Tile; j += blockDim.x) {
      const int t = j / Tile, vd = j % Tile;
      if (t < active)
        out[((begin + t) * value_heads + h) * Width + v0 + vd] = output[j];
      delta[j] *= tail[t];
    }
    for (int j = tid; j < Width * Tile; j += blockDim.x)
      state[j] *= prefix[active - 1];
    __syncthreads();
    compensated_gemm<C, wmma::col_major>(key + warp * Tile, Width, delta, Tile,
                                         state + warp * Tile * Tile, Tile,
                                         true);
    __syncthreads();
  }
  for (int j = tid; j < Width * Tile; j += blockDim.x) {
    const int vd = j / Width, kd = j % Width;
    durable_state[(h * Width + v0 + vd) * Width + kd] = state[kd * Tile + vd];
  }
}
#endif
