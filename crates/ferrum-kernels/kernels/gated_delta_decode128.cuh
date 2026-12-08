#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace ferrum_gdn_decode128 {

// Keep the old K128 reduction order. Each half warp holds four adjacent
// keys per lane and another four from the upper half of the key row.
static __device__ float dot128(float products[8]) {
#pragma unroll
  for (int column = 0; column < 4; ++column) {
    products[column] = __fadd_rn(products[column], products[column + 4]);
  }
#pragma unroll
  for (int stride = 8; stride > 0; stride /= 2) {
#pragma unroll
    for (int column = 0; column < 4; ++column) {
      products[column] = __fadd_rn(
          products[column],
          __shfl_down_sync(0xffffffffu, products[column], stride, 16));
    }
  }
  return __fadd_rn(__fadd_rn(products[0], products[2]),
                   __fadd_rn(products[1], products[3]));
}

// State bindings may name a float-aligned slice of a larger allocation.
static __device__ float4 load_state(const float* pointer, bool aligned) {
  if (aligned) {
    float4 values;
    asm("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
        : "=f"(values.x), "=f"(values.y), "=f"(values.z), "=f"(values.w)
        : "l"(__cvta_generic_to_global(pointer)));
    return values;
  }
  return make_float4(pointer[0], pointer[1], pointer[2], pointer[3]);
}

static __device__ void store_state(float* pointer, float4 values, bool aligned) {
  if (aligned) {
    asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};" ::
        "l"(__cvta_generic_to_global(pointer)), "f"(values.x), "f"(values.y),
        "f"(values.z), "f"(values.w) : "memory");
  } else {
    pointer[0] = values.x;
    pointer[1] = values.y;
    pointer[2] = values.z;
    pointer[3] = values.w;
  }
}

}  // namespace ferrum_gdn_decode128

extern "C" __global__ void vnext_gated_delta_decode128_f32_indirect(
    const float* query, const float* key, const float* value, const float* g,
    const float* beta, const unsigned long long* state_bindings,
    const unsigned int* cu_seqlens, float* output, int /*batch*/, int tokens,
    int key_heads, int value_heads, int /*key_dim*/, int /*value_dim*/,
    float scale, int interleaved_heads) {
  constexpr int width = 128;
  constexpr int lanes = 16;
  const int sequence = blockIdx.z;
  const int head = blockIdx.y;
  const int row = blockIdx.x * 8 + threadIdx.x / lanes;
  const int lane = threadIdx.x % lanes;
  const int begin = cu_seqlens[sequence];
  const int end = cu_seqlens[sequence + 1];
  if (begin < 0 || begin >= end || end > tokens) return;

  const int key_head = interleaved_heads ? head % key_heads
                                         : head / (value_heads / key_heads);
  float* state = reinterpret_cast<float*>(state_bindings[sequence * 2 + 1])
                 + (head * width + row) * width;
  const bool aligned = (reinterpret_cast<uintptr_t>(state) & 15) == 0;
  float states[8];
#pragma unroll
  for (int part = 0; part < 2; ++part) {
    const float4 values = ferrum_gdn_decode128::load_state(
        state + 4 * (lane + lanes * part), aligned);
    states[part * 4] = values.x;
    states[part * 4 + 1] = values.y;
    states[part * 4 + 2] = values.z;
    states[part * 4 + 3] = values.w;
  }

  for (int token = begin; token < end; ++token) {
    const int gate_index = token * value_heads + head;
    const float decay = expf(g[gate_index]);
    const int qk_index = (token * key_heads + key_head) * width;
    float keys[8], products[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int column = 4 * (lane + lanes * (i / 4)) + i % 4;
      keys[i] = key[qk_index + column];
      states[i] = __fmul_rn(states[i], decay);
      products[i] = __fmul_rn(states[i], keys[i]);
    }
    const float predicted = __shfl_sync(
        0xffffffffu, ferrum_gdn_decode128::dot128(products), 0, lanes);
    const int value_index = gate_index * width + row;
    const float delta = (value[value_index] - predicted) * beta[gate_index];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int column = 4 * (lane + lanes * (i / 4)) + i % 4;
      states[i] = fmaf(delta, keys[i], states[i]);
      products[i] = __fmul_rn(states[i], __fmul_rn(query[qk_index + column], scale));
    }
    const float result = ferrum_gdn_decode128::dot128(products);
    if (lane == 0) output[value_index] = result;
  }

#pragma unroll
  for (int part = 0; part < 2; ++part) {
    const int i = part * 4;
    ferrum_gdn_decode128::store_state(
        state + 4 * (lane + lanes * part),
        make_float4(states[i], states[i + 1], states[i + 2], states[i + 3]), aligned);
  }
}
