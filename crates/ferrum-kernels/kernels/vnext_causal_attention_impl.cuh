// Shared typed causal kernels. Included once per admitted 16-bit storage ABI.
// No include guard: both instantiations retain identical indexing and ownership.
// A non-zero binding stride selects packed multi-participant execution. Each
// participant owns one binding slot containing six control words followed by
// its aligned addressed page table. Control word four is its token-major
// packed offset, so every block resolves its participant in O(1).
__device__ __forceinline__ const int* vnext_participant_control(
    const int* __restrict__ binding_base,
    const unsigned long long binding_slot_bytes,
    const int participant) {
  const char* binding_bytes = reinterpret_cast<const char*>(binding_base);
  return reinterpret_cast<const int*>(
      binding_bytes + (unsigned long long)participant * binding_slot_bytes);
}

// The binding upload is refreshed before each graph replay. Keep the native
// batched ABI's dense length vector current without caching host frontiers or
// copying/replacing any authoritative page-table entry.
extern "C" __global__ void vnext_causal_gather_decode_lengths(
    const int* __restrict__ binding_base,
    const unsigned long long binding_slot_bytes,
    int* __restrict__ sequence_lengths,
    const int participants) {
  const int participant = blockIdx.x * blockDim.x + threadIdx.x;
  if (participant < participants) {
    sequence_lengths[participant] =
        vnext_participant_control(binding_base, binding_slot_bytes, participant)[3];
  }
}

// Preserve each row's addressed V1/V2 algorithm while joining non-adjacent
// rows. The admitted replay topology supplies the number of short rows; every
// replay reads the fresh binding controls and emits stable original row indices
// (V1 first, then V2). No query, output, or KV allocation is moved. The 512-token
// boundary is the addressed native operator's fixed partition-size ABI.
extern "C" __global__ void vnext_causal_gather_decode_lengths_indexed(
    const int* __restrict__ binding_base,
    const unsigned long long binding_slot_bytes,
    int* __restrict__ sequence_lengths,
    int* __restrict__ row_indices,
    const int participants,
    const int v1_count) {
  const int participant = blockIdx.x * blockDim.x + threadIdx.x;
  if (participant >= participants || v1_count < 0 || v1_count > participants) {
    return;
  }
  const int length =
      vnext_participant_control(binding_base, binding_slot_bytes, participant)[3];
  sequence_lengths[participant] = length;
  const bool short_row = length <= 512;
  int ordinal = short_row ? 0 : v1_count;
  for (int previous = 0; previous < participant; ++previous) {
    const int previous_length =
        vnext_participant_control(binding_base, binding_slot_bytes, previous)[3];
    ordinal += (previous_length <= 512) == short_row;
  }
  const int group_end = short_row ? v1_count : participants;
  if (length > 0 && ordinal >= 0 && ordinal < group_end) {
    row_indices[ordinal] = participant;
  }
}

// Fixed-capacity replay uses two maps indexed by the original row. Every
// submission overwrites all lengths and both masks before attention reads them.
// Indexed attention returns on -1 before reading an original row or scratch.
extern "C" __global__ void vnext_causal_gather_decode_lengths_fixed_capacity(
    const int* __restrict__ binding_base,
    const unsigned long long binding_slot_bytes,
    int* __restrict__ sequence_lengths,
    int* __restrict__ v1_rows,
    int* __restrict__ v2_rows,
    const int participants) {
  const int participant = blockIdx.x * blockDim.x + threadIdx.x;
  if (participant >= participants) {
    return;
  }
  const int length =
      vnext_participant_control(binding_base, binding_slot_bytes, participant)[3];
  sequence_lengths[participant] = length;
  v1_rows[participant] = length > 0 && length <= 512 ? participant : -1;
  v2_rows[participant] = length > 512 ? participant : -1;
}

// Unified partitioned decode uses the same original row numbering. Rewrite
// every length and map entry on every replay; zero-length slots stay inactive.
extern "C" __global__ void vnext_causal_gather_decode_lengths_unified_v2(
    const int* __restrict__ binding_base,
    const unsigned long long binding_slot_bytes,
    int* __restrict__ sequence_lengths,
    int* __restrict__ active_rows,
    int* __restrict__ unused_rows,
    const int participants) {
  const int participant = blockIdx.x * blockDim.x + threadIdx.x;
  if (participant >= participants) return;
  const int length =
      vnext_participant_control(binding_base, binding_slot_bytes, participant)[3];
  sequence_lengths[participant] = length;
  active_rows[participant] = length > 0 ? participant : -1;
  unused_rows[participant] = -1;
}

// Packed query rows are contiguous even when their owning sequences have
// different active-token counts. Resolve a packed row with a bounded binary
// search over the stable binding slots so grid.x can be the packed token axis;
// grid.z remains available for a future KV segment/split-K axis.
__device__ __forceinline__ int vnext_packed_participant(
    const int* __restrict__ binding_base,
    const unsigned long long binding_slot_bytes,
    const int participant_count,
    const int packed_token) {
  int low = 0;
  int high = participant_count;
  while (low < high) {
    const int middle = low + (high - low) / 2;
    const int* middle_control = vnext_participant_control(
        binding_base, binding_slot_bytes, middle);
    if (middle_control[4] <= packed_token) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  const int participant = low - 1;
  if (participant < 0) return -1;
  const int* participant_control = vnext_participant_control(
      binding_base, binding_slot_bytes, participant);
  const int local_token = packed_token - participant_control[4];
  return local_token >= 0 && local_token < participant_control[2]
             ? participant
             : -1;
}

__device__ __forceinline__ CausalScalar* vnext_paged_element(
    const unsigned long long* __restrict__ page_pointers,
    const int page_count,
    const int page_elements,
    const long long logical_element) {
  const long long page = logical_element / page_elements;
  if (page < 0 || page >= page_count) return nullptr;
  const long long offset = logical_element - page * page_elements;
  return reinterpret_cast<CausalScalar*>(
             static_cast<uintptr_t>(page_pointers[page])) +
         offset;
}

__device__ __forceinline__ long long vnext_kv_element_index(
    const int token,
    const int kind,
    const int head,
    const int dim,
    const int kv_heads,
    const int head_dim) {
  return (((long long)token * 2 + kind) * kv_heads + head) * head_dim + dim;
}

__device__ __forceinline__ void vnext_store_kv(
    const unsigned long long* __restrict__ page_pointers,
    const int page_count,
    const int page_elements,
    const int token,
    const int kind,
    const int head,
    const int dim,
    const int kv_heads,
    const int head_dim,
    const CausalScalar value) {
  CausalScalar* destination = vnext_paged_element(
      page_pointers, page_count, page_elements,
      vnext_kv_element_index(token, kind, head, dim, kv_heads, head_dim));
  if (destination != nullptr) *destination = value;
}

__device__ __forceinline__ float vnext_load_kv(
    const unsigned long long* __restrict__ page_pointers,
    const int page_count,
    const int page_elements,
    const int token,
    const int kind,
    const int head,
    const int dim,
    const int kv_heads,
    const int head_dim) {
  const CausalScalar* source = vnext_paged_element(
      page_pointers, page_count, page_elements,
      vnext_kv_element_index(token, kind, head, dim, kv_heads, head_dim));
  return source == nullptr ? 0.0f : causal_float(*source);
}

__device__ __forceinline__ CausalScalar* vnext_vllm_block_pointer(
    const unsigned long long* __restrict__ block_pointers,
    const int block_count,
    const int token) {
  const int block = token / VNEXT_VLLM_BLOCK_TOKENS;
  if (block < 0 || block >= block_count) return nullptr;
  return reinterpret_cast<CausalScalar*>(
      static_cast<uintptr_t>(block_pointers[block]));
}

__device__ __forceinline__ long long vnext_vllm_k_offset(
    const int token_offset,
    const int head,
    const int dim,
    const int head_dim) {
  return (long long)head * head_dim * VNEXT_VLLM_BLOCK_TOKENS +
         (dim / VNEXT_VLLM_K_PACK) * VNEXT_VLLM_BLOCK_TOKENS *
             VNEXT_VLLM_K_PACK +
         token_offset * VNEXT_VLLM_K_PACK + dim % VNEXT_VLLM_K_PACK;
}

__device__ __forceinline__ long long vnext_vllm_v_offset(
    const int token_offset,
    const int head,
    const int dim,
    const int kv_heads,
    const int head_dim) {
  const long long key_block_elements =
      (long long)kv_heads * head_dim * VNEXT_VLLM_BLOCK_TOKENS;
  return key_block_elements +
         (long long)head * head_dim * VNEXT_VLLM_BLOCK_TOKENS +
         (long long)dim * VNEXT_VLLM_BLOCK_TOKENS + token_offset;
}

__device__ __forceinline__ void vnext_store_vllm_kv(
    const unsigned long long* __restrict__ block_pointers,
    const int block_count,
    const int token,
    const int kind,
    const int head,
    const int dim,
    const int kv_heads,
    const int head_dim,
    const CausalScalar value) {
  CausalScalar* block = vnext_vllm_block_pointer(block_pointers, block_count, token);
  if (block == nullptr) return;
  const int token_offset = token % VNEXT_VLLM_BLOCK_TOKENS;
  const long long offset =
      kind == 0
          ? vnext_vllm_k_offset(token_offset, head, dim, head_dim)
          : vnext_vllm_v_offset(token_offset, head, dim, kv_heads, head_dim);
  block[offset] = value;
}

__device__ __forceinline__ float vnext_load_vllm_kv(
    const unsigned long long* __restrict__ block_pointers,
    const int block_count,
    const int token,
    const int kind,
    const int head,
    const int dim,
    const int kv_heads,
    const int head_dim) {
  const CausalScalar* block =
      vnext_vllm_block_pointer(block_pointers, block_count, token);
  if (block == nullptr) return 0.0f;
  const int token_offset = token % VNEXT_VLLM_BLOCK_TOKENS;
  const long long offset =
      kind == 0
          ? vnext_vllm_k_offset(token_offset, head, dim, head_dim)
          : vnext_vllm_v_offset(token_offset, head, dim, kv_heads, head_dim);
  return causal_float(block[offset]);
}

__device__ __forceinline__ void vnext_store_prepared_value(
    CausalScalar* __restrict__ query,
    const unsigned long long* __restrict__ page_pointers,
    const int page_count,
    const int page_elements,
    const int kv_layout,
    const bool is_query,
    const int token,
    const int absolute_position,
    const int head,
    const int dim,
    const int query_heads,
    const int kv_heads,
    const int head_dim,
    const float value) {
  const CausalScalar converted = causal_round(value);
  if (is_query) {
    query[((long long)token * query_heads + head) * head_dim + dim] = converted;
  } else if (kv_layout != 0) {
    vnext_store_vllm_kv(page_pointers, page_count, absolute_position, 0, head,
                        dim, kv_heads, head_dim, converted);
  } else {
    vnext_store_kv(page_pointers, page_count, page_elements, absolute_position,
                   0, head, dim, kv_heads, head_dim, converted);
  }
}

#define VNEXT_PREPARE_PARAMETERS \
    const CausalScalar* __restrict__ query_raw, \
    const CausalScalar* __restrict__ key_raw, \
    const CausalScalar* __restrict__ value_raw, \
    const CausalScalar* __restrict__ query_norm_weight, \
    const CausalScalar* __restrict__ key_norm_weight, \
    CausalScalar* __restrict__ query, \
    const int* __restrict__ control, \
    const unsigned long long* __restrict__ page_pointers, \
    const int page_elements, \
    const int kv_layout, \
    const int query_heads, \
    const int kv_heads, \
    const int head_dim, \
    const int rope_dim, \
    const int rope_frequency_denominator, \
    const int rope_pair_offset, \
    const int query_projection_stride, \
    const int query_head_stride, \
    const int kv_projection_stride, \
    const float epsilon, \
    const float rope_theta, \
    const int rope_interleaved, \
    const int value_rms_norm, \
    const unsigned long long binding_slot_bytes, \
    const CausalScalar* __restrict__ explicit_cos, \
    const CausalScalar* __restrict__ explicit_sin, \
    const int qsa
#define VNEXT_PREPARE_INPUTS \
    query_raw, key_raw, value_raw, query_norm_weight, key_norm_weight, \
    query, control, page_pointers, page_elements, kv_layout, \
    query_heads, kv_heads, head_dim, rope_dim, rope_frequency_denominator, \
    rope_pair_offset, query_projection_stride, query_head_stride, kv_projection_stride, epsilon, \
    rope_theta, rope_interleaved, value_rms_norm, binding_slot_bytes, explicit_cos, \
    explicit_sin, qsa

template<bool ThreeAxis>
__device__ __forceinline__ void vnext_prepare_rows(
    VNEXT_PREPARE_PARAMETERS, const int* axis_offsets, int height_pairs, int width_pairs) {

  const int participant = blockIdx.z;
  if (binding_slot_bytes != 0) {
    control = vnext_participant_control(
        control, binding_slot_bytes, participant);
    page_pointers = reinterpret_cast<const unsigned long long*>(
        reinterpret_cast<const char*>(page_pointers) +
        (unsigned long long)participant * binding_slot_bytes);
  }
  const int packed_token_start = binding_slot_bytes == 0 ? 0 : control[4];
  const int page_count = control[0];
  const int position_start = control[1];
  const int tokens = control[2];
  const int token = blockIdx.x;
  const int packed_token = packed_token_start + token;
  const int combined_head = blockIdx.y;
  const int lane = threadIdx.x;
  const int total_heads = query_heads + 2 * kv_heads;
  if (token >= tokens || combined_head >= total_heads || lane >= VNEXT_WARP_SIZE)
    return;

  const bool is_query = combined_head < query_heads;
  const bool is_key = !is_query && combined_head < query_heads + kv_heads;
  const int head = is_query
                       ? combined_head
                       : (is_key ? combined_head - query_heads
                                 : combined_head - query_heads - kv_heads);
  const int absolute_position = position_start + token;

  if (!is_query && !is_key) {
    const CausalScalar* source =
        value_raw + (long long)packed_token * kv_projection_stride +
        head * head_dim;
    float norm_scale = 1.0f;
    if (value_rms_norm != 0) {
      float sum_squares = 0.0f;
      for (int dim = lane; dim < head_dim; dim += VNEXT_WARP_SIZE) {
        const float value = causal_float(source[dim]);
        sum_squares += value * value;
      }
      sum_squares = warp_reduce_sum(sum_squares);
      norm_scale = rsqrtf(sum_squares / (float)head_dim + epsilon);
    }
    for (int dim = lane; dim < head_dim; dim += VNEXT_WARP_SIZE) {
      const CausalScalar value =
          value_rms_norm != 0
              ? causal_round(causal_float(source[dim]) * norm_scale)
              : source[dim];
      if (kv_layout != 0) {
        vnext_store_vllm_kv(page_pointers, page_count, absolute_position, 1,
                            head, dim, kv_heads, head_dim, value);
      } else {
        vnext_store_kv(page_pointers, page_count, page_elements,
                       absolute_position, 1, head, dim, kv_heads, head_dim,
                       value);
      }
    }
    return;
  }

  const CausalScalar* source = is_query
                             ? query_raw +
                                   (long long)packed_token *
                                       query_projection_stride +
                                   head * query_head_stride
                             : key_raw +
                                   (long long)packed_token *
                                       kv_projection_stride +
                                   head * head_dim;
  const CausalScalar* weight = is_query ? query_norm_weight : key_norm_weight;
  float sum_squares = 0.0f;
  for (int dim = lane; dim < head_dim; dim += VNEXT_WARP_SIZE) {
    const float value = causal_float(source[dim]);
    sum_squares += value * value;
  }
  sum_squares = warp_reduce_sum(sum_squares);
  const float norm_scale = rsqrtf(sum_squares / (float)head_dim + epsilon);
  // Packed offsets follow packed Q/K rows. For a participant-local launch
  // packed_token is the local token and the offset pointer is already sliced.
  // M-RoPE affects the Q/K phase only: physical KV writes use absolute_position.
  const auto rotary_position = [&](int pair) -> float {
    if constexpr (ThreeAxis) {
      const int lane_axis = pair % 3;
      const int slot = pair / 3;
      const bool spatial = (lane_axis == 1 && slot < height_pairs) ||
                           (lane_axis == 2 && slot < width_pairs);
      const int axis = spatial ? lane_axis : 0;
      return float((long long)absolute_position + axis_offsets[(long long)packed_token * 3 + axis]);
    }
    return float(absolute_position);
  };
  const int half_rope = rope_dim / 2;
  // QSA stores the zero-centered Q/K norm coefficient directly in BF16.
  // Round the normalized Q/K before the separate partial rotary operation.
  auto normalized = [&](int channel) {
    float x = causal_float(source[channel]) * norm_scale;
    float coefficient = causal_float(weight[channel]);
    return qsa ? causal_float(causal_round(x * (1.0f + coefficient)))
               : x * coefficient;
  };

  if (rope_interleaved != 0) {
    for (int pair = lane; pair < half_rope; pair += VNEXT_WARP_SIZE) {
      const int low = 2 * pair;
      const int high = low + 1;
      const float x0 = normalized(low);
      const float x1 = normalized(high);
      const float exponent =
          -(2.0f * pair) / (float)rope_frequency_denominator;
      const float angle =
          rotary_position(pair) * powf(rope_theta, exponent);
      float sine = 0.0f;
      float cosine = 0.0f;
      sincosf(angle, &sine, &cosine);
      if (qsa) {
        cosine = causal_float(causal_round(cosine));
        sine = causal_float(causal_round(sine));
      }
      vnext_store_prepared_value(
          query, page_pointers, page_count, page_elements, kv_layout, is_query,
          packed_token, absolute_position, head, low, query_heads, kv_heads,
          head_dim, x0 * cosine - x1 * sine);
      vnext_store_prepared_value(
          query, page_pointers, page_count, page_elements, kv_layout, is_query,
          packed_token, absolute_position, head, high, query_heads, kv_heads,
          head_dim, x1 * cosine + x0 * sine);
    }
  } else {
    for (int pair = lane; pair < half_rope; pair += VNEXT_WARP_SIZE) {
      const int low = pair;
      // Pair geometry is resolved from the operation contract: ordinary
      // partial RoPE splits the active prefix, while proportional RoPE
      // splits the full head with inactive frequencies left unrotated.
      const int high = pair + rope_pair_offset;
      const float x0 = normalized(low);
      const float x1 = normalized(high);
      const float exponent =
          -(2.0f * pair) / (float)rope_frequency_denominator;
      const float angle =
          rotary_position(pair) * powf(rope_theta, exponent);
      float sine = 0.0f;
      float cosine = 0.0f;
      if (explicit_cos != nullptr) {
        // Tables address this participant's immediate rows. The physical
        // absolute_position continues to own paged-KV addressing and causality.
        cosine = causal_float(explicit_cos[(long long)token * half_rope + pair]);
        sine = causal_float(explicit_sin[(long long)token * half_rope + pair]);
      } else {
        sincosf(angle, &sine, &cosine);
      }
      if (qsa) {
        cosine = causal_float(causal_round(cosine));
        sine = causal_float(causal_round(sine));
      }
      vnext_store_prepared_value(
          query, page_pointers, page_count, page_elements, kv_layout, is_query,
          packed_token, absolute_position, head, low, query_heads, kv_heads,
          head_dim, x0 * cosine - x1 * sine);
      vnext_store_prepared_value(
          query, page_pointers, page_count, page_elements, kv_layout, is_query,
          packed_token, absolute_position, head, high, query_heads, kv_heads,
          head_dim, x1 * cosine + x0 * sine);
    }
  }

  for (int dim = lane; dim < head_dim; dim += VNEXT_WARP_SIZE) {
    const bool rotated = rope_interleaved != 0
                             ? dim < rope_dim
                             : dim < half_rope ||
                                   (dim >= rope_pair_offset &&
                                    dim < rope_pair_offset + half_rope);
    if (rotated) {
      continue;
    }
    const float value = normalized(dim);
    vnext_store_prepared_value(
        query, page_pointers, page_count, page_elements, kv_layout, is_query,
        packed_token, absolute_position, head, dim, query_heads, kv_heads,
        head_dim, value);
  }
}

extern "C" __global__ void vnext_causal_prepare_f16(VNEXT_PREPARE_PARAMETERS) {
  vnext_prepare_rows<false>(VNEXT_PREPARE_INPUTS, nullptr, 0, 0);
}

#ifdef FERRUM_QSA_INDEXED_BF16
extern "C" __global__ void vnext_causal_prepare_mrope_bf16(
    VNEXT_PREPARE_PARAMETERS, const int* offsets, int height_pairs, int width_pairs) {
  vnext_prepare_rows<true>(VNEXT_PREPARE_INPUTS, offsets, height_pairs, width_pairs);
}
#endif
#undef VNEXT_PREPARE_PARAMETERS
#undef VNEXT_PREPARE_INPUTS

// A fixed decode geometry lets the compiler keep one query and one PV
// accumulator per dimension in registers and resolve the layout outside the
// KV loop. Keep the generic scan as the single source of reduction order.
template<bool Indexed, int FixedHead = 0, bool Addressed = false>
static __device__ __forceinline__ void causal_attention_scan(
    const CausalScalar* __restrict__ query,
    const CausalScalar* __restrict__ query_raw,
    const int* __restrict__ control,
    const unsigned long long* __restrict__ page_pointers,
    CausalScalar* __restrict__ output,
    const int page_elements,
    const int runtime_layout,
    const int query_heads,
    const int kv_heads,
    const int runtime_head,
    const int query_projection_stride,
    const int output_gate,
    const float attention_scale,
    const int sliding_window,
    const unsigned long long binding_slot_bytes,
    const uint32_t* selected_groups, const int group_size, const int mask_words) {
  static_assert(FixedHead % VNEXT_WARP_SIZE == 0);
  constexpr int chunks =
      FixedHead ? FixedHead / VNEXT_WARP_SIZE : VNEXT_MAX_HEAD_CHUNKS;
  const int head_dim = FixedHead ? FixedHead : runtime_head;
  const int participant = blockIdx.z;
  if (binding_slot_bytes != 0) {
    control = vnext_participant_control(
        control, binding_slot_bytes, participant);
    page_pointers = reinterpret_cast<const unsigned long long*>(
        reinterpret_cast<const char*>(page_pointers) +
        (unsigned long long)participant * binding_slot_bytes);
  }
  const int packed_token_start = binding_slot_bytes == 0 ? 0 : control[4];
  const int page_count = control[0];
  const int position_start = control[1];
  const int tokens = control[2];
  const int token = blockIdx.x;
  const int packed_token = packed_token_start + token;
  const int query_head = blockIdx.y;
  const int lane = threadIdx.x % VNEXT_WARP_SIZE;
  const int warp = threadIdx.x / VNEXT_WARP_SIZE;
  if (token >= tokens || query_head >= query_heads)
    return;

  const int kv_head = query_head / (query_heads / kv_heads);
  const int absolute_position = position_start + token;
  const int key_start =
      sliding_window > 0
          ? max(0, absolute_position - sliding_window + 1)
          : 0;
  // Single-token launches may use 16 warps to scan independent KV positions.
  // Short contexts retain the original one-warp arithmetic. Each partial and
  // the final softmax/PV merge remain F32; only the final output is F16.
  const int warps = blockDim.x == 16 * VNEXT_WARP_SIZE &&
                            (head_dim == 64 || head_dim == 128 || head_dim == 256) &&
                            (long long)absolute_position - key_start + 1 >= 256
                        ? 16
                        : 1;
  if (warp >= warps) return;
  float query_values[chunks];
  float accumulated[chunks];

#pragma unroll
  for (int chunk = 0; chunk < chunks; ++chunk) {
    const int dim = lane + chunk * VNEXT_WARP_SIZE;
    query_values[chunk] =
        dim < head_dim
            ? causal_float(query[((long long)packed_token * query_heads +
                                  query_head) *
                                     head_dim +
                                 dim])
            : 0.0f;
    accumulated[chunk] = 0.0f;
  }

  float running_max = -CUDART_INF_F;
  float running_sum = 0.0f;
  for (long long key_position = (long long)key_start + warp;
       key_position <= absolute_position; key_position += warps) {
    if constexpr (Indexed) {
      const long long group = key_position / group_size;
      const long long completed_groups = ((long long)absolute_position + 1) / group_size;
      if (group < completed_groups) {
        const uint32_t word = selected_groups[(long long)packed_token * mask_words + group / 32];
        if ((word & (1u << (group % 32))) == 0) continue;
      }
    }
    // Resolve a block once for all K and V channels. A 32-channel step
    // advances by 32 full token columns in both addressed layouts because
    // a warp covers an integral number of K packs.
    const CausalScalar* keys = nullptr;
    const CausalScalar* values = nullptr;
    if constexpr (Addressed) {
      static_assert(VNEXT_WARP_SIZE % VNEXT_VLLM_K_PACK == 0);
      const auto* block = vnext_vllm_block_pointer(page_pointers, page_count, key_position);
      if (block) {
        const int offset = key_position % VNEXT_VLLM_BLOCK_TOKENS;
        keys = block + vnext_vllm_k_offset(offset, kv_head, lane, head_dim);
        values = block + vnext_vllm_v_offset(offset, kv_head, lane, kv_heads, head_dim);
      }
    } else if constexpr (FixedHead != 0) {
      // The aligned token-major specialization never straddles a page.
      keys = vnext_paged_element(page_pointers, page_count, page_elements,
          vnext_kv_element_index(key_position, 0, kv_head, lane, kv_heads, head_dim));
      values = vnext_paged_element(page_pointers, page_count, page_elements,
          vnext_kv_element_index(key_position, 1, kv_head, lane, kv_heads, head_dim));
    }
    const auto load_channel = [&](int kind, int chunk) {
      if constexpr (FixedHead != 0) {
        constexpr int stride =
            VNEXT_WARP_SIZE * (Addressed ? VNEXT_VLLM_BLOCK_TOKENS : 1);
        const auto* row = kind == 0 ? keys : values;
        return row ? causal_float(row[chunk * stride]) : 0.0f;
      } else {
        const int dim = lane + chunk * VNEXT_WARP_SIZE;
        return runtime_layout != 0
                   ? vnext_load_vllm_kv(page_pointers, page_count, key_position,
                                        kind, kv_head, dim, kv_heads, head_dim)
                   : vnext_load_kv(page_pointers, page_count, page_elements,
                                   key_position, kind, kv_head, dim, kv_heads,
                                   head_dim);
      }
    };
    float partial_dot = 0.0f;
#pragma unroll
    for (int chunk = 0; chunk < chunks; ++chunk) {
      const int dim = lane + chunk * VNEXT_WARP_SIZE;
      if (dim < head_dim) {
        const float key = load_channel(0, chunk);
        partial_dot += query_values[chunk] * key;
      }
    }
    const float score = warp_reduce_sum(partial_dot) * attention_scale;
    const float next_max = fmaxf(running_max, score);
    const float previous_scale =
        isinf(running_max) ? 0.0f : expf(running_max - next_max);
    const float value_scale = expf(score - next_max);
    running_sum = running_sum * previous_scale + value_scale;
#pragma unroll
    for (int chunk = 0; chunk < chunks; ++chunk) {
      const int dim = lane + chunk * VNEXT_WARP_SIZE;
      if (dim < head_dim) {
        const float value = load_channel(1, chunk);
        accumulated[chunk] = accumulated[chunk] * previous_scale +
                             value * value_scale;
      }
    }
    running_max = next_max;
  }

  if (warps > 1) {
    // One CTA-local row per warp: [max, sum, unnormalized PV...]. The launcher
    // reserves exactly warps * (head_dim + 2) * sizeof(float) shared bytes.
    extern __shared__ float partials[];
    const int stride = head_dim + 2;
    float* partial = partials + warp * stride;
    if (lane == 0) {
      partial[0] = running_max;
      partial[1] = running_sum;
    }
#pragma unroll
    for (int chunk = 0; chunk < chunks; ++chunk) {
      const int dim = lane + chunk * VNEXT_WARP_SIZE;
      if (dim < head_dim) partial[2 + dim] = accumulated[chunk];
    }
    __syncthreads();
    if (warp != 0) return;
    running_max = -CUDART_INF_F;
    for (int part = 0; part < warps; ++part) {
      if (partials[part * stride + 1] != 0.0f)
        running_max = fmaxf(running_max, partials[part * stride]);
    }
    running_sum = 0.0f;
#pragma unroll
    for (int chunk = 0; chunk < chunks; ++chunk)
      accumulated[chunk] = 0.0f;
    for (int part = 0; part < warps; ++part) {
      const float* row = partials + part * stride;
      if (row[1] == 0.0f) continue;
      const float scale = expf(row[0] - running_max);
      running_sum += row[1] * scale;
#pragma unroll
      for (int chunk = 0; chunk < chunks; ++chunk) {
        const int dim = lane + chunk * VNEXT_WARP_SIZE;
        if (dim < head_dim) accumulated[chunk] += row[2 + dim] * scale;
      }
    }
  }

  const float inverse_sum = 1.0f / running_sum;
#pragma unroll
  for (int chunk = 0; chunk < chunks; ++chunk) {
    const int dim = lane + chunk * VNEXT_WARP_SIZE;
    if (dim < head_dim) {
      float value = accumulated[chunk] * inverse_sum;
      if (output_gate != 0) {
        const long long gate_index =
            (long long)packed_token * query_projection_stride +
            query_head * (2 * head_dim) + head_dim + dim;
        const float gate = causal_float(query_raw[gate_index]);
        value *= 1.0f / (1.0f + expf(-gate));
      }
      output[((long long)packed_token * query_heads + query_head) * head_dim +
             dim] = causal_round(value);
    }
  }
}

extern "C" __global__ void vnext_causal_attention_f16(
    const CausalScalar* __restrict__ query,
    const CausalScalar* __restrict__ query_raw,
    const int* __restrict__ control,
    const unsigned long long* __restrict__ page_pointers,
    CausalScalar* __restrict__ output,
    const int page_elements,
    const int kv_layout,
    const int query_heads,
    const int kv_heads,
    const int head_dim,
    const int query_projection_stride,
    const int output_gate,
    const float attention_scale,
    const int sliding_window,
    const unsigned long long binding_slot_bytes) {
  if (head_dim == 256 && blockDim.x == 16 * VNEXT_WARP_SIZE) {
    if (kv_layout != 0) {
      return causal_attention_scan<false, 256, true>(query, query_raw, control,
          page_pointers, output, page_elements, kv_layout, query_heads, kv_heads,
          head_dim, query_projection_stride, output_gate, attention_scale,
          sliding_window, binding_slot_bytes, nullptr, 0, 0);
    }
    if (page_elements > 0 && page_elements % 256 == 0) {
      return causal_attention_scan<false, 256>(query, query_raw, control,
          page_pointers, output, page_elements, kv_layout, query_heads, kv_heads,
          head_dim, query_projection_stride, output_gate, attention_scale,
          sliding_window, binding_slot_bytes, nullptr, 0, 0);
    }
  }
  causal_attention_scan<false>(query, query_raw, control, page_pointers, output, page_elements,
      kv_layout, query_heads, kv_heads, head_dim, query_projection_stride,
      output_gate, attention_scale, sliding_window, binding_slot_bytes, nullptr, 0, 0);
}

#ifdef FERRUM_QSA_INDEXED_BF16
extern "C" __global__ void vnext_qsa_indexed_attention_bf16(
    const CausalScalar* __restrict__ query,
    const CausalScalar* __restrict__ query_raw,
    const int* __restrict__ control,
    const unsigned long long* __restrict__ page_pointers,
    CausalScalar* __restrict__ output,
    const int page_elements,
    const int kv_layout,
    const int query_heads,
    const int kv_heads,
    const int head_dim,
    const int query_projection_stride,
    const int output_gate,
    const float attention_scale,
    const int sliding_window,
    const unsigned long long binding_slot_bytes,
    const uint32_t* __restrict__ selected_groups, const int group_size, const int mask_words) {
  causal_attention_scan<true>(query, query_raw, control, page_pointers, output, page_elements,
      kv_layout, query_heads, kv_heads, head_dim, query_projection_stride,
      output_gate, attention_scale, sliding_window, binding_slot_bytes, selected_groups, group_size, mask_words);
}
#endif

// INT8 KV uses independent token-major I8 payload and F32 scale page tables.
// The scale table follows control[0] payload pointers. Its length follows from
// the source frontier and KV head count. control[5] is exclusively an atomic
// numerical error flag, reset by the binding upload on every invocation.
__device__ __forceinline__ float* vnext_int8_scale_pointer(
    const unsigned long long* tables, const int* control,
    const int page_bytes, const int kv_heads, const long long row) {
  const int scale_page_elements = page_bytes / sizeof(float);
  const long long page = row / scale_page_elements;
  const long long scale_rows = (long long)control[3] * 2 * kv_heads;
  const long long scale_pages = (scale_rows + scale_page_elements - 1) / scale_page_elements;
  if (page < 0 || page >= scale_pages) return nullptr;
  return reinterpret_cast<float*>(static_cast<uintptr_t>(
      tables[control[0] + page])) + row % scale_page_elements;
}

__device__ __forceinline__ signed char* vnext_int8_payload_pointer(
    const unsigned long long* tables, const int* control,
    const int page_bytes, const long long element) {
  const long long page = element / page_bytes;
  if (page < 0 || page >= control[0]) return nullptr;
  return reinterpret_cast<signed char*>(static_cast<uintptr_t>(tables[page])) +
         element % page_bytes;
}

__device__ __forceinline__ float vnext_load_int8_kv(
    const unsigned long long* tables, const int* control,
    const int page_bytes, const int token, const int kind, const int head,
    const int dim, const int kv_heads, const int head_dim) {
  const long long row = ((long long)token * 2 + kind) * kv_heads + head;
  const float* scale = vnext_int8_scale_pointer(tables, control, page_bytes, kv_heads, row);
  const signed char* value = vnext_int8_payload_pointer(
      tables, control, page_bytes, row * head_dim + dim);
  return scale != nullptr && value != nullptr ? *scale * (float)*value : 0.0f;
}

extern "C" __global__ void vnext_causal_prepare_int8_kv(
    const CausalScalar* __restrict__ query_raw,
    const CausalScalar* __restrict__ key_raw,
    const CausalScalar* __restrict__ value_raw,
    const CausalScalar* __restrict__ query_norm_weight,
    const CausalScalar* __restrict__ key_norm_weight,
    CausalScalar* __restrict__ query,
    const int* __restrict__ control,
    const unsigned long long* __restrict__ page_pointers,
    const int page_bytes, const int kv_layout,
    const int query_heads, const int kv_heads, const int head_dim,
    const int rope_dim, const int rope_frequency_denominator,
    const int rope_pair_offset, const int query_projection_stride,
    const int query_head_stride, const int kv_projection_stride,
    const float epsilon, const float rope_theta, const int rope_interleaved,
    const int value_rms_norm, const unsigned long long binding_slot_bytes) {
  if (binding_slot_bytes != 0) {
    control = vnext_participant_control(control, binding_slot_bytes, blockIdx.z);
    page_pointers = reinterpret_cast<const unsigned long long*>(
        reinterpret_cast<const char*>(page_pointers) +
        (unsigned long long)blockIdx.z * binding_slot_bytes);
  }
  const int token = blockIdx.x;
  const int combined_head = blockIdx.y;
  const int lane = threadIdx.x;
  if (token >= control[2] || combined_head >= query_heads + 2 * kv_heads ||
      lane >= VNEXT_WARP_SIZE) return;
  const int packed_token = (binding_slot_bytes == 0 ? 0 : control[4]) + token;
  const int position = control[1] + token;
  const bool is_query = combined_head < query_heads;
  const bool is_key = !is_query && combined_head < query_heads + kv_heads;
  const int head = is_query ? combined_head :
      combined_head - query_heads - (is_key ? 0 : kv_heads);
  const CausalScalar* source = is_query
      ? query_raw + (long long)packed_token * query_projection_stride + head * query_head_stride
      : (is_key ? key_raw : value_raw) +
          (long long)packed_token * kv_projection_stride + head * head_dim;
  const CausalScalar* weight = is_query ? query_norm_weight : key_norm_weight;
  float norm_scale = 1.0f;
  if (is_query || is_key || value_rms_norm != 0) {
    float sum_squares = 0.0f;
    for (int dim = lane; dim < head_dim; dim += VNEXT_WARP_SIZE) {
      const float value = causal_float(source[dim]);
      sum_squares += value * value;
    }
    norm_scale = rsqrtf(warp_reduce_sum(sum_squares) / (float)head_dim + epsilon);
  }
  float values[VNEXT_MAX_HEAD_CHUNKS];
  float maximum = 0.0f;
  bool invalid = false;
#pragma unroll
  for (int chunk = 0; chunk < VNEXT_MAX_HEAD_CHUNKS; ++chunk) {
    const int dim = lane + chunk * VNEXT_WARP_SIZE;
    float value = 0.0f;
    if (dim < head_dim) {
      value = causal_float(source[dim]) * norm_scale;
      if (is_query || is_key) {
        value *= causal_float(weight[dim]);
        const int half_rope = rope_dim / 2;
        const bool high = rope_interleaved != 0 ? (dim % 2 != 0) : dim >= rope_pair_offset;
        const int pair = rope_interleaved != 0 ? dim / 2 : (high ? dim - rope_pair_offset : dim);
        const bool rotated = rope_interleaved != 0 ? dim < rope_dim :
            dim < half_rope || (dim >= rope_pair_offset && dim < rope_pair_offset + half_rope);
        if (rotated) {
          const int low_dim = rope_interleaved != 0 ? pair * 2 : pair;
          const int high_dim = rope_interleaved != 0 ? low_dim + 1 : pair + rope_pair_offset;
          const float x0 = causal_float(source[low_dim]) * norm_scale * causal_float(weight[low_dim]);
          const float x1 = causal_float(source[high_dim]) * norm_scale * causal_float(weight[high_dim]);
          const float angle = position * powf(rope_theta, -(2.0f * pair) / (float)rope_frequency_denominator);
          float sine, cosine;
          sincosf(angle, &sine, &cosine);
          value = high ? x1 * cosine + x0 * sine : x0 * cosine - x1 * sine;
        }
      }
      // Preserve the established F16 KV write boundary before quantization.
      value = causal_float(causal_round(value));
      invalid |= !isfinite(value);
      maximum = fmaxf(maximum, fabsf(value));
    }
    values[chunk] = value;
  }
  if (__any_sync(0xffffffff, invalid)) {
    if (lane == 0) atomicOr(reinterpret_cast<unsigned int*>(const_cast<int*>(control + 5)), 0x80000000u);
    return;
  }
  if (is_query) {
#pragma unroll
    for (int chunk = 0; chunk < VNEXT_MAX_HEAD_CHUNKS; ++chunk) {
      const int dim = lane + chunk * VNEXT_WARP_SIZE;
      if (dim < head_dim)
        query[((long long)packed_token * query_heads + head) * head_dim + dim] = causal_round(values[chunk]);
    }
    return;
  }
  for (int offset = VNEXT_WARP_SIZE / 2; offset > 0; offset /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
  const float scale = maximum == 0.0f ? 1.0f : __fdiv_rn(maximum, 127.0f);
  const long long row = ((long long)position * 2 + (is_key ? 0 : 1)) * kv_heads + head;
  float* scale_destination = vnext_int8_scale_pointer(page_pointers, control, page_bytes, kv_heads, row);
  if (lane == 0 && scale_destination != nullptr) *scale_destination = scale;
#pragma unroll
  for (int chunk = 0; chunk < VNEXT_MAX_HEAD_CHUNKS; ++chunk) {
    const int dim = lane + chunk * VNEXT_WARP_SIZE;
    if (dim < head_dim) {
      signed char* destination = vnext_int8_payload_pointer(page_pointers, control, page_bytes, row * head_dim + dim);
      if (destination != nullptr) {
        const float rounded_input = fminf(127.0f, fmaxf(-127.0f, __fdiv_rn(values[chunk], scale)));
        *destination = static_cast<signed char>(__float2int_rn(rounded_input));
      }
    }
  }
}

extern "C" __global__ void vnext_causal_attention_int8_kv(
    const CausalScalar* __restrict__ query,
    const CausalScalar* __restrict__ query_raw,
    const int* __restrict__ control,
    const unsigned long long* __restrict__ page_pointers,
    CausalScalar* __restrict__ output,
    const int page_bytes, const int kv_layout, const int query_heads,
    const int kv_heads, const int head_dim, const int query_projection_stride,
    const int output_gate, const float attention_scale, const int sliding_window,
    const unsigned long long binding_slot_bytes) {
  if (binding_slot_bytes != 0) {
    control = vnext_participant_control(control, binding_slot_bytes, blockIdx.z);
    page_pointers = reinterpret_cast<const unsigned long long*>(
        reinterpret_cast<const char*>(page_pointers) +
        (unsigned long long)blockIdx.z * binding_slot_bytes);
  }
  const int token = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
  if (token >= control[2] || head >= query_heads || lane >= VNEXT_WARP_SIZE) return;
  const int packed_token = (binding_slot_bytes == 0 ? 0 : control[4]) + token;
  const int position = control[1] + token;
  const int kv_head = head / (query_heads / kv_heads);
  float q[VNEXT_MAX_HEAD_CHUNKS], accumulated[VNEXT_MAX_HEAD_CHUNKS];
#pragma unroll
  for (int chunk = 0; chunk < VNEXT_MAX_HEAD_CHUNKS; ++chunk) {
    const int dim = lane + chunk * VNEXT_WARP_SIZE;
    q[chunk] = dim < head_dim ? causal_float(query[((long long)packed_token * query_heads + head) * head_dim + dim]) : 0.0f;
    accumulated[chunk] = 0.0f;
  }
  float running_max = -CUDART_INF_F, running_sum = 0.0f;
  const int begin = sliding_window > 0 ? max(0, position - sliding_window + 1) : 0;
  for (int previous = begin; previous <= position; ++previous) {
    float dot = 0.0f;
#pragma unroll
    for (int chunk = 0; chunk < VNEXT_MAX_HEAD_CHUNKS; ++chunk) {
      const int dim = lane + chunk * VNEXT_WARP_SIZE;
      if (dim < head_dim)
        dot += q[chunk] * vnext_load_int8_kv(page_pointers, control, page_bytes, previous, 0, kv_head, dim, kv_heads, head_dim);
    }
    const float score = warp_reduce_sum(dot) * attention_scale;
    const float next_max = fmaxf(running_max, score);
    const float previous_scale = isinf(running_max) ? 0.0f : expf(running_max - next_max);
    const float next_scale = expf(score - next_max);
    running_sum = running_sum * previous_scale + next_scale;
#pragma unroll
    for (int chunk = 0; chunk < VNEXT_MAX_HEAD_CHUNKS; ++chunk) {
      const int dim = lane + chunk * VNEXT_WARP_SIZE;
      if (dim < head_dim)
        accumulated[chunk] = accumulated[chunk] * previous_scale + next_scale *
            vnext_load_int8_kv(page_pointers, control, page_bytes, previous, 1, kv_head, dim, kv_heads, head_dim);
    }
    running_max = next_max;
  }
  const float inverse_sum = 1.0f / running_sum;
#pragma unroll
  for (int chunk = 0; chunk < VNEXT_MAX_HEAD_CHUNKS; ++chunk) {
    const int dim = lane + chunk * VNEXT_WARP_SIZE;
    if (dim < head_dim) {
      float value = accumulated[chunk] * inverse_sum;
      if (output_gate != 0) {
        const float gate = causal_float(query_raw[(long long)packed_token * query_projection_stride + head * 2 * head_dim + head_dim + dim]);
        value *= 1.0f / (1.0f + expf(-gate));
      }
      output[((long long)packed_token * query_heads + head) * head_dim + dim] = causal_round(value);
    }
  }
}

// Decode-oriented grouped-query fallback. One block owns one packed query
// token and one KV head; its warps own the GQA query heads that share that KV
// head. K/V are loaded once per tile into shared memory instead of once per Q
// head. This follows the same packed-token/KV-head launch decomposition as
// vLLM unified attention while retaining Ferrum's two supported cache layouts.
extern "C" __global__ void vnext_causal_attention_grouped_f16(
    const CausalScalar* __restrict__ query,
    const CausalScalar* __restrict__ query_raw,
    const int* __restrict__ control,
    const unsigned long long* __restrict__ page_pointers,
    CausalScalar* __restrict__ output,
    const int page_elements,
    const int kv_layout,
    const int query_heads,
    const int kv_heads,
    const int head_dim,
    const int query_projection_stride,
    const int output_gate,
    const float attention_scale,
    const int sliding_window,
    const unsigned long long binding_slot_bytes,
    const int packed_participant_count) {
  const int packed_token = (int)blockIdx.x;
  int local_token = packed_token;
  if (binding_slot_bytes != 0) {
    const int participant = vnext_packed_participant(
        control, binding_slot_bytes, packed_participant_count, packed_token);
    if (participant < 0) return;
    control = vnext_participant_control(
        control, binding_slot_bytes, participant);
    page_pointers = reinterpret_cast<const unsigned long long*>(
        reinterpret_cast<const char*>(page_pointers) +
        (unsigned long long)participant * binding_slot_bytes);
    local_token = packed_token - control[4];
  }

  if (kv_heads <= 0 || query_heads % kv_heads != 0) return;
  const int queries_per_kv = query_heads / kv_heads;
  const int query_in_group = threadIdx.x / VNEXT_WARP_SIZE;
  const int lane = threadIdx.x % VNEXT_WARP_SIZE;
  const int kv_head = (int)blockIdx.y;
  if (query_in_group >= queries_per_kv || kv_head >= kv_heads) return;

  const int page_count = control[0];
  const int position_start = control[1];
  const int tokens = control[2];
  if (local_token < 0 || local_token >= tokens) return;

  const int query_head = kv_head * queries_per_kv + query_in_group;
  const int absolute_position = position_start + local_token;
  float query_values[VNEXT_MAX_HEAD_CHUNKS];
  float accumulated[VNEXT_MAX_HEAD_CHUNKS];

#pragma unroll
  for (int chunk = 0; chunk < VNEXT_MAX_HEAD_CHUNKS; ++chunk) {
    const int dim = lane + chunk * VNEXT_WARP_SIZE;
    query_values[chunk] =
        dim < head_dim
            ? causal_float(query[((long long)packed_token * query_heads +
                                  query_head) *
                                     head_dim +
                                 dim])
            : 0.0f;
    accumulated[chunk] = 0.0f;
  }

  extern __shared__ CausalScalar grouped_kv_tile[];
  const int kv_tile_tokens =
      head_dim == 256 && sliding_window == 1024
          ? VNEXT_GROUPED_GEMMA_LOCAL_KV_TILE_TOKENS
          : VNEXT_GROUPED_DEFAULT_KV_TILE_TOKENS;
  CausalScalar* shared_keys = grouped_kv_tile;
  CausalScalar* shared_values =
      grouped_kv_tile + kv_tile_tokens * head_dim;

  float running_max = -CUDART_INF_F;
  float running_sum = 0.0f;
  const int key_start =
      sliding_window > 0
          ? max(0, absolute_position - sliding_window + 1)
          : 0;
  for (int tile_start = key_start; tile_start <= absolute_position;
       tile_start += kv_tile_tokens) {
    const int tile_tokens =
        min(kv_tile_tokens, absolute_position - tile_start + 1);
    const int tile_elements = tile_tokens * head_dim;
    for (int element = threadIdx.x; element < tile_elements;
         element += blockDim.x) {
      const int tile_token = element / head_dim;
      const int dim = element - tile_token * head_dim;
      const int key_position = tile_start + tile_token;
      const float key =
          kv_layout != 0
              ? vnext_load_vllm_kv(page_pointers, page_count, key_position, 0,
                                   kv_head, dim, kv_heads, head_dim)
              : vnext_load_kv(page_pointers, page_count, page_elements,
                              key_position, 0, kv_head, dim, kv_heads,
                              head_dim);
      const float value =
          kv_layout != 0
              ? vnext_load_vllm_kv(page_pointers, page_count, key_position, 1,
                                   kv_head, dim, kv_heads, head_dim)
              : vnext_load_kv(page_pointers, page_count, page_elements,
                              key_position, 1, kv_head, dim, kv_heads,
                              head_dim);
      shared_keys[element] = causal_round(key);
      shared_values[element] = causal_round(value);
    }
    __syncthreads();

    for (int tile_token = 0; tile_token < tile_tokens; ++tile_token) {
      float partial_dot = 0.0f;
#pragma unroll
      for (int chunk = 0; chunk < VNEXT_MAX_HEAD_CHUNKS; ++chunk) {
        const int dim = lane + chunk * VNEXT_WARP_SIZE;
        if (dim < head_dim) {
          partial_dot +=
              query_values[chunk] *
              causal_float(shared_keys[tile_token * head_dim + dim]);
        }
      }
      const float score = warp_reduce_sum(partial_dot) * attention_scale;
      const float next_max = fmaxf(running_max, score);
      float previous_scale = 0.0f;
      float value_scale = 0.0f;
      if (lane == 0) {
        previous_scale =
            isinf(running_max) ? 0.0f : expf(running_max - next_max);
        value_scale = expf(score - next_max);
      }
      previous_scale = __shfl_sync(0xffffffff, previous_scale, 0);
      value_scale = __shfl_sync(0xffffffff, value_scale, 0);
      running_sum = running_sum * previous_scale + value_scale;
#pragma unroll
      for (int chunk = 0; chunk < VNEXT_MAX_HEAD_CHUNKS; ++chunk) {
        const int dim = lane + chunk * VNEXT_WARP_SIZE;
        if (dim < head_dim) {
          const float value = causal_float(
              shared_values[tile_token * head_dim + dim]);
          accumulated[chunk] = accumulated[chunk] * previous_scale +
                               value * value_scale;
        }
      }
      running_max = next_max;
    }
    __syncthreads();
  }

  const float inverse_sum = 1.0f / running_sum;
#pragma unroll
  for (int chunk = 0; chunk < VNEXT_MAX_HEAD_CHUNKS; ++chunk) {
    const int dim = lane + chunk * VNEXT_WARP_SIZE;
    if (dim < head_dim) {
      float value = accumulated[chunk] * inverse_sum;
      if (output_gate != 0) {
        const long long gate_index =
            (long long)packed_token * query_projection_stride +
            query_head * (2 * head_dim) + head_dim + dim;
        const float gate = causal_float(query_raw[gate_index]);
        value *= 1.0f / (1.0f + expf(-gate));
      }
      output[((long long)packed_token * query_heads + query_head) * head_dim +
             dim] = causal_round(value);
    }
  }
}
