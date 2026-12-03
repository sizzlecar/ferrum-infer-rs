// Fixed-tensor BF16 pointwise bundle. Precise libdevice expf/tanhf and
// separate RN32 operations retain every declared BF16 boundary. This is not
// the CPU libm numerical profile and does not certify deployment parity.
// build.rs compiles this translation unit with --ftz=false --prec-div=true
// --prec-sqrt=true --fmad=false and without --use_fast_math.
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <math.h>
#include <stdint.h>
#include "vnext_batched_f32.cuh"
#include "vnext_gguf_blocks.cuh"

__device__ __forceinline__ float ferrum_silu_exp(float value) {
    return expf(value);
}

__device__ __forceinline__ uint16_t ferrum_bf16_rne(float value) {
    const uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        // NaN classification is contractual; payload preservation is not.
        return static_cast<uint16_t>((bits >> 16) | 0x0040U);
    }
    const uint32_t rounded = bits + 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<uint16_t>(rounded >> 16);
}

__device__ __forceinline__ float ferrum_bf16_decode(uint16_t value) {
    return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

// A single matrix is decoded into invocation scratch. The source remains
// compressed; the core releases scratch after its dependent GEMM completes.
extern "C" __global__ void ferrum_vnext_block_decode_bf16(
    const unsigned char* input, uint16_t* output, uint64_t count,
    unsigned format, unsigned values, unsigned bytes) {
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        const float value = ferrum_gguf_matrix_value(input + (i / values) * bytes, unsigned(i % values), format);
        output[i] = ferrum_bf16_rne(value);
    }
}

// Torch v2.13.0 DistributionTemplates.h contiguous 32-bit launch mapping.
// Geometry is queried from the actual device by the provider. This shares the
// algorithm/mapping, not a claim that toolkit 12.8 headers/flags match Torch's
// deployed cu130 binary bit-for-bit. No global RNG-state allocation exists.
extern "C" __global__ void ferrum_vnext_philox_normal_bf16(
    const uint32_t* words, uint16_t* output, uint64_t elements, uint64_t rounds) {
    const uint64_t seed = static_cast<uint64_t>(words[0]) | (static_cast<uint64_t>(words[1]) << 32);
    const uint64_t offset = static_cast<uint64_t>(words[2]) | (static_cast<uint64_t>(words[3]) << 32);
    const uint64_t thread = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, thread, offset, &state);
    for (uint64_t round = 0; round < rounds; ++round) {
        const float4 values = curand_normal4(&state);
        const uint64_t base = thread + round * stride * 4;
        if (base < elements) output[base] = ferrum_bf16_rne(__fadd_rn(__fmul_rn(values.x, 1.0f), 0.0f));
        if (base + stride < elements) output[base + stride] = ferrum_bf16_rne(__fadd_rn(__fmul_rn(values.y, 1.0f), 0.0f));
        if (base + 2 * stride < elements) output[base + 2 * stride] = ferrum_bf16_rne(__fadd_rn(__fmul_rn(values.z, 1.0f), 0.0f));
        if (base + 3 * stride < elements) output[base + 3 * stride] = ferrum_bf16_rne(__fadd_rn(__fmul_rn(values.w, 1.0f), 0.0f));
    }
}

__device__ __forceinline__ uint16_t ferrum_silu_bf16_value(float x) {
    const float exponential = ferrum_silu_exp(-x);
    const float denominator = __fadd_rn(1.0f, exponential);
    return ferrum_bf16_rne(__fdiv_rn(x, denominator));
}

__device__ __forceinline__ float ferrum_tanh(float x) {
    return tanhf(x);
}

extern "C" __global__ void ferrum_vnext_silu_bf16(
    const uint16_t* input, uint16_t* output, uint64_t elements) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t index = first; index < elements; index += stride) {
        output[index] = ferrum_silu_bf16_value(ferrum_bf16_decode(input[index]));
    }
}

extern "C" __global__ void ferrum_vnext_silu_mul_bf16(
    const uint16_t* gate, const uint16_t* up, uint16_t* output, uint64_t elements) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t index = first; index < elements; index += stride) {
        const uint16_t activated = ferrum_silu_bf16_value(ferrum_bf16_decode(gate[index]));
        output[index] = ferrum_bf16_rne(__fmul_rn(
            ferrum_bf16_decode(activated), ferrum_bf16_decode(up[index])));
    }
}

extern "C" __global__ void ferrum_vnext_tanh_bf16(
    const uint16_t* input, uint16_t* output, uint64_t elements) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t index = first; index < elements; index += stride) {
        output[index] = ferrum_bf16_rne(ferrum_tanh(ferrum_bf16_decode(input[index])));
    }
}

extern "C" __global__ void ferrum_vnext_modulation_scale_bf16(
    const uint16_t* input, const uint16_t* scale, uint16_t* output,
    uint64_t elements, uint64_t width, uint32_t row_broadcast) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t index = first; index < elements; index += stride) {
        const uint64_t parameter = row_broadcast ? index % width : index;
        const uint16_t multiplier = ferrum_bf16_rne(__fadd_rn(1.0f, ferrum_bf16_decode(scale[parameter])));
        output[index] = ferrum_bf16_rne(__fmul_rn(
            ferrum_bf16_decode(input[index]), ferrum_bf16_decode(multiplier)));
    }
}

extern "C" __global__ void ferrum_vnext_gated_residual_bf16(
    const uint16_t* input, const uint16_t* gate, const uint16_t* update, uint16_t* output,
    uint64_t elements, uint64_t width, uint32_t row_broadcast) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t index = first; index < elements; index += stride) {
        const uint64_t parameter = row_broadcast ? index % width : index;
        const uint16_t scaled_update = ferrum_bf16_rne(__fmul_rn(
            ferrum_bf16_decode(gate[parameter]), ferrum_bf16_decode(update[index])));
        output[index] = ferrum_bf16_rne(__fadd_rn(
            ferrum_bf16_decode(input[index]), ferrum_bf16_decode(scaled_update)));
    }
}

// Private qualification probe, not a model operation. It shares the exact
// production expf call and compile options; the Rust test checks its FP32 bits
// independently before checking the composed BF16 output.
extern "C" __global__ void ferrum_vnext_silu_exp_probe(
    const uint16_t* input, uint32_t* output, uint64_t elements) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t index = first; index < elements; index += stride) {
        const float x = __uint_as_float(static_cast<uint32_t>(input[index]) << 16);
        output[index] = __float_as_uint(ferrum_silu_exp(-x));
    }
}

// Independent tanh qualification can inspect this exact production primitive.
extern "C" __global__ void ferrum_vnext_tanh_probe(
    const uint16_t* input, uint32_t* output, uint64_t elements) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t index = first; index < elements; index += stride) {
        output[index] = __float_as_uint(ferrum_tanh(ferrum_bf16_decode(input[index])));
    }
}

// Power-of-two adjacent-pair tree. Each stage writes only the left endpoint
// of a disjoint subtree, so no thread overwrites another thread's input.
// The provider validates 1 <= width <= 4096 and launch shared bytes=4*width.
__device__ __forceinline__ void ferrum_norm_pairwise(float* values, uint32_t width) {
    for (uint32_t stride = 1; stride < width; stride *= 2) {
        for (uint32_t left = threadIdx.x * (2 * stride); left < width;
             left += blockDim.x * (2 * stride)) {
            values[left] = __fadd_rn(values[left], values[left + stride]);
        }
        __syncthreads();
    }
}

// Two-pass population LayerNorm, no affine weights. Shared memory is bounded
// CTA storage (4*width dynamic bytes + two static scalars), not a global
// workspace. Nonfinite data follows IEEE arithmetic; preflight is structural.
extern "C" __global__ void ferrum_vnext_layer_norm_bf16(
    const uint16_t* input, uint16_t* output,
    uint64_t rows, uint32_t width, float epsilon) {
    extern __shared__ float values[];
    __shared__ float mean;
    __shared__ float inverse;
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t start = row * width;
        for (uint32_t column = threadIdx.x; column < width; column += blockDim.x) {
            values[column] = ferrum_bf16_decode(input[start + column]);
        }
        __syncthreads();
        ferrum_norm_pairwise(values, width);
        if (threadIdx.x == 0) {
            mean = __fdiv_rn(values[0], static_cast<float>(width));
        }
        __syncthreads();
        for (uint32_t column = threadIdx.x; column < width; column += blockDim.x) {
            const float centered = __fsub_rn(ferrum_bf16_decode(input[start + column]), mean);
            values[column] = __fmul_rn(centered, centered);
        }
        __syncthreads();
        ferrum_norm_pairwise(values, width);
        if (threadIdx.x == 0) {
            const float variance = __fdiv_rn(values[0], static_cast<float>(width));
            const float root = __fsqrt_rn(__fadd_rn(variance, epsilon));
            inverse = __fdiv_rn(1.0f, root);
        }
        __syncthreads();
        for (uint32_t column = threadIdx.x; column < width; column += blockDim.x) {
            const float centered = __fsub_rn(ferrum_bf16_decode(input[start + column]), mean);
            output[start + column] = ferrum_bf16_rne(__fmul_rn(centered, inverse));
        }
        // All readers finish before a block reuses shared storage for its next row.
        __syncthreads();
    }
}

// Contiguous [rows, columns] is divided into adjacent heads of width D.
// gamma[D] is shared across heads, and the normalized BF16 boundary precedes
// the affine multiplication. This is not zero-centered RMSNorm or RoPE.
extern "C" __global__ void ferrum_vnext_head_rms_norm_bf16(
    const uint16_t* input, const uint16_t* gamma, uint16_t* output,
    uint64_t groups, uint32_t width, float epsilon) {
    extern __shared__ float values[];
    __shared__ float inverse;
    for (uint64_t group = blockIdx.x; group < groups; group += gridDim.x) {
        const uint64_t start = group * width;
        for (uint32_t column = threadIdx.x; column < width; column += blockDim.x) {
            const float value = ferrum_bf16_decode(input[start + column]);
            values[column] = __fmul_rn(value, value);
        }
        __syncthreads();
        ferrum_norm_pairwise(values, width);
        if (threadIdx.x == 0) {
            const float mean_square = __fdiv_rn(values[0], static_cast<float>(width));
            const float root = __fsqrt_rn(__fadd_rn(mean_square, epsilon));
            inverse = __fdiv_rn(1.0f, root);
        }
        __syncthreads();
        for (uint32_t column = threadIdx.x; column < width; column += blockDim.x) {
            const uint16_t normalized = ferrum_bf16_rne(__fmul_rn(
                ferrum_bf16_decode(input[start + column]), inverse));
            output[start + column] = ferrum_bf16_rne(__fmul_rn(
                ferrum_bf16_decode(normalized), ferrum_bf16_decode(gamma[column])));
        }
        __syncthreads();
    }
}

// General-width adjacent pair tree. Unpaired left subtrees are carried
// unchanged, not combined with synthetic zeros. It performs width-1 adds.
// The original power-of-two normalization functions above remain unchanged.
__device__ __forceinline__ void ferrum_norm_pairwise_carry(float* values, uint32_t width) {
    for (uint32_t stride = 1; stride < width; stride *= 2) {
        for (uint32_t left = threadIdx.x * (2 * stride); left < width;
             left += blockDim.x * (2 * stride)) {
            if (left + stride < width) {
                values[left] = __fadd_rn(values[left], values[left + stride]);
            }
        }
        __syncthreads();
    }
}

// Explicit two-BF16-boundary HeadRMS for widths <=8192 selected by the typed
// carry plan. Dynamic shared storage is exactly 4*width, with no global scratch.
extern "C" __global__ void ferrum_vnext_head_rms_norm_carry_bf16(
    const uint16_t* input, const uint16_t* gamma, uint16_t* output,
    uint64_t groups, uint32_t width, float epsilon) {
    extern __shared__ float values[];
    __shared__ float inverse;
    for (uint64_t group = blockIdx.x; group < groups; group += gridDim.x) {
        const uint64_t start = group * width;
        for (uint32_t column = threadIdx.x; column < width; column += blockDim.x) {
            const float value = ferrum_bf16_decode(input[start + column]);
            values[column] = __fmul_rn(value, value);
        }
        __syncthreads();
        ferrum_norm_pairwise_carry(values, width);
        if (threadIdx.x == 0) {
            const float mean_square = __fdiv_rn(values[0], static_cast<float>(width));
            const float root = __fsqrt_rn(__fadd_rn(mean_square, epsilon));
            inverse = __fdiv_rn(1.0f, root);
        }
        __syncthreads();
        for (uint32_t column = threadIdx.x; column < width; column += blockDim.x) {
            const uint16_t normalized = ferrum_bf16_rne(__fmul_rn(
                ferrum_bf16_decode(input[start + column]), inverse));
            output[start + column] = ferrum_bf16_rne(__fmul_rn(
                ferrum_bf16_decode(normalized), ferrum_bf16_decode(gamma[column])));
        }
        __syncthreads();
    }
}

// Explicit FMA is intentional even with --fmad=false: that option prevents
// unintended contraction, not the declared fused intrinsic. Frequencies are
// [sequence, head_dim/2, 2] F32, shared across batches and heads. No in-place
// output is accepted by the provider and no frequency table is synthesized.
extern "C" __global__ void ferrum_vnext_adjacent_rope_bf16(
    const uint16_t* input, const float* frequencies, uint16_t* output,
    uint64_t pairs, uint64_t columns, uint64_t sequence, uint64_t head_dim) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t pairs_per_row = columns / 2;
    const uint64_t pairs_per_head = head_dim / 2;
    for (uint64_t pair = first; pair < pairs; pair += stride) {
        const uint64_t row = pair / pairs_per_row;
        const uint64_t local_pair = (pair % pairs_per_row) % pairs_per_head;
        const uint64_t frequency = (row % sequence) * head_dim + 2 * local_pair;
        const float a = ferrum_bf16_decode(input[2 * pair]);
        const float b = ferrum_bf16_decode(input[2 * pair + 1]);
        const float c = frequencies[frequency];
        const float s = frequencies[frequency + 1];
        const float negative_product = -__fmul_rn(b, s);
        const float positive_product = __fmul_rn(a, s);
        output[2 * pair] = ferrum_bf16_rne(__fmaf_rn(a, c, negative_product));
        output[2 * pair + 1] = ferrum_bf16_rne(__fmaf_rn(b, c, positive_product));
    }
}

// Mirrors Rust NativeMask. Bounded kernel parameters, not an unaccounted
// device metadata allocation. All fields are validated before submission.
struct FerrumStructuredAttentionMask {
    uint32_t segment_count;
    uint32_t segment_ends[32];
    uint32_t bidirectional_mask;
    uint32_t key_run_counts[16];
    uint32_t key_run_ends[16 * 32];
    uint32_t key_valid_masks[16];
};
static_assert(sizeof(FerrumStructuredAttentionMask) == 2312, "attention mask ABI");

// One CTA per (batch, query, head). Each thread owns one query scalar and one
// output accumulator. There is no S*S score matrix or per-thread D-array.
// Finite scores use explicit separate FP32 operations and precise expf.
// Any visible nonfinite score poisons that query's whole head with NaNs;
// visible V values otherwise propagate IEEE arithmetic component-wise.
__device__ __forceinline__ void ferrum_structured_attention_body(
    const uint16_t* query, const uint16_t* key, const uint16_t* value,
    uint16_t* output, uint64_t groups, uint64_t query_heads, uint64_t key_value_heads, uint32_t sequence,
    uint32_t width, float scale, const FerrumStructuredAttentionMask& mask,
    uint32_t first_query, uint32_t query_count, uint32_t first_batch) {
    extern __shared__ float dot_values[];
    __shared__ uint32_t visible_end, seen, poisoned, first_key;
    __shared__ float maximum, denominator, correction, weight, inverse;
    for (uint64_t group = blockIdx.x; group < groups; group += gridDim.x) {
        const uint64_t head = group % query_heads;
        const uint64_t kv_head = head / (query_heads / key_value_heads);
        const uint64_t local_row = group / query_heads;
        const uint32_t batch = first_batch + static_cast<uint32_t>(local_row / query_count);
        const uint32_t q = first_query + static_cast<uint32_t>(local_row % query_count);
        const uint64_t row = static_cast<uint64_t>(batch) * sequence + q;
        const uint64_t columns = query_heads * width;
        const uint64_t kv_columns = key_value_heads * width;
        const uint64_t query_offset = row * columns + head * width + threadIdx.x;
        float q_scalar = 0.0f;
        float accumulator = 0.0f;
        if (threadIdx.x == 0) {
            visible_end = q + 1;
            for (uint32_t segment = 0; segment < mask.segment_count; ++segment) {
                if (q < mask.segment_ends[segment]) {
                    if ((mask.bidirectional_mask >> segment) & 1U) {
                        visible_end = mask.segment_ends[segment];
                    }
                    break;
                }
            }
            seen = 0;
            poisoned = 0;
        }
        __syncthreads();
        uint32_t run = 0;
        for (uint32_t k = 0; k < visible_end; ++k) {
            while (run + 1 < mask.key_run_counts[batch]
                   && k >= mask.key_run_ends[batch * 32 + run]) {
                ++run;
            }
            // Uniform within the CTA. Excluded keys are not loaded, so a
            // masked NaN/Inf cannot contaminate either scores or values.
            if (((mask.key_valid_masks[batch] >> run) & 1U) == 0) continue;
            // No Q/K/V load for an empty visible set. Q is loaded only at
            // the first visible key and retained in one scalar register.
            if (!seen) q_scalar = ferrum_bf16_decode(query[query_offset]);
            const uint64_t kv_offset = (static_cast<uint64_t>(batch) * sequence + k)
                * kv_columns + kv_head * width + threadIdx.x;
            dot_values[threadIdx.x] = __fmul_rn(q_scalar, ferrum_bf16_decode(key[kv_offset]));
            __syncthreads();
            ferrum_norm_pairwise(dot_values, width);
            if (threadIdx.x == 0) {
                const float score = __fmul_rn(dot_values[0], scale);
                if (!isfinite(score)) {
                    poisoned = 1;
                } else if (!seen) {
                    first_key = 1;
                    seen = 1;
                    maximum = score;
                    denominator = 1.0f;
                } else {
                    first_key = 0;
                    const float next_maximum = fmaxf(maximum, score);
                    correction = expf(__fsub_rn(maximum, next_maximum));
                    weight = expf(__fsub_rn(score, next_maximum));
                    denominator = __fadd_rn(__fmul_rn(denominator, correction), weight);
                    maximum = next_maximum;
                }
            }
            __syncthreads();
            if (poisoned) break;
            const float v = ferrum_bf16_decode(value[kv_offset]);
            accumulator = first_key ? v : __fadd_rn(
                __fmul_rn(accumulator, correction), __fmul_rn(weight, v));
            __syncthreads();
        }
        if (threadIdx.x == 0 && seen && !poisoned) {
            inverse = __fdiv_rn(1.0f, denominator);
        }
        __syncthreads();
        output[query_offset] = poisoned ? 0x7fc0U :
            (seen ? ferrum_bf16_rne(__fmul_rn(accumulator, inverse)) : 0U);
        __syncthreads();
    }
}

// The original equal-head entry preserves its ABI and calls the same body.
extern "C" __global__ void ferrum_vnext_structured_attention_bf16(
    const uint16_t* query, const uint16_t* key, const uint16_t* value,
    uint16_t* output, uint64_t groups, uint64_t heads, uint32_t sequence,
    uint32_t width, float scale, const FerrumStructuredAttentionMask mask) {
    ferrum_structured_attention_body(query, key, value, output, groups,
        heads, heads, sequence, width, scale, mask, 0, sequence, 0);
}

// D128 maps four consecutive dimensions to each lane. The local subtree is
// exactly the original adjacent tree's first two levels: (p0+p1)+(p2+p3).
// Warp stride s then joins original dimension subtrees of width 4*s, with
// the same left/right operand order and RN32 boundaries as shared-memory
// strides 4,8,16,32,64. This is not a butterfly or a sum starting from zero.
// Four independent warps share a CTA, without shared payload or CTA barriers.
__device__ __forceinline__ void ferrum_structured_gqa_attention_d128_warp(
    const uint16_t* query, const uint16_t* key, const uint16_t* value,
    uint16_t* output, uint64_t groups, uint64_t query_heads, uint64_t key_value_heads,
    uint32_t sequence, float scale, const FerrumStructuredAttentionMask& mask) {
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t warps_per_block = blockDim.x >> 5;
    const uint64_t first_group = static_cast<uint64_t>(blockIdx.x) * warps_per_block + warp;
    const uint64_t group_stride = static_cast<uint64_t>(gridDim.x) * warps_per_block;
    // A partial last CTA exits whole warps. Every live warp therefore keeps
    // all 32 lanes participating in every full-mask shuffle below.
    for (uint64_t group = first_group; group < groups; group += group_stride) {
        const uint64_t head = group % query_heads;
        const uint64_t kv_head = head / (query_heads / key_value_heads);
        const uint64_t row = group / query_heads;
        const uint32_t batch = static_cast<uint32_t>(row / sequence);
        const uint32_t q = static_cast<uint32_t>(row % sequence);
        const uint64_t query_offset = row * (query_heads * 128) + head * 128 + lane * 4;
        const uint64_t kv_columns = key_value_heads * 128;
        uint32_t visible_end = q + 1;
        for (uint32_t segment = 0; segment < mask.segment_count; ++segment) {
            if (q < mask.segment_ends[segment]) {
                if ((mask.bidirectional_mask >> segment) & 1U) {
                    visible_end = mask.segment_ends[segment];
                }
                break;
            }
        }
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float maximum = 0.0f, denominator = 0.0f;
        uint32_t seen = 0, poisoned = 0, run = 0;
        for (uint32_t k = 0; k < visible_end; ++k) {
            while (run + 1 < mask.key_run_counts[batch]
                   && k >= mask.key_run_ends[batch * 32 + run]) {
                ++run;
            }
            if (((mask.key_valid_masks[batch] >> run) & 1U) == 0) continue;
            // Empty rows never load Q/K/V, including poisoned masked payloads.
            const uint32_t first_key = !seen;
            if (first_key) {
                q0 = ferrum_bf16_decode(query[query_offset]);
                q1 = ferrum_bf16_decode(query[query_offset + 1]);
                q2 = ferrum_bf16_decode(query[query_offset + 2]);
                q3 = ferrum_bf16_decode(query[query_offset + 3]);
            }
            const uint64_t kv_offset = (static_cast<uint64_t>(batch) * sequence + k)
                * kv_columns + kv_head * 128 + lane * 4;
            const float p0 = __fmul_rn(q0, ferrum_bf16_decode(key[kv_offset]));
            const float p1 = __fmul_rn(q1, ferrum_bf16_decode(key[kv_offset + 1]));
            const float p2 = __fmul_rn(q2, ferrum_bf16_decode(key[kv_offset + 2]));
            const float p3 = __fmul_rn(q3, ferrum_bf16_decode(key[kv_offset + 3]));
            float dot = __fadd_rn(__fadd_rn(p0, p1), __fadd_rn(p2, p3));
            for (uint32_t stride = 1; stride < 32; stride *= 2) {
                const float right = __shfl_down_sync(0xffffffffU, dot, stride);
                if ((lane & (2 * stride - 1)) == 0) dot = __fadd_rn(dot, right);
            }
            float correction = 0.0f, weight = 0.0f;
            if (lane == 0) {
                const float score = __fmul_rn(dot, scale);
                if (!isfinite(score)) {
                    poisoned = 1;
                } else if (first_key) {
                    maximum = score;
                    denominator = 1.0f;
                } else {
                    const float next_maximum = fmaxf(maximum, score);
                    correction = expf(__fsub_rn(maximum, next_maximum));
                    weight = expf(__fsub_rn(score, next_maximum));
                    denominator = __fadd_rn(__fmul_rn(denominator, correction), weight);
                    maximum = next_maximum;
                }
            }
            poisoned = __shfl_sync(0xffffffffU, poisoned, 0);
            if (poisoned) break;
            correction = __shfl_sync(0xffffffffU, correction, 0);
            weight = __shfl_sync(0xffffffffU, weight, 0);
            seen = 1;
            const float v0 = ferrum_bf16_decode(value[kv_offset]);
            const float v1 = ferrum_bf16_decode(value[kv_offset + 1]);
            const float v2 = ferrum_bf16_decode(value[kv_offset + 2]);
            const float v3 = ferrum_bf16_decode(value[kv_offset + 3]);
            acc0 = first_key ? v0 : __fadd_rn(__fmul_rn(acc0, correction), __fmul_rn(weight, v0));
            acc1 = first_key ? v1 : __fadd_rn(__fmul_rn(acc1, correction), __fmul_rn(weight, v1));
            acc2 = first_key ? v2 : __fadd_rn(__fmul_rn(acc2, correction), __fmul_rn(weight, v2));
            acc3 = first_key ? v3 : __fadd_rn(__fmul_rn(acc3, correction), __fmul_rn(weight, v3));
        }
        float inverse = 0.0f;
        if (lane == 0 && seen && !poisoned) inverse = __fdiv_rn(1.0f, denominator);
        inverse = __shfl_sync(0xffffffffU, inverse, 0);
        output[query_offset] = poisoned ? 0x7fc0U :
            (seen ? ferrum_bf16_rne(__fmul_rn(acc0, inverse)) : 0U);
        output[query_offset + 1] = poisoned ? 0x7fc0U :
            (seen ? ferrum_bf16_rne(__fmul_rn(acc1, inverse)) : 0U);
        output[query_offset + 2] = poisoned ? 0x7fc0U :
            (seen ? ferrum_bf16_rne(__fmul_rn(acc2, inverse)) : 0U);
        output[query_offset + 3] = poisoned ? 0x7fc0U :
            (seen ? ferrum_bf16_rne(__fmul_rn(acc3, inverse)) : 0U);
    }
}

// GQA has a separate semantic contract, but does not repeat the KV tensors.
extern "C" __global__ void ferrum_vnext_structured_gqa_attention_bf16(
    const uint16_t* query, const uint16_t* key, const uint16_t* value,
    uint16_t* output, uint64_t groups, uint64_t query_heads, uint64_t key_value_heads,
    uint32_t sequence, uint32_t width, float scale, const FerrumStructuredAttentionMask mask) {
    if (width == 128) {
        ferrum_structured_gqa_attention_d128_warp(query, key, value, output,
            groups, query_heads, key_value_heads, sequence, scale, mask);
    } else {
        ferrum_structured_attention_body(query, key, value, output, groups,
            query_heads, key_value_heads, sequence, width, scale, mask, 0, sequence, 0);
    }
}

// The fallback runs only these query rows; it never computes the whole graph
// before a fused SDPA call. Original equal-head/GQA entrypoint ABIs are intact.
extern "C" __global__ void ferrum_vnext_structured_attention_range_bf16(
    const uint16_t* query, const uint16_t* key, const uint16_t* value,
    uint16_t* output, uint64_t groups, uint64_t heads, uint32_t sequence,
    uint32_t width, float scale, const FerrumStructuredAttentionMask mask,
    uint32_t first_query, uint32_t query_count, uint32_t first_batch) {
    ferrum_structured_attention_body(query, key, value, output, groups,
        heads, heads, sequence, width, scale, mask, first_query, query_count, first_batch);
}

// Pack only valid prefix keys, preserving their original order. Zero padding
// never reads an excluded key/value. Both GPU length arrays share admitted
// scratch with the payload and are fully initialized before cuDNN execution.
extern "C" __global__ void ferrum_vnext_attention_pack_kv_bf16(
    const uint16_t* key, const uint16_t* value, uint16_t* packed_key,
    uint16_t* packed_value, int32_t* query_lengths, int32_t* key_lengths,
    uint64_t columns, uint32_t sequence, uint32_t first_batch,
    uint32_t batches, uint32_t query_count, uint32_t visible_end,
    uint32_t packed_rows, uint32_t copy_payload,
    const FerrumStructuredAttentionMask mask) {
    // Explicit direct-KV mode is selected only for an all-valid full-batch
    // cross-attention stage. Neither original nor scratch K/V is touched.
    if (copy_payload == 0) {
        const uint64_t batch = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (batch < batches) {
            query_lengths[batch] = static_cast<int32_t>(query_count);
            key_lengths[batch] = static_cast<int32_t>(packed_rows);
        }
        return;
    }
    const uint64_t count = static_cast<uint64_t>(batches) * packed_rows * columns;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        const uint32_t local_batch = static_cast<uint32_t>(i / (packed_rows * columns));
        const uint32_t batch = first_batch + local_batch;
        const uint32_t packed_row = static_cast<uint32_t>((i / columns) % packed_rows);
        const uint64_t column = i % columns;
        uint32_t begin = 0, valid_rows = 0, source_row = 0;
        bool found = false;
        for (uint32_t run = 0; run < mask.key_run_counts[batch]; ++run) {
            const uint32_t end = min(mask.key_run_ends[batch * 32 + run], visible_end);
            if (end > begin && ((mask.key_valid_masks[batch] >> run) & 1U)) {
                const uint32_t length = end - begin;
                if (packed_row >= valid_rows && packed_row - valid_rows < length) {
                    source_row = begin + packed_row - valid_rows;
                    found = true;
                }
                valid_rows += length;
            }
            begin = end;
            if (end == visible_end) break;
        }
        if (found) {
            const uint64_t source = (static_cast<uint64_t>(batch) * sequence + source_row)
                * columns + column;
            packed_key[i] = key[source];
            packed_value[i] = value[source];
        } else {
            packed_key[i] = 0;
            packed_value[i] = 0;
        }
        if (packed_row == 0 && column == 0) {
            query_lengths[local_batch] = static_cast<int32_t>(query_count);
            key_lengths[local_batch] = static_cast<int32_t>(valid_rows);
        }
    }
}

extern "C" __global__ void ferrum_vnext_attention_zero_range_bf16(
    uint16_t* output, uint64_t columns, uint32_t sequence,
    uint32_t first_batch, uint32_t batches, uint32_t first_query, uint32_t query_count) {
    const uint64_t count = static_cast<uint64_t>(batches) * query_count * columns;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        const uint64_t batch = first_batch + i / (static_cast<uint64_t>(query_count) * columns);
        const uint64_t query = first_query + (i / columns) % query_count;
        output[(batch * sequence + query) * columns + i % columns] = 0;
    }
}

// Whole-row zero-centered RMS. Weight is stored BF16; weight+1 and x*inverse
// remain FP32 until the sole final BF16 conversion. This is deliberately not
// the two-BF16-boundary head RMS implementation.
extern "C" __global__ void ferrum_vnext_zero_centered_rms_norm_bf16(
    const uint16_t* input, const uint16_t* weight, uint16_t* output,
    uint64_t rows, uint32_t width, float epsilon) {
    extern __shared__ float values[];
    __shared__ float inverse;
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t start = row * width;
        for (uint32_t column = threadIdx.x; column < width; column += blockDim.x) {
            const float x = ferrum_bf16_decode(input[start + column]);
            values[column] = __fmul_rn(x, x);
        }
        __syncthreads();
        ferrum_norm_pairwise(values, width);
        if (threadIdx.x == 0) {
            const float mean_square = __fdiv_rn(values[0], static_cast<float>(width));
            const float root = __fsqrt_rn(__fadd_rn(mean_square, epsilon));
            inverse = __fdiv_rn(1.0f, root);
        }
        __syncthreads();
        for (uint32_t column = threadIdx.x; column < width; column += blockDim.x) {
            const float normalized = __fmul_rn(
                ferrum_bf16_decode(input[start + column]), inverse);
            const float scale = __fadd_rn(ferrum_bf16_decode(weight[column]), 1.0f);
            output[start + column] = ferrum_bf16_rne(__fmul_rn(normalized, scale));
        }
        __syncthreads();
    }
}

// GELU(tanh) has one final BF16 boundary. The explicit FP32 evaluation order
// and constant bits form this profile; libdevice's computed FP32 tanh domain
// is not covered by earlier BF16-input tanh qualification. Nonfinite data
// follows IEEE propagation rather than being rejected after submission.
extern "C" __global__ void ferrum_vnext_gelu_tanh_bf16(
    const uint16_t* input, uint16_t* output, uint64_t elements) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const float beta = __uint_as_float(0x3f4c422aU);
    const float kappa = __uint_as_float(0x3d372713U);
    for (uint64_t index = first; index < elements; index += stride) {
        const float x = ferrum_bf16_decode(input[index]);
        const float xx = __fmul_rn(x, x);
        const float cube = __fmul_rn(xx, x);
        const float polynomial = __fadd_rn(x, __fmul_rn(kappa, cube));
        const float argument = __fmul_rn(beta, polynomial);
        const float activation = __fadd_rn(1.0f, ferrum_tanh(argument));
        const float half_x = __fmul_rn(0.5f, x);
        output[index] = ferrum_bf16_rne(__fmul_rn(half_x, activation));
    }
}

// Pure BF16 bit transport. Metadata is passed by value, not allocated on device.
struct FerrumRowGatherRuns {
    uint64_t run_ends[32];
    uint64_t source_starts[32];
    uint64_t source_batch_strides[32];
    uint64_t source_row_strides[32];
    uint64_t rows_per_batch;
    uint64_t source_width;
    uint64_t column_start;
    uint64_t column_count;
    uint32_t run_count;
    uint32_t padding;
};
static_assert(sizeof(FerrumRowGatherRuns) == 1064, "gather run ABI");

extern "C" __global__ void ferrum_vnext_row_gather_bf16(
    const uint16_t* source, uint16_t* output, uint64_t elements,
    const FerrumRowGatherRuns runs) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t index = first; index < elements; index += stride) {
        const uint64_t row = index / runs.column_count;
        const uint64_t batch = row / runs.rows_per_batch;
        const uint64_t local_row = row % runs.rows_per_batch;
        uint32_t run = 0;
        while (run + 1 < runs.run_count && local_row >= runs.run_ends[run]) ++run;
        const uint64_t run_start = run == 0 ? 0 : runs.run_ends[run - 1];
        const uint64_t source_row = runs.source_starts[run]
            + batch * runs.source_batch_strides[run]
            + (local_row - run_start) * runs.source_row_strides[run];
        const uint64_t source_column = runs.column_start + index % runs.column_count;
        output[index] = source[source_row * runs.source_width + source_column];
    }
}

extern "C" __global__ void ferrum_vnext_batched_row_concat_bf16(
    const uint16_t* left, const uint16_t* right, uint16_t* output,
    uint64_t elements, uint64_t left_rows, uint64_t right_rows, uint64_t columns) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t rows_per_batch = left_rows + right_rows;
    for (uint64_t index = first; index < elements; index += stride) {
        const uint64_t row = index / columns;
        const uint64_t batch = row / rows_per_batch;
        const uint64_t local_row = row % rows_per_batch;
        const uint64_t column = index % columns;
        output[index] = local_row < left_rows
            ? left[(batch * left_rows + local_row) * columns + column]
            : right[(batch * right_rows + local_row - left_rows) * columns + column];
    }
}

// A dynamic I32 map has total semantics: invalid indices produce positive zero.
// Source bytes are read only after the bounds check; all valid BF16 bits survive.
// The contract requires an initialized base and exactly aliased output.
// Only the checked row range is written; updates never overlap this backing.
extern "C" __global__ void ferrum_vnext_row_write_bf16(
    const uint16_t* base, const uint16_t* updates, uint16_t* output,
    uint64_t elements, uint64_t offset) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elements; i += uint64_t(blockDim.x) * gridDim.x) {
        output[offset + i] = updates[i];
    }
}

extern "C" __global__ void ferrum_vnext_transport_copy_bf16(
    const uint16_t* source, uint16_t* output, uint64_t elements) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elements; i += uint64_t(gridDim.x) * blockDim.x) {
        output[i] = source[i];
    }
}

extern "C" __global__ void ferrum_vnext_row_index_gather_or_zero_bf16(
    const uint16_t* source, const int32_t* indices, uint16_t* output,
    uint64_t elements, uint64_t source_rows, uint64_t output_rows, uint64_t columns) {
    // A CTA copies one row. Hoist the shared index and batch calculation out
    // of the column loop, and move eight BF16 encodings per transaction.
    // Test the actual addresses: a contiguous view need not be 16-byte aligned.
    if (columns % 8 == 0 &&
        ((reinterpret_cast<uintptr_t>(source) | reinterpret_cast<uintptr_t>(output)) & 15) == 0) {
        const uint64_t vectors = columns / 8;
        for (uint64_t row = blockIdx.x; row < elements / columns; row += gridDim.x) {
            const int32_t s = indices[row % output_rows];
            auto* destination = reinterpret_cast<uint4*>(output + row * columns);
            if (s >= 0 && uint64_t(s) < source_rows) {
                const auto* input = reinterpret_cast<const uint4*>(
                    source + ((row / output_rows) * source_rows + uint64_t(s)) * columns);
                for (uint64_t col = threadIdx.x; col < vectors; col += blockDim.x) {
                    destination[col] = input[col];
                }
            } else {
                for (uint64_t col = threadIdx.x; col < vectors; col += blockDim.x) {
                    destination[col] = make_uint4(0, 0, 0, 0);
                }
            }
        }
        return;
    }
    // Odd widths and unaligned views retain the same bounded scalar semantics.
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x; i<elements; i+=uint64_t(gridDim.x)*blockDim.x) {
        const uint64_t row=i/columns;
        const int32_t s=indices[row%output_rows];
        output[i]=(s>=0 && uint64_t(s)<source_rows)
            ? source[((row/output_rows)*source_rows+uint64_t(s))*columns+i%columns]
            : uint16_t(0);
    }
}

// Plain residual and half-split BF16 text rotary use the same bounded module.
extern "C" __global__ void ferrum_vnext_plain_residual_add_bf16(
    const uint16_t* lhs, const uint16_t* rhs, uint16_t* output, uint64_t elements) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t index = first; index < elements; index += stride) {
        output[index] = ferrum_bf16_rne(__fadd_rn(
            ferrum_bf16_decode(lhs[index]), ferrum_bf16_decode(rhs[index])));
    }
}

// One thread per half-split pair. Cos and sin are BF16 [R,D], independently
// specified for both halves and shared only across heads of a given row.
// Each multiplication is explicitly rounded to BF16 before the final sum.
extern "C" __global__ void ferrum_vnext_half_split_rope_bf16(
    const uint16_t* input, const uint16_t* cosine, const uint16_t* sine,
    uint16_t* output, uint64_t units, uint64_t columns, uint64_t head_dim, uint64_t rotary_dim) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t half = rotary_dim / 2;
    const uint64_t units_per_head = half + head_dim - rotary_dim;
    const uint64_t units_per_row = (columns / head_dim) * units_per_head;
    for (uint64_t unit = first; unit < units; unit += stride) {
        const uint64_t row = unit / units_per_row;
        const uint64_t row_unit = unit % units_per_row;
        const uint64_t head = row_unit / units_per_head;
        const uint64_t channel = row_unit % units_per_head;
        if (channel >= half) {
            const uint64_t tail = row * columns + head * head_dim + rotary_dim + channel - half;
            output[tail] = input[tail];
            continue;
        }
        const uint64_t left = row * columns + head * head_dim + channel;
        const uint64_t right = left + half;
        const uint64_t frequency = row * rotary_dim + channel;
        const float a = ferrum_bf16_decode(input[left]);
        const float b = ferrum_bf16_decode(input[right]);
        const uint16_t ac = ferrum_bf16_rne(__fmul_rn(a, ferrum_bf16_decode(cosine[frequency])));
        const uint16_t bs = ferrum_bf16_rne(__fmul_rn(-b, ferrum_bf16_decode(sine[frequency])));
        const uint16_t bc = ferrum_bf16_rne(__fmul_rn(b, ferrum_bf16_decode(cosine[frequency + half])));
        const uint16_t as = ferrum_bf16_rne(__fmul_rn(a, ferrum_bf16_decode(sine[frequency + half])));
        output[left] = ferrum_bf16_rne(__fadd_rn(ferrum_bf16_decode(ac), ferrum_bf16_decode(bs)));
        output[right] = ferrum_bf16_rne(__fadd_rn(ferrum_bf16_decode(bc), ferrum_bf16_decode(as)));
    }
}

// External zero padding preserves the Conv2d call shape used by single-frame
// causal convolution. All bytes, including the border, are overwritten.
extern "C" __global__ void ferrum_vnext_nchw_pad_bf16(
    const uint16_t* input, uint16_t* output, uint64_t elements,
    uint64_t height, uint64_t width, uint64_t padded_height,
    uint64_t padded_width, uint64_t top, uint64_t left) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t step = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = first; i < elements; i += step) {
        const uint64_t x = i % padded_width;
        const uint64_t y = (i / padded_width) % padded_height;
        const uint64_t plane = i / (padded_height * padded_width);
        output[i] = (y >= top && y - top < height && x >= left && x - left < width)
            ? input[(plane * height + y - top) * width + x - left] : 0;
    }
}

// PyTorch 2.13 convolution first writes BF16, then performs a separate bias add.
extern "C" __global__ void ferrum_vnext_nchw_bias_bf16(
    uint16_t* output, const uint16_t* bias, uint64_t elements,
    uint64_t channels, uint64_t spatial) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t step = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = first; i < elements; i += step) {
        const uint64_t c = (i / spatial) % channels;
        output[i] = ferrum_bf16_rne(__fadd_rn(ferrum_bf16_decode(output[i]), ferrum_bf16_decode(bias[c])));
    }
}

// Preserve the precision of an explicitly stored BF16 vector norm and
// clamp scalar when requested. The original F32 denominator remains available.
__device__ __forceinline__ float ferrum_channel_l2_denominator(
    float norm, float epsilon, uint32_t bf16_denominator) {
    if (bf16_denominator) {
        norm = ferrum_bf16_decode(ferrum_bf16_rne(norm));
        epsilon = ferrum_bf16_decode(ferrum_bf16_rne(epsilon));
    }
    return isnan(norm) ? norm : fmaxf(norm, epsilon);
}

// Spatial lanes read consecutive NCHW pixels. The carry at level j is the
// completed left subtree of 2^j adjacent channel leaves. Inserting the next
// square combines left + right with the same RN32 boundary as the old tree.
// Named scalar slots avoid a dynamically indexed per-thread channel array.
__device__ __forceinline__ void ferrum_channel_l2_spatial_lanes_bf16(
    const uint16_t* input, const uint16_t* gamma, uint16_t* output,
    uint64_t positions, uint64_t channels, uint64_t spatial,
    uint32_t tree_width, float epsilon, float scale, uint32_t bf16_denominator) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t step = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t p = first; p < positions; p += step) {
        const uint64_t n = p / spatial;
        const uint64_t pixel = p % spatial;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        float s8 = 0.0f, s9 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        float sum = 0.0f;
        for (uint32_t c = 0; c < tree_width; ++c) {
            const float x = c < channels
                ? ferrum_bf16_decode(input[(n * channels + c) * spatial + pixel]) : 0.0f;
            sum = __fmul_rn(x, x);
            // A zero bit stores an unfinished left subtree. A one bit closes
            // that pair, in its original operand order. At the final padded
            // leaf all lower bits are one, so sum is the complete root.
#define FERRUM_L2_CARRY(I) \
            if ((c & (1U << I)) == 0) { s##I = sum; break; } \
            sum = __fadd_rn(s##I, sum);
            do {
                FERRUM_L2_CARRY(0) FERRUM_L2_CARRY(1)
                FERRUM_L2_CARRY(2) FERRUM_L2_CARRY(3)
                FERRUM_L2_CARRY(4) FERRUM_L2_CARRY(5)
                FERRUM_L2_CARRY(6) FERRUM_L2_CARRY(7)
                FERRUM_L2_CARRY(8) FERRUM_L2_CARRY(9)
                FERRUM_L2_CARRY(10) FERRUM_L2_CARRY(11)
            } while (false);
#undef FERRUM_L2_CARRY
        }
        const float norm = __fsqrt_rn(sum);
        const float denominator = ferrum_channel_l2_denominator(norm, epsilon, bf16_denominator);
        for (uint64_t c = 0; c < channels; ++c) {
            const uint64_t i = (n * channels + c) * spatial + pixel;
            const float x = ferrum_bf16_decode(input[i]);
            const uint16_t normalized = ferrum_bf16_rne(__fdiv_rn(x, denominator));
            const uint16_t scaled = ferrum_bf16_rne(__fmul_rn(ferrum_bf16_decode(normalized), scale));
            const uint16_t weighted = ferrum_bf16_rne(__fmul_rn(ferrum_bf16_decode(scaled), ferrum_bf16_decode(gamma[c])));
            output[i] = ferrum_bf16_rne(__fadd_rn(ferrum_bf16_decode(weighted), 0.0f));
        }
    }
}

// Small spatial tensors retain the original CTA-per-pixel implementation.
// Larger images use spatial lanes and need no shared payload or barriers.
extern "C" __global__ void ferrum_vnext_channel_l2_norm_bf16(
    const uint16_t* input, const uint16_t* gamma, uint16_t* output,
    uint64_t positions, uint64_t channels, uint64_t spatial,
    uint32_t tree_width, float epsilon, float scale, uint32_t bf16_denominator) {
    if (spatial >= 32) {
        ferrum_channel_l2_spatial_lanes_bf16(input, gamma, output, positions,
            channels, spatial, tree_width, epsilon, scale, bf16_denominator);
        return;
    }
    extern __shared__ float reduction[];
    for (uint64_t p = blockIdx.x; p < positions; p += gridDim.x) {
        const uint64_t n = p / spatial;
        const uint64_t pixel = p % spatial;
        for (uint32_t c = threadIdx.x; c < tree_width; c += blockDim.x) {
            const float x = c < channels ? ferrum_bf16_decode(input[(n * channels + c) * spatial + pixel]) : 0.0f;
            reduction[c] = __fmul_rn(x,x);
        }
        __syncthreads();
        for (uint32_t span = 1; span < tree_width; span *= 2) {
            for (uint32_t pair = threadIdx.x; pair < tree_width / (2 * span); pair += blockDim.x) {
                const uint32_t start = pair * 2 * span;
                reduction[start] = __fadd_rn(reduction[start], reduction[start + span]);
            }
            __syncthreads();
        }
        const float norm = __fsqrt_rn(reduction[0]);
        const float denominator = ferrum_channel_l2_denominator(norm, epsilon, bf16_denominator);
        for (uint64_t c = threadIdx.x; c < channels; c += blockDim.x) {
            const uint64_t i = (n * channels + c) * spatial + pixel;
            const float x = ferrum_bf16_decode(input[i]);
            const uint16_t normalized = ferrum_bf16_rne(__fdiv_rn(x,denominator));
            const uint16_t scaled = ferrum_bf16_rne(__fmul_rn(ferrum_bf16_decode(normalized),scale));
            const uint16_t weighted = ferrum_bf16_rne(__fmul_rn(ferrum_bf16_decode(scaled),ferrum_bf16_decode(gamma[c])));
            output[i] = ferrum_bf16_rne(__fadd_rn(ferrum_bf16_decode(weighted),0.0f));
        }
        __syncthreads();
    }
}

// Part of the precise BF16 module. This is a distinct single-head
// spatial profile; it does not change structured attention's reduction.
#define FERRUM_SPATIAL_SLOTS(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)

// For a 512-leaf dot tree, each warp handles 64 adjacent channels and
// each lane handles one key. A warp reads consecutive BF16 keys instead of
// striding across channel planes. The eight warp results are still adjacent
// subtrees of precisely the same zero-padded FP32 dot product.
static __device__ __forceinline__ float ferrum_spatial_tree8(const float (&x)[8]) {
    return __fadd_rn(
        __fadd_rn(__fadd_rn(x[0], x[1]), __fadd_rn(x[2], x[3])),
        __fadd_rn(__fadd_rn(x[4], x[5]), __fadd_rn(x[6], x[7])));
}

extern "C" __global__ void ferrum_vnext_spatial_attention_tree512_bf16(
    const uint16_t* qkv, uint16_t* output, uint64_t positions, uint32_t channels,
    uint64_t spatial, uint32_t /*tree_width*/, float scale) {
    extern __shared__ float scratch[];
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t warp = threadIdx.x / 32;
    const uint32_t first_channel = warp * 64;
    // The launch already admits 512 floats. Partial dots occupy [0,256),
    // followed by the two sets of weights and a per-query poison flag.
    float* alpha = scratch + 256;
    float* probability = alpha + 32;
    float* invalid = probability + 32;
    for (uint64_t pos = blockIdx.x; pos < positions; pos += gridDim.x) {
        const uint64_t batch = pos / spatial;
        const uint64_t query = pos % spatial;
        const uint16_t* q = qkv + batch * 3 * channels * spatial;
        const uint16_t* k = q + channels * spatial;
        const uint16_t* v = k + channels * spatial;
        float query_values[64];
        #pragma unroll
        for (uint32_t c = 0; c < 64; ++c) {
            query_values[c] = first_channel + c < channels
                ? ferrum_bf16_decode(q[(first_channel + c) * spatial + query]) : 0.0f;
        }
        float maximum = 0.0f, denominator = 0.0f;
        float acc0 = 0.0f, acc1 = 0.0f;
        if (threadIdx.x == 0) *invalid = 0.0f;
        for (uint64_t first_key = 0; first_key < spatial; first_key += 32) {
            const uint64_t key = first_key + lane;
            float dot = 0.0f;
            if (key < spatial && first_channel < channels) {
                float groups[8];
                #pragma unroll
                for (uint32_t group = 0; group < 8; ++group) {
                    float product[8];
                    #pragma unroll
                    for (uint32_t i = 0; i < 8; ++i) {
                        const uint32_t c = group * 8 + i;
                        product[i] = first_channel + c < channels
                            ? __fmul_rn(query_values[c], ferrum_bf16_decode(k[(first_channel + c) * spatial + key]))
                            : 0.0f;
                    }
                    groups[group] = ferrum_spatial_tree8(product);
                }
                dot = ferrum_spatial_tree8(groups);
            }
            scratch[warp * 32 + lane] = dot;
            __syncthreads();
            if (warp == 0) {
                float groups[8];
                #pragma unroll
                for (uint32_t i = 0; i < 8; ++i) groups[i] = scratch[i * 32 + lane];
                scratch[lane] = __fmul_rn(ferrum_spatial_tree8(groups), scale);
            }
            __syncthreads();
            const uint32_t count = static_cast<uint32_t>(min(static_cast<uint64_t>(32), spatial - first_key));
            if (threadIdx.x == 0) {
                for (uint32_t i = 0; i < count; ++i) {
                    const float score = scratch[i];
                    if (!isfinite(score)) { *invalid = 1.0f; break; }
                    if (first_key == 0 && i == 0) {
                        maximum = score;
                        denominator = 1.0f;
                    } else {
                        const float next = fmaxf(maximum, score);
                        alpha[i] = expf(__fsub_rn(maximum, next));
                        probability[i] = expf(__fsub_rn(score, next));
                        denominator = __fadd_rn(__fmul_rn(denominator, alpha[i]), probability[i]);
                        maximum = next;
                    }
                }
            }
            __syncthreads();
            if (*invalid != 0.0f) break;
            for (uint32_t i = 0; i < count; ++i) {
                const uint64_t offset = threadIdx.x * spatial + first_key + i;
                const float v0 = ferrum_bf16_decode(v[offset]);
                const bool second = threadIdx.x + 256 < channels;
                const float v1 = second ? ferrum_bf16_decode(v[offset + 256 * spatial]) : 0.0f;
                if (first_key == 0 && i == 0) { acc0 = v0; acc1 = v1; }
                else {
                    acc0 = __fadd_rn(__fmul_rn(acc0, alpha[i]), __fmul_rn(probability[i], v0));
                    acc1 = __fadd_rn(__fmul_rn(acc1, alpha[i]), __fmul_rn(probability[i], v1));
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) scratch[0] = *invalid != 0.0f ? 0.0f : __fdiv_rn(1.0f, denominator);
        __syncthreads();
        const uint64_t offset = (batch * channels + threadIdx.x) * spatial + query;
        output[offset] = *invalid != 0.0f ? 0x7fc0U : ferrum_bf16_rne(__fmul_rn(acc0, scratch[0]));
        if (threadIdx.x + 256 < channels) {
            output[offset + 256 * spatial] = *invalid != 0.0f ? 0x7fc0U : ferrum_bf16_rne(__fmul_rn(acc1, scratch[0]));
        }
        __syncthreads();
    }
}

extern "C" __global__ void ferrum_vnext_spatial_attention_bf16(
    const uint16_t* qkv, uint16_t* output, uint64_t positions,
    uint32_t channels, uint64_t spatial, uint32_t tree_width, float scale) {
    extern __shared__ float reduction[];
    __shared__ float maximum, denominator, alpha, probability, inverse, score;
    __shared__ uint32_t poisoned;
    // Exactly 256 threads. Slots are compile-time scalar names, not a
    // dynamically indexed per-thread C-element array or an S-squared buffer.
    for (uint64_t position = blockIdx.x; position < positions; position += gridDim.x) {
        const uint64_t batch = position / spatial;
        const uint64_t query = position % spatial;
        const uint64_t qbase = batch * 3 * channels * spatial;
#define DECLARE_SLOT(I) \
        const uint32_t c##I = threadIdx.x + I * 256; \
        const float q##I = c##I < channels ? ferrum_bf16_decode(qkv[qbase + static_cast<uint64_t>(c##I) * spatial + query]) : 0.0f; \
        float acc##I = 0.0f;
        FERRUM_SPATIAL_SLOTS(DECLARE_SLOT)
#undef DECLARE_SLOT
        if (threadIdx.x == 0) { poisoned = 0; maximum = 0.0f; denominator = 0.0f; }
        __syncthreads();
        for (uint64_t key = 0; key < spatial; ++key) {
#define DOT_SLOT(I) \
            if (c##I < tree_width) reduction[c##I] = c##I < channels \
                ? __fmul_rn(q##I, ferrum_bf16_decode(qkv[qbase + (static_cast<uint64_t>(channels) + c##I) * spatial + key])) : 0.0f;
            FERRUM_SPATIAL_SLOTS(DOT_SLOT)
#undef DOT_SLOT
            __syncthreads();
            for (uint32_t span = 1; span < tree_width; span *= 2) {
                for (uint32_t pair = threadIdx.x; pair < tree_width / (2 * span); pair += 256) {
                    const uint32_t start = pair * 2 * span;
                    reduction[start] = __fadd_rn(reduction[start], reduction[start + span]);
                }
                __syncthreads();
            }
            if (threadIdx.x == 0) {
                score = __fmul_rn(reduction[0], scale);
                if (!isfinite(score)) { poisoned = 1; }
                else if (key == 0) { maximum = score; denominator = 1.0f; }
                else {
                    const float next = fmaxf(maximum, score);
                    alpha = expf(__fsub_rn(maximum, next));
                    probability = expf(__fsub_rn(score, next));
                    denominator = __fadd_rn(__fmul_rn(denominator, alpha), probability);
                    maximum = next;
                }
            }
            __syncthreads();
            if (poisoned) break;
#define UPDATE_SLOT(I) \
            if (c##I < channels) { \
                const float v = ferrum_bf16_decode(qkv[qbase + (2 * static_cast<uint64_t>(channels) + c##I) * spatial + key]); \
                acc##I = key == 0 ? v : __fadd_rn(__fmul_rn(acc##I, alpha), __fmul_rn(probability, v)); \
            }
            FERRUM_SPATIAL_SLOTS(UPDATE_SLOT)
#undef UPDATE_SLOT
            __syncthreads();
        }
        if (threadIdx.x == 0) inverse = poisoned ? 0.0f : __fdiv_rn(1.0f, denominator);
        __syncthreads();
#define STORE_SLOT(I) \
        if (c##I < channels) output[(batch * channels + c##I) * spatial + query] = poisoned \
            ? static_cast<uint16_t>(0x7fc0U) : ferrum_bf16_rne(__fmul_rn(acc##I, inverse));
        FERRUM_SPATIAL_SLOTS(STORE_SLOT)
#undef STORE_SLOT
        __syncthreads();
    }
}
#undef FERRUM_SPATIAL_SLOTS

// Bounded matrix spatial attention support. Rust admits one scratch region
// holding V in F32, one query tile of scores/probabilities, and its F32 result.
// These helpers allocate nothing and never narrow probabilities to BF16.
// input_v already points at this sample's contiguous V[C,S] channel block.
extern "C" __global__ void ferrum_vnext_spatial_values_f32(
    const uint16_t* input_v, float* values, uint64_t elements) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = first; i < elements; i += stride) {
        values[i] = ferrum_bf16_decode(input_v[i]);
    }
}

// Exactly 256 threads and one block per query, with no dynamic shared memory.
// scores[k + query*S] is the full, unscaled QK dot product for every key.
// The profile is strided FP32 local sums followed by a 256-lane halving tree;
// it deliberately differs from the original ascending-key online profile.
extern "C" __global__ void ferrum_vnext_spatial_softmax_f32(
    float* scores, uint64_t spatial, uint32_t queries, float scale) {
    const uint64_t query = blockIdx.x;
    if (query >= queries) return;
    const uint32_t lane = threadIdx.x;
    float* row = scores + query * spatial;
    __shared__ float reduction[256];
    float maximum = -INFINITY;
    int poisoned = 0;
    for (uint64_t key = lane; key < spatial; key += 256) {
        const float score = __fmul_rn(row[key], scale);
        row[key] = score;
        if (!isfinite(score)) poisoned = 1;
        else maximum = fmaxf(maximum, score);
    }
    // Check every key before max/exp: fmaxf must never hide a NaN, and an
    // infinite score must poison the whole query rather than select one key.
    if (__syncthreads_or(poisoned)) {
        for (uint64_t key = lane; key < spatial; key += 256) {
            row[key] = __uint_as_float(0x7fc00000U);
        }
        return;
    }
    reduction[lane] = maximum;
    __syncthreads();
    for (uint32_t span = 128; span != 0; span /= 2) {
        if (lane < span) reduction[lane] = fmaxf(reduction[lane], reduction[lane + span]);
        __syncthreads();
    }
    maximum = reduction[0];
    // All lanes must read the maximum before lane zero can reuse its slot.
    __syncthreads();
    float denominator = 0.0f;
    for (uint64_t key = lane; key < spatial; key += 256) {
        const float probability = expf(__fsub_rn(row[key], maximum));
        row[key] = probability;
        denominator = __fadd_rn(denominator, probability);
    }
    reduction[lane] = denominator;
    __syncthreads();
    for (uint32_t span = 128; span != 0; span /= 2) {
        if (lane < span) reduction[lane] = __fadd_rn(reduction[lane], reduction[lane + span]);
        __syncthreads();
    }
    denominator = reduction[0];
    for (uint64_t key = lane; key < spatial; key += 256) {
        row[key] = __fdiv_rn(row[key], denominator);
    }
}

// result is column-major [queries,C]; output is this sample's NCHW [C,S].
// The original probability row preserves a score-poison sentinel, so the
// whole-query NaN rule is explicit even across the intervening vendor GEMM.
// Other nonfinite results (including 0*Inf from V) are never sanitized.
extern "C" __global__ void ferrum_vnext_spatial_output_bf16(
    const float* result, const float* probabilities, uint16_t* output,
    uint64_t spatial, uint32_t channels, uint32_t query_start, uint32_t queries) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t elements = static_cast<uint64_t>(channels) * queries;
    for (uint64_t i = first; i < elements; i += stride) {
        const uint64_t channel = i / queries;
        const uint64_t query = i % queries;
        const uint64_t position = static_cast<uint64_t>(query_start) + query;
        if (position < spatial) {
            output[channel * spatial + position] = isnan(probabilities[query * spatial])
                ? static_cast<uint16_t>(0x7fc0U) : ferrum_bf16_rne(result[i]);
        }
    }
}

struct FerrumSpatialGather {
    uint64_t offsets[64];
    uint64_t input_channels, input_height, input_width;
    uint64_t output_channels, output_height, output_width;
    uint64_t scale_h, scale_w, channel_stride;
};
static_assert(sizeof(FerrumSpatialGather) == 584, "spatial gather ABI");

// Source index arithmetic was checked from geometry before submission. The
// tile metadata is a bounded value argument, never an unaccounted allocation.
extern "C" __global__ void ferrum_vnext_spatial_upsample_gather_bf16(
    const uint16_t* input, uint16_t* output, uint64_t elements, FerrumSpatialGather shape) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t step = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = first; i < elements; i += step) {
        const uint64_t x = i % shape.output_width;
        const uint64_t y = (i / shape.output_width) % shape.output_height;
        const uint64_t plane = i / (shape.output_height * shape.output_width);
        const uint64_t batch = plane / shape.output_channels;
        const uint64_t channel = (plane % shape.output_channels) * shape.channel_stride
            + shape.offsets[(y % shape.scale_h) * shape.scale_w + x % shape.scale_w];
        output[i] = input[((batch * shape.input_channels + channel) * shape.input_height
            + y / shape.scale_h) * shape.input_width + x / shape.scale_w];
    }
}

#include "vnext_bf16_spatial_group_mean.cuh"

#include "vnext_tensor_primitives.cuh"
#include "vnext_comfy_convrot.cuh"
#include "vnext_comfy_convrot_rows.cuh"
#include "vnext_comfy_convrot_embedding.cuh"
#include "vnext_fused_head_rms_partial_rope.cuh"
#include "vnext_head_rms_partial_rope_single_round_bf16.cuh"
#include "vnext_row_rms_addcmul.cuh"
#include "vnext_head_axis_pack.cuh"
#include "vnext_head_fp8_roundtrip_bf16.cuh"
#include "vnext_float_cast.cuh"
#include "vnext_channel_bias_add_bf16.cuh"
#include "vnext_row_center_bf16.cuh"
#include "vnext_masked_tile_mean_bf16_f32.cuh"
#include "vnext_signal_f32.cuh"
#include "vnext_packed_swiglu_bf16.cuh"
#include "vnext_row_selected_rms_modulation_bf16.cuh"
#include "vnext_pointwise_f32.cuh"
#include "vnext_gelu_f32.cuh"
#include "vnext_reshape_copy_f32.cuh"
#include "vnext_row_scatter_f32.cuh"
#include "vnext_channelwise_f32.cuh"
#include "vnext_row_selected_modulation.cuh"
#include "vnext_row_selected_bf16.cuh"
#include "vnext_batched_suffix_append_f32.cuh"
#include "vnext_layer_norm_f32.cuh"
#include "vnext_cnn_f32.cuh"
#include "vnext_f32_norm_rope.cuh"

// Independent full-F32 structured GQA. One CTA owns one query/head; there is
// no repeated KV, score matrix, global scratch or half-precision boundary.
// General D2..256 retains the original adjacent-pair order. Incomplete final
// subtrees are carried unchanged: no out-of-range shared read or padding +0.
__device__ __forceinline__ float ferrum_gqa_f32_pairwise(
    float scalar, float* values, uint32_t width) {
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t warp = threadIdx.x / 32;
    const uint32_t active = min(32U, width - warp * 32);
    const uint32_t lanes = __activemask();
    // Preserve the exact adjacent-pair tree within each warp, including a
    // partial final warp. An unmatched subtree is carried without adding zero.
    for (uint32_t stride = 1; stride < 32; stride *= 2) {
        const float right = __shfl_down_sync(lanes, scalar, stride);
        if (lane % (2 * stride) == 0 && lane + stride < active) {
            scalar = __fadd_rn(scalar, right);
        }
    }
    if (lane == 0) values[warp] = scalar;
    __syncthreads();
    // Only thread zero consumes the dot product. These are precisely the
    // remaining levels (stride >= 32) of the original adjacent-pair tree.
    // The caller's softmax barrier completes this stage before shared reuse.
    if (threadIdx.x != 0) return 0.0f;
    const uint32_t warps = (width + 31) / 32;
    for (uint32_t stride = 1; stride < warps; stride *= 2) {
        for (uint32_t left = 0; left < warps; left += 2 * stride) {
            if (left + stride < warps) {
                values[left] = __fadd_rn(values[left], values[left + stride]);
            }
        }
    }
    return values[0];
}
extern "C" __global__ void ferrum_vnext_structured_gqa_attention_f32(
    const float* query, const float* key, const float* value,
    float* output, uint64_t groups, uint64_t query_heads, uint64_t key_value_heads, uint32_t sequence,
    uint32_t width, float scale, const FerrumStructuredAttentionMask mask,
    const float* relative_bias) {
    extern __shared__ float dot_values[];
    __shared__ uint32_t visible_end, seen, poisoned, first_key;
    __shared__ float maximum, denominator, correction, weight, inverse;
    for (uint64_t group = blockIdx.x; group < groups; group += gridDim.x) {
        const uint64_t head = group % query_heads;
        const uint64_t kv_head = head / (query_heads / key_value_heads);
        const uint64_t local_row = group / query_heads;
        const uint32_t batch = static_cast<uint32_t>(local_row / sequence);
        const uint32_t q = static_cast<uint32_t>(local_row % sequence);
        const uint64_t row = static_cast<uint64_t>(batch) * sequence + q;
        const uint64_t columns = query_heads * width;
        const uint64_t kv_columns = key_value_heads * width;
        const uint64_t query_offset = row * columns + head * width + threadIdx.x;
        float q_scalar = 0.0f;
        float accumulator = 0.0f;
        if (threadIdx.x == 0) {
            visible_end = q + 1;
            for (uint32_t segment = 0; segment < mask.segment_count; ++segment) {
                if (q < mask.segment_ends[segment]) {
                    if ((mask.bidirectional_mask >> segment) & 1U) {
                        visible_end = mask.segment_ends[segment];
                    }
                    break;
                }
            }
            seen = 0;
            poisoned = 0;
        }
        __syncthreads();
        uint32_t run = 0;
        for (uint32_t k = 0; k < visible_end; ++k) {
            while (run + 1 < mask.key_run_counts[batch]
                   && k >= mask.key_run_ends[batch * 32 + run]) {
                ++run;
            }
            // Uniform within the CTA. Excluded keys are not loaded, so a
            // masked NaN/Inf cannot contaminate either scores or values.
            if (((mask.key_valid_masks[batch] >> run) & 1U) == 0) continue;
            // No Q/K/V load for an empty visible set. Q is loaded only at
            // the first visible key and retained in one scalar register.
            if (!seen) q_scalar = query[query_offset];
            const uint64_t kv_offset = (static_cast<uint64_t>(batch) * sequence + k)
                * kv_columns + kv_head * width + threadIdx.x;
            const float dot = ferrum_gqa_f32_pairwise(
                __fmul_rn(q_scalar, key[kv_offset]), dot_values, width);
            if (threadIdx.x == 0) {
                float score = __fmul_rn(dot, scale);
                if (relative_bias != nullptr) {
                    const uint64_t distance = static_cast<uint64_t>(k) + sequence - 1 - q;
                    score = __fadd_rn(score, relative_bias[distance * query_heads + head]);
                }
                if (!isfinite(score)) {
                    poisoned = 1;
                } else if (!seen) {
                    first_key = 1;
                    seen = 1;
                    maximum = score;
                    denominator = 1.0f;
                } else {
                    first_key = 0;
                    const float next_maximum = fmaxf(maximum, score);
                    correction = expf(__fsub_rn(maximum, next_maximum));
                    weight = expf(__fsub_rn(score, next_maximum));
                    denominator = __fadd_rn(__fmul_rn(denominator, correction), weight);
                    maximum = next_maximum;
                }
            }
            __syncthreads();
            if (poisoned) break;
            const float v = value[kv_offset];
            accumulator = first_key ? v : __fadd_rn(
                __fmul_rn(accumulator, correction), __fmul_rn(weight, v));
            __syncthreads();
        }
        if (threadIdx.x == 0 && seen && !poisoned) {
            inverse = __fdiv_rn(1.0f, denominator);
        }
        __syncthreads();
        output[query_offset] = poisoned ? __uint_as_float(0x7fc00000U) :
            (seen ? __fmul_rn(accumulator, inverse) : 0.0f);
        __syncthreads();
    }
}

#include "vnext_philox_f32.cuh"
