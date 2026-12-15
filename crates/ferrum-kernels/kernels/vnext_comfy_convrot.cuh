// Regular ConvRot + canonical codebook W4A8. Included only by the precise
// vnext_bf16_silu translation unit (no fast math/FMA/FTZ). All pointers are
// admitted by the runtime; no kernel allocates storage or creates a context.
#pragma once

__device__ __forceinline__ float ferrum_comfy_h4(
    unsigned digit, float a, float b, float c, float d) {
    switch (digit) {
    case 0: return __fsub_rn(__fadd_rn(__fadd_rn(a, b), c), d);
    case 1: return __fadd_rn(__fsub_rn(__fadd_rn(a, b), c), d);
    case 2: return __fadd_rn(__fadd_rn(__fsub_rn(a, b), c), d);
    default: return __fadd_rn(__fadd_rn(__fadd_rn(-a, b), c), d);
    }
}

__device__ __forceinline__ float ferrum_comfy_gelu_tanh(float value) {
    // Frozen comfy-kitchen SM120 fast-math GELU: ((kappa*x)*x)*x+x
    // with final FMA contraction and the hardware approximate tanh.
    const float kxx = __fmul_rn(__fmul_rn(__uint_as_float(0x3d372713u), value), value);
    const float inner = __fmul_rn(__uint_as_float(0x3f4c422au), __fmaf_rn(kxx, value, value));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(inner));
#else
    const float t = tanhf(inner);
#endif
    return __fmul_rn(__fmul_rn(0.5f, value), __fadd_rn(1.0f, t));
}

// Each block rotates a complete 256-element group, with a 1/2 multiplication
// after every H4 stage. This is the regular Kronecker H4, not Sylvester H256.
template<bool Gelu>
__device__ __forceinline__ void ferrum_comfy_rotate_bf16(
    const uint16_t* input, float* rotated, uint64_t groups) {
    __shared__ float left[256];
    __shared__ float right[256];
    const unsigned i = threadIdx.x;
    for (uint64_t group = blockIdx.x; group < groups; group += gridDim.x) {
        float value = ferrum_bf16_decode(input[group * 256 + i]);
        if constexpr (Gelu) value = ferrum_comfy_gelu_tanh(value);
        left[i] = value;
        __syncthreads();
        float* source = left;
        float* destination = right;
        for (unsigned stride = 1; stride < 256; stride *= 4) {
            const unsigned digit = (i / stride) & 3;
            const unsigned base = i - digit * stride;
            destination[i] = __fmul_rn(0.5f, ferrum_comfy_h4(
                digit, source[base], source[base + stride],
                source[base + 2 * stride], source[base + 3 * stride]));
            __syncthreads();
            float* swap = source; source = destination; destination = swap;
        }
        rotated[group * 256 + i] = source[i];
        __syncthreads();
    }
}
extern "C" __global__ void ferrum_comfy_convrot_bf16_f32(
    const uint16_t* input, float* rotated, uint64_t groups) {
    ferrum_comfy_rotate_bf16<false>(input, rotated, groups);
}
extern "C" __global__ void ferrum_comfy_gelu_tanh_convrot_bf16_f32(
    const uint16_t* input, float* rotated, uint64_t groups) {
    ferrum_comfy_rotate_bf16<true>(input, rotated, groups);
}


// A thread owns four adjacent radix-4 digits. Transposing this register
// group with two chosen lane bits makes all four operands local for the next
// H4. Each butterfly swaps two register pairs across neighboring lanes.
template<unsigned Shift>
__device__ __forceinline__ void ferrum_comfy_transpose4(float (&v)[4], unsigned lane) {
#pragma unroll
    for (unsigned bit = 1; bit < 4; bit *= 2) {
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if (j & bit) continue;
            const bool high = (lane & (bit << Shift)) != 0;
            const float other = __shfl_xor_sync(0xffffffffu, high ? v[j] : v[j | bit], bit << Shift);
            if (high) v[j] = other;
            else v[j | bit] = other;
        }
    }
}

__device__ __forceinline__ void ferrum_comfy_h4_registers(float (&v)[4]) {
    const float a = v[0], b = v[1], c = v[2], d = v[3];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j)
        v[j] = __fmul_rn(0.5f, ferrum_comfy_h4(j, a, b, c, d));
}

template<bool Gelu, bool SwiGlu>
__device__ __forceinline__ float ferrum_comfy_rotate_group(
    const uint16_t* x, uint16_t* rounded, unsigned lane, uint64_t k) {
    static_assert(!(Gelu && SwiGlu));
    float values[2][4];
#pragma unroll
    for (unsigned h = 0; h < 2; ++h) {
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned i = 128 * h + 4 * lane + j;
            float v = ferrum_bf16_decode(x[i]);
            if constexpr (Gelu) v = ferrum_comfy_gelu_tanh(v);
            if constexpr (SwiGlu) {
                // Match the staged gate|up kernel through H256 in FP32.
                const float up = ferrum_bf16_decode(x[k + i]);
                const float silu = __fdiv_rn(v, __fadd_rn(1.0f, expf(-v)));
                v = __fmul_rn(silu, up);
            }
            values[h][j] = v;
        }
        ferrum_comfy_h4_registers(values[h]);
        ferrum_comfy_transpose4<0>(values[h], lane);
        ferrum_comfy_h4_registers(values[h]);
        ferrum_comfy_transpose4<2>(values[h], lane);
        ferrum_comfy_h4_registers(values[h]);
    }
    float maximum = 0.f;
    const unsigned hi = lane >> 4;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const float a = __shfl_sync(0xffffffffu, values[0][j], lane & 15u);
        const float b = __shfl_sync(0xffffffffu, values[0][j], lane | 16u);
        const float c = __shfl_sync(0xffffffffu, values[1][j], lane & 15u);
        const float d = __shfl_sync(0xffffffffu, values[1][j], lane | 16u);
#pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            const float v = __fmul_rn(0.5f, ferrum_comfy_h4(2 * h + hi, a, b, c, d));
            maximum = fmaxf(maximum, fabsf(v));
            rounded[(lane & 15) + 16 * j + 64 * hi + 128 * h] = ferrum_bf16_rne(v);
        }
    }
    return maximum;
}

// Keep only the rounded numerator in shared memory. The scale comes from the
// pre-rounding FP32 maximum, matching the original two-kernel path.
template<bool Gelu, bool SwiGlu = false>
__device__ __forceinline__ void ferrum_comfy_rotate_quantize_rows(
    const uint16_t* input, int8_t* codes, float* scales, uint64_t rows, uint64_t k) {
    extern __shared__ uint16_t rounded[];
    __shared__ float warp_maxima[32];
    const unsigned thread = threadIdx.x, lane = thread & 31, warp = thread / 32;
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t base = row * k;
        const uint16_t* input_row = input + (SwiGlu ? 2 * base : base);
        float maximum = 0.f;
        for (unsigned col = warp * 256; col < k; col += 8 * blockDim.x)
            maximum = fmaxf(maximum, ferrum_comfy_rotate_group<Gelu, SwiGlu>(
                input_row + col, rounded + col, lane, k));
#pragma unroll
        for (unsigned step = 16; step; step /= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, step));
        if (!lane) warp_maxima[warp] = maximum;
        __syncthreads();
        if (!warp) {
            float block_maximum = lane < blockDim.x / 32 ? warp_maxima[lane] : 0.f;
#pragma unroll
            for (unsigned step = 16; step; step /= 2)
                block_maximum = fmaxf(block_maximum, __shfl_xor_sync(0xffffffffu, block_maximum, step));
            if (!lane) {
                const float scale = fmaxf(__fmul_rn(fminf(block_maximum,
                    ferrum_bf16_decode(0x7f7f)), 1.f / 127.f), 1.e-30f);
                scales[row] = scale;
                warp_maxima[0] = ferrum_bf16_decode(ferrum_bf16_rne(scale));
            }
        }
        __syncthreads();
        const float denominator = warp_maxima[0];
        for (unsigned col = thread; col < k; col += blockDim.x) {
            const float numerator = ferrum_bf16_decode(rounded[col]);
            const float quotient = ferrum_bf16_decode(ferrum_bf16_rne(__fdiv_rn(numerator, denominator)));
            codes[base + col] = static_cast<int8_t>(fminf(127.f, fmaxf(-128.f, nearbyintf(quotient))));
        }
        __syncthreads();
    }
}

extern "C" __global__ void ferrum_comfy_convrot_quantize_bf16_i8(
    const uint16_t* x, int8_t* codes, float* scales, uint64_t rows, uint64_t k) {
    ferrum_comfy_rotate_quantize_rows<false>(x, codes, scales, rows, k);
}

extern "C" __global__ void ferrum_comfy_gelu_convrot_quantize_bf16_i8(
    const uint16_t* x, int8_t* codes, float* scales, uint64_t rows, uint64_t k) {
    ferrum_comfy_rotate_quantize_rows<true>(x, codes, scales, rows, k);
}

extern "C" __global__ void ferrum_comfy_swiglu_convrot_quantize_bf16_i8(
    const uint16_t* gate_up, int8_t* codes, float* scales, uint64_t rows, uint64_t k) {
    ferrum_comfy_rotate_quantize_rows<false, true>(gate_up, codes, scales, rows, k);
}

// A separately declared activation profile: libdevice expf with precise RN32
// add/divide/multiply, no FMA/FTZ. Gate|up are BF16 but SiLU and the product
// remain F32 through H256. This arithmetic never switches at a row threshold.
// One block uses the same two 256-float tiles (2 KiB) as raw ConvRot; it does
// not require upstream's full-row dynamic shared-memory reservation.
extern "C" __global__ void ferrum_comfy_swiglu_convrot_bf16_f32(
    const uint16_t* gate_up, float* rotated, uint64_t groups, uint64_t k) {
    __shared__ float left[256];
    __shared__ float right[256];
    const unsigned i = threadIdx.x;
    for (uint64_t group = blockIdx.x; group < groups; group += gridDim.x) {
        const uint64_t index = group * 256 + i;
        const uint64_t row = index / k;
        const uint64_t column = index % k;
        const float gate = ferrum_bf16_decode(gate_up[row * (2 * k) + column]);
        const float up = ferrum_bf16_decode(gate_up[row * (2 * k) + k + column]);
        const float silu = __fdiv_rn(gate, __fadd_rn(1.0f, expf(-gate)));
        left[i] = __fmul_rn(silu, up);
        __syncthreads();
        float* source = left;
        float* destination = right;
        for (unsigned stride = 1; stride < 256; stride *= 4) {
            const unsigned digit = (i / stride) & 3;
            const unsigned base = i - digit * stride;
            destination[i] = __fmul_rn(0.5f, ferrum_comfy_h4(
                digit, source[base], source[base + stride],
                source[base + 2 * stride], source[base + 3 * stride]));
            __syncthreads();
            float* swap = source; source = destination; destination = swap;
        }
        rotated[index] = source[i];
        __syncthreads();
    }
}

// Full-F32 input route. Same small H256 tile, with no input downcast.
extern "C" __global__ void ferrum_comfy_convrot_f32_f32(
    const float* input,float* rotated,uint64_t groups) {
    __shared__ float left[256];
    __shared__ float right[256];
    const unsigned i=threadIdx.x;
    for(uint64_t group=blockIdx.x;group<groups;group+=gridDim.x) {
        left[i]=input[group*256+i];
        __syncthreads();
        float* source=left;float* destination=right;
        for(unsigned stride=1;stride<256;stride*=4) {
            const unsigned digit=(i/stride)&3;
            const unsigned base=i-digit*stride;
            destination[i]=__fmul_rn(0.5f,ferrum_comfy_h4(digit,source[base],source[base+stride],source[base+2*stride],source[base+3*stride]));
            __syncthreads();
            float* swap=source;source=destination;destination=swap;
        }
        rotated[group*256+i]=source[i];
        __syncthreads();
    }
}

// F32 specialization of upstream's quant_div_float_to_float<InputType>:
// neither numerator nor denominator nor quotient passes through BF16.
extern "C" __global__ void ferrum_comfy_quantize_activation_f32_i8(
    const float* rotated,int8_t* quantized,float* scales,uint64_t rows,uint64_t k) {
    __shared__ float maxima[256];
    const unsigned lane=threadIdx.x;
    for(uint64_t row=blockIdx.x;row<rows;row+=gridDim.x) {
        float maximum=0.0f;
        for(uint64_t col=lane;col<k;col+=256)maximum=fmaxf(maximum,fabsf(rotated[row*k+col]));
        maxima[lane]=maximum;
        __syncthreads();
        for(unsigned stride=128;stride>0;stride/=2) {
            if(lane<stride)maxima[lane]=fmaxf(maxima[lane],maxima[lane+stride]);
            __syncthreads();
        }
        const float maximum_finite=__int_as_float(0x7f7fffff);
        const float scale=fmaxf(__fmul_rn(fminf(maxima[0],maximum_finite),1.0f/127.0f),1.0e-30f);
        if(lane==0)scales[row]=scale;
        for(uint64_t col=lane;col<k;col+=256) {
            const uint64_t index=row*k+col;
            const float quotient=__fdiv_rn(rotated[index],scale);
            quantized[index]=static_cast<int8_t>(fminf(127.0f,fmaxf(-128.0f,nearbyintf(quotient))));
        }
        __syncthreads();
    }
}

// CUDA BF16 activation contract from the pinned comfy-kitchen int8_linear.cu:
// scale=max(min(amax,BF16_MAX)*(1/127),1e-30); q=RNE(B(B(x)/B(scale))).
// amax uses the F32 rotated values, before their explicit BF16 conversion.
extern "C" __global__ void ferrum_comfy_quantize_activation_bf16_i8(
    const float* rotated, int8_t* quantized, float* scales, uint64_t rows, uint64_t k) {
    __shared__ float maxima[256];
    const unsigned lane = threadIdx.x;
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        float maximum = 0.0f;
        for (uint64_t col = lane; col < k; col += 256) {
            maximum = fmaxf(maximum, fabsf(rotated[row * k + col]));
        }
        maxima[lane] = maximum;
        __syncthreads();
        for (unsigned stride = 128; stride > 0; stride /= 2) {
            if (lane < stride) maxima[lane] = fmaxf(maxima[lane], maxima[lane + stride]);
            __syncthreads();
        }
        const float maximum_finite = ferrum_bf16_decode(0x7f7f);
        const float scale = fmaxf(__fmul_rn(fminf(maxima[0], maximum_finite), 1.0f / 127.0f), 1.0e-30f);
        if (lane == 0) scales[row] = scale;
        const float denominator = ferrum_bf16_decode(ferrum_bf16_rne(scale));
        for (uint64_t col = lane; col < k; col += 256) {
            const uint64_t index = row * k + col;
            const float numerator = ferrum_bf16_decode(ferrum_bf16_rne(rotated[index]));
            const float quotient = ferrum_bf16_decode(ferrum_bf16_rne(__fdiv_rn(numerator, denominator)));
            quantized[index] = static_cast<int8_t>(fminf(127.0f, fmaxf(-128.0f, nearbyintf(quotient))));
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float ferrum_comfy_e4m3fn(uint8_t bits) {
    const unsigned exponent = (bits >> 3) & 15;
    const unsigned mantissa = bits & 7;
    float value;
    if (exponent == 0) value = float(mantissa) * (1.0f / 512.0f);
    else if (exponent == 15 && mantissa == 7) value = __int_as_float(0x7fffffff);
    else value = ldexpf(1.0f + float(mantissa) * 0.125f, int(exponent) - 7);
    return (bits & 128) ? -value : value;
}

__device__ __forceinline__ int8_t ferrum_comfy_w4_value(float code, float scale) {
    const float value = __fmul_rn(code, scale);
    return static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, nearbyintf(value))));
}

__device__ __forceinline__ uint32_t ferrum_comfy_w4_quad(
    uint32_t packed, const float* codebook, float scale) {
    uint32_t bytes = 0;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned code = (packed >> (4 * i)) & 15u;
        const uint8_t value = static_cast<uint8_t>(ferrum_comfy_w4_value(codebook[code], scale));
        bytes |= uint32_t(value) << (8 * i);
    }
    return bytes;
}

// Even K is the low nibble, odd K the high nibble. Decode to the INT8 grid
// BEFORE channel scaling; floating codebook * scales alone is not this format.
extern "C" __global__ void ferrum_comfy_decode_codebook_w4_i8(
    const uint8_t* packed, const uint8_t* relative, const float* codebook,
    int8_t* decoded, uint64_t elements) {
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const uint64_t thread = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    // Eight consecutive codes fit in one word and share a 16-value scale.
    // Subviews need not preserve either alignment. Keep those fully scalar.
    const bool aligned = uintptr_t(packed) % alignof(uint32_t) == 0
                      && uintptr_t(decoded) % alignof(uint2) == 0;
    const uint64_t words = aligned ? elements / 8 : 0;
    for (uint64_t i = thread; i < words; i += stride) {
        const uint32_t bits = reinterpret_cast<const uint32_t*>(packed)[i];
        const float scale = ferrum_comfy_e4m3fn(relative[i / 2]);
        reinterpret_cast<uint2*>(decoded)[i] = make_uint2(
            ferrum_comfy_w4_quad(bits, codebook, scale),
            ferrum_comfy_w4_quad(bits >> 16, codebook, scale));
    }
    for (uint64_t index = words * 8 + thread; index < elements; index += stride) {
        const uint8_t word = packed[index / 2];
        const unsigned code = (index & 1) ? (word >> 4) : (word & 15);
        decoded[index] = ferrum_comfy_w4_value(
            codebook[code], ferrum_comfy_e4m3fn(relative[index / 16]));
    }
}

template<bool AddBias>
__device__ void ferrum_comfy_int8_epilogue(
    const int32_t* accumulator, const float* row_scales, const float* channel_scales,
    const uint16_t* bias, uint16_t* output, uint64_t elements, uint64_t n) {
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         index < elements; index += stride) {
        const auto column = index % n;
        const float row_scaled = __fmul_rn(__int2float_rn(accumulator[index]), row_scales[index / n]);
        float scaled = __fmul_rn(row_scaled, channel_scales[column]);
        if (AddBias) scaled = __fadd_rn(scaled, ferrum_bf16_decode(bias[column]));
        output[index] = ferrum_bf16_rne(scaled);
    }
}
extern "C" __global__ void ferrum_comfy_int8_epilogue_bf16(
    const int32_t* accumulator, const float* row_scales, const float* channel_scales,
    uint16_t* output, uint64_t elements, uint64_t n) {
    ferrum_comfy_int8_epilogue<false>(accumulator, row_scales, channel_scales, nullptr, output, elements, n);
}
extern "C" __global__ void ferrum_comfy_int8_epilogue_bias_bf16(
    const int32_t* accumulator, const float* row_scales, const float* channel_scales,
    uint16_t* output, uint64_t elements, uint64_t n, const uint16_t* bias) {
    ferrum_comfy_int8_epilogue<true>(accumulator, row_scales, channel_scales, bias, output, elements, n);
}

extern "C" __global__ void ferrum_comfy_int8_epilogue_f32(
    const int32_t* accumulator,const float* row_scales,const float* channel_scales,
    float* output,uint64_t elements,uint64_t n) {
    const uint64_t stride=uint64_t(gridDim.x)*blockDim.x;
    for(uint64_t index=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;index<elements;index+=stride) {
        const float row_scaled=__fmul_rn(__int2float_rn(accumulator[index]),row_scales[index/n]);
        output[index]=__fmul_rn(row_scaled,channel_scales[index%n]);
    }
}
