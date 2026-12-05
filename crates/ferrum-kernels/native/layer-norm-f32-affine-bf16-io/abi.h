#pragma once
#include <stdint.h>

struct FerrumLayerNormF32AffineBf16IoRequestV1 {
  uint32_t abi;
  uint32_t size;
  uint64_t rows;
  uint64_t width;
  float epsilon;
  uint32_t reserved;
};
struct FerrumLayerNormF32AffineBf16IoSpanV1 {
  uint64_t address;
  uint64_t bytes;
};
struct FerrumLayerNormF32AffineBf16IoBindingsV1 {
  FerrumLayerNormF32AffineBf16IoSpanV1 input;
  FerrumLayerNormF32AffineBf16IoSpanV1 scale;
  FerrumLayerNormF32AffineBf16IoSpanV1 bias;
  FerrumLayerNormF32AffineBf16IoSpanV1 output;
};
static_assert(sizeof(FerrumLayerNormF32AffineBf16IoRequestV1) == 32);
static_assert(sizeof(FerrumLayerNormF32AffineBf16IoBindingsV1) == 64);
extern "C" int ferrum_layer_norm_f32_affine_bf16_io_launch(
    const FerrumLayerNormF32AffineBf16IoRequestV1* request,
    const FerrumLayerNormF32AffineBf16IoBindingsV1* bindings,
    void* stream) noexcept;
