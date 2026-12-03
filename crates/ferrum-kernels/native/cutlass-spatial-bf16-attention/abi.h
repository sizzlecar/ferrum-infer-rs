#pragma once
#include <stdint.h>
struct FerrumSpatialBf16RequestV1 {
  uint32_t abi, size, batches, spatial, channels;
  float scale;
};
struct FerrumSpatialBf16SpanV1 { uint64_t address, bytes; };
struct FerrumSpatialBf16BindingsV1 { FerrumSpatialBf16SpanV1 qkv, output, workspace; };
struct FerrumSpatialBf16InfoV1 { uint32_t abi, size; uint64_t workspace_bytes; };
static_assert(sizeof(FerrumSpatialBf16RequestV1) == 24 && sizeof(FerrumSpatialBf16BindingsV1) == 48 && sizeof(FerrumSpatialBf16InfoV1) == 16, "spatial attention ABI");
extern "C" int ferrum_cutlass_spatial_bf16_prepare_v1(const FerrumSpatialBf16RequestV1*, FerrumSpatialBf16InfoV1*) noexcept;
extern "C" int ferrum_cutlass_spatial_bf16_run_v1(const FerrumSpatialBf16RequestV1*, const FerrumSpatialBf16BindingsV1*, void*) noexcept;
