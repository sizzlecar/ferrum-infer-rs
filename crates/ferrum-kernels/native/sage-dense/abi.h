#pragma once
#include <stdint.h>

struct FerrumSageDenseRequestV1 {
  uint32_t abi, size, batches, heads, queries, keys, dimension;
  float scale;
};
struct FerrumSageDenseInfoV1 {
  uint32_t abi, size;
  uint64_t workspace_bytes;
};
struct FerrumSageDenseSpanV1 {
  uint64_t address, bytes;
};
struct FerrumSageDenseBindingsV1 {
  FerrumSageDenseSpanV1 q, k, v, y, workspace;
};
static_assert(sizeof(FerrumSageDenseRequestV1) == 32);
static_assert(sizeof(FerrumSageDenseInfoV1) == 16);
static_assert(sizeof(FerrumSageDenseBindingsV1) == 80);

// The caller owns all five spans and the current CUDA stream through the
// completion fence. These entrypoints never allocate or synchronize.
extern "C" int ferrum_sage_dense_prepare_v1(const FerrumSageDenseRequestV1 *,
                                            FerrumSageDenseInfoV1 *) noexcept;
extern "C" int ferrum_sage_dense_run_v1(const FerrumSageDenseRequestV1 *,
                                        const FerrumSageDenseBindingsV1 *,
                                        void *) noexcept;

struct FerrumSageDenseGroupRequestV1 {
  uint32_t abi, size, groups, heads, queries, prefix, suffix, dimension;
  float scale;
};
struct FerrumSageDenseGroupBindingsV1 {
  FerrumSageDenseSpanV1 q, prefix_k, prefix_v, suffix_k, suffix_v, y, workspace;
};
static_assert(sizeof(FerrumSageDenseGroupRequestV1) == 36);
static_assert(sizeof(FerrumSageDenseGroupBindingsV1) == 112);
extern "C" int
ferrum_sage_dense_group_prepare_v1(const FerrumSageDenseGroupRequestV1 *,
                                   FerrumSageDenseInfoV1 *) noexcept;
extern "C" int
ferrum_sage_dense_group_run_v1(const FerrumSageDenseGroupRequestV1 *,
                               const FerrumSageDenseGroupBindingsV1 *,
                               void *) noexcept;
