#include "abi.h"
#include <cmath>
#include <cuda_runtime.h>
#ifdef HAS_PYTORCH
#error "The native spatial attention package is independent of PyTorch"
#endif
#include "kernel_forward.h"

namespace {
using Bf16 = cutlass::bfloat16_t;
using Fmha = AttentionKernel<Bf16, cutlass::arch::Sm80, true, 32, 128, 65536, false, false>;
static_assert(Fmha::kNeedsOutputAccumulatorBuffer && sizeof(Bf16) == 2);

bool valid(const FerrumSpatialBf16RequestV1* r) {
  return r && r->abi == 1 && r->size == sizeof(*r) && r->batches > 0 &&
         r->batches <= 65535 && r->spatial > 0 && r->spatial <= 65535 &&
         r->channels == 384 && std::isfinite(r->scale) && r->scale > 0;
}
uint64_t elements(const FerrumSpatialBf16RequestV1& r) {
  return uint64_t(r.spatial) * r.channels;
}
uint64_t workspace_bytes(const FerrumSpatialBf16RequestV1& r) {
  // One sample's Q/K/V and output in token-major BF16, plus FP32 partial output.
  return elements(r) * (4 * sizeof(Bf16) + sizeof(float));
}
bool span(const FerrumSpatialBf16SpanV1& s, uint64_t expected) {
  return s.address && s.address % 16 == 0 && s.bytes == expected &&
         expected <= UINT64_MAX - s.address;
}
bool overlaps(const FerrumSpatialBf16SpanV1& a, const FerrumSpatialBf16SpanV1& b) {
  return a.address < b.address + b.bytes && b.address < a.address + a.bytes;
}
__global__ void transpose_planes(const Bf16* src, Bf16* dst, unsigned rows, unsigned cols) {
  __shared__ uint16_t tile[32][33];
  const uint64_t offset = uint64_t(blockIdx.z) * rows * cols;
  unsigned x = blockIdx.x * 32 + threadIdx.x;
  for (unsigned j = threadIdx.y; j < 32; j += blockDim.y) {
    unsigned y = blockIdx.y * 32 + j;
    if (x < cols && y < rows) tile[j][threadIdx.x] = src[offset + uint64_t(y) * cols + x].raw();
  }
  __syncthreads();
  x = blockIdx.y * 32 + threadIdx.x;
  for (unsigned j = threadIdx.y; j < 32; j += blockDim.y) {
    unsigned y = blockIdx.x * 32 + j;
    if (x < rows && y < cols) dst[offset + uint64_t(y) * rows + x] = Bf16::bitcast(tile[threadIdx.x][j]);
  }
}
int transpose(const Bf16* src, Bf16* dst, unsigned rows, unsigned cols, unsigned planes, cudaStream_t stream) {
  transpose_planes<<<dim3((cols+31)/32,(rows+31)/32,planes),dim3(32,8),0,stream>>>(src,dst,rows,cols);
  return int(cudaGetLastError());
}
}

extern "C" __attribute__((visibility("default"))) int
ferrum_cutlass_spatial_bf16_prepare_v1(const FerrumSpatialBf16RequestV1* r, FerrumSpatialBf16InfoV1* info) noexcept {
  if (!valid(r) || !info) return -1;
  constexpr int shared = sizeof(Fmha::SharedStorage);
  if (shared > 0xc000) {
    auto e = cudaFuncSetAttribute(attention_kernel_batched_impl<Fmha>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
    if (e != cudaSuccess) return int(e);
  }
  *info = {1, sizeof(*info), workspace_bytes(*r)};
  return 0;
}

extern "C" __attribute__((visibility("default"))) int
ferrum_cutlass_spatial_bf16_run_v1(const FerrumSpatialBf16RequestV1* r, const FerrumSpatialBf16BindingsV1* b, void* stream_ptr) noexcept {
  if (!valid(r) || !b) return -1;
  const uint64_t n = elements(*r), image_bytes = n * r->batches * sizeof(Bf16);
  if (!span(b->qkv,3*image_bytes) || !span(b->output,image_bytes) || !span(b->workspace,workspace_bytes(*r)) ||
      overlaps(b->qkv,b->output) || overlaps(b->qkv,b->workspace) || overlaps(b->output,b->workspace)) return -2;
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  auto* packed = reinterpret_cast<Bf16*>(b->workspace.address);
  Fmha::Params p{};
  p.query_ptr = packed; p.key_ptr = packed+n; p.value_ptr = packed+2*n; p.output_ptr = packed+3*n;
  p.output_accum_ptr = reinterpret_cast<float*>(packed+4*n);
  p.num_batches = p.num_heads = 1;
  p.num_queries = p.num_keys = p.num_keys_absolute = r->spatial;
  p.head_dim = p.head_dim_value = r->channels;
  p.q_strideM = p.k_strideM = p.v_strideM = p.o_strideM = r->channels;
  p.q_strideH = p.k_strideH = p.v_strideH = r->channels;
  p.q_strideB = p.k_strideB = p.v_strideB = n;
  p.scale = r->scale;
  for (unsigned sample=0; sample<r->batches; ++sample) {
    auto* input = reinterpret_cast<const Bf16*>(b->qkv.address) + 3*n*sample;
    auto* output = reinterpret_cast<Bf16*>(b->output.address) + n*sample;
    int status = transpose(input,packed,r->channels,r->spatial,3,stream);
    if (status) return status;
    attention_kernel_batched_impl<Fmha><<<p.getBlocksGrid(),p.getThreadsGrid(),sizeof(Fmha::SharedStorage),stream>>>(p);
    auto e=cudaGetLastError();
    if (e!=cudaSuccess) return int(e);
    status=transpose(p.output_ptr,output,r->spatial,r->channels,1,stream);
    if (status) return status;
  }
  return 0;
}
