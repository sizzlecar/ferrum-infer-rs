//! CUDA provider for the standard causal paged-attention operation.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use cudarc::cublas::CudaBlas;
use cudarc::driver::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use ferrum_runtime::{
    causal_paged_attention_contract, AllocationLifetime, AttributeId, BatchedOperationInvocation,
    CapabilityId, ContractVersion, DeviceBatchingForm, DeviceReusableExecutionTopologyFingerprint,
    DeviceRuntime, DynamicStorageAllocator, DynamicStorageProfile, DynamicStorageRequirement,
    DynamicStorageView, ElementType, EncodedDeviceOperation, EncodedReusableExecutionBindings,
    OperationBufferStorageKind, OperationContract, OperationFailure, OperationInvocation,
    OperationProvider, OperationProviderDescriptor, OperationResourceEstimate,
    OperationResourceEstimateRequest, OperationResourceEstimator, ProfilePhase, ProviderId,
    ProviderStorageBindingRequirement, ProviderWorkspaceRequirement, ProviderWorkspaceReusePolicy,
    ProviderWorkspaceScope, ProviderWorkspaceSizeFormula, QuantizationFormatId,
    ResolvedTensorLayout, ResolvedValueBinding, ResolvedValueRole, ReusableExecutionTopology,
    ReusableExecutionTopologyRequest, ReusableExecutionValueAddress,
    ReusableExecutionWorkspaceAddress, SemanticValue, VNextError, WeightFormatId,
    CAUSAL_PAGED_ATTENTION_F16_CAPABILITY_ID,
};
use ferrum_types::{
    AttentionExecutionPolicy, CausalDecodeAttentionGrouping, ProgramBindingUploadStrategy,
    CUDA_NATIVE_ADAPTIVE_V1_MAX_SEQUENCE_TOKENS,
};
use sha2::{Digest, Sha256};

use super::replay_encoding::{Encoding, EncodingTarget};
use super::{
    attach_invocation_binding, ensure_estimator_request, estimate, launch_gemm_bf16,
    provider_failure, ProjectionWeightSupport,
};
#[cfg(feature = "vllm-marlin")]
use super::{
    marlin_fp8_weights::resolve_marlin_fp8_weight,
    moe_weights::{
        resolve_compressed_tensors_marlin_matrix_weight,
        resolve_compressed_tensors_symmetric_marlin_matrix_weight,
        resolve_gptq_marlin_matrix_weight, COMPRESSED_TENSORS_MARLIN_CAPABILITY_ID,
        COMPRESSED_TENSORS_MARLIN_QUANTIZATION_FORMAT_ID,
        COMPRESSED_TENSORS_MARLIN_SYMMETRIC_CAPABILITY_ID,
        COMPRESSED_TENSORS_MARLIN_SYMMETRIC_QUANTIZATION_FORMAT_ID,
        COMPRESSED_TENSORS_MARLIN_SYMMETRIC_WEIGHT_FORMAT_ID,
        COMPRESSED_TENSORS_MARLIN_WEIGHT_FORMAT_ID, GPTQ_MARLIN_CAPABILITY_ID,
        GPTQ_MARLIN_QUANTIZATION_FORMAT_ID, GPTQ_MARLIN_WEIGHT_FORMAT_ID,
    },
    MarlinProjectionRuntime,
};
#[cfg(feature = "vllm-marlin")]
use crate::backend::cuda::vllm_marlin::MarlinF16WeightType;
#[cfg(feature = "vllm-paged-attn-v2")]
use crate::backend::cuda::vllm_paged_attn::{
    dispatch_vnext_addressed_paged_attention_raw, VnextAddressedPagedAttentionKernel,
};
use crate::backend::cuda::vnext_ops::VALUE_ALIGNMENT_BYTES;
use crate::backend::cuda::vnext_ops::{
    binding, contiguous_token_region, contract_error, implementation_fingerprint,
    DENSE_SAFETENSORS_FORMAT_ID, THREADS_PER_BLOCK, VNEXT_KV_PAGE_BYTES,
};
use crate::backend::cuda::vnext_replay::CudaCommandReplayKeyBuilder;
use crate::backend::cuda::vnext_runtime::{
    CudaBufferRegion, CudaDeviceBuffer, CudaDeviceCommand, CudaDeviceRuntime,
    CudaDeviceRuntimeError,
};
#[cfg(feature = "vllm-marlin")]
use crate::marlin_fp8_materializer::{
    MARLIN_FP8_CAPABILITY_ID, MARLIN_FP8_GROUP128_QUANTIZATION_FORMAT_ID,
    MARLIN_FP8_GROUP128_WEIGHT_FORMAT_ID, MARLIN_FP8_QUANTIZATION_FORMAT_ID,
    MARLIN_FP8_WEIGHT_FORMAT_ID,
};

const PROVIDER_ID: &str = "provider.cuda.causal_paged_attention.f16";
const ESTIMATOR_ID: &str = "resource-estimator.cuda.causal_paged_attention.f16";
const GEMMA4_PROVIDER_ID: &str = "provider.cuda.gemma4_causal_paged_attention.f16";
const GEMMA4_ESTIMATOR_ID: &str = "resource-estimator.cuda.gemma4_causal_paged_attention.f16";
mod attention_kernels;
mod batch_decode;
mod bindings;
mod encoding;
mod enqueue;
mod explicit_decode;
mod indexed_qsa;
#[cfg(test)]
#[path = "causal_attention/int8_tests.rs"]
mod int8_tests;
mod launch;
#[cfg(test)]
#[path = "causal_attention/numerical_tests.rs"]
mod numerical_tests;
mod precision;
mod projection;
mod projection_kernels;
mod provider;
mod qsa_prefill;
pub(in crate::backend::cuda::vnext_ops) mod segment_bindings;
mod shape;
mod topology;
mod workspace;
use super::native_matrix;
use super::q8act_attention::PreparedAttentionProjections;
use crate::backend::cuda::vnext_ops::native_blocks::q8act::{PackedActivation, Q8ActKernels};
use crate::backend::cuda::vnext_ops::native_blocks::{weights, CudaNativeBlockKernels};
#[cfg(test)]
use attention_kernels::{
    grouped_fallback_block_threads, launch_addressed_varlen_attention, launch_attention_scan,
};
use attention_kernels::{
    launch_attention_gate, launch_fallback_attention, launch_prepare, launch_prepare_with_rope,
    launch_qsa_decode_256, launch_residual, launch_rms_norm, launch_selected_attention,
};
use bindings::{
    binding_addresses, binding_payload, encode_reusable_attention_bindings, enqueue_bindings,
    paged_state_regions, prepare_causal_program_binding_writes, scale_state_regions,
    state_is_sequence_owned, visit_binding_addresses, CausalAttentionBinding,
};
use encoding::encode_attention;
use enqueue::{enqueue_attention, enqueue_packed_attention};
use ferrum_runtime::{
    causal_paged_attention_f32_master_contract, causal_paged_attention_f32_master_int8_kv_contract,
    causal_paged_attention_int8_kv_contract, CheckpointBoundaryConstraint,
    CheckpointCompletedInputCapture, CheckpointInputDependency, CheckpointPartitionNumerics,
    ProviderCheckpointCapability, ProviderCheckpointContract, ProviderCheckpointStateLayout,
    ProviderCheckpointStatePort, CAUSAL_PAGED_ATTENTION_F32_MASTER_CAPABILITY_ID,
    CAUSAL_PAGED_ATTENTION_F32_MASTER_INT8_KV_CAPABILITY_ID,
    CAUSAL_PAGED_ATTENTION_INT8_KV_CAPABILITY_ID,
};
use ferrum_runtime::{ProjectionRole, Q8ActAttentionProfile};
use launch::{
    adjacent_qsa_decode, native_projection_extra_dispatches, packed_fallback_geometry,
    packed_fallback_launch, physical_dispatch_count, sequence_local_dispatch_count,
    validate_packed_token_ranges, CausalAttentionLaunch, PackedCausalAttentionLaunch,
    PackedFallbackLaunch, PackedPrepareLaunch, RotarySource,
};
use precision::CausalPrecision;
#[cfg(all(test, feature = "vllm-marlin"))]
use projection::{
    causal_projection_abi, causal_projection_weight_abi, marlin_projection_replay_tag,
    CausalProjectionAbi, CausalProjectionWeightAbi,
};
use projection::{
    push_shared_projection_weight, push_shared_weight, validate_signature, CausalProjection,
    SharedProjectionWeight, SharedRegions,
};
use projection_kernels::{launch_causal_projection, launch_causal_qkv, prepare_mxfp8};
use provider::storage_bindings;
use shape::{
    unsigned_attribute, CausalAttentionShape, CausalKvLayout, CudaCausalAttentionShape,
    QsaGroupMask,
};
#[cfg(test)]
use topology::reusable_fixed_attention_topology_from_rows;
use topology::{
    execution_context_identity, reusable_attention_topology, reusable_attention_topology_from_rows,
    single_mrope_decode, CausalAttentionKernelPath, CausalAttentionReplayEnvelope,
    CausalAttentionReplayTopology, CausalAttentionTopologyRow, ResidentCausalReplayTopology,
};
use workspace::{align_up, aligned_bytes, scratch_pointer, BindingLayout, ScratchLayout};

/// Keep the provider, resource estimator and runtime sensitive to every
/// implementation file extracted from this module, in a single stable order.
pub(in crate::backend::cuda::vnext_ops) fn implementation_sources() -> &'static [&'static [u8]] {
    const SOURCES: &[&[u8]] = &[
        include_bytes!("causal_attention/attention_kernels.rs"),
        include_bytes!("causal_attention/bindings.rs"),
        include_bytes!("causal_attention/encoding.rs"),
        include_bytes!("causal_attention/encoding/dispatch.rs"),
        include_bytes!("causal_attention/encoding/participants.rs"),
        include_bytes!("causal_attention/encoding/replay.rs"),
        include_bytes!("causal_attention/encoding/shared.rs"),
        include_bytes!("causal_attention/enqueue.rs"),
        include_bytes!("causal_attention/launch.rs"),
        include_bytes!("causal_attention/projection.rs"),
        include_bytes!("causal_attention/projection_kernels.rs"),
        include_bytes!("causal_attention/provider.rs"),
        include_bytes!("causal_attention/shape.rs"),
        include_bytes!("causal_attention/topology.rs"),
        include_bytes!("causal_attention/workspace.rs"),
    ];
    SOURCES
}

const PREPARE_FUNCTION: &str = "vnext_causal_prepare_f16";
const ATTENTION_FUNCTION: &str = "vnext_causal_attention_f16";
const GROUPED_ATTENTION_FUNCTION: &str = "vnext_causal_attention_grouped_f16";
const VARLEN_ADDRESSED_FUNCTION: &str = "vnext_paged_varlen_attn_vllm_addressed_f16";
const VARLEN_TILED_ADDRESSED_FUNCTION: &str = "vnext_paged_varlen_attn_vllm_tiled_q4_addressed_f16";
const ATTENTION_GATE_FUNCTION: &str = "qwen35_apply_attention_gate_f16";
const COMPUTE_TOKEN_MAJOR_OPERATION: &str = "vnext.causal_attention.token_major_fallback";
const COMPUTE_VLLM_FALLBACK_OPERATION: &str = "vnext.causal_attention.vllm_addressed_fallback";
const COMPUTE_VLLM_VARLEN_OPERATION: &str = "vnext.causal_attention.vllm_varlen_addressed";
const COMPUTE_VLLM_VARLEN_TILED_OPERATION: &str = "vnext.causal_attention.vllm_varlen_q4_addressed";
const COMPUTE_VLLM_DECODE_V1_OPERATION: &str =
    "vnext.causal_attention.vllm_paged_attention_v1_addressed";
const COMPUTE_VLLM_DECODE_V2_OPERATION: &str =
    "vnext.causal_attention.vllm_paged_attention_v2_addressed";
const COMPUTE_MIXED_OPERATION: &str = "vnext.causal_attention.mixed_native_paths";
const COMPUTE_FIXED_OPERATION: &str = "vnext.causal_attention.fixed_capacity_native_paths";
const SCRATCH_ALIGNMENT: u64 = 16;
const POINTER_BYTES: u64 = std::mem::size_of::<u64>() as u64;
// table entries, source start, active tokens, sequence tokens, packed token
// start, and one reserved word keep the following u64 page table aligned.
const BINDING_CONTROL_WORDS: usize = 6;
const BINDING_CONTROL_BYTES: u64 = (BINDING_CONTROL_WORDS * std::mem::size_of::<i32>()) as u64;
const BINDING_SEQUENCE_LENGTH_OFFSET: u64 = 3 * std::mem::size_of::<i32>() as u64;
const BINDING_NUMERICAL_STATUS_OFFSET: u64 = 5 * std::mem::size_of::<i32>() as u64;
const INT8_NUMERICAL_FAILURE_MASK: u32 = 1 << 31;
const WARP_THREADS: u32 = 32;
const GROUPED_FALLBACK_DEFAULT_KV_TILE_TOKENS: u64 = 16;
const GROUPED_FALLBACK_GEMMA_LOCAL_KV_TILE_TOKENS: u64 = 32;
const MAXIMUM_GROUPED_QUERY_HEADS_PER_KV: u32 = 16;
const MAXIMUM_HEAD_DIM: u64 = 512;
const MAXIMUM_STANDARD_HEAD_DIM: u64 = 256;
const MAXIMUM_VARLEN_HEAD_DIM: u64 = 256;
const VLLM_BLOCK_TOKENS: u64 = 16;
const QSA_DECODE_256_MAX_TOKENS: u64 = 2048;
const VLLM_PARTITION_TOKENS: u64 = CUDA_NATIVE_ADAPTIVE_V1_MAX_SEQUENCE_TOKENS;
const VARLEN_DEFAULT_SHARED_LIMIT_BYTES: u64 = 48 * 1024;
const VARLEN_STATIC_SHARED_RESERVE_BYTES: u64 = 1024;
const VARLEN_DYNAMIC_SHARED_BUDGET_BYTES: u64 =
    VARLEN_DEFAULT_SHARED_LIMIT_BYTES - VARLEN_STATIC_SHARED_RESERVE_BYTES;
const VARLEN_TILED_QUERY_TOKENS: u64 = 4;

pub(in crate::backend::cuda::vnext_ops) struct CudaCausalPagedAttentionProvider {
    descriptor: OperationProviderDescriptor,
    functions: CausalAttentionFunctions,
    attention_policy: AttentionExecutionPolicy,
    program_binding_upload_strategy: ProgramBindingUploadStrategy,
    packed_decode_prepare_gate: bool,
    decode_attention_grouping: CausalDecodeAttentionGrouping,
    causal_decode_kv_reuse: ferrum_types::CausalDecodeKvReuse,
    execution_context_limit: Option<usize>,
    semantics: CausalAttentionSemantics,
    precision: CausalPrecision,
    q8act: bool,
    upstream: bool,
    #[cfg(feature = "vllm-marlin")]
    projection_runtime: Option<MarlinProjectionRuntime>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CausalAttentionSemantics {
    Standard,
    QsaWithinBudget,
    QsaIndexed,
    QsaWithinBudgetMrope,
    QsaIndexedMrope,
    ExplicitRope,
    StandardInt8,
    Gemma4,
}

impl CausalAttentionSemantics {
    const fn is_qsa(self) -> bool {
        matches!(self, Self::QsaWithinBudget | Self::QsaIndexed) || self.is_mrope()
    }

    const fn is_mrope(self) -> bool {
        matches!(self, Self::QsaWithinBudgetMrope | Self::QsaIndexedMrope)
    }

    const fn is_indexed(self) -> bool {
        matches!(self, Self::QsaIndexed | Self::QsaIndexedMrope)
    }

    const fn uses_sequence_local_attention(self) -> bool {
        matches!(self, Self::ExplicitRope | Self::QsaIndexed) || self.is_mrope()
    }

    const fn provider_id(self) -> &'static str {
        match self {
            Self::Standard => PROVIDER_ID,
            Self::QsaWithinBudget => "provider.cuda.qsa.within_budget.bf16",
            Self::QsaIndexed => "provider.cuda.qsa.indexed.bf16",
            Self::QsaWithinBudgetMrope => "provider.cuda.qsa.within_budget.mrope.bf16",
            Self::QsaIndexedMrope => "provider.cuda.qsa.indexed.mrope.bf16",
            Self::ExplicitRope => "provider.cuda.causal_paged_attention.explicit-rope.f16",
            Self::StandardInt8 => "provider.cuda.causal_paged_attention.f16.int8-kv",
            Self::Gemma4 => GEMMA4_PROVIDER_ID,
        }
    }

    const fn estimator_id(self) -> &'static str {
        match self {
            Self::Standard => ESTIMATOR_ID,
            Self::QsaWithinBudget => "resource-estimator.cuda.qsa.within_budget.bf16",
            Self::QsaIndexed => "resource-estimator.cuda.qsa.indexed.bf16",
            Self::QsaWithinBudgetMrope => "resource-estimator.cuda.qsa.within_budget.mrope.bf16",
            Self::QsaIndexedMrope => "resource-estimator.cuda.qsa.indexed.mrope.bf16",
            Self::ExplicitRope => {
                "resource-estimator.cuda.causal_paged_attention.explicit-rope.f16"
            }
            Self::StandardInt8 => "resource-estimator.cuda.causal_paged_attention.f16.int8-kv",
            Self::Gemma4 => GEMMA4_ESTIMATOR_ID,
        }
    }

    const fn input_count(self) -> u32 {
        match self {
            Self::Standard => 9,
            Self::QsaWithinBudget => 8,
            Self::QsaIndexed => 9,
            Self::QsaWithinBudgetMrope => 9,
            Self::QsaIndexedMrope => 10,
            Self::ExplicitRope => 11,
            Self::StandardInt8 => 10,
            Self::Gemma4 => 10,
        }
    }

    const fn has_post_attention_norm(self) -> bool {
        matches!(self, Self::Gemma4)
    }

    const fn int8_kv(self) -> bool {
        matches!(self, Self::StandardInt8)
    }

    const fn kv_port(self) -> u32 {
        if self.is_qsa() {
            7
        } else {
            8
        }
    }

    const fn projection_ports(self) -> [u32; 4] {
        if self.is_qsa() {
            [1, 2, 3, 4]
        } else {
            [2, 3, 4, 5]
        }
    }

    const fn is_state(self, ordinal: u32) -> bool {
        ordinal == self.kv_port() || (self.int8_kv() && ordinal == 9)
    }

    const fn fingerprint_tag(self) -> &'static [u8] {
        match self {
            Self::Standard => b"standard-causal-attention-v2",
            Self::QsaWithinBudget => b"qsa-within-budget-bf16-v1",
            Self::QsaIndexed => b"qsa-indexed-bf16-v1",
            Self::QsaWithinBudgetMrope => b"qsa-within-budget-mrope-bf16-v1",
            Self::QsaIndexedMrope => b"qsa-indexed-mrope-bf16-v1",
            Self::ExplicitRope => b"explicit-table-half-split-causal-attention-f16-v1",
            Self::StandardInt8 => b"standard-causal-attention-int8-f32-scales-v1",
            Self::Gemma4 => b"gemma4-causal-attention-v1",
        }
    }
}

#[derive(Clone)]
struct CausalAttentionFunctions {
    participant_prefill: bool,
    ordered_rows: super::ordered_rows::OrderedRows,
    mxfp8: Option<super::mxfp8::RoundActivations>,
    weight_support: ProjectionWeightSupport,
    native: CudaNativeBlockKernels,
    q8act: Option<Q8ActKernels>,

    upstream: Option<Arc<super::q8act_attention::upstream::Runtime>>,
    rms_norm: CudaFunction,
    prepare: CudaFunction,
    gather_decode_lengths: CudaFunction,
    gather_decode_lengths_indexed: CudaFunction,
    #[cfg(feature = "cuda-indexed-causal-attention")]
    gather_decode_lengths_fixed_capacity: CudaFunction,
    #[cfg(feature = "cuda-causal-gqa2")]
    gather_decode_lengths_unified_v2: CudaFunction,
    attention: CudaFunction,
    grouped_attention: CudaFunction,
    decode_256_bf16: CudaFunction,
    indexed_256_bf16: CudaFunction,
    indexed_merge_256_bf16: CudaFunction,
    qsa_prefill: Option<CudaFunction>,
    varlen_addressed: CudaFunction,
    varlen_tiled_addressed: CudaFunction,
    attention_gate: CudaFunction,
    residual_add: CudaFunction,
    residual_add_inplace: Option<CudaFunction>,
}

impl CudaCausalPagedAttentionProvider {
    pub(in crate::backend::cuda::vnext_ops) fn new_dense_bf16(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::new_for_contract_and_weights(
            runtime,
            AttentionExecutionPolicy::Portable,
            &ferrum_runtime::causal_paged_attention_bf16_contract().map_err(contract_error)?,
            ferrum_runtime::CAUSAL_PAGED_ATTENTION_BF16_CAPABILITY_ID,
            CausalAttentionSemantics::Standard,
            CausalPrecision::Bf16,
            ProjectionWeightSupport::DenseBf16,
        )
    }

    pub(in crate::backend::cuda::vnext_ops) fn new_qsa_within_budget_bf16(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::new_for_contract_and_weights(
            runtime,
            AttentionExecutionPolicy::Portable,
            &ferrum_runtime::qsa_within_budget_bf16_contract().map_err(contract_error)?,
            ferrum_runtime::QSA_WITHIN_BUDGET_BF16_CAPABILITY_ID,
            CausalAttentionSemantics::QsaWithinBudget,
            CausalPrecision::Bf16,
            ProjectionWeightSupport::DenseBf16,
        )
    }

    pub(in crate::backend::cuda::vnext_ops) fn new_qsa_indexed_bf16(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::new_for_contract_and_weights(
            runtime,
            AttentionExecutionPolicy::Portable,
            &ferrum_runtime::qsa_indexed_bf16_contract().map_err(contract_error)?,
            ferrum_runtime::QSA_INDEXED_BF16_CAPABILITY_ID,
            CausalAttentionSemantics::QsaIndexed,
            CausalPrecision::Bf16,
            ProjectionWeightSupport::DenseBf16,
        )
    }

    pub(in crate::backend::cuda::vnext_ops) fn new_qsa_mrope_bf16(
        runtime: &CudaDeviceRuntime,
        indexed: bool,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        use ferrum_runtime::QsaMropeOp;
        let (op, semantics) = if indexed {
            (
                QsaMropeOp::Indexed,
                CausalAttentionSemantics::QsaIndexedMrope,
            )
        } else {
            (
                QsaMropeOp::WithinBudget,
                CausalAttentionSemantics::QsaWithinBudgetMrope,
            )
        };
        Self::new_for_contract_and_weights(
            runtime,
            AttentionExecutionPolicy::Portable,
            &op.contract().map_err(contract_error)?,
            op.capability_id(),
            semantics,
            CausalPrecision::Bf16,
            ProjectionWeightSupport::DenseBf16,
        )
    }

    pub(in crate::backend::cuda::vnext_ops) fn new_explicit_rope_bf16(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let mut provider = Self::new_for_contract_and_weights(
            runtime,
            AttentionExecutionPolicy::Portable,
            &ferrum_runtime::causal_paged_attention_explicit_rope_bf16_contract()
                .map_err(contract_error)?,
            ferrum_runtime::CAUSAL_PAGED_ATTENTION_EXPLICIT_ROPE_BF16_CAPABILITY_ID,
            CausalAttentionSemantics::ExplicitRope,
            CausalPrecision::Bf16,
            ProjectionWeightSupport::DenseBf16,
        )?;
        provider.packed_decode_prepare_gate = false;
        provider.descriptor = provider
            .descriptor
            .with_checkpoint_capability(ferrum_runtime::ProviderCheckpointCapability::Unsupported);
        Ok(provider)
    }
    pub(in crate::backend::cuda::vnext_ops) fn new_dense_f16(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let contract = causal_paged_attention_contract().map_err(contract_error)?;
        Self::new_for_contract_and_weights(
            runtime,
            AttentionExecutionPolicy::Portable,
            &contract,
            CAUSAL_PAGED_ATTENTION_F16_CAPABILITY_ID,
            CausalAttentionSemantics::Standard,
            CausalPrecision::F16,
            ProjectionWeightSupport::DenseF16,
        )
    }
    pub(in crate::backend::cuda::vnext_ops) fn new_explicit_rope_f16(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let contract = ferrum_runtime::causal_paged_attention_explicit_rope_f16_contract()
            .map_err(contract_error)?;
        let mut provider = Self::new_for_contract_and_weights(
            runtime,
            AttentionExecutionPolicy::Portable,
            &contract,
            ferrum_runtime::CAUSAL_PAGED_ATTENTION_EXPLICIT_ROPE_F16_CAPABILITY_ID,
            CausalAttentionSemantics::ExplicitRope,
            CausalPrecision::F16,
            ProjectionWeightSupport::DenseF16,
        )?;
        // Keep the per-row prepare calls. Only packed one-token table slices
        // at lane-stable addresses are eligible for graph capture.
        provider.packed_decode_prepare_gate = false;
        provider.descriptor = provider
            .descriptor
            .with_checkpoint_capability(ferrum_runtime::ProviderCheckpointCapability::Unsupported);
        Ok(provider)
    }
    pub(in crate::backend::cuda::vnext_ops) fn new_upstream(
        runtime: &CudaDeviceRuntime,
        profile: ferrum_runtime::UpstreamMarkerV2Profile,
        attention_policy: AttentionExecutionPolicy,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        if !matches!(
            profile,
            ferrum_runtime::UpstreamMarkerV2Profile::Causal
                | ferrum_runtime::UpstreamMarkerV2Profile::CausalPrefill
                | ferrum_runtime::UpstreamMarkerV2Profile::CausalG32MmqPrefill
                | ferrum_runtime::UpstreamMarkerV2Profile::CausalExtraPrefill
                | ferrum_runtime::UpstreamMarkerV2Profile::CausalExtraLargePrefill
                | ferrum_runtime::UpstreamMarkerV2Profile::CausalExtraAllRows
                | ferrum_runtime::UpstreamMarkerV2Profile::CausalQ6F16
        ) {
            return Err(CudaDeviceRuntimeError::contract("not a causal profile"));
        }
        Self::new_for_contract(
            runtime,
            attention_policy,
            &profile.contract().map_err(contract_error)?,
            profile.capability_id(),
            CausalAttentionSemantics::Standard,
            CausalPrecision::F32Master,
        )
    }

    pub(in crate::backend::cuda::vnext_ops) fn new_q8act(
        runtime: &CudaDeviceRuntime,
        attention_policy: AttentionExecutionPolicy,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let profile = Q8ActAttentionProfile::Causal;
        Self::new_for_contract(
            runtime,
            attention_policy,
            &profile.contract().map_err(contract_error)?,
            profile.capability_id(),
            CausalAttentionSemantics::Standard,
            CausalPrecision::F32Master,
        )
    }
    pub(in crate::backend::cuda::vnext_ops) fn new_int8_kv(
        runtime: &CudaDeviceRuntime,
        attention_policy: AttentionExecutionPolicy,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let contract = causal_paged_attention_int8_kv_contract().map_err(contract_error)?;
        Self::new_for_contract(
            runtime,
            attention_policy,
            &contract,
            CAUSAL_PAGED_ATTENTION_INT8_KV_CAPABILITY_ID,
            CausalAttentionSemantics::StandardInt8,
            CausalPrecision::F16,
        )
    }

    pub(in crate::backend::cuda::vnext_ops) fn new_f32_master_int8_kv(
        runtime: &CudaDeviceRuntime,
        attention_policy: AttentionExecutionPolicy,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let contract =
            causal_paged_attention_f32_master_int8_kv_contract().map_err(contract_error)?;
        Self::new_for_contract(
            runtime,
            attention_policy,
            &contract,
            CAUSAL_PAGED_ATTENTION_F32_MASTER_INT8_KV_CAPABILITY_ID,
            CausalAttentionSemantics::StandardInt8,
            CausalPrecision::F32Master,
        )
    }

    pub(in crate::backend::cuda::vnext_ops) fn new(
        runtime: &CudaDeviceRuntime,
        attention_policy: AttentionExecutionPolicy,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        if !attention_policy.is_resolved() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA causal attention policy must be resolved before provider construction",
            ));
        }
        let contract = causal_paged_attention_contract().map_err(contract_error)?;
        Self::new_for_contract(
            runtime,
            attention_policy,
            &contract,
            CAUSAL_PAGED_ATTENTION_F16_CAPABILITY_ID,
            CausalAttentionSemantics::Standard,
            CausalPrecision::F16,
        )
    }

    pub(in crate::backend::cuda::vnext_ops) fn new_f32_master(
        runtime: &CudaDeviceRuntime,
        attention_policy: AttentionExecutionPolicy,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let contract = causal_paged_attention_f32_master_contract().map_err(contract_error)?;
        Self::new_for_contract(
            runtime,
            attention_policy,
            &contract,
            CAUSAL_PAGED_ATTENTION_F32_MASTER_CAPABILITY_ID,
            CausalAttentionSemantics::Standard,
            CausalPrecision::F32Master,
        )
    }

    pub(in crate::backend::cuda::vnext_ops) fn new_f32_master_gguf_f16_projections(
        runtime: &CudaDeviceRuntime,
        attention_policy: AttentionExecutionPolicy,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let contract =
            ferrum_runtime::causal_paged_attention_f32_master_gguf_f16_projections_contract()
                .map_err(contract_error)?;
        Self::new_for_contract(
            runtime,
            attention_policy,
            &contract,
            ferrum_runtime::CAUSAL_PAGED_ATTENTION_F32_MASTER_GGUF_F16_PROJECTIONS_CAPABILITY_ID,
            CausalAttentionSemantics::Standard,
            CausalPrecision::F32Master,
        )
    }

    /// Builds the CUDA provider for Gemma 4's sandwich-normalized attention.
    ///
    /// The contract and capability are supplied by the registration layer so
    /// this implementation module does not depend on a model-family module.
    /// The expected Gemma contract keeps the standard inputs 0..=8 and adds
    /// post-attention RMSNorm weight at input 9.
    pub(in crate::backend::cuda::vnext_ops) fn new_gemma4(
        runtime: &CudaDeviceRuntime,
        attention_policy: AttentionExecutionPolicy,
        contract: &dyn OperationContract,
        capability_id: &str,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::new_for_contract(
            runtime,
            attention_policy,
            contract,
            capability_id,
            CausalAttentionSemantics::Gemma4,
            CausalPrecision::F16,
        )
    }

    fn new_for_contract(
        runtime: &CudaDeviceRuntime,
        attention_policy: AttentionExecutionPolicy,
        contract: &dyn OperationContract,
        capability_id: &str,
        semantics: CausalAttentionSemantics,
        precision: CausalPrecision,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::new_for_contract_and_weights(
            runtime,
            attention_policy,
            contract,
            capability_id,
            semantics,
            precision,
            ProjectionWeightSupport::LegacyFormats,
        )
    }

    fn new_for_contract_and_weights(
        runtime: &CudaDeviceRuntime,
        attention_policy: AttentionExecutionPolicy,
        contract: &dyn OperationContract,
        capability_id: &str,
        semantics: CausalAttentionSemantics,
        precision: CausalPrecision,
        weight_support: ProjectionWeightSupport,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        if semantics.int8_kv() && attention_policy != AttentionExecutionPolicy::Portable {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA INT8 KV requires the portable attention provider; native-adaptive has no INT8 KV ABI",
            ));
        }
        if semantics.has_post_attention_norm() && precision != CausalPrecision::F16 {
            return Err(CudaDeviceRuntimeError::contract(
                "post-normalized causal attention has no declared F32-master contract",
            ));
        }
        if !attention_policy.is_resolved() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA causal attention policy must be resolved before provider construction",
            ));
        }
        let capability = CapabilityId::new(capability_id).map_err(contract_error)?;
        if !runtime.descriptor().capabilities.contains(&capability) {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA runtime does not advertise causal paged attention",
            ));
        }

        let rounded_gguf = super::gguf_f16_projection::is_operation(&contract.descriptor().id);
        let q8act =
            contract.descriptor().id.as_str() == Q8ActAttentionProfile::Causal.operation_id();
        let upstream_profile = [
            ferrum_runtime::UpstreamMarkerV2Profile::Causal,
            ferrum_runtime::UpstreamMarkerV2Profile::CausalPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::CausalG32MmqPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::CausalExtraPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::CausalExtraLargePrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::CausalExtraAllRows,
            ferrum_runtime::UpstreamMarkerV2Profile::CausalQ6F16,
        ]
        .into_iter()
        .find(|profile| profile.operation_id() == contract.descriptor().id.as_str());
        let upstream = upstream_profile.is_some();
        if weight_support != ProjectionWeightSupport::LegacyFormats
            && (attention_policy != AttentionExecutionPolicy::Portable
                || precision.hidden() != weight_support.element_type()
                || !matches!(
                    semantics,
                    CausalAttentionSemantics::Standard
                        | CausalAttentionSemantics::ExplicitRope
                        | CausalAttentionSemantics::QsaWithinBudget
                        | CausalAttentionSemantics::QsaIndexed
                        | CausalAttentionSemantics::QsaWithinBudgetMrope
                        | CausalAttentionSemantics::QsaIndexedMrope
                )
                || rounded_gguf
                || q8act
                || upstream)
        {
            return Err(CudaDeviceRuntimeError::contract(
                "explicit dense-F16 causal projections require their Portable standard or explicit-RoPE F16 contract"));
        }
        if (q8act || upstream)
            && (semantics != CausalAttentionSemantics::Standard
                || precision != CausalPrecision::F32Master)
        {
            return Err(CudaDeviceRuntimeError::contract(
                "Q8act attention requires its standard F32-master/F16-KV contract",
            ));
        }
        let upstream_provider_id = upstream_profile.map(|p| p.provider_id());
        let provider_id = if let Some(id) = &upstream_provider_id {
            id.as_str()
        } else if q8act {
            "provider.cuda.causal_paged_attention.f32-master.q4k-q5k-iq4xs-q8act-g32"
        } else if rounded_gguf {
            "provider.cuda.causal_paged_attention.f32-master.gguf-f16-projections"
        } else {
            precision.provider_id(semantics)
        };
        let upstream_estimator_id = upstream_profile.map(|p| p.estimator_id());
        let estimator_id = if let Some(id) = &upstream_estimator_id {
            id.as_str()
        } else if q8act {
            "resource-estimator.cuda.causal_paged_attention.f32-master.q4k-q5k-iq4xs-q8act-g32"
        } else if rounded_gguf {
            "resource-estimator.cuda.causal_paged_attention.f32-master.gguf-f16-projections"
        } else {
            precision.estimator_id(semantics)
        };
        let source = include_str!("causal_attention.rs");
        let weight_support_identity: &[u8] = match weight_support {
            ProjectionWeightSupport::DenseF16 => b"explicit-dense-f16",
            ProjectionWeightSupport::DenseBf16 => b"explicit-dense-bf16",
            ProjectionWeightSupport::LegacyFormats => b"legacy-declared-formats",
        };
        let packed_decode_prepare_gate = runtime.packed_decode_prepare_gate_enabled();
        let packed_decode_mode = [u8::from(packed_decode_prepare_gate)];
        let decode_attention_grouping = runtime.causal_decode_attention_grouping();
        let causal_decode_kv_reuse = runtime.causal_decode_kv_reuse();
        let grouping_identity = decode_attention_grouping.as_runtime_value().as_bytes();
        let execution_context_limit =
            if decode_attention_grouping == CausalDecodeAttentionGrouping::FixedExecutionCapacity {
                runtime.execution_context_limit()
            } else {
                None
            };
        if execution_context_limit == Some(0) {
            return Err(CudaDeviceRuntimeError::contract(
                "fixed execution capacity requires a positive execution context limit",
            ));
        }
        let execution_context_identity = execution_context_identity(execution_context_limit);
        let qsa_prefill = qsa_prefill::load(runtime, semantics, precision)?;
        let mut provider_sources = vec![
            source.as_bytes(),
            include_bytes!("causal_attention/indexed_qsa.rs"),
            include_bytes!("prefill_projection.rs"),
            include_bytes!("../transformer.rs"),
            weight_support_identity,
            packed_decode_mode.as_slice(),
            grouping_identity,
            causal_decode_kv_reuse.as_runtime_value().as_bytes(),
            include_bytes!("q8act_attention.rs"),
            include_bytes!("replay_encoding.rs"),
            include_bytes!("../native_blocks/q8act.rs"),
            include_bytes!("causal_attention/precision.rs"),
            include_bytes!("causal_attention/batch_decode.rs"),
            include_bytes!("causal_attention/explicit_decode.rs"),
            include_bytes!("gguf_f16_projection.rs"),
            include_bytes!("native_matrix.rs"),
            include_bytes!("causal_attention/segment_bindings.rs"),
            include_bytes!("segment_bindings.rs"),
            include_bytes!("../native_blocks.rs"),
            include_bytes!("../native_blocks/linear.rs"),
            include_bytes!("../native_blocks/weights.rs"),
            include_bytes!("../native_blocks/hadamard.rs"),
            crate::ptx::VNEXT_GGUF.as_bytes(),
            provider_id.as_bytes(),
            crate::ptx::RMS_NORM.as_bytes(),
            crate::ptx::VNEXT_CAUSAL_ATTENTION.as_bytes(),
            crate::ptx::PAGED_VARLEN_ATTENTION_VLLM.as_bytes(),
            crate::ptx::QK_NORM_ROPE.as_bytes(),
            crate::ptx::RESIDUAL_ADD.as_bytes(),
        ];
        #[cfg(feature = "vllm-marlin")]
        provider_sources.extend([
            include_str!("marlin_fp8_weights.rs").as_bytes(),
            include_str!("moe_weights.rs").as_bytes(),
            include_str!("../../vllm_marlin.rs").as_bytes(),
            MARLIN_FP8_CAPABILITY_ID.as_bytes(),
            MARLIN_FP8_WEIGHT_FORMAT_ID.as_bytes(),
            MARLIN_FP8_GROUP128_WEIGHT_FORMAT_ID.as_bytes(),
            MARLIN_FP8_QUANTIZATION_FORMAT_ID.as_bytes(),
            MARLIN_FP8_GROUP128_QUANTIZATION_FORMAT_ID.as_bytes(),
            GPTQ_MARLIN_QUANTIZATION_FORMAT_ID.as_bytes(),
            COMPRESSED_TENSORS_MARLIN_QUANTIZATION_FORMAT_ID.as_bytes(),
            COMPRESSED_TENSORS_MARLIN_SYMMETRIC_QUANTIZATION_FORMAT_ID.as_bytes(),
        ]);
        #[cfg(feature = "vllm-paged-attn-v2")]
        provider_sources.extend([
            include_str!("../../vllm_paged_attn.rs").as_bytes(),
            crate::native_ops::CUDA_NATIVE_SOURCE_BUNDLE_ID.as_bytes(),
        ]);
        provider_sources.push(attention_policy.as_runtime_value().as_bytes());
        provider_sources.push(include_bytes!("causal_attention/batch_decode/fixed.rs"));
        provider_sources.push(semantics.fingerprint_tag());
        provider_sources.push(include_bytes!("../../../program_binding_rows.rs"));
        if decode_attention_grouping == CausalDecodeAttentionGrouping::FixedExecutionCapacity {
            provider_sources.push(&execution_context_identity);
        }

        if upstream {
            provider_sources.push(
                runtime
                    .q8_projection_weight_preparation()
                    .as_runtime_value()
                    .as_bytes(),
            );
            provider_sources.extend(super::q8act_attention::upstream::fingerprint_sources());
            provider_sources.push(
                runtime
                    .q4_mmvq_weight_decode()
                    .as_runtime_value()
                    .as_bytes(),
            );

            provider_sources.push(
                runtime
                    .q5_mmvq_weight_decode()
                    .as_runtime_value()
                    .as_bytes(),
            );
        }
        if semantics.is_qsa() {
            provider_sources.extend([
                include_bytes!("mxfp8.rs").as_slice(),
                include_bytes!("mxfp8_lt.rs").as_slice(),
                include_bytes!("mxfp8_weights.rs").as_slice(),
                crate::ptx::MXFP8_ROUND.as_bytes(),
            ]);
        }
        if qsa_prefill.is_some() {
            provider_sources.extend([
                include_bytes!("causal_attention/qsa_prefill.rs").as_slice(),
                crate::ptx::QSA_PAGED_PREFILL_256.as_bytes(),
            ]);
        }
        let participant_prefill = weight_support == ProjectionWeightSupport::DenseF16
            && runtime.participant_prefill_projections();
        let ordered_rows = super::ordered_rows::OrderedRows::load(runtime, participant_prefill)?;
        let [ordered, rules, module] =
            super::ordered_rows::fingerprint_sources(ordered_rows.enabled());
        if participant_prefill {
            provider_sources.push(b"dense-f16-participant-prefill-ordered-v2");
            provider_sources.extend([ordered, rules, module]);
        }
        provider_sources.extend_from_slice(implementation_sources());
        let provider_fingerprint = implementation_fingerprint(&provider_sources);
        let mut estimator_sources: Vec<&[u8]> = vec![
            runtime
                .q8_projection_weight_preparation()
                .as_runtime_value()
                .as_bytes(),
            source.as_bytes(),
            include_bytes!("causal_attention/indexed_qsa.rs"),
            include_bytes!("../transformer.rs"),
            weight_support_identity,
            packed_decode_mode.as_slice(),
            grouping_identity,
            causal_decode_kv_reuse.as_runtime_value().as_bytes(),
            include_bytes!("q8act_attention.rs"),
            include_bytes!("../native_blocks/q8act.rs"),
            estimator_id.as_bytes(),
            include_bytes!("gguf_f16_projection.rs"),
            include_bytes!("native_matrix.rs"),
            include_bytes!("../native_blocks/weights.rs"),
            include_bytes!("../native_blocks/hadamard.rs"),
            include_bytes!("causal_attention/precision.rs"),
            include_bytes!("causal_attention/batch_decode.rs"),
            include_bytes!("causal_attention/explicit_decode.rs"),
            semantics.fingerprint_tag(),
        ];
        if decode_attention_grouping == CausalDecodeAttentionGrouping::FixedExecutionCapacity {
            estimator_sources.push(&execution_context_identity);
        }
        estimator_sources.extend([ordered, rules]);
        estimator_sources.extend_from_slice(implementation_sources());
        let estimator_fingerprint = implementation_fingerprint(&estimator_sources);
        let mut provider_capabilities = BTreeSet::from([capability]);
        let mut accepted_weight_formats =
            BTreeSet::from([
                WeightFormatId::new(DENSE_SAFETENSORS_FORMAT_ID).map_err(contract_error)?
            ]);
        let mut accepted_quantization_formats = if weight_support
            != ProjectionWeightSupport::LegacyFormats
        {
            BTreeSet::new()
        } else {
            accepted_weight_formats.insert(
                WeightFormatId::new("weight-format.gguf.native-block").map_err(contract_error)?,
            );
            super::native_linear::quantization_formats().map_err(contract_error)?
        };
        if semantics.is_qsa() && crate::mxfp8_materializer::device_supported(runtime) {
            accepted_quantization_formats.insert(
                QuantizationFormatId::new(crate::mxfp8_materializer::FORMAT)
                    .map_err(contract_error)?,
            );
        }
        #[cfg(feature = "vllm-marlin")]
        if weight_support == ProjectionWeightSupport::LegacyFormats {
            let fp8_marlin_capability =
                CapabilityId::new(MARLIN_FP8_CAPABILITY_ID).map_err(contract_error)?;
            if !runtime
                .descriptor()
                .capabilities
                .contains(&fp8_marlin_capability)
            {
                return Err(CudaDeviceRuntimeError::contract(
                    "CUDA runtime does not advertise causal-attention Marlin FP8",
                ));
            }
            provider_capabilities.insert(fp8_marlin_capability);
            let marlin_capability =
                CapabilityId::new(GPTQ_MARLIN_CAPABILITY_ID).map_err(contract_error)?;
            if !runtime
                .descriptor()
                .capabilities
                .contains(&marlin_capability)
            {
                return Err(CudaDeviceRuntimeError::contract(
                    "CUDA runtime does not advertise causal-attention GPTQ-Marlin",
                ));
            }
            provider_capabilities.insert(marlin_capability);
            let compressed_tensors_capability =
                CapabilityId::new(COMPRESSED_TENSORS_MARLIN_CAPABILITY_ID)
                    .map_err(contract_error)?;
            if !runtime
                .descriptor()
                .capabilities
                .contains(&compressed_tensors_capability)
            {
                return Err(CudaDeviceRuntimeError::contract(
                    "CUDA runtime does not advertise causal-attention compressed-tensors Marlin",
                ));
            }
            provider_capabilities.insert(compressed_tensors_capability);
            let compressed_tensors_symmetric_capability =
                CapabilityId::new(COMPRESSED_TENSORS_MARLIN_SYMMETRIC_CAPABILITY_ID)
                    .map_err(contract_error)?;
            if !runtime
                .descriptor()
                .capabilities
                .contains(&compressed_tensors_symmetric_capability)
            {
                return Err(CudaDeviceRuntimeError::contract(
                    "CUDA runtime does not advertise causal-attention symmetric compressed-tensors Marlin",
                ));
            }
            provider_capabilities.insert(compressed_tensors_symmetric_capability);
            accepted_weight_formats
                .insert(WeightFormatId::new(MARLIN_FP8_WEIGHT_FORMAT_ID).map_err(contract_error)?);
            accepted_weight_formats.insert(
                WeightFormatId::new(MARLIN_FP8_GROUP128_WEIGHT_FORMAT_ID)
                    .map_err(contract_error)?,
            );
            accepted_weight_formats
                .insert(WeightFormatId::new(GPTQ_MARLIN_WEIGHT_FORMAT_ID).map_err(contract_error)?);
            accepted_weight_formats.insert(
                WeightFormatId::new(COMPRESSED_TENSORS_MARLIN_WEIGHT_FORMAT_ID)
                    .map_err(contract_error)?,
            );
            accepted_weight_formats.insert(
                WeightFormatId::new(COMPRESSED_TENSORS_MARLIN_SYMMETRIC_WEIGHT_FORMAT_ID)
                    .map_err(contract_error)?,
            );
            accepted_quantization_formats.insert(
                QuantizationFormatId::new(MARLIN_FP8_QUANTIZATION_FORMAT_ID)
                    .map_err(contract_error)?,
            );
            accepted_quantization_formats.insert(
                QuantizationFormatId::new(MARLIN_FP8_GROUP128_QUANTIZATION_FORMAT_ID)
                    .map_err(contract_error)?,
            );
            accepted_quantization_formats.insert(
                QuantizationFormatId::new(GPTQ_MARLIN_QUANTIZATION_FORMAT_ID)
                    .map_err(contract_error)?,
            );
            accepted_quantization_formats.insert(
                QuantizationFormatId::new(COMPRESSED_TENSORS_MARLIN_QUANTIZATION_FORMAT_ID)
                    .map_err(contract_error)?,
            );
            accepted_quantization_formats.insert(
                QuantizationFormatId::new(
                    COMPRESSED_TENSORS_MARLIN_SYMMETRIC_QUANTIZATION_FORMAT_ID,
                )
                .map_err(contract_error)?,
            );
        }
        let accepted_weight_formats = super::gguf_f16_projection::provider_formats(
            &contract.descriptor().id,
            accepted_weight_formats,
        )
        .map_err(contract_error)?;
        let mut descriptor = OperationProviderDescriptor::new(
            ProviderId::new(provider_id).map_err(contract_error)?,
            contract.descriptor().id.clone(),
            contract
                .descriptor()
                .fingerprint()
                .map_err(contract_error)?,
            provider_fingerprint,
            ferrum_runtime::ProviderExecutionSemantics::bitwise_eager_and_replay(),
            contract.descriptor().version,
            runtime.descriptor().id.clone(),
            provider_capabilities,
            accepted_weight_formats,
            accepted_quantization_formats,
            storage_bindings(semantics).map_err(contract_error)?,
            estimator_id,
            ContractVersion::new(1, 0),
            estimator_fingerprint,
        )
        .map_err(contract_error)?;
        if semantics.int8_kv() {
            let storage = DynamicStorageProfile::new(
                DynamicStorageAllocator::FixedBlockArena {
                    block_bytes: VNEXT_KV_PAGE_BYTES,
                },
                DynamicStorageView::PagedRegions {
                    block_bytes: VNEXT_KV_PAGE_BYTES,
                },
            )
            .map_err(contract_error)?;
            let checkpoint = ProviderCheckpointContract::new(
                CheckpointInputDependency::ExactTokenPrefix,
                CheckpointBoundaryConstraint::any_positive(),
                CheckpointPartitionNumerics::CapturedExecutionContinuation,
            )
            .with_completed_input_capture(CheckpointCompletedInputCapture::Supported)
            .with_state_ports(
                (8..=9)
                    .map(|ordinal| {
                        ProviderCheckpointStatePort::new(
                            ResolvedValueRole::Input,
                            ordinal,
                            storage,
                            ProviderCheckpointStateLayout::TokenMajorPrefix,
                        )
                    })
                    .collect(),
            )
            .map_err(contract_error)?;
            descriptor = descriptor.with_checkpoint_capability(
                ProviderCheckpointCapability::CompletedBoundary(checkpoint),
            );
        }

        // Only the reviewed portable implementations append the active token range.
        // Quantized/upstream/Gemma variants keep their unsupported default.
        if attention_policy == AttentionExecutionPolicy::Portable
            && !q8act
            && !upstream
            && !rounded_gguf
            && matches!(
                semantics,
                CausalAttentionSemantics::Standard | CausalAttentionSemantics::ExplicitRope
            )
        {
            descriptor = descriptor.with_candidate_state_effects(
                ferrum_runtime::ProviderCandidateStateEffects::PrefixCausal {
                    ports: vec![
                        ferrum_runtime::ProviderCandidateStatePort::PrefixAppendOnly {
                            role: ResolvedValueRole::Input,
                            ordinal: 8,
                            storage_profile: DynamicStorageProfile::new(
                                DynamicStorageAllocator::FixedBlockArena {
                                    block_bytes: VNEXT_KV_PAGE_BYTES,
                                },
                                DynamicStorageView::PagedRegions {
                                    block_bytes: VNEXT_KV_PAGE_BYTES,
                                },
                            )
                            .map_err(contract_error)?,
                        },
                    ],
                },
            );
        }

        let rms_module = runtime
            .context()
            .load_module(Ptx::from_src(crate::ptx::RMS_NORM.to_owned()))
            .map_err(|error| {
                CudaDeviceRuntimeError::driver("causal attention RMSNorm module", error)
            })?;
        let attention_module = runtime
            .context()
            .load_module(Ptx::from_src(crate::ptx::VNEXT_CAUSAL_ATTENTION.to_owned()))
            .map_err(|error| CudaDeviceRuntimeError::driver("causal attention module", error))?;
        let varlen_module = runtime
            .context()
            .load_module(Ptx::from_src(
                crate::ptx::PAGED_VARLEN_ATTENTION_VLLM.to_owned(),
            ))
            .map_err(|error| {
                CudaDeviceRuntimeError::driver("causal attention varlen module", error)
            })?;
        let gate_module = runtime
            .context()
            .load_module(Ptx::from_src(crate::ptx::QK_NORM_ROPE.to_owned()))
            .map_err(|error| {
                CudaDeviceRuntimeError::driver("causal attention gate module", error)
            })?;
        let residual_module = runtime
            .context()
            .load_module(Ptx::from_src(crate::ptx::RESIDUAL_ADD.to_owned()))
            .map_err(|error| {
                CudaDeviceRuntimeError::driver("causal attention residual module", error)
            })?;
        let functions = CausalAttentionFunctions {
            participant_prefill,
            ordered_rows,
            qsa_prefill,
            mxfp8: (semantics.is_qsa())
                .then(|| super::mxfp8::RoundActivations::load(runtime))
                .transpose()?,
            weight_support,
            native: CudaNativeBlockKernels::load(runtime.context())?,

            upstream: upstream
                .then(|| {
                    super::q8act_attention::upstream::Runtime::new(
                        runtime.context(),
                        descriptor.provider_implementation_fingerprint(),
                        upstream_profile.expect("upstream selected"),
                        runtime.q4_mmvq_weight_decode(),
                        runtime.q5_mmvq_weight_decode(),
                        runtime.q4_shared_weight_decode_counter(),
                        runtime.q5_shared_weight_decode_counter(),
                        runtime.q8_projection_weight_preparation(),
                    )
                })
                .transpose()?,
            q8act: (q8act || upstream_profile.is_some_and(|p| p.hybrid()))
                .then(|| Q8ActKernels::load_attention(runtime.context()))
                .transpose()?,
            rms_norm: load_function(
                &rms_module,
                precision.rms_kernel(),
                "causal attention RMSNorm",
            )?,
            prepare: load_function(
                &attention_module,
                if semantics.int8_kv() {
                    "vnext_causal_prepare_int8_kv"
                } else if semantics.is_mrope() {
                    "vnext_causal_prepare_mrope_bf16"
                } else if precision == CausalPrecision::Bf16 {
                    "vnext_causal_prepare_bf16"
                } else {
                    PREPARE_FUNCTION
                },
                "causal attention prepare",
            )?,
            gather_decode_lengths: load_function(
                &attention_module,
                "vnext_causal_gather_decode_lengths",
                "causal attention decode length gather",
            )?,
            gather_decode_lengths_indexed: load_function(
                &attention_module,
                "vnext_causal_gather_decode_lengths_indexed",
                "causal attention indexed decode length gather",
            )?,
            #[cfg(feature = "cuda-indexed-causal-attention")]
            gather_decode_lengths_fixed_capacity: load_function(
                &attention_module,
                "vnext_causal_gather_decode_lengths_fixed_capacity",
                "causal attention fixed-capacity decode length gather",
            )?,
            #[cfg(feature = "cuda-causal-gqa2")]
            gather_decode_lengths_unified_v2: load_function(
                &attention_module,
                "vnext_causal_gather_decode_lengths_unified_v2",
                "causal attention unified V2 decode length gather",
            )?,
            attention: load_function(
                &attention_module,
                if semantics.int8_kv() {
                    "vnext_causal_attention_int8_kv"
                } else if semantics.is_indexed() {
                    "vnext_qsa_indexed_attention_bf16"
                } else if precision == CausalPrecision::Bf16 {
                    "vnext_causal_attention_bf16"
                } else {
                    ATTENTION_FUNCTION
                },
                "causal attention",
            )?,
            grouped_attention: load_function(
                &attention_module,
                if precision == CausalPrecision::Bf16 {
                    "vnext_causal_attention_grouped_bf16"
                } else {
                    GROUPED_ATTENTION_FUNCTION
                },
                "causal grouped-query attention",
            )?,
            decode_256_bf16: load_function(
                &varlen_module,
                "vnext_paged_decode_256_addressed_bf16",
                "BF16 addressed decode with 256-wide heads",
            )?,
            indexed_256_bf16: load_function(
                &varlen_module,
                "qsa_indexed_paged_256",
                "indexed paged BF16 QSA",
            )?,
            indexed_merge_256_bf16: load_function(
                &varlen_module,
                "qsa_indexed_paged_256_merge",
                "indexed QSA partition merge",
            )?,
            varlen_addressed: load_function(
                &varlen_module,
                if precision == CausalPrecision::Bf16 {
                    "vnext_paged_varlen_attn_vllm_addressed_bf16"
                } else {
                    VARLEN_ADDRESSED_FUNCTION
                },
                "causal attention addressed varlen",
            )?,
            varlen_tiled_addressed: load_function(
                &varlen_module,
                if precision == CausalPrecision::Bf16 {
                    "vnext_paged_varlen_attn_vllm_tiled_q4_addressed_bf16"
                } else {
                    VARLEN_TILED_ADDRESSED_FUNCTION
                },
                "causal attention addressed tiled varlen",
            )?,
            attention_gate: load_function(
                &gate_module,
                if precision == CausalPrecision::Bf16 {
                    "qwen35_apply_attention_gate_bf16"
                } else {
                    ATTENTION_GATE_FUNCTION
                },
                "causal attention output gate",
            )?,
            residual_add: load_function(
                &residual_module,
                precision.residual_kernel(),
                "causal attention residual",
            )?,
            residual_add_inplace: precision
                .inplace_residual_kernel()
                .map(|name| {
                    load_function(&residual_module, name, "causal attention in-place residual")
                })
                .transpose()?,
        };
        Ok(Self {
            descriptor,
            functions,
            attention_policy,
            program_binding_upload_strategy: runtime.program_binding_upload_strategy(),
            packed_decode_prepare_gate,
            decode_attention_grouping,
            causal_decode_kv_reuse,
            execution_context_limit,
            semantics,
            precision,
            q8act,
            upstream,
            #[cfg(feature = "vllm-marlin")]
            projection_runtime: if weight_support == ProjectionWeightSupport::LegacyFormats {
                Some(MarlinProjectionRuntime::query(runtime)?)
            } else {
                None
            },
        })
    }
}

fn load_function(
    module: &Arc<cudarc::driver::CudaModule>,
    name: &str,
    operation: &'static str,
) -> Result<CudaFunction, CudaDeviceRuntimeError> {
    module
        .load_function(name)
        .map_err(|error| CudaDeviceRuntimeError::driver(operation, error))
}

fn checked_i32(value: u64, context: &str) -> Result<i32, String> {
    i32::try_from(value).map_err(|_| format!("{context} exceeds i32"))
}

fn checked_i32_runtime(value: u64, context: &'static str) -> Result<i32, CudaDeviceRuntimeError> {
    i32::try_from(value)
        .map_err(|_| CudaDeviceRuntimeError::contract(format!("{context} exceeds i32")))
}

fn checked_u32_runtime(value: u64, context: &'static str) -> Result<u32, CudaDeviceRuntimeError> {
    u32::try_from(value)
        .map_err(|_| CudaDeviceRuntimeError::contract(format!("{context} exceeds u32")))
}

fn invalid_plan(reason: impl Into<String>) -> VNextError {
    VNextError::InvalidExecutionPlan {
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "causal_attention_rotary_tests.rs"]
mod rotary_tests;
