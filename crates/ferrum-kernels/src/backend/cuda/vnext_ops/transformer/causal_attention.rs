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
mod batch_decode;
mod explicit_decode;
mod indexed_qsa;
#[cfg(test)]
#[path = "causal_attention/int8_tests.rs"]
mod int8_tests;
#[cfg(test)]
#[path = "causal_attention/numerical_tests.rs"]
mod numerical_tests;
mod precision;
mod qsa_prefill;
pub(in crate::backend::cuda::vnext_ops) mod segment_bindings;
use super::native_matrix;
use super::q8act_attention::PreparedAttentionProjections;
use crate::backend::cuda::vnext_ops::native_blocks::q8act::{PackedActivation, Q8ActKernels};
use crate::backend::cuda::vnext_ops::native_blocks::{weights, CudaNativeBlockKernels};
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
use precision::CausalPrecision;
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

fn storage_bindings(
    semantics: CausalAttentionSemantics,
) -> Result<Vec<ProviderStorageBindingRequirement>, VNextError> {
    let paged = DynamicStorageRequirement::new(vec![DynamicStorageProfile::new(
        DynamicStorageAllocator::FixedBlockArena {
            block_bytes: VNEXT_KV_PAGE_BYTES,
        },
        DynamicStorageView::PagedRegions {
            block_bytes: VNEXT_KV_PAGE_BYTES,
        },
    )?])?;
    Ok((0..semantics.input_count())
        .map(|ordinal| {
            ProviderStorageBindingRequirement::new(
                ResolvedValueRole::Input,
                ordinal,
                if semantics.is_state(ordinal) {
                    paged.clone()
                } else {
                    DynamicStorageRequirement::contiguous()
                },
            )
        })
        .chain(std::iter::once(ProviderStorageBindingRequirement::new(
            ResolvedValueRole::Output,
            0,
            DynamicStorageRequirement::contiguous(),
        )))
        .collect())
}

impl OperationResourceEstimator for CudaCausalPagedAttentionProvider {
    fn descriptor(&self) -> &OperationProviderDescriptor {
        &self.descriptor
    }

    fn estimate_resources(
        &self,
        request: OperationResourceEstimateRequest<'_>,
    ) -> Result<OperationResourceEstimate, VNextError> {
        ensure_estimator_request(
            &self.descriptor,
            &request,
            self.descriptor.operation_id().as_str(),
        )?;
        let shape = CausalAttentionShape::from_attributes_for_execution(
            request.attributes(),
            self.semantics,
            self.decode_attention_grouping,
            self.execution_context_limit,
            self.functions.qsa_prefill.is_some(),
        )
        .map_err(invalid_plan)?;
        let q8act = self
            .q8act
            .then(|| {
                PreparedAttentionProjections::prepare(
                    Q8ActAttentionProfile::Causal,
                    request.values(),
                )
            })
            .transpose()
            .map_err(invalid_plan)?;

        let q8act = if let Some(runtime) = &self.functions.upstream {
            Some(
                PreparedAttentionProjections::prepare_upstream(
                    Q8ActAttentionProfile::Causal,
                    request.values(),
                    runtime.clone(),
                )
                .map_err(invalid_plan)?,
            )
        } else {
            q8act
        };
        let pack_per_token = q8act
            .as_ref()
            .map_or(0, PreparedAttentionProjections::bytes_per_token);
        let pack_slop = q8act
            .as_ref()
            .map_or(0, PreparedAttentionProjections::alignment_slop);
        let projection = CausalProjection::for_operation(
            request.values(),
            self.semantics.projection_ports(),
            self.functions.weight_support,
            shape.qsa && shape.mxfp8,
            #[cfg(feature = "vllm-marlin")]
            self.projection_runtime,
        )
        .map_err(invalid_plan)?;
        let (mx_fixed, mx_per_row) = projection.mxfp8_scratch().map_err(invalid_plan)?;
        let indexed_bytes = indexed_qsa::scratch_bytes(shape).map_err(invalid_plan)?;
        // The invocation formula rounds the total up to SCRATCH_ALIGNMENT,
        // so adding a whole aligned tile also covers padding before it.
        let tile_reservation = shape.tile_bytes(self.functions.ordered_rows.tiled(8));
        let scratch = ProviderWorkspaceRequirement::from_formula(
            ProviderWorkspaceSizeFormula::affine(
                projection
                    .workspace_reservation_bytes()
                    .and_then(|bytes| {
                        bytes
                            .checked_add(pack_slop)
                            .and_then(|v| v.checked_add(mx_fixed))
                            .and_then(|v| v.checked_add(indexed_bytes))
                            .and_then(|v| v.checked_add(tile_reservation))
                            .and_then(|bytes| {
                                bytes.checked_add(
                                    q8act
                                        .as_ref()
                                        .map_or(0, PreparedAttentionProjections::fixed_bytes),
                                )
                            })
                            .ok_or_else(|| "causal pack scratch alignment overflows".into())
                    })
                    .map_err(invalid_plan)?,
                shape
                    .attention_policy_scratch_bytes(self.attention_policy)
                    .map_err(invalid_plan)?,
                shape
                    .scratch_bytes_per_token()
                    .and_then(|bytes| {
                        bytes
                            .checked_add(projection.transform_bytes_per_token())
                            .and_then(|v| v.checked_add(mx_per_row))
                            .and_then(|bytes| bytes.checked_add(pack_per_token))
                            .ok_or_else(|| "causal Hadamard scratch size overflows".to_owned())
                    })
                    .map_err(invalid_plan)?,
            )?,
            SCRATCH_ALIGNMENT,
            ProviderWorkspaceScope::Invocation,
            ProviderWorkspaceReusePolicy::OverwriteBeforeRead,
            DynamicStorageRequirement::contiguous(),
        )?;
        let binding = ProviderWorkspaceRequirement::from_formula(
            ProviderWorkspaceSizeFormula::actual_sequences(
                shape.binding_slot_bytes().map_err(invalid_plan)?,
            )?,
            SCRATCH_ALIGNMENT,
            ProviderWorkspaceScope::Invocation,
            ProviderWorkspaceReusePolicy::OverwriteBeforeRead,
            DynamicStorageRequirement::contiguous(),
        )?;
        let persistent = q8act
            .as_ref()
            .map(PreparedAttentionProjections::persistent_requirement)
            .transpose()
            .map_err(invalid_plan)?
            .flatten();
        let estimate = OperationResourceEstimate::new(
            self.descriptor.resource_estimator_id(),
            self.descriptor.resource_estimator_version(),
            self.descriptor
                .resource_estimator_implementation_fingerprint(),
            request.input_fingerprint(),
            VALUE_ALIGNMENT_BYTES,
            Some(scratch),
            persistent,
        )
        .with_binding(binding);
        Ok(match q8act {
            Some(plan) => estimate.with_projection_numerics(plan.into_numerics()),
            None => estimate,
        })
    }
}

impl OperationProvider<CudaDeviceRuntime> for CudaCausalPagedAttentionProvider {
    fn reusable_binding_resources(&self) -> ferrum_runtime::ReusableBindingResources {
        if self.upstream {
            ferrum_runtime::ReusableBindingResources::All
        } else {
            ferrum_runtime::ReusableBindingResources::RequestStateAndBinding
        }
    }

    fn reusable_execution_topology(
        &self,
        request: ReusableExecutionTopologyRequest<'_>,
    ) -> Result<ReusableExecutionTopology, VNextError> {
        if self.semantics == CausalAttentionSemantics::ExplicitRope {
            if !explicit_decode::can_capture(
                self.precision,
                self.attention_policy,
                request.work_shape().participant_token_ranges(),
                |role, port| request.binding_uses_packed_batch_coordinates(role, port),
            )? {
                return Ok(ReusableExecutionTopology::EagerBoundary);
            }
        } else if self.semantics.uses_sequence_local_attention()
            && self.semantics != CausalAttentionSemantics::QsaWithinBudgetMrope
        {
            return Ok(ReusableExecutionTopology::EagerBoundary);
        }
        let mut values = (0..self.semantics.input_count())
            .filter(|ordinal| !self.semantics.is_state(*ordinal))
            .map(|ordinal| {
                ReusableExecutionValueAddress::captured(ResolvedValueRole::Input, ordinal)
            })
            .collect::<Vec<_>>();
        values.extend([
            ReusableExecutionValueAddress::program_binding(
                ResolvedValueRole::Input,
                self.semantics.kv_port(),
            ),
            ReusableExecutionValueAddress::captured(ResolvedValueRole::Output, 0),
        ]);
        if self.semantics.int8_kv() {
            values.push(ReusableExecutionValueAddress::program_binding(
                ResolvedValueRole::Input,
                9,
            ));
        }
        let mut workspaces = vec![
            ReusableExecutionWorkspaceAddress::Scratch,
            ReusableExecutionWorkspaceAddress::Binding,
        ];
        if self.upstream {
            workspaces.push(ReusableExecutionWorkspaceAddress::Persistent);
        }
        if request
            .reusable_address_scope(&values, &workspaces)?
            .is_none()
        {
            return Ok(ReusableExecutionTopology::EagerBoundary);
        }
        reusable_attention_topology(
            &request,
            self.attention_policy,
            self.semantics,
            self.decode_attention_grouping,
            self.execution_context_limit,
            self.functions.qsa_prefill.is_some(),
        )
        .map_err(invalid_plan)
    }

    fn encode_selected(
        &self,
        invocation: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<EncodedDeviceOperation<CudaDeviceCommand>, OperationFailure> {
        let identity = invocation.participants()[0].identity().clone();
        encode_attention(
            &self.functions,
            self.descriptor.provider_implementation_fingerprint(),
            self.attention_policy,
            self.program_binding_upload_strategy,
            self.packed_decode_prepare_gate,
            self.decode_attention_grouping,
            self.causal_decode_kv_reuse,
            self.execution_context_limit,
            self.semantics,
            self.precision,
            self.descriptor.operation_id().as_str(),
            #[cfg(feature = "vllm-marlin")]
            self.projection_runtime,
            invocation,
            EncodingTarget::Full,
            None,
        )
        .and_then(Encoding::full)
        .map_err(|message| {
            OperationFailure::new(
                identity,
                ProfilePhase::Forward,
                "cuda.causal_paged_attention.encode",
                message.chars().take(2048).collect::<String>(),
                false,
            )
            .expect("core-issued CUDA causal attention identity must be valid")
        })
    }

    fn encode_selected_with_segment_declaration(
        &self,
        invocation: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<
        (
            EncodedDeviceOperation<CudaDeviceCommand>,
            Option<ferrum_runtime::SegmentBindingDeclaration>,
        ),
        OperationFailure,
    > {
        let mut declaration = None;
        let identity = invocation.participants()[0].identity().clone();
        encode_attention(
            &self.functions,
            self.descriptor.provider_implementation_fingerprint(),
            self.attention_policy,
            self.program_binding_upload_strategy,
            self.packed_decode_prepare_gate,
            self.decode_attention_grouping,
            self.causal_decode_kv_reuse,
            self.execution_context_limit,
            self.semantics,
            self.precision,
            self.descriptor.operation_id().as_str(),
            #[cfg(feature = "vllm-marlin")]
            self.projection_runtime,
            invocation,
            EncodingTarget::Full,
            Some(&mut declaration),
        )
        .and_then(|encoded| encoded.full().map(|operation| (operation, declaration)))
        .map_err(|message| {
            OperationFailure::new(
                identity,
                ProfilePhase::Forward,
                "cuda.causal_paged_attention.encode",
                message.chars().take(2048).collect::<String>(),
                false,
            )
            .expect("core-issued CUDA causal attention identity must be valid")
        })
    }

    fn encode_reusable_execution_bindings(
        &self,
        invocation: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<EncodedReusableExecutionBindings<CudaDeviceCommand>, OperationFailure> {
        let identity = invocation.participants()[0].identity().clone();
        for participant in invocation.participants() {
            let validate = || {
                let group32 =
                    self.semantics.is_qsa() && super::mxfp8::requested(participant.attributes())?;
                CausalProjection::for_operation(
                    participant.bindings(),
                    self.semantics.projection_ports(),
                    self.functions.weight_support,
                    group32,
                    #[cfg(feature = "vllm-marlin")]
                    self.projection_runtime,
                )
            };
            validate().map_err(|message| {
                provider_failure(
                    identity.clone(),
                    "cuda.causal_paged_attention.projection_abi",
                    message,
                )
            })?;
        }
        let small_hybrid = self
            .functions
            .upstream
            .as_ref()
            .map(|r| r.g32_binding_only(&invocation))
            .transpose()
            .map_err(|message| {
                provider_failure(
                    identity.clone(),
                    "cuda.causal_paged_attention.hybrid_bindings",
                    message,
                )
            })?
            .unwrap_or(false);
        if self.upstream && !small_hybrid {
            if invocation.program_binding().is_none() {
                // Preserve dynamic-binding placement without a compiled slot.
                return self
                    .encode_selected(invocation)
                    .map(EncodedReusableExecutionBindings::from_operation);
            }
            return encode_attention(
                &self.functions,
                self.descriptor.provider_implementation_fingerprint(),
                self.attention_policy,
                self.program_binding_upload_strategy,
                self.packed_decode_prepare_gate,
                self.decode_attention_grouping,
                self.causal_decode_kv_reuse,
                self.execution_context_limit,
                self.semantics,
                self.precision,
                self.descriptor.operation_id().as_str(),
                #[cfg(feature = "vllm-marlin")]
                self.projection_runtime,
                invocation,
                EncodingTarget::BindingsOnly,
                None,
            )
            .and_then(Encoding::bindings)
            .map_err(|message| {
                provider_failure(
                    identity,
                    "cuda.causal_attention.upstream_reusable_bindings",
                    message,
                )
            });
        }
        encode_reusable_attention_bindings(
            invocation,
            self.semantics,
            self.precision,
            self.decode_attention_grouping,
            self.execution_context_limit,
            self.functions.qsa_prefill.is_some(),
            self.program_binding_upload_strategy,
            self.descriptor.operation_id().as_str(),
        )
        .map_err(|message| {
            OperationFailure::new(
                identity,
                ProfilePhase::Forward,
                "cuda.causal_paged_attention.encode_reusable_bindings",
                message.chars().take(2048).collect::<String>(),
                false,
            )
            .expect("core-issued CUDA causal attention identity must be valid")
        })
    }
}

/// Each U32 word selects 32 completed compression groups for one query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct QsaGroupMask {
    group_size: i32,
    words: i32,
}

impl QsaGroupMask {
    fn from_attributes(attributes: &BTreeMap<AttributeId, SemanticValue>) -> Result<Self, String> {
        let ratio = unsigned_attribute(attributes, "indexer_compress_ratio")?;
        let words = unsigned_attribute(attributes, "indexer_mask_words")?;
        let context = unsigned_attribute(attributes, "maximum_context_tokens")?;
        let budget = unsigned_attribute(attributes, "indexer_budget")?;
        if ratio == 0
            || budget < ratio
            || budget % ratio != 0
            || words != context.div_ceil(ratio).div_ceil(32)
        {
            return Err("QSA mask geometry differs from its context and group budget".into());
        }
        Ok(Self {
            group_size: checked_i32(ratio, "QSA group size")?,
            words: checked_i32(words, "QSA mask row words")?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct CausalAttentionShape {
    qsa: bool,
    qsa_prefill: bool,
    group_mask: Option<QsaGroupMask>,
    mxfp8: bool,
    int8_kv: bool,
    hidden_size: u64,
    query_heads: u64,
    key_value_heads: u64,
    head_dim: u64,
    query_features: u64,
    query_projection_features: u64,
    kv_features: u64,
    rope_dim: u64,
    rope_frequency_denominator: u64,
    rope_pair_offset: u64,
    maximum_context_tokens: u64,
    epsilon: f32,
    rope_theta: f32,
    attention_scale: f32,
    sliding_window_tokens: u64,
    rope_interleaved: bool,
    output_gate: bool,
    value_rms_norm: bool,
    attention_k_eq_v: bool,
    post_attention_norm: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CausalKvLayout {
    TokenMajorPages,
    VllmBlocks16 {
        combined_block_bytes: u64,
        blocks_per_page: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CausalAttentionKernelPath {
    TokenMajorFallback,
    VllmAddressedFallback,
    QsaDecode256,
    QsaIndexedSplit256,
    QsaIndexedPrefill256,
    QsaPrefill256,
    VllmAddressedVarlen,
    VllmAddressedVarlenTiled,
    VllmAddressedDecodeV1,
    VllmAddressedDecodeV2,
}

impl CausalAttentionKernelPath {
    fn select(
        attention_policy: AttentionExecutionPolicy,
        shape: CausalAttentionShape,
        active_tokens: u64,
        sequence_tokens: u64,
    ) -> Result<Self, String> {
        if shape.int8_kv && attention_policy != AttentionExecutionPolicy::Portable {
            return Err("INT8 causal attention requires resolved portable execution".to_owned());
        }
        if matches!(shape.kv_layout()?, CausalKvLayout::TokenMajorPages) {
            return Ok(Self::TokenMajorFallback);
        }
        if shape.group_mask.is_some() {
            return Ok(indexed_qsa::select(shape, active_tokens, sequence_tokens));
        }
        if attention_policy == AttentionExecutionPolicy::Portable
            && shape.qsa
            && shape.head_dim == 256
            && shape.sliding_window_tokens == 0
            && active_tokens == 1
            && sequence_tokens <= QSA_DECODE_256_MAX_TOKENS
        {
            return Ok(Self::QsaDecode256);
        }
        if active_tokens == 1 && shape.tiled_vllm_supported()? {
            return match attention_policy {
                AttentionExecutionPolicy::Portable => Ok(Self::VllmAddressedFallback),
                AttentionExecutionPolicy::NativeAdaptive => {
                    #[cfg(feature = "vllm-paged-attn-v2")]
                    {
                        Ok(
                            match VnextAddressedPagedAttentionKernel::for_sequence_length(
                                sequence_tokens,
                            ) {
                                VnextAddressedPagedAttentionKernel::V1 => {
                                    Self::VllmAddressedDecodeV1
                                }
                                VnextAddressedPagedAttentionKernel::V2 => {
                                    Self::VllmAddressedDecodeV2
                                }
                            },
                        )
                    }
                    #[cfg(not(feature = "vllm-paged-attn-v2"))]
                    {
                        Err(
                            "native-adaptive causal attention requires the compiled vLLM paged-attention provider"
                                .to_owned(),
                        )
                    }
                }
                AttentionExecutionPolicy::Auto => {
                    Err("causal attention received an unresolved auto policy".to_owned())
                }
            };
        }
        // The addressed varlen kernels currently support arbitrary scale but
        // only head dimensions through 256 and full-prefix attention. Gemma 4
        // local layers and 512-wide full layers therefore stay on the generic
        // addressed fallback; this also keeps them away from the vLLM decode
        // kernels whose scale and head-size ABI are fixed.
        if !shape.addressed_varlen_supported() {
            return Ok(Self::VllmAddressedFallback);
        }
        if shape.qsa_prefill
            && shape.head_dim == 256
            && active_tokens >= 8
            && sequence_tokens >= if active_tokens >= 16 { 64 } else { 256 }
        {
            return Ok(Self::QsaPrefill256);
        }
        let score_bytes = sequence_tokens
            .checked_mul(std::mem::size_of::<f32>() as u64)
            .ok_or_else(|| "causal attention varlen score bytes overflow".to_owned())?;
        if active_tokens >= VARLEN_TILED_QUERY_TOKENS
            && score_bytes
                .checked_mul(VARLEN_TILED_QUERY_TOKENS)
                .is_some_and(|bytes| bytes <= VARLEN_DYNAMIC_SHARED_BUDGET_BYTES)
        {
            Ok(Self::VllmAddressedVarlenTiled)
        } else if score_bytes <= VARLEN_DYNAMIC_SHARED_BUDGET_BYTES {
            Ok(Self::VllmAddressedVarlen)
        } else {
            Ok(Self::VllmAddressedFallback)
        }
    }

    fn operation(self) -> &'static str {
        match self {
            Self::TokenMajorFallback => COMPUTE_TOKEN_MAJOR_OPERATION,
            Self::VllmAddressedFallback => COMPUTE_VLLM_FALLBACK_OPERATION,
            Self::QsaIndexedSplit256 => "vnext.qsa.indexed_decode_256",
            Self::QsaIndexedPrefill256 => "vnext.qsa.indexed_prefill_256",
            Self::QsaDecode256 => "vnext.qsa.decode_256_addressed",
            Self::QsaPrefill256 => "vnext.qsa.prefill_256_addressed",
            Self::VllmAddressedVarlen => COMPUTE_VLLM_VARLEN_OPERATION,
            Self::VllmAddressedVarlenTiled => COMPUTE_VLLM_VARLEN_TILED_OPERATION,
            Self::VllmAddressedDecodeV1 => COMPUTE_VLLM_DECODE_V1_OPERATION,
            Self::VllmAddressedDecodeV2 => COMPUTE_VLLM_DECODE_V2_OPERATION,
        }
    }

    fn native_kernel_id(self) -> &'static str {
        match self {
            Self::TokenMajorFallback => "ferrum.vnext_causal_attention.token_major",
            Self::VllmAddressedFallback => "ferrum.vnext_causal_attention.vllm_addressed",
            Self::QsaIndexedSplit256 => "ferrum.qsa.indexed_split_256.bf16",
            Self::QsaIndexedPrefill256 => "ferrum.qsa.indexed_prefill_256.bf16",
            Self::QsaDecode256 => "ferrum.paged_decode_256_addressed.bf16",
            Self::QsaPrefill256 => "ferrum.paged_prefill_256_addressed.bf16",
            Self::VllmAddressedVarlen => "ferrum.paged_varlen_attention.vllm_addressed",
            Self::VllmAddressedVarlenTiled => "ferrum.paged_varlen_attention.vllm_q4_addressed",
            Self::VllmAddressedDecodeV1 => "vllm.paged_attention_v1.addressed",
            Self::VllmAddressedDecodeV2 => "vllm.paged_attention_v2.addressed",
        }
    }

    fn replay_id(self) -> u64 {
        match self {
            Self::TokenMajorFallback => 0,
            Self::VllmAddressedFallback => 1,
            Self::QsaDecode256 => 6,
            Self::QsaIndexedSplit256 => 8,
            Self::QsaIndexedPrefill256 => 9,
            Self::QsaPrefill256 => 7,
            Self::VllmAddressedVarlen => 2,
            Self::VllmAddressedVarlenTiled => 3,
            Self::VllmAddressedDecodeV1 => 4,
            Self::VllmAddressedDecodeV2 => 5,
        }
    }

    fn attention_dispatch_count(self) -> u64 {
        match self {
            Self::QsaIndexedSplit256 | Self::VllmAddressedDecodeV2 => 2,
            _ => 1,
        }
    }

    fn uses_vllm_layout(self) -> bool {
        !matches!(self, Self::TokenMajorFallback)
    }

    fn supports_packed_portable(self) -> bool {
        self.is_fallback() || self == Self::QsaDecode256
    }

    fn is_fallback(self) -> bool {
        matches!(self, Self::TokenMajorFallback | Self::VllmAddressedFallback)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CausalAttentionReplayEnvelope {
    sequence_capacity_tokens: u64,
    table_capacity_entries: i32,
}

impl CausalAttentionReplayEnvelope {
    fn new(
        shape: CausalAttentionShape,
        path: CausalAttentionKernelPath,
        sequence_tokens: u64,
    ) -> Result<Self, String> {
        let sequence_capacity_tokens = match path {
            CausalAttentionKernelPath::QsaIndexedSplit256 => sequence_tokens
                .next_multiple_of(indexed_qsa::PARTITION)
                .min(shape.maximum_context_tokens),
            CausalAttentionKernelPath::VllmAddressedDecodeV1 => {
                VLLM_PARTITION_TOKENS.min(shape.maximum_context_tokens)
            }
            CausalAttentionKernelPath::VllmAddressedDecodeV2 => sequence_tokens
                .div_ceil(VLLM_PARTITION_TOKENS)
                .checked_mul(VLLM_PARTITION_TOKENS)
                .map(|capacity| capacity.min(shape.maximum_context_tokens))
                .ok_or_else(|| "causal attention replay sequence capacity overflows".to_owned())?,
            CausalAttentionKernelPath::TokenMajorFallback
            | CausalAttentionKernelPath::VllmAddressedFallback => shape.maximum_context_tokens,
            CausalAttentionKernelPath::QsaDecode256 => shape.qsa_decode_capacity(),
            CausalAttentionKernelPath::QsaIndexedPrefill256
            | CausalAttentionKernelPath::QsaPrefill256
            | CausalAttentionKernelPath::VllmAddressedVarlen
            | CausalAttentionKernelPath::VllmAddressedVarlenTiled => sequence_tokens,
        };
        if sequence_tokens == 0
            || sequence_tokens > sequence_capacity_tokens
            || sequence_capacity_tokens > shape.maximum_context_tokens
        {
            return Err("causal attention replay sequence capacity is invalid".to_owned());
        }
        Ok(Self {
            sequence_capacity_tokens,
            table_capacity_entries: checked_i32(
                shape.table_entries(sequence_capacity_tokens)?,
                "causal attention replay table capacity",
            )?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CausalAttentionReplayTopology {
    PartitionStable(CausalAttentionReplayEnvelope),
    ExactShapeEager(CausalAttentionReplayEnvelope),
}

impl CausalAttentionReplayTopology {
    fn new(
        shape: CausalAttentionShape,
        path: CausalAttentionKernelPath,
        sequence_tokens: u64,
    ) -> Result<Self, String> {
        let envelope = CausalAttentionReplayEnvelope::new(shape, path, sequence_tokens)?;
        Ok(match path {
            CausalAttentionKernelPath::TokenMajorFallback
            | CausalAttentionKernelPath::VllmAddressedFallback
            | CausalAttentionKernelPath::VllmAddressedDecodeV1
            | CausalAttentionKernelPath::QsaIndexedSplit256
            | CausalAttentionKernelPath::VllmAddressedDecodeV2
            | CausalAttentionKernelPath::QsaDecode256 => Self::PartitionStable(envelope),
            CausalAttentionKernelPath::QsaIndexedPrefill256
            | CausalAttentionKernelPath::QsaPrefill256
            | CausalAttentionKernelPath::VllmAddressedVarlen
            | CausalAttentionKernelPath::VllmAddressedVarlenTiled => {
                Self::ExactShapeEager(envelope)
            }
        })
    }

    const fn envelope(self) -> CausalAttentionReplayEnvelope {
        match self {
            Self::PartitionStable(envelope) | Self::ExactShapeEager(envelope) => envelope,
        }
    }

    const fn is_partition_stable(self) -> bool {
        matches!(self, Self::PartitionStable(_))
    }
}

/// The native launch geometry captured by the ordinary encoder. A fixed
/// packed launch already contains both native paths at full capacity;
/// ordinary per-row launches retain their selected path and partition count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResidentCausalReplayTopology {
    FixedCapacity,
    CapturedRow {
        path: CausalAttentionKernelPath,
        topology: CausalAttentionReplayTopology,
    },
}

impl ResidentCausalReplayTopology {
    fn accepts(
        self,
        policy: AttentionExecutionPolicy,
        shape: CausalAttentionShape,
        active_tokens: u64,
        sequence_tokens: u64,
    ) -> Result<bool, String> {
        if active_tokens != 1 {
            return Ok(false);
        }
        let path =
            CausalAttentionKernelPath::select(policy, shape, active_tokens, sequence_tokens)?;
        let topology = CausalAttentionReplayTopology::new(shape, path, sequence_tokens)?;
        Ok(match self {
            Self::FixedCapacity => matches!(
                path,
                CausalAttentionKernelPath::VllmAddressedDecodeV1
                    | CausalAttentionKernelPath::VllmAddressedDecodeV2
            ),
            Self::CapturedRow {
                path: captured_path,
                topology: captured_topology,
            } => path == captured_path && topology == captured_topology,
        })
    }
}

fn execution_context_identity(limit: Option<usize>) -> [u8; 9] {
    let mut identity = [0_u8; 9];
    if let Some(limit) = limit {
        identity[0] = 1;
        identity[1..].copy_from_slice(&(limit as u64).to_le_bytes());
    }
    identity
}

// A single row extending its existing prefix uses the fixed-capacity, unmasked
// QSA kernel. Its logical sequence length and page table are read from the
// refreshed device binding, while the three-axis offsets live in packed row 0.
fn single_mrope_decode(
    path: CausalAttentionKernelPath,
    source: std::ops::Range<u64>,
    full_input: u64,
) -> bool {
    path == CausalAttentionKernelPath::QsaDecode256
        && source.start > 0
        && source.end == full_input
        && source.end.checked_sub(source.start) == Some(1)
}

fn reusable_attention_topology(
    request: &ReusableExecutionTopologyRequest<'_>,
    attention_policy: AttentionExecutionPolicy,
    semantics: CausalAttentionSemantics,
    grouping: CausalDecodeAttentionGrouping,
    execution_context_limit: Option<usize>,
    qsa_prefill: bool,
) -> Result<ReusableExecutionTopology, String> {
    let shape = CausalAttentionShape::from_attributes_for_execution(
        request.attributes(),
        semantics,
        grouping,
        execution_context_limit,
        qsa_prefill,
    )?;
    let ranges = request.work_shape().participant_token_ranges();
    if ranges.is_empty() {
        return Err("CUDA causal topology has no participant token ranges".to_owned());
    }

    // Every row has one token. Only the portable fallback uses a fixed
    // launch shape with the current frontier supplied entirely by the slot.
    if semantics == CausalAttentionSemantics::ExplicitRope {
        for range in ranges {
            if !CausalAttentionKernelPath::select(
                attention_policy,
                shape,
                range.immediate_tokens(),
                range.source_token_range().end,
            )?
            .is_fallback()
            {
                return Ok(ReusableExecutionTopology::EagerBoundary);
            }
        }
    }

    if semantics == CausalAttentionSemantics::QsaWithinBudgetMrope {
        // Reuse only the stable, shared offsets owner. Local slices move with
        // the request's source position and must be rebound on each step.
        let shared = |role, port| {
            request
                .binding_uses_packed_batch_coordinates(role, port)
                .map_err(|e| e.to_string())
        };
        if !shared(ResolvedValueRole::Input, 0)?
            || !shared(ResolvedValueRole::Output, 0)?
            || !shared(ResolvedValueRole::Input, semantics.input_count() - 1)?
        {
            return Ok(ReusableExecutionTopology::EagerBoundary);
        }
        for range in ranges {
            let path = CausalAttentionKernelPath::select(
                attention_policy,
                shape,
                range.immediate_tokens(),
                range.source_token_range().end,
            )?;
            if !path.supports_packed_portable()
                || (ranges.len() == 1
                    && !single_mrope_decode(
                        path,
                        range.source_token_range(),
                        range.full_input_tokens(),
                    ))
            {
                return Ok(ReusableExecutionTopology::EagerBoundary);
            }
        }
    }

    if matches!(
        grouping,
        CausalDecodeAttentionGrouping::FixedCapacity
            | CausalDecodeAttentionGrouping::FixedExecutionCapacity
    ) && !semantics.uses_sequence_local_attention()
        && cfg!(feature = "cuda-indexed-causal-attention")
        && !shape.int8_kv
        && request
            .binding_uses_packed_batch_coordinates(ResolvedValueRole::Input, 0)
            .map_err(|error| error.to_string())?
        && request
            .binding_uses_packed_batch_coordinates(ResolvedValueRole::Output, 0)
            .map_err(|error| error.to_string())?
    {
        let rows = ranges
            .iter()
            .map(|range| {
                let source = range.source_token_range();
                if source.end > range.full_input_tokens()
                    || range.full_input_tokens() > shape.maximum_context_tokens
                {
                    return Err(
                        "causal topology token range exceeds its admitted context".to_owned()
                    );
                }
                Ok(CausalAttentionTopologyRow {
                    active_tokens: range.immediate_tokens(),
                    sequence_tokens: source.end,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        if let Some(topology) =
            reusable_fixed_attention_topology_from_rows(attention_policy, shape, &rows)?
        {
            return Ok(topology);
        }
    }
    reusable_attention_topology_from_rows(
        attention_policy,
        shape,
        ranges.len(),
        ranges.iter().map(|range| {
            let source = range.source_token_range();
            if source.end > range.full_input_tokens()
                || range.full_input_tokens() > shape.maximum_context_tokens
            {
                return Err("causal topology token range exceeds its admitted context".to_owned());
            }
            Ok(CausalAttentionTopologyRow {
                active_tokens: range.immediate_tokens(),
                sequence_tokens: source.end,
            })
        }),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CausalAttentionTopologyRow {
    active_tokens: u64,
    sequence_tokens: u64,
}

fn reusable_fixed_attention_topology_from_rows(
    attention_policy: AttentionExecutionPolicy,
    shape: CausalAttentionShape,
    rows: &[CausalAttentionTopologyRow],
) -> Result<Option<ReusableExecutionTopology>, String> {
    if rows.is_empty() || shape.int8_kv {
        return Ok(None);
    }
    for row in rows {
        if row.active_tokens != 1 {
            return Ok(None);
        }
        let path = CausalAttentionKernelPath::select(
            attention_policy,
            shape,
            row.active_tokens,
            row.sequence_tokens,
        )?;
        if !matches!(
            path,
            CausalAttentionKernelPath::VllmAddressedDecodeV1
                | CausalAttentionKernelPath::VllmAddressedDecodeV2
        ) {
            return Ok(None);
        }
        CausalAttentionReplayTopology::new(shape, path, row.sequence_tokens)?;
    }
    let binding = BindingLayout::new(shape, rows.len())?;
    let v1_capacity = VLLM_PARTITION_TOKENS.min(shape.maximum_context_tokens);
    batch_decode::BatchDecode::dimensions(
        rows.len(),
        binding,
        v1_capacity,
        shape.query_heads,
        shape.head_dim,
    )?;
    if shape.maximum_context_tokens > VLLM_PARTITION_TOKENS {
        batch_decode::BatchDecode::dimensions(
            rows.len(),
            binding,
            shape.maximum_context_tokens,
            shape.query_heads,
            shape.head_dim,
        )?;
    }
    let mut digest = Sha256::new();
    digest.update(b"ferrum.cuda.causal-attention.fixed-capacity-topology.v1\0");
    digest.update((rows.len() as u64).to_le_bytes());
    digest.update(v1_capacity.to_le_bytes());
    digest.update(shape.maximum_context_tokens.to_le_bytes());
    digest.update(binding.slot_bytes.to_le_bytes());
    Ok(Some(ReusableExecutionTopology::Dynamic(
        DeviceReusableExecutionTopologyFingerprint::from_sha256(digest.finalize().into()),
    )))
}

fn reusable_attention_topology_from_rows<I>(
    attention_policy: AttentionExecutionPolicy,
    shape: CausalAttentionShape,
    row_count: usize,
    rows: I,
) -> Result<ReusableExecutionTopology, String>
where
    I: IntoIterator<Item = Result<CausalAttentionTopologyRow, String>>,
{
    if row_count == 0 {
        return Err("CUDA causal topology has no participants".to_owned());
    }

    const DOMAIN: &[u8] = b"ferrum.cuda.causal-attention.reusable-topology.v1\0";
    let mut digest = Sha256::new();
    digest.update(DOMAIN);
    digest.update([u8::from(shape.int8_kv)]);
    digest.update((row_count as u64).to_le_bytes());
    let mut observed_rows = 0_usize;
    let mut total_tokens = 0_u64;
    let mut partition_stable = true;
    for row in rows {
        let row = row?;
        observed_rows = observed_rows
            .checked_add(1)
            .ok_or_else(|| "CUDA causal topology participant count overflows".to_owned())?;
        total_tokens = total_tokens
            .checked_add(row.active_tokens)
            .ok_or_else(|| "CUDA causal topology token count overflows".to_owned())?;
        let path = CausalAttentionKernelPath::select(
            attention_policy,
            shape,
            row.active_tokens,
            row.sequence_tokens,
        )?;
        let topology = CausalAttentionReplayTopology::new(shape, path, row.sequence_tokens)?;
        partition_stable &= topology.is_partition_stable();
        let envelope = topology.envelope();
        digest.update(row.active_tokens.to_le_bytes());
        digest.update(path.replay_id().to_le_bytes());
        digest.update(envelope.sequence_capacity_tokens.to_le_bytes());
        digest.update(envelope.table_capacity_entries.to_le_bytes());
        digest.update([u8::from(topology.is_partition_stable())]);
    }
    if observed_rows != row_count {
        return Err("CUDA causal topology participant count changed while hashing".to_owned());
    }
    if !partition_stable {
        return Ok(ReusableExecutionTopology::EagerBoundary);
    }
    digest.update(total_tokens.to_le_bytes());
    Ok(ReusableExecutionTopology::Dynamic(
        DeviceReusableExecutionTopologyFingerprint::from_sha256(digest.finalize().into()),
    ))
}

impl CausalAttentionShape {
    fn tile_bytes(&self, enabled: bool) -> u64 {
        super::ordered_rows::tile_bytes(
            enabled,
            &[
                (self.query_projection_features, self.hidden_size),
                (self.kv_features, self.hidden_size),
                (self.hidden_size, self.query_features),
            ],
        )
    }

    fn qsa_decode_capacity(self) -> u64 {
        self.maximum_context_tokens.min(QSA_DECODE_256_MAX_TOKENS)
    }

    fn from_attributes_for_execution(
        attributes: &BTreeMap<AttributeId, SemanticValue>,
        semantics: CausalAttentionSemantics,
        grouping: CausalDecodeAttentionGrouping,
        execution_context_limit: Option<usize>,
        qsa_prefill: bool,
    ) -> Result<Self, String> {
        // Validate model semantics first: a sliding window may exceed the
        // configured execution ceiling without changing attention semantics.
        let mut shape = Self::from_attributes_for(attributes, semantics)?
            .with_execution_context_limit(grouping, execution_context_limit)?;
        shape.qsa_prefill = shape.qsa && qsa_prefill;
        Ok(shape)
    }

    fn with_execution_context_limit(
        mut self,
        grouping: CausalDecodeAttentionGrouping,
        execution_context_limit: Option<usize>,
    ) -> Result<Self, String> {
        if grouping == CausalDecodeAttentionGrouping::FixedExecutionCapacity {
            if let Some(limit) = execution_context_limit {
                if limit == 0 {
                    return Err("execution context limit must be positive".to_owned());
                }
                let limit = u64::try_from(limit)
                    .map_err(|_| "execution context limit exceeds u64".to_owned())?;
                self.maximum_context_tokens = self.maximum_context_tokens.min(limit);
            }
        }
        Ok(self)
    }

    fn from_attributes(attributes: &BTreeMap<AttributeId, SemanticValue>) -> Result<Self, String> {
        Self::from_attributes_for(attributes, CausalAttentionSemantics::Standard)
    }

    fn from_attributes_for(
        attributes: &BTreeMap<AttributeId, SemanticValue>,
        semantics: CausalAttentionSemantics,
    ) -> Result<Self, String> {
        let head_dim = unsigned_attribute(attributes, "head_dim")?;
        let rope_dim = unsigned_attribute(attributes, "rope_dim")?;
        let (
            rope_frequency_denominator,
            attention_scale,
            sliding_window_tokens,
            output_gate,
            value_rms_norm,
            attention_k_eq_v,
            post_attention_norm,
        ) = match semantics {
            CausalAttentionSemantics::Standard
            | CausalAttentionSemantics::QsaWithinBudget
            | CausalAttentionSemantics::QsaIndexed
            | CausalAttentionSemantics::QsaWithinBudgetMrope
            | CausalAttentionSemantics::QsaIndexedMrope
            | CausalAttentionSemantics::StandardInt8
            | CausalAttentionSemantics::ExplicitRope => (
                rope_dim,
                1.0_f32 / (head_dim as f32).sqrt(),
                0,
                bool_attribute(attributes, "output_gate")?,
                false,
                false,
                false,
            ),
            CausalAttentionSemantics::Gemma4 => (
                unsigned_attribute(attributes, "rope_frequency_denominator")?,
                rational_attribute(attributes, "attention_scale")?,
                unsigned_attribute(attributes, "sliding_window_tokens")?,
                false,
                bool_attribute(attributes, "value_rms_norm")?,
                bool_attribute(attributes, "attention_k_eq_v")?,
                true,
            ),
        };
        let mxfp8 = semantics.is_qsa() && super::mxfp8::requested(attributes)?;
        let shape = Self {
            qsa: semantics.is_qsa(),
            qsa_prefill: false,
            group_mask: (semantics.is_indexed())
                .then(|| QsaGroupMask::from_attributes(attributes))
                .transpose()?,
            mxfp8,
            int8_kv: semantics.int8_kv(),
            hidden_size: unsigned_attribute(attributes, "hidden_size")?,
            query_heads: unsigned_attribute(attributes, "query_heads")?,
            key_value_heads: unsigned_attribute(attributes, "key_value_heads")?,
            head_dim,
            query_features: unsigned_attribute(attributes, "query_features")?,
            query_projection_features: unsigned_attribute(attributes, "query_projection_features")?,
            kv_features: unsigned_attribute(attributes, "kv_features")?,
            rope_dim,
            rope_frequency_denominator,
            // The standard contract rotates a prefix; proportional Gemma
            // semantics pad frequencies before rotating the complete head.
            rope_pair_offset: match semantics {
                CausalAttentionSemantics::Standard
                | CausalAttentionSemantics::QsaWithinBudget
                | CausalAttentionSemantics::QsaIndexed
                | CausalAttentionSemantics::QsaWithinBudgetMrope
                | CausalAttentionSemantics::QsaIndexedMrope
                | CausalAttentionSemantics::StandardInt8
                | CausalAttentionSemantics::ExplicitRope => rope_dim / 2,
                CausalAttentionSemantics::Gemma4 => head_dim / 2,
            },
            maximum_context_tokens: unsigned_attribute(attributes, "maximum_context_tokens")?,
            epsilon: rational_attribute(attributes, "epsilon")?,
            rope_theta: rational_attribute(attributes, "rope_theta")?,
            attention_scale,
            sliding_window_tokens,
            rope_interleaved: bool_attribute(attributes, "rope_interleaved")?,
            output_gate,
            value_rms_norm,
            attention_k_eq_v,
            post_attention_norm,
        };
        if shape.mxfp8 && (shape.hidden_size % 32 != 0 || shape.query_features % 32 != 0) {
            return Err("MXFP8 projection inputs must have widths divisible by 32".into());
        }
        if shape.qsa
            && ((shape.group_mask.is_none()
                && shape.maximum_context_tokens
                    > unsigned_attribute(attributes, "indexer_budget")?)
                || !shape.output_gate
                || shape.rope_interleaved)
        {
            return Err("QSA requires half-split RoPE, query gates and a group mask for contexts above the indexer budget".into());
        }
        if !bool_attribute(attributes, "causal")? {
            return Err("causal attention requires causal=true".to_owned());
        }
        let query_features = shape
            .query_heads
            .checked_mul(shape.head_dim)
            .ok_or_else(|| "causal attention query width overflows".to_owned())?;
        let kv_features = shape
            .key_value_heads
            .checked_mul(shape.head_dim)
            .ok_or_else(|| "causal attention KV width overflows".to_owned())?;
        let projection_multiplier = if shape.output_gate { 2 } else { 1 };
        let query_projection_features = query_features
            .checked_mul(projection_multiplier)
            .ok_or_else(|| "causal attention query projection width overflows".to_owned())?;
        if shape.hidden_size == 0
            || shape.query_heads == 0
            || shape.key_value_heads == 0
            || shape.head_dim == 0
            || shape.rope_dim == 0
            || shape.rope_frequency_denominator == 0
            || shape.maximum_context_tokens == 0
            || !shape.attention_scale.is_finite()
            || shape.attention_scale <= 0.0
        {
            return Err("causal attention dimensions and context must be non-zero".to_owned());
        }
        checked_i32(
            shape.maximum_context_tokens,
            "causal attention maximum context",
        )?;
        let maximum_head_dim = match semantics {
            CausalAttentionSemantics::Standard
            | CausalAttentionSemantics::QsaWithinBudget
            | CausalAttentionSemantics::QsaIndexed
            | CausalAttentionSemantics::QsaWithinBudgetMrope
            | CausalAttentionSemantics::QsaIndexedMrope
            | CausalAttentionSemantics::StandardInt8
            | CausalAttentionSemantics::ExplicitRope => MAXIMUM_STANDARD_HEAD_DIM,
            CausalAttentionSemantics::Gemma4 => MAXIMUM_HEAD_DIM,
        };
        if shape.query_heads % shape.key_value_heads != 0
            || shape.head_dim > maximum_head_dim
            || shape.rope_dim > shape.head_dim
            || shape.rope_dim % 2 != 0
            || shape.rope_frequency_denominator < shape.rope_dim
            || shape.rope_frequency_denominator > shape.head_dim
            || shape.rope_frequency_denominator % 2 != 0
            || shape.sliding_window_tokens > shape.maximum_context_tokens
            || shape.query_features != query_features
            || shape.kv_features != kv_features
            || shape.query_projection_features != query_projection_features
        {
            return Err("causal attention attributes are inconsistent".to_owned());
        }
        shape.cuda_shape()?;
        shape.maximum_pages()?;
        Ok(shape)
    }

    fn state_bytes_per_token(self) -> Result<u64, String> {
        self.kv_features
            .checked_mul(2)
            .and_then(|elements| elements.checked_mul(self.kv_element_type().size_bytes()))
            .ok_or_else(|| "causal attention KV bytes per token overflow".to_owned())
    }

    fn kv_layout(self) -> Result<CausalKvLayout, String> {
        if self.int8_kv {
            return Ok(CausalKvLayout::TokenMajorPages);
        }
        let combined_block_bytes = self
            .state_bytes_per_token()?
            .checked_mul(VLLM_BLOCK_TOKENS)
            .ok_or_else(|| "causal attention vLLM block size overflows".to_owned())?;
        if self.head_dim % 8 != 0
            || combined_block_bytes > VNEXT_KV_PAGE_BYTES
            || VNEXT_KV_PAGE_BYTES % combined_block_bytes != 0
        {
            return Ok(CausalKvLayout::TokenMajorPages);
        }
        Ok(CausalKvLayout::VllmBlocks16 {
            combined_block_bytes,
            blocks_per_page: VNEXT_KV_PAGE_BYTES / combined_block_bytes,
        })
    }

    fn table_entries(self, tokens: u64) -> Result<u64, String> {
        if tokens == 0 {
            return Err("causal attention table cannot describe zero tokens".to_owned());
        }
        match self.kv_layout()? {
            CausalKvLayout::TokenMajorPages => {
                Ok(self.physical_state_bytes(tokens)? / VNEXT_KV_PAGE_BYTES)
            }
            CausalKvLayout::VllmBlocks16 { .. } => Ok(tokens.div_ceil(VLLM_BLOCK_TOKENS)),
        }
    }

    fn physical_state_bytes(self, tokens: u64) -> Result<u64, String> {
        if tokens == 0 {
            return Err("causal attention state cannot describe zero tokens".to_owned());
        }
        match self.kv_layout()? {
            CausalKvLayout::TokenMajorPages => {
                let logical = self
                    .state_bytes_per_token()?
                    .checked_mul(tokens)
                    .ok_or_else(|| "causal attention KV state size overflows".to_owned())?;
                align_up(logical, VNEXT_KV_PAGE_BYTES)
            }
            CausalKvLayout::VllmBlocks16 {
                blocks_per_page, ..
            } => tokens
                .div_ceil(VLLM_BLOCK_TOKENS)
                .div_ceil(blocks_per_page)
                .checked_mul(VNEXT_KV_PAGE_BYTES)
                .ok_or_else(|| "causal attention vLLM-layout state size overflows".to_owned()),
        }
    }

    fn physical_state_bytes_for_source_frontier(
        self,
        source_end_tokens: u64,
        full_input_tokens: u64,
    ) -> Result<u64, String> {
        if source_end_tokens == 0 || source_end_tokens > full_input_tokens {
            return Err("causal attention source frontier exceeds its full input".to_owned());
        }
        self.physical_state_bytes(source_end_tokens)
    }

    fn maximum_pages(self) -> Result<u64, String> {
        Ok(self.physical_state_bytes(self.maximum_context_tokens)? / VNEXT_KV_PAGE_BYTES)
    }

    const fn kv_element_type(self) -> ElementType {
        if self.int8_kv {
            ElementType::I8
        } else {
            ElementType::F16
        }
    }

    fn kv_element_type_for(self, precision: CausalPrecision) -> ElementType {
        if self.int8_kv {
            ElementType::I8
        } else {
            precision.storage()
        }
    }

    fn scale_state_bytes(self, tokens: u64) -> Result<u64, String> {
        if !self.int8_kv {
            return Ok(0);
        }
        if tokens == 0 || tokens > self.maximum_context_tokens {
            return Err("INT8 KV scale token frontier is outside the admitted context".to_owned());
        }
        let bytes = self
            .key_value_heads
            .checked_mul(2)
            .and_then(|values| values.checked_mul(ElementType::F32.size_bytes()))
            .and_then(|bytes| bytes.checked_mul(tokens))
            .ok_or_else(|| "INT8 KV scale state size overflows".to_owned())?;
        align_up(bytes, VNEXT_KV_PAGE_BYTES)
    }

    fn binding_slot_bytes(self) -> Result<u64, String> {
        BINDING_CONTROL_BYTES
            .checked_add(aligned_bytes(
                self.table_entries(self.maximum_context_tokens)?
                    .checked_add(
                        self.scale_state_bytes(self.maximum_context_tokens)? / VNEXT_KV_PAGE_BYTES,
                    )
                    .ok_or_else(|| "INT8 KV address table size overflows".to_owned())?,
                POINTER_BYTES,
            )?)
            .ok_or_else(|| "causal attention binding slot size overflows".to_owned())
    }

    fn scratch_bytes_per_token(self) -> Result<u64, String> {
        [
            self.hidden_size,
            self.query_projection_features,
            self.kv_features,
            self.kv_features,
            self.query_features,
            self.query_features,
            self.hidden_size,
        ]
        .into_iter()
        .try_fold(0_u64, |total, elements| {
            total
                .checked_add(aligned_bytes(elements, ElementType::F16.size_bytes())?)
                .ok_or_else(|| "causal attention token scratch size overflows".to_owned())
        })
    }

    fn vllm_scratch_bytes(self) -> Result<u64, String> {
        if !self.tiled_vllm_supported()? {
            return Ok(0);
        }
        let partitions = self.maximum_context_tokens.div_ceil(VLLM_PARTITION_TOKENS);
        let rows = self
            .query_heads
            .checked_mul(partitions)
            .ok_or_else(|| "causal attention vLLM partition rows overflow".to_owned())?;
        let statistics = aligned_bytes(rows, std::mem::size_of::<f32>() as u64)?;
        let temporary = aligned_bytes(
            rows.checked_mul(self.head_dim)
                .ok_or_else(|| "causal attention vLLM temporary rows overflow".to_owned())?,
            ElementType::F16.size_bytes(),
        )?;
        statistics
            .checked_mul(2)
            .and_then(|bytes| bytes.checked_add(temporary))
            .and_then(|bytes| bytes.checked_add(SCRATCH_ALIGNMENT))
            .ok_or_else(|| "causal attention vLLM scratch size overflows".to_owned())
    }

    fn attention_policy_scratch_bytes(
        self,
        attention_policy: AttentionExecutionPolicy,
    ) -> Result<u64, String> {
        match attention_policy {
            AttentionExecutionPolicy::Portable => Ok(0),
            AttentionExecutionPolicy::NativeAdaptive => self.vllm_scratch_bytes(),
            AttentionExecutionPolicy::Auto => {
                Err("causal attention scratch received an unresolved auto policy".to_owned())
            }
        }
    }

    fn tiled_vllm_supported(self) -> Result<bool, String> {
        Ok(cfg!(feature = "vllm-paged-attn-v2")
            && matches!(self.kv_layout()?, CausalKvLayout::VllmBlocks16 { .. })
            && matches!(self.head_dim, 128 | 256)
            && self.sliding_window_tokens == 0
            && self.attention_scale.to_bits()
                == (1.0_f32 / (self.head_dim as f32).sqrt()).to_bits())
    }

    fn addressed_varlen_supported(self) -> bool {
        self.head_dim <= MAXIMUM_VARLEN_HEAD_DIM && self.sliding_window_tokens == 0
    }

    fn cuda_shape(self) -> Result<CudaCausalAttentionShape, String> {
        Ok(CudaCausalAttentionShape {
            qsa: i32::from(self.qsa),
            int8_kv: self.int8_kv,
            hidden_size: checked_i32(self.hidden_size, "causal attention hidden size")?,
            query_heads: checked_i32(self.query_heads, "causal attention query heads")?,
            key_value_heads: checked_i32(self.key_value_heads, "causal attention key/value heads")?,
            head_dim: checked_i32(self.head_dim, "causal attention head dimension")?,
            query_features: checked_i32(self.query_features, "causal attention query width")?,
            query_projection_features: checked_i32(
                self.query_projection_features,
                "causal attention query projection width",
            )?,
            kv_features: checked_i32(self.kv_features, "causal attention KV width")?,
            rope_dim: checked_i32(self.rope_dim, "causal attention RoPE width")?,
            rope_frequency_denominator: checked_i32(
                self.rope_frequency_denominator,
                "causal attention RoPE frequency denominator",
            )?,
            rope_pair_offset: checked_i32(
                self.rope_pair_offset,
                "causal attention RoPE pair offset",
            )?,
            epsilon: self.epsilon,
            rope_theta: self.rope_theta,
            attention_scale: self.attention_scale,
            sliding_window_tokens: checked_i32(
                self.sliding_window_tokens,
                "causal attention sliding window",
            )?,
            rope_interleaved: i32::from(self.rope_interleaved),
            output_gate: i32::from(self.output_gate),
            value_rms_norm: i32::from(self.value_rms_norm),
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct CudaCausalAttentionShape {
    qsa: i32,
    int8_kv: bool,
    hidden_size: i32,
    query_heads: i32,
    key_value_heads: i32,
    head_dim: i32,
    query_features: i32,
    query_projection_features: i32,
    kv_features: i32,
    rope_dim: i32,
    rope_frequency_denominator: i32,
    rope_pair_offset: i32,
    epsilon: f32,
    rope_theta: f32,
    attention_scale: f32,
    sliding_window_tokens: i32,
    rope_interleaved: i32,
    output_gate: i32,
    value_rms_norm: i32,
}

#[cfg(feature = "vllm-marlin")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CausalProjectionWeightAbi {
    F16,
    MarlinFp8,
    GptqMarlinInt4,
    CompressedTensorsMarlinInt4,
    CompressedTensorsMarlinSymmetricInt4,
}

#[cfg(feature = "vllm-marlin")]
fn causal_projection_weight_abi(
    quantization_formats: &BTreeSet<QuantizationFormatId>,
) -> Result<CausalProjectionWeightAbi, String> {
    let mut formats = quantization_formats.iter();
    let Some(format) = formats.next() else {
        return Ok(CausalProjectionWeightAbi::F16);
    };
    if formats.next().is_some() {
        return Err("causal attention projection has more than one quantization format".to_owned());
    }
    match format.as_str() {
        MARLIN_FP8_QUANTIZATION_FORMAT_ID | MARLIN_FP8_GROUP128_QUANTIZATION_FORMAT_ID => {
            Ok(CausalProjectionWeightAbi::MarlinFp8)
        }
        GPTQ_MARLIN_QUANTIZATION_FORMAT_ID => Ok(CausalProjectionWeightAbi::GptqMarlinInt4),
        COMPRESSED_TENSORS_MARLIN_QUANTIZATION_FORMAT_ID => {
            Ok(CausalProjectionWeightAbi::CompressedTensorsMarlinInt4)
        }
        COMPRESSED_TENSORS_MARLIN_SYMMETRIC_QUANTIZATION_FORMAT_ID => {
            Ok(CausalProjectionWeightAbi::CompressedTensorsMarlinSymmetricInt4)
        }
        unknown => Err(format!(
            "causal attention projection quantization format `{unknown}` is not admitted"
        )),
    }
}

#[cfg(feature = "vllm-marlin")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CausalProjectionAbi {
    F16,
    MarlinFp8,
    MarlinInt4,
}

#[cfg(feature = "vllm-marlin")]
fn causal_projection_abi(
    weights: impl IntoIterator<Item = CausalProjectionWeightAbi>,
) -> Result<CausalProjectionAbi, String> {
    let mut uses_fp8 = false;
    let mut uses_int4 = false;
    for weight in weights {
        match weight {
            CausalProjectionWeightAbi::F16 => {}
            CausalProjectionWeightAbi::MarlinFp8 => uses_fp8 = true,
            CausalProjectionWeightAbi::GptqMarlinInt4
            | CausalProjectionWeightAbi::CompressedTensorsMarlinInt4
            | CausalProjectionWeightAbi::CompressedTensorsMarlinSymmetricInt4 => uses_int4 = true,
        }
    }
    if uses_fp8 && uses_int4 {
        return Err(
            "causal attention cannot mix FP8 and INT4 projection ABIs in one operation".to_owned(),
        );
    }
    Ok(if uses_fp8 {
        CausalProjectionAbi::MarlinFp8
    } else if uses_int4 {
        CausalProjectionAbi::MarlinInt4
    } else {
        CausalProjectionAbi::F16
    })
}

#[derive(Debug, Clone, Copy)]
enum CausalProjection {
    Mxfp8 {
        compact: [bool; 4],
        max_width: u64,
    },
    F16,
    Bf16,
    Native {
        transform_bytes_per_token: u64,
    },
    #[cfg(feature = "vllm-marlin")]
    MarlinFp8 {
        runtime: MarlinProjectionRuntime,
    },
    #[cfg(feature = "vllm-marlin")]
    MarlinInt4 {
        runtime: MarlinProjectionRuntime,
    },
}

impl CausalProjection {
    fn for_operation(
        values: &[ResolvedValueBinding],
        ports: [u32; 4],
        support: ProjectionWeightSupport,
        allow_mxfp8: bool,
        #[cfg(feature = "vllm-marlin")] runtime: Option<MarlinProjectionRuntime>,
    ) -> Result<Self, String> {
        if allow_mxfp8 && support == ProjectionWeightSupport::DenseBf16 {
            let mut compact = [false; 4];
            let mut max_width = 0;
            for (slot, port) in ports.into_iter().enumerate() {
                let value = binding(values, ResolvedValueRole::Input, port)?;
                if super::mxfp8_weights::components(value)?.is_some() {
                    compact[slot] = true;
                    max_width = max_width.max(value.tensor().dimensions()[1]);
                } else {
                    support.validate_values(values, &[port])?;
                }
            }
            return Ok(if max_width > 0 {
                Self::Mxfp8 { compact, max_width }
            } else {
                Self::Bf16
            });
        }
        Self::from_values(
            values,
            ports,
            support,
            #[cfg(feature = "vllm-marlin")]
            runtime,
        )
    }

    fn compact(self) -> [bool; 4] {
        match self {
            Self::Mxfp8 { compact, .. } => compact,
            _ => [false; 4],
        }
    }

    // The value matrix has exactly M rows. UE8M0 scales use blocks of 128 rows.
    // Round the per-row reservation to match the arena's 16-byte alignment.
    fn mxfp8_scratch(self) -> Result<(u64, u64), String> {
        let Self::Mxfp8 { max_width, .. } = self else {
            return Ok((0, 0));
        };
        let fixed = (max_width / 32)
            .checked_mul(128)
            .ok_or("MXFP8 scale padding overflows")?;
        let per_row = aligned_bytes(
            max_width
                .checked_add(max_width / 32)
                .ok_or("MXFP8 row size overflows")?,
            1,
        )?;
        Ok((fixed, per_row))
    }

    fn from_values(
        values: &[ResolvedValueBinding],
        ports: [u32; 4],
        support: ProjectionWeightSupport,
        #[cfg(feature = "vllm-marlin")] runtime: Option<MarlinProjectionRuntime>,
    ) -> Result<Self, String> {
        if support != ProjectionWeightSupport::LegacyFormats {
            support.validate_values(values, &ports)?;
            return Ok(if support == ProjectionWeightSupport::DenseBf16 {
                Self::Bf16
            } else {
                Self::F16
            });
        }
        if native_matrix::uses_native(values, &ports)? {
            return Ok(Self::Native {
                transform_bytes_per_token:
                    super::super::native_blocks::hadamard::workspace_bytes_per_token(values)?,
            });
        }
        #[cfg(not(feature = "vllm-marlin"))]
        {
            Ok(Self::F16)
        }
        #[cfg(feature = "vllm-marlin")]
        {
            let mut weights = Vec::with_capacity(4);
            for ordinal in ports {
                let value = binding(values, ResolvedValueRole::Input, ordinal)?;
                let weight = value.weight().ok_or_else(|| {
                    format!(
                    "causal attention projection input {ordinal} lacks its physical weight layout"
                )
                })?;
                weights.push(causal_projection_weight_abi(
                    &weight.quantization_formats(),
                )?);
            }
            Ok(match causal_projection_abi(weights)? {
                CausalProjectionAbi::F16 => Self::F16,
                CausalProjectionAbi::MarlinFp8 => Self::MarlinFp8 {
                    runtime: runtime
                        .ok_or("causal FP8 projection lacks its admitted Marlin runtime")?,
                },
                CausalProjectionAbi::MarlinInt4 => Self::MarlinInt4 {
                    runtime: runtime
                        .ok_or("causal INT4 projection lacks its admitted Marlin runtime")?,
                },
            })
        }
    }

    fn workspace_bytes(self) -> Result<u64, String> {
        match self {
            Self::F16 | Self::Bf16 | Self::Mxfp8 { .. } | Self::Native { .. } => Ok(0),
            #[cfg(feature = "vllm-marlin")]
            Self::MarlinFp8 { runtime } | Self::MarlinInt4 { runtime } => runtime.workspace_bytes(),
        }
    }

    fn transform_bytes_per_token(self) -> u64 {
        match self {
            Self::Native {
                transform_bytes_per_token,
            } => transform_bytes_per_token,
            _ => 0,
        }
    }

    fn workspace_reservation_bytes(self) -> Result<u64, String> {
        super::aligned_projection_workspace_bytes(
            self.workspace_bytes()?,
            SCRATCH_ALIGNMENT,
            "causal attention projection workspace",
        )
    }

    fn replay_tag(self) -> &'static str {
        match self {
            Self::F16 => "f16-cublas",
            Self::Bf16 => "bf16-cublas",
            Self::Mxfp8 { .. } => "mxfp8-group32",
            Self::Native { .. } => "native-compressed",
            #[cfg(feature = "vllm-marlin")]
            Self::MarlinFp8 { .. } => "mixed-fp8-marlin-f16-reduce",
            #[cfg(feature = "vllm-marlin")]
            Self::MarlinInt4 { .. } => "mixed-int4-marlin-f16-reduce",
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ScratchLayout {
    required_bytes: u64,
    mxfp8_workspace: Option<u64>,
    transform_workspace: Option<u64>,
    projection_workspace: Option<u64>,
    normalized: u64,
    query_raw: u64,
    key_raw: u64,
    value_raw: u64,
    query: u64,
    context: u64,
    projected: u64,
    vllm: Option<VllmScratchLayout>,
    indexed_partials: Option<u64>,
}

#[derive(Debug, Clone, Copy)]
struct VllmScratchLayout {
    exp_sums: u64,
    max_logits: u64,
    temporary_output: u64,
    sequence_lengths: u64,
    row_indices: u64,
    participants: u64,
}

impl ScratchLayout {
    #[cfg(test)]
    fn new(
        shape: CausalAttentionShape,
        total_tokens: u64,
        projection: CausalProjection,
        attention_policy: AttentionExecutionPolicy,
    ) -> Result<Self, String> {
        Self::for_participants(shape, total_tokens, 1, projection, attention_policy)
    }

    fn for_participants(
        shape: CausalAttentionShape,
        total_tokens: u64,
        participant_count: usize,
        projection: CausalProjection,
        attention_policy: AttentionExecutionPolicy,
    ) -> Result<Self, String> {
        if total_tokens == 0 {
            return Err("causal attention scratch cannot be sized for empty work".to_owned());
        }
        if participant_count == 0 || participant_count as u64 > total_tokens {
            return Err("causal attention scratch has an invalid participant count".into());
        }
        let participants = u64::try_from(participant_count)
            .map_err(|_| "causal attention scratch participant count exceeds u64")?;
        let mut offset = 0;
        let projection_workspace_bytes = projection.workspace_bytes()?;
        let projection_workspace_reservation_bytes = projection.workspace_reservation_bytes()?;
        let projection_workspace = (projection_workspace_bytes > 0)
            .then(|| reserve_elements(&mut offset, projection_workspace_bytes, 1))
            .transpose()?;
        let transform_bytes = projection
            .transform_bytes_per_token()
            .checked_mul(total_tokens)
            .ok_or("causal Hadamard scratch size overflows")?;
        let transform_workspace = (transform_bytes > 0)
            .then(|| reserve_elements(&mut offset, transform_bytes, 1))
            .transpose()?;
        let (mx_fixed, mx_per_row) = projection.mxfp8_scratch()?;
        let mx_bytes = mx_per_row
            .checked_mul(total_tokens)
            .and_then(|v| v.checked_add(mx_fixed))
            .ok_or("MXFP8 scratch size overflows")?;
        let mxfp8_workspace = (mx_bytes > 0)
            .then(|| reserve_elements(&mut offset, mx_bytes, 1))
            .transpose()?;
        let normalized = reserve_tokens(&mut offset, shape.hidden_size, total_tokens)?;
        let query_raw = reserve_tokens(&mut offset, shape.query_projection_features, total_tokens)?;
        let key_raw = reserve_tokens(&mut offset, shape.kv_features, total_tokens)?;
        let value_raw = reserve_tokens(&mut offset, shape.kv_features, total_tokens)?;
        let query = reserve_tokens(&mut offset, shape.query_features, total_tokens)?;
        let context = reserve_tokens(&mut offset, shape.query_features, total_tokens)?;
        let projected = reserve_tokens(&mut offset, shape.hidden_size, total_tokens)?;
        let attention_policy_scratch_bytes = shape
            .attention_policy_scratch_bytes(attention_policy)?
            .checked_mul(participants)
            .ok_or("causal attention batch scratch size overflows")?;
        let vllm = if attention_policy_scratch_bytes == 0 {
            None
        } else {
            let partitions = shape.maximum_context_tokens.div_ceil(VLLM_PARTITION_TOKENS);
            let rows = shape
                .query_heads
                .checked_mul(partitions)
                .ok_or_else(|| "causal attention vLLM partition rows overflow".to_owned())?;
            // Reserve per-owner aligned capacities; the native batched ABI
            // writes dense arrays using the selected common partition count.
            let statistics = aligned_bytes(rows, 4)?
                .checked_mul(participants)
                .ok_or("causal attention batch statistics overflow")?;
            let temporary = aligned_bytes(
                rows.checked_mul(shape.head_dim)
                    .ok_or("causal attention vLLM temporary rows overflow")?,
                2,
            )?
            .checked_mul(participants)
            .ok_or("causal attention batch temporary overflow")?;
            let exp_sums = reserve_elements(&mut offset, statistics, 1)?;
            let max_logits = reserve_elements(&mut offset, statistics, 1)?;
            let temporary_output = reserve_elements(&mut offset, temporary, 1)?;
            let sequence_lengths = reserve_elements(
                &mut offset,
                participants
                    .checked_mul(SCRATCH_ALIGNMENT)
                    .ok_or("causal attention batch lengths overflow")?,
                1,
            )?;
            // The admitted length reservation contains 16 bytes per owner.
            // Two disjoint dense i32 arrays use eight: current lengths, then
            // the stable original-row permutation regenerated each submission.
            let row_indices = sequence_lengths
                .checked_add(
                    participants
                        .checked_mul(4)
                        .ok_or("row-map size overflows")?,
                )
                .ok_or("row-map offset overflows")?;
            if row_indices
                .checked_add(
                    participants
                        .checked_mul(4)
                        .ok_or("row-map size overflows")?,
                )
                .is_none_or(|end| end > offset)
            {
                return Err("causal row map escapes admitted length reservation".into());
            }
            Some(VllmScratchLayout {
                exp_sums,
                max_logits,
                temporary_output,
                sequence_lengths,
                row_indices,
                participants,
            })
        };
        let indexed_bytes = indexed_qsa::scratch_bytes(shape)?;
        // Participant-local attention launches share the same CUDA stream. Each
        // merge consumes this single reservation before the next owner writes it.
        let indexed_partials = (indexed_bytes > 0)
            .then(|| reserve_elements(&mut offset, indexed_bytes, 1))
            .transpose()?;
        let token_bytes = shape
            .scratch_bytes_per_token()?
            .checked_mul(total_tokens)
            .ok_or_else(|| "causal attention scratch size overflows".to_owned())?;
        let expected = token_bytes
            .checked_add(attention_policy_scratch_bytes)
            .and_then(|bytes| bytes.checked_add(projection_workspace_reservation_bytes))
            .and_then(|bytes| bytes.checked_add(transform_bytes))
            .and_then(|bytes| bytes.checked_add(mx_bytes))
            .and_then(|bytes| bytes.checked_add(indexed_bytes))
            .ok_or_else(|| "causal attention scratch size overflows".to_owned())?;
        if offset != expected {
            return Err("causal attention scratch layout differs from its estimate".to_owned());
        }
        Ok(Self {
            required_bytes: offset,
            mxfp8_workspace,
            transform_workspace,
            projection_workspace,
            normalized,
            query_raw,
            key_raw,
            value_raw,
            query,
            context,
            projected,
            vllm,
            indexed_partials,
        })
    }

    fn mxfp8_pointers(
        self,
        base: u64,
        rows: i32,
        width: i32,
    ) -> Result<[u64; 2], CudaDeviceRuntimeError> {
        let offset = self
            .mxfp8_workspace
            .ok_or_else(|| CudaDeviceRuntimeError::contract("missing QSA MXFP8 workspace"))?;
        let data = scratch_pointer(base, offset)?;
        if rows <= 0 || width <= 0 {
            return Err(CudaDeviceRuntimeError::contract(
                "invalid MXFP8 activation dimensions",
            ));
        }
        let bytes = rows as u64 * width as u64;
        Ok([data, scratch_pointer(data, bytes)?])
    }

    fn token_offset(self, base: u64, token_start: u64, width: u64) -> Result<u64, String> {
        base.checked_add(
            width
                .checked_mul(ElementType::F16.size_bytes())
                .ok_or_else(|| "causal attention token scratch stride overflows".to_owned())?
                .checked_mul(token_start)
                .ok_or_else(|| "causal attention token scratch offset overflows".to_owned())?,
        )
        .filter(|offset| *offset < self.required_bytes)
        .ok_or_else(|| "causal attention token scratch range is invalid".to_owned())
    }
}

#[derive(Debug, Clone, Copy)]
struct BindingLayout {
    required_bytes: u64,
    slot_bytes: u64,
}

impl BindingLayout {
    fn new(shape: CausalAttentionShape, participant_count: usize) -> Result<Self, String> {
        if participant_count == 0 {
            return Err("causal attention binding cannot be sized for empty work".to_owned());
        }
        let participant_count = u64::try_from(participant_count)
            .map_err(|_| "causal attention participant count exceeds u64".to_owned())?;
        let slot_bytes = shape.binding_slot_bytes()?;
        let required_bytes = slot_bytes
            .checked_mul(participant_count)
            .ok_or_else(|| "causal attention binding workspace size overflows".to_owned())?;
        Ok(Self {
            required_bytes,
            slot_bytes,
        })
    }

    fn binding_offset(self, participant: usize) -> Result<u64, String> {
        self.slot_bytes
            .checked_mul(
                u64::try_from(participant)
                    .map_err(|_| "causal attention participant index exceeds u64".to_owned())?,
            )
            .filter(|offset| *offset < self.required_bytes)
            .ok_or_else(|| "causal attention binding offset exceeds its workspace".to_owned())
    }
}

#[derive(Debug, Clone)]
struct SharedRegions {
    input_norm: Option<usize>,
    query_weight: SharedProjectionWeight,
    key_weight: SharedProjectionWeight,
    value_weight: SharedProjectionWeight,
    output_weight: SharedProjectionWeight,
    query_norm: usize,
    key_norm: usize,
    post_attention_norm: Option<usize>,
    scratch: usize,
    binding: usize,
}

#[derive(Debug, Clone)]
enum SharedProjectionWeight {
    Mxfp8 {
        values: usize,
        scales: usize,
    },
    Native(native_matrix::SharedNativeMatrix),
    F16 {
        region: usize,
    },
    Bf16 {
        region: usize,
    },
    #[cfg(feature = "vllm-marlin")]
    Marlin {
        packed_region: usize,
        scales_region: usize,
        zero_points_region: Option<usize>,
        group_size: i32,
        weight_type: MarlinF16WeightType,
    },
}

impl SharedProjectionWeight {
    fn replay_tag(&self) -> &'static str {
        match *self {
            Self::F16 { .. } => "f16",
            Self::Bf16 { .. } => "bf16",
            Self::Mxfp8 { .. } => "mxfp8-group32",
            Self::Native(_) => "native-compressed",
            #[cfg(feature = "vllm-marlin")]
            Self::Marlin { weight_type, .. } => marlin_projection_replay_tag(weight_type),
        }
    }

    fn bind_replay_abi(
        &self,
        replay_key: CudaCommandReplayKeyBuilder,
    ) -> CudaCommandReplayKeyBuilder {
        let replay_key = replay_key.bytes(self.replay_tag().as_bytes());
        match *self {
            Self::F16 { .. } | Self::Bf16 { .. } => replay_key.i32(0),
            Self::Mxfp8 { values, scales } => replay_key.u64(values as u64).u64(scales as u64),
            Self::Native(ref matrix) => {
                weights::key(replay_key.u64(matrix.first_region as u64), &matrix.parts)
            }
            #[cfg(feature = "vllm-marlin")]
            Self::Marlin { group_size, .. } => replay_key.i32(group_size),
        }
    }
}

#[cfg(feature = "vllm-marlin")]
const fn marlin_projection_replay_tag(weight_type: MarlinF16WeightType) -> &'static str {
    match weight_type {
        MarlinF16WeightType::E4M3Fn => "marlin-fp8-e4m3fn",
        MarlinF16WeightType::U4 => "compressed-tensors-marlin-u4-zp",
        MarlinF16WeightType::U4B8 => "gptq-marlin-u4b8",
    }
}

#[derive(Debug, Clone, Copy)]
enum RotarySource<T> {
    Tables([T; 2]),
    ThreeAxis { offsets: T, height: i32, width: i32 },
}

impl RotarySource<usize> {
    fn pointers(self, regions: &[CudaBufferRegion]) -> RotarySource<u64> {
        match self {
            Self::Tables([cos, sin]) => {
                RotarySource::Tables([regions[cos].device_ptr(), regions[sin].device_ptr()])
            }
            Self::ThreeAxis {
                offsets,
                height,
                width,
            } => RotarySource::ThreeAxis {
                offsets: regions[offsets].device_ptr(),
                height,
                width,
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct CausalAttentionLaunch {
    input_region: usize,
    output_region: usize,
    binding_offset: u64,
    packed_token_start: u64,
    packed_query_raw: u64,
    packed_key_raw: u64,
    packed_value_raw: u64,
    packed_query: u64,
    packed_context: u64,
    tokens: u64,
    tokens_i32: i32,
    sequence_tokens: u64,
    sequence_tokens_i32: i32,
    table_entries_i32: i32,
    replay_topology: CausalAttentionReplayTopology,
    path: CausalAttentionKernelPath,
    rotary: Option<RotarySource<usize>>,
    group_mask: Option<(usize, QsaGroupMask)>,
}

#[derive(Debug, Clone, Copy)]
struct PackedCausalAttentionLaunch {
    parallel_attention: bool,
    group_mixed_qsa_decode: bool,
    shared_rotary: Option<RotarySource<usize>>,
    input_region: usize,
    output_region: usize,
    tokens: u64,
    tokens_i32: i32,
}

#[derive(Debug, Clone, Copy)]
struct PackedFallbackLaunch {
    token_grid: u64,
    packed_token_grid: u64,
    participant_grid: u32,
    participant_count_i32: i32,
    binding_slot_bytes: u64,
    path: CausalAttentionKernelPath,
}

#[derive(Debug, Clone, Copy)]
struct PackedPrepareLaunch {
    token_grid: u64,
    participant_grid: u32,
    binding_slot_bytes: u64,
}

impl PackedFallbackLaunch {
    fn prepare_geometry(self) -> PackedPrepareLaunch {
        PackedPrepareLaunch {
            token_grid: self.token_grid,
            participant_grid: self.participant_grid,
            binding_slot_bytes: self.binding_slot_bytes,
        }
    }
}

// Each one-token row retains its own control record and KV page table.
fn adjacent_qsa_decode(a: &CausalAttentionLaunch, b: &CausalAttentionLaunch) -> bool {
    a.path == CausalAttentionKernelPath::QsaDecode256
        && b.path == CausalAttentionKernelPath::QsaDecode256
}

fn packed_fallback_launch(
    launches: &[CausalAttentionLaunch],
    binding_layout: BindingLayout,
) -> Result<Option<PackedFallbackLaunch>, String> {
    if launches.iter().any(|launch| {
        matches!(launch.rotary, Some(RotarySource::Tables(_))) || launch.group_mask.is_some()
    }) {
        return Ok(None);
    }
    packed_fallback_geometry(launches, binding_layout)
}

fn packed_fallback_geometry(
    launches: &[CausalAttentionLaunch],
    binding_layout: BindingLayout,
) -> Result<Option<PackedFallbackLaunch>, String> {
    let Some(first) = launches.first() else {
        return Err("packed causal attention has no participants".to_owned());
    };
    if launches.len() <= 1
        || launches.len() > 65_535
        || !first.path.supports_packed_portable()
        || launches.iter().any(|launch| launch.path != first.path)
    {
        return Ok(None);
    }
    let token_grid = launches
        .iter()
        .map(|launch| launch.tokens)
        .max()
        .ok_or_else(|| "packed causal fallback has no token grid".to_owned())?;
    let packed_token_grid = launches.iter().try_fold(0_u64, |total, launch| {
        total
            .checked_add(launch.tokens)
            .ok_or_else(|| "packed causal fallback token grid overflows".to_owned())
    })?;
    let participant_grid = u32::try_from(launches.len())
        .map_err(|_| "packed causal fallback participant grid exceeds u32".to_owned())?;
    Ok(Some(PackedFallbackLaunch {
        token_grid,
        packed_token_grid,
        participant_grid,
        participant_count_i32: i32::try_from(participant_grid)
            .map_err(|_| "packed causal fallback participant count exceeds i32".to_owned())?,
        binding_slot_bytes: binding_layout.slot_bytes,
        path: first.path,
    }))
}

#[derive(Debug, Clone, Copy)]
struct CausalAttentionBinding {
    first_page_region: usize,
    page_count: usize,
    payload_page_count: usize,
    payload_element_type: ElementType,
    host_binding: usize,
    binding_offset: u64,
}

fn encode_attention(
    functions: &CausalAttentionFunctions,
    provider_fingerprint: &str,
    attention_policy: AttentionExecutionPolicy,
    program_binding_upload_strategy: ProgramBindingUploadStrategy,
    packed_decode_prepare_gate: bool,
    decode_attention_grouping: CausalDecodeAttentionGrouping,
    causal_decode_kv_reuse: ferrum_types::CausalDecodeKvReuse,
    execution_context_limit: Option<usize>,
    semantics: CausalAttentionSemantics,
    precision: CausalPrecision,
    operation_id: &str,
    #[cfg(feature = "vllm-marlin")] projection_runtime: Option<MarlinProjectionRuntime>,
    invocation: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    target: EncodingTarget,
    segment_declaration: Option<&mut Option<ferrum_runtime::SegmentBindingDeclaration>>,
) -> Result<Encoding<CudaDeviceCommand>, String> {
    let mut segment_validations = segment_declaration.as_ref().map(|_| Vec::new());
    if invocation.participants().is_empty() || invocation.operation().id.as_str() != operation_id {
        return Err("CUDA causal attention received another or empty operation".to_owned());
    }
    let first = &invocation.participants()[0];
    let q8act = functions
        .q8act
        .as_ref()
        .filter(|_| functions.upstream.is_none())
        .map(|_| {
            PreparedAttentionProjections::from_invocation(
                Q8ActAttentionProfile::Causal,
                &invocation,
            )
        })
        .transpose()?;

    let q8act = if let Some(runtime) = &functions.upstream {
        Some(PreparedAttentionProjections::from_upstream_invocation(
            Q8ActAttentionProfile::Causal,
            &invocation,
            runtime.clone(),
            target.projection_preparation(),
        )?)
    } else {
        q8act
    };
    let mut q8act = q8act;
    let shape = CausalAttentionShape::from_attributes_for_execution(
        first.attributes(),
        semantics,
        decode_attention_grouping,
        execution_context_limit,
        functions.qsa_prefill.is_some(),
    )?;
    let projection = CausalProjection::for_operation(
        first.bindings(),
        semantics.projection_ports(),
        functions.weight_support,
        shape.qsa && shape.mxfp8,
        #[cfg(feature = "vllm-marlin")]
        projection_runtime,
    )?;
    validate_signature(first, shape, semantics, precision)?;
    for participant in &invocation.participants()[1..] {
        if CausalAttentionShape::from_attributes_for_execution(
            participant.attributes(),
            semantics,
            decode_attention_grouping,
            execution_context_limit,
            functions.qsa_prefill.is_some(),
        )? != shape
        {
            return Err("CUDA causal attention participant attributes disagree".to_owned());
        }
        let other = CausalProjection::for_operation(
            participant.bindings(),
            semantics.projection_ports(),
            functions.weight_support,
            shape.qsa && shape.mxfp8,
            #[cfg(feature = "vllm-marlin")]
            projection_runtime,
        )?;
        if other.replay_tag() != projection.replay_tag() || other.compact() != projection.compact()
        {
            return Err("CUDA causal attention participants use different projection ABIs".into());
        }
        validate_signature(participant, shape, semantics, precision)?;
    }
    let program_binding = invocation.program_binding().cloned();

    let total_tokens = invocation.work_shape().immediate_tokens();
    let layout = ScratchLayout::for_participants(
        shape,
        total_tokens,
        invocation.participants().len(),
        projection,
        attention_policy,
    )?;
    let binding_layout = BindingLayout::new(shape, invocation.participants().len())?;
    let required_bytes = q8act.as_ref().map_or(Ok(layout.required_bytes), |plan| {
        plan.required_bytes(layout.required_bytes, total_tokens)
    })?;
    let cuda = shape.cuda_shape()?;
    let token_ranges = invocation.participant_token_ranges();
    if token_ranges.len() != invocation.participants().len() {
        return Err("CUDA causal attention participant ranges are incomplete".to_owned());
    }
    let input_packed = super::token_binding_is_packed(&invocation, ResolvedValueRole::Input, 0)?;
    let output_packed = super::token_binding_is_packed(&invocation, ResolvedValueRole::Output, 0)?;
    let participant_count = u32::try_from(invocation.participants().len())
        .map_err(|_| "CUDA causal attention participant count exceeds u32".to_owned())?;
    let tile_bytes = shape.tile_bytes(
        input_packed
            && output_packed
            && total_tokens == u64::from(participant_count)
            && functions.ordered_rows.tiled(participant_count),
    );
    let (tile_offset, required_bytes) =
        super::ordered_rows::tile_layout(required_bytes, tile_bytes)?;

    let mut compute_regions = Vec::new();
    let [q, k, v, o] = semantics.projection_ports();
    let shared = SharedRegions {
        input_norm: (!shape.qsa)
            .then(|| push_shared_weight(&mut compute_regions, &invocation, 1))
            .transpose()?,
        query_weight: push_shared_projection_weight(
            &mut compute_regions,
            &invocation,
            q,
            &[shape.query_projection_features, shape.hidden_size],
        )?,
        key_weight: push_shared_projection_weight(
            &mut compute_regions,
            &invocation,
            k,
            &[shape.kv_features, shape.hidden_size],
        )?,
        value_weight: push_shared_projection_weight(
            &mut compute_regions,
            &invocation,
            v,
            &[shape.kv_features, shape.hidden_size],
        )?,
        output_weight: push_shared_projection_weight(
            &mut compute_regions,
            &invocation,
            o,
            &[shape.hidden_size, shape.query_features],
        )?,
        query_norm: push_shared_weight(&mut compute_regions, &invocation, o + 1)?,
        key_norm: push_shared_weight(&mut compute_regions, &invocation, o + 2)?,
        post_attention_norm: semantics
            .has_post_attention_norm()
            .then(|| push_shared_weight(&mut compute_regions, &invocation, 9))
            .transpose()?,
        scratch: {
            let index = compute_regions.len();
            compute_regions.push(super::shared_scratch_region(&invocation, required_bytes)?);
            index
        },
        binding: {
            let index = compute_regions.len();
            compute_regions.push(super::shared_binding_region(
                &invocation,
                binding_layout.required_bytes,
            )?);
            index
        },
    };

    if let Some(plan) = &q8act {
        for (role, weight) in [
            (ProjectionRole::CausalQuery, &shared.query_weight),
            (ProjectionRole::CausalKey, &shared.key_weight),
            (ProjectionRole::CausalValue, &shared.value_weight),
            (ProjectionRole::CausalOutput, &shared.output_weight),
        ] {
            if let SharedProjectionWeight::Native(matrix) = weight {
                plan.validate_parts(role, &matrix.parts)?;
            } else if plan.projection(role)?.has_staged_leaf() {
                return Err("staged causal projection is not a native matrix".into());
            }
        }
    }

    // Fixed-capacity replay also applies to a single decode row. Its current
    // length must select V1/V2 through device bindings, just as it does for a
    // larger batch, without replacing the program at a partition boundary.
    let fixed_decode = matches!(
        decode_attention_grouping,
        CausalDecodeAttentionGrouping::FixedCapacity
            | CausalDecodeAttentionGrouping::FixedExecutionCapacity
    ) && !semantics.uses_sequence_local_attention()
        && !shape.int8_kv
        && token_ranges
            .iter()
            .all(|range| range.immediate_tokens() == 1);
    let mut packed =
        if input_packed && output_packed && (invocation.participants().len() > 1 || fixed_decode) {
            let input_region = compute_regions.len();
            compute_regions.push(super::shared_token_region(
                &invocation,
                ResolvedValueRole::Input,
                0,
                precision.hidden(),
                total_tokens,
            )?);
            let output_region = compute_regions.len();
            compute_regions.push(super::shared_token_region(
                &invocation,
                ResolvedValueRole::Output,
                0,
                precision.hidden(),
                total_tokens,
            )?);
            let shared_rotary = if semantics == CausalAttentionSemantics::QsaWithinBudgetMrope
                && super::token_binding_is_packed(
                    &invocation,
                    ResolvedValueRole::Input,
                    semantics.input_count() - 1,
                )? {
                let offsets = compute_regions.len();
                compute_regions.push(super::shared_token_region(
                    &invocation,
                    ResolvedValueRole::Input,
                    semantics.input_count() - 1,
                    ElementType::I32,
                    total_tokens,
                )?);
                let attrs = invocation.participants()[0].attributes();
                let pairs = |name| checked_i32(unsigned_attribute(attrs, name)?, name);
                Some(RotarySource::ThreeAxis {
                    offsets,
                    height: pairs("mrope_height_pairs")?,
                    width: pairs("mrope_width_pairs")?,
                })
            } else {
                None
            };
            Some(PackedCausalAttentionLaunch {
                parallel_attention: true,
                group_mixed_qsa_decode: false,
                shared_rotary,
                input_region,
                output_region,
                tokens: total_tokens,
                tokens_i32: checked_i32(total_tokens, "packed causal attention token count")?,
            })
        } else {
            None
        };

    let mut binding_regions = vec![compute_regions[shared.binding].clone()];
    let mut compute_fence_dependencies = Vec::new();
    let mut host_storage = Vec::with_capacity(invocation.participants().len());
    let mut launches = Vec::with_capacity(invocation.participants().len());
    let mut bindings = Vec::with_capacity(invocation.participants().len());
    let mut independent_sequence_kv = true;
    for (participant_index, (participant, token_range)) in invocation
        .participants()
        .iter()
        .zip(token_ranges)
        .enumerate()
    {
        let tokens = token_range.immediate_tokens();
        let source = token_range.source_token_range();
        let packed_range = token_range.immediate_token_range();
        if source.end > token_range.full_input_tokens()
            || token_range.full_input_tokens() > shape.maximum_context_tokens
        {
            return Err("causal attention token range exceeds its admitted context".to_owned());
        }
        let input_region = if let Some(packed) = packed {
            packed.input_region
        } else {
            let input_region = compute_regions.len();
            compute_regions.push(contiguous_token_region(
                participant,
                binding(participant.bindings(), ResolvedValueRole::Input, 0)?,
                precision.hidden(),
                if input_packed {
                    packed_range.start
                } else {
                    source.start
                },
                tokens,
            )?);
            input_region
        };
        let output_region = if let Some(packed) = packed {
            packed.output_region
        } else {
            let output_region = compute_regions.len();
            compute_regions.push(contiguous_token_region(
                participant,
                binding(participant.bindings(), ResolvedValueRole::Output, 0)?,
                precision.hidden(),
                if output_packed {
                    packed_range.start
                } else {
                    source.start
                },
                tokens,
            )?);
            output_region
        };

        let first_page_region = binding_regions.len();
        let state = binding(
            participant.bindings(),
            ResolvedValueRole::Input,
            semantics.kv_port(),
        )?;
        let pages = paged_state_regions(
            participant,
            state,
            shape.physical_state_bytes_for_source_frontier(
                source.end,
                token_range.full_input_tokens(),
            )?,
            shape.kv_element_type_for(precision),
        )?;
        if packed_decode_prepare_gate
            || semantics == CausalAttentionSemantics::ExplicitRope
            || semantics.is_mrope()
        {
            independent_sequence_kv &= state_is_sequence_owned(participant, state);
        }
        let scale_pages = scale_state_regions(participant, shape, source.end)?;
        if packed_decode_prepare_gate && shape.int8_kv {
            independent_sequence_kv &= state_is_sequence_owned(
                participant,
                binding(participant.bindings(), ResolvedValueRole::Input, 9)?,
            );
        }
        let page_count = u64::try_from(pages.len())
            .map_err(|_| "causal attention page count exceeds u64".to_owned())?;
        if page_count > shape.maximum_pages()? {
            return Err("causal attention page table exceeds its admitted maximum".to_owned());
        }
        let table_entries = shape.table_entries(source.end)?;
        if table_entries > shape.table_entries(shape.maximum_context_tokens)? {
            return Err("causal attention address table exceeds its admitted maximum".to_owned());
        }
        let tokens_i32 = checked_i32(tokens, "causal attention participant token count")?;
        let position_start = checked_i32(source.start, "causal attention source position")?;
        let sequence_tokens_i32 = checked_i32(source.end, "causal attention sequence token count")?;
        let table_entries_i32 =
            checked_i32(table_entries, "causal attention address-table entry count")?;
        let mut path =
            CausalAttentionKernelPath::select(attention_policy, shape, tokens, source.end)?;
        if path == CausalAttentionKernelPath::QsaDecode256
            && packed.is_some()
            && !state_is_sequence_owned(participant, state)
        {
            // A preparation launch may only update independently owned sequences in parallel.
            path = CausalAttentionKernelPath::VllmAddressedVarlen;
        }
        let replay_topology = CausalAttentionReplayTopology::new(shape, path, source.end)?;
        let host_binding = host_storage.len();
        host_storage.push(binding_payload(
            shape.kv_layout()?,
            table_entries_i32,
            position_start,
            tokens_i32,
            sequence_tokens_i32,
            checked_i32(packed_range.start, "causal attention packed token start")?,
            &pages,
            &scale_pages,
        )?);
        let payload_page_count = pages.len();
        let page_count = payload_page_count + scale_pages.len();
        compute_fence_dependencies.extend(pages.iter().cloned());
        compute_fence_dependencies.extend(scale_pages.iter().cloned());
        binding_regions.extend(pages);
        binding_regions.extend(scale_pages);
        let binding_offset = binding_layout.binding_offset(participant_index)?;
        bindings.push(CausalAttentionBinding {
            first_page_region,
            page_count,
            payload_page_count,
            payload_element_type: shape.kv_element_type_for(precision),
            host_binding,
            binding_offset,
        });
        let rotary = if semantics == CausalAttentionSemantics::ExplicitRope {
            if shape.rope_interleaved
                || unsigned_attribute(participant.attributes(), "rope_pairs")?.checked_mul(2)
                    != Some(shape.rope_dim)
            {
                return Err("explicit F16 RoPE requires matching half-split pairs".into());
            }
            let mut indices = [0; 2];
            for (slot, ordinal) in indices.iter_mut().zip([9, 10]) {
                let packed_table =
                    super::token_binding_is_packed(&invocation, ResolvedValueRole::Input, ordinal)?;
                let region = contiguous_token_region(
                    participant,
                    binding(participant.bindings(), ResolvedValueRole::Input, ordinal)?,
                    precision.storage(),
                    if packed_table {
                        packed_range.start
                    } else {
                        source.start
                    },
                    tokens,
                )?;
                if tokens.checked_mul(shape.rope_dim) != Some(region.length_bytes()) {
                    return Err("explicit F16 RoPE table extent differs from token work".into());
                }
                *slot = compute_regions.len();
                compute_regions.push(region);
            }
            Some(RotarySource::Tables(indices))
        } else if semantics.is_mrope() {
            let port = semantics.input_count() - 1;
            let packed_offsets =
                super::token_binding_is_packed(&invocation, ResolvedValueRole::Input, port)?;
            let offsets = compute_regions.len();
            compute_regions.push(contiguous_token_region(
                participant,
                binding(participant.bindings(), ResolvedValueRole::Input, port)?,
                ElementType::I32,
                if packed_offsets {
                    packed_range.start
                } else {
                    source.start
                },
                tokens,
            )?);
            let pairs =
                |name| checked_i32(unsigned_attribute(participant.attributes(), name)?, name);
            Some(RotarySource::ThreeAxis {
                offsets,
                height: pairs("mrope_height_pairs")?,
                width: pairs("mrope_width_pairs")?,
            })
        } else {
            None
        };
        let group_mask = if let Some(mask) = shape.group_mask {
            let packed = super::token_binding_is_packed(&invocation, ResolvedValueRole::Input, 8)?;
            let region = contiguous_token_region(
                participant,
                binding(participant.bindings(), ResolvedValueRole::Input, 8)?,
                ElementType::U32,
                if packed {
                    packed_range.start
                } else {
                    source.start
                },
                tokens,
            )?;
            let index = compute_regions.len();
            compute_regions.push(region);
            Some((index, mask))
        } else {
            None
        };
        launches.push(CausalAttentionLaunch {
            group_mask,
            input_region,
            output_region,
            binding_offset,
            packed_token_start: packed_range.start,
            packed_query_raw: layout.token_offset(
                layout.query_raw,
                packed_range.start,
                shape.query_projection_features,
            )?,
            packed_key_raw: layout.token_offset(
                layout.key_raw,
                packed_range.start,
                shape.kv_features,
            )?,
            packed_value_raw: layout.token_offset(
                layout.value_raw,
                packed_range.start,
                shape.kv_features,
            )?,
            packed_query: layout.token_offset(
                layout.query,
                packed_range.start,
                shape.query_features,
            )?,
            packed_context: layout.token_offset(
                layout.context,
                packed_range.start,
                shape.query_features,
            )?,
            tokens,
            tokens_i32,
            sequence_tokens: source.end,
            sequence_tokens_i32,
            table_entries_i32,
            replay_topology,
            path,
            rotary,
        });
    }
    if packed.is_some() {
        validate_packed_token_ranges(
            launches
                .iter()
                .map(|launch| (launch.packed_token_start, launch.tokens)),
            total_tokens,
        )?;
    }

    let (binding_command, has_compiled_program_slot) =
        if let Some(program_binding) = program_binding {
            let mut regions = binding_regions.into_iter();
            let destination = regions
                .next()
                .ok_or_else(|| "CUDA causal binding destination is missing".to_owned())?;
            let fence_dependencies = regions.collect::<Vec<_>>();
            let mut writes = Vec::with_capacity(bindings.len());
            for (index, (binding, payload)) in bindings.into_iter().zip(host_storage).enumerate() {
                if binding.host_binding != index {
                    return Err("CUDA causal binding payload order is not canonical".to_owned());
                }
                writes.push(
                    super::CudaProgramBindingWrite::new(binding.binding_offset, payload)
                        .map_err(|error| error.to_string())?,
                );
            }
            prepare_causal_program_binding_writes(
                program_binding_upload_strategy,
                &mut writes,
                binding_layout.slot_bytes,
            )?;
            (
                CudaDeviceCommand::program_binding_patch(
                    "vnext_causal_paged_attention_bindings",
                    program_binding,
                    destination,
                    writes,
                    fence_dependencies,
                ),
                true,
            )
        } else {
            (
                CudaDeviceCommand::operation_with_host_storage_and_blas(
                    "vnext_causal_paged_attention_bindings",
                    binding_regions,
                    host_storage,
                    move |stream, _blas, regions, host_storage| {
                        enqueue_bindings(stream, binding_layout, &bindings, regions, host_storage)
                    },
                ),
                false,
            )
        };
    let numerical_status = shape.int8_kv.then(|| {
        let offsets = launches
            .iter()
            .map(|launch| launch.binding_offset + BINDING_NUMERICAL_STATUS_OFFSET)
            .collect::<Vec<_>>();
        (compute_regions[shared.binding].clone(), offsets)
    });
    let binding_command = binding_command
        .and_then(|command| {
            if has_compiled_program_slot {
                if let Some((source, offsets)) = &numerical_status {
                    return command.with_numerical_status(
                        source.clone(),
                        offsets.clone(),
                        INT8_NUMERICAL_FAILURE_MASK,
                        true,
                    );
                }
            }
            Ok(command)
        })
        .and_then(|command| {
            command.with_work_attribution(
                DeviceBatchingForm::ParticipantLoop,
                participant_count,
                total_tokens,
                0,
                u64::from(participant_count),
            )
        })
        .map_err(|error| error.to_string())?;

    if let Some(plan) = q8act.as_mut().filter(|p| p.is_upstream()) {
        let rows = if packed.is_some() {
            vec![total_tokens]
        } else {
            launches.iter().map(|l| l.tokens).collect()
        };
        for rows in rows {
            for (role, weight, input, output) in [
                (
                    ProjectionRole::CausalQuery,
                    &shared.query_weight,
                    layout.normalized,
                    layout.query_raw,
                ),
                (
                    ProjectionRole::CausalKey,
                    &shared.key_weight,
                    layout.normalized,
                    layout.key_raw,
                ),
                (
                    ProjectionRole::CausalValue,
                    &shared.value_weight,
                    layout.normalized,
                    layout.value_raw,
                ),
                (
                    ProjectionRole::CausalOutput,
                    &shared.output_weight,
                    layout.context,
                    layout.projected,
                ),
            ] {
                if let SharedProjectionWeight::Native(matrix) = weight {
                    plan.prepare_upstream_projection(
                        &invocation,
                        role,
                        &matrix.parts,
                        &compute_regions[matrix.first_region
                            ..matrix.first_region + weights::region_count(&matrix.parts)],
                        &compute_regions[shared.scratch],
                        input,
                        output,
                        u32::try_from(rows).map_err(|_| "causal rows exceed u32")?,
                    )?;
                } else if plan.projection(role)?.has_staged_leaf() {
                    return Err(
                        "upstream causal attention requires native physical projections".into(),
                    );
                }
            }
        }
    }

    let upstream_bindings = q8act
        .as_ref()
        .map(|projections| projections.upstream_bindings(&invocation, segment_validations.as_mut()))
        .transpose()?
        .unwrap_or_default();
    if target == EncodingTarget::BindingsOnly {
        if !has_compiled_program_slot {
            return Err("binding-only attention encoding requires a compiled slot".into());
        }
        let bindings = upstream_bindings.into_iter().fold(
            EncodedReusableExecutionBindings::empty().with_program_binding(binding_command),
            |encoded, dependency| encoded.with_retained_plan_dependency(dependency),
        );
        return Ok(Encoding::Bindings(bindings));
    }

    let q8act = q8act.map(PreparedAttentionProjections::into_owned);
    let upstream_work = {
        let rows = if packed.is_some() {
            vec![total_tokens]
        } else {
            launches.iter().map(|l| l.tokens).collect()
        };
        rows.into_iter()
            .try_fold((0u64, 0u64, 0u64), |(d, t, r), rows| {
                let (extra, transfers, reduction) = q8act
                    .as_ref()
                    .map(|p| p.upstream_work(rows as u32))
                    .transpose()?
                    .unwrap_or_default();
                Ok::<_, String>((
                    d.checked_add(extra)
                        .ok_or("causal upstream dispatch overflow")?,
                    t.checked_add(transfers)
                        .ok_or("causal upstream transfers overflow")?,
                    r.checked_add(reduction)
                        .ok_or("causal upstream dispatch reduction overflow")?,
                ))
            })?
    };
    let compute_operation = launches
        .first()
        .map(|launch| launch.path)
        .filter(|path| launches.iter().all(|launch| launch.path == *path))
        .map(CausalAttentionKernelPath::operation)
        .unwrap_or(COMPUTE_MIXED_OPERATION);
    let adjacent_qsa_decodes = if semantics == CausalAttentionSemantics::QsaWithinBudgetMrope
        && independent_sequence_kv
        && packed.is_some_and(|p| p.shared_rotary.is_some())
        && launches.len() <= u16::MAX as usize
        && total_tokens > launches.len() as u64
    {
        launches
            .windows(2)
            .filter(|p| adjacent_qsa_decode(&p[0], &p[1]))
            .count() as u64
    } else {
        0
    };
    if let Some(packed) = &mut packed {
        packed.parallel_attention = !semantics.is_mrope() || independent_sequence_kv;
        packed.group_mixed_qsa_decode = adjacent_qsa_decodes > 0;
    }
    let packed_enabled = packed.is_some();
    let batch_decode = if semantics.uses_sequence_local_attention() {
        None
    } else {
        batch_decode::PreparedBatchDecode::for_launches(
            &launches,
            packed_enabled,
            binding_layout,
            shape,
            layout,
            packed_decode_prepare_gate,
            independent_sequence_kv,
            decode_attention_grouping,
            causal_decode_kv_reuse,
        )?
    };
    let explicit_decode = if packed_enabled
        && semantics == CausalAttentionSemantics::ExplicitRope
        && precision == CausalPrecision::F16
    {
        explicit_decode::PreparedExplicitDecode::for_launches(
            &launches,
            binding_layout,
            independent_sequence_kv,
        )?
    } else {
        None
    };
    if let Some(declaration) = segment_declaration {
        *declaration = segment_bindings::declare(
            &invocation,
            shape,
            precision,
            attention_policy,
            &launches,
            batch_decode.as_ref().is_some_and(|batch| batch.is_fixed()),
            program_binding_upload_strategy,
            segment_validations.unwrap_or_default(),
        )?;
    }
    let compute_operation = if batch_decode.as_ref().is_some_and(|batch| batch.is_fixed()) {
        COMPUTE_FIXED_OPERATION
    } else {
        compute_operation
    };
    let compute_dispatch_count = if let Some(batch) = &batch_decode {
        batch.dispatch_count(&launches, shape.output_gate, shape.post_attention_norm)
    } else if let Some(batch) = &explicit_decode {
        batch.dispatch_count(shape.output_gate, shape.post_attention_norm)
    } else if semantics == CausalAttentionSemantics::QsaWithinBudgetMrope
        && packed_enabled
        && independent_sequence_kv
        && packed_fallback_launch(&launches, binding_layout)?.is_some()
    {
        physical_dispatch_count(
            launches.iter().map(|l| l.path),
            shape.output_gate,
            shape.post_attention_norm,
            true,
            None,
        ) + if packed.and_then(|p| p.shared_rotary).is_none() {
            launches.len() as u64 - 1
        } else {
            0
        }
    } else if semantics.uses_sequence_local_attention() {
        let local = sequence_local_dispatch_count(
            launches.iter().map(|l| l.path),
            shape.output_gate,
            shape.post_attention_norm,
            packed_enabled,
        );
        if packed.is_some_and(|p| p.group_mixed_qsa_decode) {
            local - adjacent_qsa_decodes * (2 + u64::from(shape.output_gate))
        } else {
            local
        }
    } else {
        physical_dispatch_count(
            launches.iter().map(|launch| launch.path),
            shape.output_gate,
            shape.post_attention_norm,
            packed_enabled,
            None,
        )
    };
    let compute_dispatch_count = if shape.qsa && !shape.mxfp8 {
        // QSA omits input RMS and residual. With MXFP8, two dynamic input
        // conversions replace those dispatches (once per packed batch or sequence).
        compute_dispatch_count
            .checked_sub(
                2 * if packed_enabled {
                    1
                } else {
                    launches.len() as u64
                },
            )
            .ok_or_else(|| "QSA dispatch count underflow".to_owned())?
    } else {
        compute_dispatch_count
    };
    let compact = projection.compact();
    let extra_rounds = if compact[..3].contains(&true) && compact[..3].contains(&false) {
        if packed_enabled {
            1
        } else {
            launches.len() as u64
        }
    } else {
        0
    };
    let compute_dispatch_count = compute_dispatch_count
        .checked_add(extra_rounds)
        .ok_or("MXFP8 dispatch count overflow")?;
    let projection_extra = if packed_enabled {
        native_projection_extra_dispatches(&shared, total_tokens)?
    } else {
        launches.iter().try_fold(0_u64, |total, launch| {
            total
                .checked_add(native_projection_extra_dispatches(&shared, launch.tokens)?)
                .ok_or_else(|| "causal projection dispatch count overflows".to_owned())
        })?
    };
    let pack_dispatches = if packed_enabled {
        q8act
            .as_ref()
            .map_or(Ok(0), |p| p.pack_count(total_tokens as u32))?
    } else {
        launches.iter().try_fold(0_u64, |n, launch| {
            n.checked_add(
                q8act
                    .as_ref()
                    .map_or(Ok(0), |p| p.pack_count(launch.tokens as u32))?,
            )
            .ok_or_else(|| "causal Q8act pack dispatch count overflows".to_owned())
        })?
    };
    let compute_dispatch_count = compute_dispatch_count
        .checked_add(projection_extra)
        .and_then(|count| count.checked_add(pack_dispatches))
        .ok_or_else(|| "causal compute dispatch count overflows".to_owned())?;

    let compute_dispatch_count = PreparedAttentionProjections::adjust_upstream_dispatch_count(
        compute_dispatch_count,
        upstream_work.0,
        upstream_work.2,
    )?;
    let dense = [
        (
            &shared.query_weight,
            shape.query_projection_features,
            shape.hidden_size,
        ),
        (&shared.key_weight, shape.kv_features, shape.hidden_size),
        (&shared.value_weight, shape.kv_features, shape.hidden_size),
        (
            &shared.output_weight,
            shape.hidden_size,
            shape.query_features,
        ),
    ]
    .into_iter()
    .filter(|(weight, _, _)| matches!(weight, SharedProjectionWeight::F16 { .. }));
    let dense_projections = dense.clone().count() as u64;
    let row_parts = super::ProjectionRows::new(
        &functions.ordered_rows,
        functions.participant_prefill && packed_enabled && dense_projections > 0,
        total_tokens,
        participant_count,
        token_ranges.iter().map(|r| r.immediate_token_range()),
    )?;
    let tile_prepares = dense
        .filter(|(_, outputs, inputs)| {
            row_parts.tiled() && super::ordered_rows::supports_shape(*outputs, *inputs)
        })
        .count() as u64;
    let compute_dispatch_count = compute_dispatch_count
        .checked_add(dense_projections * row_parts.parts.len().saturating_sub(1) as u64)
        .and_then(|count| count.checked_add(tile_prepares))
        .ok_or("causal projection dispatch count overflow")?;
    let split_prefill = !row_parts.parts.is_empty();
    let q8_replay_bytes = q8act.as_ref().map(|plan| plan.replay_bytes()).transpose()?;
    // Keep the original single-row prepare/attention launches. Unlike a local
    // source-position slice, row zero of a packed offsets buffer stays put as
    // the frontier advances. Seal its actual rotary ABI into the compute key.
    let replay_rotary = match (semantics, launches.as_slice(), token_ranges) {
        (CausalAttentionSemantics::QsaWithinBudgetMrope, [row], [range])
            if has_compiled_program_slot
                && input_packed
                && output_packed
                && single_mrope_decode(
                    row.path,
                    range.source_token_range(),
                    range.full_input_tokens(),
                )
                && super::token_binding_is_packed(
                    &invocation,
                    ResolvedValueRole::Input,
                    semantics.input_count() - 1,
                )? =>
        {
            row.rotary
        }
        _ => packed.and_then(|p| p.shared_rotary),
    };
    // A single row still runs enqueue_attention. Only the fixed addresses and
    // device-updated control slot are shared with packed decode replay.
    let explicit_replay = semantics == CausalAttentionSemantics::ExplicitRope
        && has_compiled_program_slot
        && explicit_decode::replayable_launches(
            &launches,
            binding_layout,
            independent_sequence_kv,
            explicit_decode.as_ref(),
        )
        && explicit_decode::can_capture(
            precision,
            attention_policy,
            token_ranges,
            |role, port| super::token_binding_is_packed(&invocation, role, port),
        )?;
    let replay_key = (!shape.int8_kv || has_compiled_program_slot)
        .then_some(())
        .filter(|_| {
            !semantics.uses_sequence_local_attention()
                || explicit_replay
                || (semantics == CausalAttentionSemantics::QsaWithinBudgetMrope
                    && independent_sequence_kv
                    && matches!(replay_rotary, Some(RotarySource::ThreeAxis { .. }))
                    && launches.iter().all(|l| l.path.supports_packed_portable()))
        })
        .filter(|_| {
            launches
                .iter()
                .all(|launch| launch.replay_topology.is_partition_stable())
        })
        .map(|_| {
            let replay_key =
                CudaCommandReplayKeyBuilder::new(provider_fingerprint, compute_operation)
                    .bytes(projection.replay_tag().as_bytes());
            let replay_key = if let Some(bytes) = &q8_replay_bytes {
                replay_key.bytes(bytes).u64(required_bytes)
            } else {
                replay_key
            };
            let replay_key = shared.query_weight.bind_replay_abi(replay_key);
            let replay_key = shared.key_weight.bind_replay_abi(replay_key);
            let replay_key = shared.value_weight.bind_replay_abi(replay_key);
            let mut replay_key = shared
                .output_weight
                .bind_replay_abi(replay_key)
                .u64(shape.hidden_size)
                .u64(shape.query_heads)
                .u64(shape.key_value_heads)
                .u64(shape.head_dim)
                .u64(shape.query_features)
                .u64(shape.query_projection_features)
                .u64(shape.kv_features)
                .u64(shape.rope_dim)
                .u64(shape.rope_frequency_denominator)
                .u64(shape.rope_pair_offset)
                .u64(shape.maximum_context_tokens)
                .f32(shape.epsilon)
                .f32(shape.rope_theta)
                .f32(shape.attention_scale)
                .u64(shape.sliding_window_tokens)
                .boolean(shape.rope_interleaved)
                .boolean(shape.output_gate)
                .boolean(shape.value_rms_norm)
                .boolean(shape.attention_k_eq_v)
                .boolean(shape.post_attention_norm)
                .boolean(shape.mxfp8)
                .boolean(shape.int8_kv)
                .u64(total_tokens)
                .boolean(packed_enabled)
                .boolean(packed.is_some_and(|p| p.group_mixed_qsa_decode))
                .u64(
                    packed
                        .map(|launch| launch.input_region as u64)
                        .unwrap_or(u64::MAX),
                )
                .u64(
                    packed
                        .map(|launch| launch.output_region as u64)
                        .unwrap_or(u64::MAX),
                )
                .u64(layout.required_bytes)
                .u64(layout.projection_workspace.unwrap_or(u64::MAX))
                .u64(layout.normalized)
                .u64(layout.mxfp8_workspace.unwrap_or(u64::MAX))
                .u64(layout.query_raw)
                .u64(layout.key_raw)
                .u64(layout.value_raw)
                .u64(layout.query)
                .u64(layout.context)
                .u64(layout.projected)
                .u64(layout.vllm.map_or(0, |vllm| vllm.exp_sums))
                .u64(layout.vllm.map_or(0, |vllm| vllm.max_logits))
                .u64(layout.vllm.map_or(0, |vllm| vllm.temporary_output))
                .u64(layout.vllm.map_or(0, |vllm| vllm.sequence_lengths))
                .u64(layout.vllm.map_or(0, |vllm| vllm.row_indices))
                .u64(layout.vllm.map_or(0, |vllm| vllm.participants))
                .u64(binding_layout.required_bytes)
                .u64(binding_layout.slot_bytes)
                .u64(launches.len() as u64);
            replay_key = batch_decode::bind_prepare_gate_replay(
                replay_key,
                batch_decode.as_ref().and_then(|batch| batch.packed_work()),
                shape.output_gate,
            );
            if let Some(batch) = &batch_decode {
                replay_key = batch.bind_replay(replay_key);
            }
            if let Some(RotarySource::ThreeAxis {
                offsets,
                height,
                width,
            }) = replay_rotary
            {
                replay_key = replay_key
                    .bytes(b"packed_three_axis")
                    .u64(offsets as u64)
                    .i32(height)
                    .i32(width);
            }
            for launch in &launches {
                let replay_envelope = launch.replay_topology.envelope();
                if let Some(RotarySource::Tables([cos, sin])) = launch.rotary {
                    replay_key = replay_key
                        .bytes(b"explicit_packed_decode_f16")
                        .u64(cos as u64)
                        .u64(sin as u64);
                }
                replay_key = replay_key
                    .u64(launch.input_region as u64)
                    .u64(launch.output_region as u64)
                    .u64(launch.binding_offset)
                    .u64(launch.packed_token_start)
                    .u64(launch.packed_query_raw)
                    .u64(launch.packed_key_raw)
                    .u64(launch.packed_value_raw)
                    .u64(launch.packed_query)
                    .u64(launch.packed_context)
                    .u64(launch.tokens)
                    .i32(launch.tokens_i32);
                if !batch_decode.as_ref().is_some_and(|batch| batch.is_fixed()) {
                    replay_key = replay_key
                        .u64(replay_envelope.sequence_capacity_tokens)
                        .i32(replay_envelope.table_capacity_entries)
                        .u64(launch.path.replay_id());
                }
            }
            replay_key = replay_key.boolean(row_parts.ordered.is_some());
            if row_parts.tiled() {
                replay_key = replay_key
                    .bytes(b"ordered_tile")
                    .u64(tile_offset)
                    .u64(tile_bytes)
                    .u64(tile_prepares);
            }
            for &(first, count) in &row_parts.parts {
                replay_key = replay_key.u64(first).i32(count);
            }
            replay_key.finish()
        });

    let marlin_workspace_resets = if projection.workspace_bytes()? != 0 {
        if packed_enabled {
            1
        } else {
            launches.len() as u64
        }
    } else {
        0
    };
    let transfer_commands = upstream_work
        .1
        .checked_add(marlin_workspace_resets)
        .ok_or("causal workspace transfer count overflows")?;

    let functions = functions.clone();
    let enqueue_compute =
        move |stream: &CudaStream, blas: &CudaBlas, regions: &[CudaBufferRegion]| {
            if let Some(packed) = packed {
                let tiled = row_parts
                    .tiled()
                    .then(|| row_parts.with_tile(&regions[shared.scratch], tile_offset, tile_bytes))
                    .transpose()?;
                enqueue_packed_attention(
                    tiled.as_ref().unwrap_or(&row_parts),
                    stream,
                    blas,
                    &functions,
                    projection,
                    shape,
                    cuda,
                    layout,
                    binding_layout,
                    &shared,
                    q8act.as_ref(),
                    packed,
                    batch_decode.as_ref(),
                    explicit_decode.as_ref(),
                    &launches,
                    regions,
                )?;
            } else {
                for launch in &launches {
                    enqueue_attention(
                        stream,
                        blas,
                        &functions,
                        projection,
                        shape,
                        cuda,
                        layout,
                        &shared,
                        q8act.as_ref(),
                        *launch,
                        regions,
                    )?;
                }
            }
            Ok(())
        };
    let compute_command = match replay_key {
        Some(replay_key) => {
            CudaDeviceCommand::replayable_operation_with_blas_and_fence_dependencies(
                compute_operation,
                compute_regions,
                compute_fence_dependencies,
                replay_key,
                enqueue_compute,
            )
        }
        None => CudaDeviceCommand::operation_with_blas_and_fence_dependencies(
            compute_operation,
            compute_regions,
            compute_fence_dependencies,
            enqueue_compute,
        ),
    }
    .and_then(|command| {
        if !has_compiled_program_slot {
            if let Some((source, offsets)) = numerical_status {
                return command.with_numerical_status(
                    source,
                    offsets,
                    INT8_NUMERICAL_FAILURE_MASK,
                    false,
                );
            }
        }
        Ok(command)
    })
    .and_then(|command| {
        command.with_work_attribution(
            if packed_enabled && !split_prefill {
                DeviceBatchingForm::Packed
            } else if participant_count == 1 {
                DeviceBatchingForm::Scalar
            } else {
                DeviceBatchingForm::ParticipantLoop
            },
            participant_count,
            total_tokens,
            compute_dispatch_count,
            transfer_commands,
        )
    })
    .map_err(|error| error.to_string())?;

    let operation = attach_invocation_binding(
        EncodedDeviceOperation::compute(compute_command),
        binding_command,
        has_compiled_program_slot,
    );

    let operation = upstream_bindings
        .into_iter()
        .fold(operation, |op, binding| {
            op.with_retained_plan_dependency(binding)
        });
    Ok(Encoding::Full(operation))
}

fn native_projection_extra_dispatches(shared: &SharedRegions, rows: u64) -> Result<u64, String> {
    [
        &shared.query_weight,
        &shared.key_weight,
        &shared.value_weight,
        &shared.output_weight,
    ]
    .into_iter()
    .try_fold(0_u64, |total, weight| {
        let extra = match weight {
            SharedProjectionWeight::Native(matrix) => {
                native_matrix::dispatch_count(weights::dispatches(&matrix.parts) as usize, rows)?
                    - 1
            }
            _ => 0,
        };
        total
            .checked_add(extra)
            .ok_or_else(|| "causal native projection dispatch count overflows".to_owned())
    })
}

fn physical_dispatch_count(
    paths: impl IntoIterator<Item = CausalAttentionKernelPath>,
    output_gate: bool,
    post_attention_norm: bool,
    packed: bool,
    packed_work: Option<batch_decode::PackedDecodeWork>,
) -> u64 {
    let paths = paths.into_iter().collect::<Vec<_>>();
    if batch_decode::eligible(paths.iter().copied(), packed) {
        return 6
            + u64::from(post_attention_norm)
            + if packed_work.is_some_and(|work| work.prepare().is_some()) {
                1
            } else {
                paths.len() as u64
            }
            + 1
            + batch_decode::group_ranges(&paths)
                .map(|range| paths[range.start].attention_dispatch_count())
                .sum::<u64>()
            + if !output_gate {
                0
            } else if packed_work.is_some_and(|work| work.gate_tokens().is_some()) {
                1
            } else {
                paths.len() as u64
            };
    }
    let packed_fallback = packed
        && paths.len() > 1
        && paths.len() <= 65_535
        && paths
            .first()
            .is_some_and(|path| path.supports_packed_portable())
        && paths.iter().all(|path| Some(path) == paths.first());
    if packed_fallback {
        return (6 + u64::from(post_attention_norm))
            .saturating_add(2)
            .saturating_add(if !output_gate {
                0
            } else if paths[0] == CausalAttentionKernelPath::QsaDecode256 {
                1
            } else {
                paths.len() as u64
            });
    }
    sequence_local_dispatch_count(paths, output_gate, post_attention_norm, packed)
}

fn sequence_local_dispatch_count(
    paths: impl IntoIterator<Item = CausalAttentionKernelPath>,
    output_gate: bool,
    post_attention_norm: bool,
    packed: bool,
) -> u64 {
    paths.into_iter().fold(
        if packed {
            6 + u64::from(post_attention_norm)
        } else {
            0
        },
        |total, path| {
            total.saturating_add(
                (if packed { 1 } else { 7 })
                    + path.attention_dispatch_count()
                    + u64::from(output_gate)
                    + u64::from(post_attention_norm && !packed),
            )
        },
    )
}

fn validate_packed_token_ranges(
    ranges: impl IntoIterator<Item = (u64, u64)>,
    total_tokens: u64,
) -> Result<(), String> {
    let mut next_token = 0_u64;
    for (token_start, tokens) in ranges {
        if tokens == 0 || token_start != next_token {
            return Err(
                "packed causal attention token ranges are not one canonical dense span".to_owned(),
            );
        }
        next_token = next_token
            .checked_add(tokens)
            .ok_or_else(|| "packed causal attention token range overflows".to_owned())?;
    }
    if next_token != total_tokens {
        return Err("packed causal attention token ranges do not cover the work shape".to_owned());
    }
    Ok(())
}

// This provider owns the logical row tail. Preserve all actual control words
// and addresses, including any scale addresses, and equalize only the complete
// live prefix across this node's current participants. No stride, slot gap or
// physical capacity is changed; consumers still read their actual counts.
fn prepare_causal_program_binding_writes(
    strategy: ProgramBindingUploadStrategy,
    writes: &mut [super::CudaProgramBindingWrite],
    logical_row_bytes: u64,
) -> Result<(), String> {
    match strategy {
        ProgramBindingUploadStrategy::Sparse | ProgramBindingUploadStrategy::CompactScatter => {
            Ok(())
        }
        ProgramBindingUploadStrategy::UniformLivePrefix => {
            super::CudaProgramBindingWrite::uniform_live_prefix(writes, logical_row_bytes)
                .map_err(|error| error.to_string())
        }
    }
}

fn encode_reusable_attention_bindings(
    invocation: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    semantics: CausalAttentionSemantics,
    precision: CausalPrecision,
    grouping: CausalDecodeAttentionGrouping,
    execution_context_limit: Option<usize>,
    qsa_prefill: bool,
    program_binding_upload_strategy: ProgramBindingUploadStrategy,
    operation_id: &str,
) -> Result<EncodedReusableExecutionBindings<CudaDeviceCommand>, String> {
    if invocation.participants().is_empty() || invocation.operation().id.as_str() != operation_id {
        return Err("CUDA causal attention received another or empty operation".to_owned());
    }
    let program_binding = invocation.program_binding().cloned().ok_or_else(|| {
        "CUDA causal direct execution requires a compiled program binding".to_owned()
    })?;
    let shape = CausalAttentionShape::from_attributes_for_execution(
        invocation.participants()[0].attributes(),
        semantics,
        grouping,
        execution_context_limit,
        qsa_prefill,
    )?;
    let total_tokens = invocation.work_shape().immediate_tokens();
    let participant_count = u32::try_from(invocation.participants().len())
        .map_err(|_| "CUDA causal attention participant count exceeds u32".to_owned())?;
    let binding_layout = BindingLayout::new(shape, invocation.participants().len())?;
    let token_ranges = invocation.participant_token_ranges();
    if token_ranges.len() != invocation.participants().len() {
        return Err("CUDA causal attention participant ranges are incomplete".to_owned());
    }
    let destination = super::shared_binding_region(&invocation, binding_layout.required_bytes)?;
    let kv_layout = shape.kv_layout()?;
    let maximum_pages = shape.maximum_pages()?;
    let maximum_table_entries = shape.table_entries(shape.maximum_context_tokens)?;
    let mut writes = Vec::with_capacity(invocation.participants().len());
    let mut fence_dependencies = Vec::new();

    // Static weights, scratch, kernel selection, and replay topology are
    // sealed into the exact program identity. Only the current KV page table
    // and sequence frontier belong on this hot path.
    for (participant_index, (participant, token_range)) in invocation
        .participants()
        .iter()
        .zip(token_ranges)
        .enumerate()
    {
        let tokens = token_range.immediate_tokens();
        let source = token_range.source_token_range();
        let packed_range = token_range.immediate_token_range();
        if source.end > token_range.full_input_tokens()
            || token_range.full_input_tokens() > shape.maximum_context_tokens
        {
            return Err("causal attention token range exceeds its admitted context".to_owned());
        }
        let state = binding(
            participant.bindings(),
            ResolvedValueRole::Input,
            semantics.kv_port(),
        )?;
        let pages = paged_state_regions(
            participant,
            state,
            shape.physical_state_bytes_for_source_frontier(
                source.end,
                token_range.full_input_tokens(),
            )?,
            shape.kv_element_type_for(precision),
        )?;
        let scale_pages = scale_state_regions(participant, shape, source.end)?;
        let page_count = u64::try_from(pages.len())
            .map_err(|_| "causal attention page count exceeds u64".to_owned())?;
        if page_count > maximum_pages {
            return Err("causal attention page table exceeds its admitted maximum".to_owned());
        }
        let table_entries = shape.table_entries(source.end)?;
        if table_entries > maximum_table_entries {
            return Err("causal attention address table exceeds its admitted maximum".to_owned());
        }
        let payload = binding_payload(
            kv_layout,
            checked_i32(table_entries, "causal attention address-table entry count")?,
            checked_i32(source.start, "causal attention source position")?,
            checked_i32(tokens, "causal attention participant token count")?,
            checked_i32(source.end, "causal attention sequence token count")?,
            checked_i32(packed_range.start, "causal attention packed token start")?,
            &pages,
            &scale_pages,
        )?;
        writes.push(
            super::CudaProgramBindingWrite::new(
                binding_layout.binding_offset(participant_index)?,
                payload,
            )
            .map_err(|error| error.to_string())?,
        );
        fence_dependencies.extend(pages);
        fence_dependencies.extend(scale_pages);
    }

    prepare_causal_program_binding_writes(
        program_binding_upload_strategy,
        &mut writes,
        binding_layout.slot_bytes,
    )?;
    let numerical_status = shape.int8_kv.then(|| {
        (
            destination.clone(),
            (0..invocation.participants().len())
                .map(|index| {
                    binding_layout
                        .binding_offset(index)
                        .map(|offset| offset + BINDING_NUMERICAL_STATUS_OFFSET)
                })
                .collect::<Result<Vec<_>, _>>(),
        )
    });
    let binding_command = CudaDeviceCommand::program_binding_patch(
        "vnext_causal_paged_attention_bindings",
        program_binding,
        destination,
        writes,
        fence_dependencies,
    )
    .and_then(|command| {
        if let Some((source, offsets)) = numerical_status {
            return command.with_numerical_status(
                source,
                offsets.map_err(CudaDeviceRuntimeError::contract)?,
                INT8_NUMERICAL_FAILURE_MASK,
                true,
            );
        }
        Ok(command)
    })
    .and_then(|command| {
        command.with_work_attribution(
            DeviceBatchingForm::ParticipantLoop,
            participant_count,
            total_tokens,
            0,
            u64::from(participant_count),
        )
    })
    .map_err(|error| error.to_string())?;
    Ok(EncodedReusableExecutionBindings::empty().with_program_binding(binding_command))
}

fn enqueue_bindings(
    stream: &CudaStream,
    layout: BindingLayout,
    bindings: &[CausalAttentionBinding],
    regions: &[CudaBufferRegion],
    host_storage: &[Box<[u8]>],
) -> Result<(), CudaDeviceRuntimeError> {
    let binding_workspace = &regions[0];
    if binding_workspace.length_bytes() < layout.required_bytes {
        return Err(CudaDeviceRuntimeError::contract(
            "causal attention binding workspace is smaller than its admitted estimate",
        ));
    }
    for binding in bindings {
        let page_region_end = binding
            .first_page_region
            .checked_add(binding.page_count)
            .ok_or_else(|| {
                CudaDeviceRuntimeError::contract("causal attention page region range overflows")
            })?;
        if regions
            .get(binding.first_page_region..page_region_end)
            .is_none_or(|pages| {
                pages.iter().enumerate().any(|(index, page)| {
                    page.length_bytes() != VNEXT_KV_PAGE_BYTES
                        || page.element_type()
                            != if index < binding.payload_page_count {
                                binding.payload_element_type
                            } else {
                                ElementType::F32
                            }
                })
            })
        {
            return Err(CudaDeviceRuntimeError::contract(
                "causal attention page regions changed after encoding",
            ));
        }
        let payload = host_storage.get(binding.host_binding).ok_or_else(|| {
            CudaDeviceRuntimeError::contract("causal attention binding payload is missing")
        })?;
        if payload.len() as u64 > layout.slot_bytes {
            return Err(CudaDeviceRuntimeError::contract(
                "causal attention binding payload exceeds its admitted slot",
            ));
        }
        let destination = scratch_pointer(binding_workspace.device_ptr(), binding.binding_offset)?;
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                destination,
                payload.as_ref(),
                stream.cu_stream(),
            )
        }
        .map_err(|error| {
            CudaDeviceRuntimeError::driver("causal attention binding upload", error)
        })?;
    }
    Ok(())
}

#[cfg(feature = "vllm-marlin")]
fn marlin_workspace_for_invocation<'a>(
    projection: CausalProjection,
    stream: &'a CudaStream,
    scratch: &'a CudaBufferRegion,
    layout: ScratchLayout,
) -> Result<Option<super::MarlinInvocationWorkspace<'a>>, CudaDeviceRuntimeError> {
    match projection {
        CausalProjection::MarlinFp8 { runtime } | CausalProjection::MarlinInt4 { runtime } => {
            let offset = layout.projection_workspace.ok_or_else(|| {
                CudaDeviceRuntimeError::contract("causal attention lacks its Marlin workspace")
            })?;
            runtime
                .invocation_workspace(stream, scratch, offset)
                .map(Some)
        }
        _ => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
fn enqueue_packed_attention(
    row_parts: &super::ProjectionRows,
    stream: &CudaStream,
    blas: &CudaBlas,
    functions: &CausalAttentionFunctions,
    projection: CausalProjection,
    logical: CausalAttentionShape,
    cuda: CudaCausalAttentionShape,
    layout: ScratchLayout,
    binding_layout: BindingLayout,
    shared: &SharedRegions,
    q8act: Option<&PreparedAttentionProjections>,
    packed: PackedCausalAttentionLaunch,
    batch_decode: Option<&batch_decode::PreparedBatchDecode>,
    explicit_decode: Option<&explicit_decode::PreparedExplicitDecode>,
    launches: &[CausalAttentionLaunch],
    regions: &[CudaBufferRegion],
) -> Result<(), CudaDeviceRuntimeError> {
    let scratch = &regions[shared.scratch];
    #[cfg(feature = "vllm-marlin")]
    let marlin_workspace = marlin_workspace_for_invocation(projection, stream, scratch, layout)?;
    if scratch.length_bytes() < layout.required_bytes {
        return Err(CudaDeviceRuntimeError::contract(
            "packed causal attention scratch is smaller than its admitted estimate",
        ));
    }
    let scratch_base = scratch.device_ptr();
    let binding = &regions[shared.binding];
    let input = regions[packed.input_region].device_ptr();
    let output = regions[packed.output_region].device_ptr();
    let normalized = scratch_pointer(scratch_base, layout.normalized)?;
    let query_raw = scratch_pointer(scratch_base, layout.query_raw)?;
    let key_raw = scratch_pointer(scratch_base, layout.key_raw)?;
    let value_raw = scratch_pointer(scratch_base, layout.value_raw)?;
    let context = scratch_pointer(scratch_base, layout.context)?;
    let projected = scratch_pointer(scratch_base, layout.projected)?;

    let qkv_input = if let Some(norm) = shared.input_norm {
        launch_rms_norm(
            stream,
            &functions.rms_norm,
            input,
            regions[norm].device_ptr(),
            normalized,
            packed.tokens,
            cuda.hidden_size,
            cuda.epsilon,
        )?;
        normalized
    } else if logical.mxfp8 {
        prepare_mxfp8(
            stream,
            functions,
            layout,
            scratch_base,
            input,
            normalized,
            packed.tokens_i32,
            cuda.hidden_size,
            &projection.compact()[..3],
        )?
    } else {
        input
    };
    launch_causal_qkv(
        row_parts,
        stream,
        blas,
        functions,
        projection,
        shared,
        q8act,
        qkv_input,
        [query_raw, key_raw, value_raw],
        scratch,
        #[cfg(feature = "vllm-marlin")]
        marlin_workspace.as_ref(),
        layout,
        regions,
        packed.tokens_i32,
        cuda,
    )?;

    // Decode runs share preparation, attention and gating. Packed kernels read
    // the absolute token row from each participant's binding control[4].
    // Prompt rows keep their own kernel and rotary/cache ownership.
    let mut remaining = launches;
    while let Some(first) = remaining.first() {
        let count = if !packed.group_mixed_qsa_decode {
            remaining.len()
        } else if first.path == CausalAttentionKernelPath::QsaDecode256 {
            remaining
                .iter()
                .take_while(|row| row.path == first.path)
                .count()
        } else {
            1
        };
        let (launches, tail) = remaining.split_at(count);
        remaining = tail;
        if let Some(batch_decode) = batch_decode {
            batch_decode.enqueue(
                stream,
                functions,
                launches,
                binding.device_ptr(),
                binding_layout,
                cuda,
                layout,
                scratch_base,
                regions[shared.query_norm].device_ptr(),
                regions[shared.key_norm].device_ptr(),
                logical.output_gate,
            )?;
        } else if let Some(batch) = explicit_decode {
            batch.enqueue(
                stream,
                functions,
                launches,
                binding.device_ptr(),
                cuda,
                layout,
                scratch_base,
                regions[shared.query_norm].device_ptr(),
                regions[shared.key_norm].device_ptr(),
                regions,
                logical.output_gate,
            )?;
        } else if let Some(packed_fallback) = packed_fallback_launch(launches, binding_layout)
            .map_err(CudaDeviceRuntimeError::contract)?
            .filter(|_| packed.parallel_attention)
        {
            let launch = launches[0];
            let control = scratch_pointer(binding.device_ptr(), launch.binding_offset)?;
            let page_table = control.checked_add(BINDING_CONTROL_BYTES).ok_or_else(|| {
                CudaDeviceRuntimeError::contract(
                    "packed causal attention page-table pointer overflows",
                )
            })?;
            if launch.rotary.is_some() && packed.shared_rotary.is_none() {
                // Independent offset buffers are sliced for each participant. Q/K
                // rotation remains local; the attention below still consumes one batch.
                for &row in launches {
                    let local_control = scratch_pointer(binding.device_ptr(), row.binding_offset)?;
                    launch_prepare_with_rope(
                        stream,
                        &functions.prepare,
                        scratch_pointer(scratch_base, row.packed_query_raw)?,
                        scratch_pointer(scratch_base, row.packed_key_raw)?,
                        scratch_pointer(scratch_base, row.packed_value_raw)?,
                        regions[shared.query_norm].device_ptr(),
                        regions[shared.key_norm].device_ptr(),
                        scratch_pointer(scratch_base, row.packed_query)?,
                        local_control,
                        scratch_pointer(local_control, BINDING_CONTROL_BYTES)?,
                        row,
                        cuda,
                        i32::from(row.path.uses_vllm_layout()),
                        None,
                        row.rotary.map(|r| r.pointers(regions)),
                    )?;
                }
            } else {
                launch_prepare_with_rope(
                    stream,
                    &functions.prepare,
                    query_raw,
                    key_raw,
                    value_raw,
                    regions[shared.query_norm].device_ptr(),
                    regions[shared.key_norm].device_ptr(),
                    scratch_pointer(scratch_base, layout.query)?,
                    control,
                    page_table,
                    launch,
                    cuda,
                    i32::from(packed_fallback.path.uses_vllm_layout()),
                    Some(packed_fallback.prepare_geometry()),
                    packed.shared_rotary.map(|r| r.pointers(regions)),
                )?;
            }
            if packed_fallback.path == CausalAttentionKernelPath::QsaDecode256 {
                launch_qsa_decode_256(
                    stream,
                    functions,
                    scratch_pointer(scratch_base, layout.query)?,
                    control,
                    page_table,
                    context,
                    cuda,
                    logical.qsa_decode_capacity(),
                    packed_fallback.participant_grid,
                    packed_fallback.binding_slot_bytes,
                )?;
                if logical.output_gate {
                    launch_attention_gate(
                        stream,
                        &functions.attention_gate,
                        scratch_pointer(scratch_base, launch.packed_context)?,
                        scratch_pointer(scratch_base, launch.packed_query_raw)?,
                        packed_fallback.packed_token_grid,
                        cuda,
                    )?;
                }
            } else {
                launch_fallback_attention(
                    stream,
                    functions,
                    scratch_pointer(scratch_base, layout.query)?,
                    query_raw,
                    control,
                    page_table,
                    context,
                    launch,
                    cuda,
                    i32::from(packed_fallback.path.uses_vllm_layout()),
                    Some(packed_fallback),
                )?;
                if logical.output_gate {
                    for launch in launches {
                        launch_attention_gate(
                            stream,
                            &functions.attention_gate,
                            scratch_pointer(scratch_base, launch.packed_context)?,
                            scratch_pointer(scratch_base, launch.packed_query_raw)?,
                            launch.tokens,
                            cuda,
                        )?;
                    }
                }
            }
        } else {
            for launch in launches {
                let control = scratch_pointer(binding.device_ptr(), launch.binding_offset)?;
                let page_table = control.checked_add(BINDING_CONTROL_BYTES).ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(
                        "packed causal attention page-table pointer overflows",
                    )
                })?;
                let participant_query_raw = scratch_pointer(scratch_base, launch.packed_query_raw)?;
                let participant_key_raw = scratch_pointer(scratch_base, launch.packed_key_raw)?;
                let participant_value_raw = scratch_pointer(scratch_base, launch.packed_value_raw)?;
                let participant_query = scratch_pointer(scratch_base, launch.packed_query)?;
                let participant_context = scratch_pointer(scratch_base, launch.packed_context)?;

                launch_prepare_with_rope(
                    stream,
                    &functions.prepare,
                    participant_query_raw,
                    participant_key_raw,
                    participant_value_raw,
                    regions[shared.query_norm].device_ptr(),
                    regions[shared.key_norm].device_ptr(),
                    participant_query,
                    control,
                    page_table,
                    *launch,
                    cuda,
                    i32::from(launch.path.uses_vllm_layout()),
                    None,
                    launch.rotary.map(|table| table.pointers(regions)),
                )?;
                launch_selected_attention(
                    stream,
                    functions,
                    participant_query,
                    participant_query_raw,
                    control,
                    page_table,
                    participant_context,
                    *launch,
                    cuda,
                    layout,
                    scratch_base,
                    regions,
                )?;
                if logical.output_gate {
                    launch_attention_gate(
                        stream,
                        &functions.attention_gate,
                        participant_context,
                        participant_query_raw,
                        launch.tokens,
                        cuda,
                    )?;
                }
            }
        }
    }

    if logical.mxfp8 {
        prepare_mxfp8(
            stream,
            functions,
            layout,
            scratch_base,
            context,
            context,
            packed.tokens_i32,
            cuda.query_features,
            &projection.compact()[3..],
        )?;
    }
    launch_causal_projection(
        row_parts,
        stream,
        blas,
        projection,
        &shared.output_weight,
        functions,
        context,
        if logical.qsa { output } else { projected },
        scratch,
        #[cfg(feature = "vllm-marlin")]
        marlin_workspace.as_ref(),
        layout,
        regions,
        packed.tokens_i32,
        cuda.hidden_size,
        cuda.query_features,
        "packed causal attention output GEMM",
        q8act.map(|plan| (plan, ProjectionRole::CausalOutput, None)),
        functions.q8act.as_ref(),
    )?;
    if logical.qsa {
        return Ok(());
    }
    let residual_branch = if logical.post_attention_norm {
        let norm_region = shared.post_attention_norm.ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "packed Gemma4 causal attention lacks post-attention RMSNorm weight",
            )
        })?;
        launch_rms_norm(
            stream,
            &functions.rms_norm,
            projected,
            regions[norm_region].device_ptr(),
            normalized,
            packed.tokens,
            cuda.hidden_size,
            cuda.epsilon,
        )?;
        normalized
    } else {
        projected
    };
    let elements = packed
        .tokens
        .checked_mul(logical.hidden_size)
        .ok_or_else(|| CudaDeviceRuntimeError::contract("packed causal residual size overflows"))?;
    launch_residual(
        stream,
        &functions.residual_add,
        functions.residual_add_inplace.as_ref(),
        input,
        residual_branch,
        output,
        elements,
    )
}

#[allow(clippy::too_many_arguments)]
fn enqueue_attention(
    stream: &CudaStream,
    blas: &CudaBlas,
    functions: &CausalAttentionFunctions,
    projection: CausalProjection,
    logical: CausalAttentionShape,
    cuda: CudaCausalAttentionShape,
    layout: ScratchLayout,
    shared: &SharedRegions,
    q8act: Option<&PreparedAttentionProjections>,
    launch: CausalAttentionLaunch,
    regions: &[CudaBufferRegion],
) -> Result<(), CudaDeviceRuntimeError> {
    let scratch = &regions[shared.scratch];
    #[cfg(feature = "vllm-marlin")]
    let marlin_workspace = marlin_workspace_for_invocation(projection, stream, scratch, layout)?;
    if scratch.length_bytes() < layout.required_bytes {
        return Err(CudaDeviceRuntimeError::contract(
            "causal attention scratch is smaller than its admitted estimate",
        ));
    }
    let scratch_base = scratch.device_ptr();
    let binding = &regions[shared.binding];
    let control = scratch_pointer(binding.device_ptr(), launch.binding_offset)?;
    let page_table = control.checked_add(BINDING_CONTROL_BYTES).ok_or_else(|| {
        CudaDeviceRuntimeError::contract("causal attention page-table pointer overflows")
    })?;

    let input = regions[launch.input_region].device_ptr();
    let output = regions[launch.output_region].device_ptr();
    let normalized = scratch_pointer(scratch_base, layout.normalized)?;
    let query_raw = scratch_pointer(scratch_base, layout.query_raw)?;
    let key_raw = scratch_pointer(scratch_base, layout.key_raw)?;
    let value_raw = scratch_pointer(scratch_base, layout.value_raw)?;
    let query = scratch_pointer(scratch_base, layout.query)?;
    let context = scratch_pointer(scratch_base, layout.context)?;
    let projected = scratch_pointer(scratch_base, layout.projected)?;

    let qkv_input = if let Some(norm) = shared.input_norm {
        launch_rms_norm(
            stream,
            &functions.rms_norm,
            input,
            regions[norm].device_ptr(),
            normalized,
            launch.tokens,
            cuda.hidden_size,
            cuda.epsilon,
        )?;
        normalized
    } else if logical.mxfp8 {
        prepare_mxfp8(
            stream,
            functions,
            layout,
            scratch_base,
            input,
            normalized,
            launch.tokens_i32,
            cuda.hidden_size,
            &projection.compact()[..3],
        )?
    } else {
        input
    };
    let individual = super::ProjectionRows::default();
    launch_causal_qkv(
        &individual,
        stream,
        blas,
        functions,
        projection,
        shared,
        q8act,
        qkv_input,
        [query_raw, key_raw, value_raw],
        scratch,
        #[cfg(feature = "vllm-marlin")]
        marlin_workspace.as_ref(),
        layout,
        regions,
        launch.tokens_i32,
        cuda,
    )?;
    launch_prepare_with_rope(
        stream,
        &functions.prepare,
        query_raw,
        key_raw,
        value_raw,
        regions[shared.query_norm].device_ptr(),
        regions[shared.key_norm].device_ptr(),
        query,
        control,
        page_table,
        launch,
        cuda,
        i32::from(launch.path.uses_vllm_layout()),
        None,
        launch.rotary.map(|table| table.pointers(regions)),
    )?;
    launch_selected_attention(
        stream,
        functions,
        query,
        query_raw,
        control,
        page_table,
        context,
        launch,
        cuda,
        layout,
        scratch_base,
        regions,
    )?;
    if logical.output_gate {
        launch_attention_gate(
            stream,
            &functions.attention_gate,
            context,
            query_raw,
            launch.tokens,
            cuda,
        )?;
    }
    if logical.mxfp8 {
        prepare_mxfp8(
            stream,
            functions,
            layout,
            scratch_base,
            context,
            context,
            launch.tokens_i32,
            cuda.query_features,
            &projection.compact()[3..],
        )?;
    }
    launch_causal_projection(
        &individual,
        stream,
        blas,
        projection,
        &shared.output_weight,
        functions,
        context,
        if logical.qsa { output } else { projected },
        scratch,
        #[cfg(feature = "vllm-marlin")]
        marlin_workspace.as_ref(),
        layout,
        regions,
        launch.tokens_i32,
        cuda.hidden_size,
        cuda.query_features,
        "causal attention output GEMM",
        q8act.map(|plan| (plan, ProjectionRole::CausalOutput, None)),
        functions.q8act.as_ref(),
    )?;
    if logical.qsa {
        return Ok(());
    }
    let residual_branch = if logical.post_attention_norm {
        let norm_region = shared.post_attention_norm.ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "Gemma4 causal attention lacks post-attention RMSNorm weight",
            )
        })?;
        launch_rms_norm(
            stream,
            &functions.rms_norm,
            projected,
            regions[norm_region].device_ptr(),
            normalized,
            launch.tokens,
            cuda.hidden_size,
            cuda.epsilon,
        )?;
        normalized
    } else {
        projected
    };
    let elements = launch
        .tokens
        .checked_mul(logical.hidden_size)
        .ok_or_else(|| CudaDeviceRuntimeError::contract("causal residual size overflows"))?;
    launch_residual(
        stream,
        &functions.residual_add,
        functions.residual_add_inplace.as_ref(),
        input,
        residual_branch,
        output,
        elements,
    )
}

/// Keep an independently rounded BF16 copy for any fallback projection. The
/// compact and dense representations are both derived from the original input.
#[allow(clippy::too_many_arguments)]
fn prepare_mxfp8(
    stream: &CudaStream,
    functions: &CausalAttentionFunctions,
    layout: ScratchLayout,
    scratch: u64,
    input: u64,
    rounded: u64,
    rows: i32,
    width: i32,
    compact: &[bool],
) -> Result<u64, CudaDeviceRuntimeError> {
    let mx = functions
        .mxfp8
        .as_ref()
        .ok_or_else(|| CudaDeviceRuntimeError::contract("QSA has no MXFP8 activation kernel"))?;
    if compact.contains(&true) {
        mx.pack(
            stream,
            input,
            layout.mxfp8_pointers(scratch, rows, width)?,
            rows,
            width,
        )?;
    }
    if compact.contains(&false) {
        mx.round(stream, input, rounded, rows, width)?;
        return Ok(rounded);
    }
    Ok(input)
}

#[allow(clippy::too_many_arguments)]
fn launch_causal_qkv(
    row_parts: &super::ProjectionRows,
    stream: &CudaStream,
    blas: &CudaBlas,
    functions: &CausalAttentionFunctions,
    projection: CausalProjection,
    shared: &SharedRegions,
    q8act: Option<&PreparedAttentionProjections>,
    input: u64,
    outputs: [u64; 3],
    scratch: &CudaBufferRegion,
    #[cfg(feature = "vllm-marlin")] marlin_workspace: Option<&super::MarlinInvocationWorkspace<'_>>,
    layout: ScratchLayout,
    regions: &[CudaBufferRegion],
    rows: i32,
    cuda: CudaCausalAttentionShape,
) -> Result<(), CudaDeviceRuntimeError> {
    let consume = |packed: Option<&PackedActivation>| {
        for (index, (role, weight, width, label)) in [
            (
                ProjectionRole::CausalQuery,
                &shared.query_weight,
                cuda.query_projection_features,
                "causal attention Q GEMM",
            ),
            (
                ProjectionRole::CausalKey,
                &shared.key_weight,
                cuda.kv_features,
                "causal attention K GEMM",
            ),
            (
                ProjectionRole::CausalValue,
                &shared.value_weight,
                cuda.kv_features,
                "causal attention V GEMM",
            ),
        ]
        .into_iter()
        .enumerate()
        {
            launch_causal_projection(
                row_parts,
                stream,
                blas,
                projection,
                weight,
                functions,
                input,
                outputs[index],
                scratch,
                #[cfg(feature = "vllm-marlin")]
                marlin_workspace,
                layout,
                regions,
                rows,
                width,
                cuda.hidden_size,
                label,
                q8act.map(|plan| (plan, role, packed)),
                functions.q8act.as_ref(),
            )?;
        }
        Ok(())
    };
    if let Some(plan) = q8act.filter(|p| !p.is_upstream_for_rows(rows as u32)) {
        let kernels = functions
            .q8act
            .as_ref()
            .ok_or_else(|| CudaDeviceRuntimeError::contract("Q8act QKV plan has no kernels"))?;
        let rows = u32::try_from(rows)
            .map_err(|_| CudaDeviceRuntimeError::contract("invalid QKV rows"))?;
        let k = u32::try_from(cuda.hidden_size)
            .map_err(|_| CudaDeviceRuntimeError::contract("invalid QKV K"))?;
        let required = plan
            .needs_pack(&[
                ProjectionRole::CausalQuery,
                ProjectionRole::CausalKey,
                ProjectionRole::CausalValue,
            ])
            .map_err(CudaDeviceRuntimeError::contract)?;
        let (workspace, bytes) = plan.workspace(scratch, layout.required_bytes, u64::from(rows))?;
        kernels.with_packed_input(stream, required, input, rows, k, workspace, bytes, consume)
    } else {
        consume(None)
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_causal_projection(
    row_parts: &super::ProjectionRows,
    stream: &CudaStream,
    blas: &CudaBlas,
    projection: CausalProjection,
    weight: &SharedProjectionWeight,
    functions: &CausalAttentionFunctions,
    input: u64,
    output: u64,
    scratch: &CudaBufferRegion,
    #[cfg(feature = "vllm-marlin")] marlin_workspace: Option<&super::MarlinInvocationWorkspace<'_>>,
    layout: ScratchLayout,
    regions: &[CudaBufferRegion],
    rows: i32,
    output_features: i32,
    input_features: i32,
    operation: &'static str,
    q8act: Option<(
        &PreparedAttentionProjections,
        ProjectionRole,
        Option<&PackedActivation>,
    )>,
    q8_kernels: Option<&Q8ActKernels>,
) -> Result<(), CudaDeviceRuntimeError> {
    let native = &functions.native;
    if let Some((plan, role, packed)) = q8act {
        if plan.is_upstream_for_rows(rows as u32)
            && matches!(weight, SharedProjectionWeight::Native(_))
        {
            return plan.launch_upstream(
                native,
                stream,
                role,
                input,
                output,
                u32::try_from(rows).map_err(|_| {
                    CudaDeviceRuntimeError::contract("invalid upstream causal rows")
                })?,
                u32::try_from(output_features).map_err(|_| {
                    CudaDeviceRuntimeError::contract("invalid upstream causal stride")
                })?,
                scratch,
                layout.required_bytes,
                layout
                    .transform_workspace
                    .map(|offset| scratch_pointer(scratch.device_ptr(), offset))
                    .transpose()?
                    .unwrap_or(0),
            );
        }
        let retained = plan
            .projection(role)
            .map_err(CudaDeviceRuntimeError::contract)?;
        if let SharedProjectionWeight::Native(matrix) = weight {
            let kernels = q8_kernels.ok_or_else(|| {
                CudaDeviceRuntimeError::contract("retained causal Q8act plan has no implementation")
            })?;
            let rows = u32::try_from(rows)
                .map_err(|_| CudaDeviceRuntimeError::contract("invalid causal projection rows"))?;
            let stride = u32::try_from(output_features)
                .map_err(|_| CudaDeviceRuntimeError::contract("invalid causal projection width"))?;
            let pointers = regions
                [matrix.first_region..matrix.first_region + weights::region_count(&matrix.parts)]
                .iter()
                .map(CudaBufferRegion::device_ptr)
                .collect::<Vec<_>>();
            let transform = layout
                .transform_workspace
                .map(|offset| scratch_pointer(scratch.device_ptr(), offset))
                .transpose()?
                .unwrap_or(0);
            return if let Some(packed) = packed {
                kernels.launch_with_packed(
                    native,
                    stream,
                    retained,
                    &matrix.parts,
                    &pointers,
                    input,
                    output,
                    rows,
                    stride,
                    Some(packed),
                    transform,
                )
            } else {
                let (workspace, bytes) =
                    plan.workspace(scratch, layout.required_bytes, u64::from(rows))?;
                kernels.launch(
                    native,
                    stream,
                    retained,
                    &matrix.parts,
                    &pointers,
                    input,
                    output,
                    rows,
                    stride,
                    workspace,
                    bytes,
                    transform,
                )
            };
        }
        if retained.has_staged_leaf() {
            return Err(CudaDeviceRuntimeError::contract(
                "staged causal leaf has no native physical projection",
            ));
        }
    }
    match *weight {
        SharedProjectionWeight::Mxfp8 { values, scales } => {
            let packed = layout.mxfp8_pointers(scratch.device_ptr(), rows, input_features)?;
            functions
                .mxfp8
                .as_ref()
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract("native QSA weight has no MXFP8 projector")
                })?
                .project_packed(
                    stream,
                    [regions[values].device_ptr(), regions[scales].device_ptr()],
                    packed,
                    output,
                    [rows, output_features, input_features],
                    output_features,
                )
        }
        SharedProjectionWeight::Native(ref matrix) => native_matrix::launch(
            stream,
            native,
            &matrix.parts,
            &regions
                [matrix.first_region..matrix.first_region + weights::region_count(&matrix.parts)],
            input,
            output,
            rows,
            output_features,
            input_features,
            layout
                .transform_workspace
                .map(|offset| scratch_pointer(scratch.device_ptr(), offset))
                .transpose()?
                .unwrap_or(0),
        ),
        SharedProjectionWeight::F16 { region } => row_parts.launch(
            stream,
            blas,
            input,
            regions[region].device_ptr(),
            output,
            rows,
            output_features,
            input_features,
            operation,
        ),
        SharedProjectionWeight::Bf16 { region } => launch_gemm_bf16(
            blas,
            input,
            regions[region].device_ptr(),
            output,
            rows,
            output_features,
            input_features,
            operation,
        ),
        #[cfg(feature = "vllm-marlin")]
        SharedProjectionWeight::Marlin {
            packed_region,
            scales_region,
            zero_points_region,
            group_size,
            weight_type,
        } => {
            let runtime = match (projection, weight_type) {
                (CausalProjection::MarlinFp8 { runtime }, MarlinF16WeightType::E4M3Fn)
                | (CausalProjection::MarlinInt4 { runtime }, MarlinF16WeightType::U4)
                | (CausalProjection::MarlinInt4 { runtime }, MarlinF16WeightType::U4B8) => runtime,
                _ => {
                    return Err(CudaDeviceRuntimeError::contract(format!(
                        "{operation} Marlin weight type differs from its admitted projection ABI"
                    )))
                }
            };
            let workspace_offset = layout.projection_workspace.ok_or_else(|| {
                CudaDeviceRuntimeError::contract(format!(
                    "{operation} lacks its admitted Marlin lock workspace"
                ))
            })?;
            let workspace_bytes = runtime
                .workspace_bytes()
                .map_err(CudaDeviceRuntimeError::contract)?;
            let workspace_end = workspace_offset
                .checked_add(workspace_bytes)
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(format!(
                        "{operation} Marlin workspace range overflows"
                    ))
                })?;
            if workspace_end > scratch.length_bytes() {
                return Err(CudaDeviceRuntimeError::contract(format!(
                    "{operation} Marlin workspace exceeds causal-attention scratch"
                )));
            }
            marlin_workspace
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract("missing invocation Marlin workspace")
                })?
                .launch(
                    weight_type,
                    input,
                    regions[packed_region].device_ptr(),
                    regions[scales_region].device_ptr(),
                    zero_points_region.map(|region| regions[region].device_ptr()),
                    output,
                    rows,
                    output_features,
                    input_features,
                    group_size,
                    operation,
                )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_prepare(
    stream: &CudaStream,
    function: &CudaFunction,
    query_raw: u64,
    key_raw: u64,
    value_raw: u64,
    query_norm: u64,
    key_norm: u64,
    query: u64,
    control: u64,
    page_table: u64,
    launch: CausalAttentionLaunch,
    shape: CudaCausalAttentionShape,
    kv_layout: i32,
    packed: Option<PackedPrepareLaunch>,
) -> Result<(), CudaDeviceRuntimeError> {
    launch_prepare_with_rope(
        stream, function, query_raw, key_raw, value_raw, query_norm, key_norm, query, control,
        page_table, launch, shape, kv_layout, packed, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_prepare_with_rope(
    stream: &CudaStream,
    function: &CudaFunction,
    query_raw: u64,
    key_raw: u64,
    value_raw: u64,
    query_norm: u64,
    key_norm: u64,
    query: u64,
    control: u64,
    page_table: u64,
    launch: CausalAttentionLaunch,
    shape: CudaCausalAttentionShape,
    kv_layout: i32,
    packed: Option<PackedPrepareLaunch>,
    rotary: Option<RotarySource<u64>>,
) -> Result<(), CudaDeviceRuntimeError> {
    let page_elements = checked_i32_runtime(
        VNEXT_KV_PAGE_BYTES
            / if shape.int8_kv {
                ElementType::I8
            } else {
                ElementType::F16
            }
            .size_bytes(),
        "causal page elements",
    )?;
    let query_head_stride = shape
        .head_dim
        .checked_mul(if shape.output_gate != 0 { 2 } else { 1 })
        .ok_or_else(|| CudaDeviceRuntimeError::contract("causal query head stride overflows"))?;
    let combined_heads = shape
        .key_value_heads
        .checked_mul(2)
        .and_then(|heads| heads.checked_add(shape.query_heads))
        .ok_or_else(|| CudaDeviceRuntimeError::contract("causal prepare head count overflows"))?;
    let mut builder = stream.launch_builder(function);
    let pointers = [
        query_raw, key_raw, value_raw, query_norm, key_norm, query, control, page_table,
    ];
    for pointer in &pointers {
        builder.arg(pointer);
    }
    let dimensions = [
        page_elements,
        kv_layout,
        shape.query_heads,
        shape.key_value_heads,
        shape.head_dim,
        shape.rope_dim,
        shape.rope_frequency_denominator,
        shape.rope_pair_offset,
        shape.query_projection_features,
        query_head_stride,
        shape.kv_features,
    ];
    for dimension in &dimensions {
        builder.arg(dimension);
    }
    builder.arg(&shape.epsilon);
    builder.arg(&shape.rope_theta);
    builder.arg(&shape.rope_interleaved);
    builder.arg(&shape.value_rms_norm);
    let binding_slot_bytes = packed.map_or(0, |packed| packed.binding_slot_bytes);
    builder.arg(&binding_slot_bytes);
    let ([explicit_cos, explicit_sin], offsets, height_pairs, width_pairs) = match rotary {
        Some(RotarySource::Tables(tables)) => (tables, 0, 0, 0),
        Some(RotarySource::ThreeAxis {
            offsets,
            height,
            width,
        }) => ([0, 0], offsets, height, width),
        None => ([0, 0], 0, 0, 0),
    };
    if !shape.int8_kv {
        builder.arg(&explicit_cos);
        builder.arg(&explicit_sin);
        builder.arg(&shape.qsa);
        if matches!(rotary, Some(RotarySource::ThreeAxis { .. })) {
            builder.arg(&offsets).arg(&height_pairs).arg(&width_pairs);
        }
    }
    let token_grid = packed.map_or(launch.tokens, |packed| packed.token_grid);
    let participant_grid = packed.map_or(1, |packed| packed.participant_grid);
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (
                checked_u32_runtime(token_grid, "causal prepare token grid")?,
                u32::try_from(combined_heads).map_err(|_| {
                    CudaDeviceRuntimeError::contract("causal prepare head grid exceeds u32")
                })?,
                participant_grid,
            ),
            block_dim: (WARP_THREADS, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map(|_| ())
    .map_err(|error| CudaDeviceRuntimeError::driver("causal attention prepare launch", error))
}

#[allow(clippy::too_many_arguments)]
fn launch_selected_attention(
    stream: &CudaStream,
    functions: &CausalAttentionFunctions,
    query: u64,
    query_raw: u64,
    control: u64,
    page_table: u64,
    output: u64,
    launch: CausalAttentionLaunch,
    shape: CudaCausalAttentionShape,
    layout: ScratchLayout,
    scratch_base: u64,
    regions: &[CudaBufferRegion],
) -> Result<(), CudaDeviceRuntimeError> {
    let selection = launch
        .group_mask
        .map(|(index, mask)| (regions[index].device_ptr(), mask));
    let indexed = matches!(
        launch.path,
        CausalAttentionKernelPath::QsaIndexedSplit256
            | CausalAttentionKernelPath::QsaIndexedPrefill256
    );
    if selection.is_some() && !(launch.path.is_fallback() || indexed) {
        return Err(CudaDeviceRuntimeError::contract(
            "QSA group masks require the indexed attention kernel",
        ));
    }
    match launch.path {
        CausalAttentionKernelPath::QsaIndexedSplit256
        | CausalAttentionKernelPath::QsaIndexedPrefill256 => indexed_qsa::launch(
            stream,
            functions,
            query,
            control,
            page_table,
            selection.ok_or_else(|| {
                CudaDeviceRuntimeError::contract("indexed QSA requires a group mask")
            })?,
            output,
            launch,
            shape,
            layout,
            scratch_base,
        ),
        CausalAttentionKernelPath::QsaPrefill256 => qsa_prefill::launch(
            stream,
            functions.qsa_prefill.as_ref().ok_or_else(|| {
                CudaDeviceRuntimeError::contract("QSA prefill kernel is unavailable")
            })?,
            query,
            control,
            page_table,
            output,
            launch.tokens,
            shape,
        ),
        CausalAttentionKernelPath::QsaDecode256 => launch_qsa_decode_256(
            stream,
            functions,
            query,
            control,
            page_table,
            output,
            shape,
            launch.replay_topology.envelope().sequence_capacity_tokens,
            1,
            0,
        ),
        CausalAttentionKernelPath::TokenMajorFallback => launch_attention_scan(
            stream, functions, query, query_raw, control, page_table, output, launch, shape, 0,
            None, selection,
        ),
        CausalAttentionKernelPath::VllmAddressedFallback => launch_attention_scan(
            stream, functions, query, query_raw, control, page_table, output, launch, shape, 1,
            None, selection,
        ),
        CausalAttentionKernelPath::VllmAddressedVarlen => launch_addressed_varlen_attention(
            stream,
            &functions.varlen_addressed,
            query,
            control,
            page_table,
            output,
            launch,
            shape,
            false,
        ),
        CausalAttentionKernelPath::VllmAddressedVarlenTiled => launch_addressed_varlen_attention(
            stream,
            &functions.varlen_tiled_addressed,
            query,
            control,
            page_table,
            output,
            launch,
            shape,
            true,
        ),
        CausalAttentionKernelPath::VllmAddressedDecodeV1
        | CausalAttentionKernelPath::VllmAddressedDecodeV2 => {
            #[cfg(feature = "vllm-paged-attn-v2")]
            {
                let scratch = layout.vllm.ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(
                        "vLLM addressed decode has no caller-owned scratch layout",
                    )
                })?;
                let expected = match launch.path {
                    CausalAttentionKernelPath::VllmAddressedDecodeV1 => {
                        VnextAddressedPagedAttentionKernel::V1
                    }
                    CausalAttentionKernelPath::VllmAddressedDecodeV2 => {
                        VnextAddressedPagedAttentionKernel::V2
                    }
                    _ => unreachable!(),
                };
                let sequence_length_device = control
                    .checked_add(BINDING_SEQUENCE_LENGTH_OFFSET)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(
                            "causal attention sequence-length pointer overflows",
                        )
                    })?;
                let actual = unsafe {
                    dispatch_vnext_addressed_paged_attention_raw(
                        stream,
                        output,
                        query,
                        page_table,
                        sequence_length_device,
                        launch.replay_topology.envelope().sequence_capacity_tokens,
                        Some(scratch_pointer(scratch_base, scratch.exp_sums)?),
                        Some(scratch_pointer(scratch_base, scratch.max_logits)?),
                        Some(scratch_pointer(scratch_base, scratch.temporary_output)?),
                        shape.query_heads,
                        shape.key_value_heads,
                        shape.head_dim,
                        launch.replay_topology.envelope().table_capacity_entries,
                    )
                }
                .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
                if actual != expected || actual.native_kernel_id() != launch.path.native_kernel_id()
                {
                    return Err(CudaDeviceRuntimeError::contract(
                        "vLLM addressed decode selected a different native kernel",
                    ));
                }
                Ok(())
            }
            #[cfg(not(feature = "vllm-paged-attn-v2"))]
            {
                let _ = layout;
                Err(CudaDeviceRuntimeError::contract(
                    "vLLM addressed decode path was selected without its compiled feature",
                ))
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_qsa_decode_256(
    stream: &CudaStream,
    functions: &CausalAttentionFunctions,
    query: u64,
    control: u64,
    pages: u64,
    output: u64,
    shape: CudaCausalAttentionShape,
    capacity_tokens: u64,
    rows: u32,
    slot_bytes: u64,
) -> Result<(), CudaDeviceRuntimeError> {
    // The captured launch reserves scores for the whole envelope. The kernel
    // reads each row's current length and page addresses from its live bindings.
    let capacity = u32::try_from(capacity_tokens)
        .map_err(|_| CudaDeviceRuntimeError::contract("invalid QSA decode capacity"))?;
    let mut builder = stream.launch_builder(&functions.decode_256_bf16);
    builder
        .arg(&query)
        .arg(&control)
        .arg(&pages)
        .arg(&output)
        .arg(&shape.query_heads)
        .arg(&shape.key_value_heads)
        .arg(&shape.attention_scale)
        .arg(&slot_bytes);
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (shape.query_heads as u32, 1, rows),
            block_dim: (128, 1, 1),
            shared_mem_bytes: capacity.next_multiple_of(VLLM_BLOCK_TOKENS as u32) * 4,
        })
    }
    .map(|_| ())
    .map_err(|e| CudaDeviceRuntimeError::driver("BF16 addressed decode", e))
}

#[allow(clippy::too_many_arguments)]
fn launch_addressed_varlen_attention(
    stream: &CudaStream,
    function: &CudaFunction,
    query: u64,
    control: u64,
    page_table: u64,
    output: u64,
    launch: CausalAttentionLaunch,
    shape: CudaCausalAttentionShape,
    tiled: bool,
) -> Result<(), CudaDeviceRuntimeError> {
    if shape.sliding_window_tokens != 0 {
        return Err(CudaDeviceRuntimeError::contract(
            "addressed varlen attention does not admit a sliding window",
        ));
    }
    let scale = shape.attention_scale;
    let score_rows = if tiled { VARLEN_TILED_QUERY_TOKENS } else { 1 };
    let shared_mem_bytes = launch
        .sequence_tokens
        .checked_mul(score_rows)
        .and_then(|values| values.checked_mul(std::mem::size_of::<f32>() as u64))
        .and_then(|bytes| u32::try_from(bytes).ok())
        .ok_or_else(|| CudaDeviceRuntimeError::contract("varlen shared memory size overflows"))?;
    if u64::from(shared_mem_bytes) > VARLEN_DYNAMIC_SHARED_BUDGET_BYTES {
        return Err(CudaDeviceRuntimeError::contract(
            "varlen shared memory exceeds the selected kernel path",
        ));
    }
    let grid_y = if tiled {
        launch.tokens.div_ceil(VARLEN_TILED_QUERY_TOKENS)
    } else {
        launch.tokens
    };
    let mut builder = stream.launch_builder(function);
    let pointers = [query, control, page_table, output];
    for pointer in &pointers {
        builder.arg(pointer);
    }
    let dimensions = [shape.query_heads, shape.key_value_heads, shape.head_dim];
    for dimension in &dimensions {
        builder.arg(dimension);
    }
    if tiled {
        builder.arg(&launch.sequence_tokens_i32);
    }
    builder.arg(&scale);
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (
                u32::try_from(shape.query_heads).map_err(|_| {
                    CudaDeviceRuntimeError::contract("varlen query-head grid exceeds u32")
                })?,
                checked_u32_runtime(grid_y, "varlen query-token grid")?,
                1,
            ),
            block_dim: (128, 1, 1),
            shared_mem_bytes,
        })
    }
    .map(|_| ())
    .map_err(|error| {
        CudaDeviceRuntimeError::driver("causal attention addressed varlen launch", error)
    })
}

fn launch_attention_gate(
    stream: &CudaStream,
    function: &CudaFunction,
    context: u64,
    query_raw: u64,
    tokens: u64,
    shape: CudaCausalAttentionShape,
) -> Result<(), CudaDeviceRuntimeError> {
    let elements = tokens
        .checked_mul(shape.query_features as u64)
        .ok_or_else(|| CudaDeviceRuntimeError::contract("attention gate size overflows"))?;
    let grid = checked_u32_runtime(
        elements.div_ceil(u64::from(THREADS_PER_BLOCK)),
        "attention gate grid",
    )?;
    let mut builder = stream.launch_builder(function);
    let pointers = [context, query_raw];
    for pointer in &pointers {
        builder.arg(pointer);
    }
    let dimensions = [
        checked_i32_runtime(tokens, "attention gate token count")?,
        shape.query_features,
        shape.query_projection_features,
        shape.head_dim,
    ];
    for dimension in &dimensions {
        builder.arg(dimension);
    }
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map(|_| ())
    .map_err(|error| CudaDeviceRuntimeError::driver("causal attention gate launch", error))
}

#[allow(clippy::too_many_arguments)]
fn launch_fallback_attention(
    stream: &CudaStream,
    functions: &CausalAttentionFunctions,
    query: u64,
    query_raw: u64,
    control: u64,
    page_table: u64,
    output: u64,
    launch: CausalAttentionLaunch,
    shape: CudaCausalAttentionShape,
    kv_layout: i32,
    packed: Option<PackedFallbackLaunch>,
) -> Result<(), CudaDeviceRuntimeError> {
    launch_attention_scan(
        stream, functions, query, query_raw, control, page_table, output, launch, shape, kv_layout,
        packed, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_attention_scan(
    stream: &CudaStream,
    functions: &CausalAttentionFunctions,
    query: u64,
    query_raw: u64,
    control: u64,
    page_table: u64,
    output: u64,
    launch: CausalAttentionLaunch,
    shape: CudaCausalAttentionShape,
    kv_layout: i32,
    packed: Option<PackedFallbackLaunch>,
    selection: Option<(u64, QsaGroupMask)>,
) -> Result<(), CudaDeviceRuntimeError> {
    // A scalar launch already exposes its Q heads as independent blocks and
    // has no cross-request dispatch overhead to amortize. Keep that latency
    // path unchanged; group Q heads only when multiple packed participants can
    // fill the wider KV-head grid and reuse each loaded K/V tile.
    // Packed explicit RoPE must match independent decoding. At 256 live
    // keys the per-head kernel changes to a parallel softmax reduction,
    // while the grouped kernel continues to accumulate keys in series.
    if packed.is_some() && !shape.int8_kv && !matches!(launch.rotary, Some(RotarySource::Tables(_)))
    {
        if let Some(block_threads) = grouped_fallback_block_threads(shape) {
            return launch_grouped_fallback_attention(
                stream,
                &functions.grouped_attention,
                query,
                query_raw,
                control,
                page_table,
                output,
                launch,
                shape,
                kv_layout,
                packed,
                block_threads,
            );
        }
    }

    let page_elements = checked_i32_runtime(
        VNEXT_KV_PAGE_BYTES
            / if shape.int8_kv {
                ElementType::I8
            } else {
                ElementType::F16
            }
            .size_bytes(),
        "causal page elements",
    )?;
    let mut builder = stream.launch_builder(&functions.attention);
    let pointers = [query, query_raw, control, page_table, output];
    for pointer in &pointers {
        builder.arg(pointer);
    }
    let dimensions = [
        page_elements,
        kv_layout,
        shape.query_heads,
        shape.key_value_heads,
        shape.head_dim,
        shape.query_projection_features,
        0,
    ];
    for dimension in &dimensions {
        builder.arg(dimension);
    }
    builder.arg(&shape.attention_scale);
    builder.arg(&shape.sliding_window_tokens);
    let binding_slot_bytes = packed.map_or(0, |packed| packed.binding_slot_bytes);
    builder.arg(&binding_slot_bytes);
    // The masked BF16 export extends the original portable kernel ABI.
    if let Some((pointer, mask)) = selection.as_ref() {
        builder.arg(pointer).arg(&mask.group_size).arg(&mask.words);
    }

    let token_grid = packed.map_or(launch.tokens, |packed| packed.token_grid);
    let participant_grid = packed.map_or(1, |packed| packed.participant_grid);
    // Decode's small head grid benefits from parallel KV scans within each CTA.
    // The kernel keeps its serial path below 256 live keys, including sliding
    // windows. F32 partials use only CTA shared memory, with no device allocation
    // or change to the original page-table/fence owners and captured ABI.
    let parallel_warps =
        if !shape.int8_kv && token_grid == 1 && matches!(shape.head_dim, 64 | 128 | 256) {
            16
        } else {
            1
        };
    let shared_mem_bytes = if parallel_warps > 1 {
        parallel_warps * (shape.head_dim as u32 + 2) * 4
    } else {
        0
    };
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (
                checked_u32_runtime(token_grid, "causal attention token grid")?,
                u32::try_from(shape.query_heads).map_err(|_| {
                    CudaDeviceRuntimeError::contract("causal attention head grid exceeds u32")
                })?,
                participant_grid,
            ),
            block_dim: (parallel_warps * WARP_THREADS, 1, 1),
            shared_mem_bytes,
        })
    }
    .map(|_| ())
    .map_err(|error| CudaDeviceRuntimeError::driver("causal attention launch", error))
}

fn grouped_fallback_block_threads(shape: CudaCausalAttentionShape) -> Option<u32> {
    if shape.query_heads <= 0
        || shape.key_value_heads <= 0
        || shape.query_heads % shape.key_value_heads != 0
    {
        return None;
    }
    let queries_per_kv = u32::try_from(shape.query_heads / shape.key_value_heads).ok()?;
    if queries_per_kv == 0 || queries_per_kv > MAXIMUM_GROUPED_QUERY_HEADS_PER_KV {
        return None;
    }
    queries_per_kv.checked_mul(WARP_THREADS)
}

#[allow(clippy::too_many_arguments)]
fn launch_grouped_fallback_attention(
    stream: &CudaStream,
    function: &CudaFunction,
    query: u64,
    query_raw: u64,
    control: u64,
    page_table: u64,
    output: u64,
    launch: CausalAttentionLaunch,
    shape: CudaCausalAttentionShape,
    kv_layout: i32,
    packed: Option<PackedFallbackLaunch>,
    block_threads: u32,
) -> Result<(), CudaDeviceRuntimeError> {
    let page_elements = checked_i32_runtime(
        VNEXT_KV_PAGE_BYTES / ElementType::F16.size_bytes(),
        "causal grouped-query page elements",
    )?;
    let mut builder = stream.launch_builder(function);
    let pointers = [query, query_raw, control, page_table, output];
    for pointer in &pointers {
        builder.arg(pointer);
    }
    let dimensions = [
        page_elements,
        kv_layout,
        shape.query_heads,
        shape.key_value_heads,
        shape.head_dim,
        shape.query_projection_features,
        0,
    ];
    for dimension in &dimensions {
        builder.arg(dimension);
    }
    builder.arg(&shape.attention_scale);
    builder.arg(&shape.sliding_window_tokens);
    let binding_slot_bytes = packed.map_or(0, |packed| packed.binding_slot_bytes);
    let participant_count = packed.map_or(1, |packed| packed.participant_count_i32);
    builder.arg(&binding_slot_bytes);
    builder.arg(&participant_count);

    let token_grid = packed.map_or(launch.tokens, |packed| packed.packed_token_grid);
    let head_dim = u64::try_from(shape.head_dim).map_err(|_| {
        CudaDeviceRuntimeError::contract("causal grouped-query head dimension is negative")
    })?;
    let kv_tile_tokens = if shape.head_dim == 256 && shape.sliding_window_tokens == 1_024 {
        GROUPED_FALLBACK_GEMMA_LOCAL_KV_TILE_TOKENS
    } else {
        GROUPED_FALLBACK_DEFAULT_KV_TILE_TOKENS
    };
    let shared_mem_bytes = kv_tile_tokens
        .checked_mul(head_dim)
        .and_then(|elements| elements.checked_mul(ElementType::F16.size_bytes()))
        .and_then(|bytes| bytes.checked_mul(2))
        .ok_or_else(|| {
            CudaDeviceRuntimeError::contract(
                "causal grouped-query attention shared memory overflows",
            )
        })?;
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (
                checked_u32_runtime(token_grid, "causal grouped-query token grid")?,
                u32::try_from(shape.key_value_heads).map_err(|_| {
                    CudaDeviceRuntimeError::contract(
                        "causal grouped-query KV-head grid exceeds u32",
                    )
                })?,
                1,
            ),
            block_dim: (block_threads, 1, 1),
            shared_mem_bytes: checked_u32_runtime(
                shared_mem_bytes,
                "causal grouped-query shared memory",
            )?,
        })
    }
    .map(|_| ())
    .map_err(|error| CudaDeviceRuntimeError::driver("causal grouped-query attention launch", error))
}

fn launch_rms_norm(
    stream: &CudaStream,
    function: &CudaFunction,
    input: u64,
    weight: u64,
    output: u64,
    tokens: u64,
    hidden_size: i32,
    epsilon: f32,
) -> Result<(), CudaDeviceRuntimeError> {
    let rows = checked_u32_runtime(tokens, "causal RMSNorm rows")?;
    let mut builder = stream.launch_builder(function);
    builder.arg(&input);
    builder.arg(&weight);
    builder.arg(&output);
    builder.arg(&hidden_size);
    builder.arg(&epsilon);
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (rows, 1, 1),
            block_dim: (super::rms_norm_threads(hidden_size), 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map(|_| ())
    .map_err(|error| CudaDeviceRuntimeError::driver("causal attention RMSNorm launch", error))
}

fn launch_residual(
    stream: &CudaStream,
    function: &CudaFunction,
    inplace_function: Option<&CudaFunction>,
    input: u64,
    branch: u64,
    output: u64,
    elements: u64,
) -> Result<(), CudaDeviceRuntimeError> {
    let elements_i32 = checked_i32_runtime(elements, "causal residual elements")?;
    let grid = checked_u32_runtime(
        elements.div_ceil(u64::from(THREADS_PER_BLOCK)),
        "causal residual grid",
    )?;
    let config = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (THREADS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let result = if let Some(inplace_function) = inplace_function.filter(|_| input == output) {
        let mut builder = stream.launch_builder(inplace_function);
        builder.arg(&output);
        builder.arg(&branch);
        builder.arg(&elements_i32);
        unsafe { builder.launch(config) }
    } else {
        let mut builder = stream.launch_builder(function);
        builder.arg(&input);
        builder.arg(&branch);
        builder.arg(&output);
        builder.arg(&elements_i32);
        unsafe { builder.launch(config) }
    };
    result
        .map(|_| ())
        .map_err(|error| CudaDeviceRuntimeError::driver("causal attention residual launch", error))
}

// Core constructs Sequence views from this participant's exact current backing
// snapshot after checking sequence/frame/session authority. Distinct admitted
// session slots own disjoint live claims, including when ranges share a buffer.
// Request/Step lifetimes do not establish this cross-participant independence.
fn state_is_sequence_owned(
    participant: &OperationInvocation<'_, CudaDeviceBuffer>,
    state: &ResolvedValueBinding,
) -> bool {
    let [component] = state.storage().components() else {
        return false;
    };
    participant.views().iter().any(|view| {
        view.resource_id() == component.resource_id()
            && view.allocation_lifetime() == AllocationLifetime::Sequence
    })
}

fn paged_state_regions(
    participant: &OperationInvocation<'_, CudaDeviceBuffer>,
    state: &ResolvedValueBinding,
    expected_physical_bytes: u64,
    element_type: ElementType,
) -> Result<Vec<CudaBufferRegion>, String> {
    let [component] = state.storage().components() else {
        return Err("causal attention state requires one logical storage component".to_owned());
    };
    let view = participant
        .views()
        .iter()
        .find(|view| view.resource_id() == component.resource_id())
        .ok_or_else(|| "causal attention state has no resource view".to_owned())?;
    if component.offset_bytes() != 0
        || component.element_type() != element_type
        || view.descriptor().element_type != element_type
        || view.storage_kind() != OperationBufferStorageKind::DynamicPaged
        || view.descriptor().size_bytes != expected_physical_bytes
        || expected_physical_bytes == 0
        || expected_physical_bytes % VNEXT_KV_PAGE_BYTES != 0
    {
        return Err("causal attention state is not its admitted fixed-block paged view".to_owned());
    }
    let translated = view
        .translate(0, expected_physical_bytes)
        .map_err(|error| error.to_string())?;
    let page_capacity = usize::try_from(expected_physical_bytes / VNEXT_KV_PAGE_BYTES)
        .map_err(|_| "causal attention page capacity exceeds usize".to_owned())?;
    let mut pages = Vec::with_capacity(page_capacity);
    let mut next_logical = 0_u64;
    for physical in translated.iter() {
        if physical.logical_offset_bytes() != next_logical
            || physical.length_bytes() == 0
            || physical.length_bytes() % VNEXT_KV_PAGE_BYTES != 0
        {
            return Err("causal attention paged translation lost block geometry".to_owned());
        }
        let (buffer, range, retention) = physical.buffer_and_physical_range();
        let mut offset = 0_u64;
        while offset < physical.length_bytes() {
            let start = range
                .start
                .checked_add(offset)
                .ok_or_else(|| "causal attention page offset overflows".to_owned())?;
            let end = start
                .checked_add(VNEXT_KV_PAGE_BYTES)
                .ok_or_else(|| "causal attention page range overflows".to_owned())?;
            let page = buffer
                .retained_region(start..end, retention.clone())
                .map_err(|error| error.to_string())?;
            if page.length_bytes() != VNEXT_KV_PAGE_BYTES || page.element_type() != element_type {
                return Err("causal attention physical page differs from its contract".to_owned());
            }
            pages.push(page);
            offset += VNEXT_KV_PAGE_BYTES;
        }
        next_logical = next_logical
            .checked_add(physical.length_bytes())
            .ok_or_else(|| "causal attention logical page coverage overflows".to_owned())?;
    }
    if next_logical != expected_physical_bytes || pages.is_empty() {
        return Err("causal attention pages do not cover the admitted state".to_owned());
    }
    Ok(pages)
}

fn scale_state_regions(
    participant: &OperationInvocation<'_, CudaDeviceBuffer>,
    shape: CausalAttentionShape,
    tokens: u64,
) -> Result<Vec<CudaBufferRegion>, String> {
    if !shape.int8_kv {
        return Ok(Vec::new());
    }
    paged_state_regions(
        participant,
        binding(participant.bindings(), ResolvedValueRole::Input, 9)?,
        shape.scale_state_bytes(tokens)?,
        ElementType::F32,
    )
}

fn binding_payload(
    layout: CausalKvLayout,
    table_entries: i32,
    position_start: i32,
    active_tokens: i32,
    sequence_tokens: i32,
    packed_token_start: i32,
    pages: &[CudaBufferRegion],
    scale_pages: &[CudaBufferRegion],
) -> Result<Box<[u8]>, String> {
    let page_addresses = pages
        .iter()
        .map(CudaBufferRegion::device_ptr)
        .collect::<Vec<_>>();
    let mut addresses = binding_addresses(layout, table_entries, &page_addresses)?;
    addresses.extend(scale_pages.iter().map(CudaBufferRegion::device_ptr));
    let mut payload = Vec::with_capacity(
        BINDING_CONTROL_BYTES as usize + addresses.len() * std::mem::size_of::<u64>(),
    );
    for value in [
        table_entries,
        position_start,
        active_tokens,
        sequence_tokens,
        packed_token_start,
        0,
    ] {
        payload.extend_from_slice(&value.to_ne_bytes());
    }
    for address in addresses {
        payload.extend_from_slice(&address.to_ne_bytes());
    }
    Ok(payload.into_boxed_slice())
}

fn binding_addresses(
    layout: CausalKvLayout,
    table_entries: i32,
    page_addresses: &[u64],
) -> Result<Vec<u64>, String> {
    let table_entries_usize = usize::try_from(table_entries)
        .map_err(|_| "causal attention address-table count is negative".to_owned())?;
    let mut addresses = Vec::with_capacity(table_entries_usize);
    visit_binding_addresses(
        layout,
        table_entries,
        page_addresses.len(),
        |index| {
            page_addresses.get(index).copied().ok_or_else(|| {
                "causal attention vLLM address table exceeds retained pages".to_owned()
            })
        },
        |address| addresses.push(address),
    )?;
    Ok(addresses)
}

fn visit_binding_addresses(
    layout: CausalKvLayout,
    table_entries: i32,
    page_count: usize,
    mut page_address: impl FnMut(usize) -> Result<u64, String>,
    mut emit: impl FnMut(u64),
) -> Result<(), String> {
    let table_entries_usize = usize::try_from(table_entries)
        .map_err(|_| "causal attention address-table count is negative".to_owned())?;
    match layout {
        CausalKvLayout::TokenMajorPages => {
            if table_entries_usize != page_count {
                return Err(
                    "token-major causal attention table does not match its retained pages"
                        .to_owned(),
                );
            }
            for index in 0..page_count {
                emit(page_address(index)?);
            }
        }
        CausalKvLayout::VllmBlocks16 {
            combined_block_bytes,
            blocks_per_page,
        } => {
            let blocks_per_page = usize::try_from(blocks_per_page)
                .map_err(|_| "causal attention blocks per page exceed usize".to_owned())?;
            if blocks_per_page == 0
                || combined_block_bytes == 0
                || combined_block_bytes > VNEXT_KV_PAGE_BYTES
            {
                return Err("causal attention vLLM block geometry is invalid".to_owned());
            }
            for logical_block in 0..table_entries_usize {
                let page_index = logical_block / blocks_per_page;
                if page_index >= page_count {
                    return Err(
                        "causal attention vLLM address table exceeds retained pages".to_owned()
                    );
                }
                let page = page_address(page_index)?;
                let offset = u64::try_from(logical_block % blocks_per_page)
                    .ok()
                    .and_then(|block| block.checked_mul(combined_block_bytes))
                    .filter(|offset| {
                        offset
                            .checked_add(combined_block_bytes)
                            .is_some_and(|end| end <= VNEXT_KV_PAGE_BYTES)
                    })
                    .ok_or_else(|| "causal attention vLLM block offset overflows".to_owned())?;
                emit(
                    page.checked_add(offset).ok_or_else(|| {
                        "causal attention vLLM block address overflows".to_owned()
                    })?,
                );
            }
        }
    }
    Ok(())
}

fn validate_signature(
    participant: &OperationInvocation<'_, CudaDeviceBuffer>,
    shape: CausalAttentionShape,
    semantics: CausalAttentionSemantics,
    precision: CausalPrecision,
) -> Result<(), String> {
    let value = |ordinal| binding(participant.bindings(), ResolvedValueRole::Input, ordinal);
    let hidden = value(0)?;
    let output = binding(participant.bindings(), ResolvedValueRole::Output, 0)?;
    let [tokens, hidden_width] = hidden.tensor().dimensions() else {
        return Err("causal attention hidden input is not two-dimensional".to_owned());
    };
    let [q, k, v, o] = semantics.projection_ports();
    let mut expected = vec![
        (
            value(q)?,
            vec![shape.query_projection_features, shape.hidden_size],
        ),
        (value(k)?, vec![shape.kv_features, shape.hidden_size]),
        (value(v)?, vec![shape.kv_features, shape.hidden_size]),
        (value(o)?, vec![shape.hidden_size, shape.query_features]),
        (value(o + 1)?, vec![shape.head_dim]),
        (value(o + 2)?, vec![shape.head_dim]),
    ];
    if !shape.qsa {
        expected.push((value(1)?, vec![shape.hidden_size]));
    }
    if semantics.has_post_attention_norm() {
        expected.push((value(9)?, vec![shape.hidden_size]));
    }
    if semantics == CausalAttentionSemantics::ExplicitRope {
        expected.extend([
            (value(9)?, vec![*tokens, shape.rope_dim / 2]),
            (value(10)?, vec![*tokens, shape.rope_dim / 2]),
        ]);
    }
    if semantics.is_mrope() {
        let offsets = value(semantics.input_count() - 1)?;
        if !super::typed_contiguous(offsets, ElementType::I32)
            || offsets.tensor().dimensions() != [*tokens, 3]
        {
            return Err("QSA M-RoPE requires three signed position offsets per token".into());
        }
    }
    if let Some(mask) = shape.group_mask {
        let bits = value(8)?;
        if !super::typed_contiguous(bits, ElementType::U32)
            || bits.tensor().dimensions() != [*tokens, mask.words as u64]
        {
            return Err("QSA group mask must have one contiguous U32 row per query".into());
        }
    }
    if shape.attention_k_eq_v && value(k)?.value_id() != value(v)?.value_id() {
        return Err(
            "causal attention attention_k_eq_v=true requires K and V to bind one typed value"
                .to_owned(),
        );
    }
    if *tokens == 0
        || *hidden_width != shape.hidden_size
        || output.tensor().dimensions() != [*tokens, shape.hidden_size]
        || hidden.tensor().element_type() != precision.hidden()
        || output.tensor().element_type() != precision.hidden()
        || !matches!(hidden.tensor().layout(), ResolvedTensorLayout::Contiguous)
        || !matches!(output.tensor().layout(), ResolvedTensorLayout::Contiguous)
        || expected.iter().any(|(binding, dimensions)| {
            binding.tensor().dimensions() != dimensions.as_slice()
                || !super::typed_contiguous(binding, precision.storage())
        })
        || value(semantics.kv_port())?.tensor().dimensions()
            != [2, shape.key_value_heads, shape.head_dim]
        || value(semantics.kv_port())?.tensor().element_type()
            != shape.kv_element_type_for(precision)
        || !matches!(
            value(semantics.kv_port())?.tensor().layout(),
            ResolvedTensorLayout::Contiguous
        )
        || (shape.int8_kv
            && (value(9)?.tensor().dimensions() != [2, shape.key_value_heads]
                || value(9)?.tensor().element_type() != ElementType::F32
                || !matches!(
                    value(9)?.tensor().layout(),
                    ResolvedTensorLayout::Contiguous
                )))
    {
        return Err("causal attention signature differs from its resolved shape".to_owned());
    }
    Ok(())
}

fn push_shared_projection_weight(
    regions: &mut Vec<CudaBufferRegion>,
    invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ordinal: u32,
    logical_dimensions: &[u64],
) -> Result<SharedProjectionWeight, String> {
    if binding(
        invocation.participants()[0].bindings(),
        ResolvedValueRole::Input,
        ordinal,
    )?
    .tensor()
    .element_type()
        == ElementType::Bf16
    {
        if let Some([w, scale]) =
            super::mxfp8_weights::shared_regions(invocation, ordinal, logical_dimensions)?
        {
            let values = regions.len();
            regions.extend([w, scale]);
            return Ok(SharedProjectionWeight::Mxfp8 {
                values,
                scales: values + 1,
            });
        }
        for participant in invocation.participants() {
            ProjectionWeightSupport::DenseBf16
                .validate_values(participant.bindings(), &[ordinal])?;
        }
        return Ok(SharedProjectionWeight::Bf16 {
            region: push_shared_weight(regions, invocation, ordinal)?,
        });
    }
    let [expected_output_features, expected_input_features] = logical_dimensions else {
        return Err(format!(
            "causal attention projection input {ordinal} must have two logical dimensions"
        ));
    };
    if native_matrix::uses_native(invocation.participants()[0].bindings(), &[2, 3, 4, 5])? {
        return native_matrix::resolve_shared(regions, invocation, ordinal, logical_dimensions)
            .map(SharedProjectionWeight::Native);
    }
    #[cfg(feature = "vllm-marlin")]
    {
        let first_participant = &invocation.participants()[0];
        let first_binding = binding(
            first_participant.bindings(),
            ResolvedValueRole::Input,
            ordinal,
        )?;
        let first_layout = first_binding.weight().ok_or_else(|| {
            format!("causal attention projection input {ordinal} lacks its physical weight layout")
        })?;
        let quantization_formats = first_layout.quantization_formats();
        let weight_abi = causal_projection_weight_abi(&quantization_formats)?;
        if weight_abi == CausalProjectionWeightAbi::MarlinFp8 {
            let first =
                resolve_marlin_fp8_weight(first_participant, first_binding, logical_dimensions)?;
            if first.output_features() != *expected_output_features
                || first.input_features() != *expected_input_features
            {
                return Err(format!(
                    "causal attention projection input {ordinal} resolved inconsistent Marlin FP8 dimensions"
                ));
            }
            for participant in &invocation.participants()[1..] {
                let candidate = resolve_marlin_fp8_weight(
                    participant,
                    binding(participant.bindings(), ResolvedValueRole::Input, ordinal)?,
                    logical_dimensions,
                )?;
                if candidate.output_features() != first.output_features()
                    || candidate.input_features() != first.input_features()
                    || candidate.group_size() != first.group_size()
                    || !super::same_physical_region(
                        first.packed_region(),
                        candidate.packed_region(),
                    )
                    || !super::same_physical_region(
                        first.scales_region(),
                        candidate.scales_region(),
                    )
                {
                    return Err(format!(
                        "causal attention projection input {ordinal} is not one shared physical Marlin FP8 matrix"
                    ));
                }
            }
            let group_size = first.group_size();
            let [packed, scales] = first.into_regions();
            let packed_region = regions.len();
            regions.push(packed);
            let scales_region = regions.len();
            regions.push(scales);
            return Ok(SharedProjectionWeight::Marlin {
                packed_region,
                scales_region,
                zero_points_region: None,
                group_size,
                weight_type: MarlinF16WeightType::E4M3Fn,
            });
        }
        if weight_abi == CausalProjectionWeightAbi::CompressedTensorsMarlinInt4 {
            let first = resolve_compressed_tensors_marlin_matrix_weight(
                first_participant,
                first_binding,
                logical_dimensions,
            )?;
            for participant in &invocation.participants()[1..] {
                let candidate = resolve_compressed_tensors_marlin_matrix_weight(
                    participant,
                    binding(participant.bindings(), ResolvedValueRole::Input, ordinal)?,
                    logical_dimensions,
                )?;
                if candidate.logical_dimensions() != first.logical_dimensions()
                    || candidate.packed_physical_dimensions() != first.packed_physical_dimensions()
                    || candidate.scales_physical_dimensions() != first.scales_physical_dimensions()
                    || candidate.zero_points_physical_dimensions()
                        != first.zero_points_physical_dimensions()
                    || candidate.group_size() != first.group_size()
                    || !super::same_physical_region(
                        first.packed_region(),
                        candidate.packed_region(),
                    )
                    || !super::same_physical_region(
                        first.scales_region(),
                        candidate.scales_region(),
                    )
                    || !super::same_physical_region(
                        first.zero_points_region(),
                        candidate.zero_points_region(),
                    )
                {
                    return Err(format!(
                        "causal attention projection input {ordinal} is not one shared compressed-tensors Marlin matrix"
                    ));
                }
            }
            let group_size = i32::try_from(first.group_size()).map_err(|_| {
                format!("causal attention projection input {ordinal} group size exceeds i32")
            })?;
            let [packed, scales, zero_points] = first.into_regions();
            let packed_region = regions.len();
            regions.push(packed);
            let scales_region = regions.len();
            regions.push(scales);
            let zero_points_region = regions.len();
            regions.push(zero_points);
            return Ok(SharedProjectionWeight::Marlin {
                packed_region,
                scales_region,
                zero_points_region: Some(zero_points_region),
                group_size,
                weight_type: MarlinF16WeightType::U4,
            });
        }
        if weight_abi == CausalProjectionWeightAbi::CompressedTensorsMarlinSymmetricInt4 {
            let first = resolve_compressed_tensors_symmetric_marlin_matrix_weight(
                first_participant,
                first_binding,
                logical_dimensions,
            )?;
            if first.logical_dimensions() != logical_dimensions
                || first.logical_dimensions()
                    != [*expected_output_features, *expected_input_features]
            {
                return Err(format!(
                    "causal attention projection input {ordinal} resolved inconsistent symmetric compressed-tensors dimensions"
                ));
            }
            for participant in &invocation.participants()[1..] {
                let candidate = resolve_compressed_tensors_symmetric_marlin_matrix_weight(
                    participant,
                    binding(participant.bindings(), ResolvedValueRole::Input, ordinal)?,
                    logical_dimensions,
                )?;
                if candidate.logical_dimensions() != first.logical_dimensions()
                    || candidate.packed_physical_dimensions() != first.packed_physical_dimensions()
                    || candidate.scales_physical_dimensions() != first.scales_physical_dimensions()
                    || candidate.group_size() != first.group_size()
                    || !super::same_physical_region(
                        first.packed_region(),
                        candidate.packed_region(),
                    )
                    || !super::same_physical_region(
                        first.scales_region(),
                        candidate.scales_region(),
                    )
                {
                    return Err(format!(
                        "causal attention projection input {ordinal} is not one shared symmetric compressed-tensors Marlin matrix"
                    ));
                }
            }
            let group_size = i32::try_from(first.group_size()).map_err(|_| {
                format!("causal attention projection input {ordinal} group size exceeds i32")
            })?;
            let [packed, scales] = first.into_regions();
            let packed_region = regions.len();
            regions.push(packed);
            let scales_region = regions.len();
            regions.push(scales);
            return Ok(SharedProjectionWeight::Marlin {
                packed_region,
                scales_region,
                zero_points_region: None,
                group_size,
                weight_type: MarlinF16WeightType::U4B8,
            });
        }
        if weight_abi == CausalProjectionWeightAbi::GptqMarlinInt4 {
            let first = resolve_gptq_marlin_matrix_weight(
                first_participant,
                first_binding,
                logical_dimensions,
            )?;
            if first.logical_dimensions() != logical_dimensions
                || first.logical_dimensions()
                    != [*expected_output_features, *expected_input_features]
            {
                return Err(format!(
                    "causal attention projection input {ordinal} resolved inconsistent GPTQ-Marlin dimensions"
                ));
            }
            for participant in &invocation.participants()[1..] {
                let candidate = resolve_gptq_marlin_matrix_weight(
                    participant,
                    binding(participant.bindings(), ResolvedValueRole::Input, ordinal)?,
                    logical_dimensions,
                )?;
                if candidate.logical_dimensions() != first.logical_dimensions()
                    || candidate.packed_physical_dimensions() != first.packed_physical_dimensions()
                    || candidate.scales_physical_dimensions() != first.scales_physical_dimensions()
                    || candidate.group_size() != first.group_size()
                    || !super::same_physical_region(
                        first.packed_region(),
                        candidate.packed_region(),
                    )
                    || !super::same_physical_region(
                        first.scales_region(),
                        candidate.scales_region(),
                    )
                {
                    return Err(format!(
                        "causal attention projection input {ordinal} is not one shared physical GPTQ-Marlin matrix"
                    ));
                }
            }
            let group_size = i32::try_from(first.group_size()).map_err(|_| {
                format!("causal attention projection input {ordinal} group size exceeds i32")
            })?;
            let [packed, scales] = first.into_regions();
            let packed_region = regions.len();
            regions.push(packed);
            let scales_region = regions.len();
            regions.push(scales);
            return Ok(SharedProjectionWeight::Marlin {
                packed_region,
                scales_region,
                zero_points_region: None,
                group_size,
                weight_type: MarlinF16WeightType::U4B8,
            });
        }
        if weight_abi != CausalProjectionWeightAbi::F16 {
            return Err(format!(
                "causal attention projection input {ordinal} has an unhandled resolved weight ABI"
            ));
        }
    }

    Ok(SharedProjectionWeight::F16 {
        region: push_shared_weight(regions, invocation, ordinal)?,
    })
}

fn push_shared_weight(
    regions: &mut Vec<CudaBufferRegion>,
    invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ordinal: u32,
) -> Result<usize, String> {
    let index = regions.len();
    let element_type = binding(
        invocation.participants()[0].bindings(),
        ResolvedValueRole::Input,
        ordinal,
    )?
    .tensor()
    .element_type();
    regions.push(super::shared_full_region(
        invocation,
        ResolvedValueRole::Input,
        ordinal,
        element_type,
    )?);
    Ok(index)
}

fn f16_contiguous(binding: &ResolvedValueBinding) -> bool {
    binding.tensor().element_type() == ElementType::F16
        && matches!(binding.tensor().layout(), ResolvedTensorLayout::Contiguous)
}

fn reserve_tokens(offset: &mut u64, elements: u64, tokens: u64) -> Result<u64, String> {
    let start = *offset;
    let stride = aligned_bytes(elements, ElementType::F16.size_bytes())?;
    *offset = offset
        .checked_add(
            stride
                .checked_mul(tokens)
                .ok_or_else(|| "causal attention scratch span overflows".to_owned())?,
        )
        .ok_or_else(|| "causal attention scratch offset overflows".to_owned())?;
    Ok(start)
}

fn reserve_elements(offset: &mut u64, elements: u64, element_bytes: u64) -> Result<u64, String> {
    let start = *offset;
    *offset = offset
        .checked_add(aligned_bytes(elements, element_bytes)?)
        .ok_or_else(|| "causal attention scratch offset overflows".to_owned())?;
    Ok(start)
}

fn aligned_bytes(elements: u64, element_bytes: u64) -> Result<u64, String> {
    let bytes = elements
        .checked_mul(element_bytes)
        .ok_or_else(|| "causal attention byte count overflows".to_owned())?;
    align_up(bytes, SCRATCH_ALIGNMENT)
}

fn align_up(bytes: u64, alignment: u64) -> Result<u64, String> {
    bytes
        .checked_add(alignment - 1)
        .map(|value| value & !(alignment - 1))
        .filter(|value| *value > 0)
        .ok_or_else(|| "causal attention alignment overflows".to_owned())
}

fn scratch_pointer(base: u64, offset: u64) -> Result<u64, CudaDeviceRuntimeError> {
    base.checked_add(offset).ok_or_else(|| {
        CudaDeviceRuntimeError::contract("causal attention scratch pointer overflows")
    })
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

fn unsigned_attribute(
    attributes: &BTreeMap<AttributeId, SemanticValue>,
    name: &str,
) -> Result<u64, String> {
    match attributes
        .iter()
        .find(|(attribute, _)| attribute.as_str() == name)
        .map(|(_, value)| value)
    {
        Some(SemanticValue::Unsigned(value)) => Ok(*value),
        _ => Err(format!(
            "CUDA causal attention lacks unsigned attribute {name:?}"
        )),
    }
}

fn bool_attribute(
    attributes: &BTreeMap<AttributeId, SemanticValue>,
    name: &str,
) -> Result<bool, String> {
    match attributes
        .iter()
        .find(|(attribute, _)| attribute.as_str() == name)
        .map(|(_, value)| value)
    {
        Some(SemanticValue::Bool(value)) => Ok(*value),
        _ => Err(format!(
            "CUDA causal attention lacks boolean attribute {name:?}"
        )),
    }
}

fn rational_attribute(
    attributes: &BTreeMap<AttributeId, SemanticValue>,
    name: &str,
) -> Result<f32, String> {
    let rational = match attributes
        .iter()
        .find(|(attribute, _)| attribute.as_str() == name)
        .map(|(_, value)| value)
    {
        Some(SemanticValue::Rational(value)) => *value,
        _ => {
            return Err(format!(
                "CUDA causal attention lacks rational attribute {name:?}"
            ))
        }
    };
    let value = (rational.numerator() as f64 / rational.denominator() as f64) as f32;
    if !value.is_finite() || value <= 0.0 {
        return Err(format!(
            "CUDA causal attention rational attribute {name:?} is not a positive f32"
        ));
    }
    Ok(value)
}

fn invalid_plan(reason: impl Into<String>) -> VNextError {
    VNextError::InvalidExecutionPlan {
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_runtime::CanonicalRational;

    #[test]
    fn explicit_dense_causal_projection_validates_all_carriers_without_marlin_workspace() {
        use ferrum_runtime::{
            AliasPolicy, BufferUsage, PhysicalStorageLayout, PhysicalWeightComponentBinding,
            PhysicalWeightLayout, PhysicalWeightPadding, ProgramValueId, ResolvedStorageComponent,
            ResolvedTensorSpec, ResolvedValueStorage, ResolvedWeightBinding, ResourceId,
            TensorAccess, WeightComponentRole, WeightComponentSpec, WeightEncoding, WeightId,
            WeightLayoutId, WeightSchema, WeightTensorSpec,
        };
        let value = |ordinal: u32, dtype: ElementType, stored: bool| {
            let component =
                WeightId::new(format!("component.causal.projection.{ordinal}")).unwrap();
            let weight = WeightId::new(format!("weight.causal.projection.{ordinal}")).unwrap();
            let schema = WeightSchema {
                format_id: WeightFormatId::new(DENSE_SAFETENSORS_FORMAT_ID).unwrap(),
                layout_id: WeightLayoutId::new("layout.causal.dense-test").unwrap(),
                version: ContractVersion::new(1, 0),
                components: vec![WeightComponentSpec {
                    id: component.clone(),
                    role: WeightComponentRole::Values,
                    external_names: vec![format!("projection.{ordinal}")],
                    dimensions: if stored { vec![1, 2, 2] } else { vec![2, 2] },
                    encoding: WeightEncoding::Dense {
                        element_type: dtype,
                    },
                    required: true,
                }],
                tensors: vec![WeightTensorSpec {
                    id: weight.clone(),
                    dimensions: vec![2, 2],
                    logical_element_type: dtype,
                    physical_layout: if stored {
                        PhysicalWeightLayout::Stored {
                            component: PhysicalWeightComponentBinding {
                                component_id: component.clone(),
                                storage: PhysicalStorageLayout::Strided {
                                    strides_in_elements: vec![2, 1],
                                    padding: PhysicalWeightPadding::Exact,
                                },
                            },
                        }
                    } else {
                        PhysicalWeightLayout::Dense {
                            component_id: component.clone(),
                        }
                    },
                    required: true,
                }],
            };
            let resolved = ResolvedWeightBinding::from_schema(&schema, &weight).unwrap();
            let physical = &resolved.components()[0];
            let storage = ResolvedStorageComponent::new(
                Some(component),
                ResourceId::new(format!("resource.causal.projection.{ordinal}")).unwrap(),
                0,
                physical.physical_bytes().unwrap(),
                dtype,
            )
            .unwrap();
            ResolvedValueBinding::new(
                ProgramValueId::new(format!("value.causal.projection.{ordinal}")).unwrap(),
                ResolvedValueRole::Input,
                ordinal,
                ResolvedTensorSpec::new(vec![2, 2], dtype, ResolvedTensorLayout::Contiguous)
                    .unwrap(),
                TensorAccess::Read,
                AliasPolicy::NoAlias,
                BufferUsage::Weights,
                Some(resolved),
                ResolvedValueStorage::composite(vec![storage]).unwrap(),
            )
            .unwrap()
        };
        for stored in [false, true] {
            // Logical port identity, not vector order, selects Q/K/V/O.
            let mut values = (2..=5)
                .rev()
                .map(|ordinal| value(ordinal, ElementType::F16, stored))
                .collect::<Vec<_>>();
            let projection = CausalProjection::from_values(
                &values,
                [2, 3, 4, 5],
                ProjectionWeightSupport::DenseF16,
                #[cfg(feature = "vllm-marlin")]
                None,
            )
            .unwrap();
            assert!(matches!(projection, CausalProjection::F16));
            assert_eq!(projection.workspace_reservation_bytes().unwrap(), 0);
            assert_eq!(projection.transform_bytes_per_token(), 0);
            for index in 0..values.len() {
                let ordinal = values[index].ordinal();
                values[index] = value(ordinal, ElementType::F32, stored);
                assert!(CausalProjection::from_values(
                    &values,
                    [2, 3, 4, 5],
                    ProjectionWeightSupport::DenseF16,
                    #[cfg(feature = "vllm-marlin")]
                    None
                )
                .is_err());
                values[index] = value(ordinal, ElementType::F16, stored);
            }
            values.pop();
            assert!(CausalProjection::from_values(
                &values,
                [2, 3, 4, 5],
                ProjectionWeightSupport::DenseF16,
                #[cfg(feature = "vllm-marlin")]
                None
            )
            .is_err());
        }
    }

    #[cfg(feature = "cuda-indexed-causal-attention")]
    #[test]
    fn fixed_capacity_topology_reuses_only_qualified_decode_geometry() {
        let shape = goal_shape(24, 4, 256, 2_048);
        let make = |lengths: &[u64]| {
            let rows = lengths
                .iter()
                .map(|&sequence_tokens| CausalAttentionTopologyRow {
                    active_tokens: 1,
                    sequence_tokens,
                })
                .collect::<Vec<_>>();
            reusable_fixed_attention_topology_from_rows(
                AttentionExecutionPolicy::NativeAdaptive,
                shape,
                &rows,
            )
            .unwrap()
        };
        assert_eq!(make(&[129, 512, 257]), make(&[513, 1_025, 2_048]));
        assert_eq!(make(&[513, 512, 1_025]), make(&[1_025, 513, 512]));
        assert_ne!(make(&[129, 512, 257]), make(&[129, 512, 257, 513]));
        let singleton = make(&[1]);
        assert!(singleton.is_some());
        for length in [511, 512, 513, 1_024, 1_025, 2_048] {
            assert_eq!(singleton, make(&[length]));
        }
        assert!(make(&[]).is_none());
        let prefill = [CausalAttentionTopologyRow {
            active_tokens: 2,
            sequence_tokens: 64,
        }; 2];
        assert!(reusable_fixed_attention_topology_from_rows(
            AttentionExecutionPolicy::NativeAdaptive,
            shape,
            &prefill
        )
        .unwrap()
        .is_none());
        let decode = [CausalAttentionTopologyRow {
            active_tokens: 1,
            sequence_tokens: 64,
        }; 2];
        assert!(reusable_fixed_attention_topology_from_rows(
            AttentionExecutionPolicy::Portable,
            shape,
            &decode
        )
        .unwrap()
        .is_none());
    }

    #[cfg(feature = "cuda-indexed-causal-attention")]
    #[test]
    fn fixed_capacity_topology_retains_capacity_and_invalid_frontier_bounds() {
        let rows = [CausalAttentionTopologyRow {
            active_tokens: 1,
            sequence_tokens: 64,
        }; 2];
        let make = |context| {
            reusable_fixed_attention_topology_from_rows(
                AttentionExecutionPolicy::NativeAdaptive,
                goal_shape(24, 4, 256, context),
                &rows,
            )
            .unwrap()
        };
        assert_ne!(make(512), make(2_048));
        assert_ne!(make(2_048), make(4_096));
        let invalid = [CausalAttentionTopologyRow {
            active_tokens: 1,
            sequence_tokens: 0,
        }; 2];
        assert!(reusable_fixed_attention_topology_from_rows(
            AttentionExecutionPolicy::NativeAdaptive,
            goal_shape(24, 4, 256, 2_048),
            &invalid
        )
        .is_err());
        let invalid = [CausalAttentionTopologyRow {
            active_tokens: 1,
            sequence_tokens: 2_049,
        }; 2];
        assert!(reusable_fixed_attention_topology_from_rows(
            AttentionExecutionPolicy::NativeAdaptive,
            goal_shape(24, 4, 256, 2_048),
            &invalid
        )
        .is_err());
    }

    pub(super) fn attributes(output_gate: bool) -> BTreeMap<AttributeId, SemanticValue> {
        BTreeMap::from([
            (
                AttributeId::new("hidden_size").unwrap(),
                SemanticValue::Unsigned(2048),
            ),
            (
                AttributeId::new("query_heads").unwrap(),
                SemanticValue::Unsigned(16),
            ),
            (
                AttributeId::new("key_value_heads").unwrap(),
                SemanticValue::Unsigned(2),
            ),
            (
                AttributeId::new("head_dim").unwrap(),
                SemanticValue::Unsigned(128),
            ),
            (
                AttributeId::new("query_features").unwrap(),
                SemanticValue::Unsigned(2048),
            ),
            (
                AttributeId::new("query_projection_features").unwrap(),
                SemanticValue::Unsigned(if output_gate { 4096 } else { 2048 }),
            ),
            (
                AttributeId::new("kv_features").unwrap(),
                SemanticValue::Unsigned(256),
            ),
            (
                AttributeId::new("rope_dim").unwrap(),
                SemanticValue::Unsigned(64),
            ),
            (
                AttributeId::new("maximum_context_tokens").unwrap(),
                SemanticValue::Unsigned(4096),
            ),
            (
                AttributeId::new("epsilon").unwrap(),
                SemanticValue::Rational(CanonicalRational::new(1, 1_000_000).unwrap()),
            ),
            (
                AttributeId::new("rope_theta").unwrap(),
                SemanticValue::Rational(CanonicalRational::new(10_000, 1).unwrap()),
            ),
            (
                AttributeId::new("rope_interleaved").unwrap(),
                SemanticValue::Bool(false),
            ),
            (
                AttributeId::new("output_gate").unwrap(),
                SemanticValue::Bool(output_gate),
            ),
            (
                AttributeId::new("causal").unwrap(),
                SemanticValue::Bool(true),
            ),
            (
                AttributeId::new("layer_index").unwrap(),
                SemanticValue::Unsigned(0),
            ),
        ])
    }

    pub(super) fn gemma4_attributes(full_attention: bool) -> BTreeMap<AttributeId, SemanticValue> {
        let (key_value_heads, head_dim, rope_dim, rope_denominator, rope_theta, window, k_eq_v) =
            if full_attention {
                (1, 512, 128, 512, 1_000_000, 0, true)
            } else {
                (8, 256, 256, 256, 10_000, 1_024, false)
            };
        let query_heads = 16;
        BTreeMap::from([
            (
                AttributeId::new("hidden_size").unwrap(),
                SemanticValue::Unsigned(3_840),
            ),
            (
                AttributeId::new("query_heads").unwrap(),
                SemanticValue::Unsigned(query_heads),
            ),
            (
                AttributeId::new("key_value_heads").unwrap(),
                SemanticValue::Unsigned(key_value_heads),
            ),
            (
                AttributeId::new("head_dim").unwrap(),
                SemanticValue::Unsigned(head_dim),
            ),
            (
                AttributeId::new("query_features").unwrap(),
                SemanticValue::Unsigned(query_heads * head_dim),
            ),
            (
                AttributeId::new("query_projection_features").unwrap(),
                SemanticValue::Unsigned(query_heads * head_dim),
            ),
            (
                AttributeId::new("kv_features").unwrap(),
                SemanticValue::Unsigned(key_value_heads * head_dim),
            ),
            (
                AttributeId::new("rope_dim").unwrap(),
                SemanticValue::Unsigned(rope_dim),
            ),
            (
                AttributeId::new("rope_frequency_denominator").unwrap(),
                SemanticValue::Unsigned(rope_denominator),
            ),
            (
                AttributeId::new("maximum_context_tokens").unwrap(),
                SemanticValue::Unsigned(262_144),
            ),
            (
                AttributeId::new("epsilon").unwrap(),
                SemanticValue::Rational(CanonicalRational::new(1, 1_000_000).unwrap()),
            ),
            (
                AttributeId::new("rope_theta").unwrap(),
                SemanticValue::Rational(CanonicalRational::new(rope_theta, 1).unwrap()),
            ),
            (
                AttributeId::new("attention_scale").unwrap(),
                SemanticValue::Rational(CanonicalRational::new(1, 1).unwrap()),
            ),
            (
                AttributeId::new("sliding_window_tokens").unwrap(),
                SemanticValue::Unsigned(window),
            ),
            (
                AttributeId::new("rope_interleaved").unwrap(),
                SemanticValue::Bool(false),
            ),
            (
                AttributeId::new("value_rms_norm").unwrap(),
                SemanticValue::Bool(true),
            ),
            (
                AttributeId::new("attention_k_eq_v").unwrap(),
                SemanticValue::Bool(k_eq_v),
            ),
            (
                AttributeId::new("causal").unwrap(),
                SemanticValue::Bool(true),
            ),
            (
                AttributeId::new("layer_index").unwrap(),
                SemanticValue::Unsigned(0),
            ),
        ])
    }

    pub(super) fn goal_shape(
        query_heads: u64,
        key_value_heads: u64,
        head_dim: u64,
        maximum_context_tokens: u64,
    ) -> CausalAttentionShape {
        let query_features = query_heads * head_dim;
        let kv_features = key_value_heads * head_dim;
        CausalAttentionShape {
            int8_kv: false,
            hidden_size: query_features,
            query_heads,
            key_value_heads,
            head_dim,
            query_features,
            query_projection_features: query_features,
            kv_features,
            rope_dim: head_dim,
            rope_frequency_denominator: head_dim,
            rope_pair_offset: head_dim / 2,
            maximum_context_tokens,
            epsilon: 1e-6,
            rope_theta: 10_000.0,
            attention_scale: 1.0_f32 / (head_dim as f32).sqrt(),
            sliding_window_tokens: 0,
            rope_interleaved: false,
            output_gate: false,
            value_rms_norm: false,
            attention_k_eq_v: false,
            post_attention_norm: false,
            qsa: false,
            qsa_prefill: false,
            group_mask: None,
            mxfp8: false,
        }
    }

    fn select_native_path(
        shape: CausalAttentionShape,
        active_tokens: u64,
        sequence_tokens: u64,
    ) -> Result<CausalAttentionKernelPath, String> {
        CausalAttentionKernelPath::select(
            AttentionExecutionPolicy::NativeAdaptive,
            shape,
            active_tokens,
            sequence_tokens,
        )
    }

    #[cfg(feature = "vllm-marlin")]
    fn quantization_formats(ids: &[&str]) -> BTreeSet<QuantizationFormatId> {
        ids.iter()
            .map(|id| QuantizationFormatId::new(*id).unwrap())
            .collect()
    }

    #[cfg(feature = "vllm-marlin")]
    #[test]
    fn causal_projection_weight_abi_is_exact_and_rejects_source_fp8() {
        assert_eq!(
            causal_projection_weight_abi(&BTreeSet::new()).unwrap(),
            CausalProjectionWeightAbi::F16
        );
        for (format, expected) in [
            (
                MARLIN_FP8_QUANTIZATION_FORMAT_ID,
                CausalProjectionWeightAbi::MarlinFp8,
            ),
            (
                MARLIN_FP8_GROUP128_QUANTIZATION_FORMAT_ID,
                CausalProjectionWeightAbi::MarlinFp8,
            ),
            (
                GPTQ_MARLIN_QUANTIZATION_FORMAT_ID,
                CausalProjectionWeightAbi::GptqMarlinInt4,
            ),
            (
                COMPRESSED_TENSORS_MARLIN_QUANTIZATION_FORMAT_ID,
                CausalProjectionWeightAbi::CompressedTensorsMarlinInt4,
            ),
            (
                COMPRESSED_TENSORS_MARLIN_SYMMETRIC_QUANTIZATION_FORMAT_ID,
                CausalProjectionWeightAbi::CompressedTensorsMarlinSymmetricInt4,
            ),
        ] {
            assert_eq!(
                causal_projection_weight_abi(&quantization_formats(&[format])).unwrap(),
                expected
            );
        }

        let source_fp8 =
            quantization_formats(&["quantization.safetensors.fp8-e4m3-block-grid-inverse-scale"]);
        let error = causal_projection_weight_abi(&source_fp8).unwrap_err();
        assert!(error.contains("is not admitted"), "{error}");

        let multiple = quantization_formats(&[
            MARLIN_FP8_QUANTIZATION_FORMAT_ID,
            GPTQ_MARLIN_QUANTIZATION_FORMAT_ID,
        ]);
        let error = causal_projection_weight_abi(&multiple).unwrap_err();
        assert!(error.contains("more than one"), "{error}");
    }

    #[cfg(feature = "vllm-marlin")]
    #[test]
    fn causal_projection_abi_rejects_fp8_int4_mixing() {
        assert_eq!(
            causal_projection_abi([CausalProjectionWeightAbi::F16; 4]).unwrap(),
            CausalProjectionAbi::F16
        );
        assert_eq!(
            causal_projection_abi([
                CausalProjectionWeightAbi::MarlinFp8,
                CausalProjectionWeightAbi::F16,
                CausalProjectionWeightAbi::MarlinFp8,
                CausalProjectionWeightAbi::F16,
            ])
            .unwrap(),
            CausalProjectionAbi::MarlinFp8
        );
        assert_eq!(
            causal_projection_abi([
                CausalProjectionWeightAbi::GptqMarlinInt4,
                CausalProjectionWeightAbi::CompressedTensorsMarlinSymmetricInt4,
                CausalProjectionWeightAbi::F16,
                CausalProjectionWeightAbi::F16,
            ])
            .unwrap(),
            CausalProjectionAbi::MarlinInt4
        );
        let error = causal_projection_abi([
            CausalProjectionWeightAbi::MarlinFp8,
            CausalProjectionWeightAbi::GptqMarlinInt4,
        ])
        .unwrap_err();
        assert!(error.contains("cannot mix FP8 and INT4"), "{error}");
    }

    #[cfg(feature = "vllm-marlin")]
    #[test]
    fn causal_marlin_replay_identity_distinguishes_all_weight_abis() {
        let fp8 = marlin_projection_replay_tag(MarlinF16WeightType::E4M3Fn);
        let compressed_tensors = marlin_projection_replay_tag(MarlinF16WeightType::U4);
        let gptq = marlin_projection_replay_tag(MarlinF16WeightType::U4B8);
        assert_eq!(fp8, "marlin-fp8-e4m3fn");
        assert_eq!(compressed_tensors, "compressed-tensors-marlin-u4-zp");
        assert_eq!(gptq, "gptq-marlin-u4b8");
        assert_ne!(fp8, compressed_tensors);
        assert_ne!(fp8, gptq);
        assert_ne!(compressed_tensors, gptq);
    }

    #[cfg(feature = "vllm-marlin")]
    #[test]
    fn causal_marlin_replay_identity_includes_fp8_group_size() {
        let weight = |group_size| SharedProjectionWeight::Marlin {
            packed_region: 0,
            scales_region: 1,
            zero_points_region: None,
            group_size,
            weight_type: MarlinF16WeightType::E4M3Fn,
        };
        let channelwise = weight(-1)
            .bind_replay_abi(CudaCommandReplayKeyBuilder::new("test", "causal"))
            .finish();
        let group128 = weight(128)
            .bind_replay_abi(CudaCommandReplayKeyBuilder::new("test", "causal"))
            .finish();
        assert_ne!(channelwise, group128);
    }

    #[test]
    fn scratch_estimator_and_layout_are_identical() {
        let shape = CausalAttentionShape::from_attributes(&attributes(true)).unwrap();
        let layout = ScratchLayout::new(
            shape,
            17,
            CausalProjection::F16,
            AttentionExecutionPolicy::NativeAdaptive,
        )
        .unwrap();
        let bindings = BindingLayout::new(shape, 3).unwrap();
        assert_eq!(
            layout.required_bytes,
            17 * shape.scratch_bytes_per_token().unwrap() + shape.vllm_scratch_bytes().unwrap()
        );
        assert_eq!(
            bindings.required_bytes,
            3 * shape.binding_slot_bytes().unwrap()
        );
        assert_eq!(bindings.binding_offset(0).unwrap(), 0);
        assert_eq!(
            bindings.binding_offset(2).unwrap(),
            2 * shape.binding_slot_bytes().unwrap()
        );
        assert_eq!(shape.maximum_pages().unwrap(), 64);
        let transformed = ScratchLayout::new(
            shape,
            17,
            CausalProjection::Native {
                transform_bytes_per_token: 1024 * 4,
            },
            AttentionExecutionPolicy::NativeAdaptive,
        )
        .unwrap();
        assert_eq!(
            transformed.required_bytes,
            layout.required_bytes + 17 * 1024 * 4
        );
        assert!(transformed.transform_workspace.is_some());
    }

    #[test]
    fn mxfp8_attention_workspace_covers_padded_scale_tiles_for_each_projection() {
        let shape = CausalAttentionShape::from_attributes(&attributes(true)).unwrap();
        let projection = CausalProjection::Mxfp8 {
            compact: [true; 4],
            max_width: 4096,
        };
        for rows in [1u64, 127, 128, 129] {
            let layout = ScratchLayout::new(
                shape,
                rows,
                projection,
                AttentionExecutionPolicy::NativeAdaptive,
            )
            .unwrap();
            for width in [2048u64, 4096] {
                let [data, scales] = layout.mxfp8_pointers(0, rows as i32, width as i32).unwrap();
                assert_eq!(scales - data, rows * width);
                assert!(scales + rows.div_ceil(128) * 128 * (width / 32) <= layout.normalized);
            }
        }
    }

    #[cfg(feature = "vllm-marlin")]
    #[test]
    fn l40s_marlin_workspace_keeps_causal_scratch_estimator_and_layout_identical() {
        let shape = CausalAttentionShape::from_attributes(&attributes(true)).unwrap();
        let runtime = MarlinProjectionRuntime {
            multiprocessor_count: 142,
            device_ordinal: 0,
        };
        let raw_workspace_bytes = runtime.workspace_bytes().unwrap();
        assert_eq!(raw_workspace_bytes, 568);
        let reserved_workspace_bytes = aligned_bytes(raw_workspace_bytes, 1).unwrap();
        assert_eq!(reserved_workspace_bytes, 576);

        let projection = CausalProjection::MarlinFp8 { runtime };
        assert_eq!(
            projection.workspace_reservation_bytes().unwrap(),
            reserved_workspace_bytes
        );
        let total_tokens = 1;
        let layout = ScratchLayout::new(
            shape,
            total_tokens,
            projection,
            AttentionExecutionPolicy::Portable,
        )
        .unwrap();
        let expected =
            reserved_workspace_bytes + shape.scratch_bytes_per_token().unwrap() * total_tokens;
        assert_eq!(layout.required_bytes, expected);
    }

    #[test]
    fn portable_policy_omits_native_partition_scratch() {
        let shape = CausalAttentionShape::from_attributes(&attributes(true)).unwrap();
        let portable = ScratchLayout::new(
            shape,
            17,
            CausalProjection::F16,
            AttentionExecutionPolicy::Portable,
        )
        .unwrap();
        let native = ScratchLayout::new(
            shape,
            17,
            CausalProjection::F16,
            AttentionExecutionPolicy::NativeAdaptive,
        )
        .unwrap();
        assert!(portable.vllm.is_none());
        assert_eq!(
            portable.required_bytes,
            17 * shape.scratch_bytes_per_token().unwrap()
        );
        assert_eq!(
            native.required_bytes - portable.required_bytes,
            shape.vllm_scratch_bytes().unwrap()
        );
    }

    #[test]
    fn chunked_prefill_state_tracks_the_source_frontier() {
        let shape = CausalAttentionShape::from_attributes(&attributes(true)).unwrap();
        let chunk_state = shape.physical_state_bytes(3).unwrap();
        let full_prompt_state = shape.physical_state_bytes(128).unwrap();

        assert_ne!(chunk_state, full_prompt_state);
        assert_eq!(
            shape
                .physical_state_bytes_for_source_frontier(3, 128)
                .unwrap(),
            chunk_state
        );
        assert!(shape
            .physical_state_bytes_for_source_frontier(129, 128)
            .is_err());
    }

    #[test]
    fn fixed_execution_capacity_shape_uses_stable_limit_and_preserves_model_semantics() {
        let model = CausalAttentionShape::from_attributes(&attributes(true)).unwrap();
        let bounded = model
            .with_execution_context_limit(
                CausalDecodeAttentionGrouping::FixedExecutionCapacity,
                Some(2_048),
            )
            .unwrap();
        assert_eq!(
            bounded.maximum_context_tokens,
            model.maximum_context_tokens.min(2_048)
        );
        assert_eq!(bounded.rope_theta, model.rope_theta);
        for grouping in [
            CausalDecodeAttentionGrouping::Contiguous,
            CausalDecodeAttentionGrouping::Indexed,
            CausalDecodeAttentionGrouping::FixedCapacity,
        ] {
            assert_eq!(
                model
                    .with_execution_context_limit(grouping, Some(0))
                    .unwrap(),
                model
            );
            assert_eq!(
                model
                    .with_execution_context_limit(grouping, Some(512))
                    .unwrap(),
                model
            );
        }
        assert_eq!(
            model
                .with_execution_context_limit(
                    CausalDecodeAttentionGrouping::FixedExecutionCapacity,
                    None,
                )
                .unwrap(),
            model
        );
        assert_eq!(
            model
                .with_execution_context_limit(
                    CausalDecodeAttentionGrouping::FixedExecutionCapacity,
                    Some(usize::MAX),
                )
                .unwrap(),
            model
        );
        assert!(model
            .with_execution_context_limit(
                CausalDecodeAttentionGrouping::FixedExecutionCapacity,
                Some(0),
            )
            .is_err());
        let local = CausalAttentionShape::from_attributes_for_execution(
            &gemma4_attributes(false),
            CausalAttentionSemantics::Gemma4,
            CausalDecodeAttentionGrouping::FixedExecutionCapacity,
            Some(512),
            false,
        )
        .unwrap();
        assert_eq!(local.maximum_context_tokens, 512);
        assert_eq!(local.sliding_window_tokens, 1_024);
        let mut malformed = gemma4_attributes(false);
        malformed.insert(
            AttributeId::new("maximum_context_tokens").unwrap(),
            SemanticValue::Unsigned(512),
        );
        assert!(CausalAttentionShape::from_attributes_for_execution(
            &malformed,
            CausalAttentionSemantics::Gemma4,
            CausalDecodeAttentionGrouping::FixedExecutionCapacity,
            Some(256),
            false,
        )
        .is_err());
    }

    #[test]
    fn fixed_execution_capacity_layout_and_topology_share_the_execution_ceiling() {
        let model = goal_shape(24, 4, 256, 262_144);
        let bounded = model
            .with_execution_context_limit(
                CausalDecodeAttentionGrouping::FixedExecutionCapacity,
                Some(2_048),
            )
            .unwrap();
        let long = model
            .with_execution_context_limit(
                CausalDecodeAttentionGrouping::FixedExecutionCapacity,
                Some(4_096),
            )
            .unwrap();
        let binding = BindingLayout::new(bounded, 32).unwrap();
        assert!(binding.required_bytes < BindingLayout::new(model, 32).unwrap().required_bytes);
        assert_eq!(
            bounded.maximum_pages().unwrap(),
            bounded.physical_state_bytes(2_048).unwrap() / VNEXT_KV_PAGE_BYTES
        );
        assert!(CausalAttentionReplayEnvelope::new(
            bounded,
            CausalAttentionKernelPath::VllmAddressedDecodeV2,
            2_049,
        )
        .is_err());
        assert!(CausalAttentionReplayEnvelope::new(
            long,
            CausalAttentionKernelPath::VllmAddressedDecodeV2,
            2_049,
        )
        .is_ok());
        assert!(bounded.vllm_scratch_bytes().unwrap() < long.vllm_scratch_bytes().unwrap());
        #[cfg(feature = "vllm-paged-attn-v2")]
        {
            let topology = |shape, sequence| {
                reusable_fixed_attention_topology_from_rows(
                    AttentionExecutionPolicy::NativeAdaptive,
                    shape,
                    &[CausalAttentionTopologyRow {
                        active_tokens: 1,
                        sequence_tokens: sequence,
                    }; 32],
                )
                .unwrap()
                .unwrap()
            };
            let first = topology(bounded, 511);
            for frontier in [512, 513, 2_047, 2_048] {
                assert_eq!(first, topology(bounded, frontier));
            }
            assert_ne!(first, topology(long, 513));
            assert!(reusable_fixed_attention_topology_from_rows(
                AttentionExecutionPolicy::NativeAdaptive,
                bounded,
                &[CausalAttentionTopologyRow {
                    active_tokens: 1,
                    sequence_tokens: 2_049
                }; 32],
            )
            .is_err());
            assert!(topology(long, 4_096) != first);
        }
        assert_ne!(
            execution_context_identity(Some(2_048)),
            execution_context_identity(Some(4_096))
        );
        assert_ne!(
            execution_context_identity(None),
            execution_context_identity(Some(2_048))
        );
    }

    #[test]
    fn output_gate_changes_the_typed_query_projection_width() {
        let gated = CausalAttentionShape::from_attributes(&attributes(true)).unwrap();
        let plain = CausalAttentionShape::from_attributes(&attributes(false)).unwrap();
        assert_eq!(
            gated.query_projection_features,
            2 * plain.query_projection_features
        );
        let mut invalid = attributes(true);
        invalid.insert(
            AttributeId::new("query_projection_features").unwrap(),
            SemanticValue::Unsigned(2048),
        );
        assert!(CausalAttentionShape::from_attributes(&invalid).is_err());
    }

    #[test]
    fn packed_dispatch_count_keeps_only_sequence_local_work_per_participant() {
        let v1 = CausalAttentionKernelPath::VllmAddressedDecodeV1;
        let v2 = CausalAttentionKernelPath::VllmAddressedDecodeV2;
        let token_fallback = CausalAttentionKernelPath::TokenMajorFallback;
        let addressed_fallback = CausalAttentionKernelPath::VllmAddressedFallback;

        assert_eq!(physical_dispatch_count([v1], false, false, false, None), 8);
        assert_eq!(
            physical_dispatch_count([v1; 4], false, false, false, None),
            32
        );
        assert_eq!(
            physical_dispatch_count([v1; 4], false, false, true, None),
            12
        );
        assert_eq!(
            physical_dispatch_count([v2; 4], true, false, false, None),
            40
        );
        assert_eq!(
            physical_dispatch_count([v2; 4], true, false, true, None),
            17
        );
        assert_eq!(
            physical_dispatch_count([v1; 32], true, false, true, None),
            72
        );
        assert_eq!(
            physical_dispatch_count([v2; 32], true, false, true, None),
            73
        );
        assert_eq!(physical_dispatch_count([v1], false, true, false, None), 9);
        assert_eq!(
            physical_dispatch_count([v1; 4], false, true, true, None),
            13
        );
        assert_eq!(
            physical_dispatch_count([token_fallback; 4], false, false, false, None),
            32
        );
        assert_eq!(
            physical_dispatch_count([token_fallback; 4], false, false, true, None),
            8
        );
        assert_eq!(
            physical_dispatch_count([token_fallback; 32], false, true, true, None),
            9
        );
        assert_eq!(
            physical_dispatch_count([addressed_fallback; 32], true, false, true, None),
            40
        );
        assert_eq!(
            physical_dispatch_count(
                [token_fallback, addressed_fallback],
                false,
                false,
                true,
                None
            ),
            10
        );
    }

    #[test]
    fn packed_fallback_launch_requires_one_shared_fallback_path() {
        let layout = BindingLayout {
            required_bytes: 1_024,
            slot_bytes: 256,
        };
        let launch = |path, tokens| CausalAttentionLaunch {
            input_region: 0,
            output_region: 1,
            binding_offset: 0,
            packed_token_start: 0,
            packed_query_raw: 0,
            packed_key_raw: 0,
            packed_value_raw: 0,
            packed_query: 0,
            packed_context: 0,
            tokens,
            tokens_i32: tokens as i32,
            sequence_tokens: tokens,
            sequence_tokens_i32: tokens as i32,
            table_entries_i32: 1,
            replay_topology: CausalAttentionReplayTopology::PartitionStable(
                CausalAttentionReplayEnvelope {
                    sequence_capacity_tokens: tokens,
                    table_capacity_entries: 1,
                },
            ),
            path,
            rotary: None,
            group_mask: None,
        };

        let packed = packed_fallback_launch(
            &[
                launch(CausalAttentionKernelPath::TokenMajorFallback, 1),
                launch(CausalAttentionKernelPath::TokenMajorFallback, 4),
            ],
            layout,
        )
        .unwrap()
        .unwrap();
        assert_eq!(packed.token_grid, 4);
        assert_eq!(packed.packed_token_grid, 5);
        assert_eq!(packed.participant_grid, 2);
        assert_eq!(packed.participant_count_i32, 2);
        assert_eq!(packed.binding_slot_bytes, 256);
        assert_eq!(packed.path, CausalAttentionKernelPath::TokenMajorFallback);

        let local = CausalAttentionShape::from_attributes_for(
            &gemma4_attributes(false),
            CausalAttentionSemantics::Gemma4,
        )
        .unwrap()
        .cuda_shape()
        .unwrap();
        let global = CausalAttentionShape::from_attributes_for(
            &gemma4_attributes(true),
            CausalAttentionSemantics::Gemma4,
        )
        .unwrap()
        .cuda_shape()
        .unwrap();
        assert_eq!(grouped_fallback_block_threads(local), Some(64));
        assert_eq!(grouped_fallback_block_threads(global), Some(512));

        assert!(packed_fallback_launch(
            &[
                launch(CausalAttentionKernelPath::TokenMajorFallback, 1),
                launch(CausalAttentionKernelPath::VllmAddressedFallback, 1),
            ],
            layout,
        )
        .unwrap()
        .is_none());
        assert!(packed_fallback_launch(
            &[
                launch(CausalAttentionKernelPath::VllmAddressedDecodeV1, 1),
                launch(CausalAttentionKernelPath::VllmAddressedDecodeV1, 1),
            ],
            layout,
        )
        .unwrap()
        .is_none());
    }

    #[test]
    fn packed_token_ranges_require_one_dense_canonical_span() {
        assert!(validate_packed_token_ranges([(0, 3), (3, 1), (4, 8)], 12).is_ok());
        assert!(validate_packed_token_ranges([(0, 3), (4, 8)], 12).is_err());
        assert!(validate_packed_token_ranges([(0, 3), (3, 0), (3, 9)], 12).is_err());
        assert!(validate_packed_token_ranges([(0, 3), (3, 8)], 12).is_err());
    }

    #[test]
    fn packed_token_offsets_follow_dense_matrix_rows_not_allocation_padding() {
        let shape = goal_shape(3, 1, 10, 128);
        let layout = ScratchLayout::new(
            shape,
            3,
            CausalProjection::F16,
            AttentionExecutionPolicy::NativeAdaptive,
        )
        .unwrap();
        assert_eq!(
            layout
                .token_offset(layout.query_raw, 1, shape.query_projection_features)
                .unwrap(),
            layout.query_raw + 60
        );
        assert_eq!(
            aligned_bytes(
                shape.query_projection_features,
                ElementType::F16.size_bytes()
            )
            .unwrap(),
            64
        );
    }

    #[test]
    fn vllm_page_geometry_covers_goal_model_families() {
        let cases = [
            ("qwen35-dense-or-moe", goal_shape(16, 2, 256, 32_768), 2),
            ("qwen3-moe", goal_shape(32, 4, 128, 32_768), 2),
            ("llama-8b-dense", goal_shape(32, 8, 128, 32_768), 1),
        ];
        for (name, shape, expected_blocks_per_page) in cases {
            let CausalKvLayout::VllmBlocks16 {
                combined_block_bytes,
                blocks_per_page,
            } = shape.kv_layout().unwrap()
            else {
                panic!("{name} did not select the vLLM block layout");
            };
            assert_eq!(
                blocks_per_page, expected_blocks_per_page,
                "{name} blocks/page"
            );
            assert!(combined_block_bytes <= VNEXT_KV_PAGE_BYTES, "{name}");
            assert_eq!(shape.table_entries(17).unwrap(), 2, "{name}");
            for tokens in [1, 15, 16, 17, 31, 32, 33, 127, 128, 129] {
                assert_eq!(
                    shape.physical_state_bytes(tokens).unwrap(),
                    align_up(
                        shape.state_bytes_per_token().unwrap() * tokens,
                        VNEXT_KV_PAGE_BYTES
                    )
                    .unwrap(),
                    "{name} tokens={tokens}"
                );
            }
        }
    }

    #[test]
    fn non_divisible_vllm_block_geometry_uses_token_major_pages() {
        let shape = goal_shape(12, 3, 128, 32_768);
        assert_eq!(shape.kv_layout().unwrap(), CausalKvLayout::TokenMajorPages);
        assert_eq!(
            shape.physical_state_bytes(33).unwrap(),
            align_up(
                shape.state_bytes_per_token().unwrap() * 33,
                VNEXT_KV_PAGE_BYTES
            )
            .unwrap()
        );
        assert_eq!(
            select_native_path(shape, 1, 33).unwrap(),
            CausalAttentionKernelPath::TokenMajorFallback
        );
    }

    #[test]
    fn addressed_blocks_expand_inside_retained_pages() {
        let qwen3 = goal_shape(32, 4, 128, 32_768);
        let layout = qwen3.kv_layout().unwrap();
        let addresses = binding_addresses(layout, 3, &[0x10_0000, 0x20_0000]).unwrap();
        assert_eq!(addresses, vec![0x10_0000, 0x10_0000 + 32 * 1024, 0x20_0000]);
        assert!(binding_addresses(layout, 5, &[0x10_0000, 0x20_0000]).is_err());
    }

    #[test]
    fn qwen35_block_49_to_50_reuses_the_second_half_of_page_25() {
        let qwen35 = goal_shape(16, 2, 256, 4_096);
        let layout = qwen35.kv_layout().unwrap();
        assert_eq!(
            layout,
            CausalKvLayout::VllmBlocks16 {
                combined_block_bytes: 32 * 1024,
                blocks_per_page: 2,
            }
        );
        assert_eq!(qwen35.table_entries(784).unwrap(), 49);
        assert_eq!(qwen35.table_entries(785).unwrap(), 50);
        assert_eq!(
            qwen35.physical_state_bytes(784).unwrap(),
            25 * VNEXT_KV_PAGE_BYTES
        );
        assert_eq!(
            qwen35.physical_state_bytes(785).unwrap(),
            25 * VNEXT_KV_PAGE_BYTES
        );

        let pages = (0..25)
            .map(|index| 0x10_0000 + index * 2 * VNEXT_KV_PAGE_BYTES)
            .collect::<Vec<_>>();
        let before = binding_addresses(layout, 49, &pages).unwrap();
        let after = binding_addresses(layout, 50, &pages).unwrap();
        assert_eq!(before[48], pages[24]);
        assert_eq!(after[48], pages[24]);
        assert_eq!(after[49], pages[24] + 32 * 1024);
        assert_eq!(after[..49], before);

        let payload_bytes =
            BINDING_CONTROL_BYTES + u64::try_from(after.len()).unwrap() * POINTER_BYTES;
        assert_eq!(payload_bytes, 424);
        assert!(payload_bytes <= qwen35.binding_slot_bytes().unwrap());
    }

    #[test]
    fn decode_replay_envelope_is_stable_within_native_partition_topology() {
        let shape = goal_shape(32, 4, 128, 32_768);
        let v1_first = CausalAttentionReplayEnvelope::new(
            shape,
            CausalAttentionKernelPath::VllmAddressedDecodeV1,
            1,
        )
        .unwrap();
        let v1_last = CausalAttentionReplayEnvelope::new(
            shape,
            CausalAttentionKernelPath::VllmAddressedDecodeV1,
            512,
        )
        .unwrap();
        assert_eq!(v1_first, v1_last);
        assert_eq!(v1_first.sequence_capacity_tokens, 512);
        assert_eq!(v1_first.table_capacity_entries, 32);
        assert!(CausalAttentionReplayEnvelope::new(
            shape,
            CausalAttentionKernelPath::VllmAddressedDecodeV1,
            513,
        )
        .is_err());

        let v2_first = CausalAttentionReplayEnvelope::new(
            shape,
            CausalAttentionKernelPath::VllmAddressedDecodeV2,
            513,
        )
        .unwrap();
        let v2_last = CausalAttentionReplayEnvelope::new(
            shape,
            CausalAttentionKernelPath::VllmAddressedDecodeV2,
            1_024,
        )
        .unwrap();
        assert_eq!(v2_first, v2_last);
        assert_eq!(v2_first.sequence_capacity_tokens, 1_024);
        assert_eq!(v2_first.table_capacity_entries, 64);
        assert_ne!(
            v2_last,
            CausalAttentionReplayEnvelope::new(
                shape,
                CausalAttentionKernelPath::VllmAddressedDecodeV2,
                1_025,
            )
            .unwrap()
        );
    }

    #[cfg(feature = "vllm-paged-attn-v2")]
    #[test]
    fn resident_causal_replay_bound_tracks_native_partitions() {
        let shape = goal_shape(16, 2, 256, 4_096);
        let policy = AttentionExecutionPolicy::NativeAdaptive;
        let captured = |sequence_tokens| {
            let path =
                CausalAttentionKernelPath::select(policy, shape, 1, sequence_tokens).unwrap();
            ResidentCausalReplayTopology::CapturedRow {
                path,
                topology: CausalAttentionReplayTopology::new(shape, path, sequence_tokens).unwrap(),
            }
        };
        let v1 = captured(511);
        assert!(v1.accepts(policy, shape, 1, 512).unwrap());
        assert!(!v1.accepts(policy, shape, 1, 513).unwrap());
        let v2 = captured(513);
        assert!(v2.accepts(policy, shape, 1, 1_024).unwrap());
        assert!(!v2.accepts(policy, shape, 1, 1_025).unwrap());
        assert!(!v2.accepts(policy, shape, 1, 512).unwrap());
        assert!(!v2.accepts(policy, shape, 2, 514).unwrap());
        assert!(captured(1_025).accepts(policy, shape, 1, 1_536).unwrap());
    }

    #[cfg(feature = "vllm-paged-attn-v2")]
    #[test]
    fn resident_causal_replay_bound_preserves_fixed_capacity_native_switches() {
        let shape = goal_shape(24, 4, 256, 2_048);
        // Issued only from an actual PreparedBatchDecode::Fixed. A configured
        // fixed grouping with one row does not obtain this authorization.
        let captured = ResidentCausalReplayTopology::FixedCapacity;
        for sequence_tokens in [1, 511, 512, 513, 1_024, 1_025, 2_048] {
            assert!(captured
                .accepts(
                    AttentionExecutionPolicy::NativeAdaptive,
                    shape,
                    1,
                    sequence_tokens,
                )
                .unwrap());
        }
        assert!(captured
            .accepts(AttentionExecutionPolicy::NativeAdaptive, shape, 1, 2_049)
            .is_err());
        assert!(!captured
            .accepts(AttentionExecutionPolicy::Portable, shape, 1, 513)
            .unwrap());
    }

    #[test]
    fn resident_causal_replay_bound_keeps_portable_full_context() {
        let shape = goal_shape(16, 2, 256, 2_048);
        let policy = AttentionExecutionPolicy::Portable;
        let path = CausalAttentionKernelPath::select(policy, shape, 1, 511).unwrap();
        let captured = ResidentCausalReplayTopology::CapturedRow {
            path,
            topology: CausalAttentionReplayTopology::new(shape, path, 511).unwrap(),
        };
        for sequence_tokens in [512, 513, 1_025, 2_048] {
            assert!(captured.accepts(policy, shape, 1, sequence_tokens).unwrap());
        }
        assert!(captured.accepts(policy, shape, 1, 2_049).is_err());
    }

    #[cfg(feature = "vllm-paged-attn-v2")]
    #[test]
    fn reusable_topology_changes_only_at_native_decode_partitions() {
        let shape = goal_shape(16, 2, 256, 4_096);
        let topology = |sequence_tokens| match reusable_attention_topology_from_rows(
            AttentionExecutionPolicy::NativeAdaptive,
            shape,
            1,
            std::iter::once(Ok(CausalAttentionTopologyRow {
                active_tokens: 1,
                sequence_tokens,
            })),
        )
        .unwrap()
        {
            ReusableExecutionTopology::Dynamic(fingerprint) => fingerprint,
            topology => panic!("decode topology must be replayable, got {topology:?}"),
        };

        assert_ne!(topology(512), topology(513));
        assert_eq!(topology(784), topology(785));
        assert_eq!(topology(513), topology(1_024));
        assert_ne!(topology(1_024), topology(1_025));
    }

    #[cfg(feature = "vllm-paged-attn-v2")]
    #[test]
    fn varlen_paths_are_eager_while_portable_fallback_is_replayable() {
        let shape = goal_shape(16, 2, 256, 4_096);
        let topology = |rows: &[(u64, u64)]| {
            reusable_attention_topology_from_rows(
                AttentionExecutionPolicy::NativeAdaptive,
                shape,
                rows.len(),
                rows.iter().map(|&(active_tokens, sequence_tokens)| {
                    Ok(CausalAttentionTopologyRow {
                        active_tokens,
                        sequence_tokens,
                    })
                }),
            )
            .unwrap()
        };

        assert_eq!(
            topology(&[(8, 64)]),
            ReusableExecutionTopology::EagerBoundary
        );
        assert_eq!(
            topology(&[(1, 64), (8, 64)]),
            ReusableExecutionTopology::EagerBoundary
        );
        assert!(matches!(
            reusable_attention_topology_from_rows(
                AttentionExecutionPolicy::Portable,
                shape,
                1,
                std::iter::once(Ok(CausalAttentionTopologyRow {
                    active_tokens: 1,
                    sequence_tokens: 64,
                })),
            )
            .unwrap(),
            ReusableExecutionTopology::Dynamic(_)
        ));
    }

    #[test]
    fn decode_and_fallback_topologies_are_partition_stable() {
        let shape = goal_shape(32, 4, 128, 32_768);
        for path in [
            CausalAttentionKernelPath::VllmAddressedDecodeV1,
            CausalAttentionKernelPath::VllmAddressedDecodeV2,
        ] {
            let sequence_tokens = if path == CausalAttentionKernelPath::VllmAddressedDecodeV1 {
                512
            } else {
                513
            };
            assert!(
                CausalAttentionReplayTopology::new(shape, path, sequence_tokens)
                    .unwrap()
                    .is_partition_stable()
            );
        }

        for path in [
            CausalAttentionKernelPath::TokenMajorFallback,
            CausalAttentionKernelPath::VllmAddressedFallback,
        ] {
            let topology = CausalAttentionReplayTopology::new(shape, path, 64).unwrap();
            assert!(topology.is_partition_stable());
            assert_eq!(
                topology.envelope().sequence_capacity_tokens,
                shape.maximum_context_tokens
            );
        }

        for path in [
            CausalAttentionKernelPath::VllmAddressedVarlen,
            CausalAttentionKernelPath::VllmAddressedVarlenTiled,
        ] {
            assert!(!CausalAttentionReplayTopology::new(shape, path, 64)
                .unwrap()
                .is_partition_stable());
        }
    }

    #[test]
    fn gemma4_fallback_replay_fingerprint_is_stable_across_sequence_frontiers() {
        let fingerprint = |shape, sequence_tokens| match reusable_attention_topology_from_rows(
            AttentionExecutionPolicy::NativeAdaptive,
            shape,
            1,
            std::iter::once(Ok(CausalAttentionTopologyRow {
                active_tokens: 1,
                sequence_tokens,
            })),
        )
        .unwrap()
        {
            ReusableExecutionTopology::Dynamic(fingerprint) => fingerprint,
            topology => panic!("Gemma4 fallback must be replayable, got {topology:?}"),
        };

        for full_attention in [false, true] {
            let shape = CausalAttentionShape::from_attributes_for(
                &gemma4_attributes(full_attention),
                CausalAttentionSemantics::Gemma4,
            )
            .unwrap();
            assert_eq!(fingerprint(shape, 64), fingerprint(shape, 2_048));
        }
    }

    #[test]
    fn kernel_path_records_exact_native_implementation() {
        let shape = goal_shape(16, 4, 256, 32_768);
        assert_eq!(
            select_native_path(shape, 8, 2_048).unwrap(),
            CausalAttentionKernelPath::VllmAddressedVarlenTiled
        );
        assert_eq!(
            select_native_path(shape, 2, 4_000).unwrap(),
            CausalAttentionKernelPath::VllmAddressedVarlen
        );
        assert_eq!(
            select_native_path(shape, 8, 13_000).unwrap(),
            CausalAttentionKernelPath::VllmAddressedFallback
        );
        assert_eq!(
            CausalAttentionKernelPath::VllmAddressedVarlenTiled.native_kernel_id(),
            "ferrum.paged_varlen_attention.vllm_q4_addressed"
        );
        assert_eq!(
            select_native_path(shape, 4, 3_008).unwrap(),
            CausalAttentionKernelPath::VllmAddressedVarlenTiled
        );
        assert_eq!(
            select_native_path(shape, 4, 3_009).unwrap(),
            CausalAttentionKernelPath::VllmAddressedVarlen
        );
        assert_eq!(
            select_native_path(shape, 2, 12_032).unwrap(),
            CausalAttentionKernelPath::VllmAddressedVarlen
        );
        assert_eq!(
            select_native_path(shape, 2, 12_033).unwrap(),
            CausalAttentionKernelPath::VllmAddressedFallback
        );

        let oversized = goal_shape(16, 8, 256, 32_768);
        assert_eq!(
            select_native_path(oversized, 1, 1).unwrap(),
            CausalAttentionKernelPath::TokenMajorFallback
        );
    }

    #[test]
    fn portable_policy_never_selects_optional_vllm_decode() {
        let shape = goal_shape(16, 4, 256, 32_768);
        for sequence_tokens in [1, 512, 513, 32_768] {
            let path = CausalAttentionKernelPath::select(
                AttentionExecutionPolicy::Portable,
                shape,
                1,
                sequence_tokens,
            )
            .unwrap();
            assert!(!matches!(
                path,
                CausalAttentionKernelPath::VllmAddressedDecodeV1
                    | CausalAttentionKernelPath::VllmAddressedDecodeV2
            ));
            assert!(path.native_kernel_id().starts_with("ferrum."));
        }
    }

    #[cfg(feature = "vllm-paged-attn-v2")]
    #[test]
    fn decode_path_selects_vllm_v1_and_v2_without_runtime_env() {
        let shape = goal_shape(16, 4, 256, 32_768);
        let v1 = select_native_path(shape, 1, 512).unwrap();
        let v2 = select_native_path(shape, 1, 513).unwrap();
        assert_eq!(v1, CausalAttentionKernelPath::VllmAddressedDecodeV1);
        assert_eq!(v2, CausalAttentionKernelPath::VllmAddressedDecodeV2);
        assert_eq!(v1.operation(), COMPUTE_VLLM_DECODE_V1_OPERATION);
        assert_eq!(v2.operation(), COMPUTE_VLLM_DECODE_V2_OPERATION);
        assert_eq!(v1.native_kernel_id(), "vllm.paged_attention_v1.addressed");
        assert_eq!(v2.native_kernel_id(), "vllm.paged_attention_v2.addressed");
    }

    #[test]
    fn gemma4_local_and_full_attention_are_typed_and_avoid_incompatible_native_paths() {
        let local = CausalAttentionShape::from_attributes_for(
            &gemma4_attributes(false),
            CausalAttentionSemantics::Gemma4,
        )
        .unwrap();
        assert_eq!(local.head_dim, 256);
        assert_eq!(local.rope_dim, 256);
        assert_eq!(local.rope_frequency_denominator, 256);
        assert_eq!(local.attention_scale, 1.0);
        assert_eq!(local.sliding_window_tokens, 1_024);
        assert!(local.value_rms_norm);
        assert!(local.post_attention_norm);
        assert_eq!(local.kv_layout().unwrap(), CausalKvLayout::TokenMajorPages);
        assert_eq!(
            CausalAttentionKernelPath::select(
                AttentionExecutionPolicy::NativeAdaptive,
                local,
                8,
                2_048,
            )
            .unwrap(),
            CausalAttentionKernelPath::TokenMajorFallback
        );

        let full = CausalAttentionShape::from_attributes_for(
            &gemma4_attributes(true),
            CausalAttentionSemantics::Gemma4,
        )
        .unwrap();
        assert_eq!(full.head_dim, 512);
        assert_eq!(full.rope_dim, 128);
        assert_eq!(full.rope_frequency_denominator, 512);
        assert!(full.attention_k_eq_v);
        assert!(matches!(
            full.kv_layout().unwrap(),
            CausalKvLayout::VllmBlocks16 { .. }
        ));
        for active_tokens in [1, 8] {
            assert_eq!(
                CausalAttentionKernelPath::select(
                    AttentionExecutionPolicy::NativeAdaptive,
                    full,
                    active_tokens,
                    2_048,
                )
                .unwrap(),
                CausalAttentionKernelPath::VllmAddressedFallback
            );
        }
    }

    #[test]
    fn gemma4_attention_rejects_missing_or_inconsistent_semantic_attributes() {
        let mut missing_denominator = gemma4_attributes(true);
        missing_denominator.remove(&AttributeId::new("rope_frequency_denominator").unwrap());
        assert!(CausalAttentionShape::from_attributes_for(
            &missing_denominator,
            CausalAttentionSemantics::Gemma4,
        )
        .is_err());

        let mut denominator_exceeds_head = gemma4_attributes(true);
        denominator_exceeds_head.insert(
            AttributeId::new("rope_frequency_denominator").unwrap(),
            SemanticValue::Unsigned(1_024),
        );
        assert!(CausalAttentionShape::from_attributes_for(
            &denominator_exceeds_head,
            CausalAttentionSemantics::Gemma4,
        )
        .is_err());

        let mut denominator_shorter_than_rope = gemma4_attributes(true);
        denominator_shorter_than_rope.insert(
            AttributeId::new("rope_frequency_denominator").unwrap(),
            SemanticValue::Unsigned(64),
        );
        assert!(CausalAttentionShape::from_attributes_for(
            &denominator_shorter_than_rope,
            CausalAttentionSemantics::Gemma4,
        )
        .is_err());

        let mut oversized_window = gemma4_attributes(false);
        oversized_window.insert(
            AttributeId::new("sliding_window_tokens").unwrap(),
            SemanticValue::Unsigned(262_145),
        );
        assert!(CausalAttentionShape::from_attributes_for(
            &oversized_window,
            CausalAttentionSemantics::Gemma4,
        )
        .is_err());
    }

    #[test]
    fn partial_rope_geometry_preserves_the_declared_attention_semantics() {
        let standard = CausalAttentionShape::from_attributes(&attributes(true)).unwrap();
        assert_eq!(standard.head_dim, 128);
        assert_eq!(standard.rope_dim, 64);
        assert_eq!(standard.cuda_shape().unwrap().rope_pair_offset, 32);
        assert_eq!(
            standard.cuda_shape().unwrap().rope_frequency_denominator,
            64
        );
        let proportional = CausalAttentionShape::from_attributes_for(
            &gemma4_attributes(true),
            CausalAttentionSemantics::Gemma4,
        )
        .unwrap();
        assert_eq!(proportional.head_dim, 512);
        assert_eq!(proportional.rope_dim, 128);
        assert_eq!(proportional.cuda_shape().unwrap().rope_pair_offset, 256);
        assert_eq!(
            proportional
                .cuda_shape()
                .unwrap()
                .rope_frequency_denominator,
            512
        );
    }
}

#[cfg(test)]
#[path = "causal_attention_rotary_tests.rs"]
mod rotary_tests;
