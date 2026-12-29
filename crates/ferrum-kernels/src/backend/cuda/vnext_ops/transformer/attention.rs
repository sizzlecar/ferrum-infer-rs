//! CUDA provider for the standard recurrent gated-delta attention operation.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use cudarc::cublas::CudaBlas;
use cudarc::driver::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
#[cfg(feature = "vllm-marlin")]
use ferrum_runtime::PhysicalWeightLayout;
use ferrum_runtime::{
    AttributeId, BatchedOperationInvocation, CapabilityId, CheckpointBoundaryConstraint,
    CheckpointCompletedInputCapture, CheckpointInputDependency, CheckpointPartitionNumerics,
    ContractVersion, DeviceBatchingForm, DeviceReusableExecutionTopologyFingerprint, DeviceRuntime,
    DynamicStorageAllocator, DynamicStorageProfile, DynamicStorageRequirement, DynamicStorageView,
    ElementType, EncodedDeviceOperation, EncodedReusableExecutionBindings,
    GatedDeltaDecayParameterization, GatedDeltaExecutionCapabilities, GatedDeltaExecutionForm,
    GatedDeltaExecutionPreference, GatedDeltaValueHeadMapping, OperationContract, OperationFailure,
    OperationInvocation, OperationProvider, OperationProviderDescriptor, OperationResourceEstimate,
    OperationResourceEstimateRequest, OperationResourceEstimator, ProfilePhase,
    ProviderCheckpointCapability, ProviderCheckpointContract, ProviderCheckpointStateLayout,
    ProviderCheckpointStatePort, ProviderId, ProviderWorkspaceRequirement,
    ProviderWorkspaceReusePolicy, ProviderWorkspaceScope, ProviderWorkspaceSizeFormula,
    QuantizationFormatId, ResolvedTensorLayout, ResolvedValueBinding, ResolvedValueRole,
    ReusableExecutionTopology, ReusableExecutionTopologyRequest, ReusableExecutionValueAddress,
    ReusableExecutionWorkspaceAddress, SemanticValue, VNextError, WeightFormatId,
    GATED_DELTA_EXECUTION_FORM_SELECTOR_VERSION,
};
use sha2::{Digest, Sha256};

use super::replay_encoding::{Encoding, EncodingTarget};
use super::{
    attach_invocation_binding, contiguous_bindings, ensure_estimator_request, estimate,
    launch_gemm_f16, provider_failure, ProjectionWeightSupport,
};
#[cfg(feature = "vllm-marlin")]
use super::{
    marlin_fp8_weights::{
        resolve_marlin_fp8_layout, resolve_marlin_fp8_weight, MARLIN_FP8_CHANNELWISE_GROUP_SIZE,
    },
    moe_weights::{
        resolve_compressed_tensors_marlin_layout, resolve_dense_f16_layout_region,
        COMPRESSED_TENSORS_MARLIN_CAPABILITY_ID, COMPRESSED_TENSORS_MARLIN_QUANTIZATION_FORMAT_ID,
        COMPRESSED_TENSORS_MARLIN_WEIGHT_FORMAT_ID,
    },
    MarlinProjectionRuntime,
};
#[cfg(feature = "vllm-marlin")]
use crate::backend::cuda::vllm_marlin::MarlinF16WeightType;
use crate::backend::cuda::vnext_ops::{
    binding, contiguous_region, contiguous_token_region, contract_error,
    implementation_fingerprint, DENSE_SAFETENSORS_FORMAT_ID, THREADS_PER_BLOCK,
    VALUE_ALIGNMENT_BYTES,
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

mod candidate_scan;
mod chunked_scan;
#[cfg(ferrum_native_flashinfer_gdn)]
mod fused_prefill;
mod mxfp8_qkvzba;
mod native_projection;
mod precision;
pub(in crate::backend::cuda::vnext_ops) mod segment_bindings;
use super::q8act_attention::PreparedAttentionProjections;
use crate::backend::cuda::vnext_ops::native_blocks::q8act::Q8ActKernels;
use crate::backend::cuda::vnext_ops::native_blocks::{weights, CudaNativeBlockKernels};
use ferrum_runtime::{ProjectionRole, Q8ActAttentionProfile};
use precision::AttentionPrecision;
const PREPARE_FUNCTION: &str =
    "linear_attention_prepare_varlen_packed_qkvzba_f16_params_f32_state_f16_z_f16_indirect";
const PREPARE_NEGATIVE_RATE_FUNCTION: &str =
    "vnext_linear_attention_prepare_negative_rate_f16_indirect";
const CONV_STATE_COMMIT_FUNCTION: &str = "recurrent_conv_state_commit_f16_indirect";
const QK_NORM_FUNCTION: &str = "linear_attention_qk_l2norm_f32";
const DELTA_FUNCTION: &str = "recurrent_gated_delta_rule_varlen_f32_indirect";
const DELTA_TILED_FUNCTION: &str = "recurrent_gated_delta_rule_varlen_tiled16_f32_indirect";
const DELTA_INTERLEAVED_FUNCTION: &str = "vnext_gated_delta_varlen_interleaved_f32_indirect";
const DELTA_TILED_INTERLEAVED_FUNCTION: &str =
    "vnext_gated_delta_varlen_tiled16_interleaved_f32_indirect";
const GATED_NORM_FUNCTION: &str = "gated_rms_norm_f16_z_f32_weight";
const GATED_NORM_F16_FUNCTION: &str = "gated_rms_norm_f16_z_f32_weight_to_f16";
const F32_TO_F16_FUNCTION: &str = "f32_to_activation_f16";
#[cfg(feature = "vllm-marlin")]
const PROJECTION_STITCH_FUNCTION: &str = "projection_stitch_f16";

const SCRATCH_ALIGNMENT: u64 = 16;
const CONTROL_BASE_BYTES: u64 = 16;
const CONTROL_BYTES_PER_SEQUENCE: u64 = 16;
const STATE_BINDING_SLOT_BYTES: u64 = 16;

pub(in crate::backend::cuda::vnext_ops) struct CudaGatedDeltaRecurrentAttentionProvider {
    descriptor: OperationProviderDescriptor,
    precision: AttentionPrecision,
    execution_capabilities: GatedDeltaExecutionCapabilities,
    functions: AttentionFunctions,
    #[cfg(feature = "vllm-marlin")]
    projection_runtime: Option<MarlinProjectionRuntime>,
}

#[derive(Clone)]
struct AttentionFunctions {
    participant_prefill: bool,
    ordered_rows: super::ordered_rows::OrderedRows,
    bf16_gemv: super::bf16_gemv::Bf16Gemv,
    mxfp8: Option<super::mxfp8::RoundActivations>,
    weight_support: ProjectionWeightSupport,
    candidates: Option<candidate_scan::Functions>,
    native: CudaNativeBlockKernels,
    q8act: Option<Q8ActKernels>,

    upstream: Option<Arc<super::q8act_attention::upstream::Runtime>>,
    rms_norm: CudaFunction,
    prepare: CudaFunction,
    prepare_negative_rate: CudaFunction,
    conv_state_commit: CudaFunction,
    qk_norm: CudaFunction,
    chunked_scan: Option<chunked_scan::Functions>,
    #[cfg(ferrum_native_flashinfer_gdn)]
    bf16_prefill: Option<fused_prefill::Functions>,
    delta: CudaFunction,
    delta_tiled: CudaFunction,
    delta_decode128: Option<CudaFunction>,
    delta_interleaved: CudaFunction,
    delta_tiled_interleaved: CudaFunction,
    gated_norm: CudaFunction,
    gated_norm_f16: CudaFunction,
    f32_to_f16: CudaFunction,
    residual_add: CudaFunction,
    #[cfg(feature = "vllm-marlin")]
    projection_stitch: CudaFunction,
}

impl CudaGatedDeltaRecurrentAttentionProvider {
    pub(in crate::backend::cuda::vnext_ops) fn new_upstream(
        runtime: &CudaDeviceRuntime,
        prefill: bool,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::with_precision(
            runtime,
            if prefill {
                AttentionPrecision::F32MasterUpstreamPrefill
            } else {
                AttentionPrecision::F32MasterUpstream
            },
        )
    }
    pub(in crate::backend::cuda::vnext_ops) fn new_upstream_extra(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::with_precision(runtime, AttentionPrecision::F32MasterUpstreamExtraPrefill)
    }

    pub(in crate::backend::cuda::vnext_ops) fn new_upstream_extra_prefill(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::with_precision(
            runtime,
            AttentionPrecision::F32MasterUpstreamExtraLargePrefill,
        )
    }

    pub(in crate::backend::cuda::vnext_ops) fn new_upstream_extra_all_rows(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::with_precision(runtime, AttentionPrecision::F32MasterUpstreamExtraAllRows)
    }

    pub(in crate::backend::cuda::vnext_ops) fn new_upstream_q6_f16(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::with_precision(runtime, AttentionPrecision::F32MasterUpstreamQ6F16)
    }

    pub(in crate::backend::cuda::vnext_ops) fn new_g32_mmq_prefill(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::with_precision(runtime, AttentionPrecision::F32MasterG32MmqPrefill)
    }
    pub(in crate::backend::cuda::vnext_ops) fn new_q8act(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::with_precision(runtime, AttentionPrecision::F32MasterQ8Act)
    }
    pub(in crate::backend::cuda::vnext_ops) fn new(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::with_precision(runtime, AttentionPrecision::F16)
    }

    pub(in crate::backend::cuda::vnext_ops) fn new_dense_f16(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::with_precision_and_weights(
            runtime,
            AttentionPrecision::F16,
            ProjectionWeightSupport::DenseF16,
        )
    }

    pub(in crate::backend::cuda::vnext_ops) fn new_dense_bf16(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::with_precision_and_weights(
            runtime,
            AttentionPrecision::Bf16,
            ProjectionWeightSupport::DenseBf16,
        )
    }

    pub(in crate::backend::cuda::vnext_ops) fn new_sigmoid_block_bf16(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::with_precision_and_weights(
            runtime,
            AttentionPrecision::Bf16SigmoidBlock,
            ProjectionWeightSupport::DenseBf16,
        )
    }

    #[cfg(ferrum_native_flashinfer_gdn)]
    pub(in crate::backend::cuda::vnext_ops) fn new_bf16_gdn_prefill(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::with_precision_and_weights(
            runtime,
            AttentionPrecision::Bf16GdnPrefill,
            ProjectionWeightSupport::DenseBf16,
        )
    }

    pub(in crate::backend::cuda::vnext_ops) fn new_candidate(
        runtime: &CudaDeviceRuntime,
        f32_master: bool,
        dense_only: bool,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::with_precision_and_weights(
            runtime,
            if f32_master {
                AttentionPrecision::CandidateF32Master
            } else {
                AttentionPrecision::CandidateF16
            },
            if dense_only {
                ProjectionWeightSupport::DenseF16
            } else {
                ProjectionWeightSupport::LegacyFormats
            },
        )
    }

    pub(in crate::backend::cuda::vnext_ops) fn new_f32_master(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::with_precision(runtime, AttentionPrecision::F32Master)
    }

    pub(in crate::backend::cuda::vnext_ops) fn new_f32_master_gguf_f16_projections(
        runtime: &CudaDeviceRuntime,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::with_precision(runtime, AttentionPrecision::F32MasterGgufF16Projections)
    }

    fn with_precision(
        runtime: &CudaDeviceRuntime,
        precision: AttentionPrecision,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::with_precision_and_weights(runtime, precision, ProjectionWeightSupport::LegacyFormats)
    }

    fn with_precision_and_weights(
        runtime: &CudaDeviceRuntime,
        precision: AttentionPrecision,
        weight_support: ProjectionWeightSupport,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        let contract = precision.contract().map_err(contract_error)?;
        let delta_module = runtime
            .context()
            .load_module(Ptx::from_src(crate::ptx::GATED_DELTA_RULE.to_owned()))
            .map_err(|error| CudaDeviceRuntimeError::driver("gated delta module", error))?;
        let chunked_scan = chunked_scan::Functions::load(runtime, precision, &delta_module)?;
        let execution_capabilities = chunked_scan::Functions::capabilities(chunked_scan.is_some())?;
        let capability = CapabilityId::new(precision.capability()).map_err(contract_error)?;
        if !runtime.descriptor().capabilities.contains(&capability) {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA runtime does not advertise recurrent gated-delta attention",
            ));
        }

        let source = include_str!("attention.rs");
        let mut provider_fingerprint_parts = vec![
            source.as_bytes(),
            include_bytes!("../transformer.rs"),
            include_bytes!("prefill_projection.rs"),
            if weight_support == ProjectionWeightSupport::DenseF16 {
                &b"explicit-dense-f16"[..]
            } else if weight_support == ProjectionWeightSupport::DenseBf16 {
                &b"explicit-dense-bf16"[..]
            } else {
                &b"legacy-declared-formats"[..]
            },
            precision.operation().as_bytes(),
            include_bytes!("attention/precision.rs"),
            include_bytes!("attention/candidate_scan.rs"),
            include_bytes!("q8act_attention.rs"),
            include_bytes!("replay_encoding.rs"),
            include_bytes!("../native_blocks/q8act.rs"),
            include_bytes!("gguf_f16_projection.rs"),
            include_bytes!("attention/native_projection.rs"),
            include_bytes!("native_matrix.rs"),
            include_bytes!("attention/segment_bindings.rs"),
            include_bytes!("segment_bindings/state_addresses.rs"),
            include_bytes!("segment_bindings.rs"),
            include_bytes!("../native_blocks.rs"),
            include_bytes!("../native_blocks/linear.rs"),
            include_bytes!("../native_blocks/weights.rs"),
            include_bytes!("../native_blocks/hadamard.rs"),
            crate::ptx::VNEXT_GGUF.as_bytes(),
            crate::ptx::RMS_NORM.as_bytes(),
            crate::ptx::LINEAR_ATTENTION.as_bytes(),
            crate::ptx::GATED_DELTA_RULE.as_bytes(),
            crate::ptx::SANDWICH_NORM.as_bytes(),
            crate::ptx::RESIDUAL_ADD.as_bytes(),
            GATED_DELTA_EXECUTION_FORM_SELECTOR_VERSION.as_bytes(),
        ];
        #[cfg(feature = "vllm-marlin")]
        provider_fingerprint_parts.extend([
            include_str!("marlin_fp8_weights.rs").as_bytes(),
            include_str!("moe_weights.rs").as_bytes(),
            include_str!("../../vllm_marlin.rs").as_bytes(),
            MARLIN_FP8_QUANTIZATION_FORMAT_ID.as_bytes(),
            MARLIN_FP8_GROUP128_QUANTIZATION_FORMAT_ID.as_bytes(),
            COMPRESSED_TENSORS_MARLIN_QUANTIZATION_FORMAT_ID.as_bytes(),
        ]);

        if precision.activation() == ElementType::Bf16 {
            provider_fingerprint_parts.extend([
                include_bytes!("bf16_gemv.rs").as_slice(),
                crate::ptx::DENSE_GEMV_BF16.as_bytes(),
            ]);
        }
        if precision.sigmoid_block() {
            provider_fingerprint_parts.extend([
                include_bytes!("mxfp8.rs").as_slice(),
                include_bytes!("mxfp8_lt.rs").as_slice(),
                include_bytes!("mxfp8_weights.rs").as_slice(),
                include_bytes!("attention/mxfp8_qkvzba.rs").as_slice(),
                include_bytes!("attention/chunked_scan.rs").as_slice(),
                crate::ptx::GATED_DELTA_CHUNK32.as_bytes(),
                if chunked_scan.is_some() {
                    b"chunked-gdn-available"
                } else {
                    b"recurrent-gdn-only"
                },
                crate::ptx::MXFP8_ROUND.as_bytes(),
            ]);
        }
        if precision.upstream() {
            provider_fingerprint_parts.push(
                runtime
                    .q8_projection_weight_preparation()
                    .as_runtime_value()
                    .as_bytes(),
            );
            provider_fingerprint_parts
                .extend(super::q8act_attention::upstream::fingerprint_sources());
            provider_fingerprint_parts.push(
                runtime
                    .q4_mmvq_weight_decode()
                    .as_runtime_value()
                    .as_bytes(),
            );

            provider_fingerprint_parts.push(
                runtime
                    .q5_mmvq_weight_decode()
                    .as_runtime_value()
                    .as_bytes(),
            );
        }
        let participant_prefill = weight_support == ProjectionWeightSupport::DenseF16
            && runtime.participant_prefill_projections();
        let ordered_rows = super::ordered_rows::OrderedRows::load(runtime, participant_prefill)?;
        let [ordered, rules, module] =
            super::ordered_rows::fingerprint_sources(ordered_rows.enabled());
        if participant_prefill {
            provider_fingerprint_parts.push(b"dense-f16-participant-prefill-ordered-v2");
            provider_fingerprint_parts.extend([ordered, rules, module]);
        }
        let provider_fingerprint = if matches!(precision, AttentionPrecision::Bf16GdnPrefill) {
            crate::native_ops::flashinfer_gdn::provider_source_fingerprint()
        } else {
            implementation_fingerprint(&provider_fingerprint_parts)
        };
        let estimator_fingerprint = implementation_fingerprint(&[
            ordered,
            rules,
            runtime
                .q8_projection_weight_preparation()
                .as_runtime_value()
                .as_bytes(),
            source.as_bytes(),
            include_bytes!("../transformer.rs"),
            include_bytes!("q8act_attention.rs"),
            include_bytes!("../native_blocks/q8act.rs"),
            include_bytes!("attention/precision.rs"),
            include_bytes!("attention/candidate_scan.rs"),
            include_bytes!("gguf_f16_projection.rs"),
            include_bytes!("attention/native_projection.rs"),
            include_bytes!("native_matrix.rs"),
            include_bytes!("../native_blocks/weights.rs"),
            include_bytes!("../native_blocks/hadamard.rs"),
            precision.estimator().as_bytes(),
        ]);
        let mut provider_capabilities = BTreeSet::from([capability]);
        let mut accepted_weight_formats =
            BTreeSet::from([
                WeightFormatId::new(DENSE_SAFETENSORS_FORMAT_ID).map_err(contract_error)?
            ]);
        let mut accepted_quantization_formats =
            if weight_support == ProjectionWeightSupport::LegacyFormats {
                super::native_linear::quantization_formats().map_err(contract_error)?
            } else {
                BTreeSet::new()
            };
        if precision.sigmoid_block() && crate::mxfp8_materializer::device_supported(runtime) {
            accepted_quantization_formats.insert(
                QuantizationFormatId::new(crate::mxfp8_materializer::FORMAT)
                    .map_err(contract_error)?,
            );
        }
        if weight_support == ProjectionWeightSupport::LegacyFormats {
            accepted_weight_formats.insert(
                WeightFormatId::new("weight-format.gguf.native-block").map_err(contract_error)?,
            );
        }
        #[cfg(feature = "vllm-marlin")]
        if weight_support == ProjectionWeightSupport::LegacyFormats {
            let marlin_capability =
                CapabilityId::new(MARLIN_FP8_CAPABILITY_ID).map_err(contract_error)?;
            if !runtime
                .descriptor()
                .capabilities
                .contains(&marlin_capability)
            {
                return Err(CudaDeviceRuntimeError::contract(
                    "CUDA runtime does not advertise recurrent-attention Marlin FP8",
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
                    "CUDA runtime does not advertise recurrent-attention compressed-tensors Marlin",
                ));
            }
            provider_capabilities.insert(compressed_tensors_capability);
            accepted_weight_formats
                .insert(WeightFormatId::new(MARLIN_FP8_WEIGHT_FORMAT_ID).map_err(contract_error)?);
            accepted_weight_formats.insert(
                WeightFormatId::new(MARLIN_FP8_GROUP128_WEIGHT_FORMAT_ID)
                    .map_err(contract_error)?,
            );
            accepted_weight_formats.insert(
                WeightFormatId::new(COMPRESSED_TENSORS_MARLIN_WEIGHT_FORMAT_ID)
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
                QuantizationFormatId::new(COMPRESSED_TENSORS_MARLIN_QUANTIZATION_FORMAT_ID)
                    .map_err(contract_error)?,
            );
        }
        let accepted_weight_formats = super::gguf_f16_projection::provider_formats(
            &contract.descriptor().id,
            accepted_weight_formats,
        )
        .map_err(contract_error)?;
        let descriptor = OperationProviderDescriptor::new(
            ProviderId::new(precision.provider()).map_err(contract_error)?,
            contract.descriptor().id.clone(),
            contract
                .descriptor()
                .fingerprint()
                .map_err(contract_error)?,
            provider_fingerprint,
            if precision.candidate_scan() && !precision.candidate_replay() {
                ferrum_runtime::ProviderExecutionSemantics::bitwise_eager_only()
            } else {
                ferrum_runtime::ProviderExecutionSemantics::bitwise_eager_and_replay()
            },
            contract.descriptor().version,
            runtime.descriptor().id.clone(),
            provider_capabilities,
            accepted_weight_formats,
            accepted_quantization_formats,
            candidate_scan::storage_bindings(
                precision.inputs().delta_state + 1,
                precision.candidate_scan(),
            ),
            precision.estimator(),
            ContractVersion::new(1, 0),
            estimator_fingerprint,
        )
        .map_err(contract_error)?;

        // Both durable state tensors are completely committed before the
        // command completion fence. All projection/Hadamard storage is scratch
        // overwritten by the next invocation, including one-token boundaries.
        let storage = DynamicStorageProfile::new(
            DynamicStorageAllocator::LinearArena,
            DynamicStorageView::Contiguous,
        )
        .map_err(contract_error)?;
        let checkpoint = ProviderCheckpointContract::new(
            CheckpointInputDependency::ExactTokenPrefix,
            CheckpointBoundaryConstraint::any_positive(),
            CheckpointPartitionNumerics::CapturedExecutionContinuation,
        )
        .with_completed_input_capture(CheckpointCompletedInputCapture::Supported)
        .with_state_ports(vec![
            ProviderCheckpointStatePort::new(
                ResolvedValueRole::Input,
                precision.inputs().conv_state,
                storage,
                ProviderCheckpointStateLayout::ContiguousBoundaryValue,
            ),
            ProviderCheckpointStatePort::new(
                ResolvedValueRole::Input,
                precision.inputs().delta_state,
                storage,
                ProviderCheckpointStateLayout::ContiguousBoundaryValue,
            ),
        ])
        .map_err(contract_error)?;
        let descriptor = if precision.candidate_scan() {
            candidate_scan::candidate_effects(descriptor, storage)
        } else {
            descriptor.with_checkpoint_capability(ProviderCheckpointCapability::CompletedBoundary(
                checkpoint,
            ))
        };

        let rms_module = runtime
            .context()
            .load_module(Ptx::from_src(crate::ptx::RMS_NORM.to_owned()))
            .map_err(|error| CudaDeviceRuntimeError::driver("attention RMSNorm module", error))?;
        let linear_module = runtime
            .context()
            .load_module(Ptx::from_src(crate::ptx::LINEAR_ATTENTION.to_owned()))
            .map_err(|error| CudaDeviceRuntimeError::driver("linear attention module", error))?;
        let sandwich_module = runtime
            .context()
            .load_module(Ptx::from_src(crate::ptx::SANDWICH_NORM.to_owned()))
            .map_err(|error| CudaDeviceRuntimeError::driver("attention cast module", error))?;
        let residual_module = runtime
            .context()
            .load_module(Ptx::from_src(crate::ptx::RESIDUAL_ADD.to_owned()))
            .map_err(|error| CudaDeviceRuntimeError::driver("attention residual module", error))?;
        let bf16 = precision.activation() == ElementType::Bf16;
        let functions = AttentionFunctions {
            participant_prefill,
            ordered_rows,
            bf16_gemv: super::bf16_gemv::Bf16Gemv::load(runtime, bf16)?,
            mxfp8: precision
                .sigmoid_block()
                .then(|| super::mxfp8::RoundActivations::load(runtime))
                .transpose()?,
            weight_support,
            candidates: if precision.candidate_scan() {
                Some(candidate_scan::Functions::load(
                    &linear_module,
                    &delta_module,
                )?)
            } else {
                None
            },
            native: CudaNativeBlockKernels::load(runtime.context())?,

            upstream: precision
                .upstream()
                .then(|| {
                    super::q8act_attention::upstream::Runtime::new(
                        runtime.context(),
                        descriptor.provider_implementation_fingerprint(),
                        precision.upstream_profile(),
                        runtime.q4_mmvq_weight_decode(),
                        runtime.q5_mmvq_weight_decode(),
                        runtime.q4_shared_weight_decode_counter(),
                        runtime.q5_shared_weight_decode_counter(),
                        runtime.q8_projection_weight_preparation(),
                    )
                })
                .transpose()?,
            q8act: (precision.q8act()
                || matches!(precision, AttentionPrecision::F32MasterG32MmqPrefill))
            .then(|| Q8ActKernels::load_attention(runtime.context()))
            .transpose()?,
            rms_norm: load_function(&rms_module, precision.norm(), "attention RMSNorm")?,
            prepare: load_function(
                &linear_module,
                if precision.sigmoid_block() {
                    "gated_delta_block_prepare_bf16"
                } else if bf16 {
                    "linear_attention_prepare_varlen_packed_qkvzba_bf16_params_f32_state_bf16_z_bf16_indirect"
                } else {
                    PREPARE_FUNCTION
                },
                "attention prepare",
            )?,
            prepare_negative_rate: load_function(
                &linear_module,
                if bf16 {
                    "vnext_linear_attention_prepare_negative_rate_bf16_indirect"
                } else {
                    PREPARE_NEGATIVE_RATE_FUNCTION
                },
                "attention negative-rate prepare",
            )?,
            conv_state_commit: load_function(
                &linear_module,
                if bf16 {
                    "recurrent_conv_state_commit_bf16_indirect"
                } else {
                    CONV_STATE_COMMIT_FUNCTION
                },
                "attention convolution-state commit",
            )?,
            qk_norm: load_function(&linear_module, QK_NORM_FUNCTION, "attention QK norm")?,
            chunked_scan,
            #[cfg(ferrum_native_flashinfer_gdn)]
            bf16_prefill: matches!(precision, AttentionPrecision::Bf16GdnPrefill)
                .then(|| fused_prefill::Functions::new(runtime, &linear_module))
                .transpose()?,
            delta: load_function(&delta_module, DELTA_FUNCTION, "attention delta")?,
            delta_tiled: load_function(
                &delta_module,
                DELTA_TILED_FUNCTION,
                "attention tiled delta",
            )?,
            delta_decode128: bf16
                .then(|| {
                    load_function(
                        &delta_module,
                        "vnext_gated_delta_decode128_f32_indirect",
                        "attention K128 decode",
                    )
                })
                .transpose()?,
            delta_interleaved: load_function(
                &delta_module,
                DELTA_INTERLEAVED_FUNCTION,
                "attention interleaved delta",
            )?,
            delta_tiled_interleaved: load_function(
                &delta_module,
                DELTA_TILED_INTERLEAVED_FUNCTION,
                "attention tiled interleaved delta",
            )?,
            gated_norm: load_function(
                &linear_module,
                if bf16 {
                    "gated_rms_norm_bf16_z_f32_weight"
                } else {
                    GATED_NORM_FUNCTION
                },
                "attention gated norm",
            )?,
            gated_norm_f16: load_function(
                &linear_module,
                if precision.sigmoid_block() {
                    "gated_rms_norm_sigmoid_bf16"
                } else if bf16 {
                    "gated_rms_norm_bf16_z_f32_weight_to_bf16"
                } else {
                    GATED_NORM_F16_FUNCTION
                },
                "attention gated norm activation epilogue",
            )?,
            f32_to_f16: if bf16 {
                load_function(&linear_module, "f32_to_activation_bf16", "attention cast")?
            } else {
                load_function(&sandwich_module, F32_TO_F16_FUNCTION, "attention cast")?
            },
            residual_add: load_function(
                &residual_module,
                precision.residual(),
                "attention residual",
            )?,
            #[cfg(feature = "vllm-marlin")]
            projection_stitch: load_function(
                &linear_module,
                PROJECTION_STITCH_FUNCTION,
                "attention projection stitch",
            )?,
        };
        Ok(Self {
            descriptor,
            precision,
            execution_capabilities,
            functions,
            #[cfg(feature = "vllm-marlin")]
            projection_runtime: (weight_support == ProjectionWeightSupport::LegacyFormats)
                .then(|| MarlinProjectionRuntime::query(runtime))
                .transpose()?,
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

impl OperationResourceEstimator for CudaGatedDeltaRecurrentAttentionProvider {
    fn descriptor(&self) -> &OperationProviderDescriptor {
        &self.descriptor
    }

    fn estimate_resources(
        &self,
        request: OperationResourceEstimateRequest<'_>,
    ) -> Result<OperationResourceEstimate, VNextError> {
        ensure_estimator_request(&self.descriptor, &request, self.precision.operation())?;
        let q8act = self
            .precision
            .q8act()
            .then(|| {
                PreparedAttentionProjections::prepare(
                    Q8ActAttentionProfile::GatedDelta,
                    request.values(),
                )
            })
            .transpose()
            .map_err(invalid_plan)?;

        let q8act = if let Some(runtime) = &self.functions.upstream {
            Some(
                PreparedAttentionProjections::prepare_upstream(
                    Q8ActAttentionProfile::GatedDelta,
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
        let shape = AttentionShape::from_attributes(request.attributes()).map_err(invalid_plan)?;
        let projection = AttentionProjection::from_values(
            request.values(),
            self.precision.inputs().projections(),
            shape.mxfp8 && self.precision.sigmoid_block(),
            self.functions.weight_support,
            #[cfg(feature = "vllm-marlin")]
            self.projection_runtime,
        )
        .map_err(invalid_plan)?;
        // The invocation formula rounds the total up to SCRATCH_ALIGNMENT,
        // so adding a whole aligned tile also covers padding before it.
        let tile_reservation = shape.tile_bytes(self.functions.ordered_rows.tiled(8));
        let scratch = ProviderWorkspaceRequirement::from_formula(
            ProviderWorkspaceSizeFormula::affine(
                shape
                    .fixed_scratch_bytes()
                    .and_then(|bytes| {
                        bytes
                            .checked_add(projection.workspace_reservation_bytes()?)
                            .and_then(|bytes| bytes.checked_add(tile_reservation))
                            .and_then(|bytes| bytes.checked_add(pack_slop))
                            .and_then(|bytes| {
                                bytes.checked_add(
                                    q8act
                                        .as_ref()
                                        .map_or(0, PreparedAttentionProjections::fixed_bytes),
                                )
                            })
                            .ok_or_else(|| "attention fixed scratch size overflows".to_owned())
                    })
                    .map_err(invalid_plan)?,
                candidate_scan::scratch_bytes_per_sequence(
                    shape.scratch_bytes_per_sequence().map_err(invalid_plan)?,
                    self.precision.candidate_scan() && !self.precision.candidate_replay(),
                )?,
                shape
                    .scratch_bytes_per_token()
                    .and_then(|bytes| {
                        bytes
                            .checked_add(
                                projection
                                    .staging_bytes_per_token(shape.projection_staging_features())?,
                            )
                            .and_then(|bytes| bytes.checked_add(pack_per_token))
                            .ok_or_else(|| {
                                "attention projection staging estimate overflows".to_owned()
                            })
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
                STATE_BINDING_SLOT_BYTES
                    * if self.precision.candidate_replay() {
                        2
                    } else {
                        1
                    },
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
        );
        let estimate = if self.precision.candidate_scan() && !self.precision.candidate_replay() {
            estimate
        } else {
            estimate.with_binding(binding)
        };
        Ok(match q8act {
            Some(plan) => estimate.with_projection_numerics(plan.into_numerics()),
            None => estimate,
        })
    }
}

impl OperationProvider<CudaDeviceRuntime> for CudaGatedDeltaRecurrentAttentionProvider {
    fn reusable_binding_resources(&self) -> ferrum_runtime::ReusableBindingResources {
        if self.precision.upstream() || self.precision.candidate_scan() {
            ferrum_runtime::ReusableBindingResources::All
        } else {
            ferrum_runtime::ReusableBindingResources::RequestStateAndBinding
        }
    }

    fn reusable_execution_topology(
        &self,
        request: ReusableExecutionTopologyRequest<'_>,
    ) -> Result<ReusableExecutionTopology, VNextError> {
        if self.precision.candidate_scan()
            && !candidate_scan::replay_tokens_supported(
                self.precision,
                request
                    .work_shape()
                    .participant_token_ranges()
                    .iter()
                    .map(|range| range.immediate_tokens()),
            )
        {
            return Ok(ReusableExecutionTopology::EagerBoundary);
        }
        let mut values = (0..self.precision.inputs().conv_state)
            .map(|ordinal| {
                ReusableExecutionValueAddress::captured(ResolvedValueRole::Input, ordinal)
            })
            .collect::<Vec<_>>();
        values.extend([
            ReusableExecutionValueAddress::program_binding(
                ResolvedValueRole::Input,
                self.precision.inputs().conv_state,
            ),
            ReusableExecutionValueAddress::program_binding(
                ResolvedValueRole::Input,
                self.precision.inputs().delta_state,
            ),
            ReusableExecutionValueAddress::captured(ResolvedValueRole::Output, 0),
        ]);
        if self.precision.candidate_scan() {
            values.extend([
                ReusableExecutionValueAddress::program_binding(ResolvedValueRole::Output, 1),
                ReusableExecutionValueAddress::program_binding(ResolvedValueRole::Output, 2),
            ]);
        }
        let mut workspaces = vec![
            ReusableExecutionWorkspaceAddress::Scratch,
            ReusableExecutionWorkspaceAddress::Binding,
        ];
        if self.precision.upstream() {
            workspaces.push(ReusableExecutionWorkspaceAddress::Persistent);
        }
        if request
            .reusable_address_scope(&values, &workspaces)?
            .is_none()
        {
            return Ok(ReusableExecutionTopology::EagerBoundary);
        }
        reusable_attention_topology(&request, self.execution_capabilities, self.precision)
            .map(ReusableExecutionTopology::Dynamic)
            .map_err(invalid_plan)
    }

    fn encode_selected(
        &self,
        invocation: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<EncodedDeviceOperation<CudaDeviceCommand>, OperationFailure> {
        let identity = invocation.participants()[0].identity().clone();
        encode_attention(
            self.descriptor.provider_implementation_fingerprint(),
            &self.functions,
            self.precision,
            self.execution_capabilities,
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
                "cuda.gated_delta_recurrent_attention.encode",
                message.chars().take(2048).collect::<String>(),
                false,
            )
            .expect("core-issued CUDA attention identity must be valid")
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
            self.descriptor.provider_implementation_fingerprint(),
            &self.functions,
            self.precision,
            self.execution_capabilities,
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
                "cuda.gated_delta_recurrent_attention.encode",
                message.chars().take(2048).collect::<String>(),
                false,
            )
            .expect("core-issued CUDA attention identity must be valid")
        })
    }

    fn encode_reusable_execution_bindings(
        &self,
        invocation: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<EncodedReusableExecutionBindings<CudaDeviceCommand>, OperationFailure> {
        let identity = invocation.participants()[0].identity().clone();
        if self.precision.candidate_scan() {
            // Candidate outputs are Step-owned. Keep the complete invocation
            // and revalidate every alias before patching all four live state
            // addresses; the ordinary two-input binding shortcut is insufficient.
            return encode_attention(
                self.descriptor.provider_implementation_fingerprint(),
                &self.functions,
                self.precision,
                self.execution_capabilities,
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
                    "cuda.gated_delta_candidate_scan.bindings",
                    message,
                )
            });
        }
        for participant in invocation.participants() {
            validate_projection_weights(
                self.functions.weight_support,
                participant.bindings(),
                self.precision.inputs().projections(),
                self.precision.sigmoid_block()
                    && super::mxfp8::requested(participant.attributes()).unwrap_or(false),
            )
            .map_err(|message| {
                provider_failure(
                    identity.clone(),
                    "cuda.gated_delta_recurrent_attention.bindings",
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
                    "cuda.gated_delta_recurrent_attention.hybrid_bindings",
                    message,
                )
            })?
            .unwrap_or(false);
        if self.precision.upstream() && !small_hybrid {
            if invocation.program_binding().is_none() {
                // Preserve dynamic-binding placement without a compiled slot.
                return self
                    .encode_selected(invocation)
                    .map(EncodedReusableExecutionBindings::from_operation);
            }
            return encode_attention(
                self.descriptor.provider_implementation_fingerprint(),
                &self.functions,
                self.precision,
                self.execution_capabilities,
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
                    "cuda.attention.upstream_reusable_bindings",
                    message,
                )
            });
        }
        encode_reusable_attention_bindings(invocation, self.precision).map_err(|message| {
            OperationFailure::new(
                identity,
                ProfilePhase::Forward,
                "cuda.gated_delta_recurrent_attention.encode_reusable_bindings",
                message.chars().take(2048).collect::<String>(),
                false,
            )
            .expect("core-issued CUDA attention identity must be valid")
        })
    }
}

fn reusable_attention_topology(
    request: &ReusableExecutionTopologyRequest<'_>,
    execution_capabilities: GatedDeltaExecutionCapabilities,
    precision: AttentionPrecision,
) -> Result<DeviceReusableExecutionTopologyFingerprint, String> {
    if request.operation_id().as_str() != precision.operation() {
        return Err("CUDA recurrent topology received another operation".to_owned());
    }
    let shape = AttentionShape::from_attributes(request.attributes())?;
    let ranges = request.work_shape().participant_token_ranges();
    reusable_attention_topology_for_tokens(
        shape,
        execution_capabilities,
        ranges.len(),
        ranges.iter().map(|range| range.immediate_tokens()),
    )
}

fn reusable_attention_topology_for_tokens<I>(
    shape: AttentionShape,
    execution_capabilities: GatedDeltaExecutionCapabilities,
    participant_count: usize,
    token_counts: I,
) -> Result<DeviceReusableExecutionTopologyFingerprint, String>
where
    I: IntoIterator<Item = u64>,
    I::IntoIter: Clone,
{
    if participant_count == 0 {
        return Err("CUDA recurrent topology has no participants".to_owned());
    }

    const DOMAIN: &[u8] = b"ferrum.cuda.gated-delta.reusable-topology.v1\0";
    let mut digest = Sha256::new();
    digest.update(DOMAIN);
    digest.update((participant_count as u64).to_le_bytes());
    let mut observed_participants = 0_usize;
    let mut total_tokens = 0_u64;
    let token_counts = token_counts.into_iter();
    let execution_form = chunked_scan::select(execution_capabilities, shape, token_counts.clone())?;
    if let GatedDeltaExecutionForm::ChunkedScan(plan) = execution_form {
        digest.update(plan.chunk_size().to_le_bytes());
        digest.update(plan.chunk_count().to_le_bytes());
    }
    for tokens in token_counts {
        observed_participants = observed_participants
            .checked_add(1)
            .ok_or_else(|| "CUDA recurrent topology participant count overflows".to_owned())?;
        shape.validate_launch_extents(tokens)?;
        total_tokens = total_tokens
            .checked_add(tokens)
            .ok_or_else(|| "CUDA recurrent topology token count overflows".to_owned())?;
        digest.update(tokens.to_le_bytes());
        digest.update((execution_form.as_str().len() as u64).to_le_bytes());
        digest.update(execution_form.as_str().as_bytes());
    }
    if observed_participants != participant_count {
        return Err("CUDA recurrent topology participant count changed while hashing".to_owned());
    }
    digest.update(total_tokens.to_le_bytes());
    Ok(DeviceReusableExecutionTopologyFingerprint::from_sha256(
        digest.finalize().into(),
    ))
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct AttentionShape {
    mxfp8: bool,
    hidden_size: u64,
    key_heads: u64,
    value_heads: u64,
    key_head_dim: u64,
    value_head_dim: u64,
    qkv_features: u64,
    value_features: u64,
    qkvz_features: u64,
    ba_features: u64,
    qkvzba_features: u64,
    conv_kernel: u64,
    conv_state_width: u64,
    epsilon: f32,
    layer_index: u64,
    decay_parameterization: GatedDeltaDecayParameterization,
    value_head_mapping: GatedDeltaValueHeadMapping,
}

impl AttentionShape {
    fn tile_bytes(&self, enabled: bool) -> u64 {
        super::ordered_rows::tile_bytes(
            enabled,
            &[
                (self.qkvzba_features, self.hidden_size),
                (self.hidden_size, self.value_features),
            ],
        )
    }

    fn from_attributes(attributes: &BTreeMap<AttributeId, SemanticValue>) -> Result<Self, String> {
        let shape = Self {
            mxfp8: super::mxfp8::requested(attributes)?,
            hidden_size: unsigned_attribute(attributes, "hidden_size")?,
            key_heads: unsigned_attribute(attributes, "key_heads")?,
            value_heads: unsigned_attribute(attributes, "value_heads")?,
            key_head_dim: unsigned_attribute(attributes, "key_head_dim")?,
            value_head_dim: unsigned_attribute(attributes, "value_head_dim")?,
            qkv_features: unsigned_attribute(attributes, "qkv_features")?,
            value_features: unsigned_attribute(attributes, "value_features")?,
            qkvz_features: unsigned_attribute(attributes, "qkvz_features")?,
            ba_features: unsigned_attribute(attributes, "ba_features")?,
            qkvzba_features: unsigned_attribute(attributes, "qkvzba_features")?,
            conv_kernel: unsigned_attribute(attributes, "conv_kernel")?,
            conv_state_width: unsigned_attribute(attributes, "conv_state_width")?,
            epsilon: rational_attribute(attributes, "epsilon")?,
            layer_index: unsigned_attribute(attributes, "layer_index")?,
            decay_parameterization: decay_parameterization_attribute(attributes)?,
            value_head_mapping: value_head_mapping_attribute(attributes)?,
        };
        let qk_features = shape.qk_features()?;
        let expected_qkv = qk_features
            .checked_mul(2)
            .and_then(|value| value.checked_add(shape.value_features))
            .ok_or_else(|| "attention QKV width overflows".to_owned())?;
        let expected_value = shape
            .value_heads
            .checked_mul(shape.value_head_dim)
            .ok_or_else(|| "attention value width overflows".to_owned())?;
        if shape.hidden_size == 0
            || shape.key_heads == 0
            || shape.value_heads == 0
            || shape.key_head_dim == 0
            || shape.value_head_dim == 0
            || shape.conv_kernel < 2
            || shape.value_heads % shape.key_heads != 0
            || shape.qkv_features != expected_qkv
            || shape.value_features != expected_value
            || shape.qkvz_features
                != shape
                    .qkv_features
                    .checked_add(shape.value_features)
                    .ok_or_else(|| "attention QKVZ width overflows".to_owned())?
            || shape.ba_features
                != shape
                    .value_heads
                    .checked_mul(2)
                    .ok_or_else(|| "attention BA width overflows".to_owned())?
            || shape.qkvzba_features
                != shape
                    .qkvz_features
                    .checked_add(shape.ba_features)
                    .ok_or_else(|| "attention QKVZBA width overflows".to_owned())?
            || shape.conv_state_width != shape.conv_kernel - 1
        {
            return Err("recurrent attention attributes are inconsistent".to_owned());
        }
        if shape.mxfp8 && (shape.hidden_size % 32 != 0 || shape.value_features % 32 != 0) {
            return Err("MXFP8 GDN projections require group-32 input widths".into());
        }
        shape.cuda_shape()?;
        Ok(shape)
    }

    fn qk_features(self) -> Result<u64, String> {
        self.key_heads
            .checked_mul(self.key_head_dim)
            .ok_or_else(|| "attention QK width overflows".to_owned())
    }

    fn conv_state_elements(self) -> Result<u64, String> {
        self.qkv_features
            .checked_mul(self.conv_state_width)
            .ok_or_else(|| "attention convolution state size overflows".to_owned())
    }

    fn fixed_scratch_bytes(self) -> Result<u64, String> {
        Ok(CONTROL_BASE_BYTES)
    }

    fn scratch_bytes_per_sequence(self) -> Result<u64, String> {
        aligned_bytes(self.conv_state_elements()?, ElementType::F16.size_bytes())?
            .checked_add(CONTROL_BYTES_PER_SEQUENCE)
            .ok_or_else(|| "attention sequence scratch size overflows".to_owned())
    }

    fn scratch_bytes_per_token(self) -> Result<u64, String> {
        let qk_features = self.qk_features()?;
        [
            (1, ElementType::U32),
            (self.hidden_size, ElementType::F16),
            (self.qkvzba_features, ElementType::F16),
            (self.value_features, ElementType::F16),
            (qk_features, ElementType::F32),
            (qk_features, ElementType::F32),
            (self.value_features, ElementType::F32),
            (self.value_heads, ElementType::F32),
            (self.value_heads, ElementType::F32),
            (self.value_features, ElementType::F32),
            (self.value_features, ElementType::F32),
            (self.hidden_size, ElementType::F16),
        ]
        .into_iter()
        .try_fold(0_u64, |total, (elements, element_type)| {
            total
                .checked_add(aligned_bytes(elements, element_type.size_bytes())?)
                .ok_or_else(|| "attention token scratch size overflows".to_owned())
        })
    }

    fn projection_staging_features(self) -> u64 {
        self.qkvzba_features.max(self.hidden_size)
    }

    fn cuda_shape(self) -> Result<CudaAttentionShape, String> {
        Ok(CudaAttentionShape {
            hidden_size: checked_i32(self.hidden_size, "attention hidden size")?,
            key_heads: checked_i32(self.key_heads, "attention key heads")?,
            value_heads: checked_i32(self.value_heads, "attention value heads")?,
            key_head_dim: checked_i32(self.key_head_dim, "attention key head dimension")?,
            value_head_dim: checked_i32(self.value_head_dim, "attention value head dimension")?,
            qkv_features: checked_i32(self.qkv_features, "attention QKV width")?,
            value_features: checked_i32(self.value_features, "attention value width")?,
            conv_kernel: checked_i32(self.conv_kernel, "attention convolution kernel")?,
            epsilon: self.epsilon,
            scale: (self.key_head_dim as f32).sqrt().recip(),
            tiled_delta: self.key_head_dim == 128 && self.value_head_dim == 128,
            value_head_mapping: self.value_head_mapping,
        })
    }

    fn validate_launch_extents(self, tokens: u64) -> Result<(), String> {
        if tokens == 0 {
            return Err("CUDA recurrent attention requires a nonempty participant".into());
        }
        let qk_features = self.qk_features()?;
        for (name, extent) in [
            ("token count", tokens),
            (
                "hidden activation elements",
                checked_product(&[tokens, self.hidden_size])?,
            ),
            (
                "QKV activation elements",
                checked_product(&[tokens, self.qkv_features])?,
            ),
            (
                "QKVZBA activation elements",
                checked_product(&[tokens, self.qkvzba_features])?,
            ),
            (
                "QK activation elements",
                checked_product(&[tokens, qk_features])?,
            ),
            (
                "value activation elements",
                checked_product(&[tokens, self.value_features])?,
            ),
            (
                "gate activation elements",
                checked_product(&[tokens, self.value_heads])?,
            ),
            (
                "convolution weight elements",
                checked_product(&[self.qkv_features, self.conv_kernel])?,
            ),
            ("convolution state elements", self.conv_state_elements()?),
            (
                "delta state elements",
                checked_product(&[self.value_heads, self.value_head_dim, self.key_head_dim])?,
            ),
        ] {
            if extent > i32::MAX as u64 {
                return Err(format!("attention {name} exceed CUDA i32 indexing"));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct CudaAttentionShape {
    hidden_size: i32,
    key_heads: i32,
    value_heads: i32,
    key_head_dim: i32,
    value_head_dim: i32,
    qkv_features: i32,
    value_features: i32,
    conv_kernel: i32,
    epsilon: f32,
    scale: f32,
    tiled_delta: bool,
    value_head_mapping: GatedDeltaValueHeadMapping,
}

#[derive(Debug, Clone, Copy)]
enum AttentionProjection {
    F16,
    Bf16,
    Native {
        transform_bytes_per_token: u64,
    },
    #[cfg(feature = "vllm-marlin")]
    MarlinFp8 {
        runtime: MarlinProjectionRuntime,
        segmented: bool,
    },
    #[cfg(feature = "vllm-marlin")]
    CompressedTensorsMarlin {
        runtime: MarlinProjectionRuntime,
    },
}

impl AttentionProjection {
    fn from_values(
        values: &[ResolvedValueBinding],
        projections: [u32; 2],
        allow_mxfp8: bool,
        weight_support: ProjectionWeightSupport,
        #[cfg(feature = "vllm-marlin")] runtime: Option<MarlinProjectionRuntime>,
    ) -> Result<Self, String> {
        if weight_support == ProjectionWeightSupport::DenseF16 {
            weight_support.validate_values(values, &projections)?;
            return Ok(Self::F16);
        }
        if weight_support == ProjectionWeightSupport::DenseBf16 {
            validate_projection_weights(weight_support, values, projections, allow_mxfp8)?;
            return Ok(Self::Bf16);
        }
        if native_projection::uses_native(values)? {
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
            let mut uses_fp8 = false;
            let mut uses_segmented_fp8 = false;
            let mut uses_compressed_tensors = false;
            for ordinal in projections {
                let binding = binding(values, ResolvedValueRole::Input, ordinal)?;
                let weight = binding.weight().ok_or_else(|| {
                    format!("attention projection input {ordinal} lacks its physical weight layout")
                })?;
                let quantization_formats = weight.quantization_formats();
                if quantization_formats.is_empty() {
                    continue;
                }
                if quantization_formats.len() != 1 {
                    return Err(format!(
                    "attention projection input {ordinal} has more than one quantization format"
                ));
                }
                match quantization_formats
                    .iter()
                    .next()
                    .map(|format| format.as_str())
                {
                    Some(MARLIN_FP8_QUANTIZATION_FORMAT_ID)
                    | Some(MARLIN_FP8_GROUP128_QUANTIZATION_FORMAT_ID) => {
                        uses_fp8 = true;
                        uses_segmented_fp8 |= matches!(
                            weight.physical_layout(),
                            PhysicalWeightLayout::Composite { .. }
                        );
                    }
                    Some(COMPRESSED_TENSORS_MARLIN_QUANTIZATION_FORMAT_ID) => {
                        uses_compressed_tensors = true
                    }
                    _ => {
                        return Err(format!(
                            "attention projection input {ordinal} is not an admitted Marlin format"
                        ))
                    }
                }
            }
            if uses_fp8 && uses_compressed_tensors {
                return Err(
                    "recurrent attention cannot mix FP8 and INT4 projection ABIs".to_owned(),
                );
            }
            Ok(if uses_fp8 {
                Self::MarlinFp8 {
                    runtime: runtime
                        .ok_or("FP8 recurrent projection has no admitted Marlin implementation")?,
                    segmented: uses_segmented_fp8,
                }
            } else if uses_compressed_tensors {
                Self::CompressedTensorsMarlin {
                    runtime: runtime
                        .ok_or("INT4 recurrent projection has no admitted Marlin implementation")?,
                }
            } else {
                Self::F16
            })
        }
    }

    fn workspace_bytes(self) -> Result<u64, String> {
        match self {
            Self::F16 | Self::Bf16 | Self::Native { .. } => Ok(0),
            #[cfg(feature = "vllm-marlin")]
            Self::MarlinFp8 { runtime, .. } => runtime.workspace_bytes(),
            #[cfg(feature = "vllm-marlin")]
            Self::CompressedTensorsMarlin { runtime } => runtime.workspace_bytes(),
        }
    }

    fn workspace_reservation_bytes(self) -> Result<u64, String> {
        super::aligned_projection_workspace_bytes(
            self.workspace_bytes()?,
            SCRATCH_ALIGNMENT,
            "attention projection workspace",
        )
    }

    fn staging_bytes_per_token(self, qkvzba_features: u64) -> Result<u64, String> {
        match self {
            #[cfg(feature = "vllm-marlin")]
            Self::CompressedTensorsMarlin { .. }
            | Self::MarlinFp8 {
                segmented: true, ..
            } => segmented_projection_staging_bytes_per_token(qkvzba_features),
            Self::F16 | Self::Bf16 => Ok(0),
            Self::Native {
                transform_bytes_per_token,
            } => Ok(transform_bytes_per_token),
            #[cfg(feature = "vllm-marlin")]
            Self::MarlinFp8 {
                segmented: false, ..
            } => Ok(0),
        }
    }

    fn replay_tag(self) -> &'static str {
        match self {
            Self::F16 => "f16-cublas",
            Self::Bf16 => "bf16-cublas",
            Self::Native { .. } => "native-compressed",
            #[cfg(feature = "vllm-marlin")]
            Self::MarlinFp8 {
                segmented: false, ..
            } => "marlin-fp8-direct",
            #[cfg(feature = "vllm-marlin")]
            Self::MarlinFp8 {
                segmented: true, ..
            } => "mixed-marlin-fp8-segmented",
            #[cfg(feature = "vllm-marlin")]
            Self::CompressedTensorsMarlin { .. } => "mixed-compressed-tensors-marlin-u4-zp",
        }
    }
}

#[cfg(feature = "vllm-marlin")]
fn segmented_projection_staging_bytes_per_token(output_features: u64) -> Result<u64, String> {
    aligned_bytes(output_features, ElementType::F16.size_bytes())
        .map_err(|_| "attention projection staging size overflows".to_owned())
}

#[derive(Debug, Clone, Copy)]
struct ScratchLayout {
    required_bytes: u64,
    conv_state: u64,
    projection_workspace: Option<u64>,
    token_seq_indices: u64,
    normalized: u64,
    qkvzba: u64,
    projection_staging: Option<u64>,
    z_or_activation: u64,
    query: u64,
    key: u64,
    value: u64,
    g: u64,
    beta: u64,
    core: u64,
    gated: u64,
    projected: u64,
}

impl ScratchLayout {
    fn new(
        shape: AttentionShape,
        total_tokens: u64,
        participant_count: usize,
        projection: AttentionProjection,
    ) -> Result<Self, String> {
        if total_tokens == 0 || participant_count == 0 {
            return Err("attention scratch cannot be sized for zero tokens".to_owned());
        }
        let participant_count = u64::try_from(participant_count)
            .map_err(|_| "attention participant count exceeds u64".to_owned())?;
        let mut offset = CONTROL_BASE_BYTES
            .checked_add(
                CONTROL_BYTES_PER_SEQUENCE
                    .checked_mul(participant_count)
                    .ok_or_else(|| "attention control scratch size overflows".to_owned())?,
            )
            .ok_or_else(|| "attention control scratch size overflows".to_owned())?;
        let conv_state = offset;
        offset = offset
            .checked_add(
                aligned_bytes(shape.conv_state_elements()?, ElementType::F16.size_bytes())?
                    .checked_mul(participant_count)
                    .ok_or_else(|| "attention convolution state scratch overflows".to_owned())?,
            )
            .ok_or_else(|| "attention convolution state scratch overflows".to_owned())?;
        let projection_workspace_bytes = projection.workspace_bytes()?;
        let projection_workspace_reservation_bytes = projection.workspace_reservation_bytes()?;
        let projection_workspace = (projection_workspace_bytes > 0)
            .then(|| reserve_fixed(&mut offset, projection_workspace_bytes, ElementType::U8))
            .transpose()?;
        let token_seq_indices = reserve_tokens(&mut offset, 1, ElementType::U32, total_tokens)?;
        let normalized = reserve_tokens(
            &mut offset,
            shape.hidden_size,
            ElementType::F16,
            total_tokens,
        )?;
        let qkvzba = reserve_tokens(
            &mut offset,
            shape.qkvzba_features,
            ElementType::F16,
            total_tokens,
        )?;
        let projection_staging_bytes_per_token =
            projection.staging_bytes_per_token(shape.projection_staging_features())?;
        let projection_staging = (projection_staging_bytes_per_token > 0)
            .then(|| {
                reserve_tokens(
                    &mut offset,
                    projection_staging_bytes_per_token / ElementType::F16.size_bytes(),
                    ElementType::F16,
                    total_tokens,
                )
            })
            .transpose()?;
        let z_or_activation = reserve_tokens(
            &mut offset,
            shape.value_features,
            ElementType::F16,
            total_tokens,
        )?;
        let qk_features = shape.qk_features()?;
        let query = reserve_tokens(&mut offset, qk_features, ElementType::F32, total_tokens)?;
        let key = reserve_tokens(&mut offset, qk_features, ElementType::F32, total_tokens)?;
        let value = reserve_tokens(
            &mut offset,
            shape.value_features,
            ElementType::F32,
            total_tokens,
        )?;
        let g = reserve_tokens(
            &mut offset,
            shape.value_heads,
            ElementType::F32,
            total_tokens,
        )?;
        let beta = reserve_tokens(
            &mut offset,
            shape.value_heads,
            ElementType::F32,
            total_tokens,
        )?;
        let core = reserve_tokens(
            &mut offset,
            shape.value_features,
            ElementType::F32,
            total_tokens,
        )?;
        let gated = reserve_tokens(
            &mut offset,
            shape.value_features,
            ElementType::F32,
            total_tokens,
        )?;
        let projected = reserve_tokens(
            &mut offset,
            shape.hidden_size,
            ElementType::F16,
            total_tokens,
        )?;
        let expected = shape
            .fixed_scratch_bytes()?
            .checked_add(projection_workspace_reservation_bytes)
            .ok_or_else(|| "attention fixed scratch size overflows".to_owned())?
            .checked_add(
                shape
                    .scratch_bytes_per_sequence()?
                    .checked_mul(participant_count)
                    .ok_or_else(|| "attention sequence scratch size overflows".to_owned())?,
            )
            .ok_or_else(|| "attention sequence scratch size overflows".to_owned())?
            .checked_add(
                shape
                    .scratch_bytes_per_token()?
                    .checked_add(projection_staging_bytes_per_token)
                    .ok_or_else(|| "attention staging scratch size overflows".to_owned())?
                    .checked_mul(total_tokens)
                    .ok_or_else(|| "attention scratch size overflows".to_owned())?,
            )
            .ok_or_else(|| "attention scratch size overflows".to_owned())?;
        if offset != expected {
            return Err("attention scratch layout differs from its estimator".to_owned());
        }
        Ok(Self {
            required_bytes: offset,
            conv_state,
            projection_workspace,
            token_seq_indices,
            normalized,
            qkvzba,
            projection_staging,
            z_or_activation,
            query,
            key,
            value,
            g,
            beta,
            core,
            gated,
            projected,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct StateBindingLayout {
    required_bytes: u64,
}

impl StateBindingLayout {
    fn new(participant_count: usize) -> Result<Self, String> {
        let participant_count = u64::try_from(participant_count)
            .map_err(|_| "attention state binding participant count exceeds u64".to_owned())?;
        let required_bytes = STATE_BINDING_SLOT_BYTES
            .checked_mul(participant_count)
            .ok_or_else(|| "attention state binding workspace size overflows".to_owned())?;
        if required_bytes == 0 {
            return Err("attention state binding cannot be empty".to_owned());
        }
        Ok(Self { required_bytes })
    }

    fn offset(self, participant_index: usize) -> Result<u64, String> {
        let participant_index = u64::try_from(participant_index)
            .map_err(|_| "attention state binding index exceeds u64".to_owned())?;
        participant_index
            .checked_mul(STATE_BINDING_SLOT_BYTES)
            .filter(|offset| {
                offset
                    .checked_add(STATE_BINDING_SLOT_BYTES)
                    .is_some_and(|end| end <= self.required_bytes)
            })
            .ok_or_else(|| "attention state binding offset exceeds its workspace".to_owned())
    }
}

#[derive(Debug, Clone)]
struct AttentionLaunch {
    input_region: usize,
    output_region: usize,
    state_binding_offset: u64,
    candidate_binding_offset: Option<u64>,
    host_control: usize,
    host_token_seq_indices: Option<usize>,
    execution_form: GatedDeltaExecutionForm,
    mixed_chunked: bool,
    #[cfg(ferrum_native_flashinfer_gdn)]
    fused_runs: Vec<fused_prefill::Run>,
    batch_i32: i32,
    tokens: u64,
    tokens_i32: i32,
    fused_gated_norm: bool,
}

impl AttentionLaunch {
    fn gates_bf16_prefill_output(&self) -> bool {
        self.fused_gated_norm && self.normalizes_in_bf16_pack()
    }

    fn normalizes_in_bf16_pack(&self) -> bool {
        #[cfg(ferrum_native_flashinfer_gdn)]
        {
            !self.mixed_chunked && !self.fused_runs.is_empty()
        }
        #[cfg(not(ferrum_native_flashinfer_gdn))]
        {
            false
        }
    }
}

fn fused_gated_norm_for(
    precision: AttentionPrecision,
    weights: ProjectionWeightSupport,
    participant_tokens: &[u64],
) -> bool {
    if precision.sigmoid_block() {
        return true;
    }
    matches!(
        (precision.hidden(), weights),
        (ElementType::F16, ProjectionWeightSupport::DenseF16)
            | (ElementType::Bf16, ProjectionWeightSupport::DenseBf16)
    ) && !participant_tokens.is_empty()
        && participant_tokens.iter().all(|n| (1..=2).contains(n))
}

#[derive(Debug, Clone, Copy)]
struct AttentionStateBinding {
    first_state_region: usize,
    host_binding: usize,
    binding_offset: u64,
    conv_state_bytes: u64,
    delta_state_bytes: u64,
}

#[derive(Debug, Clone)]
struct SharedRegions {
    input_norm: Option<usize>,
    qkvzba: SharedProjectionWeight,
    conv: usize,
    a_log: usize,
    dt_bias: usize,
    norm: usize,
    output: SharedProjectionWeight,
    scratch: usize,
    binding: usize,
}

#[derive(Debug, Clone)]
enum SharedProjectionWeight {
    Mxfp8Qkvzba {
        values: usize,
        scales: usize,
        ba: usize,
    },
    Mxfp8 {
        values: usize,
        scales: usize,
    },
    Native {
        first_region: usize,
        parts: Arc<[weights::MatrixPart]>,
    },
    F16 {
        region: usize,
    },
    Bf16 {
        region: usize,
    },
    #[cfg(feature = "vllm-marlin")]
    MarlinFp8 {
        packed_region: usize,
        scales_region: usize,
        group_size: i32,
    },
    #[cfg(feature = "vllm-marlin")]
    SegmentedMarlin {
        parts: [Option<SegmentedProjectionPart>; 4],
        part_count: usize,
    },
}

#[cfg(feature = "vllm-marlin")]
#[derive(Debug, Clone, Copy)]
enum SegmentedProjectionPart {
    F16 {
        region: usize,
        output_offset: i32,
        output_features: i32,
    },
    MarlinFp8 {
        packed_region: usize,
        scales_region: usize,
        group_size: i32,
        output_offset: i32,
        output_features: i32,
    },
    CompressedTensorsMarlin {
        packed_region: usize,
        scales_region: usize,
        zero_points_region: usize,
        group_size: i32,
        output_offset: i32,
        output_features: i32,
    },
}

impl SharedProjectionWeight {
    fn replay_tag(&self) -> &'static str {
        match *self {
            Self::F16 { .. } => "f16",
            Self::Bf16 { .. } => "bf16",
            Self::Mxfp8 { .. } => "mxfp8-group32",
            Self::Mxfp8Qkvzba { .. } => "mxfp8-qkvz-bf16-ba",
            Self::Native { .. } => "native-compressed",
            #[cfg(feature = "vllm-marlin")]
            Self::MarlinFp8 { .. } => "marlin-fp8",
            #[cfg(feature = "vllm-marlin")]
            Self::SegmentedMarlin { part_count: 1, .. } => "segmented-marlin-direct",
            #[cfg(feature = "vllm-marlin")]
            Self::SegmentedMarlin { .. } => "segmented-marlin",
        }
    }

    fn dispatch_count(&self, rows: u64) -> Result<u64, String> {
        match *self {
            Self::F16 { .. }
            | Self::Bf16 { .. }
            | Self::Mxfp8 { .. }
            | Self::Mxfp8Qkvzba { .. } => Ok(1),
            Self::Native { ref parts, .. } => {
                native_projection::dispatch_count(weights::dispatches(parts) as usize, rows)
            }
            #[cfg(feature = "vllm-marlin")]
            Self::MarlinFp8 { .. } => Ok(1),
            #[cfg(feature = "vllm-marlin")]
            Self::SegmentedMarlin { parts, part_count } => {
                if part_count == 0
                    || part_count > parts.len()
                    || parts
                        .into_iter()
                        .take(part_count)
                        .any(|part| part.is_none())
                {
                    return Err("attention segmented projection has an invalid part set".to_owned());
                }
                let launches_per_part = if part_count == 1 { 1 } else { 2 };
                u64::try_from(part_count)
                    .ok()
                    .and_then(|count| count.checked_mul(launches_per_part))
                    .ok_or_else(|| "attention segmented dispatch count overflows".to_owned())
            }
        }
    }

    fn marlin_workspace_zero_count(&self) -> Result<u64, String> {
        match *self {
            Self::F16 { .. }
            | Self::Bf16 { .. }
            | Self::Mxfp8 { .. }
            | Self::Mxfp8Qkvzba { .. }
            | Self::Native { .. } => Ok(0),
            #[cfg(feature = "vllm-marlin")]
            Self::MarlinFp8 { .. } => Ok(1),
            #[cfg(feature = "vllm-marlin")]
            Self::SegmentedMarlin { parts, part_count } => {
                if part_count == 0 || part_count > parts.len() {
                    return Err("attention segmented projection has an invalid part set".to_owned());
                }
                parts
                    .into_iter()
                    .take(part_count)
                    .try_fold(0_u64, |count, part| match part {
                        Some(SegmentedProjectionPart::F16 { .. }) => Ok(count),
                        Some(SegmentedProjectionPart::MarlinFp8 { .. })
                        | Some(SegmentedProjectionPart::CompressedTensorsMarlin { .. }) => {
                            count.checked_add(1).ok_or_else(|| {
                                "attention Marlin workspace-zero count overflows".to_owned()
                            })
                        }
                        None => Err("attention segmented projection has an absent part".to_owned()),
                    })
            }
        }
    }

    fn bind_replay_topology(
        &self,
        mut replay_key: CudaCommandReplayKeyBuilder,
    ) -> CudaCommandReplayKeyBuilder {
        replay_key = replay_key.bytes(self.replay_tag().as_bytes());
        match *self {
            Self::F16 { .. }
            | Self::Bf16 { .. }
            | Self::Mxfp8 { .. }
            | Self::Mxfp8Qkvzba { .. } => replay_key,
            Self::Native {
                first_region,
                ref parts,
            } => weights::key(replay_key.u64(first_region as u64), parts),
            #[cfg(feature = "vllm-marlin")]
            Self::MarlinFp8 { group_size, .. } => replay_key.i32(group_size),
            #[cfg(feature = "vllm-marlin")]
            Self::SegmentedMarlin { parts, part_count } => {
                replay_key = replay_key.u64(part_count as u64);
                for part in parts.into_iter().take(part_count) {
                    replay_key = match part {
                        Some(SegmentedProjectionPart::F16 {
                            output_offset,
                            output_features,
                            ..
                        }) => replay_key
                            .bytes(b"f16")
                            .i32(output_offset)
                            .i32(output_features),
                        Some(SegmentedProjectionPart::MarlinFp8 {
                            group_size,
                            output_offset,
                            output_features,
                            ..
                        }) => replay_key
                            .bytes(b"marlin-fp8")
                            .i32(group_size)
                            .i32(output_offset)
                            .i32(output_features),
                        Some(SegmentedProjectionPart::CompressedTensorsMarlin {
                            group_size,
                            output_offset,
                            output_features,
                            ..
                        }) => replay_key
                            .bytes(b"compressed-tensors-marlin")
                            .i32(group_size)
                            .i32(output_offset)
                            .i32(output_features),
                        None => replay_key.bytes(b"absent"),
                    };
                }
                replay_key
            }
        }
    }
}

fn attention_dispatches_per_launch(
    qkvzba: &SharedProjectionWeight,
    output: &SharedProjectionWeight,
    rows: u64,
    fused_gated_norm: bool,
    includes_norm_and_residual: bool,
) -> Result<u64, String> {
    let qkvzba = qkvzba.dispatch_count(rows)?;
    let output = output.dispatch_count(rows)?;
    (6 + 2 * u64::from(includes_norm_and_residual) - u64::from(fused_gated_norm))
        .checked_add(qkvzba)
        .and_then(|count| count.checked_add(output))
        .ok_or_else(|| "attention dispatch count overflows".to_owned())
}

fn attention_transfers_per_launch(
    qkvzba: &SharedProjectionWeight,
    output: &SharedProjectionWeight,
) -> Result<u64, String> {
    let qkvzba = qkvzba.marlin_workspace_zero_count()?;
    let output = output.marlin_workspace_zero_count()?;
    2_u64
        .checked_add(u64::from(qkvzba != 0 || output != 0))
        .ok_or_else(|| "attention transfer attribution overflows".to_owned())
}

fn encode_attention(
    provider_fingerprint: &str,
    functions: &AttentionFunctions,
    precision: AttentionPrecision,
    execution_capabilities: GatedDeltaExecutionCapabilities,
    #[cfg(feature = "vllm-marlin")] projection_runtime: Option<MarlinProjectionRuntime>,
    invocation: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    target: EncodingTarget,
    segment_declaration: Option<&mut Option<ferrum_runtime::SegmentBindingDeclaration>>,
) -> Result<Encoding<CudaDeviceCommand>, String> {
    let candidate = precision.candidate_scan();
    let candidate_replay = candidate_scan::replay_tokens_supported(
        precision,
        invocation
            .participant_token_ranges()
            .iter()
            .map(|range| range.immediate_tokens()),
    );
    // A reusable wave assigns typed Binding slots even to its eager gaps.
    // Full N1 execution may patch such a slot, but remains an EagerBoundary
    // with no replay key. Only N2 may request the resident BindingsOnly path.
    if candidate
        && ((!precision.candidate_replay()
            && (target != EncodingTarget::Full || invocation.program_binding().is_some()))
            || (target == EncodingTarget::BindingsOnly && !candidate_replay))
    {
        return Err(
            "candidate replay requires the F16 provider and uniform two-token participants".into(),
        );
    }
    let mut segment_validations = segment_declaration.as_ref().map(|_| Vec::new());
    if invocation.participants().is_empty()
        || invocation.operation().id.as_str() != precision.operation()
    {
        return Err("CUDA recurrent attention received another or empty operation".to_owned());
    }
    if candidate {
        for participant in invocation.participants() {
            invocation
                .operation()
                .validate_resolved_bindings(participant.bindings())
                .map_err(|error| error.to_string())?;
        }
    }
    let first = &invocation.participants()[0];
    let q8act = precision
        .q8act()
        .then(|| {
            PreparedAttentionProjections::from_invocation(
                Q8ActAttentionProfile::GatedDelta,
                &invocation,
            )
        })
        .transpose()?;

    let q8act = if let Some(runtime) = &functions.upstream {
        Some(PreparedAttentionProjections::from_upstream_invocation(
            Q8ActAttentionProfile::GatedDelta,
            &invocation,
            runtime.clone(),
            target.projection_preparation(),
        )?)
    } else {
        q8act
    };
    let mut q8act = q8act;
    let shape = AttentionShape::from_attributes(first.attributes())?;
    let projection = AttentionProjection::from_values(
        first.bindings(),
        precision.inputs().projections(),
        shape.mxfp8 && precision.sigmoid_block(),
        functions.weight_support,
        #[cfg(feature = "vllm-marlin")]
        projection_runtime,
    )?;
    validate_signature(first, shape, precision)?;
    for participant in &invocation.participants()[1..] {
        validate_projection_weights(
            functions.weight_support,
            participant.bindings(),
            precision.inputs().projections(),
            shape.mxfp8 && precision.sigmoid_block(),
        )?;
        if AttentionShape::from_attributes(participant.attributes())? != shape {
            return Err("CUDA recurrent attention participant attributes disagree".to_owned());
        }
        validate_signature(participant, shape, precision)?;
    }
    let program_binding = invocation.program_binding().cloned();

    let total_tokens = invocation.work_shape().immediate_tokens();
    let participant_count_usize = invocation.participants().len();
    let participant_count_u64 = u64::try_from(participant_count_usize)
        .map_err(|_| "CUDA recurrent attention participant count exceeds u64".to_owned())?;
    shape.validate_launch_extents(total_tokens)?;
    let layout = ScratchLayout::new(shape, total_tokens, participant_count_usize, projection)?;
    let required_bytes = q8act.as_ref().map_or(Ok(layout.required_bytes), |plan| {
        plan.required_bytes(layout.required_bytes, total_tokens)
    })?;
    let binding_layout = StateBindingLayout::new(
        participant_count_usize
            .checked_mul(if candidate { 2 } else { 1 })
            .ok_or("candidate control count overflows")?,
    )?;
    let scratch_controls = candidate && !precision.candidate_replay();
    let required_bytes = if scratch_controls {
        required_bytes
            .checked_add(binding_layout.required_bytes)
            .ok_or("candidate scratch overflows")?
    } else {
        required_bytes
    };
    let cuda_shape = shape.cuda_shape()?;
    let token_ranges = invocation.participant_token_ranges();
    if token_ranges.len() != invocation.participants().len() {
        return Err("CUDA recurrent attention participant ranges are incomplete".to_owned());
    }
    let input_packed = super::token_binding_is_packed(&invocation, ResolvedValueRole::Input, 0)?;
    let output_packed = super::token_binding_is_packed(&invocation, ResolvedValueRole::Output, 0)?;
    let use_packed = participant_count_usize > 1 && input_packed && output_packed;
    let participant_count = u32::try_from(participant_count_usize)
        .map_err(|_| "CUDA recurrent attention participant count exceeds u32".to_owned())?;
    // Keep the tile beyond both the ordinary layout and any candidate state bindings.
    let tile_bytes = shape.tile_bytes(
        use_packed
            && total_tokens == participant_count_u64
            && functions.ordered_rows.tiled(participant_count),
    );
    let (tile_offset, required_bytes) =
        super::ordered_rows::tile_layout(required_bytes, tile_bytes)?;

    let ports = precision.inputs();
    let mut compute_regions = Vec::new();
    let shared = SharedRegions {
        input_norm: ports
            .input_norm
            .map(|ordinal| {
                push_shared_weight(
                    &mut compute_regions,
                    &invocation,
                    ordinal,
                    precision.activation(),
                )
            })
            .transpose()?,
        qkvzba: push_shared_projection_weight(
            &mut compute_regions,
            &invocation,
            ports.qkvzba,
            &[shape.qkvzba_features, shape.hidden_size],
            shape.mxfp8.then_some(shape.qkvz_features),
            precision.activation(),
        )?,
        conv: push_shared_weight(
            &mut compute_regions,
            &invocation,
            ports.conv,
            precision.activation(),
        )?,
        a_log: push_shared_weight(
            &mut compute_regions,
            &invocation,
            ports.a_log,
            ElementType::F32,
        )?,
        dt_bias: push_shared_weight(
            &mut compute_regions,
            &invocation,
            ports.dt_bias,
            ElementType::F32,
        )?,
        norm: push_shared_weight(
            &mut compute_regions,
            &invocation,
            ports.norm,
            ElementType::F32,
        )?,
        output: push_shared_projection_weight(
            &mut compute_regions,
            &invocation,
            ports.output,
            &[shape.hidden_size, shape.value_features],
            None,
            precision.activation(),
        )?,
        scratch: {
            let index = compute_regions.len();
            compute_regions.push(shared_scratch_region(&invocation, required_bytes)?);
            index
        },
        binding: {
            let index = compute_regions.len();
            compute_regions.push(if scratch_controls {
                shared_scratch_region(&invocation, required_bytes)?
                    .subregion(layout.required_bytes, binding_layout.required_bytes)
                    .map_err(|error| error.to_string())?
            } else {
                super::shared_binding_region(&invocation, binding_layout.required_bytes)?
            });
            index
        },
    };
    if let Some(plan) = &q8act {
        for (role, weight) in [
            (ProjectionRole::GatedDeltaInput, &shared.qkvzba),
            (ProjectionRole::GatedDeltaOutput, &shared.output),
        ] {
            if let SharedProjectionWeight::Native { parts, .. } = weight {
                plan.validate_parts(role, parts)?;
            } else if plan.projection(role)?.has_staged_leaf() {
                return Err("staged recurrent projection is not a native matrix".into());
            }
        }
    }
    let packed_regions = if use_packed {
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
        Some((input_region, output_region))
    } else {
        None
    };
    let mut binding_regions = vec![compute_regions[shared.binding].clone()];
    let mut binding_host_storage = Vec::with_capacity(invocation.participants().len());
    let mut state_bindings = Vec::with_capacity(invocation.participants().len());
    let mut compute_fence_dependencies =
        Vec::with_capacity(invocation.participants().len().saturating_mul(2));
    let mut host_storage = Vec::with_capacity(if use_packed {
        2
    } else {
        participant_count_usize
    });
    let mut launches = Vec::with_capacity(if use_packed {
        1
    } else {
        participant_count_usize
    });
    let mut participant_token_counts = Vec::with_capacity(participant_count_usize);
    let mut packed_token_cursor = 0_u64;
    let execution_form = chunked_scan::select(
        execution_capabilities,
        shape,
        token_ranges.iter().map(|range| range.immediate_tokens()),
    )?;
    #[cfg(ferrum_native_flashinfer_gdn)]
    let fused_runs = |lengths: &[u64]| {
        if functions.bf16_prefill.is_some()
            && !candidate
            && matches!(execution_form, GatedDeltaExecutionForm::ChunkedScan(_))
            && fused_prefill::supports_shape(cuda_shape)
        {
            fused_prefill::runs(lengths)
        } else {
            Vec::new()
        }
    };
    for (participant_index, (participant, token_range)) in invocation
        .participants()
        .iter()
        .zip(token_ranges)
        .enumerate()
    {
        let tokens = token_range.immediate_tokens();
        shape.validate_launch_extents(tokens)?;
        if use_packed {
            let packed = token_range.immediate_token_range();
            let expected_end = packed_token_cursor
                .checked_add(tokens)
                .ok_or_else(|| "CUDA packed recurrent token range overflows".to_owned())?;
            if packed.start != packed_token_cursor || packed.end != expected_end {
                return Err(
                    "CUDA packed recurrent attention token ranges are not canonical".to_owned(),
                );
            }
            packed_token_cursor = expected_end;
        }
        participant_token_counts.push(tokens);
        let conv_state = contiguous_region(
            participant,
            binding(
                participant.bindings(),
                ResolvedValueRole::Input,
                precision.inputs().conv_state,
            )?,
            precision.activation(),
        )?;
        let delta_state = contiguous_region(
            participant,
            binding(
                participant.bindings(),
                ResolvedValueRole::Input,
                precision.inputs().delta_state,
            )?,
            ElementType::F32,
        )?;
        let first_state_region = binding_regions.len();
        binding_regions.push(conv_state.clone());
        binding_regions.push(delta_state.clone());
        compute_fence_dependencies.push(conv_state.clone());
        compute_fence_dependencies.push(delta_state.clone());
        let binding_offset = binding_layout.offset(participant_index)?;
        let host_binding = binding_host_storage.len();
        binding_host_storage.push(state_binding_payload(&conv_state, &delta_state));
        state_bindings.push(AttentionStateBinding {
            first_state_region,
            host_binding,
            binding_offset,
            conv_state_bytes: conv_state.length_bytes(),
            delta_state_bytes: delta_state.length_bytes(),
        });
        let tokens_i32 = checked_i32(tokens, "attention participant token count")?;
        if !use_packed {
            let source = token_range.source_token_range();
            let packed = token_range.immediate_token_range();
            let input_region = compute_regions.len();
            compute_regions.push(contiguous_token_region(
                participant,
                binding(participant.bindings(), ResolvedValueRole::Input, 0)?,
                precision.hidden(),
                if input_packed {
                    packed.start
                } else {
                    source.start
                },
                tokens,
            )?);
            let output_region = compute_regions.len();
            compute_regions.push(contiguous_token_region(
                participant,
                binding(participant.bindings(), ResolvedValueRole::Output, 0)?,
                precision.hidden(),
                if output_packed {
                    packed.start
                } else {
                    source.start
                },
                tokens,
            )?);
            let host_control = host_storage.len();
            host_storage.push(sequence_control(&[tokens])?);
            launches.push(AttentionLaunch {
                input_region,
                output_region,
                state_binding_offset: binding_offset,
                candidate_binding_offset: if candidate {
                    Some(binding_layout.offset(participant_count_usize + participant_index)?)
                } else {
                    None
                },
                host_control,
                host_token_seq_indices: None,
                execution_form: if tokens < chunked_scan::MIN_PREFILL_TOKENS {
                    GatedDeltaExecutionForm::RecurrentScan
                } else {
                    execution_form
                },
                mixed_chunked: false,
                #[cfg(ferrum_native_flashinfer_gdn)]
                fused_runs: fused_runs(&[tokens]),
                batch_i32: 1,
                tokens,
                tokens_i32,
                fused_gated_norm: fused_gated_norm_for(
                    precision,
                    functions.weight_support,
                    &[tokens],
                ),
            });
        }
    }
    if let Some((input_region, output_region)) = packed_regions {
        if packed_token_cursor != total_tokens {
            return Err(
                "CUDA packed recurrent attention token ranges do not cover the wave".to_owned(),
            );
        }
        let host_control = host_storage.len();
        host_storage.push(sequence_control(&participant_token_counts)?);
        let host_token_seq_indices = host_storage.len();
        host_storage.push(token_sequence_indices(&participant_token_counts)?);
        launches.push(AttentionLaunch {
            input_region,
            output_region,
            state_binding_offset: 0,
            candidate_binding_offset: if candidate {
                Some(binding_layout.offset(participant_count_usize)?)
            } else {
                None
            },
            host_control,
            host_token_seq_indices: Some(host_token_seq_indices),
            execution_form,
            #[cfg(ferrum_native_flashinfer_gdn)]
            fused_runs: fused_runs(&participant_token_counts),
            mixed_chunked: matches!(execution_form, GatedDeltaExecutionForm::ChunkedScan(_))
                && participant_token_counts
                    .iter()
                    .any(|&tokens| tokens < chunked_scan::MIN_PREFILL_TOKENS),
            batch_i32: checked_i32(participant_count_u64, "attention packed participant count")?,
            tokens: total_tokens,
            tokens_i32: checked_i32(total_tokens, "attention packed token count")?,
            fused_gated_norm: fused_gated_norm_for(
                precision,
                functions.weight_support,
                &participant_token_counts,
            ),
        });
    }

    if candidate {
        for (index, participant) in invocation.participants().iter().enumerate() {
            let conv = contiguous_region(
                participant,
                binding(participant.bindings(), ResolvedValueRole::Output, 1)?,
                ElementType::F16,
            )?;
            let delta = contiguous_region(
                participant,
                binding(participant.bindings(), ResolvedValueRole::Output, 2)?,
                ElementType::F32,
            )?;
            let first_state_region = binding_regions.len();
            binding_regions.extend([conv.clone(), delta.clone()]);
            compute_fence_dependencies.extend([conv.clone(), delta.clone()]);
            let host_binding = binding_host_storage.len();
            binding_host_storage.push(state_binding_payload(&conv, &delta));
            state_bindings.push(AttentionStateBinding {
                first_state_region,
                host_binding,
                binding_offset: binding_layout.offset(participant_count_usize + index)?,
                conv_state_bytes: conv.length_bytes(),
                delta_state_bytes: delta.length_bytes(),
            });
        }
    }

    if candidate {
        candidate_scan::validate_output_aliases(
            &compute_regions,
            &compute_fence_dependencies,
            participant_count_usize,
        )?;
    }
    if let Some(plan) = q8act.as_mut().filter(|p| p.is_upstream()) {
        for launch in &launches {
            for (role, weight, input, output) in [
                (
                    ProjectionRole::GatedDeltaInput,
                    &shared.qkvzba,
                    layout.normalized,
                    layout.qkvzba,
                ),
                (
                    ProjectionRole::GatedDeltaOutput,
                    &shared.output,
                    layout.z_or_activation,
                    layout.projected,
                ),
            ] {
                if let SharedProjectionWeight::Native {
                    first_region,
                    parts,
                } = weight
                {
                    plan.prepare_upstream_projection(
                        &invocation,
                        role,
                        parts,
                        &compute_regions
                            [*first_region..*first_region + weights::region_count(parts)],
                        &compute_regions[shared.scratch],
                        input,
                        output,
                        u32::try_from(launch.tokens).map_err(|_| "attention rows exceed u32")?,
                    )?;
                } else if plan.projection(role)?.has_staged_leaf() {
                    return Err("upstream attention requires native physical projections".into());
                }
            }
        }
    }

    let upstream_bindings = q8act
        .as_ref()
        .map(|projections| projections.upstream_bindings(&invocation, segment_validations.as_mut()))
        .transpose()?
        .unwrap_or_default();
    let attributed_launches = if use_packed {
        1
    } else {
        u64::from(participant_count)
    };
    if u64::try_from(launches.len()).ok() != Some(attributed_launches) {
        return Err("CUDA recurrent attention launch attribution is inconsistent".to_owned());
    }
    let (binding_command, has_compiled_program_slot) =
        if let Some(program_binding) = program_binding {
            let mut regions = binding_regions.into_iter();
            let destination = regions
                .next()
                .ok_or_else(|| "CUDA recurrent binding destination is missing".to_owned())?;
            let fence_dependencies = regions.collect::<Vec<_>>();
            let mut writes = Vec::with_capacity(state_bindings.len());
            for (index, (state_binding, payload)) in state_bindings
                .into_iter()
                .zip(binding_host_storage)
                .enumerate()
            {
                if state_binding.host_binding != index {
                    return Err("CUDA recurrent binding payload order is not canonical".to_owned());
                }
                writes.push(
                    super::CudaProgramBindingWrite::new(state_binding.binding_offset, payload)
                        .map_err(|error| error.to_string())?,
                );
            }
            (
                CudaDeviceCommand::program_binding_patch(
                    "vnext_gated_delta_recurrent_attention_bindings",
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
                    "vnext_gated_delta_recurrent_attention_bindings",
                    binding_regions,
                    binding_host_storage,
                    move |stream, _blas, regions, host_storage| {
                        enqueue_state_bindings(
                            stream,
                            precision.activation(),
                            binding_layout,
                            &state_bindings,
                            regions,
                            host_storage,
                        )
                    },
                ),
                false,
            )
        };
    let binding_command = binding_command
        .and_then(|command| {
            command.with_work_attribution(
                DeviceBatchingForm::ParticipantLoop,
                participant_count,
                total_tokens,
                0,
                u64::from(participant_count) * if candidate { 2 } else { 1 },
            )
        })
        .map_err(|error| error.to_string())?;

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

    if let Some(declaration) = segment_declaration.filter(|_| !candidate) {
        *declaration = segment_bindings::declare(
            &invocation,
            precision,
            segment_validations.unwrap_or_default(),
        )?;
    }

    let q8act = q8act.map(PreparedAttentionProjections::into_owned);
    let functions = functions.clone();
    let transfers_per_launch = attention_transfers_per_launch(&shared.qkvzba, &shared.output)?;
    let mut replay_key = CudaCommandReplayKeyBuilder::new(
        provider_fingerprint,
        "vnext_gated_delta_recurrent_attention",
    )
    .bytes(projection.replay_tag().as_bytes())
    .boolean(shape.mxfp8)
    .u64(shape.hidden_size)
    .u64(shape.key_heads)
    .u64(shape.value_heads)
    .u64(shape.key_head_dim)
    .u64(shape.value_head_dim)
    .u64(shape.qkv_features)
    .u64(shape.value_features)
    .u64(shape.qkvz_features)
    .u64(shape.ba_features)
    .u64(shape.conv_kernel)
    .u64(shape.conv_state_width)
    .f32(shape.epsilon)
    .u64(shape.layer_index)
    .bytes(shape.decay_parameterization.as_str().as_bytes())
    .bytes(shape.value_head_mapping.as_str().as_bytes())
    .u64(total_tokens)
    .u64(layout.required_bytes)
    .u64(binding_layout.required_bytes)
    .u64(STATE_BINDING_SLOT_BYTES)
    .boolean(candidate)
    .boolean(use_packed)
    .u64(launches.len() as u64);
    replay_key = shared.qkvzba.bind_replay_topology(replay_key);
    replay_key = shared.output.bind_replay_topology(replay_key);
    if let Some(plan) = &q8act {
        replay_key = plan.replay_key(replay_key)?.u64(required_bytes);
    }
    for tokens in &participant_token_counts {
        replay_key = replay_key.u64(*tokens);
    }
    for launch in &launches {
        replay_key = replay_key
            .u64(launch.input_region as u64)
            .u64(launch.output_region as u64)
            .u64(launch.state_binding_offset)
            .u64(launch.candidate_binding_offset.unwrap_or(u64::MAX))
            .u64(launch.host_control as u64)
            .u64(
                launch
                    .host_token_seq_indices
                    .map_or(u64::MAX, |index| index as u64),
            )
            .bytes(launch.execution_form.as_str().as_bytes())
            .boolean(launch.mixed_chunked)
            .i32(launch.batch_i32)
            .u64(launch.tokens)
            .i32(launch.tokens_i32);
        replay_key = replay_key
            .boolean(launch.fused_gated_norm)
            .boolean(launch.gates_bf16_prefill_output());
    }
    let logical_compute_dispatches = launches.iter().try_fold(0_u64, |total, launch| {
        // The BF16 recurrent scan packs inputs and commits outputs around one
        // native dispatch. The F32 chunked path launches coefficients and scan.
        #[cfg(ferrum_native_flashinfer_gdn)]
        let bf16_extra = (3 * launch.fused_runs.len() as u64)
            .saturating_sub(2 + u64::from(launch.normalizes_in_bf16_pack()));
        #[cfg(not(ferrum_native_flashinfer_gdn))]
        let bf16_extra = 0;
        let count = attention_dispatches_per_launch(
            &shared.qkvzba,
            &shared.output,
            launch.tokens,
            launch.fused_gated_norm,
            shared.input_norm.is_some(),
        )?
        // Quantize the QKVZ and output GEMM activations, then project B/A separately.
        .checked_add(
            u64::from(matches!(
                launch.execution_form,
                GatedDeltaExecutionForm::ChunkedScan(_)
            )) + u64::from(launch.mixed_chunked)
                + 3 * u64::from(shape.mxfp8)
                + bf16_extra,
        )
        .ok_or("GDN dispatch count overflow")?
        .checked_sub(u64::from(launch.gates_bf16_prefill_output()))
        .ok_or("GDN gated output dispatch count underflow")?
        .checked_add(
            q8act
                .as_ref()
                .map_or(Ok(0), |p| p.pack_count(launch.tokens as u32))?,
        )
        .ok_or("Q8act recurrent dispatch count overflows")?;

        let (extra, _, reduction) = q8act
            .as_ref()
            .map(|p| p.upstream_work(launch.tokens as u32))
            .transpose()?
            .unwrap_or_default();
        let count =
            PreparedAttentionProjections::adjust_upstream_dispatch_count(count, extra, reduction)?;
        total
            .checked_add(count)
            .ok_or_else(|| "CUDA recurrent attention dispatch attribution overflows".to_owned())
    })?;
    let physical_transfer_commands = attributed_launches
        .checked_mul(transfers_per_launch)
        .ok_or_else(|| "CUDA recurrent attention transfer attribution overflows".to_owned())?;

    let physical_transfer_commands =
        launches
            .iter()
            .try_fold(physical_transfer_commands, |n, l| {
                n.checked_add(
                    q8act
                        .as_ref()
                        .map(|p| p.upstream_work(l.tokens as u32))
                        .transpose()?
                        .unwrap_or_default()
                        .1,
                )
                .ok_or_else(|| "attention transfer count overflows".to_owned())
            })?;

    let row_parts = super::ProjectionRows::new(
        &functions.ordered_rows,
        functions.participant_prefill
            && use_packed
            && (matches!(shared.qkvzba, SharedProjectionWeight::F16 { .. })
                || matches!(shared.output, SharedProjectionWeight::F16 { .. })),
        total_tokens,
        participant_count,
        invocation
            .participant_token_ranges()
            .iter()
            .map(|r| r.immediate_token_range()),
    )?;
    let dense_projections = u64::from(matches!(shared.qkvzba, SharedProjectionWeight::F16 { .. }))
        + u64::from(matches!(shared.output, SharedProjectionWeight::F16 { .. }));
    let tile_prepares = if row_parts.tiled() {
        [
            (&shared.qkvzba, shape.qkvzba_features, shape.hidden_size),
            (&shared.output, shape.hidden_size, shape.value_features),
        ]
        .into_iter()
        .filter(|(weight, outputs, inputs)| {
            matches!(weight, SharedProjectionWeight::F16 { .. })
                && super::ordered_rows::supports_shape(*outputs, *inputs)
        })
        .count() as u64
    } else {
        0
    };
    let logical_compute_dispatches = logical_compute_dispatches
        .checked_add(dense_projections * row_parts.parts.len().saturating_sub(1) as u64)
        .and_then(|count| count.checked_add(tile_prepares))
        .ok_or("GDN partition count overflow")?;
    let split_prefill = !row_parts.parts.is_empty();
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
    let enqueue = move |stream: &CudaStream,
                        blas: &CudaBlas,
                        regions: &[CudaBufferRegion],
                        host_storage: &[Box<[u8]>]| {
        let tiled = row_parts
            .tiled()
            .then(|| row_parts.with_tile(&regions[shared.scratch], tile_offset, tile_bytes))
            .transpose()?;
        for launch in &launches {
            enqueue_attention(
                tiled.as_ref().unwrap_or(&row_parts),
                stream,
                blas,
                &functions,
                cuda_shape,
                shape,
                layout,
                &shared,
                projection,
                q8act.as_ref(),
                launch,
                regions,
                host_storage,
            )?;
        }
        Ok(())
    };
    let compute_command = if candidate && !candidate_replay {
        // Eager command retains both read-only originals and all candidate outputs
        // through its completion fence without exposing a replay segment.
        compute_regions.extend(compute_fence_dependencies);
        CudaDeviceCommand::operation_with_host_storage_and_blas(
            "vnext_gated_delta_candidate_scan",
            compute_regions,
            host_storage,
            enqueue,
        )
    } else {
        CudaDeviceCommand::replayable_operation_with_host_storage_blas_and_fence_dependencies(
            if candidate {
                "vnext_gated_delta_candidate_scan"
            } else {
                "vnext_gated_delta_recurrent_attention"
            },
            compute_regions,
            host_storage,
            compute_fence_dependencies,
            replay_key.finish(),
            enqueue,
        )
    }
    .and_then(|command| {
        command.with_work_attribution(
            if use_packed && !split_prefill {
                DeviceBatchingForm::Packed
            } else {
                DeviceBatchingForm::ParticipantLoop
            },
            participant_count,
            total_tokens,
            logical_compute_dispatches,
            physical_transfer_commands,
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

fn encode_reusable_attention_bindings(
    invocation: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    precision: AttentionPrecision,
) -> Result<EncodedReusableExecutionBindings<CudaDeviceCommand>, String> {
    if invocation.participants().is_empty()
        || invocation.operation().id.as_str() != precision.operation()
    {
        return Err("CUDA recurrent attention received another or empty operation".to_owned());
    }
    let program_binding = invocation.program_binding().cloned().ok_or_else(|| {
        "CUDA recurrent direct execution requires a compiled program binding".to_owned()
    })?;
    let total_tokens = invocation.work_shape().immediate_tokens();
    let participant_count = u32::try_from(invocation.participants().len())
        .map_err(|_| "CUDA recurrent attention participant count exceeds u32".to_owned())?;
    let binding_layout = StateBindingLayout::new(invocation.participants().len())?;
    let destination = super::shared_binding_region(&invocation, binding_layout.required_bytes)?;
    let mut writes = Vec::with_capacity(invocation.participants().len());
    let mut fence_dependencies =
        Vec::with_capacity(invocation.participants().len().saturating_mul(2));

    // The sealed program identity already binds static attributes, weights,
    // scratch, launch topology, and provider implementation. The hot path
    // materializes only live recurrent-state addresses.
    for (participant_index, participant) in invocation.participants().iter().enumerate() {
        let conv_state = contiguous_region(
            participant,
            binding(
                participant.bindings(),
                ResolvedValueRole::Input,
                precision.inputs().conv_state,
            )?,
            precision.activation(),
        )?;
        let delta_state = contiguous_region(
            participant,
            binding(
                participant.bindings(),
                ResolvedValueRole::Input,
                precision.inputs().delta_state,
            )?,
            ElementType::F32,
        )?;
        writes.push(
            super::CudaProgramBindingWrite::new(
                binding_layout.offset(participant_index)?,
                state_binding_payload(&conv_state, &delta_state),
            )
            .map_err(|error| error.to_string())?,
        );
        fence_dependencies.push(conv_state);
        fence_dependencies.push(delta_state);
    }

    let binding_command = CudaDeviceCommand::program_binding_patch(
        "vnext_gated_delta_recurrent_attention_bindings",
        program_binding,
        destination,
        writes,
        fence_dependencies,
    )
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

fn state_binding_payload(
    conv_state: &CudaBufferRegion,
    delta_state: &CudaBufferRegion,
) -> Box<[u8]> {
    let mut payload = Vec::with_capacity(STATE_BINDING_SLOT_BYTES as usize);
    payload.extend_from_slice(&conv_state.device_ptr().to_le_bytes());
    payload.extend_from_slice(&delta_state.device_ptr().to_le_bytes());
    payload.into_boxed_slice()
}

fn enqueue_state_bindings(
    stream: &CudaStream,
    conv_state_type: ElementType,
    layout: StateBindingLayout,
    bindings: &[AttentionStateBinding],
    regions: &[CudaBufferRegion],
    host_storage: &[Box<[u8]>],
) -> Result<(), CudaDeviceRuntimeError> {
    let workspace = regions.first().ok_or_else(|| {
        CudaDeviceRuntimeError::contract("attention state binding workspace is missing")
    })?;
    if workspace.element_type() != ElementType::U8
        || workspace.length_bytes() < layout.required_bytes
    {
        return Err(CudaDeviceRuntimeError::contract(
            "attention state binding workspace differs from its admitted estimate",
        ));
    }
    for binding in bindings {
        let states = regions
            .get(binding.first_state_region..binding.first_state_region.saturating_add(2))
            .ok_or_else(|| {
                CudaDeviceRuntimeError::contract(
                    "attention state binding physical regions are missing",
                )
            })?;
        let payload = host_storage.get(binding.host_binding).ok_or_else(|| {
            CudaDeviceRuntimeError::contract("attention state binding payload is missing")
        })?;
        if states[0].element_type() != conv_state_type
            || states[0].length_bytes() != binding.conv_state_bytes
            || states[1].element_type() != ElementType::F32
            || states[1].length_bytes() != binding.delta_state_bytes
            || payload.len() != STATE_BINDING_SLOT_BYTES as usize
        {
            return Err(CudaDeviceRuntimeError::contract(
                "attention state binding payload differs from its physical state",
            ));
        }
        let conv_pointer = u64::from_le_bytes(
            payload[0..8]
                .try_into()
                .expect("validated recurrent binding pointer width"),
        );
        let delta_pointer = u64::from_le_bytes(
            payload[8..16]
                .try_into()
                .expect("validated recurrent binding pointer width"),
        );
        if conv_pointer != states[0].device_ptr() || delta_pointer != states[1].device_ptr() {
            return Err(CudaDeviceRuntimeError::contract(
                "attention state binding pointers changed after encoding",
            ));
        }
        let destination = scratch_pointer(workspace.device_ptr(), binding.binding_offset)?;
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                destination,
                payload.as_ref(),
                stream.cu_stream(),
            )
        }
        .map_err(|error| CudaDeviceRuntimeError::driver("attention state binding upload", error))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn enqueue_attention(
    row_parts: &super::ProjectionRows,
    stream: &CudaStream,
    blas: &CudaBlas,
    functions: &AttentionFunctions,
    cuda: CudaAttentionShape,
    shape: AttentionShape,
    layout: ScratchLayout,
    shared: &SharedRegions,
    projection: AttentionProjection,
    q8act: Option<&PreparedAttentionProjections>,
    launch: &AttentionLaunch,
    regions: &[CudaBufferRegion],
    host_storage: &[Box<[u8]>],
) -> Result<(), CudaDeviceRuntimeError> {
    let scratch = &regions[shared.scratch];
    if scratch.length_bytes() < layout.required_bytes {
        return Err(CudaDeviceRuntimeError::contract(
            "recurrent attention scratch is smaller than its admitted estimate",
        ));
    }
    #[cfg(feature = "vllm-marlin")]
    let marlin_workspace = match projection {
        AttentionProjection::MarlinFp8 { runtime, .. }
        | AttentionProjection::CompressedTensorsMarlin { runtime } => {
            let offset = layout.projection_workspace.ok_or_else(|| {
                CudaDeviceRuntimeError::contract("attention lacks its Marlin workspace")
            })?;
            Some(runtime.invocation_workspace(stream, scratch, offset)?)
        }
        _ => None,
    };
    let binding = &regions[shared.binding];
    let state_binding = scratch_pointer(binding.device_ptr(), launch.state_binding_offset)?;
    let candidate_binding = launch
        .candidate_binding_offset
        .map(|offset| scratch_pointer(binding.device_ptr(), offset))
        .transpose()?;
    let scratch_base = scratch.device_ptr();
    let cu_seqlens = scratch_base;
    let token_seq_indices = scratch_pointer(scratch_base, layout.token_seq_indices)?;
    unsafe {
        cudarc::driver::result::memcpy_htod_async(
            cu_seqlens,
            host_storage[launch.host_control].as_ref(),
            stream.cu_stream(),
        )
    }
    .map_err(|error| CudaDeviceRuntimeError::driver("attention sequence upload", error))?;
    let token_index_bytes = usize::try_from(
        launch
            .tokens
            .checked_mul(ElementType::U32.size_bytes())
            .ok_or_else(|| {
                CudaDeviceRuntimeError::contract("attention token index size overflows")
            })?,
    )
    .map_err(|_| CudaDeviceRuntimeError::contract("attention token index size exceeds usize"))?;
    if let Some(host_token_seq_indices) = launch.host_token_seq_indices {
        let payload = host_storage.get(host_token_seq_indices).ok_or_else(|| {
            CudaDeviceRuntimeError::contract("attention token sequence payload is missing")
        })?;
        if payload.len() != token_index_bytes {
            return Err(CudaDeviceRuntimeError::contract(
                "attention token sequence payload differs from its admitted token count",
            ));
        }
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                token_seq_indices,
                payload.as_ref(),
                stream.cu_stream(),
            )
        }
        .map_err(|error| {
            CudaDeviceRuntimeError::driver("attention token sequence upload", error)
        })?;
    } else {
        unsafe {
            cudarc::driver::result::memset_d8_async(
                token_seq_indices,
                0,
                token_index_bytes,
                stream.cu_stream(),
            )
        }
        .map_err(|error| CudaDeviceRuntimeError::driver("attention token index zero", error))?;
    }

    let input = regions[launch.input_region].device_ptr();
    let output = regions[launch.output_region].device_ptr();
    let normalized = if shared.input_norm.is_some() || shape.mxfp8 {
        scratch_pointer(scratch_base, layout.normalized)?
    } else {
        input
    };
    let qkvzba = scratch_pointer(scratch_base, layout.qkvzba)?;
    let z = scratch_pointer(scratch_base, layout.z_or_activation)?;
    let query = scratch_pointer(scratch_base, layout.query)?;
    let key = scratch_pointer(scratch_base, layout.key)?;
    let value = scratch_pointer(scratch_base, layout.value)?;
    let g = scratch_pointer(scratch_base, layout.g)?;
    let beta = scratch_pointer(scratch_base, layout.beta)?;
    let core = scratch_pointer(scratch_base, layout.core)?;
    let gated = scratch_pointer(scratch_base, layout.gated)?;
    let projected = if shared.input_norm.is_some() {
        scratch_pointer(scratch_base, layout.projected)?
    } else {
        output
    };
    let final_conv_state = scratch_pointer(scratch_base, layout.conv_state)?;

    if let Some(weight) = shared.input_norm {
        launch_rms_norm(
            stream,
            &functions.rms_norm,
            input,
            regions[weight].device_ptr(),
            normalized,
            launch.tokens,
            cuda.hidden_size,
            cuda.epsilon,
        )?;
    }
    let mx = if shape.mxfp8 {
        Some(functions.mxfp8.as_ref().ok_or_else(|| {
            CudaDeviceRuntimeError::contract("MXFP8 unavailable for recurrent operation")
        })?)
    } else {
        None
    };
    if let Some(mx) = mx {
        let packed = checked_i32(shape.qkvzba_features, "GDN output stride")
            .map_err(CudaDeviceRuntimeError::contract)?;
        let qkvz = checked_i32(shape.qkvz_features, "GDN QKVZ width")
            .map_err(CudaDeviceRuntimeError::contract)?;
        let ba_weight = match &shared.qkvzba {
            SharedProjectionWeight::Bf16 { region } => {
                let weight = regions[*region].device_ptr();
                mx.round(
                    stream,
                    input,
                    normalized,
                    launch.tokens_i32,
                    cuda.hidden_size,
                )?;
                functions.bf16_gemv.project(
                    stream,
                    blas,
                    normalized,
                    weight,
                    qkvzba,
                    launch.tokens_i32,
                    qkvz,
                    cuda.hidden_size,
                    packed,
                    "MXFP8 GDN QKVZ projection",
                )?;
                weight
                    .checked_add(shape.qkvz_features * shape.hidden_size * 2)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract("GDN BA weight pointer overflow")
                    })?
            }
            SharedProjectionWeight::Mxfp8Qkvzba { values, scales, ba } => {
                // Normalization scratch is at least K BF16s/token. Until the recurrence starts,
                // value scratch has 4*V bytes/token; native selection requires V >= K.
                if shape.value_features < shape.hidden_size {
                    return Err(CudaDeviceRuntimeError::contract(
                        "MXFP8 activation scales exceed GDN value scratch",
                    ));
                }
                let activation = [normalized, value];
                mx.pack(
                    stream,
                    input,
                    activation,
                    launch.tokens_i32,
                    cuda.hidden_size,
                )?;
                mx.project_packed(
                    stream,
                    [regions[*values].device_ptr(), regions[*scales].device_ptr()],
                    activation,
                    qkvzba,
                    [launch.tokens_i32, qkvz, cuda.hidden_size],
                    packed,
                )?;
                regions[*ba].device_ptr()
            }
            _ => {
                return Err(CudaDeviceRuntimeError::contract(
                    "invalid MXFP8 GDN QKVZBA physical layout",
                ))
            }
        };
        // B and A have original BF16 coefficients and consume the original input.
        let ba_output = qkvzba
            .checked_add(shape.qkvz_features * 2)
            .ok_or_else(|| CudaDeviceRuntimeError::contract("GDN BA output pointer overflow"))?;
        super::launch_gemm_dense_16(
            blas,
            input,
            ba_weight,
            ba_output,
            launch.tokens_i32,
            packed - qkvz,
            cuda.hidden_size,
            packed,
            super::cudaDataType_t::CUDA_R_16BF,
            "BF16 GDN BA projection",
        )?;
    } else {
        launch_attention_projection(
            row_parts,
            stream,
            blas,
            projection,
            &shared.qkvzba,
            &functions.bf16_gemv,
            &functions.native,
            #[cfg(feature = "vllm-marlin")]
            &functions.projection_stitch,
            normalized,
            qkvzba,
            scratch,
            #[cfg(feature = "vllm-marlin")]
            marlin_workspace.as_ref(),
            layout,
            regions,
            launch.tokens_i32,
            checked_i32(shape.qkvzba_features, "attention QKVZBA width")
                .map_err(CudaDeviceRuntimeError::contract)?,
            cuda.hidden_size,
            "attention QKVZBA GEMM",
            q8act.map(|plan| (plan, ProjectionRole::GatedDeltaInput)),
            functions.q8act.as_ref(),
        )?;
    }

    launch_prepare(AttentionPrepareRequest {
        stream,
        function: functions.prepare_for(shape.decay_parameterization),
        buffers: AttentionPrepareBuffers {
            qkvzba,
            conv_weight: regions[shared.conv].device_ptr(),
            state_binding,
            a_log: regions[shared.a_log].device_ptr(),
            dt_bias: regions[shared.dt_bias].device_ptr(),
            cu_seqlens,
            token_seq_indices,
            query,
            key,
            value,
            z,
            g,
            beta,
            final_conv_state,
        },
        context: AttentionPrepareContext {
            tokens: launch.tokens,
            tokens_i32: launch.tokens_i32,
            batch: launch.batch_i32,
            physical: cuda,
            logical: shape,
        },
    })?;
    let conv_state_elements = i32::try_from(
        shape
            .conv_state_elements()
            .map_err(CudaDeviceRuntimeError::contract)?,
    )
    .map_err(|_| {
        CudaDeviceRuntimeError::contract("attention convolution state elements exceed i32")
    })?;
    if let Some(candidate_binding) = candidate_binding {
        let candidates = functions
            .candidates
            .as_ref()
            .ok_or_else(|| CudaDeviceRuntimeError::contract("candidate kernels are unavailable"))?;
        candidate_scan::launch_convolution(
            stream,
            &candidates.convolution,
            qkvzba,
            state_binding,
            candidate_binding,
            cu_seqlens,
            launch.batch_i32,
            shape,
        )?;
    } else {
        launch_conv_state_commit(
            stream,
            &functions.conv_state_commit,
            final_conv_state,
            state_binding,
            launch.batch_i32,
            conv_state_elements,
        )?;
    }
    let normalize_in_pack = launch.normalizes_in_bf16_pack();
    if !normalize_in_pack {
        launch_qk_norm(
            stream,
            &functions.qk_norm,
            query,
            key,
            launch.tokens,
            launch.tokens_i32,
            cuda,
        )?;
    }
    match launch.execution_form {
        #[cfg(ferrum_native_flashinfer_gdn)]
        _ if !launch.fused_runs.is_empty() => {
            // The short recurrence consumes and commits only its own rows.
            // Finish it before reusing long participant workspaces for BF16 packing.
            if launch.mixed_chunked {
                functions
                    .chunked_scan
                    .as_ref()
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract("mixed GDN short scan is unavailable")
                    })?
                    .launch_short(
                        stream,
                        [query, key, value, g, beta],
                        state_binding,
                        cu_seqlens,
                        core,
                        launch.batch_i32,
                        cuda,
                    )?;
            }
            let fused = functions.bf16_prefill.as_ref().ok_or_else(|| {
                CudaDeviceRuntimeError::contract("fused GDN prefill is unavailable")
            })?;
            let gated_output =
                launch
                    .gates_bf16_prefill_output()
                    .then(|| fused_prefill::GatedOutput {
                        z,
                        weight: regions[shared.norm].device_ptr(),
                        destination: gated,
                    });
            for run in &launch.fused_runs {
                fused.launch(
                    stream,
                    *run,
                    cuda,
                    [query, key, value, g, beta],
                    state_binding,
                    cu_seqlens,
                    core,
                    qkvzba,
                    normalize_in_pack,
                    gated_output,
                )?;
            }
        }
        GatedDeltaExecutionForm::ChunkedScan(plan) => {
            functions
                .chunked_scan
                .as_ref()
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract("chunked GDN functions are unavailable")
                })?
                .launch(
                    stream,
                    query,
                    key,
                    value,
                    g,
                    beta,
                    state_binding,
                    cu_seqlens,
                    core,
                    qkvzba,
                    shape.qkvzba_features,
                    launch.batch_i32,
                    plan.token_count().min(launch.tokens),
                    launch.mixed_chunked,
                    cuda,
                )?;
        }
        _ => {
            launch_delta_with_candidates(
                stream,
                functions,
                query,
                key,
                value,
                g,
                beta,
                state_binding,
                cu_seqlens,
                core,
                launch.batch_i32,
                launch.tokens_i32,
                cuda,
                candidate_binding,
            )?;
        }
    }
    let projection_input = if launch.gates_bf16_prefill_output() {
        gated
    } else {
        launch_gated_norm_epilogue(
            stream,
            functions,
            core,
            z,
            regions[shared.norm].device_ptr(),
            gated,
            launch.tokens,
            cuda,
            launch.fused_gated_norm,
        )?
    };
    if let SharedProjectionWeight::Mxfp8 { values, scales } = shared.output {
        // The recurrence has consumed QKVZBA and F32 value scratch. Their per-token
        // reservations provide at least K bytes of coefficients and 4*K scale bytes
        // (one padded 128-row tile at C1), independently of the request count.
        mx.ok_or_else(|| {
            CudaDeviceRuntimeError::contract("MXFP8 GDN requires declared group-32 activations")
        })?
        .project(
            stream,
            projection_input,
            [regions[values].device_ptr(), regions[scales].device_ptr()],
            [qkvzba, value],
            projected,
            [launch.tokens_i32, cuda.hidden_size, cuda.value_features],
        )?;
    } else {
        if let Some(mx) = mx {
            mx.round(
                stream,
                projection_input,
                projection_input,
                launch.tokens_i32,
                cuda.value_features,
            )?;
        }
        launch_attention_projection(
            row_parts,
            stream,
            blas,
            projection,
            &shared.output,
            &functions.bf16_gemv,
            &functions.native,
            #[cfg(feature = "vllm-marlin")]
            &functions.projection_stitch,
            projection_input,
            projected,
            scratch,
            #[cfg(feature = "vllm-marlin")]
            marlin_workspace.as_ref(),
            layout,
            regions,
            launch.tokens_i32,
            cuda.hidden_size,
            cuda.value_features,
            "attention output GEMM",
            q8act.map(|plan| (plan, ProjectionRole::GatedDeltaOutput)),
            functions.q8act.as_ref(),
        )?;
    }
    if shared.input_norm.is_none() {
        return Ok(());
    }
    launch_residual(
        stream,
        &functions.residual_add,
        input,
        projected,
        output,
        launch
            .tokens
            .checked_mul(shape.hidden_size)
            .ok_or_else(|| CudaDeviceRuntimeError::contract("attention residual size overflows"))?,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_attention_projection(
    row_parts: &super::ProjectionRows,
    stream: &CudaStream,
    blas: &CudaBlas,
    projection: AttentionProjection,
    weight: &SharedProjectionWeight,
    bf16_gemv: &super::bf16_gemv::Bf16Gemv,
    native: &CudaNativeBlockKernels,
    #[cfg(feature = "vllm-marlin")] projection_stitch: &CudaFunction,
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
    q8act: Option<(&PreparedAttentionProjections, ProjectionRole)>,
    q8_kernels: Option<&Q8ActKernels>,
) -> Result<(), CudaDeviceRuntimeError> {
    if let Some((plan, role)) = q8act {
        if plan.is_upstream_for_rows(rows as u32)
            && matches!(weight, SharedProjectionWeight::Native { .. })
        {
            return plan.launch_upstream(
                native,
                stream,
                role,
                input,
                output,
                u32::try_from(rows).map_err(|_| {
                    CudaDeviceRuntimeError::contract("invalid upstream attention rows")
                })?,
                u32::try_from(output_features).map_err(|_| {
                    CudaDeviceRuntimeError::contract("invalid upstream attention stride")
                })?,
                scratch,
                layout.required_bytes,
                layout
                    .projection_staging
                    .map(|offset| scratch_pointer(scratch.device_ptr(), offset))
                    .transpose()?
                    .unwrap_or(0),
            );
        }
        let retained = plan
            .projection(role)
            .map_err(CudaDeviceRuntimeError::contract)?;
        if let SharedProjectionWeight::Native {
            first_region,
            parts,
        } = weight
        {
            let kernels = q8_kernels.ok_or_else(|| {
                CudaDeviceRuntimeError::contract(
                    "retained attention Q8act plan has no implementation",
                )
            })?;
            let (workspace, bytes) = plan.workspace(scratch, layout.required_bytes, rows as u64)?;
            let pointers = regions[*first_region..*first_region + weights::region_count(parts)]
                .iter()
                .map(CudaBufferRegion::device_ptr)
                .collect::<Vec<_>>();
            return kernels.launch(
                native,
                stream,
                retained,
                parts,
                &pointers,
                input,
                output,
                u32::try_from(rows).map_err(|_| {
                    CudaDeviceRuntimeError::contract("invalid attention projection rows")
                })?,
                u32::try_from(output_features).map_err(|_| {
                    CudaDeviceRuntimeError::contract("invalid attention projection width")
                })?,
                workspace,
                bytes,
                layout
                    .projection_staging
                    .map(|offset| scratch_pointer(scratch.device_ptr(), offset))
                    .transpose()?
                    .unwrap_or(0),
            );
        }
        if retained.has_staged_leaf() {
            return Err(CudaDeviceRuntimeError::contract(
                "staged attention leaf has no native physical projection",
            ));
        }
    }
    match *weight {
        SharedProjectionWeight::Native {
            first_region,
            ref parts,
        } => native_projection::launch(
            stream,
            native,
            parts,
            &regions[first_region..first_region + weights::region_count(parts)],
            input,
            output,
            rows,
            output_features,
            input_features,
            layout
                .projection_staging
                .map(|offset| scratch_pointer(scratch.device_ptr(), offset))
                .transpose()?
                .unwrap_or(0),
        ),
        SharedProjectionWeight::Mxfp8 { .. } | SharedProjectionWeight::Mxfp8Qkvzba { .. } => {
            Err(CudaDeviceRuntimeError::contract(
                "MXFP8 GDN requires the group-scaled projection launcher",
            ))
        }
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
        SharedProjectionWeight::Bf16 { region } => bf16_gemv.project(
            stream,
            blas,
            input,
            regions[region].device_ptr(),
            output,
            rows,
            output_features,
            input_features,
            output_features,
            operation,
        ),
        #[cfg(feature = "vllm-marlin")]
        SharedProjectionWeight::MarlinFp8 {
            packed_region,
            scales_region,
            group_size,
        } => {
            let AttentionProjection::MarlinFp8 { runtime, .. } = projection else {
                return Err(CudaDeviceRuntimeError::contract(format!(
                    "{operation} has Marlin FP8 weights without an admitted projection runtime"
                )));
            };
            let workspace_offset = layout.projection_workspace.ok_or_else(|| {
                CudaDeviceRuntimeError::contract(format!(
                    "{operation} lacks its admitted Marlin FP8 workspace"
                ))
            })?;
            let workspace_bytes = runtime
                .workspace_bytes()
                .map_err(CudaDeviceRuntimeError::contract)?;
            let workspace_end = workspace_offset
                .checked_add(workspace_bytes)
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(format!(
                        "{operation} Marlin FP8 workspace range overflows"
                    ))
                })?;
            if workspace_end > scratch.length_bytes() {
                return Err(CudaDeviceRuntimeError::contract(format!(
                    "{operation} Marlin FP8 workspace exceeds attention scratch"
                )));
            }
            marlin_workspace
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract("missing invocation Marlin workspace")
                })?
                .launch(
                    crate::backend::cuda::vllm_marlin::MarlinF16WeightType::E4M3Fn,
                    input,
                    regions[packed_region].device_ptr(),
                    regions[scales_region].device_ptr(),
                    None,
                    output,
                    rows,
                    output_features,
                    input_features,
                    group_size,
                    operation,
                )
        }
        #[cfg(feature = "vllm-marlin")]
        SharedProjectionWeight::SegmentedMarlin { parts, part_count } => {
            let runtime = match projection {
                AttentionProjection::MarlinFp8 {
                    runtime,
                    segmented: true,
                }
                | AttentionProjection::CompressedTensorsMarlin { runtime } => runtime,
                _ => {
                    return Err(CudaDeviceRuntimeError::contract(format!(
                        "{operation} has segmented Marlin weights without an admitted projection runtime"
                    )))
                }
            };
            if part_count == 0 || part_count > parts.len() {
                return Err(CudaDeviceRuntimeError::contract(format!(
                    "{operation} has an invalid segmented Marlin part count"
                )));
            }
            let workspace_offset = layout.projection_workspace.ok_or_else(|| {
                CudaDeviceRuntimeError::contract(format!(
                    "{operation} lacks its admitted segmented Marlin workspace"
                ))
            })?;
            let workspace_bytes = runtime
                .workspace_bytes()
                .map_err(CudaDeviceRuntimeError::contract)?;
            let workspace_end = workspace_offset
                .checked_add(workspace_bytes)
                .ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(format!(
                        "{operation} segmented Marlin workspace range overflows"
                    ))
                })?;
            if workspace_end > scratch.length_bytes() {
                return Err(CudaDeviceRuntimeError::contract(format!(
                    "{operation} segmented Marlin workspace exceeds attention scratch"
                )));
            }
            let direct = part_count == 1;
            let (staging_base, staging_capacity) = if direct {
                (0, 0)
            } else {
                let staging_offset = layout.projection_staging.ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(format!(
                        "{operation} lacks its admitted segmented projection staging"
                    ))
                })?;
                let capacity = layout
                    .z_or_activation
                    .checked_sub(staging_offset)
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(format!(
                            "{operation} segmented projection staging range is invalid"
                        ))
                    })?;
                (
                    scratch_pointer(scratch.device_ptr(), staging_offset)?,
                    capacity,
                )
            };
            let mut staging_cursor = 0_u64;
            for (part_index, part) in parts.into_iter().take(part_count).enumerate() {
                let part = part.ok_or_else(|| {
                    CudaDeviceRuntimeError::contract(format!(
                        "{operation} segmented Marlin part {part_index} is absent"
                    ))
                })?;
                let (output_offset, part_output_features) = match part {
                    SegmentedProjectionPart::F16 {
                        output_offset,
                        output_features,
                        ..
                    }
                    | SegmentedProjectionPart::MarlinFp8 {
                        output_offset,
                        output_features,
                        ..
                    }
                    | SegmentedProjectionPart::CompressedTensorsMarlin {
                        output_offset,
                        output_features,
                        ..
                    } => (output_offset, output_features),
                };
                if output_offset < 0
                    || part_output_features <= 0
                    || output_offset
                        .checked_add(part_output_features)
                        .is_none_or(|end| end > output_features)
                {
                    return Err(CudaDeviceRuntimeError::contract(format!(
                        "{operation} segmented Marlin part {part_index} exceeds the output width"
                    )));
                }
                if direct && (output_offset != 0 || part_output_features != output_features) {
                    return Err(CudaDeviceRuntimeError::contract(format!(
                        "{operation} direct segmented Marlin part does not cover the output"
                    )));
                }
                let part_bytes = u64::try_from(rows)
                    .ok()
                    .and_then(|rows| rows.checked_mul(part_output_features as u64))
                    .and_then(|elements| elements.checked_mul(ElementType::F16.size_bytes()))
                    .ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(format!(
                            "{operation} segmented Marlin part staging size overflows"
                        ))
                    })?;
                let destination = if direct {
                    output
                } else {
                    let staging_end = staging_cursor.checked_add(part_bytes).ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(format!(
                            "{operation} segmented Marlin staging range overflows"
                        ))
                    })?;
                    if staging_end > staging_capacity {
                        return Err(CudaDeviceRuntimeError::contract(format!(
                            "{operation} segmented Marlin staging exceeds its admitted estimate"
                        )));
                    }
                    scratch_pointer(staging_base, staging_cursor)?
                };
                match part {
                    SegmentedProjectionPart::F16 { region, .. } => launch_gemm_f16(
                        blas,
                        input,
                        regions[region].device_ptr(),
                        destination,
                        rows,
                        part_output_features,
                        input_features,
                        operation,
                    )?,
                    SegmentedProjectionPart::MarlinFp8 {
                        packed_region,
                        scales_region,
                        group_size,
                        ..
                    } => {
                        if !matches!(projection, AttentionProjection::MarlinFp8 { .. }) {
                            return Err(CudaDeviceRuntimeError::contract(format!(
                                "{operation} contains an FP8 segment under another Marlin ABI"
                            )));
                        }
                        marlin_workspace
                            .ok_or_else(|| {
                                CudaDeviceRuntimeError::contract(
                                    "missing invocation Marlin workspace",
                                )
                            })?
                            .launch(
                                MarlinF16WeightType::E4M3Fn,
                                input,
                                regions[packed_region].device_ptr(),
                                regions[scales_region].device_ptr(),
                                None,
                                destination,
                                rows,
                                part_output_features,
                                input_features,
                                group_size,
                                operation,
                            )?;
                    }
                    SegmentedProjectionPart::CompressedTensorsMarlin {
                        packed_region,
                        scales_region,
                        zero_points_region,
                        group_size,
                        ..
                    } => {
                        if !matches!(
                            projection,
                            AttentionProjection::CompressedTensorsMarlin { .. }
                        ) {
                            return Err(CudaDeviceRuntimeError::contract(format!(
                                "{operation} contains a compressed-tensors segment under another Marlin ABI"
                            )));
                        }
                        marlin_workspace
                            .ok_or_else(|| {
                                CudaDeviceRuntimeError::contract(
                                    "missing invocation Marlin workspace",
                                )
                            })?
                            .launch(
                                MarlinF16WeightType::U4,
                                input,
                                regions[packed_region].device_ptr(),
                                regions[scales_region].device_ptr(),
                                Some(regions[zero_points_region].device_ptr()),
                                destination,
                                rows,
                                part_output_features,
                                input_features,
                                group_size,
                                operation,
                            )?;
                    }
                }
                if !direct {
                    launch_projection_stitch(
                        stream,
                        projection_stitch,
                        destination,
                        output,
                        rows,
                        part_output_features,
                        output_features,
                        output_offset,
                        operation,
                    )?;
                    staging_cursor = staging_cursor.checked_add(part_bytes).ok_or_else(|| {
                        CudaDeviceRuntimeError::contract(format!(
                            "{operation} segmented Marlin staging cursor overflows"
                        ))
                    })?;
                }
            }
            Ok(())
        }
    }
}

#[cfg(feature = "vllm-marlin")]
#[allow(clippy::too_many_arguments)]
fn launch_projection_stitch(
    stream: &CudaStream,
    function: &CudaFunction,
    source: u64,
    destination: u64,
    rows: i32,
    source_width: i32,
    destination_width: i32,
    destination_offset: i32,
    operation: &'static str,
) -> Result<(), CudaDeviceRuntimeError> {
    let elements = u64::try_from(rows)
        .ok()
        .and_then(|rows| rows.checked_mul(source_width as u64))
        .ok_or_else(|| {
            CudaDeviceRuntimeError::contract(format!(
                "{operation} projection stitch size overflows"
            ))
        })?;
    let mut builder = stream.launch_builder(function);
    builder.arg(&source);
    builder.arg(&destination);
    builder.arg(&rows);
    builder.arg(&source_width);
    builder.arg(&destination_width);
    builder.arg(&destination_offset);
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (
                checked_grid(elements, THREADS_PER_BLOCK, "attention projection stitch")?,
                1,
                1,
            ),
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map(|_| ())
    .map_err(|error| CudaDeviceRuntimeError::driver(operation, error))
}

#[derive(Clone, Copy)]
struct AttentionPrepareBuffers {
    qkvzba: u64,
    conv_weight: u64,
    state_binding: u64,
    a_log: u64,
    dt_bias: u64,
    cu_seqlens: u64,
    token_seq_indices: u64,
    query: u64,
    key: u64,
    value: u64,
    z: u64,
    g: u64,
    beta: u64,
    final_conv_state: u64,
}

impl AttentionPrepareBuffers {
    fn kernel_arguments(self) -> [u64; 14] {
        [
            self.qkvzba,
            self.conv_weight,
            self.state_binding,
            self.a_log,
            self.dt_bias,
            self.cu_seqlens,
            self.token_seq_indices,
            self.query,
            self.key,
            self.value,
            self.z,
            self.g,
            self.beta,
            self.final_conv_state,
        ]
    }
}

#[derive(Clone, Copy)]
struct AttentionPrepareContext {
    tokens: u64,
    tokens_i32: i32,
    batch: i32,
    physical: CudaAttentionShape,
    logical: AttentionShape,
}

struct AttentionPrepareRequest<'a> {
    stream: &'a CudaStream,
    function: &'a CudaFunction,
    buffers: AttentionPrepareBuffers,
    context: AttentionPrepareContext,
}

impl AttentionFunctions {
    fn prepare_for(&self, decay: GatedDeltaDecayParameterization) -> &CudaFunction {
        match decay {
            GatedDeltaDecayParameterization::LogRate => &self.prepare,
            GatedDeltaDecayParameterization::NegativeRate => &self.prepare_negative_rate,
        }
    }
}

fn launch_prepare(request: AttentionPrepareRequest<'_>) -> Result<(), CudaDeviceRuntimeError> {
    let AttentionPrepareRequest {
        stream,
        function,
        buffers,
        context,
    } = request;
    let AttentionPrepareContext {
        tokens,
        tokens_i32,
        batch,
        physical,
        logical,
    } = context;
    if batch <= 0 {
        return Err(CudaDeviceRuntimeError::contract(
            "attention prepare batch is not positive",
        ));
    }
    let batch_u64 = u64::try_from(batch)
        .map_err(|_| CudaDeviceRuntimeError::contract("attention batch exceeds u64"))?;
    let total = tokens
        .checked_mul(logical.qkv_features)
        .and_then(|conv| {
            tokens
                .checked_mul(logical.value_heads)
                .map(|gate| conv.max(gate))
        })
        .and_then(|work| {
            logical
                .conv_state_elements()
                .ok()
                .and_then(|state| state.checked_mul(batch_u64))
                .map(|state| work.max(state))
        })
        .ok_or_else(|| CudaDeviceRuntimeError::contract("attention prepare work overflows"))?;
    let grid = checked_grid(total, THREADS_PER_BLOCK, "attention prepare")?;
    let mut builder = stream.launch_builder(function);
    let kernel_arguments = buffers.kernel_arguments();
    for pointer in &kernel_arguments {
        builder.arg(pointer);
    }
    let dimensions = [
        batch,
        tokens_i32,
        physical.key_heads,
        physical.value_heads,
        physical.key_head_dim,
        physical.value_head_dim,
        physical.conv_kernel,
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
    .map_err(|error| CudaDeviceRuntimeError::driver("attention prepare launch", error))
}

fn launch_conv_state_commit(
    stream: &CudaStream,
    function: &CudaFunction,
    source: u64,
    state_binding: u64,
    batch: i32,
    elements_per_sequence: i32,
) -> Result<(), CudaDeviceRuntimeError> {
    if batch <= 0 || elements_per_sequence <= 0 {
        return Err(CudaDeviceRuntimeError::contract(
            "attention convolution state commit is empty",
        ));
    }
    let elements = i64::from(batch)
        .checked_mul(i64::from(elements_per_sequence))
        .and_then(|elements| u64::try_from(elements).ok())
        .ok_or_else(|| {
            CudaDeviceRuntimeError::contract("attention convolution state commit size overflows")
        })?;
    let mut builder = stream.launch_builder(function);
    builder.arg(&source);
    builder.arg(&state_binding);
    builder.arg(&batch);
    builder.arg(&elements_per_sequence);
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (
                checked_grid(
                    elements,
                    THREADS_PER_BLOCK,
                    "attention convolution state commit",
                )?,
                1,
                1,
            ),
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map(|_| ())
    .map_err(|error| {
        CudaDeviceRuntimeError::driver("attention convolution state commit launch", error)
    })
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
    let rows = checked_u32(tokens, "attention RMSNorm rows")?;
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
    .map_err(|error| CudaDeviceRuntimeError::driver("attention RMSNorm launch", error))
}

const GDN_QK_NORM_EPSILON: f32 = 1.0e-6;

fn launch_qk_norm(
    stream: &CudaStream,
    function: &CudaFunction,
    query: u64,
    key: u64,
    tokens: u64,
    tokens_i32: i32,
    shape: CudaAttentionShape,
) -> Result<(), CudaDeviceRuntimeError> {
    let rows = tokens
        .checked_mul(shape.key_heads as u64)
        .ok_or_else(|| CudaDeviceRuntimeError::contract("attention QK rows overflow"))?;
    let mut builder = stream.launch_builder(function);
    builder.arg(&query);
    builder.arg(&key);
    builder.arg(&tokens_i32);
    builder.arg(&shape.key_heads);
    builder.arg(&shape.key_head_dim);
    builder.arg(&GDN_QK_NORM_EPSILON);
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (checked_u32(rows, "attention QK rows")?, 1, 1),
            block_dim: (
                (shape.key_head_dim as u32).next_power_of_two().min(256),
                1,
                1,
            ),
            shared_mem_bytes: 0,
        })
    }
    .map(|_| ())
    .map_err(|error| CudaDeviceRuntimeError::driver("attention QK norm launch", error))
}

#[allow(clippy::too_many_arguments)]
fn launch_delta(
    stream: &CudaStream,
    functions: &AttentionFunctions,
    query: u64,
    key: u64,
    value: u64,
    g: u64,
    beta: u64,
    state_binding: u64,
    cu_seqlens: u64,
    output: u64,
    batch: i32,
    tokens: i32,
    shape: CudaAttentionShape,
) -> Result<(), CudaDeviceRuntimeError> {
    launch_delta_with_candidates(
        stream,
        functions,
        query,
        key,
        value,
        g,
        beta,
        state_binding,
        cu_seqlens,
        output,
        batch,
        tokens,
        shape,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_delta_with_candidates(
    stream: &CudaStream,
    functions: &AttentionFunctions,
    query: u64,
    key: u64,
    value: u64,
    g: u64,
    beta: u64,
    state_binding: u64,
    cu_seqlens: u64,
    output: u64,
    batch: i32,
    tokens: i32,
    shape: CudaAttentionShape,
    candidate_binding: Option<u64>,
) -> Result<(), CudaDeviceRuntimeError> {
    if batch <= 0 {
        return Err(CudaDeviceRuntimeError::contract(
            "attention delta batch is not positive",
        ));
    }
    let decode128 = functions.delta_decode128.as_ref().filter(|_| {
        shape.tiled_delta
            && candidate_binding.is_none()
            && tokens == batch
            && (4..=32).contains(&batch)
    });
    let function = if let Some(decode) = decode128 {
        decode
    } else if candidate_binding.is_some() {
        let candidates = functions.candidates.as_ref().ok_or_else(|| {
            CudaDeviceRuntimeError::contract("candidate delta kernels are unavailable")
        })?;
        if shape.tiled_delta {
            &candidates.tiled_delta
        } else {
            &candidates.delta
        }
    } else {
        match (shape.tiled_delta, shape.value_head_mapping) {
            (false, GatedDeltaValueHeadMapping::GroupedByKeyHead) => &functions.delta,
            (true, GatedDeltaValueHeadMapping::GroupedByKeyHead) => &functions.delta_tiled,
            (false, GatedDeltaValueHeadMapping::InterleavedByKeyHead) => {
                &functions.delta_interleaved
            }
            (true, GatedDeltaValueHeadMapping::InterleavedByKeyHead) => {
                &functions.delta_tiled_interleaved
            }
        }
    };
    let pointers = [
        query,
        key,
        value,
        g,
        beta,
        state_binding,
        cu_seqlens,
        output,
    ];
    let dimensions = [
        batch,
        tokens,
        shape.key_heads,
        shape.value_heads,
        shape.key_head_dim,
        shape.value_head_dim,
    ];
    let use_qk_l2norm = 0_i32;
    let mut builder = stream.launch_builder(function);
    for pointer in &pointers {
        builder.arg(pointer);
    }
    for dimension in &dimensions {
        builder.arg(dimension);
    }
    let interleaved =
        i32::from(shape.value_head_mapping == GatedDeltaValueHeadMapping::InterleavedByKeyHead);
    let (grid_dim, threads) = if decode128.is_some() {
        builder.arg(&shape.scale).arg(&interleaved);
        ((16, shape.value_heads as u32, batch as u32), 128)
    } else if shape.tiled_delta {
        builder.arg(&shape.scale);
        (
            (
                (shape.value_head_dim as u32).div_ceil(16),
                shape.value_heads as u32,
                batch as u32,
            ),
            256,
        )
    } else {
        builder.arg(&use_qk_l2norm);
        builder.arg(&shape.scale);
        (
            (shape.value_heads as u32, batch as u32, 1),
            shape.value_head_dim.min(256) as u32,
        )
    };
    if let Some(ref pointer) = candidate_binding {
        builder.arg(pointer).arg(&interleaved);
    }
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim,
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map(|_| ())
    .map_err(|error| CudaDeviceRuntimeError::driver("attention delta launch", error))
}

#[allow(clippy::too_many_arguments)]
fn launch_gated_norm(
    stream: &CudaStream,
    function: &CudaFunction,
    core: u64,
    z: u64,
    weight: u64,
    output: u64,
    tokens: u64,
    shape: CudaAttentionShape,
) -> Result<(), CudaDeviceRuntimeError> {
    let rows = tokens
        .checked_mul(shape.value_heads as u64)
        .ok_or_else(|| CudaDeviceRuntimeError::contract("attention gated rows overflow"))?;
    let rows_i32 = i32::try_from(rows)
        .map_err(|_| CudaDeviceRuntimeError::contract("attention gated rows exceed i32"))?;
    let mut builder = stream.launch_builder(function);
    builder.arg(&core);
    builder.arg(&z);
    builder.arg(&weight);
    builder.arg(&output);
    builder.arg(&rows_i32);
    builder.arg(&shape.value_head_dim);
    builder.arg(&shape.epsilon);
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (checked_u32(rows, "attention gated rows")?, 1, 1),
            block_dim: (
                (shape.value_head_dim as u32).next_power_of_two().min(256),
                1,
                1,
            ),
            shared_mem_bytes: 0,
        })
    }
    .map(|_| ())
    .map_err(|error| CudaDeviceRuntimeError::driver("attention gated norm launch", error))
}

#[allow(clippy::too_many_arguments)]
fn launch_gated_norm_epilogue(
    stream: &CudaStream,
    functions: &AttentionFunctions,
    core: u64,
    z: u64,
    weight: u64,
    gated_scratch: u64,
    tokens: u64,
    shape: CudaAttentionShape,
    fused: bool,
) -> Result<u64, CudaDeviceRuntimeError> {
    launch_gated_norm(
        stream,
        if fused {
            &functions.gated_norm_f16
        } else {
            &functions.gated_norm
        },
        core,
        z,
        weight,
        gated_scratch,
        tokens,
        shape,
    )?;
    if fused {
        // The existing F32 scratch has at least this many F16 elements. Retain
        // its original budget/owner and leave z read-only in the fused kernel.
        Ok(gated_scratch)
    } else {
        let elements = tokens
            .checked_mul(shape.value_features as u64)
            .ok_or_else(|| CudaDeviceRuntimeError::contract("attention cast size overflows"))?;
        launch_cast(stream, &functions.f32_to_f16, gated_scratch, z, elements)?;
        Ok(z)
    }
}

fn launch_cast(
    stream: &CudaStream,
    function: &CudaFunction,
    input: u64,
    output: u64,
    elements: u64,
) -> Result<(), CudaDeviceRuntimeError> {
    let elements_i32 = i32::try_from(elements)
        .map_err(|_| CudaDeviceRuntimeError::contract("attention cast size exceeds i32"))?;
    let mut builder = stream.launch_builder(function);
    builder.arg(&input);
    builder.arg(&output);
    builder.arg(&elements_i32);
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (
                checked_grid(elements, THREADS_PER_BLOCK, "attention cast")?,
                1,
                1,
            ),
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map(|_| ())
    .map_err(|error| CudaDeviceRuntimeError::driver("attention cast launch", error))
}

fn launch_residual(
    stream: &CudaStream,
    function: &CudaFunction,
    input: u64,
    branch: u64,
    output: u64,
    elements: u64,
) -> Result<(), CudaDeviceRuntimeError> {
    let elements_i32 = i32::try_from(elements)
        .map_err(|_| CudaDeviceRuntimeError::contract("attention residual size exceeds i32"))?;
    let mut builder = stream.launch_builder(function);
    builder.arg(&input);
    builder.arg(&branch);
    builder.arg(&output);
    builder.arg(&elements_i32);
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (
                checked_grid(elements, THREADS_PER_BLOCK, "attention residual")?,
                1,
                1,
            ),
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map(|_| ())
    .map_err(|error| CudaDeviceRuntimeError::driver("attention residual launch", error))
}

fn validate_signature(
    participant: &OperationInvocation<'_, CudaDeviceBuffer>,
    shape: AttentionShape,
    precision: AttentionPrecision,
) -> Result<(), String> {
    if precision.candidate_scan() {
        candidate_scan::validate_outputs(participant, shape)?;
    }
    let value = |ordinal| binding(participant.bindings(), ResolvedValueRole::Input, ordinal);
    let hidden = value(0)?;
    let output = binding(participant.bindings(), ResolvedValueRole::Output, 0)?;
    let [tokens, hidden_width] = hidden.tensor().dimensions() else {
        return Err("recurrent attention hidden input is not two-dimensional".to_owned());
    };
    let ports = precision.inputs();
    if let Some(ordinal) = ports.input_norm {
        let norm = value(ordinal)?;
        if norm.tensor().dimensions() != [shape.hidden_size]
            || !contiguous(norm, precision.activation())
        {
            return Err("recurrent attention input norm shape or dtype differs".to_owned());
        }
    }
    let expected = [
        (
            value(ports.qkvzba)?,
            vec![shape.qkvzba_features, shape.hidden_size],
            precision.activation(),
        ),
        (
            value(ports.conv)?,
            vec![shape.qkv_features, shape.conv_kernel],
            precision.activation(),
        ),
        (
            value(ports.a_log)?,
            vec![shape.value_heads],
            ElementType::F32,
        ),
        (
            value(ports.dt_bias)?,
            vec![shape.value_heads],
            ElementType::F32,
        ),
        (
            value(ports.norm)?,
            vec![shape.value_head_dim],
            ElementType::F32,
        ),
        (
            value(ports.output)?,
            vec![shape.hidden_size, shape.value_features],
            precision.activation(),
        ),
        (
            value(ports.conv_state)?,
            vec![shape.qkv_features, shape.conv_state_width],
            precision.activation(),
        ),
        (
            value(ports.delta_state)?,
            vec![shape.value_heads, shape.value_head_dim, shape.key_head_dim],
            ElementType::F32,
        ),
    ];
    if *tokens == 0
        || *hidden_width != shape.hidden_size
        || output.tensor().dimensions() != [*tokens, shape.hidden_size]
        || !contiguous(hidden, precision.hidden())
        || !contiguous(output, precision.hidden())
        || expected.iter().any(|(binding, dimensions, element_type)| {
            binding.tensor().dimensions() != dimensions.as_slice()
                || !contiguous(binding, *element_type)
        })
    {
        return Err("recurrent attention signature differs from its resolved shape".to_owned());
    }
    Ok(())
}

fn push_shared_weight(
    regions: &mut Vec<CudaBufferRegion>,
    invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ordinal: u32,
    element_type: ElementType,
) -> Result<usize, String> {
    let index = regions.len();
    regions.push(super::shared_full_region(
        invocation,
        ResolvedValueRole::Input,
        ordinal,
        element_type,
    )?);
    Ok(index)
}

#[cfg(feature = "vllm-marlin")]
fn projection_output_parts<'a>(
    layout: &'a PhysicalWeightLayout,
    logical_dimensions: &[u64],
) -> Result<Vec<(&'a PhysicalWeightLayout, u64, u64)>, String> {
    let [output_features, input_features] = logical_dimensions else {
        return Err("segmented attention projection must be rank two".to_owned());
    };
    match layout {
        layout @ PhysicalWeightLayout::Quantized { .. } => Ok(vec![(layout, 0, *output_features)]),
        PhysicalWeightLayout::Composite { parts } => {
            if parts.is_empty() || parts.len() > 4 {
                return Err("segmented attention projection requires one to four parts".to_owned());
            }
            let mut cursor = 0_u64;
            let mut resolved = Vec::with_capacity(parts.len());
            for part in parts {
                if part.logical_offsets != [cursor, 0]
                    || part.extents.len() != 2
                    || part.extents[0] == 0
                    || part.extents[1] != *input_features
                    || !matches!(
                        part.layout.as_ref(),
                        PhysicalWeightLayout::Quantized { .. }
                            | PhysicalWeightLayout::Dense { .. }
                            | PhysicalWeightLayout::Stored { .. }
                    )
                {
                    return Err(
                        "segmented attention composite is not a flat contiguous output partition"
                            .to_owned(),
                    );
                }
                resolved.push((part.layout.as_ref(), cursor, part.extents[0]));
                cursor = cursor
                    .checked_add(part.extents[0])
                    .ok_or_else(|| "attention projection part coverage overflows".to_owned())?;
            }
            if cursor != *output_features {
                return Err("segmented attention parts do not cover the output width".to_owned());
            }
            Ok(resolved)
        }
        _ => Err("segmented attention projection must be quantized or composite".to_owned()),
    }
}

#[cfg(feature = "vllm-marlin")]
fn push_shared_compressed_tensors_projection(
    regions: &mut Vec<CudaBufferRegion>,
    invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ordinal: u32,
    logical_dimensions: &[u64],
) -> Result<SharedProjectionWeight, String> {
    let first_participant = &invocation.participants()[0];
    let first_binding = binding(
        first_participant.bindings(),
        ResolvedValueRole::Input,
        ordinal,
    )?;
    let first_weight = first_binding.weight().ok_or_else(|| {
        format!("attention projection input {ordinal} lacks a physical weight layout")
    })?;
    let first_parts = projection_output_parts(first_weight.physical_layout(), logical_dimensions)?;
    let mut encoded = [None; 4];

    for (part_index, (first_layout, output_offset, output_features)) in
        first_parts.iter().copied().enumerate()
    {
        let part_dimensions = [output_features, logical_dimensions[1]];
        match first_layout {
            PhysicalWeightLayout::Quantized { .. } => {
                let first = resolve_compressed_tensors_marlin_layout(
                    first_participant,
                    first_binding,
                    first_layout,
                    &part_dimensions,
                )?;
                for participant in &invocation.participants()[1..] {
                    let candidate_binding =
                        binding(participant.bindings(), ResolvedValueRole::Input, ordinal)?;
                    let candidate_weight = candidate_binding.weight().ok_or_else(|| {
                        format!(
                            "attention projection input {ordinal} lacks a candidate weight layout"
                        )
                    })?;
                    let candidate_parts = projection_output_parts(
                        candidate_weight.physical_layout(),
                        logical_dimensions,
                    )?;
                    if candidate_parts.len() != first_parts.len() {
                        return Err(
                            "compressed-tensors attention part count differs across participants"
                                .to_owned(),
                        );
                    }
                    let (candidate_layout, candidate_offset, candidate_features) =
                        candidate_parts.get(part_index).copied().ok_or_else(|| {
                            "attention projection candidate part is absent".to_owned()
                        })?;
                    if candidate_offset != output_offset || candidate_features != output_features {
                        return Err(
                            "attention projection composite placement differs across participants"
                                .to_owned(),
                        );
                    }
                    let candidate = resolve_compressed_tensors_marlin_layout(
                        participant,
                        candidate_binding,
                        candidate_layout,
                        &part_dimensions,
                    )?;
                    if candidate.logical_dimensions() != first.logical_dimensions()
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
                        return Err(
                            "compressed-tensors attention Marlin part is not shared by all participants"
                                .to_owned(),
                        );
                    }
                }
                let group_size = i32::try_from(first.group_size())
                    .map_err(|_| "attention Marlin group size exceeds i32".to_owned())?;
                let [packed, scales, zero_points] = first.into_regions();
                let packed_region = regions.len();
                regions.push(packed);
                let scales_region = regions.len();
                regions.push(scales);
                let zero_points_region = regions.len();
                regions.push(zero_points);
                encoded[part_index] = Some(SegmentedProjectionPart::CompressedTensorsMarlin {
                    packed_region,
                    scales_region,
                    zero_points_region,
                    group_size,
                    output_offset: checked_i32(output_offset, "attention output offset")?,
                    output_features: checked_i32(output_features, "attention part width")?,
                });
            }
            PhysicalWeightLayout::Dense { .. } | PhysicalWeightLayout::Stored { .. } => {
                let first_region = resolve_dense_f16_layout_region(
                    first_participant,
                    first_binding,
                    first_layout,
                    &part_dimensions,
                )?;
                for participant in &invocation.participants()[1..] {
                    let candidate_binding =
                        binding(participant.bindings(), ResolvedValueRole::Input, ordinal)?;
                    let candidate_weight = candidate_binding.weight().ok_or_else(|| {
                        "attention dense projection candidate lacks a weight layout".to_owned()
                    })?;
                    let candidate_parts = projection_output_parts(
                        candidate_weight.physical_layout(),
                        logical_dimensions,
                    )?;
                    if candidate_parts.len() != first_parts.len() {
                        return Err(
                            "compressed-tensors attention part count differs across participants"
                                .to_owned(),
                        );
                    }
                    let (candidate_layout, candidate_offset, candidate_features) = candidate_parts
                        .get(part_index)
                        .copied()
                        .ok_or_else(|| "attention dense candidate part is absent".to_owned())?;
                    let candidate_region = resolve_dense_f16_layout_region(
                        participant,
                        candidate_binding,
                        candidate_layout,
                        &part_dimensions,
                    )?;
                    if candidate_offset != output_offset
                        || candidate_features != output_features
                        || !super::same_physical_region(&first_region, &candidate_region)
                    {
                        return Err(
                            "attention dense projection part is not shared by all participants"
                                .to_owned(),
                        );
                    }
                }
                let region = regions.len();
                regions.push(first_region);
                encoded[part_index] = Some(SegmentedProjectionPart::F16 {
                    region,
                    output_offset: checked_i32(output_offset, "attention output offset")?,
                    output_features: checked_i32(output_features, "attention part width")?,
                });
            }
            _ => {
                return Err(
                    "compressed-tensors attention composite contains an unsupported layout"
                        .to_owned(),
                )
            }
        }
    }
    Ok(SharedProjectionWeight::SegmentedMarlin {
        parts: encoded,
        part_count: first_parts.len(),
    })
}

#[cfg(feature = "vllm-marlin")]
fn push_shared_marlin_fp8_projection(
    regions: &mut Vec<CudaBufferRegion>,
    invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ordinal: u32,
    logical_dimensions: &[u64],
) -> Result<SharedProjectionWeight, String> {
    let first_participant = &invocation.participants()[0];
    let first_binding = binding(
        first_participant.bindings(),
        ResolvedValueRole::Input,
        ordinal,
    )?;
    let first_weight = first_binding.weight().ok_or_else(|| {
        format!("attention projection input {ordinal} lacks a physical weight layout")
    })?;
    let first_parts = projection_output_parts(first_weight.physical_layout(), logical_dimensions)?;
    let mut encoded = [None; 4];

    for (part_index, (first_layout, output_offset, output_features)) in
        first_parts.iter().copied().enumerate()
    {
        let part_dimensions = [output_features, logical_dimensions[1]];
        match first_layout {
            PhysicalWeightLayout::Quantized { .. } => {
                let first = resolve_marlin_fp8_layout(
                    first_participant,
                    first_binding,
                    first_layout,
                    &part_dimensions,
                )?;
                if first.output_features() != output_features
                    || first.input_features() != logical_dimensions[1]
                {
                    return Err(format!(
                        "attention projection input {ordinal} FP8 part {part_index} resolved inconsistent dimensions"
                    ));
                }
                for participant in &invocation.participants()[1..] {
                    let candidate_binding =
                        binding(participant.bindings(), ResolvedValueRole::Input, ordinal)?;
                    let candidate_weight = candidate_binding.weight().ok_or_else(|| {
                        format!(
                            "attention projection input {ordinal} lacks a candidate weight layout"
                        )
                    })?;
                    let candidate_parts = projection_output_parts(
                        candidate_weight.physical_layout(),
                        logical_dimensions,
                    )?;
                    if candidate_parts.len() != first_parts.len() {
                        return Err(
                            "attention FP8 projection part count differs across participants"
                                .to_owned(),
                        );
                    }
                    let (candidate_layout, candidate_offset, candidate_features) =
                        candidate_parts.get(part_index).copied().ok_or_else(|| {
                            "attention FP8 projection candidate part is absent".to_owned()
                        })?;
                    if candidate_offset != output_offset || candidate_features != output_features {
                        return Err(
                            "attention FP8 projection placement differs across participants"
                                .to_owned(),
                        );
                    }
                    let candidate = resolve_marlin_fp8_layout(
                        participant,
                        candidate_binding,
                        candidate_layout,
                        &part_dimensions,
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
                        return Err(
                            "attention FP8 Marlin part is not shared by all participants"
                                .to_owned(),
                        );
                    }
                }
                let group_size = first.group_size();
                let [packed, scales] = first.into_regions();
                let packed_region = regions.len();
                regions.push(packed);
                let scales_region = regions.len();
                regions.push(scales);
                encoded[part_index] = Some(SegmentedProjectionPart::MarlinFp8 {
                    packed_region,
                    scales_region,
                    group_size,
                    output_offset: checked_i32(output_offset, "attention output offset")?,
                    output_features: checked_i32(output_features, "attention part width")?,
                });
            }
            PhysicalWeightLayout::Dense { .. } | PhysicalWeightLayout::Stored { .. } => {
                let first_region = resolve_dense_f16_layout_region(
                    first_participant,
                    first_binding,
                    first_layout,
                    &part_dimensions,
                )?;
                for participant in &invocation.participants()[1..] {
                    let candidate_binding =
                        binding(participant.bindings(), ResolvedValueRole::Input, ordinal)?;
                    let candidate_weight = candidate_binding.weight().ok_or_else(|| {
                        "attention FP8 dense candidate lacks a weight layout".to_owned()
                    })?;
                    let candidate_parts = projection_output_parts(
                        candidate_weight.physical_layout(),
                        logical_dimensions,
                    )?;
                    if candidate_parts.len() != first_parts.len() {
                        return Err(
                            "attention FP8 projection part count differs across participants"
                                .to_owned(),
                        );
                    }
                    let (candidate_layout, candidate_offset, candidate_features) = candidate_parts
                        .get(part_index)
                        .copied()
                        .ok_or_else(|| "attention FP8 dense candidate part is absent".to_owned())?;
                    let candidate_region = resolve_dense_f16_layout_region(
                        participant,
                        candidate_binding,
                        candidate_layout,
                        &part_dimensions,
                    )?;
                    if candidate_offset != output_offset
                        || candidate_features != output_features
                        || !super::same_physical_region(&first_region, &candidate_region)
                    {
                        return Err(
                            "attention FP8 dense part is not shared by all participants".to_owned()
                        );
                    }
                }
                let region = regions.len();
                regions.push(first_region);
                encoded[part_index] = Some(SegmentedProjectionPart::F16 {
                    region,
                    output_offset: checked_i32(output_offset, "attention output offset")?,
                    output_features: checked_i32(output_features, "attention part width")?,
                });
            }
            _ => {
                return Err(
                    "attention FP8 composite contains an unsupported physical layout".to_owned(),
                )
            }
        }
    }

    Ok(SharedProjectionWeight::SegmentedMarlin {
        parts: encoded,
        part_count: first_parts.len(),
    })
}

fn validate_projection_weights(
    support: ProjectionWeightSupport,
    values: &[ResolvedValueBinding],
    ports: [u32; 2],
    allow: bool,
) -> Result<(), String> {
    if allow && support == ProjectionWeightSupport::DenseBf16 {
        if mxfp8_qkvzba::components(binding(values, ResolvedValueRole::Input, ports[0])?)?.is_none()
        {
            support.validate_values(values, &ports[..1])?;
        }
        if super::mxfp8_weights::components(binding(values, ResolvedValueRole::Input, ports[1])?)?
            .is_none()
        {
            support.validate_values(values, &ports[1..])?;
        }
        return Ok(());
    }
    support.validate_values(values, &ports)
}

fn push_shared_projection_weight(
    regions: &mut Vec<CudaBufferRegion>,
    invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ordinal: u32,
    logical_dimensions: &[u64],
    qkvz: Option<u64>,
    activation: ElementType,
) -> Result<SharedProjectionWeight, String> {
    let [expected_output_features, expected_input_features] = logical_dimensions else {
        return Err(format!(
            "attention projection input {ordinal} must have two logical dimensions"
        ));
    };
    if activation == ElementType::Bf16 {
        if let Some(q) = qkvz {
            if let Some(parts) = mxfp8_qkvzba::shared(invocation, ordinal, q, logical_dimensions)? {
                let values = regions.len();
                regions.extend(parts);
                return Ok(SharedProjectionWeight::Mxfp8Qkvzba {
                    values,
                    scales: values + 1,
                    ba: values + 2,
                });
            }
        }
        if let Some(pair) =
            super::mxfp8_weights::shared_regions(invocation, ordinal, logical_dimensions)?
        {
            let values = regions.len();
            regions.extend(pair);
            return Ok(SharedProjectionWeight::Mxfp8 {
                values,
                scales: values + 1,
            });
        }
        return Ok(SharedProjectionWeight::Bf16 {
            region: push_shared_weight(regions, invocation, ordinal, ElementType::Bf16)?,
        });
    }
    if native_projection::uses_native(invocation.participants()[0].bindings())? {
        return native_projection::resolve_shared(regions, invocation, ordinal, logical_dimensions);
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
            format!("attention projection input {ordinal} lacks its physical weight layout")
        })?;
        let quantization_formats = first_layout.quantization_formats();
        if quantization_formats.len() > 1 {
            return Err(format!(
                "attention projection input {ordinal} has more than one quantization format"
            ));
        }
        match quantization_formats
            .iter()
            .next()
            .map(|format| format.as_str())
        {
            Some(COMPRESSED_TENSORS_MARLIN_QUANTIZATION_FORMAT_ID) => {
                return push_shared_compressed_tensors_projection(
                    regions,
                    invocation,
                    ordinal,
                    logical_dimensions,
                );
            }
            Some(MARLIN_FP8_QUANTIZATION_FORMAT_ID)
            | Some(MARLIN_FP8_GROUP128_QUANTIZATION_FORMAT_ID)
                if matches!(
                    first_layout.physical_layout(),
                    PhysicalWeightLayout::Composite { .. }
                ) =>
            {
                return push_shared_marlin_fp8_projection(
                    regions,
                    invocation,
                    ordinal,
                    logical_dimensions,
                );
            }
            Some(MARLIN_FP8_QUANTIZATION_FORMAT_ID)
            | Some(MARLIN_FP8_GROUP128_QUANTIZATION_FORMAT_ID) => {}
            Some(other) => {
                return Err(format!(
                    "attention projection input {ordinal} has unsupported quantization format {other:?}"
                ));
            }
            None => {
                return Ok(SharedProjectionWeight::F16 {
                    region: push_shared_weight(regions, invocation, ordinal, ElementType::F16)?,
                });
            }
        }
        {
            let first =
                resolve_marlin_fp8_weight(first_participant, first_binding, logical_dimensions)?;
            if first.output_features() != *expected_output_features
                || first.input_features() != *expected_input_features
            {
                return Err(format!(
                    "attention projection input {ordinal} resolved inconsistent Marlin dimensions"
                ));
            }
            for participant in &invocation.participants()[1..] {
                let candidate = resolve_marlin_fp8_weight(
                    participant,
                    binding(participant.bindings(), ResolvedValueRole::Input, ordinal)?,
                    logical_dimensions,
                )?;
                if !super::same_physical_region(first.packed_region(), candidate.packed_region())
                    || !super::same_physical_region(
                        first.scales_region(),
                        candidate.scales_region(),
                    )
                    || candidate.group_size() != first.group_size()
                {
                    return Err(format!(
                        "attention projection input {ordinal} is not shared by all participants"
                    ));
                }
            }
            let group_size = first.group_size();
            let [packed, scales] = first.into_regions();
            let packed_region = regions.len();
            regions.push(packed);
            let scales_region = regions.len();
            regions.push(scales);
            return Ok(SharedProjectionWeight::MarlinFp8 {
                packed_region,
                scales_region,
                group_size,
            });
        }
    }

    #[cfg(not(feature = "vllm-marlin"))]
    {
        Ok(SharedProjectionWeight::F16 {
            region: push_shared_weight(regions, invocation, ordinal, ElementType::F16)?,
        })
    }
}

fn shared_scratch_region(
    invocation: &BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    required_bytes: u64,
) -> Result<CudaBufferRegion, String> {
    let first = scratch_region(&invocation.participants()[0], required_bytes)?;
    for participant in &invocation.participants()[1..] {
        let candidate = scratch_region(participant, required_bytes)?;
        if first.device_ptr() != candidate.device_ptr()
            || first.length_bytes() != candidate.length_bytes()
        {
            return Err("recurrent attention batch does not share invocation scratch".to_owned());
        }
    }
    Ok(first)
}

fn scratch_region(
    participant: &OperationInvocation<'_, CudaDeviceBuffer>,
    required_bytes: u64,
) -> Result<CudaBufferRegion, String> {
    let view = participant
        .scratch_view()
        .ok_or_else(|| "recurrent attention invocation has no scratch".to_owned())?;
    if view.descriptor().element_type != ElementType::U8
        || view.descriptor().size_bytes < required_bytes
    {
        return Err("recurrent attention scratch differs from its estimate".to_owned());
    }
    let translated = view
        .translate(0, view.descriptor().size_bytes)
        .map_err(|error| error.to_string())?;
    let mut physical = translated.iter();
    let region = physical
        .next()
        .ok_or_else(|| "recurrent attention scratch has no physical region".to_owned())?;
    if physical.next().is_some() {
        return Err("recurrent attention scratch is not physically contiguous".to_owned());
    }
    let (buffer, range, retention) = region.buffer_and_physical_range();
    buffer
        .retained_region(range, retention)
        .map_err(|error| error.to_string())
}

fn contiguous(binding: &ResolvedValueBinding, element_type: ElementType) -> bool {
    binding.tensor().element_type() == element_type
        && matches!(binding.tensor().layout(), ResolvedTensorLayout::Contiguous)
}

fn reserve_fixed(
    offset: &mut u64,
    elements: u64,
    element_type: ElementType,
) -> Result<u64, String> {
    let start = *offset;
    *offset = offset
        .checked_add(aligned_bytes(elements, element_type.size_bytes())?)
        .ok_or_else(|| "attention fixed scratch offset overflows".to_owned())?;
    Ok(start)
}

fn reserve_tokens(
    offset: &mut u64,
    elements_per_token: u64,
    element_type: ElementType,
    tokens: u64,
) -> Result<u64, String> {
    let start = *offset;
    let stride = aligned_bytes(elements_per_token, element_type.size_bytes())?;
    *offset = offset
        .checked_add(
            stride
                .checked_mul(tokens)
                .ok_or_else(|| "attention token scratch span overflows".to_owned())?,
        )
        .ok_or_else(|| "attention token scratch offset overflows".to_owned())?;
    Ok(start)
}

fn aligned_bytes(elements: u64, element_bytes: u64) -> Result<u64, String> {
    let bytes = elements
        .checked_mul(element_bytes)
        .ok_or_else(|| "attention scratch element count overflows".to_owned())?;
    bytes
        .checked_add(SCRATCH_ALIGNMENT - 1)
        .map(|value| value & !(SCRATCH_ALIGNMENT - 1))
        .filter(|value| *value > 0)
        .ok_or_else(|| "attention scratch alignment overflows".to_owned())
}

fn checked_product(factors: &[u64]) -> Result<u64, String> {
    factors.iter().try_fold(1_u64, |product, factor| {
        product
            .checked_mul(*factor)
            .ok_or_else(|| "attention launch extent overflows".to_owned())
    })
}

fn sequence_control(token_counts: &[u64]) -> Result<Box<[u8]>, String> {
    if token_counts.is_empty() {
        return Err("attention sequence control cannot be empty".to_owned());
    }
    let mut cumulative = 0_u64;
    let capacity = token_counts
        .len()
        .checked_add(1)
        .and_then(|entries| entries.checked_mul(4))
        .ok_or_else(|| "attention sequence control size overflows".to_owned())?;
    let mut control = Vec::with_capacity(capacity);
    control.extend_from_slice(&0_u32.to_le_bytes());
    for tokens in token_counts {
        if *tokens == 0 {
            return Err("attention sequence control contains an empty sequence".to_owned());
        }
        cumulative = cumulative
            .checked_add(*tokens)
            .ok_or_else(|| "attention sequence control token count overflows".to_owned())?;
        let cumulative = u32::try_from(cumulative)
            .map_err(|_| "attention sequence control exceeds u32".to_owned())?;
        control.extend_from_slice(&cumulative.to_le_bytes());
    }
    Ok(control.into_boxed_slice())
}

fn token_sequence_indices(token_counts: &[u64]) -> Result<Box<[u8]>, String> {
    let total_tokens = token_counts.iter().try_fold(0_u64, |total, tokens| {
        total
            .checked_add(*tokens)
            .ok_or_else(|| "attention token sequence index count overflows".to_owned())
    })?;
    let capacity = usize::try_from(total_tokens)
        .map_err(|_| "attention token sequence index count exceeds usize".to_owned())?
        .checked_mul(4)
        .ok_or_else(|| "attention token sequence index bytes overflow".to_owned())?;
    let mut indices = Vec::with_capacity(capacity);
    for (sequence, tokens) in token_counts.iter().enumerate() {
        let sequence = u32::try_from(sequence)
            .map_err(|_| "attention sequence index exceeds u32".to_owned())?;
        for _ in 0..*tokens {
            indices.extend_from_slice(&sequence.to_le_bytes());
        }
    }
    Ok(indices.into_boxed_slice())
}

fn scratch_pointer(base: u64, offset: u64) -> Result<u64, CudaDeviceRuntimeError> {
    base.checked_add(offset)
        .ok_or_else(|| CudaDeviceRuntimeError::contract("attention scratch pointer overflows"))
}

fn checked_grid(
    elements: u64,
    block_size: u32,
    context: &'static str,
) -> Result<u32, CudaDeviceRuntimeError> {
    u32::try_from(elements.div_ceil(u64::from(block_size)))
        .map_err(|_| CudaDeviceRuntimeError::contract(format!("{context} grid exceeds u32")))
}

fn checked_i32(value: u64, context: &str) -> Result<i32, String> {
    i32::try_from(value).map_err(|_| format!("{context} exceeds i32"))
}

fn checked_u32(value: u64, context: &str) -> Result<u32, CudaDeviceRuntimeError> {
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
        _ => Err(format!("CUDA attention lacks unsigned attribute {name:?}")),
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
        _ => return Err(format!("CUDA attention lacks rational attribute {name:?}")),
    };
    let value = (rational.numerator() as f64 / rational.denominator() as f64) as f32;
    if !value.is_finite() || value <= 0.0 {
        return Err(format!(
            "CUDA attention rational attribute {name:?} is not a positive f32"
        ));
    }
    Ok(value)
}

fn text_attribute<'a>(
    attributes: &'a BTreeMap<AttributeId, SemanticValue>,
    name: &str,
) -> Result<&'a str, String> {
    match attributes
        .iter()
        .find(|(attribute, _)| attribute.as_str() == name)
        .map(|(_, value)| value)
    {
        Some(SemanticValue::Text(value)) => Ok(value),
        _ => Err(format!("CUDA attention lacks text attribute {name:?}")),
    }
}

fn decay_parameterization_attribute(
    attributes: &BTreeMap<AttributeId, SemanticValue>,
) -> Result<GatedDeltaDecayParameterization, String> {
    let value = text_attribute(attributes, "decay_parameterization")?;
    GatedDeltaDecayParameterization::parse(value)
        .ok_or_else(|| format!("CUDA attention has unsupported decay parameterization {value:?}"))
}

fn value_head_mapping_attribute(
    attributes: &BTreeMap<AttributeId, SemanticValue>,
) -> Result<GatedDeltaValueHeadMapping, String> {
    let value = text_attribute(attributes, "value_head_mapping")?;
    GatedDeltaValueHeadMapping::parse(value)
        .ok_or_else(|| format!("CUDA attention has unsupported value-head mapping {value:?}"))
}

fn invalid_plan(reason: impl Into<String>) -> VNextError {
    VNextError::InvalidExecutionPlan {
        reason: reason.into(),
    }
}

#[cfg(all(test, feature = "vllm-marlin"))]
mod projection_stitch_tests;
#[cfg(test)]
mod recurrent_tests;

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "vllm-marlin")]
    use ferrum_runtime::{CompositeWeightPart, WeightId};

    pub(super) fn test_shape() -> AttentionShape {
        AttentionShape {
            mxfp8: false,
            hidden_size: 16,
            key_heads: 2,
            value_heads: 8,
            key_head_dim: 16,
            value_head_dim: 16,
            qkv_features: 192,
            value_features: 128,
            qkvz_features: 320,
            ba_features: 16,
            qkvzba_features: 336,
            conv_kernel: 4,
            conv_state_width: 3,
            epsilon: 1.0e-6,
            layer_index: 0,
            decay_parameterization: GatedDeltaDecayParameterization::LogRate,
            value_head_mapping: GatedDeltaValueHeadMapping::GroupedByKeyHead,
        }
    }

    #[test]
    fn launch_extent_validation_covers_packed_projection_strides() {
        let mut shape = test_shape();

        let tokens = i32::MAX as u64 / shape.qkvzba_features + 1;
        assert!(shape
            .validate_launch_extents(tokens)
            .unwrap_err()
            .contains("QKVZBA activation elements"));

        shape.ba_features = i32::MAX as u64;
        shape.qkvzba_features = shape.qkvz_features + shape.ba_features;
        assert!(shape
            .validate_launch_extents(2)
            .unwrap_err()
            .contains("QKVZBA activation elements"));
    }

    #[test]
    fn projection_staging_covers_the_wider_projection_output() {
        let mut shape = test_shape();
        assert_eq!(shape.projection_staging_features(), shape.qkvzba_features);
        shape.hidden_size = shape.qkvzba_features + 1;
        assert_eq!(shape.projection_staging_features(), shape.hidden_size);
    }

    #[cfg(feature = "vllm-marlin")]
    #[test]
    fn l40s_marlin_workspace_keeps_recurrent_scratch_estimator_and_layout_identical() {
        let shape = test_shape();
        let runtime = MarlinProjectionRuntime {
            multiprocessor_count: 142,
            device_ordinal: 0,
        };
        let raw_workspace_bytes = runtime.workspace_bytes().unwrap();
        assert_eq!(raw_workspace_bytes, 568);
        let reserved_workspace_bytes = aligned_bytes(raw_workspace_bytes, 1).unwrap();
        assert_eq!(reserved_workspace_bytes, 576);

        let projection = AttentionProjection::MarlinFp8 {
            runtime,
            segmented: true,
        };
        assert_eq!(
            projection.workspace_reservation_bytes().unwrap(),
            reserved_workspace_bytes
        );
        let total_tokens = 1;
        let participant_count = 1;
        let layout =
            ScratchLayout::new(shape, total_tokens, participant_count, projection).unwrap();
        let expected = shape.fixed_scratch_bytes().unwrap()
            + reserved_workspace_bytes
            + shape.scratch_bytes_per_sequence().unwrap() * participant_count as u64
            + (shape.scratch_bytes_per_token().unwrap()
                + projection
                    .staging_bytes_per_token(shape.projection_staging_features())
                    .unwrap())
                * total_tokens;
        assert_eq!(layout.required_bytes, expected);
    }

    #[test]
    fn reusable_topology_binds_participant_token_distribution() {
        let capabilities = GatedDeltaExecutionCapabilities::recurrent_only();
        let one_three =
            reusable_attention_topology_for_tokens(test_shape(), capabilities, 2, [1, 3]).unwrap();
        let two_two =
            reusable_attention_topology_for_tokens(test_shape(), capabilities, 2, [2, 2]).unwrap();
        let same_one_three =
            reusable_attention_topology_for_tokens(test_shape(), capabilities, 2, [1, 3]).unwrap();

        assert_ne!(one_three, two_two);
        assert_eq!(one_three, same_one_three);
    }

    #[test]
    fn prepare_buffers_preserve_kernel_argument_order() {
        let buffers = AttentionPrepareBuffers {
            qkvzba: 1,
            conv_weight: 2,
            state_binding: 3,
            a_log: 4,
            dt_bias: 5,
            cu_seqlens: 6,
            token_seq_indices: 7,
            query: 8,
            key: 9,
            value: 10,
            z: 11,
            g: 12,
            beta: 13,
            final_conv_state: 14,
        };

        assert_eq!(
            buffers.kernel_arguments(),
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        );
    }

    #[cfg(feature = "vllm-marlin")]
    fn dense_projection_part(
        index: usize,
        output_offset: u64,
        output_features: u64,
        input_features: u64,
    ) -> CompositeWeightPart {
        CompositeWeightPart {
            layout: Box::new(PhysicalWeightLayout::Dense {
                component_id: WeightId::new(format!("component.test.{index}"))
                    .expect("static test component id"),
            }),
            logical_offsets: vec![output_offset, 0],
            extents: vec![output_features, input_features],
        }
    }

    #[cfg(feature = "vllm-marlin")]
    fn qwen38_qkvzba_projection_layout() -> PhysicalWeightLayout {
        let input_features = 5_120;
        PhysicalWeightLayout::Composite {
            parts: vec![
                dense_projection_part(0, 0, 10_240, input_features),
                dense_projection_part(1, 10_240, 6_144, input_features),
                dense_projection_part(2, 16_384, 48, input_features),
                dense_projection_part(3, 16_432, 48, input_features),
            ],
        }
    }

    #[cfg(feature = "vllm-marlin")]
    #[test]
    fn qwen38_segmented_projection_topology_is_exact_and_fail_closed() {
        let layout = qwen38_qkvzba_projection_layout();
        let resolved = projection_output_parts(&layout, &[16_480, 5_120]).unwrap();
        assert_eq!(
            resolved
                .iter()
                .map(|(_, offset, width)| (*offset, *width))
                .collect::<Vec<_>>(),
            vec![(0, 10_240), (10_240, 6_144), (16_384, 48), (16_432, 48)]
        );

        let mut gap = layout.clone();
        let PhysicalWeightLayout::Composite { parts } = &mut gap else {
            unreachable!()
        };
        parts[1].logical_offsets[0] += 1;
        assert!(projection_output_parts(&gap, &[16_480, 5_120])
            .unwrap_err()
            .contains("flat contiguous output partition"));

        let mut column_slice = layout.clone();
        let PhysicalWeightLayout::Composite { parts } = &mut column_slice else {
            unreachable!()
        };
        parts[2].extents[1] -= 1;
        assert!(projection_output_parts(&column_slice, &[16_480, 5_120])
            .unwrap_err()
            .contains("flat contiguous output partition"));

        let mut nested = layout;
        let PhysicalWeightLayout::Composite { parts } = &mut nested else {
            unreachable!()
        };
        parts[0].layout = Box::new(PhysicalWeightLayout::Composite {
            parts: vec![dense_projection_part(9, 0, 10_240, 5_120)],
        });
        assert!(projection_output_parts(&nested, &[16_480, 5_120])
            .unwrap_err()
            .contains("flat contiguous output partition"));
    }

    #[cfg(feature = "vllm-marlin")]
    #[test]
    fn segmented_fp8_staging_dispatch_and_replay_topology_are_bound() {
        assert_eq!(
            segmented_projection_staging_bytes_per_token(16_480).unwrap(),
            32_960
        );
        assert_eq!(segmented_projection_staging_bytes_per_token(3).unwrap(), 16);
        assert!(segmented_projection_staging_bytes_per_token(u64::MAX).is_err());

        let dense_part = |region, output_offset, output_features| {
            Some(SegmentedProjectionPart::F16 {
                region,
                output_offset,
                output_features,
            })
        };
        let fp8_part =
            |packed_region, scales_region, group_size, output_offset, output_features| {
                Some(SegmentedProjectionPart::MarlinFp8 {
                    packed_region,
                    scales_region,
                    group_size,
                    output_offset,
                    output_features,
                })
            };
        let qkvzba = SharedProjectionWeight::SegmentedMarlin {
            parts: [
                fp8_part(0, 1, MARLIN_FP8_CHANNELWISE_GROUP_SIZE, 0, 10_240),
                fp8_part(2, 3, MARLIN_FP8_CHANNELWISE_GROUP_SIZE, 10_240, 6_144),
                dense_part(4, 16_384, 48),
                dense_part(5, 16_432, 48),
            ],
            part_count: 4,
        };
        let output = SharedProjectionWeight::MarlinFp8 {
            packed_region: 6,
            scales_region: 7,
            group_size: MARLIN_FP8_CHANNELWISE_GROUP_SIZE,
        };
        assert_eq!(qkvzba.dispatch_count(3).unwrap(), 8);
        assert_eq!(
            attention_dispatches_per_launch(&qkvzba, &output, 3, false, true).unwrap(),
            17
        );
        assert_eq!(qkvzba.marlin_workspace_zero_count().unwrap(), 2);
        assert_eq!(output.marlin_workspace_zero_count().unwrap(), 1);
        assert_eq!(attention_transfers_per_launch(&qkvzba, &output).unwrap(), 3);

        let canonical = qkvzba
            .bind_replay_topology(CudaCommandReplayKeyBuilder::new("test", "attention"))
            .finish();
        let changed = SharedProjectionWeight::SegmentedMarlin {
            parts: [
                fp8_part(0, 1, MARLIN_FP8_CHANNELWISE_GROUP_SIZE, 0, 10_240),
                fp8_part(2, 3, MARLIN_FP8_CHANNELWISE_GROUP_SIZE, 10_240, 6_144),
                dense_part(4, 16_384, 47),
                dense_part(5, 16_431, 49),
            ],
            part_count: 4,
        }
        .bind_replay_topology(CudaCommandReplayKeyBuilder::new("test", "attention"))
        .finish();
        assert!(canonical != changed);

        let group128 = SharedProjectionWeight::SegmentedMarlin {
            parts: [
                fp8_part(0, 1, 128, 0, 10_240),
                fp8_part(2, 3, 128, 10_240, 6_144),
                dense_part(4, 16_384, 48),
                dense_part(5, 16_432, 48),
            ],
            part_count: 4,
        }
        .bind_replay_topology(CudaCommandReplayKeyBuilder::new("test", "attention"))
        .finish();
        assert_ne!(canonical, group128);
    }
}
