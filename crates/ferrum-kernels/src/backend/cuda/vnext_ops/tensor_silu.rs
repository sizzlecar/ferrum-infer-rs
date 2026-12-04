//! Eager BF16 pointwise providers sharing one bounded native module.
//!
//! Each operation keeps its own descriptor, estimator and numerical identity.
//! Source/flags/PTX identity is not a claim that CUDA numerical qualification
//! passed, nor that libdevice and the Reference libm profile agree bitwise.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use cudarc::driver::{LaunchConfig, PushKernelArg};
use ferrum_runtime::{
    gated_residual_bf16_contract, gelu_tanh_bf16_contract, modulation_scale_bf16_contract,
    plain_residual_add_bf16_contract, silu_bf16_contract, silu_mul_bf16_contract,
    tanh_bf16_contract, AttributeId, BatchedOperationInvocation, CapabilityId, ContractVersion,
    DeviceDescriptor, DeviceRuntime, ElementType, EncodedDeviceOperation, InvocationWorkProjection,
    NodeWorkContract, OperationContract, OperationFailure, OperationInvocation, OperationProvider,
    OperationProviderDescriptor, OperationResourceEstimate, OperationResourceEstimateRequest,
    OperationResourceEstimator, ProviderExecutionSemantics, ProviderId, ResolvedValueBinding,
    ResolvedValueRole, ReusableExecutionTopology, ReusableExecutionTopologyRequest, SemanticValue,
    StandardOperationContract, TensorOperationInvocation, VNextError,
    GATED_RESIDUAL_BF16_CAPABILITY_ID, GATED_RESIDUAL_BF16_OPERATION_ID,
    GELU_TANH_BF16_CAPABILITY_ID, GELU_TANH_BF16_OPERATION_ID, MODULATION_SCALE_BF16_CAPABILITY_ID,
    MODULATION_SCALE_BF16_OPERATION_ID, PLAIN_RESIDUAL_ADD_BF16_CAPABILITY_ID,
    PLAIN_RESIDUAL_ADD_BF16_OPERATION_ID, SILU_BF16_CAPABILITY_ID, SILU_BF16_OPERATION_ID,
    SILU_MUL_BF16_CAPABILITY_ID, SILU_MUL_BF16_OPERATION_ID, TANH_BF16_CAPABILITY_ID,
    TANH_BF16_OPERATION_ID,
};

use super::super::vnext_runtime::{
    CudaBufferRegion, CudaDeviceBuffer, CudaDeviceCommand, CudaDeviceRuntime,
    CudaDeviceRuntimeError,
};
use super::{binding, contract_error, implementation_fingerprint, provider_failure};

mod attention;
mod batched_f32;
mod batched_suffix_append_f32;
mod block_linear;
mod channelwise_f32;
mod cnn_f32;
mod conv2d_f32;
mod conv_transpose2d_f32;
mod cudnn_composition;
pub use conv_transpose2d_f32::NUMERICAL_PROFILE_ID as CONV_TRANSPOSE2D_F32_NUMERICAL_PROFILE_ID;
pub(super) use cudnn_composition::providers as providers_with_cudnn_selection;
pub use cudnn_composition::{
    providers_with_conv_workspaces as cuda_vnext_providers_with_conv_workspaces,
    providers_with_policies as cuda_vnext_providers_with_policies,
    providers_with_spatial_alternatives as cuda_vnext_providers_with_spatial_alternatives,
    CudaCudnnOperation, CudaTensorProviderPolicies, CudaTensorProviders,
};
mod head_axis_pack;
mod head_fp8_roundtrip_bf16;
pub use head_axis_pack::{
    BITCOPY_NUMERICAL_PROFILE as HEAD_AXIS_PACK_BF16_PROFILE_ID,
    NUMERICAL_PROFILE as HEAD_AXIS_PACK_F32_TO_BF16_PROFILE_ID,
};
pub use head_fp8_roundtrip_bf16::NUMERICAL_PROFILE as HEAD_FP8_ROUNDTRIP_BF16_NUMERICAL_PROFILE_ID;
mod float_cast;
pub use batched_f32::NUMERICAL_PROFILE as BATCHED_F32_NUMERICAL_PROFILE_ID;
mod channel_bias_add_bf16;
pub use channel_bias_add_bf16::NUMERICAL_PROFILE as CHANNEL_BIAS_ADD_BF16_NUMERICAL_PROFILE_ID;
mod row_center_bf16;
pub use row_center_bf16::NUMERICAL_PROFILE as ROW_CENTER_BF16_NUMERICAL_PROFILE_ID;
mod masked_tile_mean;
pub use masked_tile_mean::NUMERICAL_PROFILE as MASKED_TILE_MEAN_NUMERICAL_PROFILE_ID;
mod signal_f32;
pub use signal_f32::NUMERICAL_PROFILE as SIGNAL_F32_NUMERICAL_PROFILE_ID;
mod head_rms_partial_rope_single_round_bf16;
mod layer_norm_f32;
#[cfg(feature = "cuda-layer-norm-f32-affine-bf16-io")]
mod layer_norm_f32_affine_bf16_io;
#[cfg(feature = "cuda-layer-norm-f32-affine-bf16-io")]
pub use layer_norm_f32_affine_bf16_io::cuda_vnext_layer_norm_f32_affine_bf16_io_provider;
mod packed_swiglu_bf16;
mod row_selected_rms_modulation_bf16;
pub use cnn_f32::numerical_profile as cnn_f32_numerical_profile;
pub fn cuda_vnext_cnn_f32_providers(
    runtime: &CudaDeviceRuntime,
    config: &crate::backend::cuda::vnext_runtime::CudaCudnnConfig,
    selected: &[CudaTensorOperation],
) -> Result<Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>, CudaDeviceRuntimeError> {
    conv2d_f32::providers(runtime, config, selected)
}

/// Explicitly add F32 transposed convolution to the ordinary CNN composition.
/// Both convolution directions and pointwise operations retain one cuDNN owner
/// and one tensor module; the original factory keeps its prior provider set.
pub fn cuda_vnext_cnn_f32_with_transpose_providers(
    runtime: &CudaDeviceRuntime,
    config: &crate::backend::cuda::vnext_runtime::CudaCudnnConfig,
    selected: &[CudaTensorOperation],
) -> Result<Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>, CudaDeviceRuntimeError> {
    conv2d_f32::providers_with_transpose(runtime, config, selected)
}
/// Explicit vendor segmented BF16 attention with the existing F32 convolution
/// bundle. Shares its cuDNN owner, one module permit and a finite plan cache.
/// Only selected SegmentedAttention is replaced; F32 convolution and F32 GQA
/// retain their original providers. No additional operation contracts are added.
pub fn cuda_vnext_cnn_f32_providers_with_segmented_sdpa(
    runtime: &CudaDeviceRuntime,
    config: &crate::backend::cuda::vnext_runtime::CudaCudnnConfig,
    policy: crate::backend::cuda::vnext_runtime::CudnnSdpaPlanPolicy,
    selected: &[CudaTensorOperation],
) -> Result<Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>, CudaDeviceRuntimeError> {
    conv2d_f32::providers_with_segmented_sdpa(runtime, config, policy, selected)
}
/// Explicit F32 fused attention, sharing the existing PTX and cuDNN bundle.
/// The independently charged native module must be selected by its own op.
pub fn cuda_vnext_cnn_f32_providers_with_fused_f32(
    runtime: &CudaDeviceRuntime,
    config: &crate::backend::cuda::vnext_runtime::CudaCudnnConfig,
    policy: Option<crate::backend::cuda::vnext_runtime::CudnnSdpaPlanPolicy>,
    fused: &CudaCutlassFusedF32Config,
    selected: &[CudaTensorOperation],
) -> Result<Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>, CudaDeviceRuntimeError> {
    conv2d_f32::providers_with_fused_f32(runtime, config, policy, fused, selected)
}
/// Compose native choices while retaining one shared PTX/cuDNN owner. Each
/// optional static native module has its own admitted opaque allowance.
pub fn cuda_vnext_cnn_f32_providers_with_native_options<'a>(
    runtime: &CudaDeviceRuntime,
    config: impl Into<crate::backend::cuda::vnext_runtime::CudnnLibrarySelection<'a>>,
    policy: Option<crate::backend::cuda::vnext_runtime::CudnnSdpaPlanPolicy>,
    fused: Option<&CudaCutlassFusedF32Config>,
    convrot: Option<&CudaConvRotFusedOutputConfig>,
    selected: &[CudaTensorOperation],
) -> Result<Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>, CudaDeviceRuntimeError> {
    conv2d_f32::providers_with_native_options(
        runtime,
        config.into(),
        policy,
        fused,
        convrot,
        selected,
    )
}
mod row_routing;
mod row_selected_bf16;
mod row_selected_modulation;
pub use batched_suffix_append_f32::NUMERICAL_PROFILE_ID as BATCHED_SUFFIX_APPEND_F32_PROFILE_ID;
pub use layer_norm_f32::NUMERICAL_PROFILE_ID as LAYER_NORM_F32_PROFILE_ID;
pub use row_selected_bf16::ADDCMUL_FMA_PROFILE as ROW_SELECTED_ADDCMUL_FMA_BF16_PROFILE_ID;
pub use row_selected_bf16::ADDCMUL_PROFILE as ROW_SELECTED_ADDCMUL_BF16_PROFILE_ID;
pub use row_selected_bf16::MODULATION_PROFILE as ROW_SELECTED_MODULATION_BF16_PROFILE_ID;
pub use row_selected_modulation::NUMERICAL_PROFILE as ROW_SELECTED_MODULATION_BF16_F32_PROFILE_ID;
mod byte_lookup_f32;
mod gelu_f32;
mod reshape_copy_f32;
pub use reshape_copy_f32::NUMERICAL_PROFILE as RESHAPE_COPY_F32_PROFILE_ID;
mod row_scatter_f32;
pub use row_scatter_f32::ADD_NUMERICAL_PROFILE as ROW_SCATTER_ADD_F32_PROFILE_ID;
pub use row_scatter_f32::REPLACE_NUMERICAL_PROFILE as ROW_SCATTER_REPLACE_F32_PROFILE_ID;
mod pointwise_f32;
pub use channelwise_f32::numerical_profile as channelwise_f32_numerical_profile;
pub use gelu_f32::ERF_NUMERICAL_PROFILE as GELU_ERF_F32_PROFILE_ID;
pub use gelu_f32::TANH_NUMERICAL_PROFILE as GELU_TANH_F32_PROFILE_ID;
pub use pointwise_f32::RESIDUAL_NUMERICAL_PROFILE as PLAIN_RESIDUAL_ADD_F32_PROFILE_ID;
pub use pointwise_f32::SILU_MUL_NUMERICAL_PROFILE as SILU_MUL_F32_PROFILE_ID;
pub use pointwise_f32::SILU_NUMERICAL_PROFILE as SILU_F32_PROFILE_ID;
mod comfy_convrot;
mod comfy_convrot_rows;
pub(super) use comfy_convrot::fused_output_source_fingerprint;
pub use comfy_convrot::CudaConvRotFusedOutputConfig;
mod comfy_embedding;
mod norm_rope_f32;
pub use comfy_convrot::F32_W4_NUMERICAL_PROFILE as COMFY_CONVROT_W4A8_F32_PROFILE_ID;
pub use comfy_convrot::F32_W8_NUMERICAL_PROFILE as COMFY_CONVROT_W8A8_F32_PROFILE_ID;
pub use comfy_convrot::INT8_NUMERICAL_PROFILE as COMFY_CONVROT_W8A8_PROFILE_ID;
pub use comfy_convrot::NUMERICAL_PROFILE as COMFY_CONVROT_W4A8_PROFILE_ID;
pub use comfy_convrot::SWIGLU_W4_NUMERICAL_PROFILE as COMFY_CONVROT_SWIGLU_F32_W4A8_PROFILE_ID;
pub use comfy_convrot::SWIGLU_W8_NUMERICAL_PROFILE as COMFY_CONVROT_SWIGLU_F32_W8A8_PROFILE_ID;
pub use comfy_embedding::NUMERICAL_PROFILE as COMFY_CONVROT_INT8_EMBEDDING_F32_NUMERICAL_PROFILE_ID;
pub use float_cast::{
    NUMERICAL_PROFILE as CAST_F32_TO_BF16_NUMERICAL_PROFILE_ID,
    WIDEN_NUMERICAL_PROFILE as CAST_BF16_TO_F32_NUMERICAL_PROFILE_ID,
};
pub use norm_rope_f32::HEAD_PROFILE as HEAD_RMS_NORM_F32_PROFILE_ID;
pub use norm_rope_f32::ROPE_PROFILE as HALF_SPLIT_ROPE_F32_PROFILE_ID;
pub use norm_rope_f32::UNIT_PARTIAL_PROFILE as UNIT_HEAD_RMS_PARTIAL_ROPE_F32_PROFILE_ID;
mod bundle;
mod row_bias_f32;
pub(super) use row_bias_f32::RetainedF32RowBias;
mod conv2d;
mod cudnn_attention;
mod cudnn_gqa;
pub use cudnn_gqa::{
    NUMERICAL_IDENTITY as CUDNN_GQA_NUMERICAL_IDENTITY,
    NUMERICAL_PROFILE_ID as CUDNN_GQA_NUMERICAL_PROFILE_ID,
};
mod cudnn_cross_attention;
mod cudnn_segmented;
mod cudnn_shared_prefix;
mod fused_head_rms_partial_rope;
mod row_rms_addcmul;
pub use row_rms_addcmul::{
    ADDCMUL_FMA_PROFILE_ID as ADDCMUL_FMA_NUMERICAL_PROFILE_ID,
    ADDCMUL_PROFILE_ID as ADDCMUL_NUMERICAL_PROFILE_ID,
    ROW_RMS_PROFILE_ID as ROW_RMS_SINGLE_ROUND_NUMERICAL_PROFILE_ID,
};
mod geometry;
mod gqa;
mod gqa_f32;
mod gqa_fused_f32;
mod sage_dense;
mod spatial_fmha;
pub use gqa_f32::{
    NUMERICAL_IDENTITY as GQA_F32_NUMERICAL_IDENTITY,
    NUMERICAL_PROFILE_ID as GQA_F32_NUMERICAL_PROFILE_ID,
};
pub(super) use gqa_fused_f32::source_fingerprint as fused_f32_source_fingerprint;
pub use gqa_fused_f32::CudaCutlassFusedF32Config;
pub use sage_dense::{
    cuda_vnext_sage_dense_provider, cuda_vnext_sage_dense_shared_prefix_provider,
    CudaSageDenseConfig,
};
pub use spatial_fmha::cuda_vnext_cutlass_spatial_bf16_provider;
mod half_split_rope;
pub use fused_head_rms_partial_rope::NUMERICAL_PROFILE_ID as FUSED_HEAD_RMS_PARTIAL_ROPE_NUMERICAL_PROFILE_ID;
mod norm;
mod philox;
mod philox_f32;
pub use philox_f32::{
    NUMERICAL_IDENTITY as PHILOX_NORMAL_F32_IDENTITY,
    NUMERICAL_PROFILE_ID as PHILOX_NORMAL_F32_PROFILE_ID,
};
mod primitives;
pub use philox::{
    CudaPhiloxDeviceGeometry, CudaPhiloxLaunchGeometry,
    BUILD_IDENTITY_SHA256 as PHILOX_BUILD_IDENTITY_SHA256,
    NUMERICAL_IDENTITY as PHILOX_NORMAL_IDENTITY, NUMERICAL_PROFILE_ID as PHILOX_NORMAL_PROFILE_ID,
};
pub use primitives::profile as tensor_primitive_profile;
mod rope;
mod selection;
mod spatial;
mod spatial_extended;
mod spatial_matmul;
mod text_projection;
mod transport;
pub use attention::{
    NUMERICAL_IDENTITY as ATTENTION_NUMERICAL_IDENTITY,
    NUMERICAL_PROFILE_ID as ATTENTION_NUMERICAL_PROFILE_ID,
};
use bundle::RetainedFunctions;
pub(super) use conv2d::providers as providers_with_cudnn;
pub(super) use conv2d::providers_with_causal_gqa as providers_with_cudnn_causal_gqa;
pub(super) use conv2d::providers_with_cross_attention as providers_with_cudnn_cross_attention;
pub(super) use conv2d::providers_with_sdpa as providers_with_cudnn_sdpa;
pub use conv2d::NUMERICAL_PROFILE_ID as CONV2D_PROFILE_ID;
pub use cudnn_attention::{
    NUMERICAL_IDENTITY as FUSED_ATTENTION_NUMERICAL_IDENTITY,
    NUMERICAL_PROFILE_ID as FUSED_ATTENTION_NUMERICAL_PROFILE_ID,
};
pub use cudnn_cross_attention::NUMERICAL_PROFILE_ID as CROSS_ATTENTION_FUSED_PROFILE_ID;
pub use cudnn_segmented::NUMERICAL_PROFILE_ID as CUDNN_SEGMENTED_ATTENTION_PROFILE_ID;
use geometry::{geometry, Shape};
pub use gqa::{
    NUMERICAL_IDENTITY as GQA_NUMERICAL_IDENTITY, NUMERICAL_PROFILE_ID as GQA_NUMERICAL_PROFILE_ID,
};
pub use half_split_rope::{
    NUMERICAL_IDENTITY as HALF_SPLIT_ROPE_NUMERICAL_IDENTITY,
    NUMERICAL_PROFILE_ID as HALF_SPLIT_ROPE_NUMERICAL_PROFILE_ID,
    PARTIAL_NUMERICAL_PROFILE_ID as PARTIAL_HALF_SPLIT_ROPE_NUMERICAL_PROFILE_ID,
};
pub use norm::{
    HEAD_RMS_NORM_PROFILE_ID, HEAD_RMS_NUMERICAL_IDENTITY, LAYER_NORM_PROFILE_ID,
    NUMERICAL_IDENTITY as NORM_NUMERICAL_IDENTITY,
};
pub use rope::{
    AXIAL_IDENTITY as AXIAL_ROPE_NUMERICAL_IDENTITY,
    AXIAL_PROFILE_ID as AXIAL_ROPE_NUMERICAL_PROFILE_ID,
    NUMERICAL_IDENTITY as ROPE_NUMERICAL_IDENTITY,
    NUMERICAL_PROFILE_ID as ROPE_NUMERICAL_PROFILE_ID,
};
pub use selection::CudaTensorOperation;
pub use spatial::{
    ADD_PROFILE_ID as RESIDUAL_ADD_NCHW_PROFILE_ID,
    L2_IMAGE_PROFILE_ID as CHANNEL_L2_IMAGE_PROFILE_ID, L2_PROFILE_ID as CHANNEL_L2_PROFILE_ID,
    SILU_PROFILE_ID as SILU_NCHW_PROFILE_ID,
};
pub use spatial_extended::{
    ATTENTION_PROFILE_ID as SPATIAL_ATTENTION_PROFILE_ID,
    GATHER_PROFILE_ID as SPATIAL_GATHER_PROFILE_ID,
    GROUP_MEAN_PROFILE_ID as SPATIAL_GROUP_MEAN_PROFILE_ID,
};
pub use spatial_matmul::NUMERICAL_PROFILE_ID as SPATIAL_MATMUL_PROFILE_ID;
pub use text_projection::{
    GELU_TANH_PROFILE_ID, NUMERICAL_IDENTITY as TEXT_PROJECTION_NUMERICAL_IDENTITY,
    ZERO_CENTERED_RMS_NORM_PROFILE_ID,
};
pub use transport::{
    BATCHED_ROW_CONCAT_PROFILE_ID, NUMERICAL_IDENTITY as TRANSPORT_NUMERICAL_IDENTITY,
    ROW_GATHER_PROFILE_ID,
};

pub const NUMERICAL_PROFILE_ID: &str = "cuda.libdevice.precise.silu.bf16.v1";
pub const SILU_MUL_NUMERICAL_PROFILE_ID: &str = "cuda.libdevice.precise.silu_mul.bf16.v1";
pub const TANH_NUMERICAL_PROFILE_ID: &str = "cuda.libdevice.precise.tanh.bf16.v1";
pub const MODULATION_NUMERICAL_PROFILE_ID: &str = "cuda.ieee.modulation_scale.bf16.v1";
pub const GATED_RESIDUAL_NUMERICAL_PROFILE_ID: &str = "cuda.ieee.gated_residual.bf16.v1";
pub const PLAIN_RESIDUAL_ADD_NUMERICAL_PROFILE_ID: &str = "cuda.ieee.plain_residual_add.bf16.v1";
pub const NUMERICAL_PROFILE_IDENTITY: &str =
    "libdevice-expf;fadd-rn;fdiv-rn;integer-bf16-rne;ftz=false;prec-div=true;prec-sqrt=true;fmad=false;no-fast-math;nan-class-only";
pub const BUNDLE_NUMERICAL_IDENTITY: &str = concat!(
    "fixed-bf16-pointwise-bundle-v1;gradual-underflow;no-fast-math;fmad=false;",
    "B=integer-bf16-rne;RN32-explicit-add-mul-div;NaN-class-only;",
    "silu=B(RN32(x/RN32(1+libdevice-expf(-x))));",
    "silu_mul=B(RN32(decode(silu(g))*u));tanh=B(libdevice-tanhf(x));",
    "modulation=B(RN32(x*decode(B(RN32(1+s)))));",
    "gated_residual=B(RN32(x+decode(B(RN32(g*u)))));",
    "plain_residual_add=B(RN32(x+u));logical-work=1-per-element;",
    "broadcast=explicit-elementwise-or-row;logical-work=4,5,1,2,2;",
    "qualification-requires-target-evidence;no-Reference-or-Torch-bitwise-claim"
);
const THREADS: u32 = 256;
const MAX_BLOCKS: u64 = 65_535;
const ALIGNMENT: u64 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Silu,
    SiluMul,
    Tanh,
    Modulation,
    GatedResidual,
    GeluTanh,
    PlainResidualAdd,
}

impl Kind {
    #[cfg(test)]
    pub(super) const ALL: [Self; 7] = [
        Self::Silu,
        Self::SiluMul,
        Self::Tanh,
        Self::Modulation,
        Self::GatedResidual,
        Self::GeluTanh,
        Self::PlainResidualAdd,
    ];

    fn index(self) -> usize {
        match self {
            Self::Silu => 0,
            Self::SiluMul => 1,
            Self::Tanh => 2,
            Self::Modulation => 3,
            Self::GatedResidual => 4,
            Self::GeluTanh => 5,
            Self::PlainResidualAdd => 6,
        }
    }
    fn function(self) -> &'static str {
        match self {
            Self::Silu => "ferrum_vnext_silu_bf16",
            Self::SiluMul => "ferrum_vnext_silu_mul_bf16",
            Self::Tanh => "ferrum_vnext_tanh_bf16",
            Self::Modulation => "ferrum_vnext_modulation_scale_bf16",
            Self::GatedResidual => "ferrum_vnext_gated_residual_bf16",
            Self::GeluTanh => "ferrum_vnext_gelu_tanh_bf16",
            Self::PlainResidualAdd => "ferrum_vnext_plain_residual_add_bf16",
        }
    }
    pub(super) fn capability(self) -> &'static str {
        match self {
            Self::Silu => SILU_BF16_CAPABILITY_ID,
            Self::SiluMul => SILU_MUL_BF16_CAPABILITY_ID,
            Self::Tanh => TANH_BF16_CAPABILITY_ID,
            Self::Modulation => MODULATION_SCALE_BF16_CAPABILITY_ID,
            Self::GatedResidual => GATED_RESIDUAL_BF16_CAPABILITY_ID,
            Self::GeluTanh => GELU_TANH_BF16_CAPABILITY_ID,
            Self::PlainResidualAdd => PLAIN_RESIDUAL_ADD_BF16_CAPABILITY_ID,
        }
    }
    fn operation(self) -> &'static str {
        match self {
            Self::Silu => SILU_BF16_OPERATION_ID,
            Self::SiluMul => SILU_MUL_BF16_OPERATION_ID,
            Self::Tanh => TANH_BF16_OPERATION_ID,
            Self::Modulation => MODULATION_SCALE_BF16_OPERATION_ID,
            Self::GatedResidual => GATED_RESIDUAL_BF16_OPERATION_ID,
            Self::GeluTanh => GELU_TANH_BF16_OPERATION_ID,
            Self::PlainResidualAdd => PLAIN_RESIDUAL_ADD_BF16_OPERATION_ID,
        }
    }
    fn contract(self) -> Result<StandardOperationContract, VNextError> {
        match self {
            Self::Silu => silu_bf16_contract(),
            Self::SiluMul => silu_mul_bf16_contract(),
            Self::Tanh => tanh_bf16_contract(),
            Self::Modulation => modulation_scale_bf16_contract(),
            Self::GatedResidual => gated_residual_bf16_contract(),
            Self::GeluTanh => gelu_tanh_bf16_contract(),
            Self::PlainResidualAdd => plain_residual_add_bf16_contract(),
        }
    }
    fn profile(self) -> &'static str {
        match self {
            Self::Silu => NUMERICAL_PROFILE_ID,
            Self::SiluMul => SILU_MUL_NUMERICAL_PROFILE_ID,
            Self::Tanh => TANH_NUMERICAL_PROFILE_ID,
            Self::Modulation => MODULATION_NUMERICAL_PROFILE_ID,
            Self::GatedResidual => GATED_RESIDUAL_NUMERICAL_PROFILE_ID,
            Self::GeluTanh => GELU_TANH_PROFILE_ID,
            Self::PlainResidualAdd => PLAIN_RESIDUAL_ADD_NUMERICAL_PROFILE_ID,
        }
    }
    fn provider(self) -> &'static str {
        match self {
            Self::Silu => "provider.cuda.silu.bf16.libdevice",
            Self::SiluMul => "provider.cuda.silu_mul.bf16.libdevice",
            Self::Tanh => "provider.cuda.tanh.bf16.libdevice",
            Self::Modulation => "provider.cuda.modulation_scale.bf16.ieee",
            Self::GatedResidual => "provider.cuda.gated_residual.bf16.ieee",
            Self::GeluTanh => "provider.cuda.gelu_tanh.bf16.libdevice",
            Self::PlainResidualAdd => "provider.cuda.plain_residual_add.bf16.ieee",
        }
    }
    fn estimator(self) -> &'static str {
        match self {
            Self::Silu => "resource-estimator.cuda.silu.bf16.libdevice",
            Self::SiluMul => "resource-estimator.cuda.silu_mul.bf16.libdevice",
            Self::Tanh => "resource-estimator.cuda.tanh.bf16.libdevice",
            Self::Modulation => "resource-estimator.cuda.modulation_scale.bf16.ieee",
            Self::GatedResidual => "resource-estimator.cuda.gated_residual.bf16.ieee",
            Self::GeluTanh => "resource-estimator.cuda.gelu_tanh.bf16.libdevice",
            Self::PlainResidualAdd => "resource-estimator.cuda.plain_residual_add.bf16.ieee",
        }
    }
    fn inputs(self) -> u32 {
        match self {
            Self::Silu | Self::Tanh | Self::GeluTanh => 1,
            Self::SiluMul | Self::Modulation | Self::PlainResidualAdd => 2,
            Self::GatedResidual => 3,
        }
    }
    fn operations_per_element(self) -> u64 {
        match self {
            Self::Silu => 4,
            Self::SiluMul => 5,
            Self::Tanh | Self::PlainResidualAdd => 1,
            Self::Modulation | Self::GatedResidual => 2,
            Self::GeluTanh => 9,
        }
    }
    fn broadcasts(self) -> bool {
        matches!(self, Self::Modulation | Self::GatedResidual)
    }
}

pub(super) fn numerical_fingerprint() -> String {
    implementation_fingerprint(&[
        NUMERICAL_PROFILE_IDENTITY.as_bytes(),
        BUNDLE_NUMERICAL_IDENTITY.as_bytes(),
        include_bytes!("tensor_silu.rs"),
        include_bytes!("tensor_silu/bundle.rs"),
        include_bytes!("tensor_silu/primitives.rs"),
        include_bytes!("tensor_silu/comfy_convrot.rs"),
        include_bytes!("tensor_silu/comfy_embedding.rs"),
        include_bytes!("tensor_silu/norm_rope_f32.rs"),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_f32_norm_rope.cuh"
        )),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_comfy_convrot_embedding.cuh"
        )),
        include_bytes!("tensor_silu/float_cast.rs"),
        include_bytes!("tensor_silu/batched_f32.rs"),
        include_bytes!("tensor_silu/batched_f32/launch.rs"),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_batched_f32.cuh"
        )),
        include_bytes!("tensor_silu/head_axis_pack.rs"),
        include_bytes!("tensor_silu/comfy_convrot_rows.rs"),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_comfy_convrot_rows.cuh"
        )),
        include_bytes!("tensor_silu/head_fp8_roundtrip_bf16.rs"),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_head_fp8_roundtrip_bf16.cuh"
        )),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_head_axis_pack.cuh"
        )),
        include_bytes!("tensor_silu/channel_bias_add_bf16.rs"),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_channel_bias_add_bf16.cuh"
        )),
        include_bytes!("tensor_silu/row_center_bf16.rs"),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_row_center_bf16.cuh"
        )),
        include_bytes!("tensor_silu/masked_tile_mean.rs"),
        include_bytes!("tensor_silu/signal_f32.rs"),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_signal_f32.cuh"
        )),
        include_bytes!("tensor_silu/pointwise_f32.rs"),
        include_bytes!("tensor_silu/gelu_f32.rs"),
        include_bytes!("tensor_silu/byte_lookup_f32.rs"),
        include_bytes!("tensor_silu/reshape_copy_f32.rs"),
        include_bytes!("tensor_silu/row_scatter_f32.rs"),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_row_scatter_f32.cuh"
        )),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_reshape_copy_f32.cuh"
        )),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_gelu_f32.cuh"
        )),
        include_bytes!("tensor_silu/channelwise_f32.rs"),
        include_bytes!("tensor_silu/row_selected_modulation.rs"),
        include_bytes!("tensor_silu/row_selected_bf16.rs"),
        include_bytes!("tensor_silu/row_routing.rs"),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_row_selected_bf16.cuh"
        )),
        include_bytes!("tensor_silu/batched_suffix_append_f32.rs"),
        include_bytes!("tensor_silu/layer_norm_f32.rs"),
        include_bytes!("tensor_silu/cnn_f32.rs"),
        include_bytes!("tensor_silu/conv2d_f32.rs"),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_cnn_f32.cuh"
        )),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_batched_suffix_append_f32.cuh"
        )),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_layer_norm_f32.cuh"
        )),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_row_selected_modulation.cuh"
        )),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_channelwise_f32.cuh"
        )),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_pointwise_f32.cuh"
        )),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_float_cast.cuh"
        )),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_masked_tile_mean_bf16_f32.cuh"
        )),
        include_bytes!("tensor_silu/packed_swiglu_bf16.rs"),
        include_bytes!("tensor_silu/head_rms_partial_rope_single_round_bf16.rs"),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_head_rms_partial_rope_single_round_bf16.cuh"
        )),
        include_bytes!("tensor_silu/row_selected_rms_modulation_bf16.rs"),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_row_selected_rms_modulation_bf16.cuh"
        )),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_packed_swiglu_bf16.cuh"
        )),
        include_bytes!("tensor_silu/comfy_convrot/launch.rs"),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_comfy_convrot.cuh"
        )),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_tensor_primitives.cuh"
        )),
        include_bytes!("tensor_silu/conv2d.rs"),
        include_bytes!("tensor_silu/cudnn_attention.rs"),
        include_bytes!("tensor_silu/cudnn_attention/layout.rs"),
        cudnn_attention::NUMERICAL_IDENTITY.as_bytes(),
        include_bytes!("tensor_silu/spatial.rs"),
        include_bytes!("tensor_silu/spatial_extended.rs"),
        include_bytes!("tensor_silu/spatial_extended/group_mean.rs"),
        spatial_extended::NUMERICAL_IDENTITY.as_bytes(),
        include_bytes!("tensor_silu/geometry.rs"),
        include_bytes!("tensor_silu/norm.rs"),
        include_bytes!("tensor_silu/philox.rs"),
        include_bytes!("tensor_silu/philox_f32.rs"),
        philox::BUILD_IDENTITY_SHA256.as_bytes(),
        include_bytes!("tensor_silu/rope.rs"),
        rope::AXIAL_IDENTITY.as_bytes(),
        include_bytes!("tensor_silu/attention.rs"),
        include_bytes!("tensor_silu/selection.rs"),
        include_bytes!("tensor_silu/text_projection.rs"),
        include_bytes!("tensor_silu/transport.rs"),
        include_bytes!("tensor_silu/gqa.rs"),
        include_bytes!("tensor_silu/half_split_rope.rs"),
        GQA_NUMERICAL_IDENTITY.as_bytes(),
        HALF_SPLIT_ROPE_NUMERICAL_IDENTITY.as_bytes(),
        TRANSPORT_NUMERICAL_IDENTITY.as_bytes(),
        TEXT_PROJECTION_NUMERICAL_IDENTITY.as_bytes(),
        norm::NUMERICAL_IDENTITY.as_bytes(),
        norm::HEAD_RMS_NUMERICAL_IDENTITY.as_bytes(),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/vnext_bf16_silu.cu"
        )),
        include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/build.rs")),
        crate::ptx::VNEXT_BF16_SILU.as_bytes(),
    ])
}

fn descriptor(
    device: &DeviceDescriptor,
    kind: Kind,
) -> Result<OperationProviderDescriptor, CudaDeviceRuntimeError> {
    let capability = CapabilityId::new(kind.capability()).map_err(contract_error)?;
    if !device.capabilities.contains(&capability) {
        return Err(CudaDeviceRuntimeError::contract(
            "CUDA runtime lacks the selected BF16 pointwise capability",
        ));
    }
    let contract = kind.contract().map_err(contract_error)?;
    let implementation = implementation_fingerprint(&[
        numerical_fingerprint().as_bytes(),
        kind.profile().as_bytes(),
        kind.provider().as_bytes(),
    ]);
    let estimator =
        implementation_fingerprint(&[kind.estimator().as_bytes(), implementation.as_bytes()]);
    OperationProviderDescriptor::new(
        ProviderId::new(kind.provider()).map_err(contract_error)?,
        contract.descriptor().id.clone(),
        contract
            .descriptor()
            .fingerprint()
            .map_err(contract_error)?,
        implementation,
        ProviderExecutionSemantics::bitwise_eager_only(),
        contract.descriptor().version,
        device.id.clone(),
        BTreeSet::from([capability]),
        BTreeSet::new(),
        BTreeSet::new(),
        super::transformer::contiguous_bindings(kind.inputs()),
        kind.estimator(),
        ContractVersion::new(1, 0),
        estimator,
    )
    .map_err(contract_error)
    .map(|descriptor| descriptor.with_fixed_tensor_work(true))
}

pub(super) struct CudaTensorPointwiseProvider {
    descriptor: OperationProviderDescriptor,
    kind: Kind,
    kernels: Arc<RetainedFunctions>,
}

/// Validate the requested subset before loading one shared native module.
pub(super) fn selected_providers(
    runtime: &CudaDeviceRuntime,
    selected: &[CudaTensorOperation],
) -> Result<Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>, CudaDeviceRuntimeError> {
    selection::providers(runtime, selected)
}

/// Compatibility factories keep their original ordered operation subsets.
pub(super) fn providers(
    runtime: &CudaDeviceRuntime,
) -> Result<Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>, CudaDeviceRuntimeError> {
    selected_providers(runtime, &CudaTensorOperation::ALL[..5])
}

pub(super) fn component_providers(
    runtime: &CudaDeviceRuntime,
) -> Result<Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>, CudaDeviceRuntimeError> {
    selected_providers(runtime, &CudaTensorOperation::ALL[..7])
}

pub(super) fn all_component_providers(
    runtime: &CudaDeviceRuntime,
) -> Result<Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>, CudaDeviceRuntimeError> {
    selected_providers(runtime, &CudaTensorOperation::ALL[..8])
}

pub(super) fn attention_providers(
    runtime: &CudaDeviceRuntime,
) -> Result<Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>, CudaDeviceRuntimeError> {
    selected_providers(runtime, &CudaTensorOperation::ALL[..9])
}

impl OperationResourceEstimator for CudaTensorPointwiseProvider {
    fn descriptor(&self) -> &OperationProviderDescriptor {
        &self.descriptor
    }
    fn estimate_resources(
        &self,
        request: OperationResourceEstimateRequest<'_>,
    ) -> Result<OperationResourceEstimate, VNextError> {
        if request.operation().id != *self.descriptor.operation_id()
            || request.operation().fingerprint()? != self.descriptor.operation_fingerprint()
        {
            return Err(invalid_plan(
                "CUDA pointwise estimator received another operation",
            ));
        }
        geometry(self.kind, request.values(), request.attributes()).map_err(invalid_plan)?;
        Ok(OperationResourceEstimate::new(
            self.descriptor.resource_estimator_id(),
            self.descriptor.resource_estimator_version(),
            self.descriptor
                .resource_estimator_implementation_fingerprint(),
            request.input_fingerprint(),
            ALIGNMENT,
            None,
            None,
        ))
    }
}

impl OperationProvider<CudaDeviceRuntime> for CudaTensorPointwiseProvider {
    fn reusable_execution_topology(
        &self,
        _: ReusableExecutionTopologyRequest<'_>,
    ) -> Result<ReusableExecutionTopology, VNextError> {
        Ok(ReusableExecutionTopology::EagerBoundary)
    }
    fn encode_selected(
        &self,
        invocation: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<EncodedDeviceOperation<CudaDeviceCommand>, OperationFailure> {
        Err(provider_failure(
            invocation.participants()[0].identity().clone(),
            "cuda.pointwise.bf16.encode",
            "CUDA BF16 pointwise supports fixed tensors only".into(),
        ))
    }
    fn encode_tensor_selected(
        &self,
        invocation: TensorOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<Option<EncodedDeviceOperation<CudaDeviceCommand>>, OperationFailure> {
        let identity = invocation.participants()[0].identity().clone();
        self.encode(invocation)
            .map(EncodedDeviceOperation::compute)
            .map(Some)
            .map_err(|message| provider_failure(identity, "cuda.pointwise.bf16.encode", message))
    }
}

impl CudaTensorPointwiseProvider {
    fn encode(
        &self,
        invocation: TensorOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<CudaDeviceCommand, String> {
        let [participant] = invocation.participants() else {
            return Err("CUDA BF16 pointwise requires one tensor participant".into());
        };
        if invocation.operation().id.as_str() != self.kind.operation()
            || !matches!(participant.work(), NodeWorkContract::Fixed)
            || !invocation.resource_work_shape().resource_work().is_tensor()
        {
            return Err("CUDA BF16 pointwise requires its fixed tensor contract".into());
        }
        let shape: Shape = geometry(self.kind, participant.bindings(), participant.attributes())?;
        let mut regions = Vec::with_capacity(self.kind.inputs() as usize + 1);
        for ordinal in 0..self.kind.inputs() {
            let bytes = if self.kind.broadcasts() && ordinal == 1 {
                shape.parameter_bytes
            } else {
                shape.bytes
            };
            regions.push(retained_region(
                participant,
                binding(participant.bindings(), ResolvedValueRole::Input, ordinal)?,
                bytes,
            )?);
        }
        let output = retained_region(
            participant,
            binding(participant.bindings(), ResolvedValueRole::Output, 0)?,
            shape.bytes,
        )?;
        for input in &regions {
            nonoverlapping_ranges(
                input.device_ptr(),
                input.length_bytes(),
                output.device_ptr(),
                output.length_bytes(),
            )?;
        }
        regions.push(output);
        let kernels = Arc::clone(&self.kernels);
        let kind = self.kind;
        CudaDeviceCommand::operation(kind.function(), regions, move |stream, regions| {
            // Each command retains the entire shared module and its permit.
            let mut builder = stream.launch_builder(kernels.function(kind));
            let input = regions[0].device_ptr();
            let parameter = regions.get(1).map_or(0, CudaBufferRegion::device_ptr);
            let update = regions.get(2).map_or(0, CudaBufferRegion::device_ptr);
            let output = regions[kind.inputs() as usize].device_ptr();
            let row_broadcast = u32::from(shape.row_broadcast);
            match kind {
                Kind::Silu | Kind::Tanh | Kind::GeluTanh => {
                    builder.arg(&input).arg(&output).arg(&shape.elements);
                }
                Kind::SiluMul | Kind::PlainResidualAdd => {
                    builder
                        .arg(&input)
                        .arg(&parameter)
                        .arg(&output)
                        .arg(&shape.elements);
                }
                Kind::Modulation => {
                    builder
                        .arg(&input)
                        .arg(&parameter)
                        .arg(&output)
                        .arg(&shape.elements)
                        .arg(&shape.width)
                        .arg(&row_broadcast);
                }
                Kind::GatedResidual => {
                    builder
                        .arg(&input)
                        .arg(&parameter)
                        .arg(&update)
                        .arg(&output)
                        .arg(&shape.elements)
                        .arg(&shape.width)
                        .arg(&row_broadcast);
                }
            }
            let blocks = shape.elements.div_ceil(u64::from(THREADS)).min(MAX_BLOCKS) as u32;
            unsafe {
                builder.launch(LaunchConfig {
                    grid_dim: (blocks, 1, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map(|_| ())
            .map_err(|error| CudaDeviceRuntimeError::driver("BF16 pointwise launch", error))
        })
        .and_then(|command| {
            command.with_tensor_work(shape.elements, shape.arithmetic_operations, 1, 0)
        })
        .map_err(|error| error.to_string())
    }
}

fn retained_region<'a, W: InvocationWorkProjection<'a>>(
    participant: &OperationInvocation<'a, CudaDeviceBuffer, W>,
    binding: &ResolvedValueBinding,
    bytes: u64,
) -> Result<CudaBufferRegion, String> {
    retained_typed_region(participant, binding, bytes, ElementType::Bf16)
}

fn retained_typed_region<'a, W: InvocationWorkProjection<'a>>(
    participant: &OperationInvocation<'a, CudaDeviceBuffer, W>,
    binding: &ResolvedValueBinding,
    bytes: u64,
    dtype: ElementType,
) -> Result<CudaBufferRegion, String> {
    let [component] = binding.storage().components() else {
        return Err("CUDA pointwise requires one physical storage component".into());
    };
    if component.element_type() != dtype || component.length_bytes() != bytes {
        return Err("CUDA component storage differs from its typed tensor".into());
    }
    let view = participant
        .views()
        .iter()
        .find(|view| view.resource_id() == component.resource_id())
        .ok_or("CUDA pointwise has no resource view")?;
    let translated = view
        .translate(component.offset_bytes(), bytes)
        .map_err(|error| error.to_string())?;
    let mut physical = translated.iter();
    let region = physical
        .next()
        .ok_or("CUDA pointwise translated to no physical region")?;
    if physical.next().is_some() {
        return Err("CUDA pointwise requires contiguous physical storage".into());
    }
    let (buffer, range, retention) = region.buffer_and_physical_range();
    let region = buffer
        .retained_region(range, retention)
        .map_err(|error| error.to_string())?;
    if region.element_type() != dtype
        || region.length_bytes() != bytes
        || region.device_ptr() % ALIGNMENT != 0
    {
        return Err("CUDA component physical region differs from its aligned typed tensor".into());
    }
    Ok(region)
}

fn nonoverlapping_ranges(
    input: u64,
    input_bytes: u64,
    output: u64,
    output_bytes: u64,
) -> Result<(), String> {
    let input_end = input
        .checked_add(input_bytes)
        .ok_or("CUDA pointwise input address overflows")?;
    let output_end = output
        .checked_add(output_bytes)
        .ok_or("CUDA pointwise output address overflows")?;
    if input < output_end && output < input_end {
        return Err("CUDA pointwise output overlaps a read-only input".into());
    }
    Ok(())
}

fn invalid_plan(reason: impl Into<String>) -> VNextError {
    VNextError::InvalidExecutionPlan {
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(in crate::backend::cuda) fn row_bias_retention_fixture(
    runtime: &CudaDeviceRuntime,
    regions: Vec<CudaBufferRegion>,
) -> Result<
    (
        Box<dyn OperationProvider<CudaDeviceRuntime>>,
        CudaDeviceCommand,
    ),
    String,
> {
    let kernels = RetainedFunctions::load(runtime).map_err(|e| e.to_string())?;
    super::tensor_dense_bf16::row_bias_retention_fixture(
        runtime,
        RetainedF32RowBias::new(&kernels),
        regions,
    )
}
