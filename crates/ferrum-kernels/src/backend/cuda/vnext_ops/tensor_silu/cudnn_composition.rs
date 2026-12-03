//! Explicit provider composition over one tensor module, cuDNN owner and
//! optional bounded SDPA cache. This creates no second execution context.
use super::*;
use crate::backend::cuda::vnext_runtime::{
    CudaCudnnOwner, CudaCudnnSdpaCache, CudnnLibrarySelection, CudnnSdpaPlanPolicy,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CudaCudnnOperation {
    Conv2dBf16,
    Conv2dF32,
    Conv3dF32,
    ConvTranspose2dF32,
    StructuredAttentionBf16,
    SegmentedAttentionBf16,
    CrossAttentionBf16,
    SharedPrefixAttentionBf16,
    CausalGqaBf16,
}
impl CudaCudnnOperation {
    fn needs_sdpa(self) -> bool {
        matches!(
            self,
            Self::StructuredAttentionBf16
                | Self::SegmentedAttentionBf16
                | Self::SharedPrefixAttentionBf16
                | Self::CrossAttentionBf16
                | Self::CausalGqaBf16
        )
    }
    fn capability(self) -> &'static str {
        use ferrum_runtime::*;
        match self {
            Self::Conv2dBf16 => CONV2D_BF16_CAPABILITY_ID,
            Self::Conv2dF32 => CONV2D_F32_CAPABILITY_ID,
            Self::Conv3dF32 => CONV3D_F32_CAPABILITY_ID,
            Self::ConvTranspose2dF32 => CONV_TRANSPOSE2D_F32_CAPABILITY_ID,
            Self::StructuredAttentionBf16 => STRUCTURED_ATTENTION_FUSED_BF16_CAPABILITY_ID,
            Self::SegmentedAttentionBf16 => SEGMENTED_ATTENTION_BF16_CAPABILITY_ID,
            Self::SharedPrefixAttentionBf16 => SHARED_PREFIX_ATTENTION_BF16_CAPABILITY_ID,
            Self::CrossAttentionBf16 => CROSS_ATTENTION_FUSED_BF16_CAPABILITY_ID,
            Self::CausalGqaBf16 => STRUCTURED_GQA_ATTENTION_FUSED_BF16_CAPABILITY_ID,
        }
    }
}

/// Metadata checks precede every module, library or cache acquisition.
fn validate(
    device: &DeviceDescriptor,
    policy: Option<CudnnSdpaPlanPolicy>,
    vendor: &[CudaCudnnOperation],
    selected: &[CudaTensorOperation],
) -> Result<(), CudaDeviceRuntimeError> {
    if vendor.is_empty() {
        return Err(CudaDeviceRuntimeError::contract(
            "explicit cuDNN composition requires a selected vendor operation",
        ));
    }
    if !selected.is_empty() {
        selection::validate_selection(selected)?;
    }
    if selected.contains(&CudaTensorOperation::StructuredGqaAttentionFusedF32) {
        return Err(CudaDeviceRuntimeError::contract(
            "external fused F32 attention requires its independently admitted factory",
        ));
    }
    for (index, op) in vendor.iter().enumerate() {
        if vendor[..index].contains(op) {
            return Err(CudaDeviceRuntimeError::contract(
                "duplicate cuDNN operation selection",
            ));
        }
        let capability = CapabilityId::new(op.capability()).map_err(contract_error)?;
        if !device.capabilities.contains(&capability) {
            return Err(CudaDeviceRuntimeError::contract(format!(
                "CUDA runtime lacks selected cuDNN capability {}",
                op.capability()
            )));
        }
    }
    if vendor.contains(&CudaCudnnOperation::SegmentedAttentionBf16)
        && selected.contains(&CudaTensorOperation::SegmentedAttention)
    {
        return Err(CudaDeviceRuntimeError::contract(
            "segmented attention must select exactly one native or cuDNN implementation",
        ));
    }
    if vendor.iter().any(|op| op.needs_sdpa()) != policy.is_some() {
        return Err(CudaDeviceRuntimeError::contract("selected cuDNN attention and an explicit bounded SDPA cache policy are required together"));
    }
    if let Some(policy) = policy {
        policy
            .validate()
            .map_err(CudaDeviceRuntimeError::contract)?;
    }
    Ok(())
}

pub(crate) fn providers(
    runtime: &CudaDeviceRuntime,
    config: CudnnLibrarySelection<'_>,
    policy: Option<CudnnSdpaPlanPolicy>,
    vendor: &[CudaCudnnOperation],
    selected: &[CudaTensorOperation],
    convrot: Option<&CudaConvRotFusedOutputConfig>,
) -> Result<Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>, CudaDeviceRuntimeError> {
    providers_with_conv_workspaces(runtime, config, policy, vendor, selected, convrot, &[])
        .map(|(providers, _)| providers)
}

pub type CudaTensorProviders = Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>;

/// Alternative convolution providers borrow the same cuDNN owner and PTX module.
/// Each is intended to replace the default convolution in a separate graph registry.
pub fn providers_with_conv_workspaces(
    runtime: &CudaDeviceRuntime,
    config: CudnnLibrarySelection<'_>,
    policy: Option<CudnnSdpaPlanPolicy>,
    vendor: &[CudaCudnnOperation],
    selected: &[CudaTensorOperation],
    convrot: Option<&CudaConvRotFusedOutputConfig>,
    convolution_workspace_limits: &[u64],
) -> Result<(CudaTensorProviders, CudaTensorProviders), CudaDeviceRuntimeError> {
    providers_with_policies(
        runtime,
        config,
        policy,
        vendor,
        selected,
        CudaTensorProviderPolicies {
            convrot,
            convolution_workspace_limits,
            spatial_attention: Default::default(),
        },
    )
}

/// Native and ordinary providers share a single admitted CUDA runtime and module.
#[derive(Default)]
pub struct CudaTensorProviderPolicies<'a> {
    pub convrot: Option<&'a CudaConvRotFusedOutputConfig>,
    pub convolution_workspace_limits: &'a [u64],
    pub spatial_attention: ferrum_types::SpatialAttentionProfile,
}

pub fn providers_with_policies(
    runtime: &CudaDeviceRuntime,
    config: CudnnLibrarySelection<'_>,
    policy: Option<CudnnSdpaPlanPolicy>,
    vendor: &[CudaCudnnOperation],
    selected: &[CudaTensorOperation],
    choices: CudaTensorProviderPolicies<'_>,
) -> Result<(CudaTensorProviders, CudaTensorProviders), CudaDeviceRuntimeError> {
    let (providers, conv, _) = providers_with_spatial_alternatives(
        runtime,
        config,
        policy,
        vendor,
        selected,
        choices,
        &[],
    )?;
    Ok((providers, conv))
}

/// Prepare the requested spatial variants using the same retained tensor module as the base providers.
pub fn providers_with_spatial_alternatives(
    runtime: &CudaDeviceRuntime,
    config: CudnnLibrarySelection<'_>,
    policy: Option<CudnnSdpaPlanPolicy>,
    vendor: &[CudaCudnnOperation],
    selected: &[CudaTensorOperation],
    choices: CudaTensorProviderPolicies<'_>,
    alternate_spatial: &[ferrum_types::SpatialAttentionProfile],
) -> Result<
    (
        CudaTensorProviders,
        CudaTensorProviders,
        CudaTensorProviders,
    ),
    CudaDeviceRuntimeError,
> {
    let CudaTensorProviderPolicies {
        convrot,
        convolution_workspace_limits,
        spatial_attention,
    } = choices;
    if spatial_attention.strict_profile().is_none() {
        return Err(CudaDeviceRuntimeError::contract(
            "fused spatial attention requires its independent operation and native provider",
        ));
    }
    let spatial_blas = spatial_attention == ferrum_types::SpatialAttentionProfile::CublasF32;
    if (spatial_blas || !alternate_spatial.is_empty())
        && !selected.contains(&CudaTensorOperation::SpatialAttention)
    {
        return Err(CudaDeviceRuntimeError::contract(
            "a spatial profile requires selection of the spatial BF16 operation",
        ));
    }
    if !convolution_workspace_limits.is_empty() && !vendor.contains(&CudaCudnnOperation::Conv2dBf16)
    {
        return Err(CudaDeviceRuntimeError::contract(
            "alternative convolution limits require BF16 Conv2d",
        ));
    }
    validate(runtime.descriptor(), policy, vendor, selected)?;
    if let Some(config) = convrot {
        config.validate()?;
    }
    let ordinary = selected
        .iter()
        .copied()
        .filter(|op| !spatial_blas || *op != CudaTensorOperation::SpatialAttention)
        .filter(|op| convrot.is_none() || !comfy_convrot::supports_fused_operation(*op))
        .collect::<Vec<_>>();
    let descriptors = if ordinary.is_empty() {
        Vec::new()
    } else {
        selection::runtime_descriptors(runtime, &ordinary)?
    };
    let owner = CudaCudnnOwner::new(runtime, config)?;
    let cache = policy
        .map(|policy| CudaCudnnSdpaCache::new(runtime, owner.clone(), policy).map(Arc::new))
        .transpose()?;
    let kernels = RetainedFunctions::load(runtime)?;
    let mut providers = selection::providers_from_descriptors(descriptors, &kernels);
    if spatial_blas {
        providers.push(spatial_matmul::provider(runtime, &kernels)?);
    }
    if let Some(config) = convrot {
        providers.extend(comfy_convrot::fused_providers(
            runtime, &kernels, config, selected,
        )?);
    }
    for op in vendor {
        let cache = || {
            cache
                .as_ref()
                .expect("validated SDPA selection has one cache")
                .clone()
        };
        providers.push(match op {
            CudaCudnnOperation::Conv2dBf16 => {
                conv2d::provider(runtime, kernels.clone(), owner.clone())?
            }
            CudaCudnnOperation::Conv2dF32 => {
                conv2d_f32::provider(runtime, kernels.clone(), owner.clone())?
            }
            CudaCudnnOperation::Conv3dF32 => conv2d_f32::provider_for(
                runtime,
                kernels.clone(),
                owner.clone(),
                ferrum_runtime::F32CnnOp::Conv3d,
            )?,
            CudaCudnnOperation::ConvTranspose2dF32 => {
                conv_transpose2d_f32::provider(runtime, kernels.clone(), owner.clone())?
            }
            CudaCudnnOperation::StructuredAttentionBf16 => {
                cudnn_attention::provider(runtime.descriptor(), &kernels, cache())?
            }
            CudaCudnnOperation::SegmentedAttentionBf16 => {
                cudnn_segmented::provider(runtime.descriptor(), &kernels, cache())?
            }
            CudaCudnnOperation::SharedPrefixAttentionBf16 => {
                cudnn_shared_prefix::provider(runtime.descriptor(), &kernels, cache())?
            }
            CudaCudnnOperation::CrossAttentionBf16 => {
                cudnn_cross_attention::provider(runtime.descriptor(), &kernels, cache())?
            }
            CudaCudnnOperation::CausalGqaBf16 => {
                cudnn_gqa::provider(runtime.descriptor(), cache())?
            }
        });
    }
    let alternatives = convolution_workspace_limits
        .iter()
        .map(|&limit| conv2d::provider_with_limit(runtime, kernels.clone(), owner.clone(), limit))
        .collect::<Result<_, _>>()?;
    let spatial = alternate_spatial
        .iter()
        .map(|profile| match profile {
            ferrum_types::SpatialAttentionProfile::CutlassBf16 => Err(CudaDeviceRuntimeError::contract(
                "fused spatial attention requires its independent operation and native provider",
            )),
            ferrum_types::SpatialAttentionProfile::CublasF32 => {
                spatial_matmul::provider(runtime, &kernels)
            }
            ferrum_types::SpatialAttentionProfile::OnlineF32 => {
                let kind = spatial_extended::Kind::Attention;
                Ok(spatial_extended::provider(
                    kind,
                    spatial_extended::descriptor(runtime.descriptor(), kind)?,
                    &kernels,
                ))
            }
        })
        .collect::<Result<_, _>>()?;
    Ok((providers, alternatives, spatial))
}

#[cfg(test)]
mod tests;
