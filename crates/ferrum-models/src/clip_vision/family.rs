use super::{invalid, program, weights, Architecture, ClipVisionPatchPrecision, H14};
use ferrum_execution::TensorExecutionOutput;
use ferrum_runtime::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "architecture", rename_all = "snake_case", deny_unknown_fields)]
pub enum ClipVisionConfig {
    VitH14,
    #[cfg(test)]
    TinyFixture,
}
impl ClipVisionConfig {
    fn architecture(self) -> Architecture {
        match self {
            Self::VitH14 => H14,
            #[cfg(test)]
            Self::TinyFixture => super::TEST_ARCH,
        }
    }
    pub fn compile_options(self) -> Result<ProgramPlanCompileOptions, VNextError> {
        self.compile_options_for(ClipVisionPatchPrecision::default())
    }
    pub fn compile_options_for(
        self,
        precision: ClipVisionPatchPrecision,
    ) -> Result<ProgramPlanCompileOptions, VNextError> {
        ProgramPlanCompileOptions::new(program::build(self.architecture(), precision)?.1)
    }
}

pub struct ClipVisionFamily {
    id: ModelFamilyId,
}
impl ClipVisionFamily {
    pub const FAMILY_ID: &'static str = "family.clip_vision.h14";
    pub const PROFILE_ID: &'static str = ClipVisionPatchPrecision::Tf32Rne.profile_id();
    pub const PATCHES_ID: &'static str = ClipVisionPatchPrecision::Tf32Rne.patches_id();
    pub const OUTPUT_ID: &'static str = "value.clip_vision.penultimate";
    const METADATA_ID: &'static str = "metadata.clip_vision.h14";
    pub fn new() -> Result<Self, VNextError> {
        Ok(Self {
            id: ModelFamilyId::new(Self::FAMILY_ID)?,
        })
    }
    /// Present one contiguous normalized RGB NCHW image to the Core graph.
    /// Each row is one spatial patch, flattened in original kernel C,Y,X order
    /// with the default TF32 round-to-nearest-even input precision.
    pub fn patch_input(
        host: &HostMemoryAccount,
        nchw: &[f32],
    ) -> anyhow::Result<ManagedHostTensor> {
        ClipVisionPatchPrecision::default().patch_input(host, nchw)
    }
    /// Preprocess an admitted reference image with the frozen no-crop policy.
    pub fn image_input(
        host: &HostMemoryAccount,
        image: &crate::image_input::ManagedRgba8Image,
    ) -> anyhow::Result<ManagedHostTensor> {
        Self::preprocessed_input(host, super::preprocess::preprocess_no_crop(host, image)?)
    }

    pub fn video_frame_input(
        host: &HostMemoryAccount,
        frame: &crate::video_input::VideoColorFrame,
    ) -> anyhow::Result<ManagedHostTensor> {
        use crate::video_input::VideoColorFrame;
        match frame {
            VideoColorFrame::Rgba8(image) => Self::image_input(host, image),
            VideoColorFrame::GbrPlanarF32(image) => {
                Self::preprocessed_input(host, super::preprocess::preprocess_float(host, image)?)
            }
        }
    }

    fn preprocessed_input(
        host: &HostMemoryAccount,
        pixels: ManagedHostBytes,
    ) -> anyhow::Result<ManagedHostTensor> {
        let nchw = bytemuck::try_cast_slice(pixels.bytes())
            .map_err(|_| anyhow::anyhow!("unaligned CLIP preprocessing buffer"))?;
        Self::patch_input(host, nchw)
    }

    /// Retain the Core readback as a single-image [1,257,1280] hidden state.
    pub fn batched_output(output: &TensorExecutionOutput) -> Result<ManagedHostTensor, VNextError> {
        batched_output(H14, output)
    }
}
pub(super) fn patch_input(
    a: Architecture,
    precision: ClipVisionPatchPrecision,
    host: &HostMemoryAccount,
    nchw: &[f32],
) -> anyhow::Result<ManagedHostTensor> {
    anyhow::ensure!(
        nchw.len() == 3 * a.image * a.image,
        "CLIP vision expects normalized RGB [1,3,{0},{0}]",
        a.image
    );
    let mut bytes = host.allocate_zeroed(HostMemoryClass::InputPreprocess, nchw.len() * 4)?;
    let grid = a.image / a.patch;
    let mut target = bytes.as_mut().chunks_exact_mut(4);
    for py in 0..grid {
        for px in 0..grid {
            for c in 0..3 {
                for dy in 0..a.patch {
                    let base = (c * a.image + py * a.patch + dy) * a.image + px * a.patch;
                    for pixel in &nchw[base..base + a.patch] {
                        target
                            .next()
                            .expect("one slot per pixel")
                            .copy_from_slice(&precision.operand(*pixel).to_le_bytes());
                    }
                }
            }
        }
    }
    Ok(ManagedHostTensor::new(
        ProgramValueId::new(precision.patches_id())?,
        ResolvedTensorSpec::new(
            vec![(grid * grid) as u64, (3 * a.patch * a.patch) as u64],
            ElementType::F32,
            ResolvedTensorLayout::Contiguous,
        )?,
        bytes.freeze(),
    )?)
}
pub(super) fn batched_output(
    a: Architecture,
    output: &TensorExecutionOutput,
) -> Result<ManagedHostTensor, VNextError> {
    let (t, h) = (a.tokens() as u64, a.hidden as u64);
    if output.value_id().as_str() != ClipVisionFamily::OUTPUT_ID
        || output.tensor().dimensions() != [t, h]
        || output.tensor().element_type() != ElementType::F32
        || output.tensor().layout() != &ResolvedTensorLayout::Contiguous
    {
        return Err(invalid(
            "expected the Core penultimate hidden-state readback",
        ));
    }
    ManagedHostTensor::from_retained_output(
        output.value_id().clone(),
        ResolvedTensorSpec::new(
            vec![1, t, h],
            ElementType::F32,
            ResolvedTensorLayout::Contiguous,
        )?,
        output.bytes().clone(),
    )
}
impl ModelFamilyProvider for ClipVisionFamily {
    type Config = ClipVisionConfig;
    fn family_id(&self) -> &ModelFamilyId {
        &self.id
    }
    fn external_metadata_ids(&self) -> BTreeSet<ExternalModelMetadataId> {
        BTreeSet::from([
            ExternalModelMetadataId::new(Self::METADATA_ID).expect("constant CLIP metadata ID")
        ])
    }
    fn parse_config(&self, raw: &serde_json::Value) -> Result<Self::Config, VNextError> {
        serde_json::from_value(raw.clone()).map_err(invalid)
    }
    fn validate_config_identity(
        &self,
        raw: &serde_json::Value,
        c: &Self::Config,
    ) -> Result<(), VNextError> {
        if self.parse_config(raw)? != *c {
            return Err(invalid("CLIP configuration differs"));
        }
        Ok(())
    }
    fn validated_external_metadata_id(
        &self,
        raw: &serde_json::Value,
        c: &Self::Config,
    ) -> Result<ExternalModelMetadataId, VNextError> {
        self.validate_config_identity(raw, c)?;
        ExternalModelMetadataId::new(Self::METADATA_ID)
    }
    fn weights(&self, c: &Self::Config) -> Result<ModelWeights, VNextError> {
        Ok(ModelWeights::Stored(weights::schema(c.architecture())?))
    }
    fn numerical_profiles(&self, c: &Self::Config) -> Result<FamilyNumericalProfiles, VNextError> {
        let (g, _) = program::build(c.architecture(), ClipVisionPatchPrecision::default())?;
        let nodes = || g.blocks().iter().flat_map(|b| &b.nodes);
        let operations = nodes()
            .map(|n| n.operation_id.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|id| {
                let copy = id.as_str() == BATCHED_SUFFIX_APPEND_F32_OPERATION_ID;
                let add = id.as_str() == PLAIN_RESIDUAL_ADD_F32_OPERATION_ID;
                NumericalOperationContract {
                    operation_id: id,
                    version: ContractVersion::new(1, 0),
                    multiplication_type: (!copy && !add).then_some(ElementType::F32),
                    accumulation_type: (!copy).then_some(ElementType::F32),
                    staged_arithmetic: None,
                    composite_arithmetic: None,
                }
            })
            .collect();
        let profile = NumericalExecutionProfile {
            id: NumericalProfileId::new(Self::PROFILE_ID).map_err(invalid)?,
            family_id: self.id.clone(),
            version: ContractVersion::new(1, 0),
            primary_activation: ProgramValueId::new(Self::OUTPUT_ID)?,
            boundaries: nodes()
                .flat_map(|n| &n.outputs)
                .map(|v| (v.clone(), ElementType::F32))
                .collect(),
            states: vec![],
            kv_storage: vec![],
            operations,
        };
        let default = profile.id.clone();
        let mut ieee = profile.clone();
        ieee.id = NumericalProfileId::new(ClipVisionPatchPrecision::IeeeF32.profile_id())
            .map_err(invalid)?;
        FamilyNumericalProfiles::new(
            &self.id,
            ContractVersion::new(1, 0),
            vec![profile, ieee],
            vec![default],
        )
    }
    fn semantic_program(
        &self,
        c: &Self::Config,
        p: &NumericalExecutionProfile,
    ) -> Result<ModelProgram, VNextError> {
        if self.numerical_profiles(c)?.resolve(&p.id)? != p {
            return Err(invalid("CLIP numerical profile differs"));
        }
        let precision = if p.id.as_str() == ClipVisionPatchPrecision::IeeeF32.profile_id() {
            ClipVisionPatchPrecision::IeeeF32
        } else {
            ClipVisionPatchPrecision::Tf32Rne
        };
        Ok(program::build(c.architecture(), precision)?.0)
    }
    fn semantic_metadata(&self, _: &Self::Config) -> Result<ModelSemanticMetadata, VNextError> {
        Ok(ModelSemanticMetadata::TensorComponent)
    }
}
