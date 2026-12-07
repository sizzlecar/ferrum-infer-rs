//! The optional BF16 visual encoder uses the same checkpoint mapping as the decoder.
use super::super::ProductionModelSourceBundle;
use crate::{
    qwen3_vl_vision::{
        PreparedQwen3VLVisionCheckpoint, Qwen3VLVisionArchitecture, Qwen3VLVisionCheckpointLimits,
        Qwen3VLVisionConfig, Qwen3VLVisionFamily, Qwen3VLVisionImagePlan,
        Qwen3VLVisionImageProcessor, Qwen3VLVisionProcessorLimits, Qwen3VLVisionVideoPlan,
        Qwen3VLVisionVideoProcessor,
    },
    qwen_image21::image_input::ImageInputLimits,
};
use anyhow::{ensure, Context, Result};
use ferrum_execution::{
    causal_vision::VisionTokenIds, CausalInputSchema, CausalTokenInputSpec, CausalTokenInputStorage,
};
use ferrum_quantization::SafetensorsArchive;
use ferrum_runtime::NumericalProfileId;
use ferrum_runtime::{ElementType, ProgramValueId};
use serde_json::Value;
use std::{
    io::Read,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
};

pub const MROPE_OFFSETS_INPUT_ID: &str = "value.input.qwen4_mrope_offsets";
pub struct Qwen4VisionSource {
    token_ids: VisionTokenIds,
    schema: CausalInputSchema,
    archive: Arc<SafetensorsArchive>,
    architecture: Qwen3VLVisionArchitecture,
    processor_file: PathBuf,
    video_processor_file: Option<PathBuf>,
    processor: OnceLock<Qwen3VLVisionImageProcessor>,
    video_processor: OnceLock<Qwen3VLVisionVideoProcessor>,
    maximum_image_rows: u64,
}

impl Qwen4VisionSource {
    /// Bind visual metadata and the original BF16 tensor mapping. A snapshot
    /// with just a language decoder has no image source.
    pub fn from_sources(
        sources: &ProductionModelSourceBundle,
        archive: Arc<SafetensorsArchive>,
        maximum_context: u64,
    ) -> Result<Option<Self>> {
        let raw: Value = serde_json::from_slice(sources.config_json())?;
        if raw.get("vision_config").is_none_or(Value::is_null)
            || !archive.contains(Qwen3VLVisionFamily::POSITION_EXTERNAL_NAME)
        {
            return Ok(None);
        }
        let architecture = Qwen3VLVisionArchitecture::from_hf_encoder_value(&raw)?;
        let id = |field: &str| {
            raw.get(field)
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .with_context(|| format!("missing visual token ID {field}"))
        };
        let token_ids = VisionTokenIds {
            start: id("vision_start_token_id")?,
            end: id("vision_end_token_id")?,
            image: id("image_token_id")?,
            video: id("video_token_id")?,
        };
        let specs = [
            (
                super::super::qwen35::VISUAL_ROWS_INPUT_ID,
                ElementType::Bf16,
                vec![architecture.output_size()],
            ),
            (
                super::super::qwen35::VISUAL_REPLACE_MASK_INPUT_ID,
                ElementType::U8,
                vec![],
            ),
            (MROPE_OFFSETS_INPUT_ID, ElementType::I32, vec![3]),
        ]
        .into_iter()
        .map(|(name, element_type, row_dimensions)| {
            Ok(CausalTokenInputSpec {
                value_id: ProgramValueId::new(name)?,
                element_type,
                row_dimensions,
                storage: CausalTokenInputStorage::ZeroOutsideSegments,
            })
        })
        .collect::<Result<Vec<_>>>()?;
        let schema = CausalInputSchema::new(specs)?.with_zero_default()?;
        let video_processor_file = sources
            .semantic_root()
            .join("video_preprocessor_config.json");
        let video_processor_file = video_processor_file
            .is_file()
            .then_some(video_processor_file);
        Ok(Some(Self {
            token_ids,
            schema,
            architecture,
            archive,
            processor_file: sources.semantic_root().join("preprocessor_config.json"),
            processor: OnceLock::new(),
            video_processor_file,
            video_processor: OnceLock::new(),
            maximum_image_rows: maximum_context,
        }))
    }

    pub fn token_ids(&self) -> VisionTokenIds {
        self.token_ids
    }
    pub fn causal_input_schema(&self) -> &CausalInputSchema {
        &self.schema
    }

    pub fn supports_video(&self) -> bool {
        self.video_processor_file.is_some()
    }

    pub fn image_plan(&self, width: u32, height: u32) -> Result<Qwen3VLVisionImagePlan> {
        if self.processor.get().is_none() {
            let (raw, limits) = self.processor_inputs(&self.processor_file)?;
            let processor = Qwen3VLVisionImageProcessor::from_source_bytes(&raw, limits)?;
            let _ = self.processor.set(processor);
        }
        self.processor
            .get()
            .expect("initialized visual processor")
            .prepare_image(self.architecture.clone(), width, height)
    }

    fn processor_inputs(&self, path: &Path) -> Result<(Vec<u8>, Qwen3VLVisionProcessorLimits)> {
        const MAXIMUM_METADATA_BYTES: usize = 1 << 20;
        let merge = self.architecture.merge_size();
        let maximum_patch_rows = self
            .maximum_image_rows
            .checked_mul(merge)
            .and_then(|n| n.checked_mul(merge))
            .context("visual patch row capacity overflow")?;
        let maximum_patch_bytes = maximum_patch_rows
            .checked_mul(self.architecture.patch_columns()?)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| usize::try_from(n).ok())
            .context("visual patch buffer capacity overflow")?;
        let mut raw = Vec::new();
        std::fs::File::open(path)
            .with_context(|| format!("open visual processor {}", path.display()))?
            .take(MAXIMUM_METADATA_BYTES as u64 + 1)
            .read_to_end(&mut raw)?;
        ensure!(
            raw.len() <= MAXIMUM_METADATA_BYTES,
            "visual processor metadata exceeds capacity"
        );
        Ok((
            raw,
            Qwen3VLVisionProcessorLimits {
                maximum_metadata_bytes: MAXIMUM_METADATA_BYTES,
                image: ImageInputLimits::default(),
                maximum_patch_rows,
                maximum_patch_bytes,
            },
        ))
    }

    /// Read only the sampled frames into the planar processor input. Preserve their
    /// original indices for the checkpoint's per-temporal-patch timestamp markers.
    pub fn video_plan(
        &self,
        width: u32,
        height: u32,
        frames: usize,
        fps: f64,
    ) -> Result<(Qwen3VLVisionVideoPlan, Vec<usize>, Vec<f64>)> {
        if self.video_processor.get().is_none() {
            let path = self
                .video_processor_file
                .as_deref()
                .context("missing video processor")?;
            let (raw, limits) = self.processor_inputs(path)?;
            let processor = Qwen3VLVisionVideoProcessor::from_source_bytes(&raw, limits)?;
            let _ = self.video_processor.set(processor);
        }
        let processor = self
            .video_processor
            .get()
            .expect("initialized video processor");
        let (indices, timestamps) = processor.sample_source_frames(frames, fps)?;
        let dense: Vec<_> = (0..indices.len()).collect();
        let plan = processor.prepare_video(
            self.architecture.clone(),
            width,
            height,
            dense.len(),
            &dense,
        )?;
        Ok((plan, indices, timestamps))
    }

    pub fn prepare_encoder(
        &self,
        config: &Qwen3VLVisionConfig,
        profile: &NumericalProfileId,
        device_bytes: u64,
    ) -> Result<PreparedQwen3VLVisionCheckpoint> {
        PreparedQwen3VLVisionCheckpoint::prepare(
            config.clone(),
            Arc::clone(&self.archive),
            profile,
            Qwen3VLVisionCheckpointLimits {
                maximum_metadata_bytes: 32 << 20,
                maximum_plan_nodes: 4096,
                maximum_source_bytes: device_bytes
                    .checked_add(
                        self.architecture
                            .position_embeddings()
                            .checked_mul(self.architecture.hidden_size())
                            .and_then(|n| n.checked_mul(2))
                            .context("visual position table length overflow")?,
                    )
                    .context("visual source capacity overflow")?,
            },
        )
    }
}
