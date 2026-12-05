//! A reusable first-frame / four-pixel-frame clock with explicit BF16 history.
use super::{invalid, program, WanVaeConfig, WanVaeDirection, WanVaePhase};
use ferrum_execution::TensorExecutionOutput;
use ferrum_runtime::*;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WanVaeChunk {
    pub config: WanVaeConfig,
    /// Index in the uncompressed video.
    pub video_start: u64,
    /// Each chunk consumes or produces exactly one latent frame.
    pub latent_index: u64,
}
pub struct WanVaeStream {
    first: WanVaeConfig,
    tail: WanVaeConfig,
    total: u64,
    processed: u64,
    history: Vec<ManagedHostTensor>,
}
impl WanVaeStream {
    pub fn new(
        direction: WanVaeDirection,
        frames: u64,
        height: u64,
        width: u64,
    ) -> Result<Self, VNextError> {
        if frames == 0 || (frames - 1) % 4 != 0 {
            return Err(invalid("stream requires 4k+1 total pixel frames"));
        }
        Ok(Self {
            first: WanVaeConfig::stream_chunk(direction, WanVaePhase::First, height, width)?,
            tail: WanVaeConfig::stream_chunk(direction, WanVaePhase::Continue, height, width)?,
            total: frames,
            processed: 0,
            history: vec![],
        })
    }
    pub fn next_chunk(&self) -> Option<WanVaeChunk> {
        (self.processed < self.total).then(|| WanVaeChunk {
            config: if self.processed == 0 {
                self.first
            } else {
                self.tail
            },
            video_start: self.processed,
            latent_index: if self.processed == 0 {
                0
            } else {
                1 + (self.processed - 1) / 4
            },
        })
    }
    pub(super) fn continuation(&self) -> Option<WanVaeChunk> {
        (self.total > 1).then(|| WanVaeChunk {
            config: self.tail,
            video_start: 1,
            latent_index: 1,
        })
    }
    /// The device transfer is fenced and validated by Core. Verify the sole
    /// host-facing port before publishing the frame and advancing the clock.
    pub(super) fn advance_device(
        &mut self,
        chunk: WanVaeChunk,
        outputs: &[TensorExecutionOutput],
    ) -> Result<(), VNextError> {
        let [primary] = outputs else {
            return Err(invalid("device VAE stream requires one Host output"));
        };
        if self.next_chunk() != Some(chunk)
            || primary.value_id().as_str() != chunk.config.output_id()
            || primary.tensor()
                != &ResolvedTensorSpec::new(
                    chunk.config.output_dims().to_vec(),
                    ElementType::Bf16,
                    ResolvedTensorLayout::Contiguous,
                )?
        {
            return Err(invalid(
                "device VAE chunk does not match its expected output",
            ));
        }
        self.processed += chunk.config.frames;
        Ok(())
    }
    /// Clone references to the last completed chunk's immutable output
    /// storage. The upload for the upcoming forward is charged by Core.
    pub fn history_inputs(&self) -> &[ManagedHostTensor] {
        &self.history
    }
    /// Advance only after all expected outputs have matching IDs, shape and
    /// dtype. On an error the previous history and frame offset stay intact.
    pub fn advance(
        &mut self,
        chunk: WanVaeChunk,
        outputs: &[TensorExecutionOutput],
    ) -> Result<(), VNextError> {
        if self.next_chunk() != Some(chunk) {
            return Err(invalid("unexpected causal stream phase or offset"));
        }
        let built = program::build(&chunk.config)?;
        if outputs.len() != built.cache_outputs.len() + 1 {
            return Err(invalid("incomplete Wan VAE stream outputs"));
        }
        let by_id: BTreeMap<_, _> = outputs.iter().map(|o| (o.value_id().clone(), o)).collect();
        let primary = by_id
            .get(&ProgramValueId::new(chunk.config.output_id())?)
            .ok_or_else(|| invalid("missing Wan VAE primary output"))?;
        if primary.tensor()
            != &ResolvedTensorSpec::new(
                chunk.config.output_dims().to_vec(),
                ElementType::Bf16,
                ResolvedTensorLayout::Contiguous,
            )?
        {
            return Err(invalid("unexpected Wan VAE primary output shape"));
        }
        let next = self.processed + chunk.config.frames;
        let mut history = Vec::with_capacity(built.cache_outputs.len());
        for (id, spec) in built.cache_outputs {
            let got = by_id
                .get(&id)
                .ok_or_else(|| invalid(format!("missing Wan VAE history {id:?}")))?;
            let dims = ResolvedTensorSpec::new(
                spec.dimensions,
                ElementType::Bf16,
                ResolvedTensorLayout::Contiguous,
            )?;
            if got.tensor() != &dims {
                return Err(invalid("Wan VAE history shape or type differs"));
            }
            if next < self.total {
                let layer = id
                    .as_str()
                    .strip_prefix("value.wan.vae.cache.out.")
                    .ok_or_else(|| invalid("invalid history output identity"))?;
                let dst = ProgramValueId::new(format!("value.wan.vae.cache.in.{layer}"))?;
                history.push(ManagedHostTensor::from_retained_output(
                    dst,
                    dims,
                    got.bytes().clone(),
                )?);
            }
        }
        self.history = history;
        self.processed = next;
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_phases_carry_matching_rolling_history_from_every_causal_layer() {
        for dir in [WanVaeDirection::Encode, WanVaeDirection::Decode] {
            let stream = WanVaeStream::new(dir, 177, 832, 480).unwrap();
            let first = program::build(&stream.first).unwrap();
            let tail = program::build(&stream.tail).unwrap();
            let mut config = stream.tail;
            config.device_history = true;
            let resident = program::build(&config).unwrap();
            let mut head = stream.first;
            head.device_history = true;
            let head = program::build(&head).unwrap();
            assert_eq!(resident.cache_outputs, head.cache_outputs);
            assert_eq!(resident.program.states().len(), first.cache_outputs.len());
            assert_eq!(first.cache_outputs, tail.cache_outputs);
            for (id, spec) in &first.cache_outputs {
                let previous =
                    ProgramValueId::new(id.as_str().replace(".cache.out.", ".cache.in.")).unwrap();
                assert_eq!(tail.specs.get(&previous), Some(spec));
                let state = resident
                    .program
                    .states()
                    .iter()
                    .find(|s| s.value_id == previous)
                    .unwrap();
                let [t, c, h, w] = spec.dimensions.as_slice() else {
                    panic!("Host history must be TCHW")
                };
                assert_eq!(state.tensor.dimensions, [t * c, h * w]);
                assert_eq!(&state.tensor, &head.cache_outputs[id]);
                let readers: Vec<_> = resident
                    .program
                    .blocks()
                    .iter()
                    .flat_map(|b| &b.nodes)
                    .filter(|node| node.inputs.contains(&previous))
                    .collect();
                assert_eq!(readers.len(), 1);
                assert_eq!(
                    readers[0].operation_id.as_str(),
                    BATCHED_ROW_CONCAT_BF16_OPERATION_ID
                );
                assert_eq!(state.lifetime, StateLifetime::Request);
                assert!(!resident
                    .program
                    .input_tensor_specs()
                    .contains_key(&previous));
                assert!(!first.specs.contains_key(&previous));
            }
            let first_chunk = stream.next_chunk().unwrap();
            assert_eq!((first_chunk.video_start, first_chunk.latent_index), (0, 0));
            assert_eq!(stream.first.input_dims()[0], 1);
            assert_eq!(stream.first.output_dims()[0], 1);
            if dir == WanVaeDirection::Encode {
                assert_eq!(stream.tail.input_dims()[0], 4);
                assert_eq!(stream.tail.output_dims()[0], 1);
            } else {
                assert_eq!(stream.tail.input_dims()[0], 1);
                assert_eq!(stream.tail.output_dims()[0], 4);
            }
        }
    }
}
