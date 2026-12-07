use super::*;
use ferrum_execution::causal_vision::VisionTokenIds;
use ferrum_execution::{CausalTokenInputSpec, CausalTokenInputStorage};
use ferrum_runtime::{
    ElementType, HostMemoryClassLimits, HostMemoryLimits, ManagedHostTensor, ResolvedTensorLayout,
    ResolvedTensorSpec,
};
use ferrum_types::{PromptMedia, PromptMediaKind};

// Model-independent deterministic merger rows exercise the same request
// expansion used after a real encoder releases its native output.
struct ImageRows {
    host: HostMemoryAccount,
    schema: CausalInputSchema,
}
impl ImageRows {
    fn new() -> Self {
        let host = HostMemoryAccount::new(
            HostMemoryLimits::new(
                8192,
                HostMemoryClassLimits {
                    input_preprocess_bytes: 8192,
                    output_bytes: 8192,
                    transfer_staging_bytes: 0,
                    weight_backing_bytes: 0,
                },
            )
            .unwrap(),
        );
        let schema = CausalInputSchema::new(
            [
                (VISUAL_ROWS_INPUT_ID, ElementType::Bf16, vec![1]),
                (VISUAL_REPLACE_MASK_INPUT_ID, ElementType::U8, vec![]),
                (MROPE_OFFSETS_INPUT_ID, ElementType::I32, vec![3]),
            ]
            .into_iter()
            .map(
                |(name, element_type, row_dimensions)| CausalTokenInputSpec {
                    value_id: ProgramValueId::new(name).unwrap(),
                    element_type,
                    row_dimensions,
                    storage: CausalTokenInputStorage::ZeroOutsideSegments,
                },
            )
            .collect(),
        )
        .unwrap()
        .with_zero_default()
        .unwrap();
        Self { host, schema }
    }
}
impl CausalVisionEncoder for ImageRows {
    fn encode_video(
        &self,
        payload: &[u8],
    ) -> Result<ferrum_execution::causal_vision::EncodedVisionVideo> {
        let mut embedding = self.encode_image(payload)?;
        // Two time patches, with two merged spatial rows each.
        embedding.grid_thw = [2, 2, 4];
        Ok(ferrum_execution::causal_vision::EncodedVisionVideo {
            embedding,
            timestamps: vec![0.25, 1.5],
        })
    }

    fn token_ids(&self) -> VisionTokenIds {
        VisionTokenIds {
            start: 10,
            end: 11,
            image: 12,
            video: 13,
        }
    }
    fn schema(&self) -> &CausalInputSchema {
        &self.schema
    }
    fn host(&self) -> &HostMemoryAccount {
        &self.host
    }
    fn encode_image(&self, payload: &[u8]) -> Result<EncodedVisionImage> {
        let mut backing = self
            .host
            .allocate_zeroed(HostMemoryClass::Output, 4 * 2)
            .unwrap();
        backing.as_mut().fill(payload[0]);
        let rows = ManagedHostTensor::from_retained_output(
            ProgramValueId::new("value.visual.merge").unwrap(),
            ResolvedTensorSpec::new(
                vec![4, 1],
                ElementType::Bf16,
                ResolvedTensorLayout::Contiguous,
            )
            .unwrap(),
            backing.freeze(),
        )
        .unwrap();
        Ok(EncodedVisionImage {
            grid_thw: [1, 4, 4],
            spatial_merge_size: 2,
            rows,
        })
    }
}
#[test]
fn interleaved_images_preserve_original_pad_ids_and_per_request_rotary_delta() {
    let encoder = ImageRows::new();
    let media = [23, 49].map(|x| PromptMedia {
        kind: PromptMediaKind::Image,
        mime_type: "image/png".into(),
        bytes: Arc::from([x]),
    });
    let prompt = [17, 10, 12, 11, 21, 10, 12, 11, 25].map(TokenId).to_vec();
    let (expanded, state) = expand(&encoder, &media, prompt, 16, |_| unreachable!()).unwrap();
    assert_eq!(
        expanded,
        [17, 10, 12, 12, 12, 12, 11, 21, 10, 12, 12, 12, 12, 11, 25].map(TokenId)
    );
    let inputs = state.unwrap().finish(17).unwrap();
    let rows = |name: &str, range| {
        inputs
            .materialize_rows(&encoder.host, &ProgramValueId::new(name).unwrap(), range)
            .unwrap()
            .1
    };
    assert_eq!(
        rows(VISUAL_REPLACE_MASK_INPUT_ID, 0..17).bytes(),
        &[0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0]
    );
    // A chunk starts inside the first image and ends inside the second.
    assert_eq!(
        rows(VISUAL_ROWS_INPUT_ID, 4..11).bytes(),
        &[23, 23, 23, 23, 0, 0, 0, 0, 0, 0, 49, 49, 49, 49]
    );
    let offsets = rows(MROPE_OFFSETS_INPUT_ID, 0..17);
    let expected = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
        [-1, -1, 0],
        [-2, -1, -2],
        [-3, -2, -2],
        [-2, -2, -2],
        [-2, -2, -2],
        [-2, -2, -2],
        [-2, -2, -2],
        [-3, -3, -2],
        [-4, -3, -4],
        [-5, -4, -4],
        [-4, -4, -4],
        [-4, -4, -4],
        [-4, -4, -4],
        [-4, -4, -4],
    ];
    assert_eq!(
        offsets
            .bytes()
            .chunks_exact(4)
            .map(|v| i32::from_le_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>(),
        expected.into_iter().flatten().collect::<Vec<_>>()
    );
}

#[test]
fn temporal_patches_follow_their_timestamp_and_keep_outer_template_bounds() {
    let encoder = ImageRows::new();
    let media = [PromptMedia {
        kind: PromptMediaKind::Video,
        mime_type: "video/mp4".into(),
        bytes: Arc::from([43]),
    }];
    let prompt = [17, 10, 13, 11, 25].map(TokenId).to_vec();
    let (expanded, state) = expand(&encoder, &media, prompt, 20, |text| {
        Ok(vec![TokenId(match text {
            "<0.2 seconds>" => 61,
            "<1.5 seconds>" => 62,
            _ => panic!("unexpected timestamp {text}"),
        })])
    })
    .unwrap();
    assert_eq!(
        expanded,
        [17, 10, 61, 10, 13, 13, 11, 62, 10, 13, 13, 11, 11, 25].map(TokenId)
    );
    let inputs = state.unwrap().finish(15).unwrap();
    let (_, mask) = inputs
        .materialize_rows(
            &encoder.host,
            &ProgramValueId::new(VISUAL_REPLACE_MASK_INPUT_ID).unwrap(),
            0..15,
        )
        .unwrap();
    assert_eq!(mask.bytes(), &[0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0]);
}
