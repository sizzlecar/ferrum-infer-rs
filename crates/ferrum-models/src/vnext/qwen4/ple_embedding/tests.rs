use super::*;
use safetensors::tensor::{serialize_to_file, TensorView};
use std::collections::BTreeMap;

type Tensors = BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

fn fixture(dtype: Dtype) -> Tensors {
    let mut tensors = BTreeMap::new();
    for (name, data) in [
        ("layer_multipliers", &[3_i64, 5, 7][..]),
        ("ngram_heads_offsets", &[0, 5][..]),
        ("ngram_heads_vocab_sizes", &[5, 13][..]),
    ] {
        tensors.insert(
            format!("ple.{name}"),
            (
                Dtype::I64,
                vec![data.len()],
                data.iter().flat_map(|i| i.to_le_bytes()).collect(),
            ),
        );
    }
    // 18 hash buckets, 20 aligned rows, split as 7 + 7 + 6 in this archive.
    for (part, ids) in [(0, 0..7), (1, 7..14), (2, 14..20)] {
        let rows = ids.len();
        let mut data = Vec::new();
        for row in ids {
            for value in [row as f32, -(row as f32)] {
                if dtype == Dtype::BF16 {
                    data.extend(bf16::from_f32(value).to_le_bytes());
                } else {
                    data.push(F8E4M3::from_f32(value).to_bits());
                }
            }
        }
        tensors.insert(
            format!("ple.ngram_embedding.shard_{part}.weight"),
            (dtype, vec![rows, 2], data),
        );
    }
    if dtype == Dtype::F8_E4M3 {
        // The pinned ModelOpt checkpoint stores its single global scale in BF16.
        tensors.insert(
            "ple.ngram_embedding.weight_scale".into(),
            (Dtype::BF16, vec![1], vec![0xa8, 0x3b]),
        );
    }
    tensors
}

fn bind(tensors: Tensors) -> Result<Qwen4PleEmbedding> {
    let dir = tempfile::tempdir().unwrap();
    let views = tensors
        .iter()
        .map(|(name, (dtype, shape, data))| {
            (
                name.as_str(),
                TensorView::new(*dtype, shape.clone(), data).unwrap(),
            )
        })
        .collect::<Vec<_>>();
    serialize_to_file(views, &None, &dir.path().join("model.safetensors")).unwrap();
    let archive = SafetensorsArchive::open(dir.path())?;
    Qwen4PleEmbedding::bind(
        &archive,
        "ple",
        Geometry {
            eos_token: 3,
            token_vocab_size: 32,
            order: 3,
            heads_per_order: 1,
            embedding_width: 4,
            parts: 3,
            row_alignment: 4,
        },
    )
}

#[test]
fn installs_the_same_lookup_rows_only_when_all_shards_fit() {
    let table = bind(fixture(Dtype::F8_E4M3)).unwrap();
    let mut host = HostWeightRanges::default();
    for (name, weight) in &table.shards {
        host.insert(name, weight);
    }
    let query = [PleTokenSegment {
        prior_tokens: &[7],
        tokens: &[5, 3, 11],
    }];
    let mut mapped = vec![bf16::ZERO; 3 * table.embedding_width()];
    table.lookup_bf16(&query, &mut mapped).unwrap();
    // Twenty two-channel FP8 rows span three distinct checkpoint tensors.
    assert_eq!(host.install_resident(39).unwrap(), 0);
    assert_eq!(host.install_resident(40).unwrap(), 40);
    assert_eq!(host.install_resident(40).unwrap(), 0);
    let mut resident = vec![bf16::ZERO; mapped.len()];
    table.lookup_bf16(&query, &mut resident).unwrap();
    assert_eq!(mapped, resident);
}

#[test]
fn gathers_checkpoint_rows_across_shards_and_resets_after_eos() {
    for (dtype, scale) in [(Dtype::BF16, 1.0_f32), (Dtype::F8_E4M3, 21.0 / 4096.0)] {
        let embedding = bind(fixture(dtype)).unwrap();
        let mut output = vec![bf16::ZERO; 7 * embedding.embedding_width()];
        // Request A crosses a prefill/decode boundary and later passes EOS.
        // Request B enters the same step with different committed history.
        embedding
            .lookup_bf16(
                &[
                    PleTokenSegment {
                        prior_tokens: &[],
                        tokens: &[4, 2],
                    },
                    PleTokenSegment {
                        prior_tokens: &[7, 2],
                        tokens: &[1, 5],
                    },
                    PleTokenSegment {
                        prior_tokens: &[4, 2],
                        tokens: &[3, 6, 7],
                    },
                ],
                &mut output,
            )
            .unwrap();
        let expected_rows = [3, 14, 3, 12, 4, 9, 0, 9, 3, 10, 4, 13, 1, 9];
        let expected: Vec<_> = expected_rows
            .iter()
            .flat_map(|&row| {
                let value = row as f32 * scale;
                [
                    bf16::from_f32(value).to_bits(),
                    bf16::from_f32(-value).to_bits(),
                ]
            })
            .collect();
        assert_eq!(
            output.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected
        );
        let mut after_eos = [bf16::ZERO; 8];
        embedding
            .lookup_bf16(
                &[PleTokenSegment {
                    prior_tokens: &[4, 2, 3],
                    tokens: &[6, 7],
                }],
                &mut after_eos,
            )
            .unwrap();
        assert_eq!(&output[20..], &after_eos);
    }
}

#[test]
fn rejects_invalid_checkpoint_geometry_and_missing_scale() {
    let mut tensors = fixture(Dtype::F8_E4M3);
    tensors.remove("ple.ngram_embedding.weight_scale");
    assert!(bind(tensors).is_err());

    let mut tensors = fixture(Dtype::BF16);
    tensors.get_mut("ple.ngram_heads_offsets").unwrap().2[8..]
        .copy_from_slice(&6_i64.to_le_bytes());
    assert!(bind(tensors).is_err());

    let mut tensors = fixture(Dtype::BF16);
    tensors
        .get_mut("ple.ngram_embedding.shard_2.weight")
        .unwrap()
        .1 = vec![2, 6];
    assert!(bind(tensors).is_err());
}

#[test]
fn rejects_invalid_batch_before_writing_any_rows() {
    let embedding = bind(fixture(Dtype::BF16)).unwrap();
    let mut output = [bf16::ONE; 8];
    let segments = [
        PleTokenSegment {
            prior_tokens: &[],
            tokens: &[1],
        },
        PleTokenSegment {
            prior_tokens: &[32],
            tokens: &[3],
        },
    ];
    assert!(embedding.lookup_bf16(&segments, &mut output).is_err());
    assert_eq!(output, [bf16::ONE; 8]);
    assert!(embedding
        .lookup_bf16(&segments[..1], &mut output[..3])
        .is_err());
    assert_eq!(output, [bf16::ONE; 8]);
}
