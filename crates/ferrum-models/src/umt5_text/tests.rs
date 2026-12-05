use std::collections::BTreeMap;

use safetensors::tensor::{serialize_to_file, TensorView};

use super::*;

// Tiny SentencePiece ModelProto: two controls, unknown, normal ▁x and a
// user-defined symbol. The default Unigram normalizer adds a dummy prefix.
fn unigram() -> Vec<u8> {
    let mut bytes = Vec::new();
    for (text, kind) in [
        ("<pad>", 3),
        ("</s>", 3),
        ("<unk>", 2),
        ("▁x", 1),
        ("▁", 1),
        ("[who]", 4),
    ] {
        let n = text.len() as u8;
        bytes.extend_from_slice(&[0x0a, n + 4, 0x0a, n]);
        bytes.extend_from_slice(text.as_bytes());
        bytes.extend_from_slice(&[0x18, kind]);
    }
    bytes
}

#[test]
fn embedded_unigram_keeps_control_ids_out_of_text_and_masks_only_after_eos() {
    let tokenizer = Umt5Tokenizer::from_model(&unigram()).unwrap();
    let short = tokenizer.encode_text("x [who]").unwrap();
    assert_eq!(&short.token_ids[..4], &[3, 4, 5, 1]);
    assert_eq!(&short.attention_mask[..4], &[1; 4]);
    assert_eq!(short.token_ids.len(), 512);
    assert_eq!(short.attention_mask.len(), 512);
    assert!(short.token_ids[4..].iter().all(|id| *id == 0));
    assert!(short.attention_mask[4..].iter().all(|bit| *bit == 0));

    let literal = tokenizer.encode_text("</s>").unwrap();
    assert_eq!(literal.token_ids.iter().filter(|id| **id == 1).count(), 1);
    let empty = tokenizer.encode_text("").unwrap();
    assert_eq!(
        (&empty.token_ids[..2], &empty.attention_mask[..2]),
        (&[1, 0][..], &[1, 0][..])
    );
    let long = tokenizer.encode_text(&"x ".repeat(512)).unwrap();
    assert_eq!(long.token_ids.len(), 513);
    assert_eq!(long.token_ids.last(), Some(&1));
    assert!(long.attention_mask.iter().all(|id| *id == 1));
    assert!(Umt5Tokenizer::from_model(b"broken").is_err());
}

#[test]
fn encoder_pass_shares_its_tokenizer_and_respects_the_archive_mapping_policy() -> Result<()> {
    use ferrum_quantization::SafetensorsMappingPolicy::{ScopedMaterialization, Shared};

    let dir = tempfile::tempdir()?;
    let name = "text.safetensors";
    let weight = [2, 3, 5, 7];
    let view = TensorView::new(Dtype::U8, vec![4], &weight)?;
    serialize_to_file([("weight", view)], &None, &dir.path().join(name))?;
    for policy in [Shared, ScopedMaterialization] {
        let checkpoint = Arc::new(Umt5XxlCheckpoint {
            archive: SafetensorsArchive::open_single_file_with_mapping_policy(
                dir.path(),
                name,
                policy,
            )?,
            tokenizer: Arc::new(Umt5Tokenizer::from_model(&unigram())?),
        });
        let pass = checkpoint.materialization_view()?;
        assert!(std::ptr::eq(checkpoint.tokenizer(), pass.tokenizer()));
        let original = checkpoint.archive().tensor("weight")?;
        let source = pass.archive().tensor("weight")?;
        assert_eq!(source.bytes(), original.bytes());
        assert_eq!(
            source.bytes().as_ptr() == original.bytes().as_ptr(),
            policy == Shared
        );
    }
    Ok(())
}

type Tensors = BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

#[test]
fn prepared_layer_owns_its_projections_and_last_layer_applies_final_norm() {
    for layer in [0, 23] {
        let plan = Umt5LayerPlan::new(layer, 10).unwrap();
        let family = plan.family();
        let schema = family.stored_weight_schema().unwrap();
        let prefix = format!("encoder.block.{layer}.layer.");
        assert_eq!(
            schema
                .components
                .iter()
                .filter(|c| c.external_names.len() == 2)
                .count(),
            7
        );
        let bias = schema
            .components
            .iter()
            .find(|c| c.external_names[0].ends_with(".relative_attention_bias.weight"))
            .unwrap();
        assert!(bias.external_names[0].starts_with(&prefix));
        assert_eq!(bias.dimensions, [19, 64]);
        assert_eq!(
            schema
                .components
                .iter()
                .any(|c| c.external_names == ["encoder.final_layer_norm.weight"]),
            layer == 23
        );
    }
    assert!(Umt5LayerPlan::new(24, 10).is_err());
    assert!(Umt5LayerPlan::new(1, 0).is_err());
}

fn fixture() -> Tensors {
    let mut tensors = Tensors::new();
    let mut add = |name: &str, dtype: Dtype, dims: &[usize]| {
        let bytes = match dtype {
            Dtype::F32 => 0.5_f32.to_le_bytes().to_vec(),
            _ => vec![0; dims.iter().product::<usize>() * dtype.size()],
        };
        tensors.insert(name.to_owned(), (dtype, dims.to_vec(), bytes));
    };
    add("scaled_fp8", Dtype::F8_E4M3, &[0]);
    add("shared.weight", Dtype::F16, &[8, 2]);
    add("encoder.final_layer_norm.weight", Dtype::F16, &[2]);
    for i in 0..2 {
        let layer = format!("encoder.block.{i}.layer");
        add(
            &format!("{layer}.0.SelfAttention.relative_attention_bias.weight"),
            Dtype::F16,
            &[2, 1],
        );
        for sub in [0, 1] {
            add(
                &format!("{layer}.{sub}.layer_norm.weight"),
                Dtype::F16,
                &[2],
            );
        }
        for (projection, dims) in [
            ("0.SelfAttention.k", [2, 2]),
            ("0.SelfAttention.v", [2, 2]),
            ("0.SelfAttention.o", [2, 2]),
            ("0.SelfAttention.q", [2, 2]),
            ("1.DenseReluDense.wi_0", [3, 2]),
            ("1.DenseReluDense.wi_1", [3, 2]),
            ("1.DenseReluDense.wo", [2, 3]),
        ] {
            add(
                &format!("{layer}.{projection}.weight"),
                Dtype::F8_E4M3,
                &dims,
            );
            add(
                &format!("{layer}.{projection}.scale_weight"),
                Dtype::F32,
                &[],
            );
        }
    }
    let spiece = unigram();
    tensors.insert(
        "spiece_model".into(),
        (Dtype::U8, vec![spiece.len()], spiece),
    );
    tensors
}

fn validate_fixture(mut modify: impl FnMut(&mut Tensors)) -> Result<()> {
    let mut tensors = fixture();
    modify(&mut tensors);
    let dir = tempfile::tempdir()?;
    let views = tensors.iter().map(|(name, (dtype, shape, data))| {
        (name, TensorView::new(*dtype, shape.clone(), data).unwrap())
    });
    serialize_to_file(views, &None, &dir.path().join("text.safetensors"))?;
    let archive = SafetensorsArchive::open_single_file(dir.path(), "text.safetensors")?;
    let shape = EncoderShape {
        layers: 2,
        hidden: 2,
        feed_forward: 3,
        heads: 1,
        relative_buckets: 2,
        vocabulary: 8,
    };
    validate_weights(&archive, &shape)
}

#[test]
fn scaled_archive_requires_every_relative_bias_scalar_and_empty_marker() {
    validate_fixture(|_| {}).unwrap();
    for name in [
        "encoder.block.1.layer.0.SelfAttention.relative_attention_bias.weight",
        "encoder.block.1.layer.1.DenseReluDense.wi_0.scale_weight",
    ] {
        assert!(validate_fixture(|tensors| {
            let data = tensors.remove(name).unwrap();
            tensors.insert("unknown.weight".into(), data);
        })
        .unwrap_err()
        .to_string()
        .contains(name));
    }
    for value in [f32::NAN, 0., -1.] {
        assert!(validate_fixture(|tensors| {
            tensors
                .get_mut("encoder.block.1.layer.1.DenseReluDense.wo.scale_weight")
                .unwrap()
                .2 = value.to_le_bytes().to_vec();
        })
        .unwrap_err()
        .to_string()
        .contains("finite and positive"));
    }
    assert!(validate_fixture(|tensors| {
        tensors.insert("scaled_fp8".into(), (Dtype::F8_E4M3, vec![1], vec![0]));
    })
    .unwrap_err()
    .to_string()
    .contains("scaled_fp8"));
}

#[test]
fn compact_projections_feed_each_existing_dense_operator_in_source_order() {
    use ferrum_runtime::{
        ElementType, BYTE_LOOKUP_F32_OPERATION_ID, DENSE_LINEAR_F32_OPERATION_ID,
    };
    for layer in [0, 23] {
        let plan = Umt5LayerPlan::new_with_weight_storage(layer, 97, Umt5WeightStorage::CompactFp8)
            .unwrap();
        let family = plan.family();
        let schema = family.stored_weight_schema().unwrap();
        let block = &family.program().blocks()[0];
        let mut matched = 0;
        for pair in block.nodes.windows(2) {
            let [lookup, dense] = pair else {
                unreachable!()
            };
            if lookup.operation_id.as_str() != BYTE_LOOKUP_F32_OPERATION_ID {
                continue;
            }
            assert_eq!(dense.operation_id.as_str(), DENSE_LINEAR_F32_OPERATION_ID);
            assert_eq!(dense.inputs[1], lookup.outputs[0]);
            matched += 1;
        }
        let entries: Vec<_> = schema
            .components
            .iter()
            .filter(|c| c.physical_element_type() == ElementType::U8)
            .collect();
        assert_eq!(matched, 7);
        assert_eq!(entries.len(), matched);
        for codes in entries {
            let matrix = &codes.external_names[0];
            let scale = matrix.strip_suffix(".weight").unwrap().to_owned() + ".scale_weight";
            let table = schema
                .components
                .iter()
                .find(|c| c.external_names == [scale.as_str()])
                .unwrap();
            assert_eq!(table.physical_element_type(), ElementType::F32);
            assert_eq!(table.dimensions, [256]);
        }
    }
}

#[test]
fn compact_source_retains_original_codes_and_supplies_exact_accounted_lookup_words() -> Result<()> {
    use ferrum_runtime::*;
    let dir = tempfile::tempdir()?;
    let codes = (0u8..=255).collect::<Vec<_>>();
    let matrix = "m.weight";
    let scalar = "m.scale_weight";
    let scale = 1.37_f32.to_le_bytes();
    let file = dir.path().join("text.safetensors");
    serialize_to_file(
        [
            (
                matrix,
                TensorView::new(Dtype::F8_E4M3, vec![16, 16], &codes)?,
            ),
            (scalar, TensorView::new(Dtype::F32, vec![], &scale)?),
        ],
        &None,
        &file,
    )?;
    let checkpoint = Umt5XxlCheckpoint {
        archive: SafetensorsArchive::open_single_file(dir.path(), "text.safetensors")?,
        tokenizer: Arc::new(Umt5Tokenizer::from_model(&unigram())?),
    };
    let component =
        |id: &str, names: &[&str], dims: &[u64], element_type| -> Result<WeightComponentSpec> {
            Ok(WeightComponentSpec {
                id: WeightId::new(id)?,
                role: WeightComponentRole::Values,
                external_names: names.iter().map(|s| s.to_string()).collect(),
                dimensions: dims.to_vec(),
                encoding: WeightEncoding::Dense { element_type },
                required: true,
            })
        };
    let components = [
        component(
            "component.test.codes",
            &[matrix],
            &[16, 16],
            ElementType::U8,
        )?,
        component("component.test.table", &[scalar], &[256], ElementType::F32)?,
        component(
            "component.test.expanded",
            &[matrix, scalar],
            &[16, 16],
            ElementType::F32,
        )?,
    ];
    let total = 8192;
    let host = HostMemoryAccount::new(HostMemoryLimits::new(
        total,
        HostMemoryClassLimits {
            input_preprocess_bytes: total,
            transfer_staging_bytes: total,
            output_bytes: total,
            weight_backing_bytes: total,
        },
    )?);
    let source = forward_source::LayerSource {
        components: &components,
        checkpoint: &checkpoint,
        host: &host,
        rows: 1,
    };
    {
        let packed = source.component(&components[0])?;
        assert_eq!(
            packed.bytes().as_ptr(),
            checkpoint.archive.tensor(matrix)?.bytes().as_ptr()
        );
        assert!(packed
            .retained_host_memory()
            .unwrap()
            .readonly_file_mapping()
            .is_some());
        assert_eq!(host.usage()?.committed_bytes(), 0);
        let lookup = source.component(&components[1])?;
        assert!(
            host.usage()?
                .class_allocated_bytes(HostMemoryClass::WeightBacking)
                >= 1024
        );
        let expanded = source.component(&components[2])?;
        for (&code, word) in packed.bytes().iter().zip(expanded.bytes().chunks_exact(4)) {
            let offset = usize::from(code) * 4;
            assert_eq!(&lookup.bytes()[offset..offset + 4], word);
        }
    }
    assert_eq!(host.usage()?.committed_bytes(), 0);
    Ok(())
}
