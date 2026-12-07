use super::*;
use ferrum_runtime::{WeightComponentRole, WeightId};
use half::bf16;
use safetensors::tensor::{serialize_to_file, TensorView};
use std::collections::BTreeMap;

fn spec(names: &[&str], dimensions: &[u64], ty: ElementType) -> WeightComponentSpec {
    WeightComponentSpec {
        id: WeightId::new("component.test").unwrap(),
        role: WeightComponentRole::Values,
        external_names: names.iter().map(|n| n.to_string()).collect(),
        dimensions: dimensions.to_vec(),
        encoding: WeightEncoding::Dense { element_type: ty },
        required: true,
    }
}

#[test]
fn mixed_projection_keeps_ba_rows_and_decodes_signed_e4m3_group_scales() {
    let dir = tempfile::tempdir().unwrap();
    let codes: Vec<u8> = [0x38, 0xb8, 0x01, 0x7e]
        .into_iter()
        .cycle()
        .take(64)
        .collect();
    let b_rows: Vec<u8> = (0..64)
        .flat_map(|i| bf16::from_f32(i as f32).to_le_bytes())
        .collect();
    let tensors = BTreeMap::from([
        (
            "qkv.weight",
            TensorView::new(Dtype::F8_E4M3, vec![1, 64], &codes).unwrap(),
        ),
        (
            "qkv.weight_scale",
            TensorView::new(Dtype::U8, vec![1, 2], &[126, 129]).unwrap(),
        ),
        (
            "b.weight",
            TensorView::new(Dtype::BF16, vec![1, 64], &b_rows).unwrap(),
        ),
    ]);
    serialize_to_file(tensors, &None, &dir.path().join("model.safetensors")).unwrap();
    let source = Qwen4WeightSource::new(Arc::new(SafetensorsArchive::open(dir.path()).unwrap()));
    let mut c = spec(
        &["qkv.weight", "qkv.weight_scale", "b.weight"],
        &[2, 64],
        ElementType::Bf16,
    );
    let data = source.component(&c).unwrap();
    let decoded: Vec<_> = data
        .bytes()
        .chunks_exact(2)
        .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect();
    assert_eq!(&decoded[..4], &[0.5, -0.5, 1.0 / 1024.0, 224.0]);
    assert_eq!(&decoded[32..36], &[4.0, -4.0, 1.0 / 128.0, 1792.0]);
    assert_eq!(&data.bytes()[128..], b_rows);
    c.external_names.swap(1, 2);
    assert!(source.component(&c).is_err());
}

#[test]
fn routed_block_scale_bytes_follow_expert_order() {
    let dir = tempfile::tempdir().unwrap();
    let tensors = BTreeMap::from([
        (
            "experts.2.gate.weight_scale",
            TensorView::new(Dtype::F8_E4M3, vec![1, 2], &[4, 8]).unwrap(),
        ),
        (
            "experts.10.gate.weight_scale",
            TensorView::new(Dtype::F8_E4M3, vec![1, 2], &[12, 16]).unwrap(),
        ),
    ]);
    serialize_to_file(tensors, &None, &dir.path().join("model.safetensors")).unwrap();
    let source = Qwen4WeightSource::new(Arc::new(SafetensorsArchive::open(dir.path()).unwrap()));
    let c = spec(
        &[
            "experts.2.gate.weight_scale",
            "experts.10.gate.weight_scale",
        ],
        &[2, 1, 2],
        ElementType::U8,
    );
    assert_eq!(source.component(&c).unwrap().bytes(), [4, 8, 12, 16]);
}

#[test]
fn zero_expert_input_scale_is_rejected_before_upload() {
    let dir = tempfile::tempdir().unwrap();
    let valid = 0.03125f32.to_le_bytes();
    let zero = 0f32.to_le_bytes();
    let names = ["experts.0.up.input_scale", "experts.1.up.input_scale"];
    let tensors = BTreeMap::from([
        (
            names[0],
            TensorView::new(Dtype::F32, vec![], &valid).unwrap(),
        ),
        (
            names[1],
            TensorView::new(Dtype::F32, vec![], &zero).unwrap(),
        ),
    ]);
    serialize_to_file(tensors, &None, &dir.path().join("model.safetensors")).unwrap();
    let source = Qwen4WeightSource::new(Arc::new(SafetensorsArchive::open(dir.path()).unwrap()));
    let error = source
        .component(&spec(&names, &[2], ElementType::F32))
        .err()
        .expect("zero expert scale must fail during materialization");
    assert!(error.to_string().contains(names[1]), "{error}");
}
