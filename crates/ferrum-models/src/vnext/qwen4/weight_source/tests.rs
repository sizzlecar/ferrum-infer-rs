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

#[test]
fn compact_gdn_preserves_e4m3_and_swizzles_group_scales() {
    use ferrum_kernels::mxfp8_materializer::{convert, FORMAT};
    use ferrum_runtime::{
        QuantizationFormatId, QuantizationGrouping, QuantizationPacking, QuantizationSpec,
    };
    let dir = tempfile::tempdir().unwrap();
    let (n, k) = (256, 256);
    let raw = (0..n * k).map(|i| (i % 125) as u8).collect::<Vec<_>>();
    let scales = (0..n * k / 32)
        .map(|i| (110 + i % 31) as u8)
        .collect::<Vec<_>>();
    let tensors = BTreeMap::from([
        (
            "out.weight",
            TensorView::new(Dtype::F8_E4M3, vec![n, k], &raw).unwrap(),
        ),
        (
            "out.weight_scale",
            TensorView::new(Dtype::U8, vec![n, k / 32], &scales).unwrap(),
        ),
    ]);
    serialize_to_file(tensors, &None, &dir.path().join("model.safetensors")).unwrap();
    let source = Qwen4WeightSource::new(Arc::new(SafetensorsArchive::open(dir.path()).unwrap()));
    let input = spec(
        &["out.weight", "out.weight_scale"],
        &[n as u64, k as u64],
        ElementType::Bf16,
    );
    let values = WeightComponentSpec {
        encoding: WeightEncoding::Quantized(QuantizationSpec {
            format_id: QuantizationFormatId::new(FORMAT).unwrap(),
            bits_per_weight: 8,
            grouping: QuantizationGrouping::fixed(32),
            packing: QuantizationPacking::Tiled,
            scale_type: ElementType::U8,
            zero_point_type: None,
        }),
        role: WeightComponentRole::PackedValues,
        external_names: vec!["out.weight".into()],
        ..input.clone()
    };
    let scale = WeightComponentSpec {
        id: WeightId::new(format!("{}.mxfp8_ue8m0_tiles", input.id)).unwrap(),
        external_names: vec!["out.weight_scale".into()],
        dimensions: vec![n as u64, (k / 32) as u64],
        role: WeightComponentRole::Scales,
        encoding: WeightEncoding::Dense {
            element_type: ElementType::U8,
        },
        required: true,
    };
    assert_eq!(convert(&source, &[&input], &values).unwrap().bytes(), raw);
    let physical = convert(&source, &[&input], &scale).unwrap();
    // Tensor-core scale tiles traverse 32 rows, four row quadrants and four K groups.
    let mut expected = Vec::new();
    for rt in (0..n).step_by(128) {
        for gt in (0..k / 32).step_by(4) {
            for row in 0..32 {
                for quad in 0..4 {
                    let i = (rt + quad * 32 + row) * (k / 32) + gt;
                    expected.extend_from_slice(&scales[i..i + 4]);
                }
            }
        }
    }
    assert_eq!(physical.bytes(), expected);
}

#[test]
fn compact_qkvz_keeps_ba_as_unmodified_bf16_rows() {
    use ferrum_kernels::mxfp8_materializer::{convert, FORMAT};
    use ferrum_runtime::{
        QuantizationFormatId, QuantizationGrouping, QuantizationPacking, QuantizationSpec,
    };
    let dir = tempfile::tempdir().unwrap();
    let (q, z, k) = (128, 128, 128);
    let qcodes = vec![0x38; q * k];
    let zcodes = vec![0xb8; z * k];
    let qscales = vec![125; q * k / 32];
    let zscales = vec![129; z * k / 32];
    let b: Vec<_> = (0..k)
        .flat_map(|i| bf16::from_f32(i as f32 / 7.).to_le_bytes())
        .collect();
    let a: Vec<_> = (0..k)
        .flat_map(|i| bf16::from_f32(-1. - i as f32 / 11.).to_le_bytes())
        .collect();
    let names = [
        "q.weight",
        "q.weight_scale",
        "z.weight",
        "z.weight_scale",
        "b.weight",
        "a.weight",
    ];
    let tensors = BTreeMap::from([
        (
            names[0],
            TensorView::new(Dtype::F8_E4M3, vec![q, k], &qcodes).unwrap(),
        ),
        (
            names[1],
            TensorView::new(Dtype::U8, vec![q, k / 32], &qscales).unwrap(),
        ),
        (
            names[2],
            TensorView::new(Dtype::F8_E4M3, vec![z, k], &zcodes).unwrap(),
        ),
        (
            names[3],
            TensorView::new(Dtype::U8, vec![z, k / 32], &zscales).unwrap(),
        ),
        (
            names[4],
            TensorView::new(Dtype::BF16, vec![1, k], &b).unwrap(),
        ),
        (
            names[5],
            TensorView::new(Dtype::BF16, vec![1, k], &a).unwrap(),
        ),
    ]);
    serialize_to_file(tensors, &None, &dir.path().join("model.safetensors")).unwrap();
    let source = Qwen4WeightSource::new(Arc::new(SafetensorsArchive::open(dir.path()).unwrap()));
    let original = spec(&names, &[(q + z + 2) as u64, k as u64], ElementType::Bf16);
    let mut values = spec(
        &[names[0], names[2]],
        &[(q + z) as u64, k as u64],
        ElementType::U8,
    );
    values.role = WeightComponentRole::PackedValues;
    values.encoding = WeightEncoding::Quantized(QuantizationSpec {
        format_id: QuantizationFormatId::new(FORMAT).unwrap(),
        bits_per_weight: 8,
        grouping: QuantizationGrouping::fixed(32),
        packing: QuantizationPacking::Tiled,
        scale_type: ElementType::U8,
        zero_point_type: None,
    });
    let mut scales = spec(
        &[names[1], names[3]],
        &[(q + z) as u64, (k / 32) as u64],
        ElementType::U8,
    );
    scales.id = WeightId::new(format!("{}.mxfp8_ue8m0_tiles", original.id)).unwrap();
    scales.role = WeightComponentRole::Scales;
    let mut ba = spec(&[names[4], names[5]], &[2, k as u64], ElementType::Bf16);
    ba.id = WeightId::new(format!("{}.bf16_ba", original.id)).unwrap();
    for (out, expected) in [
        (&values, [qcodes, zcodes].concat()),
        (&scales, [qscales, zscales].concat()),
        (&ba, [b, a].concat()),
    ] {
        let p = convert(&source, &[&original], out).unwrap();
        assert_eq!(p.bytes(), expected);
    }
}
