use super::*;

#[test]
fn f16_widen_preserves_all_encodings_for_independently_aligned_buffers() {
    let words = (0..=u16::MAX)
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
    for src_offset in 0..2 {
        let mut padded = vec![0xa5; src_offset];
        padded.extend_from_slice(&words);
        for dst_offset in 0..4 {
            for len in [0, 1, 7, 11, words.len() / 2] {
                let source = &padded[src_offset..src_offset + len * 2];
                let range = dst_offset..dst_offset + len * 4;
                let mut actual = vec![0x5a; range.end + 7];
                let mut expected = actual.clone();
                convert_floating_scalar(
                    ElementType::F16,
                    ElementType::F32,
                    source,
                    &mut expected[range.clone()],
                    None,
                )
                .unwrap();
                convert_floating(
                    ElementType::F16,
                    ElementType::F32,
                    source,
                    &mut actual[range],
                    None,
                )
                .unwrap();
                assert_eq!(
                    actual, expected,
                    "src_offset={src_offset}, dst_offset={dst_offset}, len={len}"
                );
            }
        }
    }
}

#[test]
fn f16_widen_rejects_invalid_extents_before_writing() {
    for (input, output) in [(1, 2), (2, 3), (2, 8), (4, 4), (0, 1)] {
        let mut destination = vec![0xa5; output];
        assert!(widen_f16_to_f32(&vec![0; input], &mut destination).is_err());
        assert_eq!(destination, vec![0xa5; output]);
    }
}

#[test]
fn archive_materializes_dense_f16_as_exact_managed_f32() {
    let input: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    let expected: Vec<u8> = (0..=u16::MAX)
        .flat_map(|word| f16::from_bits(word).to_f32().to_le_bytes())
        .collect();
    let (_directory, archive) = archive(&[Tensor {
        name: "visual",
        shape: vec![256, 256],
        dtype: Dtype::F16,
        bytes: input,
    }]);
    let account = host();
    let spec = component(&["visual"], &[256, 256], ElementType::F32);
    let loaded = ManagedDenseArchiveSource::new(&archive, &account)
        .into_component(&spec)
        .unwrap();
    assert_eq!(loaded.bytes(), expected.as_slice());
}
