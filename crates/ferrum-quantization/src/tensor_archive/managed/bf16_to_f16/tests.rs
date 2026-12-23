use super::*;
use half::{bf16, f16};

fn oracle(input: &[u8], output: &mut [u8]) -> Result<(), &'static str> {
    for (source, destination) in input.chunks_exact(2).zip(output.chunks_exact_mut(2)) {
        let source = bf16::from_le_bytes(source.try_into().unwrap()).to_f32();
        let target = f16::from_f32(source);
        destination.copy_from_slice(&target.to_le_bytes());
        if source.is_finite() && !target.is_finite() {
            return Err("finite dense value overflows the target type");
        }
    }
    Ok(())
}

#[test]
fn bf16_to_f16_streaming_matches_oracle_through_tails_and_first_overflow() {
    let full = STREAM_THRESHOLD.next_multiple_of(64) + 128;
    let len = full + BLOCK_BYTES + 6;
    let mut source = vec![0; len + 1];
    let input = &mut source[1..];
    let lanes = [0x8000u16, 0, 0x3300, 0x33c0, 0x8001, 0x387f, 0x3f80, 0xc77f];
    for (i, bytes) in input.chunks_exact_mut(2).enumerate() {
        bytes.copy_from_slice(&lanes[i % lanes.len()].to_le_bytes());
    }
    // Leave most cache lines eligible for streaming, with NaNs in one
    // interior line and in the final partial block.
    input[74..76].copy_from_slice(&0x7f81u16.to_le_bytes());
    input[len - 4..len - 2].copy_from_slice(&0xffc1u16.to_le_bytes());

    let mut actual = vec![0xcd; len + 192];
    let aligned = 64 + actual.as_ptr().align_offset(64);
    let mut expected = vec![0xcd; len];
    for overflow in [false, true] {
        if overflow {
            let at = full - 128 + 38;
            input[at..at + 2].copy_from_slice(&0xc780u16.to_le_bytes());
        }
        expected.fill(0xcd);
        let result = oracle(input, &mut expected);
        assert_eq!(result.is_err(), overflow);
        for start in [aligned, aligned + 1] {
            actual.fill(0xcd);
            let end = start + len;
            assert_eq!(convert_streaming(input, &mut actual[start..end]), result);
            assert!(actual[..start]
                .iter()
                .chain(&actual[end..])
                .all(|&b| b == 0xcd));
            assert_eq!(
                actual[start..end]
                    .iter()
                    .zip(&expected)
                    .position(|(a, b)| a != b),
                None,
                "first mismatched byte, offset={start}, overflow={overflow}"
            );
        }
    }
}

#[test]
fn bf16_to_f16_simd_exhaustive_bit_patterns_preserve_scalar_bits_and_errors() {
    for word in 0..=u16::MAX {
        // Repeat a lane to exercise a real SIMD block for every normal value,
        // while every exceptional block passes through the original converter.
        let source = word.to_le_bytes().repeat(8);
        let mut actual = [0x55; BLOCK_BYTES];
        let mut expected = actual;
        assert_eq!(
            convert(&source, &mut actual),
            oracle(&source, &mut expected),
            "bits {word:#06x}"
        );
        assert_eq!(actual, expected, "bits {word:#06x}");
        let mut observed = [0x55; BLOCK_BYTES];
        let mut counts = Bf16ToF16BlockCounts::default();
        assert_eq!(
            convert_counted::<true>(&source, &mut observed, &mut counts),
            oracle(&source, &mut expected),
            "counted bits {word:#06x}"
        );
        assert_eq!(observed, actual, "counted bits {word:#06x}");
        if cfg!(all(
            target_endian = "little",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )) {
            let magnitude = word & 0x7fff;
            let normal = magnitude == 0 || (0x3880..=0x477f).contains(&magnitude);
            assert_eq!(counts.simd_blocks_attempted, 1);
            assert_eq!(counts.simd_blocks_converted, u64::from(normal));
            assert_eq!(counts.scalar_fallback_blocks, u64::from(!normal));
        } else {
            assert_eq!(counts.portable_scalar_elements, 8);
        }
    }
}

#[test]
fn bf16_to_f16_exhaustive_mixed_lanes_preserve_unaligned_prefix_and_error_tail() {
    // A full block precedes the probe. The second block contains normal
    // numbers, both signs of zero, exact subnormals and halfway ties. Rotate
    // each tested bit pattern across lanes and follow it with a scalar tail.
    let lanes = [0x8000u16, 0x3300, 0x33c0, 0x387f, 0x3880, 0xc77f, 0x8001, 0];
    let mut storage = [0xabu8; 1 + 2 * BLOCK_BYTES + 6];
    for (i, bytes) in storage[1..].chunks_exact_mut(2).enumerate() {
        bytes.copy_from_slice(&lanes[i % lanes.len()].to_le_bytes());
    }
    for bits in 0..=u16::MAX {
        let lane = bits as usize % 8;
        let offset = 1 + BLOCK_BYTES + 2 * lane;
        storage[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
        let source = &storage[1..];
        let mut actual = [0xcdu8; 3 + 2 * BLOCK_BYTES + 6 + 1];
        let mut expected = actual;
        let extent = 3..3 + source.len();
        assert_eq!(
            convert(source, &mut actual[extent.clone()]),
            oracle(source, &mut expected[extent]),
            "bits {bits:#06x} at lane {lane}",
        );
        assert_eq!(actual, expected, "bits {bits:#06x} at lane {lane}");
        storage[offset..offset + 2].copy_from_slice(&lanes[lane].to_le_bytes());
    }
    let mut untouched = [0x5a; BLOCK_BYTES + 1];
    assert!(convert(&[0; BLOCK_BYTES], &mut untouched).is_err());
    assert!(convert(&[0; BLOCK_BYTES + 1], &mut untouched).is_err());
    assert_eq!(untouched, [0x5a; BLOCK_BYTES + 1]);
}

#[test]
fn bf16_to_f16_simd_mixed_blocks_tails_and_unaligned_bytes_stay_exact() {
    let cases = [
        0, 0x8000, 0x3880, 0xb880, 0x3f80, 0xbf80, 0x477f, 0xc77f, 0x0001, 0x8001, 0x387f, 0x7f80,
        0xff80, 0x7f81, 0xffc1, 0x4780,
    ];
    for length in 0..=65 {
        for source_offset in 0..=3 {
            for destination_offset in 0..=3 {
                for shift in 0..cases.len() {
                    let mut source = vec![0xab; source_offset];
                    for i in 0..length {
                        source.extend((cases[(i + shift) % cases.len()] as u16).to_le_bytes());
                    }
                    let mut actual = vec![0xcd; destination_offset + length * 2 + 3];
                    let mut expected = actual.clone();
                    let range = destination_offset..destination_offset + length * 2;
                    assert_eq!(
                        convert(&source[source_offset..], &mut actual[range.clone()]),
                        oracle(&source[source_offset..], &mut expected[range])
                    );
                    assert_eq!(actual, expected, "length={length} source={source_offset} destination={destination_offset} shift={shift}");
                }
            }
        }
    }
    assert!(convert(&[0], &mut [0]).is_err());
    assert!(convert(&[0, 0], &mut []).is_err());
}

#[cfg(all(
    target_endian = "little",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
#[test]
fn bf16_to_f16_simd_block_checks_all_lanes_before_writing() {
    for position in 0..8 {
        let mut input = vec![0u8; BLOCK_BYTES];
        for bytes in input.chunks_exact_mut(2) {
            bytes.copy_from_slice(&0x3f80u16.to_le_bytes());
        }
        input[position * 2..position * 2 + 2].copy_from_slice(&0x387fu16.to_le_bytes());
        let mut output = [0x12; BLOCK_BYTES];
        // SAFETY: both arrays cover the complete block; unaligned is permitted.
        assert!(!unsafe { normal_block(input.as_ptr(), output.as_mut_ptr()) });
        assert_eq!(output, [0x12; BLOCK_BYTES]);
    }
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[test]
#[ignore = "manual release-mode CPU timing on an AVX2 + F16C host"]
fn bf16_to_f16_avx2_f16c_timing() {
    use std::{hint::black_box, time::Instant};
    assert!(has_avx2_f16c(), "requires AVX2 and F16C");
    let mut input = vec![0u8; 32 << 20];
    let mut baseline = vec![0u8; input.len()];
    let mut actual = vec![0u8; input.len()];
    for tiny_per_1024 in [0u32, 4, 64] {
        let mut state = 0x54321abcu32;
        for bytes in input.chunks_exact_mut(2) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let exponent = if state & 1023 < tiny_per_1024 {
                0x3480
            } else {
                0x3b80
            };
            let word = exponent | ((state >> 16) as u16 & 0x807f);
            bytes.copy_from_slice(&word.to_le_bytes());
        }
        let run = |fast: bool, output: &mut [u8]| {
            let start = Instant::now();
            if fast {
                convert(black_box(&input), black_box(output)).unwrap();
            } else {
                convert_counted::<false>(
                    black_box(&input),
                    black_box(output),
                    &mut Bf16ToF16BlockCounts::default(),
                )
                .unwrap();
            }
            start.elapsed().as_micros()
        };
        run(false, &mut baseline);
        run(true, &mut actual);
        assert!(baseline == actual);
        let mut old_us = [0; 7];
        let mut new_us = [0; 7];
        for i in 0..old_us.len() {
            if i % 2 == 0 {
                old_us[i] = run(false, &mut baseline);
                new_us[i] = run(true, &mut actual);
            } else {
                new_us[i] = run(true, &mut actual);
                old_us[i] = run(false, &mut baseline);
            }
        }
        assert!(baseline == actual);
        old_us.sort_unstable();
        new_us.sort_unstable();
        eprintln!("synthetic bytes={} tiny_per_1024={tiny_per_1024} sse2_us={old_us:?} avx2_f16c_us={new_us:?}", input.len());
    }
}
