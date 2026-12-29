use super::*;
use crate::image_input::tests::{host, limits, managed};

#[test]
fn identity_preserves_hidden_rgb_and_owner_without_allocating() {
    let account = host(8);
    let image = ManagedRgba8Image::from_rgba8(
        &account,
        managed(&account, &[17, 31, 99, 0, 200, 80, 40, 128]),
        2,
        1,
        limits(),
    )
    .unwrap();
    let resized = lanczos(&account, &image, 2, 1, limits()).unwrap();
    assert_eq!(resized.bytes().bytes(), image.bytes().bytes());
    assert_eq!(account.usage().unwrap().allocated_bytes(), 8);
    drop(image);
    assert_eq!(resized.bytes().bytes()[0], 17);
    drop(resized);
    assert_eq!(account.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn premultiplied_constant_and_symmetric_average_have_hand_computed_pixels() {
    let account = host(65536);
    let one = ManagedRgba8Image::from_rgba8(
        &account,
        managed(&account, &[200, 80, 40, 128]),
        1,
        1,
        limits(),
    )
    .unwrap();
    let grown = lanczos(&account, &one, 3, 2, limits()).unwrap();
    // Bounded integer alpha multiplication: [100,40,20]/128, then the
    // unpremultiply floor gives [199,79,39]. Both spatial passes retain it.
    assert!(grown
        .bytes()
        .bytes()
        .chunks_exact(4)
        .all(|x| x == [199, 79, 39, 128]));
    let pair = ManagedRgba8Image::from_rgba8(
        &account,
        managed(&account, &[0, 20, 100, 255, 1, 30, 200, 255]),
        2,
        1,
        limits(),
    )
    .unwrap();
    let reduced = lanczos(&account, &pair, 1, 1, limits()).unwrap();
    assert_eq!(reduced.bytes().bytes(), [1, 25, 150, 255]);
    // Vertical-only uses the same symmetric kernel with independent strides.
    let vertical = ManagedRgba8Image::from_rgba8(
        &account,
        managed(&account, pair.bytes().bytes()),
        1,
        2,
        limits(),
    )
    .unwrap();
    assert_eq!(
        lanczos(&account, &vertical, 1, 1, limits())
            .unwrap()
            .bytes()
            .bytes(),
        [1, 25, 150, 255]
    );
}

#[test]
fn two_axis_order_and_capacity_failure_keep_source_and_release_temporaries() {
    let account = host(65536);
    for (iw, ih, ow, oh) in [(2, 8, 3, 2), (8, 2, 2, 3)] {
        let bytes = [40, 80, 120, 255].repeat(iw * ih);
        let source = ManagedRgba8Image::from_rgba8(
            &account,
            managed(&account, &bytes),
            iw as u32,
            ih as u32,
            limits(),
        )
        .unwrap();
        let resized = lanczos(&account, &source, ow, oh, limits()).unwrap();
        assert_eq!(
            resized.bytes().bytes(),
            [40, 80, 120, 255].repeat((ow * oh) as usize)
        );
        assert_eq!(
            account.usage().unwrap().allocated_bytes(),
            bytes.len() + (ow * oh * 4) as usize
        );
    }
    assert_eq!(account.usage().unwrap().committed_bytes(), 0);
    let small = host(8);
    let source =
        ManagedRgba8Image::from_rgba8(&small, managed(&small, &[1, 2, 3, 255]), 1, 1, limits())
            .unwrap();
    assert!(matches!(
        lanczos(&small, &source, 2, 2, limits()),
        Err(ImageInputError::Host(HostMemoryError::Capacity { .. }))
    ));
    assert_eq!(source.bytes().bytes(), [1, 2, 3, 255]);
    assert_eq!(small.usage().unwrap().committed_bytes(), 4);
    assert!(lanczos(&account, &source, 2, 2, limits()).is_err());
}

#[test]
fn explicit_rgb_resize_keeps_transparent_color_and_uses_the_shared_physical_plan() {
    let account = host(65536);
    let image = ManagedRgba8Image::from_rgba8(
        &account,
        managed(&account, &[17, 129, 233, 0].repeat(4 * 3)),
        4,
        3,
        limits(),
    )
    .unwrap();
    let identity = ImageLanczosResizePlan::new(4, 3, 4, 3, limits()).unwrap();
    assert_eq!(identity.input_peak_bytes(&account).unwrap(), 0);
    let same = identity
        .resize_rgb_ignoring_alpha(&account, &image)
        .unwrap();
    assert!(same.bytes().same_region(image.bytes()));
    let plan = ImageLanczosResizePlan::new(4, 3, 2, 2, limits()).unwrap();
    let peak = plan.input_peak_bytes(&account).unwrap();
    let insufficient = account
        .reserve_scope(&[(HostMemoryClass::InputPreprocess, peak - 1)])
        .unwrap();
    assert!(plan
        .resize_rgb_ignoring_alpha(&insufficient.account(), &image)
        .is_err());
    assert_eq!(
        account.usage().unwrap().allocated_bytes(),
        image.bytes().backing_bytes()
    );
    drop(insufficient);
    let exact = account
        .reserve_scope(&[(HostMemoryClass::InputPreprocess, peak)])
        .unwrap();
    let resized = plan
        .resize_rgb_ignoring_alpha(&exact.account(), &image)
        .unwrap();
    assert!(resized
        .bytes()
        .bytes()
        .chunks_exact(4)
        .all(|p| p == [17, 129, 233, 255]));
    assert_eq!(
        account.usage().unwrap().allocated_bytes(),
        image.bytes().backing_bytes() + plan.retained_input_bytes(&account).unwrap()
    );
    // The original Qwen alpha-aware route is unchanged.
    assert!(lanczos(&account, &image, 2, 2, limits())
        .unwrap()
        .bytes()
        .bytes()
        .iter()
        .all(|&v| v == 0));
}

#[test]
fn resampling_lanes_match_signed_scalar_taps_in_both_directions() {
    let account = host(1 << 20);
    // Include cropped edge support, negative lobes, long filters, and
    // translucent pixels with differing hidden RGB values.
    for (width, height, out) in [(3, 7, 13), (33, 9, 2), (1, 5, 1), (12, 17, 8)] {
        let source: Vec<u8> = (0..width * height)
            .flat_map(|i| {
                [
                    (i * 71 + 5) as u8,
                    (i * 43 + 127) as u8,
                    if i % 2 == 0 { 255 } else { 0 },
                    [0, 1, 73, 128, 254, 255][i % 6],
                ]
            })
            .collect();
        for horizontal in [false, true] {
            let input = if horizontal { width } else { height };
            let axis = Axis::new(input as u32, out).unwrap();
            let mut table = vec![0; axis.bytes];
            axis.write(&mut table).unwrap();
            let (w, h) = if horizontal {
                (axis.output, height)
            } else {
                (width, axis.output)
            };
            for premultiply in [false, true] {
                let mut actual = account
                    .allocate_zeroed(HostMemoryClass::InputPreprocess, 4 * w * h)
                    .unwrap();
                pass(
                    &source,
                    width,
                    height,
                    &mut actual,
                    &axis,
                    &table,
                    horizontal,
                    premultiply,
                );
                for (index, pixel) in actual.as_ref().chunks_exact(4).enumerate() {
                    let (x, y) = (index % w, index / w);
                    let row = &table[(if horizontal { x } else { y }) * axis.stride..];
                    let field =
                        |n: usize| i32::from_le_bytes(row[n * 4..n * 4 + 4].try_into().unwrap());
                    for (channel, &byte) in pixel.iter().enumerate() {
                        let mut total = UNIT / 2;
                        for tap in 0..field(1) as usize {
                            let pos = field(0) as usize + tap;
                            let offset = 4 * if horizontal {
                                y * width + pos
                            } else {
                                pos * width + x
                            };
                            let mut v = i64::from(source[offset + channel]);
                            if premultiply && channel != 3 {
                                v = (v * i64::from(source[offset + 3]) + 127) / 255;
                            }
                            total += v * i64::from(field(tap + 2));
                        }
                        assert_eq!(byte, (total >> FRACTION_BITS).clamp(0, 255) as u8);
                    }
                }
            }
        }
    }
    assert_eq!(account.usage().unwrap().committed_bytes(), 0);
}
