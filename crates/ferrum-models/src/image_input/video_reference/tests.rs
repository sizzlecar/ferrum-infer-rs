use super::*;
use crate::image_input::tests::{host, limits, managed};
use image::codecs::{jpeg::JpegEncoder, webp::WebPEncoder};
use image::{ExtendedColorType, ImageEncoder};

fn exif(tag: u8) -> Vec<u8> {
    // One little-endian TIFF IFD entry, Orientation (SHORT, count 1).
    let mut tiff = b"II\x2a\x00\x08\x00\x00\x00\x01\x00\x12\x01\x03\x00\x01\x00\x00\x00".to_vec();
    tiff.extend([tag, 0, 0, 0, 0, 0, 0, 0]);
    tiff
}

fn jpeg(tag: u8) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut bytes, 95);
    encoder.set_exif_metadata(exif(tag)).unwrap();
    encoder
        .write_image(
            &[
                10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180,
            ],
            3,
            2,
            ExtendedColorType::Rgb8,
        )
        .unwrap();
    bytes
}

fn indexed_png() -> Vec<u8> {
    let mut data = Vec::new();
    let mut encoder = ::png::Encoder::new(&mut data, 2, 1);
    encoder.set_color(::png::ColorType::Indexed);
    encoder.set_depth(::png::BitDepth::One);
    encoder.set_palette(&[255, 0, 0, 0, 255, 0]);
    encoder.set_trns(&[0, 192]);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&[0b0100_0000]).unwrap();
    writer.finish().unwrap();
    data
}

fn webp() -> Vec<u8> {
    let mut data = Vec::new();
    WebPEncoder::new_lossless(&mut data)
        .write_image(&[3, 4, 5, 6, 7, 8, 9, 10], 2, 1, ExtendedColorType::Rgba8)
        .unwrap();
    data
}

#[test]
fn jpeg_exif_orientations_match_pixels_layout_and_host_admission() {
    let memory = host(1 << 20);
    let plain = decode(&memory, &managed(&memory, &jpeg(1)), limits()).unwrap();
    let maps = [
        [0, 1, 2, 3, 4, 5],
        [2, 1, 0, 5, 4, 3],
        [5, 4, 3, 2, 1, 0],
        [3, 4, 5, 0, 1, 2],
        [0, 3, 1, 4, 2, 5],
        [3, 0, 4, 1, 5, 2],
        [5, 2, 4, 1, 3, 0],
        [2, 5, 1, 4, 0, 3],
    ];
    for (n, map) in maps.iter().enumerate() {
        let wire = jpeg(n as u8 + 1);
        let transpose = n >= 4;
        let expected = if transpose { (2, 3) } else { (3, 2) };
        let layout = video_reference_layout_hint(&wire, limits()).unwrap();
        assert_eq!(
            (layout.width, layout.height, layout.needs_transpose),
            (expected.0, expected.1, transpose)
        );
        let image = decode(&memory, &managed(&memory, &wire), limits()).unwrap();
        assert_eq!((image.width(), image.height()), expected);
        assert!(!image.source_has_alpha());
        for (pixel, source) in image.bytes().bytes().chunks_exact(4).zip(map) {
            assert_eq!(
                pixel,
                &plain.bytes().bytes()[source * 4..source * 4 + 4],
                "EXIF {}",
                n + 1
            );
        }
    }
    let bytes = jpeg(6);
    let bytes_per_raster = 2 * 3 * 4;
    let short = host(bytes.len() + 2 * bytes_per_raster - 1);
    let encoded = managed(&short, &bytes);
    assert!(matches!(
        decode(&short, &encoded, limits()),
        Err(ImageInputError::Host(_))
    ));
    assert_eq!(short.usage().unwrap().committed_bytes(), bytes.len());
}

#[test]
fn webp_rgba_and_indexed_png_keep_color_transparency_and_exact_host_bound() {
    for (bytes, expected) in [
        (webp(), [3, 4, 5, 6, 7, 8, 9, 10]),
        (indexed_png(), [255, 0, 0, 0, 0, 255, 0, 192]),
    ] {
        let account = host(bytes.len() + 8);
        let encoded = managed(&account, &bytes);
        let image = decode(&account, &encoded, limits()).unwrap();
        assert_eq!(image.bytes().bytes(), expected);
        assert!(image.source_has_alpha());
        drop((image, encoded));
        assert_eq!(account.usage().unwrap().committed_bytes(), 0);
    }
}

#[test]
fn normalizes_grayscale16_png_and_keeps_rgb8_identical_to_strict_decoder() {
    let mut gray = Vec::new();
    let mut enc = ::png::Encoder::new(&mut gray, 2, 1);
    enc.set_color(::png::ColorType::Grayscale);
    enc.set_depth(::png::BitDepth::Sixteen);
    let mut w = enc.write_header().unwrap();
    w.write_image_data(&[0xfe, 0x00, 0x30, 0xff]).unwrap();
    w.finish().unwrap();
    let account = host(1 << 20);
    assert_eq!(
        decode(&account, &managed(&account, &gray), limits())
            .unwrap()
            .bytes()
            .bytes(),
        [0xfe, 0xfe, 0xfe, 255, 0x30, 0x30, 0x30, 255]
    );
    let mut rgb = Vec::new();
    image::codecs::png::PngEncoder::new(&mut rgb)
        .write_image(&[1, 2, 3, 11, 12, 13], 2, 1, ExtendedColorType::Rgb8)
        .unwrap();
    let encoded = managed(&account, &rgb);
    let strict = ManagedRgba8Image::decode_png(&account, &encoded, limits()).unwrap();
    let flexible = decode(&account, &encoded, limits()).unwrap();
    assert_eq!(strict.bytes().bytes(), flexible.bytes().bytes());
    assert_eq!(strict.source_has_alpha(), flexible.source_has_alpha());
}

#[test]
fn rejects_unknown_animation_corrupt_framing_and_resource_excess() {
    let account = host(1 << 20);
    assert!(matches!(
        decode(&account, &managed(&account, b"not an image"), limits()),
        Err(ImageInputError::Unsupported(
            "expected a JPEG, PNG or WebP reference image"
        ))
    ));
    let mut apng = Vec::new();
    let mut enc = ::png::Encoder::new(&mut apng, 1, 1);
    enc.set_animated(2, 0).unwrap();
    let mut writer = enc.write_header().unwrap();
    writer.write_image_data(&[0]).unwrap();
    writer.write_image_data(&[1]).unwrap();
    writer.finish().unwrap();
    assert!(matches!(
        decode(&account, &managed(&account, &apng), limits()),
        Err(ImageInputError::Unsupported("animated reference images"))
    ));
    let mut trailing = indexed_png();
    trailing.extend_from_slice(&trailing[trailing.len() - 12..].to_vec());
    assert!(decode(&account, &managed(&account, &trailing), limits()).is_err());
    for bytes in [jpeg(1), webp(), indexed_png()] {
        let encoded = managed(&account, &bytes);
        for cap in [
            ImageInputLimits::new(bytes.len() - 1, 100, 10, 10, 1 << 20).unwrap(),
            ImageInputLimits::new(bytes.len(), 1, 10, 10, 1 << 20).unwrap(),
            ImageInputLimits::new(bytes.len(), 100, 1, 10, 1 << 20).unwrap(),
            ImageInputLimits::new(bytes.len(), 100, 10, 10, 1).unwrap(),
        ] {
            assert!(matches!(
                decode(&account, &encoded, cap),
                Err(ImageInputError::Limit(_))
            ));
            assert!(video_reference_layout_hint(&bytes, cap).is_none());
        }
        assert!(decode(
            &account,
            &managed(&account, &bytes[..bytes.len() / 2]),
            limits()
        )
        .is_err());
        assert_eq!(account.usage().unwrap().committed_bytes(), bytes.len());
    }
}

#[test]
fn progressive_jpeg_bounds_coefficients_before_decoding() {
    // A 32x48 solid RGB(123,56,81) PPM encoded with libjpeg-turbo cjpeg -progressive -quality 70.
    let bytes = include_bytes!("progressive.jpg");
    let account = host(1 << 20);
    let encoded = managed(&account, bytes);
    let image = decode(&account, &encoded, limits()).unwrap();
    assert_eq!((image.width(), image.height()), (32, 48));
    for (actual, expected) in image.bytes().bytes()[..4].iter().zip([123i16, 56, 81, 255]) {
        assert!((i16::from(*actual) - expected).abs() <= 3);
    }
    let cap = ImageInputLimits::new(4096, 4096, 64, 64, 4096).unwrap();
    assert!(matches!(
        decode(&account, &encoded, cap),
        Err(ImageInputError::Limit("JPEG decoder workspace"))
    ));
}
