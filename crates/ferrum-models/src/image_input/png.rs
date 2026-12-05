use super::*;
use ::png::{BitDepth, ColorType, DecodeOptions, Decoder};
use std::io::Cursor;

/// Allocation-free scheduling hint from the first IHDR. This does not validate
/// CRC, image data, subsequent chunks or decoded pixels, and grants no admission
/// authority. Callers must still use the ordinary strict managed decoder.
pub fn png_dimensions_hint(bytes: &[u8], limits: ImageInputLimits) -> Option<(u32, u32)> {
    let header = bytes.get(..33)?;
    if bytes.len() > limits.maximum_encoded_bytes
        || &header[..8] != b"\x89PNG\r\n\x1a\n"
        || header[8..12] != 13_u32.to_be_bytes()
        || &header[12..16] != b"IHDR"
        || header[24] != 8
        || !matches!(header[25], 2 | 6)
        || header[26..29] != [0, 0, 0]
    {
        return None;
    }
    let width = u32::from_be_bytes(header[16..20].try_into().ok()?);
    let height = u32::from_be_bytes(header[20..24].try_into().ok()?);
    limits.rgba_bytes(width, height).ok()?;
    Some((width, height))
}

pub(super) fn decode(
    host: &HostMemoryAccount,
    encoded: &ManagedHostBytes,
    limits: ImageInputLimits,
) -> ImageInputResult<ManagedRgba8Image> {
    check_input_owner(host, encoded)?;
    if encoded.len() > limits.maximum_encoded_bytes {
        return Err(ImageInputError::Limit("encoded PNG bytes"));
    }
    // Validate framing and IHDR limits before the decoder allocates its codec
    // storage. Every CRC/DEFLATE checksum is independently checked by png.
    let (width, height, color) = inspect(encoded.bytes(), limits)?;
    let mut options = DecodeOptions::default();
    options.set_ignore_text_chunk(true);
    options.set_ignore_iccp_chunk(true);
    let mut decoder = Decoder::new_with_options(Cursor::new(encoded.bytes()), options);
    decoder.set_limits(::png::Limits {
        bytes: limits.decoder_workspace_bytes,
    });
    let mut reader = decoder.read_info()?;
    if reader.info().width != width
        || reader.info().height != height
        || reader.info().bit_depth != BitDepth::Eight
        || reader.info().color_type != color
        || reader.info().trns.is_some()
    {
        return Err(ImageInputError::Unsupported(
            "PNG header/transparency differs from supported RGB/RGBA8",
        ));
    }
    let rgba_len = limits.rgba_bytes(width, height)?;
    let mut output = host.allocate_zeroed(HostMemoryClass::InputPreprocess, rgba_len)?;
    let frame = reader.next_frame(output.as_mut())?;
    if frame.width != width
        || frame.height != height
        || frame.color_type != color
        || frame.bit_depth != BitDepth::Eight
    {
        return Err(ImageInputError::Invalid(
            "decoded frame differs from admitted PNG header",
        ));
    }
    reader.finish()?;
    if color == ColorType::Rgb {
        // Decode RGB into the prefix of the admitted RGBA backing and expand
        // backwards, so no second complete pixel buffer is necessary.
        for pixel in (0..rgba_len / 4).rev() {
            let rgb = [
                output.as_ref()[pixel * 3],
                output.as_ref()[pixel * 3 + 1],
                output.as_ref()[pixel * 3 + 2],
            ];
            output.as_mut()[pixel * 4..pixel * 4 + 4]
                .copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
        }
    }
    Ok(ManagedRgba8Image {
        bytes: output.freeze(),
        width,
        height,
        source_has_alpha: color == ColorType::Rgba,
    })
}

fn inspect(bytes: &[u8], limits: ImageInputLimits) -> ImageInputResult<(u32, u32, ColorType)> {
    let mut dimensions = None;
    visit_chunks(bytes, |kind, data| {
        if dimensions.is_none() {
            if kind != b"IHDR" || data.len() != 13 {
                return Err(ImageInputError::Invalid("PNG must begin with one IHDR"));
            }
            let width = u32::from_be_bytes(data[..4].try_into().unwrap());
            let height = u32::from_be_bytes(data[4..8].try_into().unwrap());
            limits.rgba_bytes(width, height)?;
            let color = match (data[8], data[9]) {
                (8, 2) => ColorType::Rgb,
                (8, 6) => ColorType::Rgba,
                _ => {
                    return Err(ImageInputError::Unsupported(
                        "only 8-bit RGB/RGBA PNG is supported",
                    ))
                }
            };
            dimensions = Some((width, height, color));
        } else if kind == b"IHDR" {
            return Err(ImageInputError::Invalid("duplicate PNG IHDR"));
        }
        if matches!(kind, b"acTL" | b"fcTL" | b"fdAT") {
            return Err(ImageInputError::Unsupported("animated PNG"));
        }
        if kind == b"tRNS" || kind == b"eXIf" {
            return Err(ImageInputError::Unsupported(
                "PNG tRNS/EXIF requires an explicit conversion policy",
            ));
        }
        Ok(())
    })?;
    dimensions.ok_or(ImageInputError::Invalid("missing PNG dimensions"))
}

/// Visit borrowed chunks, establishing exact framing through the sole terminal IEND.
pub(super) fn visit_chunks(
    bytes: &[u8],
    mut visit: impl FnMut(&[u8; 4], &[u8]) -> ImageInputResult<()>,
) -> ImageInputResult<()> {
    let mut rest = bytes
        .strip_prefix(b"\x89PNG\r\n\x1a\n")
        .ok_or(ImageInputError::Unsupported("expected PNG signature"))?;
    loop {
        let header = rest
            .get(..8)
            .ok_or(ImageInputError::Invalid("truncated PNG chunk"))?;
        let count = u32::from_be_bytes(header[..4].try_into().unwrap()) as usize;
        let kind: &[u8; 4] = header[4..].try_into().unwrap();
        let (data, tail) = rest[8..]
            .split_at_checked(count)
            .ok_or(ImageInputError::Invalid("truncated PNG payload"))?;
        rest = tail
            .get(4..)
            .ok_or(ImageInputError::Invalid("truncated PNG checksum"))?;
        visit(kind, data)?;
        if kind == b"IEND" {
            if !data.is_empty() || !rest.is_empty() {
                return Err(ImageInputError::Invalid(
                    "invalid PNG IEND or trailing bytes",
                ));
            }
            return Ok(());
        }
    }
}
