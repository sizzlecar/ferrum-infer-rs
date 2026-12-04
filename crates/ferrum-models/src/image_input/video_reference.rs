//! Video references accept static JPEG, PNG and WebP. Inspect the encoded
//! dimensions before requesting output storage from the shared Host account.
use super::*;
use ferrum_runtime::ManagedHostBuffer;
use image::{imageops, metadata::Orientation};
use std::io::Cursor;
use zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
use zune_jpeg::JpegDecoder;

const CORRUPT_JPEG: ImageInputError =
    ImageInputError::Invalid("invalid or corrupt JPEG reference image");
const CORRUPT_PNG: ImageInputError =
    ImageInputError::Invalid("invalid or corrupt PNG reference image");
const CORRUPT_WEBP: ImageInputError =
    ImageInputError::Invalid("invalid or corrupt WebP reference image");
const ANIMATED: ImageInputError = ImageInputError::Unsupported("animated reference images");

type Input<'a> = Cursor<&'a [u8]>;
enum Codec<'a> {
    Jpeg(Box<JpegDecoder<ZCursor<&'a [u8]>>>),
    Png(Box<::png::Reader<Input<'a>>>),
    WebP(Box<image_webp::WebPDecoder<Input<'a>>>),
}

struct Reference<'a> {
    codec: Codec<'a>,
    width: u32,
    height: u32,
    orientation: Orientation,
    channels: usize,
}

impl<'a> Reference<'a> {
    fn open(bytes: &'a [u8], limits: ImageInputLimits) -> ImageInputResult<Self> {
        if bytes.len() > limits.maximum_encoded_bytes {
            return Err(ImageInputError::Limit("encoded reference image bytes"));
        }
        let reference = match image::guess_format(bytes).ok() {
            Some(image::ImageFormat::Jpeg) => Self::jpeg(bytes, limits)?,
            Some(image::ImageFormat::Png) => Self::png(bytes, limits)?,
            Some(image::ImageFormat::WebP) => Self::webp(bytes, limits)?,
            _ => {
                return Err(ImageInputError::Unsupported(
                    "expected a JPEG, PNG or WebP reference image",
                ))
            }
        };
        limits.rgba_bytes(reference.width, reference.height)?;
        let (w, h) = reference.display_dimensions();
        limits.rgba_bytes(w, h)?;
        Ok(reference)
    }

    fn jpeg(bytes: &'a [u8], limits: ImageInputLimits) -> ImageInputResult<Self> {
        if bytes.len() > limits.decoder_workspace_bytes {
            return Err(ImageInputError::Limit("JPEG decoder workspace"));
        }
        // Read the SOF dimensions first. zune reports its own configurable axis
        // cap as a generic format error. Apply our typed limit before raster decode.
        let options = DecoderOptions::default()
            .set_max_width(usize::from(u16::MAX))
            .set_max_height(usize::from(u16::MAX))
            .set_strict_mode(true)
            .jpeg_set_out_colorspace(ColorSpace::RGB);
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
        decoder.decode_headers().map_err(jpeg_error)?;
        let (w, h) = decoder.dimensions().ok_or(CORRUPT_JPEG)?;
        limits.rgba_bytes(w as u32, h as u32)?;
        let info = decoder.info().ok_or(CORRUPT_JPEG)?;
        // zune keeps i16 coefficient blocks for every component of a progressive
        // frame. Sequential decoding uses MCU rows. Allow for 4x4 sampling MCU
        // padding when bounding the dominant codec working set.
        let rows = if info.sof.is_progressive() {
            h.next_multiple_of(32)
        } else {
            32
        };
        let coefficients = (w.next_multiple_of(32) as u64)
            * (rows as u64)
            * u64::from(info.components)
            * size_of::<i16>() as u64;
        if coefficients > limits.decoder_workspace_bytes as u64 {
            return Err(ImageInputError::Limit("JPEG decoder workspace"));
        }
        let orientation = orientation(decoder.exif().map(Vec::as_slice));
        // Grayscale JPEGs can retain their native single channel.
        let channels = decoder
            .output_colorspace()
            .ok_or(CORRUPT_JPEG)?
            .num_components();
        Ok(Self {
            codec: Codec::Jpeg(Box::new(decoder)),
            width: w as u32,
            height: h as u32,
            orientation,
            channels,
        })
    }

    fn png(bytes: &'a [u8], limits: ImageInputLimits) -> ImageInputResult<Self> {
        let mut display_orientation = Orientation::NoTransforms;
        super::png::visit_chunks(bytes, |kind, payload| {
            match kind {
                b"acTL" | b"fcTL" | b"fdAT" => return Err(ANIMATED),
                b"eXIf" => display_orientation = orientation(Some(payload)),
                _ => (),
            }
            Ok(())
        })?;
        let mut opts = ::png::DecodeOptions::default();
        opts.set_ignore_text_chunk(true);
        opts.set_ignore_iccp_chunk(true);
        let mut decoder = ::png::Decoder::new_with_options(Cursor::new(bytes), opts);
        decoder.set_limits(::png::Limits {
            bytes: limits.decoder_workspace_bytes,
        });
        decoder.set_transformations(::png::Transformations::normalize_to_color8());
        let info = decoder.read_header_info().map_err(png_error)?;
        limits.rgba_bytes(info.width, info.height)?;
        let reader = decoder.read_info().map_err(png_error)?;
        let info = reader.info();
        if info.animation_control.is_some() {
            return Err(ANIMATED);
        }
        let (width, height) = (info.width, info.height);
        let orientation = display_orientation;
        let channels = reader.output_color_type().0.samples();
        Ok(Self {
            codec: Codec::Png(Box::new(reader)),
            width,
            height,
            orientation,
            channels,
        })
    }

    fn webp(bytes: &'a [u8], limits: ImageInputLimits) -> ImageInputResult<Self> {
        if bytes.len() > limits.decoder_workspace_bytes {
            return Err(ImageInputError::Limit("WebP decoder workspace"));
        }
        let mut decoder = image_webp::WebPDecoder::new(Cursor::new(bytes)).map_err(webp_error)?;
        if decoder.is_animated() {
            return Err(ANIMATED);
        }
        let (width, height) = decoder.dimensions();
        // Lossless and alpha decoding may need a complete second RGBA raster
        // within the codec. The codec also limits reads of ancillary metadata.
        if limits.rgba_bytes(width, height)? > limits.decoder_workspace_bytes {
            return Err(ImageInputError::Limit("WebP decoder workspace"));
        }
        // Verify the actual coded frame agrees with the optional VP8X canvas.
        // The codec otherwise detects a lossy frame mismatch after allocating it.
        check_webp_frame(bytes, width, height)?;
        decoder.set_memory_limit(limits.decoder_workspace_bytes);
        let orientation = orientation(decoder.exif_metadata().map_err(webp_error)?.as_deref());
        let channels = if decoder.has_alpha() { 4 } else { 3 };
        Ok(Self {
            codec: Codec::WebP(Box::new(decoder)),
            width,
            height,
            orientation,
            channels,
        })
    }

    fn display_dimensions(&self) -> (u32, u32) {
        if swaps_axes(self.orientation) {
            (self.height, self.width)
        } else {
            (self.width, self.height)
        }
    }
}

fn jpeg_error(error: zune_jpeg::errors::DecodeErrors) -> ImageInputError {
    match error {
        zune_jpeg::errors::DecodeErrors::LargeDimensions(_) => {
            ImageInputError::Limit("image dimensions")
        }
        zune_jpeg::errors::DecodeErrors::Unsupported(_) => {
            ImageInputError::Unsupported("JPEG encoding")
        }
        _ => CORRUPT_JPEG,
    }
}
fn png_error(error: ::png::DecodingError) -> ImageInputError {
    if matches!(error, ::png::DecodingError::LimitsExceeded) {
        ImageInputError::Limit("PNG decoder workspace")
    } else {
        CORRUPT_PNG
    }
}
fn webp_error(error: image_webp::DecodingError) -> ImageInputError {
    if matches!(error, image_webp::DecodingError::MemoryLimitExceeded) {
        ImageInputError::Limit("WebP decoder workspace")
    } else {
        CORRUPT_WEBP
    }
}
fn orientation(exif: Option<&[u8]>) -> Orientation {
    exif.and_then(|bytes| {
        Orientation::from_exif_chunk(bytes.strip_prefix(b"Exif\0\0").unwrap_or(bytes))
    })
    .unwrap_or(Orientation::NoTransforms)
}

/// Scheduling hint only. Full decoding still validates the pixel payload.
pub fn video_reference_layout_hint(
    bytes: &[u8],
    limits: ImageInputLimits,
) -> Option<VideoReferenceImageLayout> {
    let image = Reference::open(bytes, limits).ok()?;
    let (width, height) = image.display_dimensions();
    Some(VideoReferenceImageLayout {
        width,
        height,
        needs_transpose: swaps_axes(image.orientation),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoReferenceImageLayout {
    pub width: u32,
    pub height: u32,
    /// Rotation by 90 or 270 degrees needs a second admitted raster during decode.
    pub needs_transpose: bool,
}

fn swaps_axes(orientation: Orientation) -> bool {
    matches!(
        orientation,
        Orientation::Rotate90
            | Orientation::Rotate270
            | Orientation::Rotate90FlipH
            | Orientation::Rotate270FlipH
    )
}

pub(super) fn decode(
    host: &HostMemoryAccount,
    encoded: &ManagedHostBytes,
    limits: ImageInputLimits,
) -> ImageInputResult<ManagedRgba8Image> {
    check_input_owner(host, encoded)?;
    let image = Reference::open(encoded.bytes(), limits)?;
    let (width, height) = image.display_dimensions();
    let rgba_len = limits.rgba_bytes(width, height)?;
    let mut pixels = host.allocate_zeroed(HostMemoryClass::InputPreprocess, rgba_len)?;
    if !(1..=4).contains(&image.channels) {
        return Err(ImageInputError::Unsupported("reference image color layout"));
    }
    let packed = &mut pixels.as_mut()[..rgba_len / 4 * image.channels];
    match image.codec {
        Codec::Jpeg(mut decoder) => decoder.decode_into(packed).map_err(jpeg_error)?,
        Codec::Png(mut reader) => {
            reader.next_frame(packed).map_err(png_error)?;
            reader.finish().map_err(png_error)?;
        }
        Codec::WebP(mut decoder) => decoder.read_image(packed).map_err(webp_error)?,
    }
    if image.channels < 4 {
        let data = pixels.as_mut();
        for index in (0..rgba_len / 4).rev() {
            let i = index * image.channels;
            let v = data[i];
            let rgba = match image.channels {
                1 => [v, v, v, 255],
                2 => [v, v, v, data[i + 1]],
                _ => [v, data[i + 1], data[i + 2], 255],
            };
            data[index * 4..index * 4 + 4].copy_from_slice(&rgba);
        }
    }
    let pixels = orient(host, pixels, image.width, image.height, image.orientation)?;
    Ok(ManagedRgba8Image {
        bytes: pixels.freeze(),
        width,
        height,
        source_has_alpha: matches!(image.channels, 2 | 4),
    })
}

fn orient(
    host: &HostMemoryAccount,
    mut pixels: ManagedHostBuffer,
    width: u32,
    height: u32,
    orientation: Orientation,
) -> ImageInputResult<ManagedHostBuffer> {
    if orientation == Orientation::NoTransforms {
        return Ok(pixels);
    }
    type View<'a> = image::ImageBuffer<image::Rgba<u8>, &'a mut [u8]>;
    let mut view =
        View::from_raw(width, height, pixels.as_mut()).expect("admitted RGBA dimensions");
    match orientation {
        Orientation::NoTransforms => (),
        Orientation::FlipHorizontal => imageops::flip_horizontal_in_place(&mut view),
        Orientation::FlipVertical => imageops::flip_vertical_in_place(&mut view),
        Orientation::Rotate180 => imageops::rotate180_in_place(&mut view),
        other => {
            let mut rotated =
                host.allocate_zeroed(HostMemoryClass::InputPreprocess, view.as_raw().len())?;
            let mut dest = View::from_raw(height, width, rotated.as_mut())
                .expect("transposed RGBA dimensions");
            match other {
                Orientation::Rotate90 | Orientation::Rotate90FlipH => {
                    imageops::rotate90_in(&view, &mut dest)
                }
                _ => imageops::rotate270_in(&view, &mut dest),
            }
            .expect("transposed RGBA dimensions");
            if matches!(
                other,
                Orientation::Rotate90FlipH | Orientation::Rotate270FlipH
            ) {
                imageops::flip_horizontal_in_place(&mut dest);
            }
            return Ok(rotated);
        }
    }
    Ok(pixels)
}

fn check_webp_frame(bytes: &[u8], width: u32, height: u32) -> ImageInputResult<()> {
    let riff_len = bytes.get(4..8).ok_or(CORRUPT_WEBP)?;
    if u64::from(u32::from_le_bytes(riff_len.try_into().unwrap())) + 8 != bytes.len() as u64 {
        return Err(CORRUPT_WEBP);
    }
    let mut chunks = &bytes[12..];
    let mut found = false;
    while !chunks.is_empty() {
        let header = chunks.get(..8).ok_or(CORRUPT_WEBP)?;
        let len = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
        let (payload, rest) = chunks[8..].split_at_checked(len).ok_or(CORRUPT_WEBP)?;
        chunks = rest.get(len % 2..).ok_or(CORRUPT_WEBP)?;
        let dimensions = match &header[..4] {
            b"VP8 " => {
                let frame = payload.get(6..10).ok_or(CORRUPT_WEBP)?;
                let axis = |a: u8, b: u8| u32::from(u16::from_le_bytes([a, b]) & 0x3fff);
                (axis(frame[0], frame[1]), axis(frame[2], frame[3]))
            }
            b"VP8L" => {
                let bits =
                    u32::from_le_bytes(payload.get(1..5).ok_or(CORRUPT_WEBP)?.try_into().unwrap());
                ((bits & 0x3fff) + 1, ((bits >> 14) & 0x3fff) + 1)
            }
            b"ANIM" | b"ANMF" => return Err(ANIMATED),
            _ => continue,
        };
        if found || dimensions != (width, height) {
            return Err(CORRUPT_WEBP);
        }
        found = true;
    }
    if !found {
        return Err(CORRUPT_WEBP);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
