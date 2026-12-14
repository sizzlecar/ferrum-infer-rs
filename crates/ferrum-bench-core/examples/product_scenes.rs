//! Print an ordered bench-images dataset. Redirect stdout beside the input
//! PNGs so the benchmark can resolve their relative paths.
use clap::Parser;
use ferrum_bench_core::images::{
    validate_ferrum_reference_png, ImageDataset, ImageReference, ImageRequestMode,
    ImageResponseLimits, ImageSample,
};
use std::{collections::BTreeSet, error::Error, fs::File, io::Read, path::PathBuf};

#[derive(Parser)]
struct Args {
    /// One shared PNG, or distinct PNGs in one directory, one per scene in order.
    /// Use static RGB8 or RGBA8 up to 33 MiB each, without EXIF or tRNS.
    #[arg(required = true, num_args = 1..=100)]
    images: Vec<PathBuf>,
    /// With one input, take a reproducible prefix of the 100 scenes.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=100))]
    count: Option<u32>,
}

const SETTINGS: [&str; 10] = [
    "on a marble counter in a bakery with fresh croissants",
    "on a wooden desk in a library with an open book",
    "on a stone ledge overlooking snowy mountains",
    "on a picnic blanket in a meadow next to strawberries",
    "on a teak table beside a turquoise swimming pool",
    "on a potting bench in a greenhouse full of ferns",
    "on a tray by a train window overlooking the sea",
    "on a cafe table on a cobblestone street in Paris",
    "on a nightstand beside a vase of tulips",
    "on a workbench in a pottery studio with clay bowls",
];

const LIGHTING: [&str; 10] = [
    "warm sunrise with long shadows",
    "soft overcast daylight",
    "bright noon sun with crisp shadows",
    "cool blue hour with tiny lights in the distance",
    "golden afternoon backlight with a bright rim",
    "diffused morning light through light mist",
    "warm light from a lantern on the left",
    "dappled sunlight with leaf shadows",
    "side lighting from a large softbox on the right",
    "pale pink sunset with a soft reflection",
];

fn scenes(image: ImageReference, count: u32) -> ImageDataset {
    // Cycle the setting first and offset the lighting for each block. Even
    // the first ten requests cover all settings and lighting conditions.
    let samples = (0..count as usize)
        .map(|i| {
            let setting = SETTINGS[i % SETTINGS.len()];
            let light = LIGHTING[(i + i / SETTINGS.len()) % LIGHTING.len()];
            ImageSample {
                id: format!("product-{:03}", i + 1),
                prompt: format!(
                    "Place the product {setting}. Use {light}. Keep the entire product visible, unchanged in shape, color and markings. Realistic product photograph."
                ),
                seed: 42,
                width: 1024,
                height: 1024,
                num_inference_steps: None,
                mode: None,
            }
        })
        .collect();
    ImageDataset {
        schema_version: 2,
        mode: ImageRequestMode::Edit { image },
        samples,
    }
}

fn product_reference(
    path: &std::path::Path,
    seen: &mut BTreeSet<(u32, u32, String)>,
) -> Result<ImageReference, Box<dyn Error>> {
    // Match the default Ferrum edit ingress cap, not the larger response cap.
    let limits = ImageResponseLimits {
        maximum_png_bytes: 33 * 1024 * 1024,
        ..Default::default()
    };
    let file = File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() > limits.maximum_png_bytes as u64 {
        return Err("expected a regular PNG file up to 33 MiB".into());
    }
    let mut bytes = Vec::new();
    file.take(limits.maximum_png_bytes as u64 + 1)
        .read_to_end(&mut bytes)?;
    let png = validate_ferrum_reference_png(&bytes, &limits)?;
    if !seen.insert((png.width, png.height, png.rgba8_sha256)) {
        return Err("distinct input files must have different decoded pixels".into());
    }
    Ok(ImageReference {
        path: path.file_name().ok_or("expected a PNG file name")?.into(),
        encoded_sha256: Some(png.png_sha256),
    })
}

fn dataset(args: Args) -> Result<ImageDataset, Box<dyn Error>> {
    let mut seen = BTreeSet::new();
    let (first, rest) = args.images.split_first().ok_or("missing product PNG")?;
    if !rest.is_empty() && args.count.is_some() {
        return Err("--count is only for a single shared reference".into());
    }
    let count = if rest.is_empty() {
        args.count.unwrap_or(100)
    } else {
        args.images.len() as u32
    };
    let mut data = scenes(product_reference(first, &mut seen)?, count);
    if !rest.is_empty() {
        data.schema_version = 3;
        for (sample, path) in data.samples[1..].iter_mut().zip(rest) {
            if path.parent() != first.parent() {
                return Err("keep all product PNGs in the same directory".into());
            }
            sample.mode = Some(ImageRequestMode::Edit {
                image: product_reference(path, &mut seen)?,
            });
        }
    }
    Ok(data)
}

fn main() -> Result<(), Box<dyn Error>> {
    let dataset = dataset(Args::parse())?;
    dataset.validate(&ImageResponseLimits::default())?;
    serde_json::to_writer_pretty(std::io::stdout().lock(), &dataset)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn product_png_must_fit_ferrum_edit_ingress() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("product.png");
        for (color, trns, accepted) in [
            (png::ColorType::Rgb, false, true),
            (png::ColorType::Rgba, false, true),
            (png::ColorType::Grayscale, false, false),
            (png::ColorType::Rgb, true, false),
        ] {
            let mut encoder = png::Encoder::new(File::create(&path).unwrap(), 1, 1);
            encoder.set_color(color);
            encoder.set_depth(png::BitDepth::Eight);
            if trns {
                encoder.set_trns(vec![0; 6]);
            }
            let mut writer = encoder.write_header().unwrap();
            writer.write_image_data(&vec![42; color.samples()]).unwrap();
            writer.finish().unwrap();
            let bytes = std::fs::read(&path).unwrap();
            ferrum_bench_core::images::validate_reference_png(
                &bytes,
                &ImageResponseLimits::default(),
            )
            .unwrap();
            assert_eq!(
                product_reference(&path, &mut BTreeSet::new()).is_ok(),
                accepted
            );
        }
        File::create(&path)
            .unwrap()
            .set_len(33 * 1024 * 1024 + 1)
            .unwrap();
        assert!(product_reference(&path, &mut BTreeSet::new())
            .unwrap_err()
            .to_string()
            .contains("33 MiB"));
    }

    #[test]
    fn distinct_control_changes_only_the_reference_and_rejects_pixel_duplicates() {
        let dir = tempfile::tempdir().unwrap();
        for (name, color, bytes) in [
            ("a.png", png::ColorType::Rgb, &[1u8, 2, 3][..]),
            ("b.png", png::ColorType::Rgb, &[2, 3, 4][..]),
            ("c.png", png::ColorType::Rgba, &[1, 2, 3, 255][..]),
        ] {
            let mut encoder = png::Encoder::new(File::create(dir.path().join(name)).unwrap(), 1, 1);
            encoder.set_color(color);
            encoder.set_depth(png::BitDepth::Eight);
            encoder
                .write_header()
                .unwrap()
                .write_image_data(bytes)
                .unwrap();
        }
        let parse = |names: &[&str]| {
            Args::parse_from(
                std::iter::once(PathBuf::from("product_scenes"))
                    .chain(names.iter().map(|n| dir.path().join(n))),
            )
        };
        let mut control = dataset(parse(&["a.png", "b.png"])).unwrap();
        control.validate(&ImageResponseLimits::default()).unwrap();
        let mut shared = parse(&["a.png"]);
        shared.count = Some(2);
        let baseline = dataset(shared).unwrap();
        assert!(
            matches!(control.samples[1].mode.take(), Some(ImageRequestMode::Edit { image }) if image.path == PathBuf::from("b.png"))
        );
        control.schema_version = baseline.schema_version;
        assert_eq!(
            control.fingerprint().unwrap(),
            baseline.fingerprint().unwrap()
        );
        assert!(dataset(parse(&["a.png", "c.png"])).is_err());
    }

    #[test]
    fn paired_runs_share_an_ordered_prefix_and_cover_distinct_scenes() {
        let image = ImageReference {
            path: "product.png".into(),
            encoded_sha256: Some("ab".repeat(32)),
        };
        let full = scenes(image.clone(), 100);
        full.validate(&ImageResponseLimits::default()).unwrap();
        let prompts: BTreeSet<_> = full.samples.iter().map(|s| s.prompt.as_str()).collect();
        assert_eq!(prompts.len(), SETTINGS.len() * LIGHTING.len());
        let mut prefix = full;
        prefix.samples.truncate(8);
        assert_eq!(
            prefix.fingerprint().unwrap(),
            scenes(image, 8).fingerprint().unwrap()
        );
    }
}
