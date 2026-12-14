//! Print an ordered, shared-reference bench-images dataset. Redirect stdout
//! beside the input PNG so the benchmark can resolve its relative path.
use clap::Parser;
use ferrum_bench_core::images::{
    validate_ferrum_reference_png, ImageDataset, ImageReference, ImageRequestMode,
    ImageResponseLimits, ImageSample,
};
use std::{error::Error, fs::File, io::Read, path::PathBuf};

#[derive(Parser)]
struct Args {
    /// A static RGB8 or RGBA8 product PNG up to 33 MiB, without EXIF or tRNS.
    image: PathBuf,
    /// Use a reproducible prefix for smaller paired experiments.
    #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(u32).range(1..=100))]
    count: u32,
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

fn product_reference(path: &std::path::Path) -> Result<ImageReference, Box<dyn Error>> {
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
    Ok(ImageReference {
        path: path.file_name().ok_or("expected a PNG file name")?.into(),
        encoded_sha256: Some(validate_ferrum_reference_png(&bytes, &limits)?.png_sha256),
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let dataset = scenes(product_reference(&args.image)?, args.count);
    dataset.validate(&ImageResponseLimits::default())?;
    serde_json::to_writer_pretty(std::io::stdout().lock(), &dataset)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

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
            assert_eq!(product_reference(&path).is_ok(), accepted);
        }
        File::create(&path)
            .unwrap()
            .set_len(33 * 1024 * 1024 + 1)
            .unwrap();
        assert!(product_reference(&path)
            .unwrap_err()
            .to_string()
            .contains("33 MiB"));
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
