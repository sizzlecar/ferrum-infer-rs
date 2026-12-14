//! Reference files are loaded once per path before timing. An upload contains
//! ordered indices into this table. Repetitions and multipart parts only clone
//! the Bytes owner, including when the same file appears twice in one request.

use super::{ImageBenchmarkConfig, ImageBenchmarkEndpoint, ImageSampleReferences};
use anyhow::{ensure, Context};
use bytes::Bytes;
use ferrum_bench_core::images::{
    validate_reference_png, ImageDataset, ImageSample, ValidatedImage,
};
use std::{collections::BTreeMap, fs::File, io::Read, path::Path};

pub(super) struct PreparedReferences {
    pub(super) entries: Vec<PreparedReference>,
    pub(super) samples: Vec<ImageSampleReferences>,
    pub(super) retained: usize,
}

impl PreparedReferences {
    pub(super) fn load(
        dataset: &mut ImageDataset,
        config: &ImageBenchmarkConfig,
    ) -> anyhow::Result<Self> {
        let mut paths = BTreeMap::new();
        let mut entries: Vec<PreparedReference> = Vec::new();
        let mut samples = Vec::with_capacity(dataset.samples.len());
        let mut retained = 0usize;
        for sample in &mut dataset.samples {
            let mode = sample.mode.as_mut().unwrap_or(&mut dataset.mode);
            let mut indices = Vec::with_capacity(mode.references().len());
            let mut encoded_bytes = 0usize;
            for (position, image) in mode.references_mut().iter_mut().enumerate() {
                let remaining = config.maximum_request_reference_image_bytes - encoded_bytes;
                let index = if let Some(&index) = paths.get(&image.path) {
                    index
                } else {
                    // Bound the allocation before reading a new file, even for
                    // the last reference in a partially prepared request.
                    let prepared =
                        PreparedReference::load(&image.path, config, remaining, retained)
                            .with_context(|| {
                                format!(
                                    "sample {} reference {} ({})",
                                    sample.id,
                                    position + 1,
                                    image.path.display()
                                )
                            })?;
                    retained += prepared.png.len();
                    let index = entries.len();
                    paths.insert(image.path.clone(), index);
                    entries.push(prepared);
                    index
                };
                let reference = &entries[index];
                ensure!(
                    reference.png.len() <= remaining,
                    "sample {} reference {} exceeds --maximum-request-reference-image-bytes ({remaining} bytes remaining)",
                    sample.id,
                    position + 1
                );
                encoded_bytes += reference.png.len();
                let actual = &reference.identity.png_sha256;
                ensure!(
                    image
                        .encoded_sha256
                        .as_ref()
                        .is_none_or(|expected| expected == actual),
                    "sample {} reference {} PNG SHA-256 differs from the dataset declaration",
                    sample.id,
                    position + 1
                );
                image.encoded_sha256.get_or_insert_with(|| actual.clone());
                indices.push(index);
            }
            samples.push(ImageSampleReferences {
                indices,
                encoded_bytes,
            });
        }
        Ok(Self {
            entries,
            samples,
            retained,
        })
    }

    pub(super) fn for_sample(&self, index: usize) -> Option<SampleReferences<'_>> {
        let indices = &self.samples[index].indices;
        (!indices.is_empty()).then_some(SampleReferences {
            entries: &self.entries,
            indices,
        })
    }
}

pub(super) struct PreparedReference {
    pub(super) identity: ValidatedImage,
    png: Bytes,
}

impl PreparedReference {
    pub(super) fn encoded_png(&self) -> Bytes {
        self.png.clone()
    }

    fn load(
        path: &Path,
        config: &ImageBenchmarkConfig,
        request_remaining: usize,
        retained: usize,
    ) -> anyhow::Result<Self> {
        let mut file = File::open(path).context("open reference PNG")?;
        let metadata = file.metadata().context("inspect reference PNG")?;
        ensure!(metadata.is_file(), "reference image must be a regular file");
        for (remaining, option) in [
            (
                config.maximum_reference_image_bytes,
                "--maximum-reference-image-bytes",
            ),
            (request_remaining, "--maximum-request-reference-image-bytes"),
            (
                config.maximum_total_reference_image_bytes - retained,
                "--maximum-total-reference-image-bytes",
            ),
        ] {
            ensure!(
                metadata.len() <= remaining as u64,
                "reference PNG ({} bytes) exceeds {option} ({remaining} bytes remaining)",
                metadata.len()
            );
        }
        let mut png = Vec::new();
        png.try_reserve_exact(metadata.len() as usize)
            .context("reserve bounded reference PNG")?;
        png.resize(metadata.len() as usize, 0);
        file.read_exact(&mut png)
            .context("read bounded reference PNG")?;
        ensure!(
            file.read(&mut [0])? == 0,
            "reference PNG grew during preflight"
        );
        let mut limits = config.limits.clone();
        limits.maximum_png_bytes = config.maximum_reference_image_bytes;
        let identity = validate_reference_png(&png, &limits)?;
        Ok(Self {
            identity,
            png: Bytes::from(png),
        })
    }
}

pub(super) struct SampleReferences<'a> {
    entries: &'a [PreparedReference],
    indices: &'a [usize],
}

impl<'a> SampleReferences<'a> {
    /// The Comfy adapter rejects multi-image datasets during config validation.
    pub(super) fn single(&self) -> &'a PreparedReference {
        let [index] = self.indices else {
            unreachable!("validated single-image adapter")
        };
        &self.entries[*index]
    }

    pub(super) fn form(
        &self,
        endpoint: &ImageBenchmarkEndpoint,
        sample: &ImageSample,
    ) -> Result<reqwest::multipart::Form, reqwest::Error> {
        let mut form = reqwest::multipart::Form::new()
            .text("model", endpoint.model.clone())
            .text("prompt", sample.prompt.clone())
            .text("seed", sample.seed.to_string())
            .text("size", format!("{}x{}", sample.width, sample.height))
            .text("n", "1")
            .text("response_format", "b64_json");
        let multiple = self.indices.len() > 1;
        for (position, &index) in self.indices.iter().enumerate() {
            let png = self.entries[index].encoded_png();
            let len = png.len() as u64;
            let part = reqwest::multipart::Part::stream_with_length(reqwest::Body::from(png), len)
                .file_name(if multiple {
                    format!("reference-{}.png", position + 1)
                } else {
                    "reference.png".to_owned()
                })
                .mime_str("image/png")?;
            form = form.part(if multiple { "image[]" } else { "image" }, part);
        }
        if let Some(steps) = sample.num_inference_steps {
            form = form.text("num_inference_steps", steps.to_string());
        }
        Ok(form)
    }
}

#[cfg(test)]
mod tests;
