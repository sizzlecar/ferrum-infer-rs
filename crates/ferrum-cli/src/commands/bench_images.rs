//! Bounded, ordered image HTTP benchmarking. Does not change server capacity.
//! The reusable runner is independent of model loading and needs no GPU feature.

use anyhow::{ensure, Context};
use clap::{Args, ValueEnum};
use ferrum_bench_core::images::{
    sha256, ImageDataset, ImageMetrics, ImageRequestPhase, ImageRequestRecord, ImageResponseLimits,
    ImageSampleReferences, ImageSloStatus, ValidatedImage, MAX_REFERENCE_IMAGES_PER_REQUEST,
};
use ferrum_models::qwen_image21::image_input::ImageInputLimits;
use serde::Serialize;
use std::{
    fs::OpenOptions,
    io::{BufWriter, Read, Write},
    num::NonZeroU64,
    path::{Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

mod arrival;
mod capture;
pub use arrival::ImageArrivalMode;
pub use capture::{
    PngCaptureConfig, PngCaptureDurability, PngCaptureFailureKind, PngCaptureRecord,
    PngCaptureResult, PngCaptureSummary,
};
pub use ferrum_bench_core::images::{ImageArrivalPolicy, ImageArrivalRecord};
mod edit;
mod protocol;
pub use protocol::{
    BenchmarkStopReason, ComfyBinding, ComfyCleanupOutcome, ComfyExecutionAuditConfig,
    ComfyExecutionAuditEvidence, ComfyExecutionAuditLimits, ComfyInputValue, ComfyProtocolConfig,
    ComfyProtocolLimits, ComfyRequestEvidence, ComfySteps, ComfyWorkflowSpec,
    ImageEndpointProtocol, ImageProtocolIdentity,
};
mod resources;
mod runner;
pub use resources::{ImageProcessScope, ImageResourceSamplingConfig, ImageResourceWindow};
pub use runner::run_benchmark;
#[cfg(test)]
mod tests;

#[derive(Debug, Clone, Copy, ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InitialServerState {
    Unknown,
    ColdDeclared,
    WarmDeclared,
}

#[derive(Debug, Clone, Args)]
pub struct BenchImagesCommand {
    /// Full OpenAI image URL, or an explicit Comfy origin selected by a protocol
    /// config. Endpoints run sequentially with the identical ordered dataset.
    #[arg(long, required = true)]
    pub endpoint: Vec<String>,
    /// Explicit /v1/images/edits companion, one per endpoint, for v3/v4 mixed
    /// generation/edit datasets. URLs are never inferred by rewriting paths.
    #[arg(long)]
    pub edit_endpoint: Vec<String>,
    /// Optional protocol JSON, one per endpoint. Omitted selects OpenAI images;
    /// Comfy entries use an explicit origin and immutable bound API workflows.
    #[arg(long)]
    pub endpoint_protocol_config: Vec<PathBuf>,
    /// One model alias shared by endpoints, or one per endpoint in the same order.
    #[arg(long, required = true)]
    pub model: Vec<String>,
    /// Fixed server command/version/precision/hardware declaration, one per endpoint.
    /// This is operator evidence, not a server configuration action or verification.
    #[arg(long, required = true)]
    pub server_config: Vec<String>,
    /// JSON {"schema_version":1,"samples":[{"id":"...","prompt":"...",
    /// "seed":1,"width":512,"height":512}]} in fixed request order.
    /// For edits use schema_version 2 and mode={"kind":"edit","image":
    /// {"path":"reference.png"}}. For ordered edits use schema_version 4
    /// and mode={"kind":"edit_many","images":[{"path":"a.png"},{"path":"b.png"}]}.
    /// Image paths are relative to this JSON file.
    #[arg(long)]
    pub dataset: PathBuf,
    /// New JSON report path; an existing file is never overwritten.
    #[arg(long)]
    pub output: PathBuf,
    /// Save every validated PNG (including warmup) under a wholly new directory.
    /// Capture IO is excluded from request E2E but affects paced wall throughput.
    #[arg(long, requires = "maximum_capture_bytes")]
    pub capture_dir: Option<PathBuf>,
    /// Aggregate encoded PNG byte limit; required with --capture-dir. Capture
    /// failures are reported independently and make the final command fail.
    #[arg(long, requires = "capture_dir")]
    pub maximum_capture_bytes: Option<NonZeroU64>,
    /// PNG writes only. The JSON report always uses sync_all.
    #[arg(long, value_enum, requires = "capture_dir")]
    pub capture_durability: Option<PngCaptureDurability>,
    #[arg(long, default_value_t = 8)]
    pub concurrency: usize,
    /// Closed-loop waits for completion. All other modes use an absolute clock
    /// and explicitly count arrivals the client cannot send.
    #[arg(long, value_enum, default_value = "closed-loop")]
    pub arrival_mode: ImageArrivalMode,
    /// Positive interval between planned arrivals; required for fixed-interval.
    #[arg(long)]
    pub arrival_interval_ms: Option<f64>,
    /// Required only for offsets mode. JSON array in dataset order, e.g.
    /// [{"sample_id":"a","offset_ms":0},{"sample_id":"b","offset_ms":138.5}].
    /// Nondecreasing milliseconds from each round start. Ties are allowed.
    /// Optional task_id groups explicit attempts within a round. Use opaque
    /// IDs only. The optional deadline_offset_ms is measured from round start
    /// and is shared by retries. It is used for reporting only. This command
    /// never creates retries or changes the HTTP timeout to meet a deadline.
    /// The file is subject to --maximum-dataset-bytes.
    #[arg(long)]
    pub arrival_offsets: Option<PathBuf>,
    /// Open-loop client bound, including PNG validation/capture. Defaults to
    /// --concurrency; reaching it records an unsent arrival, never a server 429.
    #[arg(long)]
    pub maximum_in_flight: Option<usize>,
    /// Each repetition submits the complete dataset in its original order.
    #[arg(long, default_value_t = 3)]
    pub repetitions: usize,
    /// Complete dataset rounds, recorded separately from measured repetitions.
    #[arg(long, default_value_t = 0)]
    pub warmup_repetitions: usize,
    /// Declared state before warmup/measurement; the client never flushes/restarts servers.
    #[arg(long, value_enum, default_value = "unknown")]
    pub initial_server_state: InitialServerState,
    /// Local Linux server root PID, one per endpoint; samples RSS across every
    /// warmup/measured repetition. Endpoints must use loopback addresses.
    #[arg(long)]
    pub resource_server_pid: Vec<u32>,
    #[arg(long, value_enum, default_value = "process-tree")]
    pub resource_process_scope: ImageProcessScope,
    /// Explicit physical NVIDIA GPU index. Whole-device used memory includes
    /// other processes and driver baseline; repeat for a sum across devices.
    #[arg(long)]
    pub resource_gpu_index: Vec<u32>,
    #[arg(long, default_value_t = 200)]
    pub resource_sample_interval_ms: u64,
    /// Bounded nvidia-smi query deadline. Keep this identical across compared
    /// endpoints; timeouts remain incomplete sampling evidence.
    #[arg(long, default_value_t = 2000, value_parser = clap::value_parser!(u64).range(100..=10_000))]
    pub resource_gpu_query_timeout_ms: u64,
    #[arg(long, default_value_t = 1800)]
    pub timeout_seconds: u64,
    /// Optional predeclared successful-response E2E P99 threshold. Any error violates it.
    #[arg(long)]
    pub latency_slo_p99_ms: Option<f64>,
    #[arg(long, default_value_t = 64 * 1024 * 1024)]
    pub maximum_response_bytes: usize,
    #[arg(long, default_value_t = 48 * 1024 * 1024)]
    pub maximum_png_bytes: usize,
    #[arg(long, default_value_t = 8192)]
    pub maximum_dimension: u32,
    #[arg(long, default_value_t = 16 * 1024 * 1024)]
    pub maximum_pixels: u64,
    #[arg(long, default_value_t = 64 * 1024 * 1024)]
    pub decoder_workspace_bytes: usize,
    #[arg(long, default_value_t = 16 * 1024 * 1024)]
    pub maximum_dataset_bytes: usize,
    /// Per-file encoded PNG limit, loaded/validated before timing.
    /// Decoder dimensions/workspace use the same explicit limits as responses.
    #[arg(long, default_value_t = ImageInputLimits::DEFAULT_MAXIMUM_ENCODED_BYTES)]
    pub maximum_reference_image_bytes: usize,
    /// Per-request image count limit. Set this to the server's supported count.
    #[arg(long, default_value_t = MAX_REFERENCE_IMAGES_PER_REQUEST)]
    pub maximum_reference_images_per_request: usize,
    /// Sum of encoded PNG bytes in one request, counting every repeated input.
    #[arg(long, default_value_t = MAX_REFERENCE_IMAGES_PER_REQUEST * ImageInputLimits::DEFAULT_MAXIMUM_ENCODED_BYTES)]
    pub maximum_request_reference_image_bytes: usize,
    /// Total encoded backing retained by all distinct reference files.
    #[arg(long, default_value_t = 128 * 1024 * 1024)]
    pub maximum_total_reference_image_bytes: usize,
    #[arg(long, default_value_t = 100_000)]
    pub maximum_total_requests: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageBenchmarkEndpoint {
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edit_url: Option<String>,
    pub model: String,
    pub server_config_declaration: String,
    pub protocol: ImageEndpointProtocol,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageBenchmarkConfig {
    pub endpoints: Vec<ImageBenchmarkEndpoint>,
    pub concurrency: usize,
    pub arrival: ImageArrivalPolicy,
    pub maximum_in_flight: Option<usize>,
    pub repetitions: usize,
    pub warmup_repetitions: usize,
    pub initial_server_state: InitialServerState,
    pub timeout_seconds: u64,
    pub latency_slo_p99_ms: Option<f64>,
    pub limits: ImageResponseLimits,
    pub maximum_total_requests: usize,
    pub maximum_reference_image_bytes: usize,
    pub maximum_reference_images_per_request: usize,
    pub maximum_request_reference_image_bytes: usize,
    pub maximum_total_reference_image_bytes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capture: Option<PngCaptureConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_sampling: Option<ImageResourceSamplingConfig>,
}

impl ImageBenchmarkConfig {
    pub fn validate(&self, dataset: &ImageDataset) -> anyhow::Result<()> {
        dataset.validate(&self.limits)?;
        ensure!(
            (1..=MAX_REFERENCE_IMAGES_PER_REQUEST).contains(&self.maximum_reference_images_per_request),
            "maximum reference images per request must be within 1..={MAX_REFERENCE_IMAGES_PER_REQUEST}"
        );
        ensure!(
            self.maximum_request_reference_image_bytes > 0
                && self.maximum_request_reference_image_bytes < isize::MAX as usize,
            "per-request reference image byte limit must fit the host address space"
        );
        ensure!(
            self.maximum_reference_image_bytes > 0
                && self.maximum_reference_image_bytes < isize::MAX as usize,
            "reference image byte limit must fit the host address space"
        );
        ensure!(
            self.maximum_total_reference_image_bytes > 0
                && self.maximum_total_reference_image_bytes < isize::MAX as usize,
            "total reference image byte limit must fit the host address space"
        );
        if let Some(capture) = &self.capture {
            capture.validate()?;
        }
        if let Some(resources) = &self.resource_sampling {
            resources.validate(&self.endpoints)?;
        }
        ensure!(
            !self.endpoints.is_empty() && self.endpoints.len() <= 16,
            "need 1..=16 endpoints"
        );
        ensure!(
            (1..=1024).contains(&self.concurrency),
            "concurrency must be within 1..=1024"
        );
        self.arrival.validate(dataset)?;
        if let Some(maximum) = self.maximum_in_flight {
            ensure!(
                self.arrival.is_open_loop(),
                "maximum-in-flight applies only to open-loop arrivals"
            );
            ensure!(
                (1..=1024).contains(&maximum),
                "maximum-in-flight must be within 1..=1024"
            );
        }
        ensure!(self.repetitions > 0, "repetitions must be positive");
        ensure!(
            (1..=86_400).contains(&self.timeout_seconds),
            "timeout must be within 1..=86400 seconds"
        );
        ensure!(
            self.maximum_total_requests > 0 && self.maximum_total_requests <= 1_000_000,
            "maximum total requests must be within 1..=1000000"
        );
        let total = self
            .repetitions
            .checked_add(self.warmup_repetitions)
            .and_then(|n| n.checked_mul(dataset.samples.len()))
            .and_then(|n| n.checked_mul(self.endpoints.len()));
        ensure!(
            total.is_some_and(|n| n <= self.maximum_total_requests),
            "total request count exceeds limit"
        );
        if let Some(limit) = self.latency_slo_p99_ms {
            ensure!(
                limit.is_finite() && limit > 0.0,
                "latency SLO must be finite and positive"
            );
        }
        let has_generation = dataset
            .samples
            .iter()
            .any(|sample| sample.effective_mode(&dataset.mode).is_generate());
        let most_references = dataset
            .samples
            .iter()
            .map(|sample| sample.effective_mode(&dataset.mode).references().len())
            .max()
            .unwrap_or_default();
        ensure!(
            most_references <= self.maximum_reference_images_per_request,
            "dataset includes {most_references} references in one request, exceeding the configured limit of {}",
            self.maximum_reference_images_per_request
        );
        let has_edit = most_references > 0;
        for endpoint in &self.endpoints {
            ensure!(
                !endpoint.protocol.is_comfy() || most_references <= 1,
                "Comfy supports only one reference per edit. Use an OpenAI images endpoint for edit_many"
            );
            let url = validate_endpoint_url(&endpoint.url)?;
            let edit_url = endpoint
                .edit_url
                .as_deref()
                .map(validate_endpoint_url)
                .transpose()?;
            if !endpoint.protocol.is_comfy() && has_generation && has_edit {
                ensure!(
                    edit_url.is_some() && url.path().ends_with("/v1/images/generations"),
                    "mixed datasets require explicit generation and edit endpoints"
                );
            }
            if !endpoint.protocol.is_comfy() && has_edit {
                ensure!(
                    edit_url
                        .as_ref()
                        .unwrap_or(&url)
                        .path()
                        .ends_with("/v1/images/edits"),
                    "edit mode requires an explicit /v1/images/edits endpoint"
                );
            }
            ensure!(
                !endpoint.model.is_empty() && endpoint.model.len() <= 512,
                "model alias must contain 1..=512 bytes"
            );
            ensure!(
                !endpoint.server_config_declaration.is_empty()
                    && endpoint.server_config_declaration.len() <= 65536,
                "server configuration declaration must contain 1..=65536 bytes"
            );
        }
        Ok(())
    }
}

fn validate_endpoint_url(value: &str) -> anyhow::Result<reqwest::Url> {
    let url = reqwest::Url::parse(value).context("invalid endpoint URL")?;
    ensure!(
        matches!(url.scheme(), "http" | "https")
            && url.host_str().is_some()
            && url.username().is_empty()
            && url.password().is_none()
            && url.query().is_none()
            && url.fragment().is_none(),
        "endpoint requires HTTP(S), host and no credentials/query/fragment"
    );
    Ok(url)
}

#[derive(Debug, Serialize)]
pub struct ImageBenchmarkRepetition {
    pub phase: ImageRequestPhase,
    pub repetition: usize,
    pub metrics: ImageMetrics,
    /// Per-task diagnostics for offset replay. HTTP metrics above count attempts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delivery: Option<ferrum_bench_core::images::ImageDeliveryDiagnostics>,
    /// First send to final body receipt; overlaps local validation, excludes its tail.
    /// Not an isolated network-only/server-only throughput measurement.
    pub http_completion_span_seconds: f64,
    pub successful_images_per_http_completion_second: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resources: Option<ImageResourceWindow>,
}

#[derive(Debug, Serialize)]
pub struct ImageEndpointReport {
    pub endpoint_index: usize,
    pub protocol: ImageProtocolIdentity,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub protocol_requests: Vec<ComfyRequestEvidence>,
    pub repetitions: Vec<ImageBenchmarkRepetition>,
    pub measured: ImageMetrics,
    pub measured_workloads: Vec<ferrum_bench_core::images::ImageWorkloadMetrics>,
    pub requests: Vec<ImageRequestRecord>,
    pub arrivals: Vec<ImageArrivalRecord>,
    /// Matched to requests by sample_index, phase and repetition, never by
    /// response completion order. This endpoint supplies the endpoint index.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub captures: Option<Vec<PngCaptureRecord>>,
}

#[derive(Debug, Serialize)]
pub struct ImageBenchmarkReport {
    pub schema_version: u32,
    /// False after graceful cancellation or an unproven remote retirement.
    /// Every remaining planned sample is recorded as not dispatched.
    pub complete: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<BenchmarkStopReason>,
    pub client_version: String,
    pub started_unix_ms: u128,
    pub configuration: ImageBenchmarkConfig,
    pub dataset_sha256: String,
    pub dataset_file_sha256: Option<String>,
    pub dataset: ImageDataset,
    /// Complete validation of the actual shared upload. Not the local path or
    /// an assumed equality of noise/model behavior between implementations.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_image: Option<ValidatedImage>,
    /// Distinct retained references. Per-sample indices identify planned uploads.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub reference_images: Vec<ValidatedImage>,
    /// Legacy v1-v3 mapping. Each entry is a single reference or null.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub sample_reference_indices: Vec<Option<usize>>,
    /// v4 ordered mapping for all planned samples, including generation.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub sample_references: Vec<ImageSampleReferences>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retained_reference_image_bytes: Option<usize>,
    pub endpoints: Vec<ImageEndpointReport>,
    pub evidence: ImageEvidenceScope,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capture: Option<PngCaptureSummary>,
}

#[derive(Debug, Serialize)]
pub struct ImageEvidenceScope {
    pub server_capacity_changed_by_client: bool,
    pub server_configuration_verified: bool,
    pub dispatch_order: &'static str,
    pub latency_scope: &'static str,
    pub throughput_scope: &'static str,
    pub pixel_validation_scope: &'static str,
    pub quality_status: &'static str,
    pub g3_status: &'static str,
    pub throughput_target_status: &'static str,
    pub peak_device_memory_bytes: Option<u64>,
    pub peak_host_memory_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_sampling_complete: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_peak_scope: Option<&'static str>,
}

impl Default for ImageEvidenceScope {
    fn default() -> Self {
        Self {
            server_capacity_changed_by_client: false, server_configuration_verified: false,
            dispatch_order: "dataset order at client admission; network/server arrival order is not guaranteed",
            latency_scope: "successful validated responses: send start to full HTTP body reception, excludes local PNG validation",
            throughput_scope: "successful validated images divided by measured wall time including errors and local validation; warmup excluded",
            pixel_validation_scope: "PNG CRC/Adler, full decode and exact dimensions; RGBA8 integer values are finite, pre-encoding floats and prompt quality are not assessed",
            quality_status: "not_evaluated", g3_status: "not_evaluated",
            throughput_target_status: "not_evaluated", peak_device_memory_bytes: None, peak_host_memory_bytes: None,
            resource_sampling_complete: None,
            resource_peak_scope: None,
        }
    }
}

pub async fn execute(command: BenchImagesCommand) -> ferrum_types::Result<()> {
    execute_inner(command)
        .await
        .map_err(|e| ferrum_types::FerrumError::model(format!("bench-images: {e:#}")))
}

fn read_input(path: &Path, limit: usize, kind: &str) -> anyhow::Result<Vec<u8>> {
    ensure!(
        limit > 0 && limit < isize::MAX as usize,
        "dataset byte limit must fit the host address space"
    );
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .with_context(|| format!("open {kind}"))?
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= limit, "{kind} exceeds byte limit");
    Ok(bytes)
}

async fn execute_inner(command: BenchImagesCommand) -> anyhow::Result<()> {
    let bytes = read_input(
        &command.dataset,
        command.maximum_dataset_bytes,
        "image dataset",
    )?;
    let mut dataset: ImageDataset =
        serde_json::from_slice(&bytes).context("invalid image dataset JSON")?;
    let arrival = command.arrival_mode.policy(
        command.arrival_interval_ms,
        command.arrival_offsets.as_deref(),
        command.maximum_dataset_bytes,
        &dataset,
    )?;
    for mode in std::iter::once(&mut dataset.mode).chain(
        dataset
            .samples
            .iter_mut()
            .filter_map(|sample| sample.mode.as_mut()),
    ) {
        for image in mode.references_mut() {
            if image.path.is_relative() {
                image.path = command
                    .dataset
                    .parent()
                    .unwrap_or_else(|| std::path::Path::new("."))
                    .join(&image.path);
            }
        }
    }
    ensure!(
        command.model.len() == 1 || command.model.len() == command.endpoint.len(),
        "provide one model or one model per endpoint"
    );
    ensure!(
        command.server_config.len() == command.endpoint.len(),
        "provide one server-config declaration per endpoint"
    );
    ensure!(
        command.edit_endpoint.is_empty() || command.edit_endpoint.len() == command.endpoint.len(),
        "provide one edit-endpoint per endpoint for mixed datasets"
    );
    ensure!(
        command.endpoint_protocol_config.is_empty()
            || command.endpoint_protocol_config.len() == command.endpoint.len(),
        "provide one endpoint-protocol-config per endpoint, or omit all for OpenAI images"
    );
    let endpoints = command
        .endpoint
        .iter()
        .enumerate()
        .map(|(index, url)| -> anyhow::Result<ImageBenchmarkEndpoint> {
            Ok(ImageBenchmarkEndpoint {
                url: url.clone(),
                edit_url: command.edit_endpoint.get(index).cloned(),
                model: command.model[if command.model.len() == 1 { 0 } else { index }].clone(),
                server_config_declaration: command.server_config[index].clone(),
                protocol: command
                    .endpoint_protocol_config
                    .get(index)
                    .map(|path| {
                        ImageEndpointProtocol::from_path(path, command.maximum_dataset_bytes)
                    })
                    .transpose()?
                    .unwrap_or_default(),
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let capture = match (
        command.capture_dir,
        command.maximum_capture_bytes,
        command.capture_durability,
    ) {
        (None, None, None) => None,
        (Some(directory), Some(maximum_capture_bytes), durability) => Some(PngCaptureConfig {
            directory,
            maximum_capture_bytes,
            durability: durability.unwrap_or_default(),
        }),
        _ => anyhow::bail!("--capture-dir and --maximum-capture-bytes must be supplied together"),
    };
    let config = ImageBenchmarkConfig {
        endpoints,
        concurrency: command.concurrency,
        arrival,
        maximum_in_flight: command.maximum_in_flight,
        repetitions: command.repetitions,
        warmup_repetitions: command.warmup_repetitions,
        initial_server_state: command.initial_server_state,
        timeout_seconds: command.timeout_seconds,
        latency_slo_p99_ms: command.latency_slo_p99_ms,
        maximum_total_requests: command.maximum_total_requests,
        maximum_reference_image_bytes: command.maximum_reference_image_bytes,
        maximum_reference_images_per_request: command.maximum_reference_images_per_request,
        maximum_request_reference_image_bytes: command.maximum_request_reference_image_bytes,
        maximum_total_reference_image_bytes: command.maximum_total_reference_image_bytes,
        capture,
        resource_sampling: (!command.resource_server_pid.is_empty()
            || !command.resource_gpu_index.is_empty())
        .then(|| ImageResourceSamplingConfig {
            server_pids: command.resource_server_pid,
            process_scope: command.resource_process_scope,
            gpu_indices: command.resource_gpu_index,
            interval_ms: command.resource_sample_interval_ms,
            gpu_query_timeout_ms: command.resource_gpu_query_timeout_ms,
            ..ImageResourceSamplingConfig::default()
        }),
        limits: ImageResponseLimits {
            maximum_response_bytes: command.maximum_response_bytes,
            maximum_png_bytes: command.maximum_png_bytes,
            maximum_width: command.maximum_dimension,
            maximum_height: command.maximum_dimension,
            maximum_pixels: command.maximum_pixels,
            decoder_workspace_bytes: command.decoder_workspace_bytes,
        },
    };
    config.validate(&dataset)?;
    // Claim the destination before issuing requests. Cancellation does not save
    // partial records and may leave an empty/incomplete artifact, never silently
    // overwrite an existing report. Only a completed run is a complete report.
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&command.output)
        .context("reserve new report path")?;
    let control = protocol::RunControl::new();
    let running = runner::run_benchmark_with_control(config, dataset, control.clone());
    tokio::pin!(running);
    let mut report = tokio::select! {
        result = &mut running => result?,
        signal = tokio::signal::ctrl_c() => {
            signal.context("listen for benchmark cancellation")?;
            control.stop(BenchmarkStopReason::Cancelled);
            running.await?
        }
    };
    report.dataset_file_sha256 = Some(sha256(&bytes));
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, &report)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    writer.get_ref().sync_all()?;
    let errors: usize = report
        .endpoints
        .iter()
        .flat_map(|e| &e.requests)
        .filter(|r| !r.succeeded())
        .count();
    let slo_violated = report.endpoints.iter().any(|e| {
        e.measured.latency_slo_status == ImageSloStatus::Violated
            || e.repetitions.iter().any(|r| {
                r.phase == ImageRequestPhase::Measured
                    && r.metrics.latency_slo_status == ImageSloStatus::Violated
            })
    });
    println!(
        "Image benchmark report: {} ({} endpoint(s), {} request errors; quality/G3 not evaluated)",
        command.output.display(),
        report.endpoints.len(),
        errors
    );
    if let Some(capture) = &report.capture {
        println!(
            "PNG capture: {} saved / {} requested, {} write/capacity/task failures, {} without a validated response; local IO affects paced throughput",
            capture.saved, capture.requested, capture.failed, capture.not_produced
        );
    }
    ensure!(
        report.complete,
        "benchmark incomplete after cancellation or unknown remote state; report saved to {}",
        command.output.display()
    );
    ensure!(
        errors == 0,
        "request errors recorded in {}",
        command.output.display()
    );
    ensure!(
        !slo_violated,
        "declared latency SLO violated; report saved to {}",
        command.output.display()
    );
    ensure!(
        report
            .capture
            .as_ref()
            .is_none_or(|capture| capture.complete),
        "PNG capture incomplete; report saved to {}",
        command.output.display()
    );
    ensure!(
        report
            .endpoints
            .iter()
            .flat_map(|endpoint| &endpoint.repetitions)
            .all(|run| run
                .resources
                .as_ref()
                .is_none_or(|resources| resources.complete)),
        "resource sampling incomplete (including warmup); report saved to {}",
        command.output.display()
    );
    Ok(())
}

fn started_unix_ms() -> anyhow::Result<u128> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("clock precedes UNIX epoch")?
        .as_millis())
}
