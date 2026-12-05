use super::{
    cuda::{init, Composition, DeviceOptions},
    metrics::Comparison,
    USAGE,
};
use anyhow::{bail, ensure, Context, Result};
use ferrum_models::wan::vae::{WanVaeCheckpoint, WanVaeConfig, WanVaeDirection};
use ferrum_quantization::SafetensorsArchive;
use ferrum_runtime::{
    DeviceTimingMode, HostMemoryAccount, HostMemoryClassLimits, HostMemoryLimits,
};
use half::bf16;
use safetensors::{
    tensor::{serialize_to_file, TensorView},
    Dtype,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    ffi::OsString,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
};

fn archive(p: &Path) -> Result<SafetensorsArchive> {
    let path = p.canonicalize()?;
    Ok(SafetensorsArchive::open_single_file(
        path.parent().context("archive parent")?,
        path.file_name()
            .and_then(|n| n.to_str())
            .context("UTF-8 archive filename")?,
    )?)
}
fn sha256(p: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    let mut file = File::open(p)?;
    let mut buffer = vec![0; 128 * 1024];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n])
    }
    Ok(format!("{:x}", hash.finalize()))
}
fn floats(archive: &SafetensorsArchive, key: &str, dims: &[u64]) -> Result<Vec<f32>> {
    let t = archive.tensor(key)?;
    ensure!(
        t.dtype() == Dtype::F32 && t.shape() == dims,
        "{key} expected F32 {dims:?}, got {:?} {:?}",
        t.dtype(),
        t.shape()
    );
    Ok(t.bytes()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().expect("four bytes")))
        .collect())
}
fn save(directory: &Path, name: &str, dims: &[u64], data: &[f32]) -> Result<()> {
    let shape = dims
        .iter()
        .copied()
        .map(usize::try_from)
        .collect::<Result<_, _>>()?;
    let bytes: Vec<_> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let t = TensorView::new(Dtype::F32, shape, &bytes)?;
    serialize_to_file(
        [(name, t)],
        &None,
        &directory.join(format!("{name}.safetensors")),
    )?;
    Ok(())
}
pub(super) fn run(args: Vec<OsString>) -> Result<()> {
    let mut args = args.into_iter();
    let mut required = || args.next().context(USAGE);
    let weights_path = PathBuf::from(required()?);
    let capture_path = PathBuf::from(required()?);
    let lib = PathBuf::from(required()?);
    let mut deps = vec![];
    let mut device_gib = 28u64;
    let mut workspace_mib = 256u64;
    let mut spatial_attention = ferrum_types::SpatialAttentionProfile::default();
    let mut host_gib = None;
    let mut timing = DeviceTimingMode::Off;
    let mut direction = String::from("both");
    let mut execution = String::from("whole");
    let mut media = None;
    let mut output = None;
    while let Some(flag) = args.next() {
        let value = args.next().context("missing option value")?;
        match flag.to_str() {
            Some("--device-timing") => {
                timing = match value.to_str() {
                    Some("off") => DeviceTimingMode::Off,
                    Some("kernel") => DeviceTimingMode::Kernel,
                    _ => bail!("--device-timing expects off or kernel"),
                }
            }
            Some("--cudnn-dependency") => deps.push(PathBuf::from(value)),
            Some("--conv-workspace-mib") => {
                workspace_mib = value.to_str().context("workspace MiB")?.parse()?
            }
            Some("--spatial-attention") => {
                spatial_attention = serde_json::from_value(serde_json::Value::String(
                    value
                        .into_string()
                        .map_err(|_| anyhow::anyhow!("invalid spatial attention profile"))?,
                ))?;
            }
            Some("--device-gib") => device_gib = value.to_str().context("device GiB")?.parse()?,
            Some("--host-gib") => {
                host_gib = Some(value.to_str().context("Host GiB")?.parse::<usize>()?)
            }
            Some("--media") => media = Some(PathBuf::from(value)),
            Some("--execution") => {
                execution = value
                    .into_string()
                    .map_err(|_| anyhow::anyhow!("invalid execution mode"))?
            }
            Some("--direction") => {
                direction = value
                    .into_string()
                    .map_err(|_| anyhow::anyhow!("invalid direction"))?
            }
            Some("--output") => output = Some(PathBuf::from(value)),
            _ => bail!("unknown argument {flag:?}; {USAGE}"),
        }
    }
    ensure!(
        matches!(direction.as_str(), "both" | "encode" | "decode"),
        "direction must be both, encode or decode"
    );
    ensure!(device_gib > 0, "device GiB must be positive");
    let device = DeviceOptions {
        workspace_bytes: workspace_mib
            .checked_mul(1 << 20)
            .context("convolution workspace overflow")?,
        spatial_attention,
        timing,
        lib,
        deps,
        bytes: device_gib
            .checked_mul(1 << 30)
            .context("device byte count overflow")?,
    };
    ensure!(
        media.is_none() || (direction != "decode" && execution != "whole"),
        "--media requires an encode stream or compare run"
    );
    let source = archive(&weights_path)?;
    let checked = WanVaeCheckpoint::new(&source)?;
    if execution == "check-retirement" {
        let limit = host_capacity(host_gib.unwrap_or(1))?;
        let report = super::retirement::check(&checked, &device, limit)?;
        let text = serde_json::to_string_pretty(&report)?;
        if let Some(d) = output {
            fs::create_dir_all(&d)?;
            fs::write(d.join("comparison.json"), &text)?;
        }
        println!("{text}");
        return Ok(());
    }
    let capture = archive(&capture_path)?;
    let rgb_info = capture.tensor("rgb_input_thwc")?;
    let &[frames, h, w, 3] = rgb_info.shape() else {
        bail!("expected [T,H,W,3] RGB input")
    };
    let enc = WanVaeConfig::new(WanVaeDirection::Encode, frames, h, w)?;
    let dec = WanVaeConfig::new(WanVaeDirection::Decode, frames, h, w)?;
    let [latent_t, c, lh, lw] = enc.output_dims();
    let mu_dims = [1, c, latent_t, lh, lw];
    let rgb_dims = [1, frames, h, w, 3];
    let mu = floats(&capture, "encode_mu_ncthw", &mu_dims)?;
    ensure!(
        matches!(execution.as_str(), "whole" | "stream" | "compare"),
        "execution must be whole, stream or compare"
    );
    // Keep the historical defaults for comparisons across revisions. A lower
    // explicit limit exercises the same production Host account during D2D streaming.
    let limit = host_capacity(host_gib.unwrap_or(if execution == "whole" { 2 } else { 8 }))?;
    let host = HostMemoryAccount::new(HostMemoryLimits::new(
        limit,
        HostMemoryClassLimits {
            input_preprocess_bytes: limit,
            output_bytes: limit,
            transfer_staging_bytes: limit,
            weight_backing_bytes: limit,
        },
    )?);
    if let Some(d) = &output {
        fs::create_dir_all(d)?
    }
    let mut report = json!({"checkpoint_sha256":sha256(&weights_path)?,"capture_sha256":sha256(&capture_path)?,"rgb_shape":rgb_dims,"latent_shape":mu_dims,
        "limits":{"encode_relative_l2":0.01,"decode_psnr_db_min":38.0,"decode_mae_max":2./255.},"device_capacity_bytes":device.bytes,"managed_host_capacity_bytes":limit,"execution":execution,"spatial_attention":device.spatial_attention,"convolution_workspace_bytes":device.workspace_bytes});
    let directions = [
        (enc, WanVaeDirection::Encode),
        (dec, WanVaeDirection::Decode),
    ];
    let selected = match direction.as_str() {
        "encode" => &directions[..1],
        "decode" => &directions[1..],
        _ => &directions[..],
    };
    let composition = Composition::new(selected, &device)?;
    let mut pass = true;
    if direction != "decode" {
        let rgb = floats(&capture, "rgb_input_thwc", &[frames, h, w, 3])?;
        let model_input = floats(&capture, "encoder_input_ncthw", &[1, 3, frames, h, w])?;
        let input = enc.encoder_rgb_input(&host, &rgb)?;
        let t = usize::try_from(frames)?;
        let area = usize::try_from(h * w)?;
        let mut input_mismatches = 0;
        for (i, b) in input.bytes().bytes().chunks_exact(2).enumerate() {
            let expected = model_input[(i / area % 3 * t + i / (area * 3)) * area + i % area];
            let actual = bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32();
            input_mismatches += usize::from(actual != expected);
        }
        ensure!(
            input_mismatches == 0,
            "native RGB preprocessing differs from {input_mismatches} captured BF16 input values"
        );
        let (actual, plan, paths_pass) = run_paths(
            &execution,
            &enc,
            WanVaeDirection::Encode,
            &checked,
            &host,
            &rgb,
            input,
            &mu,
            &composition,
            device.timing,
            media.as_deref(),
        )?;
        pass &= paths_pass;
        let metric = Comparison::new(&actual, &mu)?;
        report["encode"] = json!({"passed":metric.encoder_pass(),"rgb_input_mismatches":input_mismatches,"metrics":metric.report(),"core":plan});
        pass &= metric.encoder_pass();
        if let Some(d) = &output {
            save(d, "actual_encode_mu_ncthw", &mu_dims, &actual)?
        }
        eprintln!("encoder {}", report["encode"]);
    }
    if direction != "encode" {
        let expected = floats(&capture, "decode_rgb_nthwc", &rgb_dims)?;
        let input = dec.input_ncthw(&host, &mu)?;
        let (actual, plan, paths_pass) = run_paths(
            &execution,
            &dec,
            WanVaeDirection::Decode,
            &checked,
            &host,
            &mu,
            input,
            &expected,
            &composition,
            device.timing,
            media.as_deref(),
        )?;
        pass &= paths_pass;
        let metric = Comparison::new(&actual, &expected)?;
        report["decode"] = json!({"passed":metric.decoder_pass(),"input":"captured encode_mu_ncthw","metrics":metric.report(),"core":plan});
        let (frame_pass, frame_report) =
            super::per_frame::scan(usize::try_from(frames)?, usize::try_from(3 * h * w)?, |i| {
                (actual[i], expected[i])
            })?;
        report["decode"]["per_frame"] = frame_report;
        report["decode"]["passed"] = json!(metric.decoder_pass() && frame_pass);
        pass &= frame_pass;
        pass &= metric.decoder_pass();
        if let Some(d) = &output {
            save(d, "actual_decode_rgb_nthwc", &rgb_dims, &actual)?
        }
    }
    let retired = host.usage()?;
    report["managed_host_bytes_after"] = json!({
        "committed": retired.committed_bytes(), "allocated": retired.allocated_bytes()
    });
    ensure!(
        retired.committed_bytes() == 0 && retired.allocated_bytes() == 0,
        "Wan VAE retained Host allocations after numerical comparison"
    );
    report["passed"] = json!(pass);
    let text = serde_json::to_string_pretty(&report)?;
    if let Some(d) = output {
        fs::write(d.join("comparison.json"), &text)?
    }
    println!("{text}");
    ensure!(pass, "Wan VAE numerical comparison exceeded its threshold");
    Ok(())
}

fn host_capacity(gib: usize) -> Result<usize> {
    ensure!(gib > 0, "Host GiB must be positive");
    gib.checked_mul(1 << 30).context("Host byte count overflow")
}

#[allow(clippy::too_many_arguments)]
fn run_paths(
    mode: &str,
    config: &WanVaeConfig,
    dir: WanVaeDirection,
    checked: &WanVaeCheckpoint<'_>,
    host: &HostMemoryAccount,
    raw: &[f32],
    input: ferrum_runtime::ManagedHostTensor,
    expected: &[f32],
    composition: &Composition,
    timing: DeviceTimingMode,
    media: Option<&Path>,
) -> Result<(Vec<f32>, serde_json::Value, bool)> {
    let engine = composition.execution(host);
    let init = init(timing)?;
    let bytes = usize::try_from(config.output_dims().iter().product::<u64>())?;
    let whole = if mode != "stream" {
        let (y, report) = engine.execute_whole(config, checked, &init, input)?;
        let mut actual = vec![0.; bytes];
        match dir {
            WanVaeDirection::Encode => config.output_ncthw(&y, &mut actual)?,
            WanVaeDirection::Decode => config.decoder_rgb_output(&y, &mut actual)?,
        }
        let plan = serde_json::to_value(report)?;
        if mode == "whole" {
            return Ok((actual, plan, true));
        }
        Some((actual, plan))
    } else {
        drop(input);
        None
    };
    let mut streamed = vec![0.; bytes];
    let report = match (dir, media) {
        (WanVaeDirection::Encode, Some(path)) => {
            super::media::encode(path, &engine, config, checked, &init, &mut streamed)?
        }
        (WanVaeDirection::Encode, None) => {
            let [_, _, h, w] = config.input_dims();
            let pixels = usize::try_from(3 * h * w)?;
            engine.encode_chunks(
                config,
                checked,
                &init,
                |chunk| {
                    let first = usize::try_from(chunk.video_start)? * pixels;
                    let count = usize::try_from(chunk.config.input_dims()[0])? * pixels;
                    chunk
                        .config
                        .encoder_rgb_input(host, &raw[first..first + count])
                },
                &mut streamed,
            )?
        }
        (WanVaeDirection::Decode, _) => {
            engine.decode_latents(config, checked, &init, raw, |t, frame| {
                let pixels = 3 * frame.width() * frame.height();
                frame.write_rgb_f32(&mut streamed[t * pixels..(t + 1) * pixels])
            })?
        }
    };
    let transfer = if report.continuation_close.is_some() {
        "fenced_device_request_state"
    } else {
        "no_temporal_history"
    };
    let mut plan = serde_json::to_value(report)?;
    if let Some(path) = media {
        if dir == WanVaeDirection::Encode {
            plan["source_media_sha256"] = json!(sha256(path)?);
        }
    }
    plan["history_transfer"] = json!(transfer);
    let mut passed = true;
    if let Some((output, whole_plan)) = whole {
        let parity = Comparison::new(&streamed, &output)?;
        let reference = Comparison::new(&output, expected)?;
        let applied = |m: &Comparison| match dir {
            WanVaeDirection::Encode => m.encoder_pass(),
            WanVaeDirection::Decode => m.decoder_pass(),
        };
        passed = applied(&parity) && applied(&reference);
        plan["stream_vs_whole"] = json!({"metrics":parity.report(),"passed":applied(&parity)});
        plan["whole_vs_capture"] =
            json!({"metrics":reference.report(),"passed":applied(&reference),"core":whole_plan});
    }
    Ok((streamed, plan, passed))
}
