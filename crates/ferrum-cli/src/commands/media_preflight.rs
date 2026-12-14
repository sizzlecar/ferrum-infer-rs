//! Checks shared by local media presets. Explicit deployment documents
//! retain their own CUDA device, library and memory policies.
use anyhow::Result;
use ferrum_types::DeviceMemorySnapshot;
use std::path::Path;

#[cfg(not(feature = "cuda"))]
pub(super) fn check_cuda(
    _ordinal: usize,
    _device_bytes: u64,
    _host_bytes: usize,
    _cudnn_library: Option<&Path>,
) -> Result<DeviceMemorySnapshot> {
    anyhow::bail!("This media preset requires the Linux x86_64 SM120 CUDA build of Ferrum. Install it on a CUDA-capable Linux or WSL host.")
}

#[cfg(any(feature = "cuda", test))]
fn check_capacity(
    compiled: Option<u32>,
    capability: (u32, u32),
    device: &DeviceMemorySnapshot,
    host: &DeviceMemorySnapshot,
    device_bytes: u64,
    host_bytes: usize,
) -> Result<()> {
    anyhow::ensure!(
        compiled == Some(120),
        "this media preset requires the Linux SM120 build. Installed CUDA kernel target: {}. Install the SM120 archive or use a compatible explicit configuration",
        compiled.map_or_else(|| "unknown".to_owned(), |cap| format!("SM{cap}"))
    );
    anyhow::ensure!(
        capability == (12, 0),
        "this media preset requires SM120, found CUDA compute capability {}.{}. For other supported hardware use a compatible --image-config or --video-config",
        capability.0, capability.1
    );
    for (kind, memory, required) in [
        ("GPU", device, device_bytes),
        ("host", host, u64::try_from(host_bytes)?),
    ] {
        anyhow::ensure!(
            memory.available_bytes >= required,
            "insufficient {kind} memory for this preset: {} bytes available ({}), need at least {required} bytes. Free {kind} memory or choose a compatible explicit configuration",
            memory.available_bytes, memory.source
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
pub(super) fn check_cuda(
    ordinal: usize,
    device_bytes: u64,
    host_bytes: usize,
    cudnn_library: Option<&Path>,
) -> Result<DeviceMemorySnapshot> {
    use anyhow::Context;
    use ferrum_kernels::backend::{
        cuda::{
            vnext_ops::cuda_tensor_runtime_config,
            vnext_runtime::{CudaDeviceRuntime, CudaTensorRuntimeConfig},
            CudaCudnnConfig,
        },
        probe_cuda_device_attributes, probe_device_memory,
    };
    use ferrum_types::Device;
    let attributes = probe_cuda_device_attributes(ordinal)
        .with_context(|| format!("check CUDA device {ordinal}, driver and CUDA_VISIBLE_DEVICES"))?;
    let device = probe_device_memory(&Device::CUDA(ordinal))?;
    let host = probe_device_memory(&Device::CPU)?;
    check_capacity(
        ferrum_kernels::backend::CudaDeviceAttributes::compiled_compute_capability(),
        (
            attributes.compute_capability_major,
            attributes.compute_capability_minor,
        ),
        &device,
        &host,
        device_bytes,
        host_bytes,
    )?;
    let library_path = super::cudnn_library::resolve(cudnn_library)?;
    let id = ferrum_runtime::DeviceId::new(format!("device.cuda.{ordinal}"))?;
    // Use the P-H3 preset's bootstrap and cuDNN allowances. The check opens
    // one owner and no inference streams, model storage or scratch space.
    let runtime = CudaDeviceRuntime::new_tensor_eager(CudaTensorRuntimeConfig {
        device: cuda_tensor_runtime_config(ordinal, id)?,
        usable_memory_bytes: device_bytes,
        bootstrap_memory_bytes: 1 << 30,
        stream_memory_bytes: 32 << 20,
        maximum_streams: 1,
        maximum_in_flight_per_stream: 1,
        maximum_commands_per_submission: 1,
        opaque_memory_profile: "media-preflight-v1".into(),
    })?;
    runtime
        .check_cudnn_compatibility(&CudaCudnnConfig {
            library_path: library_path.clone(),
            dependency_libraries: Vec::new(),
            opaque_memory_bytes: 1 << 30,
            workspace_limit_bytes: 0,
            opaque_memory_profile: "media-preflight-cudnn-v1".into(),
        })
        .with_context(|| {
            format!(
                "check cuDNN 9 and CUDA major compatibility at {}",
                library_path.display()
            )
        })?;
    eprintln!(
        "CUDA device {ordinal} SM120, cuDNN 9 CUDA major checked ({}). Available GPU {} bytes, host {} bytes. Startup and request admission still apply.",
        library_path.display(), device.available_bytes, host.available_bytes
    );
    Ok(device)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_checks_visible_capability_and_free_bytes_on_both_devices() {
        let snapshot = |free| DeviceMemorySnapshot {
            capacity_bytes: 64,
            available_bytes: free,
            source: "fixture".into(),
        };
        let check =
            |cc, gpu, host| check_capacity(Some(120), cc, &snapshot(gpu), &snapshot(host), 29, 4);
        for target in [None, Some(89)] {
            assert!(check_capacity(target, (12, 0), &snapshot(64), &snapshot(64), 29, 4).is_err());
        }
        check((12, 0), 29, 4).unwrap();
        assert!(check((8, 9), 64, 64).is_err());
        assert!(check((12, 0), 28, 4)
            .unwrap_err()
            .to_string()
            .contains("GPU"));
        assert!(check((12, 0), 29, 3)
            .unwrap_err()
            .to_string()
            .contains("host"));
    }
}
