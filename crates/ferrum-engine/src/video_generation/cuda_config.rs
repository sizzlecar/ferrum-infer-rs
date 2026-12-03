//! Device, Host, staging and native plan limits for CUDA video pipelines.
use anyhow::{ensure, Context, Result};
use ferrum_runtime::PlanExecutionOrder;
use serde::{Deserialize, Serialize};
use std::{
    num::{NonZeroU64, NonZeroUsize},
    path::PathBuf,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoCudaRuntimeConfig {
    pub device: usize,
    pub host_bytes: usize,
    pub device_bytes: u64,
    pub bootstrap_bytes: u64,
    pub stream_bytes: u64,
    pub maximum_commands_per_submission: usize,
    /// The product executes each component on one serial lane. Declaring this
    /// in the plan lets Core reuse branch temporaries with explicit ordering.
    #[serde(default = "serial_execution_order")]
    pub execution_order: PlanExecutionOrder,
    pub staging_bytes: usize,
    /// Physical backing threshold for optional pinned weight uploads. Zero
    /// preserves pinning of every eligible upload; native metadata stays pinned.
    #[serde(default)]
    pub minimum_pinned_weight_upload_bytes: usize,
    /// Physical Host bytes reserved for explicit page-registered input
    /// tensors. Weight staging keeps its own configured ceiling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned_tensor_input_bytes: Option<NonZeroUsize>,
    /// Optional temporary private-pool allocation after cold initialization.
    /// Its startup cost is explicit; insufficient capacity skips preparation.
    /// Later tensors retain ordinary admission and may still wait for backing.
    #[serde(default)]
    pub initial_allocation_cache_bytes: Option<NonZeroU64>,
    pub native_bytes: u64,
    /// Omission selects the system cuDNN runtime for the compiled CUDA major.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cudnn_library: Option<PathBuf>,
    /// Local process state; wire config records omission to preserve automatic selection.
    #[serde(skip)]
    discovered_cudnn: Option<PathBuf>,
    #[serde(default)]
    pub cudnn_dependencies: Vec<PathBuf>,
    pub cudnn_opaque_bytes: u64,
    pub workspace_bytes: u64,
    pub plan_cache_bytes: u64,
    pub maximum_native_plans: usize,
    pub maximum_native_bindings: usize,
}
impl VideoCudaRuntimeConfig {
    /// Explicit first deployment preset; library selection remains the caller's.
    pub fn rtx5090(cudnn_library: PathBuf, cudnn_dependencies: Vec<PathBuf>) -> Self {
        Self {
            device: 0,
            host_bytes: 4 << 30,
            device_bytes: 28 << 30,
            bootstrap_bytes: 1 << 30,
            stream_bytes: 16 << 20,
            // The pipeline admits graphs with up to 8192 nodes. Command
            // records also include uploads and workspace initialization.
            // This Host record bound does not enlarge the device budget.
            maximum_commands_per_submission: 16384,
            execution_order: PlanExecutionOrder::Serial,
            staging_bytes: 8 << 20,
            minimum_pinned_weight_upload_bytes: 0,
            pinned_tensor_input_bytes: None,
            initial_allocation_cache_bytes: None,
            native_bytes: 64 << 20,
            cudnn_library: Some(cudnn_library),
            discovered_cudnn: None,
            cudnn_dependencies,
            cudnn_opaque_bytes: 512 << 20,
            workspace_bytes: 256 << 20,
            plan_cache_bytes: 512 << 20,
            maximum_native_plans: 128,
            maximum_native_bindings: 1024,
        }
    }
    /// Resolve system discovery once, before opening model assets. Explicit
    /// deployments retain their absolute paths and original preload behaviour.
    pub fn resolve_cudnn(&mut self, discover: impl FnOnce() -> Result<PathBuf>) -> Result<()> {
        if self.cudnn_library.is_none() {
            ensure!(
                self.cudnn_dependencies.is_empty(),
                "explicit cuDNN dependencies also require an explicit cudnn_library"
            );
            self.discovered_cudnn = Some(discover()?);
        }
        Ok(())
    }
    pub(crate) fn library(&self) -> Result<&std::path::Path> {
        self.cudnn_library
            .as_deref()
            .or(self.discovered_cudnn.as_deref())
            .context("video CUDA runtime requires a resolved cuDNN runtime")
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.initial_allocation_cache_bytes.is_none_or(|bytes| {
                bytes.get() < self.device_bytes && bytes.get() < isize::MAX as u64
            }),
            "initial CUDA allocation cache must be smaller than the device budget"
        );
        ensure!(
            self.host_bytes > 0
                && self.host_bytes < isize::MAX as usize
                && self.staging_bytes > 0
                && self.staging_bytes <= self.host_bytes / 2
                && self.pinned_tensor_input_bytes.map_or(0, |n| n.get())
                    <= self.host_bytes - 2 * self.staging_bytes
                && self.minimum_pinned_weight_upload_bytes <= self.staging_bytes
                && self.maximum_commands_per_submission > 0
                && self.maximum_native_plans > 0
                && self.maximum_native_bindings > 0,
            "invalid video CUDA Host, command or native plan capacity"
        );
        ensure!(
            [
                self.device_bytes,
                self.bootstrap_bytes,
                self.stream_bytes,
                self.native_bytes,
                self.cudnn_opaque_bytes,
                self.plan_cache_bytes
            ]
            .into_iter()
            .all(|n| n > 0 && n < isize::MAX as u64)
                && self.workspace_bytes < isize::MAX as u64,
            "invalid video CUDA device/native capacity"
        );
        ensure!(
            self.library()?.is_absolute()
                && self.cudnn_dependencies.iter().all(|p| p.is_absolute()),
            "cuDNN libraries require explicit absolute paths"
        );
        Ok(())
    }
}

fn serial_execution_order() -> PlanExecutionOrder {
    PlanExecutionOrder::Serial
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn initial_allocation_cache_is_explicit_bounded_and_round_trips() {
        let mut config = VideoCudaRuntimeConfig::rtx5090("/fixture/libcudnn.so".into(), vec![]);
        assert_eq!(config.initial_allocation_cache_bytes, None);
        config.initial_allocation_cache_bytes = NonZeroU64::new(25 << 30);
        config.validate().unwrap();
        let value = serde_json::to_value(&config).unwrap();
        let decoded: VideoCudaRuntimeConfig = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(
            decoded.initial_allocation_cache_bytes,
            config.initial_allocation_cache_bytes
        );
        let mut invalid = value;
        invalid["initial_allocation_cache_bytes"] = serde_json::json!(0);
        assert!(serde_json::from_value::<VideoCudaRuntimeConfig>(invalid).is_err());
        config.initial_allocation_cache_bytes = NonZeroU64::new(config.device_bytes);
        assert!(config.validate().is_err());
    }
    #[test]
    fn system_cudnn_resolution_preserves_declared_overrides_and_chooses_only_when_omitted() {
        let explicit = std::path::PathBuf::from("/deployment/libcudnn.so.9");
        let config = VideoCudaRuntimeConfig::rtx5090(explicit.clone(), vec![]);
        let mut wire = serde_json::to_value(config).unwrap();
        let mut configured: VideoCudaRuntimeConfig = serde_json::from_value(wire.clone()).unwrap();
        configured
            .resolve_cudnn(|| panic!("must preserve explicit path"))
            .unwrap();
        assert_eq!(configured.library().unwrap(), explicit);

        wire.as_object_mut().unwrap().remove("cudnn_library");
        wire.as_object_mut().unwrap().remove("cudnn_dependencies");
        let discovered = std::path::PathBuf::from("/usr/lib/libcudnn.so.9");
        let mut config: VideoCudaRuntimeConfig = serde_json::from_value(wire.clone()).unwrap();
        assert!(config.validate().is_err());
        config.resolve_cudnn(|| Ok(discovered.clone())).unwrap();
        config.validate().unwrap();
        assert_eq!(config.library().unwrap(), discovered);
        assert!(config.cudnn_library.is_none());
        assert!(config.cudnn_dependencies.is_empty());

        wire["cudnn_dependencies"] = serde_json::json!(["/old/libcudart.so.13"]);
        let mut mixed: VideoCudaRuntimeConfig = serde_json::from_value(wire.clone()).unwrap();
        assert!(mixed
            .resolve_cudnn(|| panic!("reject mixed sources before lookup"))
            .is_err());

        wire["cudnn_library"] = serde_json::json!("");
        let mut invalid: VideoCudaRuntimeConfig = serde_json::from_value(wire).unwrap();
        invalid
            .resolve_cudnn(|| panic!("invalid explicit path must not trigger discovery"))
            .unwrap();
        assert!(invalid.validate().is_err());
    }
}
