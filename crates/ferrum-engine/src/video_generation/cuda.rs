//! The selected family enables its required device capabilities before startup.
use super::VideoCudaRuntimeConfig;
use anyhow::{Context, Result};
use ferrum_execution::component::TensorComponentPolicy;
use ferrum_kernels::backend::cuda::{vnext_ops::cuda_tensor_runtime_config, vnext_runtime::*};
use ferrum_runtime::*;
use std::{num::NonZeroUsize, sync::Arc};

pub(crate) trait VideoCudaFamily: Sized {
    const OPAQUE_MEMORY_PROFILE: &'static str;
    const MAXIMUM_STREAMS: usize;

    fn configure_device(device: &mut CudaDeviceRuntimeConfig) -> Result<()>;
    fn register_providers(
        device: VideoCudaRuntime,
        config: &VideoCudaRuntimeConfig,
    ) -> Result<Self>;
}

pub struct VideoCudaRuntime {
    pub runtime: Arc<CudaDeviceRuntime>,
    pub host: HostMemoryAccount,
    pub policy: TensorComponentPolicy,
    /// The existing device ledger, observed without claiming additional bytes.
    pub capacity: DeviceCapacityOwner,
    pub device_bytes: u64,
    /// An initialization lane can overlap the worker's retained execution lane.
    pub initialization_stream_bytes: u64,
    pub materializers: WeightMaterializerRegistry,
}

impl VideoCudaRuntime {
    pub(crate) fn memory_probe<T: Send + Sync + 'static>(
        composition: &Arc<T>,
        device: fn(&T) -> &Self,
    ) -> super::memory::VideoDeviceMemoryProbe {
        let weak = Arc::downgrade(composition);
        Arc::new(move |physical| {
            let Some(composition) = weak.upgrade() else {
                return Ok(None);
            };
            let device = device(&composition);
            let managed = device.capacity.usage()?;
            let physical = if physical {
                device.runtime.memory_availability()?
            } else {
                None
            };
            Ok(Some(super::VideoDeviceMemory {
                managed,
                physical,
                pinned_host_registered_bytes: device.runtime.pinned_host_registered_bytes(),
            }))
        })
    }

    pub(crate) fn open<F: VideoCudaFamily>(c: &VideoCudaRuntimeConfig) -> Result<F> {
        Self::open_with(
            c,
            F::OPAQUE_MEMORY_PROFILE,
            F::MAXIMUM_STREAMS,
            F::configure_device,
            F::register_providers,
        )
    }

    pub(crate) fn open_with<T>(
        c: &VideoCudaRuntimeConfig,
        opaque_memory_profile: &'static str,
        maximum_streams: usize,
        configure_device: impl FnOnce(&mut CudaDeviceRuntimeConfig) -> Result<()>,
        register_providers: impl FnOnce(Self, &VideoCudaRuntimeConfig) -> Result<T>,
    ) -> Result<T> {
        c.validate()?;
        let mut device = cuda_tensor_runtime_config(
            c.device,
            DeviceId::new(format!("device.cuda.{}", c.device))?,
        )?;
        configure_device(&mut device)?;
        let runtime = Arc::new(CudaDeviceRuntime::new_tensor_eager_with_options(
            CudaTensorRuntimeConfig {
                device,
                usable_memory_bytes: c.device_bytes,
                bootstrap_memory_bytes: c.bootstrap_bytes,
                stream_memory_bytes: c.stream_bytes,
                maximum_streams,
                maximum_in_flight_per_stream: 1,
                maximum_commands_per_submission: c.maximum_commands_per_submission,
                opaque_memory_profile: opaque_memory_profile.into(),
            },
            CudaTensorRuntimeOptions {
                pinned_tensor_input_bytes: c.pinned_tensor_input_bytes,
                pinned_weight_upload: Some(CudaPinnedWeightUploadConfig {
                    minimum_allocation_bytes: c.minimum_pinned_weight_upload_bytes,
                    maximum_allocation_bytes: NonZeroUsize::new(c.staging_bytes)
                        .context("empty staging")?,
                    maximum_registered_bytes: NonZeroUsize::new(
                        c.staging_bytes.checked_mul(2).context("staging overflow")?,
                    )
                    .context("empty registration")?,
                }),
                ..Default::default()
            },
        )?);
        let host = HostMemoryAccount::with_allocation_alignment(
            HostMemoryLimits::new(
                c.host_bytes,
                HostMemoryClassLimits {
                    input_preprocess_bytes: c.host_bytes,
                    transfer_staging_bytes: c.host_bytes,
                    output_bytes: c.host_bytes,
                    weight_backing_bytes: c.host_bytes,
                },
            )?,
            CudaDeviceRuntime::pinned_weight_upload_alignment()?,
        )?;
        let policy = TensorComponentPolicy::new(
            c.device_bytes,
            runtime
                .descriptor()
                .dynamic_storage_profiles
                .iter()
                .copied()
                .collect(),
        )?
        .with_execution_order(c.execution_order);
        let capacity = DeviceCapacityOwner::open(runtime.descriptor(), c.device_bytes)?;
        register_providers(
            Self {
                capacity,
                device_bytes: c.device_bytes,
                initialization_stream_bytes: c.stream_bytes,
                runtime,
                host,
                policy,
                materializers: WeightMaterializerRegistry::identity_only()?,
            },
            c,
        )
    }
}
