//! Encode device copies, host uploads and zero fills while retaining transfer owners.

use super::*;

impl CudaDeviceRuntime {
    pub(super) fn encode_device_copy(
        &self,
        source: &CudaDeviceBuffer,
        destination: &CudaDeviceBuffer,
        region: CopyRegion,
    ) -> Result<CudaDeviceCommand, CudaDeviceRuntimeError> {
        self.validate_buffer(source)?;
        self.validate_buffer(destination)?;
        region
            .validate_bounds(&source.descriptor, &destination.descriptor)
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
        if source.descriptor.element_type != destination.descriptor.element_type {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA copy requires matching source and destination element types",
            ));
        }
        let source_region = source.region(
            region.source_offset_bytes()..region.source_offset_bytes() + region.length_bytes(),
        )?;
        let destination_region = destination.region(
            region.destination_offset_bytes()
                ..region.destination_offset_bytes() + region.length_bytes(),
        )?;
        let regions = vec![source_region, destination_region];
        Ok(CudaDeviceCommand::transfer(
            self.runtime_instance,
            DEVICE_COPY_NATIVE_OPERATION_ID.as_str(),
            regions,
            Vec::new(),
            Box::new(|stream, _blas, regions, _host_storage| {
                let bytes = checked_usize(regions[0].length_bytes, "CUDA copy length")?;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        regions[1].device_ptr,
                        regions[0].device_ptr,
                        bytes,
                        stream.cu_stream(),
                    )
                }
                .map_err(|error| CudaDeviceRuntimeError::driver("device copy", error))
            }),
        ))
    }

    pub(super) fn encode_tensor_copy(
        &self,
        request: ferrum_runtime::DeviceTensorStateCopy<'_, CudaDeviceBuffer>,
    ) -> Result<CudaDeviceCommand, CudaDeviceRuntimeError> {
        let source = request.source();
        let destination = request.destination();
        self.validate_buffer(source)?;
        self.validate_buffer(destination)?;
        let region = request.region();
        region
            .validate_bounds(&source.descriptor, &destination.descriptor)
            .map_err(|e| CudaDeviceRuntimeError::contract(e.to_string()))?;
        let element_bytes = source.descriptor.element_type.size_bytes();
        if source.descriptor.usage != ferrum_runtime::BufferUsage::Activations
            || destination.descriptor.usage != ferrum_runtime::BufferUsage::State
            || source.descriptor.element_type != destination.descriptor.element_type
            || region.source_offset_bytes() % element_bytes != 0
            || region.destination_offset_bytes() % element_bytes != 0
            || region.length_bytes() % element_bytes != 0
        {
            return Err(CudaDeviceRuntimeError::contract(
                "fixed tensor state copy requires matching complete activation/state elements",
            ));
        }
        let source = source.retained_region(
            region.source_offset_bytes()..region.source_offset_bytes() + region.length_bytes(),
            request.source_retention().clone(),
        )?;
        let destination = destination.retained_region(
            region.destination_offset_bytes()
                ..region.destination_offset_bytes() + region.length_bytes(),
            request.destination_retention().clone(),
        )?;
        CudaDeviceCommand::tensor_state_copy(self.runtime_instance, source, destination)
    }

    pub(super) fn encode_host_upload(
        &self,
        source: &[u8],
        source_layout: HostTransferLayout,
        destination: &CudaDeviceBuffer,
        destination_offset_bytes: u64,
    ) -> Result<CudaDeviceCommand, CudaDeviceRuntimeError> {
        if self.tensor_eager.is_some() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA tensor eager uploads require accounted host owners",
            ));
        }
        self.validate_buffer(destination)?;
        source_layout
            .validate_bytes(source.len())
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
        if source_layout.element_type() != destination.descriptor.element_type {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA upload layout differs from destination element type",
            ));
        }
        let source_bytes = u64::try_from(source.len())
            .map_err(|_| CudaDeviceRuntimeError::contract("CUDA upload size exceeds u64"))?;
        let destination_end = checked_end(
            destination_offset_bytes,
            source_bytes,
            destination.descriptor.size_bytes,
            "CUDA upload",
        )?;
        let destination_region = destination.region(destination_offset_bytes..destination_end)?;
        let host_storage = vec![source.to_vec().into_boxed_slice()];
        let mut command = CudaDeviceCommand::transfer(
            self.runtime_instance,
            HOST_UPLOAD_NATIVE_OPERATION_ID.as_str(),
            vec![destination_region],
            host_storage,
            Box::new(|stream, _blas, regions, host_storage| {
                unsafe {
                    cudarc::driver::result::memcpy_htod_async(
                        regions[0].device_ptr,
                        host_storage[0].as_ref(),
                        stream.cu_stream(),
                    )
                }
                .map_err(|error| CudaDeviceRuntimeError::driver("host upload", error))
            }),
        );
        Arc::get_mut(
            command
                .executable
                .as_mut()
                .expect("fresh CUDA upload executable"),
        )
        .expect("fresh CUDA upload has one owner")
        .host_upload_layout = Some(source_layout);
        Ok(command)
    }

    pub(super) fn encode_mapped_weight_upload(
        &self,
        source: ReadOnlyMappedHostMemoryRegion,
        layout: HostTransferLayout,
        destination: &CudaDeviceBuffer,
        destination_offset_bytes: u64,
    ) -> Result<Option<CudaDeviceCommand>, CudaDeviceRuntimeError> {
        if self.tensor_eager.is_none() {
            return Ok(None);
        }
        self.validate_buffer(destination)?;
        tensor_io::validate_mapped_weight_layout(
            layout,
            source.length_bytes(),
            destination.descriptor.usage,
            destination.descriptor.element_type,
        )?;
        let region = CopyRegion::new(0, destination_offset_bytes, source.length_bytes() as u64)
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
        let (_, range) = tensor_io::transfer_range(
            layout,
            source.length_bytes() as u64,
            destination.descriptor.size_bytes,
            region,
        )?;
        CudaDeviceCommand::mapped_weight_upload(
            self.runtime_instance,
            source,
            destination.region(range.start as u64..range.end as u64)?,
            layout,
        )
        .map(Some)
    }

    pub(super) fn encode_managed_host_upload(
        &self,
        source: ManagedHostBytes,
        layout: HostTransferLayout,
        destination: &CudaDeviceBuffer,
        destination_offset_bytes: u64,
    ) -> Result<Option<CudaDeviceCommand>, CudaDeviceRuntimeError> {
        if self.tensor_eager.is_none() {
            return Ok(None);
        }
        self.validate_buffer(destination)?;
        let purpose = tensor_io::UploadPurpose::new(source.class(), destination.descriptor.usage)?;
        layout
            .validate_bytes(source.len())
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
        if layout.element_type() != destination.descriptor.element_type {
            return Err(CudaDeviceRuntimeError::contract(
                "managed CUDA upload dtype differs",
            ));
        }
        let region = CopyRegion::new(0, destination_offset_bytes, source.len() as u64)
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
        let (_, range) = tensor_io::transfer_range(
            layout,
            source.len() as u64,
            destination.descriptor.size_bytes,
            region,
        )?;
        if destination.descriptor.usage == ferrum_runtime::BufferUsage::Weights {
            if let Some((registry, policy)) = &self.pinned_weight_upload {
                if policy.registers_weight_backing(source.backing_bytes()) {
                    registry.register(&source)?;
                }
            }
        }
        CudaDeviceCommand::managed_upload(
            self.runtime_instance,
            source,
            destination.region(range.start as u64..range.end as u64)?,
            layout,
            purpose,
        )
        .map(Some)
    }

    pub(super) fn encode_zero_fill(
        &self,
        destination: &CudaDeviceBuffer,
        destination_offset_bytes: u64,
        length_bytes: u64,
    ) -> Result<CudaDeviceCommand, CudaDeviceRuntimeError> {
        self.validate_buffer(destination)?;
        let destination_end = checked_end(
            destination_offset_bytes,
            length_bytes,
            destination.descriptor.size_bytes,
            "CUDA zero",
        )?;
        let destination_region = destination.region(destination_offset_bytes..destination_end)?;
        if let Some(owner) = &self.tensor_eager {
            if !crate::backend::cuda_tensor_causal_policy::permits_zero(
                owner.execution_profile(),
                destination.descriptor.usage,
            ) {
                return Err(CudaDeviceRuntimeError::contract(
                    "CUDA bounded zero usage is not authorized by its execution profile",
                ));
            }
            return CudaDeviceCommand::static_zero(self.runtime_instance, destination_region);
        }
        Ok(CudaDeviceCommand::transfer(
            self.runtime_instance,
            DEVICE_ZERO_NATIVE_OPERATION_ID.as_str(),
            vec![destination_region],
            Vec::new(),
            Box::new(|stream, _blas, regions, _host_storage| {
                let bytes = checked_usize(regions[0].length_bytes, "CUDA zero length")?;
                unsafe {
                    cudarc::driver::result::memset_d8_async(
                        regions[0].device_ptr,
                        0,
                        bytes,
                        stream.cu_stream(),
                    )
                }
                .map_err(|error| CudaDeviceRuntimeError::driver("device zero", error))
            }),
        ))
    }
}
