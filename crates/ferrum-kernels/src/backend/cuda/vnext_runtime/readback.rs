//! Snapshot numerical status and copy completed device outputs to host storage.

use super::*;

/// A snapshot of provider numerical status, retained by the submission rather
/// than a cached graph. Typed program-binding slots are non-aliasing throughout
/// the wave and can be sampled after replay. Eager scratch must be sampled
/// immediately after its command before another operation can reuse it.
pub(super) struct CudaCompletionReadback {
    pub(super) source: CudaBufferRegion,
    pub(super) offsets: Vec<u64>,
    pub(super) failure_mask: u32,
    pub(super) deferred: bool,
    pub(super) host: Mutex<PinnedHostSlice<u32>>,
}

impl CudaCompletionReadback {
    pub(super) fn enqueue(&self, stream: &CudaStream) -> Result<(), CudaDeviceRuntimeError> {
        let mut host = self
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // The guard records the pinned allocation's own completion event so an
        // exceptional enqueue path cannot free host memory still used by DMA.
        let (values, _guard) = unsafe { host.stream_synced_mut_slice(stream) };
        for (value, offset) in values.iter_mut().zip(&self.offsets) {
            unsafe {
                cudarc::driver::result::memcpy_dtoh_async(
                    std::slice::from_mut(value),
                    self.source.device_ptr + offset,
                    stream.cu_stream(),
                )
            }
            .map_err(|error| CudaDeviceRuntimeError::driver("numerical status snapshot", error))?;
        }
        Ok(())
    }

    pub(super) fn failed(&self) -> Result<bool, CudaDeviceRuntimeError> {
        let host = self
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let values = host.as_slice().map_err(|error| {
            CudaDeviceRuntimeError::driver("numerical status completion", error)
        })?;
        Ok(values.iter().any(|value| value & self.failure_mask != 0))
    }
}

impl CudaDeviceRuntime {
    pub(super) fn readback_bytes(
        &self,
        stream: &mut CudaDeviceStream,
        source: &CudaDeviceBuffer,
        region: CopyRegion,
        output_layout: HostTransferLayout,
    ) -> Result<Vec<u8>, CudaDeviceRuntimeError> {
        if self.tensor_eager.is_some() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA tensor eager readback requires accounted output storage",
            ));
        }
        self.validate_stream(stream)?;
        self.validate_buffer(source)?;
        if output_layout.element_type() != source.descriptor.element_type {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA readback layout differs from source element type",
            ));
        }
        let output_bytes = output_layout
            .byte_len()
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
        let source_end = checked_end(
            region.source_offset_bytes(),
            region.length_bytes(),
            source.descriptor.size_bytes,
            "CUDA readback source",
        )?;
        let output_end = checked_end(
            region.destination_offset_bytes(),
            region.length_bytes(),
            output_bytes,
            "CUDA readback output",
        )?;
        self.synchronize(stream)?;
        let source_region = source.region(region.source_offset_bytes()..source_end)?;
        let mut output = vec![0_u8; checked_usize(output_bytes, "CUDA readback output")?];
        let output_start = checked_usize(
            region.destination_offset_bytes(),
            "CUDA readback output offset",
        )?;
        let output_end = checked_usize(output_end, "CUDA readback output end")?;
        unsafe {
            cudarc::driver::result::memcpy_dtoh_sync(
                &mut output[output_start..output_end],
                source_region.device_ptr,
            )
        }
        .map_err(|error| CudaDeviceRuntimeError::driver("host readback", error))?;
        Ok(output)
    }

    pub(super) fn readback_into_buffer(
        &self,
        stream: &mut CudaDeviceStream,
        source: &CudaDeviceBuffer,
        region: CopyRegion,
        layout: HostTransferLayout,
        destination: &mut ManagedHostBuffer,
    ) -> Result<bool, CudaDeviceRuntimeError> {
        if self.tensor_eager.is_none() {
            return Ok(false);
        }
        self.validate_stream(stream)?;
        self.validate_buffer(source)?;
        if layout.element_type() != source.descriptor.element_type
            || !matches!(
                destination.class(),
                ferrum_runtime::HostMemoryClass::Output
                    | ferrum_runtime::HostMemoryClass::InputPreprocess
            )
        {
            return Err(CudaDeviceRuntimeError::contract(
                "managed CUDA readback dtype or host class differs",
            ));
        }
        let (source_range, destination_range) = tensor_io::transfer_range(
            layout,
            source.descriptor.size_bytes,
            destination.len() as u64,
            region,
        )?;
        let source_region = source.region(source_range.start as u64..source_range.end as u64)?;
        self.synchronize(stream)?;
        // Synchronous D2H never stores a borrowed host destination. On failure,
        // Core discards the entire output, including any partially written bytes.
        unsafe {
            cudarc::driver::result::memcpy_dtoh_sync(
                &mut destination.as_mut()[destination_range],
                source_region.device_ptr,
            )
        }
        .map_err(|error| CudaDeviceRuntimeError::driver("managed host readback", error))?;
        Ok(true)
    }
}
