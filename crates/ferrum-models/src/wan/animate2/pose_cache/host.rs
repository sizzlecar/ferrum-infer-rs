use super::*;
use ferrum_quantization::comfy_convrot::ComfyConvRotRowCodec;
use ferrum_runtime::{
    HostMemoryAccount, HostMemoryClass, ManagedHostBytes, ManagedHostTensor, ProgramValueId,
};
mod readbacks;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoseCacheDtype {
    Bf16,
    #[serde(rename = "int8_convrot", alias = "int8_conv_rot")]
    Int8ConvRot,
}
impl PoseCacheDtype {
    pub fn block_bytes(self, window: &PoseWindowKey) -> Result<usize, VNextError> {
        let bytes = match self {
            Self::Bf16 => window.elements.checked_mul(2),
            Self::Int8ConvRot => {
                ComfyConvRotRowCodec::new(window.hidden).map_err(invalid)?;
                window
                    .rows
                    .checked_mul(4)
                    .and_then(|scales| window.elements.checked_add(scales))
            }
        };
        bytes.ok_or_else(|| invalid("encoded block byte extent overflow"))
    }
}

/// Host storage retains accounted BF16 blocks or INT8 codes with per-token scales.
/// A BF16 read shares its backing. An INT8 read decodes into an admitted projection
/// input. A GPU upload can borrow both encoded payloads directly.
pub struct HostPoseStorage {
    host: HostMemoryAccount,
    projection_input: ProgramValueId,
    pub(super) dtype: PoseCacheDtype,
    retain_readbacks: bool,
    #[cfg(feature = "cuda")]
    pin: Option<std::sync::Arc<ferrum_kernels::backend::cuda::vnext_runtime::CudaDeviceRuntime>>,
}
impl HostPoseStorage {
    pub fn new(
        host: HostMemoryAccount,
        projection_input: ProgramValueId,
        dtype: PoseCacheDtype,
    ) -> Self {
        Self {
            host,
            projection_input,
            dtype,
            retain_readbacks: false,
            #[cfg(feature = "cuda")]
            pin: None,
        }
    }
    /// For an INT8 CUDA fill, retain each producer output's existing allocation.
    /// Cache admission covers the aligned physical extents of both owners.
    pub fn retain_packed_readbacks(mut self) -> Self {
        self.retain_readbacks = self.dtype == PoseCacheDtype::Int8ConvRot;
        self
    }
    #[cfg(feature = "cuda")]
    pub fn with_cuda_pinning(
        mut self,
        runtime: std::sync::Arc<ferrum_kernels::backend::cuda::vnext_runtime::CudaDeviceRuntime>,
    ) -> Result<Self, VNextError> {
        let page=ferrum_kernels::backend::cuda::vnext_runtime::CudaDeviceRuntime::pinned_weight_upload_alignment().map_err(invalid)?;
        if self.host.allocation_alignment() < page {
            return Err(invalid(
                "pose cache pinning requires page-aligned admitted host storage",
            ));
        }
        self.pin = Some(runtime);
        Ok(self)
    }
    fn finish(&self, owned: ManagedHostBytes) -> Result<ManagedHostBytes, VNextError> {
        #[cfg(feature = "cuda")]
        if let Some(runtime) = &self.pin {
            runtime.pin_tensor_input(&owned).map_err(invalid)?;
        }
        Ok(owned)
    }
    pub fn bf16(host: HostMemoryAccount, projection_input: ProgramValueId) -> Self {
        Self::new(host, projection_input, PoseCacheDtype::Bf16)
    }

    fn write_separate_payloads(
        &self,
        key: &PoseWindowKey,
        write: impl FnOnce(&mut [u8], &mut [u8]) -> Result<(), VNextError>,
    ) -> Result<HostPoseBlock, VNextError> {
        let scales_len = self.dtype.block_bytes(key)? - key.elements();
        let mut budgets = self
            .host
            .reserve_many(&[
                (HostMemoryClass::InputPreprocess, key.elements()),
                (HostMemoryClass::InputPreprocess, scales_len),
            ])
            .map_err(invalid)?
            .into_iter();
        let mut codes = budgets
            .next()
            .expect("one code reservation")
            .allocate_zeroed()
            .map_err(invalid)?;
        let mut scales = budgets
            .next()
            .expect("one scale reservation")
            .allocate_zeroed()
            .map_err(invalid)?;
        write(codes.as_mut(), scales.as_mut())?;
        Ok(HostPoseBlock {
            bytes: self.finish(codes.freeze())?,
            scales: Some(self.finish(scales.freeze())?),
        })
    }
}

fn encode_rows(
    width: usize,
    input: &[u8],
    codes: &mut [u8],
    scales: &mut [u8],
) -> Result<(), VNextError> {
    let codec = ComfyConvRotRowCodec::new(width).map_err(invalid)?;
    for ((row, out), scale) in input
        .chunks_exact(width * 2)
        .zip(codes.chunks_exact_mut(width))
        .zip(scales.chunks_exact_mut(4))
    {
        scale.copy_from_slice(
            &codec
                .encode_bf16_le(row, out)
                .map_err(invalid)?
                .to_le_bytes(),
        );
    }
    Ok(())
}

/// Physical owners of one cached layer. The default layout packs codes and scales
/// together. The producer-readback layout accounts for their two distinct backings.
#[derive(Debug)]
pub struct HostPoseBlock {
    bytes: ManagedHostBytes,
    scales: Option<ManagedHostBytes>,
}
impl HostPoseBlock {
    fn encoded(&self, key: &PoseWindowKey) -> Result<EncodedHostPose, VNextError> {
        let (codes, scales) = match &self.scales {
            Some(scales) => (self.bytes.clone(), scales.clone()),
            None => (
                self.bytes.slice(0..key.elements).map_err(invalid)?,
                self.bytes
                    .slice(key.elements..self.bytes.len())
                    .map_err(invalid)?,
            ),
        };
        Ok(EncodedHostPose {
            codes,
            scales,
            rows: key.rows as u64,
            width: key.hidden as u64,
        })
    }
    pub fn try_retire_native(self) -> Result<(), Vec<ManagedHostBytes>> {
        let mut failed = Vec::new();
        for owner in std::iter::once(self.bytes).chain(self.scales) {
            if let Err(owner) = owner.try_retire_native() {
                failed.push(owner);
            }
        }
        if failed.is_empty() {
            Ok(())
        } else {
            Err(failed)
        }
    }
}
impl PoseBlockStorage for HostPoseStorage {
    type Input = ManagedHostTensor;
    type Block = HostPoseBlock;
    type Read = ManagedHostTensor;
    fn block_bytes(&self, window: &PoseWindowKey) -> Result<usize, VNextError> {
        if self.retain_readbacks {
            let logical_bytes = self.dtype.block_bytes(window)?;
            let codes = self.host.backing_bytes(window.elements).map_err(invalid)?;
            let scales = self
                .host
                .backing_bytes(logical_bytes - window.elements)
                .map_err(invalid)?;
            return codes
                .checked_add(scales)
                .ok_or_else(|| invalid("packed backing extent overflow"));
        }
        self.host
            .backing_bytes(self.dtype.block_bytes(window)?)
            .map_err(invalid)
    }
    fn put(
        &self,
        window: &PoseWindowKey,
        _layer: usize,
        input: &ManagedHostTensor,
    ) -> Result<Self::Block, VNextError> {
        if input.tensor() != &window.bf16_spec()? {
            return Err(invalid(
                "pose block input must be contiguous BF16 [tokens,hidden]",
            ));
        }
        if self.retain_readbacks {
            return self.write_separate_payloads(window, |codes, scales| {
                encode_rows(window.hidden, input.bytes().bytes(), codes, scales)
            });
        }
        let mut owned = self
            .host
            .allocate_zeroed(
                HostMemoryClass::InputPreprocess,
                self.dtype.block_bytes(window)?,
            )
            .map_err(invalid)?;
        let source = input.bytes().bytes();
        match self.dtype {
            PoseCacheDtype::Bf16 => owned.as_mut().copy_from_slice(source),
            PoseCacheDtype::Int8ConvRot => {
                let (codes, scales) = owned.as_mut().split_at_mut(window.elements);
                encode_rows(window.hidden, source, codes, scales)?;
            }
        }
        Ok(HostPoseBlock {
            bytes: self.finish(owned.freeze())?,
            scales: None,
        })
    }
    fn take(&self, window: &PoseWindowKey, block: &Self::Block) -> Result<Self::Read, VNextError> {
        let bytes = match self.dtype {
            PoseCacheDtype::Bf16 => block.bytes.clone(),
            PoseCacheDtype::Int8ConvRot => {
                let width = window.hidden;
                let codec = ComfyConvRotRowCodec::new(width).map_err(invalid)?;
                let mut output = self
                    .host
                    .allocate_zeroed(
                        HostMemoryClass::InputPreprocess,
                        PoseCacheDtype::Bf16.block_bytes(window)?,
                    )
                    .map_err(invalid)?;
                let encoded = block.encoded(window)?;
                for ((row, scale), out) in encoded
                    .codes
                    .bytes()
                    .chunks_exact(width)
                    .zip(encoded.scales.bytes().chunks_exact(4))
                    .zip(output.as_mut().chunks_exact_mut(width * 2))
                {
                    let scale = f32::from_le_bytes(scale.try_into().expect("one F32 token scale"));
                    codec.decode_bf16_le(row, scale, out).map_err(invalid)?;
                }
                output.freeze()
            }
        };
        ManagedHostTensor::new(self.projection_input.clone(), window.bf16_spec()?, bytes)
    }
}

/// Logical views of the retained CPU cache and its optional page registrations.
pub struct EncodedHostPose {
    codes: ManagedHostBytes,
    scales: ManagedHostBytes,
    rows: u64,
    width: u64,
}
impl EncodedHostPose {
    pub fn codes(&self) -> &ManagedHostBytes {
        &self.codes
    }
    pub fn scales(&self) -> &ManagedHostBytes {
        &self.scales
    }
    pub fn rows(&self) -> u64 {
        self.rows
    }
    pub fn width(&self) -> u64 {
        self.width
    }
}
impl PoseCacheHit<'_, HostPoseStorage> {
    pub fn encoded(&self, layer: usize) -> Result<EncodedHostPose, VNextError> {
        if self.storage.dtype != PoseCacheDtype::Int8ConvRot {
            return Err(invalid("encoded inputs require an INT8 cache"));
        }
        let block = self
            .window
            .blocks
            .get(layer)
            .ok_or_else(|| invalid("block index outside cached window"))?;
        block.encoded(&self.window.key)
    }
}

impl PoseCacheFill<'_, HostPoseStorage> {
    /// Retain the CUDA pack producer's original token codes and F32 scales.
    /// Both completed Host outputs become one bounded, optionally pinned block.
    pub fn put_packed_outputs(
        &mut self,
        index: usize,
        outputs: &[ferrum_execution::TensorExecutionOutput],
    ) -> Result<(), VNextError> {
        self.insert_with(index, |storage, key| {
            if storage.dtype != PoseCacheDtype::Int8ConvRot {
                return Err(invalid("packed inputs require an INT8 pose cache"));
            }
            let read = |id: &str, ty: ElementType, dims: Vec<u64>| -> Result<&[u8], VNextError> {
                let output = outputs
                    .iter()
                    .find(|o| o.value_id().as_str() == id)
                    .ok_or_else(|| invalid(format!("missing cold output {id}")))?;
                if output.tensor()
                    != &ResolvedTensorSpec::new(dims, ty, ResolvedTensorLayout::Contiguous)?
                {
                    return Err(invalid(format!(
                        "unexpected compact output {id} shape or dtype"
                    )));
                }
                Ok(output.bytes().bytes())
            };
            let codes = read(
                CODES,
                ElementType::I8,
                vec![key.rows() as u64, key.hidden() as u64],
            )?;
            let scales = read(SCALES, ElementType::F32, vec![key.rows() as u64])?;
            if storage.retain_readbacks {
                return storage.write_separate_payloads(key, |dst_codes, dst_scales| {
                    dst_codes.copy_from_slice(codes);
                    dst_scales.copy_from_slice(scales);
                    Ok(())
                });
            }
            let trace = tracing::enabled!(target: "ferrum_models::wan::pose_archive", tracing::Level::DEBUG);
            let started = trace.then(std::time::Instant::now);
            let mut owned = storage
                .host
                .allocate_zeroed(
                    HostMemoryClass::InputPreprocess,
                    storage.dtype.block_bytes(key)?,
                )
                .map_err(invalid)?;
            let allocated = started.map(|_| std::time::Instant::now());
            let (dst_codes, dst_scales) = owned.as_mut().split_at_mut(key.elements());
            dst_codes.copy_from_slice(codes);
            dst_scales.copy_from_slice(scales);
            let copied = started.map(|_| std::time::Instant::now());
            let archived = storage.finish(owned.freeze())?;
            if let (Some(started), Some(allocated), Some(copied)) = (started, allocated, copied) {
                tracing::debug!(target: "ferrum_models::wan::pose_archive",
                    layer = index, rows = key.rows(), bytes = archived.len(),
                    allocate_zeroed_us = (allocated - started).as_micros(),
                    copy_host_payload_us = (copied - allocated).as_micros(),
                    finish_registration_us = copied.elapsed().as_micros(),
                    "stored packed pose block");
            }
            Ok(HostPoseBlock { bytes: archived, scales: None })
        })
    }
}
