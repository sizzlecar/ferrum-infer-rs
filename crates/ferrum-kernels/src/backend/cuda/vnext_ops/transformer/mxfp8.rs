//! Dynamic group-32 activation quantization for ModelOpt MXFP8 projections.
use super::*;

#[derive(Clone)]
pub(super) struct RoundActivations(CudaFunction);

impl RoundActivations {
    pub(super) fn load(runtime: &CudaDeviceRuntime) -> Result<Self, CudaDeviceRuntimeError> {
        let module = runtime
            .context()
            .load_module(Ptx::from_src(crate::ptx::MXFP8_ROUND.to_owned()))
            .map_err(|e| CudaDeviceRuntimeError::driver("load MXFP8 quantization module", e))?;
        module
            .load_function("mxfp8_round_group32")
            .map(Self)
            .map_err(|e| CudaDeviceRuntimeError::driver("load MXFP8 quantization kernel", e))
    }
    pub(super) fn round(
        &self,
        stream: &CudaStream,
        input: u64,
        output: u64,
        rows: i32,
        width: i32,
    ) -> Result<(), CudaDeviceRuntimeError> {
        if width <= 0 || width % 32 != 0 || rows <= 0 {
            return Err(CudaDeviceRuntimeError::contract(
                "MXFP8 requires positive rows and a multiple-of-32 input width",
            ));
        }
        let elements = (rows as u64) * (width as u64);
        let blocks = u32::try_from(elements.div_ceil(256))
            .ok()
            .filter(|&n| n <= i32::MAX as u32)
            .ok_or_else(|| {
                CudaDeviceRuntimeError::contract("MXFP8 activation grid exceeds CUDA limits")
            })?;
        let mut launch = stream.launch_builder(&self.0);
        launch.arg(&input).arg(&output).arg(&elements);
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| CudaDeviceRuntimeError::driver("quantize group-32 activations", e))?;
        Ok(())
    }
}

pub(super) fn requested(attributes: &BTreeMap<AttributeId, SemanticValue>) -> Result<bool, String> {
    let id = AttributeId::new("projection_precision").map_err(|e| e.to_string())?;
    match attributes.get(&id) {
        None => Ok(false),
        Some(SemanticValue::Text(s)) if s == "bf16" => Ok(false),
        Some(SemanticValue::Text(s)) if s == "mxfp8_group32" => Ok(true),
        _ => Err("unknown projection precision".into()),
    }
}
