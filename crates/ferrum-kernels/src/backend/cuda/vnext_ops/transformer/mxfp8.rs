//! Dynamic group-32 activation quantization for ModelOpt MXFP8 projections.
use super::*;

#[derive(Clone)]
pub(super) struct RoundActivations {
    round: CudaFunction,
    pack: CudaFunction,
    fallback: CudaFunction,
    projector: Option<std::sync::Arc<super::mxfp8_lt::Projector>>,
}

impl RoundActivations {
    pub(super) fn load(runtime: &CudaDeviceRuntime) -> Result<Self, CudaDeviceRuntimeError> {
        let module = runtime
            .context()
            .load_module(Ptx::from_src(crate::ptx::MXFP8_ROUND.to_owned()))
            .map_err(|e| CudaDeviceRuntimeError::driver("load MXFP8 quantization module", e))?;
        let load = |symbol| {
            module
                .load_function(symbol)
                .map_err(|e| CudaDeviceRuntimeError::driver("load MXFP8 group-32 kernel", e))
        };
        Ok(Self {
            round: load("mxfp8_round_group32")?,
            pack: load("mxfp8_pack_group32")?,
            fallback: load("mxfp8_project_group32")?,
            projector: crate::mxfp8_materializer::device_supported(runtime)
                .then(|| {
                    super::mxfp8_lt::Projector::new(runtime.context().clone())
                        .map(std::sync::Arc::new)
                })
                .transpose()?,
        })
    }
    pub(super) fn project(
        &self,
        stream: &CudaStream,
        input: u64,
        ws: [u64; 2],
        scratch: [u64; 2],
        output: u64,
        shape: [i32; 3],
    ) -> Result<(), CudaDeviceRuntimeError> {
        self.pack(stream, input, scratch, shape[0], shape[2])?;
        self.project_packed(stream, ws, scratch, output, shape, shape[1])
    }
    pub(super) fn pack(
        &self,
        stream: &CudaStream,
        input: u64,
        packed: [u64; 2],
        rows: i32,
        width: i32,
    ) -> Result<(), CudaDeviceRuntimeError> {
        let [values, scales] = packed;
        if rows <= 0 || width <= 0 || width % 128 != 0 {
            return Err(CudaDeviceRuntimeError::contract(
                "MXFP8 activations require positive rows and input width divisible by 128",
            ));
        }
        let k = width;
        let mut launch = stream.launch_builder(&self.pack);
        launch
            .arg(&input)
            .arg(&values)
            .arg(&scales)
            .arg(&rows)
            .arg(&k);
        unsafe { launch.launch(config(grid(i64::from(rows) * i64::from(k), 256)?)) }
            .map_err(|e| CudaDeviceRuntimeError::driver("pack group-32 MXFP8 activations", e))?;
        Ok(())
    }
    pub(super) fn project_packed(
        &self,
        stream: &CudaStream,
        weights: [u64; 2],
        packed: [u64; 2],
        output: u64,
        shape: [i32; 3],
        output_stride: i32,
    ) -> Result<(), CudaDeviceRuntimeError> {
        let [rows, n, k] = shape;
        if rows <= 0 || n <= 0 || k <= 0 || n % 128 != 0 || k % 128 != 0 || output_stride < n {
            return Err(CudaDeviceRuntimeError::contract(
                "MXFP8 projection shape or output stride is invalid",
            ));
        }
        let [weight, weight_scales] = weights;
        let [values, scales] = packed;
        let projector = self.projector.as_ref().ok_or_else(|| {
            CudaDeviceRuntimeError::contract("MXFP8 weight on unsupported device")
        })?;
        if !projector.project(
            stream,
            [rows, n, k, output_stride],
            [weight, values],
            [weight_scales, scales],
            output,
        )? {
            let mut launch = stream.launch_builder(&self.fallback);
            launch
                .arg(&weight)
                .arg(&weight_scales)
                .arg(&values)
                .arg(&scales)
                .arg(&output)
                .arg(&rows)
                .arg(&n)
                .arg(&k)
                .arg(&output_stride);
            unsafe { launch.launch(config(grid(i64::from(rows) * i64::from(n), 8)?)) }
                .map_err(|e| CudaDeviceRuntimeError::driver("group-32 MXFP8 projection", e))?;
        }
        Ok(())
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
        let mut launch = stream.launch_builder(&self.round);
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

fn config(blocks: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn grid(elements: i64, chunk: i64) -> Result<u32, CudaDeviceRuntimeError> {
    u32::try_from((elements + chunk - 1) / chunk)
        .ok()
        .filter(|&x| x > 0 && x <= i32::MAX as u32)
        .ok_or_else(|| CudaDeviceRuntimeError::contract("MXFP8 grid exceeds CUDA limits"))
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
