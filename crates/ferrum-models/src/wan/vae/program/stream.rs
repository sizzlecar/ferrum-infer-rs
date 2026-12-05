use super::*;

impl Graph {
    fn plane_matrix(&mut self, name: &str, x: &FrameTensor) -> Result<ProgramValueId, VNextError> {
        let [t, c, h, w] = x.dims;
        let rows = self.planes(&format!("{name}.rows"), x)?;
        self.emit(
            &format!("{name}.matrix"),
            MERGE_LEADING_BATCH_BF16_VIEW_OPERATION_ID,
            vec![rows],
            [t * c, h * w],
            attrs([])?,
        )
    }
    fn remember(&mut self, n: &str, x: &FrameTensor, window: Window) -> Result<(), VNextError> {
        let name = format!("cache.out.{n}");
        let (id, spec) = if self.device_history {
            let (rows, [t, c, h, w]) = self.gather_planes(&name, x, window)?;
            let dims = [t * c, h * w];
            let id = self.emit(
                &name,
                MERGE_LEADING_BATCH_BF16_OPERATION_ID,
                vec![rows],
                dims,
                attrs([])?,
            )?;
            (id, tensor(dims, ElementType::Bf16))
        } else {
            let y = self.halo(&name, x, window)?;
            (y.id, tensor(y.dims, ElementType::Bf16))
        };
        self.cache_outputs.insert(id, spec);
        Ok(())
    }
    /// Fixed request state has the concat operator's input shape. Its first
    /// consumer reads the original allocation and writes a distinct activation.
    fn with_previous(
        &mut self,
        n: &str,
        x: &FrameTensor,
        frames: u64,
    ) -> Result<FrameTensor, VNextError> {
        let [t, c, h, w] = x.dims;
        let name = format!("{n}.stream");
        let id = ProgramValueId::new(format!("value.wan.vae.cache.in.{n}"))?;
        let spec = if self.device_history {
            tensor([frames * c, h * w], ElementType::Bf16)
        } else {
            tensor([frames, c, h, w], ElementType::Bf16)
        };
        spec.validate(n)?;
        self.specs.insert(id.clone(), spec.clone());
        self.cache_inputs.insert(id.clone(), spec);
        let past = if self.device_history {
            id
        } else {
            self.plane_matrix(
                &format!("{name}.past"),
                &FrameTensor {
                    id,
                    dims: [frames, c, h, w],
                },
            )?
        };
        let current = self.plane_matrix(&format!("{name}.current"), x)?;
        let all = (t + frames) * c;
        let matrix = self.emit(
            &format!("{name}.concat"),
            BATCHED_ROW_CONCAT_BF16_OPERATION_ID,
            vec![past, current],
            [all, h * w],
            attrs([("batch", SemanticValue::Unsigned(1))])?,
        )?;
        let rows = self.emit(
            &format!("{name}.rows"),
            SPLIT_LEADING_BATCH_BF16_VIEW_OPERATION_ID,
            vec![matrix],
            [1, all, h * w],
            attrs([])?,
        )?;
        self.to_image(&name, rows, [t + frames, c, h, w])
    }
    pub(super) fn causal_stream(
        &mut self,
        n: &str,
        x: &FrameTensor,
    ) -> Result<FrameTensor, VNextError> {
        if self.phase == WanVaePhase::First {
            self.remember(n, x, Window::LastTwo)?;
            // The first-frame plan installs only the last temporal weight tap.
            return Ok(x.clone());
        }
        let joined = self.with_previous(n, x, 2)?;
        self.remember(n, if x.dims[0] >= 2 { x } else { &joined }, Window::LastTwo)?;
        self.halo(&format!("{n}.history"), &joined, Window::Valid)
    }
    pub(super) fn stream_resample(
        &mut self,
        n: &str,
        x: &FrameTensor,
        up: bool,
    ) -> Result<FrameTensor, VNextError> {
        let [t, c, h, w] = x.dims;
        let op = format!("{n}.time_conv");
        if self.phase == WanVaePhase::First {
            // The first temporal upsample stores the Rep sentinel, so the
            // next chunk's own time conv starts with two zero history frames.
            self.remember(&op, x, if up { Window::ZeroTwo } else { Window::LastOne })?;
            return Ok(x.clone());
        }
        let joined = self.with_previous(&op, x, if up { 2 } else { 1 })?;
        self.remember(
            &op,
            if up && t < 2 { &joined } else { x },
            if up { Window::LastTwo } else { Window::LastOne },
        )?;
        let halo = self.halo(
            &format!("{op}.history"),
            &joined,
            if up { Window::Valid } else { Window::Down },
        )?;
        let y = self.conv(&op, &halo, if up { 2 * c } else { c }, SpatialKernel::Point)?;
        if !up {
            return Ok(y);
        }
        let rows = self.planes(&format!("{n}.phase.rows"), &y)?;
        self.to_image(&format!("{n}.phase"), rows, [2 * t, c, h, w])
    }
}
