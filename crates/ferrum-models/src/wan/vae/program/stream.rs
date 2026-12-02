use super::*;

impl Graph {
    fn previous(
        &mut self,
        n: &str,
        x: &FrameTensor,
        frames: u64,
    ) -> Result<FrameTensor, VNextError> {
        let [_, c, h, w] = x.dims;
        let dims = [frames, c, h, w];
        let id = ProgramValueId::new(format!("value.wan.vae.cache.in.{n}"))?;
        let spec = tensor(dims, ElementType::Bf16);
        spec.validate(n)?;
        self.specs.insert(id.clone(), spec.clone());
        self.cache_inputs.insert(id.clone(), spec);
        Ok(FrameTensor { id, dims })
    }
    fn remember(&mut self, n: &str, x: &FrameTensor, window: Window) -> Result<(), VNextError> {
        let y = self.halo(&format!("cache.out.{n}"), x, window)?;
        self.cache_outputs
            .insert(y.id, tensor(y.dims, ElementType::Bf16));
        Ok(())
    }
    /// Concatenate whole TCHW time planes, preserving every BF16 bit.
    fn with_previous(
        &mut self,
        n: &str,
        x: &FrameTensor,
        frames: u64,
    ) -> Result<FrameTensor, VNextError> {
        let prev = self.previous(n, x, frames)?;
        let [t, c, h, w] = x.dims;
        let name = format!("{n}.stream");
        let mut matrices = vec![];
        for (part, v) in [("past", &prev), ("current", x)] {
            let rows = self.planes(&format!("{name}.{part}.rows"), v)?;
            matrices.push(self.emit(
                &format!("{name}.{part}.matrix"),
                MERGE_LEADING_BATCH_BF16_OPERATION_ID,
                vec![rows],
                [v.dims[0] * c, h * w],
                attrs([])?,
            )?);
        }
        let all = (t + frames) * c;
        let matrix = self.emit(
            &format!("{name}.concat"),
            BATCHED_ROW_CONCAT_BF16_OPERATION_ID,
            matrices,
            [all, h * w],
            attrs([("batch", SemanticValue::Unsigned(1))])?,
        )?;
        let rows = self.emit(
            &format!("{name}.rows"),
            SPLIT_LEADING_BATCH_BF16_OPERATION_ID,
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
