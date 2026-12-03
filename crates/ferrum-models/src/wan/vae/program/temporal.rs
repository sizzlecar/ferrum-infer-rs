use super::*;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Window {
    /// Ordinary causal Conv3d with two zero frames of history.
    Causal,
    /// Stride two, three taps, valid. The first spatial frame bypasses
    /// this kernel and is prepended after the convolution.
    Down,
    /// Upsampler's 'Rep' sentinel skips the first frame. The next input
    /// chunk starts with empty history for the temporal convolution.
    Up,
    First,
    LastOne,
    LastTwo,
    ZeroTwo,
    Valid,
}

#[derive(Debug, Clone, Copy)]
pub(in crate::wan::vae) struct PlaneMap {
    kind: Window,
    frames: u64,
    channels: u64,
}
impl PlaneMap {
    fn id(&self) -> Result<ProgramValueId, VNextError> {
        let kind = match self.kind {
            Window::Causal => "causal",
            Window::Down => "down",
            Window::Up => "up",
            Window::First => "first",
            Window::LastOne => "last_one",
            Window::LastTwo => "last_two",
            Window::ZeroTwo => "zero_two",
            Window::Valid => "valid",
        };
        ProgramValueId::new(format!(
            "value.wan.vae.map.{kind}.{}.{}",
            self.frames, self.channels
        ))
    }
    fn shape(self) -> [u64; 2] {
        match self.kind {
            Window::Causal => [self.frames, 3 * self.channels],
            Window::Down => [(self.frames - 1) / 2, 3 * self.channels],
            Window::Up => [self.frames - 1, 3 * self.channels],
            Window::First | Window::LastOne => [1, self.channels],
            Window::LastTwo | Window::ZeroTwo => [2, self.channels],
            Window::Valid => [self.frames - 2, 3 * self.channels],
        }
    }
    fn rows(self) -> u64 {
        let [t, c] = self.shape();
        t * c
    }
    // Input plane IDs run (time,channel). Conv2d's input channels run
    // (original input channel,temporal kernel tap) in OITHW weight order.
    fn source(self, row: u64) -> i32 {
        match self.kind {
            Window::First => return row as i32,
            Window::LastOne => return ((self.frames - 1) * self.channels + row) as i32,
            Window::LastTwo => {
                return (self.frames * self.channels + row)
                    .checked_sub(2 * self.channels)
                    .map_or(-1, |r| r as i32)
            }
            Window::ZeroTwo => return -1,
            _ => {}
        }
        let k = row % 3;
        let ch = (row / 3) % self.channels;
        let out = row / 3 / self.channels;
        let t = match self.kind {
            Window::Causal => (out + k).checked_sub(2),
            Window::Down => Some(2 * out + k),
            Window::Up => (out + k).checked_sub(2).map(|v| v + 1),
            Window::Valid => Some(out + k),
            Window::First | Window::LastOne | Window::LastTwo | Window::ZeroTwo => unreachable!(),
        };
        t.map_or(-1, |t| (t * self.channels + ch) as i32)
    }
    pub(in crate::wan::vae) fn managed(
        self,
        host: &HostMemoryAccount,
    ) -> Result<ManagedHostTensor, VNextError> {
        let rows = self.rows();
        let bytes = usize::try_from(
            rows.checked_mul(4)
                .ok_or_else(|| invalid("temporal index byte count overflow"))?,
        )
        .map_err(invalid)?;
        let mut buffer = host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, bytes)
            .map_err(invalid)?;
        for (row, dst) in buffer.as_mut().chunks_exact_mut(4).enumerate() {
            dst.copy_from_slice(&self.source(row as u64).to_le_bytes());
        }
        ManagedHostTensor::new(
            self.id()?,
            ResolvedTensorSpec::new(
                vec![rows],
                ElementType::I32,
                ResolvedTensorLayout::Contiguous,
            )?,
            buffer.freeze(),
        )
    }
}

impl Graph {
    pub(super) fn planes(
        &mut self,
        n: &str,
        x: &FrameTensor,
    ) -> Result<ProgramValueId, VNextError> {
        let [t, c, h, w] = x.dims;
        self.emit(
            n,
            NCHW_TO_PLANE_ROWS_BF16_OPERATION_ID,
            vec![x.id.clone()],
            [1, t * c, h * w],
            attrs([])?,
        )
    }
    pub(super) fn to_image(
        &mut self,
        n: &str,
        rows: ProgramValueId,
        dims: [u64; 4],
    ) -> Result<FrameTensor, VNextError> {
        let [t, c, h, w] = dims;
        self.image(
            n,
            PLANE_ROWS_TO_NCHW_BF16_OPERATION_ID,
            vec![rows],
            dims,
            attrs([
                ("batch", SemanticValue::Unsigned(t)),
                ("channels", SemanticValue::Unsigned(c)),
                ("height", SemanticValue::Unsigned(h)),
                ("width", SemanticValue::Unsigned(w)),
            ])?,
        )
    }
    pub(super) fn gather_planes(
        &mut self,
        n: &str,
        x: &FrameTensor,
        kind: Window,
    ) -> Result<(ProgramValueId, [u64; 4]), VNextError> {
        let [t, c, h, w] = x.dims;
        let map = PlaneMap {
            kind,
            frames: t,
            channels: c,
        };
        if t * c > i32::MAX as u64 {
            return Err(invalid("temporal plane IDs exceed I32"));
        }
        let map_id = map.id()?;
        if self.maps.insert(map_id.clone(), map).is_none() {
            self.specs
                .insert(map_id.clone(), tensor(vec![map.rows()], ElementType::I32));
        }
        let rows = self.planes(&format!("{n}.planes"), x)?;
        let result = self.emit(
            &format!("{n}.rows"),
            ROW_INDEX_GATHER_OR_ZERO_BF16_OPERATION_ID,
            vec![rows, map_id],
            [1, map.rows(), h * w],
            attrs([])?,
        )?;
        let [new_t, new_c] = map.shape();
        Ok((result, [new_t, new_c, h, w]))
    }
    pub(super) fn halo(
        &mut self,
        n: &str,
        x: &FrameTensor,
        kind: Window,
    ) -> Result<FrameTensor, VNextError> {
        let (rows, dims) = self.gather_planes(n, x, kind)?;
        self.to_image(n, rows, dims)
    }
    fn prepend_first(
        &mut self,
        n: &str,
        bypass: &FrameTensor,
        tail: &FrameTensor,
    ) -> Result<FrameTensor, VNextError> {
        let [_, c, h, w] = bypass.dims;
        let [t, out, _, _] = tail.dims;
        let (rows, _) = self.gather_planes(&format!("{n}.first"), bypass, Window::First)?;
        let first = self.emit(
            &format!("{n}.first.matrix"),
            MERGE_LEADING_BATCH_BF16_VIEW_OPERATION_ID,
            vec![rows],
            [c, h * w],
            attrs([])?,
        )?;
        let rows = self.planes(&format!("{n}.tail.planes"), tail)?;
        let tail = self.emit(
            &format!("{n}.tail.matrix"),
            MERGE_LEADING_BATCH_BF16_VIEW_OPERATION_ID,
            vec![rows],
            [t * out, h * w],
            attrs([])?,
        )?;
        let all = c + t * out;
        let joined = self.emit(
            &format!("{n}.concat"),
            BATCHED_ROW_CONCAT_BF16_OPERATION_ID,
            vec![first, tail],
            [all, h * w],
            attrs([("batch", SemanticValue::Unsigned(1))])?,
        )?;
        let rows = self.emit(
            &format!("{n}.concat.planes"),
            SPLIT_LEADING_BATCH_BF16_VIEW_OPERATION_ID,
            vec![joined],
            [1, all, h * w],
            attrs([])?,
        )?;
        // Upsampler tail is [T,2*C,H,W], already ordered (time,phase,C).
        self.to_image(n, rows, [all / c, c, h, w])
    }
    pub(super) fn resample_time(
        &mut self,
        n: &str,
        x: &FrameTensor,
        up: bool,
    ) -> Result<FrameTensor, VNextError> {
        let c = x.dims[1];
        let halo = self.halo(
            &format!("{n}.history"),
            x,
            if up { Window::Up } else { Window::Down },
        )?;
        let tail = self.conv(
            &format!("{n}.time_conv"),
            &halo,
            if up { 2 * c } else { c },
            SpatialKernel::Point,
        )?;
        self.prepend_first(&format!("{n}.time"), x, &tail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rows(kind: Window, t: u64, c: u64) -> Vec<i32> {
        let m = PlaneMap {
            kind,
            frames: t,
            channels: c,
        };
        (0..m.rows()).map(|i| m.source(i)).collect()
    }
    #[test]
    fn causal_frames_are_interleaved_by_original_input_channel_and_tap() {
        assert_eq!(
            rows(Window::Causal, 3, 2),
            [-1, -1, 0, -1, -1, 1, -1, 0, 2, -1, 1, 3, 0, 2, 4, 1, 3, 5]
        );
    }
    #[test]
    fn downsampling_uses_the_first_frame_and_upsampling_skips_it() {
        assert_eq!(
            rows(Window::Down, 5, 2),
            [0, 2, 4, 1, 3, 5, 4, 6, 8, 5, 7, 9]
        );
        assert_eq!(
            rows(Window::Up, 3, 2),
            [-1, -1, 2, -1, -1, 3, -1, 2, 4, -1, 3, 5]
        );
        assert_eq!(rows(Window::First, 5, 2), [0, 1]);
    }
}
