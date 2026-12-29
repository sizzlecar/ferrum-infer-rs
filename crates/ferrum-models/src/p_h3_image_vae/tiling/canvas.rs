//! Ordered, transactional stitching of completed F32 tiles. Vertical overlap
//! consumes the previous blended strip before horizontal overlap consumes the
//! blended left tail. Final pixel normalization occurs after the whole canvas.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PH3ImageVaeCanvasDomain {
    RawDecoder,
    UnitRgb,
}

pub(crate) struct PH3ImageVaeCanvas {
    plan: PH3ImageVaeTilePlan,
    host: HostMemoryAccount,
    batch: usize,
    channels: usize,
    next: usize,
    canvas: ManagedHostBuffer,
    strip: Option<ManagedHostBytes>,
    building_strip: Option<ManagedHostBuffer>,
    left: Option<ManagedHostBytes>,
}
impl PH3ImageVaeCanvas {
    pub const BLEND_PROFILE_ID: &'static str =
        "p_h3_image.vae.tile_blend.f32.vertical_then_horizontal.separate_mul_add.v1";

    pub fn new(
        plan: PH3ImageVaeTilePlan,
        host: HostMemoryAccount,
        batch: usize,
        channels: usize,
    ) -> Result<Self> {
        ensure!(
            batch > 0 && channels > 0,
            "canvas batch and channel dimensions must be positive"
        );
        let tensor = f32_spec(&[batch, channels, plan.y.length, plan.x.length])?;
        let canvas = host.allocate_zeroed(HostMemoryClass::Output, byte_len(&tensor)?)?;
        Ok(Self {
            plan,
            host,
            batch,
            channels,
            next: 0,
            canvas,
            strip: None,
            building_strip: None,
            left: None,
        })
    }
    /// Bound simultaneously live canvas/work/old+new strip/old+new tail owners.
    /// The caller separately budgets completed decoder readbacks and input
    /// tiles. Each allocation's real alignment is included independently.
    pub fn output_peak(
        host: &HostMemoryAccount,
        plan: &PH3ImageVaeTilePlan,
        batch: usize,
        channels: usize,
    ) -> Result<usize> {
        let backing = |height, width| -> Result<usize> {
            if height == 0 || width == 0 {
                return Ok(0);
            }
            Ok(host.backing_bytes(byte_len(&f32_spec(&[batch, channels, height, width])?)?)?)
        };
        let strip = backing(
            plan.y.overlaps.iter().copied().max().unwrap_or(0),
            plan.x.length,
        )?;
        let tail = backing(
            plan.y.extent,
            plan.x.overlaps.iter().copied().max().unwrap_or(0),
        )?;
        [
            backing(plan.y.length, plan.x.length)?,
            backing(plan.y.extent, plan.x.extent)?,
            strip,
            strip,
            tail,
            tail,
        ]
        .into_iter()
        .try_fold(0usize, |a, b| {
            a.checked_add(b).context("canvas Host peak overflows")
        })
    }
    pub fn next_tile(&self) -> Result<PH3ImageVaeTile> {
        self.plan.tile(self.next)
    }
    pub fn completed_tiles(&self) -> usize {
        self.next
    }

    pub fn push(
        &mut self,
        index: usize,
        tensor: &ResolvedTensorSpec,
        source: &ManagedHostBytes,
    ) -> Result<()> {
        ensure!(
            index == self.next,
            "VAE tiles must commit in declared row-major order"
        );
        let tile = self.plan.tile(index)?;
        let expected = f32_spec(&[self.batch, self.channels, tile.height, tile.width])?;
        ensure!(
            tensor == &expected
                && source.len() == byte_len(&expected)?
                && self.host.owns(source)
                && source.class() == HostMemoryClass::Output,
            "completed tile differs from its shape or original Output owner"
        );
        ensure!(
            source
                .bytes()
                .chunks_exact(4)
                .all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite()),
            "completed VAE tile contains nonfinite pixels"
        );
        ensure!(
            (tile.overlap_top > 0) == self.strip.is_some()
                && (tile.overlap_left > 0) == self.left.is_some(),
            "tile neighbours differ from the declared traversal"
        );
        let mut working = self
            .host
            .allocate_zeroed(HostMemoryClass::Output, source.len())?;
        working.as_mut().copy_from_slice(source.bytes());
        if let Some(strip) = &self.strip {
            ensure!(
                strip.len()
                    == byte_len(&f32_spec(&[
                        self.batch,
                        self.channels,
                        tile.overlap_top,
                        self.plan.x.length
                    ])?)?,
                "vertical strip extent differs"
            );
            for bc in 0..self.batch * self.channels {
                for y in 0..tile.overlap_top {
                    let a = ((bc * tile.overlap_top + y) * self.plan.x.length + tile.x) * 4;
                    let b = (bc * tile.height + y) * tile.width * 4;
                    let ratio = y as f32 / tile.overlap_top as f32;
                    blend_row(
                        &strip.bytes()[a..a + tile.width * 4],
                        &mut working.as_mut()[b..b + tile.width * 4],
                        |_| ratio,
                    )?;
                }
            }
        }
        if let Some(left) = &self.left {
            ensure!(
                left.len()
                    == byte_len(&f32_spec(&[
                        self.batch,
                        self.channels,
                        tile.height,
                        tile.overlap_left
                    ])?)?,
                "left tail extent differs"
            );
            for bc in 0..self.batch * self.channels {
                for y in 0..tile.height {
                    let a = (bc * tile.height + y) * tile.overlap_left * 4;
                    let b = (bc * tile.height + y) * tile.width * 4;
                    let len = tile.overlap_left * 4;
                    blend_row(
                        &left.bytes()[a..a + len],
                        &mut working.as_mut()[b..b + len],
                        |x| x as f32 / tile.overlap_left as f32,
                    )?;
                }
            }
        }
        // Allocate every new neighbour before modifying any persistent owner.
        // A late capacity failure leaves the cursor, canvas and prior seams
        // unchanged, so the same completed tile may be retried safely.
        let mut new_left = if tile.trim_right > 0 {
            Some(self.host.allocate_zeroed(
                HostMemoryClass::Output,
                byte_len(&f32_spec(&[
                    self.batch,
                    self.channels,
                    tile.height,
                    tile.trim_right,
                ])?)?,
            )?)
        } else {
            None
        };
        let mut new_strip = if tile.x == 0 && tile.trim_bottom > 0 {
            Some(self.host.allocate_zeroed(
                HostMemoryClass::Output,
                byte_len(&f32_spec(&[
                    self.batch,
                    self.channels,
                    tile.trim_bottom,
                    self.plan.x.length,
                ])?)?,
            )?)
        } else {
            None
        };
        let kept_width = tile.width - tile.trim_right;
        let kept_height = tile.height - tile.trim_bottom;
        if let Some(left) = new_left.as_mut() {
            for bc in 0..self.batch * self.channels {
                for y in 0..tile.height {
                    let a = ((bc * tile.height + y) * tile.width + kept_width) * 4;
                    let b = (bc * tile.height + y) * tile.trim_right * 4;
                    left.as_mut()[b..b + tile.trim_right * 4]
                        .copy_from_slice(&working.as_ref()[a..a + tile.trim_right * 4]);
                }
            }
        }
        let strip = match new_strip.as_mut() {
            Some(strip) => Some(strip),
            None => self.building_strip.as_mut(),
        };
        if let Some(strip) = strip {
            for bc in 0..self.batch * self.channels {
                for y in 0..tile.trim_bottom {
                    let a = ((bc * tile.height + kept_height + y) * tile.width) * 4;
                    let b = ((bc * tile.trim_bottom + y) * self.plan.x.length + tile.x) * 4;
                    strip.as_mut()[b..b + kept_width * 4]
                        .copy_from_slice(&working.as_ref()[a..a + kept_width * 4]);
                }
            }
        }
        for bc in 0..self.batch * self.channels {
            for y in 0..kept_height {
                let a = (bc * tile.height + y) * tile.width * 4;
                let b = ((bc * self.plan.y.length + tile.y + y) * self.plan.x.length + tile.x) * 4;
                self.canvas.as_mut()[b..b + kept_width * 4]
                    .copy_from_slice(&working.as_ref()[a..a + kept_width * 4]);
            }
        }
        self.left = new_left.map(ManagedHostBuffer::freeze);
        if new_strip.is_some() {
            self.building_strip = new_strip;
        }
        self.next += 1;
        if self.next % self.plan.x.starts.len() == 0 {
            self.strip = self.building_strip.take().map(ManagedHostBuffer::freeze);
            self.left = None;
        }
        Ok(())
    }
    pub fn finish(
        mut self,
        domain: PH3ImageVaeCanvasDomain,
    ) -> Result<(ResolvedTensorSpec, ManagedHostBytes)> {
        ensure!(
            self.next == self.plan.count,
            "cannot publish an incomplete VAE canvas"
        );
        if domain == PH3ImageVaeCanvasDomain::UnitRgb {
            ensure!(
                self.channels == 3,
                "unit RGB finalization requires exactly three channels"
            );
            let positions = self.plan.x.length * self.plan.y.length;
            let planes = self.canvas.as_mut().chunks_exact_mut(positions * 4);
            for (index, plane) in planes.enumerate() {
                super::super::image_layout::finalize_rgb_plane(plane, index % 3);
            }
        }
        let tensor = f32_spec(&[
            self.batch,
            self.channels,
            self.plan.y.length,
            self.plan.x.length,
        ])?;
        Ok((tensor, self.canvas.freeze()))
    }
}

// Both slices contain one F32 overlap row. Only the uncommitted tile is
// touched. If a blend overflows, the caller can still retry the original tile.
fn blend_row(previous: &[u8], current: &mut [u8], ratio: impl Fn(usize) -> f32) -> Result<()> {
    debug_assert_eq!(previous.len(), current.len());
    let pairs = previous
        .as_chunks::<4>()
        .0
        .iter()
        .zip(current.as_chunks_mut::<4>().0);
    let mut finite = true;
    for (x, (a, b)) in pairs.enumerate() {
        let t = ratio(x);
        let left = f32::from_le_bytes(*a) * (1.0 - t);
        let right = f32::from_le_bytes(*b) * t;
        let result = left + right;
        finite &= result.is_finite();
        *b = result.to_le_bytes();
    }
    ensure!(finite, "VAE tile blend overflowed its F32 profile");
    Ok(())
}
