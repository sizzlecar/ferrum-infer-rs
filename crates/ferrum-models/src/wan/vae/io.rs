use super::{WanVaeConfig, WanVaeDirection, WanVaeFamily};
use anyhow::{ensure, Context, Result};
use ferrum_execution::TensorExecutionOutput;
use ferrum_runtime::{
    ElementType, HostMemoryAccount, HostMemoryClass, ManagedHostTensor, ProgramValueId,
    ResolvedTensorLayout, ResolvedTensorSpec,
};
use half::bf16;

#[derive(Clone, Copy)]
enum Order {
    ChannelTime,
    RgbLast,
}
struct Frames {
    t: usize,
    c: usize,
    hw: usize,
    elements: usize,
}
impl Frames {
    fn new(dims: [u64; 4]) -> Result<Self> {
        let [t, c, h, w] = dims.map(usize::try_from);
        let (t, c) = (t?, c?);
        let hw = h?.checked_mul(w?).context("VAE spatial plane overflow")?;
        let elements = t
            .checked_mul(c)
            .and_then(|n| n.checked_mul(hw))
            .context("VAE element count overflow")?;
        Ok(Self { t, c, hw, elements })
    }
    fn offset(&self, order: Order, t: usize, c: usize, p: usize) -> usize {
        match order {
            Order::ChannelTime => (c * self.t + t) * self.hw + p,
            Order::RgbLast => (t * self.hw + p) * self.c + c,
        }
    }
}
impl WanVaeConfig {
    /// Bind one raw, contiguous [1,C,T,H,W] float tensor. Encode expects
    /// model-domain pixels in [-1,1]; decode expects a raw posterior latent.
    pub fn input_ncthw(&self, host: &HostMemoryAccount, data: &[f32]) -> Result<ManagedHostTensor> {
        self.input(host, data, Order::ChannelTime)
    }
    /// Bind fitted, contiguous [T,H,W,3] pixels in [0,1]. The model-domain
    /// affine is evaluated in F32 prior to the checked BF16 conversion.
    pub fn encoder_rgb_input(
        &self,
        host: &HostMemoryAccount,
        rgb: &[f32],
    ) -> Result<ManagedHostTensor> {
        ensure!(
            self.direction == WanVaeDirection::Encode,
            "expected Wan VAE encoder config"
        );
        self.input(host, rgb, Order::RgbLast)
    }
    fn input(
        &self,
        host: &HostMemoryAccount,
        data: &[f32],
        order: Order,
    ) -> Result<ManagedHostTensor> {
        self.validate()?;
        let dims = self.input_dims();
        let layout = Frames::new(dims)?;
        ensure!(
            data.len() == layout.elements,
            "incorrect Wan VAE input length"
        );
        let bytes = layout
            .elements
            .checked_mul(2)
            .context("VAE input byte count overflow")?;
        let mut buffer = host.allocate_zeroed(HostMemoryClass::InputPreprocess, bytes)?;
        let mut target = buffer.as_mut().chunks_exact_mut(2);
        for t in 0..layout.t {
            for c in 0..layout.c {
                for p in 0..layout.hw {
                    let input = data[layout.offset(order, t, c, p)];
                    let value = match order {
                        Order::ChannelTime => input,
                        Order::RgbLast => {
                            ensure!(
                                (0.0..=1.0).contains(&input),
                                "non-finite or out-of-range Wan VAE RGB input"
                            );
                            input * 2.0 - 1.0
                        }
                    };
                    let bits = bf16::from_f32(value);
                    ensure!(bits.is_finite(), "Wan VAE input exceeds finite BF16");
                    target
                        .next()
                        .expect("exact frame extent")
                        .copy_from_slice(&bits.to_bits().to_le_bytes());
                }
            }
        }
        Ok(ManagedHostTensor::new(
            ProgramValueId::new(WanVaeFamily::INPUT_ID)?,
            ResolvedTensorSpec::new(
                dims.to_vec(),
                ElementType::Bf16,
                ResolvedTensorLayout::Contiguous,
            )?,
            buffer.freeze(),
        )?)
    }
    /// Promote model-domain BF16 output to contiguous [1,C,T,H,W].
    pub fn output_ncthw(&self, readback: &TensorExecutionOutput, output: &mut [f32]) -> Result<()> {
        self.output(readback, output, Order::ChannelTime)
    }
    /// Convert decoded model-domain pixels into contiguous [T,H,W,3] F32
    /// RGB, using the source wrapper's promotion, affine and clamp order.
    pub fn decoder_rgb_output(
        &self,
        readback: &TensorExecutionOutput,
        output: &mut [f32],
    ) -> Result<()> {
        ensure!(
            self.direction == WanVaeDirection::Decode,
            "expected Wan VAE decoder config"
        );
        self.output(readback, output, Order::RgbLast)
    }
    fn output(
        &self,
        readback: &TensorExecutionOutput,
        output: &mut [f32],
        order: Order,
    ) -> Result<()> {
        self.validate()?;
        ensure!(
            readback.value_id().as_str() == self.output_id()
                && readback.tensor().dimensions() == self.output_dims()
                && readback.tensor().element_type() == ElementType::Bf16
                && readback.tensor().layout() == &ResolvedTensorLayout::Contiguous,
            "unexpected Wan VAE readback"
        );
        unpack(
            Frames::new(self.output_dims())?,
            readback.bytes().bytes(),
            output,
            order,
        )
    }
}
fn unpack(layout: Frames, bytes: &[u8], out: &mut [f32], order: Order) -> Result<()> {
    ensure!(
        out.len() == layout.elements && Some(bytes.len()) == layout.elements.checked_mul(2),
        "incorrect Wan VAE readback length"
    );
    let mut src = bytes.chunks_exact(2);
    for t in 0..layout.t {
        for c in 0..layout.c {
            for p in 0..layout.hw {
                let b = src.next().expect("validated frame extent");
                let v = bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32();
                out[layout.offset(order, t, c, p)] = match order {
                    Order::ChannelTime => v,
                    Order::RgbLast => ((v + 1.0) / 2.0).clamp(0.0, 1.0),
                };
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn multi_frame_transport_and_rgb_decode() {
        let stored: Vec<_> = [-3., -1., 0., 1., 2., 0.5]
            .into_iter()
            .flat_map(|f| bf16::from_f32(f).to_bits().to_le_bytes())
            .collect();
        let mut out = [f32::NAN; 6];
        unpack(
            Frames::new([2, 3, 1, 1]).unwrap(),
            &stored,
            &mut out,
            Order::ChannelTime,
        )
        .unwrap();
        assert_eq!(out, [-3., 1., -1., 2., 0., 0.5]);
        unpack(
            Frames::new([2, 3, 1, 1]).unwrap(),
            &stored,
            &mut out,
            Order::RgbLast,
        )
        .unwrap();
        assert_eq!(out, [0., 0., 0.5, 1., 1., 0.75]);
    }
    #[test]
    fn encoder_rgb_input_strides_and_domain_affine() {
        use ferrum_runtime::{HostMemoryClassLimits, HostMemoryLimits};
        let limit = 4096;
        let host = HostMemoryAccount::new(
            HostMemoryLimits::new(
                limit,
                HostMemoryClassLimits {
                    input_preprocess_bytes: limit,
                    output_bytes: limit,
                    transfer_staging_bytes: limit,
                    weight_backing_bytes: limit,
                },
            )
            .unwrap(),
        );
        let config = WanVaeConfig::new(WanVaeDirection::Encode, 5, 8, 8).unwrap();
        let rgb: Vec<_> = (0..5 * 64)
            .flat_map(|i| [i as f32 / 512., 0.5, 1.0])
            .collect();
        let actual = config.encoder_rgb_input(&host, &rgb).unwrap();
        let mut result = vec![0.; rgb.len()];
        unpack(
            Frames::new(config.input_dims()).unwrap(),
            actual.bytes().bytes(),
            &mut result,
            Order::RgbLast,
        )
        .unwrap();
        for (actual, want) in result.into_iter().zip(rgb) {
            assert_eq!(actual, (bf16::from_f32(want * 2. - 1.).to_f32() + 1.) / 2.)
        }
    }
}
