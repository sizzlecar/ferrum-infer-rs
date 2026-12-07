//! Select activation sharing only when the checkpoint's original calibration
//! scalars are bitwise equal; independent gate/up calibrations remain valid.
use super::{Qwen4DecoderConfig, Qwen4MoeWeights};
use ferrum_quantization::SafetensorsArchive;
use ferrum_runtime::Nvfp4GateUpCalibration;
use ferrum_types::Result;
use safetensors::Dtype;
use std::collections::BTreeMap;

pub(super) fn from_archive(
    archive: &SafetensorsArchive,
    config: &Qwen4DecoderConfig,
    format: Qwen4MoeWeights,
) -> Result<BTreeMap<usize, Nvfp4GateUpCalibration>> {
    let mut result = BTreeMap::new();
    if format != Qwen4MoeWeights::ModelOptNvfp4 {
        return Ok(result);
    }
    for layer in 0..config.layers().len() {
        let mode = layer_calibration(archive, layer, config.text.num_experts)?;
        if let Some(shared) = mode {
            result.insert(layer, shared);
        }
    }
    Ok(result)
}

fn layer_calibration(
    archive: &SafetensorsArchive,
    layer: usize,
    experts: u64,
) -> Result<Option<Nvfp4GateUpCalibration>> {
    let mut first = None;
    let mut mode = Nvfp4GateUpCalibration::Uniform;
    let bits = |name: &str| -> Result<Option<u32>> {
        let t = archive.tensor(name)?;
        if t.dtype() != Dtype::F32 || !t.shape().is_empty() {
            return Ok(None);
        }
        let Some(b) = t.bytes().try_into().ok().map(u32::from_le_bytes) else {
            return Ok(None);
        };
        let scale = f32::from_bits(b);
        Ok((scale.is_finite() && scale > 0.).then_some(b))
    };
    for expert in 0..experts {
        let prefix = format!("model.language_model.layers.{layer}.mlp.experts.{expert}");
        let Some(gate) = bits(&format!("{prefix}.gate_proj.input_scale"))? else {
            return Ok(None);
        };
        if bits(&format!("{prefix}.up_proj.input_scale"))? != Some(gate) {
            return Ok(None);
        }
        if *first.get_or_insert(gate) != gate {
            mode = Nvfp4GateUpCalibration::PerExpert
        }
    }
    Ok(first.map(|_| mode))
}
#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{serialize_to_file, TensorView};
    #[test]
    fn checkpoint_calibration_controls_gate_up_reuse() {
        let dir = tempfile::tempdir().unwrap();
        let near = f32::from_bits(0.25f32.to_bits() + 1);
        let mut raws = BTreeMap::new();
        for (layer, pairs) in [
            [(0.25, 0.25), (0.25, 0.25)],
            [(0.25, 0.25), (0.5, 0.5)],
            [(0.25, 0.25), (0.25, near)],
            [(0.0, 0.0), (0.0, 0.0)],
        ]
        .into_iter()
        .enumerate()
        {
            for (id, (gate, up)) in pairs.into_iter().enumerate() {
                for (proj, val) in [("gate", gate), ("up", up)] {
                    raws.insert(format!("model.language_model.layers.{layer}.mlp.experts.{id}.{proj}_proj.input_scale"),val.to_le_bytes());
                }
            }
        }
        let views = raws.iter().map(|(name, bytes)| {
            (
                name.as_str(),
                TensorView::new(Dtype::F32, vec![], bytes).unwrap(),
            )
        });
        serialize_to_file(views, &None, &dir.path().join("model.safetensors")).unwrap();
        let archive = SafetensorsArchive::open(dir.path()).unwrap();
        let expected = [
            Some(Nvfp4GateUpCalibration::Uniform),
            Some(Nvfp4GateUpCalibration::PerExpert),
            None,
            None,
        ];
        for (layer, expect) in expected.into_iter().enumerate() {
            assert_eq!(layer_calibration(&archive, layer, 2).unwrap(), expect);
        }
    }
}
