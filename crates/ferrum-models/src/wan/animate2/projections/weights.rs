use super::*;
/// The original dense BF16 projection tensors. Only the patch convolution
/// widens its small kernel and bias to the Comfy FP32 compute boundary.
pub struct WanProjectionWeights<'a> {
    checkpoint: &'a WanAnimate2Checkpoint,
    host: &'a HostMemoryAccount,
    components: BTreeMap<WeightId, WeightComponentSpec>,
}
impl WanProjection {
    /// Attach the original source to a compiled projection without rebuilding its graph.
    pub fn weight_source_from_family<'a>(
        self,
        checkpoint: &'a WanAnimate2Checkpoint,
        host: &'a HostMemoryAccount,
        family: &PreparedModelFamily,
    ) -> Result<WanProjectionWeights<'a>, VNextError> {
        if family.family_id().as_str() != FAMILY
            || family.canonical_config() != &serde_json::to_value(self).map_err(invalid)?
        {
            return Err(invalid(
                "prepared projection does not match its source configuration",
            ));
        }
        let components = family
            .stored_weight_schema()?
            .components
            .iter()
            .map(|w| (w.id.clone(), w.clone()))
            .collect();
        Ok(WanProjectionWeights {
            checkpoint,
            host,
            components,
        })
    }
    pub fn weight_source<'a>(
        self,
        checkpoint: &'a WanAnimate2Checkpoint,
        host: &'a HostMemoryAccount,
    ) -> Result<WanProjectionWeights<'a>, VNextError> {
        Ok(WanProjectionWeights {
            checkpoint,
            host,
            components: graph::build(self)?
                .weights
                .components
                .into_iter()
                .map(|w| (w.id.clone(), w))
                .collect(),
        })
    }
}
impl WeightComponentSource for WanProjectionWeights<'_> {
    fn component<'a>(
        &'a self,
        c: &WeightComponentSpec,
    ) -> Result<WeightComponentPayload<'a>, VNextError> {
        let [name] = c.external_names.as_slice() else {
            return Err(invalid("expected one projection tensor"));
        };
        if self.components.get(&c.id) != Some(c) {
            return Err(invalid("unexpected projection component"));
        }
        let raw = self
            .checkpoint
            .weight_source()
            .archive()
            .tensor(name)
            .map_err(invalid)?;
        let source_shape = if name == "patch_embedding.weight" {
            vec![WIDTH, 36, 1, 2, 2]
        } else {
            c.dimensions.clone()
        };
        if raw.dtype() != safetensors::Dtype::BF16 || raw.shape() != source_shape {
            return Err(invalid("mismatched projection archive"));
        }
        if matches!(
            c.encoding,
            WeightEncoding::Dense {
                element_type: ElementType::F32
            }
        ) {
            let bytes = raw
                .bytes()
                .len()
                .checked_mul(2)
                .ok_or_else(|| invalid("patch weight length overflow"))?;
            let mut data = self
                .host
                .allocate_zeroed(HostMemoryClass::WeightBacking, bytes)
                .map_err(invalid)?;
            for (pair, target) in raw
                .bytes()
                .chunks_exact(2)
                .zip(data.as_mut().chunks_exact_mut(4))
            {
                let x = bf16::from_le_bytes([pair[0], pair[1]]).to_f32();
                target.copy_from_slice(&x.to_le_bytes());
            }
            return WeightComponentPayload::from_managed_host(
                c,
                vec![name.clone()],
                vec![raw.source_file().into()],
                c.dimensions.clone(),
                ElementType::F32,
                data.freeze(),
            );
        }
        WeightComponentPayload::new(
            c,
            name,
            raw.source_file(),
            c.dimensions.clone(),
            ElementType::Bf16,
            raw.bytes(),
        )?
        .with_retained_host_memory(raw.retained_host_memory().clone())
    }
}
