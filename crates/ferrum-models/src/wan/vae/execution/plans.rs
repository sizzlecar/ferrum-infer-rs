//! Immutable graph metadata shared by Wan requests on one CUDA composition.
use super::*;
use crate::wan::vae::program::{self, PlaneMap};
use std::sync::{Mutex, Weak};

pub(super) struct Prepared<R: DeviceRuntime> {
    config: WanVaeConfig,
    pub(super) compiled: CompiledTensorComponent<R>,
    pub(super) maps: Vec<PlaneMap>,
    pub(super) history: Vec<TensorRequestStateMapping>,
    pub(super) history_bytes: usize,
}
type Entry<R> = Mutex<Option<Arc<Prepared<R>>>>;
/// Keep the last geometry per direction and phase. Live executions retain their
/// own metadata while a different geometry replaces a slot. No request state,
/// weights, Host buffers or GGUF/safetensors source is cached here.
pub struct WanVaePlanCache<R: DeviceRuntime> {
    runtime: Weak<R>,
    catalog: CapabilityCatalog,
    policy: TensorComponentPolicy,
    entries: [Entry<R>; 6],
    fused_spatial_attention: bool,
}
impl<R: DeviceRuntime> WanVaePlanCache<R> {
    pub fn new(
        runtime: &Arc<R>,
        catalog: &CapabilityCatalog,
        policy: &TensorComponentPolicy,
    ) -> Self {
        Self {
            runtime: Arc::downgrade(runtime),
            catalog: catalog.clone(),
            policy: policy.clone(),
            entries: Default::default(),
            fused_spatial_attention: false,
        }
    }
    /// Select the separately registered BF16 tensor-core operation for every
    /// phase of this composition, including the first-frame plan.
    pub fn with_fused_spatial_attention(mut self) -> Self {
        self.fused_spatial_attention = true;
        self
    }
    pub(super) fn get(
        &self,
        exec: &WanVaeExecution<'_, R>,
        c: &WanVaeConfig,
    ) -> Result<(Arc<Prepared<R>>, bool)> {
        ensure!(
            self.runtime.ptr_eq(&Arc::downgrade(exec.runtime))
                && &self.policy == exec.policy
                && &self.catalog == exec.catalog,
            "VAE plan cache belongs to a different runtime, catalog, or policy"
        );
        let mut config = *c;
        config.fused_spatial_attention |= self.fused_spatial_attention;
        let c = &config;
        let phase = match c.phase {
            WanVaePhase::Whole => 0,
            WanVaePhase::First => 1,
            WanVaePhase::Continue => 2,
        };
        let index = match c.direction {
            WanVaeDirection::Encode => phase,
            WanVaeDirection::Decode => phase + 3,
        };
        let mut slot = self.entries[index]
            .lock()
            .map_err(|_| anyhow::anyhow!("Wan VAE plan cache lock poisoned"))?;
        if let Some(plan) = slot
            .as_ref()
            .filter(|p| p.config == *c && exec.registry.owns_executable(p.compiled.executable()))
        {
            return Ok((Arc::clone(plan), true));
        }
        let prepared = Arc::new(Prepared::compile(exec, c)?);
        *slot = Some(Arc::clone(&prepared));
        Ok((prepared, false))
    }
}
impl<R: DeviceRuntime> Prepared<R> {
    fn compile(exec: &WanVaeExecution<'_, R>, c: &WanVaeConfig) -> Result<Self> {
        let family = TypedFamilyRegistration::new(WanVaeFamily::new()?).prepare_with_profile(
            &serde_json::to_value(c)?,
            &NumericalProfileId::new(c.profile_id()).map_err(anyhow::Error::msg)?,
        )?;
        let built = program::build(c)?;
        let mut history = Vec::with_capacity(built.cache_outputs.len());
        let mut history_bytes = 0usize;
        for (source_output, spec) in built.cache_outputs {
            let layer = source_output
                .as_str()
                .strip_prefix("value.wan.vae.cache.out.")
                .context("invalid VAE history output")?;
            let destination_state = ProgramValueId::new(format!("value.wan.vae.cache.in.{layer}"))?;
            history.push(TensorRequestStateMapping {
                source_output,
                destination_state,
                selection: TensorOutputSelection::Whole,
            });
            let bytes = ResolvedTensorSpec::new(spec.dimensions, spec.element_type, spec.layout)?
                .minimum_storage_bytes()?;
            history_bytes = history_bytes
                .checked_add(usize::try_from(bytes)?)
                .context("VAE history size overflow")?;
        }
        let compiled = CompiledTensorComponent::compile(
            family,
            exec.registry,
            exec.catalog,
            exec.policy,
            exec.materializers,
            &ProgramPlanCompileOptions::new(built.specs)?,
        )?;
        Ok(Self {
            config: *c,
            compiled,
            maps: built.maps.into_values().collect(),
            history,
            history_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_kernels::backend::reference::ReferenceVNextComposition;

    #[test]
    fn core_binds_every_recurrent_state_in_both_vae_directions() -> anyhow::Result<()> {
        let capacity = 28 << 30;
        let device = ReferenceVNextComposition::create_with_capacity(
            DeviceId::new("device.reference.wan.vae.recurrent")?,
            capacity,
        )?;
        let policy = TensorComponentPolicy::new(
            capacity,
            device
                .runtime()
                .descriptor()
                .dynamic_storage_profiles
                .iter()
                .copied()
                .collect(),
        )?;
        let family = TypedFamilyRegistration::new(WanVaeFamily::new()?);
        let profile =
            NumericalProfileId::new(WanVaeFamily::PROFILE_ID).map_err(anyhow::Error::msg)?;
        for direction in [WanVaeDirection::Encode, WanVaeDirection::Decode] {
            for phase in [WanVaePhase::First, WanVaePhase::Continue] {
                let mut config = WanVaeConfig::stream_chunk(direction, phase, 32, 32)?;
                config.device_history = true;
                let prepared =
                    family.prepare_with_profile(&serde_json::to_value(config)?, &profile)?;
                let built = program::build(&config)?;
                CompiledTensorComponent::compile(
                    prepared,
                    device.registry(),
                    device.catalog(),
                    &policy,
                    device.weight_materializers(),
                    &ProgramPlanCompileOptions::new(built.specs)?,
                )?;
            }
        }
        Ok(())
    }
}
