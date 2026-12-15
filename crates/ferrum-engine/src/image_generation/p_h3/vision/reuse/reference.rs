//! The cohort slot already owns the exact original PNG and the immutable
//! pipeline domain. Only the fixed-posterior VAE result can share that slot.
use super::*;
use crate::image_generation::p_h3::{editing::PreparedReferenceEdit, PH3ImageEditNoisePolicy};

#[derive(Clone, PartialEq, Eq)]
pub(in crate::image_generation::p_h3) struct ReferenceLatentKey {
    pub(super) source: (u32, u32),
    pub(super) vae: (u32, u32),
    pub(super) encoder: String,
    pub(super) noise: String,
    pub(super) posterior_seed: u64,
    pub(super) latent: ResolvedTensorSpec,
}

impl ReferenceLatentKey {
    pub fn new<R: DeviceRuntime>(
        image: &PreparedReferenceEdit<R>,
        policy: PH3ImageEditNoisePolicy,
    ) -> Result<Self> {
        let encoder = image.encoder.recipe.family().fingerprint()?;
        let normalized = image.encoder.recipe.normalized_latent_spec()?;
        ensure!(
            image.additional.is_empty()
                && image.encoder.stage.declaration().stage == ImageStage::VaeEncoder
                && image.encoder.stage.declaration().batch_size == 1
                && image.encoder.stage.family().fingerprint()? == encoder
                && matches!(normalized.dimensions(), [1,c,h,w]
                    if image.latent_spec.dimensions() == [1,*c,1,*h,*w])
                && normalized.element_type() == ElementType::F32
                && image.latent_spec.element_type() == ElementType::F32
                && normalized.layout() == &ResolvedTensorLayout::Contiguous
                && image.latent_spec.layout() == &ResolvedTensorLayout::Contiguous,
            "reference latent reuse requires the validated single-image F32 VAE recipe"
        );
        Ok(Self {
            source: image.source_dimensions,
            vae: image.pixels.vae_dimensions(),
            encoder,
            noise: image.noise.stage.family().fingerprint()?,
            posterior_seed: policy.posterior_seed(),
            latent: image.latent_spec.clone(),
        })
    }

    pub fn backing_bytes(&self, host: &HostMemoryAccount) -> Result<usize> {
        Ok(host.backing_bytes(usize::try_from(self.latent.minimum_storage_bytes()?)?)?)
    }
}

pub(super) struct RetainedReference {
    key: ReferenceLatentKey,
    bytes: ManagedHostBytes,
    producer_job: u64,
}

impl MainVisionReuseBinding {
    fn validate_reference_owner(&self, domain: &Arc<()>, encoded: &ManagedHostBytes) -> Result<()> {
        ensure!(
            Arc::ptr_eq(domain, &self.cohort.domain)
                && self.cohort.parent.owns(encoded)
                && encoded.class() == HostMemoryClass::InputPreprocess
                && self.encoded.same_region(encoded),
            "foreign reference latent binding"
        );
        Ok(())
    }

    pub fn lookup_reference(
        &self,
        domain: &Arc<()>,
        encoded: &ManagedHostBytes,
        key: &ReferenceLatentKey,
        persistent: &HostMemoryAccount,
        job: u64,
    ) -> Result<Option<ManagedHostTensor>> {
        self.validate_reference_owner(domain, encoded)?;
        ensure!(
            self.cohort.parent.same_parent(persistent),
            "foreign reference destination"
        );
        let slot = self
            .cohort
            .slot
            .lock()
            .map_err(|_| anyhow::anyhow!("main vision reuse poisoned"))?;
        ensure!(
            slot.scope.is_some(),
            "reference latent reuse was not admitted"
        );
        let Some(saved) = slot.retained.as_ref() else {
            return Ok(None);
        };
        let Some(reference) = saved.reference.as_ref() else {
            return Ok(None);
        };
        if reference.key != *key || saved.encoded.bytes() != encoded.bytes() {
            return Ok(None);
        }
        // A hit must never extend either the producer's persistent scope or
        // the cohort grant into the consumer's solver lifetime.
        let mut copy =
            persistent.allocate_zeroed(HostMemoryClass::InputPreprocess, reference.bytes.len())?;
        copy.as_mut().copy_from_slice(reference.bytes.bytes());
        let latent = ManagedHostTensor::new(
            ProgramValueId::new("value.h3.reference.latent")?,
            key.latent.clone(),
            copy.freeze(),
        )?;
        tracing::debug!(target: "ferrum.h3.reference_latent", job, producer_job = reference.producer_job,
            bytes = reference.bytes.len(), "H3 reused normalized reference latent");
        Ok(Some(latent))
    }

    pub fn retain_reference(
        &self,
        domain: &Arc<()>,
        encoded: &ManagedHostBytes,
        key: &ReferenceLatentKey,
        latent: &ManagedHostTensor,
        job: u64,
    ) -> Result<()> {
        self.validate_reference_owner(domain, encoded)?;
        ensure!(
            self.cohort.parent.owns(latent.bytes())
                && latent.bytes().class() == HostMemoryClass::InputPreprocess
                && latent.value_id().as_str() == "value.h3.reference.latent"
                && latent.tensor() == &key.latent,
            "reference latent differs from its admitted recipe or owner"
        );
        let mut slot = self
            .cohort
            .slot
            .lock()
            .map_err(|_| anyhow::anyhow!("main vision reuse poisoned"))?;
        let account = slot
            .scope
            .as_ref()
            .context("reference latent reuse was not admitted")?
            .account();
        let saved = slot
            .retained
            .as_mut()
            .context("missing main vision producer")?;
        ensure!(
            saved.encoded.bytes() == encoded.bytes(),
            "reference and main vision images differ"
        );
        if saved
            .reference
            .as_ref()
            .is_some_and(|reference| reference.key == *key)
        {
            return Ok(());
        }
        // A different target area can change the VAE shape even on a main
        // vision hit. Release the previous backing before using this grant.
        saved.reference = None;
        let mut bytes = account.allocate_zeroed(HostMemoryClass::Output, latent.bytes().len())?;
        bytes.as_mut().copy_from_slice(latent.bytes().bytes());
        saved.reference = Some(RetainedReference {
            key: key.clone(),
            bytes: bytes.freeze(),
            producer_job: job,
        });
        Ok(())
    }
}
