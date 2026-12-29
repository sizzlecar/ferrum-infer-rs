//! Capacity-driven retirement of this pipeline's idle owners. This is planning
//! evidence, not a reservation or a query of other users of the device ledger.
use super::*;

#[derive(Clone, Copy, Debug)]
enum Eviction {
    Image(ImageStage),
    Auxiliary,
}

#[derive(Clone, Copy)]
enum AuxiliaryAdmission {
    BarePeak,
    Program { compatible: bool },
}

impl<R: DeviceRuntime> ResidentStages<R> {
    #[cfg(test)]
    pub(in crate::image_generation) fn set_weight_reload_timing(
        &mut self,
        stage: ImageStage,
        duration_us: u64,
    ) {
        self.weights_slot(stage)
            .unwrap()
            .as_mut()
            .unwrap()
            .origin
            .initialization_wall_duration_us = duration_us;
    }

    pub(super) fn stage(&self, stage: ImageStage) -> Option<&ActiveImageStage<R>> {
        match stage {
            ImageStage::TextEncoder => self.text_encoder.as_ref(),
            ImageStage::TextConnector => self.text_connector.as_ref(),
            ImageStage::TextRefiner => self.text_refiner.as_ref(),
            ImageStage::VisionEncoder => self.vision_encoder.as_ref(),
            ImageStage::VaeEncoder => self.vae_encoder.as_ref(),
            ImageStage::Denoiser => self.denoiser.as_ref(),
            ImageStage::Decoder => self.decoder.as_ref(),
            ImageStage::Noise => self.noise.as_ref(),
        }
    }

    pub(super) fn touch(&mut self, stage: ImageStage) {
        // Rebase the six ranks before overflow without changing their order.
        if self.acquisition_clock == u64::MAX {
            let mut indices = [0, 1, 2, 3, 4, 5, 6, 7];
            indices.sort_by_key(|&index| (self.acquisition_order[index], index));
            for (rank, index) in indices.into_iter().enumerate() {
                self.acquisition_order[index] = rank as u64;
            }
            self.acquisition_clock = 8;
        }
        self.acquisition_clock += 1;
        self.acquisition_order[resident_stage_index(stage).expect("known stage")] =
            self.acquisition_clock;
    }

    fn eviction_order(&self, target: ImageStage) -> [ImageStage; 8] {
        self.reclamation_order(Some(target))
    }

    fn reclamation_order(&self, target: Option<ImageStage>) -> [ImageStage; 8] {
        let mut order = RETAINABLE_STAGES;
        order.sort_by_key(|&stage| {
            let index = resident_stage_index(stage).expect("known stage");
            // Preserve the next stage's reusable pool until all other idle
            // pools have been considered. Ties have a stable stage order.
            (Some(stage) == target, self.acquisition_order[index], index)
        });
        order
    }

    /// The fixed stage set makes an exact search cheap. Reclaiming several
    /// small, old installations before a larger one can reload all of them on
    /// the next batch even when the larger installation alone was sufficient.
    /// Use actual cold-installation timing; attached-session timing is not a
    /// weight reload observation. Missing observations retain the LRU fallback.
    fn minimum_reload_weight_evictions(
        &self,
        target: Option<ImageStage>,
        required_bytes: u64,
    ) -> Option<Vec<Eviction>> {
        if required_bytes == 0 {
            return Some(Vec::new());
        }
        let mut candidates = Vec::new();
        let mut owners = std::collections::BTreeSet::new();
        for stage in self.reclamation_order(target) {
            // Checked-out sessions own active execution or prefix state. The
            // target's installation is needed again immediately, so releasing
            // it would not satisfy the predicted steady-state capacity deficit.
            if Some(stage) == target
                || self.stage(stage).is_none()
                || self.has_pinned_weights(stage)
                || target.is_some_and(|target| self.owner_key(stage) == self.owner_key(target))
            {
                continue;
            }
            let Some(weights) = self.weights(stage) else {
                continue;
            };
            if !owners.insert(self.owner_key(stage)) {
                continue;
            }
            let receipt = &weights.origin;
            if receipt.weights_reused || receipt.initialization_wall_duration_us == 0 {
                return None;
            }
            candidates.push((
                Eviction::Image(stage),
                receipt.plan.static_bytes,
                receipt.initialization_wall_duration_us,
            ));
        }
        // The incoming auxiliary may itself be attached to this snapshot.
        if target.is_some() {
            if let ResidentProgram::Ready { reload_us, .. } = &self.auxiliary {
                candidates.push((Eviction::Auxiliary, self.auxiliary.bytes(), *reload_us));
            }
        }
        let mut best = None;
        for mask in 1_usize..(1 << candidates.len()) {
            let mut bytes = 0_u128;
            let mut reload_us = 0_u128;
            for (index, &(_, size, cost)) in candidates.iter().enumerate() {
                if mask & (1 << index) != 0 {
                    bytes += u128::from(size);
                    reload_us += u128::from(cost);
                }
            }
            if bytes < u128::from(required_bytes) {
                continue;
            }
            // The mask follows LRU order and breaks otherwise identical costs
            // deterministically. Never evict an extra zero-benefit owner.
            let score = (
                reload_us,
                mask.count_ones(),
                std::cmp::Reverse(mask.reverse_bits()),
                mask,
            );
            if best.is_none_or(|previous| score < previous) {
                best = Some(score);
            }
        }
        let (_, _, _, mask) = best?;
        Some(
            candidates
                .into_iter()
                .enumerate()
                .filter_map(|(index, (stage, _, _))| (mask & (1 << index) != 0).then_some(stage))
                .collect(),
        )
    }
}

fn idle_receipt(receipt: &mut ImageStageExecutionReceipt) {
    receipt.completed_executions = 0;
    receipt.execution_wall_durations_us.clear();
    receipt.device_profiles.clear();
    receipt.initialization_wall_duration_us = 0;
    receipt.plan.compile_wall_duration_us = 0;
    receipt.session_reused = true;
}

impl<R: DeviceRuntime, S: ImagePipelineSourceAdapter> ImagePipelineExecution<R, S> {
    /// If the already compiled mandatory stage cannot coexist with the
    /// auxiliary installation even with all idle components removed, retire
    /// it before earlier producers start competing for cache space.
    pub(in crate::image_generation) fn prepare_for_required_stage(
        &mut self,
        stage: &PreparedStage<R>,
    ) -> Result<(), ImageGenerationFailure<R>> {
        if self
            .requires_auxiliary_retirement(stage)
            .map_err(ImageGenerationFailure::Preflight)?
        {
            self.resident_stages.auxiliary.retire()?;
        }
        Ok(())
    }

    pub(in crate::image_generation) fn requires_auxiliary_retirement(
        &self,
        stage: &PreparedStage<R>,
    ) -> anyhow::Result<bool> {
        let bytes = self.resident_stages.auxiliary.bytes();
        if bytes == 0 {
            return Ok(false);
        }
        let report = self.capacity_with_prefix(&[stage], None)?;
        let swap = requires_swap(report, bytes);
        if swap {
            tracing::debug!(target: "ferrum.image.capacity",
                stage = ?stage.plan.stage, required_bytes = report.required_bytes,
                capacity_bytes = report.capacity_bytes, program_bytes = bytes,
                "required image stage cannot coexist with auxiliary program");
        }
        Ok(swap)
    }

    /// Check a separately compiled component's peak before its Host or device
    /// admission. This creates no reservation. Only this pipeline's actual
    /// idle, unpinned owners may retire; checked-out sessions remain active.
    /// Physical availability, when supplied, already excludes live owners.
    pub fn admit_auxiliary_peak(
        &mut self,
        required_peak: u64,
        receipts: &mut Vec<ImageStageReceipt>,
    ) -> Result<bool, ImageGenerationFailure<R>> {
        self.admit_peak(
            AuxiliaryPeak {
                program: required_peak,
                producer: 0,
                program_static: 0,
            },
            AuxiliaryAdmission::BarePeak,
            receipts,
        )
    }

    /// Compatibility is checked by the caller against the actual compiled
    /// program. Never evict an image weight solely to keep a warm producer.
    pub(in crate::image_generation) fn admit_program_peak(
        &mut self,
        peak: AuxiliaryPeak,
        compatible: bool,
        receipts: &mut Vec<ImageStageReceipt>,
    ) -> Result<bool, ImageGenerationFailure<R>> {
        self.admit_peak(peak, AuxiliaryAdmission::Program { compatible }, receipts)
    }

    fn admit_peak(
        &mut self,
        peak: AuxiliaryPeak,
        admission: AuxiliaryAdmission,
        receipts: &mut Vec<ImageStageReceipt>,
    ) -> Result<bool, ImageGenerationFailure<R>> {
        if !self.admit_sequential_program(peak, admission, receipts)? {
            return Ok(false);
        }
        self.admit_producer_overlap(peak)
    }

    fn admit_sequential_program(
        &mut self,
        peak: AuxiliaryPeak,
        admission: AuxiliaryAdmission,
        receipts: &mut Vec<ImageStageReceipt>,
    ) -> Result<bool, ImageGenerationFailure<R>> {
        let required_peak = peak.cold();
        let preflight = ImageGenerationFailure::Preflight;
        let cold = required_peak
            .checked_add(self.device_opaque_allowance_bytes)
            .context("auxiliary cold capacity overflows")
            .map_err(preflight)?;
        // An impossible cold component must not destroy useful residency.
        if cold > self.config.device_capacity_bytes {
            tracing::debug!(target: "ferrum.image.capacity",
                reason = "cold_configured_ceiling",
                required_peak_bytes = required_peak,
                opaque_allowance_bytes = self.device_opaque_allowance_bytes,
                cold_bytes = cold,
                required_total_bytes = cold,
                configured_capacity_bytes = self.config.device_capacity_bytes,
                observation_sampled = false,
                observed_free_bytes = ?Option::<u64>::None,
                observed_total_bytes = ?Option::<u64>::None,
                observed_reusable_pool_bytes = ?Option::<u64>::None,
                "auxiliary image capacity admission refused");
            return Ok(false);
        }
        let cached = &self.resident_stages.auxiliary;
        let warm = matches!(admission, AuxiliaryAdmission::Program { compatible: true })
            && cached.ready().is_some();
        let additional = if warm {
            peak.additional()
                .context("program static bytes exceed its peak")
                .map_err(preflight)?
        } else {
            if cached.bytes() != 0 {
                self.resident_stages.auxiliary.retire()?;
            }
            required_peak
        };
        if self.auxiliary_peak_fits(additional).map_err(preflight)? {
            return Ok(true);
        }
        let order = self.resident_stages.reclamation_order(None);
        for stage in order {
            if self.resident_stages.has_pinned_weights(stage) {
                continue;
            }
            if self
                .reclaim_idle_dynamic(stage, receipts)?
                .is_some_and(|bytes| bytes != 0)
                && self.auxiliary_peak_fits(additional).map_err(preflight)?
            {
                return Ok(true);
            }
        }
        // If keeping the installation during the producer raises the logical
        // peak, prefer the original sequential execution over displacing other
        // components. Otherwise keep the hit while reclaiming idle images.
        let mut demand = additional;
        if warm
            && additional
                .checked_add(self.resident_stages.auxiliary.bytes())
                .is_none_or(|n| n > required_peak)
        {
            self.resident_stages.auxiliary.retire()?;
            demand = required_peak;
            if self.auxiliary_peak_fits(demand).map_err(preflight)? {
                return Ok(true);
            }
        }
        // A serial auxiliary can displace most of the image pipeline. Cost
        // the full shortfall once, before LRU would discard several small
        // encoders and only then the one unavoidable large installation.
        // A compiled program can have no attachable static weights. Its
        // cold peak is still known. Bare byte estimates keep the LRU order.
        if matches!(admission, AuxiliaryAdmission::Program { .. })
            && self.reclaim_for_program(demand, receipts, true)?
        {
            return Ok(true);
        }
        for stage in order {
            let before = receipts.len();
            if self.reclaim_idle_weights(stage, receipts)? {
                let released = receipts[before..].iter().any(|receipt| {
                    matches!(&receipt.retirement,
                        ImageStageRetirement::SharedWeightsClosed { receipt }
                        if receipt.released_static_resources() != 0)
                });
                if released && self.auxiliary_peak_fits(demand).map_err(preflight)? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// An auxiliary which has already published its weights must keep that
    /// installation. Only idle image owners are candidates, and only when
    /// a full set can cover the deficit. Failure keeps the singleton viable.
    pub(in crate::image_generation) fn admit_program_extension(
        &mut self,
        peak: AuxiliaryPeak,
        compatible: bool,
        receipts: &mut Vec<ImageStageReceipt>,
    ) -> Result<bool, ImageGenerationFailure<R>> {
        let preflight = ImageGenerationFailure::Preflight;
        if self.resident_stages.auxiliary.ready().is_some() {
            if !compatible {
                return Ok(false);
            }
            let additional = peak
                .additional()
                .context("invalid static extent in auxiliary program")
                .map_err(preflight)?;
            if !self.auxiliary_peak_fits(additional).map_err(preflight)?
                && !self.reclaim_for_program(additional, receipts, true)?
            {
                return Ok(false);
            }
        } else if !self.auxiliary_peak_fits(peak.cold()).map_err(preflight)? {
            return Ok(false);
        }
        self.admit_producer_overlap(peak)
    }

    /// The producer's static memory is part of its own peak. An incompatible
    /// producer always retires that owner before acquiring a replacement.
    fn admit_producer_overlap(
        &mut self,
        peak: AuxiliaryPeak,
    ) -> Result<bool, ImageGenerationFailure<R>> {
        let held = self.resident_stages.producer.bytes();
        if held == 0 {
            return Ok(true);
        }
        let program = self.program_demand(peak)?;
        let needed = peak.producer.saturating_sub(held).max(program);
        if self
            .probe_auxiliary_peak(needed, false)
            .map_err(ImageGenerationFailure::Preflight)?
        {
            return Ok(true);
        }
        self.resident_stages.producer.retire()?;
        self.auxiliary_peak_fits(peak.producer.max(program))
            .map_err(ImageGenerationFailure::Preflight)
    }

    /// A speculative seat cannot evict anything.
    pub(in crate::image_generation) fn program_reservation_fits(
        &self,
        peak: AuxiliaryPeak,
    ) -> Result<bool, ImageGenerationFailure<R>> {
        self.probe_auxiliary_peak(self.program_demand(peak)?, false)
            .map_err(ImageGenerationFailure::Preflight)
    }

    /// Only a real arrival with a separate Host grant can reclaim idle
    /// image owners. Both existing installations and the running program's
    /// full dynamic extent stay charged throughout the producer.
    pub(in crate::image_generation) fn admit_live_producer(
        &mut self,
        peak: AuxiliaryPeak,
        producer_peak: u64,
        receipts: &mut Vec<ImageStageReceipt>,
    ) -> Result<bool, ImageGenerationFailure<R>> {
        if self.resident_stages.auxiliary.ready().is_none() {
            return Ok(false);
        }
        // An incompatible producer retires before replacement. Its installed
        // bytes are already included in the resident total by the probe.
        let Some(required) =
            peak.live_additional(producer_peak, self.resident_stages.producer.bytes())
        else {
            return Ok(false);
        };
        if self
            .probe_auxiliary_peak(required, false)
            .map_err(ImageGenerationFailure::Preflight)?
        {
            return Ok(true);
        }
        self.reclaim_for_program(required, receipts, false)
    }

    fn program_demand(&self, peak: AuxiliaryPeak) -> Result<u64, ImageGenerationFailure<R>> {
        if self.resident_stages.auxiliary.ready().is_some() {
            peak.program
                .checked_sub(peak.program_static)
                .context("program static bytes exceed its peak")
                .map_err(ImageGenerationFailure::Preflight)
        } else {
            Ok(peak.program)
        }
    }

    /// The producer sessions have now closed and may have published a new
    /// static owner. It may overlap program startup only out of spare capacity.
    pub(in crate::image_generation) fn trim_producer_for_program(
        &mut self,
        peak: AuxiliaryPeak,
    ) -> Result<bool, ImageGenerationFailure<R>> {
        if self.resident_stages.producer.bytes() == 0 {
            return Ok(true);
        }
        let demand = self.program_demand(peak)?;
        if self
            .probe_auxiliary_peak(demand, false)
            .map_err(ImageGenerationFailure::Preflight)?
        {
            return Ok(true);
        }
        self.resident_stages.producer.retire()?;
        // Physical availability may have fallen since the original admission.
        // Retirement alone does not prove that the serial program still fits.
        self.auxiliary_peak_fits(demand)
            .map_err(ImageGenerationFailure::Preflight)
    }

    fn reclaim_for_program(
        &mut self,
        demand: u64,
        receipts: &mut Vec<ImageStageReceipt>,
        reclaim_producer: bool,
    ) -> Result<bool, ImageGenerationFailure<R>> {
        let preflight = ImageGenerationFailure::Preflight;
        let producer = self.resident_stages.producer.bytes();
        let held = if reclaim_producer { 0 } else { producer };
        let logical = self
            .auxiliary_required_bytes(demand)
            .map_err(preflight)?
            .checked_add(held)
            .context("retained producer exceeds device accounting")
            .map_err(preflight)?
            .saturating_sub(self.config.device_capacity_bytes);
        let physical = self
            .runtime
            .memory_availability()
            .map_err(|e| preflight(e.into()))?
            .map_or(0, |memory| {
                demand.saturating_sub(
                    available_after_retirement(memory, producer - held)
                        .saturating_sub(self.device_opaque_allowance_bytes),
                )
            });
        let deficit = logical.max(physical);
        if let Some(evictions) = self
            .resident_stages
            .minimum_reload_weight_evictions(None, deficit)
        {
            tracing::debug!(target: "ferrum.image.capacity", logical, physical, stages = ?evictions,
                "auxiliary weight reclamation selected by observed reload cost");
            for eviction in evictions {
                let Eviction::Image(stage) = eviction else {
                    continue;
                };
                if self.reclaim_idle_weights(stage, receipts)?
                    && self
                        .probe_auxiliary_peak(demand, reclaim_producer)
                        .map_err(preflight)?
                {
                    return Ok(true);
                }
            }
            if deficit == 0
                && self
                    .probe_auxiliary_peak(demand, reclaim_producer)
                    .map_err(preflight)?
            {
                return Ok(true);
            }
        }
        Ok(false)
    }
    fn auxiliary_required_bytes(&self, required_peak: u64) -> anyhow::Result<u64> {
        let cold = required_peak
            .checked_add(self.device_opaque_allowance_bytes)
            .context("auxiliary active capacity overflows")?;
        let mut required = cold
            .checked_add(self.resident_stages.auxiliary.bytes())
            .context("auxiliary retained program capacity overflows")?;
        // The map contains each physical weight owner once, even when several
        // stage roles attach to it or it has no retained idle session.
        for weights in self.resident_stages.weights.values().flatten() {
            required = required
                .checked_add(weights.origin.plan.static_bytes)
                .context("auxiliary retained static capacity overflows")?;
        }
        for stage in RETAINABLE_STAGES {
            required = required
                .checked_add(self.resident_stages.dynamic_bytes(stage))
                .context("auxiliary retained dynamic capacity overflows")?;
        }
        Ok(required)
    }

    // Choose image evictions for the original serial peak. Keeping an
    // optional installation must never displace another image weight.
    fn auxiliary_peak_fits(&self, required_peak: u64) -> anyhow::Result<bool> {
        self.probe_auxiliary_peak(required_peak, true)
    }

    fn probe_auxiliary_peak(
        &self,
        required_peak: u64,
        reclaim_producer: bool,
    ) -> anyhow::Result<bool> {
        let producer = self.resident_stages.producer.bytes();
        let held = if reclaim_producer { 0 } else { producer };
        let Some(required) = self
            .auxiliary_required_bytes(required_peak)?
            .checked_add(held)
        else {
            return Ok(false);
        };
        let cold = required_peak + self.device_opaque_allowance_bytes;
        if required > self.config.device_capacity_bytes {
            tracing::debug!(target: "ferrum.image.capacity",
                reason = "resident_configured_ceiling",
                required_peak_bytes = required_peak,
                opaque_allowance_bytes = self.device_opaque_allowance_bytes,
                cold_bytes = cold,
                required_total_bytes = required,
                configured_capacity_bytes = self.config.device_capacity_bytes,
                observation_sampled = false,
                observed_free_bytes = ?Option::<u64>::None,
                observed_total_bytes = ?Option::<u64>::None,
                observed_reusable_pool_bytes = ?Option::<u64>::None,
                "auxiliary image capacity admission refused");
            return Ok(false);
        }
        let observed = self.runtime.memory_availability()?;
        let fits = auxiliary_physical_fits(
            required_peak,
            self.device_opaque_allowance_bytes,
            observed,
            producer - held,
        );
        if !fits {
            tracing::debug!(target: "ferrum.image.capacity",
                reason = "physical_availability",
                required_peak_bytes = required_peak,
                opaque_allowance_bytes = self.device_opaque_allowance_bytes,
                cold_bytes = cold,
                required_total_bytes = required,
                configured_capacity_bytes = self.config.device_capacity_bytes,
                observation_sampled = true,
                observed_free_bytes = ?observed.map(|memory| memory.free_bytes),
                observed_total_bytes = ?observed.map(|memory| memory.total_bytes),
                observed_reusable_pool_bytes = ?observed.map(|memory| memory.reusable_pool_bytes),
                "auxiliary image capacity admission refused");
        }
        Ok(fits)
    }

    /// Explicit operation-boundary retirement. A live pin leaves the native
    /// gate open and returns false without changing any owner or credit.
    pub fn release_weight_owner(
        &mut self,
        key: ImageWeightOwnerKey,
        receipts: &mut Vec<ImageStageReceipt>,
    ) -> Result<bool, ImageGenerationFailure<R>> {
        let Some(stage) = RETAINABLE_STAGES
            .into_iter()
            .find(|&stage| self.resident_stages.owner_key(stage) == Some(key))
        else {
            return Err(ImageGenerationFailure::Preflight(anyhow::anyhow!(
                "weight owner is not declared by this source adapter"
            )));
        };
        if self.resident_stages.has_pinned_weights(stage) {
            return Ok(false);
        }
        self.adaptive_close_weights(stage, receipts)?;
        Ok(true)
    }
    /// Fresh preparation can count only this pipeline's idle, reclaimable
    /// allocations in addition to currently available physical storage.
    pub(in crate::image_generation) fn adaptive_capacity_ceiling(&self) -> anyhow::Result<u64> {
        if self.preparation_only {
            return Ok(self.config.device_capacity_bytes);
        }

        let Some(memory) = self.runtime.memory_availability()? else {
            return Ok(self.config.device_capacity_bytes);
        };
        let mut reclaimable = self
            .resident_stages
            .auxiliary
            .ready()
            .map_or(0, |weights| weights.evidence().physical_bytes())
            .checked_add(self.resident_stages.producer.bytes())
            .context("reclaimable auxiliary capacity overflows")?;
        for stage in RETAINABLE_STAGES {
            if self.resident_stages.stage(stage).is_some() {
                reclaimable = reclaimable
                    .checked_add(self.resident_stages.dynamic_bytes(stage))
                    .context("idle image capacity overflows")?;
            }
        }
        // Count each physical owner once, including explicit shared-only
        // installations with no retained session. Pinned owners are included
        // in both the total ceiling and the non-evictable requirement.
        for weights in self.resident_stages.weights.values().flatten() {
            reclaimable = reclaimable
                .checked_add(weights.origin.plan.static_bytes)
                .context("owned image capacity overflows")?;
        }
        // The configured ceiling already applies utilization and explicit
        // account limits. Do not subtract total - ceiling from physical free
        // storage again: native/other owners have already reduced that value.
        // The report includes the native allowance, so leaving it in this
        // bound also reserves room for native storage not allocated yet.
        let capacity = memory
            .available_bytes()
            .saturating_add(reclaimable)
            .min(self.config.device_capacity_bytes);
        tracing::debug!(target: "ferrum_engine::image_generation::timing",
            capacity_bytes = capacity, configured_capacity_bytes = self.config.device_capacity_bytes,
            reclaimable_bytes = reclaimable, free_bytes = memory.free_bytes,
            "image preparation physical capacity observed");
        Ok(capacity)
    }

    /// A logical capacity estimate cannot guarantee a native allocation. On a
    /// rolled-back allocation failure, retire actual idle owners before retry.
    /// Each successful pass removes backing, so retries terminate without a
    /// configured retry count or reducing the user's batch limit.
    pub(in crate::image_generation) fn reclaim_after_allocation_failure(
        &mut self,
        target: ImageStage,
        receipts: &mut Vec<ImageStageReceipt>,
    ) -> Result<bool, ImageGenerationFailure<R>> {
        let order = self.resident_stages.eviction_order(target);
        let mut reclaimed = false;
        for stage in order {
            if self.reclaim_idle_dynamic(stage, receipts)?.is_some() {
                reclaimed = true;
            }
        }
        if reclaimed {
            return Ok(true);
        }
        if self.resident_stages.producer.retire()? || self.resident_stages.auxiliary.retire()? {
            return Ok(true);
        }
        for stage in order {
            if self.reclaim_idle_weights(stage, receipts)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn reclaim_idle_dynamic(
        &mut self,
        stage: ImageStage,
        receipts: &mut Vec<ImageStageReceipt>,
    ) -> Result<Option<u64>, ImageGenerationFailure<R>> {
        if self.resident_stages.stage(stage).is_none()
            || self.resident_stages.dynamic_bytes(stage) == 0
        {
            return Ok(None);
        }
        self.adaptive_release_dynamic(stage, receipts).map(Some)
    }

    fn reclaim_idle_weights(
        &mut self,
        stage: ImageStage,
        receipts: &mut Vec<ImageStageReceipt>,
    ) -> Result<bool, ImageGenerationFailure<R>> {
        // No slot can mean a checked-out active session. Do not close a shared
        // gate merely because no idle role is present to prove reclamation.
        if self.resident_stages.stage(stage).is_none()
            || self.resident_stages.weights(stage).is_none()
            || self.resident_stages.has_pinned_weights(stage)
        {
            return Ok(false);
        }
        self.adaptive_close_session(stage, receipts)?;
        self.adaptive_close_weights(stage, receipts)?;
        Ok(true)
    }

    fn adaptive_required_bytes(&self, prepared: &PreparedStage<R>) -> anyhow::Result<u64> {
        let target = prepared.plan.stage;
        let mut bytes = self
            .device_opaque_allowance_bytes
            .checked_add(self.resident_stages.auxiliary.bytes())
            .and_then(|n| n.checked_add(self.resident_stages.producer.bytes()))
            .context("adaptive program capacity overflows")?;
        for weights in self.resident_stages.weights.values().flatten() {
            bytes = bytes
                .checked_add(weights.origin.plan.static_bytes)
                .context("adaptive static capacity overflows")?;
        }
        if self.resident_stages.weights(target).is_none() {
            bytes = bytes
                .checked_add(prepared.plan.static_bytes)
                .context("adaptive target static capacity overflows")?;
        }
        for stage in RETAINABLE_STAGES {
            if stage != target {
                bytes = bytes
                    .checked_add(self.resident_stages.dynamic_bytes(stage))
                    .context("adaptive idle dynamic capacity overflows")?;
            }
        }
        // For an identical plan this includes the actual retained chunks and
        // the missing per-pool demand. After trimming it must be recomputed.
        let dynamic = prepared.admission_dynamic_bytes(self.runnable_dynamic_bytes(prepared)?)?;
        bytes
            .checked_add(dynamic)
            .context("adaptive active capacity overflows")
    }

    fn adaptive_physical_demand(
        &self,
        prepared: &PreparedStage<R>,
    ) -> anyhow::Result<Option<(u64, u64)>> {
        let Some(memory) = self.runtime.memory_availability()? else {
            return Ok(None);
        };
        let target = prepared.plan.stage;
        let additional_static = if self.resident_stages.weights(target).is_some() {
            0
        } else {
            prepared.plan.static_bytes
        };
        let dynamic = prepared.admission_dynamic_bytes(self.runnable_dynamic_bytes(prepared)?)?;
        let additional = additional_static
            .checked_add(dynamic.saturating_sub(self.resident_stages.dynamic_bytes(target)))
            .context("adaptive physical demand overflows")?;
        // The logical check already enforces the configured account ceiling.
        // Physical free excludes allocated driver/native/other owners; reserve
        // only the declared native allowance for possible future native growth.
        let reserve = self.device_opaque_allowance_bytes;
        let available = memory.available_bytes().saturating_sub(reserve);
        tracing::debug!(target: "ferrum_engine::image_generation::timing",
            stage = ?target, additional_bytes = additional, available_bytes = available,
            free_bytes = memory.free_bytes, reusable_pool_bytes = memory.reusable_pool_bytes,
            reserve_bytes = reserve, "image stage physical capacity observed");
        Ok(Some((additional, available)))
    }

    fn adaptive_stage_fits(&self, prepared: &PreparedStage<R>) -> anyhow::Result<bool> {
        if self.adaptive_required_bytes(prepared)? > self.config.device_capacity_bytes {
            return Ok(false);
        }
        Ok(self
            .adaptive_physical_demand(prepared)?
            .is_none_or(|(required, available)| required <= available))
    }

    pub(super) fn admit_adaptive_stage(
        &mut self,
        prepared: &PreparedStage<R>,
        receipts: &mut Vec<ImageStageReceipt>,
    ) -> Result<(), ImageGenerationFailure<R>> {
        let preflight = ImageGenerationFailure::Preflight;
        let memory = prepared
            .component
            .executable()
            .execution_plan()
            .payload()
            .memory();
        let cold = prepared
            .admission_dynamic_bytes(memory.minimum_runnable_request_bytes())
            .and_then(|dynamic| {
                memory
                    .static_bytes()
                    .checked_add(dynamic)
                    .and_then(|n| n.checked_add(self.device_opaque_allowance_bytes))
                    .context("adaptive cold capacity overflows")
            })
            .map_err(preflight)?;
        // An impossible stage must not destroy useful previous residency. Full
        // requests also check this for every plan before their first upload.
        if cold > self.config.device_capacity_bytes {
            return Err(preflight(anyhow::anyhow!(
                "adaptive image stage {:?} needs at least {cold} device bytes, exceeding total ceiling {}",
                prepared.plan.stage, self.config.device_capacity_bytes
            )));
        }
        let target = prepared.plan.stage;
        if self
            .resident_stages
            .stage(target)
            .is_some_and(|old| !same_resident_plan(&old.receipt.plan, &prepared.plan))
        {
            // Plan replacement cannot retain an old shape's dynamic pools.
            // Its readonly weights remain eligible for exact attachment.
            self.adaptive_close_session(target, receipts)?;
        }
        let order = self.resident_stages.eviction_order(target);
        for stage in order {
            if self.adaptive_stage_fits(prepared).map_err(preflight)? {
                return Ok(());
            }
            if self.resident_stages.dynamic_bytes(stage) != 0 {
                self.adaptive_release_dynamic(stage, receipts)?;
            }
        }

        if self.resident_stages.producer.bytes() != 0
            && !self.adaptive_stage_fits(prepared).map_err(preflight)?
        {
            self.resident_stages.producer.retire()?;
        }
        let logical_deficit = self
            .adaptive_required_bytes(prepared)
            .map_err(preflight)?
            .saturating_sub(self.config.device_capacity_bytes);
        let physical_deficit = self
            .adaptive_physical_demand(prepared)
            .map_err(preflight)?
            .map_or(0, |(required, available)| {
                required.saturating_sub(available)
            });
        let required_bytes = logical_deficit.max(physical_deficit);
        if let Some(evictions) = self
            .resident_stages
            .minimum_reload_weight_evictions(Some(target), required_bytes)
        {
            tracing::debug!(target: "ferrum_engine::image_generation::timing",
                stage = ?target, required_bytes, stages = ?evictions,
                "image idle weight reclamation selected by observed reload cost");
            for eviction in evictions {
                // This selection is only an estimate. Real free storage and
                // actual managed ownership remain authoritative after every
                // release, including when another owner changes capacity.
                if self.adaptive_stage_fits(prepared).map_err(preflight)? {
                    return Ok(());
                }
                match eviction {
                    Eviction::Image(stage) => {
                        self.adaptive_close_session(stage, receipts)?;
                        self.adaptive_close_weights(stage, receipts)?;
                    }
                    Eviction::Auxiliary => {
                        self.resident_stages.auxiliary.retire()?;
                    }
                }
            }
        }
        if !self.adaptive_stage_fits(prepared).map_err(preflight)? {
            self.resident_stages.auxiliary.retire()?;
        }
        for stage in order {
            if self.adaptive_stage_fits(prepared).map_err(preflight)? {
                return Ok(());
            }
            if self.resident_stages.has_pinned_weights(stage) {
                continue;
            }
            // Only a slot owns an idle session. Never evict a checked-out
            // session, a prefix request, or a pending completion's lease.
            if self.resident_stages.stage(stage).is_some() {
                self.adaptive_close_session(stage, receipts)?;
                self.adaptive_close_weights(stage, receipts)?;
            } else if stage == target && self.resident_stages.weights(stage).is_some() {
                // A changed plan may have just closed its old session. Closing
                // the full snapshot is the final option before cold reload;
                // Referenced/failed close returns its actual recovery owner.
                self.adaptive_close_weights(stage, receipts)?;
            }
        }
        let required = self.adaptive_required_bytes(prepared).map_err(preflight)?;
        if required > self.config.device_capacity_bytes {
            return Err(preflight(anyhow::anyhow!(
                "adaptive image stage still needs {required} bytes after idle reclamation; active owners cannot be evicted"
            )));
        }
        if let Some((additional_bytes, available_bytes)) =
            self.adaptive_physical_demand(prepared).map_err(preflight)?
        {
            if additional_bytes > available_bytes {
                return Err(ImageGenerationFailure::CapacityRejected {
                    stage: target,
                    additional_bytes,
                    available_bytes,
                });
            }
        }
        Ok(())
    }

    fn adaptive_release_dynamic(
        &mut self,
        stage: ImageStage,
        receipts: &mut Vec<ImageStageReceipt>,
    ) -> Result<u64, ImageGenerationFailure<R>> {
        let Some(mut active) = self.resident_stages.slot(stage).and_then(Option::take) else {
            return Ok(0);
        };
        idle_receipt(&mut active.receipt);
        let started = std::time::Instant::now();
        let release = match active.session.try_release_idle_dynamic_backing() {
            Ok(IdleDynamicReleaseOutcome::Released(release)) => release,
            Ok(IdleDynamicReleaseOutcome::Busy(reason)) => {
                return Err(active.processing(anyhow::anyhow!(
                    "adaptive stage is not idle for reclamation: {reason:?}"
                )))
            }
            Err(error) => return Err(active.processing(error.into())),
        };
        let released_bytes = release.reclaimed_bytes();
        self.resident_stages.set_dynamic_bytes(stage, 0);
        receipts.push(ImageStageReceipt {
            execution: active.receipt.clone(),
            close: None,
            retirement: ImageStageRetirement::Resident {
                idle_release: release,
            },
            close_wall_duration_us: trace_elapsed_us(started),
        });
        *self.resident_stages.slot(stage).expect("known stage") = Some(active);
        Ok(released_bytes)
    }

    fn adaptive_close_session(
        &mut self,
        stage: ImageStage,
        receipts: &mut Vec<ImageStageReceipt>,
    ) -> Result<(), ImageGenerationFailure<R>> {
        if let Some(mut active) = self.resident_stages.slot(stage).and_then(Option::take) {
            idle_receipt(&mut active.receipt);
            receipts.push(active.close()?);
            self.resident_stages.set_dynamic_bytes(stage, 0);
        }
        Ok(())
    }

    fn adaptive_close_weights(
        &mut self,
        stage: ImageStage,
        receipts: &mut Vec<ImageStageReceipt>,
    ) -> Result<(), ImageGenerationFailure<R>> {
        if self.resident_stages.has_pinned_weights(stage) {
            return Err(ImageGenerationFailure::Preflight(anyhow::anyhow!(
                "cannot retire a pinned image weight owner"
            )));
        }
        let key = self.resident_stages.owner_key(stage);
        // Refiner and denoiser may have independent idle sessions attached to
        // one owner. All such sessions retire before closing its gate.
        for role in RETAINABLE_STAGES {
            if key.is_some()
                && self.resident_stages.owner_key(role) == key
                && self.resident_stages.stage(role).is_some()
            {
                self.adaptive_close_session(role, receipts)?;
            }
        }
        if let Some(ResidentWeights {
            weights,
            mut origin,
            ..
        }) = self
            .resident_stages
            .weights_slot(stage)
            .and_then(Option::take)
        {
            idle_receipt(&mut origin);
            origin.session_reused = false;
            origin.weights_reused = true;
            let started = std::time::Instant::now();
            match weights.close() {
                Ok(SharedComponentWeightsCloseOutcome::Closed(receipt)) => {
                    receipts.push(ImageStageReceipt {
                        execution: origin,
                        close: None,
                        retirement: ImageStageRetirement::SharedWeightsClosed { receipt },
                        close_wall_duration_us: trace_elapsed_us(started),
                    });
                }
                Ok(outcome @ SharedComponentWeightsCloseOutcome::Referenced { .. }) => {
                    return Err(ImageGenerationFailure::SharedWeightsReferenced { stage, outcome });
                }
                Err(source) => {
                    return Err(ImageGenerationFailure::SharedWeightsClose { stage, source })
                }
            }
        }
        Ok(())
    }
}

// A rejected or incomplete plan is never evidence to evict an installation.
fn requires_swap(report: ImageDeviceCapacityReport, retained: u64) -> bool {
    report.complete_batch
        && report
            .capacity_bytes
            .checked_sub(report.required_bytes)
            .is_some_and(|available| retained > available)
}

fn available_after_retirement(memory: DeviceMemoryAvailability, bytes: u64) -> u64 {
    memory
        .available_bytes()
        .saturating_add(bytes)
        .min(memory.total_bytes)
}

fn auxiliary_physical_fits(
    required_peak: u64,
    opaque_allowance: u64,
    observed: Option<DeviceMemoryAvailability>,
    reclaimable: u64,
) -> bool {
    observed.is_none_or(|memory| {
        required_peak
            <= available_after_retirement(memory, reclaimable).saturating_sub(opaque_allowance)
    })
}

#[cfg(test)]
#[path = "adaptive/auxiliary_capacity_tests.rs"]
mod auxiliary_capacity_tests;
