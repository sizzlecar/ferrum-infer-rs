//! One shared phase floor proves that a cohort can produce its first decoded
//! image without waiting on credit held by its own request lanes.
use super::*;
use std::collections::BTreeMap;

pub(super) fn exchange_phase_work<'a>(
    host: &HostMemoryAccount,
    old: HostMemoryScope,
    budget: ExecutionHostBudget,
    reuse: impl Iterator<Item = &'a Weak<CohortMainVisionReuse>>,
) -> Result<HostMemoryScope, HostMemoryScopeExchangeFailure> {
    let claims = budget.claims();
    let failure = match host.exchange_scope(old, &claims) {
        Ok(scope) => return Ok(scope),
        Err(failure) => failure,
    };
    // The actual decoder and packed step floor may exceed initialization.
    // Keep the old grant intact and retry once only if optional credit fell.
    let mut released = false;
    if failure.error().is_temporary_capacity() {
        for cohort in reuse.filter_map(Weak::upgrade) {
            released |= cohort.release_for_phase(host, failure.error());
        }
    }
    if !released {
        return Err(failure);
    }
    let (_, old) = failure.into_parts();
    host.exchange_scope(old, &claims)
}

impl<R: DeviceRuntime> PH3ImagePipeline<R> {
    pub(super) fn continuous_phase_budget(
        &self,
        steady: &CompiledSteady<R>,
        requests: &[&mut ContinuousRequest<R>],
        previous: Option<&ContinuousBatch<R>>,
    ) -> Result<(
        ExecutionHostBudget,
        BTreeMap<String, HostBackingPreparation>,
    )> {
        let step = self.steady_host_requirements(steady)?;
        let mut phase = step;
        let mut backing = BTreeMap::new();
        for request in requests {
            let decoder = &request.decoder;
            let requirements = decoder.recipe.host_requirements(&self.execution.host)?;
            phase.input = phase.input.max(requirements.input_peak_bytes);
            // A returned canvas can coexist with the next real velocity
            // readback. Count that canvas once, plus the larger work phase.
            phase.output = phase.output.max(requirements.output_peak_bytes).max(
                requirements
                    .canvas_output_bytes
                    .checked_add(step.output)
                    .context("H3 decoded canvas plus survivor velocity backing overflows")?,
            );
            for stage in &decoder.stages {
                let (weights, retention) = self.execution.stage_host_backing(stage)?;
                phase.weights = phase.weights.max(weights);
                if self.execution.runtime.requires_managed_static_staging() {
                    phase.staging = phase.staging.max(host_budget::staging_bytes(
                        &self.execution.host,
                        stage,
                        self.execution.config.static_initialization,
                    )?);
                }
                let key = stage
                    .executable()
                    .execution_plan()
                    .payload()
                    .execution_weights()
                    .stored()?
                    .fingerprint()?;
                backing.entry(key).or_insert(retention);
            }
        }
        if let Some(previous) = previous {
            // Outgoing completed lanes have not decoded yet. Preserve the old
            // larger phase floor until this stream's work owner retires; this
            // is one shared phase allowance, never one canvas per request.
            phase.input = phase.input.max(previous.work_budget.input);
            phase.output = phase.output.max(previous.work_budget.output);
            phase.staging = phase.staging.max(previous.work_budget.staging);
            phase.weights = phase.weights.max(previous.work_budget.weights);
        }
        Ok((phase, backing))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn main_vision_reuse_yields_to_first_decoder_and_step_floor() {
        // Exercise both total and Output class pressure.
        check_floor(256, 128);
        check_floor(512, 128);
        check_floor(512, 64);
        check_floor(512, 129);
    }

    fn check_floor(total: usize, required: usize) {
        use HostMemoryClass::Output;

        let host = HostMemoryAccount::new(
            HostMemoryLimits::new(
                total,
                HostMemoryClassLimits {
                    input_preprocess_bytes: 0,
                    output_bytes: 256,
                    transfer_staging_bytes: 0,
                    weight_backing_bytes: 0,
                },
            )
            .unwrap(),
        );
        let domain = Arc::new(());
        let producer = CohortMainVisionReuse::new(&host, domain.clone(), 64, 1).unwrap();
        let later = producer.clone();
        let responses = [(); 2].map(|_| host.reserve_scope(&[(Output, 64)]).unwrap());
        let work = host.reserve_scope(&[(Output, 64)]).unwrap();
        assert!(producer.try_admit(&host, &domain).unwrap());
        let reuse = Arc::downgrade(&producer);
        drop(producer);
        // Initialization and the optional slot fit together. The first
        // physical batch also needs room for a canvas beside the velocity.
        let step = 32;
        host.shrink_scope_unused(&work, &[(Output, step)]).unwrap();
        let floor = ExecutionHostBudget {
            output: required,
            ..Default::default()
        };
        let exchanged = exchange_phase_work(&host, work, floor, [&reuse].into_iter());
        let (work, available) = if required > 128 {
            // Even dropping the slot cannot satisfy this floor. The original
            // fenced scope must still authorize its step.
            let (error, original) = exchanged.unwrap_err().into_parts();
            assert!(error.is_temporary_capacity());
            (original, step)
        } else {
            (exchanged.unwrap(), required)
        };
        assert_eq!(later.output_account().is_ok(), required <= 64);
        let output = work.account().allocate_zeroed(Output, available).unwrap();
        drop((output, work, later, responses));
        assert!(reuse.upgrade().is_none());
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }
}
