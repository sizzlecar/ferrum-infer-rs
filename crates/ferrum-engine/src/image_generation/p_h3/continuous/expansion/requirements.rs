//! Peaks for sequential visual and causal owners. PNG ingress and output
//! credits stay with their existing parent charges, outside this phase grant.
use super::*;
use crate::image_generation::p_h3::expansion::vision::ExpansionVisionHostRequirements;

pub(super) struct InitializationRequirements {
    budget: ExecutionHostBudget,
    attached: ExecutionHostBudget,
    pub peak: AuxiliaryPeak,
    // Both original warm-backing assumptions survive through initialization.
    pub causal: ExpansionHostRequirements,
    visual: Option<ExpansionVisionHostRequirements>,
    decoded_rgba: usize,
}
impl InitializationRequirements {
    pub fn new(
        causal: ExpansionHostRequirements,
        visual: Option<ExpansionVisionHostRequirements>,
        decoded_rgba: usize,
    ) -> Result<Self> {
        let budget = match &visual {
            Some(visual) => sequential_budget(causal.budget, visual.budget, decoded_rgba)?,
            None => causal.budget,
        };
        let attached = match &visual {
            Some(visual) => {
                sequential_budget(causal.attached_budget(), visual.budget, decoded_rgba)?
            }
            None => causal.attached_budget(),
        };
        let peak = AuxiliaryPeak {
            program: causal.startup_device_bytes,
            program_static: causal.static_bytes,
            producer: visual.as_ref().map_or(0, |v| v.startup_device_bytes),
        };
        Ok(Self {
            budget,
            attached,
            peak,
            causal,
            visual,
            decoded_rgba,
        })
    }
    pub fn claims(&self, reuse: bool) -> [(HostMemoryClass, usize); 4] {
        if reuse { self.attached } else { self.budget }.claims()
    }

    /// The running executor already owns both histories and all wave I/O.
    pub fn late_visual_claims(
        &self,
        persistent_input: usize,
    ) -> Result<[(HostMemoryClass, usize); 4]> {
        let visual = self.visual.as_ref().context("missing late visual plan")?;
        ensure!(
            persistent_input > 0 && persistent_input <= self.causal.budget.input,
            "late visual input differs from its original causal grant"
        );
        Ok(late_visual_budget(visual.budget, self.decoded_rgba, persistent_input)?.claims())
    }
}

/// Both sizing copies include a persistent input. Keep the bound head once
/// for the parent capacity check. The second input has no owner until arrival.
pub(super) fn late_reservation_budget(
    aggregate: ExecutionHostBudget,
    sizing_input: usize,
) -> Result<ExecutionHostBudget> {
    let input = aggregate
        .input
        .checked_sub(sizing_input)
        .filter(|&remaining| sizing_input > 0 && remaining >= sizing_input)
        .context("late reservation lacks both sizing inputs")?;
    Ok(ExecutionHostBudget { input, ..aggregate })
}

fn late_visual_budget(
    visual: ExecutionHostBudget,
    decoded_rgba: usize,
    persistent_input: usize,
) -> Result<ExecutionHostBudget> {
    sequential_budget(
        ExecutionHostBudget {
            input: persistent_input,
            ..ExecutionHostBudget::default()
        },
        visual,
        decoded_rgba,
    )
}

fn sequential_budget(
    causal: ExecutionHostBudget,
    visual: ExecutionHostBudget,
    decoded_rgba: usize,
) -> Result<ExecutionHostBudget> {
    // RGBA dies after visual forward. Its F32 output and the causal persistent
    // F16 inputs overlap during the bridge, in distinct Host classes. The
    // causal input includes the bridge and any wave uploads charged here.
    Ok(ExecutionHostBudget {
        input: causal.input.max(
            visual
                .input
                .checked_add(decoded_rgba)
                .context("visual PNG decode and preprocessing capacity overflow")?,
        ),
        output: causal.output.max(visual.output),
        // Original visual close acknowledgement precedes causal installation.
        staging: causal.staging.max(visual.staging),
        // Materializers may retain converted backing across phases. Preserve
        // both real requirements rather than assuming a cache was released.
        weights: causal
            .weights
            .checked_add(visual.weights)
            .context("visual and causal WeightBacking capacity overflow")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn late_visual_grant_keeps_only_actual_inputs_beside_the_two_seat_wave() {
        let host = HostMemoryAccount::new(
            HostMemoryLimits::new(
                134,
                HostMemoryClassLimits {
                    input_preprocess_bytes: 86,
                    output_bytes: 36,
                    transfer_staging_bytes: 5,
                    weight_backing_bytes: 7,
                },
            )
            .unwrap(),
        );
        let input = HostMemoryClass::InputPreprocess;
        let original = host.reserve_scope(&[(input, 24)]).unwrap();
        let head = original
            .account()
            .allocate_zeroed(input, 24)
            .unwrap()
            .freeze();
        let aggregate = ExecutionHostBudget {
            input: 2 * head.backing_bytes() + 32,
            output: 24,
            ..ExecutionHostBudget::default()
        };
        let reserved = late_reservation_budget(aggregate, head.backing_bytes()).unwrap();
        host.check_scope_capacity(&reserved.claims()).unwrap();
        let free = ExecutionHostBudget {
            input: reserved.input - head.backing_bytes(),
            ..reserved
        };
        let native = host.exchange_scope(original, &free.claims()).unwrap();
        assert_eq!(host.usage().unwrap().committed_bytes(), 24 + 32 + 24);
        let visual = ExecutionHostBudget {
            input: 10,
            output: 12,
            staging: 5,
            weights: 7,
        };
        let late = late_visual_budget(visual, 12, 30).unwrap();
        assert_eq!(
            late,
            ExecutionHostBudget {
                input: 30,
                ..visual
            }
        );
        let pressure = host.reserve_scope(&[(input, 1)]).unwrap();
        assert!(host.reserve_scope(&late.claims()).is_err());
        drop(pressure);
        let producer = host.reserve_scope(&late.claims()).unwrap();
        let peer = producer
            .account()
            .allocate_zeroed(input, 30)
            .unwrap()
            .freeze();
        let retained = peer.clone();
        producer.close().unwrap();
        drop(peer);
        assert_eq!(host.usage().unwrap().committed_bytes(), 24 + 32 + 24 + 30);
        assert!(native.account().owns(&head) && native.account().owns(&retained));
        let wave = native.account().allocate_zeroed(input, 32).unwrap();
        assert!(native.account().allocate_zeroed(input, 1).is_err());
        drop((wave, native, head, retained));
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }

    #[test]
    fn late_budget_checks_the_decode_peak_and_both_sizing_inputs() {
        let budget = ExecutionHostBudget {
            input: 17,
            ..ExecutionHostBudget::default()
        };
        assert_eq!(late_visual_budget(budget, 12, 20).unwrap().input, 29);
        assert!(late_visual_budget(budget, usize::MAX, 20).is_err());
        assert!(late_reservation_budget(budget, 0).is_err());
        assert!(late_reservation_budget(budget, 9).is_err());
        assert!(late_reservation_budget(budget, usize::MAX).is_err());
    }

    #[test]
    fn admitted_phase_keeps_ingress_and_output_credit_outside_sequential_work() {
        let geometry = HostMemoryAccount::with_allocation_alignment(
            HostMemoryLimits::new(
                4096,
                HostMemoryClassLimits {
                    input_preprocess_bytes: 4096,
                    output_bytes: 4096,
                    transfer_staging_bytes: 4096,
                    weight_backing_bytes: 4096,
                },
            )
            .unwrap(),
            16,
        )
        .unwrap();
        // Query actual allocator backing, including both alignment padding
        // and the leading-offset allowance; rounded payload alone is smaller.
        let physical = |bytes| geometry.backing_bytes(bytes).unwrap();
        let causal = ExecutionHostBudget {
            input: physical(17) + physical(57),
            output: physical(21),
            staging: physical(16),
            weights: physical(19),
        };
        let visual = ExecutionHostBudget {
            input: physical(17),
            output: physical(33),
            staging: physical(32),
            weights: physical(5),
        };
        let caps = HostMemoryClassLimits {
            input_preprocess_bytes: physical(3) + physical(17) + physical(57),
            output_bytes: physical(1) + physical(33),
            transfer_staging_bytes: physical(32),
            weight_backing_bytes: physical(19) + physical(5),
        };
        let total = caps.input_preprocess_bytes
            + caps.output_bytes
            + caps.transfer_staging_bytes
            + caps.weight_backing_bytes;
        let retained_ingress = physical(3) + physical(1);
        let host = HostMemoryAccount::with_allocation_alignment(
            HostMemoryLimits::new(total, caps).unwrap(),
            16,
        )
        .unwrap();
        let ingress = host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, 3)
            .unwrap();
        let output_credit = host
            .reserve_scope(&[(HostMemoryClass::Output, physical(1))])
            .unwrap();
        let budget = sequential_budget(causal, visual, host.backing_bytes(33).unwrap()).unwrap();
        let phase = host.reserve_scope(&budget.claims()).unwrap();
        let work = phase.account();
        let rgba = work
            .allocate_zeroed(HostMemoryClass::InputPreprocess, 33)
            .unwrap();
        let patches = work
            .allocate_zeroed(HostMemoryClass::InputPreprocess, 17)
            .unwrap();
        let output = work.allocate_zeroed(HostMemoryClass::Output, 33).unwrap();
        drop((rgba, patches));
        let persistent = work
            .allocate_zeroed(HostMemoryClass::InputPreprocess, 17)
            .unwrap();
        // The real F32 output and separately charged causal bridge coexist.
        assert_eq!(host.usage().unwrap().committed_bytes(), total);
        drop(output);
        let wave = work
            .allocate_zeroed(HostMemoryClass::InputPreprocess, 57)
            .unwrap();
        assert!(work
            .allocate_zeroed(HostMemoryClass::InputPreprocess, 1)
            .is_err());
        drop((persistent, wave, work, phase));
        assert_eq!(host.usage().unwrap().committed_bytes(), retained_ingress);
        drop((ingress, output_credit));
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    }

    #[test]
    fn overflowing_decode_or_weight_requirements_are_rejected() {
        let causal = ExecutionHostBudget {
            input: 140,
            output: 30,
            staging: 7,
            weights: 90,
        };
        let visual = ExecutionHostBudget {
            input: 100,
            output: 110,
            staging: 9,
            weights: 60,
        };
        assert!(sequential_budget(causal, visual, usize::MAX).is_err());
        assert!(sequential_budget(
            ExecutionHostBudget {
                weights: usize::MAX,
                ..causal
            },
            visual,
            0,
        )
        .is_err());
    }
}
