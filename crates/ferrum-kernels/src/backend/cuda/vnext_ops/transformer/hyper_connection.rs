//! Residual-stream routing for BF16 decoder programs, batched over token rows.
use super::*;
use ferrum_runtime::HyperConnectionOp;
use std::sync::Arc;

mod launch;

#[derive(Clone)]
struct Kernels {
    expand: CudaFunction,
    apply: CudaFunction,
    norm: CudaFunction,
    silu: CudaFunction,
    mix: CudaFunction,
    gate: CudaFunction,
}

pub(in crate::backend::cuda::vnext_ops) fn providers(
    runtime: &CudaDeviceRuntime,
) -> Result<Vec<Box<dyn OperationProvider<CudaDeviceRuntime>>>, CudaDeviceRuntimeError> {
    let module = runtime
        .context()
        .load_module(Ptx::from_src(crate::ptx::HYPER_CONNECTION.to_owned()))
        .map_err(|e| CudaDeviceRuntimeError::driver("load hyper-connection module", e))?;
    let function = |name| {
        module
            .load_function(name)
            .map_err(|e| CudaDeviceRuntimeError::driver("load hyper-connection kernel", e))
    };
    let kernels = Arc::new(Kernels {
        expand: function("hc_expand")?,
        apply: function("hc_apply")?,
        norm: function("hc_norm")?,
        silu: function("hc_lowrank_silu")?,
        mix: function("hc_mix")?,
        gate: function("hc_injection_gate")?,
    });
    HyperConnectionOp::ALL
        .into_iter()
        .map(|op| {
            let contract = op.contract().map_err(contract_error)?;
            let desc = contract.descriptor();
            let mut bindings = contiguous_bindings(desc.inputs.len() as u32);
            if op == HyperConnectionOp::Mix {
                bindings.push(ProviderStorageBindingRequirement::new(
                    ResolvedValueRole::Output,
                    1,
                    DynamicStorageRequirement::contiguous(),
                ));
            }
            let suffix = op.operation_id().trim_start_matches("operation.");
            let descriptor = provider_descriptor(
                runtime,
                &contract,
                &format!("provider.cuda.{suffix}"),
                op.capability_id(),
                &format!("resource-estimator.cuda.{suffix}"),
                bindings,
                implementation_fingerprint(&[
                    include_bytes!("hyper_connection.rs"),
                    include_bytes!("hyper_connection/launch.rs"),
                    crate::ptx::HYPER_CONNECTION.as_bytes(),
                    op.operation_id().as_bytes(),
                ]),
            )?
            .with_candidate_state_effects(
                ferrum_runtime::ProviderCandidateStateEffects::PrefixCausal { ports: Vec::new() },
            );
            Ok(Box::new(Provider {
                op,
                descriptor,
                kernels: kernels.clone(),
            })
                as Box<dyn OperationProvider<CudaDeviceRuntime>>)
        })
        .collect()
}

struct Provider {
    op: HyperConnectionOp,
    descriptor: OperationProviderDescriptor,
    kernels: Arc<Kernels>,
}

#[derive(Clone, Copy, PartialEq)]
struct Geometry {
    width: i32,
    streams: i32,
    hyper: i32,
    rank: i32,
    epsilon: f32,
}

impl Geometry {
    fn from_bindings(
        op: HyperConnectionOp,
        attributes: &BTreeMap<AttributeId, SemanticValue>,
        values: &[ResolvedValueBinding],
    ) -> Result<Self, String> {
        let dim = |name| {
            let value = unsigned_attribute(attributes, name)?;
            if value == 0 {
                return Err(format!("zero hyper-connection dimension {name}"));
            }
            checked_i32(value, name)
        };
        let width = dim("hidden_size")?;
        let streams = dim("stream_count")?;
        let hyper = dim("hyper_size")?;
        if width.checked_mul(streams) != Some(hyper) {
            return Err("hyper_size must equal hidden_size times stream_count".into());
        }
        let mixing = matches!(op, HyperConnectionOp::Mix | HyperConnectionOp::FinalMix);
        let rank = if mixing { dim("low_rank")? } else { 0 };
        let epsilon = if mixing {
            rational_attribute(attributes, "epsilon")?
        } else {
            0.0
        };
        let check = |role, index, expected: &[u64]| {
            let value = binding(values, role, index)?;
            if !typed_contiguous(value, ElementType::Bf16)
                || value.tensor().dimensions() != expected
            {
                return Err(format!(
                    "hyper-connection {role:?}[{index}] requires contiguous BF16 {expected:?}"
                ));
            }
            Ok(())
        };
        use ResolvedValueRole::{Input, Output};
        let rows = *binding(values, Input, 0)?
            .tensor()
            .dimensions()
            .first()
            .ok_or("missing token dimension")?;
        let (h, s, w, r) = (width as u64, streams as u64, hyper as u64, rank as u64);
        check(
            Input,
            0,
            &[
                rows,
                if op == HyperConnectionOp::Expand {
                    h
                } else {
                    w
                },
            ],
        )?;
        check(Output, 0, &[rows, if mixing { h } else { w }])?;
        match op {
            HyperConnectionOp::Expand => {}
            HyperConnectionOp::Apply => {
                check(Input, 1, &[rows, h])?;
                check(Input, 2, &[rows, s])?;
            }
            HyperConnectionOp::Mix | HyperConnectionOp::FinalMix => {
                let weights: &[u32] = if op == HyperConnectionOp::Mix {
                    &[1, 2, 3, 4]
                } else {
                    &[1, 2, 3]
                };
                ProjectionWeightSupport::DenseBf16.validate_values(values, weights)?;
                check(Input, 1, &[w])?;
                check(Input, 2, &[r, w])?;
                check(Input, 3, &[w, r])?;
                if op == HyperConnectionOp::Mix {
                    check(Input, 4, &[s, w])?;
                    check(Output, 1, &[rows, s])?;
                }
            }
        }
        Ok(Self {
            width,
            streams,
            hyper,
            rank,
            epsilon,
        })
    }

    fn scratch_per_row(self) -> u64 {
        if self.rank == 0 {
            return 0;
        }
        // Normalized streams, up-projection logits, down-projection activation.
        (2 * self.hyper as u64 + self.rank as u64) * ElementType::Bf16.size_bytes()
    }
}

impl OperationResourceEstimator for Provider {
    fn descriptor(&self) -> &OperationProviderDescriptor {
        &self.descriptor
    }
    fn estimate_resources(
        &self,
        request: OperationResourceEstimateRequest<'_>,
    ) -> Result<OperationResourceEstimate, VNextError> {
        ensure_estimator_request(&self.descriptor, &request, self.op.operation_id())?;
        let geometry = Geometry::from_bindings(self.op, request.attributes(), request.values())
            .map_err(invalid_plan)?;
        let bytes = geometry.scratch_per_row();
        let scratch = if bytes == 0 {
            None
        } else {
            Some(ProviderWorkspaceRequirement::from_formula(
                ProviderWorkspaceSizeFormula::tokens(bytes)?,
                VALUE_ALIGNMENT_BYTES,
                ProviderWorkspaceScope::Invocation,
                ProviderWorkspaceReusePolicy::OverwriteBeforeRead,
                DynamicStorageRequirement::contiguous(),
            )?)
        };
        Ok(estimate(
            &self.descriptor,
            request.input_fingerprint(),
            scratch,
        ))
    }
}

impl OperationProvider<CudaDeviceRuntime> for Provider {
    fn reusable_execution_topology(
        &self,
        request: ReusableExecutionTopologyRequest<'_>,
    ) -> Result<ReusableExecutionTopology, VNextError> {
        let addresses = request
            .bindings()
            .iter()
            .map(|value| ReusableExecutionValueAddress::captured(value.role(), value.ordinal()))
            .collect::<Vec<_>>();
        let workspaces: &[_] = if matches!(
            self.op,
            HyperConnectionOp::Mix | HyperConnectionOp::FinalMix
        ) {
            &[ReusableExecutionWorkspaceAddress::Scratch]
        } else {
            &[]
        };
        Ok(
            if request
                .reusable_address_scope(&addresses, workspaces)?
                .is_some()
            {
                ReusableExecutionTopology::Static
            } else {
                ReusableExecutionTopology::EagerBoundary
            },
        )
    }

    fn encode_selected(
        &self,
        invocation: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<EncodedDeviceOperation<CudaDeviceCommand>, OperationFailure> {
        let identity = invocation.participants()[0].identity().clone();
        self.encode(invocation)
            .map(EncodedDeviceOperation::compute)
            .map_err(|message| provider_failure(identity, "cuda.hyper_connection.encode", message))
    }
}

impl Provider {
    fn encode(
        &self,
        invocation: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<CudaDeviceCommand, String> {
        use HyperConnectionOp::{Apply, Expand, FinalMix, Mix};
        use ResolvedValueRole::{Input, Output};
        ensure_invocation(&invocation, self.op.operation_id())?;
        let participants = invocation.participants();
        let first = &participants[0];
        let geometry = Geometry::from_bindings(self.op, first.attributes(), first.bindings())?;
        for p in &participants[1..] {
            if Geometry::from_bindings(self.op, p.attributes(), p.bindings())? != geometry {
                return Err(
                    "participants disagree on hyper-connection dimensions or epsilon".into(),
                );
            }
        }
        let tokens = invocation.work_shape().immediate_tokens();
        let token_ports: &[(ResolvedValueRole, u32)] = match self.op {
            Expand | FinalMix => &[(Input, 0), (Output, 0)],
            Apply => &[(Input, 0), (Input, 1), (Input, 2), (Output, 0)],
            Mix => &[(Input, 0), (Output, 0), (Output, 1)],
        };
        let coordinate_modes = token_ports
            .iter()
            .map(|&(role, ordinal)| {
                token_binding_is_packed(&invocation, role, ordinal)
                    .map(|packed| ((role, ordinal), packed))
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?;
        let packed = coordinate_modes.values().all(|&packed| packed);
        let weight = |index| shared_full_region(&invocation, Input, index, ElementType::Bf16);
        let weights = if matches!(self.op, Mix | FinalMix) {
            (1..=if self.op == Mix { 4 } else { 3 })
                .map(weight)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            Vec::new()
        };
        let mut regions = Vec::new();
        let mut groups = Vec::new();
        let ranges = invocation.participant_token_ranges();
        if ranges.len() != participants.len() {
            return Err("missing hyper-connection participant token range".into());
        }
        for index in 0..if packed { 1 } else { participants.len() } {
            let p = &participants[index];
            let range = &ranges[index];
            let count = if packed {
                tokens
            } else {
                range.immediate_tokens()
            };
            let rows = checked_i32(count, "hyper-connection token count")?;
            let token_region = |role, ordinal| {
                if packed {
                    return shared_token_region(
                        &invocation,
                        role,
                        ordinal,
                        ElementType::Bf16,
                        tokens,
                    );
                }
                let offset = if coordinate_modes[&(role, ordinal)] {
                    range.immediate_token_range().start
                } else {
                    range.source_token_range().start
                };
                contiguous_token_region(
                    p,
                    binding(p.bindings(), role, ordinal)?,
                    ElementType::Bf16,
                    offset,
                    count,
                )
            };
            let start = regions.len();
            regions.extend([token_region(Input, 0)?, token_region(Output, 0)?]);
            match self.op {
                Expand => {}
                Apply => regions.extend([token_region(Input, 1)?, token_region(Input, 2)?]),
                Mix | FinalMix => {
                    regions.extend_from_slice(&weights[..3]);
                    let bytes = geometry
                        .scratch_per_row()
                        .checked_mul(count)
                        .ok_or("hyper-connection scratch bytes overflow")?;
                    regions.push(if packed {
                        shared_scratch_region(&invocation, bytes)?
                    } else {
                        contiguous_scratch_region(p, bytes)?
                    });
                    if self.op == Mix {
                        regions.extend([weights[3].clone(), token_region(Output, 1)?]);
                    }
                }
            }
            groups.push((start..regions.len(), rows));
        }
        let participant_count = checked_u32(
            participants.len() as u64,
            "hyper-connection participant count",
        )?;
        let op = self.op;
        let kernels = self.kernels.clone();
        let mut key = CudaCommandReplayKeyBuilder::new(
            self.descriptor.provider_implementation_fingerprint(),
            op.operation_id(),
        )
        .boolean(packed)
        .i32(geometry.width)
        .i32(geometry.streams)
        .i32(geometry.rank)
        .f32(geometry.epsilon);
        for (_, rows) in &groups {
            key = key.i32(*rows);
        }
        let replay_key = key.finish();
        let group_count = groups.len() as u64;
        let command = if matches!(op, Expand | Apply) {
            CudaDeviceCommand::replayable_operation(
                op.operation_id(),
                regions,
                replay_key,
                move |stream, buffers| {
                    for (span, rows) in &groups {
                        launch::residual(
                            op,
                            &kernels,
                            stream,
                            &buffers[span.clone()],
                            geometry,
                            *rows,
                        )?;
                    }
                    Ok(())
                },
            )
        } else {
            CudaDeviceCommand::replayable_operation_with_blas(
                op.operation_id(),
                regions,
                replay_key,
                move |stream, blas, buffers| {
                    for (span, rows) in &groups {
                        launch::mix(
                            &kernels,
                            stream,
                            blas,
                            &buffers[span.clone()],
                            geometry,
                            *rows,
                        )?;
                    }
                    Ok(())
                },
            )
        };
        let dispatches = match op {
            Expand | Apply => 1,
            FinalMix => 5,
            Mix => 7,
        };
        command
            .and_then(|c| {
                c.with_work_attribution(
                    if packed {
                        DeviceBatchingForm::Packed
                    } else {
                        DeviceBatchingForm::ParticipantLoop
                    },
                    participant_count,
                    tokens,
                    group_count * dispatches,
                    0,
                )
            })
            .map_err(|e| e.to_string())
    }
}
