//! Estimator and execution entrypoints for the causal attention provider.

use super::*;

pub(super) fn storage_bindings(
    semantics: CausalAttentionSemantics,
) -> Result<Vec<ProviderStorageBindingRequirement>, VNextError> {
    let paged = DynamicStorageRequirement::new(vec![DynamicStorageProfile::new(
        DynamicStorageAllocator::FixedBlockArena {
            block_bytes: VNEXT_KV_PAGE_BYTES,
        },
        DynamicStorageView::PagedRegions {
            block_bytes: VNEXT_KV_PAGE_BYTES,
        },
    )?])?;
    Ok((0..semantics.input_count())
        .map(|ordinal| {
            ProviderStorageBindingRequirement::new(
                ResolvedValueRole::Input,
                ordinal,
                if semantics.is_state(ordinal) {
                    paged.clone()
                } else {
                    DynamicStorageRequirement::contiguous()
                },
            )
        })
        .chain(std::iter::once(ProviderStorageBindingRequirement::new(
            ResolvedValueRole::Output,
            0,
            DynamicStorageRequirement::contiguous(),
        )))
        .collect())
}

impl OperationResourceEstimator for CudaCausalPagedAttentionProvider {
    fn descriptor(&self) -> &OperationProviderDescriptor {
        &self.descriptor
    }

    fn estimate_resources(
        &self,
        request: OperationResourceEstimateRequest<'_>,
    ) -> Result<OperationResourceEstimate, VNextError> {
        ensure_estimator_request(
            &self.descriptor,
            &request,
            self.descriptor.operation_id().as_str(),
        )?;
        let shape = CausalAttentionShape::from_attributes_for_execution(
            request.attributes(),
            self.semantics,
            self.decode_attention_grouping,
            self.execution_context_limit,
            self.functions.qsa_prefill.is_some(),
        )
        .map_err(invalid_plan)?;
        let q8act = self
            .q8act
            .then(|| {
                PreparedAttentionProjections::prepare(
                    Q8ActAttentionProfile::Causal,
                    request.values(),
                )
            })
            .transpose()
            .map_err(invalid_plan)?;

        let q8act = if let Some(runtime) = &self.functions.upstream {
            Some(
                PreparedAttentionProjections::prepare_upstream(
                    Q8ActAttentionProfile::Causal,
                    request.values(),
                    runtime.clone(),
                )
                .map_err(invalid_plan)?,
            )
        } else {
            q8act
        };
        let pack_per_token = q8act
            .as_ref()
            .map_or(0, PreparedAttentionProjections::bytes_per_token);
        let pack_slop = q8act
            .as_ref()
            .map_or(0, PreparedAttentionProjections::alignment_slop);
        let projection = CausalProjection::for_operation(
            request.values(),
            self.semantics.projection_ports(),
            self.functions.weight_support,
            shape.qsa && shape.mxfp8,
            #[cfg(feature = "vllm-marlin")]
            self.projection_runtime,
        )
        .map_err(invalid_plan)?;
        let (mx_fixed, mx_per_row) = projection.mxfp8_scratch().map_err(invalid_plan)?;
        let indexed_bytes = indexed_qsa::scratch_bytes(shape).map_err(invalid_plan)?;
        // The invocation formula rounds the total up to SCRATCH_ALIGNMENT,
        // so adding a whole aligned tile also covers padding before it.
        let tile_reservation = shape.tile_bytes(self.functions.ordered_rows.tiled(8));
        let scratch = ProviderWorkspaceRequirement::from_formula(
            ProviderWorkspaceSizeFormula::affine(
                projection
                    .workspace_reservation_bytes()
                    .and_then(|bytes| {
                        bytes
                            .checked_add(pack_slop)
                            .and_then(|v| v.checked_add(mx_fixed))
                            .and_then(|v| v.checked_add(indexed_bytes))
                            .and_then(|v| v.checked_add(tile_reservation))
                            .and_then(|bytes| {
                                bytes.checked_add(
                                    q8act
                                        .as_ref()
                                        .map_or(0, PreparedAttentionProjections::fixed_bytes),
                                )
                            })
                            .ok_or_else(|| "causal pack scratch alignment overflows".into())
                    })
                    .map_err(invalid_plan)?,
                shape
                    .attention_policy_scratch_bytes(self.attention_policy)
                    .map_err(invalid_plan)?,
                shape
                    .scratch_bytes_per_token()
                    .and_then(|bytes| {
                        bytes
                            .checked_add(projection.transform_bytes_per_token())
                            .and_then(|v| v.checked_add(mx_per_row))
                            .and_then(|bytes| bytes.checked_add(pack_per_token))
                            .ok_or_else(|| "causal Hadamard scratch size overflows".to_owned())
                    })
                    .map_err(invalid_plan)?,
            )?,
            SCRATCH_ALIGNMENT,
            ProviderWorkspaceScope::Invocation,
            ProviderWorkspaceReusePolicy::OverwriteBeforeRead,
            DynamicStorageRequirement::contiguous(),
        )?;
        let binding = ProviderWorkspaceRequirement::from_formula(
            ProviderWorkspaceSizeFormula::actual_sequences(
                shape.binding_slot_bytes().map_err(invalid_plan)?,
            )?,
            SCRATCH_ALIGNMENT,
            ProviderWorkspaceScope::Invocation,
            ProviderWorkspaceReusePolicy::OverwriteBeforeRead,
            DynamicStorageRequirement::contiguous(),
        )?;
        let persistent = q8act
            .as_ref()
            .map(PreparedAttentionProjections::persistent_requirement)
            .transpose()
            .map_err(invalid_plan)?
            .flatten();
        let estimate = OperationResourceEstimate::new(
            self.descriptor.resource_estimator_id(),
            self.descriptor.resource_estimator_version(),
            self.descriptor
                .resource_estimator_implementation_fingerprint(),
            request.input_fingerprint(),
            VALUE_ALIGNMENT_BYTES,
            Some(scratch),
            persistent,
        )
        .with_binding(binding);
        Ok(match q8act {
            Some(plan) => estimate.with_projection_numerics(plan.into_numerics()),
            None => estimate,
        })
    }
}

impl OperationProvider<CudaDeviceRuntime> for CudaCausalPagedAttentionProvider {
    fn reusable_binding_resources(&self) -> ferrum_runtime::ReusableBindingResources {
        if self.upstream {
            ferrum_runtime::ReusableBindingResources::All
        } else {
            ferrum_runtime::ReusableBindingResources::RequestStateAndBinding
        }
    }

    fn reusable_execution_topology(
        &self,
        request: ReusableExecutionTopologyRequest<'_>,
    ) -> Result<ReusableExecutionTopology, VNextError> {
        if self.semantics == CausalAttentionSemantics::ExplicitRope {
            if !explicit_decode::can_capture(
                self.precision,
                self.attention_policy,
                request.work_shape().participant_token_ranges(),
                |role, port| request.binding_uses_packed_batch_coordinates(role, port),
            )? {
                return Ok(ReusableExecutionTopology::EagerBoundary);
            }
        } else if self.semantics.uses_sequence_local_attention()
            && self.semantics != CausalAttentionSemantics::QsaWithinBudgetMrope
        {
            return Ok(ReusableExecutionTopology::EagerBoundary);
        }
        let mut values = (0..self.semantics.input_count())
            .filter(|ordinal| !self.semantics.is_state(*ordinal))
            .map(|ordinal| {
                ReusableExecutionValueAddress::captured(ResolvedValueRole::Input, ordinal)
            })
            .collect::<Vec<_>>();
        values.extend([
            ReusableExecutionValueAddress::program_binding(
                ResolvedValueRole::Input,
                self.semantics.kv_port(),
            ),
            ReusableExecutionValueAddress::captured(ResolvedValueRole::Output, 0),
        ]);
        if self.semantics.int8_kv() {
            values.push(ReusableExecutionValueAddress::program_binding(
                ResolvedValueRole::Input,
                9,
            ));
        }
        let mut workspaces = vec![
            ReusableExecutionWorkspaceAddress::Scratch,
            ReusableExecutionWorkspaceAddress::Binding,
        ];
        if self.upstream {
            workspaces.push(ReusableExecutionWorkspaceAddress::Persistent);
        }
        if request
            .reusable_address_scope(&values, &workspaces)?
            .is_none()
        {
            return Ok(ReusableExecutionTopology::EagerBoundary);
        }
        reusable_attention_topology(
            &request,
            self.attention_policy,
            self.semantics,
            self.decode_attention_grouping,
            self.execution_context_limit,
            self.functions.qsa_prefill.is_some(),
        )
        .map_err(invalid_plan)
    }

    fn encode_selected(
        &self,
        invocation: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<EncodedDeviceOperation<CudaDeviceCommand>, OperationFailure> {
        let identity = invocation.participants()[0].identity().clone();
        encode_attention(
            &self.functions,
            self.descriptor.provider_implementation_fingerprint(),
            self.attention_policy,
            self.program_binding_upload_strategy,
            self.packed_decode_prepare_gate,
            self.decode_attention_grouping,
            self.causal_decode_kv_reuse,
            self.execution_context_limit,
            self.semantics,
            self.precision,
            self.descriptor.operation_id().as_str(),
            #[cfg(feature = "vllm-marlin")]
            self.projection_runtime,
            invocation,
            EncodingTarget::Full,
            None,
        )
        .and_then(Encoding::full)
        .map_err(|message| {
            OperationFailure::new(
                identity,
                ProfilePhase::Forward,
                "cuda.causal_paged_attention.encode",
                message.chars().take(2048).collect::<String>(),
                false,
            )
            .expect("core-issued CUDA causal attention identity must be valid")
        })
    }

    fn encode_selected_with_segment_declaration(
        &self,
        invocation: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<
        (
            EncodedDeviceOperation<CudaDeviceCommand>,
            Option<ferrum_runtime::SegmentBindingDeclaration>,
        ),
        OperationFailure,
    > {
        let mut declaration = None;
        let identity = invocation.participants()[0].identity().clone();
        encode_attention(
            &self.functions,
            self.descriptor.provider_implementation_fingerprint(),
            self.attention_policy,
            self.program_binding_upload_strategy,
            self.packed_decode_prepare_gate,
            self.decode_attention_grouping,
            self.causal_decode_kv_reuse,
            self.execution_context_limit,
            self.semantics,
            self.precision,
            self.descriptor.operation_id().as_str(),
            #[cfg(feature = "vllm-marlin")]
            self.projection_runtime,
            invocation,
            EncodingTarget::Full,
            Some(&mut declaration),
        )
        .and_then(|encoded| encoded.full().map(|operation| (operation, declaration)))
        .map_err(|message| {
            OperationFailure::new(
                identity,
                ProfilePhase::Forward,
                "cuda.causal_paged_attention.encode",
                message.chars().take(2048).collect::<String>(),
                false,
            )
            .expect("core-issued CUDA causal attention identity must be valid")
        })
    }

    fn encode_reusable_execution_bindings(
        &self,
        invocation: BatchedOperationInvocation<'_, CudaDeviceBuffer>,
    ) -> Result<EncodedReusableExecutionBindings<CudaDeviceCommand>, OperationFailure> {
        let identity = invocation.participants()[0].identity().clone();
        for participant in invocation.participants() {
            let validate = || {
                let group32 = self.semantics.is_qsa()
                    && super::super::mxfp8::requested(participant.attributes())?;
                CausalProjection::for_operation(
                    participant.bindings(),
                    self.semantics.projection_ports(),
                    self.functions.weight_support,
                    group32,
                    #[cfg(feature = "vllm-marlin")]
                    self.projection_runtime,
                )
            };
            validate().map_err(|message| {
                provider_failure(
                    identity.clone(),
                    "cuda.causal_paged_attention.projection_abi",
                    message,
                )
            })?;
        }
        let small_hybrid = self
            .functions
            .upstream
            .as_ref()
            .map(|r| r.g32_binding_only(&invocation))
            .transpose()
            .map_err(|message| {
                provider_failure(
                    identity.clone(),
                    "cuda.causal_paged_attention.hybrid_bindings",
                    message,
                )
            })?
            .unwrap_or(false);
        if self.upstream && !small_hybrid {
            if invocation.program_binding().is_none() {
                // Preserve dynamic-binding placement without a compiled slot.
                return self
                    .encode_selected(invocation)
                    .map(EncodedReusableExecutionBindings::from_operation);
            }
            return encode_attention(
                &self.functions,
                self.descriptor.provider_implementation_fingerprint(),
                self.attention_policy,
                self.program_binding_upload_strategy,
                self.packed_decode_prepare_gate,
                self.decode_attention_grouping,
                self.causal_decode_kv_reuse,
                self.execution_context_limit,
                self.semantics,
                self.precision,
                self.descriptor.operation_id().as_str(),
                #[cfg(feature = "vllm-marlin")]
                self.projection_runtime,
                invocation,
                EncodingTarget::BindingsOnly,
                None,
            )
            .and_then(Encoding::bindings)
            .map_err(|message| {
                provider_failure(
                    identity,
                    "cuda.causal_attention.upstream_reusable_bindings",
                    message,
                )
            });
        }
        encode_reusable_attention_bindings(
            invocation,
            self.semantics,
            self.precision,
            self.decode_attention_grouping,
            self.execution_context_limit,
            self.functions.qsa_prefill.is_some(),
            self.program_binding_upload_strategy,
            self.descriptor.operation_id().as_str(),
        )
        .map_err(|message| {
            OperationFailure::new(
                identity,
                ProfilePhase::Forward,
                "cuda.causal_paged_attention.encode_reusable_bindings",
                message.chars().take(2048).collect::<String>(),
                false,
            )
            .expect("core-issued CUDA causal attention identity must be valid")
        })
    }
}
