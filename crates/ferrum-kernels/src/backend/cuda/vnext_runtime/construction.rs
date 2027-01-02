//! Validate device capabilities and initialize runtime-owned CUDA resources and policy.

use super::*;

impl CudaDeviceRuntime {
    /// Check native driver/context availability before selecting this backend.
    /// This does not load operators, allocate model resources or require the
    /// optional Candle compatibility backend.
    pub fn probe_device(ordinal: usize) -> Result<(), CudaDeviceRuntimeError> {
        CudaContext::new(ordinal)
            .map(|_| ())
            .map_err(|error| CudaDeviceRuntimeError::driver("context creation", error))
    }

    /// Host account padding must be charged before allocating registered slots.
    pub fn pinned_weight_upload_alignment() -> Result<usize, CudaDeviceRuntimeError> {
        pinned_host::CudaPinnedHostRegistry::required_alignment()
    }

    pub fn new(config: CudaDeviceRuntimeConfig) -> Result<Self, CudaDeviceRuntimeError> {
        Self::new_with_program_binding_upload_strategy(config, ProgramBindingUploadStrategy::Sparse)
    }

    pub fn new_with_program_binding_upload_strategy(
        config: CudaDeviceRuntimeConfig,
        strategy: ProgramBindingUploadStrategy,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::new_for_purpose(config, CudaRuntimePurpose::Execution, strategy)
    }

    /// Only the non-executing catalog exporter may use this constructor. Its
    /// result is consumed into source declarations, never returned as a runtime
    /// or used for family selection, admission, or kernel launches.
    pub(in super::super) fn new_for_native_catalog(
        config: CudaDeviceRuntimeConfig,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        Self::new_for_purpose(
            config,
            CudaRuntimePurpose::NativeCatalogDeclaration,
            ProgramBindingUploadStrategy::Sparse,
        )
    }

    fn new_for_purpose(
        mut config: CudaDeviceRuntimeConfig,
        purpose: CudaRuntimePurpose,
        program_binding_upload_strategy: ProgramBindingUploadStrategy,
    ) -> Result<Self, CudaDeviceRuntimeError> {
        if !config.attention_execution_policy.is_resolved() {
            return Err(CudaDeviceRuntimeError::contract(
                "CUDA runtime requires a resolved attention execution policy",
            ));
        }
        let context = CudaContext::new(config.ordinal)
            .map_err(|error| CudaDeviceRuntimeError::driver("context creation", error))?;
        // Advertise the fragment op only when both the embedded module and
        // the actual device support its SM80 MMA instructions.
        let major = context.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(|error| CudaDeviceRuntimeError::driver("MMA compute capability", error))?;
        // The general runtime offers the BF16 decoder only on capable GPUs.
        // Explicit bounded BF16 configurations retain their original hard check.
        if major < 8
            && super::super::vnext_ops::residual_stream_decoder::enabled(&config.capabilities)
        {
            config.capabilities.retain(|id| {
                !super::super::vnext_ops::residual_stream_decoder::capabilities()
                    .any(|name| name == id.as_str())
            });
        }
        crate::backend::cuda_tensor_causal_policy::validate_causal_compute_capability(
            &config.capabilities,
            major,
        )
        .map_err(CudaDeviceRuntimeError::contract)?;
        if major < 8 || !super::super::vnext_ops::rn_fragment_mma_compiled() {
            config.capabilities.retain(|capability| {
                capability.as_str()
                    != ferrum_runtime::DENSE_SWIGLU_GGUF_RN_F16_FRAGMENT_M1_TO8_CAPABILITY_ID
            });
        }
        let minor = context.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(|error| CudaDeviceRuntimeError::driver("DP4A compute capability", error))?;
        let q6_head_capability = ferrum_runtime::LAST_TOKEN_DENSE_LINEAR_Q6_MMQ_F32_CAPABILITY_ID;
        if major >= 8 && matches!(purpose, CudaRuntimePurpose::NativeCatalogDeclaration) {
            config.capabilities.insert(
                CapabilityId::new(q6_head_capability)
                    .map_err(|e| CudaDeviceRuntimeError::contract(e.to_string()))?,
            );
        } else if major < 8 || !super::super::vnext_ops::q6_mmq_f32_compiled() {
            config
                .capabilities
                .retain(|cap| cap.as_str() != q6_head_capability);
        }
        for profile in [
            ferrum_runtime::UpstreamMarkerV2Profile::SwiGlu,
            ferrum_runtime::UpstreamMarkerV2Profile::GatedDelta,
            ferrum_runtime::UpstreamMarkerV2Profile::Causal,
            ferrum_runtime::UpstreamMarkerV2Profile::SwiGluPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::SwiGluG32MmqPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::GatedDeltaPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::GatedDeltaG32MmqPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::CausalPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::CausalG32MmqPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::SwiGluExtraPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::GatedDeltaExtraPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::CausalExtraPrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::SwiGluExtraLargePrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::SwiGluExtraAllRows,
            ferrum_runtime::UpstreamMarkerV2Profile::GatedDeltaExtraLargePrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::GatedDeltaExtraAllRows,
            ferrum_runtime::UpstreamMarkerV2Profile::CausalExtraLargePrefill,
            ferrum_runtime::UpstreamMarkerV2Profile::CausalExtraAllRows,
        ] {
            if major >= 8 && matches!(purpose, CudaRuntimePurpose::NativeCatalogDeclaration) {
                config.capabilities.insert(
                    CapabilityId::new(profile.capability_id())
                        .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?,
                );
            } else if major < 8
                || !super::super::vnext_ops::upstream_profile_compiled(
                    profile.prefill() || profile.hybrid(),
                )
                || (profile.extra()
                    && !super::super::vnext_ops::upstream_extra_profile_compiled(
                        profile.extra_prefill(),
                    ))
                || (profile.hybrid()
                    && !super::super::vnext_ops::q8act_g32_profile_compiled(
                        ferrum_runtime::Q8ActSwiGluProfile::Q4KQ5KIq4Xs,
                    ))
            {
                config
                    .capabilities
                    .retain(|capability| capability.as_str() != profile.capability_id());
            }
        }
        for profile in [
            ferrum_runtime::Q8ActSwiGluProfile::Iq4Xs,
            ferrum_runtime::Q8ActSwiGluProfile::Q4KQ5KIq4Xs,
        ] {
            if major * 10 + minor < 61
                || !super::super::vnext_ops::q8act_g32_profile_compiled(profile)
            {
                config
                    .capabilities
                    .retain(|capability| capability.as_str() != profile.capability_id());
            }
        }
        // vNext owns all cross-stream ordering through explicit commands and
        // fences. Per-slice implicit events would create a second authority.
        if major * 10 + minor < 61
            || !super::super::vnext_ops::q8act_g32_profile_compiled(
                ferrum_runtime::Q8ActSwiGluProfile::Q4KQ5KIq4Xs,
            )
        {
            for profile in [
                ferrum_runtime::Q8ActAttentionProfile::GatedDelta,
                ferrum_runtime::Q8ActAttentionProfile::Causal,
            ] {
                config
                    .capabilities
                    .retain(|capability| capability.as_str() != profile.capability_id());
            }
        }
        unsafe {
            context.disable_event_tracking();
        }
        let allocation_stream = context
            .new_stream()
            .map_err(|error| CudaDeviceRuntimeError::driver("allocation stream creation", error))?;
        let input_upload_scatter = binding_scatter::BindingScatter::load(&context)?;
        let binding_scatter =
            if program_binding_upload_strategy == ProgramBindingUploadStrategy::CompactScatter {
                Some(input_upload_scatter.clone())
            } else {
                None
            };
        #[cfg(feature = "vllm-marlin")]
        let mxfp4_marlin_prepare = Mxfp4MarlinPrepareFunctions::load(&context)?;
        let total_memory_bytes = u64::try_from(
            context
                .total_mem()
                .map_err(|error| CudaDeviceRuntimeError::driver("memory query", error))?,
        )
        .map_err(|_| CudaDeviceRuntimeError::contract("CUDA memory size exceeds u64"))?;
        let ordinal = u32::try_from(config.ordinal)
            .map_err(|_| CudaDeviceRuntimeError::contract("CUDA ordinal exceeds u32"))?;
        let descriptor = DeviceDescriptor {
            id: config.device_id,
            class: DeviceClass::Accelerator,
            ordinal,
            total_memory_bytes,
            runtime_implementation_fingerprint: config.runtime_implementation_fingerprint,
            capabilities: config.capabilities,
            dynamic_storage_profiles: config.dynamic_storage_profiles,
        };
        descriptor
            .validate()
            .map_err(|error| CudaDeviceRuntimeError::contract(error.to_string()))?;
        let runtime_instance = NEXT_RUNTIME_INSTANCE
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                current.checked_add(1)
            })
            .map_err(|_| CudaDeviceRuntimeError::contract("CUDA runtime identity exhausted"))?;
        Ok(Self {
            descriptor,
            attention_execution_policy: config.attention_execution_policy,
            program_binding_upload_strategy,
            program_binding_upload_counters: Arc::new(ProgramBindingUploadCounters::default()),
            binding_scatter,
            input_upload_scatter,
            pinned_weight_upload: None,
            segment_binding_oracle: ferrum_runtime::SegmentBindingOracleMode::Disabled,
            segment_binding_oracle_audited_nodes: AtomicU64::new(0),
            segment_binding_owner_view_mode: ferrum_runtime::SegmentBindingOwnerViewMode::Legacy,
            segment_binding_indexed_encodes: AtomicU64::new(0),
            physical_segment_binding_encodes: AtomicU64::new(0),
            resident_decode_program_encodes: AtomicU64::new(0),
            resident_decode_program_refreshes: AtomicU64::new(0),
            sequence_physical_binding_tables_compiled: AtomicU64::new(0),
            packed_decode_prepare_gate: false,
            causal_decode_attention_grouping:
                ferrum_types::CausalDecodeAttentionGrouping::Contiguous,
            execution_context_limit: None,
            q4_mmvq_weight_decode: ferrum_types::Q4MmvqWeightDecode::Baseline,
            q5_mmvq_weight_decode: ferrum_types::Q5MmvqWeightDecode::Baseline,
            q8_projection_weight_preparation:
                ferrum_types::Q8ProjectionWeightPreparation::Compressed,
            causal_decode_kv_reuse: ferrum_types::CausalDecodeKvReuse::None,
            q4_shared_weight_decode_encodes: Arc::new(AtomicU64::new(0)),
            q5_shared_weight_decode_encodes: Arc::new(AtomicU64::new(0)),
            runtime_instance,
            context,
            allocation_stream,
            #[cfg(feature = "vllm-marlin")]
            mxfp4_marlin_prepare,
            quarantined: Mutex::new(Vec::new()),
            idle_native_lanes: None,
            idle_native_allocations: None,
            tensor_eager: None,
        })
    }

    /// Constructor-only diagnostic selection, before any runtime owner is shared.
    pub fn with_segment_binding_oracle(
        mut self,
        mode: ferrum_runtime::SegmentBindingOracleMode,
    ) -> Self {
        self.segment_binding_oracle = mode;
        self
    }

    /// Successfully compared node encodings, not submissions or GPU completions.
    pub fn segment_binding_oracle_audited_nodes(&self) -> u64 {
        self.segment_binding_oracle_audited_nodes
            .load(Ordering::Relaxed)
    }

    /// Explicit diagnostic selection; ordinary construction remains Legacy.
    pub fn with_segment_binding_owner_view_mode(
        mut self,
        mode: ferrum_runtime::SegmentBindingOwnerViewMode,
    ) -> Self {
        self.segment_binding_owner_view_mode = mode;
        self
    }

    /// Successful indexed host encodes, not submissions or GPU completions.
    pub fn segment_binding_indexed_encodes(&self) -> u64 {
        self.segment_binding_indexed_encodes.load(Ordering::Relaxed)
    }

    /// Successful physical-table host encodes, not submissions or GPU completions.
    pub fn physical_segment_binding_encodes(&self) -> u64 {
        self.physical_segment_binding_encodes
            .load(Ordering::Relaxed)
    }

    pub fn resident_decode_program_encodes(&self) -> u64 {
        self.resident_decode_program_encodes.load(Ordering::Relaxed)
    }

    /// Successful host append refreshes, not submissions or GPU completions.
    pub fn resident_decode_program_refreshes(&self) -> u64 {
        self.resident_decode_program_refreshes
            .load(Ordering::Relaxed)
    }

    pub fn sequence_physical_binding_tables_compiled(&self) -> u64 {
        self.sequence_physical_binding_tables_compiled
            .load(Ordering::Relaxed)
    }

    /// Constructor-only selection for canonical packed decode preparation.
    pub fn with_packed_decode_prepare_gate(mut self, enabled: bool) -> Self {
        self.packed_decode_prepare_gate = enabled;
        self
    }

    pub(in super::super) fn packed_decode_prepare_gate_enabled(&self) -> bool {
        self.packed_decode_prepare_gate
    }

    /// Constructor-only selection, before providers and replay identities are built.
    pub fn with_causal_decode_attention_grouping(
        mut self,
        grouping: ferrum_types::CausalDecodeAttentionGrouping,
    ) -> Self {
        self.causal_decode_attention_grouping = grouping;
        self
    }

    pub(in super::super) fn causal_decode_attention_grouping(
        &self,
    ) -> ferrum_types::CausalDecodeAttentionGrouping {
        self.causal_decode_attention_grouping
    }

    /// Stable execution ceiling selected before providers and replay identities are built.
    pub fn with_execution_context_limit(mut self, limit: Option<usize>) -> Self {
        self.execution_context_limit = limit;
        self
    }

    pub fn execution_context_limit(&self) -> Option<usize> {
        self.execution_context_limit
    }

    pub fn with_q4_mmvq_weight_decode(mut self, mode: ferrum_types::Q4MmvqWeightDecode) -> Self {
        self.q4_mmvq_weight_decode = mode;
        self
    }

    /// Requested weight-decode policy; Auto is resolved by each prepared plan.
    pub fn q4_mmvq_weight_decode(&self) -> ferrum_types::Q4MmvqWeightDecode {
        self.q4_mmvq_weight_decode
    }

    /// Successful host enqueues under the explicit CompareReference diagnostic,
    /// including capture. Disabled product execution does not update this counter.
    /// Hot graph replay does not call the adapter and does not advance this
    /// diagnostic counter; this is not a count of hardware kernel executions.
    pub fn q4_shared_weight_decode_encodes(&self) -> u64 {
        self.q4_shared_weight_decode_encodes.load(Ordering::Relaxed)
    }

    pub(in super::super) fn q4_shared_weight_decode_counter(&self) -> Option<Arc<AtomicU64>> {
        (self.segment_binding_oracle == ferrum_runtime::SegmentBindingOracleMode::CompareReference)
            .then(|| self.q4_shared_weight_decode_encodes.clone())
    }

    pub fn with_q5_mmvq_weight_decode(mut self, mode: ferrum_types::Q5MmvqWeightDecode) -> Self {
        self.q5_mmvq_weight_decode = mode;
        self
    }

    pub fn with_q8_projection_weight_preparation(
        mut self,
        mode: ferrum_types::Q8ProjectionWeightPreparation,
    ) -> Self {
        // Auto needs whole-plan capacity selection, which belongs to product
        // startup. A standalone runtime has only the conservative layout.
        self.q8_projection_weight_preparation = match mode {
            ferrum_types::Q8ProjectionWeightPreparation::Auto => {
                ferrum_types::Q8ProjectionWeightPreparation::Compressed
            }
            explicit => explicit,
        };
        self
    }

    /// Concrete immutable storage mode used by provider layout/fingerprints.
    pub fn q8_projection_weight_preparation(&self) -> ferrum_types::Q8ProjectionWeightPreparation {
        self.q8_projection_weight_preparation
    }

    pub fn with_causal_decode_kv_reuse(mut self, mode: ferrum_types::CausalDecodeKvReuse) -> Self {
        self.causal_decode_kv_reuse = mode;
        self
    }

    pub fn causal_decode_kv_reuse(&self) -> ferrum_types::CausalDecodeKvReuse {
        self.causal_decode_kv_reuse
    }

    /// Requested weight-decode policy; Auto is resolved by each prepared plan.
    pub fn q5_mmvq_weight_decode(&self) -> ferrum_types::Q5MmvqWeightDecode {
        self.q5_mmvq_weight_decode
    }

    /// Successful host enqueues under the explicit CompareReference diagnostic,
    /// including capture. Disabled product execution does not update this counter.
    /// Hot graph replay does not call the adapter and does not advance this
    /// diagnostic counter; this is not a count of hardware kernel executions.
    pub fn q5_shared_weight_decode_encodes(&self) -> u64 {
        self.q5_shared_weight_decode_encodes.load(Ordering::Relaxed)
    }

    pub(in super::super) fn q5_shared_weight_decode_counter(&self) -> Option<Arc<AtomicU64>> {
        (self.segment_binding_oracle == ferrum_runtime::SegmentBindingOracleMode::CompareReference)
            .then(|| self.q5_shared_weight_decode_encodes.clone())
    }

    pub(in super::super) fn program_binding_upload_strategy(&self) -> ProgramBindingUploadStrategy {
        self.program_binding_upload_strategy
    }

    pub(in super::super) fn context(&self) -> &Arc<CudaContext> {
        &self.context
    }

    /// Distinguishes independently admitted runtimes even on the same GPU.
    pub(in super::super) const fn instance_identity(&self) -> u64 {
        self.runtime_instance
    }
}
