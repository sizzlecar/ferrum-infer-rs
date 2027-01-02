use super::*;
use ferrum_runtime::CanonicalRational;

#[test]
fn explicit_dense_causal_projection_validates_all_carriers_without_marlin_workspace() {
    use ferrum_runtime::{
        AliasPolicy, BufferUsage, PhysicalStorageLayout, PhysicalWeightComponentBinding,
        PhysicalWeightLayout, PhysicalWeightPadding, ProgramValueId, ResolvedStorageComponent,
        ResolvedTensorSpec, ResolvedValueStorage, ResolvedWeightBinding, ResourceId, TensorAccess,
        WeightComponentRole, WeightComponentSpec, WeightEncoding, WeightId, WeightLayoutId,
        WeightSchema, WeightTensorSpec,
    };
    let value = |ordinal: u32, dtype: ElementType, stored: bool| {
        let component = WeightId::new(format!("component.causal.projection.{ordinal}")).unwrap();
        let weight = WeightId::new(format!("weight.causal.projection.{ordinal}")).unwrap();
        let schema = WeightSchema {
            format_id: WeightFormatId::new(DENSE_SAFETENSORS_FORMAT_ID).unwrap(),
            layout_id: WeightLayoutId::new("layout.causal.dense-test").unwrap(),
            version: ContractVersion::new(1, 0),
            components: vec![WeightComponentSpec {
                id: component.clone(),
                role: WeightComponentRole::Values,
                external_names: vec![format!("projection.{ordinal}")],
                dimensions: if stored { vec![1, 2, 2] } else { vec![2, 2] },
                encoding: WeightEncoding::Dense {
                    element_type: dtype,
                },
                required: true,
            }],
            tensors: vec![WeightTensorSpec {
                id: weight.clone(),
                dimensions: vec![2, 2],
                logical_element_type: dtype,
                physical_layout: if stored {
                    PhysicalWeightLayout::Stored {
                        component: PhysicalWeightComponentBinding {
                            component_id: component.clone(),
                            storage: PhysicalStorageLayout::Strided {
                                strides_in_elements: vec![2, 1],
                                padding: PhysicalWeightPadding::Exact,
                            },
                        },
                    }
                } else {
                    PhysicalWeightLayout::Dense {
                        component_id: component.clone(),
                    }
                },
                required: true,
            }],
        };
        let resolved = ResolvedWeightBinding::from_schema(&schema, &weight).unwrap();
        let physical = &resolved.components()[0];
        let storage = ResolvedStorageComponent::new(
            Some(component),
            ResourceId::new(format!("resource.causal.projection.{ordinal}")).unwrap(),
            0,
            physical.physical_bytes().unwrap(),
            dtype,
        )
        .unwrap();
        ResolvedValueBinding::new(
            ProgramValueId::new(format!("value.causal.projection.{ordinal}")).unwrap(),
            ResolvedValueRole::Input,
            ordinal,
            ResolvedTensorSpec::new(vec![2, 2], dtype, ResolvedTensorLayout::Contiguous).unwrap(),
            TensorAccess::Read,
            AliasPolicy::NoAlias,
            BufferUsage::Weights,
            Some(resolved),
            ResolvedValueStorage::composite(vec![storage]).unwrap(),
        )
        .unwrap()
    };
    for stored in [false, true] {
        // Logical port identity, not vector order, selects Q/K/V/O.
        let mut values = (2..=5)
            .rev()
            .map(|ordinal| value(ordinal, ElementType::F16, stored))
            .collect::<Vec<_>>();
        let projection = CausalProjection::from_values(
            &values,
            [2, 3, 4, 5],
            ProjectionWeightSupport::DenseF16,
            #[cfg(feature = "vllm-marlin")]
            None,
        )
        .unwrap();
        assert!(matches!(projection, CausalProjection::F16));
        assert_eq!(projection.workspace_reservation_bytes().unwrap(), 0);
        assert_eq!(projection.transform_bytes_per_token(), 0);
        for index in 0..values.len() {
            let ordinal = values[index].ordinal();
            values[index] = value(ordinal, ElementType::F32, stored);
            assert!(CausalProjection::from_values(
                &values,
                [2, 3, 4, 5],
                ProjectionWeightSupport::DenseF16,
                #[cfg(feature = "vllm-marlin")]
                None
            )
            .is_err());
            values[index] = value(ordinal, ElementType::F16, stored);
        }
        values.pop();
        assert!(CausalProjection::from_values(
            &values,
            [2, 3, 4, 5],
            ProjectionWeightSupport::DenseF16,
            #[cfg(feature = "vllm-marlin")]
            None
        )
        .is_err());
    }
}

#[cfg(feature = "cuda-indexed-causal-attention")]
#[test]
fn fixed_capacity_topology_reuses_only_qualified_decode_geometry() {
    let shape = goal_shape(24, 4, 256, 2_048);
    let make = |lengths: &[u64]| {
        let rows = lengths
            .iter()
            .map(|&sequence_tokens| CausalAttentionTopologyRow {
                active_tokens: 1,
                sequence_tokens,
            })
            .collect::<Vec<_>>();
        reusable_fixed_attention_topology_from_rows(
            AttentionExecutionPolicy::NativeAdaptive,
            shape,
            &rows,
        )
        .unwrap()
    };
    assert_eq!(make(&[129, 512, 257]), make(&[513, 1_025, 2_048]));
    assert_eq!(make(&[513, 512, 1_025]), make(&[1_025, 513, 512]));
    assert_ne!(make(&[129, 512, 257]), make(&[129, 512, 257, 513]));
    let singleton = make(&[1]);
    assert!(singleton.is_some());
    for length in [511, 512, 513, 1_024, 1_025, 2_048] {
        assert_eq!(singleton, make(&[length]));
    }
    assert!(make(&[]).is_none());
    let prefill = [CausalAttentionTopologyRow {
        active_tokens: 2,
        sequence_tokens: 64,
    }; 2];
    assert!(reusable_fixed_attention_topology_from_rows(
        AttentionExecutionPolicy::NativeAdaptive,
        shape,
        &prefill
    )
    .unwrap()
    .is_none());
    let decode = [CausalAttentionTopologyRow {
        active_tokens: 1,
        sequence_tokens: 64,
    }; 2];
    assert!(reusable_fixed_attention_topology_from_rows(
        AttentionExecutionPolicy::Portable,
        shape,
        &decode
    )
    .unwrap()
    .is_none());
}

#[cfg(feature = "cuda-indexed-causal-attention")]
#[test]
fn fixed_capacity_topology_retains_capacity_and_invalid_frontier_bounds() {
    let rows = [CausalAttentionTopologyRow {
        active_tokens: 1,
        sequence_tokens: 64,
    }; 2];
    let make = |context| {
        reusable_fixed_attention_topology_from_rows(
            AttentionExecutionPolicy::NativeAdaptive,
            goal_shape(24, 4, 256, context),
            &rows,
        )
        .unwrap()
    };
    assert_ne!(make(512), make(2_048));
    assert_ne!(make(2_048), make(4_096));
    let invalid = [CausalAttentionTopologyRow {
        active_tokens: 1,
        sequence_tokens: 0,
    }; 2];
    assert!(reusable_fixed_attention_topology_from_rows(
        AttentionExecutionPolicy::NativeAdaptive,
        goal_shape(24, 4, 256, 2_048),
        &invalid
    )
    .is_err());
    let invalid = [CausalAttentionTopologyRow {
        active_tokens: 1,
        sequence_tokens: 2_049,
    }; 2];
    assert!(reusable_fixed_attention_topology_from_rows(
        AttentionExecutionPolicy::NativeAdaptive,
        goal_shape(24, 4, 256, 2_048),
        &invalid
    )
    .is_err());
}

pub(super) fn attributes(output_gate: bool) -> BTreeMap<AttributeId, SemanticValue> {
    BTreeMap::from([
        (
            AttributeId::new("hidden_size").unwrap(),
            SemanticValue::Unsigned(2048),
        ),
        (
            AttributeId::new("query_heads").unwrap(),
            SemanticValue::Unsigned(16),
        ),
        (
            AttributeId::new("key_value_heads").unwrap(),
            SemanticValue::Unsigned(2),
        ),
        (
            AttributeId::new("head_dim").unwrap(),
            SemanticValue::Unsigned(128),
        ),
        (
            AttributeId::new("query_features").unwrap(),
            SemanticValue::Unsigned(2048),
        ),
        (
            AttributeId::new("query_projection_features").unwrap(),
            SemanticValue::Unsigned(if output_gate { 4096 } else { 2048 }),
        ),
        (
            AttributeId::new("kv_features").unwrap(),
            SemanticValue::Unsigned(256),
        ),
        (
            AttributeId::new("rope_dim").unwrap(),
            SemanticValue::Unsigned(64),
        ),
        (
            AttributeId::new("maximum_context_tokens").unwrap(),
            SemanticValue::Unsigned(4096),
        ),
        (
            AttributeId::new("epsilon").unwrap(),
            SemanticValue::Rational(CanonicalRational::new(1, 1_000_000).unwrap()),
        ),
        (
            AttributeId::new("rope_theta").unwrap(),
            SemanticValue::Rational(CanonicalRational::new(10_000, 1).unwrap()),
        ),
        (
            AttributeId::new("rope_interleaved").unwrap(),
            SemanticValue::Bool(false),
        ),
        (
            AttributeId::new("output_gate").unwrap(),
            SemanticValue::Bool(output_gate),
        ),
        (
            AttributeId::new("causal").unwrap(),
            SemanticValue::Bool(true),
        ),
        (
            AttributeId::new("layer_index").unwrap(),
            SemanticValue::Unsigned(0),
        ),
    ])
}

pub(super) fn gemma4_attributes(full_attention: bool) -> BTreeMap<AttributeId, SemanticValue> {
    let (key_value_heads, head_dim, rope_dim, rope_denominator, rope_theta, window, k_eq_v) =
        if full_attention {
            (1, 512, 128, 512, 1_000_000, 0, true)
        } else {
            (8, 256, 256, 256, 10_000, 1_024, false)
        };
    let query_heads = 16;
    BTreeMap::from([
        (
            AttributeId::new("hidden_size").unwrap(),
            SemanticValue::Unsigned(3_840),
        ),
        (
            AttributeId::new("query_heads").unwrap(),
            SemanticValue::Unsigned(query_heads),
        ),
        (
            AttributeId::new("key_value_heads").unwrap(),
            SemanticValue::Unsigned(key_value_heads),
        ),
        (
            AttributeId::new("head_dim").unwrap(),
            SemanticValue::Unsigned(head_dim),
        ),
        (
            AttributeId::new("query_features").unwrap(),
            SemanticValue::Unsigned(query_heads * head_dim),
        ),
        (
            AttributeId::new("query_projection_features").unwrap(),
            SemanticValue::Unsigned(query_heads * head_dim),
        ),
        (
            AttributeId::new("kv_features").unwrap(),
            SemanticValue::Unsigned(key_value_heads * head_dim),
        ),
        (
            AttributeId::new("rope_dim").unwrap(),
            SemanticValue::Unsigned(rope_dim),
        ),
        (
            AttributeId::new("rope_frequency_denominator").unwrap(),
            SemanticValue::Unsigned(rope_denominator),
        ),
        (
            AttributeId::new("maximum_context_tokens").unwrap(),
            SemanticValue::Unsigned(262_144),
        ),
        (
            AttributeId::new("epsilon").unwrap(),
            SemanticValue::Rational(CanonicalRational::new(1, 1_000_000).unwrap()),
        ),
        (
            AttributeId::new("rope_theta").unwrap(),
            SemanticValue::Rational(CanonicalRational::new(rope_theta, 1).unwrap()),
        ),
        (
            AttributeId::new("attention_scale").unwrap(),
            SemanticValue::Rational(CanonicalRational::new(1, 1).unwrap()),
        ),
        (
            AttributeId::new("sliding_window_tokens").unwrap(),
            SemanticValue::Unsigned(window),
        ),
        (
            AttributeId::new("rope_interleaved").unwrap(),
            SemanticValue::Bool(false),
        ),
        (
            AttributeId::new("value_rms_norm").unwrap(),
            SemanticValue::Bool(true),
        ),
        (
            AttributeId::new("attention_k_eq_v").unwrap(),
            SemanticValue::Bool(k_eq_v),
        ),
        (
            AttributeId::new("causal").unwrap(),
            SemanticValue::Bool(true),
        ),
        (
            AttributeId::new("layer_index").unwrap(),
            SemanticValue::Unsigned(0),
        ),
    ])
}

pub(super) fn goal_shape(
    query_heads: u64,
    key_value_heads: u64,
    head_dim: u64,
    maximum_context_tokens: u64,
) -> CausalAttentionShape {
    let query_features = query_heads * head_dim;
    let kv_features = key_value_heads * head_dim;
    CausalAttentionShape {
        int8_kv: false,
        hidden_size: query_features,
        query_heads,
        key_value_heads,
        head_dim,
        query_features,
        query_projection_features: query_features,
        kv_features,
        rope_dim: head_dim,
        rope_frequency_denominator: head_dim,
        rope_pair_offset: head_dim / 2,
        maximum_context_tokens,
        epsilon: 1e-6,
        rope_theta: 10_000.0,
        attention_scale: 1.0_f32 / (head_dim as f32).sqrt(),
        sliding_window_tokens: 0,
        rope_interleaved: false,
        output_gate: false,
        value_rms_norm: false,
        attention_k_eq_v: false,
        post_attention_norm: false,
        qsa: false,
        qsa_prefill: false,
        group_mask: None,
        mxfp8: false,
    }
}

fn select_native_path(
    shape: CausalAttentionShape,
    active_tokens: u64,
    sequence_tokens: u64,
) -> Result<CausalAttentionKernelPath, String> {
    CausalAttentionKernelPath::select(
        AttentionExecutionPolicy::NativeAdaptive,
        shape,
        active_tokens,
        sequence_tokens,
    )
}

#[cfg(feature = "vllm-marlin")]
fn quantization_formats(ids: &[&str]) -> BTreeSet<QuantizationFormatId> {
    ids.iter()
        .map(|id| QuantizationFormatId::new(*id).unwrap())
        .collect()
}

#[cfg(feature = "vllm-marlin")]
#[test]
fn causal_projection_weight_abi_is_exact_and_rejects_source_fp8() {
    assert_eq!(
        causal_projection_weight_abi(&BTreeSet::new()).unwrap(),
        CausalProjectionWeightAbi::F16
    );
    for (format, expected) in [
        (
            MARLIN_FP8_QUANTIZATION_FORMAT_ID,
            CausalProjectionWeightAbi::MarlinFp8,
        ),
        (
            MARLIN_FP8_GROUP128_QUANTIZATION_FORMAT_ID,
            CausalProjectionWeightAbi::MarlinFp8,
        ),
        (
            GPTQ_MARLIN_QUANTIZATION_FORMAT_ID,
            CausalProjectionWeightAbi::GptqMarlinInt4,
        ),
        (
            COMPRESSED_TENSORS_MARLIN_QUANTIZATION_FORMAT_ID,
            CausalProjectionWeightAbi::CompressedTensorsMarlinInt4,
        ),
        (
            COMPRESSED_TENSORS_MARLIN_SYMMETRIC_QUANTIZATION_FORMAT_ID,
            CausalProjectionWeightAbi::CompressedTensorsMarlinSymmetricInt4,
        ),
    ] {
        assert_eq!(
            causal_projection_weight_abi(&quantization_formats(&[format])).unwrap(),
            expected
        );
    }

    let source_fp8 =
        quantization_formats(&["quantization.safetensors.fp8-e4m3-block-grid-inverse-scale"]);
    let error = causal_projection_weight_abi(&source_fp8).unwrap_err();
    assert!(error.contains("is not admitted"), "{error}");

    let multiple = quantization_formats(&[
        MARLIN_FP8_QUANTIZATION_FORMAT_ID,
        GPTQ_MARLIN_QUANTIZATION_FORMAT_ID,
    ]);
    let error = causal_projection_weight_abi(&multiple).unwrap_err();
    assert!(error.contains("more than one"), "{error}");
}

#[cfg(feature = "vllm-marlin")]
#[test]
fn causal_projection_abi_rejects_fp8_int4_mixing() {
    assert_eq!(
        causal_projection_abi([CausalProjectionWeightAbi::F16; 4]).unwrap(),
        CausalProjectionAbi::F16
    );
    assert_eq!(
        causal_projection_abi([
            CausalProjectionWeightAbi::MarlinFp8,
            CausalProjectionWeightAbi::F16,
            CausalProjectionWeightAbi::MarlinFp8,
            CausalProjectionWeightAbi::F16,
        ])
        .unwrap(),
        CausalProjectionAbi::MarlinFp8
    );
    assert_eq!(
        causal_projection_abi([
            CausalProjectionWeightAbi::GptqMarlinInt4,
            CausalProjectionWeightAbi::CompressedTensorsMarlinSymmetricInt4,
            CausalProjectionWeightAbi::F16,
            CausalProjectionWeightAbi::F16,
        ])
        .unwrap(),
        CausalProjectionAbi::MarlinInt4
    );
    let error = causal_projection_abi([
        CausalProjectionWeightAbi::MarlinFp8,
        CausalProjectionWeightAbi::GptqMarlinInt4,
    ])
    .unwrap_err();
    assert!(error.contains("cannot mix FP8 and INT4"), "{error}");
}

#[cfg(feature = "vllm-marlin")]
#[test]
fn causal_marlin_replay_identity_distinguishes_all_weight_abis() {
    let fp8 = marlin_projection_replay_tag(MarlinF16WeightType::E4M3Fn);
    let compressed_tensors = marlin_projection_replay_tag(MarlinF16WeightType::U4);
    let gptq = marlin_projection_replay_tag(MarlinF16WeightType::U4B8);
    assert_eq!(fp8, "marlin-fp8-e4m3fn");
    assert_eq!(compressed_tensors, "compressed-tensors-marlin-u4-zp");
    assert_eq!(gptq, "gptq-marlin-u4b8");
    assert_ne!(fp8, compressed_tensors);
    assert_ne!(fp8, gptq);
    assert_ne!(compressed_tensors, gptq);
}

#[cfg(feature = "vllm-marlin")]
#[test]
fn causal_marlin_replay_identity_includes_fp8_group_size() {
    let weight = |group_size| SharedProjectionWeight::Marlin {
        packed_region: 0,
        scales_region: 1,
        zero_points_region: None,
        group_size,
        weight_type: MarlinF16WeightType::E4M3Fn,
    };
    let channelwise = weight(-1)
        .bind_replay_abi(CudaCommandReplayKeyBuilder::new("test", "causal"))
        .finish();
    let group128 = weight(128)
        .bind_replay_abi(CudaCommandReplayKeyBuilder::new("test", "causal"))
        .finish();
    assert_ne!(channelwise, group128);
}

#[test]
fn scratch_estimator_and_layout_are_identical() {
    let shape = CausalAttentionShape::from_attributes(&attributes(true)).unwrap();
    let layout = ScratchLayout::new(
        shape,
        17,
        CausalProjection::F16,
        AttentionExecutionPolicy::NativeAdaptive,
    )
    .unwrap();
    let bindings = BindingLayout::new(shape, 3).unwrap();
    assert_eq!(
        layout.required_bytes,
        17 * shape.scratch_bytes_per_token().unwrap() + shape.vllm_scratch_bytes().unwrap()
    );
    assert_eq!(
        bindings.required_bytes,
        3 * shape.binding_slot_bytes().unwrap()
    );
    assert_eq!(bindings.binding_offset(0).unwrap(), 0);
    assert_eq!(
        bindings.binding_offset(2).unwrap(),
        2 * shape.binding_slot_bytes().unwrap()
    );
    assert_eq!(shape.maximum_pages().unwrap(), 64);
    let transformed = ScratchLayout::new(
        shape,
        17,
        CausalProjection::Native {
            transform_bytes_per_token: 1024 * 4,
        },
        AttentionExecutionPolicy::NativeAdaptive,
    )
    .unwrap();
    assert_eq!(
        transformed.required_bytes,
        layout.required_bytes + 17 * 1024 * 4
    );
    assert!(transformed.transform_workspace.is_some());
}

#[test]
fn mxfp8_attention_workspace_covers_padded_scale_tiles_for_each_projection() {
    let shape = CausalAttentionShape::from_attributes(&attributes(true)).unwrap();
    let projection = CausalProjection::Mxfp8 {
        compact: [true; 4],
        max_width: 4096,
    };
    for rows in [1u64, 127, 128, 129] {
        let layout = ScratchLayout::new(
            shape,
            rows,
            projection,
            AttentionExecutionPolicy::NativeAdaptive,
        )
        .unwrap();
        for width in [2048u64, 4096] {
            let [data, scales] = layout.mxfp8_pointers(0, rows as i32, width as i32).unwrap();
            assert_eq!(scales - data, rows * width);
            assert!(scales + rows.div_ceil(128) * 128 * (width / 32) <= layout.normalized);
        }
    }
}

#[cfg(feature = "vllm-marlin")]
#[test]
fn l40s_marlin_workspace_keeps_causal_scratch_estimator_and_layout_identical() {
    let shape = CausalAttentionShape::from_attributes(&attributes(true)).unwrap();
    let runtime = MarlinProjectionRuntime {
        multiprocessor_count: 142,
        device_ordinal: 0,
    };
    let raw_workspace_bytes = runtime.workspace_bytes().unwrap();
    assert_eq!(raw_workspace_bytes, 568);
    let reserved_workspace_bytes = aligned_bytes(raw_workspace_bytes, 1).unwrap();
    assert_eq!(reserved_workspace_bytes, 576);

    let projection = CausalProjection::MarlinFp8 { runtime };
    assert_eq!(
        projection.workspace_reservation_bytes().unwrap(),
        reserved_workspace_bytes
    );
    let total_tokens = 1;
    let layout = ScratchLayout::new(
        shape,
        total_tokens,
        projection,
        AttentionExecutionPolicy::Portable,
    )
    .unwrap();
    let expected =
        reserved_workspace_bytes + shape.scratch_bytes_per_token().unwrap() * total_tokens;
    assert_eq!(layout.required_bytes, expected);
}

#[test]
fn portable_policy_omits_native_partition_scratch() {
    let shape = CausalAttentionShape::from_attributes(&attributes(true)).unwrap();
    let portable = ScratchLayout::new(
        shape,
        17,
        CausalProjection::F16,
        AttentionExecutionPolicy::Portable,
    )
    .unwrap();
    let native = ScratchLayout::new(
        shape,
        17,
        CausalProjection::F16,
        AttentionExecutionPolicy::NativeAdaptive,
    )
    .unwrap();
    assert!(portable.vllm.is_none());
    assert_eq!(
        portable.required_bytes,
        17 * shape.scratch_bytes_per_token().unwrap()
    );
    assert_eq!(
        native.required_bytes - portable.required_bytes,
        shape.vllm_scratch_bytes().unwrap()
    );
}

#[test]
fn chunked_prefill_state_tracks_the_source_frontier() {
    let shape = CausalAttentionShape::from_attributes(&attributes(true)).unwrap();
    let chunk_state = shape.physical_state_bytes(3).unwrap();
    let full_prompt_state = shape.physical_state_bytes(128).unwrap();

    assert_ne!(chunk_state, full_prompt_state);
    assert_eq!(
        shape
            .physical_state_bytes_for_source_frontier(3, 128)
            .unwrap(),
        chunk_state
    );
    assert!(shape
        .physical_state_bytes_for_source_frontier(129, 128)
        .is_err());
}

#[test]
fn fixed_execution_capacity_shape_uses_stable_limit_and_preserves_model_semantics() {
    let model = CausalAttentionShape::from_attributes(&attributes(true)).unwrap();
    let bounded = model
        .with_execution_context_limit(
            CausalDecodeAttentionGrouping::FixedExecutionCapacity,
            Some(2_048),
        )
        .unwrap();
    assert_eq!(
        bounded.maximum_context_tokens,
        model.maximum_context_tokens.min(2_048)
    );
    assert_eq!(bounded.rope_theta, model.rope_theta);
    for grouping in [
        CausalDecodeAttentionGrouping::Contiguous,
        CausalDecodeAttentionGrouping::Indexed,
        CausalDecodeAttentionGrouping::FixedCapacity,
    ] {
        assert_eq!(
            model
                .with_execution_context_limit(grouping, Some(0))
                .unwrap(),
            model
        );
        assert_eq!(
            model
                .with_execution_context_limit(grouping, Some(512))
                .unwrap(),
            model
        );
    }
    assert_eq!(
        model
            .with_execution_context_limit(
                CausalDecodeAttentionGrouping::FixedExecutionCapacity,
                None,
            )
            .unwrap(),
        model
    );
    assert_eq!(
        model
            .with_execution_context_limit(
                CausalDecodeAttentionGrouping::FixedExecutionCapacity,
                Some(usize::MAX),
            )
            .unwrap(),
        model
    );
    assert!(model
        .with_execution_context_limit(
            CausalDecodeAttentionGrouping::FixedExecutionCapacity,
            Some(0),
        )
        .is_err());
    let local = CausalAttentionShape::from_attributes_for_execution(
        &gemma4_attributes(false),
        CausalAttentionSemantics::Gemma4,
        CausalDecodeAttentionGrouping::FixedExecutionCapacity,
        Some(512),
        false,
    )
    .unwrap();
    assert_eq!(local.maximum_context_tokens, 512);
    assert_eq!(local.sliding_window_tokens, 1_024);
    let mut malformed = gemma4_attributes(false);
    malformed.insert(
        AttributeId::new("maximum_context_tokens").unwrap(),
        SemanticValue::Unsigned(512),
    );
    assert!(CausalAttentionShape::from_attributes_for_execution(
        &malformed,
        CausalAttentionSemantics::Gemma4,
        CausalDecodeAttentionGrouping::FixedExecutionCapacity,
        Some(256),
        false,
    )
    .is_err());
}

#[test]
fn fixed_execution_capacity_layout_and_topology_share_the_execution_ceiling() {
    let model = goal_shape(24, 4, 256, 262_144);
    let bounded = model
        .with_execution_context_limit(
            CausalDecodeAttentionGrouping::FixedExecutionCapacity,
            Some(2_048),
        )
        .unwrap();
    let long = model
        .with_execution_context_limit(
            CausalDecodeAttentionGrouping::FixedExecutionCapacity,
            Some(4_096),
        )
        .unwrap();
    let binding = BindingLayout::new(bounded, 32).unwrap();
    assert!(binding.required_bytes < BindingLayout::new(model, 32).unwrap().required_bytes);
    assert_eq!(
        bounded.maximum_pages().unwrap(),
        bounded.physical_state_bytes(2_048).unwrap() / VNEXT_KV_PAGE_BYTES
    );
    assert!(CausalAttentionReplayEnvelope::new(
        bounded,
        CausalAttentionKernelPath::VllmAddressedDecodeV2,
        2_049,
    )
    .is_err());
    assert!(CausalAttentionReplayEnvelope::new(
        long,
        CausalAttentionKernelPath::VllmAddressedDecodeV2,
        2_049,
    )
    .is_ok());
    assert!(bounded.vllm_scratch_bytes().unwrap() < long.vllm_scratch_bytes().unwrap());
    #[cfg(feature = "vllm-paged-attn-v2")]
    {
        let topology = |shape, sequence| {
            reusable_fixed_attention_topology_from_rows(
                AttentionExecutionPolicy::NativeAdaptive,
                shape,
                &[CausalAttentionTopologyRow {
                    active_tokens: 1,
                    sequence_tokens: sequence,
                }; 32],
            )
            .unwrap()
            .unwrap()
        };
        let first = topology(bounded, 511);
        for frontier in [512, 513, 2_047, 2_048] {
            assert_eq!(first, topology(bounded, frontier));
        }
        assert_ne!(first, topology(long, 513));
        assert!(reusable_fixed_attention_topology_from_rows(
            AttentionExecutionPolicy::NativeAdaptive,
            bounded,
            &[CausalAttentionTopologyRow {
                active_tokens: 1,
                sequence_tokens: 2_049
            }; 32],
        )
        .is_err());
        assert!(topology(long, 4_096) != first);
    }
    assert_ne!(
        execution_context_identity(Some(2_048)),
        execution_context_identity(Some(4_096))
    );
    assert_ne!(
        execution_context_identity(None),
        execution_context_identity(Some(2_048))
    );
}

#[test]
fn output_gate_changes_the_typed_query_projection_width() {
    let gated = CausalAttentionShape::from_attributes(&attributes(true)).unwrap();
    let plain = CausalAttentionShape::from_attributes(&attributes(false)).unwrap();
    assert_eq!(
        gated.query_projection_features,
        2 * plain.query_projection_features
    );
    let mut invalid = attributes(true);
    invalid.insert(
        AttributeId::new("query_projection_features").unwrap(),
        SemanticValue::Unsigned(2048),
    );
    assert!(CausalAttentionShape::from_attributes(&invalid).is_err());
}

#[test]
fn packed_dispatch_count_keeps_only_sequence_local_work_per_participant() {
    let v1 = CausalAttentionKernelPath::VllmAddressedDecodeV1;
    let v2 = CausalAttentionKernelPath::VllmAddressedDecodeV2;
    let token_fallback = CausalAttentionKernelPath::TokenMajorFallback;
    let addressed_fallback = CausalAttentionKernelPath::VllmAddressedFallback;

    assert_eq!(physical_dispatch_count([v1], false, false, false, None), 8);
    assert_eq!(
        physical_dispatch_count([v1; 4], false, false, false, None),
        32
    );
    assert_eq!(
        physical_dispatch_count([v1; 4], false, false, true, None),
        12
    );
    assert_eq!(
        physical_dispatch_count([v2; 4], true, false, false, None),
        40
    );
    assert_eq!(
        physical_dispatch_count([v2; 4], true, false, true, None),
        17
    );
    assert_eq!(
        physical_dispatch_count([v1; 32], true, false, true, None),
        72
    );
    assert_eq!(
        physical_dispatch_count([v2; 32], true, false, true, None),
        73
    );
    assert_eq!(physical_dispatch_count([v1], false, true, false, None), 9);
    assert_eq!(
        physical_dispatch_count([v1; 4], false, true, true, None),
        13
    );
    assert_eq!(
        physical_dispatch_count([token_fallback; 4], false, false, false, None),
        32
    );
    assert_eq!(
        physical_dispatch_count([token_fallback; 4], false, false, true, None),
        8
    );
    assert_eq!(
        physical_dispatch_count([token_fallback; 32], false, true, true, None),
        9
    );
    assert_eq!(
        physical_dispatch_count([addressed_fallback; 32], true, false, true, None),
        40
    );
    assert_eq!(
        physical_dispatch_count(
            [token_fallback, addressed_fallback],
            false,
            false,
            true,
            None
        ),
        10
    );
}

#[test]
fn packed_fallback_launch_requires_one_shared_fallback_path() {
    let layout = BindingLayout {
        required_bytes: 1_024,
        slot_bytes: 256,
    };
    let launch = |path, tokens| CausalAttentionLaunch {
        input_region: 0,
        output_region: 1,
        binding_offset: 0,
        packed_token_start: 0,
        packed_query_raw: 0,
        packed_key_raw: 0,
        packed_value_raw: 0,
        packed_query: 0,
        packed_context: 0,
        tokens,
        tokens_i32: tokens as i32,
        sequence_tokens: tokens,
        sequence_tokens_i32: tokens as i32,
        table_entries_i32: 1,
        replay_topology: CausalAttentionReplayTopology::PartitionStable(
            CausalAttentionReplayEnvelope {
                sequence_capacity_tokens: tokens,
                table_capacity_entries: 1,
            },
        ),
        path,
        rotary: None,
        group_mask: None,
    };

    let packed = packed_fallback_launch(
        &[
            launch(CausalAttentionKernelPath::TokenMajorFallback, 1),
            launch(CausalAttentionKernelPath::TokenMajorFallback, 4),
        ],
        layout,
    )
    .unwrap()
    .unwrap();
    assert_eq!(packed.token_grid, 4);
    assert_eq!(packed.packed_token_grid, 5);
    assert_eq!(packed.participant_grid, 2);
    assert_eq!(packed.participant_count_i32, 2);
    assert_eq!(packed.binding_slot_bytes, 256);
    assert_eq!(packed.path, CausalAttentionKernelPath::TokenMajorFallback);

    let local = CausalAttentionShape::from_attributes_for(
        &gemma4_attributes(false),
        CausalAttentionSemantics::Gemma4,
    )
    .unwrap()
    .cuda_shape()
    .unwrap();
    let global = CausalAttentionShape::from_attributes_for(
        &gemma4_attributes(true),
        CausalAttentionSemantics::Gemma4,
    )
    .unwrap()
    .cuda_shape()
    .unwrap();
    assert_eq!(grouped_fallback_block_threads(local), Some(64));
    assert_eq!(grouped_fallback_block_threads(global), Some(512));

    assert!(packed_fallback_launch(
        &[
            launch(CausalAttentionKernelPath::TokenMajorFallback, 1),
            launch(CausalAttentionKernelPath::VllmAddressedFallback, 1),
        ],
        layout,
    )
    .unwrap()
    .is_none());
    assert!(packed_fallback_launch(
        &[
            launch(CausalAttentionKernelPath::VllmAddressedDecodeV1, 1),
            launch(CausalAttentionKernelPath::VllmAddressedDecodeV1, 1),
        ],
        layout,
    )
    .unwrap()
    .is_none());
}

#[test]
fn packed_token_ranges_require_one_dense_canonical_span() {
    assert!(validate_packed_token_ranges([(0, 3), (3, 1), (4, 8)], 12).is_ok());
    assert!(validate_packed_token_ranges([(0, 3), (4, 8)], 12).is_err());
    assert!(validate_packed_token_ranges([(0, 3), (3, 0), (3, 9)], 12).is_err());
    assert!(validate_packed_token_ranges([(0, 3), (3, 8)], 12).is_err());
}

#[test]
fn packed_token_offsets_follow_dense_matrix_rows_not_allocation_padding() {
    let shape = goal_shape(3, 1, 10, 128);
    let layout = ScratchLayout::new(
        shape,
        3,
        CausalProjection::F16,
        AttentionExecutionPolicy::NativeAdaptive,
    )
    .unwrap();
    assert_eq!(
        layout
            .token_offset(layout.query_raw, 1, shape.query_projection_features)
            .unwrap(),
        layout.query_raw + 60
    );
    assert_eq!(
        aligned_bytes(
            shape.query_projection_features,
            ElementType::F16.size_bytes()
        )
        .unwrap(),
        64
    );
}

#[test]
fn vllm_page_geometry_covers_goal_model_families() {
    let cases = [
        ("qwen35-dense-or-moe", goal_shape(16, 2, 256, 32_768), 2),
        ("qwen3-moe", goal_shape(32, 4, 128, 32_768), 2),
        ("llama-8b-dense", goal_shape(32, 8, 128, 32_768), 1),
    ];
    for (name, shape, expected_blocks_per_page) in cases {
        let CausalKvLayout::VllmBlocks16 {
            combined_block_bytes,
            blocks_per_page,
        } = shape.kv_layout().unwrap()
        else {
            panic!("{name} did not select the vLLM block layout");
        };
        assert_eq!(
            blocks_per_page, expected_blocks_per_page,
            "{name} blocks/page"
        );
        assert!(combined_block_bytes <= VNEXT_KV_PAGE_BYTES, "{name}");
        assert_eq!(shape.table_entries(17).unwrap(), 2, "{name}");
        for tokens in [1, 15, 16, 17, 31, 32, 33, 127, 128, 129] {
            assert_eq!(
                shape.physical_state_bytes(tokens).unwrap(),
                align_up(
                    shape.state_bytes_per_token().unwrap() * tokens,
                    VNEXT_KV_PAGE_BYTES
                )
                .unwrap(),
                "{name} tokens={tokens}"
            );
        }
    }
}

#[test]
fn non_divisible_vllm_block_geometry_uses_token_major_pages() {
    let shape = goal_shape(12, 3, 128, 32_768);
    assert_eq!(shape.kv_layout().unwrap(), CausalKvLayout::TokenMajorPages);
    assert_eq!(
        shape.physical_state_bytes(33).unwrap(),
        align_up(
            shape.state_bytes_per_token().unwrap() * 33,
            VNEXT_KV_PAGE_BYTES
        )
        .unwrap()
    );
    assert_eq!(
        select_native_path(shape, 1, 33).unwrap(),
        CausalAttentionKernelPath::TokenMajorFallback
    );
}

#[test]
fn addressed_blocks_expand_inside_retained_pages() {
    let qwen3 = goal_shape(32, 4, 128, 32_768);
    let layout = qwen3.kv_layout().unwrap();
    let addresses = binding_addresses(layout, 3, &[0x10_0000, 0x20_0000]).unwrap();
    assert_eq!(addresses, vec![0x10_0000, 0x10_0000 + 32 * 1024, 0x20_0000]);
    assert!(binding_addresses(layout, 5, &[0x10_0000, 0x20_0000]).is_err());
}

#[test]
fn qwen35_block_49_to_50_reuses_the_second_half_of_page_25() {
    let qwen35 = goal_shape(16, 2, 256, 4_096);
    let layout = qwen35.kv_layout().unwrap();
    assert_eq!(
        layout,
        CausalKvLayout::VllmBlocks16 {
            combined_block_bytes: 32 * 1024,
            blocks_per_page: 2,
        }
    );
    assert_eq!(qwen35.table_entries(784).unwrap(), 49);
    assert_eq!(qwen35.table_entries(785).unwrap(), 50);
    assert_eq!(
        qwen35.physical_state_bytes(784).unwrap(),
        25 * VNEXT_KV_PAGE_BYTES
    );
    assert_eq!(
        qwen35.physical_state_bytes(785).unwrap(),
        25 * VNEXT_KV_PAGE_BYTES
    );

    let pages = (0..25)
        .map(|index| 0x10_0000 + index * 2 * VNEXT_KV_PAGE_BYTES)
        .collect::<Vec<_>>();
    let before = binding_addresses(layout, 49, &pages).unwrap();
    let after = binding_addresses(layout, 50, &pages).unwrap();
    assert_eq!(before[48], pages[24]);
    assert_eq!(after[48], pages[24]);
    assert_eq!(after[49], pages[24] + 32 * 1024);
    assert_eq!(after[..49], before);

    let payload_bytes = BINDING_CONTROL_BYTES + u64::try_from(after.len()).unwrap() * POINTER_BYTES;
    assert_eq!(payload_bytes, 424);
    assert!(payload_bytes <= qwen35.binding_slot_bytes().unwrap());
}

#[test]
fn decode_replay_envelope_is_stable_within_native_partition_topology() {
    let shape = goal_shape(32, 4, 128, 32_768);
    let v1_first = CausalAttentionReplayEnvelope::new(
        shape,
        CausalAttentionKernelPath::VllmAddressedDecodeV1,
        1,
    )
    .unwrap();
    let v1_last = CausalAttentionReplayEnvelope::new(
        shape,
        CausalAttentionKernelPath::VllmAddressedDecodeV1,
        512,
    )
    .unwrap();
    assert_eq!(v1_first, v1_last);
    assert_eq!(v1_first.sequence_capacity_tokens, 512);
    assert_eq!(v1_first.table_capacity_entries, 32);
    assert!(CausalAttentionReplayEnvelope::new(
        shape,
        CausalAttentionKernelPath::VllmAddressedDecodeV1,
        513,
    )
    .is_err());

    let v2_first = CausalAttentionReplayEnvelope::new(
        shape,
        CausalAttentionKernelPath::VllmAddressedDecodeV2,
        513,
    )
    .unwrap();
    let v2_last = CausalAttentionReplayEnvelope::new(
        shape,
        CausalAttentionKernelPath::VllmAddressedDecodeV2,
        1_024,
    )
    .unwrap();
    assert_eq!(v2_first, v2_last);
    assert_eq!(v2_first.sequence_capacity_tokens, 1_024);
    assert_eq!(v2_first.table_capacity_entries, 64);
    assert_ne!(
        v2_last,
        CausalAttentionReplayEnvelope::new(
            shape,
            CausalAttentionKernelPath::VllmAddressedDecodeV2,
            1_025,
        )
        .unwrap()
    );
}

#[cfg(feature = "vllm-paged-attn-v2")]
#[test]
fn resident_causal_replay_bound_tracks_native_partitions() {
    let shape = goal_shape(16, 2, 256, 4_096);
    let policy = AttentionExecutionPolicy::NativeAdaptive;
    let captured = |sequence_tokens| {
        let path = CausalAttentionKernelPath::select(policy, shape, 1, sequence_tokens).unwrap();
        ResidentCausalReplayTopology::CapturedRow {
            path,
            topology: CausalAttentionReplayTopology::new(shape, path, sequence_tokens).unwrap(),
        }
    };
    let v1 = captured(511);
    assert!(v1.accepts(policy, shape, 1, 512).unwrap());
    assert!(!v1.accepts(policy, shape, 1, 513).unwrap());
    let v2 = captured(513);
    assert!(v2.accepts(policy, shape, 1, 1_024).unwrap());
    assert!(!v2.accepts(policy, shape, 1, 1_025).unwrap());
    assert!(!v2.accepts(policy, shape, 1, 512).unwrap());
    assert!(!v2.accepts(policy, shape, 2, 514).unwrap());
    assert!(captured(1_025).accepts(policy, shape, 1, 1_536).unwrap());
}

#[cfg(feature = "vllm-paged-attn-v2")]
#[test]
fn resident_causal_replay_bound_preserves_fixed_capacity_native_switches() {
    let shape = goal_shape(24, 4, 256, 2_048);
    // Issued only from an actual PreparedBatchDecode::Fixed. A configured
    // fixed grouping with one row does not obtain this authorization.
    let captured = ResidentCausalReplayTopology::FixedCapacity;
    for sequence_tokens in [1, 511, 512, 513, 1_024, 1_025, 2_048] {
        assert!(captured
            .accepts(
                AttentionExecutionPolicy::NativeAdaptive,
                shape,
                1,
                sequence_tokens,
            )
            .unwrap());
    }
    assert!(captured
        .accepts(AttentionExecutionPolicy::NativeAdaptive, shape, 1, 2_049)
        .is_err());
    assert!(!captured
        .accepts(AttentionExecutionPolicy::Portable, shape, 1, 513)
        .unwrap());
}

#[test]
fn resident_causal_replay_bound_keeps_portable_full_context() {
    let shape = goal_shape(16, 2, 256, 2_048);
    let policy = AttentionExecutionPolicy::Portable;
    let path = CausalAttentionKernelPath::select(policy, shape, 1, 511).unwrap();
    let captured = ResidentCausalReplayTopology::CapturedRow {
        path,
        topology: CausalAttentionReplayTopology::new(shape, path, 511).unwrap(),
    };
    for sequence_tokens in [512, 513, 1_025, 2_048] {
        assert!(captured.accepts(policy, shape, 1, sequence_tokens).unwrap());
    }
    assert!(captured.accepts(policy, shape, 1, 2_049).is_err());
}

#[cfg(feature = "vllm-paged-attn-v2")]
#[test]
fn reusable_topology_changes_only_at_native_decode_partitions() {
    let shape = goal_shape(16, 2, 256, 4_096);
    let topology = |sequence_tokens| match reusable_attention_topology_from_rows(
        AttentionExecutionPolicy::NativeAdaptive,
        shape,
        1,
        std::iter::once(Ok(CausalAttentionTopologyRow {
            active_tokens: 1,
            sequence_tokens,
        })),
    )
    .unwrap()
    {
        ReusableExecutionTopology::Dynamic(fingerprint) => fingerprint,
        topology => panic!("decode topology must be replayable, got {topology:?}"),
    };

    assert_ne!(topology(512), topology(513));
    assert_eq!(topology(784), topology(785));
    assert_eq!(topology(513), topology(1_024));
    assert_ne!(topology(1_024), topology(1_025));
}

#[cfg(feature = "vllm-paged-attn-v2")]
#[test]
fn varlen_paths_are_eager_while_portable_fallback_is_replayable() {
    let shape = goal_shape(16, 2, 256, 4_096);
    let topology = |rows: &[(u64, u64)]| {
        reusable_attention_topology_from_rows(
            AttentionExecutionPolicy::NativeAdaptive,
            shape,
            rows.len(),
            rows.iter().map(|&(active_tokens, sequence_tokens)| {
                Ok(CausalAttentionTopologyRow {
                    active_tokens,
                    sequence_tokens,
                })
            }),
        )
        .unwrap()
    };

    assert_eq!(
        topology(&[(8, 64)]),
        ReusableExecutionTopology::EagerBoundary
    );
    assert_eq!(
        topology(&[(1, 64), (8, 64)]),
        ReusableExecutionTopology::EagerBoundary
    );
    assert!(matches!(
        reusable_attention_topology_from_rows(
            AttentionExecutionPolicy::Portable,
            shape,
            1,
            std::iter::once(Ok(CausalAttentionTopologyRow {
                active_tokens: 1,
                sequence_tokens: 64,
            })),
        )
        .unwrap(),
        ReusableExecutionTopology::Dynamic(_)
    ));
}

#[test]
fn decode_and_fallback_topologies_are_partition_stable() {
    let shape = goal_shape(32, 4, 128, 32_768);
    for path in [
        CausalAttentionKernelPath::VllmAddressedDecodeV1,
        CausalAttentionKernelPath::VllmAddressedDecodeV2,
    ] {
        let sequence_tokens = if path == CausalAttentionKernelPath::VllmAddressedDecodeV1 {
            512
        } else {
            513
        };
        assert!(
            CausalAttentionReplayTopology::new(shape, path, sequence_tokens)
                .unwrap()
                .is_partition_stable()
        );
    }

    for path in [
        CausalAttentionKernelPath::TokenMajorFallback,
        CausalAttentionKernelPath::VllmAddressedFallback,
    ] {
        let topology = CausalAttentionReplayTopology::new(shape, path, 64).unwrap();
        assert!(topology.is_partition_stable());
        assert_eq!(
            topology.envelope().sequence_capacity_tokens,
            shape.maximum_context_tokens
        );
    }

    for path in [
        CausalAttentionKernelPath::VllmAddressedVarlen,
        CausalAttentionKernelPath::VllmAddressedVarlenTiled,
    ] {
        assert!(!CausalAttentionReplayTopology::new(shape, path, 64)
            .unwrap()
            .is_partition_stable());
    }
}

#[test]
fn gemma4_fallback_replay_fingerprint_is_stable_across_sequence_frontiers() {
    let fingerprint = |shape, sequence_tokens| match reusable_attention_topology_from_rows(
        AttentionExecutionPolicy::NativeAdaptive,
        shape,
        1,
        std::iter::once(Ok(CausalAttentionTopologyRow {
            active_tokens: 1,
            sequence_tokens,
        })),
    )
    .unwrap()
    {
        ReusableExecutionTopology::Dynamic(fingerprint) => fingerprint,
        topology => panic!("Gemma4 fallback must be replayable, got {topology:?}"),
    };

    for full_attention in [false, true] {
        let shape = CausalAttentionShape::from_attributes_for(
            &gemma4_attributes(full_attention),
            CausalAttentionSemantics::Gemma4,
        )
        .unwrap();
        assert_eq!(fingerprint(shape, 64), fingerprint(shape, 2_048));
    }
}

#[test]
fn kernel_path_records_exact_native_implementation() {
    let shape = goal_shape(16, 4, 256, 32_768);
    assert_eq!(
        select_native_path(shape, 8, 2_048).unwrap(),
        CausalAttentionKernelPath::VllmAddressedVarlenTiled
    );
    assert_eq!(
        select_native_path(shape, 2, 4_000).unwrap(),
        CausalAttentionKernelPath::VllmAddressedVarlen
    );
    assert_eq!(
        select_native_path(shape, 8, 13_000).unwrap(),
        CausalAttentionKernelPath::VllmAddressedFallback
    );
    assert_eq!(
        CausalAttentionKernelPath::VllmAddressedVarlenTiled.native_kernel_id(),
        "ferrum.paged_varlen_attention.vllm_q4_addressed"
    );
    assert_eq!(
        select_native_path(shape, 4, 3_008).unwrap(),
        CausalAttentionKernelPath::VllmAddressedVarlenTiled
    );
    assert_eq!(
        select_native_path(shape, 4, 3_009).unwrap(),
        CausalAttentionKernelPath::VllmAddressedVarlen
    );
    assert_eq!(
        select_native_path(shape, 2, 12_032).unwrap(),
        CausalAttentionKernelPath::VllmAddressedVarlen
    );
    assert_eq!(
        select_native_path(shape, 2, 12_033).unwrap(),
        CausalAttentionKernelPath::VllmAddressedFallback
    );

    let oversized = goal_shape(16, 8, 256, 32_768);
    assert_eq!(
        select_native_path(oversized, 1, 1).unwrap(),
        CausalAttentionKernelPath::TokenMajorFallback
    );
}

#[test]
fn portable_policy_never_selects_optional_vllm_decode() {
    let shape = goal_shape(16, 4, 256, 32_768);
    for sequence_tokens in [1, 512, 513, 32_768] {
        let path = CausalAttentionKernelPath::select(
            AttentionExecutionPolicy::Portable,
            shape,
            1,
            sequence_tokens,
        )
        .unwrap();
        assert!(!matches!(
            path,
            CausalAttentionKernelPath::VllmAddressedDecodeV1
                | CausalAttentionKernelPath::VllmAddressedDecodeV2
        ));
        assert!(path.native_kernel_id().starts_with("ferrum."));
    }
}

#[cfg(feature = "vllm-paged-attn-v2")]
#[test]
fn decode_path_selects_vllm_v1_and_v2_without_runtime_env() {
    let shape = goal_shape(16, 4, 256, 32_768);
    let v1 = select_native_path(shape, 1, 512).unwrap();
    let v2 = select_native_path(shape, 1, 513).unwrap();
    assert_eq!(v1, CausalAttentionKernelPath::VllmAddressedDecodeV1);
    assert_eq!(v2, CausalAttentionKernelPath::VllmAddressedDecodeV2);
    assert_eq!(v1.operation(), COMPUTE_VLLM_DECODE_V1_OPERATION);
    assert_eq!(v2.operation(), COMPUTE_VLLM_DECODE_V2_OPERATION);
    assert_eq!(v1.native_kernel_id(), "vllm.paged_attention_v1.addressed");
    assert_eq!(v2.native_kernel_id(), "vllm.paged_attention_v2.addressed");
}

#[test]
fn gemma4_local_and_full_attention_are_typed_and_avoid_incompatible_native_paths() {
    let local = CausalAttentionShape::from_attributes_for(
        &gemma4_attributes(false),
        CausalAttentionSemantics::Gemma4,
    )
    .unwrap();
    assert_eq!(local.head_dim, 256);
    assert_eq!(local.rope_dim, 256);
    assert_eq!(local.rope_frequency_denominator, 256);
    assert_eq!(local.attention_scale, 1.0);
    assert_eq!(local.sliding_window_tokens, 1_024);
    assert!(local.value_rms_norm);
    assert!(local.post_attention_norm);
    assert_eq!(local.kv_layout().unwrap(), CausalKvLayout::TokenMajorPages);
    assert_eq!(
        CausalAttentionKernelPath::select(
            AttentionExecutionPolicy::NativeAdaptive,
            local,
            8,
            2_048,
        )
        .unwrap(),
        CausalAttentionKernelPath::TokenMajorFallback
    );

    let full = CausalAttentionShape::from_attributes_for(
        &gemma4_attributes(true),
        CausalAttentionSemantics::Gemma4,
    )
    .unwrap();
    assert_eq!(full.head_dim, 512);
    assert_eq!(full.rope_dim, 128);
    assert_eq!(full.rope_frequency_denominator, 512);
    assert!(full.attention_k_eq_v);
    assert!(matches!(
        full.kv_layout().unwrap(),
        CausalKvLayout::VllmBlocks16 { .. }
    ));
    for active_tokens in [1, 8] {
        assert_eq!(
            CausalAttentionKernelPath::select(
                AttentionExecutionPolicy::NativeAdaptive,
                full,
                active_tokens,
                2_048,
            )
            .unwrap(),
            CausalAttentionKernelPath::VllmAddressedFallback
        );
    }
}

#[test]
fn gemma4_attention_rejects_missing_or_inconsistent_semantic_attributes() {
    let mut missing_denominator = gemma4_attributes(true);
    missing_denominator.remove(&AttributeId::new("rope_frequency_denominator").unwrap());
    assert!(CausalAttentionShape::from_attributes_for(
        &missing_denominator,
        CausalAttentionSemantics::Gemma4,
    )
    .is_err());

    let mut denominator_exceeds_head = gemma4_attributes(true);
    denominator_exceeds_head.insert(
        AttributeId::new("rope_frequency_denominator").unwrap(),
        SemanticValue::Unsigned(1_024),
    );
    assert!(CausalAttentionShape::from_attributes_for(
        &denominator_exceeds_head,
        CausalAttentionSemantics::Gemma4,
    )
    .is_err());

    let mut denominator_shorter_than_rope = gemma4_attributes(true);
    denominator_shorter_than_rope.insert(
        AttributeId::new("rope_frequency_denominator").unwrap(),
        SemanticValue::Unsigned(64),
    );
    assert!(CausalAttentionShape::from_attributes_for(
        &denominator_shorter_than_rope,
        CausalAttentionSemantics::Gemma4,
    )
    .is_err());

    let mut oversized_window = gemma4_attributes(false);
    oversized_window.insert(
        AttributeId::new("sliding_window_tokens").unwrap(),
        SemanticValue::Unsigned(262_145),
    );
    assert!(CausalAttentionShape::from_attributes_for(
        &oversized_window,
        CausalAttentionSemantics::Gemma4,
    )
    .is_err());
}

#[test]
fn partial_rope_geometry_preserves_the_declared_attention_semantics() {
    let standard = CausalAttentionShape::from_attributes(&attributes(true)).unwrap();
    assert_eq!(standard.head_dim, 128);
    assert_eq!(standard.rope_dim, 64);
    assert_eq!(standard.cuda_shape().unwrap().rope_pair_offset, 32);
    assert_eq!(
        standard.cuda_shape().unwrap().rope_frequency_denominator,
        64
    );
    let proportional = CausalAttentionShape::from_attributes_for(
        &gemma4_attributes(true),
        CausalAttentionSemantics::Gemma4,
    )
    .unwrap();
    assert_eq!(proportional.head_dim, 512);
    assert_eq!(proportional.rope_dim, 128);
    assert_eq!(proportional.cuda_shape().unwrap().rope_pair_offset, 256);
    assert_eq!(
        proportional
            .cuda_shape()
            .unwrap()
            .rope_frequency_denominator,
        512
    );
}
