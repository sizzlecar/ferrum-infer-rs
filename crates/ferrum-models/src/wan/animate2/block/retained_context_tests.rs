use super::*;

#[test]
fn retained_projected_context_preserves_both_row_ranges_and_cross_attention() {
    // Unequal lengths expose an accidentally reused text offset or swapped image/text state.
    let lengths = ContextLengths { image: 3, text: 5 };
    let grid = WanPatchGrid {
        frames: 2,
        height: 1,
        width: 2,
    };
    for layer in [0, 1, BLOCKS - 1] {
        let base = WanBlockSpec::generation(layer, grid, lengths, true, 0.75)
            .resident(WanAttentionProfile::Bf16Sdpa)
            .with_generation_state()
            .with_generation_pose_state();
        let ordinary = base.prepare().unwrap();
        let retained = base.with_retained_generation_context().prepare().unwrap();
        let previous = ordinary.family().program();
        let program = retained.family().program();
        let inputs = program.input_tensor_specs();
        let nodes = &program.blocks()[0].nodes;
        let id = |name| ProgramValueId::new(name).unwrap();
        assert_eq!(inputs.contains_key(&id(CONTEXT)), layer == 0);
        assert_eq!(previous.weights(), program.weights());
        let mut expected_nodes = previous.blocks()[0].nodes.clone();
        for (state, output, count, original_start) in [
            (IMAGE_CONTEXT_STATE, IMAGE_CONTEXT_OUTPUT, lengths.image, 0),
            (
                TEXT_CONTEXT_STATE,
                TEXT_CONTEXT_OUTPUT,
                lengths.text,
                lengths.image,
            ),
        ] {
            let state = id(state);
            let output = id(output);
            let count = u64::from(count);
            let state_spec = program.states().iter().find(|s| s.value_id == state);
            assert_eq!(state_spec.is_some(), layer > 0);
            assert!(!inputs.contains_key(&state));
            if let Some(state) = state_spec {
                assert_eq!(state.tensor.dimensions, [count, WIDTH]);
                assert_eq!(state.tensor.element_type, ElementType::Bf16);
                assert_eq!(state.lifetime, StateLifetime::Request);
                assert_eq!(state.capacity_demand, StateCapacityDemand::FixedPerScope);
                assert_eq!(state.initialization, StateInitialization::None);
            }
            assert_eq!(program.outputs().contains(&output), layer < BLOCKS - 1);
            if layer + 1 < BLOCKS {
                let selection = nodes.iter().find(|n| n.outputs.contains(&output)).unwrap();
                assert_eq!(
                    selection.operation_id.as_str(),
                    ROW_GATHER_BF16_OPERATION_ID
                );
                let resolved = |rows| {
                    ResolvedTensorSpec::new(
                        vec![rows, WIDTH],
                        ElementType::Bf16,
                        ResolvedTensorLayout::Contiguous,
                    )
                    .unwrap()
                };
                let source_rows = if layer == 0 {
                    u64::from(lengths.image + lengths.text)
                } else {
                    count
                };
                let geometry = RowGatherBf16Geometry::new(
                    &resolved(source_rows),
                    &resolved(count),
                    &selection.attributes,
                )
                .unwrap();
                assert_eq!(
                    geometry.source_starts(),
                    &[if layer == 0 {
                        u64::from(original_start)
                    } else {
                        0
                    }]
                );
                assert_eq!(geometry.run_lengths(), &[count]);
                assert_eq!(geometry.source_row_strides(), &[1]);
                assert_eq!(geometry.column_start(), 0);
                assert_eq!(geometry.column_count(), WIDTH);
                if layer > 0 {
                    let node = expected_nodes
                        .iter_mut()
                        .find(|n| n.outputs.contains(&output))
                        .unwrap();
                    node.inputs = vec![state.clone()];
                    node.attributes.insert(
                        AttributeId::new("source_starts").unwrap(),
                        SemanticValue::Integers(vec![0]),
                    );
                }
            } else {
                expected_nodes.retain(|n| !n.outputs.contains(&output));
                for node in &mut expected_nodes {
                    for input in &mut node.inputs {
                        if *input == output {
                            *input = state.clone();
                        }
                    }
                }
            }
        }
        assert_eq!(nodes, &expected_nodes);
        assert_eq!(
            program.outputs().len(),
            if layer == BLOCKS - 1 { 1 } else { 3 }
        );
        assert_eq!(program.outputs()[0], id(OUTPUT));
    }
}
