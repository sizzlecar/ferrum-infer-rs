use super::super::{block, WIDTH};
use ferrum_runtime::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const SAVED_INPUT: &str = "value.wan.block.cache_input";

/// The ordinary path keeps its original input/output ABI. Populate emits the
/// original pre-block input for a device-to-device handoff. Reproject reads that
/// immutable tensor from the admitted fixed-request state on every warm pass.
#[derive(Default, Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DevicePosePhase {
    #[default]
    Direct,
    Populate,
    Reproject,
}
impl DevicePosePhase {
    pub(crate) fn direct(&self) -> bool {
        *self == Self::Direct
    }

    pub(crate) fn configure(
        self,
        program: &mut ModelProgram,
        specs: &mut BTreeMap<ProgramValueId, ProgramTensorSpec>,
    ) -> Result<(), VNextError> {
        if self.direct() {
            return Ok(());
        }
        let x = ProgramValueId::new(block::X)?;
        let source = ProgramValueId::new(SAVED_INPUT)?;
        let input = program.input_tensor_specs()[&x].clone();
        let mut inputs = program.input_tensor_specs().clone();
        let mut blocks = program.blocks().to_vec();
        let mut outputs = program.outputs().to_vec();
        let mut states = Vec::new();
        match self {
            Self::Direct => unreachable!(),
            Self::Reproject => {
                inputs.remove(&x);
                states.push(StateSpec {
                    id: StateId::new("state.wan.pose_input")?,
                    value_id: x,
                    tensor: input,
                    lifetime: StateLifetime::Request,
                    capacity_demand: StateCapacityDemand::FixedPerScope,
                    initialization: StateInitialization::None,
                    checkpoint: StateCheckpointCapability::Unsupported,
                });
            }
            Self::Populate => {
                // D2D initialization consumes a terminal produced port. RowGather
                // copies the BF16 payload bit-for-bit, including signed zero.
                let rows = input.dimensions[0] as i64;
                let attrs = [
                    ("batch", SemanticValue::Unsigned(1)),
                    ("column_start", SemanticValue::Unsigned(0)),
                    ("column_count", SemanticValue::Unsigned(WIDTH)),
                    ("run_lengths", SemanticValue::Integers(vec![rows])),
                    ("source_starts", SemanticValue::Integers(vec![0])),
                    ("source_batch_strides", SemanticValue::Integers(vec![0])),
                    ("source_row_strides", SemanticValue::Integers(vec![1])),
                ];
                blocks
                    .last_mut()
                    .expect("validated nonempty graph")
                    .nodes
                    .push(ProgramNode {
                        id: NodeId::new("node.wan.block.publish_cache_input")?,
                        operation_id: OperationId::new(ROW_GATHER_BF16_OPERATION_ID)?,
                        required_version: ContractVersion::new(1, 0),
                        work: ProgramNodeWorkSpec::Fixed,
                        inputs: vec![x],
                        outputs: vec![source.clone()],
                        attributes: attrs
                            .into_iter()
                            .map(|(k, v)| Ok((AttributeId::new(k)?, v)))
                            .collect::<Result<_, VNextError>>()?,
                    });
                specs.insert(source.clone(), input);
                outputs.push(source);
            }
        }
        *program = ModelProgram::new(
            program.family_id().clone(),
            inputs.keys().cloned().collect(),
            blocks,
            states,
            program.weights().to_vec(),
            outputs,
        )?
        .with_input_tensor_specs(inputs)?;
        Ok(())
    }
}
pub fn device_pose_input_mapping() -> Result<TensorRequestStateMapping, VNextError> {
    Ok(TensorRequestStateMapping {
        source_output: ProgramValueId::new(SAVED_INPUT)?,
        destination_state: ProgramValueId::new(block::X)?,
        selection: TensorOutputSelection::Whole,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wan::{animate2::block::kv_with_device_cache, rope::WanPatchGrid};
    #[test]
    fn device_cache_maps_cold_input_onto_checked_fixed_request_state() {
        let grid = WanPatchGrid {
            frames: 2,
            height: 4,
            width: 6,
        };
        let map = device_pose_input_mapping().unwrap();
        let cold = kv_with_device_cache(0, grid, DevicePosePhase::Populate).unwrap();
        let warm = kv_with_device_cache(0, grid, DevicePosePhase::Reproject).unwrap();
        let a = cold.family().program();
        let b = warm.family().program();
        assert!(a.outputs().contains(&map.source_output));
        assert!(a.inputs().contains(&map.destination_state));
        assert!(!b.inputs().contains(&map.destination_state));
        assert_eq!(b.states(), warm.family().numerical_profile().states);
        assert_eq!(b.states()[0].value_id, map.destination_state);
        assert_eq!(b.states()[0].tensor.dimensions, [48, WIDTH]);
        assert_eq!(b.states()[0].tensor.element_type, ElementType::Bf16);
        assert_eq!(a.states().len(), 0);
        assert_eq!(b.outputs().len(), 2);
    }
}
