use super::super::{block, WIDTH};
use super::PoseCacheDtype;
use ferrum_runtime::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub(crate) const CODES: &str = "value.wan.block.cache_codes";
pub(crate) const SCALES: &str = "value.wan.block.cache_scales";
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
    PopulateInt8,
    /// A context-window miss publishes K/V reprojected from its packed input.
    PopulateWindowInt8,
    ReprojectInt8,
    /// Host-stored codes and their per-token scales are ordinary bounded uploads.
    UploadedInt8,
}
impl DevicePosePhase {
    pub(crate) fn direct(&self) -> bool {
        *self == Self::Direct
    }

    pub(crate) fn reprojects(self) -> bool {
        matches!(self, Self::Reproject | Self::ReprojectInt8)
    }
    pub fn populate_for(dtype: PoseCacheDtype) -> Self {
        Self::populate_for_context(dtype, false)
    }
    pub fn populate_for_context(dtype: PoseCacheDtype, windowed: bool) -> Self {
        match dtype {
            PoseCacheDtype::Bf16 => Self::Populate,
            PoseCacheDtype::Int8ConvRot if windowed => Self::PopulateWindowInt8,
            PoseCacheDtype::Int8ConvRot => Self::PopulateInt8,
        }
    }
    pub fn reproject_for(dtype: PoseCacheDtype) -> Self {
        match dtype {
            PoseCacheDtype::Bf16 => Self::Reproject,
            PoseCacheDtype::Int8ConvRot => Self::ReprojectInt8,
        }
    }
    pub(crate) fn configure(
        self,
        program: &mut ModelProgram,
        specs: &mut BTreeMap<ProgramValueId, ProgramTensorSpec>,
    ) -> Result<(), VNextError> {
        if self.direct() || self == Self::PopulateWindowInt8 {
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
            Self::Direct | Self::PopulateWindowInt8 => unreachable!(),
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
            Self::PopulateInt8 | Self::ReprojectInt8 | Self::UploadedInt8 => {
                let codes = ProgramValueId::new(CODES)?;
                let scales = ProgramValueId::new(SCALES)?;
                let code_spec = ProgramTensorSpec {
                    element_type: ElementType::I8,
                    ..input.clone()
                };
                let scale_spec = ProgramTensorSpec {
                    dimensions: vec![input.dimensions[0]],
                    element_type: ElementType::F32,
                    layout: ResolvedTensorLayout::Contiguous,
                };
                specs.insert(codes.clone(), code_spec.clone());
                specs.insert(scales.clone(), scale_spec.clone());
                let encoded = vec![codes.clone(), scales.clone()];
                let encode = self == Self::PopulateInt8;
                let (op, src, dst) = if encode {
                    outputs.extend(encoded.iter().cloned());
                    (ComfyConvRotRowOperation::Pack, vec![x], encoded)
                } else {
                    inputs.remove(&x);
                    for (name, value, tensor) in
                        [("codes", codes, code_spec), ("scales", scales, scale_spec)]
                    {
                        if self == Self::UploadedInt8 {
                            inputs.insert(value, tensor);
                            continue;
                        }
                        states.push(StateSpec {
                            id: StateId::new(format!("state.wan.pose_{name}"))?,
                            value_id: value,
                            tensor,
                            lifetime: StateLifetime::Request,
                            capacity_demand: StateCapacityDemand::FixedPerScope,
                            initialization: StateInitialization::None,
                            checkpoint: StateCheckpointCapability::Unsupported,
                        });
                    }
                    (ComfyConvRotRowOperation::Unpack, encoded, vec![x])
                };
                let node = pose_codec_node(op, src, dst)?;
                if encode {
                    blocks
                        .last_mut()
                        .expect("validated nonempty graph")
                        .nodes
                        .push(node);
                } else {
                    blocks[0].nodes.insert(0, node);
                }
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
pub(crate) fn pose_codec_node(
    op: ComfyConvRotRowOperation,
    inputs: Vec<ProgramValueId>,
    outputs: Vec<ProgramValueId>,
) -> Result<ProgramNode, VNextError> {
    Ok(ProgramNode {
        id: NodeId::new(match op {
            ComfyConvRotRowOperation::Pack => "node.wan.block.pack_pose_input",
            ComfyConvRotRowOperation::Unpack => "node.wan.block.unpack_pose_input",
        })?,
        operation_id: OperationId::new(op.id())?,
        required_version: ContractVersion::new(1, 0),
        work: ProgramNodeWorkSpec::Fixed,
        inputs,
        outputs,
        attributes: BTreeMap::new(),
    })
}
pub fn device_pose_input_mapping() -> Result<TensorRequestStateMapping, VNextError> {
    Ok(TensorRequestStateMapping {
        source_output: ProgramValueId::new(SAVED_INPUT)?,
        destination_state: ProgramValueId::new(block::X)?,
        selection: TensorOutputSelection::Whole,
    })
}

pub fn device_pose_mappings(
    dtype: PoseCacheDtype,
) -> Result<Vec<TensorRequestStateMapping>, VNextError> {
    if dtype == PoseCacheDtype::Bf16 {
        return Ok(vec![device_pose_input_mapping()?]);
    }
    [
        "value.wan.block.cache_codes",
        "value.wan.block.cache_scales",
    ]
    .into_iter()
    .map(|name| {
        let id = ProgramValueId::new(name)?;
        Ok(TensorRequestStateMapping {
            source_output: id.clone(),
            destination_state: id,
            selection: TensorOutputSelection::Whole,
        })
    })
    .collect()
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
    #[test]
    fn int8_state_keeps_codes_and_scale_without_a_bf16_state_copy() {
        let grid = WanPatchGrid {
            frames: 2,
            height: 4,
            width: 6,
        };
        let maps = device_pose_mappings(PoseCacheDtype::Int8ConvRot).unwrap();
        let cold = kv_with_device_cache(0, grid, DevicePosePhase::PopulateInt8).unwrap();
        let hot = kv_with_device_cache(0, grid, DevicePosePhase::ReprojectInt8).unwrap();
        let consumer = hot.family().program();
        let types = [ElementType::I8, ElementType::F32];
        for (map, ty) in maps.iter().zip(types) {
            assert!(cold
                .family()
                .program()
                .outputs()
                .contains(&map.source_output));
            let state = consumer
                .states()
                .iter()
                .find(|s| s.value_id == map.destination_state)
                .unwrap();
            assert_eq!(state.tensor.element_type, ty);
        }
        let uploaded = kv_with_device_cache(0, grid, DevicePosePhase::UploadedInt8).unwrap();
        let graph = uploaded.family().program();
        assert!(graph.states().is_empty());
        assert!(maps
            .iter()
            .all(|map| graph.inputs().contains(&map.source_output)));
        assert!(!graph
            .inputs()
            .contains(&ProgramValueId::new(block::X).unwrap()));
        assert_eq!(
            graph.blocks()[0].nodes[0].operation_id.as_str(),
            ComfyConvRotRowOperation::Unpack.id()
        );
        assert_eq!(consumer.states().len(), 2);
        assert!(!consumer
            .inputs()
            .contains(&ProgramValueId::new(block::X).unwrap()));
        assert_eq!(
            consumer.blocks()[0].nodes[0].operation_id.as_str(),
            ComfyConvRotRowOperation::Unpack.id()
        );
    }
}
