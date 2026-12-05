use super::WanPatchGrid;
use anyhow::{ensure, Result};
use ferrum_runtime::{HostMemoryAccount, ManagedHostBytes};

/// Representation of the same F32 cosine/sine pairs for each branch's positions.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WanRotaryFrequencyLayout {
    #[default]
    PerToken,
    PerAxis,
}

impl WanRotaryFrequencyLayout {
    pub(super) fn per_token(&self) -> bool {
        *self == Self::PerToken
    }

    pub(super) fn table_rows(self, grid: WanPatchGrid, token_rows: u64) -> u64 {
        match self {
            Self::PerToken => token_rows,
            Self::PerAxis => u64::from(grid.axis_table_rows()),
        }
    }

    fn frequencies(
        self,
        host: &HostMemoryAccount,
        grid: WanPatchGrid,
        pose: bool,
    ) -> Result<ManagedHostBytes> {
        let time_offset = u32::from(pose);
        let width_offset = if pose { grid.width } else { 0 };
        match self {
            Self::PerToken => grid.frequencies(host, time_offset, width_offset),
            Self::PerAxis => grid.axis_frequencies(host, time_offset, width_offset),
        }
    }
}

/// The two branches use different position offsets. All layers of one
/// diffusion window share the corresponding immutable, accounted table.
pub struct WanWindowRotary {
    host: HostMemoryAccount,
    layout: WanRotaryFrequencyLayout,
    generation: (WanPatchGrid, ManagedHostBytes),
    pose: Option<(WanPatchGrid, ManagedHostBytes)>,
}

impl WanWindowRotary {
    pub fn layout(&self) -> WanRotaryFrequencyLayout {
        self.layout
    }

    pub fn new(
        host: &HostMemoryAccount,
        generation: WanPatchGrid,
        pose: Option<WanPatchGrid>,
    ) -> Result<Self> {
        Self::with_layout(host, generation, pose, WanRotaryFrequencyLayout::default())
    }

    pub fn with_layout(
        host: &HostMemoryAccount,
        generation: WanPatchGrid,
        pose: Option<WanPatchGrid>,
        layout: WanRotaryFrequencyLayout,
    ) -> Result<Self> {
        Ok(Self {
            host: host.clone(),
            layout,
            generation: (generation, layout.frequencies(host, generation, false)?),
            pose: pose
                .map(|grid| {
                    layout
                        .frequencies(host, grid, true)
                        .map(|table| (grid, table))
                })
                .transpose()?,
        })
    }
}

/// Standalone block callers may supply a Host account directly. Window
/// execution supplies its prepared tables, charged to that same account.
#[derive(Clone, Copy)]
pub struct WanBlockInputHost<'a> {
    pub(super) host: &'a HostMemoryAccount,
    window: Option<&'a WanWindowRotary>,
}

impl<'a> From<&'a WanWindowRotary> for WanBlockInputHost<'a> {
    fn from(window: &'a WanWindowRotary) -> Self {
        Self {
            host: &window.host,
            window: Some(window),
        }
    }
}

impl<'a> From<&'a HostMemoryAccount> for WanBlockInputHost<'a> {
    fn from(host: &'a HostMemoryAccount) -> Self {
        Self { host, window: None }
    }
}

impl WanBlockInputHost<'_> {
    pub(super) fn frequencies(
        self,
        grid: WanPatchGrid,
        pose: bool,
        layout: WanRotaryFrequencyLayout,
    ) -> Result<ManagedHostBytes> {
        let Some(window) = self.window else {
            return layout.frequencies(self.host, grid, pose);
        };
        ensure!(
            window.layout == layout,
            "rotary table has a different frequency layout"
        );
        let (prepared, table) = if pose {
            window
                .pose
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("pose rotary table missing from window"))?
        } else {
            &window.generation
        };
        ensure!(
            grid == *prepared,
            "rotary table belongs to another window geometry"
        );
        Ok(table.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_runtime::{HostMemoryClassLimits, HostMemoryLimits};

    #[test]
    fn rotary_frequency_layout_binds_every_pose_and_generation_rotation() {
        use super::super::{ContextLengths, DevicePosePhase, WanBlockSpec, ROPE};
        use ferrum_runtime::{
            AttributeId, ProgramValueId, SemanticValue, ADJACENT_ROPE_BF16_OPERATION_ID,
            AXIAL_ADJACENT_ROPE_BF16_OPERATION_ID,
        };
        use std::collections::BTreeMap;
        let grid = WanPatchGrid {
            frames: 2,
            height: 3,
            width: 4,
        };
        let context = ContextLengths {
            image: 257,
            text: 512,
        };
        let rope = ProgramValueId::new(ROPE).unwrap();
        let expected: BTreeMap<_, _> = [
            ("head_dim", 128),
            ("frames", 2),
            ("height", 3),
            ("width", 4),
            ("temporal_pairs", 22),
            ("vertical_pairs", 21),
        ]
        .into_iter()
        .map(|(k, v)| (AttributeId::new(k).unwrap(), SemanticValue::Unsigned(v)))
        .collect();
        for (spec, rotations) in [
            (WanBlockSpec::generation(0, grid, context, true, 1.0), 2),
            (
                WanBlockSpec::pose(0, grid, context, DevicePosePhase::Direct),
                2,
            ),
            (
                WanBlockSpec::pose(0, grid, context, DevicePosePhase::PopulateWindowInt8),
                3,
            ),
            (
                WanBlockSpec::reproject(0, grid, DevicePosePhase::PopulateWindowInt8),
                1,
            ),
            (
                WanBlockSpec::reproject(0, grid, DevicePosePhase::ReprojectInt8),
                1,
            ),
            (
                WanBlockSpec::reproject(0, grid, DevicePosePhase::UploadedInt8),
                1,
            ),
            (
                WanBlockSpec::reproject(0, grid, DevicePosePhase::Reproject),
                1,
            ),
        ] {
            let axis = spec.with_rotary_frequency_layout(WanRotaryFrequencyLayout::PerAxis);
            assert!(serde_json::to_value(spec.0)
                .unwrap()
                .get("rotary_frequency_layout")
                .is_none());
            assert_eq!(
                serde_json::to_value(axis.0).unwrap()["rotary_frequency_layout"],
                "per_axis"
            );
            let dense = spec.prepare().unwrap();
            let axis = axis.prepare().unwrap();
            let original = dense.family().program();
            let compact = axis.family().program();
            assert_eq!(original.weights(), compact.weights());
            assert_eq!(original.outputs(), compact.outputs());
            assert_eq!(original.input_tensor_specs()[&rope].dimensions, [24, 64, 2]);
            assert_eq!(compact.input_tensor_specs()[&rope].dimensions, [4, 64, 2]);
            let mut found = 0;
            for (before, after) in original.blocks()[0]
                .nodes
                .iter()
                .zip(&compact.blocks()[0].nodes)
            {
                if before.operation_id.as_str() != ADJACENT_ROPE_BF16_OPERATION_ID {
                    assert_eq!(before, after);
                    continue;
                }
                found += 1;
                assert_eq!(before.id, after.id);
                assert_eq!(before.inputs, after.inputs);
                assert_eq!(before.outputs, after.outputs);
                assert_eq!(after.inputs[1], rope);
                assert_eq!(
                    after.operation_id.as_str(),
                    AXIAL_ADJACENT_ROPE_BF16_OPERATION_ID
                );
                assert_eq!(after.attributes, expected);
            }
            assert_eq!(
                original.blocks()[0].nodes.len(),
                compact.blocks()[0].nodes.len()
            );
            assert_eq!(found, rotations);
        }
    }

    #[test]
    fn shared_window_preserves_rotations_offsets_and_host_ownership() {
        let generation = WanPatchGrid {
            frames: 3,
            height: 2,
            width: 4,
        };
        let pose = WanPatchGrid {
            frames: 2,
            ..generation
        };
        for layout in [
            WanRotaryFrequencyLayout::PerToken,
            WanRotaryFrequencyLayout::PerAxis,
        ] {
            let generation_bytes =
                layout.table_rows(generation, generation.rows().unwrap()) as usize * 512;
            let table_bytes =
                generation_bytes + layout.table_rows(pose, pose.rows().unwrap()) as usize * 512;
            let host = HostMemoryAccount::new(
                HostMemoryLimits::new(
                    table_bytes,
                    HostMemoryClassLimits {
                        input_preprocess_bytes: table_bytes,
                        transfer_staging_bytes: 0,
                        output_bytes: 0,
                        weight_backing_bytes: 0,
                    },
                )
                .unwrap(),
            );
            let unshared = WanBlockInputHost::from(&host);
            let expected = [(generation, false), (pose, true)].map(|(grid, is_pose)| {
                unshared
                    .frequencies(grid, is_pose, layout)
                    .unwrap()
                    .bytes()
                    .to_vec()
            });
            let window =
                WanWindowRotary::with_layout(&host, generation, Some(pose), layout).unwrap();
            let shared = WanBlockInputHost::from(&window);
            for ((grid, is_pose), expected) in [(generation, false), (pose, true)]
                .into_iter()
                .zip(expected)
            {
                let table = shared.frequencies(grid, is_pose, layout).unwrap();
                assert_eq!(table.bytes(), expected);
                assert!(table.same_region(&shared.frequencies(grid, is_pose, layout).unwrap()));
            }
            assert!(shared.frequencies(pose, false, layout).is_err());
            assert_eq!(host.usage().unwrap().allocated_bytes(), table_bytes);
            let other = if layout.per_token() {
                WanRotaryFrequencyLayout::PerAxis
            } else {
                WanRotaryFrequencyLayout::PerToken
            };
            assert!(shared.frequencies(generation, false, other).is_err());
            drop(window);
            assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
            let only_generation =
                WanWindowRotary::with_layout(&host, generation, None, layout).unwrap();
            assert!(WanBlockInputHost::from(&only_generation)
                .frequencies(pose, true, layout)
                .is_err());
            assert_eq!(host.usage().unwrap().allocated_bytes(), generation_bytes);
        }
    }
}
