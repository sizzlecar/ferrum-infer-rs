use super::WanPatchGrid;
use anyhow::{ensure, Result};
use ferrum_runtime::{HostMemoryAccount, ManagedHostBytes};

/// The two branches use different position offsets. All layers of one
/// diffusion window share the corresponding immutable, accounted table.
pub struct WanWindowRotary {
    host: HostMemoryAccount,
    generation: (WanPatchGrid, ManagedHostBytes),
    pose: Option<(WanPatchGrid, ManagedHostBytes)>,
}

impl WanWindowRotary {
    pub fn new(
        host: &HostMemoryAccount,
        generation: WanPatchGrid,
        pose: Option<WanPatchGrid>,
    ) -> Result<Self> {
        Ok(Self {
            host: host.clone(),
            generation: (generation, generation.frequencies(host, 0, 0)?),
            pose: pose
                .map(|grid| {
                    grid.frequencies(host, 1, grid.width)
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
    pub(super) fn frequencies(self, grid: WanPatchGrid, pose: bool) -> Result<ManagedHostBytes> {
        let Some(window) = self.window else {
            return grid.frequencies(
                self.host,
                u32::from(pose),
                if pose { grid.width } else { 0 },
            );
        };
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
        let table_bytes = (generation.rows().unwrap() + pose.rows().unwrap()) as usize * 512;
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
                .frequencies(grid, is_pose)
                .unwrap()
                .bytes()
                .to_vec()
        });
        let window = WanWindowRotary::new(&host, generation, Some(pose)).unwrap();
        let shared = WanBlockInputHost::from(&window);
        for ((grid, is_pose), expected) in [(generation, false), (pose, true)]
            .into_iter()
            .zip(expected)
        {
            let table = shared.frequencies(grid, is_pose).unwrap();
            assert_eq!(table.bytes(), expected);
            assert!(table.same_region(&shared.frequencies(grid, is_pose).unwrap()));
        }
        assert!(shared.frequencies(pose, false).is_err());
        assert_eq!(host.usage().unwrap().allocated_bytes(), table_bytes);
        drop(window);
        assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
        let only_generation = WanWindowRotary::new(&host, generation, None).unwrap();
        assert!(WanBlockInputHost::from(&only_generation)
            .frequencies(pose, true)
            .is_err());
        assert_eq!(
            host.usage().unwrap().allocated_bytes(),
            generation.rows().unwrap() as usize * 512
        );
    }
}
