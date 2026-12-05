//! Adjacent BF16 rotary multiplication with explicit, independent THW frequencies.
use super::adjacent_rope_bf16::rotary_contract;
use super::*;
use crate::ResolvedTensorSpec;

pub const AXIAL_ADJACENT_ROPE_BF16_OPERATION_ID: &str = "operation.axial_adjacent_rope.bf16";
pub const AXIAL_ADJACENT_ROPE_BF16_CAPABILITY_ID: &str =
    "capability.operation.axial_adjacent_rope.bf16";

/// The arithmetic and BF16 rounding are identical to adjacent_rope_bf16.
/// Each row of x belongs to a flattened [batch, frames, height, width] grid.
/// Within each head, consecutive groups of pairs use the frame, height and
/// width coordinate respectively to select a row of the supplied FP32 table.
/// Table columns retain their original pair index in the head. Unused entries
/// for shorter axes do not participate in the operation.
pub fn axial_adjacent_rope_bf16_contract() -> Result<StandardOperationContract, VNextError> {
    rotary_contract(
        AXIAL_ADJACENT_ROPE_BF16_OPERATION_ID,
        AXIAL_ADJACENT_ROPE_BF16_CAPABILITY_ID,
        "axis_extent",
        &[
            "head_dim",
            "frames",
            "height",
            "width",
            "temporal_pairs",
            "vertical_pairs",
        ],
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AxialRopeAxes {
    pub frames: u64,
    pub height: u64,
    pub width: u64,
    pub temporal_pairs: u64,
    pub vertical_pairs: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AxialAdjacentRopeBf16Geometry {
    rows: u64,
    columns: u64,
    sequence: u64,
    head_dim: u64,
    axes: AxialRopeAxes,
}

impl AxialAdjacentRopeBf16Geometry {
    pub fn new(
        input: &ResolvedTensorSpec,
        frequencies: &ResolvedTensorSpec,
        output: &ResolvedTensorSpec,
        head_dim: u64,
        axes: AxialRopeAxes,
    ) -> Result<Self, VNextError> {
        // A full THW grid is divisible by each axis extent, so all dense
        // tensor checks also apply when the largest extent is the table height.
        let table = AdjacentRopeBf16Geometry::new(input, frequencies, output, head_dim)?;
        let sequence = axes
            .frames
            .checked_mul(axes.height)
            .and_then(|v| v.checked_mul(axes.width))
            .filter(|v| *v != 0)
            .ok_or_else(|| invalid("grid must have a positive, representable number of rows"))?;
        if table.sequence() != axes.frames.max(axes.height).max(axes.width)
            || table.rows() % sequence != 0
        {
            return Err(invalid("frequency rows must equal the largest axis extent and activation rows must contain whole THW grids"));
        }
        if axes.temporal_pairs == 0
            || axes.vertical_pairs == 0
            || axes
                .temporal_pairs
                .checked_add(axes.vertical_pairs)
                .is_none_or(|used| used >= head_dim / 2)
        {
            return Err(invalid(
                "all three axes must own at least one pair within the head",
            ));
        }
        Ok(Self {
            rows: table.rows(),
            columns: table.columns(),
            sequence,
            head_dim,
            axes,
        })
    }
    pub const fn rows(self) -> u64 {
        self.rows
    }
    pub const fn columns(self) -> u64 {
        self.columns
    }
    pub const fn sequence(self) -> u64 {
        self.sequence
    }
    pub const fn head_dim(self) -> u64 {
        self.head_dim
    }
    pub const fn axes(self) -> AxialRopeAxes {
        self.axes
    }
}

fn invalid(reason: &str) -> VNextError {
    VNextError::InvalidExecutionPlan {
        reason: format!("BF16 axial adjacent RoPE geometry: {reason}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ResolvedTensorLayout, SemanticValue};

    fn tensor(shape: &[u64], dtype: ElementType) -> ResolvedTensorSpec {
        ResolvedTensorSpec::new(shape.to_vec(), dtype, ResolvedTensorLayout::Contiguous).unwrap()
    }

    #[test]
    fn three_axis_contract_binds_its_own_shape_and_full_partition() {
        let contract = axial_adjacent_rope_bf16_contract().unwrap();
        let d = contract.descriptor();
        assert_eq!(d.id.as_str(), AXIAL_ADJACENT_ROPE_BF16_OPERATION_ID);
        assert_eq!(
            d.inputs[1].dimensions(),
            [symbol("axis_extent"), symbol("pairs"), exact(2)]
        );
        let mut attrs: BTreeMap<_, _> = [
            ("frames", 2),
            ("height", 3),
            ("width", 4),
            ("temporal_pairs", 1),
            ("vertical_pairs", 2),
            ("head_dim", 12),
        ]
        .into_iter()
        .map(|(k, v)| (AttributeId::new(k).unwrap(), SemanticValue::Unsigned(v)))
        .collect();
        d.validate_attributes(&attrs).unwrap();
        attrs.remove(&AttributeId::new("width").unwrap());
        assert!(d.validate_attributes(&attrs).is_err());

        // Two complete batches and three heads per activation row.
        let x = tensor(&[48, 36], ElementType::Bf16);
        let t = tensor(&[4, 6, 2], ElementType::F32);
        let axes = AxialRopeAxes {
            frames: 2,
            height: 3,
            width: 4,
            temporal_pairs: 1,
            vertical_pairs: 2,
        };
        let g = AxialAdjacentRopeBf16Geometry::new(&x, &t, &x, 12, axes).unwrap();
        assert_eq!(
            (g.rows(), g.columns(), g.sequence(), g.head_dim(), g.axes()),
            (48, 36, 24, 12, axes)
        );
        for (f, h, w) in [(1, 1, 1), (2, 5, 3), (5, 3, 2)] {
            let a = AxialRopeAxes {
                frames: f,
                height: h,
                width: w,
                ..axes
            };
            let y = tensor(&[f * h * w, 12], ElementType::Bf16);
            let t = tensor(&[f.max(h).max(w), 6, 2], ElementType::F32);
            assert!(AxialAdjacentRopeBf16Geometry::new(&y, &t, &y, 12, a).is_ok());
        }
    }

    #[test]
    fn rejects_an_incomplete_grid_bad_table_or_invalid_pair_partition() {
        use ElementType::{Bf16, F32};
        let axes = AxialRopeAxes {
            frames: 2,
            height: 3,
            width: 4,
            temporal_pairs: 1,
            vertical_pairs: 2,
        };
        let x = tensor(&[48, 36], Bf16);
        let f = tensor(&[4, 6, 2], F32);
        for invalid in [
            AxialRopeAxes { height: 0, ..axes },
            AxialRopeAxes {
                frames: u64::MAX,
                ..axes
            },
            AxialRopeAxes {
                temporal_pairs: 0,
                ..axes
            },
            AxialRopeAxes {
                vertical_pairs: 0,
                ..axes
            },
            AxialRopeAxes {
                vertical_pairs: 5,
                ..axes
            },
            AxialRopeAxes {
                vertical_pairs: u64::MAX,
                ..axes
            },
        ] {
            assert!(AxialAdjacentRopeBf16Geometry::new(&x, &f, &x, 12, invalid).is_err());
        }
        for t in [
            tensor(&[24, 6, 2], F32),
            tensor(&[3, 6, 2], F32),
            tensor(&[4, 12], F32),
            tensor(&[4, 6, 2], Bf16),
        ] {
            assert!(AxialAdjacentRopeBf16Geometry::new(&x, &t, &x, 12, axes).is_err());
        }
        for rows in [20, 49] {
            let x = tensor(&[rows, 36], Bf16);
            assert!(AxialAdjacentRopeBf16Geometry::new(&x, &f, &x, 12, axes).is_err());
        }
    }
}
