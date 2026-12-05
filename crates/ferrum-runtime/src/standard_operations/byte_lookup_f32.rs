//! Bit-exact F32 table lookup for a matrix of unsigned byte codes.
use super::*;
use crate::{ResolvedTensorLayout, ResolvedTensorSpec};

pub const BYTE_LOOKUP_F32_OPERATION_ID: &str = "operation.byte_lookup.f32";
pub const BYTE_LOOKUP_F32_CAPABILITY_ID: &str = "capability.operation.byte_lookup.f32";

/// output[r,c] carries exactly the 32 bits at table[codes[r,c]].
pub fn byte_lookup_f32_contract() -> Result<StandardOperationContract, VNextError> {
    let matrix = vec![symbol("rows"), symbol("columns")];
    let descriptor = OperationDescriptor {
        id: OperationId::new(BYTE_LOOKUP_F32_OPERATION_ID)?,
        version: ContractVersion::new(1, 0),
        inputs: vec![
            contiguous_tensor(matrix.clone(), [ElementType::U8], TensorAccess::Read)?,
            contiguous_tensor(
                vec![DimensionConstraint::Exact(256)],
                [ElementType::F32],
                TensorAccess::Read,
            )?,
        ],
        outputs: vec![contiguous_tensor(
            matrix,
            [ElementType::F32],
            TensorAccess::Write,
        )?],
        attributes: AttributeSchema::empty(),
        resources: no_auxiliary_resources(),
        oracle: OracleSpec::OperationDefined,
        provider: provider_requirement(BYTE_LOOKUP_F32_CAPABILITY_ID, ContractVersion::new(1, 0))?,
        profile_phase: ProfilePhase::Forward,
    };
    descriptor.validate()?;
    Ok(StandardOperationContract { descriptor })
}

pub fn byte_lookup_f32_elements(
    codes: &ResolvedTensorSpec,
    table: &ResolvedTensorSpec,
    output: &ResolvedTensorSpec,
) -> Result<u64, VNextError> {
    if codes.dimensions().len() != 2
        || codes.dimensions().contains(&0)
        || output.dimensions() != codes.dimensions()
        || table.dimensions() != [256]
        || codes.element_type() != ElementType::U8
        || table.element_type() != ElementType::F32
        || output.element_type() != ElementType::F32
        || [codes, table, output]
            .iter()
            .any(|s| s.layout() != &ResolvedTensorLayout::Contiguous)
    {
        return Err(VNextError::InvalidExecutionPlan {
            reason: "byte lookup requires contiguous U8[R,C], F32[256], F32[R,C]".into(),
        });
    }
    output.minimum_storage_bytes()?;
    codes.minimum_storage_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_table_and_matching_matrix_shape_are_required() {
        let spec = |d: &[u64], ty| {
            ResolvedTensorSpec::new(d.to_vec(), ty, ResolvedTensorLayout::Contiguous).unwrap()
        };
        let codes = spec(&[3, 5], ElementType::U8);
        let table = spec(&[256], ElementType::F32);
        let output = spec(&[3, 5], ElementType::F32);
        assert_eq!(
            byte_lookup_f32_elements(&codes, &table, &output).unwrap(),
            15
        );
        assert!(
            byte_lookup_f32_elements(&codes, &spec(&[255], ElementType::F32), &output).is_err()
        );
        assert!(
            byte_lookup_f32_elements(&codes, &table, &spec(&[5, 3], ElementType::F32)).is_err()
        );
        assert!(byte_lookup_f32_elements(&output, &table, &output).is_err());
        byte_lookup_f32_contract().unwrap();
    }
}
