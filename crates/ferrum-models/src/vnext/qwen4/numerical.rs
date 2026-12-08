use super::{Qwen4EdgeProgram, Qwen4MoeWeights};
use ferrum_runtime::*;
use std::collections::BTreeMap;

impl Qwen4MoeWeights {
    pub(super) fn bf16_gdn_profile_id(self) -> &'static str {
        match self {
            Self::Bf16 => "qwen4.bf16.gdn-prefill-bf16",
            Self::ModelOptNvfp4 => "qwen4.modelopt-nvfp4.bf16.gdn-prefill-bf16",
        }
    }

    pub fn numerical_profile_id(self) -> &'static str {
        match self {
            Self::Bf16 => "qwen4.bf16",
            Self::ModelOptNvfp4 => "qwen4.modelopt-nvfp4.bf16",
        }
    }
}

impl Qwen4EdgeProgram {
    pub fn numerical_profiles(&self) -> Result<FamilyNumericalProfiles, VNextError> {
        let family = self.program.family_id();
        let mut boundaries = BTreeMap::new();
        let mut operations = BTreeMap::new();
        let mut kv_storage = Vec::new();
        let mut weights = Qwen4MoeWeights::Bf16;
        let mut primary = None;
        for node in self.program.blocks().iter().flat_map(|b| &b.nodes) {
            let op = node.operation_id.as_str();
            let arithmetic = match op {
                TOKEN_EMBEDDING_BF16_OPERATION_ID => {
                    primary = node.outputs.first().cloned();
                    (None, None)
                }
                HYPER_CONNECTION_EXPAND_BF16_OPERATION_ID | ROW_SELECT_BF16_OPERATION_ID => {
                    (None, None)
                }
                LAST_TOKEN_MASKED_ARGMAX_BF16_OPERATION_ID => (Some(ElementType::F32), None),
                _ => (Some(ElementType::F32), Some(ElementType::F32)),
            };
            let dtype = if matches!(
                op,
                LAST_TOKEN_MASKED_ARGMAX_BF16_OPERATION_ID | QSA_INDEX_SELECT_BF16_OPERATION_ID
            ) || op == QsaMropeOp::SelectGroups.operation_id()
            {
                ElementType::U32
            } else {
                ElementType::Bf16
            };
            for output in &node.outputs {
                boundaries.insert(output.clone(), dtype);
            }
            operations
                .entry(node.operation_id.clone())
                .or_insert_with(|| NumericalOperationContract {
                    operation_id: node.operation_id.clone(),
                    version: node.required_version,
                    multiplication_type: arithmetic.0,
                    accumulation_type: arithmetic.1,
                    staged_arithmetic: None,
                    composite_arithmetic: None,
                });
            if matches!(
                op,
                QSA_WITHIN_BUDGET_BF16_OPERATION_ID | QSA_INDEXED_BF16_OPERATION_ID
            ) || op == QsaMropeOp::WithinBudget.operation_id()
                || op == QsaMropeOp::Indexed.operation_id()
            {
                let state = node
                    .inputs
                    .get(7)
                    .and_then(|v| self.program.states().iter().find(|s| s.value_id == *v))
                    .ok_or_else(|| VNextError::InvalidExecutionPlan {
                        reason: "QSA node lacks its BF16 KV state".into(),
                    })?;
                kv_storage.push(KvStateStorage::Bf16 {
                    state: state.id.clone(),
                });
            }
            if op == ROUTED_SHARED_NVFP4_MOE_BF16_OPERATION_ID {
                weights = Qwen4MoeWeights::ModelOptNvfp4;
            }
        }
        let id = NumericalProfileId::new(weights.numerical_profile_id()).map_err(|reason| {
            VNextError::InvalidExecutionPlan {
                reason: reason.to_string(),
            }
        })?;
        let version = ContractVersion::new(1, 0);
        let profile = NumericalExecutionProfile {
            id: id.clone(),
            version,
            family_id: family.clone(),
            primary_activation: primary.ok_or_else(|| VNextError::InvalidExecutionPlan {
                reason: "Qwen4 language profile requires a complete decoder program".into(),
            })?,
            boundaries,
            states: self.program.states().to_vec(),
            kv_storage,
            operations: operations.into_values().collect(),
        };
        profile.validate_program(&self.program)?;
        let mut bf16_gdn = profile.clone();
        if let Some(gdn) = bf16_gdn
            .operations
            .iter_mut()
            .find(|op| op.operation_id.as_str() == GATED_DELTA_SIGMOID_BLOCK_BF16_OPERATION_ID)
        {
            bf16_gdn.id =
                NumericalProfileId::new(weights.bf16_gdn_profile_id()).map_err(|reason| {
                    VNextError::InvalidExecutionPlan {
                        reason: reason.to_string(),
                    }
                })?;
            gdn.operation_id =
                OperationId::new(GATED_DELTA_SIGMOID_BLOCK_BF16_PREFILL_OPERATION_ID)?;
            gdn.multiplication_type = Some(ElementType::Bf16);
            FamilyNumericalProfiles::new(family, version, vec![profile, bf16_gdn], vec![id])
        } else {
            FamilyNumericalProfiles::new(family, version, vec![profile], vec![id])
        }
    }
}
