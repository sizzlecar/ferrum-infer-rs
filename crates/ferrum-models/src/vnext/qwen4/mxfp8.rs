//! Attach the scaling tensors to their actual matrix inputs. A GDN component
//! mixes MXFP8 qkv/z and unquantized b/a in that exact row order.
use super::*;
use std::collections::BTreeSet;

impl EdgeBuilder {
    pub(super) fn bind_modelopt_projections(
        &mut self,
        config: &Qwen4DecoderConfig,
    ) -> std::result::Result<(), VNextError> {
        let mut matrix_names: BTreeSet<_> = config
            .mxfp8_projections()
            .map(|name| format!("{name}.weight"))
            .collect();
        for component in &mut self.components {
            let old = std::mem::take(&mut component.external_names);
            for name in old {
                if matrix_names.remove(&name) {
                    let (dtype, shape) = self.source_shapes.get_mut(&name).ok_or_else(|| {
                        VNextError::InvalidExecutionPlan {
                            reason: format!("missing MXFP8 source {name}"),
                        }
                    })?;
                    let [rows, width] = shape.as_slice() else {
                        return Err(VNextError::InvalidExecutionPlan {
                            reason: format!("MXFP8 matrix {name} must be rank two"),
                        });
                    };
                    if width % 32 != 0 {
                        return Err(VNextError::InvalidExecutionPlan {
                            reason: format!("MXFP8 matrix {name} requires group-32 input columns"),
                        });
                    }
                    let scale_shape = vec![*rows, *width / 32];
                    *dtype = Dtype::F8_E4M3;
                    let scale = format!("{name}_scale");
                    self.source_shapes
                        .insert(scale.clone(), (Dtype::U8, scale_shape));
                    component.external_names.extend([name, scale]);
                } else {
                    component.external_names.push(name);
                }
            }
        }
        if let Some(missing) = matrix_names.first() {
            return Err(VNextError::InvalidExecutionPlan {
                reason: format!("decoder lacks declared MXFP8 input {missing}"),
            });
        }
        for node in &mut self.nodes {
            if matches!(
                node.operation_id.as_str(),
                GATED_DELTA_SIGMOID_BLOCK_BF16_OPERATION_ID
                    | GATED_DELTA_SIGMOID_BLOCK_BF16_PREFILL_OPERATION_ID
                    | QSA_WITHIN_BUDGET_BF16_OPERATION_ID
                    | QSA_INDEXED_BF16_OPERATION_ID
            ) || node.operation_id.as_str() == QsaMropeOp::WithinBudget.operation_id()
                || node.operation_id.as_str() == QsaMropeOp::Indexed.operation_id()
            {
                node.attributes.insert(
                    AttributeId::new("projection_precision")?,
                    SemanticValue::Text("mxfp8_group32".into()),
                );
            }
        }
        Ok(())
    }
}
