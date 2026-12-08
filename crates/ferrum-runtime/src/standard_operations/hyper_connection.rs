//! BF16 gated residual streams. A row contains S adjacent H-wide streams.
use super::*;

pub const HYPER_CONNECTION_EXPAND_BF16_OPERATION_ID: &str =
    "operation.hyper_connection.expand.bf16";
pub const HYPER_CONNECTION_MIX_BF16_OPERATION_ID: &str = "operation.hyper_connection.mix.bf16";
pub const HYPER_CONNECTION_FINAL_MIX_BF16_OPERATION_ID: &str =
    "operation.hyper_connection.final_mix.bf16";
pub const HYPER_CONNECTION_APPLY_BF16_OPERATION_ID: &str = "operation.hyper_connection.apply.bf16";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HyperConnectionOp {
    /// Broadcast each token embedding to every residual stream.
    Expand,
    /// Compute the block input and its per-stream injection gates.
    Mix,
    /// Compute the LM head input using the final mixer's weights.
    FinalMix,
    /// Write a sublayer's output back into the original residual streams.
    Apply,
}

impl HyperConnectionOp {
    pub const ALL: [Self; 4] = [Self::Expand, Self::Mix, Self::FinalMix, Self::Apply];

    pub fn operation_id(self) -> &'static str {
        match self {
            Self::Expand => HYPER_CONNECTION_EXPAND_BF16_OPERATION_ID,
            Self::Mix => HYPER_CONNECTION_MIX_BF16_OPERATION_ID,
            Self::FinalMix => HYPER_CONNECTION_FINAL_MIX_BF16_OPERATION_ID,
            Self::Apply => HYPER_CONNECTION_APPLY_BF16_OPERATION_ID,
        }
    }

    pub fn capability_id(self) -> &'static str {
        match self {
            Self::Expand => "capability.operation.hyper_connection.expand.bf16",
            Self::Mix => "capability.operation.hyper_connection.mix.bf16",
            Self::FinalMix => "capability.operation.hyper_connection.final_mix.bf16",
            Self::Apply => "capability.operation.hyper_connection.apply.bf16",
        }
    }

    /// Mix applies per-stream RMSNorm with (1 + weight), then a low-rank
    /// sigmoid mixer. Each feature is averaged over S gated normalized values.
    /// The extra Mix output is 2 * sigmoid(inject(norm) / S). Apply adds
    /// gate[s] * block[h] to residual[s,h]. Matrices have [out,in] layout.
    pub fn contract(self) -> Result<StandardOperationContract, VNextError> {
        let tensor = |dims: &[&str], access| {
            contiguous_tensor(
                dims.iter().map(|dim| symbol(dim)).collect(),
                [ElementType::Bf16],
                access,
            )
        };
        let hyper = ["tokens", "hyper_size"];
        let hidden = ["tokens", "hidden_size"];
        let gates = ["tokens", "stream_count"];
        let mut attributes = BTreeMap::from([
            unsigned_attribute("hidden_size")?,
            unsigned_attribute("hyper_size")?,
            unsigned_attribute("stream_count")?,
        ]);
        let mut resources = no_auxiliary_resources();
        let read = TensorAccess::Read;
        let write = TensorAccess::Write;
        let (inputs, outputs) = match self {
            Self::Expand => (vec![tensor(&hidden, read)?], vec![tensor(&hyper, write)?]),
            Self::Apply => (
                vec![
                    tensor(&hyper, read)?,
                    tensor(&hidden, read)?,
                    tensor(&gates, read)?,
                ],
                vec![tensor(&hyper, write)?],
            ),
            Self::Mix | Self::FinalMix => {
                attributes.extend([
                    unsigned_attribute("low_rank")?,
                    positive_epsilon_attribute("epsilon")?,
                ]);
                resources.scratch = ResourcePresenceRequirement::Required;
                let mut inputs = vec![
                    tensor(&hyper, read)?,
                    tensor(&["hyper_size"], read)?,
                    tensor(&["low_rank", "hyper_size"], read)?,
                    tensor(&["hyper_size", "low_rank"], read)?,
                ];
                let mut outputs = vec![tensor(&hidden, write)?];
                if self == Self::Mix {
                    inputs.push(tensor(&["stream_count", "hyper_size"], read)?);
                    outputs.push(tensor(&gates, write)?);
                }
                (inputs, outputs)
            }
        };
        let version = ContractVersion::new(1, 0);
        let descriptor = OperationDescriptor {
            id: OperationId::new(self.operation_id())?,
            version,
            inputs,
            outputs,
            attributes: AttributeSchema::new(attributes)?,
            resources,
            oracle: OracleSpec::OperationDefined,
            provider: provider_requirement(self.capability_id(), version)?,
            profile_phase: ProfilePhase::Forward,
        };
        descriptor.validate()?;
        Ok(StandardOperationContract { descriptor })
    }
}
