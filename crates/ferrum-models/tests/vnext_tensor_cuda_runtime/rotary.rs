//! Managed real-device adjacent RoPE: indexing, explicit FMA and signed zero.
use super::*;
use ferrum_kernels::backend::cuda::vnext_ops::{
    cuda_vnext_tensor_component_providers, cuda_vnext_tensor_providers, CudaTensorOperation,
    CUDA_ADJACENT_ROPE_BF16_NUMERICAL_PROFILE_ID,
    CUDA_AXIAL_ADJACENT_ROPE_BF16_NUMERICAL_PROFILE_ID,
};

const FREQUENCIES: &str = "value.tensor.frequencies";
struct RotaryFamily {
    operation: &'static str,
    profile: &'static str,
    shape: [u64; 2],
    frequency_shape: [u64; 3],
    attributes: BTreeMap<AttributeId, SemanticValue>,
}

struct Probe {
    name: &'static str,
    input: Vec<u16>,
    frequencies: Vec<u32>,
    expected: Vec<u16>,
}

impl ModelFamilyProvider for RotaryFamily {
    type Config = Config;
    fn family_id(&self) -> &ModelFamilyId {
        static ID: OnceLock<ModelFamilyId> = OnceLock::new();
        ID.get_or_init(|| id("family.cuda.tensor.rotary.fixture"))
    }
    fn external_metadata_ids(&self) -> BTreeSet<ExternalModelMetadataId> {
        BTreeSet::from([id("metadata.cuda.tensor.rotary.fixture")])
    }
    fn validate_config_identity(&self, raw: &Value, config: &Config) -> Result<(), VNextError> {
        if [config.rows, config.width] != self.shape
            || serde_json::to_value(config).unwrap() != *raw
        {
            return Err(VNextError::InvalidModelConfig {
                family_id: self.family_id().to_string(),
                field: "shape".into(),
                reason: format!("expected matrix dimensions {:?}", self.shape),
            });
        }
        Ok(())
    }
    fn validated_external_metadata_id(
        &self,
        raw: &Value,
        config: &Config,
    ) -> Result<ExternalModelMetadataId, VNextError> {
        self.validate_config_identity(raw, config)?;
        Ok(id("metadata.cuda.tensor.rotary.fixture"))
    }
    fn parse_config(&self, raw: &Value) -> Result<Config, VNextError> {
        let config =
            serde_json::from_value(raw.clone()).map_err(|e| VNextError::InvalidModelConfig {
                family_id: self.family_id().to_string(),
                field: "config".into(),
                reason: e.to_string(),
            })?;
        self.validate_config_identity(raw, &config)?;
        Ok(config)
    }
    fn weights(&self, _: &Config) -> Result<ModelWeights, VNextError> {
        Ok(ModelWeights::None)
    }
    fn numerical_profiles(&self, _: &Config) -> Result<FamilyNumericalProfiles, VNextError> {
        let profile_id = NumericalProfileId::new(self.profile).unwrap();
        FamilyNumericalProfiles::new(
            self.family_id(),
            ContractVersion::new(1, 0),
            vec![NumericalExecutionProfile {
                id: profile_id.clone(),
                family_id: self.family_id().clone(),
                version: ContractVersion::new(1, 0),
                kv_storage: vec![],
                primary_activation: id(OUTPUT_ID),
                boundaries: BTreeMap::from([(id(OUTPUT_ID), ElementType::Bf16)]),
                states: vec![],
                operations: vec![NumericalOperationContract {
                    operation_id: id(self.operation),
                    version: ContractVersion::new(1, 0),
                    multiplication_type: Some(ElementType::F32),
                    accumulation_type: Some(ElementType::F32),
                    staged_arithmetic: None,
                    composite_arithmetic: None,
                }],
            }],
            vec![profile_id],
        )
    }
    fn semantic_program(
        &self,
        _: &Config,
        _: &NumericalExecutionProfile,
    ) -> Result<ModelProgram, VNextError> {
        ModelProgram::new(
            self.family_id().clone(),
            vec![id(INPUT_ID), id(FREQUENCIES)],
            vec![ProgramBlock {
                id: "block.tensor.rotary".into(),
                nodes: vec![ProgramNode {
                    id: id("node.tensor.rotary"),
                    operation_id: id(self.operation),
                    required_version: ContractVersion::new(1, 0),
                    work: ProgramNodeWorkSpec::Fixed,
                    inputs: vec![id(INPUT_ID), id(FREQUENCIES)],
                    outputs: vec![id(OUTPUT_ID)],
                    attributes: self.attributes.clone(),
                }],
            }],
            vec![],
            vec![],
            vec![id(OUTPUT_ID)],
        )
    }
    fn semantic_metadata(&self, _: &Config) -> Result<ModelSemanticMetadata, VNextError> {
        Ok(ModelSemanticMetadata::TensorComponent)
    }
}

fn frequencies(host: &HostMemoryAccount, shape: [u64; 3], values: &[u32]) -> ManagedHostTensor {
    let mut allocation = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, values.len() * 4)
        .unwrap();
    for (bytes, bits) in allocation.as_mut().chunks_exact_mut(4).zip(values) {
        bytes.copy_from_slice(&bits.to_le_bytes());
    }
    ManagedHostTensor::new(
        id(FREQUENCIES),
        input_spec(shape.to_vec(), ElementType::F32),
        allocation.freeze(),
    )
    .unwrap()
}

fn exercise(probe: RotaryFamily, cases: Vec<Probe>) {
    let config = Config {
        rows: probe.shape[0],
        width: probe.shape[1],
    };
    let runtime = Arc::new(
        CudaDeviceRuntime::new_tensor_eager(CudaTensorRuntimeConfig {
            device: cuda_tensor_runtime_config(0, id("device.cuda.0")).unwrap(),
            usable_memory_bytes: USABLE_BYTES,
            bootstrap_memory_bytes: 1 << 30,
            stream_memory_bytes: 64 << 20,
            maximum_streams: 1,
            maximum_in_flight_per_stream: 1,
            maximum_commands_per_submission: 64,
            opaque_memory_profile: "experimental-unqualified-rotary-smoke-v1".into(),
        })
        .unwrap(),
    );
    let (contracts, providers): (Vec<Box<dyn OperationContract>>, _) =
        if probe.operation == AXIAL_ADJACENT_ROPE_BF16_OPERATION_ID {
            (
                vec![Box::new(axial_adjacent_rope_bf16_contract().unwrap())],
                cuda_vnext_tensor_providers(&runtime, &[CudaTensorOperation::AxialAdjacentRope])
                    .unwrap(),
            )
        } else {
            (
                vec![
                    Box::new(silu_bf16_contract().unwrap()),
                    Box::new(silu_mul_bf16_contract().unwrap()),
                    Box::new(tanh_bf16_contract().unwrap()),
                    Box::new(modulation_scale_bf16_contract().unwrap()),
                    Box::new(gated_residual_bf16_contract().unwrap()),
                    Box::new(layer_norm_bf16_contract().unwrap()),
                    Box::new(head_rms_norm_bf16_contract().unwrap()),
                    Box::new(adjacent_rope_bf16_contract().unwrap()),
                ],
                cuda_vnext_tensor_component_providers(&runtime).unwrap(),
            )
        };
    let registry = OperationRuntimeRegistry::new(contracts, providers).unwrap();
    assert!(cuda_vnext_tensor_component_providers(&runtime).is_err());
    let engine = EngineProviderDescriptor::new(
        id("provider.engine.cuda.tensor.rotary.fixture"),
        ContractVersion::new(1, 0),
        runtime
            .descriptor()
            .runtime_implementation_fingerprint
            .clone(),
        runtime.descriptor().id.clone(),
        runtime.descriptor().capabilities.clone(),
    )
    .unwrap();
    let catalog = registry
        .capability_catalog(runtime.descriptor().clone(), vec![engine])
        .unwrap();
    let frequency_shape = probe.frequency_shape;
    let profile = NumericalProfileId::new(probe.profile).unwrap();
    let family = TypedFamilyRegistration::new(probe)
        .prepare_with_profile(&serde_json::to_value(&config).unwrap(), &profile)
        .unwrap();
    let mut options = ProgramPlanCompileOptions::new(BTreeMap::from([
        (id(INPUT_ID), config.spec()),
        (
            id(FREQUENCIES),
            ProgramTensorSpec {
                dimensions: frequency_shape.to_vec(),
                element_type: ElementType::F32,
                layout: ResolvedTensorLayout::Contiguous,
            },
        ),
    ]))
    .unwrap();
    options.retain_completion_value(id(OUTPUT_ID));
    let compiled = ProgramPlanCompiler::compile(
        &family,
        &catalog,
        &policy(runtime.as_ref()),
        &registry.planning(),
        &options,
    )
    .unwrap();
    let executable = compiled.executable();
    let resources = no_static(runtime.clone(), executable.execution_plan());
    let output_bytes = (config.rows * config.width * 2) as usize;
    let input_bytes = output_bytes + frequency_shape.iter().product::<u64>() as usize * 4;
    let host = HostMemoryAccount::new(
        HostMemoryLimits::new(
            input_bytes + output_bytes,
            HostMemoryClassLimits {
                input_preprocess_bytes: input_bytes,
                output_bytes,
                transfer_staging_bytes: 0,
                weight_backing_bytes: 0,
            },
        )
        .unwrap(),
    );
    let mut executor = PreparedTensorExecutor::new(
        executable.clone(),
        registry.bind_plan(executable).unwrap(),
        resources.clone(),
        host.clone(),
        TensorExecutorConfig::default(),
    )
    .unwrap();
    for case in cases {
        let name = case.name;
        let outputs = executor
            .execute(
                id(format!("run.cuda.rotary.{name}")),
                id(format!("request.cuda.rotary.{name}")),
                vec![
                    super::normalization::managed_input(
                        &host,
                        INPUT_ID,
                        vec![config.rows, config.width],
                        &case.input,
                    ),
                    frequencies(&host, frequency_shape, &case.frequencies),
                ],
            )
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert!(host.owns(outputs[0].bytes()));
        let actual: Vec<_> = outputs[0]
            .bytes()
            .bytes()
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(actual, case.expected, "{name}");
        drop(outputs);
    }
    drop((executor, compiled, registry));
    close_resources(resources);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
    drop(cuda_vnext_tensor_component_providers(&runtime).unwrap());
}

#[test]
#[ignore = "requires exclusive CUDA; managed adjacent RoPE numerical/indexing probes"]
fn managed_cuda_adjacent_rope_batches_heads_fma_and_signed_zero() {
    // Expectations are literals derived before execution. The second case's
    // non-unit frequency is intentional: this contract accepts arbitrary FP32
    // frequency values; production position synthesis is a separate concern.
    let cases = [
        (
            "quadrants",
            [
                0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0, 0x40e0, 0x4100,
            ]
            .repeat(4),
            [0x3f800000, 0, 0, 0x3f800000, 0xbf800000, 0, 0, 0xbf800000],
            [
                0x3f80, 0x4000, 0xc080, 0x4040, 0x40a0, 0x40c0, 0xc100, 0x40e0, 0xbf80, 0xc000,
                0x4080, 0xc040, 0xc0a0, 0xc0c0, 0x4100, 0xc0e0,
            ]
            .repeat(2),
        ),
        (
            "fma_and_zero",
            [0x3f81, 0x3f80, 0, 0x8000, 0x3f81, 0x3f80, 0, 0x8000].repeat(4),
            [
                0x3f7fffff, 0x3f810000, 0x3f800000, 0, 0x3f7fffff, 0x3f810000, 0x3f800000, 0,
            ],
            [0xb381, 0x4001, 0, 0, 0xb381, 0x4001, 0, 0].repeat(4),
        ),
    ];
    exercise(
        RotaryFamily {
            operation: ADJACENT_ROPE_BF16_OPERATION_ID,
            profile: CUDA_ADJACENT_ROPE_BF16_NUMERICAL_PROFILE_ID,
            shape: [4, 8],
            frequency_shape: [2, 2, 2],
            attributes: BTreeMap::from([(id("head_dim"), SemanticValue::Unsigned(4))]),
        },
        cases
            .into_iter()
            .map(|(name, input, frequencies, expected)| Probe {
                name,
                input,
                frequencies: frequencies.to_vec(),
                expected,
            })
            .collect(),
    );
}

#[test]
#[ignore = "requires exclusive CUDA; managed three-axis rotary indexing across batches and heads"]
fn managed_cuda_axial_rope_selects_each_frequency_group_and_resets_each_batch() {
    // Two batches of 2x3x2 THW grids, two heads of width 8, and 1/2/1 pairs.
    // Integer-valued frequencies give exactly representable expected results.
    // NaNs in the padding make accidental reads from a shorter axis observable.
    let mut table = vec![f32::NAN.to_bits(); 3 * 4 * 2];
    let mut expected = Vec::new();
    for t in 0..2 {
        for y in 0..3 {
            for x in 0..2 {
                let mut head = Vec::new();
                for (pair, coord) in [t, y, y, x].into_iter().enumerate() {
                    let c = (2 + 8 * coord + pair) as f32;
                    let s = (1 + 4 * pair + coord) as f32;
                    let offset = 2 * (coord * 4 + pair);
                    table[offset..offset + 2].copy_from_slice(&[c.to_bits(), s.to_bits()]);
                    // The input pair is (1,2). Integer results here are exact in BF16.
                    head.extend(
                        [(c - 2.0 * s), (2.0 * c + s)].map(|v| half::bf16::from_f32(v).to_bits()),
                    );
                }
                expected.extend(head.repeat(2));
            }
        }
    }
    exercise(
        RotaryFamily {
            operation: AXIAL_ADJACENT_ROPE_BF16_OPERATION_ID,
            profile: CUDA_AXIAL_ADJACENT_ROPE_BF16_NUMERICAL_PROFILE_ID,
            shape: [24, 16],
            frequency_shape: [3, 4, 2],
            attributes: [
                ("frames", 2),
                ("height", 3),
                ("width", 2),
                ("temporal_pairs", 1),
                ("vertical_pairs", 2),
                ("head_dim", 8),
            ]
            .into_iter()
            .map(|(k, v)| (id(k), SemanticValue::Unsigned(v)))
            .collect(),
        },
        vec![Probe {
            name: "axial",
            input: [0x3f80, 0x4000].repeat(24 * 8),
            frequencies: table,
            expected: expected.repeat(2),
        }],
    );
}
