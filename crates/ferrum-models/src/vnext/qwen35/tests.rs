mod derived_fp8;
mod fixtures;
mod gguf;
mod moe;
mod mtp;
mod program_contract;
mod quantization;
mod single_file;
mod source_metadata;
mod visual_prompt;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ferrum_runtime::{
    gated_delta_recurrent_attention_contract, ModelSourceKind, OperationContract,
    OriginalModelSource, OriginalModelSources,
};
use half::{bf16, f16};
use safetensors::tensor::{serialize_to_file, Dtype, TensorView};

use crate::vnext::test_support::{prepare_product_fixture, PrepareFamilyFixture};
use crate::vnext::PreparedProductionModel;

use super::*;
pub(super) use fixtures::test_dense_gguf_config;
use fixtures::*;

fn prepare_from_model_dir(model_dir: &Path) -> ferrum_types::Result<PreparedProductionModel> {
    prepare_product_fixture(define_from_model_dir(model_dir)?)
}

fn prepare_from_sources(
    sources: Arc<ProductionModelSourceBundle>,
) -> ferrum_types::Result<PreparedProductionModel> {
    prepare_product_fixture(define_from_sources(sources)?)
}

const QWEN38_AWQ_INT4_CONFIG: &[u8] =
    include_bytes!("../../../tests/fixtures/qwen38_awq_int4_config.contract.json");
const QWEN38_FP8_CONFIG: &[u8] =
    include_bytes!("../../../tests/fixtures/qwen38_fp8_config.contract.json");
const QWEN38_FP8_BAD_RECIPE: &[u8] =
    include_bytes!("../../../tests/fixtures/qwen38_fp8_config.bad-recipe.json");

#[test]
fn safetensors_programs_keep_the_portable_f16_operation_profile() {
    for config in [test_config(), test_moe_gptq_config()] {
        let is_moe = Qwen35TextConfig::from_hf_config_value(&config.hf_config)
            .unwrap()
            .is_moe();
        let prepared = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
            .prepare_fixture(&serde_json::to_value(config).unwrap())
            .unwrap();
        let operation_ids = prepared.program().blocks()[0]
            .nodes
            .iter()
            .map(|node| node.operation_id.as_str())
            .collect::<Vec<_>>();

        for (operation_id, expected_count) in [
            (TOKEN_EMBEDDING_OPERATION_ID, 1),
            (GATED_DELTA_RECURRENT_ATTENTION_OPERATION_ID, 3),
            (CAUSAL_PAGED_ATTENTION_OPERATION_ID, 1),
            (RMS_NORM_OPERATION_ID, 5),
            (RESIDUAL_ADD_OPERATION_ID, 4),
            (LAST_TOKEN_DENSE_LINEAR_OPERATION_ID, 1),
            (LAST_TOKEN_MASKED_ARGMAX_OPERATION_ID, 1),
        ] {
            assert_eq!(
                operation_ids
                    .iter()
                    .filter(|candidate| **candidate == operation_id)
                    .count(),
                expected_count,
                "unexpected {operation_id} count for {:?}",
                prepared.stored_weight_schema().unwrap().format_id
            );
        }
        assert_eq!(
            operation_ids
                .iter()
                .filter(|candidate| {
                    **candidate
                        == if is_moe {
                            ROUTED_SHARED_SWIGLU_MOE_OPERATION_ID
                        } else {
                            DENSE_SWIGLU_OPERATION_ID
                        }
                })
                .count(),
            4
        );
        for forbidden in [
            TOKEN_EMBEDDING_F32_MASTER_OPERATION_ID,
            GATED_DELTA_RECURRENT_ATTENTION_F32_MASTER_OPERATION_ID,
            CAUSAL_PAGED_ATTENTION_F32_MASTER_OPERATION_ID,
            RMS_NORM_F32_TO_F16_OPERATION_ID,
            RMS_NORM_F32_OPERATION_ID,
            RESIDUAL_ADD_F32_F16_OPERATION_ID,
            LAST_TOKEN_DENSE_LINEAR_F32_OPERATION_ID,
            LAST_TOKEN_MASKED_ARGMAX_F32_OPERATION_ID,
        ] {
            assert!(
                !operation_ids.contains(&forbidden),
                "safetensors program leaked F32-master operation {forbidden}"
            );
        }
    }
}

#[test]
fn int8_kv_profiles_preserve_recurrent_state_and_close_the_attention_program() {
    use ferrum_runtime::NumericalExecutionPolicy;
    let registration = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap());
    for config in [
        test_config(),
        test_dense_gguf_config(),
        test_moe_gptq_config(),
    ] {
        let definition = registration
            .define(&serde_json::to_value(config).unwrap())
            .unwrap();
        let profiles = definition.numerical_profiles();
        let f16 = profiles
            .candidates(&NumericalExecutionPolicy::Auto, KvStorageFormat::F16)
            .unwrap()[0];
        let int8 = profiles
            .candidates(
                &NumericalExecutionPolicy::Auto,
                KvStorageFormat::Int8PerTokenHeadF32ScaleV1,
            )
            .unwrap()[0];
        assert_eq!(f16.boundaries, int8.boundaries);
        let recurrent = |p: &NumericalExecutionProfile| {
            p.states
                .iter()
                .filter(|s| s.capacity_demand == StateCapacityDemand::FixedPerScope)
                .cloned()
                .collect::<Vec<_>>()
        };
        assert_eq!(recurrent(f16), recurrent(int8));
        assert_ne!(f16.fingerprint().unwrap(), int8.fingerprint().unwrap());
        let prepared = registration.prepare(&definition, &int8.id).unwrap();
        int8.validate_program(prepared.program()).unwrap();
        for declaration in &int8.kv_storage {
            let payload = prepared
                .program()
                .states()
                .iter()
                .find(|s| &s.id == declaration.payload_state())
                .unwrap();
            let scale = prepared
                .program()
                .states()
                .iter()
                .find(|s| Some(&s.id) == declaration.scale_state())
                .unwrap();
            let node = prepared
                .program()
                .blocks()
                .iter()
                .flat_map(|b| &b.nodes)
                .find(|n| n.inputs.contains(&payload.value_id))
                .unwrap();
            assert_eq!(node.inputs[8], payload.value_id);
            assert_eq!(node.inputs[9], scale.value_id);
            assert_eq!(payload.tensor.element_type, ElementType::I8);
            assert_eq!(scale.tensor.element_type, ElementType::F32);
            assert_eq!(payload.checkpoint, scale.checkpoint);
            assert!(
                node.operation_id.as_str() == CAUSAL_PAGED_ATTENTION_INT8_KV_OPERATION_ID
                    || node.operation_id.as_str()
                        == CAUSAL_PAGED_ATTENTION_F32_MASTER_INT8_KV_OPERATION_ID
            );
        }
    }
}

#[test]
fn same_native_quantized_source_prepares_explicit_f16_and_f32_master_graphs() {
    use ferrum_runtime::{NumericalExecutionPolicy, NumericalProfileId};
    let registration = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap());
    let mut config = test_dense_gguf_config();
    for weight in config
        .weights
        .iter_mut()
        .filter(|weight| weight.role == "mlp_down")
    {
        weight.source_encoding =
            FamilyWeightSourceEncoding::BlockQuantized(BlockQuantizationSpec {
                format_id: QuantizationFormatId::new(
                    block_quantization_format(GgmlDType::Q8_0).unwrap(),
                )
                .unwrap(),
                logical_values_per_block: 32,
                bytes_per_block: 34,
            });
    }
    let raw = serde_json::to_value(config).unwrap();
    let definition = registration.define(&raw).unwrap();
    let f16_id = NumericalProfileId::new(F16_NUMERICAL_PROFILE_ID).unwrap();
    let f32_id = NumericalProfileId::new(F32_MASTER_NUMERICAL_PROFILE_ID).unwrap();
    let f16 = registration.prepare(&definition, &f16_id).unwrap();
    let f32 = registration.prepare(&definition, &f32_id).unwrap();
    assert_eq!(
        f16.stored_weight_schema().unwrap(),
        f32.stored_weight_schema().unwrap()
    );
    assert_eq!(
        f16.stored_weight_schema().unwrap().components,
        definition.stored_weight_schema().unwrap().components
    );
    assert_eq!(f16.canonical_config(), f32.canonical_config());
    assert_eq!(f16.config_fingerprint(), f32.config_fingerprint());
    assert_ne!(
        f16.program().fingerprint().unwrap(),
        f32.program().fingerprint().unwrap()
    );
    assert_ne!(f16.fingerprint().unwrap(), f32.fingerprint().unwrap());
    assert_eq!(
        f16.numerical_profile().activation_type().unwrap(),
        ElementType::F16
    );
    assert_eq!(
        f32.numerical_profile().activation_type().unwrap(),
        ElementType::F32
    );
    // F32-master retains F16 FFN/KV/conv plus FP32 delta state, as before.
    assert_eq!(f16.program().states(), f32.program().states());
    for profile in [f16.numerical_profile(), f32.numerical_profile()] {
        assert_eq!(
            profile.boundaries[&value_id("value.layer.0.mlp").unwrap()],
            ElementType::F16
        );
        assert_eq!(
            profile.boundaries[&value_id("value.output.greedy_token").unwrap()],
            ElementType::U32
        );
    }
    let catalog = definition.numerical_profiles();
    assert_eq!(
        catalog
            .candidates(
                &NumericalExecutionPolicy::Auto,
                ferrum_types::KvStorageFormat::F16
            )
            .unwrap()
            .iter()
            .map(|p| &p.id)
            .collect::<Vec<_>>(),
        [&f32_id]
    );
    assert_eq!(
        catalog
            .candidates(
                &NumericalExecutionPolicy::Require(f16_id.clone()),
                ferrum_types::KvStorageFormat::F16
            )
            .unwrap()[0]
            .id,
        f16_id
    );
}

#[test]
fn container_alone_does_not_change_the_numerical_contract() {
    use ferrum_runtime::NumericalExecutionPolicy;
    let registration = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap());
    for abi in [
        RecurrentWeightAbi::LogRateGrouped,
        RecurrentWeightAbi::NegativeRateInterleaved,
    ] {
        let mut config = test_config();
        config.recurrent_weight_abi = abi;
        let safetensors = registration
            .define(&serde_json::to_value(&config).unwrap())
            .unwrap();
        config.weight_format = FamilyWeightFormat::GgufNative;
        // Each container has its own source names. Keep encoding, shape,
        // roles and recurrent parameterization identical across adapters.
        for weight in &mut config.weights {
            weight.external_name =
                ferrum_to_gguf_with_arch("qwen35", &weight.external_name).unwrap();
        }
        let gguf = registration
            .define(&serde_json::to_value(&config).unwrap())
            .unwrap();
        assert_ne!(
            gguf.stored_weight_schema().unwrap().format_id,
            safetensors.stored_weight_schema().unwrap().format_id
        );
        let gguf_profiles = gguf.numerical_profiles();
        let safetensors_profiles = safetensors.numerical_profiles();
        let shared_ids = [
            F16_NUMERICAL_PROFILE_ID,
            F16_INT8_KV_NUMERICAL_PROFILE_ID,
            F32_MASTER_NUMERICAL_PROFILE_ID,
            F32_MASTER_INT8_KV_NUMERICAL_PROFILE_ID,
        ]
        .into_iter()
        .map(str::to_owned)
        .collect::<BTreeSet<_>>();
        let profile_ids = |catalog: &FamilyNumericalProfiles| {
            catalog
                .profiles()
                .iter()
                .map(|profile| profile.id.as_str().to_owned())
                .collect::<BTreeSet<_>>()
        };
        assert_eq!(profile_ids(gguf_profiles), shared_ids);
        let mut safetensors_ids = shared_ids.clone();
        safetensors_ids.insert(F16_VISUAL_PROMPT_NUMERICAL_PROFILE_ID.to_owned());
        assert_eq!(profile_ids(safetensors_profiles), safetensors_ids);
        assert_eq!(gguf_profiles.version(), safetensors_profiles.version());
        assert_eq!(
            gguf_profiles.auto_preference(),
            safetensors_profiles.auto_preference()
        );
        for id in shared_ids {
            let id = id.parse().unwrap();
            assert_eq!(
                gguf_profiles.resolve(&id).unwrap(),
                safetensors_profiles.resolve(&id).unwrap()
            );
        }
        // Visual prompting is a separately declared dense-safetensors
        // capability. It cannot change any shared contract or Auto choice.
        let visual_id = F16_VISUAL_PROMPT_NUMERICAL_PROFILE_ID.parse().unwrap();
        assert!(gguf_profiles.resolve(&visual_id).is_err());
        assert!(!safetensors_profiles.auto_preference().contains(&visual_id));
        let visual = registration.prepare(&safetensors, &visual_id).unwrap();
        assert_eq!(
            visual.numerical_profile(),
            safetensors_profiles.resolve(&visual_id).unwrap()
        );
        for candidate in gguf
            .numerical_profiles()
            .candidates(
                &NumericalExecutionPolicy::Auto,
                ferrum_types::KvStorageFormat::F16,
            )
            .unwrap()
        {
            let first = registration.prepare(&gguf, &candidate.id).unwrap();
            let second = registration.prepare(&safetensors, &candidate.id).unwrap();
            // Source-specific packing and normalization bindings remain
            // distinct; the operation/state precision contracts do not.
            assert_eq!(first.numerical_profile(), second.numerical_profile());
            assert_eq!(first.program().states(), second.program().states());
            let operations = |program: &ModelProgram| {
                program
                    .blocks()
                    .iter()
                    .flat_map(|block| &block.nodes)
                    .map(|node| (node.operation_id.clone(), node.required_version))
                    .collect::<Vec<_>>()
            };
            assert_eq!(operations(first.program()), operations(second.program()));
        }
    }
}

#[test]
fn dense_gguf_program_uses_the_f32_master_operation_profile() {
    let config = test_dense_gguf_config();
    let prepared = TypedFamilyRegistration::new(Qwen35FamilyProvider::new().unwrap())
        .prepare_fixture(&serde_json::to_value(config).unwrap())
        .unwrap();
    let operation_ids = prepared.program().blocks()[0]
        .nodes
        .iter()
        .map(|node| node.operation_id.as_str())
        .collect::<Vec<_>>();

    for (operation_id, expected_count) in [
        (TOKEN_EMBEDDING_F32_MASTER_OPERATION_ID, 1),
        (GATED_DELTA_RECURRENT_ATTENTION_F32_MASTER_OPERATION_ID, 3),
        (CAUSAL_PAGED_ATTENTION_F32_MASTER_OPERATION_ID, 1),
        (RMS_NORM_F32_TO_F16_OPERATION_ID, 4),
        (DENSE_SWIGLU_OPERATION_ID, 4),
        (RESIDUAL_ADD_F32_F16_OPERATION_ID, 4),
        (RMS_NORM_F32_OPERATION_ID, 1),
        (LAST_TOKEN_DENSE_LINEAR_F32_OPERATION_ID, 1),
        (LAST_TOKEN_MASKED_ARGMAX_F32_OPERATION_ID, 1),
    ] {
        assert_eq!(
            operation_ids
                .iter()
                .filter(|candidate| **candidate == operation_id)
                .count(),
            expected_count,
            "unexpected {operation_id} count"
        );
    }
    for forbidden in [
        TOKEN_EMBEDDING_OPERATION_ID,
        GATED_DELTA_RECURRENT_ATTENTION_OPERATION_ID,
        CAUSAL_PAGED_ATTENTION_OPERATION_ID,
        RMS_NORM_OPERATION_ID,
        RESIDUAL_ADD_OPERATION_ID,
        LAST_TOKEN_DENSE_LINEAR_OPERATION_ID,
        LAST_TOKEN_MASKED_ARGMAX_OPERATION_ID,
    ] {
        assert!(
            !operation_ids.contains(&forbidden),
            "GGUF dense program leaked F16 operation {forbidden}"
        );
    }
}
