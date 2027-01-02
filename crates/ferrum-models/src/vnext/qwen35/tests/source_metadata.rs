//! Composition of model, tokenizer and weight metadata.

use ferrum_runtime::ModelArtifactSourceRole;

use super::*;

use super::super::sources::compose_safetensors_hf_config;

fn source_bundle_with_weight_config(
    semantic_config: &serde_json::Value,
    weight_config: &serde_json::Value,
) -> ProductionModelSourceBundle {
    let root = tempfile::tempdir().unwrap().keep();
    let semantic = root.join("semantic");
    let tokenizer = root.join("tokenizer");
    let weights = root.join("weights");
    std::fs::create_dir_all(&semantic).unwrap();
    std::fs::create_dir_all(&tokenizer).unwrap();
    std::fs::create_dir_all(&weights).unwrap();
    std::fs::write(
        semantic.join("config.json"),
        serde_json::to_vec(semantic_config).unwrap(),
    )
    .unwrap();
    std::fs::write(tokenizer.join("tokenizer.json"), br#"{"version":"1.0"}"#).unwrap();
    std::fs::write(
        tokenizer.join("tokenizer_config.json"),
        br#"{"chat_template":"fixture"}"#,
    )
    .unwrap();
    std::fs::write(
        weights.join("config.json"),
        serde_json::to_vec(weight_config).unwrap(),
    )
    .unwrap();
    std::fs::write(weights.join("model.safetensors"), b"fixture-weights").unwrap();
    let original = |location: &str| OriginalModelSource {
        kind: ModelSourceKind::LocalDirectory,
        location: location.to_owned(),
        requested_revision: None,
    };
    ProductionModelSourceBundle::open(
        &semantic,
        &tokenizer,
        ProductionWeightArtifact::safetensors_directory(&weights),
        OriginalModelSources {
            semantic: original("semantic"),
            tokenizer: original("tokenizer"),
            weights: original("weights"),
        },
    )
    .unwrap()
}

#[test]
fn semantic_preflight_precedes_safetensors_archive_open() {
    let root = tempfile::tempdir().unwrap();
    std::fs::write(
        root.path().join("config.json"),
        br#"{
                "architectures":["Qwen3_5MoeForConditionalGeneration"],
                "model_type":"qwen3_5_moe",
                "text_config":{"model_type":"unsupported_nested_layout"}
            }"#,
    )
    .unwrap();
    std::fs::write(root.path().join("tokenizer.json"), br#"{"version":"1.0"}"#).unwrap();
    std::fs::write(
        root.path().join("model.safetensors"),
        b"not-a-safetensors-archive",
    )
    .unwrap();
    let original = OriginalModelSource {
        kind: ModelSourceKind::LocalDirectory,
        location: root.path().display().to_string(),
        requested_revision: None,
    };
    let sources = Arc::new(
        ProductionModelSourceBundle::open(
            root.path(),
            root.path(),
            ProductionWeightArtifact::safetensors_directory(root.path()),
            OriginalModelSources {
                semantic: original.clone(),
                tokenizer: original.clone(),
                weights: original,
            },
        )
        .unwrap(),
    );

    let error = match prepare_from_sources(sources) {
        Ok(_) => panic!("invalid nested semantics unexpectedly reached preparation"),
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("unsupported Qwen3.5 text model_type"),
        "{error}"
    );
    assert!(!error.contains("safetensors archive"), "{error}");
}

#[test]
fn safetensors_physical_quantization_metadata_is_separate_from_semantics() {
    let semantic = serde_json::json!({
        "model_type": "qwen3_5_moe",
        "text_config": {"model_type": "qwen3_5_moe_text"}
    });
    let quantization = serde_json::json!({
        "quant_method": "gptq",
        "bits": 4,
        "group_size": 128,
        "desc_act": false,
        "sym": true
    });
    let bundle = source_bundle_with_weight_config(
        &semantic,
        &serde_json::json!({"quantization_config": quantization}),
    );
    let composed = compose_safetensors_hf_config(&bundle).unwrap();
    assert_eq!(composed["quantization_config"], quantization);
    assert!(semantic.get("quantization_config").is_none());
    assert!(bundle
        .fingerprint(ModelArtifactSourceRole::Weights, "config.json")
        .is_some());
}

#[test]
fn conflicting_semantic_and_physical_quantization_metadata_fails_closed() {
    let semantic = serde_json::json!({
        "model_type": "qwen3_5_moe",
        "quantization_config": {
            "quant_method": "gptq", "bits": 4, "group_size": 64,
            "desc_act": false, "sym": true
        },
        "text_config": {"model_type": "qwen3_5_moe_text"}
    });
    let bundle = source_bundle_with_weight_config(
        &semantic,
        &serde_json::json!({
            "quantization_config": {
                "quant_method": "gptq", "bits": 4, "group_size": 128,
                "desc_act": false, "sym": true
            }
        }),
    );
    assert!(compose_safetensors_hf_config(&bundle)
        .unwrap_err()
        .contains("values differ"));
}
