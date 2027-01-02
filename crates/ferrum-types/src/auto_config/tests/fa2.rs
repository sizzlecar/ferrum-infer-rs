use super::*;

#[test]
fn source_fa2_is_rejected_even_when_legacy_feature_is_compiled() {
    let err = m3(
        &[("FERRUM_FA2_SOURCE", "1")],
        CompiledKernelFeatures::m3_fast_path_with_source_fa2(),
    )
    .resolve()
    .unwrap_err();

    match err {
        AutoConfigError::InvalidOverride { key, reason } => {
            assert_eq!(key, "FERRUM_FA2_SOURCE");
            assert!(reason.contains("native operator artifact"));
        }
        AutoConfigError::UnsupportedCombination { .. } => {
            panic!("expected invalid FERRUM_FA2_SOURCE override")
        }
    }
}

#[test]
fn source_fa2_is_rejected_when_not_compiled() {
    expect_invalid_key(&[("FERRUM_FA2_SOURCE", "1")], "FERRUM_FA2_SOURCE");
}

#[test]
fn fa2_native_artifact_typed_config_is_recorded_without_selecting_runtime_path() {
    let resolved = m3(
        &[
            (
                FA2_NATIVE_MANIFEST_KEY,
                "/tmp/native/fa2/native_operator_manifest.json",
            ),
            (
                FA2_NATIVE_ARTIFACT_KEY,
                "/tmp/native/fa2/libferrum_native_fa2.a",
            ),
            (
                FA2_NATIVE_SOURCE_SHA256_KEY,
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            ),
            (
                FA2_NATIVE_INPUTS_SHA256_KEY,
                "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            ),
        ],
        CompiledKernelFeatures::m3_fast_path_with_native_fa2_artifact(),
    )
    .resolve()
    .unwrap();

    let decisions: BTreeMap<_, _> = resolved
        .decisions
        .iter()
        .map(|decision| (decision.selection.as_str(), decision.selected.as_str()))
        .collect();
    assert_eq!(decisions["fa2_native_operator_artifact"], "configured");
    assert_eq!(
        decisions["fa2_native_operator_runtime_selection"],
        "not_selected"
    );
    assert_ne!(decisions["attention_prefill_mixed_backend"], "fa2_native");
    assert!(resolved
        .runtime_config
        .entries
        .iter()
        .any(|entry| entry.key == FA2_NATIVE_MANIFEST_KEY
            && entry.source == RuntimeConfigSource::Env));
}

#[test]
fn fa2_native_runtime_selection_is_explicit_when_not_configured() {
    let resolved = m3(&[], CompiledKernelFeatures::m3_fast_path_without_fa2())
        .resolve()
        .unwrap();
    let decision = resolved
        .decisions
        .iter()
        .find(|decision| decision.selection == "fa2_native_operator_runtime_selection")
        .unwrap();
    assert_eq!(decision.selected, "not_configured");
    assert!(decision.rejected.iter().any(|candidate| {
        candidate.value == "selected"
            && candidate
                .reason
                .contains("artifact-selected actual model smoke")
    }));
}

#[test]
fn fa2_native_artifact_requires_manifest_artifact_pair_and_valid_pins() {
    expect_invalid_key(
        &[(
            FA2_NATIVE_MANIFEST_KEY,
            "/tmp/native/fa2/native_operator_manifest.json",
        )],
        FA2_NATIVE_ARTIFACT_KEY,
    );
    expect_invalid_key(
        &[(
            FA2_NATIVE_ARTIFACT_KEY,
            "/tmp/native/fa2/libferrum_native_fa2.a",
        )],
        FA2_NATIVE_MANIFEST_KEY,
    );
    expect_invalid_key(
        &[
            (
                FA2_NATIVE_MANIFEST_KEY,
                "/tmp/native/fa2/native_operator_manifest.json",
            ),
            (
                FA2_NATIVE_ARTIFACT_KEY,
                "/tmp/native/fa2/libferrum_native_fa2.a",
            ),
            (FA2_NATIVE_SOURCE_SHA256_KEY, "not-a-sha"),
        ],
        FA2_NATIVE_SOURCE_SHA256_KEY,
    );
    expect_invalid_key(
        &[(
            FA2_NATIVE_INPUTS_SHA256_KEY,
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        )],
        FA2_NATIVE_INPUTS_SHA256_KEY,
    );
}

#[test]
fn fa2_native_artifact_requires_linked_binary_capability() {
    expect_invalid_key(
        &[
            (
                FA2_NATIVE_MANIFEST_KEY,
                "/tmp/native/fa2/native_operator_manifest.json",
            ),
            (
                FA2_NATIVE_ARTIFACT_KEY,
                "/tmp/native/fa2/libferrum_native_fa2.a",
            ),
        ],
        FA2_NATIVE_MANIFEST_KEY,
    );
}

#[test]
fn fa2_native_artifact_requires_linked_binary_metadata() {
    let mut features = CompiledKernelFeatures::m3_fast_path_without_fa2();
    features.fa2_native_operator_artifact = true;

    let err = m3(
        &[
            (
                FA2_NATIVE_MANIFEST_KEY,
                "/tmp/native/fa2/native_operator_manifest.json",
            ),
            (
                FA2_NATIVE_ARTIFACT_KEY,
                "/tmp/native/fa2/libferrum_native_fa2.a",
            ),
        ],
        features,
    )
    .resolve()
    .unwrap_err();
    match err {
        AutoConfigError::InvalidOverride { key, reason } => {
            assert_eq!(key, FA2_NATIVE_MANIFEST_KEY);
            assert!(reason.contains("missing build metadata"));
        }
        other => panic!("expected invalid override, got {other:?}"),
    }
}

#[test]
fn fa2_native_artifact_must_match_linked_binary_metadata() {
    let features = CompiledKernelFeatures::m3_fast_path_with_native_fa2_artifact();
    expect_invalid_key_with_features(
        &[
            (
                FA2_NATIVE_MANIFEST_KEY,
                "/tmp/native/fa2/other_manifest.json",
            ),
            (
                FA2_NATIVE_ARTIFACT_KEY,
                "/tmp/native/fa2/libferrum_native_fa2.a",
            ),
        ],
        FA2_NATIVE_MANIFEST_KEY,
        features.clone(),
    );
    expect_invalid_key_with_features(
        &[
            (
                FA2_NATIVE_MANIFEST_KEY,
                "/tmp/native/fa2/native_operator_manifest.json",
            ),
            (
                FA2_NATIVE_ARTIFACT_KEY,
                "/tmp/native/fa2/libferrum_native_other.a",
            ),
        ],
        FA2_NATIVE_ARTIFACT_KEY,
        features.clone(),
    );
    expect_invalid_key_with_features(
        &[
            (
                FA2_NATIVE_MANIFEST_KEY,
                "/tmp/native/fa2/native_operator_manifest.json",
            ),
            (
                FA2_NATIVE_ARTIFACT_KEY,
                "/tmp/native/fa2/libferrum_native_fa2.a",
            ),
            (
                FA2_NATIVE_SOURCE_SHA256_KEY,
                "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
            ),
        ],
        FA2_NATIVE_SOURCE_SHA256_KEY,
        features.clone(),
    );
    expect_invalid_key_with_features(
        &[
            (
                FA2_NATIVE_MANIFEST_KEY,
                "/tmp/native/fa2/native_operator_manifest.json",
            ),
            (
                FA2_NATIVE_ARTIFACT_KEY,
                "/tmp/native/fa2/libferrum_native_fa2.a",
            ),
            (
                FA2_NATIVE_INPUTS_SHA256_KEY,
                "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
            ),
        ],
        FA2_NATIVE_INPUTS_SHA256_KEY,
        features,
    );
}

#[test]
fn fa2_native_artifact_requires_cuda_backend() {
    let hardware = cpu_hardware_with_features(CompiledKernelFeatures::m3_fast_path_without_fa2());
    expect_invalid_key_with_hardware(
        &[
            (
                FA2_NATIVE_MANIFEST_KEY,
                "/tmp/native/fa2/native_operator_manifest.json",
            ),
            (
                FA2_NATIVE_ARTIFACT_KEY,
                "/tmp/native/fa2/libferrum_native_fa2.a",
            ),
        ],
        FA2_NATIVE_MANIFEST_KEY,
        hardware,
    );
}
