//! Dependency proof rejection, publication ordering and per-unit invalidation.

use super::super::dependencies::observed_dependency_set_sha256;
use super::*;

#[test]
fn rejects_incomplete_or_undeclared_depfiles_before_cache_publish() {
    for (name, mode) in [
        ("missing-header", FakeDepfileMode::MissingDeclaredHeader),
        ("undeclared-external", FakeDepfileMode::UndeclaredExternal),
    ] {
        let root = tempfile::tempdir().unwrap();
        let (source_root, definition_path) = write_fixture(root.path());
        let plan_path = root.path().join("source-build.plan.json");
        lock_native_operator_source_definition(&definition_path, &source_root, &plan_path).unwrap();
        let fake_cuda = write_fake_nvcc_with_mode(root.path(), mode);
        let output_dir = root.path().join(name);
        let object_cache_dir = root.path().join("object-cache");

        let error = run_native_operator_source_build(&NativeOperatorSourceBuildRequest {
            plan_path,
            source_root,
            output_dir: output_dir.clone(),
            compute_capability: "sm_89".to_string(),
            builder_sha: "7".repeat(40),
            nvcc_path: fake_cuda.nvcc,
            cuda_toolkit_root: fake_cuda.root,
            ccbin_path: fake_cuda.ccbin.clone(),
            ar_path: PathBuf::from("/usr/bin/ar"),
            nvcc_threads: 2,
            object_cache_dir: object_cache_dir.clone(),
            plan_only: false,
        })
        .unwrap_err();

        assert!(matches!(
            error,
            NativeOperatorBuilderError::SourceBuildRejected { .. }
        ));
        let receipt: NativeOperatorSourceBuildReceipt =
            read_json(&output_dir.join("source-build.receipt.json")).unwrap();
        assert!(receipt
            .failure_class
            .as_deref()
            .is_some_and(|failure| failure.starts_with("dependency_validation_failed:")));
        assert_eq!(
            receipt.commands[0].object_cache_status,
            Some(NativeOperatorSourceObjectCacheStatus::Rejected)
        );
        assert!(receipt.commands[0].object_cache_entry.is_none());
        assert!(
                fs::read_dir(object_cache_dir).unwrap().all(|entry| {
                    entry
                        .is_ok_and(|entry| entry.file_name() == ".host-toolchains")
                }),
                "invalid dependency evidence may cache toolchain inventory but must not publish an object"
            );
    }
}

#[test]
fn rejects_tampered_cached_depfile_proof_before_compiler_start() {
    let root = tempfile::tempdir().unwrap();
    let (source_root, definition_path) = write_fixture(root.path());
    let plan_path = root.path().join("source-build.plan.json");
    lock_native_operator_source_definition(&definition_path, &source_root, &plan_path).unwrap();
    let fake_cuda = write_fake_nvcc(root.path());
    let object_cache_dir = root.path().join("object-cache");
    let request = |name: &str| NativeOperatorSourceBuildRequest {
        plan_path: plan_path.clone(),
        source_root: source_root.clone(),
        output_dir: root.path().join(name),
        compute_capability: "sm_89".to_string(),
        builder_sha: "7".repeat(40),
        nvcc_path: fake_cuda.nvcc.clone(),
        cuda_toolkit_root: fake_cuda.root.clone(),
        ccbin_path: fake_cuda.ccbin.clone(),
        ar_path: PathBuf::from("/usr/bin/ar"),
        nvcc_threads: 2,
        object_cache_dir: object_cache_dir.clone(),
        plan_only: false,
    };

    let cold = run_native_operator_source_build(&request("cold")).unwrap();
    let cache_entry = PathBuf::from(
        cold.commands[0]
            .object_cache_entry
            .as_deref()
            .expect("published object records its cache entry"),
    );
    let proof_dir = cache_entry.join("dependency-proof");
    fs::write(
        proof_dir.join("dependency.d"),
        "forged.o: kernels/marlin.cu\n",
    )
    .unwrap();

    let error = run_native_operator_source_build(&request("tampered")).unwrap_err();
    assert!(matches!(
        error,
        NativeOperatorBuilderError::SourceBuildRejected { .. }
    ));
    let receipt: NativeOperatorSourceBuildReceipt =
        read_json(&root.path().join("tampered/source-build.receipt.json")).unwrap();
    assert!(receipt
        .failure_class
        .as_deref()
        .is_some_and(|failure| failure.starts_with("cached_dependency_proof_failed:")));
    assert_eq!(
        fs::read_to_string(&fake_cuda.compile_counter)
            .unwrap()
            .lines()
            .count(),
        1,
        "tampered cache proof must reject before another compiler starts"
    );
}

#[test]
fn rejects_tampered_cached_compiler_depfile_before_compiler_start() {
    let root = tempfile::tempdir().unwrap();
    let (source_root, definition_path) = write_fixture(root.path());
    let plan_path = root.path().join("source-build.plan.json");
    lock_native_operator_source_definition(&definition_path, &source_root, &plan_path).unwrap();
    let fake_cuda = write_fake_nvcc(root.path());
    let object_cache_dir = root.path().join("object-cache");
    let request = |name: &str| NativeOperatorSourceBuildRequest {
        plan_path: plan_path.clone(),
        source_root: source_root.clone(),
        output_dir: root.path().join(name),
        compute_capability: "sm_89".to_string(),
        builder_sha: "7".repeat(40),
        nvcc_path: fake_cuda.nvcc.clone(),
        cuda_toolkit_root: fake_cuda.root.clone(),
        ccbin_path: fake_cuda.ccbin.clone(),
        ar_path: PathBuf::from("/usr/bin/ar"),
        nvcc_threads: 2,
        object_cache_dir: object_cache_dir.clone(),
        plan_only: false,
    };

    let cold = run_native_operator_source_build(&request("cold")).unwrap();
    let cache_entry = PathBuf::from(
        cold.commands[0]
            .object_cache_entry
            .as_deref()
            .expect("published object records its cache entry"),
    );
    let proof_path = cache_entry.join("dependency-proof/proof.json");
    let compiler_depfile_path = cache_entry.join("dependency-proof/compiler-dependency.raw.d");
    let mut proof: NativeOperatorObjectDependencyProof = read_json(&proof_path).unwrap();
    let backend_binding = proof
        .depfile_bindings
        .iter_mut()
        .find(|binding| {
            binding.dependency.domain == NativeOperatorDependencyDomain::BackendToolchain
        })
        .expect("fixture depfile contains a backend toolchain dependency");
    let original_producer = backend_binding.producer_path.clone();
    let forged_producer =
        original_producer.replace("/bin/../include/cuda.h", "/forged/include/cuda.h");
    assert_ne!(forged_producer, original_producer);
    backend_binding.producer_path = forged_producer.clone();
    let compiler_raw = fs::read_to_string(&compiler_depfile_path)
        .unwrap()
        .replace(&original_producer, &forged_producer);
    proof.compiler_depfile_sha256 = sha256_bytes(compiler_raw.as_bytes());
    fs::write(&compiler_depfile_path, compiler_raw).unwrap();
    write_json(&proof_path, &proof).unwrap();

    let error = run_native_operator_source_build(&request("tampered")).unwrap_err();
    assert!(matches!(
        error,
        NativeOperatorBuilderError::SourceBuildRejected { .. }
    ));
    let receipt: NativeOperatorSourceBuildReceipt =
        read_json(&root.path().join("tampered/source-build.receipt.json")).unwrap();
    assert!(receipt
        .failure_class
        .as_deref()
        .is_some_and(|failure| failure.starts_with("cached_dependency_proof_failed:")));
    assert_eq!(
        fs::read_to_string(&fake_cuda.compile_counter)
            .unwrap()
            .lines()
            .count(),
        1,
        "tampered compiler depfile must reject before another compiler starts"
    );
}

#[test]
fn rejects_partial_cached_dependency_proof_before_compiler_start() {
    let root = tempfile::tempdir().unwrap();
    let (source_root, definition_path) = write_fixture(root.path());
    let plan_path = root.path().join("source-build.plan.json");
    lock_native_operator_source_definition(&definition_path, &source_root, &plan_path).unwrap();
    let fake_cuda = write_fake_nvcc(root.path());
    let object_cache_dir = root.path().join("object-cache");
    let request = |name: &str| NativeOperatorSourceBuildRequest {
        plan_path: plan_path.clone(),
        source_root: source_root.clone(),
        output_dir: root.path().join(name),
        compute_capability: "sm_89".to_string(),
        builder_sha: "7".repeat(40),
        nvcc_path: fake_cuda.nvcc.clone(),
        cuda_toolkit_root: fake_cuda.root.clone(),
        ccbin_path: fake_cuda.ccbin.clone(),
        ar_path: PathBuf::from("/usr/bin/ar"),
        nvcc_threads: 2,
        object_cache_dir: object_cache_dir.clone(),
        plan_only: false,
    };

    let cold = run_native_operator_source_build(&request("cold")).unwrap();
    let cache_entry = PathBuf::from(
        cold.commands[0]
            .object_cache_entry
            .as_deref()
            .expect("published object records its cache entry"),
    );
    fs::remove_file(cache_entry.join("dependency-proof/proof.json")).unwrap();

    let error = run_native_operator_source_build(&request("partial")).unwrap_err();
    assert!(matches!(
        error,
        NativeOperatorBuilderError::SourceBuildRejected { .. }
    ));
    let receipt: NativeOperatorSourceBuildReceipt =
        read_json(&root.path().join("partial/source-build.receipt.json")).unwrap();
    assert!(receipt
        .failure_class
        .as_deref()
        .is_some_and(|failure| failure.starts_with("cached_dependency_proof_failed:")));
    assert_eq!(
        fs::read_to_string(&fake_cuda.compile_counter)
            .unwrap()
            .lines()
            .count(),
        1,
        "partial proof publication must reject before another compiler starts"
    );
}

#[test]
fn rejects_tampered_cached_dependency_identity_before_compiler_start() {
    let root = tempfile::tempdir().unwrap();
    let (source_root, definition_path) = write_fixture(root.path());
    let plan_path = root.path().join("source-build.plan.json");
    lock_native_operator_source_definition(&definition_path, &source_root, &plan_path).unwrap();
    let fake_cuda = write_fake_nvcc(root.path());
    let object_cache_dir = root.path().join("object-cache");
    let request = |name: &str| NativeOperatorSourceBuildRequest {
        plan_path: plan_path.clone(),
        source_root: source_root.clone(),
        output_dir: root.path().join(name),
        compute_capability: "sm_89".to_string(),
        builder_sha: "7".repeat(40),
        nvcc_path: fake_cuda.nvcc.clone(),
        cuda_toolkit_root: fake_cuda.root.clone(),
        ccbin_path: fake_cuda.ccbin.clone(),
        ar_path: PathBuf::from("/usr/bin/ar"),
        nvcc_threads: 2,
        object_cache_dir: object_cache_dir.clone(),
        plan_only: false,
    };

    let cold = run_native_operator_source_build(&request("cold")).unwrap();
    let cache_entry = PathBuf::from(
        cold.commands[0]
            .object_cache_entry
            .as_deref()
            .expect("published object records its cache entry"),
    );
    let proof_path = cache_entry.join("dependency-proof/proof.json");
    let mut proof: NativeOperatorObjectDependencyProof = read_json(&proof_path).unwrap();
    let backend_dependency = proof
        .observed_dependencies
        .iter_mut()
        .find(|dependency| dependency.domain == NativeOperatorDependencyDomain::BackendToolchain)
        .expect("fixture depfile contains a backend toolchain dependency");
    backend_dependency.sha256 = "b".repeat(64);
    proof.dependency_set_sha256 =
        observed_dependency_set_sha256(&proof.observed_dependencies).unwrap();
    write_json(&proof_path, &proof).unwrap();

    let error = run_native_operator_source_build(&request("tampered")).unwrap_err();
    assert!(matches!(
        error,
        NativeOperatorBuilderError::SourceBuildRejected { .. }
    ));
    let receipt: NativeOperatorSourceBuildReceipt =
        read_json(&root.path().join("tampered/source-build.receipt.json")).unwrap();
    assert!(receipt
        .failure_class
        .as_deref()
        .is_some_and(|failure| failure.starts_with("cached_dependency_proof_failed:")));
    assert_eq!(
        fs::read_to_string(&fake_cuda.compile_counter)
            .unwrap()
            .lines()
            .count(),
        1,
        "tampered typed dependency identity must reject before another compiler starts"
    );
}

#[test]
fn rejected_toolchain_drift_cannot_seed_a_cache_hit_after_rollback() {
    let root = tempfile::tempdir().unwrap();
    let (source_root, definition_path) = write_fixture(root.path());
    let plan_path = root.path().join("source-build.plan.json");
    lock_native_operator_source_definition(&definition_path, &source_root, &plan_path).unwrap();
    let tools = write_fake_nvcc(root.path());
    let build = |name: &str| {
        run_native_operator_source_build(&NativeOperatorSourceBuildRequest {
            plan_path: plan_path.clone(),
            source_root: source_root.clone(),
            output_dir: root.path().join(name),
            compute_capability: "sm_89".to_string(),
            builder_sha: "7".repeat(40),
            nvcc_path: tools.nvcc.clone(),
            cuda_toolkit_root: tools.root.clone(),
            ccbin_path: tools.ccbin.clone(),
            ar_path: PathBuf::from("/usr/bin/ar"),
            nvcc_threads: 2,
            object_cache_dir: root.path().join("object-cache"),
            plan_only: false,
        })
    };
    // Make the fake compiler's ordinary compile-counter write change an
    // input after preflight, deterministically, without a racing thread.
    let config = fs::read(&tools.host_driver_config).unwrap();
    fs::hard_link(&tools.host_driver_config, &tools.compile_counter).unwrap();
    let rejected = build("drift").unwrap_err();
    assert!(rejected
        .to_string()
        .contains("compiler_toolchain_changed_during_build"));
    let drift: NativeOperatorSourceBuildReceipt =
        read_json(&root.path().join("drift/source-build.receipt.json")).unwrap();

    fs::remove_file(&tools.compile_counter).unwrap();
    fs::write(&tools.host_driver_config, config).unwrap();
    let retry = build("retry").unwrap();
    assert_eq!(
        drift.commands[0].object_cache_key,
        retry.commands[0].object_cache_key
    );
    assert_eq!(retry.compiled_translation_units, ["kernels/marlin.cu"]);
    assert!(retry.cache_hit_translation_units.is_empty());
    assert!(drift.commands[0].object_cache_entry.is_none());
    let hit = build("hit").unwrap();
    assert_eq!(
        hit.cache_hit_translation_units,
        retry.compiled_translation_units
    );
    assert!(hit.compiled_translation_units.is_empty());
}

#[test]
fn changing_one_translation_unit_recompiles_only_that_unit() {
    let root = tempfile::tempdir().unwrap();
    let (source_root, _) = write_fixture(root.path());
    fs::write(
        source_root.join("kernels/other.cu"),
        "int other_cuda(void) { return 1; }\n",
    )
    .unwrap();
    let mut source_definition = definition();
    source_definition.translation_units = vec![
        "kernels/marlin.cu".to_string(),
        "kernels/other.cu".to_string(),
    ];
    source_definition.dependency_closures = vec![
        NativeOperatorTranslationUnitDependencies {
            translation_unit: "kernels/marlin.cu".to_string(),
            headers: vec!["kernels/marlin.h".to_string()],
        },
        NativeOperatorTranslationUnitDependencies {
            translation_unit: "kernels/other.cu".to_string(),
            headers: Vec::new(),
        },
    ];
    let definition_path = root.path().join("two-tu-definition.json");
    write_json(&definition_path, &source_definition).unwrap();
    let first_plan_path = root.path().join("first.plan.json");
    lock_native_operator_source_definition(&definition_path, &source_root, &first_plan_path)
        .unwrap();
    let fake_cuda = write_fake_nvcc(root.path());
    let object_cache_dir = root.path().join("object-cache");

    let first_receipt = run_native_operator_source_build(&NativeOperatorSourceBuildRequest {
        plan_path: first_plan_path,
        source_root: source_root.clone(),
        output_dir: root.path().join("first-build"),
        compute_capability: "sm_89".to_string(),
        builder_sha: "7".repeat(40),
        nvcc_path: fake_cuda.nvcc.clone(),
        cuda_toolkit_root: fake_cuda.root.clone(),
        ccbin_path: fake_cuda.ccbin.clone(),
        ar_path: PathBuf::from("/usr/bin/ar"),
        nvcc_threads: 2,
        object_cache_dir: object_cache_dir.clone(),
        plan_only: false,
    })
    .unwrap();
    assert_eq!(first_receipt.compiled_translation_units.len(), 2);
    assert!(first_receipt.cache_hit_translation_units.is_empty());

    fs::write(
        source_root.join("kernels/other.cu"),
        "int other_cuda(void) { return 2; }\n",
    )
    .unwrap();
    let second_plan_path = root.path().join("second.plan.json");
    lock_native_operator_source_definition(&definition_path, &source_root, &second_plan_path)
        .unwrap();
    let second_receipt = run_native_operator_source_build(&NativeOperatorSourceBuildRequest {
        plan_path: second_plan_path,
        source_root: source_root.clone(),
        output_dir: root.path().join("second-build"),
        compute_capability: "sm_89".to_string(),
        builder_sha: "8".repeat(40),
        nvcc_path: fake_cuda.nvcc.clone(),
        cuda_toolkit_root: fake_cuda.root.clone(),
        ccbin_path: fake_cuda.ccbin.clone(),
        ar_path: PathBuf::from("/usr/bin/ar"),
        nvcc_threads: 4,
        object_cache_dir: object_cache_dir.clone(),
        plan_only: false,
    })
    .unwrap();

    assert_eq!(
        second_receipt.compiled_translation_units,
        ["kernels/other.cu"]
    );
    assert_eq!(
        second_receipt.cache_hit_translation_units,
        ["kernels/marlin.cu"]
    );
    assert_eq!(
        fs::read_to_string(&fake_cuda.compile_counter)
            .unwrap()
            .lines()
            .count(),
        3
    );

    fs::write(source_root.join("kernels/marlin.h"), "#define MARLIN 2\n").unwrap();
    let third_plan_path = root.path().join("third.plan.json");
    lock_native_operator_source_definition(&definition_path, &source_root, &third_plan_path)
        .unwrap();
    let third_receipt = run_native_operator_source_build(&NativeOperatorSourceBuildRequest {
        plan_path: third_plan_path,
        source_root,
        output_dir: root.path().join("third-build"),
        compute_capability: "sm_89".to_string(),
        builder_sha: "9".repeat(40),
        nvcc_path: fake_cuda.nvcc,
        cuda_toolkit_root: fake_cuda.root,
        ccbin_path: fake_cuda.ccbin.clone(),
        ar_path: PathBuf::from("/usr/bin/ar"),
        nvcc_threads: 4,
        object_cache_dir,
        plan_only: false,
    })
    .unwrap();
    assert_eq!(
        third_receipt.compiled_translation_units,
        ["kernels/marlin.cu"]
    );
    assert_eq!(
        third_receipt.cache_hit_translation_units,
        ["kernels/other.cu"]
    );
    assert_eq!(
        fs::read_to_string(fake_cuda.compile_counter)
            .unwrap()
            .lines()
            .count(),
        4,
        "private header drift must recompile only its owning translation unit"
    );
}
