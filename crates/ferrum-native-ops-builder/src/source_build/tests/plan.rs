//! Source locking, command rendering and architecture selection.

use super::super::commands::object_file_name_for_host;
use super::*;

#[test]
fn object_file_names_preserve_lexical_order_past_one_hundred_units() {
    let translation_unit = NativeOperatorSourceFileLock {
        path: "kernels/unit.cu".to_string(),
        sha256: "a".repeat(64),
    };

    assert!(
        object_file_name_for_host(99, &translation_unit, false)
            < object_file_name_for_host(100, &translation_unit, false)
    );
}

#[test]
fn portable_depfile_serialization_round_trips_restricted_make_words() {
    let target = "/tmp/build path/object:name#$value.o";
    let dependencies = vec![
        "kernels/header name.h".to_string(),
        "/tmp/tool chain/header:name#$value.h".to_string(),
    ];

    let raw = serialize_portable_depfile(target, &dependencies).unwrap();
    let text = std::str::from_utf8(&raw).unwrap();
    let (parsed_target, parsed_dependencies) =
        parse_make_depfile(text, Path::new("<round-trip>")).unwrap();

    assert_eq!(parsed_target, target);
    assert_eq!(parsed_dependencies, dependencies);
    assert!(text.contains("\\ "));
    assert!(text.contains("\\:"));
    assert!(text.contains("\\#"));
    assert!(text.contains("\\$"));
}

#[test]
fn source_depfile_paths_lexically_normalize_without_escaping_working_directory() {
    assert_eq!(
        normalize_portable_relative_path(Path::new(
            "kernels/vllm_marlin_moe/core/../vllm_torch_shim.h"
        ))
        .unwrap(),
        "kernels/vllm_marlin_moe/vllm_torch_shim.h"
    );
    for path in ["../outside.h", "kernels/../../outside.h"] {
        let error = normalize_portable_relative_path(Path::new(path)).unwrap_err();
        assert!(error.to_string().contains("escapes its working directory"));
    }
    let error = normalize_portable_relative_path(Path::new("kernels\\outside.h")).unwrap_err();
    assert!(error.to_string().contains("relative POSIX path"));
}

#[test]
fn locks_self_contained_translation_unit_without_auxiliary_inputs() {
    let root = tempfile::tempdir().unwrap();
    let (source_root, _) = write_fixture(root.path());
    let mut definition = definition();
    definition.headers.clear();
    definition.dependency_closures[0].headers.clear();
    definition.include_dirs.clear();
    let definition_path = root.path().join("self-contained-definition.json");
    write_json(&definition_path, &definition).unwrap();
    let plan_path = root.path().join("source-build.plan.json");

    let plan =
        lock_native_operator_source_definition(&definition_path, &source_root, &plan_path).unwrap();

    assert!(plan.headers.is_empty());
    assert!(plan.include_dirs.is_empty());
    assert_eq!(plan.translation_units.len(), 1);
}

#[test]
fn locks_files_and_rejects_source_drift_before_rendering_commands() {
    let root = tempfile::tempdir().unwrap();
    let (source_root, definition_path) = write_fixture(root.path());
    let plan_path = root.path().join("source-build.plan.json");
    lock_native_operator_source_definition(&definition_path, &source_root, &plan_path).unwrap();
    fs::write(source_root.join("kernels/marlin.h"), "#define MARLIN 2\n").unwrap();

    let error = run_native_operator_source_build(&NativeOperatorSourceBuildRequest {
        plan_path,
        source_root,
        output_dir: root.path().join("build"),
        compute_capability: "sm_89".to_string(),
        builder_sha: "7".repeat(40),
        nvcc_path: PathBuf::from("/missing/nvcc"),
        cuda_toolkit_root: PathBuf::from("/missing/cuda"),
        ccbin_path: PathBuf::from("/missing/c++"),
        ar_path: PathBuf::from("/missing/ar"),
        nvcc_threads: 4,
        object_cache_dir: root.path().join("object-cache"),
        plan_only: true,
    })
    .unwrap_err();

    assert!(error.to_string().contains("locked source drift"));
    assert!(!root.path().join("build").exists());
}

#[test]
fn plan_only_records_exact_commands_without_requiring_cuda_tools() {
    let root = tempfile::tempdir().unwrap();
    let (source_root, definition_path) = write_fixture(root.path());
    let plan_path = root.path().join("source-build.plan.json");
    lock_native_operator_source_definition(&definition_path, &source_root, &plan_path).unwrap();

    let receipt = run_native_operator_source_build(&NativeOperatorSourceBuildRequest {
        plan_path,
        source_root,
        output_dir: root.path().join("plan"),
        compute_capability: "sm_89".to_string(),
        builder_sha: "7".repeat(40),
        nvcc_path: PathBuf::from("/missing/nvcc"),
        cuda_toolkit_root: PathBuf::from("/missing/cuda"),
        ccbin_path: PathBuf::from("/missing/c++"),
        ar_path: PathBuf::from("/missing/ar"),
        nvcc_threads: 256,
        object_cache_dir: root.path().join("object-cache"),
        plan_only: true,
    })
    .unwrap();

    assert_eq!(receipt.status, NativeOperatorSourceBuildStatus::Plan);
    assert_eq!(receipt.architecture_argument, "-arch=compute_80");
    assert_eq!(receipt.commands.len(), 2);
    assert!(receipt.commands[0]
        .argv
        .windows(2)
        .any(|pair| pair == ["--threads", "256"]));
    assert!(receipt.toolchain.is_none());
    assert!(receipt.commands.iter().all(|command| {
        [
            root.path().join("plan").join(&command.stdout_log),
            root.path().join("plan").join(&command.stderr_log),
        ]
        .iter()
        .all(|path| fs::metadata(path).is_ok_and(|metadata| metadata.len() > 0))
    }));
}

#[test]
fn locked_architecture_policy_selects_native_only_for_sm120() {
    let root = tempfile::tempdir().unwrap();
    let (source_root, definition_path) = write_fixture(root.path());
    let checked_in: NativeOperatorSourceDefinition = read_json(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../native-operators/cuda/source-definitions/marlin.json"),
    )
    .unwrap();
    assert_eq!(
        checked_in.architecture,
        NativeOperatorCudaArchitecture::Compute80PtxWithSm120Native,
    );
    let checked_in_plan: NativeOperatorSourceBuildPlan = read_json(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../native-operators/cuda/source-locks/marlin.plan.json"),
    )
    .unwrap();
    assert_eq!(
        checked_in_plan.architecture, checked_in.architecture,
        "regenerate the canonical source lock from the selected definition"
    );
    // Existing serialized policies retain their behavior. The new value
    // is explicit; an older enum parser rejects it rather than ignoring
    // an optional policy field and silently choosing the old target.
    let serialized = serde_json::to_string(&checked_in.architecture).unwrap();
    assert_eq!(serialized, "\"compute80_ptx_with_sm120_native\"");
    assert_eq!(
        serde_json::from_str::<NativeOperatorCudaArchitecture>(&serialized).unwrap(),
        checked_in.architecture,
    );
    let mut definition = definition();
    definition.architecture = checked_in.architecture;
    write_json(&definition_path, &definition).unwrap();
    let plan_path = root.path().join("native-sm120.plan.json");
    let locked =
        lock_native_operator_source_definition(&definition_path, &source_root, &plan_path).unwrap();
    assert_eq!(locked.architecture, checked_in.architecture);
    for (target, argument) in [
        ("sm_80", "-arch=compute_80"),
        ("sm_89", "-arch=compute_80"),
        ("sm_90", "-arch=compute_80"),
        ("sm_120", "-arch=sm_120"),
        ("sm_121", "-arch=compute_80"),
    ] {
        let receipt = run_native_operator_source_build(&NativeOperatorSourceBuildRequest {
            plan_path: plan_path.clone(),
            source_root: source_root.clone(),
            output_dir: root.path().join(target),
            compute_capability: target.to_string(),
            builder_sha: "7".repeat(40),
            nvcc_path: PathBuf::from("/missing/nvcc"),
            cuda_toolkit_root: PathBuf::from("/missing/cuda"),
            ccbin_path: PathBuf::from("/missing/c++"),
            ar_path: PathBuf::from("/missing/ar"),
            nvcc_threads: 4,
            object_cache_dir: root.path().join("object-cache"),
            plan_only: true,
        })
        .unwrap();
        assert_eq!(receipt.status, NativeOperatorSourceBuildStatus::Plan);
        assert_eq!(receipt.compute_capability, target);
        assert_eq!(receipt.architecture_argument, argument);
        assert_eq!(
            receipt
                .commands
                .iter()
                .filter(|command| command.translation_unit.is_some())
                .count(),
            locked.translation_units.len()
        );
        assert!(receipt
            .commands
            .iter()
            .filter(|command| command.translation_unit.is_some())
            .all(|command| command.argv.iter().any(|value| value == argument)));
    }
    assert_eq!(
        architecture_argument(NativeOperatorCudaArchitecture::Compute80Ptx, "sm_120").unwrap(),
        "-arch=compute_80"
    );
    assert_eq!(
        architecture_argument(
            NativeOperatorCudaArchitecture::DeviceComputeCapability,
            "sm_89"
        )
        .unwrap(),
        "-arch=sm_89"
    );
}

#[test]
fn architecture_specific_sm120_is_explicit_and_rejects_other_physical_devices() {
    let policy = NativeOperatorCudaArchitecture::Sm120ArchitectureSpecific;
    assert_eq!(
        architecture_argument(policy, "sm_120").unwrap(),
        "-arch=sm_120a"
    );
    for unsupported in ["sm_89", "sm_100", "sm_121", "sm_120a", "sm_120f"] {
        assert!(architecture_argument(policy, unsupported).is_err());
    }
    let wire = serde_json::to_string(&policy).unwrap();
    assert_eq!(wire, "\"sm120_architecture_specific\"");
    assert_eq!(
        serde_json::from_str::<NativeOperatorCudaArchitecture>(&wire).unwrap(),
        policy
    );
    assert_eq!(
        architecture_argument(
            NativeOperatorCudaArchitecture::DeviceComputeCapability,
            "sm_120"
        )
        .unwrap(),
        "-arch=sm_120"
    );
    assert_eq!(
        architecture_argument(
            NativeOperatorCudaArchitecture::Compute80PtxWithSm120Native,
            "sm_89"
        )
        .unwrap(),
        "-arch=compute_80"
    );
}

#[test]
fn sm121_source_receipts_verify_the_architecture_specific_target() {
    let policy: NativeOperatorCudaArchitecture =
        serde_json::from_str(r#""sm121_architecture_specific""#).unwrap();
    assert_eq!(
        architecture_argument(policy, "sm_121").unwrap(),
        "-arch=sm_121a"
    );
    assert!(architecture_argument(policy, "sm_120").is_err());
}

#[test]
fn sm120_policy_preserves_sm89_cache_and_rejects_forged_architecture_receipt() {
    let root = tempfile::tempdir().unwrap();
    let (source_root, definition_path) = write_fixture(root.path());
    let old_plan = root.path().join("original.plan.json");
    lock_native_operator_source_definition(&definition_path, &source_root, &old_plan).unwrap();
    let mut definition = definition();
    definition.architecture = NativeOperatorCudaArchitecture::Compute80PtxWithSm120Native;
    write_json(&definition_path, &definition).unwrap();
    let new_plan = root.path().join("native-sm120.plan.json");
    lock_native_operator_source_definition(&definition_path, &source_root, &new_plan).unwrap();
    let fake_cuda = write_fake_nvcc(root.path());
    let build = |plan: &Path, target: &str, output: &str| {
        run_native_operator_source_build(&NativeOperatorSourceBuildRequest {
            plan_path: plan.to_path_buf(),
            source_root: source_root.clone(),
            output_dir: root.path().join(output),
            compute_capability: target.to_string(),
            builder_sha: "7".repeat(40),
            nvcc_path: fake_cuda.nvcc.clone(),
            cuda_toolkit_root: fake_cuda.root.clone(),
            ccbin_path: fake_cuda.ccbin.clone(),
            ar_path: PathBuf::from("/usr/bin/ar"),
            nvcc_threads: 2,
            object_cache_dir: root.path().join("object-cache"),
            plan_only: false,
        })
        .unwrap()
    };
    // The existing compiler fixture produces actual host object/archive
    // evidence. It tests the builder/cache contract, not CUDA arithmetic.
    let original = build(&old_plan, "sm_89", "original-sm89");
    let preserved = build(&new_plan, "sm_89", "preserved-sm89");
    let native = build(&new_plan, "sm_120", "native-sm120");
    assert_ne!(original.plan_sha256, preserved.plan_sha256);
    assert_eq!(
        original.architecture_argument,
        preserved.architecture_argument
    );
    assert_eq!(
        original.commands[0].object_cache_key,
        preserved.commands[0].object_cache_key
    );
    assert!(preserved.compiled_translation_units.is_empty());
    assert_eq!(preserved.cache_hit_translation_units, ["kernels/marlin.cu"]);
    assert_eq!(native.architecture_argument, "-arch=sm_120");
    assert_ne!(
        native.commands[0].object_cache_key,
        preserved.commands[0].object_cache_key
    );
    assert_eq!(native.compiled_translation_units, ["kernels/marlin.cu"]);
    verify_source_build_receipt_against_plan_portable(&preserved, &new_plan).unwrap();
    verify_source_build_receipt_against_plan_portable(&native, &new_plan).unwrap();
    let mut forged = native;
    forged.architecture_argument = "-arch=compute_80".to_string();
    assert!(
        verify_source_build_receipt_against_plan_portable(&forged, &new_plan)
            .unwrap_err()
            .to_string()
            .contains("architecture argument differs from its plan")
    );
}
