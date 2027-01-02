//! Build receipts, archive identity and restoration from the object cache.

use super::super::dependency_proof::validate_existing_dependency_proof;
use super::*;

#[test]
fn bounded_fixture_build_writes_pass_receipt_and_archive_hash() {
    let root = tempfile::tempdir().unwrap();
    let (source_root, definition_path) = write_fixture(root.path());
    let plan_path = root.path().join("source-build.plan.json");
    lock_native_operator_source_definition(&definition_path, &source_root, &plan_path).unwrap();
    let output_dir = root.path().join("build");
    let fake_cuda = write_fake_nvcc(root.path());
    let object_cache_dir = root.path().join("object-cache");

    let receipt = run_native_operator_source_build(&NativeOperatorSourceBuildRequest {
        plan_path: plan_path.clone(),
        source_root: source_root.clone(),
        output_dir: output_dir.clone(),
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

    assert_eq!(receipt.status, NativeOperatorSourceBuildStatus::Pass);
    let static_toolchain = &receipt
        .toolchain
        .as_ref()
        .expect("completed build records toolchain identity")
        .static_identity;
    assert_eq!(static_toolchain.backend, NativeOperatorBackend::Cuda);
    assert_eq!(
        static_toolchain.compiler_driver,
        NativeOperatorSourceCompilerDriver::CudaNvcc
    );
    assert!(is_sha256_digest(receipt.archive_sha256.as_deref().unwrap()));
    assert!(output_dir.join("libmarlin.a").is_file());
    assert!(output_dir.join("source-build.receipt.json").is_file());
    assert_eq!(receipt.compiled_translation_units, ["kernels/marlin.cu"]);
    assert!(receipt.cache_hit_translation_units.is_empty());
    assert_eq!(
        receipt.commands[0]
            .observed_dependencies
            .iter()
            .map(|dependency| dependency.domain)
            .collect::<Vec<_>>(),
        [
            NativeOperatorDependencyDomain::Source,
            NativeOperatorDependencyDomain::Source,
            NativeOperatorDependencyDomain::BackendToolchain,
            NativeOperatorDependencyDomain::HostToolchain,
        ]
    );
    assert!(receipt.commands[0]
        .observed_dependencies
        .iter()
        .all(|dependency| is_sha256_digest(&dependency.sha256)));
    let compiler_depfile = fs::read_to_string(
        output_dir.join(
            receipt.commands[0]
                .compiler_depfile
                .as_deref()
                .expect("cold build records its compiler depfile"),
        ),
    )
    .unwrap();
    let portable_depfile = fs::read_to_string(
        output_dir.join(
            receipt.commands[0]
                .depfile
                .as_deref()
                .expect("cold build records its portable depfile"),
        ),
    )
    .unwrap();
    assert!(compiler_depfile.contains("/bin/../include/cuda.h"));
    assert!(!portable_depfile.contains("/../"));
    let plan: NativeOperatorSourceBuildPlan = read_json(&plan_path).unwrap();
    let toolchain_scope = load_toolchain_dependency_scope(&output_dir, static_toolchain).unwrap();
    let cache_entry = PathBuf::from(
        receipt.commands[0]
            .object_cache_entry
            .as_deref()
            .expect("cold build records its cache entry"),
    );
    let object_name = Path::new(
        receipt.commands[0]
            .object_file
            .as_deref()
            .expect("cold build records its object"),
    )
    .file_name()
    .unwrap()
    .to_str()
    .unwrap();
    validate_existing_dependency_proof(
        &cache_entry.join("dependency-proof"),
        receipt.commands[0].object_cache_key.as_deref().unwrap(),
        receipt.commands[0].object_sha256.as_deref().unwrap(),
        &plan.translation_units[0],
        &plan.dependency_closures[0],
        &format!("/another-worktree/objects/{object_name}"),
        &toolchain_scope,
    )
    .expect("a concurrent cache winner from another worktree remains valid");
    assert!(receipt.commands.iter().all(|command| {
        [
            output_dir.join(&command.stdout_log),
            output_dir.join(&command.stderr_log),
        ]
        .iter()
        .all(|path| {
            fs::read_to_string(path).is_ok_and(|content| content.contains("execution-start"))
        })
    }));
    let host_probe_count = fs::read_to_string(&fake_cuda.host_compiler_invocation_counter)
        .unwrap()
        .lines()
        .count();

    let cached_output_dir = root.path().join("cached-build");
    let cached_receipt = run_native_operator_source_build(&NativeOperatorSourceBuildRequest {
        plan_path: plan_path.clone(),
        source_root: source_root.clone(),
        output_dir: cached_output_dir.clone(),
        compute_capability: "sm_89".to_string(),
        builder_sha: "8".repeat(40),
        nvcc_path: fake_cuda.nvcc.clone(),
        cuda_toolkit_root: fake_cuda.root.clone(),
        ccbin_path: fake_cuda.ccbin.clone(),
        ar_path: PathBuf::from("/usr/bin/ar"),
        nvcc_threads: 8,
        object_cache_dir,
        plan_only: false,
    })
    .unwrap();

    assert!(cached_receipt.compiled_translation_units.is_empty());
    assert_eq!(
        cached_receipt.cache_hit_translation_units,
        ["kernels/marlin.cu"]
    );
    assert!(!cached_receipt.commands[0].compiler_executed);
    assert_eq!(
        cached_receipt.commands[0].object_cache_status,
        Some(NativeOperatorSourceObjectCacheStatus::Hit)
    );
    assert_eq!(
        cached_receipt.commands[0].dependency_validation,
        Some(NativeOperatorDependencyValidation::CacheProof)
    );
    assert_eq!(
        cached_receipt.commands[0].observed_dependencies,
        receipt.commands[0].observed_dependencies
    );
    assert_ne!(
            cached_receipt.commands[0].object_file,
            cached_receipt.commands[0].depfile_producer_object_file,
            "portable cache proof must preserve the producer object while restoring to a new output root"
        );
    assert!(cached_receipt.commands[0]
        .depfile
        .as_deref()
        .is_some_and(|relative| cached_output_dir.join(relative).is_file()));
    assert_eq!(
        fs::read_to_string(&fake_cuda.compile_counter)
            .unwrap()
            .lines()
            .count(),
        1
    );
    assert_eq!(
            fs::read_to_string(&fake_cuda.invocation_counter)
                .unwrap()
                .lines()
                .count(),
            2,
            "cold build invokes one miss-only version probe plus one compile; full cache hit invokes neither"
        );
    assert_eq!(
        fs::read_to_string(&fake_cuda.host_compiler_invocation_counter)
            .unwrap()
            .lines()
            .count(),
        host_probe_count + 2,
        "full cache hit runs only the bounded include/driver configuration probes"
    );
    assert_eq!(
        receipt.archive_sha256, cached_receipt.archive_sha256,
        "worker-count changes must not change the object or archive"
    );
    assert_eq!(
        receipt.inputs_sha256, cached_receipt.inputs_sha256,
        "worker-count and provenance commit changes are not output-content inputs"
    );
    for (build, compiled) in [(&receipt, true), (&cached_receipt, false)] {
        let phases = build.phase_timings.as_ref().unwrap();
        assert!(phases.cuda_manifest_ms.is_some());
        assert!(phases.host_manifest_ms.is_some());
        assert_eq!(phases.miss_probe_ms.is_some(), compiled);
        assert_eq!(phases.compile_and_cache_publish_ms.is_some(), compiled);
        let completed = [
            phases.static_toolchain_ms,
            phases.dependency_scope_ms,
            phases.object_cache_lookup_ms,
            phases.archive_command_ms,
            phases.final_validation_ms,
        ];
        assert!(completed.iter().all(Option::is_some));
        assert!(
            completed.into_iter().flatten().sum::<u64>()
                + phases.miss_probe_ms.unwrap_or(0)
                + phases.compile_and_cache_publish_ms.unwrap_or(0)
                <= build.elapsed_ms
        );
        let encoded = serde_json::to_value(build).unwrap();
        let decoded: NativeOperatorSourceBuildReceipt = serde_json::from_value(encoded).unwrap();
        assert_eq!(&decoded, build);
    }

    fs::write(source_root.join("LICENSE"), "fixture license\n").unwrap();
    let package_spec = crate::NativeOperatorPackageSpec {
        schema_version: crate::NATIVE_OPERATOR_PACKAGE_SPEC_SCHEMA_VERSION,
        operator: CudaNativeBuildUnit::Marlin.artifact_operator().to_string(),
        operator_abi_version: "2".to_string(),
        backend: ferrum_types::NativeOperatorBackend::Cuda,
        compute_capabilities: vec!["sm_89".to_string()],
        operation_bindings: vec![ferrum_types::NativeOperatorBinding {
            operation_id: "operation.dense_linear".to_string(),
            operation_contract_version: ferrum_types::NativeOperatorContractVersion::new(1, 0),
            provider_id: "provider.cuda.dense_linear.f16.marlin".to_string(),
            provider_version: ferrum_types::NativeOperatorContractVersion::new(1, 0),
            provider_implementation_fingerprint: "a".repeat(64),
            entrypoints: CudaNativeBuildUnit::Marlin
                .required_exports()
                .iter()
                .map(|value| (*value).to_string())
                .collect(),
        }],
        required_exports: CudaNativeBuildUnit::Marlin
            .required_exports()
            .iter()
            .map(|value| (*value).to_string())
            .collect(),
        license_files: vec![crate::NativeOperatorLicenseInput {
            source_path: "LICENSE".to_string(),
            output_path: "licenses/LICENSE".to_string(),
        }],
        cuda_toolkit: Some("12.4".to_string()),
        cuda_runtime_min: Some("12.4".to_string()),
        system_libraries: vec![
            ferrum_native_ops::NativeOperatorSystemLibrary::CudaRuntime,
            ferrum_native_ops::NativeOperatorSystemLibrary::StdCxx,
        ],
    };
    let package_spec_path = root.path().join("package-spec.json");
    write_json(&package_spec_path, &package_spec).unwrap();
    let catalog_path = root.path().join("operation-catalog.json");
    let abi_path = root.path().join("native-abi.json");
    write_json(
        &catalog_path,
        &ferrum_types::NativeOperatorProviderCatalog {
            schema_version: ferrum_types::NATIVE_OPERATOR_PROVIDER_CATALOG_SCHEMA_VERSION,
            backend: ferrum_types::NativeOperatorBackend::Cuda,
            providers: vec![ferrum_types::NativeOperatorProviderCatalogRow {
                operation_id: "operation.dense_linear".to_string(),
                operation_contract_version: ferrum_types::NativeOperatorContractVersion::new(1, 0),
                operation_fingerprint: "b".repeat(64),
                provider_id: "provider.cuda.dense_linear.f16.marlin".to_string(),
                provider_version: ferrum_types::NativeOperatorContractVersion::new(1, 0),
                provider_implementation_fingerprint: "a".repeat(64),
            }],
        },
    )
    .unwrap();
    write_json(
        &abi_path,
        &ferrum_types::NativeOperatorAbiContract {
            schema_version: ferrum_types::NATIVE_OPERATOR_ABI_CONTRACT_SCHEMA_VERSION,
            ferrum_native_abi_version: ferrum_types::FERRUM_NATIVE_OPERATOR_ABI_VERSION.to_string(),
            descriptor_struct: "FerrumNativeOperatorDescriptorV2".to_string(),
            descriptor_symbol_policy: "operator_namespaced".to_string(),
            descriptor_fields: [
                ("struct_size", "uint32_t"),
                ("ferrum_native_abi_version", "uint32_t"),
                ("operator_name", "const char *"),
                ("operator_abi_version", "const char *"),
                ("g03_catalog_sha256", "const char *"),
                ("abi_contract_sha256", "const char *"),
            ]
            .into_iter()
            .map(|(name, c_type)| ferrum_types::NativeOperatorAbiField {
                name: name.to_string(),
                c_type: c_type.to_string(),
            })
            .collect(),
        },
    )
    .unwrap();
    let package_output = root.path().join("package");

    let package_receipt = crate::package_native_operator(&crate::NativeOperatorPackageRequest {
        spec_path: package_spec_path,
        source_root: source_root.clone(),
        license_root: source_root.clone(),
        source_build_receipt_path: output_dir.join("source-build.receipt.json"),
        source_build_plan_path: plan_path.clone(),
        g03_catalog_path: catalog_path,
        abi_contract_path: abi_path,
        output_dir: package_output.clone(),
        cc: PathBuf::from("/usr/bin/cc"),
        ar: PathBuf::from("/usr/bin/ar"),
    })
    .unwrap();

    assert_eq!(
        package_receipt.source_build_plan.sha256,
        receipt.plan_sha256
    );
    assert_eq!(
        package_receipt.source_archive_sha256,
        receipt.archive_sha256.unwrap()
    );
    assert!(package_output.join("package.receipt.json").is_file());

    let cached_package_spec_path = root.path().join("cached-package-spec.json");
    write_json(&cached_package_spec_path, &package_spec).unwrap();
    let cached_package_output = root.path().join("cached-package");
    crate::package_native_operator(&crate::NativeOperatorPackageRequest {
        spec_path: cached_package_spec_path,
        source_root: source_root.clone(),
        license_root: source_root,
        source_build_receipt_path: cached_output_dir.join("source-build.receipt.json"),
        source_build_plan_path: plan_path,
        g03_catalog_path: root.path().join("operation-catalog.json"),
        abi_contract_path: root.path().join("native-abi.json"),
        output_dir: cached_package_output.clone(),
        cc: PathBuf::from("/usr/bin/cc"),
        ar: PathBuf::from("/usr/bin/ar"),
    })
    .unwrap();
    let cached_manifest: ferrum_types::NativeOperatorManifest =
        read_json(&cached_package_output.join("native_operator_manifest.json")).unwrap();
    assert_eq!(
        cached_manifest.build_summary.nvcc_version.as_deref(),
        Some("cuda-toolkit-static 12.4.0")
    );
}
