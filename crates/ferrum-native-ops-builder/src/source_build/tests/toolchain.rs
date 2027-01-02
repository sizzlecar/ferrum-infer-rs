//! Compiler discovery, toolkit inventories and toolchain drift.

use super::super::cuda_toolkit::build_cuda_toolkit_manifest;
use super::super::dependencies::insert_toolchain_dependency;
use super::super::host_toolchain::{
    host_compiler_raw_output, parse_host_compiler_include_roots, resolve_host_program,
};
use super::super::toolchain::effective_environment_for_tool_paths;
use super::*;

#[test]
fn host_include_probe_preserves_search_order_and_deduplicates_first_occurrence() {
    let root = tempfile::tempdir().unwrap();
    let first = root.path().join("first include");
    let second = root.path().join("second include");
    fs::create_dir_all(&first).unwrap();
    fs::create_dir_all(&second).unwrap();
    let raw = format!(
        "#include <...> search starts here:\n {}\n {}\n {}\nEnd of search list.\n",
        second.display(),
        first.display(),
        second.display()
    );

    let roots = parse_host_compiler_include_roots(&raw, Path::new("/fake/compiler")).unwrap();

    assert_eq!(
        roots,
        [second.display().to_string(), first.display().to_string(),]
    );
}

#[test]
fn successful_host_probe_may_close_stdin_before_parent_finishes_writing() {
    let environment = BTreeMap::from([
        ("LANG".to_string(), "C".to_string()),
        ("LC_ALL".to_string(), "C".to_string()),
        ("TZ".to_string(), "UTC".to_string()),
    ]);

    // Exercise the pipe boundary without executing a newly written file:
    // concurrent process spawning can transiently keep its writable file
    // description alive across fork and cause Linux ETXTBSY before exec.
    let output = host_compiler_raw_output(
        Path::new("/bin/sh"),
        &["-c", "exec 0<&-; printf 'probe complete\\n'; exit 0"],
        &vec![b'x'; 1024 * 1024],
        &environment,
    )
    .unwrap();

    assert!(output.status.success());
    assert_eq!(output.stdout, b"probe complete\n");
}

#[test]
fn host_program_resolution_and_effective_path_support_spaces() {
    let root = tempfile::tempdir().unwrap();
    let tool_dir = root.path().join("tool chain");
    fs::create_dir_all(&tool_dir).unwrap();
    let helper = tool_dir.join("cc helper");
    fs::write(&helper, "fixture\n").unwrap();
    let path = std::env::join_paths([tool_dir.clone()])
        .unwrap()
        .into_string()
        .unwrap();
    let environment = BTreeMap::from([("PATH".to_string(), path)]);

    assert_eq!(
        resolve_host_program("cc helper", &environment).unwrap(),
        Some(helper)
    );

    let nvcc = tool_dir.join("nvcc");
    let ccbin = tool_dir.join("c++");
    let ar = tool_dir.join("ar");
    let effective = effective_environment_for_tool_paths([
        nvcc.to_str().unwrap(),
        ccbin.to_str().unwrap(),
        ar.to_str().unwrap(),
    ])
    .unwrap();
    assert!(
        std::env::split_paths(std::ffi::OsStr::new(&effective["PATH"]))
            .any(|entry| entry == tool_dir)
    );
}

#[test]
fn toolchain_dependency_scope_rejects_cross_domain_aliases() {
    let absolute = "/toolchain/include/shared.h".to_string();
    let mut dependencies = BTreeMap::new();
    insert_toolchain_dependency(
        &mut dependencies,
        absolute.clone(),
        NativeOperatorObservedDependency {
            domain: NativeOperatorDependencyDomain::BackendToolchain,
            path: "include/shared.h".to_string(),
            sha256: "a".repeat(64),
        },
    )
    .unwrap();

    let error = insert_toolchain_dependency(
        &mut dependencies,
        absolute,
        NativeOperatorObservedDependency {
            domain: NativeOperatorDependencyDomain::HostToolchain,
            path: "/toolchain/include/shared.h".to_string(),
            sha256: "a".repeat(64),
        },
    )
    .unwrap_err();

    assert!(error
        .to_string()
        .contains("toolchain manifests ambiguously own dependency path"));
}

#[test]
fn missing_toolchain_writes_reject_receipt_before_any_compiler_spawn() {
    let root = tempfile::tempdir().unwrap();
    let (source_root, definition_path) = write_fixture(root.path());
    let plan_path = root.path().join("source-build.plan.json");
    lock_native_operator_source_definition(&definition_path, &source_root, &plan_path).unwrap();
    let output_dir = root.path().join("toolchain-reject");

    let error = run_native_operator_source_build(&NativeOperatorSourceBuildRequest {
        plan_path,
        source_root,
        output_dir: output_dir.clone(),
        compute_capability: "sm_89".to_string(),
        builder_sha: "7".repeat(40),
        nvcc_path: PathBuf::from("/missing/nvcc"),
        cuda_toolkit_root: PathBuf::from("/missing/cuda"),
        ccbin_path: PathBuf::from("/missing/c++"),
        ar_path: PathBuf::from("/missing/ar"),
        nvcc_threads: 4,
        object_cache_dir: root.path().join("object-cache"),
        plan_only: false,
    })
    .unwrap_err();

    assert!(matches!(
        error,
        NativeOperatorBuilderError::SourceBuildRejected { .. }
    ));
    let receipt: NativeOperatorSourceBuildReceipt =
        read_json(&output_dir.join("source-build.receipt.json")).unwrap();
    assert_eq!(receipt.status, NativeOperatorSourceBuildStatus::Reject);
    assert!(receipt
        .failure_class
        .as_deref()
        .is_some_and(|failure| failure.starts_with("toolchain_preflight_failed:")));
    assert!(receipt.commands.iter().all(|command| {
        [
            output_dir.join(&command.stdout_log),
            output_dir.join(&command.stderr_log),
        ]
        .iter()
        .all(|path| fs::metadata(path).is_ok_and(|metadata| metadata.len() > 0))
    }));
}

#[test]
fn compiler_inputs_invalidate_object_cache_without_hidden_probe_hits() {
    let root = tempfile::tempdir().unwrap();
    let (source_root, definition_path) = write_fixture(root.path());
    let plan_path = root.path().join("source-build.plan.json");
    lock_native_operator_source_definition(&definition_path, &source_root, &plan_path).unwrap();
    let fake_cuda = write_fake_nvcc(root.path());
    let object_cache_dir = root.path().join("object-cache");
    let run_build = |name: &str| {
        run_native_operator_source_build(&NativeOperatorSourceBuildRequest {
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
        })
        .unwrap()
    };

    assert_eq!(run_build("cold").compiled_translation_units.len(), 1);
    assert_eq!(run_build("hit").cache_hit_translation_units.len(), 1);
    for (index, relative) in [
        "bin/ptxas",
        "include/cuda.h",
        "nvvm/libdevice/libdevice.10.bc",
    ]
    .iter()
    .enumerate()
    {
        let path = fake_cuda.root.join(relative);
        let mut contents = fs::read_to_string(&path).unwrap();
        contents.push_str(&format!("mutation-{index}\n"));
        fs::write(path, contents).unwrap();
        let receipt = run_build(&format!("mutation-{index}"));
        assert_eq!(receipt.compiled_translation_units, ["kernels/marlin.cu"]);
        assert!(receipt.cache_hit_translation_units.is_empty());
    }
    let host_root = fake_cuda
        .ccbin
        .parent()
        .and_then(Path::parent)
        .unwrap()
        .to_path_buf();
    for (index, relative) in ["include/stddef.h", "bin/cc1plus", "bin/driver.specs"]
        .iter()
        .enumerate()
    {
        let path = host_root.join(relative);
        let mut contents = fs::read_to_string(&path).unwrap();
        contents.push_str(&format!("host-mutation-{index}\n"));
        fs::write(path, contents).unwrap();
        let receipt = run_build(&format!("host-mutation-{index}"));
        assert_eq!(receipt.compiled_translation_units, ["kernels/marlin.cu"]);
        assert!(receipt.cache_hit_translation_units.is_empty());
    }
    fs::write(&fake_cuda.host_driver_config, "external driver option v2\n").unwrap();
    let external_config_receipt = run_build("external-driver-config-mutation");
    assert_eq!(
        external_config_receipt.compiled_translation_units,
        ["kernels/marlin.cu"]
    );
    assert!(external_config_receipt
        .cache_hit_translation_units
        .is_empty());
    assert_eq!(
        fs::read_to_string(&fake_cuda.compile_counter)
            .unwrap()
            .lines()
            .count(),
        8
    );
    assert_eq!(
        fs::read_to_string(&fake_cuda.invocation_counter)
            .unwrap()
            .lines()
            .count(),
        16,
        "each cache miss invokes one nvcc version probe and one compile; the full hit invokes zero"
    );
}

#[test]
fn empty_host_include_root_is_locked_and_new_header_invalidates_object_cache() {
    let root = tempfile::tempdir().unwrap();
    let (source_root, definition_path) = write_fixture(root.path());
    let plan_path = root.path().join("source-build.plan.json");
    lock_native_operator_source_definition(&definition_path, &source_root, &plan_path).unwrap();
    let fake_cuda = write_fake_nvcc(root.path());
    let object_cache_dir = root.path().join("object-cache");
    let run_build = |name: &str| {
        run_native_operator_source_build(&NativeOperatorSourceBuildRequest {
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
        })
        .unwrap()
    };

    assert_eq!(
        fs::read_dir(&fake_cuda.empty_host_include_root)
            .unwrap()
            .count(),
        0
    );
    let cold = run_build("cold-empty-root");
    assert_eq!(cold.compiled_translation_units, ["kernels/marlin.cu"]);
    let cold_manifest: NativeOperatorHostToolchainManifest = read_json(
        &root
            .path()
            .join("cold-empty-root/toolchain/host-static-manifest.json"),
    )
    .unwrap();
    let empty_root = fake_cuda.empty_host_include_root.display().to_string();
    assert!(cold_manifest.include_roots.contains(&empty_root));
    assert!(!cold_manifest
        .files
        .iter()
        .any(|file| Path::new(&file.logical_path).starts_with(&empty_root)));

    let hit = run_build("unchanged-empty-root");
    assert!(hit.compiled_translation_units.is_empty());
    assert_eq!(hit.cache_hit_translation_units, ["kernels/marlin.cu"]);
    assert!(!hit.commands[0].compiler_executed);

    let late_header = fake_cuda.empty_host_include_root.join("late-header.h");
    fs::write(&late_header, "#define LATE_HEADER 1\n").unwrap();
    let changed = run_build("populated-root");
    assert_eq!(changed.compiled_translation_units, ["kernels/marlin.cu"]);
    assert!(changed.cache_hit_translation_units.is_empty());
    let changed_manifest: NativeOperatorHostToolchainManifest = read_json(
        &root
            .path()
            .join("populated-root/toolchain/host-static-manifest.json"),
    )
    .unwrap();
    assert!(changed_manifest.files.iter().any(|file| {
        file.logical_path == late_header.display().to_string()
            && file.resolved_path == late_header.canonicalize().unwrap().display().to_string()
    }));
    assert_eq!(
        fs::read_to_string(&fake_cuda.compile_counter)
            .unwrap()
            .lines()
            .count(),
        2
    );
    assert_eq!(
            fs::read_to_string(&fake_cuda.invocation_counter)
                .unwrap()
                .lines()
                .count(),
            4,
            "the unchanged empty root is an nvcc-free hit; adding a header forces one probe and compile"
        );
}

#[test]
fn cuda_toolkit_manifest_accepts_internal_symlink_directories_and_rejects_escapes() {
    let root = tempfile::tempdir().unwrap();
    let fake_cuda = write_fake_nvcc(root.path());
    let internal_target = fake_cuda.root.join("targets/headers");
    fs::create_dir_all(&internal_target).unwrap();
    fs::write(internal_target.join("linked.h"), "#define LINKED 1\n").unwrap();
    let internal_link = fake_cuda.root.join("include/linked");
    symlink(&internal_target, &internal_link).unwrap();

    let manifest = build_cuda_toolkit_manifest(&fake_cuda.root).unwrap();
    assert!(manifest.entries.iter().any(|entry| {
        entry.logical_path == "include/linked/linked.h"
            && entry.resolved_path == "targets/headers/linked.h"
    }));

    fs::remove_file(&internal_link).unwrap();
    symlink("/etc", &internal_link).unwrap();
    let error = build_cuda_toolkit_manifest(&fake_cuda.root).unwrap_err();
    assert!(error.to_string().contains("escapes its canonical root"));
}
