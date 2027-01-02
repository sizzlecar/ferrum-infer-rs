//! Render architecture and NVCC flags, launch commands and capture their logs.

use super::*;

pub(super) fn object_file_name_for_host(
    index: usize,
    translation_unit: &NativeOperatorSourceFileLock,
    msvc: bool,
) -> String {
    let stem = Path::new(&translation_unit.path)
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("translation_unit");
    format!(
        "{index:08}_{}_{}.{}",
        safe_component(stem),
        &translation_unit.sha256[..8],
        if msvc { "obj" } else { "o" }
    )
}

pub(super) fn nvcc_policy_flags_for_host(
    policy: &NativeOperatorNvccPolicy,
    msvc: bool,
) -> Vec<String> {
    let mut flags = vec![
        match policy.cpp_standard {
            NativeOperatorCppStandard::Cpp17 => "-std=c++17",
        }
        .to_string(),
        match policy.optimization {
            NativeOperatorOptimization::O3 => "-O3",
        }
        .to_string(),
    ];
    if policy.use_fast_math {
        flags.push("--use_fast_math".to_string());
    }
    if policy.relaxed_constexpr {
        flags.push("--expt-relaxed-constexpr".to_string());
    }
    if policy.extended_lambda {
        flags.push("--expt-extended-lambda".to_string());
    }
    if msvc {
        // Do not let nvcc replace the SDK/search paths bound by the receipt.
        flags.extend(platform::nvcc_environment_option(msvc).map(str::to_string));
        flags.extend(["-Xcompiler".to_string(), "/MD,/EHsc,/bigobj".to_string()]);
        if policy.host_msvc_standard_cplusplus {
            flags.extend(["-Xcompiler".to_string(), "/Zc:__cplusplus".to_string()]);
        }
    }
    if policy.host_position_independent_code && !msvc {
        flags.extend(["-Xcompiler".to_string(), "-fPIC".to_string()]);
    }
    if policy.host_default_visibility && !msvc {
        flags.extend(["-Xcompiler".to_string(), "-fvisibility=default".to_string()]);
    }
    flags
}

pub(super) fn build_commands(
    request: &NativeOperatorSourceBuildRequest,
    plan: &NativeOperatorSourceBuildPlan,
    source_root: &Path,
    architecture_argument: &str,
    objects_dir: &Path,
    logs_dir: &Path,
    toolchain: Option<&NativeOperatorSourceBuildToolchain>,
    _effective_environment: &BTreeMap<String, String>,
) -> Result<Vec<NativeOperatorSourceBuildCommand>> {
    let nvcc_path = toolchain
        .map(|toolchain| toolchain.static_identity.cuda_toolkit.nvcc.path.as_str())
        .unwrap_or_else(|| request.nvcc_path.to_str().unwrap_or("<non-utf8-nvcc>"));
    let ccbin_path = toolchain
        .map(|toolchain| {
            toolchain
                .static_identity
                .host_toolchain
                .compiler
                .path
                .as_str()
        })
        .unwrap_or_else(|| request.ccbin_path.to_str().unwrap_or("<non-utf8-ccbin>"));
    let ar_path = toolchain
        .map(|toolchain| toolchain.static_identity.archiver.path.as_str())
        .unwrap_or_else(|| request.ar_path.to_str().unwrap_or("<non-utf8-ar>"));
    let msvc = toolchain
        .map(|toolchain| {
            platform::is_msvc(toolchain.static_identity.host_toolchain.host_abi.as_ref())
        })
        .unwrap_or_else(|| platform::is_msvc_compiler(ccbin_path));
    let ccbin_argument = platform::nvcc_ccbin_argument(ccbin_path, msvc)?;
    let nvcc_program = platform::nvcc_program(nvcc_path, msvc)?;
    let mut commands = Vec::with_capacity(plan.translation_units.len() + 1);
    let mut object_paths = Vec::with_capacity(plan.translation_units.len());
    for (index, translation_unit) in plan.translation_units.iter().enumerate() {
        let stem = Path::new(&translation_unit.path)
            .file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or("translation_unit");
        let object_name = object_file_name_for_host(index, translation_unit, msvc);
        let object_path = objects_dir.join(object_name);
        let depfile_name = format!("{index:08}-{stem}.d");
        let depfile_relative = format!("depfiles/{depfile_name}");
        let compiler_depfile_relative = format!("depfiles/{index:08}-{stem}.compiler.raw.d");
        let compiler_depfile_path = request.output_dir.join(&compiler_depfile_relative);
        object_paths.push(object_path.clone());
        let mut argv = vec![
            nvcc_program.clone(),
            "-c".to_string(),
            translation_unit.path.clone(),
            "-o".to_string(),
            object_path.display().to_string(),
            architecture_argument.to_string(),
            "-ccbin".to_string(),
            ccbin_argument.clone(),
            if msvc { "-MD" } else { "-MMD" }.to_string(),
            "-MF".to_string(),
            compiler_depfile_path.display().to_string(),
            "-MT".to_string(),
            platform::nvcc_dependency_target(&object_path.display().to_string(), msvc)?,
        ];
        argv.extend(plan.include_dirs.iter().map(|path| format!("-I{path}")));
        argv.extend(plan.defines.iter().map(|define| format!("-D{define}")));
        argv.extend(nvcc_policy_flags_for_host(&plan.nvcc_policy, msvc));
        argv.push("--threads".to_string());
        argv.push(request.nvcc_threads.to_string());
        commands.push(NativeOperatorSourceBuildCommand {
            translation_unit: Some(translation_unit.path.clone()),
            working_directory: source_root.display().to_string(),
            argv,
            object_file: Some(object_path.display().to_string()),
            stdout_log: relative_log(logs_dir, &format!("{index:02}-{stem}.stdout.log")),
            stderr_log: relative_log(logs_dir, &format!("{index:02}-{stem}.stderr.log")),
            object_cache_key: None,
            object_cache_status: Some(if request.plan_only {
                NativeOperatorSourceObjectCacheStatus::Plan
            } else {
                NativeOperatorSourceObjectCacheStatus::Pending
            }),
            object_cache_entry: None,
            object_sha256: None,
            object_size_bytes: None,
            object_identity: None,
            dependency_closure_sha256: plan
                .dependency_closures
                .get(index)
                .map(|closure| closure.closure_sha256.clone()),
            dependency_validation: Some(if request.plan_only {
                NativeOperatorDependencyValidation::Plan
            } else {
                NativeOperatorDependencyValidation::Pending
            }),
            compiler_depfile: Some(compiler_depfile_relative),
            compiler_depfile_sha256: None,
            depfile: Some(depfile_relative),
            depfile_sha256: None,
            depfile_producer_working_directory: None,
            depfile_producer_object_file: None,
            depfile_bindings: Vec::new(),
            observed_dependencies: Vec::new(),
            compiler_executed: false,
            elapsed_ms: None,
            return_code: None,
        });
    }
    let archive_path = request
        .output_dir
        .join(platform::archive_file(&plan.archive_file, msvc));
    let archive_argv = platform::archive_argv(
        ar_path,
        &archive_path.display().to_string(),
        object_paths.iter().map(|path| {
            if msvc {
                path.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned()
            } else {
                path.display().to_string()
            }
        }),
        msvc,
    );
    commands.push(NativeOperatorSourceBuildCommand {
        translation_unit: None,
        working_directory: if msvc { objects_dir } else { source_root }
            .display()
            .to_string(),
        argv: archive_argv,
        object_file: None,
        stdout_log: relative_log(logs_dir, "archive.stdout.log"),
        stderr_log: relative_log(logs_dir, "archive.stderr.log"),
        object_cache_key: None,
        object_cache_status: None,
        object_cache_entry: None,
        object_sha256: None,
        object_size_bytes: None,
        object_identity: None,
        dependency_closure_sha256: None,
        dependency_validation: None,
        compiler_depfile: None,
        compiler_depfile_sha256: None,
        depfile: None,
        depfile_sha256: None,
        depfile_producer_working_directory: None,
        depfile_producer_object_file: None,
        depfile_bindings: Vec::new(),
        observed_dependencies: Vec::new(),
        compiler_executed: false,
        elapsed_ms: None,
        return_code: None,
    });
    Ok(commands)
}

pub(super) fn run_logged_command(
    argv: &[String],
    stdout_path: &Path,
    stderr_path: &Path,
    working_directory: &str,
    effective_environment: &BTreeMap<String, String>,
) -> Result<ExitStatus> {
    let (program, args) = argv.split_first().ok_or_else(|| {
        NativeOperatorBuilderError::Invalid("source build command is empty".to_string())
    })?;
    let stdout = append_command_file(stdout_path)?;
    let stderr = append_command_file(stderr_path)?;
    Command::new(program)
        .args(args)
        .current_dir(working_directory)
        .env_clear()
        .envs(effective_environment)
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::from(stderr))
        .status()
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: PathBuf::from(program),
            source,
        })
}

fn append_command_file(path: &Path) -> Result<fs::File> {
    let mut file = OpenOptions::new()
        .append(true)
        .open(path)
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    file.write_all(b"execution-start\n")
        .and_then(|()| file.flush())
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    Ok(file)
}

pub(super) fn write_command_stream(
    path: &Path,
    stream: &str,
    argv: &[String],
    payload: &[u8],
) -> Result<()> {
    let command =
        serde_json::to_string(argv).map_err(|source| NativeOperatorBuilderError::Json {
            path: path.to_path_buf(),
            source,
        })?;
    let mut bytes = format!("stream={stream}\nargv={command}\n").into_bytes();
    bytes.extend_from_slice(payload);
    if !payload.ends_with(b"\n") {
        bytes.push(b'\n');
    }
    fs::write(path, bytes).map_err(|source| NativeOperatorBuilderError::Io {
        path: path.to_path_buf(),
        source,
    })
}

pub(super) fn append_command_stream(path: &Path, payload: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new()
        .append(true)
        .open(path)
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    file.write_all(payload)
        .and_then(|()| {
            if payload.ends_with(b"\n") {
                Ok(())
            } else {
                file.write_all(b"\n")
            }
        })
        .and_then(|()| file.flush())
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: path.to_path_buf(),
            source,
        })
}

pub(super) fn architecture_argument(
    architecture: NativeOperatorCudaArchitecture,
    compute_capability: &str,
) -> Result<String> {
    Ok(match architecture {
        NativeOperatorCudaArchitecture::DeviceComputeCapability => {
            format!("-arch={compute_capability}")
        }
        NativeOperatorCudaArchitecture::Compute80Ptx => "-arch=compute_80".to_string(),
        NativeOperatorCudaArchitecture::Compute80PtxWithSm120Native => {
            if compute_capability == "sm_120" {
                "-arch=sm_120".to_string()
            } else {
                "-arch=compute_80".to_string()
            }
        }
        NativeOperatorCudaArchitecture::Sm120ArchitectureSpecific => {
            if compute_capability != "sm_120" {
                return Err(NativeOperatorBuilderError::Invalid(
                    "sm120_architecture_specific requires physical sm_120".to_string(),
                ));
            }
            "-arch=sm_120a".to_string()
        }
        NativeOperatorCudaArchitecture::Sm121ArchitectureSpecific => {
            if compute_capability != "sm_121" {
                return Err(NativeOperatorBuilderError::Invalid(
                    "sm121_architecture_specific requires physical sm_121".to_string(),
                ));
            }
            "-arch=sm_121a".to_string()
        }
    })
}

pub(super) fn validate_compute_capability(value: &str) -> Result<()> {
    if value.len() >= 5
        && value.starts_with("sm_")
        && value[3..].bytes().all(|byte| byte.is_ascii_digit())
    {
        Ok(())
    } else {
        Err(NativeOperatorBuilderError::Invalid(
            "compute_capability must use sm_<digits> form".to_string(),
        ))
    }
}

fn safe_component(value: &str) -> String {
    value
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character
            } else {
                '_'
            }
        })
        .collect()
}

fn relative_log(logs_dir: &Path, file: &str) -> String {
    Path::new("logs")
        .join(logs_dir.join(file).file_name().expect("log file name"))
        .to_string_lossy()
        .replace('\\', "/")
}
