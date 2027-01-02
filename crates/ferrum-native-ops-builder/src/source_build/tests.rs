//! Unix fixtures for locked builds with a local compiler and a simulated CUDA toolkit.

mod cache;
mod plan;
mod receipt;
mod toolchain;

use std::os::unix::fs::{symlink, PermissionsExt};

use super::host_toolchain::HOST_TOOLCHAIN_PROGRAMS;
use super::*;

fn definition() -> NativeOperatorSourceDefinition {
    NativeOperatorSourceDefinition {
        schema_version: NATIVE_OPERATOR_SOURCE_DEFINITION_SCHEMA_VERSION,
        operator: CudaNativeBuildUnit::Marlin.artifact_operator().to_string(),
        source_package_kind: "ferrum-native-source-bundle".to_string(),
        source_package_revision: "fixture".to_string(),
        upstream_sources: vec![NativeOperatorUpstreamSource {
            repository: "https://example.invalid/marlin.git".to_string(),
            revision: "abc123".to_string(),
            license: "Apache-2.0".to_string(),
        }],
        translation_units: vec!["kernels/marlin.cu".to_string()],
        headers: vec!["kernels/marlin.h".to_string()],
        dependency_closures: vec![NativeOperatorTranslationUnitDependencies {
            translation_unit: "kernels/marlin.cu".to_string(),
            headers: vec!["kernels/marlin.h".to_string()],
        }],
        include_dirs: vec!["kernels".to_string()],
        defines: vec!["FERRUM_FIXTURE=1".to_string()],
        nvcc_policy: NativeOperatorNvccPolicy {
            cpp_standard: NativeOperatorCppStandard::Cpp17,
            optimization: NativeOperatorOptimization::O3,
            use_fast_math: false,
            relaxed_constexpr: false,
            extended_lambda: false,
            host_position_independent_code: true,
            host_default_visibility: false,
            host_msvc_standard_cplusplus: false,
        },
        architecture: NativeOperatorCudaArchitecture::Compute80Ptx,
        archive_file: "libmarlin.a".to_string(),
    }
}

fn write_fixture(root: &Path) -> (PathBuf, PathBuf) {
    let source_root = root.join("source");
    fs::create_dir_all(source_root.join("kernels")).unwrap();
    fs::create_dir_all(source_root.join("kernels/core")).unwrap();
    fs::write(
        source_root.join("kernels/marlin.cu"),
        "#include \"marlin.h\"\n\
             int marlin_cuda(void) { return MARLIN - 1; }\n\
             int marlin_cuda_moe(void) { return 0; }\n",
    )
    .unwrap();
    fs::write(source_root.join("kernels/marlin.h"), "#define MARLIN 1\n").unwrap();
    let definition_path = root.join("source-definition.json");
    write_json(&definition_path, &definition()).unwrap();
    (source_root, definition_path)
}

struct FakeCudaToolkit {
    root: PathBuf,
    nvcc: PathBuf,
    ccbin: PathBuf,
    empty_host_include_root: PathBuf,
    compile_counter: PathBuf,
    invocation_counter: PathBuf,
    host_compiler_invocation_counter: PathBuf,
    host_driver_config: PathBuf,
}

#[derive(Clone, Copy)]
enum FakeDepfileMode {
    Valid,
    MissingDeclaredHeader,
    UndeclaredExternal,
}

fn write_fake_nvcc(root: &Path) -> FakeCudaToolkit {
    write_fake_nvcc_with_mode(root, FakeDepfileMode::Valid)
}

fn write_fake_nvcc_with_mode(root: &Path, mode: FakeDepfileMode) -> FakeCudaToolkit {
    let toolkit_root = root.join("fake-cuda");
    for directory in ["bin/crt", "include", "nvvm/bin", "nvvm/libdevice"] {
        fs::create_dir_all(toolkit_root.join(directory)).unwrap();
    }
    for (relative, contents) in [
        ("bin/bin2c", "fake bin2c\n"),
        ("bin/crt/link.stub", "fake link stub\n"),
        ("bin/cudafe++", "fake cudafe\n"),
        ("bin/ptxas", "fake ptxas\n"),
        ("bin/fatbinary", "fake fatbinary\n"),
        ("bin/nvlink", "fake nvlink\n"),
        ("include/cuda.h", "#define CUDA_VERSION 12040\n"),
        ("nvvm/bin/cicc", "fake cicc\n"),
        ("nvvm/libdevice/libdevice.10.bc", "fake libdevice\n"),
    ] {
        fs::write(toolkit_root.join(relative), contents).unwrap();
    }
    let path = toolkit_root.join("bin/nvcc");
    let counter = root.join("fake-nvcc-compile-count");
    let invocation_counter = root.join("fake-nvcc-invocation-count");
    let host_root = root.join("fake-host-toolchain");
    let compile_tail = match mode {
            FakeDepfileMode::Valid => format!(
                "/usr/bin/cc -x c -c \"$src\" -o \"$out\" || exit $?\n\
                 declared_header=''\n\
                 case \"$src\" in */marlin.cu) declared_header=' kernels/core/../marlin.h' ;; esac\n\
                 printf '%s: %s%s %s %s\\n' \"$dep_target\" \"$src\" \"$declared_header\" '{}' '{}' > \"$depfile\"\n",
                toolkit_root.join("bin/../include/cuda.h").display(),
                host_root.join("include/stddef.h").display(),
            ),
            FakeDepfileMode::MissingDeclaredHeader => {
                "/usr/bin/cc -x c -MMD -MF \"$depfile\" -MT \"$dep_target\" -c \"$src\" -o \"$out\" || exit $?\n\
                 printf '%s: %s\\n' \"$dep_target\" \"$src\" > \"$depfile\"\n"
                    .to_string()
            }
            FakeDepfileMode::UndeclaredExternal => {
                "/usr/bin/cc -x c -MMD -MF \"$depfile\" -MT \"$dep_target\" -c \"$src\" -o \"$out\" || exit $?\n\
                 printf '%s: %s kernels/marlin.h /etc/hosts\\n' \"$dep_target\" \"$src\" > \"$depfile\"\n"
                    .to_string()
            }
        };
    fs::write(
        &path,
        format!(
            "#!/bin/sh\n\
             printf 'invoke:%s\\n' \"$*\" >> '{}'\n\
             if [ \"$1\" = \"--version\" ]; then echo 'fake nvcc 12.4'; exit 0; fi\n\
             src=''\n\
             out=''\n\
             depfile=''\n\
             dep_target=''\n\
             while [ \"$#\" -gt 0 ]; do\n\
               case \"$1\" in\n\
                 -c) src=\"$2\"; shift 2 ;;\n\
                 -o) out=\"$2\"; shift 2 ;;\n\
                 -MF) depfile=\"$2\"; shift 2 ;;\n\
                 -MT) dep_target=\"$2\"; shift 2 ;;\n\
                 *) shift ;;\n\
               esac\n\
             done\n\
             build_dir=$(dirname \"$(dirname \"$out\")\")\n\
             receipt=\"$build_dir/source-build.receipt.json\"\n\
             test -s \"$receipt\"\n\
             grep -q '\"status\": \"reject\"' \"$receipt\"\n\
             grep -q '\"failure_class\": \"build_incomplete\"' \"$receipt\"\n\
             printf 'compile\\n' >> '{}'\n\
             {}",
            invocation_counter.display(),
            counter.display(),
            compile_tail
        ),
    )
    .unwrap();
    let mut permissions = fs::metadata(&path).unwrap().permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(&path, permissions).unwrap();

    fs::create_dir_all(host_root.join("bin")).unwrap();
    fs::create_dir_all(host_root.join("include")).unwrap();
    let empty_host_include_root = host_root.join("empty-include");
    fs::create_dir_all(&empty_host_include_root).unwrap();
    fs::write(
        host_root.join("include/stddef.h"),
        "#define FAKE_SIZE_T 1\n",
    )
    .unwrap();
    for program in HOST_TOOLCHAIN_PROGRAMS {
        fs::write(
            host_root.join("bin").join(program),
            format!("fake host tool {program}\n"),
        )
        .unwrap();
    }
    fs::write(
        host_root.join("bin/driver.specs"),
        "fake host driver configuration\n",
    )
    .unwrap();
    let ccbin = host_root.join("bin/c++");
    let host_compiler_invocation_counter = root.join("fake-host-compiler-invocation-count");
    let host_driver_config = root.join("fake-host-driver.conf");
    fs::write(&host_driver_config, "external driver option v1\n").unwrap();
    fs::write(
            &ccbin,
            format!(
                "#!/bin/sh\n\
                 printf 'invoke:%s\\n' \"$*\" >> '{}'\n\
                 case \"$1\" in\n\
                   --version) echo 'fake host compiler 1.0'; exit 0 ;;\n\
                   -dumpmachine) echo 'x86_64-ferrum-linux-gnu'; exit 0 ;;\n\
                   -E) echo '#include <...> search starts here:' >&2; echo ' {}' >&2; echo ' {}' >&2; echo 'End of search list.' >&2; exit 0 ;;\n\
                   -###) test \"$2\" = '-pipe' || exit 3; echo 'fake cc1plus -O2 -x c++' >&2; cat '{}' >&2; exit 0 ;;\n\
                   -print-prog-name=*) name=${{1#*=}}; echo '{}/bin/'\"$name\"; exit 0 ;;\n\
                 esac\n\
                 exit 2\n",
                host_compiler_invocation_counter.display(),
                host_root.join("include").display(),
                empty_host_include_root.display(),
                host_driver_config.display(),
                host_root.display(),
            ),
        )
        .unwrap();
    let mut permissions = fs::metadata(&ccbin).unwrap().permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(&ccbin, permissions).unwrap();
    FakeCudaToolkit {
        root: toolkit_root,
        nvcc: path,
        ccbin,
        empty_host_include_root,
        compile_counter: counter,
        invocation_counter,
        host_compiler_invocation_counter,
        host_driver_config,
    }
}
