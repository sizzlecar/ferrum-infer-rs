use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, UNIX_EPOCH};

#[path = "build_support/host.rs"]
mod host;
use host::HostTools;
#[path = "build_support/gguf.rs"]
mod gguf;
#[path = "build_support/philox.rs"]
mod philox;

use ferrum_native_ops::{
    legacy_signature_matches_without_numeric_line, load_manifest,
    native_artifact_link_name_for_target, CudaNativeBuildUnit, NativeBuildArtifactCache,
    NativeBuildArtifactLookup, NativeBuildArtifactSpec, NativeOperatorArtifactSetLock,
    NativeOperatorResolveRequest, NativeOperatorResolver, NativeOperatorSystemLibrary,
    ResolvedCudaNativeBuildCoverage,
};
use ferrum_types::{
    resolve_native_operator_manifest, NativeOperatorBackend, NativeOperatorLinkage,
    NativeOperatorRequirement, LEGACY_NATIVE_OPERATOR_MANIFEST_SCHEMA_VERSION,
};
use sha2::{Digest, Sha256};

const FA2_NATIVE_MANIFEST_ENV: &str = "FERRUM_FA2_NATIVE_MANIFEST";
const FA2_NATIVE_ARTIFACT_ENV: &str = "FERRUM_FA2_NATIVE_ARTIFACT";
const FA2_NATIVE_SOURCE_SHA256_ENV: &str = "FERRUM_FA2_NATIVE_SOURCE_SHA256";
const FA2_NATIVE_INPUTS_SHA256_ENV: &str = "FERRUM_FA2_NATIVE_INPUTS_SHA256";
const FA2_NATIVE_ARTIFACT_COMPILE_ENV: &str = "FERRUM_FA2_NATIVE_ARTIFACT_COMPILE";
const NATIVE_OP_ARTIFACT_FEATURE_ENV: &str = "CARGO_FEATURE_NATIVE_OP_ARTIFACT";
const NATIVE_OPERATOR_SET_LOCK_ENV: &str = "FERRUM_NATIVE_OPERATOR_SET_LOCK";
const COMPILED_NATIVE_OPERATOR_SET_JSON_ENV: &str = "FERRUM_COMPILED_NATIVE_OPERATOR_SET_JSON";
const COMPILED_FA2_NATIVE_MANIFEST_ENV: &str = "FERRUM_COMPILED_FA2_NATIVE_MANIFEST";
const COMPILED_FA2_NATIVE_ARTIFACT_ENV: &str = "FERRUM_COMPILED_FA2_NATIVE_ARTIFACT";
const COMPILED_FA2_NATIVE_SOURCE_SHA256_ENV: &str = "FERRUM_COMPILED_FA2_NATIVE_SOURCE_SHA256";
const COMPILED_FA2_NATIVE_INPUTS_SHA256_ENV: &str = "FERRUM_COMPILED_FA2_NATIVE_INPUTS_SHA256";
const COMPILED_FA2_NATIVE_BINARY_SHA256_ENV: &str = "FERRUM_COMPILED_FA2_NATIVE_BINARY_SHA256";
const CUDA_NATIVE_BUILD_CACHE_ENV: &str = "FERRUM_CUDA_NATIVE_BUILD_CACHE";
const CUDA_NATIVE_IMPORT_DIRS_ENV: &str = "FERRUM_CUDA_NATIVE_IMPORT_DIRS";
const CUDA_NATIVE_SOURCE_POLICY_ENV: &str = "FERRUM_CUDA_NATIVE_SOURCE_POLICY";
const CUDA_BUILD_SUMMARY_RECEIPT_ENV: &str = "FERRUM_CUDA_BUILD_SUMMARY_RECEIPT";
const CUDA_BUILD_SUMMARY_RECEIPT_SCHEMA_VERSION: u64 = 1;
const CUDA_NATIVE_SIGNATURE_SCHEMA: &str = "ferrum-cuda-native-input-v2";
static CUDA_BUILD_SUMMARY_ROWS: OnceLock<Mutex<Vec<serde_json::Value>>> = OnceLock::new();

const CORE_PTX_KERNELS: &[&str] = &[
    "kernels/fused_add_rms_norm.cu",
    "kernels/fused_silu_mul.cu",
    "kernels/dense_small_m_f16.cu",
    "kernels/dense_gemv_bf16.cu",
    "kernels/vnext_bf16_silu.cu",
    "kernels/rms_norm.cu",
    "kernels/sandwich_norm.cu",
    "kernels/rope.cu",
    "kernels/decode_attention.cu",
    "kernels/residual_add.cu",
    "kernels/hyper_connection.cu",
    "kernels/routed_shared_bf16.cu",
    "kernels/routed_grouped_nvfp4.cu",
    "kernels/ple_inject.cu",
    "kernels/qsa_index.cu",
    "kernels/mxfp8_round.cu",
    "kernels/scaled_add_inplace.cu",
    "kernels/flash_decode_attention.cu",
    "kernels/paged_decode_attention.cu",
    "kernels/paged_varlen_attention.cu",
    "kernels/paged_varlen_attention_vllm.cu",
    "kernels/dequant_int4.cu",
    "kernels/batched_decode_attention.cu",
    "kernels/softmax.cu",
    "kernels/embedding_lookup.cu",
    "kernels/flash_attn_full.cu",
    "kernels/batched_flash_decode_attention.cu",
    "kernels/qk_norm_rope.cu",
    "kernels/split_qkv_norm_rope_into_paged_cache.cu",
    "kernels/transpose.cu",
    "kernels/kv_cache_append.cu",
    "kernels/split_qkv.cu",
    "kernels/add_bias.cu",
    "kernels/layer_norm.cu",
    "kernels/gelu.cu",
    "kernels/decode_attention_hm.cu",
    "kernels/gather_columns.cu",
    "kernels/moe_combine.cu",
    "kernels/moe_router.cu",
    "kernels/moe_align_block_size.cu",
    "kernels/moe_align_block_size_pair_ids.cu",
    "kernels/moe_build_pairs.cu",
    "kernels/int8_paged_decode_attention.cu",
    "kernels/argmax_rows.cu",
    "kernels/split_qkv_norm_rope_into_paged_cache_vllm.cu",
    "kernels/gated_delta_rule.cu",
    "kernels/gated_delta_chunk32.cu",
    "kernels/qsa_paged_prefill_256.cu",
    "kernels/linear_attention.cu",
    "kernels/vnext_causal_attention.cu",
    gguf::KERNEL,
    "kernels/mxfp4_marlin_prepare.cu",
    "kernels/gpt_oss_attention.cu",
    "kernels/gpt_oss_moe.cu",
    "kernels/qwen35_paged_qkv.cu",
];

const CORE_PTX_HEADERS: &[&str] = &[
    "kernels/common.cuh",
    "kernels/gated_delta_decode128.cuh",
    "kernels/vnext_causal_attention_impl.cuh",
    "kernels/paged_varlen_attention_vllm_impl.cuh",
    "kernels/paged_decode_bf16_256.cuh",
    "kernels/qsa_indexed_bf16_256.cuh",
    "kernels/routed_grouped_nvfp4_16.cuh",
    "kernels/vnext_comfy_convrot.cuh",
    "kernels/vnext_comfy_convrot_rows.cuh",
    "kernels/vnext_comfy_convrot_embedding.cuh",
    "kernels/vnext_fused_head_rms_partial_rope.cuh",
    "kernels/vnext_head_rms_partial_rope_single_round_bf16.cuh",
    "kernels/vnext_row_rms_addcmul.cuh",
    "kernels/vnext_head_axis_pack.cuh",
    "kernels/vnext_head_fp8_roundtrip_bf16.cuh",
    "kernels/vnext_float_cast.cuh",
    "kernels/vnext_channel_bias_add_bf16.cuh",
    "kernels/vnext_row_center_bf16.cuh",
    "kernels/vnext_masked_tile_mean_bf16_f32.cuh",
    "kernels/vnext_signal_f32.cuh",
    "kernels/vnext_batched_f32.cuh",
    "kernels/vnext_packed_swiglu_bf16.cuh",
    "kernels/vnext_row_selected_rms_modulation_bf16.cuh",
    "kernels/vnext_pointwise_f32.cuh",
    "kernels/vnext_gelu_f32.cuh",
    "kernels/vnext_reshape_copy_f32.cuh",
    "kernels/vnext_row_scatter_f32.cuh",
    "kernels/vnext_channelwise_f32.cuh",
    "kernels/vnext_row_selected_modulation.cuh",
    "kernels/vnext_row_selected_bf16.cuh",
    "kernels/vnext_batched_suffix_append_f32.cuh",
    "kernels/vnext_layer_norm_f32.cuh",
    "kernels/vnext_cnn_f32.cuh",
    "kernels/vnext_philox_f32.cuh",
    "kernels/vnext_f32_norm_rope.cuh",
];
const BLOCK_DECODE_HEADER: &str = "kernels/vnext_gguf_blocks.cuh";

fn cuda_root_from_env() -> Option<PathBuf> {
    for key in [
        "CUDA_HOME",
        "CUDA_PATH",
        "CUDA_ROOT",
        "CUDA_TOOLKIT_ROOT_DIR",
    ] {
        println!("cargo:rerun-if-env-changed={key}");
        if let Some(value) = env::var_os(key) {
            let path = PathBuf::from(value);
            if path.join("include").join("cuda.h").is_file() {
                return Some(path);
            }
        }
    }
    None
}

fn file_fingerprint(path: &str) -> String {
    let meta = fs::metadata(path).unwrap_or_else(|e| panic!("metadata {path}: {e}"));
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in &bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{path}:len={}:fnv1a64={hash:016x}", meta.len())
}

fn sha256_file_fingerprint(path: &Path) -> String {
    let bytes = fs::read(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    format!(
        "{}:len={}:sha256={:x}",
        path.display(),
        bytes.len(),
        Sha256::digest(&bytes)
    )
}

fn sha256_file_digest(path: &Path) -> String {
    let bytes = fs::read(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    format!("{:x}", Sha256::digest(&bytes))
}

fn resolve_program(program: &Path) -> PathBuf {
    let candidates = HostTools::current().executable_candidates(program);
    if program.components().count() > 1 {
        return candidates
            .iter()
            .find(|candidate| candidate.is_file())
            .map(PathBuf::as_path)
            .unwrap_or(program)
            .canonicalize()
            .unwrap_or_else(|_| program.to_path_buf());
    }
    env::var_os("PATH")
        .into_iter()
        .flat_map(|value| env::split_paths(&value).collect::<Vec<_>>())
        .flat_map(|directory| {
            candidates
                .iter()
                .map(move |candidate| directory.join(candidate))
        })
        .find(|candidate| candidate.is_file())
        .and_then(|candidate| candidate.canonicalize().ok())
        .unwrap_or_else(|| program.to_path_buf())
}

fn command_version_fingerprint(program: &Path, version_args: &[&str]) -> String {
    let resolved = resolve_program(program);
    let metadata = fs::metadata(&resolved)
        .ok()
        .map(|metadata| {
            let modified = metadata
                .modified()
                .ok()
                .and_then(|value| value.duration_since(UNIX_EPOCH).ok())
                .map(|value| format!("{}.{:09}", value.as_secs(), value.subsec_nanos()))
                .unwrap_or_else(|| "unknown".to_string());
            format!("len={}:mtime={modified}", metadata.len())
        })
        .unwrap_or_else(|| "metadata=unavailable".to_string());
    let content = fs::read(&resolved)
        .map(|bytes| format!("sha256={:x}", Sha256::digest(bytes)))
        .unwrap_or_else(|_| "sha256=unavailable".to_owned());
    let output = std::process::Command::new(&resolved)
        .args(version_args)
        .output();
    match output {
        Ok(output) => {
            let mut bytes = output.stdout;
            bytes.extend_from_slice(&output.stderr);
            format!(
                "program={}:resolved={}:{}:{}:status={:?}:sha256={:x}",
                program.display(),
                resolved.display(),
                metadata,
                content,
                output.status.code(),
                Sha256::digest(&bytes)
            )
        }
        Err(error) => format!(
            "program={}:resolved={}:{}:{}:spawn_error={error}",
            program.display(),
            resolved.display(),
            metadata,
            content
        ),
    }
}

fn cuda_native_toolchain_identity() -> &'static str {
    static IDENTITY: OnceLock<String> = OnceLock::new();
    IDENTITY.get_or_init(|| {
        for key in [
            "TARGET",
            "HOST",
            "NVCC_CCBIN",
            "CC",
            "CXX",
            "NVCC_PREPEND_FLAGS",
            "NVCC_APPEND_FLAGS",
        ] {
            println!("cargo:rerun-if-env-changed={key}");
        }
        let cuda_root = cuda_root_from_env();
        let host_tools = HostTools::current();
        let nvcc = resolve_program(&host_tools.nvcc(cuda_root.as_deref()));
        if nvcc.is_absolute() && nvcc.is_file() {
            println!("cargo:rerun-if-changed={}", nvcc.display());
        }
        let ccbin = env::var_os("NVCC_CCBIN")
            .or_else(|| env::var_os("CC"))
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(host_tools.c_compiler()));
        let cxx = env::var_os("CXX")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(host_tools.cpp_compiler()));
        let compiler_args: &[&str] = if host_tools == HostTools::WindowsMsvc {
            &["/Bv"]
        } else {
            &["--version"]
        };
        let archiver_args: &[&str] = if host_tools == HostTools::WindowsMsvc {
            &["/?"]
        } else {
            &["--version"]
        };
        let mut lines = vec![
            format!("schema={CUDA_NATIVE_SIGNATURE_SCHEMA}"),
            format!("target={}", env::var("TARGET").unwrap_or_default()),
            format!("host={}", env::var("HOST").unwrap_or_default()),
            format!(
                "cuda_root={}",
                cuda_root
                    .as_deref()
                    .map(Path::display)
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "<path-search>".to_string())
            ),
            format!(
                "nvcc={}",
                command_version_fingerprint(&nvcc, &["--version"])
            ),
            format!(
                "ccbin={}",
                command_version_fingerprint(&ccbin, compiler_args)
            ),
            format!("cxx={}", command_version_fingerprint(&cxx, compiler_args)),
            format!(
                "ar={}",
                command_version_fingerprint(&PathBuf::from(host_tools.archiver()), archiver_args)
            ),
        ];
        for key in [
            "NVCC_CCBIN",
            "CC",
            "CXX",
            "NVCC_PREPEND_FLAGS",
            "NVCC_APPEND_FLAGS",
        ] {
            lines.push(format!(
                "env.{key}={}",
                env::var(key).unwrap_or_else(|_| "<unset>".to_string())
            ));
        }
        if host_tools == HostTools::WindowsMsvc {
            for key in [
                "INCLUDE",
                "LIB",
                "LIBPATH",
                "VCToolsInstallDir",
                "WindowsSdkDir",
                "WindowsSDKVersion",
                "WindowsSdkVerBinPath",
                "UniversalCRTSdkDir",
                "UCRTVersion",
            ] {
                println!("cargo:rerun-if-env-changed={key}");
                lines.push(format!("env.{key}={}", env::var(key).unwrap_or_default()));
            }
        }
        if let Some(cuda_root) = cuda_root {
            for relative in ["include/cuda.h", "include/cuda_runtime.h"] {
                let path = cuda_root.join(relative);
                if path.is_file() {
                    println!("cargo:rerun-if-changed={}", path.display());
                    lines.push(sha256_file_fingerprint(&path));
                } else {
                    lines.push(format!("{}=<missing>", path.display()));
                }
            }
        }
        lines.join("\n")
    })
}

fn cuda_native_input_signature(content_signature: &str) -> String {
    format!("{content_signature}\n{}", cuda_native_toolchain_identity())
}

fn signature_hash(signature: &str) -> String {
    format!("sha256:{:x}", Sha256::digest(signature.as_bytes()))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CudaNativeSourcePolicy {
    Allow,
    CacheOnly,
}

fn configured_cuda_native_source_policy() -> CudaNativeSourcePolicy {
    static POLICY: OnceLock<CudaNativeSourcePolicy> = OnceLock::new();
    *POLICY.get_or_init(|| {
        println!("cargo:rerun-if-env-changed={CUDA_NATIVE_SOURCE_POLICY_ENV}");
        match env::var(CUDA_NATIVE_SOURCE_POLICY_ENV)
            .unwrap_or_else(|_| "allow".to_string())
            .as_str()
        {
            "allow" => CudaNativeSourcePolicy::Allow,
            "cache-only" => CudaNativeSourcePolicy::CacheOnly,
            value => panic!(
                "{CUDA_NATIVE_SOURCE_POLICY_ENV} must be `allow` or `cache-only`, got {value:?}"
            ),
        }
    })
}

fn enforce_cuda_native_source_policy(artifact: &str, reason: &str, signature: &str) {
    if configured_cuda_native_source_policy() == CudaNativeSourcePolicy::CacheOnly {
        emit_cuda_build_summary(
            artifact,
            "rejected",
            reason,
            Duration::from_millis(0),
            signature,
        );
        panic!(
            "CUDA native cache-only policy rejected source compilation: \
artifact={artifact} reason={reason} inputs_hash={}",
            signature_hash(signature)
        );
    }
}

fn emit_cuda_build_summary(
    artifact: &str,
    status: &str,
    reason: &str,
    elapsed: std::time::Duration,
    signature: &str,
) {
    eprintln!(
        "[cuda-build-summary] artifact={artifact} status={status} reason={reason} \
elapsed_ms={} inputs_hash={}",
        elapsed.as_millis(),
        signature_hash(signature)
    );
    CUDA_BUILD_SUMMARY_ROWS
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .expect("CUDA build summary rows lock must not be poisoned")
        .push(serde_json::json!({
            "artifact": artifact,
            "status": status,
            "reason": reason,
            "elapsed_ms": elapsed.as_millis(),
            "inputs_hash": signature_hash(signature),
        }));
}

fn initialize_cuda_build_summary_receipt() {
    println!("cargo:rerun-if-env-changed={CUDA_BUILD_SUMMARY_RECEIPT_ENV}");
    CUDA_BUILD_SUMMARY_ROWS
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .expect("CUDA build summary rows lock must not be poisoned")
        .clear();
    let Some(raw_path) = env::var_os(CUDA_BUILD_SUMMARY_RECEIPT_ENV) else {
        return;
    };
    let path = PathBuf::from(raw_path);
    assert!(
        path.is_absolute(),
        "{CUDA_BUILD_SUMMARY_RECEIPT_ENV} must be an absolute path"
    );
    match fs::symlink_metadata(&path) {
        Ok(metadata) => {
            assert!(
                metadata.file_type().is_file() && !metadata.file_type().is_symlink(),
                "{CUDA_BUILD_SUMMARY_RECEIPT_ENV} must name a regular file when it exists: {}",
                path.display()
            );
            fs::remove_file(&path).unwrap_or_else(|error| {
                panic!(
                    "failed to remove stale CUDA build summary receipt {}: {error}",
                    path.display()
                )
            });
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => panic!(
            "failed to inspect CUDA build summary receipt {}: {error}",
            path.display()
        ),
    }
}

fn finalize_cuda_build_summary_receipt() {
    let Some(raw_path) = env::var_os(CUDA_BUILD_SUMMARY_RECEIPT_ENV) else {
        return;
    };
    let path = PathBuf::from(raw_path);
    let parent = path.parent().unwrap_or_else(|| {
        panic!(
            "{CUDA_BUILD_SUMMARY_RECEIPT_ENV} has no parent: {}",
            path.display()
        )
    });
    assert!(
        parent.is_dir(),
        "{CUDA_BUILD_SUMMARY_RECEIPT_ENV} parent is not a directory: {}",
        parent.display()
    );
    let rows = CUDA_BUILD_SUMMARY_ROWS
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .expect("CUDA build summary rows lock must not be poisoned")
        .clone();
    let payload = serde_json::to_vec_pretty(&serde_json::json!({
        "schema_version": CUDA_BUILD_SUMMARY_RECEIPT_SCHEMA_VERSION,
        "artifact_type": "ferrum_cuda_build_summary_receipt",
        "rows": rows,
    }))
    .expect("CUDA build summary receipt must serialize");
    let file_name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or_else(|| {
            panic!(
                "{CUDA_BUILD_SUMMARY_RECEIPT_ENV} must have a UTF-8 file name: {}",
                path.display()
            )
        });
    let temporary = parent.join(format!(".{file_name}.{}.tmp", std::process::id()));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .unwrap_or_else(|error| {
            panic!(
                "failed to create CUDA build summary receipt temporary {}: {error}",
                temporary.display()
            )
        });
    file.write_all(&payload).unwrap_or_else(|error| {
        panic!(
            "failed to write CUDA build summary receipt temporary {}: {error}",
            temporary.display()
        )
    });
    file.write_all(b"\n").unwrap_or_else(|error| {
        panic!(
            "failed to terminate CUDA build summary receipt temporary {}: {error}",
            temporary.display()
        )
    });
    file.sync_all().unwrap_or_else(|error| {
        panic!(
            "failed to sync CUDA build summary receipt temporary {}: {error}",
            temporary.display()
        )
    });
    drop(file);
    fs::rename(&temporary, &path).unwrap_or_else(|error| {
        let _ = fs::remove_file(&temporary);
        panic!(
            "failed to publish CUDA build summary receipt {}: {error}",
            path.display()
        )
    });
}

fn optional_non_empty_env(key: &str) -> Option<String> {
    println!("cargo:rerun-if-env-changed={key}");
    env::var(key)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn required_native_env(key: &str, value: Option<String>) -> String {
    value.unwrap_or_else(|| {
        panic!("{key} is required when configuring an FA2 native operator artifact")
    })
}

fn normalize_compute_capability(raw: &str) -> String {
    let value = raw.trim();
    if let Some(rest) = value.strip_prefix("sm_") {
        return format!("sm_{}", rest.replace('.', ""));
    }
    format!("sm_{}", value.replace('.', ""))
}

fn native_static_link_name(path: &Path) -> String {
    let target = env::var("TARGET").expect("TARGET must be set by Cargo");
    native_artifact_link_name_for_target(path, NativeOperatorLinkage::Static, &target)
        .unwrap_or_else(|error| panic!("{error}"))
}

fn native_dynamic_link_name(path: &Path) -> String {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_else(|| {
            panic!(
                "native operator artifact has no UTF-8 file name: {}",
                path.display()
            )
        });
    if let Some(stripped) = name
        .strip_prefix("lib")
        .and_then(|name| name.strip_suffix(".dylib"))
    {
        if !stripped.is_empty() {
            return stripped.to_string();
        }
    }
    if let Some(rest) = name.strip_prefix("lib") {
        if let Some((stripped, _version)) = rest.split_once(".so") {
            if !stripped.is_empty() {
                return stripped.to_string();
            }
        }
    }
    panic!(
        "dynamic native operator artifact must be named lib<name>.so* or lib<name>.dylib, got {}",
        path.display()
    );
}

fn required_cuda_native_build_units() -> Vec<CudaNativeBuildUnit> {
    [
        (
            "CARGO_FEATURE_CUDA_SAGE_VSA_FP4",
            CudaNativeBuildUnit::SageVsaFp4CpuLists,
        ),
        (
            "CARGO_FEATURE_CUDA_CUTLASS_NVFP4",
            CudaNativeBuildUnit::CutlassNvfp4Matmul,
        ),
        (
            "CARGO_FEATURE_CUDA_CUTLASS_FP8",
            CudaNativeBuildUnit::CutlassFp8ScaledMm,
        ),
        (
            "CARGO_FEATURE_CUDA_CUTLASS_FUSED_F32_ATTENTION",
            CudaNativeBuildUnit::CutlassFusedF32Attention,
        ),
        (
            "CARGO_FEATURE_CUDA_CUTLASS_INT8_FUSED_OUTPUT",
            CudaNativeBuildUnit::CutlassInt8FusedOutput,
        ),
        ("CARGO_FEATURE_MARLIN", CudaNativeBuildUnit::Marlin),
        ("CARGO_FEATURE_VLLM_MARLIN", CudaNativeBuildUnit::VllmMarlin),
        (
            "CARGO_FEATURE_CUDA_UPSTREAM_LINEAR",
            CudaNativeBuildUnit::UpstreamLinear,
        ),
        (
            "CARGO_FEATURE_CUDA_UPSTREAM_Q6_F32_LINEAR",
            CudaNativeBuildUnit::UpstreamQ6F32Linear,
        ),
        (
            "CARGO_FEATURE_CUDA_UPSTREAM_EXTRA_LINEAR",
            CudaNativeBuildUnit::UpstreamExtraLinear,
        ),
        (
            "CARGO_FEATURE_VLLM_MOE_MARLIN",
            CudaNativeBuildUnit::VllmMoeMarlin,
        ),
        (
            "CARGO_FEATURE_VLLM_PAGED_ATTN_V2",
            CudaNativeBuildUnit::VllmPagedAttentionV2,
        ),
        (
            "CARGO_FEATURE_CUDA_INDEXED_CAUSAL_ATTENTION",
            CudaNativeBuildUnit::VllmIndexedPagedAttentionV2,
        ),
    ]
    .into_iter()
    .filter_map(|(feature, unit)| env::var_os(feature).is_some().then_some(unit))
    .collect()
}

fn reject_incomplete_native_artifact_set(lock_path: &Path, error: &dyn std::fmt::Display) -> ! {
    panic!(
        "native operator artifact set {} does not cover the active CUDA build graph: {error}",
        lock_path.display()
    )
}

fn link_native_operator_artifact_set() -> Option<ResolvedCudaNativeBuildCoverage> {
    let start = Instant::now();
    let feature_enabled = env::var_os(NATIVE_OP_ARTIFACT_FEATURE_ENV).is_some();
    println!("cargo:rerun-if-env-changed={NATIVE_OP_ARTIFACT_FEATURE_ENV}");
    let mut required_build_units = required_cuda_native_build_units();
    let lock_path = optional_non_empty_env(NATIVE_OPERATOR_SET_LOCK_ENV);
    let Some(lock_path) = lock_path else {
        if !required_build_units.is_empty() {
            panic!(
                "CUDA native build units [{}] are artifact-only; set \
                 {NATIVE_OPERATOR_SET_LOCK_ENV} to a complete native operator set lock. \
                 Source compilation is available only through ferrum-native-ops-builder",
                required_build_units
                    .iter()
                    .map(|unit| unit.as_str())
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }
        println!("cargo:rustc-env={COMPILED_NATIVE_OPERATOR_SET_JSON_ENV}=[]");
        return None;
    };
    if !feature_enabled {
        panic!("{NATIVE_OPERATOR_SET_LOCK_ENV} requires --features native-op-artifact");
    }
    for legacy_key in [
        FA2_NATIVE_MANIFEST_ENV,
        FA2_NATIVE_ARTIFACT_ENV,
        FA2_NATIVE_SOURCE_SHA256_ENV,
        FA2_NATIVE_INPUTS_SHA256_ENV,
    ] {
        if env::var_os(legacy_key).is_some() {
            panic!("{NATIVE_OPERATOR_SET_LOCK_ENV} cannot be combined with legacy {legacy_key}");
        }
    }

    let lock_path = PathBuf::from(lock_path);
    println!("cargo:rerun-if-changed={}", lock_path.display());
    let compute_capability = normalize_compute_capability(
        &env::var("CUDA_COMPUTE_CAP").unwrap_or_else(|_| detect_cuda_compute_cap()),
    );
    let target = env::var("TARGET").expect("TARGET must be set by Cargo");
    let resolved_set = NativeOperatorArtifactSetLock::load_and_resolve_for_target(
        &lock_path,
        Some(&compute_capability),
        &target,
    )
    .unwrap_or_else(|error| {
        panic!(
            "failed to resolve native operator artifact set {}: {error}",
            lock_path.display()
        )
    });
    // XQA is an additive capability of the selected, locked artifact set.
    // Existing CUDA locks remain valid without it; a present package must
    // satisfy the full ABI before any Rust extern references are enabled.
    if resolved_set.artifacts.iter().any(|artifact| {
        artifact.resolved.manifest.operator
            == CudaNativeBuildUnit::FlashinferXqa.artifact_operator()
    }) {
        required_build_units.push(CudaNativeBuildUnit::FlashinferXqa);
    }
    if resolved_set.artifacts.iter().any(|artifact| artifact.resolved.manifest.operator == CudaNativeBuildUnit::FlashinferGdnPrefill.artifact_operator()) {
        required_build_units.push(CudaNativeBuildUnit::FlashinferGdnPrefill);
    }
    let build_coverage =
        match ResolvedCudaNativeBuildCoverage::resolve(&resolved_set, required_build_units) {
            Ok(coverage) => coverage,
            Err(error) => reject_incomplete_native_artifact_set(&lock_path, &error),
        };
    if build_coverage.contains(CudaNativeBuildUnit::FlashinferGdnPrefill) {
        println!("cargo:rustc-cfg=ferrum_native_flashinfer_gdn");
    }
    if build_coverage.contains(CudaNativeBuildUnit::FlashinferXqa) {
        println!("cargo:rustc-cfg=ferrum_native_flashinfer_xqa");
    }

    let cuda_root = cuda_root_from_env();
    if let Some(cuda_root) = cuda_root.as_ref() {
        let target = env::var("TARGET").expect("TARGET must be set by Cargo");
        let library_dir = host::cuda_library_directory(cuda_root, &target);
        if library_dir.is_dir() {
            println!("cargo:rustc-link-search=native={}", library_dir.display());
        }
    }
    let mut system_libraries = BTreeSet::new();
    let mut inventory = Vec::with_capacity(resolved_set.artifacts.len());
    for artifact in &resolved_set.artifacts {
        let resolved = &artifact.resolved;
        if resolved.manifest.backend != NativeOperatorBackend::Cuda {
            panic!(
                "ferrum-kernels CUDA artifact set rejects non-CUDA operator {} ({:?})",
                resolved.manifest.operator, resolved.manifest.backend
            );
        }
        println!(
            "cargo:rerun-if-changed={}",
            resolved.manifest_path.display()
        );
        println!(
            "cargo:rerun-if-changed={}",
            resolved.artifact_path.display()
        );
        let parent = resolved
            .artifact_path
            .parent()
            .unwrap_or_else(|| Path::new("."));
        println!("cargo:rustc-link-search=native={}", parent.display());
        match resolved.manifest.linkage {
            NativeOperatorLinkage::Static => println!(
                "cargo:rustc-link-lib=static={}",
                native_static_link_name(&resolved.artifact_path)
            ),
            NativeOperatorLinkage::Dynamic => println!(
                "cargo:rustc-link-lib=dylib={}",
                native_dynamic_link_name(&resolved.artifact_path)
            ),
        }
        system_libraries.extend(artifact.lock.system_libraries.iter().copied());
        // Optional additive launch capability. Do not emit any extern reference
        // when an older, otherwise compatible archive lacks the complete ABI.
        if resolved.manifest.operator == "ferrum.cuda.upstream_linear"
            && resolved.manifest.operator_abi_version == "1"
            && resolved.manifest.linkage == NativeOperatorLinkage::Static
            && [
                "ferrum_upstream_mmvq_pdl_support_v1",
                "ferrum_upstream_mmvq_pdl_pack_v2",
                "ferrum_upstream_mmvq_pdl_dot_v1",
                "ferrum_upstream_mmvq_pdl_cast_v2",
            ]
            .iter()
            .all(|required| {
                resolved
                    .manifest
                    .exports
                    .iter()
                    .any(|export| export.as_str() == *required)
            })
        {
            println!("cargo:rustc-cfg=ferrum_native_mmvq_pdl");
        }
        if resolved.manifest.operator
            == ferrum_native_ops::cutlass_int8_fused_output::CUTLASS_INT8_FUSED_OUTPUT_OPERATOR
            && resolved.manifest.operator_abi_version == "1"
            && resolved.manifest.linkage == NativeOperatorLinkage::Static
            && ferrum_native_ops::cutlass_int8_fused_output::CUTLASS_INT8_FUSED_OUTPUT_BIAS_EXPORTS
                .iter()
                .all(|symbol| {
                    resolved
                        .manifest
                        .exports
                        .iter()
                        .any(|e| e.as_str() == *symbol)
                })
        {
            println!("cargo:rustc-cfg=ferrum_native_int8_output_bias");
        }
        inventory.push(serde_json::json!({
            "schema_version": resolved.manifest.schema_version,
            "operator": resolved.manifest.operator,
            "operator_abi_version": resolved.manifest.operator_abi_version,
            "ferrum_native_abi_version": resolved.manifest.ferrum_native_abi_version,
            "backend": resolved.manifest.backend,
            "linkage": resolved.manifest.linkage,
            "g03_catalog_sha256": resolved.manifest.g03_catalog_sha256,
            "abi_contract_sha256": resolved.manifest.abi_contract_sha256,
            "descriptor_export": resolved.manifest.descriptor_export,
            "operation_bindings": resolved.manifest.operation_bindings,
            "exports": resolved.manifest.exports,
            "source_package_sha256": resolved.manifest.source_package.sha256,
            "inputs_sha256": resolved.manifest.inputs_sha256,
            "binary_sha256": resolved.artifact_sha256,
        }));
    }
    for library in system_libraries {
        let link_name = match library {
            NativeOperatorSystemLibrary::CudaDriver => "cuda",
            NativeOperatorSystemLibrary::CudaRuntime => "cudart",
            NativeOperatorSystemLibrary::Cublas => "cublas",
            NativeOperatorSystemLibrary::CublasLt => "cublasLt",
            NativeOperatorSystemLibrary::MsvcRuntime => {
                assert_eq!(
                    env::var("TARGET").as_deref(),
                    Ok("x86_64-pc-windows-msvc"),
                    "MSVC runtime libraries require the Windows MSVC target"
                );
                println!("cargo:rustc-link-lib=dylib=msvcrt");
                "msvcprt"
            }
            NativeOperatorSystemLibrary::StdCxx => {
                if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
                    "c++"
                } else {
                    "stdc++"
                }
            }
        };
        println!("cargo:rustc-link-lib=dylib={link_name}");
    }
    let inventory_json =
        serde_json::to_string(&inventory).expect("native operator inventory must serialize");
    println!("cargo:rustc-env={COMPILED_NATIVE_OPERATOR_SET_JSON_ENV}={inventory_json}");
    let operator_binaries = resolved_set
        .artifacts
        .iter()
        .map(|artifact| {
            format!(
                "{}={}",
                artifact.lock.operator, artifact.resolved.artifact_sha256
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    emit_cuda_build_summary(
        "native_operator_artifact_set",
        "linked",
        "manifest-v3-artifact-set-v5-validated",
        start.elapsed(),
        &format!(
            "lock={}:lock_sha256={}:catalog={}:operators={}:operator_binaries={}:build_units={}",
            resolved_set.lock_path.display(),
            sha256_file_digest(&resolved_set.lock_path),
            resolved_set.g03_catalog_sha256,
            resolved_set.artifacts.len(),
            operator_binaries,
            build_coverage
                .iter()
                .map(CudaNativeBuildUnit::as_str)
                .collect::<Vec<_>>()
                .join(",")
        ),
    );
    Some(build_coverage)
}

fn emit_native_artifact_build_unit(unit: CudaNativeBuildUnit) {
    let summary_artifact = match unit {
        CudaNativeBuildUnit::CutlassFp8ScaledMm => "cutlass_fp8_scaled_mm",
        CudaNativeBuildUnit::CutlassNvfp4Matmul => "cutlass_nvfp4_matmul",
        CudaNativeBuildUnit::SageVsaFp4CpuLists => "sage_vsa_fp4_cpu_lists",
        CudaNativeBuildUnit::CutlassFusedF32Attention => "cutlass_fused_f32_attention",
        CudaNativeBuildUnit::CutlassInt8FusedOutput => "cutlass_int8_fused_output",
        CudaNativeBuildUnit::FlashinferXqa => "flashinfer_xqa",
        CudaNativeBuildUnit::FlashinferGdnPrefill => "flashinfer_gdn_prefill",
        CudaNativeBuildUnit::Marlin => "marlin",
        CudaNativeBuildUnit::VllmMarlin => "vllm_marlin",
        CudaNativeBuildUnit::VllmMoeMarlin => "vllm_moe_marlin",
        CudaNativeBuildUnit::VllmPagedAttentionV2 => "vllm_paged_attn",
        CudaNativeBuildUnit::VllmIndexedPagedAttentionV2 => "vllm_indexed_paged_attn",
        CudaNativeBuildUnit::UpstreamLinear => "upstream_linear",
        CudaNativeBuildUnit::UpstreamExtraLinear => "upstream_extra_linear",
        CudaNativeBuildUnit::UpstreamQ6F32Linear => "upstream_q6_f32_linear",
    };
    emit_cuda_build_summary(
        summary_artifact,
        "artifact",
        "native-operator-artifact-set",
        Duration::ZERO,
        unit.artifact_operator(),
    );
}

fn link_fa2_native_operator_artifact() {
    let start = Instant::now();
    let feature_enabled = env::var_os(NATIVE_OP_ARTIFACT_FEATURE_ENV).is_some();
    println!("cargo:rerun-if-env-changed={NATIVE_OP_ARTIFACT_FEATURE_ENV}");

    let manifest = optional_non_empty_env(FA2_NATIVE_MANIFEST_ENV);
    let artifact = optional_non_empty_env(FA2_NATIVE_ARTIFACT_ENV);
    let source_sha256 = optional_non_empty_env(FA2_NATIVE_SOURCE_SHA256_ENV);
    let inputs_sha256 = optional_non_empty_env(FA2_NATIVE_INPUTS_SHA256_ENV);
    let configured = manifest.is_some() || artifact.is_some();
    let pinned_without_artifact =
        (source_sha256.is_some() || inputs_sha256.is_some()) && !configured;

    if !feature_enabled {
        if configured || pinned_without_artifact {
            panic!(
                "FA2 native operator artifact build config requires --features native-op-artifact"
            );
        }
        println!("cargo:rustc-env={FA2_NATIVE_ARTIFACT_COMPILE_ENV}=not_configured");
        return;
    }
    if !configured {
        if pinned_without_artifact {
            panic!(
                "FA2 native operator sha256 pins require {FA2_NATIVE_MANIFEST_ENV} and {FA2_NATIVE_ARTIFACT_ENV}"
            );
        }
        println!("cargo:rustc-env={FA2_NATIVE_ARTIFACT_COMPILE_ENV}=not_configured");
        emit_cuda_build_summary(
            "fa2_native_operator",
            "skipped",
            "native-op-artifact-feature-enabled-without-manifest",
            start.elapsed(),
            "fa2-native-operator=not-configured",
        );
        return;
    }

    let manifest = PathBuf::from(required_native_env(FA2_NATIVE_MANIFEST_ENV, manifest));
    let artifact = PathBuf::from(required_native_env(FA2_NATIVE_ARTIFACT_ENV, artifact));
    println!("cargo:rerun-if-changed={}", manifest.display());
    println!("cargo:rerun-if-changed={}", artifact.display());
    let legacy_manifest = load_manifest(&manifest).unwrap_or_else(|error| {
        panic!(
            "failed to load legacy FA2 native operator manifest {}: {error}",
            manifest.display()
        )
    });
    if legacy_manifest.schema_version != LEGACY_NATIVE_OPERATOR_MANIFEST_SCHEMA_VERSION {
        panic!(
            "provider-bound native operators must use {NATIVE_OPERATOR_SET_LOCK_ENV}; \
             legacy {FA2_NATIVE_MANIFEST_ENV} only accepts schema v1"
        );
    }

    let compute_capability = normalize_compute_capability(
        &env::var("CUDA_COMPUTE_CAP").unwrap_or_else(|_| detect_cuda_compute_cap()),
    );
    let request = NativeOperatorResolveRequest::new(
        "fa2",
        NativeOperatorBackend::Cuda,
        manifest.clone(),
        artifact.clone(),
    )
    .with_operator_abi_version(legacy_manifest.operator_abi_version.clone())
    .with_ferrum_native_abi_version(legacy_manifest.ferrum_native_abi_version.clone())
    .with_compute_capability(compute_capability.clone());
    let resolved = NativeOperatorResolver
        .resolve(&request)
        .unwrap_or_else(|err| {
            panic!(
                "failed to resolve FA2 native operator artifact manifest={} artifact={}: {err}",
                manifest.display(),
                artifact.display()
            )
        });
    let mut requirement = NativeOperatorRequirement::cuda("fa2", compute_capability);
    requirement.operator_abi_version = resolved.manifest.operator_abi_version.clone();
    requirement.ferrum_native_abi_version = resolved.manifest.ferrum_native_abi_version.clone();
    requirement.source_package_sha256 = source_sha256;
    requirement.inputs_sha256 = inputs_sha256;
    requirement.binary_sha256 = Some(resolved.artifact_sha256.clone());
    resolve_native_operator_manifest(Some(&resolved.manifest), &requirement).unwrap_or_else(|err| {
        panic!(
            "FA2 native operator artifact does not satisfy build requirement manifest={} artifact={}: {err}",
            manifest.display(),
            artifact.display()
        )
    });

    let parent = resolved
        .artifact_path
        .parent()
        .unwrap_or_else(|| Path::new("."));
    println!("cargo:rustc-link-search=native={}", parent.display());
    match resolved.manifest.linkage {
        NativeOperatorLinkage::Static => {
            println!(
                "cargo:rustc-link-lib=static={}",
                native_static_link_name(&resolved.artifact_path)
            );
        }
        NativeOperatorLinkage::Dynamic => {
            println!(
                "cargo:rustc-link-lib=dylib={}",
                native_dynamic_link_name(&resolved.artifact_path)
            );
        }
    }
    println!("cargo:rustc-env={FA2_NATIVE_ARTIFACT_COMPILE_ENV}=linked");
    println!(
        "cargo:rustc-env={COMPILED_FA2_NATIVE_MANIFEST_ENV}={}",
        resolved.manifest_path.display()
    );
    println!(
        "cargo:rustc-env={COMPILED_FA2_NATIVE_ARTIFACT_ENV}={}",
        resolved.artifact_path.display()
    );
    println!(
        "cargo:rustc-env={COMPILED_FA2_NATIVE_SOURCE_SHA256_ENV}={}",
        resolved.manifest.source_package.sha256
    );
    println!(
        "cargo:rustc-env={COMPILED_FA2_NATIVE_INPUTS_SHA256_ENV}={}",
        resolved.manifest.inputs_sha256
    );
    println!(
        "cargo:rustc-env={COMPILED_FA2_NATIVE_BINARY_SHA256_ENV}={}",
        resolved.artifact_sha256
    );
    emit_cuda_build_summary(
        "fa2_native_operator",
        "linked",
        "manifest-validated-artifact-linked",
        start.elapsed(),
        &format!(
            "manifest={}:artifact={}:binary_sha256={}",
            resolved.manifest_path.display(),
            resolved.artifact_path.display(),
            resolved.artifact_sha256
        ),
    );
}

enum CacheState {
    Fresh(&'static str),
    Stale(&'static str),
}

struct CudaNativeBuildCache {
    cache: NativeBuildArtifactCache,
    import_dirs: Vec<PathBuf>,
}

fn configured_cuda_native_build_cache() -> Option<CudaNativeBuildCache> {
    println!("cargo:rerun-if-env-changed={CUDA_NATIVE_BUILD_CACHE_ENV}");
    println!("cargo:rerun-if-env-changed={CUDA_NATIVE_IMPORT_DIRS_ENV}");
    let cache_root = env::var_os(CUDA_NATIVE_BUILD_CACHE_ENV)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    let import_dirs = env::var_os(CUDA_NATIVE_IMPORT_DIRS_ENV)
        .filter(|value| !value.is_empty())
        .map(|value| env::split_paths(&value).collect::<Vec<_>>())
        .unwrap_or_default();
    let Some(cache_root) = cache_root else {
        if !import_dirs.is_empty() {
            panic!("{CUDA_NATIVE_IMPORT_DIRS_ENV} requires {CUDA_NATIVE_BUILD_CACHE_ENV}");
        }
        return None;
    };
    if !cache_root.is_absolute() {
        panic!(
            "{CUDA_NATIVE_BUILD_CACHE_ENV} must be absolute, got {}",
            cache_root.display()
        );
    }
    for import_dir in &import_dirs {
        if !import_dir.is_absolute() || !import_dir.is_dir() {
            panic!(
                "{CUDA_NATIVE_IMPORT_DIRS_ENV} entries must be absolute directories, got {}",
                import_dir.display()
            );
        }
    }
    let cache = NativeBuildArtifactCache::new(&cache_root).unwrap_or_else(|error| {
        panic!(
            "failed to configure CUDA native build cache {}: {error}",
            cache_root.display()
        )
    });
    eprintln!(
        "[cuda-native-build-cache] root={} import_dirs={} toolchain_hash={}",
        cache.root().display(),
        import_dirs.len(),
        signature_hash(cuda_native_toolchain_identity())
    );
    Some(CudaNativeBuildCache { cache, import_dirs })
}

fn artifact_stamp_matches(
    stamp: &Path,
    signature: &str,
    cache_promotion_signatures: &[&str],
    import_migration_signatures: &[&str],
    obsolete_numeric_line_prefix: Option<&str>,
) -> bool {
    fs::read_to_string(stamp).is_ok_and(|existing| {
        std::iter::once(signature)
            .chain(
                cache_promotion_signatures
                    .iter()
                    .chain(import_migration_signatures)
                    .copied(),
            )
            .any(|candidate| {
                existing == candidate
                    || obsolete_numeric_line_prefix.is_some_and(|prefix| {
                        legacy_signature_matches_without_numeric_line(&existing, candidate, prefix)
                    })
            })
    })
}

fn publish_cuda_build_artifact(
    config: Option<&CudaNativeBuildCache>,
    artifact_id: &str,
    file_name: &str,
    signature: &str,
    source: &Path,
) {
    let Some(config) = config else {
        return;
    };
    let spec = NativeBuildArtifactSpec::new(artifact_id, file_name, signature)
        .unwrap_or_else(|error| panic!("invalid CUDA build artifact identity: {error}"));
    let receipt = config.cache.publish(&spec, source).unwrap_or_else(|error| {
        panic!(
            "failed to publish CUDA build artifact {artifact_id} from {}: {error}",
            source.display()
        )
    });
    eprintln!(
        "[cuda-native-build-cache] artifact={artifact_id} status=published \
sha256={} bytes={} entry={}",
        receipt.artifact_sha256,
        receipt.artifact_size_bytes,
        receipt.cache_entry.display()
    );
}

fn restore_cuda_build_artifact(
    config: Option<&CudaNativeBuildCache>,
    out_dir: &Path,
    artifact_id: &str,
    file_name: &str,
    stamp_file_name: &str,
    signature: &str,
    cache_promotion_signatures: &[&str],
    import_migration_signatures: &[&str],
) -> Option<String> {
    restore_cuda_build_artifact_with_import_migration(
        config,
        out_dir,
        artifact_id,
        file_name,
        stamp_file_name,
        signature,
        cache_promotion_signatures,
        import_migration_signatures,
        None,
    )
}

fn restore_cuda_build_artifact_with_import_migration(
    config: Option<&CudaNativeBuildCache>,
    out_dir: &Path,
    artifact_id: &str,
    file_name: &str,
    stamp_file_name: &str,
    signature: &str,
    cache_promotion_signatures: &[&str],
    import_migration_signatures: &[&str],
    obsolete_numeric_line_prefix: Option<&str>,
) -> Option<String> {
    let config = config?;
    let spec = NativeBuildArtifactSpec::new(artifact_id, file_name, signature)
        .unwrap_or_else(|error| panic!("invalid CUDA build artifact identity: {error}"));
    let destination = out_dir.join(file_name);
    match config
        .cache
        .restore(&spec, &destination)
        .unwrap_or_else(|error| {
            panic!("failed to restore CUDA build artifact {artifact_id}: {error}")
        }) {
        NativeBuildArtifactLookup::Hit(receipt) => {
            fs::write(out_dir.join(stamp_file_name), signature).unwrap_or_else(|error| {
                panic!("failed to write restored CUDA build artifact stamp: {error}")
            });
            eprintln!(
                "[cuda-native-build-cache] artifact={artifact_id} status=cache_hit \
sha256={} entry={}",
                receipt.artifact_sha256,
                receipt.cache_entry.display()
            );
            return Some("shared-native-build-cache".to_string());
        }
        NativeBuildArtifactLookup::Miss { .. } => {}
    }

    for migration_signature in cache_promotion_signatures {
        let migration_spec =
            NativeBuildArtifactSpec::new(artifact_id, file_name, *migration_signature)
                .unwrap_or_else(|error| {
                    panic!("invalid CUDA build artifact migration identity: {error}")
                });
        let migrated = match config
            .cache
            .restore(&migration_spec, &destination)
            .unwrap_or_else(|error| {
                panic!("failed to restore CUDA build artifact migration {artifact_id}: {error}")
            }) {
            NativeBuildArtifactLookup::Hit(receipt) => receipt,
            NativeBuildArtifactLookup::Miss { .. } => continue,
        };
        let published = config
            .cache
            .publish(&spec, &destination)
            .unwrap_or_else(|error| {
                panic!("failed to promote CUDA build artifact migration {artifact_id}: {error}")
            });
        assert_eq!(
            published.artifact_sha256, migrated.artifact_sha256,
            "promoted CUDA build artifact hash drifted"
        );
        assert_eq!(
            published.artifact_size_bytes, migrated.artifact_size_bytes,
            "promoted CUDA build artifact size drifted"
        );
        fs::write(out_dir.join(stamp_file_name), signature).unwrap_or_else(|error| {
            panic!("failed to write promoted CUDA build artifact stamp: {error}")
        });
        eprintln!(
            "[cuda-native-build-cache] artifact={artifact_id} status=promoted \
source_signature_sha256={} target_signature_sha256={} sha256={}",
            migration_spec.input_signature_sha256(),
            spec.input_signature_sha256(),
            published.artifact_sha256,
        );
        return Some("promoted-compatible-native-build-cache".to_string());
    }

    for import_dir in &config.import_dirs {
        let import_artifact = import_dir.join(file_name);
        let import_stamp = import_dir.join(stamp_file_name);
        if !import_artifact.is_file()
            || !artifact_stamp_matches(
                &import_stamp,
                signature,
                cache_promotion_signatures,
                import_migration_signatures,
                obsolete_numeric_line_prefix,
            )
        {
            continue;
        }
        let published = config
            .cache
            .publish(&spec, &import_artifact)
            .unwrap_or_else(|error| {
                panic!(
                    "failed to import CUDA build artifact {artifact_id} from {}: {error}",
                    import_artifact.display()
                )
            });
        match config
            .cache
            .restore(&spec, &destination)
            .unwrap_or_else(|error| {
                panic!("failed to restore imported CUDA build artifact {artifact_id}: {error}")
            }) {
            NativeBuildArtifactLookup::Hit(_) => {}
            NativeBuildArtifactLookup::Miss { reason } => {
                panic!("imported CUDA build artifact {artifact_id} was not restorable: {reason}")
            }
        }
        fs::write(out_dir.join(stamp_file_name), signature).unwrap_or_else(|error| {
            panic!("failed to write imported CUDA build artifact stamp: {error}")
        });
        eprintln!(
            "[cuda-native-build-cache] artifact={artifact_id} status=imported \
sha256={} import_dir={}",
            published.artifact_sha256,
            import_dir.display()
        );
        return Some(format!("imported-native-output:{}", import_dir.display()));
    }
    None
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(ferrum_native_mmvq_pdl)");
    println!("cargo:rustc-check-cfg=cfg(ferrum_native_int8_output_bias)");
    println!("cargo:rustc-check-cfg=cfg(ferrum_native_flashinfer_xqa)");
    println!("cargo:rustc-check-cfg=cfg(ferrum_native_flashinfer_gdn)");
    initialize_cuda_build_summary_receipt();
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build_support/host.rs");
    if env::var_os("CARGO_FEATURE_CUDA").is_some()
        && env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
    {
        assert_eq!(
            env::var("TARGET").as_deref(),
            Ok("x86_64-pc-windows-msvc"),
            "native Windows CUDA requires the x86_64 MSVC target"
        );
        assert!(
            !env::var("CARGO_CFG_TARGET_FEATURE")
                .unwrap_or_default()
                .split(',')
                .any(|feature| feature == "crt-static"),
            "native Windows CUDA operators require the dynamic MSVC CRT; remove crt-static"
        );
    }
    let native_artifact_coverage = link_native_operator_artifact_set();
    if native_artifact_coverage.is_none() {
        link_fa2_native_operator_artifact();
    }

    // Link Accelerate framework on macOS (provides cblas_sgemm, vDSP_*)
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }

    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        finalize_cuda_build_summary_receipt();
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set by cargo"));
    let _native_source_policy = configured_cuda_native_source_policy();
    let native_build_cache = configured_cuda_native_build_cache();
    let out_dir_clone = out_dir.clone();
    compile_core_ptx(&out_dir_clone, native_build_cache.as_ref());

    let native_artifact_coverage = native_artifact_coverage
        .expect("CUDA native build units require a resolved native operator artifact set");
    for unit in required_cuda_native_build_units() {
        assert!(
            native_artifact_coverage.contains(unit),
            "resolved native operator artifact set lost required CUDA build unit {}",
            unit.as_str()
        );
        emit_native_artifact_build_unit(unit);
    }
    if native_artifact_coverage.contains(CudaNativeBuildUnit::FlashinferXqa) {
        emit_native_artifact_build_unit(CudaNativeBuildUnit::FlashinferXqa);
    }

    // Legacy compatibility switch. The source-linked FA2 path has moved out of
    // the main repository; enabling this feature must not compile vendored
    // FlashAttention/CUTLASS input from crates/.
    if env::var_os("CARGO_FEATURE_FA2_SOURCE").is_some() {
        report_fa2_source_obsolete();
    }
    finalize_cuda_build_summary_receipt();
}

fn detect_cuda_compute_cap() -> String {
    println!("cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP");
    if let Ok(value) = env::var("CUDA_COMPUTE_CAP") {
        println!("cargo:rustc-env=CUDA_COMPUTE_CAP={value}");
        return value;
    }

    let output = std::process::Command::new("nvidia-smi")
        .arg("--query-gpu=compute_cap")
        .arg("--format=csv,noheader")
        .output()
        .expect("nvidia-smi failed while detecting CUDA compute capability");
    if !output.status.success() {
        panic!("nvidia-smi failed while detecting CUDA compute capability");
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let cap = stdout
        .lines()
        .next()
        .expect("missing nvidia-smi compute_cap output")
        .trim()
        .replace('.', "");
    if cap.is_empty() {
        panic!("empty CUDA compute capability from nvidia-smi");
    }
    println!("cargo:rustc-env=CUDA_COMPUTE_CAP={cap}");
    cap
}

fn core_ptx_signature(kernel: &str, flags: &[String]) -> String {
    let mut lines = Vec::with_capacity(2 + flags.len() + CORE_PTX_HEADERS.len());
    lines.push(format!("label=core-ptx"));
    lines.push(format!("kernel={kernel}"));
    lines.extend(flags.iter().map(|f| format!("flag={f}")));
    lines.push(file_fingerprint(kernel));
    lines.extend(CORE_PTX_HEADERS.iter().map(|p| file_fingerprint(p)));
    if matches!(kernel, gguf::KERNEL | "kernels/vnext_bf16_silu.cu") {
        lines.push(file_fingerprint(BLOCK_DECODE_HEADER));
    }
    if kernel == gguf::KERNEL {
        lines.extend(gguf::INPUTS.iter().map(|path| file_fingerprint(path)));
    }
    lines.join("\n")
}

fn content_core_ptx_signature(kernel: &str, flags: &[String]) -> String {
    let mut lines = Vec::with_capacity(2 + flags.len() + CORE_PTX_HEADERS.len());
    lines.push("label=core-ptx".to_string());
    lines.push(format!("kernel={kernel}"));
    lines.extend(flags.iter().map(|flag| format!("flag={flag}")));
    lines.push(sha256_file_fingerprint(Path::new(kernel)));
    lines.extend(
        CORE_PTX_HEADERS
            .iter()
            .map(|path| sha256_file_fingerprint(Path::new(path))),
    );
    if matches!(kernel, gguf::KERNEL | "kernels/vnext_bf16_silu.cu") {
        lines.push(sha256_file_fingerprint(Path::new(BLOCK_DECODE_HEADER)));
    }
    if kernel == gguf::KERNEL {
        lines.extend(
            gguf::INPUTS
                .iter()
                .map(|path| sha256_file_fingerprint(Path::new(path))),
        );
    }
    lines.join("\n")
}

fn core_ptx_cache_state(out_dir: &Path, kernel: &str, signature: &str) -> CacheState {
    let stem = Path::new(kernel)
        .file_stem()
        .and_then(|s| s.to_str())
        .expect("kernel filename");
    let ptx = out_dir.join(format!("{stem}.ptx"));
    let stamp = out_dir.join(format!("{stem}.ptx.stamp"));
    if !ptx.is_file() {
        return CacheState::Stale("missing-ptx");
    }
    if !stamp.is_file() {
        return CacheState::Stale("missing-stamp");
    }
    match fs::read_to_string(&stamp) {
        Ok(existing) if existing == signature => CacheState::Fresh("signature-match"),
        Ok(_) => CacheState::Stale("signature-changed"),
        Err(_) => CacheState::Stale("stamp-read-error"),
    }
}

fn write_core_ptx_stamp(out_dir: &Path, kernel: &str, signature: &str) {
    let stem = Path::new(kernel)
        .file_stem()
        .and_then(|s| s.to_str())
        .expect("kernel filename");
    let stamp = out_dir.join(format!("{stem}.ptx.stamp"));
    fs::write(&stamp, signature)
        .unwrap_or_else(|e| panic!("[core-ptx] failed to write stamp {}: {e}", stamp.display()));
}

fn write_core_ptx_bindings(out_dir: &Path) {
    let mut content = String::new();
    for kernel in CORE_PTX_KERNELS {
        let stem = Path::new(kernel)
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("kernel filename");
        content.push_str(&format!(
            "pub const {}: &str = include_str!(concat!(env!(\"OUT_DIR\"), \"/{}.ptx\"));\n",
            stem.to_uppercase().replace('.', "_"),
            stem
        ));
    }
    let ptx_rs = out_dir.join("ptx.rs");
    if fs::read_to_string(&ptx_rs).ok().as_deref() != Some(content.as_str()) {
        fs::write(&ptx_rs, content)
            .unwrap_or_else(|e| panic!("[core-ptx] failed to write {}: {e}", ptx_rs.display()));
    }
}

fn compile_core_ptx(out_dir: &Path, native_build_cache: Option<&CudaNativeBuildCache>) {
    println!("cargo:rerun-if-changed={BLOCK_DECODE_HEADER}");
    for path in CORE_PTX_KERNELS.iter().chain(CORE_PTX_HEADERS.iter()) {
        println!("cargo:rerun-if-changed={path}");
    }
    println!("cargo:rerun-if-env-changed=NVCC_CCBIN");
    for path in gguf::INPUTS {
        println!("cargo:rerun-if-changed={path}");
    }
    gguf::write_tables(out_dir);

    let cuda_root = cuda_root_from_env();
    let cuda_include = cuda_root.as_ref().map(|root| root.join("include"));
    if let Some(cuda_include) = &cuda_include {
        println!(
            "cargo:rustc-env=CUDA_INCLUDE_DIR={}",
            cuda_include.display()
        );
    }
    let host_tools = HostTools::current();
    let selected_nvcc = resolve_program(&host_tools.nvcc(cuda_root.as_deref()));
    let nvcc = host_tools
        .nvcc_invocation(&selected_nvcc)
        .unwrap_or_else(|error| panic!("[core-ptx] invalid NVCC invocation: {error}"));
    let invocation_identity = || {
        (host_tools == HostTools::WindowsMsvc).then(|| {
            let actual = nvcc.canonicalize().unwrap_or_else(|error| {
                panic!(
                    "[core-ptx] cannot resolve NVCC invocation {}: {error}",
                    nvcc.display()
                )
            });
            assert_eq!(
                actual, selected_nvcc,
                "[core-ptx] NVCC invocation must select the recorded compiler"
            );
            sha256_file_fingerprint(&actual)
        })
    };
    let selected_nvcc_identity = invocation_identity();
    let compute_cap = detect_cuda_compute_cap();
    let ccbin = env::var("NVCC_CCBIN").ok();
    let environment_option = HostTools::current().nvcc_environment_option();
    let mut flags = vec![
        format!("nvcc={}", nvcc.display()),
        format!("arch=sm_{compute_cap}"),
        "-Ikernels".to_string(),
        "--expt-relaxed-constexpr".to_string(),
        "-std=c++17".to_string(),
        "-O3".to_string(),
        "--use_fast_math".to_string(),
    ];
    flags.extend(environment_option.map(str::to_string));
    if let Some(cuda_include) = &cuda_include {
        flags.push(format!("-I{}", cuda_include.display()));
    }
    if let Some(ccbin) = &ccbin {
        flags.push(format!("ccbin={ccbin}"));
    }

    for kernel in CORE_PTX_KERNELS {
        let start = Instant::now();
        let mut flags = flags.clone();
        let native_nvfp4 = *kernel == "kernels/routed_grouped_nvfp4.cu"
            && matches!(compute_cap.as_str(), "120" | "121");
        let arch = if native_nvfp4 {
            println!("cargo:rustc-env=FERRUM_ROUTED_NVFP4_COMPUTE_CAP={compute_cap}");
            flags.push("-DFERRUM_HAS_NVFP4_MMA".into());
            flags.push(format!("--gpu-architecture=sm_{compute_cap}a"));
            format!("sm_{compute_cap}a")
        } else {
            format!("sm_{compute_cap}")
        };
        // Exact dequantization, residual sums and token selection must retain
        // IEEE subnormals and division rounding. Include this policy in both
        // the cache identity and the actual compiler invocation.
        let precise_math = matches!(
            *kernel,
            gguf::KERNEL
                | "kernels/dense_gemv_bf16.cu"
                | "kernels/residual_add.cu"
                | "kernels/hyper_connection.cu"
                | "kernels/routed_shared_bf16.cu"
                | "kernels/routed_grouped_nvfp4.cu"
                | "kernels/ple_inject.cu" | "kernels/qsa_index.cu" | "kernels/mxfp8_round.cu"
                | "kernels/argmax_rows.cu"
                | "kernels/vnext_bf16_silu.cu"
        );
        let precise_transcendental = matches!(*kernel, "kernels/vnext_bf16_silu.cu" | "kernels/gated_delta_chunk32.cu" | "kernels/qsa_paged_prefill_256.cu");
        if precise_math || precise_transcendental {
            flags.retain(|flag| flag != "--use_fast_math");
        }
        if precise_math {
            flags.push("--fmad=false".into());
        }
        if precise_transcendental {
            flags.extend(["--ftz=false", "--prec-div=true", "--prec-sqrt=true"].map(str::to_owned));
        }
        if *kernel == gguf::KERNEL {
            flags.push(format!("-I{}", out_dir.display()));
        }
        let mut legacy_signature = core_ptx_signature(kernel, &flags);
        let mut content_signature = content_core_ptx_signature(kernel, &flags);
        if *kernel == "kernels/vnext_bf16_silu.cu" {
            let identity = philox::identity(
                &nvcc,
                cuda_root.as_deref(),
                kernel,
                &flags,
                HostTools::current() == HostTools::Unix,
            )
            .unwrap_or_else(|error| panic!("[core-ptx] {error}"));
            println!("cargo:rustc-env=FERRUM_PHILOX_BUILD_IDENTITY_SHA256={identity}");
            let extra = format!("\nphilox-transitive-input-sha256={identity}");
            legacy_signature.push_str(&extra);
            content_signature.push_str(&extra);
        }
        let signature = cuda_native_input_signature(&content_signature);
        let stem = Path::new(kernel)
            .file_stem()
            .and_then(|value| value.to_str())
            .expect("kernel filename");
        let file_name = format!("{stem}.ptx");
        let stamp_file_name = format!("{stem}.ptx.stamp");
        let artifact_id = format!("core_ptx.{stem}");
        match core_ptx_cache_state(out_dir, kernel, &signature) {
            CacheState::Fresh(reason) => {
                publish_cuda_build_artifact(
                    native_build_cache,
                    &artifact_id,
                    &file_name,
                    &signature,
                    &out_dir.join(&file_name),
                );
                emit_cuda_build_summary(
                    &format!("core-ptx:{}", Path::new(kernel).display()),
                    "cache_hit",
                    reason,
                    start.elapsed(),
                    &signature,
                );
            }
            CacheState::Stale(reason) => {
                if let Some(cache_reason) = restore_cuda_build_artifact(
                    native_build_cache,
                    out_dir,
                    &artifact_id,
                    &file_name,
                    &stamp_file_name,
                    &signature,
                    &[],
                    &[&legacy_signature],
                ) {
                    emit_cuda_build_summary(
                        &format!("core-ptx:{}", Path::new(kernel).display()),
                        "cache_hit",
                        &cache_reason,
                        start.elapsed(),
                        &signature,
                    );
                    continue;
                }
                enforce_cuda_native_source_policy(
                    &format!("core-ptx:{}", Path::new(kernel).display()),
                    reason,
                    &signature,
                );
                assert_eq!(
                    invocation_identity(),
                    selected_nvcc_identity,
                    "[core-ptx] NVCC changed before compilation"
                );
                let mut command = std::process::Command::new(&nvcc);
                command
                    .arg(format!("--gpu-architecture={arch}"))
                    .arg("--ptx")
                    .args(["--default-stream", "per-thread"])
                    .args([
                        "--output-directory",
                        out_dir.to_str().expect("OUT_DIR utf8"),
                    ])
                    .arg("-Ikernels")
                    .arg("--expt-relaxed-constexpr")
                    .arg("-std=c++17")
                    .arg("-O3");
                if native_nvfp4 {
                    command.arg("-DFERRUM_HAS_NVFP4_MMA");
                }
                if precise_math {
                    command.arg("--fmad=false");
                } else if !precise_transcendental {
                    command.arg("--use_fast_math");
                }
                if precise_transcendental {
                    command.args(["--ftz=false", "--prec-div=true", "--prec-sqrt=true"]);
                }
                if *kernel == gguf::KERNEL {
                    command.arg(format!("-I{}", out_dir.display()));
                }
                command.args(environment_option);
                if let Some(cuda_include) = &cuda_include {
                    command.arg(format!("-I{}", cuda_include.display()));
                }
                if let Some(ccbin) = &ccbin {
                    if HostTools::current() == HostTools::Unix {
                        // Preserve the existing Unix build configuration.
                        command.arg("-allow-unsupported-compiler");
                    }
                    command.args(["-ccbin", ccbin]);
                }
                command.arg(kernel);
                let output = command
                    .output()
                    .unwrap_or_else(|e| panic!("[core-ptx] nvcc spawn failed for {kernel}: {e}"));
                if !output.status.success() {
                    panic!(
                        "[core-ptx] nvcc failed compiling {kernel}: {:?}\n\n# stdout\n{}\n\n# stderr\n{}",
                        command,
                        String::from_utf8_lossy(&output.stdout),
                        String::from_utf8_lossy(&output.stderr)
                    );
                }
                assert_eq!(
                    invocation_identity(),
                    selected_nvcc_identity,
                    "[core-ptx] NVCC changed during compilation"
                );
                write_core_ptx_stamp(out_dir, kernel, &signature);
                publish_cuda_build_artifact(
                    native_build_cache,
                    &artifact_id,
                    &file_name,
                    &signature,
                    &out_dir.join(&file_name),
                );
                emit_cuda_build_summary(
                    &format!("core-ptx:{}", Path::new(kernel).display()),
                    "built",
                    reason,
                    start.elapsed(),
                    &signature,
                );
            }
        }
    }
    write_core_ptx_bindings(out_dir);
}

fn report_fa2_source_obsolete() {
    println!("cargo:warning=feature fa2-source is obsolete; use a Ferrum native operator artifact for FA2");
    println!("cargo:rustc-env=FERRUM_FA2_SOURCE_COMPILE=obsolete");
    emit_cuda_build_summary(
        "fa2_source",
        "skipped",
        "obsolete-native-operator-artifact-required",
        Duration::from_millis(0),
        "fa2-source=obsolete",
    );
}
