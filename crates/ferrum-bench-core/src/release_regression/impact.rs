//! Conservative component mapping for a complete PR or release diff.
//! Declared backend modules and native build inputs narrow accelerator reach. Shared
//! and unfamiliar paths retain component-wide scope; model identity is not inferred.
mod test_modules;

use super::types::{Backend, ChangeArea, Impact, PathImpact};
use std::collections::BTreeSet;

const ALL_AREAS: &[ChangeArea] = &ChangeArea::ALL;

/// Analyze the union of changed repository-relative paths. Callers must supply
/// the complete diff, including removed/renamed-away paths, and handle git errors.
/// Empty input means no changed paths; it is not a claim of release coverage.
/// Unknown/malformed paths retain their identity and expand to every area.
/// Output is deterministic and independent of input order or duplicate paths.
pub fn analyze_paths<I, S>(paths: I) -> Impact
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let paths: BTreeSet<String> = paths
        .into_iter()
        .map(|path| path.as_ref().to_owned())
        .collect();
    let mut result = Impact {
        areas: Vec::new(),
        paths: Vec::new(),
        unknown_paths: Vec::new(),
        product_contract_changed: false,
    };
    for path in paths {
        let classification = classify(&path);
        let (areas, reason) = match classification {
            Some(value) => value,
            None => {
                result.unknown_paths.push(path.clone());
                (
                    ALL_AREAS.to_vec(),
                    "unmapped path: retain full component scope and require review",
                )
            }
        };
        if matches!(path.as_str(), "README.md" | "README_zh.md") {
            result.product_contract_changed = true;
        }
        for area in &areas {
            if !result.areas.contains(area) {
                result.areas.push(*area);
            }
        }
        result.paths.push(PathImpact {
            path,
            areas,
            reason: reason.to_owned(),
            execution_paths: None,
        });
    }
    // Use catalogue order without requiring an incidental enum discriminant order.
    result.areas = ALL_AREAS
        .iter()
        .copied()
        .filter(|area| result.areas.contains(area))
        .collect();
    result
}

/// Isolated modules declared by backend/mod.rs and CUDA native build inputs.
/// None means shared or unreviewed reach, never that no backend is affected. Keep this proof
/// attached to each contributing path; an unrelated Metal path cannot narrow a
/// shared protocol, dependency or model-program change in the same diff.
pub(super) fn path_backend(path: &str) -> Option<Backend> {
    if !valid_relative_path(path) {
        return None;
    }
    if cuda_build_descriptor(path) || cuda_operator_source(path) || cuda_operator_distribution(path)
    {
        return Some(Backend::Cuda);
    }
    let relative = path.strip_prefix("crates/ferrum-kernels/src/backend/")?;
    if relative == "cpu.rs" {
        return Some(Backend::Cpu);
    }
    for (directory, backend) in [
        ("cpu/", Backend::Cpu),
        ("metal/", Backend::Metal),
        ("cuda/", Backend::Cuda),
    ] {
        if relative
            .strip_prefix(directory)
            .is_some_and(|file| !file.is_empty())
        {
            return Some(backend);
        }
    }
    None
}

fn cuda_build_descriptor(path: &str) -> bool {
    let Some(relative) = path.strip_prefix("native-operators/cuda/") else {
        return false;
    };
    let Some((directory, filename)) = relative.split_once('/') else {
        return false;
    };
    let suffix = match directory {
        "source-bundles" | "source-definitions" | "package-definitions" | "source-overlays" => {
            ".json"
        }
        "source-locks" => ".plan.json",
        _ => return false,
    };
    !filename.contains('/')
        && filename
            .strip_suffix(suffix)
            .is_some_and(|stem| !stem.is_empty())
}

/// Reviewed native adapter families. Keep arbitrary nested files and new source
/// directories unmapped until their build and runtime ownership is established.
fn cuda_operator_member(path: &str) -> Option<&str> {
    let relative = path.strip_prefix("native-operators/cuda/")?;
    let (directory, filename) = relative.split_once('/')?;
    (matches!(
        directory,
        "marlin-instance-policy"
            | "upstream-linear"
            | "upstream-extra-linear"
            | "upstream-q6-f32-linear"
            | "vllm-moe-marlin-profiler-free"
            | "vllm-paged-attention-indexed"
    ) && !filename.is_empty()
        && !filename.contains('/'))
    .then_some(filename)
}

fn cuda_operator_source(path: &str) -> bool {
    cuda_operator_member(path).is_some_and(|filename| {
        [".cu", ".cuh", ".h"].into_iter().any(|suffix| {
            filename
                .strip_suffix(suffix)
                .is_some_and(|stem| !stem.is_empty())
        })
    })
}

fn cuda_operator_distribution(path: &str) -> bool {
    matches!(
        path,
        "native-operators/cuda/README.md"
            | "native-operators/cuda/cutlass-fp8/README.md"
            | "native-operators/cuda/cutlass-fp8/CUTLASS-BSD-3-Clause.txt"
            | "native-operators/cuda/cutlass-nvfp4/README.md"
            | "native-operators/cuda/sage-vsa-fp4/README.md"
            | "native-operators/cuda/sage-vsa-fp4/Apache-2.0.txt"
            | "native-operators/cuda/sage-vsa-fp4/CUTLASS-BSD-3-Clause.txt"
            | "native-operators/cuda/sage-vsa-fp4/NOTICE.txt"
            | "native-operators/cuda/sage-vsa-fp4/upstream-headers.sha256"
    ) || matches!(
        cuda_operator_member(path),
        Some("README.md" | "llama-MIT.txt")
    )
}

fn cargo_integration_target(relative: &str) -> bool {
    relative.strip_prefix("tests/").is_some_and(|name| {
        !name.contains('/')
            && name
                .strip_suffix(".rs")
                .is_some_and(|stem| !stem.is_empty())
    })
}

fn classify(path: &str) -> Option<(Vec<ChangeArea>, &'static str)> {
    use ChangeArea::*;
    if !valid_relative_path(path) {
        return None;
    }
    if matches!(path, "README.md" | "README_zh.md") {
        return Some((
            Vec::new(),
            "README product promises must be reviewed independently of code impact",
        ));
    }
    if (path.starts_with("docs/") && path.ends_with(".md"))
        || matches!(
            path,
            "CHANGELOG.md" | "CONTRIBUTING.md" | "LICENSE" | "LICENSE-MIT" | "LICENSE-APACHE"
        )
    {
        return Some((
            Vec::new(),
            "documentation-only path; no production component inferred",
        ));
    }
    if path == "docs/release-regression-catalog.json" {
        return Some((
            vec![Validation],
            "declared regression inventory and coverage rules",
        ));
    }
    if matches!(
        path,
        "Cargo.toml" | "Cargo.lock" | "rust-toolchain.toml" | "rust-toolchain"
    ) || path.starts_with(".cargo/")
    {
        return Some((
            ALL_AREAS.to_vec(),
            "shared dependency/toolchain change: conservatively include all components",
        ));
    }
    if path == "ferrum.toml" {
        return Some((
            ALL_AREAS.to_vec(),
            "shared product configuration can change source resolution, protocol, execution and validation defaults",
        ));
    }
    if path == ".gitignore" {
        return Some((
            vec![Build],
            "source packaging inputs; retain build and installation checks",
        ));
    }
    if matches!(
        path,
        ".gitattributes"
            | "scripts/install.sh"
            | "scripts/install.ps1"
            | "packaging/windows/ferrum.iss"
            | "website/cloudflare-worker.js"
            | "website/wrangler.jsonc"
            | "website/README.md"
            | "assets/brand/ferrum-lockup.svg"
    ) {
        return Some((vec![Build, Validation],
            "source checkout and distribution entrypoints: retain build, installation, upgrade and publication contracts; inference executes in the separately built product"));
    }
    if let Some(relative) = path.strip_prefix("assets/") {
        let is_image = [".svg", ".png", ".jpg", ".jpeg", ".webp", ".gif"]
            .iter()
            .any(|ext| relative.ends_with(ext));
        if is_image
            && !relative.is_empty()
            && relative
                .split('/')
                .all(|part| !part.is_empty() && !part.starts_with('.'))
        {
            return Some((
                Vec::new(),
                "documentation image asset; no production component inferred",
            ));
        }
    }
    if cuda_build_descriptor(path) {
        return Some((vec![Build, Kernel],
            "declared CUDA native source/package manifests and locked compiler inputs: retain artifact/ABI validation and CUDA operator coverage; model architecture is a separate source owner"));
    }
    if cuda_operator_source(path) {
        return Some((vec![Build, Kernel],
            "declared CUDA native adapter sources and headers, including diagnostic variants: retain artifact/ABI, operator numerics, boundaries and model-forward obligations"));
    }
    if cuda_operator_distribution(path) {
        return Some((vec![Build],
            "declared CUDA native packaging instructions and license inputs; retain distribution validation without treating them as operator implementations"));
    }
    if path.starts_with(".github/workflows/")
        || path.starts_with(".github/ci/")
        || matches!(
            path,
            ".github/actionlint.yaml"
                | ".github/actionlint.yml"
                | ".github/release-performance.json"
        )
    {
        return Some((
            vec![Build, Validation],
            "build/release execution and required-check selection",
        ));
    }
    if path == "AGENTS.md" {
        return Some((vec![Validation], "repository validation requirements"));
    }
    if path.starts_with("tests/") || path.starts_with("benches/") {
        return Some((vec![Validation], "shared validation inputs and checks"));
    }
    let rest = path.strip_prefix("crates/")?;
    let (component, relative) = rest.split_once('/')?;
    if component == "ferrum-devtools" {
        if matches!(
            relative,
            "tests/fixtures/kv-teacher/short.txt" | "tests/fixtures/kv-teacher/long.txt"
        ) {
            return Some((
                vec![Validation],
                "reviewed fixed prompt inputs passed to the standalone KV teacher regression runner",
            ));
        }
        if relative == "tests/fixtures/vnext_legacy_contract_map.json" {
            return Some((
                vec![Validation],
                "reviewed legacy execution migration ownership fixture consumed by the runtime_legacy_map integration target",
            ));
        }
        if cargo_integration_target(relative)
            || relative == "tests/fixtures/unix_bootstrap_program.rs"
            || matches!(
                relative,
                "tests/support/http_fixture.rs"
                    | "tests/unix_bootstrap/candidate.rs"
                    | "tests/unix_bootstrap/reuse.rs"
                    | "tests/unix_bootstrap/cuda.rs"
                    | "tests/windows_bootstrap/installed.rs"
            )
        {
            return Some((vec![Validation],
                "independent Cargo integration target or reviewed Rust installation-test helper; production imports retain their own source impact"));
        }
        if relative == "README.md" {
            return Some((vec![Validation],
                "reviewed internal profiling-tool documentation; retain measurement validation without inferring production execution changes"));
        }
        if relative == "Cargo.toml" || (relative.starts_with("src/") && relative.ends_with(".rs")) {
            return Some((vec![Build, Validation],
                "private development-tool crate; manifest changes require complete snapshot validation of publish=false and dependency isolation"));
        }
        // Build hooks, assets and additional configuration are not inferred from
        // this private crate's name. Its reviewed Rust source boundary is explicit.
        return None;
    }
    if component == "ferrum-kernels" && matches!(relative, "build.rs" | "build_support/host.rs") {
        return Some((vec![Build, Kernel],
            "native build producer can alter device compiler flags as well as host tools and linkage; require a content proof before narrowing numerical scope"));
    }
    if matches!(relative, "Cargo.toml" | "build.rs") {
        // A crate dependency or build hook can change behavior beyond its own source.
        return Some((
            ALL_AREAS.to_vec(),
            "crate build/dependency change: conservatively include all components",
        ));
    }
    if test_modules::is_reviewed_test_module(component, relative) {
        return Some((
            vec![Validation],
            "reviewed unit tests and fixtures declared only under cfg(test)",
        ));
    }
    // Cargo's top-level tests/*.rs files are independent integration targets.
    // Keep nested fixtures/helpers and unknown crates conservative: their use
    // cannot be established from a directory name alone. A production import
    // added alongside a test still contributes its own production source diff.
    if known_component(component) && cargo_integration_target(relative) {
        return Some((
            vec![Validation],
            "known crate's top-level Cargo integration-test target",
        ));
    }
    if component == "ferrum-slo"
        && matches!(relative, "src/tests.rs" | "src/tests/worker_engine.rs")
    {
        return Some((
            vec![Validation],
            "reference estimator unit-test modules declared only under cfg(test)",
        ));
    }
    if component == "ferrum-slo"
        && matches!(
            relative,
            "src/lib.rs" | "src/queue.rs" | "src/snapshot.rs" | "src/worker.rs"
        )
    {
        return Some((vec![Scheduler, Kv, Architecture, Observability],
            "bounded execution observations and prefix/instance-aware cost snapshots feed admission and scheduled architecture execution; retain real runtime obligations"));
    }
    if component == "ferrum-kernels" && relative == "tests/compressed_tensors_marlin_eq/guards.rs" {
        return Some((vec![Validation],
            "guarded device fixture imported by the Marlin Cargo integration target; production importers retain their independent impact"));
    }
    if (component == "ferrum-native-ops" && relative == "src/coff_tests.rs")
        || (component == "ferrum-native-ops-builder"
            && matches!(
                relative,
                "src/package_platform/tests.rs"
                    | "src/source_build/tests.rs"
                    | "src/source_build/tests/cache.rs"
                    | "src/source_build/tests/plan.rs"
                    | "src/source_build/tests/receipt.rs"
                    | "src/source_build/tests/toolchain.rs"
                    | "src/source_build/windows_tests.rs"
                    | "src/source_build/platform/msvc_probe_tests.rs"
            ))
    {
        return Some((vec![Validation],
            "declared native artifact and compiler-probe unit-test modules; production build and operator inputs retain their independent impact"));
    }
    if (component == "ferrum-native-ops"
        && matches!(
            relative,
            "src/lib.rs"
                | "src/abi.rs"
                | "src/artifact_set.rs"
                | "src/build_cache.rs"
                | "src/build_unit.rs"
                | "src/coff.rs"
                | "src/manifest.rs"
                | "src/registry.rs"
                | "src/resolver.rs"
        ))
        || (component == "ferrum-native-ops-builder"
            && matches!(
                relative,
                "src/lib.rs"
                    | "src/main.rs"
                    | "src/package_platform.rs"
                    | "src/source_build/depfile.rs"
                    | "src/source_build/platform.rs"
                    | "src/source_build/platform/msvc.rs"
            ))
        || (component == "ferrum-types" && relative == "src/native_operator.rs")
    {
        return Some((vec![Build],
            "reviewed host compiler, artifact cache, archive, ABI and provider-admission contracts; operator implementations and their locked source inputs remain separate contributors"));
    }
    // These implementation modules share the source builder's numerical scope.
    // Unreviewed siblings retain the component-wide classification below.
    if component == "ferrum-native-ops-builder"
        && matches!(
            relative,
            "src/source_build.rs"
                | "src/source_build/cache.rs"
                | "src/source_build/commands.rs"
                | "src/source_build/cuda_toolkit.rs"
                | "src/source_build/dependencies.rs"
                | "src/source_build/dependency_proof.rs"
                | "src/source_build/depfile_io.rs"
                | "src/source_build/host_toolchain.rs"
                | "src/source_build/objects.rs"
                | "src/source_build/plan.rs"
                | "src/source_build/receipt.rs"
                | "src/source_build/schema.rs"
                | "src/source_build/toolchain.rs"
        )
    {
        return Some((vec![Build, Kernel],
            "source build policy includes device mathematics flags; actual artifact consumption can narrow release host reach, but path identity alone cannot discard numerical scope"));
    }
    if (component == "ferrum-engine"
        && matches!(
            relative,
            "src/continuous_engine/inner/completion.rs" | "src/continuous_engine/sequence.rs"
        ))
        || (component == "ferrum-types" && relative == "src/requests.rs")
    {
        return Some((vec![Template, Termination, Structured, Tools, Scheduler, Kv, Observability],
            "request protocols, token sampling and completion, scheduler/KV ownership and execution evidence; device operators and model programs are implemented by separate consumers"));
    }
    if component == "ferrum-types" && relative == "src/process_memory.rs" {
        return Some((vec![Observability],
            "process resident-memory sampling and observation serialization; no model state or numerical execution"));
    }
    if component == "ferrum-cli"
        && matches!(
            relative,
            "src/bin/ferrum-launcher.rs"
                | "src/bin/launcher/current.rs"
                | "src/bin/launcher/windows.rs"
        )
    {
        return Some((vec![Build, Validation],
            "independent Windows launcher binary and its declared modules own version selection, child lifecycle and stdio; the launched inference binary remains a separate source target"));
    }
    // These modules are only connected to the independent staged-binary test
    // executable; do not infer the same for other CLI examples or nested helpers.
    if component == "ferrum-cli"
        && matches!(
            relative,
            "examples/model_regression.rs"
                | "examples/model_regression/cases.rs"
                | "examples/model_regression/process.rs"
                | "examples/model_regression/protocol.rs"
                | "examples/model_regression/stop.rs"
                | "examples/model_regression/stop_tests.rs"
                | "examples/model_regression/identity.rs"
                | "examples/model_regression/identity_tests.rs"
                | "examples/model_regression/boundaries.rs"
                | "examples/model_regression/boundary_tests.rs"
        )
    {
        return Some((
            vec![Validation],
            "independent staged-binary regression runner and its declared helper modules",
        ));
    }
    if component == "ferrum-cli" && relative == "src/source_resolver.rs" {
        return Some((vec![Download, Template, Scheduler, Kv, Observability],
            "source/metadata/template selection, actual source evidence and runtime presets include paged KV routing; retain loading, protocol and resource obligations without inferring changed operators"));
    }
    if component == "ferrum-cli" && relative == "src/source_resolver/product_source_selection.rs" {
        return Some((vec![Download, Template, Termination],
            "explicit pinned semantic/tokenizer repository selection and sidecar completeness, including chat templates and generation stop-token metadata; no tensor decoding or device operators"));
    }
    if component == "ferrum-server"
        && matches!(
            relative,
            "src/axum_server.rs"
                | "src/axum_server/chat.rs"
                | "src/axum_server/chat_request.rs"
                | "src/axum_server/completions.rs"
                | "src/axum_server/profile.rs"
                | "src/axum_server/projection.rs"
                | "src/axum_server/replay.rs"
                | "src/axum_server/session.rs"
                | "src/axum_server/status.rs"
                | "src/axum_server/structured.rs"
        )
    {
        let mut areas = vec![Template, Termination, Structured, Tools, Scheduler];
        if matches!(
            relative,
            "src/axum_server/profile.rs" | "src/axum_server/replay.rs"
        ) {
            areas.push(Observability);
        }
        return Some((areas,
            "HTTP request/output adaptation, conversation history and admission/cancellation; message-history caches do not implement device KV save/restore"));
    }
    if component == "ferrum-models" && relative == "src/vnext/qwen3_moe/config.rs" {
        return Some((vec![Download, Architecture],
            "typed model semantics and GPTQ configuration feed source compatibility, model programs and capacity; physical weight transforms and device operators are separate modules"));
    }
    if (component == "ferrum-quantization" && relative == "src/gptq_marlin_source.rs")
        || (component == "ferrum-models" && relative == "src/vnext/qwen3_moe/weights.rs")
    {
        return Some((vec![WeightMaterialization],
            "reviewed checkpoint decoding, source manifests and physical weight layouts; retain CPU numerical/boundary contracts and exact-target model load/forward, while device operators and architecture programs remain separate contributors"));
    }
    if component == "ferrum-models" && relative == "src/vnext/hf_metadata.rs" {
        return Some((vec![Download, Template, Termination],
            "Hugging Face chat-template selection and special-token metadata; actual model configuration, weight layouts and operators live in separate modules"));
    }
    if component == "ferrum-models"
        && matches!(
            relative,
            "src/source.rs"
                | "src/hf_download.rs"
                | "src/hf_download/transfer.rs"
                | "src/hf_download/selection.rs"
                | "src/hf_download/metadata_inventory.rs"
                | "src/source/cached_weights.rs"
        )
    {
        return Some((
            vec![Download],
            "Hub transfer, immutable source selection, metadata inventory, shard closure and cache publication; tensor decoding and model programs are separate consumers",
        ));
    }
    if component == "ferrum-cli"
        && matches!(
            relative,
            "src/source_resolver/cache.rs" | "src/commands/list.rs"
        )
    {
        return Some((vec![Download],
            "shared source-cache selection and completeness, including explicit metadata overrides; no tensor loading, numerical conversion or device-state implementation"));
    }
    if (component == "ferrum-models"
        && matches!(
            relative,
            "src/hf_download/download_tests.rs" | "src/hf_download/transfer_tests.rs"
        ))
        || (component == "ferrum-cli" && relative == "tests/download_jsonl/hub.rs")
        || (component == "ferrum-cli" && relative == "tests/cache_recovery/model.rs")
        || (component == "ferrum-cli"
            && matches!(
                relative,
                "src/source_resolver/cache/tests.rs"
                    | "src/source_resolver/source_identity_tests.rs"
            ))
    {
        return Some((
            vec![Validation],
            "explicit local Hub test fixture imported only by its registered regression target",
        ));
    }
    if component == "ferrum-types"
        && matches!(
            relative,
            "src/reasoning.rs"
                | "src/reasoning/gemma.rs"
                | "src/harmony.rs"
                | "src/reasoning_controls.rs"
        )
    {
        return Some((vec![Template, Termination, Structured, Tools],
            "declared reasoning/message framing and terminal interpretation feed run and HTTP output/history adapters"));
    }
    if component == "ferrum-kernels" && path_backend(path).is_some() {
        return Some((
            vec![Kernel],
            "isolated backend implementation: retain operator numerics, boundaries, model forward and performance; model architecture/state is a separate responsibility",
        ));
    }
    if (component == "ferrum-journal"
        && matches!(
            relative,
            "src/lib.rs"
                | "src/jsonl_journal.rs"
                | "src/jsonl_journal/delivery.rs"
                | "src/jsonl_journal/ownership.rs"
        ))
        // Keep the removed pre-extraction production writer classified when a
        // complete release diff contains both old and current module paths.
        || (component == "ferrum-bench-core" && relative == "src/jsonl_journal.rs")
        || (component == "ferrum-types" && relative == "src/benchmark_correlation.rs")
    {
        return Some((vec![Observability, Validation],
            "production journal publication/retirement and HTTP correlation contracts; no device operators or model arithmetic"));
    }
    if component == "ferrum-journal"
        && matches!(
            relative,
            "src/jsonl_journal/budget_tests.rs"
                | "src/jsonl_journal/delivery_tests.rs"
                | "src/jsonl_journal/ownership_tests.rs"
                | "src/jsonl_journal/publication_tests.rs"
        )
    {
        return Some((
            vec![Validation],
            "journal fault, capacity and ownership tests registered only under cfg(test)",
        ));
    }
    if component == "ferrum-bench-core" {
        return classify_bench_core(relative);
    }
    if component == "ferrum-diffusion" {
        if relative == "examples/bench_latent_layout.rs" {
            return Some((
                vec![Validation],
                "standalone CPU latent-layout copy benchmark; no inference callers",
            ));
        }
        return (relative.starts_with("src/") && relative.ends_with(".rs")).then(|| {
            (vec![Kernel, Architecture],
                "shared diffusion schedules, numerical integration and latent layouts: retain numerical boundaries and model execution across declared backends")
        });
    }
    let (areas, reason) = match component {
        "ferrum-types" | "ferrum-interfaces" | "ferrum-runtime" | "ferrum-execution" => (
            ALL_AREAS.to_vec(),
            "shared contracts feed loading, request conversion, execution and validation",
        ),
        "ferrum-engine" => (
            vec![
                Template,
                Termination,
                Structured,
                Tools,
                Scheduler,
                Kv,
                Kernel,
                Architecture,
            ],
            "shared execution: retain protocol, sampling, resource and backend interactions",
        ),
        "ferrum-output" => (
            vec![Template, Termination, Structured, Tools, Scheduler, Kv, Architecture],
            "shared output ownership and backpressure affect run/serve semantics, admission and request lifetime",
        ),
        "ferrum-sampler" => (
            vec![Termination, Structured, Tools],
            "sampling, grammar and terminal selection interact across output protocols",
        ),
        "ferrum-tokenizer" => (
            vec![Template, Termination, Structured, Tools],
            "token identity and decoding affect templates, markers and constraints",
        ),
        "ferrum-scheduler" => (
            vec![Scheduler, Kv, Architecture],
            "admission and batching affect resource ownership and architecture state",
        ),
        "ferrum-kv" => (
            vec![Scheduler, Kv, Architecture],
            "cache state, capacity and reuse interact with scheduled architecture execution",
        ),
        "ferrum-kernels" => (
            vec![Kernel, Architecture],
            "shared or unreviewed kernel path: retain full backend and architecture scope",
        ),
        "ferrum-quantization" => (
            vec![Download, Kernel, Architecture],
            "quantized source representation and actual numerical execution",
        ),
        "ferrum-native-ops" | "ferrum-native-ops-builder" => (
            vec![Build, Kernel, Architecture],
            "native build/runtime dependencies and backend execution paths",
        ),
        "ferrum-models" => (
            vec![Download, Template, Termination, Kv, Kernel, Architecture],
            "model sources, configuration and execution; retain component-wide reach",
        ),
        "ferrum-server" => (
            vec![Template, Termination, Structured, Tools, Scheduler, Kv],
            "HTTP conversion and adapters interact with execution and request lifetime",
        ),
        "ferrum-cli" => (
            ALL_AREAS.to_vec(),
            "product entrypoints share source resolution, configuration and execution",
        ),
        "ferrum-testkit" => (
            vec![Validation],
            "validation oracles, workload selection and measurement infrastructure",
        ),
        _ => return None,
    };
    Some((areas, reason))
}

fn known_component(component: &str) -> bool {
    matches!(
        component,
        "ferrum-types"
            | "ferrum-interfaces"
            | "ferrum-runtime"
            | "ferrum-execution"
            | "ferrum-output"
            | "ferrum-journal"
            | "ferrum-slo"
            | "ferrum-diffusion"
            | "ferrum-engine"
            | "ferrum-sampler"
            | "ferrum-tokenizer"
            | "ferrum-scheduler"
            | "ferrum-kv"
            | "ferrum-kernels"
            | "ferrum-quantization"
            | "ferrum-native-ops"
            | "ferrum-native-ops-builder"
            | "ferrum-models"
            | "ferrum-server"
            | "ferrum-cli"
            | "ferrum-testkit"
            | "ferrum-bench-core"
    )
}

fn classify_bench_core(relative: &str) -> Option<(Vec<ChangeArea>, &'static str)> {
    use ChangeArea::*;
    if matches!(relative, "src/lib.rs" | "src/profile.rs" | "src/trace.rs") {
        // Tool-facing wire/journal re-exports and historical artifact readers
        // retain observability validation. Production callers use the original
        // contracts in ferrum-types and the writer in ferrum-journal directly.
        return Some((
            vec![Observability, Validation],
            "tool-facing correlation/journal re-exports and historical profile artifacts",
        ));
    }
    if matches!(
        relative,
        "src/arrivals.rs"
            | "src/client_slo.rs"
            | "src/client_slo/tests.rs"
            | "src/dataset.rs"
            | "src/dataset/records.rs"
            | "src/dataset/records/tests.rs"
            | "src/decode_isolation.rs"
            | "src/env.rs"
            | "src/report.rs"
            | "src/resource_usage.rs"
            | "src/resource_usage/gpu.rs"
            | "src/resource_usage/procfs.rs"
            | "src/resource_usage/timing.rs"
            | "src/stats.rs"
            | "src/images.rs"
            | "src/images/arrival.rs"
            | "src/images/continuous_trace.rs"
            | "src/images/continuous_trace/expansion.rs"
            | "src/images/continuous_trace/join.rs"
            | "src/images/continuous_trace/producer_extensions.rs"
            | "src/images/continuous_trace/state.rs"
            | "src/images/continuous_trace/timing.rs"
            | "src/images/continuous_trace/tests.rs"
            | "src/images/continuous_trace/tests/expansion.rs"
            | "src/images/continuous_trace/tests/producer_extensions.rs"
            | "src/images/continuous_trace/tests/timing.rs"
            | "src/images/delivery.rs"
            | "src/images/png_response.rs"
            | "src/images/request_mode.rs"
            | "src/images/resource_usage.rs"
            | "src/images/tests.rs"
            | "src/images/tests/delivery.rs"
            | "src/images/workload.rs"
            | "src/sse_text_event_gap.rs"
            | "src/sse_text_event_gap/tests.rs"
            | "examples/model_gate.rs"
            | "examples/compare_png_pixels.rs"
            | "examples/image_run_comparison.rs"
            | "examples/image_run_comparison/fieller.rs"
            | "examples/image_run_comparison/input.rs"
            | "examples/image_run_comparison/tests.rs"
            | "examples/product_scenes.rs"
            | "examples/video_job_bench.rs"
            | "examples/video_job_bench/client.rs"
            | "examples/video_job_bench/client_tests.rs"
            | "examples/video_job_bench/comfy.rs"
            | "examples/video_job_bench/input.rs"
            | "examples/video_job_bench/lifecycle.rs"
            | "examples/video_job_bench/lifecycle_tests.rs"
            | "examples/video_job_bench/report.rs"
            | "examples/video_job_bench/resource_tests.rs"
            | "examples/video_job_bench/resources.rs"
            | "examples/video_job_bench/validation.rs"
            | "examples/video_job_compare.rs"
            | "examples/checkpoint_diff.rs"
            | "examples/checkpoint_diff/directory.rs"
            | "examples/checkpoint_diff/tests.rs"
            | "examples/model_gate/tests.rs"
            | "examples/regression_plan.rs"
            | "examples/regression_plan/scope.rs"
            | "examples/regression_plan/native_artifacts.rs"
            | "examples/regression_plan/native_artifacts/topology.rs"
            | "examples/regression_plan/native_artifacts/publication.rs"
            | "examples/regression_plan/native_artifacts/windows_build.rs"
            | "examples/regression_plan/readme.rs"
            | "examples/regression_plan/readme_tests.rs"
            | "examples/release_candidate.rs"
            | "examples/contract_checks.rs"
            | "examples/release_delivery.rs"
            | "tests/release_staging_workflows.rs"
            | "tests/release_staging_workflows/installer.rs"
            | "tests/release_staging_workflows/windows_build.rs"
            | "tests/release_staging_workflows/cuda_delivery.rs"
    ) || relative.starts_with("src/release_regression/")
        || relative.starts_with("src/release_candidate/")
        || relative.starts_with("examples/release_candidate/")
        || relative.starts_with("examples/release_delivery/")
    {
        return Some((
            vec![Validation],
            "declared benchmark measurement, regression planning and candidate preparation tools",
        ));
    }
    // New modules need their callers reviewed. They may enter production just
    // as the existing journal and profile modules do.
    None
}

fn valid_relative_path(path: &str) -> bool {
    !path.is_empty()
        && !path.contains(['\\', '\0', '\n', '\r'])
        && !path
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn installation_targets_keep_distribution_checks_without_hiding_inference_changes() {
        let paths = [
            ".gitattributes",
            "scripts/install.sh",
            "scripts/install.ps1",
            "packaging/windows/ferrum.iss",
            "website/cloudflare-worker.js",
            "website/wrangler.jsonc",
            "website/README.md",
            "assets/brand/ferrum-lockup.svg",
            "crates/ferrum-cli/src/bin/ferrum-launcher.rs",
            "crates/ferrum-cli/src/bin/launcher/current.rs",
            "crates/ferrum-cli/src/bin/launcher/windows.rs",
        ];
        for path in paths {
            let impact = analyze_paths([path]);
            assert_eq!(impact.areas, [ChangeArea::Build, ChangeArea::Validation]);
            assert!(impact.unknown_paths.is_empty(), "{path}");
        }
        let mixed = analyze_paths(
            paths
                .into_iter()
                .chain(["crates/ferrum-kernels/src/backend/metal/fused_rms_norm.rs"]),
        );
        assert!(mixed.areas.contains(&ChangeArea::Build));
        assert!(mixed.areas.contains(&ChangeArea::Kernel));
        assert!(mixed.areas.contains(&ChangeArea::Validation));
        for unreviewed in [
            "scripts/inference.sh",
            "website/inference.js",
            "assets/brand/inference.js",
            "packaging/windows/unknown.ps1",
            "crates/ferrum-cli/src/bin/launcher/unknown.rs",
            "crates/ferrum-cli/src/commands/run.rs",
        ] {
            assert_eq!(analyze_paths([unreviewed]).areas, ALL_AREAS, "{unreviewed}");
        }
        let doc_asset = analyze_paths(["assets/benchmarks/rtx5090-highlights.svg"]);
        assert!(doc_asset.areas.is_empty());
        assert!(doc_asset.unknown_paths.is_empty());
    }

    #[test]
    fn native_cuda_descriptors_retain_cuda_kernel_coverage_and_unknown_sources_expand() {
        let descriptors = [
            "native-operators/cuda/source-bundles/ferrum-native-cuda-v1.json",
            "native-operators/cuda/source-definitions/marlin.json",
            "native-operators/cuda/package-definitions/vllm-paged-attention-v2.json",
            "native-operators/cuda/source-locks/vllm-moe-marlin.plan.json",
            "native-operators/cuda/source-overlays/vllm-paged-attention-indexed.json",
            "native-operators/cuda/source-overlays/vllm-moe-marlin-profiler-free.json",
            "native-operators/cuda/source-overlays/marlin-instance-policy.json",
        ];
        for path in descriptors {
            assert_eq!(path_backend(path), Some(Backend::Cuda));
            let impact = analyze_paths([path]);
            assert_eq!(impact.areas, [ChangeArea::Kernel, ChangeArea::Build]);
            assert!(impact.unknown_paths.is_empty());
        }
        let metal = "crates/ferrum-kernels/src/backend/metal/fused_rms_norm.rs";
        let mixed = analyze_paths(descriptors.into_iter().chain([metal]));
        assert!(mixed
            .paths
            .iter()
            .any(|p| path_backend(&p.path) == Some(Backend::Metal)));
        assert!(mixed
            .paths
            .iter()
            .any(|p| path_backend(&p.path) == Some(Backend::Cuda)));
        for unreviewed in [
            "native-operators/cuda/kernels/marlin.cu",
            "native-operators/cuda/source-definitions/dispatch.cu",
            "native-operators/cuda/source-definitions/nested/config.json",
            "native-operators/cuda/source-overlays/nested/config.json",
            "native-operators/cuda/source-overlays/launcher.cu",
            "native-operators/cuda/source-locks/not-a-plan.json",
            "native-operators/cuda/source-definitions/.json",
            "native-operators/metal/source-definitions/operator.json",
            "native-operators/cuda/source-definitions/../kernel.json",
        ] {
            let impact = analyze_paths([descriptors[0], unreviewed]);
            assert_eq!(path_backend(unreviewed), None);
            assert_eq!(impact.areas, ALL_AREAS, "{unreviewed}");
            assert_eq!(impact.unknown_paths, [unreviewed]);
        }
    }

    #[test]
    fn declared_native_cuda_sources_keep_operator_scope_and_distribution_keeps_build() {
        let sources = [
            "native-operators/cuda/upstream-linear/mmq.cu",
            "native-operators/cuda/upstream-linear/mmvq-shared-weight-decode-test.cu",
            "native-operators/cuda/upstream-extra-linear/abi.h",
            "native-operators/cuda/upstream-q6-f32-linear/f16_adapter.cuh",
            "native-operators/cuda/vllm-paged-attention-indexed/launcher_gqa2_test.cu",
            "native-operators/cuda/vllm-moe-marlin-profiler-free/ops.cu",
            "native-operators/cuda/marlin-instance-policy/marlin_cuda_kernel.cu",
        ];
        for path in sources {
            let impact = analyze_paths([path]);
            assert_eq!(impact.areas, [ChangeArea::Kernel, ChangeArea::Build]);
            assert_eq!(path_backend(path), Some(Backend::Cuda));
            assert!(impact.unknown_paths.is_empty(), "{path}");
        }
        for path in [
            "native-operators/cuda/upstream-linear/README.md",
            "native-operators/cuda/upstream-extra-linear/llama-MIT.txt",
            "native-operators/cuda/upstream-q6-f32-linear/llama-MIT.txt",
            "native-operators/cuda/vllm-paged-attention-indexed/README.md",
            "native-operators/cuda/vllm-moe-marlin-profiler-free/README.md",
            "native-operators/cuda/marlin-instance-policy/README.md",
            "native-operators/cuda/cutlass-fp8/README.md",
            "native-operators/cuda/cutlass-fp8/CUTLASS-BSD-3-Clause.txt",
            "native-operators/cuda/cutlass-nvfp4/README.md",
            "native-operators/cuda/sage-vsa-fp4/README.md",
            "native-operators/cuda/sage-vsa-fp4/Apache-2.0.txt",
            "native-operators/cuda/sage-vsa-fp4/CUTLASS-BSD-3-Clause.txt",
            "native-operators/cuda/sage-vsa-fp4/NOTICE.txt",
            "native-operators/cuda/sage-vsa-fp4/upstream-headers.sha256",
        ] {
            assert_eq!(analyze_paths([path]).areas, [ChangeArea::Build]);
            assert_eq!(path_backend(path), Some(Backend::Cuda));
        }
        for unknown in [
            "native-operators/cuda/new-operator/mmq.cu",
            "native-operators/cuda/upstream-linear/nested/mmq.cu",
            "native-operators/cuda/upstream-linear/build.sh",
            "native-operators/cuda/upstream-linear/unknown.txt",
            "native-operators/cuda/upstream-linear/.cu",
            "native-operators/cuda/upstream-linear/../mmq.cu",
            "native-operators/cuda/cutlass-fp8/unreviewed.cu",
            "native-operators/cuda/cutlass-nvfp4/unreviewed.cu",
            "native-operators/cuda/sage-vsa-fp4/unreviewed.cu",
        ] {
            let impact = analyze_paths([sources[0], unknown]);
            assert_eq!(impact.areas, ALL_AREAS, "{unknown}");
            assert_eq!(impact.unknown_paths, [unknown]);
            assert_eq!(path_backend(unknown), None);
        }
        let shared = "crates/ferrum-models/src/lib.rs";
        let mixed = analyze_paths([sources[0], shared]);
        for area in analyze_paths([shared]).areas {
            assert!(mixed.areas.contains(&area));
        }
        assert_eq!(path_backend(shared), None);
    }

    #[test]
    fn private_integration_targets_and_declared_fixtures_do_not_reclassify_unknown_helpers() {
        for path in [
            "crates/ferrum-devtools/tests/unix_bootstrap.rs",
            "crates/ferrum-devtools/tests/windows_bootstrap.rs",
            "crates/ferrum-devtools/tests/fixtures/unix_bootstrap_program.rs",
            "crates/ferrum-devtools/tests/support/http_fixture.rs",
            "crates/ferrum-devtools/tests/unix_bootstrap/candidate.rs",
            "crates/ferrum-devtools/tests/unix_bootstrap/reuse.rs",
            "crates/ferrum-devtools/tests/unix_bootstrap/cuda.rs",
            "crates/ferrum-devtools/tests/windows_bootstrap/installed.rs",
            "crates/ferrum-devtools/README.md",
            "crates/ferrum-cli/src/source_resolver/cache/tests.rs",
        ] {
            let impact = analyze_paths([path]);
            assert_eq!(impact.areas, [ChangeArea::Validation]);
            assert!(impact.unknown_paths.is_empty());
        }
        for path in [
            "crates/ferrum-devtools/tests/fixtures/unknown.rs",
            "crates/ferrum-devtools/tests/unix_bootstrap/unknown.rs",
            "crates/ferrum-devtools/tests/windows_bootstrap/unknown.rs",
            "crates/ferrum-devtools/tests/.rs",
            "crates/ferrum-devtools/tests/config.json",
            "crates/ferrum-cli/src/source_resolver/cache/new_helper.rs",
        ] {
            assert_eq!(analyze_paths([path]).areas, ALL_AREAS, "{path}");
        }
        let mixed = analyze_paths([
            "crates/ferrum-devtools/tests/windows_bootstrap.rs",
            "crates/ferrum-kernels/src/backend/cuda/marlin.rs",
        ]);
        assert!(mixed.areas.contains(&ChangeArea::Validation));
        assert!(mixed.areas.contains(&ChangeArea::Kernel));
    }

    #[test]
    fn teacher_prompts_and_directory_comparison_keep_unreviewed_inputs_conservative() {
        let reviewed = [
            "crates/ferrum-devtools/tests/fixtures/kv-teacher/short.txt",
            "crates/ferrum-devtools/tests/fixtures/kv-teacher/long.txt",
            "crates/ferrum-bench-core/examples/checkpoint_diff/directory.rs",
        ];
        let impact = analyze_paths(reviewed);
        assert_eq!(impact.areas, [ChangeArea::Validation]);
        assert!(impact.unknown_paths.is_empty());

        for unreviewed in [
            "crates/ferrum-devtools/tests/fixtures/kv-teacher/other.txt",
            "crates/ferrum-devtools/tests/fixtures/kv-teacher/short.json",
            "crates/ferrum-devtools/tests/fixtures/another/short.txt",
            "crates/ferrum-devtools/src/short.txt",
            "crates/ferrum-bench-core/examples/checkpoint_diff/other.rs",
        ] {
            let impact = analyze_paths(reviewed.into_iter().chain([unreviewed]));
            assert_eq!(impact.areas, ALL_AREAS, "{unreviewed}");
            assert_eq!(impact.unknown_paths, [unreviewed]);
        }
        let impact = analyze_paths(
            reviewed
                .into_iter()
                .chain(["crates/ferrum-kernels/src/backend/cuda/transformer/causal_attention.rs"]),
        );
        assert!(impact.areas.contains(&ChangeArea::Kernel));
        assert!(impact.areas.contains(&ChangeArea::Validation));
        assert!(impact.unknown_paths.is_empty());
    }

    #[test]
    fn request_lifecycle_mapping_retains_resources_and_evidence_with_native_operator_changes() {
        let lifecycle = [
            "crates/ferrum-engine/src/continuous_engine/inner/completion.rs",
            "crates/ferrum-engine/src/continuous_engine/sequence.rs",
            "crates/ferrum-types/src/requests.rs",
        ];
        let expected = [
            ChangeArea::Template,
            ChangeArea::Termination,
            ChangeArea::Structured,
            ChangeArea::Tools,
            ChangeArea::Scheduler,
            ChangeArea::Kv,
            ChangeArea::Observability,
        ];
        for path in lifecycle {
            assert_eq!(analyze_paths([path]).areas, expected, "{path}");
            assert_eq!(path_backend(path), None);
        }
        let bundle = "native-operators/cuda/source-bundles/ferrum-native-cuda-v1.json";
        let mixed = analyze_paths(lifecycle.into_iter().chain([bundle]));
        for area in expected {
            assert!(mixed.areas.contains(&area), "lost {area:?}");
        }
        assert!(mixed.areas.contains(&ChangeArea::Kernel));
        assert!(mixed.areas.contains(&ChangeArea::Build));
        let native = mixed.paths.iter().find(|p| p.path == bundle).unwrap();
        assert_eq!(native.areas, [ChangeArea::Build, ChangeArea::Kernel]);
        assert_eq!(path_backend(&native.path), Some(Backend::Cuda));
        for protocol in mixed.paths.iter().filter(|p| p.path != bundle) {
            assert_eq!(protocol.areas, expected);
            assert_eq!(path_backend(&protocol.path), None);
        }
        assert_eq!(
            analyze_paths(["crates/ferrum-types/src/process_memory.rs"]).areas,
            [ChangeArea::Observability]
        );
        for unreviewed in [
            "crates/ferrum-types/src/lib.rs",
            "crates/ferrum-models/src/lib.rs",
            "crates/ferrum-engine/src/continuous_engine/inner/new_runtime.rs",
        ] {
            let combined = analyze_paths([lifecycle[0], unreviewed]);
            assert!(combined.areas.contains(&ChangeArea::Kernel), "{unreviewed}");
            assert!(
                combined.areas.contains(&ChangeArea::Architecture),
                "{unreviewed}"
            );
        }
    }

    #[test]
    fn native_host_contracts_retain_build_checks_without_hiding_runtime_or_source_changes() {
        let host = [
            "crates/ferrum-types/src/native_operator.rs",
            "crates/ferrum-native-ops/src/lib.rs",
            "crates/ferrum-native-ops/src/abi.rs",
            "crates/ferrum-native-ops/src/artifact_set.rs",
            "crates/ferrum-native-ops/src/build_cache.rs",
            "crates/ferrum-native-ops/src/build_unit.rs",
            "crates/ferrum-native-ops/src/coff.rs",
            "crates/ferrum-native-ops/src/manifest.rs",
            "crates/ferrum-native-ops/src/registry.rs",
            "crates/ferrum-native-ops/src/resolver.rs",
            "crates/ferrum-native-ops-builder/src/lib.rs",
            "crates/ferrum-native-ops-builder/src/main.rs",
            "crates/ferrum-native-ops-builder/src/package_platform.rs",
            "crates/ferrum-native-ops-builder/src/source_build/depfile.rs",
            "crates/ferrum-native-ops-builder/src/source_build/platform.rs",
            "crates/ferrum-native-ops-builder/src/source_build/platform/msvc.rs",
        ];
        for path in host {
            assert_eq!(analyze_paths([path]).areas, [ChangeArea::Build], "{path}");
        }
        for device_policy in [
            "crates/ferrum-native-ops-builder/src/source_build.rs",
            "crates/ferrum-native-ops-builder/src/source_build/commands.rs",
            "crates/ferrum-native-ops-builder/src/source_build/cache.rs",
            "crates/ferrum-kernels/build.rs",
            "crates/ferrum-kernels/build_support/host.rs",
        ] {
            let impact = analyze_paths([device_policy]);
            assert!(impact.areas.contains(&ChangeArea::Build));
            assert!(
                impact.areas.contains(&ChangeArea::Kernel),
                "{device_policy}"
            );
            assert!(!impact.areas.contains(&ChangeArea::Architecture));
        }
        for fixture in [
            "crates/ferrum-native-ops/src/coff_tests.rs",
            "crates/ferrum-native-ops-builder/src/package_platform/tests.rs",
            "crates/ferrum-native-ops-builder/src/source_build/tests.rs",
            "crates/ferrum-native-ops-builder/src/source_build/tests/receipt.rs",
            "crates/ferrum-native-ops-builder/src/source_build/windows_tests.rs",
            "crates/ferrum-native-ops-builder/src/source_build/platform/msvc_probe_tests.rs",
        ] {
            assert_eq!(analyze_paths([fixture]).areas, [ChangeArea::Validation]);
        }
        let source = "native-operators/cuda/source-definitions/marlin.json";
        assert_eq!(
            analyze_paths(host.into_iter().chain([source])).areas,
            [ChangeArea::Kernel, ChangeArea::Build]
        );
        for runtime in [
            "crates/ferrum-native-ops/src/new_runtime.rs",
            "crates/ferrum-native-ops-builder/src/new_runtime.rs",
            "crates/ferrum-kernels/src/native_ops.rs",
            "crates/ferrum-models/src/vnext/qwen35.rs",
        ] {
            let combined = analyze_paths([host[0], runtime]);
            assert!(combined.areas.contains(&ChangeArea::Build));
            assert!(combined.areas.contains(&ChangeArea::Kernel), "{runtime}");
            assert!(
                combined.areas.contains(&ChangeArea::Architecture),
                "{runtime}"
            );
        }
        // Manifest/build-hook changes can introduce dependencies beyond these
        // declared source modules and still require the separate content proof.
        for build in [
            "crates/ferrum-native-ops/Cargo.toml",
            "crates/ferrum-native-ops-builder/build.rs",
        ] {
            assert_eq!(analyze_paths([build]).areas, ALL_AREAS);
        }
    }

    #[test]
    fn reviewed_weight_sources_do_not_hide_program_or_device_changes() {
        let sources = [
            "crates/ferrum-quantization/src/gptq_marlin_source.rs",
            "crates/ferrum-models/src/vnext/qwen3_moe/weights.rs",
        ];
        for source in sources {
            assert_eq!(
                analyze_paths([source]).areas,
                [ChangeArea::WeightMaterialization]
            );
        }
        for other in [
            "crates/ferrum-quantization/src/gptq.rs",
            "crates/ferrum-quantization/src/new_source.rs",
            "crates/ferrum-models/src/vnext/qwen3_moe/program.rs",
            "crates/ferrum-models/src/vnext/another/weights.rs",
            "crates/ferrum-kernels/src/backend/cuda/quantization.rs",
        ] {
            let independent = analyze_paths([other]);
            let mixed = analyze_paths([sources[0], sources[1], other]);
            assert!(mixed.areas.contains(&ChangeArea::WeightMaterialization));
            for area in independent.areas {
                assert!(mixed.areas.contains(&area), "{other} lost {area:?}");
            }
            assert!(mixed.areas.contains(&ChangeArea::Kernel), "{other}");
        }
        let unknown = analyze_paths([sources[0], "unreviewed-runtime/weights.rs"]);
        assert_eq!(unknown.unknown_paths, ["unreviewed-runtime/weights.rs"]);
        assert_eq!(unknown.areas, ChangeArea::ALL);
    }

    #[test]
    fn isolated_engine_tests_and_packaging_do_not_erase_parent_execution_changes() {
        let tests = "crates/ferrum-engine/src/continuous_engine/tests.rs";
        let sampling = "crates/ferrum-engine/src/continuous_engine/tests/schema_sampling.rs";
        assert_eq!(
            analyze_paths([tests, sampling]).areas,
            [ChangeArea::Validation]
        );
        assert_eq!(analyze_paths([".gitignore"]).areas, [ChangeArea::Build]);
        for parent in [
            "crates/ferrum-engine/src/continuous_engine.rs",
            "crates/ferrum-engine/src/continuous_engine/new_runtime.rs",
            "crates/ferrum-engine/src/continuous_engine/tests/unreviewed.rs",
        ] {
            assert!(analyze_paths([tests, ".gitignore", parent])
                .areas
                .contains(&ChangeArea::Kernel));
        }
    }

    #[test]
    fn shared_contracts_and_engine_expand_interacting_behaviors() {
        for path in [
            "crates/ferrum-types/src/sampling.rs",
            "crates/ferrum-interfaces/src/tokenizer.rs",
            "crates/ferrum-runtime/src/resource.rs",
            "crates/ferrum-execution/src/model_executor.rs",
            "crates/ferrum-output/src/lib.rs",
            "crates/ferrum-engine/src/continuous_engine.rs",
        ] {
            let impact = analyze_paths([path]);
            for area in [
                ChangeArea::Template,
                ChangeArea::Termination,
                ChangeArea::Structured,
                ChangeArea::Tools,
                ChangeArea::Scheduler,
                ChangeArea::Kv,
                ChangeArea::Architecture,
            ] {
                assert!(impact.areas.contains(&area), "{path} omitted {area:?}");
            }
            assert!(impact.unknown_paths.is_empty());
        }
    }

    #[test]
    fn unknown_or_malformed_paths_are_retained_and_never_skipped() {
        for path in [
            "new-runtime/forward.rs",
            "crates/new-executor/src/lib.rs",
            "docs/fixture.json",
            "docs/../crates/ferrum-engine/src/lib.rs",
            "/tmp/input.rs",
            "",
            "crates\\ferrum-engine\\src\\lib.rs",
        ] {
            let impact = analyze_paths([path]);
            assert_eq!(impact.unknown_paths, [path]);
            assert_eq!(impact.paths[0].path, path);
            for area in ALL_AREAS {
                assert!(impact.areas.contains(area), "{path:?} omitted {area:?}");
            }
        }
    }

    #[test]
    fn release_refactor_slo_paths_keep_runtime_and_test_scopes() {
        let production = [
            "crates/ferrum-slo/src/lib.rs",
            "crates/ferrum-slo/src/queue.rs",
            "crates/ferrum-slo/src/snapshot.rs",
            "crates/ferrum-slo/src/worker.rs",
        ];
        for path in production {
            let impact = analyze_paths([path]);
            assert!(impact.unknown_paths.is_empty(), "{path}");
            assert_eq!(
                impact.areas,
                [
                    ChangeArea::Scheduler,
                    ChangeArea::Kv,
                    ChangeArea::Architecture,
                    ChangeArea::Observability,
                ],
                "{path}"
            );
        }
        let tests = [
            "crates/ferrum-slo/src/tests.rs",
            "crates/ferrum-slo/src/tests/worker_engine.rs",
            "crates/ferrum-slo/tests/engine_feedback.rs",
            "crates/ferrum-slo/tests/reference_mixed_execution.rs",
        ];
        for path in tests {
            let impact = analyze_paths([path]);
            assert!(impact.unknown_paths.is_empty(), "{path}");
            assert_eq!(impact.areas, [ChangeArea::Validation], "{path}");
        }
        let combined = analyze_paths(production.into_iter().chain(tests));
        assert!(combined.unknown_paths.is_empty());
        assert!(combined.areas.contains(&ChangeArea::Scheduler));
        assert!(combined.areas.contains(&ChangeArea::Observability));
        assert!(combined.areas.contains(&ChangeArea::Validation));
        for path in [
            "crates/ferrum-slo/src/new_policy.rs",
            "crates/ferrum-slo/src/tests/new_helper.rs",
            "crates/ferrum-slo/tests/fixtures/runtime.json",
        ] {
            let impact = analyze_paths([path]);
            assert_eq!(impact.unknown_paths, [path]);
            assert_eq!(impact.areas, ALL_AREAS);
        }
    }

    #[test]
    fn release_refactor_migration_paths_keep_deleted_production_scope() {
        let old = "crates/ferrum-bench-core/src/jsonl_journal.rs";
        let current = "crates/ferrum-journal/src/jsonl_journal.rs";
        let fixture = "crates/ferrum-devtools/tests/fixtures/vnext_legacy_contract_map.json";
        for path in [old, current] {
            let impact = analyze_paths([path]);
            assert!(impact.unknown_paths.is_empty());
            assert_eq!(
                impact.areas,
                [ChangeArea::Observability, ChangeArea::Validation]
            );
        }
        let impact = analyze_paths([old, current, fixture]);
        assert!(impact.unknown_paths.is_empty());
        assert_eq!(impact.paths.len(), 3);
        assert_eq!(
            impact.areas,
            [ChangeArea::Observability, ChangeArea::Validation]
        );
        assert_eq!(analyze_paths([fixture]).areas, [ChangeArea::Validation]);
        let unknown = "crates/ferrum-devtools/tests/fixtures/new_runtime_contract.json";
        assert_eq!(analyze_paths([unknown]).unknown_paths, [unknown]);
    }

    #[test]
    fn release_refactor_root_config_and_native_docs_keep_declared_reach() {
        let config = analyze_paths(["ferrum.toml"]);
        assert!(config.unknown_paths.is_empty());
        assert_eq!(config.areas, ALL_AREAS);
        let native_readme = "native-operators/cuda/README.md";
        let native = analyze_paths([native_readme]);
        assert!(native.unknown_paths.is_empty());
        assert_eq!(native.areas, [ChangeArea::Build]);
        assert_eq!(path_backend(native_readme), Some(Backend::Cuda));
        let combined = analyze_paths(["ferrum.toml", native_readme, "README.md"]);
        assert!(combined.unknown_paths.is_empty());
        assert_eq!(combined.areas, ALL_AREAS);
        assert!(combined.product_contract_changed);
    }

    #[test]
    fn readme_changes_keep_product_contract_obligations_separate() {
        let docs = analyze_paths(["docs/guide.md", "CHANGELOG.md"]);
        assert!(docs.areas.is_empty());
        assert!(!docs.product_contract_changed);
        let readme = analyze_paths(["README.md", "README_zh.md"]);
        assert!(readme.product_contract_changed);
        assert!(readme.areas.is_empty());
        assert!(readme.unknown_paths.is_empty());
    }

    #[test]
    fn full_diff_union_keeps_removed_code_and_ignores_input_order() {
        let before = "crates/ferrum-sampler/src/stop.rs";
        let after = "docs/stop.md";
        let first = analyze_paths([before, after, before]);
        let second = analyze_paths([after, before]);
        assert!(first.areas.contains(&ChangeArea::Termination));
        assert!(first.areas.contains(&ChangeArea::Structured));
        assert_eq!(first.areas, second.areas);
        let paths = |impact: &Impact| {
            impact
                .paths
                .iter()
                .map(|entry| entry.path.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(paths(&first), paths(&second));
    }

    #[test]
    fn declared_backend_modules_have_kernel_responsibility_without_model_state() {
        for (path, backend) in [
            (
                "crates/ferrum-kernels/src/backend/metal/mod.rs",
                Backend::Metal,
            ),
            (
                "crates/ferrum-kernels/src/backend/cuda/fused_silu_mul.rs",
                Backend::Cuda,
            ),
            ("crates/ferrum-kernels/src/backend/cpu.rs", Backend::Cpu),
            (
                "crates/ferrum-kernels/src/backend/cpu/vnext_ops.rs",
                Backend::Cpu,
            ),
            (
                "crates/ferrum-kernels/src/backend/cpu/vnext_runtime.rs",
                Backend::Cpu,
            ),
        ] {
            assert_eq!(path_backend(path), Some(backend));
            let impact = analyze_paths([path]);
            assert_eq!(impact.areas, [ChangeArea::Kernel]);
            assert!(
                !impact.areas.contains(&ChangeArea::BackendSubmission),
                "path names do not prove submission-only changes"
            );
            assert!(impact.unknown_paths.is_empty());
        }
        for path in [
            "crates/ferrum-kernels/src/backend/traits.rs",
            "crates/ferrum-kernels/src/backend/another/ops.rs",
            "crates/ferrum-kernels/src/metal/ops.rs",
            "crates/ferrum-kernels/src/backend/metal/../cuda/ops.rs",
            "crates/ferrum-kernels/src/backend/cpu/../cuda/ops.rs",
            "crates/ferrum-kernels/src/backend/cpu/",
            "crates/ferrum-models/src/vnext/qwen35.rs",
        ] {
            assert_eq!(path_backend(path), None, "{path}");
            assert!(analyze_paths([path])
                .areas
                .contains(&ChangeArea::Architecture));
        }
    }

    #[test]
    fn backend_and_build_changes_cannot_become_protocol_only_plans() {
        for path in [
            "crates/ferrum-kernels/src/cuda/ops.rs",
            "crates/ferrum-native-ops/src/new_runtime.rs",
            "Cargo.lock",
        ] {
            let impact = analyze_paths([path]);
            assert!(impact.areas.contains(&ChangeArea::Kernel));
            assert!(impact.areas.contains(&ChangeArea::Architecture));
        }
        let validation = analyze_paths([
            ".github/workflows/ci.yml",
            ".github/workflows/prepare-release.yml",
            ".github/workflows/release-delivery.yml",
            ".github/workflows/release-cloud-reaper.yml",
            ".github/workflows/release-windows.yml",
            ".github/actionlint.yaml",
            "crates/ferrum-bench-core/src/release_regression/selection.rs",
            "crates/ferrum-bench-core/tests/release_staging_workflows/installer.rs",
        ]);
        assert!(validation.areas.contains(&ChangeArea::Validation));
        assert!(validation.areas.contains(&ChangeArea::Build));
        assert!(validation.unknown_paths.is_empty());
        assert!(!validation.areas.contains(&ChangeArea::Kernel));
    }

    #[test]
    fn production_headers_and_sinks_retain_observability_without_inferred_numerics() {
        for path in [
            "crates/ferrum-bench-core/src/lib.rs",
            "crates/ferrum-journal/src/jsonl_journal.rs",
            "crates/ferrum-journal/src/jsonl_journal/delivery.rs",
            "crates/ferrum-journal/src/jsonl_journal/ownership.rs",
            "crates/ferrum-types/src/benchmark_correlation.rs",
            "crates/ferrum-bench-core/src/profile.rs",
            "crates/ferrum-bench-core/src/trace.rs",
        ] {
            let impact = analyze_paths([path]);
            assert!(impact.unknown_paths.is_empty());
            for area in ALL_AREAS {
                assert_eq!(
                    impact.areas.contains(area),
                    matches!(area, ChangeArea::Observability | ChangeArea::Validation),
                    "unexpected production observability scope for {path}: {area:?}"
                );
            }
        }
    }

    #[test]
    fn client_measurement_modules_keep_validation_without_hiding_production_or_unknown_paths() {
        let measurement = [
            "crates/ferrum-bench-core/src/client_slo.rs",
            "crates/ferrum-bench-core/src/client_slo/tests.rs",
            "crates/ferrum-bench-core/src/dataset.rs",
            "crates/ferrum-bench-core/src/dataset/records.rs",
            "crates/ferrum-bench-core/src/dataset/records/tests.rs",
            "crates/ferrum-bench-core/src/sse_text_event_gap.rs",
            "crates/ferrum-bench-core/src/sse_text_event_gap/tests.rs",
            "crates/ferrum-bench-core/examples/video_job_bench.rs",
            "crates/ferrum-bench-core/examples/video_job_bench/client.rs",
            "crates/ferrum-bench-core/examples/video_job_bench/comfy.rs",
            "crates/ferrum-bench-core/examples/video_job_bench/lifecycle.rs",
            "crates/ferrum-bench-core/examples/video_job_compare.rs",
            "crates/ferrum-bench-core/src/resource_usage.rs",
            "crates/ferrum-bench-core/src/resource_usage/gpu.rs",
            "crates/ferrum-bench-core/src/resource_usage/procfs.rs",
            "crates/ferrum-bench-core/src/resource_usage/timing.rs",
            "crates/ferrum-diffusion/examples/bench_latent_layout.rs",
            "crates/ferrum-bench-core/tests/release_staging_workflows/cuda_delivery.rs",
        ];
        for path in measurement {
            let impact = analyze_paths([path]);
            assert_eq!(impact.areas, [ChangeArea::Validation]);
            assert!(impact.unknown_paths.is_empty(), "{path}");
        }
        for unknown in [
            "crates/ferrum-bench-core/src/dataset/runtime.rs",
            "crates/ferrum-bench-core/src/client_slo/new_policy.rs",
            "crates/ferrum-bench-core/src/resource_usage/new_policy.rs",
            "crates/ferrum-bench-core/examples/video_job_bench/new_policy.rs",
            "crates/ferrum-diffusion/examples/unknown.rs",
            "crates/ferrum-bench-core/tests/release_staging_workflows/unknown.rs",
        ] {
            let impact = analyze_paths(measurement.into_iter().chain([unknown]));
            assert_eq!(impact.areas, ALL_AREAS);
            assert_eq!(impact.unknown_paths, [unknown]);
        }
        let mixed = analyze_paths(measurement.into_iter().chain([
            "crates/ferrum-bench-core/src/lib.rs",
            "native-operators/cuda/upstream-linear/mmq.cu",
        ]));
        assert_eq!(
            mixed.areas,
            [
                ChangeArea::Kernel,
                ChangeArea::Build,
                ChangeArea::Observability,
                ChangeArea::Validation,
            ]
        );
    }

    #[test]
    fn known_regression_tools_do_not_inherit_inference_component_scope() {
        for path in [
            "crates/ferrum-cli/examples/model_regression.rs",
            "crates/ferrum-cli/examples/model_regression/cases.rs",
            "crates/ferrum-cli/examples/model_regression/process.rs",
            "crates/ferrum-cli/examples/model_regression/protocol.rs",
            "crates/ferrum-cli/examples/model_regression/stop.rs",
            "crates/ferrum-cli/examples/model_regression/stop_tests.rs",
            "crates/ferrum-bench-core/src/release_regression/selection.rs",
            "crates/ferrum-bench-core/src/release_candidate/staging.rs",
            "crates/ferrum-bench-core/examples/release_delivery.rs",
            "crates/ferrum-bench-core/examples/release_delivery/cloud.rs",
            "crates/ferrum-bench-core/examples/contract_checks.rs",
            "crates/ferrum-bench-core/examples/checkpoint_diff.rs",
            "crates/ferrum-bench-core/examples/checkpoint_diff/tests.rs",
            "crates/ferrum-bench-core/examples/regression_plan.rs",
            "crates/ferrum-bench-core/examples/regression_plan/native_artifacts.rs",
            "crates/ferrum-bench-core/examples/regression_plan/native_artifacts/topology.rs",
            "crates/ferrum-bench-core/examples/regression_plan/native_artifacts/publication.rs",
            "crates/ferrum-bench-core/examples/regression_plan/native_artifacts/windows_build.rs",
            "crates/ferrum-bench-core/examples/regression_plan/readme.rs",
            "crates/ferrum-bench-core/examples/regression_plan/readme_tests.rs",
            "crates/ferrum-bench-core/examples/release_candidate/workspace.rs",
            "crates/ferrum-bench-core/src/stats.rs",
            "crates/ferrum-bench-core/src/images/arrival.rs",
            "crates/ferrum-bench-core/src/images/delivery.rs",
            "crates/ferrum-bench-core/src/images/tests/delivery.rs",
            "crates/ferrum-bench-core/src/images/png_response.rs",
            "crates/ferrum-bench-core/src/images/continuous_trace.rs",
            "crates/ferrum-bench-core/src/images/continuous_trace/join.rs",
            "crates/ferrum-bench-core/src/images/continuous_trace/tests/timing.rs",
            "crates/ferrum-bench-core/examples/compare_png_pixels.rs",
            "crates/ferrum-bench-core/examples/image_run_comparison/fieller.rs",
            "crates/ferrum-bench-core/examples/product_scenes.rs",
            "crates/ferrum-bench-core/tests/release_staging_workflows/installer.rs",
            "crates/ferrum-bench-core/tests/release_staging_workflows/windows_build.rs",
        ] {
            let impact = analyze_paths([path]);
            assert_eq!(impact.areas, [ChangeArea::Validation], "{path}");
            assert!(impact.unknown_paths.is_empty());
        }
        let combined = analyze_paths([
            "crates/ferrum-cli/examples/model_regression/protocol.rs",
            "crates/ferrum-journal/src/jsonl_journal.rs",
        ]);
        assert!(combined.areas.contains(&ChangeArea::Observability));
        assert!(combined.areas.contains(&ChangeArea::Validation));
        assert!(!combined.areas.contains(&ChangeArea::Kernel));
        let unreviewed =
            analyze_paths(["crates/ferrum-bench-core/examples/regression_plan/unreviewed.rs"]);
        assert_eq!(unreviewed.areas, ALL_AREAS);
        assert_eq!(unreviewed.unknown_paths.len(), 1);
        let nested =
            "crates/ferrum-bench-core/examples/regression_plan/native_artifacts/unreviewed.rs";
        assert_eq!(analyze_paths([nested]).unknown_paths, [nested]);
        let new_trace_consumer =
            "crates/ferrum-bench-core/src/images/continuous_trace/new_runtime_consumer.rs";
        assert_eq!(
            analyze_paths([new_trace_consumer]).unknown_paths,
            [new_trace_consumer]
        );
    }

    #[test]
    fn reviewed_unit_tests_are_validation_while_unknown_helpers_remain_conservative() {
        for path in [
            "crates/ferrum-execution/src/driver/tests.rs",
            "crates/ferrum-scheduler/src/implementations/continuous/tests/decode_fairness.rs",
            "crates/ferrum-models/src/vnext/qwen35/tests/derived_fp8/dense.rs",
            "crates/ferrum-server/src/axum_server/tests.rs",
            "crates/ferrum-server/src/axum_server/tests/history.rs",
            "crates/ferrum-server/src/axum_server/tests/engine_stop_contract.rs",
            "crates/ferrum-server/src/axum_server/tests/engine_stop_contract/executor.rs",
            "crates/ferrum-server/src/axum_server/tests/engine_stop_contract/structured.rs",
            "crates/ferrum-server/src/axum_server/tests/engine_stop_contract/tools.rs",
        ] {
            assert_eq!(analyze_paths([path]).areas, [ChangeArea::Validation]);
        }
        for path in [
            "crates/ferrum-server/src/axum_server/tests/engine_stop_contract/unreviewed.rs",
            "crates/ferrum-kv/src/managers/paged.rs",
        ] {
            assert!(
                analyze_paths([path]).areas.contains(&ChangeArea::Kv),
                "{path}"
            );
        }
    }

    #[test]
    fn private_devtools_source_and_manifest_keep_build_validation_but_unknown_config_does_not() {
        for path in [
            "crates/ferrum-devtools/Cargo.toml",
            "crates/ferrum-devtools/src/bin/release_delivery.rs",
            "crates/ferrum-devtools/src/bin/contract_checks.rs",
            "crates/ferrum-devtools/src/bin/model_regression.rs",
            "crates/ferrum-devtools/src/bin/model_regression/identity.rs",
            "crates/ferrum-devtools/src/bin/release_delivery/cloud/api.rs",
        ] {
            let impact = analyze_paths([path]);
            assert_eq!(impact.areas, [ChangeArea::Build, ChangeArea::Validation]);
            assert!(impact.unknown_paths.is_empty());
        }
        for path in [
            "crates/ferrum-devtools/build.rs",
            "crates/ferrum-devtools/runtime-config.toml",
            "crates/ferrum-devtools/src/runtime-config.json",
            "crates/new-devtools/src/bin/tool.rs",
        ] {
            let impact = analyze_paths([path]);
            assert_eq!(impact.areas, ALL_AREAS);
            assert_eq!(impact.unknown_paths, [path]);
        }
        // Old release intervals still contain the removed example paths.
        for path in [
            "crates/ferrum-bench-core/examples/release_delivery.rs",
            "crates/ferrum-bench-core/examples/contract_checks.rs",
        ] {
            assert_eq!(analyze_paths([path]).areas, [ChangeArea::Validation]);
        }
    }

    #[test]
    fn unreviewed_modules_and_other_examples_are_not_assumed_validation_only() {
        for path in [
            "crates/ferrum-bench-core/src/new_runtime_sink.rs",
            "crates/ferrum-bench-core/examples/new_runner.rs",
            "crates/ferrum-bench-core/tests/shared/new_fixture.rs",
            "crates/ferrum-bench-core/tests/release_staging_workflows/unreviewed.rs",
        ] {
            let impact = analyze_paths([path]);
            assert_eq!(impact.unknown_paths, [path]);
            assert_eq!(impact.areas, ALL_AREAS);
        }
        for path in [
            "crates/ferrum-cli/src/commands/run.rs",
            "crates/ferrum-cli/examples/new_runtime.rs",
            "crates/ferrum-cli/examples/model_regression/new_helper.rs",
            "crates/ferrum-cli/tests/shared/new_fixture.rs",
        ] {
            assert_eq!(analyze_paths([path]).areas, ALL_AREAS, "{path}");
        }
    }

    #[test]
    fn independent_component_changes_are_unioned_not_overwritten() {
        let impact = analyze_paths([
            "crates/ferrum-scheduler/src/lib.rs",
            "crates/ferrum-tokenizer/src/lib.rs",
        ]);
        for area in [
            ChangeArea::Scheduler,
            ChangeArea::Kv,
            ChangeArea::Template,
            ChangeArea::Termination,
            ChangeArea::Structured,
            ChangeArea::Tools,
        ] {
            assert!(impact.areas.contains(&area));
        }
        assert!(!impact.areas.contains(&ChangeArea::Download));
    }
    #[test]
    fn integration_targets_are_validation_but_nested_unknown_and_mixed_changes_are_not() {
        for component in [
            "ferrum-cli",
            "ferrum-engine",
            "ferrum-output",
            "ferrum-models",
            "ferrum-kernels",
            "ferrum-bench-core",
            "ferrum-devtools",
        ] {
            let test = format!("crates/{component}/tests/a_new_boundary.rs");
            assert_eq!(
                analyze_paths([test.as_str()]).areas,
                [ChangeArea::Validation]
            );
            let nested = format!("crates/{component}/tests/support/a_boundary.rs");
            assert_ne!(
                analyze_paths([nested.as_str()]).areas,
                [ChangeArea::Validation]
            );
        }
        let unknown = analyze_paths(["crates/new-component/tests/looks_like_a_test.rs"]);
        assert_eq!(unknown.areas, ALL_AREAS);
        assert_eq!(
            unknown.unknown_paths,
            ["crates/new-component/tests/looks_like_a_test.rs"]
        );
        let mixed = analyze_paths([
            "crates/ferrum-cli/tests/a_new_boundary.rs",
            "crates/ferrum-cli/src/commands/run.rs",
        ]);
        assert_eq!(mixed.areas, ALL_AREAS);
        for malformed in [
            "crates/ferrum-cli/tests/.rs",
            "crates/ferrum-cli/tests/readme.md",
        ] {
            assert_eq!(analyze_paths([malformed]).areas, ALL_AREAS);
        }
    }
    #[test]
    fn source_transfer_and_protocol_parsers_keep_their_actual_shared_responsibilities() {
        for path in [
            "crates/ferrum-models/src/source.rs",
            "crates/ferrum-models/src/hf_download.rs",
            "crates/ferrum-models/src/hf_download/selection.rs",
            "crates/ferrum-models/src/hf_download/metadata_inventory.rs",
            "crates/ferrum-models/src/source/cached_weights.rs",
            "crates/ferrum-cli/src/source_resolver/cache.rs",
        ] {
            assert_eq!(analyze_paths([path]).areas, [ChangeArea::Download]);
        }
        let resolver = analyze_paths(["crates/ferrum-cli/src/source_resolver.rs"]);
        assert_eq!(
            resolver.areas,
            [
                ChangeArea::Download,
                ChangeArea::Template,
                ChangeArea::Scheduler,
                ChangeArea::Kv,
                ChangeArea::Observability,
            ]
        );
        assert!(!resolver.areas.contains(&ChangeArea::Kernel));
        assert_eq!(
            analyze_paths(["crates/ferrum-cli/src/source_resolver/product_source_selection.rs"])
                .areas,
            [
                ChangeArea::Download,
                ChangeArea::Template,
                ChangeArea::Termination
            ]
        );
        assert_eq!(
            analyze_paths(["crates/ferrum-cli/src/source_resolver/source_identity_tests.rs"]).areas,
            [ChangeArea::Validation]
        );
        for path in [
            "crates/ferrum-server/src/axum_server/profile.rs",
            "crates/ferrum-server/src/axum_server/replay.rs",
        ] {
            assert!(analyze_paths([path])
                .areas
                .contains(&ChangeArea::Observability));
        }
        let adapter = analyze_paths(["crates/ferrum-server/src/axum_server.rs"]);
        assert_eq!(
            analyze_paths(["crates/ferrum-server/src/axum_server/chat_request.rs"]).areas,
            adapter.areas
        );
        assert_eq!(
            adapter.areas,
            [
                ChangeArea::Template,
                ChangeArea::Termination,
                ChangeArea::Structured,
                ChangeArea::Tools,
                ChangeArea::Scheduler
            ]
        );
        for path in [
            "crates/ferrum-engine/src/engine.rs",
            "crates/ferrum-kv/src/managers/paged.rs",
            "crates/ferrum-cli/src/unreviewed.rs",
            "crates/ferrum-server/src/unreviewed.rs",
        ] {
            assert!(
                analyze_paths([path]).areas.contains(&ChangeArea::Kv),
                "{path}"
            );
        }
        for path in [
            "crates/ferrum-types/src/reasoning.rs",
            "crates/ferrum-types/src/reasoning/gemma.rs",
            "crates/ferrum-types/src/harmony.rs",
            "crates/ferrum-types/src/reasoning_controls.rs",
        ] {
            assert_eq!(
                analyze_paths([path]).areas,
                [
                    ChangeArea::Template,
                    ChangeArea::Termination,
                    ChangeArea::Structured,
                    ChangeArea::Tools
                ]
            );
        }
        let mixed = analyze_paths([
            "crates/ferrum-models/src/hf_download.rs",
            "crates/ferrum-kernels/src/backend/metal/mod.rs",
        ]);
        assert!(mixed.areas.contains(&ChangeArea::Download));
        assert!(mixed.areas.contains(&ChangeArea::Kernel));
        assert!(!mixed.areas.contains(&ChangeArea::Architecture));
        let metadata = "crates/ferrum-models/src/vnext/hf_metadata.rs";
        assert_eq!(
            analyze_paths([metadata]).areas,
            [
                ChangeArea::Download,
                ChangeArea::Template,
                ChangeArea::Termination
            ]
        );
        // A separate model-program change cannot inherit the metadata scope.
        assert!(
            analyze_paths([metadata, "crates/ferrum-models/src/vnext/qwen35.rs"])
                .areas
                .contains(&ChangeArea::Kernel)
        );
        assert_ne!(
            analyze_paths(["crates/ferrum-models/src/hf_download/unknown.rs"]).areas,
            [ChangeArea::Download]
        );
        let config = "crates/ferrum-models/src/vnext/qwen3_moe/config.rs";
        assert_eq!(
            analyze_paths([config]).areas,
            [ChangeArea::Download, ChangeArea::Architecture]
        );
        let weights = analyze_paths([
            config,
            "crates/ferrum-models/src/vnext/qwen3_moe/weights.rs",
        ]);
        assert!(weights.areas.contains(&ChangeArea::WeightMaterialization));
        assert!(weights.areas.contains(&ChangeArea::Architecture));
        assert!(analyze_paths([
            config,
            "crates/ferrum-models/src/vnext/qwen3_moe/program.rs"
        ])
        .areas
        .contains(&ChangeArea::Kernel));
    }
}
