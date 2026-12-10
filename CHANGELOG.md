# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.21.0]

### Added

- Qwen4-35B-A3B text, image and video prompts on DGX Spark, with native ModelOpt NVFP4/MXFP8 inference through the CLI and HTTP API.
- Native Wan-Animate-2 video generation and base Qwen-Image 2.1 image generation and editing.

## [0.20.1] - 2026-11-18

### Fixed

- Image serving accepts an API key from the CLI or a partial server config. The Playground uses that key for generation and edits, keeps it in page memory, and clears it on refresh. Unhealthy image services return HTTP 503.
- Image serving releases the worker's output slot before notifying the client. With a single slot, the next request can start as soon as the previous response and its data are released. An unread response still holds its slot.
- Video uploads time out when stalled. Finished jobs free an active slot, survive normal server restarts, and expire under the configured age, byte and count limits. A download in progress can finish after the job is deleted.
- On RTX 5090, P-H3 and FastH3 can share CUDA 12.8 and the CUDA 12 build of cuDNN 9.20. FastH3 finds FFmpeg on the system PATH for MP4 output. Only video references need ffprobe. Reference probes apply the decoder pixel limit before reading frames.

### Installation and validation

- The Linux SM120 download is 90,312,338 bytes, up 109,693 bytes (0.12%) from v0.20.0. The RTX 5090 text checks passed without cuDNN, FFmpeg or a CUDA SDK. Image and video users install their model checkpoints and system dependencies separately.
- P-H3 needs a JSON configuration for its model paths and resource limits. FastH3's RTX 5090 preset needs its checkpoint and output directories. Direct startup from a model directory is tracked in [#528](https://github.com/sizzlecar/ferrum-infer-rs/issues/528).

## [0.20.0] - 2026-11-17

### Added

- Native FastH3 NVFP4 video generation with image, video and audio references through `run` and asynchronous `/v1/videos` jobs. Compatible requests share an iterative worker; capacity pressure can defer admission or reduce the active batch while preserving generation settings. Linux CUDA on RTX 5090 is the qualified video platform; see [setup, examples and measured limits](docs/video-generation.md).
- Explicit `--runtime-pool-preparation within-budget` startup preparation for text `run` and `serve`. It prepares compiled workload pools before readiness when the existing memory budget permits; otherwise it retains on-demand allocation without reducing configured capacity. On-demand remains the default.

### Fixed

- Keep eligible single-request CUDA attention replay stable across context boundaries.
- Grow shared runtime pools with bounded physical headroom, retaining required-only retries after reclamation and typed native allocation failures.

### Validation scope and remaining work

- The qualified 480p five-second video workload on RTX 5090 reduced C1 completion latency by 32.3% and increased C2 throughput by 43.7% against FastVideo across three paired repetitions. These comparisons apply to the recorded development binaries. The final Linux SM120 archive separately passed CLI generation and six HTTP video jobs, including C1/C2, with complete audio/video decoding; this functional check is not a new paired performance comparison. Long-reference requests completed but missed their latency target; 768p has only a single functional qualification.
- Explicit text pool preparation passed three paired ShareGPT sweeps on RTX 5090: 1,152 timed requests completed, with C16 TTFT P99 of 245–297 ms versus 610–2,017 ms in the same binary's on-demand mode. Observed device memory increased by about 1.6 GiB, and median TTFT did not improve consistently. See the [evidence and limitations](docs/goal-windows-v0191-retest.zh.md).
- The external RTX 4070 Ti Windows report is not closed: the short-prompt C1 throughput and C8/C16 median TTFT gaps still need matched reproduction. Cross-batch byte-identical text is not guaranteed. Windows signing identity is not configured; current Windows artifacts remain unsigned.

## [0.19.1] - 2026-11-12

### Added

- Optional bearer API key authentication for text and image serving, through `--api-key`, `FERRUM_API_KEY`, or `[server] api_key`. Authentication remains off when no key is configured; health checks and static assets remain public. Credentials are excluded from runtime diagnostics and benchmark environment snapshots.
- Ordered multi-reference Qwen-Image-2.1-Turbo editing through the API and CLI, with up to ten reference images.

### Changed

- Automatically select the qualified Q6 F16 prefill path for compatible Qwen3.5 GGUF models. FFN projections with 33–2048 rows can use native MMQ instead of the generic Q6 fallback; the previous numerical profile remains explicitly selectable.
- Use device sampling for eligible greedy first tokens, avoiding full-vocabulary host readback. Stochastic and structured sampling retain their declared output requirements.

### Fixed

- Build Linux release Q6 operators from the current locked source and require the prefill capability export, preventing a release from silently shipping the older implementation.
- Preserve full-logit output reservations for managed causal execution.

## [0.12.2] - 2026-09-20

### Changed

- Enabled native prefix-state reuse by default in `serve` when the compiled model plan supports checkpoints. Retained state shares the runtime memory budget and pressure eviction; explicit cache settings retain precedence, and `run` keeps its existing default.
- Optimized Metal PQ2_0 prefill and decode with aligned input loads, complete-tile specialization, shared weight unpacking and reduced address calculations. Reused identical adjacent Hadamard transforms and specialized supported causal-attention head dimensions while preserving F32 arithmetic and fallback paths.
- Removed duplicate prompt retention and text-prefix scanning from native serving, and added separate SwiGLU projection and activation timing to profiling.

### Fixed

- Refreshed Windows build parallelism from available capacity before each build phase, and improved release evidence retrieval and failure reporting.
- Stabilized Orchestral tool-result auditing when other workspace crates enable order-preserving JSON serialization.

## [0.12.1] - 2026-09-19

### Added

- Added `bonsai2:27b` for `run`, `serve`, and `pull`, with automatic selection of the official PQ2_0 weights and matching metadata at pinned revisions. The alias uses the normal runtime configuration and preserves explicit source overrides.

### Fixed

- Unified native `run` and `serve` capacity selection around available device memory and the compiled resource plan, including actual weight layouts, sequence state and provider workspaces. Unset context, batch and concurrency limits adapt to the machine; explicit limits retain precedence and report capacity errors instead of being silently reduced.
- Removed legacy automatic KV/context defaults from native GGUF startup. Terminal history, request admission and reported configuration use the same resolved limits.

## [0.12.0] - 2026-09-18

### Added

- Added packed GGUF PQ2_0 and declared Hadamard transforms on Metal and CUDA, including embedding inverse transforms and mixed projection layouts, with incompatible metadata rejected explicitly.
- Validated official Bonsai 2 27B PQ2_0 text inference on Metal with FP16 KV through `run`, `serve`, an 8K-context request, and Orchestral tool execution and continuation. CUDA operator and small checkpoint tests pass on real hardware; full 27B CUDA model validation remains pending.
- Added native checkpoint restore coverage for PQ2_0/Hadamard hybrid models, including GDN and causal KV state, with actual Bonsai prefix-state reuse verified on Metal and retained state charged to the runtime memory budget.

### Changed

- Optimized Metal PQ2 decode, prefill and 1024-point Hadamard execution while retaining F32 transform intermediates and generic device fallbacks.

## [0.11.0] - 2026-09-17

### Fixed

- Corrected packed Metal attention row offsets for head dimensions whose row size is not 16-byte aligned, covering both FP16 and INT8 KV.
- Applied KV precision before automatic attention-policy selection in `run` and `serve`, and rejected explicit KV settings that unsupported or fixed-storage loaders would otherwise ignore.
- Preserved full-input capacity requirements while reclaiming dynamic pools, preventing repeated growth and reclamation from blocking an otherwise admissible request.
- Rejected requests whose combined plan-derived memory requirements cannot fit the runtime budget, while retaining retryable admission for temporary resource contention.
- Initialized terminal colors safely on Windows.
- Restored public installation verification when optional release jobs are skipped.

### Changed

- Typed `MemoryRequirements` reports now serialize complete-model token-scaled and fixed sequence state under `typed_sequence_state`, omitting the legacy per-layer `kv_cache_memory_per_token` field. New readers retain legacy-wire support; older consumers must be updated to interpret typed reports.
- Added a Metal INT8 GQA prefill path that shares KV tiles across query heads and uses vectorized KV reads, retaining separate payload and scale storage.

### Added

- Added opt-in `--kv-dtype int8` / `runtime.kv_dtype` to `run` and `serve` for supported vNext standard causal attention on Metal and portable CUDA, with per-token/head scales and typed capacity accounting. FP16 remains the default; unsupported combinations fail explicitly. KV payload and scales are checkpointed together; whole-model restore requires support for every model state.
- Added optional `/v1/models` reasoning metadata that distinguishes a supported thinking switch and its effective default from explicitly declared effort levels.
- Exposed resolved KV precision and complete-model logical state requirements in health and effective configuration, separating them from legacy estimates and actual allocator residency.

## [0.10.0] - 2026-09-16

### Fixed

- Reported context-capacity failures as structured HTTP 400 errors before streaming begins, so clients can distinguish them from transient server failures.

### Changed

- Enabled independent staging of eligible Q4/Q5 FFN projections in mixed-format Metal prefill, with storage-layout checks and reusable scratch capacity.

### Added

- Added native profile summaries that distinguish shared GPU work from per-request observations and avoid duplicate accounting.

See the [published release notes](https://github.com/sizzlecar/ferrum-infer-rs/releases/tag/v0.10.0) for the remaining changes and validation scope.

## [0.9.0] - 2026-09-10

### Added

- Added explicit numerical execution profiles resolved before vNext initialization, with the selected profile retained in runtime evidence.
- Added vNext CPU inference and native CUDA GGUF operations, including F32-master attention paths.
- Added exact GGUF file selection across `pull`, `run`, and `serve`.

### Changed

- Prepared reusable CUDA execution on demand as request shapes arrive, with bounded preparation capacity.

### Fixed

- Resolved cached GGUF repositories consistently in `list`, `run`, and `serve`.
- Preserved native framing for forced tool calls and scoped tool JSON guidance to final responses.
- Repaired Windows PowerShell startup and displayed installer download progress.

See the [published release notes](https://github.com/sizzlecar/ferrum-infer-rs/releases/tag/v0.9.0) for the full change list.

## [0.8.9] - 2026-09-09

### Fixed

- Honored Chat Completions `reasoning_effort` and Responses `reasoning.effort`, preserving model defaults when omitted and respecting declared model capabilities.
- Allowed automatic tool calls alongside strict final JSON schemas in Chat Completions and Responses, including streaming, while giving schema-valid final answers precedence over ambiguous tool-call JSON.
- Recovered incomplete model downloads in `run` and `serve` by fetching missing weights, tokenizer, and chat-template files while reusing completed cache entries; `list` now identifies incomplete snapshots.

### Added

- Added one-command installation on Apple Silicon macOS, Linux x86_64, and Windows x64, with PATH setup and upgrades that keep existing processes running while new launches use the updated version.
- Added a native Windows EXE installer and portable CUDA package for a single NVIDIA sm89 GPU, bundling CUDA and VC runtimes and using the installed NVIDIA driver.

See the [published release notes](https://github.com/sizzlecar/ferrum-infer-rs/releases/tag/v0.8.9) for the full change list.

## [0.8.8] - 2026-09-07

### Fixed

- Preserved literal thinking tags in final text after a prompt-opened reasoning block closes.
- Preserved native Harmony tool-call identity when validating named tool choices, and rejected native tool calls when `tool_choice` is `none`.
- Selected the root checkpoint's indexed SafeTensors shards for fresh `run` and `serve` downloads, while retaining full-repository downloads for other consumers.
- Kept cold-download progress on stderr so `run --output-format jsonl` emits only JSONL on stdout.
- Loaded standalone Hugging Face chat templates in production Qwen packages, beyond downloading the template file.
- Accepted omitted GPTQ v1 format metadata and materialized supported symmetric GPTQ MoE routers as dense execution weights.

### Added

- Added explicit `HF_REPO@<40-hex-commit>` source selection for `run`, `serve`, and `pull`.
- Added CPU contract tests across HTTP, engine, and CLI boundaries, required real Metal/CUDA numerical checks, and selected real-model acceptance checks. These are validation improvements, not additional model-support claims.
- Automated candidate staging, evidence verification, and publication to crates.io, GitHub Releases, and Homebrew, with installation startup checks.

## [0.8.7] - 2026-09-05

### Fixed
- Included standalone Jinja chat templates in fresh Hugging Face downloads, allowing models such as GPT-OSS to load their required template.
- Kept active requests producing output while a later request processes a long prompt.
- Removed a redundant single-pass loop in runtime resource allocation.
- Preserved stop-sequence boundaries across streamed tokens, retained legal text before a stop, and flushed buffered text consistently through `run` and `serve`.
- Accepted `reasoning_content` in assistant history without losing it during multi-turn tool requests, while preserving model-template behavior and the existing `reasoning` response field.
- Preserved parsed GPT-OSS Harmony assistant history across `run` turns and applied JSON constraints within the final response channel.
- Parsed Gemma native thought channels in `run` and `serve`, including empty thought frames, tool-result continuations, and structured output.
- Accepted GPT-OSS text truncated by explicit user stops through `run` and synchronous or streaming chat requests. The engine distinguishes user stops from model EOS so malformed natural completions and incomplete tool calls remain errors.

## [0.8.6] - 2026-09-04

### Added
- Added caller-owned OpenAI Responses history with reasoning replay and namespace-aware tool loops.

### Fixed
- Preserved typed and whitespace-sensitive Qwen XML tool arguments.
- Retried model templates that reject interleaved system messages using ordered coalescing, with a typed opt-out.
- Restored concurrent CUDA greedy-decode throughput by keeping repetition penalties and row-wise token selection on device, and corrected paged-attention shared-memory sizing above 16K tokens.

## [0.8.5] - 2026-09-03

### Changed
- Optimized the vNext Metal causal-attention prefill and gated-delta execution paths used by Qwen3.5 long-context requests.
- Clarified model-derived context defaults and explicit context-limit behavior for OpenAI-compatible clients.

### Fixed
- Fixed Metal device-timing attribution when a submission contains commands without GPU counter samples.
- Added long-context admission coverage so an intentionally configured 4,096-token limit fails clearly while supported larger contexts are admitted.

## [0.8.0] - 2026-08-14

### Added
- Added the typed vNext execution path for the three release models across Apple Metal and NVIDIA CUDA, with shared `ferrum run` and OpenAI-compatible `ferrum serve` contracts.
- Added tokenizer-aware constrained decoding for `json_object` and strict `json_schema`, request replay/profile modes, and release-gated resource admission evidence.
- Added reproducible release-candidate correctness, performance, staged-asset, and publication gates.

### Changed
- Runtime memory, admission, scheduling, model resolution, and profiling policies are represented by typed CLI/config values and recorded in release artifacts.
- The v0.8.0 release ships CPU, Apple Silicon Metal, and Linux CUDA sm89 tarballs. It does not ship or promise an officially maintained Docker distribution.

### Fixed
- Fixed streaming text-byte sampling around incomplete UTF-8 fragments, request-local forbidden-token handling, and multiple scheduler/resource cleanup regressions.
- Fixed performance evidence portability while retaining binary, source, hardware, command, and raw-artifact identity checks.

### Known scope
- v0.8.0 is a language-only release. It does not claim vision or multimodal model support.
- Non-release model migration and exhaustive legacy physical removal remain post-release hardening work; unsupported paths continue to fail closed.

## [0.7.6] - 2026-06-05

### Added
- G0 release validation now requires an accelerator model matrix that covers both Qwen3-30B-A3B MoE/GPTQ and a Llama 8B-class dense model.
- Added a supplemental CUDA Llama dense release gate for `ferrum run`, `ferrum serve`, streaming usage, and `bench-serve` performance evidence.

### Fixed
- Fixed Qwen3 OpenAI-compatible API regressions for structured output, tool-call fallback behavior, streaming, and REPL input handling.
- Hardened release validators and binary gates to scan response bodies and logs for release-blocking patterns.
- Fixed runtime environment registry CI coverage so source gates account for documented runtime knobs.

### Changed
- Metal G0 validation is documented and enforced as both a correctness gate and README performance gate.
- Final G0 release summary now treats CUDA Qwen full and CUDA Llama dense evidence as required official release inputs.

## [0.1.0] - 2024-01-01

### Added
- Initial release
- Basic project structure
- Core functionality implementation
- Test framework setup
- CI/CD pipeline configuration
- Documentation and guides

---

## Release Types

- **Major version (X.y.z)**: Breaking changes that are not backward compatible
- **Minor version (x.Y.z)**: New features that are backward compatible
- **Patch version (x.y.Z)**: Bug fixes and minor improvements

## Changelog Categories

- **Added**: for new features
- **Changed**: for changes in existing functionality
- **Deprecated**: for soon-to-be removed features
- **Removed**: for now removed features
- **Fixed**: for any bug fixes
- **Security**: in case of vulnerabilities
