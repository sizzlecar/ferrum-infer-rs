# Ferrum agent guide

Check `git status -sb`, upstream changes and the affected code first. Preserve
unrelated edits. Keep the fix focused and report other findings separately.

## Code map

| Task | Start under `crates/` |
| --- | --- |
| CLI and HTTP | `ferrum-cli/src/commands`, `ferrum-server/src/axum_server` |
| Contracts and execution | `ferrum-types`, `ferrum-interfaces`, `ferrum-runtime`, `ferrum-execution` |
| Text batching and KV cache | `ferrum-engine/src/continuous_engine`, `ferrum-scheduler`, `ferrum-kv` |
| Image and video | `ferrum-engine/src/{image_generation,video_generation,iterative_service}`, `ferrum-diffusion` |
| Models and compute | `ferrum-models`, `ferrum-quantization`, `ferrum-kernels` |
| Native operators | `ferrum-native-ops`, `ferrum-native-ops-builder` |
| Tests, benchmarks and releases | `ferrum-testkit`, `ferrum-bench-core`, `ferrum-devtools` |

## Implementation

- Use [the pinned toolchain](rust-toolchain.toml) and `Cargo.lock`. Update
  [workspace members](Cargo.toml) when crates change. Split modules by responsibility.
- Expose typed defaults, CLI/config options or documented presets. Avoid hidden
  switches. Prefer protocol rules and declared capabilities over name checks.
  Preserve the model template's behavior.
- Keep tests and benchmarks in Rust. Do not add Python or shell test wrappers
  or one-off validation scripts. Keep typed fixtures beside tests and use minimal
  JSON for parsing or wire compatibility.
- Test behavior, safety and capacity limits. Never gate on machine IDs, commits,
  dirty state, artifact paths, PASS text, fixed benchmark matrices, style counts,
  repetition totals or pass ratios.

## Validation

- **Docs only** — verify content, links and anchors. Run `git diff --check`. Skip builds.
- **Code** — start with the smallest affected test. Prefer hardware-independent
  tests. Exercise shared inference via `ferrum run` and `ferrum serve`. For changes
  confined to one entrypoint, test it and explain why the other is unaffected.
- **PR validation** — run the workspace and applicable backend checks below.
  Report failures, skips and unverified paths explicitly.

```sh
cargo fmt --all -- --check
cargo check --locked --workspace --all-targets
cargo clippy --locked --workspace --all-targets -- -A warnings
cargo test --locked --workspace --all-targets
cargo test --locked --workspace --doc
```

| Compile check | Command |
| --- | --- |
| Metal on macOS | `cargo check --locked --workspace --all-targets --features metal` |
| CUDA host with CI's pinned `FERRUM_NATIVE_OPERATOR_SET_LOCK` | `cargo check --locked -p ferrum-cli --bin ferrum --features cuda,vllm-moe-marlin,vllm-paged-attn-v2` |

[CI](.github/workflows/ci.yml) allows Clippy warnings, requires command success
and runs `contract_checks`. Test affected execution paths on real hardware.
Report compilation, [GPU numerics](docs/backend-numerics.md), protocol validity,
output quality and performance separately. Follow the [release procedure](docs/release-regression.md)
for release validation.

## Performance evidence

- Compare on the same hardware. Record server/client versions, commands, model,
  precision, config, dataset, input/output sizes, warmup, repetitions and differences.
- For serving, match request mix, concurrency and arrival timing. Report valid
  completions per unit time, end-to-end P95, sample size and errors together.
  Check single-request and first-result latency. Separate queue and execution time.
- Label synthetic tests, traffic replays and live measurements. Only claim a
  production improvement from comparable live traffic using the same metric.
- Count usage tokens separately from SSE events. For [image benchmarks](docs/bench-images.md),
  check prompt adherence as well as file validity. State tradeoffs, uncertainty
  and the workload each result covers.

## Repository hygiene

- Keep weights, results, logs, profiles, archives, dumps and binaries outside the
  repo. Ignore local outputs in `.gitignore`. Reuse Cargo caches.
- Minimize fixtures. Justify assets over 1 MiB and obtain explicit review approval.
  Reserve Git LFS for essential assets.
- Keep generated dependency trees out of Git. Vendor crates only for an explicit
  offline or supply-chain requirement.
