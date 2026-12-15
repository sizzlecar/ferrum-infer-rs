# One mug in 100 settings on an RTX 5090

[中文](p-h3-product-edits.zh.md) · [Benchmark CLI](bench-images.md) · [P-H3 setup](image-generation.md#p-h3-setup)

See the [RTX 5090 results](performance-rtx5090-p-h3-20261215.md) for paired
measurements, the ComfyUI control and examples of edits that missed details.

## Reproduce the input

Use the [photograph of a plain mug](https://commons.wikimedia.org/wiki/File:PlainMug.jpg)
by Henning Makholm, released into the public domain. It shows a cream-colored
cylindrical mug with a thin dark rim and a single handle on the right.
The conversion preserves the original 1080 × 1116 dimensions. Run the
following in Bash at the repository root with FFmpeg, curl, jq and Rust.

```bash
RUN="$(mktemp -d)"
curl -fL https://upload.wikimedia.org/wikipedia/commons/2/20/PlainMug.jpg \
  -o "$RUN/PlainMug.jpg"
echo "c3ef360c9b31a9f3abb4f82c809bc60d524cb9bc75b22b1ef27bf4c80ac43255  $RUN/PlainMug.jpg" | sha256sum -c -
ffmpeg -hide_banner -loglevel error -cpuflags 0 -threads 1 \
  -i "$RUN/PlainMug.jpg" -frames:v 1 -pix_fmt rgb24 \
  -sws_flags accurate_rnd+bitexact -flags +bitexact -threads 1 "$RUN/PlainMug.png"
sha256sum "$RUN/PlainMug.png"
cargo build --locked -p ferrum-bench-core --example product_scenes
GEN="${CARGO_TARGET_DIR:-target}/debug/examples/product_scenes"
"$GEN" "$RUN/PlainMug.png" > "$RUN/photo100.json"
"$GEN" "$RUN/PlainMug.png" --count 8 > "$RUN/photo8.json"
"$GEN" "$RUN/PlainMug.png" --count 2 > "$RUN/photo2.json"
"$GEN" "$RUN/PlainMug.png" --count 1 | jq '
  .samples[0].id="warmup" |
  .samples[0].prompt="Place this mug on a white marble counter next to a lemon. Keep the mug unchanged."
' > "$RUN/photo-warm.json"
```

FFmpeg 8.0.1 on the test host produced PNG SHA-256
`38e38ee74de28f73dd9d5b97b0ef85a0082862b7216c5a7118b5ee13ec1582af`.
Encoders can differ. Reuse the same PNG and JSON files across all runs.
The [generator](../crates/ferrum-bench-core/examples/product_scenes.rs)
pairs ten locations with ten lighting conditions. A shorter dataset uses
the first N prompts in the same order. Each request uses seed 42, a single
reference, 1024 × 1024 output and the model's fixed eight steps.

## Run Ferrum

Set `MODELS` to the absolute path of the parent of the
[two model directories](image-generation.md#p-h3-setup).
The checked-in configuration uses W4A8 weights for the text encoder and DiT,
INT8 ConvRot VAE, and a BF16 expansion archive with F16 execution. MTP and both
vision reuse policies start off. The 29 GiB budget is a configuration limit.
Use a fresh output directory for each server. Record the binary digest and
update the server declaration in each command to describe the actual build.

```bash
MODELS=/absolute/path/to/models
EXAMPLES=crates/ferrum-cli/examples
jq --arg models "$MODELS/" --arg trace "$RUN/trace.jsonl" '
  walk(if type=="string" and startswith("models/") then $models + ltrimstr("models/") else . end)
  | .continuous_trace={path:$trace,maximum_bytes:134217728}
  | .prompt_expansion_diagnostics={mode:"summary"}
' "$EXAMPLES/config/p-h3-image-cuda.json" > "$RUN/config.json"
RUST_LOG=warn,ferrum_engine::image_generation::timing=debug,ferrum_server::image_generation::timing=debug,ferrum.h3.main_vision=debug \
  ferrum serve --image-config "$RUN/config.json" --host 127.0.0.1 \
  --port 28739 >"$RUN/server.log" 2>&1 &
PID=$!
```

Wait until the server is listening, then check for a healthy, idle scheduler.

```bash
curl -fsS http://127.0.0.1:28739/health | jq '.status, .images.scheduler'
```

Send one cold edit with a different prompt, then measure the warm workload.
The cold request excludes process startup. C8 means at most eight outstanding
client requests. Server batch size can change at each denoising step.

```bash
ferrum bench-images --endpoint http://127.0.0.1:28739/v1/images/edits \
  --model P-H3-Image --server-config 'Ferrum, P-H3 W4A8, RTX 5090, 29 GiB' \
  --dataset "$RUN/photo-warm.json" --output "$RUN/cold.json" \
  --concurrency 1 --repetitions 1 --initial-server-state cold-declared \
  --capture-dir "$RUN/cold-out" --maximum-capture-bytes 1610612736 \
  --resource-server-pid "$PID" --resource-sample-interval-ms 1000

ferrum bench-images --endpoint http://127.0.0.1:28739/v1/images/edits \
  --model P-H3-Image --server-config 'Ferrum, P-H3 W4A8, RTX 5090, 29 GiB' \
  --dataset "$RUN/photo100.json" --output "$RUN/hot.json" \
  --concurrency 8 --repetitions 1 --initial-server-state warm-declared \
  --capture-dir "$RUN/hot-out" --maximum-capture-bytes 1610612736 \
  --resource-server-pid "$PID" --resource-sample-interval-ms 1000

bench_status=$?
printf 'bench-images exit code %s\n' "$bench_status"
jq '{complete, capture_complete:.capture.complete,
     resource_sampling_complete:.evidence.resource_sampling_complete,
     measured:.endpoints[0].measured}' "$RUN/hot.json"
```

Check the exit code even if the JSON file exists. A run can finish all
requests and captures yet still fail because resource sampling was incomplete.

For a short control, use `photo2.json` at C1 or `photo8.json` at C8, with a
separate report and capture directory. To isolate input differences, use the
first eight saved outputs from **one** run as eight distinct inputs for both
servers. This requires successful captures of samples 0–7. Each request
still has one image. The generator rejects identical decoded pixels.

```bash
"$GEN" "$RUN"/hot-out/e0000-measured-r000000-s00000{0..7}.png \
  > "$RUN/hot-out/distinct8.json"
```

For a multi-picture request, use the [ordered mug control](bench-images.md#two-references-in-one-request).
It exercises a different path. Only stop the test server after its queue
drains. Graceful shutdown seals the trace. Allow room for the footer beyond
the 128 MiB event budget. The report join identifies the hot requests, while
the timing summary includes the cold edit and any other requests.

```bash
kill -INT "$PID"
wait "$PID"
cargo run --locked -q -p ferrum-devtools --bin image_trace -- \
  --input "$RUN/trace.jsonl" --maximum-bytes 135266304 \
  --summary --bench-report "$RUN/hot.json"
```

## Check for CUDA allocation stalls with two edits

When device allocations stall, P-H3 `run` and `serve` can warm the private CUDA pool with `backend.initial_allocation_cache_bytes`. The option is off by default. It requires native stream reuse. The example already sets `native_lane_reuse_maximum_idle_lanes` to 1. Startup initializes the compute lanes' cuBLAS handles before temporarily allocating, writing and freeing the requested bytes. Creating the first handle after warmup would trim the idle pages.

Choose a positive byte count within the tensor budget after native allowances. Each request still obtains its own permits and initializes its tensors. Idle pages can remain on the GPU or be reclaimed. Leave the option off initially if memory is tight or other processes share the card. The values below reproduce a specific 5090 experiment.

```bash
jq 'del(.continuous_trace, .prompt_expansion_diagnostics)
    | .backend.usable_memory_bytes = 26843545600
    | del(.backend.native_allocation_reuse)' "$RUN/config.json" > "$RUN/base25.json"
jq '.backend.initial_allocation_cache_bytes = 23085449216' \
  "$RUN/base25.json" > "$RUN/warm25.json"
jq '.samples = .samples[57:59]' "$RUN/photo100.json" > "$RUN/pair.json"
jq '.samples = .samples[98:100]' "$RUN/photo100.json" > "$RUN/tail.json"
jq '.samples = .samples[57:65]' "$RUN/photo100.json" > "$RUN/eight.json"
```

Start a fresh server for each configuration using the commands and port above, first with `warm25.json`, then `base25.json`. For both, set `RUST_LOG` to `warn,ferrum_engine::image_generation::p_h3::cuda=info,ferrum_engine::image_generation::timing=debug,ferrum_kernels::backend::cuda::vnext_runtime=debug`. Look for `outcome="prepared"` in the warmup arm. The server warns and skips preparation if capacity, backing memory or the private pool is unavailable. Failure to initialize or safely retire a compute lane aborts startup.

Run `photo-warm.json` once, then `pair.json` and `tail.json` in order at concurrency 2 on the warm server. Add `--resource-process-scope process` to all three client commands. Use fresh tmpfs paths for each report and capture directory. Update `--server-config` to describe each setup. Check request IDs, actual execution order, `allocation_bytes` and `driver_allocation_us`. The latter measures the host call to the CUDA allocator. Record startup, shutdown and decoded pixel hashes separately.

For the eight-edit control at 29 GiB, remove only the two trace settings from the original `config.json`. Keep native allocation reuse and add the same initial cache size only to the warmup arm. After the cold request, run `eight.json` once at concurrency 8. Keep startup and phase timing logs but disable allocation debug logging.

## Run the single-picture ComfyUI control

Start ComfyUI on loopback port 18189 in an isolated environment with the
same P-H3 archives, the built-in PH3ImageConditioning node and `--cache-ram`.
Expose both the W4A8 text encoder and the BF16 prompt upsampler under
`text_encoders`, the DiT under `diffusion_models` and the VAE under `vae`.
Set `COMFY_PID` to its process ID. Keep Ferrum's server stopped. Keep the
[protocol](../crates/ferrum-cli/examples/bench-images/comfy-ph3.json) and
[workflow](../crates/ferrum-cli/examples/bench-images/comfy-ph3-edit.json)
together. The workflow binds the image, prompt, size and seed and fixes
eight Euler steps with MTP off. Run the command first with `photo-warm.json`,
C1, `cold-declared` and new output paths, then run it as shown.

```bash
ferrum bench-images --endpoint http://127.0.0.1:18189 \
  --endpoint-protocol-config "$EXAMPLES/bench-images/comfy-ph3.json" \
  --model P-H3-Image --server-config 'ComfyUI 56f179f, P-H3 W4A8, MTP off, RTX 5090' \
  --dataset "$RUN/photo8.json" --output "$RUN/comfy.json" \
  --concurrency 8 --repetitions 1 --initial-server-state warm-declared \
  --capture-dir "$RUN/comfy-out" --maximum-capture-bytes 1610612736 \
  --resource-server-pid "$COMFY_PID" --resource-sample-interval-ms 1000
```

The upload budget is 512 MiB per benchmark invocation. Count each upload,
including repeats. Check the execution audit for the expansion, conditioning,
sampling, decoding and save nodes. Client latency includes upload, queueing,
polling and output retrieval. ComfyUI's serial worker, graph caching and
VAE execution differ from Ferrum's scheduler, placement and tiled decode.
Use the single-image control only for a service-level comparison.

## How to read the results

Count one valid image only when the client receives a complete response and
validates a PNG at the requested dimensions. Divide the count by elapsed
benchmark minutes. Report the latency distribution for successful responses
alongside all failures and timeouts. The client clock ends at body reception.
Validation and capture can slow the next dispatch. Small samples give weak
estimates of tail latency.

If the benchmark stalls, inspect
`endpoints[].captures[].result.capture_ms` before attributing the delay
to the server. The default syncs each PNG to storage. For disposable
images, [buffered capture](bench-images.md#separate-png-capture-time-from-server-latency)
skips that sync. It can lose files on a crash or miss delayed write errors.
Keep the storage medium and capture mode fixed across server comparisons.

For a single dedicated card, divide elapsed wall minutes by valid images
and multiply by 100 to estimate **reserved GPU minutes per 100 valid images**.
This includes waiting, CPU work and idle time. A device memory sample covers
the whole card and can miss short peaks. The trace measures overlapping
host intervals. Neither figure measures CUDA kernel time.

`--resource-server-pid` enables host process sampling only. To sample device
memory with the client, add `--resource-gpu-index 0` if the physical GPU index
is 0 and the NVIDIA query responds reliably. Use identical sampling in both
arms. If the query stalls, separate that diagnostic from timed runs and
report incomplete samples instead of treating missing data as zero.

Review saved images in sample order. Score the subject and scene separately.

- **Subject** requires a single complete, light-colored cylindrical mug, one
  right-hand handle and a distinct dark rim. Reject a cut-off mug, an extra
  handle, a missing rim or a substantial change of shape or color.
- **Scene** requires a visible cue specific to the requested setting, such as
  croissants for the bakery or snow-covered peaks for the mountain setting.
  A change of lighting alone does not count. This score does not certify the
  exact light direction, surface material or product dimensions.
- Count a usable edit only if both checks pass. A contact-sheet review can
  miss fine detail. It is a visual screen by one reviewer, without an
  independent human panel or a perceptual similarity model.
