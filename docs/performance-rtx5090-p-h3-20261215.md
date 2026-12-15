# RTX 5090 product edits with P-H3, December 15, 2026

[中文](performance-rtx5090-p-h3-20261215.zh.md) · [Reproduce the workload](p-h3-product-edits.md)

In two paired tests with the same mug and 100 scene prompts, every run
returned **100 valid PNGs**. The candidate took **53.7% longer** than
v0.22.0 in the first pair and **27.3% longer** when run first in the
second pair. HTTP P95 also rose in both pairs. The traces show long
stalls on both versions. Their cause remains unresolved.

The measured gain came from avoiding per-image storage sync on this WSL
disk. Request-local reuse saved one encoder call on a repeated input.
Both options remain off by default.

## First pair of 100 edits, baseline first

| Server | Valid / errors / timeouts | Valid images/min | Card minutes per 100 valid | P50 / P95 / P99 seconds |
| --- | --- | ---: | ---: | --- |
| v0.22.0 source | 100 / 0 / 0 | 5.71 | 17.50 | 76.40 / 102.68 / 104.64 |
| Candidate source | 100 / 0 / 0 | 3.72 | 26.90 | 77.52 / 499.74 / 504.09 |

The client sent up to eight requests at a time. Each requested one
1024 × 1024 image, seed 42 and eight denoising steps. Both vision reuse
policies were off. The endpoint, input bytes, prompts, client, 29 GiB
server budget and sampling options matched. We used one repetition,
baseline first. The 100-sample JSON file had SHA-256
`0ce9daa68b433a7825d9cdabeb7ef2818630d459177d49d6c96d9844d0a47a54`.

The [reproduction guide](p-h3-product-edits.md#run-ferrum) shows how to
generate the requests. Keep the final JSON report on disk. To isolate the
storage problem described below, use a fresh tmpfs directory for the
measured PNGs in **both** runs. Allow at least 401 MiB per set with these
outputs, plus headroom. The default per-file sync policy was unchanged.

```bash
RAM="$(mktemp -d /dev/shm/ferrum-photo.XXXXXXXX)"
ferrum bench-images --endpoint http://127.0.0.1:28739/v1/images/edits \
  --model P-H3-Image --server-config 'P-H3 W4A8, RTX 5090, 29 GiB' \
  --dataset "$RUN/photo100.json" --output "$RUN/ram100.json" \
  --concurrency 8 --repetitions 1 --initial-server-state warm-declared \
  --capture-dir "$RAM/outputs" --maximum-capture-bytes 1610612736 \
  --resource-server-pid "$PID" --resource-sample-interval-ms 1000
```

Both runs used the same short controls before this test. Only the baseline
also ran a full 100 edits with disk capture before the distinct-image
control. The baseline therefore had more warmup. Report writing and any
later copy from tmpfs were outside the measured interval. Card minutes are
dedicated wall minutes, including idle time. Client P50/P95/P99 end when
the HTTP response body arrives. They exclude subsequent PNG validation
and capture. Both sets contained 100 distinct pixel hashes. **97 of 100**
matched their counterpart exactly after RGBA8 decoding. The last three
differed. Even the baseline matched only 94 of its own 100 outputs across
the disk and tmpfs runs. A fixed seed alone did not guarantee identical
pixels under continuous batching.

Both tmpfs runs saved every PNG in under 5 ms. During the candidate run
we observed a 422 s gap in the service log after a text refiner capacity
check. The WSL execution thread was waiting in `dxgvmb_send_sync_msg`
when sampled. Eight overlapping requests took 497–527 s each. A separate
144 s gap between two denoiser capacity records affected requests 025–032.
The table includes both gaps. They do not measure operator compute time.

**Both tmpfs benchmark commands returned a failure after saving the reports.**
All HTTP requests, decodes and captures completed. Two baseline and one
candidate process-tree probes failed with `ENOENT`. The largest observed RSS
values were 39.79 and 39.69 GiB, respectively. Both series are incomplete.
Check `evidence.resource_sampling_complete` alongside `complete` and
`capture.complete`. Both `evidence.peak_host_memory_bytes` values are
`null`. The diagnostic maxima above come from
`endpoints[0].repetitions[0].resources.host.observed_peak_bytes`.
When joining these traces, use `--bench-report "$RUN/ram100.json"`.

The sampler collected 1,049/1,051 and 1,615/1,616 process-tree observations.
A short-lived thread can exit while the sampler traverses the tree. The OS
error did not identify the path. If only the server's own RSS matters, add
`--resource-process-scope process` on both sides, using the server's actual
PID. This avoids traversing transient children and excludes their memory.
Keep that series separate from process-tree results.

### Measurement conditions

We ran the two Ferrum servers sequentially on one RTX 5090 (SM120) on
Windows 11, driver 610.88, under WSL 2. The card also drove a display.
Other inference services were paused. We used the
[model revisions](performance-rtx5090-p-h3-20261111.md) for
PrunaAI/P-H3-Image (`7f98acef503cf2bcfba821a78cb1cf1a9928b2df`) and
PrunaAI/P-H3-Image-Comfy (`44a0fb73f299da1bb715bdb5ff59ce3fd3c6f543`).

Build both commits with Rust 1.91, CUDA 12.8.1, cuDNN 9 for CUDA 12, NCCL
2.26.2, `CUDA_COMPUTE_CAP=120` and the same SM120 operator set. The SHA-256
of the file named by `FERRUM_NATIVE_OPERATOR_SET_LOCK` was
`fdb65253d0023bea3629f4eadde1d2eff4511781941b5a8c8c672d41a3d67a05`.

```bash
cargo build --locked --profile cuda-correctness -p ferrum-cli --bin ferrum --features cuda,cuda-production,cuda-cutlass-fp8,cuda-cutlass-fused-f32-attention,cuda-cutlass-int8-fused-output,cuda-fast-h3
```

| Role | Source commit | Binary SHA-256 |
| --- | --- | --- |
| Baseline server | `e3a50bb2b7b485511b23bcf572c3905f7a5862db` | `9eb1c5c5b6cfc640995bd171958163bc5dae5afc085e5fff4f66a62c576dbc33` |
| Candidate server and shared client | `03dbfadd5f41e6cee5ccd754a7c6742e39bb3614` | `d054141989f7ffcc88f520a453683270f10b099ee5e2950a218394244fb4d430` |

Both builds still reported 0.22.0. The comparison uses source builds before
the version bump. Distribution builds use different compiler settings.
Use separate output paths and keep each server running through its sequence.
Start with the cold edit, two C1 edits and eight C8 edits. The baseline then
ran the 100 C8 disk captures. On both servers run eight distinct references
at C8, the three ordered multi-reference controls at C1, then eight and
finally 100 C8 edits on tmpfs. For the distinct references both servers
used the first eight PNGs from the baseline disk run. HTTP percentiles use
linear interpolation at sorted position `q × (n − 1)` among successful responses.

We sampled the server process tree every second. Separate whole-card
readings every two seconds covered startup, the cold request and the first
C1 and C8 controls. Driver queries sometimes stalled, so we stopped polling
before the remaining tests. The observed maxima were 24,859 MiB for the
baseline and 24,970 MiB for the candidate. The card readings cannot
establish the peak of the long runs.

| Candidate workload | Valid | Wall seconds | HTTP P50 / P95 / P99 in seconds |
| --- | ---: | ---: | --- |
| Cold, different prompt | 1/1 | 42.99 | 42.97 / 42.97 / 42.97 |
| Warm C1 | 2/2 | 45.55 | 22.76 / 23.08 / 23.10 |
| Warm C8 | 8/8 | 152.97 | 134.95 / 152.07 / 152.73 |
| Warm C8, distinct inputs | 8/8 | 269.15 | 61.11 / 268.33 / 268.97 |
| Warm C1, two or three pictures per request | 3/3 | 99.24 | 30.69 / 37.87 / 38.51 |
| Warm C8, first eight again, PNGs on tmpfs | 8/8 | 79.04 | 61.50 / 78.07 / 78.84 |

All six short controls completed without request errors or timeouts. The
eight original, eight distinct and three ordered edits each matched their
respective baseline pixels. In the distinct-image control a 192 s gap in
the candidate log overlapped the two slowest responses. Tail estimates
from so few images depend heavily on individual stalls.

### Where the 44 minutes went

The baseline completed the 100 edits in 2,634.15 seconds with PNG capture
on the WSL disk. All 100 responses were HTTP 200 with distinct decoded
1024 × 1024 pixel hashes. This works out to 2.28 valid images per minute,
or 43.90 dedicated card minutes per 100 valid images. The process-tree RSS
sample reached 39.60 GiB, including file-backed pages. The card sample in
the preceding short controls reached 24,859 MiB.

The client held a slot until each PNG finished saving. Of the 100 saves,
66 took longer than a second. Median save time was 122.60 s and the
longest was 179.75 s. These times overlap. In the eight-distinct-input
control, the first sample received the full response in 80.38 s and spent
another 125.34 s saving it. The eight requests were dispatched within one
millisecond of one another. The round lasted 205.73 s even though every HTTP
response finished within 81 s. A server timing trace alone misses this wait.

The WSL guest reported periods of high I/O pressure. The host connection
also dropped intermittently. This observation identifies a delay at the
client. It does not establish which driver or storage layer caused it.

| Baseline workload | Valid | Wall seconds | HTTP P50 / P95 / P99 in seconds |
| --- | ---: | ---: | --- |
| Cold, different prompt | 1/1 | 45.25 | 45.23 / 45.23 / 45.23 |
| Warm C1 | 2/2 | 45.64 | 22.80 / 23.35 / 23.40 |
| Warm C8 | 8/8 | 117.57 | 99.95 / 116.53 / 117.34 |
| Warm C8, 100 settings | 100/100 | 2634.15 | 77.65 / 304.60 / 336.91 |
| Warm C8, distinct inputs | 8/8 | 205.73 | 60.00 / 78.30 / 79.97 |
| Warm C1, two or three pictures per request | 3/3 | 147.09 | 30.75 / 38.04 / 38.69 |
| Warm C8, first eight again, PNGs on tmpfs | 8/8 | 80.03 | 62.66 / 79.17 / 79.86 |

One run per row, in table order. No request errors or timeouts. The
per-request timeout was 1,800 s. With the output directory on tmpfs, the
longest of eight saves took 1.31 ms. The server had also warmed up further,
so the difference in total elapsed time cannot be attributed to storage alone.

### Visual check

The source depicts a mug with a narrow dark line around the rim. The visual
review of the WSL disk run used five sheets of 20 images, with larger crops
for ambiguous rims. The reviewer could identify the requested location
cue in all 100 images. In 9 outputs the dark edge was missing or too faint
to confirm (011, 041, 042, 051, 052, 069, 074, 078 and 091). Four more
had a visibly thicker rolled edge (028, 056, 073 and 096). This leaves
91/100 with a recognizable subject and scene under the dark-rim criterion,
or 87/100 if the narrow line itself must be preserved. These are visual
judgments by one AI reviewer and do not certify commercial suitability.

For the separate ordered-input control, the baseline produced yellow–blue,
blue–yellow and yellow–blue–yellow mugs from the corresponding inputs.
The surface still showed wood grain instead of the requested white shelf.
The ordering check therefore passed while the full scene instruction did
not. A successful HTTP response alone does not measure either property.

## Second pair of 100 edits, candidate first

Start each server in a fresh process on the same machine. Keep the
v0.22.0 baseline above. Use the later `ad71ca4b1` build described below
for the candidate server and both client runs. Send just one cold edit
with `photo-warm.json` at C1 before the timed C8 round. Use the
`ram100.json` command above with fresh output paths and add
`--resource-process-scope process` to both commands. Sample only the
server's RSS every second, with GPU polling off. The candidate build,
client, warmup and sampling scope changed between pairs, so compare
within each pair.

| Server | Round minutes | Valid images/min | HTTP P50 / P95 / P99 seconds | Peak sampled RSS (GiB) | RSS samples |
| --- | ---: | ---: | --- | ---: | ---: |
| Candidate source | 42.40 | 2.36 | 101.12 / 755.25 / 781.75 | 39.53 | 2,546/2,546 |
| v0.22.0 source | 33.30 | 3.00 | 100.14 / 642.50 / 668.10 | 39.56 | 2,574/2,574 |

Both 100-image runs exited successfully with zero errors or timeouts.
Only sample 098 differed after RGBA8 decoding. The table uses
`endpoints[0].measured.elapsed_seconds`. The baseline sampler ran for
2,572.07 s, extending 573.82 s beyond the 1,998.25 s request round.
We excluded this unexplained wait from the round time.

Each trace matched all 100 measured requests. For sample 059, the host
interval for text refinement lasted 675.77 s on the candidate and
410.72 s on the baseline. We observed a WSL execution thread waiting in
`dxgvmb_send_sync_msg` on both builds. These runs lack per-call driver
timings, so the traces cannot attribute those intervals to a particular
allocation or GPU operation.

## Warming the private CUDA pool

The [short control](p-h3-product-edits.md#check-for-cuda-allocation-stalls-with-two-edits) used the same 5090, models, inputs and client (`263d336a…`). Both runs used one diagnostic binary with SHA-256 `b6f27e3f26f8ae433be4a8c5e9307448acfe289bdb9d88fe0fb61462f988fd82`. Both used a 25 GiB budget, native allocation reuse off and one idle native lane. We started a fresh process per arm, first with 21.5 GiB startup preparation on, then off. This was the only configuration difference. Each process handled one separate cold edit followed by two concurrent pairs, once each.

| Wall seconds | Off | On |
| --- | ---: | ---: |
| Process start to cold benchmark launch | 26.02 | 27.61 |
| Cold edit | 43.85 | 26.51 |
| 058 and 059 | 53.29 | 31.97 |
| 099 and 100 | 32.46 | 32.34 |
| Process start to final benchmark return | 155.88 | 118.72 |
| Final benchmark return to process exit | 38.16 | 64.21 |

Both servers admitted 059 before 058. All 178 private pool requests for this pair matched in size and order. Total host time inside the CUDA allocation calls fell from 20.007 seconds to 639 microseconds. One request for 1,060,536,832 bytes took 13.877 seconds with preparation off and 24 microseconds with it on. The final pair took about the same time in both arms with opposite admission orders. All five requests per arm succeeded with matching decoded pixels. Server RSS sampling completed. GPU peaks were unmeasured.

Shutdown offset part of the gain. Including exit, the two runs took 194.04 and 182.93 seconds respectively. Preparing compute lanes first prevents the first cuBLAS handle creation from trimming the newly warmed pages. An earlier pool-only experiment still saw a roughly 19-second allocation stall. The diagnostic binary also measured host enqueue times. The later implementation removed this instrumentation and tightened capacity and retirement checks. The 100-edit experiments lacked per-allocation timings, so this result cannot establish that the multi-minute stalls are resolved.

### Keeping the 29 GiB budget and 4 GiB native allocation reuse

Each run used the same client, one cold edit and eight concurrent requests for 058–065. We disabled continuous tracing and sampled the server process RSS. We ran the second-pair candidate, v0.22.0 and the warmup build in that order. The first two had additional host monitoring. The last run omitted GPU polling. The warmup build used source tree `81bf03b3451e87ecc1a86acb3de620e616098f2e` and binary SHA-256 `58b643d266a94bca6494dc4ac5b9917514f0e87deca686580c766f536d143e82`.

| Server | Cold edit (s) | Eight edits (s) | HTTP P50 / P95 (s) | Final return to exit (s) | Process lifetime (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| v0.22.0 | 49.05 | 176.86 | 110.34 / 176.12 | 49.39 | 301.55 |
| Second-pair candidate | 45.08 | 144.77 | 126.53 / 144.08 | 76.78 | 298.02 |
| Warmup build | 44.10 | 130.19 | 112.35 / 129.34 | 97.87 | 300.79 |

All nine decoded images matched by sample across all three runs, with zero errors or timeouts. Process lifetime includes startup, the cold request, eight warm edits and shutdown. The warmup build still showed a roughly 20-second decoder log gap. During shutdown we observed a CUDA thread waiting in `dxgvmb_send_sync_msg`. The warm batch finished sooner, but process lifetimes were similar and P50 remained above v0.22.0. One run per build cannot establish a sustained throughput or tail latency improvement. Startup preparation stays off by default.

## Save temporary review images without syncing each file

A separate paired diagnostic held the warm candidate server, first eight
prompts, C8 concurrency and WSL disk fixed. We rebuilt the client at
`ad71ca4b13b15fc9ec6dd52ddf52f5d0e8b848cf` with the same build command
(binary SHA-256 `263d336aac442669c331afaf7b1f822e09c4aa4cca1b0694a3f1ef279202a2be`).
The merged commit `9ade4646a0ba8942fc7b399bc1168476e43a4e14`
has the same source tree as this client build.
Use the short C8 command with a new disk capture directory for each run.
Place the report on tmpfs. Pass `--capture-durability buffered` first and
`--capture-durability sync-all` second. The two runs used one repetition
each, with no failures or timeouts. All eight decoded images matched by
pixel hash.

| Capture policy | HTTP P50 / P95 / P99 seconds | Median / max PNG save seconds | Round seconds | Valid images/min |
| --- | --- | --- | ---: | ---: |
| Buffered | 65.43 / 82.81 / 83.71 | 0.0016 / 0.0031 | 83.95 | 5.72 |
| Sync each file (default) | 62.13 / 79.02 / 79.79 | 111.17 / 131.76 | 179.29 | 2.68 |

In this pair the buffered client finished the round sooner, even though the
median HTTP request took longer. The improvement was in client-side capture.
The result depends on storage and load. We did not alternate the order or
establish a typical speed ratio. Buffered capture gives up the per-file
storage sync. A crash can lose images and delayed write errors may go
undetected. The final JSON report is synced in both modes.

## What the trace explains

Both traces from the first pair sealed without drops. The analyzer joined
all 100 benchmark attempts in each run. Its timing summary includes the entire
service lifetime. The baseline served 230 requests and recorded 281,432
events. The candidate served 146, including the two eight-image capture
tests, and recorded 179,193 events. Because the populations differ, the
following candidate timings describe where to investigate. The trace
tool takes the sample at one-based rank `ceil(q × n)` after sorting.

| Candidate host interval | Count | P50 / P95 seconds | Maximum seconds |
| --- | ---: | --- | ---: |
| Total queue time per request | 146 | 9.664 / 36.030 | 462.214 |
| Prompt expansion per participant | 146 | 22.076 / 65.584 | 65.584 |
| Expansion vision | 146 | 0.738 / 1.033 | 2.196 |
| Main vision | 146 | 0.218 / 0.759 | 1.035 |
| Text encoder | 146 | 0.581 / 1.151 | 3.365 |
| Projection | 146 | 0.078 / 0.143 | 0.181 |
| Refiner | 173 | 0.195 / 0.232 | 422.406 |
| Denoising step | 800 | 0.517 / 0.869 | 143.812 |
| VAE decode | 146 | 0.745 / 0.873 | 20.262 |

The two longest compute-stage intervals align with the two gaps above.
Queue time can overlap another request's work. Expansion vision is nested
inside expansion. Of 800 denoising steps, 368 were shared. Adding these
rows would double count time. The trace measures host intervals and does
not establish how long the GPU was busy.

A preliminary v0.22.0 experiment used eight different prompts with the
same generated yellow mug. Setting both `prompt_expansion.vision_reuse`
and `main_vision_reuse` to `exact_image_within_cohort` recorded seven hits
in each path. Both runs returned eight PNGs. Their broad scenes looked
similar, but no pair matched pixel for pixel. Launch order was off
(122.57 s), then on (154.48 s). A GPU query timed out and resource
sampling failed in the first arm. We disabled GPU polling in the second
arm, and the batch composition also changed. These timings cannot isolate
the effect of reuse. The defaults stayed off. Neither this test nor the
100 single-picture edits involved a cache across batches.

## What changes when the same picture appears twice?

Run the [ordered mug control](bench-images.md#two-references-in-one-request)
at C1 with one repetition. The synthetic inputs differ from the photograph
above. Leave `prompt_expansion.vision_reuse` off. Set `main_vision_reuse`
to `off` and then `exact_image_within_request` on separate servers. Enable
`ferrum.h3.main_vision=debug` in the guide's log settings. For each edit
compare `pictures`, `vision_executions` and `reused_pictures` in the server log.

Place `mug-order.json`, `mug.png` and `blue.png` together in `$RUN`.
Use the command above for port 28739 with new output paths and
`--dataset "$RUN/mug-order.json" --concurrency 1 --warmup-repetitions 0 --repetitions 1 --maximum-reference-images-per-request 8`.

| Input order | Main encoder calls, off → on | HTTP seconds, off → on |
| --- | ---: | ---: |
| Yellow, blue | 2 → 2 | 30.69 → 31.04 |
| Blue, yellow | 2 → 2 | 29.83 → 29.95 |
| Yellow, blue, yellow | 3 → 2 | 38.67 → 38.51 |

The repeated picture skipped one main encoder pass. It retained its own
position, VAE processing and noise. All three decoded outputs matched
pixel for pixel across both settings and the baseline. None failed or
timed out. Reuse ends with the request. A sequence of 100 separate
single-picture edits cannot benefit from this option.

The off result comes from the first candidate's warm controls. The on
result used the later `ad71ca4b1` build for both server and client, a fresh
server with one warmup edit and buffered PNG capture. The rounds took
99.24 and 99.53 seconds. These observations verify the saved encoder call.
The different warmup histories, clients and capture policies prevent a
controlled estimate of speedup.

After stopping the test server, the same build also completed the third
edit with `ferrum run`. The first CLI attempt removed tracing but kept trace
diagnostics and failed configuration validation. Remove both together.
The log showed two encoder calls for three pictures. The CLI and HTTP PNGs
matched byte for byte (SHA-256
`51fb072e9bd85452341f7303f0c19ddbf892e6f92bbe3f0fdb246a1341f8096c`).

```bash
jq 'del(.continuous_trace, .prompt_expansion_diagnostics)
    | .main_vision_reuse="exact_image_within_request"' \
  "$RUN/config.json" > "$RUN/direct.json"
RUST_LOG=warn,ferrum.h3.main_vision=debug \
  ferrum run --image-config "$RUN/direct.json" \
  --prompt "$(jq -r '.samples[2].prompt' "$RUN/mug-order.json")" \
  --image "$RUN/mug.png" --image "$RUN/blue.png" --image "$RUN/mug.png" \
  --width 1024 --height 1024 --seed 42 --output "$RUN/repeated-cli.png"
```

## Same-machine comparison with ComfyUI

All three servers returned 11 valid 1024 × 1024 PNGs each, with zero
errors and timeouts. The dataset file digests matched across servers for
all three workloads. The five required nodes ran in every ComfyUI request.
Each column represents one run in a fixed sequence on a single card.

| Workload | Ferrum v0.22.0 seconds | Ferrum candidate seconds | ComfyUI seconds | ComfyUI P50 / P95 / P99 seconds |
| --- | ---: | ---: | ---: | --- |
| Cold edit | 45.25 | 42.99 | 81.39 | 81.37 / 81.37 / 81.37 |
| Warm C1, two edits | 45.64 | 45.55 | 87.27 | 43.62 / 43.99 / 44.03 |
| Warm C8, eight edits | 117.57 | 152.97 | 341.52 | 181.15 / 324.83 / 338.17 |

The C8 rates were 4.08, 3.14 and 1.41 valid images per minute, respectively.
ComfyUI process-tree RSS reached 42.29 GiB across these controls. The C8
PNGs were 1.19–1.49 MB on ComfyUI and 4.20 MB on Ferrum (decimal MB).
These timings include protocol and storage differences. They do not isolate
model execution. There was no 100-image or multi-reference ComfyUI run.

None of the eight pairs matched pixel for pixel. Both sets showed the
bakery croissants, open book, snowy peaks and other requested cues, but
the composition differed. For example, in sample 008 ComfyUI placed the
mug directly on cobblestones. Ferrum put it on a café table. The small
sample and differences in execution preclude a general quality ranking.

### Reproduce the ComfyUI control

We used ComfyUI 0.44.0 (`56f179f6c50dad0c4c860ae4da427415c8e86415`),
Python 3.12.15 and PyTorch 2.14.1+cu130 on the same GPU. Stop the Ferrum
test server. In an isolated environment, point `COMFY` at the ComfyUI
checkout and expose the same four archives as in the
[single-image guide](p-h3-product-edits.md#run-the-single-picture-comfyui-control).
The workflow uses W4A8 text encoder and DiT weights, an INT8 ConvRot VAE,
a BF16 prompt upsampler archive, a 2,048-token expansion limit, MTP off
and eight Euler steps.

```bash
CONTROL="$(mktemp -d "${RUN:?}/comfy.XXXXXXXX")" || exit 1
mkdir "$CONTROL"/{input,output,user,temp} || exit 1
LD_LIBRARY_PATH=/usr/lib/wsl/lib python -B "$COMFY/main.py" \
  --listen 127.0.0.1 --port 18189 \
  --offline --disable-auto-launch --disable-all-custom-nodes --cache-ram \
  --input-directory "$CONTROL/input" --output-directory "$CONTROL/output" \
  --user-directory "$CONTROL/user" --temp-directory "$CONTROL/temp" &
COMFY_PID=$!
```

Once `http://127.0.0.1:18189/queue` shows no pending or running jobs,
use the guide's ComfyUI command and the shared client above. Run each
dataset once on the same process, in order. Start with `photo-warm.json`
at C1 (`cold-declared`), then `photo2.json` at C1 and `photo8.json` at C8
(both `warm-declared`). Use a fresh WSL disk directory for each set of
PNGs with the default sync policy. Write each JSON report to a separate
file on tmpfs. Sample the process tree every second. Whole-card polling
was off for ComfyUI.

Check `endpoints[0].protocol.edit_workflow_sha256` against
`987c4562c85df3e9ebc8dc57e96d7acb95bebe928519cb26a2b8939a8b7fccef`.
Each `endpoints[0].protocol_requests[].execution_audit.complete` must be
true. The WebSocket audit requires expansion (23), conditioning (30),
sampling (11), decoding (12) and saving (13) to run even with graph caching.

Compare with the **first disk-backed Ferrum controls**. ComfyUI processes
queued jobs serially, even at C8. Its client timer includes the WebSocket
handshake, upload, queue wait, history polling at 100 ms intervals and PNG
download. Ferrum uses one multipart POST and returns JSON. Audit work after
download and local captures can still hold client slots. Scheduling, VAE
decoding, caching and runtime precision may differ. This comparison covers
single-reference service latency and throughput only.
