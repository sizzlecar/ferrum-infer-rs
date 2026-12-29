# Image generation and editing

Ferrum supports Qwen-Image-2.1-Turbo on Linux CUDA and Apple Silicon Metal, and P-H3-Image on Linux CUDA SM89/SM120. Since v0.19.1, Qwen editing accepts up to ten ordered references; P-H3 accepts up to eight. v0.19.0 accepts only one Qwen reference. Each reference must be a static 8-bit RGB/RGBA PNG. Masks are unsupported. Editing can redraw background and details.

## Browser Playground

After starting an image server, open `/playground` on the same server (for
example, `http://127.0.0.1:8000/playground`). If the server requires an API key,
enter it in the password field and click **应用并连接**. The same button applies
an updated key or retries the connection. **清除密钥** removes the key and
reconnects without credentials. An HTTP 401 prompts for a key separately from
an unavailable image service.

The Playground sends the key in `Authorization: Bearer` for its configuration,
generation and editing requests. The key stays in the current page's memory;
it is not saved to browser storage or placed in a URL. Enter it again after
refreshing. With no configured server key, the page connects automatically.

`/health` remains public and reports image scheduling and resource limits.
An `unhealthy` response uses HTTP 503, so an HTTP health probe can detect a
stopped image service. `healthy` and `degraded` responses use HTTP 200; the JSON
body retains the status and diagnostic details.

## P-H3 setup

### Start from a local directory on RTX 5090

Keep the original P-H3 metadata and prompt upsampler together. Place the
published Comfy package next to that directory. The relevant files are shown
below, relative to `/models/`.

```text
P-H3-Image/
  modular_model_index.json
  text_encoder/config.json
  text_connector/config.json
  transformer/config.json
  vae/config.json
  scheduler/scheduler_config.json
  audio_scheduler/scheduler_config.json
  tokenizer/{tokenizer.json,tokenizer_config.json}
  prompt_upsampler/{config.json,p-h3-image_prompt_upsampler_bf16.safetensors}
  prompt_upsampler_processor/{processor_config.json,tokenizer.json,tokenizer_config.json,chat_template.jinja}
P-H3-Image-Comfy/
  text_encoders/p-h3-image_text_encoder_w4a8.safetensors
  diffusion_models/p-h3-image_w4a8.safetensors
  vae/p-h3-image_vae_int8_convrot.safetensors
```

Use the directory with `modular_model_index.json` as the argument. Ferrum
identifies the pipeline by its component declarations. You can rename this
directory. Its name becomes the default API model name. Keep the sibling
name `P-H3-Image-Comfy` and archive paths as shown. Ferrum resolves directory
symlinks before looking for this sibling. Keep pipeline metadata inside the
resolved main directory, including any symlink targets. For a Hugging Face
snapshot with links to an external blob cache, materialize those metadata
files locally. Weight archives may link to the cache.
If the directory contains declarations for multiple pipelines,
give each pipeline a separate directory or use the explicit configuration below.

```sh
ferrum doctor /models/P-H3-Image
ferrum run /models/P-H3-Image --prompt "A yellow mug on a wooden table" \
  --width 1024 --height 1024 --output mug.png
ferrum run /models/P-H3-Image --image mug.png --prompt "Change the mug to blue" \
  --width 1024 --height 1024 --output blue-mug.png
ferrum serve /models/P-H3-Image --port 8000
```

Use fresh output filenames. After `serve` starts, try the same edit in
[the Playground](#browser-playground). The preset uses the original Comfy
W4A8 text encoder and DiT, INT8 VAE and BF16 prompt upsampler with F16
execution. Leave out the Qwen-specific `--image-precision` and `--image-lora`.

`doctor` checks the declarations, required files, archive headers, quantization
metadata, CUDA and cuDNN compatibility, and memory availability. It reads the
package without generating an image. The device minimum covers native
reservations and packed DiT projections. Full tensor validation, runtime
admission and the cost of a particular output size or edit are checked later.

The directory preset uses a 12 GiB host budget. The CUDA runtime caps its
budget at the smallest of free device memory, total device memory times
`--gpu-memory-utilization` (default 0.9), 29 GiB and any lower
`--runtime-memory-budget-bytes`. Startup reports the selected budget and
batch limit. `run` handles one request. `serve` considers up to eight
compatible requests and reduces each batch to fit the actual shapes and
available capacity. Use `--max-num-seqs` to lower the ceiling. If a single
request cannot fit, free GPU memory, reduce the requested dimensions or
use a configuration tailored to the device.

### CUDA libraries

On RTX 5090, use the CUDA 12.8 runtime
and cuDNN 9.20.0.48 **for CUDA 12**. Ferrum finds the installed cuDNN through
the system library search path and checks that its CUDA major version matches
the build. For a custom installation, pass
`--image-cudnn-library /absolute/path/to/libcudnn.so.9` to a directory-based
`doctor`, `run` or `serve`. With an explicit configuration set
`backend.cudnn.library_path` instead. Explicit dependency paths retain
their declared load order.

On Ubuntu 24.04 x86_64 with a working NVIDIA driver and the NVIDIA APT
repository enabled, install the runtime packages for the 5090:

```sh
sudo apt-get install --no-install-recommends \
  cuda-cudart-12-8 libcublas-12-8 cuda-nvrtc-12-8 libnvjitlink-12-8 \
  libcudnn9-cuda-12=9.20.0.48-1
```

P-H3 and FastH3 share these libraries. For the Qwen3.5 text workload on the
same 5090, the observed NVIDIA user-space libraries came from `cuda-cudart-12-8`
and `libcublas-12-8`. On a minimal Ubuntu 24.04.5 x86_64 image, APT estimated
that adding NVRTC, nvJitLink and cuDNN for image generation would download an
additional 541 MB and use about 1.31 GB more disk space. For a local estimate,
use `apt-get --assume-no install` with the same package arguments. These figures
exclude Ferrum, model weights, GPU drivers and repository metadata.
See the [cuDNN Linux installation guide](https://docs.nvidia.com/cudnn/installation/backend/linux/) for repository setup.

### Separate archives and custom capacity

Existing SM89 deployments can keep their JSON settings. To configure other
paths or resource limits, copy the [P-H3 CUDA configuration](../crates/ferrum-cli/examples/config/p-h3-image-cuda.json)
beside your `models/` directory. Adjust `metadata_directory`, `archives` and
`prompt_expansion` as needed. Relative paths resolve from the JSON file's
directory. This example declares a fixed 29 GiB managed CUDA budget for
a 32 GB GPU. Review the host and native module allowances for your system.
Use `--image-config` without a positional model.

```sh
ferrum serve --image-config p-h3-image-cuda.json --served-model-name P-H3-Image --port 8000
ferrum run --image-config p-h3-image-cuda.json --prompt "A red teapot on a wooden table" --width 2720 --height 1536 --output teapot.png
```

Prompt expansion is enabled, MTP and reference-result reuse are off, and compatible
requests batch automatically within the configured capacity. The image sampler
retains the model's eight-step schedule. [RTX 5090 measurements](performance-rtx5090-p-h3-20261111.md)
describe the measured configuration and its limits.

### Experimental P-H3 expansion scheduling

For controlled experiments, set these fields in the enabled `prompt_expansion`
object. All three settings are optional and the defaults are unchanged.

- `cohort_selection` defaults to `at_admission`. With Auto serving,
  `before_prefill_with_late_join` can reserve one extra sequence for a
  singleton. `before_prefill_with_multi_join` keeps this singleton limit
  and lets a group of two or more reserve up to two extra sequences within
  the batch limit. In a multi-join group, shorter prompts wait for
  the longer ones to finish prefill before decoding together.
  For dense F16 expansion on CUDA, both join policies split packed
  projections by participant when any participant contributes more
  than one row. This includes mixed prefill and decode waves. When each
  participant contributes one row, the projections remain batched, even
  on the last prefill chunk. The CUDA receipt identifies this policy as
  `prompt_expansion_prefill_projections: per_participant_f16_v1`.
  Changing the batch width can change floating-point reductions and the
  expanded prompt. In CUDA F16 tests with 143-token prefill chunks,
  both join policies changed a long input's expansion when it decoded
  alongside a shorter input. With a single reserved seat, the long
  input produced 325 tokens alone and 326 after the shorter input
  joined, including EOS. The same pair matched standalone runs with
  256-token chunks. This did not generalize to other prompts. With the
  same chunk size and multi-join enabled, an edit asking for a plum glaze
  produced 314 tokens alone and 321 with three peers. The expanded text
  changed both when all four started together and when the fourth joined
  after three waves. Batch width also affected the default `at_admission`
  policy. With 256-token chunks, two long inputs each produced 326
  tokens alone and 325 in a group with two shorter inputs. The images
  differed from their standalone runs. For exact comparisons, run each input
  independently with the same configuration and check both the expanded
  prompt and decoded pixels.
  BF16 expansion and the other cohort policies keep their existing
  projection behavior.
  After the first wave, each admitted arrival prefills separately.
  Existing members pause at their current positions until the new
  prompt finishes prefill. Any remaining original prompts finish prefill
  before the group resumes decoding together. This can delay the first
  result. Both policies allow a request that ran its first wave alone
  and still has one reserved seat to pause early in decode for a peer.
  The limit is the smaller of one quarter of the prefill chunk and
  half the generation budget, rounded down. A 256-token chunk and a
  budget of at least 128 tokens allow up to 64 decode steps. A group
  with multiple members stops accepting arrivals when decoding begins.
  Groups that start together reserve context for the longest prompt and
  the full output budget. Longer arrivals stay queued. Planning may cost
  more even when no request joins. Both options
  require adaptive pipeline residency, `weight_residency` set to `adaptive`,
  and `mtp` and `vision_reuse` set to `off`. A new request must fit the
  reserved context and pass host and device admission. The worker checks
  the queue head between execution steps without adding a batching delay.
  With plan caching enabled and a batch limit above one, compatible
  candidates can reuse the first request's single-sequence admission plan.
  A group with a reserved native seat can keep that plan for a late
  arrival. Each request still needs its own inputs, execution state and
  memory reservation. An incompatible request builds its own plan. The
  metadata budget gives ordinary stage plans priority over this reuse.
- `downstream_preparation` defaults to `after_retirement`. With
  `after_member`, one completed member of an ordinary expansion group
  can start CPU preparation while another member is still generating
  tokens. GPU work waits for shared retirement. MTP, exact main vision
  reuse and synchronous diagnostic callbacks keep the original path.
- `retain_vision_plan` defaults to `false`. When enabled with plan caching,
  the pipeline keeps one compiled expansion vision plan across requests.
  Reuse requires matching visual assets, runtime, input dimensions and
  execution settings. Each request keeps its own input images, outputs,
  memory grants and execution sessions. Disabling the plan cache also
  disables this option.

During visual prompt expansion, P-H3 can release a cancelled request's
output credit before the rest of the group finishes. This applies to an
original member other than the first when P-H3 confirms that the member's
visual work has not started. The worker checks once, including cancellations
already present at group initialization. A refusal keeps the member under
the group's normal retirement rules. The remaining requests keep their
order. After an early release the group stops accepting
new members and retains its shared resources until normal retirement.

Use the same workload and binary to compare each option separately. Turn
off an experiment by restoring its previous setting.

#### Checking admission boundaries on CUDA

The ignored Rust test `cuda_h3_edit_join_at_observed_wave` drives a real
expansion cohort without HTTP. Provide `FERRUM_TEST_IMAGE_PRODUCT_CONFIG`
with effective prompt capture enabled, `FERRUM_TEST_IMAGE_REQUESTS_JSON`
with a bench-images edit dataset, `FERRUM_TEST_IMAGE_ARTIFACT_DIR` pointing
to a new directory, and `FERRUM_TEST_IMAGE_COHORT_CASES` pointing to a JSON
array of cases. Each case has zero-based `samples` in admission order.
Include one independent single-sample case per input to compare effective
prompt digests and token counts including EOS.

For example, `{"samples":[0,1,2,3],"append_after":[1,2]}` starts two
requests and tries the next two after one and two completed waves.
An integer schedules just the last request. A later admission can wait
behind the previous member's prefill before consuming its first token.
Use `expect_queued: true` for a refused final probe. Adding
`expect_decode_close: true` checks that the same group was open just
before its first decode and refused the probe immediately afterward.
The test verifies the accepted members and saves their results and
trace. Check eventual delivery of a refused request separately via HTTP.

## CUDA

The [Qwen-Image-2.1 base checkpoint](https://huggingface.co/Qwen/Qwen-Image-2.1)
uses 40 resolution-dependent denoising steps. It reads the scheduler in the
checkpoint and converts its FP32 VAE weights to BF16 on load. Use the original
checkpoint files with a BF16 `--image-config` for `ferrum run` and `ferrum serve`.
The Turbo checkpoint uses its own explicit schedule.

Use a complete local [model directory](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo), a Ferrum CUDA release matching your GPU, and cuDNN 9. The FP8 profile quantizes the text encoder and DiT; vision and VAE stay BF16.

```sh
ferrum run /path/to/Qwen-Image-2.1-Turbo --backend cuda \
  --image-precision fp8_linear_experimental_v1 \
  --prompt "A red fox in a snowy forest" --width 1024 --height 1024 --output fox.png

ferrum run /path/to/Qwen-Image-2.1-Turbo --backend cuda --image fox.png \
  --image-precision fp8_linear_experimental_v1 \
  --prompt "Make the fox blue" --width 1024 --height 1024 --output edited.png

ferrum serve /path/to/Qwen-Image-2.1-Turbo --backend cuda \
  --image-precision fp8_linear_experimental_v1 \
  --served-model-name qwen-image --port 8000
```

The directory preset supports outputs up to 2048×2048, subject to capacity checks. Serving automatically batches compatible requests; `--max-num-seqs` is an optional upper bound, not a fixed batch size. Scheduling occurs between complete batches, so large requests can delay smaller ones. `/health` exposes image scheduling and resource limits.

For generators that support continuous denoising, `serving.batching: "auto"` also considers auxiliary model initialization. When every resident request has exactly one denoising step left, it completes that step before starting another auxiliary model. Already initialized requests can still join, and pending initialization and cancellation continue to advance. The generator must declare both the auxiliary model and the remaining steps; unknown progress keeps ordinary admission. `"configured"` preserves immediate admission at step boundaries. This scheduling policy applies to `serve`; a single `run` request has no competing request to defer.

## Metal

Validated at 1024×1024 on an M4 Mac mini with 16 GiB unified memory. Uses a Q4_K_M GGUF DiT, FP8 text encoder and BF16 vision/VAE.

1. Copy [the Metal configuration](../crates/ferrum-cli/examples/config/qwen-image-2.1-turbo-metal.json) to `image-metal.json` beside your `models/` directory.
2. Put the original model's text encoder, VAE and metadata in `models/Qwen-Image-2.1-Turbo/`. The original BF16 DiT weights are not needed.
3. Put [the Q4_K_M DiT](https://huggingface.co/m9ter1a/Qwen-Image-2.1-Turbo-GGUF/blob/a94df596a422bc8dfe406655154c0364f79ba042/qwen-image-2.1-turbo-Q4_K_M.gguf) in `models/Qwen-Image-2.1-Turbo-GGUF/`. Alternatively, edit the JSON paths; relative paths resolve from the configuration directory.

```sh
ferrum run --image-config image-metal.json \
  --prompt "A red ceramic mug on a white table" --width 1024 --height 1024 --output mug.png

ferrum run --image-config image-metal.json --image mug.png \
  --prompt "Make the mug blue" --width 1024 --height 1024 --output edited.png

ferrum serve --image-config image-metal.json --host 127.0.0.1 --port 8000
```

The API model name is `qwen-image-turbo-metal`. Set precision in the JSON; do not combine `--image-config` with a positional model or `--image-precision`.

<details>
<summary>If the model snapshot omits transformer/config.json</summary>

Save this Qwen-Image-2.1-Turbo architecture as `models/Qwen-Image-2.1-Turbo/transformer/config.json`. Keep an existing matching file.

```json
{
  "_class_name": "QwenImage21Transformer2DModel",
  "_diffusers_version": "0.41.0.dev0",
  "attention_head_dim": 128, "axes_dims_rope": [16, 56, 56],
  "causal_condition": true, "context_in_dim": 4096, "eps": 0.000001,
  "in_channels": 64, "mlp_ratio": 3, "num_attention_heads": 32,
  "num_layers": 32, "out_channels": 64, "patch_size": 1
}
```

</details>

## HTTP API

`POST /v1/images/generations` accepts a JSON text prompt. `POST /v1/images/edits` accepts multipart PNG inputs. Both support `n=1` and return PNG in `b64_json`.

```sh
curl http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image","prompt":"A red fox in a snowy forest","size":"1024x1024"}'

curl http://127.0.0.1:8000/v1/images/edits \
  -F model=qwen-image -F image=@fox.png \
  -F 'prompt=Make the fox blue' -F size=1024x1024
```

For Metal, replace `qwen-image` with `qwen-image-turbo-metal`.

Since v0.19.1, Qwen accepts up to ten images in one edit, with the same
reference order in `run` and `serve`. Repeat multipart `image[]` fields (`image`
is also accepted), or repeat CLI `--image`; refer to image 1, image 2, and so on
in the prompt. These Qwen multi-reference examples require v0.19.1 or newer:

```sh
curl http://127.0.0.1:8000/v1/images/edits \
  -F model=qwen-image \
  -F 'image[]=@person.png' -F 'image[]=@pose.png' \
  -F 'prompt=Keep the person, face and clothing from image 1. Use the pose from image 2.' \
  -F size=1024x1024

ferrum run /path/to/Qwen-Image-2.1-Turbo --backend cuda \
  --image-precision fp8_linear_experimental_v1 \
  --image person.png --image pose.png \
  --prompt 'Keep the person from image 1 and adopt the pose from image 2.' \
  --width 1024 --height 1024 --output edited.png
```

P-H3 accepts up to eight ordered input images per edit. The first is Picture 1,
the image being edited; subsequent inputs are Picture 2 through Picture 8.
Repeat `image[]` in the OpenAI-compatible multipart request (`image` is also
accepted). State each image's purpose in the prompt, for example:

```sh
curl http://127.0.0.1:8000/v1/images/edits \
  -F model=P-H3-Image \
  -F 'image[]=@person.png' -F 'image[]=@pose.png' \
  -F 'prompt=Keep the face, hair and clothing of the person in Picture 1. Change their body pose to match Picture 2.' \
  -F size=1536x1024

ferrum run /models/P-H3-Image \
  --image person.png --image pose.png \
  --prompt 'Keep the person from Picture 1 and adopt the pose from Picture 2.' \
  --width 1536 --height 1024 --output edited.png
```

The `/health` image capabilities report `maximum_reference_images` separately
from the concurrent edit request capacity; use the running server's declaration
when choosing how many images to send. Each file must be a static RGB/RGBA8 PNG within the encoded image
limit; all input backings, decoded pixels and visual outputs must also fit the
configured Host and device budgets. Multiple images increase those requirements.
Masks remain unsupported.

For P-H3 edits with repeated PNGs, set the top-level JSON option
`"main_vision_reuse": "exact_image_within_request"` for either `run` or `serve`.
For example, `--image a.png --image b.png --image a.png` runs the main visual
encoder twice and preserves all three Picture positions. A match requires
identical original PNG bytes, preprocessed pixels and visual configuration.
Each Picture still gets its own VAE and noise processing. The readbacks expire
after conditioning the request. Prompt expansion can be enabled or disabled.
Use `RUST_LOG=ferrum.h3.main_vision=debug` to inspect `pictures`,
`vision_executions` and `reused_pictures` for multi-picture edits.
The default `"off"` runs every Picture independently. The separate
`"exact_image_within_cohort"` policy applies to single-image edits in a
prompt-expansion cohort.

With P-H3 prompt expansion enabled, both `run` and `serve` accept complete edit
descriptions as well as structured briefs. Conditioning preserves briefs and
explicit Picture instructions; ordinary descriptions receive the model's
`Edit <Picture 1>. ` prefix. Missing EOS, truncated or cancelled generation,
malformed thinking delimiters and capacity violations still fail the request.

## P-H3 causal precision and bounded weight uploads

`backend.f32_attention_policy` selects the shared F32 attention route for prompt
vision, reference-image vision and the VAE decoder in both `run` and `serve`.
Its default `auto` uses the declared fused capability when compiled with
`cuda-cutlass-fused-f32-attention` and its locked native artifact; otherwise it
keeps the original sequential F32 profiles. `sequential` explicitly selects
the original profiles, while `cutlass_fused` requires the native capability.

The fused profiles retain F32 inputs and outputs and use CUTLASS FastF32 tensor
operations with a different softmax reduction. They do not promise bitwise
equivalence to the sequential implementation. Full bidirectional, all-valid
MHA with head dimensions 64 or 72 uses the fused kernel; other supported shapes
and masks use the declared strict-kernel fallback. The native module has a
separate 64 MiB allowance charged inside the existing device ceiling, with no
global payload workspace. This route is independent of the DiT
`backend.attention_policy`. A native-kernel qualification alone does not establish
image quality or end-to-end latency and throughput.

Both `run --image-config` and `serve --image-config` use the same P-H3
configuration. The optional `backend.prompt_expansion_causal.precision` selects
`f16` (the existing default) or `bf16` for the prompt upsampler's dense
weights, activations, convolution history and KV; DeltaNet recurrent state and
small decay/normalization parameters stay F32. BF16 is a separate model schema
and native operation profile, available for dense Qwen3.5 safetensors on CUDA
SM80 or newer. It requires `prompt_expansion.mtp: "off"`; ordinary single-token
`decode_replay` uses the same explicit graph-count and per-stream memory limits
as F16.
This selection does not change the H3 W4A8 denoiser/text encoder or INT8 VAE.

With `prompt_expansion.source_backing: "bounded_streaming"`, original BF16
weight ranges copy directly into the existing bounded Host slot. F16 execution
continues to convert those ranges. Affine normalization parameters retain their
explicit conversion recipe. This policy does not cache completed weights or
reference-image results across requests.

An optional `backend.pinned_weight_upload` object declares
`maximum_allocation_bytes` and `maximum_registered_bytes`, both positive
physical byte counts including Host alignment padding. For a 64 MiB streaming
slot on a host with 4 KiB pages, the following allowance includes that padding:

```json
"pinned_weight_upload": {
  "maximum_allocation_bytes": 67112960,
  "maximum_registered_bytes": 268435456
}
```

CUDA registers eligible managed static-weight allocations in place; registration
survives slot reuse and retires before the original allocation. The total must
cover concurrently retained eligible owners, including fallback components.
Owners above the declared allocation limit and immutable archive mappings keep
their ordinary upload path. Eligible registration or capacity failures are
errors. Omission retains ordinary uploads. The original Host limits still apply,
with native page alignment accounted before allocation. These settings do not
by themselves establish output quality, latency or concurrency performance.

## CUDA LoRA

`run` and `serve` support one ordinary DiT adapter with a fixed strength at startup. A PEFT directory needs `adapter_config.json` and `adapter_model.safetensors`:

```sh
ferrum serve /path/to/Qwen-Image-2.1-Turbo --backend cuda \
  --image-precision fp8_linear_experimental_v1 \
  --image-lora /path/to/peft-directory --image-lora-strength 0.8 \
  --served-model-name qwen-style --port 8000
```

For a single Diffusers A/B `.safetensors` file, set `--image-lora` to that file and declare `--image-lora-base-model Qwen/Qwen-Image-2.1`. Single files use unit scaling unless `--image-lora-alpha` supplies alpha (applied as alpha/r); PEFT reads rank and alpha from its configuration. The base-model flag can fill missing metadata but cannot override a conflicting declaration.

Per-request switching, multiple adapters, Metal/GGUF LoRA and special distillation schedules are unsupported. Turbo keeps its eight-step schedule; adapter compatibility does not establish image quality. Explicit image JSON uses a top-level `lora` object with `source` and `strength`, and must budget the adapter and composed weights in its Host limits.
