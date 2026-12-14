# Wan Animate-2 on an RTX 5090

Animate a character from a JPEG, PNG or WebP reference image, a driving video and a text prompt. Ferrum runs the distilled Animate-2 DiT, UMT5, CLIP Vision and Wan2.1 VAE on a single CUDA device. Both CLI and HTTP use the same model configuration and accept one character image and one driving video per request.

## Set up the model

Use the SM120 Linux build on an RTX 5090, or build the CLI with
`--features cuda` and the pinned SM120 native operator set. Install the
[CUDA 12 runtime and matching cuDNN 9](image-generation.md#p-h3-setup),
FFmpeg with libx264 and AAC encoding, and ffprobe. Every Wan request needs
a driving video, so both input programs must report their version within
five seconds at startup.

For a shared Comfy model directory, select the pipeline with
`--video-preset wan-animate-2-rtx5090`. With `/models` as the root, use the
following four files.

```text
/models/
  diffusion_models/wan_animate_2_distill_int8_convrot.safetensors
  text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors
  clip_vision/clip_vision_h.safetensors
  vae/Wan2_1_VAE_bf16.safetensors
```

```sh
ferrum doctor /models --video-preset wan-animate-2-rtx5090
ferrum serve /models --video-preset wan-animate-2-rtx5090 --host 127.0.0.1 --port 8092
```

Run `doctor` first to check component compatibility, CUDA and memory,
H.264/AAC encoding, input tools and the result path. The probe leaves job
records untouched. Stop the service before running the CLI example on the
same GPU. The preset uses BF16 SDPA and needs no additional Sage package.

By default, the service uses the current user's local data directory under
`ferrum/videos/wan-animate-2-rtx5090-<id>`. The canonical model root determines
the ID. To choose another base directory, add
`--video-output-dir /srv/ferrum/wan-results` to both `doctor` and `serve`.
The job store then lives under
`/srv/ferrum/wan-results/wan-animate-2-rtx5090-<id>/jobs-v1`. Keep the same
model root and base directory across restarts. Both video families share the
[directory rules](video-generation.md#results-directory) and
[retention limits](video-generation.md#stored-jobs) of up to 128 terminal
jobs, 8 GiB of MP4s and 24 hours by default. A single `run` writes directly to
its `--output` path.

For a different layout, copy the
[5090 configuration](../crates/ferrum-cli/examples/config/wan-animate-2-rtx5090.json)
and edit its four `source` paths and absolute `output.directory`. You can
also set absolute paths for `output.ffmpeg`, `input.ffmpeg` and
`input.ffprobe`. For either CLI generation or serving, replace
`/models --video-preset wan-animate-2-rtx5090` with
`--video-config wan-animate-2-rtx5090.json` and omit `--video-output-dir`.

The example selects 10 LCM steps, shift 5, BF16 attention and a 7 GiB GPU cache of INT8 pose inputs for the default geometry. It admits one active denoising request. The example sets a 29 GiB managed device budget and a 28 GiB managed host budget. Whole-device VRAM and process RSS require separate measurements. The [qualification log](goal-wan-animate-2-5090.zh.md) records the measured component accuracy and the status of end-to-end qualification.

## Build the CUDA attention profile

For BF16 SDPA, build the CLI against the pinned SM120 native operator set used for the ConvRot weights. The same CLI supports FastH3 when built with its existing CUDA feature.

```sh
FERRUM_NATIVE_OPERATOR_SET_LOCK=/absolute/path/to/13-package/native-operator-set.lock.json \
  cargo build --locked --release -p ferrum-cli --bin ferrum --features cuda,cuda-fast-h3
```

For `sage_dense_v1`, build against a set that also contains `ferrum.cuda.sage_dense_attention`. The release catalog must bind both the rectangular and shared-prefix operations to the same SM120 Sage package. The extra package uses the pinned SageAttention 1.0.6 profile with INT8 Q/K and FP16 P/V. The model always sends image cross-attention through cuDNN BF16.

```sh
FERRUM_NATIVE_OPERATOR_SET_LOCK=/absolute/path/to/14-package/native-operator-set.lock.json \
  cargo build --locked --release -p ferrum-cli --bin ferrum --features cuda-sage-dense-attention
```

For release packaging, start with the pinned SM120 reference lock. Run the SM120 source-catalog step from the same checkout as the executable. It writes `combined-catalog.json` after generating the FlashInfer XQA, CUTLASS FP8, fused F32 attention, ConvRot, CUTLASS NVFP4 and sparse Sage declarations. An older release can have different implementation fingerprints for any of these providers. See the [CUDA release workflow](../.github/workflows/release-cuda.yml).

Extend that catalog with dense Sage. Materialize the Sage package from its SM120 definition, rebuild the package receipts against the extended catalog, assemble the set, and verify its lock against the same catalog. The exporter creates a new file. See the [dense Sage package definition](../native-operators/cuda/package-definitions/sage-dense-attention.json).

```sh
cargo run --locked -p ferrum-kernels --example sage_dense_catalog_declaration -- \
  /absolute/path/to/new-sage-catalog.json /absolute/path/to/combined-catalog.json
cargo run --locked -p ferrum-native-ops-builder --example release_cuda_native -- verify \
  --require-dense-sage --lock /absolute/path/to/14-package/native-operator-set.lock.json \
  --expected-catalog /absolute/path/to/new-sage-catalog.json
```

Set `inference.umt5_weight_storage` to `compact_fp8` to upload each UMT5 projection's original FP8 codes and its 256 scaled F32 values. CUDA expands one matrix into an admitted F32 tensor for the existing F32 projection. The default `expanded_f32` expands the matrix on the host. Both modes apply to positive and pose prompts in `ferrum run` and `ferrum serve`.

Set `inference.attention` to `sage_dense_v1` for the Sage build. Self-attention and text cross-attention use Sage. Image cross-attention uses BF16 SDPA in both profiles. The default keeps each feed-forward projection in one graph node. The CUDA W8 provider reuses a workspace across at most 4096 rows per launch. Setting `inference.feed_forward_chunk_rows` also partitions the graph and can increase step memory on long clips.

`inference.rotary_frequency_layout` defaults to `per_token`. Set it to `per_axis` to store the rotary frequencies once per temporal, vertical and horizontal coordinate. The RTX 5090 example selects `per_axis` for 1024×576 at 121 frames. The generation and pose branches use the chosen layout with their respective position offsets.

For fused INT8 projection output, build with `cuda-cutlass-int8-fused-output` and set `inference.convrot_output_policy` to `cutlass_fused` in the shared run/serve configuration. The SM120 package must bind the biased W8 and GELU-biased W8 operations to the current implementation. This mode writes the scaled BF16 result directly from GEMM and reuses scratch across 4096-row tiles and their remainder. The default `separate` uses the original epilogue. The `auto` policy selects fusion when the build contains both matching bindings.

Set `inference.reuse_worker_for_vae_decode` to `true` to run the output VAE on the CUDA stream that completed denoising and reuse its initialized cuBLAS handle. Each geometry profile can override this setting. The RTX 5090 preset enables reuse for 1024×576, 121-frame output. The default `false` gives the decoder its own stream. Both modes use the configured device budget and the same temporal history, weights, and completion fences.

`inference.reuse_worker_for_vae_encode` controls the input VAE independently. Setting it to `true` runs the reference image, motion reference, and driving video encodes in sequence on the conditioning stream. Each input starts with its own temporal history. Geometry profiles can override this setting. The RTX 5090 preset enables input reuse for 1024×576, 121-frame output.

`inference.neutral_motion_cache_bytes` sets the maximum reclaimable system memory for cached neutral motion latents in a worker. Requests without a continuation image can reuse a latent with the same geometry and input VAE settings. Alternating geometries share the byte budget, with preference for recently used entries. Required Host allocations can reclaim this storage. The default is zero. A geometry profile can override the budget. The RTX 5090 preset enables 32 MiB for 1024×576 at 121 frames and 480×832 at 81 frames. On the two warm landscape requests the input VAE saved 4.58 s and 4.66 s. On the warm portrait A2 request it went from 10.82 s to 5.72 s. Each cached run matched every decoded frame and audio sample of its corresponding cache-disabled run.

`inference.overlap_driving_audio_with_denoising` defaults to `false` and can be overridden for a geometry profile. When enabled for a driving video with a passthrough soundtrack, Ferrum tries to decode the selected audio segment on the CPU during the first denoising step. It uses the same FFmpeg filter, timestamps, and PCM format as the regular audio path. If the codec is busy, the temporary host buffer is reclaimed, or the first step ends before the audio is ready, Ferrum prepares the soundtrack during output as usual.

For a GPU pose cache, set `pose_cache.forward_residual` to `true` to keep the BF16 activation on the GPU between successive pose blocks during the first pass. The last block only produces generation K/V and the cache entry. Omitting the field selects `false`. The RTX 5090 example enables it for 480×832 at 81 frames.

For CPU INT8 ConvRot pose caching, `pose_cache.readback_layout` selects how cold windows are archived. The RTX 5090 preset uses `window` for 1024×576, 121-frame requests. It registers one buffer per window and copies each layer's codes and scales directly into it. Omitting the field selects `per_layer`, which registers each layer's outputs. Set the field on the selected geometry's CPU pose cache when a geometry profile overrides the base inference configuration.

The optional `window_lookahead` layout prepares the first window's host buffer during input conditioning when the first denoising step uses pose. It can then prepare the next window's buffer while the current window runs. A foreground host allocation can reclaim a prepared buffer until its intended window claims it. All three layouts use the configured host and pinned-memory budgets. End-to-end speed qualification for `window_lookahead` is pending.

## Store generated images and videos in S3

Start `ferrum serve` in the directory containing your private `ferrum.toml`. Both the image server and the video server read the same storage configuration. Use a dedicated object prefix. Give the server credentials for PutObject, GetObject and DeleteObject in that prefix. Replace the example credential values before starting the service.

```toml
[server.s3]
endpoint = "https://<account-id>.r2.cloudflarestorage.com"
region = "auto"
bucket = "my-media"
prefix = "ferrum"
access_key_id = "<access-key-id>"
secret_access_key = "<secret-access-key>"

[server.s3.delivery]
kind = "public"
base_url = "https://media.example.com/"
```

For private delivery, omit `server.s3.delivery` and set `presign_ttl_seconds` under `server.s3` (default 3600). Public delivery requires the base URL to serve the configured bucket. Objects are written under `<prefix>/images/<uuid>.png` and `<prefix>/videos/<uuid>.mp4`. Configure a bucket lifecycle rule for the desired object retention period.

With storage configured, image generations and edits return `data[0].url` by default. An explicit `response_format="b64_json"` selects inline PNG. A published video includes a top-level `url`. The standard `GET /v1/videos/{id}/content` route serves the retained MP4. The JSON video endpoint accepts ordered remote references such as `{"type":"image","url":"https://media.example.com/reference.png"}` and `{"type":"video","url":"https://media.example.com/drive.mp4"}`.

## Generate a clip

Choose a reference image that keeps the character in frame at the requested aspect ratio. The input VAE center-crops the reference before resizing it to the output dimensions. For a 1024 × 576 clip, a 128 × 128 portrait contributes only its central 128 × 72 pixels, enlarged eightfold. A sharp 16:9 reference at or above the output resolution preserves more detail. Choose a driving clip that shows the intended character movement during the requested interval.

With `ferrum_engine::wan_stages=debug`, each completed diffusion window reports the count and byte length of completed CPU pose-cache uploads. `pose_upload_worker_us` totals time on the transfer worker, including H2D, unpacking, and device-state publication. `pose_upload_wait_us` measures time the consuming thread waited. `pose_upload_work_before_wait_us` measures worker time elapsed before that wait began. The worker and consumer clocks overlap.

Set `inference.retain_projected_context` to `true` to upload the projected image and text conditioning once per denoising window. Successive generation blocks then receive both BF16 row ranges through request-owned device memory. A geometry profile may override this setting for its requests. The default is `false`.

With the `cuda-layer-norm-f32-affine-bf16-io` feature and its SM120 package, wide DiT blocks read and write BF16 activations in one F32 affine LayerNorm kernel. Set `inference.fuse_modulation_layer_norm` to `false` to use separate casts with the same executable. Builds without this feature default to separate casts.

```sh
ferrum run /models --video-preset wan-animate-2-rtx5090 \
  --reference image=character.png --reference video=driving.mp4 \
  --prompt 'A dancer raises both hands.' --width 480 --height 832 \
  --num-frames 81 --fps 24 --seed 1101 --output clip.mp4
```

The default geometry is 480 × 832 at 24 fps for 81 frames. Width and height must be positive multiples of 16. Frame counts must be of the form `4n+1`. The example configuration selects a temporal window and pose cache for each request by its exact width, height and frame count. One server can accept all three geometries.

| Width × height | Frames | Window length / overlap (latent frames) | INT8 pose cache | Keep DiT resident through decode |
| --- | ---: | --- | --- | --- |
| 480 × 832 | 81 | Full clip | GPU, 7 GiB | Yes |
| 1024 × 576 | 121 | 9 / 3 | CPU, 20 GiB | No |
| 480 × 832 | 121 | 21 / 8 | CPU, 13 GiB | No |

With BF16 SDPA on the RTX 5090, CLI and HTTP produced byte-identical H.264/AAC files for each of the three geometries and for an eight-frame continuation. All frames decoded. After the stereo sample-ordering fix, every AAC packet matched an independent encoding of the same driving-audio interval, including all 17 packets in the continuation. Peak CLI RSS was 8.48 GiB for 480 × 832 × 81 frames and 25.53 GiB for 1024 × 576 × 121 frames.

On one RTX 5090, two public requests each used a character image, a prompt and a 10-second driving video to generate 121 frames at 1024 × 576. With compact UMT5 transfers, a 32 MiB neutral motion cache and two concurrent reference downloads, Ferrum took **184.84 s and 187.24 s** from SDK submission to the last byte of the retained MP4. The same Ferrum executable with expanded transfers took 193.80 s and 189.77 s and produced identical MP4 files. ComfyUI took **190.02 s and 189.00 s**, including fetching the same HTTPS inputs and uploading them to its local API. Both engines used the same weights, Sage attention, ten sampling steps and a separate warmup. In the compact runs the object store confirmed publication 185.49 s and 187.57 s after SDK submission. Each input was measured once per configuration. [Qualification log](goal-wan-animate-2-5090.zh.md)

To declare another geometry, add a `geometry_profiles` entry. Other geometries use `inference`. The server sizes its shared host registration budget for the largest declared CPU pose cache. Each request allocates its own cache as it runs. DiT attention, LCM steps and shift apply to every geometry.

Set `vae_convolution_workspace_bytes` on a geometry profile to bound the cuDNN algorithm search for its BF16 VAE convolutions. For example, `2147483648` allows up to 2 GiB for each selected convolution. An omitted profile value inherits `inference.vae_convolution_workspace_bytes`, which defaults to `cuda.workspace_bytes`. The executor admits the selected algorithm's actual scratch against the existing device budget. A value of zero restricts the search to algorithms with zero cuDNN workspace. Other operators, including SDPA, keep their configured workspace. Changing the limit can change cuDNN’s algorithm and the rounded BF16 output.

Each geometry inherits `inference.vae_spatial_attention` (default `online_f32`) and can override it with `vae_spatial_attention`. The RTX 5090 example selects a 2 GiB convolution workspace and `cublas_f32` for 1024 × 576 × 121. On one RTX 5090 with a 10-second driving clip, encoding and decoding that output took 20.38 seconds combined. Set `vae_spatial_attention` to `cublas_f32` to compute full single-head VAE attention in query tiles using the CUDA lane’s BLAS handle. Both choices evaluate softmax in F32. The cuBLAS provider uses BF16 QK with F32 output and pedantic F32 PV, rounding the final result to BF16. Its scratch is admitted per invocation. Reduction order differs between the two providers.

Both `ferrum run` and `ferrum serve` accept `vae_decode_convolution_workspace_bytes` and `vae_decode_spatial_attention` in `inference` or a geometry profile. These options select the output decoder independently, so the input VAE can keep its measured conditioning policy. For each decoder setting, the matching geometry takes precedence over `inference`, and a decoder-specific value takes precedence over the shared value at the same level. With no decoder overrides, both stages use the same policy.

For 480 × 832 at 81 frames, the RTX 5090 example uses a 2 GiB convolution workspace and `cublas_f32` for output decoding. Input encoding uses the 512 MiB workspace and `online_f32`.

For fused VAE attention, build the CLI with `cuda-cutlass-spatial-bf16-attention` and an SM120 lock containing `ferrum.cuda.cutlass_spatial_bf16_attention`. Set `inference.vae_spatial_attention` to `cutlass_bf16` for every geometry, or set `vae_spatial_attention` on the selected geometry. This profile uses the Wan VAE’s single 384-channel head, BF16 probability fragments and FP32 accumulation. It supports up to 65,535 latent spatial positions per frame and admits 12 bytes of workspace per channel and spatial position, reused across samples. Both `ferrum run` and `ferrum serve` honor the same setting.

The CLI accepts the same [motion controls](#wan-motion-controls) through `--motion-control`. For example, `--motion-control '{"pose_prompt":"Raise both hands","audio_policy":"none"}'` uses a separate action description and produces a video without an audio track.

## Submit the same request over HTTP

```sh
ferrum serve /models --video-preset wan-animate-2-rtx5090 --host 127.0.0.1 --port 8092
```

The JSON form of `POST /v1/videos` accepts ordered media references. Supply the complete base64-encoded files in `data_url`, or supply HTTP(S) addresses in `url`. The continuation image in `motion_control.continue_motion` accepts the same JPEG, PNG and WebP formats by data URL or HTTP(S) URL.

```json
{
  "model": "wan-animate-2",
  "prompt": "A dancer raises both hands.",
  "width": 480,
  "height": 832,
  "num_frames": 81,
  "fps": 24,
  "seed": 1101,
  "references": [
    {"type": "image", "data_url": "data:image/png;base64,<PNG>"},
    {"type": "video", "data_url": "data:video/mp4;base64,<MP4>"}
  ]
}
```

Poll `GET /v1/videos/{id}` until the status is `completed`, then download `GET /v1/videos/{id}/content`. Use `DELETE /v1/videos/{id}` to cancel a job. The [video service guide](video-generation.md) describes retention and server limits.

## Submit HTTPS references with the OpenAI Python SDK

Install `openai==2.41.1`. Set `FERRUM_BASE_URL` to the Ferrum service URL including `/v1` (for the command above, `http://127.0.0.1:8092/v1`). Load `FERRUM_API_KEY` from the service's separate bearer-key configuration, `server.api_key`. The S3 credentials in `server.s3` stay on the server.

For SDK submissions and JSON submissions with remote references, Ferrum reads the request body, checks the model parameters and capacity, and persists a `queued` job before retrieving the media. Use the returned ID to poll or cancel immediately. The job enters `in_progress` after media validation and admission to the inference queue. A reference download or probe failure appears on that same job. The HTTP status for an accepted SDK request is 200. The JSON endpoint returns 202.

Set `REFERENCE_IMAGE_URL` to an HTTPS URL for a character image and `DRIVING_VIDEO_URL` to an HTTPS URL for a driving video, for example `https://media.example.com/character.png` and `https://media.example.com/driving.mp4` on your own media host. Ferrum downloads both inputs. The example uses a 10-second driving clip from the beginning and the 1024 × 576 landscape profile at 24 fps on the 5090. Wan includes both endpoints of a five-second interval, giving 121 output frames. The example assumes S3 delivery is configured and prints the download link as soon as it appears.

```python
import os
import time

from openai import OpenAI

with OpenAI(
    base_url=os.environ["FERRUM_BASE_URL"],
    api_key=os.environ["FERRUM_API_KEY"],
) as client:
    job = client.videos.create(
        model="wan-animate-2",
        prompt="A full-body view of the character from the reference image.",
        size="1024x576",
        seconds="5",
        extra_body={
            "input_reference": {"image_url": os.environ["REFERENCE_IMAGE_URL"]},
            "driving_video": os.environ["DRIVING_VIDEO_URL"],
            "motion_control": {"pose_prompt": "A dancer extends both arms and turns."},
            "seed": 1102,
        },
    )
    print("Video job", job.id)

    deadline = time.monotonic() + 3600
    while job.status in {"queued", "in_progress"}:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Job {job.id} is still {job.status}")
        time.sleep(2)
        job = client.videos.retrieve(job.id)

    if job.status != "completed":
        raise RuntimeError(f"Job {job.id} ended with {job.status}: {job.error}")

    publication_deadline = time.monotonic() + 60
    while not (delivery_url := job.to_dict().get("url")):
        if time.monotonic() >= publication_deadline:
            raise TimeoutError(f"Video {job.id} is ready locally. Its S3 link is still pending.")
        time.sleep(1)
        job = client.videos.retrieve(job.id)
    print("Video URL", delivery_url)
```

SDK 2.41.1 processes the named `input_reference` argument as a file upload. Putting the image URL object in `extra_body` sends the `input_reference[image_url]` multipart field. Use the served Wan model ID and one of its supported geometries. The SDK's Sora model, size and duration literals describe OpenAI's hosted service.

Ferrum retains the encoded MP4 locally before publishing it to S3. After publication, the completed job includes the S3 download link in its top-level `url`. If object storage is temporarily unavailable, the job can still complete and the SDK can download the retained bytes using the authenticated `GET /v1/videos/{id}/content` route. The server retries publication in the background while the artifact is retained. Retrieve the same job after publication to obtain its download link.

To download the published object, use the HTTP client bundled with the Python SDK. A separate request to the delivery URL keeps the inference API key on the Ferrum host.

```python
import httpx

with httpx.stream("GET", delivery_url, timeout=30.0) as response:
    response.raise_for_status()
    with open("result.mp4", "wb") as output:
        for chunk in response.iter_bytes():
            output.write(chunk)
```

For a local MP4, use the following block inside the client context once the job reaches `completed`. It also works on servers without S3.

```python
with client.videos.with_streaming_response.download_content(job.id) as content:
    content.stream_to_file("result.mp4")
```

To time the S3 path in `video_job_bench`, pass `--published-video-origin https://media.example.com`. The report records when the client first observed completion, when it first received the link, and when it finished downloading the object. The default benchmark downloads the retained MP4 through the authenticated API.

To trace a submission in production, include `ferrum_video_jobs=info` in the service's `RUST_LOG` filter. Set `JOB_ID` to the ID returned by `videos.create` and query the service journal.

```sh
journalctl --user -u ferrum-wan-video.service --since today --no-pager -o cat --grep="$JOB_ID"
```

`submission_response.elapsed_ms` covers the HTTP handler. Compare it with the client's time to receive the ID. For each subsequent download, `reference_http_headers.http_status` and `reference_download_finished.elapsed_ms` identify slow or unavailable inputs. `codec_acquired.wait_ms` and `probe_finished.elapsed_ms` distinguish waiting for the codec from inspecting the media. `worker_started.queue_wait_ms` and `preparation_ms` measure engine queue and preparation time. `mp4_ready` marks local availability, and `publication_confirmed` marks a successful upload. A `publication_pending` event gives the next retry delay.

In `/health`, `videos.preparing_jobs` counts accepted jobs whose references or output plans are being prepared. `videos.scheduler.pending_requests` counts jobs in the engine queue. Both contribute to the overall admission and resource accounting. At idle, `videos.memory.host.reclaimable_cache_bytes` reports the backing bytes held by available reusable caches, including alignment. This amount is included in `allocated_bytes`. Foreground allocations can reclaim it. A sample taken during cache access can undercount this subset.

During a graceful service restart, new video submissions receive HTTP 503. Jobs that already have an ID continue through reference preparation, inference and output publication. Clients can poll jobs and explicitly cancel them while the service drains. Existing MP4 downloads may finish. After accepted jobs and first uploads finish, `serving.upload_idle_timeout_seconds` limits time without a socket write and `serving.upload_timeout_seconds` bounds the entire remaining HTTP flush. A client whose transfer was interrupted can download the retained MP4 again after restart. A failed object transfer leaves the MP4 and its pending publication record available for retry after restart. Shutdown waits for each newly completed video’s first delivery attempt. Previously failed uploads resume in the next process.

Each video PUT can make up to three attempts on a connection failure, timeout, or retryable HTTP response. Ferrum reopens the same retained file from byte zero for each attempt. Set `server.s3.request_timeout_seconds` to adjust the time available for one S3 HTTP request (default 300 seconds).

## Wan motion controls

Pass any of these fields in a Python dictionary at `extra_body["motion_control"]`. The native JSON API accepts the same names in its top-level `motion_control` object. Omit the object to use all defaults.

| Field | Default | Meaning |
| --- | --- | --- |
| `pose_prompt` | Main `prompt` | Describe the movement performed in the driving video. The main prompt can describe the character and scene. |
| `pose_strength` | `1.0` | Strength of the driving pose during its active interval. Wan accepts finite values from 0 through 10. |
| `reference_image_strength` | `1.0` | Strength of the character image's conditioning. Wan accepts finite values from 0 through 10. |
| `pose_start_percent` | `0.0` | Start of pose guidance as a fraction of the denoising schedule, in [0, 1]. |
| `pose_end_percent` | `1.0` | End of pose guidance on the same schedule. It must be at least the start and at most 1. |
| `video_frame_offset` | `0` | Zero-based position on the driving video's **source** frame clock. Set an offset on its own to start a segment there. |
| `continue_motion` | Omitted | Still image of the previous segment's last generated frame. Send an HTTP(S) URL or an image data URL as a string. Keep supplying the original character image in `input_reference`. |
| `audio_policy` | `"passthrough_driving"` | Include the matching driving soundtrack as AAC when the source contains audio. Use `"none"` to omit the audio track. A silent source without an audio stream also yields a video-only MP4. |

For a continuation, the planner starts one **source** frame before the offset, clamped at source frame zero. It uses the anchor as the first motion-reference frame, then discards the first **output** frame and trims the audio to match. Request a valid `4n+1` frame count greater than one. On a 24 fps source, a segment after the 121-frame example above can use `video_frame_offset=121` and `num_frames=9`. Source frame 120 provides the overlap and the output contains eight new frames, 121 through 128.

Set `LAST_FRAME_URL` to the PNG you extracted from the end of the previous result. Run this call inside the earlier `with OpenAI(...) as client` block, using the original reference image and driving video URLs.

```python
next_job = client.videos.create(
    model="wan-animate-2",
    prompt="A full-body view of the character from the reference image.",
    size="1024x576",
    extra_body={
        "input_reference": {"image_url": os.environ["REFERENCE_IMAGE_URL"]},
        "driving_video": os.environ["DRIVING_VIDEO_URL"],
        "num_frames": 9,
        "seed": 1102,
        "motion_control": {
            "pose_prompt": "A dancer extends both arms and turns.",
            "video_frame_offset": 121,
            "continue_motion": os.environ["LAST_FRAME_URL"],
        },
    },
)
```
