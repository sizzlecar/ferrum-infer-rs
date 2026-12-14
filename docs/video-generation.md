# FastH3 video generation

Ferrum runs `FastVideo/FastH3-Omni-NVFP4-QAD` through both
`ferrum run` and `ferrum serve`. Runtime qualification currently covers Linux
CUDA on an RTX 5090 under WSL2. The pipeline uses the checkpoint's eight
evaluations, NVFP4 weights, 36-layer quality video decoder and generated audio.
It requires at least one image or video reference.

## Setup

Use a build with `cuda-fast-h3` and its pinned native operator set. On the
RTX 5090, use CUDA 12.8 and cuDNN 9.20.0.48 **for CUDA 12**. MP4 output uses
FFmpeg with libx264 and AAC encoding. Video references also need ffprobe.
Follow the [shared GPU runtime setup](image-generation.md#p-h3-setup).
On Ubuntu, `sudo apt-get install --no-install-recommends ffmpeg` supplies
the encoder and probe tool. An existing compatible installation can be reused.
On a minimal Ubuntu 24.04.5 x86_64 image, installing FFmpeg and its distribution
dependencies downloaded 133 MB; APT estimated an additional 457 MB on disk.
This cost is in addition to the shared GPU runtime and depends on what is
already installed. Ferrum's archive and the model weights are separate.
The tested model revision is `f01e6a23ac6066aa9eb622cf94b6259442e70ec2`.
Keep the complete model directory, including the reference transformer,
packed NVFP4 weights, text/vision encoder, video/audio VAEs, schedulers,
processor files and tokenizer.

For a standard installation, pass the directory containing
`fastvideo_inference.json` directly. Its Ref2VA declaration selects
`rtx5090_ref2va_v1` even if you rename the directory. Ferrum expects the
reference branch at `transformer_ref/config.json`, the packed transformer at
`transformer_ref/nvfp4_weights.safetensors` and the rest of the original
checkpoint layout. Keep the companion `modular_model_index.json` if present.

```sh
ferrum doctor /models/FastH3-Omni-NVFP4-QAD
ferrum serve /models/FastH3-Omni-NVFP4-QAD --host 127.0.0.1 --port 8000
```

Run `doctor` before starting the server. It checks the local files and
checkpoint metadata, CUDA build and runtime, available memory, media tools
and [results directory](#results-directory). The test encode uses temporary
storage. Doctor leaves the results directory and job records untouched.
Starting the worker and generating a clip still test GPU execution and the
resources needed for your request. Stop the service before a separate CLI
generation on the same GPU.

### Custom configurations

You can still use `ferrum serve --video-config fast-h3-rtx5090-ref2va.json`
or replace the model directory in either `run` command below with
`--video-config fast-h3-rtx5090-ref2va.json`. Copy the
[RTX 5090 Ref2VA preset](../crates/ferrum-cli/examples/config/fast-h3-rtx5090-ref2va.json)
and set `model_directory` to the installed checkpoint and `output_directory`
to an absolute spool and results directory. Relative model paths resolve from
the process working directory. The JSON supplies the model and output paths,
so omit the positional model, `--video-preset` and `--video-output-dir`.

The [expanded configuration](../crates/ferrum-cli/examples/config/fast-h3-video-cuda.json)
is the source of this preset's compute, memory, serving and encoding settings.
Use the expanded form for custom paths, capacity limits or encoding options.
The CUDA 12.8 configuration reproduced the 124-frame release sample byte for
byte on the 5090.

Both commands find FFmpeg on the system PATH and encode a single test frame
with stereo audio before loading the model. This checks the installed build's
H.264/AAC encoders and fragmented MP4 output. An absolute `output.ffmpeg`
selects a different encoder. Reference video decoding uses the same FFmpeg by
default; set `input.ffmpeg` to select a separate build. Ferrum looks for
ffprobe beside the input FFmpeg first, then on PATH. Set `input.ffprobe` to
override that choice. Still-image and WAVE references work without ffprobe.
For video inputs, Ferrum runs `-version` on both input tools and checks their
version banners with a five-second timeout. Doctor and the service do this
at startup. A single `run` probes them only for video references. If either
probe fails, FastH3 warns and keeps still-image generation available. HTTP
uses the startup result and checks that both executables remain available
before accepting a video job. Restart the service after fixing a failed
startup probe. [Wan Animate-2](wan-animate-2.md#set-up-the-model) requires a
driving video, so a failed probe prevents startup.

For frame-indexed driving video, `input.maximum_source_duration_seconds`
bounds the latest segment endpoint on the source clock (default 300 seconds).
Each segment can span up to 16 seconds. FastH3 reads its reference from the
beginning using the existing 16-second probe window.

This preset explicitly declares 29 GiB of managed device capacity, 4 GiB of
managed Host buffers, 32768 graph nodes/command records, automatic FFN row
partitioning and up to two active denoising requests. These are separate
limits: the Host buffer allowance is not a process RAM limit. The long-reference
qualification observed about 39.3 GiB server RSS. Device capacity and private
allocator reservations are not measurements of whole-device peak VRAM.

In the expanded form, omitting
`maximum_plan_nodes` selects 16384, which is insufficient for the
qualified 15-second long-reference graph. Keep the explicit node and command
limits when using that workload. A larger metadata limit does not increase the
GPU byte budget.

## CLI

```sh
ferrum run /models/FastH3-Omni-NVFP4-QAD \
  --reference image=reference.png \
  --prompt 'The person in <Picture 1> turns toward the lake. The camera moves slowly closer.' \
  --width 832 --height 480 --num-frames 124 --fps 24 --seed 1101 \
  --output clip.mp4

ferrum run /models/FastH3-Omni-NVFP4-QAD \
  --reference video=reference.mp4 \
  --prompt 'Use <Video 1> for the scene and camera movement. Continue the movement smoothly.' \
  --width 832 --height 480 --num-frames 362 --fps 24 --seed 1301 \
  --output continuation.mp4
```

Repeat `--reference image=...`, `video=...` or `audio=...` in the intended order.
Prompts can refer to `<Picture 1>`, `<Video 1>` and `<Audio 1>` using each
modality's order. The image-only `--image` form remains accepted; use one
reference representation per request. Existing output files are not overwritten.

Output is H.264/AAC MP4 at 24 FPS. Canvas dimensions must be multiples of 32;
the requested frame count must already satisfy `5 + 17*n`. Common tested
counts are 124, 243 and 362, approximately 5, 10 and 15 seconds respectively.
The actual encoded duration follows those frame counts.

Video jobs accept static JPEG, PNG and WebP reference images. The decoder identifies
the format from the file contents and applies the configured byte, dimension and pixel limits.
For inline data URLs, use `image/jpeg`, `image/png` or `image/webp`.
Standalone audio references are 32 kHz mono
or stereo PCM8/16/24/32 or IEEE-F32 WAVE. Video references are decoded by the
configured FFmpeg/ffprobe; MP4, WebM, QuickTime and Matroska MIME types are
accepted by HTTP. The model selects up to the first 15 seconds and limits the
reference to the requested output interval. A video's supported soundtrack is
resampled for conditioning. The declared reference count limits do not certify
that every combination fits the configured memory budget.

## HTTP jobs

The `ferrum-video-jobs-v1` protocol is asynchronous. Submit JSON to
`POST /v1/videos` with the required fields below. Supply each ordered reference
as a base64 data URL in `data_url` or an HTTP(S) address in `url`. A presigned
S3 URL works directly. The server downloads under its configured ingress timeout
and media byte limits, validates each redirect, and checks the resulting bytes
using the same media pipeline as uploaded data. The default destination policy
allows public addresses. Operators can additionally trust their configured
object-storage endpoint and public delivery base, including a path prefix.

Video reference URLs and image-edit URL inputs use the same downloader. It can
issue one additional application-level GET across the redirect chain after a DNS lookup fails, a connection
breaks or times out before the response headers arrive, or the origin returns
408, 429, 502, 503 or 504. Each attempt checks the destination addresses again.
The retry waits at least 150 ms and honors a valid `Retry-After` within the
original download deadline. If the requested delay exceeds the time left, the
download fails immediately. A certificate or policy rejection, another HTTP
error, or an interrupted response body ends the download. The HTTP client also
retains its protocol-level handling of explicitly refused HTTP/2 streams.

```json
{
  "model": "FastH3-Omni-NVFP4-QAD",
  "prompt": "The person in <Picture 1> turns toward the lake.",
  "seed": 1101,
  "width": 832,
  "height": 480,
  "num_frames": 124,
  "fps": 24,
  "references": [
    {"type": "image", "data_url": "data:image/png;base64,<encoded file>"}
  ]
}
```

Use `type: "video"` with `data:video/mp4;base64,...`, or `type: "audio"`
with `data:audio/wav;base64,...` for the other reference kinds.

### OpenAI Videos SDK

Point the OpenAI SDK at the server's `/v1` base URL. The standard multipart
fields are `prompt`, `model`, `size` (`WIDTHxHEIGHT`), `seconds` and
`input_reference`. Supply a prompt. An omitted model selects the loaded model.
Omitting size or duration uses the corresponding geometry default. For Wan at
24 fps, `seconds="5"` selects 121 frames, including both endpoints.

Pass Ferrum's extensions in the SDK's `extra_body` dictionary.

| Field | Value | When to supply it |
| --- | --- | --- |
| `seed` | Unsigned 64-bit integer | Set it to reproduce a request, including seed `0`. The server picks a seed when omitted. |
| `num_frames` | Positive integer | Select an exact frame count accepted by the model. Omit `seconds` when supplying it. |
| `driving_video` | HTTP(S) URL or video data URL | Wan requires a driving video and one character image. For FastH3, a video counts toward its configured reference limits. A raw multipart client can also upload the video as a file part. |
| `motion_control` | Dictionary of optional Wan controls | Set a pose prompt, strength, denoising interval, soundtrack policy or continuation anchor. FastH3 rejects this field. See the [Wan motion controls](wan-animate-2.md#wan-motion-controls). |

For local image files, use the SDK's named `input_reference` argument. For an
image URL, SDK 2.41.1 accepts
`extra_body={"input_reference": {"image_url": "https://media.example.com/reference.png"}}`.
The server's media fetch policy and byte limits apply to input URLs. For
multipart requests use `size` for dimensions and the model's configured frame
rate. The native JSON form additionally supports `width`, `height`, `fps` and
ordered `references` or the legacy `image_reference` array.

```python
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="local")
video = client.videos.create_and_poll(
    model="wan-animate-2",
    prompt="Follow the movement in the driving clip",
    input_reference=Path("reference.png"),
    size="1024x576",
    seconds="5",
    extra_body={"driving_video": "https://media.example.com/driving.mp4", "seed": 42},
)
if video.status == "completed":
    client.videos.download_content(video.id).write_to_file("result.mp4")
else:
    raise RuntimeError(video.error)
```

Multipart submissions return a video job object. The `progress` field is 0
while work is pending and 100 after successful completion. Poll with
`retrieve`, enumerate jobs with `list` (`after`, `limit`, `order`), and
reclaim an artifact with `delete`. Active deletion requests cancel the job
at its next safe boundary. The SDK's built-in Sora size literals describe
OpenAI's hosted models. Ferrum returns the dimensions from the loaded model.

### Results directory

On Linux and WSL, directory-based FastH3 and Wan services use
`$XDG_DATA_HOME/ferrum/videos/<preset>-<id>`, falling back to
`$HOME/.local/share/ferrum/videos/<preset>-<id>`. The ID is the first 32
hex digits of the SHA-256 digest of the canonical model directory path.
Changing the port or using a symlink to the same model leaves the ID intact.
Moving the model to a new path selects a new ID even with a custom base.

Startup prints the selected preset, output path and retention limits. To keep
jobs on another volume, pass an absolute base directory to `--video-output-dir`.
Ferrum still appends `<preset>-<id>` so that services for different model roots
or presets keep separate histories. The commands below select
`/srv/ferrum/fasth3-results/rtx5090_ref2va_v1-<id>/jobs-v1`.

```sh
ferrum doctor /models/FastH3-Omni-NVFP4-QAD \
  --video-output-dir /srv/ferrum/fasth3-results
ferrum serve /models/FastH3-Omni-NVFP4-QAD \
  --video-output-dir /srv/ferrum/fasth3-results --host 127.0.0.1 --port 8000
```

Ferrum creates the directory at startup and holds an exclusive lock on its
job store. Restart with the same account, model root, preset and base directory,
then use the original job ID to download the retained MP4. To run another
instance of the same model, choose a separate writable base directory.
JSON deployments continue to use the exact `output.directory` in a full
configuration or `output_directory` in the short FastH3 preset. Dedicate
each JSON output directory to one service.

### Stored jobs

An accepted ID is immediately available through `GET /v1/videos/{id}` and
`GET /v1/videos`. Ferrum registers it in memory and writes its first record
in the background. If the process crashes or the host loses power before that
write is durable, the ID can be missing after restart. Orderly shutdown waits
for the background job tasks. Poll the ID until `completed`, `failed` or
`cancelled`. SDK submissions report `queued` during initial persistence and
input preparation, then `in_progress` during generation and encoding. If the
first write fails, polling the ID on that process reports `failed` with a
`job_persistence` error. Download a completed artifact from
`GET /v1/videos/{id}/content`. `DELETE /v1/videos/{id}` requests
cancellation and cleanup; cancellation is observed at safe execution boundaries.
`output.maximum_jobs` (default 16) limits uploads and running jobs. A completed
job releases both its active slot and its encoder output session. Results use
separate durable storage under `output.directory/jobs-v1`: by default at most
128 terminal jobs (`output.maximum_retained_jobs`) and 8 GiB of MP4s
(`output.maximum_retained_bytes`). The encoder's temporary spool independently
allows 2 GiB (`output.maximum_spool_bytes`); these two byte limits are additive,
with bounded job metadata in addition.

`output.retention_seconds` defaults to 86400 (24 hours), measured from the
returned `finished_at` timestamp, including failed/cancelled records. Once a
terminal job expires, lookup, listing and content download stop exposing it.
Background job persistence, completion and server startup reclaim expired files.
Capacity pressure may evict the oldest safe terminal records sooner. DELETE
also reclaims results; downloads already holding a result can finish, and their
files remain charged until the reader closes. If those readers occupy all
retained storage, new results can fail persistence instead of exceeding the
configured disk bound. Unreaped encoder or panic owners are never evicted by
TTL: the service preserves their active admission and reports incomplete
shutdown. Unknown files are preserved and cause startup to reject that store.

Completed records and MP4s survive an orderly restart with the same directory.
A durably recorded unfinished job reports `failed` with an interruption error
after restart. Rerunning generation requires a new request. The store rejects
concurrent processes, corrupt committed records, and limits smaller than its
existing stored data.
Keep the directory on persistent local storage. Existing anonymous temporary
spools from older processes are not adopted or treated as disposable user data.
`ferrum run --output` continues to publish its requested destination directly;
HTTP retention settings apply to `ferrum serve`.

Uploads have a 30-second idle deadline
(`serving.upload_idle_timeout_seconds`) and a 300-second total deadline
(`serving.upload_timeout_seconds`). Exceeding either returns HTTP 408 and
releases ingress/Host allocations. Generation and encoding have their own lifecycle.
Authentication uses the ordinary `serve --api-key` configuration.

During a graceful video service restart, a submission that has not been accepted
receives HTTP 503. Jobs with an ID continue through preparation, inference,
encoding and their first object-store delivery. When those jobs finish, the
same idle and total limits apply to flushing remaining HTTP responses. A
successful socket write renews only the idle deadline. Clients may retry an
interrupted MP4 download after restart using its existing video ID.

Video jobs download reference URLs sequentially by default. Set
`serving.reference_download_concurrency` to 2 to overlap the character image
and driving video downloads. The limit accepts any positive integer. Inline
and downloaded references share the request byte limit, including responses
without a declared length. The server validates references in input order.

## Batching and qualified limits

Compatible requests can join and leave the shared denoising loop at step
boundaries. `serving.max_num_seqs` is an upper bound, not a guaranteed batch
size. Memory and predicted work determine whether a second request joins;
requests can wait and complete serially. `/health` exposes active, pending and
preparing counts. A full ingress queue or active-job limit still requires the
client to wait before submitting more work.

The current candidate has completed a 15-second video reference to a 362-frame
480p output in both CLI and HTTP, with identical MP4 bytes and complete audio/video
decode. Two accepted long-reference requests producing 243 frames each also
completed serially, leaving the worker and queue empty. That functional run
took about 636 seconds for the 362-frame HTTP request and 421/868 seconds for
the two concurrent requests. It missed the predeclared 600-second latency target;
it establishes completion for these inputs, not a FastVideo speed advantage.

Earlier qualified workloads include 480p image references at 124/243/362 frames,
short video references, image/audio combinations, and one 1344×768 image-reference
124-frame output. The 768p result does not establish long-reference, concurrency
or comparative-performance support at that resolution.

The measured 480p five-second pipeline completed three paired repetitions at
C1 and C2 against FastVideo on the same 5090. Both used the same checkpoint,
NVFP4, eight evaluations, 36-layer decoder, generated audio, 29 GiB capacity
and H.264/AAC output settings. Each cell contained two timed requests after
a separate-reference warmup; all 24 timed outputs were valid.

| Measurement | Ferrum, range across runs | FastVideo, range across runs |
| --- | --- | --- |
| C1 median completion latency | 55.02–55.88 s | 80.39–83.18 s |
| C2 completed clips per minute | 1.043–1.050 | 0.714–0.740 |

The geometric mean of paired Ferrum/FastVideo ratios was 0.677 for C1 latency
(95% interval 0.651–0.703) and 1.437 for C2 throughput (1.367–1.511).
All six Ferrum cells met the predeclared 120-second completion-latency target;
the largest empirical P99 was 115.02 seconds. These are small engineering
samples, not production-tail certification. C2 did not improve Ferrum's own
C1 throughput on this workload, despite using real shared forwards.

GPU queries missed samples on both implementations, so their observed memory
peaks are lower bounds. The subsequent native-allocation recovery change
passed a real CUDA pool-capacity test and CLI/HTTP regressions, with identical
video artifacts to the previously qualified pipeline. The
[goal and evidence record](goal-fast-h3-video-5090.zh.md#9-当前进度与下一步)
identifies the frozen experiment, versions, source snapshots and raw reports.
