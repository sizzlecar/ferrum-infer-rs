<p align="center">
  <a href="https://ferrum.pandaailabs.com/">
    <img src="assets/brand/ferrum-lockup.svg" alt="Ferrum" width="480">
  </a>
</p>

<p align="center">
  <a href="README_zh.md">中文</a> ·
  <a href="#install">Install</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#performance">Performance</a> ·
  <a href="https://github.com/sizzlecar/ferrum-infer-rs/releases">Releases</a> ·
  <a href="LICENSE">MIT</a>
</p>

# Ferrum

**Text, image, and video inference in a single Rust binary — no Python runtime.**

Ferrum runs on Apple Silicon (Metal), NVIDIA CUDA (SM89/SM120), and CPU, exposing a CLI, OpenAI-compatible HTTP APIs, and a built-in `/playground` UI. It is built around SLO-constrained throughput optimization and continuous batching across LLMs, image editing, and audio-video DiT models, and currently serves production fallback image generation traffic on NVIDIA L20.

- **Single binary, zero Python**: Install with one shell command on macOS, Linux, or Windows; text serving requires no cuDNN or FFmpeg.
- **High-concurrency LLM serving**: On RTX 5090, Qwen3.5-4B Q4_K_M reaches **1,525 tok/s** at C16 (**1.85× llama.cpp**); GPT-OSS-20B MXFP4 reaches **892 tok/s** at C8 (**108.8% of vLLM**).
- **Native image generation & multi-reference editing**: Supports **Qwen-Image-2.1-Turbo** (up to 10 ordered references; Linux CUDA FP8 and **16 GiB M4 Mac Metal** at 1024×1024) and **P-H3-Image** (up to 8 references, continuous batching at 2720×1536).
- **Native audio-video generation with step-boundary continuous batching**: **FastH3-Omni-NVFP4** on RTX 5090 delivers **32.3% lower C1 latency** and **+43.7% higher C2 throughput** than FastVideo in paired runs.

<p align="center">
  <img src="assets/benchmarks/rtx5090-highlights.svg" alt="Ferrum RTX 5090 paired benchmarks against llama.cpp, vLLM, and FastVideo" width="880">
</p>

## Install

macOS Apple Silicon / Linux x86_64:

```sh
curl -fsSL https://ferrum.pandaailabs.com/install.sh | sh
```

Windows x64 (PowerShell):

```powershell
irm https://ferrum.pandaailabs.com/install.ps1 | iex
```

Installers verify release checksums. Open a new terminal after installation; rerun to upgrade.

| Platform | Backend |
|---|---|
| macOS Apple Silicon | Metal |
| Linux / WSL x86_64 | CUDA SM89 or SM120; CPU fallback |
| Windows x64 | CUDA SM89; CPU fallback |

Automatic installation falls back to CPU on unsupported or mixed GPU architectures. CUDA builds require a compatible NVIDIA driver ([runtime requirements](docs/release-regression.md#prepare-the-candidate)).

## Quick Start

### Text (LLM)

```sh
# Terminal chat (downloads weights on first run)
ferrum run qwen3.5:4b-q4_k_m --disable-thinking

# OpenAI-compatible HTTP server
ferrum serve --model qwen3.5:4b-q4_k_m \
  --served-model-name ferrum --disable-thinking --port 8000
```

Point any OpenAI client to `http://127.0.0.1:8000/v1` with model `ferrum`. Execution and capacity defaults adapt to available hardware memory; explicit CLI/config flags take precedence. Supports Chat Completions, stateless Responses, SSE streaming, tool calling, and strict JSON Schema ([API compatibility](docs/openai-api-compatibility.md)).

Optional bearer auth: pass `--api-key KEY`, set `FERRUM_API_KEY`, or configure `[server] api_key = "KEY"` (applies to text, image, and video APIs; `/health` and static `/playground` assets remain public).

#### Qwen4-35B-A3B on DGX Spark

`Qwen/Qwen4-35B-A3B` runs on a single GB10 with the 42.5 GiB ModelOpt SafeTensors checkpoint. It uses NVFP4 routed experts and MXFP8 attention projections. Ferrum reads the 19.1 GiB of FP8 per-layer embedding (PLE) tables from host memory. The commands below set a 32 GiB device execution budget. [Tested checkpoint](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4/tree/2dcbb0bfb2aa3144d979d588ed01c97732aa5bee)

The Spark build runs on Linux aarch64. Configure Rust, CUDA Toolkit 13.0 and a native operator set built for GB10, then run the commands from the Ferrum source directory. [Build the CUDA native operator set](native-operators/cuda/README.md)

```sh
export FERRUM_NATIVE_OPERATOR_SET_LOCK=/path/to/native-operator-set.lock.json
CUDA_COMPUTE_CAP=121 cargo build --release --locked -p ferrum-cli --bin ferrum --features cuda
export PATH="${CARGO_TARGET_DIR:-$PWD/target}/release:$PATH"

model=/path/to/Qwen4-35B-A3B-NVFP4
ferrum run "$model" --backend cuda --max-model-len 2048 --max-num-seqs 1 \
  --max-num-batched-tokens 512 --runtime-memory-budget-bytes 34359738368 \
  --disable-thinking --temperature 0 --max-tokens 32 --prompt 'What is 2 + 2?'

ferrum serve "$model" --backend cuda --served-model-name Qwen/Qwen4-35B-A3B \
  --max-model-len 2048 --max-num-batched-tokens 2048 --max-num-seqs 32 \
  --runtime-memory-budget-bytes 34359738368 --no-enable-prefix-caching --port 8000
```

For a GB10 build with the optional GDN prefill package, both commands accept `--numerical-profile qwen4.modelopt-nvfp4.bf16.gdn-prefill-bf16`. This profile uses BF16 for the long-prompt GDN scan and retains FP32 recurrent state. [Build the optional GDN package](crates/ferrum-kernels/native/flashinfer-gdn-prefill/README.md)

The final Spark build `ef4e86b41` completed 512/512 valid ShareGPT requests across C1, C8, C16 and C32, with two rounds per tier using the optional BF16 GDN profile. At C32, effective output throughput was 277.1 / 298.5 tokens/s for Ferrum and 258.8 / 284.7 for vLLM. Ferrum's P95 time per visible output token was 107.8 / 103.5 ms, versus 98.1 / 96.4 ms for vLLM. Full latency parity remains open. The same service passed text extraction, tool calling and ordered video-frame checks. [Spark results and measurement method](docs/goal-qwen4-35b-a3b-spark.zh.md)

For scheduling experiments, `--prefill-decode-execution single-short-prefill` combines one complete new prompt of at most 128 tokens with active decodes. The default is `split`.

### Image Generation & Editing

Supports **Qwen-Image-2.1-Turbo** (up to 10 ordered PNG references on Linux CUDA and Apple Silicon Metal) and **P-H3-Image** (up to 8 ordered references with continuous batching on Linux CUDA SM89/SM120). Open `http://127.0.0.1:8000/playground` after starting an image server.

```sh
# Qwen-Image-2.1-Turbo (Linux CUDA FP8 text encoder + DiT, requires cuDNN 9)
ferrum serve /path/to/Qwen-Image-2.1-Turbo --backend cuda \
  --image-precision fp8_linear_experimental_v1 \
  --served-model-name qwen-image --port 8000

# P-H3-Image (Comfy W4A8 + INT8 VAE + native prompt expansion)
ferrum serve --image-config p-h3-image-cuda.json --served-model-name P-H3-Image --port 8000
```

| Endpoint | Input |
|---|---|
| `POST /v1/images/generations` | JSON text prompt (returns `b64_json` PNG) |
| `POST /v1/images/edits` | Multipart prompt + repeated `image[]` PNG references in order (e.g. character, then pose) |

See the [image guide](docs/image-generation.md) for [P-H3 CUDA setup](docs/image-generation.md#p-h3-setup), [P-H3 config](crates/ferrum-cli/examples/config/p-h3-image-cuda.json), 16 GiB M4 Mac Metal GGUF setup, and Qwen CUDA LoRA.

### Video Generation (FastH3-Omni)

Native `FastVideo/FastH3-Omni-NVFP4-QAD` audio-video generation on Linux CUDA (RTX 5090) with image, video, and audio references, asynchronous `/v1/videos` jobs, and step-boundary continuous batching:

```sh
# CLI generation (5 s / 480p / 24 fps with synchronized audio)
ferrum run --video-config fast-h3-rtx5090-ref2va.json \
  --reference image=reference.png \
  --prompt 'The person in <Picture 1> turns toward the lake.' \
  --width 832 --height 480 --num-frames 124 --fps 24 --seed 1101 \
  --output clip.mp4

# Async HTTP server (/v1/videos)
ferrum serve --video-config fast-h3-rtx5090-ref2va.json --port 8000
```

See the [video guide](docs/video-generation.md) for [dependencies](docs/video-generation.md#setup), the [RTX 5090 preset](crates/ferrum-cli/examples/config/fast-h3-rtx5090-ref2va.json), and qualified limits. Direct directory startup without a JSON preset is tracked in [#528](https://github.com/sizzlecar/ferrum-infer-rs/issues/528).

## Performance

All comparisons below use the same RTX 5090, identical source weights, and pinned workloads.

### Text · Qwen3.5-4B Q4_K_M vs llama.cpp

Same-session ShareGPT comparison (Ferrum v0.19.1 candidate with automatic Q6 prefill acceleration vs llama.cpp b12069; 64 requests × 2 repeats per cell, capacity 32, F16 KV, both passing P99 limits TTFT ≤500 ms, TPOT ≤50 ms, visible SSE ITL ≤100 ms; [details](https://github.com/sizzlecar/ferrum-infer-rs/pull/514)):

| Concurrency | TTFT P50 (Ferrum / llama.cpp) | TTFT P99 (Ferrum / llama.cpp) | Output tok/s (Ferrum / llama.cpp) |
|---:|---:|---:|---:|
| C8 | 47.23 / 56.70 ms | 153.78 / 196.50 ms | **1,044.50** / 713.66 (**1.46×**) |
| C16 | 50.31 / 71.05 ms | 217.37 / 378.88 ms | **1,524.61** / 824.84 (**1.85×**) |

### Video · FastH3-Omni NVFP4 vs FastVideo

Paired 480p 5-second (124-frame, 24 fps, 36L decoder + audio) runs on RTX 5090 with 29 GiB capacity across 3 paired repetitions (24/24 valid outputs; all Ferrum cells met P99 ≤120 s; [evidence](docs/goal-fast-h3-video-5090.zh.md#9-当前进度与下一步)):

| Measurement | Ferrum (3-run range) | FastVideo (3-run range) | Paired Ratio (95% CI) |
|---|---:|---:|---:|
| C1 median latency | **55.02–55.88 s** | 80.39–83.18 s | **0.677×** (`[0.651, 0.703]`, **-32.3%**) |
| C2 throughput (continuous batching) | **1.043–1.050 clips/min** | 0.714–0.740 clips/min | **1.437×** (`[1.367, 1.511]`, **+43.7%**) |

### Image · P-H3-Image 2720×1536 Editing

RTX 5090 (W4A8 DiT/text encoder, INT8 VAE, F16 prompt expansion, 8 steps, capacity 8; 8/8 succeeded in both runs with P99 ≤120 s; [evidence](docs/performance-rtx5090-p-h3-20261111.md)):

| Workload | End-to-End Time (2 runs) | Throughput | Latency P50 / P99 |
|---|---:|---:|---:|
| C1 (1 reference) | 26.94 / 23.65 s | — | 26.94 / 23.65 s |
| C8 (8 distinct references) | 119.13 / 118.40 s | **4.03 / 4.05 images/min** | 87.24 / 118.76 s; 86.38 / 118.08 s |

<details>
<summary><strong>Full RTX 5090 model matrix, GPT-OSS details, SLO formulation & caveats</strong></summary>

#### Earlier RTX 5090 Text Comparisons (Ferrum / Reference)

| Model / source weights | Ferrum version | Reference | C8 tok/s | C16 tok/s | SLO: C8 / C16 |
|---|---|---|---:|---:|---|
| Qwen3.5-4B · Q4_K_M | 0.18.3 | llama.cpp | 960.8 / 634.7 | 1294.8 / 729.4 | pass / Ferrum ITL fail |
| Qwen3.5-9B · Q4_K_M | 0.18.3 | llama.cpp | 731.6 / 550.5 | 942.0 / 654.7 | pass / Ferrum ITL fail |
| Qwen3.5-4B · BF16 | 0.18.3 | vLLM | 840.0 / 684.6 | 1306.8 / 1153.9 | pass / pass |
| Qwen3.5-9B · BF16 | 0.18.3 | vLLM | 563.4 / 508.2 | 875.0 / 864.3 | pass / pass |
| Qwen3-30B-A3B · GPTQ INT4 | 0.18.3 | vLLM | 630.5 / 824.0 | 848.8 / 1263.7 | pass / pass |
| Qwen3.5-35B-A3B · GPTQ INT4 | 0.18.3 | vLLM | 717.6 / 625.6 | 978.3 / 947.4 | pass / vLLM ITL fail |
| GPT-OSS-20B · MXFP4 | 0.18.4 R11 | vLLM | 890.9–892.3 / 819.8 | 1383.5–1385.9 / 1429.8 | pass / pass |
| Qwen3.8-27B · UD-Q4_K_M | 0.13 candidate | llama.cpp | 356.42 / 291.60 | 535.51 / 377.41 | both fail / both fail |
| Qwen3.8-27B · CT INT4 | 0.13 candidate | vLLM | 374.32 / 447.06 | 654.04 / 733.86 | Ferrum fails / both fail |

Notes: P99 limits for 4B/9B/30B/35B/GPT-OSS are TTFT 2000 ms, TPOT 50 ms, visible SSE ITL 100 ms (64 req × 2 repeats; GPT-OSS uses 32 req × 2 fresh processes; 27B uses 200 req × 2 with stricter SLOs). In BF16-source and 35B comparisons, Ferrum uses F16 activations/KV while vLLM uses BF16. Qwen3-30B GPTQ remains behind vLLM; small pooled leads on 9B BF16 and 35B reverse across repeats and do not establish a stable advantage. Full evidence: [4B/9B/30B/35B](docs/performance-rtx5090-popular-models-20261101.md) · [GPT-OSS](docs/performance-rtx5090-gpt-oss-20261102.md) · [27B](docs/performance-popular-models-p0.zh.md).

#### GPT-OSS-20B MXFP4 Latency & Resource Details (v0.18.4 R11 vs vLLM 0.31.0)

Latencies are **P50 / P99 (ms)**; natural EOS up to 512 output tokens, 32/32 succeeded per cell:

| Concurrency | Engine / Process | Output tok/s | TTFT | TPOT | SSE ITL |
|---:|---|---:|---:|---:|---:|
| 8 | Ferrum R11 #1 | 890.93 | 155.70 / 227.27 | 8.17 / 8.62 | 8.00 / 14.38 |
| 8 | Ferrum R11 #2 | 892.30 | 157.81 / 226.31 | 8.21 / 8.61 | 7.95 / 13.02 |
| 8 | vLLM 0.31.0 | 819.77 | 94.75 / 387.13 | 8.71 / 8.96 | 8.16 / 33.00 |
| 16 | Ferrum R11 #1 | 1383.53 | 346.93 / 462.27 | 10.00 / 10.29 | 9.88 / 11.73 |
| 16 | Ferrum R11 #2 | 1385.86 | 340.35 / 444.62 | 10.10 / 10.39 | 9.89 / 12.27 |
| 16 | vLLM 0.31.0 | 1429.75 | 174.08 / 183.29 | 10.14 / 10.38 | 9.47 / 34.24 |

Whole-sweep peak VRAM / process RSS: Ferrum **15.98–16.17 / 1.18–1.19 GiB**; vLLM **29.94 / 3.15 GiB** (vLLM preallocates KV and reports EngineCore RSS only, so this is not a direct memory-efficiency ratio). C16 TTFT remains higher than vLLM.

#### Optimization Objective & Sampling Rules

Fix hardware, model, and output policy; optimize execution policy $\pi\in\Pi$:

$$
\max_{\pi\in\Pi}\;\frac{N_{\mathrm{out}}(\pi;W,T)}{T}
\quad\text{s.t.}\quad
Q_{p_k}\!\left(L_k(\pi;W,T)\right)\le S_k\;\;(\forall k\in\{\mathrm{TTFT},\mathrm{TPOT},\mathrm{ITL}\}),\quad
C(\pi;W,T)\ge\rho
$$

$W$ is the fixed request schedule over window $T$; $N_{\mathrm{out}}$ counts valid output tokens completed by cutoff; $L_k$ includes queueing and missing latency samples never pass; rejected, failed, timed-out, and unfinished requests remain in the completion-rate denominator $C$. Small engineering samples do not certify long-horizon production tail SLOs; candidate measurements precede final release packaging. See [sampling rules](docs/performance-rtx5090-gpt-oss-20261102.md).

</details>

## Supported Scope

| Scope | Models, Formats & Backend Limits |
|---|---|
| Text architectures | Llama, Mistral, Qwen2, Qwen3 dense/MoE, Qwen3.5 hybrid dense/MoE, Qwen4-35B-A3B (CUDA), Gemma 3 text |
| Weight formats | GGUF (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`), SafeTensors |
| CUDA quantization | Selected paths: GPTQ INT4, compressed-tensors INT4, block-FP8; Gemma 4 CT W4A16; GPT-OSS MXFP4; Qwen4 ModelOpt mixed NVFP4/MXFP8 with host FP8 PLE |
| Multimodal chat input | Qwen4-35B-A3B on DGX Spark CUDA, validated with ordered images and video color-sequence questions |
| PQ2_0 | Complete-model validation on Metal; CUDA operator coverage only |
| Images | Qwen-Image-2.1-Turbo (CUDA & Metal, up to 10 refs); P-H3-Image (Linux CUDA SM89/SM120, up to 8 refs) |
| Video | FastH3-Omni-NVFP4-QAD (Linux CUDA RTX 5090; image/video/audio refs, H.264/AAC MP4) |

Support depends on the architecture, format, and backend combination; text support does not imply vision support, and CPU is a compatibility backend. See the [validation catalog](docs/release-regression-catalog.md). Embedding, ASR, TTS, and legacy execution APIs are retired ([migration notes](https://github.com/sizzlecar/ferrum-infer-rs/pull/441)).

## Documentation

- [OpenAI API compatibility](docs/openai-api-compatibility.md) · [Agent serving (tools & JSON schema)](docs/agent-serving.md)
- [Image generation & editing](docs/image-generation.md) · [FastH3 video generation](docs/video-generation.md)
- [Caching](docs/cache-product.md) · [Numerical profiles](docs/numerical-execution.zh.md) · [Release validation catalog](docs/release-regression-catalog.md)

## Project

Ferrum is built with heavy AI-assisted development, enforced by 8,600+ Rust tests, byte-level/ULP numerical checks, paired same-hardware benchmarks, and production image-serving traffic on NVIDIA L20. Internal Rust APIs are still evolving; bug reports with hardware details and reproducible workloads are welcome.

Thanks to [vLLM](https://github.com/vllm-project/vllm) and [llama.cpp](https://github.com/ggml-org/llama.cpp) for reference implementations and inspiration. Component licenses are preserved.
