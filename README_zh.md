<p align="center">
  <a href="https://ferrum.pandaailabs.com/zh/">
    <img src="assets/brand/ferrum-lockup.svg" alt="Ferrum — Rust 原生大模型服务" width="480">
  </a>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="#安装">安装</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#性能">性能</a> ·
  <a href="https://github.com/sizzlecar/ferrum-infer-rs/releases">发布版本</a> ·
  <a href="LICENSE">MIT</a>
</p>

# Ferrum

**一个 Rust 二进制完成文本、图像与视频推理，无 Python 运行时依赖。**

Ferrum 支持 Apple Silicon（Metal）、NVIDIA CUDA（SM89/SM120）和 CPU，提供 CLI、OpenAI 兼容 HTTP API 以及内置 `/playground` 页面；面向延迟 SLO 约束下的高吞吐服务，覆盖文本 LLM、多参考图编辑与音视频 DiT 的连续批处理，目前已在 NVIDIA L20 承担线上兜底生图流量。

- **单二进制、零 Python**：macOS / Linux / Windows 一行命令安装；纯文本场景不需要 cuDNN 或 FFmpeg。
- **高并发文本服务**：RTX 5090 上 Qwen3.5-4B Q4_K_M 在 C16 达到 **1,525 tok/s（1.85× llama.cpp）**；GPT-OSS-20B MXFP4 在 C8 达到 **892 tok/s（vLLM 的 108.8%）**。
- **原生图像生成与多图编辑**：支持 **Qwen-Image-2.1-Turbo**（最多 10 张有序参考图，Linux CUDA FP8 及 **16 GiB M4 Mac Metal** 1024×1024）和 **P-H3-Image**（最多 8 张参考图，2720×1536 连续批处理）。
- **原生音视频生成与步边界连续批处理**：**FastH3-Omni-NVFP4** 在 RTX 5090 同机配对实测中，C1 中位延迟比 FastVideo 低 **32.3%**，C2 吞吐高 **43.7%**。

<p align="center">
  <img src="assets/benchmarks/rtx5090-highlights.svg" alt="Ferrum RTX 5090 同机配对基准对比：对比 llama.cpp、vLLM 与 FastVideo" width="880">
</p>

## 安装

macOS Apple Silicon / Linux x86_64：

```sh
curl -fsSL https://ferrum.pandaailabs.com/install.sh | sh
```

Windows x64（PowerShell）：

```powershell
irm https://ferrum.pandaailabs.com/install.ps1 | iex
```

安装脚本会校验发布包哈希。安装后打开新终端，再次执行即可升级。

| 平台 | 后端 |
|---|---|
| macOS Apple Silicon | Metal |
| Linux / WSL x86_64 | CUDA SM89 或 SM120；CPU 回退 |
| Windows x64 | CUDA SM89；CPU 回退 |

遇到不支持或混合 GPU 架构时自动回退 CPU。CUDA 需要匹配的 NVIDIA 驱动，详见[运行环境要求](docs/release-regression.md#prepare-the-candidate)。

## 快速开始

### 文本生成（LLM）

```sh
# 终端对话（首次运行自动下载权重）
ferrum run qwen3.5:4b-q4_k_m --disable-thinking

# OpenAI 兼容 HTTP 服务
ferrum serve --model qwen3.5:4b-q4_k_m \
  --served-model-name ferrum --disable-thinking --port 8000
```

将客户端 API 地址设为 `http://127.0.0.1:8000/v1`，模型名填 `ferrum`。执行策略与容量按可用硬件内存自动适配，显式参数优先。支持 Chat Completions、无状态 Responses、SSE 流式输出、工具调用和严格 JSON Schema（[API 兼容说明](docs/openai-api-compatibility.md)）。

可选鉴权：支持 `--api-key KEY`、`FERRUM_API_KEY` 环境变量或 `[server] api_key = "KEY"`，统一覆盖文本、图像和视频接口；`/health` 与 `/playground` 静态资源保持公开。

#### 在 DGX Spark 上运行 Qwen4-35B-A3B

`Qwen/Qwen4-35B-A3B` 已在单颗 GB10 上运行，使用 42.5 GiB 的 ModelOpt SafeTensors 混合精度权重。路由专家采用 NVFP4，注意力投影采用 MXFP8。Ferrum 从主机内存读取 19.1 GiB 的 FP8 逐层嵌入（PLE）表。以下命令将设备执行预算设为 32 GiB。[实测权重](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4/tree/2dcbb0bfb2aa3144d979d588ed01c97732aa5bee)

Spark 使用 Linux aarch64 源码构建。配置 Rust、CUDA Toolkit 13.0 和为 GB10 构建的原生算子集后，在 Ferrum 仓库根目录运行。[CUDA 原生算子集构建说明](native-operators/cuda/README.md)

```sh
export FERRUM_NATIVE_OPERATOR_SET_LOCK=/path/to/native-operator-set.lock.json
CUDA_COMPUTE_CAP=121 cargo build --release --locked -p ferrum-cli --bin ferrum --features cuda
export PATH="${CARGO_TARGET_DIR:-$PWD/target}/release:$PATH"

model=/path/to/Qwen4-35B-A3B-NVFP4
ferrum run "$model" --backend cuda --max-model-len 2048 --max-num-seqs 1 \
  --max-num-batched-tokens 512 --runtime-memory-budget-bytes 34359738368 \
  --disable-thinking --temperature 0 --max-tokens 32 --prompt '2 加 2 等于多少？'

ferrum serve "$model" --backend cuda --served-model-name Qwen/Qwen4-35B-A3B \
  --max-model-len 2048 --max-num-batched-tokens 2048 --max-num-seqs 32 \
  --runtime-memory-budget-bytes 34359738368 --no-enable-prefix-caching --port 8000
```

构建时加入 GB10 的可选 GDN 预填充算子包后，以上两条命令均可指定 `--numerical-profile qwen4.modelopt-nvfp4.bf16.gdn-prefill-bf16`。这一配置对长提示的 GDN 扫描使用 BF16，递推状态使用 FP32。[可选 GDN 算子包的构建方法](crates/ferrum-kernels/native/flashinfer-gdn-prefill/README.md)

最终 Spark 构建 `ef4e86b41` 使用可选 BF16 GDN 配置，在 C1、C8、C16、C32 每档两轮 ShareGPT 中完成 512/512 条有效请求。C32 两轮有效输出吞吐为 Ferrum 277.1 / 298.5、vLLM 258.8 / 284.7 tok/s。Ferrum 每个可见输出 token 的 P95 耗时为 107.8 / 103.5 毫秒，vLLM 为 98.1 / 96.4 毫秒。延迟全面打平仍待完成。同一服务通过了文本提取、工具调用及有序视频帧检查。[Spark 实测与测量口径](docs/goal-qwen4-35b-a3b-spark.zh.md)

调度实验可指定 `--prefill-decode-execution single-short-prefill`，将一条完整且不超过 128 token 的新提示与已有解码合批。默认配置为 `split`。

### 图像生成与编辑

支持 **Qwen-Image-2.1-Turbo**（Linux CUDA 与 Apple Silicon Metal，最多 10 张有序 PNG 参考图）及 **P-H3-Image**（Linux CUDA SM89/SM120，最多 8 张有序参考图与连续批处理）。启动图像服务后可直接访问 `http://127.0.0.1:8000/playground`。

```sh
# Qwen-Image-2.1-Turbo（Linux CUDA FP8 文本编码器与 DiT，需 cuDNN 9）
ferrum serve /path/to/Qwen-Image-2.1-Turbo --backend cuda \
  --image-precision fp8_linear_experimental_v1 \
  --served-model-name qwen-image --port 8000

# P-H3-Image（Comfy W4A8 + INT8 VAE + 原生提示词扩写）
ferrum serve --image-config p-h3-image-cuda.json --served-model-name P-H3-Image --port 8000
```

| 接口 | 输入 |
|---|---|
| `POST /v1/images/generations` | JSON 文本提示词（返回 `b64_json` PNG） |
| `POST /v1/images/edits` | Multipart 提示词 + 按顺序重复传入的 `image[]` PNG 参考图（如人物图、姿势图） |

[P-H3 运行库安装](docs/image-generation.md#p-h3-setup)、[CUDA 配置示例](crates/ferrum-cli/examples/config/p-h3-image-cuda.json)、16 GiB M4 Mac Metal GGUF 配置及 Qwen CUDA LoRA 见[图像使用指南](docs/image-generation.md)。

### 视频生成（FastH3-Omni）

在 Linux CUDA（RTX 5090）上原生运行 `FastVideo/FastH3-Omni-NVFP4-QAD` 音视频联合生成，支持图片/视频/音频有序参考、异步 `/v1/videos` 作业与去噪步边界连续批处理：

```sh
# CLI 生成（5 秒 / 480p / 24 fps 含同步音频）
ferrum run --video-config fast-h3-rtx5090-ref2va.json \
  --reference image=reference.png \
  --prompt 'The person in <Picture 1> turns toward the lake.' \
  --width 832 --height 480 --num-frames 124 --fps 24 --seed 1101 \
  --output clip.mp4

# 异步 HTTP 服务（/v1/videos）
ferrum serve --video-config fast-h3-rtx5090-ref2va.json --port 8000
```

[系统依赖](docs/video-generation.md#setup)、[RTX 5090 预设配置](crates/ferrum-cli/examples/config/fast-h3-rtx5090-ref2va.json)与实测边界见[视频使用指南](docs/video-generation.md)。直接传模型目录启动 P-H3 / FastH3 的支持由 [#528](https://github.com/sizzlecar/ferrum-infer-rs/issues/528) 跟踪。

## 性能

以下对照均在同一张 RTX 5090、相同源权重和固定工作负载下完成。

### 文本 · Qwen3.5-4B Q4_K_M 对比 llama.cpp

同场 ShareGPT 对照（Ferrum v0.19.1 候选版，自动启用 Q6 prefill 加速，对比 llama.cpp b12069；每格 64 请求 × 2 轮，服务容量 32，F16 KV；双方均满足 P99 门限 TTFT ≤500 ms、TPOT ≤50 ms、可见 SSE ITL ≤100 ms；[完整记录](https://github.com/sizzlecar/ferrum-infer-rs/pull/514)）：

| 并发 | TTFT P50（Ferrum / llama.cpp） | TTFT P99（Ferrum / llama.cpp） | 输出吞吐 tok/s（Ferrum / llama.cpp） |
|---:|---:|---:|---:|
| C8 | 47.23 / 56.70 ms | 153.78 / 196.50 ms | **1,044.50** / 713.66 (**1.46×**) |
| C16 | 50.31 / 71.05 ms | 217.37 / 378.88 ms | **1,524.61** / 824.84 (**1.85×**) |

### 视频 · FastH3-Omni NVFP4 对比 FastVideo

同机 RTX 5090、29 GiB 预算下 480p 5 秒（124 帧、24 fps、36 层解码器 + 同步音频）三轮配对实测（24/24 有效产物，Ferrum 全部六格满足 P99 ≤120 秒；[证据与限制](docs/goal-fast-h3-video-5090.zh.md#9-当前进度与下一步)）：

| 指标 | Ferrum（三轮范围） | FastVideo（三轮范围） | 配对比值（95% 置信区间） |
|---|---:|---:|---:|
| C1 中位耗时 | **55.02–55.88 秒** | 80.39–83.18 秒 | **0.677×**（`[0.651, 0.703]`，**-32.3%**） |
| C2 有效吞吐（连续批处理） | **1.043–1.050 视频/分钟** | 0.714–0.740 视频/分钟 | **1.437×**（`[1.367, 1.511]`，**+43.7%**） |

### 图像 · P-H3-Image 2720×1536 编辑

RTX 5090（W4A8 DiT/文本编码器、INT8 VAE、F16 提示词扩写、8 步、容量 8；两轮 8/8 成功且 P99 ≤120 秒；[详细证据](docs/performance-rtx5090-p-h3-20261111.md)）：

| 负载 | 两轮端到端耗时 | 输出吞吐 | 请求延迟 P50 / P99 |
|---|---:|---:|---:|
| C1（单参考图） | 26.94 / 23.65 秒 | — | 26.94 / 23.65 秒 |
| C8（8 个不同参考图任务） | 119.13 / 118.40 秒 | **4.03 / 4.05 张/分钟** | 87.24 / 118.76 秒；86.38 / 118.08 秒 |

<details>
<summary><strong>完整 RTX 5090 热门模型对照表、GPT-OSS 细项与 SLO 评测口径</strong></summary>

#### 历史 RTX 5090 文本对照（每格为 Ferrum / 对照）

| 模型 / 源权重 | 实测版本 | 对照 | C8 tok/s | C16 tok/s | SLO：C8 / C16 |
|---|---|---|---:|---:|---|
| Qwen3.5-4B · Q4_K_M | 0.18.3 | llama.cpp | 960.8 / 634.7 | 1294.8 / 729.4 | 通过 / Ferrum ITL 超限 |
| Qwen3.5-9B · Q4_K_M | 0.18.3 | llama.cpp | 731.6 / 550.5 | 942.0 / 654.7 | 通过 / Ferrum ITL 超限 |
| Qwen3.5-4B · BF16 | 0.18.3 | vLLM | 840.0 / 684.6 | 1306.8 / 1153.9 | 通过 / 通过 |
| Qwen3.5-9B · BF16 | 0.18.3 | vLLM | 563.4 / 508.2 | 875.0 / 864.3 | 通过 / 通过 |
| Qwen3-30B-A3B · GPTQ INT4 | 0.18.3 | vLLM | 630.5 / 824.0 | 848.8 / 1263.7 | 通过 / 通过 |
| Qwen3.5-35B-A3B · GPTQ INT4 | 0.18.3 | vLLM | 717.6 / 625.6 | 978.3 / 947.4 | 通过 / vLLM ITL 超限 |
| GPT-OSS-20B · MXFP4 | 0.18.4 R11 | vLLM | 890.9–892.3 / 819.8 | 1383.5–1385.9 / 1429.8 | 通过 / 通过 |
| Qwen3.8-27B · UD-Q4_K_M | 0.13 候选 | llama.cpp | 356.42 / 291.60 | 535.51 / 377.41 | 双方未达标 / 双方未达标 |
| Qwen3.8-27B · CT INT4 | 0.13 候选 | vLLM | 374.32 / 447.06 | 654.04 / 733.86 | Ferrum 未达标 / 双方未达标 |

说明：4B/9B/30B/35B/GPT-OSS 的 P99 门限为 TTFT 2000 ms、TPOT 50 ms、可见 SSE ITL 100 ms（64 请求 × 2 轮；GPT-OSS 为 32 请求 × 2 独立进程；27B 为 200 请求 × 2 轮并采用更严格 SLO）。BF16 源权重与 35B 组中 Ferrum 使用 F16 激活/KV，vLLM 使用 BF16。Qwen3-30B GPTQ 仍落后于 vLLM；9B BF16 和 35B 的小幅领先在轮次间会反转，不宣称稳定优势。完整证据：[4B / 9B / 30B / 35B](docs/performance-rtx5090-popular-models-20261101.zh.md) · [GPT-OSS](docs/performance-rtx5090-gpt-oss-20261102.zh.md) · [27B](docs/performance-popular-models-p0.zh.md)。

#### GPT-OSS-20B MXFP4 延迟与资源明细（v0.18.4 R11 对比 vLLM 0.31.0）

延迟为 **P50 / P99（ms）**，自然 EOS、最多输出 512 token，每格 32/32 成功：

| 并发 | 引擎 / 独立进程 | 输出 tok/s | TTFT | TPOT | SSE ITL |
|---:|---|---:|---:|---:|---:|
| 8 | Ferrum R11 #1 | 890.93 | 155.70 / 227.27 | 8.17 / 8.62 | 8.00 / 14.38 |
| 8 | Ferrum R11 #2 | 892.30 | 157.81 / 226.31 | 8.21 / 8.61 | 7.95 / 13.02 |
| 8 | vLLM 0.31.0 | 819.77 | 94.75 / 387.13 | 8.71 / 8.96 | 8.16 / 33.00 |
| 16 | Ferrum R11 #1 | 1383.53 | 346.93 / 462.27 | 10.00 / 10.29 | 9.88 / 11.73 |
| 16 | Ferrum R11 #2 | 1385.86 | 340.35 / 444.62 | 10.10 / 10.39 | 9.89 / 12.27 |
| 16 | vLLM 0.31.0 | 1429.75 | 174.08 / 183.29 | 10.14 / 10.38 | 9.47 / 34.24 |

整轮峰值显存 / 进程 RSS：Ferrum 为 **15.98–16.17 / 1.18–1.19 GiB**，vLLM 为 **29.94 / 3.15 GiB**（vLLM 预分配 KV 且仅统计 EngineCore RSS，不能直接推导内存效率倍数）。C16 首字延迟仍高于 vLLM。

#### 优化目标与采样口径

固定硬件、模型和输出策略，优化执行策略 $\pi\in\Pi$：

$$
\max_{\pi\in\Pi}\;\frac{N_{\mathrm{out}}(\pi;W,T)}{T}
\quad\text{s.t.}\quad
Q_{p_k}\!\left(L_k(\pi;W,T)\right)\le S_k\;\;(\forall k\in\{\mathrm{TTFT},\mathrm{TPOT},\mathrm{ITL}\}),\quad
C(\pi;W,T)\ge\rho
$$

$W$ 为固定请求集与到达时序，$T$ 为固定窗口，$N_{\mathrm{out}}$ 为截止前成功完成请求的有效输出 token 数；TTFT 含排队时间，缺失延迟样本不算达标；拒绝、失败、超时和未完成请求保留在完成率分母 $C$ 中。小样本工程测量不代表长期生产尾延迟承诺，候选版实测早于最终发行包构建。详见[采样口径](docs/performance-rtx5090-gpt-oss-20261102.zh.md)。

</details>

## 支持范围

| 范围 | 模型、格式与后端限制 |
|---|---|
| 文本架构 | Llama、Mistral、Qwen2、Qwen3 dense/MoE、Qwen3.5 hybrid dense/MoE、Qwen4-35B-A3B（CUDA）、Gemma 3 文本 |
| 权重格式 | GGUF（`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`）、SafeTensors |
| CUDA 量化 | 部分模型路径支持 GPTQ INT4、compressed-tensors INT4、block-FP8；Gemma 4 CT W4A16；GPT-OSS MXFP4；Qwen4 ModelOpt 混合 NVFP4/MXFP8，主存 FP8 PLE |
| 多模态对话输入 | Qwen4-35B-A3B（DGX Spark CUDA），已验证图片顺序和视频颜色时序问答 |
| PQ2_0 | Metal 已验证完整模型；CUDA 仅有算子覆盖 |
| 图像 | Qwen-Image-2.1-Turbo（CUDA 与 Metal，最多 10 参考图）；P-H3-Image（Linux CUDA SM89/SM120，最多 8 参考图） |
| 视频 | FastH3-Omni-NVFP4-QAD（Linux CUDA RTX 5090；支持图/视/音参考，H.264/AAC MP4） |

支持范围取决于架构、格式与后端组合；文本支持不代表视觉支持，CPU 为兼容后端。已验证组合见[回归目录](docs/release-regression-catalog.md)。Embedding、ASR、TTS 与旧执行 API 已退役（[迁移说明](https://github.com/sizzlecar/ferrum-infer-rs/pull/441)）。

## 文档

- [OpenAI API 兼容说明](docs/openai-api-compatibility.md) · [Agent 服务（工具调用与结构化输出）](docs/agent-serving.md)
- [图像生成与编辑指南](docs/image-generation.md) · [FastH3 视频生成指南](docs/video-generation.md)
- [缓存说明](docs/cache-product.md) · [数值执行策略](docs/numerical-execution.zh.md) · [发布回归目录](docs/release-regression-catalog.md)

## 项目

Ferrum 重度采用 AI 辅助开发，通过 8,600+ 项 Rust 测试、逐字节/ULP 数值校验、同机配对基准和 NVIDIA L20 线上生图流量保障交付质量。内部 Rust API 仍在演进，欢迎附带硬件环境与可复现负载提交 Issue 或贡献代码。

感谢 [vLLM](https://github.com/vllm-project/vllm) 与 [llama.cpp](https://github.com/ggml-org/llama.cpp) 的实现参考与启发，相关组件许可证随分发保留。
