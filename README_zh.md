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

Unix 安装器在 CDN 下载失败后会自动尝试 GitHub。两次都失败时，按提示检查各自的文件名、来源和错误。下载超时或单个镜像返回 404 都不足以判断正式版本缺包。可以重试原命令，也可以将管道后的命令换成 `sh -s -- --version VERSION --release-base-url https://mirror.example/releases`，填入实际版本号和可信镜像地址。镜像需按 `vVERSION/<文件名>` 提供安装包和两份校验文件。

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

#### DGX Spark 上的 Qwen4-35B-A3B

在 GB10 上用 CUDA 13.0 编译，加载 NVFP4 权重。[构建步骤](docs/goal-qwen4-35b-a3b-spark.zh.md#spark-build) · [模型权重](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4/tree/2dcbb0bfb2aa3144d979d588ed01c97732aa5bee)

```sh
ferrum serve /path/to/Qwen4-35B-A3B-NVFP4 --backend cuda \
  --served-model-name Qwen/Qwen4-35B-A3B --max-model-len 2048 \
  --max-num-seqs 32 --max-num-batched-tokens 2048 --runtime-memory-budget-bytes 34359738368
```

Spark 上 C32 有效吞吐为 277–298 tok/s，vLLM 为 259–285。可见 token 耗时 P95 为 104–108 ms，vLLM 为 96–98 ms。[实测详情](docs/goal-qwen4-35b-a3b-spark.zh.md)

### 图像生成与编辑

支持 **Qwen-Image-2.1-Turbo**（Linux CUDA 与 Apple Silicon Metal，最多 10 张有序 PNG 参考图）及 **P-H3-Image**（Linux CUDA SM89/SM120，最多 8 张有序参考图与连续批处理）。启动图像服务后可直接访问 `http://127.0.0.1:8000/playground`。

```sh
# Qwen-Image-2.1-Turbo（Linux CUDA FP8 文本编码器与 DiT，需 cuDNN 9）
ferrum serve /path/to/Qwen-Image-2.1-Turbo --backend cuda \
  --image-precision fp8_linear_experimental_v1 \
  --served-model-name qwen-image --port 8000

# RTX 5090 上的 P-H3。把 P-H3-Image-Comfy 放在 P-H3-Image 的同级目录。
ferrum doctor /models/P-H3-Image
ferrum run /models/P-H3-Image --prompt "A yellow mug on a wooden table" \
  --width 1024 --height 1024 --output mug.png
ferrum serve /models/P-H3-Image --port 8000
```

把含有 `modular_model_index.json` 和提示词扩写资源的主目录传给 Ferrum。它会从同级目录读取 Comfy W4A8 文本编码器和 DiT，以及 INT8 VAE。服务启动后，在 Playground 中上传 `mug.png`，试试把杯子改成蓝色。

`doctor` 只读检查模型文件、运行库和可用内存。实际显存预算和并发上限在启动时显示，每批能接收的请求数还取决于分辨率和参考图。权重分散存放或需要自定义 SM89 预算时，按[示例](crates/ferrum-cli/examples/config/p-h3-image-cuda.json)修改路径和容量，再用 `ferrum serve --image-config p-h3-image-cuda.json` 启动。

| 接口 | 输入 |
|---|---|
| `POST /v1/images/generations` | JSON 文本提示词（返回 `b64_json` PNG） |
| `POST /v1/images/edits` | Multipart 提示词 + 按顺序重复传入的 `image[]` PNG 参考图（如人物图、姿势图） |

[P-H3 运行库安装及目录结构](docs/image-generation.md#p-h3-setup)、16 GiB M4 Mac Metal GGUF 配置及 Qwen CUDA LoRA 见[图像使用指南](docs/image-generation.md)。

### 在 RTX 5090 上生成视频

使用 Linux SM120 构建，准备 CUDA 12、对应的 cuDNN 9，以及支持 libx264 和 AAC 的 FFmpeg。输入视频还需要 ffprobe。单卡上每次只启动一个服务。FastH3 按本地模型元数据识别，至少需要一张参考图或一段视频。

```sh
ferrum doctor /models/FastH3-Omni-NVFP4-QAD
ferrum run /models/FastH3-Omni-NVFP4-QAD \
  --reference image=mug.png \
  --prompt 'The camera slowly approaches the mug in <Picture 1>.' \
  --width 832 --height 480 --num-frames 124 --fps 24 --seed 1101 \
  --output clip.mp4

# 异步 HTTP 服务（/v1/videos）
ferrum serve /models/FastH3-Omni-NVFP4-QAD --port 8000
```

Wan-Animate-2 从共享模型根目录读取[四个组件](docs/wan-animate-2.md#set-up-the-model)。显式选择预设，再传入角色图和驱动视频。

```sh
ferrum doctor /models --video-preset wan-animate-2-rtx5090
ferrum run /models --video-preset wan-animate-2-rtx5090 \
  --reference image=character.png --reference video=driving.mp4 \
  --prompt 'A dancer raises both hands.' --width 480 --height 832 \
  --num-frames 81 --fps 24 --output dance.mp4
ferrum serve /models --video-preset wan-animate-2-rtx5090 --port 8000
```

通过 `POST /v1/videos` 提交异步任务。使用同一账户、模型路径、预设和存储位置重启后，可用原任务 ID 从 `GET /v1/videos/{id}/content` 下载保留期内的 MP4。启动时会打印[结果目录](docs/video-generation.md#results-directory)。可用 `--video-output-dir /srv/ferrum/videos` 修改存储根目录，或用 `--video-config FILE` 自定义 [FastH3](docs/video-generation.md#setup) 和 [Wan](docs/wan-animate-2.md) 部署。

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

另有 1024×1024 的[一张商品实拍图换 100 个场景](docs/p-h3-product-edits.zh.md)实验。
要测试**单次请求上传多张参考图**，请看[多图顺序与重复输入压测](docs/bench-images.md#two-references-in-one-request)。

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
| 视频 | FastH3-Omni-NVFP4-QAD、Wan-Animate-2（Linux CUDA RTX 5090，MP4） |

支持范围取决于架构、格式与后端组合；文本支持不代表视觉支持，CPU 为兼容后端。已验证组合见[回归目录](docs/release-regression-catalog.md)。Embedding、ASR、TTS 与旧执行 API 已退役（[迁移说明](https://github.com/sizzlecar/ferrum-infer-rs/pull/441)）。

## 文档

- [OpenAI API 兼容说明](docs/openai-api-compatibility.md) · [Agent 服务（工具调用与结构化输出）](docs/agent-serving.md)
- [图像生成与编辑指南](docs/image-generation.md) · [FastH3 视频生成指南](docs/video-generation.md)
- [缓存说明](docs/cache-product.md) · [数值执行策略](docs/numerical-execution.zh.md) · [发布回归目录](docs/release-regression-catalog.md)

## 项目

Ferrum 重度采用 AI 辅助开发，通过 8,600+ 项 Rust 测试、逐字节/ULP 数值校验、同机配对基准和 NVIDIA L20 线上生图流量保障交付质量。内部 Rust API 仍在演进，欢迎附带硬件环境与可复现负载提交 Issue 或贡献代码。

感谢 [vLLM](https://github.com/vllm-project/vllm) 与 [llama.cpp](https://github.com/ggml-org/llama.cpp) 的实现参考与启发，相关组件许可证随分发保留。
