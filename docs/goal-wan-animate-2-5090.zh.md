# Goal：Wan-Animate-2（万象）原生视频推理与 RTX 5090 量化验收标准

> 状态：**草稿 / G0 立项（Draft PR）**。本文固定目标模型、架构边界、分阶段交付路线与**可证伪的量化验收门槛**；当前分支仅包含目标与验收合同，尚未包含推理实现或正式配对性能证据。全部 5 项硬门槛（第 6 节）满足前，PR 保持 Draft，不宣称支持。

## 1. 目标与非目标

**目标**：在 Ferrum 中原生支持 **`Wan-Animate-2`（`Wan-AI/Wan2.2-Animate-2-14B`，Apache 2.0）** 的角色动画生成（参考图 + 驱动视频 + 文本提示词 → 角色动作迁移视频），以既有核心抽象贯通 `ferrum run` 与 `ferrum serve`（`ferrum-video-jobs-v1`），在同硬件 RTX 5090（32 GB, SM120）与同 checkpoint/质量配置下，端到端耗时、显存稳定性与服务可靠性达到可复查的量化胜出门槛。

完成意味着：
- 同一纯 Rust 管线贯通 `ferrum run` 与 `ferrum serve`，**不依赖 Python/ComfyUI 子进程**，不另起第二套设备分配账本或平行 worker；
- 真实模型输出通过逐组件数值对齐、容器/解码校验与人工配对画质复查；
- 在同机、同 checkpoint、同步数与同注意力精度档的配对 A/B 下，满足预声明的速度、显存边界、长稳与并发排队门槛。
- 接口占位、模型能加载、单算子通过、视频可播放或微基准变快，均**不等于完成**。

**明确非目标（按 32 GB 5090 物理边界先说清）**：
- **不以单卡 `B>=2` 去噪合批作为吞吐验收目标**：14B 双分支 DiT 在单张 32 GB RTX 5090 上于 `B=1` 即打满算力（~100% SM / ~590 W）并接近 30 GiB 显存上限，单卡硬塞 `B>=2` 不会提升吞吐且会触发 WDDM 共享显存溢出。生产高并发采用**多实例水平扩展（1 卡 = 1 无状态 Worker，`B=1`）**；单卡并发验收聚焦**安全过载排队、0 OOM、运行中取消与预处理/封装重叠**。
- **不在首阶段宣称 Metal 运行资格**：CUDA（Linux SM120 / RTX 5090）是本目标交付后端；macOS Metal 保持全工作区编译兼容，但不因共享 Rust 契约而自动获得视频运行资格。
- **不以降步数、降分辨率、偷换注意力精度或跳过参考分支冒充提速**。

## 2. 固定起点与基线资产

- **开发基线**：`origin/main` `89259ad2ee95900edbdbbe389aa6f05fde83ed67`（v0.20.1 后主干）。独立分支 `feat/wan-animate-2-5090`。
- **首发合格权重包**：`Comfy-Org/Wan-Animate-2` 蒸馏 INT8 ConvRot 版本，共 4 个 safetensors 归档（合计 `24.90 GB`），以下 SHA-256 冻结为 G1–G5 唯一对照身份：

| 组件 | 文件名 | 大小 | SHA-256 | 物理结构与量化特征 |
|---|---|---:|---|---|
| DiT 骨干 | `wan_animate_2_distill_int8_convrot.safetensors` | 16.65 GB | `d2e566ecac3f164cb1a6b63dc7d868d6678c9affa49fbceb3abe4f9458f89c8a` | 40 层 Wan2.1-I2V-14B 双分支结构（`in_dim=36`, `dim=5120`, `ffn_dim=13824`, `num_heads=40`, `head_dim=128`, `out_dim=16`, `patch=(1,2,2)`）；全部 480 个量化线性层为 `{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}`（`I8` 权重 + `[N,1]` `F32` scale + `U8` `comfy_quant` JSON），其余为 `BF16` |
| 文本编码器 | `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | 6.74 GB | `c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68` | 24 层 UMT5-XXL（`d_model=4096`），169 个标量缩放 `F8_E4M3` 线性权重 + `F16` embedding/norm + 内嵌 SentencePiece 模型 `spiece_model`（`4,548,313` B `U8`） |
| 视觉编码器 | `clip_vision_h.safetensors` | 1.26 GB | `64a7ef761bfccbadbaa3da77366aac4185a6c58fa5de5f589b42a65bcc21f161` | OpenCLIP ViT-H/14（`F16`，`patch=14`，`dim=1280`，`257` tokens） |
| 3D Causal VAE | `Wan2_1_VAE_bf16.safetensors` | 0.25 GB | `1ab9a32cc2c740f6e39d80d367ce5dcc28db8c71b79b28670546b8973e9d75f9` | 16 latent 通道，`(4, 8, 8)` 时空压缩（`latent_T = (length - 1)/4 + 1`），全 `BF16` |

- **固定参考运行时**：ComfyUI commit `bdc63e72f5ab29fde448c161db3057827148c0ef`（RTX 5090 32 GB, WSL2, SM120，启动参数 `--disable-dynamic-vram --reserve-vram 4.0 --use-sage-attention`）。
- **固定参考采样配置**：10 步蒸馏 **LCM** 采样、`ModelSamplingSD3(shift=5.0)`、`simple` sigma 日程、`cfg=1.0`、`WanAnimate2Cache(int8)`；超过单窗显存容量时启用 `ContextWindowsManual`（`context_schedule=standard_static`, `fuse_method=pyramid`, `cond_retain_index_list="0"`）。
- **前期探索观测（仅用于设定合理目标量级，不作为正式配对基线）**：
  - `480×832`、81 帧（~3.4 s @ 24 fps）、无分窗、`WanAnimate2Cache(gpu, int8)`：ComfyUI + SageAttention 暖态单次约 **`65.3 s`**（未开 SageAttention 冷态约 `115.6 s`），采样峰值显存 `30,265 MiB`，RSS `13.01 GiB`。
  - `480×832`、121 帧（~5.0 s @ 24 fps）、`ContextWindows(21, 8)`、`WanAnimate2Cache(gpu, int8)`：ComfyUI + SageAttention 约 **`211.5 s`**（未开 SageAttention 约 `284.8 s`），采样峰值显存 `30,073 MiB`，RSS `26.94 GiB`。
  - `1024×576`、121 帧、`ContextWindows(9, 3)`、`WanAnimate2Cache(cpu, int8)`：ComfyUI + SageAttention 暖态多次复测约 **`173–174 s`**，全程无共享显存溢出。
  - **教训记录**：在 32 GB 5090 上若编码器未及时卸载或 `1280×720` 使用 `ContextWindows(21, 8)` + GPU Cache，会触及 `32,121 / 32,607 MiB` 触发 WDDM 共享显存溢出，功耗从 ~590 W 掉到 ~116 W 并长时间挂起。该边界已纳入第 6.4 节硬门槛。

## 3. 产品范围与接口合同

- **核心用例**：输入 1 张角色参考图（`reference image`）+ 1 段驱动视频（`reference video`）+ 主提示词（外貌/背景）+ 可选动作分支提示词（`pose_prompt`，缺省继承主提示词），生成指定分辨率与帧数的角色动画 MP4。
- **几何与输入约束（严格 fail-closed）**：
  - 输出宽高必须为 `16` 的倍数；帧数必须满足 `4n + 1`（典型档位 `81`、`121`）；
  - 参考图与驱动视频统一采用有界解码与明确缩放裁剪规则（与参考 `area` + `center` 语义对齐）；
  - 驱动视频帧数不足目标 `length` 时按参考合同重复尾帧；支持 `video_frame_offset` 与 `continue_motion` 长视频分段续接；
  - 显式类型化控制项：`pose_strength`（默认 `1.0`）、`reference_image_strength`（默认 `1.0`）、`pose_start_percent`（默认 `0.0`）、`pose_end_percent`（默认 `1.0`）、`audio_policy`（`passthrough_driving` | `none`，明确区分“透传裁剪后的驱动视频音轨”与“模型原生生成音频”）。
- **CLI 与 HTTP 共用入口**（沿用 [视频指南](video-generation.md) 的 `ferrum run --video-config` 与 `ferrum-video-jobs-v1` 异步协议）：
  - `ferrum run --video-config wan-animate-2-rtx5090.json --reference image=char.png --reference video=drive.mp4 --prompt '...' --width 1024 --height 576 --num-frames 121 --fps 24 --seed 1101 --output out.mp4`
  - `ferrum serve --video-config wan-animate-2-rtx5090.json`：`POST /v1/videos`、`GET /v1/videos/{id}`、`GET /v1/videos/{id}/content`、`DELETE /v1/videos/{id}`、`/health`。
  - 所有分辨率、帧数、显存预算、分窗策略、Cache 存放位置/精度和注意力精度档均通过显式类型化配置声明，禁止隐含环境变量组合。

## 4. 复用边界与新增模块设计

Ferrum 主干已具备大部分底层基础设施，本目标优先复用既有抽象，仅补齐 Wan-Animate-2 真正缺失的领域能力：

### 4.1 直接复用的既有基础

| 既有模块 | 代码入口 | 在 Wan-Animate-2 中的复用方式 |
|---|---|---|
| Comfy INT8 ConvRot 格式与校验 | [comfy_convrot.rs](../crates/ferrum-quantization/src/comfy_convrot.rs) | 完整复用 `Int8Tensorwise { convrot: true, convrot_groupsize: 256 }`、`[N,1]` F32 scale 解析、`ComfyCanonicalWeightSource` 与 CPU 参考 oracle（`dim=5120`、`ffn_dim=13824` 均整除 `256`） |
| SM120 CUTLASS INT8 ConvRot 算子 | [cutlass_int8_fused_output.rs](../crates/ferrum-kernels/src/native_ops/cutlass_int8_fused_output.rs)、[comfy_convrot.rs](../crates/ferrum-kernels/src/backend/cuda/vnext_ops/tensor_silu/comfy_convrot.rs) | 复用 `comfy_convrot_w8a8.bf16.cutlass_int8_fused_output` 承担 DiT 全部 480 层 INT8 ConvRot 线性投影（按需补齐 bias 与 GELU(tanh) 路径验证） |
| 受检时空 latent 几何 | [spatiotemporal_latent.rs](../crates/ferrum-diffusion/src/spatiotemporal_latent.rs) | 直接复用 `[N, C, T, H, W]` ↔ `[N, t*h*w, C*pt*ph*pw]` 与 `(1,2,2)` patch 布局合同 |
| 通用迭代 worker 与输出准入 | [steps.rs](../crates/ferrum-engine/src/iterative_service/steps.rs)、[output_gate.rs](../crates/ferrum-engine/src/iterative_service/output_gate.rs) | 共用请求排队、去噪步边界取消、输出额度与产物交接，不另起平行服务循环 |
| 受管运行时与组件会话 | [work.rs](../crates/ferrum-runtime/src/execution/work.rs)、[component.rs](../crates/ferrum-execution/src/component.rs) | 统一核算权重、激活、Pose Cache、VAE 分块与 Host staging 预算，零平行分配器 |
| 媒体输入输出与作业存储 | [video_input.rs](../crates/ferrum-models/src/video_input.rs)、[fast_h3.rs](../crates/ferrum-models/src/fast_h3.rs)、[视频指南](video-generation.md) | 复用有界 FFmpeg/ffprobe 解码、H.264/AAC MP4 封装、`jobs-v1` 持久化存储与 reader lease |

### 4.2 新增能力与分层职责

| 所在层 | 新增职责 | 必须守住的边界 |
|---|---|---|
| `ferrum-types` | Wan-Animate-2 配置 schema、分窗策略、Pose Cache 策略（`gpu`/`cpu` × `bf16`/`int8`）、注意力精度档（`bf16_sdpa` / `sage_dense_v1`）、`audio_policy` | 纯类型定义，不含模型推导或设备 handle |
| `ferrum-diffusion` | **LCM Flow-Matching Solver**（`ModelSamplingSD3(shift=5.0)` + `simple` sigma 网格 + 确定性每请求 RNG）；**静态时序分窗与金字塔融合**（`standard_static` + `cond_retain_index_list=[0]` + `pyramid` 权重归约） | 不认识 Wan checkpoint 字段、HTTP 或 CUDA 内存策略 |
| `ferrum-models` (`wan_animate2`) | 1) 四归档包校验与元数据合同；2) **UMT5-XXL FP8**（Rust 原生加载内嵌 `spiece_model`，T5 相对位置偏置，标量缩放 `F8_E4M3` + `F16` norm/embedding）；3) **CLIP-ViT-H/14**（`F16`，`257×1280` 特征）；4) **Wan2.1 3D Causal VAE**（`BF16`，时序因果卷积 + 空间/时间分块）；5) **40 层双分支 DiT**（`forward_pose`、`kv_from_input`、`forward_gen` 逐帧 `s+hw` 注意力、3D RoPE 含 pose `t_start=1, shift_x=w_patches`、GELU(tanh) FFN、`trim_latent=1`）；6) 受管 **`PoseBranchCache`** | 不绕开 `ferrum-runtime` 私建缓存或分配器；所有编码器与 DiT 遵循显式组件驻留/卸载生命周期 |
| `ferrum-runtime` / `ferrum-kernels` | 1) 验证/补齐 `comfy_convrot_w8a8.bf16` 的 bias 融合与 Wan 形状覆盖；2) 非因果稠密注意力（`head_dim=128`, `40` heads）：先交付 **`BF16` SDPA/Flash 精确基线**，再通过 pinned native operator-set lock 接入显式可选的 **Dense SageAttention**（INT8 QK / FP8-or-BF16 PV）；3) 受管 Host 锁页双缓冲异步 H2D 预取（用于 CPU `PoseBranchCache` 与 block `i` 计算重叠） | 精确档与量化注意力档必须显式区分并分开建档；不得静默降精度 |
| `ferrum-cli` / `ferrum-server` | 注册 Wan-Animate-2 视频预设（`wan-animate-2-rtx5090.json`）、支持 `pose_prompt` / `audio_policy` / 分窗参数校验、驱动音轨透传接线 | 不为模型名写硬编码调度分支 |

## 5. 分阶段交付路线（G0–G5）

| 阶段 | 交付内容 | 退出证据（全部归档至库外证据目录） |
|---|---|---|
| **G0 立项与基线合同（本草稿 PR）** | 冻结 4 份权重 SHA-256、ComfyUI 基线 commit、架构边界与第 6 节全部量化验收门槛 | 本文合入草稿分支，CI docs 检查通过 |
| **G1 合同、权重包与纯 Rust 编码器** | 4 归档 fail-closed 校验；`ferrum-diffusion` LCM + 时序分窗合同；UMT5-XXL FP8（含内嵌 SentencePiece）与 CLIP-ViT-H/14 完整前向 | 全量 CPU 单元测试通过；5090 上 UMT5 / CLIP 达到第 6.1 节数值门槛 |
| **G2 Wan2.1 3D Causal VAE 与双分支 DiT** | Wan2.1 VAE 分块编解码；40 层 `WanAnimate2Model`（`forward_pose` / `forward_gen` / 3D RoPE / `comfy_convrot_w8a8`）；受管 `PoseBranchCache`（GPU/CPU × BF16/INT8） | 5090 上 VAE 编解码与单步 DiT 前向（含 Cache 等价性）达到第 6.1 节数值门槛 |
| **G3 端到端短片闭环（`run` + `serve`）** | 贯通 Conditioning → 10 步 LCM（含单窗与静态分窗）→ `trim_latent=1` → VAE Decode → H.264/AAC MP4（含驱动音轨透传） | 档 A/B/C 全部出片，CLI 与 HTTP 输出逐像素一致，满足第 6.2 节容器与人工画质复查 |
| **G4 性能优化与显存治理** | Dense SageAttention（显式精度档）、CPU `PoseBranchCache` 双缓冲异步预取、编码器显式卸载、DiT 常驻复用、预处理/MP4 编码重叠 | 5090 正式配对 A/B 满足第 6.3 节速度门槛与第 6.4 节显存/RSS 门槛 |
| **G5 稳定性、并发排队与发布回归** | 10 轮长稳无泄漏、C4 过载安全排队、运行中取消收敛、全工作区回归（Linux CPU/CUDA + macOS Metal 编译兼容） | 第 6 节全部 5 项 Gate 绿灯后，PR 由 Draft 转为 Ready for Review |

## 6. 量化验收标准（硬门槛）

以下 5 项 Gate 必须**全部同时通过**才算验收完成。所有误差预算与性能阈值在候选实现前冻结，出现越界必须定位根因，**不得事后放宽门槛**。

### 6.1 Gate 1：构建、合同与逐组件数值对齐

1. **仓库与编译硬门槛**：
   - `cargo fmt --all -- --check`、`cargo check --workspace --all-targets`、`cargo test --workspace --all-targets`、`cargo clippy --workspace --all-targets -- -A warnings` 退出码均为 **`0`**（失败 **`0`**）；
   - macOS Metal 全目标编译检查与 Linux CUDA CLI 编译检查退出码均为 **`0`**；
   - 新增硬件无关 Rust 测试覆盖：4 归档 schema/溢出/非法 `comfy_quant` 拒绝、非 `16` 倍数分辨率与非 `4n+1` 帧数拒绝、3D RoPE pose 偏移（`t_start=1, shift_x=w_patches`）、LCM + `shift=5.0` sigma 日程、`standard_static + pyramid + retain[0]` 分窗归约、`PoseBranchCache` 取消/释放账本归零。
2. **SM120 CUDA 逐组件数值门槛（固定输入、同 seed、以 `BF16 SDPA` 精确档对比 ComfyUI `bdc63e72` 参考输出）**：

| 验证对象 | 对照参考 | 量化通过门槛 |
|---|---|---|
| `ComfyConvRot W8A8 BF16`（含 bias） | CPU F32/F64 参考 oracle | 继承既有 CUTLASS INT8 数值合同，**不放宽**既有 ULP / 误差界 |
| UMT5-XXL FP8（含内嵌 SentencePiece） | ComfyUI `CLIPTextEncode` | Token ID 序列 **`100%` 逐位一致（0 差异）**；有效 token hidden state 余弦相似度 **`≥ 0.999`**，相对 L2 误差 **`≤ 1.5%`** |
| CLIP-ViT-H/14 | ComfyUI `CLIPVisionEncode` | `[1, 257, 1280]` 特征余弦相似度 **`≥ 0.9995`**，相对 L2 误差 **`≤ 0.5%`** |
| Wan2.1 3D Causal VAE Encode | ComfyUI `vae.encode` | 输出 `[1, 16, T, H/8, W/8]` 相对 L2 误差 **`≤ 1.0%`**，`NaN/Inf = 0` |
| Wan2.1 3D Causal VAE Decode（同输入 latent） | ComfyUI `vae.decode` | 全帧 **PSNR `≥ 38.0 dB`**、**RGB MAE `≤ 2.0 / 255`**，无分块接缝异常 |
| `PoseBranchCache(bf16)` 等价性 | 同配置无 Cache `forward_pose` | 单步 DiT 速度场输出最大相对误差 **`≤ 1e-3`** |
| `PoseBranchCache(int8 ConvRot)` 精度 | `PoseBranchCache(bf16)` | 单步 DiT 速度场余弦相似度 **`≥ 0.999`**，相对 L2 误差 **`≤ 2.0%`** |
| 单步 DiT 完整前向（`BF16 SDPA` 档） | ComfyUI 单步 DiT（`BF16 SDPA`） | 同初始噪声与 latent 下，速度场预测余弦相似度 **`≥ 0.998`**，相对 L2 误差 **`≤ 3.0%`** |
| `ferrum run` vs `ferrum serve` 一致性 | 相同输入、seed、配置 | 解码后原始 RGB 帧逐像素差异 **`= 0`**（或 MP4 SHA-256 逐字节一致） |

### 6.2 Gate 2：端到端产物与配对视觉质量

- **最小验收样本集**：至少 **3 组**独立的人物参考图 + 驱动视频（含带音轨驱动视频），覆盖主档 A（`480×832`, `81f`）、主档 B（`1024×576`, `121f`）与附加档 C（`480×832`, `121f`）。
- **容器与解码硬门槛（`100%` 样本通过，失败率 `= 0%`）**：
  - `ffprobe` 校验分辨率、帧率、像素格式 `yuv420p`、帧数严格等于请求值（`81` / `121`），`trim_latent=1` 已生效（第 0 输出帧为生成视频首帧，无参考图静态闪帧）；
  - `ffmpeg -v error -i out.mp4 -f null -` 退出码 **`0`** 且错误输出 **`0` 字节**；
  - `audio_policy=passthrough_driving` 且输入含音轨时，输出含有效 AAC 音轨，音画时长差 **`≤ 1 帧`（`≤ 42 ms @ 24 fps`）**；
  - 自动退化防护：全帧无全黑/全绿/`NaN` 块（单帧亮度标准差 `> 0`）。
- **可复查人工配对画质验收**：
  - 同输入、同 seed、同 10 步 LCM 与**同注意力精度档**下，与 ComfyUI 参考视频并排抽帧（每 16 帧 1 张）并完整回放复查，确认人物身份保持、面部/手部/肢体动作跟随、提示词背景遵循与时序连贯性**不弱于基线**；禁止以单一 SSIM/PSNR 分数代替画质验收。

### 6.3 Gate 3：RTX 5090 同机配对性能胜出条件

- **配对实验协议（正式开始前写入不可变实验清单）**：
  - **硬件**：同一张 RTX 5090 32 GB（WSL2, SM120），双方串行独占 GPU；
  - **严格同配置**：同一 4 份冻结权重、同一 10 步 LCM / `shift=5.0` / `cfg=1.0`、同一分窗参数、同一 `PoseBranchCache(int8)` 与**同一注意力精度档**（主表双方均启用 SageAttention；另保留 `BF16 SDPA` 对照单元，不跨档混比）；不得故意关闭 ComfyUI 默认加速；
  - **暖态新输入**：先用清单外输入完成预热，所有计时请求均使用不命中结果缓存的新输入；两侧采用相同请求序列与 **AB/BA 交替顺序**；
  - **统计重复数**：每个主档至少 **3 个配对重复 × 每轮 ≥ 2 条不同新输入**（每档每引擎 **≥ 6 条计时请求**）；以重复为单位计算 `Ferrum / ComfyUI` 几何均值比值与 95% 置信区间；
  - **端到端计时口径**：从客户端提交请求到完整 MP4 产物落盘/下载完成（含输入解码、conditioning、去噪、VAE 解码与 H.264/AAC 封装）；解码验证放在计时窗外；所有失败/超时计入分母，**禁止**以“成功样本占比”筛掉失败。

| 工作负载档位 | 规格与固定配置 | 预声明胜出比值门槛（95% CI 上界） | 绝对延迟目标 / 经验 P99 上限 | 有效完成率 |
|---|---|---|---|---|
| **主档 A（短片高速档）** | `480×832`, `81f` (~3.4 s), 10 步 LCM, 无分窗, `PoseBranchCache(gpu, int8)` | `Ferrum / ComfyUI` 中位耗时配对比 **95% CI 上界 `< 0.85`**（端到端提速 **≥ 15%**） | 目标 `≤ 55 s`；经验 **P99 `≤ 75 s`** | **`100%`**（0 失败 / 0 超时） |
| **主档 B（5 秒高画质主档）** | `1024×576`, `121f` (~5.0 s), 10 步 LCM, `ContextWindows(9,3,standard_static,pyramid)`, `PoseBranchCache(cpu, int8)` | `Ferrum / ComfyUI` 中位耗时配对比 **95% CI 上界 `< 0.85`**（端到端提速 **≥ 15%**） | 目标 `≤ 145 s`；经验 **P99 `≤ 165 s`** | **`100%`**（0 失败 / 0 超时） |
| **附加档 C（5 秒 480p 档）** | `480×832`, `121f` (~5.0 s), 10 步 LCM, `ContextWindows(21,8,standard_static,pyramid)` | 单独报告配对比值，**95% CI 上界 `< 1.00`**（不慢于同配置基线） | 经验 **P99 `≤ 200 s`** | **`100%`**（0 失败 / 0 超时） |

> 若配对区间跨过 `0.85` 门槛，如实报告“未证明胜出”；如需追加样本必须预先声明新实验，禁止边看数据边补跑到显著。所有主档同时报告分阶段非重叠耗时（UMT5 / CLIP / VAE Encode / Pose 预计算 / Gen 去噪 / VAE Decode / 编码传输），用于归因优化。

### 6.4 Gate 4：显存、内存、长稳与并发排队边界

| 检查项 | 测试方法 | 量化通过门槛 |
|---|---|---|
| **零共享显存溢出** | 全程 `≤ 500 ms` 间隔采集 `nvidia-smi` 整卡显存与功耗（标注为采样下界） | 受管设备预算 **`≤ 29 GiB`**；全部合格档位整卡峰值显存 **`≤ 30,720 MiB`（30.0 GiB）**；去噪阶段无共享显存 paging 导致的持续低功耗（`< 250 W` 且单步暴涨 `> 2×`）挂起 |
| **主机内存有界与编码器卸载** | 采样服务进程 `VmRSS` 峰值与组件退休日志 | 档 A Peak RSS **`≤ 20 GiB`**；档 B Peak RSS **`≤ 32 GiB`**；UMT5/CLIP 在 conditioning 后按受管策略显式退休，不与 DiT 争抢显存 |
| **10 轮连续长稳（Soak）** | 同一 `ferrum serve` 进程连续跑 **≥ 10 轮**不同输入（交替覆盖档 A 与档 B） | **`10/10` 成功（0 OOM / 0 hang）**；第 10 轮相对第 2 轮（稳态后）耗时漂移 **`≤ +3%`**；空闲态非预期受管 Host/Device 残留 **`= 0 B`**；RSS 相对第 2 轮峰值增量 **`≤ 512 MiB`** |
| **C4 并发过载安全排队** | 单卡 `ferrum serve` 同时提交 4 条同档请求（新输入） | **`4/4` 全部串行有序完成（`rejected = 0`, `failed = 0`, `0` OOM）**；总墙钟耗时 **`≤ 4 × C1_median × 1.05`**；`/health` 准确反映 `active / pending / preparing` |
| **运行中取消收敛** | 对排队中与去噪中请求分别发送 `DELETE /v1/videos/{id}` | 排队请求 **`≤ 1 s`** 内收敛为 `cancelled`；去噪中请求在**当前去噪步边界（`≤ 1 step`）**安全终止并释放 `PoseBranchCache` 与临时缓冲；紧随其后的正常请求 **`100%` 成功** |

### 6.5 Gate 5：仓库卫生与多实例部署就绪

- 零大权重、零第三方源码树、零视频/日志/trace 产物进入 Git 仓库；第三方 CUDA 算子（如 Dense SageAttention）必须通过 pinned native operator-set lock 接入。
- `ferrum serve` 进程严格无状态（除配置内有界 `jobs-v1` 目录与进程内只读权重缓存外无跨请求隐式状态），可通过多实例水平扩展（1 卡 = 1 Worker）直接承接 4–8 并发生产流量。
- 新增 `docs/wan-animate-2.md` 使用文档与 `crates/ferrum-cli/examples/config/wan-animate-2-rtx5090.json` 显式配置样例，明确标注已合格的硬件、分辨率、帧数与未验证边界。

## 7. 当前进度与下一步

- **2026-12-02（G0）**：在 RTX 5090 上完成 `Comfy-Org/Wan-Animate-2` 蒸馏 INT8 ConvRot 4 份权重（24.90 GB）校验、模型结构与量化格式核对（确认全部 480 层量化线性层直接匹配 Ferrum 既有 `comfy_convrot` `int8_tensorwise` + `convrot_groupsize=256` 契约），并基于探索运行固定 G0 目标与 5 项量化验收门槛。
- **下一步（G1）**：
  1. 在 `ferrum-models` 新增 `wan_animate2` 包解析与 schema 校验测试（复用 `ferrum-quantization::comfy_convrot`）；
  2. 在 `ferrum-diffusion` 落地 LCM Flow-Matching Solver 与 `standard_static + pyramid` 时序分窗合同；
  3. 落地 UMT5-XXL FP8（含内嵌 `spiece_model` 纯 Rust 分词）与 CLIP-ViT-H/14 编码器，并在 5090 上完成 Gate 1 数值对齐。
