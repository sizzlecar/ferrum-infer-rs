# Goal：Wan-Animate-2（万象）原生视频推理、显存治理与 RTX 5090 性能

> 状态：**G0 立项（草稿 PR [#535](https://github.com/sizzlecar/ferrum-infer-rs/pull/535)）**。本文是 Wan-Animate-2 接入 Ferrum 的唯一执行目标与验收合同文档，面向自主执行（`/goal`）与人工评审。当前分支仅冻结目标、架构边界与量化验收标准，尚未提交实现代码或正式配对性能证据；第 7–8 节全部硬门槛满足前，PR 保持 Draft，不宣称支持。

## 1. 目标、授权与操作红线

### 1.1 用户目标与完成定义

用户目标：Ferrum 原生支持 **`Wan-Animate-2`（`Wan-AI/Wan2.2-Animate-2-14B`，Apache 2.0）** 的角色动画生成（参考图 + 驱动视频 + 提示词 → 角色动作迁移视频），以既有核心抽象承载功能，不堆叠模型名特判，不另起平行运行时，在指定 RTX 5090（32 GB, SM120）上稳定运行并在同 checkpoint、同质量配置下端到端显著快于 ComfyUI 基线。

完成意味着：
- 同一纯 Rust 管线贯通 `ferrum run` 与 `ferrum serve`（`ferrum-video-jobs-v1`），**不调用 Python 或 ComfyUI 子进程完成推理**，不新增第二套设备分配账本或平行 worker；
- 真实模型输出通过逐组件数值对齐、容器与完整解码校验、长稳/并发排队/取消验证及可复查人工配对画质检查；
- 在同硬件、同 4 份冻结权重、同 10 步 LCM 与同注意力精度档的配对 A/B 下，取得可复查且满足统计区间的端到端胜出证据。
- 接口占位、模型能加载、单算子通过、视频文件可播放或微基准变快，均**不等于完成**。

### 1.2 容量与并发边界（按 32 GB 5090 物理现实先冻结）

- **容量不足允许变慢，不应直接让有效请求报错**：对已接纳的受支持请求，在显存/并发槽位已满时自动排队串行推进，等待活跃任务释放资源，保持原精度、步数与分窗质量。保留真实原生执行故障与取消的原始结果；等待不能演变为无进展挂起。
- **明确不做单卡 `B>=2` 去噪合批**：14B 双分支 DiT 在单张 32 GB RTX 5090 上于 `B=1` 即打满算力（~100% SM / ~590 W）并接近 30 GiB 显存上限，单卡硬塞 `B>=2` 不会提升总吞吐，反而拉长首条完成延迟并极易触发 WSL/WDDM 共享显存溢出。生产高并发采用**单卡 `B=1` + 多实例水平扩展（1 卡 = 1 无状态 Worker）**；单卡并发验收聚焦 **C4 安全过载排队（0 失败 / 0 OOM）、运行中取消收敛与预处理/MP4 封装异步重叠**。
- **后端范围**：Linux CUDA（SM120 / RTX 5090）是本目标交付后端；macOS Metal 保持全工作区编译兼容，不因共享 Rust 接口而自动获得视频运行资格。

### 1.3 开发环境、机器授权与仓库红线

- **分支与工作树**：开发基线为 `origin/main` `89259ad2ee95900edbdbbe389aa6f05fde83ed67`。独立分支 `feat/wan-animate-2-5090`，独立工作树 `/Users/chejinxuan/rust_ws/ferrum-wan-animate-2-20261202`。原主工作树 `/Users/chejinxuan/rust_ws/ferrum-infer-rs` 的分支与改动保持原样。
- **测试主机与服务恢复**：在 5090 测试期间可按需暂停既有 GPU 服务（`comfyui.service`、`ferrum-h3-image.service`、`ferrum-fast-h3-video.service`）以保证串行独占 GPU；操作前记录各服务单元状态、配置与恢复命令，每轮测试窗口结束后恢复预期在线服务，不改动其他无关容器或系统服务。
- **证据目录（库外）**：大权重、第三方源码树、原始视频产物、日志、Nsight profile、构建产物与完整实验 JSON 均保存在仓库外（建议本机 `~/ferrum-handoffs/20261202-ferrum-wan-animate2`，5090 `~/ferrum-wan-animate2-20261202`），严禁入库。
- **安全与自主边界**：凭证、内网地址、私钥、私有测试提示词与私有素材文件名绝不写入代码、文档、日志或 PR；不强推公共分支，不 `--no-verify`；测试与基准代码统一用 Rust 编写，不新增 Python/shell 包装脚本或一次性验证框架（仅允许对固定 ComfyUI 参考进程抓取只读数值 oracle，且参考脚本留在库外）。

## 2. 固定起点与精确数值/源码边界

### 2.1 冻结权重包（G1–G5 唯一对照身份）

首发合格权重包为 `Comfy-Org/Wan-Animate-2` 蒸馏 INT8 ConvRot 套件，共 4 个 safetensors 归档（合计 `24.90 GB`）：

| 组件 | 文件名 | 大小 | SHA-256 | 实测张量结构与存储格式 |
|---|---|---:|---|---|
| DiT 骨干 | `wan_animate_2_distill_int8_convrot.safetensors` | 16.65 GB | `d2e566ecac3f164cb1a6b63dc7d868d6678c9affa49fbceb3abe4f9458f89c8a` | `2,263` 张量；`__metadata__.config = {"transformer":{"model_type":"animate2"}}`；40 层（`blocks.0..39`），480 个量化线性层（每层 12 个：`self_attn.{q,k,v,o}`、`cross_attn.{q,k,v,o,k_img,v_img}`、`ffn.{0,2}`）全部为 `{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}`（`I8` 权重 + `[N,1]` `F32` `weight_scale` + `U8` `comfy_quant` JSON）；其余 `823` 个张量为 `BF16` |
| 文本编码器 | `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | 6.74 GB | `c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68` | `412` 张量；24 层 UMT5-XXL，**168 个**带独立标量缩放（`scale_weight`，`[]` `F32`）的 `F8_E4M3` 线性权重，另有一个形状 `[0]`、数据长度为 0 的 `scaled_fp8` 格式标记（`F8_E4M3`）；其余为 `F16` 词嵌入（`[256384, 4096]`）与 norm + 内嵌 SentencePiece 字节流 `spiece_model`（`[4548313]` `U8`） |
| 视觉编码器 | `clip_vision_h.safetensors` | 1.26 GB | `64a7ef761bfccbadbaa3da77366aac4185a6c58fa5de5f589b42a65bcc21f161` | `521` 张量；OpenCLIP ViT-H/14，主体 `F16`，`patch_embedding [1280,3,14,14]`、`position_embedding [257,1280]` |
| 3D Causal VAE | `Wan2_1_VAE_bf16.safetensors` | 0.25 GB | `1ab9a32cc2c740f6e39d80d367ce5dcc28db8c71b79b28670546b8973e9d75f9` | `194` 张量；全 `BF16`，实际维度 `dim=96, z_dim=16, dim_mult=[1,2,4,4]`（`encoder.conv1 [96,3,3,3,3]`、`decoder.conv1 [384,16,3,3,3]`、`conv1 [32,32,1,1,1]`、`conv2 [16,16,1,1,1]`） |

### 2.2 固定参考运行时与冻结源码锚点

- **参考运行时**：ComfyUI commit `bdc63e72f5ab29fde448c161db3057827148c0ef`（RTX 5090 32 GB, WSL2, SM120，启动参数 `--disable-dynamic-vram --reserve-vram 4.0 --use-sage-attention`）。正式配对前归档当前 Python / PyTorch / `comfy-kitchen` / `sageattention` 实际版本号与包哈希，不假设同一 commit 依赖字节相同。
- **实现必须严格对齐的冻结源码锚点**（不跟随浮动 upstream `main` 改语义）：
  - 双分支 DiT 与 `PoseBranchCache`：`comfy/ldm/wan/model_animate2.py`、`comfy/ldm/wan/model.py`
  - 输入构造与缓存节点：`comfy_extras/nodes_wan.py`（`WanAnimate2ToVideo`、`WanAnimate2Cache`）
  - 3D Causal VAE 与归一化统计：`comfy/ldm/wan/vae.py`、`comfy/latent_formats.py`（`Wan21`）
  - 文本与视觉编码器：`comfy/text_encoders/wan.py`、`comfy/text_encoders/umt5_config_xxl.json`、`comfy/clip_vision.py`
  - 采样与分窗：`comfy/k_diffusion/sampling.py`（`sample_lcm`）、`comfy/model_sampling.py`（`ModelSamplingSD3`）、`comfy/context_windows.py`（`IndexListContextHandler`）

### 2.3 必须逐项对齐的数值与数学合同

1. **Wan-Animate-2 双分支 DiT（40 层，`dim=5120`, `ffn_dim=13824`, `num_heads=40`, `head_dim=128`, `patch=(1,2,2)`, `eps=1e-6`）**：
   - 生成分支输入拼接（36 通道）：`[noisy_latent(16) | mask(4) | concat_latent_image(16)]`，其中 `f_gen = latent_length + 1`（帧 `0` 为参考图潜变量槽位，`trim_latent=1` 在采样完成后裁掉）；`concat_latent_image = cat([ref_latent, vae_encode(mid_grey_or_continue_motion)], dim=T)`，像素中灰值 `0.5` 对应 `[-1, 1]` 的 `0`；`mask` 对已知帧置 `0`，经 `concat_cond` 反转并复制到 4 通道。
   - 动作分支输入拼接（36 通道）：`[pose_latents(16) | ones(4) | pose_latents(16)]`，帧数 `f_pose = f_gen - 1`，固定时间步 **`t_pose = 1.0`**。
   - `patch_embedding`（`[5120, 36, 1, 2, 2]`）输入先转 `F32` 计算再转回 `BF16`（`model_animate2.py:291, 311`）。
   - 3D RoPE：生成分支 `t_start=0, shift_x=0`；动作分支 **`t_start=1, shift_x=float(w_patches)`**，使动作帧 `j` 与生成帧 `j+1` 时间对齐且处于独立空间 RoPE 分区。
   - 归一化与 FFN 细节（不得套用 FastH3 或 P-H3 变体）：
     - `norm1` 与 `norm2` 为**无仿射参数**的 `LayerNorm(5120, eps=1e-6, elementwise_affine=False)`，由 6 路 AdaLN `modulation` 调制；
     - `norm3` 为带权重的 `LayerNorm(5120, eps=1e-6, elementwise_affine=True)`；
     - `self_attn.{norm_q, norm_k}` 与 `cross_attn.{norm_q, norm_k, norm_k_img}` 为 RMSNorm（`eps=1e-6`）；
     - `ffn` 为 `Linear(5120→13824, bias) → GELU(approximate='tanh') → Linear(13824→5120, bias)`（**非 SwiGLU**）。
   - 逐帧交叉-自注意力（`forward_gen`）：设 `s = f_gen * hw`；生成帧 `0`（参考图槽位）仅对全部 `s` 个生成 token 做注意力（`reference_strength != 1.0` 时缩放 `v[:, :hw]`）；生成帧 `j ∈ 1..f_gen-1` 对 `s` 个生成 token 拼接动作帧 `j-1` 的 `hw` 个 token（共 `s + hw` 个 KV token）做注意力（`pose_strength != 1.0` 时缩放 `v_pose`）。在 `[pose_start_percent, pose_end_percent]` 窗外完全跳过动作分支与逐帧循环，退化为普通全序列自注意力。
   - 量化边界：480 个线性层保持 `int8_tensorwise + convrot(group=256)` 物理存储；输入激活先做 `group=256` ConvRot 旋转并按行动态量化为 `I8`（产生逐行激活尺度 `row_scales[row]`），经 `I8×I8→I32` 累加后按 `((acc as f32) * row_scales[row]) * weight_scale[out]` 反缩放（严格对齐 [a8_reference.rs](../crates/ferrum-quantization/src/comfy_convrot/a8_reference.rs#L205)）再加 `BF16` bias；非量化层保持 `BF16`；**禁止静默全量反量化为 BF16**。

2. **两条独立注意力数值路线（必须分开建档，禁止混比）**：
   - **精确参考档（`bf16_sdpa`）**：非因果稠密 `BF16` QKV、`F32` softmax 累加、`BF16` 输出（cuDNN SDPA / FlashAttention），用于 Gate 1 数值对齐与默认安全基线。
   - **量化加速档（`sage_dense_v1`，显式 opt-in）**：稠密 SageAttention（INT8 QK / FP8-or-BF16 PV），通过 pinned native operator-set lock 集成；仅允许与开启 `--use-sage-attention` 的 ComfyUI 同档比较。

3. **UMT5-XXL FP8 精确合同（`umt5_config_xxl.json` + `comfy/text_encoders/wan.py`）**：
   - `d_model=4096`, `d_ff=10240`, `d_kv=64`, `num_heads=64`, `num_layers=24`, `vocab_size=256384`, `relative_attention_num_buckets=32`, `is_gated_act=true`, `dense_act_fn="gelu_pytorch_tanh"`, `layer_norm_epsilon=1e-6`。
   - **关键易错点**：UMT5 每一层（`block.0..23`）都有**独立的** `relative_attention_bias.weight`（不同于 T5 v1.1 仅 block 0 持有）；分词器从归档内 `spiece_model` 加载，`eos_token_id=1`, `pad_token_id=0`, `pad_with_end=false`, `has_start_token=false`, `pad_to_max_length=false`, **`min_length=512`**, `max_length=99999999`（普通短提示词在 EOS 后仍以 ID `0` 填充至至少 `512` token，超长提示词不按 512 截断）；编码器启用 `enable_attention_masks=true` 与 **`zero_out_masked=true`**。

4. **CLIP-ViT-H/14 精确合同（`comfy/clip_vision.py`）**：
   - `F16` 权重，`224×224` 预处理（`crop="none"` 时整图缩放，不中心裁剪），输入 cast 到 `F32`；提取**倒数第二层隐藏状态**（`intermediate_output=-2`），输出 `[1, 257, 1280]` 经 DiT `img_emb` 投影至 5120 维并拼在文本 token 之前（`context_img_len=257`）。

5. **Wan2.1 3D Causal VAE 与 Latent 归一化（`comfy/latent_formats.py`）**：
   - 压缩比 `(4, 8, 8)`，`latent_T = (length - 1)/4 + 1`，`scale_factor = 1.0`；16 通道固定统计量（不得误用 Wan2.2 48 通道统计量）：
     - `latents_mean = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]`
     - `latents_std  = [ 2.8184,  1.4541,  2.3275, 2.6558,  1.2196, 1.7708,  2.6052, 2.0743, 3.2687,  2.1526, 2.8652,  1.5579,  1.6382,  1.1253, 2.8251,  1.9160]`

6. **LCM Flow-Matching 采样与静态时序分窗**：
   - `ModelSamplingSD3(shift=5.0)`（`CONST` 速度场参数化 `denoised = x - sigma * v_pred`）+ `simple` sigma 网格（10 步，`cfg=1.0`）。
   - `sample_lcm` 每步得到 `denoised` 后，若 `sigmas[i + 1] > 0`，按 `(1 - sigmas[i + 1]) * denoised + sigmas[i + 1] * noise_i` 注入噪声。**随机数流合同**：对齐上游 `default_noise_sampler`，每条请求以请求 `seed` 初始化**单个连续随机数流**并按步序连续取样（注意上游 CPU/GPU 种子偏移规则），**不得按 `(seed, step_index)` 每步重新播种**（否则会偏离参考噪声流）；`step_index` 仅用于步序追踪与校验。
   - `ContextWindows` 必须完整对齐冻结工作流参数：`context_schedule="standard_static"`（严禁 uniform 动态漂移窗口）、`fuse_method="pyramid"`、`dim=2`、`context_stride=1`、`closed_loop=false`、`freenoise=true`、`split_conds_to_windows=false`、区分 **`cond_retain_index_list=[0]`**（conditioning 保留参考图帧 `0`）与 **`latent_retain_index_list=[]`**（生成 latent 不额外保留），并启用 **`causal_window_fix=true`**。在 `causal_window_fix=true` 下，非首窗口会在前向时前置 1 个因果锚点槽位执行并在 `pyramid` 融合前裁掉（例如档 B 第 2 个 9 槽窗口输出索引 `6..=14`，实际前向会前置索引 `5` 按 **10 槽**执行再去掉锚点），该规则同时影响数值输出、显存峰值与 `PoseBranchCache` 槽位形状。

### 2.4 前期探索观测与已踩边界（非正式基线）

以下单机探索数据仅用于设定合理目标量级，**不作为正式配对胜出证据**：
- `480×832`, `81f`（~3.4 s @ 24 fps），无分窗，`WanAnimate2Cache(gpu, int8)`：ComfyUI + SageAttention 暖态单次 `65.29 s`（未开 SageAttention 冷态 `115.63 s`），采样峰值显存 `30,265 MiB`，RSS `13.01 GiB`。
- `480×832`, `121f`（~5.0 s @ 24 fps），`ContextWindows(21, 8)`，`WanAnimate2Cache(gpu, int8)`：ComfyUI + SageAttention `211.50 s`（未开 SageAttention `284.75 s`），采样峰值显存 `30,073 MiB`，RSS `26.94 GiB`。
- `1024×576`, `121f`，`ContextWindows(9, 3)`，`WanAnimate2Cache(cpu, int8)`：ComfyUI + SageAttention 暖态多轮工程验证稳定在 `173–174 s`，无共享显存溢出。
- **已复现故障边界**：若在 32 GB 5090 上把 UMT5/CLIP 留在显存或于 `1280×720` 下使用 `ContextWindows(21, 8)` + GPU Cache，显存会撞上 `32,121 / 32,607 MiB` 触发 WDDM 共享显存溢出，GPU 功耗从 ~590 W 跌至 ~116 W 并长时间挂起。

## 3. 产品范围与接口合同

- **首个最小可运行切片（G3 入口）**：1 张参考图 + 1 段驱动视频 + 提示词，`480×832`、81 帧、24 fps、10 步 LCM、单窗 + `PoseBranchCache(gpu, int8)`，贯通 `ferrum run` 与 `ferrum serve`。它只是最小验收入口，不是最终交付范围。
- **完整产品交付范围（G4–G5）**：
  - 全部合格档位：`480×832`（`81f` / `121f`）与 `1024×576`（`121f`）；若扩展 `1280×720`，必须经独立显存/正确性/性能验收后才声明支持；
  - 独立动作提示词 `pose_prompt`（缺省继承主 `prompt`）、参考图与驱动视频首帧各自的 CLIP Vision 编码；
  - 控制参数：`pose_strength`、`reference_image_strength`、`pose_start_percent`、`pose_end_percent`；
  - 长片分段续接：`video_frame_offset` 与 `continue_motion`（单帧尾部锚定并自动对齐偏移）；
  - 音轨策略：显式 `audio_policy: "passthrough_driving" | "none"`，透传裁剪后的驱动视频音轨（明确标注为透传，绝不冒充模型生成音频）。
- **CLI 与 HTTP 统一合同**（沿用 [视频指南](video-generation.md)）：
  - `ferrum run --video-config wan-animate-2-rtx5090.json --reference image=char.png --reference video=drive.mp4 --prompt '...' --width 1024 --height 576 --num-frames 121 --fps 24 --seed 1101 --output out.mp4`
  - `ferrum serve --video-config wan-animate-2-rtx5090.json`：`POST /v1/videos`、`GET /v1/videos/{id}`、`GET /v1/videos/{id}/content`、`DELETE /v1/videos/{id}`、`/health`。
  - 宽高非 `16` 倍数、帧数非 `4n+1`、`pose_start_percent > pose_end_percent`、非法分窗参数或超预算规格在入队/加载前 fail-closed 显式拒绝；配置与能力声明反映运行中的实际模型与后端，禁用隐含环境变量组合。

## 4. 已有基础与必须改变的边界

Ferrum 主干已具备大部分底层抽象，以下模块直接复用，**不得另建第二套分配账本或平行运行时**：

- [张量工作与执行端口](../crates/ferrum-runtime/src/execution/work.rs)
- [组件会话与驻留](../crates/ferrum-execution/src/component.rs)
- [共享迭代执行协议](../crates/ferrum-engine/src/iterative_service/steps.rs) 与 [输出准入](../crates/ferrum-engine/src/iterative_service/output_gate.rs)
- [时空 latent 布局合同](../crates/ferrum-diffusion/src/spatiotemporal_latent.rs)
- [Comfy INT8 ConvRot 校验与引用源](../crates/ferrum-quantization/src/comfy_convrot.rs)
- [SM120 CUTLASS INT8 ConvRot 算子](../crates/ferrum-kernels/src/native_ops/cutlass_int8_fused_output.rs) 与 [ConvRot CUDA 发射路径](../crates/ferrum-kernels/src/backend/cuda/vnext_ops/tensor_silu/comfy_convrot.rs)
- [有界视频参考解码](../crates/ferrum-models/src/video_input.rs) 与 [FastH3 视频管线参考](../crates/ferrum-models/src/fast_h3.rs)

**必须隔离的既有模型语义（严禁混用）**：
- FastH3 的帧对齐 `17n+5`、PDD 8-eval 日程、NVFP4、稀疏 VSA FP4 与原生音频生成属于 FastH3，不得硬编码为通用视频合同；
- P-H3 的 `SingleFrameLatentShape`、SwiGLU 融合算子与 W4A8 codebook 不等于 Wan 的 `GELU(tanh)` + `int8_tensorwise` ConvRot；
- FastH3 的 `B2` 连续批处理假设不适用于 32 GB 卡上的 14B 双分支 Wan-Animate-2（但仍复用同一 `iterative_service` 的提交、排队、取消与输出交接框架）。

## 5. 核心抽象、分层职责与执行不变量

| 所在层 | 应拥有的职责 | 必须守住的边界 |
|---|---|---|
| `ferrum-types` | Wan-Animate-2 类型化配置、分窗参数、`PoseBranchCache` 策略（`gpu`/`cpu` × `bf16`/`int8`）、注意力精度档（`bf16_sdpa` / `sage_dense_v1`）、`audio_policy`、进度与能力声明 | 不持有设备 handle、模型推导逻辑或调度算法 |
| `ferrum-diffusion` | Checked LCM Flow-Matching Solver（`ModelSamplingSD3(shift=5.0)` + `simple` sigma 网格 + 连续单请求噪声流）；静态时序分窗与金字塔融合（`standard_static` + `dim=2` + `freenoise` + `causal_window_fix` + 分离 `cond/latent_retain_indices` + `pyramid`） | 不认识 Wan checkpoint 字段、HTTP 或 CUDA 内存策略 |
| `ferrum-quantization` | 复用 `comfy_convrot` (`int8_tensorwise`, `convrot_groupsize=256`, `[N,1]` F32 scale)；校验 UMT5 标量缩放 `F8_E4M3` 归档与内嵌 `spiece_model` 视图 | 格式解析不等于设备分配授权；不反向依赖 kernels |
| `ferrum-models` (`wan_animate2`) | 四归档包一致性与 fail-closed 校验；UMT5-XXL FP8（纯 Rust SentencePiece）；CLIP-ViT-H/14；Wan2.1 3D Causal VAE（空间/时间分块）；40 层双分支 DiT；受管 `PoseBranchCache` 逻辑契约与组件执行计划 | 不签发物理执行授权，不私建分配器，不以模型名选择服务调度 |
| `ferrum-runtime` / `ferrum-kernels` | 验证并补齐 SM120 `comfy_convrot_w8a8.bf16` bias 路径与 Wan 形状覆盖；稠密非因果 `BF16` SDPA 与显式可选 Dense SageAttention（pinned lock）；受管锁页双缓冲异步 H2D 拷贝原语 | 精确档与量化注意力档分开标识；所有 workspace、stream 与 staging 纳入既有 runtime 账本 |
| `ferrum-execution` / `ferrum-engine` | 复用唯一受管迭代 worker 协调 Conditioning → Pose 预计算/缓存 → 10 步 LCM 去噪 → `trim_latent` → VAE Decode → MP4 封装；步边界取消与故障回收 | 不另起第二套服务线程或平行 `wan_worker`；HTTP 与编解码不阻塞去噪热循环 |
| `ferrum-output` / CLI / server | 复用 `ferrum-video-jobs-v1` 作业存储、reader lease、有界 FFmpeg/ffprobe 编解码、驱动音轨透传与 `wan-animate-2-rtx5090.json` 预设 | `run` 与 `serve` 共用同一装配与校验入口，不经本地 HTTP 绕行 |

依赖严格保持既有单向闭包：`engine → scheduler → execution → {runtime, interfaces} → types`，`models`/`quantization` 提供契约与计划，`kernels` 实现 `runtime` 端口，严禁引入依赖环。

### 5.1 共享迭代执行协议与单卡 `B=1` 事务

- Wan-Animate-2 接入既有 `iterative_service`，复用请求入队、资源准入、单步提交、completion fence、取消与输出准入机制；保留 Qwen/P-H3/FastH3 既有测试不回退。
- 每个请求独立持有 conditioning 引用、目标 latent、LCM continuation、确定性连续 RNG 状态（记录 `seed` 与步序游标）、分窗状态、`PoseBranchCache` 生命周期所有权与取消标志。
- 一次执行在 `NotSubmitted → Submitted → DeviceTerminal → ModelCommitted` 之间严格推进；只有证明未提交的工作允许等待重试，取消/卸载/缓冲复用必须发生在对应 completion fence 之后。

### 5.2 时空几何、双分支状态与长片续接

- 复用 `ferrum-diffusion::SpatiotemporalLatentShape` 表达 `[1, 16, T, H/8, W/8]` 与 `(1,2,2)` patch 变换；所有维度乘积、字节数和缓存需求在分配前做溢出与预算检查。
- 明确隔离“参考图槽位（frame 0）”、“目标生成帧（frames 1..f_gen-1）”与“动作驱动帧（pose 0..f_pose-1）”三类 typed 区域；参考与动作 latent 在去噪步推进中只读不变。
- `continue_motion` 仅取前段最后 1 帧作为续接运动锚点，并按参考合同回退 `video_frame_offset`、在拼装最终视频时裁剪重叠帧 `trim_image`。

### 5.3 LCM 求解器与静态时序分窗

- 在 `ferrum-diffusion` 落地独立的 checked `FlowMatchLcmSchedule` / `ModelSamplingSd3Shift(5.0)` 合同，覆盖 `simple` sigma 采样与单请求连续随机数流噪声注入（不每步重播种子），**不得借用普通 Euler 充当 LCM**。
- `ContextWindows` 抽象与模型解耦：输入总时间步 `f_gen`、`dim=2`、`context_length`、`context_overlap`、`freenoise`、`causal_window_fix` 及分离的 `cond_retain_index_list` / `latent_retain_index_list`，输出确定性的窗口执行索引列表（含因果锚点槽位）、裁剪后输出索引列表与每窗 `pyramid` 融合权重；预算核算必须以**含因果锚点的实际前向槽位数**（如 9 槽窗实际按 10 槽前向）为准，并验证所有输出帧权重和恒正、归约无零除或越界。
- 每个静态窗口拥有独立的 `PoseBranchCache` 键：**窗口首次启用动作分支（落入 `[pose_start_percent, pose_end_percent]`）且未命中缓存时运行完整 40 层 `forward_pose` 构建缓存；后续启用动作分支的步中，当该窗缓存完整且仍驻留（未被容量压力淘汰）时通过 `take` + `kv_from_input` 复用**。若发生容量淘汰，下次进入该窗时按相同规则重建，不得返回残缺块。

### 5.4 量化与稠密注意力原生算子合同

- **DiT INT8 ConvRot**：直接复用 `ferrum-quantization::comfy_convrot` 与 SM120 `cutlass-int8-fused-output`（`comfy_convrot_w8a8.bf16`）；在 G2 核验并补齐 `[N]` `BF16` bias 融合与 Wan 矩阵维度（`5120×5120`、`13824×5120`、`5120×13824`）的数值与性能覆盖。
- **UMT5 FP8**：按源包声明校验标量 `scale_weight`（`F32`）与 `F8_E4M3` 权重，复用既有 SM120 `cutlass-fp8` / `tensor_dense_fp8_bf16` 能力或受管 `F16` 路径（保留 `F16` 词嵌入与 norm 精度，不改变 UMT5 相对位置偏置语义）。
- **稠密注意力**：先用 `BF16` cuDNN SDPA / FlashAttention 建立精确基线（`head_dim=128`, `40` heads）；加速阶段通过 pinned native operator-set lock 集成 Dense SageAttention（显式配置项 `attention_policy: "sage_dense_v1"`），明确标注其数值近似范围，不静默替换精确档。
- **零外部依赖污染**：所有第三方原生 kernel 通过既有 `native-operators` source-lock 机制构建与指纹校验，不复制整个外部依赖树进仓。

### 5.5 受管容量、`PoseBranchCache` 与组件驻留生命周期

- 统一预算覆盖：DiT 静态 INT8 权重（~16.65 GB）、UMT5/CLIP/VAE 阶段性权重与激活、40 层 `PoseBranchCache`、逐帧注意力复用的 `(kbuf[1, s+hw, 40, 128], vbuf[1, s+hw, 40, 128], out[1, s, 5120])` 缓冲、VAE 空间/时间分块缓冲、Host staging 与原生库 opaque allowance。
- **组件显式卸载**：Conditioning 阶段依次完成 UMT5-XXL、CLIP-ViT-H/14 与 VAE Encode 后，**通过原组件 owner 立即释放其设备显存**再进入 40 层 DiT 去噪；DiT 权重按配置在请求间常驻复用，避免每条请求重复加载 16.65 GB 权重。
- **受管 `PoseBranchCache`（核心显存/速度杠杆）**：
  - 缓存每层块输入 `x_pose` 而非 `(k_pose, v_pose)`（省一半内存，读取时执行 `kv_from_input` 仅占整块计算的 ~4%）；
  - 支持 `store = gpu | cpu` × `dtype = bf16 | int8_convrot`（复用已有 ConvRot per-token/per-channel 量化消除 ~125× channel outlier）；
  - **`cpu` 模式异步双缓冲预取**：每窗口形状分配一对固定 ping-pong GPU staging buffer（避免每 pass 数十 GB 临时分配抖动），在独立 H2D 流上提前搬运 block `i+1` 的 INT8 `x_pose`，与 block `i` 的 `forward_gen` 计算重叠；同步后在 GPU 上反量化并计算 `kv_from_input`；
  - **取消与异常 DMA 安全**：释放或淘汰任何 `PoseBranchCache` slot 前，必须等待所有 in-flight H2D 拷贝流同步完成再解除 pinned host memory 锁定，严禁悬空 DMA。

### 5.6 作业、媒体输入输出与多实例扩展

- 复用 `ferrum-models::video_input` 的有界 FFmpeg/ffprobe 探测与解码，以及 `ferrum-output` 的 H.264/AAC MP4 编码、原子发布、durable `jobs-v1` 落盘与 reader lease；输出落盘独立限额。
- `audio_policy = "passthrough_driving"` 时，将驱动视频音轨按输出有效帧时长精确裁剪（误差 ≤ 1 帧）并随生成视频混流进同一 MP4；驱动视频无音轨或 `audio_policy = "none"` 时干净输出无音轨 MP4。
- **CPU/GPU 重叠**：上一条视频的 H.264/AAC 混流落盘与下一条排队请求的参考图/驱动视频预解码在 CPU 后台推进，不霸占 DiT 去噪主循环。
- **多实例就绪**：服务进程不持有跨请求隐藏全局状态，外部网关 + 任务队列可直接按卡数横向起 `N` 个无状态 `ferrum serve` 实例承接 4–8+ 并发。

## 6. 分阶段交付与退出条件（G0–G5）

| 阶段 | 核心交付 | 必须取得的退出证据（归档至库外） |
|---|---|---|
| **G0 立项与基线合同** | 冻结 4 份权重 SHA-256、ComfyUI `bdc63e72` 源码锚点、架构边界与第 7–8 节全部量化门槛 | 本文合入草稿分支 [#535](https://github.com/sizzlecar/ferrum-infer-rs/pull/535)，CI `Plan and validate docs` 绿灯 |
| **G1 合同、权重包与纯 Rust 编码器** | 4 归档 fail-closed 解析校验（含 UMT5 `168` 权重 + `scaled_fp8` 标记）；`ferrum-diffusion` LCM + 静态金字塔分窗合同（含 `dim=2`/`freenoise`/`causal_window_fix`/分离 retain）；归档一份可逐项核对的窗口索引、初始噪声与逐步噪声参考样本；UMT5-XXL FP8（含内嵌 `spiece_model` 与 `min_length=512`）与 CLIP-ViT-H/14 | 全量 CPU 单元测试通过；窗口/噪声样本逐项对齐；5090 上 UMT5（含短提示词补零与 mask）/CLIP 满足 §7.2 全部数值门槛 |
| **G2 Wan2.1 3D VAE 与双分支 DiT** | Wan2.1 3D Causal VAE 分块编解码；40 层 `WanAnimate2Model`（`forward_pose`/`forward_gen`/3D RoPE/`comfy_convrot_w8a8` 含 bias）；受管 `PoseBranchCache`（GPU/CPU × BF16/INT8） | 5090 上 VAE Encode/Decode、Cache 等价性与单步 DiT（`BF16 SDPA` 档）全部达到 §7.2 数值门槛 |
| **G3 端到端闭环（`run` + `serve`）** | 贯通 Conditioning → 10 步 LCM（单窗 & 静态分窗）→ `trim_latent=1` → VAE Decode → MP4（含驱动音轨透传）；接入 `iterative_service` 与 `ferrum-video-jobs-v1` | 主档 A/B 与附加档 C 全部出片，`run`/`serve` 解码帧逐像素一致，通过 §7.3 容器与人工配对画质复查 |
| **G4 性能优化与显存治理** | Dense SageAttention（显式档）、CPU `PoseBranchCache` 异步双缓冲预取、UMT5/CLIP 显式卸载、DiT 常驻、预处理/编码重叠 | 5090 正式配对 A/B 满足 §8.2 速度胜出门槛与 §7.4 显存/RSS 门槛 |
| **G5 长稳、过载排队与全仓回归** | 10 轮连续长稳、C4 过载安全排队、运行中取消收敛、`docs/wan-animate-2.md` 与预设样例、全仓回归（Linux CPU/CUDA + macOS Metal 编译） | §7–§8 全部硬门槛绿灯，PR 由 Draft 转为 Ready for Review |

每阶段切片必须可独立编译运行且有真实调用者；禁止先铺大量未接线 trait 或留 `unsupported` 占位后宣称阶段完成。

## 7. 正确性、质量与资源量化验收标准

所有数值误差界与资源阈值在实现前冻结；越界必须定位根因，**严禁事后放宽以接受候选**。

### 7.1 构建与硬件无关合同测试（Gate 1A）

- `cargo fmt --all -- --check`、`cargo check --workspace --all-targets`、`cargo test --workspace --all-targets`、`cargo clippy --workspace --all-targets -- -A warnings` 退出码全部为 **`0`**（失败 **`0`**）；
- macOS Metal 全目标编译检查与 Linux CUDA CLI 编译检查退出码均为 **`0`**；
- 新增硬件无关 Rust 测试至少覆盖：4 归档缺失/损坏/未知 `comfy_quant` 拒绝（含 UMT5 `168` 权重与零长 `scaled_fp8` 标记校验）、非 `16` 倍数分辨率与非 `4n+1` 帧数拒绝、3D RoPE pose 偏移（`t_start=1, shift_x=w_patches`）、LCM + `shift=5.0` sigma 网格与连续噪声流（对照 G1 冻结初始/逐步噪声样本）、`standard_static + dim=2 + freenoise + causal_window_fix + 分离 cond/latent_retain + pyramid` 窗口索引（含 9 槽窗→10 槽锚点前向）与权重归一化、`PoseBranchCache` 延迟构建/命中复用/淘汰重建/取消零残留、`audio_policy` 与 `trim_latent=1` 边界。

### 7.2 SM120 CUDA 逐组件数值对齐（Gate 1B）

以下全部在 RTX 5090、固定输入与同 seed、**`BF16 SDPA` 精确参考档**下对比 ComfyUI `bdc63e72`：

| 验证对象 | 对照基线 | 量化通过门槛 |
|---|---|---|
| `ComfyConvRot W8A8 BF16`（含 bias） | CPU F32/F64 参考 oracle | 继承既有 CUTLASS INT8 数值合同，**不放宽**既有 ULP/误差界 |
| UMT5-XXL FP8（含内嵌 SentencePiece） | ComfyUI `CLIPTextEncode` | 以短提示词（`< 512` token）逐项对照：补齐至 `min_length=512` 的完整 Token ID 序列与 `attention_mask` **`100%` 逐位一致（0 差异）**；有效 token hidden state 余弦相似度 **`≥ 0.999`**，相对 L2 误差 **`≤ 1.5%`**，且被 mask 尾部按 `zero_out_masked=true` 归零 |
| CLIP-ViT-H/14（`crop="none"`） | ComfyUI `CLIPVisionEncode` | `[1, 257, 1280]` 倒数第二层特征余弦相似度 **`≥ 0.9995`**，相对 L2 误差 **`≤ 0.5%`** |
| Wan2.1 3D Causal VAE Encode | ComfyUI `vae.encode` | 输出 `[1, 16, T, H/8, W/8]` 相对 L2 误差 **`≤ 1.0%`**，`NaN/Inf = 0` |
| Wan2.1 3D Causal VAE Decode（同输入 latent） | ComfyUI `vae.decode` | 全帧 **PSNR `≥ 38.0 dB`**、**RGB MAE `≤ 2.0 / 255`**，无分块接缝突变 |
| `PoseBranchCache(bf16)` 命中读回等价性 | 同配置无 Cache `forward_pose` | **必须在已确认缓存命中的读回步骤（`cache_hit=true`，走 `take` + `kv_from_input`，不得仅测首次写入步）**验证：单步 DiT 速度场输出最大相对误差 **`≤ 1e-3`** |
| `PoseBranchCache(int8 ConvRot)` 命中读回精度 | 同步 `PoseBranchCache(bf16)` 命中读回 | **必须在已确认缓存命中的读回步骤（`cache_hit=true`，完整经过 INT8 ConvRot 反量化 + `kv_from_input`）**验证：单步 DiT 速度场余弦相似度 **`≥ 0.999`**，相对 L2 误差 **`≤ 2.0%`** |
| 单步 DiT 完整前向（`BF16 SDPA` 档） | ComfyUI 单步 DiT（`BF16 SDPA`） | 同初始噪声与 latent 下，速度场预测余弦相似度 **`≥ 0.998`**，相对 L2 误差 **`≤ 3.0%`** |
| `ferrum run` vs `ferrum serve` 一致性 | 相同输入、seed、配置 | 解码原始 RGB 帧逐像素差异 **`= 0`**（或 MP4 SHA-256 逐字节一致） |

### 7.3 端到端视频产物与配对视觉质量（Gate 2）

- **最小验收样本集**：至少 **3 组**独立的人物参考图 + 驱动视频（含带音轨驱动视频），覆盖主档 A（`480×832`, `81f`）、主档 B（`1024×576`, `121f`）与附加档 C（`480×832`, `121f`）。
- **容器与解码硬门槛（`100%` 样本通过，失败 **`= 0`**）**：
  - `ffprobe` 校验分辨率、帧率、像素格式 `yuv420p`、帧数严格等于请求值（`81` / `121`），确认 `trim_latent=1` 生效（第 0 输出帧无参考图静态闪帧泄漏）；
  - `ffmpeg -v error -i out.mp4 -f null -` 退出码 **`0`** 且 stderr 错误 **`0` 字节**；
  - `audio_policy=passthrough_driving` 且输入含音轨时，输出含有效 AAC 音轨，音画时长差 **`≤ 1 帧`（`≤ 42 ms @ 24 fps`）**；
  - 全帧无黑帧/绿帧/`NaN` 块（每帧亮度标准差 `> 0`）。
- **人工配对画质复查**：同输入、同 seed、同 10 步 LCM 与**同注意力精度档**下，与 ComfyUI 参考视频每 16 帧并排抽帧并完整回放复查，确认人物身份保持、面部/手部/肢体动作跟随、背景提示词遵循与时序连贯性**不弱于基线**；禁止用单一 SSIM/PSNR 分数代替画质验收。

### 7.4 显存、内存、长稳与并发排队硬边界（Gate 4）

| 检查项 | 验收方式 | 量化通过门槛 |
|---|---|---|
| **零共享显存溢出** | `≤ 500 ms` 间隔采集 `nvidia-smi` 整卡显存与功耗（明确记为采样下界） | 受管设备预算 **`≤ 29 GiB`**；全部合格档位整卡峰值 **`≤ 30,720 MiB`（30.0 GiB）**；去噪阶段无 paging 引起的持续低功耗（`< 250 W` 且单步耗时暴涨 `> 2×`）挂起 |
| **主机内存与编码器卸载** | 采样服务进程 `VmRSS` 峰值与组件退休日志 | 档 A Peak RSS **`≤ 20 GiB`**；档 B Peak RSS **`≤ 32 GiB`**；UMT5/CLIP 在 conditioning 后经原 owner 释放显存 |
| **10 轮连续长稳（Soak）** | 同一 `ferrum serve` 进程连续跑 **≥ 10 轮**不同新输入（交替覆盖档 A 与档 B） | **`10/10` 成功（0 OOM / 0 hang）**；第 10 轮相对第 2 轮（稳态后）耗时漂移 **`≤ +3%`**；空闲态非预期受管 Host/Device 账本残留 **`= 0 B`**；RSS 相对第 2 轮峰值增长 **`≤ 512 MiB`** |
| **C4 并发过载排队** | 单卡 `ferrum serve` 同时提交 4 条同档新输入请求 | **`4/4` 串行有序完成（`rejected=0`, `failed=0`, `0` OOM）**；总墙钟 **`≤ 4 × C1_median × 1.05`**；`/health` 准确报告 `active / pending / preparing` |
| **运行中取消收敛** | 对排队中与去噪中请求分别发送 `DELETE /v1/videos/{id}` | 排队请求 **`≤ 1 s`** 内收敛为 `cancelled`；去噪中请求在**当前去噪步边界（`≤ 1 step`）**安全终止、同步拷贝流并释放 `PoseBranchCache` 与临时缓冲；紧随其后的正常请求 **`100%` 成功** |

### 7.5 仓库卫生与多实例就绪（Gate 5）

- 纯 Rust 推理链路（无 Python/ComfyUI 进程依赖），零大权重、零第三方源码树、零视频/日志/trace 入库；新增原生算子全部走 pinned native operator-set lock；
- 服务进程无跨请求隐式状态，可直接按“1 卡 = 1 Worker（`B=1`）”水平扩展至 4–8+ 并发；
- 交付 `docs/wan-animate-2.md` 使用指南与 `crates/ferrum-cli/examples/config/wan-animate-2-rtx5090.json` 显式配置样例，诚实披露合格范围与未验证边界。

## 8. 性能比较合同与防踩坑纪律

### 8.1 固定主工作负载与配对协议

- **同机串行独占**：Ferrum 与 ComfyUI（`bdc63e72`）在同一张 RTX 5090 上串行独占 GPU；两侧使用完全相同的 4 份权重、10 步 LCM、`shift=5.0`、`cfg=1.0`、相同分窗参数与 `PoseBranchCache(int8)`，且**同注意力精度档**（主表双方均开 SageAttention；另保留 `BF16 SDPA` 对照单元，绝不跨档混比）；不得故意关闭 ComfyUI 默认加速。
- **暖态新输入与不可变清单**：正式 A/B 开始前，将请求清单、样本哈希、seed、重复数、AB/BA 交替顺序、统计方法与停止规则写入库外不可变实验清单。预热使用清单外输入；所有计时请求使用不命中结果缓存的新输入。
- **统计口径**：每个主档至少 **3 个配对重复 × 每轮 ≥ 2 条不同新输入**（每档每引擎 **≥ 6 条计时请求**）。以重复为单位计算 `Ferrum / ComfyUI` 端到端中位耗时几何均值比值与 95% 置信区间；**所有失败、超时、拒绝与未完成均计入分母**，禁止筛除失败样本。
- **端到端计时范围**：包含客户端提交、输入解码、Conditioning、Pose 预计算、10 步去噪、VAE 解码、H.264/AAC 编码与完整产物下载；产物解码验证在计时窗外执行。同时采集非重叠分阶段耗时（UMT5 / CLIP / VAE Encode / Pose / Gen / VAE Decode / 编码传输），严禁把嵌套区间直接相加。

### 8.2 胜出条件（Gate 3）

| 档位 | 固定规格 | 胜出比值门槛（95% CI 上界） | 目标 / 经验 P99 上限 | 有效完成率 |
|---|---|---|---|---|
| **主档 A（短片高速）** | `480×832`, `81f` (~3.4 s), 10 步 LCM, 无分窗, `PoseBranchCache(gpu, int8)` | `Ferrum / ComfyUI` **`< 0.85`**（端到端提速 **≥ 15%**） | 目标 `≤ 55 s` / 经验 **P99 `≤ 75 s`** | **`100%`** |
| **主档 B（5 秒高画质）** | `1024×576`, `121f` (~5.0 s), 10 步 LCM, `ContextWindows(9,3,standard_static,pyramid)`, `PoseBranchCache(cpu, int8)` | `Ferrum / ComfyUI` **`< 0.85`**（端到端提速 **≥ 15%**） | 目标 `≤ 145 s` / 经验 **P99 `≤ 165 s`** | **`100%`** |
| **附加档 C（5 秒 480p）** | `480×832`, `121f` (~5.0 s), 10 步 LCM, `ContextWindows(21,8,standard_static,pyramid)` | `Ferrum / ComfyUI` **`< 1.00`**（不慢于基线） | 经验 **P99 `≤ 200 s`** | **`100%`** |

- 短试验仅用于瓶颈定位与方差估计，不进入正式胜出表；结果不显著时如实报告“未证明胜出”，禁止反复查看结果并追加样本直到显著；小样本 P99 明确标为**经验分位**，不冒称生产长尾承诺。
- GPU 采样峰值明确标注为**采样下界**（记录采样间隔、漏采次数），不用配置 cap 或框架 allocated 替代整卡实测峰值。

### 8.3 开发纪律与防重复踩坑清单

1. **先测后改、小切片闭环**：每项优化必须对应已定位的阶段瓶颈，避免脱离端到端数据盲目堆砌微优化；失败和回退记录完整保留在 §9。
2. **已知高危陷阱（严禁重踩）**：
   - **UMT5 相对位置偏置与最短填充**：每层独立权重（24 份）、FP8 归档为 `168` 个线性权重 + `1` 个零长 `scaled_fp8` 标记；分词必须遵守 `min_length=512`（EOS 后以 `0` 补齐）、`pad_with_end=false`、`zero_out_masked=true`，不可按 T5 v1.1 复用第 0 层偏置或跳过 512 补零。
   - **Wan2.1 VAE 真实维度**：以 safetensors 实际 tensor shape（`dim=96, z_dim=16`）为准，不盲信 Python 构造器默认值（`dim=128, z_dim=4`）。
   - **分窗因果锚点与连续 RNG**：分窗日程必须为 `standard_static` + `dim=2` + `freenoise=true` + `causal_window_fix=true` + 分离 `cond_retain_index_list=[0]` / `latent_retain_index_list=[]`（按含锚点的实际前向槽位数核算显存与 Cache）；LCM 噪声使用单请求连续随机数流，不得按 `(seed, step_index)` 每步重播种子。
   - **Cache 读回验证与首步陷阱**：无分窗首步写 Cache 时当步直接使用刚算出的 K/V 而不读回 Cache，因此精度测试必须覆盖已确认命中的后续读回步（`cache_hit=true`）。
   - **显存 30 GiB 警戒线**：在 WSL2 / 32 GB 5090 上任何超 `~31 GiB` 的隐式分配都会触发 WDDM 共享显存 paging 断崖；编码器用完即卸、`121f`/`576p+` 走 CPU INT8 `PoseBranchCache` + 固定双缓冲 staging。
   - **异步拷贝取消安全**：CPU `PoseBranchCache` 在取消或淘汰 slot 时必须先同步拷贝流再释放锁页内存。

## 9. 进展与验收日志（倒序维护）

- **2026-12-02（G0 完成，进入 G1 待启动）**：
  - 在 RTX 5090 上完成 `Comfy-Org/Wan-Animate-2` 蒸馏 INT8 ConvRot 4 份归档（24.90 GB）校验与 SHA-256 冻结；核对全部 safetensors 头文件与 ComfyUI `bdc63e72` 源码，确认 480 个量化线性层全部为 `int8_tensorwise + convrot(group=256)`，与 Ferrum 既有 [comfy_convrot.rs](../crates/ferrum-quantization/src/comfy_convrot.rs) 及 SM120 [cutlass_int8_fused_output.rs](../crates/ferrum-kernels/src/native_ops/cutlass_int8_fused_output.rs) 直接兼容；
  - 冻结本 Goal 开发文档与 5 项量化验收门槛，提交草稿 PR [#535](https://github.com/sizzlecar/ferrum-infer-rs/pull/535)（独立工作树 `/Users/chejinxuan/rust_ws/ferrum-wan-animate-2-20261202`，分支 `feat/wan-animate-2-5090`）。当前无实现代码，无正式配对性能证据。
  - **G1 首步清单**：
    1. 在 `ferrum-models` 新增 `wan_animate2` 权重包解析、metadata/shape/`comfy_quant` fail-closed 合同及单元测试（覆盖 UMT5 `168` FP8 线性权重 + 零长 `scaled_fp8` 标记）；
    2. 在 `ferrum-diffusion` 落地 `ModelSamplingSd3Shift(5.0)` + `FlowMatchLcmSchedule`（连续单请求噪声流）与 `ContextWindows(standard_static, dim=2, freenoise=true, causal_window_fix=true, cond_retain=[0], latent_retain=[], pyramid)` 合同测试，并从 ComfyUI `bdc63e72` 冻结一份可逐项核对的窗口索引（含锚点）、初始噪声与逐步噪声样本；
    3. 落地 UMT5-XXL FP8（含内嵌 `spiece_model` 纯 Rust 分词与 `min_length=512` 补零）与 CLIP-ViT-H/14，在 5090 上对照 ComfyUI `bdc63e72` 完成 Gate 1B 数值验收（短提示词完整 token ID + `attention_mask` 逐位一致）。
