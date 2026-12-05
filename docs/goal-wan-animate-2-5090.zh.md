# Goal：Wan-Animate-2（万象）原生视频推理、显存治理与 RTX 5090 性能

> **G1–G3 已验收，G4–G6 进行中**（草稿 PR [#535](https://github.com/sizzlecar/ferrum-infer-rs/pull/535)）。本文规定 Wan-Animate-2 接入 Ferrum 的架构边界与验收条件。正式支持须满足第 7–8 节的全部硬门槛。已完成的实机结果与待验项目见第 9 节。

## 1. 目标、授权与操作红线

### 1.1 用户目标、架构第一原则与完成定义

用户目标：Ferrum 原生支持 **`Wan-Animate-2`（`Wan-AI/Wan2.2-Animate-2-14B`，Apache 2.0）** 的角色动画生成（参考图 + 驱动视频 + 提示词 → 角色动作迁移视频），在指定 RTX 5090（32 GB, SM120）上稳定运行并在同 checkpoint、同质量配置下端到端显著快于 ComfyUI 基线。

**架构第一原则（绝不打补丁）**：沿用 [统一执行架构原则](goal-architecture-refactor.zh.md#1-目标与第一原则)——**正确性、性能、良好架构是第一原则；最小改动不是原则**。Wan-Animate-2 是 Ferrum 的第二个视频模型家族，必须借此把当前围绕 FastH3 单模型长出来的视频栈重构为**干净的多家族视频架构**，而不是在 FastH3 上硬塞分支或复制粘贴平行实现。以下四类“补丁式接入”在任何阶段均明确禁止：
- 禁止把 Wan 挂进 `cuda-fast-h3` feature 或在 FastH3 配置/执行路径上堆 `Option<Wan...>` / `if model == "wan"` 特判；
- 禁止为绕过强制 32 kHz 音轨校验而给无音轨视频伪造全零静音 PCM，或把驱动视频透传音轨伪装成模型生成音频；
- 禁止整文件复制 `fast_h3/worker.rs`、`fast_h3/cuda.rs` 另起第二套视频 worker / CUDA 初始化状态机，或把 UMT5 / CLIP-ViT-H / Wan2.1 VAE / Wan DiT 全部锁死在 `wan_animate2` 私有目录里；
- 禁止造无人使用的空插件框架或提前写无调用者的 Wan T2V/I2V 占位符——抽象必须由真实调用方（FastH3 与 Wan-Animate-2）共同验证。

完成意味着：
- 视频公共层（配置分派、请求/能力合同、CUDA 运行时配置、共享迭代视频 worker、可选音轨 MP4 编码）完成多家族解耦且 **FastH3 先行零回归通过**；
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

### 2.1 冻结权重包（G1–G6 唯一对照身份）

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
   - 图文交叉注意力（`WanI2VCrossAttention`）：**严禁将图像与文本拼成单次 `KV = 257 + text_len` 的一次 Softmax**。必须使用同一份 `Q` 分别执行两次独立注意力并相加后再过输出投影 `o`：
     1. 文本分支：`Attn_txt = DenseAttn(Q, K_txt, V_txt)`（实际有效文本长度，走当前配置的注意力精度档）；
     2. 图像分支：`Attn_img = BF16_SDPA(Q, K_img, V_img)`（`257` 个 CLIP 图像 token，**显式禁用低精度量化注意力如 Sage，强制高精度 `BF16`**——上游源码记录低精度注意力在图像分支可能产生 `NaN`）；
     3. 合并输出：`o(Attn_txt + Attn_img)`。
   - 逐帧交叉-自注意力（`forward_gen`）：设 `s = f_gen * hw`；生成帧 `0`（参考图槽位）仅对全部 `s` 个生成 token 做注意力（`reference_strength != 1.0` 时缩放 `v[:, :hw]`）；生成帧 `j ∈ 1..f_gen-1` 对 `s` 个生成 token 拼接动作帧 `j-1` 的 `hw` 个 token（共 `s + hw` 个 KV token）做注意力（`pose_strength != 1.0` 时缩放 `v_pose`）。在 `[pose_start_percent, pose_end_percent]` 窗外完全跳过动作分支与逐帧循环，退化为普通全序列自注意力。
   - 量化边界：480 个线性层保持 `int8_tensorwise + convrot(group=256)` 物理存储；输入激活先做 `group=256` ConvRot 旋转并按行动态量化为 `I8`（产生逐行激活尺度 `row_scales[row]`），经 `I8×I8→I32` 累加后按 `((acc as f32) * row_scales[row]) * weight_scale[out]` 反缩放（严格对齐 [a8_reference.rs](../crates/ferrum-quantization/src/comfy_convrot/a8_reference.rs#L205)）再加 `BF16` bias；非量化层保持 `BF16`；**禁止静默全量反量化为 BF16**。

2. **两条独立注意力数值路线（必须分开建档，禁止混比）**：
   - **精确参考档（`bf16_sdpa`）**：非因果稠密 `BF16` QKV、`F32` softmax 累加、`BF16` 输出（cuDNN SDPA / FlashAttention），用于 Gate 1 数值对齐与默认安全基线。
   - **量化加速档（`sage_dense_v1`，显式 opt-in）**：冻结 SageAttention 1.0.6 的稠密路径（`smooth_k=False`）。BF16 Q/K 以 128/64 行分块量化为 INT8，半值向远离零方向舍入，Q 的 scale 包含 `log2(e)/sqrt(128)`。P/V 转 FP16，每个 K64 分块做 FP16 点积，分块间以 FP32 累加并回写 BF16，通过 pinned native operator-set lock 集成；仅允许与开启 `--use-sage-attention` 的 ComfyUI 同档比较。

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
   - `ContextWindows` 必须完整对齐冻结工作流参数：`context_schedule="standard_static"`（严禁 uniform 动态漂移窗口）、`fuse_method="pyramid"`、`dim=2`、`context_stride=1`、`closed_loop=false`、`freenoise=true`、`split_conds_to_windows=false`、区分 **`cond_retain_index_list=[0]`**（conditioning 保留参考图帧 `0`）与 **`latent_retain_index_list=[]`**（生成 latent 不额外保留），并启用 **`causal_window_fix=true`**。
     - **因果锚点**：在 `causal_window_fix=true` 下，非首窗口会在前向时前置 1 个因果锚点槽位执行并在 `pyramid` 融合前裁掉（例如档 B 第 2 个 9 槽窗口输出索引 `6..=14`，实际前向会前置索引 `5` 按 **10 槽**执行再去掉锚点），该规则同时影响数值输出、显存峰值与 `PoseBranchCache` 槽位形状。
     - **FreeNoise 初始噪声变换**：`freenoise=true` 会在**进入 LCM 循环之前**使用独立带种子随机数流对初始噪声沿时间维重排并复制（例如档 B `(9, 3)` 会把槽 `0..=5` 的一次置换复制到 `9..=14`）；该变换必须挂接在请求初始噪声准备阶段，否则窗口全对也会从第 0 步起偏离基线。

### 2.4 前期探索观测与已踩边界（非正式基线）

以下单机探索数据仅用于设定合理目标量级，**不作为正式配对胜出证据**：
- `480×832`, `81f`（~3.4 s @ 24 fps），无分窗，`WanAnimate2Cache(gpu, int8)`：ComfyUI + SageAttention 暖态单次 `65.29 s`（未开 SageAttention 冷态 `115.63 s`），采样峰值显存 `30,265 MiB`，RSS `13.01 GiB`。
- `480×832`, `121f`（~5.0 s @ 24 fps），`ContextWindows(21, 8)`，`WanAnimate2Cache(gpu, int8)`：ComfyUI + SageAttention `211.50 s`（未开 SageAttention `284.75 s`），采样峰值显存 `30,073 MiB`，RSS `26.94 GiB`。
- `1024×576`, `121f`，`ContextWindows(9, 3)`，`WanAnimate2Cache(cpu, int8)`：ComfyUI + SageAttention 暖态多轮工程验证稳定在 `173–174 s`，无共享显存溢出。
- **已复现故障边界**：若在 32 GB 5090 上把 UMT5/CLIP 留在显存或于 `1280×720` 下使用 `ContextWindows(21, 8)` + GPU Cache，显存会撞上 `32,121 / 32,607 MiB` 触发 WDDM 共享显存溢出，GPU 功耗从 ~590 W 跌至 ~116 W 并长时间挂起。

## 3. 产品范围与接口合同

- **首个最小可运行切片（G4 入口）**：1 张参考图 + 1 段驱动视频 + 提示词，`480×832`、81 帧、24 fps、10 步 LCM、单窗 + `PoseBranchCache(gpu, int8)`，贯通 `ferrum run` 与 `ferrum serve`。它只是最小验收入口，不是最终交付范围。
- **完整产品交付范围（G4–G6）**：
  - 全部合格档位：`480×832`（`81f` / `121f`）与 `1024×576`（`121f`）；若扩展 `1280×720`，必须经独立显存/正确性/性能验收后才声明支持；
  - 独立动作提示词 `pose_prompt`（缺省继承主 `prompt`）、参考图与驱动视频首帧各自的 CLIP Vision 编码；
  - 控制参数：`pose_strength`、`reference_image_strength`、`pose_start_percent`、`pose_end_percent`；
  - 长片分段续接：`video_frame_offset` 与 `continue_motion`（上一段生成末帧通过显式类型化角色字段传入，区别于角色 `reference_image`；画面帧解码、重叠帧回退与透传音轨起止采样点必须共用同一段源时间区间）；
  - 音轨策略：显式 `audio_policy: "passthrough_driving" | "none"`，透传与当前片段源时间区间严格对齐的驱动视频音轨（明确标注为透传，绝不冒充模型生成音频）。
- **CLI 与 HTTP 统一合同**（沿用 [视频指南](video-generation.md)）：
  - 最终 HTTP 交付按 OpenAI Videos API 验收。先完成性能优化，再用官方 SDK 指向 `ferrum serve`，以参考图、提示词和 10 秒驱动视频创建任务、轮询至完成并下载 5 秒横屏 MP4。驱动视频按 Wan 扩展传入。现有 `ferrum-video-jobs-v1` 的整片测速记录用于性能比较，SDK 兼容性单独实测。
  - `ferrum run --video-config wan-animate-2-rtx5090.json --reference image=char.png --reference video=drive.mp4 --prompt '...' --width 1024 --height 576 --num-frames 121 --fps 24 --seed 1101 --output out.mp4`
  - `ferrum serve --video-config wan-animate-2-rtx5090.json`：`POST /v1/videos`、`GET /v1/videos/{id}`、`GET /v1/videos/{id}/content`、`DELETE /v1/videos/{id}`、`/health`。
  - 宽高非 `16` 倍数、帧数非 `4n+1`、`pose_start_percent > pose_end_percent`、非法分窗参数或超预算规格在入队/加载前 fail-closed 显式拒绝；配置与能力声明反映运行中的实际模型与后端，禁用隐含环境变量组合。

## 4. 现有视频栈单模型耦合审计与必须先做的架构重构

### 4.1 可直接复用的底层抽象（继续作为唯一权威）

以下底层基础设施本身已模型无关，直接复用，**不得另建第二套分配账本、并发队列或平行运行时**：

- [张量工作与执行端口](../crates/ferrum-runtime/src/execution/work.rs)
- [组件会话与驻留](../crates/ferrum-execution/src/component.rs)
- [共享迭代执行协议](../crates/ferrum-engine/src/iterative_service/steps.rs) 与 [输出准入](../crates/ferrum-engine/src/iterative_service/output_gate.rs)
- [时空 latent 布局合同](../crates/ferrum-diffusion/src/spatiotemporal_latent.rs)
- [Comfy INT8 ConvRot 校验与引用源](../crates/ferrum-quantization/src/comfy_convrot.rs)
- [SM120 CUTLASS INT8 ConvRot 算子](../crates/ferrum-kernels/src/native_ops/cutlass_int8_fused_output.rs) 与 [ConvRot CUDA 发射路径](../crates/ferrum-kernels/src/backend/cuda/vnext_ops/tensor_silu/comfy_convrot.rs)
- [非因果 `Q != KV` BF16 交叉注意力合同](../crates/ferrum-runtime/src/standard_operations/cross_attention_bf16.rs#L11)（可直接承载图文两次独立交叉注意力与精确档逐帧注意力）
- [有界视频参考解码](../crates/ferrum-models/src/video_input.rs) 与 [图像多架构显式分派范例](../crates/ferrum-cli/src/commands/image_product/document.rs)

### 4.2 现状审计：主干视频栈的 7 处单模型耦合（必须在 G1 重构，禁止打补丁）

静态审计当前主干（`89259ad2e`）确认，现有视频入口是围绕 FastH3 单模型直接长出来的，存在以下 7 处必须重构的结构性耦合：

| # | 现有代码位置与单模型耦合事实 | 禁止的补丁做法 | 必须在 G1 落地的架构重构 |
|---|---|---|---|
| 1 | [mp4.rs](../crates/ferrum-output/src/mp4.rs#L68-L73) 的 `VideoAudioSpec::validate` 写死 `audio_sample_rate == 32000 && audio_sample_frames > 0`；[output.rs](../crates/ferrum-engine/src/video_generation/output.rs#L17-L21) 的 `RawVideoOutput` 强制持有非空 `stereo_f32le` | 给无音轨视频伪造 32 kHz 全零静音 PCM，或强行重采样驱动音频冒充模型生成 | 把 `VideoAudioSpec` / `RawVideoOutput` / `Mp4Encoder` 升级为 **`Option<AudioTrackSpec>` + `Option<ManagedHostBytes>`**（支持纯视频 H.264 MP4 与显式采样率音频轨，如 32/44.1/48 kHz）；FastH3 声明 `Some(32 kHz)` 行为不变 |
| 2 | [video_product.rs](../crates/ferrum-cli/src/commands/video_product.rs#L5-L12) 与 [service.rs](../crates/ferrum-engine/src/video_generation/service.rs#L68) 把整个视频入口及 `VideoService::start_worker` / `run_with_worker` 焊死在 `#[cfg(feature = "cuda-fast-h3")]`；[run.rs](../crates/ferrum-cli/src/commands/run.rs#L715-L719) 在读配置前就把默认帧数填成 `124`（违反 Wan 的 `4n+1`）；[configuration.rs](../crates/ferrum-cli/src/commands/video_product/configuration.rs#L33-L59) 与 [execution.rs](../crates/ferrum-cli/src/commands/video_product/execution.rs#L19-L42) 无架构分派，直接写死 `FastH3Pipeline` 与 `fast_h3::REFERENCE_LIMITS` | 把 Wan 塞进 `cuda-fast-h3` feature，或在单一 `Configuration` 加 `Option<Wan...>`、在 `run.rs` 靠文件名猜默认帧数 | 1) 解除视频公共壳与 `VideoService` 对 `cuda-fast-h3` 的硬绑定；2) 参照 [ImageProductDocument](../crates/ferrum-cli/src/commands/image_product/document.rs) 引入显式 **`VideoProductDocument`**（缺失 `architecture` 仅兼容历史 FastH3，显式 `"wan_animate_2"` 走独立严格 schema 绝不回退）；3) `run.rs` 将 `width/height/num_frames/fps` 保持 `Option<_>`，全部请求默认值交由已选中的家族提供；4) `execution.rs` 只面向统一 **`VideoPipeline`** 接口 |
| 3 | [fast_h3/cuda.rs](../crates/ferrum-engine/src/video_generation/fast_h3/cuda.rs#L19-L54) 的 `FastH3CudaConfig` 19 个字段均模型无关，但 [cuda.rs:165-167](../crates/ferrum-engine/src/video_generation/fast_h3/cuda.rs#L165-L167) 在创建 `CudaDeviceRuntime` **之前**就无条件启用 FastH3 的 `cutlass_nvfp4` 和 `sage_vsa_fp4` | 只抽 19 个配置字段而保留无条件 VSA/NVFP4 设备启用，或复制一份 `WanCudaConfig` | 上提模型无关的 `VideoCudaRuntimeConfig` 与共享装配器，**将设备能力启用钩子与 `OperationProvider` 注册一并下放给已选中的模型家族（贯穿到 `CudaDeviceRuntime` 创建之前）**，确保独立构建的 Wan 无需 NVFP4/VSA 产物即可启动 |
| 4 | [fast_h3/worker.rs](../crates/ferrum-engine/src/video_generation/fast_h3/worker.rs#L115-L160) 实现了通用的 `BatchWorker<VideoGenerationRequest, RawVideoOutput>` 多阶段状态机，但把 `ReadyFastH3Request` 与 `DenoisingStage` 绑定到了 FastH3 | 整文件复制成 `wan_worker.rs` 维护两套生命周期/取消/退休状态机 | 将 `prepare → admit → condition → stage suspend/restore → advance → fence → decode → retirement` 骨架泛化为 **`IterativeVideoWorker<R, P, C, S>`**，**FastH3 先迁回复用并删除重复代码**；FastH3 保留 B1/B2 兼容策略，Wan 注入 B1 + ContextWindow 策略 |
| 5 | [video_generation/request.rs](../crates/ferrum-engine/src/video_generation/request.rs#L18-L32)、[composition.rs](../crates/ferrum-engine/src/video_generation/fast_h3/composition.rs#L49-L78) 与 [axum_server/videos/request.rs](../crates/ferrum-server/src/axum_server/videos/request.rs#L17-L31) 的输出规格解析只看 `parameters`（无法结合驱动视频音轨），且无能力驱动的扩展参数边界 | 往 `VideoGenerationParameters` 顶层硬塞 Wan 专属字段并让 FastH3 静默忽略 | 建立显式类型化的请求能力与可选扩展参数块（如 `motion_control` / `pose_prompt` / `audio_policy` / `continue_motion`），**不支持的家族（如 FastH3）在入口显式 `400` fail-closed 拒绝**；`VideoOutputSpecResolver` 接收请求与输入媒体摘要统一解析音视频输出计划 |
| 6 | [configuration.rs](../crates/ferrum-cli/src/commands/video_product/configuration.rs#L16) 与 [axum_server/videos/request.rs](../crates/ferrum-server/src/axum_server/videos/request.rs#L8) 仍从 `ferrum_models::qwen_image21::image_input` 引入通用 PNG 解码与限额类型 | 让视频新家族继续跨模型依赖 `qwen_image21` 私有子模块 | 将通用受管图像输入/PNG 解码边界整理至模型无关位置 `ferrum_models::image_input`（`qwen_image21::image_input` 保留薄兼容重导出直至清理） |
| 7 | [video_input.rs](../crates/ferrum-models/src/video_input.rs#L102-L103) 从 `t=0` 探测且硬上限 `16 s`，[video_input/audio.rs](../crates/ferrum-models/src/video_input/audio.rs#L36) 仅收 `maximum_samples` 并固定从第 `0` 个样本 `atrim` | 直接复用导致续接第 2 段画面按 `video_frame_offset` 推进、音轨却重播第 1 段 | 为 `VideoInputCodec`（探测、抽帧、音频提取）引入**统一显式源时间区间（start offset + duration / start_sample..end_sample）**与可配置探测窗上限，确保续接时画面帧、`video_frame_offset`、重叠帧与音轨起止点严格共享同一段源时间 |

### 4.3 必须隔离的模型专属语义（严禁混用）

- FastH3 的帧对齐 `17n+5`、PDD 8-eval 日程、NVFP4、稀疏 VSA FP4 与原生音频生成属于 FastH3，不得硬编码为通用视频合同；
- P-H3 的 `SingleFrameLatentShape`、SwiGLU 融合算子与 W4A8 codebook 不等于 Wan 的 `GELU(tanh)` + `int8_tensorwise` ConvRot；
- FastH3 的 `B2` 连续批处理假设不适用于 32 GB 卡上的 14B 双分支 Wan-Animate-2（但二者共用同一 `IterativeVideoWorker` 与 `iterative_service` 生命周期）。

## 5. 核心抽象、分层职责与执行不变量

| 所在层 | 应拥有的职责 | 必须守住的边界 |
|---|---|---|
| `ferrum-types` | 多家族视频能力声明、通用扩展请求类型、Wan-Animate-2 配置、分窗参数、`PoseBranchCache` 策略（`gpu`/`cpu` × `bf16`/`int8`）、注意力精度档（`bf16_sdpa` / `sage_dense_v1`）、`audio_policy` | 不持有设备 handle、模型推导逻辑或调度算法 |
| `ferrum-diffusion` | Checked LCM Flow-Matching Solver（`ModelSamplingSD3(shift=5.0)` + `simple` sigma 网格 + 连续单请求噪声流）；静态时序分窗与金字塔融合（`standard_static` + `dim=2` + `freenoise` + `causal_window_fix` + 分离 `cond/latent_retain_indices` + `pyramid`） | 不认识 Wan checkpoint 字段、HTTP 或 CUDA 内存策略 |
| `ferrum-quantization` | 复用 `comfy_convrot` (`int8_tensorwise`, `convrot_groupsize=256`, `[N,1]` F32 scale)；校验 UMT5 标量缩放 `F8_E4M3` 归档与内嵌 `spiece_model` 视图 | 格式解析不等于设备分配授权；不反向依赖 kernels |
| `ferrum-models`（按可复用组件 + 家族底座分层） | 1) 公共媒体边界：`image_input`（从 `qwen_image21` 上提）；2) 独立可复用编码器：`umt5_text`（UMT5-XXL FP8 + 纯 Rust SentencePiece）、`clip_vision`（OpenCLIP ViT-H/14）；3) Wan 家族共享底座 `wan`（Wan2.1 3D Causal VAE、Wan21 归一化、3D RoPE、Wan DiT block/FFN/modulation）；4) 变体层 `wan::animate2`（双分支 `forward_pose`/`kv_from_input`/`forward_gen`、36ch 拼接、`PoseBranchCache`、`trim_latent=1`） | 不把通用编码器与 Wan 底座锁死在 `animate2` 私有目录，也不预先造无调用者的 T2V/I2V stub；不签发物理执行授权、不私建分配器、不以模型名选择服务调度 |
| `ferrum-runtime` / `ferrum-kernels` | 全部为**模型无关数学算子原语**：1) `comfy_convrot_w8a8.bf16` 增加可选 `bias` 操作数（不复制 Wan 专用算子）；2) 直接复用既有 [cross_attention_bf16.rs](../crates/ferrum-runtime/src/standard_operations/cross_attention_bf16.rs#L11)（支持 `Q != KV`）表达 `BF16` 精确档的两次独立图文交叉注意力（图像分支强制 `BF16`）及逐帧自注意力；在此基础上通过 pinned lock 接入显式可选 Dense SageAttention provider（仅用于允许低精度的自注意力/文本交叉注意力，并支持评估 `forward_gen` 公共生成 K/V 前缀复用）；3) 受管锁页双缓冲异步 H2D 预取原语 | 精确档与量化注意力档分开标识，图像交叉注意力不得静默切入低精度 Sage；禁止写入模型绑定算子或裸 `cudaMemcpyAsync` 旁路；所有 workspace、stream 与 staging 纳入既有 runtime 账本 |
| `ferrum-execution` / `ferrum-engine` | 共享 `VideoCudaRuntimeConfig`、泛化 `IterativeVideoWorker<R, P, C, S>` 与统一 `VideoPipeline` 装配接口（FastH3 与 Wan-Animate-2 共同消费）；协调 Conditioning → Pose 预计算/缓存 → 10 步 LCM → `trim_latent` → VAE Decode → MP4 封装与步边界取消 | 删除被替代的 FastH3 私有重复编排；不另起平行 `wan_worker`；HTTP 与编解码不阻塞去噪热循环 |
| `ferrum-output` / CLI / server | `ferrum-output` 原生支持 `Option<AudioTrackSpec>`（纯视频 MP4 + 多采样率音轨）；CLI `VideoProductDocument` 显式架构分派；`POST /v1/videos` 能力驱动校验与 fail-closed 拒绝；`run` 与 `serve` 共用 `VideoPipeline` | 解除视频公共壳对 `cuda-fast-h3` feature 的绑定；`run` 与 `serve` 不经本地 HTTP 绕行、不以模型名做控制流分支 |

依赖严格保持既有单向闭包：`engine → scheduler → execution → {runtime, interfaces} → types`，`models`/`quantization` 提供契约与计划，`kernels` 实现 `runtime` 端口，严禁引入依赖环。

### 5.1 共享迭代执行协议与单卡 `B=1` 事务

- Wan-Animate-2 接入既有 `iterative_service`，复用请求入队、资源准入、单步提交、completion fence、取消与输出准入机制；保留 Qwen/P-H3/FastH3 既有测试不回退。
- 每个请求独立持有 conditioning 引用、目标 latent、LCM continuation、确定性连续 RNG 状态（记录 `seed` 与步序游标）、分窗状态、`PoseBranchCache` 生命周期所有权与取消标志。
- 一次执行在 `NotSubmitted → Submitted → DeviceTerminal → ModelCommitted` 之间严格推进；只有证明未提交的工作允许等待重试，取消/卸载/缓冲复用必须发生在对应 completion fence 之后。

### 5.2 时空几何、双分支状态与长片续接

- 复用 `ferrum-diffusion::SpatiotemporalLatentShape` 表达 `[1, 16, T, H/8, W/8]` 与 `(1,2,2)` patch 变换；所有维度乘积、字节数和缓存需求在分配前做溢出与预算检查。
- 明确隔离“参考图槽位（frame 0）”、“目标生成帧（frames 1..f_gen-1）”与“动作驱动帧（pose 0..f_pose-1）”三类 typed 区域；参考与动作 latent 在去噪步推进中只读不变。
- `continue_motion` 经显式类型化输入字段（`run` 与 `POST /v1/videos` 均显式区分角色 `reference_image` 与续接末帧 `continue_motion`）传入前段末帧作为运动锚点；画面抽帧、`video_frame_offset`、重叠帧回退、裁剪 `trim_image` 与驱动视频音轨起止采样点必须共用同一段源时间区间。

### 5.3 LCM 求解器与静态时序分窗

- 在 `ferrum-diffusion` 落地独立的 checked `FlowMatchLcmSchedule` / `ModelSamplingSd3Shift(5.0)` 合同，覆盖 `simple` sigma 采样与单请求连续随机数流噪声注入（不每步重播种子），**不得借用普通 Euler 充当 LCM**。
- `ContextWindows` 抽象与模型解耦：
  1. 窗口规划：输入总时间步 `f_gen`、`dim=2`、`context_length`、`context_overlap`、`causal_window_fix` 及分离的 `cond_retain_index_list` / `latent_retain_index_list`，输出确定性的窗口执行索引列表（含因果锚点槽位）、裁剪后输出索引列表与每窗 `pyramid` 融合权重；预算核算以**含因果锚点的实际前向槽位数**（如 9 槽窗实际按 10 槽前向）为准，并验证所有输出帧权重和恒正、归约无零除或越界；
  2. **FreeNoise 初始噪声变换**：提供独立的 `apply_freenoise` 契约，在进入 LCM 采样前按独立带种子随机数流完成初始噪声的槽位重排与复制（如 `(9, 3)` 将槽 `0..=5` 置换复制到 `9..=14`），挂接于请求初始噪声准备阶段。
- 每个静态窗口拥有独立的 `PoseBranchCache` 键：**窗口首次启用动作分支（落入 `[pose_start_percent, pose_end_percent]`）且未命中缓存时运行完整 40 层 `forward_pose` 构建缓存；后续启用动作分支的步中，当该窗缓存完整且仍驻留（未被容量压力淘汰）时通过 `take` + `kv_from_input` 复用**。若发生容量淘汰，下次进入该窗时按相同规则重建，不得返回残缺块。

### 5.4 量化与稠密注意力原生算子合同

- **DiT INT8 ConvRot**：直接复用 `ferrum-quantization::comfy_convrot` 与 SM120 `cutlass-int8-fused-output`（`comfy_convrot_w8a8.bf16`）；以**模型无关的可选 `bias` 操作数**扩展既有规范算子合同并覆盖 Wan 矩阵维度（`5120×5120`、`13824×5120`、`5120×13824`），不复制分叉出一份 Wan 专用 ConvRot 算子。
- **UMT5 FP8**：按源包声明校验 `168` 组标量 `scale_weight`（`F32`）与 `F8_E4M3` 权重及零长 `scaled_fp8` 标记，复用既有 SM120 `cutlass-fp8` / `tensor_dense_fp8_bf16` 能力或受管 `F16` 路径（保留 `F16` 词嵌入与 norm 精度，不改变 UMT5 逐层相对位置偏置语义）。
- **稠密非因果注意力（复用既有 `cross_attention_bf16` + 独立图文双路 + 公共前缀优化）**：
  - **精确参考档（`bf16_sdpa`）**：直接复用 Ferrum 既有支持 `Q != KV` 的 [cross_attention_bf16.rs](../crates/ferrum-runtime/src/standard_operations/cross_attention_bf16.rs#L11)（`operation.cross_attention.bf16` / `operation.cross_attention_fused.bf16`），承载自注意力（`Q = KV = s`）、逐帧 `forward_gen`（`Q = hw, KV = s + hw`），以及**两次独立的图文交叉注意力**（`Attn_txt(Q, K_txt, V_txt)` + `Attn_img(Q, K_img, V_img)`，相加后过 `o`）；
  - **量化加速档（`sage_dense_v1`，显式 opt-in）**：经 pinned native operator-set lock 接入 Dense SageAttention，**仅用于允许低精度的自注意力与文本交叉注意力，图像交叉注意力分支显式保持 `BF16`**（规避低精度 `NaN`）；
  - **档 A 逐帧公共前缀热点**：81 帧对应 22 个生成槽 × 40 层 × 10 步 = **8,800 次** `forward_gen` 逐帧注意力，同一层内各帧共享整段 `s`-token 生成 K/V 仅换尾部 `hw`-token pose K/V；G5 优化优先实测 provider 是否重复打包/量化该公共前缀并据此评估前缀复用收益。
- **零外部依赖污染**：所有第三方原生 kernel 通过既有 `native-operators` source-lock 机制构建与指纹校验，不复制整个外部依赖树进仓。

### 5.5 受管容量、`PoseBranchCache` 与组件驻留生命周期

- 统一预算覆盖：DiT 静态 INT8 权重（~16.65 GB）、UMT5/CLIP/VAE 阶段性权重与激活、40 层 `PoseBranchCache`、逐帧注意力复用的 `(kbuf[1, s+hw, 40, 128], vbuf[1, s+hw, 40, 128], out[1, s, 5120])` 缓冲、VAE 空间/时间分块缓冲、Host staging 与原生库 opaque allowance。
- **组件显式卸载**：Conditioning 阶段依次完成 UMT5-XXL、CLIP-ViT-H/14 与 VAE Encode 后，**通过原组件 owner 立即释放其设备显存**再进入 40 层 DiT 去噪；DiT 权重按配置在请求间常驻复用，避免每条请求重复加载 16.65 GB 权重。
- **受管 `PoseBranchCache`（核心显存/速度杠杆）**：
  - 缓存每层块输入 `x_pose` 而非 `(k_pose, v_pose)`（省一半内存，读取时执行 `kv_from_input` 仅占整块计算的 ~4%）；
  - 支持 `store = gpu | cpu` × `dtype = bf16 | int8_convrot`（复用已有 ConvRot per-token/per-channel 量化消除 ~125× channel outlier）；
  - **`cpu` 模式异步双缓冲预取**：每窗口形状分配一对固定 ping-pong GPU staging buffer（避免每 pass 数十 GB 临时分配抖动），在独立 H2D 流上提前搬运 block `i+1` 的 INT8 `x_pose`，与 block `i` 的 `forward_gen` 计算重叠；同步后在 GPU 上反量化并计算 `kv_from_input`。**注意基线对照事实**：冻结版 ComfyUI（`bdc63e72`, `model_animate2.py:200-221`）已具备同款双缓冲预取，因此本机制属于**追平基线开销的必需工程项**，不可预先推定为相对 ComfyUI 的净提速来源，实际收益以双边实测拷贝等待与端到端耗时为准；
  - **取消与异常 DMA 安全**：释放或淘汰任何 `PoseBranchCache` slot 前，必须等待所有 in-flight H2D 拷贝流同步完成再解除 pinned host memory 锁定，严禁悬空 DMA。

### 5.6 作业、媒体输入输出与多实例扩展

- 复用 `ferrum-models::video_input` 的有界 FFmpeg/ffprobe 探测与解码，以及 `ferrum-output` 的 H.264/AAC MP4 编码、原子发布、durable `jobs-v1` 落盘与 reader lease；输出落盘独立限额。
- `audio_policy = "passthrough_driving"` 时，驱动视频音轨与画面抽帧共享同一段源时间区间（完整覆盖 `video_frame_offset` 与续接重叠帧回退），按输出有效帧起止时间精确裁剪（误差 ≤ 1 帧）并随生成视频混流进同一 MP4；驱动视频无音轨或 `audio_policy = "none"` 时干净输出无音轨 MP4。
- **CPU/GPU 重叠**：上一条视频的 H.264/AAC 混流落盘与下一条排队请求的参考图/驱动视频预解码在 CPU 后台推进，不霸占 DiT 去噪主循环。
- **多实例就绪**：服务进程不持有跨请求隐藏全局状态，外部网关 + 任务队列可直接按卡数横向起 `N` 个无状态 `ferrum serve` 实例承接 4–8+ 并发。

服务温和重启时停止受理新任务，客户端收到 HTTP 503 后可以重试。已经取得视频 ID 的任务继续完成素材准备、排队、推理、编码和首次对象存储上传。以上工作完成后，服务开始计时并发送剩余 HTTP 响应。`serving.upload_idle_timeout_seconds` 同时限制入站上传的空闲时间和停服时已有连接连续无写入的时间，默认 30 秒。`serving.upload_timeout_seconds` 同时限制接收入站请求体的总时间和停服末尾发送响应的总时间，默认 300 秒。下载受此期限中断时，可在服务启动后用原视频 ID 重新获取 MP4。

## 6. 分阶段交付与退出条件（G0–G6，先重构底座再接入模型）

| 阶段 | 核心交付 | 必须取得的退出证据（归档至库外） |
|---|---|---|
| **G0 立项与架构合同** | 冻结 4 份权重 SHA-256、ComfyUI `bdc63e72` 源码锚点、§4.2 七处耦合重构合同与第 7–8 节量化门槛 | 本文合入草稿分支 [#535](https://github.com/sizzlecar/ferrum-infer-rs/pull/535)，CI `Plan and validate docs` 与 `CI required` 绿灯 |
| **G1 多家族视频架构前置重构（先过 FastH3 回归）** | 完成 §4.2 全部 7 项重构：`ferrum-output` 支持 `Option<AudioTrackSpec>`；解耦 `VideoService` / `video_product` 的 `cuda-fast-h3` 绑定；将设备能力启用钩子下放到 `CudaDeviceRuntime` 创建之前并抽离 `VideoCudaRuntimeConfig`；`run.rs` 去除预填 `124` 帧硬编码改为家族默认值；泛化 `IterativeVideoWorker`（FastH3 迁回并删重复编排）；建立 `VideoProductDocument`、`VideoPipeline`、能力驱动 fail-closed 请求扩展与音画共享源时间区间的 `VideoInputCodec`；上提 `ferrum_models::image_input` | 全工作区 CPU/Metal/CUDA 编译测试通过；**FastH3 既有 CLI/HTTP 与 5090 回归零退化**（验证纯视频 MP4、源区间偏移裁剪单测 + FastH3 32 kHz MP4 SHA 不变），再进入 Wan 实现 |
| **G2 扩散合同、通用算子与可复用编码器** | `ferrum-diffusion` LCM（连续 RNG）+ 静态金字塔分窗合同（含 `dim=2`/`freenoise` 初始噪声变换/`causal_window_fix`/分离 retain）；冻结窗口索引（含锚点）、FreeNoise 变换前后初始噪声与逐步噪声参考样本；`ferrum-models::{umt5_text, clip_vision}`（含 UMT5 `168` 权重 + `scaled_fp8` 标记、`min_length=512` 纯 Rust 分词）；`comfy_convrot_w8a8` 可选 bias 扩展并复用既有 `cross_attention_bf16` 合同 | 全量 CPU 单元测试通过；窗口/FreeNoise/噪声样本逐项对齐；5090 上 UMT5（含短提示词补零与 mask）/CLIP 与算子单测满足 §7.2 数值门槛 |
| **G3 Wan 家族底座与 Animate-2 双分支** | `ferrum-models::wan`（Wan2.1 3D Causal VAE 分块编解码、Wan21 归一化、3D RoPE、Wan DiT block 含两次独立图文交叉注意力且图像分支强制 `BF16`）与 `wan::animate2`（40 层双分支 `forward_pose`/`forward_gen`、受管 `PoseBranchCache` GPU/CPU × BF16/INT8） | 5090 上 VAE Encode/Decode、单步 DiT（`BF16 SDPA` 档）及 **确认命中读回步（`cache_hit=true`）** 的 BF16/INT8 Cache 全部达到 §7.2 数值门槛 |
| **G4 端到端闭环（`run` + `serve`）** | 通过 G1 建立的统一 `VideoPipeline` / `VideoProductDocument` / `IterativeVideoWorker` 接入 `run` & `serve`（零模型名特判），贯通 Conditioning → FreeNoise + 10 步 LCM（单窗 & 静态分窗）→ `trim_latent=1` → VAE Decode → 共享源时间区间音轨透传与 `continue_motion` 续接 | 主档 A/B 与附加档 C 全部出片，`run`/`serve` 解码帧逐像素一致，通过 §7.3 容器、续接音画同步与人工配对画质复查 |
| **G5 性能优化与显存治理** | 接入显式可选 Dense SageAttention provider（pinned lock，图像交叉注意力保持 `BF16`）；优先在 5090 剖析档 A 8,800 次逐帧注意力的公共生成 K/V 前缀打包/量化开销；`ferrum-runtime` 受管异步 H2D 双缓冲预取接入 CPU `PoseBranchCache` 并与基线实测对比拷贝等待；UMT5/CLIP 显式卸载、DiT 常驻、预处理/编码重叠 | 5090 正式配对 A/B 满足 §8.2 速度胜出门槛（15% 为待实测赢得的目标）与 §7.4 显存/RSS 门槛 |
| **G6 长稳、过载排队与全仓回归** | 10 轮连续长稳、C4 过载安全排队、运行中取消收敛、`docs/wan-animate-2.md` 与 `wan-animate-2-rtx5090.json` 预设样例、全仓回归（Linux CPU/CUDA + macOS Metal 编译 + FastH3 复核） | §7–§8 全部硬门槛绿灯，PR 由 Draft 转为 Ready for Review |

每阶段切片必须可独立编译运行且有真实调用者；禁止先铺大量未接线 trait、复制平行 worker 或留 `unsupported` 占位后宣称阶段完成。

## 7. 正确性、质量与资源量化验收标准

所有数值误差界与资源阈值在实现前冻结；越界必须定位根因，**严禁事后放宽以接受候选**。

### 7.1 构建与硬件无关合同测试（Gate 1A）

- `cargo fmt --all -- --check`、`cargo check --workspace --all-targets`、`cargo test --workspace --all-targets`、`cargo clippy --workspace --all-targets -- -A warnings` 退出码全部为 **`0`**（失败 **`0`**）；
- macOS Metal 全目标编译检查与 Linux CUDA CLI 编译检查退出码均为 **`0`**；
- 新增硬件无关 Rust 测试至少覆盖：4 归档缺失/损坏/未知 `comfy_quant` 拒绝（含 UMT5 `168` 权重与零长 `scaled_fp8` 标记校验）、非 `16` 倍数分辨率与非 `4n+1` 帧数拒绝、3D RoPE pose 偏移（`t_start=1, shift_x=w_patches`）、LCM + `shift=5.0` sigma 网格与连续噪声流（对照 G2 冻结初始/逐步噪声样本）、`standard_static + dim=2 + freenoise + causal_window_fix + 分离 cond/latent_retain + pyramid` 窗口索引（含 9 槽窗→10 槽锚点前向）与权重归一化、`PoseBranchCache` 延迟构建/命中复用/淘汰重建/取消零残留、`audio_policy` 与 `trim_latent=1` 边界。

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
| **零共享显存溢出** | 采集 `nvidia-smi` 整卡显存与功耗，报告实际间隔及漏采，峰值标为采样下界。G6 按 2026-12-03 验收决定忽略采样间隔超限 | 受管设备预算 **`≤ 29 GiB`**；全部合格档位整卡峰值 **`≤ 30,720 MiB`（30.0 GiB）**；去噪阶段无 paging 引起的持续低功耗（`< 250 W` 且单步耗时暴涨 `> 2×`）挂起 |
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
   - **图文交叉注意力双路与图像精度保护**：必须用同一份 `Q` 分别对文本和 257 个图像 token 做两次独立 Softmax 再相加进输出投影 `o`，严禁拼成一次 `KV = 257 + text_len`；图像交叉注意力分支强制 `BF16`（显式禁用低精度 Sage，防 `NaN`）。
   - **分窗因果锚点、FreeNoise 初始噪声变换与连续 RNG**：分窗日程必须为 `standard_static` + `dim=2` + `freenoise=true` + `causal_window_fix=true` + 分离 `cond_retain_index_list=[0]` / `latent_retain_index_list=[]`（按含锚点的实际前向槽位数核算显存与 Cache）；`freenoise=true` 必须在进入 LCM 前按独立带种子 RNG 完成初始噪声槽位重排复制；LCM 噪声使用单请求连续随机数流，不得按 `(seed, step_index)` 每步重播种子。
   - **续接共享源时间区间**：`continue_motion` + `video_frame_offset` 必须让视频抽帧、重叠帧回退与音频裁剪共用同一段源时间区间，防止第 2 段画面接对但音轨重播第 1 段。
   - **性能热点与诚实基线**：档 A（81f = 22 槽）单条即有 `8,800` 次 `forward_gen` 逐帧注意力，优先排查公共 `s`-token 生成 K/V 前缀是否被重复打包/量化；档 B 的 CPU Cache 双缓冲预取在 ComfyUI `bdc63e72` 中已存在，须以双边实测拷贝等待与端到端耗时验证净收益，15% 是待实测赢得的目标。
   - **Cache 读回验证与首步陷阱**：无分窗首步写 Cache 时当步直接使用刚算出的 K/V 而不读回 Cache，因此精度测试必须覆盖已确认命中的后续读回步（`cache_hit=true`）。
   - **显存 30 GiB 警戒线**：在 WSL2 / 32 GB 5090 上任何超 `~31 GiB` 的隐式分配都会触发 WDDM 共享显存 paging 断崖；编码器用完即卸、`121f`/`576p+` 走 CPU INT8 `PoseBranchCache` + 固定双缓冲 staging。
   - **异步拷贝取消安全**：CPU `PoseBranchCache` 在取消或淘汰 slot 时必须先同步拷贝流再释放锁页内存。

## 9. 进展与验收日志（倒序维护）

- **2026-12-05（G5，横屏 B 的首次大块 Host 注册）**

  同一台 RTX 5090 和同一可执行文件 `a8194d737`，两组均关闭 Q/K 旋转融合。对照组的五个姿态窗口均使用锁页内存，候选组仅把第一个窗口改为普通主机内存。每组均在独立服务上用 B0 预热，再串行提交固定的公开 B5、B6。以 OpenAI SDK 提交到收齐 R2 成片为计时范围。

  | 输入 | 对照组 | 首窗使用普通内存 | 两组计时内的测试暂停 |
  | --- | ---: | ---: | --- |
  | B5 | 265.321 秒 | 264.945 秒 | 30.396 秒 / 30.435 秒 |
  | B6 | 198.844 秒 | 199.584 秒 | 0 秒 / 1.270 秒 |

  B5 对照组首次在驱动注册 3,777,822,720 字节，用时 32.539587 秒。候选的首窗省去注册，第二窗首次注册 4,250,050,560 字节，用时 32.454747 秒。两个注册区间都在各自的测试暂停之外。五个冷窗的姿态总耗时从 58.304 降至 57.532 秒。B6 对照组的首次注册只用 1.066 秒。三组输入的开关对照及冻结 Ferrum 基准均通过 121 帧解码 RGB 与完整 PCM 校验，两臂六份成片均通过 SDK 内容和独立 R2 下载验证。计时保留了测试暂停，继续使用原横屏预设。

- **2026-12-05（G6，5090 现网版本的 FastH3 输出回归）**

  用历史 G1 的同一公开参考图、提示词、模型配置和 seed 1101，在私有端口验证 `01e0a147c`。CLI 与 HTTP 各生成一份 832×480、24 fps、124 帧、32 kHz 立体声视频。两份 MP4 均完整解码，逐字节一致，大小为 3,145,203 字节，SHA-256 为 `b5e7677750351232e58326f10324770986cb11d0821353ea3785a32ead60fbc9`。此前 `8776e46a2` 复现的 G1 文件为 3,453,885 字节，SHA-256 为 `ef9680e507015ef0439bf78ea7c2b462386a17ef88c60fc1501d59b02cdbbdb0`。

  在同一台机器上分别对这两个版本的输出计算摘要，H.264、AAC、解码 YUV420P 和解码 PCM 四项都有差异。单独剥离参考图解码，旧 PNG 入口和现有多格式入口对同一图片得到的 1,597,440 字节 RGBA 完全相同。两个版本使用不同的本地算子集。触发整片差异的具体阶段仍待隔离，最终版 FastH3 回归未通过。

- **2026-12-05（横屏 B 首窗缓存等待与融合算子的整片复测）**

  同一 RTX 5090、同一 CUDA 程序 `63b20b726`，仅切换横屏几何的轴向 Q/K 归一化与旋转融合。两组各启动独立服务，先跑公开 B0，再串行跑 B5、B6，每条各一次。OpenAI SDK 输入为文本、人物图 HTTPS 地址和 10 秒动作视频 HTTPS 地址，输出 1024×576、121 帧、24 fps。下表从提交计到收齐公开 R2 对象。

  | 样本 | 关闭融合 | 开启融合 | 开启后的耗时变化 |
  | --- | ---: | ---: | ---: |
  | B5 | 220.152 秒 | 213.762 秒 | −6.390 秒 |
  | B6 | 210.790 秒 | 212.020 秒 | +1.230 秒 |

  B5、B6 的 45 个热窗中，生成与姿态分支合计分别节省 2.069、2.281 秒。B5 取得公开下载地址后的 GET 从 7.330 降到 2.412 秒。B6 五个冷窗的姿态计算与缓存准备合计增加 7.032 秒。两条整片均提速的条件未满足。

  第一个冷窗从选择姿态缓存到受管主机缓冲就绪，B5 在关闭和开启组分别用时 23.501、26.092 秒，B6 分别为 19.881、26.783 秒。原正式第三轮相同输入在这一处为 0.743、0.820 秒。此阶段包括分配、清零和注册。

  三个输入逐一核对，两组与原 Ferrum 基准的 121 帧 RGB 和完整原生 PCM 均逐字节相同。六个对象均通过 SDK 内容下载和独立 R2 下载校验。繁忙期间整卡显存采样有缺口，观测峰值只作下界。

  随后在同卡独立复测中，原生 ComfyUI 完成全部六条计时片；第三轮的 B5、B6 从提交到收齐原生成片分别用时 214.841、213.640 秒，两条压缩视频及音频流分别与原第三轮逐字节一致。相同输入的两条均值为 ComfyUI 214.240 秒、上表 Ferrum 关闭组 215.471 秒、开启组 212.891 秒。上表的 Ferrum 计时包含公开 R2 下载。该独立复测沿用的旧 GPU 监控在三个 Ferrum 轮次均因查询超时清退了测试进程，六条正式 Ferrum 计时均未完成；上表私有服务的两条数据仅用于同输入参考。

- **2026-12-05（横屏 B 的去噪耗时与两项 5090 算子对照）**
  - 在原正式第三轮的 B5、B6 中，从 DiT 权重就绪到首步最后一窗完成分别为 32.17、32.24 秒。后九步分别为 123.57、123.56 秒，其中生成分支 111.10、111.11 秒，姿态分支 12.04、12.03 秒。同期原生 ComfyUI 从 KSampler 的第 1 个进度事件到第 10 个事件为 126.11、126.26 秒。分支计时已包含在整步耗时内。
  - 对一个 4096×5120×5120 的 Q 投影，在同一 CUDA 流上对比现用 CUTLASS 与 cuBLASLt，包括行列缩放、BF16 偏置和写回。四组、每组各 30 次，耗时分别为 0.282、0.341 毫秒。两者 20,971,520 个 BF16 输出完全相同，cuBLASLt 多用 80 MiB 中间缓冲且慢 21.12%，继续使用 CUTLASS。
  - 用公开的姿态输入扩展到实际窗口尺寸，并行执行下一层的姿态 K/V 投影与当前层分组注意力。两种先发顺序、两种窗口尺寸共 16 组，每组 30 次，注意力与 K/V 三路 BF16 输出均与串行结果一致。每对相邻层的平均节省量在 9 组、10 组窗口分别为 0.420、0.243 毫秒。按实际 45 个热窗、每窗 39 对相邻层折算仅约 0.49 秒。这是算子测量的估算，产品继续沿用串行调度。

- **2026-12-05（竖屏 A 六对正式计时与首步残差优化复验）**
  - 同一 RTX 5090、各轮独立预热，线上版本 `01e0a147c` 与原生 ComfyUI 的三轮组内中位数分别为 79.183 / 76.252、78.966 / 75.962、79.377 / 75.822 秒。六对计时齐全，配对几何比为 1.041616（95% 置信区间 1.030289–1.053067）。Ferrum 比 ComfyUI 慢约 4.16%，六条都超过 75 秒。双方共 18 份含预热的成片通过大小与哈希复核，Ferrum 的 9 份 R2 直链已验真。
  - 在同一张卡上，另用 `413eea7fc` 的同一 CUDA 可执行文件，仅切换竖屏 GPU 姿态缓存的 `forward_residual`。每组各跑一次预热和两个计时请求。官方样例 81.539→76.019 秒，A2 79.799→75.781 秒，分别节省 5.520、4.018 秒。三组同输入开关对照各 81 帧 RGB 与完整解码 PCM 逐字节一致。两条候选计时仍超过 75 秒。省略该字段时默认关闭。RTX 5090 示例配置已在 480×832、81 帧档启用。两条候选计时独立于上述正式六对。

- **2026-12-05（竖屏逐层残差驻留 GPU 的整片对照）**
  - 在同一 RTX 5090 上，两臂各用 `693be0da4` 启动独立服务，唯一配置差异为 GPU 姿态缓存的 `forward_residual` 开关。各先生成 A0，再用 SDK 提交同一公开 A2（480×832、81 帧、10 步），计时至完整内容下载结束。A0 从 91.700 降至 82.654 秒，A2 从 78.702 降至 72.102 秒，节省 6.600 秒。每个样例的两臂 MP4 SHA-256 相同，全帧 RGB 和完整原生 PCM 均逐字节相同。四份 R2 对象全部通过独立下载核验。
  - A2 首步姿态计算从 11.756 降至 4.664 秒，首步生成计算从 4.983 增至 5.645 秒，整卡显存采样峰值从 30,280 降至 30,156 MiB。关闭侧完成后，私服正常退出与监控检查同时发生，原控制器提前结束。开启侧单独补测，沿用相同二进制、配置和输入，关闭侧结果完整保留。每个配置的 A2 计时各一次，基于当前产品代码的独立复验另行进行。

- **2026-12-05（横屏 B 正式单并发对比，首批未通过）**
  - 同一张 RTX 5090，Ferrum `01e0a147c`、原生 ComfyUI `bdc63e72f`。三轮各自启动服务并预热，每轮两条公开输入，单条用提示词、人物图和 10 秒动作参考生成 1024×576、121 帧、24 fps 的有声视频，计时到客户端从各自的内容接口收齐 MP4。ComfyUI 完成 6/6，Ferrum 完成 2/6。前两轮因实验监控查询 GPU 超时而中止，首轮已提交的 B1 中断，B2、B3、B4 未提交。原批次保留六个计时名额，无法计算三轮配对的 95% 置信区间。
  - 完成的第三轮中，B5、B6 的 Ferrum 耗时为 178.149、178.194 秒，ComfyUI 为 190.938、190.105 秒。两条平均节省 12.350 秒（6.48%），Ferrum 两条均超过 165 秒。Ferrum 分别在 6.35、3.60 毫秒返回作业 ID。两条计时成片和第三轮预热成片均经 R2 完整下载，字节数及 SHA-256 与 SDK 内容接口一致。
  - 用同一套 macOS FFmpeg 8.1.2 逐帧比较第三轮双方成片，B5、B6 的全片 RGB SSIM 分别为 0.960890、0.986375。500 毫秒整卡采样的观测峰值分别为 Ferrum 22,990 MiB、ComfyUI 27,022 MiB。Ferrum 跳过 10 个采样间隔，有 7 次设备查询失败。ComfyUI 跳过 0 个间隔，设备查询失败 0 次。两侧均出现超期采样，以上峰值是采样下界。

- **2026-12-05（5090 稳定服务，OpenAI SDK 与 R2 交付）**
  - 在同一张 RTX 5090 上，`01e0a147c` 通过 OpenAI Python SDK 2.41.1 串行处理五个公开输入。每个请求使用提示词、人物参考图 URL 和动作视频 URL。客户端从提交开始计时，直到收齐发布到 R2 的 MP4。三个 480×832、81 帧样例依次用时 89.586 秒（该进程的首条请求）、80.639 秒（官方样例）和 78.731 秒。
  - 随后在同一进程将两条 10 秒动作参考转为 1024×576、121 帧、24 fps 的有声视频。首条横屏 B1 在 112.76 毫秒内返回作业 ID，185.932 秒收齐成片。连续的 B2 在 6.59 毫秒内返回 ID，180.639 秒收齐成片。两条视频各有 45 个缓存命中窗口，生成分支累计用时分别为 111.251、111.236 秒。§8 正式配对另行使用两侧自己的完整内容下载接口，分别预热。
  - 五条视频经 SDK 内容接口与 R2 直链下载的字节数和 SHA-256 逐例一致。逐帧 RGB 和整段 PCM 与各自选定的 Ferrum 同策略基准逐字节一致。与同输入原生 ComfyUI 成片比较，B1、B2 的全片 RGB SSIM 分别为 0.965131 和 0.975503。切换常驻服务前已确认任务队列和运行中任务清空，切换后 WSL 本机与独立 Windows 客户端均确认服务可接单。该轮覆盖五次交付，§7.4 的十轮长稳和 §8 的性能门槛继续单独核验。

- **2026-12-05（横屏 B 首步的逐层残差传输）**
  - 复查同一张 RTX 5090 的公开 B1 记录。横屏 B 在 CPU 上保存压缩姿态缓存，未压缩的层间残差在 GPU 上直接交给下一层。`a809a66c8` 与当前 `01e0a147c` 的横屏姿态缓存配置相同。在首个去噪步的第 5 个窗口，按 CUDA 流中的复制顺序与源码中的目标顺序核对，39 次层间残差复制累计占用设备 10.272 毫秒，另外 40 次 K 和 40 次 V 复制分别用时 11.033 和 11.046 毫秒。
  - 该窗口开头约 1.33 秒在采集区间外，以上 119 次设备内复制均有记录。更早的 `a84783ea1` 有完整窗口记录，同一组 39 次残差复制合计 9.917 毫秒。`01e0a147c` 的整片交付已实测，本次逐层时间来自上述两个历史版本。

- **2026-12-05（竖屏 A2 首步的逐层残差传输）**
  - 同一公开 A2 输入在 5090 上分别用 Nsight Systems 捕获首步及随后两步。Ferrum `c28065071` 三步分别为 16.704、5.457、5.399 秒，原生 ComfyUI `bdc63e72` 为 10.917、6.219、6.049 秒。Ferrum 自输入 VAE 结束计至每步窗口结束，ComfyUI 自 KSampler 入口计至相应进度回调。
  - 首步的 39 个相邻动作层之间，各有一笔 335,462,400 字节的 GPU→CPU 残差传输及一笔同尺寸的 CPU→GPU 回传。CUPTI 记录两向各传 13,083,033,600 字节，设备时间分别为 5.294、1.256 秒。后两步均未出现这组层间传输。GPU 常驻残差方案的整片节时须用同一可执行文件开启、关闭该选项后单独测量。

- **2026-12-05（竖屏 A，480×832、81 帧的输出 VAE）**
  - 同一 RTX 5090、同一 `c28065071` CUDA release、10 步 Sage。两组各自暖机，使用相同的 32 MiB 中性动作缓存及输入编码参数（512 MiB、`online_f32`）。仅将输出 VAE 切为 2 GiB、`cublas_f32` 后，从提交到完整 MP4 的耗时在 A1 从 85.070 秒降至 79.939 秒，在 Comfy-Org 的官方人物与动作样例从 86.446 秒降至 81.541 秒。同机原生 ComfyUI 分别为 76.764 秒、81.394 秒。两条各测一次。
  - 同一 WSL FFmpeg 对每条完整 81 帧与对应 ComfyUI 输出比较，A1 的 PSNR 从 38.0260 变为 38.0259 dB，SSIM 从 0.962713 变为 0.962796。官方样例的 PSNR 从 34.7842 变为 34.7727 dB，SSIM 从 0.921204 变为 0.921050。两条的原生解码 PCM 在两组间逐字节相同。整卡采样峰值分别从 29,861 变为 29,865 MiB、从 29,866 变为 29,865 MiB。

- **2026-12-05（横屏 B 按时间、高度、宽度复用 RoPE 频率）**
  - 同一 RTX 5090、同一 `f13f2e2dd` CUDA release、10 步 Sage，使用 OpenAI Python SDK 2.41.1 提交相同提示词、公开人物图及 10 秒动作视频 URL。每组用 B0 独立暖机，B1、B2 从提交到完整 MP4 下载的耗时由 182.730、183.724 秒降至 179.720、181.216 秒，两条平均缩短 2.759 秒。各组恰好执行三条请求。R2 的六次匿名完整下载单独核验。
  - 在 45 个缓存命中窗口内，两条视频的动作分支分别缩短 1.850、1.818 秒，生成分支缩短 1.063、1.225 秒。整卡显存采样峰值由 22,570 升至 22,588 MiB。六份成片均与对应回归基准的 MP4、全部 121 帧 RGB 和音轨 PCM 逐字节一致。
  - 同机、同两条输入的原生 ComfyUI 均值为 189.508 秒，此次按轴组为 180.468 秒，缩短 9.040 秒（4.77%）。两个样本均超过 165 秒。5090 示例在 1024×576、121 帧时选用按轴布局，§8 的六样本配对和置信区间待验。

- **2026-12-05（横屏 B 的动作缓存预取对照）**
  - 同一 RTX 5090、同一 `f6523a69c` 可执行文件，1024×576、121 帧、10 步 Sage。两组使用相同公开人物图及 10 秒动作视频 URL，各自先跑 B0 暖机，再计时 B1、B2，直到收齐 API 的 MP4。普通窗口预取分别为 183.753、183.217 秒；将下一层的动作缓存上传提前至当前层 K/V 重投影期间，分别为 188.783、189.036 秒。保留普通窗口预取。
  - 每条请求有 5 个冷窗口和 45 个缓存命中窗口。在 B1、B2 的 45 个命中窗口中，提前预取使动作分支累计增加 4.046、4.357 秒，生成分支增加 1.062、1.172 秒。两组计时期间均以 500 ms 间隔采样，整卡显存观测峰值从 22,572 升至 22,756 MiB。两组的暖机及计时输出均与各自基线的解码 RGB 和 PCM 逐字节一致。

- **2026-12-05（竖屏 A2 的输入缓存与独立解码器对照）**
  - 同一 RTX 5090、10 步 Sage、480×832、81 帧。使用 OpenAI SDK 提交相同的公开人物参考图及动作视频 URL，每组先以 A0 暖机，A2 计时到完整 MP4 下载结束。与已冻结的 `55b62dcf3` 相比，`c28065071` 保留原编码与解码配置，仅打开 32 MiB 中性动作缓存，A2 从 89.665 降到 84.496 秒。输入 VAE 阶段从 10.820 降到 5.723 秒，重复中性动作编码块从 21 降到 0。两份 MP4 逐字节相同，独立解码的 RGB 和 PCM 也相同。
  - 再只改输出 VAE 的卷积工作区与空间注意力，A2 用时 79.268 秒。输入 VAE 为 5.738 秒，解码由 8.498 降至 3.516 秒。两组整卡采样峰值相同，均为 29,862 MiB。解码阶段的采样峰值由 23,726 升至 24,462 MiB。同一 Linux FFmpeg 对比全部 81 帧，两种设置相对原生 ComfyUI 的 PSNR 为 34.6866、34.6843 dB，SSIM 为 0.982990、0.983103，音轨逐字节相同。
  - 原生 ComfyUI 同输入用时 78.149 秒。解码候选从输入 VAE 结束到首个去噪窗结束用时 16.512 秒，ComfyUI 从采样器启动到第一步回调为 11.206 秒。第二至第十步分别为 48.562、52.512 秒。两种引擎的计时边界使用各自原生事件。每种配置、每个样本只计时一次。竖屏解码选项等待 A1 和独立官方工作流复验；本轮结束后已恢复常驻服务。
- **2026-12-05（CLIP 权重转换的 5090 主机实测）**
  - `85a8763a3` 将对齐的 F16 归档数据批量转换为 F32。使用公开的 CLIP 权重，在 5090 宿主机上按 ABBA/BAAB 顺序每侧各测四次，501 个张量的物化时间中位数由 1.692 降到 0.242 秒。全部 611,086,080 个 F32 输出逐字节相同，穷举 65,536 个 FP16 位型的回归通过。Host 测试的峰值为 25 MiB，临时分配释放后为零。该计时只含主机侧权重转换，整片收益另测。

- **2026-12-05（5090 公开入口，发布版 55 的 16:9 整片与 R2 复验）**
  - `55b62dcf3` 的 CUDA 发布文件使用与下方横屏紧凑组一致的 Sage、10 步、图文输入、10 秒动作视频、种子和输出规格。在 18880 经 OpenAI Python SDK 2.41.1 单并发预热 B0（196.990 秒），B1/B2 从提交到收齐 MP4 为 184.171/183.257 秒。两条提交分别在 7.1/25.6 毫秒返回，worker 排队时间均为零。累计三次执行，与三条受控请求完全对应。
  - 同机同输入的原生 ComfyUI 为 190.017/188.998 秒。Ferrum 本轮均值 183.714 秒，较 ComfyUI 的 189.508 秒短 5.794 秒（3.06%）。三份 121 帧有声 MP4 均与此前 Ferrum 紧凑组逐字节相同。独立客户端以 curl 和 Python httpx 分别完整读取三个已发布的 HTTPS 对象，字节数及 SHA-256 与 API 一致。公开对象检查在发布后单独执行。整卡 500 毫秒采样峰值 22,572 MiB；本轮两个暖态样本都超过 §8 的 165 秒上限，15% 和正式重复验收仍待完成。
  - 仅增加跨层保留投影后图文上下文的实验版 `e9d7e7b86` 在同机、同配置和相同三份输入下复跑。B1、B2 分别 183.234、181.733 秒，均值比发布版减少 1.230 秒（0.67%）。两组预热及计时成片的全部 121 帧 RGB 和 PCM 均逐字节一致，六份发布对象均经完整 HTTPS GET 校验。该单轮结果仅作诊断。正式入口常驻经核验的 `55b62dcf3`。

- **2026-12-05（5090 单请求，竖屏 VAE 整片性能与画质复验）**
  - Ferrum `55b62dcf3` 在同一台 RTX 5090、同一 CUDA 可执行文件上测试 480×832、81 帧、24 fps、Sage、10 步 LCM。OpenAI Python SDK 2.41.1 提交公开提示词、人物图和动作视频 URL，每组独立预热。基线使用 512 MiB cuDNN 工作区、`online_f32`、独立解码 worker；候选组合使用 2 GiB、`cublas_f32`、复用解码 worker 和 32 MiB 中性动作缓存。ComfyUI `bdc63e72f` 对照使用同机、同输入与种子。计时截止于客户端收齐 MP4。
  - A1 的基线、候选、ComfyUI 分别为 90.041、77.267、76.764 秒；A2 为 89.665、76.394、78.149 秒；官方示例为 91.616、78.024、81.394 秒。A1/A2 平均节省 13.023 秒，其中输入 VAE（含输入解码）由 10.990/10.820 降至 2.719/2.732 秒，输出 VAE 由 8.483/8.558 降至 3.432/3.432 秒。A1/A2 两组包含预热的整卡采样峰值分别为 29,865、29,860 MiB，查询最大间隔 538 ms。
  - 在同一 Linux FFmpeg 上对比全部 81 帧。相对 ComfyUI，A1 的全片 PSNR 从 38.026 升至 38.549 dB；A2 从 34.687 降至 32.637 dB，最差帧降至 24.82 dB；官方示例从 34.784 降至 33.901 dB。三条候选与基线的解码 PCM 逐字节一致。保留原竖屏配置，继续单独验证编码与解码策略。每组每条仅一次暖态计时，正式配对及 P99 仍待验收。

- **2026-12-05（5090 单请求，紧凑 UMT5 权重传输的横屏整片对照）**
  - Ferrum CUDA release `5e3e48bd9` 在同一张 RTX 5090 上分别以 `inference.umt5_weight_storage=expanded_f32`、`compact_fp8` 启动。两组共用同一可执行文件、Sage、10 步 LCM、32 MiB 中性动作缓存和两路素材下载。每组独立预热 B0，再以 OpenAI Python SDK 2.41.1 顺序提交 B1、B2 的提示词、人物图 URL 和 10 秒动作视频 URL。计时截止于 SDK 收齐 MP4。原生 ComfyUI `bdc63e72f` 使用此前同机、同种子、同 URL 且包含素材获取的完整记录。
  - B1 展开、紧凑、ComfyUI 分别用时 193.803、184.844、190.017 秒。B2 分别为 189.767、187.243、188.998 秒。紧凑模式均值 186.044 秒，比展开减少 5.741 秒，比 ComfyUI 减少 3.464 秒（1.83%）。紧凑模式两次提交在 8.31、6.41 毫秒返回作业 ID。每个样本每种设置各有一次计时，§8 要求的 15% 提速、165 秒经验 P99 及正式配对仍待验证。
  - B1、B2 的整片日志中，UMT5 分别从 3.651、3.876 秒缩短至 0.995、1.169 秒。紧凑模式的素材获取分别用时 1.557、3.088 秒，展开模式为 1.456、1.507 秒。整卡显存采样峰值由 22,612 MiB 降至 22,580 MiB，采样周期 500 毫秒，实际查询最大间隔分别为 535、534 毫秒。预热与计时的三对 MP4 分别逐字节相同，解码出的 1024×576、121 帧、24 fps RGB 和 PCM 音频也逐字节相同。

- **2026-12-05（5090 文本编码、横屏 B1 去噪窗口分解）**
  - 在同一张 RTX 5090 上用候选 `5e3e48bd9` 的 `verify_umt5_hidden` 验证完整 24 层 UMT5。两条公开提示词各按展开、紧凑、紧凑、展开的顺序运行，每次以 `--weight-storage expanded-f32` 或 `compact-fp8` 选择权重传输方式。官方 118 个有效 token 的两次展开用时 3.505、3.857 秒，两次紧凑传输用时 0.835、0.846 秒。权重等静态输入上传总量由 18,524,293,120 降至 4,632,930,304 字节。四次输出的隐藏状态 SHA-256 相同，与 ComfyUI 独立参考的相对 L2 均为 3.83×10⁻⁶。10 个有效 token 的对照也逐字节一致。时间覆盖静态输入上传及编码前向。端到端视频成绩仍取下方完整作业。
  - 单独使用 Nsight Systems 对照 Ferrum `a809a66c8` 与 ComfyUI `bdc63e72`。两侧各在同一进程先完成 B0 预热，再记录公开 B1 的第 12 个窗口（10 组、动作缓存命中、40 层、时间步 952.381）。窗口用时分别为 2,963.323、2,939.910 毫秒。普通主机内存到 GPU 的传输量分别为 1,235,824,768 和 3,318,784 字节。结合频率表、图文条件的形状与逐层输入绑定，Ferrum 中三组各重复 40 次的上传分别匹配 11,796,480 字节的生成频率表、10,616,832 字节的动作频率表及 7,874,560 字节的图文条件。
  - 两侧均另有 40 次、每次 106,168,320 字节的锁页动作缓存上传。Ferrum 的 76.015 毫秒复制与计算内核的实测重叠为零。ComfyUI 的 89.398 毫秒中有 81.333 毫秒与计算重叠。各项来源于单个暖窗口，部分操作可同时执行。§8 的整片胜出比例和经验 P99 继续通过独立的无跟踪完整请求计算。

- **2026-12-05（5090 单请求，横屏 B 的中性动作缓存和素材并行下载）**
  - Ferrum CUDA release `a809a66c8` 启用 32 MiB 中性动作缓存，同一任务内最多同时下载 2 项素材。独立预热后使用 OpenAI Python SDK 2.41.1 在同一张 RTX 5090 上顺序提交两条公开样本，每条包含提示词、人物图 URL 和 10 秒动作视频 URL，输出 1024×576、121 帧、24 fps 和音轨。与下方同样本、同种子、同 URL 的原生 ComfyUI `bdc63e72f` 暖态结果配对，从提交计至收齐 MP4。
  - B1、B2 的 Ferrum 耗时分别为 193.458、189.821 秒，ComfyUI 为 190.017、188.998 秒。Ferrum 均值 191.640 秒，比 ComfyUI 的 189.508 秒慢 2.132 秒（1.13%）。上一轮仅开缓存的 Ferrum 均值为 195.052 秒。两次 SDK 提交分别在 6.51、12.47 ms 返回。每条样本每组只有一次计时，G5 的正式重复和 P99 仍待验收。
  - 两项素材下载的墙钟时间分别为 5.629、4.797 秒，较先前串行的 5.375、14.590 秒一增一减。两条成片及预热片与先前 Ferrum 缓存组的解码 RGB、PCM 全量逐字节一致。两条计时样本的板卡显存采样峰值为 22,614 MiB，采样间隔 500 ms。

- **2026-12-05（5090 单请求，竖屏 A 的同 URL 整片对照）**
  - 使用 Sage、10 步 LCM、480×832、81 帧和 24 fps，每组独立预热。Ferrum 用 OpenAI Python SDK 提交，ComfyUI 在客户端计时内获取同一组公开参考图和动作视频。每条均计至收全带音轨 MP4。按 A 基准关闭输入 VAE 执行流复用时，两个计时样本分别为 Ferrum 103.673、97.691 秒，ComfyUI 76.764、78.149 秒。另以 Comfy-Org 官方工作流的角色和姿态提示词、人物参考图和街舞视频各跑一次，Ferrum 112.277 秒，ComfyUI 81.394 秒。官方样本单列，三条均未用于估算 P99。
  - 前两个样本里，Ferrum 从 UMT5 开始到输入 VAE 结束为 17.473、16.686 秒，ComfyUI 从图开始到采样器开始为 6.230、5.758 秒。Ferrum 输入 VAE 含输入解码为 10.926、10.821 秒，其中中性动作的 21 个编码块各累计约 5.04 秒。ComfyUI 的整个 `WanAnimate2ToVideo` 节点为 4.341、4.049 秒。Ferrum 的输出 VAE 到 RGB 为 8.521、8.488 秒，ComfyUI 的 `VAEDecode` 为 3.035、3.055 秒。
  - Ferrum 从输入 VAE 结束到第十步末窗为 64.732、64.755 秒，ComfyUI 原生采样节点为 64.582、64.382 秒。分步看，Ferrum 首步约 16.39、16.38 秒，ComfyUI 为 11.41、11.21 秒。后九步 Ferrum 为 48.34、48.38 秒，ComfyUI 两条均为 52.51 秒。该组 A 的主要耗时差在采样前处理、输出解码及素材传输。A 当时使用默认 VAE 配置，横屏已有的 2 GiB 卷积工作区和 cuBLAS 空间注意力在 A 上尚待同卡质量与计时验证。

- **2026-12-05（横屏 B 的首个去噪步与下载分段）**
  - 对下方同 URL 的 B1、B2，以 Ferrum 输入 VAE 完成到首步第五窗结束、ComfyUI 的 `KSampler` 开始到首个进度事件为边界。Ferrum 分别为 36.349、34.478 秒，ComfyUI 为 35.465、35.069 秒。两条首步耗时差方向相反，后九步 Ferrum 分别多用 1.681、1.945 秒。
  - 端到端相差 9.840 秒的 B2，两次 Ferrum 素材 GET 均首次返回 200。参考图等到响应头为 0.711 秒，其后读取 59,769 字节用时 3.657 秒。动作视频等到响应头为 5.741 秒，其后读取 699,459 字节用时 4.481 秒。现有响应头计时同时包含 DNS、建连和上游等待。

- **2026-12-05（5090 上 UMT5 权重准备与完整文本编码器计时）**
  - 对冻结的 168 个 UMT5 投影矩阵，在同一 GPU 上依次测量主机展开、传输原始 FP8、传输原始 FP8、主机展开。将展开移到 GPU 后，传输量从 18,522,046,464 降至 4,630,683,648 字节。按主机准备、传输、GPU 查表和同步的总时间，两对分别节省 1.858、1.854 秒。完整展开结果共 18,522,046,464 字节，与原 F32 数据逐字节相同。本次计时限于权重准备；完整编码器采用紧凑传输后的时间及整片收益待测。
  - 使用原有 F32 权重路径，另以同一条 10 个有效 token、补齐至 512 行的输入测试完整 24 层编码器。按 8、160、160、8 MiB 的上传批次预算依次测得 3.427、3.286、3.183、3.291 秒。每个大批次配置分别节省 0.141、0.108 秒，上传提交从 2,281 次降至 241 次。四次对冻结参考的 token、mask 完全匹配，隐藏态相对 L2 均为 `1.681e-6`，被遮盖位置非零计数和关闭后的受管 Host 字节数均为 0。

- **2026-12-04（横屏 B 参考图和动作视频并行下载对照）**
  - 在同一 RTX 5090、同一 CUDA release `0f326c4d4` 上将每条任务允许的同时下载数从 1 改为 2。两组各重启服务并独立预热，再以 OpenAI SDK 顺序提交下方同一对公开 HTTPS 样本。串行时 B1、B2 从提交到收齐 MP4 为 194.302、195.740 秒，并行时为 197.840、195.791 秒。均值从 195.021 增至 196.815 秒，每种配置每条仅测一次。
  - 在并行组两次 GET 分别重叠 2.322、3.011 秒；两条请求的素材下载总用时仍分别比串行增加 3.724、0.543 秒。所有素材首次 GET 均返回 200。两组各三条作业的 API 与 CDN 下载均通过哈希校验，与冻结 Ferrum 输出的 121 帧解码 RGB 和双声道 PCM 逐字节相同。测试结束已恢复原服务配置。

- **2026-12-04（横屏 B 单并发，双方均从同一 HTTPS 地址取素材）**
  - 同一张 RTX 5090，沿用下方两个公开 B 样本、相同种子、10 步 Sage 和独立预热。Ferrum 使用 OpenAI Python 2.41.1 提交 URL；ComfyUI 客户端 `b010d6585` 在计时内下载相同的图和视频，核对长度、SHA-256，再上传到本机 ComfyUI `bdc63e72`。两端都计至收全 MP4。ComfyUI 两条任务均执行了完整的 10 步，输出 SHA-256 与此前本地输入的同种子成片逐条相同。

    | 计时请求 | Ferrum，32 MiB 中性动作缓存 | ComfyUI，同 URL | Ferrum 多用 |
    | --- | ---: | ---: | ---: |
    | B1 | 191.267 秒 | 190.017 秒 | 1.250 秒 |
    | B2 | 198.838 秒 | 188.998 秒 | 9.840 秒 |
    | 算术平均 | 195.052 秒 | 189.508 秒 | 5.545 秒（2.93%） |

  - B1、B2 在 Ferrum 后台下载素材分别用时 5.375、14.590 秒，ComfyUI 从开始获取素材到收到提交回执分别用时 6.059、5.563 秒。其中 ComfyUI 耗时还包含本机上传与提交。两组各有一轮两个计时请求，正式配对、P99 和 15% 提速门槛仍待验证。
  - 在同四条请求中，以 Ferrum 第 1、10 步末窗完成日志和 ComfyUI 采样节点第 1、10 步的 WebSocket 进度事件计算后九步耗时。B1 为 Ferrum 127.381 秒、ComfyUI 125.700 秒，B2 为 127.627、125.682 秒。Ferrum 的 45 个热窗中，生成分支分别占 113.279、113.520 秒，动作分支分别占 13.478、13.478 秒。输出 VAE 解码在 Ferrum 的阶段计时为 7.711、7.636 秒，ComfyUI 从解码节点开始到下一节点为 6.706、6.760 秒。

- **2026-12-04（横屏 B 中性动作 VAE 缓存与公开成片对照）**
  - 同一张 RTX 5090、同一 CUDA release `133b6e5d2`、同一日志配置，比较可回收 Host 缓存 0 和 32 MiB。每组重启服务并独立预热，再用 OpenAI Python SDK 2.41.1 顺序提交两条公开 HTTPS 输入。人物图、提示词、10 秒驱动、种子及 10 步 Sage 配置逐对相同。两次暖请求均命中缓存，省去 31 个中性动作编码块。输入 VAE 用时分别从 10.282 降至 5.701 秒、从 10.392 降至 5.728 秒；两种配置的成片逐条比对，121 帧解码 RGB 和立体声 PCM 逐字节相同。
  - 从提交到收齐 MP4，B1 从 198.854 降至 191.267 秒，B2 从 192.776 增至 198.838 秒。服务日志中，两条素材的顺序下载合计分别从 8.857 降至 5.375 秒、从 4.308 增至 14.590 秒，所有 GET 均首次成功。端到端两样本均值缩短 0.763 秒；诊断性地扣除下载后，两条分别缩短 4.105、4.220 秒。该估算不能替代 §8 的端到端验收。
  - 对下方锁页对照的 Ferrum CDN 与 ComfyUI 原生成片逐条核对任务收据及 SHA-256。FFmpeg 对两条各 121 帧 8 位 RGB 的全片 PSNR 分别为 39.03、29.68 dB，SSIM 为 0.9656、0.9763，归一化平均绝对误差为 0.00762、0.00729。测量包含双方各自的 H.264 编码；两侧都解出了 242,688 个 48 kHz 双声道 PCM 样本帧。

- **2026-12-04（5090 单请求、公开 URL 输入与锁页对照）**
  - 同一张 RTX 5090，两个公开样本各含提示词、人物图和 10 秒驱动，输出 1024×576、121 帧、24 fps，10 步 LCM，9/3 分窗，BF16、SageAttention 1.0.6 与冻结权重。按普通内存 Ferrum、ComfyUI、锁页 Ferrum 的顺序独立启动，每组用第三条样本预热，之后各跑两条，每条仅一次。指标从客户端提交计至收齐 MP4。Ferrum 使用 OpenAI Python 2.41.1，服务后台获取公开 HTTPS 素材；ComfyUI `bdc63e72f` 的客户端在计时内把本地同字节素材上传至原生接口。该端到端差额含两端的素材获取方式。
  - 相同 Ferrum CUDA 可执行文件 `d5690477c` 的锁页配置分别为 **201.360、194.369 秒**，普通内存配置为 **205.504、214.909 秒**。ComfyUI 对应为 **183.883、183.460 秒**。锁页配置的第 2–10 个去噪步为 126.97、127.06 秒，ComfyUI 为 125.71、125.77 秒。两条锁页任务从提交到首个采样窗口为 31.64、24.16 秒，提交到 UMT5 开始占 10.72、4.71 秒；这两个区间包含素材准备。服务继续使用锁页配置。
  - 三组输出均完成全片解码；两种 Ferrum 配置的预热与正式样本各自 MP4、逐帧 RGB 和解码 PCM 相同。锁页与普通内存的卡级显存采样峰值分别为 22,569 和 22,578 MiB。按 §8 的预定轮次和样本数仍需另行验收。

- **2026-12-04（VAE 冷计划与同机 ComfyUI 节点对照）**
  - 默认音轨、`window` 缓存下，OpenAI SDK 2.41.1 通过公网参考图和 10 秒动作视频提交 B 档，202.697 毫秒拿到 `queued` 和任务 ID。首次解码块准备 27.503 秒，其中 `First` 计划缓存未命中，查找与编译占 27.226 秒；`Continue` 计划占 164 毫秒，两者静态初始化合计 112 毫秒，首块前向占 124 毫秒。在确定落在 `First` 准备区间内的 54 次采样中，模型线程均在 `folio_wait_bit_common` 等待，用户态指令地址位于 WSL 通过 9p 映射的 `libcuda.so.1.1`，实际 VAE 权重文件位于 ext4。采样不能指认等待的文件页或具体驱动调用。[公开成片](https://avatar-preview.buscari.com/ferrum/wan-animate2/videos/703a04c0-ac45-47c5-9e95-f58899c251c8.mp4)
  - 同一 5090 的 WSL 环境下，ComfyUI 的 PyTorch Wan VAE 在独立进程的预热、正式两条任务中，`VAEDecode` 节点分别用了 6.876 秒和 7.246 秒。Ferrum 的相同几何也曾在 7.653 秒内完成整段 VAE 解码。ComfyUI 节点级记录没有提供和 Ferrum 相同的驱动调用或缺页跟踪，这些样本不足以判断为 WSL 兼容性故障。

- **2026-12-04（5090 同版本对比驱动音轨预取）**
  - `52ca2a099` 使用相同的 `window` 缓存、算子包和 1024×576、121 帧 B 档输入。各臂重启后以 seed 210100 暖机，随后在同一进程以 seed 1102 正式计时。默认音轨与首步预取从 HTTP 提交到客户端查到完成，暖机分别用时 244.954、243.024 秒，正式样片分别为 **266.083、267.131 秒**。四次引擎排队均为 0 毫秒，执行前准备均为 31 毫秒。同相位两端的 MP4、121 帧 RGBA/PTS 和 PCM 一致，四个公开链接均经独立匿名 HTTPS 下载核实。
  - 默认正式样片在 RGB 完成后等了 27.097 秒才拿到音轨。预取在第一步去噪期间用 36.356 毫秒解出同样的 PCM，线程汇合用了 3 微秒，末尾取音轨用了 6 微秒。同一对照的 VAE 首块准备时间从 61 毫秒变为 25.730 秒；慢区间内 51 次采样均看见模型线程在 `folio_wait_bit_common` 等待。现有数据不能确认对应的文件，也不能把两段耗时的变化判为因果关系。整片实测没有收益，生产保持音轨预取关闭。整卡显存采样有缺口。[默认配置成片](https://avatar-preview.buscari.com/ferrum/wan-animate2/videos/43869047-d71d-4df0-a509-ff8a127614fc.mp4) · [预取配置成片](https://avatar-preview.buscari.com/ferrum/wan-animate2/videos/30de3c96-d11e-4513-b4d9-e91b75fb8009.mp4)

- **2026-12-04（5090 实测提交、引擎排队和成片耗时）**
  - `69f8f9f53` 的 OpenAI SDK 实测沿用同一人物图、10 秒驱动视频和提示词。提交到收到 `queued` 和 ID 用时 **167.283 毫秒**。服务端处理提交 4.265 毫秒，拿到 ID 后第 1.067 秒下载完图，第 2.684 秒下载完视频。引擎排队 0 毫秒，执行前准备 31 毫秒，开始执行到本地 MP4 就绪 243.551 秒，随后 R2 上传确认 1.994 秒。客户端在第 250.351 秒查到完成。SDK 与独立匿名 HTTPS 下载的成片和历史结果逐字节一致。[公开成片](https://avatar-preview.buscari.com/ferrum/wan-animate2/videos/8b50db24-c0b8-4b1e-bbb4-f8d24f9bc283.mp4)
  - 同一 5090、同一可执行文件和算子锁，两种缓存读取配置各自用 seed 210100 暖机，再用 seed 1102 正式计时。默认 `window` 从提交到首次观察完成为 **228.961 秒**，`window_lookahead` 为 **305.224 秒**。同相位两端各 121 帧，MP4、逐帧 RGB 和音轨一致，均有 5 个冷窗和 45 个热窗。候选运行的 UMT5 在首次读取动作缓存之前已多用 35.967 秒。本次每档一条正式样本，显存采样有缺口；生产恢复 `window`。同输入冻结 ComfyUI 原始记录 198.866 秒，带节点计时的记录 209.562 秒。两档 Ferrum 的驱动音轨准备分别用了 23.774 秒、30.079 秒。[默认配置成片](https://avatar-preview.buscari.com/ferrum/wan-animate2/videos/18989b2b-e864-4d1b-98ce-f6101a7d49b7.mp4) · [候选配置成片](https://avatar-preview.buscari.com/ferrum/wan-animate2/videos/c7e5e47a-2912-4507-ba5d-3025b53b0637.mp4)

- **2026-12-04（5090 异步提交与逐任务日志）**
  - 08:11 CST 切换至 `f03701ed0`。同机 OpenAI Python 2.41.1 提交提示词、人物参考图 URL 和 10 秒动作视频 URL，单次从调用到收到 HTTP 200、`queued` 和任务 ID 用时 **175.071 毫秒**。上一版同输入为 2.556 秒。服务端处理提交用时 4 毫秒，客户端拿到 ID 后分别过了 847 和 2,065 毫秒，图片和视频才下完。编解码器等待 0 毫秒，视频探测 36 毫秒。
  - 08:15:45 本地 MP4 就绪，2.279 秒后 R2 确认发布。SDK 下载和独立匿名 HTTPS 下载均为 1,024,057 字节，文件与上一版同 seed 结果逐字节一致，另验了全部 121 帧 RGB 和解码音轨。该版 Wan 逐步去噪路径漏记 `worker_started`，本次没有直接的引擎排队耗时。[公开成片](https://avatar-preview.buscari.com/ferrum/wan-animate2/videos/52be7e79-51dd-4ebd-9ea5-db2e22573a65.mp4)
  - 同一实例另用 SDK 提交了一个实际返回 HTTP 404 的参考图地址。提交返回 `queued` 和任务 ID，之后用同一 ID 查到 `failed`。日志中可见远端 HTTP 404、下载失败和 `preparation_failed`，任务在占用 GPU 前结束。

- **2026-12-04（5090 上线成片保留与对象存储自动补传）**
  - 06:38 CST 切换至 `035b6227a`。同机 OpenAI Python 2.41.1 通过 `videos.create` 发送提示词、人物图 HTTPS 地址和 10 秒动作视频 HTTPS 地址。作业 `420d412a-5ab5-443d-819d-1b97de0f9cff` 在 2.556 秒返回 ID，从提交到首次观察到完成共 240.184 秒。SDK 在本地文件就绪时下载成功，此后第 6.018 秒查询尚无公开 URL，第 8.020 秒查询已返回 URL。独立客户端匿名下载返回 HTTP 200。两份文件均为 1,024,057 字节，与此前同输入、同 seed 的完整 MP4、121 帧 1024×576 RGB 与解码 PCM 各自一致。本次运行是服务重启后的第一条生成请求。正式性能验收继续使用同条件预热与独立计时。[公开成片](https://avatar-preview.buscari.com/ferrum/wan-animate2/videos/420d412a-5ab5-443d-819d-1b97de0f9cff.mp4)
  - 单独核实了此前一次慢提交。旧版 `fe462265e` 处理官方街舞样例时，客户端等了 160.510 秒才收到任务 ID，随后又过 207.030 秒观察到完成。服务的首段推理始于受理之后。原服务在返回 ID 之前会按顺序下载素材并运行视频探测。历史日志缺少两项的独立耗时。

- **2026-12-04（5090 对象存储上传失败取证）**
  - 00:52 CST，旧服务在 R2 上传异常后，把一条已完成编码的 B 档任务记为失败。旧路径先上传，成功后才把 MP4 复制进持久目录。该任务只剩状态记录，无法从磁盘补传原片。06:03 从实际服务的挂载及网络命名空间复核，失败对象在 R2 签名源站和公共 CDN 均返回 404，同配置下已发布的对照片在两处均返回 200。四次请求均通过 TLS 校验。故障时的日志将网络传输与本地源读取合并为同一错误，无法据此认定当时是哪一种故障。
  - 修复版先将 MP4 和任务状态落盘，再独立发布至对象存储。Rust 测试覆盖 TCP 中断、连续 HTTP 503、源文件短读和恢复后的自动补传。客户端不轮询时，恢复任务也能将相同的字节发到原对象键。真实 FFmpeg 编码用例另验了上传阻塞期间仍可打开本地成片，并已归还生成准入及临时编码资源。

- **2026-12-04（5090 同版本复跑，分开记录排队和出片）**
  - 在重启后的同一 `3a07ed0c3` 版本和生产配置上，B 档请求按正常 FIFO 排在已有请求之后。提示词、人物图、10 秒驱动视频、seed 1102 及输出几何与上次 269.143 秒的请求相同。客户端从派发到收齐 MP4 用时 **724.007 秒**。按首个 UMT5 阶段日志对齐，开算前约 **500.47 秒**，开算到收齐 MP4 约 **223.53 秒**。开算前包含排队及入场。此次非空队列的总时间不能直接用于 §8.2 的配对速度验收。
  - 从 UMT5 开始到 VAE 输出 RGB，长稳后的 `3a07ed0c3`、本次、历史 `a546d60f7` 依次为 **263.135、208.039、220.871 秒**。从相同起点到动作视频音频准备完毕依次为 **263.171、220.396、220.928 秒**。其中单独的音频准备依次为 0.037、12.357、0.057 秒。45 个缓存命中窗口的逐窗墙钟合计依次为 155.554、133.593、131.091 秒。本次五窗的原生 Host 注册共 17.582 秒，首窗 2.941 秒，相比长稳后的 29.873 秒恢复明显。重启后同时处理过其他流量，单次对照尚不能解释全部耗时波动。
  - API 和 R2 独立下载均取得 1,024,057 字节，SHA-256 与两次历史 Ferrum 成片完全一致。完整解码的 121 帧 RGB 和 PCM 音轨分别一致。基准工具记录媒体成功 1/1，资源采样遗漏 375 个间隔并返回退出码 1。候选整窗提前注册尚待整片对照，本次使用已部署的同步 `window`。[本次成片](https://avatar-preview.buscari.com/ferrum/wan-animate2/videos/a5507fab-c448-4e67-8c67-69c5af34b409.mp4)

- **2026-12-04（5090 同进程长稳复测与冷窗注册计时）**
  - 当前交付范围为 RTX 5090，Spark 已移出范围。已部署的 `3a07ed0c3` 在同一服务进程上交替接受十个不同的 A、B 输入。十份成片均通过完整下载、解码和音轨检查。调度拒绝和服务重启均为零。
  - B 档第 2、10 轮的进程峰值 RSS 相差 **+150.89 MiB**，满足 512 MiB 上限。每轮完成后，受管 Host 分配、动态设备分配和锁页 Host 均为零。两轮从提交到完整下载分别为 **206.906 秒和 247.579 秒**，漂移 **+19.66%**，超过 §7.4 的 +3% 上限。首轮缺整卡采样。本轮仅复测十轮串行长稳，四并发结果见下方 `8776e46a2` 记录。
  - B 档第 8、10 轮分别在五个冷窗同步调用五次 CUDA 驱动的 `cuMemHostRegister_v2`。按同一线程的原生调用进入与返回计时，每轮总计 **14.235 秒和 13.607 秒**，其中后四窗分别为 12.955 秒与 12.566 秒。每次返回均成功。
  - 长稳结束后复跑历史 B 档业务样本，使用同一张人物图、10 秒驱动视频、提示词和种子 1102，输出 1024×576、121 帧。独立预热用时 240.542 秒。计时请求从提交到成片完整下载用时 **269.143 秒**，相同输入在 `a546d60f7` 上为 **221.419 秒**。两个 Ferrum 版本的 MP4 字节一致。ComfyUI 原始计时为 **198.866 秒**，开启节点计时的复测为 **209.562 秒**。正式性能验收仍按 §8.2 的配对协议执行。
  - 两次 Ferrum 业务请求相差 47.725 秒，其中后九步去噪增加 **24.427 秒**（131.891 → 156.317 秒），首步增加 10.985 秒，输入处理增加 3.243 秒，输出 VAE 增加 3.609 秒，其余增加 5.461 秒。后九步的 45 个缓存命中窗口内，生成分支累计增加 **19.113 秒**，动作分支增加 **5.360 秒**。ComfyUI 开启节点计时的后九步为 128.223 秒。当前请求从客户端观察到完成到收齐 `/content` 用时 0.003 秒。余项包含封装、发布及轮询，尚缺单独的 R2 上传时钟。GPU 采样存在长间隔，暂无法归因至时钟或温度。
  - 该业务样本的 CUDA 原生调用记录覆盖两条相邻请求。预热和计时请求的首个 3,777,822,720 字节 Host 窗注册分别用时 **2.180 秒和 29.873 秒**，五窗合计分别为 **14.409 秒和 41.585 秒**。两条请求的首窗单次调用相差 27.693 秒，端到端相差 28.601 秒。计时请求余下四窗的注册合计 11.712 秒。历史版本缺同一原生调用计时，无法用本次 29.873 秒直接计算跨版本差额。

- **2026-12-03（5090 上线 SDK 动作控制，官方竖屏样例复测）**
  - 此前两条 1024×576 横屏业务验收使用 10 秒驱动视频，验证了官方 SDK 的 URL 输入与 R2 下载。5090 于 22:59 切换至 `fb5fe9b61`，OpenAI Python 2.41.1 默认 multipart 现可通过 `extra_body["motion_control"]` 传入 Wan 的全部八个动作控制字段。八项均有请求解析测试，线上反置动作起止比例返回 HTTP 400。[字段及默认值](wan-animate-2.md#wan-motion-controls)
  - 竖屏复测采用 Comfy-Org 蒸馏模板的手办参考图、5.17 秒街舞视频、角色提示词和独立 `pose_prompt`。Ferrum 与 ComfyUI 均使用 480×832、24 fps、121 帧、10 步和 seed 714297762067883。Ferrum 的 `videos.create` 用时 7.18 秒，服务端作业用时 204 秒。SDK 与 R2 公网下载均返回 HTTP 200，MP4 与此前同输入 JSON 作业逐字节相同，121 帧 RGB 和 48 kHz 双声道 PCM 全部相同。与 ComfyUI 成片逐帧比较，平均 SSIM 为 0.96044。库外回执为 `deployment/quality-transfer-input/comfy-official/multipart-live/receipt.json`。[固定版本模板](https://github.com/Comfy-Org/workflow_templates/blob/79b41b5f34e8dccff6fe75525ac7f04a8f5b1eea/templates/video_wan_animate2_distilled.json) · [Ferrum 成片](https://avatar-preview.buscari.com/ferrum/wan-animate2/videos/04fccb04-0ad4-4ce6-be36-38f39a4d220f.mp4) · [ComfyUI 成片](https://avatar-preview.buscari.com/ferrum/wan-animate2/quality-comparisons/58c908a8-d1e3-40b8-a609-399503339e48.mp4)
  - 续接验收使用上条官方成片的最后一帧（索引 120）作为 HTTPS PNG 锚点，保留原角色参考图和驱动视频。一次 SDK multipart 请求传入全部八个控制，包括源帧偏移 121、动作强度 0.8 和静音策略。请求 5 帧，裁掉重叠帧后交付了 4 个互不相同的新帧，24 fps、无音轨。服务端用时 52 秒，SDK 与 R2 下载的 55,510 字节 MP4 完全相同。库外回执为 `deployment/quality-transfer-input/comfy-official/multipart-continuation-120/receipt.json`。[续接成片](https://avatar-preview.buscari.com/ferrum/wan-animate2/videos/9e72ce3e-434c-4c69-82e3-63e66ac5949f.mp4)
  - §7.3 的三组冻结 BF16 素材另用实际 HTTP 下载的成片与同输入 ComfyUI 作并排回放。A/B/C 完整解码分别为 81/121/121 帧，每帧亮度标准差均大于零，三档音画时长差均约 21 毫秒。三档仍待独立人工回放签核。库外 `deployment/g4-http-comfy-review/` 保存原片摘要及回放。B 的素材来自美国陆军的 Power Jump，C 的素材来自 Taco Fleur 的《Jumping jacks and burpees》，改编样片保留 CC BY-SA 4.0 署名。[B 横屏回放](https://avatar-preview.buscari.com/ferrum/wan-animate2/quality-comparisons/frozen-b-http-comfy-4316b4db030ac8.mp4) · [C 竖屏回放](https://avatar-preview.buscari.com/ferrum/wan-animate2/quality-comparisons/frozen-c-http-comfy-9cf3d7bef9f3e7.mp4)
  - Spark 第二条作业最后一次返回 `in_progress`。22:53 核查时该作业的 R2 对象仍返回 404，SSH 和 API 的恢复、作业终态及新版部署仍待核实。库外回执为 `deployment/acceptance/spark-second-job-forensics.json`。

- **2026-12-03（OpenAI Videos SDK、HTTP(S) 输入与 R2 成片交付）**
  - 在 RTX 5090 上，官方 Python SDK 2.41.1 使用提示词、参考图 URL 和 10 秒驱动视频 URL 创建了两条 1024×576、24 fps、121 帧的视频。第一组输入来自两个独立公网域名，提交至查询到完成用时 221.80 秒。第二组使用 1920×1080 真人参考图和带声动作视频，用时 211.33 秒。每条成片均经 SDK 和 R2 公网地址分别下载，两份 MP4 的 SHA-256 相同。两组完整解码，真人样片保留了双声道音轨。首组的 128×128 头像在横屏中心裁剪后只剩 128×72；真人样片跟随了起跳，前段下蹲跟随较弱，约第 3 秒有短暂重影。两个用时均为部署验收的单次观测。库外回执为 `deployment/sdk-live/receipt.json` 与 `deployment/sdk-live-hd/receipt.json`。
  - 两机的本地 systemd 服务均为 enabled，已核实用户 linger 与 Restart=always 配置。Spark 首次接受相同的公网输入后主机重启，持久化作业记录标记失败。第二次请求已接受，约 188 秒后 API 和 SSH 再次超时，整片交付仍待验证。

- **2026-12-03（记录 B 档差距，交付顺序更新）**
  - 同一输入、CUDA release 和 RTX 5090，开启融合 LayerNorm 后，完整请求用时从 224.938 秒降至 **221.419 秒**，独立预热从 215.912 秒降至 204.378 秒。两对 MP4、RGB 和 PCM 分别相同。按冻结 ComfyUI 的 198.866 秒与同素材复测 209.562 秒计算，Ferrum 仍多用 **22.552 秒与 11.857 秒**。这些单次测量仍未满足 §8 的多输入统计验收。按用户更新的交付顺序，先交付官方 OpenAI SDK、参考图和驱动视频的 HTTP(S) 下载地址以及成片的 S3 下载地址并部署到 RTX 5090 和 Spark，两机均完成真实成片验收后再优化差距。

- **2026-12-03（横屏 B 输入 VAE 复用条件编码执行流）**
  - 在同一 RTX 5090 的同一 `a546d60f7` release 上，输入相同的参考图、提示词、10 秒驱动视频和 seed 1102，均启用输出 VAE 复用。首张参考图的编码前向从 24.788 秒降至 0.035 秒，三路输入 VAE 含输入解码从 35.578 秒降至 10.563 秒。第一轮去噪首窗的动作分支从 3.804 秒变为 19.580 秒，首层 K/V 发布前出现长等待，其具体 CUDA 调用尚待确认。两端整片从提交到下载分别用时 **233.982 秒、224.938 秒**，节省 9.044 秒（3.87%）。预热使用另一组素材，分别用时 211.398 秒、215.912 秒。两组成片分别逐字节相同，121 帧 RGB 和立体声 PCM 相同。ComfyUI 同素材两次用时 198.866 秒、209.562 秒。此处每端只有一次独立计时。横屏示例已启用输入执行流复用，其他几何继承其基础配置。

- **2026-12-03（横屏 B 输出 VAE 复用去噪执行流）**
  - `6629e3b58` 同一 CUDA 程序、同一导出的算子锁和整窗 INT8 缓存，只切换输出 VAE 的执行流。预热输入的首块前向从 27.477 秒降至 0.064 秒，完整下载从 240.55 秒降至 211.90 秒。独立计时输入的首块前向从 **26.131 秒降至 0.060 秒**，整段输出解码从 **33.924 秒降至 7.738 秒**，ComfyUI 同段为 7.246 秒。对照中新建 cuBLAS 所用时间分别为 27.182、25.791 秒。两组各自的 MP4 摘要、121 帧 RGB 与全音轨 PCM 均相同。
  - 独立计时的整片从 **233.962 秒降至 228.451 秒**。此前整窗配置最快一次为 228.416 秒。在这次复用组，首张参考图 VAE 编码前向用了 18.891 秒，其中新执行流的 cuBLAS 初始化占 18.553 秒。含输入媒体解码的三路 VAE 编码总耗时从 11.094 秒变为 29.679 秒。完整请求净节省 5.511 秒。两侧独立整卡采样峰值下界分别为 21,625、21,657 MiB，最大缺口分别为 159、169 秒。正式统计门槛仍需多输入配对。原始报告在库外 `g5-vae-spatial/6629e3b58-vae-worker-b-10s/worker-result.json`，`4b505f613` 已将输出执行流复用纳入 RTX 5090 横屏示例。

- **2026-12-03（横屏 B 输出 VAE 首块定位）**
  - 同一冻结输入和 seed 1102，ComfyUI 在原生 WebSocket 节点时钟复测中完整下载用时 209.56 秒，此前同输入为 198.87 秒。两次 ComfyUI 输出的 121 帧 RGB 和 PCM 全部相同。与整窗 Ferrum 的 228.42 秒相比，最大单段差额在输出 VAE 解码，分别为 7.246 和 28.814 秒，差 **21.568 秒**。Ferrum 首块前向 20.957 秒，后 30 块前向合计 7.449 秒。ComfyUI 的三路输入 VAE 条件节点为 10.737 秒，Ferrum 含输入解码的 VAE 编码阶段为 11.757 秒。原始时间边界与媒体核对见库外 `g4-product/g5-b-10s-comfy-node-clock/same-input-node-timing.md`。
  - 在 `a84783ea1` 融合 W8 路径提交完整请求前启动 Nsight，首块前向的 29.552 秒内，同一提交线程的一次同步 `cudaMalloc` 用去 **29.292 秒**。它出现在后端提交准备阶段，位于 90.782 毫秒的 `cuMemPoolTrimTo` 之后。这一块的设备核、拷贝和清零活动取时间并集为 146.307 毫秒。原始记录没有采集 cuBLAS 调用栈。为检验新建执行流的原生资源初始化，`6629e3b58` 提供 `inference.reuse_worker_for_vae_decode` 并支持在同一程序切换。库外 `g5-sage-106/b-decode-fused-prearmed-a84783ea1/` 保存首块提交计时和 CUDA 调用的对齐结果。

- **2026-12-03（横屏 B 整窗动作缓存）**
  - RTX 5090 上的 `7abe1fad2` 使用同一 CUDA release 与算子锁，仅切换 CPU INT8 动作缓存的 `readback_layout`。参考图、提示词、10 秒驱动视频、seed 1102、10 步 LCM、9/3 分窗、Sage 1.0.6、融合 W8 和 2 GiB VAE 工作区均相同。从 HTTP 提交到完整 MP4 下载，逐层注册用时 **253.04 秒**，每窗一次注册用时 **228.42 秒**，缩短 **24.62 秒（9.73%）**。独立预热输入分别用时 250.53、231.97 秒。两对 MP4 均逐字节相同，独立解码的 121 帧 RGB 与音轨 PCM 逐位一致。RTX 5090 示例在这一横屏几何使用整窗缓存。
  - 计时请求的前五个冷窗从 66.74 降至 38.77 秒，后 45 个热窗从 135.90 变为 136.42 秒。与同输入 ComfyUI 的 198.87 秒相比，整窗版本慢 29.55 秒。ComfyUI 进度日志估算的冷窗、热窗和窗口外差额（Ferrum 减 ComfyUI）分别为 −8.68、+9.17、+29.06 秒。窗口外包含输入处理、VAE、编码下载和不同的计时边界。整窗计时的 VAE 解码用时 28.81 秒，其中首块前向为 20.96 秒。逐层和整窗预热的首块前向各做了一次 4 Hz 线程采样，执行线程分别在 62 次中的 61 次、88 次中的 87 次等待 WSL GPU 驱动。
  - 两侧独立整卡采样的显存峰值下界均为 21,657 MiB，最长漏采区间分别为 151、155 秒。性能用时各有一条独立计时请求。原始两侧的服务日志、基准报告、媒体解码比较与阶段差额见库外 `g4-product/g5-b-10s-archive-vs-comfy/paired-comparison.json` 和 `archive-result.json`。

- **2026-12-03（横屏 B 热窗逐窗复测与 LayerNorm 数值资格）**
  - 将最快 Ferrum 的 243.537 秒与同输入 ComfyUI 的 198.866 秒按窗口对齐。前 5 个冷窗为 64.49 对约 47.45 秒，后 45 个热窗为 135.40 对约 127.25 秒，其余工作和计时边界为 43.65 对约 24.17 秒。44.67 秒总差额对应约 17.04、8.15、19.48 秒。ComfyUI 的去噪边界来自进度日志，冻结请求缺少单独的 VAE 和缓存退役时间戳。两端均用 CPU INT8 ConvRot 动作缓存且实际执行了视频解码。各自的日志来源、时钟口径和两种热窗的逐层传输证据见库外 `g4-product/g5-a847-host-compile-observation/frozen-comfy-vs-fastest.json`。
  - 同一 RTX 5090、`a84783ea1` 可执行文件和 14 包算子锁，以相同的 10 秒驱动视频分别预热、计时。再次运行 `separate` 得到 260.10、263.08 秒。`cutlass_fused` 对应为 241.53、243.54 秒。两份计时 MP4 逐字节一致，独立采样在两次计时内均未观测到编译进程。两边的 45 个热窗逐个匹配后，生成分支分别用时 129.13、119.22 秒，每个热窗的融合档都更快。最初那次 `separate` 计时为 251.55 秒，两次同配置结果相差 11.53 秒。每次计时都包含直到完整下载的各阶段，仍需重复配对以估计尾延迟。
  - 新 LayerNorm 在同一 CUDA 核内读取 BF16、按原有 F32 次序归一化和仿射、写出 BF16。RTX 5090 的 CUDA event 按原、新、新、原各做 30 次。`[20736,5120]` 原实现每次 1.396、2.675 毫秒，新实现 0.277、0.277 毫秒；`[23040,5120]` 原实现 1.559、2.985 毫秒，新实现 0.308、0.308 毫秒。两形状所有 BF16 输出逐位一致，非齐整形状 `[7,257]` 也通过。完整组件的 CUDA 数值测试和严格 CLI CUDA 编译通过。原始事件记录、算子锁和二进制哈希见库外 `g4-product/g5-layernorm-7edda18b5`。整片独立切换使用 `inference.fuse_modulation_layer_norm`。

- **2026-12-03（横屏 B 的冷窗回传与热窗计算）**
  - 同一 RTX 5090 上最快一次完整 B 请求为 243.54 秒。50 个窗口的生成分支共 132.89 秒，其中 45 个热窗占 119.22 秒。5 个冷窗的动作分支共 50.82 秒。VAE 编码和解码分别为 11.30、19.00 秒。完整条件和输入沿用下方 W8A8 记录。
  - 同一 `a84783ea1` 程序的 `separate` 配置启用 Nsight 后，第 5 个窗口（日志索引 4）耗时 11.586 秒。80 次 CUDA 主机内存注册的 API 时间合计 3.239 秒。该窗口 40 组 INT8 码与 F32 scale 共 4,250,050,560 字节，回传到普通主机内存的设备时间为 2.064 秒。另 3 次回传共 427,622,400 字节。随后的两个热窗中，分组 Sage 注意力设备时间为 0.915、1.118 秒，使用 128×128 主块的 CUTLASS INT8 GEMM 为 0.834、0.937 秒。采样范围见库外 `g5-b-hot-a84783ea1/window-activities.json` 和 `window-4-d2h-sizes.json`。主机 API、窗口墙钟和设备时间存在重叠。
  - `8e9957ee2` 在 `separate` 配置同时启用末层动作投影优化和 CUTLASS BF16 VAE 空间注意力，暖机 254.52 秒、计时 257.05 秒；同输入原 `separate` 配置用时 251.55 秒。该次改动组合多用 5.50 秒。计时 VAE 编码 10.71 秒、解码 21.40 秒。成片完整解码到 121 帧，音频 PCM 与原 Ferrum 逐位相同。对 ComfyUI 的全帧 RGB MAE 0.007468、PSNR 29.16 dB。独立显存采样最长间隔约 150.5 秒。两项改动各自对整片的影响仍需逐项对照。原始结果在库外 `g4-product/g5-b-10s-optimized-8e9957ee2-fmha-separate/diagnostic.json`。

- **2026-12-03（横屏 B 的 W8A8 输入旋转量化与 GEMM 输出融合）**
  - 同一 RTX 5090、同一份 10 秒驱动和参考图，seed 1102，10 步 LCM、Sage、9/3 分窗、CPU INT8 动作缓存、2 GiB VAE 工作区。`a84783ea1` 在一个 CUDA 核内完成 BF16 ConvRot 行旋转和 INT8 量化。沿用 `765501689` 的 `separate` GEMM 输出策略，完整 MP4 下载用时从 **333.30 秒降至 251.55 秒**；同一 release 和算子包只将输出策略改成 `cutlass_fused`，得到 **243.54 秒**。同输入冻结 ComfyUI `bdc63e72` 为 **198.87 秒**，融合输出档仍多用 44.67 秒，用时比为 1.225。
  - 下表为各自一次预热和一次计时请求的实际秒数。窗口、VAE 编解码均取计时请求。45 个热窗生成耗时在同一 release 的两档间减少 9.49 秒，VAE 解码多用 5.19 秒；基线另有 VAE 首块驱动等待和并行编译，独立输出档预热期也曾观测到编译进程。整片差值包含主机等待变化。

    | Ferrum 版本与输出策略 | 预热 HTTP | 计时 HTTP | 5 冷窗动作 / 生成 | 45 热窗动作 / 生成 | VAE 编码 / 解码 |
    | --- | ---: | ---: | ---: | ---: | ---: |
    | `765501689` · `separate` | 366.37 | 333.30 | 74.89 / 16.80 | 20.66 / 144.58 | 12.75 / 47.11 |
    | `a84783ea1` · `separate` | 272.59 | 251.55 | 50.11 / 14.97 | 18.04 / 128.71 | 11.44 / 13.81 |
    | `a84783ea1` · `cutlass_fused` | 241.53 | 243.54 | 50.82 / 13.67 | 16.18 / 119.22 | 11.30 / 19.00 |

  - 三组预热 MP4 彼此逐字节一致，三组计时 MP4 也彼此逐字节一致。每份成片均完整解码为 121 帧 RGB（1024×576、24 fps）和音频样本。计时成片对 ComfyUI 的全帧归一化 MAE 为 0.007265，PSNR 为 29.68 dB。`a84783ea1` 两档计时阶段的服务进程树 RSS 采样峰值均为 21.52 GiB，客户端采到的整卡显存峰值均为 20.08 GiB。独立整卡探针覆盖预热和计时，两档采样峰值均为 21,657 MiB，最长采样间隔分别为 63.935、137.229 秒，实际峰值可能更高。客户端均因资源采样缺口退出 1。每档只有一次计时，§8 的 P99 门槛仍待成对重复验证。
  - 库外 `g4-product/g5-b-10s-optimized-a84783ea1/765501689-vs-a84783ea1.json` 记录基线与独立输出档的构建身份、原始阶段耗时和逐帧比较。融合输出档的输入绑定、原始 HTTP 观测和媒体比较见 `g4-product/g5-b-10s-optimized-a84783ea1-cutlass-fused/diagnostic.json`。

- **2026-12-03（横屏 B 冷缓存归档与整片配对诊断）**
  - 同一 RTX 5090、同一 10 秒驱动、参考图及 seed 1102，生成 1024×576、121 帧、24 fps 成片。两端均使用 10 步 LCM、Sage、9/3 分窗和 CPU INT8 动作缓存。Ferrum `765501689` 将严格 cuBLAS F32 空间注意力和 2 GiB VAE 工作区选在 B 几何配置。独立预热用时 366.37 秒，计时请求从提交到完整下载用时 **333.30 秒**。上一 Ferrum `6fa91a280` 为 **305.20 秒**，同输入冻结 ComfyUI `bdc63e72` 为 **198.87 秒**。本轮较上一 Ferrum 多用 28.10 秒，较 ComfyUI 多用 134.43 秒。Ferrum 两版的预热 MP4 与计时 MP4 分别逐字节相同。计时成片对 ComfyUI 的全帧 RGB 归一化 MAE 为 0.007265，PSNR 为 29.68 dB。
  - 计时请求的 UMT5、含输入处理的 CLIP、VAE 编码和 VAE 解码至 RGB 分别用时 4.63、2.74、12.75、47.11 秒。5 个首次窗口的动作与生成分支分别用时 74.89、16.80 秒，45 个命中窗口为 20.66、144.58 秒。独立固定块实验使用真实 B 层的 94,445,568 字节输出，按复制、转交、转交、复制的顺序各测 6 个块。两组复制的每块归档中位数为 38.46、38.48 毫秒，直接转交受管回读缓冲为 4.07、3.92 毫秒。每块归档的进程次缺页从 23,059 次降为 0，六块释放后 CUDA 注册字节数归零。
  - 预热和计时的首个 VAE 解码块前向分别用时 41.87 和 35.78 秒。计时期间服务的一条迭代线程曾在 WSL 驱动的 `dxgvmb_send_sync_msg` 中等待，同期全局内存完全停顿累计仅增 1.07 毫秒，直接回收与后台回收均未扫描内存页。预热中，最后一个扩散窗口到首块初始化之间另有 23.70 秒，期间进程 RSS 下降约 20.76 GB，全局内存完全停顿累计增加 17.64 秒。单次线程观测无法区分 Windows 主机、驱动或具体 CUDA 调用各自的等待时间。
  - 主机并行编译时观测到 3 个 `rustc` 各占用约一个 CPU 核。两份请求完整下载并成功解码，客户端因资源采样缺口退出 1，独立整卡采样最大间隔为 223.585 秒。结果仅用于诊断，§8 正式统计仍需预先封存的成对重复。库外原始计时、输入绑定、完整媒体比对和主机观测位于 `g4-product/g5-b-10s-optimized-765501689/`。块级测量位于 `g4-product/g5-cold-window-int8/archive-adopt/`。

- **2026-12-03（横屏 B 上传缓冲复用整片对照）**
  - 同一 RTX 5090，10 秒驱动、同一参考图、提示词、seed 1102、10 步 Sage 和 9/3 分窗，`6fa91a280` 的正式请求从提交到完整下载为 **305.20 秒**，复用上一轮同输入 ComfyUI 的 **198.87 秒**，差 106.33 秒，用时比 1.535。前一 Ferrum 为 367.49 秒，本次减少 62.29 秒（16.95%）。独立预热用时 266.57 秒。该轮整合了每请求的姿态上传双缓冲复用、窗口内共享旋转表与分组 Sage 内核。
  - 正式请求恰好两种上传形状各初始化一次。45 个热窗首层等待合计从 65.589 秒降至 0.185 秒，其余 1,755 层合计 2.662 毫秒。5 个冷窗姿态分支 59.23 秒，45 个热窗姿态分支 20.27 秒；生成分支两组合计 157.94 秒。
  - 本轮 VAE 编码 11.31 秒、解码 42.42 秒。解码第一个潜变量块在 forward 内用时 34.13 秒，其余 30 块合计约 8.20 秒。独立预热的整个解码为 8.77 秒，长等待的根因仍在排查。采样整卡峰值为 Ferrum 21,657 MiB 和 ComfyUI 25,913 MiB，GPU 探针超时造成漏采。两份成片均完整解码（1024×576、121 帧、24 fps、立体声），本轮 Ferrum 与上一轮解码 RGB 和 PCM 两个 SHA-256 均分别相同。Ferrum 与 ComfyUI 的 RGB PSNR 为 29.68 dB。一次计时仍未达到 G5 门槛。

- **2026-12-03（横屏 B 性能定位与参考图数值复核）**
  - 在用户指定的 10 秒驱动场景中，整合分窗冷步修正、2 GiB VAE 卷积工作区和 cuBLAS 空间注意力的 `ffd8e933d` 完成了独立预热及一次计时。暖态完整下载 Ferrum 为 367.49 秒，冻结 ComfyUI 为 198.87 秒，用时比 1.848。与上次同输入的 Ferrum 395.02 秒相比减少 27.53 秒（6.97%）。双方实解 1024×576、121 帧、24 fps 和 AAC；两侧整卡采样峰值分别为 21,081 与 25,913 MiB，资源采样有间断。Ferrum 编码与解码共 20.38 秒，45 个热窗的首层等待传输共 65.589 秒，其余 1,755 层等待共 2.966 毫秒。未达到正式 G5 目标。
  - `6fa91a280` 让一个请求的普通窗口和补首帧窗口复用各自的双缓冲及同一传输流。早先两轮 B 热窗的累计等待相差 39.97 秒，差额集中在首层。该切片的整片耗时和采样显存待实测。按用户要求，优化先比较同输入的端到端耗时，显存以满足同卡容量边界并保持速度为准。
  - 121 帧 B 档的 VAE 整片复测已完成。固定 7 秒驱动、参考图、提示词、seed 1102 和 10 步配置，单次冷启动 CLI 下，512 MiB 卷积工作区配原注意力的三路编码与解码合计 51.43 秒，2 GiB 配原注意力为 32.41 秒，2 GiB 配 cuBLAS 为 20.61 秒（编码 11.76 秒、解码 8.85 秒）。后两者整条请求分别为 308.61 与 295.10 秒，整卡采样峰值均为 21,081 MiB。三者成片对冻结 ComfyUI 参考的 PSNR 分别为 36.02、32.06 与 35.67 dB。逐帧检查发现，仅扩大工作区的版本在动作切换第 62–64 帧留下较明显的上身残影，cuBLAS 版改善了该处。固定潜变量的独立复核仍在进行。
  - `ffd8e933d` 对齐实际分窗的 CPU/GPU INT8 冷步，生成分支从当步缓存的量化码和缩放值重算 K/V，完整精度的姿态残差继续在设备上流向下一层。10 秒驱动的整合版暖态 HTTP 复测已登记。此前的 `85e441f3a` 计时产物对 ComfyUI 实解 121 帧的 RGB PSNR 为 30.04 dB，归一化 MAE 为 0.00681。两端客户端在资源采样有缺口时退出 1，两份计时请求均交付有效文件。
  - 用户指定的 10 秒驱动实测采用同一张 RTX 5090、相同参考图、提示词和 seed 1102，10 步 LCM、Sage、CPU INT8 pose 缓存和 9/3 静态分窗。两端各自预热一次后测一次，从 HTTP 提交到完整下载，Ferrum `85e441f3a` 用时 395.02 秒，ComfyUI `bdc63e72` 用时 193.30 秒，相差 201.72 秒。两份成片均为 1024×576、24 fps、121 帧，带音轨。Ferrum 的 VAE 编解码共 51.15 秒，50 个窗口的 pose 与生成分支合计 326.90 秒。
  - 1024×576、5 帧、同输入的 VAE 实验中，2 GiB 工作区的 cuBLAS 空间注意力将四次注意力内核的 GPU 总耗时从 569.41 毫秒降至 61.54 毫秒，四次 VAE 调用的墙钟总耗时从 1.305 秒降至 0.954 秒。对冻结 ComfyUI 的编码相对 L2 为 0.23543%，解码 PSNR 为 64.93 dB。
  - 同一张 RTX 5090、相同 7 秒驱动、1024×576、121 帧、10 步 Sage 的暖态 HTTP 对照中，Ferrum 的参考图、中灰序列与驱动 VAE 编码分别用时 0.60、23.39、24.54 秒，冻结 ComfyUI 分别用时 0.22、3.81、3.81 秒。三路编码的 40.69 秒差额约占该对完整下载差额 174.05 秒的 23%。
  - 独立的冷启动 CLI 在 `41ee01d69` 和 512 MiB 卷积工作区下生成了完整 B 档视频。请求用时 383.05 秒，其中 VAE 编码含输入解码 29.32 秒，VAE 解码至 RGB 22.11 秒。显存采样峰值 21,081 MiB，121 帧均可解码。与旧版同规格冷启动记录的 80.72 秒相比，两段 VAE 共减少 29.29 秒。此版本有多项差异，端到端暖态收益须用同输入重新配对。
  - 附加 C 档同输入暖态 HTTP 对照，Ferrum `85e441f3a` 用时 239.47 秒，ComfyUI `bdc63e72` 用时 165.31 秒，双方均完整交付 480×832、24 fps、121 帧带音轨视频。上述单对诊断不进入正式胜出统计。
  - `2950d8ca4` 校正参考图的区域缩放、双三次抗锯齿滤波与 RGB 归一化舍入。A 参考图、驱动首帧和原 G2 图各 150,528 个 CLIP 输入值与冻结 CUDA 输出逐位相同。实机 Ferrum 编码器消费同一份 A 参考图输入时，倒数第二层特征对冻结 F32 参考的相对 L2 为 0.01322%，门槛为 0.5%。A 两路 VAE 的 BF16 输入逐项一致。整片人工配对画质签核仍待完成。

- **2026-12-03（G6 同服 10 轮 A/B 与四请求排队）**
  - 单张 RTX 5090 上，`8776e46a2` 在同一服务进程用 10 个新输入交替生成 A、B，再同时接收 4 个 A 请求。14 份成片均成功下载并通过音视频解码。并发组的入队、执行、完成顺序逐项相同，拒绝数为零。并发组用时 545.47 秒，单请求 A 的中位数为 170.51 秒，对应上限为 716.15 秒。
  - 第 2、10 轮 B 的完整下载用时分别为 351.63 和 336.10 秒，耗时下降 4.42%。同两轮的服务峰值 RSS 分别为 22,941.45 和 26,030.88 MiB，增长 **3,089.43 MiB**，超过 512 MiB 边界。每轮空闲时受管 Host 已分配、动态设备和锁页 Host 均为零。A 按配置保留 16,167,772,160 字节静态权重，B 按配置卸载。整卡显存观测峰值为 30,003 MiB。独立整卡采样在前九轮的去噪步内出现 443 个超过 500 毫秒的间隔，最长 5.75 秒。按 2026-12-03 验收决定，G6 将采样间隔作为观测信息。RSS 漂移超过原边界，已降低处理优先级，优先缩短 G5 整片耗时。
  - 并发组去噪期间的一次进程映射快照中，已完成 conditioning 的 UMT5 和 CLIP 权重文件分别仍有 4,523,116 和 1,195,152 KiB 驻留。修复 `85614bbb7` 将两者的文件映射绑定到编码会话，未确认的原生退役仍持有原映射。修复版 B 档已登记同输入、同 512 MiB VAE 工作区的对照，修复后的整片峰值和十轮漂移待实测。

- **2026-12-03（G5 档 B 同输入对照、VAE 工作区与 FastH3 回归）**
  - 冻结 ComfyUI `bdc63e72`、SageAttention 1.0.6 在 B 档独立暖机后，同一计时输入的成功下载用时 190.85 秒。Ferrum `cdcb642ec` 的 364.90 秒多用 174.05 秒，两侧均完整解码 121 帧 H.264/AAC。ComfyUI 和 Ferrum 相邻 GPU 查询启动的最大间隔分别为 542.66、2002.94 毫秒。这一对用于定位差距，正式 72 次配对仍待执行。Ferrum 的 45 个缓存命中窗口共搬运 187,002,224,640 字节。1,800 次预取的前台等待合计 1.433 秒，其中各窗口首层合计 1.430 秒，其余 1,755 层合计 2.825 毫秒。
  - B 档空间尺寸的 5 帧 VAE 对照中，卷积工作区由 512 MiB 调至 2 GiB 后，cuDNN 可选择原 BF16 权重的确定性 TensorOp 算法。4 个编解码块的 CUDA 核耗时之和从 1.5270 秒降至 0.9915 秒。两档的解码结果与冻结参考分别为 64.93230、64.93248 dB，两档彼此的后验相对 L2 为 0.21226%。整卡采样峰值由 13,247 MiB 升至 14,719 MiB。`9a27c1149` 允许按几何规格选取 VAE 卷积工作区，沿用同一设备总预算和原注意力配置。正式 B 整片画质、峰值和端到端收益仍在验证。
  - `8776e46a2` 和 14 包锁 `8041cbbb…` 运行原 FastH3 832×480、24 fps、124 帧样本。H.264/AAC 完整解码通过，MP4 与原发布文件逐字节一致，SHA-256 为 `ef9680e507015ef0439bf78ea7c2b462386a17ef88c60fc1501d59b02cdbbdb0`。

- **2026-12-03（G4 修复版三档与续接的 CLI / HTTP 验证完成）**
  - 附加档 C 使用 `a1704a6df`、BF16 SDPA、48 kHz 立体声驱动。480×832、24 fps、121 帧的 CLI 请求用时 303.86 秒，HTTP 请求在 306.70 秒内完整下载。两份 1,235,661 字节的 MP4 逐字节相同，SHA-256 为 `46cec6ffcc809c99b7dd3d03902369082dc721c463ae61de480e20280d1d22a4`。121 帧解码 RGB 和视频包均匹配原视频回归记录。源采样区间 `[0,242000)` 独立编码后的 238 个 AAC 包逐一匹配。修复版的 A、B、C 与续接至此均通过双入口媒体验证。与冻结 ComfyUI 样片的成对回放已归档，独立人工画质签核待完成。

- **2026-12-03（G5 档 B 暖态新输入）**
  - 同一 RTX 5090 上，`cdcb642ec`、Sage、CPU INT8 动作缓存的 1024×576、121 帧完整 HTTP 请求用时 364.90 秒，独立暖机请求 371.93 秒。两次均成功交付并解码 H.264/AAC。计时请求的 5 个首次窗口合计用时为动作 56.86 秒、生成 17.74 秒，45 个缓存命中窗口合计为动作 26.71 秒、生成 157.85 秒。VAE 编码及输入处理用时 48.53 秒，VAE 解码至 RGB 用时 31.46 秒。计时观测超过 165 秒目标，尚无同输入 B 档 ComfyUI 正式配对结果。资源监控漏采 17 次，相邻 GPU 查询启动的最大间隔为 2.003 秒。

- **2026-12-03（G5 档 A 同输入整片对照与编码器实测）**
  - 同一 RTX 5090、同一 Sage 精度与计时输入下，Ferrum 从 `d4fd29d66` 的 237.53 秒降到 `cdcb642ec` 的 134.13 秒，降幅 43.53%。两份 480×832、81 帧、24 fps 的 H.264/AAC 成片逐字节相同。ComfyUI `bdc63e72`、SageAttention 1.0.6 在同一计时输入上用时 77.95 秒，Ferrum 多用 56.18 秒。两侧计时均截至完整下载，随后全量解码通过。两侧计时请求均无漏采或超时查询，但相邻 GPU 查询启动的最大间隔分别为 536.23、531.10 毫秒，超过实验预设的 500 毫秒采样间隔。暖机阶段分别有 12 次和 2 次查询本身超过 500 毫秒。本轮仅含一对计时请求，正式胜出与 P99 仍待 §8 的完整配对实验。
  - `f87ed60a8` 将 UMT5 的 scaled FP8 权重分块并行展开到原受管 Host 缓冲。冻结的 24 层 UMT5 编码器按原版、候选、候选、原版顺序实测，进程墙钟分别为 10.15、4.35、4.18、10.31 秒。四次 token 和 mask 均匹配参考，隐藏态相对 L2 误差均为 `1.681e-6`，最大绝对误差均为 `2.041e-6`，关闭后受管 Host 已分配 0 字节。该计时只覆盖编码器。
  - 重新导出当前源码的 provider 声明后，原 72 项声明中有 11 项实现指纹过期。按相同 SM120、CUDA 12.8 与源构建凭据重新封装 14 个包。42 个源编译对象逐字节一致，14 个包的描述对象已更新。`8776e46a2` 的发布校验确认新锁 `8041cbbb73ff06265f9e7ed1223e8a42cf566b5c89a803cfb8c7007a9c1e4858` 匹配当前目录清单，并拒绝用旧锁 `52270389…` 验证该清单。上述首层及整片诊断保留旧锁与实际二进制身份，正式运行使用重新封装的算子。

- **2026-12-03（G4 修复版 A 档整片，G5 VAE 空间注意力）**
  - `a1704a6df` 在 RTX 5090 上生成 A 档 480×832、24 fps、81 帧。CLI 请求用时 167.03 秒，HTTP 提交到完整下载 170.75 秒。两份 1,493,074 字节的 MP4 完全相同，SHA-256 为 `391df27c5fc2a3a68353f7456f283acb9e1f3398101de645480728ff0d0fc166`。对照 `7b6115995` 同输入的 466.85 秒冷 CLI，81 个 H.264 包及所有解码 RGB 帧逐项一致。取原驱动 48 kHz 立体声区间 `[0,162000)` 独立编码，160 个 AAC 包的时间、首包预跳及压缩数据全部匹配。修复版 CLI 的峰值 RSS 为 8.48 GiB，整卡显存采样峰值 28,977 MiB。
  - `b97551966` 在保持 FP32 点积归约顺序和在线 softmax 顺序的前提下，按相邻空间位置分块读取 VAE 注意力的键。相同 B 档空间几何的 5 帧编码与解码试验中，4 次空间注意力的中位用时由 451.99 降至 142.88 毫秒，GPU 核耗时之和由 2.753 降至 1.530 秒。编码的后验张量和解码 RGB 张量均逐字节一致。完整请求的端到端收益待实测。

- **2026-12-03（G6 同服取消与恢复实测，G5 暖态基线）**
  - 在 RTX 5090 上，`d4fd29d66` 的同一 BF16 服务进程先后处理两次运行中取消、一次排队取消和一个新的 128×96、5 帧请求。排队请求从 DELETE 到收到取消结果用时 68 微秒。两次运行中 DELETE 均落在第 2 个去噪步，分别于 13.75 和 14.46 毫秒后收到取消结果，均在当前步结束，各自退役 19,988,440 字节动作缓存。随后一个新请求完成全部 10 步并交付可完整解码的 H.264/AAC 视频。
  - 两次取消及恢复请求后的空闲观测均显示 Host 已分配 0 字节、设备动态内存与已注册的锁页 Host 均为 0 字节。服务保留 8,191 字节队列容量、16,167,772,160 字节静态层权重与 956,301,312 字节启动及流预算。完整规格的同服 10 轮 A/B 和四请求并发排队另行验收。
  - 同版本、M64 算子锁的另一 A 档 Sage 服务在暖机后连续处理不同输入。暖机完整下载 249.93 秒，随后计时请求 237.53 秒，均成功解码。计时请求的 9 个缓存命中窗口共用 145.70 秒生成、8.20 秒动作，VAE 编码与解码分别用时 17.80、12.19 秒。该轮提供替换寄存器内核前的整片对照。下一版沿用相同的暖机和计时输入。

- **2026-12-03（G5 寄存器实现的真实首层对照）**
  - 在同一 RTX 5090 上，用冻结的 A 档首步模型输入，按原版、候选、候选、原版顺序各执行一个完整动作与生成块。`cdcb642ec` 使用 PTX 矩阵指令，分数、softmax 概率和累加结果保存在寄存器中，每个线程块异步双缓冲读取 K/V。对照 `73c712a59` 的生成自注意力核两次用时 304.18、304.87 毫秒，新实现为 65.21、65.36 毫秒，平均耗时下降 78.56%。动作自注意力核平均从 255.13 降至 61.66 毫秒。五组冻结样例的数值指标均与对照相同，四次真实首层的动作和生成输出分别逐位一致。
  - 新 14 包算子锁 SHA-256 为 `52270389cbd61acc2a62be02a4afbf22ec8dd7eac898ba187954faed59cd52cd`。计时范围限于 CUDA 自注意力核。整片包含其余 39 层、条件编码、VAE 和媒体处理，正式性能结论仍按第 8 节的双引擎端到端配对取得。

- **2026-12-03（G4 修复版 B 档 CLI 整片与源音轨）**
  - 在同一 RTX 5090 上用 seed 1102、10 步 BF16 SDPA、CPU INT8 动作缓存生成 1024×576、24 fps、121 帧整片。`a1704a6df` 的 CLI 请求用时为 420.61 秒，对照 release `a0f4631c1` 为 885.29 秒，两版各启动一次冷进程，修复版包含多项改动。进程墙钟分别为 421.71 和 887.93 秒。45 个缓存命中窗口中，动作分支合计从 348.42 降至 25.99 秒，生成分支从 306.69 降至 207.08 秒。修复版 CLI 进程峰值 RSS 为 25.53 GiB，整卡显存采样峰值为 20,825 MiB。正式的同精度 ComfyUI 暖态配对仍待执行。
  - 修复版整片 SHA-256 为 `81c9e56ba14e5c983df498e5978e53b3a10e98754c1b3511f89859a979295328`。全部 121 个 H.264 包的时间与数据、121 帧解码 RGB 均与对照逐项相同。取原驱动的 48 kHz 立体声区间 `[0,242000)` 独立编码，238 个 AAC 包的时间戳、时长、首包预跳和压缩数据逐项匹配。同输入的 HTTP 请求在 421.57 秒内完整下载，1,016,529 字节与 CLI 成片逐字节相同，完整解码无错误。

- **2026-12-03（G4 续接音轨与 G6 取消后恢复）**
  - 修复音轨的 `a1704a6df` release 从原始驱动帧偏移 81 和上段最后一张生成图继续，RTX 5090 上 CLI 请求 9 帧后交付 8 帧 480×832 H.264。完整 MP4 的 SHA-256 为 `8210770a2c2b2913f4b89c99f467b5af593df5a06ed9cce6e90d20b6392669d3`。原驱动重采样至 48 kHz 后，取半开区间 `[162000,178000)` 得到 16,000 个立体声采样帧。成片 17 个 AAC 包与独立编码参考逐包匹配，包括时间戳、有效时长、首包预跳和压缩数据。相同 HTTP 请求在 40.30 秒内交付全部 154,148 字节，与 CLI 成片逐字节相同。
  - 单个 5090 服务进程上首次真实取消试验中，排队请求与正在去噪的请求均完成取消，运行请求在第 2 步收敛并退役 19,988,440 字节动作缓存。随后一个新作业完成条件编码，却在进入去噪前被拒绝。共享 worker 对已安装的单请求执行计划重复调用了批尺寸扩展；`d4fd29d66` 改为仅在所需批尺寸缺失时扩展。在硬件无关的执行器回归中，两次连续取消后新请求完成了全部去噪步。5090 同服恢复出片仍须实机验证。
  - 原 14 算子锁的完整 Sage A 档暖机请求用时 274.56 秒，其中 9 个缓存命中窗口的生成分支用时 167.68 秒，动作分支用时 9.28 秒。不同输入的下一条请求在条件编码后同样因上述重复扩展失败。该试验的正式计时请求成功数为 0/1；新版本会用独立的暖机和计时输入重验。

- **2026-12-03（G4 主档 A 内存对照与 G5 首层核计时）**
  - 在相同 RTX 5090、BF16 SDPA、seed 1101、81 帧 HTTP 请求上，仅改变 DiT 权重归档的映射生命周期（对照 `7b6115995`，候选 `87fa086c6`，主线改动 `6212cf694`）。服务进程内核记录的峰值 RSS 从 24.29 降至 **11.48 GiB**，达到 20 GiB 门槛。DiT 文件页的采样峰值从 15.37 降至 0.47 GiB，整卡显存两次均为 26.74 GiB。完整下载由 476.89 变为 459.44 秒。两侧 MP4、81 帧 RGB 和解码 PCM 均相同；此次单变量对照保留了旧版音轨，修复版资格继续独立记录。
  - 档 B 的主机历史对照（`06071d020`）与设备历史 release（`a0f4631c1`）在相同 seed 1102 和 1024×576×121 几何下，全部 121 个 H.264 包的 payload 及解码 RGB 帧逐项一致。两次使用不同版本的 FFmpeg 编码 AAC，且均早于音轨修复。
  - 使用固定 A 档首步输入在 5090 上按原版、候选、候选、原版顺序剖析 Sage 首层。候选在每个线程块的共享内存中暂存 K/V，并在寄存器中复用 Q。`73c712a59` 的生成分支自注意力核中位耗时从 353.78 降到 304.85 毫秒（−13.83%），动作分支自注意力核从 301.02 降到 255.25 毫秒（−15.20%）。两版的 5 组冻结数值样例结果一致，4 次真实首层的两个分支均逐位相同。耗时范围为单个 CUDA kernel，整片性能仍待正式配对。

- **2026-12-03（G4 附加档 C 的 CLI 与 HTTP 对齐）**
  - RTX 5090 上，同一 `7b6115995` release 对相同 C 输入、seed 1103、BF16 SDPA 与 10 步 LCM 生成的两个 MP4 逐字节相同。两个文件均为 1,235,466 字节，SHA-256 为 `bb941857c156b750a1fce90b0430d438dca5ad3155be2585f4127c3202bc166e`。独立解码后的 121 帧 RGB24 哈希逐帧相同。此次旧版两入口都复现了下述驱动音频排列缺陷；修复版音轨需再与原始驱动比对。
  - C 的这次冷 HTTP 请求从派发至完整下载用时 861.18 秒。每 500 毫秒采样共 1,724 次，零跳过；整卡显存观测峰值 22,265 MiB。服务进程树 RSS 之和的采样峰值为 34.57 GiB，可能重复统计共享页。正式暖态性能实验另计。
  - 同输入、同 seed、同精度的冻结 ComfyUI 参考成片 SHA-256 为 `472530cb531750ed2fea73019e14f18b53bea16bf0bbadb0f3a8b206ef38fd49`。两侧 121 帧已按顺序配对并每 16 帧放大复查，可见同一名运动员、训练馆墙面、开合跳和随后俯身起立的连续动作。两片在快速伸臂时均有手部运动模糊。库外保留并排回放供独立人工验收。

- **2026-12-03（G4 驱动音频复核，B 档新版 VAE 成片）**
  - 对 A、B、C 的原始驱动和 CLI 成片分别解码 PCM 后，发现左右声道样本排列错误。旧版把模型预处理用的两段单声道平面直接传给了要求左右交错的 AAC 编码器。三档的帧数、视频全解码、音轨长度和旧版 A 两入口一致性仍有实测记录；默认驱动音轨与续接音轨的内容须用修复后的两入口成片复验。
  - `a0f4631c1` release 的 B 档在 RTX 5090 上完成 1024×576、121 帧和 50 个去噪窗口。完整解码成功，端到端 CLI 用时 885.29 秒，峰值 RSS 25.70 GiB，整卡采样峰值 20,409 MiB。受管设备历史已支持完整 B 档的 VAE 编解码。5 个冷窗的 pose/gen 合计 93.11/33.35 秒，45 个热窗的 pose/gen 合计 348.42/306.69 秒，VAE 编码（含输入解码）49.03 秒、VAE 解码到 RGB 31.69 秒。该版本仍受上述音频问题影响，正式配对性能实验另计。

- **2026-12-03（G4 主档 A 完整 CLI/HTTP 对齐与 B 配对画面）**
  - 同一 RTX 5090、`7b6115995` release、seed 1101 和 A 配置下，HTTP 下载与 CLI 的 1,493,140 字节 MP4 逐字节一致。SHA-256 均为 `ba5eed1be2239e479b50e07c484b84cbc9c8edb3e1c7fd06d931766678f5691e`。分别解码后 81 个 RGB24 帧哈希逐项相同，PCM 音频哈希相同。单次冷 HTTP 请求从提交到收齐文件为 476.89 秒。
  - A 服务进程的内核峰值 RSS 为 25,473,072 KiB（24.29 GiB），同一 PID 在峰值附近的文件页为 22,296,648 KiB，匿名页为 3,073,512 KiB。DiT 归档贡献约 15.37 GiB 文件页。该服务与前一条 CLI 的 RSS 均超过 20 GiB。受管 Host 容量与 Linux 进程 RSS 分别测量。
  - 档 B 的冻结 ComfyUI 参考 MP4 SHA-256 为 `08ce4a0038f4af88637d9443aba92f0ade0c444f07cf71f8ee1f726660c8e4d1`。与 `06071d020` CLI 成片使用相同输入、seed 1102、BF16 SDPA、10 步与 9/3 分窗。121 对连续帧及每 16 帧细节图已检查。两侧的运动员、服装和白色背景持续一致，弯腰、起身、举臂的次序一致。双手举过头后有画幅外细节，仍需独立人工复查。

- **2026-12-03（G4 三档首轮 CLI 成片与主档 A 内存缺口）**
  - RTX 5090 上，`7b6115995` release 使用统一的视觉编码预处理、BF16 SDPA、10 步 LCM 和 seed 1101，生成主档 A 的 480×832、24 fps、81 帧视频。MP4 SHA-256 为 `ba5eed1be2239e479b50e07c484b84cbc9c8edb3e1c7fd06d931766678f5691e`。完整解码无错，音画相差 21.33 毫秒，请求耗时 466.85 秒。整卡显存采样峰值为 27,377 MiB，进程峰值 RSS 为 25.94 GiB，超出 A 的 20 GiB 上限。
  - 相同 A 输入、seed、精度和步数的冻结 ComfyUI 参考片 SHA-256 为 `1262e8a6551ae903d807b1240c55dda8c563b7a796362d1a4c3208a1e882d36d`。81 帧已配对检查并导出并排视频。两片均保持卧室、人物与玩偶，快速挥手时的手和前臂形态有差异，两片均延续卧室场景。正式人工配对验收待完成。
  - 档 C 以 `7b6115995` release、seed 1103、BF16 SDPA、10 步 LCM、21/8 分窗及 CPU INT8 pose cache 生成 480×832、24 fps、121 帧 H.264 yuv420p 与双声道 48 kHz AAC。MP4 SHA-256 为 `bb941857c156b750a1fce90b0430d438dca5ad3155be2585f4127c3202bc166e`。完整解码无错，121 个 RGB 帧哈希各异，最低单帧空间亮度方差 2980.93，音画相差 21.33 毫秒。请求耗时 861.33 秒，进程峰值 RSS 30.73 GiB，1,717 条整卡观测的峰值为 22,265 MiB。
  - C 的 20 个窗口中，2 次创建、18 次命中，最终注册 13,109,657,520 个缓存字节。720 次 H2D 共传输 117,983,174,400 字节。该成片使用已验证的 Host VAE 历史路径。设备侧历史路径的首个 C 尝试在 Core 计划绑定时发现别名冲突，修正后的完整媒体复测另计。三档的首次 CLI 媒体证据现已齐备，完整尺寸的 CLI/HTTP 对齐及 B/C 与冻结参考的配对复查仍在进行。

- **2026-12-03（G4 主档 B 的首个完整 CLI 产物）**
  - RTX 5090 上，`06071d020` 调试构建以 seed 1102、BF16 SDPA、10 步 LCM 和 9/3 静态分窗生成了 1024×576、24 fps、121 帧的 H.264 yuv420p 视频。MP4 SHA-256 为 `3c26007f75081f7a01980bac095135667222a6b8b9bc8afd2fdc53f342f0a610`。全片解码无错，121 帧 RGB 哈希各异，最低空间亮度方差为 1431.15。视频时长 5.041667 秒，48 kHz AAC 时长 5.063000 秒，音画相差 21.33 毫秒。
  - 首步建立 5 个 CPU INT8 缓存窗口，注册总量 20,779,335,480 字节。后续 45 个窗口全部命中，1,800 次传输共 187,002,224,640 字节，前台等待合计 2.058 秒。该请求用时 1749.56 秒，整卡显存采样峰值为 21,657 MiB（500 毫秒采样设置，3,498 条观测），进程峰值 RSS 为 32,452,276 KiB。正式 release 两入口一致性、同档画质对照及 G5 配对性能实验仍待完成。
  - 分发配置已支持按请求几何选择缓存、分窗和 DiT 驻留。正式配对客户端支持独立预热媒体。在冻结 ComfyUI 的 CPU 媒体节点上已验证两份输入的上传、原生工作流提交与完整 H.264/AAC 下载，得到可解码的 128×96、5 帧视频。

- **2026-12-03（G4 主档 A 的首个完整 CLI 产物）**
  - RTX 5090 上，原始参考图和带音轨驱动视频、seed 1101、10 步 LCM、BF16 SDPA、GPU INT8 pose cache 已跑通 480×832×81。该调试构建使用 4096 行 FFN 图分块与热步临时区回收。单请求用时 710.96 秒。MP4 SHA-256 为 `e0626116d8efd58012a11c8b8a3b4151f5e26a8398b5c5f34a7381d8288100b4`。
  - 全片 81 帧 H.264 yuv420p，24 fps，时长 3.375 秒。48 kHz AAC 时长 3.396333 秒，音画相差 21.33 毫秒。FFmpeg 全量解码无错误，81 个 RGB 帧哈希各异，最低单帧空间亮度方差为 2048.72。该构建沿用较早的视觉编码预处理。正式验收将以统一应用 `0d93df350` 预处理的 CLI、HTTP 和冻结 ComfyUI 样片复查。
  - 可选 Sage SM120 原生包通过三个矩形和两个分组参考输入的静态链接实测。矩形 Q/K 量化码与 scale 逐位相同，最终输出最大相对 L2 为 0.00000488。两组共享前缀输出均逐位相同。真实 Sage CLI 以 seed 1101、2 步、128×96 生成了 5 帧 H.264/AAC 视频，完整解码通过。性能胜出与长稳仍待正式配对实验。

- **2026-12-03（G3 已验收，G4 两入口首片）**
  - G3 已由 A-0023 正式放行。G4 的 `480b8c93e` 在同一 RTX 5090 上通过真实 CLI 和 HTTP 作业生成 128×96、24 fps、5 帧小规格样片。两份 H.264/AAC MP4 的 SHA-256 均为 `7cc10474539c710a664fc98a1b3a7133e6f4b0c4c8aa7498c33c09766b1e9766`。5 帧 RGB24 分帧 SHA-256 逐项相同，音画时长差 21.3 ms，完整解码退出 0。
  - 正式 A 规格首次用 `c3848e192` 跑到第 32 层冷步时，GPU 拒绝了所需动态分配。该次输出失败，末段整卡采样观察到 29,329 MiB。精确共享 K/V 前缀和 FFN 整行分块分别针对注意力和中间激活峰值；正式 A/B/C 的成片与硬件峰值仍需实测。

- **2026-12-03（G3 数值实测，G4 媒体与组件接入）**
  - 主档 A 在 RTX 5090 上以冻结 ComfyUI 的默认 BF16 Flash SDPA 为参考，采用实际 10 步日程的首步、seed 1101。Ferrum `9ddfb8aad` 从 7 项原始模型输入执行 patch、时间及上下文投影、40 层双分支及速度场输出头。对 480×832×81 的全部 2196480 个速度值，余弦相似度为 0.99988180，相对 L2 为 1.54015%，最大绝对差为 0.234375。该结果达到 §7.2 单步速度场门槛。
  - 冻结 Comfy 主档 A 自身的 40 层 BF16 缓存命中步与独立复算逐值相同。相同输入下，其 INT8 与 BF16 命中步余弦为 0.99985494，相对 L2 为 1.70327%。Ferrum 使用相同的实际第二步分别重算、冷填后命中 BF16、冷填后命中 INT8。BF16 与重算的 2,196,480 个速度值逐位相同，最大相对误差为 0；INT8 与 BF16 命中的余弦为 0.9998892192，相对 L2 为 1.4887912%。40 层均命中，INT8 实际缓存 6,714,654,680 字节。无缓存第二步对冻结默认 Flash 的相对 L2 为 1.75626%。保留紧凑 128×96×5 的早期未达标结果：`7c715c0be` 的冷步对默认 Flash 为 3.53859%，INT8 与 BF16 热步为 3.10758%，BF16 命中与完整复算的 9216 项逐位一致。
  - 真实驱动视频经过流式 Wan VAE 编码并与原始 posterior 比较；解码以同一冻结潜变量为输入。480×832×81 的编码相对 L2 为 0.26401%，解码 PSNR 为 63.112 dB，MAE 为 0.0003022；1024×576×121 分别为 0.25883%、64.466 dB、0.0002456；480×832×121 分别为 0.26403%、63.184 dB、0.0002986。三档均达到编解码数值门槛。
  - `2494d9e8c` 的 UMT5、CLIP、Wan VAE 与 DiT 共用 CUDA runtime、容量账本和 provider 注册。真实 RGB24 输出沿源时间区间裁剪，驱动音频按同一区间采样。该切片通过 macOS CPU 与 5090 CUDA 全目标 engine 编译。G4 的三档 MP4、正式性能配对与长稳结果待实测。

- **2026-12-03（G2 扩散、W8A8 与编码器实测）**
  - 在同一 RTX 5090 上，以冻结 ComfyUI `bdc63e72` 的 PyTorch SDPA 精度档、非方形参考 PNG 和短提示词核验 `97837b0a3`。UMT5 全部 512 个 ID 与 mask 均逐项相同，有效的 10 行隐藏态余弦为 0.999999999999，相对 L2 为 0.0001681%，被 mask 尾部全零，24 层依次卸载后受管 Host 余额为 0 字节。这次独立程序含加载与对比的墙钟时间为 11.82 秒。
  - CLIP 原始 521 项归档经 31 层计算得到 `[1,257,1280]`。相对 L2 为 0.14935%，余弦为 0.999998885。冻结 cuDNN 在首个 patch 卷积启用 TF32；单独切换为 IEEE 运算会让参考隐藏态变化 0.61248%。Ferrum 的默认数值配置仅在该投影输入采用 TF32 最近偶数舍入，输出和后续层保留 F32。独立程序含加载与对比的墙钟时间为 39.98 秒。
  - A/B/C 的 27 次 CUDA LCM 逐步噪声生成器 offset 全部匹配，步进分别为 12、20、16。774 个 FP32 抽样中 773 个逐位相同，最大绝对差约 1.19e-7。三档 FreeNoise 的完整时序重排分别验证 2196480、4718592、3194880 个元素，静态窗口与金字塔权重逐项一致。
  - SM120 CUTLASS W8A8 带 bias 的 72216 个 BF16 输出及通用 CUDA 路径的 12 个输出均与 CPU 规范逐位一致。更新后的完整 13 包 native operator set 再次运行正式 FastH3 124 帧，输出 MP4 与 G1 及原发布样本逐字节一致。

- **2026-12-03（G1 多家族视频重构及 FastH3 回归）**
  - 完成 §4.2 七项重构。CLI 和 HTTP 共享家族几何默认值、可选音轨输出与能力校验。续接 PNG 单独计入请求预算，分段画面与 PCM 使用同一源时钟。真实 H.264/AAC 测试覆盖带时间偏移的 44.1 kHz 音轨，121 帧 @ 24 fps 的区间保留 222338 个样本。
  - 在 RTX 5090 上分别经 `ferrum run` 与 `ferrum serve` 重跑正式 FastH3 单图输入（seed 1101）。HTTP 提交返回 202，完成后下载的 MP4、CLI 产物和原发布样本均为 3453885 字节，SHA-256 均为 `ef9680e507015ef0439bf78ea7c2b462386a17ef88c60fc1501d59b02cdbbdb0`。两路完整解码通过，视频为 832×480、124 帧、24 fps 的 H.264 yuv420p，音频为 32 kHz 双声道 AAC。
  - 验证提交 `8470ba91e` 通过全工作区格式、CPU 编译、测试和 Clippy 检查，测试合计 8611 项通过、102 项默认跳过。macOS Metal、5090 CUDA 全目标编译通过，另行运行的 SM120 FastH3 provider 初始化测试通过。该轮覆盖 FastH3 回归，Wan 数值与性能验收从 G2 起开展。

- **2026-12-02（G0 完成，进入 G1 多家族架构重构待启动）**：
  - 在 RTX 5090 上完成 `Comfy-Org/Wan-Animate-2` 蒸馏 INT8 ConvRot 4 份归档（24.90 GB）校验与 SHA-256 冻结；核对全部 safetensors 头文件与 ComfyUI `bdc63e72` 源码，确认 480 个量化线性层全部为 `int8_tensorwise + convrot(group=256)`，与 Ferrum 既有 [comfy_convrot.rs](../crates/ferrum-quantization/src/comfy_convrot.rs) 及 SM120 [cutlass_int8_fused_output.rs](../crates/ferrum-kernels/src/native_ops/cutlass_int8_fused_output.rs) 直接兼容；
  - 静态审计主干视频栈并锁定 §4.2 七处单模型硬耦合（强制 32 kHz 音轨、`cuda-fast-h3` feature 与 `VideoService`/`run.rs` 默认 `124` 帧耦合、CUDA 创建设备前无条件启用 NVFP4/VSA、`FastH3Worker`、请求扩展边界、`qwen_image21::image_input` 泄漏、`video_input` 从 `t=0`/16s 与样本 `0` 硬裁剪），明确 **G1 先做多家族视频底座重构并通过 FastH3 零回归，再落 Wan 实现**；
  - 冻结本 Goal 开发文档与 5 项量化验收门槛，提交草稿 PR [#535](https://github.com/sizzlecar/ferrum-infer-rs/pull/535)（独立工作树 `/Users/chejinxuan/rust_ws/ferrum-wan-animate-2-20261202`，分支 `feat/wan-animate-2-5090`）。当前无实现代码，无正式配对性能证据。
  - **G1 首步清单（架构重构，不打补丁）**：
    1. 重构 `ferrum-output::mp4` 与 `ferrum-engine::video_generation::output`，支持 `Option<AudioTrackSpec>`（纯视频 MP4 + 显式采样率音轨），保留 FastH3 32 kHz 回归不变；
    2. 从 `fast_h3/` 上提共享 `VideoCudaRuntimeConfig`（**设备能力启用贯穿至 `CudaDeviceRuntime` 创建之前**）与泛化 `IterativeVideoWorker<R, P, C, S>`，解除 `VideoService` 对 `cuda-fast-h3` 的绑定，抽象统一 `VideoPipeline` 与能力驱动的 fail-closed 请求扩展；将 FastH3 迁回共享骨架并删除重复状态机；
    3. 在 `ferrum-cli::video_product` 引入 `VideoProductDocument` 显式架构分派，去除 `run.rs` 读配置前预填 `124` 帧硬编码（改由已选中家族提供默认值），扩展 `VideoInputCodec` 支持画面与音轨共享源时间区间，并整理公共 `ferrum_models::image_input`；跑通全仓测试与 FastH3 回归后进入 G2。
