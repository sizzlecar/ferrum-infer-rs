# Qwen4-35B-A3B 原生推理与单张 RTX 5090 的 vLLM 对照目标

**交付目标**　在同一张专用 RTX 5090 上，Ferrum 能用 `ferrum run` 和 `ferrum serve` 运行 `Qwen/Qwen4-35B-A3B`。在相同模型权重、服务质量和资源预算下，Ferrum 的可持续并发、有效输出吞吐和客户端延迟都要至少追平 vLLM。

**2026-12-07 起点**　远端默认分支为 `main`，未发布 `master`。本计划按 `origin/main@dc117a90802a6390afd60fc0b6c6328b644ce423` 的生产代码制定。当前没有本目标的 5090 性能实测。先跑通真实模型，再优化端到端瓶颈。复用已有回归与 Rust 压测客户端，只为具体故障补必要测试。[主线快照](https://github.com/sizzlecar/ferrum-infer-rs/tree/dc117a90802a6390afd60fc0b6c6328b644ce423)

**实施进度（2026-12-07）**　固定 NVFP4 快照的文件头和 PLE 配置已通过正式模型加载入口，装配 40 层、246 个计算节点、1,211 组设备权重和一个主存 PLE 输入。默认文本上下文为 2048，显式请求更长上下文时启动学习式 QSA 选组。在 DGX Spark（GB10、SM121）上，跨六个分块的 4352 个查询全部选中参考组，掩码注意力保留了尚未成组的尾部 token。Spark 已逐片验证完整量化权重。正式 CUDA 构建 `9752eb474` 在 `run` 和 `serve` 均回答“二加二等于几”为 `4`。流式服务回报 36 个输入 token、2 个输出 token、自然停止和 `[DONE]`。两条交错请求也分别正确提取了回执编号、复述了前轮暗号。服务在 32 GiB 预算下接纳了 2048 上下文和 32 序列。在同一 Spark、同一批 ShareGPT 短请求上，最新文本构建 `1cdbf7b68` 启用 BF16 单行投影的流式读取、小批次专家权重共享和大批次原生 NVFP4 矩阵乘法。四档各 40 条、固定生成 8 token，Ferrum 共 160/160 条成功。

| 客户端并发 | Ferrum 有效输出 tok/s | vLLM 有效输出 tok/s | Ferrum / vLLM 首字 P95 毫秒 | Ferrum / vLLM 可见 TPOT P95 毫秒 |
| --- | ---: | ---: | ---: | ---: |
| C1 | 17.80 | 25.71 | 349 / 79 | 38.6 / 35.4 |
| C8 | 74.84 | 120.73 | 299 / 205 | 110.6 / 50.0 |
| C16 | 114.36 | 166.35 | 429 / 276 | 124.4 / 64.3 |
| C32 | 130.58 | 207.03 | 733 / 478 | 189.0 / 85.2 |

两端均实测到 1、8、16、32 个活跃请求。vLLM 在 C8、C16、C32 各有同一条请求的最后一个 emoji 被截断，成功输出各 312 token。Ferrum 从早先构建 `861776a58` 到此版，C32 短测从 103.79 提至 130.58 tok/s。C8 吞吐单轮从 76.68 变为 74.84，TPOT P95 从 98.8 升至 110.6 毫秒。

**README 长度，Spark 第一轮 C32**　两端分别重放 10 条预热、64 条正式请求，实际要求生成 129–256 token。正式请求共 9,924 个包装后输入 token、11,664 个请求输出 token，两端均观察到 32 条活跃序列。

| 引擎或构建 | 正式成功 | 有效输出 tok/s | 首字 P95 毫秒 | 可见 TPOT P95 毫秒 | SSE 间隔 P99 毫秒 | 端到端 P95 秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ferrum `861776a58` | 64/64 | 93.60 | 9342 | 359.7 | 892.6 | 85.71 |
| Ferrum `1cdbf7b68` | 64/64 | 99.73 | 8681 | 335.4 | 840.5 | 79.99 |
| vLLM `f247de72b` | 60/64 | 277.92 | 1253 | 93.2 | 190.3 | 22.67 |

新版 Ferrum 的成功吞吐为 vLLM 的 35.9%。vLLM 的 1 条预热和 4 条正式请求在正文里输出了保留标记。两轮冻结 ShareGPT 各 74 条，Ferrum、官方编码器和 Spark 上固定版本 vLLM 的 HTTP `/tokenize` 在全部 148 条请求上逐 token 一致。5090 跳板至目标机的 SSH 握手仍超时，5090 上两端均为 0/4 档实测。

另一次纯解码采样固定 32 路，每个请求生成 128 token。5.22 秒内 GPU 运算及传输活跃 2.39 秒。19 次从输出读回到下一步输入上传之间的空档共 2.75 秒。按 GPU 核累计时间计算，路由专家投影占 38.1%，BF16 矩阵乘占 21.7%，逐请求 QSA 注意力占 19.8%，GDN 循环更新占 14.7%。

进一步采样发现，32 路解码的 8 秒内，服务发生 11,364 次主缺页，实际读盘 1.44 GB。对同一普通服务重放相同的 32 条请求、每条生成 128 token，首次运行时 PLE 表有 9.8% 的页已在内存，第二次运行前用 27.45 秒把页驻留率提高至 97.0%。两次均 32/32 成功，有效吞吐从 109.65 提到 172.51 tok/s，可见 TPOT P95 从 290.7 毫秒降到 183.9 毫秒。计时期间读盘从 4.91 GB 降到 0.10 GB，主缺页从 39,584 降到 891。第二次重放也受益于第一次请求的热身，该结果用于定位缺页瓶颈。

逐请求 QSA 已改为同一批次联合执行。Spark 上 32 条独立序列、实际前缀 32–139 token 的单层 CUDA 测量从 1642.38 微秒降至 35.10 微秒。此项为算子计时，正式吞吐列使用常规服务的客户端测量。

## 1. Qwen4 怎样接入 Ferrum 主线

`run` 和 `serve` 共用模型源解析、模型注册与执行器装配。主线已有 Qwen3 MoE 和 Qwen3.5 混合模型，尚未注册 `Qwen4MoeForConditionalGeneration`。设计上新增 Qwen4 模型定义，两入口运行同一份解析后的执行计划。模型层声明计算与状态，CUDA 层提供符合这些声明的算子，现有引擎和调度器继续负责请求生命周期与连续批处理。[模型注册](../crates/ferrum-models/src/vnext/mod.rs) · [执行器装配](../crates/ferrum-engine/src/registry.rs) · [run](../crates/ferrum-cli/src/commands/run.rs) · [serve](../crates/ferrum-cli/src/commands/serve.rs)

| 设计问题 | 实现选择 | 在 5090 上验证什么 |
| --- | --- | --- |
| 哪些计算属于 Qwen4？ | 从 `qwen4_moe` 配置和权重构建 30 个 Gated DeltaNet 层、10 个 Qwen Sparse Attention（QSA）层、256 选 8 加共享专家的 MoE。复用数值合同匹配的 GDN 与 MoE 算子，补齐 QSA 索引选取、N-gram 嵌入和 Hyper-Connections。在 CUDA provider 内按权重实际布局和 SM120 能力选内核。 | 首先跑通单请求 prefill → decode；输出偏离参考时定位首个分歧步骤。低并发慢看单步耗时，高并发慢看专家分组和批量 GEMM。 |
| 32 GB 显存如何分配？ | 按选定量化包，让只读 N-gram 表驻主存，同一服务实例的各请求共享模型权重。每条活跃序列分别声明固定大小的 GDN 状态与随序列增长的 QSA KV 和索引缓存，执行计划另计临时 workspace。准入读取执行器给出的可用容量。 | 从 C1 加到并发边界时，实测显存、主存和 TTFT 的增长；若主机查表或上传占据关键路径，再按批合并查询和传输。 |
| 哪些状态能随请求复用？ | 按序列保存 N-gram 所需的 token 历史、GDN 状态和 QSA 缓存。分块 prefill 与逐 token decode 延续同一位置；并发换槽、取消和释放经现有引擎处理。启用前缀复用或 MTP 时，恢复到同一已提交 token 边界，连同这些状态一起恢复。 | 同一输入整段和分块执行都得到正确结果；一条请求取消、另一条继续解码、新请求复用槽位后，回答和容量仍正确。 |
| 两个入口怎样给出一致的结果？ | 共用官方消息编码、能力声明和输出协议。以官方编码器的 token ID 为准，兼容 Jinja 即使渲染出相同字符串，控制符 ID 仍可能不同。保留默认 `high`、`preserve_thinking` 和显式推理档位；服务层负责把生成结果流式返回。 | 用同一条多轮输入核对 CLI 与 HTTP 的 prompt IDs、最终答案及停止原因，再用流式请求核对 reasoning、正文与工具参数。 |

实现入口可从现有家族和 CUDA MoE 开始。每序列的固定或按 token 增长的容量由 runtime 合同表达，调度器从执行器取得准入结果。上述架构通过真实模型的单请求、并发和取消路径验收，直接复用这些请求做性能定位。[Qwen3.5 家族](../crates/ferrum-models/src/vnext/qwen35.rs) · [CUDA MoE](../crates/ferrum-kernels/src/backend/cuda/vnext_ops/transformer/moe.rs) · [状态容量合同](../crates/ferrum-runtime/src/model.rs) · [准入逻辑](../crates/ferrum-scheduler/src/vnext/admission_scan.rs) · [对话模板](../crates/ferrum-server/src/chat_template.rs) · [Qwen4 官方分词协议](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/README-tokenizer.md)

## 2. 单卡权重选择与交付顺序

Qwen4 的 35B 主体每 token 激活约 3B，另有约 20B 的 N-gram 嵌入表和 2B 的 MTP 模块。即使把嵌入表放在主存，官方公布的 BF16、FP8 主体也分别约为 **72.7 GB、39.7 GB**，还要留出运行时空间。原生 1,048,576 token 是模型上下文上限，5090 服务上限按实测显存、主存和延迟公布。[官方 BF16 快照](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) · [官方 FP8 快照](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c) · [vLLM 架构与权重说明](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)

| 项目 | 第一轮选择与退出条件 |
| --- | --- |
| 权重 | 首选同源社区量化 `local-inference-lab/Qwen4-35B-A3B-NVFP4@2dcbb0bfb2aa3144d979d588ed01c97732aa5bee`。发布者给出约 23.4 GiB GPU 权重、19.1 GiB 主机 FP8 嵌入表和 vLLM 的 `modelopt_mixed` 配方。两端使用同一份文件，分别记录各层权重/激活、KV、稀疏索引精度和 PLE 表驻留位置。先验证 5090 实际装载和生成。 [量化快照与启动参数](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4/blob/2dcbb0bfb2aa3144d979d588ed01c97732aa5bee/README.md) |
| vLLM | 从官方 `vllm/vllm-openai:qwen4` 起步，锁定镜像索引 `sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286`，TP=1。先取得一条正确回答，再试推荐的 MTP、prefix cache 和合适的并发/批 token 上限。按独立预跑选出这张卡上可持续的生产配置后冻结。 [官方配方](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) · [镜像身份](https://hub.docker.com/v2/repositories/vllm/vllm-openai/tags/qwen4) |
| 容量与备选 | 量 GPU 空闲/峰值、主存 RSS、PLE、KV/索引、Gated DeltaNet 每序列状态与 workspace，在相同上下文和资源上限下逐步加并发。若首选在 SM120 上有算子或容量阻塞，记录具体失败，转试同一份 W4A16 routed experts + FP8 PLE 权重，再做两端基线。若采用额外 CPU offload，冻结双方可用核心、RAM 和放置策略并单列结果。vLLM 无合格基线时，性能结论为待测。 [W4A16 候选快照](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE/blob/ee8dacf40c7a45f43a4ede1843499e99cbfb09b1/README.md) |

按本次已装配的图和固定 NVFP4 文件头计算，GPU 常驻权重为 **22.11 GiB**，包含 130 个 MXFP8 矩阵展开为 BF16 的空间。每条序列的 GDN 和 PLE 卷积状态分别为 64,389,120 B 和 147,456 B，另有每 token 20,480 B 的 BF16 KV。32 条序列均占满 2048 token 时，权重加这些状态合计 **25.29 GiB**。另需为激活、工作区、分页对齐以及 CUDA 运行时留显存。实际峰值和可同时解码的序列数由 5090 实测确定。

运维沿用 `ssh -F ~/ferrum-handoffs/20261111-fastvideo-h3-5090/ssh-config fastvideo-5090`。用户已将 5090 专用于本目标，可在测量前记录并暂停竞争 GPU、CPU 或主存的既有服务，保存原状态与恢复命令，保留 SSH 链路。Ferrum、vLLM 在同卡交替运行，客户端在目标机访问 loopback，跳板只用于运维。本次只读核对已连到跳板，目标 SSH 握手超时，目标上的空闲显存、驱动、服务占用与镜像安装情况留到首次连通时实读。

**交付顺序**

1. **vLLM 基线。** 单卡真实生成，按 C1、C8、C16、C32 取得吞吐、延迟和峰值显存基线。候选权重和目标机确认后即可和 Ferrum 接入并行推进。
2. **Ferrum 文本闭环。** 先让 CLI 回答，再让 HTTP 流式返回同一题。用少量可判定的真实请求验中文提取、跨轮引用、工具名与参数、自然停止；两条含不同标记的请求交错进入，取消一条，另一条正确完成，下一条可复用容量。预期字段/答案全部正确，串答、空最终答复、协议错误为零。出现差异时，先比较 prompt IDs，再定位首个错误层或解码步。
3. **性能优化。** 每轮选差距最大的一个工作点，看 prefill、decode、路由/专家 GEMM、主机 PLE 搬运、排队或流式刷新哪段占时，再改动并复测同一负载。中间迭代用短测；稳定后才跑下节正式对照和仓库要求的 workspace 与 CUDA 检查。编译通过只记录为编译结果。 [仓库检查约定](../AGENTS.md)
4. **完整模型能力。** 文本并发先验收。发布完整模型支持前，用官方 processor 对齐图片、视频输入，在两入口各完成可核对的图文问答和视频时序问答；公布单卡验证过的模态、媒体和上下文上限。媒体预处理和延迟单列，文本对照只覆盖文本服务。 [官方模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/README.md)

## 3. 5090 并发、吞吐与延迟验收

**主测试集用 ShareGPT。** 沿用 README 引用的 35B 测量，原始文件为 `ShareGPT_V3_unfiltered_cleaned_split.json`，SHA256 为 `35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4`。从每条对话取首个 human/GPT 问答对，seed 42，用 Qwen4 tokenizer 过滤，不截断。用户原文 4–1024 token，参考回答 128–256 token，每条请求的输出长度取各自参考回答的长度。输入、请求输出与 32 token 模板预留之和 ≤ 2048。两端核对实际包装后的 prompt IDs 和 usage，生成使用 greedy、重复惩罚 1、thinking off、`ignore_eos=true`。同一轮在两个引擎和同组各档重放相同的样本与顺序。[README 的 35B 对照](../README_zh.md) · [原始参数和命令](performance-rtx5090-popular-models-20261101.zh.md)

**正式并发固定为 C1、C8、C16、C32 四档。** C1 测单请求响应，C8 和 C16 与 README 的 35B 历史测试档位对齐，C32 测这张卡在 32 个客户端请求同时在途时的吞吐和排队延迟。四档每档 2 轮，每轮 10 条预热、64 条正式请求，超时 120 秒。每轮用同一选样池的 74 条数据跨引擎、跨档重放，第二轮换同一随机种子派生的下一批。

两端固定 2048 的上下文和调度批 token 预算，四档内保持各自的服务配置不变，统一关闭前缀缓存。分别公布实际活跃序列、排队请求、峰值显存和完成数。C32 表示客户端最多 32 条请求在途；如果服务端只能让其中一部分同时解码，其余请求的等待计入端到端延迟。遇到拒绝、超时或 OOM 时保留该档失败结果。

长输入使用同一 ShareGPT 文件另取 3584–4096 个原始输入 token 的问题，两端设置相同的 256 token 输出预算及足够的上下文，用于观察 prefill 对首字与并发解码的影响。自然对话也从同一文件取样，保留历史问答后发送下一条用户消息，开启模型默认 thinking，允许自然 EOS，检查最终回答与实际输出长度。现有 ShareGPT 性能采样器只取首对问答，多轮通过真实 chat 请求重放。这两组结果单列。

**打平按同一工作点逐项判定。** 两端在同一张 5090 上交替运行，使用常规连续批处理和同一个 Rust 客户端，直接采集请求计时与输出 token 数。各并发档分别比较，并公开失败档。

| 指标 | 量化标准 |
| --- | --- |
| 并发与正确性 | vLLM 能在共同超时内完整处理的客户端档位，Ferrum 也要完成同一批请求。正式请求错误、拒绝、超时、OOM 和输出长度不符均为 0。分别给出两端最高实测完成档和服务端活跃序列峰值。 |
| 吞吐 | 对每个双方可完成的档，Ferrum / vLLM 的有效输出 tok/s **≥ 1.00**。按成功请求的 usage 输出 token 总数除以从首个正式请求发出至全部收尾的秒数，另报完成 req/s。 |
| 延迟 | 在同一档，首字延迟 TTFT、每输出 token 时间 TPOT 和端到端延迟的 P95，以及可见 SSE 文本间隔的 P99，Ferrum / vLLM 均 **≤ 1.00**。报告两端 P50/P95/P99 的绝对毫秒数，用户可直接看出高并发带来的排队代价。 |

TTFT 从发请求计至首个非空文本，包含排队时间。TPOT 取（末次可见 − 首次可见）/（usage 输出 token − 1）。相邻非空 SSE 事件间隔单独统计，单 token 回答的 TPOT 和缺失样本单列。自然 EOS 请求另记首个正文、完整答复与停止原因。[流式客户端实现](../crates/ferrum-cli/src/commands/bench_serve.rs)

优化迭代用短测。正式结论列出各轮绝对值和配对比值。接近 1.00 或轮次方向不一致时，只在该档增加交替配对测量，给出 95% 区间；区间跨过 1.00 则记为“未证实打平”。报告附双方实际命令、版本、数据集与选样身份。
