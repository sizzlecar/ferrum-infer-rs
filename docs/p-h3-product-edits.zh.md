# 用 RTX 5090 给同一个杯子换 100 个场景

[English](p-h3-product-edits.md) · [压测工具](bench-images.md) · [P-H3 模型准备](image-generation.md#p-h3-setup)

[RTX 5090 实测报告](performance-rtx5090-p-h3-20261215.zh.md)记录了两版对照、ComfyUI 测量结果和未保留商品细节的样例。

## 准备输入

[杯子实拍照片](https://commons.wikimedia.org/wiki/File:PlainMug.jpg)来自 Henning Makholm，作者已将其置于公有领域。
图中是一个米白色直筒杯，杯口有一圈深色细边，右侧有一个把手。
转换为 PNG 时保留 1080 × 1116 的原始尺寸。准备好 FFmpeg、curl、jq 和 Rust 后，在仓库根目录用 Bash 执行以下命令。

```bash
RUN="$(mktemp -d)"
curl -fL https://upload.wikimedia.org/wikipedia/commons/2/20/PlainMug.jpg \
  -o "$RUN/PlainMug.jpg"
echo "c3ef360c9b31a9f3abb4f82c809bc60d524cb9bc75b22b1ef27bf4c80ac43255  $RUN/PlainMug.jpg" | sha256sum -c -
ffmpeg -hide_banner -loglevel error -cpuflags 0 -threads 1 \
  -i "$RUN/PlainMug.jpg" -frames:v 1 -pix_fmt rgb24 \
  -sws_flags accurate_rnd+bitexact -flags +bitexact -threads 1 "$RUN/PlainMug.png"
sha256sum "$RUN/PlainMug.png"
cargo build --locked -p ferrum-bench-core --example product_scenes
GEN="${CARGO_TARGET_DIR:-target}/debug/examples/product_scenes"
"$GEN" "$RUN/PlainMug.png" > "$RUN/photo100.json"
"$GEN" "$RUN/PlainMug.png" --count 8 > "$RUN/photo8.json"
"$GEN" "$RUN/PlainMug.png" --count 2 > "$RUN/photo2.json"
"$GEN" "$RUN/PlainMug.png" --count 1 | jq '
  .samples[0].id="warmup" |
  .samples[0].prompt="Place this mug on a white marble counter next to a lemon. Keep the mug unchanged."
' > "$RUN/photo-warm.json"
```

测试机使用 FFmpeg 8.0.1，转换出的 PNG 的 SHA-256 为
`38e38ee74de28f73dd9d5b97b0ef85a0082862b7216c5a7118b5ee13ec1582af`。
编码器版本可能影响文件字节，请让所有对照组使用同一份 PNG 和 JSON。
[数据集生成器](../crates/ferrum-bench-core/examples/product_scenes.rs)把 10 个地点和 10 种光照组合成 100 个场景。
小数据集按原顺序截取前 N 条。每次请求只传一张参考图，种子固定为 42，输出 1024 × 1024，按模型设定执行 8 步。

## 运行 Ferrum

将 `MODELS` 设为[两个模型目录](image-generation.md#p-h3-setup)的父目录，使用绝对路径。
示例配置的文本编码器和 DiT 采用 W4A8，VAE 为 INT8 ConvRot，扩写器读取 BF16 权重并以 F16 执行。
默认关闭 MTP 和两处视觉复用。29 GiB 是配置预算。每次启动使用新的输出目录，记录实际程序的摘要，并按运行环境填写命令中的服务端信息。

```bash
MODELS=/absolute/path/to/models
EXAMPLES=crates/ferrum-cli/examples
jq --arg models "$MODELS/" --arg trace "$RUN/trace.jsonl" '
  walk(if type=="string" and startswith("models/") then $models + ltrimstr("models/") else . end)
  | .continuous_trace={path:$trace,maximum_bytes:134217728}
  | .prompt_expansion_diagnostics={mode:"summary"}
' "$EXAMPLES/config/p-h3-image-cuda.json" > "$RUN/config.json"
RUST_LOG=warn,ferrum_engine::image_generation::timing=debug,ferrum_server::image_generation::timing=debug,ferrum.h3.main_vision=debug \
  ferrum serve --image-config "$RUN/config.json" --host 127.0.0.1 \
  --port 28739 >"$RUN/server.log" 2>&1 &
PID=$!
```

等服务开始监听端口，再检查健康状态和调度队列。确认服务健康，队列为空后继续。

```bash
curl -fsS http://127.0.0.1:28739/health | jq '.status, .images.scheduler'
```

先用一条独立提示词测冷请求，再测热服务。冷请求计时不含进程启动。
C8 指客户端最多同时等待八个请求，服务端每次去噪实际处理的图片数量可能变化。

```bash
ferrum bench-images --endpoint http://127.0.0.1:28739/v1/images/edits \
  --model P-H3-Image --server-config 'Ferrum, P-H3 W4A8, RTX 5090, 29 GiB' \
  --dataset "$RUN/photo-warm.json" --output "$RUN/cold.json" \
  --concurrency 1 --repetitions 1 --initial-server-state cold-declared \
  --capture-dir "$RUN/cold-out" --maximum-capture-bytes 1610612736 \
  --resource-server-pid "$PID" --resource-sample-interval-ms 1000

ferrum bench-images --endpoint http://127.0.0.1:28739/v1/images/edits \
  --model P-H3-Image --server-config 'Ferrum, P-H3 W4A8, RTX 5090, 29 GiB' \
  --dataset "$RUN/photo100.json" --output "$RUN/hot.json" \
  --concurrency 8 --repetitions 1 --initial-server-state warm-declared \
  --capture-dir "$RUN/hot-out" --maximum-capture-bytes 1610612736 \
  --resource-server-pid "$PID" --resource-sample-interval-ms 1000

bench_status=$?
printf 'bench-images exit code %s\n' "$bench_status"
jq '{complete, capture_complete:.capture.complete,
     resource_sampling_complete:.evidence.resource_sampling_complete,
     measured:.endpoints[0].measured}' "$RUN/hot.json"
```

即使有 JSON 文件也要核对退出码。所有请求和保存都完成后，命令仍可能因资源采样不全而返回失败。

低并发对照用 `photo2.json` 和 C1，短批次对照用 `photo8.json` 和 C8。每轮更换报告文件和图片目录。
对比八张不同参考图时，从**同一轮**的结果中取前八张，两组都使用这些文件。
需要成功保存编号 0 到 7 的图片。生成器会拒绝解码后像素完全相同的图片，每个请求仍然只传一张图。

```bash
"$GEN" "$RUN"/hot-out/e0000-measured-r000000-s00000{0..7}.png \
  > "$RUN/hot-out/distinct8.json"
```

要测试单次请求传多图，请使用[双杯图序对照](bench-images.md#two-references-in-one-request)。
所有压测结束并确认队列排空后，再正常停止本次测试服务，让它写完跟踪文件。
读取上限在 128 MiB 事件预算外给文件尾留了空间。`--bench-report` 关联热请求，计时摘要仍包含冷请求及该进程处理的其他请求。

```bash
kill -INT "$PID"
wait "$PID"
cargo run --locked -q -p ferrum-devtools --bin image_trace -- \
  --input "$RUN/trace.jsonl" --maximum-bytes 135266304 \
  --summary --bench-report "$RUN/hot.json"
```

## 用两张图检查 CUDA 分配等待

如果服务在申请显存时卡住，可以给 P-H3 的 `run` 或 `serve` 显式配置 `backend.initial_allocation_cache_bytes`。默认关闭。它要求启用原生流复用，示例里的 `native_lane_reuse_maximum_idle_lanes` 已设为 1。启动时先建立计算所需的 cuBLAS 句柄，再在私有 CUDA 池内临时申请、写入并释放指定字节数。反过来操作，首次创建句柄时会回收刚预热的空闲显存。

必须填正整数，且不能超过扣除原生资源预留后的张量预算。每次请求仍独立申请额度和初始化张量。池里的空闲显存可能留在卡上，也可能被回收。显存紧张或与其他进程共用显卡时，请先保留默认值。以下数字只用于复现这台 5090 上的对照。

```bash
jq 'del(.continuous_trace, .prompt_expansion_diagnostics)
    | .backend.usable_memory_bytes = 26843545600
    | del(.backend.native_allocation_reuse)' "$RUN/config.json" > "$RUN/base25.json"
jq '.backend.initial_allocation_cache_bytes = 23085449216' \
  "$RUN/base25.json" > "$RUN/warm25.json"
jq '.samples = .samples[57:59]' "$RUN/photo100.json" > "$RUN/pair.json"
jq '.samples = .samples[98:100]' "$RUN/photo100.json" > "$RUN/tail.json"
jq '.samples = .samples[57:65]' "$RUN/photo100.json" > "$RUN/eight.json"
```

先用 `warm25.json`，再用 `base25.json`，分别启动新进程，沿用上面的端口和命令。两次都将 `RUST_LOG` 设为 `warn,ferrum_engine::image_generation::p_h3::cuda=info,ferrum_engine::image_generation::timing=debug,ferrum_kernels::backend::cuda::vnext_runtime=debug`。确认预热组记录了 `outcome="prepared"`。如果没有足够容量、物理显存或可用私有池，服务会警告并跳过预热。计算流初始化或安全回收失败会终止启动。

每组先跑 `photo-warm.json`，再依次跑 `pair.json`、`tail.json`，后两次均用并发 2、热服务和 `--resource-process-scope process`。冷请求也使用同一采样范围。每次换新的 tmpfs 报告和图片目录。更新 `--server-config` 以反映实际设置。对照日志里的请求 ID、执行顺序、`allocation_bytes` 和 `driver_allocation_us`。这个时间只覆盖主机调用 CUDA 分配接口的等待。另记进程启动、退出耗时和解码后的像素摘要。

复现 29 GiB 的八图短测时，在原 `config.json` 里仅删除两项跟踪配置，保留原生分配复用，再给预热组添加相同的预热字节数。冷请求后只跑一次 `eight.json`，并发 8。关闭分配调试日志，保留启动结果和阶段计时。

## 在同一台机器运行 ComfyUI 单图对照

先停止 Ferrum 测试服务。在独立环境里启动 ComfyUI，监听本机 18189 端口，启用 `--cache-ram`。
需要相同的 P-H3 权重和内置的 PH3ImageConditioning 节点。将 `COMFY_PID` 设为该进程的 PID。
让 ComfyUI 的 `text_encoders` 同时索引 W4A8 文本编码器与 BF16 扩写器，`diffusion_models` 索引 DiT，`vae` 索引 VAE。
把[协议配置](../crates/ferrum-cli/examples/bench-images/comfy-ph3.json)和[工作流](../crates/ferrum-cli/examples/bench-images/comfy-ph3-edit.json)放在同一目录。
工作流绑定图片、提示词、尺寸和种子，采用 8 步 Euler 采样，关闭 MTP。
先把下方命令改为 `photo-warm.json`、并发 1、`cold-declared` 和单独的输出路径，执行一次冷请求，再按原命令执行热请求。

```bash
ferrum bench-images --endpoint http://127.0.0.1:18189 \
  --endpoint-protocol-config "$EXAMPLES/bench-images/comfy-ph3.json" \
  --model P-H3-Image --server-config 'ComfyUI 56f179f, P-H3 W4A8, MTP off, RTX 5090' \
  --dataset "$RUN/photo8.json" --output "$RUN/comfy.json" \
  --concurrency 8 --repetitions 1 --initial-server-state warm-declared \
  --capture-dir "$RUN/comfy-out" --maximum-capture-bytes 1610612736 \
  --resource-server-pid "$COMFY_PID" --resource-sample-interval-ms 1000
```

示例协议每次压测最多上传 512 MiB，同一文件多次上传也逐次计入。
检查执行记录，确认扩写、条件编码、采样、解码和保存节点都执行了。
客户端耗时包括上传、排队、轮询和下载。ComfyUI 使用串行工作线程、图缓存和独立的 VAE 路径，Ferrum 使用自己的调度、显存管理与分块解码。
这个对照只能用来比较两套服务在单图请求上的表现。

## 怎样看结果

客户端收到完整响应，并成功校验 PNG 及其尺寸，才计入一张有效图。用有效图数除以整轮实际分钟数得到每分钟有效图片数。
成功请求的延迟分布应与失败、超时数一起看。客户端收到响应体时停止计算该次延迟，之后的解码校验和写盘仍可能拖慢下一次发出请求。
样本少时，P95 和 P99 不能稳定代表长尾。

遇到停顿，先看报告中 `endpoints[].captures[].result.capture_ms` 记录的保存时间。
默认的 `--capture-durability sync-all` 会在每张图片写完后等待存储同步。
只需要临时看图时可以加 [`--capture-durability buffered`](bench-images.md#separate-png-capture-time-from-server-latency)。
它仍会等待图片写入，但省略逐图同步。系统崩溃时可能丢图，延迟写盘错误也可能无法发现。两种模式都会同步最终的 JSON 报告。
对比服务时，两边要用相同的存储介质和保存模式。

单卡独占时，用整轮分钟数除以有效图数，再乘 100，得到**每百张有效图占用的单卡分钟数**。
它包含等待、CPU 处理和 GPU 空闲。显存采样覆盖整张卡，可能漏掉瞬时峰值。跟踪文件记录的是互有重叠的主机时间段。
这些数据都无法给出 CUDA 内核的实际执行时长。

`--resource-server-pid` 只开启主机进程采样。如果物理显卡编号为 0 且 NVIDIA 查询能稳定响应，
可以加上 `--resource-gpu-index 0` 让客户端采样显存。两组对照需要使用相同的采样方式。
如果查询阻塞，请把这个诊断与计时测试分开，并标注缺失数据，不能将缺测当成零。

按样本顺序查看保存的图片，分两项判断。

- **主体保留**要求只出现一个完整的浅色直筒杯，右侧有一个把手，杯口有可辨认的深色细边。
  杯子被裁切、多出把手、杯口细边消失或形状与颜色明显改变，都不通过。
- **场景符合**要求看得出指定场景的特征，例如面包店的羊角面包、山景中的积雪山峰。
  只有光线变化不计入。这项评分没有逐项验证光照方向、台面材质或商品实际尺寸。
- 两项都通过才计为可用编辑。缩略图可能漏掉细节。本次由单个评审者目视筛查，未组织独立人工评审，也未使用感知相似度模型。
