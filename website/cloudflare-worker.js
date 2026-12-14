import shellInstaller from "../scripts/install.sh";
import powerShellInstaller from "../scripts/install.ps1";

const SITE_ORIGIN = "https://ferrum.pandaailabs.com";
const REPOSITORY = "https://github.com/sizzlecar/ferrum-infer-rs";
const RELEASE_VERSION = "0.23.0";
const RELEASE_URL = `${REPOSITORY}/releases/tag/v${RELEASE_VERSION}`;
const IMAGE_GUIDE_URL = `${REPOSITORY}/blob/v${RELEASE_VERSION}/docs/image-generation.md`;
const VIDEO_GUIDE_URL = `${REPOSITORY}/blob/v${RELEASE_VERSION}/docs/video-generation.md`;
const WAN_GUIDE_URL = `${REPOSITORY}/blob/v${RELEASE_VERSION}/docs/wan-animate-2.md`;
const IMAGE_PERFORMANCE_URL = `${REPOSITORY}/releases/tag/v0.15.0#qwen-image-performance`;

const css = String.raw`
:root {
  color-scheme: dark;
  --bg: #0b0d0f;
  --panel: #12161a;
  --panel-2: #181d22;
  --text: #f5f3ee;
  --muted: #a9b0b7;
  --line: #2b3238;
  --rust: #f0682f;
  --rust-light: #ff9b69;
  --green: #81d8a7;
  --bar-base: #47525e;
  --max: 1120px;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background:
    radial-gradient(circle at 12% 4%, rgba(240,104,47,.16), transparent 32rem),
    radial-gradient(circle at 90% 24%, rgba(129,216,167,.09), transparent 30rem),
    var(--bg);
  color: var(--text);
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  line-height: 1.6;
}
a { color: inherit; }
.wrap { width: min(calc(100% - 40px), var(--max)); margin-inline: auto; }
nav {
  position: sticky;
  top: 0;
  z-index: 10;
  border-bottom: 1px solid rgba(255,255,255,.08);
  background: rgba(11,13,15,.84);
  backdrop-filter: blur(18px);
}
.nav-inner { min-height: 68px; display: flex; align-items: center; justify-content: space-between; gap: 24px; }
.brand { display: inline-flex; align-items: center; gap: 11px; text-decoration: none; }
.brand span { font-size: .95rem; font-weight: 800; letter-spacing: .16em; }
.mark { width: 34px; height: 34px; flex: 0 0 auto; }
.nav-links { display: flex; align-items: center; gap: 20px; color: var(--muted); font-size: .92rem; }
.nav-links a { text-decoration: none; }
.nav-links a:hover { color: var(--text); }
.lang { border: 1px solid var(--line); border-radius: 999px; padding: 5px 11px; }
header { padding: 84px 0 56px; }
.eyebrow { color: var(--rust-light); font-size: .8rem; font-weight: 750; letter-spacing: .13em; text-transform: uppercase; text-decoration: none; }
.eyebrow:hover { text-decoration: underline; }
h1 { max-width: 900px; margin: 14px 0 20px; font-size: clamp(2.9rem, 7.5vw, 6.2rem); line-height: .98; letter-spacing: -.06em; }
.hero-copy { max-width: 780px; color: #c8cdd1; font-size: clamp(1.08rem, 1.9vw, 1.28rem); margin: 0; }
.hero-metrics { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-top: 32px; }
.metric-card { padding: 18px 18px 16px; border: 1px solid var(--line); border-radius: 14px; background: var(--panel); }
.metric-value { font-size: clamp(1.55rem, 2.8vw, 2.05rem); font-weight: 800; letter-spacing: -.03em; line-height: 1.1; color: var(--text); font-variant-numeric: tabular-nums; }
.metric-value.accent { color: var(--rust-light); }
.metric-value.ok { color: var(--green); }
.metric-label { margin-top: 6px; font-size: .88rem; font-weight: 600; color: #e2e6ea; }
.metric-sub { margin-top: 3px; font-size: .78rem; color: var(--muted); }
.actions { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 28px; }
.button { display: inline-flex; align-items: center; justify-content: center; min-height: 46px; padding: 0 19px; border-radius: 10px; border: 1px solid var(--line); background: var(--panel); text-decoration: none; font-weight: 700; transition: transform .12s ease, border-color .12s ease, background .12s ease; }
.button.primary { border-color: var(--rust); background: var(--rust); color: #180b06; }
.button:hover { transform: translateY(-1px); border-color: #59636c; }
.button.primary:hover { border-color: var(--rust-light); background: var(--rust-light); }
section { padding: 64px 0; scroll-margin-top: 68px; border-top: 1px solid rgba(255,255,255,.05); }
.section-head { max-width: 780px; margin-bottom: 26px; }
h2 { margin: 0 0 10px; font-size: clamp(1.9rem, 4.5vw, 3rem); line-height: 1.08; letter-spacing: -.04em; }
h3 { margin: 28px 0 10px; font-size: 1.2rem; letter-spacing: -.02em; }
.section-head p, .muted { color: var(--muted); }
p code { overflow-wrap: anywhere; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: .88em; background: rgba(255,255,255,.06); padding: 1px 6px; border-radius: 5px; }
.code-shell { overflow: hidden; border: 1px solid #303840; border-radius: 14px; background: #080a0b; box-shadow: 0 20px 60px rgba(0,0,0,.24); }
.code-top { display: flex; align-items: center; justify-content: space-between; min-height: 44px; padding: 0 16px; border-bottom: 1px solid #20262b; color: var(--muted); font-size: .82rem; }
.install-commands { display: grid; gap: 14px; margin-top: 16px; }
.copy-button { margin: 6px 0 6px 12px; padding: 6px 11px; border: 1px solid var(--line); border-radius: 7px; background: var(--panel-2); color: var(--text); font: inherit; cursor: pointer; flex-shrink: 0; }
.copy-button:hover { border-color: var(--rust); }
.copy-button:focus-visible { outline: 2px solid var(--rust-light); outline-offset: 3px; }
.copy-status { color: var(--muted); font-size: .88rem; min-height: 0; }
.copy-status:empty { display: none; }
pre { margin: 0; padding: 20px 22px; overflow-x: auto; color: #e6e3dc; font: 500 .9rem/1.7 ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
.code-shell pre { white-space: pre-wrap; overflow-wrap: anywhere; }
.command { color: #ffad80; }
.note { margin-top: 18px; padding: 14px 18px; border-left: 3px solid var(--rust); background: rgba(240,104,47,.07); color: #cdd1d4; border-radius: 0 10px 10px 0; }
.chart-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 20px; margin-bottom: 26px; }
.chart-card { padding: 22px; border: 1px solid var(--line); border-radius: 14px; background: var(--panel); }
.chart-card-head { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; margin-bottom: 16px; flex-wrap: wrap; }
.chart-card-title { font-size: 1rem; font-weight: 700; margin: 0; }
.chart-legend { display: flex; gap: 14px; font-size: .78rem; color: var(--muted); }
.legend-dot { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }
.legend-dot.f { background: var(--rust); }
.legend-dot.b { background: var(--bar-base); }
.bar-group + .bar-group { margin-top: 15px; }
.bar-group-label { font-size: .83rem; font-weight: 600; color: #d5dae0; margin-bottom: 6px; display: flex; justify-content: space-between; gap: 8px; }
.bar-delta { color: var(--green); font-weight: 700; font-variant-numeric: tabular-nums; }
.bar-row { display: grid; grid-template-columns: 1fr auto; align-items: center; gap: 10px; margin-top: 4px; }
.bar-track { height: 12px; border-radius: 4px; background: rgba(255,255,255,.05); overflow: hidden; }
.bar-fill { height: 100%; border-radius: 4px; }
.bar-fill.f { background: var(--rust); }
.bar-fill.b { background: var(--bar-base); }
.bar-val { font-size: .8rem; font-variant-numeric: tabular-nums; min-width: 78px; text-align: right; color: var(--muted); }
.bar-val.f { color: var(--text); font-weight: 700; }
.chart-callout { margin-top: 18px; padding: 14px 16px; border: 1px solid var(--line); border-radius: 10px; background: var(--panel-2); font-size: .84rem; color: #cdd1d4; }
.chart-callout strong { display: block; color: var(--text); margin-bottom: 6px; }
.chart-callout div + div { margin-top: 4px; }
.objective { max-width: 780px; margin-top: 18px; padding: 20px; border: 1px solid var(--line); border-radius: 14px; background: var(--panel); }
.objective p { margin: 0 0 10px; }
.objective math { margin: 16px 0 4px; font-size: clamp(.95rem, 2vw, 1.12rem); }
.objective-definitions { margin: 16px 0 0; padding-left: 18px; color: var(--muted); font-size: .86rem; }
.objective-definitions li + li { margin-top: 8px; }
details { margin-top: 22px; padding: 16px 18px; border: 1px solid var(--line); border-radius: 14px; background: rgba(18,22,26,.6); }
summary { cursor: pointer; color: var(--rust-light); font-weight: 700; }
details > :not(summary) { margin-top: 16px; }
.support-list { margin: 0; }
.support-list > div { display: grid; grid-template-columns: 190px 1fr; gap: 18px; padding: 16px 0; border-bottom: 1px solid var(--line); }
.support-list dt { font-weight: 700; }
.support-list dd { margin: 0; color: var(--muted); }
.benchmark-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 20px; }
.table-wrap { min-width: 0; max-width: 100%; overflow-x: auto; border: 1px solid var(--line); border-radius: 14px; background: var(--panel); }
.table-wrap + .table-wrap { margin-top: 18px; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: .9rem; }
caption { padding: 16px 16px 12px; text-align: left; font-weight: 700; }
caption span { display: block; color: var(--muted); font-size: .8rem; font-weight: 400; margin-top: 2px; }
th, td { padding: 11px 12px; border-top: 1px solid var(--line); text-align: right; }
thead th { color: var(--muted); font-size: .8rem; font-weight: 500; }
th:first-child, td:first-child { text-align: left; }
tbody th { font-weight: 600; }
.pos { color: var(--green); font-weight: 700; }
.warn { color: var(--rust-light); }
footer { margin-top: 40px; padding: 34px 0 48px; border-top: 1px solid var(--line); color: var(--muted); font-size: .9rem; }
.footer-inner { display: flex; justify-content: space-between; gap: 24px; flex-wrap: wrap; }
@media (max-width: 900px) {
  .hero-metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .chart-grid, .benchmark-grid { grid-template-columns: 1fr; }
}
@media (max-width: 820px) {
  header { padding-top: 64px; }
  .support-list > div { grid-template-columns: 1fr; gap: 6px; }
  .nav-links a:not(.lang) { display: none; }
}
@media (max-width: 480px) {
  .wrap { width: calc(100% - 28px); }
  .hero-metrics { grid-template-columns: 1fr; }
  .code-top { padding-inline: 12px; }
  .code-shell pre { padding: 16px 12px; }
  th, td { padding: 9px 7px; font-size: .82rem; }
}
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
  .button:hover { transform: none; }
}
`;

const logoShapes = `<rect x="4" y="4" width="56" height="56" rx="13" fill="#0b0d0f"/><path d="M16 14H50L47 24H29V31H38L35 41H29V52H16Z" fill="#f0682f"/><path d="M38 31H50L47 41H35Z" fill="#81d8a7"/>`;
const mark = `<svg class="mark" viewBox="0 0 64 64" aria-hidden="true">${logoShapes}</svg>`;
const logoSvg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" role="img" aria-label="Ferrum">${logoShapes}</svg>`;

const pairedTextBars = [
  { label: "Qwen3.5-4B Q4_K_M · C8", base: "llama.cpp", f: 1044.5, b: 713.66, fText: "1,045 tok/s", bText: "714 tok/s", delta: "1.46×", max: 1600 },
  { label: "Qwen3.5-4B Q4_K_M · C16", base: "llama.cpp", f: 1524.61, b: 824.84, fText: "1,525 tok/s", bText: "825 tok/s", delta: "1.85×", max: 1600 },
  { label: "Qwen3.5-4B BF16 · C16", base: "vLLM", f: 1306.8, b: 1153.9, fText: "1,307 tok/s", bText: "1,154 tok/s", delta: "1.13×", max: 1600 },
  { label: "GPT-OSS-20B MXFP4 · C8", base: "vLLM", f: 891.6, b: 819.8, fText: "892 tok/s", bText: "820 tok/s", delta: "1.09×", max: 1600 },
];

const qwen4bQ6Table = [
  ["C8", "47.23 / 56.70 ms", "153.78 / 196.50 ms", "1,044.50 / 713.66", "1.46×"],
  ["C16", "50.31 / 71.05 ms", "217.37 / 378.88 ms", "1,524.61 / 824.84", "1.85×"],
];

const earlierMatrix = [
  ["Qwen3.5-4B · Q4_K_M", "0.18.3", "llama.cpp", "960.8 / 634.7", "1,294.8 / 729.4", "pass / Ferrum ITL fail"],
  ["Qwen3.5-9B · Q4_K_M", "0.18.3", "llama.cpp", "731.6 / 550.5", "942.0 / 654.7", "pass / Ferrum ITL fail"],
  ["Qwen3.5-4B · BF16", "0.18.3", "vLLM", "840.0 / 684.6", "1,306.8 / 1,153.9", "pass / pass"],
  ["Qwen3.5-9B · BF16", "0.18.3", "vLLM", "563.4 / 508.2", "875.0 / 864.3", "pass / pass"],
  ["Qwen3-30B-A3B · GPTQ INT4", "0.18.3", "vLLM", "630.5 / 824.0", "848.8 / 1,263.7", "pass / pass"],
  ["Qwen3.5-35B-A3B · GPTQ INT4", "0.18.3", "vLLM", "717.6 / 625.6", "978.3 / 947.4", "pass / vLLM ITL fail"],
  ["GPT-OSS-20B · MXFP4", "0.18.4 R11", "vLLM", "890.9–892.3 / 819.8", "1,383.5–1,385.9 / 1,429.8", "pass / pass"],
  ["Qwen3.8-27B · UD-Q4_K_M", "0.13 cand.", "llama.cpp", "356.42 / 291.60", "535.51 / 377.41", "both fail / both fail"],
  ["Qwen3.8-27B · CT INT4", "0.13 cand.", "vLLM", "374.32 / 447.06", "654.04 / 733.86", "Ferrum fails / both fail"],
];

const gptOssDetails = [
  ["C8", "Ferrum R11 #1", "890.93", "155.70 / 227.27", "8.17 / 8.62", "8.00 / 14.38"],
  ["C8", "Ferrum R11 #2", "892.30", "157.81 / 226.31", "8.21 / 8.61", "7.95 / 13.02"],
  ["C8", "vLLM 0.31.0", "819.77", "94.75 / 387.13", "8.71 / 8.96", "8.16 / 33.00"],
  ["C16", "Ferrum R11 #1", "1,383.53", "346.93 / 462.27", "10.00 / 10.29", "9.88 / 11.73"],
  ["C16", "Ferrum R11 #2", "1,385.86", "340.35 / 444.62", "10.10 / 10.39", "9.89 / 12.27"],
  ["C16", "vLLM 0.31.0", "1,429.75", "174.08 / 183.29", "10.14 / 10.38", "9.47 / 34.24"],
];

const imageThroughput = [
  ["generation", "1024²", 8, "0.5193", "0.4428", "1.173×"],
  ["editing", "1024²", 1, "0.2943", "0.2631", "1.119×"],
  ["generation", "2048²", 2, "0.0799", "0.0772", "1.035×"],
  ["editing", "2048²", 2, "0.0686", "0.0685", "≈1.00×*"],
];

const pages = {
  en: {
    lang: "en",
    path: "/",
    alternatePath: "/zh/",
    alternateLabel: "中文",
    title: "Ferrum — Text, image and video inference in one Rust binary",
    description: "Text, image, and video inference in one Rust binary with no Python runtime. Runs on Metal, CUDA (SM89/SM120), and CPU with OpenAI-compatible APIs and continuous batching.",
    nav: [
      ["Install", "#quick-start"],
      ["Images", "#images"],
      ["Video", "#video"],
      ["Performance", "#performance"],
      ["Scope", "#support"],
      ["Project", "#project"],
    ],
    eyebrow: `v${RELEASE_VERSION} · MIT · Single Rust Binary`,
    h1: "Text, images and video.<br>One Rust binary.",
    lead: "High-concurrency LLM, image editing, and audio-video DiT inference with zero Python runtime. Runs on Apple Silicon (Metal), NVIDIA CUDA (SM89/SM120), and CPU with OpenAI-compatible APIs, continuous batching, and a built-in <code>/playground</code> UI. Production-tested for fallback image serving on NVIDIA L20.",
    heroMetrics: [
      { value: "1.85×", cls: "accent", label: "Qwen3.5-4B vs llama.cpp", sub: "1,525 tok/s · RTX 5090 C16" },
      { value: "108.8%", cls: "accent", label: "GPT-OSS-20B vs vLLM", sub: "892 tok/s · RTX 5090 C8" },
      { value: "+43.7%", cls: "ok", label: "FastH3 Video vs FastVideo", sub: "-32.3% C1 latency · NVFP4" },
      { value: "0", cls: "", label: "Python dependencies", sub: "CUDA · Metal · CPU" },
    ],
    primary: `Install ${RELEASE_VERSION}`,
    perfCta: "Benchmarks",
    secondary: "View on GitHub",
    quickTitle: "Install and run",
    quickLead: "One self-contained binary verified by SHA-256. Text serving needs no cuDNN or FFmpeg.",
    installTitle: "Installation commands",
    copyLabel: "Copy",
    copiedLabel: "Copied!",
    copyFailedLabel: "Copy was blocked. Select the command and copy it manually.",
    installNote: "Installers verify checksums and configure PATH. Open a new terminal on macOS/Linux; PowerShell is ready immediately. Rerun the same command to upgrade.",
    runtimeNote: 'macOS selects Metal. Linux/WSL selects SM89 (CUDA 12.4) or SM120 (CUDA 12.8) when visible GPUs match; Windows targets SM89 and bundles CUDA/VC runtimes. Unsupported or mixed GPUs fall back to CPU automatically. <a href="https://github.com/sizzlecar/ferrum-infer-rs/blob/main/docs/release-regression.md#prepare-the-candidate">Runtime requirements</a>.',
    runLabel: "Terminal chat",
    serveLabel: "OpenAI-compatible server",
    runNote: "Weights download on first use. Omit <code>--disable-thinking</code> to keep the model template's default reasoning behavior.",
    apiNote: 'Base URL: <code>http://127.0.0.1:8000/v1</code>, model <code>ferrum</code>. Supports Chat Completions, stateless Responses, SSE streaming, tool calling, and strict JSON Schema. Optional bearer auth via <code>--api-key</code>, <code>FERRUM_API_KEY</code>, or <code>[server] api_key</code>. <a href="https://github.com/sizzlecar/ferrum-infer-rs/blob/main/docs/openai-api-compatibility.md">API compatibility</a> · <a href="https://github.com/sizzlecar/ferrum-infer-rs/blob/main/docs/agent-serving.md">Agent serving</a>.',
    defaultsNote: 'Execution and capacity defaults adapt to available hardware memory; explicit flags take precedence. Compatible Qwen3.5 GGUF CUDA paths automatically use Q6 prefill acceleration. <a href="https://github.com/sizzlecar/ferrum-infer-rs/blob/main/docs/numerical-execution.zh.md">Numerical profiles</a> · <a href="https://github.com/sizzlecar/ferrum-infer-rs/blob/main/docs/cache-product.md">Caching</a>.',
    imageTitle: "Image generation and editing",
    productEdits: `<a href="${REPOSITORY}/blob/v${RELEASE_VERSION}/docs/p-h3-product-edits.md">Try one product photo in 100 settings</a> with <code>ferrum bench-images</code>. Compare response times, check whether the product stays recognizable, and test how changing the order of two pictures affects an edit.`,
    imageLead: 'Native <a href="https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo">Qwen-Image-2.1-Turbo</a> (up to 10 ordered PNG references on Linux CUDA and Apple Silicon Metal) and <strong>P-H3-Image</strong> (up to 8 ordered references with continuous batching on Linux CUDA SM89/SM120). Open <code>/playground</code> on any running image server for browser generation and editing.',
    ph3Setup: `On RTX 5090, install CUDA 12.8 and cuDNN 9.20 for CUDA 12. Keep <code>modular_model_index.json</code> and the prompt upsampler in <code>/models/P-H3-Image</code>. Put the Comfy package (W4A8 text encoder and DiT, INT8 VAE) in the sibling directory <code>/models/P-H3-Image-Comfy</code>. With this <a href="${IMAGE_GUIDE_URL}#p-h3-setup">P-H3 layout</a>, pass the model directory directly. Use <a href="${REPOSITORY}/blob/v${RELEASE_VERSION}/crates/ferrum-cli/examples/config/p-h3-image-cuda.json">--image-config</a> for custom paths or SM89 budgets.`,
    ph3DoctorLabel: "P-H3 · Check the model and GPU",
    ph3RunLabel: "P-H3 · Generate a yellow mug",
    ph3EditLabel: "P-H3 · Change the mug to blue",
    ph3ServeLabel: "P-H3 · Start the image API server",
    imageMetalNote: `Metal runs Qwen-Image-2.1-Turbo with a Q4_K_M GGUF DiT, FP8 text encoder, and BF16 vision/VAE — validated at 1024×1024 on a 16 GiB M4 Mac mini. <a href="${IMAGE_GUIDE_URL}#metal">Metal setup &amp; commands</a>.`,
    imageRunLabel: "Qwen-Image CUDA: text to image (FP8)",
    imageEditLabel: "Qwen-Image CUDA: edit PNG reference",
    imageServeLabel: "Qwen-Image CUDA: image API server",
    imageApi: 'Endpoints: <code>POST /v1/images/generations</code> (JSON) and <code>POST /v1/images/edits</code> (multipart with repeated ordered <code>image[]</code> PNGs). Returns PNG in <code>b64_json</code>; masks are unsupported. P-H3 Metal is not supported.',
    videoTitle: "Video generation on RTX 5090",
    videoLead: "Use the Linux SM120 build with CUDA 12.8, cuDNN 9 for CUDA 12 and FFmpeg with libx264 and AAC. Video inputs also need ffprobe. Stop the running service before using the same GPU for another example.",
    videoSetup: `For <a href="${VIDEO_GUIDE_URL}#setup">FastH3-Omni</a>, pass the complete directory containing <code>fastvideo_inference.json</code> and supply at least one image or video. Try the <code>mug.png</code> generated above. For <a href="${WAN_GUIDE_URL}#set-up-the-model">Wan-Animate-2</a>, place the four components under <code>/models</code> and select the preset. Supply a character image and a driving video. For custom layouts, use <code>--video-config FILE</code>.`,
    videoDoctorLabel: "FastH3 · Check the model, GPU and media tools",
    videoRunLabel: "FastH3 · Generate a 480p clip with audio from a PNG",
    videoServeLabel: "FastH3 · Start the video API server",
    wanDoctorLabel: "Wan-Animate-2 · Check the preset and four components",
    wanRunLabel: "Wan-Animate-2 · Animate a character from a driving video",
    wanServeLabel: "Wan-Animate-2 · Start the video API server",
    videoLimits: `Submit jobs to <code>POST /v1/videos</code>. To download a retained MP4 after a restart, use the same account, model path, preset and <a href="${VIDEO_GUIDE_URL}#results-directory">results directory</a>, then request <code>GET /v1/videos/{id}/content</code> with the original job ID. Use <code>--video-output-dir</code> to change the storage location.`,
    perfTitle: "Performance",
    perfLead: "Paired same-GPU measurements on RTX 5090 using identical source weights and pinned workloads. Both wins and gaps (such as Qwen3-30B GPTQ and GPT-OSS C16 vs vLLM) are reported below.",
    chartTextTitle: "Text Serving · Output tok/s (higher ↑)",
    chartVideoTitle: "FastH3 Video DiT · 480p 5s (vs FastVideo)",
    legendFerrum: "Ferrum",
    legendBase: "Baseline",
    videoBarC1: "C1 Median Latency (lower ↓)",
    videoBarC2: "C2 Continuous Batching (higher ↑)",
    chartCalloutTitle: "Native Image Serving & Multi-Reference Editing",
    chartCalloutLine1: "P-H3-Image (2720×1536, C8): 4.03–4.05 images/min · 8/8 ≤ 120 s",
    chartCalloutLine2: "Qwen-Image-2.1-Turbo: up to 10 refs on CUDA FP8 & 16 GiB M4 Metal",
    textTableCaption: "Text · Qwen3.5-4B Q4_K_M vs llama.cpp b12069",
    textTableSub: "RTX 5090 · v0.19.1 candidate · 64 req × 2 repeats · capacity 32 · both pass P99 limits (TTFT ≤500 ms, TPOT ≤50 ms, ITL ≤100 ms)",
    textTableHeaders: ["C", "TTFT P50 (F / ref)", "TTFT P99 (F / ref)", "Output tok/s (F / ref)", "Speedup"],
    videoTableCaption: "Video · FastH3-Omni NVFP4 vs FastVideo",
    videoTableSub: "RTX 5090 · 480p 5 s (124 frames, 24 fps, 36L decoder + audio) · 29 GiB cap · 3 paired repeats (24/24 valid; all Ferrum cells ≤120 s)",
    videoTableHeaders: ["Measurement", "Ferrum (3-run range)", "FastVideo (3-run range)", "Paired ratio (95% CI)"],
    videoRows: [
      ["C1 median latency", "55.02–55.88 s", "80.39–83.18 s", "0.677× [0.651, 0.703] (-32.3%)"],
      ["C2 throughput (continuous batching)", "1.043–1.050 clips/min", "0.714–0.740 clips/min", "1.437× [1.367, 1.511] (+43.7%)"],
    ],
    imageTableCaption: "Image · P-H3-Image 2720×1536 Editing",
    imageTableSub: "RTX 5090 · W4A8 text/DiT, INT8 VAE, F16 prompt expansion · 8 steps · capacity 8 · 2 runs (8/8 ≤120 s)",
    imageTableHeaders: ["Workload", "End-to-end time (2 runs)", "Throughput", "Latency P50 / P99"],
    ph3Rows: [
      ["C1 (1 reference)", "26.94 / 23.65 s", "—", "26.94 / 23.65 s"],
      ["C8 (8 distinct references)", "119.13 / 118.40 s", "4.03 / 4.05 images/min", "87.24 / 118.76 s; 86.38 / 118.08 s"],
    ],
    evidenceLinks: `Full paired reports: <a href="${REPOSITORY}/pull/514">Qwen3.5-4B Q6 (#514)</a> · <a href="${REPOSITORY}/blob/main/docs/goal-fast-h3-video-5090.zh.md#9-%E5%BD%93%E5%89%8D%E8%BF%9B%E5%BA%A6%E4%B8%8E%E4%B8%8B%E4%B8%80%E6%AD%A5">FastH3 video</a> · <a href="${REPOSITORY}/blob/main/docs/performance-rtx5090-p-h3-20261111.md">P-H3 image</a> · <a href="${REPOSITORY}/blob/main/docs/performance-rtx5090-popular-models-20261101.md">4B/9B/30B/35B</a> · <a href="${REPOSITORY}/blob/main/docs/performance-rtx5090-gpt-oss-20261102.md">GPT-OSS</a>.`,
    fullMatrixSummary: "Full RTX 5090 model matrix (9 weights) & GPT-OSS latency / VRAM details",
    fullMatrixHeaders: ["Model / weights", "Version", "Ref", "C8 tok/s (F / ref)", "C16 tok/s (F / ref)", "SLO: C8 / C16"],
    fullMatrixNote: "P99 limits for 4B/9B/30B/35B/GPT-OSS: TTFT 2000 ms, TPOT 50 ms, visible SSE ITL 100 ms. Ferrum uses F16 activations/KV on BF16-source and 35B runs while vLLM uses BF16. Qwen3-30B GPTQ remains behind vLLM; small pooled leads on 9B BF16 and 35B reverse across repeats.",
    gptOssCaption: "GPT-OSS-20B MXFP4 · v0.18.4 R11 vs vLLM 0.31.0 (ms, P50 / P99)",
    gptOssHeaders: ["C", "Engine", "tok/s", "TTFT", "TPOT", "SSE ITL"],
    gptOssNote: "Whole-sweep peak VRAM / process RSS: Ferrum 15.98–16.17 / 1.18–1.19 GiB; vLLM 29.94 / 3.15 GiB (vLLM preallocates KV and reports EngineCore RSS only). C16 TTFT remains higher than vLLM.",
    methodologySummary: "SLO optimization objective & sampling methodology",
    goal: "Objective: maximize valid output throughput subject to TTFT, TPOT, and ITL quantile SLOs.",
    goalContext: "Fix hardware, model, and output policy; optimize execution policy π ∈ Π under predeclared percentile limits and minimum completion rate ρ.",
    goalMathLabel: "Maximize valid output tokens from requests completed within fixed window T, divided by T, over eligible execution policies pi; require each latency percentile limit and completion fraction at least rho.",
    goalDefinitions: [
      "W fixes requests and arrival schedule; T > 0 fixes the measurement window and cutoff. N_out counts only valid output tokens from requests completed by cutoff.",
      'L_k is the latency distribution, Q_p_k its quantile, and S_k its SLO cap. TTFT includes queueing; missing samples never pass. <a href="https://github.com/sizzlecar/ferrum-infer-rs/blob/main/docs/performance-rtx5090-gpt-oss-20261102.md">Sampling rules</a>.',
      "C is the completion fraction of W; rejected, failed, timed-out, and unfinished requests remain in the denominator. Small engineering samples do not certify long-horizon production tail SLOs.",
    ],
    historicalSummary: "Historical v0.15.0 Qwen-Image vs vLLM-Omni comparison",
    imagePerformanceLead: "v0.15.0 candidate · RTX 5090 · 8 steps · FP8 text/DiT, BF16 VAE · 640 measured requests, zero errors (mean images/s).",
    imageTasks: { generation: "generation", editing: "editing" },
    workloadLabel: "Workload",
    ratio: "Ferrum / ref",
    imagePerformanceNote: `Both engines met P99 limits (20 / 5 / 30 / 30 s). *2048² editing is within noise (95% CI 0.9976–1.0077). <a href="${IMAGE_PERFORMANCE_URL}">Details</a>.`,
    supportTitle: "Supported scope",
    supportRows: [
      ["Text architectures", "Llama, Mistral, Qwen2, Qwen3 dense/MoE, Qwen3.5 hybrid dense/MoE, Gemma 3 text."],
      ["Weight formats", "GGUF (Q4_K / Q5_K / Q6_K / Q8_0) and SafeTensors."],
      ["CUDA quantization", "Selected paths: GPTQ INT4, compressed-tensors INT4, block-FP8; Gemma 4 CT W4A16; GPT-OSS MXFP4."],
      ["PQ2_0", "Complete-model validation on Metal; CUDA operator coverage only."],
      ["Images", "Qwen-Image-2.1-Turbo (CUDA & Metal, up to 10 refs); P-H3-Image (Linux CUDA SM89/SM120, up to 8 refs)."],
      ["Video", "FastH3-Omni-NVFP4-QAD and Wan-Animate-2 on Linux CUDA RTX 5090 (MP4)."],
    ],
    supportNote: 'Support depends on architecture, format, and backend; text support does not imply vision support, and CPU is a compatibility backend. Embedding, ASR, TTS, and legacy APIs were retired in v0.14.0. <a href="https://github.com/sizzlecar/ferrum-infer-rs/blob/main/docs/release-regression-catalog.md">Validation catalog</a>.',
    projectTitle: "Engineering & transparency",
    projectBody: "Ferrum is built with heavy AI-assisted development, enforced by 8,600+ Rust tests, byte-level and ULP numerical checks, paired same-hardware benchmarks, and production fallback image-serving traffic on NVIDIA L20. Internal Rust APIs are still evolving; bug reports with hardware details and reproducible workloads are welcome.",
    attribution: 'Thanks to <a href="https://github.com/vllm-project/vllm">vLLM</a> and <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a> for reference implementations and inspiration. Component licenses and notices are preserved.',
    docsLabel: "Read the README",
    releaseLabel: `v${RELEASE_VERSION} release`,
    footer: "Ferrum · MIT licensed",
  },
  zh: {
    lang: "zh-CN",
    path: "/zh/",
    alternatePath: "/",
    alternateLabel: "English",
    title: "Ferrum — 单 Rust 二进制完成文本、图像与视频推理",
    description: "一个 Rust 二进制完成文本推理、图像生成与编辑、FastH3 音视频生成和 Wan-Animate-2 角色动画，无 Python 运行时依赖，支持 Metal、CUDA（SM89/SM120）与 CPU。",
    nav: [
      ["安装", "#quick-start"],
      ["图像", "#images"],
      ["视频", "#video"],
      ["性能", "#performance"],
      ["支持范围", "#support"],
      ["项目", "#project"],
    ],
    eyebrow: `v${RELEASE_VERSION} · MIT · 单 Rust 二进制`,
    h1: "文本、图像与视频，<br>一个 Rust 二进制。",
    lead: "无 Python 运行时依赖的高并发 LLM、多参考图编辑与音视频 DiT 推理引擎。支持 Apple Silicon（Metal）、NVIDIA CUDA（SM89/SM120）和 CPU，提供 OpenAI 兼容 API、连续批处理与内置 <code>/playground</code> 页面；目前已在 NVIDIA L20 承担线上兜底生图流量。",
    heroMetrics: [
      { value: "1.85×", cls: "accent", label: "Qwen3.5-4B 对比 llama.cpp", sub: "1,525 tok/s · RTX 5090 C16" },
      { value: "108.8%", cls: "accent", label: "GPT-OSS-20B 对比 vLLM", sub: "892 tok/s · RTX 5090 C8" },
      { value: "+43.7%", cls: "ok", label: "FastH3 视频对比 FastVideo", sub: "C1 延迟 -32.3% · NVFP4" },
      { value: "0", cls: "", label: "Python 运行时依赖", sub: "CUDA · Metal · CPU" },
    ],
    primary: `安装 ${RELEASE_VERSION}`,
    perfCta: "性能实测",
    secondary: "查看 GitHub",
    quickTitle: "安装与使用",
    quickLead: "单个自带 SHA-256 校验的可执行文件；纯文本场景不需要 cuDNN 或 FFmpeg。",
    installTitle: "安装命令",
    copyLabel: "复制",
    copiedLabel: "已复制",
    copyFailedLabel: "浏览器未允许复制，请选中命令后手动复制。",
    installNote: "安装器校验发布包哈希并配置 PATH。macOS/Linux 安装后打开新终端，PowerShell 当前会话即可使用；再次执行即可升级。",
    runtimeNote: 'macOS 自动选择 Metal；Linux/WSL 按显卡架构选择 SM89（CUDA 12.4）或 SM120（CUDA 12.8）；Windows 面向 SM89 并内置 CUDA/VC 运行库。不支持或混合架构时自动回退 CPU。<a href="https://github.com/sizzlecar/ferrum-infer-rs/blob/main/docs/release-regression.md#prepare-the-candidate">运行环境要求</a>。',
    runLabel: "终端对话",
    serveLabel: "OpenAI 兼容 HTTP 服务",
    runNote: "首次运行自动下载权重；去掉 <code>--disable-thinking</code> 即可恢复模型模板默认的思考行为。",
    apiNote: 'API 地址：<code>http://127.0.0.1:8000/v1</code>，模型名 <code>ferrum</code>。支持 Chat Completions、无状态 Responses、SSE 流式输出、工具调用和严格 JSON Schema；可选通过 <code>--api-key</code>、<code>FERRUM_API_KEY</code> 或 <code>[server] api_key</code> 开启 Bearer 鉴权。<a href="https://github.com/sizzlecar/ferrum-infer-rs/blob/main/docs/openai-api-compatibility.md">API 兼容说明</a> · <a href="https://github.com/sizzlecar/ferrum-infer-rs/blob/main/docs/agent-serving.md">Agent 服务</a>。',
    defaultsNote: '执行策略与容量默认按硬件内存自动适配，显式参数优先。兼容的 Qwen3.5 GGUF CUDA 路径自动启用 Q6 prefill 加速。<a href="https://github.com/sizzlecar/ferrum-infer-rs/blob/main/docs/numerical-execution.zh.md">数值执行策略</a> · <a href="https://github.com/sizzlecar/ferrum-infer-rs/blob/main/docs/cache-product.md">缓存说明</a>。',
    imageTitle: "图像生成与多图编辑",
    productEdits: `用 <code>ferrum bench-images</code> <a href="${REPOSITORY}/blob/v${RELEASE_VERSION}/docs/p-h3-product-edits.zh.md">给一张商品照换 100 个场景</a>。对比响应时间，检查商品细节是否保留，再交换两张参考图的顺序，观察编辑结果的变化。`,
    imageLead: '原生支持 <a href="https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo">Qwen-Image-2.1-Turbo</a>（Linux CUDA 与 Apple Silicon Metal，最多 10 张有序 PNG 参考图）及 <strong>P-H3-Image</strong>（Linux CUDA SM89/SM120，最多 8 张参考图与连续批处理）。启动图像服务后可直接访问内置 <code>/playground</code> 页面。',
    ph3Setup: `在 RTX 5090 上安装 CUDA 12.8 和 CUDA 12 版 cuDNN 9.20。将 <code>modular_model_index.json</code> 和提示词扩写模型保留在 <code>/models/P-H3-Image</code> 中，将 Comfy 的 W4A8 文本编码器、DiT 和 INT8 VAE 放在同级目录 <code>/models/P-H3-Image-Comfy</code>。按<a href="${IMAGE_GUIDE_URL}#p-h3-setup">标准布局</a>放好后，直接传入模型目录即可。要自定义权重路径或 SM89 显存预算，可用 <a href="${REPOSITORY}/blob/v${RELEASE_VERSION}/crates/ferrum-cli/examples/config/p-h3-image-cuda.json">--image-config</a> 指定配置。`,
    ph3DoctorLabel: "P-H3 · 检查模型和 GPU",
    ph3RunLabel: "P-H3 · 生成一张黄色马克杯图片",
    ph3EditLabel: "P-H3 · 把杯子改成蓝色",
    ph3ServeLabel: "P-H3 · 启动图像 API 服务",
    imageMetalNote: `Metal 支持 Qwen-Image-2.1-Turbo（Q4_K_M GGUF DiT + FP8 文本编码器 + BF16 视觉/VAE），已在 16 GiB M4 Mac mini 上验证 1024×1024 生图与编辑。<a href="${IMAGE_GUIDE_URL}#metal">Metal 配置与命令</a>。`,
    imageRunLabel: "Qwen-Image CUDA：文生图（FP8）",
    imageEditLabel: "Qwen-Image CUDA：编辑参考 PNG",
    imageServeLabel: "Qwen-Image CUDA：图像 API 服务",
    imageApi: 'HTTP 接口：<code>POST /v1/images/generations</code>（JSON）与 <code>POST /v1/images/edits</code>（multipart 重复 <code>image[]</code> 有序参考图）。返回 <code>b64_json</code> PNG，不支持 mask；P-H3 暂不支持 Metal。',
    videoTitle: "在 RTX 5090 上生成视频",
    videoLead: "使用 Linux SM120 构建，安装 CUDA 12.8、CUDA 12 版 cuDNN 9，以及支持 libx264 和 AAC 的 FFmpeg。输入视频还需要 ffprobe。在同一张卡上尝试其他示例前，先停止正在运行的服务。",
    videoSetup: `运行 <a href="${VIDEO_GUIDE_URL}#setup">FastH3-Omni</a> 时，传入包含 <code>fastvideo_inference.json</code> 的完整模型目录，并提供至少一张图片或一段视频。可以用上面生成的 <code>mug.png</code>。使用 <a href="${WAN_GUIDE_URL}#set-up-the-model">Wan-Animate-2</a> 时，把四个组件放在 <code>/models</code> 下，选择预设后传入角色图和驱动视频。要自定义目录布局，可用 <code>--video-config FILE</code>。`,
    videoDoctorLabel: "FastH3 · 检查模型、GPU 和音视频工具",
    videoRunLabel: "FastH3 · 用 PNG 生成带音频的 480p 视频",
    videoServeLabel: "FastH3 · 启动视频 API 服务",
    wanDoctorLabel: "Wan-Animate-2 · 检查预设和四个组件",
    wanRunLabel: "Wan-Animate-2 · 用视频驱动角色动作",
    wanServeLabel: "Wan-Animate-2 · 启动视频 API 服务",
    videoLimits: `通过 <code>POST /v1/videos</code> 提交异步任务。用同一账户、模型路径、预设和<a href="${VIDEO_GUIDE_URL}#results-directory">结果目录</a>重启服务后，可用原任务 ID 从 <code>GET /v1/videos/{id}/content</code> 下载保留期内的 MP4。可用 <code>--video-output-dir</code> 更改存储位置。`,
    perfTitle: "性能实测",
    perfLead: "以下均在同一张 RTX 5090、相同源权重和固定工作负载下完成同机配对测量；领先项与落后项（如 Qwen3-30B GPTQ、GPT-OSS C16 对比 vLLM）均如实保留。",
    chartTextTitle: "文本服务 · 输出吞吐 tok/s（越高越好 ↑）",
    chartVideoTitle: "FastH3 视频 DiT · 480p 5 秒（对比 FastVideo）",
    legendFerrum: "Ferrum",
    legendBase: "对照组",
    videoBarC1: "C1 中位耗时（越低越好 ↓）",
    videoBarC2: "C2 连续批处理吞吐（越高越好 ↑）",
    chartCalloutTitle: "原生图像服务与多参考图编辑",
    chartCalloutLine1: "P-H3-Image（2720×1536，C8）：4.03–4.05 张/分钟 · 8/8 ≤ 120 秒",
    chartCalloutLine2: "Qwen-Image-2.1-Turbo：CUDA FP8 最多 10 参考图 & 16 GiB M4 Metal",
    textTableCaption: "文本 · Qwen3.5-4B Q4_K_M 对比 llama.cpp b12069",
    textTableSub: "RTX 5090 · v0.19.1 候选版 · 每格 64 请求 × 2 轮 · 容量 32 · 双方均过 P99 门限（TTFT ≤500 ms / TPOT ≤50 ms / ITL ≤100 ms）",
    textTableHeaders: ["并发", "TTFT P50（F / 对照）", "TTFT P99（F / 对照）", "吞吐 tok/s（F / 对照）", "倍率"],
    videoTableCaption: "视频 · FastH3-Omni NVFP4 对比 FastVideo",
    videoTableSub: "RTX 5090 · 480p 5 秒（124 帧、24 fps、36 层解码器 + 音频）· 29 GiB 预算 · 3 轮配对（24/24 有效，Ferrum 全部 ≤120 秒）",
    videoTableHeaders: ["指标", "Ferrum（三轮范围）", "FastVideo（三轮范围）", "配对比值（95% 置信区间）"],
    videoRows: [
      ["C1 中位耗时", "55.02–55.88 秒", "80.39–83.18 秒", "0.677× [0.651, 0.703] (-32.3%)"],
      ["C2 吞吐（连续批处理）", "1.043–1.050 视频/分钟", "0.714–0.740 视频/分钟", "1.437× [1.367, 1.511] (+43.7%)"],
    ],
    imageTableCaption: "图像 · P-H3-Image 2720×1536 编辑",
    imageTableSub: "RTX 5090 · W4A8 文本/DiT、INT8 VAE、F16 提示词扩写 · 8 步 · 容量 8 · 两轮（8/8 ≤120 秒）",
    imageTableHeaders: ["负载", "两轮端到端耗时", "吞吐", "延迟 P50 / P99"],
    ph3Rows: [
      ["C1（单参考图）", "26.94 / 23.65 秒", "—", "26.94 / 23.65 秒"],
      ["C8（8 个不同参考图任务）", "119.13 / 118.40 秒", "4.03 / 4.05 张/分钟", "87.24 / 118.76 秒；86.38 / 118.08 秒"],
    ],
    evidenceLinks: `完整原始证据：<a href="${REPOSITORY}/pull/514">Qwen3.5-4B Q6 (#514)</a> · <a href="${REPOSITORY}/blob/main/docs/goal-fast-h3-video-5090.zh.md#9-%E5%BD%93%E5%89%8D%E8%BF%9B%E5%BA%A6%E4%B8%8E%E4%B8%8B%E4%B8%80%E6%AD%A5">FastH3 视频</a> · <a href="${REPOSITORY}/blob/main/docs/performance-rtx5090-p-h3-20261111.md">P-H3 图像</a> · <a href="${REPOSITORY}/blob/main/docs/performance-rtx5090-popular-models-20261101.zh.md">4B/9B/30B/35B</a> · <a href="${REPOSITORY}/blob/main/docs/performance-rtx5090-gpt-oss-20261102.zh.md">GPT-OSS</a>。`,
    fullMatrixSummary: "完整 RTX 5090 九模型对照表与 GPT-OSS 延迟 / 显存明细",
    fullMatrixHeaders: ["模型 / 源权重", "版本", "对照", "C8 tok/s（F / 对照）", "C16 tok/s（F / 对照）", "SLO：C8 / C16"],
    fullMatrixNote: "4B/9B/30B/35B/GPT-OSS 的 P99 门限为 TTFT 2000 ms、TPOT 50 ms、可见 SSE ITL 100 ms。BF16 源权重与 35B 中 Ferrum 使用 F16 激活/KV，vLLM 使用 BF16。Qwen3-30B GPTQ 仍落后于 vLLM；9B BF16 和 35B 的小幅领先在轮次间会反转。",
    gptOssCaption: "GPT-OSS-20B MXFP4 · v0.18.4 R11 对比 vLLM 0.31.0（ms，P50 / P99）",
    gptOssHeaders: ["并发", "引擎", "tok/s", "TTFT", "TPOT", "SSE ITL"],
    gptOssNote: "整轮峰值显存 / 进程 RSS：Ferrum 15.98–16.17 / 1.18–1.19 GiB，vLLM 29.94 / 3.15 GiB（vLLM 预分配 KV 且仅统计 EngineCore RSS）。C16 首字延迟仍高于 vLLM。",
    methodologySummary: "SLO 优化目标与采样评测口径",
    goal: "目标：在满足 TTFT、TPOT、ITL 分位 SLO 约束下，最大化有效输出吞吐。",
    goalContext: "固定硬件、模型与输出策略，在预先声明的分位上限与最低完成率 ρ 约束下优化执行策略 π ∈ Π。",
    goalMathLabel: "在可用执行策略π中，最大化固定窗口T内成功完成请求的有效输出token数除以T，并满足各延迟分位上限及最低完成比例ρ。",
    goalDefinitions: [
      "W 固定请求集与到达时序；T > 0 为固定测量窗口。N_out 仅计截止前成功完成请求的有效输出 token。",
      'L_k 为延迟分布，Q_p_k 为分位数，S_k 为上限；TTFT 包含排队，缺失样本不算达标。<a href="https://github.com/sizzlecar/ferrum-infer-rs/blob/main/docs/performance-rtx5090-gpt-oss-20261102.zh.md">采样口径</a>。',
      "C 为截止前完成比例，拒绝、失败、超时和未完成请求均保留在分母中。小样本工程实测不代表长期生产尾延迟承诺。",
    ],
    historicalSummary: "历史 v0.15.0 Qwen-Image 对比 vLLM-Omni",
    imagePerformanceLead: "v0.15.0 候选 · RTX 5090 · 8 步 · FP8 文本/DiT、BF16 VAE · 640 正式请求零错误（均值张/秒）。",
    imageTasks: { generation: "生成", editing: "编辑" },
    workloadLabel: "任务",
    ratio: "Ferrum / 对照",
    imagePerformanceNote: `双方均满足对应 P99 上限（20 / 5 / 30 / 30 秒）。*2048² 编辑在误差范围内（95% 区间 0.9976–1.0077）。<a href="${IMAGE_PERFORMANCE_URL}">详细数据</a>。`,
    supportTitle: "支持范围",
    supportRows: [
      ["文本架构", "Llama、Mistral、Qwen2、Qwen3 dense/MoE、Qwen3.5 hybrid dense/MoE、Gemma 3 文本。"],
      ["权重格式", "GGUF（Q4_K / Q5_K / Q6_K / Q8_0）与 SafeTensors。"],
      ["CUDA 量化", "部分路径支持 GPTQ INT4、compressed-tensors INT4、block-FP8；Gemma 4 CT W4A16；GPT-OSS MXFP4。"],
      ["PQ2_0", "Metal 已验证完整模型；CUDA 仅有算子覆盖。"],
      ["图像", "Qwen-Image-2.1-Turbo（CUDA 与 Metal，最多 10 参考图）；P-H3-Image（Linux CUDA SM89/SM120，最多 8 参考图）。"],
      ["视频", "FastH3-Omni-NVFP4-QAD 和 Wan-Animate-2（Linux CUDA RTX 5090，MP4）。"],
    ],
    supportNote: '支持范围取决于架构、格式与后端组合；文本支持不代表视觉支持，CPU 为兼容后端。Embedding、ASR、TTS 与旧 API 已于 v0.14.0 退役。<a href="https://github.com/sizzlecar/ferrum-infer-rs/blob/main/docs/release-regression-catalog.md">发布回归目录</a>。',
    projectTitle: "工程实践与透明度",
    projectBody: "Ferrum 重度采用 AI 辅助开发，通过 8,600+ 项 Rust 测试、逐字节与 ULP 数值校验、同机配对基准以及 NVIDIA L20 线上兜底生图流量保障交付质量。内部 Rust API 仍在演进，欢迎附带硬件环境与可复现负载提交 Issue 或贡献代码。",
    attribution: '感谢 <a href="https://github.com/vllm-project/vllm">vLLM</a> 与 <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a> 的实现参考与启发，相关组件许可证随分发保留。',
    docsLabel: "阅读 README",
    releaseLabel: `v${RELEASE_VERSION} 发布说明`,
    footer: "Ferrum · MIT 开源",
  },
};

function escapeHtml(value) {
  return value.replace(/[&<>"']/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#039;",
  })[character]);
}

function render(page) {
  const canonical = `${SITE_ORIGIN}${page.path}`;
  const schema = JSON.stringify({
    "@context": "https://schema.org",
    "@type": "SoftwareApplication",
    name: "Ferrum",
    applicationCategory: "DeveloperApplication",
    operatingSystem: "macOS, Linux, Windows",
    softwareVersion: RELEASE_VERSION,
    description: page.description,
    url: canonical,
    codeRepository: REPOSITORY,
    downloadUrl: `${REPOSITORY}/releases`,
    license: `${REPOSITORY}/blob/main/LICENSE`,
    isAccessibleForFree: true,
  }).replace(/</g, "\\u003c");
  const nav = page.nav.map(([label, href]) => `<a href="${href}">${label}</a>`).join("");
  const metricsHtml = page.heroMetrics
    .map((m) => `<div class="metric-card"><div class="metric-value ${m.cls}">${m.value}</div><div class="metric-label">${m.label}</div><div class="metric-sub">${m.sub}</div></div>`)
    .join("");
  const support = page.supportRows.map(([title, body]) => `<div><dt>${title}</dt><dd>${body}</dd></div>`).join("");
  const codeBlock = (label, command, id) =>
    `<div class="code-shell"><div class="code-top"><span>${label}</span><button class="copy-button" type="button" data-copy="${id}" aria-label="${page.copyLabel}: ${label}" hidden>${page.copyLabel}</button></div><pre><code class="command" id="${id}">${escapeHtml(command)}</code></pre></div>`;
  const installCommands = [
    ["macOS Apple Silicon / Linux x86_64", "curl -fsSL https://ferrum.pandaailabs.com/install.sh | sh"],
    ["Windows x64 · PowerShell", "irm https://ferrum.pandaailabs.com/install.ps1 | iex"],
  ].map(([platform, command], index) => codeBlock(platform, command, `install-command-${index}`)).join("");
  const runCommands = [
    [page.runLabel, "ferrum run qwen3.5:4b-q4_k_m --disable-thinking"],
    [page.serveLabel, "ferrum serve --model qwen3.5:4b-q4_k_m --served-model-name ferrum --disable-thinking --port 8000"],
  ].map(([label, command], index) => codeBlock(label, command, `run-command-${index}`)).join("");
  const ph3Commands = [
    [page.ph3DoctorLabel, "ferrum doctor /models/P-H3-Image"],
    [page.ph3RunLabel, 'ferrum run /models/P-H3-Image --prompt "A yellow mug on a wooden table" --width 1024 --height 1024 --output mug.png'],
    [page.ph3EditLabel, 'ferrum run /models/P-H3-Image --image mug.png --prompt "Change the mug to blue" --width 1024 --height 1024 --output blue-mug.png'],
    [page.ph3ServeLabel, "ferrum serve /models/P-H3-Image --port 8000"],
  ].map(([label, command], index) => codeBlock(label, command, `ph3-command-${index}`)).join("");
  const imageCommands = [
    [page.imageRunLabel, 'ferrum run /path/to/Qwen-Image-2.1-Turbo --image-precision fp8_linear_experimental_v1 --prompt "A red fox in a snowy forest" --width 1024 --height 1024 --output fox.png'],
    [page.imageEditLabel, 'ferrum run /path/to/Qwen-Image-2.1-Turbo --image fox.png --image-precision fp8_linear_experimental_v1 --prompt "Make the fox blue" --width 1024 --height 1024 --output edited.png'],
    [page.imageServeLabel, "ferrum serve /path/to/Qwen-Image-2.1-Turbo --backend cuda --image-precision fp8_linear_experimental_v1 --served-model-name qwen-image --port 8000"],
  ].map(([label, command], index) => codeBlock(label, command, `image-command-${index}`)).join("");
  const videoCommands = [
    [page.videoDoctorLabel, "ferrum doctor /models/FastH3-Omni-NVFP4-QAD"],
    [page.videoRunLabel, 'ferrum run /models/FastH3-Omni-NVFP4-QAD --reference image=mug.png --prompt "The camera slowly approaches the mug in <Picture 1>." --width 832 --height 480 --num-frames 124 --fps 24 --seed 1101 --output clip.mp4'],
    [page.videoServeLabel, "ferrum serve /models/FastH3-Omni-NVFP4-QAD --port 8000"],
    [page.wanDoctorLabel, "ferrum doctor /models --video-preset wan-animate-2-rtx5090"],
    [page.wanRunLabel, 'ferrum run /models --video-preset wan-animate-2-rtx5090 --reference image=character.png --reference video=driving.mp4 --prompt "A dancer raises both hands." --width 480 --height 832 --num-frames 81 --fps 24 --output dance.mp4'],
    [page.wanServeLabel, "ferrum serve /models --video-preset wan-animate-2-rtx5090 --port 8000"],
  ].map(([label, command], index) => codeBlock(label, command, `video-command-${index}`)).join("");

  const textBarRows = pairedTextBars
    .map((item) => {
      const fPct = ((item.f / item.max) * 100).toFixed(1);
      const bPct = ((item.b / item.max) * 100).toFixed(1);
      return `<div class="bar-group"><div class="bar-group-label"><span>${item.label} (vs ${item.base})</span><span class="bar-delta">${item.delta}</span></div><div class="bar-row"><div class="bar-track"><div class="bar-fill f" style="width:${fPct}%"></div></div><span class="bar-val f">${item.fText}</span></div><div class="bar-row"><div class="bar-track"><div class="bar-fill b" style="width:${bPct}%"></div></div><span class="bar-val">${item.bText}</span></div></div>`;
    })
    .join("");

  const videoChartHtml = `
    <div class="bar-group">
      <div class="bar-group-label"><span>${page.videoBarC1}</span><span class="bar-delta">-32.3%</span></div>
      <div class="bar-row"><div class="bar-track"><div class="bar-fill f" style="width:61.6%"></div></div><span class="bar-val f">55.4 s</span></div>
      <div class="bar-row"><div class="bar-track"><div class="bar-fill b" style="width:91.0%"></div></div><span class="bar-val">81.9 s</span></div>
    </div>
    <div class="bar-group">
      <div class="bar-group-label"><span>${page.videoBarC2}</span><span class="bar-delta">+43.7%</span></div>
      <div class="bar-row"><div class="bar-track"><div class="bar-fill f" style="width:87.3%"></div></div><span class="bar-val f">1.05 /min</span></div>
      <div class="bar-row"><div class="bar-track"><div class="bar-fill b" style="width:60.8%"></div></div><span class="bar-val">0.73 /min</span></div>
    </div>
    <div class="chart-callout">
      <strong>${page.chartCalloutTitle}</strong>
      <div>• ${page.chartCalloutLine1}</div>
      <div>• ${page.chartCalloutLine2}</div>
    </div>`;

  const renderTable = (caption, sub, headers, rows, highlightLast = false) =>
    `<div class="table-wrap"><table><caption>${caption}<span>${sub}</span></caption><thead><tr>${headers.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${rows
      .map(
        (r) =>
          `<tr><th scope="row">${r[0]}</th>${r
            .slice(1)
            .map((cell, idx) => `<td${highlightLast && idx === r.length - 2 ? ' class="pos"' : ""}>${cell}</td>`)
            .join("")}</tr>`,
      )
      .join("")}</tbody></table></div>`;

  const textTable = renderTable(page.textTableCaption, page.textTableSub, page.textTableHeaders, qwen4bQ6Table, true);
  const videoTable = renderTable(page.videoTableCaption, page.videoTableSub, page.videoTableHeaders, page.videoRows, true);
  const ph3Table = renderTable(page.imageTableCaption, page.imageTableSub, page.imageTableHeaders, page.ph3Rows, false);
  const fullMatrixTable = renderTable("RTX 5090 · 9-Weight Matrix", "ShareGPT C8 / C16", page.fullMatrixHeaders, earlierMatrix, false);
  const gptOssTable = renderTable(page.gptOssCaption, "32 req × 2 fresh processes · natural EOS ≤512 tokens", page.gptOssHeaders, gptOssDetails, false);
  const histImageTable = `<div class="table-wrap"><table><caption>Qwen-Image-2.1-Turbo<span>images/s</span></caption><thead><tr><th scope="col">${page.workloadLabel}</th><th scope="col">C</th><th scope="col">Ferrum</th><th scope="col">vLLM-Omni</th><th scope="col">${page.ratio}</th></tr></thead><tbody>${imageThroughput.map(([task, size, c, ferrum, omni, ratio]) => `<tr><th scope="row">${size} ${page.imageTasks[task]}</th><td>${c}</td><td>${ferrum}</td><td>${omni}</td><td class="pos">${ratio}</td></tr>`).join("")}</tbody></table></div>`;

  return `<!doctype html>
<html lang="${page.lang}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>${page.title}</title>
  <meta name="description" content="${escapeHtml(page.description)}">
  <meta name="robots" content="index,follow,max-image-preview:large">
  <link rel="canonical" href="${canonical}">
  <link rel="alternate" hreflang="en" href="${SITE_ORIGIN}/">
  <link rel="alternate" hreflang="zh-CN" href="${SITE_ORIGIN}/zh/">
  <link rel="alternate" hreflang="x-default" href="${SITE_ORIGIN}/">
  <link rel="icon" href="/favicon.svg" type="image/svg+xml">
  <meta property="og:type" content="website">
  <meta property="og:site_name" content="Ferrum">
  <meta property="og:title" content="${page.title}">
  <meta property="og:description" content="${escapeHtml(page.description)}">
  <meta property="og:url" content="${canonical}">
  <meta name="twitter:card" content="summary">
  <meta name="twitter:title" content="${page.title}">
  <meta name="twitter:description" content="${escapeHtml(page.description)}">
  <script type="application/ld+json">${schema}</script>
  <style>${css}</style>
</head>
<body>
  <nav aria-label="${page.lang === "en" ? "Primary navigation" : "主导航"}"><div class="wrap nav-inner">
    <a class="brand" href="${page.path}">${mark}<span>FERRUM</span></a>
    <div class="nav-links">${nav}<a class="lang" href="${page.alternatePath}" hreflang="${page.lang === "en" ? "zh-CN" : "en"}">${page.alternateLabel}</a></div>
  </div></nav>
  <main>
    <header><div class="wrap">
      <a class="eyebrow" href="${RELEASE_URL}">${page.eyebrow}</a>
      <h1>${page.h1}</h1>
      <p class="hero-copy">${page.lead}</p>
      <div class="hero-metrics">${metricsHtml}</div>
      <div class="actions">
        <a class="button primary" href="#quick-start">${page.primary}</a>
        <a class="button" href="#performance">${page.perfCta}</a>
        <a class="button" href="${REPOSITORY}">${page.secondary}</a>
      </div>
    </div></header>

    <section id="quick-start"><div class="wrap">
      <div class="section-head"><h2>${page.quickTitle}</h2><p>${page.quickLead}</p></div>
      <div class="install-commands" aria-label="${page.installTitle}">${installCommands}</div>
      <p class="muted">${page.installNote}</p>
      <p class="muted">${page.runtimeNote}</p>
      <div class="install-commands">${runCommands}</div>
      <p class="copy-status" role="status" aria-live="polite"></p>
      <p class="muted">${page.runNote}</p>
      <p>${page.apiNote}</p>
      <p class="note">${page.defaultsNote}</p>
    </div></section>

    <section id="images"><div class="wrap">
      <div class="section-head"><h2>${page.imageTitle}</h2><p>${page.imageLead}</p></div>
      <p>${page.ph3Setup}</p>
      <div class="install-commands">${ph3Commands}</div>
      <p class="note">${page.productEdits}</p>
      <p class="note">${page.imageMetalNote}</p>
      <div class="install-commands">${imageCommands}</div>
      <p class="copy-status" role="status" aria-live="polite"></p>
      <p>${page.imageApi}</p>
    </div></section>

    <section id="video"><div class="wrap">
      <div class="section-head"><h2>${page.videoTitle}</h2><p>${page.videoLead}</p></div>
      <p>${page.videoSetup}</p>
      <div class="install-commands">${videoCommands}</div>
      <p class="copy-status" role="status" aria-live="polite"></p>
      <p class="note">${page.videoLimits}</p>
    </div></section>

    <section id="performance"><div class="wrap">
      <div class="section-head"><h2>${page.perfTitle}</h2><p>${page.perfLead}</p></div>
      <div class="chart-grid">
        <div class="chart-card">
          <div class="chart-card-head">
            <h3 class="chart-card-title">${page.chartTextTitle}</h3>
            <div class="chart-legend"><span><i class="legend-dot f"></i>${page.legendFerrum}</span><span><i class="legend-dot b"></i>${page.legendBase}</span></div>
          </div>
          ${textBarRows}
        </div>
        <div class="chart-card">
          <div class="chart-card-head">
            <h3 class="chart-card-title">${page.chartVideoTitle}</h3>
            <div class="chart-legend"><span><i class="legend-dot f"></i>${page.legendFerrum}</span><span><i class="legend-dot b"></i>FastVideo</span></div>
          </div>
          ${videoChartHtml}
        </div>
      </div>
      ${textTable}
      ${videoTable}
      ${ph3Table}
      <p class="muted">${page.evidenceLinks}</p>

      <details>
        <summary>${page.fullMatrixSummary}</summary>
        ${fullMatrixTable}
        <p class="muted">${page.fullMatrixNote}</p>
        ${gptOssTable}
        <p class="muted">${page.gptOssNote}</p>
      </details>

      <details>
        <summary>${page.methodologySummary}</summary>
        <div class="objective">
          <p><strong>${page.goal}</strong></p>
          <p class="muted">${page.goalContext}</p>
          <math display="block" aria-label="${escapeHtml(page.goalMathLabel)}">
            <mtable columnalign="center" rowspacing="0.5em">
              <mtr><mtd><mrow><munder><mo>max</mo><mrow><mi>π</mi><mo>∈</mo><mi>Π</mi></mrow></munder><mspace width="0.4em"/><mfrac><mrow><msub><mi>N</mi><mtext>out</mtext></msub><mo>(</mo><mi>π</mi><mo>;</mo><mi>W</mi><mo>,</mo><mi>T</mi><mo>)</mo></mrow><mi>T</mi></mfrac></mrow></mtd></mtr>
              <mtr><mtd><mtext>s.t.</mtext></mtd></mtr>
              <mtr><mtd><mrow><msub><mi>Q</mi><msub><mi>p</mi><mi>k</mi></msub></msub><mo>(</mo><msub><mi>L</mi><mi>k</mi></msub><mo>(</mo><mi>π</mi><mo>;</mo><mi>W</mi><mo>,</mo><mi>T</mi><mo>)</mo><mo>)</mo><mo>≤</mo><msub><mi>S</mi><mi>k</mi></msub></mrow></mtd></mtr>
              <mtr><mtd><mrow><mo>∀</mo><mi>k</mi><mo>∈</mo><mo>{</mo><mtext>TTFT</mtext><mo>,</mo><mtext>TPOT</mtext><mo>,</mo><mtext>ITL</mtext><mo>}</mo></mrow></mtd></mtr>
              <mtr><mtd><mrow><mi>C</mi><mo>(</mo><mi>π</mi><mo>;</mo><mi>W</mi><mo>,</mo><mi>T</mi><mo>)</mo><mo>≥</mo><mi>ρ</mi></mrow></mtd></mtr>
            </mtable>
          </math>
          <ul class="objective-definitions">${page.goalDefinitions.map((definition) => `<li>${definition}</li>`).join("")}</ul>
        </div>
      </details>

      <details>
        <summary>${page.historicalSummary}</summary>
        <p class="muted">${page.imagePerformanceLead}</p>
        ${histImageTable}
        <p class="note">${page.imagePerformanceNote}</p>
      </details>
    </div></section>

    <section id="support"><div class="wrap">
      <div class="section-head"><h2>${page.supportTitle}</h2></div>
      <dl class="support-list">${support}</dl>
      <p class="muted">${page.supportNote}</p>
    </div></section>

    <section id="project"><div class="wrap">
      <div class="section-head"><h2>${page.projectTitle}</h2></div>
      <p>${page.projectBody}</p>
      <p class="muted">${page.attribution}</p>
      <div class="actions"><a class="button" href="${REPOSITORY}${page.lang === "en" ? "#readme" : "/blob/main/README_zh.md"}">${page.docsLabel}</a><a class="button" href="${RELEASE_URL}">${page.releaseLabel}</a></div>
    </div></section>
  </main>
  <footer><div class="wrap footer-inner"><span>${page.footer}</span><span><a href="${REPOSITORY}">GitHub</a> · <a href="${REPOSITORY}/blob/main/LICENSE">MIT License</a></span></div></footer>
  <script>
    document.querySelectorAll('[data-copy]').forEach((button) => {
      button.hidden = false;
      button.addEventListener('click', async () => {
        const status = button.closest('section')?.querySelector('.copy-status');
        const command = document.getElementById(button.dataset.copy).textContent;
        let copied = false;
        try {
          await navigator.clipboard.writeText(command);
          copied = true;
        } catch {
          const field = document.createElement('textarea');
          field.value = command;
          field.style.position = 'fixed';
          field.style.opacity = '0';
          field.setAttribute('readonly', '');
          document.body.appendChild(field);
          field.select();
          try { copied = document.execCommand('copy'); } catch {}
          field.remove();
          button.focus({ preventScroll: true });
        }
        if (status) status.textContent = copied ? ${JSON.stringify(page.copiedLabel)} : ${JSON.stringify(page.copyFailedLabel)};
        button.textContent = copied ? ${JSON.stringify(page.copiedLabel)} : ${JSON.stringify(page.copyLabel)};
        clearTimeout(button.copyTimer);
        button.copyTimer = setTimeout(() => { button.textContent = ${JSON.stringify(page.copyLabel)}; }, 2000);
      });
    });
  </script>
</body>
</html>`;
}

function response(body, contentType, status = 200) {
  return new Response(body, {
    status,
    headers: {
      "content-type": `${contentType}; charset=utf-8`,
      "cache-control": contentType === "text/html" ? "public, max-age=60, s-maxage=60" : "public, max-age=300, s-maxage=3600",
      "content-security-policy": "default-src 'none'; script-src 'unsafe-inline' https://static.cloudflareinsights.com; connect-src 'self' https://cloudflareinsights.com; style-src 'unsafe-inline'; img-src 'self' data: https://ferrum-downloads.pandaailabs.com https://github.com https://github-production-user-asset-6210df.s3.amazonaws.com; media-src https://github.com https://github-production-user-asset-6210df.s3.amazonaws.com; base-uri 'none'; form-action 'none'; frame-ancestors 'none';",
      "referrer-policy": "strict-origin-when-cross-origin",
      "x-content-type-options": "nosniff",
      "x-frame-options": "DENY",
    },
  });
}

function installerResponse(request, source) {
  const allowed = request.method === "GET" || request.method === "HEAD";
  const result = response(
    allowed ? (request.method === "HEAD" ? null : source) : "Method Not Allowed\n",
    "text/plain",
    allowed ? 200 : 405,
  );
  result.headers.set("cache-control", "no-cache");
  if (!allowed) result.headers.set("allow", "GET, HEAD");
  return result;
}

export default {
  async fetch(request) {
    const { pathname } = new URL(request.url);
    if (pathname.startsWith("/downloads/")) {
      if (request.method !== "GET" && request.method !== "HEAD") {
        return new Response("Method Not Allowed\n", { status: 405, headers: { allow: "GET, HEAD" } });
      }
      const asset = pathname.match(/^\/downloads\/(v(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\/ferrum-[A-Za-z0-9._-]+)$/);
      if (!asset) return new Response("Not Found\n", { status: 404 });
      const headers = new Headers();
      for (const name of ["range", "if-range", "if-none-match", "if-modified-since"]) {
        if (request.headers.has(name)) headers.set(name, request.headers.get(name));
      }
      // Cloudflare's fetch cache streams large immutable release objects. Do not
      // buffer or tee installer bodies into the Worker's limited memory.
      const options = {
        method: request.method,
        headers,
        cf: { cacheEverything: true, cacheTtlByStatus: { "200-299": 31536000, "400-599": -1 } },
      };
      const mirrored = await fetch(`https://ferrum-downloads.pandaailabs.com/${asset[1]}`, { ...options, redirect: "manual" });
      if (mirrored.status !== 404) return mirrored;
      await mirrored.body?.cancel();
      // Newly published versions work before an optional R2 mirror is populated.
      // Resolve GitHub's asset redirect at the edge, keeping downloads on the CDN.
      return fetch(`${REPOSITORY}/releases/download/${asset[1]}`, { ...options, redirect: "follow" });
    }
    if (pathname === "/install.sh") {
      return installerResponse(request, shellInstaller);
    }
    if (pathname === "/install.ps1") {
      return installerResponse(request, powerShellInstaller);
    }
    if (pathname === "/robots.txt") {
      return response(`User-agent: *\nAllow: /\nSitemap: ${SITE_ORIGIN}/sitemap.xml\n`, "text/plain");
    }
    if (pathname === "/sitemap.xml") {
      const today = new Date().toISOString().slice(0, 10);
      return response(`<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>${SITE_ORIGIN}/</loc><lastmod>${today}</lastmod></url><url><loc>${SITE_ORIGIN}/zh/</loc><lastmod>${today}</lastmod></url></urlset>\n`, "application/xml");
    }
    if (pathname === "/favicon.svg" || pathname === "/logo.svg") {
      return response(logoSvg, "image/svg+xml");
    }
    if (pathname === "/zh") {
      return Response.redirect(`${SITE_ORIGIN}/zh/`, 308);
    }
    if (pathname === "/" || pathname === "/index.html") {
      return response(render(pages.en), "text/html");
    }
    if (pathname === "/zh/" || pathname === "/zh/index.html") {
      return response(render(pages.zh), "text/html");
    }
    return response("Not Found\n", "text/plain", 404);
  },
};
