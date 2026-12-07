# SM121a BF16 GDN prefill

The optional CUDA provider serves Qwen4 single-sequence prefill with 16 key heads, 32 value heads, and key and value dimensions of 128. At 256 or more rows the eligible chunked scan rounds its normalized Q, K and V operands and its result to BF16. It keeps recurrent state in FP32 and converts the log decay to a linear FP32 gate. Short rows, speculative candidates and packed multi-sequence launches use Ferrum's ordinary recurrent implementation.

Both `ferrum run` and `ferrum serve` accept `--numerical-profile qwen4.modelopt-nvfp4.bf16.gdn-prefill-bf16` for the ModelOpt checkpoint. The BF16 checkpoint uses `qwen4.bf16.gdn-prefill-bf16`. Automatic selection uses the checkpoint's original profile.

## Building the native package

Use FlashInfer at commit `ebf047a43bf84a2d0a635d25c697b51f4addded9`, NVIDIA CUTLASS DSL 4.8.0, PyTorch, and the CUDA 13 toolchain in the build environment. The source compiler needs no GPU. From the workspace root, with a fresh build directory in `GDN_WORK`, prepare the source closure and a catalog containing the existing deployment providers.

```sh
GDN_SOURCE=crates/ferrum-kernels/native/flashinfer-gdn-prefill
mkdir -p "$GDN_WORK/input"
cp "$GDN_SOURCE/boundary.cu" "$GDN_WORK/input/"
CUTE_DSL_ARCH=sm_121a python3 "$GDN_SOURCE/export.py" "$GDN_WORK/input/gdn_cubin.inc"
ferrum-native-ops-builder lock-source --definition "$GDN_SOURCE/source.json" \
    --source-root "$GDN_WORK/input" --out "$GDN_WORK/source.plan.json"
cargo run --locked --profile release-tools -p ferrum-kernels --features native-op-artifact \
    --example flashinfer_gdn_catalog_declaration -- "$BASE_CATALOG" "$GDN_WORK/catalog.json"
```

Use the workspace's native operator builder with `source-build --compute-capability sm_121` for that plan. Materialize the package specification from `native-operators/cuda/package-definitions/flashinfer-gdn-prefill.json`. Package it and the existing CUDA operators against the same merged catalog, assemble their receipts, then set `FERRUM_NATIVE_OPERATOR_SET_LOCK` to that set while building Ferrum. The resulting binary loads the embedded device module through the CUDA Driver. Python, FlashInfer, CuTe DSL and vLLM are build-time dependencies or development references only.
