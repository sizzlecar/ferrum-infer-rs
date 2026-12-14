# Benchmark image generation and editing

`ferrum bench-images` sends an ordered JSON dataset to an already running
image server. It validates the returned PNGs and records errors, latency and
throughput. It does not assess whether an edit followed the prompt.

For a fixed workload, see the [P-H3 product photo experiment](p-h3-product-edits.md)
or its [Chinese guide](p-h3-product-edits.zh.md).

## Two references in one request

Start a [P-H3 image server](image-generation.md#p-h3-setup) with the model
alias `P-H3-Image`. Put two PNGs named `mug.png` and `table.png` beside
`edits.json`. Save the following dataset as `edits.json`.

```json
{
  "schema_version": 4,
  "samples": [{
    "id": "mug-on-table",
    "prompt": "Place the mug from picture 1 on the table in picture 2.",
    "seed": 42,
    "width": 1024,
    "height": 1024,
    "mode": {
      "kind": "edit_many",
      "images": [{"path": "mug.png"}, {"path": "table.png"}]
    }
  }]
}
```

Run from the dataset directory. Adjust the server declaration to match the
actual build, hardware and launch options. Choose a new report path for each run.

```sh
ferrum bench-images \
  --endpoint http://127.0.0.1:8000/v1/images/edits \
  --model P-H3-Image \
  --server-config 'Ferrum v0.23.0, RTX 5090, P-H3 W4A8, default image preset' \
  --dataset edits.json --output edits-report.json \
  --maximum-reference-images-per-request 8 \
  --concurrency 1 --warmup-repetitions 1 --repetitions 3
```

This sends one warmup and three measured requests. Each contains two
`image[]` parts in the listed order and requests a single output PNG. Adding
`mug.png` a second time sends its bytes again in that exact position. To keep
outputs for visual inspection add `--capture-dir captures --maximum-capture-bytes
268435456` with a new directory. Capture includes warmup and can affect pacing.

The [ordered mug dataset](../crates/ferrum-cli/examples/bench-images/mug-order.json)
tests two input orders and a repeated first picture. Copy it beside a yellow
`mug.png` and a blue `blue.png`. The [P-H3 setup](image-generation.md#p-h3-setup)
shows how to generate both. Name the second output `blue.png`.

Compare `"main_vision_reuse":"off"` with
[`"exact_image_within_request"`](image-generation.md#http-api) using the
same dataset. For `[A,B,A]`, expect three main encoder calls with reuse off
and two with reuse on. Leave `prompt_expansion.vision_reuse` unchanged.
Fewer encoder calls may have little effect on total time. Inspect the
captured pictures for subject and order.

## Separate PNG capture time from server latency

Each client slot stays occupied through PNG validation and capture. A slow
filesystem can delay later requests even when the HTTP server has finished
responding. Check `endpoints[].captures[].result.capture_ms` alongside
`requests[].e2e_ms`. Captures overlap at concurrency above one, so adding
their durations overstates elapsed time.

With `--capture-dir` and `--maximum-capture-bytes`, the default
`--capture-durability sync-all` calls `sync_all` on each new PNG. For
disposable review images, `--capture-durability buffered` waits for the
write and flush, leaving storage synchronization to the OS. A crash may
lose images, and delayed write errors can go undetected. Both modes reserve
the same byte budget, refuse to overwrite files, report observed write
errors and sync the final JSON report.

Use the same filesystem and policy on both sides of a server comparison.
Buffered reports set `configuration.capture.durability` to `"buffered"`.
For `image_run_comparison`, declare `"capture_enabled": true` and
`"capture_durability": "buffered"` on the workload. Omitting durability
with capture enabled means `"sync_all"` in plans and reports. Use a
comparator that recognizes the field when reading buffered runs.

## Dataset and endpoint rules

- Version 1 generates images. Version 2 adds a shared top-level
  `"mode":{"kind":"edit","image":{"path":"mug.png"}}` for single-image
  edits. Version 3 allows each sample to override the top-level mode.
- Version 4 adds `edit_many` with 2–10 ordered PNGs at either level. A
  single-image `edit` still sends one `image` field. Omitted mode defaults
  to generation. Use `{"kind":"generate"}` to override an edit default.
- Each path is resolved relative to the dataset file. Each image may specify
  `encoded_sha256` as 64 lowercase hex digits. The client checks every
  occurrence, including reused files, before sending the first request.
- Generation uses `--endpoint http://127.0.0.1:8000/v1/images/generations`.
  For mixed generation and editing, also supply
  `--edit-endpoint http://127.0.0.1:8000/v1/images/edits`. For edits only,
  use the edits URL directly as shown above.
- Comfy workflows bind a single uploaded reference. Any effective
  `edit_many` request rejects a run containing a Comfy endpoint before
  dispatch. The `probe_image_lifecycle` example also supports at most one
  reference per request.

## Reference limits

| Option | Default | What it limits |
| --- | ---: | --- |
| `--maximum-reference-images-per-request` | 10 | PNG parts per request. Use 8 for P-H3 or a lower server limit. |
| `--maximum-reference-image-bytes` | 33 MiB | Encoded bytes in one file |
| `--maximum-request-reference-image-bytes` | 330 MiB | Sum of PNG bytes in a request, counting repeats |
| `--maximum-total-reference-image-bytes` | 128 MiB | Encoded PNG bytes retained across all samples, counted once per resolved path |

Pass byte limits as integers. Ferrum accepts static 8-bit RGB or RGBA PNGs
without EXIF or tRNS. The client reads and validates each distinct path
once before timing. Concurrent uploads share the encoded bytes. PNG decoding,
dataset metadata, HTTP framing, server limits and response buffers have separate
costs. The client does not change or discover server capacity.

## Read the report

For v4, join each endpoint request's `sample_index` to `sample_references`.
Its `indices` point into `reference_images`, where each entry records
`png_sha256`, `png_bytes`, dimensions and decoded RGBA8 identity. For
`[0,1,0]`, `encoded_bytes` includes image 0 twice.
`retained_reference_image_bytes` counts shared backing once.
Generation uses an empty list and zero bytes. These are planned inputs.
Check `arrivals` and `requests` for dispatch and completion. Older reports
retain `sample_reference_indices` for zero or one image per sample.

`dataset_file_sha256` hashes the original input file. `dataset_sha256` hashes
the resolved dataset including reference hashes. Keep paths stable when
comparing runs. Each v4 `measured_workloads` group separates request kind,
`reference_count` and output dimensions. Group throughput uses the shared
measurement window. Check `complete`, error counts and resource sampling
before comparing throughput or latency.

## Inspect P-H3 server timings

In an explicit [P-H3 image configuration](image-generation.md#p-h3-setup),
set `"continuous_trace":{"path":"steps.jsonl","maximum_bytes":67108864}`
at the top level. Use a fresh path relative to that configuration. With
native prompt expansion enabled, `"prompt_expansion_diagnostics":{"mode":"summary"}`
also records expansion vision bindings. After a graceful shutdown, run the
following from the repository root with the original, unfiltered JSONL file.

```sh
cargo run --locked -q -p ferrum-devtools --bin image_trace -- \
  --input /path/to/steps.jsonl --summary --bench-report edits-report.json
```

The optional benchmark join counts matched attempts. Timing rows cover the
entire server trace, including warmup. They show host milliseconds and
nearest-rank percentiles. Queue samples sum each request's visits. Packed
steps count once per wave. Within one row, `covered` merges overlapping
intervals and `span` includes gaps from the first start to the last end.
Shared expansions and nested phases overlap, so adding rows or request
durations overcounts work. These measurements cannot establish GPU time.

The summary omits prompt and image content. An absent reuse receipt is
inconclusive. Missing intervals show `n/a` and incomplete traces report why
timing is unavailable. Omit `--summary` for the full JSON analysis, which may
include explicitly captured prompts.
