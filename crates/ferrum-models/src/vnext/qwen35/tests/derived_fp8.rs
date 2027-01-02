//! Helpers for deriving block FP8 fixtures from a fixed Qwen3.5 snapshot.

use std::borrow::Cow;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::ops::Range;
use std::time::{SystemTime, UNIX_EPOCH};

use ferrum_quantization::SafetensorsTensor;
use memmap2::Mmap;
use safetensors::{tensor::View, SafeTensors};

use super::*;

mod dense;
mod moe;

const QWEN35_08B_REVISION: &str = "2fc06364715b967f1860aea9cf38778875588b17";
const QWEN35_08B_CACHE_REPO_DIR: &str = "models--Qwen--Qwen3.5-0.8B";
const QWEN35_08B_SOURCE_TENSOR_COUNT: usize = 488;
const QWEN35_08B_SOURCE_PAYLOAD_BYTES: u64 = 1_746_882_752;
const QWEN35_08B_DERIVED_FP8_PAIR_COUNT: usize = 150;
const QWEN35_08B_TYPED_DENSE_EXCLUSION_COUNT: usize = 37;
const QWEN35_08B_A3_MOE_EXPERT_COUNT: usize = 2;
const QWEN35_08B_A3_MOE_EXPERTS_PER_TOKEN: usize = 1;
const QWEN35_08B_A3_MOE_DERIVED_FP8_PAIR_COUNT: usize =
    QWEN35_08B_DERIVED_FP8_PAIR_COUNT - 24 * 3 + 24 * 9;
const QWEN35_08B_A3_MOE_DERIVED_TENSOR_COUNT: usize =
    QWEN35_08B_SOURCE_TENSOR_COUNT - 24 * 3 + 24 * 11 + QWEN35_08B_A3_MOE_DERIVED_FP8_PAIR_COUNT;
const BLOCK_FP8_OUTPUT_BLOCK: usize = 128;
const BLOCK_FP8_INPUT_BLOCK: usize = 128;
const BLOCK_FP8_MAX_FINITE: f32 = 448.0;
const DERIVED_DENSE_PROJECTION_ROLES: &[&str] = &["lm_head", "linear_attn_b", "linear_attn_a"];

fn fixed_qwen35_08b_snapshot_dir() -> PathBuf {
    hf_hub::Cache::default()
        .path()
        .join(QWEN35_08B_CACHE_REPO_DIR)
        .join("snapshots")
        .join(QWEN35_08B_REVISION)
}

enum DerivedSafetensorsView<'archive> {
    Borrowed {
        source: SafetensorsTensor<'archive>,
        shape: Vec<usize>,
    },
    Owned {
        dtype: Dtype,
        shape: Vec<usize>,
        bytes: Arc<[u8]>,
    },
    BlockFp8Values {
        source: SafetensorsTensor<'archive>,
        shape: Vec<usize>,
        scales_bf16_le: Arc<[u8]>,
    },
    BlockFp8Scales {
        shape: Vec<usize>,
        scales_bf16_le: Arc<[u8]>,
    },
}

impl View for DerivedSafetensorsView<'_> {
    fn dtype(&self) -> Dtype {
        match self {
            Self::Borrowed { source, .. } => source.dtype(),
            Self::Owned { dtype, .. } => *dtype,
            Self::BlockFp8Values { .. } => Dtype::F8_E4M3,
            Self::BlockFp8Scales { .. } => Dtype::BF16,
        }
    }

    fn shape(&self) -> &[usize] {
        match self {
            Self::Borrowed { shape, .. }
            | Self::Owned { shape, .. }
            | Self::BlockFp8Values { shape, .. }
            | Self::BlockFp8Scales { shape, .. } => shape,
        }
    }

    fn data(&self) -> Cow<'_, [u8]> {
        match self {
            Self::Borrowed { source, .. } => Cow::Borrowed(source.bytes()),
            Self::Owned { bytes, .. } => Cow::Borrowed(bytes),
            Self::BlockFp8Values {
                source,
                shape,
                scales_bf16_le,
            } => {
                let [n, k] = shape.as_slice() else {
                    unreachable!("block-FP8 source shape was preflighted as [N, K]")
                };
                Cow::Owned(
                    quantize_bf16_matrix_to_block_fp8(source.bytes(), *n, *k, scales_bf16_le)
                        .unwrap_or_else(|error| {
                            panic!(
                                "lazy block-FP8 encode failed for {:?}: {error}",
                                source.external_name()
                            )
                        }),
                )
            }
            Self::BlockFp8Scales { scales_bf16_le, .. } => Cow::Borrowed(scales_bf16_le),
        }
    }

    fn data_len(&self) -> usize {
        match self {
            Self::Borrowed { source, .. } => source.bytes().len(),
            Self::Owned { bytes, .. } => bytes.len(),
            Self::BlockFp8Values { shape, .. } => shape
                .iter()
                .copied()
                .try_fold(1_usize, usize::checked_mul)
                .expect("preflighted block-FP8 element count"),
            Self::BlockFp8Scales { scales_bf16_le, .. } => scales_bf16_le.len(),
        }
    }
}

fn usize_shape(shape: &[u64], tensor_name: &str) -> Result<Vec<usize>, String> {
    shape
        .iter()
        .map(|extent| {
            usize::try_from(*extent)
                .map_err(|_| format!("tensor {tensor_name:?} extent {extent} exceeds host usize"))
        })
        .collect()
}

fn bounded_worker_count(work_items: usize) -> usize {
    std::thread::available_parallelism()
        .map_or(1, |parallelism| parallelism.get())
        .min(8)
        .min(work_items.max(1))
}

fn fill_bounded_ranges(
    total_units: usize,
    bytes_per_unit: usize,
    output: &mut [u8],
    thread_name: &str,
    fill: impl Fn(Range<usize>, &mut [u8]) -> Result<(), String> + Sync,
) -> Result<(), String> {
    let expected_bytes = total_units
        .checked_mul(bytes_per_unit)
        .ok_or_else(|| format!("{thread_name} output byte count overflows usize"))?;
    if total_units == 0 || bytes_per_unit == 0 || output.len() != expected_bytes {
        return Err(format!(
                "{thread_name} received invalid bounded range: units={total_units} bytes_per_unit={bytes_per_unit} output_bytes={}",
                output.len()
            ));
    }
    let workers = bounded_worker_count(total_units);
    let units_per_worker = total_units.div_ceil(workers);
    std::thread::scope(|scope| {
        let mut remaining = output;
        let mut handles = Vec::with_capacity(workers);
        let mut spawn_error = None;
        for worker in 0..workers {
            let start = worker * units_per_worker;
            let end = (start + units_per_worker).min(total_units);
            if start == end {
                break;
            }
            let chunk_bytes = (end - start)
                .checked_mul(bytes_per_unit)
                .expect("bounded chunk byte count was preflighted");
            let (chunk, tail) = remaining.split_at_mut(chunk_bytes);
            remaining = tail;
            let fill = &fill;
            match std::thread::Builder::new()
                .name(format!("{thread_name}-{worker}"))
                .spawn_scoped(scope, move || fill(start..end, chunk))
            {
                Ok(handle) => handles.push(handle),
                Err(error) => {
                    spawn_error = Some(format!(
                        "spawn {thread_name} worker {worker}/{workers}: {error}"
                    ));
                    break;
                }
            }
        }

        let mut first_error = spawn_error;
        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                }
                Err(payload) => {
                    if first_error.is_none() {
                        let reason = payload
                            .downcast_ref::<&str>()
                            .map(|value| (*value).to_owned())
                            .or_else(|| payload.downcast_ref::<String>().cloned())
                            .unwrap_or_else(|| "unknown panic payload".to_owned());
                        first_error = Some(format!("{thread_name} worker panicked: {reason}"));
                    }
                }
            }
        }
        first_error.map_or(Ok(()), Err)
    })
}

fn source_bf16_at(source_bf16_le: &[u8], index: usize) -> bf16 {
    let offset = index * 2;
    bf16::from_bits(u16::from_le_bytes([
        source_bf16_le[offset],
        source_bf16_le[offset + 1],
    ]))
}

fn stored_bf16_inverse_scale(maximum: f32) -> Result<bf16, String> {
    if maximum == 0.0 {
        return Ok(bf16::from_f32(1.0));
    }
    if !maximum.is_finite() || maximum < 0.0 {
        return Err(format!("invalid block maximum {maximum}"));
    }
    let required = f64::from(maximum) / f64::from(BLOCK_FP8_MAX_FINITE);
    let mut bits = bf16::from_f32(required as f32).to_bits();
    loop {
        let stored = bf16::from_bits(bits);
        let stored_f64 = f64::from(stored.to_f32());
        if stored.is_finite() && stored > bf16::ZERO && stored_f64 >= required {
            return Ok(stored);
        }
        bits = bits
            .checked_add(1)
            .ok_or_else(|| format!("BF16 inverse scale overflows for maximum {maximum}"))?;
    }
}

fn derive_block_fp8_scales(
    source_bf16_le: &[u8],
    n: usize,
    k: usize,
    tensor_name: &str,
) -> Result<Arc<[u8]>, String> {
    let source_elements = n
        .checked_mul(k)
        .ok_or_else(|| format!("tensor {tensor_name:?} element count overflows usize"))?;
    let expected_source_bytes = source_elements
        .checked_mul(2)
        .ok_or_else(|| format!("tensor {tensor_name:?} BF16 byte count overflows usize"))?;
    if n == 0 || k == 0 || source_bf16_le.len() != expected_source_bytes {
        return Err(format!(
                "tensor {tensor_name:?} has invalid BF16 matrix storage: shape=[{n}, {k}] bytes={} expected={expected_source_bytes}",
                source_bf16_le.len()
            ));
    }
    let block_rows = n.div_ceil(BLOCK_FP8_OUTPUT_BLOCK);
    let block_columns = k.div_ceil(BLOCK_FP8_INPUT_BLOCK);
    let scale_row_bytes = block_columns
        .checked_mul(2)
        .ok_or_else(|| format!("tensor {tensor_name:?} scale row overflows usize"))?;
    let scale_bytes = block_rows
        .checked_mul(scale_row_bytes)
        .ok_or_else(|| format!("tensor {tensor_name:?} scale grid overflows usize"))?;
    let mut output = vec![0_u8; scale_bytes];
    fill_bounded_ranges(
        block_rows,
        scale_row_bytes,
        &mut output,
        "qwen35-fp8-scale",
        |range, destination| {
            for block_output in range.clone() {
                let row_start = block_output * BLOCK_FP8_OUTPUT_BLOCK;
                let row_end = (row_start + BLOCK_FP8_OUTPUT_BLOCK).min(n);
                for block_input in 0..block_columns {
                    let input_start = block_input * BLOCK_FP8_INPUT_BLOCK;
                    let input_end = (input_start + BLOCK_FP8_INPUT_BLOCK).min(k);
                    let mut maximum = 0.0_f32;
                    for output_feature in row_start..row_end {
                        for input_feature in input_start..input_end {
                            let source_index = output_feature * k + input_feature;
                            let value = source_bf16_at(source_bf16_le, source_index).to_f32();
                            if !value.is_finite() {
                                return Err(format!(
                                        "tensor {tensor_name:?} contains non-finite BF16 at [{output_feature}, {input_feature}]"
                                    ));
                            }
                            maximum = maximum.max(value.abs());
                        }
                    }
                    let scale = stored_bf16_inverse_scale(maximum)?;
                    let local_block_output = block_output - range.start;
                    let offset = (local_block_output * block_columns + block_input) * 2;
                    destination[offset..offset + 2].copy_from_slice(&scale.to_bits().to_le_bytes());
                }
            }
            Ok(())
        },
    )?;
    Ok(output.into())
}

fn quantize_bf16_matrix_to_block_fp8(
    source_bf16_le: &[u8],
    n: usize,
    k: usize,
    scales_bf16_le: &[u8],
) -> Result<Vec<u8>, String> {
    let value_count = n
        .checked_mul(k)
        .ok_or_else(|| "block-FP8 value count overflows usize".to_owned())?;
    let expected_source_bytes = value_count
        .checked_mul(2)
        .ok_or_else(|| "block-FP8 BF16 byte count overflows usize".to_owned())?;
    let block_rows = n.div_ceil(BLOCK_FP8_OUTPUT_BLOCK);
    let block_columns = k.div_ceil(BLOCK_FP8_INPUT_BLOCK);
    let expected_scale_bytes = block_rows
        .checked_mul(block_columns)
        .and_then(|count| count.checked_mul(2))
        .ok_or_else(|| "block-FP8 scale grid byte count overflows usize".to_owned())?;
    if n == 0
        || k == 0
        || source_bf16_le.len() != expected_source_bytes
        || scales_bf16_le.len() != expected_scale_bytes
    {
        return Err(format!(
                "invalid block-FP8 input lengths for [{n}, {k}]: source={} expected_source={expected_source_bytes} scales={} expected_scales={expected_scale_bytes}",
                source_bf16_le.len(),
                scales_bf16_le.len()
            ));
    }

    let mut output = vec![0_u8; value_count];
    fill_bounded_ranges(
        n,
        k,
        &mut output,
        "qwen35-fp8-values",
        |range, destination| {
            for output_feature in range.clone() {
                let local_output = output_feature - range.start;
                for input_feature in 0..k {
                    let source_index = output_feature * k + input_feature;
                    let value = source_bf16_at(source_bf16_le, source_index).to_f32();
                    if !value.is_finite() {
                        return Err(format!(
                            "non-finite BF16 source at [{output_feature}, {input_feature}]"
                        ));
                    }
                    let scale_index = ((output_feature / BLOCK_FP8_OUTPUT_BLOCK) * block_columns
                        + input_feature / BLOCK_FP8_INPUT_BLOCK)
                        * 2;
                    let scale = bf16::from_bits(u16::from_le_bytes([
                        scales_bf16_le[scale_index],
                        scales_bf16_le[scale_index + 1],
                    ]))
                    .to_f32();
                    if !scale.is_finite() || !(scale > 0.0) {
                        return Err(format!(
                                "invalid stored BF16 inverse scale at [{output_feature}, {input_feature}]"
                            ));
                    }
                    let normalized = value / scale;
                    if !normalized.is_finite() || normalized.abs() > BLOCK_FP8_MAX_FINITE {
                        return Err(format!(
                                "stored BF16 scale would clip source [{output_feature}, {input_feature}]: value={value} scale={scale} normalized={normalized}"
                            ));
                    }
                    let bits = float8::F8E4M3::from_f32(normalized).to_bits();
                    if bits & 0x7f == 0x7f {
                        return Err(format!(
                                "E4M3 encoder produced non-finite bits 0x{bits:02x} at [{output_feature}, {input_feature}]"
                            ));
                    }
                    destination[local_output * k + input_feature] = bits;
                }
            }
            Ok(())
        },
    )?;
    Ok(output)
}

fn block_fp8_derived_quantizes_role(role: &str) -> bool {
    BLOCK_FP8_ELIGIBLE_PROJECTION_ROLES.contains(&role)
        && !DERIVED_DENSE_PROJECTION_ROLES.contains(&role)
}

fn safetensors_file_metadata(path: &Path) -> Result<Option<HashMap<String, String>>, String> {
    let file = File::open(path).map_err(|error| format!("open {path:?}: {error}"))?;
    let metadata = file
        .metadata()
        .map_err(|error| format!("stat opened {path:?}: {error}"))?;
    if !metadata.is_file() {
        return Err(format!("opened safetensors source {path:?} is not a file"));
    }
    let mmap = unsafe { Mmap::map(&file).map_err(|error| format!("mmap {path:?}: {error}"))? };
    let (_, metadata) = SafeTensors::read_metadata(&mmap)
        .map_err(|error| format!("read safetensors metadata {path:?}: {error}"))?;
    Ok(metadata.metadata().clone())
}

fn create_unique_derived_model_dir(fixture_id: &str) -> Result<PathBuf, String> {
    let temporary_root = std::env::temp_dir();
    if !temporary_root.is_dir() {
        return Err(format!(
            "TMPDIR root {temporary_root:?} is not an existing directory"
        ));
    }
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| format!("system clock precedes UNIX epoch: {error}"))?
        .as_nanos();
    for attempt in 0..100_u32 {
        let path = temporary_root.join(format!(
            "ferrum-{fixture_id}-{}-{nonce}-{attempt}",
            std::process::id(),
        ));
        match std::fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(format!("create derived model dir {path:?}: {error}")),
        }
    }
    Err("could not allocate a unique derived model directory under TMPDIR".to_owned())
}

fn copy_snapshot_metadata_files(source: &Path, destination: &Path) -> Result<(), String> {
    let mut entries = std::fs::read_dir(source)
        .map_err(|error| format!("read source snapshot {source:?}: {error}"))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("list source snapshot {source:?}: {error}"))?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let source_path = entry.path();
        let file_name = entry.file_name();
        let file_name_text = file_name.to_string_lossy();
        if file_name_text == "config.json"
            || file_name_text == "model.safetensors.index.json"
            || file_name_text.ends_with(".safetensors")
        {
            continue;
        }
        let followed = std::fs::metadata(&source_path)
            .map_err(|error| format!("follow snapshot entry {source_path:?}: {error}"))?;
        if !followed.is_file() {
            return Err(format!(
                    "snapshot entry {source_path:?} is not a regular file (symlink-to-directory is forbidden)"
                ));
        }
        let mut source_file =
            File::open(&source_path).map_err(|error| format!("open {source_path:?}: {error}"))?;
        if !source_file
            .metadata()
            .map_err(|error| format!("stat opened {source_path:?}: {error}"))?
            .is_file()
        {
            return Err(format!(
                "opened snapshot entry {source_path:?} is not a file"
            ));
        }
        let destination_path = destination.join(&file_name);
        let mut destination_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&destination_path)
            .map_err(|error| format!("create {destination_path:?}: {error}"))?;
        std::io::copy(&mut source_file, &mut destination_file).map_err(|error| {
            format!("materialize snapshot file {source_path:?} -> {destination_path:?}: {error}")
        })?;
        destination_file
            .flush()
            .map_err(|error| format!("flush {destination_path:?}: {error}"))?;
    }
    Ok(())
}

fn write_new_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| format!("create {path:?}: {error}"))?;
    file.write_all(bytes)
        .map_err(|error| format!("write {path:?}: {error}"))?;
    file.flush()
        .map_err(|error| format!("flush {path:?}: {error}"))
}

fn push_derived_tensor_view<'archive>(
    views: &mut Vec<(String, DerivedSafetensorsView<'archive>)>,
    output_weight_map: &mut BTreeMap<String, String>,
    name: String,
    view: DerivedSafetensorsView<'archive>,
    output_shard: &str,
) {
    assert!(
        output_weight_map
            .insert(name.clone(), output_shard.to_owned())
            .is_none(),
        "derived tensor name {name:?} must be unique"
    );
    views.push((name, view));
}

fn push_owned_block_fp8_pair<'archive>(
    views: &mut Vec<(String, DerivedSafetensorsView<'archive>)>,
    output_weight_map: &mut BTreeMap<String, String>,
    value_name: String,
    shape: Vec<usize>,
    values_e4m3: Arc<[u8]>,
    scales_bf16_le: Arc<[u8]>,
    output_shard: &str,
) {
    let [n, k] = shape.as_slice() else {
        panic!("owned block-FP8 tensor {value_name:?} must be a matrix")
    };
    let (n, k) = (*n, *k);
    assert_eq!(values_e4m3.len(), n * k, "{value_name}");
    let scale_shape = vec![n.div_ceil(128), k.div_ceil(128)];
    assert_eq!(
        scales_bf16_le.len(),
        scale_shape.iter().product::<usize>() * 2,
        "{value_name}"
    );
    let scale_name = format!(
        "{}.weight_scale_inv",
        value_name
            .strip_suffix(".weight")
            .expect("owned block-FP8 tensor has .weight suffix")
    );
    push_derived_tensor_view(
        views,
        output_weight_map,
        value_name,
        DerivedSafetensorsView::Owned {
            dtype: Dtype::F8_E4M3,
            shape,
            bytes: values_e4m3,
        },
        output_shard,
    );
    push_derived_tensor_view(
        views,
        output_weight_map,
        scale_name,
        DerivedSafetensorsView::BlockFp8Scales {
            shape: scale_shape,
            scales_bf16_le,
        },
        output_shard,
    );
}

#[test]
fn derived_block_fp8_quantization_uses_stored_bf16_scale_without_clipping() {
    assert_eq!(float8::F8E4M3::from_f32(448.0).to_bits(), 0x7e);
    assert_eq!(float8::F8E4M3::from_bits(0x7e).to_f32(), 448.0);

    let (n, k) = (130_usize, 129_usize);
    let mut source = Vec::with_capacity(n * k * 2);
    for index in 0..n * k {
        let value = match index {
            0 => bf16::MAX,
            1 => -bf16::MAX,
            _ if index % 17 == 0 => bf16::ZERO,
            _ => bf16::from_f32(((index % 257) as f32 - 128.0) / 13.0),
        };
        source.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    let scales = derive_block_fp8_scales(&source, n, k, "synthetic.weight").unwrap();
    assert_eq!(scales.len(), n.div_ceil(128) * k.div_ceil(128) * 2);
    let quantized = quantize_bf16_matrix_to_block_fp8(&source, n, k, scales.as_ref()).unwrap();
    assert_eq!(quantized.len(), n * k);
    assert!(quantized.iter().all(|bits| bits & 0x7f != 0x7f));
    assert!(quantized
        .iter()
        .all(|bits| float8::F8E4M3::from_bits(*bits).to_f32().is_finite()));

    let zero_source = vec![0_u8; 128 * 128 * 2];
    let zero_scale = derive_block_fp8_scales(&zero_source, 128, 128, "zero.weight").unwrap();
    assert_eq!(
        bf16::from_bits(u16::from_le_bytes([zero_scale[0], zero_scale[1]])),
        bf16::from_f32(1.0)
    );
    assert!(
        quantize_bf16_matrix_to_block_fp8(&zero_source, 128, 128, &zero_scale)
            .unwrap()
            .iter()
            .all(|bits| *bits == 0)
    );

    let mut non_finite = zero_source;
    non_finite[..2].copy_from_slice(&bf16::NAN.to_bits().to_le_bytes());
    assert!(derive_block_fp8_scales(&non_finite, 128, 128, "nan.weight")
        .unwrap_err()
        .contains("non-finite BF16"));
}
