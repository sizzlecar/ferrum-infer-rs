use super::*;
use half::bf16;
use std::sync::OnceLock;

fn values() -> &'static [f32; 256] {
    static VALUES: OnceLock<[f32; 256]> = OnceLock::new();
    VALUES.get_or_init(|| {
        std::array::from_fn(|code| {
            let magnitude = ferrum_quantization::nvfp4::decode_e4m3_scale((code as u8) & 0x7f)
                .unwrap_or(f32::NAN);
            if code & 0x80 != 0 {
                -magnitude
            } else {
                magnitude
            }
        })
    })
}

impl Qwen4WeightSource {
    /// Keep QKV and Z in one coefficient matrix. The B/A rows have a separate
    /// BF16 component so they can be multiplied by the unquantized input.
    pub(super) fn concat_compact_mxfp8<'s>(
        &'s self,
        c: &WeightComponentSpec,
    ) -> Result<WeightComponentPayload<'s>, VNextError> {
        let invalid = |reason: &str| VNextError::InvalidExecutionPlan {
            reason: format!("{}: {reason}", c.id),
        };
        let [rows, width] = c.dimensions.as_slice() else {
            return Err(invalid("expected a matrix for MXFP8 row concatenation"));
        };
        let len = usize::try_from(c.physical_bytes()?)
            .map_err(|_| invalid("MXFP8 matrix exceeds host memory"))?;
        let mut data = Vec::with_capacity(len);
        let mut files = Vec::with_capacity(c.external_names.len());
        let mut total = 0u64;
        for name in &c.external_names {
            let source = self
                .archive
                .tensor(name)
                .map_err(|e| invalid(&e.to_string()))?;
            let [n, k] = source.shape() else {
                return Err(invalid("MXFP8 source is not a matrix"));
            };
            if width != k {
                return Err(invalid("MXFP8 source input widths differ"));
            }
            total = total
                .checked_add(*n)
                .filter(|v| v <= rows)
                .ok_or_else(|| invalid("MXFP8 source row count exceeds shape"))?;
            let input = WeightComponentSpec {
                external_names: vec![name.clone()],
                dimensions: vec![*n, *k],
                ..c.clone()
            };
            let payload = self.component(&input)?;
            data.extend_from_slice(payload.bytes());
            files.extend_from_slice(payload.source_files());
        }
        if total != *rows {
            return Err(invalid("MXFP8 source rows do not cover the projection"));
        }
        WeightComponentPayload::from_ordered_sources(
            c,
            c.external_names.clone(),
            files,
            c.dimensions.clone(),
            ElementType::U8,
            data,
        )
    }
    pub(super) fn mxfp8_projection<'s>(
        &'s self,
        c: &WeightComponentSpec,
    ) -> Result<WeightComponentPayload<'s>, VNextError> {
        let invalid = |reason: &str| VNextError::InvalidExecutionPlan {
            reason: format!("{}: {reason}", c.id),
        };
        let [expected_rows, width] = c.dimensions.as_slice() else {
            return Err(invalid("expected MXFP8 row-major matrix"));
        };
        if *width == 0 || width % 32 != 0 {
            return Err(invalid("MXFP8 rows require group-32 K"));
        }
        let size = usize::try_from(c.physical_bytes()?)
            .map_err(|_| invalid("MXFP8 matrix exceeds address space"))?;
        let mut output = Vec::with_capacity(size);
        let mut files = Vec::with_capacity(c.external_names.len());
        let mut names = c.external_names.iter().peekable();
        let mut rows = 0u64;
        while let Some(name) = names.next() {
            let tensor = self
                .archive
                .tensor(name)
                .map_err(|e| invalid(&e.to_string()))?;
            let [n, k] = tensor.shape() else {
                return Err(invalid(&format!("{name} is not a matrix")));
            };
            rows = rows
                .checked_add(*n)
                .filter(|x| *x <= *expected_rows)
                .ok_or_else(|| invalid("too many projected rows"))?;
            if k != width {
                return Err(invalid("inconsistent projection input width"));
            }
            files.push(tensor.source_file().to_owned());
            if tensor.dtype() == Dtype::BF16 {
                output.extend_from_slice(tensor.bytes());
                continue;
            }
            let scale_name = format!("{name}_scale");
            if tensor.dtype() != Dtype::F8_E4M3 || names.next() != Some(&scale_name) {
                return Err(invalid(&format!(
                    "{name} must be followed by its E8M0 scale"
                )));
            }
            let scale = self
                .archive
                .tensor(&scale_name)
                .map_err(|e| invalid(&e.to_string()))?;
            if scale.dtype() != Dtype::U8 || scale.shape() != [*n, *k / 32] {
                return Err(invalid(&format!(
                    "{scale_name} has invalid E8M0 group layout"
                )));
            }
            files.push(scale.source_file().to_owned());
            decode(tensor.bytes(), scale.bytes(), &mut output)
                .map_err(|e| invalid(&format!("{name}: {e}")))?;
        }
        if rows != *expected_rows || output.len() != size {
            return Err(invalid("source rows did not fill MXFP8 output matrix"));
        }
        WeightComponentPayload::from_ordered_sources(
            c,
            c.external_names.clone(),
            files,
            c.dimensions.clone(),
            ElementType::Bf16,
            output,
        )
    }
}

fn decode(weight: &[u8], scale: &[u8], out: &mut Vec<u8>) -> Result<(), &'static str> {
    let values = values();
    if scale.len().checked_mul(32) != Some(weight.len()) {
        return Err("expected one E8M0 scale per 32 E4M3 codes");
    }
    for (&code, group) in scale.iter().zip(weight.chunks_exact(32)) {
        if code == 255 {
            return Err("NaN E8M0 scale");
        }
        // E8M0 0 denotes 2^-127; F32 exponent zero instead denotes subnormals.
        let factor = if code == 0 {
            f32::from_bits(1 << 22)
        } else {
            f32::from_bits(u32::from(code) << 23)
        };
        for &v in group {
            let value = values[v as usize] * factor;
            let stored = bf16::from_f32(value);
            if !stored.is_finite() || stored.to_f32() != value {
                return Err("weight is nonfinite or outside the exact BF16 representation");
            }
            out.extend_from_slice(&stored.to_le_bytes());
        }
    }
    Ok(())
}

/// For common unbiased scale exponents every finite E4M3 value has an exact
/// BF16 representation. Validate exceptional exponents with the same numerical
/// rule as the expanded importer, without allocating an expanded matrix.
pub(super) fn validate_compact(weight: &[u8], scales: &[u8]) -> Result<(), &'static str> {
    let values = values();
    if scales.len().checked_mul(32) != Some(weight.len()) {
        return Err("expected one E8M0 scale per 32 E4M3 codes");
    }
    for (&code, group) in scales.iter().zip(weight.chunks_exact(32)) {
        if code == 255 {
            return Err("NaN E8M0 scale");
        }
        // The minimum E4M3 subnormal is 2^-9; the maximum finite exponent is 8.
        // Normal BF16 exponents range from -126 through 127.
        if (10..=246).contains(&code) {
            if group.iter().any(|&v| v & 0x7f == 0x7f) {
                return Err("NaN E4M3 weight");
            }
        } else {
            let factor = if code == 0 {
                f32::from_bits(1 << 22)
            } else {
                f32::from_bits(u32::from(code) << 23)
            };
            for &v in group {
                let x = values[v as usize] * factor;
                let stored = bf16::from_f32(x);
                if !stored.is_finite() || stored.to_f32() != x {
                    return Err("weight is nonfinite or outside the exact BF16 representation");
                }
            }
        }
    }
    Ok(())
}
