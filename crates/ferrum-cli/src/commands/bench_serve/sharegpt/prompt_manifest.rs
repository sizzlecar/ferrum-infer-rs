use super::{sha256_hex, BenchmarkPhase, FerrumError, PreparedRepeat, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
struct FrozenRequest {
    phase: BenchmarkPhase,
    request_index: u32,
    source_record_index: u64,
    prompt_sha256: String,
    reference_sha256: String,
    input_ids: Vec<u32>,
    server_input_tokens: u32,
    max_tokens: u32,
}

/// The HTTP workload remains chat text. The manifest binds both the original
/// sample and the per-request usage expected after applying the server template.
pub(super) fn verify(path: &Path, repeat: &mut PreparedRepeat) -> Result<()> {
    let bytes = std::fs::read(path).map_err(|e| {
        FerrumError::model(format!(
            "read ShareGPT prompt manifest {}: {e}",
            path.display()
        ))
    })?;
    let records: Vec<FrozenRequest> = serde_json::from_slice(&bytes).map_err(|e| {
        FerrumError::model(format!(
            "parse ShareGPT prompt manifest {}: {e}",
            path.display()
        ))
    })?;
    let [selection] = repeat.evidence.repeats.as_mut_slice() else {
        return Err(FerrumError::internal(
            "expected a single prepared ShareGPT repeat",
        ));
    };
    if records.len() != selection.samples.len() || records.len() != repeat.prompts.len() {
        return Err(FerrumError::model(format!(
            "ShareGPT manifest {} has {} records for {} selected requests",
            path.display(),
            records.len(),
            repeat.prompts.len()
        )));
    }
    for (index, (frozen, sample)) in records.iter().zip(&selection.samples).enumerate() {
        if frozen.phase != sample.phase
            || frozen.request_index != sample.request_index
            || frozen.source_record_index != sample.source_record_index
            || frozen.prompt_sha256 != sample.prompt_sha256
            || frozen.reference_sha256 != sample.assistant_sha256
            || frozen.max_tokens != sample.requested_output_tokens
            || frozen.input_ids.is_empty()
            || frozen.input_ids.len() != frozen.server_input_tokens as usize
        {
            return Err(FerrumError::model(format!("ShareGPT manifest {} differs from the selected request or declared native token count at row {index}",path.display())));
        }
    }
    for (prompt, frozen) in repeat.prompts.iter_mut().zip(&records) {
        prompt.expected_prompt_tokens = Some(frozen.server_input_tokens);
    }
    selection.prompt_manifest_sha256 = Some(sha256_hex(&bytes));
    Ok(())
}
