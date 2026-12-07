//! Token-derived model inputs use the same per-participant committed history as
//! token embedding. The provider is shared across requests and owns no frontier.
use super::*;
use crate::driver::causal_inputs::InputPort;

pub trait TokenHistoryRows: Send + Sync {
    /// Write consecutive current-token rows in the declared little-endian type.
    fn fill_rows(&self, prior_tokens: &[u32], tokens: &[u32], destination: &mut [u8])
        -> Result<()>;
}

#[derive(Clone)]
pub struct TokenHistoryInput {
    pub(super) spec: CausalTokenInputSpec,
    provider: Arc<dyn TokenHistoryRows>,
}

impl std::fmt::Debug for TokenHistoryInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenHistoryInput")
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl TokenHistoryInput {
    pub fn new(
        value_id: ProgramValueId,
        element_type: ElementType,
        row_dimensions: Vec<u64>,
        provider: Arc<dyn TokenHistoryRows>,
    ) -> Result<Self> {
        let spec = CausalTokenInputSpec {
            value_id,
            element_type,
            row_dimensions,
            storage: CausalTokenInputStorage::Exact,
        };
        spec.row_bytes()?;
        Ok(Self { spec, provider })
    }

    pub(super) fn bytes(&self, rows: usize) -> Result<usize> {
        self.spec
            .row_bytes()?
            .checked_mul(rows)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| FerrumError::config("token-history input size overflows"))
    }
}

#[derive(Debug, Clone)]
pub(super) struct BoundTokenHistoryInput {
    pub(super) input: TokenHistoryInput,
    ports: Vec<InputPort>,
}

impl BoundTokenHistoryInput {
    pub(super) fn resolve(
        executable: &impl ExecutablePlanView,
        input: &TokenHistoryInput,
    ) -> Result<Self> {
        Ok(Self {
            ports: InputPort::resolve(executable, &input.spec)?,
            input: input.clone(),
        })
    }
    pub(super) fn fill(&self, history: &[u32], range: Range<usize>, out: &mut [u8]) -> Result<()> {
        let tokens = history.get(range.clone()).ok_or_else(|| {
            FerrumError::request_validation("token-history input exceeds participant frontier")
        })?;
        if self.input.bytes(tokens.len())? != out.len() {
            return Err(FerrumError::backend(
                "token-history input destination differs from current rows",
            ));
        }
        self.input
            .provider
            .fill_rows(&history[..range.start], tokens, out)
    }

    fn transfer(&self, start: u64, rows: usize) -> Result<(u64, HostTransferLayout)> {
        let offset = start
            .checked_mul(self.input.spec.row_bytes()? as u64)
            .ok_or_else(|| FerrumError::backend("token-history input offset overflows"))?;
        let ty = self.input.spec.element_type;
        let elements = (self.input.bytes(rows)? as u64) / ty.size_bytes();
        let layout = HostTransferLayout::new(ty, elements)
            .map_err(|e| FerrumError::backend(e.to_string()))?;
        Ok((offset, layout))
    }

    pub(super) fn legacy_uploads(
        &self,
        uploads: &mut Vec<SubmissionWaveInputUpload>,
        participant: u32,
        history: &[u32],
        range: Range<usize>,
    ) -> Result<()> {
        let mut bytes = vec![0; self.input.bytes(range.len())?];
        let (offset, layout) = self.transfer(range.start as u64, range.len())?;
        self.fill(history, range, &mut bytes)?;
        let (last, others) = self
            .ports
            .split_last()
            .ok_or_else(|| FerrumError::internal("token-history input lost its consumer"))?;
        let upload = |port: &InputPort, data| {
            SubmissionWaveInputUpload::new(
                port.node.clone(),
                participant,
                port.ordinal,
                offset,
                layout,
                data,
            )
            .map_err(|e| FerrumError::backend(e.to_string()))
        };
        for port in others {
            uploads.push(upload(port, bytes.clone())?);
        }
        uploads.push(upload(last, bytes)?);
        Ok(())
    }

    pub(super) fn managed_uploads(
        &self,
        uploads: &mut Vec<SubmissionWaveInputUpload>,
        participant: u32,
        start: u64,
        rows: usize,
        bytes: &ManagedHostBytes,
    ) -> Result<()> {
        // Admission can narrow a prefill after reserving its initial Host rows.
        let bytes = bytes
            .slice(0..self.input.bytes(rows)?)
            .map_err(|e| FerrumError::backend(e.to_string()))?;
        let (offset, layout) = self.transfer(start, rows)?;
        for port in &self.ports {
            uploads.push(
                SubmissionWaveInputUpload::managed_range(
                    port.node.clone(),
                    participant,
                    port.ordinal,
                    offset,
                    layout,
                    bytes.clone(),
                )
                .map_err(|e| FerrumError::backend(e.to_string()))?,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
