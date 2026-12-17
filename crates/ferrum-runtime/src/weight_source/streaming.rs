use super::*;

/// Complete component identity and source order for bounded range production.
/// This is metadata, not a complete payload or authority to bypass a weight
/// materializer. Only core's live identity materializer permits passthrough.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightComponentStreamSpec {
    component: WeightComponentSpec,
    source_files: Vec<String>,
    maximum_range_bytes: usize,
    double_buffered: bool,
}

impl WeightComponentStreamSpec {
    pub fn new(
        component: &WeightComponentSpec,
        source_files: Vec<String>,
        maximum_range_bytes: usize,
    ) -> Result<Self, VNextError> {
        let element = component.physical_element_type().size_bytes();
        let full_bytes = component.physical_bytes()?;
        if full_bytes == 0
            || maximum_range_bytes == 0
            || maximum_range_bytes as u64 % element != 0
            || !valid_ordered_sources(component, &component.external_names, &source_files)
        {
            return Err(invalid(
                "streamed component has invalid extent or ordered source metadata",
            ));
        }
        Ok(Self {
            component: component.clone(),
            source_files,
            maximum_range_bytes,
            double_buffered: false,
        })
    }

    /// Declare two independent Host slots within the installation's original
    /// admission. Core may prepare the other slot before the current fence.
    pub fn with_double_buffering(mut self) -> Self {
        self.double_buffered = true;
        self
    }

    pub const fn is_double_buffered(&self) -> bool {
        self.double_buffered
    }

    pub fn component(&self) -> &WeightComponentSpec {
        &self.component
    }

    pub fn source_files(&self) -> &[String] {
        &self.source_files
    }

    pub const fn maximum_range_bytes(&self) -> usize {
        self.maximum_range_bytes
    }
}

/// Core-created request for one positive element-aligned interval in the
/// original complete component. It cannot be constructed from wire metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightComponentRangeRequest {
    spec: WeightComponentStreamSpec,
    offset_bytes: usize,
    length_bytes: usize,
    slot: usize,
}

impl WeightComponentRangeRequest {
    pub(crate) fn new(
        spec: &WeightComponentStreamSpec,
        offset_bytes: usize,
        length_bytes: usize,
    ) -> Result<Self, VNextError> {
        let element = spec.component.physical_element_type().size_bytes();
        let end = offset_bytes
            .checked_add(length_bytes)
            .ok_or_else(|| invalid("streamed component range overflows the host address space"))?;
        if length_bytes == 0
            || offset_bytes as u64 % element != 0
            || length_bytes as u64 % element != 0
            || length_bytes > spec.maximum_range_bytes
            || end as u64 > spec.component.physical_bytes()?
        {
            return Err(invalid(
                "streamed component range is empty, unaligned or out of bounds",
            ));
        }
        Ok(Self {
            spec: spec.clone(),
            offset_bytes,
            length_bytes,
            slot: 0,
        })
    }

    /// At most one prefetched interval, either the contiguous tail or the
    /// first interval of the immediately adjacent, independently proven stream.
    pub(crate) fn following(
        &self,
        adjacent: Option<&WeightComponentStreamSpec>,
        staging_limit: u64,
    ) -> Result<Option<Self>, VNextError> {
        if !self.spec.double_buffered {
            return Ok(None);
        }
        let end = self.offset_bytes + self.length_bytes; // checked at construction
        let (spec, offset) = if end as u64 == self.component().physical_bytes()? {
            let Some(next) = adjacent.filter(|next| next.double_buffered) else {
                return Ok(None);
            };
            (next, 0)
        } else {
            (&self.spec, end)
        };
        let element = spec.component.physical_element_type().size_bytes();
        let remaining = spec.component.physical_bytes()? - offset as u64;
        let length = remaining
            .min(staging_limit)
            .min(spec.maximum_range_bytes as u64);
        let mut next = Self::new(spec, offset, (length - length % element) as usize)?;
        next.slot = 1 - self.slot;
        Ok(Some(next))
    }

    /// Core assigns slot zero for serial streams. A double-buffered source
    /// must prove unique access to this exact slot before writing its bytes.
    pub const fn slot(&self) -> usize {
        self.slot
    }

    pub fn spec(&self) -> &WeightComponentStreamSpec {
        &self.spec
    }

    pub fn component(&self) -> &WeightComponentSpec {
        self.spec.component()
    }

    pub const fn offset_bytes(&self) -> usize {
        self.offset_bytes
    }

    pub const fn length_bytes(&self) -> usize {
        self.length_bytes
    }
}

/// Owned accounted bytes for precisely one requested interval. The full
/// component contract remains in the request; a range is never a full payload.
pub struct WeightComponentRange {
    request: WeightComponentRangeRequest,
    bytes: ManagedHostBytes,
}

impl WeightComponentRange {
    pub fn new(
        request: &WeightComponentRangeRequest,
        bytes: ManagedHostBytes,
    ) -> Result<Self, VNextError> {
        if bytes.class() != HostMemoryClass::WeightBacking
            || bytes.bytes().len() != request.length_bytes
        {
            return Err(invalid(
                "streamed component range has the wrong Host class or length",
            ));
        }
        Ok(Self {
            request: request.clone(),
            bytes,
        })
    }

    pub(crate) fn validate_and_take(
        self,
        expected: &WeightComponentRangeRequest,
        host: &crate::HostMemoryAccount,
    ) -> Result<ManagedHostBytes, VNextError> {
        if &self.request != expected || !host.owns_in_scope(&self.bytes) {
            return Err(invalid(
                "streamed range differs from its request or original Host scope",
            ));
        }
        Ok(self.bytes)
    }
}

fn invalid(reason: &str) -> VNextError {
    VNextError::InvalidExecutionPlan {
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests;
