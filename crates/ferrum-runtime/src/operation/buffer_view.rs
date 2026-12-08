use std::ops::{Deref, Range};
use std::sync::Arc;

use super::super::{
    AllocationLifetime, BatchWorkShape, BufferDescriptor, BufferUsage, DeviceBufferRetention,
    DeviceRuntime, DynamicResourceDemand, DynamicResourceShape, LeasedBufferView,
    LogicalBackingBufferView, LogicalBackingSegmentBinding, NodeWorkContract, ResourceId,
    ResourceTransactionIdentity, VNextError,
};
use super::foundation::invalid_operation;
use super::{DynamicStorageView, ResolvedStorageComponent, ResolvedValueBinding};

/// Immutable operand requirements. All logical offsets and projection axes come
/// from the bound node; size, type, and alignment still come from each live view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PreparedOperandCoverage {
    usage: BufferUsage,
    element_type: super::ElementType,
    alignment_bytes: u64,
    minimum_bytes: u64,
}

impl PreparedOperandCoverage {
    pub(super) fn compile(
        work: &NodeWorkContract,
        binding: &ResolvedValueBinding,
        component: &ResolvedStorageComponent,
        demand: Option<&DynamicResourceDemand>,
        alignment_bytes: u64,
    ) -> Result<Self, VNextError> {
        let invalid = || {
            invalid_operation(format!(
                "resource `{}` differs from its value binding",
                component.resource_id()
            ))
        };
        let end = component
            .offset_bytes()
            .checked_add(component.length_bytes())
            .ok_or_else(|| invalid_operation("bound component range overflows u64"))?;
        if component.length_bytes() == 0
            || alignment_bytes == 0
            || component.offset_bytes() % alignment_bytes != 0
        {
            return Err(invalid());
        }
        let minimum_bytes = match work.token_projection(binding.role(), binding.ordinal()) {
            None => end,
            Some(projection) => {
                let axis = usize::try_from(projection.axis())
                    .map_err(|_| invalid_operation("token projection axis exceeds usize"))?;
                let extent = projection.canonical_extent();
                let stride = component
                    .length_bytes()
                    .checked_div(extent)
                    .filter(|n| *n > 0)
                    .ok_or_else(|| {
                        invalid_operation("token projection has zero canonical extent")
                    })?;
                if binding.usage() != BufferUsage::Activations
                    || component.offset_bytes() != 0
                    || component.length_bytes() % extent != 0
                    || usize::try_from(projection.rank()).ok()
                        != Some(binding.tensor().dimensions().len())
                    || binding.tensor().dimensions().get(axis) != Some(&extent)
                    || !matches!(demand, Some(DynamicResourceDemand::Tokens { bytes_per_token, .. }) if *bytes_per_token == stride)
                {
                    return Err(invalid());
                }
                stride
            }
        };
        Ok(Self {
            usage: binding.usage(),
            element_type: component.element_type(),
            alignment_bytes,
            minimum_bytes,
        })
    }

    pub(super) fn include(&mut self, other: Self) -> Result<(), VNextError> {
        if self.usage != other.usage
            || self.element_type != other.element_type
            || self.alignment_bytes != other.alignment_bytes
        {
            return Err(invalid_operation(
                "aliased value components disagree on their physical resource contract",
            ));
        }
        self.minimum_bytes = self.minimum_bytes.max(other.minimum_bytes);
        Ok(())
    }

    pub(super) fn validate(&self, descriptor: &BufferDescriptor) -> Result<(), VNextError> {
        if descriptor.usage != self.usage
            || descriptor.element_type != self.element_type
            || descriptor.alignment_bytes < self.alignment_bytes
            || descriptor.alignment_bytes % self.alignment_bytes != 0
            || descriptor.size_bytes < self.minimum_bytes
        {
            return Err(invalid_operation(format!(
                "resource `{}` differs from its value binding",
                descriptor.resource_id
            )));
        }
        Ok(())
    }

    pub(super) fn minimum_bytes(self) -> u64 {
        self.minimum_bytes
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepParticipantRangeCoordinates {
    SourceToken,
    ParticipantLocal,
}

/// Maps source-token coordinates used by product input uploads into shared
/// Step backing. Fixed participant values already use local coordinates.
pub(crate) fn translate_step_participant_upload_range(
    demand: &DynamicResourceDemand,
    work_shape: &BatchWorkShape,
    participant_index: usize,
    semantic_range: Range<u64>,
) -> Result<Range<u64>, VNextError> {
    translate_step_participant_range(
        demand,
        work_shape,
        participant_index,
        semantic_range,
        StepParticipantRangeCoordinates::SourceToken,
    )
}

/// Maps participant-local completion coordinates into shared Step backing.
pub(crate) fn translate_step_participant_readback_range(
    demand: &DynamicResourceDemand,
    work_shape: &BatchWorkShape,
    participant_index: usize,
    semantic_range: Range<u64>,
) -> Result<Range<u64>, VNextError> {
    translate_step_participant_range(
        demand,
        work_shape,
        participant_index,
        semantic_range,
        StepParticipantRangeCoordinates::ParticipantLocal,
    )
}

/// Converts one provider-visible packed token range back into the
/// participant-local coordinates required by completion readback requests.
/// The inverse is explicit so a packed range cannot be projected twice.
pub(crate) fn packed_step_token_range_to_participant_local_readback(
    demand: &DynamicResourceDemand,
    work_shape: &BatchWorkShape,
    participant_index: usize,
    packed_range: Range<u64>,
) -> Result<Range<u64>, VNextError> {
    if packed_range.start >= packed_range.end {
        return Err(invalid_operation(
            "packed participant token readback range is empty",
        ));
    }
    let token_range = work_shape
        .participant_token_ranges()?
        .get(participant_index)
        .ok_or_else(|| invalid_operation("packed participant token readback is out of range"))?;
    let DynamicResourceDemand::Tokens {
        bytes_per_token,
        maximum_tokens,
    } = demand
    else {
        return Err(invalid_operation(
            "packed participant token readback requires token demand",
        ));
    };
    if work_shape.immediate_tokens()? > *maximum_tokens {
        return Err(invalid_operation(
            "packed participant token readback exceeds its planned ceiling",
        ));
    }
    let participant_start = token_range
        .immediate_token_range()
        .start
        .checked_mul(*bytes_per_token)
        .ok_or_else(|| invalid_operation("packed participant token offset overflows u64"))?;
    let participant_end = token_range
        .immediate_token_range()
        .end
        .checked_mul(*bytes_per_token)
        .ok_or_else(|| invalid_operation("packed participant token range overflows u64"))?;
    if packed_range.start < participant_start || packed_range.end > participant_end {
        return Err(invalid_operation(
            "packed participant token readback is outside its immediate span",
        ));
    }
    Ok(packed_range.start - participant_start..packed_range.end - participant_start)
}

fn translate_step_participant_range(
    demand: &DynamicResourceDemand,
    work_shape: &BatchWorkShape,
    participant_index: usize,
    semantic_range: Range<u64>,
    coordinates: StepParticipantRangeCoordinates,
) -> Result<Range<u64>, VNextError> {
    if semantic_range.start >= semantic_range.end {
        return Err(invalid_operation(
            "participant resource projection has an empty semantic range",
        ));
    }
    if work_shape.resource_work().is_tensor() {
        return match demand {
            DynamicResourceDemand::Fixed { bytes }
                if participant_index == 0 && semantic_range.end <= *bytes =>
            {
                Ok(semantic_range)
            }
            _ => Err(invalid_operation(
                "tensor projection requires the exact singleton fixed backing range",
            )),
        };
    }
    if participant_index >= work_shape.participant_token_ranges()?.len() {
        return Err(invalid_operation(
            "participant resource projection is out of range",
        ));
    }
    match demand {
        DynamicResourceDemand::ActualSequences {
            bytes_per_sequence,
            maximum_sequences,
        } => {
            if work_shape.immediate_sequences() > *maximum_sequences
                || semantic_range.end > *bytes_per_sequence
            {
                return Err(invalid_operation(
                    "participant fixed resource projection exceeds its planned stride",
                ));
            }
            let base = bytes_per_sequence
                .checked_mul(u64::try_from(participant_index).map_err(|_| {
                    invalid_operation("participant resource projection exceeds u64")
                })?)
                .ok_or_else(|| {
                    invalid_operation("participant fixed resource projection overflows u64")
                })?;
            let translated_start = base
                .checked_add(semantic_range.start)
                .ok_or_else(|| invalid_operation("participant fixed range overflows u64"))?;
            let translated_end = base
                .checked_add(semantic_range.end)
                .ok_or_else(|| invalid_operation("participant fixed range overflows u64"))?;
            Ok(translated_start..translated_end)
        }
        DynamicResourceDemand::Tokens {
            bytes_per_token,
            maximum_tokens,
        } => {
            if work_shape.immediate_tokens()? > *maximum_tokens {
                return Err(invalid_operation(
                    "participant token resource projection exceeds its planned ceiling",
                ));
            }
            let token_range = &work_shape.participant_token_ranges()?[participant_index];
            let source = token_range.source_token_range();
            let packed = token_range.immediate_token_range();
            let source_start = source
                .start
                .checked_mul(*bytes_per_token)
                .ok_or_else(|| invalid_operation("source token byte offset overflows u64"))?;
            let source_end = source
                .end
                .checked_mul(*bytes_per_token)
                .ok_or_else(|| invalid_operation("source token byte range overflows u64"))?;
            let packed_start = packed
                .start
                .checked_mul(*bytes_per_token)
                .ok_or_else(|| invalid_operation("packed token byte offset overflows u64"))?;
            let relative_range = match coordinates {
                StepParticipantRangeCoordinates::SourceToken => {
                    if semantic_range.start < source_start || semantic_range.end > source_end {
                        return Err(invalid_operation(
                            "participant token resource projection is outside its source span",
                        ));
                    }
                    semantic_range.start - source_start..semantic_range.end - source_start
                }
                StepParticipantRangeCoordinates::ParticipantLocal => {
                    let span_bytes = source_end - source_start;
                    if semantic_range.end > span_bytes {
                        return Err(invalid_operation(
                            "participant token readback exceeds its immediate span",
                        ));
                    }
                    semantic_range
                }
            };
            let translated_start = packed_start
                .checked_add(relative_range.start)
                .ok_or_else(|| invalid_operation("packed token projection overflows u64"))?;
            let translated_end = translated_start
                .checked_add(relative_range.end - relative_range.start)
                .ok_or_else(|| invalid_operation("packed token range overflows u64"))?;
            Ok(translated_start..translated_end)
        }
        // Fixed/page-shaped internal activations are batch-wide resources. The
        // planner gives product-fixed I/O an ActualSequences demand, so only
        // that typed demand is participant-local here.
        _ => Ok(semantic_range),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperationBufferStorageKind {
    StaticContiguous,
    DynamicContiguous,
    DynamicPaged,
}

enum OperationBufferSource<'a, B> {
    Static {
        view: LeasedBufferView<'a, B>,
        retention: DeviceBufferRetention,
    },
    Backing(OperationBacking<'a, B>),
}

/// Shared only by participants of one invocation construction. This is not
/// cached authority: every consumer revalidates the live pool before receiving it.
pub(crate) enum OperationBacking<'a, B> {
    Owned(LogicalBackingBufferView<'a, B>),
    Shared(Arc<LogicalBackingBufferView<'a, B>>),
}

impl<'a, B> From<LogicalBackingBufferView<'a, B>> for OperationBacking<'a, B> {
    fn from(view: LogicalBackingBufferView<'a, B>) -> Self {
        Self::Owned(view)
    }
}
impl<'a, B> Deref for OperationBacking<'a, B> {
    type Target = LogicalBackingBufferView<'a, B>;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Owned(view) => view,
            Self::Shared(view) => view,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OperationBufferCoverage {
    Exact,
    /// The operation sees an exact logical prefix while resource authority
    /// retains wider physical capacity for a frontier or reusable bucket.
    BackingWindow {
        offset_bytes: u64,
    },
}

enum OperationRegionSource<'a, B> {
    Contiguous {
        buffer: &'a B,
        physical_base_offset_bytes: u64,
        retention: DeviceBufferRetention,
    },
    Paged {
        bindings: &'a [LogicalBackingSegmentBinding<B>],
        logical_origin_bytes: u64,
    },
}

mod copy;

/// A checked logical range translated to physical device-buffer regions.
/// Dynamic buffers never expose an arena buffer without its physical offsets.
pub struct OperationBufferRegions<'a, B> {
    storage_kind: OperationBufferStorageKind,
    logical_offset_bytes: u64,
    logical_length_bytes: u64,
    source: OperationRegionSource<'a, B>,
}

impl<'a, B> OperationBufferRegions<'a, B> {
    pub const fn storage_kind(&self) -> OperationBufferStorageKind {
        self.storage_kind
    }

    pub const fn logical_offset_bytes(&self) -> u64 {
        self.logical_offset_bytes
    }

    pub const fn logical_length_bytes(&self) -> u64 {
        self.logical_length_bytes
    }

    /// Transfer the retained owner to a command that accepts one physical range.
    /// A subrange of paged storage is eligible if it lies within one segment.
    pub fn into_single_physical_range(
        self,
    ) -> Result<(&'a B, std::ops::Range<u64>, DeviceBufferRetention), VNextError> {
        let (buffer, offset, retention) = match self.source {
            OperationRegionSource::Contiguous {
                buffer,
                physical_base_offset_bytes,
                retention,
            } => {
                let offset = physical_base_offset_bytes
                    .checked_add(self.logical_offset_bytes)
                    .ok_or_else(|| invalid_operation("physical buffer offset overflows u64"))?;
                (buffer, offset, retention)
            }
            OperationRegionSource::Paged { .. } => {
                let mut regions = self.iter();
                let region = regions
                    .next()
                    .ok_or_else(|| invalid_operation("logical range has no physical region"))?;
                if regions.next().is_some() || region.length_bytes != self.logical_length_bytes {
                    return Err(invalid_operation(
                        "logical range spans multiple physical regions",
                    ));
                }
                (
                    region.buffer,
                    region.physical_offset_bytes,
                    region.retention,
                )
            }
        };
        let end = offset
            .checked_add(self.logical_length_bytes)
            .ok_or_else(|| invalid_operation("physical buffer range overflows u64"))?;
        Ok((buffer, offset..end, retention))
    }

    pub fn iter(&self) -> OperationBufferRegionIter<'a, B> {
        let logical_end_bytes = self
            .logical_offset_bytes
            .checked_add(self.logical_length_bytes)
            .expect("validated operation logical range does not overflow");
        match &self.source {
            OperationRegionSource::Contiguous {
                buffer,
                physical_base_offset_bytes,
                retention,
            } => OperationBufferRegionIter {
                state: OperationBufferRegionIterState::Contiguous(Some(OperationPhysicalRegion {
                    buffer: *buffer,
                    logical_offset_bytes: self.logical_offset_bytes,
                    physical_offset_bytes: physical_base_offset_bytes
                        .checked_add(self.logical_offset_bytes)
                        .expect("validated contiguous physical range does not overflow"),
                    length_bytes: self.logical_length_bytes,
                    retention: retention.clone(),
                })),
            },
            OperationRegionSource::Paged {
                bindings,
                logical_origin_bytes,
            } => OperationBufferRegionIter {
                state: OperationBufferRegionIterState::Paged {
                    bindings: *bindings,
                    logical_origin_bytes: *logical_origin_bytes,
                    requested_start_bytes: logical_origin_bytes
                        .checked_add(self.logical_offset_bytes)
                        .expect("validated paged window start does not overflow"),
                    requested_end_bytes: logical_origin_bytes
                        .checked_add(logical_end_bytes)
                        .expect("validated paged window end does not overflow"),
                    next_segment: 0,
                    next_segment_logical_offset_bytes: 0,
                },
            },
        }
    }
}

/// One indivisible physical region. The buffer reference is intentionally
/// returned only together with the physical byte range.
pub struct OperationPhysicalRegion<'a, B> {
    buffer: &'a B,
    logical_offset_bytes: u64,
    physical_offset_bytes: u64,
    length_bytes: u64,
    retention: DeviceBufferRetention,
}

impl<'a, B> OperationPhysicalRegion<'a, B> {
    pub const fn logical_offset_bytes(&self) -> u64 {
        self.logical_offset_bytes
    }

    pub const fn length_bytes(&self) -> u64 {
        self.length_bytes
    }

    pub fn buffer_and_physical_range(
        &self,
    ) -> (&'a B, std::ops::Range<u64>, DeviceBufferRetention) {
        (
            self.buffer,
            self.physical_offset_bytes
                ..self
                    .physical_offset_bytes
                    .checked_add(self.length_bytes)
                    .expect("validated physical region does not overflow"),
            self.retention.clone(),
        )
    }
}

pub struct OperationBufferRegionIter<'a, B> {
    state: OperationBufferRegionIterState<'a, B>,
}

enum OperationBufferRegionIterState<'a, B> {
    Contiguous(Option<OperationPhysicalRegion<'a, B>>),
    Paged {
        bindings: &'a [LogicalBackingSegmentBinding<B>],
        logical_origin_bytes: u64,
        requested_start_bytes: u64,
        requested_end_bytes: u64,
        next_segment: usize,
        next_segment_logical_offset_bytes: u64,
    },
}

impl<'a, B> Iterator for OperationBufferRegionIter<'a, B> {
    type Item = OperationPhysicalRegion<'a, B>;

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.state {
            OperationBufferRegionIterState::Contiguous(region) => region.take(),
            OperationBufferRegionIterState::Paged {
                bindings,
                logical_origin_bytes,
                requested_start_bytes,
                requested_end_bytes,
                next_segment,
                next_segment_logical_offset_bytes,
            } => {
                while let Some(binding) = bindings.get(*next_segment) {
                    *next_segment += 1;
                    let (segment_logical_end, region) = translate_paged_segment(
                        binding.buffer(),
                        binding.retention(),
                        binding.segment().offset_bytes(),
                        binding.segment().length_bytes(),
                        *next_segment_logical_offset_bytes,
                        *requested_start_bytes,
                        *requested_end_bytes,
                    );
                    *next_segment_logical_offset_bytes = segment_logical_end;
                    if let Some(mut region) = region {
                        region.logical_offset_bytes = region
                            .logical_offset_bytes
                            .checked_sub(*logical_origin_bytes)
                            .expect("paged region is inside its validated backing window");
                        return Some(region);
                    }
                }
                None
            }
        }
    }
}

fn translate_paged_segment<'a, B>(
    buffer: &'a B,
    retention: DeviceBufferRetention,
    physical_offset_bytes: u64,
    length_bytes: u64,
    logical_start_bytes: u64,
    requested_start_bytes: u64,
    requested_end_bytes: u64,
) -> (u64, Option<OperationPhysicalRegion<'a, B>>) {
    let logical_end_bytes = logical_start_bytes
        .checked_add(length_bytes)
        .expect("validated backing segments do not overflow");
    let translated_start = logical_start_bytes.max(requested_start_bytes);
    let translated_end = logical_end_bytes.min(requested_end_bytes);
    let region = (translated_start < translated_end).then(|| OperationPhysicalRegion {
        buffer,
        logical_offset_bytes: translated_start,
        physical_offset_bytes: physical_offset_bytes
            .checked_add(translated_start - logical_start_bytes)
            .expect("validated paged physical range does not overflow"),
        length_bytes: translated_end - translated_start,
        retention,
    });
    (logical_end_bytes, region)
}

const fn operation_storage_kind(view: DynamicStorageView) -> OperationBufferStorageKind {
    match view {
        DynamicStorageView::Contiguous => OperationBufferStorageKind::DynamicContiguous,
        DynamicStorageView::PagedRegions { .. } => OperationBufferStorageKind::DynamicPaged,
    }
}

fn validate_dynamic_binding_layout(
    storage_kind: OperationBufferStorageKind,
    logical_size_bytes: u64,
    mut binding_lengths: impl ExactSizeIterator<Item = u64>,
    coverage: OperationBufferCoverage,
) -> Result<(), VNextError> {
    let binding_count = binding_lengths.len();
    let covered = binding_lengths.try_fold(0_u64, |total, length_bytes| {
        total
            .checked_add(length_bytes)
            .ok_or_else(|| invalid_operation("backing segment coverage overflows u64"))
    })?;
    validate_dynamic_binding_coverage(
        storage_kind,
        logical_size_bytes,
        binding_count,
        covered,
        coverage,
    )
}

fn validate_dynamic_binding_coverage(
    storage_kind: OperationBufferStorageKind,
    logical_size_bytes: u64,
    binding_count: usize,
    covered: u64,
    coverage: OperationBufferCoverage,
) -> Result<(), VNextError> {
    if storage_kind == OperationBufferStorageKind::StaticContiguous {
        return Err(invalid_operation(
            "dynamic backing cannot claim static storage kind",
        ));
    }
    if binding_count == 0 {
        return Err(invalid_operation(
            "dynamic backing has no physical segment binding",
        ));
    }
    if storage_kind == OperationBufferStorageKind::DynamicContiguous && binding_count != 1 {
        return Err(invalid_operation(
            "contiguous dynamic storage requires one physical segment binding",
        ));
    }
    let window_offset = match coverage {
        OperationBufferCoverage::Exact => 0,
        OperationBufferCoverage::BackingWindow { offset_bytes } => offset_bytes,
    };
    let required_end = window_offset
        .checked_add(logical_size_bytes)
        .ok_or_else(|| invalid_operation("operation backing window overflows u64"))?;
    if covered < required_end
        || (coverage == OperationBufferCoverage::Exact && covered != logical_size_bytes)
    {
        return Err(invalid_operation(
            "dynamic backing segments do not cover the operation's exact logical view",
        ));
    }
    Ok(())
}

pub(super) fn sequence_execution_shape(
    committed: DynamicResourceShape,
    source_end_tokens: u64,
) -> Result<DynamicResourceShape, VNextError> {
    if committed.sequences() != 1
        || source_end_tokens == 0
        || source_end_tokens > committed.tokens()?
    {
        return Err(invalid_operation(
            "sequence operation frontier is empty or exceeds committed backing",
        ));
    }
    Ok(DynamicResourceShape::from_validated(
        1,
        source_end_tokens,
        committed.pages()?,
    ))
}

pub struct OperationBufferView<'a, B> {
    descriptor: BufferDescriptor,
    source: OperationBufferSource<'a, B>,
    coverage: OperationBufferCoverage,
    allocation_lifetime: AllocationLifetime,
    packed_batch_coordinates: bool,
}

impl<'a, B> OperationBufferView<'a, B> {
    #[cfg(test)]
    pub(super) fn shared_backing(&self) -> Option<&Arc<LogicalBackingBufferView<'a, B>>> {
        match &self.source {
            OperationBufferSource::Backing(OperationBacking::Shared(view)) => Some(view),
            _ => None,
        }
    }

    pub(super) fn from_static(
        view: LeasedBufferView<'a, B>,
        retention: DeviceBufferRetention,
    ) -> Self {
        Self {
            descriptor: view.committed_descriptor().clone(),
            source: OperationBufferSource::Static { view, retention },
            coverage: OperationBufferCoverage::Exact,
            allocation_lifetime: AllocationLifetime::Plan,
            packed_batch_coordinates: false,
        }
    }

    pub(super) fn from_backing_exact(
        descriptor: BufferDescriptor,
        backing: impl Into<OperationBacking<'a, B>>,
        allocation_lifetime: AllocationLifetime,
    ) -> Self {
        Self::from_backing(
            descriptor,
            backing,
            OperationBufferCoverage::Exact,
            allocation_lifetime,
        )
    }

    pub(crate) fn from_backing_prefix(
        descriptor: BufferDescriptor,
        backing: impl Into<OperationBacking<'a, B>>,
        allocation_lifetime: AllocationLifetime,
    ) -> Self {
        Self::from_backing(
            descriptor,
            backing,
            OperationBufferCoverage::BackingWindow { offset_bytes: 0 },
            allocation_lifetime,
        )
    }

    pub(super) fn from_backing_window(
        descriptor: BufferDescriptor,
        backing: impl Into<OperationBacking<'a, B>>,
        offset_bytes: u64,
        allocation_lifetime: AllocationLifetime,
    ) -> Self {
        Self::from_backing(
            descriptor,
            backing,
            OperationBufferCoverage::BackingWindow { offset_bytes },
            allocation_lifetime,
        )
    }

    fn from_backing(
        descriptor: BufferDescriptor,
        backing: impl Into<OperationBacking<'a, B>>,
        coverage: OperationBufferCoverage,
        allocation_lifetime: AllocationLifetime,
    ) -> Self {
        Self {
            descriptor,
            source: OperationBufferSource::Backing(backing.into()),
            coverage,
            allocation_lifetime,
            packed_batch_coordinates: false,
        }
    }

    pub(super) fn with_packed_batch_coordinates(mut self, packed: bool) -> Self {
        self.packed_batch_coordinates = packed;
        self
    }

    /// Checks the complete current view without constructing temporary physical
    /// regions just to count their lengths. Every backing segment is checked,
    /// including pages outside this participant's logical window. The caller
    /// borrows this view only; no successful validation is retained across waves.
    pub(super) fn validate_full_runtime_coverage<R>(
        &self,
        runtime: &R,
        expected_static_identity: Option<&ResourceTransactionIdentity>,
    ) -> Result<(), VNextError>
    where
        R: DeviceRuntime<Buffer = B>,
    {
        match &self.source {
            OperationBufferSource::Static { view, .. } => {
                let actual = runtime.buffer_descriptor(view.buffer());
                if Some(view.identity()) != expected_static_identity
                    || &actual != view.committed_descriptor()
                    || view.generation() == 0
                {
                    return Err(invalid_operation(format!(
                        "runtime descriptor differs from committed static resource `{}`",
                        self.resource_id()
                    )));
                }
            }
            OperationBufferSource::Backing(backing) => {
                let bindings = backing.segment_bindings();
                let invalid_backing = || {
                    invalid_operation(format!(
                        "runtime descriptor differs from a committed backing chunk for `{}`",
                        self.resource_id()
                    ))
                };
                let mut evidence = backing.committed_evidence_segments();
                let mut covered = 0_u64;
                for binding in bindings {
                    let segment = evidence.next().ok_or_else(&invalid_backing)?;
                    let actual = runtime.buffer_descriptor(binding.buffer());
                    if binding.segment() != segment
                        || binding.chunk() != segment.chunk()
                        || &actual != binding.descriptor()
                        || segment
                            .offset_bytes()
                            .checked_add(segment.length_bytes())
                            .is_none_or(|end| end > actual.size_bytes)
                    {
                        return Err(invalid_backing());
                    }
                    covered = covered.checked_add(segment.length_bytes()).ok_or_else(|| {
                        invalid_operation("backing segment coverage overflows u64")
                    })?;
                }
                if bindings.is_empty() || evidence.next().is_some() {
                    return Err(invalid_backing());
                }
                // Exact mappings concatenate to precisely the logical extent;
                // prefix/window mappings must contain the entire logical range.
                // Together with the per-segment physical bounds above this is
                // the same coverage proof as translating and summing regions.
                validate_dynamic_binding_coverage(
                    operation_storage_kind(backing.storage_profile().view()),
                    self.descriptor.size_bytes,
                    bindings.len(),
                    covered,
                    self.coverage,
                )?;
            }
        }
        if self.descriptor.size_bytes == 0 {
            return Err(invalid_operation(
                "operation logical buffer range is empty or outside its resource",
            ));
        }
        Ok(())
    }

    // Keep the previous complete coverage algorithm as the test reference.
    #[cfg(test)]
    pub(super) fn validate_runtime<R>(
        &self,
        runtime: &R,
        expected_static_identity: Option<&ResourceTransactionIdentity>,
    ) -> Result<(), VNextError>
    where
        R: DeviceRuntime<Buffer = B>,
    {
        match &self.source {
            OperationBufferSource::Static { view, .. } => {
                let actual = runtime.buffer_descriptor(view.buffer());
                if Some(view.identity()) != expected_static_identity
                    || &actual != view.committed_descriptor()
                    || view.generation() == 0
                {
                    return Err(invalid_operation(format!(
                        "runtime descriptor differs from committed static resource `{}`",
                        self.resource_id()
                    )));
                }
            }
            OperationBufferSource::Backing(backing_view) => {
                let bindings = backing_view.segment_bindings();
                if bindings.is_empty()
                    || bindings.len() != backing_view.committed_evidence_segments().count()
                    || bindings
                        .iter()
                        .zip(backing_view.committed_evidence_segments())
                        .any(|(binding, evidence)| {
                            let actual = runtime.buffer_descriptor(binding.buffer());
                            binding.segment() != evidence
                                || binding.chunk() != evidence.chunk()
                                || &actual != binding.descriptor()
                                || binding
                                    .segment()
                                    .offset_bytes()
                                    .checked_add(binding.segment().length_bytes())
                                    .is_none_or(|end| end > binding.descriptor().size_bytes)
                        })
                {
                    return Err(invalid_operation(format!(
                        "runtime descriptor differs from a committed backing chunk for `{}`",
                        self.resource_id()
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn resource_id(&self) -> &ResourceId {
        &self.descriptor.resource_id
    }

    pub fn descriptor(&self) -> &BufferDescriptor {
        &self.descriptor
    }

    pub const fn allocation_lifetime(&self) -> AllocationLifetime {
        self.allocation_lifetime
    }

    pub const fn uses_packed_batch_coordinates(&self) -> bool {
        self.packed_batch_coordinates
    }

    pub fn storage_kind(&self) -> OperationBufferStorageKind {
        match &self.source {
            OperationBufferSource::Static { .. } => OperationBufferStorageKind::StaticContiguous,
            OperationBufferSource::Backing(view) => {
                operation_storage_kind(view.storage_profile().view())
            }
        }
    }

    pub(super) fn retained_dependency_range(
        &self,
        offset: u64,
        length: u64,
    ) -> Result<
        (
            super::retained_dependency::RetainedPlanDependencyRange,
            DeviceBufferRetention,
        ),
        VNextError,
    > {
        super::retained_dependency::checked_range(offset, length, self.descriptor.size_bytes)?;
        let OperationBufferSource::Static { view, retention } = &self.source else {
            return Err(invalid_operation(
                "retained dependency requires a committed static Plan lease",
            ));
        };
        if view.generation() == 0
            || retention.reusable_address_scope() != Some(crate::DeviceReusableAddressScope::Plan)
        {
            return Err(invalid_operation(
                "retained dependency has no live Plan generation",
            ));
        }
        Ok((
            super::retained_dependency::RetainedPlanDependencyRange {
                descriptor: self.descriptor.clone(),
                transaction: view.identity().clone(),
                generation: view.generation(),
                offset,
                length,
            },
            retention.clone(),
        ))
    }

    pub fn translate(
        &self,
        logical_offset_bytes: u64,
        logical_length_bytes: u64,
    ) -> Result<OperationBufferRegions<'_, B>, VNextError> {
        let logical_end_bytes = logical_offset_bytes
            .checked_add(logical_length_bytes)
            .ok_or_else(|| invalid_operation("operation logical buffer range overflows u64"))?;
        if logical_length_bytes == 0 || logical_end_bytes > self.descriptor.size_bytes {
            return Err(invalid_operation(
                "operation logical buffer range is empty or outside its resource",
            ));
        }
        match &self.source {
            OperationBufferSource::Static { view, retention } => Ok(OperationBufferRegions {
                storage_kind: OperationBufferStorageKind::StaticContiguous,
                logical_offset_bytes,
                logical_length_bytes,
                source: OperationRegionSource::Contiguous {
                    buffer: view.buffer(),
                    physical_base_offset_bytes: 0,
                    retention: retention.clone(),
                },
            }),
            OperationBufferSource::Backing(view) => {
                let bindings = view.segment_bindings();
                if bindings.len() != view.committed_evidence_segments().count()
                    || bindings.iter().zip(view.committed_evidence_segments()).any(
                        |(binding, segment)| {
                            binding.segment() != segment || binding.chunk() != segment.chunk()
                        },
                    )
                {
                    return Err(invalid_operation(
                        "dynamic backing bindings differ from committed segment evidence",
                    ));
                }
                let storage_kind = operation_storage_kind(view.storage_profile().view());
                let backing_window_offset = match self.coverage {
                    OperationBufferCoverage::Exact => 0,
                    OperationBufferCoverage::BackingWindow { offset_bytes } => offset_bytes,
                };
                validate_dynamic_binding_layout(
                    storage_kind,
                    self.descriptor.size_bytes,
                    bindings
                        .iter()
                        .map(|binding| binding.segment().length_bytes()),
                    self.coverage,
                )?;
                let source = match storage_kind {
                    OperationBufferStorageKind::DynamicContiguous => {
                        let binding = &bindings[0];
                        OperationRegionSource::Contiguous {
                            buffer: binding.buffer(),
                            physical_base_offset_bytes: binding
                                .segment()
                                .offset_bytes()
                                .checked_add(backing_window_offset)
                                .ok_or_else(|| {
                                    invalid_operation(
                                        "participant backing physical offset overflows u64",
                                    )
                                })?,
                            retention: binding.retention(),
                        }
                    }
                    OperationBufferStorageKind::DynamicPaged => OperationRegionSource::Paged {
                        bindings,
                        logical_origin_bytes: backing_window_offset,
                    },
                    OperationBufferStorageKind::StaticContiguous => unreachable!(
                        "dynamic storage kind was validated before region construction"
                    ),
                };
                Ok(OperationBufferRegions {
                    storage_kind,
                    logical_offset_bytes,
                    logical_length_bytes,
                    source,
                })
            }
        }
    }
}

#[cfg(test)]
mod operation_buffer_region_tests {
    use super::{
        packed_step_token_range_to_participant_local_readback, sequence_execution_shape,
        translate_paged_segment, translate_step_participant_readback_range,
        translate_step_participant_upload_range, validate_dynamic_binding_layout,
        OperationBufferCoverage, OperationBufferRegions, OperationBufferStorageKind,
        OperationRegionSource, PreparedOperandCoverage,
    };
    use crate::{
        AliasPolicy, BatchWorkShape, BufferDescriptor, BufferUsage, DeviceBufferRetention,
        DynamicResourceDemand, DynamicResourceShape, ElementType, NodeWorkContract, ProgramValueId,
        ResolvedTensorLayout, ResolvedTensorSpec, ResolvedValueBinding, ResolvedValueRole,
        ResolvedValueStorage, ResourceId, TensorAccess, TokenSpanWork,
    };
    use std::sync::atomic::Ordering;
    use std::sync::Arc;

    #[test]
    fn token_projection_validates_runtime_view_instead_of_canonical_extent() {
        let resource_id = ResourceId::new("resource.activation.token-ids").unwrap();
        let binding = ResolvedValueBinding::new(
            ProgramValueId::new("value.input.token-ids").unwrap(),
            ResolvedValueRole::Input,
            0,
            ResolvedTensorSpec::new(
                vec![128],
                ElementType::U32,
                ResolvedTensorLayout::Contiguous,
            )
            .unwrap(),
            TensorAccess::Read,
            AliasPolicy::NoAlias,
            BufferUsage::Activations,
            None,
            ResolvedValueStorage::single(resource_id.clone(), 0, 512, ElementType::U32).unwrap(),
        )
        .unwrap();
        let work: NodeWorkContract = serde_json::from_value(serde_json::json!({
            "tokens": {
                "source": {
                    "value_id": "value.input.token-ids",
                    "role": "input",
                    "ordinal": 0,
                    "axis": 0,
                    "rank": 1,
                    "canonical_extent": 128
                },
                "projections": [{
                    "value_id": "value.input.token-ids",
                    "role": "input",
                    "ordinal": 0,
                    "axis": 0,
                    "rank": 1,
                    "canonical_extent": 128
                }]
            }
        }))
        .unwrap();
        let descriptor = BufferDescriptor {
            resource_id,
            size_bytes: 160,
            alignment_bytes: 16,
            usage: BufferUsage::Activations,
            element_type: ElementType::U32,
        };
        let component = &binding.storage().components()[0];
        let demand = DynamicResourceDemand::tokens(4, 128).unwrap();

        let projected =
            PreparedOperandCoverage::compile(&work, &binding, component, Some(&demand), 16)
                .unwrap();
        assert_eq!(projected.minimum_bytes(), 4);
        assert!(projected.validate(&descriptor).is_ok());
        let unprojected = PreparedOperandCoverage::compile(
            &NodeWorkContract::Fixed,
            &binding,
            component,
            Some(&demand),
            16,
        )
        .unwrap();
        assert!(unprojected.validate(&descriptor).is_err());
        let mut shared = projected;
        shared.include(unprojected).unwrap();
        assert_eq!(shared.minimum_bytes(), 512);
        assert!(shared.validate(&descriptor).is_err());
        let mut larger = descriptor.clone();
        larger.size_bytes = 512;
        assert!(shared.validate(&larger).is_ok());
        larger.alignment_bytes = 8;
        assert!(shared.validate(&larger).is_err());
        assert!(shared
            .include(PreparedOperandCoverage {
                element_type: ElementType::F32,
                ..projected
            })
            .is_err());
        assert!(PreparedOperandCoverage::compile(
            &work,
            &binding,
            component,
            Some(&DynamicResourceDemand::tokens(8, 128).unwrap()),
            16
        )
        .is_err());
    }

    #[test]
    fn paged_translation_uses_each_chunks_exact_buffer() {
        struct MockBinding<'a> {
            buffer: &'a u8,
            physical_offset_bytes: u64,
            length_bytes: u64,
        }

        let first_buffer = 7_u8;
        let second_buffer = 11_u8;
        let bindings = [
            MockBinding {
                buffer: &first_buffer,
                physical_offset_bytes: 64,
                length_bytes: 8,
            },
            MockBinding {
                buffer: &second_buffer,
                physical_offset_bytes: 200,
                length_bytes: 12,
            },
        ];
        let mut next_logical_offset = 0;
        let translated = bindings
            .iter()
            .filter_map(|binding| {
                let (logical_end, region) = translate_paged_segment(
                    binding.buffer,
                    DeviceBufferRetention::plan(Arc::new(())),
                    binding.physical_offset_bytes,
                    binding.length_bytes,
                    next_logical_offset,
                    6,
                    16,
                );
                next_logical_offset = logical_end;
                region
            })
            .collect::<Vec<_>>();

        assert_eq!(translated.len(), 2);
        let (first, first_physical, _first_retention) = translated[0].buffer_and_physical_range();
        assert!(std::ptr::eq(first, &first_buffer));
        assert_eq!(translated[0].logical_offset_bytes(), 6);
        assert_eq!(first_physical, 70..72);
        let (second, second_physical, _second_retention) =
            translated[1].buffer_and_physical_range();
        assert!(std::ptr::eq(second, &second_buffer));
        assert_eq!(translated[1].logical_offset_bytes(), 8);
        assert_eq!(second_physical, 200..208);
    }

    #[test]
    fn contiguous_layout_rejects_cross_chunk_bindings() {
        let first_buffer = 7_u8;
        let second_buffer = 11_u8;
        let bindings = [(&first_buffer, 8_u64), (&second_buffer, 12_u64)];

        let error = validate_dynamic_binding_layout(
            OperationBufferStorageKind::DynamicContiguous,
            20,
            bindings.iter().map(|(_, length_bytes)| *length_bytes),
            OperationBufferCoverage::Exact,
        )
        .unwrap_err();

        assert!(error
            .to_string()
            .contains("contiguous dynamic storage requires one physical segment binding"));
    }

    #[test]
    fn operation_prefix_view_retains_wider_backing_coverage() {
        validate_dynamic_binding_layout(
            OperationBufferStorageKind::DynamicPaged,
            64,
            [64_u64, 64].into_iter(),
            OperationBufferCoverage::BackingWindow { offset_bytes: 0 },
        )
        .unwrap();
        validate_dynamic_binding_layout(
            OperationBufferStorageKind::DynamicContiguous,
            64,
            [128_u64].into_iter(),
            OperationBufferCoverage::BackingWindow { offset_bytes: 0 },
        )
        .unwrap();

        assert!(validate_dynamic_binding_layout(
            OperationBufferStorageKind::DynamicPaged,
            64,
            [64_u64, 64].into_iter(),
            OperationBufferCoverage::Exact,
        )
        .is_err());
        assert!(validate_dynamic_binding_layout(
            OperationBufferStorageKind::DynamicPaged,
            128,
            [64_u64].into_iter(),
            OperationBufferCoverage::BackingWindow { offset_bytes: 0 },
        )
        .is_err());
    }

    #[test]
    fn participant_step_projection_keeps_upload_and_readback_coordinate_spaces_distinct() {
        let first_tokens = vec![1_u32; 20];
        let second_tokens = vec![2_u32; 9];
        let work = BatchWorkShape::test_only(vec![
            TokenSpanWork::from_token_ids(&first_tokens, 17..18).unwrap(),
            TokenSpanWork::from_token_ids(&second_tokens, 7..9).unwrap(),
        ])
        .unwrap();
        let tokens = DynamicResourceDemand::tokens(4, 32).unwrap();

        assert_eq!(
            translate_step_participant_upload_range(&tokens, &work, 0, 68..72).unwrap(),
            0..4
        );
        assert_eq!(
            translate_step_participant_upload_range(&tokens, &work, 1, 28..36).unwrap(),
            4..12
        );
        assert_eq!(
            translate_step_participant_readback_range(&tokens, &work, 1, 0..8).unwrap(),
            4..12
        );
        assert_eq!(
            packed_step_token_range_to_participant_local_readback(&tokens, &work, 1, 4..12)
                .unwrap(),
            0..8
        );
        assert!(translate_step_participant_readback_range(&tokens, &work, 1, 28..36).is_err());
        assert!(
            packed_step_token_range_to_participant_local_readback(&tokens, &work, 1, 28..36)
                .is_err()
        );
    }

    #[test]
    fn fixed_participant_step_projection_uses_disjoint_aligned_strides() {
        let tokens = [1_u32];
        let work = BatchWorkShape::test_only(vec![
            TokenSpanWork::from_token_ids(&tokens, 0..1).unwrap(),
            TokenSpanWork::from_token_ids(&tokens, 0..1).unwrap(),
        ])
        .unwrap();
        let fixed = DynamicResourceDemand::actual_sequences(16, 4).unwrap();

        assert_eq!(
            translate_step_participant_upload_range(&fixed, &work, 0, 0..4).unwrap(),
            0..4
        );
        assert_eq!(
            translate_step_participant_upload_range(&fixed, &work, 1, 0..4).unwrap(),
            16..20
        );
        assert_eq!(
            translate_step_participant_readback_range(&fixed, &work, 1, 0..4).unwrap(),
            16..20
        );
        assert!(translate_step_participant_upload_range(&fixed, &work, 1, 0..17).is_err());
        assert_eq!(
            translate_step_participant_upload_range(
                &DynamicResourceDemand::fixed(16).unwrap(),
                &work,
                1,
                0..4,
            )
            .unwrap(),
            0..4
        );
    }

    #[test]
    fn sequence_execution_shape_uses_the_executed_source_frontier() {
        let committed = DynamicResourceShape::from_validated(1, 8, 3);
        let projected = sequence_execution_shape(committed, 4).unwrap();

        assert_eq!(projected.sequences(), 1);
        assert_eq!(projected.tokens().unwrap(), 4);
        assert_eq!(projected.pages().unwrap(), 3);
        assert!(sequence_execution_shape(committed, 0).is_err());
        assert!(sequence_execution_shape(committed, 9).is_err());
        assert!(
            sequence_execution_shape(DynamicResourceShape::from_validated(2, 8, 3), 4).is_err()
        );
    }

    #[test]
    fn contiguous_translation_applies_physical_base_offset() {
        let buffer = 9_u8;
        let regions = OperationBufferRegions {
            storage_kind: OperationBufferStorageKind::DynamicContiguous,
            logical_offset_bytes: 16,
            logical_length_bytes: 32,
            source: OperationRegionSource::Contiguous {
                buffer: &buffer,
                physical_base_offset_bytes: 4096,
                retention: DeviceBufferRetention::plan(Arc::new(())),
            },
        };

        let translated = regions.iter().collect::<Vec<_>>();
        assert_eq!(translated.len(), 1);
        let (actual, physical, iter_retention) = translated[0].buffer_and_physical_range();
        assert_eq!(*actual, buffer);
        assert_eq!(translated[0].logical_offset_bytes(), 16);
        assert_eq!(physical, 4112..4144);
        let (direct, range, retained) = regions.into_single_physical_range().unwrap();
        assert!(std::ptr::eq(direct, actual));
        assert_eq!(range, physical);
        assert!(retained.same_owners(&iter_retention));
    }

    #[test]
    fn physical_region_retains_opaque_owner_after_translation_source_drops() {
        struct DropOwner(Arc<std::sync::atomic::AtomicBool>);

        impl Drop for DropOwner {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let buffer = 9_u8;
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let owner = Arc::new(DropOwner(Arc::clone(&dropped)));
        let regions = OperationBufferRegions {
            storage_kind: OperationBufferStorageKind::DynamicContiguous,
            logical_offset_bytes: 0,
            logical_length_bytes: 8,
            source: OperationRegionSource::Contiguous {
                buffer: &buffer,
                physical_base_offset_bytes: 64,
                retention: DeviceBufferRetention::plan(Arc::clone(&owner)),
            },
        };
        drop(owner);

        let translated = regions.iter().collect::<Vec<_>>();
        drop(regions);
        assert!(!dropped.load(Ordering::Acquire));
        let (_, physical, retention) = translated[0].buffer_and_physical_range();
        assert_eq!(physical, 64..72);
        drop(translated);
        assert!(!dropped.load(Ordering::Acquire));

        drop(retention);
        assert!(dropped.load(Ordering::Acquire));
    }
}
