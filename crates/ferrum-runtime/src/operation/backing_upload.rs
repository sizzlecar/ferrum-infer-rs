use super::super::{
    classify_device_error, BufferUsage, CopyRegion, DeviceRuntime, ExecutionIdentityEnvelope,
    HostTransferLayout, LogicalBackingBufferView,
};
use super::dispatch_contract::SubmissionWaveDispatchError;
use super::foundation::invalid_operation;
use super::storage_profile::ElementType;

/// Small uploads take fewer commands as one host copy. Only consider a
/// large, consecutive group whose *complete* row bytes agree.
pub(super) fn bulk_repeated_rows<T>(
    rows: &[T],
    bytes: impl Fn(&T) -> &[u8],
) -> Option<std::ops::Range<usize>> {
    const MIN_ROWS: usize = 8;
    if rows.len() < MIN_ROWS {
        return None;
    }
    let mut start = 0;
    for run in rows.chunk_by(|a, b| bytes(a) == bytes(b)) {
        let end = start + run.len();
        if run.len() >= MIN_ROWS && bytes(&run[0]).len() >= 64 * 1024 {
            return Some(start..end);
        }
        start = end;
    }
    None
}

/// The caller has validated every row's source, translated destination and
/// byte equality. Seed the first row and double the initialized prefix using
/// disjoint device copies on the same stream, all within this wave.
pub(super) fn encode_repeated_byte_rows<R: DeviceRuntime>(
    runtime: &R,
    identity: &ExecutionIdentityEnvelope,
    backing: &LogicalBackingBufferView<'_, R::Buffer>,
    destination: std::ops::Range<u64>,
    row: &[u8],
    mut push: impl FnMut(R::Command),
) -> Result<bool, SubmissionWaveDispatchError<R>> {
    let contract = |reason| SubmissionWaveDispatchError::Contract(invalid_operation(reason));
    let row_bytes = row.len() as u64;
    let total = destination
        .end
        .checked_sub(destination.start)
        .ok_or_else(|| contract("repeated upload range is reversed"))?;
    if row_bytes == 0
        || total <= row_bytes
        || total % row_bytes != 0
        || destination.end > backing.size_bytes()
        || backing.element_type() != ElementType::U8
    {
        return Err(contract("repeated upload differs from its validated rows"));
    }
    let mut logical_start = 0_u64;
    for segment in backing.segment_bindings() {
        let logical_end = logical_start
            .checked_add(segment.segment().length_bytes())
            .ok_or_else(|| contract("repeated upload backing length overflows"))?;
        if logical_start <= destination.start && destination.end <= logical_end {
            let buffer = segment.buffer();
            let base = segment
                .segment()
                .offset_bytes()
                .checked_add(destination.start - logical_start)
                .ok_or_else(|| contract("repeated upload physical offset overflows"))?;
            let descriptor = runtime.buffer_descriptor(buffer);
            if &descriptor != segment.descriptor()
                || base
                    .checked_add(total)
                    .is_none_or(|end| end > descriptor.size_bytes)
            {
                return Err(contract("repeated upload backing descriptor drifted"));
            }
            let device_error = |error: R::Error| {
                classify_device_error(runtime, identity.clone(), &error)
                    .map(SubmissionWaveDispatchError::InputUpload)
                    .unwrap_or_else(SubmissionWaveDispatchError::Contract)
            };
            let layout = HostTransferLayout::new(ElementType::U8, row_bytes)
                .map_err(SubmissionWaveDispatchError::Contract)?;
            push(
                runtime
                    .encode_upload(row, layout, buffer, base)
                    .map_err(device_error)?,
            );
            let mut initialized = row_bytes;
            while initialized < total {
                let length = initialized.min(total - initialized);
                let region = CopyRegion::new(base, base + initialized, length)
                    .map_err(SubmissionWaveDispatchError::Contract)?;
                push(
                    runtime
                        .encode_copy(buffer, buffer, region)
                        .map_err(device_error)?,
                );
                initialized += length;
            }
            return Ok(true);
        }
        logical_start = logical_end;
    }
    // An aggregate spanning multiple physical segments takes the normal
    // segmented upload route before any command has been encoded here.
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_submission_wave_backing_upload<R>(
    runtime: &R,
    identity: &ExecutionIdentityEnvelope,
    backing: &LogicalBackingBufferView<'_, R::Buffer>,
    expected_usage: BufferUsage,
    element_type: ElementType,
    logical_offset_bytes: u64,
    bytes: &[u8],
    context: &'static str,
    push: impl FnMut(R::Command),
) -> Result<usize, SubmissionWaveDispatchError<R>>
where
    R: DeviceRuntime,
{
    encode_backing_upload(
        runtime,
        identity,
        backing,
        expected_usage,
        element_type,
        logical_offset_bytes,
        bytes,
        None,
        context,
        push,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_submission_wave_managed_backing_upload<R: DeviceRuntime>(
    runtime: &R,
    identity: &ExecutionIdentityEnvelope,
    backing: &LogicalBackingBufferView<'_, R::Buffer>,
    expected_usage: BufferUsage,
    element_type: ElementType,
    logical_offset_bytes: u64,
    bytes: &crate::ManagedHostBytes,
    context: &'static str,
    push: impl FnMut(R::Command),
) -> Result<usize, SubmissionWaveDispatchError<R>> {
    encode_backing_upload(
        runtime,
        identity,
        backing,
        expected_usage,
        element_type,
        logical_offset_bytes,
        bytes.bytes(),
        Some(bytes),
        context,
        push,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_backing_upload<R: DeviceRuntime>(
    runtime: &R,
    identity: &ExecutionIdentityEnvelope,
    backing: &LogicalBackingBufferView<'_, R::Buffer>,
    expected_usage: BufferUsage,
    element_type: ElementType,
    logical_offset_bytes: u64,
    bytes: &[u8],
    managed: Option<&crate::ManagedHostBytes>,
    context: &'static str,
    mut push: impl FnMut(R::Command),
) -> Result<usize, SubmissionWaveDispatchError<R>> {
    let byte_len = u64::try_from(bytes.len()).map_err(|_| {
        SubmissionWaveDispatchError::Contract(invalid_operation(format!(
            "{context} byte length exceeds u64"
        )))
    })?;
    let element_bytes = element_type.size_bytes();
    let destination_end = logical_offset_bytes.checked_add(byte_len).ok_or_else(|| {
        SubmissionWaveDispatchError::Contract(invalid_operation(format!(
            "{context} destination range overflows"
        )))
    })?;
    if byte_len == 0
        || byte_len % element_bytes != 0
        || backing.usage() != expected_usage
        || backing.element_type() != element_type
        || destination_end > backing.size_bytes()
    {
        return Err(SubmissionWaveDispatchError::Contract(invalid_operation(
            format!("{context} differs from its resolved logical backing"),
        )));
    }

    let mut logical_cursor = 0_u64;
    let mut encoded_bytes = 0_u64;
    let mut command_count = 0_usize;
    for segment in backing.segment_bindings() {
        let segment_end = logical_cursor
            .checked_add(segment.segment().length_bytes())
            .ok_or_else(|| {
                SubmissionWaveDispatchError::Contract(invalid_operation(format!(
                    "{context} backing coverage overflows"
                )))
            })?;
        let overlap_start = logical_cursor.max(logical_offset_bytes);
        let overlap_end = segment_end.min(destination_end);
        if overlap_start < overlap_end {
            let source_start =
                usize::try_from(overlap_start - logical_offset_bytes).map_err(|_| {
                    SubmissionWaveDispatchError::Contract(invalid_operation(format!(
                        "{context} source offset exceeds host address space"
                    )))
                })?;
            let piece_bytes = overlap_end - overlap_start;
            let source_end = source_start
                .checked_add(usize::try_from(piece_bytes).map_err(|_| {
                    SubmissionWaveDispatchError::Contract(invalid_operation(format!(
                        "{context} piece exceeds host address space"
                    )))
                })?)
                .ok_or_else(|| {
                    SubmissionWaveDispatchError::Contract(invalid_operation(format!(
                        "{context} source range overflows"
                    )))
                })?;
            let destination_offset = segment
                .segment()
                .offset_bytes()
                .checked_add(overlap_start - logical_cursor)
                .ok_or_else(|| {
                    SubmissionWaveDispatchError::Contract(invalid_operation(format!(
                        "{context} physical offset overflows"
                    )))
                })?;
            if piece_bytes % element_bytes != 0
                || destination_offset % element_bytes != 0
                || source_end > bytes.len()
            {
                return Err(SubmissionWaveDispatchError::Contract(invalid_operation(
                    format!("{context} splits an element or exceeds its source"),
                )));
            }
            let actual = runtime.buffer_descriptor(segment.buffer());
            if &actual != segment.descriptor()
                || destination_offset
                    .checked_add(piece_bytes)
                    .is_none_or(|end| end > actual.size_bytes)
            {
                return Err(SubmissionWaveDispatchError::Contract(invalid_operation(
                    format!("{context} backing descriptor drifted"),
                )));
            }
            let layout = HostTransferLayout::new(element_type, piece_bytes / element_bytes)
                .map_err(SubmissionWaveDispatchError::Contract)?;
            let command_result = if let Some(managed) = managed {
                let source = managed.slice(source_start..source_end).map_err(|error| {
                    SubmissionWaveDispatchError::Contract(invalid_operation(error.to_string()))
                })?;
                runtime.encode_managed_upload(source, layout, segment.buffer(), destination_offset)
            } else {
                runtime
                    .encode_upload(
                        &bytes[source_start..source_end],
                        layout,
                        segment.buffer(),
                        destination_offset,
                    )
                    .map(Some)
            };
            let command = command_result
                .map_err(|error| {
                    classify_device_error(runtime, identity.clone(), &error)
                        .map(SubmissionWaveDispatchError::InputUpload)
                        .unwrap_or_else(SubmissionWaveDispatchError::Contract)
                })?
                .ok_or_else(|| {
                    SubmissionWaveDispatchError::Contract(invalid_operation(
                        "backend declined owner-retaining managed upload",
                    ))
                })?;
            push(command);
            command_count = command_count.checked_add(1).ok_or_else(|| {
                SubmissionWaveDispatchError::Contract(invalid_operation(format!(
                    "{context} command count overflows usize"
                )))
            })?;
            encoded_bytes = encoded_bytes.checked_add(piece_bytes).ok_or_else(|| {
                SubmissionWaveDispatchError::Contract(invalid_operation(format!(
                    "{context} encoded byte count overflows"
                )))
            })?;
        }
        logical_cursor = segment_end;
    }
    if encoded_bytes != byte_len {
        return Err(SubmissionWaveDispatchError::Contract(invalid_operation(
            format!("{context} backing does not cover its complete range"),
        )));
    }
    Ok(command_count)
}
