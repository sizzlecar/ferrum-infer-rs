//! Idle Auto may finish an independent producer before choosing a shared
//! consumer. The head owns enough resources to continue alone at all times.
use super::*;

/// Return the original jobs and metadata. Only the extra Output credit
/// acquired for this attempt is speculative. Holding it behind the selected
/// head could prevent that head from ever obtaining its downstream grant.
fn restore_suffix<R: ServiceRequest, O>(
    group: &mut Cohort<R, O>,
    pending: &mut VecDeque<Pending<R, O>>,
    keep: usize,
) {
    for mut member in group.members.drain(keep..).rev() {
        if member.acquired_output {
            if let Some(output) = &mut member.pending.job.output {
                drop(output.lease.take());
            }
        }
        pending.push_front(member.pending);
    }
}

fn withdrawn<R: ServiceRequest, O>(
    group: &Cohort<R, O>,
    shared: &Shared<R, O>,
) -> Option<ServiceErrorKind> {
    if shared.lock().closing {
        Some(ServiceErrorKind::Shutdown)
    } else if group.members[0]
        .pending
        .job
        .cancelled
        .load(Ordering::Acquire)
    {
        Some(ServiceErrorKind::Cancelled)
    } else {
        None
    }
}

/// False selects ordinary preparation. True either sealed the final prefix
/// or retired the original head. Fatal errors leave the group in worker custody.
pub(super) fn try_seal<R: ServiceRequest, O: Send + 'static>(
    worker: &mut dyn BatchWorker<Request = R, Output = O>,
    shared: &Shared<R, O>,
    pending: &mut VecDeque<Pending<R, O>>,
    cohort: &mut Option<Cohort<R, O>>,
    mut remaining: usize,
) -> Result<bool, BatchError> {
    let group = cohort.as_mut().unwrap();
    if let Some(kind) = withdrawn(group, shared) {
        reject_before_begin(
            worker,
            shared,
            cohort,
            kind,
            "request withdrawn before staging",
        )?;
        return Ok(true);
    }
    let resources = group.members[0].resources;
    let first = &mut group.members[0].pending;
    first.job.transition("stage_started", None);
    let started = Instant::now();
    let staged = generator(worker)?
        .stage_initialization_candidate(first.prepared.as_mut().unwrap(), resources);
    let cutoff = Instant::now();
    if !matches!(staged, Ok(false)) {
        first.job.preparation_duration = first
            .job
            .preparation_duration
            .saturating_add(cutoff.duration_since(started));
    }
    first.job.transition(
        match &staged {
            Ok(true) => "stage_completed",
            Ok(false) => "stage_skipped",
            Err(_) => "stage_failed",
        },
        None,
    );
    match staged {
        Ok(false) => return Ok(false),
        Err(error @ BatchError::Fatal(_)) => return Err(error),
        Err(error) => {
            let (kind, message) = rejection(error)?;
            let kind = withdrawn(group, shared).unwrap_or(kind);
            reject_before_begin(worker, shared, cohort, kind, &message)?;
            return Ok(true);
        }
        Ok(true) => {}
    }
    if withdrawn(group, shared).is_none() {
        inspect_prefix(
            worker,
            shared,
            pending,
            &mut group.members,
            &mut remaining,
            Some(cutoff),
        )?;
    }
    if let Some(kind) = withdrawn(group, shared) {
        restore_suffix(group, pending, 1);
        reject_before_begin(
            worker,
            shared,
            cohort,
            kind,
            "request withdrawn before cohort seal",
        )?;
        return Ok(true);
    }
    // Cancellation could have arrived during another member's preparation.
    // Do not bridge the resulting hole or replace it with a newer candidate.
    if let Some(index) = group
        .members
        .iter()
        .enumerate()
        .skip(1)
        .find_map(|(index, member)| {
            member
                .pending
                .job
                .cancelled
                .load(Ordering::Acquire)
                .then_some(index)
        })
    {
        restore_suffix(group, pending, index);
    }
    let generator = generator(worker)?;
    let mut inputs = take_inputs(&mut group.members)?;
    let (first, additional) = inputs.split_first_mut().unwrap();
    let result = generator.prepare_staged_cohort(first, additional);
    // Restore ownership before validating the reply. A protocol failure
    // retains both the returned group and every original unconsumed owner.
    for (member, input) in group.members.iter_mut().zip(inputs) {
        member.pending.prepared = Some(input.preparation);
    }
    match result {
        Ok((prepared, accepted)) => {
            group.prepared = Some(prepared);
            if accepted >= group.members.len() {
                return Err(protocol("staged cohort accepted more members than offered"));
            }
            let blocker = group.first_id();
            for member in &mut group.members[accepted + 1..] {
                member
                    .pending
                    .job
                    .waiting(Wait::StagedExtensionDeclined, Some(blocker));
            }
            restore_suffix(group, pending, accepted + 1);
            for member in &mut group.members {
                drop(member.pending.prepared.take());
            }
            group.transition("cohort_sealed");
        }
        Err(error @ BatchError::Fatal(_)) => return Err(error),
        Err(error) => {
            let (kind, message) = rejection(error)?;
            let kind = withdrawn(group, shared).unwrap_or(kind);
            restore_suffix(group, pending, 1);
            reject_before_begin(worker, shared, cohort, kind, &message)?;
        }
    }
    Ok(true)
}
