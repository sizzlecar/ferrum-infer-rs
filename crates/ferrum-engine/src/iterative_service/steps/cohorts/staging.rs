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

/// One FIFO offer at a live owner boundary. A declined offer rejoins
/// pending ahead of any newer arrivals. The caller always advances this turn.
pub(super) fn try_append<R: ServiceRequest, O: Send + 'static>(
    worker: &mut dyn BatchWorker<Request = R, Output = O>,
    shared: &Shared<R, O>,
    pending: &mut VecDeque<Pending<R, O>>,
    group: &mut Cohort<R, O>,
    offered: Uuid,
) -> Result<(), BatchError> {
    let mut limit = std::mem::take(&mut group.late_limit);
    let width = group.members.len();
    let candidate = {
        let mut state = shared.lock();
        let Some(next) = state.queue.front() else {
            return Ok(());
        };
        if state.closing
            || next.id() != offered
            || !group.members.iter().all(Member::can_extend)
            || next.cancelled.load(Ordering::Acquire)
            || !worker
                .denoising_generator()
                .unwrap()
                .supports_request(&next.request)
        {
            return Ok(());
        }
        let Some(candidate) = take_compatible(worker, &mut state, &group.members[0].pending.job)
        else {
            return Ok(());
        };
        candidate
    };
    let acquired_output = candidate
        .job
        .output
        .as_ref()
        .is_some_and(|o| o.lease.is_none());
    // Establish fatal custody before preparing any metadata or borrowing
    // the live owner. Even a failed append may have native recovery work.
    group.members.push(Member {
        pending: candidate,
        resources: PreparationResources {
            output_credit_bytes: 0,
        },
        acquired_output,
        joined_late: true,
        cancelled: false,
        retirement_offered: false,
        completion: None,
    });
    if group.members[..width]
        .iter()
        .any(|member| member.pending.job.id() == offered)
    {
        return Err(protocol("late member duplicates the original request"));
    }
    // An invalid request has no preparation to restore. Publish its own
    // rejection now, while the original owner continues independently.
    match prepare_member_with_owner(
        worker,
        &mut group.members[width].pending,
        group.owner.as_ref(),
    ) {
        Ok(()) => {}
        Err(error @ BatchError::Fatal(_)) => return Err(error),
        Err(BatchError::AwaitHostCapacity { account, pressure })
            if pressure.is_temporary_capacity()
                && shared
                    .host
                    .as_ref()
                    .is_some_and(|host| host.same_parent(&account)) =>
        {
            group.members[width]
                .pending
                .job
                .waiting(Wait::HostCapacity, None);
            restore_suffix(group, pending, width);
            return Ok(());
        }
        Err(error) => {
            let (kind, message) = rejection(error)?;
            let late = group.members.pop().unwrap().pending;
            let kind = if shared.lock().closing {
                ServiceErrorKind::Shutdown
            } else if late.job.cancelled.load(Ordering::Acquire) {
                ServiceErrorKind::Cancelled
            } else {
                kind
            };
            publish_pending_rejection(worker, late, shared, kind, &message);
            return Ok(());
        }
    }
    let (late, existing) = group.members.split_last_mut().unwrap();
    let withdrawn = |job: &Queued<R, O>| {
        shared.lock().closing
            || !existing.iter().all(Member::can_extend)
            || job.cancelled.load(Ordering::Acquire)
    };
    let result = (|| {
        if withdrawn(&late.pending.job) {
            return Ok(false);
        }
        // A late member's limit also constrains subsequent offers.
        limit = limit.min(
            generator(worker)?
                .maximum_initialization_cohort_members(late.pending.prepared.as_mut().unwrap())?,
        );
        if limit <= width
            || !try_output(worker, &mut late.pending.job, shared)?
            || withdrawn(&late.pending.job)
        {
            return Ok(false);
        }
        late.resources.output_credit_bytes = output_credit(shared, &late.pending.job)?;
        let generator = generator(worker)?;
        let mut input = InitializationCohortMember {
            request_id: late.pending.job.id(),
            preparation: late.pending.prepared.take().unwrap(),
            resources: late.resources,
        };
        let started = Instant::now();
        let result =
            generator.try_append_late_member(group.owner.as_mut().unwrap(), &mut input, &|| {
                withdrawn(&late.pending.job)
            });
        late.pending.prepared = Some(input.preparation);
        late.pending.job.preparation_duration = late
            .pending
            .job
            .preparation_duration
            .saturating_add(started.elapsed());
        result
    })();
    match result {
        Ok(true) => {
            drop(late.pending.prepared.take());
            late.start_trace();
            late.pending
                .record_first_admission(Instant::now(), width, width + 1);
            group.late_limit = limit;
            group.transition("cohort_extended");
        }
        Err(error @ BatchError::Fatal(_)) => return Err(error),
        Ok(false) | Err(_) => {
            late.pending.job.transition(
                "late_member_declined",
                Some((existing[0].pending.job.id(), width)),
            );
            restore_suffix(group, pending, width);
        }
    }
    Ok(())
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
    let staged = generator(worker)?.stage_initialization_candidate(
        first
            .prepared
            .as_mut()
            .unwrap()
            .for_admission(shared, std::iter::once(&first.job)),
        resources,
    );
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
    let maximum = group.members.len() + remaining;
    if withdrawn(group, shared).is_none() {
        inspect_prefix(
            worker,
            shared,
            pending,
            &mut group.members,
            &mut remaining,
            &mut group.late_limit,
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
    scheduling::trace_prefix(
        group.first_id(),
        "staged",
        maximum,
        maximum - remaining,
        group.members.len(),
    );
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
            // Arrivals during selection and admission missed the original
            // prefix just as surely as arrivals during a later native wave.
            group.late_after = Bound::Excluded(cutoff);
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
