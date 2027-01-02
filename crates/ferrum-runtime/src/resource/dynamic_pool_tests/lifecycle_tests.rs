use super::*;

struct CleanupPressureTask {
    ready: Arc<AtomicBool>,
}

impl DeferredDeviceCleanupTask for CleanupPressureTask {
    fn try_cleanup(&mut self) -> DeferredDeviceCleanupDisposition {
        if self.ready.load(Ordering::Acquire) {
            DeferredDeviceCleanupDisposition::Completed
        } else {
            DeferredDeviceCleanupDisposition::Retryable
        }
    }
}

#[test]
fn saturated_cleanup_backlog_blocks_new_authority_until_maintenance() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        256,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 512);
    let harness = harness(runtime, catalog, 512, false);
    assert!(harness.root.maintain_deferred_cleanups(0).is_err());
    assert!(harness
        .root
        .maintain_deferred_cleanups(crate::MAX_DEFERRED_DEVICE_CLEANUP_MAINTENANCE_TASKS + 1,)
        .is_err());
    let ready = Arc::new(AtomicBool::new(false));
    for _ in 0..crate::MAX_DEFERRED_DEVICE_CLEANUP_TASKS {
        defer_device_cleanup(
            harness.root.deferred_cleanup_domain,
            CleanupPressureTask {
                ready: Arc::clone(&ready),
            },
        );
    }

    assert!(harness.root.deferred_cleanup_status().is_saturated());
    assert!(harness.root.trusted_runtime_binding().is_err());
    ready.store(true, Ordering::Release);
    let receipt = harness
        .root
        .maintain_deferred_cleanups(crate::MAX_DEFERRED_DEVICE_CLEANUP_TASKS)
        .unwrap();
    assert_eq!(
        receipt.completed(),
        crate::MAX_DEFERRED_DEVICE_CLEANUP_TASKS
    );
    assert_eq!(receipt.status_after().pending(), 0);
    drop(harness.root.trusted_runtime_binding().unwrap());
    close_dynamic_test_root(harness.root);
}

#[test]
fn capacity_waiter_retains_root_and_close_rejects_new_work() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        256,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 512);
    let harness = harness(runtime, catalog, 512, false);
    let binding = harness.root.trusted_runtime_binding().unwrap();
    let deferred = match binding
        .try_admit_request(
            request_admission(),
            RunId::new("run/close-waiter").unwrap(),
            RequestIdentity::new("request/close-waiter").unwrap(),
        )
        .unwrap()
    {
        RequestResourceAdmissionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("zero-resident pool must defer before waiter registration"),
    };
    let waiter = deferred.register_waiter().unwrap();
    drop(binding);

    let first_close = match PlanRuntimeResources::close(harness.root) {
        Ok(outcome) => outcome,
        Err(failure) => panic!("no-static root close failed: {:?}", failure.failure()),
    };
    let root = match first_close {
        PlanRuntimeCloseOutcome::Referenced {
            resources,
            strong_count,
            ..
        } => {
            assert_eq!(strong_count, 3);
            resources
        }
        PlanRuntimeCloseOutcome::Closed(_) => {
            panic!("capacity waiter must retain the owning root")
        }
    };
    assert!(root.is_closing());
    assert!(root.trusted_runtime_binding().is_err());
    assert!(deferred.maintain().is_err());
    assert!(matches!(
        waiter.recheck(),
        Err(VNextError::InvalidExecutionPlan { reason })
            if reason == "closing plan runtime cannot recheck a capacity waiter"
    ));
    drop(waiter);
    drop(deferred);

    let final_close = match PlanRuntimeResources::close(root) {
        Ok(outcome) => outcome,
        Err(failure) => panic!("no-static root close retry failed: {:?}", failure.failure()),
    };
    match final_close {
        PlanRuntimeCloseOutcome::Closed(receipt) => {
            assert_eq!(receipt.released_static_resources(), 0)
        }
        PlanRuntimeCloseOutcome::Referenced { .. } => {
            panic!("released waiter must allow the owning root to close")
        }
    }
}

#[test]
fn device_buffer_retention_keeps_plan_root_referenced_until_release() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'e',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(runtime, catalog, 128, false);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let sequence = admitted_sequence(&harness.root, "plan-root-retention");
    let retention = sequence.device_buffer_retention();
    drop(sequence);

    let root = match PlanRuntimeResources::close(harness.root) {
        Ok(PlanRuntimeCloseOutcome::Referenced {
            resources,
            strong_count,
            ..
        }) => {
            assert_eq!(strong_count, 2);
            resources
        }
        Ok(PlanRuntimeCloseOutcome::Closed(_)) => {
            panic!("live device buffer retention unexpectedly allowed root close")
        }
        Err(failure) => panic!("retained root close failed: {:?}", failure.failure()),
    };

    drop(retention);
    close_dynamic_test_root(root);
}

#[tokio::test(flavor = "current_thread")]
async fn closing_root_wakes_capacity_waiter_without_lost_notification() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'b',
        1,
        256,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 512);
    let harness = harness(runtime, catalog, 512, false);
    let binding = harness.root.trusted_runtime_binding().unwrap();
    let deferred = match binding
        .try_admit_request(
            request_admission(),
            RunId::new("run/async-close-waiter").unwrap(),
            RequestIdentity::new("request/async-close-waiter").unwrap(),
        )
        .unwrap()
    {
        RequestResourceAdmissionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("zero-resident pool must defer before async waiter registration"),
    };
    let waiter = deferred.register_waiter().unwrap();
    drop(binding);
    let task = tokio::spawn(waiter.wait_for_change());

    let root = match PlanRuntimeResources::close(harness.root) {
        Ok(PlanRuntimeCloseOutcome::Referenced { resources, .. }) => resources,
        Ok(PlanRuntimeCloseOutcome::Closed(_)) => {
            panic!("live async waiter unexpectedly allowed root close")
        }
        Err(failure) => panic!("no-static root close failed: {:?}", failure.failure()),
    };
    let result = tokio::time::timeout(std::time::Duration::from_secs(1), task)
        .await
        .expect("close must wake the capacity waiter within the bounded timeout")
        .expect("capacity waiter task must not panic");
    assert!(matches!(
        result,
        Err(VNextError::InvalidExecutionPlan { reason })
            if reason == "closing plan runtime cancelled its capacity waiter"
    ));
    drop(deferred);

    let final_close = match PlanRuntimeResources::close(root) {
        Ok(outcome) => outcome,
        Err(failure) => panic!("final waiter close failed: {:?}", failure.failure()),
    };
    match final_close {
        PlanRuntimeCloseOutcome::Closed(receipt) => {
            assert_eq!(receipt.released_static_resources(), 0)
        }
        PlanRuntimeCloseOutcome::Referenced { .. } => {
            panic!("woken waiter retained the root after its future completed")
        }
    }
}

#[test]
fn last_sequence_owner_sync_failure_retains_exact_resources_for_retry() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Sequence,
        'f',
        1,
        64,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let harness = harness(Arc::clone(&runtime), catalog, 128, false);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let sequence = admitted_sequence(&harness.root, "last-owner-sync-failure");
    let mut stream = sequence.create_execution_stream().unwrap();
    let permit = sequence.activate(&mut stream).unwrap();
    drop(permit);
    runtime.fail_synchronize(1);

    drop(sequence);
    drop(stream);
    assert_eq!(runtime.synchronize_calls(), 0);
    assert_eq!(runtime.stream_drops(), 0);
    assert_eq!(harness.root.deferred_cleanup_status().pending(), 1);
    let first_cleanup = harness.root.maintain_deferred_cleanups(1).unwrap();
    assert_eq!(first_cleanup.retryable(), 1);
    assert_eq!(first_cleanup.status_after().pending(), 1);
    assert_eq!(runtime.synchronize_calls(), 1);
    assert_eq!(runtime.stream_drops(), 0);
    let status = harness.root.maintenance_controller.status().unwrap();
    assert_eq!(status.pools()[0].live_segments(), 1);
    assert_eq!(status.budget_claimed_bytes(), 64);
    assert_eq!(
        harness
            .root
            .dynamic_pools
            .logical_admission
            .snapshot()
            .unwrap()
            .active_sequences(),
        1
    );

    let resources = match PlanRuntimeResources::close(harness.root) {
        Ok(PlanRuntimeCloseOutcome::Referenced {
            resources,
            strong_count,
            deferred_cleanup,
        }) => {
            assert!(strong_count >= 2);
            assert!(resources.is_closing());
            assert_eq!(deferred_cleanup.pending(), 1);
            resources
        }
        Ok(PlanRuntimeCloseOutcome::Closed(_)) => {
            panic!("failed last-owner recovery released its leaked backing/root")
        }
        Err(failure) => panic!("referenced close failed: {:?}", failure.failure()),
    };
    let second_cleanup = resources.maintain_deferred_cleanups(1).unwrap();
    assert_eq!(second_cleanup.completed(), 1);
    assert_eq!(second_cleanup.status_after().pending(), 0);
    assert_eq!(runtime.synchronize_calls(), 2);
    assert_eq!(runtime.stream_drops(), 1);
    assert_eq!(
        resources
            .dynamic_pools
            .logical_admission
            .snapshot()
            .unwrap()
            .active_sequences(),
        0
    );
    close_dynamic_test_root(resources);
}

#[test]
fn lifecycle_gate_linearizes_maintenance_before_close() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'c',
        1,
        256,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 512);
    let harness = harness(Arc::clone(&runtime), catalog, 512, false);
    let binding = harness.root.trusted_runtime_binding().unwrap();
    let deferred = match binding
        .try_admit_request(
            request_admission(),
            RunId::new("run/lifecycle-race").unwrap(),
            RequestIdentity::new("request/lifecycle-race").unwrap(),
        )
        .unwrap()
    {
        RequestResourceAdmissionDecision::BackingDeferred(deferred) => deferred,
        _ => panic!("zero-resident pool must defer before lifecycle race"),
    };
    drop(binding);

    let entered = Arc::new(std::sync::Barrier::new(DYNAMIC_POOL_CONCURRENT_WORKERS + 1));
    let close_attempting = Arc::new(std::sync::Barrier::new(DYNAMIC_POOL_CONCURRENT_WORKERS + 1));
    let close_returned = Arc::new(AtomicBool::new(false));
    runtime.set_allocation_rendezvous(Arc::clone(&entered), Arc::clone(&close_attempting));
    runtime.set_close_returned_probe(Arc::clone(&close_returned));

    let root = harness.root;
    let (maintenance, close) = std::thread::scope(|scope| {
        let close_root = Arc::clone(&root);
        let close_returned = Arc::clone(&close_returned);
        let worker = std::thread::Builder::new()
            .name("vnext-plan-runtime-close-racer".to_owned())
            .spawn_scoped(scope, move || {
                entered.wait();
                close_attempting.wait();
                let close = PlanRuntimeResources::close(close_root);
                close_returned.store(true, Ordering::Release);
                close
            })
            .expect("the single bounded close-race worker starts");
        let maintenance = deferred.maintain();
        let close = worker
            .join()
            .expect("the bounded close-race worker does not panic");
        (maintenance, close)
    });
    assert!(matches!(
        maintenance.unwrap(),
        DynamicDeferredMaintenanceOutcome::Maintained(_)
    ));
    assert!(!runtime.observed_close_return_during_allocation());
    let closing_root = match close {
        Ok(PlanRuntimeCloseOutcome::Referenced { resources, .. }) => resources,
        Ok(PlanRuntimeCloseOutcome::Closed(_)) => {
            panic!("caller root must retain the plan after the racing close")
        }
        Err(failure) => panic!("racing close failed: {:?}", failure.failure()),
    };
    assert!(closing_root.is_closing());
    assert!(closing_root.trusted_runtime_binding().is_err());
    assert!(deferred.maintain().is_err());
    drop(deferred);
    drop(root);
    match PlanRuntimeResources::close(closing_root) {
        Ok(PlanRuntimeCloseOutcome::Closed(_)) => {}
        Ok(PlanRuntimeCloseOutcome::Referenced { .. }) => {
            panic!("completed maintenance retained an unexpected root reference")
        }
        Err(failure) => panic!("final close failed: {:?}", failure.failure()),
    }
}

#[test]
fn unsplit_plan_owner_drops_all_buffers_before_backend_context() {
    let catalog = pool_catalog(
        linear_profile(),
        AllocationLifetime::Request,
        'a',
        1,
        128,
        TestDemand::Fixed,
    );
    let runtime = new_runtime(&catalog, 128);
    let dropped_after_backend = runtime.dropped_after_backend_probe();
    let harness = harness(Arc::clone(&runtime), catalog, 128, false);
    harness
        .root
        .maintenance_controller
        .initialize_pool(&harness.pool_ids[0])
        .unwrap();
    let Harness {
        root,
        runtime: harness_runtime,
        pool_ids: _,
    } = harness;
    let pools = Arc::downgrade(&root.dynamic_pools);
    drop(harness_runtime);
    drop(runtime);
    drop(root);
    assert!(pools.upgrade().is_none());
    assert!(!dropped_after_backend.load(Ordering::Acquire));
}
