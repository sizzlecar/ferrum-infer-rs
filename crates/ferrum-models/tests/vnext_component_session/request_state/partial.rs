//! Independently fenced producers initialize distinct ports of one request.
use super::*;

fn consumer(
    c: &ReferenceVNextComposition,
    h: &HostMemoryAccount,
) -> TensorComponentSession<ReferenceDeviceRuntime> {
    component_config(
        c,
        h,
        Config {
            producer: false,
            rows: 2,
            two_states: true,
        },
    )
}

#[test]
fn partitioned_request_becomes_runnable_only_after_both_producer_fences() {
    let c = ReferenceVNextComposition::create_with_capacity(id("device.partial"), 4096).unwrap();
    let h = host();
    let mut producer = component(&c, &h, true);
    let consumer = consumer(&c, &h);
    let mut actor = TensorSerialActor::new(c.runtime().clone()).unwrap();
    let run: RunId = id("run.partial");
    let req: RequestIdentity = id("request.partial");
    let mut target = consumer
        .begin_partitioned_request(run.clone(), req.clone(), vec![input(&h, [0.; 4])])
        .unwrap();
    for (port, values) in [(SECOND, [1., 2., 3., 4.]), (CACHE, [-2., 4., 6., -8.])] {
        let before = c.runtime().snapshot();
        assert!(target.execute(vec![input(&h, [7.; 4])]).is_err());
        assert_eq!(c.runtime().snapshot().submissions, before.submissions);
        let mapping = TensorRequestStateMapping {
            source_output: id(CACHE),
            destination_state: id(port),
            selection: TensorOutputSelection::Whole,
        };
        let out = producer
            .execute_initializing_request_on_actor(
                &mut actor,
                run.clone(),
                req.clone(),
                vec![input(&h, values)],
                &mut target,
                &[mapping],
            )
            .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].value_id().as_str(), Y);
        assert_eq!(
            c.runtime().snapshot().readback_bytes - before.readback_bytes,
            8
        );
    }
    let out = target
        .execute_on_actor(&mut actor, vec![input(&h, [10.; 4])])
        .unwrap();
    assert_eq!(out[0].bytes().bytes(), bytes(&[8., 22., 28., 2.]));
    target.close().unwrap();
    close(producer);
    close(consumer);
    drop(out);
    assert_eq!(c.runtime().snapshot().live_allocations, 0);
    assert_eq!(h.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn partitioned_request_rejects_repeated_ports_and_releases_unfinished_state() {
    for (partitioned, repeat) in [(false, false), (true, false), (true, true)] {
        let c = ReferenceVNextComposition::create_with_capacity(id("device.partial.abort"), 4096)
            .unwrap();
        let h = host();
        let mut producer = component(&c, &h, true);
        let consumer = consumer(&c, &h);
        let run: RunId = id("run.partial.abort");
        let req: RequestIdentity = id("request.partial.abort");
        let inputs = vec![input(&h, [0.; 4])];
        let mut target = if partitioned {
            consumer.begin_partitioned_request(run.clone(), req.clone(), inputs)
        } else {
            consumer.begin_request(run.clone(), req.clone(), inputs)
        }
        .unwrap();
        if partitioned {
            producer
                .execute_initializing_request(
                    run.clone(),
                    req.clone(),
                    vec![input(&h, [1.; 4])],
                    &mut target,
                    &mappings(),
                )
                .unwrap();
        }
        if repeat || !partitioned {
            let before = c.runtime().snapshot();
            assert!(producer
                .execute_initializing_request(
                    run,
                    req,
                    vec![input(&h, [2.; 4])],
                    &mut target,
                    &mappings()
                )
                .is_err());
            assert_eq!(c.runtime().snapshot().submissions, before.submissions);
        }
        assert!(target.execute(vec![input(&h, [1.; 4])]).is_err());
        assert_eq!(
            target.close_or_confirm_abort().unwrap().disposition(),
            SequenceSessionTerminalDisposition::Aborted
        );
        close(producer);
        close(consumer);
        assert_eq!(c.runtime().snapshot().live_allocations, 0);
        assert_eq!(h.usage().unwrap().committed_bytes(), 0);
    }
}
