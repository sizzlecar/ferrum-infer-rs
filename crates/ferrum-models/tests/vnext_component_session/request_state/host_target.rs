//! Route exact BF16 outputs into one reusable allocation on the real reference backend.
use super::*;
use ferrum_execution::{
    TensorHostReadbackMapping, TensorHostReadbackTarget, TensorRequestInitialization,
};

fn mapping(port: &str, offset: u64) -> TensorHostReadbackMapping {
    TensorHostReadbackMapping {
        source_output: id(port),
        destination_offset_bytes: offset,
    }
}

fn target_host() -> HostMemoryAccount {
    HostMemoryAccount::new(
        HostMemoryLimits::new(
            64,
            HostMemoryClassLimits {
                input_preprocess_bytes: 56,
                output_bytes: 8,
                transfer_staging_bytes: 0,
                weight_backing_bytes: 0,
            },
        )
        .unwrap(),
    )
}

#[test]
fn host_target_writes_only_selected_ranges_alongside_host_and_device_outputs() {
    let c =
        ReferenceVNextComposition::create_with_capacity(id("device.host.target"), 16384).unwrap();
    let host = target_host();
    let archive = host
        .reserve_scope(&[(HostMemoryClass::InputPreprocess, 40)])
        .unwrap();
    let ordinary = host.reserve_scope(&[(HostMemoryClass::Output, 8)]).unwrap();
    // The producer phase owns its ordinary Output budget. Direct readback
    // spends no additional credit from that grant or the archive grant.
    let mut producer = component(&c, &ordinary.account(), true);
    let consumer = component(&c, &host, false);
    let mut actor = TensorSerialActor::new(c.runtime().clone()).unwrap();
    let run: RunId = id("run.host.target");
    let request_id: RequestIdentity = id("request.host.target");
    let mut slab = archive
        .account()
        .allocate_zeroed(HostMemoryClass::InputPreprocess, 40)
        .unwrap();
    slab.as_mut().fill(0xa5);
    let reference = [1., 2., 3., 4.];
    let before = c.runtime().snapshot().readback_bytes;
    let outputs = producer
        .execute_with_readback_target_on_actor(
            &mut actor,
            run.clone(),
            request_id.clone(),
            vec![input(&host, reference)],
            &mut [],
            TensorHostReadbackTarget {
                buffer: &mut slab,
                mappings: &[mapping(CACHE, 4)],
            },
        )
        .unwrap();
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].value_id().as_str(), Y);
    assert_eq!(outputs[0].bytes().bytes(), bytes(&[3., 6., 9., 12.]));
    // Output's entire 8-byte budget remains occupied: further direct reads
    // below must not reserve even one ordinary Host output.
    assert_eq!(c.runtime().snapshot().readback_bytes - before, 16);
    assert_eq!(&slab.as_ref()[4..12], bytes(&[2., 4., 6., 8.]));
    let mut fixed = consumer
        .begin_request_from_compiled_shape(run.clone(), request_id.clone())
        .unwrap();
    let out = producer
        .execute_with_readback_target_on_actor(
            &mut actor,
            run.clone(),
            request_id.clone(),
            vec![input(&host, reference)],
            &mut [TensorRequestInitialization {
                request: &mut fixed,
                mappings: &mappings(),
            }],
            TensorHostReadbackTarget {
                buffer: &mut slab,
                mappings: &[mapping(Y, 16)],
            },
        )
        .unwrap();
    assert!(out.is_empty());
    assert_eq!(c.runtime().snapshot().readback_bytes - before, 24);
    // A fixed producer uses its own ready device state with no successors.
    let out = fixed
        .execute_with_readback_target_on_actor(
            &mut actor,
            vec![input(&host, [1.; 4])],
            &mut [],
            TensorHostReadbackTarget {
                buffer: &mut slab,
                mappings: &[mapping(Y, 30)],
            },
        )
        .unwrap();
    assert!(out.is_empty());
    let mut expected = vec![0xa5; 40];
    expected[4..12].copy_from_slice(&bytes(&[2., 4., 6., 8.]));
    expected[16..24].copy_from_slice(&bytes(&[3., 6., 9., 12.]));
    expected[30..38].copy_from_slice(&bytes(&[3., 5., 7., 9.]));
    assert_eq!(slab.as_ref(), expected);
    assert_eq!(c.runtime().snapshot().readback_bytes - before, 32);
    drop(outputs);
    // Out-of-order mappings to adjacent ranges of the same allocation are legal.
    let out = producer
        .execute_with_readback_target_on_actor(
            &mut actor,
            run,
            request_id,
            vec![input(&host, reference)],
            &mut [],
            TensorHostReadbackTarget {
                buffer: &mut slab,
                mappings: &[mapping(Y, 8), mapping(CACHE, 0)],
            },
        )
        .unwrap();
    assert!(out.is_empty());
    assert_eq!(&slab.as_ref()[0..8], bytes(&[2., 4., 6., 8.]));
    assert_eq!(&slab.as_ref()[8..16], bytes(&[3., 6., 9., 12.]));
    drop(slab);
    fixed.close().unwrap();
    close(producer);
    close(consumer);
    archive.close().unwrap();
    ordinary.close().unwrap();
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
    assert_eq!(c.runtime().snapshot().live_allocations, 0);
}

#[test]
fn host_target_rejects_invalid_storage_and_mappings_before_submission() {
    let c = ReferenceVNextComposition::create_with_capacity(id("device.host.target.errors"), 16384)
        .unwrap();
    let host = target_host();
    let foreign = target_host();
    let mut producer = component(&c, &host, true);
    let consumer = component(&c, &host, false);
    use HostMemoryClass::{InputPreprocess, Output};
    for (owner, class, capacity, maps, device_target) in [
        (&foreign, InputPreprocess, 24, vec![mapping(Y, 0)], false),
        (&host, Output, 8, vec![mapping(Y, 0)], false),
        (
            &host,
            InputPreprocess,
            24,
            vec![mapping(Y, 0), mapping(CACHE, 6)],
            false,
        ),
        (
            &host,
            InputPreprocess,
            24,
            vec![mapping(Y, 0), mapping(Y, 8)],
            false,
        ),
        (&host, InputPreprocess, 24, vec![mapping(Y, 1)], false),
        (&host, InputPreprocess, 24, vec![mapping(Y, 18)], false),
        (
            &host,
            InputPreprocess,
            24,
            vec![mapping(Y, u64::MAX)],
            false,
        ),
        (&host, InputPreprocess, 24, vec![mapping(X, 0)], false),
        (&host, InputPreprocess, 24, vec![mapping(CACHE, 0)], true),
    ] {
        let run: RunId = id("run.host.target.errors");
        let request: RequestIdentity = id("request.host.target.errors");
        let mut fixed = consumer
            .begin_request_from_compiled_shape(run.clone(), request.clone())
            .unwrap();
        let mut actor = TensorSerialActor::new(c.runtime().clone()).unwrap();
        let mut slab = owner.allocate_zeroed(class, capacity).unwrap();
        slab.as_mut().fill(0xa5);
        let device_mappings = mappings();
        let mut destinations = Vec::new();
        if device_target {
            destinations.push(TensorRequestInitialization {
                request: &mut fixed,
                mappings: &device_mappings,
            });
        }
        let before = c.runtime().snapshot();
        let result = producer.execute_with_readback_target_on_actor(
            &mut actor,
            run,
            request,
            vec![input(&host, [1.; 4])],
            &mut destinations,
            TensorHostReadbackTarget {
                buffer: &mut slab,
                mappings: &maps,
            },
        );
        assert!(result.is_err());
        assert_eq!(c.runtime().snapshot().submissions, before.submissions);
        assert_eq!(c.runtime().snapshot().readback_bytes, before.readback_bytes);
        assert!(slab.as_ref().iter().all(|b| *b == 0xa5));
        fixed.close_or_confirm_abort().unwrap();
    }
    close(producer);
    close(consumer);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}
