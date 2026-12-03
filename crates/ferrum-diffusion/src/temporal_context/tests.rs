use super::*;
use std::num::NonZeroUsize;

fn shape(time: usize) -> SpatiotemporalLatentShape {
    SpatiotemporalLatentShape::new([2, 2, time, 1, 2], [1, 1, 1]).unwrap()
}

#[test]
fn static_windows_separate_anchor_conditioning_and_pose() {
    // ComfyUI bdc63e72, 121 rendered frames plus the reference latent slot.
    let plan = StaticContextPlan::new(32, 9, 3, true, &[0], &[]).unwrap();
    assert!(plan.windows().all(|w| w.is_windowed()));
    let equal = StaticContextPlan::new(9, 9, 3, true, &[0], &[]).unwrap();
    assert!(!equal.window(0).unwrap().is_windowed());
    let starts: Vec<_> = plan.windows().map(|w| w.output_frames().start).collect();
    assert_eq!(starts, [0, 6, 12, 18, 23]);
    assert_eq!(plan.maximum_forward_frames(), 10);
    let window = plan.window(1).unwrap();
    assert_eq!(
        window.latent_indices().collect::<Vec<_>>(),
        (5..15).collect::<Vec<_>>()
    );
    assert_eq!(
        window.conditioning_indices().collect::<Vec<_>>(),
        [0, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    );
    assert_eq!(window.offset_conditioning_indices(NonZeroUsize::MIN), 5..14);
    assert_eq!(
        plan.window(0)
            .unwrap()
            .offset_conditioning_indices(NonZeroUsize::MIN),
        0..8
    );
    assert_eq!(
        window.pyramid_weights().collect::<Vec<_>>(),
        [1, 2, 3, 4, 5, 4, 3, 2, 1]
    );
    let wider = StaticContextPlan::new(32, 21, 8, true, &[], &[1]).unwrap();
    assert_eq!(wider.window(1).unwrap().output_frames(), 11..32);
    assert_eq!(
        wider
            .window(1)
            .unwrap()
            .latent_indices()
            .take(3)
            .collect::<Vec<_>>(),
        [10, 1, 12]
    );
    let short = StaticContextPlan::new(4, 21, 8, true, &[], &[]).unwrap();
    assert!(!short.window(0).unwrap().is_windowed());
    assert_eq!(short.window_count(), 1);
    assert_eq!(short.maximum_forward_frames(), 4);
    assert_eq!(
        short
            .window(0)
            .unwrap()
            .pyramid_weights()
            .collect::<Vec<_>>(),
        [1, 2, 2, 1]
    );
    assert!(StaticContextPlan::new(4, 9, 9, false, &[], &[]).is_err());
    assert!(StaticContextPlan::new(4, 9, 8, true, &[4], &[]).is_err());
}

#[test]
fn pyramid_crops_anchors_in_every_ncthw_plane_and_normalizes_overlaps() {
    let plan = StaticContextPlan::new(32, 9, 3, true, &[0], &[]).unwrap();
    let shape = shape(32);
    let mut output = vec![0.; shape.element_count()];
    let mut counts = [0.; 32];
    let mut fusion = PyramidFusion::new(&plan, shape, &mut output, &mut counts).unwrap();
    assert_eq!(fusion.accumulate(&[]), Err(ContextError::TensorExtent));
    for (index, window) in plan.windows().enumerate() {
        let mut prediction = Vec::new();
        for plane in 0..4 {
            prediction.resize(prediction.len() + 2 * window.causal_prefix(), f32::NAN);
            for _ in window.output_frames() {
                for x in 0..2 {
                    prediction.push((plane * 16 + x * 8 + index) as f32);
                }
            }
        }
        fusion.accumulate(&prediction).unwrap();
    }
    fusion.finish().unwrap();
    assert!(counts.iter().all(|&c| c > 0.0));
    assert!(output.iter().all(|v| v.is_finite()));
    for (plane, channel) in output.chunks_exact(64).enumerate() {
        for (t, overlap) in [(0, 0.0), (6, 0.25), (7, 0.5), (8, 0.75), (31, 4.0)] {
            for x in 0..2 {
                assert_eq!(channel[t * 2 + x], (plane * 16 + x * 8) as f32 + overlap);
            }
        }
    }
    let partial = PyramidFusion::new(&plan, shape, &mut output, &mut counts).unwrap();
    assert_eq!(partial.finish(), Err(ContextError::WindowCount));

    let single = StaticContextPlan::new(32, 32, 0, true, &[], &[]).unwrap();
    let values = vec![f32::MAX; shape.element_count()];
    let mut fusion = PyramidFusion::new(&single, shape, &mut output, &mut counts).unwrap();
    fusion.accumulate(&values).unwrap();
    fusion.finish().unwrap();
    assert_eq!(output, values);
}

#[test]
fn freenoise_matches_torch_cpu_randperm_including_later_modified_sources() {
    // Source indices from torch 2.14.1, ComfyUI bdc63e72 apply_freenoise,
    // seed 1101. The last partial block uses its own shorter randperm.
    let shape = shape(32);
    for (len, overlap, sources) in [
        (
            9,
            3,
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 2, 3, 1, 5, 4, 0, 3, 1, 6, 8, 7, 2, 0, 6, 4, 5, 1, 3, 7,
                0, 6, 2, 8,
            ],
        ),
        (
            21,
            8,
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 6, 8, 9,
                0, 7, 2, 10, 5, 4, 3, 1,
            ],
        ),
    ] {
        let plan = StaticContextPlan::new(32, len, overlap, true, &[0], &[]).unwrap();
        let mut tensor: Vec<_> = (0..shape.element_count()).collect();
        let source = tensor.clone();
        assert_eq!(
            plan.apply_freenoise(1101, shape, &mut tensor, &mut []),
            Err(ContextError::ScratchExtent)
        );
        assert_eq!(tensor, source);
        let mut scratch = vec![0; plan.freenoise_scratch_slots()];
        plan.apply_freenoise(1101, shape, &mut tensor, &mut scratch)
            .unwrap();
        for (actual, original) in tensor.chunks_exact(64).zip(source.chunks_exact(64)) {
            for (frame, src) in actual.chunks_exact(2).zip(sources) {
                assert_eq!(frame, &original[2 * src..2 * src + 2]);
            }
        }
    }
}
