use super::*;
use ferrum_diffusion::temporal_context::StaticContextPlan;

#[test]
fn retained_reference_is_independent_of_noisy_and_pose_slots() {
    // 25 video frames -> 7 VAE slots plus one generation reference. For a
    // noninitial static window only the conditioning anchor uses slot zero.
    let layout = Animate2LatentLayout::from_video(16, 16, 25).unwrap();
    let [_, _, times, h, w] = layout.denoise().ncthw_dims();
    let plane = h * w;
    let encode = |base, frames| {
        (0..16 * frames * plane)
            .map(|i| (base + i) as f32)
            .collect::<Vec<_>>()
    };
    let reference = encode(1000, 1);
    let neutral = encode(2000, times - 1);
    let pose = encode(3000, times - 1);
    let noisy = encode(4000, times);
    let conditioning =
        Animate2Conditioning::new(layout, &reference, &neutral, &pose, true).unwrap();
    let plan = StaticContextPlan::new(times, 4, 1, true, &[0], &[]).unwrap();
    let window = plan.window(1).unwrap();
    let count = window.forward_frames();
    assert_eq!(window.output_frames(), 3..7);
    let mut gen = vec![f32::NAN; 36 * count * plane];
    conditioning
        .generation_window_into(&noisy, window, &mut gen)
        .unwrap();
    let at = |c, t| gen[(c * count + t) * plane];
    assert_eq!(at(2, 0), noisy[(2 * times + 2) * plane]);
    assert_eq!(at(18, 0), 1.);
    assert_eq!(at(18, 1), 0.);
    assert_eq!(at(22, 0), reference[2 * plane]);
    assert_eq!(at(22, 1), neutral[(2 * (times - 1) + 2) * plane]);
    let mut driving = vec![0.; 36 * (count - 1) * plane];
    conditioning.pose_window_into(window, &mut driving).unwrap();
    let n = (count - 1) * plane;
    assert_eq!(driving[n], pose[((times - 1) + 2) * plane]);
    assert!(driving[16 * n..20 * n].iter().all(|v| *v == 1.));
    assert_eq!(&driving[..16 * n], &driving[20 * n..]);
    let first = plan.window(0).unwrap();
    let n = first.forward_frames() * plane;
    let mut gen = vec![0.; 36 * n];
    conditioning
        .generation_window_into(&noisy, first, &mut gen)
        .unwrap();
    assert_eq!(gen[16 * n + plane], 1.); // the one continuation latent
    let fresh = Animate2Conditioning::new(layout, &reference, &neutral, &pose, false).unwrap();
    fresh
        .generation_window_into(&noisy, first, &mut gen)
        .unwrap();
    assert_eq!(gen[16 * n + plane], 0.);
}

#[test]
fn validates_video_clock_and_trims_one_reference_per_channel() {
    assert!(Animate2LatentLayout::from_video(24, 16, 5).is_err());
    assert!(Animate2LatentLayout::from_video(16, 16, 4).is_err());
    let layout = Animate2LatentLayout::from_video(16, 32, 5).unwrap();
    let src: Vec<_> = (0..layout.denoise().element_count()).collect();
    let mut dst = vec![0; layout.motion().element_count()];
    layout.trim_reference_into(&src, &mut dst).unwrap();
    for (input, output) in src.chunks_exact(24).zip(dst.chunks_exact(16)) {
        assert_eq!(output, &input[8..]);
    }
    let before = dst.clone();
    assert!(layout.trim_reference_into(&src[1..], &mut dst).is_err());
    assert_eq!(dst, before);
}
