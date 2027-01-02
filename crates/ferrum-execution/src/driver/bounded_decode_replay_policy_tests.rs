use super::*;
use ferrum_runtime::SubmissionScratchInitialization;

#[test]
fn decode_replay_keeps_prefill_eager_without_diagnostic_fill() {
    for timing in [
        DeviceTimingMode::Off,
        DeviceTimingMode::Completion,
        DeviceTimingMode::Replay,
        DeviceTimingMode::Kernel,
    ] {
        for kind in [
            VNextExecutionWaveKind::Prefill,
            VNextExecutionWaveKind::Mixed,
        ] {
            let policy = submission_execution_policy_for_wave(timing, true, kind);
            assert_eq!(
                policy.compute_path(),
                ferrum_runtime::DeviceComputePathRequirement::EagerOnly
            );
            assert_eq!(
                policy.scratch_initialization(),
                SubmissionScratchInitialization::ProviderContract
            );
            assert_eq!(
                submission_execution_policy_for_wave(timing, false, kind),
                SubmissionExecutionPolicy::adaptive()
            );
        }
        assert_eq!(
            submission_execution_policy_for_wave(timing, true, VNextExecutionWaveKind::Decode),
            SubmissionExecutionPolicy::adaptive()
        );
    }
    for kind in [
        VNextExecutionWaveKind::Prefill,
        VNextExecutionWaveKind::Mixed,
        VNextExecutionWaveKind::Decode,
    ] {
        assert_eq!(
            submission_execution_policy_for_wave(DeviceTimingMode::Verification, true, kind),
            SubmissionExecutionPolicy::determinism_eager(0)
        );
    }
}
