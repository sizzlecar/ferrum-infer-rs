//! Schedule for the exclusive expansion diagnostic. Only the final probe
//! can stay queued. Earlier probes must join in the supplied FIFO order.
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub(super) enum AppendAfter {
    One(u64),
    Many(Vec<u64>),
}

impl AppendAfter {
    pub(super) fn boundaries(&self) -> &[u64] {
        match self {
            Self::One(n) => std::slice::from_ref(n),
            Self::Many(waves) => waves,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Case {
    pub(super) samples: Vec<usize>,
    pub(super) append_after: Option<AppendAfter>,
    #[serde(default)]
    pub(super) expect_queued: bool,
    /// Require the window to transition from open to closed on the first
    /// decode wave. A cohort whose reservation was already full must fail.
    #[serde(default)]
    pub(super) expect_decode_close: bool,
}

impl Case {
    pub(super) fn probes(&self) -> Result<&[u64]> {
        let waves = self
            .append_after
            .as_ref()
            .map_or(&[][..], AppendAfter::boundaries);
        ensure!(
            self.append_after.is_none() || !waves.is_empty(),
            "empty append schedule"
        );
        ensure!(waves.len() < self.samples.len(), "missing initial members");
        ensure!(
            waves.windows(2).all(|pair| pair[0] <= pair[1]),
            "probe waves must be ordered"
        );
        ensure!(
            !self.expect_queued || waves.last().is_some_and(|&wave| wave > 0),
            "a rejection needs a positive final probe wave"
        );
        ensure!(
            !self.expect_decode_close || self.expect_queued,
            "a decode closure requires a rejected probe"
        );
        Ok(waves)
    }

    // One entry per admitted request. Admission need not coincide with
    // the member's first token wave if an older late prefill is running.
    pub(super) fn admissions(&self) -> Result<Vec<u64>> {
        let waves = self.probes()?;
        let mut admitted = vec![0; self.samples.len() - waves.len()];
        admitted.extend_from_slice(&waves[..waves.len() - usize::from(self.expect_queued)]);
        Ok(admitted)
    }
}

// Match the cursor's requested work, including the partial final chunk.
pub(super) fn check_step(before: u64, after: u64, prompt: u64, chunk: u64) -> Result<()> {
    let step = if before < prompt {
        (prompt - before).min(chunk)
    } else {
        1
    };
    ensure!(
        step > 0 && before.checked_add(step) == Some(after),
        "unexpected cursor step {before} -> {after}, prompt {prompt}, chunk {chunk}"
    );
    Ok(())
}

// During separate prefill, earlier appended members finish their prompts
// first. The initial members then finish theirs together. In decode every
// unfinished member must participate, including after a peer has retired.
pub(super) fn expected_members(
    admitted: &[u64],
    wave: u64,
    positions: &[u64],
    prompts: &[u64],
    final_positions: &[u64],
) -> Vec<usize> {
    let active = 0..admitted.partition_point(|&start| start <= wave);
    let pending = |&i: &usize| positions[i] < prompts[i];
    if let Some(i) = active.clone().filter(|&i| admitted[i] > 0).find(pending) {
        return vec![i];
    }
    let prefilling = active.clone().any(|i| pending(&i));
    active
        .filter(|&i| {
            if prefilling {
                pending(&i)
            } else {
                positions[i] < final_positions[i]
            }
        })
        .collect()
}

#[test]
fn a_queued_probe_keeps_the_prior_admissions() {
    let mut case = Case {
        samples: vec![0, 1, 2, 3],
        append_after: Some(AppendAfter::Many(vec![1, 5])),
        expect_queued: true,
        expect_decode_close: true,
    };
    assert_eq!(case.admissions().unwrap(), [0, 0, 1]);
    case.expect_queued = false;
    assert!(case.probes().is_err());
    case.expect_decode_close = false;
    assert_eq!(case.admissions().unwrap(), [0, 0, 1, 5]);
    for bad in [vec![], vec![3, 2], vec![0, 1, 2, 3]] {
        case.append_after = Some(AppendAfter::Many(bad));
        assert!(case.admissions().is_err());
    }
    case.append_after = Some(AppendAfter::One(0));
    assert_eq!(case.admissions().unwrap(), [0; 4]);
    case.expect_queued = true;
    assert!(case.probes().is_err());
}

#[test]
fn check_the_full_chunk_prompt_tail_and_one_token_decode() {
    check_step(0, 4, 5, 4).unwrap();
    check_step(4, 5, 5, 4).unwrap();
    check_step(5, 6, 5, 4).unwrap();
    for (before, after) in [(0, 3), (4, 6), (5, 7), (6, 6), (u64::MAX, 0)] {
        assert!(check_step(before, after, 5, 4).is_err());
    }
}

#[test]
fn successive_joins_preserve_the_prefill_queue_and_all_live_decoders() {
    let live = |wave, at: [u64; 4]| {
        expected_members(&[0, 0, 1, 2], wave, &at, &[4, 2, 4, 2], &[6, 4, 8, 4])
    };
    assert_eq!(live(0, [0; 4]), [0, 1]);
    assert_eq!(live(1, [2, 2, 0, 0]), [2]);
    assert_eq!(live(2, [2, 2, 2, 0]), [2]);
    assert_eq!(live(3, [2, 2, 4, 0]), [3]);
    assert_eq!(live(4, [2, 2, 4, 2]), [0]);
    assert_eq!(live(5, [4, 2, 4, 2]), [0, 1, 2, 3]);
    assert_eq!(live(7, [6, 4, 6, 4]), [2]);
}
