//! A serial pipeline can retain one auxiliary program between independent
//! executor lifetimes. No request, dynamic pool or Host grant lives here.
use super::*;
use ferrum_execution::driver::{SharedProgramWeights, SharedProgramWeightsCloseOutcome};

/// A cold program runs after its producers have closed. With a reused
/// installation those producers must fit alongside its physical snapshot.
#[derive(Debug, Clone, Copy)]
pub(in crate::image_generation) struct AuxiliaryPeak {
    pub producer: u64,
    pub program: u64,
    pub program_static: u64,
}

impl AuxiliaryPeak {
    pub fn cold(self) -> u64 {
        self.producer.max(self.program)
    }

    pub fn additional(self) -> Option<u64> {
        Some(
            self.producer
                .max(self.program.checked_sub(self.program_static)?),
        )
    }
}

pub(in crate::image_generation) enum ResidentProgram<R: DeviceRuntime> {
    Empty,
    Ready {
        weights: SharedProgramWeights<R>,
        reload_us: u64,
    },
    // Closing seals admission even when an executor still has a reference.
    Retiring(SharedProgramWeights<R>),
}

impl<R: DeviceRuntime> Default for ResidentProgram<R> {
    fn default() -> Self {
        Self::Empty
    }
}

impl<R: DeviceRuntime> ResidentProgram<R> {
    pub fn ready(&self) -> Option<&SharedProgramWeights<R>> {
        match self {
            Self::Ready { weights, .. } => Some(weights),
            _ => None,
        }
    }

    pub fn bytes(&self) -> u64 {
        match self {
            Self::Empty => 0,
            Self::Ready { weights, .. } | Self::Retiring(weights) => {
                weights.evidence().physical_bytes()
            }
        }
    }

    pub fn retire(&mut self) -> Result<bool, ImageGenerationFailure<R>> {
        let result = match std::mem::take(self) {
            Self::Empty => return Ok(false),
            Self::Ready { weights, .. } | Self::Retiring(weights) => weights.close(),
        };
        // The caller can recover these typed owners even if a failed service
        // no longer provides access to the original pipeline. The runtime
        // keeps the physical claim until the caller gets a close receipt.
        match result {
            Ok(SharedProgramWeightsCloseOutcome::Closed(receipt)) => {
                tracing::debug!(target: "ferrum.image.capacity",
                    released_bytes = receipt.evidence().physical_bytes(),
                    "auxiliary program retired");
                Ok(true)
            }
            Ok(SharedProgramWeightsCloseOutcome::Referenced { weights }) => {
                Err(ImageGenerationFailure::ProgramWeightsReferenced { weights })
            }
            Err(source) => Err(ImageGenerationFailure::ProgramWeightsClose { source }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_program_overlaps_the_producer_but_is_counted_only_once() {
        let peak = AuxiliaryPeak {
            producer: 9,
            program: 19,
            program_static: 16,
        };
        assert_eq!(peak.cold(), 19);
        assert_eq!(peak.additional(), Some(9));
        assert_eq!(
            AuxiliaryPeak {
                producer: 1,
                ..peak
            }
            .additional(),
            Some(3)
        );
        assert_eq!(
            AuxiliaryPeak {
                program_static: 20,
                ..peak
            }
            .additional(),
            None
        );
    }
}
