use super::*;

#[test]
fn only_an_admissible_mandatory_stage_can_force_an_early_swap() {
    let mut report = ImageDeviceCapacityReport {
        complete_batch: true,
        required_bytes: 1024,
        capacity_bytes: 1536,
        retained_static_bytes: 0,
        active_stage_peak_bytes: 896,
        retained_dynamic_allowance_bytes: 0,
        native_allowance_bytes: 128,
    };
    assert!(!requires_swap(report, 512));
    assert!(requires_swap(report, 513));
    report.complete_batch = false;
    assert!(!requires_swap(report, 513));
    report.complete_batch = true;
    report.capacity_bytes = 1023;
    assert!(!requires_swap(report, u64::MAX));
}

#[test]
fn auxiliary_physical_availability_counts_only_the_new_peak_and_native_margin() {
    let memory = DeviceMemoryAvailability {
        total_bytes: 4096,
        free_bytes: 512,
        reusable_pool_bytes: 256,
    };
    // Existing owner allocations already reduced physical free. Requiring
    // them a second time would reject the exact available boundary.
    assert!(auxiliary_physical_fits(640, 128, Some(memory), 0));
    assert!(!auxiliary_physical_fits(641, 128, Some(memory), 0));
    assert!(!auxiliary_physical_fits(1, 769, Some(memory), 0));
    assert!(auxiliary_physical_fits(0, 769, Some(memory), 0));
    assert!(auxiliary_physical_fits(768, 128, Some(memory), 128));
    assert!(!auxiliary_physical_fits(769, 128, Some(memory), 128));
    assert!(!auxiliary_physical_fits(4097, 0, Some(memory), u64::MAX));
}

#[test]
fn auxiliary_missing_physical_observation_is_not_an_invented_zero() {
    assert!(auxiliary_physical_fits(1024, 0, None, 0));
    let exhausted = DeviceMemoryAvailability {
        total_bytes: 4096,
        free_bytes: 0,
        reusable_pool_bytes: 0,
    };
    assert!(!auxiliary_physical_fits(1024, 0, Some(exhausted), 0));
}
