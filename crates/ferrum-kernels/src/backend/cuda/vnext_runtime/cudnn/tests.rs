use super::*;

#[test]
fn algorithm_selection_filters_capacity_determinism_status_and_math() {
    let valid = ForwardPerformance {
        algo: 1,
        status: 0,
        time: 1.0,
        memory: 64,
        determinism: ffi::DETERMINISTIC,
        math_type: ffi::TENSOR_OP_MATH,
        reserved: [0; 3],
    };
    let candidates = [
        ForwardPerformance { status: 2, ..valid },
        ForwardPerformance {
            determinism: 0,
            ..valid
        },
        ForwardPerformance {
            memory: 65,
            ..valid
        },
        ForwardPerformance {
            math_type: 2,
            ..valid
        },
        ForwardPerformance { algo: 8, ..valid },
        valid,
    ];
    assert_eq!(choose_algorithm(&candidates, 64).unwrap().algo, 1);
    assert!(choose_algorithm(&candidates, 63).is_none());
    assert!(choose_algorithm(&[], 64).is_none());
    assert_eq!(
        choose_algorithm(&[ForwardPerformance { memory: 0, ..valid }], 0)
            .unwrap()
            .memory,
        0
    );
}

#[test]
fn config_rejects_implicit_paths_and_unbounded_or_unlabelled_allowances() {
    let config = CudaCudnnConfig {
        library_path: PathBuf::from("/deployment/libcudnn.so.9"),
        dependency_libraries: Vec::new(),
        opaque_memory_bytes: 64,
        workspace_limit_bytes: 0,
        opaque_memory_profile: "experimental-test-v1".into(),
    };
    assert!(config.validate().is_ok());
    assert!(CudaCudnnConfig {
        library_path: PathBuf::from("libcudnn.so.9"),
        ..config.clone()
    }
    .validate()
    .is_err());
    assert!(CudaCudnnConfig {
        opaque_memory_bytes: 0,
        ..config.clone()
    }
    .validate()
    .is_err());
    assert!(CudaCudnnConfig {
        workspace_limit_bytes: isize::MAX as u64 + 1,
        ..config.clone()
    }
    .validate()
    .is_err());
    assert!(CudaCudnnConfig {
        opaque_memory_profile: " ".into(),
        ..config
    }
    .validate()
    .is_err());
}

#[test]
fn forward_performance_abi_matches_64_bit_cudnn_header() {
    if std::mem::size_of::<usize>() == 8 {
        assert_eq!(std::mem::size_of::<ForwardPerformance>(), 48);
        assert_eq!(std::mem::offset_of!(ForwardPerformance, memory), 16);
        assert_eq!(std::mem::offset_of!(ForwardPerformance, determinism), 24);
        assert_eq!(std::mem::offset_of!(ForwardPerformance, reserved), 32);
    }
}

fn convolution_shape() -> CudnnConv2dDescriptor {
    CudnnConv2dDescriptor {
        scalar: CudnnConvScalar::Bf16,
        input: [2, 4, 8, 9],
        filter: [6, 2, 3, 3],
        output: [2, 6, 8, 9],
        padding: [1, 1],
        stride: [1, 1],
        dilation: [1, 1],
        groups: 2,
    }
}

fn selected_algorithm() -> ConvolutionAlgorithm {
    ConvolutionAlgorithm {
        algo: 1,
        math_type: ffi::TENSOR_OP_MATH,
        required_bytes: 64,
    }
}

#[test]
fn f32_convolution_requires_fma_candidates_and_retains_distinct_dtype_policy_identity() {
    let candidate = ForwardPerformance {
        algo: 1,
        status: ffi::SUCCESS,
        time: 1.,
        memory: 64,
        determinism: ffi::DETERMINISTIC,
        math_type: 0,
        reserved: [0; 3],
    };
    let candidates = [
        candidate,
        ForwardPerformance {
            math_type: 1,
            ..candidate
        },
        ForwardPerformance {
            math_type: 3,
            ..candidate
        },
    ];
    assert_eq!(
        choose_algorithm_for(&candidates, 64, CudnnConvScalar::F32Fma)
            .unwrap()
            .math_type,
        3
    );
    assert!(choose_algorithm_for(&candidates[..2], 64, CudnnConvScalar::F32Fma).is_none());
    assert!(choose_algorithm_for(&candidates, 63, CudnnConvScalar::F32Fma).is_none());
    assert_eq!(choose_algorithm(&candidates, 64).unwrap().math_type, 0);
    let fma = ConvolutionAlgorithm {
        math_type: 3,
        ..selected_algorithm()
    };
    assert!(fma.validate_for(64, CudnnConvScalar::F32Fma).is_ok());
    assert!(selected_algorithm()
        .validate_for(64, CudnnConvScalar::F32Fma)
        .is_err());
    assert!(fma.validate(64).is_err());
    let bf16 = convolution_shape();
    let f32 = CudnnConv2dDescriptor {
        scalar: CudnnConvScalar::F32Fma,
        ..bf16
    };
    assert_ne!(bf16, f32);
    assert_ne!(
        convolution_fingerprint("owner", bf16, 64, fma),
        convolution_fingerprint("owner", f32, 64, fma)
    );
}

#[test]
fn convolution_uses_actual_workspace_and_rejects_cap_sized_or_invalid_bindings() {
    let selected = selected_algorithm();
    assert!(selected.validate(128).is_ok());
    assert!(selected.validate(63).is_err());
    assert!(selected.validate_workspace(256, 64).is_ok());
    assert!(selected.validate_workspace(256, 128).is_err());
    assert!(selected.validate_workspace(0, 64).is_err());
    assert!(selected.validate_workspace(256, 0).is_err());
    let zero = ConvolutionAlgorithm {
        required_bytes: 0,
        ..selected
    };
    assert!(zero.validate(128).is_ok());
    assert!(zero.validate_workspace(0, 0).is_ok());
    assert!(zero.validate_workspace(256, 0).is_err());
}

#[test]
fn prepared_convolution_binds_owner_shape_policy_and_actual_selection() {
    // Metadata-only owners exercise encode validation without a CUDA context,
    // library or native allocation. Native execution is never invoked.
    let make_owner = || {
        Arc::new(CudaCudnnOwner {
            inner: Mutex::new(None),
            fingerprint: "test-owner".into(),
            workspace_limit_bytes: 32,
        })
    };
    let owner = make_owner();
    let shape = convolution_shape();
    let selected = selected_algorithm();
    let fingerprint = convolution_fingerprint(owner.fingerprint(), shape, 128, selected);
    let prepared = PreparedConv {
        workspace_limit_bytes: 128,
        owner: Arc::clone(&owner),
        shape: shape.into(),
        direction: ConvolutionDirection::Forward,
        selected,
        fingerprint: fingerprint.clone(),
    };
    // The 64-byte algorithm fits the explicit 128-byte convolution limit,
    // while the same owner retains its 32-byte default for other operations.
    assert_eq!(owner.workspace_limit_bytes(), 32);
    assert_eq!(prepared.workspace_bytes(), 64);
    assert!(prepared
        .validate_invocation(&owner, shape, Some(&fingerprint))
        .is_ok());
    assert!(prepared
        .validate_invocation(&make_owner(), shape, Some(&fingerprint))
        .is_err());
    assert!(prepared.validate_invocation(&owner, shape, None).is_err());
    assert!(prepared
        .validate_invocation(&owner, shape, Some("another-selection"))
        .is_err());

    let mut variants = Vec::new();
    for array in 0..6 {
        let len = if array < 3 { 4 } else { 2 };
        for index in 0..len {
            let mut changed = shape;
            let dimensions: &mut [i32] = match array {
                0 => &mut changed.input,
                1 => &mut changed.filter,
                2 => &mut changed.output,
                3 => &mut changed.padding,
                4 => &mut changed.stride,
                _ => &mut changed.dilation,
            };
            dimensions[index] += 1;
            variants.push(changed);
        }
    }
    variants.push(CudnnConv2dDescriptor { groups: 1, ..shape });
    for changed in variants {
        assert!(prepared
            .validate_invocation(&owner, changed, Some(&fingerprint))
            .is_err());
        assert_ne!(
            convolution_fingerprint(owner.fingerprint(), changed, 128, selected),
            fingerprint
        );
    }
    for changed in [
        ConvolutionAlgorithm {
            algo: 2,
            ..selected
        },
        ConvolutionAlgorithm {
            math_type: 0,
            ..selected
        },
        ConvolutionAlgorithm {
            required_bytes: 96,
            ..selected
        },
    ] {
        assert_ne!(
            convolution_fingerprint(owner.fingerprint(), shape, 128, changed),
            fingerprint
        );
    }
    assert_ne!(
        convolution_fingerprint(owner.fingerprint(), shape, 256, selected),
        fingerprint
    );
    assert_ne!(
        convolution_fingerprint("another-owner", shape, 128, selected),
        fingerprint
    );
}

#[test]
fn backward_data_filters_its_own_algorithm_domain_and_actual_fma_workspace() {
    let direction = ConvolutionDirection::BackwardData;
    let candidate = ForwardPerformance {
        algo: 5,
        status: ffi::SUCCESS,
        time: 0.,
        memory: 64,
        determinism: ffi::DETERMINISTIC,
        math_type: 3,
        reserved: [0; 3],
    };
    let candidates = [
        ForwardPerformance {
            algo: 6,
            ..candidate
        },
        ForwardPerformance {
            determinism: 0,
            ..candidate
        },
        ForwardPerformance {
            math_type: 0,
            ..candidate
        },
        ForwardPerformance {
            memory: 65,
            ..candidate
        },
        candidate,
    ];
    assert_eq!(
        choose_algorithm_direction(&candidates, 64, CudnnConvScalar::F32Fma, direction)
            .unwrap()
            .algo,
        5
    );
    assert!(
        choose_algorithm_direction(&candidates, 63, CudnnConvScalar::F32Fma, direction).is_none()
    );
    let selected = ConvolutionAlgorithm {
        algo: 5,
        math_type: 3,
        required_bytes: 64,
    };
    assert!(selected
        .validate_direction(64, CudnnConvScalar::F32Fma, direction)
        .is_ok());
    assert!(ConvolutionAlgorithm {
        algo: 6,
        ..selected
    }
    .validate_direction(64, CudnnConvScalar::F32Fma, direction)
    .is_err());
    assert!(selected.validate_workspace(256, 64).is_ok());
    assert!(selected.validate_workspace(256, 128).is_err());

    let mut failed = false;
    assert!(prepare_convolution_selection_direction(
        &mut failed,
        63,
        CudnnConvScalar::F32Fma,
        direction,
        || Ok(Some(selected))
    )
    .is_err());
    assert!(!failed);
    assert!(prepare_convolution_selection_direction(
        &mut failed,
        64,
        CudnnConvScalar::F32Fma,
        direction,
        || Err("backward query failed".into())
    )
    .is_err());
    assert!(failed);
}

#[test]
fn transposed_prepared_identity_cannot_be_used_as_forward_or_with_another_owner() {
    let owner = Arc::new(CudaCudnnOwner {
        inner: Mutex::new(None),
        fingerprint: "test-backward-owner".into(),
        workspace_limit_bytes: 128,
    });
    // Dual grouped geometry: transposed dy [2,6,8,9] -> dx [2,4,8,9],
    // with IOHW [6,2,3,3], matching the ordinary forward descriptors.
    let shape = CudnnConv2dDescriptor {
        scalar: CudnnConvScalar::F32Fma,
        ..convolution_shape()
    };
    let selected = ConvolutionAlgorithm {
        math_type: 3,
        ..selected_algorithm()
    };
    let direction = ConvolutionDirection::BackwardData;
    let fingerprint =
        convolution_direction_fingerprint(owner.fingerprint(), shape, 128, selected, direction);
    let forward_fingerprint = convolution_fingerprint(owner.fingerprint(), shape, 128, selected);
    assert_ne!(fingerprint, forward_fingerprint);
    let prepared = PreparedConv {
        workspace_limit_bytes: 128,
        owner: owner.clone(),
        shape: shape.into(),
        direction,
        selected,
        fingerprint: fingerprint.clone(),
    };
    assert!(prepared
        .validate_transposed_invocation(&owner, shape, Some(&fingerprint))
        .is_ok());
    assert!(prepared
        .validate_invocation(&owner, shape, Some(&fingerprint))
        .is_err());
    assert!(prepared
        .validate_transposed_invocation(&owner, shape, Some(&forward_fingerprint))
        .is_err());
    let another = Arc::new(CudaCudnnOwner {
        inner: Mutex::new(None),
        fingerprint: owner.fingerprint.clone(),
        workspace_limit_bytes: 128,
    });
    assert!(prepared
        .validate_transposed_invocation(&another, shape, Some(&fingerprint))
        .is_err());
    let swapped = CudnnConv2dDescriptor {
        input: shape.output,
        output: shape.input,
        ..shape
    };
    assert!(prepared
        .validate_transposed_invocation(&owner, swapped, Some(&fingerprint))
        .is_err());
    let forward = PreparedConv {
        workspace_limit_bytes: 128,
        owner: owner.clone(),
        shape: shape.into(),
        direction: ConvolutionDirection::Forward,
        selected,
        fingerprint: forward_fingerprint.clone(),
    };
    assert!(forward
        .validate_invocation(&owner, shape, Some(&forward_fingerprint))
        .is_ok());
    assert!(forward
        .validate_transposed_invocation(&owner, shape, Some(&forward_fingerprint))
        .is_err());
}

#[test]
fn prepared_policy_rejection_keeps_owner_reusable_but_query_failure_quarantines() {
    let mut failed = false;
    assert!(prepare_convolution_selection(&mut failed, 128, || Ok(None)).is_err());
    assert!(!failed);
    assert!(
        prepare_convolution_selection(&mut failed, 32, || { Ok(Some(selected_algorithm())) })
            .is_err()
    );
    assert!(!failed);
    assert_eq!(
        prepare_convolution_selection(&mut failed, 128, || Ok(Some(selected_algorithm()))).unwrap(),
        selected_algorithm()
    );
    assert!(!failed);
    assert!(
        prepare_convolution_selection(&mut failed, 128, || Err("query failed".into())).is_err()
    );
    assert!(failed);
    let mut retried = false;
    assert!(prepare_convolution_selection(&mut failed, 128, || {
        retried = true;
        Ok(Some(selected_algorithm()))
    })
    .is_err());
    assert!(!retried);
}

#[test]
fn native_convolution_errors_and_unwinds_quarantine_without_retry() {
    let mut failed = false;
    assert_eq!(guarded_convolution(&mut failed, || Ok(7)).unwrap(), 7);
    assert!(!failed);
    assert!(guarded_convolution::<()>(&mut failed, || Err("native failure".into())).is_err());
    assert!(failed);
    let mut retried = false;
    assert!(guarded_convolution(&mut failed, || {
        retried = true;
        Ok(())
    })
    .is_err());
    assert!(!retried);

    let mut failed = false;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _: Result<(), String> = guarded_convolution(&mut failed, || panic!("native unwind"));
    }));
    assert!(result.is_err());
    assert!(failed);
}

#[test]
fn automatic_cudnn_requires_the_backend_major_and_accepts_compatible_minor() {
    assert!(super::validate_discovered_cuda_major(12090, 12080).is_ok());
    assert!(super::validate_discovered_cuda_major(13000, 12080).is_err());
    assert!(super::validate_discovered_cuda_major(0, 12080).is_err());
}
