use super::*;

struct CurrentAndPredecessor;
impl TokenHistoryRows for CurrentAndPredecessor {
    fn fill_rows(&self, prior: &[u32], current: &[u32], destination: &mut [u8]) -> Result<()> {
        let mut previous = prior.last().copied().unwrap_or(0);
        for (&token, row) in current.iter().zip(destination.chunks_exact_mut(8)) {
            row[..4].copy_from_slice(&previous.to_le_bytes());
            row[4..].copy_from_slice(&token.to_le_bytes());
            previous = token;
        }
        Ok(())
    }
}

fn binding() -> BoundTokenHistoryInput {
    BoundTokenHistoryInput {
        input: TokenHistoryInput::new(
            ProgramValueId::new("value.input.history").unwrap(),
            ElementType::U32,
            vec![2],
            Arc::new(CurrentAndPredecessor),
        )
        .unwrap(),
        ports: [(2, "node.first"), (3, "node.second")]
            .into_iter()
            .map(|(ordinal, name)| InputPort {
                node: NodeId::new(name).unwrap(),
                ordinal,
            })
            .collect(),
    }
}

fn words(upload: &SubmissionWaveInputUpload) -> Vec<u32> {
    upload
        .bytes()
        .chunks_exact(4)
        .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
        .collect()
}

#[test]
fn per_request_decode_and_chunk_uploads_share_only_compiled_ports() {
    let binding = binding();
    let mut uploads = Vec::new();
    binding
        .legacy_uploads(&mut uploads, 0, &[3, 4, 9], 2..3)
        .unwrap();
    binding
        .legacy_uploads(&mut uploads, 1, &[1, 7, 9, 2], 2..4)
        .unwrap();
    for (upload, (index, expected)) in uploads.iter().zip([
        (0, &[4, 9][..]),
        (0, &[4, 9]),
        (1, &[7, 9, 9, 2]),
        (1, &[7, 9, 9, 2]),
    ]) {
        assert_eq!(upload.participant_index(), index);
        assert_eq!(upload.logical_offset_bytes(), 16);
        assert_eq!(words(upload), expected);
    }
    assert_eq!(uploads.len(), 4);
    assert!(binding.legacy_uploads(&mut uploads, 2, &[9], 2..3).is_err());
    assert_eq!(uploads.len(), 4);
}

#[test]
fn narrowed_managed_prefill_retains_one_charged_owner_for_all_consumers() {
    let host = HostMemoryAccount::with_allocation_alignment(
        HostMemoryLimits::new(
            1024,
            HostMemoryClassLimits {
                input_preprocess_bytes: 1024,
                output_bytes: 1024,
                transfer_staging_bytes: 0,
                weight_backing_bytes: 0,
            },
        )
        .unwrap(),
        16,
    )
    .unwrap();
    let binding = binding();
    let work = [ManagedCausalIoWork {
        immediate_tokens: 3,
        mask_upload: true,
        output: ManagedCausalReadback::GreedyToken,
    }];
    let requirement = |inputs: &[TokenHistoryInput]| {
        managed_io::requirements_with_inputs(
            &host,
            4,
            ManagedCausalIoProfile::ManagedGreedyBf16V1,
            &work,
            None,
            inputs.iter(),
        )
        .unwrap()
    };
    let base = requirement(&[]);
    let with_rows = requirement(std::slice::from_ref(&binding.input));
    assert_eq!(
        with_rows.input_bytes - base.input_bytes,
        host.backing_bytes(24).unwrap()
    );
    let mut buffer = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, 24)
        .unwrap();
    binding.fill(&[7, 8, 9, 10], 1..4, buffer.as_mut()).unwrap();
    let owner = buffer.freeze();
    let mut uploads = Vec::new();
    binding
        .managed_uploads(&mut uploads, 0, 1, 2, &owner)
        .unwrap();
    drop(owner);
    assert_eq!(uploads.len(), 2);
    assert_eq!(uploads[0].logical_offset_bytes(), 8);
    assert_eq!(words(&uploads[0]), [7, 8, 8, 9]);
    assert!(uploads[0]
        .managed_bytes()
        .unwrap()
        .same_region(uploads[1].managed_bytes().unwrap()));
    drop(uploads);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}
