use super::*;
use safetensors::{
    tensor::{serialize_to_file, TensorView},
    Dtype,
};
use std::num::NonZeroUsize;

#[test]
fn generated_product_rebases_expansion_and_uses_the_exact_comfy_sibling() {
    let temp = tempfile::tempdir().unwrap();
    let model = temp.path().join("custom");
    let library = temp.path().join("libcudnn.so.9");
    let budget = 24usize << 30;
    let options = DirectoryOptions::from_cli(
        0.75,
        NonZeroUsize::new(budget),
        Some(3),
        "cuda",
        Some("2"),
        Some(library.clone()),
    )
    .unwrap();
    for (options, batch) in [(&options, 3), (&options.single_request(), 1)] {
        let config = PH3ImageProductConfig::for_directory(&model, options).unwrap();
        let PH3ImageBackendConfig::Cuda(backend) = &config.backend;
        assert_eq!(backend.pipeline.maximum_batch_size, batch);
        assert_eq!(config.serving.as_ref().unwrap().max_num_seqs, batch);
        assert_eq!(config.model, "custom");
        assert_eq!(config.metadata_directory, model);
        let paths = PH3ImageArchivePaths::comfy_layout(temp.path().join("P-H3-Image-Comfy"));
        assert_eq!(config.archives.text_encoder, paths.text_encoder);
        assert_eq!(config.archives.transformer, paths.transformer);
        assert_eq!(config.archives.vae, paths.vae);
        let PH3ImagePromptExpansionConfig::Enabled(expansion) = &config.prompt_expansion else {
            panic!("the original prompt expansion must be enabled")
        };
        assert_eq!(expansion.semantic_directory, model.join("prompt_upsampler"));
        assert_eq!(
            expansion.tokenizer_directory,
            model.join("prompt_upsampler_processor")
        );
        assert!(expansion
            .bf16_archive
            .starts_with(&expansion.semantic_directory));
        assert_eq!(
            expansion.processor_config,
            expansion.tokenizer_directory.join("processor_config.json")
        );
        assert_eq!(backend.cudnn.library_path.as_ref(), Some(&library));
        assert_eq!(backend.ordinal, 2);
        assert_eq!(backend.usable_memory_bytes, budget as u64);
        let error = format!("{:#}", expansion.inspect().unwrap_err());
        assert!(
            error.contains("prompt_upsampler") && error.contains("config.json"),
            "{error}"
        );
    }
    assert_eq!(std::fs::read_dir(temp.path()).unwrap().count(), 0);
}

#[test]
fn ph3_budget_must_fit_native_reservations_and_a_single_installation() {
    let temp = tempfile::tempdir().unwrap();
    let options =
        DirectoryOptions::from_cli(0.9, NonZeroUsize::new(1 << 30), None, "cuda", None, None)
            .unwrap();
    let error = format!(
        "{:#}",
        PH3ImageProductConfig::for_directory(temp.path(), &options).unwrap_err()
    );
    assert!(error.contains("memory budget"), "{error}");
    let report = PH3Preflight {
        model: "local".to_owned(),
        preset: "test",
        metadata_directory: temp.path().to_owned(),
        weights_directory: temp.path().to_owned(),
        host_bytes: 100,
        device_bytes: 500,
        device_ceiling_bytes: 700,
        maximum_batch_size: 1,
    };
    let mut memory = DeviceMemorySnapshot {
        capacity_bytes: 1000,
        available_bytes: 800,
        source: "fixture".into(),
    };
    assert_eq!(report.check_budget(&memory, 1.0).unwrap(), 700);
    assert_eq!(report.check_budget(&memory, 0.5).unwrap(), 500);
    assert!(report.check_budget(&memory, 0.499).is_err());
    memory.available_bytes = 500;
    assert_eq!(report.check_budget(&memory, 1.0).unwrap(), 500);
    memory.available_bytes -= 1;
    assert!(report.check_budget(&memory, 1.0).is_err());
}

#[cfg(feature = "cuda")]
#[test]
fn directory_uses_observed_cuda_memory_and_json_keeps_its_explicit_ceiling() {
    use crate::commands::image_product::factory::PreparedBackend;
    use ferrum_engine::image_generation::cuda::ImageCudaMemoryPolicy;
    let temp = tempfile::tempdir().unwrap();
    let library = temp.path().join("libcudnn.so.9");
    // Resolving the policy needs a regular path, never a device or dlopen.
    std::fs::write(&library, "configuration only").unwrap();
    let budget = 25usize << 30;
    let options = DirectoryOptions::from_cli(
        0.75,
        NonZeroUsize::new(budget),
        None,
        "cuda",
        None,
        Some(library.clone()),
    )
    .unwrap();
    let config = PH3ImageProductConfig::for_directory(&temp.path().join("test"), &options).unwrap();
    let resolve = |utilization| {
        let PreparedBackend::PH3Cuda(backend, None) =
            PreparedBackend::from_p_h3_config(&config, utilization).unwrap()
        else {
            panic!("P-H3 must resolve to CUDA");
        };
        assert_eq!(backend.cudnn.library_path, library.canonicalize().unwrap());
        backend.memory
    };
    let ImageCudaMemoryPolicy::AutoAvailable {
        utilization,
        maximum_bytes,
    } = resolve(Some(options.utilization))
    else {
        panic!("directory must observe actual CUDA memory");
    };
    assert_eq!(utilization.ratio(), options.utilization);
    assert_eq!(maximum_bytes.unwrap().get(), budget as u64);
    assert!(
        matches!(resolve(None), ImageCudaMemoryPolicy::ExplicitTotal(bytes) if bytes.get() == budget as u64)
    );
}

#[test]
fn expansion_storage_is_inferred_from_language_headers_not_the_filename() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("expansion_bf16.safetensors");
    for (embedding, layer) in [
        (Dtype::BF16, Dtype::BF16),
        (Dtype::F16, Dtype::BF16),
        (Dtype::BF16, Dtype::F16),
    ] {
        serialize_to_file(
            [
                (
                    "model.language_model.embed_tokens.weight",
                    TensorView::new(embedding, vec![1], &[0, 0]).unwrap(),
                ),
                (
                    "model.language_model.layers.0.self_attn.q_proj.weight",
                    TensorView::new(layer, vec![1], &[0, 0]).unwrap(),
                ),
                (
                    "model.visual.extra",
                    TensorView::new(Dtype::F32, vec![1], &[0; 4]).unwrap(),
                ),
            ],
            &None,
            &path,
        )
        .unwrap();
        assert_eq!(
            check_bf16(&path).is_ok(),
            embedding == Dtype::BF16 && layer == Dtype::BF16
        );
    }
}
