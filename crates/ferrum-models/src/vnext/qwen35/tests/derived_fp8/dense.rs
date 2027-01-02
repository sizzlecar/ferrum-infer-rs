//! Dense block FP8 model preparation from a local snapshot.

use super::*;

#[test]
#[ignore = "requires fixed Qwen/Qwen3.5-0.8B BF16 snapshot; writes derived model under TMPDIR"]
fn derives_fixed_qwen35_08b_block_fp8_snapshot_for_cuda_e2e() {
    let source_input = fixed_qwen35_08b_snapshot_dir();
    let source_dir = std::fs::canonicalize(&source_input).unwrap_or_else(|error| {
        panic!(
            "fixed Qwen/Qwen3.5-0.8B@{QWEN35_08B_REVISION} snapshot is absent at \
                     {source_input:?}; populate the standard Hugging Face cache first: {error}"
        )
    });
    assert!(
        source_dir.is_dir(),
        "source is not a directory: {source_dir:?}"
    );
    assert!(
        source_dir
            .components()
            .any(|component| component.as_os_str() == QWEN35_08B_REVISION),
        "source path must bind fixed revision {QWEN35_08B_REVISION}: {source_dir:?}"
    );

    let source_config_bytes = std::fs::read(source_dir.join("config.json"))
        .unwrap_or_else(|error| panic!("read source config.json: {error}"));
    let mut derived_config: Value = serde_json::from_slice(&source_config_bytes)
        .unwrap_or_else(|error| panic!("parse source config.json: {error}"));
    assert!(
        derived_config
            .get("quantization_config")
            .is_none_or(Value::is_null),
        "fixed source top-level quantization_config must be absent or null"
    );
    assert!(
        derived_config
            .get("text_config")
            .and_then(|text| text.get("quantization_config"))
            .is_none_or(Value::is_null),
        "fixed source nested quantization_config must be absent or null"
    );
    let source_text = Qwen35TextConfig::from_hf_config_value(&derived_config).unwrap();
    assert!(!source_text.is_moe());
    assert_eq!(source_text.hidden_size, 1024);
    assert_eq!(source_text.num_hidden_layers, 24);
    assert_eq!(source_text.linear_attention_layers(), 18);
    assert_eq!(source_text.full_attention_layers(), 6);
    assert!(source_text.tie_word_embeddings);
    assert!(source_text.quantization.is_none());

    let source_archive = SafetensorsArchive::open(&source_dir).unwrap();
    assert_eq!(
        source_archive.tensor_count(),
        QWEN35_08B_SOURCE_TENSOR_COUNT
    );
    let source_payload_bytes = source_archive
        .tensor_names()
        .try_fold(0_u64, |total, name| {
            let bytes = source_archive.tensor(name).unwrap().bytes().len();
            total.checked_add(u64::try_from(bytes).unwrap())
        })
        .expect("source payload byte total does not overflow");
    assert_eq!(
        source_payload_bytes, QWEN35_08B_SOURCE_PAYLOAD_BYTES,
        "fixed source payload identity drifted"
    );
    if source_dir.join("model.safetensors.index.json").is_file() {
        let index: Value = serde_json::from_slice(
            &std::fs::read(source_dir.join("model.safetensors.index.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            index["metadata"]["total_size"].as_u64(),
            Some(source_payload_bytes),
            "source index total_size must equal tensor payload bytes"
        );
    }
    let source_inventory = Qwen35WeightInventory::from_names(source_archive.tensor_names());
    let source_plan = source_inventory
        .detect_prefix_and_resolve(&source_text)
        .unwrap();
    source_inventory
        .partition_resolved_plan(&source_plan)
        .unwrap()
        .require_no_unknown()
        .unwrap();

    let resolved = source_plan.global_tensors.iter().chain(
        source_plan
            .layers
            .iter()
            .flat_map(|layer| layer.tensors.iter()),
    );
    let mut role_by_source = BTreeMap::<String, String>::new();
    let mut quantized_sources = BTreeSet::<String>::new();
    let mut dense_exclusions = BTreeSet::from(["lm_head".to_owned()]);
    for weight in resolved.filter(|weight| weight.present) {
        let Qwen35ResolvedWeightSource::Dense { values } = weight
            .source
            .as_ref()
            .expect("present source has a typed bundle")
        else {
            panic!(
                "fixed BF16 source unexpectedly contains quantized role {:?}",
                weight.role
            );
        };
        assert!(
            role_by_source
                .insert(values.clone(), weight.role.clone())
                .is_none(),
            "typed source {values:?} is referenced by more than one role"
        );
        if block_fp8_derived_quantizes_role(&weight.role) {
            let tensor = source_archive.tensor(values).unwrap();
            assert_eq!(tensor.dtype(), Dtype::BF16, "projection {values:?}");
            assert_eq!(tensor.shape().len(), 2, "projection {values:?}");
            assert!(values.ends_with(".weight"), "projection {values:?}");
            assert!(quantized_sources.insert(values.clone()));
        } else if BLOCK_FP8_ELIGIBLE_PROJECTION_ROLES.contains(&weight.role.as_str()) {
            let module = values
                .strip_suffix(".weight")
                .unwrap_or_else(|| panic!("dense projection {values:?} lacks .weight suffix"));
            dense_exclusions.insert(module.to_owned());
        }
    }
    assert_eq!(quantized_sources.len(), QWEN35_08B_DERIVED_FP8_PAIR_COUNT);
    assert_eq!(
        dense_exclusions.len(),
        QWEN35_08B_TYPED_DENSE_EXCLUSION_COUNT
    );

    let mut derived_scales = BTreeMap::<String, Arc<[u8]>>::new();
    for values in &quantized_sources {
        let scale_name = format!(
            "{}.weight_scale_inv",
            values.strip_suffix(".weight").unwrap()
        );
        assert!(
            !source_archive.contains(&scale_name),
            "derived sidecar would collide with source tensor {scale_name:?}"
        );
        let tensor = source_archive.tensor(values).unwrap();
        let [n, k] = tensor.shape() else {
            unreachable!("quantized source rank was preflighted")
        };
        let n = usize::try_from(*n).expect("N fits usize");
        let k = usize::try_from(*k).expect("K fits usize");
        let scales = derive_block_fp8_scales(tensor.bytes(), n, k, values).unwrap();
        assert!(derived_scales.insert(values.clone(), scales).is_none());
    }

    let source_shards = source_archive
        .tensor_names()
        .map(|name| {
            source_archive
                .tensor(name)
                .unwrap()
                .source_file()
                .to_owned()
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(source_shards.len(), 1, "fixed source must use one shard");
    let source_shard = source_dir.join(source_shards.iter().next().unwrap());
    let source_header_metadata = safetensors_file_metadata(&source_shard).unwrap();

    let quantization_config = serde_json::json!({
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "modules_to_not_convert": dense_exclusions,
        "quant_method": "fp8",
        "weight_block_size": [128, 128]
    });
    assert_eq!(quantization_config.as_object().unwrap().len(), 5);
    let root = derived_config
        .as_object_mut()
        .expect("fixed source config root is an object");
    let nested = root
        .get_mut("text_config")
        .and_then(Value::as_object_mut)
        .expect("fixed source has text_config object");
    assert!(
        nested
            .remove("quantization_config")
            .is_none_or(|value| value.is_null()),
        "fixed source nested quantization_config must be absent or null"
    );
    root.insert(
        "quantization_config".to_owned(),
        quantization_config.clone(),
    );
    assert_eq!(
        Qwen35TextConfig::from_hf_config_value(&derived_config)
            .unwrap()
            .quantization
            .as_ref()
            .and_then(Qwen35QuantizationConfig::as_fp8)
            .unwrap()
            .modules_to_not_convert
            .len(),
        QWEN35_08B_TYPED_DENSE_EXCLUSION_COUNT
    );

    let output_dir = create_unique_derived_model_dir("qwen35-08b-block-fp8").unwrap();
    assert_ne!(output_dir, source_dir);
    copy_snapshot_metadata_files(&source_dir, &output_dir).unwrap();
    let mut config_bytes = serde_json::to_vec_pretty(&derived_config).unwrap();
    config_bytes.push(b'\n');
    write_new_file(&output_dir.join("config.json"), &config_bytes).unwrap();

    let mut views = Vec::<(String, DerivedSafetensorsView<'_>)>::new();
    let mut output_weight_map = BTreeMap::<String, String>::new();
    const OUTPUT_SHARD: &str = "model-00001-of-00001.safetensors";
    for name in source_archive.tensor_names() {
        let source = source_archive.tensor(name).unwrap();
        let shape = usize_shape(source.shape(), name).unwrap();
        if let Some(scales_bf16_le) = derived_scales.get(name) {
            let scale_name = format!("{}.weight_scale_inv", name.strip_suffix(".weight").unwrap());
            let [n, k] = shape.as_slice() else {
                unreachable!("quantized source rank was preflighted")
            };
            let (n, k) = (*n, *k);
            views.push((
                name.to_owned(),
                DerivedSafetensorsView::BlockFp8Values {
                    source,
                    shape,
                    scales_bf16_le: Arc::clone(scales_bf16_le),
                },
            ));
            views.push((
                scale_name.clone(),
                DerivedSafetensorsView::BlockFp8Scales {
                    shape: vec![n.div_ceil(128), k.div_ceil(128)],
                    scales_bf16_le: Arc::clone(scales_bf16_le),
                },
            ));
            assert!(output_weight_map
                .insert(name.to_owned(), OUTPUT_SHARD.to_owned())
                .is_none());
            assert!(output_weight_map
                .insert(scale_name, OUTPUT_SHARD.to_owned())
                .is_none());
        } else {
            views.push((
                name.to_owned(),
                DerivedSafetensorsView::Borrowed { source, shape },
            ));
            assert!(output_weight_map
                .insert(name.to_owned(), OUTPUT_SHARD.to_owned())
                .is_none());
        }
    }
    assert_eq!(
        views.len(),
        QWEN35_08B_SOURCE_TENSOR_COUNT + QWEN35_08B_DERIVED_FP8_PAIR_COUNT
    );
    let output_payload_bytes = views
        .iter()
        .try_fold(0_u64, |total, (_, view)| {
            total.checked_add(u64::try_from(view.data_len()).unwrap())
        })
        .expect("derived payload byte total does not overflow");
    let output_shard = output_dir.join(OUTPUT_SHARD);
    assert!(!output_shard.exists());
    serialize_to_file(views, &source_header_metadata, &output_shard).unwrap();
    drop(derived_scales);
    drop(source_archive);

    let index = serde_json::json!({
        "metadata": {"total_size": output_payload_bytes},
        "weight_map": output_weight_map
    });
    let mut index_bytes = serde_json::to_vec_pretty(&index).unwrap();
    index_bytes.push(b'\n');
    write_new_file(
        &output_dir.join("model.safetensors.index.json"),
        &index_bytes,
    )
    .unwrap();

    for entry in std::fs::read_dir(&output_dir).unwrap() {
        let path = entry.unwrap().path();
        assert!(
            !std::fs::symlink_metadata(&path)
                .unwrap()
                .file_type()
                .is_symlink(),
            "derived output must materialize symlink {path:?}"
        );
    }
    assert_eq!(
        safetensors_file_metadata(&output_shard).unwrap(),
        source_header_metadata
    );
    let output_archive = SafetensorsArchive::open(&output_dir).unwrap();
    assert_eq!(output_archive.tensor_count(), output_weight_map.len());
    let reopened_payload_bytes = output_archive
        .tensor_names()
        .try_fold(0_u64, |total, name| {
            total.checked_add(
                u64::try_from(output_archive.tensor(name).unwrap().bytes().len()).unwrap(),
            )
        })
        .unwrap();
    assert_eq!(reopened_payload_bytes, output_payload_bytes);
    assert_eq!(
        index["metadata"]["total_size"].as_u64(),
        Some(output_payload_bytes)
    );

    let output_config: Value =
        serde_json::from_slice(&std::fs::read(output_dir.join("config.json")).unwrap()).unwrap();
    assert!(output_config["text_config"]
        .get("quantization_config")
        .is_none());
    assert_eq!(output_config["quantization_config"], quantization_config);
    let output_text = Qwen35TextConfig::from_hf_config_value(&output_config).unwrap();
    let output_inventory = Qwen35WeightInventory::from_names(output_archive.tensor_names());
    let output_plan = output_inventory
        .detect_prefix_and_resolve(&output_text)
        .unwrap();
    output_inventory
        .partition_resolved_plan(&output_plan)
        .unwrap()
        .require_no_unknown()
        .unwrap();
    let output_resolved = output_plan.global_tensors.iter().chain(
        output_plan
            .layers
            .iter()
            .flat_map(|layer| layer.tensors.iter()),
    );
    let output_pair_count = output_resolved
        .filter(|weight| {
            matches!(
                weight.source,
                Some(Qwen35ResolvedWeightSource::BlockFp8 { .. })
            )
        })
        .count();
    assert_eq!(output_pair_count, QWEN35_08B_DERIVED_FP8_PAIR_COUNT);

    let prepared = prepare_from_model_dir(&output_dir).unwrap();
    assert_eq!(
        prepared
            .family()
            .stored_weight_schema()
            .unwrap()
            .format_id
            .as_str(),
        "weight-format.safetensors.fp8-e4m3-block-grid-inverse-scale"
    );
    let mut prepared_pairs = Vec::new();
    for tensor in &prepared.family().stored_weight_schema().unwrap().tensors {
        collect_block_fp8_source_pairs(&tensor.physical_layout, &mut prepared_pairs);
    }
    assert_eq!(prepared_pairs.len(), QWEN35_08B_DERIVED_FP8_PAIR_COUNT);

    println!(
        "FERRUM QWEN35 0.8B BLOCK-FP8 DERIVED SNAPSHOT PASS: {}",
        output_dir.display()
    );
}
