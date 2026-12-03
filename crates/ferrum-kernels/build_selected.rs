//! Validate independently selected CUDA packages before linking the locked set.
mod common {
    include!("build.rs");

    pub(super) fn run() {
        let selected = [
            (
                cfg!(feature = "cuda-sage-dense-attention"),
                ferrum_native_ops::sage_dense::OPERATOR,
                ferrum_native_ops::sage_dense::EXPORTS.as_slice(),
            ),
            (
                cfg!(feature = "cuda-cutlass-spatial-bf16-attention"),
                ferrum_native_ops::cutlass_spatial_bf16::OPERATOR,
                ferrum_native_ops::cutlass_spatial_bf16::EXPORTS.as_slice(),
            ),
            (
                cfg!(feature = "cuda-layer-norm-f32-affine-bf16-io"),
                ferrum_native_ops::layer_norm_f32_affine_bf16_io::OPERATOR,
                ferrum_native_ops::layer_norm_f32_affine_bf16_io::EXPORTS.as_slice(),
            ),
        ];
        if selected.iter().any(|(enabled, _, _)| *enabled) {
            let path = optional_non_empty_env(NATIVE_OPERATOR_SET_LOCK_ENV)
                .expect("selected CUDA operator requires a native operator-set lock");
            let capability = normalize_compute_capability(
                &env::var("CUDA_COMPUTE_CAP").unwrap_or_else(|_| detect_cuda_compute_cap()),
            );
            let target = env::var("TARGET").expect("Cargo target");
            let set = NativeOperatorArtifactSetLock::load_and_resolve_for_target(
                Path::new(&path),
                Some(&capability),
                &target,
            )
            .expect("resolve pinned CUDA artifacts");
            for (_, operator, exports) in selected.into_iter().filter(|entry| entry.0) {
                let mut matches = set
                    .artifacts
                    .iter()
                    .filter(|a| a.resolved.manifest.operator == operator);
                let manifest = &matches
                    .next()
                    .unwrap_or_else(|| panic!("{operator} missing from native lock"))
                    .resolved
                    .manifest;
                assert!(
                    matches.next().is_none()
                        && manifest.operator_abi_version == "1"
                        && exports
                            .iter()
                            .all(|name| manifest.exports.iter().any(|s| s == name)),
                    "locked {operator} has an incompatible ABI or export set"
                );
            }
        }
        main();
    }
}
fn main() {
    println!("cargo:rerun-if-changed=build_selected.rs");
    common::run();
}
