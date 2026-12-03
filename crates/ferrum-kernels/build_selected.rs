//! Keep the existing CUDA artifact-set builder and each optional extension independently identified.
mod common {
    include!("build.rs");

    pub(super) fn run() {
        if cfg!(feature = "cuda-sage-dense-attention") {
            let path = optional_non_empty_env(NATIVE_OPERATOR_SET_LOCK_ENV)
                .expect("cuda-sage-dense-attention requires a locked SM120 Sage artifact");
            let capability = normalize_compute_capability(
                &env::var("CUDA_COMPUTE_CAP").unwrap_or_else(|_| detect_cuda_compute_cap()),
            );
            let target = env::var("TARGET").expect("Cargo target");
            let set = NativeOperatorArtifactSetLock::load_and_resolve_for_target(
                Path::new(&path),
                Some(&capability),
                &target,
            )
            .expect("resolve pinned artifact set for dense Sage attention");
            let mut candidates = set.artifacts.iter().filter(|a| {
                a.resolved.manifest.operator == ferrum_native_ops::sage_dense::OPERATOR
            });
            let candidate = candidates
                .next()
                .expect("Sage operator missing in locked native set");
            let manifest = &candidate.resolved.manifest;
            assert!(
                candidates.next().is_none()
                    && manifest.operator_abi_version == "1"
                    && ferrum_native_ops::sage_dense::EXPORTS
                        .iter()
                        .all(|symbol| manifest.exports.iter().any(|n| n == symbol)),
                "locked dense Sage artifact has an incompatible ABI or export set"
            );
        }
        // This path also links, inventories and checks the binary of each additional locked package.
        main();
    }
}
fn main() {
    println!("cargo:rerun-if-changed=build_selected.rs");
    common::run();
}
