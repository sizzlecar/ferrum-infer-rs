use super::*;
use crate::test_support::vnext_core_contract::TestRegistry;

#[test]
fn prepared_family_digest_preserves_wire_and_equality_across_clones_and_revalidation() {
    let registry = TestRegistry::new();
    let family = registry.prepare();
    let clone = family.clone();
    let wire = serde_json::to_vec(&family).unwrap();
    let package = PreparedModelFamily::decode_untrusted(&wire).unwrap();
    // The independent untrusted representation retains the original fields,
    // their order and the string form of the configuration digest.
    assert!(std::mem::size_of_val(&family) <= std::mem::size_of_val(&package));
    let original = serde_json::to_vec(&package).unwrap();
    assert_eq!(wire, original);
    let digest = Sha256::digest(&original);
    let expected = format!("{digest:x}");
    assert!(family.fingerprint.lock().unwrap().is_none());
    assert_eq!(clone.fingerprint().unwrap(), expected);
    assert_eq!(*family.fingerprint.lock().unwrap(), Some(digest));
    assert_eq!(family.fingerprint().unwrap(), expected);
    assert_eq!(serde_json::to_vec(&family).unwrap(), wire);

    let rebuilt = package.revalidate(&registry).unwrap();
    assert!(rebuilt.fingerprint.lock().unwrap().is_none());
    assert_eq!(rebuilt, family);
    assert_eq!(rebuilt.fingerprint().unwrap(), expected);
    assert_eq!(rebuilt, clone);

    let mut forged = serde_json::to_value(&family).unwrap();
    forged["fingerprint"] = expected.into();
    assert!(PreparedModelFamily::decode_untrusted(&serde_json::to_vec(&forged).unwrap()).is_err());
}

#[test]
fn simultaneous_clones_share_one_digest_without_sharing_between_preparations() {
    let registry = TestRegistry::new();
    let family = registry.prepare();
    let other = registry.prepare();
    let copy = family.clone();
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let task = scope.spawn(|| {
            barrier.wait();
            copy.fingerprint().unwrap()
        });
        barrier.wait();
        assert_eq!(family.fingerprint().unwrap(), task.join().unwrap());
    });
    assert!(Arc::ptr_eq(&family.fingerprint, &copy.fingerprint));
    assert!(other.fingerprint.lock().unwrap().is_none());
    assert_eq!(other, family);
}

#[test]
fn serialization_failure_leaves_the_first_success_available_to_all_clones() {
    let family = TestRegistry::new().prepare();
    let clone = family.clone();
    let error = prepared_family_digest(&family.fingerprint, || {
        Err(serde_json::Error::io(std::io::Error::other(
            "serialization failed",
        )))
    })
    .unwrap_err();
    assert!(matches!(error, VNextError::Serialization { .. }));
    assert!(clone.fingerprint.lock().unwrap().is_none());
    let expected = Sha256::digest(serde_json::to_vec(&family).unwrap());
    assert_eq!(clone.fingerprint().unwrap(), format!("{expected:x}"));
    let cached = prepared_family_digest(&family.fingerprint, || {
        panic!("a successful digest must never serialize again")
    })
    .unwrap();
    assert_eq!(cached, expected);
}
