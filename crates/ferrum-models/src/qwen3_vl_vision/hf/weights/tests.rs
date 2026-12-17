use super::super::tests::{compile, config, processor};
use super::*;
use crate::qwen3_vl_vision::comfy::tests::fixture;
use ferrum_execution::component::CompiledTensorComponent;
use ferrum_kernels::backend::reference::{ReferenceDeviceRuntime, ReferenceVNextComposition};

fn setup() -> (
    tempfile::TempDir,
    Qwen3VLVisionHfWeightAdapter,
    CompiledTensorComponent<ReferenceDeviceRuntime>,
) {
    let c = config(&processor(16, 1024), 4, 6);
    let (dir, archive) = fixture::Original::new(&c.base).archive();
    let source = Arc::new(ComfyCanonicalWeightSource::new(archive).unwrap());
    let adapter = Qwen3VLVisionHfWeightAdapter::new(&c, source, fixture::limits()).unwrap();
    let r = ReferenceVNextComposition::create(DeviceId::new("device.hf.install").unwrap()).unwrap();
    (dir, adapter, compile(&c, &r))
}

#[test]
fn fenced_installation_promotes_every_component_in_one_exactly_admitted_slot() {
    let (_dir, adapter, compiled) = setup();
    let plan = compiled.executable().execution_plan();
    let family = compiled.family();
    let host =
        HostMemoryAccount::with_allocation_alignment(fixture::host(8 << 20).limits(), 64).unwrap();
    let peak = adapter
        .maximum_group_backing_bytes(family, plan, &host)
        .unwrap();
    let scope = host
        .reserve_scope(&[(HostMemoryClass::WeightBacking, peak)])
        .unwrap();
    let view = scope.account();
    let source = Installation::new(&adapter, &view);
    let components = &family.stored_weight_schema().unwrap().components;
    let first = &components[0];
    assert!(source.component(first).is_err());
    assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
    source
        .bind(family, plan, StaticWeightSourceRetention::FencedCopy)
        .unwrap();
    assert!(source
        .bind(family, plan, StaticWeightSourceRetention::FencedCopy)
        .is_err());
    assert_eq!(host.usage().unwrap().allocated_bytes(), peak);
    let mut altered = first.clone();
    altered.required = !first.required;
    assert!(source.component(&altered).is_err());
    let payload = source.component(first).unwrap();
    let ptr = payload.bytes().as_ptr();
    let alias = payload.retained_host_memory().unwrap().clone();
    drop(payload);
    assert!(source.component(&components[1]).is_err());
    drop(alias);
    let other = fixture::host(8 << 20);
    let fresh = adapter.weight_source(&other);
    for c in components {
        let actual = source.component(c).unwrap();
        assert_eq!(actual.bytes().as_ptr(), ptr);
        assert_eq!(actual.bytes(), fresh.component(c).unwrap().bytes());
    }
    assert_eq!(host.usage().unwrap().allocated_bytes(), peak);
    drop(source);
    assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
    scope.close().unwrap();
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);

    let denied = host
        .reserve_scope(&[(HostMemoryClass::WeightBacking, peak - 1)])
        .unwrap();
    let view = denied.account();
    let source = Installation::new(&adapter, &view);
    assert!(source
        .bind(family, plan, StaticWeightSourceRetention::FencedCopy)
        .is_err());
    assert!(source.component(first).is_err());
    assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
    denied.close().unwrap();
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn unknown_retention_preserves_independent_owners_and_rejects_a_foreign_plan() {
    let (_dir, adapter, compiled) = setup();
    let plan = compiled.executable().execution_plan();
    let family = compiled.family();
    let host = fixture::host(8 << 20);
    let source = Installation::new(&adapter, &host);
    source
        .bind(
            family,
            plan,
            StaticWeightSourceRetention::UnknownOrPlanRetained,
        )
        .unwrap();
    assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
    let components = &family.stored_weight_schema().unwrap().components;
    let first = source.component(&components[0]).unwrap();
    let second = source.component(&components[1]).unwrap();
    assert_ne!(first.bytes().as_ptr(), second.bytes().as_ptr());
    drop((first, second));
    assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
    let r = ReferenceVNextComposition::create(DeviceId::new("device.hf.foreign").unwrap()).unwrap();
    let other = compile(&config(&processor(16, 1024), 6, 4), &r);
    let source = Installation::new(&adapter, &host);
    assert!(source
        .bind(
            other.family(),
            plan,
            StaticWeightSourceRetention::FencedCopy
        )
        .is_err());
    assert!(source.component(&components[0]).is_err());
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}
