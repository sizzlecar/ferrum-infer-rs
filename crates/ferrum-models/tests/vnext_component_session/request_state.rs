//! Real Reference producer -> D2D request state -> repeated fixed steps.
use super::*;
use ferrum_execution::TensorSerialActor;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;
use std::sync::OnceLock;

const X: &str = "value.request.x";
const CACHE: &str = "value.request.cache";
const SECOND: &str = "value.request.second";
const MID: &str = "value.request.mid";
const Y: &str = "value.request.y";
const PROFILE: &str = "profile.request.d2d.bf16";

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Config {
    producer: bool,
    rows: u64,
    two_states: bool,
}
struct Family;
fn spec_with_rows(rows: u64) -> ProgramTensorSpec {
    ProgramTensorSpec {
        dimensions: vec![rows, 2],
        element_type: ElementType::Bf16,
        layout: ResolvedTensorLayout::Contiguous,
    }
}
fn states(config: &Config) -> Vec<StateSpec> {
    if config.producer {
        vec![]
    } else {
        let state = |name, value| StateSpec {
            id: id(name),
            value_id: id(value),
            tensor: spec_with_rows(config.rows),
            lifetime: StateLifetime::Request,
            capacity_demand: StateCapacityDemand::FixedPerScope,
            initialization: StateInitialization::None,
            checkpoint: StateCheckpointCapability::Unsupported,
        };
        let mut ports = vec![state("state.request.cache", CACHE)];
        if config.two_states {
            ports.push(state("state.request.second", SECOND));
        }
        ports
    }
}
impl ModelFamilyProvider for Family {
    type Config = Config;
    fn family_id(&self) -> &ModelFamilyId {
        static ID: OnceLock<ModelFamilyId> = OnceLock::new();
        ID.get_or_init(|| id("family.request.d2d"))
    }
    fn external_metadata_ids(&self) -> BTreeSet<ExternalModelMetadataId> {
        BTreeSet::from([id("metadata.request.d2d")])
    }
    fn validate_config_identity(&self, raw: &Value, config: &Config) -> Result<(), VNextError> {
        if *raw != serde_json::to_value(config).unwrap() {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "noncanonical fixture config".into(),
            });
        }
        Ok(())
    }
    fn validated_external_metadata_id(
        &self,
        raw: &Value,
        config: &Config,
    ) -> Result<ExternalModelMetadataId, VNextError> {
        self.validate_config_identity(raw, config)?;
        Ok(id("metadata.request.d2d"))
    }
    fn parse_config(&self, raw: &Value) -> Result<Config, VNextError> {
        serde_json::from_value(raw.clone()).map_err(|e| VNextError::InvalidExecutionPlan {
            reason: e.to_string(),
        })
    }
    fn weights(&self, _: &Config) -> Result<ModelWeights, VNextError> {
        Ok(ModelWeights::None)
    }
    fn numerical_profiles(&self, config: &Config) -> Result<FamilyNumericalProfiles, VNextError> {
        let profile = NumericalProfileId::new(PROFILE).unwrap();
        let mut boundaries = BTreeMap::from([(id(Y), ElementType::Bf16)]);
        if config.two_states {
            boundaries.insert(id(MID), ElementType::Bf16);
        }
        if config.producer {
            // CACHE is a node output only in the producer. The consumer's
            // identical tensor is described by its readonly StateSpec instead.
            boundaries.insert(id(CACHE), ElementType::Bf16);
        }
        FamilyNumericalProfiles::new(
            self.family_id(),
            ContractVersion::new(1, 0),
            vec![NumericalExecutionProfile {
                id: profile.clone(),
                family_id: self.family_id().clone(),
                version: ContractVersion::new(1, 0),
                kv_storage: vec![],
                primary_activation: id(Y),
                boundaries,
                states: states(config),
                operations: vec![NumericalOperationContract {
                    operation_id: id(PLAIN_RESIDUAL_ADD_BF16_OPERATION_ID),
                    version: ContractVersion::new(1, 0),
                    multiplication_type: Some(ElementType::F32),
                    accumulation_type: Some(ElementType::F32),
                    staged_arithmetic: None,
                    composite_arithmetic: None,
                }],
            }],
            vec![profile],
        )
    }
    fn semantic_program(
        &self,
        config: &Config,
        _: &NumericalExecutionProfile,
    ) -> Result<ModelProgram, VNextError> {
        let add = |name: &str, left: &str, right: &str, output: &str| ProgramNode {
            id: id(name),
            operation_id: id(PLAIN_RESIDUAL_ADD_BF16_OPERATION_ID),
            required_version: ContractVersion::new(1, 0),
            work: ProgramNodeWorkSpec::Fixed,
            inputs: vec![id(left), id(right)],
            outputs: vec![id(output)],
            attributes: BTreeMap::new(),
        };
        let mut nodes = Vec::new();
        if config.producer {
            nodes.push(add("node.request.cache", X, X, CACHE));
        }
        if config.two_states {
            nodes.push(add("node.request.combine", X, CACHE, MID));
            nodes.push(add("node.request.output", MID, SECOND, Y));
        } else {
            nodes.push(add("node.request.output", X, CACHE, Y));
        }
        ModelProgram::new(
            self.family_id().clone(),
            vec![id(X)],
            vec![ProgramBlock {
                id: "request".into(),
                nodes,
            }],
            states(config),
            vec![],
            if config.producer {
                vec![id(Y), id(CACHE)]
            } else {
                vec![id(Y)]
            },
        )?
        .with_input_tensor_specs(BTreeMap::from([(id(X), spec_with_rows(config.rows))]))
    }
    fn semantic_metadata(&self, _: &Config) -> Result<ModelSemanticMetadata, VNextError> {
        Ok(ModelSemanticMetadata::TensorComponent)
    }
}

fn host() -> HostMemoryAccount {
    HostMemoryAccount::new(
        HostMemoryLimits::new(
            32,
            HostMemoryClassLimits {
                input_preprocess_bytes: 16,
                output_bytes: 16,
                transfer_staging_bytes: 0,
                weight_backing_bytes: 0,
            },
        )
        .unwrap(),
    )
}
fn input(host: &HostMemoryAccount, values: [f32; 4]) -> ManagedHostTensor {
    let mut owner = host
        .allocate_zeroed(HostMemoryClass::InputPreprocess, 8)
        .unwrap();
    owner.as_mut().copy_from_slice(&bytes(&values));
    ManagedHostTensor::new(
        id(X),
        ResolvedTensorSpec::new(
            vec![2, 2],
            ElementType::Bf16,
            ResolvedTensorLayout::Contiguous,
        )
        .unwrap(),
        owner.freeze(),
    )
    .unwrap()
}
fn component(
    c: &ReferenceVNextComposition,
    host: &HostMemoryAccount,
    producer: bool,
) -> TensorComponentSession<ReferenceDeviceRuntime> {
    component_with_rows(c, host, producer, 2)
}
fn component_with_rows(
    c: &ReferenceVNextComposition,
    host: &HostMemoryAccount,
    producer: bool,
    rows: u64,
) -> TensorComponentSession<ReferenceDeviceRuntime> {
    component_config(
        c,
        host,
        Config {
            producer,
            rows,
            two_states: false,
        },
    )
}
fn component_config(
    c: &ReferenceVNextComposition,
    host: &HostMemoryAccount,
    config: Config,
) -> TensorComponentSession<ReferenceDeviceRuntime> {
    let Config { producer, rows, .. } = config;
    let family = TypedFamilyRegistration::new(Family)
        .prepare_with_profile(
            &serde_json::to_value(config).unwrap(),
            &NumericalProfileId::new(PROFILE).unwrap(),
        )
        .unwrap();
    let policy = TensorComponentPolicy::new(
        4096,
        c.runtime()
            .descriptor()
            .dynamic_storage_profiles
            .iter()
            .copied()
            .collect(),
    )
    .unwrap();
    let options =
        ProgramPlanCompileOptions::new(BTreeMap::from([(id(X), spec_with_rows(rows))])).unwrap();
    let compiled = CompiledTensorComponent::compile(
        family,
        c.registry(),
        c.catalog(),
        &policy,
        c.weight_materializers(),
        &options,
    )
    .unwrap();
    compiled
        .initialize(
            c.runtime().clone(),
            host.clone(),
            ComponentWeightSource::None,
            Fixture::init_config(if producer { "producer" } else { "consumer" }),
        )
        .unwrap()
}
fn close(session: TensorComponentSession<ReferenceDeviceRuntime>) {
    match session.close() {
        Ok(PlanRuntimeCloseOutcome::Closed(_)) => (),
        Ok(PlanRuntimeCloseOutcome::Referenced { .. }) => panic!("unexpected live resource owner"),
        Err(e) => panic!("close failed: {:?}", e.failure()),
    }
}
fn mappings() -> Vec<TensorRequestStateMapping> {
    vec![TensorRequestStateMapping {
        source_output: id(CACHE),
        destination_state: id(CACHE),
        selection: TensorOutputSelection::Whole,
    }]
}

#[test]
fn recurrent_fixed_request_publishes_each_new_state_after_its_own_frame() {
    let c = ReferenceVNextComposition::create_with_capacity(id("device.recurrent"), 4096).unwrap();
    let host = host();
    let mut producer = component(&c, &host, true);
    let consumer = component(&c, &host, false);
    let mut actor = TensorSerialActor::new(c.runtime().clone()).unwrap();
    let run: RunId = id("run.recurrent");
    let request_id: RequestIdentity = id("request.recurrent");
    let mut request = consumer
        .begin_request_from_compiled_shape(run.clone(), request_id.clone())
        .unwrap();
    producer
        .execute_initializing_request_on_actor(
            &mut actor,
            run,
            request_id,
            vec![input(&host, [1., 2., 3., 4.])],
            &mut request,
            &mappings(),
        )
        .unwrap();
    close(producer);
    let recurrence = [TensorRequestStateMapping {
        source_output: id(Y),
        destination_state: id(CACHE),
        selection: TensorOutputSelection::Whole,
    }];
    let before = c.runtime().snapshot().readback_bytes;
    for value in [1., 2., 3.] {
        let outputs = request
            .execute_recurrent_on_actor(&mut actor, vec![input(&host, [value; 4])], &recurrence)
            .unwrap();
        assert!(outputs.is_empty());
    }
    assert_eq!(c.runtime().snapshot().readback_bytes, before);
    let last = request
        .execute_on_actor(&mut actor, vec![input(&host, [-1.; 4])])
        .unwrap();
    assert_eq!(last[0].bytes().bytes(), bytes(&[7., 9., 11., 13.]));
    let invalid = [TensorRequestStateMapping {
        source_output: id(X),
        ..recurrence[0].clone()
    }];
    let before_refusal = c.runtime().snapshot().readback_bytes;
    assert!(request
        .execute_recurrent_on_actor(&mut actor, vec![input(&host, [9.; 4])], &invalid)
        .is_err());
    assert!(request.execute(vec![input(&host, [9.; 4])]).is_err());
    assert_eq!(c.runtime().snapshot().readback_bytes, before_refusal);
    assert_eq!(
        request.close_or_confirm_abort().unwrap().disposition(),
        SequenceSessionTerminalDisposition::Aborted
    );
    close(consumer);
    assert_eq!(c.runtime().snapshot().live_allocations, 0);
}

#[test]
fn fixed_request_forwards_to_independent_consumer_without_host_readback() {
    let c = ReferenceVNextComposition::create_with_capacity(id("device.successor"), 4096).unwrap();
    let host = host();
    let mut producer = component(&c, &host, true);
    let first = component(&c, &host, false);
    let second = component(&c, &host, false);
    let mut actor = TensorSerialActor::new(c.runtime().clone()).unwrap();
    let run: RunId = id("run.successor");
    let id: RequestIdentity = id("request.successor");
    let mut current = first
        .begin_request(run.clone(), id.clone(), vec![input(&host, [0.; 4])])
        .unwrap();
    let mut next = second
        .begin_request(run.clone(), id.clone(), vec![input(&host, [0.; 4])])
        .unwrap();
    producer
        .execute_initializing_request_on_actor(
            &mut actor,
            run,
            id,
            vec![input(&host, [1., 2., 3., 4.])],
            &mut current,
            &mappings(),
        )
        .unwrap();
    close(producer);
    let before = c.runtime().snapshot().readback_bytes;
    let map = TensorRequestStateMapping {
        source_output: super::id(Y),
        destination_state: super::id(CACHE),
        selection: TensorOutputSelection::Whole,
    };
    assert!(current
        .execute_initializing_request_on_actor(
            &mut actor,
            vec![input(&host, [2.; 4])],
            &mut next,
            &[map]
        )
        .unwrap()
        .is_empty());
    assert_eq!(c.runtime().snapshot().readback_bytes, before);
    current.close().unwrap();
    close(first);
    let last = next
        .execute_on_actor(&mut actor, vec![input(&host, [-1.; 4])])
        .unwrap();
    assert_eq!(last[0].bytes().bytes(), bytes(&[3., 5., 7., 9.]));
    next.close().unwrap();
    close(second);
    assert_eq!(c.runtime().snapshot().live_allocations, 0);
}

#[path = "request_state/partial.rs"]
mod partial;

#[path = "request_state/partition.rs"]
mod partition;

#[test]
fn fixed_request_inherits_output_scope_and_can_rebind_after_scope_close() {
    let c =
        ReferenceVNextComposition::create_with_capacity(id("device.request.output-scope"), 4096)
            .unwrap();
    let host = host();
    let mut producer = component(&c, &host, true);
    let mut consumer = component(&c, &host, false);
    let scope = host
        .reserve_scope(&[(HostMemoryClass::Output, 16)])
        .unwrap();
    producer.set_output_host_account(scope.account()).unwrap();
    consumer.set_output_host_account(scope.account()).unwrap();
    let mut request = consumer
        .begin_request(
            id("run.scope-request"),
            id("request.scope-request"),
            vec![input(&host, [0.; 4])],
        )
        .unwrap();
    // Rebinding the reusable component must not erase the fixed request's
    // independently retained view of its pre-admitted output credit.
    consumer.set_output_host_account(host.clone()).unwrap();
    let before = c.runtime().snapshot();
    assert!(request
        .set_output_host_account(HostMemoryAccount::new(host.limits()))
        .is_err());
    assert_eq!(c.runtime().snapshot().submissions, before.submissions);
    let initial = producer
        .execute_initializing_request(
            id("run.scope-producer"),
            id("request.scope-producer"),
            vec![input(&host, [1., -2., 3., 4.])],
            &mut request,
            &mappings(),
        )
        .unwrap();
    let first = request
        .execute(vec![input(&host, [10., 20., 30., 40.])])
        .unwrap();
    assert_eq!(initial[0].bytes().bytes(), bytes(&[3., -6., 9., 12.]));
    assert_eq!(first[0].bytes().bytes(), bytes(&[12., 16., 36., 48.]));
    assert_eq!(host.usage().unwrap().allocated_bytes(), 16);
    drop(scope);
    producer.set_output_host_account(host.clone()).unwrap();
    request.set_output_host_account(host.clone()).unwrap();
    drop(initial);
    let next = request
        .execute(vec![input(&host, [-2., 4., -6., -8.])])
        .unwrap();
    assert_eq!(next[0].bytes().bytes(), bytes(&[0.; 4]));
    request.close().unwrap();
    close(producer);
    close(consumer);
    assert_eq!(c.runtime().snapshot().live_allocations, 0);
    drop((first, next));
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn initialized_request_can_retire_before_its_first_consumer_frame() {
    let c =
        ReferenceVNextComposition::create_with_capacity(id("device.request.cancel-prefetch"), 4096)
            .unwrap();
    let host = host();
    let mut producer = component(&c, &host, true);
    let consumer = component(&c, &host, false);
    let mut request = consumer
        .begin_request(
            id("run.prefetched"),
            id("request.prefetched"),
            vec![input(&host, [0.; 4])],
        )
        .unwrap();
    let result = producer
        .execute_initializing_request(
            id("run.prefetched"),
            id("request.prefetched"),
            vec![input(&host, [1.; 4])],
            &mut request,
            &mappings(),
        )
        .unwrap();
    drop(result);
    request.close().unwrap();
    close(producer);
    close(consumer);
    assert_eq!(c.runtime().snapshot().live_allocations, 0);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn request_d2d_initialization_rebinds_inputs_without_host_cache_and_retires() {
    let c =
        ReferenceVNextComposition::create_with_capacity(id("device.request.d2d"), 4096).unwrap();
    let host = host();
    let mut producer = component(&c, &host, true);
    let mut consumer = component(&c, &host, false);
    let mut request = consumer
        .begin_request(
            id("run.request"),
            id("request.request"),
            vec![input(&host, [0.; 4])],
        )
        .unwrap();
    assert_eq!(
        host.usage().unwrap().committed_bytes(),
        0,
        "admission must not pin initial Host inputs"
    );
    assert!(
        request.execute(vec![input(&host, [1.; 4])]).is_err(),
        "uninitialized state cannot execute"
    );
    assert!(matches!(
        consumer.try_release_idle_dynamic_backing().unwrap(),
        IdleDynamicReleaseOutcome::Busy(_)
    ));
    let before = c.runtime().snapshot();
    let initial = producer
        .execute_initializing_request(
            id("run.prefill"),
            id("request.prefill"),
            vec![input(&host, [1., -2., 3., 4.])],
            &mut request,
            &mappings(),
        )
        .unwrap();
    assert_eq!(initial.len(), 1);
    assert_eq!(initial[0].bytes().bytes(), bytes(&[3., -6., 9., 12.]));
    assert_eq!(
        c.runtime().snapshot().readback_bytes - before.readback_bytes,
        8,
        "cache is not read back to Host"
    );
    close(producer);
    let one = request
        .execute(vec![input(&host, [10., 20., 30., 40.])])
        .unwrap();
    assert_eq!(one[0].bytes().bytes(), bytes(&[12., 16., 36., 48.]));
    let before_trim = c.runtime().snapshot();
    let IdleDynamicReleaseOutcome::Released(receipt) =
        consumer.try_release_idle_frame_workspace().unwrap()
    else {
        panic!("completed frame retained activation authority");
    };
    assert!(receipt.reclaimed_bytes() > 0);
    assert!(c.runtime().snapshot().live_allocations < before_trim.live_allocations);
    drop(initial);
    let two = request
        .execute(vec![input(&host, [-2., 4., -6., -8.])])
        .unwrap();
    assert_eq!(two[0].bytes().bytes(), bytes(&[0.; 4]));
    request.close().unwrap();
    close(consumer);
    assert_eq!(c.runtime().snapshot().live_allocations, 0);
    assert_eq!(one[0].bytes().bytes(), bytes(&[12., 16., 36., 48.]));
    drop((one, two));
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn serial_actor_reuses_components_but_initializes_each_request_from_fresh_inputs() {
    let c =
        ReferenceVNextComposition::create_with_capacity(id("device.request.serial-actor"), 4096)
            .unwrap();
    let host = host();
    let mut producer = component(&c, &host, true);
    let consumer = component(&c, &host, false);
    let mut actor = TensorSerialActor::new(c.runtime().clone()).unwrap();
    let standalone = producer
        .execute_on_actor(
            &mut actor,
            id("run.actor.standalone"),
            id("request.actor.standalone"),
            vec![input(&host, [2., 3., -1., 4.])],
        )
        .unwrap();
    assert_eq!(
        standalone
            .iter()
            .find(|output| output.value_id().as_str() == Y)
            .unwrap()
            .bytes()
            .bytes(),
        bytes(&[6., 9., -3., 12.]),
    );
    drop(standalone);
    let mut last_output = None;
    for (ordinal, source, step_input, expected) in [
        (
            0,
            [1., -2., 3., 4.],
            [10., 20., 30., 40.],
            [12., 16., 36., 48.],
        ),
        (1, [-3., 5., 2., -1.], [8., -4., 6., 2.], [2., 6., 10., 0.]),
    ] {
        drop(last_output.take());
        let mut request = consumer
            .begin_request(
                id(format!("run.actor.request.{ordinal}")),
                id(format!("request.actor.request.{ordinal}")),
                vec![input(&host, [0.; 4])],
            )
            .unwrap();
        let before = c.runtime().snapshot();
        assert!(
            request.execute(vec![input(&host, [1.; 4])]).is_err(),
            "a new request must not inherit initialized state from the previous request"
        );
        assert_eq!(c.runtime().snapshot().submissions, before.submissions);
        let initial = producer
            .execute_initializing_request_on_actor(
                &mut actor,
                id(format!("run.actor.prefill.{ordinal}")),
                id(format!("request.actor.prefill.{ordinal}")),
                vec![input(&host, source)],
                &mut request,
                &mappings(),
            )
            .unwrap();
        assert_eq!(initial.len(), 1);
        assert_eq!(initial[0].bytes().bytes(), bytes(&source.map(|x| 3. * x)));
        assert_eq!(
            c.runtime().snapshot().readback_bytes - before.readback_bytes,
            8
        );
        let output = request
            .execute_on_actor(&mut actor, vec![input(&host, step_input)])
            .unwrap();
        assert_eq!(output[0].bytes().bytes(), bytes(&expected));
        assert!(!actor.is_failed());
        request.close().unwrap();
        drop(initial);
        last_output = Some(output);
    }
    close(producer);
    close(consumer);
    drop(actor);
    assert_eq!(c.runtime().snapshot().live_allocations, 0);
    let output = last_output.unwrap();
    assert_eq!(output[0].bytes().bytes(), bytes(&[2., 6., 10., 0.]));
    assert_eq!(host.usage().unwrap().committed_bytes(), 8);
    drop(output);
    assert_eq!(host.usage().unwrap().committed_bytes(), 0);
}

#[test]
fn serial_actor_rejects_foreign_runtime_even_with_identical_device_descriptors() {
    for route in ["component", "initialization", "request"] {
        let device = format!("device.request.actor-foreign.{route}");
        let c = ReferenceVNextComposition::create_with_capacity(id(&device), 4096).unwrap();
        let other = ReferenceVNextComposition::create_with_capacity(id(&device), 4096).unwrap();
        assert_eq!(c.runtime().descriptor(), other.runtime().descriptor());
        assert!(!std::sync::Arc::ptr_eq(c.runtime(), other.runtime()));
        let host = host();
        let mut local_producer = component(&c, &host, true);
        let mut foreign_producer = component(&other, &host, true);
        let foreign_consumer = component(&other, &host, false);
        let mut request = foreign_consumer
            .begin_request(
                id("run.actor.foreign-request"),
                id("request.actor.foreign-request"),
                vec![input(&host, [0.; 4])],
            )
            .unwrap();
        if route == "request" {
            drop(
                foreign_producer
                    .execute_initializing_request(
                        id("run.actor.foreign-prefill"),
                        id("request.actor.foreign-prefill"),
                        vec![input(&host, [1.; 4])],
                        &mut request,
                        &mappings(),
                    )
                    .unwrap(),
            );
        }
        let mut actor = TensorSerialActor::new(c.runtime().clone()).unwrap();
        let local_submissions = c.runtime().snapshot().submissions;
        let foreign_submissions = other.runtime().snapshot().submissions;
        let result = match route {
            "component" => foreign_producer.execute_on_actor(
                &mut actor,
                id("run.actor.foreign-component"),
                id("request.actor.foreign-component"),
                vec![input(&host, [1.; 4])],
            ),
            "initialization" => local_producer.execute_initializing_request_on_actor(
                &mut actor,
                id("run.actor.foreign-initialization"),
                id("request.actor.foreign-initialization"),
                vec![input(&host, [1.; 4])],
                &mut request,
                &mappings(),
            ),
            "request" => request.execute_on_actor(&mut actor, vec![input(&host, [1.; 4])]),
            _ => unreachable!(),
        };
        assert!(result.is_err(), "foreign runtime accepted on {route}");
        assert!(actor.is_failed());
        assert_eq!(c.runtime().snapshot().submissions, local_submissions);
        assert_eq!(other.runtime().snapshot().submissions, foreign_submissions);
        drop(result);
        if route == "request" {
            // Admission rejected the foreign lane before submission, and the
            // execution scope already aborted this persistent session. Closing
            // it again must preserve the runtime's strict terminal transition.
            assert!(request.execute(vec![input(&host, [2.; 4])]).is_err());
            assert_eq!(other.runtime().snapshot().submissions, foreign_submissions);
            let failure = request.close().unwrap_err();
            assert!(matches!(
                failure.error(),
                VNextError::InvalidExecutionPlan { reason }
                    if reason == "sequence session is already terminal"
            ));
            // The failed close still owns the request. Dropping it must release
            // its remaining claims without manufacturing a successful close.
            let (_, mut request) = failure.into_parts();
            assert!(request.execute(vec![input(&host, [3.; 4])]).is_err());
            assert_eq!(other.runtime().snapshot().submissions, foreign_submissions);
            drop(request);
        } else {
            request.close().unwrap();
        }
        close(local_producer);
        close(foreign_producer);
        close(foreign_consumer);
        drop(actor);
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
        assert_eq!(c.runtime().snapshot().live_allocations, 0);
        assert_eq!(other.runtime().snapshot().live_allocations, 0);
    }
}

#[test]
fn request_wrong_mapping_and_foreign_runtime_reject_before_submission() {
    for foreign in [false, true] {
        let c = ReferenceVNextComposition::create_with_capacity(
            id(format!("device.request.reject.{foreign}")),
            4096,
        )
        .unwrap();
        let other = ReferenceVNextComposition::create_with_capacity(
            id(format!("device.request.other.{foreign}")),
            4096,
        )
        .unwrap();
        let host = host();
        let mut producer = component(&c, &host, true);
        let consumer = component(if foreign { &other } else { &c }, &host, false);
        let mut request = consumer
            .begin_request(
                id("run.rejected"),
                id("request.rejected"),
                vec![input(&host, [0.; 4])],
            )
            .unwrap();
        let mut map = mappings();
        if !foreign {
            map[0].source_output = id("value.absent");
        }
        let count = c.runtime().snapshot().submissions;
        assert!(producer
            .execute_initializing_request(
                id("run.bad"),
                id("request.bad"),
                vec![input(&host, [1.; 4])],
                &mut request,
                &map
            )
            .is_err());
        assert_eq!(c.runtime().snapshot().submissions, count);
        assert!(request.execute(vec![input(&host, [1.; 4])]).is_err());
        request.close().unwrap();
        close(producer);
        close(consumer);
        assert_eq!(host.usage().unwrap().committed_bytes(), 0);
        assert_eq!(c.runtime().snapshot().live_allocations, 0);
        assert_eq!(other.runtime().snapshot().live_allocations, 0);
    }
}

#[path = "request_state/host_target.rs"]
mod host_target;
