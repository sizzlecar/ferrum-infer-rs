use super::*;
use ferrum_execution::executor_lifecycle::ExecutorOwner;
use ferrum_execution::token_execution::{
    ExecutionAdmission, ExecutionBatchOutcome, ExecutionCloseOutcome, ExecutionEndReason,
    ExecutionFrontier, ExecutionWork, ExecutorSequence, TokenAdmissionOutcome, TokenWork,
};
use ferrum_execution::{
    model_executor::{
        ExecutorAdmissionEpochs, ExecutorCapabilities, ExecutorCapacityWaitRegistration,
        ExecutorExecutionCapacityDeferral, ExecutorExecutionCapacityPreemption,
        ExecutorExecutionCapacityStage, ExecutorPrefillAdmission, ExecutorPrefillAdmissionDecision,
        ExecutorPrefillAdmissionReceipt, ExecutorPrefillMaintenanceBlocker,
        ExecutorPrefillMaintenanceDeferral, ExecutorPrefillMaintenanceOutcome,
        ExecutorPrefillMaintenanceStage, ExecutorSamplingOutput, ExecutorSequenceCompletion,
        ExecutorStatus, PlanRuntimeResourceSnapshot, PrefillChunk,
    },
    ModelExecutor,
};
use ferrum_interfaces::tokenizer::{TokenizerInfo, TokenizerType};
use ferrum_models::DecoderOnlyLLM;
use ferrum_testkit::MockModelExecutor;
use ferrum_types::Priority;
use std::time::Duration;

mod admission_executor;
mod batch_decode_executor;
mod chunked_prefill_executor;
#[path = "controlled_token_fixture.rs"]
mod controlled_token_fixture;
mod maintenance_executor;

use admission_executor::{PlanRuntimeAdmissionObservation, PlanRuntimeAdmissionTestExecutor};
use batch_decode_executor::{
    PlanRuntimeBatchDecodeBehavior, PlanRuntimeBatchDecodeObservation,
    PlanRuntimeBatchDecodeTestExecutor,
};
use chunked_prefill_executor::{
    PlanRuntimeChunkedPrefillObservation, PlanRuntimeChunkedPrefillTestExecutor,
};
use controlled_token_fixture::ControlledTokenState;
use maintenance_executor::{
    PlanRuntimeMaintenanceObservation, PlanRuntimeMaintenanceTestExecutor, TestMaintenanceBehavior,
};
use profiling::vnext_profile_test_event;

struct ControlledTokenObservation(std::sync::Weak<ControlledTokenState>);

impl ControlledTokenObservation {
    fn frontier_for_request(&self, request: &RequestId) -> Option<ExecutionFrontier> {
        self.0.upgrade()?.frontier_for_request(request)
    }
}

trait ObservedTestExecutor: ModelExecutor {
    type Observation;
    fn observer(&self) -> Arc<Self::Observation>;
    fn retire_fixture(&mut self) -> Result<()>;
}

fn begin_controlled_shutdown<E: ObservedTestExecutor>(
    executor: Arc<E>,
    permit: &ferrum_execution::executor_lifecycle::ExecutorShutdownPermit,
) -> ferrum_execution::executor_lifecycle::ExecutorShutdownObserver {
    use ferrum_execution::executor_lifecycle::{
        ExecutorShutdownObserver, ExecutorShutdownReporter,
    };
    if let Err(error) = permit.check(executor.as_ref()) {
        return ExecutorShutdownObserver::retained(Arc::new(executor), error);
    }
    let executor = match Arc::try_unwrap(executor) {
        Ok(executor) => executor,
        Err(original) => {
            return ExecutorShutdownObserver::retained(
                Arc::new(original),
                FerrumError::internal(
                    "controlled fixture still has an unscoped execution reference",
                ),
            )
        }
    };
    enum Original<E> {
        Live(E),
        Dropping,
        Retired,
    }
    fn advance<E: ObservedTestExecutor>(
        original: &Mutex<Original<E>>,
        reporter: &ExecutorShutdownReporter,
    ) {
        let mut original = original.lock();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
            match &mut *original {
                Original::Live(executor) => executor.retire_fixture()?,
                Original::Dropping => {
                    return Err(FerrumError::internal(
                        "controlled fixture destruction unwound without a retirement receipt",
                    ))
                }
                Original::Retired => return Ok(()),
            }
            drop(std::mem::replace(&mut *original, Original::Dropping));
            *original = Original::Retired;
            Ok(())
        }));
        match result {
            Ok(Ok(())) => reporter.retired(None),
            Ok(Err(error)) => reporter.retained(error),
            Err(_) => reporter.retained(FerrumError::internal("controlled fixture close panicked")),
        }
    }
    let original = Arc::new(Mutex::new(Original::Live(executor)));
    let (reporter, observer) = ExecutorShutdownObserver::channel(original.clone());
    let weak = Arc::downgrade(&original);
    let retry_reporter = reporter.clone();
    let observer = observer.with_retry(Arc::new(move || {
        if let Some(original) = weak.upgrade() {
            advance(&original, &retry_reporter);
        }
    }));
    advance(&original, &reporter);
    observer
}

mod auto_tools_json;
mod completion_boundary;
mod context_budget;
mod decode;
mod lifecycle;
mod maintenance;
mod prefill;
mod profiling;
mod protocol_tokens;
mod readiness;
mod resource_trace;
mod sampling_policy;
mod schema_sampling;
mod sequence_state;
mod token_validity;

#[path = "adapter_admission_tests.rs"]
mod adapter_admission_tests;

#[path = "stop_boundary_tests.rs"]
mod stop_boundary_tests;

#[path = "prefix_rendezvous_tests.rs"]
mod prefix_rendezvous_tests;
#[path = "prefix_restore_deferred_tests.rs"]
mod prefix_restore_deferred_tests;
#[path = "prefix_restore_tests.rs"]
mod prefix_restore_tests;

#[path = "completion_decode_tests.rs"]
mod completion_decode_tests;
#[path = "cost_feedback_tests.rs"]
mod cost_feedback_tests;
#[path = "managed_driver_tests.rs"]
mod managed_driver_tests;
#[path = "metrics_only_tests.rs"]
mod metrics_only_tests;
#[path = "mixed_batch_tests.rs"]
mod mixed_batch_tests;
#[path = "partial_batch_tests.rs"]
mod partial_batch_tests;
#[path = "prefix_prompt_tail_tests.rs"]
mod prefix_prompt_tail_tests;
#[path = "token_capacity_tests.rs"]
mod token_capacity_tests;

fn test_execution_capacity_deferral(
    observed: ExecutorAdmissionEpochs,
    wait_condition: ferrum_runtime::CapacityWaitCondition,
    stage: ExecutorExecutionCapacityStage,
) -> ExecutorExecutionCapacityDeferral {
    let pressure = ferrum_runtime::DeviceCapacityPressure::new(
        ferrum_runtime::DeviceCapacityPressureScope::PlanBudget,
        "device.test-execution-capacity".to_owned(),
        1,
        1,
        1,
        1,
        1,
    )
    .unwrap();
    ExecutorExecutionCapacityDeferral::from_backing_pressure(
        observed,
        wait_condition,
        pressure.into(),
        stage,
    )
    .unwrap()
}

struct PolicyTokenizer {
    vocab_size: usize,
    special: ferrum_types::SpecialTokens,
    ids: HashMap<String, TokenId>,
    texts: Vec<Option<String>>,
    encoded_sequences: HashMap<String, Vec<TokenId>>,
    hidden_decode_token_ids: HashSet<u32>,
}

impl PolicyTokenizer {
    fn new(vocab_size: usize, pairs: &[(&str, u32)]) -> Self {
        let max_id = pairs.iter().map(|(_, id)| *id as usize).max().unwrap_or(0);
        let mut texts = vec![None; max_id + 1];
        let mut ids = HashMap::new();
        for (text, id) in pairs {
            ids.insert((*text).to_string(), TokenId::new(*id));
            texts[*id as usize] = Some((*text).to_string());
        }
        Self {
            vocab_size,
            special: ferrum_types::SpecialTokens {
                bos_token: Some(TokenId::new(1)),
                eos_token: Some(TokenId::new(3)),
                unk_token: Some(TokenId::new(2)),
                pad_token: Some(TokenId::new(4)),
                sep_token: None,
                cls_token: None,
                mask_token: None,
                extra_eos_tokens: Vec::new(),
            },
            ids,
            texts,
            encoded_sequences: HashMap::new(),
            hidden_decode_token_ids: HashSet::new(),
        }
    }
}

impl Tokenizer for PolicyTokenizer {
    fn encode(&self, text: &str, _add_special: bool) -> Result<Vec<TokenId>> {
        if let Some(tokens) = self.encoded_sequences.get(text) {
            return Ok(tokens.clone());
        }
        if let Some(id) = self.ids.get(text) {
            return Ok(vec![*id]);
        }
        let split_tokens = text
            .split_whitespace()
            .map(|part| self.ids.get(part).copied())
            .collect::<Option<Vec<_>>>();
        if let Some(tokens) = split_tokens.filter(|tokens| !tokens.is_empty()) {
            return Ok(tokens);
        }
        Ok(vec![TokenId::new(0)])
    }

    fn decode(&self, tokens: &[TokenId], skip_special: bool) -> Result<String> {
        let mut output = String::new();
        let mut pending_bad_byte = false;
        for token in tokens {
            if skip_special && self.hidden_decode_token_ids.contains(&token.get()) {
                continue;
            }
            let Some(text) = self.token_text(*token) else {
                continue;
            };
            if skip_special && matches!(text, "<think>" | "</think>") {
                continue;
            }
            match text {
                "byte-fallback" => output.push('\u{FFFD}'),
                "bad-byte-lead" => pending_bad_byte = true,
                "valid-byte-cont" if pending_bad_byte => {
                    output.push('好');
                    pending_bad_byte = false;
                }
                text => {
                    if pending_bad_byte {
                        output.push('\u{FFFD}');
                        pending_bad_byte = false;
                    }
                    output.push_str(text);
                }
            }
        }
        Ok(output)
    }

    fn decode_incremental(&self, _prev: &[TokenId], next: TokenId) -> Result<String> {
        Ok(self.token_text(next).unwrap_or_default().to_string())
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn special_tokens(&self) -> &ferrum_types::SpecialTokens {
        &self.special
    }

    fn token_id(&self, text: &str) -> Option<TokenId> {
        self.ids.get(text).copied()
    }

    fn token_text(&self, token_id: TokenId) -> Option<&str> {
        self.texts
            .get(token_id.get() as usize)
            .and_then(|text| text.as_deref())
    }

    fn info(&self) -> TokenizerInfo {
        TokenizerInfo {
            tokenizer_type: TokenizerType::Custom,
            vocab_size: self.vocab_size,
            special_tokens: self.special.clone(),
            supports_incremental: true,
            supports_chat_template: false,
            max_token_length: None,
            model_name: Some("policy-tokenizer-test".to_string()),
        }
    }
}

struct FragmentedUtf8PolicyTokenizer {
    special: ferrum_types::SpecialTokens,
    texts: Vec<Option<String>>,
}

impl FragmentedUtf8PolicyTokenizer {
    const FIRE_HEAD: u32 = 128;
    const FIRE_TAIL: u32 = 129;
    const REPLACEMENT: u32 = 130;
    const EOS: u32 = 131;
    const BASE_VOCAB_SIZE: usize = 132;
    const MODEL_VOCAB_SIZE: usize = 133;

    fn new() -> Self {
        let mut texts = (0u8..=127)
            .map(|byte| Some((byte as char).to_string()))
            .collect::<Vec<_>>();
        texts.extend([
            Some("fire-head".to_string()),
            Some("fire-tail".to_string()),
            Some("\u{FFFD}".to_string()),
            Some("<eos>".to_string()),
        ]);
        Self {
            special: ferrum_types::SpecialTokens {
                eos_token: Some(TokenId::new(Self::EOS)),
                ..ferrum_types::SpecialTokens::default()
            },
            texts,
        }
    }

    fn raw_bytes(token: TokenId) -> Option<Vec<u8>> {
        match token.get() {
            byte @ 0..=127 => Some(vec![byte as u8]),
            Self::FIRE_HEAD => Some(vec![0xF0, 0x9F]),
            Self::FIRE_TAIL => Some(vec![0x94, 0xA5]),
            Self::REPLACEMENT => Some("\u{FFFD}".as_bytes().to_vec()),
            _ => None,
        }
    }
}

impl Tokenizer for FragmentedUtf8PolicyTokenizer {
    fn encode(&self, text: &str, _add_special: bool) -> Result<Vec<TokenId>> {
        let mut tokens = Vec::new();
        let mut bytes = text.as_bytes();
        while let Some((&byte, remaining)) = bytes.split_first() {
            if bytes.starts_with(&[0xF0, 0x9F, 0x94, 0xA5]) {
                tokens.push(TokenId::new(Self::FIRE_HEAD));
                tokens.push(TokenId::new(Self::FIRE_TAIL));
                bytes = &bytes[4..];
            } else if byte.is_ascii() {
                tokens.push(TokenId::new(byte as u32));
                bytes = remaining;
            } else {
                return Err(FerrumError::tokenizer(
                    "fragmented UTF-8 policy tokenizer received unsupported input",
                ));
            }
        }
        Ok(tokens)
    }

    fn decode(&self, tokens: &[TokenId], _skip_special: bool) -> Result<String> {
        let bytes = tokens
            .iter()
            .filter_map(|token| Self::raw_bytes(*token))
            .flatten()
            .collect::<Vec<_>>();
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn decode_incremental(&self, _prev: &[TokenId], next: TokenId) -> Result<String> {
        self.decode(&[next], true)
    }

    fn vocab_size(&self) -> usize {
        Self::BASE_VOCAB_SIZE
    }

    fn special_tokens(&self) -> &ferrum_types::SpecialTokens {
        &self.special
    }

    fn token_id(&self, text: &str) -> Option<TokenId> {
        match text {
            "\u{FFFD}" => Some(TokenId::new(Self::REPLACEMENT)),
            "<eos>" => Some(TokenId::new(Self::EOS)),
            _ if text.len() == 1 && text.is_ascii() => {
                Some(TokenId::new(text.as_bytes()[0] as u32))
            }
            _ => None,
        }
    }

    fn token_text(&self, token_id: TokenId) -> Option<&str> {
        self.texts
            .get(token_id.get() as usize)
            .and_then(|text| text.as_deref())
    }

    fn token_bytes(&self, token_id: TokenId) -> Option<Vec<u8>> {
        Self::raw_bytes(token_id)
    }

    fn info(&self) -> TokenizerInfo {
        TokenizerInfo {
            tokenizer_type: TokenizerType::BPE,
            vocab_size: Self::BASE_VOCAB_SIZE,
            special_tokens: self.special.clone(),
            supports_incremental: true,
            supports_chat_template: false,
            max_token_length: Some(2),
            model_name: Some("fragmented-utf8-policy-test".to_string()),
        }
    }
}

fn policy_request() -> InferenceRequest {
    InferenceRequest {
        id: RequestId::new(),
        prompt: "test".to_string(),
        model_id: ferrum_types::ModelId::new("test"),
        sampling_params: SamplingParams::greedy(),
        stream: false,
        priority: Priority::Normal,
        client_id: None,
        session_id: None,
        created_at: chrono::Utc::now(),
        ingress: None,
        prompt_media: Vec::new(),
        api_request: None,
        evidence_request: Default::default(),
        metadata: HashMap::new(),
    }
}

fn policy_tool_request(
    protocol: ferrum_types::ApiToolCallProtocol,
    tool_choice: ferrum_types::ApiToolChoice,
) -> InferenceRequest {
    let mut request = policy_request();
    request.api_request = Some(ferrum_types::ApiRequest::Chat(
        ferrum_types::ApiChatRequest {
            messages: Vec::new(),
            tools: vec![ferrum_types::ApiTool {
                tool_type: "function".to_string(),
                function: ferrum_types::ApiFunction {
                    name: "lookup_weather".to_string(),
                    description: None,
                    parameters: None,
                    strict: None,
                },
            }],
            tool_choice: Some(tool_choice),
            tool_call_protocol: protocol,
            legacy_functions: Vec::new(),
            legacy_function_call: None,
            response_format: None,
            stream_options: None,
        },
    ));
    request
}

#[derive(Debug, Clone, Default)]
struct TestResourceTraceState {
    reserved: i64,
    committed: i64,
    released: i64,
    rolled_back: i64,
}

impl TestResourceTraceState {
    fn outstanding_reserved(&self) -> i64 {
        self.reserved - self.released - self.rolled_back
    }

    fn outstanding_committed(&self) -> i64 {
        self.committed - self.released - self.rolled_back
    }

    fn assert_zero_outstanding(&self, key: &(String, String, String)) {
        assert_eq!(
            self.outstanding_reserved(),
            0,
            "resource {key:?} closed with outstanding reserved state: {self:?}"
        );
        assert_eq!(
            self.outstanding_committed(),
            0,
            "resource {key:?} closed with outstanding committed state: {self:?}"
        );
    }
}

fn resource_trace_temp_path(label: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock should be after UNIX_EPOCH")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "ferrum-engine-{label}-{}-{nanos}.jsonl",
        std::process::id()
    ))
}

fn read_engine_profile_events(path: &Path) -> Vec<FerrumProfileEvent> {
    let contents = std::fs::read_to_string(path).unwrap_or_else(|error| {
        panic!("failed to read resource trace {}: {error}", path.display())
    });
    assert!(
        !contents.trim().is_empty(),
        "resource trace {} should not be empty",
        path.display()
    );

    contents
        .lines()
        .enumerate()
        .filter_map(|(line_no, line)| {
            if line.trim().is_empty() {
                return None;
            }
            let event: FerrumProfileEvent = serde_json::from_str(line).unwrap_or_else(|error| {
                panic!(
                    "line {} in {} is not a FerrumProfileEvent: {error}\n{line}",
                    line_no + 1,
                    path.display()
                )
            });
            event.validate().unwrap_or_else(|error| {
                panic!(
                    "line {} in {} failed profile validation: {error}\n{line}",
                    line_no + 1,
                    path.display()
                )
            });
            Some(event)
        })
        .collect()
}

fn flush_engine_profile_events(engine: &ContinuousBatchEngine) {
    if let Some(journal) = &engine
        .active_inner()
        .expect("engine execution is open")
        .scheduler_trace_jsonl
    {
        journal.flush().expect("scheduler trace flush barrier");
    }
}

fn assert_engine_resource_trace_balanced(path: &Path) -> Vec<ResourceTraceEvent> {
    let mut states: HashMap<(String, String, String), TestResourceTraceState> = HashMap::new();
    let mut resources = Vec::new();

    for event in read_engine_profile_events(path) {
        let Some(resource) = event.resource else {
            continue;
        };
        resource.validate().unwrap();
        let key = (
            resource.owner_kind.clone(),
            resource.owner_id.clone(),
            resource.resource_kind.clone(),
        );
        match resource.action {
            ResourceAction::Reserve => {
                let amount = resource.amount.expect("reserve amount");
                let state = states.entry(key).or_default();
                assert!(amount > 0, "reserve amount must be positive: {resource:?}");
                assert_eq!(resource.before, Some(state.outstanding_reserved()));
                state.reserved += amount;
                assert_eq!(resource.after, Some(state.outstanding_reserved()));
            }
            ResourceAction::Commit => {
                let amount = resource.amount.expect("commit amount");
                let state = states.entry(key).or_default();
                assert!(amount > 0, "commit amount must be positive: {resource:?}");
                assert_eq!(resource.before, Some(state.outstanding_committed()));
                state.committed += amount;
                assert_eq!(resource.after, Some(state.outstanding_committed()));
            }
            ResourceAction::Release => {
                let amount = resource.amount.expect("release amount");
                let state = states.entry(key).or_default();
                assert!(amount > 0, "release amount must be positive: {resource:?}");
                let before = state.outstanding_committed();
                assert!(
                    amount <= before,
                    "release underflow for {resource:?}; state before release: {state:?}"
                );
                assert_eq!(resource.before, Some(before));
                state.released += amount;
                assert_eq!(resource.after, Some(state.outstanding_committed()));
            }
            ResourceAction::Rollback => {
                let amount = resource.amount.expect("rollback amount");
                let state = states.entry(key).or_default();
                assert!(amount > 0, "rollback amount must be positive: {resource:?}");
                let before = state.outstanding_reserved();
                assert!(
                    amount <= before,
                    "rollback underflow for {resource:?}; state before rollback: {state:?}"
                );
                assert_eq!(resource.before, Some(before));
                state.rolled_back += amount;
                assert_eq!(resource.after, Some(state.outstanding_reserved()));
            }
            ResourceAction::RequestClose => {
                let owner_kind = resource.owner_kind.clone();
                let owner_id = resource.owner_id.clone();
                for (state_key, state) in states
                    .iter()
                    .filter(|(state_key, _)| state_key.0 == owner_kind && state_key.1 == owner_id)
                {
                    state.assert_zero_outstanding(state_key);
                }
                states.retain(|state_key, _| state_key.0 != owner_kind || state_key.1 != owner_id);
            }
            ResourceAction::RequestOpen
            | ResourceAction::Defer
            | ResourceAction::Reject
            | ResourceAction::CapacitySnapshot => {}
        }
        resources.push(resource);
    }

    for (key, state) in &states {
        state.assert_zero_outstanding(key);
    }

    resources
}

fn test_continuous_engine() -> ContinuousBatchEngine {
    test_continuous_engine_with_config(EngineConfig::default())
}

fn test_continuous_engine_with_config(config: EngineConfig) -> ContinuousBatchEngine {
    let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
    ContinuousBatchEngine::new(
        config,
        scheduler,
        Arc::new(ferrum_testkit::MockTokenizer::new(128)),
        Arc::new(ferrum_testkit::MockSampler),
        ExecutorOwner::new(Box::new(PlanRuntimeAdmissionTestExecutor::new(128))),
    )
    .unwrap()
}

fn plan_runtime_batch_decode_test_engine(
    behavior: PlanRuntimeBatchDecodeBehavior,
) -> (
    ContinuousBatchEngine,
    Arc<ContinuousBatchScheduler>,
    Arc<PlanRuntimeBatchDecodeObservation>,
    Arc<dyn Tokenizer + Send + Sync>,
) {
    plan_runtime_batch_decode_test_engine_with_trace(behavior, None)
}

fn plan_runtime_batch_decode_profile_test_engine(
    profile_detail: ObservabilityProfileDetail,
) -> (
    ContinuousBatchEngine,
    Arc<ContinuousBatchScheduler>,
    Arc<PlanRuntimeBatchDecodeObservation>,
    Arc<dyn Tokenizer + Send + Sync>,
) {
    let mut config = plan_runtime_test_config(None);
    config.runtime.profile_detail = profile_detail;
    let executor = PlanRuntimeBatchDecodeTestExecutor::with_capacity_stage_transition(
        PlanRuntimeBatchDecodeBehavior::Exact,
        ExecutorExecutionCapacityStage::StepAdmission,
        None,
    );
    plan_runtime_test_engine(config, executor)
}

fn plan_runtime_batch_decode_test_engine_with_trace(
    behavior: PlanRuntimeBatchDecodeBehavior,
    trace_path: Option<PathBuf>,
) -> (
    ContinuousBatchEngine,
    Arc<ContinuousBatchScheduler>,
    Arc<PlanRuntimeBatchDecodeObservation>,
    Arc<dyn Tokenizer + Send + Sync>,
) {
    plan_runtime_batch_decode_test_engine_with_trace_and_stage(
        behavior,
        trace_path,
        ExecutorExecutionCapacityStage::StepAdmission,
        None,
    )
}

fn plan_runtime_batch_decode_test_engine_with_trace_and_stage(
    behavior: PlanRuntimeBatchDecodeBehavior,
    trace_path: Option<PathBuf>,

    capacity_stage: ExecutorExecutionCapacityStage,
    capacity_stage_after_first_call: Option<ExecutorExecutionCapacityStage>,
) -> (
    ContinuousBatchEngine,
    Arc<ContinuousBatchScheduler>,
    Arc<PlanRuntimeBatchDecodeObservation>,
    Arc<dyn Tokenizer + Send + Sync>,
) {
    let executor = PlanRuntimeBatchDecodeTestExecutor::with_capacity_stage_transition(
        behavior,
        capacity_stage,
        capacity_stage_after_first_call,
    );
    plan_runtime_test_engine(plan_runtime_test_config(trace_path), executor)
}

fn plan_runtime_test_config(trace_path: Option<PathBuf>) -> EngineConfig {
    let mut config = EngineConfig::default();
    config.kv_cache.max_blocks = 128;
    config.runtime.scheduler_trace_jsonl = trace_path;
    config.runtime.profile_entrypoint = Some(ProfileEntrypoint::Synthetic);
    config
}

fn plan_runtime_test_engine<E: ObservedTestExecutor>(
    config: EngineConfig,
    executor: E,
) -> (
    ContinuousBatchEngine,
    Arc<ContinuousBatchScheduler>,
    Arc<E::Observation>,
    Arc<dyn Tokenizer + Send + Sync>,
) {
    plan_runtime_test_engine_observed(config, executor, None)
}

fn plan_runtime_test_engine_observed<E: ObservedTestExecutor>(
    config: EngineConfig,
    executor: E,

    observer: Option<Arc<dyn ExecutionAttemptObserver>>,
) -> (
    ContinuousBatchEngine,
    Arc<ContinuousBatchScheduler>,
    Arc<E::Observation>,
    Arc<dyn Tokenizer + Send + Sync>,
) {
    let observation = executor.observer();
    let executor_owner = ExecutorOwner::new(Box::new(executor));
    let scheduler = Arc::new(ContinuousBatchScheduler::new(config.scheduler.clone()));
    let tokenizer: Arc<dyn Tokenizer + Send + Sync> =
        Arc::new(PolicyTokenizer::new(64, &[("test", 5), ("ok", 6)]));
    let sampler: Arc<dyn Sampler + Send + Sync> = Arc::new(crate::registry::GreedySampler);
    let engine = ContinuousBatchEngine::new_observed(
        config,
        scheduler.clone(),
        tokenizer.clone(),
        sampler,
        executor_owner,
        None,
        observer,
        None,
    )
    .unwrap();
    (engine, scheduler, observation, tokenizer)
}

async fn install_plan_runtime_decode_cohort(
    engine: &ContinuousBatchEngine,
    scheduler: &ContinuousBatchScheduler,
    tokenizer: Arc<dyn Tokenizer + Send + Sync>,
) -> (Vec<RequestId>, Vec<TokenId>, Vec<ExecutorSequence>) {
    install_plan_runtime_decode_frontiers(engine, scheduler, tokenizer, &["test", "ok"]).await
}

async fn install_plan_runtime_decode_frontiers(
    engine: &ContinuousBatchEngine,
    scheduler: &ContinuousBatchScheduler,
    tokenizer: Arc<dyn Tokenizer + Send + Sync>,
    prompts: &[&str],
) -> (Vec<RequestId>, Vec<TokenId>, Vec<ExecutorSequence>) {
    let mut ids = Vec::new();
    for prompt in prompts {
        let mut request = policy_request();
        request.prompt = (*prompt).to_string();
        request.sampling_params.max_tokens = 4;
        request
            .metadata
            .insert(PROMPT_TOKENS_METADATA_KEY.to_string(), serde_json::json!(1));
        let tokens = tokenizer.encode(prompt, true).unwrap();
        assert_eq!(tokens.len(), 1);
        let mut sequence = SequenceState::new_with_tokenizer_and_model_vocab_size(
            request.clone(),
            tokens.clone(),
            Some(tokenizer.clone()),
            Some(64),
        );
        let TokenAdmissionOutcome::Admitted(frontier) = engine
            .active_inner()
            .expect("engine execution is open")
            .model_executor
            .admit_tokens(ExecutionAdmission {
                context: ExecutorPrefillAdmission::for_product_request(
                    &request.id,
                    &tokens,
                    sequence.model_maximum_sequence_tokens(),
                    tokens.len(),
                    0,
                )
                .unwrap(),
                adapter: None,
            })
            .await
            .unwrap()
        else {
            panic!("controlled cohort admission must succeed");
        };
        sequence.execution_frontier = Some(frontier);
        ids.push(request.id.clone());
        engine
            .active_inner()
            .expect("engine execution is open")
            .sequences
            .insert(request.id.clone(), sequence);
        scheduler.submit(request).await.unwrap();
    }
    let batch = scheduler
        .next_batch(ferrum_interfaces::BatchHint::simple(prompts.len().max(1)))
        .await
        .unwrap();
    assert_eq!(batch.requests.len(), ids.len());
    engine
        .active_inner()
        .expect("engine execution is open")
        .process_batch(&batch)
        .await
        .unwrap();
    let sequences = &engine
        .active_inner()
        .expect("engine execution is open")
        .sequences;
    let initial = ids
        .iter()
        .map(|id| {
            sequences
                .get(id)
                .unwrap()
                .lock()
                .as_ref()
                .unwrap()
                .generated_tokens[0]
        })
        .collect();
    let identities = ids
        .iter()
        .map(|id| {
            let frontier = sequences
                .get(id)
                .unwrap()
                .lock()
                .as_ref()
                .unwrap()
                .execution_frontier
                .clone()
                .unwrap();
            assert_eq!(frontier.consumed_tokens(), 1);
            frontier.sequence().clone()
        })
        .collect();
    (ids, initial, identities)
}

async fn install_profiled_plan_runtime_decode_frontier(
    engine: &ContinuousBatchEngine,
    scheduler: &ContinuousBatchScheduler,
    tokenizer: Arc<dyn Tokenizer + Send + Sync>,
) -> RequestId {
    let mut request = policy_request();
    request.prompt = "test".to_owned();
    request.sampling_params.max_tokens = 4;
    request.evidence_request.capture_engine_token_timing = true;
    request
        .metadata
        .insert(PROMPT_TOKENS_METADATA_KEY.to_owned(), serde_json::json!(1));
    let id = request.id.clone();
    let tokens = vec![TokenId(5)];
    let mut sequence = SequenceState::new_with_tokenizer_and_model_vocab_size(
        request.clone(),
        tokens.clone(),
        Some(tokenizer),
        Some(64),
    );
    let TokenAdmissionOutcome::Admitted(frontier) = engine
        .active_inner()
        .expect("engine execution is open")
        .model_executor
        .admit_tokens(ExecutionAdmission {
            context: ExecutorPrefillAdmission::for_product_request(
                &id,
                &tokens,
                sequence.model_maximum_sequence_tokens(),
                tokens.len(),
                0,
            )
            .unwrap(),
            adapter: None,
        })
        .await
        .unwrap()
    else {
        panic!("controlled profile admission must succeed");
    };
    sequence.execution_frontier = Some(frontier);
    engine
        .active_inner()
        .expect("engine execution is open")
        .sequences
        .insert(id.clone(), sequence);
    scheduler.submit(request).await.unwrap();
    let batch = scheduler
        .next_batch(ferrum_interfaces::BatchHint::simple(1))
        .await
        .unwrap();
    assert_eq!(batch.requests.len(), 1);
    engine
        .active_inner()
        .expect("engine execution is open")
        .process_batch(&batch)
        .await
        .unwrap();
    id
}
