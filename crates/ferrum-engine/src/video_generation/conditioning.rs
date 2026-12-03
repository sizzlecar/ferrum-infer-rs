//! Component execution and native retirement shared by video conditioning stages.
use ferrum_execution::{
    component::{
        CompiledTensorComponent, ComponentInitializationConfig, ComponentWeightSource,
        TensorComponentSession,
    },
    TensorExecutionError, TensorExecutionOutput, TensorSerialActor,
};
use ferrum_runtime::*;
use std::{any::Any, fmt, sync::Arc};

/// Native failures retain the original error/session/caller phase. The worker
/// must stop and retain this error with its ordinary retirement authority.
#[must_use]
pub struct ConditioningFailure {
    pub stage: &'static str,
    diagnostic: String,
    owner: Option<Box<dyn Any + Send>>,
}
impl ConditioningFailure {
    pub(crate) fn preparation(stage: &'static str, error: impl fmt::Display) -> Self {
        Self {
            stage,
            diagnostic: error.to_string(),
            owner: None,
        }
    }
    pub(crate) fn retain<E: fmt::Display + Send + 'static, T: Send + 'static>(
        stage: &'static str,
        error: E,
        owner: T,
    ) -> Self {
        let owner = Box::new((error, owner));
        let diagnostic =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| owner.0.to_string()))
                .unwrap_or_else(|_| {
                    "conditioning error formatting failed; original owners retained".into()
                });
        Self {
            stage,
            diagnostic,
            owner: Some(owner),
        }
    }
    pub fn has_retirement_owner(&self) -> bool {
        self.owner.is_some()
    }
}
impl fmt::Display for ConditioningFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.stage, self.diagnostic)
    }
}
impl fmt::Debug for ConditioningFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}
impl std::error::Error for ConditioningFailure {}

impl From<anyhow::Error> for ConditioningFailure {
    fn from(error: anyhow::Error) -> Self {
        Self::preparation("conditioning input", error)
    }
}

/// A single real component execution, fenced and explicitly closed before
/// another model is installed. The original phase is retained before upload.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward<R: DeviceRuntime, P: Send + 'static>(
    compiled: Arc<CompiledTensorComponent<R>>,
    runtime: Arc<R>,
    host: &HostMemoryAccount,
    actor: &mut TensorSerialActor<R>,
    initialization: ComponentInitializationConfig,
    run: RunId,
    request: RequestIdentity,
    source: &dyn WeightComponentSource,
    phase: P,
    inputs: Vec<ManagedHostTensor>,
) -> Result<Vec<TensorExecutionOutput>, ConditioningFailure> {
    forward_with_source(
        compiled,
        runtime,
        host,
        actor,
        initialization,
        run,
        request,
        ComponentWeightSource::Stored(source),
        phase,
        inputs,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_with_source<R: DeviceRuntime, P: Send + 'static>(
    compiled: Arc<CompiledTensorComponent<R>>,
    runtime: Arc<R>,
    host: &HostMemoryAccount,
    actor: &mut TensorSerialActor<R>,
    initialization: ComponentInitializationConfig,
    run: RunId,
    request: RequestIdentity,
    source: ComponentWeightSource<'_>,
    phase: P,
    inputs: Vec<ManagedHostTensor>,
) -> Result<Vec<TensorExecutionOutput>, ConditioningFailure> {
    let retained_inputs = inputs.clone();
    with_retained_session(
        compiled,
        runtime,
        host,
        initialization,
        source,
        (phase, retained_inputs),
        |session| session.execute_on_actor(actor, run, request, inputs),
    )
}

/// Several serial executions can share one installation. A native forward
/// error retains the exact session and phase. An ordinary early return still
/// closes the session and distinguishes an unconfirmed native retirement.
pub(crate) fn with_retained_session<R: DeviceRuntime, P: Send + 'static, T>(
    compiled: Arc<CompiledTensorComponent<R>>,
    runtime: Arc<R>,
    host: &HostMemoryAccount,
    initialization: ComponentInitializationConfig,
    source: ComponentWeightSource<'_>,
    phase: P,
    execute: impl FnOnce(&mut TensorComponentSession<R>) -> Result<T, TensorExecutionError<R>>,
) -> Result<T, ConditioningFailure> {
    let phase = (compiled.clone(), runtime.clone(), phase);
    let mut session = compiled
        .initialize_retained_with_pool_policy(
            runtime,
            host.clone(),
            source,
            initialization,
            phase,
            ferrum_execution::component::ColdPoolInitializationPolicy::OnExecutionAdmission,
        )
        .map_err(|e| ConditioningFailure::retain("conditioning initialization", e, ()))?;
    let outputs = match execute(session.session_mut()) {
        Ok(outputs) => outputs,
        Err(e) => {
            return Err(ConditioningFailure::retain(
                "conditioning forward",
                e,
                session,
            ))
        }
    };
    let (returned, _) = session
        .close()
        .map_err(|e| ConditioningFailure::retain("conditioning close", e, ()))?;
    drop(returned);
    Ok(outputs)
}
