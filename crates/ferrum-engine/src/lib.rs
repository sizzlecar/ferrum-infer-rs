//! # Ferrum Engine
//!
//! LLM inference engine orchestration layer with strong streaming support.
//!
//! ## Overview
//!
//! This crate provides the main inference engine implementation that orchestrates
//! all the components from other ferrum crates:
//!
//! - Request admission and scheduling (ferrum-scheduler)
//! - Original executor resource admission, observations and retirement
//! - Tokenization and incremental decoding (ferrum-tokenizer)
//! - Logits processing and sampling (ferrum-sampler)
//! - Model execution and weight loading (ferrum-models)
//! - Runtime and compute backends (ferrum-runtime)
//!
//! ## Design Principles
//!
//! - **Strong Streaming**: TTFT optimization and consistent inter-token latency
//! - **Orchestration Layer**: Compose components rather than implement functionality
//! - **Batch Processing**: Dynamic continuous batching for throughput
//! - **Pipeline Optimization**: Prefill→decode loops with minimal overhead
//! - **Registry Pattern**: Dynamic component registration and lookup
//!
//! ## Usage
//!
//! ### Using the Engine Builder (Recommended)
//!
//! ```rust,ignore
//! use ferrum_engine::{EngineBuilder, EngineConfig};
//!
//! let config = EngineConfig::default();
//! let engine = EngineBuilder::new(config)
//!     .with_sampler("greedy")
//!     .build()
//!     .await?;
//! ```
//!
//! ### Registering Custom Components
//!
//! ```rust,ignore
//! use ferrum_engine::{ComponentRegistry, global_registry};
//!
//! let registry = global_registry();
//! registry.register_backend_factory("my_backend", Arc::new(MyBackendFactory));
//! ```

mod convrot_output;
pub use convrot_output::ConvRotOutputPolicy;
pub mod builder;
#[cfg(any(
    feature = "cuda",
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
mod causal_vision;
pub mod continuous_engine;
mod executor_binding;
pub mod image_generation;
pub mod iterative_service;
pub mod video_generation;
pub use executor_binding::{EngineExecutor, IntoEngineExecutor};
pub(crate) mod layer_split;
pub mod parallel;
mod product_composition;
pub mod registry;
pub(crate) mod resource_lifecycle;
pub mod tensor_factory;
#[cfg(any(feature = "cuda", test))]
pub mod vnext_determinism;

// Re-exports of interfaces
pub use ferrum_execution::ModelExecutor;
pub use ferrum_interfaces::engine::LlmInferenceEngine;
pub use ferrum_interfaces::{
    IncrementalTokenizer, InferenceEngine as InferenceEngineInterface, Sampler,
    SchedulerInterface as Scheduler, Tokenizer,
};

pub use ferrum_types::{
    BatchId, EngineConfig, EngineStatus, FerrumError, InferenceRequest, InferenceResponse,
    RequestId, Result, StreamChunk,
};

// Re-exports from implementation crates
pub use ferrum_scheduler::BatchPlan;

// Re-exports of engine implementation
pub use continuous_engine::{ContinuousBatchEngine, EngineJournalScopes, SequenceState};

// Re-exports of builder
pub use builder::{
    create_defined_product_engine, create_engine, create_product_engine, EngineBuilder,
};
pub use ferrum_execution::{ExecutorBuildError, ExecutorBuildResult};

// Re-exports of registry
pub use registry::{
    global_registry, set_global_registry, ComponentConfig, ComponentFactory, ComponentMetadata,
    ComponentRegistry, ContinuousBatchSchedulerFactory, GreedySampler, GreedySamplerFactory,
    HuggingFaceTokenizerFactory, LlmExecutorFactory, MultinomialSamplerFactory,
    StubExecutorFactory, StubTokenizer, StubTokenizerFactory,
};

// Back-compat alias for the renamed factory (PR A).
#[allow(deprecated)]
pub use registry::CandleExecutorFactory;

// Re-exports of parallel module
pub use parallel::{
    global_device_manager, DeviceCapability, DeviceInfo, DeviceManager, LayerDistribution,
    ParallelConfig, ParallelismType, TensorParallelConfig, TensorParallelGroup,
};

/// Create default inference engine with MVP configuration
///
/// This is a convenience function that uses the default registry.
pub async fn create_default_engine(
    config: EngineConfig,
) -> ExecutorBuildResult<Box<dyn LlmInferenceEngine + Send + Sync>> {
    create_engine(config).await
}

// ============================================================================
// Integration Tests
// ============================================================================

#[cfg(test)]
mod integration_tests {
    use super::*;

    fn test_config() -> EngineConfig {
        let mut config = EngineConfig::default();
        config.model.model_id = ferrum_types::ModelId::new("test-model");
        config.backend.device = ferrum_types::Device::CPU;
        config
    }

    #[tokio::test]
    async fn test_create_engine_via_builder() {
        let engine = EngineBuilder::new(test_config())
            .with_tokenizer("stub")
            .with_executor("stub")
            .build()
            .await;

        assert!(engine.is_ok());
    }

    #[tokio::test]
    async fn test_create_engine_convenience() {
        let engine = create_default_engine(test_config()).await;

        assert!(engine.is_ok());
    }

    #[test]
    fn test_global_registry() {
        let registry = global_registry();

        // Should have default factories
        assert!(registry.list_tokenizers().contains(&"stub".to_string()));
        assert!(registry
            .list_samplers()
            .contains(&"multinomial".to_string()));
    }

    #[test]
    fn test_custom_registry() {
        let registry = ComponentRegistry::new();
        assert!(registry.list_tokenizers().is_empty());

        registry.register_defaults();
        assert!(!registry.list_tokenizers().is_empty());
    }
}
