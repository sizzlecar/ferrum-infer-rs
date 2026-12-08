mod attribute;
mod backing_upload;
mod buffer_view;
mod catalog;
mod checkpoint;
mod compiled_identity;
mod compiled_submission_wave;
mod descriptor;
mod determinism;
mod determinism_artifact;
mod device_facts;
mod dispatch;
mod dispatch_contract;
mod foundation;
mod identity;
mod invocation;
#[cfg(test)]
pub(crate) use invocation::test_only_backing_window_coverage;
mod provider;
mod registry;
mod resolved_value;
pub(crate) mod retained_dependency;
pub use retained_dependency::{
    DeviceResidentPlanDependencyBatch, EncodedResidentPlanDependency,
    EncodedRetainedPlanDependency, RetainedPlanDependencyAuthority, RetainedPlanDependencyIdentity,
    RetainedPlanDependencySpec,
};
mod resident_dispatch;
pub use resident_dispatch::{ResidentDecodeDispatchError, ResidentDecodeProgram};
mod physical_segment;
mod physical_segment_dispatch;
mod segment_binding;
pub(crate) mod segment_compile;
mod segment_dispatch;
pub use physical_segment::{
    PhysicalSegmentPhysicalRegion, PhysicalSegmentRegionView, PreparedPhysicalSegmentNodeView,
    PreparedPhysicalSegmentWave,
};
mod segment_oracle;
pub use segment_binding::{
    EncodedSegmentBindingNode, EncodedSegmentBindingProgram, PreparedSegmentBindingFrame,
    PreparedSegmentBindingNode, PreparedSegmentBindingNodeView, PreparedSegmentBindingPatch,
    PreparedSegmentBindingRegion, SegmentBindingDeclaration, SegmentBindingDependency,
    SegmentBindingDescriptorView, SegmentBindingOracleCommands, SegmentBindingOracleMode,
    SegmentBindingOwnerIndex, SegmentBindingOwnerView, SegmentBindingOwnerViewMode,
    SegmentBindingPhysicalRegion, SegmentBindingPhysicalRegionView, SegmentBindingPhysicalRegions,
    SegmentBindingRegionExtent, SegmentBindingRegionRequest, SegmentBindingRegionSelector,
    SegmentBindingRegionView,
};
mod semantic;
mod storage_profile;
mod tensor_contract;
mod weight_contract;
mod work_facts;
mod workspace_encoding;

pub use attribute::{AttributeConstraint, AttributeSchema, AttributeSpec};
pub(crate) use buffer_view::{
    packed_step_token_range_to_participant_local_readback,
    translate_step_participant_readback_range, translate_step_participant_upload_range,
};
pub use buffer_view::{
    OperationBufferRegionIter, OperationBufferRegions, OperationBufferStorageKind,
    OperationBufferView, OperationPhysicalRegion,
};
pub use catalog::{
    CapabilityCatalog, MAX_ENGINE_PROVIDER_ROWS, MAX_OPERATION_CATALOG_ROWS,
    MAX_OPERATION_PROVIDER_ROWS, MAX_REFERENCE_ORACLE_DEPTH,
};
pub use checkpoint::{
    CheckpointBoundaryConstraint, CheckpointCompletedInputCapture, CheckpointPartitionNumerics,
    CheckpointTokenSpanConstraint, ProviderCheckpointCapability, ProviderCheckpointContract,
    ProviderCheckpointStateLayout, ProviderCheckpointStatePort,
    PROVIDER_CHECKPOINT_CONTRACT_VERSION,
};
pub(crate) use compiled_identity::CompiledOperationIdentity;
pub use compiled_identity::CompiledSubmissionWaveIdentity;
mod preparation;
pub use descriptor::{
    OperationContract, OperationDescriptor, OracleSpec, ProfilePhase, ProviderRequirement,
    ResourcePresenceRequirement, ResourceRequirements,
};
pub use determinism::{
    SubmissionWaveDeterminismEvidence, SubmissionWaveDeterminismHandle,
    SubmissionWaveDeterminismInitializationIdentity, SubmissionWaveDeterminismLogicalRange,
    SubmissionWaveDeterminismParticipantOrder, SubmissionWaveDeterminismPhysicalReadback,
    SubmissionWaveDeterminismReadbackPlan, SubmissionWaveDeterminismReadbackTarget,
    SubmissionWaveDeterminismRestore, SubmissionWaveDeterminismRestoreLayout,
    SubmissionWaveDeterminismWitnessReadback,
};
pub use determinism_artifact::{
    SubmissionWaveDeterminismArtifactAttribution, SubmissionWaveDeterminismArtifactExecution,
    SubmissionWaveDeterminismArtifactInitializationIdentity,
    SubmissionWaveDeterminismArtifactLogicalCommand,
    SubmissionWaveDeterminismArtifactPhysicalCommand,
    SubmissionWaveDeterminismArtifactReplayedSegment, SubmissionWaveDeterminismArtifactWitness,
};
pub use dispatch::OperationDispatch;
pub use dispatch_contract::{
    BoundDeviceSubmissionAttribution, DispatchRetryAuthority, OperationDispatchError,
    ProfiledSubmissionHandle, SubmissionExecutionPolicy, SubmissionScratchInitialization,
    SubmissionWaveDispatchError, SubmissionWaveDispatchStage, SubmissionWaveDispatchTimingSink,
    SubmissionWaveInputUpload,
};
pub(crate) use dispatch_contract::{
    DisabledSubmissionWaveDispatchTimingSink, SubmissionWaveDispatchStageTimer,
};
pub use identity::{
    BatchOperationIdentity, BatchOperationIdentityMaterializationSnapshot,
    BatchOperationNodeIdentity, BatchOperationParticipantIdentity,
};
pub use invocation::{
    BatchedOperationInvocation, InvocationWorkProjection, OperationInvocation,
    TensorInvocationWork, TensorOperationInvocation, TokenInvocationWork,
};
pub use preparation::{InvocationPreparationSink, InvocationPreparationStats};
pub use provider::{
    EngineProviderDescriptor, ExecutionDeterminismRequirement, OperationFailure,
    OperationProviderDescriptor, ProviderCompatibilityRejectReason, ProviderCompatibilityRejection,
    ProviderCompatibilityReport, ProviderCompatibilityRequest,
    ProviderExecutionContractFingerprint, ProviderExecutionRepeatability,
    ProviderExecutionSemantics, ProviderReplayEquivalence, UnvalidatedOperationFailure,
    MAX_OPERATION_FAILURE_WIRE_BYTES, PROVIDER_EXECUTION_SEMANTICS_VERSION,
};
pub(crate) use registry::OperationRegistryAuthority;
pub(crate) use registry::PreparedImplementationRetention;
pub use registry::{
    BoundOperationProvider, BoundOperationProviderSet, OperationPlanningHandle,
    OperationPlanningRegistry, OperationProvider, OperationResourceEstimate,
    OperationResourceEstimateRequest, OperationResourceEstimator, OperationRuntimeRegistry,
    ReusableBindingResources, ReusableExecutionTopology, ReusableExecutionTopologyRequest,
    ReusableExecutionValueAddress, ReusableExecutionWorkspaceAddress,
    SegmentBindingDeclarationSupport,
};
pub use resolved_value::{
    ProviderStorageBindingRequirement, ResolvedStorageComponent, ResolvedValueBinding,
    ResolvedValueRole, ResolvedValueStorage,
};
pub use semantic::{AttributeId, AttributeValueKind, CanonicalRational, SemanticValue};
pub use storage_profile::{
    DynamicStorageAllocator, DynamicStorageProfile, DynamicStorageRequirement, DynamicStorageView,
    ElementType,
};
pub use tensor_contract::{
    AliasPolicy, BlockedTensorPadding, DimensionConstraint, LayoutConstraint, ResolvedTensorLayout,
    ResolvedTensorSpec, StoredWeightInterpretation, StrideConstraint, TensorAccess, TensorContract,
};
pub(crate) use weight_contract::{
    checked_elements, physical_component_ids, same_shared_transform_sign_component,
    validate_physical_layout_budget, ResolvedWeightLogicalValidation,
};
pub use weight_contract::{
    AxisWeightComponent, BlockQuantizationSpec, CompositeWeightPart, GroupedFeatureTranspose,
    HadamardApplication, HadamardSigns, HadamardTransformSpec, Nvfp4MmaFragment,
    PhysicalStorageLayout, PhysicalWeightComponentBinding, PhysicalWeightComponentView,
    PhysicalWeightLayout, PhysicalWeightPadding, QuantizationGrouping, QuantizationPacking,
    QuantizationSpec, ResolvedWeightBinding, ResolvedWeightComponentLayout, RnF16FragmentPlanV1,
    RnF16FragmentSourceFormatV1, WeightComponentRole, WeightEncoding,
    FP8_E4M3FN_WHOLE_TENSOR_F32_FORMAT_ID, MAX_PHYSICAL_WEIGHT_LAYOUT_DEPTH,
    MAX_PHYSICAL_WEIGHT_LAYOUT_NODES, RN_F16_FRAGMENT_ABI_V1,
};

mod candidate_state;
pub use candidate_state::*;
