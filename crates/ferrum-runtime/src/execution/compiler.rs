use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;

mod weight_arena;

use super::{
    invalid_plan, AliasPolicy, BlockedTensorPadding, BufferUsage, CapabilityCatalog, CapabilityId,
    CompletionRetentionSpec, DimensionConstraint, ElementType, ExecutablePlan, ExecutionPlan,
    LayoutConstraint, NodeId, OperationPlanningHandle, PlanBuildRequest, PlanNodeResolution,
    PreparedModelFamily, ProgramTensorSpec, ProgramValueId, ProviderId, ProviderResourcePlan,
    ResolvedStorageComponent, ResolvedTensorLayout, ResolvedTensorSpec, ResolvedValueBinding,
    ResolvedValueRole, ResolvedValueStorage, ResolvedWeightBinding, ResourceId, RuntimePolicy,
    StrideConstraint, TensorContract, TrustedExecutionWeights, VNextError, WeightId,
    WeightMaterializerId, WeightMaterializerRegistry, WeightMaterializerSelection, WeightSchema,
    IDENTITY_WEIGHT_MATERIALIZER_ID,
};

/// Automatic presence-aware preparation, or an explicit materializer demand.
/// An explicit demand is invalid for a component without stored weights.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum WeightPreparation {
    #[default]
    Auto,
    Require(WeightMaterializerSelection),
}

/// Physical packing of complete weight components into independently admitted arenas.
/// The bounded target is a packing preference, not a strict allocation limit:
/// a component larger than the target occupies an arena on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum WeightArenaPacking {
    /// Preserve the established single arena per element type, including IDs.
    #[default]
    ByElementType,
    Bounded {
        target_bytes: NonZeroU64,
    },
}

/// Explicit semantic inputs, per-node selection preferences, and optional
/// completion diagnostics for compiling a model program. Product input
/// capacities are required because they bound request-lifetime backing; the
/// compiler never guesses a one-token capacity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramPlanCompileOptions {
    tensor_specs: BTreeMap<ProgramValueId, ProgramTensorSpec>,
    required_capabilities: BTreeMap<NodeId, BTreeSet<CapabilityId>>,
    preferred_providers: BTreeMap<NodeId, ProviderId>,
    completion_retention: CompletionRetentionSpec,
    weight_preparation: WeightPreparation,
    weight_arena_packing: WeightArenaPacking,
}

impl ProgramPlanCompileOptions {
    pub fn new(
        input_tensor_specs: BTreeMap<ProgramValueId, ProgramTensorSpec>,
    ) -> Result<Self, VNextError> {
        for (value_id, tensor) in &input_tensor_specs {
            tensor.validate(&format!("program input `{value_id}`"))?;
        }
        Ok(Self {
            tensor_specs: input_tensor_specs,
            required_capabilities: BTreeMap::new(),
            preferred_providers: BTreeMap::new(),
            completion_retention: CompletionRetentionSpec::default(),
            weight_preparation: WeightPreparation::Auto,
            weight_arena_packing: WeightArenaPacking::ByElementType,
        })
    }

    /// Adds an explicit tensor for an intermediate/output whose contract is
    /// intentionally not inferable (for example a non-contiguous layout).
    pub fn insert_tensor_spec(
        &mut self,
        value_id: ProgramValueId,
        tensor: ProgramTensorSpec,
    ) -> Result<(), VNextError> {
        tensor.validate(&format!("program value `{value_id}`"))?;
        self.tensor_specs.insert(value_id, tensor);
        Ok(())
    }

    pub fn require_capability(&mut self, node_id: NodeId, capability: CapabilityId) {
        self.required_capabilities
            .entry(node_id)
            .or_default()
            .insert(capability);
    }

    pub fn prefer_provider(&mut self, node_id: NodeId, provider_id: ProviderId) {
        self.preferred_providers.insert(node_id, provider_id);
    }

    /// Retains one semantic activation until the terminal completion fence for
    /// an explicit diagnostic readback. Normal product plans leave this empty.
    pub fn retain_completion_value(&mut self, value_id: ProgramValueId) -> bool {
        self.completion_retention.insert(value_id)
    }

    /// Configures a diagnostic plan whose every operation output remains
    /// readable after the terminal completion fence.
    pub fn retain_all_outputs_for_determinism(
        &mut self,
        family: &PreparedModelFamily,
    ) -> Result<(), VNextError> {
        self.completion_retention = CompletionRetentionSpec::for_determinism_outputs(family)?;
        Ok(())
    }

    pub fn completion_retention(&self) -> &CompletionRetentionSpec {
        &self.completion_retention
    }

    pub fn tensor_specs(&self) -> &BTreeMap<ProgramValueId, ProgramTensorSpec> {
        &self.tensor_specs
    }

    pub fn require_weight_materializer(&mut self, materializer_id: WeightMaterializerId) {
        self.weight_preparation =
            WeightPreparation::Require(WeightMaterializerSelection::exact(materializer_id));
    }

    pub fn require_weight_materializer_selection(
        &mut self,
        selection: WeightMaterializerSelection,
    ) {
        self.weight_preparation = WeightPreparation::Require(selection);
    }

    pub fn require_weight_materializer_with_numeric_quality_artifact(
        &mut self,
        materializer_id: WeightMaterializerId,
        artifact_bytes: impl Into<Vec<u8>>,
    ) -> Result<(), VNextError> {
        self.weight_preparation = WeightPreparation::Require(
            WeightMaterializerSelection::numeric_quality_artifact(materializer_id, artifact_bytes)?,
        );
        Ok(())
    }

    pub fn with_weight_arena_packing(mut self, packing: WeightArenaPacking) -> Self {
        self.weight_arena_packing = packing;
        self
    }

    pub const fn weight_arena_packing(&self) -> WeightArenaPacking {
        self.weight_arena_packing
    }

    pub fn weight_preparation(&self) -> &WeightPreparation {
        &self.weight_preparation
    }
}

/// Immutable executable plus the trusted node resolutions used to build it.
/// Keeping the resolutions allows a product-level plan wrapper to validate the
/// exact same physical decisions without reconstructing provider evidence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramPlanCompilation {
    executable: ExecutablePlan,
    node_resolutions: Vec<PlanNodeResolution>,
    value_tensors: BTreeMap<ProgramValueId, ResolvedTensorSpec>,
    completion_retention: CompletionRetentionSpec,
}

impl ProgramPlanCompilation {
    pub fn executable(&self) -> &ExecutablePlan {
        &self.executable
    }

    pub fn node_resolutions(&self) -> &[PlanNodeResolution] {
        &self.node_resolutions
    }

    pub fn value_tensors(&self) -> &BTreeMap<ProgramValueId, ResolvedTensorSpec> {
        &self.value_tensors
    }

    pub fn completion_retention(&self) -> &CompletionRetentionSpec {
        &self.completion_retention
    }

    pub fn into_parts(
        self,
    ) -> (
        ExecutablePlan,
        Vec<PlanNodeResolution>,
        BTreeMap<ProgramValueId, ResolvedTensorSpec>,
        CompletionRetentionSpec,
    ) {
        (
            self.executable,
            self.node_resolutions,
            self.value_tensors,
            self.completion_retention,
        )
    }
}

/// Backend-neutral compiler from semantic model programs to immutable physical
/// execution plans. A metadata-only provider pass discovers the initial value
/// alignment, then aligned dtype arenas are rebuilt until the estimator result
/// reaches a bounded monotonic fixed point. This avoids both an unproved
/// alignment guess and one device allocation per weight component.
pub struct ProgramPlanCompiler;

impl ProgramPlanCompiler {
    pub fn compile<P: RuntimePolicy>(
        family: &PreparedModelFamily,
        catalog: &CapabilityCatalog,
        policy: &P,
        planning: &OperationPlanningHandle<'_>,
        options: &ProgramPlanCompileOptions,
    ) -> Result<ProgramPlanCompilation, VNextError> {
        if matches!(family.weights(), crate::ModelWeights::None) {
            if !matches!(options.weight_preparation(), WeightPreparation::Auto) {
                return Err(invalid_plan(
                    "explicit weight materializer requires stored model weights",
                ));
            }
            return Self::compile_with_execution_weights(
                family,
                catalog,
                policy,
                planning,
                options,
                TrustedExecutionWeights::for_family(family)?,
            );
        }
        let materializers = WeightMaterializerRegistry::identity_only()?;
        Self::compile_with_weight_materializers(
            family,
            catalog,
            policy,
            planning,
            &materializers,
            options,
        )
    }

    pub fn compile_with_weight_materializers<P: RuntimePolicy>(
        family: &PreparedModelFamily,
        catalog: &CapabilityCatalog,
        policy: &P,
        planning: &OperationPlanningHandle<'_>,
        materializers: &WeightMaterializerRegistry,
        options: &ProgramPlanCompileOptions,
    ) -> Result<ProgramPlanCompilation, VNextError> {
        let execution_weights = match (family.weights(), options.weight_preparation()) {
            (crate::ModelWeights::None, WeightPreparation::Auto) => {
                TrustedExecutionWeights::for_family(family)?
            }
            (crate::ModelWeights::None, WeightPreparation::Require(_)) => {
                return Err(invalid_plan(
                    "explicit weight materializer requires stored model weights",
                ));
            }
            (crate::ModelWeights::Stored(_), WeightPreparation::Auto) => materializers
                .select_exact(
                    family,
                    catalog,
                    &WeightMaterializerId::new(IDENTITY_WEIGHT_MATERIALIZER_ID)?,
                )?
                .into(),
            (crate::ModelWeights::Stored(_), WeightPreparation::Require(selection)) => {
                materializers.select(family, catalog, selection)?.into()
            }
        };
        Self::compile_with_execution_weights(
            family,
            catalog,
            policy,
            planning,
            options,
            execution_weights,
        )
    }

    fn compile_with_execution_weights<P: RuntimePolicy>(
        family: &PreparedModelFamily,
        catalog: &CapabilityCatalog,
        policy: &P,
        planning: &OperationPlanningHandle<'_>,
        options: &ProgramPlanCompileOptions,
        execution_weights: TrustedExecutionWeights,
    ) -> Result<ProgramPlanCompilation, VNextError> {
        let profile_started =
            tracing::enabled!(tracing::Level::DEBUG).then(std::time::Instant::now);
        let elapsed_us = || {
            profile_started.as_ref().map_or(0, |started| {
                u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
            })
        };
        validate_compile_options(family, options)?;
        let value_tensors = infer_value_tensors(family, catalog, options)?;
        family
            .numerical_profile()
            .validate_inferred_boundaries(&value_tensors)?;
        let family_fingerprint = family.fingerprint()?;
        execution_weights.validate_against_catalog(family, catalog)?;
        let execution_weight_fingerprint = execution_weights.declaration().fingerprint()?;
        let execution_weight_schema = execution_weights.schema();
        let metadata_end_us = elapsed_us();

        let probe_locations = dedicated_weight_locations(
            family,
            execution_weight_schema,
            &execution_weight_fingerprint,
        )?;
        let probe_storages = build_value_storages(
            family,
            execution_weight_schema,
            catalog,
            &value_tensors,
            &probe_locations,
            &family_fingerprint,
        )?;
        let probe_resolutions = resolve_nodes(
            family,
            execution_weight_schema,
            &family_fingerprint,
            catalog,
            policy,
            planning,
            options,
            &value_tensors,
            &probe_storages,
        )?;
        let mut value_alignment_bytes = maximum_value_alignment(&probe_resolutions)?;
        let probe_end_us = elapsed_us();
        if !value_alignment_bytes.is_power_of_two() {
            return Err(invalid_plan(
                "provider value-alignment evidence is not a power of two",
            ));
        }

        let mut final_resolution = None;
        for _ in 0..=u64::BITS {
            let arena_locations = arena_weight_locations(
                family,
                execution_weight_schema,
                &execution_weight_fingerprint,
                value_alignment_bytes,
                options.weight_arena_packing(),
            )?;
            let final_storages = build_value_storages(
                family,
                execution_weight_schema,
                catalog,
                &value_tensors,
                &arena_locations,
                &family_fingerprint,
            )?;
            let node_resolutions = resolve_nodes(
                family,
                execution_weight_schema,
                &family_fingerprint,
                catalog,
                policy,
                planning,
                options,
                &value_tensors,
                &final_storages,
            )?;
            let observed_alignment = maximum_value_alignment(&node_resolutions)?;
            if observed_alignment <= value_alignment_bytes {
                final_resolution = Some(node_resolutions);
                break;
            }
            value_alignment_bytes = observed_alignment;
        }
        let node_resolutions = final_resolution.ok_or_else(|| {
            invalid_plan("provider value alignment did not reach a bounded monotonic fixed point")
        })?;
        let resolution_end_us = elapsed_us();
        let plan = ExecutionPlan::build(
            PlanBuildRequest::new(family, catalog, policy, node_resolutions.clone())?
                .with_execution_weights(execution_weights)?
                .with_completion_retention(options.completion_retention.clone())?,
        )?;
        let plan_end_us = elapsed_us();
        let executable = ExecutablePlan::new(plan, catalog.clone())?;
        tracing::debug!(
            family_id = %family.family_id(),
            node_count = node_resolutions.len(),
            metadata_us = metadata_end_us,
            probe_resolution_us = probe_end_us.saturating_sub(metadata_end_us),
            final_resolution_us = resolution_end_us.saturating_sub(probe_end_us),
            plan_build_us = plan_end_us.saturating_sub(resolution_end_us),
            executable_binding_us = elapsed_us().saturating_sub(plan_end_us),
            "program compilation host timing; includes nested provider preparation"
        );
        Ok(ProgramPlanCompilation {
            executable,
            node_resolutions,
            value_tensors,
            completion_retention: options.completion_retention.clone(),
        })
    }
}

fn maximum_value_alignment(resolutions: &[PlanNodeResolution]) -> Result<u64, VNextError> {
    let alignment = resolutions
        .iter()
        .flat_map(PlanNodeResolution::provider_resource_candidates)
        .map(ProviderResourcePlan::value_alignment_bytes)
        .max()
        .ok_or_else(|| invalid_plan("program has no provider value-alignment evidence"))?;
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(invalid_plan(
            "provider value-alignment evidence is not a power of two",
        ));
    }
    Ok(alignment)
}

#[derive(Debug, Clone)]
struct WeightComponentLocation {
    resource_id: ResourceId,
    offset_bytes: u64,
    length_bytes: u64,
    element_type: ElementType,
}

fn validate_compile_options(
    family: &PreparedModelFamily,
    options: &ProgramPlanCompileOptions,
) -> Result<(), VNextError> {
    let program = family.program();
    let nodes = program
        .blocks()
        .iter()
        .flat_map(|block| &block.nodes)
        .collect::<Vec<_>>();
    let node_ids = nodes
        .iter()
        .map(|node| node.id.clone())
        .collect::<BTreeSet<_>>();
    if options
        .required_capabilities
        .keys()
        .chain(options.preferred_providers.keys())
        .any(|node_id| !node_ids.contains(node_id))
    {
        return Err(invalid_plan(
            "program compile options reference an unknown node",
        ));
    }

    let mut known_values = program.inputs().iter().cloned().collect::<BTreeSet<_>>();
    known_values.extend(program.states().iter().map(|state| state.value_id.clone()));
    known_values.extend(
        program
            .weights()
            .iter()
            .map(|weight| weight.value_id.clone()),
    );
    known_values.extend(nodes.iter().flat_map(|node| node.outputs.iter().cloned()));
    if options
        .tensor_specs
        .keys()
        .any(|value_id| !known_values.contains(value_id))
    {
        return Err(invalid_plan(
            "program compile options contain an unknown semantic value",
        ));
    }
    let produced_values = nodes
        .iter()
        .flat_map(|node| node.outputs.iter().cloned())
        .collect::<BTreeSet<_>>();
    if options
        .completion_retention
        .values()
        .iter()
        .any(|value_id| !produced_values.contains(value_id))
    {
        return Err(invalid_plan(
            "completion retention must reference a semantic node output",
        ));
    }
    if program
        .inputs()
        .iter()
        .any(|input| !options.tensor_specs.contains_key(input))
    {
        return Err(invalid_plan(
            "every program input requires an explicit canonical tensor capacity",
        ));
    }
    for (value, required) in program.input_tensor_specs() {
        if options.tensor_specs.get(value) != Some(required) {
            return Err(invalid_plan(format!(
                "program input `{value}` differs from its model-declared tensor constraint"
            )));
        }
    }
    Ok(())
}

fn infer_value_tensors(
    family: &PreparedModelFamily,
    catalog: &CapabilityCatalog,
    options: &ProgramPlanCompileOptions,
) -> Result<BTreeMap<ProgramValueId, ResolvedTensorSpec>, VNextError> {
    let program = family.program();
    let mut tensors = options
        .tensor_specs
        .iter()
        .map(|(value_id, tensor)| Ok((value_id.clone(), resolved_tensor(tensor)?)))
        .collect::<Result<BTreeMap<_, _>, VNextError>>()?;

    for weight in program.weights() {
        insert_exact_tensor(
            &mut tensors,
            &weight.value_id,
            resolved_tensor(&weight.tensor)?,
            "weight",
        )?;
    }
    for state in program.states() {
        insert_exact_tensor(
            &mut tensors,
            &state.value_id,
            resolved_tensor(&state.tensor)?,
            "state",
        )?;
    }

    for node in program.blocks().iter().flat_map(|block| &block.nodes) {
        let operation = catalog.operation_for_node(&node.id, &node.operation_id)?;
        if node.inputs.len() != operation.inputs.len()
            || node.outputs.len() != operation.outputs.len()
        {
            return Err(invalid_plan(format!(
                "node `{}` arity differs from operation `{}`",
                node.id, operation.id
            )));
        }
        // Attribute validation and tensor-shape validation are separate typed
        // contracts. Equal strings do not create an implicit equation between
        // an AttributeId and a DimensionConstraint::Symbol.
        let mut symbols = TensorSymbols::default();
        if let Some(declared) = program.node_dimensions(&node.id) {
            for (name, extent) in declared {
                let known = operation
                    .inputs
                    .iter()
                    .chain(&operation.outputs)
                    .flat_map(TensorContract::dimensions)
                    .any(
                        |dim| matches!(dim, DimensionConstraint::Symbol(symbol) if symbol == name),
                    );
                if !known {
                    return Err(invalid_plan(format!(
                        "node `{}` binds unknown dimension `{name}`",
                        node.id
                    )));
                }
                symbols.dimensions.insert(name.clone(), *extent);
            }
        }

        for (ordinal, (value_id, contract)) in node.inputs.iter().zip(&operation.inputs).enumerate()
        {
            let tensor = tensors.get(value_id).ok_or_else(|| {
                invalid_plan(format!(
                    "node `{}` input `{value_id}` has no concrete tensor",
                    node.id
                ))
            })?;
            unify_tensor(
                contract,
                tensor,
                &mut symbols,
                &node.id,
                "input",
                ordinal,
                value_id,
            )?;
        }
        for (ordinal, (value_id, contract)) in
            node.outputs.iter().zip(&operation.outputs).enumerate()
        {
            if let Some(tensor) = tensors.get(value_id) {
                unify_tensor(
                    contract,
                    tensor,
                    &mut symbols,
                    &node.id,
                    "output",
                    ordinal,
                    value_id,
                )?;
            }
        }
        for (value_id, contract) in node.outputs.iter().zip(&operation.outputs) {
            if !tensors.contains_key(value_id) {
                let tensor = infer_tensor(contract, &mut symbols, &node.id)?;
                tensors.insert(value_id.clone(), tensor);
            }
        }
    }
    if program
        .outputs()
        .iter()
        .any(|output| !tensors.contains_key(output))
    {
        return Err(invalid_plan(
            "program compilation did not resolve every semantic output",
        ));
    }
    Ok(tensors)
}

fn insert_exact_tensor(
    tensors: &mut BTreeMap<ProgramValueId, ResolvedTensorSpec>,
    value_id: &ProgramValueId,
    tensor: ResolvedTensorSpec,
    kind: &str,
) -> Result<(), VNextError> {
    if tensors
        .insert(value_id.clone(), tensor.clone())
        .is_some_and(|existing| existing != tensor)
    {
        return Err(invalid_plan(format!(
            "explicit {kind} tensor `{value_id}` differs from model semantics"
        )));
    }
    Ok(())
}

fn resolved_tensor(tensor: &ProgramTensorSpec) -> Result<ResolvedTensorSpec, VNextError> {
    ResolvedTensorSpec::new(
        tensor.dimensions.clone(),
        tensor.element_type,
        tensor.layout.clone(),
    )
}

#[derive(Debug, Clone, Default)]
struct TensorSymbols {
    dimensions: BTreeMap<String, u64>,
    strides: BTreeMap<String, u64>,
}

fn unify_tensor(
    contract: &TensorContract,
    tensor: &ResolvedTensorSpec,
    symbols: &mut TensorSymbols,
    node_id: &NodeId,
    role: &str,
    ordinal: usize,
    value_id: &ProgramValueId,
) -> Result<(), VNextError> {
    let context = format!("node `{node_id}` {role}[{ordinal}] `{value_id}`");
    if !contract.element_types().contains(&tensor.element_type())
        || contract.dimensions().len() != tensor.dimensions().len()
    {
        return Err(invalid_plan(format!(
            "{context} rank or dtype differs from its operation contract: actual rank={} dtype={:?}, expected rank={} dtypes={:?}",
            tensor.dimensions().len(),
            tensor.element_type(),
            contract.dimensions().len(),
            contract.element_types()
        )));
    }
    unify_dimensions(
        contract.dimensions(),
        tensor.dimensions(),
        &mut symbols.dimensions,
        &context,
    )?;
    if !layout_matches(contract.layouts(), tensor.layout(), &mut symbols.strides)? {
        return Err(invalid_plan(format!(
            "{context} layout {:?} differs from its operation contract {:?}",
            tensor.layout(),
            contract.layouts()
        )));
    }
    Ok(())
}

fn unify_dimensions(
    constraints: &[DimensionConstraint],
    dimensions: &[u64],
    symbols: &mut BTreeMap<String, u64>,
    context: &str,
) -> Result<(), VNextError> {
    for (axis, (constraint, extent)) in constraints.iter().zip(dimensions).enumerate() {
        let valid = match constraint {
            DimensionConstraint::Exact(expected) => expected == extent,
            DimensionConstraint::Range { minimum, maximum } => {
                minimum <= extent && extent <= maximum
            }
            DimensionConstraint::Symbol(symbol) => bind_symbol(symbols, symbol, *extent),
        };
        if !valid {
            return Err(invalid_plan(format!(
                "{context} dimension[{axis}]={extent} violates `{constraint:?}`"
            )));
        }
    }
    Ok(())
}

fn bind_symbol(symbols: &mut BTreeMap<String, u64>, symbol: &str, value: u64) -> bool {
    if value == 0 {
        return false;
    }
    match symbols.get(symbol) {
        Some(existing) => *existing == value,
        None => {
            symbols.insert(symbol.to_owned(), value);
            true
        }
    }
}

fn infer_tensor(
    contract: &TensorContract,
    symbols: &mut TensorSymbols,
    node_id: &NodeId,
) -> Result<ResolvedTensorSpec, VNextError> {
    let element_type = contract
        .element_types()
        .iter()
        .copied()
        .next()
        .filter(|_| contract.element_types().len() == 1)
        .ok_or_else(|| {
            invalid_plan(format!(
                "node `{node_id}` output dtype is ambiguous; provide an explicit tensor"
            ))
        })?;
    let dimensions = contract
        .dimensions()
        .iter()
        .map(|dimension| match dimension {
            DimensionConstraint::Exact(value) => Ok(*value),
            DimensionConstraint::Range { minimum, maximum } if minimum == maximum => Ok(*minimum),
            DimensionConstraint::Range { .. } => Err(invalid_plan(format!(
                "node `{node_id}` output range is ambiguous; provide an explicit tensor"
            ))),
            DimensionConstraint::Symbol(symbol) => symbols
                .dimensions
                .get(symbol)
                .copied()
                .ok_or_else(|| {
                    invalid_plan(format!(
                        "node `{node_id}` output symbol `{symbol}` is unresolved; provide an explicit tensor"
                    ))
                }),
        })
        .collect::<Result<Vec<_>, VNextError>>()?;
    let layout = infer_layout(contract.layouts(), &dimensions, &symbols.strides, node_id)?;
    ResolvedTensorSpec::new(dimensions, element_type, layout)
}

fn infer_layout(
    layouts: &[LayoutConstraint],
    dimensions: &[u64],
    stride_symbols: &BTreeMap<String, u64>,
    node_id: &NodeId,
) -> Result<ResolvedTensorLayout, VNextError> {
    if layouts.len() != 1 {
        return Err(invalid_plan(format!(
            "node `{node_id}` output layout is ambiguous; provide an explicit tensor"
        )));
    }
    match &layouts[0] {
        LayoutConstraint::Contiguous => Ok(ResolvedTensorLayout::Contiguous),
        LayoutConstraint::Strided { strides } => {
            let byte_strides = strides
                .iter()
                .map(|stride| match stride {
                    StrideConstraint::ExactBytes(value) => Ok(*value),
                    StrideConstraint::Symbol(symbol) => {
                        stride_symbols.get(symbol).copied().ok_or_else(|| {
                            invalid_plan(format!(
                                "node `{node_id}` stride symbol `{symbol}` is unresolved"
                            ))
                        })
                    }
                })
                .collect::<Result<Vec<_>, VNextError>>()?;
            Ok(ResolvedTensorLayout::Strided { byte_strides })
        }
        LayoutConstraint::Blocked { block, axis_order } => {
            let divisible = dimensions
                .iter()
                .zip(block)
                .all(|(extent, block)| extent % block == 0);
            let padding = if divisible {
                BlockedTensorPadding::Exact
            } else {
                let physical_dimensions = axis_order
                    .iter()
                    .map(|axis| {
                        let extent = dimensions[*axis as usize];
                        let block = block[*axis as usize];
                        extent
                            .checked_add(block - 1)
                            .map(|value| value / block * block)
                            .ok_or_else(|| invalid_plan("blocked tensor padding overflows u64"))
                    })
                    .collect::<Result<Vec<_>, VNextError>>()?;
                BlockedTensorPadding::ZeroFill {
                    physical_dimensions,
                }
            };
            Ok(ResolvedTensorLayout::Blocked {
                block: block.clone(),
                axis_order: axis_order.clone(),
                padding,
            })
        }
    }
}

fn layout_matches(
    constraints: &[LayoutConstraint],
    layout: &ResolvedTensorLayout,
    symbols: &mut BTreeMap<String, u64>,
) -> Result<bool, VNextError> {
    for constraint in constraints {
        let mut candidate_symbols = symbols.clone();
        let matches = match (constraint, layout) {
            (LayoutConstraint::Contiguous, ResolvedTensorLayout::Contiguous) => true,
            (
                LayoutConstraint::Strided { strides },
                ResolvedTensorLayout::Strided { byte_strides },
            ) if strides.len() == byte_strides.len() => {
                strides
                    .iter()
                    .zip(byte_strides)
                    .all(|(constraint, stride)| match constraint {
                        StrideConstraint::ExactBytes(expected) => expected == stride,
                        StrideConstraint::Symbol(symbol) => {
                            bind_symbol(&mut candidate_symbols, symbol, *stride)
                        }
                    })
            }
            (
                LayoutConstraint::Blocked { block, axis_order },
                ResolvedTensorLayout::Blocked {
                    block: actual_block,
                    axis_order: actual_axis_order,
                    ..
                },
            ) => block == actual_block && axis_order == actual_axis_order,
            _ => false,
        };
        if matches {
            *symbols = candidate_symbols;
            return Ok(true);
        }
    }
    Ok(false)
}

fn dedicated_weight_locations(
    family: &PreparedModelFamily,
    execution_weight_schema: Option<&WeightSchema>,
    execution_weight_fingerprint: &str,
) -> Result<BTreeMap<WeightId, WeightComponentLocation>, VNextError> {
    referenced_weight_components(family, execution_weight_schema)?
        .into_iter()
        .map(|component| {
            let length_bytes = component.physical_bytes()?;
            Ok((
                component.id.clone(),
                WeightComponentLocation {
                    resource_id: hashed_resource_id(
                        "weight-probe",
                        execution_weight_fingerprint,
                        component.id.as_str(),
                    )?,
                    offset_bytes: 0,
                    length_bytes,
                    element_type: component.physical_element_type(),
                },
            ))
        })
        .collect()
}

fn arena_weight_locations(
    family: &PreparedModelFamily,
    execution_weight_schema: Option<&WeightSchema>,
    execution_weight_fingerprint: &str,
    provider_alignment_bytes: u64,
    packing: WeightArenaPacking,
) -> Result<BTreeMap<WeightId, WeightComponentLocation>, VNextError> {
    let components = referenced_weight_components(family, execution_weight_schema)?;
    if let WeightArenaPacking::Bounded { target_bytes } = packing {
        return weight_arena::bounded_locations(
            components,
            execution_weight_fingerprint,
            provider_alignment_bytes,
            target_bytes,
        );
    }
    let mut arena_ids = BTreeMap::<ElementType, ResourceId>::new();
    let mut next_offsets = BTreeMap::<ElementType, u64>::new();
    let mut locations = BTreeMap::new();
    for component in components {
        let element_type = component.physical_element_type();
        let alignment = provider_alignment_bytes.max(element_type.size_bytes());
        let next_offset = next_offsets.entry(element_type).or_insert(0);
        let offset_bytes = checked_align_up(*next_offset, alignment)?;
        let length_bytes = component.physical_bytes()?;
        *next_offset = offset_bytes
            .checked_add(length_bytes)
            .ok_or_else(|| invalid_plan("weight arena byte range overflows u64"))?;
        let resource_id = arena_ids
            .entry(element_type)
            .or_insert(hashed_resource_id(
                "weight-arena",
                execution_weight_fingerprint,
                &serde_json::to_string(&element_type).map_err(|error| {
                    VNextError::Serialization {
                        context: "serialize weight arena element type",
                        message: error.to_string(),
                    }
                })?,
            )?)
            .clone();
        locations.insert(
            component.id.clone(),
            WeightComponentLocation {
                resource_id,
                offset_bytes,
                length_bytes,
                element_type,
            },
        );
    }
    Ok(locations)
}

fn referenced_weight_components<'schema>(
    family: &PreparedModelFamily,
    execution_weight_schema: Option<&'schema WeightSchema>,
) -> Result<Vec<&'schema super::super::WeightComponentSpec>, VNextError> {
    let Some(execution_weight_schema) = execution_weight_schema else {
        if !family.program().weights().is_empty() {
            return Err(invalid_plan("program weights require an execution schema"));
        }
        return Ok(Vec::new());
    };
    let referenced = family
        .program()
        .weights()
        .iter()
        .map(|weight| execution_weight_schema.physical_component_refs(&weight.weight_id))
        .collect::<Result<Vec<_>, VNextError>>()?
        .into_iter()
        .flatten()
        .map(|component| component.id.clone())
        .collect::<BTreeSet<_>>();
    Ok(execution_weight_schema
        .components
        .iter()
        .filter(|component| referenced.contains(&component.id))
        .collect())
}

fn checked_align_up(value: u64, alignment: u64) -> Result<u64, VNextError> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(invalid_plan("weight arena alignment is invalid"));
    }
    value
        .checked_add(alignment - 1)
        .map(|sum| sum & !(alignment - 1))
        .ok_or_else(|| invalid_plan("weight arena alignment overflows u64"))
}

fn hashed_resource_id(
    kind: &str,
    family_fingerprint: &str,
    semantic_identity: &str,
) -> Result<ResourceId, VNextError> {
    let digest =
        Sha256::digest(format!("{kind}\0{family_fingerprint}\0{semantic_identity}").as_bytes());
    ResourceId::new(format!("resource/{kind}/sha256/{digest:x}"))
}

fn build_value_storages(
    family: &PreparedModelFamily,
    execution_weight_schema: Option<&WeightSchema>,
    catalog: &CapabilityCatalog,
    tensors: &BTreeMap<ProgramValueId, ResolvedTensorSpec>,
    weight_locations: &BTreeMap<WeightId, WeightComponentLocation>,
    family_fingerprint: &str,
) -> Result<BTreeMap<ProgramValueId, ResolvedValueStorage>, VNextError> {
    let program = family.program();
    let mut storages = BTreeMap::new();
    for input in program.inputs() {
        storages.insert(
            input.clone(),
            activation_storage(input, tensors, family_fingerprint)?,
        );
    }
    for weight in program.weights() {
        let components = execution_weight_schema
            .ok_or_else(|| invalid_plan("program weight has no execution schema"))?
            .physical_component_refs(&weight.weight_id)?
            .into_iter()
            .map(|component| {
                let location = weight_locations.get(&component.id).ok_or_else(|| {
                    invalid_plan(format!(
                        "weight component `{}` has no physical location",
                        component.id
                    ))
                })?;
                ResolvedStorageComponent::new(
                    Some(component.id.clone()),
                    location.resource_id.clone(),
                    location.offset_bytes,
                    location.length_bytes,
                    location.element_type,
                )
            })
            .collect::<Result<Vec<_>, VNextError>>()?;
        storages.insert(
            weight.value_id.clone(),
            ResolvedValueStorage::composite(components)?,
        );
    }
    for state in program.states() {
        let tensor = tensors
            .get(&state.value_id)
            .ok_or_else(|| invalid_plan(format!("state `{}` has no resolved tensor", state.id)))?;
        let tensor_minimum_bytes = tensor.minimum_storage_bytes()?;
        let state_minimum_bytes = checked_align_up(
            state.capacity_demand.minimum_bytes(tensor_minimum_bytes)?,
            tensor.element_type().size_bytes(),
        )?;
        storages.insert(
            state.value_id.clone(),
            ResolvedValueStorage::single(
                hashed_resource_id("state", family_fingerprint, state.id.as_str())?,
                0,
                state_minimum_bytes,
                tensor.element_type(),
            )?,
        );
    }
    for node in program.blocks().iter().flat_map(|block| &block.nodes) {
        let operation = catalog.operation_for_node(&node.id, &node.operation_id)?;
        for (value_id, contract) in node.outputs.iter().zip(&operation.outputs) {
            let storage = match contract.alias() {
                AliasPolicy::MustAlias { tensor_index }
                | AliasPolicy::ReadOnlyView { tensor_index } => {
                    let input = node.inputs.get(*tensor_index as usize).ok_or_else(|| {
                        invalid_plan(format!("node `{}` aliases an absent input", node.id))
                    })?;
                    storages.get(input).cloned().ok_or_else(|| {
                        invalid_plan(format!(
                            "node `{}` alias input `{input}` has no storage",
                            node.id
                        ))
                    })?
                }
                AliasPolicy::NoAlias | AliasPolicy::MayAlias { .. } => {
                    activation_storage(value_id, tensors, family_fingerprint)?
                }
            };
            storages.insert(value_id.clone(), storage);
        }
    }
    Ok(storages)
}

fn activation_storage(
    value_id: &ProgramValueId,
    tensors: &BTreeMap<ProgramValueId, ResolvedTensorSpec>,
    family_fingerprint: &str,
) -> Result<ResolvedValueStorage, VNextError> {
    let tensor = tensors
        .get(value_id)
        .ok_or_else(|| invalid_plan(format!("activation `{value_id}` has no resolved tensor")))?;
    ResolvedValueStorage::single(
        hashed_resource_id("activation", family_fingerprint, value_id.as_str())?,
        0,
        tensor.minimum_storage_bytes()?,
        tensor.element_type(),
    )
}

#[allow(clippy::too_many_arguments)]
fn resolve_nodes<P: RuntimePolicy>(
    family: &PreparedModelFamily,
    execution_weight_schema: Option<&WeightSchema>,
    prepared_family_fingerprint: &str,
    catalog: &CapabilityCatalog,
    policy: &P,
    planning: &OperationPlanningHandle<'_>,
    options: &ProgramPlanCompileOptions,
    tensors: &BTreeMap<ProgramValueId, ResolvedTensorSpec>,
    storages: &BTreeMap<ProgramValueId, ResolvedValueStorage>,
) -> Result<Vec<PlanNodeResolution>, VNextError> {
    family
        .program()
        .blocks()
        .iter()
        .flat_map(|block| &block.nodes)
        .map(|node| {
            let operation = catalog.operation_for_node(&node.id, &node.operation_id)?;
            let values = node
                .inputs
                .iter()
                .zip(&operation.inputs)
                .enumerate()
                .map(|(ordinal, (value_id, contract))| {
                    resolved_binding(
                        family,
                        execution_weight_schema,
                        value_id,
                        ResolvedValueRole::Input,
                        ordinal as u32,
                        contract,
                        tensors,
                        storages,
                    )
                })
                .chain(node.outputs.iter().zip(&operation.outputs).enumerate().map(
                    |(ordinal, (value_id, contract))| {
                        resolved_binding(
                            family,
                            execution_weight_schema,
                            value_id,
                            ResolvedValueRole::Output,
                            ordinal as u32,
                            contract,
                            tensors,
                            storages,
                        )
                    },
                ))
                .collect::<Result<Vec<_>, VNextError>>()?;
            PlanNodeResolution::resolve_with_family_fingerprint(
                family,
                execution_weight_schema,
                prepared_family_fingerprint,
                catalog,
                policy,
                planning,
                node.id.clone(),
                values,
                options
                    .required_capabilities
                    .get(&node.id)
                    .cloned()
                    .unwrap_or_default(),
                options.preferred_providers.get(&node.id).cloned(),
            )
        })
        .collect()
}

fn resolved_binding(
    family: &PreparedModelFamily,
    execution_weight_schema: Option<&WeightSchema>,
    value_id: &ProgramValueId,
    role: ResolvedValueRole,
    ordinal: u32,
    contract: &TensorContract,
    tensors: &BTreeMap<ProgramValueId, ResolvedTensorSpec>,
    storages: &BTreeMap<ProgramValueId, ResolvedValueStorage>,
) -> Result<ResolvedValueBinding, VNextError> {
    let program_weight = family.program().weight_for_value(value_id);
    let usage = if program_weight.is_some() {
        BufferUsage::Weights
    } else if family.program().state_for_value(value_id).is_some() {
        BufferUsage::State
    } else {
        BufferUsage::Activations
    };
    ResolvedValueBinding::new(
        value_id.clone(),
        role,
        ordinal,
        tensors
            .get(value_id)
            .cloned()
            .ok_or_else(|| invalid_plan(format!("value `{value_id}` has no resolved tensor")))?,
        contract.access(),
        if role == ResolvedValueRole::Input {
            AliasPolicy::NoAlias
        } else {
            contract.alias().clone()
        },
        usage,
        program_weight
            .map(|weight| {
                ResolvedWeightBinding::from_schema(
                    execution_weight_schema
                        .ok_or_else(|| invalid_plan("program weight has no execution schema"))?,
                    &weight.weight_id,
                )
            })
            .transpose()?,
        storages
            .get(value_id)
            .cloned()
            .ok_or_else(|| invalid_plan(format!("value `{value_id}` has no resolved storage")))?,
    )
}

#[cfg(test)]
mod tests {
    use crate::TensorAccess;

    use super::{
        infer_tensor, unify_tensor, AliasPolicy, BTreeSet, DimensionConstraint, ElementType,
        LayoutConstraint, NodeId, ProgramValueId, ResolvedTensorLayout, ResolvedTensorSpec,
        StrideConstraint, TensorContract, TensorSymbols,
    };

    #[test]
    fn dimension_and_stride_symbols_are_independent_domains() {
        let contract = TensorContract::new(
            vec![DimensionConstraint::Symbol("shared".to_owned())],
            BTreeSet::from([ElementType::F32]),
            vec![LayoutConstraint::Strided {
                strides: vec![StrideConstraint::Symbol("shared".to_owned())],
            }],
            TensorAccess::Read,
            AliasPolicy::NoAlias,
        )
        .unwrap();
        let tensor = ResolvedTensorSpec::new(
            vec![4],
            ElementType::F32,
            ResolvedTensorLayout::Strided {
                byte_strides: vec![16],
            },
        )
        .unwrap();
        let mut symbols = TensorSymbols::default();
        let value_id = ProgramValueId::new("value.symbol-domains").unwrap();
        unify_tensor(
            &contract,
            &tensor,
            &mut symbols,
            &NodeId::new("node.symbol-domains").unwrap(),
            "input",
            0,
            &value_id,
        )
        .unwrap();
        assert_eq!(symbols.dimensions.get("shared"), Some(&4));
        assert_eq!(symbols.strides.get("shared"), Some(&16));
    }

    #[test]
    fn ambiguous_output_range_or_layout_requires_an_explicit_tensor() {
        let range = TensorContract::new(
            vec![DimensionConstraint::Range {
                minimum: 1,
                maximum: 8,
            }],
            BTreeSet::from([ElementType::F32]),
            vec![LayoutConstraint::Contiguous],
            TensorAccess::Write,
            AliasPolicy::NoAlias,
        )
        .unwrap();
        let mut symbols = TensorSymbols::default();
        let node_id = NodeId::new("node.ambiguous").unwrap();
        assert!(infer_tensor(&range, &mut symbols, &node_id).is_err());

        let layouts = TensorContract::new(
            vec![DimensionConstraint::Exact(4)],
            BTreeSet::from([ElementType::F32]),
            vec![
                LayoutConstraint::Contiguous,
                LayoutConstraint::Strided {
                    strides: vec![StrideConstraint::ExactBytes(4)],
                },
            ],
            TensorAccess::Write,
            AliasPolicy::NoAlias,
        )
        .unwrap();
        assert!(infer_tensor(&layouts, &mut symbols, &node_id).is_err());
    }
}
