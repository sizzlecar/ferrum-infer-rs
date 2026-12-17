use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

mod checkpoint;
#[cfg(test)]
mod fingerprint_tests;
mod program_index;
pub use checkpoint::{
    CheckpointInputDependency, ProgramCheckpointInputs, StateCheckpointCapability,
    StateCheckpointContents, StateCheckpointContract, PROGRAM_CHECKPOINT_INPUTS_VERSION,
    STATE_CHECKPOINT_CONTRACT_VERSION,
};

use super::{
    checked_elements, physical_component_ids, validate_physical_layout_budget, AttributeId,
    AxisWeightComponent, ContractVersion, ElementType, ExternalModelMetadataId,
    FamilyNumericalProfiles, HadamardApplication, HadamardSigns, ModelFamilyId, NodeId,
    NumericalExecutionProfile, NumericalProfileId, OperationId, PhysicalStorageLayout,
    PhysicalWeightComponentBinding, PhysicalWeightLayout, PhysicalWeightPadding, ProgramValueId,
    ResolvedTensorLayout, ResolvedWeightBinding, ResolvedWeightComponentLayout,
    ResolvedWeightLogicalValidation, RnF16FragmentPlanV1, SemanticValue, StateId,
    StateInitialization, TokenizerId, VNextError, WeightComponentRole, WeightEncoding,
    WeightFormatId, WeightId, WeightLayoutId, MAX_PHYSICAL_WEIGHT_LAYOUT_DEPTH,
    MAX_PHYSICAL_WEIGHT_LAYOUT_NODES,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightComponentSpec {
    pub id: WeightId,
    pub role: WeightComponentRole,
    /// Ordered checkpoint tensors forming this physical component. Dense
    /// multi-source components use `[source_count, source_shape...]` and stack
    /// tensors in this exact order. Format adapters may instead define a typed
    /// source recipe (for example values plus quantization sidecars), but must
    /// validate every source identity, order, shape, and resulting byte count.
    /// Aliases are resolved before the model family constructs this schema.
    pub external_names: Vec<String>,
    pub dimensions: Vec<u64>,
    pub encoding: WeightEncoding,
    pub required: bool,
}

impl WeightComponentSpec {
    /// Exact bytes occupied by this physical component. Separate-component
    /// quantized dimensions are byte dimensions. Block-quantized dimensions
    /// are block-grid dimensions and are multiplied by the block ABI size.
    /// Logical element counts live on `WeightTensorSpec` and are checked
    /// against the corresponding physical layout contract.
    pub fn physical_bytes(&self) -> Result<u64, VNextError> {
        self.encoding.physical_bytes(&self.dimensions, &self.id)
    }

    pub fn dense_element_type(&self) -> Option<ElementType> {
        self.encoding.dense_element_type()
    }

    pub fn physical_element_type(&self) -> ElementType {
        self.dense_element_type().unwrap_or(ElementType::U8)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhysicalWeightComponentRef {
    pub component_id: WeightId,
    pub physical_dimensions: Vec<u64>,
    pub resource_bytes: u64,
    pub element_type: ElementType,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightTensorSpec {
    pub id: WeightId,
    pub dimensions: Vec<u64>,
    /// Dtype observed by the program after decoding a numerical weight. For an
    /// explicit `PhysicalComponent` leaf this is its unchanged physical dtype;
    /// that operand carries no decoded logical-weight element count.
    pub logical_element_type: ElementType,
    pub physical_layout: PhysicalWeightLayout,
    pub required: bool,
}

impl WeightTensorSpec {
    pub fn logical_elements(&self) -> Result<u64, VNextError> {
        if matches!(
            self.physical_layout,
            PhysicalWeightLayout::PhysicalComponent(_)
        ) {
            return Err(VNextError::InvalidExecutionPlan {
                reason: format!(
                    "physical component operand `{}` has no decoded logical weight count; use the consuming operation's checked geometry",
                    self.id
                ),
            });
        }
        checked_elements(&self.dimensions).ok_or_else(|| VNextError::InvalidExecutionPlan {
            reason: format!("logical weight `{}` element count overflows u64", self.id),
        })
    }

    pub fn logical_bytes(&self) -> Result<u64, VNextError> {
        self.logical_elements()?
            .checked_mul(self.logical_element_type.size_bytes())
            .ok_or_else(|| VNextError::InvalidExecutionPlan {
                reason: format!("logical weight `{}` byte size overflows u64", self.id),
            })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightSchema {
    pub format_id: WeightFormatId,
    pub layout_id: WeightLayoutId,
    pub version: ContractVersion,
    pub components: Vec<WeightComponentSpec>,
    pub tensors: Vec<WeightTensorSpec>,
}

/// Whether a family has physical checkpoint weights. Absence is a semantic
/// choice, not an empty stored schema or a materializer implementation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", content = "schema", rename_all = "snake_case")]
pub enum ModelWeights {
    None,
    Stored(WeightSchema),
}

impl<'de> Deserialize<'de> for ModelWeights {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        // An empty struct variant rejects stored fields on None. A derived
        // unit variant can otherwise ignore fields despite deny_unknown_fields.
        #[derive(Deserialize)]
        #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
        enum Wire {
            None {},
            Stored { schema: WeightSchema },
        }
        Ok(match Wire::deserialize(deserializer)? {
            Wire::None {} => Self::None,
            Wire::Stored { schema } => Self::Stored(schema),
        })
    }
}

impl From<WeightSchema> for ModelWeights {
    fn from(schema: WeightSchema) -> Self {
        Self::Stored(schema)
    }
}

impl ModelWeights {
    pub fn stored_schema(&self) -> Result<&WeightSchema, VNextError> {
        match self {
            Self::Stored(schema) => Ok(schema),
            Self::None => Err(VNextError::InvalidExecutionPlan {
                reason: "model declares no stored weights".to_owned(),
            }),
        }
    }

    fn normalize(&mut self) {
        if let Self::Stored(schema) = self {
            schema.normalize();
        }
    }

    fn validate(
        &self,
        family_id: &ModelFamilyId,
        metadata: &ModelSemanticMetadata,
    ) -> Result<(), VNextError> {
        match self {
            Self::Stored(schema) => schema.validate(family_id),
            Self::None if matches!(metadata, ModelSemanticMetadata::TensorComponent) => Ok(()),
            Self::None => Err(VNextError::InvalidModelConfig {
                family_id: family_id.to_string(),
                field: "weights".to_owned(),
                reason: "causal language families require stored weights".to_owned(),
            }),
        }
    }

    fn validate_program_references(
        &self,
        family_id: &ModelFamilyId,
        program: &ModelProgram,
    ) -> Result<(), VNextError> {
        match self {
            Self::Stored(schema) => schema.validate_program_references(family_id, program),
            Self::None if program.weights().is_empty() => Ok(()),
            Self::None => Err(VNextError::InvalidModelConfig {
                family_id: family_id.to_string(),
                field: "program.weights".to_owned(),
                reason: "a family without stored weights cannot declare program weights".to_owned(),
            }),
        }
    }
}

impl WeightSchema {
    /// Canonical order used for execution-plan fingerprints and materializer revalidation.
    pub fn normalize(&mut self) {
        self.components
            .sort_by(|left, right| left.id.cmp(&right.id));
        for tensor in &mut self.tensors {
            tensor.physical_layout.normalize();
        }
        self.tensors.sort_by(|left, right| left.id.cmp(&right.id));
    }

    pub fn validate(&self, family_id: &ModelFamilyId) -> Result<(), VNextError> {
        if self.version.major == 0 || self.components.is_empty() || self.tensors.is_empty() {
            return Err(VNextError::UnknownWeightLayout {
                family_id: family_id.to_string(),
                layout_id: self.layout_id.to_string(),
            });
        }
        for tensor in &self.tensors {
            validate_physical_layout_budget(&tensor.physical_layout).map_err(|reason| {
                VNextError::InvalidModelConfig {
                    family_id: family_id.to_string(),
                    field: format!("weight_schema.tensors.{}.physical_layout", tensor.id),
                    reason,
                }
            })?;
        }
        let mut component_ids = BTreeSet::new();
        let mut names = BTreeSet::new();
        let mut components = BTreeMap::new();
        let mut quantization_abis = BTreeMap::new();
        for component in &self.components {
            if !component_ids.insert(component.id.clone())
                || component.external_names.is_empty()
                || (component.dimensions.is_empty()
                    && !(matches!(component.encoding, WeightEncoding::Dense { .. })
                        && self.tensors.iter().any(|tensor| {
                            matches!(&tensor.physical_layout,
                                PhysicalWeightLayout::PhysicalComponent(view)
                                    if view.component_id() == &component.id)
                        })))
                || component
                    .external_names
                    .iter()
                    .any(|name| name.trim().is_empty() || !names.insert(name.clone()))
                || component.dimensions.iter().any(|extent| *extent == 0)
            {
                return Err(VNextError::InvalidModelConfig {
                    family_id: family_id.to_string(),
                    field: "weight_schema.components".to_owned(),
                    reason: "component identities, names, and dimensions must be valid and unique"
                        .to_owned(),
                });
            }
            if let WeightEncoding::Quantized(quantization) = &component.encoding {
                quantization.validate()?;
            }
            if let WeightEncoding::BlockQuantized(quantization) = &component.encoding {
                quantization.validate()?;
            }
            let quantization_format = match &component.encoding {
                WeightEncoding::Quantized(spec) => Some(&spec.format_id),
                WeightEncoding::BlockQuantized(spec) => Some(&spec.format_id),
                WeightEncoding::Dense { .. } | WeightEncoding::DenseAffine { .. } => None,
            };
            if let Some(format_id) = quantization_format {
                if let Some(existing) = quantization_abis.get(format_id) {
                    if existing != &component.encoding {
                        return Err(VNextError::InvalidModelConfig {
                            family_id: family_id.to_string(),
                            field: "weight_schema.components.encoding".to_owned(),
                            reason: format!(
                                "quantization format `{format_id}` maps to conflicting physical ABIs"
                            ),
                        });
                    }
                } else {
                    quantization_abis.insert(format_id.clone(), component.encoding.clone());
                }
            }
            if let WeightEncoding::DenseAffine { element_type, .. } = &component.encoding {
                if component.role != WeightComponentRole::Values
                    || !matches!(
                        element_type,
                        ElementType::F16 | ElementType::Bf16 | ElementType::F32
                    )
                {
                    return Err(VNextError::InvalidModelConfig {
                        family_id: family_id.to_string(),
                        field: "weight_schema.components.encoding".to_owned(),
                        reason: format!(
                            "affine dense component `{}` must be a floating-point value component",
                            component.id
                        ),
                    });
                }
            }
            component
                .physical_bytes()
                .map_err(|error| VNextError::InvalidModelConfig {
                    family_id: family_id.to_string(),
                    field: "weight_schema.components.dimensions".to_owned(),
                    reason: error.to_string(),
                })?;
            let role_encoding_valid = match component.role {
                WeightComponentRole::TransformSigns => {
                    component.dimensions.len() == 1
                        && matches!(
                            component.encoding,
                            WeightEncoding::Dense {
                                element_type: ElementType::F32
                            }
                        )
                }
                WeightComponentRole::Scales => matches!(
                    component.encoding,
                    WeightEncoding::Dense {
                        element_type: ElementType::U8
                            | ElementType::F16
                            | ElementType::Bf16
                            | ElementType::F32
                    }
                ),
                WeightComponentRole::ZeroPoints
                | WeightComponentRole::Indices
                | WeightComponentRole::Permutation => matches!(
                    component.encoding,
                    WeightEncoding::Dense {
                        element_type: ElementType::U8
                            | ElementType::U32
                            | ElementType::I8
                            | ElementType::I32
                    }
                ),
                WeightComponentRole::PackedValues => {
                    matches!(
                        component.encoding,
                        WeightEncoding::Quantized(_) | WeightEncoding::BlockQuantized(_)
                    )
                }
                _ => true,
            };
            if !role_encoding_valid {
                return Err(VNextError::InvalidModelConfig {
                    family_id: family_id.to_string(),
                    field: "weight_schema.components.encoding".to_owned(),
                    reason: format!(
                        "component `{}` encoding is incompatible with its structural role",
                        component.id
                    ),
                });
            }
            components.insert(component.id.clone(), component);
        }

        let mut tensor_ids = BTreeSet::new();
        let mut referenced_components = BTreeSet::new();
        for tensor in &self.tensors {
            if !tensor_ids.insert(tensor.id.clone())
                || tensor.dimensions.is_empty()
                || tensor.dimensions.iter().any(|extent| *extent == 0)
            {
                return Err(VNextError::InvalidModelConfig {
                    family_id: family_id.to_string(),
                    field: "weight_schema.tensors".to_owned(),
                    reason: "logical weight identities and dimensions must be valid and unique"
                        .to_owned(),
                });
            }
            self.validate_physical_layout(
                family_id,
                tensor,
                &components,
                &mut referenced_components,
            )?;
        }
        if let Some(component) = self
            .components
            .iter()
            .find(|component| component.required && !referenced_components.contains(&component.id))
        {
            return Err(VNextError::InvalidModelConfig {
                family_id: family_id.to_string(),
                field: "weight_schema.components".to_owned(),
                reason: format!(
                    "required component `{}` is not referenced by a logical weight",
                    component.id
                ),
            });
        }
        Ok(())
    }

    pub fn fingerprint(&self) -> Result<String, VNextError> {
        let bytes = serde_json::to_vec(self).map_err(|error| VNextError::Serialization {
            context: "fingerprint weight schema",
            message: error.to_string(),
        })?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }

    pub fn quantization_formats(&self) -> BTreeSet<super::QuantizationFormatId> {
        self.components
            .iter()
            .filter_map(|component| match &component.encoding {
                WeightEncoding::Quantized(spec) => Some(spec.format_id.clone()),
                WeightEncoding::BlockQuantized(spec) => Some(spec.format_id.clone()),
                WeightEncoding::Dense { .. } | WeightEncoding::DenseAffine { .. } => None,
            })
            .collect()
    }

    fn validate_physical_layout(
        &self,
        family_id: &ModelFamilyId,
        tensor: &WeightTensorSpec,
        components: &BTreeMap<WeightId, &WeightComponentSpec>,
        referenced: &mut BTreeSet<WeightId>,
    ) -> Result<(), VNextError> {
        let mut validator = PhysicalLayoutValidator {
            family_id,
            tensor_id: &tensor.id,
            components,
            referenced,
            visited_nodes: 0,
            hadamard_active: false,
        };
        validator.validate_layout(
            &tensor.physical_layout,
            &tensor.dimensions,
            tensor.logical_element_type,
            1,
        )
    }

    pub fn tensor(&self, weight_id: &WeightId) -> Option<&WeightTensorSpec> {
        self.tensors.iter().find(|tensor| &tensor.id == weight_id)
    }

    /// Ordered physical components needed to materialize one logical value.
    /// The order is the schema's component order and is therefore stable for
    /// fingerprints and resource-plan evidence.
    pub fn physical_component_refs(
        &self,
        weight_id: &WeightId,
    ) -> Result<Vec<&WeightComponentSpec>, VNextError> {
        let tensor = self
            .tensor(weight_id)
            .ok_or_else(|| VNextError::InvalidExecutionPlan {
                reason: format!("unknown logical weight `{weight_id}`"),
            })?;
        let required = physical_component_ids(&tensor.physical_layout).map_err(|reason| {
            VNextError::InvalidExecutionPlan {
                reason: format!(
                    "logical weight `{weight_id}` has invalid physical layout: {reason}"
                ),
            }
        })?;
        let result = self
            .components
            .iter()
            .filter(|component| required.contains(&component.id))
            .collect::<Vec<_>>();
        if result.len() != required.len() {
            return Err(VNextError::InvalidExecutionPlan {
                reason: format!("logical weight `{weight_id}` references an unknown component"),
            });
        }
        Ok(result)
    }

    pub fn physical_bytes(&self, weight_id: &WeightId) -> Result<u64, VNextError> {
        self.physical_component_refs(weight_id)?
            .into_iter()
            .try_fold(0_u64, |total, component| {
                total
                    .checked_add(component.physical_bytes()?)
                    .ok_or_else(|| VNextError::InvalidExecutionPlan {
                        reason: format!("logical weight `{weight_id}` physical bytes overflow u64"),
                    })
            })
    }

    pub fn physical_resource_requirements(
        &self,
        weight_id: &WeightId,
    ) -> Result<Vec<PhysicalWeightComponentRef>, VNextError> {
        self.physical_component_refs(weight_id)?
            .into_iter()
            .map(|component| {
                Ok(PhysicalWeightComponentRef {
                    component_id: component.id.clone(),
                    physical_dimensions: component.dimensions.clone(),
                    resource_bytes: component.physical_bytes()?,
                    element_type: component.physical_element_type(),
                })
            })
            .collect()
    }
}

impl ResolvedWeightBinding {
    pub fn from_schema(schema: &WeightSchema, weight_id: &WeightId) -> Result<Self, VNextError> {
        let tensor = schema
            .tensor(weight_id)
            .ok_or_else(|| VNextError::InvalidExecutionPlan {
                reason: format!("unknown logical weight `{weight_id}`"),
            })?;
        let mut components = schema
            .physical_component_refs(weight_id)?
            .into_iter()
            .map(|component| {
                ResolvedWeightComponentLayout::from_parts(
                    component.id.clone(),
                    component.role,
                    component.dimensions.clone(),
                    component.encoding.clone(),
                )
            })
            .collect::<Vec<_>>();
        components.sort_by(|left, right| left.component_id().cmp(right.component_id()));
        let binding = Self::from_parts(
            weight_id.clone(),
            schema.format_id.clone(),
            schema.layout_id.clone(),
            schema.version,
            tensor.physical_layout.clone(),
            components,
        )?;
        binding.validate_logical(&tensor.dimensions, tensor.logical_element_type)?;
        Ok(binding)
    }

    pub fn validate_logical(
        &self,
        logical_dimensions: &[u64],
        logical_element_type: ElementType,
    ) -> Result<(), VNextError> {
        ResolvedWeightLogicalValidation::validate_logical_contract(
            self,
            logical_dimensions,
            logical_element_type,
        )
    }
}

impl ResolvedWeightLogicalValidation for ResolvedWeightBinding {
    fn validate_logical_contract(
        &self,
        logical_dimensions: &[u64],
        logical_element_type: ElementType,
    ) -> Result<(), VNextError> {
        self.validate_structure()?;
        let schema = WeightSchema {
            format_id: self.schema_format_id().clone(),
            layout_id: self.layout_id().clone(),
            version: self.schema_version(),
            components: self
                .components()
                .iter()
                .map(|component| WeightComponentSpec {
                    id: component.component_id().clone(),
                    role: component.role(),
                    external_names: vec![format!("resolved.{}", component.component_id())],
                    dimensions: component.physical_dimensions().to_vec(),
                    encoding: component.encoding().clone(),
                    required: true,
                })
                .collect(),
            tensors: vec![WeightTensorSpec {
                id: self.weight_id().clone(),
                dimensions: logical_dimensions.to_vec(),
                logical_element_type,
                physical_layout: self.physical_layout().clone(),
                required: true,
            }],
        };
        schema.validate(&ModelFamilyId::new("family.resolved-weight-binding")?)
    }
}

struct PhysicalLayoutValidator<'schema, 'references> {
    family_id: &'schema ModelFamilyId,
    tensor_id: &'schema WeightId,
    components: &'schema BTreeMap<WeightId, &'schema WeightComponentSpec>,
    referenced: &'references mut BTreeSet<WeightId>,
    visited_nodes: usize,
    hadamard_active: bool,
}

impl<'schema, 'references> PhysicalLayoutValidator<'schema, 'references> {
    fn invalid(&self, reason: impl Into<String>) -> VNextError {
        VNextError::InvalidModelConfig {
            family_id: self.family_id.to_string(),
            field: format!("weight_schema.tensors.{}.physical_layout", self.tensor_id),
            reason: reason.into(),
        }
    }

    fn visit_node(&mut self, depth: usize) -> Result<(), VNextError> {
        if depth > MAX_PHYSICAL_WEIGHT_LAYOUT_DEPTH {
            return Err(self.invalid(format!(
                "physical layout depth exceeds {MAX_PHYSICAL_WEIGHT_LAYOUT_DEPTH}"
            )));
        }
        self.visited_nodes = self
            .visited_nodes
            .checked_add(1)
            .ok_or_else(|| self.invalid("physical layout node count overflows usize"))?;
        if self.visited_nodes > MAX_PHYSICAL_WEIGHT_LAYOUT_NODES {
            return Err(self.invalid(format!(
                "physical layout node count exceeds {MAX_PHYSICAL_WEIGHT_LAYOUT_NODES}"
            )));
        }
        Ok(())
    }

    fn component(
        &self,
        component_id: &WeightId,
    ) -> Result<&'schema WeightComponentSpec, VNextError> {
        self.components
            .get(component_id)
            .copied()
            .ok_or_else(|| self.invalid(format!("unknown component `{component_id}`")))
    }

    fn bind_component(
        &mut self,
        binding: &PhysicalWeightComponentBinding,
        semantic_dimensions: &[u64],
        role: WeightComponentRole,
        depth: usize,
    ) -> Result<&'schema WeightComponentSpec, VNextError> {
        self.visit_node(depth)?;
        let component = self.component(&binding.component_id)?;
        if component.role != role {
            return Err(self.invalid(format!(
                "component `{}` has role {:?}, expected {:?}",
                component.id, component.role, role
            )));
        }
        self.validate_storage(component, semantic_dimensions, &binding.storage)?;
        if !self.referenced.insert(component.id.clone()) {
            return Err(self.invalid(format!(
                "component `{}` is referenced more than once in the physical layout tree",
                component.id
            )));
        }
        Ok(component)
    }

    fn validate_storage(
        &self,
        component: &WeightComponentSpec,
        semantic_dimensions: &[u64],
        storage: &PhysicalStorageLayout,
    ) -> Result<(), VNextError> {
        if semantic_dimensions.is_empty()
            || semantic_dimensions.iter().any(|extent| *extent == 0)
            || checked_elements(semantic_dimensions).is_none()
        {
            return Err(self.invalid(format!(
                "component `{}` has an invalid or overflowing semantic shape",
                component.id
            )));
        }
        let raw_elements = checked_elements(&component.dimensions).ok_or_else(|| {
            self.invalid(format!(
                "component `{}` raw storage shape overflows u64",
                component.id
            ))
        })?;
        match storage {
            PhysicalStorageLayout::Nvfp4Mma16x64 { fragment } => {
                if component.encoding
                    != (WeightEncoding::Dense {
                        element_type: ElementType::U8,
                    })
                    || fragment.packet_dimensions(semantic_dimensions).as_ref()
                        != Some(&component.dimensions)
                {
                    return Err(self.invalid(format!(
                        "component `{}` has invalid NVFP4 MMA fragment geometry",
                        component.id
                    )));
                }
            }
            PhysicalStorageLayout::Contiguous { padding } => {
                let padded = self.resolve_padding(semantic_dimensions, padding)?;
                if component.dimensions != padded {
                    return Err(self.invalid(format!(
                        "component `{}` contiguous shape {:?} differs from its explicit physical shape {:?}",
                        component.id, padded, component.dimensions
                    )));
                }
            }
            PhysicalStorageLayout::Strided {
                strides_in_elements,
                padding,
            } => {
                let padded = self.resolve_padding(semantic_dimensions, padding)?;
                let span = self.checked_strided_span(&padded, strides_in_elements, 1)?;
                if span != raw_elements {
                    return Err(self.invalid(format!(
                        "component `{}` strided span {span} differs from its raw storage element count {raw_elements}",
                        component.id
                    )));
                }
            }
            PhysicalStorageLayout::Tiled {
                tile_shape,
                axis_order,
                tile_strides_in_elements,
                padding,
            } => {
                let rank = semantic_dimensions.len();
                if tile_shape.len() != rank
                    || tile_shape.iter().any(|extent| *extent == 0)
                    || !is_axis_permutation(axis_order, rank)
                    || tile_strides_in_elements.len() != rank
                {
                    return Err(self.invalid(format!(
                        "component `{}` tile shape, axis order, or strides do not match rank",
                        component.id
                    )));
                }
                let padded = self.resolve_padding(semantic_dimensions, padding)?;
                let minimal_padded = semantic_dimensions
                    .iter()
                    .zip(tile_shape)
                    .map(|(extent, tile)| checked_round_up(*extent, *tile))
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| {
                        self.invalid(format!(
                            "component `{}` tile padding overflows u64",
                            component.id
                        ))
                    })?;
                match padding {
                    PhysicalWeightPadding::Exact if minimal_padded != semantic_dimensions => {
                        return Err(self.invalid(format!(
                            "component `{}` needs tile padding but declares exact storage",
                            component.id
                        )));
                    }
                    PhysicalWeightPadding::ZeroFill { .. } if padded != minimal_padded => {
                        return Err(self.invalid(format!(
                            "component `{}` tiled zero-fill shape is not the unique minimal padded shape",
                            component.id
                        )));
                    }
                    _ => {}
                }
                let semantic_grid = padded
                    .iter()
                    .zip(tile_shape)
                    .map(|(extent, tile)| extent / tile)
                    .collect::<Vec<_>>();
                let physical_grid = axis_order
                    .iter()
                    .map(|axis| semantic_grid[*axis as usize])
                    .collect::<Vec<_>>();
                let tile_elements = checked_elements(tile_shape).ok_or_else(|| {
                    self.invalid(format!(
                        "component `{}` tile size overflows u64",
                        component.id
                    ))
                })?;
                let span = self.checked_strided_span(
                    &physical_grid,
                    tile_strides_in_elements,
                    tile_elements,
                )?;
                if span != raw_elements {
                    return Err(self.invalid(format!(
                        "component `{}` tiled span {span} differs from its raw storage element count {raw_elements}",
                        component.id
                    )));
                }
            }
        }
        Ok(())
    }

    fn bind_transform_signs(
        &mut self,
        binding: &PhysicalWeightComponentBinding,
        width: u64,
        depth: usize,
    ) -> Result<(), VNextError> {
        self.visit_node(depth)?;
        let component = self.component(&binding.component_id)?;
        if component.role != WeightComponentRole::TransformSigns
            || component.encoding
                != (WeightEncoding::Dense {
                    element_type: ElementType::F32,
                })
            || binding.storage != PhysicalStorageLayout::exact_contiguous()
        {
            return Err(
                self.invalid("Hadamard signs require exact-contiguous TransformSigns F32 storage")
            );
        }
        self.validate_storage(component, &[width], &binding.storage)?;
        // This narrowly typed, immutable auxiliary resource can be shared.
        // Ordinary value/scales/index bindings still use bind_component's
        // duplicate-reference rejection, including across logical tensors.
        self.referenced.insert(component.id.clone());
        Ok(())
    }

    fn resolve_padding(
        &self,
        semantic_dimensions: &[u64],
        padding: &PhysicalWeightPadding,
    ) -> Result<Vec<u64>, VNextError> {
        match padding {
            PhysicalWeightPadding::Exact => Ok(semantic_dimensions.to_vec()),
            PhysicalWeightPadding::ZeroFill { padded_dimensions } => {
                if padded_dimensions.len() != semantic_dimensions.len()
                    || padded_dimensions.iter().any(|extent| *extent == 0)
                    || padded_dimensions
                        .iter()
                        .zip(semantic_dimensions)
                        .any(|(padded, semantic)| padded < semantic)
                    || padded_dimensions == semantic_dimensions
                    || checked_elements(padded_dimensions).is_none()
                {
                    return Err(self.invalid(
                        "zero-fill padding must explicitly enlarge a valid shape without shrinking any axis",
                    ));
                }
                Ok(padded_dimensions.clone())
            }
        }
    }

    fn checked_strided_span(
        &self,
        dimensions: &[u64],
        strides: &[u64],
        base_span: u64,
    ) -> Result<u64, VNextError> {
        if dimensions.is_empty()
            || dimensions.len() != strides.len()
            || dimensions.iter().any(|extent| *extent == 0)
            || strides.iter().any(|stride| *stride == 0)
            || base_span == 0
        {
            return Err(self.invalid("strided storage dimensions and strides are invalid"));
        }
        let mut axes = dimensions
            .iter()
            .copied()
            .zip(strides.iter().copied())
            .filter(|(extent, _)| *extent > 1)
            .collect::<Vec<_>>();
        axes.sort_by_key(|(_, stride)| *stride);
        let mut span = base_span;
        for (extent, stride) in axes {
            if stride < span {
                return Err(
                    self.invalid("strided storage aliases coordinates or overlaps physical tiles")
                );
            }
            span = extent
                .checked_sub(1)
                .and_then(|count| count.checked_mul(stride))
                .and_then(|addition| span.checked_add(addition))
                .ok_or_else(|| self.invalid("strided storage span overflows u64"))?;
        }
        Ok(span)
    }

    fn grouped_dimensions(
        &self,
        semantic_dimensions: &[u64],
        padding: &PhysicalWeightPadding,
        group_axis: usize,
        group_size: u64,
    ) -> Result<Vec<u64>, VNextError> {
        let axis_extent = semantic_dimensions[group_axis];
        let minimal_axis = checked_round_up(axis_extent, group_size)
            .ok_or_else(|| self.invalid("quantization group padding overflows u64"))?;
        match padding {
            PhysicalWeightPadding::Exact => {
                if minimal_axis != axis_extent {
                    return Err(self.invalid(
                        "quantization groups require padding but exact storage was declared",
                    ));
                }
                Ok(semantic_dimensions.to_vec())
            }
            PhysicalWeightPadding::ZeroFill { padded_dimensions } => {
                if minimal_axis == axis_extent
                    || padded_dimensions.len() != semantic_dimensions.len()
                    || padded_dimensions.iter().enumerate().any(|(axis, extent)| {
                        if axis == group_axis {
                            *extent != minimal_axis
                        } else {
                            *extent != semantic_dimensions[axis]
                        }
                    })
                {
                    return Err(self.invalid(
                        "quantization zero-fill must pad only the group axis to its unique minimal extent",
                    ));
                }
                checked_elements(padded_dimensions)
                    .is_some()
                    .then(|| padded_dimensions.clone())
                    .ok_or_else(|| self.invalid("quantization padded shape overflows u64"))
            }
        }
    }

    fn validate_dense_values(
        &mut self,
        binding: &PhysicalWeightComponentBinding,
        semantic_dimensions: &[u64],
        logical_element_type: ElementType,
        depth: usize,
    ) -> Result<(), VNextError> {
        let component = self.bind_component(
            binding,
            semantic_dimensions,
            WeightComponentRole::Values,
            depth,
        )?;
        if component.dense_element_type() != Some(logical_element_type) {
            return Err(self.invalid(format!(
                "values component `{}` dtype differs from the logical tensor",
                component.id
            )));
        }
        Ok(())
    }

    fn validate_axis_component(
        &mut self,
        axis_component: &AxisWeightComponent,
        semantic_dimensions: &[u64],
        expected_axis: usize,
        role: WeightComponentRole,
        allow_narrow_integer: bool,
        depth: usize,
    ) -> Result<(), VNextError> {
        if axis_component.axis as usize != expected_axis {
            return Err(self.invalid(format!(
                "axis component `{}` targets axis {}, expected {expected_axis}",
                axis_component.component.component_id, axis_component.axis
            )));
        }
        let axis_shape = [semantic_dimensions[expected_axis]];
        let component = self.bind_component(&axis_component.component, &axis_shape, role, depth)?;
        let integer_type_valid = component.dense_element_type().is_some_and(|element_type| {
            if allow_narrow_integer {
                matches!(
                    element_type,
                    ElementType::U8 | ElementType::U32 | ElementType::I8 | ElementType::I32
                )
            } else {
                matches!(element_type, ElementType::U32 | ElementType::I32)
            }
        });
        if !integer_type_valid {
            return Err(self.invalid(format!(
                "axis component `{}` must use an integer encoding valid for {:?}",
                component.id, role
            )));
        }
        Ok(())
    }

    fn validate_layout(
        &mut self,
        layout: &PhysicalWeightLayout,
        semantic_dimensions: &[u64],
        logical_element_type: ElementType,
        depth: usize,
    ) -> Result<(), VNextError> {
        self.visit_node(depth)?;
        if semantic_dimensions.is_empty()
            || semantic_dimensions.iter().any(|extent| *extent == 0)
            || checked_elements(semantic_dimensions).is_none()
        {
            return Err(self.invalid("logical layout shape is empty, zero, or overflowing"));
        }
        match layout {
            PhysicalWeightLayout::PhysicalComponent(view) => {
                if depth != 1 {
                    return Err(self.invalid("physical component views must be root leaves"));
                }
                let component = self.component(view.component_id())?;
                if matches!(component.encoding, WeightEncoding::DenseAffine { .. })
                    || component.physical_element_type() != logical_element_type
                    || checked_elements(semantic_dimensions)
                        .and_then(|count| count.checked_mul(logical_element_type.size_bytes()))
                        != Some(component.physical_bytes()?)
                {
                    return Err(self.invalid(format!(
                        "physical view of `{}` must preserve its exact byte range, physical dtype, and encoding",
                        component.id
                    )));
                }
                if !self.referenced.insert(component.id.clone()) {
                    return Err(self.invalid(format!(
                        "component `{}` is referenced more than once in the physical layout tree",
                        component.id
                    )));
                }
            }
            PhysicalWeightLayout::Dense { component_id } => {
                let binding =
                    PhysicalWeightComponentBinding::exact_contiguous(component_id.clone());
                self.validate_dense_values(
                    &binding,
                    semantic_dimensions,
                    logical_element_type,
                    depth,
                )?;
            }
            PhysicalWeightLayout::Stored { component } => {
                self.validate_dense_values(
                    component,
                    semantic_dimensions,
                    logical_element_type,
                    depth,
                )?;
            }
            PhysicalWeightLayout::Composite { parts } => {
                if parts.is_empty() {
                    return Err(self.invalid("composite layout has no parts"));
                }
                let rank = semantic_dimensions.len();
                let mut covered_elements = 0_u64;
                for (index, part) in parts.iter().enumerate() {
                    if part.logical_offsets.len() != rank
                        || part.extents.len() != rank
                        || part.extents.iter().any(|extent| *extent == 0)
                        || part
                            .logical_offsets
                            .iter()
                            .zip(&part.extents)
                            .zip(semantic_dimensions)
                            .any(|((offset, extent), logical)| {
                                offset.checked_add(*extent).is_none_or(|end| end > *logical)
                            })
                    {
                        return Err(self.invalid(format!(
                            "composite part {index} has invalid semantic offsets or extents"
                        )));
                    }
                    for previous in &parts[..index] {
                        let overlaps = part
                            .logical_offsets
                            .iter()
                            .zip(&part.extents)
                            .zip(previous.logical_offsets.iter().zip(&previous.extents))
                            .all(|((offset, extent), (other_offset, other_extent))| {
                                offset.checked_add(*extent).is_some_and(|end| {
                                    other_offset.checked_add(*other_extent).is_some_and(
                                        |other_end| *offset < other_end && *other_offset < end,
                                    )
                                })
                            });
                        if overlaps {
                            return Err(self.invalid("composite semantic placements overlap"));
                        }
                    }
                    let part_elements = checked_elements(&part.extents)
                        .ok_or_else(|| self.invalid("composite part size overflows u64"))?;
                    covered_elements = covered_elements
                        .checked_add(part_elements)
                        .ok_or_else(|| self.invalid("composite coverage overflows u64"))?;
                    self.validate_layout(
                        &part.layout,
                        &part.extents,
                        logical_element_type,
                        depth + 1,
                    )?;
                }
                if covered_elements != checked_elements(semantic_dimensions).unwrap() {
                    return Err(self.invalid(
                        "composite semantic placements do not cover the logical tensor exactly",
                    ));
                }
            }
            PhysicalWeightLayout::Quantized {
                packed_values,
                packed_dimensions,
                scales,
                zero_points,
                zero_point_packed_dimensions,
                axis_indices,
                permutation,
                codebook,
                group_axis,
                group_padding,
            } => {
                if !matches!(
                    logical_element_type,
                    ElementType::F16 | ElementType::Bf16 | ElementType::F32
                ) {
                    return Err(
                        self.invalid("quantized logical weight dtype must be floating point")
                    );
                }
                let axis = *group_axis as usize;
                if axis >= semantic_dimensions.len() {
                    return Err(self.invalid("quantization group axis is out of range"));
                }
                let quantization = {
                    let component = self.component(&packed_values.component_id)?;
                    let WeightEncoding::Quantized(spec) = &component.encoding else {
                        return Err(self.invalid(
                            "packed-values component does not carry a quantization spec",
                        ));
                    };
                    spec.clone()
                };
                let group_size = quantization
                    .grouping
                    .resolved_size(semantic_dimensions[axis]);
                if group_size == 0 {
                    return Err(self.invalid(
                        "whole-tensor or two-dimensional block grouping requires its corresponding quantized layout",
                    ));
                }
                let grouped_dimensions =
                    self.grouped_dimensions(semantic_dimensions, group_padding, axis, group_size)?;
                let packed_bytes = checked_elements(&grouped_dimensions)
                    .and_then(|elements| {
                        elements.checked_mul(u64::from(quantization.bits_per_weight))
                    })
                    .and_then(|bits| bits.checked_add(7))
                    .map(|bits| bits / 8)
                    .ok_or_else(|| self.invalid("packed-values size overflows u64"))?;
                if checked_elements(packed_dimensions) != Some(packed_bytes) {
                    return Err(self.invalid(format!(
                        "packed-values semantic shape contains {} storage bytes, expected {packed_bytes}",
                        checked_elements(packed_dimensions)
                            .map_or_else(|| "an overflowing number of".to_owned(), |value| value.to_string())
                    )));
                }
                let packed = self.bind_component(
                    packed_values,
                    packed_dimensions,
                    WeightComponentRole::PackedValues,
                    depth,
                )?;
                if packed.encoding != WeightEncoding::Quantized(quantization.clone()) {
                    return Err(self.invalid(
                        "packed-values encoding changed while validating the quantized tree",
                    ));
                }

                let mut group_shape = grouped_dimensions;
                group_shape[axis] /= group_size;
                let scales_component =
                    self.bind_component(scales, &group_shape, WeightComponentRole::Scales, depth)?;
                if scales_component.dense_element_type() != Some(quantization.scale_type) {
                    return Err(
                        self.invalid("scale component dtype differs from the quantization spec")
                    );
                }
                match (
                    quantization.zero_point_type,
                    zero_points,
                    zero_point_packed_dimensions,
                ) {
                    (Some(expected_type), Some(binding), Some(packed_dimensions)) => {
                        let expected_bytes = checked_elements(&group_shape)
                            .and_then(|elements| {
                                elements.checked_mul(u64::from(quantization.bits_per_weight))
                            })
                            .and_then(|bits| bits.checked_add(7))
                            .map(|bits| bits / 8)
                            .ok_or_else(|| self.invalid("packed zero-point size overflows u64"))?;
                        let component = self.bind_component(
                            binding,
                            packed_dimensions,
                            WeightComponentRole::ZeroPoints,
                            depth,
                        )?;
                        if component.dense_element_type() != Some(expected_type)
                            || component.physical_bytes()? != expected_bytes
                        {
                            return Err(self.invalid(
                                "packed zero-point component differs from its quantization contract",
                            ));
                        }
                    }
                    (Some(expected_type), Some(binding), None) => {
                        let component = self.bind_component(
                            binding,
                            &group_shape,
                            WeightComponentRole::ZeroPoints,
                            depth,
                        )?;
                        if component.dense_element_type() != Some(expected_type) {
                            return Err(self.invalid(
                                "zero-point component dtype differs from the quantization spec",
                            ));
                        }
                    }
                    (None, None, None) => {}
                    _ => {
                        return Err(self.invalid(
                            "zero-point component presence differs from the quantization spec",
                        ));
                    }
                }
                if let Some(axis_indices) = axis_indices {
                    self.validate_axis_component(
                        axis_indices,
                        semantic_dimensions,
                        axis,
                        WeightComponentRole::Indices,
                        true,
                        depth,
                    )?;
                }
                if let Some(permutation) = permutation {
                    self.validate_axis_component(
                        permutation,
                        semantic_dimensions,
                        axis,
                        WeightComponentRole::Permutation,
                        false,
                        depth,
                    )?;
                }
                if let Some(codebook) = codebook {
                    let entries = 1_u64
                        .checked_shl(u32::from(quantization.bits_per_weight))
                        .ok_or_else(|| self.invalid("codebook size overflows u64"))?;
                    let component = self.bind_component(
                        codebook,
                        &[entries],
                        WeightComponentRole::Codebook,
                        depth,
                    )?;
                    if component.dense_element_type() != Some(logical_element_type) {
                        return Err(
                            self.invalid("codebook dtype differs from the logical tensor dtype")
                        );
                    }
                }
            }
            PhysicalWeightLayout::QuantizedBlockGrid {
                packed_values,
                packed_dimensions,
                scales,
                block_axes,
            } => {
                if !matches!(
                    logical_element_type,
                    ElementType::F16 | ElementType::Bf16 | ElementType::F32
                ) {
                    return Err(self.invalid(
                        "block-grid quantized logical weight dtype must be floating point",
                    ));
                }
                let axes = [block_axes[0] as usize, block_axes[1] as usize];
                if axes[0] >= axes[1] || axes[1] >= semantic_dimensions.len() {
                    return Err(self.invalid(
                        "block-grid quantization axes must be distinct, in range, and ascending",
                    ));
                }
                let quantization = {
                    let component = self.component(&packed_values.component_id)?;
                    let WeightEncoding::Quantized(spec) = &component.encoding else {
                        return Err(self.invalid(
                            "block-grid packed-values component does not carry a quantization spec",
                        ));
                    };
                    spec.clone()
                };
                let block_shape = quantization.grouping.block_shape_2d().ok_or_else(|| {
                    self.invalid(
                        "block-grid packed-values quantization spec must carry a two-dimensional block shape",
                    )
                })?;
                if quantization.zero_point_type.is_some() {
                    return Err(self.invalid(
                        "block-grid quantization does not support an implicit zero-point component",
                    ));
                }

                let packed_bytes = checked_elements(semantic_dimensions)
                    .and_then(|elements| {
                        elements.checked_mul(u64::from(quantization.bits_per_weight))
                    })
                    .and_then(|bits| bits.checked_add(7))
                    .map(|bits| bits / 8)
                    .ok_or_else(|| self.invalid("block-grid packed-values size overflows u64"))?;
                if packed_dimensions.is_empty()
                    || checked_elements(packed_dimensions) != Some(packed_bytes)
                {
                    return Err(self.invalid(format!(
                        "block-grid packed-values semantic shape contains {} storage bytes, expected {packed_bytes}",
                        checked_elements(packed_dimensions).map_or_else(
                            || "an invalid or overflowing number of".to_owned(),
                            |value| value.to_string(),
                        )
                    )));
                }
                let packed = self.bind_component(
                    packed_values,
                    packed_dimensions,
                    WeightComponentRole::PackedValues,
                    depth,
                )?;
                if packed.encoding != WeightEncoding::Quantized(quantization.clone()) {
                    return Err(self.invalid(
                        "packed-values encoding changed while validating the block-grid tree",
                    ));
                }

                let mut scale_dimensions = semantic_dimensions.to_vec();
                for (axis, block_size) in axes.into_iter().zip(block_shape) {
                    scale_dimensions[axis] =
                        semantic_dimensions[axis].div_ceil(u64::from(block_size.get()));
                }
                let scales_component = self.bind_component(
                    scales,
                    &scale_dimensions,
                    WeightComponentRole::Scales,
                    depth,
                )?;
                if scales_component.dense_element_type() != Some(quantization.scale_type) {
                    return Err(self.invalid(
                        "block-grid scale component dtype differs from the quantization spec",
                    ));
                }
            }
            PhysicalWeightLayout::QuantizedTensor {
                packed_values,
                packed_dimensions,
                scales,
            } => {
                if !matches!(
                    logical_element_type,
                    ElementType::F16 | ElementType::Bf16 | ElementType::F32
                ) {
                    return Err(self.invalid(
                        "whole-tensor quantized logical weight dtype must be floating point",
                    ));
                }
                let quantization = {
                    let component = self.component(&packed_values.component_id)?;
                    let WeightEncoding::Quantized(spec) = &component.encoding else {
                        return Err(self.invalid(
                            "whole-tensor packed-values component does not carry a quantization spec",
                        ));
                    };
                    spec.clone()
                };
                if quantization.grouping != super::QuantizationGrouping::WholeTensor
                    || quantization.zero_point_type.is_some()
                {
                    return Err(self.invalid(
                        "whole-tensor layout requires WholeTensor grouping and no zero point",
                    ));
                }
                let packed_bytes = checked_elements(semantic_dimensions)
                    .and_then(|elements| {
                        elements.checked_mul(u64::from(quantization.bits_per_weight))
                    })
                    .and_then(|bits| bits.checked_add(7))
                    .map(|bits| bits / 8)
                    .ok_or_else(|| self.invalid("whole-tensor packed-values size overflows u64"))?;
                if packed_dimensions.is_empty()
                    || checked_elements(packed_dimensions) != Some(packed_bytes)
                {
                    return Err(self.invalid(format!(
                        "whole-tensor packed-values semantic shape must contain exactly {packed_bytes} storage bytes"
                    )));
                }
                self.bind_component(
                    packed_values,
                    packed_dimensions,
                    WeightComponentRole::PackedValues,
                    depth,
                )?;
                let scales_component =
                    self.bind_component(scales, &[1], WeightComponentRole::Scales, depth)?;
                if scales_component.dense_element_type() != Some(quantization.scale_type) {
                    return Err(self.invalid(
                        "whole-tensor scale component dtype differs from the quantization spec",
                    ));
                }
            }
            PhysicalWeightLayout::BlockQuantized {
                blocks,
                block_axis,
                block_padding,
            } => {
                if !matches!(
                    logical_element_type,
                    ElementType::F16 | ElementType::Bf16 | ElementType::F32
                ) {
                    return Err(
                        self.invalid("block-quantized logical weight dtype must be floating point")
                    );
                }
                let axis = *block_axis as usize;
                if axis >= semantic_dimensions.len() {
                    return Err(self.invalid("block quantization axis is out of range"));
                }
                let quantization = {
                    let component = self.component(&blocks.component_id)?;
                    let WeightEncoding::BlockQuantized(spec) = &component.encoding else {
                        return Err(self
                            .invalid("block component does not carry a block quantization spec"));
                    };
                    spec.clone()
                };
                let mut block_dimensions = self.grouped_dimensions(
                    semantic_dimensions,
                    block_padding,
                    axis,
                    u64::from(quantization.logical_values_per_block),
                )?;
                block_dimensions[axis] /= u64::from(quantization.logical_values_per_block);
                let component = self.bind_component(
                    blocks,
                    &block_dimensions,
                    WeightComponentRole::PackedValues,
                    depth,
                )?;
                if component.encoding != WeightEncoding::BlockQuantized(quantization) {
                    return Err(
                        self.invalid("block encoding changed while validating the physical layout")
                    );
                }
            }
            PhysicalWeightLayout::RnF16DenseAndFragmentV1 {
                dense_values,
                fragment_values,
                source_format,
            } => {
                if logical_element_type != ElementType::F16
                    || dense_values.component_id == fragment_values.component_id
                    || dense_values.storage != PhysicalStorageLayout::exact_contiguous()
                    || fragment_values.storage != PhysicalStorageLayout::exact_contiguous()
                {
                    return Err(self.invalid("RN-F16 dual projection requires two distinct exact-contiguous components and logical F16"));
                }
                let plan =
                    RnF16FragmentPlanV1::from_dimensions(*source_format, semantic_dimensions)?;
                let dense = self.bind_component(
                    dense_values,
                    semantic_dimensions,
                    WeightComponentRole::Values,
                    depth,
                )?;
                if dense.encoding
                    != (WeightEncoding::Dense {
                        element_type: ElementType::F16,
                    })
                    || dense.physical_bytes()? != plan.dense_bytes()
                {
                    return Err(self.invalid(
                        "RN-F16 dense representation differs from its logical F16 projection",
                    ));
                }
                let fragment = self.bind_component(
                    fragment_values,
                    &plan.packed_dimensions(),
                    WeightComponentRole::PackedValues,
                    depth,
                )?;
                if fragment.encoding != plan.packed_encoding()
                    || fragment.physical_bytes()? != plan.packed_bytes()
                {
                    return Err(self.invalid(
                        "RN-F16 fragment representation differs from its checked ABI/format/span",
                    ));
                }
            }
            PhysicalWeightLayout::Hadamard { values, transform } => {
                if self.hadamard_active {
                    return Err(self.invalid("nested Hadamard transforms are not supported"));
                }
                if semantic_dimensions.len() < 2
                    || !matches!(
                        logical_element_type,
                        ElementType::F16 | ElementType::Bf16 | ElementType::F32
                    )
                    || (matches!(
                        transform.application,
                        HadamardApplication::AfterEmbeddingLookup
                    ) && semantic_dimensions.len() != 2)
                {
                    return Err(self.invalid("Hadamard requires floating-point matrices; embedding lookup requires rank two"));
                }
                let width = *semantic_dimensions.last().unwrap();
                transform
                    .validate(width)
                    .map_err(|error| self.invalid(error.to_string()))?;
                if let HadamardSigns::Explicit(signs) = &transform.signs {
                    self.bind_transform_signs(signs, width, depth)?;
                }
                self.hadamard_active = true;
                let result = self.validate_layout(
                    values,
                    semantic_dimensions,
                    logical_element_type,
                    depth + 1,
                );
                self.hadamard_active = false;
                result?;
            }
            PhysicalWeightLayout::AxisReshapePermutation {
                values,
                axis,
                logical_offset,
                extent,
                reshape,
                stored_axis_order,
            } => {
                let axis = *axis as usize;
                let end = logical_offset.checked_add(*extent);
                let reshape_rank = reshape.len();
                let order_is_permutation = stored_axis_order.len() == reshape_rank
                    && stored_axis_order
                        .iter()
                        .all(|axis| (*axis as usize) < reshape_rank)
                    && stored_axis_order
                        .iter()
                        .copied()
                        .collect::<BTreeSet<_>>()
                        .len()
                        == reshape_rank;
                let order_is_identity = stored_axis_order
                    .iter()
                    .filter(|stored| reshape[**stored as usize] > 1)
                    .copied()
                    .eq(reshape
                        .iter()
                        .enumerate()
                        .filter_map(|(axis, extent)| (*extent > 1).then_some(axis as u32)));
                if axis >= semantic_dimensions.len()
                    || *extent == 0
                    || end.is_none_or(|end| end > semantic_dimensions[axis])
                    || reshape_rank < 2
                    || reshape.iter().any(|dimension| *dimension == 0)
                    || checked_elements(reshape) != Some(*extent)
                    || !order_is_permutation
                    || order_is_identity
                {
                    return Err(self.invalid(
                        "axis reshape permutation has invalid range, shape, or stored axis order",
                    ));
                }
                self.validate_layout(values, semantic_dimensions, logical_element_type, depth + 1)?;
            }
            PhysicalWeightLayout::Indexed {
                indices,
                values,
                source_axis_extent,
            } => {
                let axis = indices.axis as usize;
                if axis >= semantic_dimensions.len() || *source_axis_extent == 0 {
                    return Err(self.invalid("indexed layout axis or source extent is invalid"));
                }
                self.validate_axis_component(
                    indices,
                    semantic_dimensions,
                    axis,
                    WeightComponentRole::Indices,
                    true,
                    depth,
                )?;
                let mut source_dimensions = semantic_dimensions.to_vec();
                source_dimensions[axis] = *source_axis_extent;
                checked_elements(&source_dimensions)
                    .ok_or_else(|| self.invalid("indexed source semantic shape overflows u64"))?;
                self.validate_layout(values, &source_dimensions, logical_element_type, depth + 1)?;
            }
            PhysicalWeightLayout::ExpertStack {
                experts,
                expert_axis,
            } => {
                let axis = *expert_axis as usize;
                if axis >= semantic_dimensions.len() {
                    return Err(self.invalid("expert stack axis is out of range"));
                }
                let expected_count = usize::try_from(semantic_dimensions[axis]).map_err(|_| {
                    self.invalid("expert stack count does not fit the platform usize")
                })?;
                if experts.is_empty() || experts.len() != expected_count {
                    return Err(self
                        .invalid("expert stack child count differs from its logical expert axis"));
                }
                let mut expert_dimensions = semantic_dimensions.to_vec();
                expert_dimensions.remove(axis);
                if expert_dimensions.is_empty() {
                    return Err(self.invalid(
                        "expert stack children must retain at least one tensor dimension",
                    ));
                }
                for expert in experts {
                    self.validate_layout(
                        expert,
                        &expert_dimensions,
                        logical_element_type,
                        depth + 1,
                    )?;
                }
            }
        }
        Ok(())
    }
}

fn is_axis_permutation(axis_order: &[u32], rank: usize) -> bool {
    axis_order.len() == rank
        && axis_order.iter().all(|axis| (*axis as usize) < rank)
        && axis_order.iter().copied().collect::<BTreeSet<_>>().len() == rank
}

fn checked_round_up(extent: u64, multiple: u64) -> Option<u64> {
    if extent == 0 || multiple == 0 {
        return None;
    }
    extent
        .checked_add(multiple.checked_sub(1)?)
        .map(|rounded| rounded / multiple * multiple)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgramTensorSpec {
    pub dimensions: Vec<u64>,
    pub element_type: ElementType,
    pub layout: ResolvedTensorLayout,
}

impl ProgramTensorSpec {
    pub fn validate(&self, field: &str) -> Result<(), VNextError> {
        super::ResolvedTensorSpec::new(
            self.dimensions.clone(),
            self.element_type,
            self.layout.clone(),
        )
        .map(|_| ())
        .map_err(|error| VNextError::InvalidExecutionPlan {
            reason: format!("{field} is invalid: {error}"),
        })
    }

    pub fn byte_len(&self) -> Result<u64, VNextError> {
        checked_elements(&self.dimensions)
            .and_then(|elements| elements.checked_mul(self.element_type.size_bytes()))
            .ok_or_else(|| VNextError::InvalidExecutionPlan {
                reason: "program tensor byte size overflows u64".to_owned(),
            })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightReference {
    pub weight_id: WeightId,
    pub value_id: ProgramValueId,
    pub tensor: ProgramTensorSpec,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct StateSpec {
    pub id: StateId,
    pub value_id: ProgramValueId,
    /// Logical tensor view consumed by one operation. It does not select a
    /// physical allocator, addressability profile, or backing pool.
    pub tensor: ProgramTensorSpec,
    pub lifetime: StateLifetime,
    pub capacity_demand: StateCapacityDemand,
    /// Initial contents required when a new logical state scope acquires
    /// physical backing. This is semantic model state, not an allocator hint.
    pub initialization: StateInitialization,
    /// Explicit semantic continuation contract. A capacity formula never grants
    /// checkpoint eligibility, and an undeclared contract stays unsupported.
    #[serde(skip_serializing_if = "StateCheckpointCapability::is_unsupported")]
    pub checkpoint: StateCheckpointCapability,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StateSpecWire {
    id: StateId,
    value_id: ProgramValueId,
    tensor: ProgramTensorSpec,
    lifetime: StateLifetime,
    capacity_demand: StateCapacityDemand,
    initialization: StateInitialization,
    #[serde(default)]
    checkpoint: StateCheckpointCapability,
}

impl<'de> Deserialize<'de> for StateSpec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = StateSpecWire::deserialize(deserializer)?;
        wire.tensor
            .validate("state_spec.tensor")
            .and_then(|()| wire.capacity_demand.validate(wire.tensor.byte_len()?))
            .and_then(|()| wire.checkpoint.validate_lifetime(wire.lifetime))
            .map_err(serde::de::Error::custom)?;
        Ok(Self {
            id: wire.id,
            value_id: wire.value_id,
            tensor: wire.tensor,
            lifetime: wire.lifetime,
            capacity_demand: wire.capacity_demand,
            initialization: wire.initialization,
            checkpoint: wire.checkpoint,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StateLifetime {
    Request,
    Sequence,
    Step,
}

/// Backend-neutral capacity formula for semantic state. This deliberately says
/// nothing about pages, blocks, allocator kind, or provider-visible regions.
/// Concrete physical storage is selected only while building an execution
/// plan from provider requirements, runtime offers, and typed policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StateCapacityDemand {
    FixedPerScope,
    TokenScaled {
        bytes_per_token: u64,
        maximum_tokens: u64,
    },
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum StateCapacityDemandWire {
    FixedPerScope,
    TokenScaled {
        bytes_per_token: u64,
        maximum_tokens: u64,
    },
}

impl<'de> Deserialize<'de> for StateCapacityDemand {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let demand = match StateCapacityDemandWire::deserialize(deserializer)? {
            StateCapacityDemandWire::FixedPerScope => Self::FixedPerScope,
            StateCapacityDemandWire::TokenScaled {
                bytes_per_token,
                maximum_tokens,
            } => Self::TokenScaled {
                bytes_per_token,
                maximum_tokens,
            },
        };
        demand.validate(1).map_err(serde::de::Error::custom)?;
        Ok(demand)
    }
}

impl StateCapacityDemand {
    pub fn validate(self, tensor_minimum_bytes: u64) -> Result<(), VNextError> {
        let valid = match self {
            Self::FixedPerScope => tensor_minimum_bytes > 0,
            Self::TokenScaled {
                bytes_per_token,
                maximum_tokens,
            } => {
                bytes_per_token >= tensor_minimum_bytes
                    && maximum_tokens > 0
                    && bytes_per_token.checked_mul(maximum_tokens).is_some()
            }
        };
        if !valid {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "state resource demand is zero, smaller than its tensor, or overflows u64"
                    .to_owned(),
            });
        }
        Ok(())
    }

    pub fn minimum_bytes(self, tensor_minimum_bytes: u64) -> Result<u64, VNextError> {
        self.validate(tensor_minimum_bytes)?;
        Ok(match self {
            Self::FixedPerScope => tensor_minimum_bytes,
            Self::TokenScaled {
                bytes_per_token, ..
            } => bytes_per_token,
        })
    }

    pub fn theoretical_bytes(self, tensor_minimum_bytes: u64) -> Result<u64, VNextError> {
        self.validate(tensor_minimum_bytes)?;
        match self {
            Self::FixedPerScope => Ok(tensor_minimum_bytes),
            Self::TokenScaled {
                bytes_per_token,
                maximum_tokens,
            } => bytes_per_token.checked_mul(maximum_tokens).ok_or_else(|| {
                VNextError::InvalidExecutionPlan {
                    reason: "token-scaled state demand overflows u64".to_owned(),
                }
            }),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgramNodeWorkSpec {
    Fixed,
    Tokens { value_id: ProgramValueId, axis: u32 },
}

impl ProgramNodeWorkSpec {
    pub fn tokens(value_id: ProgramValueId, axis: u32) -> Self {
        Self::Tokens { value_id, axis }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgramNode {
    pub id: NodeId,
    pub operation_id: OperationId,
    pub required_version: ContractVersion,
    pub work: ProgramNodeWorkSpec,
    pub inputs: Vec<ProgramValueId>,
    pub outputs: Vec<ProgramValueId>,
    pub attributes: BTreeMap<AttributeId, SemanticValue>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgramBlock {
    pub id: String,
    pub nodes: Vec<ProgramNode>,
}

/// Backend-free semantic program for a model family.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelProgram {
    family_id: ModelFamilyId,
    inputs: Vec<ProgramValueId>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    input_tensor_specs: BTreeMap<ProgramValueId, ProgramTensorSpec>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    node_dimensions: BTreeMap<NodeId, BTreeMap<String, u64>>,
    blocks: Vec<ProgramBlock>,
    states: Vec<StateSpec>,
    weights: Vec<WeightReference>,
    outputs: Vec<ProgramValueId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    checkpoint_inputs: Option<ProgramCheckpointInputs>,
    /// Derived from the validated immutable program; never part of its wire
    /// representation or fingerprint. Clones share the lookup metadata.
    #[serde(skip)]
    index: Arc<program_index::ProgramIndex>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelProgramWire {
    family_id: ModelFamilyId,
    inputs: Vec<ProgramValueId>,
    #[serde(default)]
    input_tensor_specs: BTreeMap<ProgramValueId, ProgramTensorSpec>,
    #[serde(default)]
    node_dimensions: BTreeMap<NodeId, BTreeMap<String, u64>>,
    blocks: Vec<ProgramBlock>,
    states: Vec<StateSpec>,
    weights: Vec<WeightReference>,
    outputs: Vec<ProgramValueId>,
    #[serde(default)]
    checkpoint_inputs: Option<ProgramCheckpointInputs>,
}

impl<'de> Deserialize<'de> for ModelProgram {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = ModelProgramWire::deserialize(deserializer)?;
        let program = Self::new(
            wire.family_id,
            wire.inputs,
            wire.blocks,
            wire.states,
            wire.weights,
            wire.outputs,
        )
        .and_then(|program| program.with_input_tensor_specs(wire.input_tensor_specs))
        .and_then(|program| program.with_node_dimensions(wire.node_dimensions))
        .map_err(serde::de::Error::custom)?;
        match wire.checkpoint_inputs {
            Some(inputs) => program
                .with_checkpoint_inputs(inputs)
                .map_err(serde::de::Error::custom),
            None => Ok(program),
        }
    }
}

impl ModelProgram {
    pub fn new(
        family_id: ModelFamilyId,
        inputs: Vec<ProgramValueId>,
        blocks: Vec<ProgramBlock>,
        mut states: Vec<StateSpec>,
        mut weights: Vec<WeightReference>,
        outputs: Vec<ProgramValueId>,
    ) -> Result<Self, VNextError> {
        if blocks.is_empty() {
            return Err(VNextError::InvalidModelConfig {
                family_id: family_id.to_string(),
                field: "program.blocks".to_owned(),
                reason: "at least one block is required".to_owned(),
            });
        }
        let mut known_values = BTreeSet::new();
        if inputs.is_empty()
            || inputs
                .iter()
                .any(|input| !known_values.insert(input.clone()))
        {
            return Err(VNextError::InvalidModelConfig {
                family_id: family_id.to_string(),
                field: "program.inputs".to_owned(),
                reason: "input identities must be non-empty and unique".to_owned(),
            });
        }
        let mut block_ids = BTreeSet::new();
        let mut node_ids = BTreeSet::new();
        for state in &states {
            state.checkpoint.validate_lifetime(state.lifetime)?;
            let tensor_valid = state
                .tensor
                .validate(&format!("program.states.{}.tensor", state.id))
                .and_then(|()| state.capacity_demand.validate(state.tensor.byte_len()?));
            if tensor_valid.is_err() || !known_values.insert(state.value_id.clone()) {
                return Err(VNextError::InvalidModelConfig {
                    family_id: family_id.to_string(),
                    field: "program.states.value_id".to_owned(),
                    reason: format!("duplicate value `{}`", state.value_id),
                });
            }
        }
        let mut weight_ids = BTreeSet::new();
        for weight in &weights {
            if !weight_ids.insert(weight.weight_id.clone())
                || !known_values.insert(weight.value_id.clone())
            {
                return Err(VNextError::InvalidModelConfig {
                    family_id: family_id.to_string(),
                    field: "program.weights".to_owned(),
                    reason: format!(
                        "duplicate weight `{}` or value `{}`",
                        weight.weight_id, weight.value_id
                    ),
                });
            }
            weight
                .tensor
                .validate(&format!("program.weights.{}.tensor", weight.weight_id))?;
        }
        for block in &blocks {
            if block.id.is_empty() || block.nodes.is_empty() || !block_ids.insert(block.id.clone())
            {
                return Err(VNextError::InvalidModelConfig {
                    family_id: family_id.to_string(),
                    field: "program.blocks.id".to_owned(),
                    reason: "block identities must be non-empty and unique".to_owned(),
                });
            }
            for node in &block.nodes {
                if node.required_version.major == 0 || node.outputs.is_empty() {
                    return Err(VNextError::InvalidModelConfig {
                        family_id: family_id.to_string(),
                        field: "program.nodes.contract".to_owned(),
                        reason: format!("node `{}` has an invalid version or no outputs", node.id),
                    });
                }
                for value in node.attributes.values() {
                    value.validate(&format!("program node `{}` attributes", node.id))?;
                }
                if !node_ids.insert(node.id.clone()) {
                    return Err(VNextError::InvalidModelConfig {
                        family_id: family_id.to_string(),
                        field: "program.nodes.id".to_owned(),
                        reason: format!("duplicate node `{}`", node.id),
                    });
                }
                if let ProgramNodeWorkSpec::Tokens { value_id, .. } = &node.work {
                    let source_count = node
                        .inputs
                        .iter()
                        .chain(&node.outputs)
                        .filter(|candidate| *candidate == value_id)
                        .count();
                    let is_state_or_weight = states.iter().any(|state| state.value_id == *value_id)
                        || weights.iter().any(|weight| weight.value_id == *value_id);
                    if source_count != 1 || is_state_or_weight {
                        return Err(VNextError::InvalidModelConfig {
                            family_id: family_id.to_string(),
                            field: "program.nodes.work".to_owned(),
                            reason: format!(
                                "node `{}` token work source must identify one activation binding",
                                node.id
                            ),
                        });
                    }
                }
                if node
                    .inputs
                    .iter()
                    .any(|input| !known_values.contains(input))
                {
                    return Err(VNextError::InvalidModelConfig {
                        family_id: family_id.to_string(),
                        field: "program.nodes.inputs".to_owned(),
                        reason: format!("node `{}` references an unknown input", node.id),
                    });
                }
                for output in &node.outputs {
                    if !known_values.insert(output.clone()) {
                        return Err(VNextError::InvalidModelConfig {
                            family_id: family_id.to_string(),
                            field: "program.nodes.outputs".to_owned(),
                            reason: format!("value `{output}` has multiple producers"),
                        });
                    }
                }
            }
        }
        let mut state_ids = BTreeSet::new();
        if states
            .iter()
            .any(|state| !state_ids.insert(state.id.clone()))
        {
            return Err(VNextError::InvalidModelConfig {
                family_id: family_id.to_string(),
                field: "program.states.id".to_owned(),
                reason: "state identities must be unique".to_owned(),
            });
        }
        let mut output_ids = BTreeSet::new();
        if outputs.is_empty()
            || outputs
                .iter()
                .any(|output| !known_values.contains(output) || !output_ids.insert(output.clone()))
        {
            return Err(VNextError::InvalidModelConfig {
                family_id: family_id.to_string(),
                field: "program.outputs".to_owned(),
                reason: "program outputs must be non-empty, known, and unique".to_owned(),
            });
        }
        states.sort_by(|left, right| left.id.cmp(&right.id));
        weights.sort_by(|left, right| left.weight_id.cmp(&right.weight_id));
        let index = Arc::new(program_index::ProgramIndex::new(&blocks, &states, &weights));
        Ok(Self {
            family_id,
            inputs,
            input_tensor_specs: BTreeMap::new(),
            node_dimensions: BTreeMap::new(),
            blocks,
            states,
            weights,
            outputs,
            checkpoint_inputs: None,
            index,
        })
    }

    /// Binds selected inputs to exact model-declared tensor shapes. Unbound
    /// inputs retain the existing caller-selected compilation behavior.
    pub fn with_input_tensor_specs(
        mut self,
        specs: BTreeMap<ProgramValueId, ProgramTensorSpec>,
    ) -> Result<Self, VNextError> {
        for (value, spec) in &specs {
            if !self.inputs.contains(value) {
                return Err(VNextError::InvalidModelConfig {
                    family_id: self.family_id.to_string(),
                    field: "program.input_tensor_specs".to_owned(),
                    reason: format!("tensor constraint `{value}` is not a program input"),
                });
            }
            spec.validate(&format!("program input constraint `{value}`"))?;
        }
        self.input_tensor_specs = specs;
        Ok(self)
    }

    pub fn input_tensor_specs(&self) -> &BTreeMap<ProgramValueId, ProgramTensorSpec> {
        &self.input_tensor_specs
    }

    /// Bind operation-local tensor dimension symbols that the family knows
    /// independently of the batch capacity (e.g. a residual stream width).
    pub fn with_node_dimensions(
        mut self,
        dimensions: BTreeMap<NodeId, BTreeMap<String, u64>>,
    ) -> Result<Self, VNextError> {
        for (node, symbols) in &dimensions {
            if self.node(node).is_none()
                || symbols.is_empty()
                || symbols
                    .iter()
                    .any(|(name, extent)| name.is_empty() || *extent == 0)
            {
                return Err(VNextError::InvalidModelConfig {
                    family_id: self.family_id.to_string(),
                    field: "program.node_dimensions".into(),
                    reason: format!("invalid dimension binding for node `{node}`"),
                });
            }
        }
        self.node_dimensions = dimensions;
        Ok(self)
    }

    pub fn node_dimensions(&self, node: &NodeId) -> Option<&BTreeMap<String, u64>> {
        self.node_dimensions.get(node)
    }

    pub fn with_checkpoint_inputs(
        mut self,
        inputs: ProgramCheckpointInputs,
    ) -> Result<Self, VNextError> {
        if !inputs.covers(&self.inputs) {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "checkpoint input declaration must cover exactly every program input"
                    .to_owned(),
            });
        }
        self.checkpoint_inputs = Some(inputs);
        Ok(self)
    }

    pub fn checkpoint_inputs(&self) -> Option<&ProgramCheckpointInputs> {
        self.checkpoint_inputs.as_ref()
    }

    pub fn family_id(&self) -> &ModelFamilyId {
        &self.family_id
    }

    pub fn inputs(&self) -> &[ProgramValueId] {
        &self.inputs
    }

    pub fn blocks(&self) -> &[ProgramBlock] {
        &self.blocks
    }

    pub fn states(&self) -> &[StateSpec] {
        &self.states
    }

    pub fn weights(&self) -> &[WeightReference] {
        &self.weights
    }

    pub fn outputs(&self) -> &[ProgramValueId] {
        &self.outputs
    }

    pub fn fingerprint(&self) -> Result<String, VNextError> {
        let bytes = serde_json::to_vec(self).map_err(|error| VNextError::Serialization {
            context: "serialize model program",
            message: error.to_string(),
        })?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }
}

impl WeightSchema {
    pub fn validate_program_references(
        &self,
        family_id: &ModelFamilyId,
        program: &ModelProgram,
    ) -> Result<(), VNextError> {
        if program.family_id() != family_id {
            return Err(VNextError::InvalidModelConfig {
                family_id: family_id.to_string(),
                field: "program.family_id".to_owned(),
                reason: "program family does not match the weight schema owner".to_owned(),
            });
        }
        let schema_weights = self
            .tensors
            .iter()
            .map(|tensor| (&tensor.id, tensor.required))
            .collect::<BTreeMap<_, _>>();
        let referenced_weights = program
            .weights()
            .iter()
            .map(|reference| &reference.weight_id)
            .collect::<BTreeSet<_>>();
        if let Some(weight_id) = referenced_weights
            .iter()
            .find(|weight_id| !schema_weights.contains_key(**weight_id))
        {
            return Err(VNextError::InvalidModelConfig {
                family_id: family_id.to_string(),
                field: "program.weights".to_owned(),
                reason: format!("program references unknown weight `{weight_id}`"),
            });
        }
        if let Some(weight_id) = schema_weights.iter().find_map(|(weight_id, required)| {
            (*required && !referenced_weights.contains(weight_id)).then_some(*weight_id)
        }) {
            return Err(VNextError::InvalidModelConfig {
                family_id: family_id.to_string(),
                field: "program.weights".to_owned(),
                reason: format!("program does not reference required weight `{weight_id}`"),
            });
        }
        for reference in program.weights() {
            let tensor = self.tensor(&reference.weight_id).ok_or_else(|| {
                VNextError::InvalidModelConfig {
                    family_id: family_id.to_string(),
                    field: "program.weights".to_owned(),
                    reason: format!(
                        "program references unknown weight `{}`",
                        reference.weight_id
                    ),
                }
            })?;
            if reference.tensor.dimensions != tensor.dimensions
                || reference.tensor.element_type != tensor.logical_element_type
            {
                return Err(VNextError::InvalidModelConfig {
                    family_id: family_id.to_string(),
                    field: format!("program.weights.{}.tensor", reference.weight_id),
                    reason: "program value shape or dtype differs from the logical weight schema"
                        .to_owned(),
                });
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemplateMetadata {
    pub template: String,
    pub source_file: String,
    pub sha256: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecialTokenRole {
    Bos,
    Eos,
    Pad,
    Stop,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct SpecialTokenCollision {
    first: SpecialTokenRole,
    second: SpecialTokenRole,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SpecialTokenCollisionWire {
    first: SpecialTokenRole,
    second: SpecialTokenRole,
}

impl<'de> Deserialize<'de> for SpecialTokenCollision {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = SpecialTokenCollisionWire::deserialize(deserializer)?;
        Self::new(wire.first, wire.second).map_err(serde::de::Error::custom)
    }
}

impl SpecialTokenCollision {
    pub fn new(first: SpecialTokenRole, second: SpecialTokenRole) -> Result<Self, VNextError> {
        if first == second {
            return Err(VNextError::InvalidExecutionPlan {
                reason: "a special-token collision must name two different roles".to_owned(),
            });
        }
        let (first, second) = if first < second {
            (first, second)
        } else {
            (second, first)
        };
        Ok(Self { first, second })
    }

    pub const fn first(&self) -> SpecialTokenRole {
        self.first
    }

    pub const fn second(&self) -> SpecialTokenRole {
        self.second
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SpecialTokenCollisionPolicy {
    allowed: BTreeSet<SpecialTokenCollision>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SpecialTokenCollisionPolicyWire {
    allowed: BTreeSet<SpecialTokenCollision>,
}

impl<'de> Deserialize<'de> for SpecialTokenCollisionPolicy {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = SpecialTokenCollisionPolicyWire::deserialize(deserializer)?;
        Ok(Self::new(wire.allowed))
    }
}

impl SpecialTokenCollisionPolicy {
    pub fn new(allowed: BTreeSet<SpecialTokenCollision>) -> Self {
        Self { allowed }
    }

    pub fn require_distinct() -> Self {
        Self {
            allowed: BTreeSet::new(),
        }
    }

    pub fn allows(&self, left: SpecialTokenRole, right: SpecialTokenRole) -> bool {
        SpecialTokenCollision::new(left, right)
            .is_ok_and(|collision| self.allowed.contains(&collision))
    }

    pub fn allowed(&self) -> &BTreeSet<SpecialTokenCollision> {
        &self.allowed
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecialTokenMetadata {
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: BTreeSet<u32>,
    pub pad_token_id: Option<u32>,
    pub collision_policy: SpecialTokenCollisionPolicy,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLanguageMetadata {
    pub template: TemplateMetadata,
    pub special_tokens: SpecialTokenMetadata,
}

/// Product semantics of a prepared component, separate from its tensor program.
/// Tensor components use the program's input/output identities and numerical
/// contracts; they do not manufacture a chat template or end-of-sequence token.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelSemanticMetadata {
    CausalLanguage(CausalLanguageMetadata),
    TensorComponent,
}

// Serde's internally tagged unit variant ignores leftover map fields. Decode
// it as an empty struct instead so tensor metadata cannot silently discard
// language fields or caller-supplied semantic overrides.
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum ModelSemanticMetadataWire {
    CausalLanguage(CausalLanguageMetadata),
    TensorComponent {},
}

impl<'de> Deserialize<'de> for ModelSemanticMetadata {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Ok(
            match ModelSemanticMetadataWire::deserialize(deserializer)? {
                ModelSemanticMetadataWire::CausalLanguage(metadata) => {
                    Self::CausalLanguage(metadata)
                }
                ModelSemanticMetadataWire::TensorComponent {} => Self::TensorComponent,
            },
        )
    }
}

impl ModelSemanticMetadata {
    /// The tensor profile owns storage and arithmetic contracts; this semantic
    /// layer adds language-only requirements. Definition and preparation both
    /// apply it, so neither profile selection nor wire replay can bypass it.
    fn validate_numerical_profile(
        &self,
        profile: &NumericalExecutionProfile,
    ) -> Result<(), VNextError> {
        profile.validate()?;
        if matches!(self, Self::CausalLanguage(_)) && profile.activation_type().is_err() {
            return Err(VNextError::InvalidModelConfig {
                family_id: profile.family_id.to_string(),
                field: "numerical_profile".into(),
                reason: "causal language primary activation must be floating-point".into(),
            });
        }
        Ok(())
    }

    /// A language-only adapter must explicitly reject tensor components before
    /// opening tokenizer, sampling, or token execution resources.
    pub fn causal_language(&self) -> Result<&CausalLanguageMetadata, VNextError> {
        match self {
            Self::CausalLanguage(metadata) => Ok(metadata),
            Self::TensorComponent => Err(VNextError::InvalidExecutionPlan {
                reason: "tensor component cannot enter a causal language execution path".to_owned(),
            }),
        }
    }
}

impl From<CausalLanguageMetadata> for ModelSemanticMetadata {
    fn from(metadata: CausalLanguageMetadata) -> Self {
        Self::CausalLanguage(metadata)
    }
}

/// Compile-time model family provider with a typed, validated configuration.
pub trait ModelFamilyProvider: Send + Sync + 'static {
    type Config: Clone + Send + Sync + Serialize + DeserializeOwned + 'static;

    fn family_id(&self) -> &ModelFamilyId;

    fn external_metadata_ids(&self) -> BTreeSet<ExternalModelMetadataId>;

    fn validate_config_identity(
        &self,
        raw: &serde_json::Value,
        config: &Self::Config,
    ) -> Result<(), VNextError>;

    /// Returns the exact external metadata identity represented by `config`.
    /// Every provider must make this selection explicit; core never assumes a
    /// singleton catalog row is the intended typed identity.
    fn validated_external_metadata_id(
        &self,
        raw: &serde_json::Value,
        config: &Self::Config,
    ) -> Result<ExternalModelMetadataId, VNextError>;

    fn parse_config(&self, raw: &serde_json::Value) -> Result<Self::Config, VNextError>;

    /// Declares checkpoint presence explicitly. Core only permits `None` for
    /// tensor components whose prepared program has no weight references.
    fn weights(&self, config: &Self::Config) -> Result<ModelWeights, VNextError>;

    fn numerical_profiles(
        &self,
        config: &Self::Config,
    ) -> Result<FamilyNumericalProfiles, VNextError>;

    /// Called only for stored weights. Specialization may change logical
    /// decoding dtype, never presence, physical components, layouts,
    /// dimensions or tensor identities.
    fn specialize_weight_schema(
        &self,
        _config: &Self::Config,
        source: &WeightSchema,
        _profile: &NumericalExecutionProfile,
    ) -> Result<WeightSchema, VNextError> {
        Ok(source.clone())
    }

    fn semantic_program(
        &self,
        config: &Self::Config,
        profile: &NumericalExecutionProfile,
    ) -> Result<ModelProgram, VNextError>;

    fn semantic_metadata(&self, config: &Self::Config)
        -> Result<ModelSemanticMetadata, VNextError>;
}

/// Trusted source/semantic definition with no executable program. The typed
/// configuration is retained privately so preparation does not parse or
/// serialize it a second time, and cannot accept caller-constructed typed data.
#[derive(Clone)]
pub struct ModelFamilyDefinition {
    parts: ModelFamilyDefinitionParts,
    provider_authority: Arc<()>,
    preparation: Arc<dyn DefinedFamilyPreparation>,
}

/// The generic implementation retains its configuration's concrete Rust type.
/// Only the preparation operation crosses the heterogeneous catalog boundary.
trait DefinedFamilyPreparation: Send + Sync {
    fn prepare(
        &self,
        definition: &ModelFamilyDefinition,
        profile: &NumericalExecutionProfile,
    ) -> Result<PreparedModelFamily, VNextError>;
}

struct TypedDefinedFamily<P: ModelFamilyProvider> {
    provider: Arc<P>,
    config: P::Config,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct ModelFamilyDefinitionParts {
    family_id: ModelFamilyId,
    external_metadata_id: ExternalModelMetadataId,
    canonical_config: serde_json::Value,
    weights: ModelWeights,
    metadata: ModelSemanticMetadata,
    numerical_profiles: FamilyNumericalProfiles,
}

impl std::fmt::Debug for ModelFamilyDefinition {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ModelFamilyDefinition")
            .field("parts", &self.parts)
            .finish_non_exhaustive()
    }
}

impl ModelFamilyDefinition {
    pub fn family_id(&self) -> &ModelFamilyId {
        &self.parts.family_id
    }
    pub fn external_metadata_id(&self) -> &ExternalModelMetadataId {
        &self.parts.external_metadata_id
    }
    pub fn canonical_config(&self) -> &serde_json::Value {
        &self.parts.canonical_config
    }
    pub fn weights(&self) -> &ModelWeights {
        &self.parts.weights
    }
    pub fn stored_weight_schema(&self) -> Result<&WeightSchema, VNextError> {
        self.parts.weights.stored_schema()
    }
    pub fn metadata(&self) -> &ModelSemanticMetadata {
        &self.parts.metadata
    }
    pub fn numerical_profiles(&self) -> &FamilyNumericalProfiles {
        &self.parts.numerical_profiles
    }

    pub fn fingerprint(&self) -> Result<String, VNextError> {
        let bytes = serde_json::to_vec(&self.parts).map_err(|error| VNextError::Serialization {
            context: "serialize model family definition",
            message: error.to_string(),
        })?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }
}

/// Maximum raw JSON bytes accepted before decoding a prepared family package.
pub const MAX_PREPARED_MODEL_FAMILY_WIRE_BYTES: usize = 16 * 1024 * 1024;
pub const PREPARED_MODEL_FAMILY_WIRE_VERSION: u32 = 4;

type FamilyDigest = sha2::digest::Output<Sha256>;

#[derive(Debug, Clone, Serialize)]
pub struct PreparedModelFamily {
    wire_version: u32,
    family_id: ModelFamilyId,
    external_metadata_id: ExternalModelMetadataId,
    canonical_config: serde_json::Value,
    config_fingerprint: Box<str>,
    numerical_profile: NumericalExecutionProfile,
    weights: ModelWeights,
    program: ModelProgram,
    metadata: ModelSemanticMetadata,
    // Only exact clones share this immutable family's digest. Untrusted wire
    // packages must rebuild the family through the provider with a fresh cell.
    #[serde(skip)]
    fingerprint: Arc<Mutex<Option<FamilyDigest>>>,
}

impl PartialEq for PreparedModelFamily {
    fn eq(&self, other: &Self) -> bool {
        self.wire_version == other.wire_version
            && self.family_id == other.family_id
            && self.external_metadata_id == other.external_metadata_id
            && self.canonical_config == other.canonical_config
            && self.config_fingerprint == other.config_fingerprint
            && self.numerical_profile == other.numerical_profile
            && self.weights == other.weights
            && self.program == other.program
            && self.metadata == other.metadata
    }
}

impl Eq for PreparedModelFamily {}

// A failed serialization leaves the cell empty. A concurrent clone can retry
// without racing another full serialization or retaining an error payload.
fn prepared_family_digest(
    cache: &Mutex<Option<FamilyDigest>>,
    serialize: impl FnOnce() -> serde_json::Result<Vec<u8>>,
) -> Result<FamilyDigest, VNextError> {
    let mut cached = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(digest) = *cached {
        return Ok(digest);
    }
    let bytes = serialize().map_err(|error| VNextError::Serialization {
        context: "serialize prepared model family",
        message: error.to_string(),
    })?;
    let digest = Sha256::digest(bytes);
    *cached = Some(digest);
    Ok(digest)
}

/// Serialized prepared packages are evidence, not trusted runtime objects.
/// Rehydration must resolve the typed provider again and reproduce every field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UnvalidatedPreparedModelFamily {
    wire_version: u32,
    family_id: ModelFamilyId,
    external_metadata_id: ExternalModelMetadataId,
    canonical_config: serde_json::Value,
    config_fingerprint: String,
    numerical_profile: NumericalExecutionProfile,
    weights: ModelWeights,
    program: ModelProgram,
    metadata: ModelSemanticMetadata,
}

/// Crate-private serde shape used by both the top-level decoder and nested
/// resolved-plan wire. Public code can only obtain the explicit unvalidated
/// package through a byte-bounded decoder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct PreparedModelFamilyWire {
    wire_version: u32,
    family_id: ModelFamilyId,
    external_metadata_id: ExternalModelMetadataId,
    canonical_config: serde_json::Value,
    config_fingerprint: String,
    numerical_profile: NumericalExecutionProfile,
    weights: ModelWeights,
    program: ModelProgram,
    metadata: ModelSemanticMetadata,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PreparedModelFamilyWireFields {
    wire_version: u32,
    family_id: ModelFamilyId,
    external_metadata_id: ExternalModelMetadataId,
    canonical_config: serde_json::Value,
    config_fingerprint: String,
    numerical_profile: NumericalExecutionProfile,
    weights: ModelWeights,
    program: ModelProgram,
    metadata: ModelSemanticMetadata,
}

impl<'de> Deserialize<'de> for PreparedModelFamilyWire {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = serde_json::Value::deserialize(deserializer)?;
        let fields =
            PreparedModelFamilyWireFields::deserialize(&raw).map_err(serde::de::Error::custom)?;
        let canonical = serde_json::to_value(&fields).map_err(serde::de::Error::custom)?;
        if canonical != raw {
            return Err(serde::de::Error::custom(
                "prepared model family wire contains unknown or non-canonical nested fields",
            ));
        }
        if fields.wire_version != PREPARED_MODEL_FAMILY_WIRE_VERSION {
            return Err(serde::de::Error::custom(
                "incompatible prepared-family wire version; resolve the model again",
            ));
        }
        Ok(Self {
            wire_version: fields.wire_version,
            family_id: fields.family_id,
            external_metadata_id: fields.external_metadata_id,
            canonical_config: fields.canonical_config,
            config_fingerprint: fields.config_fingerprint,
            numerical_profile: fields.numerical_profile,
            weights: fields.weights,
            program: fields.program,
            metadata: fields.metadata,
        })
    }
}

impl From<PreparedModelFamilyWire> for UnvalidatedPreparedModelFamily {
    fn from(wire: PreparedModelFamilyWire) -> Self {
        Self {
            wire_version: wire.wire_version,
            family_id: wire.family_id,
            external_metadata_id: wire.external_metadata_id,
            canonical_config: wire.canonical_config,
            config_fingerprint: wire.config_fingerprint,
            numerical_profile: wire.numerical_profile,
            weights: wire.weights,
            program: wire.program,
            metadata: wire.metadata,
        }
    }
}

impl UnvalidatedPreparedModelFamily {
    pub fn revalidate(
        self,
        registry: &dyn ModelFamilyRegistry,
    ) -> Result<PreparedModelFamily, VNextError> {
        let registration = registry.resolve(&self.family_id)?;
        if registration.family_id() != &self.family_id {
            return Err(VNextError::InvalidModelConfig {
                family_id: self.family_id.to_string(),
                field: "registration.family_id".to_owned(),
                reason: "registry returned a registration for a different family".to_owned(),
            });
        }
        let metadata_registration = registry.resolve_external(&self.external_metadata_id)?;
        if !std::ptr::eq(registration, metadata_registration) {
            return Err(VNextError::InvalidModelConfig {
                family_id: self.family_id.to_string(),
                field: "external_metadata_id".to_owned(),
                reason: "external metadata identity resolves to a different family registration"
                    .to_owned(),
            });
        }
        let rebuilt = registration
            .prepare_with_profile(&self.canonical_config, &self.numerical_profile.id)?;
        let exact_match = rebuilt.wire_version == self.wire_version
            && rebuilt.numerical_profile == self.numerical_profile
            && rebuilt.family_id == self.family_id
            && rebuilt.external_metadata_id == self.external_metadata_id
            && rebuilt.canonical_config == self.canonical_config
            && rebuilt.config_fingerprint() == self.config_fingerprint
            && rebuilt.weights == self.weights
            && rebuilt.program == self.program
            && rebuilt.metadata == self.metadata;
        if !exact_match {
            return Err(VNextError::InvalidModelConfig {
                family_id: self.family_id.to_string(),
                field: "prepared_package".to_owned(),
                reason: "serialized package differs from the typed provider reconstruction"
                    .to_owned(),
            });
        }
        Ok(rebuilt)
    }
}

impl PreparedModelFamily {
    fn from_canonical_config(
        family_id: ModelFamilyId,
        external_metadata_id: ExternalModelMetadataId,
        canonical_config: serde_json::Value,
        mut weights: ModelWeights,
        mut numerical_profile: NumericalExecutionProfile,
        program: ModelProgram,
        metadata: ModelSemanticMetadata,
    ) -> Result<Self, VNextError> {
        if !canonical_config.is_object()
            || canonicalize_json(canonical_config.clone()) != canonical_config
        {
            return Err(VNextError::InvalidModelConfig {
                family_id: family_id.to_string(),
                field: "config".to_owned(),
                reason: "prepared config must be a canonical JSON object".to_owned(),
            });
        }
        let config_bytes =
            serde_json::to_vec(&canonical_config).map_err(|error| VNextError::Serialization {
                context: "serialize canonical model family config",
                message: error.to_string(),
            })?;
        let config_fingerprint = format!("{:x}", Sha256::digest(config_bytes));
        weights.validate(&family_id, &metadata)?;
        weights.normalize();
        weights.validate(&family_id, &metadata)?;
        if program.family_id() != &family_id {
            return Err(VNextError::InvalidModelConfig {
                family_id: family_id.to_string(),
                field: "program.family_id".to_owned(),
                reason: "program family does not match prepared family".to_owned(),
            });
        }
        weights.validate_program_references(&family_id, &program)?;
        numerical_profile.normalize();
        numerical_profile.validate_program(&program)?;
        metadata.validate_numerical_profile(&numerical_profile)?;
        Self::validate_metadata(&family_id, &metadata)?;
        Ok(Self {
            wire_version: PREPARED_MODEL_FAMILY_WIRE_VERSION,
            family_id,
            external_metadata_id,
            canonical_config,
            config_fingerprint: config_fingerprint.into_boxed_str(),
            numerical_profile,
            weights,
            program,
            metadata,
            fingerprint: Arc::default(),
        })
    }

    fn validate_metadata(
        family_id: &ModelFamilyId,
        metadata: &ModelSemanticMetadata,
    ) -> Result<(), VNextError> {
        let ModelSemanticMetadata::CausalLanguage(metadata) = metadata else {
            // The model program remains responsible for ports, states and
            // operations. Numerical profiles still validate that exact program.
            return Ok(());
        };
        let source = metadata.template.source_file.as_str();
        let valid_source = !source.is_empty()
            && !source.starts_with('/')
            && !source.contains('\\')
            && source
                .split('/')
                .all(|component| !matches!(component, "" | "." | ".."));
        if metadata.template.template.is_empty()
            || !valid_source
            || !is_canonical_sha256(&metadata.template.sha256)
            || metadata.special_tokens.eos_token_ids.is_empty()
        {
            return Err(VNextError::InvalidModelConfig {
                family_id: family_id.to_string(),
                field: "semantic_metadata".to_owned(),
                reason: "template, source, checksum, and end tokens must be explicit and valid"
                    .to_owned(),
            });
        }
        Ok(())
    }

    pub fn family_id(&self) -> &ModelFamilyId {
        &self.family_id
    }

    pub fn external_metadata_id(&self) -> &ExternalModelMetadataId {
        &self.external_metadata_id
    }

    pub fn canonical_config(&self) -> &serde_json::Value {
        &self.canonical_config
    }

    pub fn config_fingerprint(&self) -> &str {
        &self.config_fingerprint
    }

    pub fn weights(&self) -> &ModelWeights {
        &self.weights
    }

    pub fn stored_weight_schema(&self) -> Result<&WeightSchema, VNextError> {
        self.weights.stored_schema()
    }

    pub fn numerical_profile(&self) -> &NumericalExecutionProfile {
        &self.numerical_profile
    }

    pub fn program(&self) -> &ModelProgram {
        &self.program
    }

    pub fn metadata(&self) -> &ModelSemanticMetadata {
        &self.metadata
    }

    pub fn fingerprint(&self) -> Result<String, VNextError> {
        let digest = prepared_family_digest(&self.fingerprint, || serde_json::to_vec(self))?;
        Ok(format!("{digest:x}"))
    }

    pub fn decode_untrusted(bytes: &[u8]) -> Result<UnvalidatedPreparedModelFamily, VNextError> {
        if bytes.len() > MAX_PREPARED_MODEL_FAMILY_WIRE_BYTES {
            return Err(VNextError::Serialization {
                context: "decode untrusted prepared model family",
                message: format!(
                    "payload has {} bytes; maximum is {MAX_PREPARED_MODEL_FAMILY_WIRE_BYTES}",
                    bytes.len()
                ),
            });
        }
        serde_json::from_slice::<PreparedModelFamilyWire>(bytes)
            .map(Into::into)
            .map_err(|error| VNextError::Serialization {
                context: "decode untrusted prepared model family",
                message: error.to_string(),
            })
    }

    pub fn from_json_validated(
        bytes: &[u8],
        registry: &dyn ModelFamilyRegistry,
    ) -> Result<Self, VNextError> {
        Self::decode_untrusted(bytes)?.revalidate(registry)
    }
}

fn canonicalize_json(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Array(values) => {
            serde_json::Value::Array(values.into_iter().map(canonicalize_json).collect())
        }
        serde_json::Value::Object(values) => {
            let sorted = values
                .into_iter()
                .map(|(key, value)| (key, canonicalize_json(value)))
                .collect::<BTreeMap<_, _>>();
            serde_json::Value::Object(sorted.into_iter().collect())
        }
        other => other,
    }
}

fn validate_raw_config_consumed(
    family_id: &ModelFamilyId,
    raw: &serde_json::Value,
    typed: &serde_json::Value,
) -> Result<(), VNextError> {
    // Typed serialization may add explicit provider defaults. Every caller-
    // supplied value must still survive at the same path with the same JSON
    // value; serde's default unknown-field behavior cannot erase input here.
    fn walk(raw: &serde_json::Value, typed: &serde_json::Value, path: &str) -> Option<String> {
        match (raw, typed) {
            (serde_json::Value::Object(raw), serde_json::Value::Object(typed)) => {
                for (key, raw_value) in raw {
                    let next = if path.is_empty() {
                        format!("/{key}")
                    } else {
                        format!("{path}/{key}")
                    };
                    let Some(typed_value) = typed.get(key) else {
                        return Some(next);
                    };
                    if let Some(rejected) = walk(raw_value, typed_value, &next) {
                        return Some(rejected);
                    }
                }
                None
            }
            (serde_json::Value::Array(raw), serde_json::Value::Array(typed))
                if raw.len() == typed.len() =>
            {
                raw.iter()
                    .zip(typed)
                    .enumerate()
                    .find_map(|(index, (raw, typed))| walk(raw, typed, &format!("{path}/{index}")))
            }
            _ if raw == typed => None,
            _ => Some(path.to_owned()),
        }
    }

    if !raw.is_object() || !typed.is_object() {
        return Err(VNextError::InvalidModelConfig {
            family_id: family_id.to_string(),
            field: "config".to_owned(),
            reason: "raw and typed model configurations must be JSON objects".to_owned(),
        });
    }
    if let Some(path) = walk(raw, typed, "") {
        return Err(VNextError::InvalidModelConfig {
            family_id: family_id.to_string(),
            field: if path.is_empty() {
                "config".to_owned()
            } else {
                path
            },
            reason: "raw configuration field was ignored or changed by typed parsing".to_owned(),
        });
    }
    Ok(())
}

fn is_canonical_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Object-safe loading-time trampoline for a heterogeneous family catalog.
/// The raw JSON exists only at the configuration boundary; a typed provider
/// validates it before producing the backend-free package.
pub trait ModelFamilyRegistration: Send + Sync {
    fn family_id(&self) -> &ModelFamilyId;

    fn external_metadata_ids(&self) -> BTreeSet<ExternalModelMetadataId>;

    fn define(&self, raw_config: &serde_json::Value) -> Result<ModelFamilyDefinition, VNextError>;

    fn prepare(
        &self,
        definition: &ModelFamilyDefinition,
        profile: &NumericalProfileId,
    ) -> Result<PreparedModelFamily, VNextError>;

    fn prepare_with_profile(
        &self,
        raw_config: &serde_json::Value,
        profile: &NumericalProfileId,
    ) -> Result<PreparedModelFamily, VNextError> {
        self.prepare(&self.define(raw_config)?, profile)
    }
}

pub struct TypedFamilyRegistration<P> {
    provider: Arc<P>,
    authority: Arc<()>,
}

impl<P> TypedFamilyRegistration<P> {
    pub fn new(provider: P) -> Self {
        Self {
            provider: Arc::new(provider),
            authority: Arc::new(()),
        }
    }
}

impl<P: ModelFamilyProvider> ModelFamilyRegistration for TypedFamilyRegistration<P> {
    fn family_id(&self) -> &ModelFamilyId {
        self.provider.family_id()
    }

    fn external_metadata_ids(&self) -> BTreeSet<ExternalModelMetadataId> {
        self.provider.external_metadata_ids()
    }

    fn define(&self, raw_config: &serde_json::Value) -> Result<ModelFamilyDefinition, VNextError> {
        let external_metadata_ids = self.provider.external_metadata_ids();
        if external_metadata_ids.is_empty() {
            return Err(VNextError::InvalidModelConfig {
                family_id: self.provider.family_id().to_string(),
                field: "external_metadata_ids".to_owned(),
                reason: "model family must declare at least one external metadata identity"
                    .to_owned(),
            });
        }
        let config = self.provider.parse_config(raw_config)?;
        let external_metadata_id = self
            .provider
            .validated_external_metadata_id(raw_config, &config)?;
        if !external_metadata_ids.contains(&external_metadata_id) {
            return Err(VNextError::InvalidModelConfig {
                family_id: self.provider.family_id().to_string(),
                field: "external_metadata_id".to_owned(),
                reason: format!(
                    "provider selected undeclared external metadata identity `{external_metadata_id}`"
                ),
            });
        }
        let typed_config = canonicalize_json(serde_json::to_value(&config).map_err(|error| {
            VNextError::Serialization {
                context: "serialize typed model configuration",
                message: error.to_string(),
            }
        })?);
        validate_raw_config_consumed(self.provider.family_id(), raw_config, &typed_config)?;
        let mut weights = self.provider.weights(&config)?;
        let metadata = self.provider.semantic_metadata(&config)?;
        weights.validate(self.provider.family_id(), &metadata)?;
        weights.normalize();
        PreparedModelFamily::validate_metadata(self.provider.family_id(), &metadata)?;
        let numerical_profiles = self.provider.numerical_profiles(&config)?;
        if numerical_profiles
            .profiles()
            .iter()
            .any(|profile| &profile.family_id != self.provider.family_id())
        {
            return Err(VNextError::InvalidModelConfig {
                family_id: self.provider.family_id().to_string(),
                field: "numerical_profiles".to_owned(),
                reason: "profile catalog belongs to another model family".to_owned(),
            });
        }
        for profile in numerical_profiles.profiles() {
            metadata.validate_numerical_profile(profile)?;
        }
        Ok(ModelFamilyDefinition {
            parts: ModelFamilyDefinitionParts {
                family_id: self.provider.family_id().clone(),
                external_metadata_id,
                canonical_config: typed_config,
                weights,
                metadata,
                numerical_profiles,
            },
            provider_authority: self.authority.clone(),
            preparation: Arc::new(TypedDefinedFamily {
                provider: self.provider.clone(),
                config,
            }),
        })
    }

    fn prepare(
        &self,
        definition: &ModelFamilyDefinition,
        profile: &NumericalProfileId,
    ) -> Result<PreparedModelFamily, VNextError> {
        let incompatible = || VNextError::InvalidModelConfig {
            family_id: self.provider.family_id().to_string(),
            field: "definition".to_owned(),
            reason: "definition was produced by another family/provider".to_owned(),
        };
        if !Arc::ptr_eq(&definition.provider_authority, &self.authority)
            || definition.family_id() != self.provider.family_id()
        {
            return Err(incompatible());
        }
        let selected = definition.numerical_profiles().resolve(profile)?;
        definition.preparation.prepare(definition, selected)
    }
}

impl<P: ModelFamilyProvider> DefinedFamilyPreparation for TypedDefinedFamily<P> {
    fn prepare(
        &self,
        definition: &ModelFamilyDefinition,
        selected: &NumericalExecutionProfile,
    ) -> Result<PreparedModelFamily, VNextError> {
        let weights = match definition.weights() {
            ModelWeights::None => ModelWeights::None,
            ModelWeights::Stored(source_schema) => {
                let schema = self.provider.specialize_weight_schema(
                    &self.config,
                    source_schema,
                    selected,
                )?;
                let mut physical_identity = schema.clone();
                physical_identity.normalize();
                for tensor in &mut physical_identity.tensors {
                    let source = source_schema.tensor(&tensor.id).ok_or_else(|| {
                        VNextError::InvalidModelConfig {
                            family_id: self.provider.family_id().to_string(),
                            field: "numerical_profile.weight_schema".to_owned(),
                            reason: "numerical specialization introduced a source tensor"
                                .to_owned(),
                        }
                    })?;
                    tensor.logical_element_type = source.logical_element_type;
                }
                if &physical_identity != source_schema {
                    return Err(VNextError::InvalidModelConfig {
                        family_id: self.provider.family_id().to_string(),
                        field: "numerical_profile.weight_schema".to_owned(),
                        reason: "numerical specialization changed source physical identity"
                            .to_owned(),
                    });
                }
                ModelWeights::Stored(schema)
            }
        };
        let program = self.provider.semantic_program(&self.config, selected)?;
        PreparedModelFamily::from_canonical_config(
            self.provider.family_id().clone(),
            definition.external_metadata_id().clone(),
            definition.canonical_config().clone(),
            weights,
            selected.clone(),
            program,
            definition.metadata().clone(),
        )
    }
}

pub trait ModelFamilyRegistry: Send + Sync {
    /// Returns the complete trusted catalog. Core owns all identity lookup so a
    /// registry cannot silently fall back or hide ambiguous registrations.
    fn registrations(&self) -> Vec<&dyn ModelFamilyRegistration>;
}

impl dyn ModelFamilyRegistry + '_ {
    pub fn resolve(
        &self,
        family_id: &ModelFamilyId,
    ) -> Result<&dyn ModelFamilyRegistration, VNextError> {
        let matches = self
            .registrations()
            .into_iter()
            .filter(|registration| registration.family_id() == family_id)
            .collect::<Vec<_>>();
        match matches.as_slice() {
            [] => Err(VNextError::UnknownModelFamily {
                family_id: family_id.to_string(),
            }),
            [registration] => Ok(*registration),
            _ => Err(VNextError::AmbiguousModelFamilyRegistration {
                identity_kind: "internal family",
                identity: family_id.to_string(),
                matches: matches.len(),
            }),
        }
    }

    pub fn resolve_external(
        &self,
        metadata_id: &ExternalModelMetadataId,
    ) -> Result<&dyn ModelFamilyRegistration, VNextError> {
        let matches = self
            .registrations()
            .into_iter()
            .filter(|registration| registration.external_metadata_ids().contains(metadata_id))
            .collect::<Vec<_>>();
        match matches.as_slice() {
            [] => Err(VNextError::UnknownExternalModelMetadata {
                metadata_id: metadata_id.to_string(),
            }),
            [registration] => Ok(*registration),
            _ => Err(VNextError::AmbiguousModelFamilyRegistration {
                identity_kind: "external metadata",
                identity: metadata_id.to_string(),
                matches: matches.len(),
            }),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerDescriptor {
    pub tokenizer_id: TokenizerId,
    pub source_file: String,
    pub sha256: String,
    pub vocabulary_size: u64,
}
