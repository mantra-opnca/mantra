//! The composition document, `mantra.model-composition/v1alpha2` (issues #34 and #317).
//!
//! `v1alpha1` is read with its own meaning, unchanged: its one processing kind, `integral`, is the
//! cumulative integral from the state start, and a `v1alpha1` document flattens to exactly the
//! package it always did. `v1alpha2` has no cumulative integral. Its processing node is
//! `processed`: one summary metric of a child's output over a declared finite window
//! (`crate::processed_values`), and a `v1alpha2` document that declares `integral` is refused by
//! name. Neither version is rewritten into the other.

use mantra_types::{MantraError, Result, SemanticId, Unit};

use crate::metric_contract::MetricKind;
use crate::processed_values::{Availability, ProcessedWindow, SourceEstimand};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::Digest;

pub const MODEL_COMPOSITION_SCHEMA: &str = "mantra.model-composition/v1alpha2";
/// The issue #34 version, still read with its own meaning (a cumulative `integral`).
pub const MODEL_COMPOSITION_SCHEMA_V1ALPHA1: &str = "mantra.model-composition/v1alpha1";

/// The namespace a link names to read a processing node's output (`{"child": "processing",
/// "port": "AUC"}`); no child may take it.
pub const PROCESSING_NAMESPACE: &str = "processing";

/// A composition of model packages: which children, under which namespaces, connected how. It
/// names its children by semantic hash, so it is a statement about those exact models; the
/// packages themselves are supplied beside it. `mantra compose` flattens it into one ordinary
/// model package (`flatten`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelComposition {
    pub schema_version: String,
    /// The flattened model's id, and its structural component's.
    pub id: SemanticId,
    pub children: Vec<ChildReference>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub links: Vec<Link>,
    /// Parameters the composition declares to be one parameter of several children. Equal names
    /// never imply sharing; only this does.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_parameters: Vec<SharedParameter>,
    /// Children whose random effects form one group, every covariance among them estimated.
    /// Without one, each child's random effects are independent of every other child's: a
    /// structural zero of the flattened block-diagonal Omega.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub joint_blocks: Vec<JointBlock>,
    /// The child that receives the subject's doses. Required when there is more than one child:
    /// every `generic_ode` declares a dose route, so which child the doses are meant for is the
    /// composition's statement, never inferred.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dosing: Option<DoseOwnership>,
    /// Quantities computed from the children's outputs that a link may read like an output:
    /// `processed` summary metrics over a finite window (`v1alpha2`), or the cumulative
    /// `integral` of `v1alpha1`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub processing: Vec<ProcessingNode>,
    /// Substances, molar masses and potency equivalences the links' units are read under (issue
    /// #240, `docs/unit-definitions.md`), merged with every child's own; the flattened package
    /// embeds the merged set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_definitions: Option<Box<mantra_types::unit_definitions::UnitDefinitions>>,
}

/// One child: the namespace its ids take in the flattened model (`namespace.id`), and the
/// semantic hash of the package it must be.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChildReference {
    pub namespace: String,
    pub semantic_hash: String,
    /// Where the package was found, for a reader. Not part of the composition's identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

/// A port of a child.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PortReference {
    pub child: String,
    pub port: SemanticId,
}

/// A signal from an output port to an input port: every read of the input's covariate in the
/// target child becomes the source output, times `scale` where one is given.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Link {
    pub from: PortReference,
    pub to: PortReference,
    /// A constant conversion factor with its unit, such as `1000 ug/mg`: the source's unit times
    /// this unit must be the input's unit. A pointwise function of the signal belongs to the
    /// source child, as an output port; a history-dependent one to a processing node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<LinkScale>,
    /// A declared conversion instead of a literal scale (issue #240): the signal is multiplied by
    /// the factor from `from` to `to` under the unit definitions in scope (a molar mass, a potency
    /// equivalence, or a UCUM ratio), as a `conversion_factor` leaf of the flattened model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conversion: Option<LinkConversion>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LinkConversion {
    pub from: Unit,
    pub to: Unit,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LinkScale {
    pub value: f64,
    pub unit: Unit,
}

/// A parameter of several children declared to be one: the flattened model has the parameter
/// `id` with the given value, and every member reads it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SharedParameter {
    pub id: SemanticId,
    pub members: Vec<ParameterReference>,
    pub value: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterReference {
    pub child: String,
    pub parameter: SemanticId,
}

/// Children whose random effects are one block-diagonal group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JointBlock {
    pub children: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DoseOwnership {
    pub child: String,
}

/// A quantity computed from a child's output that a link reads like an output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProcessingNode {
    /// `v1alpha1` only: `id(t) = integral from 0 to t of from(s) ds`, a state with that
    /// derivative, starting at zero, exposed as the output port `id`. Cumulative from the state
    /// start, it grows with every dose: not a bounded exposure summary. Its unit is the source's
    /// times time.
    Integral {
        id: SemanticId,
        from: PortReference,
        unit: Unit,
    },
    /// `v1alpha2`: one summary metric of the output `from` over a declared finite window, held
    /// as a scalar a link reads (issue #317, `crate::processed_values`). The metric is the shared
    /// `mantra metrics` vocabulary; every time inside it (`value_at_time`'s `time`, ...) is
    /// relative to the window's start, and a threshold is in the output's unit.
    Processed {
        id: SemanticId,
        from: PortReference,
        metric: Box<MetricKind>,
        window: Box<ProcessedWindow>,
        availability: Box<Availability>,
        unit: Unit,
        /// The trajectory the metric reduces; only `continuous_prediction` drives a model.
        #[serde(default = "continuous_prediction")]
        source: SourceEstimand,
    },
}

fn continuous_prediction() -> SourceEstimand {
    SourceEstimand::ContinuousPrediction
}

impl ProcessingNode {
    pub fn id(&self) -> &SemanticId {
        match self {
            Self::Integral { id, .. } | Self::Processed { id, .. } => id,
        }
    }

    pub fn from(&self) -> &PortReference {
        match self {
            Self::Integral { from, .. } | Self::Processed { from, .. } => from,
        }
    }

    pub fn unit(&self) -> &Unit {
        match self {
            Self::Integral { unit, .. } | Self::Processed { unit, .. } => unit,
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::Integral { .. } => "integral",
            Self::Processed { .. } => "processed",
        }
    }
}

impl ModelComposition {
    /// The composition's own checks, before any child is read.
    pub fn validate(&self) -> Result<()> {
        let legacy = self.schema_version == MODEL_COMPOSITION_SCHEMA_V1ALPHA1;
        if self.schema_version != MODEL_COMPOSITION_SCHEMA && !legacy {
            return Err(MantraError::Validation(format!(
                "unsupported model-composition schema {}; expected {MODEL_COMPOSITION_SCHEMA} (or \
                 {MODEL_COMPOSITION_SCHEMA_V1ALPHA1}, read with its own meaning)",
                self.schema_version
            )));
        }
        for node in &self.processing {
            match (node, legacy) {
                (ProcessingNode::Integral { id, .. }, false) => {
                    return Err(MantraError::Validation(format!(
                        "processing node {} is a cumulative `integral`, which \
                         {MODEL_COMPOSITION_SCHEMA} does not have: it grows from the state start \
                         with every dose; declare a `processed` node with the `integral` metric over \
                         a finite window instead (issue #317)",
                        id.0
                    )))
                }
                (ProcessingNode::Processed { id, .. }, true) => {
                    return Err(MantraError::Validation(format!(
                        "processing node {} is `processed`, which \
                         {MODEL_COMPOSITION_SCHEMA_V1ALPHA1} does not have; declare the document \
                         {MODEL_COMPOSITION_SCHEMA}",
                        id.0
                    )))
                }
                _ => {}
            }
        }
        if self.children.is_empty() {
            return Err(MantraError::Validation(
                "a composition needs at least one child".into(),
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for child in &self.children {
            let namespace = &child.namespace;
            if namespace.is_empty()
                || namespace.contains('.')
                || !namespace
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            {
                return Err(MantraError::Validation(format!(
                    "child namespace `{namespace}` must be a non-empty run of letters, digits, `_` \
                     and `-` (a `.` separates a namespace from the ids it qualifies)"
                )));
            }
            if namespace == PROCESSING_NAMESPACE {
                return Err(MantraError::Validation(format!(
                    "child namespace `{PROCESSING_NAMESPACE}` is reserved for processing nodes"
                )));
            }
            if !seen.insert(namespace.clone()) {
                return Err(MantraError::Validation(format!(
                    "the composition names child namespace `{namespace}` more than once"
                )));
            }
        }
        let known = |child: &str, what: &str| {
            if seen.contains(child) {
                Ok(())
            } else {
                Err(MantraError::Validation(format!(
                    "{what} names child `{child}`, which the composition does not declare"
                )))
            }
        };
        let mut nodes = std::collections::BTreeSet::new();
        for node in &self.processing {
            if !nodes.insert(node.id()) {
                return Err(MantraError::Validation(format!(
                    "the composition declares processing node {} more than once",
                    node.id().0
                )));
            }
        }
        for link in &self.links {
            if link.from.child == PROCESSING_NAMESPACE {
                if !nodes.contains(&link.from.port) {
                    return Err(MantraError::Validation(format!(
                        "a link reads processing node {}, which the composition does not declare",
                        link.from.port.0
                    )));
                }
            } else {
                known(&link.from.child, "a link")?;
            }
            known(&link.to.child, "a link")?;
            if link.scale.is_some() && link.conversion.is_some() {
                return Err(MantraError::Validation(format!(
                    "the link into {}.{} declares both a scale and a conversion; give one",
                    link.to.child, link.to.port.0
                )));
            }
            if let Some(scale) = &link.scale {
                if !scale.value.is_finite() || scale.value == 0.0 {
                    return Err(MantraError::Validation(format!(
                        "the link into {}.{} has a scale of {}; a scale is a finite nonzero factor",
                        link.to.child, link.to.port.0, scale.value
                    )));
                }
            }
        }
        for shared in &self.shared_parameters {
            if shared.members.len() < 2 {
                return Err(MantraError::Validation(format!(
                    "shared parameter {} names fewer than two members",
                    shared.id.0
                )));
            }
            for member in &shared.members {
                known(&member.child, "a shared parameter")?;
            }
        }
        for block in &self.joint_blocks {
            if block.children.len() < 2 {
                return Err(MantraError::Validation(
                    "a joint block names fewer than two children".into(),
                ));
            }
            for child in &block.children {
                known(child, "a joint block")?;
            }
        }
        if let Some(dosing) = &self.dosing {
            known(&dosing.child, "the dose ownership")?;
        }
        for node in &self.processing {
            known(&node.from().child, "a processing node")?;
            if let ProcessingNode::Processed {
                id,
                metric,
                window,
                availability,
                source,
                ..
            } = node
            {
                crate::processed_values::validate_declaration(
                    &format!("processing node {}", id.0),
                    metric,
                    window,
                    availability,
                    *source,
                )?;
            }
        }
        Ok(())
    }

    /// The composition's identity: its canonical JSON without the children's `source` hints.
    pub fn semantic_hash(&self) -> Result<String> {
        let mut document = self.clone();
        for child in &mut document.children {
            child.source = None;
        }
        let canonical = serde_json_canonicalizer::to_vec(&document)
            .map_err(|e| MantraError::Serialization(e.to_string()))?;
        Ok(format!("{:x}", sha2::Sha256::digest(canonical)))
    }
}
