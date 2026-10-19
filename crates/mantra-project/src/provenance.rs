//! How a revision came to be, as a typed vocabulary rather than one `parent` field.

use crate::identity::Digest;
use crate::transform::{ModelDiff, TransformOperation};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Whether the relationship was captured by MANTRA as it happened, asserted by a person, or
/// is unknown history (a plain copy, an externally edited file).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Capture {
    Recorded,
    Asserted,
    Unknown,
}

/// A component taken from a source revision in a composition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComposedSource {
    pub source: String,
    /// Component ids taken from the source.
    pub components: Vec<String>,
    /// Symbol and parameter renames, source name to composite name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mappings: BTreeMap<String, String>,
}

/// What a parameter transfer took from a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterTransfer {
    /// Parameter ids of the new revision actually written, each with the value it took.
    /// A covariance cell is named `omega(ROW,COLUMN)` by its effect ids.
    pub parameters: BTreeMap<String, f64>,
    /// Renames, source id to target id, where they differ.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mappings: BTreeMap<String, String>,
    /// The chart the values are written in: `declared`, the package's own declared scale.
    pub chart: String,
    /// What was done with a parameter of the new model the source did not have:
    /// `keep_declared` (its declared value stays) or `refuse`.
    pub unmatched: String,
    /// The target's parameters that kept their declared value.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kept_declared: Vec<String>,
    /// Source parameters the target has no place for.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub not_transferred: Vec<String>,
    /// The source attempt's standing when its values were taken, so a warm start from an
    /// unconverged or audited fit says so.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_status: Option<TransferSourceStatus>,
}

/// The source of a transfer as it stood: its execution, its result's status, whether the fit
/// converged, the conditional-Hessian audit's flagged blocks, and whether an unconverged
/// source was accepted by the caller's declared policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TransferSourceStatus {
    pub execution: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scientific_status: Option<String>,
    pub converged: bool,
    /// The objective the source fit minimised, by its own name.
    pub objective: String,
    pub conditional_hessian_flagged: u64,
    pub accepted_unconverged: bool,
}

/// The documents a composition was flattened from and what flattening recorded, kept as
/// objects of the store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompositionObjects {
    /// The `mantra.model-composition/v1alpha1` document.
    pub document: Digest,
    /// The `mantra.composition-record/v1alpha1` flattening wrote.
    pub record: Digest,
}

/// The derivation of a revision. `used`/`generated` are implicit in attempts, and
/// `compared_with`/`selected_by` belong to comparisons and decisions (Stage 2), not here: a
/// comparison is an assessment, never an ancestry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Derivation {
    /// A new root. No ancestor is invented.
    Created,
    /// A declared edit of one revision.
    TransformedFrom {
        source: String,
        /// The operations, in order, where the revision was authored through
        /// `transform::apply_operations`; empty for an asserted or unknown edit.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        operations: Vec<TransformOperation>,
        /// The structural diff from the source, where one was computed.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        diff: Option<ModelDiff>,
    },
    /// Components taken from several revisions.
    ComposedFrom {
        sources: Vec<ComposedSource>,
        /// The composition document and flattening record, where the revision was flattened
        /// here.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        composition: Option<CompositionObjects>,
    },
    /// Estimates copied from an attempt under a declared transfer into the structure of
    /// `base`; not structural descent from the attempt's model, and not a prior.
    InitializedFrom {
        attempt: String,
        /// The revision whose structure the new one keeps.
        base: String,
        transfer: ParameterTransfer,
    },
    /// External work brought in through an adapter.
    ImportedFrom {
        source_digest: String,
        adapter: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        certificate_digest: Option<String>,
        /// Source artifacts the store keeps for this import (the source file, a certificate).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        retained: Vec<Digest>,
    },
    /// A human assertion or a literature reference: not an executable dependency.
    InspiredBy { assertion: String },
}

impl Derivation {
    /// The revision ids this derivation depends on (edges of the dependency graph).
    pub fn sources(&self) -> Vec<&str> {
        match self {
            Self::Created | Self::ImportedFrom { .. } | Self::InspiredBy { .. } => Vec::new(),
            Self::TransformedFrom { source, .. } => vec![source.as_str()],
            Self::ComposedFrom { sources, .. } => {
                sources.iter().map(|s| s.source.as_str()).collect()
            }
            Self::InitializedFrom { base, .. } => vec![base.as_str()],
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::Created => "created",
            Self::TransformedFrom { .. } => "transformed_from",
            Self::ComposedFrom { .. } => "composed_from",
            Self::InitializedFrom { .. } => "initialized_from",
            Self::ImportedFrom { .. } => "imported_from",
            Self::InspiredBy { .. } => "inspired_by",
        }
    }

    /// The store objects this derivation names beside the model itself.
    pub fn objects(&self) -> Vec<&Digest> {
        match self {
            Self::ComposedFrom {
                composition: Some(objects),
                ..
            } => vec![&objects.document, &objects.record],
            Self::ImportedFrom { retained, .. } => retained.iter().collect(),
            _ => Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProvenanceError {
    /// A derivation names the revision it belongs to.
    SelfReference { revision: String },
    /// The dependency graph has a cycle through these revisions.
    Cycle { revisions: Vec<String> },
    /// A composition names no source.
    EmptyComposition { revision: String },
}

impl fmt::Display for ProvenanceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SelfReference { revision } => {
                write!(f, "revision {revision} is derived from itself")
            }
            Self::Cycle { revisions } => {
                write!(
                    f,
                    "the derivation graph has a cycle through {}",
                    revisions.join(", ")
                )
            }
            Self::EmptyComposition { revision } => {
                write!(f, "revision {revision} is composed from no source")
            }
        }
    }
}

impl std::error::Error for ProvenanceError {}

/// Checks that the derivations of `revisions` (id, derivation) form an acyclic graph with no
/// self-reference. A source that is not in the set is allowed: it may be in another project
/// or withheld, and availability is a separate report.
pub fn validate_acyclic<'a>(
    revisions: impl IntoIterator<Item = (&'a str, &'a Derivation)>,
) -> Result<(), ProvenanceError> {
    let edges: BTreeMap<&str, Vec<&str>> = revisions
        .into_iter()
        .map(|(id, derivation)| (id, derivation.sources()))
        .collect();
    for (id, sources) in &edges {
        if sources.contains(id) {
            return Err(ProvenanceError::SelfReference {
                revision: id.to_string(),
            });
        }
    }
    // Depth-first search with colours.
    let mut done: BTreeSet<&str> = BTreeSet::new();
    for start in edges.keys() {
        if done.contains(start) {
            continue;
        }
        let mut path: Vec<&str> = Vec::new();
        let mut stack: Vec<(&str, usize)> = vec![(start, 0)];
        let mut on_path: BTreeSet<&str> = BTreeSet::new();
        while let Some((node, next)) = stack.last_mut() {
            if *next == 0 {
                path.push(node);
                on_path.insert(node);
            }
            let sources = edges.get(node).map(Vec::as_slice).unwrap_or(&[]);
            if *next < sources.len() {
                let child = sources[*next];
                *next += 1;
                if on_path.contains(child) {
                    let from = path.iter().position(|n| *n == child).unwrap_or(0);
                    return Err(ProvenanceError::Cycle {
                        revisions: path[from..].iter().map(|s| s.to_string()).collect(),
                    });
                }
                if !done.contains(child) && edges.contains_key(child) {
                    stack.push((child, 0));
                }
            } else {
                let finished = path.pop().unwrap_or(node);
                on_path.remove(finished);
                done.insert(finished);
                stack.pop();
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(source: &str) -> Derivation {
        Derivation::TransformedFrom {
            source: source.into(),
            operations: Vec::new(),
            diff: None,
        }
    }

    #[test]
    fn a_chain_a_fork_and_a_join_are_acyclic_and_a_loop_is_named() {
        let a = Derivation::Created;
        let b = t("a");
        let c = t("a");
        let d = Derivation::ComposedFrom {
            sources: vec![
                ComposedSource {
                    source: "b".into(),
                    components: vec!["pk".into()],
                    mappings: BTreeMap::new(),
                },
                ComposedSource {
                    source: "c".into(),
                    components: vec!["pd".into()],
                    mappings: BTreeMap::new(),
                },
            ],
            composition: None,
        };
        assert!(validate_acyclic([("a", &a), ("b", &b), ("c", &c), ("d", &d)]).is_ok());
        let loop_b = t("d");
        let error =
            validate_acyclic([("a", &a), ("b", &loop_b), ("c", &c), ("d", &d)]).unwrap_err();
        assert!(matches!(error, ProvenanceError::Cycle { .. }), "{error}");
        let own = t("x");
        assert_eq!(
            validate_acyclic([("x", &own)]).unwrap_err(),
            ProvenanceError::SelfReference {
                revision: "x".into()
            }
        );
        // A source outside the set is not an error here.
        assert!(validate_acyclic([("y", &t("elsewhere"))]).is_ok());
    }
}
