//! Canonical, deterministic candidate enumeration (issue #50): the Cartesian product of the
//! proposals in declared axis order, each tuple checked against the catalog's rules and the
//! proposals' own constraints, materialized through the typed authoring operations (and at most
//! one composition), hashed, and deduplicated by semantic hash with every derivation kept. Search
//! order and thread scheduling never enter: the graph is a function of the base package, the
//! request and the catalog alone, and `dry_run` is this with a resource estimate and no fit.

use std::collections::BTreeMap;

use mantra_authoring::{apply_operations, Gate, ModelDiff, TransformOperation};
use mantra_model::composition::flatten::flatten;
use mantra_model::composition::flatten::CompositionRecord;
use mantra_model::{CompilationNotice, ModelPackage};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::catalog::{Catalog, RuleKind, BASE_MECHANISM};
use crate::request::{
    Axis, Constraint, Construct, PopulationPoint, Proposal, ScreeningRequest, SearchPlan,
};

pub const CANDIDATE_GRAPH_SCHEMA: &str = "mantra.screening-candidate-graph/v1alpha1";

/// One tuple of proposals, by axis, and what materializing it recorded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Derivation {
    /// Axis to proposal id, for every axis that declares proposals.
    pub axes: BTreeMap<Axis, String>,
    /// Axis to mechanism id, for every axis that declares proposals.
    pub mechanisms: BTreeMap<Axis, String>,
    /// The typed operations applied, in axis order; empty for the base tuple.
    pub operations: Vec<TransformOperation>,
    /// The composition's flattening record, where a composition was applied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub composition: Option<CompositionRecord>,
    /// The structural diff from the base package, where operations were applied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff: Option<ModelDiff>,
    /// Every chosen proposal was prespecified.
    pub prespecified: bool,
}

impl Derivation {
    /// `administration=p1;disposition=p2;...`: the canonical name of the tuple.
    pub fn canonical(&self) -> String {
        self.axes
            .iter()
            .map(|(axis, id)| format!("{}={id}", axis.word()))
            .collect::<Vec<_>>()
            .join(";")
    }
}

/// A constraint a tuple violated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConstraintViolation {
    /// The proposal whose constraint, or whose mechanism's catalog rule, is violated.
    pub proposal: String,
    /// `catalog_rule`, `requires` or `excludes`.
    pub source: String,
    pub detail: String,
}

/// What materializing a tuple produced.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "outcome", rename_all = "snake_case", deny_unknown_fields)]
pub enum Materialization {
    /// An ordinary package that compiles.
    Compiled {
        semantic_hash: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        compilation_notices: Vec<CompilationNotice>,
    },
    /// A package that loads against the grammar but does not compile.
    DoesNotCompile {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        semantic_hash: Option<String>,
        error: String,
    },
    /// The authoring layer refused an operation by name.
    TransformRefused {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        operation: Option<usize>,
        message: String,
    },
    /// The operations changed nothing: the tuple is the package it started from.
    NoOpTransform,
    /// A catalog rule or a proposal constraint is violated; nothing was materialized.
    Infeasible { violated: Vec<ConstraintViolation> },
}

impl Materialization {
    pub fn word(&self) -> &'static str {
        match self {
            Self::Compiled { .. } => "compiled",
            Self::DoesNotCompile { .. } => "does_not_compile",
            Self::TransformRefused { .. } => "transform_refused",
            Self::NoOpTransform => "no_op_transform",
            Self::Infeasible { .. } => "infeasible",
        }
    }

    pub fn semantic_hash(&self) -> Option<&str> {
        match self {
            Self::Compiled { semantic_hash, .. } => Some(semantic_hash),
            Self::DoesNotCompile { semantic_hash, .. } => semantic_hash.as_deref(),
            _ => None,
        }
    }
}

/// One candidate: a package (or a tuple that produced none) and every derivation that reached it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateNode {
    pub candidate_id: String,
    /// In canonical enumeration order; the first is the node's position in the graph.
    pub derivations: Vec<Derivation>,
    pub materialization: Materialization,
    /// The package's bytes, where one was materialized. Not part of the graph document: a bundle
    /// carries them as `candidates/<id>.model.json`.
    #[serde(skip)]
    pub bytes: Vec<u8>,
}

impl CandidateNode {
    /// Whether this is the base package (every chosen proposal the base construct).
    pub fn is_base(&self) -> bool {
        self.derivations.iter().any(|d| {
            d.mechanisms
                .values()
                .all(|mechanism| mechanism == BASE_MECHANISM)
        })
    }

    pub fn compiled(&self) -> bool {
        matches!(self.materialization, Materialization::Compiled { .. })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DuplicateClass {
    pub candidate_id: String,
    pub derivations: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GraphCounts {
    /// Tuples enumerated.
    pub enumerated: u64,
    pub infeasible: u64,
    pub transform_refused: u64,
    pub no_op: u64,
    pub does_not_compile: u64,
    /// Tuples that compiled (derivations, before deduplication).
    pub compiled: u64,
    /// Distinct compiled packages.
    pub unique_compiled: u64,
    /// Distinct nodes of every outcome.
    pub nodes: u64,
}

/// What a run of this graph would cost, in units of work, before any fit.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResourceEstimate {
    /// Compiled candidates, each fitted once on the full data.
    pub fits_main: u64,
    pub fits_held_out: u64,
    pub fits_multistart: u64,
    pub fits_thinning: u64,
    /// Local and population information evaluations.
    pub information_evaluations: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateGraph {
    pub schema_version: String,
    pub request_hash: String,
    pub catalog_id: String,
    pub catalog_version: u32,
    pub catalog_sha256: String,
    pub base_semantic_hash: String,
    /// The axes that declare proposals, in enumeration order, with their arity.
    pub axes: Vec<AxisArity>,
    /// What the base package is, per axis, where a base proposal declared it
    /// (`Proposal::base_mechanism`); read by the nesting (`nesting.rs`), by nothing else.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub base_mechanisms: BTreeMap<Axis, String>,
    /// In canonical order of first derivation.
    pub nodes: Vec<CandidateNode>,
    /// Compiled packages reached by more than one derivation.
    pub duplicate_classes: Vec<DuplicateClass>,
    pub counts: GraphCounts,
    pub resource_estimate: ResourceEstimate,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AxisArity {
    pub axis: Axis,
    pub proposals: Vec<String>,
}

impl CandidateGraph {
    pub fn node(&self, candidate_id: &str) -> Option<&CandidateNode> {
        self.nodes.iter().find(|n| n.candidate_id == candidate_id)
    }

    /// The node the all-base tuple reached, where every non-empty axis declares one.
    pub fn base_node(&self) -> Option<&CandidateNode> {
        self.nodes.iter().find(|n| n.is_base())
    }

    /// The node whose derivation matches `axes` (axes left out are the base proposal).
    pub fn node_for_tuple(&self, axes: &BTreeMap<Axis, String>) -> Option<&CandidateNode> {
        self.nodes.iter().find(|node| {
            node.derivations.iter().any(|d| {
                d.axes.iter().all(|(axis, id)| match axes.get(axis) {
                    Some(wanted) => wanted == id,
                    None => d.mechanisms.get(axis).map(String::as_str) == Some(BASE_MECHANISM),
                })
            })
        })
    }
}

/// The candidate id of a materialized package: `cand:` and the first 16 hex digits of its
/// semantic hash.
pub fn candidate_id_of_hash(semantic_hash: &str) -> String {
    format!("cand:{}", &semantic_hash[..semantic_hash.len().min(16)])
}

/// The path of a candidate's artifact of `kind` (`model`, `fit`, `fitted.model`, `diagnostics`)
/// in a screening bundle. A file is named by the candidate id with each `:` written `_`, as its
/// checkpoint is (`mantra_jobs::Checkpoint`): a `:` is no portable file name, and on Windows it
/// names an alternate data stream of a file called `cand` (issue #369).
pub fn candidate_artifact(candidate_id: &str, kind: &str) -> String {
    format!("{}.{kind}.json", candidate_artifact_prefix(candidate_id))
}

/// The common prefix of every artifact path of a candidate, its trailing `.` included.
fn candidate_artifact_prefix(candidate_id: &str) -> String {
    format!("candidates/{}", candidate_id.replace(':', "_"))
}

/// Whether `path` is one of the candidate's artifacts.
pub fn is_candidate_artifact(candidate_id: &str, path: &str) -> bool {
    path.starts_with(&format!("{}.", candidate_artifact_prefix(candidate_id)))
}

fn unmaterialized_id(derivation: &Derivation) -> Result<String> {
    let hash = mantra_data::canonical_hash(&derivation.axes)?;
    Ok(format!("cand:unmaterialized:{}", &hash[..16]))
}

/// Enumerates the canonical candidate graph of `request` over the base package `base`.
pub fn enumerate(
    base: &[u8],
    request: &ScreeningRequest,
    catalog: &Catalog,
) -> Result<CandidateGraph> {
    request.validate(catalog)?;
    let base_package = mantra_model::load_model_package(base)?.package;
    let base_semantic_hash = base_package.semantic_hash()?;
    if base_semantic_hash != request.base.model_semantic_hash {
        return Err(MantraError::Validation(format!(
            "the base package hashes to {base_semantic_hash}; the request pins {}",
            request.base.model_semantic_hash
        )));
    }
    let base_bytes = serde_json::to_vec_pretty(&base_package)
        .map_err(|e| MantraError::Serialization(e.to_string()))?;

    let axes: Vec<(Axis, &[Proposal])> = Axis::ALL
        .iter()
        .map(|axis| (*axis, request.proposals.on(*axis)))
        .filter(|(_, proposals)| !proposals.is_empty())
        .collect();
    let total: usize = axes.iter().map(|(_, p)| p.len()).product();
    if let SearchPlan::Bounded { max_candidates, .. } = &request.search {
        if total > *max_candidates {
            return Err(MantraError::Validation(format!(
                "the proposals enumerate {total} tuples; search.max_candidates is {max_candidates}"
            )));
        }
    }

    let mut nodes: Vec<CandidateNode> = Vec::new();
    let mut by_hash: BTreeMap<String, usize> = BTreeMap::new();
    let mut counts = GraphCounts::default();
    let mut indices = vec![0usize; axes.len()];
    loop {
        counts.enumerated += 1;
        let chosen: Vec<(Axis, &Proposal)> = axes
            .iter()
            .zip(&indices)
            .map(|((axis, proposals), index)| (*axis, &proposals[*index]))
            .collect();
        let mut derivation = Derivation {
            axes: chosen.iter().map(|(a, p)| (*a, p.id.clone())).collect(),
            mechanisms: chosen
                .iter()
                .map(|(a, p)| (*a, p.mechanism.clone()))
                .collect(),
            operations: Vec::new(),
            composition: None,
            diff: None,
            prespecified: chosen.iter().all(|(_, p)| p.prespecified),
        };
        let violated = violations(&chosen, catalog);
        let (materialization, bytes) = if !violated.is_empty() {
            counts.infeasible += 1;
            (Materialization::Infeasible { violated }, Vec::new())
        } else {
            let (m, bytes) = materialize(&base_bytes, &chosen, &mut derivation)?;
            match &m {
                Materialization::Compiled { .. } => counts.compiled += 1,
                Materialization::DoesNotCompile { .. } => counts.does_not_compile += 1,
                Materialization::TransformRefused { .. } => counts.transform_refused += 1,
                Materialization::NoOpTransform => counts.no_op += 1,
                Materialization::Infeasible { .. } => counts.infeasible += 1,
            }
            (m, bytes)
        };
        match materialization.semantic_hash() {
            Some(hash) => {
                if let Some(&index) = by_hash.get(hash) {
                    nodes[index].derivations.push(derivation);
                } else {
                    let candidate_id = candidate_id_of_hash(hash);
                    if nodes.iter().any(|n| n.candidate_id == candidate_id) {
                        return Err(MantraError::Validation(format!(
                            "two distinct packages share the candidate id {candidate_id}"
                        )));
                    }
                    by_hash.insert(hash.to_string(), nodes.len());
                    nodes.push(CandidateNode {
                        candidate_id,
                        derivations: vec![derivation],
                        materialization,
                        bytes,
                    });
                }
            }
            None => {
                let candidate_id = unmaterialized_id(&derivation)?;
                nodes.push(CandidateNode {
                    candidate_id,
                    derivations: vec![derivation],
                    materialization,
                    bytes,
                });
            }
        }
        // Advance the odometer: the last axis fastest.
        let mut position = axes.len();
        loop {
            if position == 0 {
                break;
            }
            position -= 1;
            indices[position] += 1;
            if indices[position] < axes[position].1.len() {
                break;
            }
            indices[position] = 0;
            if position == 0 {
                position = usize::MAX;
                break;
            }
        }
        if axes.is_empty() || position == usize::MAX {
            break;
        }
    }

    counts.unique_compiled = nodes.iter().filter(|n| n.compiled()).count() as u64;
    counts.nodes = nodes.len() as u64;
    let duplicate_classes = nodes
        .iter()
        .filter(|n| n.compiled() && n.derivations.len() > 1)
        .map(|n| DuplicateClass {
            candidate_id: n.candidate_id.clone(),
            derivations: n.derivations.iter().map(Derivation::canonical).collect(),
        })
        .collect();
    let resource_estimate = estimate(request, counts.unique_compiled);
    Ok(CandidateGraph {
        schema_version: CANDIDATE_GRAPH_SCHEMA.into(),
        request_hash: request.hash()?,
        catalog_id: catalog.id.clone(),
        catalog_version: catalog.version,
        catalog_sha256: catalog.sha256(),
        base_semantic_hash,
        axes: axes
            .iter()
            .map(|(axis, proposals)| AxisArity {
                axis: *axis,
                proposals: proposals.iter().map(|p| p.id.clone()).collect(),
            })
            .collect(),
        base_mechanisms: Axis::ALL
            .iter()
            .filter_map(|axis| {
                request
                    .proposals
                    .on(*axis)
                    .iter()
                    .find_map(|p| p.base_mechanism.clone().map(|m| (*axis, m)))
            })
            .collect(),
        nodes,
        duplicate_classes,
        counts,
        resource_estimate,
    })
}

fn estimate(request: &ScreeningRequest, compiled: u64) -> ResourceEstimate {
    let population_points = request
        .population_geometry
        .evaluation_points
        .iter()
        .filter(|p| **p == PopulationPoint::Fitted || **p == PopulationPoint::Initial)
        .count() as u64;
    ResourceEstimate {
        fits_main: compiled,
        fits_held_out: compiled * request.predictive.held_out.folds as u64,
        fits_multistart: compiled
            * request
                .stability
                .multistart
                .as_ref()
                .map_or(0, |m| m.starts as u64),
        fits_thinning: if request.stability.time_window_thinning.is_some() {
            compiled
        } else {
            0
        },
        information_evaluations: compiled * (1 + population_points),
    }
}

/// The catalog rules and proposal constraints a tuple violates.
fn violations(chosen: &[(Axis, &Proposal)], catalog: &Catalog) -> Vec<ConstraintViolation> {
    let mechanism_on = |axis: Axis| -> Option<&str> {
        chosen
            .iter()
            .find(|(a, _)| *a == axis)
            .map(|(_, p)| p.mechanism.as_str())
    };
    let holds = |constraint: &Constraint| -> bool {
        match constraint {
            Constraint::Proposal { id } => chosen.iter().any(|(_, p)| p.id == *id),
            Constraint::Mechanism { axis, any_of } => {
                // An axis the request leaves to the base is the base mechanism.
                let mechanism = mechanism_on(*axis).unwrap_or(BASE_MECHANISM);
                any_of.iter().any(|m| m == mechanism)
            }
        }
    };
    let mut violated = Vec::new();
    for (axis, proposal) in chosen {
        for rule in catalog.rules_for(*axis, &proposal.mechanism) {
            let target = mechanism_on(rule.target_axis).unwrap_or(BASE_MECHANISM);
            let matched = rule.any_of.iter().any(|m| m == target);
            let violated_rule = match rule.kind {
                RuleKind::Requires => !matched,
                RuleKind::Excludes => matched,
            };
            if violated_rule {
                violated.push(ConstraintViolation {
                    proposal: proposal.id.clone(),
                    source: "catalog_rule".into(),
                    detail: format!(
                        "{} on {} {} {} on {} ({}); the tuple has {target}",
                        proposal.mechanism,
                        axis.word(),
                        match rule.kind {
                            RuleKind::Requires => "requires one of",
                            RuleKind::Excludes => "excludes",
                        },
                        rule.any_of.join("|"),
                        rule.target_axis.word(),
                        rule.rationale
                    ),
                });
            }
        }
        for constraint in &proposal.requires {
            if !holds(constraint) {
                violated.push(ConstraintViolation {
                    proposal: proposal.id.clone(),
                    source: "requires".into(),
                    detail: describe(constraint),
                });
            }
        }
        for constraint in &proposal.excludes {
            if holds(constraint) {
                violated.push(ConstraintViolation {
                    proposal: proposal.id.clone(),
                    source: "excludes".into(),
                    detail: describe(constraint),
                });
            }
        }
    }
    violated
}

fn describe(constraint: &Constraint) -> String {
    match constraint {
        Constraint::Proposal { id } => format!("proposal {id}"),
        Constraint::Mechanism { axis, any_of } => {
            format!("{} in {}", axis.word(), any_of.join("|"))
        }
    }
}

/// Applies the tuple's composition and operations to the base, recording them on `derivation`.
fn materialize(
    base_bytes: &[u8],
    chosen: &[(Axis, &Proposal)],
    derivation: &mut Derivation,
) -> Result<(Materialization, Vec<u8>)> {
    let mut working: Vec<u8> = base_bytes.to_vec();
    let mut operations: Vec<TransformOperation> = Vec::new();
    for (_, proposal) in chosen {
        match &proposal.construct {
            Construct::Base => {}
            Construct::Operations { operations: ops } => operations.extend(ops.iter().cloned()),
            Construct::Composition { document, children } => {
                let flattened = match flatten(document, children) {
                    Ok(flattened) => flattened,
                    Err(error) => {
                        return Ok((
                            Materialization::TransformRefused {
                                operation: None,
                                message: format!("composition {}: {error}", document.id.0),
                            },
                            Vec::new(),
                        ))
                    }
                };
                working = serde_json::to_vec_pretty(&flattened.package)
                    .map_err(|e| MantraError::Serialization(e.to_string()))?;
                derivation.composition = Some(flattened.record);
            }
        }
    }
    derivation.operations = operations.clone();
    let bytes = if operations.is_empty() {
        working
    } else {
        match apply_operations(&working, &operations, Gate::Load) {
            Ok(transformed) => {
                derivation.diff = Some(transformed.diff);
                transformed.bytes
            }
            Err(error) if error.is_no_op() => {
                return Ok((Materialization::NoOpTransform, Vec::new()));
            }
            Err(error) => {
                return Ok((
                    Materialization::TransformRefused {
                        operation: error.operation,
                        message: error.message,
                    },
                    Vec::new(),
                ));
            }
        }
    };
    let package: ModelPackage = serde_json::from_slice(&bytes).map_err(|e| {
        MantraError::Serialization(format!("a transformed package did not load: {e}"))
    })?;
    let semantic_hash = package.semantic_hash().ok();
    match package.compile() {
        Ok(plan) => Ok((
            Materialization::Compiled {
                semantic_hash: semantic_hash.ok_or_else(|| {
                    MantraError::Validation("a compiling package has no semantic hash".into())
                })?,
                compilation_notices: plan.compilation_notices(),
            },
            bytes,
        )),
        Err(error) => Ok((
            Materialization::DoesNotCompile {
                semantic_hash,
                error: error.to_string(),
            },
            bytes,
        )),
    }
}
