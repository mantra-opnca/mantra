//! The minimal lineage listing #274 requires (`mantra project lineage`): one revision, the
//! derivation edges into it and out of it with their capture, the analyses run on it with their
//! attempts, whether each analysis's view has been corrected, and the comparisons and decisions
//! that name those attempts. A comparison or decision is an assessment and is listed beside the
//! attempts, never as an ancestry edge. Like the run table it carries no time of its own.

use crate::comparison::Comparison;
use crate::correction::{corrections_by_superseded, latest_view};
use crate::decision::{Decision, Outcome};
use crate::layout::*;
use crate::manifests::ModelRevision;
use crate::provenance::{Capture, Derivation};
use crate::store::{Store, StoreError};
use mantra_interop::bundle::RunBundleStatus;
use mantra_jobs::JobState;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub const LINEAGE_SCHEMA: &str = "mantra.lineage/v1alpha1";

type Result<T> = std::result::Result<T, StoreError>;

/// A revision as the listing shows it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RevisionNode {
    pub revision_id: String,
    pub model_id: String,
    pub derivation: String,
    pub capture: Capture,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub names: Vec<String>,
    /// The build of a document that gave it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub built: Option<crate::built::BuildOrigin>,
}

/// One derivation edge: `revision` came from `source` by `relation`. `source` is a revision,
/// or an attempt for `initialized_from_attempt`, or an external digest for `imported_from`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Edge {
    pub revision: String,
    pub relation: String,
    pub source: String,
    pub capture: Capture,
    /// Steps from the listed revision.
    pub depth: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionMention {
    pub decision_id: String,
    pub comparison_id: String,
    /// `selected`, `not_selected`, `excluded` or `indeterminate`, for this attempt.
    pub standing: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AttemptNode {
    pub attempt_id: String,
    pub execution_state: JobState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scientific_status: Option<RunBundleStatus>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub names: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub comparisons: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub decisions: Vec<DecisionMention>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnalysisNode {
    pub analysis_id: String,
    pub command: String,
    pub view_id: String,
    /// The latest view through the corrections, where the analysis's view was corrected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view_corrected_to: Option<String>,
    pub attempts: Vec<AttemptNode>,
}

/// `mantra project lineage REF`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra lineage")]
pub struct Lineage {
    /// Always `mantra.lineage/v1alpha1`.
    pub schema_version: String,
    pub project_id: String,
    pub revision: RevisionNode,
    /// Edges walked back from the revision, breadth first.
    pub ancestors: Vec<Edge>,
    /// Edges into revisions derived from it, breadth first.
    pub descendants: Vec<Edge>,
    /// Every revision an edge names, by id.
    pub revisions: BTreeMap<String, RevisionNode>,
    pub analyses: Vec<AnalysisNode>,
}

/// The edges a derivation names, with the revision it belongs to.
fn edges_of(revision: &ModelRevision) -> Vec<(String, String)> {
    match &revision.derivation {
        Derivation::Created | Derivation::InspiredBy { .. } => Vec::new(),
        Derivation::TransformedFrom { source, .. } => {
            vec![("transformed_from".into(), source.clone())]
        }
        Derivation::ComposedFrom { sources, .. } => sources
            .iter()
            .map(|s| ("composed_from".to_string(), s.source.clone()))
            .collect(),
        Derivation::InitializedFrom { attempt, base, .. } => vec![
            ("initialized_from_base".into(), base.clone()),
            ("initialized_from_attempt".into(), attempt.clone()),
        ],
        Derivation::ImportedFrom { source_digest, .. } => {
            vec![("imported_from".into(), format!("sha256:{source_digest}"))]
        }
    }
}

/// The lineage of `revision_id`.
pub fn lineage(store: &Store, revision_id: &str) -> Result<Lineage> {
    let root = store.revision(revision_id)?;
    let refs = store.refs()?;
    let mut names: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (name, target) in &refs.refs {
        names
            .entry(target.id.clone())
            .or_default()
            .push(name.clone());
    }
    let all: BTreeMap<String, ModelRevision> = store
        .list_ids(REVISIONS_DIR)?
        .into_iter()
        .map(|id| store.revision(&id).map(|r| (id, r)))
        .collect::<Result<_>>()?;
    let attempts: Vec<_> = store
        .list_ids(ATTEMPTS_DIR)?
        .iter()
        .map(|id| store.attempt(id))
        .collect::<Result<_>>()?;
    let analyses: BTreeMap<String, _> = store
        .list_ids(ANALYSES_DIR)?
        .into_iter()
        .map(|id| store.analysis(&id).map(|a| (id, a)))
        .collect::<Result<_>>()?;
    let revision_of_attempt = |attempt_id: &str| -> Option<String> {
        attempts
            .iter()
            .find(|a| a.attempt_id == attempt_id)
            .and_then(|a| analyses.get(&a.analysis_id))
            .map(|a| a.model.clone())
    };
    let node = |revision: &ModelRevision| RevisionNode {
        revision_id: revision.revision_id.clone(),
        model_id: revision.model.model_id.clone(),
        derivation: revision.derivation.kind().to_string(),
        capture: revision.capture,
        note: revision.note.clone(),
        built: revision.built.clone(),
        names: names
            .get(&revision.revision_id)
            .cloned()
            .unwrap_or_default(),
    };
    let mut listed: BTreeMap<String, RevisionNode> = BTreeMap::new();

    // Ancestors.
    let mut ancestors = Vec::new();
    let mut queue = VecDeque::from([(root.revision_id.clone(), 0u32)]);
    let mut seen = BTreeSet::from([root.revision_id.clone()]);
    while let Some((id, depth)) = queue.pop_front() {
        let Some(revision) = all.get(&id) else {
            continue;
        };
        for (relation, source) in edges_of(revision) {
            ancestors.push(Edge {
                revision: id.clone(),
                relation: relation.clone(),
                source: source.clone(),
                capture: revision.capture,
                depth: depth + 1,
            });
            let next = if relation == "initialized_from_attempt" {
                revision_of_attempt(&source)
            } else if all.contains_key(&source) {
                Some(source)
            } else {
                None
            };
            if let Some(next) = next {
                if seen.insert(next.clone()) {
                    queue.push_back((next, depth + 1));
                }
            }
        }
        listed.insert(id.clone(), node(revision));
    }

    // Descendants: revisions whose edges name a listed revision or an attempt of one.
    let mut descendants = Vec::new();
    let mut queue = VecDeque::from([(root.revision_id.clone(), 0u32)]);
    let mut seen = BTreeSet::from([root.revision_id.clone()]);
    while let Some((id, depth)) = queue.pop_front() {
        for revision in all.values() {
            for (relation, source) in edges_of(revision) {
                let names_it = if relation == "initialized_from_attempt" {
                    revision_of_attempt(&source).as_deref() == Some(id.as_str())
                } else {
                    source == id
                };
                if !names_it {
                    continue;
                }
                descendants.push(Edge {
                    revision: revision.revision_id.clone(),
                    relation,
                    source: source.clone(),
                    capture: revision.capture,
                    depth: depth + 1,
                });
                listed.insert(revision.revision_id.clone(), node(revision));
                if seen.insert(revision.revision_id.clone()) {
                    queue.push_back((revision.revision_id.clone(), depth + 1));
                }
            }
        }
    }

    // Analyses of the revision, with their attempts and the assessments that name them.
    let corrections = corrections_by_superseded(store)?;
    let comparisons: Vec<Comparison> = store
        .list_ids(COMPARISONS_DIR)?
        .iter()
        .map(|id| store.comparison(id))
        .collect::<Result<_>>()?;
    let decisions: Vec<Decision> = store
        .list_ids(DECISIONS_DIR)?
        .iter()
        .map(|id| store.decision(id))
        .collect::<Result<_>>()?;
    let mut analysis_nodes = Vec::new();
    for analysis in analyses.values().filter(|a| a.model == root.revision_id) {
        let (chain, latest) = latest_view(&corrections, &analysis.data);
        let mut attempt_nodes = Vec::new();
        for attempt in attempts
            .iter()
            .filter(|a| a.analysis_id == analysis.analysis_id)
        {
            let id = &attempt.attempt_id;
            let compared: Vec<String> = comparisons
                .iter()
                .filter(|c| c.candidates.iter().any(|k| &k.attempt_id == id))
                .map(|c| c.comparison_id.clone())
                .collect();
            let mentions = decisions
                .iter()
                .filter(|d| d.candidates.iter().any(|k| k == id))
                .map(|d| DecisionMention {
                    decision_id: d.decision_id.clone(),
                    comparison_id: d.comparison.clone(),
                    standing: if d.exclusions.iter().any(|e| &e.attempt_id == id) {
                        "excluded".into()
                    } else {
                        match &d.outcome {
                            Outcome::Selected { attempt_id } if attempt_id == id => {
                                "selected".into()
                            }
                            Outcome::Selected { .. } => "not_selected".into(),
                            Outcome::Indeterminate => "indeterminate".into(),
                        }
                    },
                })
                .collect();
            attempt_nodes.push(AttemptNode {
                attempt_id: id.clone(),
                execution_state: attempt.execution.state,
                scientific_status: attempt.scientific_status,
                names: names.get(id).cloned().unwrap_or_default(),
                comparisons: compared,
                decisions: mentions,
            });
        }
        analysis_nodes.push(AnalysisNode {
            analysis_id: analysis.analysis_id.clone(),
            command: analysis.command.clone(),
            view_id: analysis.data.clone(),
            view_corrected_to: (!chain.is_empty()).then_some(latest),
            attempts: attempt_nodes,
        });
    }
    Ok(Lineage {
        schema_version: LINEAGE_SCHEMA.into(),
        project_id: store.project().project_id.clone(),
        revision: node(&root),
        ancestors,
        descendants,
        revisions: listed,
        analyses: analysis_nodes,
    })
}
