//! Corrected data (issue #274, workflow 6). A correction is its own content-addressed record, a
//! view superseded by another with the reason, like a decision: the data artifacts and views
//! stay pure content, nothing is removed, and the evidence on the earlier cut keeps pointing at
//! it. The staleness report walks the corrections and, for each analysis on a superseded view,
//! recomputes the `afp1` fingerprint the same analysis has on the latest view through the one
//! fingerprint function, and finds whether an analysis with that fingerprint was run.

use crate::fingerprint::{analysis_fingerprint, ResolvedAnalysis};
use crate::identity::{content_id, IdKind};
use crate::layout::*;
use crate::manifests::{Agent, Analysis, DataView, ModelRevision};
use crate::store::{Store, StoreError};
use mantra_jobs::JobState;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const DATA_CORRECTION_SCHEMA: &str = "mantra.data-correction/v1alpha1";
pub const STALENESS_REPORT_SCHEMA: &str = "mantra.staleness-report/v1alpha1";

type Result<T> = std::result::Result<T, StoreError>;

/// `manifests/corrections/<id>.json`: view `supersedes` is corrected by view `by`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra data correction")]
pub struct DataCorrection {
    /// Always `mantra.data-correction/v1alpha1`.
    pub schema_version: String,
    /// `cor:<64 hex>`.
    pub correction_id: String,
    /// The view the correction replaces for new work.
    pub supersedes: String,
    /// The corrected view.
    pub by: String,
    /// What was wrong and what changed. Never empty.
    pub reason: String,
    /// RFC 3339 UTC.
    pub recorded_at: String,
    pub agent: Agent,
}

impl DataCorrection {
    pub fn computed_id(&self) -> std::result::Result<String, String> {
        content_id(IdKind::Correction, self)
    }

    pub fn with_id(mut self) -> std::result::Result<Self, String> {
        self.correction_id = self.computed_id()?;
        Ok(self)
    }

    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.schema_version != DATA_CORRECTION_SCHEMA {
            return Err(format!("correction schema `{}`", self.schema_version));
        }
        IdKind::Correction.validate(&self.correction_id)?;
        if self.computed_id()? != self.correction_id {
            return Err(format!(
                "correction id {} is not its content's id",
                self.correction_id
            ));
        }
        IdKind::View.validate(&self.supersedes)?;
        IdKind::View.validate(&self.by)?;
        if self.supersedes == self.by {
            return Err(format!("view {} cannot correct itself", self.by));
        }
        if self.reason.trim().is_empty() {
            return Err("a correction states its reason".into());
        }
        Ok(())
    }
}

/// Every correction of the store, by the view it supersedes.
pub fn corrections_by_superseded(store: &Store) -> Result<BTreeMap<String, DataCorrection>> {
    let mut map = BTreeMap::new();
    for id in store.list_ids(CORRECTIONS_DIR)? {
        let correction: DataCorrection = store.read_manifest(CORRECTIONS_DIR, &id)?;
        map.insert(correction.supersedes.clone(), correction);
    }
    Ok(map)
}

/// Follows the corrections from `view` to the latest view, returning the chain of correction
/// ids taken and that view.
pub fn latest_view(
    corrections: &BTreeMap<String, DataCorrection>,
    view: &str,
) -> (Vec<String>, String) {
    let mut chain = Vec::new();
    let mut current = view.to_string();
    let mut seen = BTreeSet::new();
    while let Some(correction) = corrections.get(&current) {
        if !seen.insert(current.clone()) {
            break;
        }
        chain.push(correction.correction_id.clone());
        current = correction.by.clone();
    }
    (chain, current)
}

/// Records that view `by` corrects view `supersedes`. Both views must be here; a view already
/// corrected, or a correction that closes a loop, is refused by name.
pub fn record_correction(
    store: &Store,
    supersedes: &str,
    by: &str,
    reason: &str,
    recorded_at: &str,
    agent: Agent,
) -> Result<DataCorrection> {
    for id in [supersedes, by] {
        store.view(id)?;
    }
    let existing = corrections_by_superseded(store)?;
    if let Some(earlier) = existing.get(supersedes) {
        return Err(StoreError::Invalid(format!(
            "view {supersedes} is already corrected by {} ({}); correct that view instead",
            earlier.by, earlier.correction_id
        )));
    }
    let (_, head) = latest_view(&existing, by);
    if head == supersedes {
        return Err(StoreError::Invalid(format!(
            "view {by} is itself corrected, through a chain, into {supersedes}; the correction \
             would close a loop"
        )));
    }
    let correction = DataCorrection {
        schema_version: DATA_CORRECTION_SCHEMA.into(),
        correction_id: String::new(),
        supersedes: supersedes.to_string(),
        by: by.to_string(),
        reason: reason.to_string(),
        recorded_at: recorded_at.to_string(),
        agent,
    }
    .with_id()
    .map_err(StoreError::Invalid)?;
    store.record_correction(&correction)?;
    Ok(correction)
}

/// An analysis's fingerprint on `view`: the inputs `register::record_analysis` resolved, with
/// the view and its effective events in place of the analysis's own.
pub fn fingerprint_on_view(store: &Store, analysis: &Analysis, view_id: &str) -> Result<String> {
    let revision = store.revision(&analysis.model)?;
    let view = store.view(view_id)?;
    let data = store.data(&view.source)?;
    let events_schema = data
        .events
        .as_ref()
        .map(|e| e.schema_version.clone())
        .ok_or_else(|| StoreError::Invalid(format!("view {view_id}'s source is not events")))?;
    let policy: serde_json::Value =
        serde_json::from_slice(&store.read_object(&analysis.runtime_policy)?)
            .map_err(|e| StoreError::Invalid(format!("runtime policy: {e}")))?;
    let resolved = ResolvedAnalysis {
        command: analysis.command.clone(),
        model_digest: revision.model.digest.clone(),
        model_semantic_hash: revision.model.semantic_hash.clone(),
        view_id: view.view_id.clone(),
        effective_events_digest: view.effective.digest.clone(),
        requests: analysis.requests.clone(),
        runtime_policy: policy,
        arguments: analysis.arguments.clone(),
        engine_version: analysis.engine_version.clone(),
        schema_versions: BTreeMap::from([
            ("model".to_string(), revision.model.schema_version.clone()),
            ("events".to_string(), events_schema),
        ]),
    };
    analysis_fingerprint(&resolved).map_err(StoreError::Invalid)
}

/// An attempt as the staleness report lists it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ListedAttempt {
    pub attempt_id: String,
    pub execution_state: JobState,
}

/// Where an analysis on a superseded view stands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum Recomputation {
    /// No analysis with the fingerprint on the latest view has been recorded.
    RequiresRecomputation,
    /// An analysis with that fingerprint is recorded but no attempt of it completed.
    Pending {
        analysis_id: String,
        attempts: Vec<ListedAttempt>,
    },
    /// An analysis with that fingerprint has a completed attempt.
    Recomputed {
        analysis_id: String,
        attempts: Vec<ListedAttempt>,
    },
    /// The analysis's own fingerprint could not be recomputed from the store, so no claim
    /// about the latest view is made.
    NotReproducible { reason: String },
}

/// One analysis on a superseded view.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StaleAnalysis {
    pub analysis_id: String,
    pub command: String,
    pub revision_id: String,
    pub view_id: String,
    pub fingerprint: String,
    /// The corrections followed, in order.
    pub corrections: Vec<String>,
    pub latest_view: String,
    /// The fingerprint the same analysis has on the latest view.
    pub fingerprint_on_latest: String,
    /// The attempts on the earlier cut. They are evidence on that cut and stay as they were.
    pub attempts: Vec<ListedAttempt>,
    pub recomputation: Recomputation,
}

/// A model made from data that has been corrected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StaleBuild {
    pub revision_id: String,
    pub build: String,
    pub recipe: String,
    /// The view of the events the recipe read.
    pub view_id: String,
    pub corrections: Vec<String>,
    pub latest_view_id: String,
    /// The revisions the same recipe made of the same model from the corrected events.
    pub rebuilt: Vec<String>,
}

/// The models a recipe made from events a correction superseded.
fn stale_builds(
    store: &Store,
    corrections: &BTreeMap<String, DataCorrection>,
) -> Result<Vec<StaleBuild>> {
    let views = store.list_ids(VIEWS_DIR)?;
    let views: Vec<DataView> = views
        .iter()
        .map(|id| store.view(id))
        .collect::<Result<_>>()?;
    let revisions = store.list_ids(REVISIONS_DIR)?;
    let revisions: Vec<ModelRevision> = revisions
        .iter()
        .map(|id| store.revision(id))
        .collect::<Result<_>>()?;
    let mut out = Vec::new();
    for revision in &revisions {
        let Some(built) = &revision.built else {
            continue;
        };
        let (Some(read), Some(recipe)) = (&built.construction_data, &built.recipe) else {
            continue;
        };
        for view in views.iter().filter(|v| v.effective.digest.hex == *read) {
            let (chain, latest) = latest_view(corrections, &view.view_id);
            if chain.is_empty() {
                continue;
            }
            let corrected = store.view(&latest)?.effective.digest.hex;
            let again = revisions.iter().filter(|r| {
                let data = r.built.as_ref().and_then(|b| b.construction_data.as_ref());
                data == Some(&corrected) && r.derivation.sources() == revision.derivation.sources()
            });
            out.push(StaleBuild {
                revision_id: revision.revision_id.clone(),
                build: built.build.clone(),
                recipe: recipe.clone(),
                view_id: view.view_id.clone(),
                corrections: chain,
                latest_view_id: latest,
                rebuilt: again.map(|r| r.revision_id.clone()).collect(),
            });
        }
    }
    Ok(out)
}

/// `mantra project stale`: every analysis whose view has been corrected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra staleness report")]
pub struct StalenessReport {
    /// Always `mantra.staleness-report/v1alpha1`.
    pub schema_version: String,
    pub project_id: String,
    pub corrections: Vec<DataCorrection>,
    pub analyses: Vec<StaleAnalysis>,
    /// The models a recipe made from data that has been corrected since (issue #503). A model is
    /// kept as it is: fitting it to the corrected data is one analysis, and building it again from
    /// them another.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub builds: Vec<StaleBuild>,
    /// `analyses`, `requires_recomputation`, `pending`, `recomputed`, `not_reproducible`, and
    /// `builds` where there is one.
    pub counts: BTreeMap<String, u64>,
}

fn attempts_of(store: &Store, analysis_id: &str) -> Result<Vec<ListedAttempt>> {
    let mut attempts = Vec::new();
    for id in store.list_ids(ATTEMPTS_DIR)? {
        let attempt = store.attempt(&id)?;
        if attempt.analysis_id == analysis_id {
            attempts.push(ListedAttempt {
                attempt_id: attempt.attempt_id,
                execution_state: attempt.execution.state,
            });
        }
    }
    Ok(attempts)
}

/// The staleness report of the store. It carries no time of its own, so it is a function of
/// the store.
pub fn staleness_report(store: &Store) -> Result<StalenessReport> {
    let corrections = corrections_by_superseded(store)?;
    let analyses: Vec<Analysis> = store
        .list_ids(ANALYSES_DIR)?
        .iter()
        .map(|id| store.analysis(id))
        .collect::<Result<_>>()?;
    let by_fingerprint: BTreeMap<&str, Vec<&Analysis>> =
        analyses.iter().fold(BTreeMap::new(), |mut map, a| {
            map.entry(a.fingerprint.as_str()).or_default().push(a);
            map
        });
    let mut stale = Vec::new();
    let mut counts: BTreeMap<String, u64> = BTreeMap::new();
    for analysis in &analyses {
        let (chain, latest) = latest_view(&corrections, &analysis.data);
        if chain.is_empty() {
            continue;
        }
        let attempts = attempts_of(store, &analysis.analysis_id)?;
        let (fingerprint_on_latest, recomputation) =
            match fingerprint_on_view(store, analysis, &analysis.data) {
                Ok(own) if own == analysis.fingerprint => {
                    let on_latest = fingerprint_on_view(store, analysis, &latest)?;
                    let recomputation = match by_fingerprint.get(on_latest.as_str()) {
                        None => Recomputation::RequiresRecomputation,
                        Some(found) => {
                            let mut best = None;
                            for candidate in found {
                                let listed = attempts_of(store, &candidate.analysis_id)?;
                                let completed = listed
                                    .iter()
                                    .any(|a| a.execution_state == JobState::Completed);
                                if completed || best.is_none() {
                                    best = Some((candidate.analysis_id.clone(), listed, completed));
                                }
                                if completed {
                                    break;
                                }
                            }
                            let (analysis_id, attempts, completed) = best.expect("found");
                            if completed {
                                Recomputation::Recomputed {
                                    analysis_id,
                                    attempts,
                                }
                            } else {
                                Recomputation::Pending {
                                    analysis_id,
                                    attempts,
                                }
                            }
                        }
                    };
                    (on_latest, recomputation)
                }
                Ok(own) => (
                    String::new(),
                    Recomputation::NotReproducible {
                        reason: format!(
                            "the recorded fingerprint {} is not the {own} its inputs give",
                            analysis.fingerprint
                        ),
                    },
                ),
                Err(error) => (
                    String::new(),
                    Recomputation::NotReproducible {
                        reason: error.to_string(),
                    },
                ),
            };
        let word = match &recomputation {
            Recomputation::RequiresRecomputation => "requires_recomputation",
            Recomputation::Pending { .. } => "pending",
            Recomputation::Recomputed { .. } => "recomputed",
            Recomputation::NotReproducible { .. } => "not_reproducible",
        };
        *counts.entry(word.into()).or_default() += 1;
        *counts.entry("analyses".into()).or_default() += 1;
        stale.push(StaleAnalysis {
            analysis_id: analysis.analysis_id.clone(),
            command: analysis.command.clone(),
            revision_id: analysis.model.clone(),
            view_id: analysis.data.clone(),
            fingerprint: analysis.fingerprint.clone(),
            corrections: chain,
            latest_view: latest,
            fingerprint_on_latest,
            attempts,
            recomputation,
        });
    }
    let builds = stale_builds(store, &corrections)?;
    if !builds.is_empty() {
        counts.insert("builds".into(), builds.len() as u64);
    }
    Ok(StalenessReport {
        schema_version: STALENESS_REPORT_SCHEMA.into(),
        project_id: store.project().project_id.clone(),
        corrections: corrections.into_values().collect(),
        analyses: stale,
        builds,
        counts,
    })
}
