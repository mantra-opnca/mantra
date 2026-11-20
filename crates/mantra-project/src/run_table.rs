//! The run table (issue #290, Stage 2): one row per attempt of a project, in attempt-id order,
//! with what the attempt, its analysis and its run record say. It carries no time of its own
//! and nothing a reader computes, so its bytes are a function of the store: two readers of
//! one project produce the same table.

use crate::manifests::RefKind;
use crate::store::{PayloadState, Store, StoreError};
use mantra_interop::bundle::RunBundleStatus;
use mantra_jobs::JobState;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const RUN_TABLE_SCHEMA: &str = "mantra.run-table/v1alpha1";

/// What a fit's result reports, read from its `fit_estimates` artifact where it is present.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RunObjective {
    pub objective_name: String,
    pub objective: f64,
    pub converged: bool,
    pub stopped_at_noise_floor: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RunRow {
    pub attempt_id: String,
    pub analysis_id: String,
    pub fingerprint: String,
    pub command: String,
    pub revision_id: String,
    /// The names that point at the revision, sorted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub revision_names: Vec<String>,
    pub view_id: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub view_names: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attempt_names: Vec<String>,
    pub execution_state: JobState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scientific_status: Option<RunBundleStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Present for a fit whose estimates are present and parse; absent otherwise, with the
    /// reason in `result_note`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<RunObjective>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_note: Option<String>,
    pub warnings_count: u64,
    pub failures_count: u64,
}

/// `mantra project runs`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra run table")]
pub struct RunTable {
    /// Always `mantra.run-table/v1alpha1`.
    pub schema_version: String,
    pub project_id: String,
    pub rows: Vec<RunRow>,
}

/// Builds the table from every attempt of the store.
pub fn run_table(store: &Store) -> Result<RunTable, StoreError> {
    let refs = store.refs()?;
    let mut names: BTreeMap<(RefKind, &str), Vec<String>> = BTreeMap::new();
    for (name, target) in &refs.refs {
        names
            .entry((target.kind, target.id.as_str()))
            .or_default()
            .push(name.clone());
    }
    let names_of = |kind: RefKind, id: &str| -> Vec<String> {
        names.get(&(kind, id)).cloned().unwrap_or_default()
    };
    let mut rows = Vec::new();
    for attempt_id in store.list_ids(crate::layout::ATTEMPTS_DIR)? {
        let attempt = store.attempt(&attempt_id)?;
        let analysis = store.analysis(&attempt.analysis_id)?;
        let (result, result_note) = match &attempt.run_id {
            Some(run_id) if analysis.command == "fit" => match store.run(run_id) {
                // The run's one fit result, read as every reader of a fit reads it (issue
                // #339): a fit of any latent structure, or a stage that is a marginal fit; any
                // other stage has no row result and says why under its own objective's name.
                Ok(run) => match mantra_interop::bundle::the_fit_artifact(
                    &run.artifacts,
                    |a| &a.kind,
                    |a| &a.path,
                ) {
                    Ok(entry) => match store.payload_state(&entry.digest) {
                        PayloadState::Present => {
                            match store.read_object(&entry.digest).and_then(|bytes| {
                                mantra_fit::stage::FitDocument::from_json(&bytes).map_err(|e| {
                                    StoreError::Invalid(format!(
                                        "{} does not parse: {e}",
                                        entry.path
                                    ))
                                })
                            }) {
                                Ok(document) => match document.into_marginal_fit() {
                                    Ok(fit) => (
                                        Some(RunObjective {
                                            objective_name: fit.objective_name(),
                                            objective: fit.objective(),
                                            converged: fit.converged(),
                                            stopped_at_noise_floor: fit.stopped_at_noise_floor(),
                                        }),
                                        None,
                                    ),
                                    Err(refused) => {
                                        (None, Some(refused.describe("the run's result")))
                                    }
                                },
                                Err(e) => (None, Some(e.to_string())),
                            }
                        }
                        other => (None, Some(format!("{} is {}", entry.path, other.word()))),
                    },
                    Err(why) => (None, Some(format!("the run holds {why}"))),
                },
                Err(e) => (None, Some(e.to_string())),
            },
            Some(_) => (None, None),
            None => (None, Some("no result was recorded".into())),
        };
        rows.push(RunRow {
            attempt_names: names_of(RefKind::Attempt, &attempt.attempt_id),
            revision_names: names_of(RefKind::Revision, &analysis.model),
            view_names: names_of(RefKind::View, &analysis.data),
            attempt_id: attempt.attempt_id,
            analysis_id: attempt.analysis_id,
            fingerprint: attempt.fingerprint,
            command: analysis.command,
            revision_id: analysis.model,
            view_id: analysis.data,
            execution_state: attempt.execution.state,
            scientific_status: attempt.scientific_status,
            run_id: attempt.run_id,
            result,
            result_note,
            warnings_count: attempt.warnings_count,
            failures_count: attempt.failures_count,
        });
    }
    Ok(RunTable {
        schema_version: RUN_TABLE_SCHEMA.into(),
        project_id: store.project().project_id.clone(),
        rows,
    })
}
