//! Reading a candidate's trials into its ledger entry: the full-data fit through the project
//! comparison's own reader (`comparison::load_attempt`), so the gates read the values the
//! recorded comparison holds; the information criteria through `information_criteria`; the
//! held-out score from each fold's scoring evaluation. A trial that failed, was cancelled or left
//! no readable result leaves the candidate unscored, by name; nothing is invented for it.

use crate::request::{LoadedRequest, Metric, SampleSize};
use crate::selection::{EntryState, GateFacts};
use mantra_jobs::JobState;
use mantra_project::comparison::{
    self, check_values, event_counts, parameter_estimates, CheckValues, Standing,
};
use mantra_project::tuning::{
    MetricValue, TrialAttempt, TuningCandidate, TuningInventory, TUNING_ACTIVITY,
};
use mantra_project::{Attempt, Store};
use std::collections::BTreeMap;

/// What a candidate's trials gave.
#[derive(Debug, Clone)]
pub struct CandidateScore {
    pub state: EntryState,
    pub trials: Vec<TrialAttempt>,
    /// The full-data attempt the evidence is read from.
    pub full_attempt: Option<String>,
    pub objective_name: Option<String>,
    pub converged: Option<bool>,
    pub metric_values: BTreeMap<String, MetricValue>,
    /// The declared metrics that could not be computed, each with why.
    pub unscored: BTreeMap<String, String>,
    pub counted_coordinates: Vec<String>,
    pub check_values: Option<CheckValues>,
}

/// Every attempt of the project linked to `inventory`, by candidate key, in the order they were
/// started (an attempt id's timestamp breaks no tie the start time leaves).
pub fn linked_attempts(
    store: &Store,
    inventory: &str,
) -> Result<BTreeMap<String, Vec<Attempt>>, String> {
    let mut linked: BTreeMap<String, Vec<Attempt>> = BTreeMap::new();
    for id in store
        .list_ids(mantra_project::layout::ATTEMPTS_DIR)
        .map_err(|e| e.to_string())?
    {
        let attempt = store.attempt(&id).map_err(|e| e.to_string())?;
        if let Some(activity) = &attempt.activity {
            if activity.kind == TUNING_ACTIVITY && activity.record == inventory {
                linked
                    .entry(activity.member.clone())
                    .or_default()
                    .push(attempt);
            }
        }
    }
    for attempts in linked.values_mut() {
        attempts.sort_by(|a, b| {
            (a.execution.started_at.as_deref(), a.attempt_id.as_str())
                .cmp(&(b.execution.started_at.as_deref(), b.attempt_id.as_str()))
        });
    }
    Ok(linked)
}

/// The report's record of an attempt.
pub fn trial_of(attempt: &Attempt) -> TrialAttempt {
    let activity = attempt.activity.as_ref();
    TrialAttempt {
        attempt_id: attempt.attempt_id.clone(),
        role: activity.map(|a| a.role.clone()).unwrap_or_default(),
        fold: activity.and_then(|a| a.fold),
        state: attempt.execution.state,
        run_id: attempt.run_id.clone(),
        failure: attempt.failure.clone(),
        rerun_of: activity.and_then(|a| a.rerun_of.clone()),
    }
}

fn ended_with_result(attempt: &Attempt) -> bool {
    matches!(
        attempt.execution.state,
        JobState::Completed | JobState::Partial
    )
}

/// The attempt of a role (and fold) whose result is the sweep's evidence: the last of the sweep's
/// own trials that ended with a result, else the last of them, else none. A rerun
/// (`tune-rerun`, linked by `rerun_of`) is listed with its candidate but is never the sweep's
/// evidence: the report it was rerun from stands as it was.
pub fn evidence<'a>(attempts: &'a [Attempt], role: &str, fold: Option<u32>) -> Option<&'a Attempt> {
    let of_role: Vec<&Attempt> = attempts
        .iter()
        .filter(|a| {
            a.activity
                .as_ref()
                .is_some_and(|x| x.role == role && x.fold == fold && x.rerun_of.is_none())
        })
        .collect();
    of_role
        .iter()
        .rev()
        .find(|a| ended_with_result(a))
        .or(of_role.last())
        .copied()
}

/// Why an attempt ended without a result.
fn why_unscored(attempt: &Attempt, what: &str) -> String {
    format!(
        "{what} attempt {} {}{}",
        attempt.attempt_id,
        attempt.execution.state.word(),
        attempt
            .failure
            .as_ref()
            .map(|f| format!(": {f}"))
            .unwrap_or_default()
    )
}

/// Why an attempt that ended without a result left the candidate unscored.
fn unscored(attempt: &Attempt, what: &str) -> EntryState {
    let why = format!(
        "{what} attempt {} {}{}",
        attempt.attempt_id,
        attempt.execution.state.word(),
        attempt
            .failure
            .as_ref()
            .map(|f| format!(": {f}"))
            .unwrap_or_default()
    );
    if attempt.execution.state == JobState::Cancelled {
        EntryState::Cancelled(why)
    } else {
        EntryState::Failed(why)
    }
}

fn read_request_object(
    store: &Store,
    analysis: &mantra_project::Analysis,
    role: &str,
) -> Result<Option<Vec<u8>>, String> {
    analysis
        .requests
        .get(role)
        .map(|r| store.read_object(&r.digest).map_err(|e| e.to_string()))
        .transpose()
}

/// The held-out folds' summed score, or why there is none: a fold whose training or scoring
/// trial failed, was cancelled or did not run leaves the metric unscored, by name.
fn held_out_score(
    store: &Store,
    loaded: &LoadedRequest,
    inventory: &TuningInventory,
    attempts: &[Attempt],
) -> Result<Result<f64, String>, String> {
    let held = loaded
        .request
        .evaluation
        .held_out
        .as_ref()
        .expect("called with a held-out protocol");
    let folds = inventory.held_out.as_ref().map_or(0, |h| h.folds);
    let mut total = 0.0;
    for fold in 0..folds {
        let Some(train) = evidence(attempts, "train", Some(fold)) else {
            return Ok(Err(format!("held-out fold {fold}: no training fit ran")));
        };
        if !ended_with_result(train) {
            return Ok(Err(why_unscored(
                train,
                &format!("held-out fold {fold} training"),
            )));
        }
        let (converged, _) = mantra_project::transfer::fit_standing_of(store, &train.attempt_id)
            .map_err(|e| e.to_string())?;
        if !converged && !held.allow_unconverged_training {
            return Ok(Err(format!(
                "held-out fold {fold}: the training fit {} did not converge and the protocol \
                 scores only converged training fits",
                train.attempt_id
            )));
        }
        let Some(score) = evidence(attempts, "score", Some(fold)) else {
            return Ok(Err(format!(
                "held-out fold {fold}: no scoring evaluation ran"
            )));
        };
        if !ended_with_result(score) {
            return Ok(Err(why_unscored(
                score,
                &format!("held-out fold {fold} scoring"),
            )));
        }
        let run = store
            .run(score.run_id.as_deref().unwrap_or_default())
            .map_err(|e| e.to_string())?;
        let artifact = run
            .artifacts
            .iter()
            .find(|a| a.kind == "population_evaluation")
            .ok_or_else(|| format!("score attempt {} has no evaluation", score.attempt_id))?;
        let evaluation: serde_json::Value = serde_json::from_slice(
            &store
                .read_object(&artifact.digest)
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let failed = evaluation["failed_subjects"].as_u64().unwrap_or(0);
        if failed > 0 {
            return Ok(Err(format!(
                "held-out fold {fold}: {failed} held-out subjects failed in scoring attempt {}",
                score.attempt_id
            )));
        }
        match evaluation["objective"].as_f64() {
            Some(value) if value.is_finite() => total += value,
            _ => {
                return Ok(Err(format!(
                    "held-out fold {fold}: scoring attempt {} has no finite objective",
                    score.attempt_id
                )))
            }
        }
    }
    Ok(Ok(total))
}

/// Scores one candidate from its linked attempts; `None` where no full-data trial ran.
pub fn score(
    store: &Store,
    loaded: &LoadedRequest,
    inventory: &TuningInventory,
    _candidate: &TuningCandidate,
    attempts: &[Attempt],
) -> Result<Option<CandidateScore>, String> {
    let trials: Vec<TrialAttempt> = attempts.iter().map(trial_of).collect();
    let Some(full) = evidence(attempts, "full", None) else {
        return Ok(None);
    };
    let mut score = CandidateScore {
        state: EntryState::Failed(String::new()),
        trials,
        full_attempt: Some(full.attempt_id.clone()),
        objective_name: None,
        converged: None,
        metric_values: BTreeMap::new(),
        unscored: BTreeMap::new(),
        counted_coordinates: Vec::new(),
        check_values: None,
    };
    if !ended_with_result(full) {
        score.state = unscored(full, "the full-data");
        return Ok(Some(score));
    }
    let loaded_fit =
        comparison::load_attempt(store, &full.attempt_id).map_err(|e| e.to_string())?;
    let fit = match (&loaded_fit.candidate.standing, &loaded_fit.fit) {
        (Standing::Compared, Some(fit)) => fit,
        (Standing::Failed { reason } | Standing::Indeterminate { reason }, _) => {
            score.state = EntryState::Failed(format!(
                "the full-data attempt {} cannot be compared: {reason}",
                full.attempt_id
            ));
            return Ok(Some(score));
        }
        (Standing::Compared, None) => unreachable!("a compared candidate has its fit"),
    };
    let (declaration, _) = comparison::objective_declaration(fit);
    let audit_clear =
        comparison::audit(fit).is_some_and(|a| a.flagged.is_empty() && a.not_audited.is_empty());
    let facts = GateFacts {
        converged: fit.result.converged(),
        completed: loaded_fit.candidate.scientific_status
            == Some(mantra_interop::bundle::RunBundleStatus::Success),
        // A gate on a qualified report needs a report: a fit run without one is not qualified
        // (`AnyFitResult::uncertainty_qualified` alone is true where there is none).
        uncertainty_qualified: fit.result.uncertainty_counts().is_some()
            && fit.result.uncertainty_qualified(),
        audit_clear,
        objective_declaration: declaration.clone(),
    };
    score.objective_name = Some(declaration.clone());
    score.converged = Some(facts.converged);
    let counts = event_counts(&fit.events);
    score.check_values = Some(check_values(fit, &counts, &parameter_estimates(fit)));
    let objective = fit.result.objective();
    let mut metrics: BTreeMap<Metric, Result<f64, String>> = BTreeMap::new();
    let mut named = |metric: Metric, name: String, value: f64, unit: &str| {
        score.metric_values.insert(
            metric.word().to_string(),
            MetricValue {
                name,
                value,
                unit: unit.into(),
            },
        );
    };
    metrics.insert(Metric::Objective, Ok(objective));
    named(Metric::Objective, declaration.clone(), objective, "nats");
    let iterations = fit.result.iterations().len() as f64;
    metrics.insert(Metric::Iterations, Ok(iterations));
    named(
        Metric::Iterations,
        "iterations".into(),
        iterations,
        "iterations",
    );
    if let Some(criterion) = &loaded.request.evaluation.information_criterion {
        match mantra_project::information_criteria::refusal(&fit.result) {
            Some(why) => {
                metrics.insert(Metric::Aic, Err(why.clone()));
                metrics.insert(Metric::Bic, Err(why));
            }
            None => {
                let analysis = store
                    .analysis(&loaded_fit.candidate.analysis_id)
                    .map_err(|e| e.to_string())?;
                let run = store
                    .run(full.run_id.as_deref().unwrap_or_default())
                    .map_err(|e| e.to_string())?;
                let package = mantra_model::load_model_package(
                    &store
                        .read_object(&run.model.digest)
                        .map_err(|e| e.to_string())?,
                )
                .map_err(|e| e.to_string())?
                .package;
                let held = read_request_object(store, &analysis, "held_request")?
                    .map(|bytes| serde_json::from_slice(&bytes).map_err(|e| e.to_string()))
                    .transpose()?;
                let coordinates = mantra_project::information_criteria::estimated_coordinates(
                    &package,
                    held.as_ref(),
                )?;
                let k = coordinates.len();
                let n = match criterion.sample_size {
                    SampleSize::InformativeRecords => {
                        counts.observed + counts.censored + counts.aggregate
                    }
                    SampleSize::Subjects => counts.with_observations.len() as u64,
                };
                let aic = mantra_project::information_criteria::aic(objective, k);
                metrics.insert(Metric::Aic, Ok(aic));
                named(Metric::Aic, format!("aic({declaration})"), aic, "2 nats");
                match mantra_project::information_criteria::bic(objective, k, n) {
                    Ok(bic) => {
                        metrics.insert(Metric::Bic, Ok(bic));
                        named(Metric::Bic, format!("bic({declaration})"), bic, "2 nats");
                    }
                    Err(why) => {
                        metrics.insert(Metric::Bic, Err(why));
                    }
                }
                score.counted_coordinates = coordinates;
            }
        }
    }
    if let Some(held) = &loaded.request.evaluation.held_out {
        match held_out_score(store, loaded, inventory, attempts)? {
            Ok(value) => {
                metrics.insert(Metric::HeldOutObjective, Ok(value));
                named(
                    Metric::HeldOutObjective,
                    format!(
                        "held_out({}, {} folds)",
                        held.scoring.objective_name(),
                        held.folds
                    ),
                    value,
                    "nats",
                );
            }
            Err(why) => {
                metrics.insert(Metric::HeldOutObjective, Err(why));
            }
        }
    }
    for (metric, value) in &metrics {
        if let Err(why) = value {
            score
                .unscored
                .insert(metric.word().to_string(), why.clone());
        }
    }
    score.state = EntryState::Scored { facts, metrics };
    Ok(Some(score))
}
