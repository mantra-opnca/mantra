//! Warm starts by declared parameter transfer (issue #274, workflow 4; `initialized_from`). The
//! estimates of a completed fit attempt are written into the structure of a target revision,
//! by stable id with explicit renames, on the package's declared scale, and the result is a new
//! revision that records the attempt, the target it kept the structure of, every value it took,
//! what kept its declared value, what had no place, and the source's standing. A transfer is
//! neither structural descent from the source's model nor a prior.

use crate::authoring::revision_bytes;
use crate::manifests::ModelRevision;
use crate::provenance::{Capture, Derivation, ParameterTransfer, TransferSourceStatus};
use crate::register::{register_model, Recorder};
use crate::store::{PayloadState, Store, StoreError};
use mantra_fit::FitResult;
use mantra_interop::bundle::RunBundleStatus;
use mantra_jobs::JobState;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

type Result<T> = std::result::Result<T, StoreError>;

/// What to do with a target parameter the source does not have.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unmatched {
    KeepDeclared,
    Refuse,
}

impl Unmatched {
    pub fn word(self) -> &'static str {
        match self {
            Self::KeepDeclared => "keep_declared",
            Self::Refuse => "refuse",
        }
    }

    pub fn parse(word: &str) -> std::result::Result<Self, String> {
        match word {
            "keep_declared" | "keep-declared" => Ok(Self::KeepDeclared),
            "refuse" => Ok(Self::Refuse),
            other => Err(format!(
                "unmatched policy `{other}` is not keep_declared or refuse"
            )),
        }
    }
}

/// The declared transfer request.
#[derive(Debug, Clone)]
pub struct TransferRequest {
    /// Renames, source id to target id (parameters and random effects).
    pub mappings: BTreeMap<String, String>,
    /// Restricts the transfer to these target ids (parameters and `omega(ROW,COLUMN)` cells);
    /// every other target value keeps its declaration. None transfers everything that matches.
    pub only: Option<BTreeSet<String>>,
    pub unmatched: Unmatched,
    /// Accept a source fit that did not converge; recorded in the source status.
    pub allow_unconverged: bool,
}

fn invalid(message: impl Into<String>) -> StoreError {
    StoreError::Invalid(message.into())
}

/// An attempt's recorded fit estimates, with the SHA-256 (hex) of the artifact they were read
/// from: what a population search's seed taken from an attempt is checked against (issue #306).
/// The same rules as a transfer's source: a fit that wrote a result, not a failed one.
pub fn fit_estimates_of(store: &Store, attempt_id: &str) -> Result<(FitResult, String)> {
    let (result, _, digest) = source_fit(store, attempt_id)?;
    Ok((result, digest))
}

/// The fit result an attempt recorded, with its standing and its artifact's digest.
fn source_fit(
    store: &Store,
    attempt_id: &str,
) -> Result<(FitResult, TransferSourceStatus, String)> {
    let attempt = store.attempt(attempt_id)?;
    let analysis = store.analysis(&attempt.analysis_id)?;
    if analysis.command != "fit" {
        return Err(invalid(format!(
            "attempt {attempt_id} is a `{}`, not a fit; only a fit's estimates are transferred",
            analysis.command
        )));
    }
    // A partial attempt wrote a result that did not reach its stopping rule; the convergence
    // rule below and the request's declared policy decide whether it is a start.
    if !matches!(
        attempt.execution.state,
        JobState::Completed | JobState::Partial
    ) {
        return Err(invalid(format!(
            "attempt {attempt_id} is {}; a transfer takes a fit that wrote its result",
            attempt.execution.state.word()
        )));
    }
    if attempt.scientific_status == Some(RunBundleStatus::Failed) {
        return Err(invalid(format!(
            "attempt {attempt_id}'s result is failed; a failed fit is not a start"
        )));
    }
    let run_id = attempt
        .run_id
        .clone()
        .ok_or_else(|| invalid(format!("attempt {attempt_id} recorded no result")))?;
    let run = store.run(&run_id)?;
    let estimates = run
        .artifacts
        .iter()
        .find(|a| a.kind == "fit_estimates")
        .ok_or_else(|| invalid(format!("run {run_id} has no fit_estimates artifact")))?;
    if store.payload_state(&estimates.digest) != PayloadState::Present {
        return Err(invalid(format!(
            "{} of run {run_id} is {}",
            estimates.path,
            store.payload_state(&estimates.digest).word()
        )));
    }
    let result: FitResult = serde_json::from_slice(&store.read_object(&estimates.digest)?)
        .map_err(|e| {
            invalid(format!(
                "{} does not parse as a fit result: {e}",
                estimates.path
            ))
        })?;
    let status = TransferSourceStatus {
        execution: attempt.execution.state.word().to_string(),
        scientific_status: attempt
            .scientific_status
            .and_then(|s| serde_json::to_value(s).ok())
            .and_then(|v| v.as_str().map(String::from)),
        converged: result.converged,
        objective: result.population_evaluation.objective_name.clone(),
        conditional_hessian_flagged: result
            .conditional_hessian_audit
            .as_ref()
            .map(|a| a.flagged.len() as u64)
            .unwrap_or(0),
        accepted_unconverged: false,
    };
    Ok((result, status, estimates.digest.hex.clone()))
}

/// The covariance matrix a random-effect block declares, by its effects, as written or from its
/// factor.
fn block_covariance(block: &Value) -> Option<(Vec<String>, Vec<Vec<f64>>)> {
    let effects: Vec<String> = block["effects"]
        .as_array()?
        .iter()
        .filter_map(|e| e.as_str().map(String::from))
        .collect();
    // A block declared by its factor alone serializes an empty `covariance` beside it
    // (`RandomEffectBlock::covariance` defaults to empty): an empty matrix is no declaration.
    let read = |m: &Value| -> Option<Vec<Vec<f64>>> {
        let rows: Vec<Vec<f64>> = m
            .as_array()?
            .iter()
            .map(|row| row.as_array()?.iter().map(Value::as_f64).collect())
            .collect::<Option<_>>()?;
        (!rows.is_empty()).then_some(rows)
    };
    if let Some(matrix) = block.get("covariance").and_then(read) {
        return Some((effects, matrix));
    }
    let factor = block.get("covariance_cholesky").and_then(read)?;
    let n = factor.len();
    let mut matrix = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            matrix[i][j] = (0..n)
                .map(|k| {
                    factor[i].get(k).copied().unwrap_or(0.0)
                        * factor[j].get(k).copied().unwrap_or(0.0)
                })
                .sum();
        }
    }
    Some((effects, matrix))
}

fn cell_name(row: &str, column: &str) -> String {
    format!("omega({row},{column})")
}

/// Writes the estimates of fit attempt `attempt` into the structure of revision `target` under
/// `request` and records the result as `initialized_from` the attempt with `base` the target.
pub fn transfer_parameters(
    store: &Store,
    attempt: &str,
    target: &str,
    request: &TransferRequest,
    note: Option<String>,
    recorder: &Recorder,
) -> Result<ModelRevision> {
    // Holds off a collection until what this reads is named by what it writes.
    let _guard = store.publication_guard()?;
    let (result, mut status, _) = source_fit(store, attempt)?;
    if !result.converged {
        if !request.allow_unconverged {
            return Err(invalid(format!(
                "attempt {attempt}'s fit did not converge; a transfer from it is refused unless \
                 the request accepts an unconverged source"
            )));
        }
        status.accepted_unconverged = true;
    }
    let target_revision = store.revision(target)?;
    let mut document: Value = serde_json::to_value(
        mantra_model::load_model_package(&revision_bytes(store, &target_revision)?)
            .map_err(|e| invalid(format!("target {target}: {e}")))?
            .package,
    )
    .map_err(|e| invalid(e.to_string()))?;
    let source = serde_json::to_value(&result.model).map_err(|e| invalid(e.to_string()))?;
    // A renamed source goes to its target; an unrenamed source whose name is some mapping's
    // target has no place (the explicit rename wins) and is listed as not transferred.
    let mapped_targets: BTreeSet<&String> = request.mappings.values().collect();
    let to_target = |id: &str| -> Option<String> {
        match request.mappings.get(id) {
            Some(target) => Some(target.clone()),
            None if mapped_targets.contains(&id.to_string()) => None,
            None => Some(id.to_string()),
        }
    };
    let mut displaced: Vec<String> = Vec::new();
    let in_scope = |id: &str| request.only.as_ref().is_none_or(|only| only.contains(id));
    for (from, to) in &request.mappings {
        if from == to {
            return Err(invalid(format!("mapping {from}={to} renames nothing")));
        }
    }

    // Population parameters.
    let mut source_values: BTreeMap<String, f64> = BTreeMap::new();
    for parameter in source["parameters"].as_array().into_iter().flatten() {
        let (Some(id), Some(value)) = (parameter["id"].as_str(), parameter["value"].as_f64())
        else {
            continue;
        };
        match to_target(id) {
            Some(target) => {
                source_values.insert(target, value);
            }
            None => displaced.push(id.to_string()),
        }
    }
    let mut taken = BTreeMap::new();
    let mut kept = Vec::new();
    let mut used_sources: BTreeSet<String> = BTreeSet::new();
    for parameter in document["scientific_model"]["parameters"]
        .as_array_mut()
        .into_iter()
        .flatten()
    {
        let id = parameter["id"].as_str().unwrap_or_default().to_string();
        if !in_scope(&id) {
            continue;
        }
        match source_values.get(&id) {
            Some(value) => {
                parameter["value"] = json!(value);
                taken.insert(id.clone(), *value);
                used_sources.insert(id);
            }
            None => kept.push(id),
        }
    }

    // Covariance cells, by effect pair, where both effects are in one source block.
    let source_cells: BTreeMap<(String, String), f64> = source["random_effects"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(block_covariance)
        .flat_map(|(effects, matrix)| {
            let effects: Vec<Option<String>> = effects.iter().map(|e| to_target(e)).collect();
            let mut cells = Vec::new();
            for (i, a) in effects.iter().enumerate() {
                for (j, b) in effects.iter().enumerate() {
                    if let (Some(a), Some(b)) = (a, b) {
                        cells.push(((a.clone(), b.clone()), matrix[i][j]));
                    }
                }
            }
            cells
        })
        .collect();
    let mut used_cells: BTreeSet<(String, String)> = BTreeSet::new();
    for block in document["scientific_model"]["random_effects"]
        .as_array_mut()
        .into_iter()
        .flatten()
    {
        let block_id = block["id"].as_str().unwrap_or("?").to_string();
        let effects: Vec<String> = block["effects"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|e| e.as_str().map(String::from))
            .collect();
        // As above: a target block declared by its factor alone carries an empty `covariance`.
        let Some(matrix) = block
            .get_mut("covariance")
            .and_then(Value::as_array_mut)
            .filter(|matrix| !matrix.is_empty())
        else {
            if effects
                .iter()
                .any(|e| source_cells.contains_key(&(e.clone(), e.clone())))
            {
                return Err(invalid(format!(
                    "target block {block_id} is declared by its factor; a transfer writes \
                     covariance cells and does not refactor a declared factor"
                )));
            }
            continue;
        };
        for (i, a) in effects.iter().enumerate() {
            for (j, b) in effects.iter().enumerate() {
                if j < i {
                    continue;
                }
                let name = cell_name(a, b);
                if !in_scope(&name) {
                    continue;
                }
                match source_cells.get(&(a.clone(), b.clone())) {
                    Some(value) => {
                        matrix[i][j] = json!(value);
                        matrix[j][i] = json!(value);
                        taken.insert(name, *value);
                        used_cells.insert((a.clone(), b.clone()));
                    }
                    None => kept.push(name),
                }
            }
        }
    }
    if request.unmatched == Unmatched::Refuse && !kept.is_empty() {
        return Err(invalid(format!(
            "the source has no value for {}; the request refuses an unmatched parameter",
            kept.join(", ")
        )));
    }
    if taken.is_empty() {
        return Err(invalid(format!(
            "attempt {attempt} has no value for any parameter of {target}; nothing to transfer"
        )));
    }
    let mut not_transferred: Vec<String> = displaced;
    not_transferred.extend(
        source_values
            .keys()
            .filter(|id| !used_sources.contains(*id))
            .cloned(),
    );
    not_transferred.extend(
        source_cells
            .keys()
            .filter(|(a, b)| a <= b && !used_cells.contains(&(a.clone(), b.clone())))
            .filter(|(a, b)| !used_cells.contains(&(b.clone(), a.clone())))
            .map(|(a, b)| cell_name(a, b)),
    );
    let mut bytes = serde_json::to_vec_pretty(&document).map_err(|e| invalid(e.to_string()))?;
    bytes.push(b'\n');
    mantra_model::load_model_package(&bytes)
        .and_then(|loaded| loaded.package.compile())
        .map_err(|e| invalid(format!("the transferred package does not compile: {e}")))?;
    register_model(
        store,
        &bytes,
        Derivation::InitializedFrom {
            attempt: attempt.to_string(),
            base: target_revision.revision_id,
            transfer: ParameterTransfer {
                parameters: taken,
                mappings: request.mappings.clone(),
                chart: "declared".into(),
                unmatched: request.unmatched.word().into(),
                kept_declared: kept,
                not_transferred,
                source_status: Some(status),
            },
        },
        Capture::Recorded,
        note,
        recorder,
    )
}
