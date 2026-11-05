//! The one transfer of fitted estimates into a model package (issues #274, #305, #180): a source
//! fit's population parameters and covariance cells written into the structure of a target
//! package by stable id, with explicit renames, on the package's own declared scale. A project's
//! `initialized_from` revision (`mantra-project`'s `transfer.rs`) and a fit pipeline's stage
//! hand-over (`mantra-fit`'s `pipeline.rs`) both call [`transfer_estimates`]; neither copies a
//! chart vector, an optimizer state or anything else a source stage computed.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// What a parameter transfer took from a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterTransfer {
    /// Parameter ids of the new revision actually written, each with the value it took.
    /// A covariance cell is named `omega(ROW,COLUMN)` by its effect ids.
    pub parameters: BTreeMap<String, f64>,
    /// Values the target's parameter relations gave (issue #98): an auxiliary derived from the
    /// transferred dependents and sources, or a dependent written from its source and auxiliary.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub derived: BTreeMap<String, f64>,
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
    /// Why a stage-result source stopped (issue #305); absent for a marginal fit's estimates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminal_reason: Option<String>,
    /// Whether a stage-result source's point was a complete finite evaluation (issue #305).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finite_accepted_point: Option<bool>,
}

/// What to do with a target parameter the source does not have.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Unmatched {
    #[default]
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

/// Which values a transfer takes and how it names them.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EstimateTransferRequest {
    /// Renames, source id to target id (parameters and random effects).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mappings: BTreeMap<String, String>,
    /// Restricts the transfer to these target ids (parameters and `omega(ROW,COLUMN)` cells);
    /// every other target value keeps its declaration. None transfers everything that matches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub only: Option<BTreeSet<String>>,
    #[serde(default)]
    pub unmatched: Unmatched,
}

/// Why a transfer wrote nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EstimateTransferError {
    /// The request or the packages refuse it; the message says why.
    Invalid(String),
    /// The source has no value for any parameter of the target.
    NothingTaken,
}

/// What a transfer wrote.
#[derive(Debug, Clone, PartialEq)]
pub struct EstimateTransferOutcome {
    /// The target package with the transferred values, serialized as written, and compiling.
    pub bytes: Vec<u8>,
    pub parameters: BTreeMap<String, f64>,
    /// Values the target's parameter relations gave (issue #98).
    pub derived: BTreeMap<String, f64>,
    pub kept_declared: Vec<String>,
    pub not_transferred: Vec<String>,
}

impl EstimateTransferOutcome {
    /// The record of this transfer.
    pub fn record(
        &self,
        request: &EstimateTransferRequest,
        source_status: Option<TransferSourceStatus>,
    ) -> ParameterTransfer {
        ParameterTransfer {
            parameters: self.parameters.clone(),
            derived: self.derived.clone(),
            mappings: request.mappings.clone(),
            chart: "declared".into(),
            unmatched: request.unmatched.word().into(),
            kept_declared: self.kept_declared.clone(),
            not_transferred: self.not_transferred.clone(),
            source_status,
        }
    }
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

/// Writes the estimates of `source` (a serialized `ScientificModel`) into `document` (a
/// serialized model package) under `request`: every population parameter by id after renames,
/// and every covariance cell by its pair of effect ids where both are in one source block, on
/// the package's declared scale. The result must compile.
pub fn transfer_estimates(
    source: &Value,
    mut document: Value,
    request: &EstimateTransferRequest,
) -> std::result::Result<EstimateTransferOutcome, EstimateTransferError> {
    let invalid = |message: String| EstimateTransferError::Invalid(message);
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
    // A target's parameter relations (issue #98) are completed from what was written: an
    // auxiliary the source has no value for is derived, a dependent it has none for is written.
    let mut derived: BTreeMap<String, f64> = BTreeMap::new();
    if document["scientific_model"]
        .get("parameter_relations")
        .and_then(Value::as_array)
        .is_some_and(|relations| !relations.is_empty())
    {
        let mut model: crate::ScientificModel =
            serde_json::from_value(document["scientific_model"].clone())
                .map_err(|e| invalid(format!("the target package does not load: {e}")))?;
        let supplied: BTreeSet<mantra_types::SemanticId> = taken
            .keys()
            .map(|id| mantra_types::SemanticId(id.clone()))
            .collect();
        let written = crate::parameter_relations::complete_after_transfer(&mut model, &supplied)
            .map_err(|e| invalid(e.to_string()))?;
        for parameter in document["scientific_model"]["parameters"]
            .as_array_mut()
            .into_iter()
            .flatten()
        {
            let id = parameter["id"].as_str().unwrap_or_default().to_string();
            if let Some(value) = written.get(&mantra_types::SemanticId(id.clone())) {
                parameter["value"] = json!(value);
                kept.retain(|k| *k != id);
                derived.insert(id, *value);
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
        return Err(EstimateTransferError::NothingTaken);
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
    crate::load_model_package(&bytes)
        .and_then(|loaded| loaded.package.compile())
        .map_err(|e| invalid(format!("the transferred package does not compile: {e}")))?;
    Ok(EstimateTransferOutcome {
        bytes,
        parameters: taken,
        derived,
        kept_declared: kept,
        not_transferred,
    })
}
