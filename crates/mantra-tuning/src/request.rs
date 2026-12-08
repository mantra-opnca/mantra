//! `mantra.tuning-request/v1alpha1`: what a sweep pins before anything runs. A request names its
//! base revision, view and analysis by id and digest, its axes and their typed values, its
//! cross-axis exclusions, its scoring protocol, its selection rule and its stopping rule and
//! budget; its `runtime` part (the number of trials in flight) is execution metadata and is not
//! part of the request's hash.

use crate::targets::{Target, TypedValue};
use mantra_authoring::TransformOperation;
use mantra_model::MarginalApproximation;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub const TUNING_REQUEST_SCHEMA: &str = "mantra.tuning-request/v1alpha1";

/// The stream a sweep's fold draw is keyed by.
pub const FOLD_STREAM: &str = "tuning.fold_assignment";

/// A request document passed by its role, as a file beside the request pinned by digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RequestFile {
    /// A file name beside the tuning request.
    pub file: String,
    /// The SHA-256 of its bytes, lowercase hex.
    pub sha256: String,
}

/// The base analysis every candidate varies.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BaseAnalysis {
    /// `fit` in this version.
    pub command: String,
    /// The command's flags as written on a command line.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arguments: Vec<String>,
    /// Request documents by role (the flag that passes them, `held_request`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub requests: BTreeMap<String, RequestFile>,
}

/// What every candidate starts from, by id.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BaseDeclaration {
    /// `rev:<64 hex>`.
    pub revision: String,
    /// `view:<64 hex>`.
    pub view: String,
    pub analysis: BaseAnalysis,
}

/// One declared value of an axis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AxisValue {
    pub id: String,
    /// A `model` value's typed authoring operations, applied after the earlier model axes'
    /// operations; none is the base model.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operations: Vec<TransformOperation>,
    /// A `fit.*` or `runtime.*` value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<serde_json::Value>,
}

/// One axis: a target and its values, in the order they are enumerated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Axis {
    pub id: String,
    /// `model`, `fit.<field>` or `runtime.<flag>` (`targets::supported_targets`).
    pub target: String,
    pub values: Vec<AxisValue>,
}

/// A declared cross-axis exclusion: a tuple taking every listed value is infeasible, with the
/// reason.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Exclusion {
    /// Axis id to value id.
    pub when: BTreeMap<String, String>,
    pub reason: String,
}

/// The leave-subjects-out protocol: every candidate trained on each fold's complement and its
/// held-out subjects scored under one declared law.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldOutProtocol {
    pub folds: u32,
    /// The law every candidate's held-out data is scored under: the common quantity.
    #[serde(default)]
    pub scoring: MarginalApproximation,
    /// Whether a training fit that did not converge may still be scored (its transfer then says
    /// so); `false` leaves such a candidate unscored.
    #[serde(default)]
    pub allow_unconverged_training: bool,
}

/// The `n` of an information criterion's `k ln n`: declared, never defaulted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SampleSize {
    /// Every record with a likelihood term: observed, censored and aggregate records.
    InformativeRecords,
    /// The subjects with at least one informative record.
    Subjects,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InformationCriterion {
    pub sample_size: SampleSize,
}

/// The scoring protocol, pinned before any score is known.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Evaluation {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out: Option<HeldOutProtocol>,
    /// Required where `aic` or `bic` is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub information_criterion: Option<InformationCriterion>,
}

/// A quantity a candidate is scored by.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Metric {
    /// The full-data fit's objective, by its name, in nats.
    Objective,
    /// `2 NLL + 2 k`.
    Aic,
    /// `2 NLL + k ln n`.
    Bic,
    /// The held-out folds' scored objectives, summed, in nats.
    HeldOutObjective,
    /// The full-data fit's iterations: a deterministic cost, read only by a constraint or an
    /// order after an accuracy constraint.
    Iterations,
}

impl Metric {
    pub fn word(self) -> &'static str {
        match self {
            Self::Objective => "objective",
            Self::Aic => "aic",
            Self::Bic => "bic",
            Self::HeldOutObjective => "held_out_objective",
            Self::Iterations => "iterations",
        }
    }

    /// Whether the metric is the fit objective's value or a function of it, ranked only where
    /// the objectives may be ranked together.
    pub fn reads_fit_objective(self) -> bool {
        matches!(self, Self::Objective | Self::Aic | Self::Bic)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    Minimize,
    Maximize,
}

/// One key of a lexicographic order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OrderKey {
    pub metric: Metric,
    pub direction: Direction,
}

/// A candidate's metric within `within` of the best eligible candidate's.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricConstraint {
    pub metric: Metric,
    pub within: f64,
}

/// What a candidate must show before it is ranked. Every gate is declared, none defaulted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Gates {
    /// The full-data fit converged.
    pub converged: bool,
    /// The full-data fit's result is `success`, not `partial`.
    pub completed: bool,
    /// Its uncertainty report is qualified.
    pub uncertainty_qualified: bool,
    /// Its conditional-Hessian audit flagged no block.
    pub conditional_hessian_audit_clear: bool,
    /// Only candidates whose objective declaration is this one are ranked (the others are
    /// ineligible by name): how a sweep that mixes objectives ranks one of them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_class: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TieBreak {
    /// The tied candidate first in canonical order is selected.
    CanonicalOrder,
    /// A tie selects nothing.
    Indeterminate,
}

/// When two candidates tie, and what a tie does.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TieRule {
    /// Per metric, the absolute difference within which two values tie; absent is exact
    /// equality.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tolerance: BTreeMap<Metric, f64>,
    pub rule: TieBreak,
}

/// The selection rule, frozen in the request before any score is known.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SelectionRule {
    pub gates: Gates,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<MetricConstraint>,
    /// A lexicographic order: the first key decides, the next breaks its ties.
    pub order: Vec<OrderKey>,
    pub ties: TieRule,
}

/// A declared rule that stops a sweep on completed evidence in canonical order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StoppingRule {
    /// Stop once `patience` consecutive candidates, in canonical order, are scored without
    /// improving the best eligible value of `metric` under the order's direction for it.
    NoImprovement { metric: Metric, patience: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    /// At most this many candidates are run, in canonical order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_candidates_run: Option<u64>,
}

/// Execution metadata: never part of the request's hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TuningRuntime {
    /// How many trial jobs may run at once.
    pub concurrency: usize,
}

impl Default for TuningRuntime {
    fn default() -> Self {
        Self { concurrency: 1 }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra tuning request")]
pub struct TuningRequest {
    /// Always `mantra.tuning-request/v1alpha1`.
    pub schema_version: String,
    pub base: BaseDeclaration,
    /// In enumeration order: the last axis varies fastest.
    pub axes: Vec<Axis>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<Exclusion>,
    /// The most tuples the request may enumerate; a larger product is refused.
    pub max_candidates: u64,
    #[serde(default)]
    pub evaluation: Evaluation,
    pub selection: SelectionRule,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopping: Option<StoppingRule>,
    #[serde(default)]
    pub budget: Budget,
    /// The seed of every keyed draw (the fold assignment).
    pub seed: u64,
    #[serde(default)]
    pub runtime: TuningRuntime,
}

/// A request with its typed axes and its base request documents read and checked.
#[derive(Debug, Clone)]
pub struct LoadedRequest {
    pub request: TuningRequest,
    /// The request file's bytes, recorded as an object.
    pub bytes: Vec<u8>,
    /// The canonical SHA-256 of the request without `runtime`.
    pub hash: String,
    /// Each axis's target and typed values, in declared order.
    pub axes: Vec<(Target, Vec<TypedValue>)>,
    /// The base analysis's request documents by role.
    pub base_requests: BTreeMap<String, Vec<u8>>,
}

impl LoadedRequest {
    /// Whether any axis sets a fit setting.
    pub fn has_fit_axis(&self) -> bool {
        self.axes
            .iter()
            .any(|(target, _)| matches!(target, Target::Fit(_)))
    }

    /// The metrics the rule reads.
    pub fn metrics(&self) -> BTreeSet<Metric> {
        let rule = &self.request.selection;
        let mut metrics: BTreeSet<Metric> = rule.order.iter().map(|k| k.metric).collect();
        metrics.extend(rule.constraints.iter().map(|c| c.metric));
        if let Some(StoppingRule::NoImprovement { metric, .. }) = self.request.stopping {
            metrics.insert(metric);
        }
        metrics
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    mantra_project::Digest::of_bytes(bytes).hex
}

/// Reads and validates a request file and the base request documents beside it.
pub fn load_request(path: &Path) -> Result<LoadedRequest, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let directory = path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    load_request_bytes(bytes, &|file| {
        std::fs::read(directory.join(file)).map_err(|e| format!("read {file}: {e}"))
    })
}

/// [`load_request`] with the request's bytes in hand and its request documents read by name.
pub fn load_request_bytes(
    bytes: Vec<u8>,
    read: &dyn Fn(&str) -> Result<Vec<u8>, String>,
) -> Result<LoadedRequest, String> {
    let request: TuningRequest =
        serde_json::from_slice(&bytes).map_err(|e| format!("the tuning request: {e}"))?;
    let axes = validate(&request)?;
    let mut base_requests = BTreeMap::new();
    for (role, file) in &request.base.analysis.requests {
        let document = read(&file.file)?;
        let digest = sha256_hex(&document);
        if digest != file.sha256 {
            return Err(format!(
                "base request `{role}` ({}) hashes to {digest}, not the pinned {}",
                file.file, file.sha256
            ));
        }
        base_requests.insert(role.clone(), document);
    }
    let hash = request_hash(&request)?;
    Ok(LoadedRequest {
        request,
        bytes,
        hash,
        axes,
        base_requests,
    })
}

/// The canonical SHA-256 of the request without its runtime part: the concurrency, and the base
/// analysis's thread and lane flags, which never change a result and are left out of every
/// analysis fingerprint (`docs/project-contract.md` section 6).
pub fn request_hash(request: &TuningRequest) -> Result<String, String> {
    let mut request = request.clone();
    request.base.analysis.arguments = without_runtime_flags(&request.base.analysis.arguments);
    let mut value = serde_json::to_value(&request).map_err(|e| e.to_string())?;
    if let Some(object) = value.as_object_mut() {
        object.remove("runtime");
    }
    mantra_project::identity::canonical_sha256(&value)
}

/// `arguments` without `--threads N` and `--lanes N` (or their `=` forms).
fn without_runtime_flags(arguments: &[String]) -> Vec<String> {
    let mut kept = Vec::new();
    let mut skip = false;
    for argument in arguments {
        if skip {
            skip = false;
            continue;
        }
        match argument.as_str() {
            "--threads" | "--lanes" => skip = true,
            a if a.starts_with("--threads=") || a.starts_with("--lanes=") => {}
            _ => kept.push(argument.clone()),
        }
    }
    kept
}

/// The request a frozen inventory was made from, read back from the store: the request object
/// it pins, and each base request document through the digest its first candidate's analysis
/// recorded (the same bytes, published when the inventory was frozen).
pub fn load_frozen(
    store: &mantra_project::Store,
    inventory: &mantra_project::tuning::TuningInventory,
) -> Result<LoadedRequest, String> {
    let bytes = store
        .read_object(&inventory.request)
        .map_err(|e| format!("the inventory's request: {e}"))?;
    let request: TuningRequest =
        serde_json::from_slice(&bytes).map_err(|e| format!("the inventory's request: {e}"))?;
    let analysis = match inventory.candidates.first() {
        Some(candidate) => Some(
            store
                .analysis(&candidate.analysis_id)
                .map_err(|e| e.to_string())?,
        ),
        None => None,
    };
    let files = request.base.analysis.requests.clone();
    load_request_bytes(bytes, &|file| {
        let role = files
            .iter()
            .find(|(_, f)| f.file == file)
            .map(|(role, _)| role.clone())
            .ok_or_else(|| format!("no base request is the file {file}"))?;
        let digest = analysis
            .as_ref()
            .and_then(|a| a.requests.get(&role))
            .map(|r| r.digest.clone())
            .ok_or_else(|| format!("the base request `{role}` was not recorded"))?;
        store.read_object(&digest).map_err(|e| e.to_string())
    })
}

/// The request roles a sweep that sets fit settings cannot fold into one stage request: each
/// sets a part of the fit configuration from its own document.
const UNFOLDED_FIT_REQUESTS: [&str; 5] = [
    "search_request",
    "group_lasso_request",
    "fisher_rao_request",
    "its_request",
    "population_prior",
];

/// Checks the request's structure and types every axis value: everything that needs neither
/// the store nor the data. Returns the typed axes.
pub fn validate(request: &TuningRequest) -> Result<Vec<(Target, Vec<TypedValue>)>, String> {
    if request.schema_version != TUNING_REQUEST_SCHEMA {
        return Err(format!(
            "a tuning request is {TUNING_REQUEST_SCHEMA}, not {}",
            request.schema_version
        ));
    }
    if request.base.analysis.command != "fit" {
        return Err(format!(
            "a sweep varies a `fit` analysis in this version, not `{}`",
            request.base.analysis.command
        ));
    }
    if request.axes.is_empty() {
        return Err("a sweep declares at least one axis".into());
    }
    let mut axis_ids = BTreeSet::new();
    let mut typed = Vec::new();
    let mut tuples: u64 = 1;
    let mut runtime_flags = BTreeSet::new();
    for axis in &request.axes {
        if axis.id.trim().is_empty() || !axis_ids.insert(axis.id.as_str()) {
            return Err(format!("axis id `{}` is empty or repeated", axis.id));
        }
        let target = Target::parse(&axis.target).map_err(|e| format!("axis {}: {e}", axis.id))?;
        if target != Target::Model && typed.iter().any(|(t, _)| *t == target) {
            return Err(format!(
                "axis {}: {} is set by another axis",
                axis.id, axis.target
            ));
        }
        if let Target::Runtime(flag) = target {
            runtime_flags.insert(flag.flag());
        }
        if axis.values.is_empty() {
            return Err(format!("axis {} declares no value", axis.id));
        }
        let mut value_ids = BTreeSet::new();
        let mut values = Vec::new();
        for value in &axis.values {
            if value.id.trim().is_empty() || !value_ids.insert(value.id.as_str()) {
                return Err(format!(
                    "axis {}: value id `{}` is empty or repeated",
                    axis.id, value.id
                ));
            }
            values.push(
                TypedValue::parse(target, &value.operations, value.value.as_ref())
                    .map_err(|e| format!("axis {} value {}: {e}", axis.id, value.id))?,
            );
        }
        tuples = tuples.saturating_mul(axis.values.len() as u64);
        typed.push((target, values));
    }
    if tuples > request.max_candidates {
        return Err(format!(
            "the axes enumerate {tuples} tuples, more than max_candidates {}",
            request.max_candidates
        ));
    }
    for exclusion in &request.constraints {
        if exclusion.when.is_empty() || exclusion.reason.trim().is_empty() {
            return Err("an exclusion names at least one axis value and a reason".into());
        }
        for (axis_id, value_id) in &exclusion.when {
            let axis = request
                .axes
                .iter()
                .find(|a| &a.id == axis_id)
                .ok_or_else(|| format!("an exclusion names no axis `{axis_id}`"))?;
            if !axis.values.iter().any(|v| &v.id == value_id) {
                return Err(format!(
                    "an exclusion names no value `{value_id}` of axis {axis_id}"
                ));
            }
        }
    }
    let base = &request.base.analysis;
    for flag in &base.arguments {
        let name = flag.split('=').next().unwrap_or(flag);
        if runtime_flags.contains(name) {
            return Err(format!(
                "the base analysis sets {name}, which an axis sets: declare the base's value as one of the axis's values"
            ));
        }
        if matches!(
            name,
            "--bundle" | "--output" | "--record-run" | "--attempt" | "--overwrite"
        ) {
            return Err(format!(
                "the base analysis carries no `{name}`: the sweep decides where results go"
            ));
        }
    }
    let has_fit_axis = typed.iter().any(|(t, _)| matches!(t, Target::Fit(_)));
    if has_fit_axis {
        for role in UNFOLDED_FIT_REQUESTS {
            if base.requests.contains_key(role) {
                return Err(format!(
                    "the base analysis passes a `{role}`, which sets part of the fit \
                     configuration a fit axis would replace; this version does not sweep fit \
                     settings beside it"
                ));
            }
        }
    }
    for (role, file) in &base.requests {
        if file.file.contains(['/', '\\']) || file.file.starts_with('.') {
            return Err(format!(
                "base request {role} `{}` is a file name beside the request",
                file.file
            ));
        }
    }
    validate_rule(request)
        .map(|()| typed)
        .map_err(|e| format!("selection: {e}"))
}

fn validate_rule(request: &TuningRequest) -> Result<(), String> {
    let rule = &request.selection;
    if rule.order.is_empty() {
        return Err("the order names at least one metric".into());
    }
    let mut metrics: Vec<Metric> = rule.order.iter().map(|k| k.metric).collect();
    metrics.extend(rule.constraints.iter().map(|c| c.metric));
    if let Some(StoppingRule::NoImprovement { metric, patience }) = request.stopping {
        if patience == 0 {
            return Err("a no-improvement rule's patience is at least one".into());
        }
        if !rule.order.iter().any(|k| k.metric == metric) {
            return Err(format!(
                "the stopping rule reads {}, which the order does not rank",
                metric.word()
            ));
        }
        metrics.push(metric);
    }
    for metric in &metrics {
        match metric {
            Metric::HeldOutObjective if request.evaluation.held_out.is_none() => {
                return Err("held_out_objective needs a declared held_out protocol".into())
            }
            Metric::Aic | Metric::Bic if request.evaluation.information_criterion.is_none() => {
                return Err(format!(
                    "{} needs a declared information_criterion and its sample size",
                    metric.word()
                ))
            }
            _ => {}
        }
    }
    if rule.order.first().map(|k| k.metric) == Some(Metric::Iterations)
        && !rule
            .constraints
            .iter()
            .any(|c| c.metric != Metric::Iterations)
    {
        return Err(
            "iterations is a cost: it orders candidates only after a constraint on an accuracy \
             metric has kept the ones that agree"
                .into(),
        );
    }
    for constraint in &rule.constraints {
        if !(constraint.within.is_finite() && constraint.within >= 0.0) {
            return Err(format!(
                "a constraint on {} is within a finite non-negative amount",
                constraint.metric.word()
            ));
        }
    }
    for (metric, tolerance) in &rule.ties.tolerance {
        if !(tolerance.is_finite() && *tolerance >= 0.0) {
            return Err(format!(
                "the tie tolerance of {} is finite and non-negative",
                metric.word()
            ));
        }
    }
    if let Some(held) = &request.evaluation.held_out {
        if held.folds < 2 {
            return Err("a held-out protocol has at least two folds".into());
        }
    }
    if request.runtime.concurrency == 0 {
        return Err("runtime.concurrency is at least one".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn request(arguments: &[&str], concurrency: usize) -> TuningRequest {
        serde_json::from_value(json!({
            "schema_version": TUNING_REQUEST_SCHEMA,
            "base": {"revision": "rev:x", "view": "view:y",
                     "analysis": {"command": "fit", "arguments": arguments}},
            "axes": [{"id": "optimizer", "target": "fit.optimizer",
                      "values": [{"id": "rtr", "value": "rtr"}, {"id": "bfgs", "value": "bfgs"}]}],
            "max_candidates": 2,
            "selection": {"gates": {"converged": true, "completed": false,
                                    "uncertainty_qualified": false,
                                    "conditional_hessian_audit_clear": false},
                          "order": [{"metric": "objective", "direction": "minimize"}],
                          "ties": {"rule": "canonical_order"}},
            "seed": 1,
            "runtime": {"concurrency": concurrency}
        }))
        .unwrap()
    }

    #[test]
    fn execution_metadata_never_moves_the_request_hash() {
        let a = request_hash(&request(&["--max-iterations", "9", "--threads", "2"], 3)).unwrap();
        let b = request_hash(&request(&["--threads=8", "--max-iterations", "9"], 1)).unwrap();
        let c = request_hash(&request(&["--max-iterations", "9", "--lanes", "4"], 2)).unwrap();
        assert_eq!(a, b);
        assert_eq!(a, c);
        let d = request_hash(&request(&["--max-iterations", "10"], 3)).unwrap();
        assert_ne!(a, d, "an analysis flag moves it");
    }

    #[test]
    fn a_request_is_validated_before_anything_reads_the_store() {
        let mut bad = request(&[], 1);
        bad.base.analysis.command = "simulate".into();
        assert!(validate(&bad).unwrap_err().contains("`fit` analysis"));
        let mut bad = request(&[], 1);
        bad.max_candidates = 1;
        assert!(validate(&bad).unwrap_err().contains("max_candidates"));
        let mut bad = request(&[], 1);
        bad.selection.order[0].metric = Metric::HeldOutObjective;
        assert!(validate(&bad).unwrap_err().contains("held_out"));
        let mut bad = request(&[], 1);
        bad.selection.order[0].metric = Metric::Bic;
        assert!(validate(&bad)
            .unwrap_err()
            .contains("information_criterion"));
        let mut bad = request(&[], 1);
        bad.selection.order[0].metric = Metric::Iterations;
        assert!(validate(&bad).unwrap_err().contains("cost"));
        let mut bad = request(&["--bundle", "x"], 1);
        bad.axes[0].values[1].id = "rtr".into();
        assert!(validate(&bad).unwrap_err().contains("repeated"));
        let bad = request(&["--bundle", "x"], 1);
        assert!(validate(&bad).unwrap_err().contains("--bundle"));
        let mut bad = request(&[], 1);
        bad.base.analysis.requests.insert(
            "population_prior".into(),
            RequestFile {
                file: "prior.json".into(),
                sha256: "0".repeat(64),
            },
        );
        assert!(validate(&bad).unwrap_err().contains("population_prior"));
        let mut bad = request(&[], 0);
        bad.runtime.concurrency = 0;
        assert!(validate(&bad).unwrap_err().contains("concurrency"));
        let mut bad = request(&[], 1);
        bad.constraints.push(Exclusion {
            when: [("optimizer".to_string(), "lbfgs".to_string())].into(),
            reason: "x".into(),
        });
        assert!(validate(&bad).unwrap_err().contains("no value `lbfgs`"));
        let mut bad = request(&[], 1);
        bad.stopping = Some(StoppingRule::NoImprovement {
            metric: Metric::Objective,
            patience: 0,
        });
        assert!(validate(&bad).unwrap_err().contains("patience"));
        assert!(validate(&request(&[], 1)).is_ok());
    }

    #[test]
    fn a_request_file_is_read_with_its_base_documents_pinned_by_digest() {
        let dir =
            std::env::temp_dir().join(format!("mantra-tuning-request-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let held = b"{\"schema_version\": \"held\"}";
        std::fs::write(dir.join("held.json"), held).unwrap();
        let mut document = serde_json::to_value(request(&["--max-iterations", "3"], 1)).unwrap();
        document["base"]["analysis"]["requests"] = json!({"held_request": {
            "file": "held.json", "sha256": mantra_project::Digest::of_bytes(held).hex}});
        document["stopping"] =
            json!({"kind": "no_improvement", "metric": "objective", "patience": 2});
        std::fs::write(
            dir.join("request.json"),
            serde_json::to_vec(&document).unwrap(),
        )
        .unwrap();
        let loaded = load_request(&dir.join("request.json")).unwrap();
        assert_eq!(loaded.base_requests["held_request"], held.to_vec());
        assert!(loaded.has_fit_axis());
        assert!(loaded.metrics().contains(&Metric::Objective));
        assert_eq!(Metric::Aic.word(), "aic");
        document["base"]["analysis"]["requests"]["held_request"]["sha256"] = json!("0".repeat(64));
        std::fs::write(
            dir.join("request.json"),
            serde_json::to_vec(&document).unwrap(),
        )
        .unwrap();
        assert!(load_request(&dir.join("request.json"))
            .unwrap_err()
            .contains("not the pinned"));
        document["base"]["analysis"]["requests"]["held_request"]["file"] = json!("../held.json");
        std::fs::write(
            dir.join("request.json"),
            serde_json::to_vec(&document).unwrap(),
        )
        .unwrap();
        assert!(load_request(&dir.join("request.json"))
            .unwrap_err()
            .contains("file name beside"));
        assert!(load_request(&dir.join("missing.json")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
        let mut bad = request(&[], 1);
        bad.axes.clear();
        assert!(validate(&bad).unwrap_err().contains("at least one axis"));
        let mut bad = request(&[], 1);
        bad.axes[0].target = "fit.max_iterations".into();
        assert!(validate(&bad).is_err());
        let mut bad = request(&["--numerical-mode", "strict"], 1);
        bad.axes.push(Axis {
            id: "mode".into(),
            target: "runtime.numerical_mode".into(),
            values: vec![AxisValue {
                id: "relaxed".into(),
                operations: Vec::new(),
                value: Some(json!("relaxed")),
            }],
        });
        assert!(validate(&bad).unwrap_err().contains("which an axis sets"));
        let mut bad = request(&[], 1);
        bad.selection.ties.tolerance.insert(Metric::Objective, -1.0);
        assert!(validate(&bad).unwrap_err().contains("tie tolerance"));
        let mut bad = request(&[], 1);
        bad.selection.constraints.push(MetricConstraint {
            metric: Metric::Objective,
            within: f64::NAN,
        });
        assert!(validate(&bad).unwrap_err().contains("within"));
        let mut bad = request(&[], 1);
        bad.evaluation.held_out = Some(HeldOutProtocol {
            folds: 1,
            scoring: MarginalApproximation::LaplaceContinuous,
            allow_unconverged_training: false,
        });
        assert!(validate(&bad).unwrap_err().contains("two folds"));
        let mut bad = request(&[], 1);
        bad.stopping = Some(StoppingRule::NoImprovement {
            metric: Metric::Iterations,
            patience: 1,
        });
        assert!(validate(&bad).unwrap_err().contains("does not rank"));
        let mut bad = request(&[], 1);
        bad.constraints.push(Exclusion {
            when: [("nope".to_string(), "x".to_string())].into(),
            reason: "x".into(),
        });
        assert!(validate(&bad).unwrap_err().contains("no axis"));
        let mut bad = request(&[], 1);
        bad.constraints.push(Exclusion {
            when: Default::default(),
            reason: "".into(),
        });
        assert!(validate(&bad).is_err());
        let mut bad = request(&[], 1);
        bad.schema_version = "x".into();
        assert!(validate(&bad).is_err());
    }

    #[test]
    fn an_axis_and_an_order_are_refused_by_name_when_they_cannot_be_read() {
        let mut bad = request(&[], 1);
        bad.axes[0].id = " ".into();
        assert!(validate(&bad).unwrap_err().contains("empty or repeated"));
        let mut bad = request(&[], 1);
        let mut second = bad.axes[0].clone();
        second.id = "optimizer-again".into();
        bad.axes.push(second);
        assert!(validate(&bad).unwrap_err().contains("set by another axis"));
        let mut bad = request(&[], 1);
        bad.axes[0].values.clear();
        assert!(validate(&bad).unwrap_err().contains("declares no value"));
        let mut bad = request(&[], 1);
        bad.selection.order.clear();
        assert!(validate(&bad).unwrap_err().contains("at least one metric"));
        let mut bad = request(&[], 1);
        bad.axes.clear();
        assert!(validate(&bad).unwrap_err().contains("at least one axis"));
    }
}
