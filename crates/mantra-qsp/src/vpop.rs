//! `mantra qsp vpop` (issue #329, slice 4; `docs/qsp-vpop.md`): prevalence weights over a
//! cohort's accepted virtual patients, matched to declared population targets.
//!
//! Every calibration target's statistic is linear in the weights: a mean is `sum w y`, a fraction
//! `sum w 1[y in band]`, and a quantile target `(p, q)` is read as the weighted fraction at or
//! below `q` equal to `p`, its uncertainty declared on that probability scale. The weights
//! minimize `0.5 sum_t ((A w - b)_t / se_t)^2 + lambda KL(w || uniform)` over the simplex. For
//! `lambda > 0` the problem is strictly convex, its minimizer interior, and its dual lives in the
//! targets' space: `w(r) = softmax(-A'r / lambda)` at the minimizer `r` of
//! `F(r) = lambda log mean exp(-A'r / lambda) + b'r + 0.5 r'Sr`, `S = diag(se^2)`, which Newton's
//! method minimizes with a backtracking line search. The duality gap `P(w(r)) + F(r)` is
//! reported as the solution's certificate.

use crate::cohort::{read_ledger, CandidateStatus, Ledger};
use crate::compile::sha256_hex;
use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const VPOP_REQUEST_SCHEMA: &str = "mantra.qsp-vpop-request/v1alpha1";
pub const VPOP_REPORT_SCHEMA: &str = "mantra.qsp-vpop/v1alpha1";
/// The dual's stop test: every target's KKT residual below this many of its standard errors.
const KKT_TOLERANCE: f64 = 1e-10;
const MAX_NEWTON_ITERATIONS: usize = 200;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VpopRequest {
    pub schema_version: String,
    /// The SHA-256 of the cohort ledger the weights are over.
    pub ledger_sha256: String,
    pub targets: Vec<PopulationTarget>,
    /// `lambda`, the weight of `KL(w || uniform)`; positive.
    pub regularization: f64,
    /// The smallest effective sample size `1 / sum w^2` the weighting is accepted at; a weighting
    /// below it is reported `degenerate`, its weights kept. No floor is built in.
    pub ess_floor: f64,
}

/// One population target: a statistic of an experiment's endpoint at one declared output time,
/// with its uncertainty. A `held_out` target is not fitted: its residual under the weights is the
/// weighting's perturbation validation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationTarget {
    pub id: String,
    pub experiment: String,
    pub endpoint: String,
    pub time: f64,
    pub split: TargetSplit,
    pub statistic: TargetStatistic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TargetSplit {
    Calibration,
    HeldOut,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TargetStatistic {
    /// The population mean, with its standard error.
    Mean { value: f64, standard_error: f64 },
    /// The `probability` quantile `value`: read as the fraction at or below `value` being
    /// `probability`, with that fraction's standard error.
    Quantile {
        probability: f64,
        value: f64,
        probability_standard_error: f64,
    },
    /// The fraction within `[lower, upper]` (either may be absent), with its standard error.
    Fraction {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lower: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        upper: Option<f64>,
        value: f64,
        standard_error: f64,
    },
}

impl TargetStatistic {
    fn key(&self) -> &'static str {
        match self {
            Self::Mean { .. } => "mean",
            Self::Quantile { .. } => "quantile",
            Self::Fraction { .. } => "fraction",
        }
    }

    /// The per-VP term `a_i` of the linear statistic, its target `b` and standard error.
    fn linear(&self, y: f64) -> f64 {
        match self {
            Self::Mean { .. } => y,
            Self::Quantile { value, .. } => f64::from(u8::from(y <= *value)),
            Self::Fraction { lower, upper, .. } => f64::from(u8::from(
                lower.is_none_or(|l| y >= l) && upper.is_none_or(|u| y <= u),
            )),
        }
    }

    fn target(&self) -> (f64, f64) {
        match self {
            Self::Mean {
                value,
                standard_error,
            } => (*value, *standard_error),
            Self::Quantile {
                probability,
                probability_standard_error,
                ..
            } => (*probability, *probability_standard_error),
            Self::Fraction {
                value,
                standard_error,
                ..
            } => (*value, *standard_error),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VpopStatus {
    /// Solved, and the effective sample size at or above the declared floor.
    Weighted,
    /// Solved, and the effective sample size below the declared floor.
    Degenerate,
    /// The dual's Newton iteration did not meet its stop test.
    NotConverged,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VpopReport {
    pub schema_version: String,
    pub request_digest: String,
    pub ledger_sha256: String,
    pub model_semantic_hash: String,
    pub protocol_digest: String,
    pub status: VpopStatus,
    /// Every candidate of the ledger by status; only `accepted` ones carry weight.
    pub counts: BTreeMap<String, usize>,
    pub regularization: f64,
    pub ess_floor: f64,
    pub solver: SolverReport,
    /// `1 / sum w^2`.
    pub effective_sample_size: f64,
    pub maximum_weight: f64,
    /// `sum w log(n w)`, over the `n` accepted VPs.
    pub kl_to_uniform: f64,
    /// `0.5 sum_t ((A w - b)_t / se_t)^2` over the calibration targets.
    pub discrepancy: f64,
    pub targets: Vec<TargetResult>,
    /// Each accepted VP's weight, by its candidate index; they sum to one.
    pub weights: Vec<VpWeight>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SolverReport {
    pub method: String,
    pub iterations: usize,
    /// The largest calibration target's KKT residual `|S r - (A w - b)|_t / se_t`.
    pub kkt_residual: f64,
    /// `P(w(r)) + F(r)`, the primal objective less the dual's value; zero at the solution.
    pub duality_gap: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TargetResult {
    pub id: String,
    pub split: TargetSplit,
    pub statistic: String,
    /// The target, on the scale the statistic is fitted on (a quantile's probability).
    pub target: f64,
    pub standard_error: f64,
    /// The statistic under the weights, on the same scale.
    pub weighted: f64,
    /// The statistic with every accepted VP weighted alike.
    pub unweighted: f64,
    pub residual: f64,
    pub normalized_residual: f64,
    /// The range of the statistic over the simplex: the smallest and largest per-VP term.
    pub reachable: [f64; 2],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VpWeight {
    pub candidate: usize,
    pub weight: f64,
}

impl VpopRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != VPOP_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "vpop request schema `{}` is not {VPOP_REQUEST_SCHEMA}",
                self.schema_version
            )));
        }
        if !(self.regularization.is_finite() && self.regularization > 0.0) {
            return Err(MantraError::Validation(
                "the regularization `lambda` must be positive and finite: at zero the weights \
                 are not unique"
                    .into(),
            ));
        }
        if !(self.ess_floor.is_finite() && self.ess_floor >= 1.0) {
            return Err(MantraError::Validation(
                "the ESS floor is at least one (declare 1 to accept any weighting)".into(),
            ));
        }
        if !self
            .targets
            .iter()
            .any(|t| t.split == TargetSplit::Calibration)
        {
            return Err(MantraError::Validation(
                "a vpop request declares at least one calibration target".into(),
            ));
        }
        let mut ids = BTreeSet::new();
        for target in &self.targets {
            if !ids.insert(target.id.as_str()) {
                return Err(MantraError::Validation(format!(
                    "target id `{}` is used twice",
                    target.id
                )));
            }
            let (value, se) = target.statistic.target();
            if !(value.is_finite() && se.is_finite() && se > 0.0) {
                return Err(MantraError::Validation(format!(
                    "target `{}` needs a finite value and a positive standard error",
                    target.id
                )));
            }
            match &target.statistic {
                TargetStatistic::Quantile {
                    probability, value, ..
                } if !(0.0 < *probability && *probability < 1.0 && value.is_finite()) => {
                    return Err(MantraError::Validation(format!(
                        "target `{}`'s quantile probability is in (0, 1)",
                        target.id
                    )))
                }
                TargetStatistic::Fraction {
                    lower,
                    upper,
                    value,
                    ..
                } => {
                    if lower.is_none() && upper.is_none() {
                        return Err(MantraError::Validation(format!(
                            "target `{}`'s fraction declares neither bound",
                            target.id
                        )));
                    }
                    if !(0.0..=1.0).contains(value) {
                        return Err(MantraError::Validation(format!(
                            "target `{}`'s fraction is in [0, 1]",
                            target.id
                        )));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// The accepted VPs' value of `target`'s output, in ledger order.
fn values_of(ledger: &Ledger, target: &PopulationTarget) -> Result<Vec<f64>> {
    ledger
        .rows
        .iter()
        .filter(|r| r.status == CandidateStatus::Accepted)
        .map(|row| {
            row.outputs
                .iter()
                .find(|o| o.experiment == target.experiment && o.endpoint == target.endpoint)
                .and_then(|o| o.at(target.time))
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "target `{}` reads `{}` of `{}` at {}, which the cohort's protocol does \
                         not output",
                        target.id, target.endpoint, target.experiment, target.time
                    ))
                })
        })
        .collect()
}

/// Weights the cohort `ledger` (its bytes) to `request`'s targets.
pub fn run(ledger: &[u8], request: &VpopRequest) -> Result<VpopReport> {
    request.validate()?;
    let ledger = read_ledger(ledger, Some(&request.ledger_sha256))?;
    let accepted: Vec<usize> = ledger
        .rows
        .iter()
        .filter(|r| r.status == CandidateStatus::Accepted)
        .map(|r| r.candidate)
        .collect();
    let n = accepted.len();
    if n == 0 {
        return Err(MantraError::Validation(
            "the cohort has no accepted virtual patient to weight".into(),
        ));
    }
    let mut rows: Vec<(Vec<f64>, f64, f64)> = Vec::new();
    for target in &request.targets {
        let values = values_of(&ledger, target)?;
        let terms: Vec<f64> = values.iter().map(|y| target.statistic.linear(*y)).collect();
        let (b, se) = target.statistic.target();
        rows.push((terms, b, se));
    }
    // Zero coverage: a calibration target no weighting of the accepted VPs reaches.
    for (target, (terms, b, _)) in request.targets.iter().zip(&rows) {
        let (low, high) = range(terms);
        if target.split == TargetSplit::Calibration && !(low <= *b && *b <= high) {
            return Err(MantraError::Validation(format!(
                "target `{}` ({}) is not covered: no weighting of the {n} accepted VPs reaches \
                 {b}, their {} spans [{low}, {high}]",
                target.id,
                target.statistic.key(),
                match target.statistic {
                    TargetStatistic::Mean { .. } => "value",
                    _ => "indicator",
                }
            )));
        }
    }
    let calibration: Vec<&(Vec<f64>, f64, f64)> = request
        .targets
        .iter()
        .zip(&rows)
        .filter(|(t, _)| t.split == TargetSplit::Calibration)
        .map(|(_, row)| row)
        .collect();
    let solution = solve(&calibration, request.regularization, n);
    let w = &solution.weights;
    let ess = 1.0 / w.iter().map(|x| x * x).sum::<f64>();
    let status = if !solution.converged {
        VpopStatus::NotConverged
    } else if ess < request.ess_floor {
        VpopStatus::Degenerate
    } else {
        VpopStatus::Weighted
    };
    let targets = request
        .targets
        .iter()
        .zip(&rows)
        .map(|(target, (terms, b, se))| {
            let weighted: f64 = terms.iter().zip(w).map(|(a, w)| a * w).sum();
            let unweighted = terms.iter().sum::<f64>() / n as f64;
            let (low, high) = range(terms);
            TargetResult {
                id: target.id.clone(),
                split: target.split,
                statistic: target.statistic.key().into(),
                target: *b,
                standard_error: *se,
                weighted,
                unweighted,
                residual: weighted - b,
                normalized_residual: (weighted - b) / se,
                reachable: [low, high],
            }
        })
        .collect();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for row in &ledger.rows {
        *counts.entry(row.status.key().into()).or_default() += 1;
    }
    Ok(VpopReport {
        schema_version: VPOP_REPORT_SCHEMA.into(),
        request_digest: sha256_hex(
            &serde_json::to_vec(request).map_err(|e| MantraError::Serialization(e.to_string()))?,
        ),
        ledger_sha256: ledger.sha256.clone(),
        model_semantic_hash: ledger.header.model_semantic_hash.clone(),
        protocol_digest: ledger.header.protocol_digest.clone(),
        status,
        counts,
        regularization: request.regularization,
        ess_floor: request.ess_floor,
        solver: SolverReport {
            method: "dual_newton".into(),
            iterations: solution.iterations,
            kkt_residual: solution.kkt_residual,
            duality_gap: solution.duality_gap,
        },
        effective_sample_size: ess,
        maximum_weight: w.iter().copied().fold(0.0, f64::max),
        kl_to_uniform: kl_to_uniform(w),
        discrepancy: discrepancy(&calibration, w),
        targets,
        weights: accepted
            .iter()
            .zip(w)
            .map(|(candidate, weight)| VpWeight {
                candidate: *candidate,
                weight: *weight,
            })
            .collect(),
    })
}

fn range(terms: &[f64]) -> (f64, f64) {
    terms
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), a| {
            (l.min(*a), h.max(*a))
        })
}

fn kl_to_uniform(w: &[f64]) -> f64 {
    let n = w.len() as f64;
    w.iter()
        .filter(|x| **x > 0.0)
        .map(|x| x * math::ln(n * x))
        .sum()
}

fn discrepancy(rows: &[&(Vec<f64>, f64, f64)], w: &[f64]) -> f64 {
    rows.iter()
        .map(|(a, b, se)| {
            let e = a.iter().zip(w).map(|(a, w)| a * w).sum::<f64>() - b;
            0.5 * (e / se) * (e / se)
        })
        .sum()
}

struct Solution {
    weights: Vec<f64>,
    converged: bool,
    iterations: usize,
    kkt_residual: f64,
    duality_gap: f64,
}

/// `softmax(-A'r / lambda)` and `lambda log mean exp(-A'r / lambda)`.
fn weights_at(rows: &[&(Vec<f64>, f64, f64)], r: &[f64], lambda: f64, n: usize) -> (Vec<f64>, f64) {
    let z: Vec<f64> = (0..n)
        .map(|i| -rows.iter().zip(r).map(|(row, r)| row.0[i] * r).sum::<f64>() / lambda)
        .collect();
    let lse = math::log_sum_exp(&z);
    let w = z.iter().map(|z| math::exp(z - lse)).collect();
    (w, lambda * (lse - math::ln(n as f64)))
}

fn dual(rows: &[&(Vec<f64>, f64, f64)], r: &[f64], lambda: f64, n: usize) -> (f64, Vec<f64>) {
    let (w, log_mean) = weights_at(rows, r, lambda, n);
    let value = log_mean
        + rows
            .iter()
            .zip(r)
            .map(|((_, b, se), r)| b * r + 0.5 * se * se * r * r)
            .sum::<f64>();
    (value, w)
}

fn solve(rows: &[&(Vec<f64>, f64, f64)], lambda: f64, n: usize) -> Solution {
    let t = rows.len();
    let mut r = vec![0.0; t];
    let (mut value, mut w) = dual(rows, &r, lambda, n);
    let mut iterations = 0;
    let kkt = |w: &[f64], r: &[f64]| -> (Vec<f64>, f64) {
        let gradient: Vec<f64> = rows
            .iter()
            .zip(r)
            .map(|((a, b, se), r)| {
                -a.iter().zip(w).map(|(a, w)| a * w).sum::<f64>() + b + se * se * r
            })
            .collect();
        let worst = gradient
            .iter()
            .zip(rows)
            .map(|(g, (_, _, se))| (g / se).abs())
            .fold(0.0, f64::max);
        (gradient, worst)
    };
    let (mut gradient, mut residual) = kkt(&w, &r);
    let mut converged = residual <= KKT_TOLERANCE;
    while !converged && iterations < MAX_NEWTON_ITERATIONS {
        iterations += 1;
        // H = (1/lambda) (A diag(w) A' - (A w)(A w)') + S.
        let mean: Vec<f64> = rows
            .iter()
            .map(|(a, _, _)| a.iter().zip(&w).map(|(a, w)| a * w).sum())
            .collect();
        let mut hessian = vec![vec![0.0; t]; t];
        for j in 0..t {
            for k in 0..=j {
                let second: f64 = (0..n).map(|i| rows[j].0[i] * rows[k].0[i] * w[i]).sum();
                let h = (second - mean[j] * mean[k]) / lambda;
                hessian[j][k] = h;
                hessian[k][j] = h;
            }
            hessian[j][j] += rows[j].2 * rows[j].2;
        }
        let Ok(factor) = mantra_model::cholesky(&hessian) else {
            break;
        };
        let step = cholesky_solve(&factor, &gradient.iter().map(|g| -g).collect::<Vec<_>>());
        let slope: f64 = step.iter().zip(&gradient).map(|(s, g)| s * g).sum();
        let mut alpha = 1.0;
        let mut moved = false;
        for _ in 0..60 {
            let trial: Vec<f64> = r.iter().zip(&step).map(|(r, s)| r + alpha * s).collect();
            let (trial_value, trial_w) = dual(rows, &trial, lambda, n);
            if trial_value.is_finite() && trial_value <= value + 1e-4 * alpha * slope {
                r = trial;
                value = trial_value;
                w = trial_w;
                moved = true;
                break;
            }
            alpha *= 0.5;
        }
        (gradient, residual) = kkt(&w, &r);
        converged = residual <= KKT_TOLERANCE;
        if !moved {
            break;
        }
    }
    let primal = discrepancy(rows, &w) + lambda * kl_to_uniform(&w);
    Solution {
        converged,
        iterations,
        kkt_residual: residual,
        duality_gap: primal + value,
        weights: w,
    }
}

/// Solves `L L' x = b` for the lower factor `L`.
fn cholesky_solve(factor: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let t = b.len();
    let mut y = vec![0.0; t];
    for i in 0..t {
        let s: f64 = (0..i).map(|k| factor[i][k] * y[k]).sum();
        y[i] = (b[i] - s) / factor[i][i];
    }
    let mut x = vec![0.0; t];
    for i in (0..t).rev() {
        let s: f64 = (i + 1..t).map(|k| factor[k][i] * x[k]).sum();
        x[i] = (y[i] - s) / factor[i][i];
    }
    x
}
