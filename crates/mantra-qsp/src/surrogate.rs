//! `mantra qsp surrogate-cohort` (issue #329, slice 5, research; `docs/qsp-sbi.md`): a cohort
//! whose candidates are screened by Gaussian-process surrogates of the plausibility rules'
//! margins before any is simulated.
//!
//! The candidates are the cohort request's own, on the same keyed streams as `mantra qsp
//! cohort`. The first `pilot` are simulated directly and train one surrogate per rule. The next
//! `holdout` are simulated directly too and screened, which measures the surrogate's errors
//! against the truth. Each later candidate is simulated only where every rule's predicted margin
//! clears the declared screen; one that does not is `surrogate_screened`, never simulated and never
//! accepted. The ledger's truth is always the direct simulation, so every accepted VP was
//! simulated and held to every rule. The surrogate saves simulations, and its false rejections,
//! measured on the hold-out, are what it costs.
//!
//! Each surrogate is a zero-mean Gaussian process on the standardized margin over the axes'
//! sampling charts scaled to the unit box, with a squared-exponential kernel, one length scale per
//! axis and a declared nugget. The signal variance is profiled out and the length scales are
//! chosen from a declared grid by coordinate ascent on the profiled marginal likelihood
//! (Rasmussen and Williams, *Gaussian Processes for Machine Learning*, chapters 2 and 5), so the
//! fit is deterministic.

use crate::cohort::{
    candidate, check_constraints, check_units, draw_point, json, violations, AxisMeasure,
    CandidateStatus, CohortAxis, CohortRequest, LedgerHeader, LedgerRow, PredictedMargin,
    SamplingChart, COHORT_LEDGER_SCHEMA,
};
use crate::compile::sha256_hex;
use crate::protocol::QspProtocol;
use crate::vp::VpEvaluator;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const SURROGATE_COHORT_REQUEST_SCHEMA: &str = "mantra.qsp-surrogate-cohort-request/v1alpha1";
pub const SURROGATE_COHORT_REPORT_SCHEMA: &str = "mantra.qsp-surrogate-cohort-report/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SurrogateCohortRequest {
    pub schema_version: String,
    /// The candidates, axes, constraints, rules and seed, as `mantra qsp cohort` reads them.
    pub cohort: CohortRequest,
    /// Candidates `0..pilot` are simulated directly and train the surrogates.
    pub pilot: usize,
    /// Candidates `pilot..pilot + holdout` are simulated directly and screened, to measure the
    /// surrogates' errors.
    pub holdout: usize,
    pub surrogate: GaussianProcessSurrogate,
}

/// The surrogates' declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GaussianProcessSurrogate {
    /// The length scales tried, in units of the unit box each axis's sampling chart is scaled to.
    pub length_scales: Vec<f64>,
    /// Coordinate-ascent sweeps over the axes, each trying every length scale on one axis.
    pub sweeps: usize,
    /// The nugget, relative to the signal variance.
    pub nugget: f64,
    /// A candidate is simulated where every rule's `mean + z sd` is at least zero: a larger `z`
    /// simulates more and rejects fewer plausible candidates.
    pub z: f64,
}

/// One rule's fitted surrogate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RuleSurrogate {
    pub rule: String,
    pub training_points: usize,
    pub length_scales: Vec<f64>,
    /// The profiled signal variance of the standardized margin.
    pub signal_variance: f64,
    pub log_marginal_likelihood: f64,
}

/// The screen against the direct simulation on the hold-out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HoldoutErrors {
    pub candidates: usize,
    /// Outside the support or failed when simulated: not counted in the rates.
    pub not_scored: usize,
    pub proposed_accepted: usize,
    pub proposed_implausible: usize,
    pub screened_accepted: usize,
    pub screened_implausible: usize,
    /// Plausible candidates the screen would reject, of the plausible ones.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub false_reject_rate: Option<f64>,
    /// Implausible candidates the screen would simulate, of the implausible ones.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub false_accept_rate: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SurrogateCohortReport {
    pub schema_version: String,
    pub request_digest: String,
    pub model_semantic_hash: String,
    pub protocol_digest: String,
    pub candidates: usize,
    pub counts: BTreeMap<String, usize>,
    pub surrogates: Vec<RuleSurrogate>,
    pub holdout: HoldoutErrors,
    /// Simulations made, and the candidates the screen spared.
    pub simulations: usize,
    pub screened: usize,
    pub ledger_rows: usize,
    pub ledger_sha256: String,
    pub notes: Vec<String>,
}

#[derive(Debug)]
pub struct SurrogateCohortRun {
    pub report: SurrogateCohortReport,
    pub ledger: Vec<u8>,
}

impl SurrogateCohortRequest {
    pub fn validate(&self, protocol: &QspProtocol) -> Result<()> {
        let refuse = |m: String| Err(MantraError::Validation(m));
        if self.schema_version != SURROGATE_COHORT_REQUEST_SCHEMA {
            return refuse(format!(
                "surrogate cohort request schema `{}` is not {SURROGATE_COHORT_REQUEST_SCHEMA}",
                self.schema_version
            ));
        }
        self.cohort.validate(protocol)?;
        if self.cohort.rules.is_empty() {
            return refuse("a surrogate cohort screens on at least one rule".into());
        }
        if self.pilot < 2 * self.cohort.axes.len() + 2 {
            return refuse(format!(
                "a pilot of {} candidates cannot train a surrogate over {} axes (at least {})",
                self.pilot,
                self.cohort.axes.len(),
                2 * self.cohort.axes.len() + 2
            ));
        }
        if self.pilot + self.holdout > self.cohort.candidates {
            return refuse("the pilot and hold-out exceed the candidates".into());
        }
        let s = &self.surrogate;
        if s.length_scales.is_empty()
            || s.length_scales.iter().any(|l| !(l.is_finite() && *l > 0.0))
        {
            return refuse("the surrogate's length scales are positive and finite".into());
        }
        if s.sweeps == 0 {
            return refuse("the surrogate takes at least one sweep".into());
        }
        if !(s.nugget.is_finite() && s.nugget > 0.0) {
            return refuse("the surrogate's nugget is positive and finite".into());
        }
        if !s.z.is_finite() {
            return refuse("the screen's `z` is finite".into());
        }
        Ok(())
    }
}

/// The unit-box coordinates of a point: each axis's sampling chart scaled by its bounds.
fn unit_box(axes: &[CohortAxis], point: &[f64]) -> Vec<f64> {
    axes.iter()
        .zip(point)
        .map(|(axis, x)| {
            let log = !matches!(
                axis.measure,
                AxisMeasure::Uniform {
                    chart: SamplingChart::Natural
                }
            );
            if log {
                let (a, b) = (math::ln(axis.lower), math::ln(axis.upper));
                (math::ln(*x) - a) / (b - a)
            } else {
                (x - axis.lower) / (axis.upper - axis.lower)
            }
        })
        .collect()
}

/// A fitted process.
struct Process {
    inputs: Vec<Vec<f64>>,
    length_scales: Vec<f64>,
    lower: Vec<Vec<f64>>,
    alpha: Vec<f64>,
    signal_variance: f64,
    centre: f64,
    spread: f64,
    log_likelihood: f64,
}

fn correlation(a: &[f64], b: &[f64], length_scales: &[f64]) -> f64 {
    let s: f64 = a
        .iter()
        .zip(b)
        .zip(length_scales)
        .map(|((x, y), l)| {
            let d = (x - y) / l;
            d * d
        })
        .sum();
    math::exp(-0.5 * s)
}

fn forward(lower: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let mut z = vec![0.0; b.len()];
    for i in 0..b.len() {
        let mut v = b[i];
        for k in 0..i {
            v -= lower[i][k] * z[k];
        }
        z[i] = v / lower[i][i];
    }
    z
}

fn backward(lower: &[Vec<f64>], z: &[f64]) -> Vec<f64> {
    let n = z.len();
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut v = z[i];
        for k in i + 1..n {
            v -= lower[k][i] * x[k];
        }
        x[i] = v / lower[i][i];
    }
    x
}

/// The process at `length_scales` on standardized `y`, or `None` where the correlation matrix
/// has no factor.
fn fit_at(inputs: &[Vec<f64>], y: &[f64], length_scales: &[f64], nugget: f64) -> Option<Process> {
    let n = inputs.len();
    let matrix: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    correlation(&inputs[i], &inputs[j], length_scales)
                        + if i == j { nugget } else { 0.0 }
                })
                .collect()
        })
        .collect();
    let lower = mantra_model::cholesky(&matrix).ok()?;
    let z = forward(&lower, y);
    let quadratic: f64 = z.iter().map(|v| v * v).sum();
    let signal_variance = quadratic / n as f64;
    if signal_variance.is_nan() || signal_variance <= 0.0 {
        return None;
    }
    let log_determinant: f64 = (0..n).map(|i| math::ln(lower[i][i])).sum();
    let log_likelihood = -0.5 * n as f64 * math::ln(signal_variance) - log_determinant;
    Some(Process {
        inputs: inputs.to_vec(),
        length_scales: length_scales.to_vec(),
        alpha: backward(&lower, &z),
        lower,
        signal_variance,
        centre: 0.0,
        spread: 1.0,
        log_likelihood,
    })
}

fn fit(
    inputs: &[Vec<f64>],
    margins: &[f64],
    declaration: &GaussianProcessSurrogate,
) -> Result<Process> {
    let n = margins.len() as f64;
    let centre = margins.iter().sum::<f64>() / n;
    let variance = margins
        .iter()
        .map(|m| (m - centre) * (m - centre))
        .sum::<f64>()
        / n;
    let spread = if variance > 0.0 { variance.sqrt() } else { 1.0 };
    let y: Vec<f64> = margins.iter().map(|m| (m - centre) / spread).collect();
    let grid = &declaration.length_scales;
    let d = inputs[0].len();
    let mut current = vec![grid[grid.len() / 2]; d];
    let mut best = fit_at(inputs, &y, &current, declaration.nugget);
    for _ in 0..declaration.sweeps {
        for axis in 0..d {
            for &candidate in grid {
                if candidate.to_bits() == current[axis].to_bits() {
                    continue;
                }
                let mut trial = current.clone();
                trial[axis] = candidate;
                if let Some(process) = fit_at(inputs, &y, &trial, declaration.nugget) {
                    if best
                        .as_ref()
                        .is_none_or(|b| process.log_likelihood > b.log_likelihood)
                    {
                        current = trial;
                        best = Some(process);
                    }
                }
            }
        }
    }
    let mut process = best.ok_or_else(|| {
        MantraError::Validation(
            "no declared length scale gives the surrogate's correlation matrix a factor; raise \
             the nugget"
                .into(),
        )
    })?;
    process.centre = centre;
    process.spread = spread;
    Ok(process)
}

impl Process {
    fn predict(&self, input: &[f64]) -> (f64, f64) {
        let r: Vec<f64> = self
            .inputs
            .iter()
            .map(|x| correlation(input, x, &self.length_scales))
            .collect();
        let mean: f64 = r.iter().zip(&self.alpha).map(|(a, b)| a * b).sum();
        let v = forward(&self.lower, &r);
        let variance =
            (self.signal_variance * (1.0 - v.iter().map(|x| x * x).sum::<f64>())).max(0.0);
        (
            self.centre + self.spread * mean,
            self.spread * variance.sqrt(),
        )
    }
}

/// Runs the surrogate-screened cohort.
pub fn run(
    package: &ModelPackage,
    protocol: &QspProtocol,
    request: &SurrogateCohortRequest,
    policy: &RuntimePolicy,
) -> Result<SurrogateCohortRun> {
    policy.validate()?;
    request.validate(protocol)?;
    let cohort = &request.cohort;
    let axes: Vec<String> = cohort.axes.iter().map(|a| a.parameter.clone()).collect();
    let evaluator = VpEvaluator::new(package, protocol, &axes, policy.generic_ode_solver)?;
    check_units(&cohort.axes, &evaluator)?;
    let plan = package.compile()?;
    check_constraints(&cohort.axes, &cohort.constraints, &plan, &evaluator)?;
    let direct = |range: std::ops::Range<usize>| {
        mantra_exec::map_outer(
            mantra_exec::Axis::Candidate,
            policy.num_threads,
            range.len(),
            |k| candidate(cohort, &plan, &evaluator, range.start + k),
        )
    };

    // The pilot trains one process per rule on the simulated candidates' margins.
    let pilot = direct(0..request.pilot)?;
    let mut processes = Vec::new();
    let mut surrogates = Vec::new();
    for (r, rule) in cohort.rules.iter().enumerate() {
        let (inputs, margins): (Vec<Vec<f64>>, Vec<f64>) = pilot
            .iter()
            .filter(|row| !row.rules.is_empty())
            .map(|row| (unit_box(&cohort.axes, &row.point), row.rules[r].margin))
            .unzip();
        if inputs.len() < 2 {
            return Err(MantraError::Validation(format!(
                "the pilot simulated {} candidate(s), too few to train rule `{}`'s surrogate",
                inputs.len(),
                rule.id
            )));
        }
        let process = fit(&inputs, &margins, &request.surrogate)?;
        surrogates.push(RuleSurrogate {
            rule: rule.id.clone(),
            training_points: inputs.len(),
            length_scales: process.length_scales.clone(),
            signal_variance: process.signal_variance,
            log_marginal_likelihood: process.log_likelihood,
        });
        processes.push(process);
    }
    let screen = |point: &[f64]| -> Option<Vec<PredictedMargin>> {
        let input = unit_box(&cohort.axes, point);
        let predicted: Vec<PredictedMargin> = cohort
            .rules
            .iter()
            .zip(&processes)
            .map(|(rule, process)| {
                let (mean, sd) = process.predict(&input);
                PredictedMargin {
                    id: rule.id.clone(),
                    mean,
                    sd,
                }
            })
            .collect();
        predicted
            .iter()
            .any(|p| p.mean + request.surrogate.z * p.sd < 0.0)
            .then_some(predicted)
    };

    // The hold-out: simulated directly and screened.
    let holdout_rows = direct(request.pilot..request.pilot + request.holdout)?;
    let mut errors = HoldoutErrors {
        candidates: request.holdout,
        not_scored: 0,
        proposed_accepted: 0,
        proposed_implausible: 0,
        screened_accepted: 0,
        screened_implausible: 0,
        false_reject_rate: None,
        false_accept_rate: None,
    };
    for row in &holdout_rows {
        let screened = screen(&row.point).is_some();
        match (&row.status, screened) {
            (CandidateStatus::Accepted, false) => errors.proposed_accepted += 1,
            (CandidateStatus::Accepted, true) => errors.screened_accepted += 1,
            (CandidateStatus::Implausible { .. }, false) => errors.proposed_implausible += 1,
            (CandidateStatus::Implausible { .. }, true) => errors.screened_implausible += 1,
            (
                CandidateStatus::ImpossibleBounds { .. }
                | CandidateStatus::SolverFailed { .. }
                | CandidateStatus::OutputFailed { .. }
                | CandidateStatus::EquilibriumFailed { .. }
                | CandidateStatus::SurrogateScreened { .. },
                _,
            ) => errors.not_scored += 1,
        }
    }
    let plausible = errors.proposed_accepted + errors.screened_accepted;
    let implausible = errors.proposed_implausible + errors.screened_implausible;
    errors.false_reject_rate =
        (plausible > 0).then(|| errors.screened_accepted as f64 / plausible as f64);
    errors.false_accept_rate =
        (implausible > 0).then(|| errors.proposed_implausible as f64 / implausible as f64);

    // The rest: screened first, simulated only where the screen passes.
    let start = request.pilot + request.holdout;
    let rest = mantra_exec::map_outer(
        mantra_exec::Axis::Candidate,
        policy.num_threads,
        cohort.candidates - start,
        |k| {
            let index = start + k;
            let point = draw_point(&cohort.axes, cohort.seed, index);
            if violations(&cohort.axes, &cohort.constraints, &plan, &point).is_empty() {
                if let Some(rules) = screen(&point) {
                    return LedgerRow {
                        candidate: index,
                        point,
                        status: CandidateStatus::SurrogateScreened { rules },
                        rules: Vec::new(),
                        outputs: Vec::new(),
                    };
                }
            }
            candidate(cohort, &plan, &evaluator, index)
        },
    )?;

    let request_digest = sha256_hex(&json(request)?);
    let header = LedgerHeader {
        schema_version: COHORT_LEDGER_SCHEMA.into(),
        request_digest: request_digest.clone(),
        model_semantic_hash: evaluator.model_semantic_hash().into(),
        protocol_digest: evaluator.protocol_digest().into(),
        axes,
        candidates: cohort.candidates,
    };
    let mut ledger = json(&header)?;
    ledger.push(b'\n');
    let mut counts: BTreeMap<String, usize> = [
        "accepted",
        "impossible_bounds",
        "solver_failed",
        "output_failed",
        "equilibrium_failed",
        "implausible",
        "surrogate_screened",
    ]
    .iter()
    .map(|k| (k.to_string(), 0))
    .collect();
    let mut simulations = 0;
    let rows: Vec<&LedgerRow> = pilot.iter().chain(&holdout_rows).chain(&rest).collect();
    for row in &rows {
        *counts.entry(row.status.key().into()).or_default() += 1;
        if !matches!(
            row.status,
            CandidateStatus::ImpossibleBounds { .. } | CandidateStatus::SurrogateScreened { .. }
        ) {
            simulations += 1;
        }
        ledger.extend(json(*row)?);
        ledger.push(b'\n');
    }
    let screened = counts["surrogate_screened"];
    let report = SurrogateCohortReport {
        schema_version: SURROGATE_COHORT_REPORT_SCHEMA.into(),
        request_digest,
        model_semantic_hash: header.model_semantic_hash,
        protocol_digest: header.protocol_digest,
        candidates: cohort.candidates,
        counts,
        surrogates,
        holdout: errors,
        simulations,
        screened,
        ledger_rows: rows.len(),
        ledger_sha256: sha256_hex(&ledger),
        notes: vec![
            "a surrogate_screened candidate was never simulated and is never accepted; every \
             accepted VP was simulated directly and held to every rule"
                .into(),
            "the hold-out's false reject rate is the share of plausible candidates the screen \
             loses, so the accepted VPs under-cover the plausible region by about that share where \
             the screen ran"
                .into(),
        ],
    };
    Ok(SurrogateCohortRun { report, ledger })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn declaration() -> GaussianProcessSurrogate {
        GaussianProcessSurrogate {
            length_scales: vec![0.05, 0.1, 0.2, 0.4, 0.8, 1.6],
            sweeps: 2,
            nugget: 1e-8,
            z: 0.0,
        }
    }

    fn f(u: &[f64]) -> f64 {
        mantra_types::math::sin(3.0 * u[0]) + 4.0 * u[1] * u[1] - 1.0
    }

    #[test]
    fn the_process_interpolates_a_smooth_margin_and_its_spread_covers_the_error() {
        // A 6 x 6 grid in the unit box; predictions halfway between grid points.
        let grid: Vec<Vec<f64>> = (0..36)
            .map(|k| vec![(k % 6) as f64 / 5.0, (k / 6) as f64 / 5.0])
            .collect();
        let y: Vec<f64> = grid.iter().map(|u| f(u)).collect();
        let process = fit(&grid, &y, &declaration()).unwrap();
        for (u, v) in grid.iter().zip(&y) {
            let (mean, sd) = process.predict(u);
            assert!(
                (mean - v).abs() < 1e-4,
                "at a training point {mean} against {v}"
            );
            assert!(sd < 1e-2);
        }
        for k in 0..25 {
            let u = [((k % 5) as f64 + 0.5) / 5.0, ((k / 5) as f64 + 0.5) / 5.0];
            let (mean, sd) = process.predict(&u);
            let error = (mean - f(&u)).abs();
            assert!(error < 0.02, "at {u:?}: {mean} against {}", f(&u));
            assert!(error <= 4.0 * sd + 1e-6, "at {u:?}: error {error}, sd {sd}");
        }
    }
}
