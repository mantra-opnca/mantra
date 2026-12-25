//! `mantra qsp simulate --vpop` (issue #329, slice 4; `docs/qsp-vpop.md`): a weighted virtual
//! population simulated under a protocol, whose interventions may differ from the cohort's. Each
//! VP keeps its candidate index, so the same VP is matched across every experiment and every
//! protocol it is simulated under. The summaries are of the prevalence-weighted virtual
//! population: never a posterior predictive and never parameter uncertainty. A VP that fails
//! keeps its weight in the report, and every summary names the weight it is over.

use crate::cohort::{read_ledger, CandidateStatus, Ledger};
use crate::points::SOLVES_AT_ONCE;
use crate::protocol::QspProtocol;
use crate::vp::{ExperimentMetrics, VpEvaluator, VpOutput, VpSimulation};
use crate::vpop::{VpopReport, VpopStatus};
use mantra_engine::derived_metrics::{DerivedMetricRequest, MetricStatus};
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const VPOP_SIMULATION_SCHEMA: &str = "mantra.qsp-vpop-simulation/v1alpha1";
/// The estimand every summary is of.
pub const VPOP_ESTIMAND: &str = "prevalence_weighted_virtual_population";
/// The quantile every summary reads: `mantra_types::quantile::weighted_inverse_cdf`.
pub const VPOP_QUANTILE_DEFINITION: &str = "weighted_inverse_cdf";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VpopSimulation {
    pub schema_version: String,
    pub estimand: String,
    pub quantile_definition: String,
    pub model_semantic_hash: String,
    pub protocol_digest: String,
    pub ledger_sha256: String,
    /// The SHA-256 of the VPop report's canonical JSON.
    pub vpop_digest: String,
    pub vps: Vec<SimulatedVp>,
    pub summaries: Vec<WeightedSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contrasts: Vec<WeightedSummary>,
    /// With a derived-metric request: each metric's weighted summary per experiment.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metric_summaries: Vec<MetricSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metric_contrasts: Vec<MetricSummary>,
}

/// A derived metric's weighted summary under one experiment, or of its paired difference
/// `experiment - reference` over the same VPs. It is over the VPs whose metric is `ok`; the
/// weight of every other VP is named in `excluded` by its reason (`failed`, or the metric's
/// status), so a summary of a conditional quantity says what it is conditional on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricSummary {
    pub experiment: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    pub metric: String,
    pub summarised_weight: f64,
    pub excluded: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean: Option<f64>,
    pub quantiles: Vec<QuantileValue>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulatedVp {
    pub candidate: usize,
    pub weight: f64,
    pub point: Vec<f64>,
    /// Absent where the VP simulated; the reason otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<VpOutput>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metrics: Vec<ExperimentMetrics>,
}

/// A weighted summary at one output time: of an experiment's endpoint, or of a paired
/// difference `experiment - reference` over the same VPs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WeightedSummary {
    pub experiment: String,
    /// A contrast's reference experiment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    pub endpoint: String,
    pub time: f64,
    /// The weight of the VPs the summary is over, and of those that failed. Where any failed the
    /// summary is of the simulated VPs alone, renormalized, and says so here.
    pub simulated_weight: f64,
    pub failed_weight: f64,
    /// Absent where no VP simulated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean: Option<f64>,
    pub quantiles: Vec<QuantileValue>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QuantileValue {
    pub probability: f64,
    /// Absent where no VP simulated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
}

/// A declared paired contrast between two experiments of the protocol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Contrast {
    pub experiment: String,
    pub reference: String,
}

/// Simulates `vpop` (over the cohort `ledger`'s bytes) under `protocol`.
#[allow(clippy::too_many_arguments)]
pub fn run(
    package: &ModelPackage,
    protocol: &QspProtocol,
    ledger: &[u8],
    vpop: &VpopReport,
    probabilities: &[f64],
    contrasts: &[Contrast],
    metrics: Option<&DerivedMetricRequest>,
    policy: &RuntimePolicy,
) -> Result<VpopSimulation> {
    policy.validate()?;
    if vpop.status == VpopStatus::NotConverged {
        return Err(MantraError::Validation(
            "the VPop's weighting did not converge; its weights are not a virtual population"
                .into(),
        ));
    }
    if let Some(p) = probabilities
        .iter()
        .find(|p| !(p.is_finite() && (0.0..=1.0).contains(*p)))
    {
        return Err(MantraError::Validation(format!(
            "a quantile probability is in [0, 1], not {p}"
        )));
    }
    let WeightedPatients {
        ledger,
        patients: weighted,
    } = weighted_patients(ledger, vpop)?;
    let evaluator = VpEvaluator::new(
        package,
        protocol,
        &ledger.header.axes,
        policy.generic_ode_solver,
    )?;
    if evaluator.model_semantic_hash() != vpop.model_semantic_hash {
        return Err(MantraError::Validation(format!(
            "the VPop was weighted on model {}, and this package is {}",
            vpop.model_semantic_hash,
            evaluator.model_semantic_hash()
        )));
    }
    for contrast in contrasts {
        for id in [&contrast.experiment, &contrast.reference] {
            if !protocol.experiments.iter().any(|e| &e.id == id) {
                return Err(MantraError::Validation(format!(
                    "contrast `{}` - `{}` names experiment `{id}`, which the protocol does not \
                     declare",
                    contrast.experiment, contrast.reference
                )));
            }
        }
    }
    // At an installed back end the simulations are one batch; the metrics are the engine's.
    let batch = if mantra_engine::ode_batch::is_installed() {
        let points: Vec<Vec<f64>> = weighted.iter().map(|w| w.2.clone()).collect();
        Some(mantra_exec::scope(policy.num_threads, || {
            evaluator.simulate_batch(&points, SOLVES_AT_ONCE, |_, simulation| simulation)
        })??)
    } else {
        None
    };
    let simulated = mantra_exec::map_outer(
        mantra_exec::Axis::Candidate,
        policy.num_threads,
        weighted.len(),
        |k| {
            let simulation = match &batch {
                Some(batch) => batch[k].clone(),
                None => evaluator.simulate(&weighted[k].2),
            };
            let metrics = metrics.map_or_else(Vec::new, |request| {
                evaluator.metrics(&weighted[k].2, request, policy)
            });
            (simulation, metrics)
        },
    )?;
    let vps: Vec<SimulatedVp> = weighted
        .into_iter()
        .zip(simulated)
        .map(|((candidate, weight, point), (simulation, metrics))| {
            let (failure, outputs) = match simulation {
                VpSimulation::Simulated { outputs } => (None, outputs),
                failed => (Some(failure_text(&failed)), Vec::new()),
            };
            SimulatedVp {
                candidate,
                weight,
                point,
                failure,
                outputs,
                metrics,
            }
        })
        .collect();
    let mut summaries = Vec::new();
    for (experiment, endpoint, time) in evaluator.declared_outputs() {
        let read = |vp: &SimulatedVp| value_at(vp, &experiment, &endpoint, time);
        summaries.push(summarise(
            &vps,
            read,
            probabilities,
            &experiment,
            None,
            &endpoint,
            time,
        ));
    }
    let mut contrast_summaries = Vec::new();
    for contrast in contrasts {
        for (experiment, endpoint, time) in evaluator.declared_outputs() {
            if experiment != contrast.experiment {
                continue;
            }
            let shared = protocol
                .experiments
                .iter()
                .find(|e| e.id == contrast.reference)
                .and_then(|e| e.outputs.iter().find(|o| o.endpoint == endpoint))
                .is_some_and(|o| o.times.iter().any(|t| t.to_bits() == time.to_bits()));
            if !shared {
                continue;
            }
            let read = |vp: &SimulatedVp| {
                Some(
                    value_at(vp, &contrast.experiment, &endpoint, time)?
                        - value_at(vp, &contrast.reference, &endpoint, time)?,
                )
            };
            contrast_summaries.push(summarise(
                &vps,
                read,
                probabilities,
                &contrast.experiment,
                Some(&contrast.reference),
                &endpoint,
                time,
            ));
        }
        if !contrast_summaries.iter().any(|s| {
            s.experiment == contrast.experiment && s.reference.as_ref() == Some(&contrast.reference)
        }) {
            return Err(MantraError::Validation(format!(
                "contrast `{}` - `{}` has no endpoint and time both experiments output",
                contrast.experiment, contrast.reference
            )));
        }
    }
    let mut metric_summaries = Vec::new();
    let mut metric_contrasts = Vec::new();
    if let Some(request) = metrics {
        let ids: Vec<&str> = request.metrics.iter().map(|m| m.id.as_str()).collect();
        for experiment in &protocol.experiments {
            for id in &ids {
                metric_summaries.push(summarise_metric(
                    &vps,
                    |vp| metric_of(vp, &experiment.id, id),
                    probabilities,
                    &experiment.id,
                    None,
                    id,
                ));
            }
        }
        for contrast in contrasts {
            for id in &ids {
                metric_contrasts.push(summarise_metric(
                    &vps,
                    |vp| match (
                        metric_of(vp, &contrast.experiment, id),
                        metric_of(vp, &contrast.reference, id),
                    ) {
                        (Ok(a), Ok(b)) => Ok(a - b),
                        (Err(reason), _) | (_, Err(reason)) => Err(reason),
                    },
                    probabilities,
                    &contrast.experiment,
                    Some(&contrast.reference),
                    id,
                ));
            }
        }
    }
    Ok(VpopSimulation {
        schema_version: VPOP_SIMULATION_SCHEMA.into(),
        estimand: VPOP_ESTIMAND.into(),
        quantile_definition: VPOP_QUANTILE_DEFINITION.into(),
        model_semantic_hash: evaluator.model_semantic_hash().into(),
        protocol_digest: evaluator.protocol_digest().into(),
        ledger_sha256: ledger.sha256.clone(),
        vpop_digest: vpop_digest(vpop)?,
        vps,
        summaries,
        contrasts: contrast_summaries,
        metric_summaries,
        metric_contrasts,
    })
}

/// A VPop's weighted virtual patients, read against the cohort ledger it names by digest.
pub struct WeightedPatients {
    pub ledger: Ledger,
    /// Every weighted VP in the VPop's order: its candidate index, its prevalence weight and its
    /// point (natural units, in the ledger's axis order).
    pub patients: Vec<(usize, f64, Vec<f64>)>,
}

/// The weighted VPs of `vpop` over the cohort `ledger`'s bytes: the ledger must be the one the
/// VPop names, and every weighted VP an accepted row of it. A VPop whose weighting did not
/// converge is no virtual population and is refused. Shared by `qsp simulate --vpop` and a
/// decision search over the VPop (issue #452), so both read the same VPs.
pub fn weighted_patients(ledger: &[u8], vpop: &VpopReport) -> Result<WeightedPatients> {
    if vpop.status == VpopStatus::NotConverged {
        return Err(MantraError::Validation(
            "the VPop's weighting did not converge; its weights are not a virtual population"
                .into(),
        ));
    }
    let ledger = read_ledger(ledger, Some(&vpop.ledger_sha256))?;
    let rows: BTreeMap<usize, &crate::cohort::LedgerRow> =
        ledger.rows.iter().map(|r| (r.candidate, r)).collect();
    let mut patients = Vec::with_capacity(vpop.weights.len());
    for vp in &vpop.weights {
        let row = rows.get(&vp.candidate).ok_or_else(|| {
            MantraError::Validation(format!(
                "VP {} has a weight and no row in the ledger",
                vp.candidate
            ))
        })?;
        if row.status != CandidateStatus::Accepted {
            return Err(MantraError::Validation(format!(
                "VP {} has a weight and the ledger's status `{}`",
                vp.candidate,
                row.status.key()
            )));
        }
        patients.push((vp.candidate, vp.weight, row.point.clone()));
    }
    Ok(WeightedPatients { ledger, patients })
}

/// The SHA-256 of a VPop report's canonical JSON, the digest every later step names it by.
pub fn vpop_digest(vpop: &VpopReport) -> Result<String> {
    Ok(crate::compile::sha256_hex(
        &serde_json::to_vec(vpop).map_err(|e| MantraError::Serialization(e.to_string()))?,
    ))
}

/// A VP's `ok` value of metric `id` under `experiment`, or the reason it has none.
fn metric_of(vp: &SimulatedVp, experiment: &str, id: &str) -> std::result::Result<f64, String> {
    let Some(set) = vp.metrics.iter().find(|m| m.experiment == experiment) else {
        return Err("failed".into());
    };
    if set.failure.is_some() {
        return Err("failed".into());
    }
    let Some(result) = set.results.iter().find(|r| r.id == id) else {
        return Err("failed".into());
    };
    match (result.status, result.value.or(result.time)) {
        (MetricStatus::Ok, Some(value)) if value.is_finite() => Ok(value),
        (MetricStatus::Ok, _) => Err("no_value".into()),
        (status, _) => Err(serde_json::to_value(status)
            .ok()
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_else(|| "not_ok".into())),
    }
}

fn summarise_metric(
    vps: &[SimulatedVp],
    read: impl Fn(&SimulatedVp) -> std::result::Result<f64, String>,
    probabilities: &[f64],
    experiment: &str,
    reference: Option<&str>,
    metric: &str,
) -> MetricSummary {
    let mut values = Vec::new();
    let mut weights = Vec::new();
    let mut excluded: BTreeMap<String, f64> = BTreeMap::new();
    for vp in vps {
        match read(vp) {
            Ok(value) => {
                values.push(value);
                weights.push(vp.weight);
            }
            Err(reason) => *excluded.entry(reason).or_default() += vp.weight,
        }
    }
    let total: f64 = weights.iter().sum();
    let mean = values.iter().zip(&weights).map(|(v, w)| v * w).sum::<f64>() / total;
    MetricSummary {
        experiment: experiment.into(),
        reference: reference.map(Into::into),
        metric: metric.into(),
        summarised_weight: total,
        excluded,
        mean: (total > 0.0).then_some(mean),
        quantiles: probabilities
            .iter()
            .map(|p| QuantileValue {
                probability: *p,
                value: mantra_types::quantile::weighted_inverse_cdf(&values, &weights, *p),
            })
            .collect(),
    }
}

fn failure_text(simulation: &VpSimulation) -> String {
    match simulation {
        VpSimulation::Simulated { .. } => unreachable!("a failure"),
        VpSimulation::SolverFailed { experiment, reason } => {
            format!("solver_failed in `{experiment}`: {reason}")
        }
        VpSimulation::OutputFailed {
            experiment,
            endpoint,
            time,
        } => format!("output_failed: `{endpoint}` of `{experiment}` at {time} is not finite"),
        VpSimulation::EquilibriumFailed { experiment, reason } => {
            format!("equilibrium_failed in `{experiment}`: {reason}")
        }
    }
}

fn value_at(vp: &SimulatedVp, experiment: &str, endpoint: &str, time: f64) -> Option<f64> {
    vp.outputs
        .iter()
        .find(|o| o.experiment == experiment && o.endpoint == endpoint)
        .and_then(|o| o.at(time))
}

fn summarise(
    vps: &[SimulatedVp],
    read: impl Fn(&SimulatedVp) -> Option<f64>,
    probabilities: &[f64],
    experiment: &str,
    reference: Option<&str>,
    endpoint: &str,
    time: f64,
) -> WeightedSummary {
    let mut values = Vec::new();
    let mut weights = Vec::new();
    let mut failed = 0.0;
    for vp in vps {
        match read(vp) {
            Some(value) => {
                values.push(value);
                weights.push(vp.weight);
            }
            None => failed += vp.weight,
        }
    }
    let total: f64 = weights.iter().sum();
    let mean = values.iter().zip(&weights).map(|(v, w)| v * w).sum::<f64>() / total;
    let quantiles = probabilities
        .iter()
        .map(|p| QuantileValue {
            probability: *p,
            value: mantra_types::quantile::weighted_inverse_cdf(&values, &weights, *p),
        })
        .collect();
    WeightedSummary {
        experiment: experiment.into(),
        reference: reference.map(Into::into),
        endpoint: endpoint.into(),
        time,
        simulated_weight: total,
        failed_weight: failed,
        mean: (total > 0.0).then_some(mean),
        quantiles,
    }
}
