//! `mantra.model-discrimination-report/v1alpha1` (issue #238): per design, the resolved
//! thresholds and, per scenario and truth point, the operating characteristics of the declared
//! procedure. Every requested replicate is in every unconditional rate's denominator.

use std::collections::BTreeMap;

use mantra_engine::derived_metrics::{
    binomial_region, rate_interval, IntervalMethod, IntervalSpec, RateInterval,
};
use mantra_types::quantile::{quantile_sorted, QuantileType};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::dataset::{DatasetStatus, FitSummary};
use crate::decision::{ResolvedRule, ResolvedThreshold};
use crate::request::{Decision, Gates, Hypothesis, Role, Side};
use crate::statistic::{EndpointEvidence, StatisticValue};
use crate::study::ReplicateOutcome;

pub const MODEL_DISCRIMINATION_REPORT_SCHEMA: &str = "mantra.model-discrimination-report/v1alpha1";

/// A rate over a cell's replicates with its Clopper-Pearson interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Rate {
    pub count: usize,
    pub of: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval: Option<RateInterval>,
}

pub fn rate(count: usize, of: usize, level: f64) -> Rate {
    Rate {
        count,
        of,
        rate: (of > 0).then(|| count as f64 / of as f64),
        interval: rate_interval(
            count,
            of,
            IntervalSpec {
                method: IntervalMethod::ClopperPearson,
                level,
            },
        ),
    }
}

/// How many replicates reached each step.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Counts {
    /// The most replicates the request allows the cell.
    pub requested: usize,
    /// Replicates run: the denominator of every unconditional rate.
    pub run: usize,
    pub simulated: usize,
    pub fitted_a: usize,
    pub fitted_b: usize,
    pub statistic_valid: usize,
    pub decided: usize,
    pub indeterminate: usize,
    pub failed: usize,
}

/// The decision probabilities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionRates {
    pub prefer_a: Rate,
    pub prefer_b: Rate,
    pub indeterminate: Rate,
    pub failed: Rate,
}

/// A statistic's distribution over the replicates that have one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StatisticSummary {
    pub valid: usize,
    pub mean: f64,
    pub sd: f64,
    /// The 5%, 25%, 50%, 75% and 95% quantiles (Hyndman-Fan type 7).
    pub quantiles: [f64; 5],
}

pub fn summarize(values: &[f64]) -> Option<StatisticSummary> {
    let n = values.len();
    if n == 0 {
        return None;
    }
    let mean = values.iter().sum::<f64>() / n as f64;
    let sd = if n > 1 {
        (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt()
    } else {
        0.0
    };
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let q = |p: f64| quantile_sorted(&sorted, p, QuantileType::Type7).unwrap_or(f64::NAN);
    Some(StatisticSummary {
        valid: n,
        mean,
        sd,
        quantiles: [q(0.05), q(0.25), q(0.5), q(0.75), q(0.95)],
    })
}

/// One endpoint's evidence over a cell's replicates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EndpointSummary {
    pub endpoint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_in_b: Option<String>,
    /// The mean of `D_A - D_B`, the endpoint's conditional data NLL at each fit's joint mode.
    pub mean_delta: f64,
    /// Replicates in which the endpoint's term is lower under B, and under A.
    pub favours_b: usize,
    pub favours_a: usize,
    pub of: usize,
}

/// A fitted parameter of the generating model against its truth.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Recovery {
    pub parameter: String,
    pub truth: f64,
    pub mean: f64,
    pub bias: f64,
    pub rmse: f64,
    pub fits: usize,
}

/// One candidate's fits over a cell.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FitDiagnostics {
    pub fitted: usize,
    pub converged: usize,
    /// Kept fits carrying a boundary diagnostic.
    pub at_boundary: usize,
    /// Kept fits another declared start reached a different objective from (by more than 1e-3
    /// nats): evidence of more than one mode.
    pub starts_disagree: usize,
    /// Outer iterations of every fit together: the cell's cost in a unit a rerun reproduces.
    pub iterations: usize,
    /// Where the candidate is the generating model: its parameters against the truth.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recovery: Vec<Recovery>,
}

/// A hypothesis scenario's rejection rate, by its name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HypothesisRate {
    pub role: Role,
    pub rejection: Decision,
    /// `type_one_error` under a null scenario, `power` under an alternative one.
    pub name: String,
    pub rate: Rate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GateOutcome {
    Met,
    NotMet,
    /// The rate's Monte Carlo interval holds the target.
    Indeterminate,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GateResult {
    pub gate: String,
    pub outcome: GateOutcome,
    pub detail: String,
}

/// One design, scenario and truth point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Cell {
    pub scenario: String,
    pub point: String,
    /// `a`, `b` or `external`.
    pub generator: String,
    pub counts: Counts,
    /// Unconditional: over every replicate run.
    pub rates: DecisionRates,
    /// For diagnosis only: over the replicates both fits and the statistic succeeded in.
    pub conditional_on_valid_statistic: ConditionalRates,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hypothesis: Option<HypothesisRate>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gates: Vec<GateResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub statistic: Option<StatisticSummary>,
    /// The distinguishability statistic `n omega^2`, where the units give one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variance_statistic: Option<StatisticSummary>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub indeterminate_reasons: BTreeMap<String, usize>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub failures: BTreeMap<String, usize>,
    /// Up to three distinct reasons per failure.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub failure_examples: BTreeMap<String, Vec<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub endpoints: Vec<EndpointSummary>,
    /// Replicates in which one endpoint's term favours A and another's favours B.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_conflicts: Option<Rate>,
    pub fits_a: FitDiagnostics,
    pub fits_b: FitDiagnostics,
    /// Why the evaluation stopped where it did: `count` or `precision`.
    pub stopped_by: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConditionalRates {
    pub prefer_a: Rate,
    pub prefer_b: Rate,
    pub indeterminate: Rate,
}

/// A hypothesis scenario over its truth points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScenarioSummary {
    pub scenario: String,
    pub name: String,
    pub points: usize,
    /// The largest and smallest of the points' rates: the worst case of a type-I error is its
    /// maximum, of a power its minimum, over the declared points and nowhere else.
    pub maximum: f64,
    pub minimum: f64,
    /// The points' rates averaged by their declared weights.
    pub weighted_mean: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DesignReport {
    pub design: String,
    pub subjects: usize,
    pub informative_records: u64,
    pub thresholds: Vec<ResolvedThreshold>,
    pub cells: Vec<Cell>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scenarios: Vec<ScenarioSummary>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelSummary {
    pub label: String,
    pub model_hash: String,
    /// Estimated coordinates (`k`).
    pub coordinates: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StatisticDeclaration {
    pub kind: String,
    /// What the number is, in words, with its orientation.
    pub definition: String,
    /// The likelihood-ratio statistic's degrees of freedom.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub degrees_of_freedom: Option<usize>,
}

/// One observed dataset judged by the rule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObservedDataset {
    pub event_fingerprint: String,
    /// The objective both fits minimized, by its name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_name: Option<String>,
    #[serde(flatten)]
    pub status: DatasetStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub a: Option<FitSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b: Option<FitSummary>,
    pub thresholds: Vec<ResolvedThreshold>,
    /// Absent where the dataset has no statistic or the rule could not be applied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<Decision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub indeterminate_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_failure: Option<String>,
    /// One endpoint's term favours A while another's favours B.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_conflict: Option<bool>,
    /// What the decision says and does not say.
    pub statement: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    pub seed: u64,
    pub request_digest: String,
    pub interval_level: f64,
    /// How the replicates' random numbers are shared between cells.
    pub coupling: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DiscriminationReport {
    pub schema_version: String,
    pub a: ModelSummary,
    pub b: ModelSummary,
    pub statistic: StatisticDeclaration,
    /// The decision rule in words.
    pub rule: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed: Option<ObservedDataset>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub designs: Vec<DesignReport>,
    pub provenance: Provenance,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

/// The decision of one outcome under `rule`: `Ok(None)` where it has no statistic.
pub fn judge(
    rule: &ResolvedRule,
    outcome: &ReplicateOutcome,
) -> Result<Option<crate::decision::Judgement>, String> {
    let Some(statistic) = outcome.status.statistic() else {
        return Ok(None);
    };
    let boundary = [&outcome.a, &outcome.b]
        .into_iter()
        .flatten()
        .any(|fit| fit.boundary > 0);
    rule.decide(statistic, boundary).map(Some)
}

fn diagnostics(
    side: Side,
    outcomes: &[ReplicateOutcome],
    truth: Option<&BTreeMap<String, f64>>,
) -> FitDiagnostics {
    let fits: Vec<&FitSummary> = outcomes
        .iter()
        .filter_map(|outcome| match side {
            Side::A => outcome.a.as_ref(),
            Side::B => outcome.b.as_ref(),
        })
        .collect();
    let recovery = truth
        .map(|truth| {
            truth
                .iter()
                .filter_map(|(parameter, truth)| {
                    let estimates: Vec<f64> = fits
                        .iter()
                        .filter_map(|fit| fit.estimates.get(parameter).copied())
                        .collect();
                    let n = estimates.len();
                    (n > 0).then(|| {
                        let mean = estimates.iter().sum::<f64>() / n as f64;
                        Recovery {
                            parameter: parameter.clone(),
                            truth: *truth,
                            mean,
                            bias: mean - truth,
                            rmse: (estimates.iter().map(|e| (e - truth).powi(2)).sum::<f64>()
                                / n as f64)
                                .sqrt(),
                            fits: n,
                        }
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    FitDiagnostics {
        fitted: fits.len(),
        converged: fits.iter().filter(|fit| fit.converged).count(),
        at_boundary: fits.iter().filter(|fit| fit.boundary > 0).count(),
        starts_disagree: fits
            .iter()
            .filter(|fit| {
                fit.starts.iter().any(|start| {
                    start
                        .objective
                        .is_some_and(|objective| (objective - fit.objective).abs() > 1e-3)
                })
            })
            .count(),
        iterations: fits.iter().map(|fit| fit.iterations).sum(),
        recovery,
    }
}

/// What a cell is summarized from.
pub struct CellInputs<'a> {
    pub scenario: &'a str,
    pub point: &'a str,
    pub generator: &'a str,
    pub generating_side: Option<Side>,
    /// The generating model's population parameters at this truth point.
    pub truth: &'a BTreeMap<String, f64>,
    pub hypothesis: Option<Hypothesis>,
    pub requested: usize,
    pub stopped_by: &'a str,
    pub outcomes: &'a [ReplicateOutcome],
    pub rule: &'a ResolvedRule,
    pub gates: &'a Gates,
    pub level: f64,
}

/// The cell's decision counts alone: what the stopping rule reads.
pub fn decision_counts(rule: &ResolvedRule, outcomes: &[ReplicateOutcome]) -> [usize; 4] {
    let mut counts = [0; 4];
    for outcome in outcomes {
        let index = match judge(rule, outcome) {
            Ok(Some(judgement)) => match judgement.decision {
                Decision::PreferA => 0,
                Decision::PreferB => 1,
                Decision::Indeterminate => 2,
            },
            Ok(None) | Err(_) => 3,
        };
        counts[index] += 1;
    }
    counts
}

pub fn cell(inputs: &CellInputs<'_>) -> Cell {
    let outcomes = inputs.outcomes;
    let run = outcomes.len();
    let level = inputs.level;
    let mut counts = Counts {
        requested: inputs.requested,
        run,
        ..Counts::default()
    };
    let mut decisions = [0usize; 3];
    let mut indeterminate_reasons: BTreeMap<String, usize> = BTreeMap::new();
    let mut failures: BTreeMap<String, usize> = BTreeMap::new();
    let mut failure_examples: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut statistics = Vec::new();
    let mut variances = Vec::new();
    let mut evidence: Vec<&[EndpointEvidence]> = Vec::new();
    let mut conflicts = 0;
    let mut fail = |key: String, reason: Option<&str>| {
        *failures.entry(key.clone()).or_default() += 1;
        if let Some(reason) = reason {
            let examples = failure_examples.entry(key).or_default();
            if examples.len() < 3 && !examples.iter().any(|example| example == reason) {
                examples.push(reason.to_string());
            }
        }
    };
    for outcome in outcomes {
        if !matches!(outcome.status, DatasetStatus::SimulationFailed { .. }) {
            counts.simulated += 1;
        }
        counts.fitted_a += usize::from(outcome.a.is_some());
        counts.fitted_b += usize::from(outcome.b.is_some());
        let Some(statistic): Option<&StatisticValue> = outcome.status.statistic() else {
            fail(outcome.status.key(), outcome.status.reason());
            continue;
        };
        counts.statistic_valid += 1;
        statistics.push(statistic.value);
        if let Some(variance) = statistic.units.as_ref().and_then(|u| u.variance_statistic) {
            variances.push(variance);
        }
        if !statistic.endpoints.is_empty() {
            evidence.push(&statistic.endpoints);
            conflicts += usize::from(statistic.endpoint_conflict(0.0));
        }
        match judge(inputs.rule, outcome) {
            Ok(Some(judgement)) => match judgement.decision {
                Decision::PreferA => decisions[0] += 1,
                Decision::PreferB => decisions[1] += 1,
                Decision::Indeterminate => {
                    decisions[2] += 1;
                    if let Some(reason) = judgement.indeterminate {
                        *indeterminate_reasons.entry(reason.word()).or_default() += 1;
                    }
                }
            },
            Ok(None) => unreachable!("the outcome has a statistic"),
            Err(reason) => fail("decision_failed".into(), Some(&reason)),
        }
    }
    counts.decided = decisions[0] + decisions[1];
    counts.indeterminate = decisions[2];
    counts.failed = run - counts.decided - counts.indeterminate;
    let rates = DecisionRates {
        prefer_a: rate(decisions[0], run, level),
        prefer_b: rate(decisions[1], run, level),
        indeterminate: rate(decisions[2], run, level),
        failed: rate(counts.failed, run, level),
    };
    let judged = decisions.iter().sum::<usize>();
    let hypothesis = inputs.hypothesis.map(|hypothesis| {
        let count = match hypothesis.rejection {
            Decision::PreferA => decisions[0],
            Decision::PreferB => decisions[1],
            Decision::Indeterminate => 0,
        };
        HypothesisRate {
            role: hypothesis.role,
            rejection: hypothesis.rejection,
            name: match hypothesis.role {
                Role::Null => "type_one_error",
                Role::Alternative => "power",
            }
            .into(),
            rate: rate(count, run, level),
        }
    });
    let mut gates = Vec::new();
    if let Some(found) = &hypothesis {
        let observed = found.rate.rate;
        match (found.role, inputs.gates.type_one_error, inputs.gates.power) {
            (Role::Null, Some(gate), _) if run > 0 => {
                let region = binomial_region(run, gate.nominal, gate.region_level);
                let observed = observed.unwrap_or(f64::NAN);
                gates.push(GateResult {
                    gate: "type_one_error".into(),
                    outcome: if observed <= region[1] {
                        GateOutcome::Met
                    } else {
                        GateOutcome::NotMet
                    },
                    detail: format!(
                        "observed {observed} against the {} binomial region [{}, {}] of the \
                         nominal {} at {run} replicates; the gate is not met above the region",
                        gate.region_level, region[0], region[1], gate.nominal
                    ),
                });
            }
            (Role::Alternative, _, Some(gate)) => {
                if let Some(interval) = &found.rate.interval {
                    gates.push(GateResult {
                        gate: "power".into(),
                        outcome: if interval.lower >= gate.target {
                            GateOutcome::Met
                        } else if interval.upper < gate.target {
                            GateOutcome::NotMet
                        } else {
                            GateOutcome::Indeterminate
                        },
                        detail: format!(
                            "interval [{}, {}] against the target {}",
                            interval.lower, interval.upper, gate.target
                        ),
                    });
                }
            }
            _ => {}
        }
    }
    let endpoints = evidence
        .first()
        .map(|first| {
            first
                .iter()
                .map(|endpoint| {
                    let deltas: Vec<f64> = evidence
                        .iter()
                        .filter_map(|replicate| {
                            replicate
                                .iter()
                                .find(|other| other.endpoint == endpoint.endpoint)
                                .map(|other| other.delta)
                        })
                        .collect();
                    EndpointSummary {
                        endpoint: endpoint.endpoint.clone(),
                        endpoint_in_b: endpoint.endpoint_in_b.clone(),
                        mean_delta: deltas.iter().sum::<f64>() / deltas.len() as f64,
                        favours_b: deltas.iter().filter(|delta| **delta > 0.0).count(),
                        favours_a: deltas.iter().filter(|delta| **delta < 0.0).count(),
                        of: deltas.len(),
                    }
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let truth_of = |side: Side| (inputs.generating_side == Some(side)).then_some(inputs.truth);
    Cell {
        scenario: inputs.scenario.into(),
        point: inputs.point.into(),
        generator: inputs.generator.into(),
        counts,
        rates,
        conditional_on_valid_statistic: ConditionalRates {
            prefer_a: rate(decisions[0], judged, level),
            prefer_b: rate(decisions[1], judged, level),
            indeterminate: rate(decisions[2], judged, level),
        },
        hypothesis,
        gates,
        statistic: summarize(&statistics),
        variance_statistic: summarize(&variances),
        indeterminate_reasons,
        failures,
        failure_examples,
        endpoint_conflicts: (!evidence.is_empty()).then(|| rate(conflicts, evidence.len(), level)),
        endpoints,
        fits_a: diagnostics(Side::A, outcomes, truth_of(Side::A)),
        fits_b: diagnostics(Side::B, outcomes, truth_of(Side::B)),
        stopped_by: inputs.stopped_by.into(),
    }
}

/// Each hypothesis scenario of several truth points, over its points.
pub fn scenario_summaries(
    cells: &[Cell],
    weights: &BTreeMap<(String, String), f64>,
) -> Vec<ScenarioSummary> {
    let mut by_scenario: BTreeMap<&str, Vec<&Cell>> = BTreeMap::new();
    for cell in cells {
        if cell.hypothesis.is_some() {
            by_scenario.entry(&cell.scenario).or_default().push(cell);
        }
    }
    by_scenario
        .into_iter()
        .filter(|(_, cells)| cells.len() > 1)
        .filter_map(|(scenario, cells)| {
            let rated: Vec<(f64, f64)> = cells
                .iter()
                .filter_map(|cell| {
                    let rate = cell.hypothesis.as_ref()?.rate.rate?;
                    let weight = weights
                        .get(&(cell.scenario.clone(), cell.point.clone()))
                        .copied()
                        .unwrap_or(1.0);
                    Some((rate, weight))
                })
                .collect();
            if rated.is_empty() {
                return None;
            }
            let total: f64 = rated.iter().map(|(_, weight)| weight).sum();
            Some(ScenarioSummary {
                scenario: scenario.into(),
                name: cells[0].hypothesis.as_ref()?.name.clone(),
                points: rated.len(),
                maximum: rated.iter().map(|(rate, _)| *rate).fold(f64::MIN, f64::max),
                minimum: rated.iter().map(|(rate, _)| *rate).fold(f64::MAX, f64::min),
                weighted_mean: rated
                    .iter()
                    .map(|(rate, weight)| rate * weight)
                    .sum::<f64>()
                    / total,
            })
        })
        .collect()
}
