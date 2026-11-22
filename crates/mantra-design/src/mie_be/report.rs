//! `mantra.mie-bioequivalence-design-report/v1alpha1` (issue #237): the operating characteristics
//! of every candidate under every truth and arm, the gates, and the selection.

use std::collections::BTreeMap;

use mantra_engine::derived_metrics::report::RateInterval;
use mantra_engine::derived_metrics::request::{IntervalMethod, IntervalSpec};
use mantra_evidence::mie_be::Verdict;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::mie_be::evaluate::{StudyOutcome, StudyStatus};
use crate::mie_be::request::{MieBeDesignRequest, SelectionRule, TruthRole, UnqualifiedStudies};

pub const MIE_BE_DESIGN_REPORT_SCHEMA: &str = "mantra.mie-bioequivalence-design-report/v1alpha1";

pub const DESIGN_NON_CLAIMS: &str =
    "model-based study-design evidence for the MIE procedure under \
the declared truths, analysis and uncertainty arms; not evidence that any product is \
bioequivalent, and not a guarantee of regulatory adequacy; every probability is a Monte Carlo \
estimate over the stated number of simulated studies, with every failed study in its denominator";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MieBeDesignReport {
    pub schema_version: String,
    pub non_claims: String,
    pub request: MieBeDesignRequest,
    pub inputs: DesignInputs,
    /// How the studies of different candidates, truths and arms share random numbers.
    pub coupling: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub identifiability: Vec<CandidateScreen>,
    pub characteristics: Vec<OperatingCharacteristic>,
    pub assessments: Vec<CandidateAssessment>,
    pub selections: Vec<ArmSelection>,
    pub outcomes: Vec<StudyOutcome>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DesignInputs {
    pub analysis_model_hash: String,
    /// The canonical digest of the analysis template (the arm-independent part of the request
    /// every candidate is judged by).
    pub analysis_fingerprint: String,
    pub truth_model_hashes: BTreeMap<String, String>,
    pub design_template_fingerprint: String,
    pub scenario_fingerprint: String,
    pub engine_version: String,
}

/// The pre-fit screen of one candidate at one truth.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateScreen {
    pub candidate: String,
    pub truth: String,
    /// The identifiability state under the declared operator, or why there is none.
    pub state: String,
    pub operator: String,
    /// Why the state is indeterminate or unavailable, where the assessment says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numerical_rank: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null_dimension: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weak_dimension: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smallest_eigenvalue: Option<f64>,
    /// The parameters loading on each null or weak direction.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub weak_or_null_directions: Vec<Vec<String>>,
    pub screened_out: bool,
}

/// One arm, candidate and truth.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OperatingCharacteristic {
    pub arm: String,
    pub candidate: String,
    pub truth: String,
    pub role: TruthRole,
    pub true_gmr: f64,
    /// Every simulated study: the unconditional denominator.
    pub studies: usize,
    pub status_counts: BTreeMap<String, usize>,
    /// Studies left out of the rate's denominator: those whose uncertainty was unqualified,
    /// under `gates.unqualified_studies: excluded`. Absent when none was left out.
    #[serde(default, skip_serializing_if = "mantra_types::omit::none")]
    pub excluded_from_rate: usize,
    pub be_passes: usize,
    /// `be_passes / (studies - excluded_from_rate)`: a type-I error at a null truth, power at
    /// an alternative.
    pub be_rate: f64,
    pub be_interval: RateInterval,
    /// Among analysed studies only: a diagnostic, never a replacement for `be_rate`.
    pub conditional_be_rate: Option<f64>,
    /// Verdicts of the analysed studies.
    pub verdicts: BTreeMap<String, usize>,
    pub metrics: Vec<MetricCharacteristic>,
    /// The mean fitted value of each treatment effect over the fitted studies.
    pub mean_effect_estimates: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricCharacteristic {
    pub metric: String,
    pub analysed: usize,
    /// The fraction of analysed studies whose interval contains the declared true GMR.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coverage: Option<f64>,
    /// The mean of `ln upper - ln lower`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_log_width: Option<f64>,
    /// The mean of `ln median - ln true GMR`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_log_bias: Option<f64>,
    pub passes: usize,
}

/// A gate's outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GateOutcome {
    Met,
    NotMet,
    /// The Monte Carlo interval overlaps the threshold: more replicates are required.
    Indeterminate,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TypeOneErrorGate {
    pub truth: String,
    pub rate: f64,
    pub interval: RateInterval,
    /// The binomial prediction region of the nominal rate at this many studies.
    pub region: [f64; 2],
    /// The observed rate lies in the region (calibrated, neither inflated nor deflated).
    pub calibrated: bool,
    /// Controlled: the observed rate is not above the region.
    pub outcome: GateOutcome,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PowerGate {
    pub truth: String,
    pub rate: f64,
    pub interval: RateInterval,
    pub target: f64,
    pub outcome: GateOutcome,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateAssessment {
    pub arm: String,
    pub candidate: String,
    pub total_subjects: usize,
    pub samples_per_subject: usize,
    pub type_one_error: Vec<TypeOneErrorGate>,
    pub power: Vec<PowerGate>,
    pub fit_failure_rate: f64,
    pub uncertainty_failure_rate: f64,
    pub screened_out: bool,
    pub verdict: GateOutcome,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArmSelection {
    pub arm: String,
    pub rule: SelectionRule,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<String>,
    pub adequate: Vec<String>,
    pub indeterminate: Vec<String>,
    pub not_adequate: Vec<String>,
    /// Candidates whose power falls where a larger candidate of the same schedule has less.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nonmonotone: Vec<String>,
}

/// `P(Bin(n, p) <= k)`.
fn binomial_cdf(k: usize, n: usize, p: f64) -> f64 {
    if k >= n {
        return 1.0;
    }
    mantra_model::special::regularized_incomplete_beta(1.0 - p, (n - k) as f64, (k + 1) as f64)
}

/// The central binomial prediction region of the rate `p` over `n` studies at `level`, as rates.
pub fn binomial_region(n: usize, p: f64, level: f64) -> [f64; 2] {
    let tail = (1.0 - level) / 2.0;
    let low = (0..=n)
        .find(|&k| binomial_cdf(k, n, p) >= tail)
        .unwrap_or(0);
    let high = (0..=n)
        .find(|&k| binomial_cdf(k, n, p) >= 1.0 - tail)
        .unwrap_or(n);
    [low as f64 / n as f64, high as f64 / n as f64]
}

fn interval(passes: usize, studies: usize, level: f64) -> RateInterval {
    mantra_engine::derived_metrics::rate_interval(
        passes,
        studies,
        IntervalSpec {
            method: IntervalMethod::ClopperPearson,
            level,
        },
    )
    .unwrap_or(RateInterval {
        method: IntervalMethod::ClopperPearson,
        level,
        lower: 0.0,
        upper: 1.0,
    })
}

fn mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

/// The operating characteristic of one arm, candidate and truth from its outcomes.
pub fn characteristic(
    request: &MieBeDesignRequest,
    arm: &str,
    candidate: &str,
    truth: &crate::mie_be::request::TruthSpec,
    outcomes: &[&StudyOutcome],
) -> OperatingCharacteristic {
    let studies = outcomes.len();
    let mut status_counts = BTreeMap::new();
    let mut verdicts = BTreeMap::new();
    for outcome in outcomes {
        *status_counts
            .entry(outcome.status.key().to_string())
            .or_insert(0) += 1;
        if let StudyStatus::Analysed { verdict, .. } = &outcome.status {
            *verdicts
                .entry(format!("{verdict:?}").to_lowercase())
                .or_insert(0) += 1;
        }
    }
    let be_passes = outcomes.iter().filter(|o| o.status.passed()).count();
    let analysed = status_counts.get("analysed").copied().unwrap_or(0);
    let excluded_from_rate = match request.gates.unqualified_studies {
        UnqualifiedStudies::CountedNotBioequivalent => 0,
        UnqualifiedStudies::Excluded => outcomes
            .iter()
            .filter(|o| matches!(o.status, StudyStatus::UncertaintyUnqualified { .. }))
            .count(),
    };
    let rate_studies = studies - excluded_from_rate;
    let ln_true = mantra_types::math::ln(truth.true_gmr);
    let metrics = request
        .analysis
        .mie
        .metrics
        .iter()
        .map(|metric| {
            let rows: Vec<&crate::mie_be::evaluate::MetricOutcome> = outcomes
                .iter()
                .filter_map(|outcome| match &outcome.status {
                    StudyStatus::Analysed { metrics, .. } => {
                        metrics.iter().find(|m| m.metric == metric.metric.id)
                    }
                    _ => None,
                })
                .collect();
            let bounded: Vec<(f64, f64)> = rows
                .iter()
                .filter_map(|row| row.lower.zip(row.upper))
                .collect();
            let covered = bounded
                .iter()
                .filter(|(lower, upper)| *lower <= truth.true_gmr && truth.true_gmr <= *upper)
                .count();
            let widths: Vec<f64> = bounded
                .iter()
                .map(|(lower, upper)| {
                    mantra_types::math::ln(*upper) - mantra_types::math::ln(*lower)
                })
                .collect();
            let biases: Vec<f64> = rows
                .iter()
                .filter_map(|row| row.median)
                .map(|median| mantra_types::math::ln(median) - ln_true)
                .collect();
            MetricCharacteristic {
                metric: metric.metric.id.clone(),
                analysed: rows.len(),
                coverage: (!bounded.is_empty()).then(|| covered as f64 / bounded.len() as f64),
                mean_log_width: mean(&widths),
                mean_log_bias: mean(&biases),
                passes: rows
                    .iter()
                    .filter(|row| row.verdict == Verdict::Pass)
                    .count(),
            }
        })
        .collect();
    let mut sums: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for outcome in outcomes {
        for (id, value) in &outcome.estimates {
            sums.entry(id.clone()).or_default().push(*value);
        }
    }
    OperatingCharacteristic {
        arm: arm.into(),
        candidate: candidate.into(),
        truth: truth.id.clone(),
        role: truth.role,
        true_gmr: truth.true_gmr,
        studies,
        status_counts,
        excluded_from_rate,
        be_passes,
        be_rate: be_passes as f64 / rate_studies.max(1) as f64,
        be_interval: interval(be_passes, rate_studies, request.gates.interval_level),
        conditional_be_rate: (analysed > 0).then(|| be_passes as f64 / analysed as f64),
        verdicts,
        metrics,
        mean_effect_estimates: sums
            .into_iter()
            .filter_map(|(id, values)| mean(&values).map(|value| (id, value)))
            .collect(),
    }
}

/// A candidate's gates under one arm.
pub fn assess(
    request: &MieBeDesignRequest,
    arm: &str,
    candidate: &crate::mie_be::request::CandidateSpec,
    characteristics: &[&OperatingCharacteristic],
    screened_out: bool,
) -> CandidateAssessment {
    let gates = request.gates;
    let mut reasons = Vec::new();
    let mut type_one_error = Vec::new();
    let mut power = Vec::new();
    let mut studies = 0usize;
    let mut fit_failures = 0usize;
    let mut uncertainty_failures = 0usize;
    for c in characteristics {
        studies += c.studies;
        let count = |key: &str| c.status_counts.get(key).copied().unwrap_or(0);
        fit_failures +=
            count("fit_failed") + count("fit_not_converged") + count("simulation_failed");
        uncertainty_failures += count("uncertainty_failed") + count("uncertainty_unqualified");
        match c.role {
            TruthRole::NullLower | TruthRole::NullUpper => {
                let region = binomial_region(
                    c.studies - c.excluded_from_rate,
                    gates.nominal_type_one_error,
                    gates.type_one_error_region_level,
                );
                let outcome = if c.be_rate <= region[1] {
                    GateOutcome::Met
                } else {
                    GateOutcome::NotMet
                };
                if outcome == GateOutcome::NotMet {
                    reasons.push(format!(
                        "type-I error {:.4} at `{}` is above the region [{:.4}, {:.4}]",
                        c.be_rate, c.truth, region[0], region[1]
                    ));
                }
                type_one_error.push(TypeOneErrorGate {
                    truth: c.truth.clone(),
                    rate: c.be_rate,
                    interval: c.be_interval.clone(),
                    region,
                    calibrated: region[0] <= c.be_rate && c.be_rate <= region[1],
                    outcome,
                });
            }
            TruthRole::Alternative => {
                let outcome = if c.be_interval.lower >= gates.power_target {
                    GateOutcome::Met
                } else if c.be_interval.upper < gates.power_target {
                    GateOutcome::NotMet
                } else {
                    GateOutcome::Indeterminate
                };
                match outcome {
                    GateOutcome::NotMet => reasons.push(format!(
                        "power {:.4} at `{}` is below the target {}",
                        c.be_rate, c.truth, gates.power_target
                    )),
                    GateOutcome::Indeterminate => reasons.push(format!(
                        "the power interval [{:.4}, {:.4}] at `{}` contains the target {}: more \
                         replicates are required",
                        c.be_interval.lower, c.be_interval.upper, c.truth, gates.power_target
                    )),
                    GateOutcome::Met => {}
                }
                power.push(PowerGate {
                    truth: c.truth.clone(),
                    rate: c.be_rate,
                    interval: c.be_interval.clone(),
                    target: gates.power_target,
                    outcome,
                });
            }
        }
    }
    let fit_failure_rate = fit_failures as f64 / studies.max(1) as f64;
    let uncertainty_failure_rate = uncertainty_failures as f64 / studies.max(1) as f64;
    if fit_failure_rate > gates.max_fit_failure_rate {
        reasons.push(format!(
            "the fit failed in {fit_failure_rate:.4} of studies, above {}",
            gates.max_fit_failure_rate
        ));
    }
    if uncertainty_failure_rate > gates.max_uncertainty_failure_rate {
        reasons.push(format!(
            "the uncertainty failed or was unqualified in {uncertainty_failure_rate:.4} of \
             studies, above {}",
            gates.max_uncertainty_failure_rate
        ));
    }
    if screened_out {
        reasons.push("the pre-fit screen found a null direction".into());
    }
    let not_met = screened_out
        || fit_failure_rate > gates.max_fit_failure_rate
        || uncertainty_failure_rate > gates.max_uncertainty_failure_rate
        || type_one_error
            .iter()
            .any(|g| g.outcome == GateOutcome::NotMet)
        || power.iter().any(|g| g.outcome == GateOutcome::NotMet);
    let indeterminate = power
        .iter()
        .any(|g| g.outcome == GateOutcome::Indeterminate);
    CandidateAssessment {
        arm: arm.into(),
        candidate: candidate.id.clone(),
        total_subjects: candidate.total_subjects(),
        samples_per_subject: candidate.samples_per_subject(),
        type_one_error,
        power,
        fit_failure_rate,
        uncertainty_failure_rate,
        screened_out,
        verdict: if not_met {
            GateOutcome::NotMet
        } else if indeterminate {
            GateOutcome::Indeterminate
        } else {
            GateOutcome::Met
        },
        reasons,
    }
}

/// The arm's selection among its assessed candidates.
pub fn select(
    request: &MieBeDesignRequest,
    arm: &str,
    assessments: &[&CandidateAssessment],
    characteristics: &[OperatingCharacteristic],
) -> ArmSelection {
    let by = |verdict: GateOutcome| -> Vec<String> {
        assessments
            .iter()
            .filter(|a| a.verdict == verdict)
            .map(|a| a.candidate.clone())
            .collect()
    };
    let adequate: Vec<&&CandidateAssessment> = assessments
        .iter()
        .filter(|a| a.verdict == GateOutcome::Met)
        .collect();
    let selected = match request.selection {
        SelectionRule::ReportOnly => None,
        SelectionRule::MinimumTotalSubjects => adequate
            .iter()
            .min_by_key(|a| (a.total_subjects, a.total_subjects * a.samples_per_subject))
            .map(|a| a.candidate.clone()),
        SelectionRule::MinimumTotalSamples => adequate
            .iter()
            .min_by_key(|a| (a.total_subjects * a.samples_per_subject, a.total_subjects))
            .map(|a| a.candidate.clone()),
    };
    // Power that falls with more subjects on one schedule.
    let mut nonmonotone = Vec::new();
    for truth in request
        .truths
        .iter()
        .filter(|truth| truth.role == TruthRole::Alternative)
    {
        for a in &request.candidates {
            for b in &request.candidates {
                if a.schedule == b.schedule && a.total_subjects() < b.total_subjects() {
                    let rate = |candidate: &str| {
                        characteristics
                            .iter()
                            .find(|c| {
                                c.arm == arm && c.candidate == candidate && c.truth == truth.id
                            })
                            .map(|c| c.be_rate)
                    };
                    if let (Some(small), Some(large)) = (rate(&a.id), rate(&b.id)) {
                        if large < small && !nonmonotone.contains(&b.id) {
                            nonmonotone.push(b.id.clone());
                        }
                    }
                }
            }
        }
    }
    ArmSelection {
        arm: arm.into(),
        rule: request.selection,
        selected,
        adequate: by(GateOutcome::Met),
        indeterminate: by(GateOutcome::Indeterminate),
        not_adequate: by(GateOutcome::NotMet),
        nonmonotone,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_binomial_region_of_five_percent_over_500_studies_is_the_papers() {
        // Chen et al. (2024): 3.2%-7.0% for 500 simulated studies at a nominal 5%.
        let region = binomial_region(500, 0.05, 0.95);
        assert!((region[0] - 0.032).abs() < 1e-12, "{region:?}");
        assert!((region[1] - 0.070).abs() < 1e-12, "{region:?}");
    }
}
