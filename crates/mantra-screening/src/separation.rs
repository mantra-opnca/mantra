//! The local Fisher-Rao quadratic separation of two candidates' predicted laws (issue #50):
//! `sum over observed records of (mu_A - mu_B)^2 * I(mu)`, where `mu` is each candidate's
//! prediction at the zero random effect of its fitted plan and `I(mu) = 1 / Var(y | mu)` is the
//! expected Fisher information of the record's observation law about its mean under the
//! declared candidate's residual model. It is a quadratic form in the observation-mean chart of
//! the named Gaussian law, evaluated under each law and reported as both; it is not a distance
//! and is not called one. A record whose law is not of the built-in normal family has no such
//! information here, and the pair is `unsupported` by name.

use std::collections::BTreeMap;

use mantra_data::SegmentedPopulation;
use mantra_engine::{simulate_subject, Prediction, PredictionRecordState};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, ResidualError};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::stages::StageStatus;

pub const SEPARATION_NAME: &str = "local_fisher_rao_quadratic_separation_of_predicted_laws/v1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SeparationDeclaration {
    pub name: String,
    pub chart: String,
    pub random_effects: String,
    pub expectation: String,
    pub records: String,
    pub units: String,
    pub is_a_distance: bool,
    pub note: String,
}

impl Default for SeparationDeclaration {
    fn default() -> Self {
        Self {
            name: SEPARATION_NAME.into(),
            chart: "observation_mean".into(),
            random_effects: "eta_zero".into(),
            expectation: "expected Fisher information of the observation law about its mean under \
                          the declared candidate's residual model"
                .into(),
            records: "observed records only; censored, missing, excluded and aggregate records \
                      are counted and skipped"
                .into(),
            units: "sum over observed records of squared standardized mean differences".into(),
            is_a_distance: false,
            note:
                "A local quadratic separation of two predicted laws at the zero random effect of \
                   each candidate's fitted plan, under each law in turn; the minimum is what the \
                   policy compares with its declared threshold. Not a Fisher-Rao distance (no \
                   path), and not a population information: the random effects are held at zero."
                    .into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SkippedRecords {
    pub censored: u64,
    pub missing: u64,
    pub excluded: u64,
    pub aggregate: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PairSeparation {
    pub a: String,
    pub b: String,
    pub status: StageStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub under_law_of_a: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub under_law_of_b: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum: Option<f64>,
    pub records_summed: u64,
    pub records_skipped: SkippedRecords,
}

/// Whether the law is of the built-in normal family, whose information about its mean is the
/// reciprocal of its variance.
fn normal_family(residual: &ResidualError) -> bool {
    matches!(
        residual,
        ResidualError::Additive { .. }
            | ResidualError::Proportional { .. }
            | ResidualError::Combined { .. }
            | ResidualError::Power { .. }
            | ResidualError::CombinedSd { .. }
    )
}

fn information_about_mean(residual: &ResidualError, prediction: &Prediction) -> Option<f64> {
    if !normal_family(residual) {
        return None;
    }
    let variance = residual.variance(prediction.prediction, prediction.lag);
    (variance > 0.0 && variance.is_finite()).then(|| 1.0 / variance)
}

/// The separation of the laws of `plan_a` and `plan_b` over `population`.
pub fn separation(
    a: &str,
    b: &str,
    plan_a: &ExecutableModelPlan,
    plan_b: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    solver: GenericOdeSolverPolicy,
) -> PairSeparation {
    let mut pair = PairSeparation {
        a: a.into(),
        b: b.into(),
        status: StageStatus::Completed,
        reason: None,
        under_law_of_a: None,
        under_law_of_b: None,
        minimum: None,
        records_summed: 0,
        records_skipped: SkippedRecords::default(),
    };
    for plan in [plan_a, plan_b] {
        for endpoint in 0..plan.endpoint_count() {
            if !normal_family(plan.endpoint_residual(endpoint)) {
                pair.status = StageStatus::Unsupported;
                pair.reason = Some("observation_law_not_normal_family".into());
                return pair;
            }
        }
    }
    let eta_a = vec![0.0; plan_a.eta_ids.len()];
    let eta_b = vec![0.0; plan_b.eta_ids.len()];
    let mut sum_a = 0.0;
    let mut sum_b = 0.0;
    for subject in &population.subjects {
        let predictions_a = match simulate_subject(plan_a, subject, &eta_a, solver) {
            Ok(p) => p,
            Err(error) => {
                pair.status = StageStatus::Failed;
                pair.reason = Some(format!(
                    "subject_simulation_failed: {a} on {}: {error}",
                    subject.subject.0
                ));
                return pair;
            }
        };
        let predictions_b = match simulate_subject(plan_b, subject, &eta_b, solver) {
            Ok(p) => p,
            Err(error) => {
                pair.status = StageStatus::Failed;
                pair.reason = Some(format!(
                    "subject_simulation_failed: {b} on {}: {error}",
                    subject.subject.0
                ));
                return pair;
            }
        };
        let by_row: BTreeMap<(usize, usize), &Prediction> = predictions_b
            .iter()
            .map(|p| ((p.source_row, p.endpoint), p))
            .collect();
        for pa in &predictions_a {
            let Some(pb) = by_row.get(&(pa.source_row, pa.endpoint)) else {
                pair.status = StageStatus::Failed;
                pair.reason = Some(format!(
                    "record_mismatch: row {} of {} is predicted by {a} and not by {b}",
                    pa.source_row, subject.subject.0
                ));
                return pair;
            };
            match pa.record_state {
                PredictionRecordState::Observed => {}
                PredictionRecordState::Censored => {
                    pair.records_skipped.censored += 1;
                    continue;
                }
                PredictionRecordState::Missing => {
                    pair.records_skipped.missing += 1;
                    continue;
                }
                PredictionRecordState::Excluded => {
                    pair.records_skipped.excluded += 1;
                    continue;
                }
                PredictionRecordState::Aggregate => {
                    pair.records_skipped.aggregate += 1;
                    continue;
                }
            }
            let difference = pa.prediction - pb.prediction;
            let info_a = information_about_mean(plan_a.endpoint_residual(pa.endpoint), pa);
            let info_b = information_about_mean(plan_b.endpoint_residual(pb.endpoint), pb);
            let (Some(info_a), Some(info_b)) = (info_a, info_b) else {
                pair.status = StageStatus::Failed;
                pair.reason = Some(format!(
                    "zero_or_nonfinite_variance: row {} of {}",
                    pa.source_row, subject.subject.0
                ));
                return pair;
            };
            sum_a += difference * difference * info_a;
            sum_b += difference * difference * info_b;
            pair.records_summed += 1;
        }
    }
    pair.under_law_of_a = Some(sum_a);
    pair.under_law_of_b = Some(sum_b);
    pair.minimum = Some(sum_a.min(sum_b));
    pair
}
