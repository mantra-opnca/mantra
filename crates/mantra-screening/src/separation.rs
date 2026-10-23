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

/// The typical subject's predictions under `plan`: every random effect at zero, the occasion
/// effects of an occasion-level plan included (one zero kappa per occasion group of the subject's
/// own schedule).
pub fn typical_predictions(
    plan: &ExecutableModelPlan,
    subject: &mantra_data::SubjectEvents,
    solver: GenericOdeSolverPolicy,
) -> mantra_types::Result<Vec<Prediction>> {
    match &plan.occasion_block {
        Some(block) => {
            let schedule = mantra_engine::occasions::build_subject_schedule(&block.rule, subject)?;
            let latent =
                vec![0.0; plan.eta_ids.len() + block.kappa_ids.len() * schedule.groups.len()];
            mantra_engine::occasion_execution::simulate_subject_occasion_aware(
                plan, subject, &schedule, &latent, solver,
            )
        }
        None => simulate_subject(plan, subject, &vec![0.0; plan.eta_ids.len()], solver),
    }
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
    let mut sum_a = 0.0;
    let mut sum_b = 0.0;
    for subject in &population.subjects {
        let predictions_a = match typical_predictions(plan_a, subject, solver) {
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
        let predictions_b = match typical_predictions(plan_b, subject, solver) {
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

/// The name of the first-order marginal-law separation (`SeparationLaw::FirstOrderMarginalLaws`).
pub const POPULATION_SEPARATION_NAME: &str =
    "local_fisher_rao_quadratic_form_of_first_order_marginal_laws/v1";

/// What the first-order marginal-law separation is, stated in the report beside its values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationSeparationDeclaration {
    pub name: String,
    pub law: String,
    pub linearization: String,
    pub form: String,
    pub records: String,
    pub is_a_distance: bool,
    pub note: String,
}

impl Default for PopulationSeparationDeclaration {
    fn default() -> Self {
        Self {
            name: POPULATION_SEPARATION_NAME.into(),
            law:
                "per subject, the Gaussian law of the observed records N(mu, Sigma), mu = f(theta, \
                  0) and Sigma = J P J^T + diag(Var(y | mu)), J the latent Jacobian at zero and P its \
                 prior covariance (Omega, and on an occasion-level plan Omega and Pi once per \
                 occasion group), each candidate at its fitted \
                  point"
                    .into(),
            linearization: "first order in the random effects at eta = 0 (J = d f / d eta at eta \
                            = 0): a named approximation of the marginal law, not the Laplace \
                            marginal the fit's objective uses"
                .into(),
            form: "sum over subjects of (mu_A - mu_B)^T Sigma^-1 (mu_A - mu_B) + 1/2 tr((Sigma^-1 \
                   (Sigma_A - Sigma_B))^2), Sigma the law's own covariance, under each law in \
                   turn; the minimum is what the policy compares with its threshold"
                .into(),
            records: "observed records only; censored, missing, excluded and aggregate records \
                      are counted and skipped"
                .into(),
            is_a_distance: false,
            note: "The Fisher-Rao quadratic form of two Gaussian laws at one of them: a local \
                   second-order quantity, about twice the Kullback-Leibler divergence only where \
                   the covariances differ little, and far larger than it where they differ by an \
                   order of their own size. Not a Fisher-Rao distance (no path). Unlike the \
                   eta-zero separation of the predicted laws, it sees a difference in the random \
                   effects' structure: two candidates that predict the same typical curve with \
                   different between-subject variability are separated by their covariances."
                .into(),
        }
    }
}

/// Lower-triangular solve `L x = b`.
#[allow(clippy::needless_range_loop)]
fn forward_solve(lower: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut x = vec![0.0; n];
    for i in 0..n {
        let mut v = b[i];
        for (k, xk) in x.iter().enumerate().take(i) {
            v -= lower[i][k] * xk;
        }
        x[i] = v / lower[i][i];
    }
    x
}

/// `||L^-1 D L^-T||_F^2` for a symmetric `D`.
#[allow(clippy::needless_range_loop)]
fn whitened_frobenius(lower: &[Vec<f64>], d: &[Vec<f64>]) -> f64 {
    let n = d.len();
    // Columns of L^-1 D, then rows of (L^-1 D) L^-T = L^-1 (L^-1 D)^T.
    let columns: Vec<Vec<f64>> = (0..n)
        .map(|j| forward_solve(lower, &(0..n).map(|i| d[i][j]).collect::<Vec<_>>()))
        .collect();
    let mut total = 0.0;
    for i in 0..n {
        let row: Vec<f64> = (0..n).map(|j| columns[j][i]).collect();
        let whitened = forward_solve(lower, &row);
        total += whitened.iter().map(|v| v * v).sum::<f64>();
    }
    total
}

/// One record's prediction at the zero latent vector and its Jacobian with respect to it.
type LatentRow = (Prediction, Vec<f64>);

/// One law's observed rows of one subject: keyed by row and endpoint, the mean and the marginal
/// covariance in that order.
struct SubjectLaw {
    keys: Vec<(usize, usize)>,
    mean: Vec<f64>,
    covariance: Vec<Vec<f64>>,
}

#[allow(clippy::needless_range_loop)]
fn subject_law(
    plan: &ExecutableModelPlan,
    subject: &mantra_data::SubjectEvents,
    solver: GenericOdeSolverPolicy,
    skipped: &mut SkippedRecords,
    count_skipped: bool,
) -> std::result::Result<SubjectLaw, String> {
    let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject)
        .map_err(|e| format!("covariate_binding_failed: {e}"))?;
    let plan = bound.as_ref().unwrap_or(plan);
    // The latent vector at zero, its prior covariance and each record's Jacobian with respect to
    // it: `eta` with Omega, and on an occasion-level plan `[eta; kappa_group_0; ...]` with Omega
    // and Pi once per occasion group of the subject's schedule.
    let q = plan.eta_ids.len();
    let (rows, prior): (Vec<LatentRow>, Vec<Vec<f64>>) = match &plan.occasion_block {
        Some(block) => {
            let schedule = mantra_engine::occasions::build_subject_schedule(&block.rule, subject)
                .map_err(|e| format!("occasion_schedule_failed: {e}"))?;
            let r = block.kappa_ids.len();
            let groups = schedule.groups.len();
            let latent = vec![0.0; q + r * groups];
            let joint =
                mantra_engine::occasion_execution::simulate_subject_occasion_aware_with_joint_sensitivities(
                    plan, subject, &schedule, &latent, solver,
                )
                .map_err(|e| format!("subject_simulation_failed: {e}"))?;
            let n = q + r * groups;
            let mut prior = vec![vec![0.0; n]; n];
            for a in 0..q {
                for b in 0..q {
                    prior[a][b] = plan.omega[a][b];
                }
            }
            for g in 0..groups {
                let base = q + r * g;
                for a in 0..r {
                    for b in 0..r {
                        prior[base + a][base + b] = block.pi[a][b];
                    }
                }
            }
            (
                joint
                    .into_iter()
                    .map(|j| (j.prediction, j.latent_gradient))
                    .collect(),
                prior,
            )
        }
        None => {
            let eta = vec![0.0; q];
            let sensitivities =
                mantra_engine::eta_first_order_sensitivities(plan, subject, &eta, solver)
                    .map_err(|e| format!("subject_simulation_failed: {e}"))?;
            (
                sensitivities
                    .into_iter()
                    .map(|s| (s.prediction, s.eta_derivatives))
                    .collect(),
                plan.omega.clone(),
            )
        }
    };
    let mut keys = Vec::new();
    let mut mean = Vec::new();
    let mut jacobian: Vec<Vec<f64>> = Vec::new();
    let mut variance = Vec::new();
    for (p, gradient) in &rows {
        match p.record_state {
            PredictionRecordState::Observed => {}
            other => {
                if count_skipped {
                    match other {
                        PredictionRecordState::Censored => skipped.censored += 1,
                        PredictionRecordState::Missing => skipped.missing += 1,
                        PredictionRecordState::Excluded => skipped.excluded += 1,
                        PredictionRecordState::Aggregate => skipped.aggregate += 1,
                        PredictionRecordState::Observed => {}
                    }
                }
                continue;
            }
        }
        let v = plan
            .endpoint_residual(p.endpoint)
            .variance(p.prediction, p.lag);
        if !(v > 0.0 && v.is_finite() && p.prediction.is_finite()) {
            return Err(format!(
                "zero_or_nonfinite_variance: row {} of {}",
                p.source_row, subject.subject.0
            ));
        }
        keys.push((p.source_row, p.endpoint));
        mean.push(p.prediction);
        jacobian.push(gradient.clone());
        variance.push(v);
    }
    let n = mean.len();
    let q = prior.len();
    let omega = &prior;
    let mut covariance = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut value = 0.0;
            for a in 0..q {
                if jacobian[i][a] == 0.0 {
                    continue;
                }
                for b in 0..q {
                    value += jacobian[i][a] * omega[a][b] * jacobian[j][b];
                }
            }
            covariance[i][j] = value;
            covariance[j][i] = value;
        }
        covariance[i][i] += variance[i];
    }
    Ok(SubjectLaw {
        keys,
        mean,
        covariance,
    })
}

/// The first-order marginal-law separation of `plan_a` and `plan_b` over `population`: per
/// subject, the Gaussian Fisher-Rao quadratic form of the two candidates' first-order marginal
/// laws of the observed records, under each law in turn, summed (see
/// [`PopulationSeparationDeclaration`]). A covariance with no Cholesky factor is a failed pair,
/// never damped.
pub fn population_separation(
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
        if plan.period_block.is_some() || !plan.group_chain.is_empty() {
            pair.status = StageStatus::Unsupported;
            pair.reason = Some("first_order_marginal_law_not_defined_for_this_level".into());
            return pair;
        }
    }
    let fail = |pair: &mut PairSeparation, reason: String| {
        pair.status = StageStatus::Failed;
        pair.reason = Some(reason);
    };
    let mut sum_a = 0.0;
    let mut sum_b = 0.0;
    for subject in &population.subjects {
        let mut skipped = SkippedRecords::default();
        let law_a = match subject_law(plan_a, subject, solver, &mut skipped, true) {
            Ok(l) => l,
            Err(e) => {
                fail(&mut pair, format!("{e} ({a})"));
                return pair;
            }
        };
        let law_b = match subject_law(plan_b, subject, solver, &mut skipped, false) {
            Ok(l) => l,
            Err(e) => {
                fail(&mut pair, format!("{e} ({b})"));
                return pair;
            }
        };
        pair.records_skipped.censored += skipped.censored;
        pair.records_skipped.missing += skipped.missing;
        pair.records_skipped.excluded += skipped.excluded;
        pair.records_skipped.aggregate += skipped.aggregate;
        if law_a.keys != law_b.keys {
            fail(
                &mut pair,
                format!(
                    "record_mismatch: the two candidates observe different records of {}",
                    subject.subject.0
                ),
            );
            return pair;
        }
        if law_a.keys.is_empty() {
            continue;
        }
        let n = law_a.mean.len();
        let delta_mean: Vec<f64> = (0..n).map(|i| law_a.mean[i] - law_b.mean[i]).collect();
        let delta_cov: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| law_a.covariance[i][j] - law_b.covariance[i][j])
                    .collect()
            })
            .collect();
        for (law, sum, id) in [(&law_a, &mut sum_a, a), (&law_b, &mut sum_b, b)] {
            let lower = match mantra_model::cholesky(&law.covariance) {
                Ok(l) => l,
                Err(_) => {
                    fail(
                        &mut pair,
                        format!(
                            "first_order_marginal_covariance_not_positive_definite: {id} on {}",
                            subject.subject.0
                        ),
                    );
                    return pair;
                }
            };
            let whitened = forward_solve(&lower, &delta_mean);
            let mean_term: f64 = whitened.iter().map(|v| v * v).sum();
            let covariance_term = 0.5 * whitened_frobenius(&lower, &delta_cov);
            *sum += mean_term + covariance_term;
        }
        pair.records_summed += n as u64;
    }
    pair.under_law_of_a = Some(sum_a);
    pair.under_law_of_b = Some(sum_b);
    pair.minimum = Some(sum_a.min(sum_b));
    pair
}
