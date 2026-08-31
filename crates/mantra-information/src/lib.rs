//! Explicitly typed information operators.

use mantra_data::{EventKind, SegmentedPopulation, SubjectEvents};
use mantra_engine::{evaluate_subject, simulate_subject, solve_cholesky, PredictionRecordState};
use mantra_manifolds::SpdPoint;
use mantra_model::{cholesky, ExecutableModelPlan, ResidualError, RuntimePolicy};
use mantra_types::{MantraError, Result, SemanticId, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InformationKind {
    IndividualExpectedFimAtEtaZero,
    ConditionalGaussNewton,
    PopulationObservedHessian,
    SubjectScoreOuterProduct,
    OmegaExpectedInformationLogCholesky,
    ResidualExpectedInformationLogPositive,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InformationMatrix {
    pub kind: InformationKind,
    pub parameters: Vec<String>,
    pub chart: String,
    pub expectation: String,
    pub random_effect_treatment: String,
    pub observation_model: String,
    pub censoring_treatment: String,
    pub missing_treatment: String,
    pub regularization: f64,
    pub factorization_status: String,
    pub values: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectInformationContribution {
    pub subject: SubjectId,
    pub values: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordInformationContribution {
    pub subject: SubjectId,
    pub source_row: usize,
    pub time: f64,
    pub record_state: String,
    pub included: bool,
    pub treatment: String,
    pub values: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InformationDecomposition {
    pub information: InformationMatrix,
    pub subjects: Vec<SubjectInformationContribution>,
    pub records: Vec<RecordInformationContribution>,
}

fn with_log_fixed(model: &ExecutableModelPlan, coordinates: &[f64]) -> Result<ExecutableModelPlan> {
    model.with_fixed_log_coordinates(coordinates)
}

pub fn fixed_log_coordinates(model: &ExecutableModelPlan) -> Vec<f64> {
    model.fixed_log_coordinates()
}

fn fisher_weight(error: &ResidualError, prediction: f64) -> f64 {
    error.fisher_weight(prediction)
}

fn observation_model_name(error: &ResidualError) -> &'static str {
    match error {
        ResidualError::Additive { .. } => "continuous_additive_normal",
        ResidualError::Proportional { .. } => "continuous_proportional_normal",
        ResidualError::Combined { .. } => "continuous_combined_normal",
        ResidualError::LogNormal { .. } => "continuous_lognormal",
    }
}

/// Attempts a Cholesky factorization of a symmetric matrix and reports the outcome as an
/// auditable status string rather than silently treating every operator as if it were SPD.
fn factorization_status(values: &[Vec<f64>]) -> String {
    match cholesky(values) {
        Ok(_) => "spd_cholesky".into(),
        Err(error) => format!("not_positive_definite: {error}"),
    }
}

fn zero_matrix(dimension: usize) -> Vec<Vec<f64>> {
    vec![vec![0.0; dimension]; dimension]
}

fn add_matrix(target: &mut [Vec<f64>], contribution: &[Vec<f64>]) {
    for (target_row, contribution_row) in target.iter_mut().zip(contribution) {
        for (target_value, contribution_value) in target_row.iter_mut().zip(contribution_row) {
            *target_value += contribution_value;
        }
    }
}

/// Names every fixed-effect coordinate from the compiled plan's own semantic ids, rather than
/// assuming the vertical slice's `CL`/`V`/`Ka` names — a model that renames those parameters,
/// or that ever gains a fourth structural fixed effect, must not get silently mislabeled charts.
fn parameter_names(model: &ExecutableModelPlan) -> Vec<String> {
    model
        .fixed_parameter_ids
        .iter()
        .map(|id| format!("log_{}", id.0))
        .collect()
}

fn classify_record_state(event: &EventKind) -> (&'static str, bool) {
    match event {
        EventKind::Observation { .. } => ("observed", true),
        EventKind::CensoredObservation { .. } => ("censored", true),
        EventKind::MissingObservation => ("missing", false),
        EventKind::ExcludedObservation { .. } => ("excluded", false),
        EventKind::BolusDose { .. } => ("bolus_dose", false),
        EventKind::OralDose { .. } => ("oral_dose", false),
        EventKind::InfusionStart { .. } => ("infusion_start", false),
        EventKind::InfusionStop { .. } => ("infusion_stop", false),
    }
}

fn validate_step(step: f64) -> Result<()> {
    if !step.is_finite() || step <= 0.0 {
        return Err(MantraError::Validation(
            "finite-difference step must be positive".into(),
        ));
    }
    Ok(())
}

/// Every string describing a distinct weighted-Jacobian information operator (see
/// AGENTS.md invariant 1: a "FIM"-shaped quantity must always declare its expectation,
/// chart, and random-effect treatment rather than being reported as one undifferentiated
/// "the FIM").
struct WeightedJacobianLabels {
    kind: InformationKind,
    expectation: &'static str,
    random_effect_treatment: &'static str,
    included_observed_treatment: &'static str,
    included_censored_treatment: &'static str,
    missing_treatment: &'static str,
}

/// Shared Fisher-weighted-Jacobian construction for `IndividualExpectedFimAtEtaZero` and
/// `ConditionalGaussNewton`: both sum, over included records, `weight * jacobian ⊗ jacobian`
/// where the Jacobian is the derivative of the prediction with respect to the fixed effects
/// at a fixed (not re-optimized) eta. The two kinds differ only in which eta is held fixed
/// per subject, which `eta_at` selects.
fn weighted_jacobian_decomposition<F>(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    step: f64,
    eta_at: F,
    labels: WeightedJacobianLabels,
) -> Result<InformationDecomposition>
where
    F: Fn(&SubjectEvents) -> Result<Vec<f64>>,
{
    validate_step(step)?;
    let coordinates = fixed_log_coordinates(model);
    let p = coordinates.len();
    let mut values = zero_matrix(p);
    let mut subject_contributions = Vec::with_capacity(population.subjects.len());
    let mut record_contributions = Vec::with_capacity(population.total_records);
    for subject in &population.subjects {
        let eta = eta_at(subject)?;
        let base = simulate_subject(model, subject, &eta)?;
        let mut jacobian = vec![vec![0.0; p]; base.len()];
        for parameter in 0..p {
            let mut plus = coordinates.clone();
            let mut minus = coordinates.clone();
            plus[parameter] += step;
            minus[parameter] -= step;
            let plus_model = with_log_fixed(model, &plus)?;
            let minus_model = with_log_fixed(model, &minus)?;
            let plus_predictions = simulate_subject(&plus_model, subject, &eta)?;
            let minus_predictions = simulate_subject(&minus_model, subject, &eta)?;
            for row in 0..base.len() {
                jacobian[row][parameter] = (plus_predictions[row].prediction
                    - minus_predictions[row].prediction)
                    / (2.0 * step);
            }
        }
        let mut subject_values = zero_matrix(p);
        for record in &subject.events {
            let mut record_values = zero_matrix(p);
            let (record_state, included) = classify_record_state(&record.event);
            let treatment = match &record.event {
                EventKind::Observation { .. } => labels.included_observed_treatment,
                EventKind::CensoredObservation { .. } => labels.included_censored_treatment,
                EventKind::MissingObservation => labels.missing_treatment,
                EventKind::ExcludedObservation { .. } => {
                    "excluded by declared source reason; explicit zero direct contribution"
                }
                _ => "zero direct contribution; affects downstream predictions",
            };
            if included {
                let row = base
                    .iter()
                    .position(|prediction| prediction.source_row == record.source_row)
                    .ok_or_else(|| {
                        MantraError::Numerical(format!(
                            "missing prediction for included source row {}",
                            record.source_row
                        ))
                    })?;
                let weight = fisher_weight(&model.residual, base[row].prediction);
                for i in 0..p {
                    for j in 0..p {
                        record_values[i][j] = weight * jacobian[row][i] * jacobian[row][j];
                    }
                }
                add_matrix(&mut subject_values, &record_values);
                // Preserve the aggregate operator's established record-order reduction.
                add_matrix(&mut values, &record_values);
            }
            record_contributions.push(RecordInformationContribution {
                subject: subject.subject.clone(),
                source_row: record.source_row,
                time: record.time,
                record_state: record_state.into(),
                included,
                treatment: match &record.event {
                    EventKind::MissingObservation => {
                        "missing observation; explicit zero direct contribution".into()
                    }
                    EventKind::ExcludedObservation { .. } => {
                        "excluded by declared source reason; explicit zero direct contribution"
                            .into()
                    }
                    _ => treatment.into(),
                },
                values: record_values,
            });
        }
        subject_contributions.push(SubjectInformationContribution {
            subject: subject.subject.clone(),
            values: subject_values,
        });
    }
    Ok(InformationDecomposition {
        information: InformationMatrix {
            kind: labels.kind,
            parameters: parameter_names(model),
            chart: "log-positive".into(),
            expectation: labels.expectation.into(),
            random_effect_treatment: labels.random_effect_treatment.into(),
            observation_model: observation_model_name(&model.residual).into(),
            censoring_treatment:
                "sampling time retained; LLOQ ignored under uncensored continuous-outcome design approximation"
                    .into(),
            missing_treatment: "excluded with explicit zero contribution".into(),
            regularization: 0.0,
            factorization_status: factorization_status(&values),
            values,
        },
        subjects: subject_contributions,
        records: record_contributions,
    })
}

pub fn expected_fim_eta_zero_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    step: f64,
) -> Result<InformationDecomposition> {
    let labels = WeightedJacobianLabels {
        kind: InformationKind::IndividualExpectedFimAtEtaZero,
        expectation: "continuous observation model at eta=0",
        random_effect_treatment: "conditional point eta=0; no marginalization",
        included_observed_treatment: "continuous-outcome expected-information contribution",
        included_censored_treatment:
            "uncensored continuous-outcome design approximation; LLOQ ignored",
        missing_treatment: "excluded from expected information",
    };
    weighted_jacobian_decomposition(
        model,
        population,
        step,
        |_subject: &SubjectEvents| Ok(vec![0.0; model.eta_dimension()]),
        labels,
    )
}

pub fn expected_fim_eta_zero(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    step: f64,
) -> Result<InformationMatrix> {
    Ok(expected_fim_eta_zero_decomposition(model, population, step)?.information)
}

/// FOCE-style, data-informed Gauss-Newton approximation: identical construction to the
/// eta=0 kind, but each subject's Jacobian and Fisher weight are evaluated at that
/// subject's own conditional mode instead of a shared prior-mean eta. This ignores both
/// the implicit dependence of the conditional mode on the fixed effects and the Laplace
/// log-determinant correction term, which is exactly what distinguishes it from
/// `PopulationObservedHessian`.
pub fn conditional_gauss_newton_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationDecomposition> {
    let labels = WeightedJacobianLabels {
        kind: InformationKind::ConditionalGaussNewton,
        expectation: "continuous observation model at each subject's conditional mode",
        random_effect_treatment:
            "conditional point at subject-specific MAP eta estimate (Gauss-Newton curvature; ignores the implicit theta-dependence of the mode and the Laplace log-determinant correction)",
        included_observed_treatment: "continuous-outcome Gauss-Newton information contribution",
        included_censored_treatment:
            "uncensored continuous-outcome design approximation; LLOQ ignored",
        missing_treatment: "excluded from Gauss-Newton information",
    };
    weighted_jacobian_decomposition(
        model,
        population,
        step,
        |subject: &SubjectEvents| Ok(evaluate_subject(model, subject, policy)?.eta),
        labels,
    )
}

pub fn conditional_gauss_newton(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationMatrix> {
    Ok(conditional_gauss_newton_decomposition(model, population, policy, step)?.information)
}

/// Placeholder record contribution used by operators whose record-level attribution is not
/// well-defined (a second derivative, or a gradient, of a per-subject conditional-mode-
/// profiled objective is not separable into independent per-record terms in closed form).
/// Every record is still enumerated and classified so no source record is silently dropped
/// (AGENTS.md invariant 3); only its numeric contribution is left unattributed.
fn subject_only_record_contributions(
    subject: &SubjectEvents,
    dimension: usize,
    treatment: &'static str,
) -> Vec<RecordInformationContribution> {
    subject
        .events
        .iter()
        .map(|record| {
            let (record_state, included) = classify_record_state(&record.event);
            RecordInformationContribution {
                subject: subject.subject.clone(),
                source_row: record.source_row,
                time: record.time,
                record_state: record_state.into(),
                included,
                treatment: match &record.event {
                    EventKind::MissingObservation => {
                        "missing observation; explicit zero direct contribution".into()
                    }
                    EventKind::ExcludedObservation { .. } => {
                        "excluded by declared source reason; explicit zero direct contribution"
                            .into()
                    }
                    _ => treatment.into(),
                },
                values: zero_matrix(dimension),
            }
        })
        .collect()
}

fn subject_laplace_hessian(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<Vec<Vec<f64>>> {
    let coordinates = fixed_log_coordinates(model);
    let n = coordinates.len();
    let subject_objective = |candidate: &ExecutableModelPlan| -> Result<f64> {
        Ok(evaluate_subject(candidate, subject, policy)?.laplace_nll)
    };
    let center = subject_objective(model)?;
    let mut hessian = vec![vec![0.0; n]; n];
    for i in 0..n {
        let mut plus = coordinates.clone();
        let mut minus = coordinates.clone();
        plus[i] += step;
        minus[i] -= step;
        hessian[i][i] = (subject_objective(&with_log_fixed(model, &plus)?)? - 2.0 * center
            + subject_objective(&with_log_fixed(model, &minus)?)?)
            / step.powi(2);
        for j in 0..i {
            let mut pp = coordinates.clone();
            let mut pm = coordinates.clone();
            let mut mp = coordinates.clone();
            let mut mm = coordinates.clone();
            pp[i] += step;
            pp[j] += step;
            pm[i] += step;
            pm[j] -= step;
            mp[i] -= step;
            mp[j] += step;
            mm[i] -= step;
            mm[j] -= step;
            let value = (subject_objective(&with_log_fixed(model, &pp)?)?
                - subject_objective(&with_log_fixed(model, &pm)?)?
                - subject_objective(&with_log_fixed(model, &mp)?)?
                + subject_objective(&with_log_fixed(model, &mm)?)?)
                / (4.0 * step.powi(2));
            hessian[i][j] = value;
            hessian[j][i] = value;
        }
    }
    Ok(hessian)
}

/// Observed information: the finite-difference Hessian of the population `LaplaceContinuous`
/// objective with respect to the fixed effects, re-optimizing each subject's conditional
/// mode at every perturbed fixed-effect point. Because the population objective is
/// additively separable across subjects, applying the identical central-difference stencil
/// to each subject's own Laplace NLL and summing gives the population Hessian exactly
/// (to floating-point summation order) while yielding an honest subject decomposition for
/// free — this is tested against a direct population-level computation.
pub fn population_observed_hessian_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationDecomposition> {
    validate_step(step)?;
    let p = fixed_log_coordinates(model).len();
    let mut values = zero_matrix(p);
    let mut subject_contributions = Vec::with_capacity(population.subjects.len());
    let mut record_contributions = Vec::with_capacity(population.total_records);
    for subject in &population.subjects {
        let subject_values = subject_laplace_hessian(model, subject, policy, step)?;
        add_matrix(&mut values, &subject_values);
        subject_contributions.push(SubjectInformationContribution {
            subject: subject.subject.clone(),
            values: subject_values,
        });
        record_contributions.extend(subject_only_record_contributions(
            subject,
            p,
            "observed-Hessian decomposition stops at subject granularity; record-level attribution is not defined for a profiled second derivative",
        ));
    }
    Ok(InformationDecomposition {
        information: InformationMatrix {
            kind: InformationKind::PopulationObservedHessian,
            parameters: parameter_names(model),
            chart: "log-positive".into(),
            expectation: "none - observed information at the realized data and current fixed-effect point".into(),
            random_effect_treatment:
                "marginalized via Laplace approximation; conditional mode re-optimized at each perturbed fixed-effect evaluation".into(),
            observation_model: observation_model_name(&model.residual).into(),
            censoring_treatment:
                "BLQ/M3 likelihood contribution included via the declared conditional likelihood; not separately decomposed by record for this operator".into(),
            missing_treatment:
                "excluded from the likelihood; not separately decomposed by record for this operator".into(),
            regularization: 0.0,
            factorization_status: factorization_status(&values),
            values,
        },
        subjects: subject_contributions,
        records: record_contributions,
    })
}

pub fn population_observed_hessian(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationMatrix> {
    Ok(population_observed_hessian_decomposition(model, population, policy, step)?.information)
}

fn subject_laplace_score(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<Vec<f64>> {
    let coordinates = fixed_log_coordinates(model);
    let mut score = vec![0.0; coordinates.len()];
    for i in 0..coordinates.len() {
        let mut plus = coordinates.clone();
        let mut minus = coordinates.clone();
        plus[i] += step;
        minus[i] -= step;
        let plus_value =
            evaluate_subject(&with_log_fixed(model, &plus)?, subject, policy)?.laplace_nll;
        let minus_value =
            evaluate_subject(&with_log_fixed(model, &minus)?, subject, policy)?.laplace_nll;
        score[i] = (plus_value - minus_value) / (2.0 * step);
    }
    Ok(score)
}

/// The outer-product-of-gradients (sandwich/OPG) estimator: the sum, over subjects, of the
/// outer product of each subject's own score (the finite-difference gradient of that
/// subject's Laplace NLL with respect to the fixed effects, re-optimizing eta at each
/// perturbation exactly as `PopulationObservedHessian` does). Symmetric positive
/// semi-definite by construction.
pub fn subject_score_outer_product_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationDecomposition> {
    validate_step(step)?;
    let p = fixed_log_coordinates(model).len();
    let mut values = zero_matrix(p);
    let mut subject_contributions = Vec::with_capacity(population.subjects.len());
    let mut record_contributions = Vec::with_capacity(population.total_records);
    for subject in &population.subjects {
        let score = subject_laplace_score(model, subject, policy, step)?;
        let mut subject_values = zero_matrix(p);
        for i in 0..p {
            for j in 0..p {
                subject_values[i][j] = score[i] * score[j];
            }
        }
        add_matrix(&mut values, &subject_values);
        subject_contributions.push(SubjectInformationContribution {
            subject: subject.subject.clone(),
            values: subject_values,
        });
        record_contributions.extend(subject_only_record_contributions(
            subject,
            p,
            "score outer-product decomposition is subject-additive only; record-level attribution is not defined for this operator",
        ));
    }
    Ok(InformationDecomposition {
        information: InformationMatrix {
            kind: InformationKind::SubjectScoreOuterProduct,
            parameters: parameter_names(model),
            chart: "log-positive".into(),
            expectation: "none - empirical outer-product-of-gradients (sandwich/OPG) estimator at the realized data".into(),
            random_effect_treatment:
                "marginalized via Laplace approximation; conditional mode re-optimized at each perturbed fixed-effect evaluation (same total-derivative treatment as the observed Hessian)".into(),
            observation_model: observation_model_name(&model.residual).into(),
            censoring_treatment:
                "BLQ/M3 likelihood contribution included via the declared conditional likelihood; not separately decomposed by record for this operator".into(),
            missing_treatment:
                "excluded from the likelihood; not separately decomposed by record for this operator".into(),
            regularization: 0.0,
            factorization_status: factorization_status(&values),
            values,
        },
        subjects: subject_contributions,
        records: record_contributions,
    })
}

pub fn subject_score_outer_product(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationMatrix> {
    Ok(subject_score_outer_product_decomposition(model, population, policy, step)?.information)
}

/// Names every Omega log-Cholesky coordinate in the exact row-major lower-triangular order
/// `SpdPoint::coordinates` produces, from the model's own `eta_ids` rather than a positional
/// index (mirrors `mantra-fit`'s `omega_coordinate_labels`, kept independent per-crate since
/// this one only needs the name, not the diagonal/off-diagonal distinction).
fn omega_coordinate_names(eta_ids: &[SemanticId]) -> Vec<String> {
    let mut names = Vec::new();
    for i in 0..eta_ids.len() {
        for j in 0..=i {
            if i == j {
                names.push(format!("omega_cholesky_log_diag[{}]", eta_ids[i].0));
            } else {
                names.push(format!(
                    "omega_cholesky_offdiag[{},{}]",
                    eta_ids[i].0, eta_ids[j].0
                ));
            }
        }
    }
    names
}

/// Per-subject linearization shared by the Omega and residual-error expected-information
/// operators below: at eta=0 (matching `IndividualExpectedFimAtEtaZero`'s "no marginalization"
/// convention), the marginal covariance of a subject's *included* (observed/censored)
/// predictions is approximated as `V = J * Omega * J^T + R`, where `J` is the finite-difference
/// Jacobian of predictions w.r.t. eta and `R` is diagonal, built from `ResidualError::fisher_weight`.
struct SubjectLinearization {
    included_predictions: Vec<f64>,
    jacobian: Vec<Vec<f64>>,
    covariance: Vec<Vec<f64>>,
}

fn subject_linearization(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    step: f64,
) -> Result<SubjectLinearization> {
    let q = model.eta_dimension();
    let zero_eta = vec![0.0; q];
    let base = simulate_subject(model, subject, &zero_eta)?;
    let mut jacobian_full = vec![vec![0.0; q]; base.len()];
    for j in 0..q {
        let mut plus = zero_eta.clone();
        let mut minus = zero_eta.clone();
        plus[j] += step;
        minus[j] -= step;
        let predictions_plus = simulate_subject(model, subject, &plus)?;
        let predictions_minus = simulate_subject(model, subject, &minus)?;
        for row in 0..base.len() {
            jacobian_full[row][j] = (predictions_plus[row].prediction
                - predictions_minus[row].prediction)
                / (2.0 * step);
        }
    }
    let included: Vec<usize> = base
        .iter()
        .enumerate()
        .filter(|(_, prediction)| {
            matches!(
                prediction.record_state,
                PredictionRecordState::Observed | PredictionRecordState::Censored
            )
        })
        .map(|(index, _)| index)
        .collect();
    let included_predictions: Vec<f64> = included.iter().map(|&row| base[row].prediction).collect();
    let jacobian: Vec<Vec<f64>> = included
        .iter()
        .map(|&row| jacobian_full[row].clone())
        .collect();
    let m = included.len();
    let mut covariance = vec![vec![0.0; m]; m];
    for r in 0..m {
        for c in 0..m {
            let mut value = 0.0;
            for k in 0..q {
                for l in 0..q {
                    value += jacobian[r][k] * model.omega[k][l] * jacobian[c][l];
                }
            }
            if r == c {
                value += 1.0 / fisher_weight(&model.residual, included_predictions[r]);
            }
            covariance[r][c] = value;
        }
    }
    Ok(SubjectLinearization {
        included_predictions,
        jacobian,
        covariance,
    })
}

/// Given a subject's linearized marginal covariance `covariance` and a list of its derivatives
/// with respect to a block's coordinates, returns that subject's contribution to the block's
/// expected (Fisher) information: the standard linearized/REML-style formula
/// `0.5 * tr(V^-1 dV/da * V^-1 dV/db)`, the same construction used for variance-component
/// information in linear/linearized mixed models.
#[allow(clippy::needless_range_loop)]
fn variance_component_information_contribution(
    covariance: &[Vec<f64>],
    derivatives: &[Vec<Vec<f64>>],
) -> Result<Vec<Vec<f64>>> {
    let m = covariance.len();
    let dimension = derivatives.len();
    let lower = cholesky(covariance)?;
    let mut scored_derivatives = Vec::with_capacity(dimension);
    for derivative in derivatives {
        let mut scored = vec![vec![0.0; m]; m];
        for column in 0..m {
            let rhs: Vec<f64> = (0..m).map(|row| derivative[row][column]).collect();
            let solved = solve_cholesky(&lower, &rhs)?;
            for row in 0..m {
                scored[row][column] = solved[row];
            }
        }
        scored_derivatives.push(scored);
    }
    let mut information = vec![vec![0.0; dimension]; dimension];
    for a in 0..dimension {
        for b in 0..dimension {
            let mut trace = 0.0;
            for r in 0..m {
                for c in 0..m {
                    trace += scored_derivatives[a][r][c] * scored_derivatives[b][c][r];
                }
            }
            information[a][b] = 0.5 * trace;
        }
    }
    Ok(information)
}

/// The standard linearized (REML-style) expected Fisher information for Omega's log-Cholesky
/// coordinates: at each subject's eta=0 linearization (`SubjectLinearization`), the marginal
/// covariance `V = J*Omega*J^T + R` varies with Omega through `J*(dOmega/dtheta)*J^T`, where
/// `dOmega/dtheta` is obtained by finite-differencing the log-Cholesky chart itself
/// (`SpdPoint::from_coordinates`) — there is no analytic Jacobian for this chart anywhere in the
/// codebase, so this stays consistent with every other derivative in `mantra-fit`/
/// `mantra-information`. Subject-additive; record-level attribution is not defined for a
/// trace-of-matrix-product quantity (mirrors `PopulationObservedHessian`).
///
/// Like `ConditionalGaussNewton`, this ignores the implicit dependence of each subject's
/// conditional mode on Omega itself (the linearization is fixed at eta=0, not re-optimized per
/// perturbation) and the Laplace log-determinant correction term — so away from the true optimum
/// it can disagree with the population's actual observed curvature by a substantial factor, not
/// just a rounding-level one. It is an expected-information approximation, not a numerically
/// equivalent alternative to `PopulationObservedHessian`.
#[allow(clippy::needless_range_loop)]
pub fn expected_information_omega_log_cholesky_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    step: f64,
) -> Result<InformationDecomposition> {
    validate_step(step)?;
    let q = model.eta_dimension();
    let coordinates = SpdPoint::new(model.omega.clone())?.coordinates()?;
    let dimension = coordinates.len();
    let mut omega_derivatives = Vec::with_capacity(dimension);
    for a in 0..dimension {
        let mut plus = coordinates.clone();
        let mut minus = coordinates.clone();
        plus[a] += step;
        minus[a] -= step;
        let omega_plus = SpdPoint::from_coordinates(q, &plus)?.matrix;
        let omega_minus = SpdPoint::from_coordinates(q, &minus)?.matrix;
        let mut derivative = vec![vec![0.0; q]; q];
        for i in 0..q {
            for j in 0..q {
                derivative[i][j] = (omega_plus[i][j] - omega_minus[i][j]) / (2.0 * step);
            }
        }
        omega_derivatives.push(derivative);
    }
    let mut values = zero_matrix(dimension);
    let mut subject_contributions = Vec::with_capacity(population.subjects.len());
    let mut record_contributions = Vec::with_capacity(population.total_records);
    for subject in &population.subjects {
        let linearization = subject_linearization(model, subject, step)?;
        let m = linearization.jacobian.len();
        let mut derivatives = Vec::with_capacity(dimension);
        for domega in &omega_derivatives {
            let mut derivative = vec![vec![0.0; m]; m];
            for r in 0..m {
                for c in 0..m {
                    let mut value = 0.0;
                    for k in 0..q {
                        for l in 0..q {
                            value += linearization.jacobian[r][k]
                                * domega[k][l]
                                * linearization.jacobian[c][l];
                        }
                    }
                    derivative[r][c] = value;
                }
            }
            derivatives.push(derivative);
        }
        let subject_values =
            variance_component_information_contribution(&linearization.covariance, &derivatives)?;
        add_matrix(&mut values, &subject_values);
        subject_contributions.push(SubjectInformationContribution {
            subject: subject.subject.clone(),
            values: subject_values,
        });
        record_contributions.extend(subject_only_record_contributions(
            subject,
            dimension,
            "Omega expected-information decomposition stops at subject granularity; record-level \
             attribution is not defined for a linearized-covariance trace quantity",
        ));
    }
    Ok(InformationDecomposition {
        information: InformationMatrix {
            kind: InformationKind::OmegaExpectedInformationLogCholesky,
            parameters: omega_coordinate_names(&model.eta_ids),
            chart: "log-cholesky".into(),
            expectation: "linearized (REML-style) expected information at eta=0".into(),
            random_effect_treatment: "conditional point eta=0; no marginalization".into(),
            observation_model: observation_model_name(&model.residual).into(),
            censoring_treatment:
                "sampling time retained; LLOQ ignored under uncensored continuous-outcome design approximation"
                    .into(),
            missing_treatment: "excluded with explicit zero contribution".into(),
            regularization: 0.0,
            factorization_status: factorization_status(&values),
            values,
        },
        subjects: subject_contributions,
        records: record_contributions,
    })
}

pub fn expected_information_omega_log_cholesky(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    step: f64,
) -> Result<InformationMatrix> {
    Ok(expected_information_omega_log_cholesky_decomposition(model, population, step)?.information)
}

/// The analogous expected Fisher information for the residual-error log-positive coordinates:
/// at the same eta=0 linearization, `V = J*Omega*J^T + R` varies with the residual parameters
/// only through `R`'s diagonal (each entry is `1/fisher_weight`, evaluated at the row's fixed
/// eta=0 prediction — the residual parameters do not affect the mean prediction itself, only its
/// weighting).
///
/// Carries the same caveat as `expected_information_omega_log_cholesky_decomposition`: this is
/// an expected-information approximation at a fixed eta=0 linearization, not a numerically
/// equivalent alternative to the population's actual observed curvature, and can disagree with
/// it substantially away from the optimum.
pub fn expected_information_residual_log_positive_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    step: f64,
) -> Result<InformationDecomposition> {
    validate_step(step)?;
    let coordinates = model.residual_log_coordinates();
    let dimension = coordinates.len();
    let mut values = zero_matrix(dimension);
    let mut subject_contributions = Vec::with_capacity(population.subjects.len());
    let mut record_contributions = Vec::with_capacity(population.total_records);
    for subject in &population.subjects {
        let linearization = subject_linearization(model, subject, step)?;
        let m = linearization.included_predictions.len();
        let mut derivatives = Vec::with_capacity(dimension);
        for b in 0..dimension {
            let mut plus = coordinates.clone();
            let mut minus = coordinates.clone();
            plus[b] += step;
            minus[b] -= step;
            let residual_plus = model.with_residual_log_coordinates(&plus)?.residual;
            let residual_minus = model.with_residual_log_coordinates(&minus)?.residual;
            let mut derivative = vec![vec![0.0; m]; m];
            for (row, &prediction) in linearization.included_predictions.iter().enumerate() {
                let r_plus = 1.0 / fisher_weight(&residual_plus, prediction);
                let r_minus = 1.0 / fisher_weight(&residual_minus, prediction);
                derivative[row][row] = (r_plus - r_minus) / (2.0 * step);
            }
            derivatives.push(derivative);
        }
        let subject_values =
            variance_component_information_contribution(&linearization.covariance, &derivatives)?;
        add_matrix(&mut values, &subject_values);
        subject_contributions.push(SubjectInformationContribution {
            subject: subject.subject.clone(),
            values: subject_values,
        });
        record_contributions.extend(subject_only_record_contributions(
            subject,
            dimension,
            "residual-error expected-information decomposition stops at subject granularity; \
             record-level attribution is not defined for a linearized-covariance trace quantity",
        ));
    }
    Ok(InformationDecomposition {
        information: InformationMatrix {
            kind: InformationKind::ResidualExpectedInformationLogPositive,
            parameters: model
                .residual_parameter_ids()
                .into_iter()
                .map(|id| id.0)
                .collect(),
            chart: "log-positive".into(),
            expectation: "linearized (REML-style) expected information at eta=0".into(),
            random_effect_treatment: "conditional point eta=0; no marginalization".into(),
            observation_model: observation_model_name(&model.residual).into(),
            censoring_treatment:
                "sampling time retained; LLOQ ignored under uncensored continuous-outcome design approximation"
                    .into(),
            missing_treatment: "excluded with explicit zero contribution".into(),
            regularization: 0.0,
            factorization_status: factorization_status(&values),
            values,
        },
        subjects: subject_contributions,
        records: record_contributions,
    })
}

pub fn expected_information_residual_log_positive(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    step: f64,
) -> Result<InformationMatrix> {
    Ok(
        expected_information_residual_log_positive_decomposition(model, population, step)?
            .information,
    )
}

/// Single dispatch point used by `mantra-geometry` and `mantra-cli` so callers never need to
/// know which operator's distinct signature to call.
pub fn information_decomposition(
    kind: InformationKind,
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<InformationDecomposition> {
    match kind {
        InformationKind::IndividualExpectedFimAtEtaZero => {
            expected_fim_eta_zero_decomposition(model, population, step)
        }
        InformationKind::ConditionalGaussNewton => {
            conditional_gauss_newton_decomposition(model, population, policy, step)
        }
        InformationKind::PopulationObservedHessian => {
            population_observed_hessian_decomposition(model, population, policy, step)
        }
        InformationKind::SubjectScoreOuterProduct => {
            subject_score_outer_product_decomposition(model, population, policy, step)
        }
        InformationKind::OmegaExpectedInformationLogCholesky => {
            expected_information_omega_log_cholesky_decomposition(model, population, step)
        }
        InformationKind::ResidualExpectedInformationLogPositive => {
            expected_information_residual_log_positive_decomposition(model, population, step)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_events, EventKind, EventRecord};
    use mantra_model::{
        load_model_package, AdministrationRoute, ObservationLikelihood, StructuralComponent,
    };
    use mantra_types::{SemanticId, SubjectId};

    fn iv_model(sigma_add: f64) -> ExecutableModelPlan {
        let bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.v1alpha1.json");
        let mut package = load_model_package(bytes).unwrap().package;
        package
            .scientific_model
            .parameters
            .retain(|parameter| parameter.id.0 != "Ka");
        package
            .scientific_model
            .individual_parameters
            .retain(|parameter| parameter.id.0 != "Ka_i");
        package.scientific_model.random_effects[0].effects.pop();
        package.scientific_model.random_effects[0].covariance.pop();
        for row in &mut package.scientific_model.random_effects[0].covariance {
            row.pop();
        }
        let StructuralComponent::OneCompartmentLinear {
            administration,
            absorption_rate,
            ..
        } = &mut package.scientific_model.components[0];
        *administration = AdministrationRoute::IvBolus;
        *absorption_rate = None;
        package
            .scientific_model
            .parameters
            .iter_mut()
            .find(|parameter| parameter.id.0 == "SIGMA_ADD")
            .unwrap()
            .value = sigma_add;
        package.scientific_model.endpoints[0].likelihood = ObservationLikelihood::AdditiveNormal {
            sigma_add: SemanticId("SIGMA_ADD".into()),
        };
        package.compile().unwrap()
    }

    fn richly_observed_population() -> mantra_data::SegmentedPopulation {
        let mut records = vec![EventRecord {
            subject: SubjectId("s".into()),
            time: 0.0,
            order: None,
            source_row: 0,
            event: EventKind::BolusDose { amount: 100.0 },
        }];
        for (i, time) in [0.5, 1.0, 2.0, 4.0, 8.0].into_iter().enumerate() {
            records.push(EventRecord {
                subject: SubjectId("s".into()),
                time,
                order: None,
                source_row: i + 1,
                event: EventKind::Observation {
                    // Deliberately offset from the true CL=4.0, V=20.0 (k=0.2) trajectory so
                    // the conditional mode is pulled away from eta=0, distinguishing
                    // eta-zero and conditional-mode-based operators in tests below.
                    value: 6.0 * (-0.35 * time).exp(),
                },
            });
        }
        compile_events(&records).unwrap()
    }

    #[test]
    fn expected_information_is_symmetric_nonnegative() {
        let model = iv_model(0.1);
        let mut records = vec![EventRecord {
            subject: SubjectId("s".into()),
            time: 0.0,
            order: None,
            source_row: 0,
            event: EventKind::BolusDose { amount: 100.0 },
        }];
        for (i, time) in [0.5, 1.0, 2.0, 4.0, 8.0].into_iter().enumerate() {
            records.push(EventRecord {
                subject: SubjectId("s".into()),
                time,
                order: None,
                source_row: i + 1,
                event: EventKind::Observation { value: 1.0 },
            });
        }
        let pop = compile_events(&records).unwrap();
        let fim = expected_fim_eta_zero(&model, &pop, 1e-5).unwrap();
        assert!((fim.values[0][1] - fim.values[1][0]).abs() < 1e-12);
        assert!(fim.values[0][0] > 0.0 && fim.values[1][1] > 0.0);
        assert!(fim.values[0][0] * fim.values[1][1] - fim.values[0][1].powi(2) > 0.0);
        assert_eq!(fim.factorization_status, "spd_cholesky");
    }

    #[test]
    fn decomposition_accounts_for_distinct_record_states_and_recomposes() {
        let model = iv_model(0.2);
        let records = vec![
            EventRecord {
                subject: SubjectId("s".into()),
                time: 0.0,
                order: None,
                source_row: 0,
                event: EventKind::BolusDose { amount: 100.0 },
            },
            EventRecord {
                subject: SubjectId("s".into()),
                time: 1.0,
                order: None,
                source_row: 1,
                event: EventKind::Observation { value: 4.0 },
            },
            EventRecord {
                subject: SubjectId("s".into()),
                time: 2.0,
                order: None,
                source_row: 2,
                event: EventKind::CensoredObservation { lloq: 0.1 },
            },
            EventRecord {
                subject: SubjectId("s".into()),
                time: 3.0,
                order: None,
                source_row: 3,
                event: EventKind::MissingObservation,
            },
            EventRecord {
                subject: SubjectId("s".into()),
                time: 4.0,
                order: None,
                source_row: 4,
                event: EventKind::ExcludedObservation {
                    value: Some(9.0),
                    reason: "protocol deviation".into(),
                },
            },
        ];
        let population = compile_events(&records).unwrap();
        let result = expected_fim_eta_zero_decomposition(&model, &population, 1e-5).unwrap();
        assert_eq!(result.records.len(), records.len());
        assert_eq!(result.records[0].record_state, "bolus_dose");
        assert!(!result.records[0].included);
        assert_eq!(result.records[1].record_state, "observed");
        assert!(result.records[1].included);
        assert_eq!(result.records[2].record_state, "censored");
        assert!(result.records[2].included);
        assert!(result.records[2].treatment.contains("LLOQ ignored"));
        assert_eq!(result.records[3].record_state, "missing");
        assert!(!result.records[3].included);
        assert_eq!(result.records[4].record_state, "excluded");
        assert!(!result.records[4].included);
        assert!(result.records[4]
            .treatment
            .contains("declared source reason"));
        for i in 0..2 {
            for j in 0..2 {
                let record_sum: f64 = result.records.iter().map(|row| row.values[i][j]).sum();
                assert!((record_sum - result.information.values[i][j]).abs() < 1e-12);
                assert!(
                    (result.subjects[0].values[i][j] - result.information.values[i][j]).abs()
                        < 1e-12
                );
            }
        }
    }

    #[test]
    fn conditional_gauss_newton_differs_from_eta_zero_for_informative_data() {
        let model = iv_model(0.05);
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let eta_zero = expected_fim_eta_zero(&model, &population, 1e-5).unwrap();
        let gauss_newton = conditional_gauss_newton(&model, &population, &policy, 1e-5).unwrap();
        assert_eq!(gauss_newton.kind, InformationKind::ConditionalGaussNewton);
        assert!((gauss_newton.values[0][1] - gauss_newton.values[1][0]).abs() < 1e-8);
        let mut differs = false;
        for i in 0..2 {
            for j in 0..2 {
                if (gauss_newton.values[i][j] - eta_zero.values[i][j]).abs() > 1e-6 {
                    differs = true;
                }
            }
        }
        assert!(
            differs,
            "conditional Gauss-Newton should diverge from the eta=0 expected FIM once data pulls the conditional mode away from zero"
        );
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn population_observed_hessian_subject_decomposition_matches_direct_population_computation() {
        let model = iv_model(0.1);
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let step = 1e-4;
        let decomposition =
            population_observed_hessian_decomposition(&model, &population, &policy, step).unwrap();
        let direct =
            subject_laplace_hessian_via_population_objective(&model, &population, &policy, step);
        for i in 0..2 {
            for j in 0..2 {
                assert!((decomposition.information.values[i][j] - direct[i][j]).abs() < 1e-6);
            }
        }
        let subject_sum: Vec<Vec<f64>> =
            decomposition
                .subjects
                .iter()
                .fold(zero_matrix(2), |mut acc, contribution| {
                    add_matrix(&mut acc, &contribution.values);
                    acc
                });
        for i in 0..2 {
            for j in 0..2 {
                assert!((subject_sum[i][j] - decomposition.information.values[i][j]).abs() < 1e-12);
            }
        }
        assert!(decomposition
            .records
            .iter()
            .all(|record| record.treatment.contains("subject granularity")));
    }

    /// Independent, deliberately different-order computation of the same population Hessian
    /// (perturb the whole population objective directly rather than summing per-subject
    /// stencils) used purely as a cross-check oracle in the test above.
    fn subject_laplace_hessian_via_population_objective(
        model: &ExecutableModelPlan,
        population: &mantra_data::SegmentedPopulation,
        policy: &RuntimePolicy,
        step: f64,
    ) -> Vec<Vec<f64>> {
        let coordinates = fixed_log_coordinates(model);
        let n = coordinates.len();
        let objective = |candidate: &ExecutableModelPlan| -> f64 {
            mantra_engine::evaluate_population(candidate, population, policy)
                .unwrap()
                .objective
        };
        let center = objective(model);
        let mut hessian = vec![vec![0.0; n]; n];
        for i in 0..n {
            let mut plus = coordinates.clone();
            let mut minus = coordinates.clone();
            plus[i] += step;
            minus[i] -= step;
            hessian[i][i] = (objective(&with_log_fixed(model, &plus).unwrap()) - 2.0 * center
                + objective(&with_log_fixed(model, &minus).unwrap()))
                / step.powi(2);
            for j in 0..i {
                let mut pp = coordinates.clone();
                let mut pm = coordinates.clone();
                let mut mp = coordinates.clone();
                let mut mm = coordinates.clone();
                pp[i] += step;
                pp[j] += step;
                pm[i] += step;
                pm[j] -= step;
                mp[i] -= step;
                mp[j] += step;
                mm[i] -= step;
                mm[j] -= step;
                let value = (objective(&with_log_fixed(model, &pp).unwrap())
                    - objective(&with_log_fixed(model, &pm).unwrap())
                    - objective(&with_log_fixed(model, &mp).unwrap())
                    + objective(&with_log_fixed(model, &mm).unwrap()))
                    / (4.0 * step.powi(2));
                hessian[i][j] = value;
                hessian[j][i] = value;
            }
        }
        hessian
    }

    #[test]
    fn subject_score_outer_product_is_symmetric_positive_semidefinite() {
        let model = iv_model(0.1);
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        let opg = subject_score_outer_product(&model, &population, &policy, 1e-4).unwrap();
        assert_eq!(opg.kind, InformationKind::SubjectScoreOuterProduct);
        assert!((opg.values[0][1] - opg.values[1][0]).abs() < 1e-8);
        // A rank-1 (single subject) outer product is PSD but singular, so Cholesky must
        // report the honest non-PD status rather than a false "spd_cholesky".
        assert!(opg
            .factorization_status
            .starts_with("not_positive_definite"));
        let determinant = opg.values[0][0] * opg.values[1][1] - opg.values[0][1].powi(2);
        assert!(determinant.abs() < 1e-6);
    }

    #[test]
    fn information_decomposition_dispatches_by_kind() {
        let model = iv_model(0.1);
        let population = richly_observed_population();
        let policy = RuntimePolicy::default();
        for kind in [
            InformationKind::IndividualExpectedFimAtEtaZero,
            InformationKind::ConditionalGaussNewton,
            InformationKind::PopulationObservedHessian,
            InformationKind::SubjectScoreOuterProduct,
            InformationKind::OmegaExpectedInformationLogCholesky,
            InformationKind::ResidualExpectedInformationLogPositive,
        ] {
            let result =
                information_decomposition(kind, &model, &population, &policy, 1e-4).unwrap();
            assert_eq!(result.information.kind, kind);
            assert_eq!(result.records.len(), population.total_records);
        }
    }

    /// Several subjects, each a slight variant of `richly_observed_population`'s single subject
    /// (a small per-subject offset in the observed values), so the Omega/residual
    /// expected-information operators below see a well-determined (not rank-deficient) sample.
    fn multi_subject_population(count: usize) -> mantra_data::SegmentedPopulation {
        let mut records = Vec::new();
        let mut source_row = 0;
        for subject_index in 0..count {
            let subject = SubjectId(format!("s{subject_index}"));
            records.push(EventRecord {
                subject: subject.clone(),
                time: 0.0,
                order: None,
                source_row,
                event: EventKind::BolusDose { amount: 100.0 },
            });
            source_row += 1;
            let offset = 0.1 * subject_index as f64;
            for time in [0.5, 1.0, 2.0, 4.0, 8.0] {
                records.push(EventRecord {
                    subject: subject.clone(),
                    time,
                    order: None,
                    source_row,
                    event: EventKind::Observation {
                        value: (6.0 + offset) * (-0.35 * time).exp(),
                    },
                });
                source_row += 1;
            }
        }
        compile_events(&records).unwrap()
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn omega_expected_information_is_symmetric_spd_and_subject_additive() {
        let model = iv_model(0.1);
        let population = multi_subject_population(6);
        let decomposition =
            expected_information_omega_log_cholesky_decomposition(&model, &population, 1e-4)
                .unwrap();
        let info = &decomposition.information;
        assert_eq!(
            info.kind,
            InformationKind::OmegaExpectedInformationLogCholesky
        );
        let n = info.values.len();
        assert_eq!(n, 3); // 2-eta Omega has 3 free log-Cholesky coordinates
        for i in 0..n {
            for j in 0..n {
                assert!((info.values[i][j] - info.values[j][i]).abs() < 1e-6);
            }
        }
        assert_eq!(info.factorization_status, "spd_cholesky");
        let subject_sum =
            decomposition
                .subjects
                .iter()
                .fold(zero_matrix(n), |mut acc, contribution| {
                    add_matrix(&mut acc, &contribution.values);
                    acc
                });
        for i in 0..n {
            for j in 0..n {
                assert!((subject_sum[i][j] - info.values[i][j]).abs() < 1e-9);
            }
        }
        let has_nonzero_off_diagonal = (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .filter(|(i, j)| i != j)
            .any(|(i, j)| info.values[i][j].abs() > 1e-8);
        assert!(
            has_nonzero_off_diagonal,
            "expected a dense (non-diagonal) Omega expected-information matrix, distinguishing \
             it from a diagonal observed-curvature approximation"
        );
    }

    #[test]
    fn residual_expected_information_is_symmetric_and_spd() {
        let model = iv_model(0.1);
        let population = multi_subject_population(6);
        let info = expected_information_residual_log_positive(&model, &population, 1e-4).unwrap();
        assert_eq!(
            info.kind,
            InformationKind::ResidualExpectedInformationLogPositive
        );
        assert_eq!(info.values.len(), 1); // single additive-normal residual scale
        assert!(info.values[0][0] > 0.0);
        assert_eq!(info.factorization_status, "spd_cholesky");
    }
}
