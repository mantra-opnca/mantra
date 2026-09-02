pub mod rng;
pub mod simulate;

pub use rng::{derive_stream_seed, KeyedRng};
pub use simulate::{
    sample_eta, sample_observation_noise, simulate_population_stochastic,
    simulate_subject_stochastic, SimulatedRecord, SimulationConfig, SimulationProvenance,
    SimulationReport, SIMULATION_REPORT_SCHEMA,
};

mod likelihood_derivatives;

use mantra_data::{EventKind, SegmentedPopulation, SubjectEvents};
use mantra_model::{
    cholesky, AdministrationRoute, DualNumber, EtaOptimizerMode, ExecutableModelPlan, ForwardValue,
    ResidualError, RuntimePolicy, SecondOrderDual,
};
use mantra_types::{MantraError, Result, SubjectId};
use rayon::prelude::*;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PredictionRecordState {
    Observed,
    Censored,
    Missing,
    Excluded,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Prediction {
    pub subject: SubjectId,
    pub time: f64,
    pub source_row: usize,
    pub prediction: f64,
    pub record_state: PredictionRecordState,
    pub observation: Option<f64>,
    pub lloq: Option<f64>,
    pub exclusion_reason: Option<String>,
}

/// A prediction and its exact forward sensitivities in the compiled plan's coordinate orders.
/// `fixed_log_derivatives` follows `ExecutableModelPlan::fixed_parameter_ids`; eta derivatives
/// follow `ExecutableModelPlan::eta_ids`.
#[derive(Debug, Clone, PartialEq)]
pub struct PredictionSensitivity {
    pub prediction: Prediction,
    pub fixed_log_derivatives: Vec<f64>,
    pub eta_derivatives: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubjectEvaluation {
    pub subject: SubjectId,
    pub eta: Vec<f64>,
    pub conditional_nll: f64,
    pub laplace_nll: f64,
    pub hessian_log_determinant: f64,
    pub iterations: usize,
    pub converged: bool,
    pub gradient_norm: f64,
    pub predictions: Vec<Prediction>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PopulationEvaluation {
    pub objective_name: String,
    pub objective: f64,
    pub subjects: Vec<SubjectEvaluation>,
    pub failed_subjects: usize,
}

/// Stable `phi(x) = (1 - exp(-x)) / x`, including its derivative at zero. The series branch
/// avoids both value cancellation and the incorrect coordinate derivatives produced by treating
/// the `Ka == k` limiting value as if `Ka` and `k` moved together. Generic over the dual-number
/// order (`DualNumber`, `mantra-model`): first order for prediction-level sensitivities, second
/// order for the conditional-mode objective's exact gradient/Hessian — one propagation kernel,
/// not a duplicate per order.
fn one_minus_exp_neg_over<T: DualNumber>(value: &T) -> T {
    if value.value().abs() <= 1e-4 {
        let dimension = value.dimension();
        let one = T::constant(1.0, dimension);
        let square = value.multiply(value);
        let cube = square.multiply(value);
        let fourth = cube.multiply(value);
        one.add(&value.scale(-0.5))
            .add(&square.scale(1.0 / 6.0))
            .add(&cube.scale(-1.0 / 24.0))
            .add(&fourth.scale(1.0 / 120.0))
    } else {
        T::constant(1.0, value.dimension())
            .subtract(&value.scale(-1.0).exp())
            .divide(value)
    }
}

#[derive(Debug, Clone)]
struct State<T: DualNumber> {
    gut: T,
    central: T,
    infusion_rate: T,
    time: f64,
}

fn propagate<T: DualNumber>(
    state: &mut State<T>,
    target: f64,
    cl: &T,
    v: &T,
    ka: Option<&T>,
) -> Result<()> {
    let dt = target - state.time;
    if dt < 0.0 {
        return Err(MantraError::Validation(
            "events are not time ordered".into(),
        ));
    }
    if dt == 0.0 {
        return Ok(());
    }
    let dimension = cl.dimension();
    let one = T::constant(1.0, dimension);
    let k = cl.divide(v);
    let exp_k = k.scale(-dt).exp();
    let infusion = if k.value() > 0.0 {
        state
            .infusion_rate
            .divide(&k)
            .multiply(&one.subtract(&exp_k))
    } else {
        state.infusion_rate.scale(dt)
    };
    let absorption = if let Some(ka) = ka {
        let scaled_rate_difference = ka.subtract(&k).scale(dt);
        if scaled_rate_difference.value().abs() <= 1e-4 {
            ka.multiply(&state.gut)
                .multiply(&exp_k)
                .scale(dt)
                .multiply(&one_minus_exp_neg_over(&scaled_rate_difference))
        } else {
            // Preserve the established analytical evaluation order away from the cancellation
            // boundary; forward arithmetic still differentiates this expression exactly.
            ka.multiply(&state.gut)
                .multiply(&exp_k.subtract(&ka.scale(-dt).exp()))
                .divide(&ka.subtract(&k))
        }
    } else {
        T::constant(0.0, dimension)
    };
    state.central = state
        .central
        .multiply(&exp_k)
        .add(&infusion)
        .add(&absorption);
    if let Some(ka) = ka {
        state.gut = state.gut.multiply(&ka.scale(-dt).exp());
    }
    state.time = target;
    Ok(())
}

pub fn simulate_subject(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<Prediction>> {
    let individual = model.individual_values(eta)?;
    Ok(simulate_subject_forward(
        model,
        subject,
        ForwardValue::constant(individual.clearance, 0),
        ForwardValue::constant(individual.volume, 0),
        individual
            .absorption_rate
            .map(|value| ForwardValue::constant(value, 0)),
    )?
    .into_iter()
    .map(|(prediction, _)| prediction)
    .collect())
}

pub fn simulate_subject_with_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<PredictionSensitivity>> {
    let individual = model.differentiated_individual_values(eta)?;
    let p = model.fixed_parameter_ids.len();
    let join = |value: mantra_model::DifferentiatedValue| ForwardValue {
        value: value.value,
        derivatives: value
            .fixed_log_derivatives
            .into_iter()
            .chain(value.eta_derivatives)
            .collect(),
    };
    let cl = join(individual.clearance);
    let v = join(individual.volume);
    let ka = individual.absorption_rate.map(join);
    Ok(simulate_subject_forward(model, subject, cl, v, ka)?
        .into_iter()
        .map(|(prediction, value)| PredictionSensitivity {
            prediction,
            fixed_log_derivatives: value.derivatives[..p].to_vec(),
            eta_derivatives: value.derivatives[p..].to_vec(),
        })
        .collect())
}

/// A prediction and its exact eta-gradient/eta-Hessian, from second-order forward-mode AD
/// through the same event-propagation kernel `simulate_subject_with_sensitivities` uses.
#[derive(Debug, Clone, PartialEq)]
pub struct PredictionSecondOrderSensitivity {
    pub prediction: Prediction,
    pub eta_gradient: Vec<f64>,
    pub eta_hessian: Vec<Vec<f64>>,
}

pub fn simulate_subject_with_second_order_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<PredictionSecondOrderSensitivity>> {
    let individual = model.second_order_individual_values(eta)?;
    let join = |value: mantra_model::SecondOrderIndividualValue| SecondOrderDual {
        value: value.value,
        gradient: value.eta_gradient,
        hessian: value.eta_hessian,
    };
    let cl = join(individual.clearance);
    let v = join(individual.volume);
    let ka = individual.absorption_rate.map(join);
    Ok(simulate_subject_forward(model, subject, cl, v, ka)?
        .into_iter()
        .map(|(prediction, value)| PredictionSecondOrderSensitivity {
            prediction,
            eta_gradient: value.gradient,
            eta_hessian: value.hessian,
        })
        .collect())
}

fn simulate_subject_forward<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    cl: T,
    v: T,
    ka: Option<T>,
) -> Result<Vec<(Prediction, T)>> {
    let dimension = cl.dimension();
    let mut state = State {
        gut: T::constant(0.0, dimension),
        central: T::constant(0.0, dimension),
        infusion_rate: T::constant(0.0, dimension),
        time: 0.0,
    };
    let mut predictions = Vec::new();
    for record in &subject.events {
        propagate(&mut state, record.time, &cl, &v, ka.as_ref())?;
        match record.event {
            EventKind::BolusDose { amount } => {
                if model.kernel.administration == AdministrationRoute::OralFirstOrder {
                    return Err(MantraError::Validation(
                        "bolus event used with oral model".into(),
                    ));
                }
                state.central = state.central.add(&T::constant(amount, dimension));
            }
            EventKind::OralDose { amount } => {
                if model.kernel.administration != AdministrationRoute::OralFirstOrder {
                    return Err(MantraError::Validation(
                        "oral event used with non-oral model".into(),
                    ));
                }
                state.gut = state.gut.add(&T::constant(amount, dimension));
            }
            EventKind::InfusionStart { rate } => {
                if model.kernel.administration != AdministrationRoute::Infusion {
                    return Err(MantraError::Validation(
                        "infusion event used with non-infusion model".into(),
                    ));
                }
                state.infusion_rate = state.infusion_rate.add(&T::constant(rate, dimension));
            }
            EventKind::InfusionStop { rate } => {
                if state.infusion_rate.value() + 1e-12 < rate {
                    return Err(MantraError::Validation(
                        "infusion stop exceeds active rate".into(),
                    ));
                }
                state.infusion_rate =
                    T::constant((state.infusion_rate.value() - rate).max(0.0), dimension);
            }
            EventKind::Observation { value } => {
                let ratio = state.central.divide(&v);
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        prediction: ratio.value(),
                        record_state: PredictionRecordState::Observed,
                        observation: Some(value),
                        lloq: None,
                        exclusion_reason: None,
                    },
                    ratio,
                ));
            }
            EventKind::CensoredObservation { lloq } => {
                let ratio = state.central.divide(&v);
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        prediction: ratio.value(),
                        record_state: PredictionRecordState::Censored,
                        observation: None,
                        lloq: Some(lloq),
                        exclusion_reason: None,
                    },
                    ratio,
                ));
            }
            EventKind::MissingObservation => {
                let ratio = state.central.divide(&v);
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        prediction: ratio.value(),
                        record_state: PredictionRecordState::Missing,
                        observation: None,
                        lloq: None,
                        exclusion_reason: None,
                    },
                    ratio,
                ));
            }
            EventKind::ExcludedObservation { value, ref reason } => {
                let ratio = state.central.divide(&v);
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        prediction: ratio.value(),
                        record_state: PredictionRecordState::Excluded,
                        observation: value,
                        lloq: None,
                        exclusion_reason: Some(reason.clone()),
                    },
                    ratio,
                ));
            }
        }
    }
    Ok(predictions)
}

fn normal_cdf(z: f64) -> f64 {
    // Abramowitz-Stegun 7.1.26, used in log-space at the call boundary.
    let x = z.abs();
    let t = 1.0 / (1.0 + 0.231_641_9 * x);
    let poly = t
        * (0.319_381_530
            + t * (-0.356_563_782
                + t * (1.781_477_937 + t * (-1.821_255_978 + t * 1.330_274_429))));
    let upper = (-0.5 * x * x).exp() * poly / (2.0 * PI).sqrt();
    if z >= 0.0 {
        1.0 - upper
    } else {
        upper
    }
}

pub fn observation_nll(predictions: &[Prediction], residual: &ResidualError) -> Result<f64> {
    let mut nll = 0.0;
    for row in predictions {
        if row.record_state == PredictionRecordState::Excluded
            || row.record_state == PredictionRecordState::Missing
        {
            continue;
        }
        if let Some(value) = row.observation {
            match residual {
                ResidualError::LogNormal { sigma_log } => {
                    if value <= 0.0 || row.prediction <= 0.0 {
                        return Err(MantraError::Numerical(
                            "lognormal observations and predictions must be positive".into(),
                        ));
                    }
                    let variance = sigma_log.powi(2);
                    let residual = value.ln() - row.prediction.ln();
                    nll += 0.5 * ((2.0 * PI * variance).ln() + residual.powi(2) / variance)
                        + value.ln();
                }
                _ => {
                    let variance = residual.variance(row.prediction).max(1e-24);
                    nll += 0.5
                        * ((2.0 * PI * variance).ln()
                            + (value - row.prediction).powi(2) / variance);
                }
            }
        } else if let Some(lloq) = row.lloq {
            let (z, jacobian) = match residual {
                ResidualError::LogNormal { sigma_log } => {
                    if row.prediction <= 0.0 {
                        return Err(MantraError::Numerical(
                            "lognormal prediction must be positive".into(),
                        ));
                    }
                    ((lloq.ln() - row.prediction.ln()) / sigma_log, 0.0)
                }
                _ => (
                    (lloq - row.prediction) / residual.variance(row.prediction).sqrt(),
                    0.0,
                ),
            };
            let probability = normal_cdf(z).max(1e-300);
            nll += -probability.ln() + jacobian;
        }
    }
    Ok(nll)
}

pub fn solve_cholesky(lower: &[Vec<f64>], rhs: &[f64]) -> Result<Vec<f64>> {
    let n = lower.len();
    if rhs.len() != n {
        return Err(MantraError::Validation(
            "linear solve dimension mismatch".into(),
        ));
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        y[i] = (rhs[i] - (0..i).map(|j| lower[i][j] * y[j]).sum::<f64>()) / lower[i][i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        x[i] = (y[i] - (i + 1..n).map(|j| lower[j][i] * x[j]).sum::<f64>()) / lower[i][i];
    }
    Ok(x)
}

fn logdet_from_cholesky(lower: &[Vec<f64>]) -> f64 {
    2.0 * (0..lower.len()).map(|i| lower[i][i].ln()).sum::<f64>()
}

fn eta_prior_nll(eta: &[f64], omega: &[Vec<f64>]) -> Result<f64> {
    let lower = cholesky(omega)?;
    let solved = solve_cholesky(&lower, eta)?;
    Ok(
        0.5 * eta.iter().zip(solved).map(|(a, b)| a * b).sum::<f64>()
            + 0.5 * logdet_from_cholesky(&lower)
            + 0.5 * eta.len() as f64 * (2.0 * PI).ln(),
    )
}

pub fn conditional_nll(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<f64> {
    let predictions = simulate_subject(model, subject, eta)?;
    Ok(observation_nll(&predictions, &model.residual)? + eta_prior_nll(eta, &model.omega)?)
}

/// Per-record `(d(nll)/d(pred), or None if the record doesn't contribute)`, shared by
/// `conditional_nll_gradient_hessian` and `conditional_nll_gradient` so the two stay consistent
/// about which records contribute — mirrors `observation_nll`'s own exclusion logic exactly
/// (skip `Excluded`/`Missing`; branch on `observation` vs `lloq`).
fn record_nll_derivatives(
    prediction: &Prediction,
    residual: &ResidualError,
) -> Result<Option<(f64, f64, f64)>> {
    if matches!(
        prediction.record_state,
        PredictionRecordState::Excluded | PredictionRecordState::Missing
    ) {
        return Ok(None);
    }
    if let Some(value) = prediction.observation {
        Ok(Some(likelihood_derivatives::observed_nll_derivatives(
            value,
            prediction.prediction,
            residual,
        )?))
    } else if let Some(lloq) = prediction.lloq {
        Ok(Some(likelihood_derivatives::censored_nll_derivatives(
            lloq,
            prediction.prediction,
            residual,
        )?))
    } else {
        Ok(None)
    }
}

/// Exact gradient and Hessian of the per-subject conditional-mode objective (`conditional_nll`)
/// with respect to `eta`, assembled via the chain rule from
/// `simulate_subject_with_second_order_sensitivities`'s exact second-order prediction
/// sensitivities and `likelihood_derivatives`'s closed-form per-record NLL derivatives, plus the
/// eta prior's exact `Omega^-1` gradient/Hessian (the same Cholesky machinery
/// `eta_fisher_information` already uses for its prior term). No finite differencing anywhere in
/// this chain. The returned value is obtained from `conditional_nll` directly, not re-derived
/// from the second-order pass, so it is bit-identical to `conditional_nll(model, subject, eta)`
/// — asserted by a regression test.
// Assembles two `q x q` matrices (`hessian`, and per-record `sensitivity.eta_hessian`) by the
// same `(i, j)` pair; see `SecondOrderDual`'s `impl DualNumber` in `mantra-model` for the same
// precedent on this lint.
#[allow(clippy::needless_range_loop)]
pub fn conditional_nll_gradient_hessian(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let nll = conditional_nll(model, subject, eta)?;
    let q = eta.len();
    let sensitivities = simulate_subject_with_second_order_sensitivities(model, subject, eta)?;
    let mut gradient = vec![0.0; q];
    let mut hessian = vec![vec![0.0; q]; q];
    for sensitivity in &sensitivities {
        let Some((_, d1, d2)) = record_nll_derivatives(&sensitivity.prediction, &model.residual)?
        else {
            continue;
        };
        for i in 0..q {
            gradient[i] += d1 * sensitivity.eta_gradient[i];
            for j in 0..q {
                hessian[i][j] += d2 * sensitivity.eta_gradient[i] * sensitivity.eta_gradient[j]
                    + d1 * sensitivity.eta_hessian[i][j];
            }
        }
    }
    let omega_lower = cholesky(&model.omega)?;
    let omega_inv_eta = solve_cholesky(&omega_lower, eta)?;
    for (g, o) in gradient.iter_mut().zip(&omega_inv_eta) {
        *g += o;
    }
    for a in 0..q {
        let mut basis = vec![0.0; q];
        basis[a] = 1.0;
        let column = solve_cholesky(&omega_lower, &basis)?;
        for (b, value) in column.into_iter().enumerate() {
            hessian[b][a] += value;
        }
    }
    Ok((nll, gradient, hessian))
}

/// Exact gradient of the conditional-mode objective (first-order sensitivities only, no
/// Hessian) — backs `EtaOptimizerMode::FisherScoring`'s gradient step, which pairs it with the
/// exact Gauss-Newton `eta_fisher_information` for curvature, keeping Fisher scoring's
/// documented cheaper-per-iteration character relative to `DampedNewton`.
pub fn conditional_nll_gradient(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<(f64, Vec<f64>)> {
    let nll = conditional_nll(model, subject, eta)?;
    let q = eta.len();
    let sensitivities = simulate_subject_with_sensitivities(model, subject, eta)?;
    let mut gradient = vec![0.0; q];
    for sensitivity in &sensitivities {
        let Some((_, d1, _)) = record_nll_derivatives(&sensitivity.prediction, &model.residual)?
        else {
            continue;
        };
        for (g, d) in gradient.iter_mut().zip(&sensitivity.eta_derivatives) {
            *g += d1 * d;
        }
    }
    let omega_lower = cholesky(&model.omega)?;
    let omega_inv_eta = solve_cholesky(&omega_lower, eta)?;
    for (g, o) in gradient.iter_mut().zip(&omega_inv_eta) {
        *g += o;
    }
    Ok((nll, gradient))
}

/// Expected (Fisher) information for the conditional mode search: a Gauss-Newton
/// Jacobian-outer-product term for the observation model (exact forward sensitivity of
/// predictions w.r.t. eta, weighted by `ResidualError::fisher_weight` at each included
/// observed/censored row — the same continuous-outcome approximation
/// `mantra-information::expected_fim_eta_zero_decomposition` already applies to censored rows)
/// plus the exact `Omega^-1` prior curvature (the Gaussian eta prior's Hessian is exactly
/// `Omega^-1`, so no finite differencing is needed for that term). SPD by construction whenever
/// the weights are non-negative and Omega is SPD.
fn eta_fisher_information(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<Vec<f64>>> {
    let q = eta.len();
    let sensitivities = simulate_subject_with_sensitivities(model, subject, eta)?;
    let mut information = vec![vec![0.0; q]; q];
    for sensitivity in &sensitivities {
        let prediction = &sensitivity.prediction;
        if matches!(
            prediction.record_state,
            PredictionRecordState::Missing | PredictionRecordState::Excluded
        ) {
            continue;
        }
        let weight = model.residual.fisher_weight(prediction.prediction);
        for (row, left) in information.iter_mut().zip(&sensitivity.eta_derivatives) {
            for (cell, right) in row.iter_mut().zip(&sensitivity.eta_derivatives) {
                *cell += weight * left * right;
            }
        }
    }
    let omega_lower = cholesky(&model.omega)?;
    for a in 0..q {
        let mut basis = vec![0.0; q];
        basis[a] = 1.0;
        let column = solve_cholesky(&omega_lower, &basis)?;
        for (b, value) in column.into_iter().enumerate() {
            information[b][a] += value;
        }
    }
    Ok(information)
}

pub fn evaluate_subject(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
) -> Result<SubjectEvaluation> {
    let q = model.eta_dimension();
    let mut eta = vec![0.0; q];
    let objective = |value: &[f64]| conditional_nll(model, subject, value);
    let mut converged = false;
    let mut iterations = 0;
    for iteration in 0..policy.eta_max_iterations {
        iterations = iteration + 1;
        let (gradient, curvature) = match policy.eta_optimizer {
            EtaOptimizerMode::DampedNewton => {
                let (_, gradient, hessian) =
                    conditional_nll_gradient_hessian(model, subject, &eta)?;
                (gradient, hessian)
            }
            EtaOptimizerMode::FisherScoring => {
                let (_, gradient) = conditional_nll_gradient(model, subject, &eta)?;
                let information = eta_fisher_information(model, subject, &eta)?;
                (gradient, information)
            }
        };
        let gradient_norm = gradient.iter().map(|v| v * v).sum::<f64>().sqrt();
        if gradient_norm <= policy.eta_tolerance {
            converged = true;
            break;
        }
        let lower_bound = curvature
            .iter()
            .enumerate()
            .map(|(i, row)| {
                row[i]
                    - row
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| *j != i)
                        .map(|(_, value)| value.abs())
                        .sum::<f64>()
            })
            .fold(f64::INFINITY, f64::min);
        let mut lower = None;
        let mut damping = (-lower_bound).max(0.0) + 1e-8;
        for _ in 0..16 {
            let mut regularized = curvature.clone();
            for (i, row) in regularized.iter_mut().enumerate() {
                row[i] += damping;
            }
            if let Ok(candidate) = cholesky(&regularized) {
                lower = Some(candidate);
                break;
            }
            damping = (damping * 10.0).max(1e-8);
        }
        let direction = solve_cholesky(
            &lower.ok_or_else(|| {
                MantraError::Numerical("eta Hessian is not positive definite after damping".into())
            })?,
            &gradient,
        )?;
        let current = objective(&eta)?;
        let mut accepted = false;
        let mut alpha = 1.0;
        for _ in 0..20 {
            let candidate: Vec<f64> = eta
                .iter()
                .zip(&direction)
                .map(|(x, d)| x - alpha * d)
                .collect();
            if objective(&candidate)? < current {
                eta = candidate;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    let (conditional, gradient, hessian) = conditional_nll_gradient_hessian(model, subject, &eta)?;
    let gradient_norm = gradient.iter().map(|v| v * v).sum::<f64>().sqrt();
    let lower = cholesky(&hessian)?;
    let logdet = logdet_from_cholesky(&lower);
    let laplace = conditional + 0.5 * logdet - 0.5 * q as f64 * (2.0 * PI).ln();
    let predictions = simulate_subject(model, subject, &eta)?;
    Ok(SubjectEvaluation {
        subject: subject.subject.clone(),
        eta,
        conditional_nll: conditional,
        laplace_nll: laplace,
        hessian_log_determinant: logdet,
        iterations,
        converged,
        gradient_norm,
        predictions,
    })
}

pub fn evaluate_population(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<PopulationEvaluation> {
    let mut ordered_subjects: Vec<_> = population.subjects.iter().collect();
    ordered_subjects.sort_by(|left, right| left.subject.cmp(&right.subject));

    let evaluate_all = || -> Result<Vec<SubjectEvaluation>> {
        ordered_subjects
            .par_iter()
            .map(|subject| {
                evaluate_subject(model, subject, policy).map_err(|error| {
                    MantraError::Numerical(format!("subject {} failed: {error}", subject.subject.0))
                })
            })
            .collect()
    };

    let subjects = if let Some(threads) = policy.num_threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| {
                MantraError::Numerical(format!("failed to initialize thread pool: {e}"))
            })?;
        pool.install(evaluate_all)?
    } else {
        evaluate_all()?
    };

    let mut objective = 0.0;
    let mut failed = 0;
    for value in &subjects {
        objective += value.laplace_nll;
        if !value.converged {
            failed += 1;
        }
    }

    Ok(PopulationEvaluation {
        objective_name: "LaplaceContinuous".into(),
        objective,
        subjects,
        failed_subjects: failed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_events, EventRecord};
    use mantra_model::{load_model_package, ResidualError, StructuralComponent};

    fn model(route: AdministrationRoute) -> ExecutableModelPlan {
        let bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.v1alpha1.json");
        let mut package = load_model_package(bytes).unwrap().package;
        if route != AdministrationRoute::OralFirstOrder {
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
        }
        let StructuralComponent::OneCompartmentLinear {
            administration,
            absorption_rate,
            ..
        } = &mut package.scientific_model.components[0];
        *administration = route;
        if route != AdministrationRoute::OralFirstOrder {
            *absorption_rate = None;
        }
        package.compile().unwrap()
    }

    fn record(row: usize, time: f64, order: Option<i32>, event: EventKind) -> EventRecord {
        record_for_subject("s1", row, time, order, event)
    }

    fn record_for_subject(
        subject: &str,
        row: usize,
        time: f64,
        order: Option<i32>,
        event: EventKind,
    ) -> EventRecord {
        EventRecord {
            subject: SubjectId(subject.into()),
            time,
            order,
            source_row: row,
            event,
        }
    }

    #[test]
    fn iv_bolus_matches_closed_form() {
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 2.0, None, EventKind::Observation { value: 0.0 }),
        ];
        let pop = compile_events(&records).unwrap();
        let prediction = simulate_subject(
            &model(AdministrationRoute::IvBolus),
            &pop.subjects[0],
            &[0.0, 0.0],
        )
        .unwrap()[0]
            .prediction;
        let expected = 5.0_f64 * (-0.4_f64).exp();
        assert!((prediction - expected).abs() < 1e-12);
    }

    #[test]
    fn iv_bolus_sensitivities_match_closed_form_in_both_coordinate_blocks() {
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 2.0, None, EventKind::Observation { value: 0.0 }),
        ];
        let population = compile_events(&records).unwrap();
        let eta = [0.1, -0.2];
        let sensitivity = simulate_subject_with_sensitivities(
            &model(AdministrationRoute::IvBolus),
            &population.subjects[0],
            &eta,
        )
        .unwrap()
        .remove(0);
        let clearance = 4.0 * eta[0].exp();
        let volume = 20.0 * eta[1].exp();
        let prediction = 100.0 / volume * (-clearance / volume * 2.0).exp();
        let kt = clearance / volume * 2.0;
        let expected = [prediction * -kt, prediction * (-1.0 + kt)];
        assert!((sensitivity.prediction.prediction - prediction).abs() < 1e-12);
        for (actual, expected) in sensitivity.fixed_log_derivatives.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-11);
        }
        for (actual, expected) in sensitivity.eta_derivatives.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-11);
        }
    }

    #[test]
    fn infusion_sensitivities_match_closed_form_at_the_stop_boundary() {
        let records = vec![
            record(0, 0.0, None, EventKind::InfusionStart { rate: 10.0 }),
            record(1, 2.0, Some(0), EventKind::Observation { value: 0.0 }),
            record(2, 2.0, Some(1), EventKind::InfusionStop { rate: 10.0 }),
        ];
        let population = compile_events(&records).unwrap();
        let sensitivity = simulate_subject_with_sensitivities(
            &model(AdministrationRoute::Infusion),
            &population.subjects[0],
            &[0.0, 0.0],
        )
        .unwrap()
        .remove(0);
        let kt = 0.4_f64;
        let decay = (-kt).exp();
        let prediction = 10.0 / 4.0 * (1.0 - decay);
        let transient_ratio = kt * decay / (1.0 - decay);
        let expected = [
            prediction * (-1.0 + transient_ratio),
            prediction * -transient_ratio,
        ];
        assert!((sensitivity.prediction.prediction - prediction).abs() < 1e-12);
        for (actual, expected) in sensitivity.fixed_log_derivatives.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-11);
        }
    }

    #[test]
    fn oral_equal_rate_limit_has_coordinate_correct_sensitivities() {
        let mut plan = model(AdministrationRoute::OralFirstOrder);
        let ka = plan
            .model
            .parameters
            .iter_mut()
            .find(|parameter| parameter.id.0 == "Ka")
            .unwrap();
        ka.value = 0.2;
        plan = plan.model.compile().unwrap();
        let records = vec![
            record(0, 0.0, None, EventKind::OralDose { amount: 100.0 }),
            record(1, 2.0, None, EventKind::Observation { value: 0.0 }),
        ];
        let population = compile_events(&records).unwrap();
        let sensitivity =
            simulate_subject_with_sensitivities(&plan, &population.subjects[0], &[0.0, 0.0, 0.0])
                .unwrap()
                .remove(0);
        let kt = 0.4_f64;
        let prediction = 100.0 / 20.0 * 0.2 * 2.0 * (-kt).exp();
        let expected = [
            prediction * -kt / 2.0,
            prediction * (-1.0 + kt / 2.0),
            prediction * (1.0 - kt / 2.0),
        ];
        assert!((sensitivity.prediction.prediction - prediction).abs() < 1e-12);
        for (actual, expected) in sensitivity.fixed_log_derivatives.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-11);
        }
        for (actual, expected) in sensitivity.eta_derivatives.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-11);
        }
    }

    #[test]
    fn oral_mass_is_nonnegative_and_decays() {
        let records = vec![
            record(0, 0.0, None, EventKind::OralDose { amount: 100.0 }),
            record(1, 1.0, None, EventKind::Observation { value: 0.0 }),
            record(2, 24.0, None, EventKind::Observation { value: 0.0 }),
        ];
        let pop = compile_events(&records).unwrap();
        let pred = simulate_subject(
            &model(AdministrationRoute::OralFirstOrder),
            &pop.subjects[0],
            &[0.0, 0.0, 0.0],
        )
        .unwrap();
        assert!(pred[0].prediction > pred[1].prediction && pred[1].prediction >= 0.0);
    }

    #[test]
    fn predose_and_postdose_ties_have_distinct_predictions() {
        let records = vec![
            record(0, 0.0, Some(0), EventKind::Observation { value: 0.0 }),
            record(1, 0.0, Some(1), EventKind::BolusDose { amount: 100.0 }),
            record(2, 0.0, Some(2), EventKind::Observation { value: 5.0 }),
        ];
        let population = compile_events(&records).unwrap();
        let predictions = simulate_subject(
            &model(AdministrationRoute::IvBolus),
            &population.subjects[0],
            &[0.0, 0.0],
        )
        .unwrap();
        assert_eq!(predictions[0].source_row, 0);
        assert_eq!(predictions[0].prediction, 0.0);
        assert_eq!(predictions[1].source_row, 2);
        assert_eq!(predictions[1].prediction, 5.0);
    }

    #[test]
    fn repeated_simultaneous_doses_are_additive() {
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 0.0, None, EventKind::BolusDose { amount: 50.0 }),
            record(2, 1.0, None, EventKind::Observation { value: 0.0 }),
        ];
        let population = compile_events(&records).unwrap();
        let prediction = simulate_subject(
            &model(AdministrationRoute::IvBolus),
            &population.subjects[0],
            &[0.0, 0.0],
        )
        .unwrap()[0]
            .prediction;
        let expected = 7.5 * (-0.2_f64).exp();
        assert!((prediction - expected).abs() < 1e-12);
    }

    #[test]
    fn infusion_ties_follow_the_declared_piecewise_trajectory() {
        let records = vec![
            record(0, 0.0, Some(0), EventKind::Observation { value: 0.0 }),
            record(1, 0.0, Some(1), EventKind::InfusionStart { rate: 10.0 }),
            record(2, 1.0, Some(0), EventKind::Observation { value: 0.0 }),
            record(3, 1.0, Some(1), EventKind::InfusionStop { rate: 10.0 }),
            record(4, 2.0, None, EventKind::Observation { value: 0.0 }),
        ];
        let population = compile_events(&records).unwrap();
        let predictions = simulate_subject(
            &model(AdministrationRoute::Infusion),
            &population.subjects[0],
            &[0.0, 0.0],
        )
        .unwrap();
        let at_stop = 10.0 / 4.0 * (1.0 - (-0.2_f64).exp());
        let after_stop = at_stop * (-0.2_f64).exp();
        assert_eq!(predictions[0].prediction, 0.0);
        assert!((predictions[1].prediction - at_stop).abs() < 1e-12);
        assert!((predictions[2].prediction - after_stop).abs() < 1e-12);
    }

    #[test]
    fn infusion_stop_cannot_exceed_the_active_rate() {
        let records = vec![
            record(0, 0.0, None, EventKind::InfusionStart { rate: 10.0 }),
            record(1, 1.0, None, EventKind::InfusionStop { rate: 10.1 }),
        ];
        let population = compile_events(&records).unwrap();
        let error = simulate_subject(
            &model(AdministrationRoute::Infusion),
            &population.subjects[0],
            &[0.0, 0.0],
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("infusion stop exceeds active rate"));
    }

    #[test]
    fn missing_observations_contribute_exactly_zero_likelihood() {
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 1.0, None, EventKind::Observation { value: 4.0 }),
            record(2, 2.0, None, EventKind::MissingObservation),
        ];
        let population = compile_events(&records).unwrap();
        let predictions = simulate_subject(
            &model(AdministrationRoute::IvBolus),
            &population.subjects[0],
            &[0.0, 0.0],
        )
        .unwrap();
        assert_eq!(predictions[1].source_row, 2);
        assert_eq!(predictions[1].observation, None);
        assert_eq!(predictions[1].lloq, None);
        let residual = ResidualError::Additive { sigma_add: 0.5 };
        let without_missing = observation_nll(&predictions[..1], &residual).unwrap();
        let with_missing = observation_nll(&predictions, &residual).unwrap();
        assert_eq!(with_missing.to_bits(), without_missing.to_bits());
    }

    #[test]
    fn excluded_observations_remain_distinct_and_contribute_zero_likelihood() {
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 1.0, None, EventKind::Observation { value: 4.0 }),
            record(
                2,
                2.0,
                None,
                EventKind::ExcludedObservation {
                    value: Some(99.0),
                    reason: "protocol deviation".into(),
                },
            ),
        ];
        let population = compile_events(&records).unwrap();
        let predictions = simulate_subject(
            &model(AdministrationRoute::IvBolus),
            &population.subjects[0],
            &[0.0, 0.0],
        )
        .unwrap();
        assert_eq!(predictions[1].record_state, PredictionRecordState::Excluded);
        assert_eq!(predictions[1].observation, Some(99.0));
        assert_eq!(
            predictions[1].exclusion_reason.as_deref(),
            Some("protocol deviation")
        );
        let residual = ResidualError::Additive { sigma_add: 0.5 };
        assert_eq!(
            observation_nll(&predictions, &residual).unwrap().to_bits(),
            observation_nll(&predictions[..1], &residual)
                .unwrap()
                .to_bits()
        );
    }

    #[test]
    fn blq_likelihood_uses_the_lower_tail_for_additive_and_lognormal_errors() {
        const LOWER_AT_ONE: f64 = 0.158_655_253_931_457_07;
        const UPPER_AT_ONE: f64 = 0.841_344_746_068_542_9;

        for (residual, low_prediction, high_prediction) in [
            (ResidualError::Additive { sigma_add: 1.0 }, 0.0, 2.0),
            (
                ResidualError::LogNormal { sigma_log: 1.0 },
                (-1.0_f64).exp(),
                1.0_f64.exp(),
            ),
        ] {
            let prediction = |value| Prediction {
                subject: SubjectId("s1".into()),
                time: 1.0,
                source_row: 0,
                prediction: value,
                record_state: PredictionRecordState::Censored,
                observation: None,
                lloq: Some(1.0),
                exclusion_reason: None,
            };
            let below_lloq = observation_nll(&[prediction(low_prediction)], &residual).unwrap();
            let above_lloq = observation_nll(&[prediction(high_prediction)], &residual).unwrap();
            assert!((below_lloq + UPPER_AT_ONE.ln()).abs() < 1e-6);
            assert!((above_lloq + LOWER_AT_ONE.ln()).abs() < 1e-6);
            assert!(above_lloq > below_lloq);
        }
    }

    #[test]
    fn population_reduction_is_invariant_to_subject_order() {
        let mut records = Vec::new();
        for (index, subject) in ["s3", "s1", "s2"].iter().enumerate() {
            records.push(record_for_subject(
                subject,
                index * 3,
                0.0,
                None,
                EventKind::BolusDose {
                    amount: 80.0 + index as f64 * 10.0,
                },
            ));
            records.push(record_for_subject(
                subject,
                index * 3 + 1,
                1.0,
                None,
                EventKind::Observation {
                    value: 3.0 + index as f64 * 0.25,
                },
            ));
            records.push(record_for_subject(
                subject,
                index * 3 + 2,
                4.0,
                None,
                EventKind::Observation {
                    value: 2.0 + index as f64 * 0.25,
                },
            ));
        }
        let population = compile_events(&records).unwrap();
        let mut reversed = population.clone();
        reversed.subjects.reverse();
        let policy = RuntimePolicy::default();
        let forward =
            evaluate_population(&model(AdministrationRoute::IvBolus), &population, &policy)
                .unwrap();
        let backward =
            evaluate_population(&model(AdministrationRoute::IvBolus), &reversed, &policy).unwrap();
        assert_eq!(forward.objective.to_bits(), backward.objective.to_bits());
        assert_eq!(forward.failed_subjects, backward.failed_subjects);
        assert_eq!(forward.subjects, backward.subjects);
        let ids: Vec<_> = backward
            .subjects
            .iter()
            .map(|subject| subject.subject.0.as_str())
            .collect();
        assert_eq!(ids, vec!["s1", "s2", "s3"]);
    }

    #[test]
    fn fisher_scoring_and_damped_newton_reach_the_same_conditional_mode() {
        // Observations deliberately offset from the eta=0 trajectory so the conditional mode is
        // pulled away from zero for both etas (CL and V) — a test at eta=0 could not distinguish
        // "found the right mode" from "never moved".
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 0.5, None, EventKind::Observation { value: 6.5 }),
            record(2, 1.0, None, EventKind::Observation { value: 5.0 }),
            record(3, 2.0, None, EventKind::Observation { value: 3.2 }),
            record(4, 4.0, None, EventKind::Observation { value: 1.6 }),
            record(5, 8.0, None, EventKind::Observation { value: 0.5 }),
        ];
        let population = compile_events(&records).unwrap();
        let plan = model(AdministrationRoute::IvBolus);

        let damped_policy = RuntimePolicy {
            eta_optimizer: mantra_model::EtaOptimizerMode::DampedNewton,
            ..RuntimePolicy::default()
        };
        let fisher_policy = RuntimePolicy {
            eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        };

        let damped = evaluate_subject(&plan, &population.subjects[0], &damped_policy).unwrap();
        let fisher = evaluate_subject(&plan, &population.subjects[0], &fisher_policy).unwrap();

        assert!(
            damped.converged,
            "damped Newton should converge on informative data"
        );
        assert!(
            fisher.converged,
            "Fisher scoring should converge on informative data"
        );
        for (a, b) in damped.eta.iter().zip(&fisher.eta) {
            assert!(
                (a - b).abs() < 1e-4,
                "eta mismatch between optimizer modes: damped {a}, fisher {b}"
            );
        }
        assert!(
            (damped.laplace_nll - fisher.laplace_nll).abs() < 1e-6,
            "both modes should find the same conditional mode of the same objective: damped {}, fisher {}",
            damped.laplace_nll,
            fisher.laplace_nll
        );
    }

    #[test]
    fn conditional_nll_gradient_hessian_value_matches_conditional_nll() {
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 0.5, None, EventKind::Observation { value: 6.5 }),
            record(2, 1.0, None, EventKind::CensoredObservation { lloq: 3.8 }),
            record(3, 2.0, None, EventKind::Observation { value: 3.2 }),
        ];
        let population = compile_events(&records).unwrap();
        let plan = model(AdministrationRoute::IvBolus);
        let eta = [0.08, -0.05];
        let (value, _, _) =
            conditional_nll_gradient_hessian(&plan, &population.subjects[0], &eta).unwrap();
        let expected = conditional_nll(&plan, &population.subjects[0], &eta).unwrap();
        assert_eq!(value.to_bits(), expected.to_bits());
    }

    #[test]
    fn conditional_nll_gradient_hessian_matches_finite_difference_oracle() {
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 0.5, None, EventKind::Observation { value: 6.5 }),
            record(2, 1.0, None, EventKind::CensoredObservation { lloq: 3.8 }),
            record(3, 2.0, None, EventKind::Observation { value: 3.2 }),
            record(4, 4.0, None, EventKind::Observation { value: 1.6 }),
        ];
        let population = compile_events(&records).unwrap();
        let plan = model(AdministrationRoute::IvBolus);
        let eta = [0.08, -0.05];
        let (_, gradient, hessian) =
            conditional_nll_gradient_hessian(&plan, &population.subjects[0], &eta).unwrap();
        let objective = |value: &[f64]| {
            conditional_nll(&plan, &population.subjects[0], value).map_err(|e| e.to_string())
        };
        let (fd_gradient, fd_hessian) =
            mantra_reference::finite_difference_gradient_hessian(&eta, 1e-4, &objective).unwrap();
        // FD truncation error at step=1e-4 scales with the objective's third-derivative
        // magnitude and the value's own scale, not a fixed absolute constant; a relative-plus-
        // absolute tolerance avoids being tighter than the oracle's own accuracy at this step.
        for (a, b) in gradient.iter().zip(&fd_gradient) {
            assert!(
                (a - b).abs() < 1e-4 * a.abs().max(1.0),
                "gradient mismatch: {a} vs {b}"
            );
        }
        for (row_a, row_b) in hessian.iter().zip(&fd_hessian) {
            for (a, b) in row_a.iter().zip(row_b) {
                assert!(
                    (a - b).abs() < 1e-3 * a.abs().max(1.0),
                    "hessian mismatch: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn conditional_nll_gradient_hessian_matches_finite_difference_oracle_near_ka_equals_k() {
        // Ka is set exactly equal to CL/V (the analytic cancellation boundary the closed-form
        // kernel handles with a separate series branch, `one_minus_exp_neg_over`); eta then
        // perturbs around that boundary in both directions, exercising second-order sensitivity
        // continuity through the branch switch the same way the first-order sensitivity test
        // (`oral_equal_rate_limit_has_coordinate_correct_sensitivities`) exercises it for first
        // derivatives.
        let mut plan = model(AdministrationRoute::OralFirstOrder);
        let ka = plan
            .model
            .parameters
            .iter_mut()
            .find(|parameter| parameter.id.0 == "Ka")
            .unwrap();
        ka.value = 0.2;
        let plan = plan.model.compile().unwrap();
        let records = vec![
            record(0, 0.0, None, EventKind::OralDose { amount: 100.0 }),
            record(1, 1.0, None, EventKind::Observation { value: 2.0 }),
            record(2, 3.0, None, EventKind::Observation { value: 1.0 }),
        ];
        let population = compile_events(&records).unwrap();
        let eta = [0.02, -0.01, 0.03];
        let (_, gradient, hessian) =
            conditional_nll_gradient_hessian(&plan, &population.subjects[0], &eta).unwrap();
        let objective = |value: &[f64]| {
            conditional_nll(&plan, &population.subjects[0], value).map_err(|e| e.to_string())
        };
        let (fd_gradient, fd_hessian) =
            mantra_reference::finite_difference_gradient_hessian(&eta, 1e-4, &objective).unwrap();
        for (a, b) in gradient.iter().zip(&fd_gradient) {
            assert!(
                (a - b).abs() < 1e-5,
                "gradient mismatch near Ka=k: {a} vs {b}"
            );
        }
        for (row_a, row_b) in hessian.iter().zip(&fd_hessian) {
            for (a, b) in row_a.iter().zip(row_b) {
                assert!(
                    (a - b).abs() < 1e-3,
                    "hessian mismatch near Ka=k: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn conditional_mode_hessian_decomposes_exactly_for_additive_residual() {
        // For Additive residual, `ResidualError::variance` doesn't depend on `pred`, so the
        // observed per-record curvature equals `fisher_weight` *pointwise*, not just in
        // expectation — the curvature-mismatch term (see the general decomposition test below)
        // is identically zero and `H_i = GN_i + NL_i` is an exact two-term identity. `GN_i` here
        // comes from `eta_fisher_information`, an algorithm entirely independent of
        // `conditional_nll_gradient_hessian` (built from `fisher_weight` and first-order
        // sensitivities, not `likelihood_derivatives`'s `d2` and second-order sensitivities) —
        // this is the strongest test in the suite: it validates the new machinery's mathematical
        // structure against an already-independently-exact production quantity via an honest
        // algebraic identity, not an FD tolerance.
        let mut plan = model(AdministrationRoute::IvBolus);
        plan.residual = ResidualError::Additive { sigma_add: 0.5 };
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 0.5, None, EventKind::Observation { value: 6.5 }),
            record(2, 1.0, None, EventKind::Observation { value: 5.0 }),
            record(3, 2.0, None, EventKind::Observation { value: 3.2 }),
        ];
        let population = compile_events(&records).unwrap();
        let eta = [0.08, -0.05];
        let (_, _, hessian) =
            conditional_nll_gradient_hessian(&plan, &population.subjects[0], &eta).unwrap();
        let gauss_newton = eta_fisher_information(&plan, &population.subjects[0], &eta).unwrap();
        let sensitivities =
            simulate_subject_with_second_order_sensitivities(&plan, &population.subjects[0], &eta)
                .unwrap();
        let q = eta.len();
        let mut nonlinearity = vec![vec![0.0; q]; q];
        for sensitivity in &sensitivities {
            let Some((_, d1, _)) =
                record_nll_derivatives(&sensitivity.prediction, &plan.residual).unwrap()
            else {
                continue;
            };
            for i in 0..q {
                for j in 0..q {
                    nonlinearity[i][j] += d1 * sensitivity.eta_hessian[i][j];
                }
            }
        }
        for i in 0..q {
            for j in 0..q {
                let expected = gauss_newton[i][j] + nonlinearity[i][j];
                assert!(
                    (hessian[i][j] - expected).abs() < 1e-9 * expected.abs().max(1.0),
                    "H[{i}][{j}]={}, GN+NL={}",
                    hessian[i][j],
                    expected
                );
            }
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn conditional_mode_hessian_decomposes_into_gauss_newton_plus_mismatch_plus_nonlinearity() {
        // General residual (the default fixture is `Combined`): `fisher_weight` is only the
        // *expectation* of the observed curvature under the residual distribution, so the honest
        // decomposition needs a third "curvature-mismatch" term alongside the Gauss-Newton and
        // nonlinearity terms. This documents and checks that three-term algebraic identity holds
        // exactly (see `conditional_nll_gradient_hessian`'s doc comment).
        let plan = model(AdministrationRoute::IvBolus);
        let records = vec![
            record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 }),
            record(1, 0.5, None, EventKind::Observation { value: 6.5 }),
            record(2, 1.0, None, EventKind::Observation { value: 5.0 }),
            record(3, 2.0, None, EventKind::Observation { value: 3.2 }),
        ];
        let population = compile_events(&records).unwrap();
        let eta = [0.08, -0.05];
        let (_, _, hessian) =
            conditional_nll_gradient_hessian(&plan, &population.subjects[0], &eta).unwrap();
        let gauss_newton = eta_fisher_information(&plan, &population.subjects[0], &eta).unwrap();
        let sensitivities =
            simulate_subject_with_second_order_sensitivities(&plan, &population.subjects[0], &eta)
                .unwrap();
        let q = eta.len();
        let mut mismatch = vec![vec![0.0; q]; q];
        let mut nonlinearity = vec![vec![0.0; q]; q];
        for sensitivity in &sensitivities {
            let Some((_, d1, d2)) =
                record_nll_derivatives(&sensitivity.prediction, &plan.residual).unwrap()
            else {
                continue;
            };
            let fisher_weight = plan
                .residual
                .fisher_weight(sensitivity.prediction.prediction);
            for i in 0..q {
                for j in 0..q {
                    mismatch[i][j] += (d2 - fisher_weight)
                        * sensitivity.eta_gradient[i]
                        * sensitivity.eta_gradient[j];
                    nonlinearity[i][j] += d1 * sensitivity.eta_hessian[i][j];
                }
            }
        }
        for i in 0..q {
            for j in 0..q {
                let expected = gauss_newton[i][j] + mismatch[i][j] + nonlinearity[i][j];
                assert!(
                    (hessian[i][j] - expected).abs() < 1e-9 * expected.abs().max(1.0),
                    "H[{i}][{j}]={}, GN+mismatch+NL={}",
                    hessian[i][j],
                    expected
                );
            }
        }
    }

    #[test]
    fn evaluate_population_is_bitwise_identical_across_thread_counts() {
        let mut records = Vec::new();
        for id in 1..=8 {
            let s = format!("ID{id:03}");
            records.push(record_for_subject(
                &s,
                (id - 1) * 3,
                0.0,
                None,
                EventKind::BolusDose { amount: 100.0 },
            ));
            records.push(record_for_subject(
                &s,
                (id - 1) * 3 + 1,
                1.0,
                None,
                EventKind::Observation {
                    value: 4.5 + id as f64 * 0.1,
                },
            ));
            records.push(record_for_subject(
                &s,
                (id - 1) * 3 + 2,
                4.0,
                None,
                EventKind::Observation {
                    value: 1.5 + id as f64 * 0.05,
                },
            ));
        }
        let population = compile_events(&records).unwrap();
        let plan = model(AdministrationRoute::IvBolus);

        let policy_1 = RuntimePolicy {
            num_threads: Some(1),
            ..RuntimePolicy::default()
        };
        let policy_4 = RuntimePolicy {
            num_threads: Some(4),
            ..RuntimePolicy::default()
        };

        let eval_1 = evaluate_population(&plan, &population, &policy_1).unwrap();
        let eval_4 = evaluate_population(&plan, &population, &policy_4).unwrap();

        assert_eq!(eval_1.objective, eval_4.objective);
        assert_eq!(eval_1.subjects, eval_4.subjects);
        assert_eq!(eval_1.failed_subjects, eval_4.failed_subjects);
    }
}
