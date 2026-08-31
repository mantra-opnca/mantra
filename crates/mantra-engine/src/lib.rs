//! Analytical one-compartment execution and the transparent population objective.

use mantra_data::{EventKind, SegmentedPopulation, SubjectEvents};
use mantra_model::{
    cholesky, AdministrationRoute, EtaOptimizerMode, ExecutableModelPlan, ResidualError,
    RuntimePolicy,
};
use mantra_types::{MantraError, Result, SubjectId};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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

#[derive(Debug, Clone, Copy)]
struct State {
    gut: f64,
    central: f64,
    infusion_rate: f64,
    time: f64,
}

fn propagate(state: &mut State, target: f64, cl: f64, v: f64, ka: Option<f64>) -> Result<()> {
    let dt = target - state.time;
    if dt < 0.0 {
        return Err(MantraError::Validation(
            "events are not time ordered".into(),
        ));
    }
    if dt == 0.0 {
        return Ok(());
    }
    let k = cl / v;
    let exp_k = (-k * dt).exp();
    let infusion = if k > 0.0 {
        state.infusion_rate / k * (1.0 - exp_k)
    } else {
        state.infusion_rate * dt
    };
    let absorption = if let Some(ka) = ka {
        if (ka - k).abs() <= 1e-8 * ka.max(k).max(1.0) {
            ka * state.gut * dt * exp_k
        } else {
            ka * state.gut * (exp_k - (-ka * dt).exp()) / (ka - k)
        }
    } else {
        0.0
    };
    state.central = state.central * exp_k + infusion + absorption;
    if let Some(ka) = ka {
        state.gut *= (-ka * dt).exp();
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
    let (cl, v, ka) = (
        individual.clearance,
        individual.volume,
        individual.absorption_rate,
    );
    let mut state = State {
        gut: 0.0,
        central: 0.0,
        infusion_rate: 0.0,
        time: 0.0,
    };
    let mut predictions = Vec::new();
    for record in &subject.events {
        propagate(&mut state, record.time, cl, v, ka)?;
        match record.event {
            EventKind::BolusDose { amount } => {
                if model.kernel.administration == AdministrationRoute::OralFirstOrder {
                    return Err(MantraError::Validation(
                        "bolus event used with oral model".into(),
                    ));
                }
                state.central += amount;
            }
            EventKind::OralDose { amount } => {
                if model.kernel.administration != AdministrationRoute::OralFirstOrder {
                    return Err(MantraError::Validation(
                        "oral event used with non-oral model".into(),
                    ));
                }
                state.gut += amount;
            }
            EventKind::InfusionStart { rate } => {
                if model.kernel.administration != AdministrationRoute::Infusion {
                    return Err(MantraError::Validation(
                        "infusion event used with non-infusion model".into(),
                    ));
                }
                state.infusion_rate += rate;
            }
            EventKind::InfusionStop { rate } => {
                if state.infusion_rate + 1e-12 < rate {
                    return Err(MantraError::Validation(
                        "infusion stop exceeds active rate".into(),
                    ));
                }
                state.infusion_rate = (state.infusion_rate - rate).max(0.0);
            }
            EventKind::Observation { value } => predictions.push(Prediction {
                subject: subject.subject.clone(),
                time: record.time,
                source_row: record.source_row,
                prediction: state.central / v,
                record_state: PredictionRecordState::Observed,
                observation: Some(value),
                lloq: None,
                exclusion_reason: None,
            }),
            EventKind::CensoredObservation { lloq } => predictions.push(Prediction {
                subject: subject.subject.clone(),
                time: record.time,
                source_row: record.source_row,
                prediction: state.central / v,
                record_state: PredictionRecordState::Censored,
                observation: None,
                lloq: Some(lloq),
                exclusion_reason: None,
            }),
            EventKind::MissingObservation => predictions.push(Prediction {
                subject: subject.subject.clone(),
                time: record.time,
                source_row: record.source_row,
                prediction: state.central / v,
                record_state: PredictionRecordState::Missing,
                observation: None,
                lloq: None,
                exclusion_reason: None,
            }),
            EventKind::ExcludedObservation { value, ref reason } => predictions.push(Prediction {
                subject: subject.subject.clone(),
                time: record.time,
                source_row: record.source_row,
                prediction: state.central / v,
                record_state: PredictionRecordState::Excluded,
                observation: value,
                lloq: None,
                exclusion_reason: Some(reason.clone()),
            }),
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

fn gradient_hessian<F>(x: &[f64], step: f64, f: &F) -> Result<(Vec<f64>, Vec<Vec<f64>>)>
where
    F: Fn(&[f64]) -> Result<f64>,
{
    let n = x.len();
    let center = f(x)?;
    let mut gradient = vec![0.0; n];
    let mut hessian = vec![vec![0.0; n]; n];
    for i in 0..n {
        let h = step * x[i].abs().max(1.0);
        let mut plus = x.to_vec();
        let mut minus = x.to_vec();
        plus[i] += h;
        minus[i] -= h;
        let fp = f(&plus)?;
        let fm = f(&minus)?;
        gradient[i] = (fp - fm) / (2.0 * h);
        hessian[i][i] = (fp - 2.0 * center + fm) / (h * h);
        for j in 0..i {
            let hj = step * x[j].abs().max(1.0);
            let mut pp = x.to_vec();
            let mut pm = x.to_vec();
            let mut mp = x.to_vec();
            let mut mm = x.to_vec();
            pp[i] += h;
            pp[j] += hj;
            pm[i] += h;
            pm[j] -= hj;
            mp[i] -= h;
            mp[j] += hj;
            mm[i] -= h;
            mm[j] -= hj;
            let value = (f(&pp)? - f(&pm)? - f(&mp)? + f(&mm)?) / (4.0 * h * hj);
            hessian[i][j] = value;
            hessian[j][i] = value;
        }
    }
    Ok((gradient, hessian))
}

fn gradient_only<F>(x: &[f64], step: f64, f: &F) -> Result<Vec<f64>>
where
    F: Fn(&[f64]) -> Result<f64>,
{
    let n = x.len();
    let mut gradient = vec![0.0; n];
    for i in 0..n {
        let h = step * x[i].abs().max(1.0);
        let mut plus = x.to_vec();
        let mut minus = x.to_vec();
        plus[i] += h;
        minus[i] -= h;
        gradient[i] = (f(&plus)? - f(&minus)?) / (2.0 * h);
    }
    Ok(gradient)
}

/// Expected (Fisher) information for the conditional mode search: a Gauss-Newton
/// Jacobian-outer-product term for the observation model (finite-difference Jacobian of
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
    step: f64,
) -> Result<Vec<Vec<f64>>> {
    let q = eta.len();
    let base = simulate_subject(model, subject, eta)?;
    let mut jacobian = vec![vec![0.0; q]; base.len()];
    for j in 0..q {
        let h = step * eta[j].abs().max(1.0);
        let mut plus = eta.to_vec();
        let mut minus = eta.to_vec();
        plus[j] += h;
        minus[j] -= h;
        let predictions_plus = simulate_subject(model, subject, &plus)?;
        let predictions_minus = simulate_subject(model, subject, &minus)?;
        for row in 0..base.len() {
            jacobian[row][j] =
                (predictions_plus[row].prediction - predictions_minus[row].prediction) / (2.0 * h);
        }
    }
    let mut information = vec![vec![0.0; q]; q];
    for (row, prediction) in base.iter().enumerate() {
        if matches!(
            prediction.record_state,
            PredictionRecordState::Missing | PredictionRecordState::Excluded
        ) {
            continue;
        }
        let weight = model.residual.fisher_weight(prediction.prediction);
        for a in 0..q {
            for b in 0..q {
                information[a][b] += weight * jacobian[row][a] * jacobian[row][b];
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
                gradient_hessian(&eta, policy.finite_difference_step, &objective)?
            }
            EtaOptimizerMode::FisherScoring => {
                let gradient = gradient_only(&eta, policy.finite_difference_step, &objective)?;
                let information =
                    eta_fisher_information(model, subject, &eta, policy.finite_difference_step)?;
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
    let conditional = objective(&eta)?;
    let (gradient, hessian) = gradient_hessian(&eta, policy.finite_difference_step, &objective)?;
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
    let mut subjects = Vec::with_capacity(population.subjects.len());
    let mut objective = 0.0;
    let mut failed = 0;
    let mut ordered_subjects: Vec<_> = population.subjects.iter().collect();
    ordered_subjects.sort_by(|left, right| left.subject.cmp(&right.subject));
    for subject in ordered_subjects {
        match evaluate_subject(model, subject, policy) {
            Ok(value) => {
                objective += value.laplace_nll;
                if !value.converged {
                    failed += 1;
                }
                subjects.push(value);
            }
            Err(error) => {
                return Err(MantraError::Numerical(format!(
                    "subject {} failed: {error}",
                    subject.subject.0
                )))
            }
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
}
