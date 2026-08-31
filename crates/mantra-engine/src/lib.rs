//! Analytical one-compartment execution and the transparent population objective.

use mantra_data::{EventKind, SegmentedPopulation, SubjectEvents};
use mantra_model::{
    cholesky, AdministrationRoute, PopulationParameters, ResidualError, RuntimePolicy,
    ScientificModel,
};
use mantra_types::{MantraError, Result, SubjectId};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Prediction {
    pub subject: SubjectId,
    pub time: f64,
    pub source_row: usize,
    pub prediction: f64,
    pub observation: Option<f64>,
    pub lloq: Option<f64>,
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

fn individual_parameters(
    pop: &PopulationParameters,
    eta: &[f64],
) -> Result<(f64, f64, Option<f64>)> {
    if eta.len() != pop.eta_dimension() {
        return Err(MantraError::Validation("eta dimension mismatch".into()));
    }
    Ok((
        pop.cl * eta[0].exp(),
        pop.v * eta[1].exp(),
        pop.ka.map(|ka| ka * eta[2].exp()),
    ))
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
    model: &ScientificModel,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<Prediction>> {
    model.validate()?;
    let (cl, v, ka) = individual_parameters(&model.parameters, eta)?;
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
                if model.route == AdministrationRoute::OralFirstOrder {
                    return Err(MantraError::Validation(
                        "bolus event used with oral model".into(),
                    ));
                }
                state.central += amount;
            }
            EventKind::OralDose { amount } => {
                if model.route != AdministrationRoute::OralFirstOrder {
                    return Err(MantraError::Validation(
                        "oral event used with non-oral model".into(),
                    ));
                }
                state.gut += amount;
            }
            EventKind::InfusionStart { rate } => {
                if model.route != AdministrationRoute::Infusion {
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
                observation: Some(value),
                lloq: None,
            }),
            EventKind::CensoredObservation { lloq } => predictions.push(Prediction {
                subject: subject.subject.clone(),
                time: record.time,
                source_row: record.source_row,
                prediction: state.central / v,
                observation: None,
                lloq: Some(lloq),
            }),
            EventKind::MissingObservation => predictions.push(Prediction {
                subject: subject.subject.clone(),
                time: record.time,
                source_row: record.source_row,
                prediction: state.central / v,
                observation: None,
                lloq: None,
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
    model: &ScientificModel,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<f64> {
    let predictions = simulate_subject(model, subject, eta)?;
    Ok(observation_nll(&predictions, &model.parameters.residual)?
        + eta_prior_nll(eta, &model.parameters.omega)?)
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

pub fn evaluate_subject(
    model: &ScientificModel,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
) -> Result<SubjectEvaluation> {
    let q = model.parameters.eta_dimension();
    let mut eta = vec![0.0; q];
    let objective = |value: &[f64]| conditional_nll(model, subject, value);
    let mut converged = false;
    let mut iterations = 0;
    for iteration in 0..policy.eta_max_iterations {
        iterations = iteration + 1;
        let (gradient, hessian) =
            gradient_hessian(&eta, policy.finite_difference_step, &objective)?;
        let gradient_norm = gradient.iter().map(|v| v * v).sum::<f64>().sqrt();
        if gradient_norm <= policy.eta_tolerance {
            converged = true;
            break;
        }
        let lower_bound = hessian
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
            let mut regularized = hessian.clone();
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
    model: &ScientificModel,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<PopulationEvaluation> {
    let mut subjects = Vec::with_capacity(population.subjects.len());
    let mut objective = 0.0;
    let mut failed = 0;
    for subject in &population.subjects {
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
    use mantra_model::{PopulationParameters, ResidualError};
    use mantra_types::{SemanticId, Unit};

    fn model(route: AdministrationRoute) -> ScientificModel {
        let oral = route == AdministrationRoute::OralFirstOrder;
        ScientificModel {
            id: SemanticId("fixture".into()),
            route,
            parameters: PopulationParameters {
                cl: 4.0,
                v: 20.0,
                ka: oral.then_some(1.2),
                omega: if oral {
                    vec![
                        vec![0.1, 0.0, 0.0],
                        vec![0.0, 0.1, 0.0],
                        vec![0.0, 0.0, 0.1],
                    ]
                } else {
                    vec![vec![0.1, 0.0], vec![0.0, 0.1]]
                },
                residual: ResidualError::Additive { sigma_add: 0.1 },
            },
            amount_unit: Unit::new("mg").unwrap(),
            time_unit: Unit::new("h").unwrap(),
            concentration_unit: Unit::new("mg/L").unwrap(),
        }
    }

    fn record(row: usize, time: f64, order: Option<i32>, event: EventKind) -> EventRecord {
        EventRecord {
            subject: SubjectId("s1".into()),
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
}
