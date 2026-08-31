//! Natural-gradient fitting for fixed effects with declared metric regularization.

use mantra_data::SegmentedPopulation;
use mantra_engine::{evaluate_population, solve_cholesky, PopulationEvaluation};
use mantra_information::{expected_fim_eta_zero, fixed_log_coordinates};
use mantra_model::{cholesky, RuntimePolicy, ScientificModel};
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitConfig {
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub initial_step: f64,
    pub objective_tolerance: f64,
    pub metric_ridge: f64,
    pub finite_difference_step: f64,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            max_iterations: 30,
            gradient_tolerance: 1e-5,
            initial_step: 1.0,
            objective_tolerance: 1e-4,
            metric_ridge: 1e-6,
            finite_difference_step: 1e-4,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitIteration {
    pub iteration: usize,
    pub objective: f64,
    pub gradient_norm: f64,
    pub step: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitResult {
    pub optimizer: String,
    pub metric: String,
    pub model: ScientificModel,
    pub objective: f64,
    pub converged: bool,
    pub iterations: Vec<FitIteration>,
    pub uncertainty: Vec<ParameterUncertainty>,
    pub uncertainty_status: String,
    pub population_evaluation: PopulationEvaluation,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParameterUncertainty {
    pub parameter: String,
    pub estimate: f64,
    pub standard_error: f64,
    pub relative_standard_error_percent: f64,
    pub chart: String,
}

fn update_model(model: &ScientificModel, coordinates: &[f64]) -> Result<ScientificModel> {
    let mut updated = model.clone();
    updated.parameters.cl = coordinates[0].exp();
    updated.parameters.v = coordinates[1].exp();
    if coordinates.len() == 3 {
        updated.parameters.ka = Some(coordinates[2].exp());
    }
    updated.validate()?;
    Ok(updated)
}

fn objective(
    model: &ScientificModel,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<f64> {
    Ok(evaluate_population(model, population, policy)?.objective)
}

fn gradient(
    model: &ScientificModel,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<Vec<f64>> {
    let coordinates = fixed_log_coordinates(model);
    let mut gradient = vec![0.0; coordinates.len()];
    for i in 0..coordinates.len() {
        let mut plus = coordinates.clone();
        let mut minus = coordinates.clone();
        plus[i] += step;
        minus[i] -= step;
        gradient[i] = (objective(&update_model(model, &plus)?, population, policy)?
            - objective(&update_model(model, &minus)?, population, policy)?)
            / (2.0 * step);
    }
    Ok(gradient)
}

fn observed_hessian(
    model: &ScientificModel,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<Vec<Vec<f64>>> {
    let coordinates = fixed_log_coordinates(model);
    let n = coordinates.len();
    let center = objective(model, population, policy)?;
    let mut hessian = vec![vec![0.0; n]; n];
    for i in 0..n {
        let mut plus = coordinates.clone();
        let mut minus = coordinates.clone();
        plus[i] += step;
        minus[i] -= step;
        hessian[i][i] = (objective(&update_model(model, &plus)?, population, policy)?
            - 2.0 * center
            + objective(&update_model(model, &minus)?, population, policy)?)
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
            let value = (objective(&update_model(model, &pp)?, population, policy)?
                - objective(&update_model(model, &pm)?, population, policy)?
                - objective(&update_model(model, &mp)?, population, policy)?
                + objective(&update_model(model, &mm)?, population, policy)?)
                / (4.0 * step.powi(2));
            hessian[i][j] = value;
            hessian[j][i] = value;
        }
    }
    Ok(hessian)
}

fn observed_uncertainty(
    model: &ScientificModel,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<Vec<ParameterUncertainty>> {
    let hessian = observed_hessian(model, population, policy, step)?;
    let lower = cholesky(&hessian).map_err(|_| {
        MantraError::Numerical("observed fixed-effect Hessian is not positive definite".into())
    })?;
    let estimates = {
        let mut values = vec![model.parameters.cl, model.parameters.v];
        if let Some(ka) = model.parameters.ka {
            values.push(ka);
        }
        values
    };
    let names = if estimates.len() == 3 {
        vec!["CL", "V", "Ka"]
    } else {
        vec!["CL", "V"]
    };
    let mut result = Vec::with_capacity(estimates.len());
    for i in 0..estimates.len() {
        let mut basis = vec![0.0; estimates.len()];
        basis[i] = 1.0;
        let variance_log = solve_cholesky(&lower, &basis)?[i];
        if !variance_log.is_finite() || variance_log <= 0.0 {
            return Err(MantraError::Numerical(
                "observed covariance has a non-positive diagonal".into(),
            ));
        }
        let relative_se = variance_log.sqrt();
        result.push(ParameterUncertainty {
            parameter: names[i].into(),
            estimate: estimates[i],
            standard_error: estimates[i] * relative_se,
            relative_standard_error_percent: 100.0 * relative_se,
            chart: "observed Hessian in log-positive fixed-effect coordinates; delta method".into(),
        });
    }
    Ok(result)
}

fn finalize_result(
    method: (&str, &str),
    model: ScientificModel,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    converged: bool,
    iterations: Vec<FitIteration>,
) -> Result<FitResult> {
    let population_evaluation = evaluate_population(&model, population, policy)?;
    let (uncertainty, uncertainty_status) =
        match observed_uncertainty(&model, population, policy, config.finite_difference_step) {
            Ok(values) => (values, "available".into()),
            Err(error) => (Vec::new(), format!("unavailable: {error}")),
        };
    Ok(FitResult {
        optimizer: method.0.into(),
        metric: method.1.into(),
        objective: population_evaluation.objective,
        model,
        converged,
        iterations,
        uncertainty,
        uncertainty_status,
        population_evaluation,
    })
}

pub fn fit_natural_gradient(
    initial: &ScientificModel,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    let mut model = initial.clone();
    let mut trace = Vec::new();
    let mut converged = false;
    for iteration in 0..config.max_iterations {
        let current = objective(&model, population, policy)?;
        let gradient = gradient(&model, population, policy, config.finite_difference_step)?;
        let norm = gradient.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm < config.gradient_tolerance {
            converged = true;
            trace.push(FitIteration {
                iteration,
                objective: current,
                gradient_norm: norm,
                step: 0.0,
            });
            break;
        }
        let mut metric =
            expected_fim_eta_zero(&model, population, config.finite_difference_step)?.values;
        for (i, row) in metric.iter_mut().enumerate() {
            row[i] += config.metric_ridge * row[i].abs().max(1.0);
        }
        let lower = cholesky(&metric).map_err(|_| {
            MantraError::Numerical("regularized expected-information metric is not SPD".into())
        })?;
        let direction = solve_cholesky(&lower, &gradient)?;
        let coordinates = fixed_log_coordinates(&model);
        let mut alpha = config.initial_step;
        let mut accepted = None;
        for _ in 0..20 {
            let candidate_coordinates: Vec<f64> = coordinates
                .iter()
                .zip(&direction)
                .map(|(x, d)| x - alpha * d)
                .collect();
            let candidate = update_model(&model, &candidate_coordinates)?;
            let candidate_objective = objective(&candidate, population, policy)?;
            if candidate_objective < current {
                accepted = Some((candidate, candidate_objective));
                break;
            }
            alpha *= 0.5;
        }
        trace.push(FitIteration {
            iteration,
            objective: current,
            gradient_norm: norm,
            step: if accepted.is_some() { alpha } else { 0.0 },
        });
        if let Some((candidate, candidate_objective)) = accepted {
            model = candidate;
            if current - candidate_objective <= config.objective_tolerance * (1.0 + current.abs()) {
                converged = true;
                break;
            }
        } else {
            break;
        }
    }
    finalize_result(
        (
            "damped_natural_gradient",
            "individual_expected_fim_at_eta_zero + diagonal ridge; fixed-effect block only",
        ),
        model,
        population,
        policy,
        config,
        converged,
        trace,
    )
}

/// Euclidean steepest-descent comparator over the identical log-fixed-effect chart.
pub fn fit_euclidean(
    initial: &ScientificModel,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    let mut model = initial.clone();
    let mut trace = Vec::new();
    let mut converged = false;
    for iteration in 0..config.max_iterations {
        let current = objective(&model, population, policy)?;
        let gradient = gradient(&model, population, policy, config.finite_difference_step)?;
        let norm = gradient.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm < config.gradient_tolerance {
            converged = true;
            trace.push(FitIteration {
                iteration,
                objective: current,
                gradient_norm: norm,
                step: 0.0,
            });
            break;
        }
        let coordinates = fixed_log_coordinates(&model);
        let direction: Vec<f64> = gradient.iter().map(|value| value / norm.max(1.0)).collect();
        let mut alpha = config.initial_step;
        let mut accepted = None;
        for _ in 0..20 {
            let candidate_coordinates: Vec<f64> = coordinates
                .iter()
                .zip(&direction)
                .map(|(x, d)| x - alpha * d)
                .collect();
            let candidate = update_model(&model, &candidate_coordinates)?;
            let candidate_objective = objective(&candidate, population, policy)?;
            if candidate_objective < current {
                accepted = Some((candidate, candidate_objective));
                break;
            }
            alpha *= 0.5;
        }
        trace.push(FitIteration {
            iteration,
            objective: current,
            gradient_norm: norm,
            step: if accepted.is_some() { alpha } else { 0.0 },
        });
        if let Some((candidate, candidate_objective)) = accepted {
            model = candidate;
            if current - candidate_objective <= config.objective_tolerance * (1.0 + current.abs()) {
                converged = true;
                break;
            }
        } else {
            break;
        }
    }
    finalize_result(
        (
            "euclidean_steepest_descent",
            "identity in log-fixed-effect chart",
        ),
        model,
        population,
        policy,
        config,
        converged,
        trace,
    )
}
