//! Issue #177, track A: what a gradient loses that holds every conditional mode fixed.
//!
//! `LaplaceContinuous` is `J = sum_i [U_i(eta_hat_i) + 1/2 ln|H_i(eta_hat_i)| - q/2 ln 2 pi]`. At a
//! mode the envelope theorem removes the mode's movement from `U_i`, not from the log determinant,
//! so the gradient with the modes held (`frozen`) lacks
//! `sum_i d/d(eta) [1/2 ln|H_i|] . d(eta_hat_i)/d(theta)` (`omitted`). This program reads both
//! at a list of points, and runs the same optimizer on the exact and on the partly frozen gradient.
//!
//! The three pieces come from three functions: the frozen gradient from the joint blocks and the
//! log determinant's own partials at a carried `eta`, the omission from that log determinant's eta
//! gradient and the implicit mode sensitivity, the exact gradient from the production adjoint. Their
//! agreement is therefore a check, and so are the central differences of `J` with the modes solved
//! again and with them held, which read no derivative at all.
//!
//! A measurement only: the frozen gradient is no estimator, and no fit of the library uses it.
//!
//! ```text
//! cargo run --profile heavy -p mantra-fit --example frozen_mode_ablation -- REQUEST.json
//! ```
//!
//! `validation/scripts/neural_frozen_mode_evidence.py` writes the requests and reads the answers.

use std::collections::BTreeMap;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::{covariates, evaluate_population, solve_cholesky_forward_substitution};
use mantra_exec::Axis;
use mantra_fit::adam::Adam;
use mantra_fit::objective_line_search::minimize_by_line_search;
use mantra_fit::rtr_core::{ManifoldObjective, ObjectiveEvaluation};
use mantra_fit::{FitConfig, OptimizerKind};
use mantra_information::{
    population_laplace_nll_implicit_adjoint_gradient,
    population_laplace_nll_implicit_adjoint_gradient_contracted,
    subject_half_logdet_and_gradient_at,
    subject_implicit_function_theorem_closure_with_precomputed,
    subject_laplace_implicit_adjoint_gradient_with_precomputed, subject_whitened_joint_blocks_at,
    theta_parameter_names, OmegaPrecomputedDerivatives,
};
use mantra_manifolds::CovarianceChart;
use mantra_model::networks::WeightSlot;
use mantra_model::{cholesky, load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math::ln;
use mantra_types::{MantraError, Result};
use serde::Deserialize;
use serde_json::{json, Value};

/// Steps of a fixed schedule between two entries of its objective trace.
const ADAM_TRACE_EVERY: usize = 25;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    events: String,
    /// Model packages of one structure, by the name of the point each one stands at.
    points: BTreeMap<String, String>,
    policy: RuntimePolicy,
    /// Step the fits of a `generic_ode` plan by the contracted adjoint (issue #455), the same
    /// gradient for less work.
    contracted_adjoint: bool,
    #[serde(default)]
    difference_step: Option<f64>,
    #[serde(default)]
    fits: Option<Fits>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fits {
    /// The point every line-search arm starts from.
    start: String,
    optimizer: OptimizerKind,
    max_iterations: usize,
    gradient_tolerance: f64,
    objective_tolerance: f64,
    /// The blocks whose gradient leaves the omitted term out, by arm; `exact` freezes none.
    arms: BTreeMap<String, Vec<String>>,
    adam_steps: usize,
    adam_rate: f64,
}

/// The gradient at one point and its parts, over `[fixed; residual; omega]`.
struct Split {
    objective: f64,
    exact: Vec<f64>,
    frozen: Vec<f64>,
    omitted: Vec<f64>,
    /// The production adjoint's own split, which holds the whitened mode `w` of `eta = B(c) w`.
    omitted_whitened: Vec<f64>,
    /// `sqrt(sum_i g_i^2)` of the subjects' exact gradients.
    score_sd: Vec<f64>,
    modes: Vec<Vec<f64>>,
    unconverged: usize,
    damped: usize,
}

struct Study {
    plan: ExecutableModelPlan,
    population: SegmentedPopulation,
    policy: RuntimePolicy,
    /// Each coordinate's block: `weights`, `structural`, `residual` or `omega`.
    blocks: Vec<&'static str>,
    contracted: bool,
}

fn coordinates(plan: &ExecutableModelPlan) -> Result<Vec<f64>> {
    let mut theta = plan.fixed_log_coordinates();
    theta.extend(plan.residual_log_coordinates());
    theta.extend(plan.free_omega_chart_point()?.coordinates()?);
    Ok(theta)
}

fn blocks(plan: &ExecutableModelPlan) -> Vec<&'static str> {
    let weights: Vec<_> = plan
        .model
        .networks
        .iter()
        .flat_map(|network| &network.layers)
        .flat_map(|layer| layer.weights.iter().chain(&layer.bias))
        .filter_map(|slot| match slot {
            WeightSlot::Parameter(id) => Some(id),
            WeightSlot::Constant(_) => None,
        })
        .collect();
    let mut out: Vec<_> = plan
        .fixed_parameter_ids
        .iter()
        .map(|id| match weights.contains(&id) {
            true => "weights",
            false => "structural",
        })
        .collect();
    out.resize(out.len() + plan.residual_parameter_count(), "residual");
    out.resize(theta_parameter_names(plan).len(), "omega");
    out
}

fn dot(a: &[f64], b: impl Iterator<Item = f64>) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Study {
    fn at(&self, theta: &[f64]) -> Result<ExecutableModelPlan> {
        let (fixed, rest) = theta.split_at(self.plan.fixed_parameter_ids.len());
        let (residual, omega) = rest.split_at(self.plan.residual_parameter_count());
        self.plan
            .with_fixed_log_coordinates(fixed)?
            .with_residual_log_coordinates(residual)?
            .with_free_omega_coordinates(omega)
    }

    /// `J` with every mode solved again, from a cold search: a function of `theta` alone.
    fn objective(&self, theta: &[f64]) -> Result<f64> {
        let evaluation = evaluate_population(&self.at(theta)?, &self.population, &self.policy)?;
        if let Some(subject) = evaluation.subjects.iter().find(|s| !s.converged) {
            return Err(MantraError::Numerical(format!(
                "the conditional mode of subject {} did not converge",
                subject.subject.0
            )));
        }
        evaluation
            .objective
            .ok_or_else(|| MantraError::Numerical("the objective is not defined".into()))
    }

    /// `U_i + 1/2 ln|H_i| - q/2 ln 2 pi` summed over the subjects at carried modes. The blocks are
    /// in the coordinates `z = L^-1 eta`, so `ln|H_i|` is their latent block's less `ln|Omega|`.
    fn objective_at_modes(&self, theta: &[f64], modes: &[Vec<f64>]) -> Result<f64> {
        let plan = self.at(theta)?;
        let precomputed = OmegaPrecomputedDerivatives::for_omega(&plan)?;
        let half_log_determinant = |factor: &[Vec<f64>]| -> f64 {
            factor.iter().enumerate().map(|(k, row)| ln(row[k])).sum()
        };
        let prior = half_log_determinant(&cholesky(&plan.omega)?);
        let mut total = 0.0;
        for (subject, eta) in self.population.subjects.iter().zip(modes) {
            let bound = covariates::bind_subject_covariates(&plan, subject)?;
            let plan = bound.as_ref().unwrap_or(&plan);
            let solver = self.policy.generic_ode_solver;
            let joint = subject_whitened_joint_blocks_at(plan, subject, eta, &precomputed, solver)?;
            total += joint.conditional_nll + half_log_determinant(&cholesky(&joint.eta_hessian)?)
                - prior
                - 0.5 * eta.len() as f64 * ln(2.0 * std::f64::consts::PI);
        }
        Ok(total)
    }

    /// The exact gradient and the omitted term as a fit reads them at every step: the adjoint's own
    /// `mu = H^-1 d/d(eta) [1/2 ln|H|]` against the joint blocks' cross derivatives, so no
    /// third-order pass beside the adjoint's. [`Self::split`] computes the same omission from its
    /// definition, and a report holds the two to each other.
    fn step_gradient(&self, theta: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        let plan = self.at(theta)?;
        let precomputed = OmegaPrecomputedDerivatives::for_omega(&plan)?;
        let factor = cholesky(&plan.omega)?;
        let (population, policy) = (&self.population, &self.policy);
        let adjoint = match self.contracted {
            true => {
                population_laplace_nll_implicit_adjoint_gradient_contracted(
                    &plan, population, policy, None,
                )?
                .gradient
            }
            false => population_laplace_nll_implicit_adjoint_gradient(&plan, population, policy)?,
        };
        let pairs: Vec<_> = self
            .population
            .subjects
            .iter()
            .zip(&adjoint.subjects)
            .collect();
        let terms = mantra_exec::scope(self.policy.num_threads, || {
            mantra_exec::try_map(Axis::Subject, &pairs, |(subject, own)| {
                if own.subject != subject.subject || !own.converged {
                    return Err(MantraError::Numerical(format!(
                        "subject {} has no converged conditional mode",
                        subject.subject.0
                    )));
                }
                let bound = covariates::bind_subject_covariates(&plan, subject)?;
                let joint = subject_whitened_joint_blocks_at(
                    bound.as_ref().unwrap_or(&plan),
                    subject,
                    &own.eta_hat,
                    &precomputed,
                    self.policy.generic_ode_solver,
                )?;
                let mu = solve_cholesky_forward_substitution(&factor, &own.adjoint)?;
                Ok(joint
                    .cross
                    .iter()
                    .map(|row| -dot(row, mu.iter().copied()))
                    .collect::<Vec<f64>>())
            })
        })??;
        let mut omitted = vec![0.0; theta.len()];
        for term in terms {
            for (sum, value) in omitted.iter_mut().zip(term) {
                *sum += value;
            }
        }
        Ok((adjoint.gradient.gradient.values, omitted))
    }

    fn split(&self, theta: &[f64]) -> Result<Split> {
        let plan = self.at(theta)?;
        let precomputed = OmegaPrecomputedDerivatives::for_omega(&plan)?;
        let solver = self.policy.generic_ode_solver;
        let objective = self.objective(theta)?;
        let subjects = mantra_exec::scope(self.policy.num_threads, || {
            mantra_exec::try_map(Axis::Subject, &self.population.subjects, |subject| {
                let closure = subject_implicit_function_theorem_closure_with_precomputed(
                    &plan,
                    subject,
                    &self.policy,
                    &precomputed,
                )?;
                let adjoint = subject_laplace_implicit_adjoint_gradient_with_precomputed(
                    &plan,
                    subject,
                    &self.policy,
                    &precomputed,
                )?;
                let bound = covariates::bind_subject_covariates(&plan, subject)?;
                let plan = bound.as_ref().unwrap_or(&plan);
                let eta = &closure.eta_hat;
                let joint =
                    subject_whitened_joint_blocks_at(plan, subject, eta, &precomputed, solver)?;
                let (_, by_theta, by_eta, damping) =
                    subject_half_logdet_and_gradient_at(plan, subject, eta, &precomputed, solver)?;
                let frozen: Vec<f64> = joint
                    .theta_gradient
                    .iter()
                    .zip(&by_theta)
                    .map(|(u, l)| u + l)
                    .collect();
                let omitted: Vec<f64> = (0..frozen.len())
                    .map(|c| {
                        dot(
                            &by_eta,
                            closure.eta_theta_sensitivity.iter().map(|row| row[c]),
                        )
                    })
                    .collect();
                let unconverged = !(closure.converged && adjoint.converged);
                let damped = damping > 0.0 || adjoint.eta_hessian_damping > 0.0;
                Ok::<_, MantraError>((closure, adjoint, frozen, omitted, unconverged, damped))
            })
        })??;
        let zero = vec![0.0; theta.len()];
        let mut out = Split {
            objective,
            exact: zero.clone(),
            frozen: zero.clone(),
            omitted: zero.clone(),
            omitted_whitened: zero.clone(),
            score_sd: zero,
            modes: Vec::new(),
            unconverged: 0,
            damped: 0,
        };
        for (closure, adjoint, frozen, omitted, unconverged, damped) in subjects {
            for c in 0..theta.len() {
                out.exact[c] += adjoint.gradient[c];
                out.frozen[c] += frozen[c];
                out.omitted[c] += omitted[c];
                out.omitted_whitened[c] += adjoint.ebe_sensitivity_correction[c];
                out.score_sd[c] += adjoint.gradient[c].powi(2);
            }
            out.modes.push(closure.eta_hat);
            out.unconverged += usize::from(unconverged);
            out.damped += usize::from(damped);
        }
        for value in &mut out.score_sd {
            *value = value.sqrt();
        }
        Ok(out)
    }

    fn report(&self, theta: &[f64], step: Option<f64>) -> Result<Value> {
        let split = self.split(theta)?;
        let differences = step.map(|step| {
            let quotient = |c: usize| -> Result<(f64, f64)> {
                // The five-point rule: the frozen functional bends sharply at a fitted point.
                let (mut again, mut held) = (0.0, 0.0);
                for (at, weight) in [(1.0, 8.0), (-1.0, -8.0), (2.0, -1.0), (-2.0, 1.0)] {
                    let mut point = theta.to_vec();
                    point[c] += at * step;
                    again += weight * self.objective(&point)?;
                    held += weight * self.objective_at_modes(&point, &split.modes)?;
                }
                Ok((again / (12.0 * step), held / (12.0 * step)))
            };
            mantra_exec::map_outer(Axis::Point, self.policy.num_threads, theta.len(), quotient)?
                .into_iter()
                .collect::<Result<Vec<_>>>()
        });
        let differences = match differences {
            None => Value::Null,
            Some(pairs) => {
                let (exact, frozen): (Vec<_>, Vec<_>) = pairs?.into_iter().unzip();
                json!({"exact": exact, "frozen": frozen})
            }
        };
        let plan = self.at(theta)?;
        let (stepped_exact, stepped_omitted) = self.step_gradient(theta)?;
        Ok(json!({
            "stepped": {"exact": stepped_exact, "omitted": stepped_omitted},
            "objective": split.objective,
            "objective_at_modes": self.objective_at_modes(theta, &split.modes)?,
            "theta": theta,
            "exact": split.exact,
            "frozen": split.frozen,
            "omitted": split.omitted,
            "omitted_whitened": split.omitted_whitened,
            "score_sd": split.score_sd,
            "central_differences": differences,
            "modes": split.modes,
            "unconverged_subjects": split.unconverged,
            "damped_subjects": split.damped,
            "omega": plan.omega,
        }))
    }

    /// The gradient an arm steps on: exact, less the omitted term in the blocks it freezes.
    fn arm_gradient(&self, theta: &[f64], frozen: &[String]) -> Result<Vec<f64>> {
        let (mut gradient, omitted) = self.step_gradient(theta)?;
        for (c, value) in gradient.iter_mut().enumerate() {
            if frozen.iter().any(|b| b == self.blocks[c]) {
                *value -= omitted[c];
            }
        }
        Ok(gradient)
    }

    fn adam(&self, start: &[f64], frozen: &[String], fits: &Fits) -> Result<(Vec<f64>, Vec<f64>)> {
        let mut theta = start.to_vec();
        let mut state = Adam::new(theta.len());
        let mut trace = Vec::new();
        for step in 0..fits.adam_steps {
            if step % ADAM_TRACE_EVERY == 0 {
                trace.push(self.objective(&theta)?);
            }
            let rate = fits.adam_rate * (1.0 - step as f64 / fits.adam_steps as f64);
            let moved = state.step(&self.arm_gradient(&theta, frozen)?, rate);
            for (value, change) in theta.iter_mut().zip(&moved) {
                *value += change;
            }
        }
        Ok((theta, trace))
    }
}

/// The refreshed objective with an arm's gradient.
struct ArmObjective<'a> {
    study: &'a Study,
    frozen: &'a [String],
}

impl ManifoldObjective for ArmObjective<'_> {
    fn evaluate(&mut self, theta: &[f64]) -> Result<ObjectiveEvaluation> {
        Ok(ObjectiveEvaluation {
            value: Some(self.study.objective(theta)?),
            feasible: true,
            gradient: self.study.arm_gradient(theta, self.frozen)?,
            hessian: None,
            metric: None,
            note: None,
        })
    }

    fn trial_value(&mut self, theta: &[f64]) -> Option<Result<f64>> {
        Some(self.study.objective(theta))
    }
}

/// An arm that fails keeps its place with the reason.
fn or_failure(result: Result<Value>) -> Value {
    result.unwrap_or_else(|error| json!({"failed": error.to_string()}))
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("a request file is required")?;
    let request: Request = serde_json::from_slice(&std::fs::read(path)?)?;
    let document = load_event_document(&std::fs::read(&request.events)?)?;
    let population = compile_event_document(&document.document)?;
    let mut plans = BTreeMap::new();
    for (name, path) in &request.points {
        let plan = covariates::bind_series_backed_covariates(
            load_model_package(&std::fs::read(path)?)?
                .package
                .compile()?,
            &population.declarations,
        )?;
        plans.insert(name.clone(), plan);
    }
    let first = plans.values().next().ok_or("a request names a point")?;
    let study = Study {
        plan: first.clone(),
        blocks: blocks(first),
        population,
        policy: request.policy,
        contracted: request.contracted_adjoint,
    };
    if study.blocks.len() != coordinates(first)?.len() {
        return Err("every parameter of the plan must be estimated".into());
    }
    let mut points = BTreeMap::new();
    for (name, plan) in &plans {
        let theta = coordinates(plan)?;
        points.insert(name.clone(), study.report(&theta, request.difference_step)?);
    }
    let (mut line_search, mut fixed_schedule) = (BTreeMap::new(), BTreeMap::new());
    if let Some(fits) = &request.fits {
        let start = coordinates(plans.get(&fits.start).ok_or("the start is not a point")?)?;
        let config = FitConfig {
            max_iterations: fits.max_iterations,
            gradient_tolerance: fits.gradient_tolerance,
            objective_tolerance: fits.objective_tolerance,
            ..FitConfig::default()
        };
        let mut optimum = None;
        for (arm, frozen) in &fits.arms {
            let run = || -> Result<(Vec<f64>, Value)> {
                let mut objective = ArmObjective {
                    study: &study,
                    frozen,
                };
                let end =
                    minimize_by_line_search(&mut objective, &start, fits.optimizer, &config, None)?;
                // Only the exact arm's end is a point the gradient table reads.
                let step = request.difference_step.filter(|_| frozen.is_empty());
                let mut value = study.report(&end.natural, step)?;
                value["stop"] = json!(format!("{:?}", end.stop));
                value["converged"] = json!(end.converged);
                value["trace"] = json!(end
                    .iterations
                    .iter()
                    .map(|iteration| iteration.objective)
                    .collect::<Vec<_>>());
                Ok((end.natural, value))
            };
            let value = or_failure(run().map(|(theta, value)| {
                if frozen.is_empty() {
                    optimum = Some(theta);
                }
                value
            }));
            line_search.insert(arm.clone(), value);
        }
        if let Some(optimum) = &optimum {
            for (arm, frozen) in &fits.arms {
                let run = || -> Result<Value> {
                    let (theta, trace) = study.adam(optimum, frozen, fits)?;
                    let mut value = study.report(&theta, None)?;
                    value["trace"] = json!(trace);
                    Ok(value)
                };
                fixed_schedule.insert(arm.clone(), or_failure(run()));
            }
        }
    }
    println!(
        "{}",
        json!({
            "parameters": theta_parameter_names(&study.plan),
            "blocks": study.blocks,
            "subjects": study.population.subjects.len(),
            "points": points,
            "line_search": line_search,
            "fixed_schedule": fixed_schedule,
        })
    );
    Ok(())
}
