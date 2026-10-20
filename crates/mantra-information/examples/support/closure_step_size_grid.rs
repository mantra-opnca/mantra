//! Shared body of the two population closure step-size grids for `validation/derivatives/`
//! (`population_conditional_nll_closure_step_size_grid`, issue #25, and
//! `population_laplace_nll_closure_step_size_grid`, issue #27).
//!
//! Each grid compares an exact implicit-function-theorem closure against a central-difference
//! oracle of the population objective, whose every perturbed point re-optimizes each subject's
//! conditional mode. The oracle owns that mode: the production search only supplies a starting
//! point, which the oracle then polishes with full Newton steps on the exact conditional
//! gradient and Hessian until the mode gradient norm is at most [`ORACLE_MODE_GRADIENT_BOUND`],
//! and it assembles the Laplace term itself. The production search alone was not enough (issue
//! #273): it accepted a step only on an observed objective decrease, which cannot be decided
//! once the predicted decrease reaches the objective's rounding error, so on this fixture it
//! gave up with the mode gradient near `4e-7` at some points however tight `eta_tolerance` was,
//! and the log-determinant term is first order in that mode error. Summing such subjects makes a
//! second difference wrong by `error / h^2`. The search has a rounding floor since that issue;
//! the oracle keeps its own modes so that it never leans on the search it checks.

use mantra_manifolds::CovarianceChart;
use mantra_types::math;
use std::fs;

use mantra_data::{compile_events, load_event_document, SegmentedPopulation, SubjectEvents};
use mantra_engine::{conditional_nll_gradient_hessian, evaluate_subject};
use mantra_information::{InformationDecomposition, PopulationGradientDecomposition};
use mantra_manifolds::SpdPoint;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

/// Mode gradient norm every oracle mode must reach; an oracle point that does not is an error,
/// never a silently summed term.
pub const ORACLE_MODE_GRADIENT_BOUND: f64 = 1e-12;
const ORACLE_POLISH_STEPS: usize = 25;
/// `eta_tolerance` the closure under test is evaluated at for the exactness rows. The production
/// default (`RuntimePolicy::default()`) is measured beside it, as its own labelled columns.
pub const CLOSURE_ETA_TOLERANCE: f64 = 1e-10;

/// Which population objective the oracle sums. Each of the two examples constructs one variant.
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq)]
pub enum OracleObjective {
    /// `sum_i Q_i(eta_hat_i)`.
    ConditionalNll,
    /// `sum_i Q_i(eta_hat_i) + 1/2 ln|H_i(eta_hat_i)|`; the `-q/2 ln 2 pi` constant does not
    /// depend on `theta` and is left out.
    LaplaceNll,
}

type Closure =
    fn(
        &ExecutableModelPlan,
        &SegmentedPopulation,
        &RuntimePolicy,
    ) -> mantra_types::Result<(PopulationGradientDecomposition, InformationDecomposition)>;

pub struct Grid {
    pub objective: OracleObjective,
    pub closure: Closure,
    pub description: &'static str,
    /// Report file stem under `validation/derivatives/reports/`; a smoke run adds `_smoke`.
    pub report_stem: &'static str,
    /// Largest error the best step of the grid may show, declared before the run.
    pub gradient_bound: f64,
    pub hessian_bound: f64,
}

fn apply_theta(model: &ExecutableModelPlan, theta: &[f64]) -> ExecutableModelPlan {
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_ids().len();
    let d = model.eta_dimension();
    let (fixed_log, rest) = theta.split_at(p);
    let (residual_log, omega_coordinates) = rest.split_at(r);
    let updated = model
        .with_fixed_log_coordinates(fixed_log)
        .expect("apply fixed-log coordinates")
        .with_residual_log_coordinates(residual_log)
        .expect("apply residual-log coordinates");
    let omega = SpdPoint::from_coordinates(d, omega_coordinates)
        .expect("rebuild Omega from log-Cholesky coordinates")
        .into_matrix();
    updated.with_omega(&omega).expect("apply Omega")
}

/// Lower Cholesky factor of a symmetric positive definite matrix (the oracle's own).
#[allow(clippy::needless_range_loop)]
fn cholesky(matrix: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, String> {
    let n = matrix.len();
    let mut lower = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = matrix[i][j];
            for k in 0..j {
                sum -= lower[i][k] * lower[j][k];
            }
            if i == j {
                if sum <= 0.0 {
                    return Err("oracle conditional Hessian is not positive definite".into());
                }
                lower[i][i] = sum.sqrt();
            } else {
                lower[i][j] = sum / lower[j][j];
            }
        }
    }
    Ok(lower)
}

#[allow(clippy::needless_range_loop)]
fn cholesky_solve(lower: &[Vec<f64>], rhs: &[f64]) -> Vec<f64> {
    let n = rhs.len();
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= lower[i][k] * y[k];
        }
        y[i] = sum / lower[i][i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in i + 1..n {
            sum -= lower[k][i] * x[k];
        }
        x[i] = sum / lower[i][i];
    }
    x
}

/// One subject's term of the oracle objective at its polished conditional mode, and the mode
/// gradient norm it was accepted at.
fn oracle_subject_term(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    objective: OracleObjective,
) -> Result<(f64, f64), String> {
    let mut eta = evaluate_subject(model, subject, policy)
        .map_err(|error| error.to_string())?
        .eta;
    let mut last_norm = f64::INFINITY;
    for _ in 0..ORACLE_POLISH_STEPS {
        let (value, gradient, hessian) =
            conditional_nll_gradient_hessian(model, subject, &eta, policy.generic_ode_solver)
                .map_err(|error| error.to_string())?;
        let norm = gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
        let lower = cholesky(&hessian)?;
        if norm <= ORACLE_MODE_GRADIENT_BOUND {
            let term = match objective {
                OracleObjective::ConditionalNll => value,
                OracleObjective::LaplaceNll => {
                    value
                        + lower
                            .iter()
                            .enumerate()
                            .map(|(i, row)| math::ln(row[i]))
                            .sum::<f64>()
                }
            };
            return Ok((term, norm));
        }
        last_norm = norm;
        for (coordinate, step) in eta.iter_mut().zip(cholesky_solve(&lower, &gradient)) {
            *coordinate -= step;
        }
    }
    Err(format!(
        "oracle mode of {:?} stopped at gradient norm {last_norm:e}, above the declared {ORACLE_MODE_GRADIENT_BOUND:e}",
        subject.subject
    ))
}

fn max_abs_error(
    exact: &(Vec<f64>, Vec<Vec<f64>>),
    oracle: &(Vec<f64>, Vec<Vec<f64>>),
) -> (f64, f64) {
    let gradient = exact
        .0
        .iter()
        .zip(&oracle.0)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let hessian = exact
        .1
        .iter()
        .flatten()
        .zip(oracle.1.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    (gradient, hessian)
}

pub fn run(grid: Grid) {
    let mut mode = String::from("smoke");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mode" => mode = args.next().expect("--mode expects smoke|full"),
            other => panic!("unknown argument '{other}'"),
        }
    }
    assert!(
        mode == "smoke" || mode == "full",
        "--mode expects smoke|full, got '{mode}'"
    );
    let steps = if mode == "smoke" {
        vec![1e-3, 1e-4, 1e-5]
    } else {
        vec![1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
    };

    let model_bytes = include_bytes!("../../../../fixtures/one_compartment_oral.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let events_bytes = include_bytes!("../../../../fixtures/one_compartment_oral.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");

    let default_policy = RuntimePolicy::default();
    let tight_policy = RuntimePolicy {
        eta_tolerance: CLOSURE_ETA_TOLERANCE,
        ..RuntimePolicy::default()
    };
    let closure_at = |policy: &RuntimePolicy| {
        let (gradient, hessian) = (grid.closure)(&plan, &population, policy)
            .expect("exact implicit-function-theorem closure");
        (
            gradient.gradient.parameters,
            (gradient.gradient.values, hessian.information.values),
        )
    };
    let (theta_parameters, exact) = closure_at(&tight_policy);
    let (_, exact_at_default) = closure_at(&default_policy);
    // The exactness rows only mean something if the closure's own modes met the tolerance.
    let closure_mode_gradient_norm = population
        .subjects
        .iter()
        .map(|subject| {
            let evaluation =
                evaluate_subject(&plan, subject, &tight_policy).expect("closure-point mode");
            assert!(
                evaluation.converged,
                "closure-point mode of {:?} did not converge at eta_tolerance {CLOSURE_ETA_TOLERANCE:e}",
                subject.subject
            );
            evaluation.gradient_norm
        })
        .fold(0.0_f64, f64::max);

    let mut theta0 = plan.fixed_log_coordinates();
    theta0.extend(plan.residual_log_coordinates());
    theta0.extend(
        plan.omega_chart_point()
            .expect("Omega is SPD")
            .coordinates()
            .expect("Omega log-Cholesky coordinates"),
    );

    let oracle_evaluations = std::cell::Cell::new(0usize);
    let worst_oracle_mode_gradient_norm = std::cell::Cell::new(0.0_f64);
    let oracle_objective = |theta: &[f64]| -> Result<f64, String> {
        let candidate = apply_theta(&plan, theta);
        let mut total = 0.0;
        for subject in &population.subjects {
            let (term, norm) =
                oracle_subject_term(&candidate, subject, &default_policy, grid.objective)?;
            oracle_evaluations.set(oracle_evaluations.get() + 1);
            worst_oracle_mode_gradient_norm.set(worst_oracle_mode_gradient_norm.get().max(norm));
            total += term;
        }
        Ok(total)
    };

    let mut rows = Vec::new();
    let (mut best_gradient, mut best_hessian) = (f64::INFINITY, f64::INFINITY);
    for &step in &steps {
        let oracle =
            mantra_reference::finite_difference_gradient_hessian(&theta0, step, &oracle_objective)
                .expect("finite-difference oracle");
        let (gradient_max_abs_error, hessian_max_abs_error) = max_abs_error(&exact, &oracle);
        let (default_gradient, default_hessian) = max_abs_error(&exact_at_default, &oracle);
        best_gradient = best_gradient.min(gradient_max_abs_error);
        best_hessian = best_hessian.min(hessian_max_abs_error);
        println!(
            "step={step:e} gradient_max_abs_error={gradient_max_abs_error:e} hessian_max_abs_error={hessian_max_abs_error:e} (default eta_tolerance: {default_gradient:e}, {default_hessian:e})"
        );
        rows.push(serde_json::json!({
            "step": step,
            "gradient_max_abs_error": gradient_max_abs_error,
            "hessian_max_abs_error": hessian_max_abs_error,
            "default_eta_tolerance_gradient_max_abs_error": default_gradient,
            "default_eta_tolerance_hessian_max_abs_error": default_hessian,
        }));
    }
    let passed = best_gradient <= grid.gradient_bound && best_hessian <= grid.hessian_bound;

    let report = serde_json::json!({
        "mode": mode,
        "description": grid.description,
        "fixture": "fixtures/one_compartment_oral.model.json + fixtures/one_compartment_oral.events.json",
        "theta_parameters": theta_parameters,
        "theta": theta0,
        "closure": {
            "eta_tolerance": CLOSURE_ETA_TOLERANCE,
            "worst_mode_gradient_norm": closure_mode_gradient_norm,
            "default_eta_tolerance": default_policy.eta_tolerance,
        },
        "oracle": {
            "mode": "production conditional-mode search as the starting point, then full Newton steps on the exact conditional gradient and Hessian",
            "mode_gradient_bound": ORACLE_MODE_GRADIENT_BOUND,
            "worst_mode_gradient_norm": worst_oracle_mode_gradient_norm.get(),
            "subject_evaluations": oracle_evaluations.get(),
        },
        "rows": rows,
        "gate": {
            "best_step_gradient_max_abs_error": best_gradient,
            "gradient_bound": grid.gradient_bound,
            "best_step_hessian_max_abs_error": best_hessian,
            "hessian_bound": grid.hessian_bound,
            "passed": passed,
        },
    });
    let suffix = if mode == "smoke" { "_smoke" } else { "" };
    let path = format!(
        "validation/derivatives/reports/{}{suffix}.json",
        grid.report_stem
    );
    fs::create_dir_all("validation/derivatives/reports").expect("create report directory");
    fs::write(
        &path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");
    if !passed {
        eprintln!(
            "closure step-size grid FAILED: best-step errors {best_gradient:e} (gradient, bound {:e}) and {best_hessian:e} (Hessian, bound {:e})",
            grid.gradient_bound, grid.hessian_bound
        );
        std::process::exit(1);
    }
}
