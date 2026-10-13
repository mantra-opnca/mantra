//! Issues #280 and #278: the Laplace objective and its derivatives as a random-effect covariance
//! goes singular along a direction that is not a coordinate axis.
//!
//! **Derivatives of the single-level objective.** One fixture (`validation/basic`), its Omega
//! declared by the factor `L` with the last Cholesky pivot taken from `1e-1` down to `1e-12` (a
//! smallest eigenvalue from about `1e-2` to `1e-24`). At each, for the dense closure and for the
//! adjoint backend:
//!
//! - the analytic gradient over `theta = [fixed_log; residual_log; omega_log_cholesky]` against a
//!   central difference of the cold population objective (step `1e-4`);
//! - the Hessian (the dense one, and the matrix-free operator applied to each axis) against a
//!   central difference of the dense gradient (step `1e-3`);
//! - the gradient and the observed Hessian of the three-node adaptive Gauss-Hermite objective
//!   against central differences of that objective and of that gradient.
//!
//! **The value path of an occasion-aware plan.** `fixtures/one_compartment_oral_iov*`, the same
//! sweep of Omega's last pivot with the last row of its factor off the axis, at a mode tolerance
//! of `1e-9`: how many subjects' mode searches converge and in how many iterations, the objective,
//! and the closure's gradient against a central difference of the objective.
//!
//! **A group-level plan.** `fixtures/one_compartment_iv_bolus_group_only` with a second
//! subject-level effect on the volume, the same sweep of Omega's last pivot: the group closure's
//! objective and its gradient against a central difference of it.
//!
//! **A fit whose random effects are variables of the step.** The two-class mixture of
//! `validation/population_mixture` by `JointSimultaneous` and by the default `Rtr` from the same
//! start, sixty iterations each: the objective each ends at.
//!
//! **A fit whose conditional modes sit at the objective's resolution.** The parent-metabolite fit
//! of `validation/multi_endpoint` by the default `Rtr`, whose path passes through Omega variances
//! near `1e-13`: how many subject evaluations ended without a converged mode, and what the line
//! searches of the mode searches cost.
//!
//! **A loose prior.** The fixture of `validation/explore`, the first eta's prior standard deviation
//! taken from `1` to `1e12`: the mode searches' iterations and the objective. This end of the
//! scale worked before the issue and is a control that it still does.
//!
//! Writes the report to the path given as the first argument, or to
//! `validation/omega_conditioning/reports/conditioning.json`. The second argument is the last
//! decade of the pivot sweeps (`12` for `1e-12`, the default). A row that cannot be evaluated is
//! recorded with its failure, not a panic.
//!
//! A plan is given its covariance by the factor (issue #278), which the commits before that issue
//! cannot do: `validation/scripts/omega_conditioning_baseline.sh` builds this example as it was
//! at `033c5043`, which hands them the matrix `L L^T` and takes the same sweeps, and
//! `plot_omega_conditioning.py` sets the two beside each other. Past a pivot of `1e-6` those
//! commits refuse the matrix, and the row says so.

#[path = "../tests/support/population_mixture.rs"]
mod support;

use mantra_manifolds::CovarianceChart;
use std::fs;
use std::path::{Path, PathBuf};

use mantra_data::SegmentedPopulation;
use mantra_engine::evaluate_population;
use mantra_engine::occasion_population::{
    evaluate_population_occasion_aware, OccasionPopulationSettings, OccasionPopulationTreatment,
    OccasionSubjectOutcome,
};
use mantra_fit::{fit_with_optimizer, FitConfig, LatentCoordinates, OptimizerKind};
use mantra_information::{
    group_model_at_theta, group_theta_coordinates, occasion_model_at_theta,
    occasion_theta_coordinates, population_agq_nll_gradient_cached,
    population_agq_nll_observed_hessian_cached, population_group_laplace_nll_closure,
    population_laplace_nll_implicit_adjoint_gradient,
    population_laplace_nll_implicit_function_theorem_closure,
    population_occasion_laplace_nll_closure, HessianVectorScope, OccasionClosureSettings,
    PopulationLaplaceHessianVectorOperator,
};
use mantra_manifolds::{symmetric_eigenvalues, MatrixFreeOperator, SpdPoint};
use mantra_model::{
    load_model_package, ExecutableModelPlan, LaplaceGradientBackend, MarginalApproximation,
    RuntimePolicy,
};
use serde_json::{json, Value};

const GRADIENT_STEP: f64 = 1e-4;
const HESSIAN_STEP: f64 = 1e-3;
/// Nodes per random effect of the adaptive Gauss-Hermite objective measured.
const QUADRATURE_NODES: usize = 3;
/// The mode tolerance and budget of the occasion-aware rows: tight enough that a central
/// difference of the objective at `GRADIENT_STEP` resolves the gradient.
const OCCASION_MODE_TOLERANCE: f64 = 1e-9;
const OCCASION_MODE_ITERATIONS: usize = 200;
/// The budget of the two fits, and how far from the classes' midpoint each clearance starts.
const FIT_ITERATIONS: usize = 60;
const FIT_START_OFFSET: f64 = 2.5;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The step of the group closure's own log-determinant difference, the group fitters' default.
const GROUP_LOGDET_STEP: f64 = 1e-4;

/// The fixture with Omega declared by the factor `L`, whose last pivot is `pivot`.
fn model_with_pivot(base: &ExecutableModelPlan, pivot: f64) -> ExecutableModelPlan {
    base.with_omega_factor(&[
        vec![0.23, 0.0, 0.0],
        vec![0.02, 0.17, 0.0],
        vec![0.03, 0.01, pivot],
    ])
    .expect("the factor is one")
}

/// `theta = [fixed_log; residual_log; omega_log_cholesky]` of a plan.
fn theta_of(model: &ExecutableModelPlan) -> Vec<f64> {
    let mut theta = model.free_fixed_coordinates();
    theta.extend(model.free_residual_log_coordinates());
    theta.extend(
        model
            .free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    theta
}

fn model_at(model: &ExecutableModelPlan, theta: &[f64]) -> ExecutableModelPlan {
    let p = model.free_fixed_coordinates().len();
    let r = model.free_residual_log_coordinates().len();
    let q = model.free_omega_matrix().len();
    let omega = SpdPoint::from_coordinates(q, &theta[p + r..]).unwrap();
    model
        .with_free_fixed_coordinates(&theta[..p])
        .unwrap()
        .with_free_residual_log_coordinates(&theta[p..p + r])
        .unwrap()
        .with_free_omega_factor(omega.lower())
        .unwrap()
}

fn central_difference<const N: usize>(
    theta: &[f64],
    step: f64,
    value: impl Fn(&[f64]) -> [Vec<f64>; N],
) -> Vec<[Vec<f64>; N]> {
    (0..theta.len())
        .map(|j| {
            let (mut plus, mut minus) = (theta.to_vec(), theta.to_vec());
            plus[j] += step;
            minus[j] -= step;
            let (a, b) = (value(&plus), value(&minus));
            std::array::from_fn(|n| {
                a[n].iter()
                    .zip(&b[n])
                    .map(|(x, y)| (x - y) / (2.0 * step))
                    .collect()
            })
        })
        .collect()
}

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0, |m: f64, v| m.max(v.abs()))
}

fn row(base: &ExecutableModelPlan, people: &SegmentedPopulation, pivot: f64) -> Value {
    let model = model_with_pivot(base, pivot);
    let theta = theta_of(&model);
    let omega_from = theta.len() - 6;
    let dense_policy = RuntimePolicy::default();
    let adjoint_policy = RuntimePolicy {
        laplace_gradient_backend: LaplaceGradientBackend::ImplicitAdjoint,
        ..RuntimePolicy::default()
    };
    let mut eigenvalues = symmetric_eigenvalues(&model.omega).unwrap();
    eigenvalues.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let objective = |at: &[f64]| {
        evaluate_population(&model_at(&model, at), people, &dense_policy)
            .unwrap()
            .objective
            .unwrap()
    };
    let dense_gradient = |at: &[f64]| {
        population_laplace_nll_implicit_function_theorem_closure(
            &model_at(&model, at),
            people,
            &dense_policy,
        )
        .unwrap()
        .0
        .gradient
        .values
    };
    let (dense, information) =
        population_laplace_nll_implicit_function_theorem_closure(&model, people, &dense_policy)
            .unwrap();
    let dense = dense.gradient.values;
    let adjoint = population_laplace_nll_implicit_adjoint_gradient(&model, people, &adjoint_policy)
        .unwrap()
        .gradient
        .gradient
        .values;
    let finite_gradient: Vec<f64> =
        central_difference(&theta, GRADIENT_STEP, |at| [vec![objective(at)]])
            .into_iter()
            .map(|[column]| column[0])
            .collect();
    let gradient_error = |analytic: &[f64], from: usize| {
        largest((from..theta.len()).map(|j| analytic[j] - finite_gradient[j]))
    };

    let operator = PopulationLaplaceHessianVectorOperator::new_with_scope(
        &model,
        people,
        &adjoint_policy,
        None,
        HessianVectorScope::JointClosureOrder,
    )
    .unwrap();
    let finite_hessian = central_difference(&theta, HESSIAN_STEP, |at| [dense_gradient(at)]);
    let mut dense_hessian_error = 0.0_f64;
    let mut operator_hessian_error = 0.0_f64;
    let mut hessian_scale = 0.0_f64;
    for (j, [finite]) in finite_hessian.iter().enumerate() {
        let mut axis = vec![0.0; theta.len()];
        axis[j] = 1.0;
        let column = operator.apply(&axis).unwrap();
        for i in 0..theta.len() {
            dense_hessian_error =
                dense_hessian_error.max((information.information.values[i][j] - finite[i]).abs());
            operator_hessian_error = operator_hessian_error.max((column[i] - finite[i]).abs());
            hessian_scale = hessian_scale.max(finite[i].abs());
        }
    }

    // The adaptive Gauss-Hermite objective's gradient against a difference of that objective,
    // and its observed Hessian against a difference of that gradient. A closure or an objective
    // that cannot be evaluated is recorded as its message.
    let approximation = MarginalApproximation::from_nodes(QUADRATURE_NODES).unwrap();
    let quadrature_gradient = |at: &[f64]| -> Result<Vec<f64>, String> {
        Ok(population_agq_nll_gradient_cached(
            &model_at(&model, at),
            people,
            &dense_policy,
            QUADRATURE_NODES,
            None,
        )
        .map_err(|error| error.to_string())?
        .gradient
        .gradient
        .values)
    };
    let quadrature_hessian = (|| -> Result<(f64, f64), String> {
        let analytic = population_agq_nll_observed_hessian_cached(
            &model,
            people,
            &dense_policy,
            QUADRATURE_NODES,
            None,
        )
        .map_err(|error| error.to_string())?
        .hessian
        .ok_or_else(|| "no observed Hessian".to_string())?
        .information
        .values;
        let (mut error, mut scale) = (0.0_f64, 0.0_f64);
        for j in 0..theta.len() {
            let (mut plus, mut minus) = (theta.clone(), theta.clone());
            plus[j] += HESSIAN_STEP;
            minus[j] -= HESSIAN_STEP;
            let (a, b) = (quadrature_gradient(&plus)?, quadrature_gradient(&minus)?);
            for i in 0..theta.len() {
                let finite = (a[i] - b[i]) / (2.0 * HESSIAN_STEP);
                error = error.max((analytic[i][j] - finite).abs());
                scale = scale.max(finite.abs());
            }
        }
        Ok((error, scale))
    })();
    let quadrature = (|| -> Result<(f64, f64), String> {
        let analytic = quadrature_gradient(&theta)?;
        let value = |at: &[f64]| -> Result<f64, String> {
            mantra_engine::agq::evaluate_population_with_approximation(
                &model_at(&model, at),
                people,
                &dense_policy,
                approximation,
                None,
                None,
            )
            .map_err(|error| error.to_string())?
            .objective
            .ok_or_else(|| "a subject failed".to_string())
        };
        let (mut error, mut scale) = (0.0_f64, 0.0_f64);
        for j in 0..theta.len() {
            let (mut plus, mut minus) = (theta.clone(), theta.clone());
            plus[j] += GRADIENT_STEP;
            minus[j] -= GRADIENT_STEP;
            let finite = (value(&plus)? - value(&minus)?) / (2.0 * GRADIENT_STEP);
            error = error.max((analytic[j] - finite).abs());
            scale = scale.max(finite.abs());
        }
        Ok((error, scale))
    })();
    let (quadrature_error, quadrature_scale, quadrature_failure) = match quadrature {
        Ok((error, scale)) => (Some(error), Some(scale), None),
        Err(message) => (None, None, Some(message)),
    };

    json!({
        "pivot": pivot,
        "quadrature_gradient_error": quadrature_error,
        "quadrature_gradient_scale": quadrature_scale,
        "quadrature_failure": quadrature_failure,
        "quadrature_hessian_error": quadrature_hessian.as_ref().ok().map(|(error, _)| *error),
        "quadrature_hessian_scale": quadrature_hessian.as_ref().ok().map(|(_, scale)| *scale),
        "quadrature_hessian_failure": quadrature_hessian.as_ref().err(),
        "omega_smallest_eigenvalue": eigenvalues[0],
        "omega_condition_number": eigenvalues[eigenvalues.len() - 1] / eigenvalues[0],
        "gradient_scale": largest(finite_gradient.iter().copied()),
        "omega_gradient_scale": largest(finite_gradient[omega_from..].iter().copied()),
        "dense_gradient_error": gradient_error(&dense, 0),
        "dense_omega_gradient_error": gradient_error(&dense, omega_from),
        "dense_other_gradient_error": largest((0..omega_from).map(|j| dense[j] - finite_gradient[j])),
        "adjoint_gradient_error": gradient_error(&adjoint, 0),
        "hessian_scale": hessian_scale,
        "dense_hessian_error": dense_hessian_error,
        "operator_hessian_error": operator_hessian_error,
    })
}

/// The largest disagreement between a closure's conditional Hessian and a central difference of
/// its conditional gradient, with the Hessian's largest entry; `None` where a point of the
/// difference cannot be evaluated.
fn conditional_hessian_error(
    theta: &[f64],
    conditional_at: impl Fn(&[f64]) -> Option<(Vec<f64>, Vec<Vec<f64>>)>,
) -> Option<(f64, f64)> {
    let (_, hessian) = conditional_at(theta)?;
    let (mut error, mut scale) = (0.0_f64, 0.0_f64);
    for j in 0..theta.len() {
        let (mut plus, mut minus) = (theta.to_vec(), theta.to_vec());
        plus[j] += HESSIAN_STEP;
        minus[j] -= HESSIAN_STEP;
        let ((a, _), (b, _)) = (conditional_at(&plus)?, conditional_at(&minus)?);
        for i in 0..theta.len() {
            let finite = (a[i] - b[i]) / (2.0 * HESSIAN_STEP);
            error = error.max((hessian[i][j] - finite).abs());
            scale = scale.max(finite.abs());
        }
    }
    Some((error, scale))
}

/// The occasion-aware fixture at an Omega whose factor has the last pivot `pivot` and the last
/// row off the axis.
fn occasion_theta(model: &ExecutableModelPlan, names: &[String], pivot: f64) -> Vec<f64> {
    let mut theta = occasion_theta_coordinates(model).unwrap();
    for (name, value) in [
        ("omega_log_cholesky_2_0", 0.03),
        ("omega_log_cholesky_2_1", 0.01),
        ("omega_log_cholesky_2_2", pivot.ln()),
    ] {
        theta[names.iter().position(|n| n == name).unwrap()] = value;
    }
    theta
}

fn occasion_row(model: &ExecutableModelPlan, people: &SegmentedPopulation, pivot: f64) -> Value {
    let policy = RuntimePolicy {
        eta_tolerance: OCCASION_MODE_TOLERANCE,
        eta_max_iterations: OCCASION_MODE_ITERATIONS,
        ..RuntimePolicy::default()
    };
    let settings = OccasionPopulationSettings {
        treatment: OccasionPopulationTreatment::JointLaplace,
        tolerance: policy.eta_tolerance,
        max_iterations: policy.eta_max_iterations,
        generic_ode_solver: policy.generic_ode_solver,
        population_carry_over_budget: None,
    };
    let closure_settings = OccasionClosureSettings::default();
    // The coordinate names, from a closure at the fixture's own point.
    let names =
        population_occasion_laplace_nll_closure(model, people, &policy, &closure_settings, None)
            .unwrap()
            .gradient
            .gradient
            .parameters;
    let theta = occasion_theta(model, &names, pivot);
    let at = occasion_model_at_theta(model, &theta).unwrap();
    let mut eigenvalues = symmetric_eigenvalues(&at.omega).unwrap();
    eigenvalues.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let evaluation = evaluate_population_occasion_aware(&at, people, &settings).unwrap();
    let (mut converged, mut iterations) = (0usize, 0usize);
    for outcome in &evaluation.subjects {
        if let OccasionSubjectOutcome::Evaluated(subject) = outcome {
            converged += usize::from(subject.converged);
            iterations += subject.iterations;
        }
    }
    let objective_at = |point: &[f64]| -> Option<f64> {
        evaluate_population_occasion_aware(
            &occasion_model_at_theta(model, point).unwrap(),
            people,
            &settings,
        )
        .ok()?
        .objective
    };
    let gradient =
        population_occasion_laplace_nll_closure(&at, people, &policy, &closure_settings, None)
            .ok()
            .map(|closure| closure.gradient.gradient.values);
    let (mut error, mut scale) = (None, None);
    if let Some(gradient) = &gradient {
        let (mut worst, mut largest, mut complete) = (0.0_f64, 0.0_f64, true);
        for c in 0..theta.len() {
            let (mut plus, mut minus) = (theta.clone(), theta.clone());
            plus[c] += GRADIENT_STEP;
            minus[c] -= GRADIENT_STEP;
            match (objective_at(&plus), objective_at(&minus)) {
                (Some(a), Some(b)) => {
                    let finite = (a - b) / (2.0 * GRADIENT_STEP);
                    worst = worst.max((gradient[c] - finite).abs());
                    largest = largest.max(finite.abs());
                }
                _ => complete = false,
            }
        }
        if complete {
            (error, scale) = (Some(worst), Some(largest));
        }
    }
    // The closure's conditional Hessian (the curvature its fitter's model is built from) against
    // a central difference of its conditional gradient.
    let conditional_at = |point: &[f64]| -> Option<(Vec<f64>, Vec<Vec<f64>>)> {
        let closure = population_occasion_laplace_nll_closure(
            &occasion_model_at_theta(model, point).unwrap(),
            people,
            &policy,
            &closure_settings,
            None,
        )
        .ok()?;
        let mut gradient = vec![0.0; point.len()];
        for subject in &closure.subjects {
            for (total, value) in gradient.iter_mut().zip(&subject.conditional_gradient) {
                *total += value;
            }
        }
        Some((gradient, closure.conditional_hessian.information.values))
    };
    let conditional_hessian = conditional_hessian_error(&theta, conditional_at);
    json!({
        "pivot": pivot,
        "omega_smallest_eigenvalue": eigenvalues[0],
        "subjects": evaluation.subjects.len(),
        "converged_subjects": converged,
        "mode_iterations": iterations,
        "objective": evaluation.objective,
        "gradient_error": error,
        "gradient_scale": scale,
        "conditional_hessian_error": conditional_hessian.map(|(error, _)| error),
        "conditional_hessian_scale": conditional_hessian.map(|(_, scale)| scale),
    })
}

/// The group-only fixture with a second subject-level effect, on the volume, so that Omega has a
/// direction off its axes.
fn group_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
    let mut package: Value = serde_json::from_slice(
        &fs::read(root().join("fixtures/one_compartment_iv_bolus_group_only.model.json")).unwrap(),
    )
    .unwrap();
    let model = &mut package["scientific_model"];
    model["random_effects"][0]["effects"] = json!(["ETA_CL", "ETA_V"]);
    model["random_effects"][0]["covariance"] = json!([[0.04, 0.0], [0.0, 0.04]]);
    model["individual_parameters"][1]["expression"] = json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "V"},
        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}},
    ]});
    let plan = load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let people = mantra_data::compile_event_document(
        &mantra_data::load_event_document(
            &fs::read(root().join("fixtures/one_compartment_iv_bolus_group_iov.events.json"))
                .unwrap(),
        )
        .unwrap()
        .document,
    )
    .unwrap();
    (plan, people)
}

/// The group closure at an Omega whose factor has the last row `(0.03, pivot)`: its gradient
/// against a central difference of its own objective.
fn group_row(model: &ExecutableModelPlan, people: &SegmentedPopulation, pivot: f64) -> Value {
    let policy = RuntimePolicy {
        eta_tolerance: OCCASION_MODE_TOLERANCE,
        eta_max_iterations: OCCASION_MODE_ITERATIONS,
        ..RuntimePolicy::default()
    };
    let omega_end = model.fixed_parameter_ids.len()
        + model.residual_parameter_ids().len()
        + model.omega_coordinate_dimension();
    let mut theta = group_theta_coordinates(model).unwrap();
    theta[omega_end - 2] = 0.03;
    theta[omega_end - 1] = pivot.ln();
    let closure_at = |point: &[f64]| {
        population_group_laplace_nll_closure(
            &group_model_at_theta(model, point).unwrap(),
            people,
            &policy,
            GROUP_LOGDET_STEP,
            None,
        )
        .unwrap()
    };
    let closure = closure_at(&theta);
    let (mut error, mut scale) = (0.0_f64, 0.0_f64);
    for c in 0..theta.len() {
        let (mut plus, mut minus) = (theta.clone(), theta.clone());
        plus[c] += GRADIENT_STEP;
        minus[c] -= GRADIENT_STEP;
        let finite =
            (closure_at(&plus).objective - closure_at(&minus).objective) / (2.0 * GRADIENT_STEP);
        error = error.max((closure.gradient[c] - finite).abs());
        scale = scale.max(finite.abs());
    }
    let conditional_hessian = conditional_hessian_error(&theta, |point| {
        let closure = closure_at(point);
        let mut gradient = vec![0.0; point.len()];
        for group in &closure.group_closures {
            for (total, value) in gradient.iter_mut().zip(&group.conditional_gradient) {
                *total += value;
            }
        }
        Some((gradient, closure.hessian))
    });
    json!({
        "pivot": pivot,
        "conditional_hessian_error": conditional_hessian.map(|(error, _)| error),
        "conditional_hessian_scale": conditional_hessian.map(|(_, scale)| scale),
        "groups": closure.group_closures.len(),
        "converged_groups": closure.group_closures.iter().filter(|group| group.converged).count(),
        "mode_iterations": closure.group_closures.iter().map(|group| group.iterations).sum::<usize>(),
        "objective": closure.objective,
        "gradient_error": error,
        "gradient_scale": scale,
    })
}

/// The two-class mixture by an optimizer, from clearances `FIT_START_OFFSET` either side of the
/// classes' midpoint. `latent_coordinates` is the state `JointSimultaneous` carries the random
/// effects in (issue #282); the default for any other optimizer.
fn mixture_fit(optimizer: OptimizerKind, latent_coordinates: LatentCoordinates) -> Value {
    let midpoint = 0.5 * (support::CL_SLOW + support::CL_FAST);
    let model = support::two_class_mixture_model(
        midpoint - FIT_START_OFFSET,
        midpoint + FIT_START_OFFSET,
        json!({"kind": "fixed", "values": [0.5, 0.5]}),
    );
    let result = fit_with_optimizer(
        optimizer,
        &model,
        &support::balanced_truth_population(),
        &RuntimePolicy::default(),
        &FitConfig {
            max_iterations: FIT_ITERATIONS,
            latent_coordinates,
            ..FitConfig::default()
        },
    )
    .expect("the fit runs");
    json!({
        "objective": result.objective,
        "converged": result.converged,
        "iterations": result.iterations.len(),
        "cl_slow": support::fixed_value(&result, "CL_SLOW"),
        "cl_fast": support::fixed_value(&result, "CL_FAST"),
        "final_gradient_norm": result.iterations.last().map(|i| i.gradient_norm),
    })
}

/// The explore fixture with the first eta's prior standard deviation set to `standard_deviation`:
/// one evaluation of the population objective.
fn loose_prior_row(
    base: &ExecutableModelPlan,
    people: &SegmentedPopulation,
    standard_deviation: f64,
) -> Value {
    let mut omega = base.omega.clone();
    omega[0][0] = standard_deviation * standard_deviation;
    let model = base.with_omega(&omega).unwrap();
    match evaluate_population(&model, people, &RuntimePolicy::default()) {
        Ok(evaluation) => json!({
            "standard_deviation": standard_deviation,
            "subjects": evaluation.subjects.len(),
            "converged_subjects": evaluation.subjects.iter().filter(|s| s.converged).count(),
            "mode_iterations": evaluation.subjects.iter().map(|s| s.iterations).sum::<usize>(),
            "most_mode_iterations": evaluation.subjects.iter().map(|s| s.iterations).max(),
            "objective": evaluation.objective,
            "failure": Value::Null,
        }),
        Err(error) => json!({
            "standard_deviation": standard_deviation,
            "subjects": people.subjects.len(),
            "converged_subjects": Value::Null,
            "mode_iterations": Value::Null,
            "most_mode_iterations": Value::Null,
            "objective": Value::Null,
            "failure": error.to_string(),
        }),
    }
}

/// The parent-metabolite fit by the default optimizer, with the engine's counters of what its
/// conditional-mode searches did.
fn resolution_fit() -> Value {
    let model = load_model_package(
        &fs::read(root().join(
            "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint_initial.model.json",
        ))
        .unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap();
    let people = mantra_data::compile_event_document(
        &mantra_data::load_event_document(
            &fs::read(root().join(
                "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json",
            ))
            .unwrap(),
        )
        .unwrap()
        .document,
    )
    .unwrap();
    mantra_engine::telemetry::reset();
    mantra_engine::telemetry::enable();
    let result = support::fit(&model, &people, OptimizerKind::Rtr, FIT_ITERATIONS);
    let searches = mantra_engine::telemetry::snapshot();
    let execution = mantra_engine::telemetry::execution_snapshot();
    mantra_engine::telemetry::disable();
    mantra_engine::telemetry::reset();
    json!({
        "fixture": "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint_initial.model.json",
        "subjects": people.subjects.len(),
        "iterations_allowed": FIT_ITERATIONS,
        "objective": result.objective,
        "converged": result.converged,
        "iterations": result.iterations.len(),
        "subject_evaluations": searches.subject_evaluations,
        "subject_evaluations_unconverged": searches.subject_evaluations_unconverged,
        "conditional_mode_iterations": searches.conditional_mode_iterations,
        "line_searches": execution.line_searches,
        "line_search_exhausted": execution.line_search_exhausted,
        "line_search_trials": execution.line_search_trials,
    })
}

/// A row, or the reason there is none: every step of a row that cannot be taken panics (a
/// covariance the plan refuses, an evaluation that fails), and the row is then that message.
fn row_or_failure(pivot: f64, row: impl FnOnce() -> Value) -> Value {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(row)) {
        Ok(row) => row,
        Err(payload) => {
            let message = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|text| text.to_string()))
                .unwrap_or_else(|| "not evaluable".to_string());
            json!({ "pivot": pivot, "failure": message })
        }
    }
}

fn main() {
    let out = std::env::args().nth(1).map_or_else(
        || root().join("validation/omega_conditioning/reports/conditioning.json"),
        PathBuf::from,
    );
    let last_decade: i32 = std::env::args().nth(2).map_or(12, |text| {
        text.parse().expect("the last decade of the pivot sweeps")
    });
    let base = load_model_package(
        &fs::read(root().join("validation/basic/fixtures/simple_initial.model.json")).unwrap(),
    )
    .unwrap()
    .package
    .scientific_model
    .compile()
    .unwrap();
    let loaded = mantra_data::load_event_document(
        &fs::read(root().join("validation/basic/fixtures/simple_population.events.json")).unwrap(),
    )
    .unwrap();
    let people = mantra_data::compile_event_document(&loaded.document).unwrap();

    let rows: Vec<Value> = (1..=last_decade)
        .map(|exponent| {
            let pivot = 10f64.powi(-exponent);
            row_or_failure(pivot, || row(&base, &people, pivot))
        })
        .collect();

    let occasion_model = load_model_package(
        &fs::read(root().join("fixtures/one_compartment_oral_iov_formulation.model.json")).unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap();
    let occasion_people = mantra_data::compile_event_document(
        &mantra_data::load_event_document(
            &fs::read(root().join("fixtures/one_compartment_oral_iov.events.json")).unwrap(),
        )
        .unwrap()
        .document,
    )
    .unwrap();
    let occasion_rows: Vec<Value> = (1..=last_decade)
        .map(|exponent| {
            let pivot = 10f64.powi(-exponent);
            row_or_failure(pivot, || {
                occasion_row(&occasion_model, &occasion_people, pivot)
            })
        })
        .collect();

    let (group_model, group_people) = group_fixture();
    let group_rows: Vec<Value> = (1..=last_decade)
        .map(|exponent| {
            let pivot = 10f64.powi(-exponent);
            row_or_failure(pivot, || group_row(&group_model, &group_people, pivot))
        })
        .collect();

    let loose_model = load_model_package(
        &fs::read(root().join("validation/explore/fixtures/simple.model.json")).unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap();
    let loose_people = mantra_data::compile_event_document(
        &mantra_data::load_event_document(
            &fs::read(root().join("validation/explore/fixtures/simple.events.json")).unwrap(),
        )
        .unwrap()
        .document,
    )
    .unwrap();
    let loose_rows: Vec<Value> = [0, 2, 4, 6, 8, 10, 12]
        .into_iter()
        .map(|exponent| loose_prior_row(&loose_model, &loose_people, 10f64.powi(exponent)))
        .collect();

    let report = json!({
        "issue": 280,
        "fixture": "validation/basic/fixtures/simple_initial.model.json with Omega declared by its factor, last pivot varied",
        "subjects": people.subjects.len(),
        "gradient_step": GRADIENT_STEP,
        "hessian_step": HESSIAN_STEP,
        "quadrature_nodes": QUADRATURE_NODES,
        "rows": rows,
        "occasion": {
            "fixture": "fixtures/one_compartment_oral_iov_formulation.model.json with Omega's factor given the last row (0.03, 0.01, pivot)",
            "mode_tolerance": OCCASION_MODE_TOLERANCE,
            "mode_iterations": OCCASION_MODE_ITERATIONS,
            "rows": occasion_rows,
        },
        "group": {
            "fixture": "fixtures/one_compartment_iv_bolus_group_only.model.json with a second subject-level effect on V and Omega's factor given the last row (0.03, pivot)",
            "mode_tolerance": OCCASION_MODE_TOLERANCE,
            "logdet_step": GROUP_LOGDET_STEP,
            "rows": group_rows,
        },
        "mixture_fit": {
            "fixture": "validation/population_mixture/fixtures/two_class_recovery.model.json, fixed weights, balanced truth population",
            "iterations": FIT_ITERATIONS,
            "start_offset": FIT_START_OFFSET,
            "joint_simultaneous": mixture_fit(OptimizerKind::JointSimultaneous, LatentCoordinates::Centered),
            "joint_simultaneous_non_centered": mixture_fit(OptimizerKind::JointSimultaneous, LatentCoordinates::NonCentered),
            "rtr": mixture_fit(OptimizerKind::Rtr, LatentCoordinates::Centered),
        },
        "resolution_fit": resolution_fit(),
        "loose_prior": {
            "fixture": "validation/explore/fixtures/simple.model.json with the first eta's prior standard deviation varied",
            "rows": loose_rows,
        },
    });
    fs::create_dir_all(out.parent().unwrap()).unwrap();
    fs::write(&out, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {}", out.display());
    for row in report["rows"].as_array().unwrap() {
        if let Some(failure) = row["failure"].as_str() {
            println!("  pivot {:.0e}: {failure}", row["pivot"].as_f64().unwrap());
            continue;
        }
        println!(
            "  pivot {:.0e}: gradient error dense {:.1e} adjoint {:.1e} (scale {:.1e}); \
             Hessian error dense {:.1e} operator {:.1e} (scale {:.1e})",
            row["pivot"].as_f64().unwrap(),
            row["dense_gradient_error"].as_f64().unwrap(),
            row["adjoint_gradient_error"].as_f64().unwrap(),
            row["gradient_scale"].as_f64().unwrap(),
            row["dense_hessian_error"].as_f64().unwrap(),
            row["operator_hessian_error"].as_f64().unwrap(),
            row["hessian_scale"].as_f64().unwrap(),
        );
    }
}
