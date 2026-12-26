//! The observed `LaplaceContinuous` Hessian by the contracted adjoint (issue #455): held to the
//! dense closure and to the matrix-free action on the same stepper, and to differences of a
//! gradient whose modes are solved again from the prior mean.

use mantra_data::SegmentedPopulation;
use mantra_information::contracted_curvature::PopulationContractedCurvature;
use mantra_information::{
    population_laplace_nll_implicit_adjoint_gradient_contracted,
    population_laplace_nll_implicit_function_theorem_closure, HessianVectorScope,
    MatrixFreeOperator, PopulationLaplaceHessianVectorOperator,
};
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverMethod, RuntimePolicy};
use serde_json::{json, Value};

#[path = "support/contracted_cases.rs"]
mod cases;
use cases::*;

fn largest(rows: &[Vec<f64>]) -> f64 {
    rows.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()))
}

fn gap(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut worst = 0.0_f64;
    for (a, b) in a.iter().zip(b) {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            worst = worst.max((a - b).abs());
        }
    }
    worst / largest(b)
}

/// A direction over every coordinate, no two entries alike.
fn mixed_direction(dimension: usize, offset: f64) -> Vec<f64> {
    (0..dimension)
        .map(|i| mantra_types::math::sin(offset + 1.7 * i as f64))
        .collect()
}

type Case = (&'static str, ExecutableModelPlan, SegmentedPopulation);

/// A network in the right-hand side; saturable elimination with two endpoints and a correlated
/// Omega; that one with a parameter and a residual scale held; and with a correlation of 0.99999.
fn all_cases() -> Vec<Case> {
    let (neural_model, neural_events) = neural();
    let (model, events) = saturable();
    let mut narrow = model.clone();
    narrow["scientific_model"]["random_effects"][0]["covariance"] =
        json!([[0.09, 0.0599994], [0.0599994, 0.04]]);
    let (plan, saturable_population) = setting(&model, &events);
    let request: HeldParameterRequest = serde_json::from_value(json!({
        "schema_version": "mantra.held-parameter-request/v1alpha1",
        "held": [{"kind": "parameter", "id": "KM"}, {"kind": "parameter", "id": "SIGMA_P"}],
    }))
    .unwrap();
    let held = resolve_held_parameters(&plan.model, &request).unwrap();
    let held = plan.with_held_parameters(&held).unwrap();
    let (neural_plan, neural_population) = setting(&neural_model, &neural_events);
    let (narrow_plan, narrow_population) = setting(&narrow, &events);
    let mut all = vec![
        ("neural", neural_plan, neural_population),
        ("saturable", plan, saturable_population.clone()),
        ("held", held, saturable_population),
        ("nearly singular Omega", narrow_plan, narrow_population),
    ];
    all.extend(declared_states().into_iter().map(|(label, model, events)| {
        let (plan, population) = setting(&model, &events);
        (label, plan, population)
    }));
    all
}

fn setting(model: &Value, events: &Value) -> (ExecutableModelPlan, SegmentedPopulation) {
    let population = population(events);
    (compile(model, &population), population)
}

#[test]
fn the_matrix_is_the_dense_closure_s_and_symmetric() {
    for (label, plan, population) in all_cases() {
        for method in EXPLICIT {
            // The dense closure has no fourth-order `vern7_jet` pass of a declared amount.
            if plan.declares_state_values() && method == GenericOdeSolverMethod::Vern7Jet {
                continue;
            }
            // The dense closure takes its second derivatives with the second-order method, whose
            // steps are otherwise others.
            let mut policy = policy(method);
            policy.generic_ode_solver.second_order = method;
            let (_, dense) = population_laplace_nll_implicit_function_theorem_closure(
                &plan,
                &population,
                &policy,
            )
            .unwrap();
            let dense = dense.information.values;
            let curvature =
                PopulationContractedCurvature::new(&plan, &population, &policy, None).unwrap();
            let (matrix, asymmetry) = curvature.matrix().unwrap();
            let apart = gap(&matrix, &dense);
            let asymmetry = asymmetry / largest(&matrix);
            println!(
                "{label} {method:?}: {apart:e} from the dense closure, asymmetry {asymmetry:e}"
            );
            assert!(apart < 1e-11, "{label}, {method:?}: {apart:e}");
            // The row of a parameter only a declared amount reads, which would be zero with that
            // amount's derivative dropped.
            for (id, row) in plan.fixed_parameter_ids.iter().zip(&matrix) {
                if ["BASE", "WASH", "CONC0"].contains(&id.0.as_str()) {
                    let row = row.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                    assert!(row > 1e-3 * largest(&matrix), "{label}: {} {row:e}", id.0);
                }
            }
            assert!(asymmetry < 1e-12, "{label}, {method:?}: {asymmetry:e}");
        }
    }
}

#[test]
fn the_action_is_the_matrix_free_operator_s() {
    for (label, plan, population) in all_cases() {
        if label == "held" {
            // Its coordinates are every residual parameter, held or not.
            continue;
        }
        let policy = policy(GenericOdeSolverMethod::Tsit45Jet);
        let operator = PopulationLaplaceHessianVectorOperator::new_with_scope(
            &plan,
            &population,
            &policy,
            None,
            HessianVectorScope::JointClosureOrder,
        )
        .unwrap();
        let curvature =
            PopulationContractedCurvature::new(&plan, &population, &policy, None).unwrap();
        for offset in [0.3, 2.9] {
            let direction = mixed_direction(curvature.dimension(), offset);
            let want = operator.apply(&direction).unwrap();
            let got = curvature.apply(&direction).unwrap();
            let apart = gap(&[got], &[want]);
            assert!(apart < 1e-11, "{label}: {apart:e}");
        }
    }
}

/// The gradient at the plan moved by `by` along `direction`, its modes from the prior mean.
fn moved_gradient(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    direction: &[f64],
    by: f64,
) -> Vec<f64> {
    let fixed = plan.fixed_log_coordinates();
    let residual = plan.residual_log_coordinates();
    let mut lower = plan.omega_lower().unwrap().to_vec();
    for (k, (a, b)) in plan.omega_free_coordinate_entries().into_iter().enumerate() {
        let by = by * direction[fixed.len() + residual.len() + k];
        // A diagonal entry's coordinate is its logarithm.
        lower[a][b] = if a == b {
            lower[a][b] * mantra_types::math::exp(by)
        } else {
            lower[a][b] + by
        };
    }
    let step = |at: &[f64], from: usize| -> Vec<f64> {
        at.iter()
            .enumerate()
            .map(|(i, x)| x + by * direction[from + i])
            .collect()
    };
    let moved = plan
        .with_fixed_log_coordinates(&step(&fixed, 0))
        .unwrap()
        .with_residual_log_coordinates(&step(&residual, fixed.len()))
        .unwrap()
        .with_omega_factor(&lower)
        .unwrap();
    population_laplace_nll_implicit_adjoint_gradient_contracted(&moved, population, policy, None)
        .unwrap()
        .gradient
        .gradient
        .gradient
        .values
}

/// Differences of the gradient, with every mode searched again; and a Hessian whose
/// log-determinant weight is held misses them, so the check sees that weight.
#[test]
fn it_is_the_derivative_of_the_gradient_and_needs_the_weight_s_tangent() {
    for (label, plan, population) in all_cases() {
        if !["neural", "saturable", "a state assignment"].contains(&label) {
            continue;
        }
        let mut policy = policy(GenericOdeSolverMethod::Vern7Jet);
        // The differences move the accepted steps, so the solver's error is in them.
        policy.generic_ode_solver.tolerances.rtol = 1e-12;
        policy.generic_ode_solver.tolerances.atol = 1e-13;
        policy.eta_tolerance = 1e-11;
        let curvature =
            PopulationContractedCurvature::new(&plan, &population, &policy, None).unwrap();
        let direction = mixed_direction(curvature.dimension(), 0.8);
        let central = |h: f64| -> Vec<f64> {
            let up = moved_gradient(&plan, &population, &policy, &direction, h);
            let down = moved_gradient(&plan, &population, &policy, &direction, -h);
            up.iter()
                .zip(&down)
                .map(|(u, d)| (u - d) / (2.0 * h))
                .collect()
        };
        let (near, far) = (central(5e-4), central(1e-3));
        let want: Vec<f64> = near
            .iter()
            .zip(&far)
            .map(|(n, f)| (4.0 * n - f) / 3.0)
            .collect();
        let exact = gap(
            &[curvature.apply(&direction).unwrap()],
            std::slice::from_ref(&want),
        );
        let held = gap(
            &[curvature.with_held_weight().apply(&direction).unwrap()],
            &[want],
        );
        println!("{label}: {exact:e} from the differences, {held:e} with the weight held");
        assert!(exact < 1e-6, "{label}: {exact:e}");
        assert!(held > 1e3 * exact && held > 1e-4, "{label}: {held:e}");
    }
}

/// The same bytes at 1, 2 and 8 threads, and a block's column is the action's to rounding.
#[test]
fn it_does_not_depend_on_the_threads() {
    let (model, events) = saturable();
    let (plan, population) = setting(&model, &events);
    let at = |threads: usize| {
        let mut policy = policy(GenericOdeSolverMethod::Tsit45Jet);
        policy.num_threads = Some(threads);
        let curvature =
            PopulationContractedCurvature::new(&plan, &population, &policy, None).unwrap();
        let (matrix, _) = curvature.matrix().unwrap();
        let mut unit = vec![0.0; curvature.dimension()];
        unit[2] = 1.0;
        let action = curvature.apply(&unit).unwrap();
        assert!(
            gap(
                std::slice::from_ref(&action),
                &curvature.columns(&[2]).unwrap()
            ) < 1e-12
        );
        let bits: Vec<u64> = matrix
            .iter()
            .flatten()
            .chain(&action)
            .map(|x| x.to_bits())
            .collect();
        bits
    };
    let one = at(1);
    assert_eq!(one, at(2));
    assert_eq!(one, at(8));
}

/// A subject whose latent Hessian or solve fails is captured, named, and in neither sum; without
/// capture it ends the call. The rest is bitwise the same at every thread count.
#[test]
fn a_failed_subject_is_named_and_in_neither_the_gradient_nor_the_hessian() {
    let (model, mut events) = saturable();
    // One subject's observation no double can score.
    for record in events["records"].as_array_mut().unwrap() {
        if record["subject"] == "s1" && record["kind"] == "observation" {
            record["value"] = json!(1e200);
        }
    }
    let (plan, population) = setting(&model, &events);
    let mut policy = policy(GenericOdeSolverMethod::Tsit45Jet);
    assert!(PopulationContractedCurvature::new(&plan, &population, &policy, None).is_err());
    policy.capture_subject_failures = true;
    let mut bits = Vec::new();
    for threads in [1, 2, 8] {
        policy.num_threads = Some(threads);
        let curvature =
            PopulationContractedCurvature::new(&plan, &population, &policy, None).unwrap();
        let gradient = curvature.gradient();
        assert_eq!(gradient.total_subjects, 3);
        assert_eq!(gradient.evaluated_subjects, 2);
        assert_eq!(gradient.failed_subjects[0].0, "s1");
        let (matrix, _) = curvature.matrix().unwrap();
        bits.push(
            matrix
                .iter()
                .flatten()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
        );
    }
    assert!(bits.windows(2).all(|pair| pair[0] == pair[1]));
    let without: Vec<Value> = events["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|record| record["subject"] != "s1")
        .cloned()
        .collect();
    events["records"] = json!(without);
    let (_, rest) = setting(&model, &events);
    let alone = PopulationContractedCurvature::new(&plan, &rest, &policy, None).unwrap();
    let (matrix, _) = alone.matrix().unwrap();
    let alone: Vec<u64> = matrix.iter().flatten().map(|x| x.to_bits()).collect();
    assert_eq!(bits[0], alone);
}

#[test]
fn a_plan_or_a_direction_it_does_not_cover_is_refused_by_name() {
    let (model, events) = saturable();
    let (plan, population) = setting(&model, &events);
    let policy = policy(GenericOdeSolverMethod::Rodas4Jet);
    let error = PopulationContractedCurvature::new(&plan, &population, &policy, None)
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("tsit45_jet"), "{error}");
    let explicit = cases::policy(GenericOdeSolverMethod::Tsit45Jet);
    let curvature =
        PopulationContractedCurvature::new(&plan, &population, &explicit, None).unwrap();
    assert!(curvature
        .apply(&[1.0])
        .unwrap_err()
        .to_string()
        .contains("expected"));
    assert!(curvature
        .columns(&[999])
        .unwrap_err()
        .to_string()
        .contains("column 999"));
}
