//! Issue #252 follow-up: the optional grid factor (`GridFactor::InverseTransposeCholesky`, FeRx's
//! `L_H^-T`) beside the default (the lower Cholesky factor of `H^-1`).
//!
//! A tensor Gauss-Hermite grid is not rotation-invariant, so the two factors of the same `H^-1` are
//! two different finite-`n` objectives. Each is held to the gates the default is:
//!
//! - its value matches the independent reference (own Hermite rule, own mode, own Hessian, own
//!   `inverse(L_H)^T`) and is *not* the other factor's reference, so the oracle can tell them apart;
//! - its exact gradient and Hessian are those of its own objective (central finite differences of
//!   the value and of the gradient), through the factor's own differentials;
//! - the gradient-only path (first-order node blocks) equals the Hessian path's gradient;
//! - one node is the Laplace objective whatever the factor, and the factor travels with the request
//!   into the declaration and the information kind.
//!
//! The default's own behaviour is unchanged by the abstraction (`default_invariance.json`, the
//! existing AGQ tests); this file adds only what the second factor needs.

#![allow(clippy::needless_range_loop)]

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::{conditional_nll, evaluate_population_with_approximation};
use mantra_information::{
    population_agq_nll_gradient_cached, population_agq_nll_observed_hessian_cached, InformationKind,
};
use mantra_manifolds::CovarianceChart;
use mantra_manifolds::SpdPoint;
use mantra_model::{
    load_model_package, AgqSpec, ExecutableModelPlan, GenericOdeSolverPolicy, GenericOdeTolerances,
    GridFactor, MarginalApproximation, RuntimePolicy,
};
use mantra_reference::agq::{reference_agq_nll, Variant};

const OTHER: GridFactor = GridFactor::InverseTransposeCholesky;

/// Tight solver tolerances: a `generic_ode` model's first- and second-order solves take different
/// steps, and finite differences amplify the solver's error, so the comparisons run well below the
/// default tolerance (documented in `validation/agq/README.md`).
fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        generic_ode_solver: GenericOdeSolverPolicy {
            tolerances: GenericOdeTolerances {
                rtol: 1e-11,
                atol: 1e-13,
                ..GenericOdeTolerances::default()
            },
            ..GenericOdeSolverPolicy::default()
        },
        ..RuntimePolicy::default()
    }
}

fn load(model: &str, events: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
    let root = format!("{}/../../fixtures", env!("CARGO_MANIFEST_DIR"));
    let plan = load_model_package(&std::fs::read(format!("{root}/{model}.model.json")).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events =
        load_event_document(&std::fs::read(format!("{root}/{events}.events.json")).unwrap())
            .unwrap();
    (plan, compile_event_document(&events.document).unwrap())
}

/// The cases with a random-effect dimension above one (for `q = 1` the two factors are the same
/// scalar): a three-effect model, a correlated two-effect one and a masked `iov_lumped` vector.
fn cases() -> Vec<(&'static str, ExecutableModelPlan, SegmentedPopulation)> {
    let mut out = Vec::new();
    for (label, model, events) in [
        (
            "three random effects",
            "one_compartment_oral",
            "one_compartment_oral",
        ),
        (
            "two correlated random effects",
            "two_compartment_iv_bolus_correlated_etas",
            "two_compartment_iv_bolus",
        ),
        (
            "iov_lumped",
            "one_compartment_oral_iov_lumped",
            "one_compartment_oral_iov_lumped",
        ),
    ] {
        let (plan, population) = load(model, events);
        assert!(plan.eta_dimension() >= 2, "{label}");
        out.push((label, plan, population));
    }
    out
}

fn plan_at(base: &ExecutableModelPlan, theta: &[f64]) -> ExecutableModelPlan {
    let p = base.fixed_parameter_ids.len();
    let r = base.residual_parameter_ids().len();
    let q = base.omega_free_dimension();
    let (fixed, rest) = theta.split_at(p);
    let (residual, omega) = rest.split_at(r);
    let plan = base
        .with_fixed_log_coordinates(fixed)
        .unwrap()
        .with_residual_log_coordinates(residual)
        .unwrap();
    let free = SpdPoint::from_coordinates(q, omega)
        .unwrap()
        .matrix()
        .clone();
    plan.with_omega(&base.expand_omega_like(&free)).unwrap()
}

fn theta_of(base: &ExecutableModelPlan) -> Vec<f64> {
    let mut theta = base.fixed_log_coordinates();
    theta.extend(base.residual_log_coordinates());
    theta.extend(
        base.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    theta
}

fn objective(plan: &ExecutableModelPlan, population: &SegmentedPopulation, spec: AgqSpec) -> f64 {
    evaluate_population_with_approximation(
        plan,
        population,
        &policy(),
        MarginalApproximation::from_spec(spec).unwrap(),
        None,
        None,
    )
    .unwrap()
    .objective
    .unwrap()
}

fn gradient(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    spec: AgqSpec,
) -> Vec<f64> {
    population_agq_nll_gradient_cached(plan, population, &policy(), spec, None)
        .unwrap()
        .gradient
        .gradient
        .values
}

fn reference_total(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    nodes: usize,
    variant: Variant,
) -> f64 {
    population
        .subjects
        .iter()
        .map(|subject| {
            let q = |eta: &[f64]| -> f64 {
                conditional_nll(plan, subject, eta, policy().generic_ode_solver)
                    .unwrap_or(f64::INFINITY)
            };
            reference_agq_nll(&q, &vec![0.0; plan.eta_dimension()], nodes, variant)
                .expect("reference mode search converges")
                .nll
        })
        .sum()
}

#[test]
fn the_other_factor_matches_its_own_reference_and_the_oracle_can_tell_the_two_apart() {
    for (label, plan, population) in cases() {
        for nodes in [3usize, 5] {
            let default = objective(
                &plan,
                &population,
                AgqSpec::new(nodes, GridFactor::default()),
            );
            let other = objective(&plan, &population, AgqSpec::new(nodes, OTHER));
            let reference_default = reference_total(&plan, &population, nodes, Variant::Correct);
            let reference_other =
                reference_total(&plan, &population, nodes, Variant::InverseTransposeCholesky);
            let scale = default.abs().max(1.0);
            assert!(
                (default - reference_default).abs() <= 1e-6 * scale,
                "{label} n={nodes}: default {default} vs its reference {reference_default}"
            );
            assert!(
                (other - reference_other).abs() <= 1e-6 * scale,
                "{label} n={nodes}: other factor {other} vs its reference {reference_other}"
            );
            // The two factors are different objectives at a finite n, and each reference is far
            // from the other factor's value: a swapped orientation fails here.
            assert!(
                (default - other).abs() > 1e-6,
                "{label} n={nodes}: the two factors must differ ({default} vs {other})"
            );
            assert!(
                (other - reference_default).abs() > 1e-6
                    && (default - reference_other).abs() > 1e-6,
                "{label} n={nodes}: each factor must be far from the other's reference"
            );
        }
    }
}

#[test]
fn one_node_is_the_laplace_objective_whatever_the_factor() {
    for (label, plan, population) in cases() {
        let laplace = evaluate_population_with_approximation(
            &plan,
            &population,
            &policy(),
            MarginalApproximation::LaplaceContinuous,
            None,
            None,
        )
        .unwrap();
        let one = MarginalApproximation::from_spec(AgqSpec::new(1, OTHER)).unwrap();
        assert_eq!(one, MarginalApproximation::LaplaceContinuous, "{label}");
        let evaluation =
            evaluate_population_with_approximation(&plan, &population, &policy(), one, None, None)
                .unwrap();
        assert_eq!(
            evaluation.objective.unwrap().to_bits(),
            laplace.objective.unwrap().to_bits(),
            "{label}"
        );
        // The one-node closure is the same function whatever the factor too.
        let a = gradient(&plan, &population, AgqSpec::new(1, GridFactor::default()));
        let b = gradient(&plan, &population, AgqSpec::new(1, OTHER));
        for (x, y) in a.iter().zip(&b) {
            assert!(
                (x - y).abs() <= 1e-10 * y.abs().max(1.0),
                "{label}: {x} vs {y}"
            );
        }
    }
}

#[test]
fn the_other_factors_gradient_is_the_gradient_of_its_own_objective() {
    for (label, plan, population) in cases() {
        let theta = theta_of(&plan);
        for nodes in [3usize, 5] {
            let spec = AgqSpec::new(nodes, OTHER);
            let analytic = gradient(&plan, &population, spec);
            assert_eq!(analytic.len(), theta.len(), "{label}");
            let h = 1e-5;
            for i in 0..theta.len() {
                let (mut plus, mut minus) = (theta.clone(), theta.clone());
                plus[i] += h;
                minus[i] -= h;
                let fd = (objective(&plan_at(&plan, &plus), &population, spec)
                    - objective(&plan_at(&plan, &minus), &population, spec))
                    / (2.0 * h);
                assert!(
                    (analytic[i] - fd).abs() <= 5e-5 * fd.abs().max(1.0),
                    "{label} n={nodes}: d/dtheta[{i}] analytic {} vs finite difference {fd}",
                    analytic[i]
                );
            }
            // The default's gradient is a different vector at the same point: a gradient that
            // ignored the factor (differentiating the other objective) fails the check above.
            let default = gradient(
                &plan,
                &population,
                AgqSpec::new(nodes, GridFactor::default()),
            );
            assert!(
                analytic
                    .iter()
                    .zip(&default)
                    .any(|(a, d)| (a - d).abs() > 1e-6 * d.abs().max(1.0)),
                "{label} n={nodes}: the two factors' gradients must differ"
            );
        }
    }
}

#[test]
fn the_other_factors_hessian_is_the_jacobian_of_its_gradient() {
    for (label, plan, population) in cases().into_iter().take(2) {
        let nodes = 3;
        let spec = AgqSpec::new(nodes, OTHER);
        let analytic =
            population_agq_nll_observed_hessian_cached(&plan, &population, &policy(), spec, None)
                .unwrap()
                .hessian
                .unwrap()
                .information
                .values;
        let theta = theta_of(&plan);
        let h = 1e-4;
        for j in 0..theta.len() {
            let (mut plus, mut minus) = (theta.clone(), theta.clone());
            plus[j] += h;
            minus[j] -= h;
            let gp = gradient(&plan_at(&plan, &plus), &population, spec);
            let gm = gradient(&plan_at(&plan, &minus), &population, spec);
            for i in 0..theta.len() {
                let fd = (gp[i] - gm[i]) / (2.0 * h);
                let scale = fd.abs().max(1.0);
                assert!(
                    (analytic[i][j] - fd).abs() <= 5e-4 * scale,
                    "{label}: hessian[{i}][{j}] analytic {} vs finite difference {fd}",
                    analytic[i][j]
                );
            }
        }
    }
}

#[test]
fn the_gradient_only_path_equals_the_hessian_paths_gradient_for_the_other_factor() {
    for (label, plan, population) in cases() {
        let spec = AgqSpec::new(5, OTHER);
        let first = gradient(&plan, &population, spec);
        let second =
            population_agq_nll_observed_hessian_cached(&plan, &population, &policy(), spec, None)
                .unwrap()
                .gradient
                .gradient
                .values;
        for (i, (a, b)) in first.iter().zip(&second).enumerate() {
            assert!(
                (a - b).abs() <= 1e-9 * b.abs().max(1.0),
                "{label}: gradient[{i}] first-order {a} vs second-order {b}"
            );
        }
    }
}

#[test]
fn the_factor_travels_with_the_request_into_the_declaration_and_the_information_kind() {
    let (plan, population) = {
        let mut cases = cases();
        let (_, plan, population) = cases.remove(0);
        (plan, population)
    };
    let default = evaluate_population_with_approximation(
        &plan,
        &population,
        &policy(),
        MarginalApproximation::from_nodes(3).unwrap(),
        None,
        None,
    )
    .unwrap();
    let other = evaluate_population_with_approximation(
        &plan,
        &population,
        &policy(),
        MarginalApproximation::from_spec(AgqSpec::new(3, OTHER)).unwrap(),
        None,
        None,
    )
    .unwrap();
    let default_declaration = default.marginal_approximation.unwrap();
    let other_declaration = other.marginal_approximation.unwrap();
    assert_eq!(default_declaration.grid_factor, GridFactor::default());
    assert_eq!(other_declaration.grid_factor, OTHER);
    assert!(
        other_declaration.scale.contains("L_H^-T"),
        "{}",
        other_declaration.scale
    );
    assert!(default_declaration
        .scale
        .contains("lower Cholesky factor of H^-1"));
    assert_ne!(default.objective, other.objective);
    // The default's declaration omits the factor on the wire, so every report written before the
    // option existed is unchanged.
    assert!(serde_json::to_value(&default_declaration)
        .unwrap()
        .get("grid_factor")
        .is_none());
    assert_eq!(
        serde_json::to_value(&other_declaration).unwrap()["grid_factor"],
        "inverse_transpose_cholesky"
    );

    let hessian = population_agq_nll_observed_hessian_cached(
        &plan,
        &population,
        &policy(),
        AgqSpec::new(3, OTHER),
        None,
    )
    .unwrap();
    match hessian.hessian.unwrap().information.kind {
        InformationKind::PopulationAgqNllObservedHessian { grid_factor, .. } => {
            assert_eq!(grid_factor, OTHER)
        }
        kind => panic!("unexpected kind {kind:?}"),
    }
    assert_eq!(hessian.declaration.grid_factor, OTHER);
}
