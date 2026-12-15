//! The prior-floored grid anchor of the adaptive Gauss-Hermite objective (`GridAnchor::PriorFloored`,
//! `docs/agq.md`, "The grid anchor").
//!
//! The fixture is the bivariate FEV1 and PRO hidden-chain model frozen from the
//! `hmm-fev1-pro-bivariate` example, at the point a three-node fit of it stalled on: there subject
//! s17's conditional mode is near a fold, its prior-whitened conditional Hessian has an eigenvalue
//! near 0.02, and the Hessian-scaled grid put its term 2.5 nats below the integral and pulled the
//! fit towards the fold. Evidence:
//!
//! - every subject whose whitened Hessian has no eigenvalue below one has the default term, bit for
//!   bit; s17's is raised by nearly two nats, and s15's, whose eigenvalue along the collapsed
//!   variance is one less 6e-11, by a rounding error;
//! - the closure's value is the engine's, and its gradient and Hessian match finite differences of
//!   the engine's floored objective (through the floor's eigenvector rotation, which a closure that
//!   differentiated only the floored eigenvalues would miss);
//! - the default objective has a near-cusp at this point (its one-sided differences differ by
//!   thousands) and the floored one does not;
//! - at three nodes the floored term is far closer to the subject's integral than the default one,
//!   the integral read where the floored rule has converged (31 nodes per dimension). The default
//!   rule is still 1.6 nats off at 21 nodes: its grid is seven prior SDs wide.

#![allow(clippy::needless_range_loop)]

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::evaluate_population_with_approximation;
use mantra_information::{
    population_agq_nll_gradient_cached, population_agq_nll_observed_hessian_cached,
};
use mantra_model::{
    load_model_package, AgqSpec, ExecutableModelPlan, GridAnchor, GridFactor,
    MarginalApproximation, RuntimePolicy,
};
use serde_json::Value;

/// The values a three-node fit stalled at, the transition logit's variance collapsed to `5.5e-10`.
const FITTED: [(&str, f64); 12] = [
    ("FEV1R", 2.0051936660011696),
    ("PROR", 2.550430555197542),
    ("T_RE", -2.845238547123696),
    ("SLP", 0.6953571417117278),
    ("PI_E", -2.8077517271619477),
    ("T_ER", -1.5051054174820726),
    ("RHO_R", -0.32236833829010425),
    ("RHO_E", -0.29896117066864836),
    ("SHIFT_F", -0.24750087952235011),
    ("SIG_F", 0.11965504072411684),
    ("SHIFT_P", 0.5030369276778642),
    ("SIG_P", 0.22908273552650993),
];
const VARIANCES: [f64; 3] = [
    0.037036418448630405,
    0.0514088833420003,
    5.466807605611159e-10,
];

fn plan() -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/hidden_markov_shared_chain_bivariate.model.json"
    ))
    .unwrap();
    let model = &mut document["scientific_model"];
    for parameter in model["parameters"].as_array_mut().unwrap() {
        let id = parameter["id"].as_str().unwrap().to_string();
        let value = FITTED.iter().find(|(name, _)| *name == id).unwrap().1;
        parameter["value"] = value.into();
    }
    let covariance = &mut model["random_effects"][0]["covariance"];
    for (k, variance) in VARIANCES.iter().enumerate() {
        covariance[k][k] = (*variance).into();
    }
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population(only: Option<&str>) -> SegmentedPopulation {
    let events = load_event_document(include_bytes!(
        "../../../fixtures/hidden_markov_shared_chain_bivariate.events.json"
    ))
    .unwrap();
    let mut population = compile_event_document(&events.document).unwrap();
    if let Some(subject) = only {
        population.subjects.retain(|s| s.subject.0 == subject);
    }
    population
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        num_threads: Some(4),
        ..RuntimePolicy::default()
    }
}

fn spec(nodes: usize, anchor: GridAnchor) -> AgqSpec {
    AgqSpec::new(nodes, GridFactor::default()).anchored(anchor)
}

fn evaluation(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    spec: AgqSpec,
) -> mantra_engine::PopulationEvaluation {
    evaluate_population_with_approximation(
        plan,
        population,
        &policy(),
        MarginalApproximation::from_spec(spec).unwrap(),
        None,
        None,
    )
    .unwrap()
}

/// The fixed and residual coordinates (the chain's logits and the correlations among them): the
/// leading entries of the closure's coordinates, before Omega's.
fn plan_at(base: &ExecutableModelPlan, theta: &[f64]) -> ExecutableModelPlan {
    let p = base.fixed_parameter_ids.len();
    let (fixed, residual) = theta.split_at(p);
    base.with_fixed_log_coordinates(fixed)
        .unwrap()
        .with_residual_log_coordinates(residual)
        .unwrap()
}

fn theta_of(base: &ExecutableModelPlan) -> Vec<f64> {
    let mut theta = base.fixed_log_coordinates();
    theta.extend(base.residual_log_coordinates());
    theta
}

/// Fails under an anchor applied to every subject (each would move in its last bits), and under a
/// floor that never acts (s17 would not move).
#[test]
fn only_a_subject_with_a_whitened_eigenvalue_below_one_moves() {
    let plan = plan();
    let population = population(None);
    let default = evaluation(&plan, &population, spec(3, GridAnchor::ConditionalHessian));
    let floored = evaluation(&plan, &population, spec(3, GridAnchor::PriorFloored));
    let mut moved = Vec::new();
    for (left, right) in default.subjects.iter().zip(&floored.subjects) {
        assert_eq!(left.subject, right.subject);
        if left.laplace_nll.to_bits() != right.laplace_nll.to_bits() {
            moved.push((left.subject.0.clone(), right.laplace_nll - left.laplace_nll));
        }
    }
    // s15's smallest eigenvalue is one less 6e-11 (along the collapsed variance), s17's is 0.02.
    assert_eq!(
        moved.iter().map(|(s, _)| s.as_str()).collect::<Vec<_>>(),
        ["s15", "s17"],
        "{moved:?}"
    );
    assert!(moved[0].1.abs() < 1e-9, "{moved:?}");
    // The default grid overstates s17's likelihood; the floor takes most of that back.
    assert!(moved[1].1 > 1.0, "{moved:?}");
    let declaration = floored.marginal_approximation.as_ref().unwrap();
    assert_eq!(declaration.anchor, GridAnchor::PriorFloored);
    assert!(floored
        .objective_name
        .starts_with("AdaptiveGaussHermiteContinuous"));
}

/// The five-point derivative of `f` at zero. The floored objective is smooth, but its mode sits
/// near a fold, so its higher derivatives are enormous (the third along a residual logit is about
/// 1e12): a central difference at 1e-7 is still off by 2e-3. A step of 3e-8 with the `h^2` term
/// cancelled is accurate to the mode tolerance.
fn five_point(f: impl Fn(f64) -> Vec<f64>) -> Vec<f64> {
    let h = 3e-8;
    let (p1, m1, p2, m2) = (f(h), f(-h), f(2.0 * h), f(-2.0 * h));
    (0..p1.len())
        .map(|k| (8.0 * (p1[k] - m1[k]) - (p2[k] - m2[k])) / (12.0 * h))
        .collect()
}

fn shifted(theta: &[f64], i: usize, step: f64) -> Vec<f64> {
    let mut point = theta.to_vec();
    point[i] += step;
    point
}

fn floored_gradient_at(
    base: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    theta: &[f64],
) -> Vec<f64> {
    population_agq_nll_gradient_cached(
        &plan_at(base, theta),
        population,
        &policy(),
        spec(3, GridAnchor::PriorFloored),
        None,
    )
    .unwrap()
    .gradient
    .gradient
    .values
}

/// Fails under a floored grid whose log-determinant or node map is differentiated as the
/// conditional Hessian's, and under a floor's differential that holds the eigenvectors fixed.
#[test]
fn the_floored_closure_value_and_gradient_match_the_engine() {
    let base = plan();
    let population = population(Some("s17"));
    let floored = spec(3, GridAnchor::PriorFloored);
    let value = evaluation(&base, &population, floored).objective.unwrap();
    let closure =
        population_agq_nll_gradient_cached(&base, &population, &policy(), floored, None).unwrap();
    assert!(
        (closure.objective - value).abs() <= 1e-9 * value.abs().max(1.0),
        "closure {} against engine {value}",
        closure.objective
    );
    let gradient = closure.gradient.gradient.values;
    let theta = theta_of(&base);
    for i in 0..theta.len() {
        let fd = five_point(|step| {
            vec![evaluation(
                &plan_at(&base, &shifted(&theta, i, step)),
                &population,
                floored,
            )
            .objective
            .unwrap()]
        })[0];
        assert!(
            (gradient[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0),
            "gradient[{i}]: {} against {fd}",
            gradient[i]
        );
    }
}

/// Fails under a floor's second differential that drops the eigenvector-rotation terms, or reads
/// the conditional Hessian's second derivatives in place of the floored ones.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_floored_closure_hessian_matches_differences_of_its_gradient() {
    let base = plan();
    let population = population(Some("s17"));
    let hessian = population_agq_nll_observed_hessian_cached(
        &base,
        &population,
        &policy(),
        spec(3, GridAnchor::PriorFloored),
        None,
    )
    .unwrap()
    .hessian
    .unwrap()
    .information
    .values;
    let theta = theta_of(&base);
    for i in 0..theta.len() {
        let column =
            five_point(|step| floored_gradient_at(&base, &population, &shifted(&theta, i, step)));
        for j in 0..theta.len() {
            let fd = column[j];
            let scale = fd
                .abs()
                .max((hessian[i][i].abs() * hessian[j][j].abs()).sqrt())
                .max(1.0);
            assert!(
                (hessian[j][i] - fd).abs() <= 1e-3 * scale,
                "hessian[{j}][{i}]: {} against {fd}",
                hessian[j][i]
            );
        }
    }
}

/// The quick-tier form of the test above (issue #376): one column of the floored Hessian against
/// the same five-point difference of the gradient. Fails under a second differential that reads the
/// conditional Hessian's second derivatives in place of the floored ones, or that is not symmetric.
#[test]
fn one_column_of_the_floored_closure_hessian_matches_its_gradient() {
    let base = plan();
    let population = population(Some("s17"));
    let hessian = population_agq_nll_observed_hessian_cached(
        &base,
        &population,
        &policy(),
        spec(3, GridAnchor::PriorFloored),
        None,
    )
    .unwrap()
    .hessian
    .unwrap()
    .information
    .values;
    let theta = theta_of(&base);
    let n = theta.len();
    for i in 0..n {
        for j in 0..i {
            assert_eq!(
                hessian[i][j].to_bits(),
                hessian[j][i].to_bits(),
                "[{i}][{j}]"
            );
        }
    }
    let i = 0;
    let column =
        five_point(|step| floored_gradient_at(&base, &population, &shifted(&theta, i, step)));
    for j in 0..n {
        let fd = column[j];
        let scale = fd
            .abs()
            .max((hessian[i][i].abs() * hessian[j][j].abs()).sqrt())
            .max(1.0);
        assert!(
            (hessian[j][i] - fd).abs() <= 1e-3 * scale,
            "hessian[{j}][{i}]: {} against {fd}",
            hessian[j][i]
        );
    }
}

/// Fails under a floor that never acts: the default three-node objective's forward and backward
/// differences along the first coordinate differ by over a thousand at a step of 1e-5 (a
/// near-cusp, the kink the stalled fit sat in), the floored one's by a few units.
#[test]
fn the_floored_objective_has_no_cusp_where_the_default_has_one() {
    let base = plan();
    let population = population(Some("s17"));
    let theta = theta_of(&base);
    let h = 1e-5;
    let spread = |anchor| {
        let at = |step: f64| {
            let mut point = theta.clone();
            point[0] += step;
            evaluation(&plan_at(&base, &point), &population, spec(3, anchor))
                .objective
                .unwrap()
        };
        let (minus, centre, plus) = (at(-h), at(0.0), at(h));
        (plus - centre) / h - (centre - minus) / h
    };
    let default = spread(GridAnchor::ConditionalHessian);
    let floored = spread(GridAnchor::PriorFloored);
    assert!(default > 1000.0, "default {default}");
    assert!(floored.abs() < 10.0, "floored {floored}");
}

/// Fails under a floor that made s17's term no better than the conditional Hessian's: at three
/// nodes the default grid misses the integral by over two nats and the floored one by about a
/// quarter of that. The integral is the floored rule's at 31 nodes per dimension, where it has
/// converged; the default rule has not at 21.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_floored_three_node_term_is_closer_to_the_integral() {
    let plan = plan();
    let population = population(Some("s17"));
    let term = |nodes, anchor| {
        evaluation(&plan, &population, spec(nodes, anchor))
            .objective
            .unwrap()
    };
    let reference = term(31, GridAnchor::PriorFloored);
    let floored_21 = term(21, GridAnchor::PriorFloored);
    assert!(
        (floored_21 - reference).abs() < 0.01,
        "{floored_21} against {reference}"
    );
    let default_21 = term(21, GridAnchor::ConditionalHessian) - reference;
    assert!(default_21 < -1.0, "default at 21 nodes {default_21}");
    let default_error = term(3, GridAnchor::ConditionalHessian) - reference;
    let floored_error = term(3, GridAnchor::PriorFloored) - reference;
    assert!(default_error < -2.0, "default {default_error}");
    assert!(
        floored_error.abs() < 0.35 * default_error.abs(),
        "floored {floored_error} against default {default_error}"
    );
}
