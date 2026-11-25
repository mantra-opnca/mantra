//! The population prior's densities, derivatives and refusals (issue #202).

use super::*;
use crate::read_coordinates;
use mantra_manifolds::CovarianceChart;
use mantra_model::{DistributionFamily, ExecutableModelPlan};
use mantra_reference::distributions::reference_log_density;
use mantra_reference::population_prior::{
    reference_inverse_wishart_nll, reference_log_cholesky_covariance,
    reference_multivariate_normal_nll, reference_truncated_normal_nll,
};
use mantra_types::math;
use serde_json::{json, Value};
use std::sync::Arc;

const ORAL: &[u8] = include_bytes!("../../../../fixtures/one_compartment_oral.model.json");

fn plan_with(edit: impl FnOnce(&mut Value)) -> ExecutableModelPlan {
    let mut package: Value = serde_json::from_slice(ORAL).unwrap();
    edit(&mut package);
    mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn oral() -> ExecutableModelPlan {
    plan_with(|_| {})
}

fn document(factors: Value) -> PopulationPriorDocument {
    serde_json::from_value(json!({
        "schema_version": POPULATION_PRIOR_SCHEMA,
        "factors": factors,
    }))
    .unwrap()
}

fn resolve(
    plan: &ExecutableModelPlan,
    factors: Value,
) -> mantra_types::Result<ResolvedPopulationPrior> {
    ResolvedPopulationPrior::resolve(&document(factors), plan)
}

fn refusal(plan: &ExecutableModelPlan, factors: Value) -> String {
    match serde_json::from_value::<PopulationPriorDocument>(json!({
        "schema_version": POPULATION_PRIOR_SCHEMA,
        "factors": factors,
    })) {
        Err(error) => error.to_string(),
        Ok(document) => ResolvedPopulationPrior::resolve(&document, plan)
            .unwrap_err()
            .to_string(),
    }
}

fn bind(
    plan: &ExecutableModelPlan,
    prior: ResolvedPopulationPrior,
) -> (BoundPopulationPrior, Vec<f64>) {
    let point = read_coordinates(plan).unwrap();
    let bound =
        BoundPopulationPrior::bind(Arc::new(prior), point.layout(), VectorOrder::Chart).unwrap();
    (bound, point.to_vec())
}

/// Central differences of the value against the gradient and of the gradient against the
/// Hessian, on every coordinate the prior reads, with relative tolerance `tolerance`.
fn assert_derivatives(bound: &BoundPopulationPrior, x: &[f64], tolerance: f64) {
    let term = bound.term(x).unwrap();
    let h = 1e-5;
    for &i in &bound.covered() {
        let shifted = |delta: f64| {
            let mut y = x.to_vec();
            y[i] += delta;
            y
        };
        let fd =
            (bound.value(&shifted(h)).unwrap() - bound.value(&shifted(-h)).unwrap()) / (2.0 * h);
        let scale = 1.0 + term.gradient[i].abs();
        assert!(
            (fd - term.gradient[i]).abs() < tolerance * scale,
            "gradient {i}: fd {fd} vs {}",
            term.gradient[i]
        );
        let plus = bound.term(&shifted(h)).unwrap().gradient;
        let minus = bound.term(&shifted(-h)).unwrap().gradient;
        for &j in &bound.covered() {
            let fd = (plus[j] - minus[j]) / (2.0 * h);
            let scale = 1.0 + term.hessian[i][j].abs();
            assert!(
                (fd - term.hessian[i][j]).abs() < tolerance * scale,
                "hessian {i},{j}: fd {fd} vs {}",
                term.hessian[i][j]
            );
        }
    }
}

#[test]
fn a_natural_measure_factor_adds_no_jacobian_of_the_fit_chart() {
    // CL is fitted on its log chart. A natural-measure normal is a density on CL itself: its value
    // at c = ln CL is the truncated normal's at e^c, with no `-c` (the Jacobian of exp).
    let plan = oral();
    let prior = resolve(
        &plan,
        json!([{"kind": "scalar", "parameter": "CL", "measure": "natural",
                "family": {"kind": "normal", "mean": 5.0, "dispersion": {"sd": 1.5}},
                "support": "truncate_to_parameter_domain"}]),
    )
    .unwrap();
    let (bound, x) = bind(&plan, prior);
    let cl = 4.0_f64;
    let expected = reference_truncated_normal_nll(cl, 5.0, 1.5, Some(0.0), None);
    let value = bound.value(&x).unwrap();
    assert!((value - expected).abs() < 1e-12, "{value} vs {expected}");
    assert!(
        (value - (expected - math::ln(cl))).abs() > 1.0,
        "a Jacobian was added"
    );
    assert_derivatives(&bound, &x, 1e-6);
}

#[test]
fn a_chart_measure_factor_is_a_density_on_the_chart_coordinate() {
    let plan = oral();
    let prior = resolve(
        &plan,
        json!([{"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "log_positive",
                "family": {"kind": "normal", "mean": 1.5, "dispersion": {"variance": 0.04}}}]),
    )
    .unwrap();
    let (bound, x) = bind(&plan, prior);
    let expected =
        -reference_log_density(DistributionFamily::Normal, math::ln(4.0_f64), &[1.5, 0.2]).unwrap();
    assert!((bound.value(&x).unwrap() - expected).abs() < 1e-12);
    assert_derivatives(&bound, &x, 1e-6);
}

#[test]
fn every_scalar_family_agrees_with_the_reference_density() {
    // Natural-measure families on the positive CL (and on a residual SD, log-charted).
    let plan = oral();
    let cases = [
        (
            json!({"kind": "lognormal", "median": 5.0, "gsd": 1.4}),
            DistributionFamily::Lognormal,
            vec![math::ln(5.0_f64), math::ln(1.4_f64)],
        ),
        (
            json!({"kind": "inverse_gamma", "alpha": 3.0, "beta": 9.0}),
            DistributionFamily::InvGamma,
            vec![3.0, 9.0],
        ),
    ];
    for (family, reference, params) in cases {
        let prior = resolve(
            &plan,
            json!([{"kind": "scalar", "parameter": "CL", "measure": "natural", "family": family}]),
        )
        .unwrap();
        let (bound, x) = bind(&plan, prior);
        let expected = -reference_log_density(reference, 4.0, &params).unwrap();
        assert!(
            (bound.value(&x).unwrap() - expected).abs() < 1e-10,
            "{reference:?}: {} vs {expected}",
            bound.value(&x).unwrap()
        );
        assert_derivatives(&bound, &x, 1e-6);
    }
    // Student-t on a chart coordinate, by its SD.
    let prior = resolve(
        &plan,
        json!([{"kind": "scalar", "parameter": "V", "measure": "chart", "chart": "log_positive",
                "family": {"kind": "student_t", "nu": 5.0, "location": 3.0,
                           "dispersion": {"sd": 0.5}}}]),
    )
    .unwrap();
    let (bound, x) = bind(&plan, prior);
    let scale = 0.5 * (3.0_f64 / 5.0).sqrt();
    let expected = -reference_log_density(
        DistributionFamily::StudentT,
        math::ln(20.0_f64),
        &[5.0, 3.0, scale],
    )
    .unwrap();
    assert!((bound.value(&x).unwrap() - expected).abs() < 1e-10);
    assert_derivatives(&bound, &x, 1e-6);
    // A truncated Student-t on the natural residual SD.
    let prior = resolve(
        &plan,
        json!([{"kind": "scalar", "parameter": "SIGMA_ADD", "measure": "natural",
                "family": {"kind": "student_t", "nu": 3.0, "location": 0.0,
                           "dispersion": {"scale": 0.1}},
                "support": "truncate_to_parameter_domain"}]),
    )
    .unwrap();
    let (bound, x) = bind(&plan, prior);
    // Half-t: twice the density on the positive half-line.
    let expected = -reference_log_density(DistributionFamily::StudentT, 0.05, &[3.0, 0.0, 0.1])
        .unwrap()
        - math::ln(2.0_f64);
    assert!((bound.value(&x).unwrap() - expected).abs() < 1e-9);
    assert_derivatives(&bound, &x, 1e-6);
}

#[test]
fn a_block_over_a_subset_is_the_marginal_gaussian_and_is_never_padded() {
    let plan = oral();
    let covariance = vec![vec![0.04, 0.012], vec![0.012, 0.0225]];
    let prior = resolve(
        &plan,
        json!([{"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "chart",
                "charts": ["log_positive", "log_positive"], "mean": [1.5, 3.0],
                "covariance": covariance}]),
    )
    .unwrap();
    let (bound, x) = bind(&plan, prior);
    let v = [math::ln(4.0_f64), math::ln(20.0_f64)];
    let expected = reference_multivariate_normal_nll(&v, &[1.5, 3.0], &covariance).unwrap();
    assert!((bound.value(&x).unwrap() - expected).abs() < 1e-12);
    // Ka and the residuals are not read: the embedded precision is rank-deficient over them.
    assert_eq!(bound.covered().len(), 2);
    assert_derivatives(&bound, &x, 1e-6);
    // The same block declared by its precision, with a precision multiplier.
    let precision =
        super::linear::inverse_from_lower(&mantra_model::cholesky(&covariance).unwrap());
    let prior = resolve(
        &plan,
        json!([{"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "chart",
                "charts": ["log_positive", "log_positive"], "mean": [1.5, 3.0],
                "precision": precision, "precision_multiplier": 0.5}]),
    )
    .unwrap();
    let (bound, x) = bind(&plan, prior);
    let doubled: Vec<Vec<f64>> = covariance
        .iter()
        .map(|row| row.iter().map(|value| 2.0 * value).collect())
        .collect();
    let expected = reference_multivariate_normal_nll(&v, &[1.5, 3.0], &doubled).unwrap();
    assert!((bound.value(&x).unwrap() - expected).abs() < 1e-10);
    // A natural-measure block on positive parameters, truncated: derivatives still exact.
    let prior = resolve(
        &plan,
        json!([{"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "natural",
                "mean": [5.0, 25.0], "covariance": [[1.0, 2.0], [2.0, 25.0]],
                "support": "truncate_to_parameter_domain"}]),
    )
    .unwrap();
    assert!(matches!(
        prior.factors[0],
        super::resolve::ResolvedFactor::Gaussian {
            normalized: false,
            ..
        }
    ));
    let (bound, x) = bind(&plan, prior);
    assert_derivatives(&bound, &x, 1e-6);
}

fn iw_case(q: usize) -> (Vec<String>, Vec<Vec<f64>>, f64) {
    let names = ["ETA_CL", "ETA_V", "ETA_KA"];
    let psi = [
        vec![1.8, 0.3, 0.1],
        vec![0.3, 1.2, -0.2],
        vec![0.1, -0.2, 2.4],
    ];
    (
        names[..q].iter().map(|s| s.to_string()).collect(),
        psi[..q].iter().map(|row| row[..q].to_vec()).collect(),
        q as f64 + 6.5,
    )
}

#[test]
fn the_inverse_wishart_agrees_with_the_reference_density_and_its_derivatives() {
    for q in 1..=3 {
        // A plan whose Omega is exactly the q x q unit: drop the other effects' covariance
        // into their own structure groups where q < 3.
        let plan = plan_with(|package| {
            if q < 3 {
                let groups: Vec<Value> = std::iter::once(json!(["ETA_CL", "ETA_V", "ETA_KA"][..q]))
                    .chain(
                        ["ETA_CL", "ETA_V", "ETA_KA"][q..]
                            .iter()
                            .map(|e| json!([e])),
                    )
                    .collect();
                let block = &mut package["scientific_model"]["random_effects"][0];
                block["covariance"] = json!([
                    [0.09, if q == 2 { 0.01 } else { 0.0 }, 0.0],
                    [if q == 2 { 0.01 } else { 0.0 }, 0.09, 0.0],
                    [0.0, 0.0, 0.16]
                ]);
                block["structure"] = json!({"kind": "block_diagonal", "blocks": groups});
            }
        });
        let (effects, psi, nu) = iw_case(q);
        let omega_p: Vec<Vec<f64>> = psi
            .iter()
            .map(|row| row.iter().map(|value| value / nu).collect())
            .collect();
        let prior = resolve(
            &plan,
            json!([{"kind": "inverse_wishart", "block": "IIV", "effects": effects,
                    "input": {"convention": "nwpri", "omega_p": omega_p, "df": nu}}]),
        )
        .unwrap();
        let (bound, x) = bind(&plan, prior);
        let covered = bound.covered();
        let coordinates: Vec<f64> = covered.iter().map(|&i| x[i]).collect();
        let omega = reference_log_cholesky_covariance(q, &coordinates);
        let expected = reference_inverse_wishart_nll(&omega, nu, &psi).unwrap();
        let value = bound.value(&x).unwrap();
        assert!(
            (value - expected).abs() < 1e-10,
            "q = {q}: {value} vs {expected}"
        );
        assert_derivatives(&bound, &x, 1e-5);
    }
}

fn held_cell_plan(a: &str, b: &str) -> ExecutableModelPlan {
    let plan = oral();
    plan.with_held_parameters(
        &mantra_model::held::resolve_held_parameters(
            &plan.model,
            &serde_json::from_value(json!({
                "schema_version": mantra_model::held::HELD_PARAMETER_REQUEST_SCHEMA,
                "held": [{"kind": "covariance_cell", "block": "IIV", "effects": [a, b]}]
            }))
            .unwrap(),
        )
        .unwrap(),
    )
    .unwrap()
}

/// Issue #325: an inverse-Wishart over a unit that holds a covariance cell is the same density of
/// the matrix, read on the slice through the chart's free coordinates: its value is the reference
/// density at the matrix the plan carries for those coordinates, and its gradient, Hessian and
/// metric are those of that function of the free coordinates.
#[test]
fn an_inverse_wishart_over_a_unit_that_holds_a_cell_is_the_density_on_the_slice() {
    for (a, b) in [
        ("ETA_V", "ETA_CL"),
        ("ETA_KA", "ETA_CL"),
        ("ETA_KA", "ETA_V"),
    ] {
        let plan = held_cell_plan(a, b);
        let (effects, psi, nu) = iw_case(3);
        let omega_p: Vec<Vec<f64>> = psi
            .iter()
            .map(|row| row.iter().map(|value| value / nu).collect())
            .collect();
        let prior = resolve(
            &plan,
            json!([{"kind": "inverse_wishart", "block": "IIV", "effects": effects,
                    "input": {"convention": "nwpri", "omega_p": omega_p, "df": nu}}]),
        )
        .unwrap();
        let (bound, x) = bind(&plan, prior);
        assert_eq!(bound.covered().len(), 5, "the held cell is no coordinate");
        // A point off the start, so the dependent entry has moved.
        let moved: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, v)| v + 0.05 * math::sin(i as f64 + 1.0))
            .collect();
        let coordinates: Vec<f64> = bound.covered().iter().map(|&i| moved[i]).collect();
        let carried = plan.with_free_omega_coordinates(&coordinates).unwrap();
        let expected = reference_inverse_wishart_nll(&carried.omega, nu, &psi).unwrap();
        let value = bound.value(&moved).unwrap();
        assert!(
            (value - expected).abs() < 1e-10,
            "{a},{b}: {value} vs {expected}"
        );
        assert_derivatives(&bound, &moved, 1e-5);
        let mut metric = vec![vec![0.0; moved.len()]; moved.len()];
        bound.add_metric(&moved, &mut metric).unwrap();
        for &i in &bound.covered() {
            assert!(metric[i][i] > 0.0, "{a},{b}: metric diagonal {i}");
        }
    }
}

/// Issue #325: the same on the occasion level: an inverse-Wishart over Pi's two effects, one cell
/// held, is the density at the Pi the chart carries for the free coordinates, derivatives and
/// metric of that function; the held cell is no coordinate the prior reads.
#[test]
fn an_inverse_wishart_over_a_pi_unit_that_holds_a_cell_is_the_density_on_the_slice() {
    let mut package: Value = serde_json::from_slice(include_bytes!(
        "../../../../fixtures/one_compartment_oral_iov_formulation.model.json"
    ))
    .unwrap();
    let model = &mut package["scientific_model"];
    model["random_effects"][1]["effects"] = json!(["KAPPA_CL", "KAPPA_V"]);
    model["random_effects"][1]["covariance"] = json!([[0.04, 0.012], [0.012, 0.03]]);
    model["individual_parameters"][1]["expression"] = json!({
        "op": "multiply", "args": [
            {"op": "fixed", "id": "V"},
            {"op": "exp", "arg": {"op": "add", "args": [
                {"op": "random_effect", "id": "ETA_V"},
                {"op": "random_effect", "id": "KAPPA_V"}]}}]
    });
    let base = mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let plan = base
        .with_held_parameters(
            &mantra_model::held::resolve_held_parameters(
                &base.model,
                &serde_json::from_value(json!({
                    "schema_version": mantra_model::held::HELD_PARAMETER_REQUEST_SCHEMA,
                    "held": [{"kind": "covariance_cell", "block": "IOV",
                              "effects": ["KAPPA_CL", "KAPPA_V"]}]
                }))
                .unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
    let (psi, nu) = (vec![vec![1.2, 0.3], vec![0.3, 0.9]], 8.0);
    let omega_p: Vec<Vec<f64>> = psi
        .iter()
        .map(|row| row.iter().map(|value| value / nu).collect())
        .collect();
    let prior = resolve(
        &plan,
        json!([{"kind": "inverse_wishart", "block": "IOV", "effects": ["KAPPA_CL", "KAPPA_V"],
                "input": {"convention": "nwpri", "omega_p": omega_p, "df": nu}}]),
    )
    .unwrap();
    let (bound, x) = bind(&plan, prior);
    assert_eq!(bound.covered().len(), 2, "the held cell is no coordinate");
    let moved: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, v)| v + 0.05 * math::sin(i as f64 + 1.0))
        .collect();
    // Pi's coordinates are the covered ones, in the plan's order.
    let coordinates: Vec<f64> = bound.covered().iter().map(|&i| moved[i]).collect();
    let carried = plan.with_free_pi_coordinates(&coordinates).unwrap();
    let pi = &carried.occasion_block.as_ref().unwrap().pi;
    assert_eq!(pi[1][0], 0.012);
    let expected = reference_inverse_wishart_nll(pi, nu, &psi).unwrap();
    let value = bound.value(&moved).unwrap();
    assert!((value - expected).abs() < 1e-10, "{value} vs {expected}");
    assert_derivatives(&bound, &moved, 1e-5);
}

#[test]
fn a_prior_predictive_draw_over_a_unit_that_holds_a_cell_is_refused() {
    let plan = held_cell_plan("ETA_V", "ETA_CL");
    let (effects, psi, nu) = iw_case(3);
    let omega_p: Vec<Vec<f64>> = psi
        .iter()
        .map(|row| row.iter().map(|value| value / nu).collect())
        .collect();
    let prior = resolve(
        &plan,
        json!([{"kind": "inverse_wishart", "block": "IIV", "effects": effects,
                "input": {"convention": "nwpri", "omega_p": omega_p, "df": nu}}]),
    )
    .unwrap();
    let message = predictive::draw_population_prior(&Arc::new(prior), &plan, 1, 2)
        .unwrap_err()
        .to_string();
    assert!(message.contains("holds a covariance cell"), "{message}");
}

#[test]
fn an_inverse_wishart_declared_out_of_plan_order_is_the_same_prior() {
    let plan = oral();
    let psi = vec![
        vec![1.8, 0.3, 0.1],
        vec![0.3, 1.2, -0.2],
        vec![0.1, -0.2, 2.4],
    ];
    let in_order = resolve(
        &plan,
        json!([{"kind": "inverse_wishart", "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
                "input": {"convention": "mode", "matrix": psi, "df": 9.0}}]),
    )
    .unwrap();
    // The same matrix with its rows and columns permuted to the declared order.
    let order = [2, 0, 1];
    let permuted: Vec<Vec<f64>> = order
        .iter()
        .map(|&i| order.iter().map(|&j| psi[i][j]).collect())
        .collect();
    let out_of_order = resolve(
        &plan,
        json!([{"kind": "inverse_wishart", "effects": ["ETA_KA", "ETA_CL", "ETA_V"],
                "input": {"convention": "mode", "matrix": permuted, "df": 9.0}}]),
    )
    .unwrap();
    let (a, x) = bind(&plan, in_order);
    let (b, _) = bind(&plan, out_of_order);
    assert!((a.value(&x).unwrap() - b.value(&x).unwrap()).abs() < 1e-12);
}

#[test]
fn the_nwpri_reading_is_nonmem_s_inverse_gamma_substitution() {
    // NONMEM 7.5.1 guide, section I.41: an inverse-gamma(alpha, beta) prior on a variance is
    // declared as $SIGMAPD = 2 alpha and $SIGMA = beta / alpha. On a 1 x 1 unit the `nwpri`
    // reading of those numbers must be exactly that inverse-gamma.
    let plan = plan_with(|package| {
        let block = &mut package["scientific_model"]["random_effects"][0];
        block["structure"] =
            json!({"kind": "block_diagonal", "blocks": [["ETA_CL", "ETA_V"], ["ETA_KA"]]});
    });
    let (alpha, beta) = (4.5_f64, 0.7_f64);
    let prior = resolve(
        &plan,
        json!([{"kind": "inverse_wishart", "effects": ["ETA_KA"],
                "input": {"convention": "nwpri", "omega_p": [[beta / alpha]], "df": 2.0 * alpha}}]),
    )
    .unwrap();
    let (bound, x) = bind(&plan, prior);
    let expected =
        -reference_log_density(DistributionFamily::InvGamma, 0.16, &[alpha, beta]).unwrap();
    assert!((bound.value(&x).unwrap() - expected).abs() < 1e-11);
}

#[test]
fn the_mode_reading_puts_the_stationary_point_at_the_declared_matrix_and_the_metric_is_the_hessian_there(
) {
    let plan = oral();
    // Omega in the fixture is the declared mode: the gradient must vanish there.
    let omega = vec![
        vec![0.09, 0.01, 0.0],
        vec![0.01, 0.09, 0.0],
        vec![0.0, 0.0, 0.16],
    ];
    let prior = resolve(
        &plan,
        json!([{"kind": "inverse_wishart", "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
                "input": {"convention": "mode", "matrix": omega, "df": 12.0}}]),
    )
    .unwrap();
    let (bound, x) = bind(&plan, prior);
    let term = bound.term(&x).unwrap();
    for &i in &bound.covered() {
        assert!(
            term.gradient[i].abs() < 1e-10,
            "gradient {i} = {}",
            term.gradient[i]
        );
    }
    let n = x.len();
    let mut metric = vec![vec![0.0; n]; n];
    bound.add_metric(&x, &mut metric).unwrap();
    for &i in &bound.covered() {
        for &j in &bound.covered() {
            assert!(
                (metric[i][j] - term.hessian[i][j]).abs() < 1e-8 * (1.0 + term.hessian[i][j].abs()),
                "metric {i},{j}: {} vs Hessian {}",
                metric[i][j],
                term.hessian[i][j]
            );
        }
    }
}

#[test]
fn a_theta_order_binding_reads_the_same_coordinates() {
    let plan = oral();
    let factors = json!([
        {"kind": "scalar", "parameter": "SIGMA_PROP", "measure": "natural",
         "family": {"kind": "lognormal", "mu": -2.0, "sigma": 0.5}},
        {"kind": "multivariate_normal", "parameters": ["Ka", "CL"], "measure": "chart",
         "charts": ["log_positive", "log_positive"], "mean": [0.1, 1.4],
         "covariance": [[0.1, 0.01], [0.01, 0.2]]},
        {"kind": "inverse_wishart", "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
         "input": {"convention": "nwpri", "omega_p": [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]],
                   "df": 5.0}}
    ]);
    let prior = Arc::new(resolve(&plan, factors).unwrap());
    let point = read_coordinates(&plan).unwrap();
    let chart =
        BoundPopulationPrior::bind(Arc::clone(&prior), point.layout(), VectorOrder::Chart).unwrap();
    let theta = BoundPopulationPrior::bind(prior, point.layout(), VectorOrder::Theta).unwrap();
    let a = chart.value(&point.to_vec()).unwrap();
    let b = theta
        .value(&point.layout().to_theta_order(&point.to_vec()))
        .unwrap();
    assert_eq!(a, b);
}

#[test]
fn every_rule_refuses_by_name() {
    let plan = oral();
    let normal = json!({"kind": "normal", "mean": 1.0, "dispersion": {"sd": 1.0}});
    let cases: Vec<(Value, &str)> = vec![
        (
            json!([{"kind": "scalar", "parameter": "NOPE", "measure": "chart", "chart": "identity_euclidean", "family": normal}]),
            "not a parameter of the compiled model",
        ),
        (
            json!([{"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "identity_euclidean", "family": normal}]),
            "must name that chart",
        ),
        (
            json!([{"kind": "scalar", "parameter": "CL", "measure": "natural", "family": normal}]),
            "must declare `support: truncate_to_parameter_domain`",
        ),
        (
            json!([{"kind": "scalar", "parameter": "CL", "measure": "chart", "family": normal}]),
            "names its chart",
        ),
        (
            json!([{"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "log_positive", "family": normal},
                {"kind": "multivariate_normal", "parameters": ["V", "CL"], "measure": "chart",
                 "charts": ["log_positive", "log_positive"], "mean": [0.0, 0.0],
                 "covariance": [[1.0, 0.0], [0.0, 1.0]]}]),
            "both cover",
        ),
        (
            json!([{"kind": "multivariate_normal", "parameters": ["V", "CL"], "measure": "chart",
                 "charts": ["log_positive", "log_positive"], "mean": [0.0, 0.0],
                 "covariance": [[1.0, 1.0], [1.0, 1.0]]}]),
            "not numerically positive definite",
        ),
        (
            json!([{"kind": "multivariate_normal", "parameters": ["V", "CL"], "measure": "chart",
                 "charts": ["log_positive", "log_positive"], "mean": [0.0, 0.0],
                 "covariance": [[1.0, 0.0], [0.0, 1.0]], "precision": [[1.0, 0.0], [0.0, 1.0]]}]),
            "exactly one of `covariance` and `precision`",
        ),
        (
            json!([{"kind": "multivariate_normal", "parameters": ["V", "CL"], "measure": "chart",
                 "charts": ["log_positive", "log_positive"], "mean": [0.0, 0.0],
                 "covariance": [[1.0], [0.0, 1.0]]}]),
            "complete 2 x 2 matrix",
        ),
        (
            json!([{"kind": "multivariate_normal", "parameters": ["V", "CL"], "measure": "chart",
                 "charts": ["log_positive", "log_positive"], "mean": [0.0, 0.0],
                 "covariance": [[1.0, 0.0], [0.0, 1.0]], "precision_multiplier": 0.0}]),
            "precision_multiplier must be finite and positive",
        ),
        (
            json!([{"kind": "scalar", "parameter": "SIGMA_ADD", "measure": "natural",
                 "family": {"kind": "beta", "alpha": 2.0, "beta": 2.0}}]),
            "are not within it",
        ),
        (
            json!([{"kind": "scalar", "parameter": "CL", "measure": "natural",
                 "family": {"kind": "lognormal", "mu": 1.0, "sigma": 0.5, "median": 3.0}}]),
            "never natural-scale moments",
        ),
        (
            json!([{"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "log_positive",
                 "family": {"kind": "student_t", "nu": 2.0, "location": 0.0, "dispersion": {"sd": 1.0}}}]),
            "has no standard deviation",
        ),
        (
            json!([{"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "log_positive",
                 "family": {"kind": "normal", "mean": 1.0,
                            "dispersion": {"interval": {"lower": 0.0, "upper": 3.0, "probability": 0.9}}}}]),
            "must be central",
        ),
        (
            json!([{"kind": "inverse_wishart", "effects": ["ETA_CL", "ETA_V"],
                 "input": {"convention": "nwpri", "omega_p": [[0.1, 0.0], [0.0, 0.1]], "df": 5.0}}]),
            "not one covariance unit",
        ),
        (
            json!([{"kind": "inverse_wishart", "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
                 "input": {"convention": "nwpri",
                           "omega_p": [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]], "df": -4.0}}]),
            "flat sentinel",
        ),
        (
            json!([{"kind": "inverse_wishart", "block": "OTHER", "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
                 "input": {"convention": "nwpri",
                           "omega_p": [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]], "df": 5.0}}]),
            "not a random-effect block",
        ),
        (
            json!([{"kind": "flat", "parameters": ["CL"], "effects": ["ETA_KA"], "measure": "natural"}]),
            "either `parameters` or one unit's `effects`",
        ),
    ];
    for (factors, expected) in cases {
        let message = refusal(&plan, factors.clone());
        assert!(
            message.contains(expected),
            "{factors}: expected `{expected}`, got `{message}`"
        );
    }
}

#[test]
fn a_held_parameter_and_a_same_replica_have_no_coordinate_for_a_prior() {
    let plan = oral();
    let held = plan
        .with_held_parameters(
            &mantra_model::held::resolve_held_parameters(
                &plan.model,
                &serde_json::from_value(json!({
                    "schema_version": mantra_model::held::HELD_PARAMETER_REQUEST_SCHEMA,
                    "held": [{"kind": "parameter", "id": "Ka"}]
                }))
                .unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
    let message = refusal(
        &held,
        json!([{"kind": "scalar", "parameter": "Ka", "measure": "chart", "chart": "log_positive",
                "family": {"kind": "normal", "mean": 0.0, "dispersion": {"sd": 1.0}}}]),
    );
    assert!(message.contains("is held"), "{message}");
    let replicated = plan_with(|package| {
        let block = &mut package["scientific_model"]["random_effects"][0];
        block["covariance"] = json!([[0.09, 0.0, 0.0], [0.0, 0.09, 0.0], [0.0, 0.0, 0.09]]);
        block["same"] = json!([{"source": ["ETA_CL"], "replicas": [["ETA_V"]]}]);
    });
    let message = refusal(
        &replicated,
        json!([{"kind": "inverse_wishart", "effects": ["ETA_V"],
                "input": {"convention": "nwpri", "omega_p": [[0.1]], "df": 3.0}}]),
    );
    assert!(message.contains("`same` replica"), "{message}");
}

#[test]
fn a_flat_factor_is_recorded_as_improper_and_contributes_nothing() {
    let plan = oral();
    let prior = resolve(
        &plan,
        json!([{"kind": "flat", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "measure": "natural"}]),
    )
    .unwrap();
    assert!(prior.improper);
    let (bound, x) = bind(&plan, prior);
    assert_eq!(bound.value(&x).unwrap(), 0.0);
}

#[test]
fn the_digest_is_canonical() {
    let a = document(
        json!([{"kind": "scalar", "parameter": "CL", "measure": "chart",
                              "chart": "log_positive",
                              "family": {"kind": "normal", "mean": 1.0, "dispersion": {"sd": 1.0}}}]),
    );
    let b: PopulationPriorDocument = serde_json::from_str(
        r#"{"factors":[{"family":{"dispersion":{"sd":1.0},"mean":1.0,"kind":"normal"},
            "chart":"log_positive","measure":"chart","parameter":"CL","kind":"scalar"}],
            "schema_version":"mantra.population-prior/v1alpha1"}"#,
    )
    .unwrap();
    assert_eq!(a.digest().unwrap(), b.digest().unwrap());
}

#[test]
fn prior_draws_have_their_declared_moments_and_respect_the_domain() {
    let plan = oral();
    let psi = [
        vec![0.9, 0.1, 0.0],
        vec![0.1, 0.6, 0.05],
        vec![0.0, 0.05, 1.2],
    ];
    let nu = 12.0;
    let prior = Arc::new(
        resolve(
            &plan,
            json!([
                {"kind": "inverse_wishart", "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
                 "input": {"convention": "nwpri",
                           "omega_p": psi.iter().map(|r| r.iter().map(|v| v / nu).collect::<Vec<f64>>()).collect::<Vec<_>>(),
                           "df": nu}},
                {"kind": "scalar", "parameter": "CL", "measure": "natural",
                 "family": {"kind": "normal", "mean": 0.5, "dispersion": {"sd": 1.0}},
                 "support": "truncate_to_parameter_domain"}
            ]),
        )
        .unwrap(),
    );
    let count = 20_000;
    let (draws, order, rejections) =
        super::predictive::draw_population_prior(&prior, &plan, 202, count).unwrap();
    assert!(
        rejections > 0,
        "a normal at 0.5 with SD 1 truncated at 0 rejects some draws"
    );
    // Omega's mean is Psi / (nu - q - 1).
    let mut mean = vec![vec![0.0; 3]; 3];
    for x in &draws {
        let coordinates: Vec<f64> = order[..6].iter().map(|&i| x[i]).collect();
        let omega = reference_log_cholesky_covariance(3, &coordinates);
        for i in 0..3 {
            for j in 0..3 {
                mean[i][j] += omega[i][j] / count as f64;
            }
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            let expected = psi[i][j] / (nu - 4.0);
            let scale = (psi[i][i] * psi[j][j]).sqrt() / (nu - 4.0);
            assert!(
                (mean[i][j] - expected).abs() < 0.03 * scale,
                "mean Omega[{i}][{j}] {} vs {expected}",
                mean[i][j]
            );
        }
    }
    // CL's draws are positive (log chart coordinates are finite) and the truncated mean is
    // `0.5 + phi(0.5)/Phi(0.5)`.
    let cl: Vec<f64> = draws.iter().map(|x| math::exp(x[order[6]])).collect();
    let cl_mean = cl.iter().sum::<f64>() / count as f64;
    let z = 0.5_f64;
    let phi = math::exp(-0.5 * z * z) / (2.0 * std::f64::consts::PI).sqrt();
    let expected = 0.5 + phi / mantra_reference::likelihood::reference_normal_cdf(z);
    assert!((cl_mean - expected).abs() < 0.02, "{cl_mean} vs {expected}");
}

/// Central differences of the chart density's value (`prior + jacobian`) against its gradient,
/// on every coordinate the prior reads.
fn assert_chart_density_gradient(bound: &BoundPopulationPrior, x: &[f64], tolerance: f64) {
    let density = bound.chart_density(x).unwrap();
    let h = 1e-5;
    for &i in &bound.covered() {
        let at = |delta: f64| {
            let mut y = x.to_vec();
            y[i] += delta;
            let d = bound.chart_density(&y).unwrap();
            d.prior + d.jacobian
        };
        let fd = (at(h) - at(-h)) / (2.0 * h);
        assert!(
            (fd - density.gradient[i]).abs() < tolerance * (1.0 + fd.abs()),
            "chart density gradient {i}: fd {fd} vs {}",
            density.gradient[i]
        );
    }
}

/// `ln|det J|` of a small square matrix, by Gaussian elimination with partial pivoting.
#[allow(clippy::needless_range_loop)]
fn log_abs_determinant(mut a: Vec<Vec<f64>>) -> f64 {
    let n = a.len();
    let mut value = 0.0;
    for column in 0..n {
        let pivot = (column..n)
            .max_by(|&r, &s| a[r][column].abs().total_cmp(&a[s][column].abs()))
            .unwrap();
        a.swap(column, pivot);
        value += math::ln(a[column][column].abs());
        for row in column + 1..n {
            let factor = a[row][column] / a[column][column];
            for k in column..n {
                a[row][k] -= factor * a[column][k];
            }
        }
    }
    value
}

#[test]
fn under_sampling_a_natural_lognormal_is_the_normal_density_of_its_log_chart() {
    // A lognormal on CL is a normal on ln CL: written on the log chart with its Jacobian, the
    // natural-measure factor is exactly that normal, normalizing constant included.
    let plan = oral();
    let prior = resolve(
        &plan,
        json!([{"kind": "scalar", "parameter": "CL", "measure": "natural",
                "family": {"kind": "lognormal", "mu": 1.2, "sigma": 0.4}}]),
    )
    .unwrap();
    prior.refuse_for_sampling("nuts").unwrap();
    let (bound, x) = bind(&plan, prior);
    let density = bound.chart_density(&x).unwrap();
    let c = math::ln(4.0_f64);
    let expected = -reference_log_density(DistributionFamily::Normal, c, &[1.2, 0.4]).unwrap();
    assert!(
        (density.prior + density.jacobian - expected).abs() < 1e-12,
        "{} + {} vs {expected}",
        density.prior,
        density.jacobian
    );
    // The Jacobian is `-ln|d e^c / dc| = -c`; the MAP reading is unchanged.
    assert!((density.jacobian + c).abs() < 1e-14);
    assert_eq!(density.prior, bound.value(&x).unwrap());
    assert_chart_density_gradient(&bound, &x, 1e-7);
}

#[test]
fn under_sampling_an_inverse_wishart_carries_the_log_cholesky_jacobian() {
    // `|dOmega/dc|` from central differences of the reference log-Cholesky map over the unit's
    // distinct entries, against `q ln 2 + sum_j (q - j + 2) c_jj`.
    for q in 1..=3 {
        let plan = plan_with(|package| {
            if q < 3 {
                let groups: Vec<Value> = std::iter::once(json!(["ETA_CL", "ETA_V", "ETA_KA"][..q]))
                    .chain(
                        ["ETA_CL", "ETA_V", "ETA_KA"][q..]
                            .iter()
                            .map(|e| json!([e])),
                    )
                    .collect();
                let block = &mut package["scientific_model"]["random_effects"][0];
                block["covariance"] = json!([
                    [0.09, if q == 2 { 0.01 } else { 0.0 }, 0.0],
                    [if q == 2 { 0.01 } else { 0.0 }, 0.09, 0.0],
                    [0.0, 0.0, 0.16]
                ]);
                block["structure"] = json!({"kind": "block_diagonal", "blocks": groups});
            }
        });
        let (effects, psi, nu) = iw_case(q);
        let prior = resolve(
            &plan,
            json!([{"kind": "inverse_wishart", "block": "IIV", "effects": effects,
                    "input": {"convention": "mode", "matrix": psi, "df": nu}}]),
        )
        .unwrap();
        prior.refuse_for_sampling("nuts").unwrap();
        let (bound, x) = bind(&plan, prior);
        let covered = bound.covered();
        let coordinates: Vec<f64> = covered.iter().map(|&i| x[i]).collect();
        let entries = |c: &[f64]| -> Vec<f64> {
            let omega = reference_log_cholesky_covariance(q, c);
            (0..q)
                .flat_map(|i| (0..=i).map(move |j| (i, j)))
                .map(|(i, j)| omega[i][j])
                .collect()
        };
        let m = coordinates.len();
        let h = 1e-6;
        let mut jacobian = vec![vec![0.0; m]; m];
        for b in 0..m {
            let mut plus = coordinates.clone();
            let mut minus = coordinates.clone();
            plus[b] += h;
            minus[b] -= h;
            for (a, (p, n)) in entries(&plus).iter().zip(entries(&minus)).enumerate() {
                jacobian[a][b] = (p - n) / (2.0 * h);
            }
        }
        let expected = -log_abs_determinant(jacobian);
        let density = bound.chart_density(&x).unwrap();
        assert!(
            (density.jacobian - expected).abs() < 1e-7,
            "q = {q}: {} vs {expected}",
            density.jacobian
        );
        assert_eq!(density.prior, bound.value(&x).unwrap());
        assert_chart_density_gradient(&bound, &x, 1e-6);
    }
}

#[test]
fn under_sampling_a_natural_flat_carries_its_jacobian_and_a_chart_flat_none() {
    let plan = oral();
    let natural = resolve(
        &plan,
        json!([{"kind": "flat", "parameters": ["CL", "V"], "measure": "natural"},
               {"kind": "flat", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "measure": "natural"}]),
    )
    .unwrap();
    natural.refuse_for_sampling("nuts").unwrap();
    let (bound, x) = bind(&plan, natural);
    let density = bound.chart_density(&x).unwrap();
    assert_eq!(density.prior, 0.0);
    // -(ln CL + ln V) for the log charts, and the unit's -(3 ln 2 + 4 c00 + 3 c11 + 2 c22).
    let omega: Vec<f64> = bound.covered()[2..].iter().map(|&i| x[i]).collect();
    let expected = -(math::ln(4.0_f64) + math::ln(20.0_f64))
        - (3.0 * std::f64::consts::LN_2 + 4.0 * omega[0] + 3.0 * omega[2] + 2.0 * omega[5]);
    assert!(
        (density.jacobian - expected).abs() < 1e-12,
        "{} vs {expected}",
        density.jacobian
    );
    assert_chart_density_gradient(&bound, &x, 1e-7);

    let chart = resolve(
        &plan,
        json!([{"kind": "flat", "parameters": ["CL"], "measure": "chart"}]),
    )
    .unwrap();
    chart.refuse_for_sampling("nuts").unwrap();
    let (bound, x) = bind(&plan, chart);
    assert_eq!(bound.chart_density(&x).unwrap().jacobian, 0.0);
}

#[test]
fn a_sampler_refuses_a_chart_flat_unit_and_a_held_cell_inside_a_natural_unit() {
    let plan = oral();
    let error = resolve(
        &plan,
        json!([{"kind": "flat", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "measure": "chart"}]),
    )
    .unwrap()
    .refuse_for_sampling("nuts")
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("nuts") && error.contains("Gelman"),
        "{error}"
    );

    let held = held_cell_plan("ETA_CL", "ETA_V");
    let (effects, psi, nu) = iw_case(3);
    let iw = resolve(
        &held,
        json!([{"kind": "inverse_wishart", "block": "IIV", "effects": effects,
                "input": {"convention": "mode", "matrix": psi, "df": nu}}]),
    )
    .unwrap();
    let error = iw.refuse_for_sampling("nuts").unwrap_err().to_string();
    assert!(error.contains("held") && error.contains("#325"), "{error}");
    let flat = resolve(
        &held,
        json!([{"kind": "flat", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "measure": "natural"}]),
    )
    .unwrap();
    assert!(flat.refuse_for_sampling("nuts").is_err());
}

// ---------------------------------------------------------------------------------------------
// The network roughness factor (issue #103).

const NEURAL: &[u8] = include_bytes!("../../../../fixtures/neural_covariate.model.json");

/// The covariate example with its weights spread so every unit bends (its draw starts the output
/// layer near zero), after `edit`.
fn neural_plan(edit: impl FnOnce(&mut Value)) -> ExecutableModelPlan {
    let mut package: Value = serde_json::from_slice(NEURAL).unwrap();
    let mut k = 0.0_f64;
    for parameter in package["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"].as_str().unwrap().starts_with("EFF_") {
            parameter["value"] = json!(0.9 * math::sin(1.3 * k + 0.4));
            k += 1.0;
        }
    }
    edit(&mut package);
    mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn roughness(tau: f64, weight_sd: Option<f64>) -> Value {
    let mut factor = json!({"kind": "network_roughness", "network": "EFF", "output": "EFFECT",
        "lines": [{"input": "WT", "from": 40.0, "to": 110.0, "points": 9, "at": {"AGE": 30.0}},
                  {"input": "AGE", "from": 20.0, "to": 80.0, "points": 7}],
        "tau": tau});
    if let Some(sd) = weight_sd {
        factor["weight_sd"] = json!(sd);
    }
    json!([factor])
}

fn reference_lines() -> Vec<mantra_reference::networks::RoughnessLine> {
    use mantra_reference::networks::RoughnessLine;
    vec![
        RoughnessLine {
            input: 0,
            from: 40.0,
            to: 110.0,
            points: 9,
            at: vec![None, Some(30.0)],
        },
        RoughnessLine {
            input: 1,
            from: 20.0,
            to: 80.0,
            points: 7,
            at: vec![None, None],
        },
    ]
}

/// The reference roughness at `plan`'s own weights, with `delta` added to weight `bump`.
fn reference_roughness(
    plan: &ExecutableModelPlan,
    tau: f64,
    weight_sd: Option<f64>,
    bump: Option<(&mantra_model::SemanticId, f64)>,
) -> f64 {
    let network = &plan.model.networks[0];
    let mut parameters: std::collections::BTreeMap<_, _> = plan
        .model
        .parameters
        .iter()
        .map(|p| (p.id.clone(), p.value))
        .collect();
    if let Some((id, delta)) = bump {
        *parameters.get_mut(id).unwrap() += delta;
    }
    let free: Vec<_> = network
        .parameters()
        .into_iter()
        .filter(|id| !plan.held_fixed_parameter_ids.contains(id))
        .collect();
    mantra_reference::networks::network_roughness(
        network,
        &parameters,
        &free,
        0,
        &reference_lines(),
        tau,
        weight_sd,
    )
}

/// Value against the independent oracle, the gradient against the oracle's central differences,
/// and the exact Hessian against the production gradient's.
fn assert_roughness_matches_reference(plan: &ExecutableModelPlan) {
    let (tau, sd) = (0.3, Some(2.0));
    let (bound, x) = bind(plan, resolve(plan, roughness(tau, sd)).unwrap());
    let value = bound.value(&x).unwrap();
    let expected = reference_roughness(plan, tau, sd, None);
    assert!(
        (value - expected).abs() < 1e-12 * expected.abs().max(1.0),
        "{value} vs {expected}"
    );
    let term = bound.term(&x).unwrap();
    assert!((term.value - value).abs() <= 1e-12 * value.abs());
    let free: Vec<_> = plan.model.networks[0]
        .parameters()
        .into_iter()
        .filter(|id| !plan.held_fixed_parameter_ids.contains(id))
        .collect();
    let indices = bound.factor_indices(0).to_vec();
    assert_eq!(indices.len(), free.len());
    let h = 1e-6;
    for (id, &i) in free.iter().zip(&indices) {
        let fd = (reference_roughness(plan, tau, sd, Some((id, h)))
            - reference_roughness(plan, tau, sd, Some((id, -h))))
            / (2.0 * h);
        assert!(
            (fd - term.gradient[i]).abs() < 1e-6 * (1.0 + fd.abs()),
            "{}: reference fd {fd} vs {}",
            id.0,
            term.gradient[i]
        );
    }
    assert_derivatives(&bound, &x, 1e-5);
    // The metric is the Gauss-Newton part: symmetric and positive semidefinite.
    let mut metric = vec![vec![0.0; x.len()]; x.len()];
    bound.add_metric(&x, &mut metric).unwrap();
    for &i in &indices {
        for &j in &indices {
            assert!((metric[i][j] - metric[j][i]).abs() <= 1e-12 * (1.0 + metric[i][j].abs()));
        }
    }
    let values = mantra_model::eigen::symmetric_eigenvalues(
        &indices
            .iter()
            .map(|&i| indices.iter().map(|&j| metric[i][j]).collect())
            .collect::<Vec<Vec<f64>>>(),
    )
    .unwrap();
    assert!(values.iter().all(|&v| v > -1e-10), "{values:?}");
}

#[test]
fn a_network_roughness_is_the_reference_integral_with_exact_derivatives() {
    assert_roughness_matches_reference(&neural_plan(|_| {}));
}

#[test]
fn a_shared_weight_sums_its_slots_in_the_roughness() {
    let plan = neural_plan(|package| {
        package["scientific_model"]["networks"][0]["layers"][0]["weights"][1] =
            json!({"parameter": "EFF_L1_W0_0"});
    });
    let unshared = neural_plan(|_| {}).model.networks[0].parameters().len();
    assert_eq!(plan.model.networks[0].parameters().len(), unshared - 1);
    assert_roughness_matches_reference(&plan);
}

#[test]
fn a_held_weight_enters_the_roughness_at_its_value() {
    let base = neural_plan(|_| {});
    let plan = base
        .with_held_parameters(
            &mantra_model::held::resolve_held_parameters(
                &base.model,
                &serde_json::from_value(json!({
                    "schema_version": mantra_model::held::HELD_PARAMETER_REQUEST_SCHEMA,
                    "held": [{"kind": "parameter", "id": "EFF_L2_W0_1"}]
                }))
                .unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
    assert_roughness_matches_reference(&plan);
    let prior = Arc::new(resolve(&plan, roughness(0.3, Some(2.0))).unwrap());
    let check = prior.check(&plan).unwrap();
    assert!(matches!(
        check.factors[0].details,
        PopulationPriorFactorDetails::NetworkRoughness {
            held_weights: 1,
            nodes: 16,
            lines: 2,
            normalized: false,
            ..
        }
    ));
}

#[test]
fn a_linear_network_has_no_roughness() {
    let plan = neural_plan(|package| {
        let network = &mut package["scientific_model"]["networks"][0];
        network["layers"][0]["activation"] = json!("identity");
        network["outputs"][0]["transform"] = json!("identity");
    });
    let (bound, x) = bind(&plan, resolve(&plan, roughness(0.3, None)).unwrap());
    let term = bound.term(&x).unwrap();
    assert_eq!(term.value, 0.0);
    assert!(term.gradient.iter().all(|&g| g == 0.0));
    assert!(term.hessian.iter().flatten().all(|&h| h == 0.0));
}

#[test]
fn a_roughness_without_a_ridge_is_improper_and_never_drawn() {
    let plan = neural_plan(|_| {});
    assert!(resolve(&plan, roughness(0.3, None)).unwrap().improper);
    let proper = Arc::new(resolve(&plan, roughness(0.3, Some(2.0))).unwrap());
    assert!(!proper.improper);
    let error = predictive::draw_population_prior(&proper, &plan, 1, 2)
        .unwrap_err()
        .to_string();
    assert!(error.contains("network roughness"), "{error}");
}

#[test]
fn a_roughness_factor_refuses_what_it_cannot_read_by_name() {
    let plan = neural_plan(|_| {});
    let with = |edit: &dyn Fn(&mut Value)| {
        let mut factors = roughness(0.3, Some(2.0));
        edit(&mut factors[0]);
        factors
    };
    let cases: Vec<(Value, &str)> = vec![
        (
            with(&|f| f["network"] = json!("NOPE")),
            "declares no network `NOPE`",
        ),
        (with(&|f| f["output"] = json!("X")), "has no output `X`"),
        (
            with(&|f| f["lines"][0]["input"] = json!("CRCL")),
            "has no input `CRCL`",
        ),
        (
            with(&|f| f["lines"][0]["points"] = json!(6)),
            "odd number of points",
        ),
        (
            with(&|f| f["lines"][0]["points"] = json!(3)),
            "odd number of points",
        ),
        (
            with(&|f| f["tau"] = json!(0.0)),
            "tau must be finite and positive",
        ),
        (
            with(&|f| f["weight_sd"] = json!(-1.0)),
            "weight_sd must be finite and positive",
        ),
        (
            with(&|f| f["lines"][0]["from"] = json!(200.0)),
            "finite from < to",
        ),
        (
            with(&|f| f["lines"][0]["at"] = json!({"WT": 50.0})),
            "the input the line varies",
        ),
        (with(&|f| f["lines"] = json!([])), "at least one line"),
    ];
    for (factors, expected) in cases {
        let message = refusal(&plan, factors);
        assert!(message.contains(expected), "{expected}: {message}");
    }
    let mut overlapping = roughness(0.3, Some(2.0));
    overlapping.as_array_mut().unwrap().push(
        json!({"kind": "scalar", "parameter": "EFF_L1_W0_0", "measure": "chart",
               "chart": "identity_euclidean",
               "family": {"kind": "normal", "mean": 0.0, "dispersion": {"sd": 1.0}}}),
    );
    let message = refusal(&plan, overlapping);
    assert!(message.contains("both cover"), "{message}");
}
