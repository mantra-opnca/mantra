//! Issue #82, stage 1: residual parameters on their declared charts.
//!
//! A `custom` Gaussian endpoint whose scale `SIGMA` is `bounded(0.05, 2)` (scaled-logit chart) and
//! whose bias `BIAS` is `real` (identity chart). Every residual gradient path used to multiply by the
//! log chart's `d sigma / d theta = sigma`; each check below fails by an O(1) factor when a path
//! still does. The model is a one-state `generic_ode` so the dense joint derivatives, the
//! directional (forward) derivative and the checkpointed adjoint are all available and are checked
//! against finite differences of the whole conditional objective and against each other.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord};
use mantra_engine::{
    conditional_nll, conditional_nll_adjoint_gradient, conditional_nll_directional_derivative,
    conditional_nll_joint_gradient_hessian, conditional_nll_joint_higher_order_derivatives,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy,
};
use mantra_types::math;
use mantra_types::SubjectId;
use serde_json::{json, Value};

/// The integrator, also for a `generic_ode` compilation proves affine in its state: the tests that
/// call it exercise the integrator's own primitives (the checkpointed adjoint, the directional
/// solves, its batching and tolerances), which the matrix-exponential backend refuses by name
/// (issue #139).
fn integrator() -> mantra_model::GenericOdeSolverPolicy {
    mantra_model::GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..mantra_model::GenericOdeSolverPolicy::default()
    }
}

const K: f64 = 0.3;
const DOSE: f64 = 100.0;
const OMEGA: f64 = 0.09;
const SIGMA: f64 = 0.4;
const BIAS: f64 = 0.3;
const SIGMA_LOWER: f64 = 0.05;
const SIGMA_UPPER: f64 = 2.0;

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn document() -> Value {
    let z = json!({"op": "divide",
        "numerator": {"op": "subtract",
            "left": {"op": "subtract",
                "left": {"op": "observation"},
                "right": {"op": "prediction"}},
            "right": {"op": "fixed", "id": "BIAS"}},
        "denominator": {"op": "fixed", "id": "SIGMA"}});
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "bounded-and-real-residuals",
            "parameters": [
                {"id": "K", "value": K, "unit": {"symbol": "1/h"}, "domain": "positive",
                 "role": "structural"},
                {"id": "SIGMA", "value": SIGMA, "unit": {"symbol": "mg"},
                 "domain": {"bounded": {"lower": SIGMA_LOWER, "upper": SIGMA_UPPER}},
                 "role": "residual"},
                {"id": "BIAS", "value": BIAS, "unit": {"symbol": "mg"}, "domain": "real",
                 "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_K"], "covariance": [[OMEGA]]}],
            "individual_parameters": [
                {"id": "K_i", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "K"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}]}}
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    {"op": "individual", "id": "K_i"}, {"op": "state", "id": "Central"}]}}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}
            }],
            "endpoints": [{
                "id": "Y", "component": "PK",
                "prediction": {"compartment": {"id": "Central"}},
                "likelihood": {
                    "kind": "custom",
                    "parameters": ["SIGMA", "BIAS"],
                    "observed_nll": {"op": "add", "args": [
                        {"op": "multiply", "args": [{"op": "constant", "value": 0.5}, z.clone(), z]},
                        {"op": "log", "arg": {"op": "fixed", "id": "SIGMA"}},
                        {"op": "constant", "value": 0.5 * math::ln(2.0 * std::f64::consts::PI)}]}
                }
            }]
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    })
}

fn plan() -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(&document()).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

const OBSERVATIONS: [(f64, f64); 4] = [(0.5, 88.0), (1.5, 62.0), (3.0, 41.0), (6.0, 15.0)];

fn subject() -> mantra_data::SubjectEvents {
    subject_with(&OBSERVATIONS)
}

fn subject_with(observations: &[(f64, f64)]) -> mantra_data::SubjectEvents {
    let mut records = vec![EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time: 0.0,
        order: None,
        source_row: 0,
        event: EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(DOSE),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    }];
    for (row, (time, value)) in observations.iter().enumerate() {
        records.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time: *time,
            order: None,
            source_row: row + 1,
            event: EventKind::Observation { value: *value },
        });
    }
    compile_events(&records).unwrap().subjects.remove(0)
}

const ETA: [f64; 1] = [0.12];

/// The conditional objective `sum_t 0.5 z_t^2 + ln(sigma) + 0.5 ln(2 pi) + prior(eta)` by hand.
fn hand_nll(sigma: f64, bias: f64, k: f64, eta: f64) -> f64 {
    let rate = k * math::exp(eta);
    let data: f64 = OBSERVATIONS
        .iter()
        .map(|&(t, y)| {
            let z = (y - DOSE * math::exp(-rate * t) - bias) / sigma;
            0.5 * z * z + math::ln(sigma) + 0.5 * math::ln(2.0 * std::f64::consts::PI)
        })
        .sum();
    data + 0.5 * eta * eta / OMEGA + 0.5 * math::ln(2.0 * std::f64::consts::PI * OMEGA)
}

fn joint_coordinates(plan: &ExecutableModelPlan) -> Vec<f64> {
    let mut x = plan.fixed_log_coordinates();
    x.extend(plan.residual_log_coordinates());
    x.extend(ETA);
    x
}

fn objective_at(
    plan: &ExecutableModelPlan,
    subject: &mantra_data::SubjectEvents,
    x: &[f64],
) -> f64 {
    let (fixed, rest) = x.split_at(1);
    let (residual, eta) = rest.split_at(2);
    let perturbed = plan
        .with_fixed_log_coordinates(fixed)
        .unwrap()
        .with_residual_log_coordinates(residual)
        .unwrap();
    conditional_nll(&perturbed, subject, eta, solver()).unwrap()
}

#[test]
fn the_objective_reads_a_bounded_scale_and_a_real_bias_at_their_natural_values() {
    let plan = plan();
    let subject = subject();
    let value = conditional_nll(&plan, &subject, &ETA, solver()).unwrap();
    let expected = hand_nll(SIGMA, BIAS, K, ETA[0]);
    assert!(
        (value - expected).abs() < 1e-5 * expected.abs(),
        "{value} vs hand-computed {expected}"
    );
    // The bounded chart is genuinely not the log chart: theta = logit((0.4 - 0.05)/1.95), and
    // moving it by dtheta moves sigma by sigma_chart' dtheta, not by sigma dtheta.
    let chart = plan.residual_chart_derivatives();
    let expected_jacobian =
        (SIGMA - SIGMA_LOWER) * (SIGMA_UPPER - SIGMA) / (SIGMA_UPPER - SIGMA_LOWER);
    assert!((chart[0].0 - expected_jacobian).abs() < 1e-14);
    assert!((chart[0].0 - SIGMA).abs() > 0.05);
    assert_eq!(chart[1], (1.0, 0.0, 0.0, 0.0));
}

#[test]
fn dense_joint_gradient_and_hessian_match_finite_differences_in_the_residual_coordinates() {
    let plan = plan();
    let subject = subject();
    let n = 4;
    let (_, gradient, hessian) =
        conditional_nll_joint_gradient_hessian(&plan, &subject, &ETA, solver()).unwrap();
    let x0 = joint_coordinates(&plan);
    let (fd_gradient, fd_hessian) =
        mantra_reference::finite_difference_gradient_hessian(&x0, 1e-4, &|x: &[f64]| -> Result<
            f64,
            String,
        > {
            Ok(objective_at(&plan, &subject, x))
        })
        .unwrap();
    for i in 0..n {
        assert!(
            (gradient[i] - fd_gradient[i]).abs() < 1e-4 * fd_gradient[i].abs().max(1.0),
            "gradient[{i}]: {} vs finite difference {}",
            gradient[i],
            fd_gradient[i]
        );
        for j in 0..n {
            assert!(
                (hessian[i][j] - fd_hessian[i][j]).abs() < 3e-2 * fd_hessian[i][j].abs().max(1.0),
                "hessian[{i}][{j}]: {} vs finite difference {}",
                hessian[i][j],
                fd_hessian[i][j]
            );
        }
    }
    // Neither residual coordinate may collapse onto the log-chart answer (`sigma` times the
    // natural-scale derivative) — for the identity-charted bias that would be `BIAS *` the truth.
    let natural_bias_gradient: f64 = OBSERVATIONS
        .iter()
        .map(|&(t, y)| {
            let rate = K * math::exp(ETA[0]);
            -(y - DOSE * math::exp(-rate * t) - BIAS) / (SIGMA * SIGMA)
        })
        .sum();
    assert!(
        (gradient[2] - natural_bias_gradient).abs() < 1e-6 * natural_bias_gradient.abs(),
        "identity-chart bias gradient {} vs analytic {natural_bias_gradient}",
        gradient[2]
    );
}

#[test]
fn directional_derivative_and_checkpointed_adjoint_use_the_same_charts() {
    let plan = plan();
    let subject = subject();
    let (_, gradient, _) =
        conditional_nll_joint_gradient_hessian(&plan, &subject, &ETA, integrator()).unwrap();
    let direction = vec![0.3, -0.7, 0.5, 0.2];
    let directional = conditional_nll_directional_derivative(
        &plan,
        &subject,
        &ETA,
        std::slice::from_ref(&direction),
        integrator(),
    )
    .unwrap()[0];
    let contracted: f64 = gradient.iter().zip(&direction).map(|(g, v)| g * v).sum();
    assert!(
        (directional - contracted).abs() < 1e-5 * contracted.abs().max(1.0),
        "directional {directional} vs gradient . direction {contracted}"
    );
    // Anchor both to the objective itself, not just to the dense path (which shares the charts):
    // a wrong residual Jacobian would otherwise be wrong identically in all three.
    let x0 = joint_coordinates(&plan);
    let h = 1e-5;
    let shifted = |sign: f64| {
        let x: Vec<f64> = x0
            .iter()
            .zip(&direction)
            .map(|(a, v)| a + sign * h * v)
            .collect();
        objective_at(&plan, &subject, &x)
    };
    let fd_directional = (shifted(1.0) - shifted(-1.0)) / (2.0 * h);
    assert!(
        (directional - fd_directional).abs() < 1e-4 * fd_directional.abs().max(1.0),
        "directional {directional} vs finite difference {fd_directional}"
    );
    let adjoint = conditional_nll_adjoint_gradient(&plan, &subject, &ETA, integrator()).unwrap();
    let adjoint_directional: f64 = adjoint.iter().zip(&direction).map(|(g, v)| g * v).sum();
    assert!(
        (adjoint_directional - fd_directional).abs() < 1e-4 * fd_directional.abs().max(1.0),
        "adjoint . direction {adjoint_directional} vs finite difference {fd_directional}"
    );
    for (a, (adj, dense)) in adjoint.iter().zip(&gradient).enumerate() {
        assert!(
            (adj - dense).abs() < 1e-5 * dense.abs().max(1.0),
            "adjoint[{a}] {adj} vs dense {dense}"
        );
    }
}

#[test]
#[allow(clippy::needless_range_loop)]
fn higher_order_seeding_carries_the_residual_chart_at_every_order() {
    let plan = plan();
    let subject = subject();
    let (_, gradient, hessian) =
        conditional_nll_joint_gradient_hessian(&plan, &subject, &ETA, solver()).unwrap();
    let higher = conditional_nll_joint_higher_order_derivatives(
        &plan,
        &subject,
        &ETA,
        GradingPolicy::Dense,
        solver(),
    )
    .unwrap();
    // The eta prior is quadratic in eta and is left out of the higher-order carrier, so only the
    // residual rows (which the prior does not touch) are comparable with the dense path.
    for a in 1..3 {
        assert!((higher.d1[a] - gradient[a]).abs() < 1e-5 * gradient[a].abs().max(1.0));
        for b in 1..3 {
            assert!(
                (higher.d2[a][b] - hessian[a][b]).abs() < 1e-5 * hessian[a][b].abs().max(1.0),
                "d2[{a}][{b}]"
            );
        }
    }
    // Third and fourth derivatives against finite differences of the data-only objective, along
    // each residual coordinate — the logit chart's d3/d4 differ from `sigma` at every order.
    let x0 = joint_coordinates(&plan);
    let prior =
        |eta: f64| 0.5 * eta * eta / OMEGA + 0.5 * math::ln(2.0 * std::f64::consts::PI * OMEGA);
    let data_value = |x: &[f64]| objective_at(&plan, &subject, x) - prior(x[3]);
    let h = 4e-2;
    for a in 1..3 {
        let along = |steps: f64| {
            let mut x = x0.clone();
            x[a] += steps * h;
            data_value(&x)
        };
        let third =
            (along(2.0) - 2.0 * along(1.0) + 2.0 * along(-1.0) - along(-2.0)) / (2.0 * h * h * h);
        let fourth = (along(2.0) - 4.0 * along(1.0) + 6.0 * along(0.0) - 4.0 * along(-1.0)
            + along(-2.0))
            / (h * h * h * h);
        assert!(
            (higher.d3[[a, a, a]] - third).abs() < 5e-2 * third.abs().max(1.0),
            "d3[{a}]: {} vs finite difference {third}",
            higher.d3[[a, a, a]]
        );
        assert!(
            (higher.d4[[a, a, a, a]] - fourth).abs() < 1e-1 * fourth.abs().max(1.0),
            "d4[{a}]: {} vs finite difference {fourth}",
            higher.d4[[a, a, a, a]]
        );
    }
}

#[test]
fn natural_scale_standard_errors_follow_the_residual_chart_jacobian() {
    // At the residual-block MLE (`bias = mean r`, `sigma^2 = mean (r - bias)^2`, closed form for a
    // Gaussian) the coordinate Hessian is exactly `J H_natural J` with `J = diag(d natural / d
    // coordinate)`, so the delta-method standard error `J H_coord^-1 J` must equal the inverse of
    // the natural-scale Hessian, which is differenced directly. A log-chart `J = sigma` fails this
    // for the bounded scale and the real bias alike.
    let rate = K * math::exp(ETA[0]);
    let times = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0];
    let noise = [0.9, -0.6, 0.3, -0.2, 0.7, -0.8, 0.1, 0.4];
    let observations: Vec<(f64, f64)> = times
        .iter()
        .zip(noise)
        .map(|(&t, e)| (t, DOSE * math::exp(-rate * t) + e))
        .collect();
    let m = noise.len() as f64;
    let bias = noise.iter().sum::<f64>() / m;
    let sigma = (noise.iter().map(|e| (e - bias).powi(2)).sum::<f64>() / m).sqrt();
    assert!(sigma > SIGMA_LOWER && sigma < SIGMA_UPPER);

    let subject = subject_with(&observations);
    let domain = mantra_model::ParameterDomain::Bounded {
        lower: SIGMA_LOWER,
        upper: SIGMA_UPPER,
    };
    let plan = plan()
        .with_residual_log_coordinates(&[domain.to_coordinate(sigma).unwrap(), bias])
        .unwrap();
    let (_, gradient, hessian) =
        conditional_nll_joint_gradient_hessian(&plan, &subject, &ETA, solver()).unwrap();
    assert!(
        gradient[1].abs() < 1e-4 && gradient[2].abs() < 1e-4,
        "not at the MLE: {gradient:?}"
    );

    // Natural-scale Hessian of the objective in (sigma, bias), by central differences.
    let natural = |s: f64, b: f64| {
        let p = plan
            .with_residual_log_coordinates(&[domain.to_coordinate(s).unwrap(), b])
            .unwrap();
        conditional_nll(&p, &subject, &ETA, solver()).unwrap()
    };
    let (hs, hb) = (1e-3, 1e-3);
    let f0 = natural(sigma, bias);
    let h_ss = (natural(sigma + hs, bias) - 2.0 * f0 + natural(sigma - hs, bias)) / (hs * hs);
    let h_bb = (natural(sigma, bias + hb) - 2.0 * f0 + natural(sigma, bias - hb)) / (hb * hb);
    let h_sb = (natural(sigma + hs, bias + hb)
        - natural(sigma + hs, bias - hb)
        - natural(sigma - hs, bias + hb)
        + natural(sigma - hs, bias - hb))
        / (4.0 * hs * hb);

    let chart = plan.residual_chart_derivatives();
    let (js, jb) = (chart[0].0, chart[1].0);
    // H_coord = J H_natural J on the residual block.
    for (label, coordinate, expected) in [
        ("ss", hessian[1][1], js * js * h_ss),
        ("bb", hessian[2][2], jb * jb * h_bb),
        ("sb", hessian[1][2], js * jb * h_sb),
    ] {
        assert!(
            (coordinate - expected).abs() < 2e-3 * expected.abs().max(1.0),
            "H_coord[{label}] {coordinate} vs J H_natural J {expected}"
        );
    }
    // Delta-method standard errors equal the natural-scale ones.
    let det_c = hessian[1][1] * hessian[2][2] - hessian[1][2] * hessian[1][2];
    let coordinate_variance = [hessian[2][2] / det_c, hessian[1][1] / det_c];
    let det_n = h_ss * h_bb - h_sb * h_sb;
    let natural_variance = [h_bb / det_n, h_ss / det_n];
    for (k, jac) in [js, jb].into_iter().enumerate() {
        let delta = (jac * jac * coordinate_variance[k]).sqrt();
        let direct = natural_variance[k].sqrt();
        assert!(
            (delta - direct).abs() < 2e-3 * direct,
            "SE[{k}] delta method {delta} vs natural-scale {direct}"
        );
    }
}
