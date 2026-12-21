//! Issue #356: a count record's derivatives where its rate is tiny.
//!
//! A `poisson` record's curvature in its rate, `y / lambda^2`, overflows once `lambda` is below
//! about `1e-154`, while its value `lambda - y ln lambda` and every derivative composed with the
//! rate's own sensitivities are of order one. The joint second-order pass formed that curvature in
//! the prediction and failed ("individual-parameter expression or derivative produced a non-finite
//! value"); it now takes the record's derivatives in the prediction's binary units. Each pass here
//! is held to the closed form of a one-compartment IV bolus: with `a = ln CL`, `b = ln V`, the
//! random effect on clearance, and `z = t exp(a + eta - b)`, `ln lambda = ln D - b - z`, whose
//! derivatives over `(a, b, eta)` are `(-z, z - 1, -z)` and then `-z v...v` at every higher order
//! with `v = (1, -1, 1)`; the record's term is `f(ln lambda)` with `f(L) = e^L - y L` (Poisson) or
//! the negative binomial's, composed by Faa di Bruno's formula written out here.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::custom_likelihood::{
    evaluate_custom_nll_derivatives, evaluate_custom_nll_derivatives_in_units,
};
use mantra_engine::{
    conditional_nll_gradient_hessian, conditional_nll_joint_higher_order_derivatives,
    observation_nll_at_eta, observation_nll_joint_gradient_hessian, simulate_subject,
};
use mantra_model::binary_scale::binary_scale;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy, ResidualError,
};
use mantra_types::math::{exp, ln, ln_1p};
use serde_json::json;

const DOSE: f64 = 50.0;
const CL: f64 = 2.0;
const V: f64 = 10.0;
const OMEGA: f64 = 0.25;
const ALPHA: f64 = 0.3;
const TIMES: [f64; 6] = [0.5, 1.0, 2.0, 4.0, 6.0, 8.0];
const COUNTS: [f64; 6] = [5.0, 4.0, 3.0, 1.0, 0.0, 1.0];
/// Positive observations for the log-normal residual, the last of them far above its prediction.
const CONCENTRATIONS: [f64; 6] = [4.2, 3.6, 2.9, 1.1, 0.3, 1e-150];
const SIGMA_LOG: f64 = 0.4;

#[derive(Clone, Copy, PartialEq)]
enum Count {
    Poisson,
    NegativeBinomial,
    /// Not a count: the built-in `log_normal` residual, whose hand-written derivatives in the
    /// prediction carry `1 / pred^2` (issue #356, held in the prediction's binary units too).
    LogNormal,
}

impl Count {
    fn name(self) -> &'static str {
        match self {
            Count::Poisson => "poisson",
            Count::NegativeBinomial => "negative binomial",
            Count::LogNormal => "log-normal",
        }
    }

    fn observations(self) -> [f64; 6] {
        match self {
            Count::LogNormal => CONCENTRATIONS,
            Count::Poisson | Count::NegativeBinomial => COUNTS,
        }
    }
}

fn plan(count: Count) -> ExecutableModelPlan {
    let mut parameters = vec![
        json!({"id": "CL", "value": CL, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"}),
        json!({"id": "V", "value": V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"}),
    ];
    let likelihood = match count {
        Count::Poisson => json!({"kind": "poisson"}),
        Count::NegativeBinomial => {
            parameters.push(
                json!({"id": "ALPHA", "value": ALPHA, "unit": {"symbol": "1"},
                "domain": "positive", "role": "residual"}),
            );
            json!({"kind": "negative_binomial", "alpha": "ALPHA"})
        }
        Count::LogNormal => {
            parameters.push(
                json!({"id": "SIGMA_LOG", "value": SIGMA_LOG, "unit": {"symbol": "1"},
                "domain": "positive", "role": "residual"}),
            );
            json!({"kind": "log_normal", "sigma_log": "SIGMA_LOG"})
        }
    };
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "issue-356",
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[OMEGA]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                "likelihood": likelihood}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population(count: Count) -> SegmentedPopulation {
    let mut records = vec![
        json!({"subject": "s1", "time": 0.0, "order": 0, "source_row": 0,
        "kind": "dose", "administration": "iv", "amount": DOSE}),
    ];
    for (row, (time, value)) in TIMES.iter().zip(count.observations()).enumerate() {
        records.push(
            json!({"subject": "s1", "time": time, "order": null, "source_row": row + 1,
            "kind": "observation", "value": value}),
        );
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&events.document).unwrap()
}

/// The random effect at which the last record's rate is `1e-160`.
fn tiny_rate_eta() -> f64 {
    let z = ln(DOSE / V) + 160.0 * ln(10.0);
    ln(z / (TIMES[5] * CL / V))
}

/// `f(L)` and its first four derivatives in `L = ln lambda`.
fn outer(count: Count, y: f64, log_rate: f64) -> [f64; 5] {
    let lambda = exp(log_rate);
    match count {
        Count::Poisson => {
            let value =
                lambda - y * log_rate + mantra_reference::likelihood::reference_ln_gamma(y + 1.0);
            [value, lambda - y, lambda, lambda, lambda]
        }
        Count::NegativeBinomial => {
            // (y + 1/alpha) ln(1 + alpha lambda) - y ln(alpha lambda) + constants; with
            // p = alpha lambda / (1 + alpha lambda), dp/dL = p (1 - p).
            let k = y + 1.0 / ALPHA;
            let p = ALPHA * lambda / (1.0 + ALPHA * lambda);
            let q = 1.0 - p;
            let value = mantra_reference::likelihood::reference_ln_gamma(y + 1.0)
                - mantra_reference::likelihood::reference_ln_gamma(k)
                + mantra_reference::likelihood::reference_ln_gamma(1.0 / ALPHA)
                + k * ln_1p(ALPHA * lambda)
                - y * (ln(ALPHA) + log_rate);
            let d1 = k * p - y;
            let d2 = k * p * q;
            let d3 = k * p * q * (q - p);
            let d4 = k * p * q * (1.0 - 6.0 * p * q);
            [value, d1, d2, d3, d4]
        }
        Count::LogNormal => {
            // 0.5 ln(2 pi v) + (ln y - L)^2 / (2 v) + ln y, v = SIGMA_LOG^2.
            let v = SIGMA_LOG * SIGMA_LOG;
            let u = ln(y) - log_rate;
            let value = 0.5 * ln(2.0 * std::f64::consts::PI * v) + u * u / (2.0 * v) + ln(y);
            [value, -u / v, 1.0 / v, 0.0, 0.0]
        }
    }
}

/// The data term's value and its derivatives to fourth order over `(a, b, eta)`, by Faa di
/// Bruno's formula on `f(ln lambda)` summed over the records.
#[allow(clippy::type_complexity)]
fn closed_form(
    count: Count,
    eta: f64,
) -> (f64, [f64; 3], [[f64; 3]; 3], [[[f64; 3]; 3]; 3], Vec<f64>) {
    let v = [1.0, -1.0, 1.0];
    let (mut value, mut g, mut h, mut t) = (0.0, [0.0; 3], [[0.0; 3]; 3], [[[0.0; 3]; 3]; 3]);
    let mut q4 = vec![0.0; 81];
    for (time, y) in TIMES.iter().zip(count.observations()) {
        let z = time * exp(ln(CL) + eta - ln(V));
        let log_rate = ln(DOSE / V) - z;
        let l1 = [-z, z - 1.0, -z];
        let l2 = |i: usize, j: usize| -z * v[i] * v[j];
        let l3 = |i: usize, j: usize, k: usize| -z * v[i] * v[j] * v[k];
        let l4 = |i: usize, j: usize, k: usize, m: usize| -z * v[i] * v[j] * v[k] * v[m];
        let f = outer(count, y, log_rate);
        value += f[0];
        for i in 0..3 {
            g[i] += f[1] * l1[i];
            for j in 0..3 {
                h[i][j] += f[2] * l1[i] * l1[j] + f[1] * l2(i, j);
                for k in 0..3 {
                    t[i][j][k] += f[3] * l1[i] * l1[j] * l1[k]
                        + f[2] * (l2(i, j) * l1[k] + l2(i, k) * l1[j] + l2(j, k) * l1[i])
                        + f[1] * l3(i, j, k);
                    for m in 0..3 {
                        q4[((i * 3 + j) * 3 + k) * 3 + m] += f[4] * l1[i] * l1[j] * l1[k] * l1[m]
                            + f[3]
                                * (l2(i, j) * l1[k] * l1[m]
                                    + l2(i, k) * l1[j] * l1[m]
                                    + l2(i, m) * l1[j] * l1[k]
                                    + l2(j, k) * l1[i] * l1[m]
                                    + l2(j, m) * l1[i] * l1[k]
                                    + l2(k, m) * l1[i] * l1[j])
                            + f[2]
                                * (l2(i, j) * l2(k, m)
                                    + l2(i, k) * l2(j, m)
                                    + l2(i, m) * l2(j, k)
                                    + l3(i, j, k) * l1[m]
                                    + l3(i, j, m) * l1[k]
                                    + l3(i, k, m) * l1[j]
                                    + l3(j, k, m) * l1[i])
                            + f[1] * l4(i, j, k, m);
                    }
                }
            }
        }
    }
    (value, g, h, t, q4)
}

fn close(got: f64, want: f64, scale: f64, what: &str) {
    close_to(got, want, scale, 1e-9, what);
}

fn close_to(got: f64, want: f64, scale: f64, tolerance: f64, what: &str) {
    assert!(
        got.is_finite() && (got - want).abs() <= tolerance * scale.max(1.0),
        "{what}: got {got}, closed form {want}"
    );
}

#[test]
fn the_last_record_rate_is_far_below_the_square_root_of_the_smallest_normal_number() {
    let plan = plan(Count::Poisson);
    let population = population(Count::Poisson);
    let subject = &population.subjects[0];
    let eta = tiny_rate_eta();
    let predictions =
        simulate_subject(&plan, subject, &[eta], GenericOdeSolverPolicy::default()).unwrap();
    let last = predictions.last().unwrap();
    assert!(
        (last.prediction / 1e-160 - 1.0).abs() < 1e-9,
        "{}",
        last.prediction
    );
    // The record's curvature in the rate itself is not a finite number: this is what the pass in
    // units of one formed, and why it failed.
    let ResidualError::Custom(custom) = plan.endpoint_residual(0) else {
        panic!("poisson compiles to a custom likelihood");
    };
    let in_prediction = evaluate_custom_nll_derivatives(last, custom);
    assert!(
        in_prediction
            .as_ref()
            .map_or(true, |(_, _, d2)| !d2.is_finite()),
        "{in_prediction:?}"
    );
    // In the prediction's binary units it is `y (s / lambda)^2`.
    let scale = binary_scale(last.prediction);
    let (value, d1, d2) = evaluate_custom_nll_derivatives_in_units(last, custom, scale).unwrap();
    let ratio = scale / last.prediction;
    close(value, last.prediction - ln(1e-160), 368.0, "value");
    close(d1, scale - ratio, 1.0, "d1");
    close(d2, ratio * ratio, 1.0, "d2");
}

#[test]
fn the_joint_second_order_pass_on_a_tiny_rate_is_the_closed_form() {
    let eta = tiny_rate_eta();
    let solver = GenericOdeSolverPolicy::default();
    for count in [Count::Poisson, Count::NegativeBinomial, Count::LogNormal] {
        let population = population(count);
        let subject = &population.subjects[0];
        let plan = plan(count);
        let (value, g, h, _, _) = closed_form(count, eta);
        let (term, gradient, hessian) =
            observation_nll_joint_gradient_hessian(&plan, subject, &[eta], solver).unwrap();
        let value_pass = observation_nll_at_eta(&plan, subject, &[eta], solver).unwrap();
        close(term, value, value.abs(), "value");
        close(value_pass, value, value.abs(), "value pass");
        // The joint coordinate is [ln CL, ln V, (ln ALPHA,) eta].
        let index = |i: usize| match (count, i) {
            (Count::NegativeBinomial | Count::LogNormal, 2) => 3,
            _ => i,
        };
        for i in 0..3 {
            close(gradient[index(i)], g[i], g[i].abs(), "gradient");
            for j in 0..3 {
                close(
                    hessian[index(i)][index(j)],
                    h[i][j],
                    h[i][j].abs(),
                    "hessian",
                );
            }
        }
        if count != Count::Poisson {
            for row in &hessian {
                assert!(row.iter().all(|x| x.is_finite()), "{hessian:?}");
            }
        }
        // The conditional-mode search's eta-only pass, with the prior.
        let (objective, eta_gradient, eta_hessian) =
            conditional_nll_gradient_hessian(&plan, subject, &[eta], solver).unwrap();
        let prior = 0.5 * eta * eta / OMEGA + 0.5 * ln(2.0 * std::f64::consts::PI * OMEGA);
        close(
            objective,
            value + prior,
            value.abs(),
            "conditional objective",
        );
        close(
            eta_gradient[0],
            g[2] + eta / OMEGA,
            g[2].abs(),
            "eta gradient",
        );
        close(
            eta_hessian[0][0],
            h[2][2] + 1.0 / OMEGA,
            h[2][2].abs(),
            "eta hessian",
        );
    }
}

#[test]
fn the_fourth_order_pass_on_a_tiny_rate_is_the_closed_form() {
    for count in [Count::Poisson, Count::LogNormal] {
        fourth_order_pass_is_the_closed_form(count, tiny_rate_eta(), 1e-7);
    }
}

/// `d4_tolerance`: the pass composes the rate's own fourth derivatives, of order `lambda z^4`,
/// through the logarithm into a result of order `y z`, a cancellation of about `z^3` that the
/// closed form (composed in `ln lambda`) does not make.
fn fourth_order_pass_is_the_closed_form(count: Count, eta: f64, d4_tolerance: f64) {
    let population = population(count);
    let subject = &population.subjects[0];
    let plan = plan(count);
    let (value, g, h, t, q4) = closed_form(count, eta);
    // The joint coordinate is [ln CL, ln V, (ln SIGMA_LOG or ln ALPHA,) eta].
    let index = |i: usize| match (count, i) {
        (Count::LogNormal | Count::NegativeBinomial, 2) => 3,
        _ => i,
    };
    let dual = conditional_nll_joint_higher_order_derivatives(
        &plan,
        subject,
        &[eta],
        GradingPolicy::Dense,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let what = |order: &str| format!("{order} ({})", count.name());
    close(dual.value, value, value.abs(), &what("value"));
    for i in 0..3 {
        close(dual.d1[index(i)], g[i], g[i].abs(), &what("d1"));
        for j in 0..3 {
            close(
                dual.d2[index(i)][index(j)],
                h[i][j],
                h[i][j].abs(),
                &what("d2"),
            );
            for k in 0..3 {
                close(
                    dual.d3[[index(i), index(j), index(k)]],
                    t[i][j][k],
                    t[i][j][k].abs(),
                    &what("d3"),
                );
                for m in 0..3 {
                    // At the tiny rate `z` is about 370, a cancellation of about `z^3 = 5e7`:
                    // the fourth order holds about eight digits there.
                    let want = q4[((i * 3 + j) * 3 + k) * 3 + m];
                    close_to(
                        dual.d4[[index(i), index(j), index(k), index(m)]],
                        want,
                        want.abs(),
                        d4_tolerance,
                        &what("d4"),
                    );
                }
            }
        }
    }
}

// Issue #357: a prediction below `f64`'s range.
//
// At `eta` such that the last record's rate is `1e-400`, the plain pass's prediction is `0` and a
// likelihood that reads its logarithm refused the record. The value pass and the joint
// second-order pass now run the subject again over the log-space carrier and score it there; the
// same closed form holds them (it composes in `ln lambda`, so it never forms the rate).

/// The random effect at which the last record's rate is `1e-400`.
fn underflow_eta() -> f64 {
    let z = ln(DOSE / V) + 400.0 * ln(10.0);
    ln(z / (TIMES[5] * CL / V))
}

#[test]
fn a_prediction_below_the_range_is_scored_in_log_space_on_the_value_and_joint_passes() {
    let eta = underflow_eta();
    let solver = GenericOdeSolverPolicy::default();
    for count in [Count::Poisson, Count::NegativeBinomial, Count::LogNormal] {
        let population = population(count);
        let subject = &population.subjects[0];
        let plan = plan(count);
        // What the plain pass computes, and why it refused the record.
        let predictions = simulate_subject(&plan, subject, &[eta], solver).unwrap();
        assert_eq!(predictions.last().unwrap().prediction, 0.0);
        let (value, g, h, _, _) = closed_form(count, eta);
        let what = |name: &str| format!("{name} ({})", count.name());
        let value_pass = observation_nll_at_eta(&plan, subject, &[eta], solver)
            .unwrap_or_else(|e| panic!("{}: {e}", what("value pass")));
        close(value_pass, value, value.abs(), &what("value pass"));
        let (term, gradient, hessian) =
            observation_nll_joint_gradient_hessian(&plan, subject, &[eta], solver)
                .unwrap_or_else(|e| panic!("{}: {e}", what("joint pass")));
        close(term, value, value.abs(), &what("joint value"));
        let index = |i: usize| match (count, i) {
            (Count::NegativeBinomial | Count::LogNormal, 2) => 3,
            _ => i,
        };
        for i in 0..3 {
            close(gradient[index(i)], g[i], g[i].abs(), &what("gradient"));
            for j in 0..3 {
                close(
                    hessian[index(i)][index(j)],
                    h[i][j],
                    h[i][j].abs(),
                    &what("hessian"),
                );
            }
        }
        for row in &hessian {
            assert!(row.iter().all(|x| x.is_finite()), "{hessian:?}");
        }
        // With the prior, and through the lane passes' per-subject fallback.
        let (objective, prior_gradient, prior_hessian) =
            mantra_engine::conditional_nll_joint_gradient_hessian(&plan, subject, &[eta], solver)
                .unwrap();
        let prior = 0.5 * eta * eta / OMEGA + 0.5 * ln(2.0 * std::f64::consts::PI * OMEGA);
        close(objective, value + prior, value.abs(), &what("objective"));
        let e = index(2);
        close(
            prior_gradient[e],
            g[2] + eta / OMEGA,
            g[2].abs(),
            &what("eta gradient"),
        );
        close(
            prior_hessian[e][e],
            h[2][2] + 1.0 / OMEGA,
            h[2][2].abs(),
            &what("eta hessian"),
        );
        let (lanes, _) = mantra_engine::lane_passes::observation_nll_joint_gradient_hessians_at(
            &plan,
            subject,
            &[&[eta], &[0.1]],
            2,
            solver,
        );
        let in_lanes = lanes[0].as_ref().unwrap();
        assert_eq!(in_lanes.0.to_bits(), term.to_bits(), "{}", what("lanes"));
        // The conditional-mode search's eta-only pass (issue #357's second slice), with the prior.
        let (mode_value, mode_gradient, mode_hessian) =
            conditional_nll_gradient_hessian(&plan, subject, &[eta], solver)
                .unwrap_or_else(|e| panic!("{}: {e}", what("mode pass")));
        close(mode_value, value + prior, value.abs(), &what("mode value"));
        close(
            mode_gradient[0],
            g[2] + eta / OMEGA,
            g[2].abs(),
            &what("mode gradient"),
        );
        close(
            mode_hessian[0][0],
            h[2][2] + 1.0 / OMEGA,
            h[2][2].abs(),
            &what("mode hessian"),
        );
    }
}

/// A subject whose plain mode pass succeeds takes it, bit for bit: the rerun runs only where the
/// pass failed.
#[test]
fn a_subject_inside_the_range_takes_the_plain_mode_pass() {
    let solver = GenericOdeSolverPolicy::default();
    let population = population(Count::Poisson);
    let subject = &population.subjects[0];
    let plan = plan(Count::Poisson);
    let (value, gradient, hessian) =
        conditional_nll_gradient_hessian(&plan, subject, &[0.3], solver).unwrap();
    let (_, joint_gradient, joint_hessian) =
        mantra_engine::conditional_nll_joint_gradient_hessian(&plan, subject, &[0.3], solver)
            .unwrap();
    let objective = observation_nll_at_eta(&plan, subject, &[0.3], solver).unwrap()
        + 0.5 * 0.3 * 0.3 / OMEGA
        + 0.5 * ln(2.0 * std::f64::consts::PI * OMEGA);
    close(value, objective, objective.abs(), "value");
    let e = joint_gradient.len() - 1;
    close(gradient[0], joint_gradient[e], 1.0, "gradient");
    close(hessian[0][0], joint_hessian[e][e], 1.0, "hessian");
}

/// The joint pass through fourth order (issue #357's third slice): at a rate of `1e-400` the
/// subject is taken again over the log-space carrier and every record term composed to fourth
/// order in its prediction's binary units, held to the closed form in `ln lambda` for a custom
/// likelihood (Poisson, negative binomial) and the built-in log-normal. `z` is about 920 there, so
/// the fourth order's cancellation is about `z^3 = 8e8` and it holds about seven digits.
#[test]
fn the_fourth_order_pass_scores_a_prediction_below_the_range() {
    let eta = underflow_eta();
    for count in [Count::Poisson, Count::NegativeBinomial, Count::LogNormal] {
        let population = population(count);
        let subject = &population.subjects[0];
        let predictions = simulate_subject(
            &plan(count),
            subject,
            &[eta],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(predictions.last().unwrap().prediction, 0.0);
        fourth_order_pass_is_the_closed_form(count, eta, 1e-6);
    }
}

/// The third-order pass takes the same rerun, and agrees with the fourth-order pass through third
/// order.
#[test]
fn the_third_order_pass_scores_a_prediction_below_the_range() {
    let eta = underflow_eta();
    let solver = GenericOdeSolverPolicy::default();
    let population = population(Count::Poisson);
    let subject = &population.subjects[0];
    let plan = plan(Count::Poisson);
    let fourth = conditional_nll_joint_higher_order_derivatives(
        &plan,
        subject,
        &[eta],
        GradingPolicy::Dense,
        solver,
    )
    .unwrap();
    let third = mantra_engine::conditional_nll_joint_third_order_derivatives(
        &plan,
        subject,
        &[eta],
        GradingPolicy::Dense,
        solver,
    )
    .unwrap();
    close(third.value, fourth.value, fourth.value.abs(), "value");
    for i in 0..3 {
        close(third.d1[i], fourth.d1[i], fourth.d1[i].abs(), "d1");
        for j in 0..3 {
            close(third.d2[i][j], fourth.d2[i][j], fourth.d2[i][j].abs(), "d2");
            for k in 0..3 {
                let want = fourth.d3[[i, j, k]];
                close(third.d3[[i, j, k]], want, want.abs(), "d3");
            }
        }
    }
}

/// A two-compartment IV bolus whose clearances both carry the random effect, so that both
/// exponents grow with it: the analytical `mammillary_linear` kernel at a rate of about `1e-400`,
/// against `ln C = ln(D/V) - beta t + ln((k21 - beta) + (alpha - k21) e^(-(alpha - beta) t))
/// - ln(alpha - beta)` with `alpha, beta` the roots of `s^2 - (k10 + k12 + k21) s + k10 k21`.
#[test]
fn the_analytical_mammillary_kernel_scores_a_prediction_below_the_range() {
    const Q: f64 = 1.5;
    const V2: f64 = 20.0;
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "issue-357-mammillary",
            "parameters": [
                {"id": "CL", "value": CL, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "Q", "value": Q, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V2", "value": V2, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[OMEGA]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA"}}]}},
                {"id": "Q_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "Q"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
                {"id": "V2_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V2"}}
            ],
            "components": [{"kind": "mammillary_linear", "id": "PK",
                "dosing": {"mode": "direct", "route": "iv_bolus"},
                "central_clearance": "CL_i", "central_volume": "V_i",
                "peripherals": [{"clearance": "Q_i", "volume": "V2_i"}]}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                "likelihood": {"kind": "poisson"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    let plan = load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let population = population(Count::Poisson);
    let subject = &population.subjects[0];
    let solver = GenericOdeSolverPolicy::default();
    let closed = |eta: f64| -> f64 {
        let scale = exp(eta);
        let (k10, k12, k21) = (CL * scale / V, Q * scale / V, Q * scale / V2);
        let sum = k10 + k12 + k21;
        let root = (sum * sum - 4.0 * k10 * k21).sqrt();
        let (alpha, beta) = ((sum + root) / 2.0, (sum - root) / 2.0);
        TIMES
            .iter()
            .zip(COUNTS)
            .map(|(&t, y)| {
                let log_rate = ln(DOSE / V) - beta * t
                    + ln((k21 - beta) + (alpha - k21) * exp(-(alpha - beta) * t))
                    - ln(alpha - beta);
                exp(log_rate) - y * log_rate
                    + mantra_reference::likelihood::reference_ln_gamma(y + 1.0)
            })
            .sum()
    };
    let eta = 8.0;
    let predictions = simulate_subject(&plan, subject, &[eta], solver).unwrap();
    assert_eq!(predictions.last().unwrap().prediction, 0.0);
    let value = closed(eta);
    let value_pass = observation_nll_at_eta(&plan, subject, &[eta], solver).unwrap();
    close(value_pass, value, value.abs(), "mammillary value pass");
    let (term, gradient, hessian) =
        observation_nll_joint_gradient_hessian(&plan, subject, &[eta], solver).unwrap();
    close(term, value, value.abs(), "mammillary joint value");
    // The eta entries against central differences of the closed form.
    let (h1, h2) = (1e-5, 1e-3);
    let d1 = (closed(eta + h1) - closed(eta - h1)) / (2.0 * h1);
    let d2 = (closed(eta + h2) - 2.0 * value + closed(eta - h2)) / (h2 * h2);
    let e = gradient.len() - 1;
    close_to(gradient[e], d1, d1.abs(), 1e-7, "mammillary eta gradient");
    close_to(hessian[e][e], d2, d2.abs(), 1e-5, "mammillary eta hessian");
    // The conditional-mode search's pass (issue #357's second slice) agrees with the joint pass's
    // eta block, the prior added.
    let (mode_value, mode_gradient, mode_hessian) =
        conditional_nll_gradient_hessian(&plan, subject, &[eta], solver).unwrap();
    let prior = 0.5 * eta * eta / OMEGA + 0.5 * ln(2.0 * std::f64::consts::PI * OMEGA);
    close(
        mode_value,
        value + prior,
        value.abs(),
        "mammillary mode value",
    );
    close(
        mode_gradient[0],
        gradient[e] + eta / OMEGA,
        gradient[e].abs(),
        "mammillary mode gradient",
    );
    close(
        mode_hessian[0][0],
        hessian[e][e] + 1.0 / OMEGA,
        hessian[e][e].abs(),
        "mammillary mode hessian",
    );
    // The fourth-order pass (issue #357's third slice): its eta block through second order is the
    // joint pass's, and its third-order eta entry the central difference of the joint pass's
    // eta Hessian, which the joint pass computes in the same units.
    let dual = conditional_nll_joint_higher_order_derivatives(
        &plan,
        subject,
        &[eta],
        GradingPolicy::Dense,
        solver,
    )
    .unwrap();
    close(
        dual.value,
        term,
        term.abs(),
        "mammillary fourth-order value",
    );
    close(
        dual.d1[e],
        gradient[e],
        gradient[e].abs(),
        "mammillary fourth-order gradient",
    );
    close(
        dual.d2[e][e],
        hessian[e][e],
        hessian[e][e].abs(),
        "mammillary fourth-order hessian",
    );
    let eta_hessian = |eta: f64| {
        let (_, _, hessian) =
            observation_nll_joint_gradient_hessian(&plan, subject, &[eta], solver).unwrap();
        hessian[e][e]
    };
    let h3 = 1e-4;
    let d3 = (eta_hessian(eta + h3) - eta_hessian(eta - h3)) / (2.0 * h3);
    close_to(
        dual.d3[[e, e, e]],
        d3,
        d3.abs(),
        1e-6,
        "mammillary third-order eta entry",
    );
    assert!(dual.d4[[e, e, e, e]].is_finite());
    // The third-order pass takes the same rerun on the mammillary kernel, its rows truncated to
    // third order, and agrees with the fourth-order pass through third order.
    let third = mantra_engine::conditional_nll_joint_third_order_derivatives(
        &plan,
        subject,
        &[eta],
        GradingPolicy::Dense,
        solver,
    )
    .unwrap();
    close(
        third.value,
        dual.value,
        dual.value.abs(),
        "mammillary third-order value",
    );
    let n = dual.d1.len();
    for i in 0..n {
        close(third.d1[i], dual.d1[i], dual.d1[i].abs(), "mammillary d1");
        for j in 0..n {
            close(
                third.d2[i][j],
                dual.d2[i][j],
                dual.d2[i][j].abs(),
                "mammillary d2",
            );
            for k in 0..n {
                let want = dual.d3[[i, j, k]];
                close(third.d3[[i, j, k]], want, want.abs(), "mammillary d3");
            }
        }
    }
}
