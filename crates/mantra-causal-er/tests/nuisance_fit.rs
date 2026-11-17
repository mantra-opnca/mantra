//! Nuisance-model fitting: exact derivatives against finite differences, the expected information
//! against its defining identities, and recovery of known parameters from simulated rows.

use mantra_causal_er::nuisance::fit::{fit, totals, FitMetric, Model, NuisanceRow};
use mantra_causal_er::{NuisanceCovariance, NuisanceModel};
use mantra_engine::rng::KeyedRng;
use mantra_types::math;
use mantra_types::ReductionOrder;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

const ORDER: ReductionOrder = ReductionOrder::OrderedLeftFold;

fn logistic() -> Model {
    let model: NuisanceModel = serde_json::from_value(json!({
        "parameters": [
            {"id": "A0", "chart": "real", "start": 0.0},
            {"id": "AE", "chart": "real", "start": 0.0}
        ],
        "family": {"kind": "bernoulli_logit"},
        "predictor": {"op": "add", "args": [{"op": "fixed", "id": "A0"},
            {"op": "multiply", "args": [{"op": "fixed", "id": "AE"}, {"op": "covariate", "id": "x"}]}]}
    }))
    .unwrap();
    Model::new("hazard", &model, &BTreeSet::from(["x".to_string()])).unwrap()
}

fn indirect_response() -> Model {
    let model: NuisanceModel = serde_json::from_value(json!({
        "parameters": [
            {"id": "KB", "chart": "log_positive", "start": 0.5},
            {"id": "IE50", "chart": "log_positive", "start": 1.0},
            {"id": "SIGMA_B", "chart": "log_positive", "start": 0.5}
        ],
        "family": {"kind": "normal", "error": {"kind": "proportional_normal", "sigma_prop": "SIGMA_B"}},
        "predictor": {"op": "add", "args": [
            {"op": "multiply", "args": [
                {"op": "subtract", "left": {"op": "constant", "value": 1.0},
                 "right": {"op": "exp", "arg": {"op": "negate", "arg": {"op": "fixed", "id": "KB"}}}},
                {"op": "divide", "numerator": {"op": "covariate", "id": "b0"},
                 "denominator": {"op": "add", "args": [{"op": "constant", "value": 1.0},
                    {"op": "divide", "numerator": {"op": "covariate", "id": "x"},
                     "denominator": {"op": "fixed", "id": "IE50"}}]}}]},
            {"op": "multiply", "args": [
                {"op": "exp", "arg": {"op": "negate", "arg": {"op": "fixed", "id": "KB"}}},
                {"op": "covariate", "id": "b"}]}]}
    }))
    .unwrap();
    Model::new(
        "transition",
        &model,
        &BTreeSet::from(["x".into(), "b".into(), "b0".into()]),
    )
    .unwrap()
}

fn features(rng: &mut KeyedRng) -> BTreeMap<String, f64> {
    BTreeMap::from([
        ("x".to_string(), 3.0 * rng.sample_uniform()),
        ("b".to_string(), 0.3 + rng.sample_uniform()),
        ("b0".to_string(), 0.5 + rng.sample_uniform()),
    ])
}

fn simulate(model: &Model, theta: &[f64], n: usize) -> Vec<NuisanceRow> {
    let mut rng = KeyedRng::new(11, None, 0, "rows", "nuisance_fit_test");
    (0..n)
        .map(|i| {
            let f = features(&mut rng);
            let location = model.predictor.value(theta, &f).unwrap();
            let response = match model.family.family {
                mantra_causal_er::NuisanceFamily::BernoulliLogit => f64::from(u8::from(
                    rng.sample_uniform() < 1.0 / (1.0 + math::exp(-location)),
                )),
                _ => location + theta[2] * location.abs() * rng.sample_standard_normal(),
            };
            NuisanceRow {
                subject: i / 5,
                features: f,
                response,
                weight: 1.0,
            }
        })
        .collect()
}

fn finite_difference_check(model: &Model, theta: &[f64], rows: &[NuisanceRow]) {
    let t = totals(model, theta, rows, ORDER).unwrap();
    for i in 0..theta.len() {
        let h = 1e-6 * theta[i].abs().max(1.0);
        let shifted = |s: f64| {
            let mut x = theta.to_vec();
            x[i] += s;
            totals(model, &x, rows, ORDER).unwrap()
        };
        let (plus, minus) = (shifted(h), shifted(-h));
        let g = (plus.value - minus.value) / (2.0 * h);
        assert!(
            (g - t.gradient[i]).abs() < 1e-5 * (1.0 + g.abs()),
            "gradient {i}: {g} vs {}",
            t.gradient[i]
        );
        for j in 0..theta.len() {
            let hij = (plus.gradient[j] - minus.gradient[j]) / (2.0 * h);
            assert!(
                (hij - t.hessian[i][j]).abs() < 1e-5 * (1.0 + hij.abs()),
                "hessian {i},{j}: {hij} vs {}",
                t.hessian[i][j]
            );
        }
    }
}

#[test]
fn the_derivatives_are_exact_to_finite_differences_for_both_families() {
    let logistic = logistic();
    finite_difference_check(
        &logistic,
        &[-0.7, 0.9],
        &simulate(&logistic, &[-0.7, 0.9], 200),
    );
    let transition = indirect_response();
    let theta = [0.3, 1.4, 0.2];
    finite_difference_check(
        &transition,
        &[0.4, 1.1, 0.25],
        &simulate(&transition, &theta, 200),
    );
}

#[test]
fn the_logistic_expected_information_is_its_observed_hessian() {
    // The canonical link: the observed Hessian does not depend on the responses and equals the
    // Fisher information exactly. A wrong Fisher weight fails here.
    let model = logistic();
    let rows = simulate(&model, &[-0.7, 0.9], 300);
    let t = totals(&model, &[0.2, -0.4], &rows, ORDER).unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert!(
                (t.fisher[i][j] - t.hessian[i][j]).abs() < 1e-10 * t.hessian[i][j].abs().max(1.0)
            );
        }
    }
}

#[test]
fn the_gaussian_expected_information_is_the_mean_observed_hessian_over_responses() {
    // E[H] over the responses at fixed features is the Fisher information: average the observed
    // Hessian over many response draws at the same rows.
    let model = indirect_response();
    let theta = [0.3, 1.4, 0.2];
    let base = simulate(&model, &theta, 50);
    let reference = totals(&model, &theta, &base, ORDER).unwrap().fisher;
    let mut rng = KeyedRng::new(5, None, 0, "responses", "nuisance_fit_test");
    let draws = 4000;
    let mut mean = vec![vec![0.0; 3]; 3];
    for _ in 0..draws {
        let rows: Vec<NuisanceRow> = base
            .iter()
            .map(|r| {
                let mu = model.predictor.value(&theta, &r.features).unwrap();
                NuisanceRow {
                    response: mu + theta[2] * mu.abs() * rng.sample_standard_normal(),
                    ..r.clone()
                }
            })
            .collect();
        let h = totals(&model, &theta, &rows, ORDER).unwrap().hessian;
        for i in 0..3 {
            for j in 0..3 {
                mean[i][j] += h[i][j] / draws as f64;
            }
        }
    }
    for i in 0..3 {
        assert!(
            (mean[i][i] - reference[i][i]).abs() < 0.03 * reference[i][i],
            "{i}: {} vs {}",
            mean[i][i],
            reference[i][i]
        );
    }
}

#[test]
fn known_parameters_are_recovered_within_their_model_based_standard_errors() {
    for (model, truth) in [
        (logistic(), vec![-0.7, 0.9]),
        (indirect_response(), vec![0.3, 1.4, 0.2]),
    ] {
        let rows = simulate(&model, &truth, 3000);
        // The observed Hessian is no metric where it is indefinite (away from the optimum); the trust
        // region refuses it there, which issue #281's gate 1 records rather than this test.
        for metric in [FitMetric::ExpectedInformation, FitMetric::Euclidean] {
            let fitted = fit(&model, &rows, ORDER, metric, 200).unwrap();
            assert!(
                fitted.report.converged,
                "{} under {metric:?}: {}",
                model.role, fitted.report.stop
            );
            let NuisanceCovariance::Available {
                model_based,
                cluster_sandwich,
            } = &fitted.report.covariance
            else {
                panic!("{} has full rank", model.role)
            };
            assert!(cluster_sandwich.is_some());
            for (i, t) in truth.iter().enumerate() {
                let se = model_based[i][i].sqrt();
                assert!(
                    (fitted.theta[i] - t).abs() < 4.0 * se,
                    "{} {i}: {} vs {t} (se {se})",
                    model.role,
                    fitted.theta[i]
                );
            }
        }
    }
}
