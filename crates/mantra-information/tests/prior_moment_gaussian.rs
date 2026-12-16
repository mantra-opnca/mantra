//! `PriorMomentGaussianContinuous` (issue #222, research pilot): the Gaussian law with the
//! observed records' prior moments under a fixed product Gauss-Hermite rule.
//!
//! The gates the pilot declares: on a linear model with an additive residual the moments are exact
//! and the law is the first-order law; the value is the independent reference's
//! (`mantra_reference::prior_moment`, its own rule, factor and solve), which a plausible wrong law
//! (the zero-centred mean) misses; the score is the gradient of the value on every block, Omega
//! included; the Fisher is the Gaussian law's information assembled from the reference's moments
//! by central differences; the rule is the closed form for an exponential effect; the result is
//! thread-invariant; and every out-of-scope plan is refused by name.

use mantra_data::{compile_events, load_event_document, SegmentedPopulation};
use mantra_engine::PredictionRecordState;
use mantra_information::first_order_gaussian::{gaussian_law_evaluation, GaussianLaw};
use mantra_information::linearization::LinearizationPoint;
use mantra_information::prior_moment_gaussian::PriorMomentRule;
use mantra_information::{FirstOrderEvaluation, FirstOrderInformationVariant, FirstOrderWant};
use mantra_manifolds::covariance_chart::CovarianceChart;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_reference::prior_moment::{prior_moment_gaussian_nll, prior_moments, MomentVariant};
use mantra_types::math;
use serde_json::Value;

const ORAL_EVENTS: &[u8] =
    include_bytes!("../../../validation/design_information/fixtures/oral.events.json");

fn load(model: &[u8], events: &[u8]) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(model)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events = load_event_document(events).unwrap();
    (plan, compile_events(&events.document.records).unwrap())
}

/// The linear mixed model of the design studies: `f` affine in eta, additive residual.
fn lmm() -> (ExecutableModelPlan, SegmentedPopulation) {
    load(
        include_bytes!("../../../validation/design_information/fixtures/lmm.model.json"),
        include_bytes!("../../../validation/design_information/fixtures/lmm.events.json"),
    )
}

/// The oral one-compartment model of the design studies (three effects, a dense Omega block) with
/// its combined residual replaced by an additive one: nonlinear in eta.
fn oral_additive() -> (ExecutableModelPlan, SegmentedPopulation) {
    let mut model: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/design_information/fixtures/oral_combined.model.json"
    ))
    .unwrap();
    let sm = &mut model["scientific_model"];
    sm["endpoints"][0]["likelihood"] =
        serde_json::json!({"kind": "additive_normal", "sigma_add": "SIGMA_ADD"});
    sm["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["id"] != "SIGMA_PROP");
    load(&serde_json::to_vec(&model).unwrap(), ORAL_EVENTS)
}

fn evaluate(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    law: GaussianLaw,
    want: FirstOrderWant,
) -> FirstOrderEvaluation {
    gaussian_law_evaluation(
        plan,
        population,
        law,
        FirstOrderInformationVariant::Full,
        want,
        &RuntimePolicy::default(),
    )
    .unwrap()
}

fn prior(points: u8) -> GaussianLaw {
    GaussianLaw::PriorMoment(PriorMomentRule::new(points).unwrap())
}

fn coordinates(plan: &ExecutableModelPlan) -> Vec<f64> {
    let mut x = plan.free_fixed_coordinates();
    x.extend(plan.free_residual_log_coordinates());
    x.extend(
        plan.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    x
}

fn at(plan: &ExecutableModelPlan, x: &[f64]) -> ExecutableModelPlan {
    let p = plan.free_fixed_coordinates().len();
    let r = plan.free_residual_log_coordinates().len();
    plan.with_free_fixed_coordinates(&x[..p])
        .unwrap()
        .with_free_residual_log_coordinates(&x[p..p + r])
        .unwrap()
        .with_free_omega_coordinates(&x[p + r..])
        .unwrap()
}

fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1.0)
}

/// The observed records of a subject and its predictions as a function of eta, for the reference.
struct Records {
    observations: Vec<f64>,
    residual_variance: Vec<f64>,
}

fn records(plan: &ExecutableModelPlan, subject: &mantra_data::SubjectEvents) -> Records {
    let predictions = mantra_engine::simulate_subject(
        plan,
        subject,
        &vec![0.0; plan.eta_dimension()],
        RuntimePolicy::default().generic_ode_solver,
    )
    .unwrap();
    let observed: Vec<_> = predictions
        .iter()
        .filter(|p| p.record_state == PredictionRecordState::Observed)
        .collect();
    Records {
        observations: observed.iter().map(|p| p.observation.unwrap()).collect(),
        residual_variance: observed
            .iter()
            .map(|p| plan.endpoint_residual(p.endpoint).variance(0.0, None))
            .collect(),
    }
}

fn predict<'a>(
    plan: &'a ExecutableModelPlan,
    subject: &mantra_data::SubjectEvents,
) -> impl Fn(&[f64]) -> Vec<f64> + 'a {
    let subject = subject.clone();
    move |eta: &[f64]| {
        mantra_engine::simulate_subject(
            plan,
            &subject,
            eta,
            RuntimePolicy::default().generic_ode_solver,
        )
        .unwrap()
        .into_iter()
        .filter(|p| p.record_state == PredictionRecordState::Observed)
        .map(|p| p.prediction)
        .collect()
    }
}

#[test]
fn on_a_linear_model_the_law_is_the_first_order_law() {
    let (plan, population) = lmm();
    let fo = evaluate(
        &plan,
        &population,
        GaussianLaw::Linearized(LinearizationPoint::Zero),
        FirstOrderWant::ValueScoreFisher,
    );
    for points in [3, 5] {
        let law = evaluate(
            &plan,
            &population,
            prior(points),
            FirstOrderWant::ValueScoreFisher,
        );
        assert_eq!(
            law.declaration.objective_name,
            "PriorMomentGaussianContinuous"
        );
        // The moments are exact for an affine f under either rule; the summation orders differ,
        // so agreement is to rounding, not bit for bit.
        let (a, b) = (law.value.unwrap(), fo.value.unwrap());
        assert!(relative(a, b) < 1e-12, "{points}: {a} vs {b}");
        for (x, y) in law.score.unwrap().iter().zip(fo.score.as_ref().unwrap()) {
            assert!(
                (x - y).abs() < 1e-9 * y.abs().max(1.0),
                "{points}: {x} vs {y}"
            );
        }
        let (fa, fb) = (
            law.fisher.unwrap().values,
            fo.fisher.as_ref().unwrap().values.clone(),
        );
        for (ra, rb) in fa.iter().zip(&fb) {
            for (x, y) in ra.iter().zip(rb) {
                assert!(
                    (x - y).abs() < 1e-9 * y.abs().max(1.0),
                    "{points}: {x} vs {y}"
                );
            }
        }
    }
}

#[test]
fn the_value_is_the_independent_reference_and_the_unshifted_mean_misses_it() {
    let (plan, population) = oral_additive();
    let omega = plan.omega.clone();
    for points in [3u8, 5] {
        let law = evaluate(&plan, &population, prior(points), FirstOrderWant::Value);
        let mut reference = 0.0;
        let mut wrong = 0.0;
        for subject in &population.subjects {
            let r = records(&plan, subject);
            let f = predict(&plan, subject);
            reference += prior_moment_gaussian_nll(
                &r.observations,
                &f,
                &r.residual_variance,
                &omega,
                points as usize,
                MomentVariant::Correct,
            )
            .unwrap();
            wrong += prior_moment_gaussian_nll(
                &r.observations,
                &f,
                &r.residual_variance,
                &omega,
                points as usize,
                MomentVariant::UnshiftedMean,
            )
            .unwrap();
        }
        let value = law.value.unwrap();
        assert!(
            relative(value, reference) < 1e-10,
            "{points}: {value} vs {reference}"
        );
        assert!(
            (value - wrong).abs() > 1e-2,
            "{points}: the wrong law is {wrong}"
        );
    }
}

#[test]
fn the_score_is_the_gradient_of_the_value_on_every_block() {
    let (plan, population) = oral_additive();
    let law = evaluate(
        &plan,
        &population,
        prior(3),
        FirstOrderWant::ValueScoreFisher,
    );
    let score = law.score.unwrap();
    let x = coordinates(&plan);
    assert_eq!(score.len(), x.len());
    let value = |x: &[f64]| {
        evaluate(&at(&plan, x), &population, prior(3), FirstOrderWant::Value)
            .value
            .unwrap()
    };
    let h = 1e-5;
    for a in 0..x.len() {
        let (mut up, mut down) = (x.clone(), x.clone());
        up[a] += h;
        down[a] -= h;
        let fd = (value(&up) - value(&down)) / (2.0 * h);
        assert!(
            (score[a] - fd).abs() <= 1e-6 * fd.abs().max(1.0),
            "d/d{}: {} vs {fd}",
            law.layout.parameters[a],
            score[a]
        );
    }
}

/// The Fisher information of `N(m, V)`, `dm' V^-1 dm + 1/2 tr(V^-1 dV V^-1 dV)`, assembled from
/// the reference's moments differentiated by central differences.
#[test]
fn the_fisher_is_the_laws_information_from_the_reference_moments() {
    let (plan, population) = oral_additive();
    let law = evaluate(
        &plan,
        &population,
        prior(3),
        FirstOrderWant::ValueScoreFisher,
    );
    let fisher = law.fisher.unwrap().values;
    let x = coordinates(&plan);
    let d = x.len();
    let h = 1e-5;
    let mut expected = vec![vec![0.0; d]; d];
    for subject in &population.subjects {
        let moments = |x: &[f64]| {
            let plan = at(&plan, x);
            let r = records(&plan, subject);
            let f = predict(&plan, subject);
            prior_moments(&f, &r.residual_variance, &plan.omega.clone(), 3).unwrap()
        };
        let (_, v) = moments(&x);
        let n = v.len();
        let inverse = invert(&v);
        let derivatives: Vec<(Vec<f64>, Vec<Vec<f64>>)> = (0..d)
            .map(|a| {
                let (mut up, mut down) = (x.clone(), x.clone());
                up[a] += h;
                down[a] -= h;
                let ((mu, vu), (md, vd)) = (moments(&up), moments(&down));
                (
                    (0..n).map(|i| (mu[i] - md[i]) / (2.0 * h)).collect(),
                    (0..n)
                        .map(|i| (0..n).map(|k| (vu[i][k] - vd[i][k]) / (2.0 * h)).collect())
                        .collect(),
                )
            })
            .collect();
        let product = |a: &[Vec<f64>], b: &[Vec<f64>]| -> Vec<Vec<f64>> {
            (0..n)
                .map(|i| {
                    (0..n)
                        .map(|k| (0..n).map(|j| a[i][j] * b[j][k]).sum())
                        .collect()
                })
                .collect()
        };
        let scored: Vec<Vec<Vec<f64>>> = derivatives
            .iter()
            .map(|(_, dv)| product(&inverse, dv))
            .collect();
        for a in 0..d {
            for b in 0..d {
                let (da, db) = (&derivatives[a].0, &derivatives[b].0);
                let mean: f64 = (0..n)
                    .map(|i| (0..n).map(|k| da[i] * inverse[i][k] * db[k]).sum::<f64>())
                    .sum();
                let trace: f64 = (0..n)
                    .map(|i| {
                        (0..n)
                            .map(|k| scored[a][i][k] * scored[b][k][i])
                            .sum::<f64>()
                    })
                    .sum();
                expected[a][b] += mean + 0.5 * trace;
            }
        }
    }
    for a in 0..d {
        for b in 0..d {
            let scale = (expected[a][a] * expected[b][b]).sqrt().max(1.0);
            assert!(
                (fisher[a][b] - expected[a][b]).abs() < 1e-5 * scale,
                "F[{a}][{b}]: {} vs {}",
                fisher[a][b],
                expected[a][b]
            );
        }
    }
}

fn invert(m: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = m.len();
    let mut a: Vec<Vec<f64>> = m
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut r = row.clone();
            r.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
            r
        })
        .collect();
    for c in 0..n {
        let pivot = (c..n)
            .max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))
            .unwrap();
        a.swap(c, pivot);
        let p = a[c][c];
        for v in a[c].iter_mut() {
            *v /= p;
        }
        for r in 0..n {
            if r != c {
                let factor = a[r][c];
                let row = a[c].clone();
                for (v, w) in a[r].iter_mut().zip(row) {
                    *v -= factor * w;
                }
            }
        }
    }
    a.into_iter().map(|row| row[n..].to_vec()).collect()
}

/// For one record whose prediction is `c e^eta`, the law's value is the Gaussian density with the
/// rule's closed-form moments: `m = c (2/3 + (e^s + e^-s)/6)`, `s = sqrt(3 w)`, and its variance.
#[test]
fn the_three_point_rule_is_the_closed_form_for_an_exponential_effect() {
    let (c, omega, sigma, y) = (5.0_f64, 0.2_f64, 0.3_f64, 6.1_f64);
    let model = serde_json::json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "exponential-effect",
            "parameters": [
                {"id": "V", "value": 100.0 / c, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "CL", "value": 1e-9, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": sigma, "unit": {"symbol": "mg/L"}, "domain": "positive", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[omega]]}],
            "individual_parameters": [
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "V"},
                    {"op": "exp", "arg": {"op": "negate", "arg": {"op": "random_effect", "id": "ETA"}}}]}},
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "fixed", "id": "CL"}}
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "clearance": "CL_i",
                            "volume": "V_i", "administration": "iv_bolus"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}]
        }
    });
    let events = serde_json::json!({
        "schema_version": "mantra.events/v1alpha5",
        "records": [
            {"subject": "s", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
             "administration": "iv", "amount": 100.0},
            {"subject": "s", "time": 1e-6, "order": null, "source_row": 1, "kind": "observation", "value": y}
        ]
    });
    let (plan, population) = load(
        &serde_json::to_vec(&model).unwrap(),
        &serde_json::to_vec(&events).unwrap(),
    );
    let s = (3.0 * omega).sqrt();
    let mean = c * (2.0 / 3.0 + (math::exp(s) + math::exp(-s)) / 6.0);
    let second = c * c * (2.0 / 3.0 + (math::exp(2.0 * s) + math::exp(-2.0 * s)) / 6.0);
    let variance = second - mean * mean + sigma * sigma;
    let expected = 0.5
        * (math::ln(2.0 * std::f64::consts::PI)
            + math::ln(variance)
            + (y - mean).powi(2) / variance);
    let value = evaluate(&plan, &population, prior(3), FirstOrderWant::Value)
        .value
        .unwrap();
    // The bolus decays over 1e-6 h at a clearance of 1e-9: a relative 1e-14 in the prediction.
    assert!(relative(value, expected) < 1e-10, "{value} vs {expected}");
    // Five points are closer to the exact moments than three.
    let exact_mean = c * math::exp(omega / 2.0);
    let exact_variance = c * c * (math::exp(2.0 * omega) - math::exp(omega)) + sigma * sigma;
    let exact = 0.5
        * (math::ln(2.0 * std::f64::consts::PI)
            + math::ln(exact_variance)
            + (y - exact_mean).powi(2) / exact_variance);
    let five = evaluate(&plan, &population, prior(5), FirstOrderWant::Value)
        .value
        .unwrap();
    assert!(
        (five - exact).abs() < (value - exact).abs(),
        "{five} {value} {exact}"
    );
}

#[test]
fn a_nearly_singular_omega_still_gives_an_exact_score() {
    let (plan, population) = oral_additive();
    // Shrink the second effect's conditional variance to 1e-8 of its value: a near-collapsed pivot.
    let mut omega = plan.omega.clone();
    omega[1][1] = omega[1][0] * omega[1][0] / omega[0][0] + 1e-8 * omega[1][1];
    let mut document: Value = serde_json::to_value(&plan.model).unwrap();
    document["random_effects"][0]["covariance"] = serde_json::to_value(&omega).unwrap();
    let model: mantra_model::ScientificModel = serde_json::from_value(document).unwrap();
    let plan = model.compile().unwrap();
    let law = evaluate(
        &plan,
        &population,
        prior(3),
        FirstOrderWant::ValueScoreFisher,
    );
    let x = coordinates(&plan);
    let score = law.score.unwrap();
    let h = 1e-6;
    let value = |x: &[f64]| {
        evaluate(&at(&plan, x), &population, prior(3), FirstOrderWant::Value)
            .value
            .unwrap()
    };
    for a in 0..x.len() {
        let (mut up, mut down) = (x.clone(), x.clone());
        up[a] += h;
        down[a] -= h;
        let fd = (value(&up) - value(&down)) / (2.0 * h);
        assert!(
            (score[a] - fd).abs() <= 1e-5 * fd.abs().max(1.0),
            "d/d{}: {} vs {fd}",
            law.layout.parameters[a],
            score[a]
        );
    }
}

#[test]
fn the_evaluation_is_bitwise_invariant_in_threads() {
    let (plan, population) = oral_additive();
    let run = |threads| {
        gaussian_law_evaluation(
            &plan,
            &population,
            prior(3),
            FirstOrderInformationVariant::Full,
            FirstOrderWant::ValueScoreFisher,
            &RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            },
        )
        .unwrap()
    };
    assert_eq!(run(1), run(4));
}

#[test]
fn every_plan_outside_the_pilot_is_refused_by_name() {
    // A combined (mean-dependent) residual.
    let (plan, population) = load(
        include_bytes!("../../../validation/design_information/fixtures/oral_combined.model.json"),
        ORAL_EVENTS,
    );
    let error = gaussian_law_evaluation(
        &plan,
        &population,
        prior(3),
        FirstOrderInformationVariant::Full,
        FirstOrderWant::Value,
        &RuntimePolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("PriorMomentGaussianContinuous") && error.contains("E_w[R(w)]"),
        "{error}"
    );
    // A rule the pilot does not declare.
    assert!(PriorMomentRule::new(4).is_err());
    // The default rule is the three-point one.
    assert_eq!(PriorMomentRule::default(), PriorMomentRule::new(3).unwrap());

    let refusal = |model: &Value| {
        let (plan, population) = load(&serde_json::to_vec(model).unwrap(), ORAL_EVENTS);
        gaussian_law_evaluation(
            &plan,
            &population,
            prior(3),
            FirstOrderInformationVariant::Full,
            FirstOrderWant::Value,
            &RuntimePolicy::default(),
        )
        .unwrap_err()
        .to_string()
    };
    let additive: Value = {
        let mut model: Value = serde_json::from_slice(include_bytes!(
            "../../../validation/design_information/fixtures/oral_combined.model.json"
        ))
        .unwrap();
        let sm = &mut model["scientific_model"];
        sm["endpoints"][0]["likelihood"] =
            serde_json::json!({"kind": "additive_normal", "sigma_add": "SIGMA_ADD"});
        sm["parameters"]
            .as_array_mut()
            .unwrap()
            .retain(|p| p["id"] != "SIGMA_PROP");
        model
    };
    // A fourth random effect: the fixed product rule is declared for at most three.
    let mut four = additive.clone();
    let block = &mut four["scientific_model"]["random_effects"][0];
    block["effects"]
        .as_array_mut()
        .unwrap()
        .push("ETA_KA2".into());
    block["covariance"] = serde_json::json!([
        [0.09, 0.03, 0.0, 0.0],
        [0.03, 0.04, 0.0, 0.0],
        [0.0, 0.0, 0.25, 0.0],
        [0.0, 0.0, 0.0, 0.1]
    ]);
    four["scientific_model"]["individual_parameters"][2]["expression"]["args"][1]["arg"] = serde_json::json!(
        {"op": "add", "args": [
            {"op": "random_effect", "id": "ETA_KA"},
            {"op": "random_effect", "id": "ETA_KA2"}]});
    let error = refusal(&four);
    assert!(
        error.contains("PriorMomentGaussianContinuous")
            && error.contains("the plan has 4 random effects")
            && error.contains("at most 3"),
        "{error}"
    );
    // A `same` replica in Omega.
    let mut replica = additive;
    let block = &mut replica["scientific_model"]["random_effects"][0];
    block["covariance"] = serde_json::json!([[0.09, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.04]]);
    block["same"] = serde_json::json!([{"source": ["ETA_V"], "replicas": [["ETA_KA"]]}]);
    let error = refusal(&replica);
    assert!(
        error.contains("PriorMomentGaussianContinuous")
            && error.contains("`same` replica or a held group"),
        "{error}"
    );
}
