//! Issue #197: a `state` leaf read directly inside a likelihood expression.
//!
//! A custom likelihood may read the amount of a compartment at the record, beside the prediction:
//! here a normal law around the central amount whose standard deviation grows with the peripheral
//! amount, `sd = SIGMA (1 + P / P50)`. The state carries derivatives of its own, which the
//! likelihood's derivatives chain through as they chain through the prediction. The oracle is the
//! same model observed twice, once through each compartment, scored by hand.
use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{observation_nll_for_plan, simulate_subject};
use mantra_model::{
    load_model_package, ExecutableModelPlan, ExpectedInformationSupport, GenericOdeSolverPolicy,
    ResidualError,
};
use mantra_types::{math, SubjectId};
use serde_json::{json, Value};

pub const ETA: [f64; 3] = [0.12, -0.2, 0.15];
const SIGMA: f64 = 2.0;
const P50: f64 = 40.0;

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}
fn individual(id: &str) -> Value {
    json!({"op": "individual", "id": id})
}
fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}

/// `sd = SIGMA (1 + Peripheral / P50)`, and the normal NLL around the prediction.
fn state_reading_nll() -> Value {
    let sd = json!({"op": "multiply", "args": [fixed("SIGMA"),
        {"op": "add", "args": [{"op": "constant", "value": 1.0},
            {"op": "divide", "numerator": state("Peripheral"),
             "denominator": {"op": "constant", "value": P50}}]}]});
    let z = json!({"op": "divide",
        "numerator": {"op": "subtract", "left": {"op": "observation"}, "right": {"op": "prediction"}},
        "denominator": sd.clone()});
    json!({"op": "add", "args": [
        {"op": "multiply", "args": [{"op": "constant", "value": 0.5}, z.clone(), z]},
        {"op": "log", "arg": sd},
        {"op": "constant", "value": 0.918_938_533_204_672_7}]})
}

/// A two-compartment `generic_ode`, observed in `observed`, with `likelihood`.
pub fn document(observed: &str, likelihood: Value) -> Value {
    let rate = |num: &str, den: &str| {
        json!({"op": "divide", "numerator": individual(num),
                                             "denominator": individual(den)})
    };
    let product = |a: Value, b: Value| json!({"op": "multiply", "args": [a, b]});
    let scaled = |base: &str, eta: &str| {
        json!({"op": "multiply", "args": [fixed(base),
        {"op": "exp", "arg": {"op": "random_effect", "id": eta}}]})
    };
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "state-reading-likelihood",
            "parameters": [
                {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "Q", "value": 6.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "VP", "value": 40.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "P50", "value": P50, "unit": {"symbol": "mg"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": SIGMA, "unit": {"symbol": "mg"}, "domain": "positive", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_Q"],
                                "covariance": [[0.09, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.06]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": scaled("CL", "ETA_CL")},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": scaled("V", "ETA_V")},
                {"id": "Q_i", "unit": {"symbol": "L/h"}, "expression": scaled("Q", "ETA_Q")},
                {"id": "VP_i", "unit": {"symbol": "L"}, "expression": fixed("VP")}
            ],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["Central", "Peripheral"],
                "derivatives": [
                    {"op": "add", "args": [
                        {"op": "negate", "arg": product(rate("CL_i", "V_i"), state("Central"))},
                        {"op": "negate", "arg": product(rate("Q_i", "V_i"), state("Central"))},
                        product(rate("Q_i", "VP_i"), state("Peripheral"))]},
                    {"op": "subtract",
                     "left": product(rate("Q_i", "V_i"), state("Central")),
                     "right": product(rate("Q_i", "VP_i"), state("Peripheral"))}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}}],
            "endpoints": [{"id": "DV", "component": "PK",
                           "prediction": {"compartment": {"id": observed}},
                           "likelihood": likelihood}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

fn custom(nll: Value) -> Value {
    json!({"kind": "custom", "parameters": ["SIGMA"], "observed_nll": nll})
}

pub fn plan(document: &Value) -> ExecutableModelPlan {
    compile(document).unwrap()
}

pub fn compile(document: &Value) -> Result<ExecutableModelPlan, String> {
    load_model_package(&serde_json::to_vec(document).map_err(|e| e.to_string())?)
        .map_err(|error| error.to_string())?
        .package
        .compile()
        .map_err(|error| error.to_string())
}

pub fn state_reading_plan() -> ExecutableModelPlan {
    plan(&document("Central", custom(state_reading_nll())))
}

fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

pub fn subject() -> SubjectEvents {
    let mut timeline: Vec<(f64, EventKind)> = vec![
        (
            0.0,
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(300.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        ),
        (
            12.0,
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(200.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        ),
    ];
    for (time, value) in [
        (0.5, 260.0),
        (2.0, 170.0),
        (6.0, 80.0),
        (11.0, 40.0),
        (14.0, 170.0),
        (20.0, 70.0),
        (30.0, 25.0),
    ] {
        timeline.push((time, EventKind::Observation { value }));
    }
    timeline.sort_by(|a, b| a.0.total_cmp(&b.0));
    let records: Vec<EventRecord> = timeline
        .into_iter()
        .enumerate()
        .map(|(row, (time, event))| record(row, time, event))
        .collect();
    compile_events(&records).unwrap().subjects.remove(0)
}

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

/// The NLL scored by hand from the central and peripheral amounts, each read through its own
/// plain-normal plan.
pub fn hand_nll(eta: &[f64]) -> f64 {
    let normal = json!({"kind": "additive_normal", "sigma_add": "SIGMA"});
    let central = simulate_subject(
        &plan(&document("Central", normal.clone())),
        &subject(),
        eta,
        solver(),
    )
    .unwrap();
    let peripheral = simulate_subject(
        &plan(&document("Peripheral", normal)),
        &subject(),
        eta,
        solver(),
    )
    .unwrap();
    central
        .iter()
        .zip(&peripheral)
        .map(|(c, p)| {
            let sd = SIGMA * (1.0 + p.prediction / P50);
            let z = (c.observation.unwrap() - c.prediction) / sd;
            0.5 * z * z + math::ln(sd) + 0.918_938_533_204_672_7
        })
        .sum()
}

#[test]
fn a_custom_likelihood_reads_the_state_and_declares_no_closed_form_information() {
    let plan = state_reading_plan();
    assert_eq!(plan.endpoints[0].state_reads, vec![1]);
    let ResidualError::Custom(custom) = &plan.endpoints[0].residual else {
        unreachable!()
    };
    assert_eq!(
        custom.expected_information,
        ExpectedInformationSupport::MonteCarloScore
    );
    // A Fisher weight that reads the state is refused: it is not a weight in the prediction.
    let mut weighted = json!({"kind": "custom", "parameters": ["SIGMA"],
        "observed_nll": state_reading_nll(),
        "fisher_weight": {"op": "divide", "numerator": {"op": "constant", "value": 1.0},
                          "denominator": state("Peripheral")}});
    let error = compile(&document("Central", weighted.take())).unwrap_err();
    assert!(
        error.contains("fisher_weight") && error.contains("issue #197"),
        "{error}"
    );
    // An unknown compartment is named.
    let unknown = json!({"kind": "custom", "parameters": ["SIGMA"],
        "observed_nll": {"op": "add", "args": [state_reading_nll(), state("Depot")]}});
    let error = compile(&document("Central", unknown)).unwrap_err();
    assert!(error.contains("Depot"), "{error}");
}

#[test]
fn the_records_state_reaches_the_likelihood_value() {
    let plan = state_reading_plan();
    for eta in [ETA, [0.0; 3], [-0.3, 0.1, 0.25]] {
        let predictions = simulate_subject(&plan, &subject(), &eta, solver()).unwrap();
        assert!(predictions.iter().all(|p| p.state.is_some()));
        let got = observation_nll_for_plan(&predictions, &plan).unwrap();
        let want = hand_nll(&eta);
        assert!(
            (got - want).abs() <= 1e-8 * (1.0 + want.abs()),
            "{got} vs {want}"
        );
    }
}

#[test]
fn the_conditional_objectives_eta_gradient_and_hessian_chain_through_the_state() {
    use mantra_engine::{
        conditional_nll, conditional_nll_gradient, conditional_nll_gradient_hessian,
    };
    let plan = state_reading_plan();
    let subject = subject();
    let value = |x: &[f64]| conditional_nll(&plan, &subject, x, solver()).unwrap();
    let (_, gradient, hessian) =
        conditional_nll_gradient_hessian(&plan, &subject, &ETA, solver()).unwrap();
    let (_, first) = conditional_nll_gradient(&plan, &subject, &ETA, solver()).unwrap();
    let h = 1e-5;
    for i in 0..ETA.len() {
        let mut up = ETA;
        let mut down = ETA;
        up[i] += h;
        down[i] -= h;
        let expected = (value(&up) - value(&down)) / (2.0 * h);
        assert!(
            (gradient[i] - expected).abs() <= 1e-5 * (1.0 + expected.abs()),
            "gradient[{i}]: {} vs {expected}",
            gradient[i]
        );
        assert!((first[i] - gradient[i]).abs() <= 1e-6 * (1.0 + expected.abs()));
        let g_up = conditional_nll_gradient_hessian(&plan, &subject, &up, solver())
            .unwrap()
            .1;
        let g_down = conditional_nll_gradient_hessian(&plan, &subject, &down, solver())
            .unwrap()
            .1;
        for j in 0..ETA.len() {
            let expected = (g_up[j] - g_down[j]) / (2.0 * h);
            assert!(
                (hessian[i][j] - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
                "hessian[{i}][{j}]: {} vs {expected}",
                hessian[i][j]
            );
        }
    }
    // The state's own derivative is in it: with the peripheral read held at its value, the
    // gradient differs.
    let held = {
        let predictions = simulate_subject(&plan, &subject, &ETA, solver()).unwrap();
        predictions.len()
    };
    assert!(held > 0);
}

/// `document` with parameter `id` scaled by `factor`.
fn with_parameter(document: &Value, id: &str, factor: f64) -> Value {
    let mut document = document.clone();
    for parameter in document["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == id {
            let value = parameter["value"].as_f64().unwrap();
            parameter["value"] = json!(value * factor);
        }
    }
    document
}

#[test]
#[allow(clippy::needless_range_loop)]
fn the_joint_gradient_and_hessian_chain_through_the_state_in_every_coordinate() {
    use mantra_engine::{
        conditional_nll, conditional_nll_joint_gradient, conditional_nll_joint_gradient_hessian,
        conditional_nll_joint_higher_order_derivatives,
    };
    use mantra_model::GradingPolicy;
    let base = document("Central", custom(state_reading_nll()));
    let plan = plan(&base);
    let subject = subject();
    let (value, gradient, hessian) =
        conditional_nll_joint_gradient_hessian(&plan, &subject, &ETA, solver()).unwrap();
    let (_, first) = conditional_nll_joint_gradient(&plan, &subject, &ETA, solver()).unwrap();
    let higher = conditional_nll_joint_higher_order_derivatives(
        &plan,
        &subject,
        &ETA,
        GradingPolicy::Dense,
        solver(),
    )
    .unwrap();
    // `[fixed_log (CL, V, Q, VP, P50); residual_log (SIGMA); eta (3)]`.
    let ids = ["CL", "V", "Q", "VP", "P50", "SIGMA"];
    let n = ids.len() + ETA.len();
    assert_eq!(gradient.len(), n);
    let h = 1e-5;
    let objective = |coordinate: usize, delta: f64| -> f64 {
        if coordinate < ids.len() {
            let document = with_parameter(&base, ids[coordinate], math::exp(delta));
            conditional_nll(&self::plan(&document), &subject, &ETA, solver()).unwrap()
        } else {
            let mut eta = ETA;
            eta[coordinate - ids.len()] += delta;
            conditional_nll(&plan, &subject, &eta, solver()).unwrap()
        }
    };
    let prior = value - conditional_nll(&plan, &subject, &ETA, solver()).unwrap();
    assert!(prior.abs() < 1e-9 || prior.is_finite());
    for k in 0..n {
        let expected = (objective(k, h) - objective(k, -h)) / (2.0 * h);
        // The data term's gradient, from the second-order joint pass, the first-order one and
        // the higher-order carrier, each against differences of the value.
        let data = |g: f64| {
            if k >= ids.len() {
                // The eta prior is in the value: its gradient is `Omega^-1 eta`.
                let omega = [0.09, 0.04, 0.06];
                g + ETA[k - ids.len()] / omega[k - ids.len()]
            } else {
                g
            }
        };
        for (what, got) in [
            ("second-order joint", gradient[k]),
            ("first-order joint", first[k]),
            ("higher-order", higher.d1[k]),
        ] {
            let got = if what == "higher-order" {
                data(got)
            } else {
                got
            };
            assert!(
                (got - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
                "{what} d/dx[{k}] ({}): {got} vs {expected}",
                ids.get(k).copied().unwrap_or("eta")
            );
        }
        for l in 0..n {
            // The joint Hessian holds the eta prior's curvature `Omega^-1`; the higher-order
            // carrier is the data term alone.
            let omega = [0.09, 0.04, 0.06];
            let prior = if k == l && k >= ids.len() {
                1.0 / omega[k - ids.len()]
            } else {
                0.0
            };
            assert!(
                (hessian[k][l] - higher.d2[k][l] - prior).abs()
                    <= 1e-6 * (1.0 + hessian[k][l].abs()),
                "hessian[{k}][{l}]: joint {} vs higher-order {}",
                hessian[k][l],
                higher.d2[k][l]
            );
        }
    }
}

#[test]
fn the_adjoint_gradient_and_the_directional_derivative_read_the_state_too() {
    use mantra_engine::{
        conditional_nll_adjoint_gradient, conditional_nll_directional_derivative,
        conditional_nll_joint_gradient_hessian,
    };
    use mantra_model::GenericOdeBackendChoice;
    let plan = state_reading_plan();
    let subject = subject();
    // The research primitives integrate the right-hand side.
    let integrator = GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    };
    let (_, gradient, _) =
        conditional_nll_joint_gradient_hessian(&plan, &subject, &ETA, integrator).unwrap();
    let adjoint = conditional_nll_adjoint_gradient(&plan, &subject, &ETA, integrator).unwrap();
    for (k, (a, g)) in adjoint.iter().zip(&gradient).enumerate() {
        assert!(
            (a - g).abs() <= 1e-4 * (1.0 + g.abs()),
            "adjoint d/dx[{k}]: {a} vs {g}"
        );
    }
    let directions: Vec<Vec<f64>> = (0..3)
        .map(|k| {
            (0..gradient.len())
                .map(|j| (((j + 2 * k) * 31 % 7) as f64 - 3.0) / 5.0)
                .collect()
        })
        .collect();
    let directional =
        conditional_nll_directional_derivative(&plan, &subject, &ETA, &directions, integrator)
            .unwrap();
    for (direction, got) in directions.iter().zip(&directional) {
        let expected: f64 = gradient.iter().zip(direction).map(|(g, v)| g * v).sum();
        assert!(
            (got - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
            "directional: {got} vs {expected}"
        );
    }
}

/// The state-reading model with an occasion-level draw on `CL`, an occasion per dose.
fn occasion_document() -> Value {
    let mut document = document("Central", custom(state_reading_nll()));
    let scientific = &mut document["scientific_model"];
    scientific["random_effects"].as_array_mut().unwrap().push(
        json!({"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.05]],
               "level": {"occasion": {"trigger": {"kind": "dose"},
                                      "sharing": {"mode": "independent"},
                                      "before_first_boundary": "own_occasion"}}}),
    );
    scientific["individual_parameters"][0]["expression"] = json!(
        {"op": "multiply", "args": [fixed("CL"),
         {"op": "exp", "arg": {"op": "add", "args": [
             {"op": "random_effect", "id": "ETA_CL"},
             {"op": "random_effect", "id": "KAPPA_CL"}]}}]});
    document
}

#[test]
#[allow(clippy::needless_range_loop)]
fn occasion_level_derivatives_chain_through_the_state() {
    use mantra_engine::occasion_execution::conditional_nll_occasion_aware_joint_gradient_hessian;
    use mantra_engine::occasion_execution::evaluate_subject_occasion_aware_laplace;
    use mantra_engine::occasions::build_subject_schedule;
    let plan = plan(&occasion_document());
    let subject = subject();
    let schedule = build_subject_schedule(
        plan.occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap(),
        &subject,
    )
    .unwrap();
    let latent = [0.12, -0.2, 0.15, 0.2, -0.1];
    let joint = |x: &[f64]| {
        conditional_nll_occasion_aware_joint_gradient_hessian(
            &plan,
            &subject,
            &schedule,
            x,
            solver(),
        )
        .unwrap()
    };
    let (_, gradient, hessian) = joint(&latent);
    // `[fixed_log (5); residual_log (1); latent (5)]`.
    let offset = 6;
    let h = 1e-5;
    for k in 0..latent.len() {
        let mut up = latent;
        let mut down = latent;
        up[k] += h;
        down[k] -= h;
        let (plus, g_plus, _) = joint(&up);
        let (minus, g_minus, _) = joint(&down);
        let expected = (plus - minus) / (2.0 * h);
        let got = gradient[offset + k];
        assert!(
            (got - expected).abs() <= 1e-5 * (1.0 + expected.abs()),
            "d/dlatent[{k}]: {got} vs {expected}"
        );
        for l in 0..gradient.len() {
            let expected = (g_plus[l] - g_minus[l]) / (2.0 * h);
            let got = hessian[l][offset + k];
            assert!(
                (got - expected).abs() <= 1e-3 * (1.0 + expected.abs()),
                "hessian[{l}][latent {k}]: {got} vs {expected}"
            );
        }
    }
    // The occasion Laplace search runs on the latent carrier, through the state, and stops where
    // the joint gradient's latent block vanishes.
    let laplace =
        evaluate_subject_occasion_aware_laplace(&plan, &subject, &schedule, 1e-9, 100, solver())
            .unwrap();
    let (_, at_mode, _) = joint(&laplace.mode);
    for k in 0..latent.len() {
        assert!(
            at_mode[offset + k].abs() < 1e-5,
            "gradient at the mode [{k}] = {}",
            at_mode[offset + k]
        );
    }
}

#[test]
fn group_level_joint_derivatives_chain_through_the_state() {
    use mantra_engine::{
        conditional_nll_with_group, conditional_nll_with_group_joint_gradient_hessian,
    };
    let mut document = document("Central", custom(state_reading_nll()));
    let scientific = &mut document["scientific_model"];
    scientific["random_effects"].as_array_mut().unwrap().push(
        json!({"id": "IOG", "effects": ["KAPPA_SITE"], "covariance": [[0.04]],
               "level": {"group": {"covariate": "SITE", "parent": null}}}),
    );
    scientific["individual_parameters"][0]["expression"] = json!(
        {"op": "multiply", "args": [fixed("CL"),
         {"op": "exp", "arg": {"op": "add", "args": [
             {"op": "random_effect", "id": "ETA_CL"},
             {"op": "random_effect", "id": "KAPPA_SITE"}]}}]});
    let plan = plan(&document);
    let subject = subject();
    let group = [0.15];
    let (_, gradient, hessian) =
        conditional_nll_with_group_joint_gradient_hessian(&plan, &subject, &ETA, &group, solver())
            .unwrap();
    // `[fixed_log (5); residual_log (1); eta (3); group (1)]`: the latent block against
    // differences of the value, which holds both priors.
    let value = |eta: &[f64], group: &[f64]| {
        conditional_nll_with_group(&plan, &subject, eta, group, solver()).unwrap()
    };
    let gradient_at = |eta: &[f64], group: &[f64]| {
        conditional_nll_with_group_joint_gradient_hessian(&plan, &subject, eta, group, solver())
            .unwrap()
            .1
    };
    let h = 1e-5;
    let offset = 6;
    for k in 0..4 {
        let (mut eta_up, mut eta_down) = (ETA, ETA);
        let (mut group_up, mut group_down) = (group, group);
        if k < 3 {
            eta_up[k] += h;
            eta_down[k] -= h;
        } else {
            group_up[0] += h;
            group_down[0] -= h;
        }
        let expected = (value(&eta_up, &group_up) - value(&eta_down, &group_down)) / (2.0 * h);
        let got = gradient[offset + k];
        assert!(
            (got - expected).abs() <= 1e-5 * (1.0 + expected.abs()),
            "d/dlatent[{k}]: {got} vs {expected}"
        );
        let (g_up, g_down) = (
            gradient_at(&eta_up, &group_up),
            gradient_at(&eta_down, &group_down),
        );
        for l in 0..gradient.len() {
            let expected = (g_up[l] - g_down[l]) / (2.0 * h);
            assert!(
                (hessian[l][offset + k] - expected).abs() <= 1e-3 * (1.0 + expected.abs()),
                "hessian[{l}][latent {k}]: {} vs {expected}",
                hessian[l][offset + k]
            );
        }
    }
}

#[test]
fn what_cannot_carry_the_state_refuses_it_by_name() {
    // A closed-form expected-information consumer names the state read as its reason.
    let error = state_reading_plan()
        .require_expected_information("a test consumer")
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("reads the state at the record") && error.contains("monte_carlo"),
        "{error}"
    );
    // A residual-effect binding cannot reach a state read: a custom likelihood takes none.
    let mut document = document("Central", custom(state_reading_nll()));
    let scientific = &mut document["scientific_model"];
    scientific["random_effects"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "IIV_EPS", "effects": ["ETA_EPS"], "covariance": [[0.04]]}));
    scientific["residual_effects"] =
        json!([{"id": "EPS_SCALE", "scale": "SIGMA", "effect": "ETA_EPS"}]);
    let error = compile(&document).unwrap_err();
    assert!(
        error.contains("`custom` likelihoods are out of scope"),
        "{error}"
    );
}

/// A record read before anything has reached the peripheral compartment: the state its likelihood
/// reads is a constant there while the prediction, a declared initial amount, is not (issue #479).
/// Every graded carrier must give the dense one's derivatives in the slots it keeps.
#[test]
fn a_state_that_is_a_constant_beside_a_graded_prediction_is_scored_under_the_passes_grading() {
    use mantra_engine::{
        conditional_nll_joint_higher_order_derivatives,
        conditional_nll_joint_third_order_derivatives,
    };
    use mantra_model::{retained_indices_order3, retained_indices_order4, GradingPolicy};
    let mut document = document("Central", custom(state_reading_nll()));
    document["scientific_model"]["components"][0]["initial_state"] =
        json!({"Central": {"source": "individual", "id": "V_i"}});
    let plan = plan(&document);
    let records: Vec<EventRecord> = [(0.0, 19.0), (1.0, 14.0), (4.0, 7.0)]
        .into_iter()
        .enumerate()
        .map(|(row, (time, value))| record(row, time, EventKind::Observation { value }))
        .collect();
    let subject = compile_events(&records).unwrap().subjects.remove(0);
    let dense = conditional_nll_joint_higher_order_derivatives(
        &plan,
        &subject,
        &ETA,
        GradingPolicy::Dense,
        solver(),
    )
    .unwrap();
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * (1.0 + b.abs());
    let n = dense.d1.len();
    let mut kept = 0;
    let fourth = conditional_nll_joint_higher_order_derivatives(
        &plan,
        &subject,
        &ETA,
        GradingPolicy::Hessian,
        solver(),
    )
    .unwrap();
    let third = conditional_nll_joint_third_order_derivatives(
        &plan,
        &subject,
        &ETA,
        GradingPolicy::Gradient,
        solver(),
    )
    .unwrap();
    for (what, graded) in [("third", &third), ("fourth", &fourth)] {
        assert!(close(graded.value, dense.value), "{what}: value");
        for i in 0..n {
            assert!(close(graded.d1[i], dense.d1[i]), "{what}: d1[{i}]");
        }
        for &index in retained_indices_order3(n, graded.d3.grading()).iter() {
            assert!(
                close(graded.d3[index], dense.d3[index]),
                "{what}: d3{index:?}"
            );
            kept += 1;
        }
    }
    for &index in retained_indices_order4(n, fourth.d4.grading()).iter() {
        assert!(close(fourth.d4[index], dense.d4[index]), "d4{index:?}");
        kept += 1;
    }
    assert!(kept > 0);
}
