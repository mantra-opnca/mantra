//! Issue #46: several continuous endpoints on one structural component.
//!
//! The system is a parent -> metabolite chain (`matrix_exponential`) with an IV bolus into the
//! parent. Its closed form is derived by hand here, so a kernel that reads endpoint 0 for every
//! record, swaps the compartments, or scores a record with the wrong endpoint's error model fails.
//! The parent endpoint is additive-normal and the metabolite endpoint proportional-normal, so a
//! wrong-error-model mutant changes the likelihood, not just a sigma value.
//!
//! With `A(t) = D e^{-a t}`, `a = K12 + KE_i`, and
//! `M(t) = D K12 / (a - KM) (e^{-KM t} - e^{-a t})`, the conditional objective factorizes exactly:
//! `NLL = sum_records nll_e(record) + prior(eta)`, each record scored on its own endpoint.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord};
use mantra_engine::{
    conditional_nll, conditional_nll_adjoint_gradient, conditional_nll_directional_derivative,
    conditional_nll_gradient_hessian, conditional_nll_joint_gradient_hessian,
    conditional_nll_joint_third_order_derivatives, simulate_subject, simulate_subject_stochastic,
    PredictionRecordState, SimulationConfig,
};
use mantra_model::GradingPolicy;
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::math;
use mantra_types::{SemanticId, SubjectId};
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

const K12: f64 = 0.35;
const KE: f64 = 0.25;
const KM: f64 = 0.12;
const DOSE: f64 = 100.0;
const SIGMA_ADD: f64 = 0.6;
const SIGMA_PROP: f64 = 0.15;
const OMEGA: f64 = 0.09;

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn parameter(id: &str, value: f64, role: &str, domain: &str) -> Value {
    // A proportional residual SD is a plain number; the other coordinates are rates.
    let unit = if id == "SIGMA_PROP" { "1" } else { "1/h" };
    json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": role})
}

fn endpoint_parent() -> Value {
    json!({"id": "PARENT", "component": "PK",
           "prediction": {"compartment": {"id": "Parent"}},
           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}})
}

fn endpoint_metabolite() -> Value {
    json!({"id": "METABOLITE", "component": "PK",
           "prediction": {"compartment": {"id": "Metabolite"}},
           "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}})
}

fn document(endpoints: Vec<Value>) -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "parent-metabolite-chain",
            "parameters": [
                parameter("K12", K12, "structural", "positive"),
                parameter("KE", KE, "structural", "positive"),
                parameter("KM", KM, "structural", "positive"),
                parameter("SIGMA_ADD", SIGMA_ADD, "residual", "nonnegative"),
                parameter("SIGMA_PROP", SIGMA_PROP, "residual", "nonnegative"),
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_KE"], "covariance": [[OMEGA]]}
            ],
            "individual_parameters": [
                {"id": "k12", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "K12"}},
                {"id": "ke", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "KE"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KE"}}]}},
                {"id": "km", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "KM"}}
            ],
            "components": [{
                "kind": "matrix_exponential",
                "id": "PK",
                "compartments": ["Parent", "Metabolite"],
                "transfers": [{"from": "Parent", "to": "Metabolite", "rate": "k12"}],
                "eliminations": [
                    {"compartment": "Parent", "rate": "ke"},
                    {"compartment": "Metabolite", "rate": "km"}
                ],
                "dose_compartment": "Parent"
            }],
            "endpoints": endpoints
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    })
}

fn compile(document: &Value) -> Result<ExecutableModelPlan, String> {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .map_err(|error| error.to_string())?
        .package
        .compile()
        .map_err(|error| error.to_string())
}

fn two_endpoint_plan() -> ExecutableModelPlan {
    compile(&document(vec![endpoint_parent(), endpoint_metabolite()])).unwrap()
}

fn parent_only_plan() -> ExecutableModelPlan {
    compile(&document(vec![endpoint_parent()])).unwrap()
}

fn metabolite_only_plan() -> ExecutableModelPlan {
    compile(&document(vec![endpoint_metabolite()])).unwrap()
}

fn record(row: usize, time: f64, endpoint: Option<&str>, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: endpoint.map(|id| SemanticId(id.into())),
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

fn dose() -> EventRecord {
    record(
        0,
        0.0,
        None,
        EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(DOSE),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )
}

fn observed(row: usize, time: f64, endpoint: &str, value: f64) -> EventRecord {
    record(row, time, Some(endpoint), EventKind::Observation { value })
}

/// Interleaved observations of both endpoints, with a censored parent row, a missing metabolite
/// row, and an excluded parent row: every record state on both endpoints' data paths.
fn records() -> Vec<EventRecord> {
    vec![
        dose(),
        observed(1, 0.5, "PARENT", 78.0),
        observed(2, 0.5, "METABOLITE", 9.5),
        observed(3, 2.0, "PARENT", 47.0),
        observed(4, 2.0, "METABOLITE", 22.0),
        record(5, 4.0, Some("PARENT"), EventKind::left_censored(30.0)),
        observed(6, 4.0, "METABOLITE", 25.5),
        record(7, 8.0, Some("METABOLITE"), EventKind::MissingObservation),
        observed(8, 8.0, "PARENT", 12.5),
        record(
            9,
            12.0,
            Some("PARENT"),
            EventKind::ExcludedObservation {
                value: Some(99.0),
                reason: "sample mix-up".into(),
            },
        ),
        observed(10, 12.0, "METABOLITE", 15.0),
    ]
}

fn subject(records: &[EventRecord]) -> mantra_data::SubjectEvents {
    compile_events(records).unwrap().subjects.remove(0)
}

fn parent_amount(t: f64, eta: f64) -> f64 {
    let a = K12 + KE * math::exp(eta);
    DOSE * math::exp(-a * t)
}

fn metabolite_amount(t: f64, eta: f64) -> f64 {
    let a = K12 + KE * math::exp(eta);
    DOSE * K12 / (a - KM) * (math::exp(-KM * t) - math::exp(-a * t))
}

fn normal_nll(residual: f64, variance: f64) -> f64 {
    0.5 * (math::ln(2.0 * std::f64::consts::PI * variance) + residual * residual / variance)
}

fn prior_nll(eta: f64) -> f64 {
    0.5 * eta * eta / OMEGA + 0.5 * math::ln(2.0 * std::f64::consts::PI * OMEGA)
}

#[test]
fn each_record_reads_the_compartment_of_its_own_endpoint() {
    let plan = two_endpoint_plan();
    let eta = 0.2;
    let predictions = simulate_subject(&plan, &subject(&records()), &[eta], solver()).unwrap();
    assert_eq!(predictions.len(), 10);
    for prediction in &predictions {
        let (expected_endpoint, expected) = match prediction.source_row {
            1 | 3 | 5 | 8 | 9 => (0, parent_amount(prediction.time, eta)),
            _ => (1, metabolite_amount(prediction.time, eta)),
        };
        assert_eq!(
            prediction.endpoint, expected_endpoint,
            "row {}",
            prediction.source_row
        );
        assert!(
            (prediction.prediction - expected).abs() < 1e-9 * (1.0 + expected.abs()),
            "row {}: {} vs closed form {expected}",
            prediction.source_row,
            prediction.prediction
        );
    }
    // Record states are carried through, not merged: censored, missing and excluded stay distinct.
    let state = |row: usize| {
        predictions
            .iter()
            .find(|p| p.source_row == row)
            .unwrap()
            .record_state
    };
    assert_eq!(state(5), PredictionRecordState::Censored);
    assert_eq!(state(7), PredictionRecordState::Missing);
    assert_eq!(state(9), PredictionRecordState::Excluded);
}

#[test]
fn conditional_nll_matches_the_hand_derived_per_endpoint_sum() {
    let plan = two_endpoint_plan();
    let eta = 0.2;
    let rows = [
        (0.5, true, 78.0),
        (0.5, false, 9.5),
        (2.0, true, 47.0),
        (2.0, false, 22.0),
        (8.0, true, 12.5),
        (4.0, false, 25.5),
        (12.0, false, 15.0),
    ];
    let mut expected = prior_nll(eta);
    for (time, is_parent, value) in rows {
        expected += if is_parent {
            normal_nll(value - parent_amount(time, eta), SIGMA_ADD * SIGMA_ADD)
        } else {
            let pred = metabolite_amount(time, eta);
            normal_nll(value - pred, (SIGMA_PROP * pred).powi(2))
        };
    }
    // The censored parent row: -ln Phi((lloq - pred) / sd), evaluated by the same erfc series the
    // oracle below uses so the comparison never leans on the engine's normal CDF.
    let pred = parent_amount(4.0, eta);
    expected += -math::ln(normal_cdf((30.0 - pred) / SIGMA_ADD));

    let actual = conditional_nll(&plan, &subject(&records()), &[eta], solver()).unwrap();
    assert!(
        (actual - expected).abs() < 1e-6,
        "engine {actual} vs closed form {expected}"
    );
}

/// `Phi(z)` from `erfc` by its convergent series / continued fraction split at |x| = 2.5 —
/// independent of the engine's Abramowitz-Stegun approximation.
fn normal_cdf(z: f64) -> f64 {
    0.5 * erfc(-z / std::f64::consts::SQRT_2)
}

fn erfc(x: f64) -> f64 {
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x < 2.5 {
        // erf(x) = 2/sqrt(pi) * sum_{n>=0} (-1)^n x^(2n+1) / (n! (2n+1))
        let mut sum = 0.0;
        let mut term = x;
        let mut n = 0.0;
        while term.abs() > 1e-18 {
            sum += term / (2.0 * n + 1.0);
            n += 1.0;
            term *= -x * x / n;
        }
        1.0 - 2.0 / std::f64::consts::PI.sqrt() * sum
    } else {
        // Continued fraction for erfc, x >= 2.5.
        let mut fraction = 0.0;
        for k in (1..=60).rev() {
            fraction = (k as f64 / 2.0) / (x + fraction);
        }
        math::exp(-x * x) / std::f64::consts::PI.sqrt() / (x + fraction)
    }
}

#[test]
fn erfc_oracle_matches_known_values() {
    assert!((normal_cdf(0.0) - 0.5).abs() < 1e-15);
    assert!((normal_cdf(1.0) - 0.841_344_746_068_542_9).abs() < 1e-12);
    assert!((normal_cdf(-3.0) - 0.001_349_898_031_630_094_6).abs() < 1e-12);
}

#[test]
fn multi_endpoint_objective_factorizes_into_single_endpoint_objectives() {
    // NLL(multi) = NLL(parent-only model, parent rows) + NLL(metabolite-only model, metabolite
    // rows) - prior: each single-endpoint model already contains the eta prior once.
    let all = records();
    let is_parent = |r: &EventRecord| {
        r.endpoint
            .as_ref()
            .is_some_and(|endpoint| endpoint.0 == "PARENT")
    };
    let is_metabolite = |r: &EventRecord| {
        r.endpoint
            .as_ref()
            .is_some_and(|endpoint| endpoint.0 == "METABOLITE")
    };
    let with_endpoint_dropped = |keep: &dyn Fn(&EventRecord) -> bool| -> Vec<EventRecord> {
        all.iter()
            .filter(|r| r.endpoint.is_none() || keep(r))
            .cloned()
            .map(|mut r| {
                r.endpoint = None;
                r
            })
            .collect()
    };
    let eta = -0.15;
    let multi = conditional_nll(&two_endpoint_plan(), &subject(&all), &[eta], solver()).unwrap();
    let parent = conditional_nll(
        &parent_only_plan(),
        &subject(&with_endpoint_dropped(&is_parent)),
        &[eta],
        solver(),
    )
    .unwrap();
    let metabolite = conditional_nll(
        &metabolite_only_plan(),
        &subject(&with_endpoint_dropped(&is_metabolite)),
        &[eta],
        solver(),
    )
    .unwrap();
    let prior = prior_nll(eta);
    assert!(
        (multi - (parent + metabolite - prior)).abs() < 1e-10,
        "multi {multi} vs parent {parent} + metabolite {metabolite} - prior {prior}"
    );
    // Guard against the degenerate agreement where one endpoint contributes nothing.
    assert!(parent - prior > 1.0 && metabolite - prior > 1.0);
}

fn nll_at(base: &ExecutableModelPlan, subject: &mantra_data::SubjectEvents, theta: &[f64]) -> f64 {
    let p = base.fixed_parameter_ids.len();
    let r = base.residual_parameter_count();
    let plan = base
        .with_fixed_log_coordinates(&theta[..p])
        .unwrap()
        .with_residual_log_coordinates(&theta[p..p + r])
        .unwrap();
    conditional_nll(&plan, subject, &theta[p + r..], solver()).unwrap()
}

#[test]
fn joint_gradient_and_hessian_match_finite_differences_across_every_endpoint_block() {
    let plan = two_endpoint_plan();
    let events = subject(&records());
    let eta = [0.1];
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();
    assert_eq!((p, r), (3, 2), "one residual parameter per endpoint");
    let (nll, gradient, hessian) =
        conditional_nll_joint_gradient_hessian(&plan, &events, &eta, solver()).unwrap();

    let mut center: Vec<f64> = plan.fixed_log_coordinates();
    center.extend(plan.residual_log_coordinates());
    center.extend(eta);
    let n = center.len();
    assert!((nll - nll_at(&plan, &events, &center)).abs() < 1e-10);

    let step = 1e-5;
    let shifted = |index: usize, delta: f64| {
        let mut theta = center.clone();
        theta[index] += delta;
        theta
    };
    #[allow(clippy::needless_range_loop)]
    for i in 0..n {
        let plus = nll_at(&plan, &events, &shifted(i, step));
        let minus = nll_at(&plan, &events, &shifted(i, -step));
        let fd = (plus - minus) / (2.0 * step);
        assert!(
            (gradient[i] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
            "gradient[{i}] = {} vs finite difference {fd}",
            gradient[i]
        );
    }
    // The two residual coordinates (indices p and p + 1) must each move only their own
    // endpoint's records: the parent sigma cannot see metabolite rows and vice versa.
    assert!(gradient[p].abs() > 1e-3 && gradient[p + 1].abs() > 1e-3);
    let step2 = 1e-4;
    for i in 0..n {
        for j in 0..n {
            let mut values = [0.0; 4];
            for (slot, (di, dj)) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
                .into_iter()
                .enumerate()
            {
                let mut theta = center.clone();
                theta[i] += di * step2;
                theta[j] += dj * step2;
                values[slot] = nll_at(&plan, &events, &theta);
            }
            let fd = (values[0] - values[1] - values[2] + values[3]) / (4.0 * step2 * step2);
            assert!(
                (hessian[i][j] - fd).abs() < 2e-3 * (1.0 + fd.abs()),
                "hessian[{i}][{j}] = {} vs finite difference {fd}",
                hessian[i][j]
            );
        }
    }
    // Cross-endpoint residual curvature is exactly zero: records are conditionally independent.
    assert_eq!(hessian[p][p + 1], 0.0);
}

#[test]
fn eta_gradient_and_hessian_match_finite_differences() {
    let plan = two_endpoint_plan();
    let events = subject(&records());
    let eta = 0.1;
    let (nll, gradient, hessian) =
        conditional_nll_gradient_hessian(&plan, &events, &[eta], solver()).unwrap();
    let value = |x: f64| conditional_nll(&plan, &events, &[x], solver()).unwrap();
    let step = 1e-4;
    assert!((nll - value(eta)).abs() < 1e-10);
    let fd_gradient = (value(eta + step) - value(eta - step)) / (2.0 * step);
    let fd_hessian = (value(eta + step) - 2.0 * value(eta) + value(eta - step)) / (step * step);
    assert!((gradient[0] - fd_gradient).abs() < 1e-5 * (1.0 + fd_gradient.abs()));
    assert!((hessian[0][0] - fd_hessian).abs() < 1e-3 * (1.0 + fd_hessian.abs()));
}

#[test]
fn an_endpoint_that_reads_the_wrong_error_model_changes_the_objective() {
    // Mutation guard: swapping the two endpoints' error models must move the objective by more
    // than any tolerance used above, or the factorization test could not have caught it.
    let plan = two_endpoint_plan();
    let mut swapped = document(vec![endpoint_parent(), endpoint_metabolite()]);
    swapped["scientific_model"]["endpoints"][0]["likelihood"] =
        json!({"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"});
    swapped["scientific_model"]["endpoints"][1]["likelihood"] =
        json!({"kind": "additive_normal", "sigma_add": "SIGMA_ADD"});
    let swapped = compile(&swapped).unwrap();
    let events = subject(&records());
    let honest = conditional_nll(&plan, &events, &[0.0], solver()).unwrap();
    let mutant = conditional_nll(&swapped, &events, &[0.0], solver()).unwrap();
    assert!((honest - mutant).abs() > 1.0, "{honest} vs {mutant}");
}

#[test]
fn several_endpoints_may_read_one_analytical_central_concentration() {
    // Two assays of the same analyte with different error models: identical readouts, distinct
    // likelihoods. The analytical kernels only tag the endpoint.
    let mut doc = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "one-cpt-two-assays",
            "parameters": [
                {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_A", "value": 0.2, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIGMA_B", "value": 0.1, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.04]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK",
                            "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [
                {"id": "ASSAY_A", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_A"}},
                {"id": "ASSAY_B", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_B"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    let plan = compile(&doc).unwrap();
    let events = subject(&[
        dose(),
        observed(1, 1.0, "ASSAY_A", 4.0),
        observed(2, 1.0, "ASSAY_B", 4.2),
    ]);
    let predictions = simulate_subject(&plan, &events, &[0.0], solver()).unwrap();
    assert_eq!(predictions[0].endpoint, 0);
    assert_eq!(predictions[1].endpoint, 1);
    assert_eq!(predictions[0].prediction, predictions[1].prediction);
    let expected = DOSE / 20.0 * math::exp(-4.0 / 20.0_f64);
    assert!((predictions[0].prediction - expected).abs() < 1e-12);
    // Each row is scored with its own sigma.
    let nll = conditional_nll(&plan, &events, &[0.0], solver()).unwrap();
    let expected_nll = normal_nll(4.0 - expected, 0.2 * 0.2)
        + normal_nll(4.2 - expected, 0.1 * 0.1)
        + prior_nll_with(0.04, 0.0);
    assert!((nll - expected_nll).abs() < 1e-10);
    // The residual coordinate block is [SIGMA_A, SIGMA_B] in endpoint order.
    let ids: Vec<String> = plan
        .residual_parameter_ids()
        .into_iter()
        .map(|id| id.0)
        .collect();
    assert_eq!(ids, ["SIGMA_A", "SIGMA_B"]);
    // Two endpoints sharing one residual parameter would make coordinate attribution ambiguous.
    doc["scientific_model"]["endpoints"][1]["likelihood"] =
        json!({"kind": "additive_normal", "sigma_add": "SIGMA_A"});
    let error = compile(&doc).unwrap_err();
    assert!(
        error.contains("disjoint residual parameters"),
        "unexpected error: {error}"
    );
}

fn prior_nll_with(omega: f64, eta: f64) -> f64 {
    0.5 * eta * eta / omega + 0.5 * math::ln(2.0 * std::f64::consts::PI * omega)
}

#[test]
fn records_that_do_not_name_a_declared_endpoint_are_rejected_not_guessed() {
    let plan = two_endpoint_plan();
    // Omitted endpoint against a two-endpoint model.
    let omitted = subject(&[
        dose(),
        record(1, 1.0, None, EventKind::Observation { value: 1.0 }),
    ]);
    let error = simulate_subject(&plan, &omitted, &[0.0], solver()).unwrap_err();
    assert!(error.to_string().contains("omits its endpoint"), "{error}");
    // Unknown endpoint id.
    let unknown = subject(&[dose(), observed(1, 1.0, "UNDECLARED", 1.0)]);
    let error = simulate_subject(&plan, &unknown, &[0.0], solver()).unwrap_err();
    assert!(error.to_string().contains("UNDECLARED"), "{error}");
    // A single-endpoint model still rejects an id it does not declare rather than scoring it as
    // its only endpoint.
    let single = parent_only_plan();
    let error = simulate_subject(
        &single,
        &subject(&[dose(), observed(1, 1.0, "METABOLITE", 1.0)]),
        &[0.0],
        solver(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("METABOLITE"), "{error}");
    // ...while omitting the id against a single-endpoint model stays legal (every existing
    // fixture).
    let legal = subject(&[
        dose(),
        record(1, 1.0, None, EventKind::Observation { value: 1.0 }),
    ]);
    simulate_subject(&single, &legal, &[0.0], solver()).unwrap();
}

#[test]
fn only_observation_records_can_name_an_endpoint() {
    let mut dose_with_endpoint = dose();
    dose_with_endpoint.endpoint = Some(SemanticId("PARENT".into()));
    let error = compile_events(&[dose_with_endpoint]).unwrap_err();
    assert!(
        error.to_string().contains("only observation records"),
        "{error}"
    );
}

#[test]
fn simulation_reports_the_endpoint_of_each_record() {
    let plan = two_endpoint_plan();
    let events = subject(&records());
    let config = SimulationConfig {
        seed: 7,
        with_random_effects: false,
        with_residual_noise: true,
        ..SimulationConfig::default()
    };
    let simulated = simulate_subject_stochastic(&plan, &events, 0, &config).unwrap();
    for record in &simulated {
        let expected = match record.source_row {
            1 | 3 | 5 | 8 | 9 => "PARENT",
            _ => "METABOLITE",
        };
        assert_eq!(record.endpoint.as_ref().unwrap().0, expected);
    }
    // A single-endpoint plan's records omit the field, so existing output is unchanged.
    let single = simulate_subject_stochastic(
        &parent_only_plan(),
        &subject(&[
            dose(),
            record(1, 1.0, None, EventKind::Observation { value: 1.0 }),
        ]),
        0,
        &config,
    )
    .unwrap();
    assert!(single.iter().all(|record| record.endpoint.is_none()));
}

/// The same chain as a general `generic_ode` system (diffsol BDF): an algorithmically independent
/// kernel from the matrix exponential, sharing only the endpoint contract under test.
fn generic_ode_plan() -> ExecutableModelPlan {
    let mut doc = document(vec![endpoint_parent(), endpoint_metabolite()]);
    let state = |id: &str| json!({"op": "state", "id": id});
    let individual = |id: &str| json!({"op": "individual", "id": id});
    doc["scientific_model"]["components"] = json!([{
        "kind": "generic_ode",
        "id": "PK",
        "compartments": ["Parent", "Metabolite"],
        "derivatives": [
            {"op": "multiply", "args": [
                {"op": "subtract", "left": {"op": "constant", "value": 0.0},
                 "right": {"op": "add", "args": [individual("k12"), individual("ke")]}},
                state("Parent")]},
            {"op": "subtract",
             "left": {"op": "multiply", "args": [individual("k12"), state("Parent")]},
             "right": {"op": "multiply", "args": [individual("km"), state("Metabolite")]}}
        ],
        "dosing": {"mode": "direct", "dose_compartment": "Parent"}
    }]);
    compile(&doc).unwrap()
}

#[test]
fn generic_ode_selects_the_endpoint_compartment_per_record_at_every_derivative_order() {
    let matrix = two_endpoint_plan();
    let ode = generic_ode_plan();
    let events = subject(&records());
    let eta = [0.1];

    let predictions = simulate_subject(&ode, &events, &eta, solver()).unwrap();
    for prediction in &predictions {
        let expected = if prediction.endpoint == 0 {
            parent_amount(prediction.time, eta[0])
        } else {
            metabolite_amount(prediction.time, eta[0])
        };
        assert!(
            (prediction.prediction - expected).abs() < 1e-5 * (1.0 + expected),
            "row {}: {} vs {expected}",
            prediction.source_row,
            prediction.prediction
        );
    }

    // First and second order (eta), then the joint theta / residual / eta block: the two kernels
    // are independent implementations of the same per-record endpoint contract.
    let (matrix_nll, matrix_gradient, matrix_hessian) =
        conditional_nll_gradient_hessian(&matrix, &events, &eta, solver()).unwrap();
    let (ode_nll, ode_gradient, ode_hessian) =
        conditional_nll_gradient_hessian(&ode, &events, &eta, solver()).unwrap();
    assert!((matrix_nll - ode_nll).abs() < 1e-5 * (1.0 + matrix_nll.abs()));
    assert!((matrix_gradient[0] - ode_gradient[0]).abs() < 1e-4 * (1.0 + matrix_gradient[0].abs()));
    assert!(
        (matrix_hessian[0][0] - ode_hessian[0][0]).abs()
            < 1e-3 * (1.0 + matrix_hessian[0][0].abs())
    );

    let (_, joint_matrix, _) =
        conditional_nll_joint_gradient_hessian(&matrix, &events, &eta, solver()).unwrap();
    let (_, joint_ode, _) =
        conditional_nll_joint_gradient_hessian(&ode, &events, &eta, solver()).unwrap();
    for (a, b) in joint_matrix.iter().zip(&joint_ode) {
        assert!((a - b).abs() < 1e-4 * (1.0 + a.abs()), "{a} vs {b}");
    }

    // Third order: the data-term tensor of both kernels agrees entry by entry.
    let third_matrix = conditional_nll_joint_third_order_derivatives(
        &matrix,
        &events,
        &eta,
        GradingPolicy::Dense,
        solver(),
    )
    .unwrap();
    let third_ode = conditional_nll_joint_third_order_derivatives(
        &ode,
        &events,
        &eta,
        GradingPolicy::Dense,
        solver(),
    )
    .unwrap();
    let n = joint_matrix.len();
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let a = third_matrix.d3[[i, j, k]];
                let b = third_ode.d3[[i, j, k]];
                assert!(
                    (a - b).abs() < 5e-3 * (1.0 + a.abs()),
                    "d3[{i},{j},{k}] {a} vs {b}"
                );
            }
        }
    }
}

#[test]
fn directional_derivative_agrees_with_the_joint_gradient() {
    let ode = generic_ode_plan();
    let events = subject(&records());
    let eta = [0.05];
    let (_, gradient, _) =
        conditional_nll_joint_gradient_hessian(&ode, &events, &eta, integrator()).unwrap();
    let direction: Vec<f64> = (0..gradient.len()).map(|i| 0.3 + 0.1 * i as f64).collect();
    let directional = conditional_nll_directional_derivative(
        &ode,
        &events,
        &eta,
        std::slice::from_ref(&direction),
        integrator(),
    )
    .unwrap();
    let expected: f64 = gradient.iter().zip(&direction).map(|(g, v)| g * v).sum();
    assert!(
        (directional[0] - expected).abs() < 1e-5 * (1.0 + expected.abs()),
        "{} vs {expected}",
        directional[0]
    );
}

/// The checkpointed adjoint carries one output row per endpoint. Parent and metabolite records
/// share their sampling times here (plus a censored, a missing and an excluded row), so the
/// adjoint's per-time columns hold two endpoints' seeds at once. Its `[fixed; residual; eta]`
/// gradient must equal the forward-mode joint gradient in every block, including each endpoint's
/// own residual coordinate.
#[test]
fn checkpointed_adjoint_gradient_matches_the_forward_joint_gradient_on_two_endpoints() {
    let ode = generic_ode_plan();
    let events = subject(&records());
    let eta = [0.05];
    let (_, forward, _) =
        conditional_nll_joint_gradient_hessian(&ode, &events, &eta, integrator()).unwrap();
    let adjoint = conditional_nll_adjoint_gradient(&ode, &events, &eta, integrator()).unwrap();
    assert_eq!(adjoint.len(), forward.len());
    for (index, (a, f)) in adjoint.iter().zip(&forward).enumerate() {
        assert!(
            (a - f).abs() < 1e-5 * (1.0 + f.abs()),
            "gradient[{index}]: adjoint {a} vs forward {f}"
        );
    }
    // Both residual coordinates carry gradient of their own; a single shared output row would
    // score every record on endpoint 0 and leave the second exactly zero.
    let p = ode.fixed_parameter_ids.len();
    assert!(adjoint[p].abs() > 1e-3 && adjoint[p + 1].abs() > 1e-3);
}
