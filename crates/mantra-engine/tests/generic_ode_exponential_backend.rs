//! Issue #139: a `generic_ode` component proved affine in its state, executed on the
//! matrix-exponential backend, against the integrator on the same model.
//!
//! `ExecutableModelPlan::with_generic_ode_backend` forces the backend onto a plan, so the same
//! model, events and parameters run through two algorithms that share nothing below the event
//! loop: an adaptive integrator of the derivative tape (with its own sensitivity, second-order and
//! jet solves), and a Padé scaling-and-squaring exponential of the generator `[[A, b + u], [0, 0]]`
//! whose entries are the affine proof's coefficient tape. The integrator runs at a tight
//! tolerance, so the two agree to what it resolves, at the value and at every derivative order
//! (first, joint second, joint third and fourth).
//!
//! A backend that drops the constant term, mis-places a coefficient, lands a dose in the wrong
//! compartment, reads a compartment instead of a declared output or ignores a covariate change
//! disagrees by far more than the tolerance; `the_comparison_detects_a_one_percent_change_in_a_rate`
//! confirms the comparison sees it.
use mantra_types::math;

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_joint_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, CompiledGenericOdeBackend, ExecutableModelPlan, GenericOdeSolverPolicy,
    GenericOdeTolerances, GradingPolicy, SemanticId,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};

/// Normwise relative agreement with the integrator at its tight tolerance, per order.
const TOLERANCE: [f64; 5] = [1e-8, 1e-8, 1e-8, 1e-7, 1e-7];

fn tight() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        tolerances: GenericOdeTolerances {
            rtol: 1e-11,
            atol: 1e-13,
            ..GenericOdeTolerances::default()
        },
        ..GenericOdeSolverPolicy::default()
    }
}

fn parameter(id: &str, value: f64, unit: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": "positive",
           "role": "structural"})
}

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

fn individual(id: &str) -> Value {
    json!({"op": "individual", "id": id})
}

fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}

fn times(args: Vec<Value>) -> Value {
    json!({"op": "multiply", "args": args})
}

fn over(numerator: Value, denominator: Value) -> Value {
    json!({"op": "divide", "numerator": numerator, "denominator": denominator})
}

fn minus(left: Value, right: Value) -> Value {
    json!({"op": "subtract", "left": left, "right": right})
}

fn plus(args: Vec<Value>) -> Value {
    json!({"op": "add", "args": args})
}

fn with_eta(id: &str, eta: &str) -> Value {
    times(vec![
        fixed(id),
        json!({"op": "exp", "arg": {"op": "random_effect", "id": eta}}),
    ])
}

fn compile(document: Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// A depot, a two-compartment disposition, an effect compartment and a turnover response that the
/// effect stimulates linearly:
///
/// ```text
/// Depot'      = -KA Depot
/// Central'    =  KA Depot - (CL + Q)/V1 Central + Q/V2 Peripheral
/// Peripheral' =  Q/V1 Central - Q/V2 Peripheral
/// Effect'     =  KE0 (Central / V1 - Effect)
/// Response'   =  KIN - KOUT Response + SLOPE Effect
/// ```
///
/// `A` is not a compartmental (Metzler, column-substochastic) matrix — the effect compartment
/// draws on the central concentration without removing amount — and `b = (0, 0, 0, 0, KIN)`. The
/// response starts at its baseline `KIN / KOUT`; IV doses land in `Central`, extravascular ones in
/// `Depot`. Two endpoints: the concentration `Central / V1`, an output of the state, and the
/// response compartment.
fn pkpd_model() -> ExecutableModelPlan {
    compile(pkpd_document())
}

fn pkpd_document() -> Value {
    let parameters = vec![
        parameter("CL", 3.0, "L/h"),
        parameter("V1", 15.0, "L"),
        parameter("Q", 6.0, "L/h"),
        parameter("V2", 40.0, "L"),
        parameter("KA", 1.3, "1/h"),
        parameter("KE0", 0.7, "1/h"),
        parameter("KIN", 4.0, "1/h"),
        parameter("KOUT", 0.4, "1/h"),
        parameter("SLOPE", 0.9, "L/h"),
        json!({"id": "SIGMA_PK", "value": 0.05, "unit": {"symbol": "mg/L"},
               "domain": "nonnegative", "role": "residual"}),
        json!({"id": "SIGMA_PD", "value": 0.2, "unit": {"symbol": "1"},
               "domain": "nonnegative", "role": "residual"}),
    ];
    let individuals = vec![
        json!({"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": with_eta("CL", "ETA_CL")}),
        json!({"id": "V1_i", "unit": {"symbol": "L"}, "expression": with_eta("V1", "ETA_V1")}),
        json!({"id": "Q_i", "unit": {"symbol": "L/h"}, "expression": fixed("Q")}),
        json!({"id": "V2_i", "unit": {"symbol": "L"}, "expression": fixed("V2")}),
        json!({"id": "KA_i", "unit": {"symbol": "1/h"}, "expression": with_eta("KA", "ETA_KA")}),
        json!({"id": "KE0_i", "unit": {"symbol": "1/h"}, "expression": fixed("KE0")}),
        json!({"id": "KIN_i", "unit": {"symbol": "1/h"}, "expression": with_eta("KIN", "ETA_KIN")}),
        json!({"id": "KOUT_i", "unit": {"symbol": "1/h"}, "expression": fixed("KOUT")}),
        json!({"id": "SLOPE_i", "unit": {"symbol": "L/h"}, "expression": fixed("SLOPE")}),
        json!({"id": "R0_i", "unit": {"symbol": "1"},
               "expression": over(individual("KIN_i"), individual("KOUT_i"))}),
    ];
    let concentration = over(state("Central"), individual("V1_i"));
    let derivatives = vec![
        json!({"op": "negate", "arg": times(vec![individual("KA_i"), state("Depot")])}),
        plus(vec![
            times(vec![individual("KA_i"), state("Depot")]),
            json!({"op": "negate", "arg": times(vec![
                over(plus(vec![individual("CL_i"), individual("Q_i")]), individual("V1_i")),
                state("Central")])}),
            times(vec![
                over(individual("Q_i"), individual("V2_i")),
                state("Peripheral"),
            ]),
        ]),
        minus(
            times(vec![
                over(individual("Q_i"), individual("V1_i")),
                state("Central"),
            ]),
            times(vec![
                over(individual("Q_i"), individual("V2_i")),
                state("Peripheral"),
            ]),
        ),
        times(vec![
            individual("KE0_i"),
            minus(concentration.clone(), state("Effect")),
        ]),
        plus(vec![
            individual("KIN_i"),
            json!({"op": "negate", "arg": times(vec![individual("KOUT_i"), state("Response")])}),
            times(vec![individual("SLOPE_i"), state("Effect")]),
        ]),
    ];
    let effects = ["ETA_CL", "ETA_V1", "ETA_KA", "ETA_KIN"];
    let covariance: Vec<Vec<f64>> = (0..effects.len())
        .map(|i| {
            (0..effects.len())
                .map(|j| if i == j { 0.06 } else { 0.0 })
                .collect()
        })
        .collect();
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "affine-pkpd", "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": effects, "covariance": covariance}],
            "individual_parameters": individuals,
            "components": [{
                "kind": "generic_ode", "id": "PKPD",
                "compartments": ["Depot", "Central", "Peripheral", "Effect", "Response"],
                "derivatives": derivatives,
                "dosing": {"mode": "routes",
                           "iv": {"compartment": "Central"},
                           "extravascular": {"kind": "direct", "compartment": "Depot"}},
                "initial_state": {"Response": {"source": "individual", "id": "R0_i"}}
            }],
            "interface": {"outputs": [
                {"id": "CONC", "unit": {"symbol": "mg/L"}, "expression": concentration}
            ]},
            "endpoints": [
                {"id": "DV_PK", "component": "PKPD", "prediction": {"output": {"id": "CONC"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_PK"}},
                {"id": "DV_PD", "component": "PKPD",
                 "prediction": {"compartment": {"id": "Response"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_PD"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

/// [`pkpd_model`] whose every extravascular dose is scaled by a bioavailability the model resolves
/// from the state just before the dose (issue #99): `F_i = F exp(ETA_F) / (1 + KFB Response)`, so a dose
/// given while the response is raised is absorbed less. The parameter reads the state, so it is
/// event-scoped and the derivatives never read it; the dose context carries it at every order.
fn pkpd_model_with_state_dependent_bioavailability() -> ExecutableModelPlan {
    let mut document = pkpd_document();
    let model = &mut document["scientific_model"];
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .extend([parameter("F", 0.8, "1"), parameter("KFB", 0.05, "1")]);
    model["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "F_i", "unit": {"symbol": "1"},
            "expression": over(
                with_eta("F", "ETA_F"),
                plus(vec![json!({"op": "constant", "value": 1.0}),
                          times(vec![fixed("KFB"), state("Response")])]))
        }));
    let block = &mut model["random_effects"][0];
    block["effects"]
        .as_array_mut()
        .unwrap()
        .push(json!("ETA_F"));
    let n = block["effects"].as_array().unwrap().len();
    block["covariance"] = json!((0..n)
        .map(|i| (0..n)
            .map(|j| if i == j { 0.06 } else { 0.0 })
            .collect::<Vec<f64>>())
        .collect::<Vec<_>>());
    // A route set scopes dose values to a route: here every extravascular dose.
    model["components"][0]["dosing"]["extravascular"]["dose_values"] =
        json!({"bioavailability": {"source": "individual", "id": "F_i"}});
    compile(document)
}

fn record(row: usize, time: f64, endpoint: Option<&str>, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: endpoint.map(|id| SemanticId(id.into())),
        subject: SubjectId("s1".into()),
        time,
        order: Some(row as i32),
        source_row: row,
        event,
    }
}

fn dose(administration: DoseAdministration, amount: f64, duration: Option<f64>) -> EventKind {
    EventKind::Dose {
        administration,
        amount: Some(amount),
        rate: None,
        duration,
        lag: None,
        bioavailability: None,
        tags: Default::default(),
    }
}

/// Records already in time order become one subject.
fn subject(events: Vec<(f64, Option<&str>, EventKind)>) -> SubjectEvents {
    let records: Vec<EventRecord> = events
        .into_iter()
        .enumerate()
        .map(|(row, (time, endpoint, event))| record(row, time, endpoint, event))
        .collect();
    compile_events(&records).unwrap().subjects.remove(0)
}

/// Observations of both endpoints at each of `times`.
fn observe(times: &[f64]) -> Vec<(f64, Option<&'static str>, EventKind)> {
    times
        .iter()
        .flat_map(|&time| {
            [
                (time, Some("DV_PK"), EventKind::Observation { value: 1.0 }),
                (time, Some("DV_PD"), EventKind::Observation { value: 1.0 }),
            ]
        })
        .collect()
}

fn eta(plan: &ExecutableModelPlan) -> Vec<f64> {
    (0..plan.eta_dimension())
        .map(|i| 0.12 * math::sin(i as f64 * 1.7 + 0.4) - 0.03)
        .collect()
}

/// `max |a - b| / max(|a|, |b|)` over the entries of one tensor; `0` where both are zero.
fn normwise(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let scale = a.iter().chain(b).fold(0.0_f64, |m, x| m.max(x.abs()));
    if scale == 0.0 {
        return 0.0;
    }
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
        / scale
}

fn flat(matrix: &[Vec<f64>]) -> Vec<f64> {
    matrix.iter().flatten().copied().collect()
}

/// The worst normwise disagreement of the two plans at each order: value, first, joint second,
/// joint third, joint fourth. `reference` runs under `solver`.
fn disagreement(
    reference: &ExecutableModelPlan,
    candidate: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: GenericOdeSolverPolicy,
) -> [f64; 5] {
    let eta = eta(reference);
    let mut worst = [0.0_f64; 5];

    let a = simulate_subject(reference, subject, &eta, solver).unwrap();
    let b = simulate_subject(candidate, subject, &eta, solver).unwrap();
    assert_eq!(a.len(), b.len());
    let values =
        |p: &[mantra_engine::Prediction]| p.iter().map(|p| p.prediction).collect::<Vec<_>>();
    for (x, y) in a.iter().zip(&b) {
        assert_eq!((x.time, x.source_row), (y.time, y.source_row));
        assert_eq!(x.record_state, y.record_state);
        assert_eq!(x.endpoint, y.endpoint);
    }
    worst[0] = normwise(&values(&a), &values(&b));
    assert!(
        values(&a).iter().any(|v| v.abs() > 1e-3),
        "the scenario must produce a visible signal"
    );

    let a = simulate_subject_with_sensitivities(reference, subject, &eta, solver).unwrap();
    let b = simulate_subject_with_sensitivities(candidate, subject, &eta, solver).unwrap();
    for (x, y) in a.iter().zip(&b) {
        let row = |p: &mantra_engine::PredictionSensitivity| {
            p.fixed_log_derivatives
                .iter()
                .chain(&p.eta_derivatives)
                .copied()
                .collect::<Vec<_>>()
        };
        worst[1] = worst[1].max(normwise(&row(x), &row(y)));
    }

    let a =
        simulate_subject_with_joint_second_order_sensitivities(reference, subject, &eta, solver)
            .unwrap();
    let b =
        simulate_subject_with_joint_second_order_sensitivities(candidate, subject, &eta, solver)
            .unwrap();
    for (x, y) in a.iter().zip(&b) {
        worst[1] = worst[1].max(normwise(&x.gradient, &y.gradient));
        worst[2] = worst[2].max(normwise(&flat(&x.hessian), &flat(&y.hessian)));
    }

    let a = simulate_subject_with_joint_higher_order_sensitivities(
        reference,
        subject,
        &eta,
        GradingPolicy::Dense,
        solver,
    )
    .unwrap();
    let b = simulate_subject_with_joint_higher_order_sensitivities(
        candidate,
        subject,
        &eta,
        GradingPolicy::Dense,
        solver,
    )
    .unwrap();
    for (x, y) in a.iter().zip(&b) {
        let n = x.dual.dimension();
        let (mut third, mut third_other, mut fourth, mut fourth_other) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in 0..n {
            for j in i..n {
                for k in j..n {
                    third.push(x.dual.d3[[i, j, k]]);
                    third_other.push(y.dual.d3[[i, j, k]]);
                    for l in k..n {
                        fourth.push(x.dual.d4[[i, j, k, l]]);
                        fourth_other.push(y.dual.d4[[i, j, k, l]]);
                    }
                }
            }
        }
        worst[0] = worst[0].max(normwise(&[x.dual.value], &[y.dual.value]));
        worst[3] = worst[3].max(normwise(&third, &third_other));
        worst[4] = worst[4].max(normwise(&fourth, &fourth_other));
    }
    worst
}

/// `plan` on the integrator, whatever compilation resolved: the reference every comparison here
/// holds the matrix exponential to.
fn integrated(plan: &ExecutableModelPlan) -> ExecutableModelPlan {
    plan.with_generic_ode_backend(CompiledGenericOdeBackend::Integrator)
        .unwrap()
}

fn exponential(plan: &ExecutableModelPlan) -> ExecutableModelPlan {
    plan.with_generic_ode_backend(CompiledGenericOdeBackend::MatrixExponential)
        .unwrap()
}

fn write_table(table: &str, rows: Vec<Value>) {
    if let Ok(directory) = std::env::var("MANTRA_GENERIC_ODE_AFFINE_TABLE_DIR") {
        std::fs::create_dir_all(&directory).unwrap();
        let path = std::path::Path::new(&directory).join(format!("{table}.json"));
        std::fs::write(
            path,
            serde_json::to_string_pretty(&json!(rows)).unwrap() + "\n",
        )
        .unwrap();
    }
}

fn orders(errors: &[f64; 5]) -> Value {
    json!({"value": errors[0], "first": errors[1], "second": errors[2], "third": errors[3],
           "fourth": errors[4]})
}

fn assert_agrees_with_the_integrator(
    label: &str,
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Value {
    let errors = disagreement(&integrated(plan), &exponential(plan), subject, tight());
    for (order, (error, tolerance)) in errors.iter().zip(TOLERANCE).enumerate() {
        assert!(
            *error <= tolerance,
            "{label}: order {order} disagrees by {error:e} (tolerance {tolerance:e}): {errors:?}"
        );
    }
    json!({"scenario": label, "errors": orders(&errors)})
}

fn pkpd_scenarios() -> Vec<(&'static str, SubjectEvents)> {
    use DoseAdministration::{Extravascular, Iv};
    let mut bolus = vec![(0.0, None, dose(Iv, 100.0, None))];
    bolus.extend(observe(&[0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]));
    let mut oral = vec![(0.0, None, dose(Extravascular, 200.0, None))];
    oral.extend(observe(&[0.5, 1.0, 2.0, 3.0]));
    oral.push((6.0, None, dose(Extravascular, 200.0, None)));
    oral.extend(observe(&[7.0, 9.0, 12.0, 24.0, 36.0]));
    let mut infusions = vec![(0.0, None, dose(Iv, 60.0, Some(2.0)))];
    infusions.extend(observe(&[0.5, 1.5]));
    infusions.push((1.75, None, dose(Iv, 30.0, Some(1.0))));
    infusions.extend(observe(&[2.0, 2.5, 3.0, 6.0, 12.0]));
    infusions.push((12.0, None, dose(Extravascular, 80.0, Some(4.0))));
    infusions.extend(observe(&[13.0, 16.0, 20.0, 30.0]));
    let mut resets = vec![(0.0, None, dose(Iv, 100.0, None))];
    resets.extend(observe(&[1.0, 4.0]));
    resets.push((
        5.0,
        None,
        EventKind::Reset {
            compartments: vec!["Effect".into()],
            assignment: None,
            steady_state: None,
        },
    ));
    resets.extend(observe(&[6.0, 9.0]));
    resets.push((
        10.0,
        None,
        EventKind::Reset {
            compartments: Vec::new(),
            assignment: None,
            steady_state: None,
        },
    ));
    resets.push((10.0, None, dose(Extravascular, 150.0, None)));
    resets.extend(observe(&[11.0, 14.0, 24.0]));
    vec![
        ("IV bolus", subject(bolus)),
        ("two oral doses", subject(oral)),
        (
            "overlapping infusions and a zero-order oral dose",
            subject(infusions),
        ),
        ("partial and full resets to the baseline", subject(resets)),
    ]
}

#[test]
fn the_pkpd_model_is_proved_affine_with_a_constant_input() {
    let plan = pkpd_model();
    let form = plan
        .generic_ode_affine_state()
        .unwrap()
        .form()
        .expect("proved affine");
    // Depot (1), Central (3), Peripheral (2), Effect (2), Response (2).
    assert_eq!(form.nonzero_rates(), 10);
    assert_eq!(form.constant_terms(), 1);
}

#[test]
fn every_pkpd_scenario_agrees_with_the_integrator_at_every_order() {
    let plan = pkpd_model();
    let rows = pkpd_scenarios()
        .iter()
        .map(|(label, subject)| assert_agrees_with_the_integrator(label, &plan, subject))
        .collect();
    write_table("integrator_agreement_pkpd", rows);
}

#[test]
fn a_dose_resolved_from_the_pre_dose_state_agrees_with_the_integrator() {
    use DoseAdministration::{Extravascular, Iv};
    let plan = pkpd_model_with_state_dependent_bioavailability();
    let mut events = vec![(0.0, None, dose(Extravascular, 200.0, None))];
    events.extend(observe(&[1.0, 3.0]));
    events.push((4.0, None, dose(Iv, 50.0, None)));
    events.extend(observe(&[5.0]));
    events.push((8.0, None, dose(Extravascular, 200.0, None)));
    events.extend(observe(&[9.0, 12.0, 24.0]));
    let row = assert_agrees_with_the_integrator(
        "bioavailability resolved from the pre-dose response",
        &plan,
        &subject(events),
    );
    write_table("integrator_agreement_state_dependent_dose", vec![row]);
}

/// The first `subjects` subjects of a checked-in model and event document, each bound to its own
/// covariates as the population evaluators bind them.
fn fixture_subjects(
    model: &str,
    events: &str,
    subjects: usize,
) -> Vec<(ExecutableModelPlan, SubjectEvents)> {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let plan = load_model_package(&std::fs::read(format!("{root}{model}")).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document =
        mantra_data::load_event_document(&std::fs::read(format!("{root}{events}")).unwrap())
            .unwrap()
            .document;
    let population = mantra_data::compile_event_document(&document).unwrap();
    let plan =
        mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
            .unwrap();
    population
        .subjects
        .into_iter()
        .take(subjects)
        .map(|subject| {
            let bound = mantra_engine::covariates::bind_subject_covariates(&plan, &subject)
                .unwrap()
                .unwrap_or_else(|| plan.clone());
            (bound, subject)
        })
        .collect()
}

#[test]
fn a_step_series_covariate_and_a_categorical_one_agree_with_the_integrator() {
    let cases = [
        (
            "step-series covariate (oracle_generic_ode)",
            "validation/covariates_time_varying/fixtures/oracle_generic_ode.model.json",
            "validation/covariates_time_varying/fixtures/oracle_series.events.json",
        ),
        (
            "categorical covariate (initial_sex_categorical_generic_ode)",
            "validation/categorical_covariates/fixtures/initial_sex_categorical_generic_ode.model.json",
            "validation/categorical_covariates/fixtures/population_sex_generic_ode.events.json",
        ),
    ];
    let mut rows = Vec::new();
    for (label, model, events) in cases {
        let mut worst = [0.0_f64; 5];
        for (plan, subject) in fixture_subjects(model, events, 4) {
            assert!(plan.generic_ode_affine_state().unwrap().form().is_some());
            let errors = disagreement(&integrated(&plan), &exponential(&plan), &subject, tight());
            for (total, error) in worst.iter_mut().zip(errors) {
                *total = total.max(error);
            }
        }
        for (order, (error, tolerance)) in worst.iter().zip(TOLERANCE).enumerate() {
            assert!(
                *error <= tolerance,
                "{label}: order {order} disagrees by {error:e}: {worst:?}"
            );
        }
        rows.push(json!({"scenario": label, "errors": orders(&worst)}));
    }
    write_table("integrator_agreement_covariates", rows);
}

#[test]
fn the_comparison_detects_a_one_percent_change_in_a_rate() {
    // The same model with KOUT one percent faster, held to the original: the comparison must see
    // it at the value, or the agreement above says nothing.
    let plan = pkpd_model();
    let mut document = serde_json::to_value(&plan.model).unwrap();
    for parameter in document["parameters"].as_array_mut().unwrap() {
        if parameter["id"] == "KOUT" {
            parameter["value"] = json!(0.404);
        }
    }
    let changed = exponential(&compile(json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": document,
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })));
    let (_, subject) = &pkpd_scenarios()[0];
    let eta = eta(&plan);
    let a = simulate_subject(&plan, subject, &eta, tight()).unwrap();
    let b = simulate_subject(&changed, subject, &eta, tight()).unwrap();
    let error = normwise(
        &a.iter().map(|p| p.prediction).collect::<Vec<_>>(),
        &b.iter().map(|p| p.prediction).collect::<Vec<_>>(),
    );
    assert!(
        error > 1e3 * TOLERANCE[0],
        "a 1% rate change moved the value by only {error:e}"
    );
}

/// The reference's coordinates: `log CL`, `log KE0` and `log SLOPE`, which are positions 0, 5 and 8
/// of the joint `[fixed_log; eta]` coordinate. Between them they move a disposition rate, the
/// effect compartment's non-compartmental draw on the central concentration and the response
/// row's coupling, and none of them moves the baseline `KIN / KOUT`, which the reference starts
/// from as data.
const REFERENCE_COORDINATES: [usize; 3] = [0, 5, 8];

/// `d^|orders| A / d(log CL)^a d(log KE0)^b d(log SLOPE)^c` of [`pkpd_model`]'s system at its
/// population values, augmented by a sixth state held at one whose column is the constant term
/// `b`, so `y' = A y + b` is the homogeneous system the reference solves. Each entry is a sum of
/// monomials in the parameters, so a log-coordinate derivative multiplies a monomial by its
/// exponent per differentiation and removes one that does not depend on the coordinate.
fn pkpd_generator_derivative(orders: &[u32]) -> Vec<Vec<f64>> {
    let (cl, v1, q, v2, ka, ke0, kin, kout, slope) =
        (3.0, 15.0, 6.0, 40.0, 1.3, 0.7, 4.0, 0.4, 0.9);
    let mut a = vec![vec![0.0; 6]; 6];
    let mut term = |row: usize, column: usize, value: f64, exponents: [i32; 3]| {
        let mut factor = 1.0;
        for (exponent, order) in exponents.iter().zip(orders) {
            if *order > 0 {
                if *exponent == 0 {
                    return;
                }
                factor *= f64::from(*exponent).powi(*order as i32);
            }
        }
        a[row][column] += factor * value;
    };
    term(0, 0, -ka, [0, 0, 0]);
    term(1, 0, ka, [0, 0, 0]);
    term(1, 1, -cl / v1, [1, 0, 0]);
    term(1, 1, -q / v1, [0, 0, 0]);
    term(1, 2, q / v2, [0, 0, 0]);
    term(2, 1, q / v1, [0, 0, 0]);
    term(2, 2, -q / v2, [0, 0, 0]);
    term(3, 1, ke0 / v1, [0, 1, 0]);
    term(3, 3, -ke0, [0, 1, 0]);
    term(4, 3, slope, [0, 0, 1]);
    term(4, 4, -kout, [0, 0, 0]);
    term(4, 5, kin, [0, 0, 0]);
    a
}

/// Per order, the worst normwise error of `plan`'s two endpoints and their derivatives in the
/// reference coordinates against `mantra_reference::ode::linear_ode_state_and_higher_order_
/// sensitivity` (a Taylor exponential of the block-augmented sensitivity system, sharing nothing
/// with either backend), after one IV bolus from the baseline.
fn pkpd_reference_error(plan: &ExecutableModelPlan, solver: GenericOdeSolverPolicy) -> [f64; 5] {
    const DOSE: f64 = 100.0;
    let observed = [0.25, 1.0, 3.0, 8.0, 24.0, 48.0];
    let mut events = vec![(0.0, None, dose(DoseAdministration::Iv, DOSE, None))];
    events.extend(observe(&observed));
    let subject = subject(events);
    let eta = vec![0.0; plan.eta_dimension()];
    let passes = simulate_subject_with_joint_higher_order_sensitivities(
        plan,
        &subject,
        &eta,
        GradingPolicy::Dense,
        solver,
    )
    .unwrap();
    let a0 = pkpd_generator_derivative(&[0, 0, 0]);
    let y0 = [0.0, DOSE, 0.0, 0.0, 4.0 / 0.4, 1.0];
    let mut worst = [0.0_f64; 5];
    for (pair, t) in passes.chunks(2).zip(observed) {
        let reference = mantra_reference::ode::linear_ode_state_and_higher_order_sensitivity(
            &a0,
            3,
            4,
            &pkpd_generator_derivative,
            &y0,
            t,
        );
        // DV_PK reads Central / V1 (V1 is not a reference coordinate); DV_PD reads Response.
        for (pass, (state, scale)) in pair.iter().zip([(1, 1.0 / 15.0), (4, 1.0)]) {
            let mut per_order: [(Vec<f64>, Vec<f64>); 5] = Default::default();
            for (index, block) in &reference {
                let expected = block[state] * scale;
                let at: Vec<usize> = index.iter().map(|i| REFERENCE_COORDINATES[*i]).collect();
                let actual = match at.as_slice() {
                    [] => pass.dual.value,
                    [i] => pass.dual.d1[*i],
                    [i, j] => pass.dual.d2[*i][*j],
                    [i, j, k] => pass.dual.d3[[*i, *j, *k]],
                    [i, j, k, l] => pass.dual.d4[[*i, *j, *k, *l]],
                    _ => unreachable!(),
                };
                per_order[at.len()].0.push(actual);
                per_order[at.len()].1.push(expected);
            }
            for (order, (actual, expected)) in per_order.iter().enumerate() {
                worst[order] = worst[order].max(normwise(actual, expected));
            }
        }
    }
    worst
}

/// What the reference allows the matrix-exponential backend at every order, normwise relative:
/// the agreement two exact algorithms reach in floating point.
const REFERENCE_TOLERANCE: f64 = 1e-11;

#[test]
fn the_matrix_exponential_backend_against_the_reference_through_fourth_order() {
    let plan = pkpd_model();
    let errors = pkpd_reference_error(&exponential(&plan), GenericOdeSolverPolicy::default());
    assert!(
        errors.iter().all(|error| *error < REFERENCE_TOLERANCE),
        "{errors:?}"
    );
    // The integrator against the same reference, at its default and its tight tolerance: the
    // agreement it can be held to, recorded beside the exponential's.
    let default = pkpd_reference_error(&integrated(&plan), GenericOdeSolverPolicy::default());
    let tight_errors = pkpd_reference_error(&integrated(&plan), tight());
    write_table(
        "reference_pkpd",
        vec![
            json!({"backend": "matrix exponential", "tolerance": REFERENCE_TOLERANCE,
                   "error": orders(&errors)}),
            json!({"backend": "integrator (default tolerance)", "error": orders(&default)}),
            json!({"backend": "integrator (rtol 1e-11)", "error": orders(&tight_errors)}),
        ],
    );
}

/// The authored `matrix_exponential` twin of the two-compartment fixture: the same parameters and
/// random effect, its rates written as transfers and an elimination. Both run the same event loop
/// and step, so they differ only in how the generator is built — the authored component from its
/// declared edges, the `generic_ode` from the affine proof's coefficient tape — and agree to
/// rounding wherever the proof placed every coefficient.
#[test]
fn the_two_compartment_fixture_reproduces_its_authored_matrix_exponential_twin() {
    let load = |path: &str| {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
        load_model_package(&std::fs::read(format!("{root}{path}")).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    };
    let ode = exponential(&load("fixtures/two_compartment_iv_bolus.model.json"));
    let twin = load("fixtures/two_compartment_matrix_exponential.model.json");
    use DoseAdministration::Iv;
    let mut events = vec![(0.0, None, dose(Iv, 100.0, None))];
    events.extend(
        [0.5, 1.0, 2.0, 4.0]
            .iter()
            .map(|&t| (t, None, EventKind::Observation { value: 1.0 })),
    );
    events.push((6.0, None, dose(Iv, 50.0, Some(2.0))));
    events.extend(
        [7.0, 8.0, 12.0, 24.0]
            .iter()
            .map(|&t| (t, None, EventKind::Observation { value: 1.0 })),
    );
    let errors = disagreement(
        &twin,
        &ode,
        &subject(events),
        GenericOdeSolverPolicy::default(),
    );
    assert!(errors.iter().all(|error| *error < 1e-12), "{errors:?}");
    write_table(
        "authored_twin",
        vec![
            json!({"scenario": "two-compartment fixture against its matrix_exponential twin",
                    "errors": orders(&errors)}),
        ],
    );
}

/// Compilation resolves the matrix exponential for a component it proved affine, says so in a
/// notice, and leaves a nonlinear one on the integrator without one (issue #139).
#[test]
fn compilation_resolves_the_matrix_exponential_for_a_proved_affine_component() {
    use mantra_model::{CompilationNoticeCode, ExecutionBackend};
    let plan = pkpd_model();
    assert_eq!(
        plan.kernel.resolved_backend(),
        Some(ExecutionBackend::MatrixExponential)
    );
    let notices = plan.compilation_notices();
    assert_eq!(notices.len(), 1, "{notices:?}");
    assert_eq!(
        notices[0].code,
        CompilationNoticeCode::ProvedAffineMatrixExponentialBackend
    );
    assert_eq!(notices[0].authored_kind, "generic_ode");
    assert_eq!(notices[0].peripheral_count, None);
    let serialized = serde_json::to_value(&notices[0]).unwrap();
    assert_eq!(
        serialized["code"],
        "proved_affine_matrix_exponential_backend"
    );
    assert_eq!(serialized["resolved_backend"], "matrix_exponential");
    assert!(serialized.get("peripheral_count").is_none());

    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let nonlinear = load_model_package(
        &std::fs::read(format!(
            "{root}fixtures/one_compartment_iv_bolus_michaelis_menten.model.json"
        ))
        .unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap();
    assert_eq!(
        nonlinear.kernel.resolved_backend(),
        Some(ExecutionBackend::Integrator)
    );
    assert!(nonlinear.compilation_notices().is_empty());
}

/// The runtime policy's `backend = integrator` integrates a proved-affine component: the result is
/// the integrator's, bit for bit, and differs from the exponential's by the integrator's error.
#[test]
fn the_runtime_policy_can_ask_for_the_integrator() {
    let plan = pkpd_model();
    let (_, subject) = &pkpd_scenarios()[1];
    let eta = eta(&plan);
    let values = |plan: &ExecutableModelPlan, solver| {
        simulate_subject(plan, subject, &eta, solver)
            .unwrap()
            .iter()
            .map(|p| p.prediction)
            .collect::<Vec<_>>()
    };
    let integrator = GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    };
    let overridden = values(&plan, integrator);
    assert_eq!(
        overridden,
        values(&integrated(&plan), GenericOdeSolverPolicy::default())
    );
    let automatic = values(&plan, GenericOdeSolverPolicy::default());
    assert_eq!(
        automatic,
        values(&exponential(&plan), GenericOdeSolverPolicy::default())
    );
    let gap = normwise(&overridden, &automatic);
    assert!(gap > 0.0 && gap < 1e-6, "{gap:e}");
}

/// The integrator-only primitives refuse, by name, a component the matrix exponential executes,
/// and run under the integrator override (issue #139).
#[test]
fn the_integrator_only_primitives_refuse_the_matrix_exponential_by_name() {
    let plan = pkpd_model();
    let (_, subject) = &pkpd_scenarios()[0];
    let eta = eta(&plan);
    let error = mantra_engine::conditional_nll_adjoint_gradient(
        &plan,
        subject,
        &eta,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("conditional_nll_adjoint_gradient"),
        "{error}"
    );
    assert!(error.contains("matrix-exponential backend"), "{error}");
    let directions = vec![vec![
        1.0;
        plan.fixed_parameter_ids.len() + plan.eta_dimension()
    ]];
    let error = mantra_engine::simulate_subject_with_directional_sensitivities(
        &plan,
        subject,
        &eta,
        &directions,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("matrix-exponential backend"), "{error}");
    // Under the override the backend no longer refuses it, and the adjoint evaluates this model's
    // output endpoint (issue #329, slice 5): the dense gradient on the integrator.
    let integrator = GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    };
    let adjoint =
        mantra_engine::conditional_nll_adjoint_gradient(&plan, subject, &eta, integrator).unwrap();
    let (_, dense, _) =
        mantra_engine::conditional_nll_joint_gradient_hessian(&plan, subject, &eta, integrator)
            .unwrap();
    for (a, d) in adjoint.iter().zip(&dense) {
        assert!(
            (a - d).abs() <= 1e-5 * (1.0 + d.abs()),
            "adjoint {a} against dense {d}"
        );
    }
}
