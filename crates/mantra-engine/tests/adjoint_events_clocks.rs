//! Issue #451: the checkpointed adjoint through model events, moving switches, clocks, reads of
//! the event time and smoothly interpolated covariates, held to the dense forward gradient of the
//! same conditional objective (`conditional_nll_joint_gradient_hessian`), and through a moving
//! event to central differences of the objective itself.
//!
//! - a dose generated at a delay that moves with a random effect (its `(f- - f+) dtau` term);
//! - a dose generated where the state crosses a threshold, at once and after a delay (the crossing's
//!   state carries tangents of its own, owed to it by the later jump);
//! - a `model_event_reached` switch and its dose at one moving instant;
//! - a switch on the event time at a moving lag, with an input that grows with time;
//! - a clock (`time_since` a marker) on a negative timeline;
//! - a linearly interpolated series-backed covariate.
//!
//! A pass that applied a jump with no Jacobian, dropped a moving instant's term, kept a crossing's
//! state in the chunk's own block, read the event time on the moved timeline or held a covariate
//! at its chunk's opening value fails the comparison: each moves the gradient by far more than the
//! solver's tolerance.

use mantra_data::{compile_event_document, CanonicalEventDocument, SubjectEvents};
use mantra_engine::{
    conditional_nll, conditional_nll_adjoint_gradient, conditional_nll_joint_gradient_hessian,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, GenericOdeTolerances,
};
use serde_json::{json, Value};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");

fn bdf() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        first_order: GenericOdeSolverMethod::Bdf,
        ..GenericOdeSolverPolicy::default()
    }
}

fn read(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(format!("{ROOT}{path}")).unwrap()).unwrap()
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn subject_of(document: Value) -> SubjectEvents {
    let document: CanonicalEventDocument = serde_json::from_value(document).unwrap();
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

/// Worst `|adjoint - dense| / (1 + |dense|)`, and the adjoint gradient.
fn against_dense(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> (f64, Vec<f64>) {
    let adjoint = conditional_nll_adjoint_gradient(plan, subject, eta, bdf()).unwrap();
    let (_, dense, _) = conditional_nll_joint_gradient_hessian(plan, subject, eta, bdf()).unwrap();
    assert_eq!(adjoint.len(), dense.len());
    let error = adjoint
        .iter()
        .zip(&dense)
        .map(|(a, d)| (a - d).abs() / (1.0 + d.abs()))
        .fold(0.0, f64::max);
    (error, adjoint)
}

fn observation(row: usize, time: f64, value: f64) -> Value {
    json!({"subject": "1", "time": time, "order": 1, "source_row": row,
           "kind": "observation", "value": value})
}

fn dose(row: usize, time: f64, amount: f64) -> Value {
    json!({"subject": "1", "time": time, "order": 0, "source_row": row, "kind": "dose",
           "administration": "iv", "amount": amount})
}

/// A dose at time zero and observations at `times`, valued `value`.
fn dosed(amount: f64, times: &[f64], value: f64) -> SubjectEvents {
    let mut records = vec![dose(0, 0.0, amount)];
    for (k, &time) in times.iter().enumerate() {
        records.push(observation(k + 1, time, value));
    }
    subject_of(json!({"schema_version": "mantra.events/v1alpha5",
                      "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
                      "records": records}))
}

fn assert_agrees(label: &str, plan: &ExecutableModelPlan, subject: &SubjectEvents, eta: &[f64]) {
    let (error, adjoint) = against_dense(plan, subject, eta);
    assert!(error < 1e-5, "{label}: {error:e} ({adjoint:?})");
    assert!(
        adjoint.iter().any(|g| g.abs() > 1e-3),
        "{label}: {adjoint:?}"
    );
}

const RESCUE: &str = "validation/model_events/fixtures/rescue.model.json";
const RESCUE_EVENTS: &str = "validation/model_events/fixtures/rescue.events.json";

#[test]
fn a_generated_dose_at_a_moving_delay_carries_its_timing_term() {
    let plan = compile(&read(RESCUE));
    let subject = subject_of(read(RESCUE_EVENTS));
    for eta in [[0.1, 0.1], [-0.2, 0.25]] {
        assert_agrees(&format!("rescue at {eta:?}"), &plan, &subject, &eta);
    }
}

#[test]
fn the_gradient_through_a_moving_event_matches_central_differences() {
    let plan = compile(&read(RESCUE));
    let subject = subject_of(read(RESCUE_EVENTS));
    let eta = [0.1, 0.1];
    let adjoint = conditional_nll_adjoint_gradient(&plan, &subject, &eta, bdf()).unwrap();
    let tight = GenericOdeSolverPolicy {
        tolerances: GenericOdeTolerances {
            rtol: 1e-11,
            atol: 1e-13,
            ..bdf().tolerances
        },
        ..bdf()
    };
    let offset = adjoint.len() - eta.len();
    for j in 0..eta.len() {
        let h = 1e-5;
        let at = |step: f64| {
            let mut moved = eta;
            moved[j] += step;
            conditional_nll(&plan, &subject, &moved, tight).unwrap()
        };
        let fd = (at(h) - at(-h)) / (2.0 * h);
        let got = adjoint[offset + j];
        assert!(
            (got - fd).abs() <= 1e-4 * (1.0 + fd.abs()),
            "dNLL/dETA[{j}]: {got} against {fd}"
        );
    }
    // The delay's effect is not a rounding: the rescue moves the gradient in ETA_T.
    assert!(adjoint[offset + 1].abs() > 1e-2, "{adjoint:?}");
}

fn threshold_plan(delay: f64) -> ExecutableModelPlan {
    let mut model = read("validation/model_events/fixtures/threshold.model.json");
    model["scientific_model"]["model_events"][0]["events"][0]["delay"]["value"] = json!(delay);
    compile(&model)
}

#[test]
fn a_threshold_crossing_dose_is_carried_at_once_and_after_a_delay() {
    let subject = dosed(
        100.0,
        &[
            1.0, 2.0, 3.5, 5.0, 6.5, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0,
        ],
        30.0,
    );
    for delay in [0.0, 1.5] {
        let plan = threshold_plan(delay);
        let eta = vec![0.1; plan.eta_ids.len()];
        assert_agrees(&format!("delay {delay}"), &plan, &subject, &eta);
    }
}

#[test]
fn a_reached_switch_and_its_dose_share_one_moving_instant() {
    let plan = compile(&read("validation/model_events/fixtures/reached.model.json"));
    let subject = subject_of(read(RESCUE_EVENTS));
    assert_agrees("reached", &plan, &subject, &[0.1, 0.1]);
}

#[test]
fn a_switch_on_the_event_time_at_a_moving_lag_is_carried() {
    let plan = compile(&read("validation/clocks/fixtures/moving_switch.model.json"));
    let subject = subject_of(read("validation/clocks/fixtures/moving_switch.events.json"));
    for eta in [[0.0, 0.0], [0.15, -0.1]] {
        assert_agrees(&format!("moving switch at {eta:?}"), &plan, &subject, &eta);
    }
}

#[test]
fn every_time_reading_clock_fixture_agrees() {
    for name in ["sine_elimination", "delayed_input", "prehistory"] {
        let plan = compile(&read(&format!(
            "validation/clocks/fixtures/{name}.model.json"
        )));
        let mut events = read(&format!("validation/clocks/fixtures/{name}.events.json"));
        // `prehistory` observes the 60 days from birth before the first dose, where the amount
        // is zero and a proportional error has no density (issue #312): those are the next test's.
        events["records"]
            .as_array_mut()
            .unwrap()
            .retain(|r| r["kind"] != "observation" || r["time"].as_f64().unwrap() > 0.0);
        let subject = subject_of(events);
        let eta = vec![0.1; plan.eta_ids.len()];
        assert_agrees(name, &plan, &subject, &eta);
    }
}

/// A record's likelihood is asked at the record's own time, not its chunk's: a record with no
/// density 59.5 days before the timeline's origin is named there.
#[test]
fn a_record_is_named_at_its_own_time() {
    let plan = compile(&read("validation/clocks/fixtures/prehistory.model.json"));
    let subject = subject_of(read("validation/clocks/fixtures/prehistory.events.json"));
    let error = conditional_nll_adjoint_gradient(&plan, &subject, &[0.1], bdf())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("zero_residual_variance") && error.contains("time -59.5"),
        "{error}"
    );
}

/// A model that resolves its doses from the state (`dose_values`, issue #197) is chained through
/// the resolution's own terms, which read the event time only as a dose input's slope: a clock
/// there is refused by name, never read on the moved timeline.
#[test]
fn a_clock_under_resolved_doses_is_refused_by_name() {
    let plan = compile(&read("validation/clocks/fixtures/one_value.model.json"));
    let subject = subject_of(read("validation/clocks/fixtures/one_value.events.json"));
    let eta = vec![0.1; plan.eta_ids.len()];
    let error = conditional_nll_adjoint_gradient(&plan, &subject, &eta, bdf())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("issue #451") && error.contains("dose_values"),
        "{error}"
    );
}

/// The newborn's weight loss of the clocks' worked example (`clocks_first_step.rs`), its age read
/// as `time_since` a birth marker 80 h before the timeline's origin, where the state starts.
#[test]
fn a_clock_on_a_negative_timeline_is_read_on_the_subjects_own_time() {
    let parameter = |id: &str, value: f64, unit: &str, role: &str| {
        json!({"id": id, "value": value, "unit": {"symbol": unit},
               "domain": "positive", "role": role})
    };
    let fixed = |id: &str| json!({"op": "fixed", "id": id});
    let age = json!({"op": "time_since", "anchor": {"kind": "marker", "series": "BIRTH"},
                     "select": "first", "side": "after", "unit": {"symbol": "h"}});
    let loss = json!({"op": "add", "args": [
        {"op": "multiply", "args": [fixed("KM"),
            {"op": "divide", "numerator": age, "denominator": fixed("T50")}]},
        {"op": "multiply", "args": [fixed("KB"),
            {"op": "exp", "arg": {"op": "multiply", "args": [fixed("G"), age]}}]}]});
    let plan = compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "adjoint-clock",
            "parameters": [
                parameter("KM", 0.00199, "1/h", "structural"),
                parameter("T50", 46.3, "h", "structural"),
                parameter("KB", 4.82e-7, "1/h", "structural"),
                parameter("G", 0.0448, "1/h", "structural"),
                parameter("A0", 3.61, "mg", "structural"),
                parameter("SIGMA_PROP", 0.1, "1", "residual")],
            "random_effects": [{"id": "IIV", "effects": ["ETA_A"], "covariance": [[0.01]]}],
            "individual_parameters": [{"id": "A0_i", "unit": {"symbol": "mg"},
                "expression": {"op": "multiply", "args": [fixed("A0"),
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_A"}}]}}],
            "components": [{
                "kind": "generic_ode", "id": "W", "compartments": ["A"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    loss, {"op": "state", "id": "A"}]}}],
                "initial_state": {"A": {"source": "individual", "id": "A0_i"}},
                "dosing": {"mode": "direct", "dose_compartment": "A"},
                "state_units": {"A": {"symbol": "mg"}}}],
            "endpoints": [{"id": "DV", "component": "W", "prediction": {"compartment": {"id": "A"}},
                "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}]},
        "data_bindings": [], "capability_requirements": ["pk.generic_ode", "iiv.lognormal"],
        "extensions": {}
    }));
    let birth = -80.0;
    let mut records = vec![
        json!({"subject": "1", "time": birth, "order": -2, "source_row": 0,
               "kind": "state_start"}),
        json!({"subject": "1", "time": birth, "order": -1, "source_row": 1,
               "kind": "series_event", "series": "BIRTH"}),
    ];
    for (k, age) in [24.0, 48.0, 72.0, 96.0, 120.0, 144.0, 168.0]
        .iter()
        .enumerate()
    {
        records.push(observation(k + 2, birth + age, 3.0));
    }
    let subject = subject_of(json!({
        "schema_version": "mantra.events/v1alpha5",
        "timeline": {"origin": {"name": "first_dose"}},
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "BIRTH", "value": {"type": "marker"},
                    "missingness": {"policy": "forbidden"}}],
        "records": records
    }));
    assert_agrees("clock", &plan, &subject, &[0.1]);
}

const SERIES_MODEL: &str =
    "validation/covariates_time_varying/fixtures/oracle_generic_ode.model.json";

#[test]
fn a_smoothly_interpolated_covariate_is_read_at_each_instant_of_the_solve() {
    let mut model = read(SERIES_MODEL);
    model["scientific_model"]["covariates"] =
        json!([{"id": "WT", "imputation": {"smooth": {"curve": "linear"}}}]);
    let plan = compile(&model);
    let document = mantra_data::load_event_document(
        &std::fs::read(format!(
            "{ROOT}validation/covariates_time_varying/fixtures/oracle_series.events.json"
        ))
        .unwrap(),
    )
    .unwrap()
    .document;
    let population = mantra_data::compile_event_document(&document).unwrap();
    let plan =
        mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
            .unwrap();
    assert!(!population.subjects.is_empty());
    for subject in &population.subjects {
        let bound = mantra_engine::covariates::bind_subject_covariates(&plan, subject)
            .unwrap()
            .unwrap_or_else(|| plan.clone());
        let eta = vec![0.12; bound.eta_ids.len()];
        assert_agrees(&subject.subject.0, &bound, subject, &eta);
    }
}

// ---- Doses valued from the state (issue #326) ----

fn constant(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}

fn state_dose(read: &str, delay: Value, amount: Value) -> Value {
    json!({"delay": delay, "unit": {"symbol": "h"}, "state_read": read,
           "action": {"kind": "dose", "administration": "iv",
                      "amount": {"source": "expression", "expression": amount}}})
}

fn half_of_a() -> Value {
    json!({"op": "multiply", "args": [constant(0.5), {"op": "state", "id": "A"}]})
}

/// The rescue fixture with `rules` in place of its own.
fn rescue_with(rules: Value) -> ExecutableModelPlan {
    let mut model = read(RESCUE);
    model["scientific_model"]["model_events"] = rules;
    compile(&model)
}

/// A dose of 10 at time zero, a visit marker at 2 h and observations to 20 h.
fn visited() -> SubjectEvents {
    let mut records = vec![
        dose(0, 0.0, 10.0),
        json!({"subject": "1", "time": 2.0, "order": 0, "source_row": 1,
               "kind": "series_event", "series": "VISIT"}),
    ];
    for (k, t) in [1.0, 3.0, 5.0, 9.5, 12.0, 15.0, 20.0].iter().enumerate() {
        records.push(observation(k + 2, *t, 4.0));
    }
    subject_of(json!({"schema_version": "mantra.events/v1alpha5",
                      "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
                      "series": [{"id": "VISIT", "value": {"type": "marker"},
                                  "missingness": {"policy": "forbidden"}}],
                      "records": records}))
}

#[test]
fn a_value_read_before_its_moving_application_is_carried() {
    let plan = rescue_with(json!([{"id": "top_up", "trigger": {"kind": "state_start"},
        "events": [state_dose("before_application",
                              json!({"source": "individual", "id": "TRES_i"}),
                              half_of_a())]}]));
    assert_agrees("before application", &plan, &visited(), &[0.1, 0.1]);
}

/// Half of the amount where `A` first falls to 4 is given 1 h later, and a chained rule gives 1
/// more 2 h after that; then a tenth of the amount a moving rescue leaves, 1 h after it. Each
/// later jump reads the state of an earlier instant, whose own tangents carry what it owes.
#[test]
fn a_value_read_at_a_crossing_or_a_generated_parent_is_owed_to_that_instant() {
    let crossing = rescue_with(json!([
        {"id": "low", "lifecycle": "once",
         "trigger": {"kind": "threshold", "expression": {"op": "state", "id": "A"},
                     "threshold": {"source": "literal", "value": 4.0}, "direction": "falling"},
         "events": [state_dose("at_trigger", json!({"source": "literal", "value": 1.0}),
                               half_of_a())]},
        {"id": "then", "trigger": {"kind": "event", "rule": "low", "ordinal": 0},
         "events": [{"delay": {"source": "literal", "value": 2.0}, "unit": {"symbol": "h"},
                     "action": {"kind": "dose", "administration": "iv",
                                "amount": {"source": "literal", "value": 1.0}}}]}
    ]));
    assert_agrees("crossing", &crossing, &visited(), &[0.1, 0.1]);
    let parent = rescue_with(json!([
        {"id": "rescue", "trigger": {"kind": "state_start"},
         "events": [{"delay": {"source": "individual", "id": "TRES_i"}, "unit": {"symbol": "h"},
                     "action": {"kind": "dose", "administration": "iv",
                                "amount": {"source": "literal", "value": 5.0}}}]},
        {"id": "follow", "trigger": {"kind": "event", "rule": "rescue", "ordinal": 0},
         "events": [state_dose("at_trigger", json!({"source": "literal", "value": 1.0}),
                               json!({"op": "multiply", "args": [constant(0.1),
                                      {"op": "state", "id": "A"}]}))]}
    ]));
    assert_agrees("generated parent", &parent, &visited(), &[0.1, 0.1]);
}

/// A value read at a supplied record's instant (`at_trigger` on a visit) is a stop of its own in
/// the forward passes and is not carried by the adjoint: refused by name.
#[test]
fn a_value_read_at_a_records_instant_is_refused_by_name() {
    let plan = rescue_with(json!([{"id": "after_visit",
        "trigger": {"kind": "record", "anchor": {"kind": "marker", "series": "VISIT"},
                    "select": "each"},
        "events": [state_dose("at_trigger",
                              json!({"source": "individual", "id": "TRES_i"}),
                              half_of_a())]}]));
    let error = conditional_nll_adjoint_gradient(&plan, &visited(), &[0.1, 0.1], bdf())
        .unwrap_err()
        .to_string();
    assert!(error.contains("issue #451"), "{error}");
}

/// Model events under doses resolved from the state (`dose_values`, issue #197) are refused by
/// name.
#[test]
fn model_events_under_resolved_doses_are_refused_by_name() {
    let mut model = read(RESCUE);
    model["scientific_model"]["dose_values"] =
        json!({"amount": {"source": "literal", "value": 10.0}});
    let plan = compile(&model);
    let error = conditional_nll_adjoint_gradient(&plan, &visited(), &[0.1, 0.1], bdf())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("issue #451") && error.contains("model events"),
        "{error}"
    );
}
