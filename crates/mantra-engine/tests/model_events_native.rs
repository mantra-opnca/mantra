//! Issue #332: a closed-form kernel runs the events its model's rules generate itself, where every
//! rule's schedule is known before the solve. Each kernel is held to three routes that share none
//! of its event handling: the same model written as the `generic_ode` it solves, with the same
//! rules (the integrator's stops and jumps); the closed form without rules given the generated
//! events as supplied records; and, for an instant that moves, the written-out derivatives.

use mantra_data::{compile_event_document, CanonicalEventDocument, SegmentedPopulation};
use mantra_engine::{
    simulate_subject, simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_joint_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, CompiledComponent, ExecutableModelPlan, GenericOdeSolverPolicy,
    GenericOdeTolerances, GradingPolicy, RuntimePolicy,
};
use mantra_types::math;
use serde_json::{json, Value};

/// A kernel under test: its name, its package, the administration of its doses, a compartment a
/// partial reset names, and whether composition's lowering writes it as a `generic_ode` (the
/// zero-order clamp has no smooth right-hand side, so that kernel is held to the written-out
/// derivatives and to itself alone).
struct Kind {
    name: &'static str,
    package: &'static [u8],
    administration: &'static str,
    partial_reset: &'static str,
    lowers: bool,
}

const KINDS: &[Kind] = &[
    Kind {
        name: "one_compartment_linear (oral)",
        package: include_bytes!("../../../fixtures/one_compartment_oral.model.json"),
        administration: "extravascular",
        partial_reset: "depot",
        lowers: true,
    },
    Kind {
        name: "one_compartment_linear (iv, initial state)",
        package: include_bytes!("../../../fixtures/one_compartment_iv_initial_state.model.json"),
        administration: "iv",
        partial_reset: "central",
        lowers: true,
    },
    Kind {
        name: "one_compartment_michaelis_menten",
        package: include_bytes!(
            "../../../fixtures/one_compartment_michaelis_menten_multi_dose.model.json"
        ),
        administration: "iv",
        partial_reset: "central",
        lowers: true,
    },
    Kind {
        name: "one_compartment_zero_order_elimination",
        package: include_bytes!(
            "../../../fixtures/one_compartment_zero_order_elimination_multi_dose.model.json"
        ),
        administration: "iv",
        partial_reset: "central",
        lowers: false,
    },
    Kind {
        name: "mammillary_linear (direct)",
        package: include_bytes!("../../../fixtures/mammillary_two_compartment.model.json"),
        administration: "iv",
        partial_reset: "peripheral_1",
        lowers: true,
    },
    Kind {
        name: "mammillary_linear (depot route)",
        package: include_bytes!("../../../fixtures/mammillary_multi_route_depot.model.json"),
        administration: "extravascular",
        partial_reset: "depot_1",
        lowers: true,
    },
    Kind {
        name: "mammillary_linear (split depots)",
        package: include_bytes!("../../../fixtures/mammillary_multi_depot_absorption.model.json"),
        administration: "extravascular",
        partial_reset: "depot_2",
        lowers: false,
    },
    Kind {
        name: "matrix_exponential (routes)",
        package: include_bytes!(
            "../../../fixtures/two_compartment_depot_matrix_exponential_multi_route.model.json"
        ),
        administration: "extravascular",
        partial_reset: "Peripheral",
        lowers: true,
    },
];

/// The split-depot kind with a release window on its second depot: its share of each dose enters
/// over three hours starting half an hour after the dose arrives.
fn released(rules: Value) -> Value {
    let kind = &KINDS[6];
    assert_eq!(kind.name, "mammillary_linear (split depots)");
    let mut model = model(kind, rules);
    model["scientific_model"]["components"][0]["dosing"]["depots"][1]["release"] = json!({
        "duration": {"source": "literal", "value": 3.0},
        "lag": {"source": "literal", "value": 0.5}});
    model
}

/// The kinds the lowering writes as a `generic_ode`, which is their second oracle.
fn lowered_kinds() -> impl Iterator<Item = &'static Kind> {
    KINDS.iter().filter(|kind| kind.lowers)
}

fn policy() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        tolerances: GenericOdeTolerances {
            rtol: 1e-12,
            atol: 1e-14,
            ..GenericOdeTolerances::default()
        },
        ..GenericOdeSolverPolicy::default()
    }
}

/// The kind's model with `rules` and a rule delay `TRES_i = 6.123 exp(ETA_T)`, its effect the
/// last of the subject block.
fn model(kind: &Kind, rules: Value) -> Value {
    let mut model: Value = serde_json::from_slice(kind.package).unwrap();
    let science = &mut model["scientific_model"];
    science["parameters"].as_array_mut().unwrap().push(
        json!({"id": "TRES", "value": 6.123, "unit": {"symbol": "h"},
                 "domain": "positive", "role": "structural"}),
    );
    science["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "TRES_i", "unit": {"symbol": "h"},
            "expression": {"op": "multiply", "args": [
                {"op": "fixed", "id": "TRES"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_T"}}]}}));
    let block = &mut science["random_effects"][0];
    block["effects"]
        .as_array_mut()
        .unwrap()
        .push(json!("ETA_T"));
    let rows = block["covariance"].as_array_mut().unwrap();
    let width = rows.len();
    for row in rows.iter_mut() {
        row.as_array_mut().unwrap().push(json!(0.0));
    }
    let mut last = vec![0.0; width + 1];
    last[width] = 0.0025;
    rows.push(json!(last));
    science["model_events"] = rules;
    model
}

fn compile(model: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// The plan as authored, which must run its rules on its own kernel.
fn native(kind: &Kind, rules: Value) -> ExecutableModelPlan {
    let plan = compile(&model(kind, rules));
    assert!(
        !matches!(plan.kernel, CompiledComponent::GenericOde(_)),
        "{} was lowered: {:?}",
        kind.name,
        plan.compilation_notices()
    );
    assert!(!plan
        .compilation_notices()
        .iter()
        .any(|n| serde_json::to_value(n).unwrap()["code"] == "lowered_for_model_events"));
    plan
}

/// The same model and rules, written as the `generic_ode` it solves.
fn as_generic_ode(plan: &ExecutableModelPlan) -> ExecutableModelPlan {
    let (lowered, _) = mantra_model::composition::lower::lower_model(&plan.model).unwrap();
    let plan = compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": lowered, "data_bindings": [],
        "capability_requirements": [], "extensions": {}}));
    assert!(matches!(plan.kernel, CompiledComponent::GenericOde(_)));
    assert!(!plan.model.model_events.is_empty());
    plan
}

fn event(delay: Value, action: Value) -> Value {
    json!({"delay": delay, "unit": {"symbol": "h"}, "action": action})
}

fn literal(value: f64) -> Value {
    json!({"source": "literal", "value": value})
}

fn moving() -> Value {
    json!({"source": "individual", "id": "TRES_i"})
}

fn dose_action(kind: &Kind, amount: f64) -> Value {
    json!({"kind": "dose", "administration": kind.administration, "amount": literal(amount)})
}

/// Rules of every native trigger and action: two doses and a breakpoint after the state start; at
/// each supplied dose a dose; and, from the first rule's second event, a partial reset, a full
/// one and a dose at one instant, in that order. `first` is the first rule's delay.
fn rules(kind: &Kind, first: Value) -> Value {
    json!([
        {"id": "start", "trigger": {"kind": "state_start"}, "events": [
            event(first.clone(), dose_action(kind, 40.0)),
            event(first, dose_action(kind, 15.0)),
            event(literal(9.7), json!({"kind": "breakpoint"}))]},
        {"id": "each",
         "trigger": {"kind": "record", "anchor": {"kind": "dose", "basis": "record"},
                     "select": "each"},
         "events": [event(literal(2.75), dose_action(kind, 12.5))]},
        {"id": "partial", "trigger": {"kind": "event", "rule": "start", "ordinal": 1},
         "events": [event(literal(1.5),
                          json!({"kind": "reset", "compartments": [kind.partial_reset]}))]},
        {"id": "full", "priority": 1, "trigger": {"kind": "event", "rule": "start", "ordinal": 1},
         "events": [event(literal(9.0), json!({"kind": "reset", "compartments": "all"})),
                    event(literal(9.0), dose_action(kind, 30.0))]},
        {"id": "late", "trigger": {"kind": "state_start"},
         "events": [event(literal(500.0), dose_action(kind, 1000.0))]}
    ])
}

const TIMES: [f64; 9] = [1.0, 3.0, 5.0, 7.0, 8.0, 11.0, 14.5, 18.0, 24.0];

fn supplied(kind: &Kind) -> Vec<Value> {
    let mut records: Vec<Value> = [(0.0, 100.0), (12.0, 80.0)]
        .into_iter()
        .enumerate()
        .map(|(row, (time, amount))| {
            json!({"time": time, "order": 0, "source_row": 900 + row, "kind": "dose",
                   "administration": kind.administration, "amount": amount})
        })
        .collect();
    records.extend(TIMES.iter().enumerate().map(|(row, time)| {
        json!({"time": time, "order": 1, "source_row": row + 1, "kind": "observation",
               "value": 1.0 + 0.1 * row as f64})
    }));
    records
}

fn population(subjects: Vec<Vec<Value>>) -> SegmentedPopulation {
    let mut records = Vec::new();
    for (index, rows) in subjects.into_iter().enumerate() {
        for mut row in rows {
            row["subject"] = json!((index + 1).to_string());
            row["source_row"] = json!(row["source_row"].as_u64().unwrap() + 1000 * index as u64);
            records.push(row);
        }
    }
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records}))
    .unwrap();
    compile_event_document(&document).unwrap()
}

fn eta(plan: &ExecutableModelPlan) -> Vec<f64> {
    (0..plan.eta_dimension())
        .map(|k| [0.12, -0.08, 0.05, -0.03, 0.07][k % 5])
        .collect()
}

fn close(got: f64, want: f64, scale: f64, tolerance: f64, what: &str) {
    assert!(
        (got - want).abs() <= tolerance * (1.0 + scale),
        "{what}: {got} against {want}"
    );
}

/// With literal delays the generated events are at data times: the kernel without rules, given
/// them as records, is the exact answer at every derivative order.
#[test]
fn a_native_kernel_equals_itself_given_the_events_as_records() {
    for kind in KINDS {
        let plan = native(kind, rules(kind, literal(6.123)));
        let twin = compile(&model(kind, json!([])));
        // The table written out by hand from the rules.
        let t = 6.123;
        let dose = |time: f64, amount: f64, order: i64| {
            json!({"time": time, "order": order, "kind": "dose",
                   "administration": kind.administration, "amount": amount})
        };
        let mut table = vec![
            dose(t, 40.0, 0),
            dose(t, 15.0, 1),
            dose(2.75, 12.5, 0),
            dose(12.0 + 2.75, 12.5, 0),
            json!({"time": t + 1.5, "order": 0, "kind": "reset",
                   "compartments": [kind.partial_reset]}),
            json!({"time": t + 9.0, "order": 0, "kind": "reset", "compartments": []}),
            dose(t + 9.0, 30.0, 1),
        ];
        for (row, record) in table.iter_mut().enumerate() {
            record["source_row"] = json!(100 + row);
        }
        let ruled = &population(vec![supplied(kind)]).subjects[0];
        table.extend(supplied(kind));
        let tabled = &population(vec![table]).subjects[0];
        let eta = eta(&plan);
        let value = |p: &ExecutableModelPlan, s| simulate_subject(p, s, &eta, policy()).unwrap();
        for (got, want) in value(&plan, ruled).iter().zip(value(&twin, tabled)) {
            assert_eq!(got.time, want.time);
            close(
                got.prediction,
                want.prediction,
                want.prediction.abs(),
                1e-13,
                &format!("{} value at {}", kind.name, want.time),
            );
        }
        let jets = |p: &ExecutableModelPlan, s| {
            simulate_subject_with_joint_higher_order_sensitivities(
                p,
                s,
                &eta,
                GradingPolicy::Dense,
                policy(),
            )
            .unwrap()
        };
        let (got, want) = (jets(&plan, ruled), jets(&twin, tabled));
        assert_eq!(got.len(), TIMES.len());
        assert_eq!(want.len(), TIMES.len());
        for (got, want) in got.iter().zip(&want) {
            compare_jets(&got.dual, &want.dual, 1e-11, kind, want.prediction.time);
        }
    }
}

fn compare_jets(
    got: &mantra_model::HigherOrderDual,
    want: &mantra_model::HigherOrderDual,
    tolerance: f64,
    kind: &Kind,
    time: f64,
) {
    let n = want.d1.len();
    assert_eq!(got.d1.len(), n);
    let what = |order: usize| format!("{} order {order} at {time}", kind.name);
    close(got.value, want.value, want.value.abs(), tolerance, &what(0));
    let mut largest = [0.0_f64; 5];
    for a in 0..n {
        largest[1] = largest[1].max(want.d1[a].abs());
        for b in 0..n {
            largest[2] = largest[2].max(want.d2[a][b].abs());
            for c in 0..n {
                largest[3] = largest[3].max(want.d3[[a, b, c]].abs());
                for d in 0..n {
                    largest[4] = largest[4].max(want.d4[[a, b, c, d]].abs());
                }
            }
        }
    }
    for a in 0..n {
        close(got.d1[a], want.d1[a], largest[1], tolerance, &what(1));
        for b in 0..n {
            let (g, w) = (got.d2[a][b], want.d2[a][b]);
            close(g, w, largest[2], tolerance, &what(2));
            for c in 0..n {
                let (g, w) = (got.d3[[a, b, c]], want.d3[[a, b, c]]);
                close(g, w, largest[3], tolerance, &what(3));
                for d in 0..n {
                    let (g, w) = (got.d4[[a, b, c, d]], want.d4[[a, b, c, d]]);
                    close(g, w, largest[4], tolerance, &what(4));
                }
            }
        }
    }
}

/// With a delay that is an individual parameter the instants move, and the partial reset, the full
/// one and the last dose move with them: the integrator's own jumps are the reference, at every
/// order, and every order gives one value.
#[test]
fn a_native_kernel_equals_the_generic_ode_with_the_same_rules_as_the_instants_move() {
    for kind in lowered_kinds() {
        let plan = native(kind, rules(kind, moving()));
        let ode = as_generic_ode(&plan);
        let subject = &population(vec![supplied(kind)]).subjects[0];
        let eta = eta(&plan);
        let run = |p: &ExecutableModelPlan| {
            simulate_subject_with_joint_higher_order_sensitivities(
                p,
                subject,
                &eta,
                GradingPolicy::Dense,
                policy(),
            )
            .unwrap()
        };
        let (got, want) = (run(&plan), run(&ode));
        assert_eq!(got.len(), TIMES.len());
        // Not vacuous: the last effect moves nothing but the generated instants.
        let last = got[0].dual.d1.len() - 1;
        assert!(got.iter().any(|row| row.dual.d1[last].abs() > 1e-3));
        for (got, want) in got.iter().zip(&want) {
            compare_jets(&got.dual, &want.dual, 1e-6, kind, want.prediction.time);
        }
        let values = simulate_subject(&plan, subject, &eta, policy()).unwrap();
        let first = simulate_subject_with_sensitivities(&plan, subject, &eta, policy()).unwrap();
        let second =
            simulate_subject_with_joint_second_order_sensitivities(&plan, subject, &eta, policy())
                .unwrap();
        let fixed = got[0].dual.d1.len() - eta.len();
        for (row, jet) in got.iter().enumerate() {
            let (time, value) = (jet.prediction.time, values[row].prediction);
            let near = |x: f64, y: f64, scale: f64, what: &str| {
                close(
                    x,
                    y,
                    scale,
                    1e-11,
                    &format!("{} {what} at {time}", kind.name),
                )
            };
            near(jet.dual.value, value, value.abs(), "value");
            near(
                first[row].prediction.prediction,
                value,
                value.abs(),
                "value",
            );
            for a in 0..jet.dual.d1.len() {
                let d = jet.dual.d1[a];
                near(second[row].gradient[a], d, d.abs(), "gradient");
                for b in 0..jet.dual.d1.len() {
                    let d = jet.dual.d2[a][b];
                    near(second[row].hessian[a][b], d, d.abs(), "hessian");
                }
            }
            for k in 0..eta.len() {
                let d = jet.dual.d1[fixed + k];
                near(first[row].eta_derivatives[k], d, d.abs(), "first order");
            }
        }
    }
}

/// An infusion in force through a generated reset goes on filling the emptied compartment, and a
/// generated bolus lands on it, as the supplied records of the same events do.
#[test]
fn a_generated_reset_and_dose_leave_an_infusion_in_force() {
    let mut package: Value = serde_json::from_slice(KINDS[1].package).unwrap();
    let component = package["scientific_model"]["components"][0]
        .as_object_mut()
        .unwrap();
    component.insert("administration".into(), json!("infusion"));
    let rules = json!([{"id": "r", "trigger": {"kind": "state_start"}, "events": [
        event(literal(2.0), json!({"kind": "reset", "compartments": "all"})),
        event(literal(3.5), json!({"kind": "dose", "administration": "iv",
                                   "amount": literal(25.0)}))]}]);
    let mut ruled = package.clone();
    ruled["scientific_model"]["model_events"] = rules;
    let (plan, twin) = (compile(&ruled), compile(&package));
    assert!(matches!(
        plan.kernel,
        CompiledComponent::OneCompartmentLinear(_)
    ));
    let mut records = vec![
        json!({"time": 0.0, "order": 0, "source_row": 900, "kind": "dose",
                                   "administration": "iv", "amount": 100.0, "duration": 6.0}),
    ];
    records.extend([1.0, 2.5, 4.0, 5.0, 9.0].iter().enumerate().map(|(row, t)| {
        json!({"time": t, "order": 1, "source_row": row + 1, "kind": "observation", "value": 1.0})
    }));
    let ruled = population(vec![records.clone()]);
    records.push(
        json!({"time": 2.0, "order": 0, "source_row": 100, "kind": "reset",
                        "compartments": []}),
    );
    records.push(
        json!({"time": 3.5, "order": 0, "source_row": 101, "kind": "dose",
                        "administration": "iv", "amount": 25.0}),
    );
    let tabled = population(vec![records]);
    let eta = eta(&plan);
    let run = |p, s: &SegmentedPopulation| simulate_subject(p, &s.subjects[0], &eta, policy());
    let (got, want) = (run(&plan, &ruled).unwrap(), run(&twin, &tabled).unwrap());
    for (got, want) in got.iter().zip(&want) {
        let what = format!("at {}", want.time);
        close(
            got.prediction,
            want.prediction,
            want.prediction.abs(),
            1e-13,
            &what,
        );
    }
}

/// `C(t)` of one rescue dose `D` at `tau = TRES exp(ETA_T)` is `D exp(-k (t - tau)) / V` more than
/// the model's own; its `n`-th derivative in `ETA_T` is that times the Touchard polynomial of
/// `k tau`, written out here to the fourth order.
#[test]
fn the_timing_derivatives_are_the_written_out_ones() {
    let kind = &KINDS[1];
    let rules = json!([{"id": "rescue", "trigger": {"kind": "state_start"},
                        "events": [event(moving(), dose_action(kind, 40.0))]}]);
    let plan = native(kind, rules);
    let subject = &population(vec![supplied(kind)]).subjects[0];
    let eta = eta(&plan);
    let typical = |id: &str| {
        let parameters = &plan.model.parameters;
        parameters.iter().find(|p| p.id.0 == id).unwrap().value
    };
    let volume = typical("V") * math::exp(eta[1]);
    let tau = typical("TRES") * math::exp(eta[2]);
    let k = typical("CL") * math::exp(eta[0]) / volume;
    let rows = simulate_subject_with_joint_higher_order_sensitivities(
        &plan,
        subject,
        &eta,
        GradingPolicy::Dense,
        policy(),
    )
    .unwrap();
    let mut after = 0;
    for row in rows {
        let t = row.prediction.time;
        let e = row.dual.d1.len() - 1;
        let got = [
            row.dual.d1[e],
            row.dual.d2[e][e],
            row.dual.d3[[e, e, e]],
            row.dual.d4[[e, e, e, e]],
        ];
        if t < tau {
            assert_eq!(got, [0.0; 4], "before the dose, at {t}");
            continue;
        }
        after += 1;
        let g = k * tau;
        let touchard = [
            g,
            g * (g + 1.0),
            g * (g * g + 3.0 * g + 1.0),
            g * (g * g * g + 6.0 * g * g + 7.0 * g + 1.0),
        ];
        let f = 40.0 * math::exp(-k * (t - tau)) / volume;
        for (order, (got, p)) in got.iter().zip(touchard).enumerate() {
            close(
                *got,
                f * p,
                (f * p).abs(),
                1e-12,
                &format!("order {} at {t}", order + 1),
            );
        }
    }
    assert!(after >= 4);
}

/// A rule reads a series covariate at its value at the state start, on both routes.
#[test]
fn a_series_covariate_reaches_the_kernel_and_the_rules_as_on_the_generic_ode() {
    let kind = &KINDS[0];
    let mut model = model(
        kind,
        json!([{"id": "r", "trigger": {"kind": "state_start"},
                "events": [event(literal(6.123), json!({"kind": "dose",
                    "administration": kind.administration,
                    "amount": {"source": "individual", "id": "AMT_i"}}))]}]),
    );
    let individuals = model["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap();
    individuals.push(json!({"id": "AMT_i", "unit": {"symbol": "mg"},
                            "expression": {"op": "constant", "value": 45.0}}));
    let authored = individuals[0]["expression"].clone();
    individuals[0]["expression"] = json!({"op": "multiply", "args": [
        authored, {"op": "divide", "numerator": {"op": "covariate", "id": "WT"},
                   "denominator": {"op": "constant", "value": 70.0}}]});
    let plan = compile(&model);
    assert!(matches!(
        plan.kernel,
        CompiledComponent::OneCompartmentLinear(_)
    ));
    let ode = as_generic_ode(&plan);
    let mut records = supplied(kind);
    for (row, (time, value)) in [(0.0, 70.0), (6.5, 95.0), (13.0, 60.0)].iter().enumerate() {
        records.push(json!({"time": time, "order": -1, "source_row": 500 + row,
                            "kind": "series_event", "series": "WT",
                            "value": value}));
    }
    for record in &mut records {
        record["subject"] = json!("1");
    }
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "WT", "value": {"type": "numeric", "unit": "kg"},
                    "missingness": {"policy": "forbidden"}}],
        "records": records}))
    .unwrap();
    let population = compile_event_document(&document).unwrap();
    let eta = eta(&plan);
    let run = |p: &ExecutableModelPlan| {
        let bound = mantra_engine::covariates::bind_series_backed_covariates(
            p.clone(),
            &population.declarations,
        )
        .unwrap();
        simulate_subject_with_joint_second_order_sensitivities(
            &bound,
            &population.subjects[0],
            &eta,
            policy(),
        )
        .unwrap()
    };
    for (got, want) in run(&plan).iter().zip(&run(&ode)) {
        let what = format!("at {}", want.prediction.time);
        let (g, w) = (got.prediction.prediction, want.prediction.prediction);
        close(g, w, w.abs(), 1e-9, &what);
        for (g, w) in got.gradient.iter().zip(&want.gradient) {
            close(*g, *w, w.abs(), 1e-7, &what);
        }
    }
}

/// What the resolver refuses is refused natively: a tie with a supplied record, two rules at one
/// instant and priority, and a delay that is not positive.
#[test]
fn a_native_kernel_refuses_what_the_generic_ode_refuses() {
    for kind in KINDS {
        let subject = &population(vec![supplied(kind)]).subjects[0];
        let one = |id: &str, delay: f64| {
            json!({"id": id, "trigger": {"kind": "state_start"},
                   "events": [event(literal(delay), dose_action(kind, 5.0))]})
        };
        for (rules, why) in [
            (json!([one("a", 5.0)]), "together with the record"),
            (json!([one("a", 5.5), one("b", 5.5)]), "share priority"),
        ] {
            let plan = native(kind, rules);
            let mut routes = vec![plan.clone()];
            if kind.lowers {
                routes.push(as_generic_ode(&plan));
            }
            for plan in &routes {
                let error = simulate_subject(plan, subject, &eta(plan), policy()).unwrap_err();
                assert!(error.to_string().contains(why), "{}: {error}", kind.name);
            }
        }
    }
}

/// What a native kernel does not run keeps the whole model on the integrator, and the notice says
/// which feature did it.
#[test]
fn a_rule_the_kernel_cannot_run_keeps_the_model_lowered_and_says_why() {
    let kind = &KINDS[0];
    let dose = |amount: Value| {
        json!({"kind": "dose", "administration": kind.administration,
               "amount": amount})
    };
    let state = json!({"op": "state", "id": "central"});
    let threshold = json!([{"id": "r", "trigger": {"kind": "threshold", "expression": state,
        "threshold": literal(20.0), "direction": "falling", "hysteresis": 0.0},
        "events": [event(literal(1.0), dose(literal(5.0)))]}]);
    let guard = json!([{"id": "r", "trigger": {"kind": "state_start"},
        "guard": {"any": [{"all": [{"cmp": "gt", "lhs": {"op": "assessed", "endpoint": "DV"},
                                    "rhs": {"op": "constant", "value": 1.0}}]}]},
        "events": [event(literal(1.5), dose(literal(5.0)))]}]);
    let mut read = json!([{"id": "r", "trigger": {"kind": "state_start"},
        "events": [event(literal(1.5), dose(json!({"source": "expression",
            "expression": {"op": "state", "id": "central"}})))]}]);
    read[0]["events"][0]["state_read"] = json!("before_application");
    for (rules, why) in [
        (threshold, "threshold"),
        (guard, "guard"),
        (read, "reads the state"),
    ] {
        let plan = compile(&model(kind, rules));
        assert!(matches!(plan.kernel, CompiledComponent::GenericOde(_)));
        let notice = serde_json::to_value(&plan.compilation_notices()[0]).unwrap();
        assert_eq!(notice["code"], "lowered_for_model_events");
        assert!(notice.to_string().contains(why), "{notice}");
    }
}

/// The records the literal rules of [`rules`] stand for when the only dose is the one at the start,
/// written out by hand, and the instants they act at.
fn written_out(kind: &Kind) -> (Vec<Value>, Vec<f64>) {
    let t = 6.123;
    let dose = |time: f64, amount: f64, order: i64| {
        json!({"time": time, "order": order, "kind": "dose",
               "administration": kind.administration, "amount": amount})
    };
    let mut table = vec![
        dose(t, 40.0, 0),
        dose(t, 15.0, 1),
        dose(2.75, 12.5, 0),
        json!({"time": t + 1.5, "order": 0, "kind": "reset",
               "compartments": [kind.partial_reset]}),
        json!({"time": t + 9.0, "order": 0, "kind": "reset", "compartments": []}),
        dose(t + 9.0, 30.0, 1),
    ];
    for (row, record) in table.iter_mut().enumerate() {
        record["source_row"] = json!(100 + row);
    }
    (table, vec![2.75, t, t + 1.5, t + 9.0])
}

/// One dose and one early observation: every generated event is after the last record.
fn short(kind: &Kind) -> Vec<Value> {
    vec![
        json!({"time": 0.0, "order": 0, "source_row": 900, "kind": "dose",
               "administration": kind.administration, "amount": 100.0}),
        json!({"time": 1.0, "order": 1, "source_row": 1, "kind": "observation", "value": 1.0}),
    ]
}

fn runtime() -> RuntimePolicy {
    RuntimePolicy {
        generic_ode_solver: policy(),
        ..RuntimePolicy::default()
    }
}

fn metrics(
    plan: &ExecutableModelPlan,
    subjects: &SegmentedPopulation,
    end: f64,
    metrics: Value,
) -> mantra_types::Result<mantra_engine::derived_metrics::DerivedMetricReport> {
    let request = serde_json::from_value(json!({
        "schema_version": mantra_engine::derived_metrics::DERIVED_METRIC_REQUEST_SCHEMA,
        "target": {"endpoint": "DV"},
        "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": end},
                       "event_side": "after", "end_event_side": "before"},
        "metrics": metrics,
        "population": {"kind": "typical"},
        "numerics": {"absolute_tolerance": 1e-9, "relative_tolerance": 1e-9,
            "maximum_refinements": 50}}))
    .unwrap();
    mantra_engine::derived_metrics::compute_derived_metrics(
        plan,
        subjects,
        &request,
        &runtime(),
        "test",
    )
}

/// The prediction at `times`, on one side of each.
fn reads(
    plan: &ExecutableModelPlan,
    subjects: &SegmentedPopulation,
    times: &[f64],
    side: &str,
) -> Vec<f64> {
    use mantra_engine::output_trace::{compute_output_traces, OutputTraceInputs};
    let request = serde_json::from_value(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "typical_for_subject"},
        "schedule": {"kind": "times", "values": times, "event_side": side},
        "row_quantities": [{"id": "C", "source":
            {"kind": "endpoint_prediction", "endpoint": "DV"}}]}))
    .unwrap();
    let inputs = OutputTraceInputs {
        model_hash: "m".into(),
        event_fingerprint: "e".into(),
        solver: policy(),
        threads: 1,
        evaluation: None,
    };
    compute_output_traces(plan, subjects, &request, &inputs)
        .unwrap()
        .rows
        .iter()
        .map(|row| row.values[0].value.unwrap_or_else(|| panic!("{row:?}")))
        .collect()
}

/// A metric and an output read the events a model's rules generate (issue #512): each is what the
/// model without rules gives with the same events written into the records. Every event here is
/// after the subject's last record, so a horizon that ended there would apply none of them, and a
/// reducer that did not cut at them would miss a maximum reached at a dose.
#[test]
fn metrics_and_outputs_read_the_generated_events_as_supplied_ones() {
    for kind in KINDS {
        let plan = native(kind, rules(kind, literal(6.123)));
        let twin = compile(&model(kind, json!([])));
        let (mut table, instants) = written_out(kind);
        table.extend(short(kind));
        let (ruled, tabled) = (population(vec![short(kind)]), population(vec![table]));
        let wanted = json!([{"id": "auc", "kind": "integral"}, {"id": "cmax", "kind": "maximum"},
            {"id": "cmin", "kind": "minimum"}]);
        let want = metrics(&twin, &tabled, 24.0, wanted.clone()).unwrap();
        let lowered = kind.lowers.then(|| as_generic_ode(&plan));
        for plan in [Some(&plan), lowered.as_ref()].into_iter().flatten() {
            let got = metrics(plan, &ruled, 24.0, wanted.clone()).unwrap();
            assert!(got.failures.is_empty(), "{}: {:?}", kind.name, got.failures);
            for (got, want) in got.results[0].metrics.iter().zip(&want.results[0].metrics) {
                let (got, want) = (got.value.unwrap(), want.value.unwrap());
                close(
                    got,
                    want,
                    want.abs(),
                    1e-7,
                    &format!("{} metric", kind.name),
                );
            }
            // On both sides of every event: before it, the trajectory the event has not changed.
            for side in ["before", "after"] {
                let got = reads(plan, &ruled, &instants, side);
                let want = reads(&twin, &tabled, &instants, side);
                for ((got, want), time) in got.iter().zip(&want).zip(&instants) {
                    let what = format!("{} {side} the event at {time}", kind.name);
                    close(*got, *want, want.abs(), 1e-8, &what);
                }
            }
        }
    }
}

/// An area to infinity is the supplied events' where every event is known to fall in the window,
/// uncertified where one follows it, and refused where a rule watches the state.
#[test]
fn an_area_to_infinity_is_given_only_where_no_event_can_follow_the_window() {
    let kind = &KINDS[0];
    let to_infinity = json!([{"id": "aucinf", "kind": "integral_to_infinity"}]);
    let mut finite = rules(kind, literal(6.123));
    finite.as_array_mut().unwrap().truncate(4);
    let plan = native(kind, finite);
    let twin = compile(&model(kind, json!([])));
    let (mut table, _) = written_out(kind);
    table.extend(short(kind));
    let (ruled, tabled) = (population(vec![short(kind)]), population(vec![table]));
    let value = |plan: &ExecutableModelPlan, subjects: &SegmentedPopulation, end: f64| {
        metrics(plan, subjects, end, to_infinity.clone())
            .unwrap()
            .results[0]
            .metrics[0]
            .clone()
    };
    let want = value(&twin, &tabled, 24.0).value.unwrap();
    close(
        value(&plan, &ruled, 24.0).value.unwrap(),
        want,
        want,
        1e-8,
        "area to infinity",
    );
    let open = value(&plan, &ruled, 10.0);
    assert!(open.value.is_none());
    assert!(
        open.certificate
            .termination_reason
            .contains("follows the window end"),
        "{open:?}"
    );
    // The rule at 500 h, long after the window, is no less an event.
    let late = native(kind, rules(kind, literal(6.123)));
    assert!(value(&late, &ruled, 24.0).value.is_none());

    let watching = compile(&model(kind, falling(kind, 20.0)));
    let error = metrics(&watching, &ruled, 24.0, to_infinity.clone())
        .unwrap_err()
        .to_string();
    assert!(error.contains("watches the state"), "{error}");
}

/// A dose of 50 each time the central amount falls through `level`.
fn falling(kind: &Kind, level: f64) -> Value {
    json!([{"id": "r", "trigger": {"kind": "threshold",
        "expression": {"op": "state", "id": "central"},
        "threshold": literal(level), "direction": "falling", "hysteresis": 0.0},
        "events": [event(literal(1.0), dose_action(kind, 50.0))]}])
}

/// Events found on the trajectory: the metrics are those of the same doses supplied at the times a
/// trace lists, and every read of a refinement meets them at the same instants.
#[test]
fn metrics_read_the_events_of_a_threshold() {
    let kind = &KINDS[0];
    let plan = compile(&model(kind, falling(kind, 20.0)));
    let twin = compile(&model(kind, json!([])));
    let end = 60.0;
    // The trace of the same subject observed at the window's end.
    let mut observed = short(kind);
    observed.push(json!({"time": end, "order": 1, "source_row": 2, "kind": "missing_observation"}));
    let trace = mantra_engine::model_events::trace_population(
        &plan,
        &population(vec![observed]),
        &Default::default(),
    )
    .unwrap();
    let times: Vec<f64> = trace.subjects[0]
        .events
        .iter()
        .filter(|event| event.time <= end)
        .map(|event| event.time)
        .collect();
    assert!(times.len() >= 2, "{times:?}");
    let mut table = short(kind);
    table.extend(times.iter().enumerate().map(|(row, time)| {
        json!({"time": time, "order": 0, "source_row": 100 + row, "kind": "dose",
               "administration": kind.administration, "amount": 50.0})
    }));
    let wanted = json!([{"id": "auc", "kind": "integral"}, {"id": "cmax", "kind": "maximum"},
        {"id": "low", "kind": "minimum"}]);
    let got = metrics(&plan, &population(vec![short(kind)]), end, wanted.clone()).unwrap();
    assert!(got.failures.is_empty(), "{:?}", got.failures);
    let want = metrics(&twin, &population(vec![table]), end, wanted).unwrap();
    for (got, want) in got.results[0].metrics.iter().zip(&want.results[0].metrics) {
        let (got, want) = (got.value.unwrap(), want.value.unwrap());
        close(got, want, want.abs(), 1e-7, "a threshold's metric");
    }
    let cuts = &got.results[0].metrics[0]
        .certificate
        .discontinuities_considered;
    // The solver's own quadrature of the same area meets the same events.
    let request = serde_json::from_value(json!({
        "schema_version": mantra_engine::derived_metrics::DERIVED_METRIC_REQUEST_SCHEMA,
        "target": {"endpoint": "DV"},
        "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": end},
                       "event_side": "after", "end_event_side": "before"},
        "metrics": [{"id": "auc", "kind": "integral"}],
        "population": {"kind": "typical"},
        "numerics": {"absolute_tolerance": 1e-9, "relative_tolerance": 1e-9,
            "maximum_refinements": 50, "integration_method": "ode_output_integral"}}))
    .unwrap();
    let quadrature = mantra_engine::derived_metrics::compute_derived_metrics(
        &plan,
        &population(vec![short(kind)]),
        &request,
        &runtime(),
        "test",
    )
    .unwrap();
    let area = want.results[0].metrics[0].value.unwrap();
    let solved = quadrature.results[0].metrics[0].value.unwrap();
    close(solved, area, area, 1e-7, "the solver's quadrature");
    for time in &times {
        assert!(cuts.iter().any(|cut| (cut - time).abs() < 1e-8), "{cuts:?}");
    }
}

/// The population objective is the integrator's, and is bitwise the same at any thread count (a
/// kernel the lowering does not write is held to thread invariance alone).
#[test]
fn the_population_objective_is_the_lowered_one_and_thread_invariant() {
    for kind in KINDS.iter().chain([&TRANSIT, &TRANSIT_ROUTES]) {
        let transit = kind.name.starts_with("transit");
        let plan = if transit {
            native_transit(kind, transit_rules(kind, moving()))
        } else {
            native(kind, rules(kind, moving()))
        };
        let ode = kind.lowers.then(|| as_generic_ode(&plan));
        let reference = ode.as_ref().unwrap_or(&plan);
        // Each subject's records are the reference's predictions at effects of its own, moved by
        // three percent either way.
        let subjects = (0..9)
            .map(|index| {
                let mut rows = supplied(kind);
                let eta: Vec<f64> = eta(reference)
                    .iter()
                    .enumerate()
                    .map(|(k, e)| 0.3 * e * f64::from((index + k as i32) % 3 - 1))
                    .collect();
                let subject = &population(vec![rows.clone()]).subjects[0];
                let predicted = simulate_subject(reference, subject, &eta, policy()).unwrap();
                let observed = rows.iter_mut().filter(|row| row["kind"] == "observation");
                for (k, (row, at)) in observed.zip(&predicted).enumerate() {
                    let sign = if (k + index as usize).is_multiple_of(2) {
                        1.0
                    } else {
                        -1.0
                    };
                    row["value"] = json!(at.prediction * (1.0 + 0.03 * sign));
                }
                rows
            })
            .collect();
        let population = population(subjects);
        let run = |plan: &ExecutableModelPlan, threads: usize| {
            let runtime = RuntimePolicy {
                num_threads: Some(threads),
                generic_ode_solver: policy(),
                ..RuntimePolicy::default()
            };
            let result = mantra_engine::evaluate_population(plan, &population, &runtime).unwrap();
            assert_eq!(result.failed_subjects, 0, "{}", kind.name);
            result
        };
        let one = run(&plan, 1);
        for threads in [2, 8] {
            assert_eq!(
                serde_json::to_string(&one).unwrap(),
                serde_json::to_string(&run(&plan, threads)).unwrap(),
                "{} at {threads} threads",
                kind.name
            );
        }
        if let Some(ode) = &ode {
            let (got, want) = (one.objective.unwrap(), run(ode, 4).objective.unwrap());
            close(got, want, want.abs(), 1e-7, kind.name);
        }
    }
}

/// A generated dose's share of a depot with a release enters over the window as a supplied dose's
/// does: at a literal delay the kernel without rules, given the dose as a record, is exact at every
/// order; at a moving delay the window's edges move with the instant, and the derivatives in the
/// delay's effect are held to central differences of the values and of the first-order
/// derivatives. A window opened at the frozen instant has no such derivative.
#[test]
fn a_generated_dose_enters_a_release_window_as_a_supplied_one_does() {
    let kind = &KINDS[6];
    let rescue = |delay: Value| {
        json!([{"id": "rescue", "trigger": {"kind": "state_start"},
                "events": [event(delay, dose_action(kind, 40.0))]}])
    };
    let plan = compile(&released(rescue(literal(6.123))));
    assert!(matches!(
        plan.kernel,
        CompiledComponent::MammillaryLinear(_)
    ));
    assert!(plan.compilation_notices().is_empty());
    let twin = compile(&released(json!([])));
    let mut table = supplied(kind);
    table.push(
        json!({"time": 6.123, "order": 0, "source_row": 100, "kind": "dose",
                      "administration": kind.administration, "amount": 40.0}),
    );
    let ruled = &population(vec![supplied(kind)]).subjects[0];
    let tabled = &population(vec![table]).subjects[0];
    let eta = eta(&plan);
    let jets = |p: &ExecutableModelPlan, s| {
        simulate_subject_with_joint_higher_order_sensitivities(
            p,
            s,
            &eta,
            GradingPolicy::Dense,
            policy(),
        )
        .unwrap()
    };
    let (got, want) = (jets(&plan, ruled), jets(&twin, tabled));
    assert_eq!(got.len(), TIMES.len());
    // The window is open at the 7 and 8 hour records, so the twin's values there hold its edges.
    for (got, want) in got.iter().zip(&want) {
        compare_jets(&got.dual, &want.dual, 1e-12, kind, want.prediction.time);
    }

    let plan = compile(&released(rescue(moving())));
    assert!(matches!(
        plan.kernel,
        CompiledComponent::MammillaryLinear(_)
    ));
    let higher = jets(&plan, ruled);
    let e = eta.len() - 1;
    let fixed = higher[0].dual.d1.len() - eta.len();
    let at = |eta: &[f64]| simulate_subject(&plan, ruled, eta, policy()).unwrap();
    let first_at =
        |eta: &[f64]| simulate_subject_with_sensitivities(&plan, ruled, eta, policy()).unwrap();
    let h = 1e-5;
    let (mut up, mut down) = (eta.clone(), eta.clone());
    up[e] += h;
    down[e] -= h;
    let (values, up_values, down_values) = (at(&eta), at(&up), at(&down));
    let (first, up_first, down_first) = (first_at(&eta), first_at(&up), first_at(&down));
    let mut moved = 0;
    for (row, jet) in higher.iter().enumerate() {
        let t = jet.prediction.time;
        let value = values[row].prediction;
        close(
            jet.dual.value,
            value,
            value.abs(),
            1e-12,
            &format!("value at {t}"),
        );
        let difference = (up_values[row].prediction - down_values[row].prediction) / (2.0 * h);
        let d1 = jet.dual.d1[fixed + e];
        close(
            d1,
            difference,
            d1.abs(),
            1e-6,
            &format!("timing derivative at {t}"),
        );
        close(
            first[row].eta_derivatives[e],
            d1,
            d1.abs(),
            1e-12,
            &format!("first-order carrier at {t}"),
        );
        let second =
            (up_first[row].eta_derivatives[e] - down_first[row].eta_derivatives[e]) / (2.0 * h);
        let d2 = jet.dual.d2[fixed + e][fixed + e];
        close(
            d2,
            second,
            d2.abs(),
            1e-5,
            &format!("second timing derivative at {t}"),
        );
        if d1.abs() > 1e-3 {
            moved += 1;
        }
    }
    assert!(moved >= 3, "{moved} records move with the instant");
}

/// A generated reset during a release window has no declared meaning, as a supplied one has not
/// (issue #171): refused by name where the kernel reaches it.
#[test]
fn a_generated_reset_during_a_release_window_is_refused_by_name() {
    let kind = &KINDS[6];
    let plan = compile(&released(json!([
        {"id": "start", "trigger": {"kind": "state_start"},
         "events": [event(literal(6.123), dose_action(kind, 40.0))]},
        {"id": "reset", "trigger": {"kind": "event", "rule": "start", "ordinal": 0},
         "events": [event(literal(1.5), json!({"kind": "reset", "compartments": "all"}))]}
    ])));
    assert!(matches!(
        plan.kernel,
        CompiledComponent::MammillaryLinear(_)
    ));
    let subject = &population(vec![supplied(kind)]).subjects[0];
    let error = simulate_subject(&plan, subject, &eta(&plan), policy())
        .unwrap_err()
        .to_string();
    assert!(error.contains("release window"), "{error}");
    assert!(error.contains("generated reset"), "{error}");
}

/// Zero-order elimination empties the compartment before a rescue dose `D` at `tau = TRES exp(e_T)`
/// lands on it, so until the dose is gone `C(t) = (D - K0 (t - tau)) / V` with `K0 = K exp(e_K)`:
/// every derivative with at least one `e_T` is `K0 tau / V`, every pure `e_K` one is
/// `-K0 (t - tau) / V`, and past the clamp every derivative is exactly zero. The written-out jet
/// to the fourth order; a dose applied at the frozen instant has no `e_T` derivative, and a clamp
/// carried as a value alone leaves `-K0 (t - tau) / V` past the depletion.
#[test]
fn the_zero_order_timing_derivatives_are_the_written_out_ones() {
    let kind = &KINDS[3];
    assert_eq!(kind.name, "one_compartment_zero_order_elimination");
    let rules = json!([{"id": "rescue", "trigger": {"kind": "state_start"},
                        "events": [event(moving(), dose_action(kind, 40.0))]}]);
    let plan = native(kind, rules);
    let subject = &population(vec![supplied(kind)]).subjects[0];
    let eta = eta(&plan);
    assert_eq!(eta.len(), 2);
    let typical = |id: &str| {
        let parameters = &plan.model.parameters;
        parameters.iter().find(|p| p.id.0 == id).unwrap().value
    };
    let volume = typical("V");
    let k0 = typical("K0") * math::exp(eta[0]);
    let tau = typical("TRES") * math::exp(eta[1]);
    // The first dose is gone before the rescue lands, and the rescue before the second dose.
    assert!(100.0 / k0 < tau && tau + 40.0 / k0 < 12.0);
    let rows = simulate_subject_with_joint_higher_order_sensitivities(
        &plan,
        subject,
        &eta,
        GradingPolicy::Dense,
        policy(),
    )
    .unwrap();
    let n = rows[0].dual.d1.len();
    let (ek, et) = (n - 2, n - 1);
    let mut in_window = 0;
    let mut past_clamp = 0;
    for row in rows {
        let t = row.prediction.time;
        let jet = &row.dual;
        let indices = |a: usize, b: usize, c: usize, d: usize| {
            [
                jet.d1[a],
                jet.d2[a][b],
                jet.d3[[a, b, c]],
                jet.d4[[a, b, c, d]],
            ]
        };
        if t > tau && t < tau + 40.0 / k0 {
            in_window += 1;
            let timing = k0 * tau / volume;
            let rate = -k0 * (t - tau) / volume;
            close(
                jet.value,
                (40.0 - k0 * (t - tau)) / volume,
                1.0,
                1e-12,
                "value",
            );
            // Pure `e_K` derivatives of each order, then every mixed one with an `e_T`.
            for (order, got) in indices(ek, ek, ek, ek).into_iter().enumerate() {
                close(
                    got,
                    rate,
                    rate.abs(),
                    1e-12,
                    &format!("e_K order {order} at {t}"),
                );
            }
            for (order, got) in indices(et, et, et, et).into_iter().enumerate() {
                close(
                    got,
                    timing,
                    timing.abs(),
                    1e-12,
                    &format!("e_T order {order} at {t}"),
                );
            }
            for (what, got) in [
                ("d2 K T", jet.d2[ek][et]),
                ("d3 K K T", jet.d3[[ek, ek, et]]),
                ("d3 K T T", jet.d3[[ek, et, et]]),
                ("d4 K K K T", jet.d4[[ek, ek, ek, et]]),
                ("d4 K K T T", jet.d4[[ek, ek, et, et]]),
                ("d4 K T T T", jet.d4[[ek, et, et, et]]),
            ] {
                close(got, timing, timing.abs(), 1e-12, &format!("{what} at {t}"));
            }
        } else if t > tau + 40.0 / k0 && t < 12.0 {
            past_clamp += 1;
            assert_eq!(jet.value, 0.0, "at {t}");
            assert_eq!(indices(ek, ek, ek, ek), [0.0; 4], "at {t}");
            assert_eq!(indices(et, et, et, et), [0.0; 4], "at {t}");
            assert_eq!(jet.d2[ek][et], 0.0, "at {t}");
        } else if t > 12.0 {
            // The second supplied dose's response does not depend on the rescue's instant.
            assert_eq!(indices(et, et, et, et), [0.0; 4], "at {t}");
        }
    }
    assert!(
        in_window >= 1 && past_clamp >= 2,
        "{in_window} {past_clamp}"
    );
}

/// The transit kernel with a fixed integer stage count, outside [`KINDS`] because its
/// absorption state is reset whole or not at all, so the shared rules' partial reset is refused.
const TRANSIT: Kind = Kind {
    name: "transit_absorption_linear (three stages)",
    package: include_bytes!("../../../fixtures/one_compartment_transit_fixed_n.model.json"),
    administration: "extravascular",
    partial_reset: "central",
    lowers: false,
};

/// The same kernel with a peripheral, two stages and a declared intravenous route (the fixture's
/// fitted shape replaced by an integer in [`transit_model`]).
const TRANSIT_ROUTES: Kind = Kind {
    name: "transit_absorption_linear (two stages, a peripheral, routes)",
    package: include_bytes!(
        "../../../fixtures/two_compartment_transit_savic_multi_route.model.json"
    ),
    administration: "extravascular",
    partial_reset: "central",
    lowers: false,
};

fn transit_model(kind: &Kind, rules: Value) -> Value {
    let mut package: Value = serde_json::from_slice(kind.package).unwrap();
    let science = &mut package["scientific_model"];
    if science["components"][0]["absorption"]["n"].is_string() {
        science["components"][0]["absorption"]["n"] = json!(2.0);
        for (list, gone) in [("parameters", "NN"), ("individual_parameters", "NN_i")] {
            let entries = science[list].as_array_mut().unwrap();
            entries.retain(|entry| entry["id"] != gone);
        }
        let block = &mut science["random_effects"][0];
        assert_eq!(
            block["effects"].as_array_mut().unwrap().pop(),
            Some(json!("ETA_NN"))
        );
        let rows = block["covariance"].as_array_mut().unwrap();
        rows.pop();
        for row in rows {
            row.as_array_mut().unwrap().pop();
        }
    }
    let bytes = serde_json::to_vec(&package).unwrap();
    let kind = Kind {
        package: Box::leak(bytes.into_boxed_slice()),
        ..*kind
    };
    model(&kind, rules)
}

/// Every native trigger, both dose routes where the kernel has them, and a full reset with a dose
/// at its instant. `first` is the first rule's delay.
fn transit_rules(kind: &Kind, first: Value) -> Value {
    let central = if kind.name == TRANSIT_ROUTES.name {
        "iv"
    } else {
        "extravascular"
    };
    json!([
        {"id": "start", "trigger": {"kind": "state_start"}, "events": [
            event(first.clone(), dose_action(kind, 40.0)),
            event(first, dose_action(kind, 15.0)),
            event(literal(9.7), json!({"kind": "breakpoint"}))]},
        {"id": "each",
         "trigger": {"kind": "record", "anchor": {"kind": "dose", "basis": "record"},
                     "select": "each"},
         "events": [event(literal(2.75), json!({"kind": "dose", "administration": central,
                                                "amount": literal(12.5)}))]},
        {"id": "full", "trigger": {"kind": "event", "rule": "start", "ordinal": 1},
         "events": [event(literal(9.0), json!({"kind": "reset", "compartments": "all"})),
                    event(literal(9.0), dose_action(kind, 30.0))]}
    ])
}

fn native_transit(kind: &Kind, rules: Value) -> ExecutableModelPlan {
    let plan = compile(&transit_model(kind, rules));
    assert!(matches!(
        plan.kernel,
        CompiledComponent::TransitAbsorptionLinear(_)
    ));
    assert!(plan.compilation_notices().is_empty());
    plan
}

/// The model's stages, central and peripheral compartments written out as a `generic_ode`.
fn transit_stage_chain(kind: &Kind, rules: Value) -> ExecutableModelPlan {
    let mut model = transit_model(kind, rules);
    let component = model["scientific_model"]["components"][0].clone();
    let stages = component["absorption"]["n"].as_f64().unwrap() as usize;
    let state = |id: &str| json!({"op": "state", "id": id});
    let individual = |id: &Value| json!({"op": "individual", "id": id});
    let times = |a: Value, b: Value| json!({"op": "multiply", "args": [a, b]});
    let over = |a: Value, b: Value| json!({"op": "divide", "numerator": a, "denominator": b});
    let minus = |a: Value| json!({"op": "negate", "arg": a});
    let volume = individual(&component["central_volume"]);
    let ktr = individual(&component["absorption"]["rate"]);
    let mut compartments: Vec<String> = (1..=stages).map(|s| format!("Gut{s}")).collect();
    let mut derivatives: Vec<Value> = (1..=stages)
        .map(|s| {
            let out = minus(state(&format!("Gut{s}")));
            let net = if s == 1 {
                out
            } else {
                json!({"op": "add", "args": [state(&format!("Gut{}", s - 1)), out]})
            };
            times(ktr.clone(), net)
        })
        .collect();
    let leaving = |q: &Value| minus(times(over(individual(q), volume.clone()), state("Central")));
    let mut central = vec![
        times(ktr.clone(), state(&format!("Gut{stages}"))),
        leaving(&component["central_clearance"]),
    ];
    let mut outer = Vec::new();
    for (index, peripheral) in component["peripherals"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let name = format!("Tissue{index}");
        let back = times(
            over(
                individual(&peripheral["clearance"]),
                individual(&peripheral["volume"]),
            ),
            state(&name),
        );
        let away = leaving(&peripheral["clearance"]);
        outer.push((
            name,
            json!({"op": "add", "args": [minus(away.clone()), minus(back.clone())]}),
        ));
        central.extend([away, back]);
    }
    compartments.push("Central".into());
    derivatives.push(json!({"op": "add", "args": central}));
    for (name, derivative) in outer {
        compartments.push(name);
        derivatives.push(derivative);
    }
    let science = &mut model["scientific_model"];
    science["components"] = json!([{
        "kind": "generic_ode", "id": "PK", "compartments": compartments,
        "derivatives": derivatives,
        "dosing": {"mode": "routes", "iv": {"compartment": "Central"},
                   "extravascular": {"kind": "direct", "compartment": "Gut1"}}}]);
    science["interface"] = json!({"outputs": [
        {"id": "CONC", "expression": over(state("Central"), volume.clone())}]});
    science["endpoints"][0]["prediction"] = json!({"output": {"id": "CONC"}});
    let plan = compile(&model);
    assert!(matches!(plan.kernel, CompiledComponent::GenericOde(_)));
    plan
}

/// With literal delays the ordinary kernel, a convolution over its dose history with no stage
/// state, is exact given the events as records: the stage chain must agree at every order.
#[test]
fn a_transit_kernel_equals_itself_given_the_events_as_records() {
    for kind in [&TRANSIT, &TRANSIT_ROUTES] {
        let plan = native_transit(kind, transit_rules(kind, literal(6.123)));
        let twin = native_transit(kind, json!([]));
        let t = 6.123;
        let dose = |time: f64, amount: f64, order: i64, administration: &str| {
            json!({"time": time, "order": order, "kind": "dose",
                   "administration": administration, "amount": amount})
        };
        let own = kind.administration;
        let central = if kind.name == TRANSIT_ROUTES.name {
            "iv"
        } else {
            own
        };
        let mut table = vec![
            dose(t, 40.0, 0, own),
            dose(t, 15.0, 1, own),
            dose(2.75, 12.5, 0, central),
            dose(12.0 + 2.75, 12.5, 0, central),
            json!({"time": t + 9.0, "order": 0, "kind": "reset", "compartments": []}),
            dose(t + 9.0, 30.0, 1, own),
        ];
        for (row, record) in table.iter_mut().enumerate() {
            record["source_row"] = json!(100 + row);
        }
        let ruled = &population(vec![supplied(kind)]).subjects[0];
        table.extend(supplied(kind));
        let tabled = &population(vec![table]).subjects[0];
        let eta = eta(&plan);
        let jets = |p: &ExecutableModelPlan, s| {
            simulate_subject_with_joint_higher_order_sensitivities(
                p,
                s,
                &eta,
                GradingPolicy::Dense,
                policy(),
            )
            .unwrap()
        };
        let (got, want) = (jets(&plan, ruled), jets(&twin, tabled));
        assert_eq!(got.len(), TIMES.len());
        assert_eq!(want.len(), TIMES.len());
        for (got, want) in got.iter().zip(&want) {
            assert_eq!(got.prediction.time, want.prediction.time);
            compare_jets(&got.dual, &want.dual, 1e-10, kind, want.prediction.time);
        }
    }
}

/// With a moving delay, doses still in the chain, the reset and the dose at it all move: the
/// written-out stage chain on the integrator, with the same rules, is the reference at every
/// order, and every lower-order pass gives the jet's own numbers.
#[test]
fn a_transit_kernel_equals_its_written_out_stage_chain_as_the_instants_move() {
    for kind in [&TRANSIT, &TRANSIT_ROUTES] {
        let plan = native_transit(kind, transit_rules(kind, moving()));
        let ode = transit_stage_chain(kind, transit_rules(kind, moving()));
        let subject = &population(vec![supplied(kind)]).subjects[0];
        let eta = eta(&plan);
        let run = |p: &ExecutableModelPlan| {
            simulate_subject_with_joint_higher_order_sensitivities(
                p,
                subject,
                &eta,
                GradingPolicy::Dense,
                policy(),
            )
            .unwrap()
        };
        let (got, want) = (run(&plan), run(&ode));
        assert_eq!(got.len(), TIMES.len());
        let last = got[0].dual.d1.len() - 1;
        let moved = got.iter().filter(|r| r.dual.d1[last].abs() > 1e-3).count();
        assert!(moved >= 3, "{moved} records move with the instants");
        for (got, want) in got.iter().zip(&want) {
            compare_jets(&got.dual, &want.dual, 1e-8, kind, want.prediction.time);
        }
        let values = simulate_subject(&plan, subject, &eta, policy()).unwrap();
        let first = simulate_subject_with_sensitivities(&plan, subject, &eta, policy()).unwrap();
        let second =
            simulate_subject_with_joint_second_order_sensitivities(&plan, subject, &eta, policy())
                .unwrap();
        let n = got[0].dual.d1.len();
        let fixed = n - eta.len();
        for (row, jet) in got.iter().enumerate() {
            let dual = &jet.dual;
            let near = |x: f64, y: f64| {
                let what = format!("{} at {}", kind.name, jet.prediction.time);
                close(x, y, y.abs(), 1e-11, &what);
            };
            near(values[row].prediction, dual.value);
            for k in 0..eta.len() {
                near(first[row].eta_derivatives[k], dual.d1[fixed + k]);
            }
            for a in 0..n {
                near(second[row].gradient[a], dual.d1[a]);
                for b in 0..n {
                    near(second[row].hessian[a][b], dual.d2[a][b]);
                }
            }
        }
    }
}

/// A reset of the central compartment alone would leave the stages' doses undefined on the
/// ordinary kernel, so it is refused when the model compiles; a fitted shape has no stages and
/// stays refused by the lowering's own words.
#[test]
fn a_transit_kernel_refuses_a_partial_reset_and_a_fitted_shape_by_name() {
    let refused = |model: &Value| {
        load_model_package(&serde_json::to_vec(model).unwrap())
            .and_then(|loaded| loaded.package.compile())
            .unwrap_err()
            .to_string()
    };
    let partial = json!([{"id": "r", "trigger": {"kind": "state_start"}, "events": [
        event(literal(5.5), json!({"kind": "reset", "compartments": ["central"]}))]}]);
    let error = refused(&transit_model(&TRANSIT, partial));
    assert!(error.contains("cannot be partially reset"), "{error}");
    assert!(error.contains("rule r"), "{error}");
    let rule = transit_rules(&TRANSIT, literal(6.123));
    for shape in [json!(2.5), json!(17.0)] {
        let mut other = transit_model(&TRANSIT, rule.clone());
        other["scientific_model"]["components"][0]["absorption"]["n"] = shape;
        let error = refused(&other);
        assert!(error.contains("transit dosing"), "{error}");
    }
    let mut fitted: Value = serde_json::from_slice(TRANSIT_ROUTES.package).unwrap();
    fitted["scientific_model"]["model_events"] = rule;
    let error = refused(&fitted);
    assert!(error.contains("transit dosing"), "{error}");
}

/// How the effects of an occasion reach a [`switched`] model: an `iov_lumped` declaration's copies,
/// or an occasion-level block (which the closed forms leave to the `generic_ode`'s occasion loop).
#[derive(Clone, Copy, PartialEq)]
enum Switch {
    Lumped,
    Block,
}

/// The effects `[ETA_T, K_A_1, K_T_1, K_A_2, K_T_2]` the lumped tests run at.
const SWITCHED: [f64; 5] = [0.05, 0.11, 0.04, -0.09, -0.06];

/// The kind's model with two occasion effects under one rule on the series `OCC`: `K_A` on its
/// first individual parameter (and on the declared starting amount, where it has one), `K_T` on the
/// rule delay `TRES_i` and on a dose amount `AMT_i = 30 exp(K_T)`.
fn switched(kind: &Kind, rules: Value, switch: Switch) -> Value {
    let mut model = if kind.name.starts_with("transit") {
        transit_model(kind, rules)
    } else {
        model(kind, rules)
    };
    let science = &mut model["scientific_model"];
    science["parameters"].as_array_mut().unwrap().push(
        json!({"id": "RESCUE", "value": 30.0, "unit": {"symbol": "mg"},
               "domain": "positive", "role": "structural"}),
    );
    let individuals = science["individual_parameters"].as_array_mut().unwrap();
    individuals.push(json!({"id": "AMT_i", "unit": {"symbol": "mg"},
                            "expression": {"op": "fixed", "id": "RESCUE"}}));
    let copies = |effect: &str| {
        let read = |id: String| json!({"op": "random_effect", "id": id});
        let sum = match switch {
            Switch::Lumped => json!({"op": "add", "args": [
                read(format!("{effect}_1")), read(format!("{effect}_2"))]}),
            Switch::Block => read(effect.to_owned()),
        };
        json!({"op": "exp", "arg": sum})
    };
    let first = individuals[0]["id"].clone();
    for individual in individuals.iter_mut() {
        let effect = match individual["id"].as_str().unwrap() {
            id if id == first || id == "A0_i" => "K_A",
            "TRES_i" | "AMT_i" => "K_T",
            _ => continue,
        };
        individual["expression"] = json!({"op": "multiply", "args": [
            individual["expression"], copies(effect)]});
    }
    let rule = json!({"trigger": {"kind": "series_occurrence", "series": "OCC"},
                      "sharing": {"mode": "independent"},
                      "before_first_boundary": "reject"});
    let blocks = science["random_effects"].as_array_mut().unwrap();
    match switch {
        Switch::Block => blocks.push(json!({"id": "IOV", "effects": ["K_A", "K_T"],
            "covariance": [[0.04, 0.0], [0.0, 0.01]],
            "level": {"occasion": rule}})),
        Switch::Lumped => {
            let block = &mut blocks[0];
            let effects = ["K_A_1", "K_T_1", "K_A_2", "K_T_2"];
            block["structure"] = json!({"kind": "block_diagonal", "blocks": [
                block["effects"], ["K_A_1", "K_T_1"], ["K_A_2", "K_T_2"]]});
            block["effects"]
                .as_array_mut()
                .unwrap()
                .extend(effects.iter().map(|id| json!(id)));
            let rows = block["covariance"].as_array_mut().unwrap();
            let width = rows.len();
            for row in rows.iter_mut() {
                row.as_array_mut()
                    .unwrap()
                    .extend([0.0; 4].map(|v| json!(v)));
            }
            for (k, variance) in [0.04, 0.01, 0.04, 0.01].into_iter().enumerate() {
                let mut row = vec![0.0; width + 4];
                row[width + k] = variance;
                rows.push(json!(row));
            }
            block["same"] = json!([{"source": ["K_A_1", "K_T_1"],
                                    "replicas": [["K_A_2", "K_T_2"]]}]);
            science["iov_lumped"] = json!([
                {"id": "A_BY_OCC", "parameter": first, "rule": rule, "max_groups": 2,
                 "group_etas": ["K_A_1", "K_A_2"]},
                {"id": "T_BY_OCC", "parameter": "TRES_i", "rule": rule, "max_groups": 2,
                 "group_etas": ["K_T_1", "K_T_2"]}]);
        }
    }
    model
}

/// Rules whose chains cross the occasion boundary at 12 h. With `T1 = 6.70` and `T2 = 6.06` the
/// delay in each occasion: a dose at 2.75; two doses at `T1`, one rooted at the state start and
/// one at the first supplied dose; a reset at 6.85; at `2 T1 = 13.40`, in the second occasion, a
/// full reset and a dose timed and sized by the first one's effects; and a dose at `12 + T2`.
fn switched_rules(kind: &Kind) -> Value {
    let rescue = json!({"kind": "dose", "administration": kind.administration,
                        "amount": {"source": "individual", "id": "AMT_i"}});
    let named = if resets_whole(kind) {
        json!("all")
    } else {
        json!([kind.partial_reset])
    };
    json!([
        {"id": "start", "trigger": {"kind": "state_start"}, "events": [
            event(literal(2.75), dose_action(kind, 20.0)), event(moving(), rescue.clone())]},
        {"id": "each", "priority": 1,
         "trigger": {"kind": "record", "anchor": {"kind": "dose", "basis": "record"},
                     "select": "each"},
         "events": [event(moving(), rescue.clone())]},
        {"id": "some", "trigger": {"kind": "event", "rule": "start", "ordinal": 0},
         "events": [event(literal(4.1), json!({"kind": "reset", "compartments": named}))]},
        {"id": "full", "priority": 2, "trigger": {"kind": "event", "rule": "each", "ordinal": 0},
         "events": [event(moving(), json!({"kind": "reset", "compartments": "all"})),
                    event(moving(), rescue)]}
    ])
}

fn delay_in(occasion: usize) -> f64 {
    6.123 * math::exp(SWITCHED[0] + SWITCHED[2 * occasion])
}

fn rescue_in(occasion: usize) -> f64 {
    30.0 * math::exp(SWITCHED[2 * occasion])
}

/// The supplied records with `OCC` recorded at each dose, and `extra`.
fn switched_subject(kind: &Kind, extra: Vec<Value>) -> mantra_data::SubjectEvents {
    let mut records = supplied(kind);
    for (row, time) in [0.0, 12.0].into_iter().enumerate() {
        records.push(json!({"time": time, "order": -1, "source_row": 800 + row,
                            "kind": "series_event", "series": "OCC", "value": row as f64 + 1.0}));
    }
    records.extend(extra);
    switched_population(vec![records]).subjects[0].clone()
}

fn switched_population(subjects: Vec<Vec<Value>>) -> SegmentedPopulation {
    let mut records = Vec::new();
    for (index, rows) in subjects.into_iter().enumerate() {
        for mut row in rows {
            row["subject"] = json!((index + 1).to_string());
            row["source_row"] = json!(row["source_row"].as_u64().unwrap() + 1000 * index as u64);
            records.push(row);
        }
    }
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "OCC", "value": {"type": "numeric", "unit": "1"},
                    "missingness": {"policy": "forbidden"}}],
        "records": records}))
    .unwrap();
    compile_event_document(&document).unwrap()
}

/// The kernels with state alone, the stage chain, and one that folds its history at a boundary.
fn lumped_kinds() -> Vec<Kind> {
    let history = history_kinds()
        .into_iter()
        .filter(|kind| kind.name.contains("(sequential"));
    KINDS
        .iter()
        .chain([&TRANSIT, &TRANSIT_ROUTES])
        .map(|kind| Kind { ..*kind })
        .chain(history)
        .collect()
}

/// Whether the kernel's absorption state is reset whole or not at all.
fn resets_whole(kind: &Kind) -> bool {
    kind.name.starts_with("transit") || kind.name.contains("submodel")
}

/// The lumped plan with its rules on its own kernel, and the effects it runs at.
fn lumped(kind: &Kind) -> (ExecutableModelPlan, Vec<f64>) {
    let plan = compile(&switched(kind, switched_rules(kind), Switch::Lumped));
    assert!(
        !matches!(plan.kernel, CompiledComponent::GenericOde(_)),
        "{}",
        kind.name
    );
    assert!(plan.compilation_notices().is_empty(), "{}", kind.name);
    let mut at = eta(&plan);
    let tail = at.len() - SWITCHED.len();
    at[tail..].copy_from_slice(&SWITCHED);
    (plan, at)
}

/// Issue #332: an `iov_lumped` plan runs its rules itself. A chain reads the effects of the
/// occasion its root is in (the reset at `2 T1` falls in the second occasion and is timed by the
/// first), each event is applied in the occasion in force without changing it, and a reset returns
/// to the baseline of the occasion it falls in. The kernel without rules, given the hand-written
/// table as records, is the exact value; the occasion rule reads a series, so no such record opens
/// an occasion.
#[test]
fn a_lumped_plan_equals_itself_given_the_events_as_records() {
    for kind in &lumped_kinds() {
        let (plan, eta) = lumped(kind);
        let twin = compile(&switched(kind, json!([]), Switch::Lumped));
        let (t1, t2) = (delay_in(1), delay_in(2));
        assert!(t1 < 6.85 && 2.0 * t1 > 12.0 && t1 + t2 > 12.0 && t2 < t1);
        let dose = |time: f64, amount: f64, order: i64| {
            json!({"time": time, "order": order, "kind": "dose",
                   "administration": kind.administration, "amount": amount})
        };
        let named = if resets_whole(kind) {
            json!([])
        } else {
            json!([kind.partial_reset])
        };
        let mut table = vec![
            dose(2.75, 20.0, 0),
            dose(t1, rescue_in(1), 0),
            dose(t1, rescue_in(1), 1),
            json!({"time": 2.75 + 4.1, "order": 0, "kind": "reset", "compartments": named}),
            json!({"time": t1 + t1, "order": 0, "kind": "reset", "compartments": []}),
            dose(t1 + t1, rescue_in(1), 1),
            dose(12.0 + t2, rescue_in(2), 0),
        ];
        for (row, record) in table.iter_mut().enumerate() {
            record["source_row"] = json!(100 + row);
        }
        let got = simulate_subject(&plan, &switched_subject(kind, vec![]), &eta, policy()).unwrap();
        let want = simulate_subject(&twin, &switched_subject(kind, table), &eta, policy()).unwrap();
        assert_eq!((got.len(), want.len()), (TIMES.len(), TIMES.len()));
        for (got, want) in got.iter().zip(&want) {
            close(
                got.prediction,
                want.prediction,
                want.prediction.abs(),
                1e-10,
                &format!("{} at {}", kind.name, want.time),
            );
        }
    }
}

/// Every derivative order at `eta` is the difference of the order below it along `direction` (a
/// weight per effect, each of which moves a prediction), and every pass gives one answer. The
/// stencil has five points: with three transit stages an hour after a moving dose, a two-point
/// difference is short by 1e-4 at this step.
fn orders_are_differences(
    plan: &ExecutableModelPlan,
    subject: &mantra_data::SubjectEvents,
    eta: &[f64],
    direction: &[f64],
    name: &str,
) {
    assert_eq!(direction.len(), eta.len());
    let centre = joint_jets(plan, subject, eta);
    let n = centre[0].d1.len();
    let fixed = n - eta.len();
    let largest = |of: &dyn Fn(&mantra_model::HigherOrderDual) -> f64| {
        centre.iter().map(of).fold(0.0_f64, f64::max)
    };
    let most = |count: usize, at: &dyn Fn(usize) -> f64| {
        (0..count).fold(0.0_f64, |m, k| m.max(at(k).abs()))
    };
    let scale = [
        largest(&|d| most(n, &|k| d.d1[k])),
        largest(&|d| most(n * n, &|k| d.d2[k / n][k % n])),
        largest(&|d| most(n * n * n, &|k| d.d3[[k / n / n, k / n % n, k % n]])),
        largest(&|d| {
            most(n * n * n * n, &|k| {
                d.d4[[k / n / n / n, k / n / n % n, k / n % n, k % n]]
            })
        }),
    ];
    for (k, weight) in direction.iter().enumerate() {
        assert!(
            *weight == 0.0 || centre.iter().any(|d| d.d1[fixed + k].abs() > 1e-4),
            "{name}: effect {k} moves no prediction"
        );
    }
    let h = 1e-4;
    let at = |steps: f64| {
        let moved: Vec<f64> = eta
            .iter()
            .zip(direction)
            .map(|(eta, weight)| eta + steps * h * weight)
            .collect();
        joint_jets(plan, subject, &moved)
    };
    let sides = [at(-2.0), at(-1.0), at(1.0), at(2.0)];
    let along = |of: &dyn Fn(usize) -> f64| -> f64 {
        direction
            .iter()
            .enumerate()
            .map(|(k, weight)| weight * of(fixed + k))
            .sum()
    };
    for (row, jet) in centre.iter().enumerate() {
        let slope = |of: &dyn Fn(&mantra_model::HigherOrderDual) -> f64| {
            let [a, b, c, d] = [0, 1, 2, 3].map(|side| of(&sides[side][row]));
            (a - 8.0 * b + 8.0 * c - d) / (12.0 * h)
        };
        let check = |order: usize, got: f64, want: f64| {
            let what = format!("{name} order {order} of record {row}");
            close(got, want, scale[order - 1], 1e-6, &what);
        };
        check(1, along(&|s| jet.d1[s]), slope(&|d| d.value));
        for a in 0..n {
            check(2, along(&|s| jet.d2[s][a]), slope(&|d| d.d1[a]));
            for b in 0..n {
                check(3, along(&|s| jet.d3[[s, a, b]]), slope(&|d| d.d2[a][b]));
                for c in 0..n {
                    let got = along(&|s| jet.d4[[s, a, b, c]]);
                    check(4, got, slope(&|d| d.d3[[a, b, c]]));
                }
            }
        }
    }
    let values = simulate_subject(plan, subject, eta, policy()).unwrap();
    // The effect-only pass applies every effect at every record, so it refuses a lumped plan by
    // name (issue #183).
    let first = simulate_subject_with_sensitivities(plan, subject, eta, policy());
    let first = if plan.model.iov_lumped.is_empty() {
        Some(first.unwrap())
    } else {
        assert!(first.unwrap_err().to_string().contains("iov_lumped"));
        None
    };
    let second =
        simulate_subject_with_joint_second_order_sensitivities(plan, subject, eta, policy())
            .unwrap();
    for (row, jet) in centre.iter().enumerate() {
        let near = |got: f64, want: f64, scale: f64| {
            close(got, want, scale, 1e-11, &format!("{name} passes"))
        };
        near(values[row].prediction, jet.value, jet.value.abs());
        for (k, got) in first
            .iter()
            .flat_map(|first| first[row].eta_derivatives.iter().enumerate())
        {
            near(*got, jet.d1[fixed + k], scale[0]);
        }
        for a in 0..n {
            near(second[row].gradient[a], jet.d1[a], scale[0]);
            for b in 0..n {
                near(second[row].hessian[a][b], jet.d2[a][b], scale[1]);
            }
        }
    }
}

/// The instants and amounts of a lumped plan's rules move with the effects of each chain's own
/// occasion, exactly at every order.
#[test]
fn a_lumped_plans_derivatives_are_the_differences_of_the_order_below() {
    for kind in &lumped_kinds() {
        let (plan, eta) = lumped(kind);
        // Read while the zero-order kernel still holds the dose at 12 + T2 (18.06 h).
        let soon = json!({"time": 18.9, "order": 1, "source_row": 700,
                          "kind": "observation", "value": 1.0});
        let subject = &switched_subject(kind, vec![soon]);
        let mut direction = vec![0.0; eta.len()];
        let tail = eta.len() - SWITCHED.len();
        direction[tail..].copy_from_slice(&[1.0, -0.7, 0.6, 0.9, -0.8]);
        orders_are_differences(&plan, subject, &eta, &direction, kind.name);
    }
}

/// The lumped plan is the occasion-level plan with a copy of the effects per occasion. That plan
/// runs on the integrator's occasion loop, which applies events by its own jumps: the two score
/// one subject alike, with the same gradient and Hessian. The kind with a declared starting amount
/// that reads an occasion effect holds the integrator's generated reset to the baseline of the
/// occasion it falls in; it returned to the first occasion's.
#[test]
fn a_lumped_plan_scores_as_the_occasion_plan_with_the_same_rules() {
    for kind in lowered_kinds() {
        let (plan, eta) = lumped(kind);
        let block = compile(&switched(kind, switched_rules(kind), Switch::Block));
        assert!(matches!(block.kernel, CompiledComponent::GenericOde(_)));
        let subject = switched_subject(kind, vec![]);
        let rule = block.occasion_block.as_ref().unwrap();
        let schedule = mantra_engine::occasions::build_subject_schedule(
            rule.observed_rule("a test").unwrap(),
            &subject,
        )
        .unwrap();
        let (want, want_gradient, want_hessian) =
            mantra_engine::occasion_execution::occasion_aware_joint_observation_term_and_period(
                &block,
                &subject,
                &schedule,
                None,
                &eta,
                policy(),
            )
            .unwrap();
        // Both are over `[fixed_log; residual_log; ETA_T.., K_A_1, K_T_1, K_A_2, K_T_2]`.
        let (got, gradient, hessian) =
            mantra_engine::observation_nll_joint_gradient_hessian(&plan, &subject, &eta, policy())
                .unwrap();
        close(got, want, want.abs(), 1e-7, kind.name);
        assert_eq!(gradient.len(), want_gradient.len());
        let largest = |row: &[f64]| row.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let scale = want_hessian
            .iter()
            .map(|row| largest(row))
            .fold(0.0, f64::max);
        for (a, want) in want_gradient.iter().enumerate() {
            close(gradient[a], *want, largest(&want_gradient), 1e-6, kind.name);
            for (b, want) in want_hessian[a].iter().enumerate() {
                close(hessian[a][b], *want, scale, 1e-6, kind.name);
            }
        }
    }
}

/// The trace lists the schedule the kernel runs: each chain under its root's occasion alone.
#[test]
fn a_lumped_plans_trace_reads_each_occasions_effects() {
    let (plan, eta) = lumped(&KINDS[0]);
    let population = SegmentedPopulation {
        subjects: vec![switched_subject(&KINDS[0], vec![])],
        ..switched_population(vec![supplied(&KINDS[0])])
    };
    let effects = [(population.subjects[0].subject.0.clone(), eta.clone())].into();
    let trace =
        mantra_engine::model_events::trace_population(&plan, &population, &effects).unwrap();
    let subject = &trace.subjects[0];
    assert_eq!(subject.status, "resolved", "{:?}", subject.refusal);
    let (t1, t2) = (delay_in(1), delay_in(2));
    let index = |id: &str| trace.coordinates.iter().position(|c| c == id).unwrap();
    let find = |rule: &str, ordinal: u32, firing: u32| {
        subject
            .events
            .iter()
            .find(|e| (e.rule.as_str(), e.ordinal, e.firing) == (rule, ordinal, firing))
            .unwrap()
    };
    for (event, time, amount, by_first, by_second) in [
        (find("start", 1, 0), t1, Some(rescue_in(1)), t1, 0.0),
        (find("each", 0, 1), 12.0 + t2, Some(rescue_in(2)), 0.0, t2),
        (
            find("full", 1, 0),
            2.0 * t1,
            Some(rescue_in(1)),
            2.0 * t1,
            0.0,
        ),
    ] {
        close(event.time, time, time, 1e-14, "time");
        close(
            event.amount.unwrap(),
            amount.unwrap(),
            30.0,
            1e-14,
            "amount",
        );
        close(
            event.time_gradient[index("K_T_1")],
            by_first,
            time,
            1e-13,
            "first",
        );
        close(
            event.time_gradient[index("K_T_2")],
            by_second,
            time,
            1e-13,
            "second",
        );
    }
}

/// The marginal objective of a lumped plan with rules is the same bytes at every thread count.
#[test]
fn a_lumped_plans_objective_is_thread_invariant() {
    for kind in [&KINDS[0], &KINDS[2], &KINDS[6], &TRANSIT] {
        let (plan, eta) = lumped(kind);
        let at = simulate_subject(&plan, &switched_subject(kind, vec![]), &eta, policy()).unwrap();
        let subjects = (0..7)
            .map(|index| {
                let mut rows = supplied(kind);
                let observed = rows.iter_mut().filter(|row| row["kind"] == "observation");
                for (k, (row, at)) in observed.zip(&at).enumerate() {
                    let sign = if (k + index) % 2 == 0 { 1.0 } else { -1.0 };
                    row["value"] = json!(at.prediction * (1.0 + 0.03 * sign));
                }
                for (row, time) in [0.0, 12.0].into_iter().enumerate() {
                    rows.push(json!({"time": time, "order": -1, "source_row": 800 + row,
                        "kind": "series_event", "series": "OCC", "value": row as f64 + 1.0}));
                }
                rows
            })
            .collect();
        let population = switched_population(subjects);
        let run = |threads: usize| {
            let runtime = RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            };
            let result = mantra_engine::evaluate_population(&plan, &population, &runtime).unwrap();
            assert_eq!(result.failed_subjects, 0, "{}", kind.name);
            serde_json::to_string(&result).unwrap()
        };
        let one = run(1);
        for threads in [2, 8] {
            assert_eq!(one, run(threads), "{} at {threads} threads", kind.name);
        }
    }
}

/// A rule that needs the integrator's trajectory, and a `generic_ode`, have no lumped loop.
#[test]
fn a_lumped_plan_the_kernel_cannot_run_is_refused_by_name() {
    let refusal = |model: &Value| {
        load_model_package(&serde_json::to_vec(model).unwrap())
            .and_then(|loaded| loaded.package.compile())
            .unwrap_err()
            .to_string()
    };
    let kind = &KINDS[0];
    let mut guarded = switched_rules(kind);
    guarded[0]["guard"] = json!({"any": [{"all": [{"cmp": "gt",
        "lhs": {"op": "assessed", "endpoint": "DV"},
        "rhs": {"op": "constant", "value": 0.5}}]}]});
    let refused = refusal(&switched(kind, guarded, Switch::Lumped));
    assert!(refused.contains("`iov_lumped`"), "{refused}");
    let plan = compile(&switched(kind, switched_rules(kind), Switch::Lumped));
    let refused = mantra_model::composition::lower::lower_model(&plan.model)
        .and_then(|(lowered, _)| {
            compile_result(&json!({
                "schema_version": "mantra.model-package/v1alpha5",
                "scientific_model": lowered, "data_bindings": [],
                "capability_requirements": [], "extensions": {}}))
        })
        .unwrap_err()
        .to_string();
    assert!(refused.contains("iov_lumped"), "{refused}");
}

fn compile_result(model: &Value) -> mantra_types::Result<ExecutableModelPlan> {
    load_model_package(&serde_json::to_vec(model).unwrap())?
        .package
        .compile()
}

/// A mammillary kernel that keeps each extravascular dose as a history (issue #332): the
/// submodels in turn on one disposition, then the committed route set and complex administration.
fn history_kinds() -> Vec<Kind> {
    let k0ka = include_bytes!("../../../fixtures/mammillary_k0ka.model.json");
    let individual = |id: &str| json!({"source": "individual", "id": id});
    let literal = |value: f64| json!({"source": "literal", "value": value});
    let (event, lag, bio) = (
        json!({"source": "event"}),
        individual("TLAG_i"),
        individual("F_i"),
    );
    let submodels = [
        (
            "mammillary_linear (first-order submodel)",
            json!({"model": "first_order", "amount": event, "rate": individual("KA_i"),
                   "lag": lag, "bioavailability": bio}),
        ),
        (
            "mammillary_linear (zero-order submodel)",
            json!({"model": "zero_order", "amount": event, "rate": null,
                   "duration": individual("TK0_i"), "lag": lag, "bioavailability": bio}),
        ),
        (
            "mammillary_linear (parallel submodel)",
            json!({"model": "parallel", "amount": event, "bioavailability": bio, "pathways": [
                {"kind": "first_order", "fraction": literal(0.65), "rate": individual("KA_i"),
                 "lag": lag},
                {"kind": "zero_order", "fraction": literal(0.35),
                 "duration": individual("TK0_i"), "lag": literal(0.0)}]}),
        ),
        (
            "mammillary_linear (sequential submodel)",
            json!({"model": "k0ka", "amount": event, "zero_order_fraction": individual("FK0_i"),
                   "duration": individual("TK0_i"), "rate": individual("KA_i"), "lag": lag,
                   "bioavailability": bio}),
        ),
        (
            "mammillary_linear (linked sequential submodel)",
            json!({"model": "k0ka_star", "amount": event,
                   "zero_order_fraction": individual("FK0_i"), "duration": individual("TK0_i"),
                   "lag": lag, "bioavailability": bio}),
        ),
        (
            "mammillary_linear (transit submodel)",
            json!({"model": "transit", "rate": "KA_i", "n": 2.5, "bioavailability": "F_i"}),
        ),
    ];
    let kind = |name: &'static str, package: &'static [u8]| Kind {
        name,
        package,
        administration: "extravascular",
        partial_reset: "central",
        lowers: false,
    };
    let mut kinds: Vec<Kind> = submodels
        .into_iter()
        .map(|(name, submodel)| {
            let mut package: Value = serde_json::from_slice(k0ka).unwrap();
            package["scientific_model"]["components"][0]["dosing"]["model"] = submodel;
            let bytes = serde_json::to_vec(&package).unwrap();
            kind(name, Box::leak(bytes.into_boxed_slice()))
        })
        .collect();
    kinds.push(kind(
        HISTORY_ROUTES,
        include_bytes!("../../../fixtures/mammillary_multi_route_absorption.model.json"),
    ));
    kinds.push(kind(
        COMPLEX,
        include_bytes!("../../../fixtures/mammillary_complex_transit_late_depot.model.json"),
    ));
    kinds
}

const HISTORY_ROUTES: &str = "mammillary_linear (routes, first-order submodel)";
const COMPLEX: &str = "mammillary_linear (complex, transit submodel and a released depot)";

/// Doses, one at each supplied dose, and a full reset while the history holds doses in flight,
/// with a dose at its instant. A depot of the complex administration opens its release window 4 h
/// after a dose for 3 h, and a reset before that is over is refused, so its reset waits.
fn history_rules(kind: &Kind, first: Value) -> Value {
    if kind.name == COMPLEX {
        return json!([
            {"id": "start", "trigger": {"kind": "state_start"}, "events": [
                event(first.clone(), dose_action(kind, 40.0)),
                event(first, dose_action(kind, 15.0))]},
            {"id": "full", "trigger": {"kind": "event", "rule": "start", "ordinal": 1},
             "events": [event(literal(13.2), json!({"kind": "reset", "compartments": "all"})),
                        event(literal(13.2), dose_action(kind, 30.0))]}
        ]);
    }
    let mut rules = transit_rules(kind, first);
    if kind.name == HISTORY_ROUTES {
        rules[1]["events"][0]["action"]["administration"] = json!("iv");
    }
    rules
}

fn native_history(kind: &Kind, rules: Value) -> ExecutableModelPlan {
    let plan = compile(&model(kind, rules));
    assert!(matches!(
        plan.kernel,
        CompiledComponent::MammillaryLinear(_)
    ));
    assert!(plan.compilation_notices().is_empty(), "{}", kind.name);
    plan
}

/// Every order at `eta`, dense.
fn joint_jets(
    plan: &ExecutableModelPlan,
    subject: &mantra_data::SubjectEvents,
    eta: &[f64],
) -> Vec<mantra_model::HigherOrderDual> {
    simulate_subject_with_joint_higher_order_sensitivities(
        plan,
        subject,
        eta,
        GradingPolicy::Dense,
        policy(),
    )
    .unwrap()
    .into_iter()
    .map(|row| row.dual)
    .collect()
}

/// Issue #332: a generated dose joins the absorption history, and a full reset empties it of the
/// doses in flight. The kernel without rules, given the same table as records, is the value and,
/// the instants being literal, every derivative.
#[test]
fn an_absorption_history_equals_itself_given_the_events_as_records() {
    for kind in &history_kinds() {
        let plan = native_history(kind, history_rules(kind, literal(6.4)));
        let twin = native_history(kind, json!([]));
        let mut table = vec![(6.4, 40.0, 0), (6.4, 15.0, 1)];
        let reset = if kind.name == COMPLEX {
            6.4 + 13.2
        } else {
            6.4 + 9.0
        };
        table.push((reset, 30.0, 1));
        let mut extra: Vec<Value> = table
            .into_iter()
            .map(|(time, amount, order)| {
                json!({"time": time, "order": order, "kind": "dose",
                       "administration": "extravascular", "amount": amount})
            })
            .collect();
        extra.push(json!({"time": reset, "order": 0, "kind": "reset", "compartments": []}));
        if kind.name != COMPLEX {
            let administration = if kind.name == HISTORY_ROUTES {
                "iv"
            } else {
                "extravascular"
            };
            for time in [2.75, 12.0 + 2.75] {
                extra.push(json!({"time": time, "order": 0, "kind": "dose",
                                  "administration": administration, "amount": 12.5}));
            }
        }
        for (row, record) in extra.iter_mut().enumerate() {
            record["source_row"] = json!(100 + row);
        }
        let mut records = supplied(kind);
        let given = population(vec![records.clone()]);
        records.extend(extra);
        let written = population(vec![records]);
        let eta = eta(&plan);
        let got = joint_jets(&plan, &given.subjects[0], &eta);
        let want = joint_jets(&twin, &written.subjects[0], &eta);
        assert_eq!((got.len(), want.len()), (TIMES.len(), TIMES.len()));
        for ((got, want), time) in got.iter().zip(&want).zip(TIMES) {
            compare_jets(got, want, 1e-10, kind, time);
        }
    }
}

/// With a moving instant, a first-order submodel with no lag and all of its dose is a depot: the
/// history's tangents are held to the depot's amounts, which carry no history, at every order.
#[test]
fn a_first_order_history_equals_a_depot_as_the_instants_move() {
    let routes = history_kinds()
        .into_iter()
        .find(|kind| kind.name == HISTORY_ROUTES)
        .unwrap();
    let written = |extravascular: Value| {
        let mut document = model(&routes, history_rules(&routes, moving()));
        document["scientific_model"]["components"][0]["dosing"]["extravascular"] = extravascular;
        compile(&document)
    };
    let history = written(
        json!({"kind": "absorption", "model": {"model": "first_order",
        "amount": {"source": "event"}, "rate": {"source": "individual", "id": "Ka_i"},
        "lag": {"source": "literal", "value": 0.0},
        "bioavailability": {"source": "literal", "value": 1.0}}}),
    );
    let depot = written(json!({"kind": "depot", "depots": [
        {"rate_constant": "Ka_i", "dosing": "bolus", "dose_fraction": null}]}));
    let subject = &population(vec![supplied(&routes)]).subjects[0];
    let eta = eta(&history);
    let (got, want) = (
        joint_jets(&history, subject, &eta),
        joint_jets(&depot, subject, &eta),
    );
    let last = want[0].d1.len() - 1;
    assert!(want.iter().any(|dual| dual.d1[last].abs() > 1e-3));
    for ((got, want), time) in got.iter().zip(&want).zip(TIMES) {
        compare_jets(got, want, 1e-9, &routes, time);
    }
}

/// Every submodel's tangents at a moving instant are the differences of the order below.
#[test]
fn an_absorption_historys_derivatives_are_the_differences_of_the_order_below() {
    for kind in &history_kinds() {
        let plan = native_history(kind, history_rules(kind, moving()));
        let subject = &population(vec![supplied(kind)]).subjects[0];
        let eta = eta(&plan);
        // A submodel of the shared package reads some of its individual parameters: an effect no
        // read parameter has moves nothing. The delay's own effect moves the generated instants.
        let science = &plan.model;
        let component = serde_json::to_string(&science.components).unwrap();
        let read = |effect: &str| {
            science.individual_parameters.iter().any(|parameter| {
                component.contains(&format!("\"{}\"", parameter.id.0))
                    && serde_json::to_string(&parameter.expression)
                        .unwrap()
                        .contains(&format!("\"{effect}\""))
            })
        };
        let mut direction: Vec<f64> = plan
            .eta_ids
            .iter()
            .map(|id| if read(&id.0) { 0.4 } else { 0.0 })
            .collect();
        assert!(
            direction.iter().any(|weight| *weight != 0.0),
            "{}",
            kind.name
        );
        *direction.last_mut().unwrap() = 1.0;
        orders_are_differences(&plan, subject, &eta, &direction, kind.name);
    }
}

/// What an absorption submodel cannot take from a rule is refused by name when it compiles.
#[test]
fn an_absorption_history_refuses_what_a_rule_cannot_give_it() {
    let refusal = |document: &Value| compile_result(document).unwrap_err().to_string();
    let kinds = history_kinds();
    for kind in &kinds {
        let mut partial = history_rules(kind, literal(6.4));
        let full = partial.as_array().unwrap().len() - 1;
        partial[full]["events"][0]["action"]["compartments"] = json!(["central"]);
        let refused = refusal(&model(kind, partial));
        assert!(
            refused.contains("resets central alone") && refused.contains("partially"),
            "{refused}"
        );
    }
    let kind = &kinds[0];
    let with = |slot: &str, source: Value| {
        let mut document = model(kind, history_rules(kind, literal(6.4)));
        document["scientific_model"]["components"][0]["dosing"]["model"][slot] = source;
        document
    };
    let refused = refusal(&with("lag", json!({"source": "event"})));
    assert!(refused.contains("reads each dose's lag"), "{refused}");
    let refused = refusal(&with("amount", json!({"source": "literal", "value": 50.0})));
    assert!(refused.contains("declares its own"), "{refused}");
    let mut rules = history_rules(kind, literal(6.4));
    rules[0]["events"][0]["action"]["bioavailability"] = json!({"source": "literal", "value": 0.5});
    let refused = refusal(&model(kind, rules.clone()));
    assert!(
        refused.contains("bioavailability") && refused.contains("declares its own"),
        "{refused}"
    );
    // A submodel that leaves the bioavailability to the dose takes the rule's.
    let mut document = with("bioavailability", json!({"source": "event"}));
    document["scientific_model"]["model_events"] = rules;
    let plan = compile(&document);
    let mut halved = with("bioavailability", json!({"source": "event"}));
    halved["scientific_model"]["model_events"][0]["events"][0]["action"]["amount"]["value"] =
        json!(20.0);
    let mut records = supplied(kind);
    for record in records.iter_mut().filter(|row| row["kind"] == "dose") {
        record["bioavailability"] = json!(1.0);
    }
    let subject = &population(vec![records]).subjects[0];
    let run = |plan: &ExecutableModelPlan| {
        simulate_subject(plan, subject, &eta(plan), policy())
            .unwrap()
            .iter()
            .map(|row| row.prediction.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(run(&plan), run(&compile(&halved)));
    // A rule that needs the integrator meets the lowering's own refusal.
    let mut guarded = history_rules(kind, literal(6.4));
    guarded[0]["guard"] = json!({"any": [{"all": [{"cmp": "gt",
        "lhs": {"op": "assessed", "endpoint": "DV"},
        "rhs": {"op": "constant", "value": 0.5}}]}]});
    let refused = refusal(&model(kind, guarded));
    assert!(refused.contains("absorption submodel"), "{refused}");
}
