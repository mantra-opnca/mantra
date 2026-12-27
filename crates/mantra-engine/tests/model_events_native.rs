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

/// A kernel under test: its name, its package, the administration of its doses and a compartment
/// a partial reset names.
struct Kind {
    name: &'static str,
    package: &'static [u8],
    administration: &'static str,
    partial_reset: &'static str,
}

const KINDS: &[Kind] = &[
    Kind {
        name: "one_compartment_linear (oral)",
        package: include_bytes!("../../../fixtures/one_compartment_oral.model.json"),
        administration: "extravascular",
        partial_reset: "depot",
    },
    Kind {
        name: "one_compartment_linear (iv, initial state)",
        package: include_bytes!("../../../fixtures/one_compartment_iv_initial_state.model.json"),
        administration: "iv",
        partial_reset: "central",
    },
    Kind {
        name: "one_compartment_michaelis_menten",
        package: include_bytes!(
            "../../../fixtures/one_compartment_michaelis_menten_multi_dose.model.json"
        ),
        administration: "iv",
        partial_reset: "central",
    },
    Kind {
        name: "mammillary_linear (direct)",
        package: include_bytes!("../../../fixtures/mammillary_two_compartment.model.json"),
        administration: "iv",
        partial_reset: "peripheral_1",
    },
    Kind {
        name: "mammillary_linear (depot route)",
        package: include_bytes!("../../../fixtures/mammillary_multi_route_depot.model.json"),
        administration: "extravascular",
        partial_reset: "depot_1",
    },
    Kind {
        name: "matrix_exponential (routes)",
        package: include_bytes!(
            "../../../fixtures/two_compartment_depot_matrix_exponential_multi_route.model.json"
        ),
        administration: "extravascular",
        partial_reset: "Peripheral",
    },
];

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
    for kind in KINDS {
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
            for plan in [&as_generic_ode(&plan), &plan] {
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

/// A metric's reducer cuts the trajectory at the jumps the records state, and a generated event is
/// none of them: a plan with rules is refused, on its own kernel and on the integrator alike.
#[test]
fn derived_metrics_refuse_a_plan_with_rules_on_either_kernel() {
    let kind = &KINDS[0];
    let plan = native(kind, rules(kind, literal(6.123)));
    let request = serde_json::from_value(json!({
        "schema_version": mantra_engine::derived_metrics::DERIVED_METRIC_REQUEST_SCHEMA,
        "target": {"endpoint": "DV"},
        "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 24.0},
                       "event_side": "after"},
        "metrics": [{"id": "auc", "kind": "integral"}],
        "population": {"kind": "typical"}}))
    .unwrap();
    let subjects = population(vec![supplied(kind)]);
    let run = |plan: &ExecutableModelPlan| {
        mantra_engine::derived_metrics::compute_derived_metrics(
            plan,
            &subjects,
            &request,
            &RuntimePolicy::default(),
            "test",
        )
    };
    let lowered = as_generic_ode(&plan);
    for plan in [&plan, &lowered] {
        let error = run(plan).unwrap_err().to_string();
        assert!(error.contains("model event rules"), "{error}");
        let error = mantra_engine::derived_metrics::endpoint_window_integral(
            plan,
            &subjects.subjects[0],
            &eta(plan),
            &RuntimePolicy::default(),
            &mantra_types::SemanticId("DV".into()),
            0,
            0.0,
            24.0,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("model event rules"), "{error}");
    }
    run(&compile(&model(kind, json!([])))).expect("the same request without rules");
}

/// The population objective is the integrator's, and is bitwise the same at any thread count.
#[test]
fn the_population_objective_is_the_lowered_one_and_thread_invariant() {
    for kind in KINDS {
        let plan = native(kind, rules(kind, moving()));
        let ode = as_generic_ode(&plan);
        // Each subject's records are the integrator's predictions at effects of its own, moved by
        // three percent either way.
        let subjects = (0..9)
            .map(|index| {
                let mut rows = supplied(kind);
                let eta: Vec<f64> = eta(&ode)
                    .iter()
                    .enumerate()
                    .map(|(k, e)| 0.3 * e * f64::from((index + k as i32) % 3 - 1))
                    .collect();
                let subject = &population(vec![rows.clone()]).subjects[0];
                let predicted = simulate_subject(&ode, subject, &eta, policy()).unwrap();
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
        let (got, want) = (one.objective.unwrap(), run(&ode, 4).objective.unwrap());
        close(got, want, want.abs(), 1e-7, kind.name);
    }
}
