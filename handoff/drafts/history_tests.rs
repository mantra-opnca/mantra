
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
    let history = written(json!({"kind": "absorption", "model": {"model": "first_order",
        "amount": {"source": "event"}, "rate": {"source": "individual", "id": "Ka_i"},
        "lag": {"source": "literal", "value": 0.0},
        "bioavailability": {"source": "literal", "value": 1.0}}}));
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
        // The delay's own effect moves nothing but the generated instants.
        let mut direction = vec![0.4; eta.len()];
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
