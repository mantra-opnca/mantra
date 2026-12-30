//! Issue #401: delayed entry, risk gaps, recurrent events, assessed events and competing causes,
//! each against a closed form written here by hand.
//!
//! The model is a bolus into one compartment eliminated at `k_i = K exp(ETA_K)` with the hazard
//! `H0 + B A(t)`, whose accumulated hazard over any window has a closed form; a gap-clock hazard is
//! `H0 + B (t - last event)`. The closed forms share nothing with the gated states, their clocks
//! or the solves that locate a simulated event.
use mantra_data::{compile_event_document, CanonicalEventDocument, SegmentedPopulation};
use mantra_engine::simulate::{SimulatedRecord, SimulationConfig};
use mantra_engine::time_to_event::{declare_entry_law, EntryLaw};
use mantra_engine::{
    conditional_nll_joint_gradient_hessian, conditional_nll_joint_higher_order_derivatives,
    observation_nll_for_plan, simulate_population_stochastic, simulate_subject, KeyedRng,
    PredictionRecordState,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    GradingPolicy, RuntimePolicy,
};
use mantra_types::math;
use serde_json::{json, Value};

const K: f64 = 0.3;
const H0: f64 = 0.02;
const B: f64 = 0.004;
const A0: f64 = 100.0;
const OMEGA: f64 = 0.1;

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

fn drug() -> Value {
    json!({"op": "multiply", "args": [fixed("B"), {"op": "state", "id": "A"}]})
}

fn total() -> Value {
    json!({"op": "add", "args": [fixed("H0"), drug()]})
}

fn since_last(side: &str) -> Value {
    json!({"op": "time_since", "anchor": {"kind": "event", "endpoint": "EVENT"},
        "select": "last", "side": side, "unit": {"symbol": "h"}})
}

fn gap_hazard(side: &str) -> Value {
    json!({"op": "add", "args": [fixed("H0"),
        {"op": "multiply", "args": [fixed("B"), since_last(side)]}]})
}

fn package(hazard: Value, likelihood: Value) -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "event-process",
            "parameters": [
                {"id": "K", "value": K, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "H0", "value": H0, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "B", "value": B, "unit": {"symbol": "1/(mg.h)"}, "domain": "positive", "role": "structural"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_K"], "covariance": [[OMEGA]]}],
            "individual_parameters": [{"id": "K_i", "unit": {"symbol": "1/h"},
                "expression": {"op": "multiply", "args": [fixed("K"),
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}]}}],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A"],
                "derivatives": [{"op": "multiply", "args": [
                    {"op": "negate", "arg": {"op": "individual", "id": "K_i"}},
                    {"op": "state", "id": "A"}]}],
                "dosing": {"mode": "direct", "dose_compartment": "A"}}],
            "interface": {"outputs": [
                {"id": "HAZ", "expression": hazard},
                {"id": "BASE", "expression": fixed("H0")},
                {"id": "DRUG", "expression": drug()}]},
            "endpoints": [{"id": "EVENT", "component": "PK",
                "prediction": {"output": {"id": "HAZ"}}, "likelihood": likelihood}]
        }
    })
}

/// [`package`], with `B` in the unit its hazard gives it.
fn typed_package(hazard: Value, likelihood: Value) -> Value {
    let gap = hazard.to_string().contains("time_since");
    let mut document = package(hazard, likelihood);
    if gap {
        document["scientific_model"]["parameters"][2]["unit"] = json!({"symbol": "1/h2"});
        // The amount-driven ports are no hazard of this model.
        document["scientific_model"]["interface"]["outputs"]
            .as_array_mut()
            .unwrap()
            .truncate(1);
    }
    document
}

fn compile(document: &Value) -> Result<ExecutableModelPlan, String> {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .map_err(|error| error.to_string())?
        .package
        .compile()
        .map_err(|error| error.to_string())
}

fn plan(hazard: Value, mut fields: Value) -> ExecutableModelPlan {
    fields["kind"] = json!("time_to_event");
    compile(&typed_package(hazard, fields)).unwrap()
}

fn delayed() -> Value {
    json!({"entry": "ENTRY", "end_of_follow_up": "FU"})
}

fn gaps() -> Value {
    json!({"risk_gaps": {"suspend": "OUT", "resume": "BACK"}, "end_of_follow_up": "FU"})
}

fn assessed() -> Value {
    json!({"assessments": "VISIT", "end_of_follow_up": "FU"})
}

fn recurrent(clock: &str) -> Value {
    json!({"process": {"kind": "recurrent", "clock": clock}})
}

fn causes() -> Value {
    json!({"end_of_follow_up": "FU", "causes": {"record_value": "CAUSE", "causes": [
        {"id": "background", "code": 1, "hazard": "BASE"},
        {"id": "drug", "code": 2, "hazard": "DRUG"}]}})
}

/// One subject per entry of `subjects`: a bolus at 0, its end of follow-up, and the given records
/// (no subject, row or order).
fn population(subjects: &[Vec<Value>], follow_up: f64) -> SegmentedPopulation {
    let mut all = Vec::new();
    for (index, records) in subjects.iter().enumerate() {
        let subject = format!("s{}", index + 1);
        let mut rows = vec![
            json!({"time": 0.0, "order": 0, "kind": "dose", "administration": "iv", "amount": A0}),
            json!({"time": 0.0, "kind": "covariate_value", "covariate": "FU", "value": follow_up}),
        ];
        rows.extend(records.iter().cloned());
        for mut row in rows {
            row["subject"] = json!(subject);
            row["source_row"] = json!(all.len());
            if row.get("order").is_none() {
                row["order"] = if row["kind"] == "covariate_value" {
                    Value::Null
                } else {
                    json!(2)
                };
            }
            all.push(row);
        }
    }
    let marker = |id: &str| json!({"id": id, "value": {"type": "marker"}, "missingness": {"policy": "forbidden"}});
    // A declared record value is on every record, so only a caused population declares one.
    let causes = if all.iter().any(|row| row.get("record_values").is_some()) {
        json!([{"id": "CAUSE", "value": {"type": "numeric", "unit": "1"},
            "missingness": {"policy": "forbidden"}}])
    } else {
        json!([])
    };
    let series = ["ENTRY", "OUT", "BACK", "VISIT", "LAST"].map(marker);
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "FU", "value": {"type": "numeric", "unit": "h"},
            "missingness": {"policy": "forbidden"}}],
        "series": series,
        "record_values": causes,
        "records": all
    }))
    .unwrap();
    compile_event_document(&document).unwrap()
}

fn mark(series: &str, time: f64) -> Value {
    // A visit and the record it makes share an instant, so both say which comes first.
    json!({"time": time, "order": 1, "kind": "series_event", "series": series})
}

fn event(time: f64) -> Value {
    json!({"time": time, "kind": "observation", "value": time, "endpoint": "EVENT"})
}

fn at_order(mut record: Value, order: i64) -> Value {
    record["order"] = json!(order);
    record
}

fn caused(time: f64, code: i64) -> Value {
    let mut record = event(time);
    record["record_values"] = json!({"CAUSE": code});
    record
}

fn censored(time: f64) -> Value {
    json!({"time": time, "kind": "censored_observation", "direction": "right", "uloq": time,
        "endpoint": "EVENT"})
}

fn between(lower: f64, upper: f64) -> Value {
    json!({"time": upper, "kind": "censored_observation", "direction": "interval",
        "lloq": lower, "uloq": upper, "endpoint": "EVENT"})
}

fn found_at(upper: f64) -> Value {
    json!({"time": upper, "kind": "censored_observation", "direction": "left",
        "lloq": upper, "endpoint": "EVENT"})
}

/// Natural parameters and the random effect.
#[derive(Clone, Copy)]
struct At {
    k: f64,
    h0: f64,
    b: f64,
    eta: f64,
}

const TRUTH: At = At {
    k: K,
    h0: H0,
    b: B,
    eta: 0.0,
};

impl At {
    fn eta(eta: f64) -> Self {
        Self { eta, ..TRUTH }
    }

    fn rate(self) -> f64 {
        self.k * math::exp(self.eta)
    }

    /// The hazard at `t`.
    fn hazard(self, t: f64) -> f64 {
        self.h0 + self.drug(t)
    }

    fn drug(self, t: f64) -> f64 {
        self.b * A0 * math::exp(-self.rate() * t)
    }

    /// The hazard accumulated over `(from, to]`.
    fn over(self, from: f64, to: f64) -> f64 {
        let k = self.rate();
        self.h0 * (to - from) + self.b * A0 * (math::exp(-k * from) - math::exp(-k * to)) / k
    }

    fn gap_over(self, gap: f64) -> f64 {
        self.h0 * gap + 0.5 * self.b * gap * gap
    }
}

fn solver() -> GenericOdeSolverPolicy {
    let mut policy = GenericOdeSolverPolicy::default();
    policy.tolerances.rtol = 1e-10;
    policy.tolerances.atol = 1e-12;
    policy
}

fn set_method(policy: &mut GenericOdeSolverPolicy, method: GenericOdeSolverMethod) {
    policy.value_only = method;
    policy.first_order = method;
    policy.second_order = method;
    policy.higher_order = method;
}

fn nll(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    eta: f64,
) -> Result<f64, String> {
    simulate_subject(plan, &population.subjects[0], &[eta], solver())
        .and_then(|p| observation_nll_for_plan(&p, plan))
        .map_err(|error| error.to_string())
}

fn entered(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> SegmentedPopulation {
    declare_entry_law(plan, population, Some(EntryLaw::EntrantPopulation))
        .unwrap()
        .unwrap()
        .scored
}

fn near(a: f64, b: f64, tolerance: f64) {
    assert!((a - b).abs() <= tolerance * b.abs().max(1.0), "{a} vs {b}");
}

/// Every process with one subject's records and its closed-form negative log-likelihood.
#[allow(clippy::type_complexity)]
fn cases() -> Vec<(
    &'static str,
    ExecutableModelPlan,
    SegmentedPopulation,
    Box<dyn Fn(At) -> f64>,
)> {
    let one = |records: Vec<Value>| population(&[records], 24.0);
    let mut out: Vec<(_, _, _, Box<dyn Fn(At) -> f64>)> = Vec::new();
    let p = plan(total(), delayed());
    let data = entered(&p, &one(vec![mark("ENTRY", 3.0), event(7.5)]));
    out.push((
        "delayed entry, event",
        p.clone(),
        data,
        Box::new(|at| at.over(3.0, 7.5) - math::ln(at.hazard(7.5))),
    ));
    let data = entered(&p, &one(vec![mark("ENTRY", 3.0), censored(24.0)]));
    out.push((
        "delayed entry, censored",
        p,
        data,
        Box::new(|at| at.over(3.0, 24.0)),
    ));
    out.push((
        "risk gaps, event",
        plan(total(), gaps()),
        one(vec![
            mark("OUT", 2.0),
            mark("BACK", 5.0),
            mark("OUT", 9.0),
            mark("BACK", 11.0),
            event(14.0),
        ]),
        Box::new(|at| {
            at.over(0.0, 2.0) + at.over(5.0, 9.0) + at.over(11.0, 14.0) - math::ln(at.hazard(14.0))
        }),
    ));
    out.push((
        "a gap never closed",
        plan(total(), gaps()),
        one(vec![mark("OUT", 6.0), censored(24.0)]),
        Box::new(|at| at.over(0.0, 6.0)),
    ));
    out.push((
        "interval",
        plan(total(), assessed()),
        one(vec![
            mark("VISIT", 4.0),
            mark("VISIT", 8.0),
            mark("VISIT", 12.0),
            between(4.0, 8.0),
        ]),
        Box::new(|at| at.over(0.0, 4.0) - math::ln(-math::exp_m1(-at.over(4.0, 8.0)))),
    ));
    out.push((
        "left",
        plan(total(), assessed()),
        one(vec![mark("VISIT", 4.0), found_at(4.0)]),
        Box::new(|at| -math::ln(-math::exp_m1(-at.over(0.0, 4.0)))),
    ));
    out.push((
        "recurrent, total time",
        plan(total(), recurrent("total")),
        one(vec![event(2.0), event(5.0), event(11.0), censored(24.0)]),
        Box::new(|at| {
            at.over(0.0, 24.0)
                - [2.0, 5.0, 11.0]
                    .iter()
                    .map(|&t| math::ln(at.hazard(t)))
                    .sum::<f64>()
        }),
    ));
    out.push((
        "recurrent, gap time",
        plan(gap_hazard("before"), recurrent("gap")),
        one(vec![event(2.0), event(5.0), event(11.0), censored(24.0)]),
        Box::new(|at| {
            [2.0, 3.0, 6.0, 13.0]
                .iter()
                .map(|&gap| at.gap_over(gap))
                .sum::<f64>()
                - [2.0, 3.0, 6.0]
                    .iter()
                    .map(|&gap| math::ln(at.h0 + at.b * gap))
                    .sum::<f64>()
        }),
    ));
    let p = plan(
        gap_hazard("before"),
        json!({"entry": "ENTRY",
            "process": {"kind": "recurrent", "clock": "gap", "origin": "LAST"}}),
    );
    let data = entered(
        &p,
        &one(vec![
            mark("LAST", 1.0),
            mark("ENTRY", 3.0),
            event(5.0),
            censored(24.0),
        ]),
    );
    out.push((
        "gap time with an event before entry",
        p,
        data,
        Box::new(|at| {
            at.gap_over(4.0) - at.gap_over(2.0) - math::ln(at.h0 + at.b * 4.0) + at.gap_over(19.0)
        }),
    ));
    for (name, code) in [("background", 1), ("drug", 2)] {
        out.push((
            name,
            plan(total(), causes()),
            one(vec![caused(7.5, code)]),
            Box::new(move |at| {
                at.over(0.0, 7.5) - math::ln(if code == 1 { at.h0 } else { at.drug(7.5) })
            }),
        ));
    }
    out
}

#[test]
fn every_process_scores_its_closed_form() {
    for (name, plan, population, expected) in cases() {
        for eta in [-0.6, 0.0, 0.4] {
            let value = nll(&plan, &population, eta).unwrap_or_else(|e| panic!("{name}: {e}"));
            let expected = expected(At::eta(eta));
            assert!(
                (value - expected).abs() < 1e-7,
                "{name}: {value} vs {expected}"
            );
        }
    }
}

/// The joint coordinate is `[ln K, ln H0, ln B, eta]`; the closed form is differenced in it.
fn moved(at: At, coordinate: usize, by: f64) -> At {
    let mut at = at;
    match coordinate {
        0 => at.k *= math::exp(by),
        1 => at.h0 *= math::exp(by),
        2 => at.b *= math::exp(by),
        _ => at.eta += by,
    }
    at
}

#[test]
fn every_solver_differentiates_every_process_as_its_closed_form() {
    let methods = [
        GenericOdeSolverMethod::Bdf,
        GenericOdeSolverMethod::Tsit45,
        GenericOdeSolverMethod::Tsit45Jet,
        GenericOdeSolverMethod::Vern7Jet,
        GenericOdeSolverMethod::Rodas4Jet,
    ];
    let eta = 0.2;
    for (name, plan, population, closed) in cases() {
        let with_prior = |at: At| closed(at) + 0.5 * at.eta * at.eta / OMEGA;
        for method in methods {
            let mut policy = solver();
            set_method(&mut policy, method);
            let (_, gradient, hessian) = conditional_nll_joint_gradient_hessian(
                &plan,
                &population.subjects[0],
                &[eta],
                policy,
            )
            .unwrap_or_else(|error| panic!("{name}, {method:?}: {error}"));
            assert_eq!(gradient.len(), 4);
            let at = At::eta(eta);
            for i in 0..4 {
                let h = 1e-5;
                let first =
                    (with_prior(moved(at, i, h)) - with_prior(moved(at, i, -h))) / (2.0 * h);
                assert!(
                    (gradient[i] - first).abs() < 1e-6,
                    "{name}, {method:?}, d{i}: {} vs {first}",
                    gradient[i]
                );
                for (j, &exact) in hessian[i].iter().enumerate() {
                    let h = 1e-3;
                    let f = |a: f64, b: f64| with_prior(moved(moved(at, i, a), j, b));
                    let second = (f(h, h) - f(h, -h) - f(-h, h) + f(-h, -h)) / (4.0 * h * h);
                    assert!(
                        (exact - second).abs() < 2e-5 * second.abs().max(1.0),
                        "{name}, {method:?}, d{i}{j}: {exact} vs {second}"
                    );
                }
            }
        }
    }
}

/// The third- and fourth-order jets against central differences of the order below, in the random
/// effect's direction.
#[test]
fn the_higher_orders_are_the_derivatives_of_the_order_below() {
    let eta = 0.2;
    let h = 1e-4;
    for (name, plan, population, _) in cases() {
        for method in [
            GenericOdeSolverMethod::Bdf,
            GenericOdeSolverMethod::Tsit45Jet,
        ] {
            let mut policy = solver();
            set_method(&mut policy, method);
            let jet = |eta: f64| {
                conditional_nll_joint_higher_order_derivatives(
                    &plan,
                    &population.subjects[0],
                    &[eta],
                    GradingPolicy::Dense,
                    policy,
                )
                .unwrap_or_else(|error| panic!("{name}, {method:?}: {error}"))
            };
            let (low, at, high) = (jet(eta - h), jet(eta), jet(eta + h));
            for i in 0..4 {
                for j in 0..4 {
                    let third = (high.d2.get(i, j) - low.d2.get(i, j)) / (2.0 * h);
                    let exact = at.d3[[i, j, 3]];
                    assert!(
                        (exact - third).abs() < 1e-4 * third.abs().max(1.0),
                        "{name}, {method:?}, d3[{i}{j}3]: {exact} vs {third}"
                    );
                    let fourth = (high.d3[[i, j, 3]] - low.d3[[i, j, 3]]) / (2.0 * h);
                    let exact = at.d4[[i, j, 3, 3]];
                    assert!(
                        (exact - fourth).abs() < 1e-4 * fourth.abs().max(1.0),
                        "{name}, {method:?}, d4[{i}{j}33]: {exact} vs {fourth}"
                    );
                }
            }
        }
    }
}

/// Each plausible wrong score of the same records is far from what is scored.
#[test]
fn the_wrong_scores_are_not_what_is_scored() {
    let all = cases();
    let value = |name: &str| {
        let (_, plan, population, _) = all.iter().find(|case| case.0 == name).unwrap();
        nll(plan, population, 0.0).unwrap()
    };
    let at = TRUTH;
    let ignored_entry = at.over(0.0, 7.5) - math::ln(at.hazard(7.5));
    assert!((value("delayed entry, event") - ignored_entry).abs() > 0.1);
    let midpoint = at.over(0.0, 6.0) - math::ln(at.hazard(6.0));
    assert!((value("interval") - midpoint).abs() > 0.1);
    // Each event scored as a first event from the origin.
    let summed: f64 = [2.0, 5.0, 11.0, 24.0]
        .iter()
        .map(|&t| at.over(0.0, t))
        .sum();
    let logs: f64 = [2.0, 5.0, 11.0]
        .iter()
        .map(|&t| math::ln(at.hazard(t)))
        .sum();
    assert!((value("recurrent, total time") - (summed - logs)).abs() > 0.1);
    let total_clock = at.gap_over(24.0)
        - [2.0, 5.0, 11.0]
            .iter()
            .map(|&t| math::ln(at.h0 + at.b * t))
            .sum::<f64>();
    assert!((value("recurrent, gap time") - total_clock).abs() > 0.1);
    // One cause's own survival in place of the total.
    let own_survival = at.h0 * 7.5 - math::ln(at.h0);
    assert!((value("background") - own_survival).abs() > 0.1);
}

/// `ln(1 - exp(-I))` keeps its digits where the window's hazard is tiny and where it is huge.
#[test]
fn an_assessed_window_is_scored_in_both_tails() {
    let plan = plan(total(), assessed());
    for scale in [1e-12, 1e3] {
        let mut document = package(
            total(),
            json!({"kind": "time_to_event", "assessments": "VISIT"}),
        );
        document["scientific_model"]["parameters"][1]["value"] = json!(H0 * scale);
        document["scientific_model"]["parameters"][2]["value"] = json!(B * scale);
        let scaled = compile(&document).unwrap();
        let data = population(
            &[vec![
                mark("VISIT", 4.0),
                mark("VISIT", 8.0),
                between(4.0, 8.0),
            ]],
            24.0,
        );
        let at = At {
            h0: H0 * scale,
            b: B * scale,
            ..TRUTH
        };
        let window = at.over(4.0, 8.0);
        let expected = at.over(0.0, 4.0) - if scale < 1.0 { math::ln(window) } else { 0.0 };
        near(nll(&scaled, &data, 0.0).unwrap(), expected, 1e-6);
    }
    drop(plan);
}

fn refusal(plan: &ExecutableModelPlan, records: Vec<Value>) -> String {
    match nll(plan, &population(&[records], 24.0), 0.0) {
        Ok(value) => panic!("scored {value}"),
        Err(error) => error,
    }
}

#[test]
fn records_outside_the_declared_process_are_refused_by_name() {
    let refuses = |plan: &ExecutableModelPlan, records: Vec<Value>, what: &str| {
        let error = refusal(plan, records);
        assert!(error.contains(what), "{what}: {error}");
    };
    let late = plan(total(), delayed());
    refuses(
        &late,
        vec![mark("ENTRY", 3.0), event(7.0)],
        "declares no entry law",
    );
    refuses(&late, vec![event(7.0)], "of which the subject has 0");
    let gapped = plan(total(), gaps());
    refuses(
        &gapped,
        vec![mark("OUT", 2.0), mark("BACK", 5.0), event(3.0)],
        "inside a declared risk gap",
    );
    refuses(
        &gapped,
        vec![mark("BACK", 5.0), event(7.0)],
        "has not suspended",
    );
    refuses(
        &gapped,
        vec![
            mark("OUT", 2.0),
            mark("OUT", 3.0),
            mark("BACK", 5.0),
            event(7.0),
        ],
        "already suspended",
    );
    let visits = plan(total(), assessed());
    refuses(
        &visits,
        vec![mark("VISIT", 4.0), between(4.0, 9.0)],
        "not both assessments",
    );
    // Its only assessment is past its follow-up of 24: scored, it could not be simulated.
    refuses(
        &visits,
        vec![mark("VISIT", 24.5), found_at(24.5)],
        "after the declared end of follow-up 24",
    );
    assert!(nll(
        &visits,
        &population(&[vec![mark("VISIT", 24.0), found_at(24.0)]], 24.0),
        0.0
    )
    .is_ok());
    let again = plan(total(), recurrent("total"));
    refuses(
        &again,
        vec![event(2.0), event(5.0)],
        "exactly one right-censored record",
    );
    refuses(
        &again,
        vec![event(5.0), at_order(event(5.0), 3), censored(24.0)],
        "two events at one time",
    );
    let competing = plan(total(), causes());
    refuses(&competing, vec![event(5.0)], "names no cause");
    refuses(&competing, vec![caused(5.0, 7)], "does not declare");
}

#[test]
fn an_entry_law_is_declared_for_a_delayed_entry_and_for_nothing_else() {
    let data = population(&[vec![mark("ENTRY", 3.0), event(7.0)]], 24.0);
    let late = plan(total(), delayed());
    let error = declare_entry_law(&late, &data, None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("declare whose random"), "{error}");
    let error = declare_entry_law(
        &plan(total(), json!({})),
        &data,
        Some(EntryLaw::EntrantPopulation),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("no time_to_event endpoint"), "{error}");
    // Under the origin law the two populations' scores differ by the survival to entry.
    let laws = declare_entry_law(&late, &data, Some(EntryLaw::OriginPopulation))
        .unwrap()
        .unwrap();
    let numerator = nll(&late, &laws.scored, 0.3).unwrap();
    let denominator = nll(&late, &laws.normalizer.unwrap(), 0.3).unwrap();
    let at = At::eta(0.3);
    near(
        numerator,
        at.over(0.0, 7.0) - math::ln(at.hazard(7.0)),
        1e-8,
    );
    near(denominator, at.over(0.0, 3.0), 1e-8);
}

#[test]
fn declarations_with_no_likelihood_are_refused_at_compile() {
    let refuses = |hazard: Value, mut fields: Value, what: &str| {
        fields["kind"] = json!("time_to_event");
        let error = compile(&typed_package(hazard, fields)).unwrap_err();
        assert!(error.contains(what), "{what}: {error}");
    };
    let mut both = causes();
    both["process"] = json!({"kind": "recurrent", "clock": "total"});
    refuses(total(), both, "competing causes are terminal");
    let mut both = causes();
    both["assessments"] = json!("VISIT");
    refuses(total(), both, "interval-censored causes");
    let mut both = recurrent("total");
    both["assessments"] = json!("VISIT");
    refuses(total(), both, "exact times");
    refuses(total(), recurrent("gap"), "does not read `time_since`");
    refuses(gap_hazard("before"), recurrent("total"), "is a `gap` clock");
    refuses(gap_hazard("before"), json!({}), "its process is `single`");
    refuses(gap_hazard("after"), recurrent("gap"), "side: after");
    let mut one = causes();
    one["causes"]["causes"][1]["hazard"] = json!("BASE");
    refuses(total(), one, "share one hazard output");
    let mut missing = causes();
    missing["causes"]["causes"][1]["hazard"] = json!("HAZ");
    refuses(total(), missing, "not the sum of its causes");
    // An event never acts on the pharmacology.
    let mut document = typed_package(gap_hazard("before"), {
        let mut fields = recurrent("gap");
        fields["kind"] = json!("time_to_event");
        fields
    });
    document["scientific_model"]["components"][0]["derivatives"][0] = json!({"op": "multiply",
        "args": [{"op": "negate", "arg": since_last("before")}, {"op": "state", "id": "A"}]});
    let error = compile(&document).unwrap_err();
    assert!(error.contains("acts on its own hazard only"), "{error}");
}

fn simulate(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    threads: usize,
) -> Vec<SimulatedRecord> {
    let report = simulate_population_stochastic(
        plan,
        population,
        &SimulationConfig {
            seed: 401,
            generic_ode_solver: solver(),
            ..SimulationConfig::default()
        },
        &RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        },
        "event-process",
    )
    .unwrap();
    assert_eq!(report.simulation_failure, None);
    report.records
}

fn draw(subject: &str, part: &str) -> f64 {
    KeyedRng::new(401, None, 0, subject, &format!("time_to_event/EVENT{part}"))
        .sample_uniform()
        .clamp(1e-300, 1.0 - 1e-16)
}

/// Every drawn event is where the closed form reaches the running sum of its keyed draws.
#[test]
fn recurrent_events_are_where_the_accumulated_hazard_reaches_its_draws() {
    let data = population(&vec![vec![event(1.0), censored(48.0)]; 60], 48.0);
    for clock in ["total", "gap"] {
        let hazard = if clock == "gap" {
            gap_hazard("before")
        } else {
            total()
        };
        let records = simulate(&plan(hazard, recurrent(clock)), &data, 1);
        let mut events = 0;
        for subject in &data.subjects {
            let of: Vec<_> = records
                .iter()
                .filter(|r| r.subject == subject.subject)
                .collect();
            let (last, drawn) = of.split_last().unwrap();
            assert_eq!(last.record_state, PredictionRecordState::Censored);
            assert_eq!(last.time, 48.0);
            let at = At::eta(last.eta[0]);
            let (mut accumulated, mut target, mut from) = (0.0, 0.0, 0.0);
            for (j, record) in drawn.iter().enumerate() {
                assert_eq!(record.record_state, PredictionRecordState::Observed);
                accumulated += if clock == "gap" {
                    at.gap_over(record.time - from)
                } else {
                    at.over(from, record.time)
                };
                let part = if j == 0 {
                    String::new()
                } else {
                    format!("/recurrence/{j}")
                };
                target -= math::ln(draw(&subject.subject.0, &part));
                near(accumulated, target, 1e-6);
                from = record.time;
                events += 1;
            }
            let rows: std::collections::BTreeSet<_> = of.iter().map(|r| r.source_row).collect();
            assert_eq!(rows.len(), of.len(), "each record keeps a row of its own");
        }
        assert!(events > 60, "{clock}: {events} events");
    }
}

#[test]
fn assessments_coarsen_a_drawn_event_to_the_two_that_bound_it() {
    let records = vec![
        mark("VISIT", 4.0),
        mark("VISIT", 8.0),
        mark("VISIT", 16.0),
        event(5.0),
    ];
    let data = population(&vec![records; 200], 24.0);
    let drawn = simulate(&plan(total(), assessed()), &data, 1);
    let mut seen = [0usize; 4];
    for record in &drawn {
        let at = At::eta(record.eta[0]);
        let target = -math::ln(draw(&record.subject.0, ""));
        let visits = [0.0, 4.0, 8.0, 16.0];
        let found = (1..4).find(|&v| at.over(0.0, visits[v]) >= target);
        assert_eq!(record.record_state, PredictionRecordState::Censored);
        match found {
            Some(1) => {
                assert_eq!(
                    (record.time, record.lloq, record.uloq),
                    (4.0, Some(4.0), None)
                );
                seen[0] += 1;
            }
            Some(v) => {
                assert_eq!(
                    (record.time, record.lloq, record.uloq),
                    (visits[v], Some(visits[v - 1]), Some(visits[v]))
                );
                seen[v - 1] += 1;
            }
            None => {
                assert_eq!(
                    (record.time, record.lloq, record.uloq),
                    (16.0, None, Some(16.0))
                );
                seen[3] += 1;
            }
        }
    }
    assert!(seen.iter().all(|&n| n > 5), "{seen:?}");
}

/// The cause is drawn by the hazards at the event, not by the shares of the accumulated hazards.
#[test]
fn a_cause_is_drawn_by_the_hazards_at_its_event() {
    let data = population(&vec![vec![caused(5.0, 1)]; 300], 24.0);
    let records = simulate(&plan(total(), causes()), &data, 1);
    let (mut events, mut by_share) = (0, 0);
    for record in &records {
        let at = At::eta(record.eta[0]);
        let Some(cause) = &record.cause else {
            assert_eq!(record.record_state, PredictionRecordState::Censored);
            continue;
        };
        events += 1;
        let u = draw_raw(&record.subject.0, "/cause");
        let now = at.h0 / at.hazard(record.time);
        assert_eq!(
            cause.0 == "background",
            u < now,
            "{} at {}",
            cause.0,
            record.time
        );
        let share = at.h0 * record.time / at.over(0.0, record.time);
        by_share += usize::from((u < share) != (u < now));
    }
    assert!(events > 200, "{events} events");
    assert!(
        by_share > 5,
        "the wrong rule would have agreed on every subject"
    );
}

fn draw_raw(subject: &str, part: &str) -> f64 {
    KeyedRng::new(401, None, 0, subject, &format!("time_to_event/EVENT{part}")).sample_uniform()
}

#[test]
fn every_simulated_process_is_bitwise_thread_invariant() {
    let visits = vec![mark("VISIT", 4.0), mark("VISIT", 8.0), event(5.0)];
    for (plan, records) in [
        (plan(total(), causes()), vec![caused(5.0, 1)]),
        (plan(total(), assessed()), visits),
        (
            plan(gap_hazard("before"), recurrent("gap")),
            vec![censored(24.0)],
        ),
    ] {
        let data = population(&vec![records; 24], 24.0);
        let one = simulate(&plan, &data, 1);
        for threads in [2, 8] {
            let many = simulate(&plan, &data, threads);
            assert_eq!(
                serde_json::to_string(&one).unwrap(),
                serde_json::to_string(&many).unwrap()
            );
        }
    }
}

/// Under the origin law a simulated subject is the first drawn who survives to entry, so its
/// random effect follows the survivors' law, `p(eta) S(entry | eta)`, and its event is after entry;
/// under the entrant law it is one draw of the declared law.
#[test]
fn the_origin_population_is_simulated_through_its_survivors() {
    let mut document = package(
        total(),
        json!({"kind": "time_to_event", "entry": "ENTRY", "end_of_follow_up": "FU"}),
    );
    // Most of the hazard is the drug's, so survival to entry says much of the elimination rate.
    document["scientific_model"]["parameters"][2]["value"] = json!(0.02);
    document["scientific_model"]["random_effects"][0]["covariance"] = json!([[0.5]]);
    let plan = compile(&document).unwrap();
    let entry = 4.0;
    let data = population(&vec![vec![mark("ENTRY", entry), event(7.0)]; 1500], 24.0);
    let survival = |eta: f64| {
        math::exp(
            -At {
                b: 0.02,
                ..At::eta(eta)
            }
            .over(0.0, entry),
        )
    };
    // The survivors' mean effect, by a trapezoid over the declared law.
    let (mut mass, mut first) = (0.0, 0.0);
    for i in -600..=600 {
        let z = f64::from(i) * 0.01;
        let eta = 0.5f64.sqrt() * z;
        let weight = math::exp(-0.5 * z * z) * survival(eta);
        mass += weight;
        first += weight * eta;
    }
    let survivors = first / mass;
    assert!(survivors > 0.2, "{survivors}");
    for (law, expected) in [
        (EntryLaw::EntrantPopulation, 0.0),
        (EntryLaw::OriginPopulation, survivors),
    ] {
        let declared = declare_entry_law(&plan, &data, Some(law))
            .unwrap()
            .unwrap()
            .scored;
        let records = simulate(&plan, &declared, 4);
        assert_eq!(records.len(), 1500, "every seat is filled");
        assert!(records.iter().all(|record| record.time > entry));
        let mean = records.iter().map(|r| r.eta[0]).sum::<f64>() / 1500.0;
        // Four standard errors of a mean of 1500 draws of variance at most one half.
        assert!(
            (mean - expected).abs() < 4.0 * (0.5f64 / 1500.0).sqrt(),
            "{law:?}: {mean} vs {expected}"
        );
        assert_eq!(
            serde_json::to_string(&records).unwrap(),
            serde_json::to_string(&simulate(&plan, &declared, 1)).unwrap()
        );
    }
    // Nobody enters after a hazard this large, and the simulation says so.
    document["scientific_model"]["parameters"][1]["value"] = json!(50.0);
    let plan = compile(&document).unwrap();
    let one = population(&[vec![mark("ENTRY", entry), event(7.0)]], 24.0);
    let declared = declare_entry_law(&plan, &one, Some(EntryLaw::OriginPopulation))
        .unwrap()
        .unwrap()
        .scored;
    let error = simulate_population_stochastic(
        &plan,
        &declared,
        &SimulationConfig::default(),
        &RuntimePolicy::default(),
        "h",
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("too rare to simulate"), "{error}");
}

#[test]
fn no_document_may_declare_an_entry_law() {
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "__entry_law::from_entry", "value": {"type": "marker"},
            "missingness": {"policy": "forbidden"}}],
        "records": []
    }))
    .unwrap();
    let error = mantra_engine::unit_boundary::validate_events_against_plan(
        &plan(total(), json!({})),
        &document,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("a name MANTRA keeps"), "{error}");
}

#[test]
fn a_terminal_event_ends_the_follow_up_of_the_other_endpoints() {
    let mut document = package(
        total(),
        json!({"kind": "time_to_event", "end_of_follow_up": "FU"}),
    );
    let model = &mut document["scientific_model"];
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "SD", "value": 1.0,
        "unit": {"symbol": "mg"}, "domain": "nonnegative", "role": "residual"}));
    model["endpoints"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "AMT", "component": "PK",
        "prediction": {"compartment": {"id": "A"}},
        "likelihood": {"kind": "additive_normal", "sigma_add": "SD"}}));
    let plan = compile(&document).unwrap();
    let amount =
        |time: f64| json!({"time": time, "kind": "observation", "value": 1.0, "endpoint": "AMT"});
    let data = population(
        &vec![vec![amount(1.0), amount(6.0), amount(20.0), event(5.0)]; 40],
        24.0,
    );
    let config = SimulationConfig {
        seed: 401,
        follow_up_ends_at: Some(mantra_types::SemanticId("EVENT".into())),
        ..SimulationConfig::default()
    };
    let report =
        simulate_population_stochastic(&plan, &data, &config, &RuntimePolicy::default(), "h")
            .unwrap();
    assert_eq!(report.records.len(), 160, "no record leaves the count");
    let mut excluded = 0;
    for subject in &data.subjects {
        let of = |endpoint: &str| {
            let endpoint = endpoint.to_string();
            report.records.iter().filter(move |r| {
                r.subject == subject.subject && r.endpoint.as_ref().unwrap().0 == endpoint
            })
        };
        let event = of("EVENT").next().unwrap();
        let end = match event.record_state {
            PredictionRecordState::Observed => event.time,
            _ => f64::INFINITY,
        };
        for record in of("AMT") {
            let after = record.time > end;
            assert_eq!(
                record.record_state == PredictionRecordState::Excluded,
                after
            );
            excluded += usize::from(after);
        }
    }
    assert!(excluded > 20, "{excluded}");
}

/// A hazard that reads only whether an anchor has passed, never the time since it: `H0` before the
/// marker and `2 H0` after. Until issue #401 the solve was never given that flag and failed.
#[test]
fn dynamics_may_read_only_whether_an_anchor_has_passed() {
    let passed = json!({"op": "has_time_anchor", "clock": {"op": "time_since",
        "anchor": {"kind": "marker", "series": "VISIT"}, "select": "first", "side": "after",
        "unit": {"symbol": "h"}}});
    let hazard = json!({"op": "multiply", "args": [fixed("H0"),
        {"op": "add", "args": [{"op": "constant", "value": 1.0}, passed]}]});
    let plan = plan(hazard, json!({}));
    let data = population(&[vec![mark("VISIT", 6.0), censored(24.0)]], 24.0);
    near(
        nll(&plan, &data, 0.0).unwrap(),
        H0 * (6.0 + 2.0 * 18.0),
        1e-8,
    );
}
