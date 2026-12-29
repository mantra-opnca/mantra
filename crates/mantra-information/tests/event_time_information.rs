//! Issue #57: the expected information of an event time given the random effects, against the
//! closed forms of each process and, where the hazard moves with time, an independent quadrature
//! in the test.
use mantra_data::{compile_event_document, CanonicalEventDocument, SegmentedPopulation};
use mantra_engine::time_to_event::{declare_entry_law, EntryLaw};
use mantra_information::event_time_information::subject_event_time_information;
use mantra_information::{information_decomposition, InformationKind};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math::{exp, exp_m1};
use serde_json::{json, Value};

const L: f64 = 0.05;
const K: f64 = 0.3;
const END: f64 = 24.0;
const KIND: InformationKind = InformationKind::EventTimeExpectedInformationAtEtaZero;

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

fn times(args: Vec<Value>) -> Value {
    json!({"op": "multiply", "args": args})
}

/// `L exp(ETA)`, the rate of every hazard here.
fn rate() -> Value {
    json!({"op": "individual", "id": "L_i"})
}

/// `rate (1 + K clock)`.
fn rising(clock: Value) -> Value {
    times(vec![
        rate(),
        json!({"op": "add", "args": [{"op": "constant", "value": 1.0},
            times(vec![fixed("K"), clock])]}),
    ])
}

fn event_time() -> Value {
    json!({"op": "time", "unit": {"symbol": "h"}})
}

/// `K` is a slope in `1/h` of a rising hazard, or a ratio of two hazards.
fn plan(k_unit: &str, outputs: Vec<(&str, Value)>, mut likelihood: Value) -> ExecutableModelPlan {
    likelihood["kind"] = json!("time_to_event");
    likelihood["end_of_follow_up"] = json!("FU");
    let outputs: Vec<Value> = outputs
        .into_iter()
        .map(|(id, expression)| json!({"id": id, "expression": expression}))
        .collect();
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "event-time-information",
            "parameters": [
                {"id": "L", "value": L, "unit": {"symbol": "1/h"}, "domain": "positive",
                    "role": "structural"},
                {"id": "K", "value": K, "unit": {"symbol": k_unit}, "domain": "positive",
                    "role": "structural"}],
            "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[0.2]]}],
            "individual_parameters": [{"id": "L_i", "unit": {"symbol": "1/h"},
                "expression": times(vec![fixed("L"),
                    json!({"op": "exp", "arg": {"op": "random_effect", "id": "ETA"}})])}],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A"],
                "derivatives": [{"op": "negate", "arg": {"op": "state", "id": "A"}}],
                "dosing": {"mode": "direct", "dose_compartment": "A"}}],
            "interface": {"outputs": outputs},
            "endpoints": [{"id": "EVENT", "component": "PK",
                "prediction": {"output": {"id": "HAZ"}}, "likelihood": likelihood}]
        }
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn rising_plan(likelihood: Value) -> ExecutableModelPlan {
    plan("1/h", vec![("HAZ", rising(event_time()))], likelihood)
}

fn population(marks: &[(&str, f64)], records: Vec<Value>) -> SegmentedPopulation {
    let mut rows = vec![
        json!({"time": 0.0, "kind": "covariate_value", "covariate": "FU",
        "value": END}),
    ];
    rows.extend(marks.iter().map(
        |(series, time)| json!({"time": time, "order": 1, "kind": "series_event", "series": series}),
    ));
    rows.extend(records);
    for (index, row) in rows.iter_mut().enumerate() {
        row["subject"] = json!("one");
        row["source_row"] = json!(index);
        if row.get("order").is_none() {
            row["order"] = Value::Null;
        }
    }
    let time = |row: &Value| row["time"].as_f64().unwrap();
    rows.sort_by(|a, b| time(a).total_cmp(&time(b)));
    let causes = if rows.iter().any(|row| row.get("record_values").is_some()) {
        json!([{"id": "CAUSE", "value": {"type": "numeric", "unit": "1"},
            "missingness": {"policy": "explicit_states", "states": ["event_free"]}}])
    } else {
        json!([])
    };
    let series: Vec<Value> = ["VISIT", "ENTRY", "OUT", "BACK"]
        .iter()
        .map(|id| {
            json!({"id": id, "value": {"type": "marker"},
                "missingness": {"policy": "forbidden"}})
        })
        .collect();
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "FU", "value": {"type": "numeric", "unit": "h"},
            "missingness": {"policy": "forbidden"}}],
        "series": series,
        "record_values": causes,
        "records": rows
    }))
    .unwrap();
    compile_event_document(&document).unwrap()
}

fn censored(time: f64) -> Value {
    json!({"time": time, "order": 2, "kind": "censored_observation", "direction": "right",
        "uloq": time, "endpoint": "EVENT"})
}

fn event(time: f64) -> Value {
    json!({"time": time, "order": 2, "kind": "observation", "value": time, "endpoint": "EVENT"})
}

/// The information about `[ln L, ln K, ETA]` at `eta`.
fn joint(plan: &ExecutableModelPlan, data: &SegmentedPopulation, eta: f64) -> Vec<Vec<f64>> {
    let subject = &data.subjects[0];
    let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject).unwrap();
    subject_event_time_information(
        bound.as_ref().unwrap_or(plan),
        subject,
        0,
        &[eta],
        &RuntimePolicy::default(),
    )
    .unwrap()
    .unwrap()
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-6 * expected.abs().max(1e-3),
        "{actual} vs {expected}"
    );
}

/// `int S^survives h (d ln h)(d ln h)' dt` of `rate (1 + K t)` over `spans`, about `[ln L, ln K]`,
/// by a midpoint rule on closed forms.
fn rising_oracle(rate: f64, spans: &[(f64, f64)], survives: bool) -> [f64; 3] {
    const N: usize = 100_000;
    let whole = |t: f64| rate * (t + 0.5 * K * t * t);
    let mut total = [0.0; 3];
    let mut reached = 0.0;
    for &(start, end) in spans {
        let step = (end - start) / N as f64;
        for i in 0..N {
            let t = start + (i as f64 + 0.5) * step;
            let survival = if survives {
                exp(-(reached + whole(t) - whole(start)))
            } else {
                1.0
            };
            let weight = step * rate * (1.0 + K * t) * survival;
            let score = K * t / (1.0 + K * t);
            total[0] += weight;
            total[1] += weight * score;
            total[2] += weight * score * score;
        }
        reached += whole(end) - whole(start);
    }
    total
}

fn check_rising(actual: &[Vec<f64>], expected: [f64; 3]) {
    close(actual[0][0], expected[0]);
    close(actual[0][1], expected[1]);
    close(actual[1][0], expected[1]);
    close(actual[1][1], expected[2]);
    // The random effect moves the rate as its logarithm does.
    close(actual[2][2], expected[0]);
    close(actual[0][2], expected[0]);
    close(actual[1][2], expected[1]);
}

/// The check issue #57 is closed on: `1 - S(c)`, one unit for each event expected.
#[test]
fn an_exponential_event_informs_its_log_rate_by_the_chance_it_is_seen() {
    let plan = plan("1", vec![("HAZ", rate())], json!({}));
    let mut seen = Vec::new();
    // What the record shows does not enter: its own time only ends a censored subject's follow-up.
    for (record, end) in [(event(3.0), END), (event(20.0), END), (censored(9.0), 9.0)] {
        let data = population(&[], vec![record]);
        let report =
            information_decomposition(KIND, &plan, &data, &RuntimePolicy::default(), 1e-6).unwrap();
        close(report.information.values[0][0], -exp_m1(-L * end));
        assert_eq!(report.information.values[1][1], 0.0);
        assert_eq!(report.records.iter().filter(|r| r.included).count(), 1);
        assert_eq!(report.records.len(), data.total_records);
        seen.push(report.information.values);
        close(joint(&plan, &data, 0.7)[2][2], -exp_m1(-L * exp(0.7) * end));
    }
    assert_eq!(seen[0], seen[1]);
}

#[test]
fn a_hazard_that_moves_with_time_informs_as_the_integral_over_its_event() {
    let data = population(&[], vec![censored(END)]);
    check_rising(
        &joint(&rising_plan(json!({})), &data, 0.3),
        rising_oracle(L * exp(0.3), &[(0.0, END)], true),
    );
}

#[test]
fn only_time_at_risk_informs() {
    let gaps = rising_plan(json!({"risk_gaps": {"suspend": "OUT", "resume": "BACK"}}));
    let data = population(&[("OUT", 3.0), ("BACK", 5.0)], vec![censored(END)]);
    check_rising(
        &joint(&gaps, &data, 0.0),
        rising_oracle(L, &[(0.0, 3.0), (5.0, END)], true),
    );

    let entry = rising_plan(json!({"entry": "ENTRY"}));
    let data = population(&[("ENTRY", 2.0)], vec![event(4.0)]);
    let declared = |law| {
        declare_entry_law(&entry, &data, Some(law))
            .unwrap()
            .unwrap()
            .scored
    };
    check_rising(
        &joint(&entry, &declared(EntryLaw::EntrantPopulation), 0.0),
        rising_oracle(L, &[(2.0, END)], true),
    );
    // No law is assumed for a delayed entry, and the origin population's subjects are selected.
    let policy = RuntimePolicy::default();
    let refusal = |data: &SegmentedPopulation| {
        information_decomposition(KIND, &entry, data, &policy, 1e-6)
            .unwrap_err()
            .to_string()
    };
    let error = refusal(&data);
    assert!(error.contains("declares no entry law"), "{error}");
}

#[test]
fn repeated_events_inform_for_the_whole_of_follow_up() {
    let total = rising_plan(json!({"process": {"kind": "recurrent", "clock": "total"}}));
    let data = population(&[], vec![event(1.0), event(4.0), censored(END)]);
    let expected = rising_oracle(L, &[(0.0, END)], false);
    check_rising(&joint(&total, &data, 0.0), expected);
    // One matrix for the process, however many records it left.
    let report =
        information_decomposition(KIND, &total, &data, &RuntimePolicy::default(), 1e-6).unwrap();
    close(report.information.values[0][0], expected[0]);

    let since = json!({"op": "time_since", "anchor": {"kind": "event", "endpoint": "EVENT"},
        "select": "last", "side": "before", "unit": {"symbol": "h"}});
    let gap = plan(
        "1/h",
        vec![("HAZ", rising(since))],
        json!({"process": {"kind": "recurrent", "clock": "gap"}}),
    );
    let error = information_decomposition(KIND, &gap, &data, &RuntimePolicy::default(), 1e-6)
        .unwrap_err()
        .to_string();
    assert!(error.contains("over histories"), "{error}");
}

/// Two causes with hazards `L` and `L K`: `ln K` is informed by the second cause's events alone,
/// where the total hazard alone would say less of it.
#[test]
fn competing_causes_inform_each_by_its_own_events() {
    let second = || times(vec![rate(), fixed("K")]);
    let causes = plan(
        "1",
        vec![
            ("HAZ", json!({"op": "add", "args": [rate(), second()]})),
            ("ONE", rate()),
            ("TWO", second()),
        ],
        json!({"causes": {"record_value": "CAUSE", "causes": [
            {"id": "FIRST", "code": 1, "hazard": "ONE"},
            {"id": "SECOND", "code": 2, "hazard": "TWO"}]}}),
    );
    let mut record = censored(END);
    record["record_values"] = json!({"CAUSE": {"missing": "event_free"}});
    let information = joint(&causes, &population(&[], vec![record]), 0.0);
    let seen = -exp_m1(-L * (1.0 + K) * END);
    let by_second = seen * K / (1.0 + K);
    close(information[0][0], seen);
    close(information[1][1], by_second);
    close(information[0][1], by_second);
}

/// A constant hazard assessed at 4, 8 and 16 h: a multinomial over the cells, always less than the
/// exact time tells.
#[test]
fn an_assessed_event_informs_as_the_cell_it_falls_in() {
    let assessed = plan("1", vec![("HAZ", rate())], json!({"assessments": "VISIT"}));
    let visits = [4.0, 8.0, 16.0];
    let marks: Vec<(&str, f64)> = visits.iter().map(|time| ("VISIT", *time)).collect();
    let data = population(&marks, vec![censored(16.0)]);
    let mut expected = 0.0;
    let mut start = 0.0;
    for end in visits {
        let probability = exp(-L * start) - exp(-L * end);
        let gradient = L * (end * exp(-L * end) - start * exp(-L * start));
        expected += gradient * gradient / probability;
        start = end;
    }
    expected += (L * start) * (L * start) * exp(-L * start);
    let actual = joint(&assessed, &data, 0.0)[0][0];
    close(actual, expected);
    assert!(actual < -exp_m1(-L * 16.0));
}

/// A count has no "continuous observation model", and a report that said so named another law.
#[test]
fn a_discrete_endpoint_is_not_described_as_a_continuous_one() {
    let expectation = |model: &[u8], events: &[u8]| {
        let plan = load_model_package(model)
            .unwrap()
            .package
            .compile()
            .unwrap();
        let data =
            compile_event_document(&mantra_data::load_event_document(events).unwrap().document)
                .unwrap();
        let kind = InformationKind::IndividualExpectedFimAtEtaZero;
        let report =
            information_decomposition(kind, &plan, &data, &RuntimePolicy::default(), 1e-6).unwrap();
        assert!(report.records.iter().any(|r| r.included));
        let treatments: Vec<String> = report.records.iter().map(|r| r.treatment.clone()).collect();
        // What conditioning costs is said of these records and of no continuous one.
        assert_eq!(
            report
                .information
                .random_effect_treatment
                .contains("can overstate the marginal information"),
            report.information.expectation.starts_with("declared")
        );
        (report.information.expectation, treatments.join("; "))
    };
    let (count, treatments) = expectation(
        include_bytes!(
            "../../../validation/custom_likelihood/fixtures/one_compartment_poisson.model.json"
        ),
        include_bytes!(
            "../../../validation/custom_likelihood/fixtures/one_compartment_poisson.events.json"
        ),
    );
    assert_eq!(count, "declared observation model at eta=0");
    assert!(!treatments.contains("continuous"), "{treatments}");
    let (concentration, _) = expectation(
        include_bytes!("../../../fixtures/one_compartment_oral.model.json"),
        include_bytes!("../../../fixtures/one_compartment_oral.events.json"),
    );
    assert_eq!(concentration, "continuous observation model at eta=0");
}

#[test]
fn a_model_with_no_event_time_is_sent_to_its_own_kind() {
    let plan = load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let data = compile_event_document(
        &mantra_data::load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap()
        .document,
    )
    .unwrap();
    let error = information_decomposition(KIND, &plan, &data, &RuntimePolicy::default(), 1e-6)
        .unwrap_err()
        .to_string();
    assert!(error.contains("no time_to_event endpoint"), "{error}");
}

/// An event time beside a continuous endpoint: the event informs by its process and the
/// concentration by its own Fisher weight, `(d mu / d ln L)^2 / sigma^2` with `mu = L`; a missing
/// and an excluded record are kept with nothing added. Dropping either endpoint, or weighting the
/// concentration as an event, fails the sum.
#[test]
fn another_endpoints_records_inform_by_their_own_likelihood() {
    const SIGMA: f64 = 0.1;
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "event-time-and-level",
            "parameters": [
                {"id": "L", "value": L, "unit": {"symbol": "1/h"}, "domain": "positive",
                    "role": "structural"},
                {"id": "SIGMA", "value": SIGMA, "unit": {"symbol": "1/h"}, "domain": "positive",
                    "role": "residual"}],
            "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[0.2]]}],
            "individual_parameters": [{"id": "L_i", "unit": {"symbol": "1/h"},
                "expression": times(vec![fixed("L"),
                    json!({"op": "exp", "arg": {"op": "random_effect", "id": "ETA"}})])}],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A"],
                "derivatives": [{"op": "negate", "arg": {"op": "state", "id": "A"}}],
                "dosing": {"mode": "direct", "dose_compartment": "A"}}],
            "interface": {"outputs": [
                {"id": "HAZ", "expression": rate()},
                {"id": "LEVEL", "expression": rate()}]},
            "endpoints": [
                {"id": "EVENT", "component": "PK", "prediction": {"output": {"id": "HAZ"}},
                    "likelihood": {"kind": "time_to_event", "end_of_follow_up": "FU"}},
                {"id": "LEVEL", "component": "PK", "prediction": {"output": {"id": "LEVEL"}},
                    "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
        }
    });
    let plan = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let level = |kind: Value, time: f64| {
        let mut row = kind;
        row["time"] = json!(time);
        row["order"] = json!(2);
        row["endpoint"] = json!("LEVEL");
        row
    };
    let data = population(
        &[],
        vec![
            level(json!({"kind": "observation", "value": 0.06}), 2.0),
            event(3.0),
            level(json!({"kind": "missing_observation"}), 4.0),
            level(
                json!({"kind": "excluded_observation", "value": 9.0, "reason": "hemolysed"}),
                5.0,
            ),
        ],
    );
    let report =
        information_decomposition(KIND, &plan, &data, &RuntimePolicy::default(), 1e-6).unwrap();
    assert_eq!(report.records.len(), data.total_records);
    let record = |time: f64, endpoint: &str| {
        report
            .records
            .iter()
            .find(|r| r.time == time && r.endpoint.as_deref() == Some(endpoint))
            .unwrap_or_else(|| panic!("the record at {time}"))
    };
    let own = (L / SIGMA) * (L / SIGMA);
    let observed = record(2.0, "LEVEL");
    assert!(observed.included);
    assert_eq!(
        observed.treatment,
        "expected information of the record's own likelihood"
    );
    close(observed.values[0][0], own);
    let timed = record(3.0, "EVENT");
    assert!(timed.included);
    assert!(
        timed.treatment.contains("over its at-risk time"),
        "{}",
        timed.treatment
    );
    close(timed.values[0][0], -exp_m1(-L * END));
    for (time, words) in [
        (4.0, "missing observation"),
        (5.0, "excluded by declared source reason"),
    ] {
        let kept = record(time, "LEVEL");
        assert!(!kept.included);
        assert!(kept.treatment.contains(words), "{}", kept.treatment);
        assert!(kept.values.iter().flatten().all(|v| *v == 0.0));
    }
    close(report.information.values[0][0], own - exp_m1(-L * END));
}

/// A hazard `L t` is zero at the start of follow-up and informs nothing there; over follow-up its
/// log rate is informed by the chance the event is seen, `1 - exp(-L c^2 / 2)`. A hazard that goes
/// negative is no hazard, and the subject is named with the time.
#[test]
fn a_hazard_that_starts_at_zero_informs_from_there_and_a_negative_one_is_refused() {
    let from_zero = plan(
        "1",
        vec![("HAZ", times(vec![rate(), event_time()]))],
        json!({}),
    );
    let data = population(&[], vec![event(3.0)]);
    let report =
        information_decomposition(KIND, &from_zero, &data, &RuntimePolicy::default(), 1e-6)
            .unwrap();
    close(
        report.information.values[0][0],
        -exp_m1(-L * END * END / 2.0),
    );

    let falling = json!({"op": "subtract", "left": {"op": "constant", "value": 1.0},
        "right": times(vec![fixed("K"), event_time()])});
    let negative = plan(
        "1/h",
        vec![("HAZ", times(vec![rate(), falling]))],
        json!({}),
    );
    // The hazard turns negative inside follow-up.
    const { assert!(K * END > 1.0) };
    let error = information_decomposition(KIND, &negative, &data, &RuntimePolicy::default(), 1e-6)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("the expected information of its event time meets a hazard of -"),
        "{error}"
    );
}
