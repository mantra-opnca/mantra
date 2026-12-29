//! Issue #401: a simulated replicate of each event process is rebuilt as records the likelihood
//! scores: a recurrent endpoint's as many as were drawn, a cause as its code, an assessed event as
//! its bounds. The hazard is constant, `h_i = H0 exp(ETA_H)`, so each subject's conditional score
//! has a closed form in its rebuilt records alone.
use mantra_data::{
    compile_event_document, CanonicalEventDocument, EventKind, RecordValue, SegmentedPopulation,
};
use mantra_engine::simulate::{simulate_population_stochastic, SimulatedRecord, SimulationConfig};
use mantra_information::{construct_replicate_population, monte_carlo_score_information};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_types::{math, CensoringDirection};
use serde_json::{json, Value};

const H0: f64 = 0.1;
const END: f64 = 24.0;

fn plan(mut likelihood: Value) -> ExecutableModelPlan {
    likelihood["kind"] = json!("time_to_event");
    likelihood["end_of_follow_up"] = json!("FU");
    let individual = json!({"op": "individual", "id": "H_i"});
    let half = json!({"op": "multiply", "args": [{"op": "constant", "value": 0.5}, individual]});
    let causes = likelihood.get("causes").is_some();
    let total = if causes {
        json!({"op": "add", "args": [half, half]})
    } else {
        individual
    };
    let mut outputs = vec![json!({"id": "HAZ", "expression": total})];
    if causes {
        outputs.push(json!({"id": "ONE", "expression": half}));
        outputs.push(json!({"id": "TWO", "expression": half}));
    }
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "event-process-replicates",
            "parameters": [{"id": "H0", "value": H0, "unit": {"symbol": "1/h"},
                "domain": "positive", "role": "structural"}],
            "random_effects": [{"id": "IIV", "effects": ["ETA_H"], "covariance": [[0.2]]}],
            "individual_parameters": [{"id": "H_i", "unit": {"symbol": "1/h"},
                "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "H0"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_H"}}]}}],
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

/// 40 subjects assessed at 4, 8 and 16 h, each with the given event records.
fn template(records: &[Value], causes: bool) -> SegmentedPopulation {
    let mut all = Vec::new();
    for subject in 0..40 {
        let mut rows =
            vec![json!({"time": 0.0, "kind": "covariate_value", "covariate": "FU", "value": END})];
        for time in [4.0, 8.0, 16.0] {
            rows.push(json!({"time": time, "order": 1, "kind": "series_event", "series": "VISIT"}));
        }
        rows.extend(records.iter().cloned());
        for mut row in rows {
            row["subject"] = json!(format!("s{subject}"));
            row["source_row"] = json!(all.len());
            if row.get("order").is_none() {
                row["order"] = Value::Null;
            }
            all.push(row);
        }
    }
    let values = if causes {
        json!([{"id": "CAUSE", "value": {"type": "numeric", "unit": "1"},
            "missingness": {"policy": "forbidden"}}])
    } else {
        json!([])
    };
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "FU", "value": {"type": "numeric", "unit": "h"},
            "missingness": {"policy": "forbidden"}}],
        "series": [{"id": "VISIT", "value": {"type": "marker"},
            "missingness": {"policy": "forbidden"}}],
        "record_values": values,
        "records": all
    }))
    .unwrap();
    compile_event_document(&document).unwrap()
}

fn event(time: f64, order: i64) -> Value {
    json!({"time": time, "order": order, "kind": "observation", "value": time, "endpoint": "EVENT"})
}

fn simulated(plan: &ExecutableModelPlan, data: &SegmentedPopulation) -> Vec<SimulatedRecord> {
    simulate_population_stochastic(
        plan,
        data,
        &SimulationConfig::default(),
        &RuntimePolicy::default(),
        "h",
    )
    .unwrap()
    .records
}

/// Each subject's closed-form score at its drawn effect, summed, from the rebuilt records.
fn check(plan: &ExecutableModelPlan, data: &SegmentedPopulation, causes: bool) -> usize {
    let records = simulated(plan, data);
    let rebuilt = construct_replicate_population(plan, data, &records).unwrap();
    assert_eq!(
        rebuilt.total_records,
        rebuilt
            .subjects
            .iter()
            .map(|s| s.events.len())
            .sum::<usize>()
    );
    let mut events = 0;
    for subject in &rebuilt.subjects {
        let eta = records
            .iter()
            .find(|r| r.subject == subject.subject)
            .unwrap()
            .eta
            .clone();
        let hazard = H0 * math::exp(eta[0]);
        let mut expected = 0.0;
        for record in &subject.events {
            match record.event {
                EventKind::Observation { value } => {
                    assert_eq!(value, record.time);
                    events += 1;
                    // A cause has half the hazard, and a recurrent subject's exposure is its
                    // closing record's.
                    expected -= math::ln(if causes { 0.5 * hazard } else { hazard });
                    if plan.endpoints[0]
                        .time_to_event
                        .as_ref()
                        .unwrap()
                        .is_recurrent()
                    {
                        continue;
                    }
                    if causes {
                        assert!(matches!(
                            record.record_values.get("CAUSE").and_then(RecordValue::number),
                            Some(code) if code == 1.0 || code == 2.0
                        ));
                    }
                    expected += hazard * record.time;
                }
                EventKind::CensoredObservation {
                    direction,
                    lloq,
                    uloq,
                } => {
                    assert!(record.record_values.is_empty(), "a censoring has no cause");
                    let survived = |lower: f64, upper: f64| {
                        events += 1;
                        hazard * lower - math::ln(-math::exp_m1(-hazard * (upper - lower)))
                    };
                    let mut survived = survived;
                    expected += match direction {
                        CensoringDirection::Right => hazard * record.time,
                        CensoringDirection::Left => survived(0.0, lloq.unwrap()),
                        CensoringDirection::Interval => survived(lloq.unwrap(), uloq.unwrap()),
                    };
                }
                _ => {}
            }
        }
        let mut solver = GenericOdeSolverPolicy::default();
        solver.tolerances.rtol = 1e-10;
        solver.tolerances.atol = 1e-12;
        let scored = mantra_engine::simulate_subject(plan, subject, &eta, solver)
            .and_then(|p| mantra_engine::observation_nll_for_plan(&p, plan))
            .unwrap();
        assert!((scored - expected).abs() < 1e-6, "{scored} vs {expected}");
    }
    // The fitters' metric simulates, rebuilds and scores.
    let information = monte_carlo_score_information(plan, data, &RuntimePolicy::default(), 8, 401);
    assert!(information.is_ok(), "{:?}", information.err());
    events
}

#[test]
fn a_recurrent_replicate_has_the_records_it_drew() {
    // Three template events or one: the design says only who is followed.
    let short = template(
        &[
            json!({"time": END, "order": 2, "kind": "censored_observation", "direction": "right",
            "uloq": END, "endpoint": "EVENT"}),
        ],
        false,
    );
    let process = json!({"process": {"kind": "recurrent", "clock": "total"}});
    let events = check(&plan(process), &short, false);
    // 40 subjects at 0.1 / h for 24 h: about 100 events.
    assert!((60..180).contains(&events), "{events}");
}

#[test]
fn a_cause_is_rebuilt_as_its_code() {
    let mut record = event(5.0, 2);
    record["record_values"] = json!({"CAUSE": 1});
    let causes = json!({"causes": {"record_value": "CAUSE", "causes": [
        {"id": "one", "code": 1, "hazard": "ONE"}, {"id": "two", "code": 2, "hazard": "TWO"}]}});
    assert!(check(&plan(causes), &template(&[record], true), true) > 20);
}

#[test]
fn an_assessed_event_is_rebuilt_as_its_bounds() {
    let data = template(&[event(5.0, 2)], false);
    assert!(check(&plan(json!({"assessments": "VISIT"})), &data, false) > 20);
}
