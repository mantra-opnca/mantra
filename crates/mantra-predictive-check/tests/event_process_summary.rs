//! Issue #401: the event-process check. Every estimate is worked by hand beside the wrong one it
//! must not be: a risk set that ignores entry, a cause's incidence as one minus its own
//! Kaplan-Meier curve, a count of first events alone, an imputed assessment time.

use mantra_data::{compile_event_document, CanonicalEventDocument, SegmentedPopulation};
use mantra_engine::simulate::{simulate_population_stochastic, SimulationConfig};
use mantra_engine::time_to_event::{declare_entry_law, EntryLaw, EventHistory};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy, SemanticId};
use mantra_predictive_check::event_process::{
    estimate, summarize, turnbull, ComparedSubject, EventCurve, EventProcessVpcRequest,
    EventQuantity, EVENT_PROCESS_VPC_REQUEST_SCHEMA,
};
use mantra_predictive_check::vpc::FailurePolicy;
use mantra_predictive_check::{event_process_vpc, VpcSources};
use mantra_types::quantile::QuantileType;
use serde_json::{json, Value};

fn seen(entry: f64, last: f64, events: &[f64]) -> EventHistory {
    EventHistory {
        at_risk: vec![(entry, last)],
        events: events.iter().map(|t| (*t, None)).collect(),
        assessed: None,
        last,
    }
}

fn of_cause(last: f64, cause: Option<&str>) -> EventHistory {
    EventHistory {
        events: cause
            .map(|c| (last, Some(SemanticId(c.into()))))
            .into_iter()
            .collect(),
        ..seen(0.0, last, &[])
    }
}

fn request(times: Vec<f64>) -> EventProcessVpcRequest {
    EventProcessVpcRequest {
        schema_version: EVENT_PROCESS_VPC_REQUEST_SCHEMA.into(),
        endpoint: None,
        times,
        quantile_type: QuantileType::Type7,
        interval: 0.9,
        stratify: None,
        select: None,
        design_assumptions: "the observed entries and ends of follow-up".into(),
        failure_policy: FailurePolicy::KeepInDenominator,
    }
}

fn value(curve: &EventCurve, t: f64) -> f64 {
    let (lower, upper) = curve.at(t).unwrap();
    assert_eq!(lower, upper);
    lower
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} vs {b}");
}

/// Two of three subjects are at risk at 3 and two at 5: `1/2`, then `1/4`. Counting the third
/// before its entry at 4 would give `2/3` at 3.
#[test]
fn a_late_entrant_is_not_at_risk_before_it_entered() {
    let histories = [
        seen(0.0, 3.0, &[3.0]),
        seen(2.0, 5.0, &[5.0]),
        seen(4.0, 6.0, &[]),
    ];
    let curves = estimate(
        EventQuantity::EventFree,
        &[],
        &histories.iter().collect::<Vec<_>>(),
    )
    .unwrap();
    close(value(&curves[0], 2.9), 1.0);
    close(value(&curves[0], 3.0), 0.5);
    close(value(&curves[0], 6.0), 0.25);
    assert_eq!(curves[0].at(6.1), None);
}

/// Out of observation between 2 and 4, the second subject is not at risk at 3.
#[test]
fn a_subject_in_a_gap_is_not_at_risk() {
    let mut gapped = seen(0.0, 6.0, &[]);
    gapped.at_risk = vec![(0.0, 2.0), (4.0, 6.0)];
    let first = seen(0.0, 3.0, &[3.0]);
    let third = seen(0.0, 6.0, &[]);
    let curves = estimate(EventQuantity::EventFree, &[], &[&first, &gapped, &third]).unwrap();
    close(value(&curves[0], 3.0), 0.5);
}

/// `F_a = 1/4 + (1/2)(1/2) = 1/2`, not the `5/8` of one minus cause a's own curve.
#[test]
fn a_causes_incidence_lets_the_other_cause_compete() {
    let histories = [
        of_cause(1.0, Some("a")),
        of_cause(2.0, Some("b")),
        of_cause(3.0, Some("a")),
        of_cause(4.0, None),
    ];
    let refs: Vec<_> = histories.iter().collect();
    let causes = ["a".to_string(), "b".to_string()];
    let curves = estimate(EventQuantity::CumulativeIncidence, &causes, &refs).unwrap();
    close(value(&curves[0], 4.0), 0.5);
    close(value(&curves[1], 4.0), 0.25);
    let unnamed = seen(0.0, 1.0, &[1.0]);
    let error = estimate(EventQuantity::CumulativeIncidence, &causes, &[&unnamed]).unwrap_err();
    assert!(error.contains("names no cause"), "{error}");
}

/// Two events of one subject count twice, and after the other leaves the risk set is one:
/// `1/2 + 1/2 + 1`. First events alone would end at 1.
#[test]
fn a_recurrent_event_is_counted_each_time() {
    let first = seen(0.0, 4.0, &[1.0, 3.0]);
    let second = seen(0.0, 2.5, &[2.0]);
    let curves = estimate(EventQuantity::MeanCumulativeCount, &[], &[&first, &second]).unwrap();
    close(value(&curves[0], 1.5), 0.5);
    close(value(&curves[0], 2.0), 1.0);
    close(value(&curves[0], 4.0), 2.0);
}

#[test]
fn turnbull_masses_sit_on_the_innermost_intervals() {
    // The first two sets share only `(1, 2]`; the third is unbounded.
    let intervals = turnbull(&[(0.0, 2.0), (1.0, 3.0), (3.0, f64::INFINITY)]).unwrap();
    assert_eq!(intervals.len(), 2);
    assert_eq!((intervals[0].after, intervals[0].by), (1.0, Some(2.0)));
    assert_eq!((intervals[1].after, intervals[1].by), (3.0, None));
    assert!((intervals[0].mass - 2.0 / 3.0).abs() < 1e-6);
    let curve = EventCurve::Turnbull(intervals);
    assert_eq!(curve.at(1.0), Some((1.0, 1.0)));
    let (lower, upper) = curve.at(1.5).unwrap();
    assert!((lower - 1.0 / 3.0).abs() < 1e-6 && upper == 1.0);
    let (lower, upper) = curve.at(2.5).unwrap();
    assert!((lower - 1.0 / 3.0).abs() < 1e-6 && (upper - lower).abs() < 1e-12);

    // `p^2 (1 - p)` is largest at `2/3`; the uninformative second set moves nothing.
    let intervals = turnbull(&[(0.0, 1.0), (0.0, 2.0), (1.0, 2.0), (0.0, 1.0)]).unwrap();
    assert!((intervals[0].mass - 2.0 / 3.0).abs() < 1e-3);
    assert!(turnbull(&[(2.0, 2.0)]).unwrap_err().contains("empty"));
}

#[test]
fn a_failed_subject_is_counted_and_may_refuse_the_check() {
    let subject = |simulated| ComparedSubject {
        stratum: "all".into(),
        observed: seen(0.0, 3.0, &[3.0]),
        simulated,
    };
    let subjects = [
        subject(vec![Some(seen(0.0, 2.0, &[2.0])), None]),
        subject(vec![
            Some(seen(0.0, 4.0, &[])),
            Some(seen(0.0, 1.0, &[1.0])),
        ]),
    ];
    let mut request = request(vec![1.0, 2.0]);
    let run = |request: &EventProcessVpcRequest| {
        summarize(
            request,
            "EVENT",
            EventQuantity::EventFree,
            &[],
            &subjects,
            2,
        )
    };
    let summary = run(&request).unwrap();
    assert_eq!(summary.strata[0].simulated_absent, 1);
    assert!(summary.notes[0].contains("1 subject simulations absent"));
    // Replicate values at 1: `1` and `0`; the second replicate's curve is settled at zero.
    let point = &summary.strata[0].curves[0].points[0];
    close(point.median.unwrap(), 0.5);
    assert_eq!(point.defined_replicates, 2);
    request.failure_policy = FailurePolicy::Refuse;
    assert!(run(&request).unwrap_err().contains("refuses the check"));
}

#[test]
fn an_invalid_request_names_each_problem() {
    let mut bad = request(vec![2.0, 1.0]);
    bad.schema_version = "other".into();
    bad.interval = 1.0;
    bad.design_assumptions = " ".into();
    let problems = bad.problems().join("; ");
    for field in ["schema_version", "times", "interval", "design_assumptions"] {
        assert!(problems.contains(field), "{problems}");
    }
}

fn plan(fields: Value) -> ExecutableModelPlan {
    let mut likelihood = fields;
    likelihood["kind"] = json!("time_to_event");
    likelihood["end_of_follow_up"] = json!("FU");
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "late-entry",
            "parameters": [{"id": "H0", "value": 0.1, "unit": {"symbol": "1/h"},
                "domain": "positive", "role": "structural"}],
            "random_effects": [{"id": "IIV", "effects": ["ETA_H"], "covariance": [[0.1]]}],
            "individual_parameters": [{"id": "H_i", "unit": {"symbol": "1/h"},
                "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "H0"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_H"}}]}}],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A"],
                "derivatives": [{"op": "negate", "arg": {"op": "state", "id": "A"}}],
                "dosing": {"mode": "direct", "dose_compartment": "A"}}],
            "interface": {"outputs": [
                {"id": "HAZ", "expression": {"op": "individual", "id": "H_i"}}]},
            "endpoints": [{"id": "EVENT", "component": "PK",
                "prediction": {"output": {"id": "HAZ"}}, "likelihood": likelihood}]
        }
    });
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// Subjects entering at 0, 2, 4, ... with their events at 5, 6, 7, ...
fn entrants() -> SegmentedPopulation {
    let mut events = Vec::new();
    for i in 0..4 {
        let rows = [
            json!({"time": 0.0, "kind": "covariate_value", "covariate": "FU", "value": 20.0}),
            json!({"time": 2.0 * f64::from(i), "kind": "series_event", "series": "ENTRY"}),
            json!({"time": 5.0 + f64::from(i), "kind": "observation",
                "value": 5.0 + f64::from(i)}),
        ];
        for mut row in rows {
            row["subject"] = json!(format!("s{i}"));
            row["source_row"] = json!(events.len());
            row["order"] = if row["kind"] == "covariate_value" {
                Value::Null
            } else {
                json!(1)
            };
            events.push(row);
        }
    }
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "FU", "value": {"type": "numeric", "unit": "h"},
            "missingness": {"policy": "forbidden"}}],
        "series": [{"id": "ENTRY", "value": {"type": "marker"},
            "missingness": {"policy": "forbidden"}}],
        "records": events
    }))
    .unwrap();
    compile_event_document(&document).unwrap()
}

/// The declared history reaches the check from the plan, the events and the simulation alone, and
/// one event time per subject is refused for it.
#[test]
fn a_delayed_entry_is_checked_from_its_simulation() {
    let plan = plan(json!({"entry": "ENTRY"}));
    let population = declare_entry_law(&plan, &entrants(), Some(EntryLaw::EntrantPopulation))
        .unwrap()
        .map_or_else(entrants, |law| law.scored);
    let policy = RuntimePolicy::default();
    let config = SimulationConfig {
        seed: 4,
        replicates: 40,
        ..Default::default()
    };
    let simulation =
        simulate_population_stochastic(&plan, &population, &config, &policy, "hash").unwrap();
    let sources = || VpcSources {
        plan: &plan,
        model_hash: "hash",
        population: &population,
        time_unit: Some("h".into()),
        simulation: &simulation,
        reference: None,
        frem: None,
    };
    let summary = event_process_vpc(sources(), &request(vec![1.0, 5.0, 8.0])).unwrap();
    assert_eq!(summary.estimator, "kaplan_meier");
    assert_eq!(
        summary
            .simulated_under
            .as_ref()
            .and_then(|s| s.entry_law)
            .map(EntryLaw::name),
        Some("entrant_population")
    );
    let points = &summary.strata[0].curves[0].points;
    // At 1 one subject has entered; at 5 those of 0, 2 and 4 have, not the one of 6.
    assert_eq!((points[0].at_risk, points[1].at_risk), (1, 3));
    close(points[1].observed.unwrap(), 2.0 / 3.0);
    assert!(points[1].defined_replicates == 40);

    let survival = serde_json::from_value(json!({
        "schema_version": "mantra.survival-vpc-request/v1alpha1", "times": [1.0],
        "quantile_type": "type7", "interval": 0.9, "design_assumptions": "none",
        "failure_policy": "keep_in_denominator"
    }))
    .unwrap();
    let error = mantra_predictive_check::survival_vpc(sources(), &survival).unwrap_err();
    assert!(
        error.contains("mantra.event-process-vpc-request/v1alpha1"),
        "{error}"
    );
}

/// An event record's time is its outcome: a selection that reads record times or doses would
/// choose subjects by what the check compares.
#[test]
fn a_selection_by_record_time_is_refused_for_an_event_process() {
    let mut by_time = request(vec![1.0, 2.0]);
    by_time.select = Some(
        serde_json::from_value(json!({"time": {"on": {"kind": "time"}, "from": 1.0}})).unwrap(),
    );
    let problems = by_time.problems().join("; ");
    assert!(
        problems.contains("selects subjects by baseline covariates only"),
        "{problems}"
    );
    // The selection's own problems are named beside it.
    let mut empty_window = request(vec![1.0, 2.0]);
    empty_window.select =
        Some(serde_json::from_value(json!({"time": {"on": {"kind": "time"}}})).unwrap());
    let problems = empty_window.problems().join("; ");
    assert!(
        problems.contains("select.time: declare `from`, `to` or both"),
        "{problems}"
    );
    assert!(request(vec![1.0, 2.0]).problems().is_empty());
}

/// Each process has its own quantity, and Turnbull's estimate is for subjects at risk from the
/// start: an assessed event with a delayed entry or a gap has none here.
#[test]
fn an_endpoints_quantity_follows_its_declared_process() {
    let quantity = |fields: Value| {
        let plan = plan(fields);
        EventQuantity::of(plan.endpoints[0].time_to_event.as_ref().unwrap())
    };
    assert_eq!(quantity(json!({})), Ok(EventQuantity::EventFree));
    assert_eq!(
        quantity(json!({"entry": "ENTRY"})),
        Ok(EventQuantity::EventFree)
    );
    assert_eq!(
        quantity(json!({"process": {"kind": "recurrent", "clock": "total"}})),
        Ok(EventQuantity::MeanCumulativeCount)
    );
    assert_eq!(
        quantity(json!({"assessments": "VISIT"})),
        Ok(EventQuantity::EventFreeByAssessment)
    );
    for refused in [
        json!({"assessments": "VISIT", "entry": "ENTRY"}),
        json!({"assessments": "VISIT", "risk_gaps": {"suspend": "OUT", "resume": "BACK"}}),
    ] {
        let error = quantity(refused).unwrap_err();
        assert!(error.contains("has no estimator here"), "{error}");
    }
}
