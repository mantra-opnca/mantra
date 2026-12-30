//! Issue #322: the decision rules on mixtures written by hand, the quantile's Monte Carlo interval
//! and every refusal a request carries alone. The wrong implementations it separates: a vote of
//! the models' verdicts, one failed metric hidden by an unresolved one, a scenario chosen past an
//! unresolved one, a limit read as inside when the rule excludes it.

use mantra_averaging::combine::{combine, quantile_interval, Component};
use mantra_averaging::decision::{bioequivalence, first_scenario};
use mantra_averaging::report::{DecisionReport, DecisionVerdict, OutputIdentity};
use mantra_averaging::request::DecisionSpec;
use mantra_averaging::ModelAveragingRequest;
use mantra_evidence::mie_be::request::{BoundaryRule, MieBeRequest, MonteCarloResolution};
use serde_json::{json, Value};

/// `n` equally spaced values from `from` to `to`.
fn even(from: f64, to: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| from + (to - from) * i as f64 / (n - 1) as f64)
        .collect()
}

fn outputs(ids: &[&str]) -> Vec<OutputIdentity> {
    ids.iter()
        .map(|id| OutputIdentity {
            id: (*id).into(),
            value: None,
        })
        .collect()
}

fn alone(values: &[f64]) -> Vec<Component<'_>> {
    vec![Component {
        weight: 1.0,
        values,
    }]
}

fn mie_request() -> MieBeRequest {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../validation/mie_bioequivalence/fixtures/typical.mie-request.json"
    );
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// The rule on three primary metrics, one sample of ratios each.
fn ratios(request: &MieBeRequest, samples: [&[f64]; 3]) -> DecisionReport {
    let mixtures: Vec<_> = samples.iter().map(|values| alone(values)).collect();
    bioequivalence(request, &outputs(&["cmax", "auc", "inf"]), &mixtures)
}

#[test]
fn every_primary_metric_must_be_inside_and_one_outside_decides() {
    let request = mie_request();
    let inside = even(0.95, 1.05, 2000);
    let below = even(0.6, 0.9, 2000);
    let above = even(1.1, 1.6, 2000);
    // Ten draws leave a 5% quantile no lower bound.
    let few = even(0.95, 1.05, 10);
    let verdicts = |report: &DecisionReport| -> Vec<DecisionVerdict> {
        report.read.iter().map(|r| r.verdict).collect()
    };
    use DecisionVerdict::{Indeterminate, Met, NotMet};
    let report = ratios(&request, [&inside, &inside, &inside]);
    assert_eq!((report.verdict, verdicts(&report)), (Met, vec![Met; 3]));
    assert!(report.reason.contains("`cmax`: 90% interval 0.95"));
    let report = ratios(&request, [&inside, &few, &inside]);
    assert_eq!(report.verdict, Indeterminate);
    assert_eq!(verdicts(&report), [Met, Indeterminate, Met]);
    for outside in [&below, &above] {
        // Whichever comes first, the failed metric decides.
        for order in [[&few, outside, &inside], [outside, &few, &inside]] {
            let report = ratios(&request, order.map(|v| v.as_slice()));
            assert_eq!(report.verdict, NotMet, "{report:?}");
        }
    }
    // The reading is the end nearer its limit: 0.6 / 0.8 against 1.25 / 0.9.
    let found = combine(&alone(&below), 0.9);
    let report = ratios(&request, [&below, &above, &inside]);
    assert_eq!(report.read[0].value, found.lower);
    assert_eq!(report.read[1].value, combine(&alone(&above), 0.9).upper);

    // A metric that is not primary is read and decides nothing.
    let mut secondary = request.clone();
    secondary.metrics[1].primary = false;
    let report = ratios(&secondary, [&inside, &below, &inside]);
    assert_eq!(report.verdict, Met);
    assert_eq!(verdicts(&report), [Met, NotMet, Met]);
    assert!(!report.reason.contains("`auc`"));
}

#[test]
fn an_interval_that_ends_on_a_limit_follows_the_declared_boundary() {
    let mut request = mie_request();
    let at_limit = vec![request.limits.lower; 50];
    let inside = even(0.95, 1.05, 2000);
    let read =
        |request: &MieBeRequest| ratios(request, [&at_limit, &inside, &inside]).read[0].verdict;
    // The Monte Carlo interval holds the limit.
    assert_eq!(read(&request), DecisionVerdict::Indeterminate);
    request.monte_carlo.resolution = MonteCarloResolution::ReportOnly;
    assert_eq!(read(&request), DecisionVerdict::NotMet);
    request.limits.boundary = BoundaryRule::Inclusive;
    assert_eq!(read(&request), DecisionVerdict::Met);
}

#[test]
fn a_small_weight_outside_the_limits_is_not_a_veto() {
    let request = mie_request();
    let inside = even(0.95, 1.05, 4000);
    let outside = vec![0.5; 4000];
    let decide = |weight: f64| {
        let mixture = vec![
            Component {
                weight: 1.0 - weight,
                values: &inside,
            },
            Component {
                weight,
                values: &outside,
            },
        ];
        let mixtures = vec![mixture.clone(), mixture.clone(), mixture];
        bioequivalence(&request, &outputs(&["a", "b", "c"]), &mixtures).verdict
    };
    // The 5% quantile of the mixture passes 0.5 only once that model holds 5% of the mass.
    assert_eq!(decide(0.04), DecisionVerdict::Met);
    assert_eq!(decide(0.06), DecisionVerdict::NotMet);
}

#[test]
fn a_probability_decides_the_first_scenario_within_its_error() {
    // P(v >= 4.5) is 0.5 in the first scenario and 1 in the second, from ten draws each.
    let half = even(0.0, 9.0, 10);
    let all = even(5.0, 14.0, 10);
    let rule = |minimum: f64, multiplier: f64, direction: &str| -> DecisionReport {
        let spec: DecisionSpec = serde_json::from_value(json!({
            "kind": "first_scenario", "threshold": 4.5, "direction": direction,
            "minimum_probability": minimum, "monte_carlo_multiplier": multiplier
        }))
        .unwrap();
        first_scenario(
            &spec,
            &outputs(&["low", "high"]),
            &[alone(&half), alone(&all)],
        )
    };
    let error = (0.25f64 / 10.0).sqrt();
    let report = rule(0.3, 1.0, "at_least");
    assert_eq!(report.scenario.as_deref(), Some("low"));
    assert_eq!(report.read[0].value, 0.5);
    assert!((report.read[0].monte_carlo_error.unwrap() - error).abs() < 1e-15);
    // 0.2 from the bound is 1.26 errors: at two the first scenario is open, and the second, which
    // is met, is not chosen past it.
    let report = rule(0.3, 2.0, "at_least");
    assert_eq!(report.verdict, DecisionVerdict::Indeterminate);
    assert_eq!(report.scenario, None);
    assert!(report.reason.contains("`low` is within 2 Monte Carlo"));
    assert_eq!(report.read[1].verdict, DecisionVerdict::Met);
    // Clearly short of the bound, the first scenario is passed over.
    let report = rule(0.95, 2.0, "at_least");
    assert_eq!(report.scenario.as_deref(), Some("high"));
    // The other direction: half of the first scenario is at most 4.5, none of the second.
    let report = rule(0.95, 2.0, "at_most");
    assert_eq!(report.verdict, DecisionVerdict::NotMet);
    assert_eq!((report.read[0].value, report.read[1].value), (0.5, 0.0));
}

#[test]
fn a_quantiles_interval_is_the_quantiles_at_its_error() {
    let values = even(1.0, 1000.0, 1000);
    let (low, high) = quantile_interval(&alone(&values), 0.5, 0.95);
    // 1.96 sqrt(0.25 / 1000) of probability either side of the median, a thousand values long.
    let half = 1.959_964 * (0.25f64 / 1000.0).sqrt() * 1000.0;
    assert!((low.unwrap() - (500.0 - half)).abs() <= 1.0, "{low:?}");
    assert!((high.unwrap() - (500.0 + half)).abs() <= 1.0, "{high:?}");
    // The draws bound neither tail quantile on its far side.
    assert_eq!(quantile_interval(&alone(&values), 0.001, 0.95).0, None);
    assert_eq!(quantile_interval(&alone(&values), 0.999, 0.95).1, None);
}

fn request() -> Value {
    json!({
        "schema_version": "mantra.model-averaging-request/v1alpha1",
        "candidates": [
            {"id": "a", "model": {"path": "a"}, "fit": {"path": "a.fit"}},
            {"id": "b", "model": {"path": "b"}, "fit": {"path": "b.fit"}}
        ],
        "weights": {"method": "aic_relative"},
        "target": {
            "kind": "derived_metric", "endpoint": "DV", "unit": "mg/L",
            "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 24.0},
                           "event_side": "after"},
            "metric": {"id": "auc", "kind": "integral"},
            "template": {"path": "events"},
            "scenarios": [{"id": "low", "value": 50.0, "dose": 50.0},
                          {"id": "high", "value": 200.0}],
            "population": {"kind": "typical"},
            "statistic": {"kind": "mean"}
        },
        "seed": 11,
        "prespecification": {"declared": false}
    })
}

fn refusal(document: Value) -> String {
    let parsed: ModelAveragingRequest = serde_json::from_value(document).unwrap();
    parsed.validate().unwrap_err().to_string()
}

#[test]
fn every_request_that_cannot_be_answered_is_refused_by_name() {
    let parsed: ModelAveragingRequest = serde_json::from_value(request()).unwrap();
    parsed.validate().unwrap();
    let bootstrap = json!({"method": "bootstrap_selection", "replicates": 1, "criterion": "aic"});
    let decision = |threshold: Value, minimum: f64, multiplier: f64| {
        json!({"kind": "first_scenario", "threshold": threshold, "direction": "at_least",
               "minimum_probability": minimum, "monte_carlo_multiplier": multiplier})
    };
    let cases: Vec<(&str, Value, &str)> = vec![
        (
            "/schema_version",
            json!("other/v1"),
            "schema_version `other/v1`",
        ),
        (
            "/candidates",
            json!([request()["candidates"][0]]),
            "at least two",
        ),
        (
            "/candidates/0/refit",
            json!({"max_iterations": 0}),
            "at least one iteration",
        ),
        (
            "/candidates/0/refit",
            json!({"starts": [{"kind": "from_fit_of_other"}]}),
            "has no pair",
        ),
        ("/candidates/1/fit", Value::Null, "names no fit"),
        (
            "/failures",
            json!({"max_failed_draw_fraction": 1.0}),
            "[0, 1)",
        ),
        (
            "/weights",
            json!({"method": "fixed", "source": " ", "rationale": "r",
                   "weights": {"a": 0.5, "b": 0.5}}),
            "a source and a rationale",
        ),
        ("/weights", bootstrap, "at least two replicates"),
        (
            "/decision",
            decision(json!(1.0), 1.0, 2.0),
            "a probability in (0, 1)",
        ),
        (
            "/decision",
            decision(json!(1.0), 0.5, -1.0),
            "nonnegative multiplier",
        ),
        ("/target/scenarios/1/id", json!("low"), "given twice"),
        (
            "/target/scenarios/0/dose",
            json!(-1.0),
            "finite and nonnegative",
        ),
        (
            "/target/metric/series",
            json!("other"),
            "not a declared series",
        ),
        (
            "/target/population",
            json!({"kind": "population", "virtual_subjects": 0}),
            "at least one virtual subject",
        ),
        (
            "/target/statistic",
            json!({"kind": "quantile", "probability": 1.0}),
            "probability is in (0, 1)",
        ),
    ];
    for (pointer, value, expected) in cases {
        let mut document = request();
        let (parent, key) = pointer.rsplit_once('/').unwrap();
        document
            .pointer_mut(parent)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert(key.into(), value);
        let error = refusal(document);
        assert!(error.contains(expected), "{pointer}: {error}");
    }
    let mut both = request();
    both["weights"] = json!({"method": "bootstrap_selection", "replicates": 5, "criterion": "aic"});
    both["failures"] = json!({"failed_candidate": "exploratory_survivors"});
    assert!(refusal(both).contains("by `failed_fit`"));
}

#[test]
fn a_bioequivalence_target_brings_its_own_decision_and_needs_uncertainty() {
    let mut document = request();
    document["target"] = json!({"kind": "mie_bioequivalence", "request": {"path": "mie"},
                                "template": {"path": "scenario"}});
    assert!(refusal(document.clone()).contains("needs parameter_uncertainty"));
    document["parameter_uncertainty"] = json!({"kind": "recorded"});
    let parsed: ModelAveragingRequest = serde_json::from_value(document.clone()).unwrap();
    parsed.validate().unwrap();
    // Both of its files are among those a prespecified request must pin.
    let named: Vec<&str> = parsed.files().iter().map(|f| f.path.as_str()).collect();
    assert_eq!(named, ["a", "a.fit", "b", "b.fit", "mie", "scenario"]);
    let mut other = document.clone();
    other["combination"] = json!("subject_distribution");
    assert!(refusal(other).contains("statistic_distribution"));
    document["decision"] =
        json!({"kind": "first_scenario", "threshold": 1.0, "direction": "at_least"});
    assert!(refusal(document).contains("its own request's limits"));
}

/// A scenario's dose replaces every dose record's amount, and a steady-state reset states its own
/// (issue #495): refused where the template has one, taken where the scenario keeps the doses.
#[test]
fn a_scenario_dose_is_refused_where_a_steady_state_states_another() {
    use mantra_averaging::request::ScenarioSpec;
    use mantra_averaging::target::scenario_events;
    let template = |steady: bool| {
        let mut records = vec![
            json!({"subject": "s1", "time": 0.0, "order": 2, "source_row": 1, "kind": "dose",
                "administration": "iv", "amount": 100.0}),
            json!({"subject": "s1", "time": 1.0, "source_row": 2, "kind": "missing_observation"}),
        ];
        if steady {
            records.push(
                json!({"subject": "s1", "time": 0.0, "order": 1, "source_row": 0,
                "kind": "reset", "steady_state": {"administration": "iv", "amount": 100.0,
                "interval": 12.0, "mode": "replace"}}),
            );
        }
        let document = json!({"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
        mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .document
    };
    let scenario = |dose: Option<f64>| ScenarioSpec {
        id: "high".into(),
        value: 200.0,
        dose,
        covariates: Default::default(),
    };
    scenario_events(&template(false), &scenario(Some(200.0))).unwrap();
    scenario_events(&template(true), &scenario(None)).unwrap();
    let error = scenario_events(&template(true), &scenario(Some(200.0)))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("scenario `high` changes the doses of subject s1") && error.contains("#495"),
        "{error}"
    );
}
