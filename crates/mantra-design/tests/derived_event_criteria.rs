//! Issue #255 criteria: responder rates, count reductions and censoring-aware event-time
//! reductions, against hand computations on the twelve weight-banded subjects of
//! `validation/decision` (one-compartment oral, `C(t) = d Ka / (V (Ka - k)) (e^-kt - e^-Ka t)` for
//! t < 12 h, before the second dose). The statistics that would silently drop censored outcomes
//! are refused by name.

use mantra_design::{run_decision, DecisionReport, DecisionRequest};
use mantra_model::{load_model_package, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};

const WTS: [f64; 12] = [
    6.0, 9.0, 12.0, 16.0, 22.0, 28.0, 35.0, 42.0, 50.0, 58.0, 64.0, 70.0,
];

fn conc(wt: f64, dose: f64, t: f64) -> f64 {
    let (cl, v, ka) = (4.0 * math::powf(wt / 70.0, 0.75), 20.0 * wt / 70.0, 1.2);
    let k = cl / v;
    dose * ka / (v * (ka - k)) * (math::exp(-k * t) - math::exp(-ka * t))
}

/// The first time on `[0, 12]` at which `C >= c`, by a dense scan and bisection.
fn first_time(wt: f64, dose: f64, c: f64) -> Option<f64> {
    let n = 12000;
    let mut previous = 0.0;
    for i in 1..=n {
        let t = 12.0 * i as f64 / n as f64;
        if conc(wt, dose, t) >= c {
            let (mut lo, mut hi) = (previous, t);
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                if conc(wt, dose, mid) >= c {
                    hi = mid
                } else {
                    lo = mid
                }
            }
            return Some(hi);
        }
        previous = t;
    }
    None
}

fn crossings(wt: f64, dose: f64, c: f64) -> usize {
    let n = 12000;
    let mut count = 0;
    let mut above = conc(wt, dose, 0.0) > c;
    for i in 1..=n {
        let now = conc(wt, dose, 12.0 * i as f64 / n as f64) > c;
        if now != above {
            count += 1;
        }
        above = now;
    }
    count
}

fn run(request: Value) -> mantra_types::Result<DecisionReport> {
    let root = format!(
        "{}/../../validation/decision/fixtures",
        env!("CARGO_MANIFEST_DIR")
    );
    let package =
        load_model_package(&std::fs::read(format!("{root}/decision_oral.model.json")).unwrap())
            .unwrap()
            .package;
    let hash = package.semantic_hash().unwrap();
    let model = package.compile().unwrap();
    let document = mantra_data::load_event_document(
        &std::fs::read(format!("{root}/decision_oral.events.json")).unwrap(),
    )
    .unwrap()
    .document;
    let request: DecisionRequest = serde_json::from_value(request).unwrap();
    run_decision(
        &model,
        &document,
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
}

fn metric(kind: Value) -> Value {
    json!({"target": {"endpoint": "DV"},
           "trajectory": {"kind": "continuous_prediction",
                          "window": {"start": 0.0, "end": 12.0}, "event_side": "after"},
           "metric": kind})
}

fn request(doses: &[f64], criteria: Vec<Value>) -> Value {
    json!({
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [{"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
                        "domain": {"kind": "discrete", "values": doses}, "unit": "mg"}],
        "criteria": criteria,
        "strategy": {"kind": "enumerate"}
    })
}

fn report_criterion(id: &str, statistic: Value) -> Value {
    json!({"id": id, "role": "report", "statistic": statistic})
}

fn value_of(report: &DecisionReport, candidate: usize, id: &str) -> f64 {
    report.candidates[candidate]
        .criteria
        .iter()
        .find(|c| c.id == id)
        .unwrap()
        .value
        .unwrap()
}

#[test]
fn responder_rates_counts_and_event_reductions_match_the_hand_computation() {
    let c = 3.0;
    let ttc = json!({"kind": "time_to_condition", "origin": 0.0, "origin_event_side": "after",
                     "horizon": 12.0, "horizon_event_side": "before",
                     "condition": {"comparison": "greater_than_or_equal", "threshold": c}});
    let criteria = vec![
        json!({"id": "objective", "role": "objective", "direction": "maximize",
               "statistic": {"kind": "indicator_rate", "metric": metric(json!(
                   {"kind": "condition_at_time", "time": 6.0,
                    "condition": {"comparison": "greater_than", "threshold": c}}))}}),
        report_criterion(
            "count",
            json!({"kind": "expected_count", "metric": metric(json!(
                {"kind": "crossing_count", "threshold": c, "direction": "either"}))}),
        ),
        report_criterion(
            "zero",
            json!({"kind": "zero_event_probability", "metric": metric(json!(
                {"kind": "crossing_count", "threshold": c, "direction": "either"}))}),
        ),
        report_criterion(
            "by_2",
            json!({"kind": "event_probability", "time": 2.0, "metric": metric(ttc.clone())}),
        ),
        report_criterion(
            "rmst",
            json!({"kind": "restricted_mean_event_time", "metric": metric(ttc.clone())}),
        ),
    ];
    let doses = [60.0, 120.0];
    let report = run(request(&doses, criteria)).unwrap();
    for (candidate, &dose) in doses.iter().enumerate() {
        let n = WTS.len() as f64;
        let rate = WTS.iter().filter(|w| conc(**w, dose, 6.0) > c).count() as f64 / n;
        assert!((value_of(&report, candidate, "objective") - rate).abs() < 1e-12);
        let counts: Vec<usize> = WTS.iter().map(|w| crossings(*w, dose, c)).collect();
        let mean = counts.iter().sum::<usize>() as f64 / n;
        assert!((value_of(&report, candidate, "count") - mean).abs() < 1e-12);
        let zero = counts.iter().filter(|k| **k == 0).count() as f64 / n;
        assert!((value_of(&report, candidate, "zero") - zero).abs() < 1e-12);
        let times: Vec<Option<f64>> = WTS.iter().map(|w| first_time(*w, dose, c)).collect();
        let by_2 = times.iter().filter(|t| t.is_some_and(|t| t <= 2.0)).count() as f64 / n;
        assert!((value_of(&report, candidate, "by_2") - by_2).abs() < 1e-12);
        // A non-event contributes the whole follow-up (12 h), never dropped.
        let rmst = times.iter().map(|t| t.unwrap_or(12.0)).sum::<f64>() / n;
        assert!(
            (value_of(&report, candidate, "rmst") - rmst).abs() < 1e-6,
            "{} vs {rmst}",
            value_of(&report, candidate, "rmst")
        );
    }
    // The higher dose makes more subjects responders: the objective ranks it first.
    assert!(value_of(&report, 1, "objective") >= value_of(&report, 0, "objective"));
}

#[test]
fn a_mean_of_event_times_and_a_loss_on_an_indicator_are_refused_by_name() {
    let ttc = json!({"kind": "time_to_condition", "origin": 0.0, "origin_event_side": "after",
                     "horizon": 12.0, "horizon_event_side": "before",
                     "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0}});
    let error = run(request(
        &[100.0],
        vec![
            json!({"id": "bad", "role": "objective", "direction": "minimize",
                    "statistic": {"kind": "metric_summary", "summary": "mean",
                                  "metric": metric(ttc)}}),
        ],
    ))
    .unwrap_err()
    .to_string();
    assert!(error.contains("restricted_mean_event_time"), "{error}");
    let indicator = json!({"kind": "condition_at_time", "time": 6.0,
                           "condition": {"comparison": "greater_than", "threshold": 3.0}});
    let error = run(request(
        &[100.0],
        vec![json!({"id": "bad", "role": "objective",
                    "statistic": {"kind": "target_loss", "metric": metric(indicator),
                                  "error": "absolute", "target": 1.0, "reduction": "rmse"}})],
    ))
    .unwrap_err()
    .to_string();
    assert!(error.contains("indicator_rate"), "{error}");
}

#[test]
fn a_criterion_on_a_declared_series_reads_it() {
    // A percent decrease from the 2 h concentration at 10 h, as a metric_summary mean: the series
    // is declared on the criterion's metric and reduced per subject.
    let mut on_series = metric(json!({"kind": "value_at_time", "time": 10.0}));
    on_series["series"] = json!([{"id": "decrease", "transform": {
        "kind": "percent_change_from_reference", "direction": "decrease",
        "reference": {"kind": "trajectory_value", "time": 2.0}}}]);
    on_series["metric_series"] = json!("decrease");
    let report = run(request(
        &[100.0],
        vec![
            json!({"id": "mean_decrease", "role": "objective", "direction": "maximize",
                    "statistic": {"kind": "metric_summary", "summary": "mean",
                                  "metric": on_series}}),
        ],
    ))
    .unwrap();
    let want = WTS
        .iter()
        .map(|w| 100.0 * (1.0 - conc(*w, 100.0, 10.0) / conc(*w, 100.0, 2.0)))
        .sum::<f64>()
        / WTS.len() as f64;
    assert!((value_of(&report, 0, "mean_decrease") - want).abs() < 1e-9);
}

#[test]
fn a_count_quantile_interpolates_between_the_sorted_subject_counts() {
    let c = 3.0;
    let crossing =
        || metric(json!({"kind": "crossing_count", "threshold": c, "direction": "either"}));
    let criteria = vec![
        json!({"id": "objective", "role": "objective", "direction": "minimize",
               "statistic": {"kind": "expected_count", "metric": crossing()}}),
        report_criterion(
            "q30",
            json!({"kind": "count_quantile", "probability": 0.3, "metric": crossing()}),
        ),
        report_criterion(
            "q100",
            json!({"kind": "count_quantile", "probability": 1.0, "metric": crossing()}),
        ),
    ];
    let doses = [20.0, 60.0];
    let report = run(request(&doses, criteria)).unwrap();
    for (candidate, &dose) in doses.iter().enumerate() {
        let mut counts: Vec<f64> = WTS.iter().map(|w| crossings(*w, dose, c) as f64).collect();
        counts.sort_by(f64::total_cmp);
        // Type-7 quantile: position p (n - 1) between the order statistics.
        let position = 0.3 * (counts.len() - 1) as f64;
        let lo = position.floor() as usize;
        let want = counts[lo] + (position - lo as f64) * (counts[lo + 1] - counts[lo]);
        assert!((value_of(&report, candidate, "q30") - want).abs() < 1e-12);
        assert_eq!(value_of(&report, candidate, "q100"), counts[11]);
    }
}

#[test]
fn each_reduction_reads_only_its_output_type_and_says_which_reduction_fits() {
    let refusal = |statistic: Value| {
        run(request(
            &[100.0],
            vec![
                json!({"id": "bad", "role": "objective", "direction": "minimize",
                        "statistic": statistic}),
            ],
        ))
        .unwrap_err()
        .to_string()
    };
    let count = metric(json!({"kind": "crossing_count", "threshold": 3.0, "direction": "either"}));
    let auc = metric(json!({"kind": "integral"}));
    let series = metric(json!({"kind": "series_values", "times": [2.0, 6.0]}));
    let error = refusal(
        json!({"kind": "target_loss", "metric": count, "error": "absolute",
                               "target": 1.0, "reduction": "rmse"}),
    );
    assert!(
        error.contains("target_loss does not read a")
            && error.contains(
                "(a count is reduced by expected_count, zero_event_probability or count_quantile)"
            ),
        "{error}"
    );
    let error = refusal(json!({"kind": "metric_summary", "summary": "mean", "metric": series}));
    assert!(
        error.contains("(read one time of a series with value_at_time)"),
        "{error}"
    );
    let error = refusal(json!({"kind": "count_quantile", "probability": 0.5, "metric": auc}));
    assert!(
        error.contains("criterion `bad`: a count reduction does not read a"),
        "{error}"
    );
    let error = refusal(json!({"kind": "event_probability", "time": 2.0,
                               "metric": metric(json!({"kind": "integral"}))}));
    assert!(
        error.contains("event_probability does not read a"),
        "{error}"
    );
    let error = refusal(json!({"kind": "restricted_mean_event_time",
                               "metric": metric(json!({"kind": "integral"}))}));
    assert!(
        error.contains("restricted_mean_event_time does not read a"),
        "{error}"
    );
}

#[test]
fn a_count_quantile_probability_and_an_event_probability_time_are_checked() {
    let ttc = json!({"kind": "time_to_condition", "origin": 0.0, "origin_event_side": "after",
                     "horizon": 12.0, "horizon_event_side": "before",
                     "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0}});
    let count = metric(json!({"kind": "crossing_count", "threshold": 3.0, "direction": "either"}));
    let refusal = |statistic: Value| {
        run(request(
            &[100.0],
            vec![
                json!({"id": "bad", "role": "objective", "direction": "minimize",
                        "statistic": statistic}),
            ],
        ))
        .unwrap_err()
        .to_string()
    };
    let error = refusal(json!({"kind": "count_quantile", "probability": 1.5, "metric": count}));
    assert!(
        error.contains("criterion `bad`: a count quantile's probability lies in [0, 1]"),
        "{error}"
    );
    let error = refusal(json!({"kind": "event_probability", "time": -1.0, "metric": metric(ttc)}));
    assert!(
        error.contains("criterion `bad`: event_probability's time is a finite time since origin"),
        "{error}"
    );
}
