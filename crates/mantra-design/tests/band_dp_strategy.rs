//! Issue #66: what the `ordered_band_dp` strategy refuses by name, why a non-additive request
//! falls back to the brute-force evaluator only when asked, and the brute-force search itself
//! against a direct enumeration of the same cutpoint subsets by `enumerate`. The DP's optimality
//! against a brute force over random problems is the in-file test of `factor.rs`.

use mantra_design::{run_decision, DecisionReport, DecisionRequest};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::{json, Value};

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

fn metric() -> Value {
    json!({"target": {"endpoint": "DV"},
           "trajectory": {"kind": "continuous_prediction",
                          "window": {"start": 0.0, "end": 12.0}, "event_side": "after"},
           "metric": {"kind": "integral"}})
}

fn loss(reduction: &str) -> Value {
    json!({"id": "auc", "role": "objective",
           "statistic": {"kind": "target_loss", "metric": metric(), "error": "log_ratio",
                          "target": 12.0, "reduction": reduction}})
}

fn decision(bands: Option<Value>) -> Value {
    let mut d = json!({"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
        "domain": {"kind": "discrete", "values": [20.0, 60.0]}, "unit": "mg"});
    if let Some(bands) = bands {
        d["bands"] = bands;
    }
    d
}

fn banded() -> Value {
    decision(Some(json!({"covariate": "WT", "cutpoints": [30.0]})))
}

fn request(decisions: Vec<Value>, criteria: Vec<Value>, strategy: Value) -> Value {
    json!({"schema_version": "mantra.decision-request/v1alpha1",
           "decisions": decisions, "criteria": criteria, "strategy": strategy})
}

fn dp(extra: Value) -> Value {
    let mut s = json!({"kind": "ordered_band_dp", "decision": "dose"});
    for (k, v) in extra.as_object().unwrap() {
        s[k] = v.clone();
    }
    s
}

fn error_of(request: Value) -> String {
    run(request).expect_err("must be refused").to_string()
}

fn assert_refused(expected: &str, request: Value) {
    let error = error_of(request);
    assert!(error.contains(expected), "`{error}` lacks `{expected}`");
}

#[test]
fn the_dp_names_an_unknown_or_unbanded_decision_and_a_zero_group_size() {
    assert_refused(
        "`ordered_band_dp` names unknown decision `nope`",
        request(
            vec![banded()],
            vec![loss("rmse")],
            json!({"kind": "ordered_band_dp", "decision": "nope"}),
        ),
    );
    assert_refused(
        "decision `dose` has no `bands`, so it has no cutpoints to fit",
        request(vec![decision(None)], vec![loss("rmse")], dp(json!({}))),
    );
    assert_refused(
        "`min_group_size` must be at least 1",
        request(
            vec![banded()],
            vec![loss("rmse")],
            dp(json!({"min_group_size": 0})),
        ),
    );
}

#[test]
fn a_non_additive_request_is_refused_with_its_reason_unless_a_fallback_is_declared() {
    let invalid = "`ordered_band_dp` is invalid for this request: ";
    let fallback = "Set `fallback_max_candidates` to search cutpoints by brute force";
    // Two decisions couple every subject's evaluation.
    let lag = json!({"id": "lag", "kind": "event_lag", "selector": {"kind": "all_doses"},
        "domain": {"kind": "discrete", "values": [0.0]}, "unit": "h"});
    let error = error_of(request(
        vec![banded(), lag],
        vec![loss("rmse")],
        dp(json!({})),
    ));
    assert!(
        error.contains(&format!(
            "{invalid}exactly one banded decision is required. {fallback}"
        )),
        "{error}"
    );
    // A constraint beside the objective couples the bands.
    let constraint = json!({"id": "cap", "role": "hard_constraint", "relation": "<=",
        "bound": 1e9, "statistic": {"kind": "metric_summary", "summary": "maximum",
                                     "metric": metric()}});
    assert_refused(
        "exactly one ranked criterion is required",
        request(
            vec![banded()],
            vec![loss("rmse"), constraint],
            dp(json!({})),
        ),
    );
    // A scoped objective is not over every subject.
    let mut scoped = loss("rmse");
    scoped["scope"] = json!({"kind": "band", "decision": "dose", "index": 0});
    assert_refused(
        "the criterion must be an objective over every subject",
        request(vec![banded()], vec![scoped], dp(json!({}))),
    );
    // A maximised target loss.
    let mut maximised = loss("rmse");
    maximised["direction"] = json!("maximize");
    assert_refused(
        "a target loss must be minimised",
        request(vec![banded()], vec![maximised], dp(json!({}))),
    );
    // A summary is not additive over subjects.
    let summary = json!({"id": "peak", "role": "objective", "direction": "minimize",
        "statistic": {"kind": "metric_summary", "summary": "mean", "metric": metric()}});
    let error = error_of(request(vec![banded()], vec![summary], dp(json!({}))));
    assert!(
        error.contains("the statistic is not a per-realisation target loss")
            && error.contains(fallback),
        "{error}"
    );
}

#[test]
fn the_brute_force_fallback_is_bounded_by_its_declared_budget() {
    let summary = json!({"id": "peak", "role": "objective", "direction": "minimize",
        "statistic": {"kind": "metric_summary", "summary": "mean", "metric": metric()}});
    // Two cutpoint candidates, one cutpoint (two bands): 2 subsets x 2^2 band values = 8.
    assert_refused(
        "brute-force band search needs 8 candidates, above `fallback_max_candidates` = 7",
        request(
            vec![banded()],
            vec![summary],
            dp(json!({"cutpoint_candidates": [28.0, 50.0], "fallback_max_candidates": 7})),
        ),
    );
}

#[test]
fn the_brute_force_fallback_selects_what_an_enumeration_over_the_same_banding_selects() {
    // Minimise the mean AUC: the smallest dose in every band, whatever the cutpoints. The
    // monotone rule removes the decreasing assignment (60, 20) and fewer bands adds the
    // one-band candidates.
    let summary = json!({"id": "mean_auc", "role": "objective", "direction": "minimize",
        "statistic": {"kind": "metric_summary", "summary": "mean", "metric": metric()}});
    let report = run(request(
        vec![banded()],
        vec![summary.clone()],
        dp(
            json!({"cutpoint_candidates": [50.0], "fallback_max_candidates": 100,
                  "monotone_nondecreasing": true, "allow_fewer_bands": true}),
        ),
    ))
    .unwrap();
    assert_eq!(report.provenance.strategy, "ordered_band_dp");
    // One band: two values. Two bands at 50: (20,20), (20,60), (60,60).
    assert_eq!(report.candidates.len(), 5);
    let result = report.band_dp.as_ref().unwrap();
    assert!(result.additive_total.is_nan(), "not defined off the DP");
    assert_eq!(result.cutpoint_candidates, 1);
    assert!(
        result.note.starts_with("Non-additive criteria"),
        "{}",
        result.note
    );
    assert!(
        result.values.iter().all(|v| *v == 20.0),
        "{:?}",
        result.values
    );
    assert!(report
        .selection
        .rule
        .starts_with("brute-force search over cutpoint subsets x values"));

    // The same banding enumerated directly gives the same cost.
    let enumerated = run(request(
        vec![decision(Some(
            json!({"covariate": "WT", "cutpoints": [50.0]}),
        ))],
        vec![summary],
        json!({"kind": "enumerate"}),
    ))
    .unwrap();
    let best = enumerated.selection.selected.unwrap();
    let cost = enumerated.candidates[best].cost.unwrap();
    assert!(
        (result.reduced_loss - cost).abs() <= 1e-12 * cost.abs(),
        "{} vs {cost}",
        result.reduced_loss
    );
}

#[test]
fn a_mean_absolute_error_is_additive_and_its_dp_reproduces_the_assembled_candidate() {
    let report = run(request(
        vec![banded()],
        vec![loss("mean_absolute_error")],
        dp(json!({"cutpoint_candidates": [28.0, 50.0]})),
    ))
    .unwrap();
    let result = report.band_dp.as_ref().unwrap();
    assert_eq!(result.cutpoint_candidates, 2);
    assert_eq!(result.cutpoints.len(), 1);
    assert!([28.0, 50.0].contains(&result.cutpoints[0]));
    // The DP's additive total, reduced by the mean, is the assembled candidate's own cost.
    let assembled = report.candidates[result.assembled_candidate].cost.unwrap();
    assert!(
        (result.reduced_loss - assembled).abs() <= 1e-10 * (1.0 + assembled.abs()),
        "{} vs {assembled}",
        result.reduced_loss
    );
    let n: usize = result.band_sizes.iter().sum();
    assert_eq!(n, 12);
    assert!(
        (result.additive_total / n as f64 - result.reduced_loss).abs()
            <= 1e-10 * (1.0 + assembled.abs()),
        "MAE is the mean of the absolute errors: {} / {n} vs {}",
        result.additive_total,
        result.reduced_loss
    );
}

#[test]
fn a_delta_covariance_is_refused_for_a_band_dp_and_for_fitted_cutpoints() {
    let mut req = request(vec![banded()], vec![loss("rmse")], dp(json!({})));
    req["robustness"] = json!({"decision_covariance": true});
    let report = run(req).unwrap();
    let covariance = report.decision_covariance.expect("requested");
    assert_eq!(covariance.status, "refused");
    assert!(
        covariance
            .reasons
            .iter()
            .any(|r| r.starts_with("the strategy is `ordered_band_dp`, not `optimize`")),
        "{:?}",
        covariance.reasons
    );

    let mut continuous = banded();
    continuous["domain"] = json!({"kind": "continuous", "lower": 1.0, "upper": 500.0,
                                  "initial": 20.0});
    let mut req = request(
        vec![continuous],
        vec![loss("rmse")],
        json!({"kind": "optimize", "max_iterations": 3,
               "fit_cutpoints": {"decision": "dose", "cutpoint_candidates": [50.0]}}),
    );
    req["robustness"] = json!({"decision_covariance": true});
    let report = run(req).unwrap();
    let covariance = report.decision_covariance.expect("requested");
    assert_eq!(covariance.status, "refused");
    assert!(
        covariance
            .reasons
            .iter()
            .any(|r| r.starts_with("fitted band assignments are discrete")),
        "{:?}",
        covariance.reasons
    );
}

#[test]
fn the_dp_and_the_separable_enumeration_evaluate_one_world_only() {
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
    let inputs = mantra_design::UncertaintyInputs {
        draws: None,
        scenarios: vec![
            ("alpha".into(), model.clone()),
            ("beta".into(), model.clone()),
        ],
    };
    let scenario = |strategy: Value| {
        let mut r = request(vec![banded()], vec![loss("rmse")], strategy);
        r["parameter_treatment"] = json!("scenario_set");
        r["robustness"] = json!({"scenarios": [{"id": "alpha", "weight": 1.0},
                                               {"id": "beta", "weight": 1.0}]});
        let request: DecisionRequest = serde_json::from_value(r).unwrap();
        mantra_design::run_decision_with(
            &model,
            &document,
            &request,
            &RuntimePolicy::default(),
            &hash,
            &inputs,
        )
    };
    for strategy in [
        dp(json!({})),
        json!({"kind": "enumerate", "separable": true}),
    ] {
        let error = scenario(strategy.clone()).unwrap_err().to_string();
        assert!(
            error
                .contains("this strategy evaluates one world; an epistemic treatment with several"),
            "{strategy}: {error}"
        );
    }
    // A plain enumeration evaluates both worlds.
    let report = scenario(json!({"kind": "enumerate"})).unwrap();
    assert_eq!(report.provenance.worlds, 2);
}
