//! The local-sensitivity figures (issue #87) held to the report they read: every defined entry is
//! drawn once at its own value, an undefined or failed one is counted and never drawn as zero, and
//! a view the report cannot give is refused by name.

use mantra_explore::SensitivityReport;
use mantra_plot::sensitivity::{subjects, tornado_figure, trajectory_figure};
use mantra_plot::{Figure, GroupLayout};
use serde_json::{json, Value};

fn report(
    definition: Value,
    trajectory: Vec<Value>,
    metrics: Vec<Value>,
    failed: usize,
    undefined: usize,
) -> SensitivityReport {
    let requested = trajectory.len() + metrics.len();
    serde_json::from_value(json!({
        "schema_version": "mantra.local-sensitivity-report/v1alpha1",
        "lineage": {"model_sha256": "m", "events_sha256": "e", "request_sha256": "r",
                    "runtime_policy_sha256": "p", "engine_version": "0"},
        "anchor_kind": "package values",
        "definition": definition,
        "chart": "model_chart",
        "statement": "each number is a declared derivative",
        "source": "exact_forward",
        "parameters": ["CL", "V"],
        "coordinate_labels": ["log_CL", "log_V"],
        "natural_values": [2.0, 20.0],
        "random_effects": [],
        "trajectory_rows": trajectory,
        "metric_rows": metrics,
        "denominators": {"requested": requested, "ok": requested - failed, "failed": failed,
                         "undefined_entries": undefined}
    }))
    .unwrap()
}

fn row(subject: &str, endpoint: &str, time: f64, sensitivities: Value) -> Value {
    json!({"subject": subject, "endpoint": endpoint, "time": time, "origin": "event",
           "side": "after", "status": "ok", "value": 1.0, "sensitivities": sensitivities,
           "random_effect_sensitivities": []})
}

fn trajectories() -> SensitivityReport {
    let mut lost = row("one", "DV", 3.0, json!([null, null]));
    lost["status"] = json!("failed");
    lost["reason"] = json!("the solve failed");
    report(
        json!({"kind": "relative"}),
        vec![
            row("one", "DV", 1.0, json!([-0.1, -0.9])),
            row("one", "EFFECT", 1.0, json!([-0.4, null])),
            row("one", "DV", 2.0, json!([-0.2, -0.8])),
            lost,
            row("two", "DV", 1.0, json!([-0.7, -0.3])),
        ],
        vec![],
        1,
        1,
    )
}

/// The `(time, sensitivity)` pairs the figure draws, in its table's order.
fn drawn(figure: &Figure) -> Vec<(f64, f64)> {
    let table = &figure.tables[0];
    let read = |name: &str| -> Vec<f64> {
        let values = &table.column(name).unwrap().values;
        (0..values.len())
            .map(|r| values.number_at(r).unwrap())
            .collect()
    };
    read("time").into_iter().zip(read("sensitivity")).collect()
}

fn noted(figure: &Figure, words: &str) {
    assert!(
        figure.notes.iter().any(|n| n.contains(words)),
        "{words}: {:?}",
        figure.notes
    );
}

#[test]
fn a_trajectory_draws_one_subjects_defined_entries_and_counts_the_rest() {
    let report = trajectories();
    assert_eq!(subjects(&report), ["one", "two"]);
    let figure = trajectory_figure(&report, None, GroupLayout::Overlay).unwrap();
    assert_eq!(figure.provenance.subject.as_deref(), Some("one"));
    assert_eq!(
        drawn(&figure),
        [
            (1.0, -0.1),
            (1.0, -0.9),
            (1.0, -0.4),
            (2.0, -0.2),
            (2.0, -0.8)
        ]
    );
    noted(&figure, "1 of 5 rows failed; 1 entries undefined");
    noted(&figure, "1 of the subject's rows have no value");
    noted(&figure, "1 of the subject's entries are undefined");
    noted(&figure, "each endpoint is its own line");

    // The other subject has neither a gap nor a second endpoint, and says so of neither.
    let two = trajectory_figure(&report, Some("two"), GroupLayout::Panels).unwrap();
    assert_eq!(drawn(&two), [(1.0, -0.7), (1.0, -0.3)]);
    assert!(two.facet.is_some());
    assert!(
        !two.notes.iter().any(|n| n.contains("the subject's")),
        "{:?}",
        two.notes
    );
}

fn metric(name: &str, status: &str, sensitivities: Value) -> Value {
    json!({"subject": "one", "metric": name, "quantity": "value", "status": status, "value": 8.5,
           "sensitivities": sensitivities, "error_estimate": [0.002, null]})
}

#[test]
fn a_tornado_draws_each_defined_sensitivity_both_ways_and_names_the_undefined() {
    let mut lost = metric("cmax", "failed", json!([null, null]));
    lost["reason"] = json!("no dose");
    let metrics = vec![metric("auc", "ok", json!([-3.0, null])), lost];
    for (definition, words) in [
        (json!({"kind": "absolute"}), "derivative of auc"),
        (
            json!({"kind": "scaled", "scales": {"CL": 0.3, "V": 0.2}}),
            "change across the declared spread of auc",
        ),
    ] {
        let report = report(definition, vec![], metrics.clone(), 1, 1);
        let figure = tornado_figure(&report, None, None, "value").unwrap();
        let text = serde_json::to_string(&figure).unwrap();
        assert!(text.contains(words), "{words}: {text}");
        assert!(text.contains("parameter down") && text.contains("parameter up"));
        noted(&figure, "undefined by the definition, not drawn: V");
        noted(&figure, "auc value at the anchor: 8.5");
        noted(&figure, "truncation estimate 2.000e-3");
    }
    let report = report(json!({"kind": "absolute"}), vec![], metrics, 1, 1);
    let refused = |metric, quantity| tornado_figure(&report, None, metric, quantity).unwrap_err();
    assert_eq!(
        refused(Some("cmax"), "value"),
        "cmax of subject one has no sensitivity: no dose"
    );
    assert_eq!(
        refused(Some("tmax"), "value"),
        "subject one has no `tmax` value (metrics: auc, cmax)"
    );
    assert_eq!(refused(None, "time"), "subject one has no metric time");
}

#[test]
fn a_view_of_the_other_target_and_an_unknown_subject_are_refused_by_name() {
    let report = trajectories();
    let refused = tornado_figure(&report, None, None, "value").unwrap_err();
    assert!(refused.contains("`--view trajectory`"), "{refused}");
    assert_eq!(
        trajectory_figure(&report, Some("three"), GroupLayout::Overlay).unwrap_err(),
        "the report has no subject `three` (subjects: one, two)"
    );
}
