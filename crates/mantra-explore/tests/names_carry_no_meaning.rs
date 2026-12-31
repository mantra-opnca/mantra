//! Issue #510: the axis a request names is the axis that moves, and the chart a report states is the
//! parameter's declared one, whatever the parameters are called and in whatever order they are
//! declared. A lookup by label would move volume for clearance here; a chart read from an id's
//! spelling would call an untransformed clearance logged.

use mantra_data::{compile_event_document, load_event_document};
use mantra_explore::{run_exploration, Exploration, Lineage};
use mantra_model::{load_model_package, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};

const MODEL: &str = include_str!("../../../fixtures/one_compartment_oral.model.json");
const EVENTS: &[u8] = include_bytes!("../../../fixtures/one_compartment_oral.events.json");

/// The oral model with each `(from, to)` id replaced where it is declared and where it is read.
fn model(rename: &[(&str, &str)]) -> Value {
    let text = rename.iter().fold(MODEL.to_string(), |text, (from, to)| {
        text.replace(&format!("\"{from}\""), &format!("\"{to}\""))
    });
    serde_json::from_str(&text).unwrap()
}

fn explore(model: &Value, target: Value) -> Result<Exploration, String> {
    let package = load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package;
    let events = load_event_document(EVENTS).unwrap().document;
    let request = serde_json::from_value(json!({
        "schema_version": "mantra.surface-exploration-request/v1alpha2",
        "anchor": {"kind": "model"},
        "axes": [{"target": target, "range": {"chart_offset": [-0.1, 0.1]}}],
        "nuisance_treatment": {"kind": "held_at_anchor"},
        "evaluands": [{"id": "nll", "kind": "laplace_continuous_observed_nll"}],
        "design": {"kind": "tensor_grid", "points_per_axis": 3},
        "summaries": [],
    }))
    .unwrap();
    run_exploration(
        &package.compile().unwrap(),
        &compile_event_document(&events).unwrap(),
        &request,
        &RuntimePolicy::default(),
        Lineage {
            model_sha256: "m".into(),
            events_sha256: "e".into(),
            request_sha256: "r".into(),
            runtime_policy_sha256: "p".into(),
            engine_version: "test".into(),
        },
    )
}

fn parameter(id: &str) -> Value {
    json!({"kind": "parameter", "id": id})
}

fn curve(exploration: &Exploration) -> Vec<(f64, f64)> {
    let points = exploration.points.iter();
    points
        .map(|p| (p.axis_values[0], p.value.expect("every point evaluates")))
        .collect()
}

#[test]
fn two_coordinates_with_one_label_are_told_apart_in_either_order() {
    // Clearance on its log scale and an untransformed volume called `log_CL` share a label.
    let mut declared = model(&[("V", "log_CL")]);
    declared["scientific_model"]["parameters"][1]["domain"] = json!("real");
    let mut reordered = declared.clone();
    reordered["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
        .swap(0, 1);
    for (id, anchor, chart) in [
        ("CL", math::ln(4.0), "log_positive"),
        ("log_CL", 20.0, "identity_euclidean"),
    ] {
        let runs = [&declared, &reordered].map(|m| explore(m, parameter(id)).unwrap());
        for run in &runs {
            let labels = &run.report.coordinate_labels;
            assert_eq!(labels.iter().filter(|l| *l == "log_CL").count(), 2);
            let axis = &run.report.axes[0];
            assert_eq!(serde_json::to_value(&axis.target).unwrap(), parameter(id));
            assert_eq!((axis.anchor_value, axis.chart.as_str()), (anchor, chart));
        }
        assert_ne!(
            runs[0].report.axes[0].coordinate_index,
            runs[1].report.axes[0].coordinate_index
        );
        for (a, b) in curve(&runs[0]).iter().zip(&curve(&runs[1])) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() <= 1e-9 * a.1.abs(), "{id}: {a:?} {b:?}");
        }
    }
}

#[test]
fn a_chart_is_the_declared_one_under_every_name() {
    let mut reference = None;
    for id in [
        "CL",
        "log_CL",
        "omega_log_cholesky_8_8",
        "mixture_weight_phi_8",
    ] {
        let mut untransformed = model(&[("CL", id)]);
        untransformed["scientific_model"]["parameters"][0]["domain"] = json!("real");
        let run = explore(&untransformed, parameter(id)).unwrap();
        assert_eq!(run.report.axes[0].chart, "identity_euclidean", "{id}");
        assert_eq!(run.report.axes[0].values, [3.9, 4.0, 4.1], "{id}");
        let curve = curve(&run);
        assert_eq!(
            &curve,
            reference.get_or_insert_with(|| curve.clone()),
            "{id}"
        );
    }
    for (domain, chart, anchor) in [
        (json!("positive"), "log_positive", math::ln(4.0)),
        (
            json!({"greater_than": {"lower": 1.0}}),
            "shifted_log_greater_than",
            math::ln(3.0),
        ),
        (
            json!({"less_than": {"upper": 9.0}}),
            "reflected_log_less_than",
            math::ln(5.0),
        ),
        (
            json!({"bounded": {"lower": 0.0, "upper": 8.0}}),
            "scaled_logit_bounded",
            0.0,
        ),
    ] {
        let mut model = model(&[("CL", "log_CL")]);
        model["scientific_model"]["parameters"][0]["domain"] = domain;
        let axis = explore(&model, parameter("log_CL"))
            .unwrap()
            .report
            .axes
            .remove(0);
        assert_eq!(axis.chart, chart);
        assert!(
            (axis.anchor_value - anchor).abs() < 1e-12,
            "{chart}: {}",
            axis.anchor_value
        );
    }
    let variance = json!({"kind": "variance", "effect": "ETA_CL"});
    let axis = explore(&model(&[]), variance)
        .unwrap()
        .report
        .axes
        .remove(0);
    assert_eq!(axis.chart, "spd_log_cholesky");
    assert!((axis.anchor_value - 0.5 * math::ln(0.09)).abs() < 1e-12);
}

#[test]
fn a_label_is_refused_before_any_point_with_every_identity_it_could_mean() {
    let mut twice = model(&[("V", "log_CL")]);
    twice["scientific_model"]["parameters"][1]["domain"] = json!("real");
    let said = explore(&twice, json!("log_CL")).unwrap_err();
    for id in ["CL", "log_CL"] {
        let form = format!(r#"{{"kind":"parameter","id":"{id}"}}"#);
        assert!(said.contains(&form), "{said}");
    }
}
