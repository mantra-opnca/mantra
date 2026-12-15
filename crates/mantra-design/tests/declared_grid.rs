//! A declared grid (issue #361): an `enumerate` request that asks for it writes the axes its
//! candidates span, each candidate's assignment is the value at its grid coordinates, a banded
//! decision has one axis per band, a separable enumeration refuses it by name, and a request that
//! does not ask writes the report it always did. A tensor-grid `scan` declares its grid the same
//! way (issue #372), and a Sobol' scan refuses it by name.

use mantra_data::CanonicalEventDocument;
use mantra_design::{run_decision, DecisionReport, DecisionRequest, DECISION_GRID_ORDER};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::{json, Value};

fn root() -> String {
    format!(
        "{}/../../validation/decision/fixtures",
        env!("CARGO_MANIFEST_DIR")
    )
}

fn document() -> CanonicalEventDocument {
    mantra_data::load_event_document(
        &std::fs::read(format!("{}/decision_oral.events.json", root())).unwrap(),
    )
    .unwrap()
    .document
}

fn run(request: Value) -> mantra_types::Result<DecisionReport> {
    let package =
        load_model_package(&std::fs::read(format!("{}/decision_oral.model.json", root())).unwrap())
            .unwrap()
            .package;
    let hash = package.semantic_hash().unwrap();
    let request: DecisionRequest = serde_json::from_value(request).unwrap();
    run_decision(
        &package.compile().unwrap(),
        &document(),
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
}

/// A dose amount by a dosing interval by the second group's amount: a 3 x 2 x 2 product.
fn request(strategy: Value) -> Value {
    json!({
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [
            {"id": "dose", "kind": "event_amount",
             "selector": {"kind": "dose_tag", "tag": "GROUP", "level": "LIGHT"},
             "domain": {"kind": "discrete", "values": [25.0, 50.0, 100.0]}, "unit": "mg"},
            {"id": "interval", "kind": "dose_interval",
             "selector": {"kind": "dose_tag", "tag": "GROUP", "level": "LIGHT"},
             "domain": {"kind": "discrete", "values": [8.0, 12.0]}, "unit": "h"},
            {"id": "heavy", "kind": "event_amount",
             "selector": {"kind": "dose_tag", "tag": "GROUP", "level": "HEAVY"},
             "domain": {"kind": "discrete", "values": [50.0, 200.0]}, "unit": "mg"}
        ],
        "criteria": [{"id": "auc", "role": "objective",
            "statistic": {"kind": "target_loss",
                "metric": {"target": {"endpoint": "DV"},
                           "trajectory": {"kind": "continuous_prediction",
                                          "window": {"start": 0.0, "end": 24.0},
                                          "event_side": "after"},
                           "metric": {"kind": "integral"}},
                "error": "log_ratio", "target": 12.0, "reduction": "rmse"}}],
        "strategy": strategy
    })
}

#[test]
fn every_candidate_is_the_value_at_its_declared_grid_coordinates() {
    let report = run(request(json!({"kind": "enumerate", "declare_grid": true}))).unwrap();
    let grid = report.grid.as_ref().expect("a declared grid");
    assert_eq!(grid.order, DECISION_GRID_ORDER);
    let axes: Vec<(&str, usize, usize, Option<&str>)> = grid
        .axes
        .iter()
        .map(|a| {
            (
                a.decision.as_str(),
                a.slot,
                a.values.len(),
                a.unit.as_deref(),
            )
        })
        .collect();
    assert_eq!(
        axes,
        [
            ("dose", 0, 3, Some("mg")),
            ("interval", 0, 2, Some("h")),
            ("heavy", 0, 2, Some("mg"))
        ]
    );
    assert_eq!(report.candidates.len(), 12);
    for candidate in &report.candidates {
        let at = grid.coordinates(candidate.index);
        for (axis, k) in grid.axes.iter().zip(&at) {
            assert_eq!(
                candidate.assignment[&axis.decision][axis.slot], axis.values[*k],
                "candidate {} on {}",
                candidate.index, axis.decision
            );
        }
    }
    // The last axis is fastest: candidates 0 and 1 differ only in `heavy`.
    assert_eq!(grid.coordinates(0), [0, 0, 0]);
    assert_eq!(grid.coordinates(1), [0, 0, 1]);
    assert_eq!(grid.coordinates(11), [2, 1, 1]);
    // The flag is written in the report's request, and nothing else moves.
    let plain = run(request(json!({"kind": "enumerate"}))).unwrap();
    assert!(plain.grid.is_none());
    assert_eq!(plain.candidates, report.candidates);
    let text = serde_json::to_string(&plain).unwrap();
    assert!(!text.contains("declare_grid") && !text.contains("\"grid\""));
}

#[test]
fn a_banded_decision_has_an_axis_per_band() {
    let mut banded = request(json!({"kind": "enumerate", "declare_grid": true}));
    banded["decisions"] = json!([{
        "id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
        "domain": {"kind": "discrete", "values": [25.0, 100.0]}, "unit": "mg",
        "bands": {"covariate": "WT", "cutpoints": [20.0]}
    }]);
    let report = run(banded).unwrap();
    let grid = report.grid.unwrap();
    let slots: Vec<(String, usize)> = grid
        .axes
        .iter()
        .map(|a| (a.decision.clone(), a.slot))
        .collect();
    assert_eq!(slots, [("dose".into(), 0), ("dose".into(), 1)]);
    for candidate in &report.candidates {
        let at = grid.coordinates(candidate.index);
        assert_eq!(
            candidate.assignment["dose"],
            vec![grid.axes[0].values[at[0]], grid.axes[1].values[at[1]]]
        );
    }
}

#[test]
fn a_separable_enumeration_refuses_a_declared_grid_by_name() {
    let error = run(request(
        json!({"kind": "enumerate", "separable": true, "declare_grid": true}),
    ))
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("`declare_grid` writes the candidates' grid, and a `separable` enumeration has per-band tables instead"),
        "{error}"
    );
}

/// A continuous dose scanned at four nodes by a discrete interval and second amount (issue #372).
/// Fails under: continuous axes listed before the discrete ones (the scan's outer product), a node
/// computed by another expression than the scan's (an assignment off its axis value by a bit), or
/// a flag that moves the candidates.
#[test]
fn a_tensor_grid_scan_declares_the_grid_its_candidates_span() {
    let mut scanned = request(json!({"kind": "scan", "points_per_axis": 4, "declare_grid": true}));
    scanned["decisions"][0]["domain"] =
        json!({"kind": "continuous", "lower": 20.0, "upper": 110.0});
    // The interval is listed between the scanned dose and the second amount on purpose.
    let report = run(scanned.clone()).unwrap();
    let grid = report.grid.as_ref().expect("a declared grid");
    assert_eq!(grid.order, DECISION_GRID_ORDER);
    let axes: Vec<(&str, Vec<f64>)> = grid
        .axes
        .iter()
        .map(|a| (a.decision.as_str(), a.values.clone()))
        .collect();
    assert_eq!(
        axes,
        [
            ("interval", vec![8.0, 12.0]),
            ("heavy", vec![50.0, 200.0]),
            ("dose", vec![20.0, 50.0, 80.0, 110.0]),
        ]
    );
    assert_eq!(report.candidates.len(), 16);
    for candidate in &report.candidates {
        let at = grid.coordinates(candidate.index);
        for (axis, k) in grid.axes.iter().zip(&at) {
            assert_eq!(
                candidate.assignment[&axis.decision][axis.slot].to_bits(),
                axis.values[*k].to_bits(),
                "candidate {} on {}",
                candidate.index,
                axis.decision
            );
        }
    }
    scanned["strategy"] = json!({"kind": "scan", "points_per_axis": 4});
    let plain = run(scanned.clone()).unwrap();
    assert!(plain.grid.is_none());
    assert_eq!(plain.candidates, report.candidates);
    assert!(!serde_json::to_string(&plain)
        .unwrap()
        .contains("declare_grid"));

    scanned["strategy"] = json!({"kind": "scan", "declare_grid": true,
        "scrambled_sobol": {"log2_points": 3, "seed": 1}});
    let error = run(scanned).unwrap_err().to_string();
    assert!(
        error.contains(
            "a `scrambled_sobol` scan's points are not a grid: declare `points_per_axis`"
        ),
        "{error}"
    );
}
