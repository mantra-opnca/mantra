//! `mantra plot qsp-fit` (issue #329): every record state its own layer, the held-out protocol
//! prediction apart from the calibration records, the band an interval with its definition, a
//! panel per experiment and endpoint, and trajectories with no fit refused by name.

use mantra_plot::{Facet, Geom, SeriesRole};
use mantra_qsp::trajectories::Trajectories;
use serde_json::json;

fn view(fitted: bool) -> Trajectories {
    let record = |row: usize, experiment: &str, split: &str, role: &str, state: &str| {
        let mut r = json!({
            "row": row, "experiment": experiment, "replicate": "a", "endpoint": "Y",
            "time": 1.0 + row as f64, "split": split, "role": role, "state": state,
            "prediction": 2.0, "band": [1.0, 3.0]
        });
        if state == "observed" {
            r["observation"] = json!(2.5);
            r["residual"] = json!(0.5);
        }
        r
    };
    let mut value = json!({
        "schema_version": "mantra.qsp-trajectories/v1alpha1",
        "protocol": "p",
        "model_semantic_hash": "h",
        "protocol_digest": "d",
        "experiments": [
            {"id": "a", "condition": "c", "split": "calibration",
             "endpoints": [{"endpoint": "Y", "times": [0.0, 1.0, 2.0], "values": [0.0, 2.0, 1.0]},
                           {"endpoint": "Z", "times": [0.0, 1.0], "values": [0.0, 1.0]}]},
            {"id": "b", "condition": "c", "split": "validation",
             "endpoints": [{"endpoint": "Y", "times": [0.0, 1.0], "values": [0.0, 2.0]}]}
        ]
    });
    if fitted {
        value["fitted"] = json!({
            "objective_name": "DeterministicMechanisticLikelihood",
            "digests": {"model_semantic_hash": "h", "protocol": "d", "events_fingerprint": "e"},
            "residual_scale": "y - h",
            "band": {"level": 0.9, "method": "measurement_law_draws", "draws": 100, "seed": 1},
            "records": [
                record(0, "a", "calibration", "calibration", "observed"),
                record(1, "a", "calibration", "calibration", "missing"),
                record(2, "a", "calibration", "calibration", "excluded"),
                record(3, "b", "validation", "held_out_protocol_prediction", "observed"),
            ]
        });
    }
    serde_json::from_value(value).unwrap()
}

#[test]
fn every_record_state_is_its_own_layer_and_the_held_out_records_are_apart() {
    let figure = mantra_plot::qsp::fitted(&view(true)).unwrap();
    let layer = |name: &str| {
        figure
            .layers
            .iter()
            .find(|l| l.name == name)
            .unwrap_or_else(|| panic!("no layer {name}"))
    };
    assert_eq!(layer("fitted trajectory").geom, Geom::Line);
    assert_eq!(layer("observed (calibration)").role, SeriesRole::Observed);
    assert_eq!(
        layer("observed (held-out protocol prediction)").role,
        SeriesRole::ObservedStatistic
    );
    assert_eq!(
        layer("missing record (at its prediction)").role,
        SeriesRole::Missing
    );
    assert_eq!(
        layer("excluded record (at its prediction)").role,
        SeriesRole::Excluded
    );
    let band = layer("90% band under the measurement law");
    assert_eq!(band.geom, Geom::ErrorBar);
    assert!(band
        .interval
        .as_ref()
        .unwrap()
        .description
        .contains("100 keyed draws (seed 1)"));
    match figure.facet.as_ref().unwrap() {
        Facet::Wrap { variables, .. } => {
            let columns: Vec<&str> = variables.iter().map(|v| v.column.as_str()).collect();
            assert_eq!(columns, ["subject", "endpoint"]);
        }
        other => panic!("{other:?}"),
    }
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    assert!(figure
        .notes
        .iter()
        .any(|n| n.contains("DeterministicMechanisticLikelihood")));
}

#[test]
fn trajectories_with_no_fit_are_refused() {
    let refused = mantra_plot::qsp::fitted(&view(false)).unwrap_err();
    assert!(refused.contains("qsp simulate --fit"), "{refused}");
}
