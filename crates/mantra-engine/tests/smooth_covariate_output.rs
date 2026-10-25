//! An endpoint that observes a declared output (issue #34) may read a `Smooth`-imputed series
//! covariate, through an individual parameter: a concentration `A / V_i` with `V_i` a function of
//! body weight. Its value at the record's time has to be in the map the output is evaluated on,
//! which only the right-hand side's closures used to fill (the evaluation failed with "unresolved
//! fixed parameter or covariate"). A weight series that holds one value gives exactly the
//! predictions of that weight as a time-invariant covariate.

use mantra_data::{compile_event_document, load_event_document};
use mantra_engine::{evaluate_population, simulate_subject_predictions};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::{json, Value};

const SMOOTH: &[u8] = include_bytes!(
    "../../../validation/frem/longitudinal/fixtures/weight_pk/pk_interpolated.model.json"
);
const CONSTANT: &[u8] =
    include_bytes!("../../../validation/frem/longitudinal/fixtures/weight_pk/pk.model.json");

fn events(series: bool) -> Value {
    let mut records = vec![];
    let mut row = 0;
    let mut push = |mut record: Value| {
        record["source_row"] = json!(row);
        row += 1;
        records.push(record);
    };
    if series {
        for time in [0.0, 24.0, 48.0, 72.0] {
            push(
                json!({"subject": "N1", "time": time, "order": -2, "kind": "series_event",
                        "series": "BW", "value": 3.4}),
            );
        }
    } else {
        push(
            json!({"subject": "N1", "time": 0.0, "order": -2, "kind": "covariate_value",
                    "covariate": "BW", "value": 3.4}),
        );
    }
    for k in 0..3 {
        push(
            json!({"subject": "N1", "time": 24.0 * k as f64, "order": 0, "kind": "dose",
                    "administration": "iv", "amount": 40.0, "rate": 80.0, "duration": 0.5}),
        );
    }
    for time in [1.0, 6.0, 30.0, 51.0, 70.0] {
        push(
            json!({"subject": "N1", "time": time, "order": null, "kind": "observation",
                    "endpoint": "CONC", "value": 4.0}),
        );
    }
    let declaration = json!([{"id": "BW", "value": {"type": "numeric", "unit": "kg", "lower": 0.0},
                              "missingness": {"policy": "forbidden"}}]);
    let mut document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    document[if series { "series" } else { "covariates" }] = declaration;
    document
}

#[test]
fn an_output_reads_a_smooth_covariate_at_the_record_s_time() {
    let mut predictions = Vec::new();
    for (model, series) in [(SMOOTH, true), (CONSTANT, false)] {
        let document = serde_json::to_vec(&events(series)).unwrap();
        let population =
            compile_event_document(&load_event_document(&document).unwrap().document).unwrap();
        let plan = mantra_engine::covariates::bind_series_backed_covariates(
            load_model_package(model)
                .unwrap()
                .package
                .compile()
                .unwrap(),
            &population.declarations,
        )
        .unwrap();
        evaluate_population(&plan, &population, &RuntimePolicy::default()).unwrap();
        let values: Vec<f64> = simulate_subject_predictions(
            &plan,
            &population.subjects[0],
            &[0.1, -0.05],
            Default::default(),
        )
        .unwrap()
        .iter()
        .map(|p| p.prediction)
        .collect();
        predictions.push(values);
    }
    assert_eq!(predictions[0].len(), 5);
    for (smooth, constant) in predictions[0].iter().zip(&predictions[1]) {
        assert!(
            (smooth - constant).abs() <= 1e-6 * constant.abs(),
            "{smooth} {constant}"
        );
    }
}
