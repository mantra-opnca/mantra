//! Fixtures of the covariate-search tests (issue #318): a small synthetic population whose
//! covariates each test declares, and the simple model's scientific model. No fit is needed: the
//! dictionary reads only the model's declarations and the events' covariates.

#![allow(dead_code)]

use std::path::PathBuf;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_model::{load_model_package, ScientificModel};
use serde_json::{json, Value};

/// A declared time-invariant covariate and each subject's value (`None`: a record carrying the
/// declared missing state `not_recorded`).
pub struct Covariate {
    pub id: &'static str,
    pub value: Value,
    pub values: Vec<Option<Value>>,
}

/// A numeric covariate; a positive `lower` bound gives it the log chart by default.
pub fn numeric(id: &'static str, lower: Option<f64>, values: &[Option<f64>]) -> Covariate {
    Covariate {
        id,
        value: match lower {
            Some(lower) => json!({"type": "numeric", "unit": "kg", "lower": lower}),
            None => json!({"type": "numeric", "unit": "1"}),
        },
        values: values.iter().map(|v| v.map(|x| json!(x))).collect(),
    }
}

pub fn categorical(id: &'static str, levels: &[&str], values: &[Option<&str>]) -> Covariate {
    Covariate {
        id,
        value: json!({"type": "categorical", "levels": levels}),
        values: values.iter().map(|v| v.map(|x| json!(x))).collect(),
    }
}

/// Every value present.
pub fn all(values: &[f64]) -> Vec<Option<f64>> {
    values.iter().copied().map(Some).collect()
}

pub fn subjects(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("s{i}")).collect()
}

/// `n` subjects (`s0`, `s1`, ...), each with one dose, one observation, the covariates' records
/// and, per series, two numeric records at different times (`value` then `1.1 value`).
pub fn population(
    n: usize,
    covariates: &[Covariate],
    series: &[(&str, &[f64])],
) -> SegmentedPopulation {
    let mut records: Vec<Value> = Vec::new();
    let mut push = |mut record: Value| {
        record["source_row"] = json!(records.len());
        records.push(record);
    };
    for s in 0..n {
        let subject = format!("s{s}");
        push(
            json!({"subject": subject, "time": 0.0, "order": 0, "kind": "dose",
                   "administration": "iv", "amount": 100.0}),
        );
        for covariate in covariates {
            let mut record = json!({"subject": subject, "time": 0.0, "kind": "covariate_value",
                                    "covariate": covariate.id});
            match &covariate.values[s] {
                Some(value) => record["value"] = value.clone(),
                None => record["missing"] = json!("not_recorded"),
            }
            push(record);
        }
        for (id, values) in series {
            for (time, factor) in [(0.5, 1.0), (5.0, 1.1)] {
                push(
                    json!({"subject": subject, "time": time, "kind": "series_event",
                           "series": id, "value": values[s] * factor}),
                );
            }
        }
        push(json!({"subject": subject, "time": 1.0, "kind": "observation", "value": 1.0}));
    }
    let declared: Vec<Value> = covariates
        .iter()
        .map(|c| {
            let missingness = if c.values.iter().any(Option::is_none) {
                json!({"policy": "explicit_states", "states": ["not_recorded"]})
            } else {
                json!({"policy": "forbidden"})
            };
            json!({"id": c.id, "value": c.value, "missingness": missingness})
        })
        .collect();
    let declared_series: Vec<Value> = series
        .iter()
        .map(|(id, _)| {
            json!({"id": id, "value": {"type": "numeric", "unit": "1"},
                   "missingness": {"policy": "forbidden"}})
        })
        .collect();
    let document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": declared,
        "series": declared_series,
        "records": records,
    });
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

/// The simple one-compartment model: individual parameters `CL_i`, `V_i` and `Ka_i`, none under a
/// `bounded_variability` declaration.
pub fn model() -> ScientificModel {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../validation/basic/fixtures/simple_initial.model.json");
    load_model_package(&std::fs::read(path).unwrap())
        .unwrap()
        .package
        .scientific_model
}
