//! Issue #237: the checks an MIE request carries alone. Each request below differs from the
//! committed typical request in one field, and each is refused naming what is wrong.

use mantra_evidence::mie_be::MieBeRequest;
use serde_json::{json, Value};

const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../validation/mie_bioequivalence/fixtures"
);

fn typical() -> Value {
    serde_json::from_slice(&std::fs::read(format!("{FIXTURES}/typical.mie-request.json")).unwrap())
        .unwrap()
}

fn refusal(request: &Value) -> String {
    let request: MieBeRequest = serde_json::from_value(request.clone()).unwrap();
    request.validate().unwrap_err().to_string()
}

#[test]
fn a_request_that_cannot_define_the_analysis_is_refused_by_name() {
    let base = typical();
    let parsed: MieBeRequest = serde_json::from_value(base.clone()).unwrap();
    parsed.validate().unwrap();
    let first_metric = base["metrics"][0].clone();
    let cases: Vec<(&str, &str, Value, &str)> = vec![
        (
            "schema",
            "/schema_version",
            json!("x"),
            "schema_version `x`",
        ),
        (
            "formulations",
            "/design/formulation/test",
            json!(0.0),
            "formulation levels are equal",
        ),
        (
            "periods",
            "/design/period/levels",
            json!([0.0, 0.0]),
            "two period levels are equal",
        ),
        (
            "reference period",
            "/design/period/reference",
            json!(7.0),
            "reference period is not one of",
        ),
        (
            "three sequences",
            "/design/sequence/levels/2",
            base["design"]["sequence"]["levels"][0].clone(),
            "two sequences, not 3",
        ),
        (
            "sequence values",
            "/design/sequence/levels/1/value",
            json!(0.0),
            "two sequence levels are equal",
        ),
        (
            "one formulation in a sequence",
            "/design/sequence/levels/0/order",
            json!(["test", "test"]),
            "same formulation in both periods",
        ),
        (
            "one order",
            "/design/sequence/levels/1/order",
            json!(["reference", "test"]),
            "same order of formulations",
        ),
        (
            "reference sequence",
            "/design/sequence/reference",
            json!(9.0),
            "reference sequence is not one of",
        ),
        (
            "shared covariate",
            "/design/period/covariate",
            json!("TRT"),
            "covariates must differ",
        ),
        (
            "no treatment effect",
            "/effects/treatment",
            json!([]),
            "no treatment effect",
        ),
        (
            "no absorption parameter",
            "/effects/absorption_parameters",
            json!([]),
            "no absorption parameter",
        ),
        (
            "no primary metric",
            "/metrics",
            json!([]),
            "no primary metric",
        ),
        (
            "a metric twice",
            "/metrics/1",
            first_metric.clone(),
            "is named twice",
        ),
        (
            "a series metric",
            "/metrics/0/metric/series",
            json!("conc"),
            "reads a declared series",
        ),
        (
            "an undefined metric",
            "/metrics/0/metric/kind",
            json!("minimum"),
            "v1 defines model Cmax",
        ),
        (
            "no virtual subject",
            "/target",
            json!({"kind": "population", "virtual_subjects": 0}),
            "at least one virtual subject",
        ),
        (
            "confidence level",
            "/interval/confidence_level",
            json!(1.0),
            "confidence level 1 is not in (0, 1)",
        ),
        (
            "limits",
            "/limits/upper",
            json!(0.9),
            "0 < lower < 1 < upper",
        ),
        (
            "Monte Carlo level",
            "/monte_carlo/level",
            json!(0.0),
            "Monte Carlo level",
        ),
        (
            "failure fraction",
            "/failures/max_failed_draw_fraction",
            json!(1.5),
            "max_failed_draw_fraction",
        ),
    ];
    for (name, pointer, value, expected) in cases {
        let mut request = base.clone();
        let (parent, key) = pointer.rsplit_once('/').unwrap();
        let target = request.pointer_mut(parent).unwrap();
        match target {
            Value::Array(items) => {
                let index: usize = key.parse().unwrap();
                if index < items.len() {
                    items[index] = value;
                } else {
                    items.push(value);
                }
            }
            Value::Object(fields) => {
                fields.insert(key.into(), value);
            }
            other => panic!("{name}: {parent} is {other}"),
        }
        let error = refusal(&request);
        assert!(error.contains(expected), "{name}: {error}");
    }
}
