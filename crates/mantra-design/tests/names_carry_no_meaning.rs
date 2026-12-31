//! What a parameter or an effect is called changes no number of a design report (issues #507,
//! #509): the same study under other ids gives the same recovery, and a scale is the declared
//! domain's, never read from a name.

use std::path::{Path, PathBuf};

use mantra_data::CanonicalEventDocument;
use mantra_design::sampling::{
    run_experimental_design, ExperimentalDesignReport, ExperimentalDesignRequest,
    ParameterRecovery, EXPERIMENTAL_DESIGN_REQUEST_SCHEMA,
    EXPERIMENTAL_DESIGN_REQUEST_SCHEMA_V1ALPHA2,
};
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::math::{exp, ln};
use serde_json::{json, Value};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../validation/design_sampling/fixtures")
}

/// `document` with every string that is one of `names`' first members replaced by its second.
fn renamed(document: &Value, names: &[(&str, &str)]) -> Value {
    match document {
        Value::String(s) => {
            let new = names.iter().find(|(old, _)| old == s).map(|(_, new)| *new);
            json!(new.unwrap_or(s))
        }
        Value::Array(items) => items.iter().map(|v| renamed(v, names)).collect(),
        Value::Object(map) => {
            let entry = |(k, v): (&String, &Value)| (k.clone(), renamed(v, names));
            Value::Object(map.iter().map(entry).collect())
        }
        other => other.clone(),
    }
}

/// The oral model with its clearance on `domain`.
fn model(domain: Value) -> Value {
    let text = std::fs::read_to_string(fixtures().join("oral.model.json")).unwrap();
    let mut model: Value = serde_json::from_str(&text).unwrap();
    model["scientific_model"]["parameters"][0]["domain"] = domain;
    model
}

/// Six subjects at 2, 6 and 12 h, simulated and refitted three times from a start 10% away.
fn request() -> Value {
    json!({
        "schema_version": EXPERIMENTAL_DESIGN_REQUEST_SCHEMA,
        "information": {
            "operator": {"kind": "individual_expected_fim_at_eta_zero", "step": 1e-6},
            "local_point": {"coordinates": [
                {"target": {"kind": "parameter", "id": "Ka"}, "natural_value": 1.2},
                {"target": {"kind": "parameter", "id": "CL"}, "natural_value": 4.0},
                {"target": {"kind": "parameter", "id": "V"}, "natural_value": 20.0}]}},
        "design": {"horizon": {"start": 0.0, "end": 24.0},
                   "groups": [{"id": "g", "subjects": ["subject-1"], "size": 6, "samples": [
                       {"id": "a", "time": 2.0}, {"id": "b", "time": 6.0},
                       {"id": "c", "time": 12.0}]}]},
        "search": {"mode": {"kind": "evaluate_only", "designs": []}, "starts": 1, "seed": 7,
                   "max_iterations": 60, "gradient_tolerance": 1e-6, "start_spread": 1.0,
                   "comparators": {"grid_points": 0, "grid_limit": 1, "euclidean": false}},
        "simulation_estimation": {"replicates": 3, "seed": 5, "start_multiplier": 1.1,
                                  "max_iterations": 40, "level": 0.95, "parameters": "all"},
    })
}

fn run(model: Value, request: Value) -> Result<ExperimentalDesignReport, String> {
    let package: ModelPackage = serde_json::from_value(model).map_err(|e| e.to_string())?;
    let events = std::fs::read_to_string(fixtures().join("oral.events.json")).unwrap();
    let mut template: CanonicalEventDocument = serde_json::from_str(&events).unwrap();
    template.records.retain(|r| r.subject.0 == "subject-1");
    let request: ExperimentalDesignRequest =
        serde_json::from_value(request).map_err(|e| e.to_string())?;
    run_experimental_design(&package, &template, &request, &RuntimePolicy::default())
        .map_err(|e| e.to_string())
}

/// A summary without what it is called.
fn numbers(summary: &ParameterRecovery) -> Value {
    let mut value = serde_json::to_value(summary).unwrap();
    let fields = value.as_object_mut().unwrap();
    fields.remove("parameter");
    fields.remove("target");
    value
}

const MISLEADING: [(&str, &str); 5] = [
    ("CL", "omega_log_cholesky_0_0"),
    ("V", "log_CL"),
    ("Ka", "logit_V"),
    ("SIGMA_ADD", "ETA_CL"),
    ("ETA_CL", "CL"),
];

const NEUTRAL: [(&str, &str); 5] = [
    ("CL", "a"),
    ("V", "b"),
    ("Ka", "c"),
    ("SIGMA_ADD", "d"),
    ("ETA_CL", "e"),
];

/// Neutral and misleading ids give every summary, flag and count of the plain ones. The names are
/// swapped among the model's own (the effect takes the clearance's old name), so a reader that
/// looked one up by its spelling would find another quantity.
#[test]
fn a_study_under_other_names_recovers_the_same_numbers() {
    let plain = run(model(json!("positive")), request()).unwrap();
    let expected = &plain.simulation_estimation.as_ref().unwrap().designs[0];
    assert!(expected.denominators.converged > 0);
    let scales: Vec<&str> = expected.summaries.iter().map(|s| &s.scale[..]).collect();
    assert_eq!(scales, ["log", "log", "log", "log", "log_cholesky"]);
    for names in [NEUTRAL, MISLEADING] {
        let report = run(
            renamed(&model(json!("positive")), &names),
            renamed(&request(), &names),
        )
        .unwrap();
        assert_eq!(report.baseline.value, plain.baseline.value);
        let got = &report.simulation_estimation.as_ref().unwrap().designs[0];
        assert_eq!(got.denominators, expected.denominators);
        for (a, b) in got.summaries.iter().zip(&expected.summaries) {
            assert_eq!(numbers(a), numbers(b), "{} as {}", b.parameter, a.parameter);
        }
        for (a, b) in got.replicates.iter().zip(&expected.replicates) {
            assert_eq!(a.estimates, b.estimates);
            assert_eq!(a.boundary, b.boundary);
        }
    }
}

/// Issue #509: a clearance estimated on its own scale has no log-scale summary because it is
/// called `log_CL`.
#[test]
fn a_real_parameter_called_log_cl_is_not_on_a_log_scale() {
    let names = [("CL", "log_CL")];
    let plain = run(model(json!("real")), request()).unwrap();
    let report = run(
        renamed(&model(json!("real")), &names),
        renamed(&request(), &names),
    )
    .unwrap();
    let first = |r: &ExperimentalDesignReport| {
        r.simulation_estimation.as_ref().unwrap().designs[0].summaries[0].clone()
    };
    let (plain, called_log) = (first(&plain), first(&report));
    assert!(called_log.converged_only.count > 0);
    assert_eq!(called_log.parameter, "log_CL");
    assert_eq!(called_log.scale, "chart");
    assert_eq!(called_log.relative_bias, None);
    assert_eq!(called_log.median_relative_bias, None);
    assert_eq!(numbers(&called_log), numbers(&plain));
}

/// A shifted and a reflected log are read through their own inverse: `exp(error) - 1`, a plain
/// log's, would be the relative error of the distance to the bound.
#[test]
fn relative_bias_is_read_through_the_declared_domain() {
    let greater = json!({"greater_than": {"lower": 1.0}});
    let less = json!({"less_than": {"upper": 9.0}});
    type Natural = fn(f64) -> f64;
    let cases: [(Value, &str, Natural); 3] = [
        (json!("positive"), "log", |c| exp(c)),
        (greater, "log_shifted", |c| 1.0 + exp(c)),
        (less, "log_reflected", |c| 9.0 - exp(c)),
    ];
    for (domain, scale, natural) in cases {
        let report = run(model(domain), request()).unwrap();
        let design = &report.simulation_estimation.as_ref().unwrap().designs[0];
        let summary = &design.summaries[0];
        assert_eq!(summary.scale, scale);
        let mut errors: Vec<f64> = design
            .replicates
            .iter()
            .filter(|r| r.decision.is_none() && r.message.is_none() && r.fit_se.is_some())
            .map(|r| natural(r.estimates.as_ref().unwrap()[0]) / 4.0 - 1.0)
            .collect();
        assert_eq!(errors.len(), 3, "{scale}");
        let mean = errors.iter().sum::<f64>() / 3.0;
        errors.sort_by(f64::total_cmp);
        let close = |a: f64, b: f64| (a - b).abs() < 1e-12;
        assert!(close(summary.relative_bias.unwrap(), mean), "{scale}");
        assert!(
            close(summary.median_relative_bias.unwrap(), errors[1]),
            "{scale}"
        );
        // The shortcut a plain log allows is wrong for the other two.
        let shortcut = exp(summary.converged_only.bias.unwrap()) - 1.0;
        if scale != "log" {
            assert!(
                (ln(1.0 + shortcut) - ln(1.0 + mean)).abs() > 1e-6,
                "{scale}"
            );
        }
    }
}

/// A request of the version whose coordinates were labels is told what to write; the version alone
/// is no refusal.
#[test]
fn a_label_is_refused_with_the_typed_form() {
    let mut old = request();
    old["schema_version"] = json!(EXPERIMENTAL_DESIGN_REQUEST_SCHEMA_V1ALPHA2);
    old["simulation_estimation"] = Value::Null;
    assert!(run(model(json!("positive")), old.clone()).is_ok());
    old["information"]["local_point"]["coordinates"][1] =
        json!({"label": "log_CL", "natural_value": 4.0});
    let error = run(model(json!("positive")), old).unwrap_err();
    assert!(
        error.contains(r#"write {"kind":"parameter","id":"CL"}"#),
        "{error}"
    );
}
