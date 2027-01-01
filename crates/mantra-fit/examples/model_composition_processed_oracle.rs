//! Issue #317 evidence: processed composition endpoints, beyond the flatten oracle's monolith
//! comparison (section 3).
//!
//! For each processed composition (`validation/model_composition/fixtures/*.composition.json`
//! with a `processed` node) this writes, for the scipy oracle
//! (`validation/scripts/model_composition_processed_oracle.py`) to recompute independently:
//!
//! - the processed value of every subject at the typical effects and at one fixed nonzero
//!   vector, read through a probe endpoint on the flattened model, with its first-order
//!   derivatives in the effects;
//! - every prediction of the first subject at both points;
//!
//! and, computed here:
//!
//! - the windowed AUC against an independent construction of the same estimand (a monolith
//!   integrating the concentration with `#303` clocks, no processed value): objective and
//!   per-subject conditional NLL;
//! - the cumulative control: the `v1alpha1` composition's AUC state (cumulative from zero) and
//!   the windowed value on the same doses, along a time grid;
//! - agreement with a `mantra metrics` report on the same window;
//! - the population objective at one thread and at many, bit for bit.
//!
//! Every commit (`just validation`), about a minute. Writes
//! `validation/model_composition/reports/processed_oracle.json`.

use std::collections::BTreeMap;

use mantra_data::{compile_event_document, CanonicalEventDocument, SegmentedPopulation};
use mantra_engine::derived_metrics::{
    compute_derived_metrics, DerivedMetricRequest, EndpointTarget, EventSide, MetricKind,
    MetricSpec, NumericsPolicy, PopulationSpec, TrajectorySpec, Window,
    DERIVED_METRIC_REQUEST_SCHEMA,
};
use mantra_engine::{
    conditional_nll, evaluate_population, simulate_subject, simulate_subject_with_sensitivities,
};
use mantra_model::composition::document::ModelComposition;
use mantra_model::composition::flatten::flatten;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, ModelPackage, RuntimePolicy,
};
use mantra_types::{math, SemanticId};
use serde_json::{json, Value};

const FIXTURES: &str = "validation/model_composition/fixtures";
const REPORTS: &str = "validation/model_composition/reports";

/// Composition, processed node id.
const CASES: [(&str, &str); 5] = [
    ("auc_window_driven", "AUC24"),
    ("cmax_driven", "CMAX1"),
    ("cavg_ss_driven", "CAVGSS"),
    ("biomarker_duration_er", "TBELOW"),
    // Both window edges move with the model's dose lag.
    ("lagged_auc_driven", "AUC24L"),
];

fn read(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn package(path: &str) -> ModelPackage {
    load_model_package(&std::fs::read(path).unwrap())
        .unwrap()
        .package
}

fn flattened(name: &str) -> ModelPackage {
    let composition: ModelComposition =
        serde_json::from_value(read(&format!("{FIXTURES}/{name}.composition.json"))).unwrap();
    let packages: BTreeMap<String, ModelPackage> = composition
        .children
        .iter()
        .map(|c| (c.namespace.clone(), package(c.source.as_ref().unwrap())))
        .collect();
    flatten(&composition, &packages).unwrap().package
}

/// The events with each endpoint rebound to the flattened name ending in it.
fn rebound(events: &Value, package: &ModelPackage) -> Value {
    let names: Vec<String> = package
        .scientific_model
        .endpoints
        .iter()
        .map(|e| e.id.0.clone())
        .collect();
    let mut events = events.clone();
    for record in events["records"].as_array_mut().unwrap() {
        if let Some(endpoint) = record.get("endpoint").and_then(Value::as_str) {
            let found: Vec<&String> = names
                .iter()
                .filter(|n| n.rsplit_once('.').map(|(_, id)| id) == Some(endpoint))
                .collect();
            assert_eq!(found.len(), 1, "{endpoint}");
            record["endpoint"] = json!(found[0]);
        }
    }
    events
}

fn population(events: &Value) -> SegmentedPopulation {
    let document: CanonicalEventDocument = serde_json::from_value(events.clone()).unwrap();
    compile_event_document(&document).unwrap()
}

/// The flattened package with a probe endpoint reading the processed value's output port.
fn probed(package: &ModelPackage, id: &str, unit: &Value) -> ExecutableModelPlan {
    let mut value = serde_json::to_value(package).unwrap();
    let model = &mut value["scientific_model"];
    let component = model["components"][0]["id"].clone();
    model["parameters"].as_array_mut().unwrap().push(json!({
        "id": "__probe_sigma", "value": 1.0, "unit": unit, "domain": "positive",
        "role": "residual"}));
    model["endpoints"].as_array_mut().unwrap().push(json!({
        "id": "__probe", "component": component,
        "prediction": {"output": {"id": format!("processing.{id}")}},
        "likelihood": {"kind": "additive_normal", "sigma_add": "__probe_sigma"}}));
    load_model_package(&serde_json::to_vec(&value).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// One subject's records with a probe of the processed value after every other record.
fn with_probe(events: &Value, subject: &str) -> Value {
    let mut events = events.clone();
    let records = events["records"].as_array_mut().unwrap();
    records.retain(|r| r["subject"] == subject);
    let last = records
        .iter()
        .map(|r| r["time"].as_f64().unwrap())
        .fold(0.0_f64, f64::max);
    let row = records.len();
    records.push(
        json!({"subject": subject, "time": last + 1.0, "kind": "observation",
                        "value": 0.0, "endpoint": "__probe", "source_row": row + 100_000}),
    );
    events
}

fn eta_point(plan: &ExecutableModelPlan) -> Vec<f64> {
    (0..plan.eta_dimension())
        .map(|k| 0.1 * math::sin(1.0 + k as f64))
        .collect()
}

fn case(name: &str, id: &str) -> Value {
    let package = flattened(name);
    let events = rebound(&read(&format!("{FIXTURES}/{name}.events.json")), &package);
    let unit = package
        .scientific_model
        .processed_values
        .iter()
        .find(|v| v.id.0 == format!("processing.{id}"))
        .map(|v| json!(v.unit))
        .unwrap();
    let plan = probed(&package, id, &unit);
    let policy = GenericOdeSolverPolicy::default();
    let point = eta_point(&plan);
    let eta_ids: Vec<String> = plan.eta_ids.iter().map(|e| e.0.clone()).collect();
    let subjects: Vec<String> = population(&events)
        .subjects
        .iter()
        .map(|s| s.subject.0.clone())
        .collect();
    let mut values = Vec::new();
    for subject in &subjects {
        let probe = population(&with_probe(&events, subject)).subjects.remove(0);
        let at = |eta: &[f64]| {
            simulate_subject(&plan, &probe, eta, policy)
                .unwrap()
                .last()
                .unwrap()
                .prediction
        };
        let typical = at(&vec![0.0; point.len()]);
        let moved = at(&point);
        let derivatives = simulate_subject_with_sensitivities(&plan, &probe, &point, policy)
            .unwrap()
            .last()
            .unwrap()
            .eta_derivatives
            .clone();
        values.push(
            json!({"subject": subject, "typical": typical, "at_point": moved,
                           "eta_derivatives": derivatives}),
        );
    }
    // The first subject's value and slope along a sweep of the first random effect.
    let first_probe = population(&with_probe(&events, &subjects[0]))
        .subjects
        .remove(0);
    let sweep: Vec<Value> = (-5..=5)
        .map(|k| {
            let mut eta = vec![0.0; point.len()];
            eta[0] = 0.1 * f64::from(k);
            let row = simulate_subject_with_sensitivities(&plan, &first_probe, &eta, policy)
                .unwrap()
                .pop()
                .unwrap();
            json!({"eta": eta[0], "value": row.prediction.prediction,
                   "slope": row.eta_derivatives[0]})
        })
        .collect();
    // Every prediction of the first subject.
    let first = population(&events).subjects.remove(0);
    let base = package.compile().unwrap();
    let predictions = |eta: &[f64]| -> Vec<Value> {
        simulate_subject(&base, &first, eta, policy)
            .unwrap()
            .iter()
            .map(|p| {
                json!({"time": p.time, "endpoint": base.endpoints[p.endpoint].id.0,
                            "prediction": p.prediction})
            })
            .collect()
    };
    // The population objective at one thread and at many.
    let population_all = population(&events);
    let objective = |threads: usize| {
        let runtime = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        evaluate_population(&base, &population_all, &runtime)
            .unwrap()
            .objective
            .unwrap()
    };
    let (one, many) = (objective(1), objective(8));
    json!({
        "composition": name,
        "processed": format!("processing.{id}"),
        "unit": unit,
        "eta_ids": eta_ids,
        "eta_point": point,
        "values": values,
        "sweep": sweep,
        "first_subject": {"typical": predictions(&vec![0.0; point.len()]),
                          "at_point": predictions(&point)},
        "objective": {"one_thread": one, "eight_threads": many,
                      "bitwise_equal": one.to_bits() == many.to_bits()},
    })
}

/// The windowed AUC against the clock-written monolith that integrates it as an ordinary state.
fn clock_comparison() -> Value {
    let package = flattened("auc_window_driven");
    let events = rebound(
        &read(&format!("{FIXTURES}/auc_window_driven.events.json")),
        &package,
    );
    let flat = package.compile().unwrap();
    let clock = load_model_package(
        &std::fs::read(format!(
            "{FIXTURES}/auc_window_driven_clock_monolith.model.json"
        ))
        .unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap();
    let population = population(&events);
    let runtime = RuntimePolicy::default();
    let objective = |plan: &ExecutableModelPlan| {
        evaluate_population(plan, &population, &runtime)
            .unwrap()
            .objective
            .unwrap()
    };
    let point = eta_point(&flat);
    let mut nll_gap: f64 = 0.0;
    for subject in &population.subjects {
        let a = conditional_nll(&flat, subject, &point, GenericOdeSolverPolicy::default()).unwrap();
        let b =
            conditional_nll(&clock, subject, &point, GenericOdeSolverPolicy::default()).unwrap();
        nll_gap = nll_gap.max((a - b).abs() / a.abs().max(1.0));
    }
    let (a, b) = (objective(&flat), objective(&clock));
    json!({"processed_objective": a, "clock_objective": b,
           "objective_relative_gap": (a - b).abs() / a.abs().max(1.0),
           "max_conditional_nll_relative_gap": nll_gap})
}

/// The `v1alpha1` cumulative AUC and the windowed AUC on the same repeated doses, for the
/// typical first subject, along a grid: the control.
fn control() -> Value {
    let cumulative = package("validation/model_composition/flattened/auc_driven.model.json");
    let windowed = flattened("auc_window_driven");
    let events = read(&format!("{FIXTURES}/auc_window_driven.events.json"));
    let grid: Vec<f64> = (0..=96).map(f64::from).collect();
    let probe = |package: &ModelPackage, prediction: Value, unit: &str| {
        let mut value = serde_json::to_value(package).unwrap();
        let model = &mut value["scientific_model"];
        let component = model["components"][0]["id"].clone();
        model["parameters"].as_array_mut().unwrap().push(json!({
            "id": "__probe_sigma", "value": 1.0, "unit": {"symbol": unit},
            "domain": "positive", "role": "residual"}));
        model["endpoints"] = json!([{"id": "__probe", "component": component,
            "prediction": prediction,
            "likelihood": {"kind": "additive_normal", "sigma_add": "__probe_sigma"}}]);
        load_model_package(&serde_json::to_vec(&value).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    };
    let read_on_grid = |plan: &ExecutableModelPlan| -> Vec<f64> {
        let mut document = events.clone();
        let records = document["records"].as_array_mut().unwrap();
        records.retain(|r| r["subject"] == "S01" && r["kind"] == "dose");
        let rows = records.len();
        for (k, t) in grid.iter().enumerate() {
            records.push(json!({"subject": "S01", "time": t, "kind": "observation",
                                "value": 0.0, "endpoint": "__probe", "order": 2,
                                "source_row": rows + k}));
        }
        let subject = population(&document).subjects.remove(0);
        simulate_subject(
            plan,
            &subject,
            &vec![0.0; plan.eta_dimension()],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()
        .iter()
        .map(|p| p.prediction)
        .collect()
    };
    let cumulative_plan = probe(
        &cumulative,
        json!({"compartment": {"id": "processing.AUC"}}),
        "mg.h/L",
    );
    let guarded = json!({"output": {"id": "processing.AUC24"}});
    let mut windowed_value = serde_json::to_value(&windowed).unwrap();
    // Read the window's value where it is available and 0 before: the value the response reads.
    for output in windowed_value["scientific_model"]["interface"]["outputs"]
        .as_array_mut()
        .unwrap()
    {
        if output["id"] == "processing.AUC24" {
            output["expression"] = json!({"op": "select", "cmp": "gt",
                "lhs": {"op": "has_processed", "id": "processing.AUC24"},
                "rhs": {"op": "constant", "value": 0.5},
                "then": {"op": "processed", "id": "processing.AUC24"},
                "otherwise": {"op": "constant", "value": 0.0}});
        }
    }
    let windowed: ModelPackage = serde_json::from_value(windowed_value).unwrap();
    let windowed_plan = probe(&windowed, guarded, "mg.h/L");
    json!({"time": grid, "cumulative_auc": read_on_grid(&cumulative_plan),
           "window_auc": read_on_grid(&windowed_plan)})
}

/// The processed Cmax of the first dose interval against a `mantra metrics` report of the same
/// window on the flattened model's concentration endpoint, subject by subject (typical).
fn report_agreement() -> Value {
    let package = flattened("cmax_driven");
    let events = rebound(
        &read(&format!("{FIXTURES}/cmax_driven.events.json")),
        &package,
    );
    let unit = json!({"symbol": "mg/L"});
    let probe = probed(&package, "CMAX1", &unit);
    let base = package.compile().unwrap();
    let request = DerivedMetricRequest {
        frem_experiment: None,
        schema_version: DERIVED_METRIC_REQUEST_SCHEMA.into(),
        target: EndpointTarget {
            endpoint: SemanticId("pk.CONC".into()),
            scale: None,
        }
        .into(),
        trajectory: TrajectorySpec::ContinuousPrediction {
            window: Window {
                start: 0.0,
                end: 12.0,
            },
            event_side: Some(EventSide::After),
            end_event_side: Some(EventSide::Before),
        },
        series: Vec::new(),
        metrics: vec![MetricSpec::new("cmax", MetricKind::Maximum)],
        population: PopulationSpec::Typical,
        numerics: NumericsPolicy::default(),
        summary: None,
        regimen: None,
    };
    let population_all = population(&events);
    let report = compute_derived_metrics(
        &base,
        &population_all,
        &request,
        &RuntimePolicy::default(),
        "hash",
    )
    .unwrap();
    let mut rows = Vec::new();
    for (subject, result) in population_all.subjects.iter().zip(&report.results) {
        let probe_subject = population(&with_probe(&events, &subject.subject.0))
            .subjects
            .remove(0);
        let processed = simulate_subject(
            &probe,
            &probe_subject,
            &vec![0.0; probe.eta_dimension()],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()
        .last()
        .unwrap()
        .prediction;
        let reported = result.metrics[0].value.unwrap();
        rows.push(json!({"subject": subject.subject.0, "processed": processed,
                         "report": reported,
                         "relative_gap": (processed - reported).abs() / reported.abs()}));
    }
    json!(rows)
}

fn main() {
    let cases: Vec<Value> = CASES
        .iter()
        .map(|(name, id)| {
            eprintln!("{name}");
            case(name, id)
        })
        .collect();
    let report = json!({
        "issue": 317,
        "description": "Processed composition endpoints: values, derivatives and predictions for \
                        the scipy oracle, an independent clock-written AUC, the cumulative control, \
                        report agreement and thread invariance",
        "cases": cases,
        "clock_monolith": clock_comparison(),
        "control": control(),
        "report_agreement": report_agreement(),
    });
    std::fs::create_dir_all(REPORTS).unwrap();
    let path = format!("{REPORTS}/processed_oracle.json");
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {path}");
}
