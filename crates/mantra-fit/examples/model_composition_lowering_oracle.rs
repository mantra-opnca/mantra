//! Issue #34 evidence: every analytical structural component the repository's fixtures declare,
//! written as the `generic_ode` it solves (`mantra_model::composition::lower`), against the closed
//! form it came from.
//!
//! Each `v1alpha5` fixture whose component is not already a `generic_ode` is lowered. A lowering
//! that is refused is a row with its reason, never a dropped fixture. A lowered package is
//! evaluated on a design generated from its route table: one subject per dose shape the kernel
//! accepts, dosed twice, and one more subject whose first dose carries an event lag and
//! bioavailability. The observations are the closed form's own predictions, perturbed, so every
//! likelihood is evaluated where it is informative. At a fixed nonzero `eta` the report compares,
//! per subject, the predictions, the conditional negative log-likelihood and its joint gradient
//! and Hessian over `[fixed_log; eta]`, and the population `LaplaceContinuous` objective. A design
//! the original model cannot evaluate (it needs covariates or occasions the generator does not
//! write) is a row saying so.
//!
//! Writes `validation/model_composition/reports/lowering_oracle.json`; every commit, in
//! `just validation`.

use mantra_types::math;
use std::collections::BTreeMap;
use std::path::Path;

use mantra_data::SegmentedPopulation;
use mantra_engine::{conditional_nll_joint_gradient_hessian, simulate_subject_predictions};
use mantra_model::composition::lower::lower_package;
use mantra_model::routes::DoseShape;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GenericOdeTolerances,
    ModelPackage, RuntimePolicy,
};
use serde_json::{json, Value};

const REPORT: &str = "validation/model_composition/reports/lowering_oracle.json";
const TIMES: [f64; 10] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.5, 14.0, 18.0, 24.0];

fn tight() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        tolerances: GenericOdeTolerances {
            rtol: 1e-10,
            atol: 1e-12,
            ..GenericOdeTolerances::default()
        },
        ..GenericOdeSolverPolicy::default()
    }
}

/// Every `*.model.json` under `fixtures/` and `validation/*/fixtures/`, `/`-separated on every
/// platform (the report names them; issue #294).
fn fixtures() -> Vec<String> {
    let name = |entry: &std::fs::DirEntry| entry.file_name().to_string_lossy().into_owned();
    let mut paths = Vec::new();
    for directory in std::iter::once("fixtures".to_string()).chain(
        std::fs::read_dir("validation")
            .unwrap()
            .filter_map(|entry| entry.ok())
            .map(|entry| format!("validation/{}/fixtures", name(&entry))),
    ) {
        let Ok(entries) = std::fs::read_dir(&directory) else {
            continue;
        };
        for entry in entries.filter_map(|entry| entry.ok()) {
            let path = format!("{directory}/{}", name(&entry));
            if path.ends_with(".model.json") {
                paths.push(path);
            }
        }
    }
    paths.sort();
    paths
}

fn dose(subject: &str, time: f64, shape: DoseShape, variant: bool) -> Value {
    let (administration, finite) = match shape {
        DoseShape::IvBolus => ("iv", false),
        DoseShape::IvInfusion => ("iv", true),
        DoseShape::ExtravascularInstantaneous => ("extravascular", false),
        DoseShape::ExtravascularFinite => ("extravascular", true),
    };
    let mut record = json!({
        "subject": subject, "time": time, "order": 0, "kind": "dose",
        "administration": administration, "amount": 100.0,
    });
    if finite {
        record["duration"] = json!(2.0);
    }
    if variant {
        record["lag"] = json!(0.2);
        record["bioavailability"] = json!(0.8);
    }
    record
}

/// One subject per accepted shape, dosed at 0 and 12, plus a lag/bioavailability variant of the
/// first; observations of every endpoint at `TIMES` with value `values(subject, index)`.
fn design(
    shapes: &[DoseShape],
    endpoints: &[String],
    values: &dyn Fn(&str, usize) -> f64,
) -> Value {
    let mut records = Vec::new();
    let mut subjects: Vec<(String, DoseShape, bool)> = shapes
        .iter()
        .map(|shape| (format!("{shape:?}"), *shape, false))
        .collect();
    if let Some(first) = shapes.first() {
        subjects.push((format!("{first:?}-lag-F"), *first, true));
    }
    for (subject, shape, variant) in &subjects {
        records.push(dose(subject, 0.0, *shape, *variant));
        records.push(dose(subject, 12.0, *shape, false));
        let mut k = 0;
        for time in TIMES {
            for endpoint in endpoints {
                let mut record = json!({"subject": subject, "time": time, "order": null,
                                        "kind": "observation", "value": values(subject, k)});
                if endpoints.len() > 1 {
                    record["endpoint"] = json!(endpoint);
                }
                records.push(record);
                k += 1;
            }
        }
    }
    // Stable: at a shared time a dose stays before the observations, endpoints in order.
    records.sort_by(|a, b| {
        (a["subject"].as_str(), a["time"].as_f64())
            .partial_cmp(&(b["subject"].as_str(), b["time"].as_f64()))
            .unwrap()
    });
    for (row, record) in records.iter_mut().enumerate() {
        record["source_row"] = json!(row);
    }
    json!({"schema_version": "mantra.events/v1alpha5",
           "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
           "records": records})
}

fn population(document: &Value) -> mantra_types::Result<SegmentedPopulation> {
    let bytes = serde_json::to_vec(document).unwrap();
    let document = mantra_data::load_event_document(&bytes)?.document;
    mantra_data::compile_event_document(&document)
}

fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / (1.0 + a.abs().max(b.abs()))
}

struct Gaps {
    prediction: f64,
    /// The conditional NLL, gradient and Hessian gaps, or why the joint-derivative entry point
    /// does not evaluate this model (both models alike, e.g. a free `omega` read).
    derivatives: std::result::Result<(f64, f64, f64), String>,
}

fn compare(
    original: &ExecutableModelPlan,
    lowered: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> mantra_types::Result<Gaps> {
    let eta: Vec<f64> = (0..original.eta_dimension())
        .map(|k| 0.15 * if k % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let mut prediction: f64 = 0.0;
    let (mut nll, mut gradient, mut hessian): (f64, f64, f64) = (0.0, 0.0, 0.0);
    let mut derivative_error = None;
    for subject in &population.subjects {
        let a = simulate_subject_predictions(original, subject, &eta, tight())?;
        let b = simulate_subject_predictions(lowered, subject, &eta, tight())?;
        for (x, y) in a.iter().zip(&b) {
            prediction = prediction.max(relative(x.prediction, y.prediction));
        }
        if derivative_error.is_some() {
            continue;
        }
        let joint = conditional_nll_joint_gradient_hessian(original, subject, &eta, tight())
            .and_then(|a| {
                conditional_nll_joint_gradient_hessian(lowered, subject, &eta, tight())
                    .map(|b| (a, b))
            });
        let ((va, ga, ha), (vb, gb, hb)) = match joint {
            Ok(pair) => pair,
            Err(error) => {
                derivative_error = Some(error.to_string());
                continue;
            }
        };
        nll = nll.max(relative(va, vb));
        for (x, y) in ga.iter().zip(&gb) {
            gradient = gradient.max(relative(*x, *y));
        }
        for (row_a, row_b) in ha.iter().zip(&hb) {
            for (x, y) in row_a.iter().zip(row_b) {
                hessian = hessian.max(relative(*x, *y));
            }
        }
    }
    Ok(Gaps {
        prediction,
        derivatives: match derivative_error {
            Some(error) => Err(error),
            None => Ok((nll, gradient, hessian)),
        },
    })
}

fn row(path: &str) -> Option<Value> {
    let bytes = std::fs::read(path).ok()?;
    let document: Value = serde_json::from_slice(&bytes).ok()?;
    if document["schema_version"] != "mantra.model-package/v1alpha5" {
        return None;
    }
    let kind = document["scientific_model"]["components"][0]["kind"]
        .as_str()?
        .to_string();
    if kind == "generic_ode" {
        return None;
    }
    let package: ModelPackage = load_model_package(&bytes).ok()?.package;
    let Ok(original) = package.compile() else {
        return None;
    };
    let mut out = json!({"fixture": path, "kind": kind});
    let lowered = match lower_package(&package) {
        Ok(lowered) => lowered,
        Err(error) => {
            out["status"] = json!("refused");
            out["reason"] = json!(error.to_string());
            return Some(out);
        }
    };
    out["compartments"] = json!(lowered.record.compartments);
    out["accepted_shapes"] = json!(lowered.record.accepted_shapes);
    out["concentration_output"] = json!(lowered.record.concentration_output);
    let table = original.kernel.route_table();
    let shapes: Vec<DoseShape> = [
        DoseShape::IvBolus,
        DoseShape::IvInfusion,
        DoseShape::ExtravascularInstantaneous,
        DoseShape::ExtravascularFinite,
    ]
    .into_iter()
    .filter(|shape| table.accepts(*shape))
    .collect();
    let lowered_plan = lowered.package.compile().unwrap();
    // The observations are the closed form's predictions at `eta = 0`, perturbed by 10%.
    let endpoints: Vec<String> = original.endpoints.iter().map(|e| e.id.0.clone()).collect();
    let placeholder = design(&shapes, &endpoints, &|_, _| 1.0);
    let scaffold = match population(&placeholder) {
        Ok(population) => population,
        Err(error) => {
            out["status"] = json!("lowered, not compared");
            out["reason"] = json!(error.to_string());
            return Some(out);
        }
    };
    let mut predicted: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for subject in &scaffold.subjects {
        match simulate_subject_predictions(
            &original,
            subject,
            &vec![0.0; original.eta_dimension()],
            tight(),
        ) {
            Ok(predictions) => {
                predicted.insert(
                    subject.subject.0.clone(),
                    predictions.iter().map(|p| p.prediction).collect(),
                );
            }
            Err(error) => {
                out["status"] = json!("lowered, not compared");
                out["reason"] = json!(error.to_string());
                return Some(out);
            }
        }
    }
    let values = |subject: &str, k: usize| {
        let p = predicted[subject][k];
        p * (1.0 + 0.1 * math::sin((k as f64) * 1.7)) + 0.01
    };
    let events = population(&design(&shapes, &endpoints, &values)).unwrap();
    match compare(&original, &lowered_plan, &events) {
        Ok(gaps) => {
            let policy = RuntimePolicy {
                generic_ode_solver: tight(),
                ..RuntimePolicy::default()
            };
            let objective = |plan: &ExecutableModelPlan| {
                mantra_engine::evaluate_population(plan, &events, &policy).map(|e| e.objective)
            };
            // The smallest prediction at the closed form's conditional modes: where it falls to
            // the ODE's absolute tolerance, the generic_ode carries it only to that tolerance, and
            // a likelihood that reads it in relative terms differs there (a finding for per-state
            // tolerances, not a property of the rewrite).
            if let Ok(evaluation) = mantra_engine::evaluate_population(&original, &events, &policy)
            {
                let smallest = evaluation
                    .subjects
                    .iter()
                    .flat_map(|s| s.predictions.iter().map(|p| p.prediction.abs()))
                    .fold(f64::INFINITY, f64::min);
                out["smallest_prediction_at_modes"] = json!(smallest);
            }
            out["status"] = json!("lowered");
            out["subjects"] = json!(events.subjects.len());
            match gaps.derivatives {
                Ok((nll, gradient, hessian)) => {
                    out["max_relative_gap"] = json!({
                        "prediction": gaps.prediction, "conditional_nll": nll,
                        "gradient": gradient, "hessian": hessian,
                    });
                }
                Err(reason) => {
                    out["max_relative_gap"] = json!({"prediction": gaps.prediction});
                    out["derivatives_not_compared"] = json!(reason);
                }
            }
            match (objective(&original), objective(&lowered_plan)) {
                (Ok(Some(a)), Ok(Some(b))) => {
                    out["laplace_objective"] = json!({"closed_form": a, "generic_ode": b,
                                                      "relative_gap": relative(a, b)});
                }
                (a, b) => {
                    out["laplace_objective"] =
                        json!({"error": format!("{:?} / {:?}", a.err(), b.err())});
                }
            }
        }
        Err(error) => {
            out["status"] = json!("lowered, not compared");
            out["reason"] = json!(error.to_string());
        }
    }
    Some(out)
}

fn main() {
    let rows: Vec<Value> = fixtures().iter().filter_map(|path| row(path)).collect();
    let report = json!({
        "issue": 34,
        "description": "Analytical components lowered to generic_ode against their closed forms",
        "tolerances": {"rtol": tight().tolerances.rtol, "atol": tight().tolerances.atol},
        "rows": rows,
    });
    std::fs::create_dir_all(Path::new(REPORT).parent().unwrap()).unwrap();
    std::fs::write(
        REPORT,
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
    println!("wrote {REPORT}");
}
