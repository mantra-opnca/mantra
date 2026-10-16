//! Issue #34 evidence: how one adaptive solve of a composite answers to each system it holds.
//!
//! The issue asks how changes in an analytical PK model attached to an ODE PD model are accounted
//! for in the step size, and whether the solver "reaches out" to the PK part. A composite is one
//! `generic_ode`: the analytical PK is lowered to the ODE it solves and its states are solved
//! together with the PD state in one adaptive solve, under one error norm taken component by
//! component (`rtol * |y_i| + atol`). Nothing reaches out to anything; the step is chosen for the
//! whole state.
//!
//! Part 1 traces every accepted step of a typical subject of `pkpd_irm` (oral one-compartment PK
//! driving an indirect response), the coupled solve against the PK child solved alone, at the
//! fixture's absorption rate and at a fast one, over two doses.
//!
//! Part 2 is the tolerance question the per-state scaling of that error norm raises. The PK
//! amounts are rescaled by a factor `f` (dose, clearance and volume all times `f`, so the concentration and
//! the response are unchanged) so the PK states fall toward the absolute tolerance while the PD
//! state does not. Each is compared with a reference solve at a tolerance far below either.
//!
//! Writes `validation/model_composition/reports/step_traces.json`; every commit, in
//! `just validation` (a few seconds).

use std::collections::BTreeMap;

use mantra_engine::simulate_subject_predictions;
use mantra_engine::step_trace::traced_ode_steps;
use mantra_model::composition::document::ModelComposition;
use mantra_model::composition::flatten::flatten;
use mantra_model::composition::lower::lower_package;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GenericOdeTolerances,
    ModelPackage,
};
use serde_json::{json, Value};

const FIXTURES: &str = "validation/model_composition/fixtures";
const REPORT: &str = "validation/model_composition/reports/step_traces.json";

fn read(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn package(value: &Value) -> ModelPackage {
    load_model_package(&serde_json::to_vec(value).unwrap())
        .unwrap()
        .package
}

fn set_parameter(model: &mut Value, id: &str, value: f64) {
    for parameter in model["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == json!(id) {
            parameter["value"] = json!(value);
        }
    }
}

/// The composite of `pk` and `pd` with the PK's absorption rate as given and its clearance and
/// volume both scaled by `scale`, which leaves the kinetics unchanged and the amounts times `scale`
/// for a dose times `scale`.
fn composite(ka: f64, scale: f64) -> (ExecutableModelPlan, ExecutableModelPlan) {
    let mut composition = read(&format!("{FIXTURES}/pkpd_irm.composition.json"));
    let mut pk = read(&format!("{FIXTURES}/pk_oral_concentration.model.json"));
    let pd = read(&format!("{FIXTURES}/pd_irm.model.json"));
    set_parameter(&mut pk, "KA", ka);
    set_parameter(&mut pk, "V", 30.0 * scale);
    set_parameter(&mut pk, "CL", 4.0 * scale);
    let packages: BTreeMap<String, ModelPackage> =
        BTreeMap::from([("pk".into(), package(&pk)), ("pd".into(), package(&pd))]);
    for child in composition["children"].as_array_mut().unwrap() {
        let namespace = child["namespace"].as_str().unwrap().to_string();
        child["semantic_hash"] = json!(packages[&namespace].semantic_hash().unwrap());
    }
    let document: ModelComposition = serde_json::from_value(composition).unwrap();
    let flattened = flatten(&document, &packages)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let pk_alone = lower_package(&packages["pk"])
        .unwrap()
        .package
        .compile()
        .unwrap();
    (flattened, pk_alone)
}

/// One subject dosed `dose` at 0 and 24 h, observed every half hour to 48 h on each endpoint.
fn subject(endpoints: &[String], dose: f64) -> mantra_data::SubjectEvents {
    let mut records = Vec::new();
    for time in [0.0, 24.0] {
        records.push(
            json!({"subject": "typical", "time": time, "order": 0, "kind": "dose",
                            "administration": "extravascular", "amount": dose}),
        );
    }
    for k in 1..=96 {
        for endpoint in endpoints {
            let mut record = json!({"subject": "typical", "time": 0.5 * k as f64 - 0.25, "order": null,
                                    "kind": "observation", "value": 1.0});
            if endpoints.len() > 1 {
                record["endpoint"] = json!(endpoint);
            }
            records.push(record);
        }
    }
    records.sort_by(|a, b| a["time"].as_f64().partial_cmp(&b["time"].as_f64()).unwrap());
    for (row, record) in records.iter_mut().enumerate() {
        record["source_row"] = json!(row);
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let document = mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    mantra_data::compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

fn policy(rtol: f64, atol: f64) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        tolerances: GenericOdeTolerances {
            rtol,
            atol,
            ..GenericOdeTolerances::default()
        },
        ..integrator()
    }
}

/// The integrator, also for a composition compilation proves affine in its state: the study
/// counts the integrator's steps and errors (issue #139).
fn integrator() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    }
}

fn endpoints(plan: &ExecutableModelPlan) -> Vec<String> {
    plan.endpoints.iter().map(|e| e.id.0.clone()).collect()
}

fn trace(plan: &ExecutableModelPlan, dose: f64) -> (Vec<Value>, Vec<f64>) {
    let events = subject(&endpoints(plan), dose);
    let eta = vec![0.0; plan.eta_dimension()];
    let (predictions, steps) = traced_ode_steps(|| {
        simulate_subject_predictions(plan, &events, &eta, integrator()).unwrap()
    });
    (
        steps
            .iter()
            .map(|s| json!({"time": s.time, "step": s.step}))
            .collect(),
        predictions.iter().map(|p| p.prediction).collect(),
    )
}

fn main() {
    let mut traces = Vec::new();
    for (label, ka) in [("fixture absorption", 1.1), ("fast absorption", 20.0)] {
        let (composite_plan, pk_plan) = composite(ka, 1.0);
        let (coupled, _) = trace(&composite_plan, 200.0);
        let (pk_alone, _) = trace(&pk_plan, 200.0);
        traces.push(json!({"case": label, "ka": ka,
                           "coupled": coupled, "pk_alone": pk_alone}));
    }

    // Part 2: PK amounts rescaled by f, concentration and response unchanged.
    let mut tolerance_rows = Vec::new();
    for f in [1e-9, 1e-7, 1e-5, 1e-3, 1.0, 1e3] {
        let (plan, _) = composite(1.1, f);
        let events = subject(&endpoints(&plan), 200.0 * f);
        let eta = vec![0.0; plan.eta_dimension()];
        let reference =
            simulate_subject_predictions(&plan, &events, &eta, policy(1e-12, 1e-24)).unwrap();
        for atol in [1e-10, 1e-14] {
            let (predictions, steps) = traced_ode_steps(|| {
                simulate_subject_predictions(&plan, &events, &eta, policy(1e-8, atol)).unwrap()
            });
            let mut gap: BTreeMap<String, f64> = BTreeMap::new();
            for (p, r) in predictions.iter().zip(&reference) {
                let name = plan.endpoints[p.endpoint].id.0.clone();
                let relative = (p.prediction - r.prediction).abs() / r.prediction.abs().max(1e-300);
                let slot = gap.entry(name).or_insert(0.0);
                *slot = slot.max(relative);
            }
            tolerance_rows.push(json!({
                "amount_scale": f, "atol": atol, "rtol": 1e-8,
                "peak_amount": 200.0 * f, "steps": steps.len(),
                "max_relative_error": gap,
            }));
        }
    }
    let report = json!({
        "issue": 34,
        "description": "Step sizes of a coupled composite solve, and the tolerance its error norm uses",
        "defaults": {"rtol": GenericOdeTolerances::default().rtol,
                     "atol": GenericOdeTolerances::default().atol},
        "traces": traces,
        "tolerance": tolerance_rows,
    });
    std::fs::create_dir_all("validation/model_composition/reports").unwrap();
    std::fs::write(
        REPORT,
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
    println!("wrote {REPORT}");
}
