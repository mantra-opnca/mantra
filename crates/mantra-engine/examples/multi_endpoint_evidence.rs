//! Issue #46 evidence: what each endpoint contributes to the conditional objective.
//!
//! On the 12-subject parent/metabolite cohort (`validation/multi_endpoint/fixtures`), computes at
//! `eta = 0`:
//!
//! 1. per-subject, per-endpoint data terms of the conditional NLL (endpoint-filtered single-endpoint
//!    plans, independent of the multi-endpoint scoring loop) and their exact factorization residual,
//! 2. the joint `[fixed_log; residual_log; eta]` gradient split by endpoint — which endpoint
//!    informs which coordinate — and the residual of `parent + metabolite = multi` (minus the eta
//!    prior's own gradient),
//! 3. a step-size grid of the exact joint gradient against central finite differences,
//! 4. per-record predictions and observations for plotting,
//! 5. each endpoint's share of the eta curvature (the data part of the eta Hessian, i.e. the
//!    endpoint-filtered plan's Hessian minus the shared prior curvature `1/omega`), per subject —
//!    Stage 2 research question "does one endpoint dominate the eta Hessian?".
//!
//! Writes `validation/multi_endpoint/reports/evidence.json`; `validation/scripts/plot_multi_endpoint.py`
//! renders the figures and the README tables from it.

use mantra_data::{compile_events, load_event_document, EventRecord};
use mantra_engine::{conditional_nll, conditional_nll_joint_gradient_hessian, simulate_subject};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use serde_json::{json, Value};

const MODEL: &str = "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json";
const EVENTS: &str =
    "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json";

fn plan_with_endpoints(keep: &[&str]) -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(&std::fs::read(MODEL).unwrap()).unwrap();
    document["scientific_model"]["endpoints"]
        .as_array_mut()
        .unwrap()
        .retain(|endpoint| keep.contains(&endpoint["id"].as_str().unwrap()));
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn subject_records(all: &[EventRecord], subject: &str, endpoint: Option<&str>) -> Vec<EventRecord> {
    all.iter()
        .filter(|record| record.subject.0 == subject)
        .filter(|record| match (&record.endpoint, endpoint) {
            (None, _) => true,
            (Some(id), Some(keep)) => id.0 == keep,
            (Some(_), None) => true,
        })
        .cloned()
        .map(|mut record| {
            if endpoint.is_some() {
                record.endpoint = None;
            }
            record
        })
        .collect()
}

fn main() {
    let solver = GenericOdeSolverPolicy::default();
    let records = load_event_document(&std::fs::read(EVENTS).unwrap())
        .unwrap()
        .document
        .records;
    let mut subjects: Vec<String> = records.iter().map(|r| r.subject.0.clone()).collect();
    subjects.sort();
    subjects.dedup();

    let multi = plan_with_endpoints(&["DV_Parent", "DV_Metabolite"]);
    let parent = plan_with_endpoints(&["DV_Parent"]);
    let metabolite = plan_with_endpoints(&["DV_Metabolite"]);
    let eta = vec![0.0; multi.eta_dimension()];

    let population = |records: &[EventRecord]| compile_events(records).unwrap().subjects.remove(0);
    let p = multi.fixed_parameter_ids.len();
    let r_total = multi.residual_parameter_ids().len();
    let mut coordinate_names: Vec<String> = multi
        .fixed_parameter_ids
        .iter()
        .map(|id| format!("log {}", id.0))
        .collect();
    coordinate_names.extend(
        multi
            .residual_parameter_ids()
            .iter()
            .map(|id| format!("log {}", id.0)),
    );
    coordinate_names.extend(multi.eta_ids.iter().map(|id| id.0.clone()));

    // (1) per-subject data terms, and (2) summed gradient decomposition.
    let mut nll_rows = Vec::new();
    let mut gradient_multi = vec![0.0; coordinate_names.len()];
    let mut gradient_parent = vec![0.0; coordinate_names.len()];
    let mut gradient_metabolite = vec![0.0; coordinate_names.len()];
    let mut worst_factorization = 0.0_f64;
    let omega = multi.omega[0][0];
    let prior_curvature = 1.0 / omega;
    let eta_index = p + r_total;
    let mut eta_curvature_rows = Vec::new();
    for subject in &subjects {
        let all = population(&subject_records(&records, subject, None));
        let only_parent = population(&subject_records(&records, subject, Some("DV_Parent")));
        let only_metabolite =
            population(&subject_records(&records, subject, Some("DV_Metabolite")));
        // Dose-only subject: the eta prior alone.
        let dose_only: Vec<EventRecord> = subject_records(&records, subject, None)
            .into_iter()
            .filter(|record| record.endpoint.is_none())
            .collect();
        let prior = conditional_nll(&multi, &population(&dose_only), &eta, solver).unwrap();
        let nll_multi = conditional_nll(&multi, &all, &eta, solver).unwrap();
        let nll_parent = conditional_nll(&parent, &only_parent, &eta, solver).unwrap();
        let nll_metabolite = conditional_nll(&metabolite, &only_metabolite, &eta, solver).unwrap();
        let data_parent = nll_parent - prior;
        let data_metabolite = nll_metabolite - prior;
        let residual = (nll_multi - prior) - (data_parent + data_metabolite);
        worst_factorization = worst_factorization.max(residual.abs());
        let count = |endpoint: &str| {
            records
                .iter()
                .filter(|r| r.subject.0 == *subject)
                .filter(|r| r.endpoint.as_ref().is_some_and(|id| id.0 == endpoint))
                .count()
        };
        nll_rows.push(json!({
            "subject": subject,
            "records_parent": count("DV_Parent"),
            "records_metabolite": count("DV_Metabolite"),
            "data_nll_parent": data_parent,
            "data_nll_metabolite": data_metabolite,
            "data_nll_multi": nll_multi - prior,
            "factorization_residual": residual,
        }));

        let (_, g_multi, h_multi) =
            conditional_nll_joint_gradient_hessian(&multi, &all, &eta, solver).unwrap();
        let (_, g_parent, h_parent) =
            conditional_nll_joint_gradient_hessian(&parent, &only_parent, &eta, solver).unwrap();
        let (_, g_metabolite, h_metabolite) =
            conditional_nll_joint_gradient_hessian(&metabolite, &only_metabolite, &eta, solver)
                .unwrap();
        // Single-endpoint plans carry one residual coordinate, so their eta slot is at `p + 1`.
        let curvature_parent = h_parent[p + 1][p + 1] - prior_curvature;
        let curvature_metabolite = h_metabolite[p + 1][p + 1] - prior_curvature;
        eta_curvature_rows.push(json!({
            "subject": subject,
            "parent": curvature_parent,
            "metabolite": curvature_metabolite,
            "multi_data": h_multi[eta_index][eta_index] - prior_curvature,
            "parent_share": curvature_parent / (curvature_parent + curvature_metabolite),
        }));
        // Single-endpoint plans carry one residual coordinate; scatter it to the multi layout.
        let scatter = |g: &[f64], residual_slot: usize| {
            let mut out = vec![0.0; coordinate_names.len()];
            out[..p].copy_from_slice(&g[..p]);
            out[p + residual_slot] = g[p];
            out[p + r_total..].copy_from_slice(&g[p + 1..]);
            out
        };
        let g_parent = scatter(&g_parent, 0);
        let g_metabolite = scatter(&g_metabolite, 1);
        for i in 0..coordinate_names.len() {
            gradient_multi[i] += g_multi[i];
            gradient_parent[i] += g_parent[i];
            gradient_metabolite[i] += g_metabolite[i];
        }
        // The eta prior's own gradient at eta = 0 is exactly zero, so the endpoint gradients
        // (each containing it once) must sum to the multi gradient.
    }
    let gradient_rows: Vec<Value> = coordinate_names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            json!({
                "coordinate": name,
                "parent": gradient_parent[i],
                "metabolite": gradient_metabolite[i],
                "multi": gradient_multi[i],
                "sum_minus_multi": gradient_parent[i] + gradient_metabolite[i] - gradient_multi[i],
            })
        })
        .collect();

    // (3) step-size grid on subject-01.
    let first = population(&subject_records(&records, &subjects[0], None));
    let (_, exact, _) =
        conditional_nll_joint_gradient_hessian(&multi, &first, &eta, solver).unwrap();
    let mut center = multi.fixed_log_coordinates();
    center.extend(multi.residual_log_coordinates());
    center.extend(eta.iter().copied());
    let nll_at = |theta: &[f64]| {
        let plan = multi
            .with_fixed_log_coordinates(&theta[..p])
            .unwrap()
            .with_residual_log_coordinates(&theta[p..p + r_total])
            .unwrap();
        conditional_nll(&plan, &first, &theta[p + r_total..], solver).unwrap()
    };
    let mut grid = Vec::new();
    for step in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7] {
        let mut worst = 0.0_f64;
        for i in 0..center.len() {
            let mut plus = center.clone();
            let mut minus = center.clone();
            plus[i] += step;
            minus[i] -= step;
            let fd = (nll_at(&plus) - nll_at(&minus)) / (2.0 * step);
            worst = worst.max((exact[i] - fd).abs() / (1.0 + fd.abs()));
        }
        grid.push(json!({"step": step, "max_scaled_error": worst}));
    }

    // (4) per-record predictions at eta = 0 and observations.
    let mut prediction_rows = Vec::new();
    for subject in &subjects {
        let events = population(&subject_records(&records, subject, None));
        for prediction in simulate_subject(&multi, &events, &eta, solver).unwrap() {
            prediction_rows.push(json!({
                "subject": subject,
                "time": prediction.time,
                "endpoint": multi.endpoints[prediction.endpoint].id.0,
                "state": format!("{:?}", prediction.record_state).to_lowercase(),
                "observation": prediction.observation,
                "lloq": prediction.lloq,
                "prediction": prediction.prediction,
            }));
        }
    }

    let report = json!({
        "schema": "mantra.multi-endpoint-evidence/v1",
        "subjects": subjects.len(),
        "coordinates": coordinate_names,
        "worst_factorization_residual": worst_factorization,
        "nll_by_subject": nll_rows,
        "gradient_by_endpoint": gradient_rows,
        "finite_difference_grid": grid,
        "eta_curvature_by_endpoint": eta_curvature_rows,
        "predictions": prediction_rows,
    });
    let path = "validation/multi_endpoint/reports/evidence.json";
    std::fs::create_dir_all("validation/multi_endpoint/reports").unwrap();
    std::fs::write(path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {path}; worst factorization residual {worst_factorization:.3e}");
}
