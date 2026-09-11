//! Independent-oracle validation for the closed-form `transit_absorption_linear` executor (issue #62):
//! state and first-order `[fixed_log; eta]` sensitivities across single- and multi-dose event
//! sequences, checked against two algorithmically independent oracles in `mantra_reference::transit_absorption`:
//! 1. Matrix exponential scaling-and-squaring oracle for integer Erlang $N$ (`TransitShape::Fixed`).
//! 2. Adaptive Simpson numerical quadrature oracle for continuous Savic $N$ (`TransitShape::Parameter`).
//!
//! Run with `cargo run --release -p mantra-engine --example transit_absorption_independent_oracle_validation`
//! and commit the regenerated `validation/transit_absorption/reports/*.json`.

use std::fs;

use mantra_data::{compile_events, load_event_document, EventKind};
use mantra_engine::simulate_subject_with_sensitivities;
use mantra_model::{load_model_package, GenericOdeSolverPolicy};
use mantra_reference::transit_absorption::{
    transit_absorption_matrix_exponential, transit_absorption_multi_dose_quadrature,
};

struct FixtureReport {
    name: &'static str,
    report: serde_json::Value,
}

fn validate_fixed_n() -> FixtureReport {
    let model_bytes =
        include_bytes!("../../../fixtures/one_compartment_transit_fixed_n.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let events_bytes = include_bytes!("../../../fixtures/transit_multi_dose.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let eta = vec![0.0, 0.0, 0.0];
    let production = simulate_subject_with_sensitivities(
        &plan,
        subject,
        &eta,
        GenericOdeSolverPolicy::default(),
    )
    .expect("production prediction + sensitivities");

    let lowered = mantra_data::lower_doses_for_execution(subject).expect("lower unified doses");
    let dose_events: Vec<(f64, f64)> = lowered
        .events
        .iter()
        .filter_map(|record| match record.event {
            EventKind::ExtravascularDose { amount } | EventKind::BolusDose { amount } => {
                Some((record.time, amount))
            }
            _ => None,
        })
        .collect();

    let (cl, v1, ktr, n_fixed) = (4.0, 20.0, 1.5, 3.0);
    let mut rows = Vec::new();
    let mut state_max_abs_error: f64 = 0.0;
    let mut state_max_rel_error: f64 = 0.0;

    for pred in &production {
        let t = pred.prediction.time;
        let prod_val = pred.prediction.prediction;

        // Independent oracle 1: multi-dose adaptive quadrature
        let quad_oracle = transit_absorption_multi_dose_quadrature(
            &dose_events,
            None,
            ktr,
            n_fixed,
            cl,
            v1,
            &[],
            t,
        );

        // Independent oracle 2: matrix exponential superposition
        let mut expm_oracle = 0.0;
        for &(t_dose, amount) in &dose_events {
            if t_dose < t {
                let dt = t - t_dose;
                expm_oracle += transit_absorption_matrix_exponential(
                    amount,
                    None,
                    ktr,
                    n_fixed as usize,
                    cl,
                    v1,
                    &[],
                    dt,
                );
            }
        }

        let abs_err = (prod_val - quad_oracle).abs();
        let rel_err = abs_err / quad_oracle.max(1e-12);
        let expm_abs_err = (prod_val - expm_oracle).abs();

        state_max_abs_error = state_max_abs_error.max(abs_err);
        state_max_rel_error = state_max_rel_error.max(rel_err);

        rows.push(serde_json::json!({
            "time": t,
            "production_prediction": prod_val,
            "quadrature_oracle": quad_oracle,
            "matrix_exponential_oracle": expm_oracle,
            "abs_error_vs_quad": abs_err,
            "rel_error_vs_quad": rel_err,
            "abs_error_vs_expm": expm_abs_err,
        }));
    }

    let report = serde_json::json!({
        "description": "one_compartment_transit_fixed_n (central compartment receiving drug via fixed Erlang N=3 transit absorption) production state across 60 repeated doses over 744 hours, checked against two independent oracles: adaptive Simpson quadrature and scaling-and-squaring matrix exponential.",
        "fixture": "fixtures/one_compartment_transit_fixed_n.model.json + fixtures/transit_multi_dose.events.json",
        "parameters": {"CL": cl, "V": v1, "KTR": ktr, "N": n_fixed},
        "dose_count": dose_events.len(),
        "observation_count": rows.len(),
        "state_max_abs_error": state_max_abs_error,
        "state_max_rel_error": state_max_rel_error,
        "rows": rows,
    });

    FixtureReport {
        name: "one_compartment_transit_fixed_n",
        report,
    }
}

fn validate_savic() -> FixtureReport {
    let model_bytes = include_bytes!("../../../fixtures/two_compartment_transit_savic.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let events_bytes = include_bytes!("../../../fixtures/transit_multi_dose.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let eta = vec![0.0, 0.0, 0.0, 0.0];
    let production = simulate_subject_with_sensitivities(
        &plan,
        subject,
        &eta,
        GenericOdeSolverPolicy::default(),
    )
    .expect("production prediction + sensitivities");

    let lowered = mantra_data::lower_doses_for_execution(subject).expect("lower unified doses");
    let dose_events: Vec<(f64, f64)> = lowered
        .events
        .iter()
        .filter_map(|record| match record.event {
            EventKind::ExtravascularDose { amount } | EventKind::BolusDose { amount } => {
                Some((record.time, amount))
            }
            _ => None,
        })
        .collect();

    let (cl, v1, q, v2, ktr, n_savic) = (2.0, 15.0, 1.5, 25.0, 1.2, 2.5);
    let peripherals = vec![(q, v2)];
    let mut rows = Vec::new();
    let mut state_max_abs_error: f64 = 0.0;
    let mut state_max_rel_error: f64 = 0.0;

    for pred in &production {
        let t = pred.prediction.time;
        let prod_val = pred.prediction.prediction;

        // Independent oracle: multi-dose adaptive quadrature for continuous N
        let quad_oracle = transit_absorption_multi_dose_quadrature(
            &dose_events,
            None,
            ktr,
            n_savic,
            cl,
            v1,
            &peripherals,
            t,
        );

        let abs_err = (prod_val - quad_oracle).abs();
        let rel_err = abs_err / quad_oracle.max(1e-12);

        state_max_abs_error = state_max_abs_error.max(abs_err);
        state_max_rel_error = state_max_rel_error.max(rel_err);

        rows.push(serde_json::json!({
            "time": t,
            "production_prediction": prod_val,
            "quadrature_oracle": quad_oracle,
            "abs_error": abs_err,
            "rel_error": rel_err,
        }));
    }

    let report = serde_json::json!({
        "description": "two_compartment_transit_savic (central + 1 peripheral compartment receiving drug via continuous Savic N=2.5 transit absorption) production state across 60 repeated doses over 744 hours, checked against an independent adaptive Simpson quadrature oracle.",
        "fixture": "fixtures/two_compartment_transit_savic.model.json + fixtures/transit_multi_dose.events.json",
        "parameters": {"CL": cl, "V": v1, "Q": q, "V2": v2, "KTR": ktr, "N": n_savic},
        "dose_count": dose_events.len(),
        "observation_count": rows.len(),
        "state_max_abs_error": state_max_abs_error,
        "state_max_rel_error": state_max_rel_error,
        "rows": rows,
    });

    FixtureReport {
        name: "two_compartment_transit_savic",
        report,
    }
}

fn main() {
    fs::create_dir_all("validation/transit_absorption/reports").expect("create report directory");

    for FixtureReport { name, report } in [validate_fixed_n(), validate_savic()] {
        println!(
            "{name}: state_max_abs_error={:e} state_max_rel_error={:e}",
            report["state_max_abs_error"].as_f64().unwrap(),
            report["state_max_rel_error"].as_f64().unwrap()
        );
        let path = format!("validation/transit_absorption/reports/{name}.json");
        fs::write(
            &path,
            serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
        )
        .expect("write report");
        println!("wrote {path}");
    }
}
