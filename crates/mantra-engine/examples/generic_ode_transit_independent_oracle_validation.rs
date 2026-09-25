//! Independent-oracle validation for `GenericOdeDosing::Transit` (issue #93): a `generic_ode`
//! component fed by the Gamma/Erlang transit input rate, checked against two independent oracles:
//! 1. `generic_ode_transit_fixed_n`: a *linear* one-compartment elimination disposition, fixed
//!    integer Erlang N=3 — checked against `mantra_reference::transit_absorption`'s own
//!    matrix-exponential and adaptive-quadrature oracles (the same ones
//!    `transit_absorption_independent_oracle_validation` uses for `transit_absorption_linear`
//!    itself), confirming `generic_ode` reproduces that closed-form kernel exactly for an
//!    equivalent linear system.
//! 2. `generic_ode_transit_savic_nonlinear`: a genuinely *nonlinear* Michaelis-Menten elimination
//!    disposition, continuous Savic N=2.5 — checked against `mantra_reference::generic_ode_transit`'s
//!    independent RK4 integrator (the capability `transit_absorption_linear` cannot express at
//!    all, since its closed form requires a linear receiving system; this is the actual point of
//!    landing transit dosing in `generic_ode`).
//!
//! Both fixtures' endpoint reads the raw compartment *amount* (`generic_ode`'s only prediction
//! source); the fixed-N fixture's oracle is converted from concentration to amount by the same
//! `* V` factor `crates/mantra-engine/src/ode.rs`'s own cross-validation tests use.
//!
//! Run with `cargo run --release -p mantra-engine --example generic_ode_transit_independent_oracle_validation`
//! and commit the regenerated `validation/transit_absorption/reports/*.json`.

use std::fs;

use mantra_data::{compile_events, load_event_document, EventKind};
use mantra_engine::simulate_subject_with_sensitivities;
use mantra_model::{load_model_package, GenericOdeSolverPolicy};
use mantra_reference::generic_ode_transit::{
    integrate_transit_forced_ode, transit_forcing_reference,
};
use mantra_reference::transit_absorption::{
    transit_absorption_matrix_exponential, transit_absorption_multi_dose_quadrature,
};

struct FixtureReport {
    name: &'static str,
    report: serde_json::Value,
}

fn validate_linear() -> FixtureReport {
    let model_bytes = include_bytes!("../../../fixtures/generic_ode_transit_fixed_n.model.json");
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
        // generic_ode's endpoint is the raw compartment amount; the oracles below give
        // concentration, so the comparison converts amount -> concentration by / v1.
        let prod_conc = pred.prediction.prediction / v1;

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

        let abs_err = (prod_conc - quad_oracle).abs();
        let rel_err = abs_err / quad_oracle.max(1e-12);
        let expm_abs_err = (prod_conc - expm_oracle).abs();

        state_max_abs_error = state_max_abs_error.max(abs_err);
        state_max_rel_error = state_max_rel_error.max(rel_err);

        rows.push(serde_json::json!({
            "time": t,
            "production_amount": pred.prediction.prediction,
            "production_concentration": prod_conc,
            "quadrature_oracle_concentration": quad_oracle,
            "matrix_exponential_oracle_concentration": expm_oracle,
            "abs_error_vs_quad": abs_err,
            "rel_error_vs_quad": rel_err,
            "abs_error_vs_expm": expm_abs_err,
        }));
    }

    let report = serde_json::json!({
        "description": "generic_ode_transit_fixed_n (single generic_ode compartment, dCentral/dt = R_in(t) - (CL/V)*Central, dosed via GenericOdeDosing::Transit with fixed Erlang N=3) production state across 60 repeated doses over 744 hours, checked against transit_absorption_linear's own independent oracles for the physically identical linear system.",
        "fixture": "fixtures/generic_ode_transit_fixed_n.model.json + fixtures/transit_multi_dose.events.json",
        "parameters": {"CL": cl, "V": v1, "KTR": ktr, "N": n_fixed},
        "dose_count": dose_events.len(),
        "observation_count": rows.len(),
        "state_max_abs_error": state_max_abs_error,
        "state_max_rel_error": state_max_rel_error,
        "rows": rows,
    });

    FixtureReport {
        name: "generic_ode_transit_fixed_n",
        report,
    }
}

fn validate_nonlinear() -> FixtureReport {
    let model_bytes =
        include_bytes!("../../../fixtures/generic_ode_transit_savic_nonlinear.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let events_bytes =
        include_bytes!("../../../fixtures/generic_ode_transit_nonlinear.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let eta = vec![0.0];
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

    let (vmax, km, ktr, n_savic) = (40.0, 30.0, 1.2, 2.5);
    let mut rows = Vec::new();
    let mut state_max_abs_error: f64 = 0.0;
    let mut state_max_rel_error: f64 = 0.0;

    for pred in &production {
        let t = pred.prediction.time;
        let prod_val = pred.prediction.prediction;

        // Independent RK4 integration of dA/dt = R_in(t) - Vmax*A/(Km+A), A(0) = 0, with R_in(t)
        // the independently re-derived transit density (no code shared with mantra-engine).
        let doses = dose_events.clone();
        let rhs = |time: f64, y: &[f64]| -> Vec<f64> {
            let forcing = transit_forcing_reference(&doses, ktr, n_savic, 1.0, time);
            let elimination = vmax * y[0] / (km + y[0]);
            vec![forcing - elimination]
        };
        // 20000 fixed substeps over the whole horizon: cheap for this fixture's short (<= 30h)
        // span, comfortably resolving the transit density's peak (mode = (N-1)/ktr ~ 1.25h) many
        // times over.
        let steps = (t * 20000.0 / 30.0).ceil().max(200.0) as usize;
        let oracle = integrate_transit_forced_ode(rhs, 0.0, &[0.0], t, steps)[0];

        let abs_err = (prod_val - oracle).abs();
        let rel_err = abs_err / oracle.max(1e-9);

        state_max_abs_error = state_max_abs_error.max(abs_err);
        state_max_rel_error = state_max_rel_error.max(rel_err);

        rows.push(serde_json::json!({
            "time": t,
            "production_amount": prod_val,
            "rk4_oracle_amount": oracle,
            "abs_error": abs_err,
            "rel_error": rel_err,
        }));
    }

    let report = serde_json::json!({
        "description": "generic_ode_transit_savic_nonlinear (single generic_ode compartment, dCentral/dt = R_in(t) - Vmax*Central/(Km+Central), a genuinely nonlinear Michaelis-Menten disposition dosed via GenericOdeDosing::Transit with continuous Savic N=2.5) production state across 3 doses over 30 hours, checked against an independent RK4 integration oracle -- the capability transit_absorption_linear cannot express at all, since its closed form requires a linear receiving system.",
        "fixture": "fixtures/generic_ode_transit_savic_nonlinear.model.json + fixtures/generic_ode_transit_nonlinear.events.json",
        "parameters": {"VMAX": vmax, "KM": km, "KTR": ktr, "N": n_savic},
        "dose_count": dose_events.len(),
        "observation_count": rows.len(),
        "state_max_abs_error": state_max_abs_error,
        "state_max_rel_error": state_max_rel_error,
        "rows": rows,
    });

    FixtureReport {
        name: "generic_ode_transit_savic_nonlinear",
        report,
    }
}

fn main() {
    fs::create_dir_all("validation/transit_absorption/reports").expect("create report directory");

    for FixtureReport { name, report } in [validate_linear(), validate_nonlinear()] {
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
