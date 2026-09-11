//! Independent-oracle validation for the closed-form `one_compartment_michaelis_menten` executor
//! (issue #32, promoting the Lambert-W oracle `mantra_reference::nonlinear_ode` built to validate
//! `GenericOde` in issue #31 to a production analytical component): state across an **arbitrary
//! multi-dose** bolus event sequence, and first-order `[fixed_log; eta]` sensitivities on the
//! first dosing segment, checked against that same oracle — an algorithmically independent
//! evaluation of the *identical* mathematical identity `A(t) = Km*W0(z)` (production runs Halley's
//! method directly on `T: DualNumber`; the oracle runs its own, separately implemented Halley's
//! method on plain `f64`, per `mantra_reference::nonlinear_ode`'s module doc comment).
//!
//! **Scope**: state is validated across the *entire* two-dose trajectory (the actual "arbitrary
//! dosing" claim — this fixture's predecessor,
//! `fixtures/one_compartment_iv_bolus_michaelis_menten`, validated in `validation/ode/`, was
//! single-dose only) by chaining the oracle's own value function segment-by-segment exactly like
//! production's `propagate` does (valid since the kinetics are autonomous — reseeding `A0` at each
//! dose is not an approximation). Sensitivities are validated only on the *first* segment (t < 8,
//! before the second dose): the oracle's sensitivity functions assume a zero-sensitivity initial
//! condition, appropriate for the first dose (a plain data amount) but not the second (whose
//! effective initial state carries nonzero sensitivity inherited from the first segment) without
//! extending the oracle — the identical, already-established scope limit
//! `mammillary_independent_oracle_validation.rs` and `validation/mammillary/README.md` document
//! for exactly the same reason.
//!
//! This fixture declares a `volume` individual parameter (`central_concentration = A(t)/V`) the
//! `GenericOde` predecessor fixture didn't need (it predicted raw compartment amount). `V` enters
//! the joint `[log Vmax, log Km, log V, eta_Vmax]` gradient/Hessian only through that division, so
//! its derivative is the closed-form identity `d(conc)/d(log V) = -conc` (conc = A/V; A has no V
//! dependence at all) — independently derivable in one line, not routed through the Lambert-W
//! oracle.
//!
//! Run with `cargo run --release -p mantra-engine --example michaelis_menten_independent_oracle_validation`
//! and commit the regenerated `validation/michaelis_menten/reports/*.json` whenever the underlying
//! algorithms change enough to move the numbers.

use std::fs;

use mantra_data::{compile_events, load_event_document, EventKind};
use mantra_engine::simulate_subject_with_sensitivities;
use mantra_model::{load_model_package, GenericOdeSolverPolicy};
use mantra_reference::nonlinear_ode::{
    michaelis_menten_state, michaelis_menten_state_and_sensitivity,
};

fn max_abs_error(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn main() {
    let model_bytes =
        include_bytes!("../../../fixtures/one_compartment_michaelis_menten_multi_dose.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let events_bytes =
        include_bytes!("../../../fixtures/one_compartment_michaelis_menten_multi_dose.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let (vmax, km, v) = (40.0, 80.0, 50.0);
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
            EventKind::BolusDose { amount } => Some((record.time, amount)),
            _ => None,
        })
        .collect();
    let observation_times: Vec<f64> = production.iter().map(|p| p.prediction.time).collect();

    // Oracle state trajectory: chain the oracle's own value function segment-by-segment, exactly
    // mirroring production's propagate (reseed A0 at each dose — valid since the kinetics are
    // autonomous).
    let oracle_states: Vec<(f64, f64)> = {
        let mut a = 0.0_f64;
        let mut time = 0.0_f64;
        let mut results = Vec::new();
        let mut doses = dose_events.iter().peekable();
        let mut observations = observation_times.iter().peekable();
        loop {
            let next_dose = doses.peek().map(|(t, _)| *t);
            let next_observation = observations.peek().copied().copied();
            let next = match (next_dose, next_observation) {
                (Some(d), Some(o)) => d.min(o),
                (Some(d), None) => d,
                (None, Some(o)) => o,
                (None, None) => break,
            };
            let dt = next - time;
            if dt > 0.0 {
                a = michaelis_menten_state(vmax, km, a, dt);
            }
            time = next;
            if next_dose == Some(next) {
                let (_, amount) = doses.next().unwrap();
                a += amount;
            }
            if next_observation == Some(next) {
                observations.next();
                results.push((time, a));
            }
        }
        results
    };

    let second_dose_time = dose_events[1].0;

    let mut rows = Vec::new();
    let mut state_max_abs_error: f64 = 0.0;
    let mut sensitivity_max_abs_error: f64 = 0.0;
    for (record, (oracle_time, oracle_a)) in production.iter().zip(oracle_states.iter()) {
        let time = record.prediction.time;
        assert!((time - oracle_time).abs() < 1e-12);
        let oracle_concentration = oracle_a / v;
        let state_error = (record.prediction.prediction - oracle_concentration).abs();
        state_max_abs_error = state_max_abs_error.max(state_error);

        let mut sensitivity_error = None;
        if time < second_dose_time {
            let (a, [d_vmax, d_km]) =
                michaelis_menten_state_and_sensitivity(vmax, km, dose_events[0].1, time);
            let conc = a / v;
            assert!((conc - oracle_concentration).abs() < 1e-9);
            // [log Vmax, log Km, log V, eta_Vmax] — see module doc comment for the log-V and
            // exponential-fixed-point (Vmax cluster) derivations.
            let oracle_fixed_log = vec![d_vmax / v * vmax, d_km / v * km, -conc];
            let oracle_eta = d_vmax / v * vmax;
            let fixed_log_error = max_abs_error(&record.fixed_log_derivatives, &oracle_fixed_log);
            let eta_error = (record.eta_derivatives[0] - oracle_eta).abs();
            let error = fixed_log_error.max(eta_error);
            sensitivity_max_abs_error = sensitivity_max_abs_error.max(error);
            sensitivity_error = Some(error);
        }

        rows.push(serde_json::json!({
            "time": time,
            "production_state": record.prediction.prediction,
            "oracle_state": oracle_concentration,
            "state_abs_error": state_error,
            "sensitivity_max_abs_error": sensitivity_error,
        }));
    }

    let report = serde_json::json!({
        "description": "one_compartment_michaelis_menten production state across a two-dose event sequence + first-order [log Vmax, log Km, log V, eta_Vmax] sensitivities on the first dosing segment, vs. mantra_reference::nonlinear_ode's independent Lambert-W oracle.",
        "fixture": "fixtures/one_compartment_michaelis_menten_multi_dose.model.json + fixtures/one_compartment_michaelis_menten_multi_dose.events.json",
        "parameters": {"VMAX": vmax, "KM": km, "V": v},
        "state_max_abs_error": state_max_abs_error,
        "sensitivity_max_abs_error": sensitivity_max_abs_error,
        "rows": rows,
    });

    println!(
        "one_compartment_michaelis_menten_multi_dose: state_max_abs_error={:e} sensitivity_max_abs_error={:e}",
        state_max_abs_error, sensitivity_max_abs_error
    );
    fs::create_dir_all("validation/michaelis_menten/reports").expect("create report directory");
    let path =
        "validation/michaelis_menten/reports/one_compartment_michaelis_menten_multi_dose.json";
    fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");
}
