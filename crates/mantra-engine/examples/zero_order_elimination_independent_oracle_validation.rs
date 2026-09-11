//! Independent-oracle validation for the closed-form `one_compartment_zero_order_elimination`
//! executor (issue #63): state across an **arbitrary multi-dose** bolus event sequence —
//! including a later dose reviving the compartment after it has hit exactly zero — and
//! first-order `[fixed_log; eta]` sensitivities on the first dosing segment, checked against
//! `mantra_reference::zero_order_elimination`'s independent, hand-derived oracle (see that
//! module's doc comment for why this is a genuinely separate code path from production's
//! `DualNumber::max`-based clamp, not a second call into the same primitive).
//!
//! **Scope**: state is validated across the *entire* two-dose trajectory (chaining the oracle's
//! own value function segment-by-segment exactly like production's `propagate` does — valid since
//! the kinetics are autonomous), including three observations straddling *each* dose's
//! elimination time (`t=4,5,6` around the first dose's `t*=5`; `t=12,13,14` around the second
//! dose's `t*=13`) — directly exercising issue #63's "observation exactly at, just before, and
//! just after the elimination time" requirement, twice over (once as a fresh dose, once as a
//! revival after depletion). Sensitivities are validated only on the *first* segment (`t < 10`,
//! before the second dose): the oracle's sensitivity function assumes a zero-sensitivity initial
//! condition, appropriate for the first dose (a plain data amount) but not the second (whose
//! effective initial state carries nonzero sensitivity inherited from the first segment) without
//! extending the oracle — the same established scope limit
//! `michaelis_menten_independent_oracle_validation.rs` and `validation/mammillary/README.md`
//! document for exactly the same reason.
//!
//! This fixture declares a `volume` individual parameter (`central_concentration = A(t)/V`); `V`
//! enters the joint `[log K0, log V, eta_K0]` gradient only through that division, so its
//! derivative is the closed-form identity `d(conc)/d(log V) = -conc` (`conc = A/V`; `A` has no `V`
//! dependence at all) — independently derivable in one line, not routed through the oracle.
//!
//! Run with `cargo run --release -p mantra-engine --example zero_order_elimination_independent_oracle_validation`
//! and commit the regenerated `validation/zero_order_elimination/reports/*.json` whenever the
//! underlying algorithms change enough to move the numbers.

use std::fs;

use mantra_data::{compile_events, load_event_document, EventKind};
use mantra_engine::simulate_subject_with_sensitivities;
use mantra_model::{load_model_package, GenericOdeSolverPolicy};
use mantra_reference::zero_order_elimination::{
    zero_order_elimination_state, zero_order_elimination_state_and_sensitivity,
};

fn max_abs_error(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn main() {
    let model_bytes = include_bytes!(
        "../../../fixtures/one_compartment_zero_order_elimination_multi_dose.model.json"
    );
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let events_bytes = include_bytes!(
        "../../../fixtures/one_compartment_zero_order_elimination_multi_dose.events.json"
    );
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let (k0, v) = (20.0, 50.0);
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
                a = zero_order_elimination_state(k0, a, dt);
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
            let (a, d_k0) =
                zero_order_elimination_state_and_sensitivity(k0, dose_events[0].1, time);
            let conc = a / v;
            assert!((conc - oracle_concentration).abs() < 1e-9);
            // [log K0, log V, eta_K0] — see module doc comment for the log-V identity and the
            // exponential-fixed-point (K0 cluster) derivation.
            let oracle_fixed_log = vec![d_k0 / v * k0, -conc];
            let oracle_eta = d_k0 / v * k0;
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
        "description": "one_compartment_zero_order_elimination production state across a two-dose event sequence (including a revival dose after full depletion) + first-order [log K0, log V, eta_K0] sensitivities on the first dosing segment, vs. mantra_reference::zero_order_elimination's independent, hand-derived clamp oracle.",
        "fixture": "fixtures/one_compartment_zero_order_elimination_multi_dose.model.json + fixtures/one_compartment_zero_order_elimination_multi_dose.events.json",
        "parameters": {"K0": k0, "V": v},
        "state_max_abs_error": state_max_abs_error,
        "sensitivity_max_abs_error": sensitivity_max_abs_error,
        "rows": rows,
    });

    println!(
        "one_compartment_zero_order_elimination_multi_dose: state_max_abs_error={:e} sensitivity_max_abs_error={:e}",
        state_max_abs_error, sensitivity_max_abs_error
    );
    fs::create_dir_all("validation/zero_order_elimination/reports")
        .expect("create report directory");
    let path = "validation/zero_order_elimination/reports/one_compartment_zero_order_elimination_multi_dose.json";
    fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");
}
