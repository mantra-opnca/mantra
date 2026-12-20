//! Independent-oracle validation for the closed-form `mammillary_linear` executor (issue #32):
//! state across each fixture's full arbitrary multi-dose event sequence, and first-order
//! `[fixed_log; eta]` sensitivities on the first dosing segment, checked against
//! `mantra_reference::ode`'s closed-form matrix-exponential oracle — an algorithmically
//! independent evaluation (deterministic scaling-and-squaring `expm`, never the production
//! Faddeev-LeVerrier + closed-form-root + Sylvester-formula pipeline in
//! `mantra_engine::mammillary`; see that module's doc comment and AGENTS.md).
//!
//! The oracle's system matrices below are hand-derived directly from each fixture's own known
//! mammillary structure — never from the compiled model's individual-parameter expressions, which
//! would defeat the independence this validation is for.
//!
//! **Scope**: state is validated across the *entire* multi-dose trajectory (the actual "arbitrary
//! dosing" claim), by stepping the oracle's own `expm` segment-by-segment with the same dose/
//! infusion/gut accounting the production event loop uses. Sensitivities are validated only on
//! observations within the *first* dosing segment: `mantra_reference::ode::linear_ode_state_and_sensitivity`
//! assumes a zero-sensitivity initial condition (appropriate for a fresh bolus/infusion/gut dose,
//! since a dose amount is data, not a parameter) and cannot represent the sensitivity a state
//! carries into a *later* segment without extending that oracle function — out of scope here.
//! Correctness of sensitivities *after* the first segment follows from forward-mode
//! differentiation's compositional exactness applied to a `propagate` step already shown correct
//! here, not from a second independent re-derivation; `validation/mammillary/README.md`'s
//! Capability boundary section names this explicitly. This exactly mirrors
//! `ode_independent_oracle_validation.rs`'s own scope (also a single bolus from `t=0`).
//!
//! The two depot fixtures (`mammillary_dual_absorption`, `mammillary_multi_depot_absorption`,
//! issue #32's zero-to-first-order/multi-depot follow-on to the three fixtures above) are
//! validated across their full multi-dose trajectories via `augment_with_depots` below — folding
//! every depot into one joint augmented system and propagating it with plain `expm`, deliberately
//! never using `mantra_engine::mammillary`'s block-triangular decomposition (central+peripheral
//! eigendecomposition, each depot superposed via two `segment_convolution` evaluations — see that
//! module's doc comment) even though the two are mathematically equivalent.
//!
//! `mammillary_dual_absorption` (no `dose_fraction`) also gets first-order `[fixed_log; eta]`
//! sensitivity validation on its first infusion segment, exactly like the three fixtures above —
//! the derivative-correctness check the unit-level closed-form cross-check doesn't cover (that
//! test, `mantra_engine::mammillary::tests::propagate_one_compartment_zero_order_depot_matches_hand_derived_closed_form`,
//! only compares values). `mammillary_multi_depot_absorption` is **state only**: its
//! `dose_fraction` is an individual-parameter-derived value that gives the post-dose *initial
//! condition* nonzero sensitivity (`dy0/dFR != 0`), which `linear_ode_state_and_sensitivity`
//! cannot represent (it assumes a zero-sensitivity initial condition, valid for a plain dose
//! amount but not a fractional split) without extending that shared oracle function — see
//! `validation/mammillary/README.md`'s Capability boundary section.
//!
//! Run with `cargo run --release -p mantra-engine --example mammillary_independent_oracle_validation`
//! and commit the regenerated `validation/mammillary/reports/*.json` whenever the underlying
//! algorithms change enough to move the numbers.

use std::fs;

use mantra_data::{compile_events, load_event_document, EventKind};
use mantra_engine::{simulate_subject, simulate_subject_with_sensitivities};
use mantra_model::{load_model_package, GenericOdeSolverPolicy};
use mantra_reference::ode::{expm, linear_ode_state_and_sensitivity, Mat};

/// `A(central_cl, central_v, peripherals)`: central compartment (index 0) plus
/// `peripherals.len()` peripheral compartments (index `1..`), matching
/// `mantra_engine::mammillary`'s own (independently re-derived here) matrix construction.
fn matrix(central_cl: f64, central_v: f64, peripherals: &[(f64, f64)]) -> Mat {
    let n = peripherals.len() + 1;
    let mut a = vec![vec![0.0; n]; n];
    let mut central_outflow = central_cl / central_v;
    for &(q, _) in peripherals {
        central_outflow += q / central_v;
    }
    a[0][0] = -central_outflow;
    for (index, &(q, v)) in peripherals.iter().enumerate() {
        a[0][index + 1] = q / v;
        a[index + 1][0] = q / central_v;
        a[index + 1][index + 1] = -q / v;
    }
    a
}

fn d_matrix_d_central_clearance(central_v: f64, n: usize) -> Mat {
    let mut d = vec![vec![0.0; n]; n];
    d[0][0] = -1.0 / central_v;
    d
}

fn d_matrix_d_central_volume(central_cl: f64, central_v: f64, peripherals: &[(f64, f64)]) -> Mat {
    let n = peripherals.len() + 1;
    let mut d = vec![vec![0.0; n]; n];
    let sum_q: f64 = peripherals.iter().map(|&(q, _)| q).sum();
    d[0][0] = (central_cl + sum_q) / central_v.powi(2);
    for (index, &(q, _)) in peripherals.iter().enumerate() {
        d[index + 1][0] = -q / central_v.powi(2);
    }
    d
}

fn d_matrix_d_peripheral_clearance(index: usize, central_v: f64, v_i: f64, n: usize) -> Mat {
    let mut d = vec![vec![0.0; n]; n];
    d[0][0] = -1.0 / central_v;
    d[0][index + 1] = 1.0 / v_i;
    d[index + 1][0] = 1.0 / central_v;
    d[index + 1][index + 1] = -1.0 / v_i;
    d
}

fn d_matrix_d_peripheral_volume(index: usize, q_i: f64, v_i: f64, n: usize) -> Mat {
    let mut d = vec![vec![0.0; n]; n];
    d[0][index + 1] = -q_i / v_i.powi(2);
    d[index + 1][index + 1] = q_i / v_i.powi(2);
    d
}

/// All `dA/dp` matrices in `[central_clearance, central_volume, peripheral_0.clearance,
/// peripheral_0.volume, ...]` order — the same order `fixed_parameter_ids` (declared parameter
/// order in each fixture) follows, since every fixture declares `CL, V, Q1, V2, ...` in exactly
/// that sequence.
fn derivative_matrices(central_cl: f64, central_v: f64, peripherals: &[(f64, f64)]) -> Vec<Mat> {
    let n = peripherals.len() + 1;
    let mut da = vec![
        d_matrix_d_central_clearance(central_v, n),
        d_matrix_d_central_volume(central_cl, central_v, peripherals),
    ];
    for (index, &(q, v)) in peripherals.iter().enumerate() {
        da.push(d_matrix_d_peripheral_clearance(index, central_v, v, n));
        da.push(d_matrix_d_peripheral_volume(index, q, v, n));
    }
    da
}

/// Prepends a gut compartment (index 0, shifting the central+peripheral block to `1..`) with its
/// own decay `-Ka` and coupling `+Ka` into central — used only for the extravascular-route
/// fixture. `d(augmented)/dKa` is appended last, matching that fixture's `Ka` being the last
/// declared structural parameter.
fn augment_with_gut(a: &Mat, da: &[Mat], ka: f64) -> (Mat, Vec<Mat>) {
    let n = a.len();
    let mut augmented = vec![vec![0.0; n + 1]; n + 1];
    augmented[0][0] = -ka;
    augmented[1][0] = ka;
    for i in 0..n {
        for j in 0..n {
            augmented[i + 1][j + 1] = a[i][j];
        }
    }
    let mut augmented_da: Vec<Mat> = da
        .iter()
        .map(|d| {
            let mut ad = vec![vec![0.0; n + 1]; n + 1];
            for i in 0..n {
                for j in 0..n {
                    ad[i + 1][j + 1] = d[i][j];
                }
            }
            ad
        })
        .collect();
    let mut d_ka = vec![vec![0.0; n + 1]; n + 1];
    d_ka[0][0] = -1.0;
    d_ka[1][0] = 1.0;
    augmented_da.push(d_ka);
    (augmented, augmented_da)
}

/// Embeds `m` (size `n`) into the top-left of a zero `new_size x new_size` matrix — used to carry
/// a `dA/dp` derivative matrix along as `A` itself grows (depot/constant-source augmentation),
/// since a fixed structural parameter's derivative is zero in every dimension it doesn't appear in.
fn pad_matrix(m: &Mat, new_size: usize) -> Mat {
    let n = m.len();
    let mut padded = vec![vec![0.0; new_size]; new_size];
    for i in 0..n {
        for j in 0..n {
            padded[i][j] = m[i][j];
        }
    }
    padded
}

/// `d(augmented)/d(depot_rates[i])`, for the `augment_with_depots` construction: `-1` on the
/// depot's own diagonal, `+1` on central's coupling from it.
fn d_matrix_d_depot_rate(depot_index: usize, total: usize) -> Mat {
    let mut d = vec![vec![0.0; total]; total];
    d[depot_index][depot_index] = -1.0;
    d[0][depot_index] = 1.0;
    d
}

/// Appends `depot_rates.len()` depot dimensions after `a`'s own (central+peripheral), each
/// decaying at its own rate into central (row/column 0) — an independent re-derivation of
/// `mantra_engine::mammillary`'s depot machinery via brute-force `expm` on one joint augmented
/// system, rather than that module's block-triangular decomposition (central+peripheral
/// eigendecomposition, depots superposed via `segment_convolution`): this oracle never exploits
/// that structure, so it is algorithmically independent of it, not just a relabeling.
fn augment_with_depots(a: &Mat, depot_rates: &[f64]) -> Mat {
    let n = a.len();
    let total = n + depot_rates.len();
    let mut augmented = vec![vec![0.0; total]; total];
    for i in 0..n {
        for j in 0..n {
            augmented[i][j] = a[i][j];
        }
    }
    for (index, &rate) in depot_rates.iter().enumerate() {
        let depot_index = n + index;
        augmented[depot_index][depot_index] = -rate;
        augmented[0][depot_index] = rate;
    }
    augmented
}

/// Appends a constant-source dimension (state fixed at `1.0`) feeding `rate` into `target` — used
/// to represent infusion forcing as an autonomous linear system for `expm`/
/// `linear_ode_state_and_sensitivity`, which both assume `dy/dt = a*y` with no explicit forcing
/// term.
fn augment_with_constant_source(a: &Mat, target: usize, rate: f64) -> Mat {
    let n = a.len();
    let mut augmented = vec![vec![0.0; n + 1]; n + 1];
    for i in 0..n {
        for j in 0..n {
            augmented[i][j] = a[i][j];
        }
    }
    augmented[target][n] = rate;
    augmented
}

fn max_abs_error(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

struct FixtureReport {
    name: &'static str,
    report: serde_json::Value,
}

/// State-only oracle trajectory for the two-compartment (bolus) fixture: steps `expm` across
/// every inter-event segment exactly like `mantra_engine::mammillary`'s production event loop,
/// accumulating bolus amounts into the central compartment at each dose.
fn oracle_state_trajectory(
    a: &Mat,
    dose_times_and_amounts: &[(f64, f64)],
    observation_times: &[f64],
) -> Vec<(f64, Vec<f64>)> {
    let n = a.len();
    let mut state = vec![0.0; n];
    let mut time = 0.0;
    let mut results = Vec::new();
    let mut doses = dose_times_and_amounts.iter().peekable();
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
            state = {
                let expa = expm(a, dt);
                (0..n)
                    .map(|i| (0..n).map(|j| expa[i][j] * state[j]).sum())
                    .collect()
            };
        }
        time = next;
        if next_dose == Some(next) {
            let (_, amount) = doses.next().unwrap();
            state[0] += amount;
        }
        if next_observation == Some(next) {
            observations.next();
            results.push((time, state.clone()));
        }
    }
    results
}

fn validate_two_compartment() -> FixtureReport {
    let model_bytes = include_bytes!("../../../fixtures/mammillary_two_compartment.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let events_bytes = include_bytes!("../../../fixtures/mammillary_two_compartment.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let (central_cl, central_v) = (1.0, 10.0);
    let peripherals = [(2.0, 5.0)];
    let a = matrix(central_cl, central_v, &peripherals);
    let da = derivative_matrices(central_cl, central_v, &peripherals);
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
    let oracle_states = oracle_state_trajectory(&a, &dose_events, &observation_times);

    let first_dose_boundary = dose_events[1].0; // second bolus time; sensitivities valid strictly before it.
    let y0 = vec![dose_events[0].1, 0.0];

    let mut rows = Vec::new();
    let mut state_max_abs_error: f64 = 0.0;
    let mut sensitivity_max_abs_error: f64 = 0.0;
    for (record, (oracle_time, oracle_state)) in production.iter().zip(oracle_states.iter()) {
        let time = record.prediction.time;
        assert!((time - oracle_time).abs() < 1e-12);
        let oracle_central = oracle_state[0] / central_v;
        let state_error = (record.prediction.prediction - oracle_central).abs();
        state_max_abs_error = state_max_abs_error.max(state_error);

        let mut sensitivity_error = None;
        if time < first_dose_boundary {
            let (y, sensitivity) = linear_ode_state_and_sensitivity(&a, &da, &y0, time);
            let oracle_concentration = y[0] / central_v;
            assert!((oracle_concentration - oracle_central).abs() < 1e-9);
            let oracle_fixed_log = vec![
                sensitivity[0][0] / central_v * central_cl,
                (sensitivity[1][0] * central_v - y[0]) / central_v.powi(2) * central_v,
                sensitivity[2][0] / central_v * peripherals[0].0,
                sensitivity[3][0] / central_v * peripherals[0].1,
            ];
            let oracle_eta = oracle_fixed_log[0];
            let fixed_log_error = max_abs_error(&record.fixed_log_derivatives, &oracle_fixed_log);
            let eta_error = (record.eta_derivatives[0] - oracle_eta).abs();
            let error = fixed_log_error.max(eta_error);
            sensitivity_max_abs_error = sensitivity_max_abs_error.max(error);
            sensitivity_error = Some(error);
        }

        rows.push(serde_json::json!({
            "time": time,
            "production_state": record.prediction.prediction,
            "oracle_state": oracle_central,
            "state_abs_error": state_error,
            "sensitivity_max_abs_error": sensitivity_error,
        }));
    }

    let report = serde_json::json!({
        "description": "mammillary_linear (1 peripheral, IV bolus, quadratic root solver) production state across the full two-dose event sequence + first-order [fixed_log; eta] sensitivities on the first dosing segment, vs. mantra_reference::ode's independent expm oracle.",
        "fixture": "fixtures/mammillary_two_compartment.model.json + fixtures/mammillary_two_compartment.events.json",
        "parameters": {"CL": central_cl, "V": central_v, "Q1": peripherals[0].0, "V2": peripherals[0].1},
        "state_max_abs_error": state_max_abs_error,
        "sensitivity_max_abs_error": sensitivity_max_abs_error,
        "rows": rows,
    });
    FixtureReport {
        name: "mammillary_two_compartment",
        report,
    }
}

fn validate_three_compartment() -> FixtureReport {
    let model_bytes = include_bytes!("../../../fixtures/mammillary_three_compartment.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let events_bytes = include_bytes!("../../../fixtures/mammillary_three_compartment.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let (central_cl, central_v) = (2.0, 15.0);
    let peripherals = [(3.0, 8.0), (1.5, 25.0)];
    let a = matrix(central_cl, central_v, &peripherals);
    let da = derivative_matrices(central_cl, central_v, &peripherals);
    let eta = vec![0.0];

    let production = simulate_subject_with_sensitivities(
        &plan,
        subject,
        &eta,
        GenericOdeSolverPolicy::default(),
    )
    .expect("production prediction + sensitivities");

    // Oracle state trajectory: step through infusion on/off segments explicitly (no bolus/gut
    // dosing in this fixture).
    let n = a.len();
    let mut state = vec![0.0; n];
    let mut time = 0.0;
    let mut infusion_rate = 0.0_f64;
    let mut oracle_states = Vec::new();
    let lowered = mantra_data::lower_doses_for_execution(subject).expect("lower unified doses");
    for record in &lowered.events {
        let dt = record.time - time;
        if dt > 0.0 {
            let augmented = augment_with_constant_source(&a, 0, infusion_rate);
            let mut z0 = state.clone();
            z0.push(1.0);
            let expa = expm(&augmented, dt);
            let z: Vec<f64> = (0..n + 1)
                .map(|i| (0..n + 1).map(|j| expa[i][j] * z0[j]).sum())
                .collect();
            state = z[..n].to_vec();
        }
        time = record.time;
        match record.event {
            EventKind::Dose { .. }
            | EventKind::SeriesEvent { .. }
            | EventKind::CovariateValue { .. }
            | EventKind::CovariateMeasurement { .. }
            | EventKind::OccasionSwitch { .. } => {
                unreachable!(
                    "doses, series/covariate events, and occasion switches are lowered above"
                )
            }
            EventKind::AnalysisProbe { .. } => {
                unreachable!("this oracle validation never emits analysis probes")
            }
            EventKind::Reset { .. } | EventKind::StateStart { .. } => {
                unreachable!(
                    "this oracle validation declares no initial_state, reset or state start"
                )
            }
            EventKind::InfusionStart { rate, .. } => infusion_rate += rate,
            EventKind::InfusionStop { rate, .. } => infusion_rate -= rate,
            EventKind::Observation { .. }
            | EventKind::CensoredObservation { .. }
            | EventKind::AggregateObservation { .. }
            | EventKind::MissingObservation
            | EventKind::ExcludedObservation { .. } => {
                oracle_states.push((time, state.clone()));
            }
            _ => {}
        }
    }

    let infusion_stop_time = 4.0; // fixtures/mammillary_three_compartment.events.json's first infusion_stop.
    let augmented_first_segment = augment_with_constant_source(&a, 0, 5.0);
    let mut augmented_da_first_segment: Vec<Mat> = da
        .iter()
        .map(|d| {
            let mut ad = vec![vec![0.0; n + 1]; n + 1];
            for i in 0..n {
                for j in 0..n {
                    ad[i][j] = d[i][j];
                }
            }
            ad
        })
        .collect();
    for d in &mut augmented_da_first_segment {
        d[0].push(0.0);
        d.push(vec![0.0; n + 1]);
    }
    let y0 = vec![0.0; n + 1]; // last entry is the constant-source state, seeded via z0[n]=1.0 below.

    let mut rows = Vec::new();
    let mut state_max_abs_error: f64 = 0.0;
    let mut sensitivity_max_abs_error: f64 = 0.0;
    for (record, (oracle_time, oracle_state)) in production.iter().zip(oracle_states.iter()) {
        let time = record.prediction.time;
        assert!((time - oracle_time).abs() < 1e-12);
        let oracle_central = oracle_state[0] / central_v;
        let state_error = (record.prediction.prediction - oracle_central).abs();
        state_max_abs_error = state_max_abs_error.max(state_error);

        let mut sensitivity_error = None;
        if time < infusion_stop_time {
            let mut z0 = y0.clone();
            z0[n] = 1.0;
            let (y, sensitivity) = linear_ode_state_and_sensitivity(
                &augmented_first_segment,
                &augmented_da_first_segment,
                &z0,
                time,
            );
            let oracle_concentration = y[0] / central_v;
            assert!((oracle_concentration - oracle_central).abs() < 1e-9);
            let oracle_fixed_log = vec![
                sensitivity[0][0] / central_v * central_cl,
                (sensitivity[1][0] * central_v - y[0]) / central_v.powi(2) * central_v,
                sensitivity[2][0] / central_v * peripherals[0].0,
                sensitivity[3][0] / central_v * peripherals[0].1,
                sensitivity[4][0] / central_v * peripherals[1].0,
                sensitivity[5][0] / central_v * peripherals[1].1,
            ];
            let oracle_eta = oracle_fixed_log[0];
            let fixed_log_error = max_abs_error(&record.fixed_log_derivatives, &oracle_fixed_log);
            let eta_error = (record.eta_derivatives[0] - oracle_eta).abs();
            let error = fixed_log_error.max(eta_error);
            sensitivity_max_abs_error = sensitivity_max_abs_error.max(error);
            sensitivity_error = Some(error);
        }

        rows.push(serde_json::json!({
            "time": time,
            "production_state": record.prediction.prediction,
            "oracle_state": oracle_central,
            "state_abs_error": state_error,
            "sensitivity_max_abs_error": sensitivity_error,
        }));
    }

    let report = serde_json::json!({
        "description": "mammillary_linear (2 peripherals, infusion, cubic root solver) production state across the full two-infusion event sequence + first-order [fixed_log; eta] sensitivities on the first infusion segment, vs. mantra_reference::ode's independent expm oracle.",
        "fixture": "fixtures/mammillary_three_compartment.model.json + fixtures/mammillary_three_compartment.events.json",
        "parameters": {"CL": central_cl, "V": central_v, "Q1": peripherals[0].0, "V2": peripherals[0].1, "Q2": peripherals[1].0, "V3": peripherals[1].1},
        "state_max_abs_error": state_max_abs_error,
        "sensitivity_max_abs_error": sensitivity_max_abs_error,
        "rows": rows,
    });
    FixtureReport {
        name: "mammillary_three_compartment",
        report,
    }
}

fn validate_four_compartment_extravascular() -> FixtureReport {
    let model_bytes =
        include_bytes!("../../../fixtures/mammillary_four_compartment_extravascular.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let events_bytes =
        include_bytes!("../../../fixtures/mammillary_four_compartment_extravascular.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let (central_cl, central_v) = (1.5, 12.0);
    let peripherals = [(4.0, 6.0), (2.0, 20.0), (0.8, 30.0)];
    let ka = 0.9;
    let a = matrix(central_cl, central_v, &peripherals);
    let da = derivative_matrices(central_cl, central_v, &peripherals);
    let (augmented, augmented_da) = augment_with_gut(&a, &da, ka);
    let n = augmented.len();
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
            EventKind::ExtravascularDose { amount } => Some((record.time, amount)),
            _ => None,
        })
        .collect();
    let observation_times: Vec<f64> = production.iter().map(|p| p.prediction.time).collect();
    let oracle_states = {
        let mut state = vec![0.0; n];
        let mut time = 0.0;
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
                let expa = expm(&augmented, dt);
                state = (0..n)
                    .map(|i| (0..n).map(|j| expa[i][j] * state[j]).sum())
                    .collect();
            }
            time = next;
            if next_dose == Some(next) {
                let (_, amount) = doses.next().unwrap();
                state[0] += amount; // gut is augmented index 0.
            }
            if next_observation == Some(next) {
                observations.next();
                results.push((time, state.clone()));
            }
        }
        results
    };

    let second_dose_time = dose_events[1].0;
    let mut y0 = vec![0.0; n];
    y0[0] = dose_events[0].1;

    let mut rows = Vec::new();
    let mut state_max_abs_error: f64 = 0.0;
    let mut sensitivity_max_abs_error: f64 = 0.0;
    for (record, (oracle_time, oracle_state)) in production.iter().zip(oracle_states.iter()) {
        let time = record.prediction.time;
        assert!((time - oracle_time).abs() < 1e-12);
        let oracle_central = oracle_state[1] / central_v; // central is augmented index 1.
        let state_error = (record.prediction.prediction - oracle_central).abs();
        state_max_abs_error = state_max_abs_error.max(state_error);

        let mut sensitivity_error = None;
        if time < second_dose_time {
            let (y, sensitivity) =
                linear_ode_state_and_sensitivity(&augmented, &augmented_da, &y0, time);
            let oracle_concentration = y[1] / central_v;
            assert!((oracle_concentration - oracle_central).abs() < 1e-9);
            let mut oracle_fixed_log = vec![
                sensitivity[0][1] / central_v * central_cl,
                (sensitivity[1][1] * central_v - y[1]) / central_v.powi(2) * central_v,
                sensitivity[2][1] / central_v * peripherals[0].0,
                sensitivity[3][1] / central_v * peripherals[0].1,
                sensitivity[4][1] / central_v * peripherals[1].0,
                sensitivity[5][1] / central_v * peripherals[1].1,
                sensitivity[6][1] / central_v * peripherals[2].0,
                sensitivity[7][1] / central_v * peripherals[2].1,
            ];
            oracle_fixed_log.push(sensitivity[8][1] / central_v * ka); // d/d(log Ka)
            let oracle_eta = oracle_fixed_log[0];
            let fixed_log_error = max_abs_error(&record.fixed_log_derivatives, &oracle_fixed_log);
            let eta_error = (record.eta_derivatives[0] - oracle_eta).abs();
            let error = fixed_log_error.max(eta_error);
            sensitivity_max_abs_error = sensitivity_max_abs_error.max(error);
            sensitivity_error = Some(error);
        }

        rows.push(serde_json::json!({
            "time": time,
            "production_state": record.prediction.prediction,
            "oracle_state": oracle_central,
            "state_abs_error": state_error,
            "sensitivity_max_abs_error": sensitivity_error,
        }));
    }

    let report = serde_json::json!({
        "description": "mammillary_linear (3 peripherals, first-order extravascular absorption, Ferrari quartic root solver + Ka-factored gut root) production state across the full two-dose event sequence + first-order [fixed_log; eta] sensitivities on the first dosing segment, vs. mantra_reference::ode's independent expm oracle.",
        "fixture": "fixtures/mammillary_four_compartment_extravascular.model.json + fixtures/mammillary_four_compartment_extravascular.events.json",
        "parameters": {"CL": central_cl, "V": central_v, "Q1": peripherals[0].0, "V2": peripherals[0].1, "Q2": peripherals[1].0, "V3": peripherals[1].1, "Q3": peripherals[2].0, "V4": peripherals[2].1, "Ka": ka},
        "state_max_abs_error": state_max_abs_error,
        "sensitivity_max_abs_error": sensitivity_max_abs_error,
        "rows": rows,
    });
    FixtureReport {
        name: "mammillary_four_compartment_extravascular",
        report,
    }
}

/// Steps `augmented` (central+peripherals+depots) segment-by-segment through `subject`'s full
/// event history, applying bolus/extravascular amounts and zero-order forcing at whichever index
/// `route_bolus`/`route_zero_order` says (mirroring production's own dose-fraction routing, but
/// re-implemented independently here from each fixture's known depot indices/fractions rather
/// than by calling into `mantra_engine::mammillary`), and returns `(time, central/central_v)` at
/// every observation-like event.
fn oracle_depot_state_trajectory(
    augmented: &Mat,
    central_v: f64,
    subject: &mantra_data::SubjectEvents,
    mut route_bolus: impl FnMut(f64) -> Vec<(usize, f64)>,
    mut route_zero_order: impl FnMut(f64) -> Vec<(usize, f64)>,
) -> Vec<(f64, f64)> {
    let n = augmented.len();
    let mut state = vec![0.0; n];
    let mut time = 0.0;
    let mut forcing_rate = vec![0.0; n];
    let mut results = Vec::new();
    let lowered = mantra_data::lower_doses_for_execution(subject).expect("lower unified doses");
    for record in &lowered.events {
        let dt = record.time - time;
        if dt > 0.0 {
            let mut augmented_with_forcing = augmented.clone();
            let mut z0 = state.clone();
            for (index, rate) in forcing_rate.iter().enumerate() {
                if *rate != 0.0 {
                    augmented_with_forcing =
                        augment_with_constant_source(&augmented_with_forcing, index, *rate);
                    z0.push(1.0);
                }
            }
            let expa = expm(&augmented_with_forcing, dt);
            let m = z0.len();
            state = (0..n)
                .map(|i| (0..m).map(|j| expa[i][j] * z0[j]).sum())
                .collect();
        }
        time = record.time;
        match record.event {
            EventKind::Dose { .. }
            | EventKind::SeriesEvent { .. }
            | EventKind::CovariateValue { .. }
            | EventKind::CalendarOrigin { .. }
            | EventKind::CovariateMeasurement { .. }
            | EventKind::OccasionSwitch { .. } => {
                unreachable!(
                    "doses, series/covariate events, and occasion switches are lowered above"
                )
            }
            EventKind::AnalysisProbe { .. } => {
                unreachable!("this oracle validation never emits analysis probes")
            }
            EventKind::Reset { .. } | EventKind::StateStart { .. } => {
                unreachable!(
                    "this oracle validation declares no initial_state, reset or state start"
                )
            }
            EventKind::ExtravascularDose { amount } | EventKind::BolusDose { amount } => {
                for (index, fraction) in route_bolus(amount) {
                    state[index] += amount * fraction;
                }
            }
            EventKind::InfusionStart { rate, .. } => {
                for (index, fraction) in route_zero_order(rate) {
                    forcing_rate[index] += rate * fraction;
                }
            }
            EventKind::InfusionStop { rate, .. } => {
                for (index, fraction) in route_zero_order(rate) {
                    forcing_rate[index] -= rate * fraction;
                }
            }
            EventKind::Observation { .. }
            | EventKind::CensoredObservation { .. }
            | EventKind::AggregateObservation { .. }
            | EventKind::MissingObservation
            | EventKind::ExcludedObservation { .. } => {
                results.push((time, state[0] / central_v));
            }
        }
    }
    results
}

/// Validation of `dosing: zero_order` — a depot receiving constant-rate forcing and decaying
/// first-order into central, superposed on a peripheral. This is the new math this module's
/// predecessor never had (its `gut` scalar was bolus-only): state across the full multi-dose
/// trajectory, *and* first-order `[fixed_log; eta]` sensitivities on the first infusion segment
/// (this fixture has no `dose_fraction`, so — unlike `mammillary_multi_depot_absorption` — the
/// existing zero-initial-sensitivity oracle applies directly, exactly as it does for the three
/// central-infusion/extravascular fixtures above). This is the derivative-correctness check the
/// unit-level closed-form cross-check doesn't cover (that test only compares values).
fn validate_dual_absorption() -> FixtureReport {
    let model_bytes = include_bytes!("../../../fixtures/mammillary_dual_absorption.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let events_bytes = include_bytes!("../../../fixtures/mammillary_dual_absorption.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let (central_cl, central_v) = (1.0, 10.0);
    let peripherals = [(2.0, 5.0)];
    let ka = 0.8;
    let a = matrix(central_cl, central_v, &peripherals);
    let da = derivative_matrices(central_cl, central_v, &peripherals);
    let augmented = augment_with_depots(&a, &[ka]);
    let total = augmented.len();
    let depot_index = a.len(); // central+peripheral block is [0, a.len()); the sole depot follows.
    let augmented_da: Vec<Mat> = da
        .iter()
        .map(|d| pad_matrix(d, total))
        .chain(std::iter::once(d_matrix_d_depot_rate(depot_index, total)))
        .collect();
    let eta = vec![0.0];

    let production = simulate_subject_with_sensitivities(
        &plan,
        subject,
        &eta,
        GenericOdeSolverPolicy::default(),
    )
    .expect("production prediction + sensitivities");
    let oracle_states = oracle_depot_state_trajectory(
        &augmented,
        central_v,
        subject,
        |_| Vec::new(),
        |_| vec![(depot_index, 1.0)],
    );

    let infusion_stop_time = 4.0; // fixtures/mammillary_dual_absorption.events.json's first infusion_stop.
    let augmented_first_segment = augment_with_constant_source(&augmented, depot_index, 5.0);
    let augmented_da_first_segment: Vec<Mat> = augmented_da
        .iter()
        .map(|d| {
            let mut padded = pad_matrix(d, total + 1);
            padded[total] = vec![0.0; total + 1]; // constant-source dimension: zero derivative.
            padded
        })
        .collect();
    let y0 = vec![0.0; total + 1];

    let mut rows = Vec::new();
    let mut state_max_abs_error: f64 = 0.0;
    let mut sensitivity_max_abs_error: f64 = 0.0;
    for (record, (oracle_time, oracle_central)) in production.iter().zip(oracle_states.iter()) {
        let time = record.prediction.time;
        assert!((time - oracle_time).abs() < 1e-12);
        let state_error = (record.prediction.prediction - oracle_central).abs();
        state_max_abs_error = state_max_abs_error.max(state_error);

        let mut sensitivity_error = None;
        if time < infusion_stop_time {
            let mut z0 = y0.clone();
            z0[total] = 1.0;
            let (y, sensitivity) = linear_ode_state_and_sensitivity(
                &augmented_first_segment,
                &augmented_da_first_segment,
                &z0,
                time,
            );
            let oracle_concentration = y[0] / central_v;
            assert!((oracle_concentration - oracle_central).abs() < 1e-9);
            let oracle_fixed_log = vec![
                sensitivity[0][0] / central_v * central_cl,
                (sensitivity[1][0] * central_v - y[0]) / central_v.powi(2) * central_v,
                sensitivity[2][0] / central_v * peripherals[0].0,
                sensitivity[3][0] / central_v * peripherals[0].1,
                sensitivity[4][0] / central_v * ka,
            ];
            let oracle_eta = oracle_fixed_log[0];
            let fixed_log_error = max_abs_error(&record.fixed_log_derivatives, &oracle_fixed_log);
            let eta_error = (record.eta_derivatives[0] - oracle_eta).abs();
            let error = fixed_log_error.max(eta_error);
            sensitivity_max_abs_error = sensitivity_max_abs_error.max(error);
            sensitivity_error = Some(error);
        }

        rows.push(serde_json::json!({
            "time": time,
            "production_state": record.prediction.prediction,
            "oracle_state": oracle_central,
            "state_abs_error": state_error,
            "sensitivity_max_abs_error": sensitivity_error,
        }));
    }

    let report = serde_json::json!({
        "description": "mammillary_linear (1 peripheral, one dosing:zero_order depot, i.e. zero-to-first-order/\"dual\" absorption) production state across the full two-infusion-episode event sequence + first-order [fixed_log; eta] sensitivities on the first infusion segment, vs. an independent expm oracle over the depot-augmented system.",
        "fixture": "fixtures/mammillary_dual_absorption.model.json + fixtures/mammillary_dual_absorption.events.json",
        "parameters": {"CL": central_cl, "V": central_v, "Q1": peripherals[0].0, "V2": peripherals[0].1, "KA": ka},
        "state_max_abs_error": state_max_abs_error,
        "sensitivity_max_abs_error": sensitivity_max_abs_error,
        "rows": rows,
    });
    FixtureReport {
        name: "mammillary_dual_absorption",
        report,
    }
}

/// State-only (see module doc comment) validation of multiple parallel depots splitting one
/// administered dose by `dose_fraction` — the "multiple/parallel depot absorption... mixed single,
/// zero, in various combos" item of issue #32's list (this fixture exercises the dual-first-order
/// combo: two `dosing: bolus` depots with different rate constants and an explicit split).
fn validate_multi_depot_absorption() -> FixtureReport {
    let model_bytes =
        include_bytes!("../../../fixtures/mammillary_multi_depot_absorption.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let events_bytes =
        include_bytes!("../../../fixtures/mammillary_multi_depot_absorption.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let (central_cl, central_v) = (1.5, 8.0);
    let (ka1, ka2) = (1.2, 0.3);
    let (fr1, fr2) = (0.6, 0.4);
    let a = matrix(central_cl, central_v, &[]);
    let augmented = augment_with_depots(&a, &[ka1, ka2]);
    let eta = vec![0.0];

    let production = simulate_subject(&plan, subject, &eta, GenericOdeSolverPolicy::default())
        .expect("production prediction + sensitivities");
    let oracle_states = oracle_depot_state_trajectory(
        &augmented,
        central_v,
        subject,
        |_| vec![(1, fr1), (2, fr2)],
        |_| Vec::new(),
    );

    let mut rows = Vec::new();
    let mut state_max_abs_error: f64 = 0.0;
    for (record, (oracle_time, oracle_central)) in production.iter().zip(oracle_states.iter()) {
        let time = record.time;
        assert!((time - oracle_time).abs() < 1e-12);
        let state_error = (record.prediction - oracle_central).abs();
        state_max_abs_error = state_max_abs_error.max(state_error);
        rows.push(serde_json::json!({
            "time": time,
            "production_state": record.prediction,
            "oracle_state": oracle_central,
            "state_abs_error": state_error,
        }));
    }

    let report = serde_json::json!({
        "description": "mammillary_linear (0 peripherals, two dosing:bolus depots splitting one administered dose by dose_fraction, i.e. dual-first-order multi-depot absorption) production state across the full two-dose event sequence, vs. an independent expm oracle over the depot-augmented system. State only — see module doc comment for why sensitivities aren't compared here.",
        "fixture": "fixtures/mammillary_multi_depot_absorption.model.json + fixtures/mammillary_multi_depot_absorption.events.json",
        "parameters": {"CL": central_cl, "V": central_v, "KA1": ka1, "KA2": ka2, "FR1": fr1, "FR2": fr2},
        "state_max_abs_error": state_max_abs_error,
        "rows": rows,
    });
    FixtureReport {
        name: "mammillary_multi_depot_absorption",
        report,
    }
}

fn main() {
    fs::create_dir_all("validation/mammillary/reports").expect("create report directory");
    for FixtureReport { name, report } in [
        validate_two_compartment(),
        validate_three_compartment(),
        validate_four_compartment_extravascular(),
        validate_dual_absorption(),
    ] {
        println!(
            "{name}: state_max_abs_error={:e} sensitivity_max_abs_error={:e}",
            report["state_max_abs_error"].as_f64().unwrap(),
            report["sensitivity_max_abs_error"].as_f64().unwrap()
        );
        let path = format!("validation/mammillary/reports/{name}.json");
        fs::write(
            &path,
            serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
        )
        .expect("write report");
        println!("wrote {path}");
    }
    let FixtureReport { name, report } = validate_multi_depot_absorption();
    println!(
        "{name}: state_max_abs_error={:e}",
        report["state_max_abs_error"].as_f64().unwrap(),
    );
    let path = format!("validation/mammillary/reports/{name}.json");
    fs::write(
        &path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");
}
