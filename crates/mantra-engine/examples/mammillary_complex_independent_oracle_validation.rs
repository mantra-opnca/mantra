//! Issue #171: a complex administration on `mammillary_linear` (a Savic transit share and a late
//! zero-order depot share of the same dose) against two independent oracles from
//! `mantra-reference`, which share no algorithm with the production kernel:
//!
//! - **Oracle A (superposition):** the transit share by adaptive-Simpson quadrature of the Gamma
//!   input against the disposition modes (`transit_absorption_multi_dose_quadrature`), plus the
//!   depot share by the matrix exponential (`ode::expm`) of the depot-and-disposition system with
//!   its constant release input as an augmented column, stepped edge to edge.
//! - **Oracle B (one ODE):** the whole system `[central, peripheral, depot]` integrated by RK4 with
//!   the transit input as a forcing term (`generic_ode_transit`), at a fixed small step.
//!
//! The production eta derivatives (every individual parameter carries a random effect here, so
//! they reach the transit rate and shape, the depot rate, the split fraction and the release
//! duration and lag) are held to Richardson-extrapolated central differences of oracle A.
//!
//! Writes `validation/mammillary/reports/mammillary_complex_transit_late_depot.json`.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord};
use mantra_engine::{simulate_subject, simulate_subject_with_sensitivities};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_reference::generic_ode_transit::{
    integrate_transit_forced_ode, transit_forcing_reference,
};
use mantra_reference::ode::expm;
use mantra_reference::transit_absorption::transit_absorption_multi_dose_quadrature;
use mantra_types::SubjectId;
use serde_json::{json, Value};

const REPORT: &str = "validation/mammillary/reports/mammillary_complex_transit_late_depot.json";
const DOSES: [(f64, f64); 3] = [(0.0, 100.0), (12.0, 80.0), (24.0, 60.0)];
const PARAMETERS: [&str; 10] = [
    "CL", "V", "Q", "VP", "KTR", "NTR", "KA_LATE", "F_LATE", "D_LATE", "LAG_LATE",
];
const TYPICAL: [f64; 10] = [4.0, 30.0, 6.0, 50.0, 2.5, 3.5, 0.6, 0.3, 3.0, 4.0];

/// The fixture with a random effect on every individual parameter (`theta * exp(eta)`, the
/// transit fraction the complement of the late one).
fn model() -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/mammillary_complex_transit_late_depot.model.json"
    ))
    .unwrap();
    let model = &mut document["scientific_model"];
    let effects: Vec<String> = PARAMETERS.iter().map(|id| format!("ETA_{id}")).collect();
    let covariance: Vec<Vec<f64>> = (0..PARAMETERS.len())
        .map(|i| {
            (0..PARAMETERS.len())
                .map(|j| if i == j { 0.04 } else { 0.0 })
                .collect()
        })
        .collect();
    model["random_effects"] = json!([{"id": "IIV", "effects": effects, "covariance": covariance}]);
    let lognormal = |id: &str| {
        json!({"op": "multiply", "args": [
            {"op": "fixed", "id": id},
            {"op": "exp", "arg": {"op": "random_effect", "id": format!("ETA_{id}")}}]})
    };
    for parameter in model["individual_parameters"].as_array_mut().unwrap() {
        let id = parameter["id"]
            .as_str()
            .unwrap()
            .trim_end_matches("_i")
            .to_string();
        parameter["expression"] = if id == "F_TRANSIT" {
            json!({"op": "subtract", "left": {"op": "constant", "value": 1.0},
                   "right": lognormal("F_LATE")})
        } else {
            lognormal(&id)
        };
    }
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// Observation times: a dense grid plus points either side of every release-window edge
/// (`dose + lag`, `dose + lag + duration`) at the typical values.
fn times() -> Vec<f64> {
    let mut times: Vec<f64> = (1..=144).map(|i| f64::from(i) * 0.25).collect();
    for (dose, _) in DOSES {
        for edge in [dose + 4.0, dose + 7.0] {
            times.extend([edge - 1e-3, edge + 1e-3]);
        }
    }
    times.retain(|t| DOSES.iter().all(|(dose, _)| (t - dose).abs() > 1e-9));
    times.sort_by(f64::total_cmp);
    times
}

fn subject(times: &[f64]) -> mantra_data::SubjectEvents {
    let record = |row: usize, time: f64, event: EventKind| EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("oracle".into()),
        time,
        order: matches!(event, EventKind::Dose { .. }).then_some(0),
        source_row: row,
        event,
    };
    let mut records: Vec<EventRecord> = DOSES
        .iter()
        .enumerate()
        .map(|(row, (time, amount))| {
            record(
                row,
                *time,
                EventKind::Dose {
                    administration: DoseAdministration::Extravascular,
                    amount: Some(*amount),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            )
        })
        .collect();
    records.extend(
        times
            .iter()
            .enumerate()
            .map(|(i, t)| record(100 + i, *t, EventKind::Observation { value: 1.0 })),
    );
    compile_events(&records).unwrap().subjects.remove(0)
}

/// The individual values at `eta`, in `PARAMETERS` order.
fn individual(eta: &[f64]) -> [f64; 10] {
    let mut values = TYPICAL;
    for (value, e) in values.iter_mut().zip(eta) {
        *value *= mantra_types::math::exp(*e);
    }
    values
}

/// The release windows `(open, close, rate)` of the late depot's shares at `p`.
fn windows(p: &[f64; 10]) -> Vec<(f64, f64, f64)> {
    let [_, _, _, _, _, _, _, f_late, duration, lag] = *p;
    DOSES
        .iter()
        .map(|(time, amount)| {
            (
                time + lag,
                time + lag + duration,
                amount * f_late / duration,
            )
        })
        .collect()
}

/// Oracle A at `p`: `(transit share, depot share)` of the central concentration at each time.
fn oracle_a(p: &[f64; 10], times: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let [cl, v, q, vp, ktr, n, ka, f_late, ..] = *p;
    let transit_doses: Vec<(f64, f64)> = DOSES
        .iter()
        .map(|(time, amount)| (*time, amount * (1.0 - f_late)))
        .collect();
    let transit = times
        .iter()
        .map(|t| {
            transit_absorption_multi_dose_quadrature(
                &transit_doses,
                None,
                ktr,
                n,
                cl,
                v,
                &[(q, vp)],
                *t,
            )
        })
        .collect();
    // The depot share: x = [central, peripheral, depot, 1], with the release rate in force as the
    // depot's input column, stepped exactly between consecutive edges and observation times.
    let windows = windows(p);
    let rate_at = |t: f64| -> f64 {
        windows
            .iter()
            .filter(|(open, close, _)| *open <= t && t < *close)
            .map(|(_, _, rate)| rate)
            .sum()
    };
    let mut edges: Vec<f64> = windows
        .iter()
        .flat_map(|(open, close, _)| [*open, *close])
        .chain(times.iter().copied())
        .collect();
    edges.push(0.0);
    edges.sort_by(f64::total_cmp);
    edges.dedup();
    let mut state = vec![0.0, 0.0, 0.0, 1.0];
    let mut depot = Vec::with_capacity(times.len());
    let mut next = times.iter().peekable();
    for pair in edges.windows(2) {
        let (from, to) = (pair[0], pair[1]);
        let rate = rate_at(0.5 * (from + to));
        let system = vec![
            vec![-(cl + q) / v, q / vp, ka, 0.0],
            vec![q / v, -q / vp, 0.0, 0.0],
            vec![0.0, 0.0, -ka, rate],
            vec![0.0, 0.0, 0.0, 0.0],
        ];
        let step = expm(&system, to - from);
        state = step
            .iter()
            .map(|row| row.iter().zip(&state).map(|(a, x)| a * x).sum())
            .collect();
        if next.peek().is_some_and(|t| **t == to) {
            next.next();
            depot.push(state[0] / v);
        }
    }
    (transit, depot)
}

/// Oracle B at `p`: one RK4 integration of the forced system, at step `h` or finer.
fn oracle_b(p: &[f64; 10], times: &[f64], h: f64) -> Vec<f64> {
    let [cl, v, q, vp, ktr, n, ka, f_late, ..] = *p;
    let transit_doses: Vec<(f64, f64)> = DOSES
        .iter()
        .map(|(time, amount)| (*time, amount * (1.0 - f_late)))
        .collect();
    let windows = windows(p);
    let mut edges: Vec<f64> = windows
        .iter()
        .flat_map(|(open, close, _)| [*open, *close])
        .chain(DOSES.iter().map(|(time, _)| *time))
        .chain(times.iter().copied())
        .collect();
    edges.sort_by(f64::total_cmp);
    edges.dedup();
    let mut state = vec![0.0, 0.0, 0.0];
    let mut out = Vec::with_capacity(times.len());
    let mut next = times.iter().peekable();
    for pair in edges.windows(2) {
        let (from, to) = (pair[0], pair[1]);
        let middle = 0.5 * (from + to);
        let release: f64 = windows
            .iter()
            .filter(|(open, close, _)| *open <= middle && middle < *close)
            .map(|(_, _, rate)| rate)
            .sum();
        let rhs = |t: f64, y: &[f64]| {
            let input = transit_forcing_reference(&transit_doses, ktr, n, 1.0, t);
            vec![
                input + ka * y[2] - (cl + q) / v * y[0] + q / vp * y[1],
                q / v * y[0] - q / vp * y[1],
                release - ka * y[2],
            ]
        };
        let steps = (((to - from) / h).ceil() as usize).max(1);
        state = integrate_transit_forced_ode(rhs, from, &state, to, steps);
        if next.peek().is_some_and(|t| **t == to) {
            next.next();
            out.push(state[0] / v);
        }
    }
    out
}

fn max_relative(got: &[f64], want: &[f64]) -> f64 {
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / w.abs().max(1e-12))
        .fold(0.0, f64::max)
}

fn max_absolute(got: &[f64], want: &[f64]) -> f64 {
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0, f64::max)
}

fn main() {
    let plan = model();
    let times = times();
    let subject = subject(&times);
    let solver = GenericOdeSolverPolicy::default();
    let eta = [
        0.05, -0.04, 0.03, 0.02, -0.06, 0.04, 0.05, -0.03, 0.06, -0.02,
    ];
    let production: Vec<f64> = simulate_subject(&plan, &subject, &eta, solver)
        .unwrap()
        .iter()
        .map(|p| p.prediction)
        .collect();
    let p = individual(&eta);
    let (transit, depot) = oracle_a(&p, &times);
    let total_a: Vec<f64> = transit.iter().zip(&depot).map(|(a, b)| a + b).collect();
    let total_b = oracle_b(&p, &times, 2e-4);
    let total_b_coarse = oracle_b(&p, &times, 4e-4);

    // First-order sensitivities against Richardson-extrapolated central differences of oracle A.
    let sensitivities = simulate_subject_with_sensitivities(&plan, &subject, &eta, solver).unwrap();
    let oracle_at = |eta: &[f64]| {
        let (transit, depot) = oracle_a(&individual(eta), &times);
        transit
            .iter()
            .zip(&depot)
            .map(|(a, b)| a + b)
            .collect::<Vec<f64>>()
    };
    let central = |coordinate: usize, step: f64| -> Vec<f64> {
        let mut plus = eta.to_vec();
        let mut minus = eta.to_vec();
        plus[coordinate] += step;
        minus[coordinate] -= step;
        oracle_at(&plus)
            .iter()
            .zip(oracle_at(&minus))
            .map(|(a, b)| (a - b) / (2.0 * step))
            .collect()
    };
    let mut sensitivity_rows = Vec::new();
    let mut sensitivity_max = 0.0_f64;
    for (coordinate, name) in PARAMETERS.iter().enumerate() {
        let coarse = central(coordinate, 2e-3);
        let fine = central(coordinate, 1e-3);
        let extrapolated: Vec<f64> = coarse
            .iter()
            .zip(&fine)
            .map(|(c, f)| (4.0 * f - c) / 3.0)
            .collect();
        let analytic: Vec<f64> = sensitivities
            .iter()
            .map(|s| s.eta_derivatives[coordinate])
            .collect();
        let scale = analytic.iter().map(|a| a.abs()).fold(0.0, f64::max);
        let error = max_absolute(&analytic, &extrapolated);
        sensitivity_max = sensitivity_max.max(error / scale);
        sensitivity_rows.push(json!({
            "parameter": name,
            "max_abs_error": error,
            "max_abs_derivative": scale,
            "relative_to_largest": error / scale,
        }));
    }

    let rows: Vec<Value> = times
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 4 == 3)
        .map(|(i, t)| {
            json!({
                "time": t,
                "production": production[i],
                "oracle_a": total_a[i],
                "oracle_b": total_b[i],
                "transit_share": transit[i],
                "depot_share": depot[i],
            })
        })
        .collect();
    let report = json!({
        "issue": 171,
        "fixture": "fixtures/mammillary_complex_transit_late_depot.model.json",
        "design": {
            "doses": DOSES.iter().map(|(t, a)| json!({"time": t, "amount": a})).collect::<Vec<_>>(),
            "observations": times.len(),
            "eta": eta,
            "parameters": PARAMETERS,
        },
        "state": {
            "oracle_a_max_relative_error": max_relative(&production, &total_a),
            "oracle_b_max_relative_error": max_relative(&production, &total_b),
            "oracle_b_step_halving_change": max_relative(&total_b, &total_b_coarse),
            "oracle_a_vs_b_max_relative_difference": max_relative(&total_a, &total_b),
        },
        "first_order": {
            "reference": "Richardson-extrapolated central differences of oracle A (steps 2e-3, 1e-3)",
            "max_error_relative_to_largest": sensitivity_max,
            "parameters": sensitivity_rows,
        },
        "rows": rows,
    });
    println!(
        "complex administration: oracle A {:.1e}, oracle B {:.1e}, first order {:.1e}",
        report["state"]["oracle_a_max_relative_error"]
            .as_f64()
            .unwrap(),
        report["state"]["oracle_b_max_relative_error"]
            .as_f64()
            .unwrap(),
        sensitivity_max,
    );
    std::fs::create_dir_all("validation/mammillary/reports").unwrap();
    std::fs::write(
        REPORT,
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
    println!("wrote {REPORT}");
}
