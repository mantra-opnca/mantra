//! Issue #82, stage 4: evidence for the time-to-event families.
//!
//! Writes `validation/tte/reports/evidence.json`: per family the hazard function recovered from the
//! production expressions against its closed form, the model survival against the Kaplan–Meier
//! estimate of simulated right-censored data (with an inverted-direction negative control), the
//! censoring fraction against `S(c)`, interval-censored errors, and parameter recovery through the
//! production optimizer. `validation/scripts/plot_tte.py` renders the figures and README tables from
//! this file and recomputes the Kaplan–Meier curves independently from the raw data it stores.

#[path = "../tests/support/tte.rs"]
mod tte;

use mantra_fit::OptimizerKind;
use mantra_reference::distributions::reference_log_sf;
use serde_json::{json, Value};
use tte::*;

const GRID_POINTS: usize = 160;
const SEEDS: [u64; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 9];
const KM_SEED: u64 = 20260921;

fn quantile(values: &[f64], q: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// The Kaplan–Meier curve evaluated on a grid (the value after the last step at or before `t`).
fn km_on_grid(steps: &[KmStep], grid: &[f64]) -> Vec<f64> {
    grid.iter()
        .map(|&t| {
            steps
                .iter()
                .take_while(|s| s.time <= t)
                .last()
                .map_or(1.0, |s| s.after)
        })
        .collect()
}

fn round6(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}

fn main() {
    let bound = dkw_bound(KM_SUBJECTS, 1e-3);
    let mut families = Vec::new();
    for s in scenarios() {
        let production = Production::new(&s);
        let canonical: Vec<f64> = s.params.iter().map(|(_, v)| *v).collect();
        let reference_survival = |t: f64| {
            reference_log_sf(s.family, t, &canonical)
                .unwrap()
                .unwrap()
                .exp()
        };

        // Hazard and survival curves from the production expressions.
        let grid: Vec<f64> = (1..=GRID_POINTS)
            .map(|i| s.censor * i as f64 / GRID_POINTS as f64)
            .collect();
        let hazard: Vec<f64> = grid.iter().map(|&t| production.hazard(t)).collect();
        let closed: Vec<f64> = grid.iter().map(|&t| closed_form_hazard(&s, t)).collect();
        let hazard_error = hazard
            .iter()
            .zip(&closed)
            .map(|(h, c)| (h - c).abs() / c.abs().max(1e-3))
            .fold(0.0, f64::max);
        let survival: Vec<f64> = grid.iter().map(|&t| production.survival(t)).collect();
        let survival_error = grid
            .iter()
            .zip(&survival)
            .map(|(&t, p)| (p - reference_survival(t)).abs())
            .fold(0.0, f64::max);
        let observed_shape = classify(&hazard);

        // Simulated data through the production simulator, and Kaplan–Meier.
        let draws = simulate(&s, KM_SUBJECTS, KM_SEED);
        let (time, event) = draws.observed();
        let steps = kaplan_meier(&time, &event);
        let gap = sup_gap(&steps, &|t| production.survival(t));
        let (bad_time, bad_event) = draws.inverted();
        let bad_steps = kaplan_meier(&bad_time, &bad_event);
        let bad_gap = sup_gap(&bad_steps, &|t| production.survival(t));
        let expected_censored = production.survival(s.censor);
        let censored = draws.censored.iter().filter(|c| **c).count();
        let n = KM_SUBJECTS as f64;
        let fraction = censored as f64 / n;
        let z = (fraction - expected_censored)
            / (expected_censored * (1.0 - expected_censored) / n).sqrt();

        // Interval-censored contributions against the oracle's survival difference.
        let intervals = [
            (0.1 * s.censor, 0.3 * s.censor),
            (0.4 * s.censor, 0.9 * s.censor),
            (0.2 * s.censor, s.censor),
        ];
        let interval_error = intervals
            .iter()
            .map(|&(l, u)| {
                let mass = reference_survival(l) - reference_survival(u);
                (production.interval_nll(l, u) + mass.ln()).abs()
            })
            .fold(0.0, f64::max);

        // Recovery through the production optimizer.
        let fits: Vec<Recovery> = SEEDS.iter().map(|&seed| recover(&s, seed)).collect();
        let mut recovery = Vec::new();
        let mut push = |parameter: &str, truth: f64, start: f64, estimates: Vec<f64>| {
            recovery.push(json!({
                "parameter": parameter,
                "truth": truth,
                "start": start,
                "median": quantile(&estimates, 0.5),
                "q25": quantile(&estimates, 0.25),
                "q75": quantile(&estimates, 0.75),
                "estimates": estimates,
            }));
        };
        push(
            s.pred_param,
            s.pred_value(),
            DOSE / (s.true_volume() * 1.5),
            fits.iter().map(|f| f.pred_estimate).collect(),
        );
        if let (Some((name, truth)), Some(start)) = (s.shape_param(), s.shape_start) {
            push(
                name,
                truth,
                start,
                fits.iter().map(|f| f.shape_estimate.unwrap()).collect(),
            );
        }

        // A second, structurally different optimizer on the same datasets, as a cross-check.
        let lbfgs: Vec<Recovery> = SEEDS
            .iter()
            .map(|&seed| recover_with(&s, seed, OptimizerKind::Lbfgs))
            .collect();
        let summary = |fits: &[Recovery]| {
            json!({
                "converged": fits.iter().filter(|f| f.converged).count(),
                "worst_gradient_norm": fits.iter().map(|f| f.final_gradient_norm).fold(0.0, f64::max),
                "median_pred": quantile(&fits.iter().map(|f| f.pred_estimate).collect::<Vec<_>>(), 0.5),
            })
        };

        families.push(json!({
            "optimizer_comparison": {"lbfgs": summary(&lbfgs), "rtr": summary(&fits)},
            "label": s.label,
            "family": s.family.name(),
            "parameters": s.params.iter().map(|(n, v)| json!({"name": n, "value": v})).collect::<Vec<_>>(),
            "pred_param": s.pred_param,
            "censor": s.censor,
            "expected_shape": s.shape.name(),
            "observed_shape": observed_shape.name(),
            "hazard": {
                "t": grid,
                "production": hazard,
                "closed_form": closed,
                "max_relative_error": hazard_error,
            },
            "survival": {
                "production": survival,
                "max_abs_error_vs_oracle": survival_error,
            },
            "km": {
                "subjects": KM_SUBJECTS,
                "rust": km_on_grid(&steps, &grid),
                "inverted": km_on_grid(&bad_steps, &grid),
                "gap": gap,
                "inverted_gap": bad_gap,
                "dkw_bound": bound,
                "time": time.iter().map(|t| round6(*t)).collect::<Vec<_>>(),
                "event": event.iter().map(|e| u8::from(*e)).collect::<Vec<_>>(),
            },
            "censoring": {
                "censored": censored,
                "fraction": fraction,
                "expected": expected_censored,
                "z": z,
            },
            "interval": {
                "pairs": intervals.iter().map(|(l, u)| json!([l, u])).collect::<Vec<_>>(),
                "max_abs_error": interval_error,
            },
            "recovery": recovery,
            "fits": fits.len(),
            "fit_subjects": FIT_SUBJECTS,
            "converged": fits.iter().filter(|f| f.converged).count(),
            "max_final_gradient_norm": fits.iter().map(|f| f.final_gradient_norm).fold(0.0, f64::max),
        }));
    }

    let report: Value = json!({
        "schema": "mantra.tte-evidence/v1",
        "km_seed": KM_SEED,
        "km_subjects": KM_SUBJECTS,
        "dkw_alpha": 1e-3,
        "families": families,
    });
    let out = std::path::Path::new("validation/tte/reports/evidence.json");
    std::fs::create_dir_all(out.parent().unwrap()).unwrap();
    std::fs::write(out, serde_json::to_string(&report).unwrap() + "\n").unwrap();
    println!(
        "wrote {}: {} time-to-event families",
        out.display(),
        report["families"].as_array().unwrap().len()
    );
}
