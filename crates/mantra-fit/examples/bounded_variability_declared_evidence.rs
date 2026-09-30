//! Issue #109 evidence: parameter recovery for a volume declared bounded, with its random effect
//! declared on the bounded chart (`bounded_variability`, `inverse_logit`) versus the log-scale
//! model a user had to write before the declaration existed. Writes
//! `validation/bounded_variability/reports/declared_recovery.json`; the figures and README table
//! are regenerated from it by `validation/scripts/plot_bounded_variability_declared.py`.
//!
//! Shares its generator, model builder and fit helper with
//! `tests/bounded_variability_recovery.rs` (`tests/support/bounded_variability.rs`).

#[path = "../tests/support/omega_sigma.rs"]
mod omega_sigma;
#[path = "../tests/support/bounded_variability.rs"]
mod support;

use serde_json::{json, Value};
use support::{
    estimate, plan, LOWER, SEEDS, SUBJECTS, TRUE_CL, TRUE_OMEGA_CL, TRUE_OMEGA_V, TRUE_V, UPPER,
};

fn main() {
    let rows = |declared: bool| -> Vec<Value> {
        SEEDS
            .iter()
            .map(|&seed| {
                let e = estimate(declared, seed);
                json!({
                    "seed": e.seed, "V": e.volume, "omega_V": e.omega_volume,
                    "objective": e.objective, "gradient_norm": e.gradient_norm,
                    "converged": e.converged,
                })
            })
            .collect()
    };
    // Individual volume against eta at the population value, both placements.
    let declared = plan(true);
    let control = plan(false);
    let curve: Vec<Value> = (-60..=60)
        .map(|i| {
            let eta = f64::from(i) / 10.0;
            let value = |p: &mantra_model::ExecutableModelPlan| {
                p.individual_values(&[0.0, eta]).unwrap().volume.value
            };
            json!({"eta": eta, "declared": value(&declared), "log_scale_control": value(&control)})
        })
        .collect();
    let report = json!({
        "issue": 109,
        "subjects_per_cohort": SUBJECTS,
        "seeds": SEEDS,
        "truth": {"V": TRUE_V, "omega_V": TRUE_OMEGA_V, "CL": TRUE_CL,
                  "omega_CL": TRUE_OMEGA_CL, "lower": LOWER, "upper": UPPER},
        "declared_inverse_logit": rows(true),
        "log_scale_control": rows(false),
        "individual_volume_vs_eta": curve,
    });
    let path = "validation/bounded_variability/reports/declared_recovery.json";
    std::fs::create_dir_all("validation/bounded_variability/reports").unwrap();
    std::fs::write(path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {path}");
}
