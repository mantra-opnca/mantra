//! Quantitative evidence for issue #100: parameter recovery through the occasion-aware Laplace fit
//! and through lumped group etas on Michaelis-Menten, zero-order elimination, `mammillary_linear`
//! and `matrix_exponential`, each with a naive control (no occasion effect) on the same data.
//!
//! Writes `validation/occasion_kernels/reports/recovery_evidence.json` (or `--output PATH`);
//! `validation/scripts/plot_occasion_kernel_recovery.py` renders the README table and figure from
//! it, so nothing in the README's evidence block is typed by hand. The data generator, model
//! builders and fits are shared with `tests/occasion_kernel_recovery.rs` through
//! `tests/support/occasion_kernel_recovery.rs`, so the committed numbers and the heavy tests run
//! identical code. Release build; about a minute.

#[path = "../tests/support/occasion_kernel_recovery.rs"]
mod fixture;

use fixture::{
    fit_lumped, fit_naive, fit_occasion, FitSummary, Kernel, OMEGA_VAR, PI_VAR, SEED, SUBJECTS,
};
use serde_json::{json, Value};
use std::time::Instant;

fn summary(fit: &FitSummary, seconds: f64) -> Value {
    json!({
        "converged": fit.converged,
        "iterations": fit.iterations,
        "objective": fit.objective,
        "parameters": fit.parameters.iter().map(|(id, v)| json!({"id": id, "value": v})).collect::<Vec<_>>(),
        "sigma": fit.sigma,
        "omega": fit.omega,
        "occasion_variance": fit.occasion_variance,
        "seconds": seconds,
    })
}

fn timed(f: impl FnOnce() -> FitSummary) -> Value {
    let start = Instant::now();
    let fit = f();
    summary(&fit, start.elapsed().as_secs_f64())
}

fn main() {
    let output = std::env::args()
        .skip_while(|a| a != "--output")
        .nth(1)
        .unwrap_or_else(|| "validation/occasion_kernels/reports/recovery_evidence.json".into());
    let kernels: Vec<Value> = Kernel::ALL
        .iter()
        .map(|&kernel| {
            eprintln!("{}", kernel.label());
            json!({
                "kernel": kernel.label(),
                "truth": kernel.truth().iter().map(|(id, v)| json!({"id": id, "value": v})).collect::<Vec<_>>(),
                "sigma": kernel.sigma(),
                "occasion": timed(|| fit_occasion(kernel, SUBJECTS)),
                "naive": timed(|| fit_naive(kernel, SUBJECTS)),
                "lumped": timed(|| fit_lumped(kernel, SUBJECTS)),
            })
        })
        .collect();
    let report = json!({
        "schema": "occasion-kernel-recovery-evidence/1",
        "seed": SEED,
        "subjects": SUBJECTS,
        "true_omega_variance": OMEGA_VAR,
        "true_occasion_variance": PI_VAR,
        "kernels": kernels,
    });
    if let Some(parent) = std::path::Path::new(&output).parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(
        &output,
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
    eprintln!("wrote {output}");
}
