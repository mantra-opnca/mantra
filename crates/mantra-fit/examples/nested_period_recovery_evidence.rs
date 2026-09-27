//! Quantitative evidence for issue #81 Stage 2a phase 6: parameter recovery for a genuine 3-tier
//! (`Period`-inside-`Occasion`-inside-`Subject`) model, against an independent oracle, plus a
//! naive 2-tier-collapsed control.
//!
//! Writes `validation/nested_random_effects/reports/period_recovery_evidence_{smoke,full}.json`
//! (`--mode smoke` or `--mode full`, or an explicit `--output PATH`):
//!
//! - **recovery** — the primary evidence: several independently-seeded cohorts, the true 3-tier
//!   model's CL/V/omega/pi/rho/sigma estimates, with the naive 2-tier (Omega+Pi only) model fitted
//!   to the *same* data as a control;
//! - **exact_control** — a model linear in eta/kappa/rho (`dA/dt = RATE + ETA + KAPPA + RHO`),
//!   where Laplace is exact, against the independent dense Gaussian marginal
//!   (`reference_gaussian_marginal_loglik`) — the direct sibling of issue #52's own
//!   `linear_control`, one tier deeper;
//! - **oracle_3d** — the smallest genuinely-3-scalar nonlinear case (one eta, K=1 occasion, M=1
//!   nested period group) profiled against the independent 3D quadrature oracle
//!   (`reference_marginal_loglik_3d`), the direct analogue of issue #52's own K=2 oracle section.
//!
//! Neither mode runs inline in `just validation` (issue #224: `--mode smoke`'s own cost is fixed
//! near ~80s regardless of its seed/subject/grid-interval counts, dominated by the outer fitter's
//! iteration budget rather than cohort size, and `crates/mantra-fit/tests/
//! nested_period_recovery.rs` already exercises the identical recovery/exact-control/oracle
//! assertions every commit via `cargo test --workspace`). Regenerate on demand with `just
//! nested-period-recovery-smoke` or `just nested-period-recovery-full` (more replicates and a
//! finer oracle grid).
//! `validation/scripts/plot_nested_period_recovery.py` renders the README tables and figure from
//! this file; nothing in the README's evidence block is typed by hand. The generator, oracles and
//! model builders are shared with `tests/nested_period_recovery.rs`, so the committed numbers and
//! the every-commit test run identical code.

#[path = "../tests/support/nested_period_recovery.rs"]
mod support;

use serde_json::json;
use support::{
    cohort, exact_reference, fit, median, naive_plan, oracle_profile, truth_plan, TRUTH,
};

#[derive(Clone, Copy)]
enum Mode {
    Smoke,
    Full,
}

/// `--mode smoke|full` and an optional `--output PATH`. Smoke and full write to *different*
/// default paths (`period_recovery_evidence_smoke.json` vs. `period_recovery_evidence_full.json`)
/// so `just validation`'s fast inline smoke run can never clobber the canonical, committed evidence
/// that `just nested-period-recovery-full` produces — the same per-mode-file convention `crates/
/// mantra-engine/examples/iov_variance_component_evidence.rs` uses for its own smoke/full split.
fn args() -> (Mode, Option<String>) {
    let raw: Vec<String> = std::env::args().collect();
    let mut mode = Mode::Smoke;
    let mut output = None;
    let mut i = 1;
    while i < raw.len() {
        match raw[i].as_str() {
            "--mode" if i + 1 < raw.len() => {
                mode = if raw[i + 1] == "full" {
                    Mode::Full
                } else {
                    Mode::Smoke
                };
                i += 2;
            }
            "--output" if i + 1 < raw.len() => {
                output = Some(raw[i + 1].clone());
                i += 2;
            }
            _ => i += 1,
        }
    }
    (mode, output)
}

/// One recovery row over several independently-seeded cohorts: the true model and the naive
/// 2-tier control, fitted to the *same* data.
fn recovery_row(
    label: &str,
    control: bool,
    naive: bool,
    seeds: &[u64],
    subjects: usize,
    occasions: usize,
) -> serde_json::Value {
    let truth = truth_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4, TRUTH.5);
    let start = truth_plan(3.0, 24.0, 0.04, 0.01, 0.01, 0.4);
    let naive_start = naive_plan(3.0, 24.0, 0.04, 0.01, 0.4);

    let mut cls = Vec::new();
    let mut sigmas = Vec::new();
    let mut converged = 0;
    let mut worst_gradient = 0.0_f64;
    for &seed in seeds {
        let population = cohort(&truth, seed, subjects, occasions);
        let fitted = if naive {
            fit(&naive_start, &population)
        } else {
            fit(&start, &population)
        };
        cls.push(fitted.cl);
        sigmas.push(fitted.sigma_add);
        converged += usize::from(fitted.converged);
        worst_gradient = worst_gradient.max(fitted.gradient_norm);
    }
    let cl = median(cls.clone());
    let sigma = median(sigmas.clone());
    json!({
        "label": label,
        "control": control,
        "fits": seeds.len(),
        "converged": converged,
        "max_final_gradient_norm": worst_gradient,
        "cl_truth": TRUTH.0,
        "cl_median": cl,
        "cl_relative_error": (cl - TRUTH.0) / TRUTH.0,
        "cl_estimates": cls,
        "sigma_truth": TRUTH.5,
        "sigma_median": sigma,
        "sigma_relative_error": (sigma - TRUTH.5) / TRUTH.5,
        "sigma_estimates": sigmas,
    })
}

fn exact_control_evidence() -> serde_json::Value {
    let mut points = Vec::new();
    let mut worst_absolute_difference = 0.0_f64;
    let mut worst_design_mismatch = 0.0_f64;
    for &(omega, pi, rho) in &[(0.2, 0.15, 0.1), (0.1, 0.3, 0.2), (0.3, 0.05, 0.25)] {
        let result = exact_reference(omega, pi, rho, 0.4, 6);
        let difference = result.laplace_nll - result.reference_nll;
        worst_absolute_difference = worst_absolute_difference.max(difference.abs());
        worst_design_mismatch =
            worst_design_mismatch.max(result.design_matrix_max_abs_kernel_mismatch);
        points.push(json!({
            "omega": omega, "pi": pi, "rho": rho,
            "reference_nll": result.reference_nll,
            "joint_laplace_nll": result.laplace_nll,
            "difference": difference,
            "design_matrix_max_abs_kernel_mismatch": result.design_matrix_max_abs_kernel_mismatch,
        }));
    }
    json!({
        "description": "Model linear in eta, kappa and rho (generic_ode ramp, additive error): Laplace is exact, so the production population value must equal the independent dense Gaussian marginal.",
        "points": points,
        "max_abs_difference": worst_absolute_difference,
        "max_design_matrix_mismatch": worst_design_mismatch,
    })
}

fn oracle_3d_evidence(intervals: usize) -> serde_json::Value {
    let grid = [
        (0.2, 0.15, 0.1),
        (0.3, 0.2, 0.15),
        (0.3, 0.2, 0.3),
        (0.4, 0.3, 0.2),
    ];
    let points = oracle_profile(intervals, &grid);
    let rows: Vec<_> = points
        .iter()
        .map(|point| {
            json!({
                "omega": point.omega, "pi": point.pi, "rho": point.rho,
                "oracle_nll": point.oracle_nll,
                "joint_laplace_nll": point.laplace_nll,
                "laplace_minus_oracle": point.laplace_nll - point.oracle_nll,
            })
        })
        .collect();
    json!({
        "description": "Smallest genuinely-3-scalar nonlinear case (one eta, K=1 occasion, M=1 nested period group): production joint_laplace against the independent 3D quadrature oracle.",
        "oracle_intervals": intervals,
        "rows": rows,
    })
}

fn main() {
    let (mode, output) = args();
    let (recovery_seeds, oracle_intervals, subjects, occasions): (Vec<u64>, usize, usize, usize) =
        match mode {
            Mode::Smoke => (vec![1, 2], 32, 8, 2),
            Mode::Full => (vec![1, 2, 3, 4, 5, 6, 7, 8], 96, 10, 2),
        };

    let recovery = vec![
        recovery_row(
            "truth_plan (3-tier)",
            false,
            false,
            &recovery_seeds,
            subjects,
            occasions,
        ),
        recovery_row(
            "naive_plan (2-tier-collapsed control)",
            true,
            true,
            &recovery_seeds,
            subjects,
            occasions,
        ),
    ];

    let evidence = json!({
        "truth": {"cl": TRUTH.0, "v": TRUTH.1, "omega_variance": TRUTH.2, "pi_variance": TRUTH.3, "rho_variance": TRUTH.4, "sigma_add": TRUTH.5},
        "recovery": recovery,
        "exact_control": exact_control_evidence(),
        "oracle_3d": oracle_3d_evidence(oracle_intervals),
    });

    let default_relative = match mode {
        Mode::Smoke => {
            "../../validation/nested_random_effects/reports/period_recovery_evidence_smoke.json"
        }
        Mode::Full => {
            "../../validation/nested_random_effects/reports/period_recovery_evidence_full.json"
        }
    };
    let path = match output {
        Some(output) => std::path::PathBuf::from(output),
        None => std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(default_relative),
    };
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(
        &path,
        serde_json::to_string_pretty(&evidence).unwrap() + "\n",
    )
    .unwrap();

    println!("wrote {}", path.display());
    for row in evidence["recovery"].as_array().unwrap() {
        println!(
            "  {:<40} CL {:.3} ({:+.1}%)  sigma {:.4} ({:+.1}%)  {}/{} converged",
            row["label"].as_str().unwrap(),
            row["cl_median"].as_f64().unwrap(),
            100.0 * row["cl_relative_error"].as_f64().unwrap(),
            row["sigma_median"].as_f64().unwrap(),
            100.0 * row["sigma_relative_error"].as_f64().unwrap(),
            row["converged"].as_u64().unwrap(),
            row["fits"].as_u64().unwrap(),
        );
    }
    println!(
        "  exact control: max |difference| = {:.2e} nats (design mismatch {:.2e})",
        evidence["exact_control"]["max_abs_difference"]
            .as_f64()
            .unwrap(),
        evidence["exact_control"]["max_design_matrix_mismatch"]
            .as_f64()
            .unwrap(),
    );
}
