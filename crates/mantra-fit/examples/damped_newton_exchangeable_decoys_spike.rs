//! Issue #154's solver-behavior question: why does `DampedNewton`'s conditional-mode search
//! stall (`converged=false`, gradient norm just above tolerance) at `q>=3` on
//! `support::synthetic_generic_ode`'s exchangeable-decoy chain, when `q=1,2` converge cleanly in a
//! handful of iterations? All `q` etas here (the "carrier" `ETA_0` included — it enters the same
//! multiplicative product as every decoy, so there is no structural distinction between them) sum
//! into one carrier individual parameter, making the data term's eta-eta Hessian exactly rank-one
//! (curvature only along the all-ones "sum" direction) plus the prior's full-rank `Omega^-1`
//! (diagonal, equal variance `0.04` per eta per `synthetic_chain_model`).
//!
//! Two independent checks, mirroring `conditional_mode_hessian_spike.rs`'s (#150) method:
//!
//! 1. **Black-box iteration trace.** `evaluate_subject_detailed_seeded`'s `SubjectEvaluation`
//!    already exposes `gradient_norm`/`iterations`/`converged` — sweeping `eta_max_iterations`
//!    caps over one deterministic cold-started search reconstructs the same
//!    iterations-vs-gradient-norm trajectory an internal per-iteration trace would show, without
//!    touching `damped_newton_eta_search`'s production source.
//! 2. **Independent curvature oracle at the true stationary point.** `FisherScoring` converges
//!    reliably on every `q` tested here (unlike `DampedNewton` at `q>=3`); its converged `eta_hat`
//!    is used as `eta_star`, and `conditional_nll_gradient_hessian` (which already includes the
//!    `Omega^-1` prior term, not just the data term) gives the exact eta-eta Hessian there, whose
//!    eigenvalues (`mantra_manifolds::symmetric_eigenvalues`) are checked against the issue's own
//!    hand-analysis: one large eigenvalue (the all-ones "sum" direction) and `q-1` eigenvalues at
//!    exactly `1/0.04 = 25` (the prior alone, on the orthogonal "difference" subspace).
//!
//! Run with `cargo run --release -p mantra-fit --example damped_newton_exchangeable_decoys_spike`.
//! Writes `validation/damped_newton_exchangeable_decoys_spike/reports/spike.json`.

use std::fs;

use mantra_engine::{conditional_nll_gradient_hessian, evaluate_subject_detailed_seeded};
use mantra_manifolds::symmetric_eigenvalues;
use mantra_model::{EtaOptimizerMode, RuntimePolicy};
use serde::Serialize;

#[path = "support/synthetic_generic_ode.rs"]
mod synthetic_generic_ode;
use synthetic_generic_ode::{synthetic_chain_model, synthetic_chain_subject, SyntheticChainSpec};

const ITERATION_CHECKPOINTS: &[usize] = &[1, 2, 4, 8, 16, 32, 50, 75, 100, 150, 200];
const FISHER_SCORING_BUDGET: usize = 500;

#[derive(Serialize)]
struct IterationCheckpoint {
    eta_max_iterations: usize,
    iterations_used: usize,
    converged: bool,
    gradient_norm: f64,
}

#[derive(Serialize)]
struct CurvatureCheck {
    eta_star: Vec<f64>,
    fisher_scoring_converged: bool,
    eigenvalues_ascending: Vec<f64>,
    expected_prior_only_eigenvalue: f64,
    /// How many of the `q` eigenvalues sit within 1% of `expected_prior_only_eigenvalue` — the
    /// issue's hand-analysis predicts exactly `q - 1`.
    eigenvalues_near_prior_only: usize,
}

#[derive(Serialize)]
struct QPoint {
    q: usize,
    damped_newton_trace: Vec<IterationCheckpoint>,
    curvature_at_true_mode: CurvatureCheck,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut points = Vec::new();
    for q in [1usize, 2, 3, 4] {
        let model = synthetic_chain_model(SyntheticChainSpec {
            n_states: 3,
            n_fixed: 8,
            n_eta: q,
            stiff: false,
        });
        let subject = synthetic_chain_subject(100.0, &[0.5, 1.0, 2.0, 4.0, 8.0]);

        let mut trace = Vec::new();
        for &cap in ITERATION_CHECKPOINTS {
            let policy = RuntimePolicy {
                eta_max_iterations: cap,
                ..RuntimePolicy::default()
            };
            let evaluation = evaluate_subject_detailed_seeded(&model, &subject, &policy, None)
                .map_err(|failure| failure.message)?;
            trace.push(IterationCheckpoint {
                eta_max_iterations: cap,
                iterations_used: evaluation.iterations,
                converged: evaluation.converged,
                gradient_norm: evaluation.gradient_norm,
            });
        }

        let fisher_policy = RuntimePolicy {
            eta_optimizer: EtaOptimizerMode::FisherScoring,
            eta_max_iterations: FISHER_SCORING_BUDGET,
            ..RuntimePolicy::default()
        };
        let fisher_evaluation =
            evaluate_subject_detailed_seeded(&model, &subject, &fisher_policy, None)
                .map_err(|failure| failure.message)?;
        let eta_star = fisher_evaluation.eta.clone();
        let (_, _, hessian) = conditional_nll_gradient_hessian(
            &model,
            &subject,
            &eta_star,
            fisher_policy.generic_ode_solver,
        )?;
        let eigenvalues = symmetric_eigenvalues(&hessian)?;
        let mut eigenvalues_ascending = eigenvalues.clone();
        eigenvalues_ascending.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let expected_prior_only_eigenvalue = 1.0 / 0.04;
        let eigenvalues_near_prior_only = eigenvalues_ascending
            .iter()
            .filter(|&&value| {
                (value - expected_prior_only_eigenvalue).abs()
                    < 0.01 * expected_prior_only_eigenvalue
            })
            .count();

        points.push(QPoint {
            q,
            damped_newton_trace: trace,
            curvature_at_true_mode: CurvatureCheck {
                eta_star,
                fisher_scoring_converged: fisher_evaluation.converged,
                eigenvalues_ascending,
                expected_prior_only_eigenvalue,
                eigenvalues_near_prior_only,
            },
        });
    }

    fs::create_dir_all("validation/damped_newton_exchangeable_decoys_spike/reports")?;
    fs::write(
        "validation/damped_newton_exchangeable_decoys_spike/reports/spike.json",
        serde_json::to_string_pretty(&points)?,
    )?;

    for point in &points {
        println!(
            "q={} fisher_scoring_converged={} eigenvalues={:?} near_prior_only={}/{}",
            point.q,
            point.curvature_at_true_mode.fisher_scoring_converged,
            point.curvature_at_true_mode.eigenvalues_ascending,
            point.curvature_at_true_mode.eigenvalues_near_prior_only,
            point.q,
        );
        for checkpoint in &point.damped_newton_trace {
            println!(
                "  cap={:4} iterations_used={:4} converged={:5} gradient_norm={:.3e}",
                checkpoint.eta_max_iterations,
                checkpoint.iterations_used,
                checkpoint.converged,
                checkpoint.gradient_norm,
            );
        }
    }

    Ok(())
}
