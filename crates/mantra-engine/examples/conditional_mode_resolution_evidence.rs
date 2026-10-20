//! Evidence for the conditional-mode search at the objective's rounding floor (issue #273), for
//! `validation/conditional_mode_resolution/`.
//!
//! Two questions, both on `fixtures/one_compartment_oral` (an analytical kernel):
//!
//! 1. **Does the search reach the tolerance it is asked for?** 922 subject evaluations over
//!    perturbed Omegas, for each `eta_optimizer` and each `eta_tolerance` from `1e-5` to `1e-14`:
//!    how many modes converged by the gradient criterion, how many stopped at the objective's
//!    resolution (flagged), how many were left unconverged, the worst gradient norm, the mean
//!    iteration count.
//! 2. **What happens at the default tolerance when Omega is numerically singular?** The
//!    correlation of two etas is pushed toward one, to within `1e-24` (Omega is declared by its
//!    factor, issue #278; as a matrix it could be followed to `1e-13`). The conditional curvature grows as Omega's
//!    smallest eigenvalue shrinks, and with it the rounding error of the mode gradient itself,
//!    estimated here as `eps * lambda_max(H) * |eta_hat|` from the exact conditional Hessian. Where
//!    that estimate passes `eta_tolerance`, no search can meet the tolerance except by luck.
//!
//! Run by `just conditional-mode-resolution` (part of `just validation`); writes
//! `validation/conditional_mode_resolution/reports/evidence.json`.

use mantra_data::{compile_events, load_event_document, SegmentedPopulation};
use mantra_engine::{conditional_nll_gradient_hessian, evaluate_subject};
use mantra_model::{load_model_package, EtaOptimizerMode, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math;
use serde_json::json;

/// The correlation gaps of the singular sweep, `1e-1` to `1e-24`. It stopped at `1e-13` while a
/// plan held Omega as a matrix (issue #278).
const SINGULAR_GAP_DECADES: i32 = 24;

const OPTIMIZERS: [(&str, EtaOptimizerMode); 3] = [
    ("damped_newton", EtaOptimizerMode::DampedNewton),
    ("trust_region", EtaOptimizerMode::TrustRegion),
    ("fisher_scoring", EtaOptimizerMode::FisherScoring),
];

fn fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
    let model = load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .expect("load model package")
    .package
    .compile()
    .expect("compile model package");
    let document = load_event_document(include_bytes!(
        "../../../fixtures/one_compartment_oral.events.json"
    ))
    .expect("load event document")
    .document;
    (
        model,
        compile_events(&document.records).expect("compile events"),
    )
}

#[allow(clippy::needless_range_loop)]
fn cholesky(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = matrix.len();
    let mut lower = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = matrix[i][j];
            for k in 0..j {
                sum -= lower[i][k] * lower[j][k];
            }
            lower[i][j] = if i == j {
                sum.sqrt()
            } else {
                sum / lower[j][j]
            };
        }
    }
    lower
}

/// The fixture with its Omega rebuilt from a perturbed Cholesky factor; the same family of
/// points `analytical_modes_reach_a_tight_tolerance_through_the_rounding_floor` sweeps.
#[allow(clippy::needless_range_loop)]
fn with_perturbed_factor(
    model: &ExecutableModelPlan,
    scale: f64,
    log_l00_shift: f64,
    l10_shift: f64,
) -> ExecutableModelPlan {
    let q = model.omega.len();
    let mut lower = cholesky(&model.omega);
    lower[0][0] = math::exp(math::ln(lower[0][0]) + log_l00_shift);
    lower[1][0] += l10_shift;
    let mut omega = vec![vec![0.0; q]; q];
    for i in 0..q {
        for j in 0..q {
            omega[i][j] = scale * (0..q).map(|k| lower[i][k] * lower[j][k]).sum::<f64>();
        }
    }
    model.with_omega(&omega).expect("apply Omega")
}

/// The fixture with the correlation of its first two etas set to `1 - gap`, and the smallest
/// eigenvalue of that 2x2 block.
///
/// The plan is given Omega's factor (issue #278): its second pivot is
/// `sqrt(b) * sqrt(gap * (2 - gap))`, which a float holds at any gap, where the matrix holds the
/// correlation `1 - gap` only down to a gap near `1e-16` and the plan refused it from `1e-14`.
#[allow(clippy::needless_range_loop)]
fn with_correlation_gap(model: &ExecutableModelPlan, gap: f64) -> (ExecutableModelPlan, f64) {
    let omega = &model.omega;
    let n = omega.len();
    let (a, b) = (omega[0][0], omega[1][1]);
    let covariance = (1.0 - gap) * (a * b).sqrt();
    let mut lower = vec![vec![0.0; n]; n];
    lower[0][0] = a.sqrt();
    lower[1][0] = (1.0 - gap) * b.sqrt();
    lower[1][1] = b.sqrt() * (gap * (2.0 - gap)).sqrt();
    // The other etas keep their own block and no covariance with the first two.
    let rest: Vec<Vec<f64>> = (2..n).map(|k| omega[k][2..].to_vec()).collect();
    let rest_lower = mantra_model::cholesky(&rest).expect("the other etas' covariance");
    for k in 2..n {
        for l in 2..=k {
            lower[k][l] = rest_lower[k - 2][l - 2];
        }
    }
    // Smallest eigenvalue of [[a, c], [c, b]] in the form that keeps its digits as c^2 -> ab.
    let determinant = a * b * gap * (2.0 - gap);
    let smallest =
        determinant / (0.5 * (a + b) + (0.25 * (a - b).powi(2) + covariance * covariance).sqrt());
    (
        model
            .with_omega_factor(&lower)
            .expect("apply Omega's factor"),
        smallest,
    )
}

fn largest_eigenvalue(matrix: &[Vec<f64>]) -> f64 {
    let n = matrix.len();
    let mut vector = vec![1.0; n];
    let mut value = 0.0;
    for _ in 0..200 {
        let product: Vec<f64> = matrix
            .iter()
            .map(|row| row.iter().zip(&vector).map(|(a, b)| a * b).sum())
            .collect();
        value = product.iter().map(|v: &f64| v * v).sum::<f64>().sqrt();
        vector = product.iter().map(|v| v / value).collect();
    }
    value
}

fn main() {
    let (model, population) = fixture();

    // 1. Requested tolerance against what the search delivers.
    let mut points: Vec<(f64, f64, f64)> = (0..61)
        .map(|step| (1.0 + 1e-4 * step as f64, 0.0, 0.0))
        .collect();
    points.extend((0..400).map(|step| {
        (
            1.0,
            1e-5 * (step as f64 - 200.0),
            1e-5 * ((step * 7 % 13) as f64 - 6.0),
        )
    }));
    let models: Vec<ExecutableModelPlan> = points
        .iter()
        .map(|&(scale, log_l00, l10)| with_perturbed_factor(&model, scale, log_l00, l10))
        .collect();
    let mut tolerance_rows = Vec::new();
    for (name, optimizer) in OPTIMIZERS {
        for exponent in 5..=14 {
            let tolerance = 10f64.powi(-exponent);
            let policy = RuntimePolicy {
                eta_tolerance: tolerance,
                eta_optimizer: optimizer,
                ..RuntimePolicy::default()
            };
            let (mut by_gradient, mut at_resolution, mut unconverged) = (0usize, 0usize, 0usize);
            let (mut worst, mut iterations, mut evaluations) = (0.0_f64, 0usize, 0usize);
            for candidate in &models {
                for subject in &population.subjects {
                    let evaluation =
                        evaluate_subject(candidate, subject, &policy).expect("subject evaluation");
                    evaluations += 1;
                    iterations += evaluation.iterations;
                    worst = worst.max(evaluation.gradient_norm);
                    if !evaluation.converged {
                        unconverged += 1;
                    } else if evaluation.stopped_at_noise_floor {
                        at_resolution += 1;
                    } else {
                        by_gradient += 1;
                    }
                }
            }
            tolerance_rows.push(json!({
                "eta_optimizer": name,
                "eta_tolerance": tolerance,
                "subject_evaluations": evaluations,
                "converged_by_gradient": by_gradient,
                "stopped_at_resolution": at_resolution,
                "unconverged": unconverged,
                "worst_gradient_norm": worst,
                "mean_iterations": iterations as f64 / evaluations as f64,
            }));
        }
    }

    // 2. The default tolerance as Omega goes singular.
    let policy = RuntimePolicy::default();
    let mut singular_rows = Vec::new();
    for exponent in 1..=SINGULAR_GAP_DECADES {
        let gap = 10f64.powi(-exponent);
        let (candidate, smallest_eigenvalue) = with_correlation_gap(&model, gap);
        for (name, optimizer) in OPTIMIZERS {
            let policy = RuntimePolicy {
                eta_optimizer: optimizer,
                ..policy.clone()
            };
            for subject in &population.subjects {
                let evaluation =
                    evaluate_subject(&candidate, subject, &policy).expect("subject evaluation");
                let (_, _, hessian) = conditional_nll_gradient_hessian(
                    &candidate,
                    subject,
                    &evaluation.eta,
                    policy.generic_ode_solver,
                )
                .expect("conditional Hessian");
                let eta_norm = evaluation.eta.iter().map(|v| v * v).sum::<f64>().sqrt();
                let status = if !evaluation.converged {
                    "unconverged"
                } else if evaluation.stopped_at_noise_floor {
                    "stopped_at_resolution"
                } else {
                    "converged_by_gradient"
                };
                singular_rows.push(json!({
                    "correlation_gap": gap,
                    "omega_smallest_eigenvalue": smallest_eigenvalue,
                    "eta_optimizer": name,
                    "subject": subject.subject.0,
                    "status": status,
                    "iterations": evaluation.iterations,
                    "gradient_norm": evaluation.gradient_norm,
                    "gradient_rounding_estimate": f64::EPSILON * largest_eigenvalue(&hessian) * eta_norm,
                    "laplace_nll": evaluation.laplace_nll,
                }));
            }
        }
    }

    let report = json!({
        "issue": 273,
        "fixture": "fixtures/one_compartment_oral.model.json + fixtures/one_compartment_oral.events.json",
        "default_eta_tolerance": policy.eta_tolerance,
        "tolerance_sweep": {
            "omega_points": points.len(),
            "rows": tolerance_rows,
        },
        "singular_omega": { "rows": singular_rows },
    });
    let path = "validation/conditional_mode_resolution/reports/evidence.json";
    std::fs::create_dir_all("validation/conditional_mode_resolution/reports")
        .expect("create report directory");
    std::fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");
}
