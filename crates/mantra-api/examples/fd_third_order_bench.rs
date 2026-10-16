//! Issue #256, gate B step 1: what a finite-difference third-order term would cost and how accurate it is.
//!
//! Usage: fd_third_order_bench MODEL EVENTS [--repeats 3] [--output report.json]
//!
//! The Laplace log-determinant gradient of the `rtr` closure is `0.5 tr(H^-1 dH/dtheta_c)` with
//! `dH/dtheta_c = d3[eta,eta,theta_c] + sum_m d3[eta,eta,eta_m] * x_mc`, `x = d eta_hat / d theta`. That is the directional derivative of the
//! eta-Hessian `H` along `(e_c, x_c)`, so it can be had from second-order solves at `(eta_hat +- h x_c, theta_c +- h)` instead of the
//! Gradient-graded third-order jet. For each subject at its converged mode this computes the exact `dH/dtheta_c` from the jet, the
//! central and forward finite differences over a sweep of step sizes, the error of the resulting log-determinant gradient (absolute, and
//! relative to the closure gradient), and the time of the jet against the finite difference split into plan rebuilds and solves
//! (best of --repeats). On-demand only.

#![allow(clippy::needless_range_loop)]

use std::fs;
use std::time::Instant;

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::covariates::resolve_subject_covariates;
use mantra_engine::{
    conditional_nll_gradient_hessian, conditional_nll_joint_third_order_derivatives, solve_cholesky,
};
use mantra_information::subject_laplace_implicit_function_theorem_closure;
use mantra_model::{
    cholesky, load_model_package, ExecutableModelPlan, GradingPolicy, RuntimePolicy,
};
use serde_json::json;

const STEPS: [f64; 7] = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8];
const TIMING_STEP: f64 = 1e-3;

fn best_of<F: FnMut()>(repeats: usize, mut f: F) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..repeats {
        let start = Instant::now();
        f();
        best = best.min(start.elapsed().as_secs_f64() * 1e3);
    }
    best
}

/// The plan with chart coordinate `pos` of `[fixed_full; residual_full]` moved by `delta`, bound to the subject's covariates.
fn perturbed(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    pos: usize,
    delta: f64,
) -> ExecutableModelPlan {
    let p_full = plan.fixed_parameter_ids.len();
    let moved = if pos < p_full {
        let mut coordinates = plan.fixed_coordinates();
        coordinates[pos] += delta;
        plan.with_fixed_coordinates(&coordinates)
            .expect("perturb fixed")
    } else {
        let mut coordinates = plan.residual_log_coordinates();
        coordinates[pos - p_full] += delta;
        plan.with_residual_log_coordinates(&coordinates)
            .expect("perturb residual")
    };
    moved
        .with_covariates(&resolve_subject_covariates(subject))
        .expect("bind covariates")
}

fn half_trace(h_inverse: &[Vec<f64>], d: &[Vec<f64>]) -> f64 {
    let q = h_inverse.len();
    let mut trace = 0.0;
    for k in 0..q {
        for l in 0..q {
            trace += h_inverse[k][l] * d[k][l];
        }
    }
    0.5 * trace
}

fn hessian_at(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    policy: &RuntimePolicy,
) -> Vec<Vec<f64>> {
    conditional_nll_gradient_hessian(plan, subject, eta, policy.generic_ode_solver)
        .expect("second order")
        .2
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        args.len() >= 2,
        "usage: fd_third_order_bench MODEL EVENTS [--repeats N] [--output FILE]"
    );
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .map(|i| args[i + 1].clone())
    };
    let repeats: usize = flag("--repeats").map_or(3, |v| v.parse().expect("--repeats"));

    let plan = load_model_package(&fs::read(&args[0]).expect("read model"))
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let document = load_event_document(&fs::read(&args[1]).expect("read events"))
        .expect("load events")
        .document;
    let population = compile_event_document(&document).expect("compile events");
    // The study measures the integrator, also on a model proved affine in its state (issue #139).
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.backend = mantra_model::GenericOdeBackendChoice::Integrator;

    let p_full = plan.fixed_parameter_ids.len();
    let r_full = plan.residual_parameter_ids().len();
    let mut positions = plan.free_fixed_indices();
    positions.extend(plan.free_residual_indices().into_iter().map(|i| p_full + i));
    let free_len = positions.len();
    let eta_pos = |k: usize| p_full + r_full + k;

    // Per step size, per scheme: worst per-subject error and the population-summed error of the log-determinant gradient.
    let schemes = ["central", "forward"];
    let mut worst_abs = vec![[0.0_f64; 2]; STEPS.len()];
    let mut worst_rel = vec![[0.0_f64; 2]; STEPS.len()];
    let mut pop_err: Vec<[Vec<f64>; 2]> = STEPS
        .iter()
        .map(|_| [vec![0.0; free_len], vec![0.0; free_len]])
        .collect();
    let mut pop_gradient = vec![0.0; free_len];
    let mut pop_logdet = vec![0.0; free_len];
    let mut rows = Vec::new();
    let (mut total_jet, mut total_fd_build, mut total_fd_solve, mut total_second) =
        (0.0, 0.0, 0.0, 0.0);
    let (mut total_fd_forward_build, mut total_fd_forward_solve) = (0.0, 0.0);

    for subject in &population.subjects {
        let closure = subject_laplace_implicit_function_theorem_closure(&plan, subject, &policy)
            .expect("closure");
        let eta_hat = closure.eta_hat.clone();
        let q = eta_hat.len();
        let subject_plan = plan
            .with_covariates(&resolve_subject_covariates(subject))
            .expect("bind subject covariates");
        let h0 = hessian_at(&subject_plan, subject, &eta_hat, &policy);
        let lower = cholesky(&h0).expect("cholesky of the mode Hessian");
        let mut h_inverse = vec![vec![0.0; q]; q];
        for a in 0..q {
            let mut basis = vec![0.0; q];
            basis[a] = 1.0;
            for (row, value) in solve_cholesky(&lower, &basis)
                .expect("solve")
                .into_iter()
                .enumerate()
            {
                h_inverse[row][a] = value;
            }
        }

        // Exact: the Gradient-graded third-order jet and the chain through d eta_hat / d theta.
        let jet = || {
            conditional_nll_joint_third_order_derivatives(
                &subject_plan,
                subject,
                &eta_hat,
                GradingPolicy::Gradient,
                policy.generic_ode_solver,
            )
            .expect("third order")
        };
        let higher = jet();
        let exact_dh: Vec<Vec<Vec<f64>>> = (0..free_len)
            .map(|c| {
                let mut matrix = vec![vec![0.0; q]; q];
                for k in 0..q {
                    for l in 0..q {
                        let chain: f64 = (0..q)
                            .map(|m| {
                                higher.d3[[eta_pos(k), eta_pos(l), eta_pos(m)]]
                                    * closure.eta_theta_sensitivity[m][c]
                            })
                            .sum();
                        matrix[k][l] = higher.d3[[eta_pos(k), eta_pos(l), positions[c]]] + chain;
                    }
                }
                matrix
            })
            .collect();
        let exact: Vec<f64> = exact_dh
            .iter()
            .map(|dh| half_trace(&h_inverse, dh))
            .collect();
        let gradient_norm = closure.gradient[..free_len]
            .iter()
            .map(|g| g * g)
            .sum::<f64>()
            .sqrt();
        for c in 0..free_len {
            pop_gradient[c] += closure.gradient[c];
            pop_logdet[c] += exact[c];
        }

        // Finite differences along (e_c, x_c): evaluate H at (eta_hat +- s h x_c, theta_c +- s h).
        let direction = |c: usize| -> Vec<f64> {
            (0..q)
                .map(|m| closure.eta_theta_sensitivity[m][c])
                .collect()
        };
        let shifted = |c: usize, step: f64| -> Vec<f64> {
            let x = direction(c);
            eta_hat.iter().zip(&x).map(|(e, x)| e + step * x).collect()
        };
        let mut subject_errors = Vec::new();
        for (si, &h) in STEPS.iter().enumerate() {
            let mut errors = [vec![0.0; free_len], vec![0.0; free_len]];
            for c in 0..free_len {
                let plus = hessian_at(
                    &perturbed(&plan, subject, positions[c], h),
                    subject,
                    &shifted(c, h),
                    &policy,
                );
                let minus = hessian_at(
                    &perturbed(&plan, subject, positions[c], -h),
                    subject,
                    &shifted(c, -h),
                    &policy,
                );
                let mut central = vec![vec![0.0; q]; q];
                let mut forward = vec![vec![0.0; q]; q];
                for k in 0..q {
                    for l in 0..q {
                        central[k][l] = (plus[k][l] - minus[k][l]) / (2.0 * h);
                        forward[k][l] = (plus[k][l] - h0[k][l]) / h;
                    }
                }
                errors[0][c] = half_trace(&h_inverse, &central) - exact[c];
                errors[1][c] = half_trace(&h_inverse, &forward) - exact[c];
            }
            for s in 0..2 {
                let abs = errors[s].iter().fold(0.0_f64, |m, e| m.max(e.abs()));
                worst_abs[si][s] = worst_abs[si][s].max(abs);
                worst_rel[si][s] = worst_rel[si][s].max(abs / gradient_norm.max(1e-300));
                for c in 0..free_len {
                    pop_err[si][s][c] += errors[s][c];
                }
            }
            subject_errors.push(json!({
                "step": h,
                "central_max_abs": errors[0].iter().fold(0.0_f64, |m, e| m.max(e.abs())),
                "forward_max_abs": errors[1].iter().fold(0.0_f64, |m, e| m.max(e.abs())),
            }));
        }

        // Timing at TIMING_STEP: the jet, the plan rebuilds, and the solves on prebuilt plans.
        let jet_ms = best_of(repeats, || {
            jet();
        });
        let build_all = || -> Vec<(ExecutableModelPlan, ExecutableModelPlan)> {
            (0..free_len)
                .map(|c| {
                    (
                        perturbed(&plan, subject, positions[c], TIMING_STEP),
                        perturbed(&plan, subject, positions[c], -TIMING_STEP),
                    )
                })
                .collect()
        };
        let build_ms = best_of(repeats, || {
            build_all();
        });
        let built = build_all();
        let solve_ms = best_of(repeats, || {
            for (c, (plus, minus)) in built.iter().enumerate() {
                hessian_at(plus, subject, &shifted(c, TIMING_STEP), &policy);
                hessian_at(minus, subject, &shifted(c, -TIMING_STEP), &policy);
            }
        });
        let build_forward_ms = best_of(repeats, || {
            for c in 0..free_len {
                perturbed(&plan, subject, positions[c], TIMING_STEP);
            }
        });
        let solve_forward_ms = best_of(repeats, || {
            for (c, (plus, _)) in built.iter().enumerate() {
                hessian_at(plus, subject, &shifted(c, TIMING_STEP), &policy);
            }
        });
        let second_ms = best_of(repeats, || {
            hessian_at(&subject_plan, subject, &eta_hat, &policy);
        });
        total_jet += jet_ms;
        total_fd_build += build_ms;
        total_fd_solve += solve_ms;
        total_second += second_ms;
        total_fd_forward_build += build_forward_ms;
        total_fd_forward_solve += solve_forward_ms;
        rows.push(json!({
            "subject": subject.subject.0,
            "q": q,
            "jet_ms": jet_ms,
            "fd_central_plan_rebuild_ms": build_ms,
            "fd_central_solve_ms": solve_ms,
            "fd_forward_plan_rebuild_ms": build_forward_ms,
            "fd_forward_solve_ms": solve_forward_ms,
            "single_eta_only_second_order_ms": second_ms,
            "closure_gradient_norm": gradient_norm,
            "errors_by_step": subject_errors,
        }));
    }

    let pop_norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let by_step: Vec<_> = STEPS
        .iter()
        .enumerate()
        .map(|(si, &h)| {
            let mut entry = serde_json::Map::new();
            entry.insert("step".into(), json!(h));
            for (s, name) in schemes.iter().enumerate() {
                entry.insert(
                    (*name).into(),
                    json!({
                        "worst_subject_max_abs_error": worst_abs[si][s],
                        "worst_subject_error_over_closure_gradient_norm": worst_rel[si][s],
                        "population_error_norm": pop_norm(&pop_err[si][s]),
                        "population_error_over_population_logdet_gradient_norm": pop_norm(&pop_err[si][s]) / pop_norm(&pop_logdet).max(1e-300),
                        "population_error_over_population_closure_gradient_norm": pop_norm(&pop_err[si][s]) / pop_norm(&pop_gradient).max(1e-300),
                    }),
                );
            }
            serde_json::Value::Object(entry)
        })
        .collect();
    let report = json!({
        "subjects": rows.len(),
        "repeats": repeats,
        "free_theta_len": free_len,
        "fixed_free": plan.free_fixed_indices().len(),
        "residual_free": plan.free_residual_indices().len(),
        "timing_step": TIMING_STEP,
        "total_jet_ms": total_jet,
        "total_fd_central_plan_rebuild_ms": total_fd_build,
        "total_fd_central_solve_ms": total_fd_solve,
        "total_fd_forward_plan_rebuild_ms": total_fd_forward_build,
        "total_fd_forward_solve_ms": total_fd_forward_solve,
        "total_single_eta_only_second_order_ms": total_second,
        "population_logdet_gradient_norm": pop_norm(&pop_logdet),
        "population_closure_gradient_norm": pop_norm(&pop_gradient),
        "by_step": by_step,
        "rows": rows,
    });
    let text = serde_json::to_string_pretty(&report).unwrap();
    match flag("--output") {
        Some(path) => fs::write(path, text).expect("write report"),
        None => println!("{text}"),
    }
}
