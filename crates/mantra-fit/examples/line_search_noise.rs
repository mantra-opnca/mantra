//! What limits a line search on the adaptive objective (issue #268).
//!
//! `line_search_noise OUTPUT.json [rq2|rq4|ravine]`. The default mode writes two measurements on the #252
//! benchmark model (`matrix_exponential`, `q = 2`, 24 subjects):
//!
//! * the *noise scan*: `Bfgs` is fitted to its stall (gradient norm ~3e-4), the objective is evaluated on
//!   a fine grid of steps along random directions in parameter space, a cubic is fitted and its residual
//!   is the round-off-like noise a line search sees. The cubic needs no gradient, so the number is a
//!   property of the objective alone. Repeated for several `eta_tolerance` values, node counts and the
//!   `generic_ode` kernel;
//! * the *stall anatomy*: the objective along the last accepted BFGS step with the conditional modes
//!   warm-started from the step's start, as a line search evaluates it, for several `eta_tolerance`
//!   values. A change that is not the slope an accurate run sees is a bias from stopping the mode
//!   search early.
//!
//! `rq2` fits `Bfgs` and `Lbfgs` on a corpus from starts that differ by a relative 1e-11 (does the
//! `converged` verdict split?); `rq4` fits the `q = 3` models the issue names, with both grid factors;
//! `ravine` decodes where the `q = 3` `Bfgs` run goes (covariance, per-subject Hessian
//! log-determinants, the objective on finer grids).

#[path = "support/agq_models.rs"]
mod agq_models;

use agq_models::{plan, population, Config, BASELINE};
use mantra_data::SegmentedPopulation;
use mantra_engine::evaluate_population_with_approximation;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{ExecutableModelPlan, MarginalApproximation, RuntimePolicy};
use serde_json::{json, Value};

const FIT_ITERATIONS: usize = 60;
const GRID: usize = 41;
/// Half-width of the relative parameter step grid.
const HALF_WIDTH: f64 = 1e-5;

fn start_model(truth: &ExecutableModelPlan) -> ExecutableModelPlan {
    let mut model = truth.model.clone();
    for parameter in &mut model.parameters {
        parameter.value *= if parameter.id.0.starts_with("SIG") {
            1.4
        } else {
            0.8
        };
    }
    model.compile().unwrap()
}

fn objective(
    model: &ExecutableModelPlan,
    people: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approx: MarginalApproximation,
) -> f64 {
    evaluate_population_with_approximation(model, people, policy, approx, None, None)
        .unwrap()
        .objective
        .expect("objective")
}

/// Least-squares cubic through `(t, y)`; returns the residual RMS and max.
#[allow(clippy::needless_range_loop)]
fn cubic_residual(t: &[f64], y: &[f64]) -> (f64, f64) {
    let m = 4;
    let mut a = vec![vec![0.0; m + 1]; m];
    for (&ti, &yi) in t.iter().zip(y) {
        let basis: Vec<f64> = (0..m).map(|k| ti.powi(k as i32)).collect();
        for r in 0..m {
            for c in 0..m {
                a[r][c] += basis[r] * basis[c];
            }
            a[r][m] += basis[r] * yi;
        }
    }
    for col in 0..m {
        let pivot = (col..m)
            .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
            .unwrap();
        a.swap(col, pivot);
        for row in 0..m {
            if row != col {
                let f = a[row][col] / a[col][col];
                for k in col..=m {
                    a[row][k] -= f * a[col][k];
                }
            }
        }
    }
    let coef: Vec<f64> = (0..m).map(|k| a[k][m] / a[k][k]).collect();
    let mut sum = 0.0;
    let mut max: f64 = 0.0;
    for (&ti, &yi) in t.iter().zip(y) {
        let fit: f64 = coef
            .iter()
            .enumerate()
            .map(|(k, c)| c * ti.powi(k as i32))
            .sum();
        let r = (yi - fit).abs();
        sum += r * r;
        max = max.max(r);
    }
    ((sum / t.len() as f64).sqrt(), max)
}

/// Objective noise at `model`: RMS and max residual of a cubic along each of `directions`.
fn noise_at(
    model: &ExecutableModelPlan,
    people: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approx: MarginalApproximation,
    directions: usize,
) -> Value {
    let mut state = 0x9e3779b97f4a7c15u64;
    let mut next_sign = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        if (state >> 33) & 1 == 0 {
            1.0
        } else {
            -1.0
        }
    };
    let base = objective(model, people, policy, approx);
    let mut rms = Vec::new();
    let mut max = Vec::new();
    for _ in 0..directions {
        let signs: Vec<f64> = model.model.parameters.iter().map(|_| next_sign()).collect();
        let (mut t, mut y) = (Vec::new(), Vec::new());
        for i in 0..GRID {
            let s = (i as f64 / (GRID - 1) as f64 * 2.0 - 1.0) * HALF_WIDTH;
            let mut m = model.model.clone();
            for (p, sign) in m.parameters.iter_mut().zip(&signs) {
                p.value *= 1.0 + s * sign;
            }
            y.push(objective(&m.compile().unwrap(), people, policy, approx) - base);
            t.push(s / HALF_WIDTH);
        }
        let (r, mx) = cubic_residual(&t, &y);
        rms.push(r);
        max.push(mx);
    }
    let mean = rms.iter().sum::<f64>() / rms.len() as f64;
    json!({
        "objective": base, "directions": directions, "noise_rms_mean": mean,
        "noise_rms": rms, "noise_max": max,
    })
}

fn stall_point(
    config: Config,
    nodes: usize,
    policy: &RuntimePolicy,
    iterations: usize,
) -> (ExecutableModelPlan, SegmentedPopulation, Value) {
    let truth = plan(config);
    let people = population(config, &truth);
    let fit = fit_with_optimizer(
        OptimizerKind::Bfgs,
        &start_model(&truth),
        &people,
        policy,
        &FitConfig {
            max_iterations: iterations,
            marginal_approximation: MarginalApproximation::from_nodes(nodes).unwrap(),
            ..FitConfig::default()
        },
    )
    .unwrap();
    let last = fit.iterations.last().unwrap();
    let info = json!({
        "iterations": fit.iterations.len(), "gradient_norm": last.gradient_norm,
        "objective": fit.objective, "converged": fit.converged,
    });
    (fit.model.compile().unwrap(), people, info)
}

/// Anatomy of the stalled line search. `x15` is the iterate the 16th search starts from and
/// `x16` the full step an accurate-mode (`eta_tolerance = 1e-6`) run takes from it, so `d = x16 -
/// x15` plays the BFGS direction. For each `eta_tolerance` the objective is evaluated along
/// `x15 + alpha d` with the modes warm-started from `x15`, as a real line search does, and the
/// change relative to `x15` is reported. An objective that carries a mode-tolerance bias shows a
/// change that is not the slope an accurate run sees.
fn anatomy(nodes: usize) -> Value {
    let config = BASELINE;
    let approx = MarginalApproximation::from_nodes(nodes).unwrap();
    let accurate = RuntimePolicy {
        eta_tolerance: 1e-6,
        ..RuntimePolicy::default()
    };
    let (x15, people, _) = stall_point(config, nodes, &accurate, 15);
    let (x16, _, _) = stall_point(config, nodes, &accurate, 16);
    let blend = |alpha: f64| {
        let mut m = x15.model.clone();
        for (p, q) in m.parameters.iter_mut().zip(&x16.model.parameters) {
            p.value += alpha * (q.value - p.value);
        }
        for (b, c) in m.random_effects.iter_mut().zip(&x16.model.random_effects) {
            for (r, rc) in b.covariance.iter_mut().zip(&c.covariance) {
                for (v, vc) in r.iter_mut().zip(rc) {
                    *v += alpha * (vc - *v);
                }
            }
        }
        m.compile().unwrap()
    };
    let alphas: Vec<f64> = (0..=10).map(|k| 0.5f64.powi(k)).collect();
    let mut rows = Vec::new();
    for tolerance in [1e-4, 1e-5, 1e-6, 1e-7] {
        let policy = RuntimePolicy {
            eta_tolerance: tolerance,
            ..RuntimePolicy::default()
        };
        let base_eval =
            evaluate_population_with_approximation(&x15, &people, &policy, approx, None, None)
                .unwrap();
        let f0 = base_eval.objective.unwrap();
        let mut cache = mantra_engine::SubjectModeCache::default();
        cache.record_from_population(&base_eval);
        let changes: Vec<f64> = alphas
            .iter()
            .map(|&a| {
                evaluate_population_with_approximation(
                    &blend(a),
                    &people,
                    &policy,
                    approx,
                    Some(&cache),
                    None,
                )
                .unwrap()
                .objective
                .unwrap()
                    - f0
            })
            .collect();
        let slopes: Vec<f64> = changes.iter().zip(&alphas).map(|(c, a)| c / a).collect();
        eprintln!(
            "anatomy n={nodes} eta_tol={tolerance:e}: slope at alpha=2^-10 {:.3e}, at 1 {:.3e}",
            slopes[10], slopes[0]
        );
        rows.push(json!({"eta_tolerance": tolerance, "alphas": alphas, "change": changes, "slope": slopes}));
    }
    json!({"nodes_per_dimension": nodes, "rows": rows})
}

/// RQ2 corpus: `Bfgs` and `Lbfgs` fits from `starts` starts that differ by a relative 1e-11 (round-off
/// scale), so a verdict that depends on round-off shows as a split. The committed `rq2_before.json`
/// was measured with the build before issue #268's rule (a search that accepts nothing never
/// reached the plateau test); `rq2_after.json` is this build.
fn rq2(starts: usize) -> Value {
    let cases: Vec<(&str, Config, usize)> = vec![
        ("me q2 s24 n1", BASELINE, 1),
        ("me q2 s24 n5", BASELINE, 5),
        (
            "me q2 s48 n3",
            Config {
                subjects: 48,
                ..BASELINE
            },
            3,
        ),
        ("me q3 s24 n3", Config { q: 3, ..BASELINE }, 3),
        (
            "ode q2 s12 n3",
            Config {
                kernel: "generic_ode",
                subjects: 12,
                ..BASELINE
            },
            3,
        ),
    ];
    let mut rows = Vec::new();
    for (label, config, nodes) in cases {
        let truth = plan(config);
        let people = population(config, &truth);
        let approx = MarginalApproximation::from_nodes(nodes).unwrap();
        let policy = RuntimePolicy::default();
        let reference = fit_with_optimizer(
            OptimizerKind::Rtr,
            &start_model(&truth),
            &people,
            &policy,
            &FitConfig {
                max_iterations: 100,
                marginal_approximation: approx,
                ..FitConfig::default()
            },
        )
        .map(|f| f.objective)
        .unwrap_or(f64::NAN);
        for optimizer in [OptimizerKind::Bfgs, OptimizerKind::Lbfgs] {
            for k in 0..starts {
                let mut model = truth.model.clone();
                for parameter in &mut model.parameters {
                    parameter.value *= (if parameter.id.0.starts_with("SIG") {
                        1.4
                    } else {
                        0.8
                    }) * (1.0 + k as f64 * 1e-11);
                }
                let initial = model.compile().unwrap();
                let t = std::time::Instant::now();
                let fit = fit_with_optimizer(
                    optimizer,
                    &initial,
                    &people,
                    &policy,
                    &FitConfig {
                        max_iterations: 300,
                        marginal_approximation: approx,
                        ..FitConfig::default()
                    },
                );
                let seconds = t.elapsed().as_secs_f64();
                rows.push(match fit {
                    Ok(f) => {
                        let evals: u64 = f.iterations.iter().map(|i| i.evaluations.objective + i.evaluations.trial).sum();
                        json!({"case": label, "optimizer": format!("{optimizer:?}"), "start": k,
                            "converged": f.converged, "stopped_at_noise_floor": f.stopped_at_noise_floor,
                            "iterations": f.iterations.len(), "objective_evaluations": evals,
                            "objective": f.objective, "reference_objective": reference,
                            "gradient_norm": f.iterations.last().map(|i| i.gradient_norm),
                            "failed_subjects": f.population_evaluation.failed_subjects, "seconds": seconds})
                    }
                    Err(e) => json!({"case": label, "optimizer": format!("{optimizer:?}"), "start": k,
                        "error": e.to_string(), "seconds": seconds}),
                });
                eprintln!(
                    "rq2 {label} {optimizer:?} start {k}: {}",
                    rows.last().unwrap()
                );
            }
        }
    }
    json!({"schema": "mantra.line-search-noise-rq2/v1", "starts": starts, "rows": rows})
}

/// RQ4: the `q = 3` `Lbfgs` iteration-cap claim of issue #268, tried with both grid factors.
fn rq4() -> Value {
    use mantra_model::{AgqSpec, GridFactor};
    let mut rows = Vec::new();
    for (q, subjects) in [(3usize, 24usize), (3, 48)] {
        let config = Config {
            q,
            subjects,
            ..BASELINE
        };
        let truth = plan(config);
        let people = population(config, &truth);
        for nodes in [3usize, 5] {
            for factor in [GridFactor::default(), GridFactor::InverseTransposeCholesky] {
                for optimizer in [OptimizerKind::Lbfgs, OptimizerKind::Bfgs] {
                    let approx =
                        MarginalApproximation::from_spec(AgqSpec::new(nodes, factor)).unwrap();
                    let t = std::time::Instant::now();
                    let fit = fit_with_optimizer(
                        optimizer,
                        &start_model(&truth),
                        &people,
                        &RuntimePolicy::default(),
                        &FitConfig {
                            max_iterations: 300,
                            marginal_approximation: approx,
                            ..FitConfig::default()
                        },
                    );
                    let row = match fit {
                        Ok(f) => {
                            json!({"q": q, "subjects": subjects, "nodes": nodes, "grid_factor": format!("{factor:?}"),
                            "optimizer": format!("{optimizer:?}"), "converged": f.converged, "iterations": f.iterations.len(),
                            "gradient_norm": f.iterations.last().map(|i| i.gradient_norm), "objective": f.objective,
                            "seconds": t.elapsed().as_secs_f64()})
                        }
                        Err(e) => {
                            json!({"q": q, "subjects": subjects, "nodes": nodes, "error": e.to_string()})
                        }
                    };
                    eprintln!("rq4 {row}");
                    rows.push(row);
                }
            }
        }
    }
    json!({"schema": "mantra.line-search-noise-rq4/v1", "rows": rows})
}

/// Eigenvalues of a small symmetric matrix by cyclic Jacobi sweeps, ascending.
#[allow(clippy::needless_range_loop)]
fn eigenvalues(m: &[Vec<f64>]) -> Vec<f64> {
    let n = m.len();
    let mut a = m.to_vec();
    for _ in 0..60 {
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let (c, s) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
                for k in 0..n {
                    let (akp, akq) = (a[k][p], a[k][q]);
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
            }
        }
    }
    let mut e: Vec<f64> = (0..n).map(|i| a[i][i]).collect();
    e.sort_by(|x, y| x.partial_cmp(y).unwrap());
    e
}

/// The `q = 3` `Bfgs` side finding of issue #268: `Bfgs` (24 subjects, `n = 3`) ends far below the
/// `rtr` optimum with a gradient of ~1e5. Decodes the iterate at several caps (is the covariance
/// collapsing? which subject's conditional Hessian is going singular?) and evaluates the `rtr`
/// optimum and two `Bfgs` points on finer grids.
fn ravine() -> Value {
    let config = Config { q: 3, ..BASELINE };
    let truth = plan(config);
    let people = population(config, &truth);
    let n3 = MarginalApproximation::from_nodes(3).unwrap();
    let policy = RuntimePolicy::default();
    let initial = start_model(&truth);
    let run = |optimizer, cap| {
        fit_with_optimizer(
            optimizer,
            &initial,
            &people,
            &policy,
            &FitConfig {
                max_iterations: cap,
                marginal_approximation: n3,
                ..FitConfig::default()
            },
        )
        .unwrap()
    };
    let eval = |model: &ExecutableModelPlan, nodes: usize| {
        let approx = MarginalApproximation::from_nodes(nodes).unwrap();
        evaluate_population_with_approximation(model, &people, &policy, approx, None, None).unwrap()
    };
    let rtr = run(OptimizerKind::Rtr, 100);
    let rtr_model = rtr.model.compile().unwrap();
    // The subject whose conditional Hessian is closest to singular at the end of the descent.
    let end = run(OptimizerKind::Bfgs, 32);
    let focus = eval(&end.model.compile().unwrap(), 3)
        .subjects
        .iter()
        .enumerate()
        .min_by(|a, b| {
            a.1.hessian_log_determinant
                .partial_cmp(&b.1.hessian_log_determinant)
                .unwrap()
        })
        .map(|(i, _)| i)
        .unwrap();
    let describe = |label: String, fit: &mantra_fit::FitResult| {
        let model = fit.model.compile().unwrap();
        let cold = eval(&model, 3);
        let logdets: Vec<f64> = cold
            .subjects
            .iter()
            .map(|s| s.hessian_log_determinant)
            .collect();
        let mut sorted = logdets.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let others: Vec<f64> = logdets
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != focus)
            .map(|(_, v)| *v)
            .collect();
        let eig = eigenvalues(&model.omega);
        json!({"label": label, "converged": fit.converged, "iterations": fit.iterations.len(),
            "gradient_norm": fit.iterations.last().map(|i| i.gradient_norm),
            "objective_in_fit": fit.objective, "objective_cold": cold.objective,
            "warm_cold_gap_focus": fit.population_evaluation.subjects[focus].laplace_nll
                - cold.subjects[focus].laplace_nll,
            "omega_eigenvalues": eig,
            "focus_subject": focus, "focus_log_det_h": logdets[focus],
            "other_subjects_log_det_h": [others.iter().cloned().fold(f64::INFINITY, f64::min),
                others.iter().cloned().fold(f64::NEG_INFINITY, f64::max)],
            "failed_subjects": cold.failed_subjects})
    };
    let mut points = vec![describe("rtr optimum".into(), &rtr)];
    for cap in [16usize, 20, 24, 28, 32] {
        let fit = run(OptimizerKind::Bfgs, cap);
        points.push(describe(format!("bfgs cap {cap}"), &fit));
        eprintln!("ravine {}", points.last().unwrap());
    }
    let mut grid = Vec::new();
    let named = [
        ("rtr optimum", rtr_model),
        (
            "bfgs cap 16",
            run(OptimizerKind::Bfgs, 16).model.compile().unwrap(),
        ),
        ("bfgs cap 32", end.model.compile().unwrap()),
    ];
    for nodes in [1usize, 3, 5, 7, 9, 13] {
        for (label, model) in &named {
            let e = eval(model, nodes);
            grid.push(json!({"nodes": nodes, "point": label, "objective": e.objective,
                "focus_subject_nll": e.subjects[focus].laplace_nll, "failed_subjects": e.failed_subjects}));
            eprintln!("ravine grid {}", grid.last().unwrap());
        }
    }
    json!({"schema": "mantra.line-search-noise-ravine/v1", "focus_subject": focus,
        "points": points, "grid": grid})
}

fn main() {
    let out = std::env::args().nth(1);
    if std::env::args().nth(2).as_deref() == Some("ravine") {
        let report = ravine();
        std::fs::write(out.unwrap(), serde_json::to_string_pretty(&report).unwrap()).unwrap();
        return;
    }
    if std::env::args().nth(2).as_deref() == Some("rq4") {
        let report = rq4();
        std::fs::write(out.unwrap(), serde_json::to_string_pretty(&report).unwrap()).unwrap();
        return;
    }
    if std::env::args().nth(2).as_deref() == Some("rq2") {
        let report = rq2(8);
        std::fs::write(out.unwrap(), serde_json::to_string_pretty(&report).unwrap()).unwrap();
        return;
    }
    let mut rows = Vec::new();
    // (label, kernel, nodes, eta_tolerance)
    let cases: Vec<(&str, &'static str, usize, f64)> = vec![
        ("matrix_exponential", "matrix_exponential", 5, 1e-5),
        ("matrix_exponential", "matrix_exponential", 5, 1e-6),
        ("matrix_exponential", "matrix_exponential", 5, 1e-8),
        ("matrix_exponential", "matrix_exponential", 5, 1e-10),
        ("matrix_exponential", "matrix_exponential", 1, 1e-5),
        ("matrix_exponential", "matrix_exponential", 3, 1e-5),
        ("generic_ode", "generic_ode", 5, 1e-5),
    ];
    for (label, kernel, nodes, eta_tolerance) in cases {
        let config = Config { kernel, ..BASELINE };
        let policy = RuntimePolicy {
            eta_tolerance,
            ..RuntimePolicy::default()
        };
        let (model, people, fit) = stall_point(config, nodes, &policy, FIT_ITERATIONS);
        let approx = MarginalApproximation::from_nodes(nodes).unwrap();
        let noise = noise_at(&model, &people, &policy, approx, 6);
        eprintln!(
            "{label} n={nodes} eta_tol={eta_tolerance:e}: |g|={:.2e} noise rms {:.2e}",
            fit["gradient_norm"].as_f64().unwrap_or(f64::NAN),
            noise["noise_rms_mean"].as_f64().unwrap()
        );
        rows.push(json!({
            "label": label, "kernel": kernel, "nodes_per_dimension": nodes,
            "eta_tolerance": eta_tolerance, "stall_fit": fit, "noise": noise,
        }));
    }
    let anatomies = vec![anatomy(5), anatomy(1)];
    let report = json!({ "schema": "mantra.line-search-noise/v1", "fit_iterations": FIT_ITERATIONS, "anatomy": anatomies,
        "grid": GRID, "relative_half_width": HALF_WIDTH, "rows": rows });
    if let Some(path) = out {
        std::fs::write(path, serde_json::to_string_pretty(&report).unwrap()).unwrap();
    }
}
