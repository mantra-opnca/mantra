//! Machine-readable evidence for the adaptive Gauss-Hermite objective (issue #252).
//!
//! `agq_evidence [OUTPUT.json]` writes one report with:
//!
//! - `value_ladder`: the error of `AdaptiveGaussHermiteContinuous` at n = 1, 2, 3, 5, 9, 15 against
//!   the *true* marginal integral, computed by nested composite Simpson (`mantra-reference`, an
//!   algorithm unrelated to Gauss-Hermite), on weakly identified, skewed posteriors in one and two
//!   random effects, with the oracle's own self-convergence;
//! - `reference_agreement`: production against the independent reference AGQ
//!   (`mantra_reference::agq`: its own mode search, Hessian, Hermite rule and summation) for the
//!   value, and for the gradient and Hessian against that reference's own finite differences;
//! - `mutants`: how far each plausible implementation error (no `exp(|x|^2)` correction, `H` for
//!   `H^-1`, a dropped constant, pruning by raw Hermite weight, frozen adaptive nodes) is from
//!   production, in the value and in the gradient;
//! - `laplace_adequacy`: the a-priori second-order correction against the measured grid gain as the
//!   posterior departs from Gaussian, reported where it fails as well as where it works;
//! - `identities`: `n = 1` against the existing `LaplaceContinuous` closure.

#[path = "support/agq_models.rs"]
mod agq_models;

use agq_models::{plan, population, Config};
use mantra_data::SegmentedPopulation;
use mantra_engine::{
    conditional_nll, evaluate_population_with_approximation, observation_nll, simulate_subject,
};
use mantra_geometry::laplace_adequacy::analyze_laplace_adequacy;
use mantra_information::{
    population_agq_nll_gradient_cached, population_agq_nll_observed_hessian_cached,
    population_laplace_nll_implicit_function_theorem_closure_cached,
};
use mantra_manifolds::SpdPoint;
use mantra_model::{
    ExecutableModelPlan, GenericOdeSolverPolicy, MarginalApproximation, RuntimePolicy,
};
use mantra_reference::agq::{
    frozen_grid_nll, reference_agq_grid, reference_agq_nll, ReferenceGrid, Variant,
};
use serde_json::{json, Value};

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

fn agq(nodes: usize) -> MarginalApproximation {
    MarginalApproximation::from_nodes(nodes).unwrap()
}

fn production_total(
    plan: &ExecutableModelPlan,
    people: &SegmentedPopulation,
    nodes: usize,
) -> Vec<(String, f64)> {
    let evaluation =
        evaluate_population_with_approximation(plan, people, &policy(), agq(nodes), None, None)
            .unwrap();
    evaluation
        .subjects
        .iter()
        .map(|s| (s.subject.0.clone(), s.laplace_nll))
        .collect()
}

// ---- true-integral oracles ----------------------------------------------------------------------

/// `-ln E_z[exp(-g(z))]` for `z ~ N(0, I)` by *unwindowed* composite Simpson over `[-9, 9]^q`,
/// shifted by the smallest value on a coarse scan for stability. The windowed oracles in
/// `mantra_reference::marginal_likelihood` size their window from the curvature at the mode and
/// silently miss the plateau tail of a weakly identified posterior (the data likelihood saturates
/// as the elimination rate goes to zero), which is exactly the regime this evidence targets, so
/// the full prior domain is integrated and the result is checked by doubling the panels.
fn full_domain_neg_log_marginal(
    dimension: usize,
    g: &dyn Fn(&[f64]) -> f64,
    intervals: usize,
) -> f64 {
    use mantra_reference::variability::reference_simpson_normal_expectation_on_interval;
    let (lo, hi) = (-9.0_f64, 9.0_f64);
    let scan = 41usize;
    let mut minimum = f64::INFINITY;
    let mut index = vec![0usize; dimension];
    loop {
        let z: Vec<f64> = index
            .iter()
            .map(|&i| lo + (hi - lo) * i as f64 / (scan - 1) as f64)
            .collect();
        minimum = minimum.min(g(&z));
        let mut axis = dimension;
        loop {
            if axis == 0 {
                let integral = match dimension {
                    1 => reference_simpson_normal_expectation_on_interval(
                        |z| (-(g(&[z]) - minimum)).exp(),
                        lo,
                        hi,
                        intervals,
                    ),
                    2 => reference_simpson_normal_expectation_on_interval(
                        |a| {
                            reference_simpson_normal_expectation_on_interval(
                                |b| (-(g(&[a, b]) - minimum)).exp(),
                                lo,
                                hi,
                                intervals,
                            )
                        },
                        lo,
                        hi,
                        intervals,
                    ),
                    other => panic!("no Simpson oracle for q = {other}"),
                };
                return minimum - integral.ln();
            }
            axis -= 1;
            index[axis] += 1;
            if index[axis] < scan {
                break;
            }
            index[axis] = 0;
        }
    }
}

/// The true `-ln` marginal of every subject at one of two panel counts (the finer is the oracle
/// value; the pair gives its self-convergence). `g(z)` is the data-only negative log density at
/// `eta = L z` with `L L^T = Omega`; the prior is the standard-normal weight.
fn oracle_marginals(
    plan: &ExecutableModelPlan,
    people: &SegmentedPopulation,
    fine: bool,
) -> Vec<(String, f64)> {
    let intervals = match (plan.eta_dimension(), fine) {
        (1, false) => 4000,
        (1, true) => 8000,
        (_, false) => 240,
        (_, true) => 480,
    };
    let omega = plan.omega.clone();
    let q = plan.eta_dimension();
    let mut lower = vec![vec![0.0; q]; q];
    for i in 0..q {
        for j in 0..=i {
            let sum: f64 = (0..j).map(|k| lower[i][k] * lower[j][k]).sum();
            lower[i][j] = if i == j {
                (omega[i][i] - sum).sqrt()
            } else {
                (omega[i][j] - sum) / lower[j][j]
            };
        }
    }
    people
        .subjects
        .iter()
        .map(|subject| {
            let data_nll = |eta: &[f64]| -> f64 {
                simulate_subject(plan, subject, eta, GenericOdeSolverPolicy::default())
                    .and_then(|predictions| observation_nll(&predictions, plan.primary_residual()))
                    .unwrap_or(f64::INFINITY)
            };
            let g = |z: &[f64]| -> f64 {
                let eta: Vec<f64> = (0..q)
                    .map(|a| (0..=a).map(|b| lower[a][b] * z[b]).sum())
                    .collect();
                data_nll(&eta)
            };
            (
                subject.subject.0.clone(),
                full_domain_neg_log_marginal(q, &g, intervals),
            )
        })
        .collect()
}

fn value_ladder() -> Value {
    let fixtures = [
        (
            "one random effect (skewed, weakly identified)",
            Config {
                kernel: "matrix_exponential",
                q: 1,
                endpoints: 1,
                subjects: 8,
                observations: 2,
                sigma_add: 25.0,
                omega_scale: 3.0,
            },
        ),
        (
            "two random effects, dense Omega (skewed, weakly identified)",
            Config {
                kernel: "matrix_exponential",
                q: 2,
                endpoints: 1,
                subjects: 6,
                observations: 2,
                sigma_add: 25.0,
                omega_scale: 3.0,
            },
        ),
    ];
    let mut out = Vec::new();
    for (label, config) in fixtures {
        let truth = plan(config);
        let people = population(config, &truth);
        let coarse = oracle_marginals(&truth, &people, false);
        let fine = oracle_marginals(&truth, &people, true);
        let convergence: f64 = coarse
            .iter()
            .zip(&fine)
            .map(|(a, b)| (a.1 - b.1).abs())
            .fold(0.0, f64::max);
        let oracle_total: f64 = fine.iter().map(|s| s.1).sum();
        let mut rows = Vec::new();
        for nodes in [1usize, 2, 3, 5, 9, 15] {
            let production = production_total(&truth, &people, nodes);
            let total: f64 = production.iter().map(|s| s.1).sum();
            let worst = production
                .iter()
                .zip(&fine)
                .map(|(p, o)| (p.1 - o.1).abs())
                .fold(0.0, f64::max);
            rows.push(json!({
                "nodes_per_dimension": nodes,
                "nodes_per_subject": (nodes as u64).pow(config.q as u32),
                "total_error": total - oracle_total,
                "max_abs_subject_error": worst,
            }));
        }
        out.push(json!({
            "fixture": label, "q": config.q, "subjects": config.subjects,
            "oracle": "unwindowed composite Simpson over the full prior domain [-9, 9]^q on the exact marginal integral (mantra-reference's Simpson primitive), at two panel counts",
            "oracle_total": oracle_total, "oracle_max_subject_self_convergence": convergence,
            "rows": rows,
        }));
    }
    json!(out)
}

// ---- production vs the independent reference AGQ -----------------------------------------------

/// The reference builds its mode and Hessian from finite differences of `Q`, which amplify the
/// solver error of a `generic_ode` kernel by `1/h^2`: it integrates at a much tighter tolerance
/// than production's default (production reads exact jets and needs no such care).
fn reference_solver() -> GenericOdeSolverPolicy {
    let mut solver = GenericOdeSolverPolicy::default();
    solver.tolerances.rtol = 1e-12;
    solver.tolerances.atol = 1e-14;
    solver
}

fn subject_q<'a>(
    plan: &'a ExecutableModelPlan,
    subject: &'a mantra_data::SubjectEvents,
) -> impl Fn(&[f64]) -> f64 + 'a {
    move |eta: &[f64]| {
        conditional_nll(plan, subject, eta, reference_solver()).unwrap_or(f64::INFINITY)
    }
}

fn reference_subjects(
    plan: &ExecutableModelPlan,
    people: &SegmentedPopulation,
    nodes: usize,
    variant: Variant,
) -> Vec<(String, f64)> {
    people
        .subjects
        .iter()
        .map(|subject| {
            let q = subject_q(plan, subject);
            let value = reference_agq_nll(&q, &vec![0.0; plan.eta_dimension()], nodes, variant)
                .expect("reference mode search converges")
                .nll;
            (subject.subject.0.clone(), value)
        })
        .collect()
}

fn plan_at(base: &ExecutableModelPlan, theta: &[f64]) -> ExecutableModelPlan {
    let p = base.fixed_parameter_ids.len();
    let r = base.residual_parameter_ids().len();
    let (fixed, rest) = theta.split_at(p);
    let (residual, omega) = rest.split_at(r);
    let matrix = SpdPoint::from_coordinates(base.eta_dimension(), omega)
        .unwrap()
        .matrix;
    base.with_fixed_log_coordinates(fixed)
        .unwrap()
        .with_residual_log_coordinates(residual)
        .unwrap()
        .with_omega(&matrix)
        .unwrap()
}

fn theta_of(base: &ExecutableModelPlan) -> Vec<f64> {
    let mut theta = base.fixed_log_coordinates();
    theta.extend(base.residual_log_coordinates());
    theta.extend(
        SpdPoint::new(base.omega.clone())
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    theta
}

fn reference_population(
    plan: &ExecutableModelPlan,
    people: &SegmentedPopulation,
    nodes: usize,
    variant: Variant,
) -> f64 {
    reference_subjects(plan, people, nodes, variant)
        .iter()
        .map(|s| s.1)
        .sum()
}

fn fd_gradient(
    plan: &ExecutableModelPlan,
    people: &SegmentedPopulation,
    f: &dyn Fn(&ExecutableModelPlan) -> f64,
    h: f64,
) -> Vec<f64> {
    let theta = theta_of(plan);
    (0..theta.len())
        .map(|i| {
            let (mut plus, mut minus) = (theta.clone(), theta.clone());
            plus[i] += h;
            minus[i] -= h;
            let _ = people;
            (f(&plan_at(plan, &plus)) - f(&plan_at(plan, &minus))) / (2.0 * h)
        })
        .collect()
}

fn relative_gap(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() / y.abs().max(1.0))
        .fold(0.0, f64::max)
}

fn reference_agreement() -> Value {
    let fixtures = [
        (
            "one effect, one endpoint",
            Config {
                kernel: "matrix_exponential",
                q: 1,
                endpoints: 1,
                subjects: 5,
                observations: 3,
                sigma_add: 15.0,
                omega_scale: 2.0,
            },
        ),
        (
            "two effects, dense Omega, two endpoints",
            Config {
                kernel: "matrix_exponential",
                q: 2,
                endpoints: 2,
                subjects: 5,
                observations: 3,
                sigma_add: 12.0,
                omega_scale: 2.0,
            },
        ),
        (
            "three effects, dense Omega, two endpoints",
            Config {
                kernel: "matrix_exponential",
                q: 3,
                endpoints: 2,
                subjects: 4,
                observations: 3,
                sigma_add: 12.0,
                omega_scale: 1.5,
            },
        ),
        (
            "generic_ode, two effects, dense Omega",
            Config {
                kernel: "generic_ode",
                q: 2,
                endpoints: 2,
                subjects: 4,
                observations: 3,
                sigma_add: 12.0,
                omega_scale: 2.0,
            },
        ),
    ];
    let mut out = Vec::new();
    for (label, config) in fixtures {
        let truth = plan(config);
        let people = population(config, &truth);
        let mut rows = Vec::new();
        for nodes in [2usize, 3, 5, 7] {
            if (nodes as u64).pow(config.q as u32) > 400 {
                continue;
            }
            let production = production_total(&truth, &people, nodes);
            let reference = reference_subjects(&truth, &people, nodes, Variant::Correct);
            let value_gap = production
                .iter()
                .zip(&reference)
                .map(|(p, r)| (p.1 - r.1).abs() / r.1.abs().max(1.0))
                .fold(0.0, f64::max);
            let gradient =
                population_agq_nll_gradient_cached(&truth, &people, &policy(), nodes, None)
                    .unwrap()
                    .gradient
                    .gradient
                    .values;
            // The reference differentiates its own objective by central differences over a documented
            // step grid; the finite-difference error has a truncation branch (large h) and a noise
            // branch (small h), so every step is reported and the best is the figure of merit.
            let mut by_step = serde_json::Map::new();
            for h in [1e-2_f64, 3e-3, 1e-3] {
                let reference_gradient = fd_gradient(
                    &truth,
                    &people,
                    &|p| reference_population(p, &people, nodes, Variant::Correct),
                    h,
                );
                by_step.insert(
                    format!("{h:e}"),
                    json!(relative_gap(&gradient, &reference_gradient)),
                );
            }
            let best = by_step
                .values()
                .filter_map(Value::as_f64)
                .fold(f64::INFINITY, f64::min);
            rows.push(json!({
                "nodes_per_dimension": nodes,
                "max_relative_subject_value_gap": value_gap,
                "max_relative_gradient_gap_vs_reference_fd_by_step": by_step,
                "best_max_relative_gradient_gap_vs_reference_fd": best,
            }));
        }
        out.push(json!({"fixture": label, "q": config.q, "kernel": config.kernel, "endpoints": config.endpoints, "rows": rows}));
    }
    json!(out)
}

fn mutants() -> Value {
    let config = Config {
        kernel: "matrix_exponential",
        q: 2,
        endpoints: 2,
        subjects: 5,
        observations: 3,
        sigma_add: 12.0,
        omega_scale: 2.0,
    };
    let truth = plan(config);
    let people = population(config, &truth);
    let nodes = 5;
    let production = production_total(&truth, &people, nodes);
    let production_gradient =
        population_agq_nll_gradient_cached(&truth, &people, &policy(), nodes, None)
            .unwrap()
            .gradient
            .gradient
            .values;
    let mut rows = Vec::new();
    for (name, variant) in [
        (
            "omit the exp(|x|^2) Gauss-Hermite correction",
            Variant::OmitGaussianCorrection,
        ),
        (
            "scale the grid by H instead of H^-1",
            Variant::ScaleByHessian,
        ),
        (
            "drop the (q/2) ln(2 pi) normalization",
            Variant::DropNormalization,
        ),
        (
            "prune nodes by raw Hermite weight (< 0.05)",
            Variant::PruneByRawWeight(0.05),
        ),
    ] {
        let wrong = reference_subjects(&truth, &people, nodes, variant);
        let value_gap = production
            .iter()
            .zip(&wrong)
            .map(|(p, w)| (p.1 - w.1).abs())
            .fold(0.0, f64::max);
        let gradient_gap = if matches!(variant, Variant::DropNormalization) {
            // A constant has no gradient: distinguished at the value level only.
            Value::Null
        } else {
            let wrong_gradient = fd_gradient(
                &truth,
                &people,
                &|p| reference_population(p, &people, nodes, variant),
                1e-3,
            );
            json!(relative_gap(&production_gradient, &wrong_gradient))
        };
        rows.push(json!({"mutant": name, "max_abs_subject_value_gap_nats": value_gap, "max_relative_gradient_gap": gradient_gap}));
    }
    // Frozen adaptive nodes.
    let grids: Vec<ReferenceGrid> = people
        .subjects
        .iter()
        .map(|subject| {
            let q = subject_q(&truth, subject);
            reference_agq_grid(&q, &vec![0.0; truth.eta_dimension()], nodes).unwrap()
        })
        .collect();
    let frozen = |p: &ExecutableModelPlan| -> f64 {
        people
            .subjects
            .iter()
            .zip(&grids)
            .map(|(subject, grid)| {
                let q = subject_q(p, subject);
                frozen_grid_nll(grid, &q)
            })
            .sum()
    };
    let frozen_gradient = fd_gradient(&truth, &people, &frozen, 1e-3);
    rows.push(json!({
        "mutant": "freeze the adaptive nodes at the base point (drop the node response to theta)",
        "max_abs_subject_value_gap_nats": 0.0,
        "max_relative_gradient_gap": relative_gap(&production_gradient, &frozen_gradient),
    }));
    json!({"fixture": "two effects, dense Omega, two endpoints, n = 5", "rows": rows})
}

fn laplace_adequacy() -> Value {
    let people = {
        let data: [(&str, &[(f64, f64)]); 4] = [
            ("a", &[(2.0, 55.0), (9.0, 22.0)]),
            ("b", &[(3.0, 38.0), (12.0, 3.0)]),
            ("c", &[(1.5, 70.0), (6.0, 24.0)]),
            ("d", &[(2.5, 48.0), (8.0, 30.0)]),
        ];
        use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord};
        use mantra_types::{SemanticId, SubjectId};
        let mut records = Vec::new();
        for (name, observations) in data {
            records.push(EventRecord {
                endpoint: None,
                subject: SubjectId(name.into()),
                time: 0.0,
                order: None,
                source_row: 0,
                event: EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: Some(100.0),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            });
            for (row, (time, value)) in observations.iter().enumerate() {
                records.push(EventRecord {
                    endpoint: Some(SemanticId("PARENT".into())),
                    subject: SubjectId(name.into()),
                    time: *time,
                    order: None,
                    source_row: row + 1,
                    event: EventKind::Observation { value: *value },
                });
            }
        }
        compile_events(&records).unwrap()
    };
    let mut regimes = Vec::new();
    for omega_scale in [0.5_f64, 1.0, 2.0, 4.0] {
        // One random effect on KE: variance 0.3 * omega_scale, residual SD growing with it.
        let config = Config {
            kernel: "matrix_exponential",
            q: 1,
            endpoints: 1,
            subjects: 4,
            observations: 2,
            sigma_add: 6.0 * omega_scale.sqrt() * 1.5,
            omega_scale,
        };
        let truth = plan(config);
        let report = analyze_laplace_adequacy(&truth, &people, &policy(), Some(21)).unwrap();
        let measured = report.totals.measured.as_ref().unwrap();
        let relative_error =
            (report.totals.predicted_log_marginal_gain - measured.measured_log_marginal_gain).abs()
                / measured.measured_log_marginal_gain.abs();
        let sign_failures = report
            .subjects
            .iter()
            .filter(|s| {
                let m = s.measured_log_marginal_gain.unwrap();
                m.abs() > 1e-3 && m.signum() != s.predicted_log_marginal_gain.signum()
            })
            .count();
        regimes.push(json!({
            "random_effect_variance": 0.3 * omega_scale, "residual_sd": config.sigma_add,
            "predicted_total_gain": report.totals.predicted_log_marginal_gain,
            "measured_total_gain_n21": measured.measured_log_marginal_gain,
            "relative_error_of_predicted_total": relative_error,
            "subjects_with_wrong_sign": sign_failures,
            "laplace_objective": report.totals.laplace_objective,
            "corrected_objective": report.totals.corrected_objective,
            "agq_objective_n21": measured.agq_objective,
            "subjects": report.subjects.iter().map(|s| json!({
                "subject": s.subject.0, "predicted": s.predicted_log_marginal_gain,
                "measured": s.measured_log_marginal_gain, "kurtosis_term": s.kurtosis_term,
                "skewness_trace_term": s.skewness_trace_term, "skewness_full_term": s.skewness_full_term,
            })).collect::<Vec<_>>(),
        }));
    }
    json!({"note": "n = 21 adaptive grid is the measured reference; the prediction is a first-order expansion and degrades as the posterior departs from Gaussian", "regimes": regimes})
}

fn identities() -> Value {
    let config = Config {
        kernel: "matrix_exponential",
        q: 2,
        endpoints: 2,
        subjects: 5,
        observations: 3,
        sigma_add: 12.0,
        omega_scale: 2.0,
    };
    let truth = plan(config);
    let people = population(config, &truth);
    let agq1 =
        population_agq_nll_observed_hessian_cached(&truth, &people, &policy(), 1, None).unwrap();
    let (laplace_gradient, laplace_hessian) =
        population_laplace_nll_implicit_function_theorem_closure_cached(
            &truth,
            &people,
            &policy(),
            None,
        )
        .unwrap();
    let gradient_gap = agq1
        .gradient
        .gradient
        .values
        .iter()
        .zip(&laplace_gradient.gradient.values)
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0, f64::max);
    let hessian = agq1.hessian.as_ref().unwrap();
    let hessian_gap = hessian
        .information
        .values
        .iter()
        .flatten()
        .zip(laplace_hessian.information.values.iter().flatten())
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0, f64::max);
    let value_gap = {
        let one = production_total(&truth, &people, 1);
        let laplace = evaluate_population_with_approximation(
            &truth,
            &people,
            &policy(),
            MarginalApproximation::LaplaceContinuous,
            None,
            None,
        )
        .unwrap();
        one.iter()
            .zip(&laplace.subjects)
            .map(|(a, b)| (a.1 - b.laplace_nll).abs())
            .fold(0.0, f64::max)
    };
    json!({
        "statement": "n = 1 reduces exactly to LaplaceContinuous: the request resolves to the existing path (value bitwise), and the one-node grid closure reproduces the existing exact gradient and observed Hessian",
        "value_max_abs_gap": value_gap,
        "gradient_max_relative_gap_one_node_closure_vs_laplace_closure": gradient_gap,
        "observed_hessian_max_relative_gap_one_node_closure_vs_laplace_closure": hessian_gap,
    })
}

fn main() {
    let output = std::env::args().nth(1);
    let report = json!({
        "schema": "agq-evidence/v1",
        "value_ladder": value_ladder(),
        "reference_agreement": reference_agreement(),
        "mutants": mutants(),
        "laplace_adequacy": laplace_adequacy(),
        "identities": identities(),
    });
    let text = serde_json::to_string_pretty(&report).unwrap();
    match output {
        Some(path) => std::fs::write(path, text + "\n").unwrap(),
        None => println!("{text}"),
    }
}
