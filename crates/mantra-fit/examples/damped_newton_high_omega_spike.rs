//! Issue #190: why does the default `DampedNewton` eta optimizer fail at high-omega points where
//! `FisherScoring` converges every subject, and how widespread is it?
//!
//! Pre-registered predictions and the write-up live in
//! `validation/damped_newton_high_omega_spike/README.md`. On-demand only, not part of
//! `just validation`. Production code is read-only here: the per-iteration trace is a local
//! re-implementation of `damped_newton_eta_search`, checked against
//! `evaluate_subject_detailed` before any conclusion rests on it.
//!
//! Sections (`--section`, default `all`):
//! - `trace`: per-subject replica of the search at the failing point, plus a production cross-check.
//! - `warm`: `DampedNewton` seeded at the `FisherScoring` mode.
//! - `census`: cold `evaluate_population` under all three eta optimizers at every checked-in
//!   fixture point.
//! - `sweep`: raw `Omega_CL` scale sweep on an identity one-compartment model.
//! - `variants`: candidate `DampedNewton` search variants (replica-based), failed counts.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantra_data::{
    compile_event_document, load_event_document, SegmentedPopulation, SubjectEvents,
};
use mantra_engine::{
    conditional_nll, conditional_nll_gradient_hessian, evaluate_population,
    evaluate_subject_detailed, evaluate_subject_detailed_seeded, solve_cholesky,
    PopulationEvaluation,
};
use mantra_manifolds::symmetric_eigenvalues;
use mantra_model::{
    cholesky, cholesky_with_damping_floor, load_model_package, EtaOptimizerMode,
    ExecutableModelPlan, Expression, ModelPackage, RuntimePolicy, SemanticId,
};
use serde_json::{json, Value};

const ARMIJO_C1: f64 = 1e-4;
const DAMPING_CEILING: f64 = 1e12;
const RADIUS_INITIAL: f64 = 1.0;
const RADIUS_MIN: f64 = 1e-12;
const RADIUS_MAX: f64 = 100.0;
const OMEGA_GRID: [f64; 6] = [0.05, 0.1, 0.3, 1.0, 3.26, 10.0];
const FULL_TRACE_SUBJECTS: usize = 5;

struct Args {
    sections: Vec<String>,
    output: PathBuf,
}

fn parse_args(root: &Path) -> Args {
    let mut sections = vec!["all".to_string()];
    let mut output =
        root.join("validation/damped_newton_high_omega_spike/reports/spike_post_fix.json");
    let argv: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < argv.len() {
        match argv[i].as_str() {
            "--section" => {
                sections = argv[i + 1].split(',').map(str::to_string).collect();
                i += 2;
            }
            "--output" => {
                output = PathBuf::from(&argv[i + 1]);
                i += 2;
            }
            other => panic!("unknown argument {other}"),
        }
    }
    Args { sections, output }
}

fn wants(args: &Args, section: &str) -> bool {
    args.sections.iter().any(|s| s == "all" || s == section)
}

fn id(name: &str) -> SemanticId {
    SemanticId(name.into())
}

fn read_package(root: &Path, path: &str) -> ModelPackage {
    load_model_package(&fs::read(root.join(path)).unwrap_or_else(|e| panic!("{path}: {e}")))
        .unwrap_or_else(|e| panic!("{path}: {e}"))
        .package
}

fn read_population(root: &Path, path: &str) -> SegmentedPopulation {
    let document =
        load_event_document(&fs::read(root.join(path)).unwrap_or_else(|e| panic!("{path}: {e}")))
            .unwrap_or_else(|e| panic!("{path}: {e}"))
            .document;
    compile_event_document(&document).expect("compiles")
}

/// The failing #190 base point with its declared transform evaluated at `nu = 0` (exactly the
/// identity, but through the same expression as the census).
fn base_point_nu_zero(root: &Path) -> ModelPackage {
    let mut package = read_package(
        root,
        "validation/random_effect_transforms/heavy_tail_inner/fixtures/shash_kurtosis_only.htt_fitted.model.json",
    );
    package
        .scientific_model
        .parameters
        .iter_mut()
        .find(|p| p.id.0 == "ETA_CL_NU")
        .expect("ETA_CL_NU")
        .value = 0.0;
    package
}

/// The same point with the transform removed: `CL_i = CL * exp(ETA_CL)`.
fn base_point_identity(root: &Path) -> ModelPackage {
    let mut package = base_point_nu_zero(root);
    let model = &mut package.scientific_model;
    model.parameters.retain(|p| p.id.0 != "ETA_CL_NU");
    let clearance = model
        .individual_parameters
        .iter_mut()
        .find(|p| p.id.0 == "CL_i")
        .expect("CL_i");
    clearance.expression = Expression::Multiply {
        args: vec![
            Expression::Fixed { id: id("CL") },
            Expression::Exp {
                arg: Box::new(Expression::RandomEffect { id: id("ETA_CL") }),
            },
        ],
    };
    package
}

fn compile(package: &ModelPackage) -> ExecutableModelPlan {
    package.compile().expect("compiles")
}

fn policy(eta_optimizer: EtaOptimizerMode) -> RuntimePolicy {
    RuntimePolicy {
        capture_subject_failures: true,
        retry_captured_subjects: false,
        eta_optimizer,
        ..RuntimePolicy::default()
    }
}

fn optimizer_name(mode: EtaOptimizerMode) -> &'static str {
    match mode {
        EtaOptimizerMode::DampedNewton => "damped_newton",
        EtaOptimizerMode::FisherScoring => "fisher_scoring",
        EtaOptimizerMode::TrustRegion => "trust_region",
    }
}

const MODES: [EtaOptimizerMode; 3] = [
    EtaOptimizerMode::DampedNewton,
    EtaOptimizerMode::FisherScoring,
    EtaOptimizerMode::TrustRegion,
];

// ---------------------------------------------------------------------------------------------
// Replica of `damped_newton_eta_search` (full-dimension loop, exact Hessian), with optional
// variants. Mirrors crates/mantra-engine/src/lib.rs `damped_newton_eta_search`,
// `damped_newton_direction` and `backtracking_line_search`.
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Default)]
struct Variant {
    /// Form `rho` against `H + damping * I` (the model the step actually minimised) instead of `H`.
    rho_against_damped: bool,
    /// Shrink damping whenever `rho > 0.75`, not only when the step also used the radius.
    relax_on_good_rho: bool,
    /// Keep the Cholesky floor's damping local to the step instead of persisting it.
    local_floor: bool,
    /// Drop damping to zero at any iterate whose raw Hessian is positive definite.
    reset_damping_when_pd: bool,
}

struct TraceRow {
    iteration: usize,
    objective: f64,
    gradient_norm: f64,
    min_eigenvalue: f64,
    damping_before: f64,
    damping_after: f64,
    radius: f64,
    direction_norm: f64,
    capped: bool,
    alpha: Option<f64>,
    rho: Option<f64>,
}

struct Trace {
    rows: Vec<TraceRow>,
    exit: &'static str,
    iterations: usize,
    converged: bool,
    final_gradient_norm: Option<f64>,
    point: Vec<f64>,
}

fn norm(values: &[f64]) -> f64 {
    values.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// `(point, starting objective, accepted objective, accepted alpha)`.
type AcceptedStep = (Vec<f64>, f64, f64, f64);

fn line_search(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: mantra_model::GenericOdeSolverPolicy,
    point: &[f64],
    direction: &[f64],
    gradient: &[f64],
) -> Result<Option<AcceptedStep>, String> {
    let current = conditional_nll(plan, subject, point, solver).map_err(|e| e.to_string())?;
    let directional: f64 = gradient.iter().zip(direction).map(|(g, d)| g * d).sum();
    let mut alpha = 1.0;
    for _ in 0..20 {
        let candidate: Vec<f64> = point
            .iter()
            .zip(direction)
            .map(|(x, d)| x - alpha * d)
            .collect();
        if let Ok(value) = conditional_nll(plan, subject, &candidate, solver) {
            if value.is_finite() && value <= current - ARMIJO_C1 * alpha * directional {
                return Ok(Some((candidate, current, value, alpha)));
            }
        }
        alpha *= 0.5;
    }
    Ok(None)
}

fn replica(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    variant: Variant,
) -> Trace {
    let solver = policy.generic_ode_solver;
    let mut point = vec![0.0; plan.eta_dimension()];
    let mut damping = 0.0_f64;
    let mut radius = RADIUS_INITIAL;
    let mut rows = Vec::new();
    let mut exit = "iteration_cap";
    let mut converged = false;
    let mut iterations = 0;
    let mut last_gradient_norm = None;

    for iteration in 0..policy.eta_max_iterations {
        iterations = iteration + 1;
        let (objective, gradient, hessian) =
            match conditional_nll_gradient_hessian(plan, subject, &point, solver) {
                Ok(result) => result,
                Err(_) => {
                    exit = "evaluation_error";
                    break;
                }
            };
        let gradient_norm = norm(&gradient);
        last_gradient_norm = Some(gradient_norm);
        let min_eigenvalue = symmetric_eigenvalues(&hessian)
            .map(|values| values.into_iter().fold(f64::INFINITY, f64::min))
            .unwrap_or(f64::NAN);
        if gradient_norm <= policy.eta_tolerance {
            converged = true;
            exit = "converged";
            rows.push(TraceRow {
                iteration,
                objective,
                gradient_norm,
                min_eigenvalue,
                damping_before: damping,
                damping_after: damping,
                radius,
                direction_norm: 0.0,
                capped: false,
                alpha: None,
                rho: None,
            });
            break;
        }
        if damping > DAMPING_CEILING || radius <= RADIUS_MIN {
            exit = if damping > DAMPING_CEILING {
                "damping_ceiling"
            } else {
                "radius_floor"
            };
            break;
        }
        if variant.reset_damping_when_pd && damping > 0.0 && cholesky(&hessian).is_ok() {
            damping = 0.0;
        }
        let damping_before = damping;
        let mut applied = damping;
        let lower = match cholesky_with_damping_floor(&hessian, &mut applied) {
            Ok(lower) => lower,
            Err(_) => {
                exit = "cholesky_failed";
                break;
            }
        };
        if !variant.local_floor {
            damping = applied;
        }
        let mut direction = match solve_cholesky(&lower, &gradient) {
            Ok(direction) => direction,
            Err(_) => {
                exit = "cholesky_failed";
                break;
            }
        };
        let direction_norm = norm(&direction);
        let capped = direction_norm > radius;
        if capped && direction_norm > 0.0 {
            let scale = radius / direction_norm;
            for component in &mut direction {
                *component *= scale;
            }
        }
        let mut row = TraceRow {
            iteration,
            objective,
            gradient_norm,
            min_eigenvalue,
            damping_before,
            damping_after: damping,
            radius,
            direction_norm,
            capped,
            alpha: None,
            rho: None,
        };
        match line_search(plan, subject, solver, &point, &direction, &gradient) {
            Ok(Some((candidate, starting, accepted, alpha))) => {
                let step: Vec<f64> = candidate.iter().zip(&point).map(|(n, o)| n - o).collect();
                let step_norm = norm(&step);
                let dim = step.len();
                let mut h_step = vec![0.0; dim];
                for i in 0..dim {
                    for j in 0..dim {
                        h_step[i] += hessian[i][j] * step[j];
                    }
                    if variant.rho_against_damped {
                        h_step[i] += applied * step[i];
                    }
                }
                let g_dot_step: f64 = gradient.iter().zip(&step).map(|(g, s)| g * s).sum();
                let step_h_step: f64 = step.iter().zip(&h_step).map(|(s, hs)| s * hs).sum();
                let predicted = -g_dot_step - 0.5 * step_h_step;
                let rho = if predicted.abs() > 1e-14 {
                    (starting - accepted) / predicted
                } else if accepted < starting {
                    1.0
                } else {
                    0.0
                };
                row.alpha = Some(alpha);
                row.rho = Some(rho);
                if rho < 0.25 {
                    radius = (radius * 0.25).max(RADIUS_MIN);
                    damping *= 10.0;
                } else if rho > 0.75 {
                    let used_radius = capped || step_norm >= 0.8 * radius;
                    if used_radius {
                        radius = (radius * 2.0).min(RADIUS_MAX);
                    }
                    if used_radius || variant.relax_on_good_rho {
                        damping *= 0.1;
                    }
                }
                point = candidate;
            }
            Ok(None) => {
                radius = (radius * 0.25).max(RADIUS_MIN);
                damping *= 10.0;
            }
            Err(_) => {
                exit = "line_search_error";
                row.damping_after = damping;
                rows.push(row);
                break;
            }
        }
        row.damping_after = damping;
        rows.push(row);
    }
    Trace {
        rows,
        exit,
        iterations,
        converged,
        final_gradient_norm: last_gradient_norm,
        point,
    }
}

fn median(mut values: Vec<f64>) -> Option<f64> {
    values.retain(|v| v.is_finite());
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Some(values[values.len() / 2])
}

fn fraction<T>(items: &[T], predicate: impl Fn(&T) -> bool) -> f64 {
    if items.is_empty() {
        return 0.0;
    }
    items.iter().filter(|item| predicate(item)).count() as f64 / items.len() as f64
}

fn trace_row_json(row: &TraceRow) -> Value {
    json!({
        "k": row.iteration,
        "objective": row.objective,
        "gradient_norm": row.gradient_norm,
        "min_hessian_eigenvalue": row.min_eigenvalue,
        "damping_before": row.damping_before,
        "damping_after": row.damping_after,
        "radius": row.radius,
        "newton_direction_norm": row.direction_norm,
        "capped": row.capped,
        "alpha": row.alpha,
        "rho": row.rho,
    })
}

fn trace_summary(trace: &Trace) -> Value {
    let stepped: Vec<&TraceRow> = trace
        .rows
        .iter()
        .filter(|r| r.direction_norm > 0.0)
        .collect();
    json!({
        "exit": trace.exit,
        "iterations": trace.iterations,
        "converged": trace.converged,
        "final_gradient_norm": trace.final_gradient_norm,
        "fraction_indefinite_hessian": fraction(&trace.rows, |r| r.min_eigenvalue < 0.0),
        "first_hessian_indefinite": trace.rows.first().map(|r| r.min_eigenvalue < 0.0),
        "any_hessian_indefinite": trace.rows.iter().any(|r| r.min_eigenvalue < 0.0),
        "median_radius": median(trace.rows.iter().map(|r| r.radius).collect()),
        "fraction_rho_below_quarter": fraction(&stepped, |r| r.rho.is_none_or(|rho| rho < 0.25)),
        "fraction_rho_above_three_quarters": fraction(&stepped, |r| r.rho.is_some_and(|rho| rho > 0.75)),
        "fraction_alpha_below_one": fraction(&stepped, |r| r.alpha.is_none_or(|a| a < 1.0)),
        "fraction_damping_zero": fraction(&stepped, |r| r.damping_after == 0.0),
    })
}

fn aggregate_traces(traces: &[(&Trace, bool)]) -> Value {
    // `bool` = subject failed under production.
    let failing: Vec<&Trace> = traces.iter().filter(|(_, f)| *f).map(|(t, _)| *t).collect();
    let passing: Vec<&Trace> = traces
        .iter()
        .filter(|(_, f)| !*f)
        .map(|(t, _)| *t)
        .collect();
    let mut exits: BTreeMap<&str, usize> = BTreeMap::new();
    for trace in &failing {
        *exits.entry(trace.exit).or_default() += 1;
    }
    let group = |group: &[&Trace]| -> Value {
        let summaries: Vec<Value> = group.iter().map(|t| trace_summary(t)).collect();
        let mean = |key: &str| -> Option<f64> {
            let values: Vec<f64> = summaries.iter().filter_map(|s| s[key].as_f64()).collect();
            (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
        };
        json!({
            "subjects": group.len(),
            "share_with_any_indefinite_hessian": fraction(group, |t| t.rows.iter().any(|r| r.min_eigenvalue < 0.0)),
            "share_with_indefinite_hessian_at_eta_zero": fraction(group, |t| t.rows.first().is_some_and(|r| r.min_eigenvalue < 0.0)),
            "mean_fraction_indefinite_iterates": mean("fraction_indefinite_hessian"),
            "median_of_median_radius": median(summaries.iter().filter_map(|s| s["median_radius"].as_f64()).collect()),
            "mean_fraction_rho_below_quarter": mean("fraction_rho_below_quarter"),
            "mean_fraction_alpha_below_one": mean("fraction_alpha_below_one"),
            "mean_fraction_damping_zero": mean("fraction_damping_zero"),
            "median_final_gradient_norm": median(group.iter().filter_map(|t| t.final_gradient_norm).collect()),
        })
    };
    json!({
        "failing_exit_reasons": exits,
        "failing": group(&failing),
        "passing": group(&passing),
    })
}

// ---------------------------------------------------------------------------------------------
// Sections
// ---------------------------------------------------------------------------------------------

/// `(converged, iterations, eta, gradient norm)` for one subject under one production optimizer.
type ProductionOutcome = (bool, usize, Option<Vec<f64>>, Option<f64>);

/// Production outcome for one subject under `mode`.
fn production_outcome(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    mode: EtaOptimizerMode,
) -> ProductionOutcome {
    match evaluate_subject_detailed(plan, subject, &policy(mode)) {
        Ok(evaluation) => (
            evaluation.converged,
            evaluation.iterations,
            Some(evaluation.eta),
            Some(evaluation.gradient_norm),
        ),
        Err(failure) => (
            false,
            failure.partial_state.as_ref().map_or(0, |s| s.iteration),
            None,
            failure.partial_state.as_ref().and_then(|s| s.gradient_norm),
        ),
    }
}

fn trace_section(
    label: &str,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Value {
    let dn = policy(EtaOptimizerMode::DampedNewton);
    let production: Vec<ProductionOutcome> =
        mantra_exec::map(mantra_exec::Axis::Subject, &population.subjects, |s| {
            production_outcome(plan, s, EtaOptimizerMode::DampedNewton)
        });
    let traces: Vec<Trace> =
        mantra_exec::map(mantra_exec::Axis::Subject, &population.subjects, |s| {
            replica(plan, s, &dn, Variant::default())
        });
    let fixed_variant = Variant {
        relax_on_good_rho: true,
        ..Variant::default()
    };
    let fixed_replica_mismatches = mantra_exec::map_indexed(
        mantra_exec::Axis::Subject,
        population.subjects.len().min(production.len()),
        |index| {
            let (converged, iterations, _, _) = &production[index];
            let trace = replica(plan, &population.subjects[index], &dn, fixed_variant);
            *converged != trace.converged || (*converged && *iterations != trace.iterations)
        },
    )
    .into_iter()
    .filter(|mismatch| *mismatch)
    .count();
    let mismatches: Vec<Value> = production
        .iter()
        .zip(&traces)
        .enumerate()
        .filter(|(_, ((converged, iterations, _, _), trace))| {
            *converged != trace.converged || (*converged && *iterations != trace.iterations)
        })
        .map(|(index, ((converged, iterations, _, gradient), trace))| {
            json!({
                "subject_index": index,
                "production": {"converged": converged, "iterations": iterations, "gradient_norm": gradient},
                "replica": {"converged": trace.converged, "iterations": trace.iterations, "gradient_norm": trace.final_gradient_norm, "exit": trace.exit},
            })
        })
        .collect();
    let failed: Vec<bool> = production.iter().map(|(c, ..)| !*c).collect();
    let paired: Vec<(&Trace, bool)> = traces.iter().zip(failed.iter().copied()).collect();
    let failing_indices: Vec<usize> = failed
        .iter()
        .enumerate()
        .filter(|(_, f)| **f)
        .map(|(i, _)| i)
        .collect();
    let passing_indices: Vec<usize> = failed
        .iter()
        .enumerate()
        .filter(|(_, f)| !**f)
        .map(|(i, _)| i)
        .collect();
    let detailed: Vec<Value> = failing_indices
        .iter()
        .take(FULL_TRACE_SUBJECTS)
        .map(|&i| (i, "failing"))
        .chain(passing_indices.iter().take(2).map(|&i| (i, "passing")))
        .map(|(i, kind)| {
            let trace = &traces[i];
            let stride = (trace.rows.len() / 40).max(1);
            json!({
                "subject_index": i,
                "subject": population.subjects[i].subject,
                "kind": kind,
                "summary": trace_summary(trace),
                "rows_every_kth": stride,
                "rows": trace.rows.iter().step_by(stride).map(trace_row_json).collect::<Vec<_>>(),
            })
        })
        .collect();
    eprintln!(
        "[trace] {label}: production failed={} pre-fix replica mismatches={} fixed replica mismatches={}",
        failing_indices.len(),
        mismatches.len(),
        fixed_replica_mismatches
    );
    json!({
        "subjects": population.subjects.len(),
        "production_failed": failing_indices.len(),
        "replica_production_mismatches": mismatches.len(),
        "fixed_replica_production_mismatches": fixed_replica_mismatches,
        "mismatch_examples": mismatches.iter().take(8).collect::<Vec<_>>(),
        "aggregate": aggregate_traces(&paired),
        "detailed": detailed,
    })
}

fn warm_section(
    label: &str,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Value {
    let rows: Vec<Value> = mantra_exec::map(
        mantra_exec::Axis::Subject,
        &population.subjects,
        |subject| {
            let (dn_converged, dn_iterations, _, _) =
                production_outcome(plan, subject, EtaOptimizerMode::DampedNewton);
            if dn_converged {
                return None;
            }
            let fisher =
                evaluate_subject_detailed(plan, subject, &policy(EtaOptimizerMode::FisherScoring))
                    .ok()?;
            let warm = evaluate_subject_detailed_seeded(
                plan,
                subject,
                &policy(EtaOptimizerMode::DampedNewton),
                Some(&fisher.eta),
            );
            let (converged, iterations) = match &warm {
                Ok(e) => (e.converged, e.iterations),
                Err(f) => (false, f.partial_state.as_ref().map_or(0, |s| s.iteration)),
            };
            Some(json!({
                "cold_iterations": dn_iterations,
                "fisher_mode_converged": fisher.converged,
                "warm_converged": converged,
                "warm_iterations": iterations,
            }))
        },
    )
    .into_iter()
    .flatten()
    .collect();
    let converged_fast = rows
        .iter()
        .filter(|r| r["warm_converged"] == true && r["warm_iterations"].as_u64().unwrap_or(99) <= 3)
        .count();
    let converged = rows.iter().filter(|r| r["warm_converged"] == true).count();
    eprintln!(
        "[warm] {label}: cold-failing={} warm converged={} within<=3 iterations={}",
        rows.len(),
        converged,
        converged_fast
    );
    json!({
        "cold_failing_subjects": rows.len(),
        "warm_converged": converged,
        "warm_converged_within_3_iterations": converged_fast,
    })
}

fn summarize(evaluation: &PopulationEvaluation, seconds: f64) -> Value {
    let unconverged = evaluation.subjects.iter().filter(|s| !s.converged).count();
    let iterations: Vec<f64> = evaluation
        .subjects
        .iter()
        .map(|s| s.iterations as f64)
        .collect();
    let mut failure_messages: BTreeMap<String, usize> = BTreeMap::new();
    for failure in &evaluation.failures {
        let key: String = failure.message.chars().take(110).collect();
        *failure_messages.entry(key).or_default() += 1;
    }
    json!({
        "subjects": evaluation.total_subjects,
        "failed": evaluation.failed_subjects,
        "failure_messages": failure_messages,
        "unconverged": unconverged,
        "objective": evaluation.objective,
        "objective_bits": evaluation.objective.map(|v| format!("{:016x}", v.to_bits())),
        "mean_iterations_evaluated": (!iterations.is_empty()).then(|| iterations.iter().sum::<f64>() / iterations.len() as f64),
        "max_iterations_evaluated": iterations.iter().cloned().fold(0.0, f64::max),
        "seconds": seconds,
    })
}

fn census_point(
    label: &str,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Value {
    let mut out = json!({});
    let mut damped_newton: Option<PopulationEvaluation> = None;
    for mode in MODES {
        let started = Instant::now();
        let entry = match evaluate_population(plan, population, &policy(mode)) {
            Ok(evaluation) => {
                let seconds = started.elapsed().as_secs_f64();
                let mut summary = summarize(&evaluation, seconds);
                if mode == EtaOptimizerMode::DampedNewton {
                    damped_newton = Some(evaluation);
                } else if let Some(reference) = &damped_newton {
                    let mut max_diff = 0.0_f64;
                    let mut bitwise = true;
                    let mut compared = 0;
                    for subject in &evaluation.subjects {
                        if !subject.converged {
                            continue;
                        }
                        if let Some(other) = reference
                            .subjects
                            .iter()
                            .find(|s| s.subject == subject.subject && s.converged)
                        {
                            compared += 1;
                            for (a, b) in subject.eta.iter().zip(&other.eta) {
                                max_diff = max_diff.max((a - b).abs());
                                bitwise &= a.to_bits() == b.to_bits();
                            }
                        }
                    }
                    summary["vs_damped_newton"] = json!({
                        "subjects_converged_in_both": compared,
                        "max_abs_eta_difference": max_diff,
                        "etas_bitwise_identical": bitwise,
                    });
                }
                summary
            }
            Err(e) => json!({"error": e.to_string()}),
        };
        eprintln!(
            "[census] {label} {}: failed={} unconverged={} mean_iter={} s={}",
            optimizer_name(mode),
            entry["failed"],
            entry["unconverged"],
            entry["mean_iterations_evaluated"],
            entry["seconds"]
        );
        out[optimizer_name(mode)] = entry;
    }
    out
}

fn fixture_points(root: &Path) -> Vec<(String, ModelPackage, SegmentedPopulation)> {
    let mut points = Vec::new();
    let scaling = "validation/optimizer_scaling/fixtures";
    let mut stems: Vec<String> = fs::read_dir(root.join(scaling))
        .expect("optimizer_scaling fixtures")
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .filter_map(|n| n.strip_suffix(".events.json").map(str::to_string))
        .collect();
    stems.sort();
    for stem in stems {
        let population = read_population(root, &format!("{scaling}/{stem}.events.json"));
        for point in ["initial", "truth"] {
            points.push((
                format!("optimizer_scaling/{stem}/{point}"),
                read_package(root, &format!("{scaling}/{stem}_{point}.model.json")),
                population.clone(),
            ));
        }
    }
    let basic = "validation/basic/fixtures";
    let population = read_population(root, &format!("{basic}/simple_population.events.json"));
    for point in ["initial", "truth"] {
        points.push((
            format!("basic/simple/{point}"),
            read_package(root, &format!("{basic}/simple_{point}.model.json")),
            population.clone(),
        ));
    }
    let iov = "validation/iov_lumped_eta/fixtures";
    let population = read_population(root, &format!("{iov}/population.events.json"));
    for model in ["initial_iov_lumped", "initial_occasion", "truth"] {
        points.push((
            format!("iov_lumped_eta/{model}"),
            read_package(root, &format!("{iov}/{model}.model.json")),
            population.clone(),
        ));
    }
    for (events, model) in [
        (
            "one_compartment_oral_iov_lumped",
            "one_compartment_oral_iov_lumped",
        ),
        ("one_compartment_oral_iov", "one_compartment_oral_iov_same"),
        ("one_compartment_oral", "one_compartment_oral"),
    ] {
        points.push((
            format!("fixtures/{model}"),
            read_package(root, &format!("fixtures/{model}.model.json")),
            read_population(root, &format!("fixtures/{events}.events.json")),
        ));
    }
    points
}

fn diagonal_omega(plan: &ExecutableModelPlan, omega_cl: f64) -> Vec<Vec<f64>> {
    let mut omega = plan.omega.clone();
    let cl = plan
        .eta_ids
        .iter()
        .position(|e| e.0 == "ETA_CL")
        .expect("ETA_CL");
    for (j, row) in omega.iter_mut().enumerate() {
        if j != cl {
            row[cl] = 0.0;
        }
    }
    for (j, value) in omega[cl].iter_mut().enumerate() {
        if j != cl {
            *value = 0.0;
        }
    }
    omega[cl][cl] = omega_cl;
    omega
}

fn sweep_section(root: &Path) -> Value {
    let inner = "validation/damped_newton_high_omega_spike/fixtures";
    let sweep_model = compile(&read_package(root, &format!("{inner}/sweep.model.json")));
    let shash_population = read_population(
        root,
        "validation/random_effect_transforms/fixtures/shash_kurtosis_only.events.json",
    );
    let shash_identity = compile(&base_point_identity(root));
    let datasets: Vec<(&str, &ExecutableModelPlan, SegmentedPopulation)> = vec![
        (
            "sweep_data_omega_0p09",
            &sweep_model,
            read_population(root, &format!("{inner}/sweep_data_omega_0p09.events.json")),
        ),
        (
            "sweep_data_omega_3p26",
            &sweep_model,
            read_population(root, &format!("{inner}/sweep_data_omega_3p26.events.json")),
        ),
        (
            "shash_kurtosis_only_identity",
            &shash_identity,
            shash_population,
        ),
    ];
    let mut out = json!({});
    for (name, base, population) in &datasets {
        for omega in OMEGA_GRID {
            let plan = base
                .with_omega(&diagonal_omega(base, omega))
                .expect("omega rescales");
            let label = format!("{name}/omega_cl={omega}");
            out[*name][format!("omega_cl={omega}")] = census_point(&label, &plan, population);
        }
    }
    out
}

const VARIANTS: [(&str, Variant); 6] = [
    (
        "production_replica",
        Variant {
            rho_against_damped: false,
            relax_on_good_rho: false,
            local_floor: false,
            reset_damping_when_pd: false,
        },
    ),
    (
        "rho_against_damped",
        Variant {
            rho_against_damped: true,
            relax_on_good_rho: false,
            local_floor: false,
            reset_damping_when_pd: false,
        },
    ),
    (
        "relax_on_good_rho",
        Variant {
            rho_against_damped: false,
            relax_on_good_rho: true,
            local_floor: false,
            reset_damping_when_pd: false,
        },
    ),
    (
        "local_floor",
        Variant {
            rho_against_damped: false,
            relax_on_good_rho: false,
            local_floor: true,
            reset_damping_when_pd: false,
        },
    ),
    (
        "reset_damping_when_pd",
        Variant {
            rho_against_damped: false,
            relax_on_good_rho: false,
            local_floor: false,
            reset_damping_when_pd: true,
        },
    ),
    (
        "local_floor_and_relax",
        Variant {
            rho_against_damped: false,
            relax_on_good_rho: true,
            local_floor: true,
            reset_damping_when_pd: false,
        },
    ),
];

fn variant_point(
    label: &str,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Value {
    let dn = policy(EtaOptimizerMode::DampedNewton);
    let production: Vec<ProductionOutcome> =
        mantra_exec::map(mantra_exec::Axis::Subject, &population.subjects, |s| {
            production_outcome(plan, s, EtaOptimizerMode::DampedNewton)
        });
    let mut out = json!({});
    for (name, variant) in VARIANTS {
        let traces: Vec<Trace> =
            mantra_exec::map(mantra_exec::Axis::Subject, &population.subjects, |s| {
                replica(plan, s, &dn, variant)
            });
        let failed = traces.iter().filter(|t| !t.converged).count();
        let mut exits: BTreeMap<&str, usize> = BTreeMap::new();
        for trace in traces.iter().filter(|t| !t.converged) {
            *exits.entry(trace.exit).or_default() += 1;
        }
        // Invariance against production on the subjects production itself converged.
        let mut compared = 0;
        let mut bitwise = 0;
        let mut same_iterations = 0;
        let mut max_diff = 0.0_f64;
        let mut newly_failed = 0;
        for (trace, (converged, iterations, eta, _)) in traces.iter().zip(&production) {
            if !*converged {
                continue;
            }
            compared += 1;
            if !trace.converged {
                newly_failed += 1;
                continue;
            }
            if trace.iterations == *iterations {
                same_iterations += 1;
            }
            if let Some(eta) = eta {
                let identical = trace
                    .point
                    .iter()
                    .zip(eta)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                bitwise += usize::from(identical);
                for (a, b) in trace.point.iter().zip(eta) {
                    max_diff = max_diff.max((a - b).abs());
                }
            }
        }
        let total_iterations: usize = traces.iter().map(|t| t.iterations).sum();
        eprintln!("[variants] {label} {name}: failed={failed} total_iterations={total_iterations} bitwise={bitwise}/{compared}");
        out[name] = json!({
            "failed": failed,
            "exit_reasons_of_failures": exits,
            "total_iterations": total_iterations,
            "mean_iterations": total_iterations as f64 / traces.len() as f64,
            "production_converged_subjects": compared,
            "of_those_newly_failed": newly_failed,
            "of_those_same_iteration_count": same_iterations,
            "of_those_bitwise_identical_eta": bitwise,
            "of_those_max_abs_eta_difference": max_diff,
        });
    }
    out
}

fn variants_section(root: &Path) -> Value {
    let inner = "validation/damped_newton_high_omega_spike/fixtures";
    let sweep_model = compile(&read_package(root, &format!("{inner}/sweep.model.json")));
    let mut out = json!({});
    let shash = read_population(
        root,
        "validation/random_effect_transforms/fixtures/shash_kurtosis_only.events.json",
    );
    out["shash_kurtosis_only_identity"] = variant_point(
        "shash_kurtosis_only_identity",
        &compile(&base_point_identity(root)),
        &shash,
    );
    for name in ["sweep_data_omega_0p09", "sweep_data_omega_3p26"] {
        let population = read_population(root, &format!("{inner}/{name}.events.json"));
        out[name] = variant_point(name, &sweep_model, &population);
    }
    for (label, package, population) in fixture_points(root) {
        if label.contains("iov_lumped") || label.contains("occasion") {
            continue;
        }
        if let Ok(plan) = package.compile() {
            out[label.clone()] = variant_point(&label, &plan, &population);
        }
    }
    out
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let args = parse_args(&root);
    let shash_events = read_population(
        &root,
        "validation/random_effect_transforms/fixtures/shash_kurtosis_only.events.json",
    );
    let mut report = json!({"issue": 190});
    if wants(&args, "trace") {
        let mut section = json!({});
        for (label, package) in [
            ("shash_kurtosis_only_nu0", base_point_nu_zero(&root)),
            ("shash_kurtosis_only_identity", base_point_identity(&root)),
        ] {
            section[label] = trace_section(label, &compile(&package), &shash_events);
        }
        report["trace"] = section;
    }
    if wants(&args, "warm") {
        let mut section = json!({});
        for (label, package) in [
            ("shash_kurtosis_only_nu0", base_point_nu_zero(&root)),
            ("shash_kurtosis_only_identity", base_point_identity(&root)),
        ] {
            section[label] = warm_section(label, &compile(&package), &shash_events);
        }
        report["warm_start"] = section;
    }
    if wants(&args, "census") {
        let mut section = json!({});
        for (label, package) in [
            ("shash_kurtosis_only_nu0", base_point_nu_zero(&root)),
            ("shash_kurtosis_only_identity", base_point_identity(&root)),
        ] {
            section[label] = census_point(label, &compile(&package), &shash_events);
        }
        for (label, package, population) in fixture_points(&root) {
            let entry = match package.compile() {
                Ok(plan) => census_point(&label, &plan, &population),
                Err(e) => json!({"compile_error": e.to_string()}),
            };
            section[label] = entry;
        }
        report["census"] = section;
    }
    if wants(&args, "sweep") {
        report["omega_sweep"] = sweep_section(&root);
    }
    if wants(&args, "variants") {
        report["variants"] = variants_section(&root);
    }
    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent).expect("report dir");
    }
    fs::write(
        &args.output,
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .expect("write report");
    eprintln!("wrote {}", args.output.display());
}
