//! Issue #203: two research questions deferred from #82's close-out.
//!
//! RQ1 ("concavity"): is the hidden-Markov chain's conditional log-posterior structurally
//! non-log-concave, or is the default `DampedNewton` eta search just mistuned for this curvature
//! shape (the way it was for high-Ω `random_effect_transforms` models, issue #190)? Does
//! `TrustRegion` — which handles indefinite curvature natively via the Steihaug-Toint
//! negative-curvature boundary rule instead of `DampedNewton`'s Cholesky-damped surrogate — do
//! measurably better?
//!
//! RQ2 ("scaling"): does the occasion-IOV chain's own transition/initial-state logit recovery
//! (`validation/hidden_markov_likelihoods/README.md` "Generality") improve with more data (more
//! subjects, more occasions/subject), or is the short-design instability a fundamental
//! identifiability limit?
//!
//! Pre-registered predictions and the write-up live in
//! `validation/hidden_markov_eta_search_spike/README.md`. On-demand only, not part of
//! `just validation`. Production code is read-only here: RQ1's per-iteration trace is a local
//! re-implementation of `damped_newton_eta_search`/`trust_region_eta_search`
//! (`crates/mantra-engine/src/lib.rs`), checked against `evaluate_subject_detailed` before any
//! conclusion rests on it — mirroring `crates/mantra-fit/examples/damped_newton_high_omega_spike.rs`'s
//! method exactly, applied to hidden-Markov scenarios instead of `random_effect_transforms` models.
//!
//! Sections (`--section`, default `all`):
//! - `concavity`: per-subject `DampedNewton`/`TrustRegion` replica traces and eigenvalue spectra
//!   across `two_state`, `three_state_mixed`, `seizure_chain`, and a state-separation ambiguity
//!   sweep of `two_state`.
//! - `trust_region_radius`: Gate 1 follow-up — `TrustRegion`'s certificate rate on `seizure_chain`
//!   as a function of its fixed initial trust radius, testing whether that radius (not curvature
//!   indefiniteness) is mismatched to the `generic_ode` curvature scale.
//! - `scaling`: occasion-chain `PI`/`T_CB`/`T_BC` recovery across a subjects x occasions/subject
//!   grid.
//! - `scaling_max_iterations_followup`: Gate 2 follow-up — reruns the worst and best scaling grid
//!   points at a much higher `OccasionFitConfig.max_iterations`, to separate "needs more data"
//!   from "needs more outer iterations".

#[path = "../../mantra-engine/tests/support/hidden_markov_scenarios.rs"]
mod support;

use std::path::PathBuf;
use std::time::Instant;
use std::{env, fs};

use mantra_data::{EventKind, SubjectEvents};
use mantra_engine::simulate::{
    simulate_subject_occasion_aware_stochastic, simulate_subject_stochastic, SimulationConfig,
};
use mantra_engine::{
    conditional_nll, conditional_nll_gradient_hessian, evaluate_subject_detailed, solve_cholesky,
};
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion, OccasionFitConfig, OccasionInnerTreatment,
};
use mantra_information::construct_replicate_population;
use mantra_manifolds::symmetric_eigenvalues;
use mantra_model::{
    cholesky_with_damping_floor, EtaOptimizerMode, ExecutableModelPlan, GenericOdeSolverPolicy,
    RuntimePolicy,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};
use support::{
    observed, occasion, plan_from, scenarios, seizure_chain, seizure_subject, subject, Scenario,
};

// -------------------------------------------------------------------------------------------
// Args
// -------------------------------------------------------------------------------------------

struct Args {
    sections: Vec<String>,
    output: PathBuf,
}

fn parse_args(root: &std::path::Path) -> Args {
    let mut sections = vec!["all".to_string()];
    let mut output = root.join("validation/hidden_markov_eta_search_spike/reports/evidence.json");
    let argv: Vec<String> = env::args().collect();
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

// -------------------------------------------------------------------------------------------
// Local scenario helpers (duplicated from the private helpers in `hidden_markov_scenarios.rs`
// rather than widening their visibility, since they exist only to build the one variant this
// spike needs: `two_state` with a swept state-separation `DELTA`).
// -------------------------------------------------------------------------------------------

fn real(id: &str, value: f64) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": "real", "role": "residual"})
}

fn residual(id: &str) -> Value {
    json!({"residual": {"id": id}})
}

fn constant(value: f64) -> Value {
    json!({"constant": {"value": value}})
}

fn poisson_emission(shift: Value) -> Value {
    json!({"kind": "distribution", "family": "poisson",
        "parameters": {"lambda": {"shifted": {"link": "log", "shift": shift}}}})
}

const PI_ACTIVE: f64 = -0.5;
const T_QA: f64 = -1.5;
const T_AQ: f64 = -0.8;

/// `support::two_state()`, but with the `quiet`/`active` emission-rate separation (`DELTA`) as a
/// parameter instead of the fixed constant `1.0` — the lever P4 sweeps to probe whether curvature
/// instability tracks how easily the two states are told apart from data alone.
fn two_state_with_delta(delta: f64) -> Scenario {
    let likelihood = json!({
        "kind": "hidden_markov_likelihood",
        "states": [
            {"id": "quiet", "emission": poisson_emission(constant(0.0))},
            {"id": "active", "emission": poisson_emission(residual("DELTA"))}],
        "initial": [{"state": "quiet"}, {"state": "active", "logit": residual("PI_ACTIVE")}],
        "transitions": [
            {"from": "quiet", "to": [{"state": "quiet"}, {"state": "active", "logit": residual("T_QA")}]},
            {"from": "active", "to": [{"state": "quiet", "logit": residual("T_AQ")}, {"state": "active"}]}]});
    Scenario {
        name: "two_state_delta",
        plan: plan_from(
            vec![
                real("DELTA", delta),
                real("PI_ACTIVE", PI_ACTIVE),
                real("T_QA", T_QA),
                real("T_AQ", T_AQ),
            ],
            likelihood,
        ),
        oracle: support::Oracle {
            gap_log1p: vec![],
            times: vec![],
            initial_logits: vec![0.0, PI_ACTIVE],
            transition_logits: vec![vec![0.0, T_QA], vec![T_AQ, 0.0]],
            emissions: vec![
                support::Emission::Poisson { shift: 0.0 },
                support::Emission::Poisson { shift: delta },
            ],
        },
    }
}

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn sim_config(seed: u64) -> SimulationConfig {
    SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed,
        replicates: 1,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: None,
        capture_failures: false,
        generic_ode_solver: solver(),
    }
}

fn with_counts(template: &SubjectEvents, counts: &[f64]) -> SubjectEvents {
    let mut next = counts.iter();
    let mut subject = template.clone();
    for event in &mut subject.events {
        if let EventKind::Observation { value } = &mut event.event {
            *value = *next.next().unwrap();
        }
    }
    subject
}

/// One simulated subject, replicate `replicate`, from `template` under `plan`'s truth.
fn simulated_subject(
    plan: &ExecutableModelPlan,
    template: &SubjectEvents,
    replicate: u64,
) -> SubjectEvents {
    let config = sim_config(20_260_922);
    let records = simulate_subject_stochastic(plan, template, replicate as usize, &config).unwrap();
    let counts: Vec<f64> = records
        .iter()
        .filter_map(|r| r.simulated_observation)
        .collect();
    with_counts(template, &counts)
}

// -------------------------------------------------------------------------------------------
// RQ1: replicas of `damped_newton_eta_search` and `trust_region_eta_search`, instrumented with
// `symmetric_eigenvalues` at every iterate. Mirrors
// `crates/mantra-fit/examples/damped_newton_high_omega_spike.rs`'s `replica` (for `DampedNewton`)
// and adds a matching one for `TrustRegion` built from `trust_region_eta_search`'s doc comment and
// source (`crates/mantra-engine/src/lib.rs`).
// -------------------------------------------------------------------------------------------

const ARMIJO_C1: f64 = 1e-4;
const DAMPING_CEILING: f64 = 1e12;
const RADIUS_INITIAL: f64 = 1.0;
const RADIUS_MIN: f64 = 1e-12;
const RADIUS_MAX: f64 = 100.0;
const DELTA_MIN: f64 = 1e-12;
const DELTA_MAX: f64 = 100.0;

struct TraceRow {
    min_eigenvalue: f64,
    rho: Option<f64>,
    /// The step-length bound in force *before* this iteration's step: `DampedNewton`'s persistent
    /// trust radius, or `TrustRegion`'s own `delta`. Same role, same bookkeeping (shrink/grow
    /// rule), different optimizer — comparable directly.
    radius: f64,
    /// `DampedNewton`'s persistent Levenberg-Marquardt damping before this iteration's step;
    /// `None` for `TrustRegion`, which has no analogous quantity.
    damping: Option<f64>,
}

struct Trace {
    rows: Vec<TraceRow>,
    exit: &'static str,
    iterations: usize,
    converged: bool,
    final_gradient_norm: Option<f64>,
}

fn norm(values: &[f64]) -> f64 {
    values.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn min_eigenvalue(hessian: &[Vec<f64>]) -> f64 {
    symmetric_eigenvalues(hessian)
        .map(|values| values.into_iter().fold(f64::INFINITY, f64::min))
        .unwrap_or(f64::NAN)
}

/// `(point, starting objective, accepted objective, accepted alpha)`.
type AcceptedStep = (Vec<f64>, f64, f64, f64);

fn line_search(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: GenericOdeSolverPolicy,
    point: &[f64],
    direction: &[f64],
    gradient: &[f64],
) -> Option<AcceptedStep> {
    let current = conditional_nll(plan, subject, point, solver).ok()?;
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
                return Some((candidate, current, value, alpha));
            }
        }
        alpha *= 0.5;
    }
    None
}

/// Local replica of `damped_newton_eta_search`, current (post-#190) production behavior: damping
/// relaxes on every `rho > 0.75` step, not only when the step also used the radius.
fn dn_replica(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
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
        let (_, gradient, hessian) =
            match conditional_nll_gradient_hessian(plan, subject, &point, solver) {
                Ok(result) => result,
                Err(_) => {
                    exit = "evaluation_error";
                    break;
                }
            };
        let gradient_norm = norm(&gradient);
        last_gradient_norm = Some(gradient_norm);
        let eig = min_eigenvalue(&hessian);
        if gradient_norm <= policy.eta_tolerance {
            converged = true;
            exit = "converged";
            rows.push(TraceRow {
                min_eigenvalue: eig,
                rho: None,
                radius,
                damping: Some(damping),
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
        let radius_before_step = radius;
        let damping_before_step = damping;
        let mut applied = damping;
        let lower = match cholesky_with_damping_floor(&hessian, &mut applied) {
            Ok(lower) => lower,
            Err(_) => {
                exit = "cholesky_failed";
                break;
            }
        };
        damping = applied;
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
        let mut row_rho = None;
        match line_search(plan, subject, solver, &point, &direction, &gradient) {
            Some((candidate, starting, accepted, _alpha)) => {
                let step: Vec<f64> = candidate.iter().zip(&point).map(|(n, o)| n - o).collect();
                let step_norm = norm(&step);
                let dim = step.len();
                let mut h_step = vec![0.0; dim];
                for i in 0..dim {
                    for j in 0..dim {
                        h_step[i] += hessian[i][j] * step[j];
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
                row_rho = Some(rho);
                if rho < 0.25 {
                    radius = (radius * 0.25).max(RADIUS_MIN);
                    damping *= 10.0;
                } else if rho > 0.75 {
                    if capped || step_norm >= 0.8 * radius {
                        radius = (radius * 2.0).min(RADIUS_MAX);
                    }
                    damping *= 0.1;
                }
                point = candidate;
            }
            None => {
                radius = (radius * 0.25).max(RADIUS_MIN);
                damping *= 10.0;
            }
        }
        rows.push(TraceRow {
            min_eigenvalue: eig,
            rho: row_rho,
            radius: radius_before_step,
            damping: Some(damping_before_step),
        });
    }
    Trace {
        rows,
        exit,
        iterations,
        converged,
        final_gradient_norm: last_gradient_norm,
    }
}

fn eta_boundary_intersection(step: &[f64], p: &[f64], delta: f64) -> f64 {
    let p_dot_p: f64 = p.iter().map(|v| v * v).sum();
    let step_dot_p: f64 = step.iter().zip(p).map(|(s, pi)| s * pi).sum();
    let step_dot_step: f64 = step.iter().map(|v| v * v).sum();
    let c = step_dot_step - delta * delta;
    if p_dot_p <= 1e-16 {
        return 0.0;
    }
    let disc = (step_dot_p * step_dot_p - p_dot_p * c).max(0.0);
    (-step_dot_p + disc.sqrt()) / p_dot_p
}

/// Local replica of `eta_steihaug_toint_tcg`.
fn steihaug_toint_tcg(
    gradient: &[f64],
    hessian: &[Vec<f64>],
    delta: f64,
    cg_tolerance: f64,
) -> (Vec<f64>, bool) {
    let d = gradient.len();
    let mut step = vec![0.0; d];
    let mut r = gradient.to_vec();
    let mut p: Vec<f64> = r.iter().map(|&ri| -ri).collect();
    let mut r_dot_r: f64 = r.iter().map(|v| v * v).sum();
    if r_dot_r.sqrt() < cg_tolerance {
        return (step, false);
    }
    for _ in 0..d.max(1) {
        let mut hp = vec![0.0; d];
        for i in 0..d {
            let mut sum = 0.0;
            for j in 0..d {
                sum += hessian[i][j] * p[j];
            }
            hp[i] = sum;
        }
        let kappa: f64 = (0..d).map(|i| p[i] * hp[i]).sum();
        if kappa <= 0.0 {
            let tau = eta_boundary_intersection(&step, &p, delta);
            for i in 0..d {
                step[i] += tau * p[i];
            }
            return (step, true);
        }
        let alpha = r_dot_r / kappa;
        let next_step: Vec<f64> = step.iter().zip(&p).map(|(s, pi)| s + alpha * pi).collect();
        let next_norm_sq: f64 = next_step.iter().map(|v| v * v).sum();
        if next_norm_sq >= delta * delta {
            let tau = eta_boundary_intersection(&step, &p, delta);
            for i in 0..d {
                step[i] += tau * p[i];
            }
            return (step, true);
        }
        step = next_step;
        for i in 0..d {
            r[i] += alpha * hp[i];
        }
        let next_r_dot_r: f64 = r.iter().map(|v| v * v).sum();
        if next_r_dot_r.sqrt() < cg_tolerance {
            return (step, false);
        }
        let beta = next_r_dot_r / r_dot_r;
        for i in 0..d {
            p[i] = -r[i] + beta * p[i];
        }
        r_dot_r = next_r_dot_r;
    }
    (step, false)
}

/// Local replica of `trust_region_eta_search`.
fn tr_replica(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    initial_delta: f64,
) -> Trace {
    let solver = policy.generic_ode_solver;
    let mut point = vec![0.0; plan.eta_dimension()];
    let mut delta = initial_delta;
    let mut rows = Vec::new();
    let mut exit = "iteration_cap";
    let mut converged = false;
    let mut iterations = 0;
    let mut last_gradient_norm = None;

    for iteration in 0..policy.eta_max_iterations {
        iterations = iteration + 1;
        let (current_obj, gradient, hessian) =
            match conditional_nll_gradient_hessian(plan, subject, &point, solver) {
                Ok(result) => result,
                Err(_) => {
                    exit = "evaluation_error";
                    break;
                }
            };
        let gradient_norm = norm(&gradient);
        last_gradient_norm = Some(gradient_norm);
        let eig = min_eigenvalue(&hessian);
        if gradient_norm <= policy.eta_tolerance {
            converged = true;
            exit = "converged";
            rows.push(TraceRow {
                min_eigenvalue: eig,
                rho: None,
                radius: delta,
                damping: None,
            });
            break;
        }
        if delta <= DELTA_MIN {
            exit = "radius_floor";
            break;
        }
        let delta_before_step = delta;
        let cg_tolerance = 0.1_f64.min(gradient_norm.sqrt()) * gradient_norm;
        let (step, hit_boundary) = steihaug_toint_tcg(&gradient, &hessian, delta, cg_tolerance);
        let step_norm = norm(&step);
        let dim = gradient.len();
        let mut h_step = vec![0.0; dim];
        for i in 0..dim {
            for j in 0..dim {
                h_step[i] += hessian[i][j] * step[j];
            }
        }
        let g_dot_step: f64 = gradient.iter().zip(&step).map(|(g, s)| g * s).sum();
        let step_h_step: f64 = step.iter().zip(&h_step).map(|(s, hs)| s * hs).sum();
        let pred_reduction = -g_dot_step - 0.5 * step_h_step;
        let candidate: Vec<f64> = point.iter().zip(&step).map(|(x, s)| x + s).collect();
        let candidate_obj = conditional_nll(plan, subject, &candidate, solver);
        let rho = match candidate_obj {
            Ok(obj) if pred_reduction.abs() > 1e-14 => (current_obj - obj) / pred_reduction,
            Ok(obj) if obj < current_obj => 1.0,
            _ => 0.0,
        };
        if rho < 0.25 {
            delta = (0.25 * delta).max(DELTA_MIN);
        } else if rho > 0.75 && (hit_boundary || step_norm >= 0.8 * delta) {
            delta = (2.0 * delta).min(DELTA_MAX);
        }
        if rho > 1e-4 {
            point = candidate;
        }
        rows.push(TraceRow {
            min_eigenvalue: eig,
            rho: Some(rho),
            radius: delta_before_step,
            damping: None,
        });
    }
    Trace {
        rows,
        exit,
        iterations,
        converged,
        final_gradient_norm: last_gradient_norm,
    }
}

fn policy_with(eta_optimizer: EtaOptimizerMode) -> RuntimePolicy {
    RuntimePolicy {
        eta_optimizer,
        ..RuntimePolicy::default()
    }
}

/// Cross-check a sample of replica traces against production `evaluate_subject_detailed`: the
/// number of mismatches (converged flag or, when both converged, iteration count) — must be
/// (close to) zero before any conclusion rests on the replica.
fn validate_replicas(
    plan: &ExecutableModelPlan,
    subjects: &[SubjectEvents],
    sample: usize,
) -> Value {
    let dn_policy = policy_with(EtaOptimizerMode::DampedNewton);
    let tr_policy = policy_with(EtaOptimizerMode::TrustRegion);
    let mut dn_mismatches = 0usize;
    let mut tr_mismatches = 0usize;
    let checked = subjects.len().min(sample);
    for subject in subjects.iter().take(checked) {
        let dn_trace = dn_replica(plan, subject, &dn_policy);
        let dn_production = evaluate_subject_detailed(plan, subject, &dn_policy);
        let (dn_converged, dn_iterations) = match &dn_production {
            Ok(e) => (e.converged, e.iterations),
            Err(f) => (false, f.partial_state.as_ref().map_or(0, |s| s.iteration)),
        };
        if dn_converged != dn_trace.converged
            || (dn_converged && dn_iterations != dn_trace.iterations)
        {
            dn_mismatches += 1;
        }
        let tr_trace = tr_replica(plan, subject, &tr_policy, RADIUS_INITIAL);
        let tr_production = evaluate_subject_detailed(plan, subject, &tr_policy);
        let (tr_converged, tr_iterations) = match &tr_production {
            Ok(e) => (e.converged, e.iterations),
            Err(f) => (false, f.partial_state.as_ref().map_or(0, |s| s.iteration)),
        };
        if tr_converged != tr_trace.converged
            || (tr_converged && tr_iterations != tr_trace.iterations)
        {
            tr_mismatches += 1;
        }
    }
    json!({"checked": checked, "damped_newton_mismatches": dn_mismatches, "trust_region_mismatches": tr_mismatches})
}

struct SubjectStats {
    dn_converged: bool,
    tr_converged: bool,
    dn_exit: &'static str,
    tr_exit: &'static str,
    dn_final_gradient_norm: Option<f64>,
    tr_final_gradient_norm: Option<f64>,
    /// The step-length bound (radius/delta) in force at the last iterate — how far each search's
    /// bookkeeping had shrunk by the time it stopped, whether converged or not.
    dn_final_radius: Option<f64>,
    tr_final_radius: Option<f64>,
    dn_final_damping: Option<f64>,
    dn_final_indefinite: bool,
    tr_final_indefinite: bool,
    /// The raw (signed) final eigenvalue, not just its sign — for a single-eta model this is the
    /// Hessian itself, so its magnitude tests whether `TrustRegion`'s own failures cluster where
    /// the curvature is nearly flat (small `|H|`), which would make its ratio test (`rho`, whose
    /// denominator is the predicted reduction built from `H`) numerically fragile there.
    dn_final_eigenvalue: Option<f64>,
    tr_final_eigenvalue: Option<f64>,
    dn_eta_zero_indefinite: bool,
    dn_any_indefinite: bool,
    tr_any_indefinite: bool,
    /// Fraction of `DampedNewton`'s accepted-or-rejected steps with a poor actual/predicted
    /// reduction ratio (`rho < 0.25`) — a high fraction here, on a certificate-missing subject,
    /// points to path/damping mistuning rather than the curvature itself; a low fraction (the
    /// model predicts each step well) with a persistently indefinite Hessian points the other way.
    dn_fraction_rho_below_quarter: f64,
}

fn subject_stats(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> SubjectStats {
    let dn = dn_replica(plan, subject, &policy_with(EtaOptimizerMode::DampedNewton));
    let tr = tr_replica(
        plan,
        subject,
        &policy_with(EtaOptimizerMode::TrustRegion),
        RADIUS_INITIAL,
    );
    let stepped: Vec<&TraceRow> = dn.rows.iter().filter(|r| r.rho.is_some()).collect();
    let fraction_rho_below_quarter = if stepped.is_empty() {
        0.0
    } else {
        stepped
            .iter()
            .filter(|r| r.rho.is_some_and(|rho| rho < 0.25))
            .count() as f64
            / stepped.len() as f64
    };
    SubjectStats {
        dn_converged: dn.converged,
        tr_converged: tr.converged,
        dn_exit: dn.exit,
        tr_exit: tr.exit,
        dn_final_gradient_norm: dn.final_gradient_norm,
        tr_final_gradient_norm: tr.final_gradient_norm,
        dn_final_radius: dn.rows.last().map(|r| r.radius),
        tr_final_radius: tr.rows.last().map(|r| r.radius),
        dn_final_damping: dn.rows.last().and_then(|r| r.damping),
        dn_final_indefinite: dn.rows.last().is_some_and(|r| r.min_eigenvalue < 0.0),
        tr_final_indefinite: tr.rows.last().is_some_and(|r| r.min_eigenvalue < 0.0),
        dn_final_eigenvalue: dn.rows.last().map(|r| r.min_eigenvalue),
        tr_final_eigenvalue: tr.rows.last().map(|r| r.min_eigenvalue),
        dn_eta_zero_indefinite: dn.rows.first().is_some_and(|r| r.min_eigenvalue < 0.0),
        dn_any_indefinite: dn.rows.iter().any(|r| r.min_eigenvalue < 0.0),
        tr_any_indefinite: tr.rows.iter().any(|r| r.min_eigenvalue < 0.0),
        dn_fraction_rho_below_quarter: fraction_rho_below_quarter,
    }
}

fn fraction(items: &[SubjectStats], predicate: impl Fn(&SubjectStats) -> bool) -> f64 {
    if items.is_empty() {
        return 0.0;
    }
    items.iter().filter(|item| predicate(item)).count() as f64 / items.len() as f64
}

/// `sim_plan` generates the data (always the scenario's declared truth); `eval_plan` is the theta
/// the per-subject eta search actually runs under. They differ for the `_perturbed` variants,
/// which stand in for a theta partway through a real fit rather than the truth itself — the
/// regime the documented recovery-study certificate misses actually occur in, not a fresh
/// evaluation at the exact simulating parameters.
fn scenario_report(
    label: &str,
    sim_plan: &ExecutableModelPlan,
    eval_plan: &ExecutableModelPlan,
    templates: &[SubjectEvents],
    replicates: u64,
) -> Value {
    let subjects: Vec<SubjectEvents> = (0..replicates)
        .flat_map(|r| templates.iter().map(move |t| (t, r)))
        .map(|(t, r)| simulated_subject(sim_plan, t, r))
        .collect();
    let validation = validate_replicas(eval_plan, &subjects, 30.min(subjects.len()));
    let stats: Vec<SubjectStats> = mantra_exec::map(mantra_exec::Axis::Subject, &subjects, |s| {
        subject_stats(eval_plan, s)
    });
    let dn_certificate_rate = fraction(&stats, |s| s.dn_converged);
    let tr_certificate_rate = fraction(&stats, |s| s.tr_converged);
    let certificate_meeting: Vec<&SubjectStats> = stats.iter().filter(|s| s.dn_converged).collect();
    let certificate_missing: Vec<&SubjectStats> =
        stats.iter().filter(|s| !s.dn_converged).collect();
    let frac_of = |group: &[&SubjectStats], pred: fn(&SubjectStats) -> bool| -> f64 {
        if group.is_empty() {
            return f64::NAN;
        }
        group.iter().filter(|s| pred(s)).count() as f64 / group.len() as f64
    };
    let mean_of = |group: &[&SubjectStats], f: fn(&SubjectStats) -> f64| -> f64 {
        if group.is_empty() {
            return f64::NAN;
        }
        group.iter().map(|s| f(s)).sum::<f64>() / group.len() as f64
    };
    let median_gradient_norm = |group: &[&SubjectStats]| -> Option<f64> {
        let mut values: Vec<f64> = group
            .iter()
            .filter_map(|s| s.dn_final_gradient_norm)
            .collect();
        if values.is_empty() {
            return None;
        }
        values.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Some(values[values.len() / 2])
    };
    let mut exit_reasons: std::collections::BTreeMap<&str, usize> =
        std::collections::BTreeMap::new();
    for s in &certificate_missing {
        *exit_reasons.entry(s.dn_exit).or_default() += 1;
    }
    let tr_certificate_meeting: Vec<&SubjectStats> =
        stats.iter().filter(|s| s.tr_converged).collect();
    let tr_certificate_missing: Vec<&SubjectStats> =
        stats.iter().filter(|s| !s.tr_converged).collect();
    let median_tr_gradient_norm = |group: &[&SubjectStats]| -> Option<f64> {
        let mut values: Vec<f64> = group
            .iter()
            .filter_map(|s| s.tr_final_gradient_norm)
            .collect();
        if values.is_empty() {
            return None;
        }
        values.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Some(values[values.len() / 2])
    };
    let median_of_option = |values: Vec<Option<f64>>| -> Option<f64> {
        let mut values: Vec<f64> = values.into_iter().flatten().collect();
        if values.is_empty() {
            return None;
        }
        values.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Some(values[values.len() / 2])
    };
    let mut tr_exit_reasons: std::collections::BTreeMap<&str, usize> =
        std::collections::BTreeMap::new();
    for s in &tr_certificate_missing {
        *tr_exit_reasons.entry(s.tr_exit).or_default() += 1;
    }
    eprintln!(
        "[concavity] {label}: subjects={} dn_certificate_rate={:.3} tr_certificate_rate={:.3} \
         dn_final_indefinite_overall={:.3} replica_validation={validation}",
        stats.len(),
        dn_certificate_rate,
        tr_certificate_rate,
        fraction(&stats, |s| s.dn_final_indefinite),
    );
    json!({
        "subjects": stats.len(),
        "replica_validation": validation,
        "damped_newton_certificate_rate": dn_certificate_rate,
        "trust_region_certificate_rate": tr_certificate_rate,
        "damped_newton_final_indefinite_rate_overall": fraction(&stats, |s| s.dn_final_indefinite),
        "trust_region_final_indefinite_rate_overall": fraction(&stats, |s| s.tr_final_indefinite),
        "damped_newton_eta_zero_indefinite_rate": fraction(&stats, |s| s.dn_eta_zero_indefinite),
        "damped_newton_any_iterate_indefinite_rate": fraction(&stats, |s| s.dn_any_indefinite),
        "trust_region_any_iterate_indefinite_rate": fraction(&stats, |s| s.tr_any_indefinite),
        "certificate_meeting": {
            "subjects": certificate_meeting.len(),
            "final_indefinite_rate": frac_of(&certificate_meeting, |s| s.dn_final_indefinite),
            "mean_fraction_rho_below_quarter": mean_of(&certificate_meeting, |s| s.dn_fraction_rho_below_quarter),
        },
        "certificate_missing": {
            "subjects": certificate_missing.len(),
            "final_indefinite_rate": frac_of(&certificate_missing, |s| s.dn_final_indefinite),
            "mean_fraction_rho_below_quarter": mean_of(&certificate_missing, |s| s.dn_fraction_rho_below_quarter),
            "median_final_gradient_norm": median_gradient_norm(&certificate_missing),
            "median_final_radius": median_of_option(certificate_missing.iter().map(|s| s.dn_final_radius).collect()),
            "median_final_damping": median_of_option(certificate_missing.iter().map(|s| s.dn_final_damping).collect()),
            "exit_reasons": exit_reasons,
        },
        "trust_region_certificate_missing": {
            "subjects": tr_certificate_missing.len(),
            "final_indefinite_rate": frac_of(&tr_certificate_missing, |s| s.tr_final_indefinite),
            "median_final_gradient_norm": median_tr_gradient_norm(&tr_certificate_missing),
            "median_final_radius": median_of_option(tr_certificate_missing.iter().map(|s| s.tr_final_radius).collect()),
            "median_abs_final_eigenvalue": median_of_option(tr_certificate_missing.iter().map(|s| s.tr_final_eigenvalue.map(f64::abs)).collect()),
            "exit_reasons": tr_exit_reasons,
        },
        "trust_region_certificate_meeting_final_indefinite_rate": frac_of(&tr_certificate_meeting, |s| s.tr_final_indefinite),
        "trust_region_certificate_meeting_median_abs_final_eigenvalue": median_of_option(tr_certificate_meeting.iter().map(|s| s.tr_final_eigenvalue.map(f64::abs)).collect()),
        "damped_newton_certificate_meeting_median_abs_final_eigenvalue": median_of_option(certificate_meeting.iter().map(|s| s.dn_final_eigenvalue.map(f64::abs)).collect()),
    })
}

const CONCAVITY_REPLICATES: u64 = 1000;
const SEIZURE_REPLICATES: u64 = 500;
const AMBIGUITY_REPLICATES: u64 = 500;
const AMBIGUITY_DELTAS: [f64; 7] = [2.5, 1.5, 1.0, 0.6, 0.35, 0.2, 0.1];

/// The same fixed/residual perturbation `hidden_markov_evidence.rs::perturbed` applies for the
/// seizure-chain recovery study: a stand-in for a theta partway through a real fit, not the truth.
fn perturbed(truth: &ExecutableModelPlan) -> ExecutableModelPlan {
    let fixed: Vec<f64> = truth
        .fixed_log_coordinates()
        .iter()
        .enumerate()
        .map(|(i, c)| c + 0.25 * (i as f64 - 1.0))
        .collect();
    let residual: Vec<f64> = truth
        .residual_log_coordinates()
        .iter()
        .enumerate()
        .map(|(i, c)| c + if i % 2 == 0 { 0.5 } else { -0.4 })
        .collect();
    truth
        .with_fixed_log_coordinates(&fixed)
        .unwrap()
        .with_residual_log_coordinates(&residual)
        .unwrap()
}

/// Gate 1 follow-up: why does `TrustRegion` need so many more radius-shrink cycles than
/// `DampedNewton` on `seizure_chain`'s `generic_ode` curvature, when neither ever fails from
/// indefinite curvature (§5.2 of the README)? `DampedNewton`'s damping is scaled to the actual
/// curvature at the first sign of trouble (`cholesky_with_damping_floor`'s Gershgorin bound);
/// `TrustRegion`'s radius always starts at the same fixed `RADIUS_INITIAL = 1.0` regardless of how
/// nonlinear the objective is over that range in eta-space. Tests whether that fixed initial
/// radius, mismatched to the curvature scale of an ODE-backed prediction, is the actual mechanism:
/// if a smaller initial radius closes most of the certificate-rate gap, that confirms it.
const RADIUS_SENSITIVITY_GRID: [f64; 7] = [0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0];

fn trust_region_radius_sensitivity() -> Value {
    let seizure = seizure_chain();
    let template = seizure_subject(26);
    let subjects: Vec<SubjectEvents> = (0..SEIZURE_REPLICATES)
        .map(|r| simulated_subject(&seizure.plan, &template, r))
        .collect();
    let perturbed_plan = perturbed(&seizure.plan);
    let mut points = Vec::new();
    for &initial_delta in &RADIUS_SENSITIVITY_GRID {
        for (label, eval_plan) in [("truth", &seizure.plan), ("perturbed", &perturbed_plan)] {
            let policy = policy_with(EtaOptimizerMode::TrustRegion);
            let traces: Vec<Trace> = mantra_exec::map(mantra_exec::Axis::Subject, &subjects, |s| {
                tr_replica(eval_plan, s, &policy, initial_delta)
            });
            let converged = traces.iter().filter(|t| t.converged).count();
            let mean_iterations =
                traces.iter().map(|t| t.iterations as f64).sum::<f64>() / traces.len() as f64;
            let exit_radius_floor = traces
                .iter()
                .filter(|t| !t.converged && t.exit == "radius_floor")
                .count();
            eprintln!(
                "[trust_region_radius_sensitivity] eval={label} initial_delta={initial_delta}: \
                 certificate_rate={:.3} mean_iterations={mean_iterations:.1}",
                converged as f64 / traces.len() as f64
            );
            points.push(json!({
                "eval": label,
                "initial_delta": initial_delta,
                "subjects": traces.len(),
                "certificate_rate": converged as f64 / traces.len() as f64,
                "mean_iterations": mean_iterations,
                "radius_floor_exits": exit_radius_floor,
            }));
        }
    }
    json!({"grid": points})
}

fn concavity_section() -> Value {
    let mut out = json!({});
    for scenario in scenarios() {
        let template = subject(&observed(&[1.0; 6]));
        out[scenario.name] = scenario_report(
            scenario.name,
            &scenario.plan,
            &scenario.plan,
            std::slice::from_ref(&template),
            CONCAVITY_REPLICATES,
        );
        let perturbed_plan = perturbed(&scenario.plan);
        out[format!("{}_perturbed", scenario.name)] = scenario_report(
            &format!("{}_perturbed", scenario.name),
            &scenario.plan,
            &perturbed_plan,
            &[template],
            CONCAVITY_REPLICATES,
        );
    }
    let seizure = seizure_chain();
    let seizure_template = seizure_subject(26);
    out[seizure.name] = scenario_report(
        seizure.name,
        &seizure.plan,
        &seizure.plan,
        std::slice::from_ref(&seizure_template),
        SEIZURE_REPLICATES,
    );
    let seizure_perturbed_plan = perturbed(&seizure.plan);
    out[format!("{}_perturbed", seizure.name)] = scenario_report(
        &format!("{}_perturbed", seizure.name),
        &seizure.plan,
        &seizure_perturbed_plan,
        &[seizure_template],
        SEIZURE_REPLICATES,
    );

    let mut ambiguity = Vec::new();
    let mut ambiguity_perturbed = Vec::new();
    for &delta in &AMBIGUITY_DELTAS {
        let scenario = two_state_with_delta(delta);
        let template = subject(&observed(&[1.0; 6]));
        let report = scenario_report(
            &format!("two_state_delta_{delta}"),
            &scenario.plan,
            &scenario.plan,
            std::slice::from_ref(&template),
            AMBIGUITY_REPLICATES,
        );
        ambiguity.push(json!({"delta": delta, "report": report}));
        // The harder combination: an ambiguous scenario evaluated at a perturbed theta, the
        // closest stand-in this spike has for the curvature a subject actually faces partway
        // through a real fit on a hard-to-identify model.
        let perturbed_plan = perturbed(&scenario.plan);
        let report = scenario_report(
            &format!("two_state_delta_{delta}_perturbed"),
            &scenario.plan,
            &perturbed_plan,
            &[template],
            AMBIGUITY_REPLICATES,
        );
        ambiguity_perturbed.push(json!({"delta": delta, "report": report}));
    }
    out["ambiguity_sweep"] = json!(ambiguity);
    out["ambiguity_sweep_perturbed"] = json!(ambiguity_perturbed);
    out
}

// -------------------------------------------------------------------------------------------
// RQ2: occasion-chain data-scaling study.
// -------------------------------------------------------------------------------------------

const SCALING_SUBJECTS: [usize; 2] = [30, 60];
const SCALING_OCCASIONS: [usize; 3] = [2, 4, 8];
const SCALING_SEEDS: [u64; 4] = [4, 11, 22, 33];
const SCALING_RECORDS_PER_OCCASION: usize = 3;
/// The shipped `OccasionFitConfig.max_iterations` default, chosen for the original 2-occasion
/// design (`generality_evidence()`) — used as-is by the main scaling grid.
const SCALING_MAX_ITERATIONS: usize = 40;

fn scaling_point(subjects_n: usize, occasions: usize, max_iterations: usize) -> Value {
    let truth = occasion::compile_plan(&occasion::document(false));
    let template = {
        let mut records = Vec::new();
        for i in 0..subjects_n {
            for mut r in
                occasion::subject_with_occasions(occasions, SCALING_RECORDS_PER_OCCASION).events
            {
                r.subject = SubjectId(format!("S{i:03}"));
                records.push(r);
            }
        }
        mantra_data::compile_events(&records).unwrap()
    };
    let rule = &truth
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("this example")
        .unwrap();
    let fixed: Vec<f64> = truth
        .fixed_log_coordinates()
        .iter()
        .map(|c| c + 0.2)
        .collect();
    let residual: Vec<f64> = truth
        .residual_log_coordinates()
        .iter()
        .enumerate()
        .map(|(i, c)| c + if i % 2 == 0 { 0.4 } else { -0.3 })
        .collect();
    let initial = truth
        .with_fixed_log_coordinates(&fixed)
        .unwrap()
        .with_residual_log_coordinates(&residual)
        .unwrap();
    let policy = RuntimePolicy::default();
    let config = OccasionFitConfig {
        fit: mantra_fit::FitConfig {
            max_iterations,
            ..mantra_fit::FitConfig::default()
        },
        inner: OccasionInnerTreatment::WarmStart,
        logdet_gradient:
            mantra_information::LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                step: 1e-4,
            },
        metric_density: Default::default(),
    };
    let value_of = |plan: &ExecutableModelPlan, id: &str| -> f64 {
        plan.fixed_parameter_values()
            .into_iter()
            .chain(plan.residual_parameter_values())
            .find(|(n, _)| n == id)
            .unwrap()
            .1
    };
    let ids = ["CL", "V", "SHIFT", "PI", "T_CB", "T_BC"];
    let mut estimates: Vec<Vec<f64>> = vec![Vec::new(); ids.len()];
    let mut certificate_hits = 0usize;
    let mut seeds_run = 0usize;
    let mut iteration_counts: Vec<usize> = Vec::new();
    for &seed in &SCALING_SEEDS {
        let mut sim_records = Vec::new();
        for subject in &template.subjects {
            let schedule = mantra_engine::occasions::build_subject_schedule(rule, subject).unwrap();
            let config = SimulationConfig {
                seed,
                ..sim_config(seed)
            };
            sim_records.extend(
                simulate_subject_occasion_aware_stochastic(&truth, subject, &schedule, 0, &config)
                    .unwrap()
                    .records,
            );
        }
        let population = construct_replicate_population(&truth, &template, &sim_records).unwrap();
        let fit = match fit_trust_region_occasion(&initial, &population, &policy, &config) {
            Ok(fit) => fit,
            Err(e) => {
                eprintln!("[scaling] subjects={subjects_n} occasions={occasions} seed={seed}: fit error {e}");
                continue;
            }
        };
        seeds_run += 1;
        iteration_counts.push(fit.iterations.len());
        if fit.converged {
            certificate_hits += 1;
        }
        let fitted = fit.model.compile().unwrap();
        for (a, id) in ids.iter().enumerate() {
            estimates[a].push(value_of(&fitted, id));
        }
    }
    let median = |values: &[f64]| -> Option<f64> {
        if values.is_empty() {
            return None;
        }
        let mut v = values.to_vec();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Some(v[v.len() / 2])
    };
    let mut parameters = Vec::new();
    for (a, id) in ids.iter().enumerate() {
        let truth_v = value_of(&truth, id);
        let med = median(&estimates[a]);
        parameters.push(json!({
            "parameter": id,
            "truth": truth_v,
            "fitted_median": med,
            "estimates": estimates[a],
            "median_relative_error": med.map(|m| (m - truth_v).abs() / truth_v.abs().max(0.5)),
        }));
    }
    eprintln!(
        "[scaling] subjects={subjects_n} occasions={occasions}: seeds_run={seeds_run} certificate_hits={certificate_hits}"
    );
    json!({
        "subjects": subjects_n,
        "occasions_per_subject": occasions,
        "records_per_occasion": SCALING_RECORDS_PER_OCCASION,
        "max_iterations": max_iterations,
        "seeds_run": seeds_run,
        "certificate_hits": certificate_hits,
        "certificate_pass_rate": if seeds_run > 0 { certificate_hits as f64 / seeds_run as f64 } else { f64::NAN },
        "iteration_counts": iteration_counts,
        "parameters": parameters,
    })
}

fn write_report(output: &std::path::Path, report: &Value) {
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent).expect("report dir");
    }
    fs::write(output, serde_json::to_string_pretty(report).unwrap() + "\n").expect("write report");
}

/// Runs the grid one point at a time, writing `report` back to `output` after each point — each
/// occasion-aware fit costs real wall time (minutes per grid point at the larger scales), so a
/// long run's progress survives an interruption instead of being lost until the very end.
fn scaling_section(output: &std::path::Path, report: &mut Value) {
    let mut points = Vec::new();
    for &subjects_n in &SCALING_SUBJECTS {
        for &occasions in &SCALING_OCCASIONS {
            let started = Instant::now();
            let mut point = scaling_point(subjects_n, occasions, SCALING_MAX_ITERATIONS);
            point["seconds"] = json!(started.elapsed().as_secs_f64());
            points.push(point.clone());
            report["scaling"] = json!({"grid": points, "complete": false});
            write_report(output, report);
        }
    }
    report["scaling"] = json!({"grid": points, "complete": true});
    write_report(output, report);
}

/// Gate 2 follow-up: `OccasionFitConfig.max_iterations` was left at the shipped default (`40`)
/// throughout `scaling_section`. Reruns the worst (`30`/`2`, 0% certificate rate at 40 iterations)
/// and best (`60`/`8`, 50%) grid points at a much higher cap, to separate "needs more data" from
/// "needs more outer iterations" — the confound the main scaling run flagged but did not resolve.
const SCALING_MAX_ITERATIONS_FOLLOWUP: usize = 150;
const SCALING_MAX_ITERATIONS_FOLLOWUP_POINTS: [(usize, usize); 2] = [(30, 2), (60, 8)];

fn scaling_max_iterations_followup_section(output: &std::path::Path, report: &mut Value) {
    let mut points = Vec::new();
    for &(subjects_n, occasions) in &SCALING_MAX_ITERATIONS_FOLLOWUP_POINTS {
        let started = Instant::now();
        let mut point = scaling_point(subjects_n, occasions, SCALING_MAX_ITERATIONS_FOLLOWUP);
        point["seconds"] = json!(started.elapsed().as_secs_f64());
        points.push(point.clone());
        report["scaling_max_iterations_followup"] = json!({"grid": points, "complete": false});
        write_report(output, report);
    }
    report["scaling_max_iterations_followup"] = json!({"grid": points, "complete": true});
    write_report(output, report);
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let args = parse_args(&root);
    let mut report = json!({"issue": 203});
    if wants(&args, "concavity") {
        report["concavity"] = concavity_section();
        write_report(&args.output, &report);
    }
    if wants(&args, "trust_region_radius") {
        report["trust_region_radius_sensitivity"] = trust_region_radius_sensitivity();
        write_report(&args.output, &report);
    }
    if wants(&args, "scaling") {
        scaling_section(&args.output, &mut report);
    }
    if wants(&args, "scaling_max_iterations_followup") {
        scaling_max_iterations_followup_section(&args.output, &mut report);
    }
    write_report(&args.output, &report);
    eprintln!("wrote {}", args.output.display());
}
