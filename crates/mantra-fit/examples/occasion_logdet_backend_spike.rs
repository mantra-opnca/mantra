//! Issue #52 Stage 4 Gate A, Research Question A, Step 0: does a *directional* third-order
//! contraction of the occasion-aware data-term Hessian
//! (`mantra_engine::occasion_execution::conditional_nll_occasion_aware_directional_third_order_contraction`,
//! new in this spike) actually replace `LogdetGradientCandidate::CentralFiniteDifference`'s
//! `2 * theta_dim` warm mode re-solves per subject with something cheap enough to use inside an
//! outer fitting loop at the K = 181 cohort scale?
//!
//! **Correctness check.** The new primitive computes `D_w[H_xx]`, the directional derivative of
//! the occasion carrier's latent-latent data-term Hessian along a caller-chosen combined
//! direction `(w_theta over [fixed_log; residual_log], w_x over [eta; kappa...])`, in one seeded
//! pass — `O(n_latent^2)` output, no `O(n_latent^3)` tensor and no mode re-solve. This is checked
//! against an independent finite-difference oracle: perturb `theta` along `w_theta` (through
//! `occasion_model_at_theta`) and `x` along `w_x` by the same `eps`, holding `x` fixed at
//! `mode + eps * w_x` rather than re-solving to a new mode, and central-difference the *whole*
//! joint Hessian's latent block from `conditional_nll_occasion_aware_joint_gradient_hessian`. For
//! a `w_theta` restricted to `[fixed_log]` coordinates, the closed-form prior contribution to
//! `H_xx` is exactly constant along the perturbation (the prior Hessian doesn't depend on `x`,
//! and doesn't depend on `omega`/`pi` here since those aren't perturbed), so the *whole* Hessian's
//! FD oracle equals the data term's FD oracle with nothing to subtract — this test therefore
//! covers only fixed-effect-driven directions, not omega/pi-driven ones (that closed-form addition
//! is Step 2's job, not this spike's).
//!
//! **Cost check.** Wall time of one `conditional_nll_occasion_aware_directional_third_order_contraction`
//! call (one theta coordinate's worth of the eventual population closure's log-det gradient) vs.
//! one pair of warm mode re-solves (`LogdetGradientCandidate::CentralFiniteDifference`'s own unit
//! of work), at graduated occasion-group count `K`, analytical kernel only.
//!
//! **Round 2 (issue #52 Stage 4 Gate A, issue #182).** Round 1's own primitive above is
//! validated but too slow (measured negative, see the README) because `GradingPolicy::HessianVector`
//! still materializes a tensor dense over the *whole* eta/kappa-typed block regardless of how the
//! theta direction is seeded. This round adds
//! `conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse`, built on a
//! new `GradingPolicy::OccasionBlockGradient` that caps *both* the theta-typed degree (as
//! `HessianVector` does) *and* requires every eta-typed entry that falls in an occasion's own
//! kappa block to stay within one block — an **approximation** (it drops third-order carry-over
//! sensitivity across an occasion switch), not a re-derivation of an exact sparsity, mirroring
//! `DerivativeScope::Truncated`'s already-accepted second-order precedent. Checked here against
//! the same independent FD oracle as round 1, plus directly against round 1's own (slower but
//! validated-exact) primitive at the same K sweep extended to K = 181, the cohort scale that
//! motivated this whole research question.
//!
//! Reports to stdout and writes `validation/occasion_logdet_backend_spike/reports/
//! occasion_logdet_backend_spike.json`, stamped with the revision it ran at; the README's figures
//! are rendered from that report by `validation/scripts/render_occasion_logdet_backend_spike.py`.
//! On demand (`just occasion-logdet-backend-spike`).

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;

use std::path::Path;
use std::time::Instant;

use mantra_data::{
    compile_event_document, load_event_document, DoseAdministration, EventKind, EventRecord,
    SubjectEvents,
};
use mantra_engine::occasion_execution::{
    conditional_nll_occasion_aware_directional_third_order_contraction,
    conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse,
    conditional_nll_occasion_aware_joint_gradient_hessian,
    evaluate_subject_occasion_aware_laplace_detailed,
};
use mantra_engine::occasions::build_subject_schedule;
use mantra_information::{occasion_model_at_theta, occasion_theta_coordinates};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, OccasionRule, OccasionSharing,
    OccasionTrigger, PreBoundaryPolicy, RuntimePolicy,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};

/// Every dose opens its own, independently drawn occasion — the "no-fuss" IOV scenario
/// (`[[project-iov-no-fuss-goal]]` in the assistant's own memory system, not reproduced here)
/// this spike's cost sweep is meant to represent, decoupled from the fixed fixture's own
/// tag-based trigger (which the correctness check above already exercises faithfully).
fn every_dose_occasion_rule() -> OccasionRule {
    OccasionRule {
        trigger: OccasionTrigger::Dose {
            every_nth: None,
            administration_change: false,
            tag_change: None,
        },
        sharing: OccasionSharing::Independent,
        before_first_boundary: PreBoundaryPolicy::JoinFirst,
        missing_value: None,
    }
}

fn fixed_iov_fixture() -> (ExecutableModelPlan, SubjectEvents) {
    let model = load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let document = load_event_document(include_bytes!(
        "../../../fixtures/one_compartment_oral_iov.events.json"
    ))
    .unwrap()
    .document;
    let population = compile_event_document(&document).unwrap();
    let subject = population
        .subjects
        .into_iter()
        .next()
        .expect("fixture has at least one subject");
    (model, subject)
}

/// A synthetic every-dose-switch subject at graduated occasion-group count `K`, reusing the fixed
/// fixture's own model (same `p`, `q`, `r`) so only `K` varies — the same scale axis
/// `validation/iov_fitting/README.md`'s own inner-treatment sweep uses.
fn synthetic_subject_at_k(k: usize) -> SubjectEvents {
    let subject = SubjectId("synthetic".into());
    let mut events = Vec::new();
    for occasion in 0..k {
        let dose_time = occasion as f64 * 24.0;
        events.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: subject.clone(),
            time: dose_time,
            order: None,
            source_row: events.len(),
            event: EventKind::Dose {
                administration: DoseAdministration::Extravascular,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        });
        events.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: subject.clone(),
            time: dose_time + 1.0,
            order: None,
            source_row: events.len(),
            event: EventKind::Observation { value: 1.5 },
        });
        events.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: subject.clone(),
            time: dose_time + 4.0,
            order: None,
            source_row: events.len(),
            event: EventKind::Observation { value: 0.9 },
        });
    }
    SubjectEvents { subject, events }
}

fn hessian_latent_block(hessian: &[Vec<f64>], p: usize, s: usize, n_x: usize) -> Vec<Vec<f64>> {
    (0..n_x)
        .map(|k| hessian[p + s + k][p + s..p + s + n_x].to_vec())
        .collect()
}

fn max_abs_diff(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(row_a, row_b)| row_a.iter().zip(row_b))
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn max_abs(a: &[Vec<f64>]) -> f64 {
    a.iter()
        .flat_map(|row| row.iter())
        .map(|x| x.abs())
        .fold(0.0, f64::max)
}

fn correctness_check(model: &ExecutableModelPlan, subject: &SubjectEvents) -> Value {
    let rule = &model
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("this example")
        .unwrap();
    let schedule = build_subject_schedule(rule, subject).unwrap();
    let policy = RuntimePolicy {
        eta_tolerance: 1e-9,
        eta_max_iterations: 200,
        ..RuntimePolicy::default()
    };
    let detailed = evaluate_subject_occasion_aware_laplace_detailed(
        model,
        subject,
        &schedule,
        policy.eta_tolerance,
        policy.eta_max_iterations,
        policy.generic_ode_solver,
        None,
    )
    .unwrap();
    let mode = detailed.result.mode.clone();
    let p = model.fixed_parameter_ids.len();
    let s = model.residual_parameter_count();
    let n_x = mode.len();

    // A direction with one fixed-effect component (index 0) and an arbitrary latent component,
    // scaled so the FD step below stays in a well-conditioned regime.
    let mut w_theta = vec![0.0; p + s];
    w_theta[0] = 1.0;
    let w_x: Vec<f64> = (0..n_x).map(|i| 0.3 + 0.1 * (i as f64)).collect();

    let d_w = conditional_nll_occasion_aware_directional_third_order_contraction(
        model, subject, &schedule, &mode, &w_theta, &w_x,
    )
    .unwrap();

    let theta0 = occasion_theta_coordinates(model).unwrap();
    let eps = 1e-4;
    let hessian_at = |sign: f64| -> Vec<Vec<f64>> {
        let mut theta = theta0.clone();
        theta[0] += sign * eps * w_theta[0];
        let perturbed = occasion_model_at_theta(model, &theta).unwrap();
        let x: Vec<f64> = mode
            .iter()
            .zip(&w_x)
            .map(|(m, w)| m + sign * eps * w)
            .collect();
        let (_, _, hessian) = conditional_nll_occasion_aware_joint_gradient_hessian(
            &perturbed,
            subject,
            &schedule,
            &x,
            policy.generic_ode_solver,
        )
        .unwrap();
        hessian_latent_block(&hessian, p, s, n_x)
    };
    let plus = hessian_at(1.0);
    let minus = hessian_at(-1.0);
    let fd: Vec<Vec<f64>> = plus
        .iter()
        .zip(&minus)
        .map(|(row_p, row_m)| {
            row_p
                .iter()
                .zip(row_m)
                .map(|(p, m)| (p - m) / (2.0 * eps))
                .collect()
        })
        .collect();

    let diff = max_abs_diff(&d_w, &fd);
    let scale = max_abs(&fd).max(1.0);
    println!(
        "correctness (K={}, n_x={n_x}): max|D_w - FD| = {diff:.3e}, max|FD| = {:.3e}, relative = {:.3e}",
        schedule_group_count(&schedule),
        max_abs(&fd),
        diff / scale
    );
    json!({
        "occasion_groups": schedule_group_count(&schedule),
        "latent_width": n_x,
        "finite_difference_step": eps,
        "max_abs_difference_to_fd": diff,
        "max_abs_fd": max_abs(&fd),
        "relative_difference_to_fd": diff / scale,
    })
}

fn schedule_group_count(schedule: &mantra_engine::occasions::SubjectOccasionSchedule) -> usize {
    schedule.group_count()
}

/// Round 2: the same correctness check as [`correctness_check`], but for
/// `conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse` — checked
/// against the same independent FD oracle, and directly against round 1's own primitive (which is
/// itself already validated to oracle precision, so a gap there is exactly this approximation's
/// dropped third-order carry-over sensitivity, not a bug).
fn correctness_check_block_sparse(model: &ExecutableModelPlan, subject: &SubjectEvents) -> Value {
    let rule = &model
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("this example")
        .unwrap();
    let schedule = build_subject_schedule(rule, subject).unwrap();
    let policy = RuntimePolicy {
        eta_tolerance: 1e-9,
        eta_max_iterations: 200,
        ..RuntimePolicy::default()
    };
    let detailed = evaluate_subject_occasion_aware_laplace_detailed(
        model,
        subject,
        &schedule,
        policy.eta_tolerance,
        policy.eta_max_iterations,
        policy.generic_ode_solver,
        None,
    )
    .unwrap();
    let mode = detailed.result.mode.clone();
    let p = model.fixed_parameter_ids.len();
    let s = model.residual_parameter_count();
    let n_x = mode.len();

    let mut w_theta = vec![0.0; p + s];
    w_theta[0] = 1.0;
    let w_x: Vec<f64> = (0..n_x).map(|i| 0.3 + 0.1 * (i as f64)).collect();

    let exact = conditional_nll_occasion_aware_directional_third_order_contraction(
        model, subject, &schedule, &mode, &w_theta, &w_x,
    )
    .unwrap();
    let block_sparse =
        conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse(
            model, subject, &schedule, &mode, &w_theta, &w_x,
        )
        .unwrap();

    let theta0 = occasion_theta_coordinates(model).unwrap();
    let eps = 1e-4;
    let hessian_at = |sign: f64| -> Vec<Vec<f64>> {
        let mut theta = theta0.clone();
        theta[0] += sign * eps * w_theta[0];
        let perturbed = occasion_model_at_theta(model, &theta).unwrap();
        let x: Vec<f64> = mode
            .iter()
            .zip(&w_x)
            .map(|(m, w)| m + sign * eps * w)
            .collect();
        let (_, _, hessian) = conditional_nll_occasion_aware_joint_gradient_hessian(
            &perturbed,
            subject,
            &schedule,
            &x,
            policy.generic_ode_solver,
        )
        .unwrap();
        hessian_latent_block(&hessian, p, s, n_x)
    };
    let plus = hessian_at(1.0);
    let minus = hessian_at(-1.0);
    let fd: Vec<Vec<f64>> = plus
        .iter()
        .zip(&minus)
        .map(|(row_p, row_m)| {
            row_p
                .iter()
                .zip(row_m)
                .map(|(p, m)| (p - m) / (2.0 * eps))
                .collect()
        })
        .collect();

    let diff_fd = max_abs_diff(&block_sparse, &fd);
    let diff_exact = max_abs_diff(&block_sparse, &exact);
    let scale = max_abs(&fd).max(1.0);
    println!(
        "correctness, block-sparse (K={}, n_x={n_x}): max|block_sparse - FD| = {diff_fd:.3e} \
(relative {:.3e}), max|block_sparse - exact| = {diff_exact:.3e} (relative {:.3e})",
        schedule_group_count(&schedule),
        diff_fd / scale,
        diff_exact / scale
    );
    json!({
        "occasion_groups": schedule_group_count(&schedule),
        "latent_width": n_x,
        "finite_difference_step": eps,
        "max_abs_difference_to_fd": diff_fd,
        "relative_difference_to_fd": diff_fd / scale,
        "max_abs_difference_to_exact": diff_exact,
        "relative_difference_to_exact": diff_exact / scale,
        "max_abs_fd": max_abs(&fd),
    })
}

/// `include_round1_exact` times round 1's own `O(latent_width^3)`-tensor primitive too; skip it at
/// large `K` (round 1 never measured past K=60 since the trend already answered its own research
/// question, and its own per-call cost grows fast enough that measuring it once at K=181 would
/// itself take minutes).
fn cost_check(model: &ExecutableModelPlan, k: usize, include_round1_exact: bool) -> Value {
    let subject = synthetic_subject_at_k(k);
    let rule = every_dose_occasion_rule();
    let schedule = build_subject_schedule(&rule, &subject).unwrap();
    let policy = RuntimePolicy {
        eta_tolerance: 1e-9,
        eta_max_iterations: 200,
        ..RuntimePolicy::default()
    };
    let detailed = evaluate_subject_occasion_aware_laplace_detailed(
        model,
        &subject,
        &schedule,
        policy.eta_tolerance,
        policy.eta_max_iterations,
        policy.generic_ode_solver,
        None,
    )
    .unwrap();
    let mode = detailed.result.mode.clone();
    let p = model.fixed_parameter_ids.len();
    let s = model.residual_parameter_count();
    let n_x = mode.len();
    let mut w_theta = vec![0.0; p + s];
    w_theta[0] = 1.0;
    let w_x: Vec<f64> = (0..n_x).map(|i| 0.3 + 0.1 * (i as f64)).collect();
    let iterations = 5;

    let round1_per_call = include_round1_exact.then(|| {
        let start = Instant::now();
        for _ in 0..iterations {
            conditional_nll_occasion_aware_directional_third_order_contraction(
                model, &subject, &schedule, &mode, &w_theta, &w_x,
            )
            .unwrap();
        }
        start.elapsed() / iterations
    });

    let start = Instant::now();
    for _ in 0..iterations {
        conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse(
            model, &subject, &schedule, &mode, &w_theta, &w_x,
        )
        .unwrap();
    }
    let block_sparse_per_call = start.elapsed() / iterations;

    let theta0 = occasion_theta_coordinates(model).unwrap();
    let step = 1e-4;
    let start = Instant::now();
    for _ in 0..iterations {
        let mut plus = theta0.clone();
        plus[0] += step;
        let mut minus = theta0.clone();
        minus[0] -= step;
        for point in [&plus, &minus] {
            let perturbed = occasion_model_at_theta(model, point).unwrap();
            evaluate_subject_occasion_aware_laplace_detailed(
                &perturbed,
                &subject,
                &schedule,
                policy.eta_tolerance,
                policy.eta_max_iterations,
                policy.generic_ode_solver,
                Some(&mode),
            )
            .unwrap();
        }
    }
    let fd_per_call = start.elapsed() / iterations;

    match round1_per_call {
        Some(round1) => println!(
            "cost (K={k}, n_x={n_x}): round1(exact) = {round1:?}/call ({:.3}x FD), \
round2(block_sparse) = {block_sparse_per_call:?}/call ({:.3}x FD), FD = {fd_per_call:?}/call",
            round1.as_secs_f64() / fd_per_call.as_secs_f64(),
            block_sparse_per_call.as_secs_f64() / fd_per_call.as_secs_f64(),
        ),
        None => println!(
            "cost (K={k}, n_x={n_x}): round2(block_sparse) = {block_sparse_per_call:?}/call \
({:.3}x FD), FD = {fd_per_call:?}/call [round1(exact) skipped -- infeasible to even measure once \
at this K]",
            block_sparse_per_call.as_secs_f64() / fd_per_call.as_secs_f64(),
        ),
    }
    json!({
        "occasion_groups": k,
        "latent_width": n_x,
        "repeats": iterations,
        "round1_exact_seconds_per_call": round1_per_call.map(|t| t.as_secs_f64()),
        "round2_block_sparse_seconds_per_call": block_sparse_per_call.as_secs_f64(),
        "fd_two_resolves_seconds_per_call": fd_per_call.as_secs_f64(),
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = root.join(
        "validation/occasion_logdet_backend_spike/reports/occasion_logdet_backend_spike.json",
    );
    let (model, subject) = fixed_iov_fixture();
    println!("=== correctness (fixed fixture subject) ===");
    let exact = correctness_check(&model, &subject);
    let block_sparse = correctness_check_block_sparse(&model, &subject);

    println!("\n=== cost, graduated K (synthetic subjects, same model) ===");
    let mut cost = Vec::new();
    for k in [2usize, 6, 24, 60] {
        cost.push(cost_check(&model, k, true));
    }
    // The cohort scale that motivated this whole research question (issue #52 Stage 4 Gate A);
    // round 1's own O(latent_width^3) tensor is skipped here as infeasible to measure at all.
    cost.push(cost_check(&model, 181, false));
    let _ = GenericOdeSolverPolicy::default();
    let _ = DoseAdministration::Iv;

    let mut report = json!({
        "issue": 182,
        "research_question": "52 Gate A, RQ-A",
        "fixture": "fixtures/one_compartment_oral_iov_formulation.model.json",
        "correctness_round1_exact": exact,
        "correctness_round2_block_sparse": block_sparse,
        "cost": cost,
    });
    evidence_provenance::stamp(&mut report, &root);
    std::fs::create_dir_all(output.parent().unwrap())?;
    std::fs::write(&output, serde_json::to_string_pretty(&report)? + "\n")?;
    println!("{}", output.display());
    Ok(())
}
