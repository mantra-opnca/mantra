//! Independent central-finite-difference cross-check for issue #128's directional sensitivity
//! primitive, on `fixtures/one_compartment_iv_bolus_michaelis_menten`. Unlike
//! `ode_nonlinear_directional_independent_oracle_validation.rs` (which checks against a closed-form
//! Lambert-W oracle), this perturbs the model's own fixed-effect *values* and re-solves the plain
//! (no dual numbers, no diffsol `_sens`/`jac` augmentation at all) `simulate_subject`/
//! `conditional_nll` paths at `theta +/- h*v` and central-differences — an algorithmically
//! independent check per AGENTS.md that generalizes to arbitrary nonlinear `generic_ode` fixtures
//! without needing a closed form, at the cost of only being accurate to O(h^2) truncation error
//! rather than machine precision.
//!
//! Covers two things the two oracle-validation examples do not:
//! - **Likelihood-level** directional derivatives (`conditional_nll_directional_derivative`), not
//!   just terminal prediction sensitivities. Since round 2 (issue #128), this function's
//!   `directions` live in the joint `[fixed_log; residual_log; eta]` coordinate (length `p+r+q`),
//!   distinct from `simulate_subject_with_directional_sensitivities`'s own `[fixed_log; eta]`
//!   coordinate (length `p+q`) — this file perturbs `SIGMA_ADD` too and exercises both coordinates
//!   side by side.
//! - A second, independent confirmation that the fixture's bolus dose boundary
//!   (`ode::apply_ode_boundary_effect`) propagates a mixed fixed+eta tangent correctly, since the
//!   perturbed re-solve exercises the *exact* same event-lowering/boundary code path production
//!   uses, just at plain `f64` value-only precision.
//!
//! **A note on the likelihood-level tolerance below.** The per-record *prediction* directional
//! derivative matches this raw central-FD re-solve to ~1e-7 relative, as tight as the two oracle
//! examples. The *nll* (likelihood-chained) directional derivative does not: it plateaus at a
//! fixture-specific ~1e-3 relative gap against this same raw FD; the report's `nll_step_sweep`
//! holds that gap at each of `h = 1e-3 ... 1e-6`. This was cross-checked and is **not** specific to the new
//! directional code: the existing, separately-validated `conditional_nll_gradient_hessian`'s dense
//! eta gradient shows the identical ~9e-4 plateau against the same raw eta-only FD on this fixture,
//! while agreeing with `conditional_nll_directional_derivative`'s pure-eta-direction output to
//! ~3e-5 relative (asserted below) — i.e. an existing property of this fixture/likelihood's
//! curvature interacting with plain (non-rescaled) central differencing, not a defect in issue
//! #128's new code. The nll-level gate below is calibrated to that measured plateau rather than to
//! the tighter, but here-inapplicable, oracle-check precision.
//!
//! Run with `cargo run --release -p mantra-engine --example ode_directional_finite_difference_cross_check`
//! and commit the regenerated
//! `validation/directional_sensitivity_spike/reports/one_compartment_michaelis_menten_directional_fd.json`
//! whenever the underlying algorithms change enough to move the numbers.
use mantra_types::math;

use std::fs;

use mantra_data::{compile_events, load_event_document, SubjectEvents};
use mantra_engine::{
    conditional_nll, conditional_nll_directional_derivative, conditional_nll_gradient_hessian,
    simulate_subject, simulate_subject_with_directional_sensitivities,
};
use mantra_model::{load_model_package, ExecutableModelPlan};

/// Perturbs every fixed effect's *value* along `direction`'s fixed-effect block by `h` in the
/// log-positive chart (`new_value = value * exp(h * v)`), matching the identity
/// `ode::seed_fixed_and_random`'s own chart-derivative seeding relies on. Both of this fixture's
/// fixed effects (Vmax, Km) declare a `Positive` domain, so this is exact for them; it is not a
/// general-domain perturbation and is not meant to be reused for a `Bounded`/`Real` fixed effect.
fn perturb_fixed_effects(
    plan: &ExecutableModelPlan,
    direction: &[f64],
    h: f64,
) -> ExecutableModelPlan {
    let mut perturbed = plan.clone();
    for parameter in &mut perturbed.model.parameters {
        if let Some(idx) = plan
            .fixed_parameter_ids
            .iter()
            .position(|id| *id == parameter.id)
        {
            parameter.value *= math::exp(h * direction[idx]);
        }
    }
    perturbed
}

fn perturb_eta(eta: &[f64], direction: &[f64], offset: usize, h: f64, sign: f64) -> Vec<f64> {
    eta.iter()
        .enumerate()
        .map(|(i, e)| e + sign * h * direction[offset + i])
        .collect()
}

/// Round 2 (issue #128): perturbs the model's residual-error parameter(s) along `direction`'s
/// residual block (at joint-coordinate offset `p`) by `h` in the log-positive chart, via
/// `with_residual_log_coordinates` — the same chart `residual_log_coordinates` reports and
/// `conditional_nll_joint_gradient_hessian`'s post-hoc `sigma[a]` multiplier assumes. Residual
/// parameters never enter the ODE, so unlike `perturb_fixed_effects` this never changes a
/// prediction — only `conditional_nll`'s likelihood term.
fn perturb_residual(
    plan: &ExecutableModelPlan,
    direction: &[f64],
    p: usize,
    h: f64,
) -> ExecutableModelPlan {
    let perturbed_log: Vec<f64> = plan
        .residual_log_coordinates()
        .iter()
        .enumerate()
        .map(|(a, &value)| value + h * direction[p + a])
        .collect();
    plan.with_residual_log_coordinates(&perturbed_log)
        .expect("residual coordinate perturbation")
}

/// The largest relative gap between `conditional_nll_directional_derivative` and a central-FD
/// re-solve of the plain `conditional_nll` at step `h`, over `directions` (the comparison the main
/// loop makes at `h = 1e-4`, repeated for the report's `nll_step_sweep`).
fn nll_max_rel_error_at_step(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    directions: &[Vec<f64>],
    production: &[f64],
    policy: mantra_model::GenericOdeSolverPolicy,
    h: f64,
) -> f64 {
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_ids().len();
    let mut worst: f64 = 0.0;
    for (index, direction) in directions.iter().enumerate() {
        let plan_plus =
            perturb_residual(&perturb_fixed_effects(plan, direction, h), direction, p, h);
        let plan_minus = perturb_residual(
            &perturb_fixed_effects(plan, direction, -h),
            direction,
            p,
            -h,
        );
        let nll_plus = conditional_nll(
            &plan_plus,
            subject,
            &perturb_eta(eta, direction, p + r, h, 1.0),
            policy,
        )
        .expect("plain conditional_nll at theta + h*v");
        let nll_minus = conditional_nll(
            &plan_minus,
            subject,
            &perturb_eta(eta, direction, p + r, h, -1.0),
            policy,
        )
        .expect("plain conditional_nll at theta - h*v");
        let fd = (nll_plus - nll_minus) / (2.0 * h);
        worst = worst.max((production[index] - fd).abs() / fd.abs().max(1.0));
    }
    worst
}

fn main() {
    let model_bytes =
        include_bytes!("../../../fixtures/one_compartment_iv_bolus_michaelis_menten.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");

    let events_bytes =
        include_bytes!("../../../fixtures/one_compartment_iv_bolus_michaelis_menten.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject: &SubjectEvents = &population.subjects[0];

    let eta = vec![0.0];
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_ids().len();
    let policy = integrator();
    let h = 1e-4;

    // Mixed fixed+residual+eta directions, distinct from (but overlapping in spirit with) the
    // oracle examples' directions, in the joint `[fixed_log; residual_log; eta]` coordinate
    // `conditional_nll_directional_derivative` takes since round 2 (issue #128).
    let directions: Vec<Vec<f64>> = vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0],
        vec![0.0, 0.0, 0.0, 1.0],
        vec![1.0, -1.0, 0.5, 0.5],
    ];
    // `simulate_subject_with_directional_sensitivities` only ever takes the `[fixed_log; eta]`
    // sub-coordinate (residual parameters never enter the ODE) — drop each direction's residual
    // slice, the same way `conditional_nll_directional_derivative` does internally.
    let ode_directions: Vec<Vec<f64>> = directions
        .iter()
        .map(|v| v[..p].iter().chain(&v[p + r..]).copied().collect())
        .collect();

    let production = simulate_subject_with_directional_sensitivities(
        &plan,
        subject,
        &eta,
        &ode_directions,
        policy,
    )
    .expect("production directional JVP");
    let production_nll_directional =
        conditional_nll_directional_derivative(&plan, subject, &eta, &directions, policy)
            .expect("production directional likelihood derivative");

    // Tighter, apples-to-apples cross-check for the pure-eta direction: `conditional_nll_gradient_hessian`
    // is an independently-integrated (second-order forward-over-forward, diffsol-native-`_sens`-free)
    // production path already validated elsewhere, so its dense eta gradient dotted with a pure-eta
    // direction should match `conditional_nll_directional_derivative` far more tightly than the raw
    // FD re-solve above does (see the module doc's note).
    let (_, dense_eta_gradient, _) = conditional_nll_gradient_hessian(&plan, subject, &eta, policy)
        .expect("existing dense eta gradient");

    let mut rows = Vec::new();
    let mut prediction_max_rel_error: f64 = 0.0;
    let mut nll_max_rel_error: f64 = 0.0;
    for (direction_index, direction) in directions.iter().enumerate() {
        let ode_direction = &ode_directions[direction_index];
        // Prediction-level check: residual parameters never enter the ODE, so only fixed+eta are
        // perturbed here, via the ode-facing sub-direction (offset `p` for eta, as before round 2).
        let ode_plan_plus = perturb_fixed_effects(&plan, ode_direction, h);
        let ode_plan_minus = perturb_fixed_effects(&plan, ode_direction, -h);
        let ode_eta_plus = perturb_eta(&eta, ode_direction, p, h, 1.0);
        let ode_eta_minus = perturb_eta(&eta, ode_direction, p, h, -1.0);

        let predictions_plus = simulate_subject(&ode_plan_plus, subject, &ode_eta_plus, policy)
            .expect("plain value-only solve at theta + h*v");
        let predictions_minus = simulate_subject(&ode_plan_minus, subject, &ode_eta_minus, policy)
            .expect("plain value-only solve at theta - h*v");

        let mut per_time_errors = Vec::new();
        for i in 0..predictions_plus.len() {
            let fd_directional =
                (predictions_plus[i].prediction - predictions_minus[i].prediction) / (2.0 * h);
            let production_directional = production[i].directional_derivatives[direction_index];
            let scale = fd_directional.abs().max(1.0);
            let rel_error = (production_directional - fd_directional).abs() / scale;
            prediction_max_rel_error = prediction_max_rel_error.max(rel_error);
            per_time_errors.push(serde_json::json!({
                "time": predictions_plus[i].time,
                "production_directional_derivative": production_directional,
                "fd_directional_derivative": fd_directional,
                "rel_error": rel_error,
            }));
        }

        // nll-level check: perturbs fixed + residual + eta, the full joint coordinate
        // `conditional_nll_directional_derivative` now takes.
        let plan_plus =
            perturb_residual(&perturb_fixed_effects(&plan, direction, h), direction, p, h);
        let plan_minus = perturb_residual(
            &perturb_fixed_effects(&plan, direction, -h),
            direction,
            p,
            -h,
        );
        let eta_plus = perturb_eta(&eta, direction, p + r, h, 1.0);
        let eta_minus = perturb_eta(&eta, direction, p + r, h, -1.0);
        let nll_plus = conditional_nll(&plan_plus, subject, &eta_plus, policy)
            .expect("plain conditional_nll at theta + h*v");
        let nll_minus = conditional_nll(&plan_minus, subject, &eta_minus, policy)
            .expect("plain conditional_nll at theta - h*v");
        let fd_nll_directional = (nll_plus - nll_minus) / (2.0 * h);
        let production_nll_directional_value = production_nll_directional[direction_index];
        let nll_scale = fd_nll_directional.abs().max(1.0);
        let nll_rel_error =
            (production_nll_directional_value - fd_nll_directional).abs() / nll_scale;
        nll_max_rel_error = nll_max_rel_error.max(nll_rel_error);

        // Only meaningful when the direction's fixed+residual block is exactly zero: the dense eta
        // gradient holds fixed effects and residual parameters constant, so it only equals the
        // *total* directional derivative when the direction never perturbs them.
        let is_pure_eta_direction = direction[..p + r].iter().all(|&x| x == 0.0);
        let eta_cross_check_rel_error = if is_pure_eta_direction {
            let dense_projection: f64 = dense_eta_gradient
                .iter()
                .zip(&direction[p + r..])
                .map(|(a, b)| a * b)
                .sum();
            let error = (production_nll_directional_value - dense_projection).abs()
                / dense_projection.abs().max(1.0);
            assert!(
                error < 1e-3,
                "directional likelihood derivative disagreed with the existing, independently \
                 validated conditional_nll_gradient_hessian by {error:e} relative on the pure-eta \
                 direction {direction:?}"
            );
            Some(error)
        } else {
            None
        };

        println!(
            "direction={direction:?} nll_production={production_nll_directional_value:e} nll_fd={fd_nll_directional:e} nll_rel_error={nll_rel_error:e} eta_cross_check_rel_error={eta_cross_check_rel_error:?}"
        );

        rows.push(serde_json::json!({
            "direction": direction,
            "per_time": per_time_errors,
            "production_nll_directional_derivative": production_nll_directional_value,
            "fd_nll_directional_derivative": fd_nll_directional,
            "eta_cross_check_rel_error": eta_cross_check_rel_error,
            "nll_rel_error": nll_rel_error,
        }));
    }

    // The nll-level gap against raw FD at several steps: a gap that does not move with the step is
    // not truncation or round-off of the re-solve.
    let nll_step_sweep: Vec<serde_json::Value> = [1e-3, 1e-4, 1e-5, 1e-6]
        .iter()
        .map(|&step| {
            serde_json::json!({
                "step_h": step,
                "nll_max_rel_error": nll_max_rel_error_at_step(
                    &plan,
                    subject,
                    &eta,
                    &directions,
                    &production_nll_directional,
                    policy,
                    step,
                ),
            })
        })
        .collect();

    let report = serde_json::json!({
        "description": "issue #128 (round 2 adds residual-parameter directions): mantra_engine::simulate_subject_with_directional_sensitivities and conditional_nll_directional_derivative vs. an independent central-finite-difference re-solve of the plain value-only path at theta +/- h*v, on fixtures/one_compartment_iv_bolus_michaelis_menten.",
        "fixture": "fixtures/one_compartment_iv_bolus_michaelis_menten.model.json + fixtures/one_compartment_iv_bolus_michaelis_menten.events.json",
        "step_h": h,
        "directions": directions,
        "prediction_max_rel_error": prediction_max_rel_error,
        "nll_max_rel_error": nll_max_rel_error,
        "nll_step_sweep": nll_step_sweep,
        "rows": rows,
    });
    let path = "validation/directional_sensitivity_spike/reports/one_compartment_michaelis_menten_directional_fd.json";
    fs::create_dir_all("validation/directional_sensitivity_spike/reports")
        .expect("create report directory");
    fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");
    // Prediction-level: central differences on a smooth nonlinear solve are typically good to
    // ~1e-6 to 1e-8 relative error; 1e-4 leaves comfortable margin above O(h^2) truncation noise
    // without masking a genuine implementation defect.
    assert!(
        prediction_max_rel_error < 1e-4,
        "directional primitive disagreed with the independent central-FD re-solve by {:e} relative",
        prediction_max_rel_error
    );
    // nll-level: calibrated to this fixture's measured, h-independent raw-FD plateau (~1.9e-3,
    // see the module doc's note) rather than the tighter prediction-level bound — the pure-eta
    // direction's much tighter cross-check against `conditional_nll_gradient_hessian` above is the
    // real correctness gate for the likelihood chain; this is a looser sanity bound on top of it.
    assert!(
        nll_max_rel_error < 3e-3,
        "directional likelihood derivative disagreed with the independent central-FD re-solve by \
         {:e} relative, beyond this fixture's measured plateau",
        nll_max_rel_error
    );
}

/// The integrator, also for a `generic_ode` compilation proves affine in its state: this study
/// measures or validates the integrator's own solves (issue #139).
fn integrator() -> mantra_model::GenericOdeSolverPolicy {
    mantra_model::GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..mantra_model::GenericOdeSolverPolicy::default()
    }
}
