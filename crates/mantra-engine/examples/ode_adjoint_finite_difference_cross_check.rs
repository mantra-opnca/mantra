//! Independent central-finite-difference cross-check for issue #129 round 1's checkpointed
//! discrete-adjoint gradient, on `fixtures/one_compartment_iv_bolus_michaelis_menten` — the
//! adjoint-gradient sibling of `ode_directional_finite_difference_cross_check.rs`. Unlike the two
//! oracle-validation examples (which compare against other production AD paths sharing
//! `ExecutableModelPlan::ode_derivative_forward`'s expression evaluator), this perturbs the
//! model's own fixed-effect/residual *values* and re-solves the plain (no dual numbers, no
//! diffsol adjoint/`_sens`/`jac` augmentation at all) `conditional_nll` path at `theta +/- h*e_k`
//! for every standard-basis coordinate `e_k` and central-differences — an algorithmically
//! independent check per AGENTS.md.
//!
//! **Tolerance note**: this fixture/likelihood combination has an established, h-independent raw
//! central-FD plateau (~1.9e-3 relative) against *any* exact production gradient, documented and
//! measured in `ode_directional_finite_difference_cross_check.rs`'s module doc — a property of
//! this fixture's likelihood curvature interacting with plain central differencing, not specific
//! to this new code. The gate below reuses that same measured plateau rather than a tighter,
//! here-inapplicable bound.
//!
//! Run with `cargo run --release -p mantra-engine --example ode_adjoint_finite_difference_cross_check`
//! and commit the regenerated
//! `validation/checkpointed_adjoint_spike/reports/adjoint_gradient_finite_difference.json`
//! whenever the underlying algorithms change enough to move the numbers.
use mantra_types::math;

use std::fs;

use mantra_data::{compile_events, load_event_document, SubjectEvents};
use mantra_engine::{conditional_nll, conditional_nll_adjoint_gradient};
use mantra_model::{load_model_package, ExecutableModelPlan};

/// Perturbs one fixed effect's value by `h` in the log-positive chart (`new_value = value *
/// exp(sign * h)`) — both of this fixture's fixed effects (Vmax, Km) declare a `Positive` domain,
/// so this is exact for them, matching `ode_directional_finite_difference_cross_check.rs`'s own
/// `perturb_fixed_effects`.
fn perturb_one_fixed_effect(
    plan: &ExecutableModelPlan,
    index: usize,
    h: f64,
) -> ExecutableModelPlan {
    let mut perturbed = plan.clone();
    for parameter in &mut perturbed.model.parameters {
        if let Some(idx) = plan
            .fixed_parameter_ids
            .iter()
            .position(|id| *id == parameter.id)
        {
            if idx == index {
                parameter.value *= math::exp(h);
            }
        }
    }
    perturbed
}

/// Perturbs one residual parameter's log-positive coordinate by `h`, matching
/// `ode_directional_finite_difference_cross_check.rs`'s own `perturb_residual`.
fn perturb_one_residual(plan: &ExecutableModelPlan, index: usize, h: f64) -> ExecutableModelPlan {
    let perturbed_log: Vec<f64> = plan
        .residual_log_coordinates()
        .iter()
        .enumerate()
        .map(|(a, &value)| if a == index { value + h } else { value })
        .collect();
    plan.with_residual_log_coordinates(&perturbed_log)
        .expect("residual coordinate perturbation")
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
    let q = eta.len();
    let n = p + r + q;
    let policy = integrator();
    let h = 1e-4;

    let production = conditional_nll_adjoint_gradient(&plan, subject, &eta, policy)
        .expect("production checkpointed adjoint gradient");
    assert_eq!(production.len(), n);

    let mut rows = Vec::new();
    let mut max_rel_error: f64 = 0.0;
    for k in 0..n {
        let (nll_plus, nll_minus) = if k < p {
            let plan_plus = perturb_one_fixed_effect(&plan, k, h);
            let plan_minus = perturb_one_fixed_effect(&plan, k, -h);
            (
                conditional_nll(&plan_plus, subject, &eta, policy)
                    .expect("plain conditional_nll at theta + h"),
                conditional_nll(&plan_minus, subject, &eta, policy)
                    .expect("plain conditional_nll at theta - h"),
            )
        } else if k < p + r {
            let plan_plus = perturb_one_residual(&plan, k - p, h);
            let plan_minus = perturb_one_residual(&plan, k - p, -h);
            (
                conditional_nll(&plan_plus, subject, &eta, policy)
                    .expect("plain conditional_nll at theta + h"),
                conditional_nll(&plan_minus, subject, &eta, policy)
                    .expect("plain conditional_nll at theta - h"),
            )
        } else {
            let mut eta_plus = eta.clone();
            eta_plus[k - p - r] += h;
            let mut eta_minus = eta.clone();
            eta_minus[k - p - r] -= h;
            (
                conditional_nll(&plan, subject, &eta_plus, policy)
                    .expect("plain conditional_nll at eta + h"),
                conditional_nll(&plan, subject, &eta_minus, policy)
                    .expect("plain conditional_nll at eta - h"),
            )
        };
        let fd = (nll_plus - nll_minus) / (2.0 * h);
        let scale = fd.abs().max(1.0);
        let rel_error = (production[k] - fd).abs() / scale;
        max_rel_error = max_rel_error.max(rel_error);
        println!(
            "k={k} adjoint={:e} fd={fd:e} rel_error={rel_error:e}",
            production[k]
        );
        rows.push(serde_json::json!({
            "coordinate": k,
            "adjoint_gradient": production[k],
            "fd_gradient": fd,
            "rel_error": rel_error,
        }));
    }

    let report = serde_json::json!({
        "description": "issue #129 round 1: conditional_nll_adjoint_gradient vs. an independent central-finite-difference re-solve of the plain value-only path, on fixtures/one_compartment_iv_bolus_michaelis_menten.",
        "fixture": "fixtures/one_compartment_iv_bolus_michaelis_menten.model.json + fixtures/one_compartment_iv_bolus_michaelis_menten.events.json",
        "step_h": h,
        "p": p,
        "r": r,
        "q": q,
        "rows": rows,
        "max_rel_error": max_rel_error,
    });
    let path =
        "validation/checkpointed_adjoint_spike/reports/adjoint_gradient_finite_difference.json";
    fs::create_dir_all("validation/checkpointed_adjoint_spike/reports")
        .expect("create report directory");
    fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");
    // Calibrated to this exact fixture/likelihood's measured, h-independent raw-FD plateau
    // (~1.9e-3, see module doc) rather than a tighter oracle-level bound.
    assert!(
        max_rel_error < 3e-3,
        "adjoint gradient disagreed with the independent central-FD re-solve by {:e} relative, \
beyond this fixture's measured plateau",
        max_rel_error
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
