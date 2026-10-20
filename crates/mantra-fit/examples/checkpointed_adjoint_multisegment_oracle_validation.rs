//! Independent-oracle validation for issue #129 round 2's multi-segment generalization of the
//! checkpointed discrete adjoint: `mantra_engine::conditional_nll_adjoint_gradient`'s full gradient
//! against `conditional_nll_joint_gradient_hessian`'s already-validated dense gradient, plus the
//! forward/backward composability identity against `conditional_nll_directional_derivative` —
//! exactly `ode_adjoint_gradient_oracle_validation.rs`'s round-1 comparison, run on the two
//! boundary shapes round 1 explicitly rejected: multiple boluses, and an infusion.
//!
//! No `fixtures/*.json` file exercises either shape, so both are built programmatically from issue
//! #128 round 2's `synthetic_generic_ode` fixture family (`support::synthetic_generic_ode`) rather
//! than loaded from bytes.
//!
//! Run with `cargo run --release -p mantra-fit --example
//! checkpointed_adjoint_multisegment_oracle_validation` and commit the regenerated
//! `validation/checkpointed_adjoint_spike/reports/*.json` whenever the underlying algorithms change
//! enough to move the numbers.
use mantra_types::math;

use std::fs;

use mantra_data::SubjectEvents;
use mantra_engine::{
    conditional_nll_adjoint_gradient, conditional_nll_directional_derivative,
    conditional_nll_joint_gradient_hessian,
};
use mantra_model::ExecutableModelPlan;

#[path = "support/synthetic_generic_ode.rs"]
mod synthetic_generic_ode;
use synthetic_generic_ode::{
    synthetic_chain_infusion_subject, synthetic_chain_model, synthetic_chain_multidose_subject,
    SyntheticChainSpec,
};

/// The same component-by-component gradient comparison plus composability identity
/// `ode_adjoint_gradient_oracle_validation.rs`'s `check_fixture` uses, taking an in-memory
/// `(ExecutableModelPlan, SubjectEvents)` pair directly instead of loading `fixtures/*.json` bytes,
/// since neither multi-bolus nor infusion has a static fixture file.
fn check_case(
    name: &'static str,
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> (f64, f64, serde_json::Value) {
    let policy = integrator();

    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_ids().len();
    let q = eta.len();
    let n = p + r + q;

    let (_, dense_gradient, _) = conditional_nll_joint_gradient_hessian(plan, subject, eta, policy)
        .expect("existing dense joint gradient/Hessian");
    assert_eq!(dense_gradient.len(), n, "dense gradient dimension mismatch");

    let adjoint_gradient = conditional_nll_adjoint_gradient(plan, subject, eta, policy)
        .expect("production checkpointed adjoint gradient (multi-segment)");
    assert_eq!(
        adjoint_gradient.len(),
        n,
        "adjoint gradient dimension mismatch"
    );

    let mut max_rel_error: f64 = 0.0;
    let mut per_component = Vec::with_capacity(n);
    for k in 0..n {
        let abs_error = (adjoint_gradient[k] - dense_gradient[k]).abs();
        let rel_error = abs_error / dense_gradient[k].abs().max(1.0);
        max_rel_error = max_rel_error.max(rel_error);
        per_component.push(serde_json::json!({
            "coordinate": k,
            "adjoint": adjoint_gradient[k],
            "dense": dense_gradient[k],
            "abs_error": abs_error,
            "rel_error": rel_error,
        }));
    }

    // Composability identity with issue #128: standard basis plus two mixed directions, same
    // pattern round 1's `ode_adjoint_gradient_oracle_validation.rs` uses.
    let mut directions: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut v = vec![0.0; n];
            v[i] = 1.0;
            v
        })
        .collect();
    directions.push(vec![1.0; n]);
    directions.push(
        (0..n)
            .map(|i| 0.3 + 0.4 * math::sin((i as f64) * 1.7))
            .collect(),
    );

    let mut max_composability_rel_error: f64 = 0.0;
    let mut composability_rows = Vec::new();
    for direction in &directions {
        let forward = conditional_nll_directional_derivative(
            plan,
            subject,
            eta,
            std::slice::from_ref(direction),
            policy,
        )
        .expect("production forward directional derivative")[0];
        let backward: f64 = adjoint_gradient
            .iter()
            .zip(direction)
            .map(|(g, v)| g * v)
            .sum();
        let abs_error = (forward - backward).abs();
        let rel_error = abs_error / forward.abs().max(1.0);
        max_composability_rel_error = max_composability_rel_error.max(rel_error);
        composability_rows.push(serde_json::json!({
            "direction": direction,
            "forward_jvp": forward,
            "backward_vjp_dot_direction": backward,
            "abs_error": abs_error,
            "rel_error": rel_error,
        }));
    }

    println!(
        "{name} p={p} r={r} q={q} max_rel_error={:e} max_composability_rel_error={:e}",
        max_rel_error, max_composability_rel_error
    );

    (
        max_rel_error,
        max_composability_rel_error,
        serde_json::json!({
            "fixture": name,
            "p": p,
            "r": r,
            "q": q,
            "dense_gradient": dense_gradient,
            "adjoint_gradient": adjoint_gradient,
            "per_component": per_component,
            "max_rel_error": max_rel_error,
            "composability_rows": composability_rows,
            "max_composability_rel_error": max_composability_rel_error,
        }),
    )
}

fn main() {
    let spec = SyntheticChainSpec {
        n_states: 2,
        n_fixed: 2,
        n_eta: 1,
        stiff: false,
    };
    let plan = synthetic_chain_model(spec);
    let eta = vec![0.0; spec.n_eta];

    let mut overall_max_rel_error: f64 = 0.0;
    let mut overall_max_composability_rel_error: f64 = 0.0;
    let mut fixture_reports = Vec::new();

    let multibolus_subject = synthetic_chain_multidose_subject(50.0, 3, 4.0, 2);
    let (max_rel_error, max_composability_rel_error, report) = check_case(
        "synthetic_chain_multibolus",
        &plan,
        &multibolus_subject,
        &eta,
    );
    overall_max_rel_error = overall_max_rel_error.max(max_rel_error);
    overall_max_composability_rel_error =
        overall_max_composability_rel_error.max(max_composability_rel_error);
    fixture_reports.push(report);

    let infusion_subject = synthetic_chain_infusion_subject(10.0, 2.0, &[0.5, 1.0, 1.5, 2.5, 4.0]);
    let (max_rel_error, max_composability_rel_error, report) =
        check_case("synthetic_chain_infusion", &plan, &infusion_subject, &eta);
    overall_max_rel_error = overall_max_rel_error.max(max_rel_error);
    overall_max_composability_rel_error =
        overall_max_composability_rel_error.max(max_composability_rel_error);
    fixture_reports.push(report);

    let report = serde_json::json!({
        "description": "issue #129 round 2: conditional_nll_adjoint_gradient's checkpointed-adjoint full gradient, now generalized past round 1's single-continuous-segment scope, against conditional_nll_joint_gradient_hessian's dense gradient on multi-bolus and infusion subjects, plus the composability identity against issue #128's conditional_nll_directional_derivative.",
        "fixtures": fixture_reports,
        "overall_max_rel_error": overall_max_rel_error,
        "overall_max_composability_rel_error": overall_max_composability_rel_error,
    });
    let path =
        "validation/checkpointed_adjoint_spike/reports/adjoint_gradient_multisegment_oracle.json";
    fs::create_dir_all("validation/checkpointed_adjoint_spike/reports")
        .expect("create report directory");
    fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");

    assert!(
        overall_max_rel_error < 1e-4,
        "multi-segment adjoint gradient disagreed with the dense joint gradient by {:e} relative",
        overall_max_rel_error
    );
    assert!(
        overall_max_composability_rel_error < 1e-4,
        "multi-segment adjoint gradient disagreed with the forward directional derivative \
(composability identity) by {:e} relative",
        overall_max_composability_rel_error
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
