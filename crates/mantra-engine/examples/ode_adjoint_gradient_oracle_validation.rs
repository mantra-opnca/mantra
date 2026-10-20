//! Independent-oracle validation for issue #129 round 1's checkpointed discrete-adjoint (VJP)
//! primitive: `mantra_engine::conditional_nll_adjoint_gradient`'s full gradient (computed via
//! **one backward diffsol solve**, regardless of `p + r + q`) against `conditional_nll_joint_gradient_hessian`'s
//! already-validated dense gradient — a full component-by-component comparison, not merely a
//! dot-with-direction check, since the adjoint recovers the whole gradient vector at once.
//!
//! This is also the composability check both issue #128's and #129's own round comments flagged
//! as blocked pending a concrete #129 API: for a battery of directions `v` in the same joint
//! `[fixed_log; residual_log; eta]` coordinate, the adjoint-computed gradient dotted with `v` must
//! agree with `conditional_nll_directional_derivative(.., &[v], ..)[0]` — the same directional
//! derivative computed by opposite AD sweeps (forward JVP vs. reverse VJP).
//!
//! Fixtures: `two_compartment_iv_bolus` (linear) and `one_compartment_iv_bolus_michaelis_menten`
//! (nonlinear MM elimination) — both are single-bolus-at-t0 fixtures satisfying round 1's
//! single-continuous-segment scope (`ode::simulate_subject_ode_forward_adjoint`'s doc comment).
//!
//! Run with `cargo run --release -p mantra-engine --example ode_adjoint_gradient_oracle_validation`
//! and commit the regenerated `validation/checkpointed_adjoint_spike/reports/*.json` whenever the
//! underlying algorithms change enough to move the numbers.
use mantra_types::math;

use std::fs;

use mantra_data::{compile_events, load_event_document, SubjectEvents};
use mantra_engine::{
    conditional_nll_adjoint_gradient, conditional_nll_directional_derivative,
    conditional_nll_joint_gradient_hessian,
};
use mantra_model::load_model_package;

struct FixtureCase {
    name: &'static str,
    model_bytes: &'static [u8],
    events_bytes: &'static [u8],
    eta: Vec<f64>,
}

fn check_fixture(case: &FixtureCase) -> (f64, f64, serde_json::Value) {
    let plan = load_model_package(case.model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let document = load_event_document(case.events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject: &SubjectEvents = &population.subjects[0];
    let policy = integrator();

    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_ids().len();
    let q = case.eta.len();
    let n = p + r + q;

    let (_, dense_gradient, _) =
        conditional_nll_joint_gradient_hessian(&plan, subject, &case.eta, policy)
            .expect("existing dense joint gradient/Hessian");
    assert_eq!(dense_gradient.len(), n, "dense gradient dimension mismatch");

    let adjoint_gradient = conditional_nll_adjoint_gradient(&plan, subject, &case.eta, policy)
        .expect("production checkpointed adjoint gradient");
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
    // pattern `ode_directional_residual_coordinate_oracle_validation.rs` uses.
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
            &plan,
            subject,
            &case.eta,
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
        "{} p={p} r={r} q={q} max_rel_error={:e} max_composability_rel_error={:e}",
        case.name, max_rel_error, max_composability_rel_error
    );

    (
        max_rel_error,
        max_composability_rel_error,
        serde_json::json!({
            "fixture": case.name,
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
    let cases = vec![
        FixtureCase {
            name: "one_compartment_iv_bolus_michaelis_menten",
            model_bytes: include_bytes!(
                "../../../fixtures/one_compartment_iv_bolus_michaelis_menten.model.json"
            ),
            events_bytes: include_bytes!(
                "../../../fixtures/one_compartment_iv_bolus_michaelis_menten.events.json"
            ),
            eta: vec![0.0],
        },
        FixtureCase {
            name: "two_compartment_iv_bolus",
            model_bytes: include_bytes!("../../../fixtures/two_compartment_iv_bolus.model.json"),
            events_bytes: include_bytes!("../../../fixtures/two_compartment_iv_bolus.events.json"),
            eta: vec![0.0],
        },
    ];

    let mut overall_max_rel_error: f64 = 0.0;
    let mut overall_max_composability_rel_error: f64 = 0.0;
    let mut fixture_reports = Vec::new();
    for case in &cases {
        let (max_rel_error, max_composability_rel_error, report) = check_fixture(case);
        overall_max_rel_error = overall_max_rel_error.max(max_rel_error);
        overall_max_composability_rel_error =
            overall_max_composability_rel_error.max(max_composability_rel_error);
        fixture_reports.push(report);
    }

    let report = serde_json::json!({
        "description": "issue #129 round 1: conditional_nll_adjoint_gradient's checkpointed-adjoint full gradient (one backward solve) vs. conditional_nll_joint_gradient_hessian's dense gradient, plus the composability identity against issue #128's conditional_nll_directional_derivative.",
        "fixtures": fixture_reports,
        "overall_max_rel_error": overall_max_rel_error,
        "overall_max_composability_rel_error": overall_max_composability_rel_error,
    });
    let path = "validation/checkpointed_adjoint_spike/reports/adjoint_gradient_oracle.json";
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
        "adjoint gradient disagreed with the dense joint gradient by {:e} relative",
        overall_max_rel_error
    );
    assert!(
        overall_max_composability_rel_error < 1e-4,
        "adjoint gradient disagreed with the forward directional derivative (composability \
identity) by {:e} relative",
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
