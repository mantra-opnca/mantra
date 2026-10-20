//! Independent-oracle validation for issue #128 round 2's residual-parameter directional
//! derivative: `conditional_nll_directional_derivative`'s output in the joint
//! `[fixed_log; residual_log; eta]` coordinate against `conditional_nll_joint_gradient_hessian`'s
//! already-validated dense gradient dotted with the same direction (`expected = gradient . v`), on
//! `one_compartment_iv_bolus_michaelis_menten` and `two_compartment_iv_bolus` (both fixtures have a
//! real `SIGMA_ADD` residual parameter). Since `conditional_nll_directional_derivative` computes
//! only a first-order directional derivative (a JVP of a scalar objective), `gradient . v` is
//! exact, not an approximation — no cross-Hessian term applies here the way one does inside
//! `conditional_nll_joint_gradient_hessian` itself (that Hessian's fixed/eta-residual cross block
//! only exists because it differentiates twice).
//!
//! This is the check that would catch the concrete plausible implementation bugs a finite/no-panic
//! assertion would miss: a wrong `local_gradient` index, a missing `sigma[a]` log-chart multiplier,
//! or a stale `direction[p..]` eta-prior slice reading into the residual block instead of eta — all
//! three still produce a finite, non-panicking number.
//!
//! Directions include the standard basis (isolating every fixed/residual/eta coordinate
//! individually) plus two mixed directions with nonzero components in all three blocks at once, so
//! this also exercises the eta-prior slice offset change (round 1's `direction[p..]` becomes round
//! 2's `direction[p + r..]`).
//!
//! Run with `cargo run --release -p mantra-engine --example ode_directional_residual_coordinate_oracle_validation`
//! and commit the regenerated
//! `validation/directional_sensitivity_spike/reports/directional_sensitivity_residual_coordinate_oracle.json`
//! whenever the underlying algorithms change enough to move the numbers.
use mantra_types::math;

use std::fs;

use mantra_data::{compile_events, load_event_document, SubjectEvents};
use mantra_engine::{
    conditional_nll_directional_derivative, conditional_nll_joint_gradient_hessian,
};
use mantra_model::load_model_package;

struct FixtureCase {
    name: &'static str,
    model_bytes: &'static [u8],
    events_bytes: &'static [u8],
    eta: Vec<f64>,
}

fn check_fixture(case: &FixtureCase) -> (f64, serde_json::Value) {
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

    let (_, joint_gradient, _) =
        conditional_nll_joint_gradient_hessian(&plan, subject, &case.eta, policy)
            .expect("existing dense joint gradient/Hessian");
    assert_eq!(joint_gradient.len(), n, "joint gradient dimension mismatch");

    // Standard basis (isolates each coordinate, including every residual slot) plus two mixed
    // directions combining nonzero fixed, residual, and eta components at once.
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

    let production =
        conditional_nll_directional_derivative(&plan, subject, &case.eta, &directions, policy)
            .expect("production residual-coordinate directional derivative");

    let mut max_rel_error: f64 = 0.0;
    let mut rows = Vec::new();
    for (direction, &production_dv) in directions.iter().zip(&production) {
        let expected: f64 = joint_gradient
            .iter()
            .zip(direction)
            .map(|(g, v)| g * v)
            .sum();
        let abs_error = (production_dv - expected).abs();
        // `two_compartment_iv_bolus`'s gradient components run into the tens of thousands
        // (compartment-1 dose-driven sensitivities), so an absolute-error gate would either mask a
        // real defect on the small-magnitude fixture or false-positive on this one; relative error
        // is the shape-independent comparison, matching this repo's other cross-fixture gates.
        let rel_error = abs_error / expected.abs().max(1.0);
        max_rel_error = max_rel_error.max(rel_error);
        rows.push(serde_json::json!({
            "direction": direction,
            "production_directional_derivative": production_dv,
            "expected_gradient_dot_direction": expected,
            "abs_error": abs_error,
            "rel_error": rel_error,
        }));
    }

    println!(
        "{} p={p} r={r} q={q} max_rel_error={:e}",
        case.name, max_rel_error
    );

    (
        max_rel_error,
        serde_json::json!({
            "fixture": case.name,
            "p": p,
            "r": r,
            "q": q,
            "joint_gradient": joint_gradient,
            "rows": rows,
            "max_rel_error": max_rel_error,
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
    let mut fixture_reports = Vec::new();
    for case in &cases {
        let (max_rel_error, report) = check_fixture(case);
        overall_max_rel_error = overall_max_rel_error.max(max_rel_error);
        fixture_reports.push(report);
    }

    let report = serde_json::json!({
        "description": "issue #128 round 2: conditional_nll_directional_derivative's residual-parameter-aware output vs. conditional_nll_joint_gradient_hessian's dense gradient dotted with the same direction, on fixtures with a real residual parameter.",
        "fixtures": fixture_reports,
        "overall_max_rel_error": overall_max_rel_error,
    });
    let path = "validation/directional_sensitivity_spike/reports/directional_sensitivity_residual_coordinate_oracle.json";
    fs::create_dir_all("validation/directional_sensitivity_spike/reports")
        .expect("create report directory");
    fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");

    // The residual-only basis directions are exact to machine precision (sigma never enters the
    // ODE, so a zero-seeded structural sub-direction contributes exactly zero on both sides); the
    // fixed/eta-touching directions cross two independently-integrated sensitivity paths
    // (`solve_ode_segment_directional`'s augmented JVP vs. `simulate_subject_with_joint_second_order_sensitivities`'s
    // own augmented state) at diffsol's own solve tolerances — measured at ~1.3e-8 relative on
    // `two_compartment_iv_bolus` and ~4.7e-5 on the smaller-magnitude
    // `one_compartment_iv_bolus_michaelis_menten` (whose gradient components sit below the
    // `.max(1.0)` relative-error floor, so this is effectively its absolute-error scale) — the gate
    // below leaves headroom above both without masking a genuine defect.
    assert!(
        overall_max_rel_error < 1e-4,
        "directional derivative disagreed with the dense joint gradient dot product by {:e} relative",
        overall_max_rel_error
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
