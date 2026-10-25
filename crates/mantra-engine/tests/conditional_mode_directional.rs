//! Issue #129 research question 2 at the engine boundary: the matrix-free fixed-effect/eta cross
//! term `Q_eta,theta . v` against the dense joint Hessian's own block (an independent assembly of
//! all second derivatives at once), and the conditional mode's directional sensitivity
//! `D eta_hat [v]` as the solution of `H_eta,eta d = -Q v` with `H` from the dense eta Hessian,
//! with and without a caller's factor. Both are `generic_ode`-only research primitives, refused by
//! name on an analytical kernel.

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::{
    conditional_mode_eta_theta_directional_sensitivity,
    conditional_mode_eta_theta_directional_sensitivity_with_precomputed_cholesky,
    conditional_nll_adjoint_gradient, conditional_nll_eta_theta_fixed_cross_directional,
    conditional_nll_gradient_hessian, conditional_nll_joint_gradient_hessian,
};
use mantra_model::{
    cholesky, load_model_package, ExecutableModelPlan, GenericOdeBackendChoice,
    GenericOdeSolverPolicy,
};

fn plan(model: &[u8]) -> ExecutableModelPlan {
    load_model_package(model)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn subject(events: &[u8]) -> SubjectEvents {
    let loaded = load_event_document(events).unwrap();
    compile_event_document(&loaded.document)
        .unwrap()
        .subjects
        .remove(0)
}

fn integrator() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    }
}

fn two_compartment() -> (ExecutableModelPlan, SubjectEvents) {
    (
        plan(include_bytes!(
            "../../../fixtures/two_compartment_iv_bolus_correlated_etas.model.json"
        )),
        subject(include_bytes!(
            "../../../fixtures/two_compartment_iv_bolus.events.json"
        )),
    )
}

fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.abs().max(b.abs()).max(1.0)
}

#[test]
fn the_cross_term_is_the_dense_joint_hessian_block_and_the_sensitivity_solves_against_h() {
    let (plan, subject) = two_compartment();
    let solver = integrator();
    // At the conditional mode, where `H` is the Laplace curvature and positive definite.
    let policy = mantra_model::RuntimePolicy {
        generic_ode_solver: solver,
        ..mantra_model::RuntimePolicy::default()
    };
    let eta = mantra_engine::evaluate_subject(&plan, &subject, &policy)
        .unwrap()
        .eta;
    assert!(eta.iter().any(|e| e.abs() > 1e-4), "{eta:?}");
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_ids().len();
    let q = eta.len();
    assert_eq!((p, q), (4, 2));
    let (_, _, joint) =
        conditional_nll_joint_gradient_hessian(&plan, &subject, &eta, solver).unwrap();
    let (_, _, h) = conditional_nll_gradient_hessian(&plan, &subject, &eta, solver).unwrap();
    let lower = cholesky(&h).unwrap();
    let directions = [
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0],
        vec![0.4, -0.2, 0.7, 1.1],
    ];
    for v in &directions {
        let cross =
            conditional_nll_eta_theta_fixed_cross_directional(&plan, &subject, &eta, v, solver)
                .unwrap();
        let dense: Vec<f64> = (0..q)
            .map(|k| (0..p).map(|j| joint[j][p + r + k] * v[j]).sum())
            .collect();
        assert!(dense.iter().any(|d| d.abs() > 1e-3), "{dense:?}");
        for k in 0..q {
            assert!(
                relative(cross[k], dense[k]) < 1e-7,
                "{v:?} {k}: {} vs {}",
                cross[k],
                dense[k]
            );
        }
        let d =
            conditional_mode_eta_theta_directional_sensitivity(&plan, &subject, &eta, v, solver)
                .unwrap();
        for k in 0..q {
            let hd: f64 = (0..q).map(|l| h[k][l] * d[l]).sum();
            assert!(
                relative(hd, -cross[k]) < 1e-8,
                "{v:?} {k}: H d = {hd} vs -Q v = {}",
                -cross[k]
            );
        }
        let reused = conditional_mode_eta_theta_directional_sensitivity_with_precomputed_cholesky(
            &plan, &subject, &eta, v, &lower, solver,
        )
        .unwrap();
        for k in 0..q {
            assert!(relative(reused[k], d[k]) < 1e-10, "{reused:?} vs {d:?}");
        }
    }
    // Linear in the direction: the mixed direction's sensitivity is the combination of the basis',
    // to the integrator's error control (each direction's solve chooses its own steps).
    let basis: Vec<Vec<f64>> = (0..p)
        .map(|j| {
            let mut e = vec![0.0; p];
            e[j] = 1.0;
            conditional_mode_eta_theta_directional_sensitivity(&plan, &subject, &eta, &e, solver)
                .unwrap()
        })
        .collect();
    let mixed = conditional_mode_eta_theta_directional_sensitivity(
        &plan,
        &subject,
        &eta,
        &directions[2],
        solver,
    )
    .unwrap();
    for k in 0..q {
        let combined: f64 = (0..p).map(|j| directions[2][j] * basis[j][k]).sum();
        assert!(
            relative(mixed[k], combined) < 1e-7,
            "{k}: {} vs {combined}",
            mixed[k]
        );
    }
}

#[test]
fn an_analytical_kernel_is_refused_by_the_generic_ode_research_primitives() {
    let plan = plan(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ));
    let subject = subject(include_bytes!(
        "../../../fixtures/one_compartment_oral.events.json"
    ));
    let eta = vec![0.0; plan.eta_dimension()];
    let v = vec![1.0; plan.fixed_parameter_ids.len()];
    let solver = GenericOdeSolverPolicy::default();
    let error =
        conditional_nll_eta_theta_fixed_cross_directional(&plan, &subject, &eta, &v, solver)
            .unwrap_err()
            .to_string();
    assert!(
        error.contains("conditional-mode directional cross term is a generic_ode-only"),
        "{error}"
    );
    let error = conditional_nll_adjoint_gradient(&plan, &subject, &eta, solver)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("checkpointed adjoint is a generic_ode-only research primitive"),
        "{error}"
    );
}
