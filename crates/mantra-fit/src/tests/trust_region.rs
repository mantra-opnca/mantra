//! The trust-region and quasi-Newton optimizers against their oracles and each other.

use super::support::*;
use crate::*;
use mantra_model::{LaplaceGradientBackend, RuntimePolicy};

/// Issue #142's decision-gate evidence for RTR, mirroring
/// `predictor_corrector_line_search_continuation_matches_baseline_fit` above: RTR proposes
/// exactly one trust-region candidate per outer iteration (no serial backtracking), so
/// `AcceptedStep` and `AcceptedStepAndLineSearch` are behaviorally identical for RTR — this
/// single test with `AcceptedStepAndLineSearch` covers both, since there is no separate
/// "line-search continuation" scope RTR could exercise differently.
/// Issue #21 Q2 in isolation: with every cross block of the Hessian model zeroed and nothing
/// else changed, RTR must still reach the same optimum (acceptance is against the same exact
/// objective); how the *path* differs is the spike's measurement, not this test's.
#[test]
fn rtr_block_diagonal_masked_comparator_reaches_the_same_optimum() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let config = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };
    let exact = fit_rtr(&initial, &population, &RuntimePolicy::default(), &config).unwrap();
    let masked = fit_rtr_block_diagonal_masked_experimental(
        &initial,
        &population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    assert!(
        exact.converged && masked.converged,
        "{} / {}",
        exact.converged,
        masked.converged
    );
    assert!(
        (exact.objective - masked.objective).abs() < 1e-5,
        "{} vs {}",
        exact.objective,
        masked.objective
    );
    eprintln!(
        "rtr exact cross blocks: {} iterations; masked: {} iterations",
        exact.iterations.len(),
        masked.iterations.len()
    );
    let matrix_free = RuntimePolicy {
        laplace_gradient_backend: LaplaceGradientBackend::ImplicitAdjoint,
        ..RuntimePolicy::default()
    };
    assert!(fit_rtr_block_diagonal_masked_experimental(
        &initial,
        &population,
        &matrix_free,
        &config
    )
    .is_err());
}

/// Issue #256 gate A: `RtrCurvature::Adaptive` must reach the optimum `Exact` reaches and say in
/// `boundary_diagnostics` which curvature it ended on; `Exact` reports nothing of the kind. (That the
/// cheap Hessian differs from the exact one is the closure test's job in `mantra-information`; on this
/// fixture the early steps are trust-region-boundary steps that do not depend on the Hessian at all, so the
/// two fits share their first iterations bit for bit and switch at iteration 2.)
#[test]
fn rtr_adaptive_curvature_reaches_the_exact_optimum_and_reports_its_phase() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let config = FitConfig {
        max_iterations: 100,
        ..FitConfig::default()
    };
    let exact = fit_rtr(&initial, &population, &RuntimePolicy::default(), &config).unwrap();
    let adaptive_policy = RuntimePolicy {
        rtr_curvature: mantra_model::RtrCurvature::Adaptive,
        ..RuntimePolicy::default()
    };
    let adaptive = fit_rtr(&initial, &population, &adaptive_policy, &config).unwrap();
    assert!(exact.converged && adaptive.converged);
    assert!(
        (exact.objective - adaptive.objective).abs() < 1e-5,
        "exact {} vs adaptive {}",
        exact.objective,
        adaptive.objective
    );
    assert!(
        adaptive
            .boundary_diagnostics
            .iter()
            .any(|d| d.starts_with("rtr_curvature = adaptive")),
        "{:?}",
        adaptive.boundary_diagnostics
    );
    assert!(!exact
        .boundary_diagnostics
        .iter()
        .any(|d| d.contains("rtr_curvature")));
}

/// Issue #256 gate A: a setting nothing would read is rejected, never silently run as `Exact`.
#[test]
fn rtr_adaptive_curvature_is_rejected_where_nothing_would_read_it() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let config = FitConfig {
        max_iterations: 5,
        ..FitConfig::default()
    };
    let adaptive = RuntimePolicy {
        rtr_curvature: mantra_model::RtrCurvature::Adaptive,
        ..RuntimePolicy::default()
    };
    let rejected = |optimizer: OptimizerKind, policy: &RuntimePolicy| -> String {
        fit_with_optimizer(optimizer, &initial, &population, policy, &config)
            .expect_err("must be rejected")
            .to_string()
    };
    assert!(rejected(OptimizerKind::Lbfgs, &adaptive).contains("only OptimizerKind::Rtr"));
    let adjoint = RuntimePolicy {
        laplace_gradient_backend: LaplaceGradientBackend::ImplicitAdjoint,
        ..adaptive.clone()
    };
    assert!(rejected(OptimizerKind::Rtr, &adjoint).contains("matrix-free"));
    // The default policy still fits.
    assert!(fit_with_optimizer(
        OptimizerKind::Rtr,
        &initial,
        &population,
        &RuntimePolicy::default(),
        &config
    )
    .is_ok());
}

#[test]
fn lbfgs_two_loop_matches_unrolled_dense_bfgs_oracle() {
    use crate::bfgs::compute_lbfgs_direction;
    use mantra_reference::optimizers::reference_dense_bfgs_unroll;

    let s1 = vec![0.5, -0.2, 0.1];
    let y1 = vec![0.8, -0.1, 0.3];
    let rho1 = 1.0 / s1.iter().zip(&y1).map(|(a, b)| a * b).sum::<f64>();

    let s2 = vec![0.1, 0.4, -0.2];
    let y2 = vec![0.2, 0.9, -0.1];
    let rho2 = 1.0 / s2.iter().zip(&y2).map(|(a, b)| a * b).sum::<f64>();

    let history = vec![
        (s1.clone(), y1.clone(), rho1),
        (s2.clone(), y2.clone(), rho2),
    ];

    let g = vec![1.5, -2.0, 0.7];

    let dir = compute_lbfgs_direction(&g, &history);

    let gamma =
        s2.iter().zip(&y2).map(|(a, b)| a * b).sum::<f64>() / y2.iter().map(|v| v * v).sum::<f64>();
    let dense_h = reference_dense_bfgs_unroll(&[s1, s2], &[y1, y2], gamma);

    for i in 0..3 {
        let expected_step = -(0..3).map(|j| dense_h[i][j] * g[j]).sum::<f64>();
        assert!(
            (dir[i] - expected_step).abs() < 1e-14,
            "L-BFGS step at {i} was {}, expected {expected_step}",
            dir[i]
        );
    }
}

#[test]
fn riemannian_bfgs_transport_matches_reference_isometry_oracle() {
    use crate::rbfgs::{riemannian_inner_product, transport_backward, transport_forward};
    use mantra_reference::optimizers::verify_riemannian_isometry;

    let lower_k = vec![
        vec![1.5, 0.0, 0.0],
        vec![0.3, 2.0, 0.0],
        vec![-0.2, 0.4, 1.2],
    ];
    let lower_next = vec![
        vec![1.1, 0.0, 0.0],
        vec![-0.5, 1.7, 0.0],
        vec![0.6, -0.1, 1.9],
    ];

    let mut g_k = vec![vec![0.0; 3]; 3];
    let mut g_next = vec![vec![0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            g_k[i][j] = (0..3).map(|k| lower_k[i][k] * lower_k[j][k]).sum();
            g_next[i][j] = (0..3).map(|k| lower_next[i][k] * lower_next[j][k]).sum();
        }
    }

    let u = vec![1.2, -0.7, 0.4];
    let v = vec![-0.3, 0.9, -1.1];

    let tu = transport_forward(&lower_k, &lower_next, &u).unwrap();
    let tv = transport_forward(&lower_k, &lower_next, &v).unwrap();

    let inner_k = riemannian_inner_product(&g_k, &u, &v);
    let inner_next = riemannian_inner_product(&g_next, &tu, &tv);

    let isometry_diff = (inner_next - inner_k).abs();
    assert!(
        isometry_diff < 1e-14,
        "production isometric transport error {isometry_diff} exceeded 1e-14"
    );

    let oracle_diff = verify_riemannian_isometry(&lower_k, &lower_next, &u, &v);
    assert!((isometry_diff - oracle_diff).abs() < 1e-15);

    let u_back = transport_backward(&lower_k, &lower_next, &tu).unwrap();
    for i in 0..3 {
        assert!(
            (u_back[i] - u[i]).abs() < 1e-14,
            "transport invertibility failed at {i}: got {}, expected {}",
            u_back[i],
            u[i]
        );
    }
}

#[test]
fn rtr_optimizer_kind_parses_correctly() {
    assert_eq!("rtr".parse::<OptimizerKind>().unwrap(), OptimizerKind::Rtr);
    assert_eq!(
        "riemannian-trust-region".parse::<OptimizerKind>().unwrap(),
        OptimizerKind::Rtr
    );
    assert_eq!(
        "riemannian_trust_region".parse::<OptimizerKind>().unwrap(),
        OptimizerKind::Rtr
    );
}

#[test]
fn riemannian_trust_region_optimizer_converges_on_synthetic_population() {
    let true_cl = 4.0;
    let true_v = 20.0;
    let _true_omega = [[0.04, 0.0], [0.0, 0.04]];
    let true_sigma = 0.5;

    let etas = [
        (-0.1, 0.05),
        (0.12, -0.08),
        (-0.05, -0.1),
        (0.08, 0.15),
        (-0.15, -0.02),
        (0.02, 0.09),
    ];
    let noise = [0.1, -0.2, 0.3, -0.1, 0.2];
    let population = synthetic_population(true_cl, true_v, &etas, true_sigma, &noise);

    // Perturbed initial model
    let initial_model = iv_model(3.0, 25.0, [[0.09, 0.0], [0.0, 0.09]], 0.8);
    let initial_obj = objective(&initial_model, &population, &RuntimePolicy::default()).unwrap();

    let config = FitConfig {
        max_iterations: 30,
        gradient_tolerance: 1e-3,
        objective_tolerance: 1e-4,
        initial_step: 1.0,
        ..FitConfig::default()
    };

    let result = fit_rtr(
        &initial_model,
        &population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();

    assert_eq!(result.optimizer, "riemannian_trust_region_product_manifold");
    assert!(
        result.objective < initial_obj,
        "RTR objective {} must decrease below initial {}",
        result.objective,
        initial_obj
    );
    assert!(!result.iterations.is_empty());
    assert!(
        result.converged,
        "RTR should converge on this well-conditioned synthetic population within the \
         iteration budget (issue #115): {:?}",
        result.iterations
    );
    assert!(
        result
            .iterations
            .iter()
            .all(|iter| iter.used_curvature_fallback != Some(true)),
        "the curvature-disagreement fallback (issue #144) must not fire on a well-conditioned \
         fixture: {:?}",
        result.iterations
    );
}

/// Issue #152: `Rtr`'s `ImplicitAdjoint` backend (matrix-free `RtrHessianAction`) must reach
/// the same fit as its `FullImplicitClosure` default (dense `RtrHessianAction`) on the same
/// fixture `riemannian_trust_region_optimizer_converges_on_synthetic_population` uses. Compares
/// only the final `objective`/`converged` outcome, not the iteration trace: the two backends
/// take different floating-point paths (dense matvec vs. per-subject jet contraction), so
/// individual trust-region accept/reject decisions could in principle diverge at
/// floating-point-noise boundaries even though the underlying math is exact either way.
#[test]
fn riemannian_trust_region_matrix_free_backend_matches_dense_backend() {
    let true_cl = 4.0;
    let true_v = 20.0;
    let true_sigma = 0.5;

    let etas = [
        (-0.1, 0.05),
        (0.12, -0.08),
        (-0.05, -0.1),
        (0.08, 0.15),
        (-0.15, -0.02),
        (0.02, 0.09),
    ];
    let noise = [0.1, -0.2, 0.3, -0.1, 0.2];
    let population = synthetic_population(true_cl, true_v, &etas, true_sigma, &noise);
    let initial_model = iv_model(3.0, 25.0, [[0.09, 0.0], [0.0, 0.09]], 0.8);

    let config = FitConfig {
        max_iterations: 30,
        gradient_tolerance: 1e-3,
        objective_tolerance: 1e-4,
        initial_step: 1.0,
        ..FitConfig::default()
    };

    let dense_result = fit_rtr(
        &initial_model,
        &population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();

    let adjoint_policy = RuntimePolicy {
        laplace_gradient_backend: mantra_model::LaplaceGradientBackend::ImplicitAdjoint,
        ..RuntimePolicy::default()
    };
    let matrix_free_result =
        fit_rtr(&initial_model, &population, &adjoint_policy, &config).unwrap();

    assert_eq!(dense_result.converged, matrix_free_result.converged);
    let relative_diff = (dense_result.objective - matrix_free_result.objective).abs()
        / dense_result.objective.abs().max(1.0);
    assert!(
        relative_diff < 1e-6,
        "dense objective {} vs. matrix-free objective {} (relative diff {relative_diff})",
        dense_result.objective,
        matrix_free_result.objective
    );
}
