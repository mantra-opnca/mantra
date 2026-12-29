//! When a fit stops, and that it says why.

use super::support::*;
use crate::*;
use mantra_model::RuntimePolicy;

#[test]
fn fitting_a_dense_omega_from_fewer_subjects_than_free_parameters_is_an_explicit_error() {
    // A 2-eta Omega has 3 free log-Cholesky coordinates; one subject cannot identify them.
    let population =
        synthetic_population(TRUTH_CL, TRUTH_V, &ETAS[..1], TRUTH_SIGMA_ADD, &NOISE_UNITS);
    let initial = perturbed_initial_model();
    let policy = RuntimePolicy::default();
    let config = FitConfig::default();
    let error = fit_natural_gradient(&initial, &population, &policy, &config).unwrap_err();
    assert!(error.to_string().contains("not well-posed"));
    let error = fit_euclidean(&initial, &population, &policy, &config).unwrap_err();
    assert!(error.to_string().contains("not well-posed"));
}

/// Issue #502: the refusal above is lifted by its declaration and by nothing else. A fit that
/// only ignored the check would give this result without the finding; one that dropped the
/// finding where the population is large enough would name it on the second fit too.
#[test]
fn a_declared_fit_with_fewer_subjects_than_omega_coordinates_runs_and_says_so() {
    let few = synthetic_population(TRUTH_CL, TRUTH_V, &ETAS[..1], TRUTH_SIGMA_ADD, &NOISE_UNITS);
    let initial = perturbed_initial_model();
    let policy = RuntimePolicy::default();
    let declared = FitConfig {
        allow_fewer_subjects_than_omega_coordinates: true,
        max_iterations: 3,
        ..FitConfig::default()
    };
    let named = |result: &FitResult| {
        result
            .boundary_diagnostics
            .iter()
            .filter(|line| line.starts_with("fewer_subjects_than_omega_coordinates:"))
            .count()
    };
    let result = fit_euclidean(&initial, &few, &policy, &declared).unwrap();
    assert_eq!(named(&result), 1, "{:?}", result.boundary_diagnostics);
    let line = result
        .boundary_diagnostics
        .iter()
        .find(|line| line.starts_with("fewer_subjects"))
        .unwrap();
    assert!(
        line.contains("1 subjects and 3 free Omega"),
        "the counts are the refusal's: {line}"
    );
    // With subjects enough the declaration changes nothing: the same bytes, and no finding.
    let enough = truth_population();
    let plain = FitConfig {
        max_iterations: 3,
        ..FitConfig::default()
    };
    let with = fit_euclidean(&initial, &enough, &policy, &declared).unwrap();
    let without = fit_euclidean(&initial, &enough, &policy, &plain).unwrap();
    assert_eq!(named(&with), 0);
    assert_eq!(with.objective.to_bits(), without.objective.to_bits());
    assert_eq!(with.boundary_diagnostics, without.boundary_diagnostics);
    // The declaration is part of the request, and absent from one that does not make it.
    assert!(serde_json::to_string(&declared)
        .unwrap()
        .contains("allow_fewer_subjects_than_omega_coordinates"));
    assert!(!serde_json::to_string(&plain)
        .unwrap()
        .contains("allow_fewer_subjects"));
}

/// Regression coverage for issue #114: `run_descent`'s (and `bfgs.rs`'s/`rbfgs.rs`'s)
/// objective-plateau stopping check used to set `converged = true` from a tiny accepted-step
/// objective decrease alone, with no requirement that the gradient actually be small — an
/// Armijo-backtracked tiny step can satisfy the plateau bound while the true gradient remains
/// large in a poorly-preconditioned direction (measured on an external fixture at gradient
/// norm ~23 against a `gradient_tolerance` of 1e-5). Reproduce the mechanism by forcing heavy
/// backtracking (an oversized `initial_step`) against a materially wrong starting point, and
/// independently recompute the gradient at whatever point is reported converged — via
/// `full_gradient` on a freshly reconstructed model, not `run_descent`'s own trace bookkeeping
/// — so the check can't be fooled by internal state the fix itself also touches.
#[test]
fn objective_plateau_convergence_requires_a_bounded_gradient() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let policy = RuntimePolicy::default();
    // Chosen empirically: on the code path *without* this fix's gradient gate, this exact
    // config reproduces the mechanism directly — `converged: true` after 4 iterations with an
    // independently recomputed gradient norm of ~28.9, closely matching Tier 0's originally
    // measured false positive (gradient norm ~23 against the same default `gradient_tolerance`
    // of 1e-5). Confirmed by temporarily reverting the gate in `run_descent` and re-running
    // this test: it fails (the assertion below trips) without the fix, and passes with it.
    let config = FitConfig {
        max_iterations: 5,
        initial_step: 100.0,
        objective_tolerance: 1e-2,
        ..FitConfig::default()
    };

    let result = fit_natural_gradient(&initial, &population, &policy, &config).unwrap();
    let true_norm = independently_recomputed_gradient_norm(&result, &population, &policy);

    if result.converged {
        assert!(
            true_norm < config.gradient_tolerance * config.plateau_gradient_multiplier,
            "converged=true but independently recomputed gradient norm {true_norm} exceeds \
             the plateau safety bound (issue #114 false-positive regression)"
        );
    }
}

/// Same #114 invariant as `objective_plateau_convergence_requires_a_bounded_gradient`, checked
/// against the two affected code paths whose `gradient_tolerance` check is in the same
/// (Euclidean) units as `full_gradient`/`joint_norm`'s independent oracle: `run_descent`
/// (`NaturalGradient`) and `bfgs.rs` (`Bfgs`) both compare a plain `l2_norm`/`joint_norm`
/// against `config.gradient_tolerance`, so this test's oracle is a fair, apples-to-apples
/// check for them. `rbfgs.rs` (`Rbfgs`) is fixed identically (same `plateau_gradient_multiplier`
/// gate, same field), but is deliberately **not** included in this loop: its own
/// `gradient_tolerance` comparison is against a Riemannian (metric-weighted) norm
/// (`riemannian_norm`), not a Euclidean one, so comparing it against this test's Euclidean
/// oracle would produce a false alarm (confirmed while tuning this test: a case existed where
/// `Rbfgs` legitimately converged with a Riemannian norm under its bound while the Euclidean
/// `joint_norm` at that same point was ~7 — a real, expected consequence of the metric, not a
/// defect) rather than a real one.
#[test]
fn plateau_gate_holds_across_natural_gradient_and_bfgs_code_paths() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let policy = RuntimePolicy::default();

    // Each config was chosen (with this fix's gradient gate temporarily reverted, per
    // optimizer) to reproduce a genuine false positive on that optimizer's own code path —
    // `converged: true` with a large independently-recomputed gradient norm.
    let configs: [(OptimizerKind, FitConfig); 2] = [
        (
            OptimizerKind::NaturalGradient,
            FitConfig {
                max_iterations: 5,
                initial_step: 100.0,
                objective_tolerance: 1e-2,
                ..FitConfig::default()
            },
        ),
        (
            OptimizerKind::Bfgs,
            FitConfig {
                max_iterations: 8,
                initial_step: 100.0,
                objective_tolerance: 1e-1,
                ..FitConfig::default()
            },
        ),
    ];

    for (optimizer, config) in configs {
        let result =
            fit_with_optimizer(optimizer, &initial, &population, &policy, &config).unwrap();
        let true_norm = independently_recomputed_gradient_norm(&result, &population, &policy);

        if result.converged {
            assert!(
                true_norm < config.gradient_tolerance * config.plateau_gradient_multiplier,
                "{optimizer:?}: converged=true but independently recomputed gradient norm \
                 {true_norm} exceeds the plateau safety bound (issue #114 false-positive \
                 regression)"
            );
        }
    }
}

/// Issue #254: the outer line search's noise-floor stop. The floor is `10 x rtol x max(1,
/// |objective|)` on `generic_ode` and exactly zero elsewhere; the stop engages only after the
/// first trial, only while every trial was a resolved evaluation, and only when the predicted
/// decrease is below the floor. Fails under: a stop that fires on a resolvable decrease
/// (the control), that also engages on an analytical kernel, that skips the first trial, or
/// that swallows an errored trial as if it were noise.
#[test]
fn noise_floor_stop_engages_only_below_the_floor_after_resolved_trials() {
    let (ode, _) = generic_ode_fixture();
    let analytical = perturbed_initial_model();
    // The integrator's floor: the fixture is affine in its state, and its own backend, the
    // matrix exponential, has none (issue #139).
    let policy = RuntimePolicy {
        generic_ode_solver: mantra_model::GenericOdeSolverPolicy {
            backend: mantra_model::GenericOdeBackendChoice::Integrator,
            ..mantra_model::GenericOdeSolverPolicy::default()
        },
        ..RuntimePolicy::default()
    };
    assert_eq!(
        NoiseFloorStop::new(&ode, &RuntimePolicy::default(), -59.5).floor,
        0.0
    );
    let rtol = policy.generic_ode_solver.tolerances.rtol;

    let floor = NoiseFloorStop::new(&ode, &policy, -59.5).floor;
    assert!((floor - 10.0 * rtol * 59.5).abs() < 1e-18, "floor {floor}");
    assert_eq!(NoiseFloorStop::new(&analytical, &policy, -59.5).floor, 0.0);

    // The decrease Armijo predicts at this alpha is 4x the floor: still resolvable.
    let g_dot_p = -4.0 * floor / 0.5;
    let mut stop = NoiseFloorStop::new(&ode, &policy, -59.5);
    assert!(!stop.unresolvable(1, 0.5, g_dot_p), "resolvable decrease");
    // Halved four times it is half the floor: unresolvable, from the second trial on only.
    assert!(
        !stop.unresolvable(0, 0.0625, g_dot_p),
        "first trial is always evaluated"
    );
    assert!(stop.unresolvable(4, 0.0625, g_dot_p));
    assert!(stop.engaged());

    let mut errored = NoiseFloorStop::new(&ode, &policy, -59.5);
    errored.failed();
    assert!(
        !errored.unresolvable(4, 0.0625, g_dot_p),
        "an errored trial is not noise"
    );
    assert!(!errored.engaged());
    let mut non_finite = NoiseFloorStop::new(&ode, &policy, -59.5);
    non_finite.observe(f64::NAN);
    assert!(!non_finite.unresolvable(4, 0.0625, g_dot_p));

    let mut exact = NoiseFloorStop::new(&analytical, &policy, -59.5);
    assert!(
        !exact.unresolvable(20, 1e-12, g_dot_p),
        "no floor off generic_ode"
    );
    assert!(!exact.engaged());
}

/// Issue #268: a line search that accepted nothing ends the fit under the same gradient bound an
/// accepted step's plateau test is held to, and only when every trial was a resolved evaluation.
/// The benchmark stall had `|g| = 3.1e-4` against a bound of `1e-5 x 100`. Fails under: no rule
/// (the verdict then hangs on whether Armijo accepts an unresolvable step), a rule that drops the
/// gradient bound (the #114 false positive), and one that swallows an errored trial as a plateau.
#[test]
fn a_search_without_a_step_stops_only_under_the_plateau_gradient_bound() {
    use crate::line_search::LineSearchOutcome;
    let config = FitConfig::default();
    let bound = config.gradient_tolerance * config.plateau_gradient_multiplier;
    let outcome = |all_resolved: bool, at_noise_floor: bool| LineSearchOutcome::<()> {
        accepted: None,
        at_noise_floor,
        all_resolved,
    };

    assert!(outcome(true, false).stopped_without_step(&config, 3.1e-4));
    assert!(
        !outcome(true, false).stopped_without_step(&config, 2.0 * bound),
        "a failed search with a large gradient is a failure, not a plateau"
    );
    assert!(
        !outcome(false, false).stopped_without_step(&config, 3.1e-4),
        "an errored or non-finite trial keeps its explicit non-convergence"
    );
    assert!(
        outcome(false, true).stopped_without_step(&config, 1.0),
        "the generic_ode noise-floor stop is independent of the gradient bound"
    );
}
