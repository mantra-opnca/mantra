//! The dispatcher, backend resolution, thread invariance and explicit rejections.

use super::support::*;
use crate::*;
use mantra_model::load_model_package;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::MantraError;

/// Issue #52: fitting has no Π coordinates, so an occasion-level block is rejected explicitly
/// by every optimizer, including when an optimizer is called directly.
#[test]
fn fitting_rejects_occasion_level_random_effects() {
    let initial = load_model_package(include_bytes!(
        "../../../../fixtures/one_compartment_oral_iov_formulation.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let document = mantra_data::load_event_document(include_bytes!(
        "../../../../fixtures/one_compartment_oral_iov.events.json"
    ))
    .unwrap()
    .document;
    let population = mantra_data::compile_event_document(&document).unwrap();
    let policy = RuntimePolicy::default();
    let config = FitConfig::default();
    let is_rejection = |error: MantraError| matches!(&error, MantraError::Unsupported(message) if message.contains("fits single-level plans"));
    for optimizer in OptimizerKind::ALL {
        // The first-order recovery step optimizes another objective and returns a stage
        // result, not a marginal fit (issue #305; `tests/first_order_recovery.rs`).
        if !optimizer.fits_marginal_objective() {
            continue;
        }
        // A penalized fit needs coefficients to penalize (issue #368): `tests/group_lasso_catalog.rs`.
        if optimizer.is_penalized() {
            continue;
        }
        let error =
            fit_with_optimizer(optimizer, &initial, &population, &policy, &config).unwrap_err();
        assert!(
            matches!(&error, MantraError::Unsupported(m) if m.starts_with("fit_with_optimizer")),
            "{optimizer:?}: {error}"
        );
    }
    assert!(is_rejection(
        fit_euclidean(&initial, &population, &policy, &config).unwrap_err()
    ));
}

/// Issue #251: a tolerance the integrator cannot honour is an explicit error at the fit entry
/// point, before any solve, not a quietly wrong fit.
#[test]
fn fit_rejects_an_invalid_generic_ode_tolerance() {
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.tolerances.rtol = 0.0;
    let error = fit_with_optimizer(
        OptimizerKind::Lbfgs,
        &perturbed_initial_model(),
        &truth_population(),
        &policy,
        &FitConfig::default(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("rtol"), "{error}");
}

/// Issue #253: `Auto` resolves to the adjoint exactly where it was measured faster and is
/// supported, and an explicit choice is never overridden. Each negative row is a wrong
/// implementation this must fail under: always-adjoint breaks `rtr` (3.5-4x slower) and the
/// analytical kernels (not bitwise unchanged), always-closure never delivers the speedup.
#[test]
fn auto_gradient_backend_resolves_to_the_adjoint_only_where_it_is_faster() {
    use mantra_model::{EtaPredictorMode, LaplaceGradientBackend as B};
    let (ode, _) = generic_ode_fixture();
    let analytical = perturbed_initial_model();
    // The fixture is affine in its state, so its default backend is the matrix exponential, exact
    // to rounding like an analytical kernel (issue #139); the adjoint rule is for the integrator.
    let default = RuntimePolicy::default();
    let auto = RuntimePolicy {
        generic_ode_solver: mantra_model::GenericOdeSolverPolicy {
            backend: mantra_model::GenericOdeBackendChoice::Integrator,
            ..mantra_model::GenericOdeSolverPolicy::default()
        },
        ..RuntimePolicy::default()
    };
    assert_eq!(auto.laplace_gradient_backend, B::Auto);

    for kind in [
        OptimizerKind::Bfgs,
        OptimizerKind::Lbfgs,
        OptimizerKind::Rbfgs,
    ] {
        assert_eq!(
            resolve_gradient_backend(&ode, kind, &auto),
            B::ImplicitAdjoint,
            "{kind:?} on generic_ode"
        );
        assert_eq!(
            resolve_gradient_backend(&ode, kind, &default),
            B::FullImplicitClosure,
            "{kind:?} on a generic_ode the matrix exponential executes"
        );
        assert_eq!(
            resolve_gradient_backend(&analytical, kind, &auto),
            B::FullImplicitClosure,
            "{kind:?} on an analytical kernel"
        );
    }
    for kind in [
        OptimizerKind::Rtr,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Fisher,
        OptimizerKind::Euclidean,
        OptimizerKind::JointSimultaneous,
    ] {
        assert_eq!(
            resolve_gradient_backend(&ode, kind, &auto),
            B::FullImplicitClosure,
            "{kind:?} on generic_ode"
        );
    }
    // Issue #434: under the declared factored joint pass a gradient-only optimizer takes the
    // adjoint on an analytical kernel too; `rtr` keeps the closure.
    let factored = RuntimePolicy {
        execution: mantra_types::ExecutionPolicy {
            joint_pass: mantra_types::JointPassRealization::Factored,
            ..mantra_types::ExecutionPolicy::default()
        },
        ..RuntimePolicy::default()
    };
    for kind in [OptimizerKind::Bfgs, OptimizerKind::Lbfgs] {
        assert_eq!(
            resolve_gradient_backend(&analytical, kind, &factored),
            B::ImplicitAdjoint,
            "{kind:?} under the factored pass"
        );
    }
    assert_eq!(
        resolve_gradient_backend(&analytical, OptimizerKind::Rtr, &factored),
        B::FullImplicitClosure
    );
    let predictor = RuntimePolicy {
        eta_predictor: EtaPredictorMode::AcceptedStep,
        ..auto.clone()
    };
    assert_eq!(
        resolve_gradient_backend(&ode, OptimizerKind::Lbfgs, &predictor),
        B::FullImplicitClosure,
        "the predictor needs d(eta_hat)/d(theta), which the adjoint never forms"
    );
    for explicit in [B::FullImplicitClosure, B::ImplicitAdjoint] {
        let policy = RuntimePolicy {
            laplace_gradient_backend: explicit,
            ..RuntimePolicy::default()
        };
        for kind in [OptimizerKind::Lbfgs, OptimizerKind::Rtr] {
            assert_eq!(resolve_gradient_backend(&ode, kind, &policy), explicit);
            assert_eq!(
                resolve_gradient_backend(&analytical, kind, &policy),
                explicit
            );
        }
    }
}

/// Issue #253, end to end: the backend a default fit actually ran with is reported in the
/// result, and it matches the resolution table (adjoint for `lbfgs` on `generic_ode`, closure
/// for `rtr` and for an analytical model).
#[test]
fn fit_result_reports_the_resolved_gradient_backend() {
    use mantra_model::LaplaceGradientBackend as B;
    let (ode, ode_population) = generic_ode_fixture();
    let config = FitConfig {
        max_iterations: 2,
        ..FitConfig::default()
    };
    let integrated = RuntimePolicy {
        generic_ode_solver: mantra_model::GenericOdeSolverPolicy {
            backend: mantra_model::GenericOdeBackendChoice::Integrator,
            ..mantra_model::GenericOdeSolverPolicy::default()
        },
        ..RuntimePolicy::default()
    };
    let backend = |plan: &ExecutableModelPlan, population, kind| {
        fit_with_optimizer(kind, plan, population, &integrated, &config)
            .unwrap()
            .laplace_gradient_backend
    };
    assert_eq!(
        backend(&ode, &ode_population, OptimizerKind::Lbfgs),
        Some(B::ImplicitAdjoint)
    );
    // The same fixture on its own backend, the matrix exponential (issue #139).
    assert_eq!(
        fit_with_optimizer(
            OptimizerKind::Lbfgs,
            &ode,
            &ode_population,
            &RuntimePolicy::default(),
            &config
        )
        .unwrap()
        .laplace_gradient_backend,
        Some(B::FullImplicitClosure)
    );
    assert_eq!(
        backend(&ode, &ode_population, OptimizerKind::Rtr),
        Some(B::FullImplicitClosure)
    );
    assert_eq!(
        backend(
            &perturbed_initial_model(),
            &truth_population(),
            OptimizerKind::Lbfgs
        ),
        Some(B::FullImplicitClosure)
    );
}

/// Issue #152: `Rtr` now wires `ImplicitAdjoint` into a matrix-free `RtrHessianAction`
/// (`rtr.rs`'s `full_gradient_and_hessian_action`), so it is genuinely backend-switchable like
/// every other optimizer — `Rbfgs` already routed through `full_gradient`. Both must accept
/// `ImplicitAdjoint` without error (this replaces the former
/// `laplace_gradient_backend_implicit_adjoint_is_rejected_only_for_rtr`, which asserted the
/// opposite under issue #89's now-obsolete rejection).
#[test]
fn laplace_gradient_backend_implicit_adjoint_is_accepted_by_rtr_and_rbfgs() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let policy = RuntimePolicy {
        laplace_gradient_backend: mantra_model::LaplaceGradientBackend::ImplicitAdjoint,
        ..RuntimePolicy::default()
    };
    let config = FitConfig {
        max_iterations: 5,
        ..FitConfig::default()
    };

    fit_with_optimizer(OptimizerKind::Rtr, &initial, &population, &policy, &config)
        .expect("Rtr is backend-switchable and must accept implicit_adjoint (issue #152)");

    fit_with_optimizer(
        OptimizerKind::Rbfgs,
        &initial,
        &population,
        &policy,
        &config,
    )
    .expect("Rbfgs is backend-switchable and must accept implicit_adjoint");
}

#[test]
fn fit_with_optimizer_dispatches_all_variants() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations: 1,
        ..FitConfig::default()
    };

    for optimizer in OptimizerKind::ALL {
        // The first-order recovery step optimizes another objective and returns a stage
        // result, not a marginal fit (issue #305; `tests/first_order_recovery.rs`).
        if !optimizer.fits_marginal_objective() {
            continue;
        }
        // A penalized fit needs coefficients to penalize (issue #368): `tests/group_lasso_catalog.rs`.
        if optimizer.is_penalized() {
            continue;
        }
        let config = crate::global_search::probe_config(optimizer, &initial, &config);
        let res = fit_with_optimizer(optimizer, &initial, &population, &policy, &config);
        assert!(
            res.is_ok(),
            "optimizer {:?} failed to dispatch: {:?}",
            optimizer,
            res.err()
        );
    }
}

/// Issue #42: per-iteration evaluation counts are deterministic and independent of the rayon
/// thread count, and internally consistent (every accepted step needed a trial evaluation,
/// trials are a subset of objective evaluations, every direction needed a metric assembly).
#[test]
fn evaluation_counts_are_deterministic_and_thread_invariant() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let config = FitConfig {
        max_iterations: 3,
        ..FitConfig::default()
    };
    for optimizer in [
        OptimizerKind::Euclidean,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Bfgs,
        OptimizerKind::Rtr,
    ] {
        let run = |threads: usize| {
            let policy = RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            };
            fit_with_optimizer(optimizer, &initial, &population, &policy, &config).unwrap()
        };
        let (one, one_again, four) = (run(1), run(1), run(4));
        let counts =
            |r: &FitResult| -> Vec<_> { r.iterations.iter().map(|i| i.evaluations).collect() };
        assert_eq!(counts(&one), counts(&one_again), "{optimizer:?} repeat");
        assert_eq!(counts(&one), counts(&four), "{optimizer:?} 1 vs 4 threads");
        let total = |f: fn(&mantra_engine::eval_counts::EvalCounts) -> u64| {
            one.iterations
                .iter()
                .map(|i| f(&i.evaluations))
                .sum::<u64>()
        };
        let accepted = one.iterations.iter().filter(|i| i.step > 0.0).count() as u64;
        assert!(
            total(|c| c.trial) >= accepted,
            "{optimizer:?} trials < accepted steps"
        );
        assert!(
            total(|c| c.objective) >= total(|c| c.trial),
            "{optimizer:?} trial subset"
        );
        assert!(
            total(|c| c.gradient) >= 1,
            "{optimizer:?} no gradient counted"
        );
        if !matches!(optimizer, OptimizerKind::Bfgs) {
            assert!(total(|c| c.metric) >= 1, "{optimizer:?} no metric counted");
        }
    }
}

/// Issue #183 round 4: every optimizer must reach an `iov_lumped` model, not just `Rtr` and
/// `JointSimultaneous` (the only two rounds 2/3 actually exercised end to end). By code trace
/// every other variant already routes through the same masked-eta dispatch sites those two
/// rounds fixed, or never touches the guarded first-order-only path at all — this test is the
/// empirical confirmation, sibling of `fit_with_optimizer_dispatches_all_variants` above but
/// built against an `iov_lumped` fixture instead of the plain eta-only one.
#[test]
fn fit_with_optimizer_dispatches_all_variants_for_an_iov_lumped_model() {
    let initial = load_model_package(include_bytes!(
        "../../../../fixtures/one_compartment_oral_iov_lumped.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let document = mantra_data::load_event_document(include_bytes!(
        "../../../../fixtures/one_compartment_oral_iov_lumped.events.json"
    ))
    .unwrap()
    .document;
    let population = mantra_data::compile_event_document(&document).unwrap();
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations: 1,
        ..FitConfig::default()
    };

    for optimizer in OptimizerKind::ALL {
        // The first-order recovery step optimizes another objective and returns a stage
        // result, not a marginal fit (issue #305; `tests/first_order_recovery.rs`).
        if !optimizer.fits_marginal_objective() {
            continue;
        }
        // A penalized fit needs coefficients to penalize (issue #368): `tests/group_lasso_catalog.rs`.
        if optimizer.is_penalized() {
            continue;
        }
        let config = crate::global_search::probe_config(optimizer, &initial, &config);
        let res = fit_with_optimizer(optimizer, &initial, &population, &policy, &config);
        assert!(
            res.is_ok(),
            "optimizer {:?} failed to reach an iov_lumped model: {:?}",
            optimizer,
            res.err()
        );
    }
}

#[test]
fn fit_is_bitwise_identical_across_thread_counts() {
    let true_cl = 4.0;
    let true_v = 20.0;
    let true_sigma = 0.5;
    let etas = [
        (0.1, -0.05),
        (-0.08, 0.12),
        (0.05, 0.03),
        (-0.15, -0.02),
        (0.02, 0.09),
    ];
    let noise = [0.1, -0.2, 0.3, -0.1, 0.2];
    let population = synthetic_population(true_cl, true_v, &etas, true_sigma, &noise);
    let initial_model = iv_model(3.5, 22.0, [[0.05, 0.0], [0.0, 0.05]], 0.6);

    let config = FitConfig {
        max_iterations: 2,
        gradient_tolerance: 1e-4,
        objective_tolerance: 1e-4,
        initial_step: 1.0,
        ..FitConfig::default()
    };

    let policy_1 = RuntimePolicy {
        num_threads: Some(1),
        ..RuntimePolicy::default()
    };
    let policy_4 = RuntimePolicy {
        num_threads: Some(4),
        ..RuntimePolicy::default()
    };

    let fit_1 = fit_with_optimizer(
        OptimizerKind::NaturalGradient,
        &initial_model,
        &population,
        &policy_1,
        &config,
    )
    .unwrap();

    let fit_4 = fit_with_optimizer(
        OptimizerKind::NaturalGradient,
        &initial_model,
        &population,
        &policy_4,
        &config,
    )
    .unwrap();

    assert_eq!(fit_1.objective, fit_4.objective);
    assert_eq!(fit_1.converged, fit_4.converged);
    assert_eq!(fit_1.iterations.len(), fit_4.iterations.len());
    for (it_1, it_4) in fit_1.iterations.iter().zip(&fit_4.iterations) {
        assert_eq!(it_1.objective, it_4.objective);
        assert_eq!(it_1.gradient_norm, it_4.gradient_norm);
        assert_eq!(it_1.step, it_4.step);
    }
}

// ---- issue #185: one fit for every latent structure -------------------------------------------

fn compiled(
    model: &[u8],
    events: &[u8],
) -> (ExecutableModelPlan, mantra_data::SegmentedPopulation) {
    let plan = load_model_package(model)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document = mantra_data::load_event_document(events).unwrap().document;
    (
        plan,
        mantra_data::compile_event_document(&document).unwrap(),
    )
}

fn occasion_plan() -> (ExecutableModelPlan, mantra_data::SegmentedPopulation) {
    compiled(
        include_bytes!("../../../../fixtures/one_compartment_oral_iov_formulation.model.json"),
        include_bytes!("../../../../fixtures/one_compartment_oral_iov.events.json"),
    )
}

fn group_plan() -> (ExecutableModelPlan, mantra_data::SegmentedPopulation) {
    compiled(
        include_bytes!("../../../../fixtures/one_compartment_iv_bolus_group_only.model.json"),
        include_bytes!("../../../../fixtures/one_compartment_iv_bolus_group_iov.events.json"),
    )
}

fn group_occasion_plan() -> (ExecutableModelPlan, mantra_data::SegmentedPopulation) {
    compiled(
        include_bytes!("../../../../fixtures/one_compartment_iv_bolus_group_iov.model.json"),
        include_bytes!("../../../../fixtures/one_compartment_iv_bolus_group_iov.events.json"),
    )
}

fn group_chain_plan() -> (ExecutableModelPlan, mantra_data::SegmentedPopulation) {
    compiled(
        include_bytes!("../../../../validation/r_cli_parity/fixtures/group_chain.model.json"),
        include_bytes!("../../../../validation/r_cli_parity/fixtures/group_chain.events.json"),
    )
}

/// The same document: NaN (a not-computed shrinkage) is never equal to itself, so results are
/// compared as written.
fn same(left: &AnyFitResult, right: AnyFitResult) {
    assert_eq!(
        serde_json::to_string(left).unwrap(),
        serde_json::to_string(&right).unwrap()
    );
}

fn short_fit() -> FitConfig {
    FitConfig {
        max_iterations: 2,
        ..FitConfig::default()
    }
}

/// `fit_any` classifies each plan by its latent structure and runs that structure's fitter with
/// the configuration the removed `fit-occasion`, `fit-group` and `fit-group-occasion` ran it with:
/// the result is that fitter's own, bit for bit.
#[test]
fn fit_any_runs_each_structure_with_its_own_fitter() {
    let policy = RuntimePolicy::default();
    let config = short_fit();
    let settings = any_fit::LatentStructureSettings::default();

    let (plan, population) = occasion_plan();
    let any = fit_any(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &policy,
        &config,
        &settings,
    )
    .unwrap();
    let direct = occasion_fit::fit_trust_region_occasion(
        &plan,
        &population,
        &policy,
        &occasion_fit::OccasionFitConfig {
            fit: config.clone(),
            inner: occasion_fit::OccasionInnerTreatment::WarmStartWithPredictor,
            logdet_gradient:
                mantra_information::LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                    step: 1e-4,
                },
            metric_density: Default::default(),
        },
    )
    .unwrap();
    assert_eq!(any.latent_structure(), LatentStructure::Occasion);
    same(&any, AnyFitResult::from(direct));

    let (plan, population) = group_plan();
    let any = fit_any(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &policy,
        &config,
        &settings,
    )
    .unwrap();
    let direct = group_fit::fit_trust_region_group(
        &plan,
        &population,
        &policy,
        &group_fit::GroupFitConfig {
            fit: config.clone(),
            logdet_step: 1e-4,
        },
    )
    .unwrap();
    same(&any, AnyFitResult::from(direct));

    let (plan, population) = group_occasion_plan();
    let any = fit_any(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &policy,
        &config,
        &settings,
    )
    .unwrap();
    let direct = group_occasion_fit::fit_trust_region_group_occasion(
        &plan,
        &population,
        &policy,
        &group_occasion_fit::GroupOccasionFitConfig {
            fit: config.clone(),
            logdet_step: 1e-4,
        },
    )
    .unwrap();
    same(&any, AnyFitResult::from(direct));

    let (plan, population) = group_chain_plan();
    let any = fit_any(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &policy,
        &config,
        &settings,
    )
    .unwrap();
    let direct = group_chain_fit::fit_trust_region_group_chain(
        &plan,
        &population,
        &policy,
        &group_chain_fit::GroupChainFitConfig {
            fit: config.clone(),
            logdet_step: 1e-4,
        },
    )
    .unwrap();
    same(&any, AnyFitResult::from(direct));
}

/// Each structure is fitted by exactly the optimizers the catalog lists for it (issue #314): a
/// listed one resolves to the structure's fitter with that optimizer recorded, an unlisted one is
/// refused by name with the structure, a recovery stage is refused as a marginal fit even where it
/// lists the structure (it was routed to rtr's fitter before issue #314), and a direct call of a
/// single-level optimizer still refuses a structured plan.
#[test]
fn a_structure_is_fitted_by_exactly_the_optimizers_the_catalog_lists_for_it() {
    let policy = RuntimePolicy::default();
    let config = short_fit();
    let settings = any_fit::LatentStructureSettings::default();
    for (plan, population) in [
        occasion_plan(),
        group_plan(),
        group_occasion_plan(),
        group_chain_plan(),
    ] {
        let structure = mantra_engine::latent_structure(&plan, "test").unwrap();
        for optimizer in OptimizerKind::ALL {
            let resolved = AnyFitConfig::resolve(optimizer, &plan, &policy, &config, &settings);
            if !optimizer.fits_marginal_objective() {
                let error = resolved.unwrap_err();
                assert!(
                    matches!(&error, MantraError::Validation(m)
                        if m.contains(optimizer.name()) && m.contains("fit_stage")),
                    "{optimizer:?}: {error}"
                );
            } else if optimizer.spec().latent_structures.contains(&structure) {
                let resolved = resolved.unwrap();
                assert_eq!(resolved.optimizer(), optimizer);
                assert_eq!(resolved.latent_structure(), structure);
            } else {
                let error = resolved.unwrap_err();
                assert!(
                    matches!(&error, MantraError::Unsupported(m)
                        if m.contains(optimizer.name()) && m.contains(structure.name())),
                    "{optimizer:?}: {error}"
                );
            }
        }
        let error = fit_with_optimizer(OptimizerKind::Bfgs, &plan, &population, &policy, &config)
            .unwrap_err();
        assert!(
            matches!(&error, MantraError::Unsupported(m) if m.contains(structure.name())),
            "{error}"
        );
    }
}

/// The joint step's point on a structured plan is scored the same by the structure's own fitter and
/// by the single-level form the step ran on (issue #494). Fails under a replica written with the
/// wrong covariance, a shared effect counted once per member, or estimates restored to other
/// coordinates.
#[test]
fn a_structure_scores_the_joint_steps_point_as_its_single_level_form_does() {
    use crate::expectation_maximization::occasion_replicas::OccasionReplicas;
    let config = short_fit();
    let policy = RuntimePolicy::default();
    for (plan, population) in [
        occasion_plan(),
        group_plan(),
        group_occasion_plan(),
        group_chain_plan(),
    ] {
        let form = OccasionReplicas::of(&plan, &population, &policy, "test")
            .unwrap()
            .unwrap();
        let joint = crate::joint_simultaneous::fit_named(
            &plan,
            &form.plan,
            &form.population,
            &policy,
            &crate::dispatch::joint_simultaneous_production_config(config.clone()),
        )
        .unwrap();
        let fitted = fit_any(
            OptimizerKind::JointSimultaneous,
            &plan,
            &population,
            &policy,
            &config,
            &any_fit::LatentStructureSettings::default(),
        )
        .unwrap();
        let of_form = joint.marginal_objective_at_reconverged_modes;
        assert!(
            (fitted.objective() - of_form).abs() < 1e-7 * of_form.abs().max(1.0),
            "{:?}: {} against the form's {of_form}",
            fitted.latent_structure(),
            fitted.objective()
        );
    }
}

/// `fit_any` with each optimizer a structure lists runs that structure's fitter with it, bit for
/// bit what the structure's own entry point computes, and the result names the optimizer; a fit
/// is bitwise independent of the thread count (issue #314).
#[test]
fn every_listed_optimizer_runs_its_structures_fitter_bit_for_bit_at_any_thread_count() {
    let config = short_fit();
    let settings = any_fit::LatentStructureSettings::default();
    let at = |threads: usize| RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    for (plan, population) in [
        occasion_plan(),
        group_plan(),
        group_occasion_plan(),
        group_chain_plan(),
    ] {
        let structure = mantra_engine::latent_structure(&plan, "test").unwrap();
        for optimizer in OptimizerKind::ALL.into_iter().filter(|kind| {
            *kind != OptimizerKind::Rtr
                && kind.fits_marginal_objective()
                && !kind.is_population_search()
                // Needs a request over coefficients these fixtures do not have;
                // `tests/group_lasso_structured.rs` holds it to the same.
                && *kind != OptimizerKind::GroupLasso
                && kind.spec().latent_structures.contains(&structure)
        }) {
            let any = fit_any(optimizer, &plan, &population, &at(1), &config, &settings).unwrap();
            if optimizer == OptimizerKind::JointSimultaneous {
                // It steps the plan's single-level form, not the structure's own problem.
                let many =
                    fit_any(optimizer, &plan, &population, &at(4), &config, &settings).unwrap();
                assert_eq!(any.latent_structure(), structure);
                assert_eq!(
                    serde_json::to_string(&any).unwrap(),
                    serde_json::to_string(&many).unwrap()
                );
                continue;
            }
            let direct: AnyFitResult = match structure {
                LatentStructure::Occasion => occasion_fit::fit_occasion(
                    optimizer,
                    &plan,
                    &population,
                    &at(1),
                    &occasion_fit::OccasionFitConfig {
                        fit: config.clone(),
                        inner: occasion_fit::OccasionInnerTreatment::WarmStartWithPredictor,
                        logdet_gradient:
                            mantra_information::LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                                step: 1e-4,
                            },
                        metric_density: Default::default(),
                    },
                )
                .unwrap()
                .into(),
                LatentStructure::Group => group_fit::fit_group(
                    optimizer,
                    &plan,
                    &population,
                    &at(1),
                    &group_fit::GroupFitConfig {
                        fit: config.clone(),
                        logdet_step: 1e-4,
                    },
                )
                .unwrap()
                .into(),
                LatentStructure::GroupOccasion => group_occasion_fit::fit_group_occasion(
                    optimizer,
                    &plan,
                    &population,
                    &at(1),
                    &group_occasion_fit::GroupOccasionFitConfig {
                        fit: config.clone(),
                        logdet_step: 1e-4,
                    },
                )
                .unwrap()
                .into(),
                LatentStructure::GroupChain => group_chain_fit::fit_group_chain(
                    optimizer,
                    &plan,
                    &population,
                    &at(1),
                    &group_chain_fit::GroupChainFitConfig {
                        fit: config.clone(),
                        logdet_step: 1e-4,
                    },
                )
                .unwrap()
                .into(),
                LatentStructure::SingleLevel | LatentStructure::SegmentedOccasion => unreachable!(),
            };
            assert!(
                any.optimizer()
                    .starts_with(&format!("{}[", optimizer.name())),
                "{}",
                any.optimizer()
            );
            same(&any, direct);
            let four = fit_any(optimizer, &plan, &population, &at(4), &config, &settings).unwrap();
            same(&any, four);
        }
    }
}

/// What a structured fitter would not read is refused by name, never dropped: a structured
/// setting on a single-level plan, an inner treatment on a group plan, a fixed-effect metric on
/// an identity-metric fitter, and runtime knobs the structured closures never consult.
#[test]
fn a_request_the_structured_fitters_would_not_read_is_refused() {
    let policy = RuntimePolicy::default();
    let config = short_fit();
    let inner = any_fit::LatentStructureSettings {
        occasion_inner: Some(occasion_fit::OccasionInnerTreatment::ColdStart),
        ..Default::default()
    };
    let resolve = |plan: &ExecutableModelPlan,
                   policy: &RuntimePolicy,
                   config: &FitConfig,
                   settings: &any_fit::LatentStructureSettings| {
        AnyFitConfig::resolve(OptimizerKind::Rtr, plan, policy, config, settings).unwrap_err()
    };
    let single = load_model_package(include_bytes!(
        "../../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let error = resolve(&single, &policy, &config, &inner);
    assert!(
        error.to_string().contains("an occasion inner treatment"),
        "{error}"
    );
    assert!(error.to_string().contains("single-level"), "{error}");

    let (group, _) = group_plan();
    let error = resolve(&group, &policy, &config, &inner);
    assert!(
        error.to_string().contains("an occasion inner treatment"),
        "{error}"
    );
    let dense = any_fit::LatentStructureSettings {
        occasion_metric: Some(occasion_fit::OccasionMetricDensity::Dense),
        ..Default::default()
    };
    let error = resolve(&group, &policy, &config, &dense);
    assert!(
        error.to_string().contains("an occasion metric density"),
        "{error}"
    );
    // Issue #293: the exact log-determinant treatment is the occasion fitter's, and takes no
    // difference step.
    let exact = any_fit::LatentStructureSettings {
        occasion_logdet: Some(any_fit::OccasionLogdet::Exact),
        ..Default::default()
    };
    let error = resolve(&group, &policy, &config, &exact);
    assert!(
        error
            .to_string()
            .contains("an occasion log-determinant treatment"),
        "{error}"
    );
    let occasion = load_model_package(include_bytes!(
        "../../../../fixtures/one_compartment_oral_iov_formulation.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let error = resolve(
        &occasion,
        &policy,
        &config,
        &any_fit::LatentStructureSettings {
            logdet_step: Some(1e-3),
            ..exact
        },
    );
    assert!(
        error.to_string().contains("beside the exact treatment"),
        "{error}"
    );
    let resolved =
        AnyFitConfig::resolve(OptimizerKind::Rtr, &occasion, &policy, &config, &exact).unwrap();
    assert!(matches!(
        resolved,
        AnyFitConfig::Occasion { ref config, .. }
            if config.logdet_gradient == mantra_information::LogdetGradientCandidate::Exact
    ));
    let error = resolve(
        &group,
        &policy,
        &FitConfig {
            fixed_effect_metric: FixedEffectMetric::ConditionalGaussNewton,
            ..short_fit()
        },
        &Default::default(),
    );
    assert!(
        error.to_string().contains("a fixed-effect metric"),
        "{error}"
    );
    // Issue #314: rbfgs steps a group fit in the expected-information metric, whose fixed-effect
    // block it reads; bfgs steps in none.
    let conditional = FitConfig {
        fixed_effect_metric: FixedEffectMetric::ConditionalGaussNewton,
        ..short_fit()
    };
    assert!(AnyFitConfig::resolve(
        OptimizerKind::Rbfgs,
        &group,
        &policy,
        &conditional,
        &Default::default()
    )
    .is_ok());
    let error = AnyFitConfig::resolve(
        OptimizerKind::Bfgs,
        &group,
        &policy,
        &conditional,
        &Default::default(),
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("a fixed-effect metric") && error.to_string().contains("bfgs"),
        "{error}"
    );

    let (occasion, _) = occasion_plan();
    // Issue #314: an occasion fit that steps in no metric reads no metric density.
    let error = AnyFitConfig::resolve(OptimizerKind::Bfgs, &occasion, &policy, &config, &dense)
        .unwrap_err();
    assert!(
        error.to_string().contains("an occasion metric density"),
        "{error}"
    );
    assert!(AnyFitConfig::resolve(
        OptimizerKind::NaturalGradient,
        &occasion,
        &policy,
        &config,
        &dense
    )
    .is_ok());
    // The occasion fitter reads its inner treatment and its metric's fixed-effect block.
    assert!(AnyFitConfig::resolve(OptimizerKind::Rtr, &occasion, &policy, &config, &inner).is_ok());
    match AnyFitConfig::resolve(OptimizerKind::Rtr, &occasion, &policy, &config, &dense).unwrap() {
        AnyFitConfig::Occasion {
            config: resolved, ..
        } => assert_eq!(
            resolved.metric_density,
            occasion_fit::OccasionMetricDensity::Dense
        ),
        other => panic!("an occasion plan resolved to {other:?}"),
    }
    for (policy, named) in [
        (
            RuntimePolicy {
                eta_predictor: mantra_model::EtaPredictorMode::AcceptedStep,
                ..RuntimePolicy::default()
            },
            "the eta predictor-corrector",
        ),
        (
            RuntimePolicy {
                lanes: Some(4),
                ..RuntimePolicy::default()
            },
            "a lane count",
        ),
        (
            RuntimePolicy {
                capture_subject_failures: true,
                ..RuntimePolicy::default()
            },
            "capturing subject failures",
        ),
    ] {
        let error = resolve(&occasion, &policy, &config, &Default::default());
        assert!(error.to_string().contains(named), "{error}");
    }
}

/// The result is the fitter's own document with one more field, the tag a reader routes by; a
/// document written before the tag existed reads as a single-level fit.
#[test]
fn a_fit_result_is_tagged_by_its_structure_and_an_untagged_one_is_single_level() {
    let policy = RuntimePolicy::default();
    let (plan, population) = group_plan();
    let any = fit_any(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &policy,
        &short_fit(),
        &Default::default(),
    )
    .unwrap();
    let json = serde_json::to_value(&any).unwrap();
    assert_eq!(json["latent_structure"], "group");
    let plain = serde_json::to_value(match &any {
        AnyFitResult::Group(result) => result,
        _ => unreachable!(),
    })
    .unwrap();
    let mut without_tag = json.clone();
    without_tag
        .as_object_mut()
        .unwrap()
        .remove("latent_structure");
    assert_eq!(without_tag, plain);
    let bytes = serde_json::to_vec(&any).unwrap();
    same(&any, AnyFitResult::from_json(&bytes).unwrap());
    same(
        &any,
        serde_json::from_slice::<AnyFitResult>(&bytes).unwrap(),
    );

    let legacy = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../validation/basic/reports/simple_population_fit.json"),
    )
    .unwrap();
    let read = AnyFitResult::from_json(&legacy).unwrap();
    assert_eq!(read.latent_structure(), LatentStructure::SingleLevel);
    // A single-level fit is written tag first without a copy, as the enum writes it.
    let single = read.single_level().unwrap();
    assert_eq!(
        serde_json::to_string_pretty(&any_fit::tagged(single)).unwrap(),
        serde_json::to_string_pretty(&read).unwrap()
    );
    assert_eq!(
        read.objective(),
        serde_json::from_slice::<FitResult>(&legacy)
            .unwrap()
            .objective
    );
}

/// A request is read for the fit's structure, with a draw count and the dOFV check added where
/// asked, validated, and recorded under that structure's artifact kinds.
#[test]
fn an_uncertainty_request_is_read_for_each_structure() {
    for structure in LatentStructure::ALL {
        if structure == LatentStructure::SegmentedOccasion {
            // Issue #293: its uncertainty is its objective's observed Hessian; the request has
            // nothing to declare, and draws or the dOFV check are refused by name.
            let plain = AnyUncertaintyRequest::parse(structure, None, None, false).unwrap();
            assert_eq!(plain.latent_structure(), structure);
            assert_eq!(plain.report_kind(), "segmented_uncertainty_report");
            for (draws, d_ofv) in [(Some(9), false), (None, true)] {
                let error =
                    AnyUncertaintyRequest::parse(structure, None, draws, d_ofv).unwrap_err();
                assert!(error.to_string().contains("issue #293"), "{error}");
            }
            continue;
        }
        let plain = AnyUncertaintyRequest::parse(structure, None, None, false).unwrap();
        assert_eq!(plain.latent_structure(), structure);
        let json: serde_json::Value = serde_json::from_slice(&plain.to_pretty().unwrap()).unwrap();
        assert!(json["draws"].is_null(), "{structure:?}: {json}");
        let both = AnyUncertaintyRequest::parse(structure, None, Some(9), true).unwrap();
        let json: serde_json::Value = serde_json::from_slice(&both.to_pretty().unwrap()).unwrap();
        assert_eq!(json["draws"]["count"], 9, "{structure:?}");
        assert!(json["d_ofv"].is_object(), "{structure:?}");
        assert!(AnyUncertaintyRequest::parse(structure, None, Some(0), false).is_err());
        assert!(plain
            .request_kind()
            .ends_with("parameter_uncertainty_request"));
        assert!(plain
            .report_kind()
            .ends_with("parameter_uncertainty_report"));
        let unknown = serde_json::json!({"no_such_field": 1});
        assert!(AnyUncertaintyRequest::parse(structure, Some(unknown), None, false).is_err());
    }
}
