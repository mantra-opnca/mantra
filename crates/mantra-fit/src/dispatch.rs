//! The one entry point that runs any catalogued optimizer: resolves the gradient backend, checks
//! the policy against the optimizer's capabilities, and hands over to its fitter.

use crate::*;
use mantra_data::SegmentedPopulation;
use mantra_engine::contracted_adjoint::ExplicitAdjoint;
use mantra_model::{EtaPredictorMode, ExecutableModelPlan, LaplaceGradientBackend, RuntimePolicy};
use mantra_types::{OdeGradientRealization, Result};

/// The fixed `JointSimultaneousConfig` knobs `OptimizerKind::JointSimultaneous` ships with
/// (issue #21 round 6 decision, `validation/joint_simultaneous_step/README.md` §12): round 2's
/// established `TrustRegion`/`Secant`/`ConditionalModes`/`BlockJacobi`/`LaplaceAtCurrentEta`, plus
/// round 5's `PerSubjectSafeguard::Enabled` (measured zero-cost on every ladder tier in
/// `TrustRegion` mode, and the method's only mitigation for Tier 2's eta-runaway failure mode).
/// The full knob surface (including the disqualified `LevenbergMarquardt`/`JointPenalized`
/// choices) stays reachable only through the research harness
/// (`crates/mantra-fit/examples/calibration_ladder.rs`), never at this production entry point.
pub(crate) fn joint_simultaneous_production_config(
    fit: FitConfig,
) -> joint_simultaneous::JointSimultaneousConfig {
    joint_simultaneous::JointSimultaneousConfig {
        fit,
        merit: joint_simultaneous::SimultaneousMerit::LaplaceAtCurrentEta,
        eta_initialization: joint_simultaneous::EtaInitialization::ConditionalModes,
        logdet_curvature: joint_simultaneous::LogDetCurvature::Secant,
        step_control: joint_simultaneous::JointStepControl::TrustRegion,
        trust_region_metric: joint_simultaneous::TrustRegionMetric::BlockJacobi,
        per_subject_safeguard: joint_simultaneous::PerSubjectSafeguard::Enabled,
    }
}

/// The concrete gradient backend a fit runs with (issue #253). An explicit
/// `FullImplicitClosure`/`ImplicitAdjoint` is returned untouched; `Auto` becomes `ImplicitAdjoint`
/// exactly where it was measured faster and is supported (a `generic_ode` plan on its integrator
/// — not one the matrix exponential executes, issue #139 — under
/// `bfgs`/`lbfgs`/`rbfgs`, without `eta_predictor`, without a `population_mixture` — `rbfgs`
/// rejects the adjoint for one) and `FullImplicitClosure` everywhere else, so every other kernel
/// and optimizer — `rtr` above all, whose matrix-free Hessian action makes the adjoint 3.5-4x slower
/// — runs as it did before `Auto` existed. Under the factored joint pass (issue #434; `policy` is
/// read as it stands, its own `auto` already resolved, issue #476) the
/// same optimizers take the adjoint on every kernel the pass covers: contracted in the individual
/// values it was about 10% faster than the factored closure under `lbfgs` on the FeRx cases. A
/// direct-pass fit resolves as before.
pub fn resolve_gradient_backend(
    plan: &ExecutableModelPlan,
    optimizer: OptimizerKind,
    policy: &RuntimePolicy,
) -> LaplaceGradientBackend {
    if policy.laplace_gradient_backend != LaplaceGradientBackend::Auto {
        return policy.laplace_gradient_backend;
    }
    let gradient_only =
        optimizer.spec().auto_gradient_backend == AutoGradientBackend::AdjointOnGenericOde;
    // A plan with networks takes the adjoint under a gradient-only optimizer on every kernel: its
    // weights are what the full closure's jet grows with (issue #103).
    let networks = plan.has_network_weights();
    let factored = policy.execution.joint_pass == mantra_types::JointPassRealization::Factored;
    if gradient_only
        && (networks
            || factored
            || plan.is_numerically_integrated(policy.generic_ode_solver.backend))
        && plan.population_mixture.is_none()
        && policy.eta_predictor == EtaPredictorMode::Off
    {
        LaplaceGradientBackend::ImplicitAdjoint
    } else {
        LaplaceGradientBackend::FullImplicitClosure
    }
}

/// How the implicit-adjoint gradient of a plan with networks is computed (issue #103), recorded on
/// the fit; `None` for a plan without network weights, whose result is unchanged.
pub(crate) fn gradient_realization(
    plan: &ExecutableModelPlan,
    backend: LaplaceGradientBackend,
    ode_gradient: OdeGradientRealization,
) -> Result<Option<crate::result::GradientRealization>> {
    use crate::result::GradientRealization;
    if !plan.has_network_weights() {
        return Ok(None);
    }
    if ode_gradient == OdeGradientRealization::ContractedAdjoint {
        return Ok(Some(GradientRealization::ContractedAdjoint));
    }
    Ok(Some(match backend {
        LaplaceGradientBackend::ImplicitAdjoint => match plan.network_reduction()? {
            Ok(_) => GradientRealization::NetworkReverse,
            Err(_) => GradientRealization::NetworkForward,
        },
        LaplaceGradientBackend::FullImplicitClosure | LaplaceGradientBackend::Auto => {
            GradientRealization::FullClosure
        }
    }))
}

/// The virtual subjects the pathway-overlap check's expected score information averages over:
/// a null shows in every virtual subject's score, so a few suffice, and the seed is fixed so a
/// fit is reproducible. Both are recorded in the check.
pub const PATHWAY_OVERLAP_DRAWS: mantra_information::LaplaceDraws =
    mantra_information::LaplaceDraws {
        virtual_subjects: 8,
        seed: 20_261_024,
        run_id: None,
    };

/// `initial` bound to `population`'s declarations where it reads a covariate the population
/// declares as an event series, or carries FREM covariates (issues #60, #212): the plan a fit
/// runs on. A plan already bound is returned as it is.
pub(crate) fn bind_for_fit<'a>(
    initial: &'a ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Result<std::borrow::Cow<'a, ExecutableModelPlan>> {
    // A covariate the plan reads that the population declares as an event series is read as that
    // series only once the plan is bound to the declarations (issue #60). The CLI and the
    // uncertainty paths bind before they fit; a library caller that did not had the covariate
    // misread as time-invariant, and its fit failed far from the cause (found under issue #34).
    // Binding here makes the two the same; a plan already bound is not bound again.
    // A FREM plan's covariates (issue #212) are checked against the declarations the same way.
    // A section of categorical covariates alone (issue #302) records no unit scale to tell, and
    // is checked every time: the check reads only the declarations.
    let unbound_frem = initial.frem().is_some_and(|block| {
        block
            .covariates
            .iter()
            .any(|covariate| covariate.recorded_scale.is_none())
            || (block.covariates.is_empty() && block.categories.is_some())
    });
    if unbound_frem
        || initial.covariate_ids().iter().any(|id| {
            population.declarations.series(&id.0).is_some()
                && !initial.series_backed_covariates.contains_key(id)
        })
    {
        Ok(std::borrow::Cow::Owned(
            mantra_engine::covariates::bind_series_backed_covariates(
                initial.clone(),
                &population.declarations,
            )?,
        ))
    } else {
        Ok(std::borrow::Cow::Borrowed(initial))
    }
}

/// The optimizer that steps on the fit's derivatives: a population search's polish (none where it
/// declares none), and otherwise the optimizer itself.
pub(crate) fn derivative_reader(
    optimizer: OptimizerKind,
    config: &FitConfig,
) -> Option<OptimizerKind> {
    match optimizer {
        OptimizerKind::Gage
        | OptimizerKind::CmaEs
        | OptimizerKind::Multistart
        | OptimizerKind::Ess => config
            .global_search
            .as_deref()
            .and_then(|search| search.polish.as_ref())
            .map(|polish| polish.optimizer),
        OptimizerKind::NaturalGradient
        | OptimizerKind::Fisher
        | OptimizerKind::Euclidean
        | OptimizerKind::Bfgs
        | OptimizerKind::Lbfgs
        | OptimizerKind::Rbfgs
        | OptimizerKind::Rtr
        | OptimizerKind::JointSimultaneous
        | OptimizerKind::FullFisherRaoTrustRegion
        | OptimizerKind::IterativeTwoStage
        | OptimizerKind::Saem
        | OptimizerKind::ImportanceSampling
        | OptimizerKind::ImportanceEm
        | OptimizerKind::Variational
        | OptimizerKind::Nuts
        | OptimizerKind::MetropolisGibbs
        | OptimizerKind::Npag
        | OptimizerKind::GroupLasso => Some(optimizer),
    }
}

/// Refuses a declared adjoint ODE gradient (`OdeGradientRealization`) wherever it would not be read,
/// before anything runs. The checkpointed adjoint (issue #329, slice 5) is the gradient of a plan with no random effect, integrated by `bdf`, under an
/// optimizer that steps on a gradient alone, or a population search (which takes no gradient)
/// polished by one; the variational stage and `nuts` read it at given latent vectors, so with random effects too (issues #55, #480). The contracted adjoint (issue #455) is the `LaplaceContinuous` gradient of a
/// plan with random effects under the same optimizers, `rbfgs` and `rtr`. Every other fit, stage and structure would
/// ignore either.
pub fn refuse_ode_gradient_unless_read(
    optimizer: OptimizerKind,
    plan: &ExecutableModelPlan,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<()> {
    let entry_point = optimizer.spec().entry_point;
    if mantra_engine::ode_batch::is_installed() {
        match optimizer {
            OptimizerKind::Bfgs | OptimizerKind::Lbfgs => {
                refuse_installed_unless_batched(entry_point, plan, policy)?
            }
            // Under the declared contracted adjoint their gradient is the back end's too; under
            // the forward gradient, which a population search's polish also reads, their mode
            // searches alone are.
            OptimizerKind::Rbfgs | OptimizerKind::Rtr
                if policy.execution.ode_gradient == OdeGradientRealization::ContractedAdjoint =>
            {
                refuse_installed_unless_batched(entry_point, plan, policy)?
            }
            OptimizerKind::Rbfgs | OptimizerKind::Rtr => {
                mantra_engine::check_populations_together(plan, policy)?
            }
            // They read the forward gradient alone: their mode searches are the back end's.
            OptimizerKind::NaturalGradient | OptimizerKind::Fisher | OptimizerKind::Euclidean => {
                mantra_engine::check_populations_together(plan, policy)?
            }
            // Each asks its own batches where it has any, or searches no mode.
            OptimizerKind::JointSimultaneous
            | OptimizerKind::Gage
            | OptimizerKind::CmaEs
            | OptimizerKind::Multistart
            | OptimizerKind::Ess
            | OptimizerKind::GroupLasso
            | OptimizerKind::FullFisherRaoTrustRegion
            | OptimizerKind::IterativeTwoStage
            | OptimizerKind::Saem
            | OptimizerKind::ImportanceSampling
            | OptimizerKind::ImportanceEm
            | OptimizerKind::Variational
            | OptimizerKind::Nuts
            | OptimizerKind::MetropolisGibbs
            | OptimizerKind::Npag => {}
        }
    }
    if policy.execution.ode_gradient.is_forward() {
        return Ok(());
    }
    let reader = derivative_reader(optimizer, config);
    if policy.execution.ode_gradient == OdeGradientRealization::ContractedAdjoint {
        return refuse_contracted_adjoint(entry_point, optimizer, reader, plan, policy, config);
    }
    // The variational stage (issue #55) and the NUTS sampler (issue #480) read each subject's
    // joint gradient at given latent vectors, never a conditional mode's derivatives, so their
    // plans may declare random effects.
    let variational = matches!(
        reader,
        Some(OptimizerKind::Variational | OptimizerKind::Nuts)
    );
    if !variational && !matches!(reader, Some(OptimizerKind::Bfgs | OptimizerKind::Lbfgs)) {
        return Err(mantra_types::MantraError::Validation(format!(
            "{entry_point}: the checkpointed adjoint (`--ode-gradient checkpointed_adjoint`, issue \
             #329) gives a gradient and no curvature, so only bfgs and lbfgs, which step on a \
             gradient alone, the variational stage and nuts read it (a population search reads it in \
             a polish by one); {} \
             would ignore it",
            optimizer.name()
        )));
    }
    if !variational {
        mantra_information::checkpointed_adjoint::refuse_unless_fixed_effects(plan, entry_point)?;
    }
    refuse_checkpointed_adjoint_plan(entry_point, plan, policy)
}

/// A fit at an installed back end by an optimizer that reads the contracted adjoint (`bfgs`,
/// `lbfgs`, `rbfgs`, `rtr`; issue #480) runs its mode searches and its gradient's passes there,
/// so it is refused by name, before anything runs, where either has no batched form: the
/// gradient is the contracted adjoint's, declared, and the plan one whose searches and passes
/// the back end takes. A metric, and `rtr`'s Hessian, are this machine's threads' either way.
fn refuse_installed_unless_batched(
    entry_point: &str,
    plan: &ExecutableModelPlan,
    policy: &RuntimePolicy,
) -> Result<()> {
    if policy.execution.ode_gradient != OdeGradientRealization::ContractedAdjoint {
        return Err(mantra_types::MantraError::Unsupported(format!(
            "{entry_point}: at a device back end a Laplace fit's gradient is the contracted \
             adjoint's, which is declared: add `--ode-gradient contracted_adjoint` (the forward \
             gradient has no batched form)"
        )));
    }
    mantra_engine::check_populations_together(plan, policy)?;
    mantra_engine::contracted_adjoint::batch::effects::check(plan, policy.generic_ode_solver)
}

/// Refuses a plan or solver the checkpointed adjoint does not differentiate.
pub(crate) fn refuse_checkpointed_adjoint_plan(
    entry_point: &str,
    plan: &ExecutableModelPlan,
    policy: &RuntimePolicy,
) -> Result<()> {
    if ExplicitAdjoint::is_declared(policy.generic_ode_solver) {
        return match ExplicitAdjoint::refusal(plan, policy.generic_ode_solver) {
            Some(reason) => Err(mantra_types::MantraError::Unsupported(format!(
                "{entry_point}: the checkpointed adjoint (`--ode-gradient checkpointed_adjoint`) \
                 does not cover this plan on an explicit first-order stepper: {reason}; it does on \
                 `bdf`, or the forward sensitivities (`--ode-gradient forward`) do"
            ))),
            None => Ok(()),
        };
    }
    if !matches!(plan.kernel, mantra_model::CompiledComponent::GenericOde(_))
        || !plan.is_numerically_integrated(policy.generic_ode_solver.backend)
        || policy.generic_ode_solver.first_order != mantra_model::GenericOdeSolverMethod::Bdf
    {
        return Err(mantra_types::MantraError::Validation(format!(
            "{entry_point}: the checkpointed adjoint (`--ode-gradient checkpointed_adjoint`, issue \
             #329) differentiates a generic_ode integrated by bdf, tsit45_jet or vern7_jet at first \
             order; this plan is not solved so"
        )));
    }
    Ok(())
}

/// Whether this fit runs under the contracted adjoint `policy` asks for.
pub(crate) fn reads_the_contracted_adjoint(
    optimizer: OptimizerKind,
    plan: &ExecutableModelPlan,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> bool {
    let reader = derivative_reader(optimizer, config);
    refuse_contracted_adjoint("", optimizer, reader, plan, policy, config).is_ok()
}

fn refuse_contracted_adjoint(
    entry_point: &str,
    optimizer: OptimizerKind,
    reader: Option<OptimizerKind>,
    plan: &ExecutableModelPlan,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<()> {
    let refuse = |reason: String| {
        Err(mantra_types::MantraError::Unsupported(format!(
            "{entry_point}: {}",
            mantra_engine::contracted_adjoint::refused(&reason)
        )))
    };
    if !matches!(
        reader,
        Some(
            OptimizerKind::Bfgs | OptimizerKind::Lbfgs | OptimizerKind::Rbfgs | OptimizerKind::Rtr
        )
    ) {
        return refuse(format!(
            "only bfgs, lbfgs and rbfgs, which step on its gradient, and rtr, which steps on its Hessian \
             too, read it (a population search reads it in a polish by one); {} would ignore it",
            optimizer.name()
        ));
    }
    if crate::adaptive_closure::NonLaplace::of(config.marginal_approximation).is_some() {
        return refuse("the objective is not LaplaceContinuous".into());
    }
    if policy.laplace_gradient_backend == LaplaceGradientBackend::FullImplicitClosure
        || policy.eta_predictor != EtaPredictorMode::Off
    {
        return refuse(
            "the full implicit closure, or the eta predictor that reads it, is asked for".into(),
        );
    }
    if policy.execution.joint_pass == mantra_types::JointPassRealization::Factored {
        return refuse("the factored joint pass is asked for, which it would not take".into());
    }
    match mantra_engine::contracted_adjoint::refusal(plan, policy.generic_ode_solver) {
        Some(reason) => refuse(reason),
        None => Ok(()),
    }
}

/// Dispatches to the chosen population optimizer algorithm. Where the policy leaves the ODE solver
/// to the fit (issue #476) and this is a fit that may choose one, the whole fit runs on the one it
/// chooses, or again from its start on the declared one (`crate::ode_solver`).
pub fn fit_with_optimizer(
    optimizer: OptimizerKind,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    if policy.execution.ode_solver == mantra_types::OdeSolverChoice::PerFit
        && crate::ode_solver::may_choose(optimizer, initial, policy, config)
    {
        // A plan the data do not bind to is refused by the fit itself, by its own words.
        if let Ok(bound) = bind_for_fit(initial, population) {
            let (mut fit, record) = crate::ode_solver::run_on_one_solver(
                &bound,
                population,
                policy,
                |policy| reads_the_contracted_adjoint(optimizer, &bound, policy, config),
                |policy| fit_on_the_policys_solver(optimizer, initial, population, policy, config),
            )?;
            fit.ode_solver = Some(Box::new(record));
            return Ok(fit);
        }
    }
    fit_on_the_policys_solver(optimizer, initial, population, policy, config)
}

/// [`fit_with_optimizer`] on the solver `policy` holds.
fn fit_on_the_policys_solver(
    optimizer: OptimizerKind,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    policy.generic_ode_solver.tolerances.validate()?;
    refuse_ode_gradient_unless_read(optimizer, initial, policy, config)?;
    if !optimizer.fits_marginal_objective() {
        let objective = if optimizer == OptimizerKind::IterativeTwoStage {
            ("runs the IterativeTwoStageGaussian stage", "#307")
        } else if optimizer == OptimizerKind::Saem {
            ("runs the StochasticApproximationEm stage", "#54")
        } else if optimizer == OptimizerKind::ImportanceSampling {
            ("runs the ImportanceSamplingContinuous evaluation", "#54")
        } else if optimizer == OptimizerKind::ImportanceEm {
            ("runs the ImportanceSamplingEm stage", "#304")
        } else if optimizer == OptimizerKind::Variational {
            ("runs the GaussianVariationalBound stage", "#55")
        } else if matches!(
            optimizer,
            OptimizerKind::Nuts | OptimizerKind::MetropolisGibbs
        ) {
            ("samples the BayesianJointContinuous posterior", "#304")
        } else if optimizer == OptimizerKind::Npag {
            (
                "estimates the DiscreteMixingContinuous support distribution",
                "#304",
            )
        } else {
            (
                "optimizes the FirstOrderGaussianContinuous objective",
                "#305",
            )
        };
        return Err(mantra_types::MantraError::Validation(format!(
            "{} {}, whose result is a stage result and not a marginal fit: run it through \
             mantra_fit::{} or mantra_fit::stage::fit_stage (issue {})",
            optimizer.name(),
            objective.0,
            optimizer.spec().entry_point,
            objective.1
        )));
    }
    crate::first_order::validate_population_objective(optimizer, config)?;
    // Issue #401: the subjects of a delayed entry are marked with the declared law once, and
    // everything below, a polish fit included, reads the marked population.
    if let Some(under) = crate::entry_selection::apply(optimizer, initial, population, config)? {
        let mut fit = fit_with_optimizer(optimizer, initial, &under.scored, policy, &under.config)?;
        if fit.entry_law.is_none() {
            fit.entry_law = Some(crate::entry_selection::unselected_record(
                under.law,
                &fit.population_evaluation.objective_name,
            ));
        }
        return Ok(fit);
    }
    crate::model_events_support::check_model_events_fit_on(
        optimizer,
        initial,
        config,
        "mantra fit",
    )?;
    let bound = bind_for_fit(initial, population)?;
    let initial = bound.as_ref();
    // Issue #494: a plan with effects held at zero is fitted without them. The population
    // searches score such a plan through the engine's mask, and their polish comes back here.
    if !matches!(
        optimizer,
        OptimizerKind::Gage | OptimizerKind::CmaEs | OptimizerKind::Multistart | OptimizerKind::Ess
    ) {
        if let Some(held) = crate::held_zero_form::HeldAtZero::of(initial, config)? {
            return held.fit(fit_with_optimizer(
                optimizer,
                held.plan(),
                population,
                policy,
                &held.config,
            )?);
        }
    }
    // Issue #81 axis 3 phase 4b: relaxed to the narrower guard so `OptimizerKind::Rtr`'s default
    // path (the only one with real Subject-level-binding support) can reach it; every other
    // optimizer keeps its own independent blanket guard below, so a non-`Rtr` choice still fails
    // by name rather than silently fitting against a wrong objective.
    crate::catalog::validate_plan_structure(initial, "fit_with_optimizer")?;
    if initial.frem().is_some() {
        // Issue #212: the joint step's blocks hold the response effects alone, and the adaptive
        // Gauss-Hermite grid has no covariate term; both would fit the response model only.
        if optimizer == OptimizerKind::JointSimultaneous {
            return Err(mantra_types::MantraError::Unsupported(
                "the joint_simultaneous optimizer does not support FREM covariates (issue \
                 #212): its joint blocks carry the response effects alone; use rtr (the \
                 default) or another single-level optimizer"
                    .into(),
            ));
        }
        if crate::adaptive_closure::NonLaplace::of(config.marginal_approximation).is_some() {
            return Err(mantra_types::MantraError::Unsupported(format!(
                "{} does not support FREM covariates (issue #212); a FREM fit uses \
                 LaplaceContinuous",
                config.marginal_approximation.objective_name()
            )));
        }
    }
    // Issue #175: every `OptimizerKind` is now wired for `population_mixture` fitting, under
    // both `MixtureWeights::Fixed` and `Fit` — `JointSimultaneous`'s own weight-simplex hub
    // block is `combine_mixture_classes_with_weight_block`'s own doc comment
    // (`crates/mantra-fit/src/joint_simultaneous.rs`); the other seven support the default
    // `FullImplicitClosure`/`eta_predictor::Off` policy combination with either weight kind
    // (each of their own entry points rejects the rest). The blanket
    // `reject_population_mixture_for_fitting` this used to call for `JointSimultaneous` has no
    // remaining callers reaching it through this function.
    // Issues #199/#210: held-nonzero structural/residual/Omega/Pi parameters are supported end to
    // end for every `OptimizerKind` below, including `JointSimultaneous` (routing through the
    // free-coordinate-aware exact closure in `mantra-information`); a held-zero Omega group, and
    // the narrower combinations the closure extension didn't reach (the `ImplicitAdjoint` +
    // matrix-free Hessian backend, and a plan whose likelihood needs the Monte Carlo information
    // metric), each reject explicitly at their own entry point instead of a single blanket check
    // here.
    // Issue #476: the joint pass first, which the gradient backend's own choice reads. A search
    // is handed the caller's policy, and its polish resolves both for itself by the same rule.
    let caller_policy = policy;
    let policy = &crate::joint_pass::with_joint_pass(
        policy,
        crate::joint_pass::resolve_joint_pass(optimizer, initial, population, policy, config),
    );
    let resolved_backend = if crate::adaptive_closure::NonLaplace::of(config.marginal_approximation)
        .is_some()
        && policy.laplace_gradient_backend == LaplaceGradientBackend::Auto
    {
        // A non-Laplace approximation's gradient is its own full closure (the adaptive node map,
        // issue #252; the expected-curvature term, issue #222).
        LaplaceGradientBackend::FullImplicitClosure
    } else {
        resolve_gradient_backend(initial, optimizer, policy)
    };
    let realization =
        gradient_realization(initial, resolved_backend, policy.execution.ode_gradient)?;
    let resolved_policy = RuntimePolicy {
        laplace_gradient_backend: resolved_backend,
        ..policy.clone()
    };
    let policy = &resolved_policy;
    // A lane count with no lane pass is refused here, whether or not this optimizer has a pass
    // to offer.
    let lanes = mantra_engine::lane_passes::requested(policy)?;
    // A plan the factored joint pass does not cover is refused before any evaluation, not at
    // its first subject, where a captured failure would hold it (issue #434).
    if !policy.execution.joint_pass.is_direct() {
        if let Some(reason) =
            mantra_engine::factored_joint::refusal(initial, policy.generic_ode_solver)
        {
            return Err(mantra_engine::factored_joint::refused(&reason));
        }
    }
    validate_eta_predictor_policy(optimizer, policy)?;
    validate_rtr_curvature_policy(optimizer, initial, policy)?;
    config.validate_for(optimizer.spec().family, optimizer.spec().entry_point)?;
    config.conditional_hessian_flag_below()?;
    crate::marginal_approximation::validate_marginal_approximation(
        optimizer, initial, policy, config,
    )?;
    let run_marginal_optimizer = || match optimizer {
        OptimizerKind::NaturalGradient => fit_natural_gradient(initial, population, policy, config),
        OptimizerKind::Fisher => fit_fisher(initial, population, policy, config),
        OptimizerKind::Euclidean => fit_euclidean(initial, population, policy, config),
        OptimizerKind::Bfgs => fit_bfgs(initial, population, policy, config),
        OptimizerKind::Lbfgs => fit_lbfgs(initial, population, policy, config),
        OptimizerKind::Rbfgs => fit_rbfgs(initial, population, policy, config),
        OptimizerKind::Rtr => fit_rtr(initial, population, policy, config),
        OptimizerKind::JointSimultaneous => {
            let joint_config = joint_simultaneous_production_config(config.clone());
            let result = joint_simultaneous::fit_joint_simultaneous_experimental(
                initial,
                population,
                policy,
                &joint_config,
            )?;
            let mut fit = result.fit;
            fit.optimizer = result.optimizer;
            fit.metric = result.metric;
            // The merit's iterations are no values of the declared objective: the path is the
            // declared objective at the start and at the reported point (issue #225).
            crate::objective_trace::close_without_steps(
                crate::objective_trace::initial_point_of(initial, population, policy, config),
                &mut fit,
                crate::objective_trace::TraceKind::JointMerit,
            );
            Ok(fit)
        }
        OptimizerKind::Gage
        | OptimizerKind::CmaEs
        | OptimizerKind::Multistart
        | OptimizerKind::Ess => crate::global_search::run(
            optimizer,
            initial,
            population,
            caller_policy,
            policy,
            config,
        ),
        OptimizerKind::GroupLasso => {
            crate::group_lasso::catalog::fit(initial, population, policy, config)
        }
        OptimizerKind::FullFisherRaoTrustRegion
        | OptimizerKind::IterativeTwoStage
        | OptimizerKind::Saem
        | OptimizerKind::ImportanceSampling
        | OptimizerKind::ImportanceEm
        | OptimizerKind::Variational
        | OptimizerKind::Nuts
        | OptimizerKind::MetropolisGibbs
        | OptimizerKind::Npag => {
            unreachable!("refused at the top of fit_with_optimizer")
        }
    };
    // Issue #382: a plan with no estimated coordinate (every parameter held) is one evaluation of
    // its objective under every optimizer that steps a marginal fit; a population search and the
    // group LASSO refuse it by their own names (they search or penalize named coordinates).
    let nothing_to_estimate = crate::no_estimated_coordinate::estimates_no_coordinate(initial)
        && !matches!(
            optimizer,
            OptimizerKind::Gage
                | OptimizerKind::CmaEs
                | OptimizerKind::Multistart
                | OptimizerKind::Ess
                | OptimizerKind::GroupLasso
        );
    let run_optimizer = || {
        if nothing_to_estimate {
            return crate::no_estimated_coordinate::evaluate_as_fit(
                optimizer, initial, population, policy, config,
            );
        }
        run_marginal_optimizer()
    };

    // Counters are per thread and `pool.install` may hop threads: reset inside the closure that
    // actually runs the fit.
    let run = || {
        // Issue #212: a trajectory declaring both a structural and a covariance pathway is fitted
        // only where the two are identifiable apart, checked at the starting point; a null
        // refuses the fit by name.
        let overlap = mantra_information::pathway_overlap(
            initial,
            population,
            &PATHWAY_OVERLAP_DRAWS,
            "the fit's starting point",
            policy,
        );
        if let Some(refusal) = overlap
            .as_ref()
            .and_then(mantra_information::pathway_overlap_refusal)
        {
            return Err(refusal);
        }
        mantra_engine::eval_counts::reset();
        run_optimizer().and_then(|mut fit| {
            if let Some(check) = &overlap {
                for trajectory in check.trajectories.iter().filter(|t| {
                    t.outcome == mantra_information::PathwayOverlapOutcome::Indeterminate
                }) {
                    fit.boundary_diagnostics.push(format!(
                        "pathway_overlap: whether trajectory {}'s structural and covariance \
                         pathways are identifiable apart was not decided: {}",
                        trajectory.covariate.0,
                        trajectory.reason.as_deref().unwrap_or("no reason recorded")
                    ));
                }
            }
            fit.pathway_overlap = overlap.clone();
            fit.laplace_gradient_backend = Some(resolved_backend);
            fit.gradient_realization = realization;
            fit.lanes = crate::result::LaneUse::over(lanes, &fit.iterations);
            // Issue #177: so is a declared alternating schedule.
            if let Some(schedule) = config.block_schedule {
                fit.optimizer = format!("{}[schedule={}]", fit.optimizer, schedule.label());
            }
            // Issue #413: a declared step other than rtr's own is named with the optimizer.
            if let crate::TrustRegionStep::Conventional(request) = &config.trust_region_step {
                fit.optimizer = format!(
                    "{}[trust_region={}]",
                    fit.optimizer,
                    config.trust_region_step.label()
                );
                fit.boundary_diagnostics.extend(
                    crate::conventional_trust_region::plan_declared_bound_diagnostics(
                        mantra_engine::LatentStructure::SingleLevel,
                        initial,
                        &fit.model,
                        request,
                    )?,
                );
            }
            fit.execution = (!policy.execution.is_default()).then(|| policy.execution.provenance());
            Ok(fit)
        })
    };
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, run)?
}
