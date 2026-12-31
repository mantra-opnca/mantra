//! One fit for every latent structure (issue #185): a plan whose random effects sit at the
//! subject level only is fitted by the catalogued optimizer asked for, and a plan with an
//! occasion level, a group level, a chain of group tiers or a group level with occasions by that
//! structure's fitter, stepped by the optimizer asked for where the structure lists it
//! (`OptimizerSpec::latent_structures`, issue #314): `rtr`'s trust region, a line-search optimizer
//! (`structured_line_search.rs`) or a population search (`global_search`). The structure is read
//! from the plan (`mantra_engine::latent_structure`), never declared by the caller.
//!
//! Each fitter keeps its own result type: [`AnyFitResult`] holds whichever one ran, serialized
//! as that result with one more field, `latent_structure`, the tag a reader routes by.

use crate::group_chain_fit::{fit_group_chain, GroupChainFitConfig, GroupChainFitResult};
use crate::group_chain_uncertainty::{
    estimate_group_chain_parameter_uncertainty, GroupChainParameterUncertaintyRequest,
};
use crate::group_fit::{fit_group, GroupFitConfig, GroupFitResult};
use crate::group_occasion_fit::{
    fit_group_occasion, GroupOccasionFitConfig, GroupOccasionFitResult,
};
use crate::occasion_fit::{
    fit_occasion, OccasionFitConfig, OccasionFitResult, OccasionInnerTreatment,
    OccasionMetricDensity,
};
use crate::population_prior::PopulationPriorRecord;
use crate::{
    estimate_group_occasion_parameter_uncertainty, estimate_group_parameter_uncertainty,
    estimate_occasion_parameter_uncertainty, estimate_parameter_uncertainty, fit_with_optimizer,
    ConditionalHessianAudit, FitConfig, FitIteration, FitResult,
    GroupOccasionParameterUncertaintyRequest, GroupParameterUncertaintyRequest,
    OccasionParameterUncertaintyRequest, OptimizerKind, ParameterUncertaintyRequest,
};
use mantra_data::SegmentedPopulation;
pub use mantra_engine::LatentStructure;
use mantra_model::{
    held::HeldParameterRequest, ExecutableModelPlan, ModelPackage, RuntimePolicy, ScientificModel,
};
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

/// The log-determinant finite-difference step every structured fitter takes unless the caller
/// asks for another (`--logdet-finite-difference-step`).
pub const DEFAULT_LOGDET_STEP: f64 = 1e-4;

/// What a structured fit is asked beyond the shared [`FitConfig`]: the occasion fitter's inner
/// treatment and metric density, and every structured fitter's log-determinant step. `None` is the fitter's default;
/// a value given for a structure that does not read it is refused by name, never dropped.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LatentStructureSettings {
    /// The occasion fitter's inner treatment of each subject's mode search; default
    /// [`OccasionInnerTreatment::WarmStartWithPredictor`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occasion_inner: Option<OccasionInnerTreatment>,
    /// The occasion fitter's metric density; default [`OccasionMetricDensity::BlockDiagonal`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occasion_metric: Option<OccasionMetricDensity>,
    /// The central finite-difference step of the Laplace log-determinant's gradient; default
    /// [`DEFAULT_LOGDET_STEP`]. The occasion fitter differences along the mode's linearized path
    /// (`LinearizedModeCentralFiniteDifference`, issue #257).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logdet_step: Option<f64>,
    /// How the occasion fitter obtains the Laplace log-determinant's gradient and curvature
    /// (issue #293, gate G1); default [`OccasionLogdet::LinearizedFiniteDifference`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occasion_logdet: Option<OccasionLogdet>,
}

/// The occasion fitter's log-determinant treatment (issue #293). Opt-in at gate G1: the default
/// stays the finite difference along the mode's linearized path with a secant curvature.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OccasionLogdet {
    /// `LinearizedModeCentralFiniteDifference` for the gradient, a symmetric-rank-one secant for
    /// the curvature (issue #257).
    LinearizedFiniteDifference,
    /// The exact gradient and Hessian (`LogdetGradientCandidate::Exact`,
    /// `validation/occasion_exact_closure`): for few occasions; refused by name where the exact
    /// closure does not cover the plan.
    Exact,
}

impl OccasionLogdet {
    /// The name a command line uses.
    pub fn name(self) -> &'static str {
        match self {
            Self::LinearizedFiniteDifference => "linearized-finite-difference",
            Self::Exact => "exact",
        }
    }
}

impl LatentStructureSettings {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// A fit request resolved against its plan: the optimizer and configuration of a single-level
/// fit, or the configuration of the structured fitter that runs it. Its configuration is what a
/// run bundle records (`AnyFitConfig::configuration_pretty`).
#[derive(Debug, Clone, PartialEq)]
pub enum AnyFitConfig {
    SingleLevel {
        optimizer: OptimizerKind,
        config: FitConfig,
    },
    /// An occasion-level plan, fitted by `optimizer` (issue #314; `rtr` until then).
    Occasion {
        optimizer: OptimizerKind,
        config: OccasionFitConfig,
    },
    Group {
        optimizer: OptimizerKind,
        config: GroupFitConfig,
    },
    GroupChain {
        optimizer: OptimizerKind,
        config: GroupChainFitConfig,
    },
    GroupOccasion {
        optimizer: OptimizerKind,
        config: GroupOccasionFitConfig,
    },
    /// A plan with an inferred occasion process (issue #293), fitted by `rtr` under its
    /// segmentation request.
    SegmentedOccasion {
        optimizer: OptimizerKind,
        config: crate::segmented_fit::SegmentedFitConfig,
    },
}

impl AnyFitConfig {
    /// Classifies `plan` and checks the request against the fitter of its structure, refusing by
    /// name whatever that fitter would not read.
    pub fn resolve(
        optimizer: OptimizerKind,
        plan: &ExecutableModelPlan,
        policy: &RuntimePolicy,
        config: &FitConfig,
        settings: &LatentStructureSettings,
    ) -> Result<Self> {
        let structure = mantra_engine::latent_structure(plan, "mantra fit")?;
        if structure == LatentStructure::SegmentedOccasion {
            return resolve_segmented(optimizer, config, settings);
        }
        if config.segmentation.is_some() {
            return Err(MantraError::Validation(format!(
                "a segmentation request is read only by the fit of a plan with an \
                 inferred_occasion block, and this plan is {} (issue #293)",
                structure.name()
            )));
        }
        crate::model_events_support::check_model_events_fit(optimizer, plan, config)?;
        if structure == LatentStructure::SingleLevel {
            if !settings.is_default() {
                return Err(MantraError::Validation(format!(
                    "{} is read only by the fit of an occasion- or group-level plan; this plan's \
                     random effects are single-level (issue #185)",
                    settings_named(settings).join(" and ")
                )));
            }
            return Ok(Self::SingleLevel {
                optimizer,
                config: config.clone(),
            });
        }
        if !optimizer.fits_marginal_objective() {
            // Issue #314: a recovery stage that lists a structure is run as a stage, never as
            // that structure's marginal fit.
            return Err(MantraError::Validation(format!(
                "{} {}, whose result is a stage result and not a marginal fit: run it through \
                 mantra_fit::stage::fit_stage (`mantra fit-pipeline`) (issue #314)",
                optimizer.name(),
                match optimizer.spec().objective {
                    crate::ObjectiveSupport::IterativeTwoStageGaussian => {
                        "runs the IterativeTwoStageGaussian stage"
                    }
                    crate::ObjectiveSupport::StochasticApproximationEm => {
                        "runs the StochasticApproximationEm stage"
                    }
                    crate::ObjectiveSupport::ImportanceSamplingContinuous => {
                        "runs the ImportanceSamplingContinuous evaluation"
                    }
                    crate::ObjectiveSupport::ImportanceSamplingEm => {
                        "runs the ImportanceSamplingEm stage"
                    }
                    crate::ObjectiveSupport::GaussianVariationalBound => {
                        "runs the GaussianVariationalBound stage"
                    }
                    crate::ObjectiveSupport::BayesianJointContinuous => {
                        "samples the BayesianJointContinuous posterior"
                    }
                    _ => "optimizes the FirstOrderGaussianContinuous objective",
                }
            )));
        }
        if !optimizer.spec().latent_structures.contains(&structure) {
            return Err(crate::structured_line_search::structure_refusal(
                optimizer, structure,
            ));
        }
        validate_structured_request(structure, optimizer, plan, policy, config, settings)?;
        let fit = config.clone();
        let logdet_step = settings.logdet_step.unwrap_or(DEFAULT_LOGDET_STEP);
        if !(logdet_step.is_finite() && logdet_step > 0.0) {
            return Err(MantraError::Validation(format!(
                "the log-determinant finite-difference step must be finite and positive, got \
                 {logdet_step}"
            )));
        }
        Ok(match structure {
            LatentStructure::SingleLevel => unreachable!("handled above"),
            LatentStructure::SegmentedOccasion => unreachable!("refused above"),
            LatentStructure::Occasion => Self::Occasion {
                optimizer,
                config: OccasionFitConfig {
                    fit,
                    inner: settings
                        .occasion_inner
                        .unwrap_or(OccasionInnerTreatment::WarmStartWithPredictor),
                    logdet_gradient: match settings.occasion_logdet {
                        Some(OccasionLogdet::Exact) => {
                            mantra_information::LogdetGradientCandidate::Exact
                        }
                        Some(OccasionLogdet::LinearizedFiniteDifference) | None => {
                            mantra_information::LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                                step: logdet_step,
                            }
                        }
                    },
                    metric_density: settings.occasion_metric.unwrap_or_default(),
                },
            },
            LatentStructure::Group => Self::Group {
                optimizer,
                config: GroupFitConfig { fit, logdet_step },
            },
            LatentStructure::GroupChain => Self::GroupChain {
                optimizer,
                config: GroupChainFitConfig { fit, logdet_step },
            },
            LatentStructure::GroupOccasion => Self::GroupOccasion {
                optimizer,
                config: GroupOccasionFitConfig { fit, logdet_step },
            },
        })
    }

    pub fn latent_structure(&self) -> LatentStructure {
        match self {
            Self::SingleLevel { .. } => LatentStructure::SingleLevel,
            Self::Occasion { .. } => LatentStructure::Occasion,
            Self::Group { .. } => LatentStructure::Group,
            Self::GroupChain { .. } => LatentStructure::GroupChain,
            Self::GroupOccasion { .. } => LatentStructure::GroupOccasion,
            Self::SegmentedOccasion { .. } => LatentStructure::SegmentedOccasion,
        }
    }

    /// The optimizer the fit runs.
    pub fn optimizer(&self) -> OptimizerKind {
        match self {
            Self::SingleLevel { optimizer, .. }
            | Self::Occasion { optimizer, .. }
            | Self::Group { optimizer, .. }
            | Self::GroupChain { optimizer, .. }
            | Self::GroupOccasion { optimizer, .. }
            | Self::SegmentedOccasion { optimizer, .. } => *optimizer,
        }
    }

    /// The shared configuration every fitter reads.
    pub fn fit_config(&self) -> &FitConfig {
        match self {
            Self::SingleLevel { config, .. } => config,
            Self::Occasion { config, .. } => &config.fit,
            Self::Group { config, .. } => &config.fit,
            Self::GroupChain { config, .. } => &config.fit,
            Self::GroupOccasion { config, .. } => &config.fit,
            Self::SegmentedOccasion { config, .. } => &config.fit,
        }
    }

    /// This structured request with `optimizer` and `fit` in place of its own, every structured
    /// setting kept: a population search's polish fit (issue #314). The polish optimizer was
    /// resolved against the plan when the search was.
    pub(crate) fn with_optimizer(&self, optimizer: OptimizerKind, fit: FitConfig) -> Self {
        let mut next = self.clone();
        match &mut next {
            Self::SingleLevel {
                optimizer: o,
                config,
            } => {
                *o = optimizer;
                *config = fit;
            }
            Self::Occasion {
                optimizer: o,
                config,
            } => {
                *o = optimizer;
                config.fit = fit;
            }
            Self::Group {
                optimizer: o,
                config,
            } => {
                *o = optimizer;
                config.fit = fit;
            }
            Self::GroupChain {
                optimizer: o,
                config,
            } => {
                *o = optimizer;
                config.fit = fit;
            }
            Self::GroupOccasion {
                optimizer: o,
                config,
            } => {
                *o = optimizer;
                config.fit = fit;
            }
            Self::SegmentedOccasion {
                optimizer: o,
                config,
            } => {
                *o = optimizer;
                config.fit = fit;
            }
        }
        next
    }

    /// The configuration a run bundle records, pretty-printed in its own field order: the
    /// `FitConfig` of a single-level fit, and the structured fitter's own configuration otherwise,
    /// led by its `optimizer` where that is not `rtr` (issue #314; an `rtr` fit's record is
    /// unchanged).
    pub fn configuration_pretty(&self) -> Result<Vec<u8>> {
        fn structured<C: Serialize>(
            optimizer: OptimizerKind,
            config: &C,
        ) -> serde_json::Result<Vec<u8>> {
            #[derive(Serialize)]
            struct WithOptimizer<'a, C> {
                optimizer: OptimizerKind,
                #[serde(flatten)]
                config: &'a C,
            }
            if optimizer == OptimizerKind::Rtr {
                serde_json::to_vec_pretty(config)
            } else {
                serde_json::to_vec_pretty(&WithOptimizer { optimizer, config })
            }
        }
        let bytes = match self {
            Self::SingleLevel { config, .. } => serde_json::to_vec_pretty(config),
            Self::Occasion { optimizer, config } => structured(*optimizer, config),
            Self::Group { optimizer, config } => structured(*optimizer, config),
            Self::GroupChain { optimizer, config } => structured(*optimizer, config),
            Self::GroupOccasion { optimizer, config } => structured(*optimizer, config),
            Self::SegmentedOccasion { optimizer, config } => structured(*optimizer, config),
        };
        bytes.map_err(|error| MantraError::Validation(format!("serialize configuration: {error}")))
    }
}

/// The fit of a plan with an inferred occasion process (issue #293): `rtr` under the request's
/// segmentation; every other optimizer, a missing request, a structured setting and a request the
/// segmented fitter does not read are refused by name.
fn resolve_segmented(
    optimizer: OptimizerKind,
    config: &FitConfig,
    settings: &LatentStructureSettings,
) -> Result<AnyFitConfig> {
    let Some(request) = config.segmentation.as_deref() else {
        return Err(MantraError::Unsupported(format!(
            "this plan's occasion boundaries are inferred (an inferred_occasion block): it is \
             fitted by the {} objective, which needs a segmentation request \
             (`--segmentation-request`, issue #293, docs/segmented-iov.md)",
            mantra_information::segmented_mixture_closure::SEGMENTED_IOV_MIXTURE_LAPLACE_NAME
        )));
    };
    if optimizer != OptimizerKind::Rtr {
        return Err(MantraError::Unsupported(format!(
            "{} does not fit a segmented occasion-level plan; its fit is rtr's exact-Hessian \
             trust region (issue #293)",
            optimizer.name()
        )));
    }
    if !settings.is_default() {
        return Err(MantraError::Validation(format!(
            "{} is not read by the fit of a segmented occasion-level plan (issue #293)",
            settings_named(settings).join(" and ")
        )));
    }
    if !config.population_objective.is_default()
        || config.population_prior.is_some()
        || config.global_search.is_some()
        || config.latent_start.is_some()
        || !config.marginal_approximation.is_default()
        || !config.saddle_audit.is_default()
    {
        return Err(MantraError::Validation(
            "the fit of a segmented occasion-level plan reads its segmentation request and the \
             shared stopping rules only: no population objective, population prior, search, \
             latent seed, marginal approximation or saddle audit (issue #293)"
                .into(),
        ));
    }
    request.validate()?;
    Ok(AnyFitConfig::SegmentedOccasion {
        optimizer,
        config: crate::segmented_fit::SegmentedFitConfig {
            fit: config.clone(),
            request: request.clone(),
        },
    })
}

fn settings_named(settings: &LatentStructureSettings) -> Vec<&'static str> {
    let mut named = Vec::new();
    if settings.occasion_inner.is_some() {
        named.push("an occasion inner treatment");
    }
    if settings.occasion_metric.is_some() {
        named.push("an occasion metric density");
    }
    if settings.logdet_step.is_some() {
        named.push("a log-determinant finite-difference step");
    }
    if settings.occasion_logdet.is_some() {
        named.push("an occasion log-determinant treatment");
    }
    named
}

/// Refuses, by name, every part of a request the structured fitters do not read. What each
/// fitter refuses at its own entry (a non-Laplace approximation, the saddle audit, held
/// parameters, a structured Omega, a group-level residual binding) stays there.
fn validate_structured_request(
    structure: LatentStructure,
    optimizer: OptimizerKind,
    plan: &ExecutableModelPlan,
    policy: &RuntimePolicy,
    config: &FitConfig,
    settings: &LatentStructureSettings,
) -> Result<()> {
    let shape = structure.name();
    let refuse = |what: &str, why: &str| {
        Err(MantraError::Unsupported(format!(
            "{what} is not read by the fit of {shape} plans: {why} (issue #185)"
        )))
    };
    mantra_engine::reject_frem_covariate_density(plan, &format!("the fit of {shape} plans"))?;
    if settings.occasion_inner.is_some() && structure != LatentStructure::Occasion {
        return refuse(
            "an occasion inner treatment",
            "only the occasion fitter searches each subject's [eta; kappa] mode in an outer \
             trust region it can warm-start",
        );
    }
    // The optimizer that takes the fit's local steps: the optimizer itself, or a population
    // search's polish optimizer (none for an unpolished search, which takes no step; issue #314).
    let stepper = if optimizer.is_population_search() {
        crate::global_search::structured::validate_structured_request(structure, config)?;
        config
            .global_search
            .as_deref()
            .and_then(|request| request.polish.as_ref())
            .map(|polish| polish.optimizer)
    } else {
        Some(optimizer)
    };
    // Whether the fit steps in an expected-information metric (issue #314): the occasion
    // fitter's trust region, and the Fisher-type line searches on every structure.
    let steps_in_expected_metric = match stepper {
        Some(OptimizerKind::Rtr) => structure == LatentStructure::Occasion,
        Some(stepper) => crate::structured_line_search::needs_expected_metric(stepper),
        None => false,
    };
    if settings.occasion_logdet.is_some() && structure != LatentStructure::Occasion {
        return refuse(
            "an occasion log-determinant treatment",
            "only the occasion fitter's closure has the exact candidate (issue #293)",
        );
    }
    if settings.occasion_logdet == Some(OccasionLogdet::Exact) && settings.logdet_step.is_some() {
        return refuse(
            "a log-determinant finite-difference step beside the exact treatment",
            "the exact log-determinant takes no difference (issue #293)",
        );
    }
    if settings.occasion_metric.is_some()
        && (structure != LatentStructure::Occasion || !steps_in_expected_metric)
    {
        return refuse(
            "an occasion metric density",
            "only an occasion fit that steps in the expected-information metric (rtr, fisher, \
             natural-gradient, rbfgs) assembles one",
        );
    }
    if !config.population_objective.is_default() {
        return refuse(
            "a population objective other than the marginal one",
            "the structured fitters minimize LaplaceContinuous",
        );
    }
    if config.fisher_rao.is_some()
        || config.iterative_two_stage.is_some()
        || config.saem.is_some()
        || config.importance_sampling.is_some()
        || config.importance_em.is_some()
        || config.variational.is_some()
        || config.posterior_sampling.is_some()
    {
        return refuse(
            "a recovery-stage policy",
            "the recovery stages are single-level stages",
        );
    }
    if config.block_schedule.is_some() {
        return refuse(
            "a block schedule",
            "alternating network and population blocks are a single-level fit's (issue #177)",
        );
    }
    if config.latent_start.is_some() {
        return refuse(
            "a latent seed",
            "the structured fitters start every mode search from their own warm start",
        );
    }
    if let Some(stepper) = stepper {
        if !steps_in_expected_metric && !config.fixed_effect_metric.is_default() {
            return refuse(
                "a fixed-effect metric",
                &format!(
                    "{} steps in no expected-information metric on such a plan",
                    stepper.name()
                ),
            );
        }
    }
    let default = RuntimePolicy::default();
    let unread: [(bool, &str); 10] = [
        (
            policy.eta_optimizer != default.eta_optimizer,
            "an eta optimizer other than the default",
        ),
        (
            policy.laplace_gradient_backend != default.laplace_gradient_backend,
            "an explicit Laplace gradient backend",
        ),
        (
            policy.eta_predictor != default.eta_predictor,
            "the eta predictor-corrector",
        ),
        (
            policy.rtr_curvature != default.rtr_curvature,
            "an rtr curvature other than exact",
        ),
        (policy.lanes.is_some(), "a lane count"),
        (
            // `auto` is the direct pass here, which is the default.
            !policy.execution.is_default(),
            "a numerical mode other than strict",
        ),
        (
            policy.capture_subject_failures,
            "capturing subject failures",
        ),
        (
            policy.unidentifiable_eta_policy != default.unidentifiable_eta_policy
                || policy.identifiability_threshold != default.identifiability_threshold,
            "an unidentifiable-eta policy",
        ),
        (
            policy.occasion_latent_treatment != default.occasion_latent_treatment,
            "an occasion latent treatment other than the default",
        ),
        (
            policy.logdet_hessian != default.logdet_hessian,
            "a log-determinant Hessian model other than the default",
        ),
    ];
    if let Some((_, what)) = unread.iter().find(|(set, _)| *set) {
        return refuse(
            what,
            "the structured fitters evaluate every subject by their own exact joint Laplace \
             closure",
        );
    }
    Ok(())
}

/// Fits `plan` by the fitter of its latent structure: `optimizer` for a single-level plan, the
/// structure's trust-region fitter (`rtr`) otherwise.
pub fn fit_any(
    optimizer: OptimizerKind,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    settings: &LatentStructureSettings,
) -> Result<AnyFitResult> {
    crate::dispatch::refuse_ode_gradient_unless_read(optimizer, plan, policy, config)?;
    let resolved = AnyFitConfig::resolve(optimizer, plan, policy, config, settings)?;
    fit_resolved(plan, population, policy, &resolved)
}

/// Runs a request [`AnyFitConfig::resolve`] resolved against `plan`.
pub fn fit_resolved(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    resolved: &AnyFitConfig,
) -> Result<AnyFitResult> {
    // Issue #382: a structured plan with no estimated coordinate is one evaluation, reported by its
    // structure's own fitter at its start with no step (a single-level plan is decided in
    // `fit_with_optimizer`); a population search and the group LASSO refuse it by their own names.
    if !matches!(resolved, AnyFitConfig::SingleLevel { .. })
        && !resolved.optimizer().is_population_search()
        && !resolved.optimizer().is_penalized()
        && crate::no_estimated_coordinate::estimates_no_coordinate(plan)
    {
        if matches!(resolved, AnyFitConfig::SegmentedOccasion { .. }) {
            return Err(MantraError::Validation(
                "a segmented occasion-level plan with no estimated coordinate has nothing to fit; \
                 its breakpoints are evaluated by `mantra evaluate-population` (issue #382)"
                    .into(),
            ));
        }
        let driver = crate::structured_line_search::StructuredDriver::NoCoordinate {
            optimizer: resolved.optimizer(),
        };
        let mut result = fit_resolved_driven(plan, population, policy, resolved, driver)?;
        result.set_uncertainty_not_applicable(
            crate::no_estimated_coordinate::UNCERTAINTY_NOT_APPLICABLE.to_string(),
        );
        return Ok(result);
    }
    let mut result = match resolved {
        AnyFitConfig::SingleLevel { optimizer, config } => AnyFitResult::SingleLevel(Box::new(
            fit_with_optimizer(*optimizer, plan, population, policy, config)?,
        )),
        structured if structured.optimizer().is_population_search() => {
            crate::global_search::structured::run_structured(structured, plan, population, policy)?
        }
        structured if structured.optimizer() == OptimizerKind::JointSimultaneous => {
            crate::joint_structured::fit(plan, population, policy, structured)?
        }
        AnyFitConfig::Occasion { optimizer, config } => AnyFitResult::Occasion(Box::new(
            fit_occasion(*optimizer, plan, population, policy, config)?,
        )),
        AnyFitConfig::Group { optimizer, config } => AnyFitResult::Group(Box::new(fit_group(
            *optimizer, plan, population, policy, config,
        )?)),
        AnyFitConfig::GroupChain { optimizer, config } => AnyFitResult::GroupChain(Box::new(
            fit_group_chain(*optimizer, plan, population, policy, config)?,
        )),
        AnyFitConfig::GroupOccasion { optimizer, config } => AnyFitResult::GroupOccasion(Box::new(
            fit_group_occasion(*optimizer, plan, population, policy, config)?,
        )),
        AnyFitConfig::SegmentedOccasion { config, .. } => {
            AnyFitResult::SegmentedOccasion(Box::new(crate::segmented_fit::fit_segmented(
                plan, population, policy, config,
            )?))
        }
    };
    // Issue #413: a declared step other than rtr's own is named with the optimizer (a
    // single-level fit's is named where it is dispatched).
    let step = &resolved.fit_config().trust_region_step;
    if let (crate::TrustRegionStep::Conventional(request), false) =
        (step, matches!(resolved, AnyFitConfig::SingleLevel { .. }))
    {
        result.name_trust_region_step(step.label());
        for line in crate::conventional_trust_region::plan_declared_bound_diagnostics(
            resolved.latent_structure(),
            plan,
            result.model(),
            request,
        )? {
            result.push_diagnostic(line);
        }
    }
    Ok(result)
}

/// A structured request `resolved` run by its structure's fitter under `driver`, whatever
/// optimizer `resolved` names (issue #314: a population search's report at its best point).
pub(crate) fn fit_resolved_driven(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    resolved: &AnyFitConfig,
    driver: crate::structured_line_search::StructuredDriver,
) -> Result<AnyFitResult> {
    Ok(match resolved {
        AnyFitConfig::SingleLevel { .. } => {
            return Err(MantraError::Validation(
                "a structured fitter's driver runs an occasion- or group-level plan".into(),
            ))
        }
        AnyFitConfig::Occasion { config, .. } => AnyFitResult::Occasion(Box::new(
            crate::occasion_fit::fit_occasion_driven(driver, plan, population, policy, config)?,
        )),
        AnyFitConfig::Group { config, .. } => AnyFitResult::Group(Box::new(
            crate::group_fit::fit_group_driven(driver, plan, population, policy, config)?,
        )),
        AnyFitConfig::GroupChain { config, .. } => {
            AnyFitResult::GroupChain(Box::new(crate::group_chain_fit::fit_group_chain_driven(
                driver, plan, population, policy, config,
            )?))
        }
        AnyFitConfig::GroupOccasion { config, .. } => AnyFitResult::GroupOccasion(Box::new(
            crate::group_occasion_fit::fit_group_occasion_driven(
                driver, plan, population, policy, config,
            )?,
        )),
        AnyFitConfig::SegmentedOccasion { .. } => {
            return Err(MantraError::Validation(
                "a segmented occasion-level plan is fitted by rtr alone and takes no structured \
                 driver (issue #293)"
                    .into(),
            ))
        }
    })
}

/// The result of whichever fitter ran, tagged by the plan's latent structure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "latent_structure", rename_all = "snake_case")]
pub enum AnyFitResult {
    SingleLevel(Box<FitResult>),
    Occasion(Box<OccasionFitResult>),
    Group(Box<GroupFitResult>),
    GroupChain(Box<GroupChainFitResult>),
    GroupOccasion(Box<GroupOccasionFitResult>),
    /// A plan with an inferred occasion process (issue #293).
    SegmentedOccasion(Box<crate::segmented_fit::SegmentedFitResult>),
}

macro_rules! each {
    ($self:expr, $r:ident => $e:expr) => {
        match $self {
            AnyFitResult::SingleLevel($r) => $e,
            AnyFitResult::Occasion($r) => $e,
            AnyFitResult::Group($r) => $e,
            AnyFitResult::GroupChain($r) => $e,
            AnyFitResult::GroupOccasion($r) => $e,
            AnyFitResult::SegmentedOccasion($r) => $e,
        }
    };
}

impl AnyFitResult {
    /// How the fit was executed, for work that takes its solver (`crate::ode_solver`). A fit of a
    /// structured plan always integrates as declared, so it gives none.
    pub fn execution(&self) -> Option<&mantra_types::ExecutionProvenance> {
        match self {
            Self::SingleLevel(fit) => fit.execution.as_ref(),
            Self::Occasion(_)
            | Self::Group(_)
            | Self::GroupChain(_)
            | Self::GroupOccasion(_)
            | Self::SegmentedOccasion(_) => None,
        }
    }
}

impl From<FitResult> for AnyFitResult {
    fn from(result: FitResult) -> Self {
        Self::SingleLevel(Box::new(result))
    }
}

impl From<OccasionFitResult> for AnyFitResult {
    fn from(result: OccasionFitResult) -> Self {
        Self::Occasion(Box::new(result))
    }
}

impl From<GroupFitResult> for AnyFitResult {
    fn from(result: GroupFitResult) -> Self {
        Self::Group(Box::new(result))
    }
}

impl From<GroupChainFitResult> for AnyFitResult {
    fn from(result: GroupChainFitResult) -> Self {
        Self::GroupChain(Box::new(result))
    }
}

impl From<GroupOccasionFitResult> for AnyFitResult {
    fn from(result: GroupOccasionFitResult) -> Self {
        Self::GroupOccasion(Box::new(result))
    }
}

/// Only the tag of a fit-result document.
#[derive(Deserialize)]
struct Tag {
    #[serde(default)]
    latent_structure: Option<LatentStructure>,
}

impl AnyFitResult {
    /// Reads a fit-result document by its `latent_structure` tag. A document without one is a
    /// single-level fit written before the tag existed.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let parse = |what: &str, error: serde_json::Error| {
            MantraError::Validation(format!("the fit result is not {what}: {error}"))
        };
        let tag: Tag =
            serde_json::from_slice(bytes).map_err(|error| parse("a JSON object", error))?;
        // Each result type ignores the tag field, so the document is read straight into it.
        Ok(match tag.latent_structure {
            None | Some(LatentStructure::SingleLevel) => Self::SingleLevel(Box::new(
                serde_json::from_slice(bytes).map_err(|e| parse("a single-level fit", e))?,
            )),
            Some(LatentStructure::Occasion) => Self::Occasion(Box::new(
                serde_json::from_slice(bytes).map_err(|e| parse("an occasion-level fit", e))?,
            )),
            Some(LatentStructure::SegmentedOccasion) => Self::SegmentedOccasion(Box::new(
                serde_json::from_slice(bytes)
                    .map_err(|e| parse("a segmented occasion-level fit", e))?,
            )),
            Some(LatentStructure::Group) => Self::Group(Box::new(
                serde_json::from_slice(bytes).map_err(|e| parse("a group-level fit", e))?,
            )),
            Some(LatentStructure::GroupChain) => Self::GroupChain(Box::new(
                serde_json::from_slice(bytes).map_err(|e| parse("a group-chain fit", e))?,
            )),
            Some(LatentStructure::GroupOccasion) => Self::GroupOccasion(Box::new(
                serde_json::from_slice(bytes)
                    .map_err(|e| parse("a group- and occasion-level fit", e))?,
            )),
        })
    }

    pub fn latent_structure(&self) -> LatentStructure {
        match self {
            Self::SingleLevel(_) => LatentStructure::SingleLevel,
            Self::Occasion(_) => LatentStructure::Occasion,
            Self::Group(_) => LatentStructure::Group,
            Self::GroupChain(_) => LatentStructure::GroupChain,
            Self::GroupOccasion(_) => LatentStructure::GroupOccasion,
            Self::SegmentedOccasion(_) => LatentStructure::SegmentedOccasion,
        }
    }

    pub fn objective(&self) -> f64 {
        each!(self, r => r.objective)
    }

    /// The objective by its name: every structured fitter minimizes the exact Laplace objective
    /// of its joint latent effects, `LaplaceContinuous`, but the segmented one, which names its
    /// own (issue #293), and so does a survival-selected single-level one (issue #401), whose
    /// evaluation is of its scored records alone.
    pub fn objective_name(&self) -> String {
        match self {
            Self::SingleLevel(r) => match r.entry_law.as_deref() {
                Some(record) if record.selection.is_some() => record.objective.clone(),
                _ => r.population_evaluation.objective_name.clone(),
            },
            Self::SegmentedOccasion(r) => r.objective_name.clone(),
            Self::Occasion(_) | Self::Group(_) | Self::GroupChain(_) | Self::GroupOccasion(_) => {
                mantra_model::LAPLACE_CONTINUOUS_NAME.to_string()
            }
        }
    }

    pub fn converged(&self) -> bool {
        each!(self, r => r.converged)
    }

    /// The objective decomposed along the fit's path (issue #225); `None` for a result written
    /// before it existed.
    pub fn objective_decomposition(
        &self,
    ) -> Option<&crate::objective_trace::FitObjectiveDecomposition> {
        each!(self, r => r.objective_decomposition.as_deref())
    }

    pub fn objective_decomposition_mut(
        &mut self,
    ) -> Option<&mut crate::objective_trace::FitObjectiveDecomposition> {
        each!(self, r => r.objective_decomposition.as_deref_mut())
    }

    pub fn stopped_at_noise_floor(&self) -> bool {
        each!(self, r => r.stopped_at_noise_floor)
    }

    pub fn optimizer(&self) -> &str {
        each!(self, r => &r.optimizer)
    }

    pub fn metric(&self) -> &str {
        each!(self, r => &r.metric)
    }

    pub fn model(&self) -> &ScientificModel {
        each!(self, r => &r.model)
    }

    pub fn iterations(&self) -> &[FitIteration] {
        each!(self, r => &r.iterations)
    }

    pub fn boundary_diagnostics(&self) -> &[String] {
        each!(self, r => &r.boundary_diagnostics)
    }

    pub fn conditional_hessian_audit(&self) -> Option<&ConditionalHessianAudit> {
        each!(self, r => r.conditional_hessian_audit.as_ref())
    }

    pub fn population_prior(&self) -> Option<&PopulationPriorRecord> {
        each!(self, r => r.population_prior.as_deref())
    }

    /// A penalized fit's record (issues #368 and #494): a fit by the `group-lasso` optimizer.
    pub fn group_lasso(&self) -> Option<&crate::group_lasso::GroupLassoRecord> {
        match self {
            Self::SingleLevel(r) => r.group_lasso.as_deref(),
            Self::Occasion(r) => r.group_lasso.as_deref(),
            Self::Group(r) => r.group_lasso.as_deref(),
            Self::GroupChain(r) => r.group_lasso.as_deref(),
            Self::GroupOccasion(r) => r.group_lasso.as_deref(),
            // Fitted by `rtr` alone (issue #293).
            Self::SegmentedOccasion(_) => None,
        }
    }

    /// The held-parameter request of a fit of any structure (issue #325).
    pub fn held(&self) -> Option<&HeldParameterRequest> {
        match self {
            Self::SingleLevel(r) => r.held.as_ref(),
            Self::Occasion(r) => r.held.as_ref(),
            Self::Group(r) => r.held.as_ref(),
            Self::GroupChain(r) => r.held.as_ref(),
            Self::GroupOccasion(r) => r.held.as_ref(),
            // The segmented fit holds nothing (issue #293).
            Self::SegmentedOccasion(_) => None,
        }
    }

    pub fn has_uncertainty(&self) -> bool {
        each!(self, r => r.uncertainty.is_some())
    }

    /// The named error the fit's uncertainty step ended in, where it did (issue #323).
    pub fn uncertainty_unavailable(&self) -> Option<&str> {
        each!(self, r => r.uncertainty_unavailable.as_deref())
    }

    /// Records the named error the fit's uncertainty step ended in (issue #323), dropping any
    /// report.
    pub fn set_uncertainty_unavailable(&mut self, reason: String) {
        each!(self, r => {
            r.uncertainty = None;
            r.uncertainty_unavailable = Some(reason);
        })
    }

    /// Why the fit has no uncertainty report because it estimated nothing (issue #382).
    pub fn uncertainty_not_applicable(&self) -> Option<&str> {
        each!(self, r => r.uncertainty_not_applicable.as_deref())
    }

    /// Records that the fit estimated no coordinate, so it has no uncertainty to report (issue
    /// #382), dropping any report.
    pub fn set_uncertainty_not_applicable(&mut self, reason: String) {
        each!(self, r => {
            r.uncertainty = None;
            r.uncertainty_not_applicable = Some(reason);
        })
    }

    /// Whether the uncertainty report, where there is one, is qualified; never where the
    /// uncertainty step ended in a named error (issue #323).
    pub fn uncertainty_qualified(&self) -> bool {
        self.uncertainty_unavailable().is_none()
            && each!(self, r => r.uncertainty.as_ref().is_none_or(|u| u.qualification.qualified))
    }

    /// The uncertainty report's diagnostics and failed draws, where there is one.
    pub fn uncertainty_counts(&self) -> Option<(usize, usize)> {
        each!(self, r => r.uncertainty.as_ref().map(|u| (u.diagnostics.len(), u.counts.failed)))
    }

    /// The uncertainty report, pretty-printed in its own field order, where there is one.
    pub fn uncertainty_pretty(&self) -> Result<Option<Vec<u8>>> {
        each!(self, r => r.uncertainty.as_ref().map(serde_json::to_vec_pretty).transpose())
            .map_err(|error| MantraError::Validation(format!("serialize uncertainty: {error}")))
    }

    /// The population search this fit is the result of, where it is one (issue #306; on a
    /// structured plan issue #314).
    pub fn global_search(&self) -> Option<&crate::global_search::GlobalSearchReport> {
        each!(self, r => r.global_search.as_deref())
    }

    /// Attaches the population search this fit is the result of, names the search as its
    /// optimizer and puts the search's statement first among its diagnostics (issue #314).
    pub(crate) fn attach_search(
        &mut self,
        optimizer: &str,
        statement: String,
        report: crate::global_search::GlobalSearchReport,
    ) {
        each!(self, r => {
            r.optimizer = optimizer.to_string();
            r.boundary_diagnostics.insert(0, statement);
            r.global_search = Some(Box::new(report));
        })
    }

    /// Names a declared trust-region step other than rtr's own with the optimizer (issue #413).
    pub(crate) fn name_trust_region_step(&mut self, label: &str) {
        each!(self, r => r.optimizer = format!("{}[trust_region={label}]", r.optimizer))
    }

    /// Takes the joint step's name, metric and iterations, whose last point this result reports,
    /// with what the step ran on (issue #494).
    pub(crate) fn take_joint_path(
        &mut self,
        optimizer: String,
        metric: String,
        iterations: Vec<FitIteration>,
        form: String,
    ) {
        each!(self, r => {
            r.optimizer = optimizer;
            r.metric = format!("{metric}; {form}");
            r.iterations = iterations;
        })
    }

    /// Adds a boundary diagnostic.
    pub(crate) fn push_diagnostic(&mut self, diagnostic: String) {
        each!(self, r => r.boundary_diagnostics.push(diagnostic))
    }

    /// The single-level fit, where this is one.
    pub fn single_level(&self) -> Option<&FitResult> {
        match self {
            Self::SingleLevel(r) => Some(r),
            _ => None,
        }
    }

    /// The occasion-level fit, where this is one.
    pub fn occasion(&self) -> Option<&OccasionFitResult> {
        match self {
            Self::Occasion(r) => Some(r),
            _ => None,
        }
    }
}

/// A parameter-uncertainty request in the form the fit's structure reads.
#[derive(Debug, Clone, PartialEq)]
pub enum AnyUncertaintyRequest {
    SingleLevel(ParameterUncertaintyRequest),
    Occasion(OccasionParameterUncertaintyRequest),
    Group(GroupParameterUncertaintyRequest),
    GroupChain(GroupChainParameterUncertaintyRequest),
    GroupOccasion(GroupOccasionParameterUncertaintyRequest),
    /// A segmented occasion-level fit's (issue #293): nothing to declare.
    SegmentedOccasion(crate::segmented_fit::SegmentedUncertaintyRequest),
}

macro_rules! each_request {
    ($self:expr, $r:ident => $e:expr) => {
        match $self {
            AnyUncertaintyRequest::SingleLevel($r) => $e,
            AnyUncertaintyRequest::Occasion($r) => $e,
            AnyUncertaintyRequest::Group($r) => $e,
            AnyUncertaintyRequest::GroupChain($r) => $e,
            AnyUncertaintyRequest::GroupOccasion($r) => $e,
            AnyUncertaintyRequest::SegmentedOccasion(_) => {
                unreachable!("a segmented request is handled before (issue #293)")
            }
        }
    };
}

impl AnyUncertaintyRequest {
    /// The request document (or every default where there is none) read for `structure`, with
    /// a draw count and the dOFV check added where asked, validated.
    pub fn parse(
        structure: LatentStructure,
        document: Option<serde_json::Value>,
        draw_count: Option<usize>,
        d_ofv: bool,
    ) -> Result<Self> {
        fn read<T: serde::de::DeserializeOwned + Default>(
            document: Option<serde_json::Value>,
        ) -> Result<T> {
            document
                .map(serde_json::from_value)
                .transpose()
                .map_err(|error| {
                    MantraError::Validation(format!("parameter uncertainty request: {error}"))
                })
                .map(Option::unwrap_or_default)
        }
        let mut request = match structure {
            LatentStructure::SingleLevel => Self::SingleLevel(read(document)?),
            LatentStructure::Occasion => Self::Occasion(read(document)?),
            LatentStructure::Group => Self::Group(read(document)?),
            LatentStructure::GroupChain => Self::GroupChain(read(document)?),
            LatentStructure::GroupOccasion => Self::GroupOccasion(read(document)?),
            LatentStructure::SegmentedOccasion => {
                if draw_count.is_some() || d_ofv {
                    return Err(MantraError::Unsupported(
                        "the uncertainty of a segmented occasion-level fit (issue #293) is its \
                         objective's observed Hessian: it takes no draws and no dOFV check"
                            .into(),
                    ));
                }
                return Ok(Self::SegmentedOccasion(read(document)?));
            }
        };
        each_request!(&mut request, r => {
            if let Some(count) = draw_count {
                r.draws.get_or_insert_with(Default::default).count = count;
            }
            if d_ofv {
                r.draws.get_or_insert_with(Default::default);
                r.d_ofv.get_or_insert_with(Default::default);
            }
            r.validate()?;
        });
        Ok(request)
    }

    /// Replaces the draw stream's seed by `reseed(declared seed)`, the draw request taking its
    /// defaults where the document had none. A caller that runs one request on many datasets
    /// (`mantra-design`'s MIE evaluator) keys each run's draws by its dataset this way.
    pub fn reseed_draws(&mut self, reseed: impl Fn(u64) -> u64) {
        each_request!(self, r => {
            let draws = r.draws.get_or_insert_with(Default::default);
            draws.seed = reseed(draws.seed);
        });
    }

    pub fn latent_structure(&self) -> LatentStructure {
        match self {
            Self::SingleLevel(_) => LatentStructure::SingleLevel,
            Self::Occasion(_) => LatentStructure::Occasion,
            Self::Group(_) => LatentStructure::Group,
            Self::GroupChain(_) => LatentStructure::GroupChain,
            Self::GroupOccasion(_) => LatentStructure::GroupOccasion,
            Self::SegmentedOccasion(_) => LatentStructure::SegmentedOccasion,
        }
    }

    /// The run-bundle artifact kind of the request.
    pub fn request_kind(&self) -> &'static str {
        match self {
            Self::SingleLevel(_) => "parameter_uncertainty_request",
            Self::Occasion(_) => "occasion_parameter_uncertainty_request",
            Self::Group(_) => "group_parameter_uncertainty_request",
            Self::GroupChain(_) => "group_chain_parameter_uncertainty_request",
            Self::GroupOccasion(_) => "group_occasion_parameter_uncertainty_request",
            Self::SegmentedOccasion(_) => "segmented_uncertainty_request",
        }
    }

    /// The run-bundle artifact kind of the report it produces.
    pub fn report_kind(&self) -> &'static str {
        match self {
            Self::SingleLevel(_) => "parameter_uncertainty_report",
            Self::Occasion(_) => "occasion_parameter_uncertainty_report",
            Self::Group(_) => "group_parameter_uncertainty_report",
            Self::GroupChain(_) => "group_chain_parameter_uncertainty_report",
            Self::GroupOccasion(_) => "group_occasion_parameter_uncertainty_report",
            Self::SegmentedOccasion(_) => "segmented_uncertainty_report",
        }
    }

    /// Refuses, before a fit runs, what its uncertainty step would refuse of the request alone:
    /// an invalid request, and draws or the dOFV check for a fit under a population prior (issue
    /// #323).
    pub fn check_before_fit(&self, under_population_prior: bool) -> Result<()> {
        if let Self::SegmentedOccasion(_) = self {
            return Ok(());
        }
        each_request!(self, r => {
            r.validate()?;
            crate::population_prior::posterior::refuse_frequentist_calibration(
                under_population_prior,
                r.draws.is_some(),
                r.d_ofv.is_some(),
                "the fit's parameter uncertainty",
            )
        })
    }

    /// The request as a run bundle records it, pretty-printed in its own field order.
    pub fn to_pretty(&self) -> Result<Vec<u8>> {
        if let Self::SegmentedOccasion(r) = self {
            return serde_json::to_vec_pretty(r)
                .map_err(|error| MantraError::Validation(format!("serialize request: {error}")));
        }
        each_request!(self, r => serde_json::to_vec_pretty(r))
            .map_err(|error| MantraError::Validation(format!("serialize request: {error}")))
    }
}

/// Estimates `fit`'s parameter uncertainty by its structure's own provider and stores it on the
/// fit; where the estimate ends in a named error, stores that error in `uncertainty_unavailable`
/// instead and keeps the fit (issue #323). Returns the error where there was one.
pub fn record_uncertainty_for(
    package: &ModelPackage,
    fit: &mut AnyFitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &AnyUncertaintyRequest,
) -> Option<String> {
    // Issue #382: a fit that estimated nothing has no uncertainty to report, and that is no failure.
    if fit.uncertainty_not_applicable().is_some() {
        return None;
    }
    match estimate_uncertainty_for(package, fit, population, policy, request) {
        Ok(()) => None,
        Err(error) => {
            let reason = error.to_string();
            fit.set_uncertainty_unavailable(reason.clone());
            Some(reason)
        }
    }
}

/// Estimates `fit`'s parameter uncertainty by its structure's own provider and stores the
/// report on it, clearing a reason an earlier step recorded for its absence.
pub fn estimate_uncertainty_for(
    package: &ModelPackage,
    fit: &mut AnyFitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &AnyUncertaintyRequest,
) -> Result<()> {
    if let Some(reason) = fit.uncertainty_not_applicable() {
        return Err(MantraError::Validation(format!(
            "estimate_uncertainty_for: {reason}"
        )));
    }
    match (&mut *fit, request) {
        (AnyFitResult::SingleLevel(r), AnyUncertaintyRequest::SingleLevel(q)) => {
            r.uncertainty = Some(estimate_parameter_uncertainty(
                package, r, population, policy, q,
            )?);
        }
        (AnyFitResult::Occasion(r), AnyUncertaintyRequest::Occasion(q)) => {
            r.uncertainty = Some(estimate_occasion_parameter_uncertainty(
                package, r, population, policy, q,
            )?);
        }
        (AnyFitResult::Group(r), AnyUncertaintyRequest::Group(q)) => {
            r.uncertainty = Some(estimate_group_parameter_uncertainty(
                package, r, population, policy, q,
            )?);
        }
        (AnyFitResult::GroupChain(r), AnyUncertaintyRequest::GroupChain(q)) => {
            r.uncertainty = Some(estimate_group_chain_parameter_uncertainty(
                package, r, population, policy, q,
            )?);
        }
        (AnyFitResult::SegmentedOccasion(r), AnyUncertaintyRequest::SegmentedOccasion(_)) => {
            r.uncertainty = Some(crate::segmented_fit::estimate_segmented_uncertainty(
                package, r, population, policy,
            )?);
        }
        (AnyFitResult::GroupOccasion(r), AnyUncertaintyRequest::GroupOccasion(q)) => {
            r.uncertainty = Some(estimate_group_occasion_parameter_uncertainty(
                package, r, population, policy, q,
            )?);
        }
        (fit, request) => {
            return Err(MantraError::Validation(format!(
                "an uncertainty request for {} plans cannot be estimated for a fit of {} plans",
                request.latent_structure().name(),
                fit.latent_structure().name()
            )))
        }
    }
    each!(fit, r => r.uncertainty_unavailable = None);
    Ok(())
}

/// A single-level fit written as [`AnyFitResult`] writes it, tag first, without a copy.
pub fn tagged(result: &FitResult) -> impl Serialize + '_ {
    #[derive(Serialize)]
    #[serde(tag = "latent_structure", rename_all = "snake_case")]
    enum Tagged<'a> {
        SingleLevel(&'a FitResult),
    }
    Tagged::SingleLevel(result)
}
