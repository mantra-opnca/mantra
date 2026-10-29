//! One fit for every latent structure (issue #185): a plan whose random effects sit at the
//! subject level only is fitted by the catalogued optimizer asked for, and a plan with an
//! occasion level, a group level, a chain of group tiers or a group level with occasions by that
//! structure's trust-region fitter, which `rtr` names. The structure is read from the plan
//! (`mantra_engine::latent_structure`), never declared by the caller.
//!
//! Each fitter keeps its own result type: [`AnyFitResult`] holds whichever one ran, serialized
//! as that result with one more field, `latent_structure`, the tag a reader routes by.

use crate::group_chain_fit::{
    fit_trust_region_group_chain, GroupChainFitConfig, GroupChainFitResult,
};
use crate::group_chain_uncertainty::{
    estimate_group_chain_parameter_uncertainty, GroupChainParameterUncertaintyRequest,
};
use crate::group_fit::{fit_trust_region_group, GroupFitConfig, GroupFitResult};
use crate::group_occasion_fit::{
    fit_trust_region_group_occasion, GroupOccasionFitConfig, GroupOccasionFitResult,
};
use crate::occasion_fit::{
    fit_trust_region_occasion, OccasionFitConfig, OccasionFitResult, OccasionInnerTreatment,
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
    Occasion(OccasionFitConfig),
    Group(GroupFitConfig),
    GroupChain(GroupChainFitConfig),
    GroupOccasion(GroupOccasionFitConfig),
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
        if !optimizer.spec().latent_structures.contains(&structure) {
            return Err(MantraError::Unsupported(format!(
                "{} fits single-level plans only; this plan is {}, which rtr (the default) fits \
                 with its trust-region fitter (issue #185)",
                optimizer.name(),
                structure.name()
            )));
        }
        validate_structured_request(structure, plan, policy, config, settings)?;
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
            LatentStructure::Occasion => Self::Occasion(OccasionFitConfig {
                fit,
                inner: settings
                    .occasion_inner
                    .unwrap_or(OccasionInnerTreatment::WarmStartWithPredictor),
                logdet_gradient:
                    mantra_information::LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                        step: logdet_step,
                    },
                metric_density: settings.occasion_metric.unwrap_or_default(),
            }),
            LatentStructure::Group => Self::Group(GroupFitConfig { fit, logdet_step }),
            LatentStructure::GroupChain => Self::GroupChain(GroupChainFitConfig { fit, logdet_step }),
            LatentStructure::GroupOccasion => {
                Self::GroupOccasion(GroupOccasionFitConfig { fit, logdet_step })
            }
        })
    }

    pub fn latent_structure(&self) -> LatentStructure {
        match self {
            Self::SingleLevel { .. } => LatentStructure::SingleLevel,
            Self::Occasion(_) => LatentStructure::Occasion,
            Self::Group(_) => LatentStructure::Group,
            Self::GroupChain(_) => LatentStructure::GroupChain,
            Self::GroupOccasion(_) => LatentStructure::GroupOccasion,
        }
    }

    /// The shared configuration every fitter reads.
    pub fn fit_config(&self) -> &FitConfig {
        match self {
            Self::SingleLevel { config, .. } => config,
            Self::Occasion(c) => &c.fit,
            Self::Group(c) => &c.fit,
            Self::GroupChain(c) => &c.fit,
            Self::GroupOccasion(c) => &c.fit,
        }
    }

    /// The configuration a run bundle records, pretty-printed in its own field order: the
    /// `FitConfig` of a single-level fit, and the structured fitter's own configuration otherwise.
    pub fn configuration_pretty(&self) -> Result<Vec<u8>> {
        let bytes = match self {
            Self::SingleLevel { config, .. } => serde_json::to_vec_pretty(config),
            Self::Occasion(c) => serde_json::to_vec_pretty(c),
            Self::Group(c) => serde_json::to_vec_pretty(c),
            Self::GroupChain(c) => serde_json::to_vec_pretty(c),
            Self::GroupOccasion(c) => serde_json::to_vec_pretty(c),
        };
        bytes.map_err(|error| MantraError::Validation(format!("serialize configuration: {error}")))
    }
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
    named
}

/// Refuses, by name, every part of a request the structured fitters do not read. What each
/// fitter refuses at its own entry (a non-Laplace approximation, the saddle audit, held
/// parameters, a structured Omega, a group-level residual binding) stays there.
fn validate_structured_request(
    structure: LatentStructure,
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
    if settings.occasion_metric.is_some() && structure != LatentStructure::Occasion {
        return refuse(
            "an occasion metric density",
            "only the occasion fitter assembles an expected-information metric; the group-level \
             fitters' metric is the identity",
        );
    }
    if !config.population_objective.is_default() {
        return refuse(
            "a population objective other than the marginal one",
            "the structured fitters minimize LaplaceContinuous",
        );
    }
    if config.fisher_rao.is_some() || config.iterative_two_stage.is_some() {
        return refuse(
            "a recovery-stage policy",
            "the recovery stages are single-level stages",
        );
    }
    if config.latent_start.is_some() {
        return refuse(
            "a latent seed",
            "the structured fitters start every mode search from their own warm start",
        );
    }
    if structure != LatentStructure::Occasion && !config.fixed_effect_metric.is_default() {
        return refuse(
            "a fixed-effect metric",
            "the group fitters step in an identity metric",
        );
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
            policy.execution != default.execution,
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
    Ok(match resolved {
        AnyFitConfig::SingleLevel { optimizer, config } => AnyFitResult::SingleLevel(Box::new(
            fit_with_optimizer(*optimizer, plan, population, policy, config)?,
        )),
        AnyFitConfig::Occasion(config) => AnyFitResult::Occasion(Box::new(
            fit_trust_region_occasion(plan, population, policy, config)?,
        )),
        AnyFitConfig::Group(config) => AnyFitResult::Group(Box::new(fit_trust_region_group(
            plan, population, policy, config,
        )?)),
        AnyFitConfig::GroupChain(config) => AnyFitResult::GroupChain(Box::new(
            fit_trust_region_group_chain(plan, population, policy, config)?,
        )),
        AnyFitConfig::GroupOccasion(config) => AnyFitResult::GroupOccasion(Box::new(
            fit_trust_region_group_occasion(plan, population, policy, config)?,
        )),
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
}

macro_rules! each {
    ($self:expr, $r:ident => $e:expr) => {
        match $self {
            AnyFitResult::SingleLevel($r) => $e,
            AnyFitResult::Occasion($r) => $e,
            AnyFitResult::Group($r) => $e,
            AnyFitResult::GroupChain($r) => $e,
            AnyFitResult::GroupOccasion($r) => $e,
        }
    };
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
        }
    }

    pub fn objective(&self) -> f64 {
        each!(self, r => r.objective)
    }

    /// The objective by its name: every structured fitter minimizes the exact Laplace objective
    /// of its joint latent effects, `LaplaceContinuous`.
    pub fn objective_name(&self) -> String {
        match self {
            Self::SingleLevel(r) => r.population_evaluation.objective_name.clone(),
            _ => mantra_model::LAPLACE_CONTINUOUS_NAME.to_string(),
        }
    }

    pub fn converged(&self) -> bool {
        each!(self, r => r.converged)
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

    /// The held-parameter request of a single-level fit; the structured fitters refuse one.
    pub fn held(&self) -> Option<&HeldParameterRequest> {
        match self {
            Self::SingleLevel(r) => r.held.as_ref(),
            _ => None,
        }
    }

    pub fn has_uncertainty(&self) -> bool {
        each!(self, r => r.uncertainty.is_some())
    }

    /// Whether the uncertainty report, where there is one, is qualified.
    pub fn uncertainty_qualified(&self) -> bool {
        each!(self, r => r.uncertainty.as_ref().is_none_or(|u| u.qualification.qualified))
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
}

macro_rules! each_request {
    ($self:expr, $r:ident => $e:expr) => {
        match $self {
            AnyUncertaintyRequest::SingleLevel($r) => $e,
            AnyUncertaintyRequest::Occasion($r) => $e,
            AnyUncertaintyRequest::Group($r) => $e,
            AnyUncertaintyRequest::GroupChain($r) => $e,
            AnyUncertaintyRequest::GroupOccasion($r) => $e,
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

    pub fn latent_structure(&self) -> LatentStructure {
        match self {
            Self::SingleLevel(_) => LatentStructure::SingleLevel,
            Self::Occasion(_) => LatentStructure::Occasion,
            Self::Group(_) => LatentStructure::Group,
            Self::GroupChain(_) => LatentStructure::GroupChain,
            Self::GroupOccasion(_) => LatentStructure::GroupOccasion,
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
        }
    }

    /// The request as a run bundle records it, pretty-printed in its own field order.
    pub fn to_pretty(&self) -> Result<Vec<u8>> {
        each_request!(self, r => serde_json::to_vec_pretty(r))
            .map_err(|error| MantraError::Validation(format!("serialize request: {error}")))
    }
}

/// Estimates `fit`'s parameter uncertainty by its structure's own provider and stores the
/// report on it.
pub fn estimate_uncertainty_for(
    package: &ModelPackage,
    fit: &mut AnyFitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &AnyUncertaintyRequest,
) -> Result<()> {
    match (fit, request) {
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
