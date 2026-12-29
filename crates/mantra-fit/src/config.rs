//! What a population fit is configured with: the iteration budget and tolerances, and which
//! operator supplies the fixed-effect block of a Fisher-type metric.

use crate::chart_units::ChartUnit;
use crate::stopping_policy::StoppingPolicy;
use mantra_model::{cholesky, MarginalApproximation};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// A field a document leaves out takes its default (issue #305: a fit pipeline's stage declares
/// only what it changes); what a configuration serializes to is unchanged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FitConfig {
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub initial_step: f64,
    pub objective_tolerance: f64,
    pub metric_ridge: f64,
    pub finite_difference_step: f64,
    /// Objective-plateau convergence (`diff <= objective_tolerance * (1 + |obj|)`) may only set
    /// `converged = true` if the gradient norm at that point is also below
    /// `gradient_tolerance * plateau_gradient_multiplier` — a looser sanity bound than the
    /// primary stationarity certificate (`gradient_norm < gradient_tolerance`), not a second
    /// exact-stationarity claim. Issue #114: without this, a heavily Armijo-backtracked tiny
    /// step can trip the plateau branch with a genuinely large gradient in a poorly
    /// preconditioned direction.
    pub plateau_gradient_multiplier: f64,
    /// Which operator supplies the fixed-effect block of the Fisher-type metric
    /// (`NaturalGradient`, `Fisher`, `Rbfgs`, `Rtr` only; issue #190). The default `Auto` is every
    /// prior release's eta=0 behavior, bit for bit, on any model whose eta=0 fixed block has full
    /// numerical rank (`validation/random_effect_transforms/metric_degeneracy/README.md` §3.5), and
    /// switches to conditional Gauss-Newton only where it does not. A non-default value is
    /// rejected (not silently ignored) for any optimizer without that metric block.
    #[serde(default, skip_serializing_if = "FixedEffectMetric::is_default")]
    pub fixed_effect_metric: FixedEffectMetric,
    /// The form of the stopping and step-acceptance rules (issue #263). The default is every
    /// fitter's own rule, bit for bit, and serializes to nothing.
    #[serde(default, skip_serializing_if = "StoppingPolicy::is_default")]
    pub stopping: StoppingPolicy,
    /// How each subject's marginal integral is approximated (issue #252). An analysis request, not
    /// model grammar and not runtime policy: the node count changes the approximated objective, not
    /// merely how it is executed. The default is `LaplaceContinuous`, bit for bit, and serializes
    /// to nothing; `AdaptiveGaussHermiteContinuous { 1 }` resolves to it.
    #[serde(default, skip_serializing_if = "MarginalApproximation::is_default")]
    pub marginal_approximation: MarginalApproximation,
    /// The threshold of the fit's conditional-Hessian audit (issue #271): a Laplace block is
    /// reported as nearly singular when the smallest eigenvalue of its prior-whitened conditional
    /// Hessian is below this. An analysis request: it changes what the result reports, never the
    /// fit. `None` is [`crate::PRIOR_WHITENED_EIGENVALUE_FLAG_BELOW`] and serializes to nothing.
    /// Must be finite and not negative; `0` reports only a Hessian that is not positive definite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_hessian_flag_below: Option<f64>,
    /// How far a fit follows a prior covariance toward singular (issue #278): a trial point is
    /// refused, like any candidate that cannot be scored, when a Cholesky pivot of Omega, Pi, Rho
    /// or a group tier's covariance is at or below this fraction of the variance it is the pivot
    /// of (the share of an effect's variance that the effects before it leave unexplained).
    /// An analysis request: it bounds the search, and a fit that meets it says so in its trace
    /// and boundary diagnostics. `None` is [`crate::COVARIANCE_PIVOT_FLOOR`] and serializes to
    /// nothing; `0` lets the search follow a pivot until it is no longer a positive number. It
    /// applies to a fitter's trial points only: evaluation, uncertainty draws and exploration at
    /// a covariance below it are not refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariance_pivot_floor: Option<f64>,
    /// Whether the fit runs with fewer subjects than Omega has free coordinates (issue #502). By
    /// default such a fit is refused before its first evaluation
    /// ([`crate::validate_population_size`]): its covariance is not determined by the data and a
    /// search can follow a variance to zero. An analysis request: declaring it removes that
    /// refusal and nothing else, the fit says so in its boundary diagnostics, so its uncertainty
    /// is never qualified, and the covariance pivot floor still bounds the search. The default is
    /// `false` and serializes to nothing.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub allow_fewer_subjects_than_omega_coordinates: bool,
    /// The coordinates `JointSimultaneous` carries each subject's random effects in (issue #282).
    /// An analysis request: it is the parameterization the joint step is taken in, which changes
    /// the path of the fit and what it can converge to at a singular covariance, not what is
    /// estimated. The default is `Centered`, the path every earlier release took, and serializes
    /// to nothing. A non-default value is rejected (not silently ignored) for any other
    /// optimizer: none of them carries the random effects as a state.
    #[serde(default, skip_serializing_if = "LatentCoordinates::is_default")]
    pub latent_coordinates: LatentCoordinates,
    /// Which step an `rtr` fit takes (issue #413, `docs/conventional-trust-region.md`): `rtr`'s own
    /// Riemannian step, the default, which serializes to nothing, or the declared conventional
    /// (Coleman-Li) trust region over a box of chart coordinates. A non-default value is refused by
    /// name for every other optimizer.
    #[serde(
        default,
        skip_serializing_if = "crate::conventional_trust_region::TrustRegionStep::is_default"
    )]
    pub trust_region_step: crate::conventional_trust_region::TrustRegionStep,
    /// Alternating updates of the network weights and the other population parameters (issue
    /// #177), read by `bfgs` and `lbfgs` only; absent, every coordinate moves at once.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_schedule: Option<crate::block_schedule::BlockSchedule>,
    /// The saddle audit and its curvature-guided resets (issue #286): an analysis request, off by
    /// default, when it adds no evaluation and serializes to nothing. A non-default request is
    /// refused by name where it has no implementation.
    #[serde(default, skip_serializing_if = "crate::SaddleAuditRequest::is_default")]
    pub saddle_audit: crate::SaddleAuditRequest,
    /// The request a population search runs from (issue #306): an analysis request, required by
    /// the `gage`, `cma-es` and `multistart` optimizers and refused by name on every other. `None` serializes to
    /// nothing, so every other fit's configuration is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_search: Option<Box<crate::global_search::GlobalSearchRequest>>,
    /// The group-LASSO request the `group-lasso` optimizer fits under (issue #368,
    /// `docs/group-lasso.md`): groups of real-domain fixed effects, the penalty, weights and
    /// units. An analysis request, never part of a model package; `None` for every other
    /// optimizer, which refuses one by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_lasso: Option<Box<crate::group_lasso::GroupLassoRequest>>,
    /// The population objective (issue #305): an analysis request. The default is the
    /// subject-marginal integral `marginal_approximation` approximates, every earlier release's,
    /// and serializes to nothing; `first_order_gaussian_continuous` is optimized only by
    /// `full-fisher-rao-trust-region`, and every other optimizer refuses it by name.
    #[serde(
        default,
        skip_serializing_if = "crate::PopulationObjective::is_default"
    )]
    pub population_objective: crate::PopulationObjective,
    /// The declared rules of the first-order recovery step (issue #305); `None` is the
    /// `provisional_v0` preset and serializes to nothing. Refused by name for any other
    /// objective.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fisher_rao: Option<crate::FisherRaoTrustRegionPolicy>,
    /// The declared rules of the iterative two-stage recovery stage (issue #307); `None` is the
    /// default policy and serializes to nothing. Refused by name for any other objective.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iterative_two_stage: Option<crate::IterativeTwoStagePolicy>,
    /// The declared rules of the SAEM reference stage (issue #54): its seed, chains, kernels and
    /// schedule; `None` is the default policy and serializes to nothing. Refused by name for any
    /// other objective.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saem: Option<crate::SaemPolicy>,
    /// The declared rules of the importance-sampling evaluation (issue #54): its seed, draws per
    /// subject, proposal and qualification rule; `None` is the default policy and serializes to
    /// nothing. Refused by name for any other objective.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub importance_sampling: Option<crate::ImportanceSamplingPolicy>,
    /// The declared rules of the importance-sampling EM stage (issue #304): its seed, draws,
    /// proposal policy, ascent rule and final evaluation; `None` is the default policy and
    /// serializes to nothing. Refused by name for any other objective.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub importance_em: Option<crate::ImportanceEmPolicy>,
    /// The variational stage's declared rules (issue #55); read only by it, and its defaults where
    /// absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variational: Option<crate::VariationalPolicy>,
    /// The declared rules of a posterior sampler (issue #304): chains, schedule, starts,
    /// retention, the output model and the qualification rule; `None` is the default policy and
    /// serializes to nothing. Refused by name for any other objective.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub posterior_sampling: Option<crate::PosteriorSamplingPolicy>,
    /// The declared rules of an NPAG stage (issue #304): the support's box, the initial grid, the
    /// grid and interior-point settings, the shared parameters' rounds, the subject limit, the
    /// probes and an optional bootstrap. Required by `npag`; refused by name for any other
    /// objective.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub support_distribution: Option<crate::SupportDistributionPolicy>,
    /// Conditional modes to start each subject's first mode search from (issue #307): a stage
    /// hand-over's latent seed, set by the pipeline or `mantra fit --latent-seed` on the fit's own
    /// copy of the configuration, never part of a serialized request. Every search still runs; a
    /// seed only chooses where it begins. Read by the fitters that start through the shared run
    /// context.
    #[serde(skip)]
    pub latent_start: Option<std::sync::Arc<crate::pipeline::LatentStart>>,
    /// A declared population prior (issue #202, `docs/population-priors.md`): an analysis
    /// request. The fit minimizes the declared objective's negative log-likelihood plus the
    /// prior's negative log density, and records both. `None` is every earlier release's
    /// unpenalized fit and serializes to nothing. Refused by name where it is not read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_prior: Option<Box<crate::population_prior::PopulationPriorDocument>>,
    /// Whose random effects the subjects of a plan with a delayed entry have (issue #401):
    /// required for such a plan, refused for every other. `None` serializes to nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_law: Option<mantra_engine::time_to_event::EntryLaw>,
    /// Each subject's survival to entry, whose marginal likelihood an `origin_population` fit
    /// divides by (issue #401): derived from the law and the data by the fit's entry point on its
    /// own copy of the configuration, never part of a serialized request.
    #[serde(skip)]
    pub entry_selection: Option<std::sync::Arc<mantra_data::SegmentedPopulation>>,
    /// The segmentation request of a plan with an inferred occasion process (issue #293,
    /// `docs/segmented-iov.md`): candidate cuts, admissibility, the configuration cap and the
    /// analysis. Required to fit such a plan, refused by name for every other. `None` serializes to
    /// nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segmentation: Option<Box<mantra_engine::segmentation::SegmentationRequest>>,
}

/// The default of [`FitConfig::covariance_pivot_floor`]: the fraction at or below which
/// `mantra_model::cholesky` no longer calls the covariance, as a matrix, positive definite. It
/// is where every fitter stopped following a pivot before issue #278, when a point of the
/// log-Cholesky chart was refused once its product no longer factored; a covariance is now
/// carried by its factor and that refusal is this declared request.
pub const COVARIANCE_PIVOT_FLOOR: f64 = mantra_model::CHOLESKY_RELATIVE_PIVOT_FLOOR;

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            max_iterations: 30,
            gradient_tolerance: 1e-5,
            initial_step: 1.0,
            objective_tolerance: 1e-4,
            metric_ridge: 1e-6,
            finite_difference_step: 1e-4,
            plateau_gradient_multiplier: 100.0,
            fixed_effect_metric: FixedEffectMetric::default(),
            stopping: StoppingPolicy::default(),
            marginal_approximation: MarginalApproximation::default(),
            conditional_hessian_flag_below: None,
            covariance_pivot_floor: None,
            allow_fewer_subjects_than_omega_coordinates: false,
            latent_coordinates: LatentCoordinates::default(),
            trust_region_step: Default::default(),
            block_schedule: None,
            saddle_audit: crate::SaddleAuditRequest::default(),
            global_search: None,
            group_lasso: None,
            population_objective: crate::PopulationObjective::default(),
            fisher_rao: None,
            iterative_two_stage: None,
            saem: None,
            importance_sampling: None,
            importance_em: None,
            variational: None,
            posterior_sampling: None,
            support_distribution: None,
            segmentation: None,
            latent_start: None,
            population_prior: None,
            entry_law: None,
            entry_selection: None,
        }
    }
}

/// The checks every fitter makes of its request on entry that read neither the plan nor the data:
/// the optimizer family's own knobs and the latent coordinates (`FitConfig::validate_for`), the
/// audit threshold, and the population objective's optimizer. A caller that freezes a fit before
/// running it (issue #176: a tuning sweep's inventory) calls this, so a pairing the fitter refuses
/// is refused, by the fitter's own words, before anything runs.
pub fn validate_fit_request(optimizer: crate::OptimizerKind, config: &FitConfig) -> Result<()> {
    // The entry law is applied to the data before a fitter sees the request (issue #401), so its
    // own refusals are asked here and the fitter's of the rest.
    let config = &crate::entry_selection::checked_request(optimizer, config)?;
    config.validate_for(optimizer.spec().family, optimizer.spec().entry_point)?;
    config.conditional_hessian_flag_below()?;
    crate::first_order::validate_population_objective(optimizer, config)
}

impl FitConfig {
    /// Rejects a request the optimizer family never reads, with an error naming it: the stopping
    /// policy's own knobs ([`StoppingPolicy::validate_for`]) and the latent coordinates. What
    /// every fitter calls on entry, so that a declared request is never silently dropped.
    pub(crate) fn validate_for(
        &self,
        family: crate::OptimizerFamily,
        entry_point: &str,
    ) -> Result<()> {
        crate::population_prior::require_read_by(self, entry_point)?;
        crate::entry_selection::require_applied(self, entry_point)?;
        let search = family == crate::OptimizerFamily::PopulationSearch;
        if search != self.global_search.is_some() {
            return Err(MantraError::Validation(if search {
                format!(
                    "{entry_point} is a population search and needs a search request \
                     (FitConfig::global_search; `mantra fit --search-request`) (issue #306)"
                )
            } else {
                format!(
                    "a search request (FitConfig::global_search) is read only by a population \
                     search (gage, cma-es, multistart); {entry_point} would ignore it (issue #306)"
                )
            }));
        }
        let penalized = family == crate::OptimizerFamily::PenalizedProximalNewton;
        if penalized != self.group_lasso.is_some() {
            return Err(MantraError::Validation(if penalized {
                format!(
                    "{entry_point} is a penalized fit and needs a group-LASSO request \
                     (FitConfig::group_lasso; `mantra fit --group-lasso-request`) (issue #368)"
                )
            } else {
                format!(
                    "a group-LASSO request (FitConfig::group_lasso) is read only by the \
                     group-lasso optimizer; {entry_point} would ignore it (issue #368)"
                )
            }));
        }
        if penalized {
            // The proximal Newton iteration has its own stop and budget (the request's): every
            // declared knob of another family would be dropped.
            let mut dropped = Vec::new();
            if !self.stopping.is_default() {
                dropped.push("stopping");
            }
            if !self.saddle_audit.is_default() {
                dropped.push("saddle_audit");
            }
            if !self.latent_coordinates.is_default() {
                dropped.push("latent_coordinates");
            }
            if !self.trust_region_step.is_default() {
                dropped.push("trust_region_step");
            }
            if self.block_schedule.is_some() {
                dropped.push("block_schedule");
            }
            if !self.fixed_effect_metric.is_default() {
                dropped.push("fixed_effect_metric");
            }
            if !dropped.is_empty() {
                return Err(MantraError::Validation(format!(
                    "{entry_point} takes proximal Newton steps under its own stop, so {} would \
                     have no effect (issue #368); leave them at their defaults",
                    dropped.join(", ")
                )));
            }
            if self.population_prior.is_some() {
                return Err(MantraError::Unsupported(format!(
                    "{entry_point} does not read a population prior (issue #368): a penalized \
                     estimate under a prior is not an estimate this release names; fit the \
                     prior's maximum a posteriori estimate with another optimizer, or declare a \
                     `bayesian_group_lasso` factor and sample it"
                )));
            }
            return Ok(());
        }
        if search {
            // An unpolished search has no local step: a declared local knob would be dropped.
            // With a polish, each polish fit validates them against its own family.
            let polished = self
                .global_search
                .as_ref()
                .is_some_and(|request| request.polish.is_some());
            if !polished {
                let mut dropped = Vec::new();
                if !self.stopping.is_default() {
                    dropped.push("stopping");
                }
                if !self.saddle_audit.is_default() {
                    dropped.push("saddle_audit");
                }
                if !self.latent_coordinates.is_default() {
                    dropped.push("latent_coordinates");
                }
                if !self.trust_region_step.is_default() {
                    dropped.push("trust_region_step");
                }
                if self.block_schedule.is_some() {
                    dropped.push("block_schedule");
                }
                if !self.fixed_effect_metric.is_default() {
                    dropped.push("fixed_effect_metric");
                }
                if !dropped.is_empty() {
                    return Err(MantraError::Validation(format!(
                        "{entry_point} without a polish takes no local step, so {} would have no \
                         effect (issue #306); declare a polish or leave them at their defaults",
                        dropped.join(", ")
                    )));
                }
            }
            // The step is handed to the polish, and only rtr takes it: refused here, before any
            // candidate is scored, not once per polish fit (issue #413).
            if let Some(polish) = self
                .global_search
                .as_deref()
                .and_then(|request| request.polish.as_ref())
                .filter(|polish| polish.optimizer != crate::OptimizerKind::Rtr)
                .filter(|_| !self.trust_region_step.is_default())
            {
                return Err(MantraError::Validation(format!(
                    "trust_region_step = {} has no effect under {entry_point} polished by {}: \
                     only rtr takes a trust-region step it can replace (issue #413)",
                    self.trust_region_step.label(),
                    polish.optimizer.spec().name
                )));
            }
            return Ok(());
        }
        self.stopping.validate_for(family, entry_point)?;
        if self.block_schedule.is_some() && !crate::bfgs::is_quasi_newton(entry_point) {
            return Err(MantraError::Validation(format!(
                "block_schedule has no effect under {entry_point}: only bfgs and lbfgs take \
                 alternating blocks (issue #177)"
            )));
        }
        if family != crate::OptimizerFamily::TrustRegion && !self.trust_region_step.is_default() {
            return Err(MantraError::Validation(format!(
                "trust_region_step = {} has no effect under {entry_point}: only rtr takes a \
                 trust-region step it can replace (issue #413)",
                self.trust_region_step.label()
            )));
        }
        if family != crate::OptimizerFamily::JointTrustRegion
            && !self.latent_coordinates.is_default()
        {
            return Err(MantraError::Validation(format!(
                "latent_coordinates = {} has no effect under {entry_point}: only the joint \
                 simultaneous step carries the random effects as a state of the fit (issue #282)",
                self.latent_coordinates.label()
            )));
        }
        Ok(())
    }

    /// The covariance pivot floor this fit asked for, validated.
    pub(crate) fn covariance_pivot_floor(&self) -> Result<f64> {
        let value = self
            .covariance_pivot_floor
            .unwrap_or(COVARIANCE_PIVOT_FLOOR);
        if !(0.0..1.0).contains(&value) {
            return Err(MantraError::Validation(format!(
                "covariance_pivot_floor must be at least 0 and below 1, got {value}"
            )));
        }
        Ok(value)
    }

    /// The audit threshold this fit asked for, validated.
    pub(crate) fn conditional_hessian_flag_below(&self) -> Result<f64> {
        let value = self
            .conditional_hessian_flag_below
            .unwrap_or(crate::PRIOR_WHITENED_EIGENVALUE_FLAG_BELOW);
        if !value.is_finite() || value < 0.0 {
            return Err(MantraError::Validation(format!(
                "conditional_hessian_flag_below must be finite and not negative, got {value}"
            )));
        }
        Ok(value)
    }
}

/// The coordinates the joint simultaneous step carries each subject's random effects in (issue
/// #282): the two classical parameterizations of a hierarchical model.
///
/// With `eta` itself the state (`Centered`), the eta prior `0.5 eta' Omega(c)^-1 eta` is a
/// function of the covariance coordinates `c` and the observation term is not. That is the
/// better-conditioned Newton problem where each subject's data inform its random effects, and
/// the path the optimizer has always taken. As a variance combination goes to zero its partial
/// derivatives in `c` grow as the inverse of the collapsing pivot, the trust region's
/// block-diagonal metric no longer sees the descent direction, and the step stalls.
///
/// With `w` the state, `eta = B(c) w` and `B(c) B(c)^T = Omega(c)` (`NonCentered`), the prior is
/// `0.5 w'w` with no parameter and Omega enters through the point the observation term is
/// evaluated at. Nothing in it grows as a pivot collapses, so it follows a fit to a singular
/// covariance; it is the worse-conditioned problem where the data are informative, and takes
/// up to about three times the iterations there (36 for 11 on the study's `generic_ode`
/// fixture; `validation/joint_simultaneous_step/README.md`, section 3c).
///
/// Either way the fit stops on the gradient over `(theta, w)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum LatentCoordinates {
    /// The random effects themselves.
    #[default]
    Centered,
    /// The random effects in the basis that moves with their covariance's chart.
    NonCentered,
}

impl LatentCoordinates {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub(crate) fn label(&self) -> &'static str {
        match self {
            Self::Centered => "centered",
            Self::NonCentered => "non-centered",
        }
    }
}

impl std::str::FromStr for LatentCoordinates {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "centered" => Ok(Self::Centered),
            "non-centered" => Ok(Self::NonCentered),
            other => Err(format!(
                "unknown latent coordinates '{other}': expected centered or non-centered"
            )),
        }
    }
}

/// The fixed-effect block of the block-diagonal Fisher-type metric (issue #190).
///
/// `EtaZeroExpected` (`individual_expected_fim_at_eta_zero`) linearizes every subject at eta=0.
/// That point is structurally blind to any fixed parameter that acts only through the
/// random-effect distribution: a declared `random_effect_transforms` shape parameter has an
/// exactly-zero row there (`box_cox`, `heavy_tail`, `heavy_tail_t_dist`, `tukey_gh` are all the
/// identity-at-zero map `T(0) = 0` for every shape value) or one exactly collinear with the
/// typical value (`shash`, whose shape parameters only shift `T(0)`). The ridge then turns that
/// null direction into a ~`1/metric_ridge` inverse-metric blow-up. See
/// `validation/random_effect_transforms/metric_degeneracy/README.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum FixedEffectMetric {
    /// `individual_expected_fim_at_eta_zero` for every iteration — every release before issue
    /// #190's gate decision, unconditionally.
    EtaZeroExpected,
    /// Conditional (FOCE-style) Gauss–Newton `Jᵀ W J` at each subject's conditional mode at the
    /// accepted iterate (`conditional_gauss_newton_at_modes_decomposition`), for every iteration.
    ConditionalGaussNewton,
    /// `EtaZeroExpected`, except at an iterate where that block is numerically rank-deficient
    /// ([`fixed_effect_metric_is_degenerate`]), where the whole block is replaced by
    /// `ConditionalGaussNewton` — never a per-coordinate mix of the two sources. Identical to the
    /// historical eta=0 metric bit for bit wherever the eta=0 block has full numerical rank;
    /// every switch is counted and reported in `FitResult::fit_metric_provenance`. The default
    /// since issue #190's decision gate.
    #[default]
    Auto,
}

impl FixedEffectMetric {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub(crate) fn description(&self) -> &'static str {
        match self {
            Self::EtaZeroExpected => "individual_expected_fim_at_eta_zero",
            Self::ConditionalGaussNewton => {
                "conditional_gauss_newton at each subject's accepted-iterate conditional mode"
            }
            Self::Auto => {
                "auto: individual_expected_fim_at_eta_zero unless numerically rank-deficient \
                 (min correlation-Cholesky pivot below AUTO_FIXED_EFFECT_METRIC_PIVOT_FLOOR), \
                 then conditional_gauss_newton at each subject's accepted-iterate conditional mode \
                 for the whole block"
            }
        }
    }
}

impl std::str::FromStr for FixedEffectMetric {
    type Err = MantraError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "eta-zero" | "eta-zero-expected" | "eta_zero_expected" => Ok(Self::EtaZeroExpected),
            "conditional-gauss-newton" | "conditional_gauss_newton" => {
                Ok(Self::ConditionalGaussNewton)
            }
            "auto" => Ok(Self::Auto),
            _ => Err(MantraError::Validation(format!(
                "unknown fixed-effect metric '{s}'; expected one of 'eta-zero', \
                 'conditional-gauss-newton', 'auto'"
            ))),
        }
    }
}

/// `FixedEffectMetric::Auto`'s rank-deficiency threshold on the eta=0 block's correlation-matrix
/// Cholesky pivots. Each pivot is `1 - R²` of that coordinate regressed on the preceding ones, and
/// their product is the correlation matrix's determinant, so an exactly rank-deficient block has a
/// pivot at rounding-error level (`shash`'s `CL`/`epsilon`/`delta` collinearity measures ~`1e-16`)
/// while a full-rank but ill-conditioned block stays far above it. `1e-10` flags only numerical
/// rank deficiency — a direction the eta=0 metric carries essentially no information on — not
/// ordinary ill-conditioning, so `Auto` leaves every ordinary model on the default metric.
pub const AUTO_FIXED_EFFECT_METRIC_PIVOT_FLOOR: f64 = 1e-10;

// The same quantity `mantra_model::cholesky` tests (a pivot as a fraction of its diagonal entry),
// held to a stricter floor here because this is a rank decision and that is not (issue #278).
const _: () =
    assert!(AUTO_FIXED_EFFECT_METRIC_PIVOT_FLOOR > mantra_model::CHOLESKY_RELATIVE_PIVOT_FLOOR);

/// Whether a fixed-effect metric block is numerically rank-deficient in the sense
/// `FixedEffectMetric::Auto` switches on: a non-finite or non-positive diagonal, a diagonal
/// entry below `AUTO_FIXED_EFFECT_METRIC_PIVOT_FLOOR` relative to the largest (a coordinate the
/// block carries no information on), or a correlation-matrix Cholesky pivot below that floor (a
/// coordinate the block cannot distinguish from a combination of the others).
///
/// `units` are the block's chart units (`chart_units::fixed_chart_units`, issue #278). The
/// comparison of one diagonal entry with another is made between the entries of coordinates that
/// have a unit, each in its own: an entry of a `real`-domain coordinate is as large as the units
/// the parameter is written in make it, and is compared with nothing (it used to make every
/// other coordinate "uninformed" when the parameter was written in small enough units, and
/// itself in large enough ones). The correlation test has no units to begin with.
pub fn fixed_effect_metric_is_degenerate(values: &[Vec<f64>], units: &[ChartUnit]) -> bool {
    let rank = fixed_effect_metric_rank_diagnostic(values, units);
    rank.min_relative_diagonal <= AUTO_FIXED_EFFECT_METRIC_PIVOT_FLOOR
        || rank.min_correlation_pivot < AUTO_FIXED_EFFECT_METRIC_PIVOT_FLOOR
}

/// The two scale-invariant quantities [`fixed_effect_metric_is_degenerate`] thresholds, exposed
/// so evidence harnesses report exactly what `FixedEffectMetric::Auto` decides on.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FixedEffectMetricRankDiagnostic {
    /// Smallest diagonal entry relative to the largest (`0` for an exactly uninformed
    /// coordinate; `0` also when no diagonal entry is finite and positive).
    pub min_relative_diagonal: f64,
    /// Smallest Cholesky pivot of the correlation matrix — `1 - R²` of a coordinate regressed on
    /// the preceding ones. `0` when the correlation matrix cannot be formed or factored.
    pub min_correlation_pivot: f64,
}

pub fn fixed_effect_metric_rank_diagnostic(
    values: &[Vec<f64>],
    units: &[ChartUnit],
) -> FixedEffectMetricRankDiagnostic {
    let n = values.len();
    let degenerate = FixedEffectMetricRankDiagnostic {
        min_relative_diagonal: 0.0,
        min_correlation_pivot: 0.0,
    };
    if n == 0 {
        return FixedEffectMetricRankDiagnostic {
            min_relative_diagonal: 1.0,
            min_correlation_pivot: 1.0,
        };
    }
    let max_diagonal = (0..n).map(|i| values[i][i]).fold(0.0_f64, f64::max);
    if !max_diagonal.is_finite() || max_diagonal <= 0.0 {
        return degenerate;
    }
    if (0..n).any(|i| !values[i][i].is_finite() || values[i][i] <= 0.0) {
        return degenerate;
    }
    // In chart units, among the coordinates that have one.
    let in_units: Vec<f64> = (0..n)
        .filter_map(|i| units[i].in_chart_units(values[i][i]))
        .collect();
    let largest = in_units.iter().copied().fold(0.0_f64, f64::max);
    let min_relative_diagonal = in_units
        .iter()
        .map(|value| value / largest)
        .fold(1.0_f64, f64::min);
    let scale: Vec<f64> = (0..n).map(|i| values[i][i].sqrt()).collect();
    let correlation: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| values[i][j] / (scale[i] * scale[j]))
                .collect()
        })
        .collect();
    let min_correlation_pivot = match cholesky(&correlation) {
        Ok(lower) => (0..n)
            .map(|i| lower[i][i] * lower[i][i])
            .fold(f64::INFINITY, f64::min),
        Err(_) => 0.0,
    };
    FixedEffectMetricRankDiagnostic {
        min_relative_diagonal,
        min_correlation_pivot,
    }
}
