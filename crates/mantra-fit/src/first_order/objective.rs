//! Which population objective a fit optimizes, and the declared rules of the first-order
//! Fisher-Rao recovery step (issue #305).

use mantra_information::first_order_gaussian::GaussianLaw;
use mantra_information::linearization::LinearizationPoint;
use mantra_information::prior_moment_gaussian::PriorMomentRule;
use mantra_information::FirstOrderInformationVariant;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{FitConfig, OptimizerKind};

/// The population objective a fit optimizes: an analysis request, never model grammar. The
/// default is the subject-marginal integral `FitConfig::marginal_approximation` approximates
/// (`LaplaceContinuous` or adaptive Gauss-Hermite), every release before issue #305, and it
/// serializes to nothing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PopulationObjective {
    /// The marginal integral of each subject, approximated as `marginal_approximation` declares.
    #[default]
    MarginalIntegral,
    /// The first-order Gaussian marginal law of each subject's observations, linearized in the
    /// random effects at zero (`mantra_information::first_order_gaussian`). A named approximation:
    /// not `LaplaceContinuous`, not a lower-order Laplace term, not FOCE/FOCEI. Only
    /// [`OptimizerKind::FullFisherRaoTrustRegion`] optimizes it.
    FirstOrderGaussianContinuous {
        /// The Fisher information the step's metric is: `full` (the default) or the experimental
        /// `block_diagonal` comparator, which never replaces it silently.
        #[serde(default, skip_serializing_if = "is_full")]
        information: FirstOrderInformationVariant,
    },
    /// The Gaussian law of each subject's observations linearized in the random effects at its
    /// exact conditional mode, mean and covariance differentiated through the mode, with the
    /// residual variance at the population prediction (issue #222,
    /// `mantra_information::first_order_gaussian`). A named approximation: not
    /// `LaplaceContinuous`, and no claim of compatibility with any other tool's FOCE. Only
    /// [`OptimizerKind::FullFisherRaoTrustRegion`] optimizes it.
    FirstOrderConditionalGaussianContinuous {
        #[serde(default, skip_serializing_if = "is_full")]
        information: FirstOrderInformationVariant,
    },
    /// The Gaussian projection of each subject's marginal observation law: the observed records'
    /// prior moments under a fixed product Gauss-Hermite rule in the prior's whitened coordinates
    /// (issue #222, research pilot, `mantra_information::prior_moment_gaussian`). A named law, not
    /// an approximation of `LaplaceContinuous` or of the marginal likelihood; declared for
    /// single-level plans of at most three random effects with an additive residual. Only
    /// [`OptimizerKind::FullFisherRaoTrustRegion`] optimizes it.
    PriorMomentGaussianContinuous {
        #[serde(default)]
        rule: PriorMomentRule,
        #[serde(default, skip_serializing_if = "is_full")]
        information: FirstOrderInformationVariant,
    },
    /// The iterative two-stage recovery stage (issue #307, `docs/iterative-two-stage.md`): an EM
    /// iteration with a Gaussian E-step at each subject's conditional mode, a moment update of
    /// Omega and the declared `ConditionalGaussianMomentSurrogate` for the other parameters, whose
    /// every iterate is evaluated by `LaplaceContinuous`. Not `LaplaceContinuous`, not FOCE/FOCEI,
    /// not NONMEM's ITS. Only [`OptimizerKind::IterativeTwoStage`] runs it.
    IterativeTwoStageGaussian,
    /// The SAEM reference stage (issue #54, `docs/saem.md`): stochastic-approximation EM, its
    /// E-step Metropolis-Hastings chains on each subject's conditional distribution, its M-step
    /// the shared one. It targets the marginal likelihood without computing it; its final iterate
    /// is scored once by the declared evaluator. A reference pathway, not another tool's SAEM.
    /// Only [`OptimizerKind::Saem`] runs it.
    StochasticApproximationEm,
    /// The importance-sampling evaluation (issue #54, `docs/saem.md`): a Monte Carlo estimate of
    /// the exact marginal likelihood at the point given, each subject's integral sampled from a
    /// proposal at its conditional mode. Never `LaplaceContinuous`; no parameter moves. Only
    /// [`OptimizerKind::ImportanceSampling`] runs it.
    ImportanceSamplingContinuous,
    /// Importance-sampling EM (issue #304, `docs/importance-em.md`): Monte Carlo EM whose E-step
    /// is an importance sample of each subject's conditional distribution and whose M-step is the
    /// shared one, each step accepted by an ascent rule. It targets the marginal likelihood; its
    /// final iterate is scored by the evaluation-only importance estimate. Not another tool's
    /// IMP. Only [`OptimizerKind::ImportanceEm`] runs it.
    ImportanceSamplingEm,
    /// The negative evidence lower bound under one Gaussian posterior per subject (issue #55,
    /// `docs/variational.md`), research. A bound on the marginal negative log-likelihood, never
    /// that likelihood and never `LaplaceContinuous`. Only [`OptimizerKind::Variational`] runs it.
    GaussianVariationalBound,
    /// The joint posterior of the population parameters and every subject's random effects under
    /// a declared population prior (issue #304, `docs/posterior-sampling.md`), sampled by
    /// [`OptimizerKind::Nuts`] or [`OptimizerKind::MetropolisGibbs`]: draws, never an estimate.
    /// Not another tool's BAYES.
    BayesianJointContinuous,
    /// The population likelihood under a discrete mixing distribution of the random effects
    /// (issue #304, `docs/nonparametric.md`), every subject's integral a finite sum over a support
    /// estimated by [`OptimizerKind::Npag`]. Not Pmetrics's or another tool's NPAG.
    DiscreteMixingContinuous,
}

/// Which population objective a fit is asked for, without the settings a Gaussian law carries:
/// one per [`PopulationObjective`] variant, in its order (issue #339). The CLI's
/// `--population-objective` values, their parse and the optimizer support each one needs are read
/// from here, so a new objective is a compile error at each, never a fall-through.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PopulationObjectiveChoice {
    MarginalIntegral,
    FirstOrderGaussianContinuous,
    FirstOrderConditionalGaussianContinuous,
    PriorMomentGaussianContinuous,
    IterativeTwoStageGaussian,
    StochasticApproximationEm,
    ImportanceSamplingContinuous,
    ImportanceSamplingEm,
    GaussianVariationalBound,
    BayesianJointContinuous,
    DiscreteMixingContinuous,
}

impl PopulationObjectiveChoice {
    pub const ALL: [Self; 11] = [
        Self::MarginalIntegral,
        Self::FirstOrderGaussianContinuous,
        Self::FirstOrderConditionalGaussianContinuous,
        Self::PriorMomentGaussianContinuous,
        Self::IterativeTwoStageGaussian,
        Self::StochasticApproximationEm,
        Self::ImportanceSamplingContinuous,
        Self::ImportanceSamplingEm,
        Self::GaussianVariationalBound,
        Self::BayesianJointContinuous,
        Self::DiscreteMixingContinuous,
    ];

    /// Every `--population-objective` spelling, in [`Self::ALL`]'s order.
    pub const FLAGS: [&'static str; 11] = {
        let mut flags = [""; 11];
        let mut i = 0;
        while i < 11 {
            flags[i] = Self::ALL[i].flag();
            i += 1;
        }
        flags
    };

    /// The spellings of the objectives a population evaluation can evaluate (`evaluable`), in
    /// [`Self::ALL`]'s order.
    pub const EVALUABLE_FLAGS: [&'static str; 4] = {
        let mut flags = [""; 4];
        let (mut i, mut k) = (0, 0);
        while i < 11 {
            if Self::ALL[i].evaluable() {
                flags[k] = Self::ALL[i].flag();
                k += 1;
            }
            i += 1;
        }
        assert!(k == 4, "EVALUABLE_FLAGS holds every evaluable objective");
        flags
    };

    /// The `--population-objective` spelling.
    pub const fn flag(self) -> &'static str {
        match self {
            Self::MarginalIntegral => "marginal-integral",
            Self::FirstOrderGaussianContinuous => "first-order-gaussian-continuous",
            Self::FirstOrderConditionalGaussianContinuous => {
                "first-order-conditional-gaussian-continuous"
            }
            Self::PriorMomentGaussianContinuous => "prior-moment-gaussian-continuous",
            Self::IterativeTwoStageGaussian => "iterative-two-stage-gaussian",
            Self::StochasticApproximationEm => "stochastic-approximation-em",
            Self::ImportanceSamplingContinuous => "importance-sampling-continuous",
            Self::ImportanceSamplingEm => "importance-sampling-em",
            Self::GaussianVariationalBound => "gaussian-variational-bound",
            Self::BayesianJointContinuous => "bayesian-joint-continuous",
            Self::DiscreteMixingContinuous => "discrete-mixing-continuous",
        }
    }

    pub fn from_flag(flag: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|choice| choice.flag() == flag)
    }

    /// Whether `evaluate-population` evaluates it: the marginal integral and the three Gaussian
    /// laws of the records. A stage's objective is its own run's, never a standalone evaluation.
    pub const fn evaluable(self) -> bool {
        match self {
            Self::MarginalIntegral
            | Self::FirstOrderGaussianContinuous
            | Self::FirstOrderConditionalGaussianContinuous
            | Self::PriorMomentGaussianContinuous => true,
            Self::IterativeTwoStageGaussian
            | Self::StochasticApproximationEm
            | Self::ImportanceSamplingContinuous
            | Self::ImportanceSamplingEm
            | Self::GaussianVariationalBound
            | Self::BayesianJointContinuous
            | Self::DiscreteMixingContinuous => false,
        }
    }

    /// The objective an optimizer must support to run it. The three Gaussian laws of the records
    /// are one class on the optimizer side (`full-fisher-rao-trust-region` optimizes each).
    pub const fn support(self) -> crate::ObjectiveSupport {
        use crate::ObjectiveSupport as S;
        match self {
            Self::MarginalIntegral => S::MarginalIntegral,
            Self::FirstOrderGaussianContinuous
            | Self::FirstOrderConditionalGaussianContinuous
            | Self::PriorMomentGaussianContinuous => S::FirstOrderGaussian,
            Self::IterativeTwoStageGaussian => S::IterativeTwoStageGaussian,
            Self::StochasticApproximationEm => S::StochasticApproximationEm,
            Self::ImportanceSamplingContinuous => S::ImportanceSamplingContinuous,
            Self::ImportanceSamplingEm => S::ImportanceSamplingEm,
            Self::GaussianVariationalBound => S::GaussianVariationalBound,
            Self::BayesianJointContinuous => S::BayesianJointContinuous,
            Self::DiscreteMixingContinuous => S::DiscreteMixingContinuous,
        }
    }

    /// The objective itself where the choice carries no settings; `None` for the three Gaussian
    /// laws, whose information variant (and rule) the caller declares.
    pub const fn settingless(self) -> Option<PopulationObjective> {
        match self {
            Self::MarginalIntegral => Some(PopulationObjective::MarginalIntegral),
            Self::FirstOrderGaussianContinuous
            | Self::FirstOrderConditionalGaussianContinuous
            | Self::PriorMomentGaussianContinuous => None,
            Self::IterativeTwoStageGaussian => Some(PopulationObjective::IterativeTwoStageGaussian),
            Self::StochasticApproximationEm => Some(PopulationObjective::StochasticApproximationEm),
            Self::ImportanceSamplingContinuous => {
                Some(PopulationObjective::ImportanceSamplingContinuous)
            }
            Self::ImportanceSamplingEm => Some(PopulationObjective::ImportanceSamplingEm),
            Self::GaussianVariationalBound => Some(PopulationObjective::GaussianVariationalBound),
            Self::BayesianJointContinuous => Some(PopulationObjective::BayesianJointContinuous),
            Self::DiscreteMixingContinuous => Some(PopulationObjective::DiscreteMixingContinuous),
        }
    }
}

fn is_full(variant: &FirstOrderInformationVariant) -> bool {
    *variant == FirstOrderInformationVariant::Full
}

impl PopulationObjective {
    pub fn is_default(&self) -> bool {
        *self == Self::MarginalIntegral
    }

    /// The objective without its settings (issue #339).
    pub fn choice(&self) -> PopulationObjectiveChoice {
        use PopulationObjectiveChoice as C;
        match self {
            Self::MarginalIntegral => C::MarginalIntegral,
            Self::FirstOrderGaussianContinuous { .. } => C::FirstOrderGaussianContinuous,
            Self::FirstOrderConditionalGaussianContinuous { .. } => {
                C::FirstOrderConditionalGaussianContinuous
            }
            Self::PriorMomentGaussianContinuous { .. } => C::PriorMomentGaussianContinuous,
            Self::IterativeTwoStageGaussian => C::IterativeTwoStageGaussian,
            Self::StochasticApproximationEm => C::StochasticApproximationEm,
            Self::ImportanceSamplingContinuous => C::ImportanceSamplingContinuous,
            Self::ImportanceSamplingEm => C::ImportanceSamplingEm,
            Self::GaussianVariationalBound => C::GaussianVariationalBound,
            Self::BayesianJointContinuous => C::BayesianJointContinuous,
            Self::DiscreteMixingContinuous => C::DiscreteMixingContinuous,
        }
    }

    /// The objective an optimizer must support to run this one.
    pub fn support(&self) -> crate::ObjectiveSupport {
        self.choice().support()
    }

    /// A first-order law's information variant, `None` for every other objective.
    pub fn first_order(&self) -> Option<FirstOrderInformationVariant> {
        self.first_order_law().map(|(_, information)| information)
    }

    /// The Gaussian law of the records a first-order-type objective is (issues #305, #222) and its
    /// information variant, `None` for every other objective.
    pub fn first_order_law(&self) -> Option<(GaussianLaw, FirstOrderInformationVariant)> {
        match *self {
            Self::FirstOrderGaussianContinuous { information } => Some((
                GaussianLaw::Linearized(LinearizationPoint::Zero),
                information,
            )),
            Self::FirstOrderConditionalGaussianContinuous { information } => Some((
                GaussianLaw::Linearized(LinearizationPoint::ConditionalMode),
                information,
            )),
            Self::PriorMomentGaussianContinuous { rule, information } => {
                Some((GaussianLaw::PriorMoment(rule), information))
            }
            Self::MarginalIntegral
            | Self::IterativeTwoStageGaussian
            | Self::StochasticApproximationEm
            | Self::ImportanceSamplingContinuous
            | Self::ImportanceSamplingEm
            | Self::GaussianVariationalBound
            | Self::BayesianJointContinuous
            | Self::DiscreteMixingContinuous => None,
        }
    }

    /// The objective whose law is `law` with `information`.
    pub fn of_law(law: GaussianLaw, information: FirstOrderInformationVariant) -> Self {
        match law {
            GaussianLaw::Linearized(point) => Self::first_order_at(point, information),
            GaussianLaw::PriorMoment(rule) => {
                Self::PriorMomentGaussianContinuous { rule, information }
            }
        }
    }

    /// The first-order law at `point` with `information`.
    pub fn first_order_at(
        point: LinearizationPoint,
        information: FirstOrderInformationVariant,
    ) -> Self {
        match point {
            LinearizationPoint::Zero => Self::FirstOrderGaussianContinuous { information },
            LinearizationPoint::ConditionalMode => {
                Self::FirstOrderConditionalGaussianContinuous { information }
            }
        }
    }

    /// Whether the objective is the iterative two-stage stage's (issue #307).
    pub fn is_iterative_two_stage(&self) -> bool {
        *self == Self::IterativeTwoStageGaussian
    }

    /// Whether the objective is the SAEM reference stage's (issue #54).
    pub fn is_saem(&self) -> bool {
        *self == Self::StochasticApproximationEm
    }

    /// Whether the objective is the importance-sampling evaluation's (issue #54).
    pub fn is_importance_sampling(&self) -> bool {
        *self == Self::ImportanceSamplingContinuous
    }

    /// Whether the objective is the importance-sampling EM stage's (issue #304).
    pub fn is_importance_em(&self) -> bool {
        *self == Self::ImportanceSamplingEm
    }

    /// Whether the objective is the variational stage's (issue #55).
    pub fn is_variational(&self) -> bool {
        *self == Self::GaussianVariationalBound
    }

    /// Whether the objective is the posterior samplers' (issue #304).
    pub fn is_posterior_sampling(&self) -> bool {
        *self == Self::BayesianJointContinuous
    }

    /// Whether the objective is NPAG's (issue #304).
    pub fn is_discrete_mixing(&self) -> bool {
        *self == Self::DiscreteMixingContinuous
    }

    /// [`Self::name`] under `map(..)` when a population prior is declared: the name a fit under
    /// `config` reports for the objective it minimizes (issue #202).
    pub fn declared_name(&self, config: &FitConfig) -> String {
        let name = self.name(config);
        if config.group_lasso.is_some() {
            // A penalized fit (issue #368), which reads no population prior.
            crate::group_lasso::lasso_objective_name(&name)
        } else if config.population_prior.is_some() {
            crate::population_prior::map_objective_name(&name)
        } else {
            name
        }
    }

    /// The objective's name as a result reports it; the marginal integral's is its
    /// approximation's.
    pub fn name(&self, config: &FitConfig) -> String {
        match self {
            Self::MarginalIntegral => config.marginal_approximation.objective_name().to_string(),
            Self::FirstOrderGaussianContinuous { .. } => {
                mantra_information::FIRST_ORDER_GAUSSIAN_OBJECTIVE.into()
            }
            Self::FirstOrderConditionalGaussianContinuous { .. } => {
                mantra_information::FIRST_ORDER_CONDITIONAL_GAUSSIAN_OBJECTIVE.into()
            }
            Self::PriorMomentGaussianContinuous { .. } => {
                mantra_information::prior_moment_gaussian::PRIOR_MOMENT_GAUSSIAN_OBJECTIVE.into()
            }
            Self::IterativeTwoStageGaussian => {
                crate::iterative_two_stage::ITERATIVE_TWO_STAGE_OBJECTIVE.into()
            }
            Self::StochasticApproximationEm => crate::saem::SAEM_OBJECTIVE.into(),
            Self::ImportanceSamplingContinuous => {
                crate::importance::IMPORTANCE_SAMPLING_OBJECTIVE.into()
            }
            Self::ImportanceSamplingEm => crate::importance_em::IMPORTANCE_EM_OBJECTIVE.into(),
            Self::GaussianVariationalBound => crate::variational::GAUSSIAN_VARIATIONAL_BOUND.into(),
            Self::BayesianJointContinuous => {
                crate::posterior_sampling::POSTERIOR_SAMPLING_OBJECTIVE.into()
            }
            Self::DiscreteMixingContinuous => {
                crate::nonparametric::DISCRETE_MIXING_OBJECTIVE.into()
            }
        }
    }
}

/// How the first-order fitter globalizes its natural-gradient direction. The trust region is the
/// recovery step; the other two are experimental comparators of issue #305's ablation and never
/// replace it silently.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FisherRaoStepControl {
    /// The natural-gradient step scaled into a trust region of the metric's own norm.
    #[default]
    TrustRegion,
    /// The natural-gradient direction under the shared Armijo backtracking rules
    /// (`StoppingPolicy::armijo_*`, the descent optimizers' defaults).
    LineSearch,
    /// A BFGS direction in the chart's raw coordinates under the same backtracking rules: no
    /// Fisher scaling at all (the metric is still factored and reported).
    ChartQuasiNewton,
}

impl FisherRaoStepControl {
    pub fn name(self) -> &'static str {
        match self {
            Self::TrustRegion => "trust_region",
            Self::LineSearch => "line_search",
            Self::ChartQuasiNewton => "chart_quasi_newton",
        }
    }
}

/// The declared rules of the first-order recovery step. Every number is stated here and in the
/// result; none is a universal cutoff. The `provisional_v0` preset is the historical trust-region
/// rule of the marginal fitters (shrink by a quarter under a ratio of a quarter, double over three
/// quarters at the boundary), not yet calibrated for this objective: issue #305's pilot calibrates
/// it and its preregistration freezes it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FisherRaoTrustRegionPolicy {
    /// The name of the rules, `provisional_v0` unless declared otherwise.
    pub preset: String,
    /// Whether these rules were calibrated for this objective. `provisional_v0` was not.
    pub calibrated: bool,
    #[serde(default)]
    pub step_control: FisherRaoStepControl,
    /// The first radius, in the metric's own norm `|s|_G` (an information distance).
    pub initial_radius: f64,
    /// A trial is accepted when its ratio of actual to predicted reduction exceeds this.
    pub acceptance_ratio: f64,
    /// Under this ratio (or on a refused trial) the radius is multiplied by `shrink_factor`.
    pub shrink_below: f64,
    pub shrink_factor: f64,
    /// Over this ratio, with the step at the boundary, the radius is multiplied by `grow_factor`.
    pub grow_above: f64,
    pub grow_factor: f64,
    pub radius_min: f64,
    pub radius_max: f64,
    /// Evaluations of the objective (start and trials) before the episode stops.
    pub max_evaluations: usize,
}

impl Default for FisherRaoTrustRegionPolicy {
    fn default() -> Self {
        Self {
            preset: "provisional_v0".into(),
            calibrated: false,
            step_control: FisherRaoStepControl::TrustRegion,
            initial_radius: 1.0,
            acceptance_ratio: crate::stopping_policy::DEFAULT_ACCEPTANCE_RATIO,
            shrink_below: 0.25,
            shrink_factor: 0.25,
            grow_above: 0.75,
            grow_factor: 2.0,
            radius_min: 1e-10,
            radius_max: 1e4,
            max_evaluations: 500,
        }
    }
}

impl FisherRaoTrustRegionPolicy {
    pub(crate) fn validate(&self) -> Result<()> {
        let positive = [
            ("initial_radius", self.initial_radius),
            ("shrink_factor", self.shrink_factor),
            ("grow_factor", self.grow_factor),
            ("radius_min", self.radius_min),
            ("radius_max", self.radius_max),
        ];
        for (name, value) in positive {
            if !(value.is_finite() && value > 0.0) {
                return Err(MantraError::Validation(format!(
                    "fisher_rao.{name} must be a positive finite number, got {value}"
                )));
            }
        }
        if !(self.shrink_factor < 1.0 && self.grow_factor > 1.0) {
            return Err(MantraError::Validation(
                "fisher_rao.shrink_factor must be below one and grow_factor above one".into(),
            ));
        }
        if !(self.acceptance_ratio.is_finite()
            && self.acceptance_ratio >= 0.0
            && self.acceptance_ratio <= self.shrink_below
            && self.shrink_below < self.grow_above)
        {
            return Err(MantraError::Validation(format!(
                "fisher_rao thresholds must satisfy 0 <= acceptance_ratio ({}) <= shrink_below ({}) \
                 < grow_above ({})",
                self.acceptance_ratio, self.shrink_below, self.grow_above
            )));
        }
        if !(self.radius_min <= self.initial_radius && self.initial_radius <= self.radius_max) {
            return Err(MantraError::Validation(
                "fisher_rao radii must satisfy radius_min <= initial_radius <= radius_max".into(),
            ));
        }
        if self.max_evaluations == 0 {
            return Err(MantraError::Validation(
                "fisher_rao.max_evaluations must be at least one".into(),
            ));
        }
        Ok(())
    }
}

/// [`validate_population_objective`] on a plan of `structure` (issue #315): the conditional law's
/// mode differentiation and the prior-moment rule are single-level. Every other objective is
/// defined wherever its optimizer lists the structure.
pub(crate) fn validate_population_objective_for(
    optimizer: OptimizerKind,
    config: &FitConfig,
    structure: mantra_engine::LatentStructure,
) -> Result<()> {
    validate_population_objective(optimizer, config)?;
    if structure != mantra_engine::LatentStructure::SingleLevel
        && matches!(
            config.population_objective,
            PopulationObjective::FirstOrderConditionalGaussianContinuous { .. }
                | PopulationObjective::PriorMomentGaussianContinuous { .. }
        )
    {
        return Err(MantraError::Unsupported(format!(
            "{} is defined for single-level plans; this plan is {} (issue #315)",
            config.population_objective.name(config),
            structure.name()
        )));
    }
    Ok(())
}

/// Refuses, by name, an optimizer and objective that do not belong together, and every request
/// the first-order fitter would ignore. Called by every marginal fitter's dispatcher and by the
/// first-order fitter.
pub(crate) fn validate_population_objective(
    optimizer: OptimizerKind,
    config: &FitConfig,
) -> Result<()> {
    // What the objective needs and what the optimizer supports, both from the one catalog of
    // supports (issue #339).
    use crate::ObjectiveSupport as S;
    let declared = config.population_objective.support();
    let support = optimizer.spec().objective;
    let first_order = declared == S::FirstOrderGaussian;
    let iterative = declared == S::IterativeTwoStageGaussian;
    let saem = declared == S::StochasticApproximationEm;
    let importance = declared == S::ImportanceSamplingContinuous;
    let importance_em = declared == S::ImportanceSamplingEm;
    let variational = declared == S::GaussianVariationalBound;
    let posterior = declared == S::BayesianJointContinuous;
    let discrete = declared == S::DiscreteMixingContinuous;
    let fits_first_order = support == S::FirstOrderGaussian;
    let fits_iterative = support == S::IterativeTwoStageGaussian;
    let fits_saem = support == S::StochasticApproximationEm;
    let fits_importance = support == S::ImportanceSamplingContinuous;
    let fits_importance_em = support == S::ImportanceSamplingEm;
    let fits_variational = support == S::GaussianVariationalBound;
    let fits_posterior = support == S::BayesianJointContinuous;
    let fits_discrete = support == S::DiscreteMixingContinuous;
    if first_order && !fits_first_order {
        return Err(MantraError::Validation(format!(
            "{} optimizes {}; the {} objective is optimized only by \
             full-fisher-rao-trust-region (issue #305)",
            optimizer.name(),
            if fits_iterative {
                "the IterativeTwoStageGaussian stage"
            } else if fits_saem {
                "the StochasticApproximationEm stage"
            } else if fits_importance {
                "the ImportanceSamplingContinuous evaluation"
            } else if fits_importance_em {
                "the ImportanceSamplingEm stage"
            } else if fits_variational {
                "the GaussianVariationalBound stage"
            } else if fits_posterior {
                "the BayesianJointContinuous posterior (it samples it)"
            } else if fits_discrete {
                "the DiscreteMixingContinuous support distribution"
            } else {
                "the subject-marginal integral"
            },
            config.population_objective.name(config)
        )));
    }
    if fits_first_order && !first_order {
        return Err(MantraError::Validation(format!(
            "{} optimizes a Gaussian law of the records (FirstOrderGaussianContinuous, \
             FirstOrderConditionalGaussianContinuous or PriorMomentGaussianContinuous); declare \
             one (FitConfig::population_objective; `--population-objective \
             first-order-gaussian-continuous`) (issues #305, #222)",
            optimizer.name()
        )));
    }
    if iterative && !fits_iterative {
        return Err(MantraError::Validation(format!(
            "{} does not run the IterativeTwoStageGaussian stage, which only iterative-two-stage \
             does (issue #307)",
            optimizer.name()
        )));
    }
    if fits_iterative && !iterative {
        return Err(MantraError::Validation(format!(
            "{} runs the IterativeTwoStageGaussian stage; declare it \
             (FitConfig::population_objective; `--population-objective \
             iterative-two-stage-gaussian`) (issue #307)",
            optimizer.name()
        )));
    }
    if saem && !fits_saem {
        return Err(MantraError::Validation(format!(
            "{} does not run the StochasticApproximationEm stage, which only saem does (issue #54)",
            optimizer.name()
        )));
    }
    if fits_saem && !saem {
        return Err(MantraError::Validation(format!(
            "{} runs the StochasticApproximationEm stage; declare it \
             (FitConfig::population_objective; `--population-objective \
             stochastic-approximation-em`) (issue #54)",
            optimizer.name()
        )));
    }
    if importance && !fits_importance {
        return Err(MantraError::Validation(format!(
            "{} does not run the ImportanceSamplingContinuous evaluation, which only \
             importance-sampling does (issue #54)",
            optimizer.name()
        )));
    }
    if fits_importance && !importance {
        return Err(MantraError::Validation(format!(
            "{} runs the ImportanceSamplingContinuous evaluation; declare it \
             (FitConfig::population_objective; `--population-objective \
             importance-sampling-continuous`) (issue #54)",
            optimizer.name()
        )));
    }
    if importance_em && !fits_importance_em {
        return Err(MantraError::Validation(format!(
            "{} does not run the ImportanceSamplingEm stage, which only importance-em does \
             (issue #304)",
            optimizer.name()
        )));
    }
    if fits_importance_em && !importance_em {
        return Err(MantraError::Validation(format!(
            "{} runs the ImportanceSamplingEm stage; declare it \
             (FitConfig::population_objective; `--population-objective \
             importance-sampling-em`) (issue #304)",
            optimizer.name()
        )));
    }
    if variational && !fits_variational {
        return Err(MantraError::Validation(format!(
            "{} does not run the GaussianVariationalBound stage, which only variational does \
             (issue #55)",
            optimizer.name()
        )));
    }
    if fits_variational && !variational {
        return Err(MantraError::Validation(format!(
            "{} runs the GaussianVariationalBound stage; declare it \
             (FitConfig::population_objective; `--population-objective \
             gaussian-variational-bound`) (issue #55)",
            optimizer.name()
        )));
    }
    if posterior && !fits_posterior {
        return Err(MantraError::Validation(format!(
            "{} does not sample the BayesianJointContinuous posterior, which only nuts and \
             metropolis-gibbs do (issue #304)",
            optimizer.name()
        )));
    }
    if fits_posterior && !posterior {
        return Err(MantraError::Validation(format!(
            "{} samples the BayesianJointContinuous posterior; declare it \
             (FitConfig::population_objective; `--population-objective \
             bayesian-joint-continuous`) (issue #304)",
            optimizer.name()
        )));
    }
    if discrete && !fits_discrete {
        return Err(MantraError::Validation(format!(
            "{} does not estimate the DiscreteMixingContinuous support distribution, which only \
             npag does (issue #304)",
            optimizer.name()
        )));
    }
    if fits_discrete && !discrete {
        return Err(MantraError::Validation(format!(
            "{} estimates the DiscreteMixingContinuous support distribution; declare it \
             (FitConfig::population_objective; `--population-objective \
             discrete-mixing-continuous`) (issue #304)",
            optimizer.name()
        )));
    }
    if !discrete && config.support_distribution.is_some() {
        return Err(MantraError::Validation(
            "support_distribution rules are read only by NPAG (npag, issue #304)".into(),
        ));
    }
    if !posterior && config.posterior_sampling.is_some() {
        return Err(MantraError::Validation(
            "posterior_sampling rules are read only by the posterior samplers (nuts, \
             metropolis-gibbs, issue #304)"
                .into(),
        ));
    }
    if !variational && config.variational.is_some() {
        return Err(MantraError::Validation(
            "variational rules are read only by the variational stage (variational, issue #55)"
                .into(),
        ));
    }
    if !importance_em && config.importance_em.is_some() {
        return Err(MantraError::Validation(
            "importance_em rules are read only by the importance-sampling EM stage \
             (importance-em, issue #304)"
                .into(),
        ));
    }
    if !importance && config.importance_sampling.is_some() {
        return Err(MantraError::Validation(
            "importance_sampling rules are read only by the importance-sampling evaluation \
             (importance-sampling, issue #54)"
                .into(),
        ));
    }
    if !saem && config.saem.is_some() {
        return Err(MantraError::Validation(
            "saem rules are read only by the SAEM reference stage (saem, issue #54)".into(),
        ));
    }
    if !first_order && config.fisher_rao.is_some() {
        return Err(MantraError::Validation(
            "fisher_rao rules are read only by the first-order recovery step \
             (full-fisher-rao-trust-region, issue #305)"
                .into(),
        ));
    }
    if !iterative && config.iterative_two_stage.is_some() {
        return Err(MantraError::Validation(
            "iterative_two_stage rules are read only by the iterative two-stage stage \
             (iterative-two-stage, issue #307)"
                .into(),
        ));
    }
    if !first_order
        && !iterative
        && !saem
        && !importance
        && !importance_em
        && !variational
        && !posterior
        && !discrete
    {
        return Ok(());
    }
    let mut ignored = Vec::new();
    if !config.marginal_approximation.is_default() {
        ignored.push("marginal_approximation");
    }
    if config.global_search.is_some() {
        ignored.push("global_search");
    }
    if !config.saddle_audit.is_default() {
        ignored.push("saddle_audit");
    }
    if !config.latent_coordinates.is_default() {
        ignored.push("latent_coordinates");
    }
    if config.block_schedule.is_some() {
        ignored.push("block_schedule");
    }
    if !config.fixed_effect_metric.is_default() {
        ignored.push("fixed_effect_metric");
    }
    match config.population_objective.first_order_law() {
        Some((
            GaussianLaw::Linearized(LinearizationPoint::Zero) | GaussianLaw::PriorMoment(_),
            _,
        )) if config.conditional_hessian_flag_below.is_some()
            || config.stopping.conditional_hessian_stop_below.is_some() =>
        {
            ignored.push("conditional-Hessian audit (the objective has no Laplace blocks)");
        }
        // The conditional law audits its modes at the point it reports, with no per-iteration
        // stop (issue #222).
        Some((GaussianLaw::Linearized(LinearizationPoint::ConditionalMode), _))
            if config.stopping.conditional_hessian_stop_below.is_some() =>
        {
            ignored.push(
                "conditional_hessian_stop_below (the objective audits its conditional modes at \
                 the point it reports, with no per-iteration stop)",
            );
        }
        _ => {}
    }
    if (discrete || variational)
        && (config.conditional_hessian_flag_below.is_some()
            || config.stopping.conditional_hessian_stop_below.is_some())
    {
        ignored.push("conditional-Hessian audit (the objective has no Laplace blocks)");
    }
    if (iterative || saem || importance || importance_em || posterior)
        && config.stopping.conditional_hessian_stop_below.is_some()
    {
        ignored.push(
            "conditional_hessian_stop_below (the stage audits its Laplace blocks at the point it \
             reports, with no per-iteration stop)",
        );
    }
    if !ignored.is_empty() {
        return Err(MantraError::Validation(if first_order {
            match config.population_objective.first_order_law() {
                Some((GaussianLaw::Linearized(LinearizationPoint::ConditionalMode), _)) => format!(
                    "the FirstOrderConditionalGaussianContinuous objective linearizes at the \
                     LaplaceContinuous conditional mode and has no marginal approximation, so {} \
                     would have no effect (issue #222)",
                    ignored.join(", ")
                ),
                Some((GaussianLaw::PriorMoment(_), _)) => format!(
                    "the PriorMomentGaussianContinuous objective has no conditional-mode search and \
                     no marginal approximation, so {} would have no effect (issue #222)",
                    ignored.join(", ")
                ),
                Some((GaussianLaw::Linearized(LinearizationPoint::Zero), _)) | None => format!(
                    "the FirstOrderGaussianContinuous objective has no conditional-mode search and \
                     no marginal approximation, so {} would have no effect (issue #305)",
                    ignored.join(", ")
                ),
            }
        } else if discrete {
            format!(
                "the DiscreteMixingContinuous support distribution is estimated by the interior \
                 point and the adaptive grid, which take no metric, marginal approximation or \
                 search, so {} would have no effect (issue #304)",
                ignored.join(", ")
            )
        } else if variational {
            format!(
                "the GaussianVariationalBound stage moves one Gaussian posterior per subject and \
                 the shared parameters by its own declared schedule, so {} would have no effect \
                 (issue #55)",
                ignored.join(", ")
            )
        } else if posterior {
            format!(
                "the BayesianJointContinuous posterior is sampled by Markov chains, which take no \
                 metric, marginal approximation or search, so {} would have no effect (issue \
                 #304)",
                ignored.join(", ")
            )
        } else if importance_em {
            format!(
                "the ImportanceSamplingEm stage samples each subject's conditional distribution \
                 by importance and its M-step takes no metric, so {} would have no effect (issue \
                 #304)",
                ignored.join(", ")
            )
        } else if importance {
            format!(
                "the ImportanceSamplingContinuous evaluation samples each subject's integral at \
                 the point given and takes no step, so {} would have no effect (issue #54)",
                ignored.join(", ")
            )
        } else if saem {
            format!(
                "the StochasticApproximationEm stage samples each subject's conditional \
                 distribution and its M-step takes no metric, so {} would have no effect (issue \
                 #54)",
                ignored.join(", ")
            )
        } else {
            format!(
                "the IterativeTwoStageGaussian stage's E-step is the LaplaceContinuous evaluation \
                 and its M-step takes no metric, so {} would have no effect (issue #307)",
                ignored.join(", ")
            )
        }));
    }
    if let Some(rules) = &config.fisher_rao {
        rules.validate()?;
    }
    if let Some(rules) = &config.iterative_two_stage {
        rules.validate()?;
    }
    if let Some(rules) = &config.saem {
        rules.validate()?;
    }
    if let Some(rules) = &config.importance_sampling {
        rules.validate()?;
    }
    if let Some(rules) = &config.importance_em {
        rules.validate()?;
    }
    Ok(())
}

#[cfg(test)]
mod verdict_matrix {
    use super::*;

    /// Every optimizer against every objective, each verdict as `validate_population_objective`
    /// gives it (issue #339): frozen before its predicates were read from the one catalog of
    /// supports, so the move cannot change which pairs run or what a refusal says.
    /// `MANTRA_UPDATE_GOLDEN=1` rewrites the file.
    #[test]
    fn every_optimizer_and_objective_pair_keeps_its_frozen_verdict() {
        let information = FirstOrderInformationVariant::Full;
        let objectives = [
            ("marginal-integral", PopulationObjective::MarginalIntegral),
            (
                "first-order-gaussian-continuous",
                PopulationObjective::FirstOrderGaussianContinuous { information },
            ),
            (
                "first-order-conditional-gaussian-continuous",
                PopulationObjective::FirstOrderConditionalGaussianContinuous { information },
            ),
            (
                "prior-moment-gaussian-continuous",
                PopulationObjective::PriorMomentGaussianContinuous {
                    rule: PriorMomentRule::default(),
                    information,
                },
            ),
            (
                "iterative-two-stage-gaussian",
                PopulationObjective::IterativeTwoStageGaussian,
            ),
            (
                "stochastic-approximation-em",
                PopulationObjective::StochasticApproximationEm,
            ),
            (
                "importance-sampling-continuous",
                PopulationObjective::ImportanceSamplingContinuous,
            ),
            (
                "importance-sampling-em",
                PopulationObjective::ImportanceSamplingEm,
            ),
            (
                "gaussian-variational-bound",
                PopulationObjective::GaussianVariationalBound,
            ),
            (
                "bayesian-joint-continuous",
                PopulationObjective::BayesianJointContinuous,
            ),
            (
                "discrete-mixing-continuous",
                PopulationObjective::DiscreteMixingContinuous,
            ),
        ];
        let mut matrix = serde_json::Map::new();
        for optimizer in OptimizerKind::ALL {
            let mut row = serde_json::Map::new();
            for (flag, objective) in objectives {
                let config = FitConfig {
                    population_objective: objective,
                    ..FitConfig::default()
                };
                let verdict = match validate_population_objective(optimizer, &config) {
                    Ok(()) => "accepted".to_string(),
                    Err(error) => error.to_string(),
                };
                row.insert(flag.to_string(), serde_json::Value::String(verdict));
            }
            matrix.insert(optimizer.name().to_string(), serde_json::Value::Object(row));
        }
        let text = serde_json::to_string_pretty(&matrix).unwrap() + "\n";
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/golden/population_objective_verdicts.json"
        );
        if std::env::var_os("MANTRA_UPDATE_GOLDEN").is_some() {
            std::fs::create_dir_all(std::path::Path::new(path).parent().unwrap()).unwrap();
            std::fs::write(path, &text).unwrap();
        }
        assert_eq!(std::fs::read_to_string(path).unwrap(), text);
    }

    /// Each objective's choice, flag and support come from one exhaustive table (issue #339):
    /// the choice round-trips through its flag, the flag is the serde tag in kebab case, and a
    /// settingless choice is the objective itself.
    #[test]
    fn a_choice_round_trips_through_its_flag_and_names_its_objective() {
        assert_eq!(
            PopulationObjectiveChoice::FLAGS.len(),
            PopulationObjectiveChoice::ALL.len()
        );
        let information = FirstOrderInformationVariant::Full;
        for choice in PopulationObjectiveChoice::ALL {
            assert_eq!(
                PopulationObjectiveChoice::from_flag(choice.flag()),
                Some(choice)
            );
            let objective = choice.settingless().unwrap_or(match choice {
                PopulationObjectiveChoice::FirstOrderGaussianContinuous => {
                    PopulationObjective::FirstOrderGaussianContinuous { information }
                }
                PopulationObjectiveChoice::FirstOrderConditionalGaussianContinuous => {
                    PopulationObjective::FirstOrderConditionalGaussianContinuous { information }
                }
                _ => PopulationObjective::PriorMomentGaussianContinuous {
                    rule: PriorMomentRule::default(),
                    information,
                },
            });
            assert_eq!(objective.choice(), choice);
            assert_eq!(objective.support(), choice.support());
            let tag = serde_json::to_value(objective).unwrap()["kind"]
                .as_str()
                .map(|kind| kind.replace('_', "-"));
            let expected = if choice == PopulationObjectiveChoice::MarginalIntegral {
                // The default serializes to its tag like every other.
                Some("marginal-integral".to_string())
            } else {
                Some(choice.flag().to_string())
            };
            assert_eq!(tag, expected, "{choice:?}");
        }
        assert_eq!(PopulationObjectiveChoice::from_flag("laplace"), None);
        assert_eq!(
            PopulationObjectiveChoice::EVALUABLE_FLAGS,
            [
                "marginal-integral",
                "first-order-gaussian-continuous",
                "first-order-conditional-gaussian-continuous",
                "prior-moment-gaussian-continuous",
            ]
        );
    }
}
