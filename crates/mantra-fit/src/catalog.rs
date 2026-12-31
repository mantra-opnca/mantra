//! The one description of every population optimizer (issue #231).
//!
//! An optimizer's public name, the other spellings it answers to, its family, the entry point that
//! runs it and what it supports are stated once, in [`OptimizerKind::spec`]. Name parsing, the
//! CLI's accepted values and default, the capability validators, the gradient-backend resolution,
//! the all-optimizer tests and the validation scripts (through `mantra optimizers`) read this
//! table, so adding an optimizer is a variant, a row here and its algorithm.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use mantra_types::{MantraError, Result};

/// Supported population optimizer algorithms for fitting NLME models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum OptimizerKind {
    NaturalGradient,
    Fisher,
    Euclidean,
    Bfgs,
    Lbfgs,
    Rbfgs,
    Rtr,
    /// The simultaneous joint `(theta, eta_1..N)` Newton step (issue #21), opt-in only — `Rtr`
    /// remains the default. On Tier-2-like regimes (correlated multi-eta Omega combined with
    /// sparse per-subject sampling, roughly ≤3 observations/subject) this method has a measured
    /// convergence-budget gap `Rtr` does not share; see
    /// `validation/joint_simultaneous_step/README.md` §§8-12 before choosing it for that regime.
    JointSimultaneous,
    /// A population search (issue #306): a real-coded genetic algorithm with
    /// population-management operators over a declared box of chart coordinates. Opt-in only;
    /// needs a search request (`FitConfig::global_search`). `docs/global-start.md`.
    Gage,
    /// A population search (issue #306): CMA-ES with optional IPOP restarts and injection, over
    /// a declared box of chart coordinates. Opt-in only; needs a search request.
    CmaEs,
    /// Local fits from scrambled Sobol' points in a declared box of chart coordinates (issue
    /// #306), the best converged one the result. Opt-in only; needs a search request whose polish
    /// names the local optimizer.
    Multistart,
    /// The first-order Fisher-Rao recovery step (issue #305): the natural-gradient step of the
    /// `FirstOrderGaussianContinuous` objective in its own full Fisher metric, inside a trust
    /// region of that metric. Opt-in only; optimizes only that objective, and runs through
    /// `fit_first_order_gaussian` / `stage::fit_stage`, never `fit_with_optimizer`.
    FullFisherRaoTrustRegion,
    /// The iterative two-stage recovery stage (issue #307): an EM iteration with a Gaussian
    /// E-step at each subject's conditional mode, a moment update of Omega and a declared
    /// surrogate for the other parameters. Opt-in only; runs only the `IterativeTwoStageGaussian`
    /// stage, through `fit_iterative_two_stage` / `stage::fit_stage`, never `fit_with_optimizer`.
    IterativeTwoStage,
    /// The SAEM reference stage (issue #54): stochastic-approximation EM with Metropolis-Hastings
    /// chains on each subject's conditional distribution and the shared EM M-step. Opt-in only, a
    /// reference pathway; runs only the `StochasticApproximationEm` stage, through `fit_saem` /
    /// `stage::fit_stage`, never `fit_with_optimizer`.
    Saem,
    /// The importance-sampling evaluation stage (issue #54; the evaluation-only mode issue #304
    /// scopes): a Monte Carlo estimate of the exact marginal likelihood at the point it is given,
    /// which moves no parameter. Opt-in only; runs only the `ImportanceSamplingContinuous`
    /// stage, through `evaluate_importance_sampling` / `stage::fit_stage`, never
    /// `fit_with_optimizer`.
    ImportanceSampling,
    /// Importance-sampling EM (issue #304): Monte Carlo EM with an importance-sampling E-step,
    /// the shared EM M-step and the ascent rule of Caffo, Jank and Jones (2005). Opt-in only;
    /// runs only the `ImportanceSamplingEm` stage, through `fit_importance_em` /
    /// `stage::fit_stage`, never `fit_with_optimizer`.
    ImportanceEm,
    /// The variational stage (issue #55, research): a Gaussian posterior per subject and the shared
    /// parameters, stepped by a declared schedule on the negative evidence lower bound. Opt-in
    /// only; runs only the `GaussianVariationalBound` stage, through `fit_variational` /
    /// `stage::fit_stage`, never `fit_with_optimizer`.
    Variational,
    /// The no-U-turn sampler on the joint posterior under a declared population prior (issue
    /// #304), on the non-centred state. Opt-in only; runs only the `BayesianJointContinuous`
    /// stage, through `fit_posterior_sampling` / `stage::fit_stage`, never `fit_with_optimizer`.
    Nuts,
    /// Metropolis-within-Gibbs on the same posterior (issue #304), on the centred state: exact
    /// inverse-Wishart and mean-shear draws where they exist, walks elsewhere. Opt-in only; runs
    /// only the `BayesianJointContinuous` stage, through `fit_posterior_sampling`.
    MetropolisGibbs,
    /// NPAG (issue #304): nonparametric maximum likelihood of the random effects' mixing
    /// distribution on a support in a declared box, by the primal-dual interior point and the
    /// adaptive grid. Opt-in only; runs only the `DiscreteMixingContinuous` stage, through
    /// `fit_support_distribution` / `stage::fit_stage`, never `fit_with_optimizer`.
    Npag,
    /// The group LASSO of the production objective at one declared penalty (issue #368):
    /// `LaplaceContinuous` plus `lambda sum_g w_g ||u_g theta_g||` over declared groups of
    /// real-domain fixed effects, by proximal Newton steps. Opt-in only; needs a group-LASSO
    /// request (`FitConfig::group_lasso`). Its estimate is `lasso(<objective>)`, a penalized
    /// one, which every reader of a marginal fit refuses by name. `docs/group-lasso.md`.
    GroupLasso,
    /// Enhanced scatter search (issue #418, experimental): a reference set recombined in biased
    /// hyper-rectangles, with local fits inside the search, over a declared box of chart
    /// coordinates. Opt-in only; needs a search request; single-level plans only.
    Ess,
}

/// Whether an optimizer is what a fit runs when none is named.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum OptimizerStatus {
    /// The optimizer `mantra fit` uses unless told otherwise.
    Default,
    /// A supported production optimizer.
    Production,
    /// Production-reachable but only by naming it; its documentation states where it falls short
    /// of the default.
    OptIn,
    /// Reachable only by naming it, and not production: no study has shown it reaches what an
    /// opt-in optimizer does at lower cost (issue #418's eSS).
    Experimental,
}

/// How an optimizer globalizes its step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum OptimizerFamily {
    /// A direction and an Armijo backtracking search along it.
    LineSearch,
    /// A model minimized inside a trust region over the population parameters.
    TrustRegion,
    /// A trust region over the population parameters and every subject's random effects together.
    JointTrustRegion,
    /// A population of candidates over a declared box, ranked by the objective's value; no
    /// gradient and no stationarity test (issue #306).
    PopulationSearch,
    /// The first-order objective's natural-gradient step in a trust region of its own Fisher
    /// metric (issue #305).
    FirstOrderTrustRegion,
    /// Fixed-point EM updates: a closed-form M-step and a bounded conditional maximization of a
    /// declared surrogate, with no outer metric or line search (issue #307).
    ExpectationMaximization,
    /// No step: the declared objective evaluated at the point given (issue #54).
    Evaluation,
    /// Descent of an evidence lower bound over the shared parameters and every subject's
    /// approximate posterior (issue #55).
    VariationalInference,
    /// Markov chains on the joint posterior under a declared population prior: draws, never a
    /// point estimate, and never converged (issue #304).
    PosteriorSampling,
    /// A discrete mixing distribution of the random effects by nonparametric maximum likelihood:
    /// a support and its weights, never a Gaussian Omega (issue #304).
    Nonparametric,
    /// Proximal Newton steps on the objective plus a group penalty: the exact Hessian's
    /// quadratic model with the penalty kept as it is, block coordinate descent for the
    /// direction and a backtracking search on the penalized value (issue #368).
    PenalizedProximalNewton,
}

/// The population objective an optimizer optimizes (issue #305).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ObjectiveSupport {
    /// The subject-marginal integral (`LaplaceContinuous` or adaptive Gauss-Hermite).
    MarginalIntegral,
    /// `FirstOrderGaussianContinuous`.
    FirstOrderGaussian,
    /// The `IterativeTwoStageGaussian` stage, whose iterates `LaplaceContinuous` evaluates.
    IterativeTwoStageGaussian,
    /// The `StochasticApproximationEm` stage (issue #54), whose final iterate the declared
    /// evaluator scores once.
    StochasticApproximationEm,
    /// The `ImportanceSamplingContinuous` evaluation (issue #54).
    ImportanceSamplingContinuous,
    /// The `ImportanceSamplingEm` stage (issue #304), whose final iterate the evaluation-only
    /// importance estimate scores.
    ImportanceSamplingEm,
    /// The `GaussianVariationalBound` (issue #55): a bound on the marginal likelihood, never that
    /// likelihood.
    GaussianVariationalBound,
    /// The `BayesianJointContinuous` posterior (issue #304), sampled, never optimized.
    BayesianJointContinuous,
    /// The `DiscreteMixingContinuous` likelihood (issue #304): every subject's integral a finite
    /// sum over a support.
    DiscreteMixingContinuous,
}

/// What `LaplaceGradientBackend::Auto` resolves to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum AutoGradientBackend {
    /// Always the full implicit closure: the optimizer consumes its Hessian.
    Closure,
    /// The implicit adjoint where it was measured faster and is supported (a `generic_ode` plan
    /// without a mixture or an eta predictor; issue #253), the full implicit closure elsewhere.
    /// These optimizers use the gradient alone.
    AdjointOnGenericOde,
}

/// One accepted spelling of an optimizer's name besides its canonical one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct OptimizerAlias {
    pub text: &'static str,
    /// Named in error messages and offered by the CLI's help.
    pub advertised: bool,
}

const fn alias(text: &'static str) -> OptimizerAlias {
    OptimizerAlias {
        text,
        advertised: false,
    }
}

/// Everything stated once about an optimizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct OptimizerSpec {
    pub kind: OptimizerKind,
    /// Canonical public name: the serialized form and the CLI value.
    pub name: &'static str,
    pub aliases: &'static [OptimizerAlias],
    pub status: OptimizerStatus,
    pub family: OptimizerFamily,
    /// The library function that runs it, as error messages name it.
    pub entry_point: &'static str,
    /// Human-readable name for tables and figure legends.
    pub display_name: &'static str,
    /// Whether the search metric has a Fisher-type fixed-effect block, so that
    /// `FitConfig::fixed_effect_metric` selects something (issue #190). A non-default selection is
    /// an error for an optimizer without one.
    pub fisher_fixed_effect_metric: bool,
    /// Whether the eta predictor-corrector (issue #138) applies. `JointSimultaneous` carries the
    /// random effects as iteration state and has no per-iteration mode search to seed.
    pub eta_predictor: bool,
    pub auto_gradient_backend: AutoGradientBackend,
    /// Whether `RtrCurvature::Adaptive` applies (issue #256): only an optimizer that builds a
    /// trust-region Hessian from the closure has curvature to approximate.
    pub adaptive_curvature: bool,
    /// Whether the optimizer's objective, gradient and curvature are routed through
    /// `FitConfig::marginal_approximation` (issue #252). An optimizer that is not routed rejects a
    /// non-default approximation by name instead of silently optimizing `LaplaceContinuous`.
    pub marginal_approximation: bool,
    /// The population objective it optimizes (issue #305).
    pub objective: ObjectiveSupport,
    /// The latent structures it fits (issue #185). On a structured plan the structure's fitter
    /// runs it: `rtr` steps its trust region, the line-search optimizers step the same exact
    /// objective (issue #314), and a stage runs the plan's single-level form, a group a subject
    /// of it. An optimizer is listed wherever its steps are built for the
    /// structure (issue #494): one that is slow there runs, and says when it has not converged.
    /// Which reach `rtr`'s optimum on each structure's fixtures is
    /// `tests/structured_optimizers.rs`'s and `validation/structured_optimizers`'s to say.
    pub latent_structures: &'static [mantra_engine::LatentStructure],
}

const SINGLE_LEVEL_AND_OCCASION: &[mantra_engine::LatentStructure] = &[
    mantra_engine::LatentStructure::SingleLevel,
    mantra_engine::LatentStructure::Occasion,
];

/// One entry per [`OptimizerKind`], in declaration order.
static CATALOG: [OptimizerSpec; 22] = [
    OptimizerSpec {
        kind: OptimizerKind::NaturalGradient,
        name: "natural-gradient",
        aliases: &[alias("natural_gradient")],
        status: OptimizerStatus::Production,
        family: OptimizerFamily::LineSearch,
        entry_point: "fit_natural_gradient",
        display_name: "Natural gradient",
        fisher_fixed_effect_metric: true,
        eta_predictor: true,
        auto_gradient_backend: AutoGradientBackend::Closure,
        adaptive_curvature: false,
        marginal_approximation: true,
        objective: ObjectiveSupport::MarginalIntegral,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::Fisher,
        name: "fisher",
        aliases: &[],
        status: OptimizerStatus::Production,
        family: OptimizerFamily::LineSearch,
        entry_point: "fit_fisher",
        display_name: "Fisher scoring",
        fisher_fixed_effect_metric: true,
        eta_predictor: true,
        auto_gradient_backend: AutoGradientBackend::Closure,
        adaptive_curvature: false,
        marginal_approximation: true,
        objective: ObjectiveSupport::MarginalIntegral,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::Euclidean,
        name: "euclidean",
        aliases: &[],
        status: OptimizerStatus::Production,
        family: OptimizerFamily::LineSearch,
        entry_point: "fit_euclidean",
        display_name: "Euclidean steepest descent",
        fisher_fixed_effect_metric: false,
        eta_predictor: true,
        auto_gradient_backend: AutoGradientBackend::Closure,
        adaptive_curvature: false,
        marginal_approximation: true,
        objective: ObjectiveSupport::MarginalIntegral,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::Bfgs,
        name: "bfgs",
        aliases: &[],
        status: OptimizerStatus::Production,
        family: OptimizerFamily::LineSearch,
        entry_point: "fit_bfgs",
        display_name: "BFGS",
        fisher_fixed_effect_metric: false,
        eta_predictor: true,
        auto_gradient_backend: AutoGradientBackend::AdjointOnGenericOde,
        adaptive_curvature: false,
        marginal_approximation: true,
        objective: ObjectiveSupport::MarginalIntegral,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::Lbfgs,
        name: "lbfgs",
        aliases: &[alias("l-bfgs")],
        status: OptimizerStatus::Production,
        family: OptimizerFamily::LineSearch,
        entry_point: "fit_lbfgs",
        display_name: "L-BFGS",
        fisher_fixed_effect_metric: false,
        eta_predictor: true,
        auto_gradient_backend: AutoGradientBackend::AdjointOnGenericOde,
        adaptive_curvature: false,
        marginal_approximation: true,
        objective: ObjectiveSupport::MarginalIntegral,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::Rbfgs,
        name: "rbfgs",
        aliases: &[alias("riemannian-bfgs"), alias("riemannian_bfgs")],
        status: OptimizerStatus::Production,
        family: OptimizerFamily::LineSearch,
        entry_point: "fit_rbfgs",
        display_name: "Riemannian BFGS",
        fisher_fixed_effect_metric: true,
        eta_predictor: true,
        auto_gradient_backend: AutoGradientBackend::AdjointOnGenericOde,
        adaptive_curvature: false,
        marginal_approximation: true,
        objective: ObjectiveSupport::MarginalIntegral,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::Rtr,
        name: "rtr",
        aliases: &[
            OptimizerAlias {
                text: "riemannian-trust-region",
                advertised: true,
            },
            alias("riemannian_trust_region"),
        ],
        status: OptimizerStatus::Default,
        family: OptimizerFamily::TrustRegion,
        entry_point: "fit_rtr",
        display_name: "Riemannian trust region",
        fisher_fixed_effect_metric: true,
        eta_predictor: true,
        auto_gradient_backend: AutoGradientBackend::Closure,
        adaptive_curvature: true,
        marginal_approximation: true,
        objective: ObjectiveSupport::MarginalIntegral,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::JointSimultaneous,
        name: "joint-simultaneous",
        aliases: &[alias("joint_simultaneous")],
        status: OptimizerStatus::OptIn,
        family: OptimizerFamily::JointTrustRegion,
        entry_point: "fit_joint_simultaneous_experimental",
        display_name: "Joint simultaneous",
        fisher_fixed_effect_metric: false,
        eta_predictor: false,
        auto_gradient_backend: AutoGradientBackend::Closure,
        adaptive_curvature: false,
        marginal_approximation: false,
        objective: ObjectiveSupport::MarginalIntegral,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::Gage,
        name: "gage",
        aliases: &[],
        status: OptimizerStatus::OptIn,
        family: OptimizerFamily::PopulationSearch,
        entry_point: "fit_gage",
        display_name: "GAGE population search",
        fisher_fixed_effect_metric: false,
        eta_predictor: false,
        auto_gradient_backend: AutoGradientBackend::Closure,
        adaptive_curvature: false,
        marginal_approximation: true,
        objective: ObjectiveSupport::MarginalIntegral,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::CmaEs,
        name: "cma-es",
        aliases: &[alias("cma_es")],
        status: OptimizerStatus::OptIn,
        family: OptimizerFamily::PopulationSearch,
        entry_point: "fit_cma_es",
        display_name: "CMA-ES population search",
        fisher_fixed_effect_metric: false,
        eta_predictor: false,
        auto_gradient_backend: AutoGradientBackend::Closure,
        adaptive_curvature: false,
        marginal_approximation: true,
        objective: ObjectiveSupport::MarginalIntegral,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::Multistart,
        name: "multistart",
        aliases: &[],
        status: OptimizerStatus::OptIn,
        family: OptimizerFamily::PopulationSearch,
        entry_point: "fit_multistart",
        display_name: "Sobol' multistart",
        fisher_fixed_effect_metric: false,
        eta_predictor: false,
        auto_gradient_backend: AutoGradientBackend::Closure,
        adaptive_curvature: false,
        marginal_approximation: true,
        objective: ObjectiveSupport::MarginalIntegral,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::FullFisherRaoTrustRegion,
        name: "full-fisher-rao-trust-region",
        aliases: &[alias("full_fisher_rao_trust_region")],
        status: OptimizerStatus::OptIn,
        family: OptimizerFamily::FirstOrderTrustRegion,
        entry_point: "fit_first_order_gaussian",
        display_name: "Full Fisher-Rao trust region (FO recovery)",
        fisher_fixed_effect_metric: false,
        eta_predictor: false,
        auto_gradient_backend: AutoGradientBackend::Closure,
        adaptive_curvature: false,
        marginal_approximation: false,
        objective: ObjectiveSupport::FirstOrderGaussian,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::IterativeTwoStage,
        name: "iterative-two-stage",
        aliases: &[alias("iterative_two_stage")],
        status: OptimizerStatus::OptIn,
        family: OptimizerFamily::ExpectationMaximization,
        entry_point: "fit_iterative_two_stage",
        display_name: "Iterative two-stage (conditional Gaussian moment EM)",
        fisher_fixed_effect_metric: false,
        eta_predictor: false,
        auto_gradient_backend: AutoGradientBackend::Closure,
        adaptive_curvature: false,
        marginal_approximation: false,
        objective: ObjectiveSupport::IterativeTwoStageGaussian,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::Saem,
        name: "saem",
        aliases: &[],
        status: OptimizerStatus::OptIn,
        family: OptimizerFamily::ExpectationMaximization,
        entry_point: "fit_saem",
        display_name: "SAEM (stochastic-approximation EM, reference pathway)",
        fisher_fixed_effect_metric: false,
        eta_predictor: false,
        auto_gradient_backend: AutoGradientBackend::Closure,
        adaptive_curvature: false,
        marginal_approximation: false,
        objective: ObjectiveSupport::StochasticApproximationEm,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::ImportanceSampling,
        name: "importance-sampling",
        aliases: &[alias("importance_sampling")],
        status: OptimizerStatus::OptIn,
        family: OptimizerFamily::Evaluation,
        entry_point: "evaluate_importance_sampling",
        display_name: "Importance-sampling evaluation of the marginal likelihood",
        fisher_fixed_effect_metric: false,
        eta_predictor: false,
        auto_gradient_backend: AutoGradientBackend::Closure,
        adaptive_curvature: false,
        marginal_approximation: false,
        objective: ObjectiveSupport::ImportanceSamplingContinuous,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::ImportanceEm,
        name: "importance-em",
        aliases: &[alias("importance_em")],
        status: OptimizerStatus::OptIn,
        family: OptimizerFamily::ExpectationMaximization,
        entry_point: "fit_importance_em",
        display_name: "Importance-sampling EM (Monte Carlo EM with an ascent rule)",
        fisher_fixed_effect_metric: false,
        eta_predictor: false,
        auto_gradient_backend: AutoGradientBackend::Closure,
        adaptive_curvature: false,
        marginal_approximation: false,
        objective: ObjectiveSupport::ImportanceSamplingEm,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::Variational,
        name: "variational",
        aliases: &[],
        status: OptimizerStatus::Experimental,
        family: OptimizerFamily::VariationalInference,
        entry_point: "fit_variational",
        display_name: "Variational EM (a Gaussian posterior per subject)",
        fisher_fixed_effect_metric: false,
        eta_predictor: false,
        auto_gradient_backend: AutoGradientBackend::Closure,
        adaptive_curvature: false,
        marginal_approximation: false,
        objective: ObjectiveSupport::GaussianVariationalBound,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::Nuts,
        name: "nuts",
        aliases: &[],
        status: OptimizerStatus::OptIn,
        family: OptimizerFamily::PosteriorSampling,
        entry_point: "fit_posterior_sampling",
        display_name: "No-U-turn sampler on the joint posterior (non-centred)",
        fisher_fixed_effect_metric: false,
        eta_predictor: false,
        auto_gradient_backend: AutoGradientBackend::Closure,
        adaptive_curvature: false,
        marginal_approximation: false,
        objective: ObjectiveSupport::BayesianJointContinuous,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::MetropolisGibbs,
        name: "metropolis-gibbs",
        aliases: &[alias("metropolis_gibbs")],
        status: OptimizerStatus::OptIn,
        family: OptimizerFamily::PosteriorSampling,
        entry_point: "fit_posterior_sampling",
        display_name: "Metropolis-within-Gibbs on the joint posterior (centred)",
        fisher_fixed_effect_metric: false,
        eta_predictor: false,
        auto_gradient_backend: AutoGradientBackend::Closure,
        adaptive_curvature: false,
        marginal_approximation: false,
        objective: ObjectiveSupport::BayesianJointContinuous,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::Npag,
        name: "npag",
        aliases: &[],
        status: OptimizerStatus::OptIn,
        family: OptimizerFamily::Nonparametric,
        entry_point: "fit_support_distribution",
        display_name: "NPAG: nonparametric maximum likelihood on an adaptive grid",
        fisher_fixed_effect_metric: false,
        eta_predictor: false,
        auto_gradient_backend: AutoGradientBackend::Closure,
        adaptive_curvature: false,
        marginal_approximation: false,
        objective: ObjectiveSupport::DiscreteMixingContinuous,
        // Issue #494: an occasion's effects are integrated under their own Gaussian law.
        latent_structures: SINGLE_LEVEL_AND_OCCASION,
    },
    OptimizerSpec {
        kind: OptimizerKind::GroupLasso,
        name: "group-lasso",
        aliases: &[alias("group_lasso")],
        status: OptimizerStatus::OptIn,
        family: OptimizerFamily::PenalizedProximalNewton,
        entry_point: "fit_group_lasso",
        display_name: "Group LASSO (proximal Newton, one penalty)",
        fisher_fixed_effect_metric: false,
        eta_predictor: false,
        auto_gradient_backend: AutoGradientBackend::Closure,
        adaptive_curvature: false,
        marginal_approximation: false,
        objective: ObjectiveSupport::MarginalIntegral,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
    OptimizerSpec {
        kind: OptimizerKind::Ess,
        name: "ess",
        aliases: &[],
        status: OptimizerStatus::Experimental,
        family: OptimizerFamily::PopulationSearch,
        entry_point: "fit_ess",
        display_name: "Enhanced scatter search (experimental)",
        fisher_fixed_effect_metric: false,
        eta_predictor: false,
        auto_gradient_backend: AutoGradientBackend::Closure,
        adaptive_curvature: false,
        marginal_approximation: true,
        objective: ObjectiveSupport::MarginalIntegral,
        latent_structures: &mantra_engine::LatentStructure::ALL,
    },
];

impl OptimizerKind {
    /// Every production optimizer, in the order reports and help text list them.
    pub const ALL: [Self; 22] = [
        Self::NaturalGradient,
        Self::Fisher,
        Self::Euclidean,
        Self::Bfgs,
        Self::Lbfgs,
        Self::Rbfgs,
        Self::Rtr,
        Self::JointSimultaneous,
        Self::Gage,
        Self::CmaEs,
        Self::Multistart,
        Self::FullFisherRaoTrustRegion,
        Self::IterativeTwoStage,
        Self::Saem,
        Self::ImportanceSampling,
        Self::ImportanceEm,
        Self::Variational,
        Self::Nuts,
        Self::MetropolisGibbs,
        Self::Npag,
        Self::GroupLasso,
        Self::Ess,
    ];

    /// Whether this optimizer is a population search (issue #306): it ranks candidates by the
    /// objective's value, takes no gradient and needs a search request.
    pub fn is_population_search(self) -> bool {
        self.spec().family == OptimizerFamily::PopulationSearch
    }

    /// Whether the random effects are a state of the fit beside the population coordinates.
    pub fn is_joint(self) -> bool {
        self == Self::JointSimultaneous
    }

    /// Whether this optimizer's estimate is a penalized one (issue #368): it needs a group-LASSO
    /// request over real-domain fixed effects, so a plan without one has no such fit, and its
    /// result is refused by every reader of a marginal fit.
    pub fn is_penalized(self) -> bool {
        self.spec().family == OptimizerFamily::PenalizedProximalNewton
    }

    /// Whether this optimizer fits the subject-marginal integral through `fit_with_optimizer`
    /// (every optimizer but the recovery stages, issues #305 and #307).
    pub fn fits_marginal_objective(self) -> bool {
        self.spec().objective == ObjectiveSupport::MarginalIntegral
    }

    /// This optimizer's catalog entry.
    pub const fn spec(self) -> &'static OptimizerSpec {
        &CATALOG[self as usize]
    }

    /// Canonical public name.
    pub const fn name(self) -> &'static str {
        self.spec().name
    }

    /// The optimizer as a fit of `structure` names it (issue #339): its name, tagged with the
    /// group-level structures whose fitters drive it (`rtr[group]`); single-level and
    /// occasion-level fits carry the bare name.
    pub fn label_for(self, structure: mantra_engine::LatentStructure) -> String {
        use mantra_engine::LatentStructure as L;
        match structure {
            L::SingleLevel | L::Occasion => self.name().to_string(),
            L::Group => format!("{}[group]", self.name()),
            L::GroupChain => format!("{}[group_chain]", self.name()),
            L::GroupOccasion => format!("{}[group_occasion]", self.name()),
            L::SegmentedOccasion => format!("{}[segmented_occasion]", self.name()),
        }
    }

    /// The optimizer a fit runs when none is named.
    pub fn default_kind() -> Self {
        Self::ALL
            .into_iter()
            .find(|kind| kind.spec().status == OptimizerStatus::Default)
            .expect("the catalog names one default optimizer")
    }

    /// The spellings error messages and help text name: each optimizer's canonical name followed
    /// by its advertised aliases.
    pub fn advertised_spellings() -> Vec<&'static str> {
        Self::spellings(|alias| alias.advertised)
    }

    /// Every spelling [`std::str::FromStr`] accepts.
    pub fn accepted_spellings() -> Vec<&'static str> {
        Self::spellings(|_| true)
    }

    /// Checks that a study which runs a chosen set of optimizers has decided about every one:
    /// each catalog optimizer must be either in `included` or in `excluded` with the reason it is
    /// left out. A benchmark or validation harness calls this on its own table, so adding an
    /// optimizer fails the harness until someone decides, instead of the new optimizer silently
    /// missing from the evidence.
    pub fn require_accounted_for(included: &[Self], excluded: &[(Self, &str)]) -> Result<()> {
        let undecided: Vec<&str> = Self::ALL
            .iter()
            .filter(|kind| {
                !included.contains(kind) && !excluded.iter().any(|(left_out, _)| left_out == *kind)
            })
            .map(|kind| kind.name())
            .collect();
        let unexplained: Vec<&str> = excluded
            .iter()
            .filter(|(_, reason)| reason.trim().is_empty())
            .map(|(kind, _)| kind.name())
            .collect();
        if undecided.is_empty() && unexplained.is_empty() {
            return Ok(());
        }
        Err(MantraError::Validation(format!(
            "this study neither runs nor explicitly excludes: [{}]; excluded without a reason: \
             [{}]",
            undecided.join(", "),
            unexplained.join(", ")
        )))
    }

    fn spellings(include: impl Fn(&OptimizerAlias) -> bool) -> Vec<&'static str> {
        Self::ALL
            .iter()
            .flat_map(|kind| {
                let spec = kind.spec();
                std::iter::once(spec.name).chain(
                    spec.aliases
                        .iter()
                        .filter(|alias| include(alias))
                        .map(|alias| alias.text),
                )
            })
            .collect()
    }
}

/// The structure every `OptimizerKind` fits on its own: random effects at the subject level only.
/// A plan with an occasion or group level is fitted by its structure's trust-region fitter, which
/// `mantra fit` reaches through [`crate::any_fit::fit_any`] (issue #185), and is rejected by name
/// here, as is a residual-effect binding above the subject level. Called by the dispatcher and
/// again by each entry point, so a direct call is guarded too.
pub(crate) fn validate_plan_structure(
    plan: &mantra_model::ExecutableModelPlan,
    entry_point: &str,
) -> Result<()> {
    let structure = mantra_engine::latent_structure(plan, entry_point)?;
    if structure != mantra_engine::LatentStructure::SingleLevel {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} fits single-level plans: its latent state is one vector of effects per \
             subject under one covariance block, with subjects independent; this plan is {}, which \
             mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues \
             #52, #81, #185)",
            structure.name()
        )));
    }
    mantra_engine::reject_non_subject_residual_effect_bindings(plan, entry_point)
}

/// "a, b, c, and d": the optimizers whose metric has a Fisher-type fixed-effect block.
pub(crate) fn fisher_metric_optimizer_names() -> String {
    let names: Vec<&str> = OptimizerKind::ALL
        .iter()
        .filter(|kind| kind.spec().fisher_fixed_effect_metric)
        .map(|kind| kind.name())
        .collect();
    match names.split_last() {
        Some((last, rest)) if !rest.is_empty() => format!("{}, and {last}", rest.join(", ")),
        _ => names.join(""),
    }
}

impl std::fmt::Display for OptimizerKind {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

impl std::str::FromStr for OptimizerKind {
    type Err = MantraError;

    fn from_str(s: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|kind| {
                let spec = kind.spec();
                spec.name == s || spec.aliases.iter().any(|alias| alias.text == s)
            })
            .ok_or_else(|| {
                let expected: Vec<String> = Self::advertised_spellings()
                    .iter()
                    .map(|spelling| format!("'{spelling}'"))
                    .collect();
                MantraError::Validation(format!(
                    "unknown optimizer '{s}'; expected one of {}",
                    expected.join(", ")
                ))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fisher_metric_optimizers_are_named_as_the_rejection_message_always_named_them() {
        assert_eq!(
            fisher_metric_optimizer_names(),
            "natural-gradient, fisher, rbfgs, and rtr"
        );
    }

    #[test]
    fn every_optimizer_has_exactly_one_entry_under_its_own_kind() {
        // `spec` indexes the table by discriminant: the table must list the variants in
        // declaration order, which is also `ALL`'s order.
        assert_eq!(CATALOG.len(), OptimizerKind::ALL.len());
        for (index, kind) in OptimizerKind::ALL.into_iter().enumerate() {
            assert_eq!(kind as usize, index);
            assert_eq!(kind.spec().kind, kind);
        }
        let mut names: Vec<&str> = OptimizerKind::accepted_spellings();
        let count = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), count, "no spelling names two optimizers");
        assert_eq!(OptimizerKind::default_kind(), OptimizerKind::Rtr);
    }

    #[test]
    fn a_study_must_run_or_explicitly_exclude_every_optimizer() {
        let all_but_joint: Vec<OptimizerKind> = OptimizerKind::ALL
            .into_iter()
            .filter(|kind| *kind != OptimizerKind::JointSimultaneous)
            .collect();
        assert!(OptimizerKind::require_accounted_for(&OptimizerKind::ALL, &[]).is_ok());
        let error = OptimizerKind::require_accounted_for(&all_but_joint, &[])
            .unwrap_err()
            .to_string();
        assert!(error.contains("[joint-simultaneous]"), "{error}");
        assert!(OptimizerKind::require_accounted_for(
            &all_but_joint,
            &[(
                OptimizerKind::JointSimultaneous,
                "not a per-step comparison"
            )]
        )
        .is_ok());
        assert!(OptimizerKind::require_accounted_for(
            &all_but_joint,
            &[(OptimizerKind::JointSimultaneous, " ")]
        )
        .is_err());
    }

    /// The canonical name is the serialized form, so a result, a request and the CLI agree.
    #[test]
    fn the_canonical_name_is_the_serialized_name_and_every_spelling_parses_back() {
        for kind in OptimizerKind::ALL {
            let spec = kind.spec();
            assert_eq!(
                serde_json::to_value(kind).unwrap(),
                serde_json::json!(spec.name)
            );
            assert_eq!(kind.to_string(), spec.name);
            assert_eq!(spec.name.parse::<OptimizerKind>().unwrap(), kind);
            for alias in spec.aliases {
                assert_eq!(alias.text.parse::<OptimizerKind>().unwrap(), kind);
            }
        }
    }

    /// The accepted spellings and the message for an unknown one are part of the public surface;
    /// they are pinned here against the literals the hand-written parser carried, with the
    /// population searches of issue #306, the first-order recovery step of issue #305 and the
    /// iterative two-stage stage of issue #307 appended, and the experimental eSS of issue #418.
    #[test]
    fn the_accepted_spellings_and_the_unknown_optimizer_message_are_unchanged() {
        assert_eq!(
            OptimizerKind::accepted_spellings(),
            [
                "natural-gradient",
                "natural_gradient",
                "fisher",
                "euclidean",
                "bfgs",
                "lbfgs",
                "l-bfgs",
                "rbfgs",
                "riemannian-bfgs",
                "riemannian_bfgs",
                "rtr",
                "riemannian-trust-region",
                "riemannian_trust_region",
                "joint-simultaneous",
                "joint_simultaneous",
                "gage",
                "cma-es",
                "cma_es",
                "multistart",
                "full-fisher-rao-trust-region",
                "full_fisher_rao_trust_region",
                "iterative-two-stage",
                "iterative_two_stage",
                "saem",
                "importance-sampling",
                "importance_sampling",
                "importance-em",
                "importance_em",
                "variational",
                "nuts",
                "metropolis-gibbs",
                "metropolis_gibbs",
                "npag",
                "group-lasso",
                "group_lasso",
                "ess",
            ]
        );
        assert_eq!(
            "nope".parse::<OptimizerKind>().unwrap_err().to_string(),
            MantraError::Validation(
                "unknown optimizer 'nope'; expected one of 'natural-gradient', 'fisher', \
                 'euclidean', 'bfgs', 'lbfgs', 'rbfgs', 'rtr', 'riemannian-trust-region', \
                 'joint-simultaneous', 'gage', 'cma-es', 'multistart', \
                 'full-fisher-rao-trust-region', 'iterative-two-stage', 'saem', \
                 'importance-sampling', 'importance-em', 'variational', 'nuts', 'metropolis-gibbs', 'npag', 'group-lasso', \
                 'ess'"
                    .into()
            )
            .to_string()
        );
        assert!("RTR".parse::<OptimizerKind>().is_err(), "case-sensitive");
    }
}
