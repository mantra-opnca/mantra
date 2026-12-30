//! What a population fit returns: the fitted model, the trace, and the diagnostics.

use crate::*;
use mantra_engine::{PopulationDiagnostics, PopulationEvaluation};
use mantra_model::{LaplaceGradientBackend, ScientificModel};
use mantra_types::MantraError;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FitIteration {
    pub iteration: usize,
    pub objective: f64,
    pub gradient_norm: f64,
    pub step: f64,
    /// Present only for optimizers that maintain an adaptive trust-region radius distinct from
    /// the accepted step length (`OptimizerKind::Rtr`); `None` for line-search-based optimizers
    /// where `step` already fully characterizes the move attempted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trust_region_radius: Option<f64>,
    /// Why this iteration did not accept a step (`step == 0.0`), or `None` when a step was
    /// accepted. Added for issue #115: distinguishes "genuinely stuck" from "already converged"
    /// from "a subject failed to evaluate at the candidate point" from "the candidate model
    /// itself failed to construct/evaluate" — cases previously indistinguishable in the trace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejection_reason: Option<IterationRejectionReason>,
    /// `Some(true)`/`Some(false)` for `OptimizerKind::Rtr` iterations that attempted a step:
    /// whether this iteration used the curvature-disagreement Cauchy-point fallback (issue #144)
    /// instead of the full Steihaug-Toint tCG subproblem, because the Rayleigh quotient of
    /// `G^{-1} H_euc` along the steepest-descent direction signaled that G and H_euc disagree
    /// sharply. `None` for other optimizers and for iterations where no step was attempted (e.g.
    /// already converged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used_curvature_fallback: Option<bool>,
    /// The (truncated) error behind a candidate that failed to build or evaluate, or whose
    /// derivatives failed ([`IterationRejectionReason::CandidateDerivativeError`]): which stage
    /// failed and why. Issue #200: [`IterationRejectionReason::CandidateEvaluationError`] alone
    /// could not tell a coordinate overflow from a non-finite subject evaluation. `None` for an
    /// iteration that accepted a step or whose candidate evaluated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejection_detail: Option<String>,
    /// Evaluations performed since the previous trace entry (or since the fit started, for the
    /// first): objective/trial/gradient/metric counts from `mantra_engine::eval_counts`. Issue
    /// #42: bookkeeping only, deterministic and independent of the rayon thread count.
    #[serde(
        default,
        skip_serializing_if = "mantra_engine::eval_counts::EvalCounts::is_zero"
    )]
    pub evaluations: mantra_engine::eval_counts::EvalCounts,
}

/// Longest `FitIteration::rejection_detail` kept, in characters.
pub(crate) const REJECTION_DETAIL_MAX_CHARS: usize = 300;

pub(crate) fn rejection_detail(error: &MantraError) -> String {
    rejection_detail_text(&error.to_string())
}

/// [`rejection_detail`] of a message.
pub(crate) fn rejection_detail_text(message: &str) -> String {
    match message.char_indices().nth(REJECTION_DETAIL_MAX_CHARS) {
        Some((end, _)) => format!("{}...", &message[..end]),
        None => message.to_string(),
    }
}

/// Why an `OptimizerKind::Rtr` iteration did not accept a step. See [`FitIteration::rejection_reason`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum IterationRejectionReason {
    /// The trust-region agreement ratio `rho` was too low (`<= 1e-4`) to accept the step.
    PoorModelAgreement,
    /// A subject that evaluated successfully at the current iterate failed to evaluate at the
    /// candidate point, so the step was rejected regardless of the agreement ratio.
    SubjectEvaluationDropout,
    /// `fit_joint_simultaneous_experimental`'s per-subject safeguard (issue #21 round 5): the
    /// aggregate agreement ratio looked fine, but the candidate left one subject's own eta gradient
    /// norm above its ceiling and no smaller than it already was, so the step was rejected
    /// regardless of the aggregate ratio.
    SubjectStepDisagreement,
    /// The candidate model itself failed to construct or evaluate.
    CandidateEvaluationError,
    /// The candidate evaluated and passed the agreement test, but the gradient, Hessian or metric
    /// could not be computed there (issue #270), so it was not adopted: the fit stays at the point
    /// it had and the radius shrinks, as for a candidate that did not evaluate.
    CandidateDerivativeError,
    /// The gradient norm was already below tolerance when this (synthetic, trailing) iteration
    /// was recorded.
    AlreadyConverged,
    /// The trust-region radius collapsed to its floor with no accepted step and no radius resets
    /// remaining — a genuine terminal stall, distinct from ordinary convergence.
    TrustRegionCollapsed,
    /// The fit asked to stop where a Laplace block's conditional Hessian is nearly singular
    /// against its prior (`StoppingPolicy::conditional_hessian_stop_below`, issue #271), and the
    /// point this (synthetic, trailing) iteration was recorded at has such a block;
    /// `rejection_detail` names it. The fit is not converged.
    ConditionalHessianNearlySingular,
}

impl IterationRejectionReason {
    /// The reason's serialized name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::PoorModelAgreement => "poor-model-agreement",
            Self::SubjectEvaluationDropout => "subject-evaluation-dropout",
            Self::SubjectStepDisagreement => "subject-step-disagreement",
            Self::CandidateEvaluationError => "candidate-evaluation-error",
            Self::CandidateDerivativeError => "candidate-derivative-error",
            Self::AlreadyConverged => "already-converged",
            Self::TrustRegionCollapsed => "trust-region-collapsed",
            Self::ConditionalHessianNearlySingular => "conditional-hessian-nearly-singular",
        }
    }
}

/// How a fit computed the `LaplaceContinuous` gradient of a plan with networks (issue #103).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GradientRealization {
    FullClosure,
    NetworkReverse,
    NetworkForward,
    ContractedAdjoint,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitResult {
    pub optimizer: String,
    pub metric: String,
    pub model: ScientificModel,
    pub objective: f64,
    pub converged: bool,
    pub iterations: Vec<FitIteration>,
    /// Populated by an uncertainty orchestration layer. The CLI `fit` command adds the default
    /// geometric covariance/SE/RSE report; optional draws and dOFV assessment remain explicit.
    #[serde(default)]
    pub uncertainty: Option<uncertainty::ParameterUncertaintyReport>,
    /// Why the fit has no uncertainty report where one was requested: the named error its
    /// uncertainty step ended in, the fit kept beside it (issue #323). Absent where the report was
    /// made or none was requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty_unavailable: Option<String>,
    /// Why the fit has no uncertainty report because there is none to make: the fit estimated
    /// no coordinate (every parameter held), so it is one evaluation (issue #382). Not a failure:
    /// never counted as one, and the default uncertainty step is not run. Absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty_not_applicable: Option<String>,
    pub boundary_diagnostics: Vec<String>,
    /// How the fit's own metric, the preconditioner it stepped with, was built where that is
    /// worth saying (issue #390): a Monte Carlo score outer product, an empirical block standing in
    /// for an expected one, a damped block, an `Auto` fixed-effect switch. These describe the path
    /// the fit took, not the point it reports, so unlike `boundary_diagnostics` they never
    /// unqualify an uncertainty report. Omitted when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fit_metric_provenance: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostics: Option<PopulationDiagnostics>,
    /// Why the fit has no diagnostics report where its model class is one diagnostics serve:
    /// the reason the report failed, never a silent absence (issue #87). Absent where the report
    /// was made.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostics_unavailable: Option<String>,
    pub population_evaluation: PopulationEvaluation,
    /// Which parameters/random-effect groups this fit held at their declared value (issue #199),
    /// reconstructed from `initial`'s own held annotations
    /// (`ExecutableModelPlan::held_parameter_request`) — `None` for an ordinary fit with nothing
    /// held. Reported explicitly, not folded into `boundary_diagnostics`'s free text, and reused
    /// as-is by `mantra uncertainty` (via `estimate_parameter_uncertainty`) to re-apply the same
    /// holding to the fitted model before building its own metric field — `fit.model` itself
    /// (`ScientificModel`) never carries a held annotation; only the sidecar request does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<mantra_model::held::HeldParameterRequest>,
    /// Where random effects are held at zero (issue #494), that the fit ran on the model without
    /// them: `model`, the evaluation and the diagnostics are in the package's own form, each such
    /// effect at a zero variance and a zero for every subject. Absent for every other fit, a
    /// population search's included, which masks the effect in the engine instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_zero_form: Option<String>,
    /// The concrete gradient backend `fit_with_optimizer` ran with after resolving
    /// `LaplaceGradientBackend::Auto` (issue #253); `None` when the optimizer was entered
    /// directly rather than through `fit_with_optimizer`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laplace_gradient_backend: Option<LaplaceGradientBackend>,
    /// For a plan with networks (issue #103), how the gradient was computed: the full closure,
    /// the implicit adjoint on the network reduction (`network_reverse`, the weights' block by the
    /// network's forward-over-reverse sweep), or, where a call reads the state inside the
    /// dynamics and has no reduction, on the joint jet without its theta-by-theta block with each
    /// call fused (`network_forward`), or by the declared contracted adjoint
    /// (`contracted_adjoint`, issue #455). One gradient in every case (`network_forward` to the ODE
    /// solver's tolerance); absent for a plan without networks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient_realization: Option<GradientRealization>,
    /// The outer line search ended the fit because no further step could be told apart from the
    /// objective's own error (issues #254 and #268): `generic_ode` solver error, or a search that
    /// accepted nothing with every trial resolved and the gradient norm under
    /// `gradient_tolerance x plateau_gradient_multiplier` (the conditional-mode tolerance biases
    /// the objective along a step on any kernel). `converged` is then `true` and
    /// `boundary_diagnostics` says so. `false` for every other fit, and omitted from the
    /// serialized result then.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stopped_at_noise_floor: bool,
    /// The declared stopping and step-acceptance rules this fit ran under (issue #263); omitted
    /// when they were every fitter's own, so a default fit's result is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopping_policy: Option<crate::StoppingPolicy>,
    /// The declaration of the marginal approximation this fit optimized (issue #252): objective
    /// name, nodes per dimension, random-effect dimension, nodes per subject, centering rule,
    /// scale, chart, normalization and failed subjects. Omitted for the default
    /// `LaplaceContinuous`, so a default fit's result is unchanged; present for every
    /// `AdaptiveGaussHermiteContinuous` fit, so no AGQ number is ever reported as "Laplace".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub marginal_approximation: Option<mantra_model::MarginalApproximationDeclaration>,
    /// What the runtime policy's request for lanes amounted to over this fit's iterations (issue
    /// #17). Omitted when no lanes were asked for, so a default fit's result is unchanged;
    /// present for every fit that asked, including one whose optimizer offered no pass to lanes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lanes: Option<LaneUse>,
    /// The numerical mode this fit ran under and the order it summed the population objective and
    /// its derivatives in (issue #17). Omitted for the strict default, so a default fit's result
    /// is unchanged; present for a fit under the relaxed mode, whose numbers agree with the strict
    /// fit's to a tolerance and not bit for bit (`docs/execution-contract.md`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<mantra_types::ExecutionProvenance>,
    /// How a fit whose ODE solver was left to it chose one (issue #476): the solver it ran on, the
    /// reason, the steps it compared at the start, and what it threw away where it had to start
    /// again on the declared solver. Omitted for a fit whose solver was declared, and for one whose
    /// solver is not left to it (`docs/execution-contract.md`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ode_solver: Option<Box<crate::ode_solver::OdeSolverRecord>>,
    /// The audit of every subject's conditional Hessian at the fitted point (issue #271): the
    /// blocks whose Hessian is nearly singular against the random-effect prior, or not positive
    /// definite, where the Laplace term is unreliable, and the blocks that could not be audited.
    /// Omitted when every evaluated block was audited and none was flagged, so such a fit's
    /// result is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_hessian_audit: Option<crate::ConditionalHessianAudit>,
    /// Whether each longitudinal FREM trajectory's structural and covariance pathways are
    /// identifiable apart, checked at the fit's starting point (issue #212, `docs/frem.md`). A
    /// null refuses the fit, so a result carries only a separable or an indeterminate check.
    /// Omitted for a model with no trajectory declaring both pathways.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pathway_overlap: Option<mantra_information::PathwayOverlapCheck>,
    /// The saddle audit's every audit, escape trial and reset (issue #286), when one was
    /// requested. Omitted otherwise, so a fit without one is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saddle_audit: Option<crate::SaddleAuditReport>,
    /// A population search's report (issue #306): its constants, generations, stop, basin
    /// inventory, origin attribution, search spread and polish fits. Omitted for every other fit,
    /// so its result is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_search: Option<Box<crate::global_search::GlobalSearchReport>>,
    /// The declared population prior a maximum a posteriori fit minimized with (issue #202,
    /// `docs/population-priors.md`): its declaration and digest, the objective's components and
    /// each factor's value. `objective` is then the likelihood plus the prior. Omitted for every
    /// fit without one, whose result is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_prior: Option<Box<crate::population_prior::PopulationPriorRecord>>,
    /// The entry law a fit of subjects with a delayed entry was made under (issue #401). Under
    /// `origin_population` the objective is `survival_selected(<objective>)`, recorded with its two
    /// parts, and `objective` is that difference. Omitted for every other fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_law: Option<Box<crate::entry_selection::EntryLawRecord>>,
    /// A penalized fit's record (issue #368): the objective it minimized, `lasso(<objective>)`,
    /// with the likelihood and the penalty apart, each group's norm and the proximal
    /// condition's residual. Absent for every other fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_lasso: Option<Box<crate::group_lasso::GroupLassoRecord>>,
    /// The objective decomposed into each endpoint's data term and the shared terms at the
    /// initial point, every accepted point and the final point, with the change between them
    /// (issue #225). Absent on a result written before it existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_decomposition: Option<Box<crate::objective_trace::FitObjectiveDecomposition>>,
    /// A fit of a plan with process noise (issue #22): whether its process and measurement noise
    /// can be told apart, from the exact expected information of the Kalman innovation law at the
    /// fitted point. Present on every such fit whose report could be made; absent for every
    /// other fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_noise_confounding: Option<Box<mantra_engine::sde_kalman::ProcessNoiseConfounding>>,
    /// Why a fit of a plan with process noise has no confounding report: the named error its
    /// computation ended in. Absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_noise_confounding_unavailable: Option<String>,
}

/// What a request for lanes amounted to (issue #17). Lanes change how a kernel pass is computed
/// and never its result, so this says nothing about the fit's numbers: it says how much of the
/// work the request reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct LaneUse {
    /// The lane count the runtime policy asked for.
    pub requested: usize,
    /// Per-subject kernel passes the fit's iterations offered to lane passes.
    pub passes_offered: u64,
    /// How many of those a lane pass computed; the rest had no lane form and were taken per
    /// subject.
    pub passes_in_lanes: u64,
}

impl LaneUse {
    /// The use `iterations` made of a request for `requested` lanes; `None` for a request of one,
    /// which asks for none.
    pub(crate) fn over(requested: usize, iterations: &[FitIteration]) -> Option<Self> {
        (requested > 1).then(|| Self {
            requested,
            passes_offered: iterations
                .iter()
                .map(|iteration| iteration.evaluations.passes_offered_to_lanes)
                .sum(),
            passes_in_lanes: iterations
                .iter()
                .map(|iteration| iteration.evaluations.passes_in_lanes)
                .sum(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct LegacyParameterUncertainty {
    pub parameter: String,
    pub estimate: f64,
    pub standard_error: f64,
    pub relative_standard_error_percent: Option<f64>,
    pub provenance: LegacyUncertaintyProvenance,
}

/// Declares the statistical target, coordinate system, random-effect handling, and numerical
/// approximation behind a reported standard error. These fields are deliberately structured:
/// an uncertainty value without this context is not a scientifically portable quantity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct LegacyUncertaintyProvenance {
    pub information_kind: String,
    pub objective: String,
    pub source_chart: String,
    pub random_effect_treatment: String,
    pub approximation: String,
    pub report_scale: String,
    pub transformation: String,
}

#[allow(dead_code)]
pub(crate) fn observed_uncertainty_provenance(
    source_chart: &str,
    approximation: &str,
    report_scale: &str,
    transformation: &str,
) -> LegacyUncertaintyProvenance {
    LegacyUncertaintyProvenance {
        information_kind: "population observed Hessian".into(),
        objective: mantra_model::LAPLACE_CONTINUOUS_NAME.into(),
        source_chart: source_chart.into(),
        random_effect_treatment:
            "conditional eta modes profiled per subject; Laplace log-determinant included".into(),
        approximation: approximation.into(),
        report_scale: report_scale.into(),
        transformation: transformation.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::IterationRejectionReason as Reason;

    #[test]
    fn a_rejection_reason_is_named_as_it_serializes() {
        for reason in [
            Reason::PoorModelAgreement,
            Reason::SubjectEvaluationDropout,
            Reason::SubjectStepDisagreement,
            Reason::CandidateEvaluationError,
            Reason::CandidateDerivativeError,
            Reason::AlreadyConverged,
            Reason::TrustRegionCollapsed,
            Reason::ConditionalHessianNearlySingular,
        ] {
            assert_eq!(serde_json::to_value(reason).unwrap(), reason.name());
        }
    }
}
