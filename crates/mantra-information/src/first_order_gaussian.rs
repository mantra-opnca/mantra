//! The first-order Gaussian population objectives: `FirstOrderGaussianContinuous` (issue #305)
//! and `FirstOrderConditionalGaussianContinuous` (issue #222). Each is the realized-data negative
//! log likelihood of each subject's linearized Gaussian law of its records, with its exact score
//! and the full Fisher information of the same law, from one differentiated-law assembly; the two
//! differ only in where the law is linearized (`linearization::LinearizationPoint`).
//!
//! For subject `i`, linearized in the random effects at `eta_0`,
//!
//! ```text
//! y_i ~ N(mu_i, V_i),  mu_i = f_i(theta, eta_0) - J_i eta_0,  V_i = J_i Omega J_i^T + R_i
//! l_i = 1/2 [n_i ln(2 pi) + ln det V_i + r_i^T V_i^-1 r_i],  r_i = y_i - mu_i
//! d_a l_i = -d_a mu_i^T V_i^-1 r_i + 1/2 tr(V_i^-1 d_a V_i) - 1/2 r_i^T V_i^-1 d_a V_i V_i^-1 r_i
//! ```
//!
//! `FirstOrderGaussianContinuous` takes `eta_0 = 0`. `FirstOrderConditionalGaussianContinuous`
//! takes `eta_0 = eta_hat(theta)`, the subject's exact conditional mode (the `LaplaceContinuous`
//! search), and differentiates through it: `d_a mu` and `d_a J` carry `S = d eta_hat / d theta`
//! from the implicit function theorem, over every coordinate (the mode moves with the residual
//! and Omega coordinates too). A subject whose mode search did not converge, or whose conditional
//! Hessian had no factor where it ended (no exact `S`), is a named failure.
//!
//! `R_i` is the records' observation variance `Var(y | mu)` at the population prediction
//! `f_i(theta, 0)` under both, never the `1 / fisher_weight` working variance of a Laplace search
//! metric; under the conditional law that is the no-interaction convention (the residual
//! variance does not move with the random effects). A log-normal record is stated
//! on `ln y`; the reported `value` is the density of the original data, which adds `ln y` per
//! log-normal record (as `LaplaceContinuous` does), and `log_scale_value` is the law's own.
//!
//! The Fisher information is [`crate::first_order_fisher_rao_information`]'s, computed from the
//! very law the value and score are read from (`first_order_marginal::subject_law`); nothing here
//! linearizes the model a second time. Each objective is a named approximation: not
//! `LaplaceContinuous` and not a claim of compatibility with any other tool's FO or FOCE; neither
//! has a Laplace term.
//!
//! Every subject is evaluated. A subject that cannot be (an unsupported record, a variance that is
//! not positive, a covariance that does not factor) is a named failure with its source rows, the
//! evaluation is then incomplete and carries no value, and no subject is ever left out of a sum.

use mantra_data::SegmentedPopulation;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{math, ExecutionProvenance, MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::first_order_extensions::{covariate_records, process_noise_law, LeafFold};
use crate::first_order_marginal::{
    law_information, law_scale, record_terms_at, require_first_order_law, solve,
    subject_law_tiered, subject_records_at, subject_records_tiered, FirstOrderInformationVariant,
    FirstOrderRecordCounts, FirstOrderUnsupportedRecordState, LawScale, Layout, ModeLinearization,
    RecordTermFailure, RecordTerms, SubjectLaw, FIRST_ORDER_COVARIANCE_NOT_POSITIVE_DEFINITE,
};
use crate::linearization::LinearizationPoint;
use crate::population_conditional_nll_closure::{
    subject_mode_and_sensitivity_moving, OmegaPrecomputedDerivatives,
};
use crate::prior_moment_gaussian::{
    prior_moment_law, require_prior_moment_scope, ObservedRecord, PriorMomentFailure,
    PriorMomentRule, PRIOR_MOMENT_GAUSSIAN_OBJECTIVE,
};
use crate::MovingBasis;
use crate::{factorization_status, observation_model_label, InformationKind, InformationMatrix};

/// The name of the law linearized at `eta = 0`, everywhere it is reported.
pub const FIRST_ORDER_GAUSSIAN_OBJECTIVE: &str = "FirstOrderGaussianContinuous";
/// The name of the law linearized at the conditional mode (issue #222), everywhere it is reported.
pub const FIRST_ORDER_CONDITIONAL_GAUSSIAN_OBJECTIVE: &str =
    "FirstOrderConditionalGaussianContinuous";

/// The objective's name for a linearization point.
pub fn first_order_objective_name(point: LinearizationPoint) -> &'static str {
    match point {
        LinearizationPoint::Zero => FIRST_ORDER_GAUSSIAN_OBJECTIVE,
        LinearizationPoint::ConditionalMode => FIRST_ORDER_CONDITIONAL_GAUSSIAN_OBJECTIVE,
    }
}

/// What an evaluation computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirstOrderWant {
    /// The value alone (a trial's acceptance test).
    Value,
    /// Value, exact score and the full same-law Fisher information.
    ValueScoreFisher,
}

/// One endpoint's observation scale.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FirstOrderEndpointScale {
    pub endpoint: String,
    /// `natural` (the observation) or `log` (its logarithm, a log-normal residual).
    pub scale: String,
}

/// What the objective is, stated beside every number it gives.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FirstOrderObjectiveDeclaration {
    pub objective_name: String,
    /// Where the law is linearized (issue #222); absent is `eta = 0`.
    #[serde(default, skip_serializing_if = "LinearizationPoint::is_zero")]
    pub linearization: LinearizationPoint,
    pub observation_scales: Vec<FirstOrderEndpointScale>,
    pub normalization: String,
    pub linearization_point: String,
    pub random_effect_treatment: String,
    pub supported_hierarchy: String,
    pub residual_variance: String,
    pub laplace_blocks: String,
    pub model_fisher_source: String,
    pub model_fisher_variant: FirstOrderInformationVariant,
    /// The fixed Gauss-Hermite rule the moments are taken with, for `PriorMomentGaussianContinuous`
    /// (issue #222); absent for the linearized laws.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moment_rule: Option<PriorMomentRule>,
    pub execution: ExecutionProvenance,
}

/// Which Gaussian law of a subject's observed records is evaluated: a linearized one (issues #305,
/// #222) or the prior-moment projection (issue #222, research pilot).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GaussianLaw {
    Linearized(LinearizationPoint),
    PriorMoment(PriorMomentRule),
}

impl GaussianLaw {
    /// The objective's name.
    pub fn objective_name(self) -> &'static str {
        match self {
            Self::Linearized(point) => first_order_objective_name(point),
            Self::PriorMoment(_) => PRIOR_MOMENT_GAUSSIAN_OBJECTIVE,
        }
    }
}

/// A coordinate block of the objective's layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FirstOrderBlock {
    Fixed,
    Residual,
    Omega,
    /// A FREM plan's covariate means and the joint factor's covariate rows (issue #494).
    Frem,
    /// The occasion block's Pi (issue #315).
    Pi,
    /// The period block's Rho (issue #315).
    Rho,
}

/// One block's span of the layout, `[start, end)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FirstOrderBlockSpan {
    pub block: FirstOrderBlock,
    pub start: usize,
    pub end: usize,
}

/// The coordinates the score and Fisher are over: `[free fixed; free residual (log chart);
/// omega_log_cholesky]`, the population closures' theta order and labels. A fitter's chart order
/// differs, and converting between them is a checked map, never an assumed one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FirstOrderParameterLayout {
    pub parameters: Vec<String>,
    pub blocks: Vec<FirstOrderBlockSpan>,
    pub chart: String,
}

impl FirstOrderParameterLayout {
    pub fn span(&self, block: FirstOrderBlock) -> std::ops::Range<usize> {
        self.blocks
            .iter()
            .find(|span| span.block == block)
            .map(|span| span.start..span.end)
            .unwrap_or(0..0)
    }
}

/// One subject's contribution to a complete evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FirstOrderSubjectContribution {
    pub subject: SubjectId,
    pub counts: FirstOrderRecordCounts,
    pub value: f64,
    pub log_scale_value: f64,
    /// Empty when only the value was asked for.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub score: Vec<f64>,
}

/// Why a subject has no FO contribution. The serialized names are stable codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FirstOrderSubjectFailureCode {
    /// A censored or aggregate record, which the law has no term for.
    UnsupportedRecord,
    /// An observed record with no observed value.
    MissingObservation,
    /// A log-normal record whose observation is not positive.
    NonpositiveLogNormalObservation,
    /// A log-normal record whose prediction is not positive.
    NonpositiveLogNormalPrediction,
    /// A record whose residual variance is not positive and finite.
    ZeroOrNonfiniteVariance,
    /// The subject's `V` does not factor.
    MarginalCovarianceNotPositiveDefinite,
    /// The subject's value or score is not finite.
    NonfiniteContribution,
    /// The subject could not be simulated or its covariates bound.
    SubjectEvaluation,
    /// The conditional mode search did not converge (the conditional law only): the law would be
    /// linearized somewhere that is not the mode and differentiated as if it were.
    ConditionalModeNotConverged,
    /// The conditional Hessian had no factor at the mode (the conditional law only), so the
    /// mode's sensitivity `d eta_hat / d theta` was not the exact one.
    ConditionalHessianNotPositiveDefinite,
    /// A node of the prior-moment rule could not be evaluated (`PriorMomentGaussianContinuous`,
    /// issue #222): its ordinal and whitened coordinates are in the message.
    NodeEvaluation,
}

/// A subject that failed, with the rows the failure is about.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FirstOrderSubjectFailure {
    pub subject: SubjectId,
    pub code: FirstOrderSubjectFailureCode,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub source_rows: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record_state: Option<FirstOrderUnsupportedRecordState>,
    pub message: String,
}

/// One evaluation of the objective over a population. `value`, `score` and `fisher` are present
/// only when every subject was evaluated (`failures` empty); an incomplete evaluation keeps every
/// subject in `total_subjects` and names each failure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FirstOrderEvaluation {
    pub declaration: FirstOrderObjectiveDeclaration,
    pub layout: FirstOrderParameterLayout,
    pub total_subjects: usize,
    pub counts: FirstOrderRecordCounts,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_scale_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fisher: Option<InformationMatrix>,
    pub subjects: Vec<FirstOrderSubjectContribution>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<FirstOrderSubjectFailure>,
}

impl FirstOrderEvaluation {
    pub fn is_complete(&self) -> bool {
        self.failures.is_empty() && self.value.is_some()
    }
}

/// One subject's result: its contribution and, when asked for, its information.
struct SubjectOutcome {
    contribution: FirstOrderSubjectContribution,
    information: Option<Vec<Vec<f64>>>,
}

fn failure(
    subject: &SubjectId,
    code: FirstOrderSubjectFailureCode,
    source_rows: Vec<usize>,
    message: String,
) -> FirstOrderSubjectFailure {
    FirstOrderSubjectFailure {
        subject: subject.clone(),
        code,
        source_rows,
        record_state: None,
        message,
    }
}

/// The declaration of the objective on `model` under `policy`.
pub fn first_order_gaussian_declaration(
    model: &ExecutableModelPlan,
    point: LinearizationPoint,
    variant: FirstOrderInformationVariant,
    policy: &RuntimePolicy,
) -> FirstOrderObjectiveDeclaration {
    let observation_scales = (0..model.endpoint_count())
        .map(|endpoint| FirstOrderEndpointScale {
            endpoint: model.model.endpoints[endpoint].id.0.clone(),
            scale: match law_scale(model.endpoint_residual(endpoint)) {
                Some(LawScale::Log) => "log",
                Some(LawScale::Natural) => "natural",
                // A Kalman innovation law's records (issue #494).
                None if point == LinearizationPoint::Zero && model.process_noise().is_some() => {
                    "natural"
                }
                None => "unsupported",
            }
            .into(),
        })
        .collect();
    let normalization = "negative log density with n_i ln(2 pi) included; a log-normal record is \
        stated on ln y and the value adds ln y per such record (the density of the original \
        data); log_scale_value omits it"
        .into();
    let occasions = point == LinearizationPoint::Zero && model.occasion_block.is_some();
    let extensions = point == LinearizationPoint::Zero;
    let covariates = extensions && model.frem().is_some();
    let process_noise = extensions && model.process_noise().is_some();
    let groups = extensions && mantra_engine::subject_unit::of(model).is_some();
    let supported_hierarchy = if groups {
        "group-level Gaussian random effects, their members' subject (and occasion) effects nested \
         within them; each independent group is one law (issue #494)"
    } else if covariates {
        "single-level subject Gaussian random effects, jointly Gaussian with the coordinates of the \
         continuous baseline covariates (issue #494)"
    } else if occasions {
        "subject Gaussian random effects with occasion-level (and period-level) Gaussian random \
         effects nested within the subject (issue #315)"
    } else {
        "single-level subject Gaussian random effects"
    }
    .into();
    match point {
        LinearizationPoint::Zero => FirstOrderObjectiveDeclaration {
            objective_name: FIRST_ORDER_GAUSSIAN_OBJECTIVE.into(),
            linearization: point,
            observation_scales,
            normalization,
            linearization_point: if groups {
                "every group's, subject's (and occasion's) effects = 0"
            } else if occasions {
                "eta = 0 and every occasion's (and period's) kappa = 0"
            } else {
                point.description()
            }
            .into(),
            random_effect_treatment: if groups {
                "marginalized to first order: linearized in every level's effects at zero, the \
                 records of all of a group's members jointly N(f, J P J^T + R) with P the prior \
                 covariance of the group's effects and its members' own, so members share the \
                 group's part of J P J^T; not the Laplace marginal"
            } else if covariates {
                "marginalized to first order: linearized in eta at eta = 0, the records and the \
                 observed covariates' coordinates jointly N([f; mu], J S J^T + R) with S the joint \
                 covariance of effects and coordinates, a missing covariate marginalized; not the \
                 Laplace marginal"
            } else if occasions {
                "marginalized to first order: linearized in eta and every occasion's (and \
                 period's) kappa at zero, V = J blockdiag(Omega, Pi x K, Rho x M) J^T + R over \
                 the subject's K occasion and M period groups, carry-over between occasions in J; \
                 not the Laplace marginal"
            } else {
                "marginalized to first order: linearized in eta at eta = 0, V = J Omega J^T + R; \
                 not the Laplace marginal"
            }
            .into(),
            supported_hierarchy,
            residual_variance: if process_noise {
                "R = the records' joint covariance given eta = 0 under the exact Kalman law, process \
                 and measurement noise together; not diagonal"
            } else {
                "R = diag(Var(y | mu)) at eta = 0, the observation variance; not \
                the 1 / fisher_weight working variance"
            }
            .into(),
            laplace_blocks: "none (FirstOrderGaussianContinuous has no conditional-mode search)"
                .into(),
            model_fisher_source: "expected Fisher information of this first-order Gaussian law, \
                exact in theta"
                .into(),
            model_fisher_variant: variant,
            moment_rule: None,
            execution: policy.execution.provenance(),
        },
        LinearizationPoint::ConditionalMode => FirstOrderObjectiveDeclaration {
            objective_name: FIRST_ORDER_CONDITIONAL_GAUSSIAN_OBJECTIVE.into(),
            linearization: point,
            observation_scales,
            normalization,
            linearization_point: point.description().into(),
            random_effect_treatment: "marginalized to first order about the conditional mode: \
                linearized in eta at eta_hat, mean f(eta_hat) - J eta_hat, V = J Omega J^T + R, \
                with eta_hat's dependence on every coordinate carried exactly (implicit function \
                theorem); not the Laplace marginal"
                .into(),
            supported_hierarchy,
            residual_variance: "R = diag(Var(y | mu)) at the population prediction f(theta, 0), \
                the observation variance (it does not move with the random effects); not the \
                1 / fisher_weight working variance"
                .into(),
            laplace_blocks: "none: the conditional mode search is the LaplaceContinuous one, and \
                a subject whose search did not converge or whose conditional Hessian had no \
                factor at the mode fails by name; no Laplace term is read"
                .into(),
            model_fisher_source: "expected Fisher information of this linearized Gaussian law, \
                its mean and covariance differentiated totally (through the mode), exact in theta"
                .into(),
            model_fisher_variant: variant,
            moment_rule: None,
            execution: policy.execution.provenance(),
        },
    }
}

/// The declaration of `law` on `model` under `policy`.
pub fn gaussian_law_declaration(
    model: &ExecutableModelPlan,
    law: GaussianLaw,
    variant: FirstOrderInformationVariant,
    policy: &RuntimePolicy,
) -> FirstOrderObjectiveDeclaration {
    match law {
        GaussianLaw::Linearized(point) => {
            first_order_gaussian_declaration(model, point, variant, policy)
        }
        GaussianLaw::PriorMoment(rule) => {
            let base =
                first_order_gaussian_declaration(model, LinearizationPoint::Zero, variant, policy);
            FirstOrderObjectiveDeclaration {
                objective_name: PRIOR_MOMENT_GAUSSIAN_OBJECTIVE.into(),
                linearization_point: "none: the law is not linearized; its mean and covariance are \
                    the observed records' prior moments"
                    .into(),
                random_effect_treatment: format!(
                    "Gaussian projection of the marginal law: eta = B(c) w with B B^T = Omega the \
                     lower Cholesky factor of the basis that moves with Omega's chart, w ~ N(0, I), \
                     eta in the plan's declared order; m = sum_k omega_k f(B w_k), V = sum_k \
                     omega_k (f_k - m)(f_k - m)^T + R over a fixed product Gauss-Hermite rule of {} \
                     points per dimension (closed-form nodes, positive weights), reduced in node \
                     order; not the Laplace marginal and not the marginal likelihood; research \
                     pilot (issue #222)",
                    rule.points_per_dimension
                ),
                supported_hierarchy: "single-level subject Gaussian random effects, at most 3, no \
                    `same` replica or held group"
                    .into(),
                residual_variance: "R = diag(sigma_e^2), a constant additive residual (the pilot \
                    refuses any other)"
                    .into(),
                laplace_blocks: "none (no conditional-mode search)".into(),
                model_fisher_source: "expected Fisher information of this Gaussian law, exact in \
                    theta for the finite rule"
                    .into(),
                moment_rule: Some(rule),
                ..base
            }
        }
    }
}

/// The layout of the objective's coordinates on `model`.
pub fn first_order_gaussian_layout(
    model: &ExecutableModelPlan,
) -> Result<FirstOrderParameterLayout> {
    let layout = Layout::of(model)?;
    let parameters = crate::population_conditional_nll_closure::theta_parameter_names(model);
    if parameters.len() != layout.dimension {
        return Err(MantraError::Validation(format!(
            "first_order_gaussian_layout: {} coordinate labels for a {}-coordinate law",
            parameters.len(),
            layout.dimension
        )));
    }
    let p = layout.p();
    let r = layout.free_residual.len();
    let response_end = p + r + model.omega_coordinate_dimension();
    let omega_end = response_end + model.frem_coordinate_dimension();
    let mut blocks = vec![
        FirstOrderBlockSpan {
            block: FirstOrderBlock::Fixed,
            start: 0,
            end: p,
        },
        FirstOrderBlockSpan {
            block: FirstOrderBlock::Residual,
            start: p,
            end: p + r,
        },
        FirstOrderBlockSpan {
            block: FirstOrderBlock::Omega,
            start: p + r,
            end: response_end,
        },
    ];
    let mut chart = format!(
        "{}; residual: {}; omega: log-cholesky",
        model.free_fixed_chart_description(),
        model.free_residual_coordinate_labels().join(", ")
    );
    if omega_end > response_end {
        blocks.push(FirstOrderBlockSpan {
            block: FirstOrderBlock::Frem,
            start: response_end,
            end: omega_end,
        });
        chart.push_str(
            "; frem: covariate means, then the joint factor's covariate rows, log-cholesky",
        );
    }
    // The occasion and period tiers' coordinates after Omega's (issue #315), as the closures'
    // theta order puts them.
    let pi_end = omega_end
        + model
            .occasion_block
            .as_ref()
            .map_or(0, |_| model.pi_coordinate_dimension());
    if pi_end > omega_end {
        blocks.push(FirstOrderBlockSpan {
            block: FirstOrderBlock::Pi,
            start: omega_end,
            end: pi_end,
        });
        chart.push_str("; pi: log-cholesky");
    }
    if layout.dimension > pi_end {
        blocks.push(FirstOrderBlockSpan {
            block: FirstOrderBlock::Rho,
            start: pi_end,
            end: layout.dimension,
        });
        chart.push_str("; rho: log-cholesky");
    }
    Ok(FirstOrderParameterLayout {
        parameters,
        blocks,
        chart,
    })
}

/// The first-order objective linearized at `point` over `population` (see the module doc):
/// `FirstOrderGaussianContinuous` at `eta = 0`, `FirstOrderConditionalGaussianContinuous` at the
/// conditional mode. An `Err` is a plan the law is not defined on, refused by name before any
/// subject is evaluated; a subject that cannot be evaluated is a failure inside the returned
/// evaluation.
pub fn first_order_gaussian_evaluation(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    point: LinearizationPoint,
    variant: FirstOrderInformationVariant,
    want: FirstOrderWant,
    policy: &RuntimePolicy,
) -> Result<FirstOrderEvaluation> {
    gaussian_law_evaluation(
        model,
        population,
        GaussianLaw::Linearized(point),
        variant,
        want,
        policy,
    )
}

/// One evaluation of `law` over `population`: the first-order laws' evaluation, and the
/// prior-moment law's (issue #222), through the same value, score and Fisher assembly.
pub fn gaussian_law_evaluation(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    law: GaussianLaw,
    variant: FirstOrderInformationVariant,
    want: FirstOrderWant,
    policy: &RuntimePolicy,
) -> Result<FirstOrderEvaluation> {
    // The law at `eta = 0` linearizes every occasion's kappa too (issue #315) and has the terms of
    // `first_order_extensions` (issue #494); the conditional and prior-moment laws have neither.
    require_first_order_law(
        model,
        law.objective_name(),
        law == GaussianLaw::Linearized(LinearizationPoint::Zero),
    )?;
    let layout = first_order_gaussian_layout(model)?;
    let dimension = layout.parameters.len();
    let (precomputed, basis) = match law {
        GaussianLaw::Linearized(LinearizationPoint::Zero) => (None, None),
        GaussianLaw::Linearized(LinearizationPoint::ConditionalMode) => {
            (Some(OmegaPrecomputedDerivatives::for_omega(model)?), None)
        }
        GaussianLaw::PriorMoment(_) => {
            require_prior_moment_scope(model)?;
            (None, Some(MovingBasis::for_omega(model)?))
        }
    };
    let prior = match (law, basis.as_ref()) {
        (GaussianLaw::PriorMoment(rule), Some(basis)) => Some((rule, basis)),
        _ => None,
    };
    // A free `omega` or `sigma` read is a coordinate of its own, folded back below (issue #494).
    let leaves = if law == GaussianLaw::Linearized(LinearizationPoint::Zero) {
        LeafFold::new(model)?
    } else {
        None
    };
    if leaves.is_some() && variant == FirstOrderInformationVariant::BlockDiagonal {
        return Err(MantraError::Unsupported(format!(
            "{}: the block_diagonal information leaves out what couples the mean and the covariance \
             parameters, and a free omega or sigma read puts one parameter in both; declare the \
             full information",
            law.objective_name()
        )));
    }
    let differentiated = leaves.as_ref().map_or(model, |leaves| &leaves.plan);
    let results =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
            mantra_exec::map(
                mantra_exec::Axis::Subject,
                &population.subjects,
                |subject| {
                    subject_outcome(
                        differentiated,
                        subject,
                        precomputed.as_ref(),
                        prior,
                        variant,
                        want,
                        policy,
                    )
                },
            )
        })?;
    let order = policy.execution.reduction();
    let mut counts = FirstOrderRecordCounts::default();
    let mut value = mantra_exec::reduce::Accumulator::scalar(order);
    let mut log_scale_value = mantra_exec::reduce::Accumulator::scalar(order);
    let mut score = mantra_exec::reduce::Accumulator::vector(order, dimension);
    let mut fisher = mantra_exec::reduce::Accumulator::matrix(order, dimension, dimension);
    let mut subjects = Vec::with_capacity(results.len());
    let mut failures = Vec::new();
    for result in results {
        match result {
            Ok(mut outcome) => {
                if let (Some(leaves), Some(information)) = (&leaves, &outcome.information) {
                    outcome.contribution.score = leaves.vector(&outcome.contribution.score)?;
                    outcome.information = Some(leaves.matrix(information)?);
                }
                counts.add(&outcome.contribution.counts);
                value.add(&outcome.contribution.value);
                log_scale_value.add(&outcome.contribution.log_scale_value);
                if want == FirstOrderWant::ValueScoreFisher {
                    score.add_slice(&outcome.contribution.score);
                    if let Some(information) = &outcome.information {
                        fisher.add_rows(information);
                    }
                }
                subjects.push(outcome.contribution);
            }
            Err(failed) => {
                let (subject_counts, failed) = *failed;
                counts.add(&subject_counts);
                failures.push(failed);
            }
        }
    }
    let declaration = gaussian_law_declaration(model, law, variant, policy);
    let complete = failures.is_empty();
    let full = complete && want == FirstOrderWant::ValueScoreFisher;
    let fisher = full.then(|| {
        let values = fisher.finish();
        InformationMatrix {
            kind: match law {
                GaussianLaw::Linearized(point) => InformationKind::FirstOrderFisherRao {
                    variant,
                    linearization: point,
                },
                GaussianLaw::PriorMoment(rule) => InformationKind::PriorMomentGaussianFisherRao {
                    variant,
                    points_per_dimension: rule.points_per_dimension,
                },
            },
            parameters: layout.parameters.clone(),
            chart: layout.chart.clone(),
            expectation: match law {
                GaussianLaw::PriorMoment(rule) => format!(
                    "Fisher information of each subject's prior-moment Gaussian law of its \
                     observed records ({} points per dimension, {} variant), exact in theta for \
                     that finite rule",
                    rule.points_per_dimension,
                    variant.name()
                ),
                GaussianLaw::Linearized(LinearizationPoint::Zero) => format!(
                    "Fisher information of each subject's first-order Gaussian marginal law of \
                     its observed records{} ({} variant), exact in theta",
                    if model.frem().is_some() {
                        " and observed covariates"
                    } else {
                        ""
                    },
                    variant.name()
                ),
                GaussianLaw::Linearized(LinearizationPoint::ConditionalMode) => format!(
                    "Fisher information of each subject's Gaussian law of its observed records \
                     linearized at its conditional mode ({} variant), mean and covariance \
                     differentiated through the mode, exact in theta",
                    variant.name()
                ),
            },
            random_effect_treatment: declaration.random_effect_treatment.clone(),
            observation_model: observation_model_label(model),
            censoring_treatment: "censored records fail their subject (no Gaussian-law treatment)"
                .into(),
            missing_treatment: "missing and excluded records contribute nothing".into(),
            regularization: 0.0,
            factorization_status: factorization_status(&values),
            values,
        }
    });
    Ok(FirstOrderEvaluation {
        declaration,
        layout,
        total_subjects: population.subjects.len(),
        counts,
        value: complete.then(|| value.finish()),
        log_scale_value: complete.then(|| log_scale_value.finish()),
        score: full.then(|| score.finish()),
        fisher,
        subjects,
        failures,
    })
}

/// A failed subject, with its records counted.
type SubjectFailed = Box<(FirstOrderRecordCounts, FirstOrderSubjectFailure)>;

/// One subject's contribution, or its failure (with the records counted either way).
/// `precomputed` is present exactly for the law linearized at the conditional mode.
fn subject_outcome(
    model: &ExecutableModelPlan,
    subject: &mantra_data::SubjectEvents,
    precomputed: Option<&OmegaPrecomputedDerivatives>,
    prior: Option<(PriorMomentRule, &MovingBasis)>,
    variant: FirstOrderInformationVariant,
    want: FirstOrderWant,
    policy: &RuntimePolicy,
) -> std::result::Result<SubjectOutcome, SubjectFailed> {
    use FirstOrderSubjectFailureCode as Code;
    let id = &subject.subject;
    let evaluation_failure = |error: MantraError| -> SubjectFailed {
        Box::new((
            FirstOrderRecordCounts::default(),
            failure(id, Code::SubjectEvaluation, Vec::new(), error.to_string()),
        ))
    };
    let bound = mantra_engine::covariates::bind_subject_covariates(model, subject)
        .map_err(evaluation_failure)?;
    let plan = bound.as_ref().unwrap_or(model);
    let layout = Layout::of(plan).map_err(evaluation_failure)?;
    let (records, tiers) = subject_records_tiered(plan, subject, policy.generic_ode_solver)
        .map_err(evaluation_failure)?;
    let counts = records.counts;
    let fail = |code, rows, message| Err(Box::new((counts, failure(id, code, rows, message))));
    if let Some(&(_, state)) = records.unsupported.first() {
        let rows: Vec<usize> = records
            .unsupported
            .iter()
            .filter(|(_, s)| *s == state)
            .map(|(row, _)| *row)
            .collect();
        let mut failed = failure(
            id,
            Code::UnsupportedRecord,
            rows.clone(),
            format!(
                "{FIRST_ORDER_GAUSSIAN_OBJECTIVE}: rows {rows:?} of {} are {}; the first-order \
                 Gaussian law has no term for them",
                id.0,
                match state {
                    FirstOrderUnsupportedRecordState::Censored => "censored",
                    FirstOrderUnsupportedRecordState::Aggregate => "aggregate records",
                }
            ),
        );
        failed.record_state = Some(state);
        return Err(Box::new((counts, failed)));
    }
    // The conditional mode, its exact sensitivity and the jets there (the conditional law only).
    let conditional = match precomputed {
        None => None,
        Some(precomputed) => {
            let mode = subject_mode_and_sensitivity_moving(model, subject, policy, precomputed)
                .map_err(|error| {
                    Box::new((
                        counts,
                        failure(id, Code::SubjectEvaluation, Vec::new(), error.to_string()),
                    ))
                })?;
            if !mode.converged {
                return fail(
                    Code::ConditionalModeNotConverged,
                    Vec::new(),
                    format!(
                        "{FIRST_ORDER_CONDITIONAL_GAUSSIAN_OBJECTIVE}: the conditional mode search \
                         of {} did not converge, so the law would be linearized away from the mode",
                        id.0
                    ),
                );
            }
            if mode.eta_hessian_damping > 0.0 {
                return fail(
                    Code::ConditionalHessianNotPositiveDefinite,
                    Vec::new(),
                    format!(
                        "{FIRST_ORDER_CONDITIONAL_GAUSSIAN_OBJECTIVE}: the conditional Hessian of \
                         {} has no factor at the mode (damping {:e}), so the mode's sensitivity \
                         is not the exact one",
                        id.0, mode.eta_hessian_damping
                    ),
                );
            }
            if mode
                .eta_theta_sensitivity
                .iter()
                .any(|row| row.len() != layout.dimension)
            {
                return fail(
                    Code::SubjectEvaluation,
                    Vec::new(),
                    format!(
                        "{FIRST_ORDER_CONDITIONAL_GAUSSIAN_OBJECTIVE}: the mode sensitivity of {} \
                         is not over the law's {} coordinates",
                        id.0, layout.dimension
                    ),
                );
            }
            let at_mode =
                subject_records_at(plan, subject, &mode.eta_hat, policy.generic_ode_solver)
                    .map_err(|error| {
                        Box::new((
                            counts,
                            failure(id, Code::SubjectEvaluation, Vec::new(), error.to_string()),
                        ))
                    })?;
            if at_mode.jets.len() != records.jets.len()
                || at_mode
                    .jets
                    .iter()
                    .zip(&records.jets)
                    .any(|(a, b)| a.source_row != b.source_row || a.endpoint != b.endpoint)
            {
                return fail(
                    Code::SubjectEvaluation,
                    Vec::new(),
                    format!(
                        "{FIRST_ORDER_CONDITIONAL_GAUSSIAN_OBJECTIVE}: the observed records of {} \
                         at the mode are not those at eta = 0",
                        id.0
                    ),
                );
            }
            Some((mode, at_mode.jets))
        }
    };
    let derivatives = want == FirstOrderWant::ValueScoreFisher;
    let (law, residuals, jacobian) = match prior {
        Some((rule, basis)) => {
            // The prior-moment law (issue #222, research pilot): its observed records are those
            // at the prior mean, in order.
            let mut observed = Vec::with_capacity(records.jets.len());
            for jets in &records.jets {
                let Some(observation) = jets.observation else {
                    return fail(
                        Code::MissingObservation,
                        vec![jets.source_row],
                        format!(
                            "row {} of {} is observed but has no value",
                            jets.source_row, id.0
                        ),
                    );
                };
                observed.push(ObservedRecord {
                    source_row: jets.source_row,
                    endpoint: jets.endpoint,
                    observation,
                });
            }
            match prior_moment_law(
                plan,
                subject,
                &layout,
                basis,
                rule,
                &observed,
                derivatives,
                policy,
            ) {
                Ok((law, residuals)) => (law, residuals, 0.0),
                Err(PriorMomentFailure::Node { ordinal, w, error }) => {
                    return fail(
                        Code::NodeEvaluation,
                        Vec::new(),
                        format!(
                            "{PRIOR_MOMENT_GAUSSIAN_OBJECTIVE}: node {ordinal} (whitened \
                             coordinates {w:?}) of {} could not be evaluated: {error}",
                            id.0
                        ),
                    );
                }
                Err(PriorMomentFailure::Records(message)) => {
                    return fail(Code::SubjectEvaluation, Vec::new(), message);
                }
                Err(PriorMomentFailure::Covariance) => {
                    return fail(
                        Code::MarginalCovarianceNotPositiveDefinite,
                        Vec::new(),
                        format!(
                            "{PRIOR_MOMENT_GAUSSIAN_OBJECTIVE}: the moment covariance of {} is not \
                             positive definite",
                            id.0
                        ),
                    );
                }
            }
        }
        None => {
            let mut terms: Vec<RecordTerms<f64>> = Vec::with_capacity(records.jets.len());
            let mut residuals = Vec::with_capacity(records.jets.len());
            let mut jacobian = 0.0;
            let correlated = if model.process_noise().is_some() {
                match process_noise_law(model, subject, &layout, &records.jets) {
                    Ok((given, covariance)) => {
                        terms = given;
                        Some(covariance)
                    }
                    Err(error) => {
                        return fail(Code::SubjectEvaluation, Vec::new(), error.to_string())
                    }
                }
            } else {
                None
            };
            for (index, jets) in records.jets.iter().enumerate() {
                if correlated.is_some() {
                    let Some(observation) = jets.observation else {
                        return fail(
                            Code::MissingObservation,
                            vec![jets.source_row],
                            format!(
                                "row {} of {} is observed but has no value",
                                jets.source_row, id.0
                            ),
                        );
                    };
                    residuals.push(observation - terms[index].mean);
                    continue;
                }
                let linearized = match &conditional {
                    None => record_terms_at(plan, &layout, jets, None),
                    Some((mode, at_mode)) => record_terms_at(
                        plan,
                        &layout,
                        &at_mode[index],
                        Some(&ModeLinearization {
                            eta_hat: &mode.eta_hat,
                            sensitivity: &mode.eta_theta_sensitivity,
                            population: jets,
                        }),
                    ),
                };
                let terms_of = match linearized {
                    Ok(terms) => terms,
                    Err(term_failure) => {
                        let code = match term_failure {
                            RecordTermFailure::NonpositiveLogNormalPrediction { .. } => {
                                Code::NonpositiveLogNormalPrediction
                            }
                            RecordTermFailure::ZeroOrNonfiniteVariance { .. } => {
                                Code::ZeroOrNonfiniteVariance
                            }
                        };
                        return fail(code, vec![term_failure.row()], term_failure.message(id));
                    }
                };
                let Some(observation) = jets.observation else {
                    return fail(
                        Code::MissingObservation,
                        vec![jets.source_row],
                        format!(
                            "row {} of {} is observed but has no value",
                            jets.source_row, id.0
                        ),
                    );
                };
                let scale = law_scale(plan.endpoint_residual(jets.endpoint))
                    .expect("checked by require_first_order_information");
                let residual = match scale {
                    LawScale::Natural => observation - terms_of.mean,
                    LawScale::Log => {
                        if !(observation > 0.0 && observation.is_finite()) {
                            return fail(
                                Code::NonpositiveLogNormalObservation,
                                vec![jets.source_row],
                                format!(
                                    "row {} of {} observes {observation}, which a log-normal law cannot \
                                     take",
                                    jets.source_row, id.0
                                ),
                            );
                        }
                        let ln_y = math::ln(observation);
                        jacobian += ln_y;
                        ln_y - terms_of.mean
                    }
                };
                residuals.push(residual);
                terms.push(terms_of);
            }
            if let Some(block) = plan.frem() {
                match covariate_records(plan, block, &layout, &mut terms, &mut residuals) {
                    Ok(scale) => jacobian += scale,
                    Err(error) => {
                        return fail(Code::SubjectEvaluation, Vec::new(), error.to_string())
                    }
                }
            }
            let law = match subject_law_tiered(
                &layout,
                &terms,
                id,
                derivatives,
                tiers,
                correlated.as_ref(),
            ) {
                Ok(law) => law,
                Err(error) => {
                    let message = error.to_string();
                    let code = if message.contains(FIRST_ORDER_COVARIANCE_NOT_POSITIVE_DEFINITE) {
                        Code::MarginalCovarianceNotPositiveDefinite
                    } else {
                        Code::SubjectEvaluation
                    };
                    return fail(code, Vec::new(), message);
                }
            };
            (law, residuals, jacobian)
        }
    };
    let (log_scale_value, score) =
        law_value_and_score(&law, &residuals, layout.dimension, derivatives);
    let value = log_scale_value + jacobian;
    if !value.is_finite() || score.iter().any(|v| !v.is_finite()) {
        return fail(
            Code::NonfiniteContribution,
            Vec::new(),
            format!("{} has a nonfinite first-order contribution", id.0),
        );
    }
    let information = derivatives.then(|| law_information(&law, &layout, variant));
    Ok(SubjectOutcome {
        contribution: FirstOrderSubjectContribution {
            subject: id.clone(),
            counts,
            value,
            log_scale_value,
            score,
        },
        information,
    })
}

/// The law-scale negative log density of `residuals` under `law` and, with `derivatives`, its
/// exact score (see the module doc).
#[allow(clippy::needless_range_loop)]
fn law_value_and_score(
    law: &SubjectLaw<f64>,
    residuals: &[f64],
    dimension: usize,
    derivatives: bool,
) -> (f64, Vec<f64>) {
    let n = law.n;
    if n == 0 {
        return (
            0.0,
            if derivatives {
                vec![0.0; dimension]
            } else {
                Vec::new()
            },
        );
    }
    let alpha = solve(&law.lower, residuals);
    let mut log_det = 0.0;
    for i in 0..n {
        log_det += math::ln(law.lower[i][i]);
    }
    log_det *= 2.0;
    let mut quadratic = 0.0;
    for i in 0..n {
        quadratic += residuals[i] * alpha[i];
    }
    let value = 0.5 * (n as f64 * math::ln(2.0 * std::f64::consts::PI) + log_det + quadratic);
    if !derivatives {
        return (value, Vec::new());
    }
    let mut score = vec![0.0; dimension];
    for a in 0..dimension {
        let mut mean = 0.0;
        for i in 0..n {
            mean += law.dmu_columns[a][i] * alpha[i];
        }
        let mut trace = 0.0;
        for i in 0..n {
            trace += law.scored[a][i][i];
        }
        let dv = &law.derivatives[a];
        let mut form = 0.0;
        for i in 0..n {
            let mut row = 0.0;
            for k in 0..n {
                row += dv[i][k] * alpha[k];
            }
            form += alpha[i] * row;
        }
        score[a] = -mean + 0.5 * trace - 0.5 * form;
    }
    (value, score)
}

/// The schema of a [`FirstOrderEvaluationReport`].
pub const FIRST_ORDER_EVALUATION_SCHEMA: &str = "mantra.first-order-evaluation/v1alpha1";

/// What `mantra evaluate-population --population-objective first-order-gaussian-continuous`
/// writes: one evaluation of the objective at the package's own values, and what it was of.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FirstOrderEvaluationReport {
    pub schema_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<mantra_engine::EvaluationSource>,
    pub evaluation: FirstOrderEvaluation,
}
