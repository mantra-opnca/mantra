//! The `FirstOrderGaussianContinuous` population objective (issue #305): the realized-data
//! negative log likelihood of each subject's first-order Gaussian marginal law, its exact score
//! and the full Fisher information of the same law, from one differentiated-law assembly.
//!
//! For subject `i`, linearized in the random effects at `eta = 0`,
//!
//! ```text
//! y_i ~ N(mu_i, V_i),  mu_i = f_i(theta, 0),  V_i = J_i Omega J_i^T + R_i
//! l_i = 1/2 [n_i ln(2 pi) + ln det V_i + r_i^T V_i^-1 r_i],  r_i = y_i - mu_i
//! d_a l_i = -d_a mu_i^T V_i^-1 r_i + 1/2 tr(V_i^-1 d_a V_i) - 1/2 r_i^T V_i^-1 d_a V_i V_i^-1 r_i
//! ```
//!
//! `R_i` is the records' observation variance `Var(y | mu)` at `eta = 0`, never the
//! `1 / fisher_weight` working variance of a Laplace search metric. A log-normal record is stated
//! on `ln y`; the reported `value` is the density of the original data, which adds `ln y` per
//! log-normal record (as `LaplaceContinuous` does), and `log_scale_value` is the law's own.
//!
//! The Fisher information is [`crate::first_order_fisher_rao_information`]'s, computed from the
//! very law the value and score are read from (`first_order_marginal::subject_law`); nothing here
//! linearizes the model a second time. The objective is a named approximation: not
//! `LaplaceContinuous`, not a lower-order Laplace term, and it has no Laplace blocks.
//!
//! Every subject is evaluated. A subject that cannot be (an unsupported record, a variance that is
//! not positive, a covariance that does not factor) is a named failure with its source rows, the
//! evaluation is then incomplete and carries no value, and no subject is ever left out of a sum.

use mantra_data::SegmentedPopulation;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{math, ExecutionProvenance, MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::first_order_marginal::{
    law_information, law_scale, record_terms_checked, require_first_order_information, solve,
    subject_law, subject_records, FirstOrderInformationVariant, FirstOrderRecordCounts,
    FirstOrderUnsupportedRecordState, LawScale, Layout, RecordTermFailure, RecordTerms, SubjectLaw,
    FIRST_ORDER_COVARIANCE_NOT_POSITIVE_DEFINITE,
};
use crate::{factorization_status, observation_model_label, InformationKind, InformationMatrix};

/// The objective's name, everywhere it is reported.
pub const FIRST_ORDER_GAUSSIAN_OBJECTIVE: &str = "FirstOrderGaussianContinuous";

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
    pub observation_scales: Vec<FirstOrderEndpointScale>,
    pub normalization: String,
    pub linearization_point: String,
    pub random_effect_treatment: String,
    pub supported_hierarchy: String,
    pub residual_variance: String,
    pub laplace_blocks: String,
    pub model_fisher_source: String,
    pub model_fisher_variant: FirstOrderInformationVariant,
    pub execution: ExecutionProvenance,
}

/// A coordinate block of the objective's layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FirstOrderBlock {
    Fixed,
    Residual,
    Omega,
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
    variant: FirstOrderInformationVariant,
    policy: &RuntimePolicy,
) -> FirstOrderObjectiveDeclaration {
    let observation_scales = (0..model.endpoint_count())
        .map(|endpoint| FirstOrderEndpointScale {
            endpoint: model.model.endpoints[endpoint].id.0.clone(),
            scale: match law_scale(model.endpoint_residual(endpoint)) {
                Some(LawScale::Log) => "log",
                Some(LawScale::Natural) => "natural",
                None => "unsupported",
            }
            .into(),
        })
        .collect();
    FirstOrderObjectiveDeclaration {
        objective_name: FIRST_ORDER_GAUSSIAN_OBJECTIVE.into(),
        observation_scales,
        normalization: "negative log density with n_i ln(2 pi) included; a log-normal record is \
            stated on ln y and the value adds ln y per such record (the density of the original \
            data); log_scale_value omits it"
            .into(),
        linearization_point: "eta = 0".into(),
        random_effect_treatment: "marginalized to first order: linearized in eta at eta = 0, \
            V = J Omega J^T + R; not the Laplace marginal"
            .into(),
        supported_hierarchy: "single-level subject Gaussian random effects".into(),
        residual_variance: "R = diag(Var(y | mu)) at eta = 0, the observation variance; not the \
            1 / fisher_weight working variance"
            .into(),
        laplace_blocks: "none (FirstOrderGaussianContinuous has no conditional-mode search)".into(),
        model_fisher_source: "expected Fisher information of this first-order Gaussian law, \
            exact in theta"
            .into(),
        model_fisher_variant: variant,
        execution: policy.execution.provenance(),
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
    Ok(FirstOrderParameterLayout {
        parameters,
        blocks: vec![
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
                end: layout.dimension,
            },
        ],
        chart: format!(
            "{}; residual: {}; omega: log-cholesky",
            model.free_fixed_chart_description(),
            model.free_residual_coordinate_labels().join(", ")
        ),
    })
}

/// The `FirstOrderGaussianContinuous` objective over `population` (see the module doc). An `Err`
/// is a plan the law is not defined on, refused by name before any subject is evaluated; a subject
/// that cannot be evaluated is a failure inside the returned evaluation.
pub fn first_order_gaussian_evaluation(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    variant: FirstOrderInformationVariant,
    want: FirstOrderWant,
    policy: &RuntimePolicy,
) -> Result<FirstOrderEvaluation> {
    require_first_order_information(model, FIRST_ORDER_GAUSSIAN_OBJECTIVE)?;
    let layout = first_order_gaussian_layout(model)?;
    let dimension = layout.parameters.len();
    let results =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
            mantra_exec::map(
                mantra_exec::Axis::Subject,
                &population.subjects,
                |subject| subject_outcome(model, subject, variant, want, policy),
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
            Ok(outcome) => {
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
    let declaration = first_order_gaussian_declaration(model, variant, policy);
    let complete = failures.is_empty();
    let full = complete && want == FirstOrderWant::ValueScoreFisher;
    let fisher = full.then(|| {
        let values = fisher.finish();
        InformationMatrix {
            kind: InformationKind::FirstOrderFisherRao { variant },
            parameters: layout.parameters.clone(),
            chart: layout.chart.clone(),
            expectation: format!(
                "Fisher information of each subject's first-order Gaussian marginal law of its \
                 observed records ({} variant), exact in theta",
                variant.name()
            ),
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
fn subject_outcome(
    model: &ExecutableModelPlan,
    subject: &mantra_data::SubjectEvents,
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
    let records =
        subject_records(plan, subject, policy.generic_ode_solver).map_err(evaluation_failure)?;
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
    let mut terms: Vec<RecordTerms<f64>> = Vec::with_capacity(records.jets.len());
    let mut residuals = Vec::with_capacity(records.jets.len());
    let mut jacobian = 0.0;
    for jets in &records.jets {
        let terms_of = match record_terms_checked(plan, &layout, jets) {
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
            LawScale::Natural => observation - jets.value,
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
                ln_y - math::ln(jets.value)
            }
        };
        residuals.push(residual);
        terms.push(terms_of);
    }
    let derivatives = want == FirstOrderWant::ValueScoreFisher;
    let law = match subject_law(&layout, &terms, id, derivatives) {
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
