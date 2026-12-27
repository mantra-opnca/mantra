//! The `LaplaceExpectedCurvatureContinuous` subject term (issue #222, `docs/lower-laplace.md`).
//!
//! The one-node Laplace term at the exact conditional mode `eta_hat` (the `LaplaceContinuous`
//! search, unchanged), with the conditional Hessian replaced by the expected information of the
//! observations at the mode plus the prior's:
//!
//! ```text
//! NLL_i = Q(eta_hat) + 1/2 ln|H_E| - q/2 ln(2 pi),   H_E = Omega^-1 + sum_j w_j g_j g_j^T
//! ```
//!
//! with `g_j = d f_j / d eta` and `w_j` the record's Fisher weight
//! (`ResidualError::fisher_weight_for_record`): `1/V + 1/2 (V'/V)^2` for the built-in normal
//! family, so the residual variance's own dependence on the prediction is in it, and
//! `1/(sigma f)^2` for a log-normal record. `ln|H_E|` is read in the prior's whitened basis,
//! `ln|I + L^T F L| - ln|Omega|`, as the Laplace term's is; `I + L^T F L` is the identity plus a
//! positive semidefinite matrix, so it always factors.
//!
//! The mode is the exact conditional objective's, and its sensitivity to the population
//! parameters (which the objective's gradient reads) is defined by the exact conditional
//! Hessian: a subject whose exact Hessian has no factor at the mode fails here exactly as under
//! `LaplaceContinuous` (issue #276). A censored or aggregate record, and a record whose variance
//! is not positive and finite, fail their subject by name: the expected-information curvature is
//! declared for the observed records of the Gaussian family only.

use mantra_data::SubjectEvents;
use mantra_model::{cholesky, ExecutableModelPlan, MantraError, ResidualError, RuntimePolicy};
use mantra_types::{math, Result};

use crate::prior_whitening::PriorWhitening;
use crate::{
    covariates, logdet_from_cholesky, EvaluationStage, PredictionRecordState, SubjectErrorKind,
    SubjectEvaluation, SubjectFailure, SubjectPartialState,
};

/// Refuses every scope the expected-information curvature is not declared on, by name.
pub fn reject_expected_curvature_scope(
    model: &ExecutableModelPlan,
    policy: &RuntimePolicy,
    entry_point: &str,
) -> Result<()> {
    crate::reject_population_mixture_for_information(model, entry_point)?;
    crate::reject_occasion_level_random_effects(model, entry_point)?;
    crate::reject_group_level_random_effects(model, entry_point)?;
    crate::reject_residual_effect_bindings(model, entry_point)?;
    crate::reject_iov_lumped(model, entry_point)?;
    crate::reject_frem_covariate_density(model, entry_point)?;
    if !model.held_zero_omega_indices().is_empty() {
        return Err(MantraError::Unsupported(format!(
            "{entry_point}: LaplaceExpectedCurvatureContinuous does not support held-zero \
             random-effect variances (issue #222)"
        )));
    }
    if policy.unidentifiable_eta_policy == mantra_model::UnidentifiableEtaPolicy::ShrinkToPriorMean
    {
        return Err(MantraError::Unsupported(format!(
            "{entry_point}: LaplaceExpectedCurvatureContinuous does not support \
             unidentifiable_eta_policy = shrink_to_prior_mean (it reads its curvature at a lifted, \
             non-stationary point; issue #222)"
        )));
    }
    if model.uses_observed_lag() {
        return Err(MantraError::Unsupported(format!(
            "{entry_point}: LaplaceExpectedCurvatureContinuous declares the expected information of \
             independent Gaussian-family records; an observed-lag likelihood is conditional on the \
             previous observation (issue #222)"
        )));
    }
    for endpoint in 0..model.endpoint_count() {
        if let ResidualError::Custom(custom) = model.endpoint_residual(endpoint) {
            return Err(MantraError::Unsupported(format!(
                "{entry_point}: endpoint {} has a {} likelihood; LaplaceExpectedCurvatureContinuous \
                 declares the expected information of the built-in normal family and the \
                 log-normal residual only (issue #222)",
                model.model.endpoints[endpoint].id.0,
                custom.family.name()
            )));
        }
    }
    Ok(())
}

fn failure(
    subject: &SubjectEvents,
    stage: EvaluationStage,
    kind: SubjectErrorKind,
    message: String,
    evaluation: &SubjectEvaluation,
) -> SubjectFailure {
    SubjectFailure {
        subject: subject.subject.clone(),
        stage,
        error_kind: kind,
        message,
        partial_state: Some(SubjectPartialState {
            iteration: evaluation.iterations,
            eta: evaluation.eta.clone(),
            gradient_norm: Some(evaluation.gradient_norm),
        }),
    }
}

/// The expected information `sum_j w_j g_j g_j^T` of `subject`'s observed records at `eta` under
/// `model` (covariates bound), in the eta basis. A censored or aggregate record, and a record whose
/// variance is zero (issue #312), are an error naming the row.
pub fn expected_curvature_information(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    policy: &RuntimePolicy,
) -> Result<Vec<Vec<f64>>> {
    let q = eta.len();
    let sensitivities =
        crate::eta_first_order_sensitivities(model, subject, eta, policy.generic_ode_solver)?;
    // Issue #312: name every zero-variance record of the subject, not only the first.
    let predictions: Vec<_> = sensitivities.iter().map(|s| s.prediction.clone()).collect();
    crate::zero_variance::require_positive_variances(&predictions, |p| {
        Ok(std::borrow::Cow::Borrowed(
            model.endpoint_residual(p.endpoint),
        ))
    })?;
    let mut information = vec![vec![0.0; q]; q];
    for sensitivity in &sensitivities {
        let prediction = &sensitivity.prediction;
        match prediction.record_state {
            PredictionRecordState::Missing | PredictionRecordState::Excluded => continue,
            PredictionRecordState::Observed => {}
            PredictionRecordState::Censored | PredictionRecordState::Aggregate => {
                return Err(MantraError::Unsupported(format!(
                    "LaplaceExpectedCurvatureContinuous: row {} of {} is {}; the expected-information \
                     curvature is declared for observed records only (issue #222)",
                    prediction.source_row,
                    subject.subject.0,
                    if prediction.record_state == PredictionRecordState::Censored {
                        "censored"
                    } else {
                        "an aggregate record"
                    }
                )));
            }
        }
        let residual = model.endpoint_residual(prediction.endpoint);
        if matches!(residual, ResidualError::LogNormal { .. }) && prediction.prediction <= 0.0 {
            return Err(MantraError::Numerical(format!(
                "LaplaceExpectedCurvatureContinuous: row {} of {} has prediction {}, which has no \
                 log-normal Fisher weight (issue #222)",
                prediction.source_row, subject.subject.0, prediction.prediction
            )));
        }
        // A record at zero residual variance has no weight: refused by name (issue #312).
        let weight = prediction.fisher_weight(residual)?;
        for (row, left) in information.iter_mut().zip(&sensitivity.eta_derivatives) {
            for (cell, right) in row.iter_mut().zip(&sensitivity.eta_derivatives) {
                *cell += weight * left * right;
            }
        }
    }
    Ok(information)
}

/// One subject's `LaplaceExpectedCurvatureContinuous` term. The returned evaluation is the
/// `LaplaceContinuous` one (mode, exact Hessian's log-determinant, diagnostics) with `laplace_nll`
/// the declared objective's term and `expected_curvature_log_determinant` its `ln|H_E|`.
pub(crate) fn evaluate_subject_expected_curvature(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    seed: Option<&[f64]>,
) -> std::result::Result<SubjectEvaluation, SubjectFailure> {
    let mut evaluation = crate::evaluate_subject_detailed_seeded(model, subject, policy, seed)?;
    let bound;
    let model = match covariates::bind_subject_covariates(model, subject) {
        Ok(Some(plan)) => {
            bound = plan;
            &bound
        }
        Ok(None) => model,
        Err(err) => {
            return Err(failure(
                subject,
                EvaluationStage::Predictions,
                crate::classify_subject_error(&err),
                err.to_string(),
                &evaluation,
            ))
        }
    };
    let q = evaluation.eta.len();
    let log_determinant = if q == 0 {
        0.0
    } else {
        let information = expected_curvature_information(model, subject, &evaluation.eta, policy)
            .map_err(|err| {
            failure(
                subject,
                EvaluationStage::LaplaceLogDeterminant,
                crate::classify_subject_error(&err),
                err.to_string(),
                &evaluation,
            )
        })?;
        let whitening = model
            .omega_lower()
            .map(<[Vec<f64>]>::to_vec)
            .and_then(PriorWhitening::single)
            .map_err(|err| {
                failure(
                    subject,
                    EvaluationStage::LaplaceLogDeterminant,
                    SubjectErrorKind::NonPositiveDefiniteHessian,
                    err.to_string(),
                    &evaluation,
                )
            })?;
        let mut whitened = whitening.curvature(&information);
        for (i, row) in whitened.iter_mut().enumerate() {
            row[i] += 1.0;
        }
        let lower = cholesky(&whitened).map_err(|err| {
            failure(
                subject,
                EvaluationStage::LaplaceLogDeterminant,
                SubjectErrorKind::NonPositiveDefiniteHessian,
                format!("the expected-information curvature I + L^T F L did not factor: {err}"),
                &evaluation,
            )
        })?;
        logdet_from_cholesky(&lower) - whitening.prior_log_determinant()
    };
    evaluation.laplace_nll = evaluation.conditional_nll + 0.5 * log_determinant
        - 0.5 * q as f64 * math::ln(2.0 * std::f64::consts::PI);
    evaluation.expected_curvature_log_determinant = Some(log_determinant);
    // The expected-information correction in place of the observed one (issue #225).
    evaluation.objective_decomposition = evaluation.objective_decomposition.as_ref().map(|d| {
        use crate::objective_decomposition::{SharedPart, SharedTermKind, TermLevel};
        let mut correction = SharedPart::laplace_correction(TermLevel::Subject, log_determinant, q);
        correction.term.term = SharedTermKind::ExpectedCurvatureCorrection;
        Box::new(d.with_term(
            Some(SharedTermKind::LaplaceCorrection),
            correction,
            evaluation.laplace_nll,
        ))
    });
    Ok(evaluation)
}
