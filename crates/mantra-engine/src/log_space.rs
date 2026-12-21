//! Log-space predictions (issue #357, `docs/log-space-predictions.md`): the rerun of a subject
//! whose prediction underflowed to zero where its likelihood reads the prediction's logarithm.
//!
//! At extreme random effects a closed-form kernel's prediction (`A0 e^(-k t)` with `k t` past
//! about 745) is below `f64`'s range and comes out `0`, or a subnormal with lost digits. A
//! likelihood that reads its logarithm (a `poisson` or other custom likelihood's `log(prediction)`,
//! the built-in `log_normal`) then refuses the record, although the true prediction is positive and
//! the record's negative log-likelihood finite. Where a pass fails so, the subject is run again over
//! the log-space carrier `Scaled<SecondOrderDual>` (`mantra_model::scaled`), whose binary exponent
//! is unbounded: each prediction comes out as `2^exponent * unit` with its derivatives in that unit,
//! and each record is scored on it, `log` exact. It is a rerun of the same quantity in a wider
//! exponent range, never a substitute value: a prediction that is truly zero (before a dose reaches
//! the compartment) is zero on the log-space carrier too, and the record is refused as before.
//!
//! **Only where the pass failed.** A subject whose pass succeeds takes exactly the code it took
//! before, bit for bit; the rerun runs only where the pass returned an error and one of its records
//! read by a logarithm has a zero or subnormal prediction.
//!
//! **What takes it.** The value pass of the observation term ([`crate::observation_nll_at_eta`],
//! which the conditional sampler, the importance-sampling evaluation and importance-sampling EM's
//! E-step read) and the joint second-order pass ([`crate::observation_nll_joint_gradient_hessian`]
//! and [`crate::conditional_nll_joint_gradient_hessian`], which the M-step over draws, the Louis
//! information and the lane passes' per-subject fallback read), for a `one_compartment_linear` or
//! an analytical `mammillary_linear` kernel, on a plan with no residual-effect binding,
//! hidden-Markov endpoint or likelihood that reads the state; and, since #357's second slice, the
//! eta-only second-order pass ([`crate::observation_nll_gradient_hessian_internal`], the
//! conditional-mode search); and, since its third, the joint pass through third and fourth order
//! ([`crate::conditional_nll_joint_higher_order_derivatives`] and its third-order sibling: the
//! Laplace log-determinant's `theta`-sensitivity and the two-stage stage's spread term). Every
//! other kernel (transit absorption, Michaelis-Menten, zero-order elimination, the
//! matrix-exponential backends, `generic_ode`), every structured loop and the factored joint pass
//! refuse the record exactly as before.

use mantra_data::SubjectEvents;
use mantra_model::scaled::Scaled;
use mantra_model::{
    CompiledComponent, CompiledMammillaryBackend, DualNumber, ExecutableModelPlan,
    GenericOdeSolverPolicy, HigherOrderDual, ResidualError,
};
use mantra_types::{MantraError, Result};

use crate::carrier::CarrierChoice;
use crate::second_order_pass::SecondOrderSeeding;
use crate::{
    custom_likelihood, gaussian_censoring_limit, hidden_markov, kernel_dispatch,
    likelihood_derivatives, require_scorable_record, Prediction,
    PredictionJointHigherOrderSensitivity, PredictionJointSecondOrderSensitivity,
    PredictionRecordState,
};

/// Whether `residual` reads its prediction's logarithm: a custom likelihood (other than a
/// hidden-Markov one, scored at subject level) or the built-in log-normal kernel.
fn reads_the_logarithm(residual: &ResidualError) -> bool {
    match residual {
        ResidualError::Custom(_) => !hidden_markov::is_hidden_markov(residual),
        ResidualError::LogNormal { .. } => true,
        ResidualError::Additive { .. }
        | ResidualError::Proportional { .. }
        | ResidualError::Combined { .. }
        | ResidualError::Power { .. }
        | ResidualError::CombinedSd { .. } => false,
    }
}

/// The records of `predictions` that are scored, read by a logarithm, and whose prediction is
/// zero or subnormal.
fn underflowed<'a>(
    model: &'a ExecutableModelPlan,
    predictions: impl IntoIterator<Item = &'a Prediction>,
) -> impl Iterator<Item = &'a Prediction> {
    predictions.into_iter().filter(move |p| {
        !matches!(
            p.record_state,
            PredictionRecordState::Excluded | PredictionRecordState::Missing
        ) && p.prediction.abs() < f64::MIN_POSITIVE
            && reads_the_logarithm(model.endpoint_residual(p.endpoint))
    })
}

/// Whether one of `predictions` is a scored record read by a logarithm whose prediction is zero
/// or subnormal: where a pass that failed is taken again (issue #357).
pub(crate) fn has_underflowed<'a>(
    model: &'a ExecutableModelPlan,
    predictions: impl IntoIterator<Item = &'a Prediction>,
) -> bool {
    underflowed(model, predictions).next().is_some()
}

/// Whether the log-space rerun covers `model`: the kernel, and nothing the observation term's
/// rerun does not score.
fn covers(model: &ExecutableModelPlan) -> bool {
    let kernel = match &model.kernel {
        CompiledComponent::OneCompartmentLinear(_) => true,
        CompiledComponent::MammillaryLinear(kernel) => {
            kernel.backend == CompiledMammillaryBackend::AnalyticalSpectral
        }
        CompiledComponent::GenericOde(_)
        | CompiledComponent::OneCompartmentMichaelisMenten(_)
        | CompiledComponent::OneCompartmentZeroOrderElimination(_)
        | CompiledComponent::TransitAbsorptionLinear(_)
        | CompiledComponent::MatrixExponential(_) => false,
    };
    kernel
        && model.residual_effect_bindings.is_empty()
        && model.iov_lumped.is_empty()
        && model.held_zero_omega_indices().is_empty()
        && (0..model.endpoint_count()).all(|endpoint| {
            !hidden_markov::is_hidden_markov(model.endpoint_residual(endpoint))
                && model.endpoints[endpoint].state_reads.is_empty()
        })
}

/// The subject's joint second-order pass over the log-space carrier: each prediction with its
/// binary units, its gradient and Hessian in them.
fn joint_rows(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    seeding: SecondOrderSeeding<'_>,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<PredictionJointSecondOrderSensitivity>> {
    Ok(kernel_dispatch(&model.kernel)
        .second_order_pass(
            model,
            subject,
            eta,
            seeding,
            generic_ode_solver,
            None,
            CarrierChoice::Scaled,
        )?
        .into_iter()
        .map(PredictionJointSecondOrderSensitivity::from)
        .collect())
}

/// `x * 2^e` for a binary exponent that may leave `f64`'s range.
fn times_power_of_two(x: f64, e: i64) -> f64 {
    let mut out = x;
    let mut e = e.clamp(-2200, 2200);
    while e != 0 && out != 0.0 && out.is_finite() {
        let step = e.clamp(-1000, 1000);
        out *= f64::from_bits(((step + 1023) as u64) << 52);
        e -= step;
    }
    out
}

/// One record's negative log-likelihood at a prediction of `2^exponent * unit`, or `None` for a
/// record that is not scored.
fn record_nll_in_binary_units(
    prediction: &Prediction,
    residual: &ResidualError,
    units: (i64, f64),
) -> Result<Option<f64>> {
    Ok(record_nll_joint_derivatives_in_binary_units(prediction, residual, units)?.map(|t| t.0))
}

/// `(nll, gradient, hessian, 1.0)` over `[prediction / 2^exponent, sigma_1, ..]` for a record
/// whose prediction is `2^exponent * unit`, or `None` for a record that is not scored: the
/// log-space sibling of `crate::record_nll_joint_derivatives`. The sensitivities the rerun reports
/// are already in those units, so the scale a composing site divides them by is one. A kernel that
/// does not read the logarithm is scored at the prediction as `f64` holds it and its derivatives
/// carried into the units (`d1 * 2^e`, `d2 * 2^2e`), which is exact up to their own rounding.
#[allow(clippy::type_complexity, clippy::needless_range_loop)]
pub(crate) fn record_nll_joint_derivatives_in_binary_units(
    prediction: &Prediction,
    residual: &ResidualError,
    units: (i64, f64),
) -> Result<Option<(f64, Vec<f64>, Vec<Vec<f64>>, f64)>> {
    if matches!(
        prediction.record_state,
        PredictionRecordState::Excluded | PredictionRecordState::Missing
    ) {
        return Ok(None);
    }
    require_scorable_record(prediction, residual)?;
    let (nll, gradient, hessian) = match residual {
        ResidualError::Custom(custom) => {
            custom_likelihood::evaluate_custom_nll_joint_derivatives_in_binary_units(
                prediction, custom, units,
            )?
        }
        ResidualError::LogNormal { sigma_log } => {
            let lloq = if prediction.observation.is_some() {
                None
            } else {
                gaussian_censoring_limit(prediction)?
            };
            if prediction.observation.is_none() && lloq.is_none() {
                return Ok(None);
            }
            likelihood_derivatives::log_normal_joint_derivatives_in_binary_units(
                prediction.observation,
                lloq,
                *sigma_log,
                units,
            )?
        }
        ResidualError::Additive { .. }
        | ResidualError::Proportional { .. }
        | ResidualError::Combined { .. }
        | ResidualError::Power { .. }
        | ResidualError::CombinedSd { .. } => {
            let Some((nll, mut gradient, mut hessian, scale)) =
                crate::record_nll_joint_derivatives(prediction, residual)?
            else {
                return Ok(None);
            };
            debug_assert_eq!(scale, 1.0, "a normal-family kernel is held in units of one");
            let e = units.0;
            gradient[0] = times_power_of_two(gradient[0], e);
            hessian[0][0] = times_power_of_two(hessian[0][0], 2 * e);
            for j in 1..gradient.len() {
                hessian[0][j] = times_power_of_two(hessian[0][j], e);
                hessian[j][0] = times_power_of_two(hessian[j][0], e);
            }
            (nll, gradient, hessian)
        }
    };
    Ok(Some((nll, gradient, hessian, 1.0)))
}

/// The value pass's rerun: the observation term of `subject` at `eta` scored at its log-space
/// predictions, where `predictions` (the plain pass) failed with `error`. `error` itself where the
/// rerun does not apply.
pub(crate) fn observation_nll_rerun(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    predictions: &[Prediction],
    generic_ode_solver: GenericOdeSolverPolicy,
    error: MantraError,
) -> Result<f64> {
    if underflowed(model, predictions).next().is_none() || !covers(model) {
        return Err(error);
    }
    // The subject's declared covariates bound as the value pass binds them.
    let bound = crate::covariates::bind_subject_covariates(model, subject)?;
    let model = bound.as_ref().unwrap_or(model);
    let rows = joint_rows(
        model,
        subject,
        eta,
        SecondOrderSeeding::Eta,
        generic_ode_solver,
    )?;
    let plain: Vec<Prediction> = rows.iter().map(|row| row.prediction.clone()).collect();
    crate::zero_variance::require_positive_variances(&plain, |p| {
        Ok(model.endpoint_residual(p.endpoint).clone())
    })?;
    let mut nll = 0.0;
    for row in &rows {
        let units = row
            .binary_units
            .expect("the log-space pass reports every prediction's binary units");
        let residual = model.endpoint_residual(row.prediction.endpoint);
        if let Some(term) = record_nll_in_binary_units(&row.prediction, residual, units)? {
            nll += term;
        }
    }
    Ok(nll)
}

/// The eta-only second-order pass's rerun (the conditional-mode search, issue #357's second
/// slice): the observation term of `subject` at `eta` with its eta gradient and Hessian, scored at
/// the log-space predictions, where the plain pass failed with `error`. Each record's derivatives
/// in its prediction (`d1`, `d2`, in the prediction's binary units) are composed with the row's eta
/// sensitivities in the same units, `d1 g` and `d2 g g^T + d1 H`, as the plain pass composes them.
/// `error` itself where the rerun does not apply. Covered plans carry no residual-effect binding
/// and no likelihood that reads the state, the only records the plain pass composes otherwise.
#[allow(clippy::needless_range_loop)]
pub(crate) fn mode_rerun(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
    error: MantraError,
) -> Result<crate::SubjectModeCarrier> {
    if !covers(model) {
        return Err(error);
    }
    let Ok(predictions) =
        crate::simulate_subject_predictions(model, subject, eta, generic_ode_solver)
    else {
        return Err(error);
    };
    if underflowed(model, &predictions).next().is_none() {
        return Err(error);
    }
    let bound = crate::covariates::bind_subject_covariates(model, subject)?;
    let model = bound.as_ref().unwrap_or(model);
    let rows = joint_rows(
        model,
        subject,
        eta,
        SecondOrderSeeding::Eta,
        generic_ode_solver,
    )?;
    let plain: Vec<Prediction> = rows.iter().map(|row| row.prediction.clone()).collect();
    crate::zero_variance::require_positive_variances(&plain, |p| {
        Ok(model.endpoint_residual(p.endpoint).clone())
    })?;
    crate::telemetry::record_conditional_nll_call(crate::telemetry::ConditionalOrder::Hessian);
    let q = eta.len();
    let mut nll = 0.0;
    let mut gradient = vec![0.0; q];
    let mut hessian = vec![vec![0.0; q]; q];
    let mut endpoints = crate::objective_decomposition::EndpointTerms::new(model.endpoints.len());
    for row in &rows {
        let units = row
            .binary_units
            .expect("the log-space pass reports every prediction's binary units");
        let endpoint = row.prediction.endpoint;
        let residual = model.endpoint_residual(endpoint);
        let Some((term, d, dd, _)) =
            record_nll_joint_derivatives_in_binary_units(&row.prediction, residual, units)?
        else {
            continue;
        };
        nll += term;
        endpoints.record(endpoint, term);
        for i in 0..q {
            gradient[i] += d[0] * row.gradient[i];
            for j in 0..q {
                hessian[i][j] +=
                    dd[0][0] * (row.gradient[i] * row.gradient[j]) + d[0] * row.hessian[i][j];
            }
        }
    }
    Ok(crate::SubjectModeCarrier {
        conditional_nll: nll,
        gradient,
        hessian,
        predictions: plain,
        endpoints,
    })
}

/// The joint second-order pass's rerun: `subject`'s sensitivities over the log-space carrier, for
/// `compose` to score where `sensitivities` (the plain pass) failed with `error`. `error` itself
/// where the rerun does not apply.
#[allow(clippy::too_many_arguments)]
pub(crate) fn joint_rerun<R>(
    model: &ExecutableModelPlan,
    structural: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    sensitivities: &[PredictionJointSecondOrderSensitivity],
    generic_ode_solver: GenericOdeSolverPolicy,
    error: MantraError,
    compose: impl FnOnce(&[PredictionJointSecondOrderSensitivity]) -> Result<R>,
) -> Result<R> {
    if underflowed(model, sensitivities.iter().map(|s| &s.prediction))
        .next()
        .is_none()
        || !covers(model)
    {
        return Err(error);
    }
    let rows = joint_rows(
        structural,
        subject,
        eta,
        SecondOrderSeeding::Joint,
        generic_ode_solver,
    )?;
    compose(&rows)
}

/// The joint pass through third or fourth order (issue #357's third slice): the data term's
/// derivative of `subject` at `eta` (as [`crate::ConditionalJoint::compose`] gives it), its kernel
/// pass run over `Scaled<HigherOrderDual>` and each record scored at its prediction's binary units
/// by the same record functions over that carrier, where the plain pass failed with `error`. The
/// record's `log(prediction)` is then exact, and its derivatives reach fourth order through it:
/// a custom likelihood's expression, `log_normal`'s observed and censored terms, and a
/// normal-family kernel scored at a prediction whose terms are correctly rounded sums. Each
/// record's term is a normal number and is added to the plain total. `error` itself where the
/// rerun does not apply. Covered plans carry no residual-effect binding, hidden-Markov endpoint or
/// likelihood that reads the state, the records [`crate::ConditionalJoint::compose`] composes
/// otherwise.
#[allow(clippy::too_many_arguments)]
pub(crate) fn higher_order_rerun(
    model: &ExecutableModelPlan,
    joint: &crate::ConditionalJoint<'_>,
    subject: &SubjectEvents,
    eta: &[f64],
    max_order: u8,
    policy: mantra_model::GradingPolicy,
    generic_ode_solver: GenericOdeSolverPolicy,
    error: MantraError,
) -> Result<HigherOrderDual> {
    if !covers(model) {
        return Err(error);
    }
    let Ok(predictions) =
        crate::simulate_subject_predictions(model, subject, eta, generic_ode_solver)
    else {
        return Err(error);
    };
    if underflowed(model, &predictions).next().is_none() {
        return Err(error);
    }
    let structural = joint.structural_model();
    let lift = |value: HigherOrderDual| Scaled::from_plain(value);
    let rows: Vec<(Prediction, Scaled<HigherOrderDual>)> = match &structural.kernel {
        CompiledComponent::OneCompartmentLinear(_) => crate::one_compartment_joint_through_order(
            structural, subject, eta, max_order, policy, None, lift,
        )?,
        CompiledComponent::MammillaryLinear(_) => crate::mammillary_joint_through_order(
            structural, subject, eta, max_order, policy, None, lift,
        )?
        .into_iter()
        .map(|(prediction, dual)| {
            let dual = if max_order == 3 {
                Scaled::new(
                    dual.exponent(),
                    dual.unit().clone().truncate_to_third_order(),
                )
            } else {
                dual
            };
            (prediction, dual)
        })
        .collect(),
        CompiledComponent::GenericOde(_)
        | CompiledComponent::OneCompartmentMichaelisMenten(_)
        | CompiledComponent::OneCompartmentZeroOrderElimination(_)
        | CompiledComponent::TransitAbsorptionLinear(_)
        | CompiledComponent::MatrixExponential(_) => return Err(error),
    };
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_count();
    let q = eta.len();
    let n = p + r + q;
    // The units, regraded as the plain pass regrades its rows (a change of storage, linear in
    // the entries, so the same in any unit).
    let units: Vec<PredictionJointHigherOrderSensitivity> = rows
        .iter()
        .map(|(prediction, dual)| PredictionJointHigherOrderSensitivity {
            prediction: prediction.clone(),
            dual: dual.unit().clone(),
        })
        .collect();
    let regraded = crate::rows_under_the_pass_grading(&units);
    let units = regraded.as_deref().unwrap_or(&units);
    let mut total = crate::ConditionalJoint::zero_total(
        n,
        p + r,
        max_order,
        units.first().map(|row| &row.dual),
    );
    let sigma_duals: Vec<Scaled<HigherOrderDual>> = joint
        .residual_duals(eta, max_order, &total)
        .into_iter()
        .map(Scaled::from_plain)
        .collect();
    for (row, (_, scaled)) in units.iter().zip(&rows) {
        let endpoint = &model.endpoints[row.prediction.endpoint];
        let pred = Scaled::new(
            scaled.exponent(),
            crate::widen_structural_folded(&row.dual, p, r, q, joint.shadow_residuals()),
        );
        let Some(local) = crate::record_nll_dual(
            &row.prediction,
            &endpoint.residual,
            &pred,
            &sigma_duals[endpoint.residual_range.clone()],
        )?
        else {
            continue;
        };
        total = total.add_owned(&local.to_plain());
    }
    Ok(total)
}
