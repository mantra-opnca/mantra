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
//! **What takes it.** Every pass that scores a record read by a logarithm, on the
//! `one_compartment_linear`, analytical `mammillary_linear`, `one_compartment_michaelis_menten`,
//! `one_compartment_zero_order_elimination` and `transit_absorption_linear` kernels, on a plan with
//! no residual-effect binding, lumped occasion effect, random effect held at zero, hidden-Markov
//! endpoint or likelihood that reads the state:
//!
//! - the value pass ([`crate::observation_nll_at_eta`]) and the joint second-order pass
//!   ([`crate::observation_nll_joint_gradient_hessian`]) (slice 1); the eta-only second-order pass
//!   of the conditional-mode search (slice 2); the joint pass through third and fourth order
//!   (slice 3);
//! - the first-order pass ([`crate::observation_nll_joint_gradient`], [`first_order_rerun`]): the
//!   joint second-order rerun's value and gradient, the same derivative in the same coordinate;
//! - the factored joint pass (issue #434, [`factored_rerun`]);
//! - the lane passes: a lane whose scoring fails so is the per-subject function's, which reruns
//!   it, and every other lane is its own bits;
//! - the structured loops ([`structured_rerun`]): the occasion pass (mode search and joint term),
//!   the group and group-chain passes (value and joint term) and the group-occasion pass, each
//!   run again over the log-space carrier at the full derivative scope.
//!
//! On the log-space carrier the Michaelis-Menten step reads an amount's own sign
//! (`DualNumber::value_for_sign`), not its value rounded to `f64`, and transit absorption keeps
//! every dose (`DualNumber::holds_an_unbounded_exponent`): what a dose has left against `f64`'s
//! range is not small against an amount below it.
//!
//! **The matrix exponential** (issue #454: a `matrix_exponential` component, a
//! `mammillary_linear` past three peripherals, an affine `generic_ode`) runs its own scaling and
//! squaring over the carrier, exact entry by entry where the system has no negative transfer rate,
//! inflow or amount, and refused by the step where it has one.
//!
//! **What stays refused, naming this issue.** An integrated `generic_ode`'s amount below
//! the solver's absolute tolerance is the solver's noise, not a number with a logarithm. The
//! occasion pass through third and fourth order seeds its latent jets on the plain carrier only.
//! Each refuses such a record in the variant it failed with, its message naming the issue, the
//! record and what the rerun does not cover ([`applies`], [`refused_on_a_pass_not_built`]).

use std::collections::BTreeMap;

use mantra_data::SubjectEvents;
use mantra_model::scaled::Scaled;
use mantra_model::{
    CompiledComponent, DualNumber, ExecutableModelPlan, GenericOdeSolverPolicy, HigherOrderDual,
    ResidualError, SemanticId,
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
        ResidualError::Custom(_) => !hidden_markov::is_subject_scored(residual),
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

/// Why the log-space rerun does not take `model`, or `None` where it does: a kernel whose pass
/// has no form in binary units, or something on the plan the rerun's scoring does not compose.
///
/// An integrated `generic_ode` is the one kernel it does not take: an amount below the solver's
/// absolute tolerance is the solver's noise, not a number with a logarithm. The matrix exponential
/// (a `matrix_exponential` component, a `mammillary_linear` past three peripherals, an affine
/// `generic_ode`) is taken (issue #454): over the log-space carrier its scaling and squaring adds
/// only terms of one sign where the generator, the inflow and the amounts have none below zero,
/// so each entry keeps its own digits at any size, and a system that has one is refused by the
/// step (`matrix_exponential::require_one_sign`).
fn not_covered(
    model: &ExecutableModelPlan,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Option<&'static str> {
    let kernel = match &model.kernel {
        CompiledComponent::OneCompartmentLinear(_)
        | CompiledComponent::OneCompartmentMichaelisMenten(_)
        | CompiledComponent::OneCompartmentZeroOrderElimination(_)
        | CompiledComponent::TransitAbsorptionLinear(_)
        | CompiledComponent::MammillaryLinear(_)
        | CompiledComponent::MatrixExponential(_) => None,
        CompiledComponent::GenericOde(_) => {
            (!crate::generic_ode_exponential::selected(model, generic_ode_solver)).then_some(
                "an integrated generic_ode component (an amount below the integrator's absolute \
                 tolerance is the solver's noise, not a number with a logarithm; an absolute \
                 tolerance far below the prediction resolves it, `--generic-ode-atol 1e-300` with \
                 `vern7_jet` at every order, or `rodas4_jet` for a stiff model)",
            )
        }
    };
    if kernel.is_some() {
        return kernel;
    }
    if !model.model_events.is_empty() {
        // Its generated instants would be resolved over the log-space carrier too, which nothing
        // holds to a reference (issue #332).
        Some("a plan with model event rules")
    } else if !model.residual_effect_bindings.is_empty() {
        Some("a plan with a residual-effect binding")
    } else if !model.iov_lumped.is_empty() {
        Some("a plan with lumped occasion effects")
    } else if !model.held_zero_omega_indices().is_empty() {
        Some("a plan with a random effect held at zero")
    } else if (0..model.endpoint_count())
        .any(|endpoint| hidden_markov::is_subject_scored(model.endpoint_residual(endpoint)))
    {
        Some("a plan with an endpoint scored with its subject (a hidden chain or a geometric_distance)")
    } else if model
        .endpoints
        .iter()
        .any(|endpoint| !endpoint.state_reads.is_empty())
    {
        Some("a plan whose likelihood reads the state")
    } else {
        None
    }
}

/// Whether the log-space rerun covers `model`: the kernel, and nothing the observation term's
/// rerun does not score.
fn covers(model: &ExecutableModelPlan, generic_ode_solver: GenericOdeSolverPolicy) -> bool {
    not_covered(model, generic_ode_solver).is_none()
}

/// Whether a pass that failed with `error` is taken again over the log-space carrier: `Ok` where
/// one of `predictions` (the pass's, or the value pass's) is a scored record read by a logarithm
/// whose prediction is zero or subnormal and the rerun covers `model`. Otherwise `error`, and,
/// where such a record is there and the rerun does not cover the plan, `error` naming this issue,
/// the record and what the rerun does not cover, in its own variant (so that a caller counting a
/// numerical failure still counts it).
pub(crate) fn applies<'a>(
    model: &'a ExecutableModelPlan,
    predictions: impl IntoIterator<Item = &'a Prediction>,
    generic_ode_solver: GenericOdeSolverPolicy,
    error: MantraError,
) -> std::result::Result<(), MantraError> {
    let Some(record) = underflowed(model, predictions).next() else {
        return Err(error);
    };
    match not_covered(model, generic_ode_solver) {
        None => Ok(()),
        Some(reason) => Err(refused_by_name(record, reason, error)),
    }
}

/// `error`, naming issue #357, `record` and `reason`, in its own variant.
pub(crate) fn refused_by_name(
    record: &Prediction,
    reason: &str,
    error: MantraError,
) -> MantraError {
    let note = |message: String| {
        format!(
            "{message} (subject {}'s prediction at source row {} is {:e}, zero or below f64's \
             normal range, where its likelihood reads the prediction's logarithm; issue #357's \
             log-space rerun, which takes such a record again with its binary exponent \
             unbounded, does not cover {reason})",
            record.subject.0, record.source_row, record.prediction
        )
    };
    match error {
        MantraError::Numerical(message) => MantraError::Numerical(note(message)),
        MantraError::Validation(message) => MantraError::Validation(note(message)),
        MantraError::Unsupported(message) => MantraError::Unsupported(note(message)),
        other => other,
    }
}

/// The value pass's predictions of `subject` at `eta`, for a pass that failed with a numerical
/// `error` to be asked whether the rerun takes it ([`applies`]); `error` itself for any other
/// failure, or where the value pass fails too. The value pass is run only where the rerun covers
/// the plan or the refusal would name it: a numerical failure.
fn value_predictions(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
    error: MantraError,
) -> std::result::Result<(Vec<Prediction>, MantraError), MantraError> {
    if !covers(model, generic_ode_solver) && !matches!(error, MantraError::Numerical(_)) {
        return Err(error);
    }
    match crate::simulate_subject_predictions(model, subject, eta, generic_ode_solver) {
        Ok(predictions) => Ok((predictions, error)),
        Err(_) => Err(error),
    }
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
    applies(model, predictions, generic_ode_solver, error)?;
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
        Ok(std::borrow::Cow::Borrowed(
            model.endpoint_residual(p.endpoint),
        ))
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
    let (predictions, error) = value_predictions(model, subject, eta, generic_ode_solver, error)?;
    applies(model, &predictions, generic_ode_solver, error)?;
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
        Ok(std::borrow::Cow::Borrowed(
            model.endpoint_residual(p.endpoint),
        ))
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
    applies(
        model,
        sensitivities.iter().map(|s| &s.prediction),
        generic_ode_solver,
        error,
    )?;
    let rows = joint_rows(
        structural,
        subject,
        eta,
        SecondOrderSeeding::Joint,
        generic_ode_solver,
    )?;
    compose(&rows)
}

/// The leaf seeds of a joint pass through `max_order`, as a kernel that reads the leaves takes
/// them, on the log-space carrier.
#[allow(clippy::type_complexity)]
fn lifted_seeds(
    model: &ExecutableModelPlan,
    eta: &[f64],
    max_order: u8,
    policy: mantra_model::GradingPolicy,
) -> (
    BTreeMap<SemanticId, Scaled<HigherOrderDual>>,
    BTreeMap<SemanticId, Scaled<HigherOrderDual>>,
) {
    let lift = |map: BTreeMap<SemanticId, HigherOrderDual>| {
        map.into_iter()
            .map(|(id, value)| (id, Scaled::from_plain(value)))
            .collect()
    };
    let (fixed, random) =
        crate::ode::seed_joint_higher_order_through_directed(model, eta, max_order, policy, None);
    (lift(fixed), lift(random))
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
    let (predictions, error) = value_predictions(model, subject, eta, generic_ode_solver, error)?;
    applies(model, &predictions, generic_ode_solver, error)?;
    let structural = joint.structural_model();
    let lift = |value: HigherOrderDual| Scaled::from_plain(value);
    // A third-order pass's rows truncated, as each kernel's plain pass truncates them, but for
    // the one-compartment pass, which truncates its seeds.
    let truncated = |rows: Vec<(Prediction, Scaled<HigherOrderDual>)>| {
        rows.into_iter()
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
            .collect::<Vec<_>>()
    };
    let rows: Vec<(Prediction, Scaled<HigherOrderDual>)> = match &structural.kernel {
        CompiledComponent::OneCompartmentLinear(_) => crate::one_compartment_joint_through_order(
            structural, subject, eta, max_order, policy, None, lift,
        )?,
        CompiledComponent::MammillaryLinear(_) => truncated(crate::mammillary_joint_through_order(
            structural, subject, eta, max_order, policy, None, lift,
        )?),
        CompiledComponent::OneCompartmentMichaelisMenten(_) => {
            truncated(crate::michaelis_menten_joint_through_order(
                structural, subject, eta, max_order, policy, None, lift,
            )?)
        }
        CompiledComponent::OneCompartmentZeroOrderElimination(_) => {
            truncated(crate::zero_order_elimination_joint_through_order(
                structural, subject, eta, max_order, policy, None, lift,
            )?)
        }
        CompiledComponent::TransitAbsorptionLinear(_) => {
            truncated(crate::transit_absorption_joint_through_order(
                structural, subject, eta, max_order, policy, None, lift,
            )?)
        }
        CompiledComponent::MatrixExponential(_) => {
            let (fixed, random) = lifted_seeds(structural, eta, max_order, policy);
            truncated(crate::matrix_exponential::simulate_subject_forward(
                structural,
                subject,
                &fixed,
                &random,
                crate::dose_events::styles::seeded(structural, &fixed, &random).as_ref(),
                None,
            )?)
        }
        // `applies` took only one the matrix exponential solves.
        CompiledComponent::GenericOde(_) => {
            let (fixed, random) = lifted_seeds(structural, eta, max_order, policy);
            truncated(crate::generic_ode_exponential::simulate_subject_forward(
                structural, subject, &fixed, &random, None,
            )?)
        }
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

/// The first-order pass's rerun ([`crate::observation_nll_joint_gradient`], the posterior
/// sampler's and the quadrature objective's gradient): the observation term of `subject` at
/// `eta` and its gradient over `[fixed_log; residual_log; eta]`, where the plain pass, whose rows
/// hold `predictions`, failed with `error`. It is the joint second-order rerun's value and
/// gradient ([`joint_rerun`], scored by [`crate::SecondOrderJoint`] in each prediction's binary
/// units): the first-order pass is that pass's first-order sibling, the same derivative in the
/// same coordinate, and its Hessian is left unread. `error` itself where the rerun does not
/// apply.
pub(crate) fn first_order_rerun<'a>(
    model: &'a ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    predictions: impl IntoIterator<Item = &'a Prediction>,
    generic_ode_solver: GenericOdeSolverPolicy,
    error: MantraError,
) -> Result<(f64, Vec<f64>)> {
    applies(model, predictions, generic_ode_solver, error)?;
    let joint = crate::SecondOrderJoint::new(model)?;
    let rows = joint_rows(
        joint.structural_model(),
        subject,
        eta,
        SecondOrderSeeding::Joint,
        generic_ode_solver,
    )?;
    let (nll, gradient, _) = joint.compose_observation_term(eta, &rows)?;
    Ok((nll, gradient))
}

/// The factored joint pass's rerun (issue #434's declared realization,
/// [`crate::factored_joint`]): the subject's records summed over `u = [v; s]` at `point` (the
/// kernel's `m` individual values, then the residual parameters), as a dense carrier of `u`
/// through `max_order`, its kernel pass run over `Scaled<HigherOrderDual>` and each record scored
/// over that carrier by [`crate::record_nll_dual`], where the plain pass failed with `error`.
/// Each record's term is a normal number and is added to the plain total, which the factored
/// pass composes into the joint coordinate as it composes its own. The carriers are the dynamic
/// ones the plain pass takes past its fixed widths, so the derivatives are the plain pass's to
/// rounding. `error` itself where the rerun does not apply; where the plan is not covered,
/// `plain_predictions` (the plain kernel pass again) names the record in the refusal.
#[allow(clippy::too_many_arguments)]
pub(crate) fn factored_rerun(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    point: &[f64],
    m: usize,
    max_order: u8,
    local: mantra_model::GradingPolicy,
    generic_ode_solver: GenericOdeSolverPolicy,
    plain_predictions: impl FnOnce() -> Result<Vec<Prediction>>,
    error: MantraError,
) -> Result<HigherOrderDual> {
    if !matches!(error, MantraError::Numerical(_)) {
        return Err(error);
    }
    if !covers(model, generic_ode_solver) {
        // The refusal names the record from the plain pass, which the rerun does not run.
        let Ok(predictions) = plain_predictions() else {
            return Err(error);
        };
        applies(model, &predictions, generic_ode_solver, error)?;
        unreachable!("`applies` refuses a plan the rerun does not cover");
    }
    let u = point.len();
    let coordinate = |value: f64, dimension: usize, index: usize| {
        HigherOrderDual::seeded_coordinate_through_order(
            value,
            dimension,
            max_order,
            0,
            local,
            index,
            [1.0, 0.0, 0.0, 0.0],
            None,
        )
    };
    let seeds: Vec<Scaled<HigherOrderDual>> = (0..m)
        .map(|a| Scaled::from_plain(coordinate(point[a], m, a)))
        .collect();
    let Ok(rows) = crate::factored_joint::kernel_pass(model, subject, seeds) else {
        return Err(error);
    };
    applies(
        model,
        rows.iter().map(|(prediction, _)| prediction),
        generic_ode_solver,
        error,
    )?;
    let sigma: Vec<Scaled<HigherOrderDual>> = (m..u)
        .map(|a| Scaled::from_plain(coordinate(point[a], u, a)))
        .collect();
    let slots: Vec<usize> = (0..m).collect();
    let mut total = HigherOrderDual::dimension_zeros_graded(
        u,
        max_order,
        local.tensor3_grading(0),
        local.tensor4_grading(0),
    );
    for (prediction, dual) in &rows {
        let endpoint = &model.endpoints[prediction.endpoint];
        let pred = Scaled::new(dual.exponent(), dual.unit().embed(&slots, u, 0));
        if let Some(term) = crate::record_nll_dual(
            prediction,
            &endpoint.residual,
            &pred,
            &sigma[endpoint.residual_range.clone()],
        )? {
            total = total.add_owned(&term.to_plain());
        }
    }
    Ok(total)
}

/// The rerun of a structured loop (the occasion, group, group-chain and group-occasion passes):
/// where a pass failed with `error`, `rerun` (the same pass over the log-space carrier, scored in
/// each prediction's binary units) if one of the value pass's `predictions` is a record read by a
/// logarithm below `f64`'s range and the rerun covers the plan; otherwise `error`, naming this
/// issue where such a record is there. The value pass is run only to decide this, after the
/// plain pass failed.
pub(crate) fn structured_rerun<T>(
    model: &ExecutableModelPlan,
    generic_ode_solver: GenericOdeSolverPolicy,
    predictions: impl FnOnce() -> Result<Vec<Prediction>>,
    error: MantraError,
    rerun: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if !covers(model, generic_ode_solver) && !matches!(error, MantraError::Numerical(_)) {
        return Err(error);
    }
    let Ok(predictions) = predictions() else {
        return Err(error);
    };
    applies(model, &predictions, generic_ode_solver, error)?;
    rerun()
}

/// `error` from a pass the rerun is not built for, naming this issue, the record and `pass`
/// where one of the value pass's `predictions` is a record read by a logarithm below `f64`'s
/// range; `error` itself otherwise. The value pass is run only after the pass failed.
pub(crate) fn refused_on_a_pass_not_built(
    model: &ExecutableModelPlan,
    generic_ode_solver: GenericOdeSolverPolicy,
    predictions: impl FnOnce() -> Result<Vec<Prediction>>,
    pass: &str,
    error: MantraError,
) -> MantraError {
    let Ok(predictions) = predictions() else {
        return error;
    };
    let reason = not_covered(model, generic_ode_solver).unwrap_or(pass);
    let record = underflowed(model, &predictions).next().cloned();
    match record {
        Some(record) => refused_by_name(&record, reason, error),
        None => error,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_event_document, load_event_document};
    use mantra_types::math::{exp, ln};
    use serde_json::json;

    /// The occasion mode search's pass (latent coordinates only, no prior) at a record near
    /// `1e-400`: `CL_i = CL exp(eta + kappa)`, doses at 0 and 12 h opening occasions 0 and 1, one
    /// Poisson count at 20 h. Below the range the term is `-y L + ln y!` with
    /// `L = ln(D / V) + ln(1 + exp(-12 k_0)) - 8 k_1`, `k_o = CL exp(eta + kappa_o) / V`.
    #[test]
    fn the_occasion_mode_pass_scores_a_prediction_below_the_range() {
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "issue-357-occasion-mode",
                "parameters": [
                    {"id": "CL", "value": 2.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 10.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA"], "covariance": [[0.04]]},
                    {"id": "IOV", "effects": ["KAPPA"], "covariance": [[0.04]], "level": {"occasion": {
                        "trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                        "before_first_boundary": "own_occasion"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "random_effect", "id": "ETA"}, {"op": "random_effect", "id": "KAPPA"}]}}]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                    "clearance": "CL_i", "volume": "V_i"}],
                "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                    "likelihood": {"kind": "poisson"}}]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        });
        let plan = mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let document = json!({
            "schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "records": [
                {"subject": "s", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose", "administration": "iv", "amount": 50.0},
                {"subject": "s", "time": 12.0, "order": 0, "source_row": 1, "kind": "dose", "administration": "iv", "amount": 50.0},
                {"subject": "s", "time": 20.0, "order": 0, "source_row": 2, "kind": "observation", "value": 2.0}
            ]
        });
        let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
        let subject = compile_event_document(&events.document)
            .unwrap()
            .subjects
            .remove(0);
        let rule = plan
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap();
        let schedule = crate::occasions::build_subject_schedule(rule, &subject).unwrap();
        let k1 = 921.0 / 8.0;
        let latent = [0.1, -0.3, ln(k1 * 10.0 / 2.0) - 0.1];
        let solver = GenericOdeSolverPolicy::default();
        let carrier =
            crate::occasion_execution::occasion_aware_observation_gradient_hessian_and_period(
                &plan, &subject, &schedule, None, &latent, solver,
            )
            .unwrap();
        assert_eq!(carrier.predictions[0].prediction, 0.0);
        let term = |l: &[f64]| {
            let k0 = 2.0 * exp(l[0] + l[1]) / 10.0;
            let k1 = 2.0 * exp(l[0] + l[2]) / 10.0;
            let log_rate = ln(5.0) + ln(1.0 + exp(-12.0 * k0)) - 8.0 * k1;
            exp(log_rate) - 2.0 * log_rate + ln(2.0)
        };
        let close = |got: f64, want: f64, tolerance: f64, what: &str| {
            assert!(
                (got - want).abs() <= tolerance * want.abs().max(1.0),
                "{what}: got {got}, closed form {want}"
            );
        };
        close(carrier.conditional_nll, term(&latent), 1e-9, "value");
        let (h1, h2) = (1e-5, 1e-3);
        for a in 0..3 {
            let shifted = |by: f64| {
                let mut l = latent;
                l[a] += by;
                term(&l)
            };
            let d1 = (shifted(h1) - shifted(-h1)) / (2.0 * h1);
            close(carrier.gradient[a], d1, 1e-7, "gradient");
            let d2 = (shifted(h2) - 2.0 * term(&latent) + shifted(-h2)) / (h2 * h2);
            close(carrier.hessian[a][a], d2, 1e-5, "hessian");
        }
        // The joint term's latent block is the same derivative.
        let (_, gradient, hessian) =
            crate::occasion_execution::occasion_aware_joint_observation_term_and_period(
                &plan, &subject, &schedule, None, &latent, solver,
            )
            .unwrap();
        let start = gradient.len() - 3;
        for a in 0..3 {
            close(
                gradient[start + a],
                carrier.gradient[a],
                1e-12,
                "joint gradient",
            );
            for b in 0..3 {
                close(
                    hessian[start + a][start + b],
                    carrier.hessian[a][b],
                    1e-11,
                    "joint hessian",
                );
            }
        }
    }
}
