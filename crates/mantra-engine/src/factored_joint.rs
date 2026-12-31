//! The factored joint pass (issue #434): a subject's joint conditional derivative of third or
//! fourth order, taken through the kernel's individual values and the residual parameters.
//!
//! The direct pass seeds the kernel's individual values in the joint
//! `[fixed_log; residual_log; eta]` coordinate and carries every amount, and every record's
//! likelihood, at the joint width: at fourth order a carrier over a few fixed effects and random
//! effects holds hundreds of entries. But a record's term reads the joint coordinate only through
//! `u = [v; s]`, the kernel's `m` individual values and the `r` residual parameters. Here the
//! kernel runs over `v` as coordinates of their own (a dense carrier of `m` coordinates), each
//! record's term is scored over `u` (dense, `m + r`), the terms are summed there, and the sum is
//! taken into the joint coordinate once per subject by Faà di Bruno's formula
//! (`HigherOrderDual::compose_through`) with the joint jets of `v` (seeded as the direct pass
//! seeds them) and of `s` (as `ConditionalJoint` seeds them). The value is the direct pass's
//! value; the derivatives are the same derivatives to rounding, not its bits, so the pass is a
//! declared realization (`JointPassRealization::Factored`), named in the result it runs in and never
//! a fallback, and a plan it does not cover is refused by name ([`refusal`]). `auto` (issue #476)
//! asks [`refusal`] before a fit starts and takes this pass where there is none.
//!
//! The kernel pass and the record terms are the kernels' and the likelihoods' own
//! (`simulate_subject_forward` of each, `record_nll_dual`), with no second implementation: what
//! differs is only the coordinate they are carried in.

use std::collections::BTreeMap;

use mantra_data::SubjectEvents;
use mantra_model::{
    CompiledComponent, DualNumber, ExecutableModelPlan, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, Grading, GradingPolicy, HigherOrderDual, HigherOrderFixed,
    JointJetSeeding, ResidualError,
};
use mantra_types::{MantraError, Result, SemanticId};

use crate::initial_state::InitialState;
use crate::{
    built_in_record_nll, dose_events, hidden_markov, mammillary, michaelis_menten,
    record_is_scored, record_nll_dual, state_likelihood, widen_structural, zero_order_elimination,
    ActiveCovariates, ConditionalJoint, Prediction,
};

/// Why `model` has no factored joint pass, if it has none: each is a path by which a record's
/// term reads the joint coordinate other than through the kernel's individual values and the
/// residual parameters, or a term that is not a sum over records. A `generic_ode` reads its
/// individual values through its factored dynamics (`mantra_model::factored_dynamics`), which
/// names what it does not cover, on the matrix exponential or under the `tsit45_jet` or
/// `rodas4_jet` higher-order method: every other integrator method solves the third- and
/// fourth-order system augmented by every derivative it carries under one error control, so a
/// pass over the individual values would take other steps and give another value, where the two
/// jet steppers test the state alone and
/// takes the direct pass's steps.
pub fn refusal(model: &ExecutableModelPlan, solver: GenericOdeSolverPolicy) -> Option<String> {
    match model.kernel {
        CompiledComponent::OneCompartmentLinear(_)
        | CompiledComponent::MammillaryLinear(_)
        | CompiledComponent::OneCompartmentMichaelisMenten(_)
        | CompiledComponent::OneCompartmentZeroOrderElimination(_) => {}
        CompiledComponent::GenericOde(_) => {
            if integrates(model, solver)
                && !matches!(
                    solver.higher_order,
                    GenericOdeSolverMethod::Rodas4Jet
                        | GenericOdeSolverMethod::Tsit45Jet
                        | GenericOdeSolverMethod::Vern7Jet
                )
            {
                return Some(
                    "the integrator's higher-order method solves a generic_ode's third- and \
                     fourth-order system augmented by every derivative it carries, under one \
                     error control, so a pass over the individual values would take other steps; \
                     `tsit45_jet`, `vern7_jet` and `rodas4_jet` (`--generic-ode-solver-higher-order`) \
                     test the state alone and are covered, as is the matrix exponential"
                        .into(),
                );
            }
            if let Err(reason) = model.factored_dynamics() {
                return Some(format!(
                    "the generic_ode has no factored dynamics: {reason}"
                ));
            }
        }
        CompiledComponent::TransitAbsorptionLinear(_) | CompiledComponent::MatrixExponential(_) => {
            return Some(
                "the kernel reads the plan's leaves, not a list of individual values".into(),
            );
        }
    }
    let reason = if crate::sde_kalman::applies(model) {
        "process noise makes a subject's records one law, whose term is not a sum over records"
    } else if crate::subject_unit::of(model).is_some() {
        "each subject is a group whose members are scored one by one"
    } else if model.occasion_block.is_some() || !model.group_chain.is_empty() {
        "a random effect above the subject level is outside the pass's joint coordinate"
    } else if !model.iov_lumped.is_empty() {
        "lumped occasion effects change the individual values within a subject"
    } else if !model.series_backed_covariates.is_empty()
        || !model.series_backed_categorical_covariates.is_empty()
        || !model.has_covariate_occurred_series.is_empty()
    {
        "a series-backed covariate changes the individual values within a subject"
    } else if model.declares_state_values() {
        "the initial amounts read the parameters"
    } else if dose_events::resolves_doses_at_execution(model) {
        "a dose reads the parameters"
    } else if !model.model_events.is_empty() {
        "a model event rule's times and doses read the parameters"
    } else if !ConditionalJoint::runs_on_the_model(model) {
        "the structural model reads a covariance cell or a residual parameter"
    } else if model
        .endpoints
        .iter()
        .any(|endpoint| hidden_markov::is_subject_scored(&endpoint.residual))
    {
        "an endpoint is behind a hidden chain, whose term is not a sum over records"
    } else if model
        .endpoints
        .iter()
        .any(|endpoint| !endpoint.state_reads.is_empty())
    {
        "a likelihood reads the state"
    } else {
        return None;
    };
    Some(reason.into())
}

/// The refusal of a plan as an error, naming the pass and the reason.
pub fn refused(reason: &str) -> MantraError {
    MantraError::Unsupported(format!(
        "the factored joint pass (`--joint-pass factored`, issue #434) does not cover this plan: \
         {reason}; the direct joint pass computes its derivatives"
    ))
}

/// The joint conditional derivative of `subject` at `eta` through `max_order` (3 or 4), the
/// individual values seeded under `policy` as the direct pass seeds them.
pub(crate) fn conditional_nll(
    joint: &ConditionalJoint<'_>,
    subject: &SubjectEvents,
    eta: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    solver: GenericOdeSolverPolicy,
) -> Result<HigherOrderDual> {
    let (factors, shape) = factors(joint, subject, eta, max_order, policy, solver)?;
    Ok(HigherOrderDual::compose_through(
        &factors.outer,
        &factors.inner,
        &shape,
    ))
}

/// The two factors [`conditional_nll`] composes: what a reader that contracts the joint
/// derivative with fixed weights can contract in `u` instead, never forming it (the adjoint
/// gradient under the factored pass, `mantra-information`'s `factored_adjoint`).
#[derive(Debug, Clone)]
pub struct JointFactors {
    /// The subject's records summed over `u = [v; s]`: a dense carrier of `u`'s coordinates
    /// through the pass's order, every slot retained.
    pub outer: HigherOrderDual,
    /// Each coordinate of `u` as a joint jet over `[fixed_log; residual_log; eta]` under the
    /// pass's grading, `v`'s in the kernel's `unpack` order, then `s`'s.
    pub inner: Vec<HigherOrderDual>,
}

/// [`JointFactors`] at `eta`, with the shape the composed derivative takes.
pub(crate) fn factors(
    joint: &ConditionalJoint<'_>,
    subject: &SubjectEvents,
    eta: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    solver: GenericOdeSolverPolicy,
) -> Result<(JointFactors, HigherOrderDual)> {
    let model = joint.model;
    if let Some(reason) = refusal(model, solver) {
        return Err(refused(&reason));
    }
    crate::initial_state::refuse_equilibrated_start(subject, "the factored joint pass")?;
    crate::steady_state::refuse(subject, "the factored joint pass")?;
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_count();
    let q = eta.len();
    let seeding = JointJetSeeding {
        policy,
        fixed_direction: None,
        max_order,
    };
    // The values in the joint coordinate, widened past the residual block as a record's
    // prediction is; the result takes the shape of the first one the policy grades.
    let values: Vec<HigherOrderDual> = joint_values(model, eta, &seeding)?
        .iter()
        .map(|value| widen_structural(value, p, r, q))
        .collect();
    let shape = values
        .iter()
        .find(|value| value.d3.grading() != Grading::dense())
        .unwrap_or(&values[0])
        .zeros_like();
    let residuals = joint.residual_duals(eta, max_order, &shape);
    let m = values.len();
    let u = m + r;
    // `u`'s own carriers: no coordinate theta-typed, so every slot is retained.
    let local = if max_order >= 4 {
        GradingPolicy::Hessian
    } else {
        GradingPolicy::Gradient
    };
    let outer = mantra_model::with_graded_literals(local, &[(m, 0), (u, 0)], || {
        let point: Vec<f64> = values
            .iter()
            .chain(&residuals)
            .map(|value| value.value)
            .collect();
        let integrator = integrates(model, solver).then_some(solver);
        let outer = match integrator {
            Some(solver) => {
                outer_term_dynamic(model, subject, &point, m, max_order, local, Some(solver))
            }
            None => outer_term(model, subject, &point, m, max_order, local),
        };
        // Issue #357: a prediction below `f64`'s range, read by a logarithm, is taken again over
        // the log-space carrier, or refused naming the issue where the rerun does not cover it.
        outer.or_else(|error| {
            crate::log_space::factored_rerun(
                model,
                subject,
                &point,
                m,
                max_order,
                local,
                solver,
                || kernel_predictions(model, subject, &point, m, max_order, local, integrator),
                error,
            )
        })
    })?;
    let inner: Vec<HigherOrderDual> = values.into_iter().chain(residuals).collect();
    Ok((JointFactors { outer, inner }, shape))
}

/// The subject's records summed over `u = [v; s]` at `point`, the kernel's `m` individual values
/// then the residual parameters, as a dense carrier of `u` coordinates under `local`'s gradings:
/// on fixed-width jets where the widths allow and no likelihood is `custom` (whose expression
/// walk takes the dynamic carrier), on the dynamic carrier otherwise. Each record's term is the
/// one [`record_nll_dual`] adds.
fn outer_term(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    point: &[f64],
    m: usize,
    max_order: u8,
    local: GradingPolicy,
) -> Result<HigherOrderDual> {
    let r = point.len() - m;
    let custom = model
        .endpoints
        .iter()
        .any(|endpoint| matches!(endpoint.residual, ResidualError::Custom(_)));
    macro_rules! fixed {
        ($m:literal, $p3:literal, $p4:literal, $u:literal, $q3:literal, $q4:literal) => {
            outer_term_fixed::<$m, $p3, $p4, $u, $q3, $q4>(model, subject, point, local)
        };
    }
    if !custom {
        match (m, r, max_order >= 4) {
            (1, 0, false) => return fixed!(1, 1, 0, 1, 1, 0),
            (2, 0, false) => return fixed!(2, 4, 0, 2, 4, 0),
            (3, 0, false) => return fixed!(3, 10, 0, 3, 10, 0),
            (4, 0, false) => return fixed!(4, 20, 0, 4, 20, 0),
            (5, 0, false) => return fixed!(5, 35, 0, 5, 35, 0),
            (6, 0, false) => return fixed!(6, 56, 0, 6, 56, 0),
            (7, 0, false) => return fixed!(7, 84, 0, 7, 84, 0),
            (8, 0, false) => return fixed!(8, 120, 0, 8, 120, 0),
            (1, 1, false) => return fixed!(1, 1, 0, 2, 4, 0),
            (1, 2, false) => return fixed!(1, 1, 0, 3, 10, 0),
            (1, 3, false) => return fixed!(1, 1, 0, 4, 20, 0),
            (1, 4, false) => return fixed!(1, 1, 0, 5, 35, 0),
            (2, 1, false) => return fixed!(2, 4, 0, 3, 10, 0),
            (2, 2, false) => return fixed!(2, 4, 0, 4, 20, 0),
            (2, 3, false) => return fixed!(2, 4, 0, 5, 35, 0),
            (2, 4, false) => return fixed!(2, 4, 0, 6, 56, 0),
            (3, 1, false) => return fixed!(3, 10, 0, 4, 20, 0),
            (3, 2, false) => return fixed!(3, 10, 0, 5, 35, 0),
            (3, 3, false) => return fixed!(3, 10, 0, 6, 56, 0),
            (3, 4, false) => return fixed!(3, 10, 0, 7, 84, 0),
            (4, 1, false) => return fixed!(4, 20, 0, 5, 35, 0),
            (4, 2, false) => return fixed!(4, 20, 0, 6, 56, 0),
            (4, 3, false) => return fixed!(4, 20, 0, 7, 84, 0),
            (4, 4, false) => return fixed!(4, 20, 0, 8, 120, 0),
            (5, 1, false) => return fixed!(5, 35, 0, 6, 56, 0),
            (5, 2, false) => return fixed!(5, 35, 0, 7, 84, 0),
            (5, 3, false) => return fixed!(5, 35, 0, 8, 120, 0),
            (6, 1, false) => return fixed!(6, 56, 0, 7, 84, 0),
            (6, 2, false) => return fixed!(6, 56, 0, 8, 120, 0),
            (7, 1, false) => return fixed!(7, 84, 0, 8, 120, 0),
            (1, 0, true) => return fixed!(1, 1, 1, 1, 1, 1),
            (2, 0, true) => return fixed!(2, 4, 5, 2, 4, 5),
            (3, 0, true) => return fixed!(3, 10, 15, 3, 10, 15),
            (4, 0, true) => return fixed!(4, 20, 35, 4, 20, 35),
            (5, 0, true) => return fixed!(5, 35, 70, 5, 35, 70),
            (6, 0, true) => return fixed!(6, 56, 126, 6, 56, 126),
            (7, 0, true) => return fixed!(7, 84, 210, 7, 84, 210),
            (8, 0, true) => return fixed!(8, 120, 330, 8, 120, 330),
            (1, 1, true) => return fixed!(1, 1, 1, 2, 4, 5),
            (1, 2, true) => return fixed!(1, 1, 1, 3, 10, 15),
            (1, 3, true) => return fixed!(1, 1, 1, 4, 20, 35),
            (1, 4, true) => return fixed!(1, 1, 1, 5, 35, 70),
            (2, 1, true) => return fixed!(2, 4, 5, 3, 10, 15),
            (2, 2, true) => return fixed!(2, 4, 5, 4, 20, 35),
            (2, 3, true) => return fixed!(2, 4, 5, 5, 35, 70),
            (2, 4, true) => return fixed!(2, 4, 5, 6, 56, 126),
            (3, 1, true) => return fixed!(3, 10, 15, 4, 20, 35),
            (3, 2, true) => return fixed!(3, 10, 15, 5, 35, 70),
            (3, 3, true) => return fixed!(3, 10, 15, 6, 56, 126),
            (3, 4, true) => return fixed!(3, 10, 15, 7, 84, 210),
            (4, 1, true) => return fixed!(4, 20, 35, 5, 35, 70),
            (4, 2, true) => return fixed!(4, 20, 35, 6, 56, 126),
            (4, 3, true) => return fixed!(4, 20, 35, 7, 84, 210),
            (4, 4, true) => return fixed!(4, 20, 35, 8, 120, 330),
            (5, 1, true) => return fixed!(5, 35, 70, 6, 56, 126),
            (5, 2, true) => return fixed!(5, 35, 70, 7, 84, 210),
            (5, 3, true) => return fixed!(5, 35, 70, 8, 120, 330),
            (6, 1, true) => return fixed!(6, 56, 126, 7, 84, 210),
            (6, 2, true) => return fixed!(6, 56, 126, 8, 120, 330),
            (7, 1, true) => return fixed!(7, 84, 210, 8, 120, 330),
            _ => {}
        }
    }
    outer_term_dynamic(model, subject, point, m, max_order, local, None)
}

/// Whether `model`'s kernel is a `generic_ode` the integrator solves under `solver`: its third-
/// and fourth-order solve takes the dynamic carrier alone ([`integrated_rows`]).
pub fn integrates(model: &ExecutableModelPlan, solver: GenericOdeSolverPolicy) -> bool {
    matches!(model.kernel, CompiledComponent::GenericOde(_))
        && !crate::generic_ode_exponential::selected(model, solver)
}

/// The integrator's third- or fourth-order solve of `model`'s factored dynamics from `seeds`,
/// the individual values as dense coordinates of their own, under the subject's binding.
fn integrated_rows(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    seeds: Vec<HigherOrderDual>,
    solver: GenericOdeSolverPolicy,
) -> Result<Vec<(Prediction, HigherOrderDual)>> {
    let dynamics = model.factored_dynamics().map_err(refused)?;
    let plan = dynamics.plan.bound_as(model);
    let mut fixed: BTreeMap<SemanticId, HigherOrderDual> =
        dynamics.leaves.iter().cloned().zip(seeds).collect();
    plan.extend_fixed_with_covariates(&mut fixed);
    crate::ode::simulate_subject_ode_forward_higher_order(
        &plan,
        subject,
        &fixed,
        &BTreeMap::new(),
        solver,
    )
}

/// [`outer_term`] on fixed-width jets: the kernel over `M` coordinates, the records over `U`.
fn outer_term_fixed<
    const M: usize,
    const P3: usize,
    const P4: usize,
    const U: usize,
    const Q3: usize,
    const Q4: usize,
>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    point: &[f64],
    local: GradingPolicy,
) -> Result<HigherOrderDual> {
    let seeds = (0..M)
        .map(|a| HigherOrderFixed::<M, P3, P4>::coordinate(point[a], a))
        .collect();
    let rows = kernel_pass(model, subject, seeds)?;
    let sigma: Vec<HigherOrderFixed<U, Q3, Q4>> = (M..U)
        .map(|a| HigherOrderFixed::coordinate(point[a], a))
        .collect();
    let mut total = HigherOrderFixed::<U, Q3, Q4>::zero_value(0.0);
    for (prediction, dual) in &rows {
        if state_likelihood::reads_state(prediction) {
            return Err(refused("a likelihood reads the state"));
        }
        let residual = &model.endpoints[prediction.endpoint].residual;
        if !record_is_scored(prediction, residual)? {
            continue;
        }
        let range = model.endpoints[prediction.endpoint].residual_range.clone();
        let pred = dual.widen::<U, Q3, Q4>();
        if let Some(term) = built_in_record_nll(prediction, residual, &pred, &sigma[range])? {
            total = total.add(&term);
        }
    }
    Ok(total.to_higher_order(local.tensor3_grading(0), local.tensor4_grading(0)))
}

/// [`outer_term`] on the dynamic carrier, the kernel on a fixed-width jet where its width allows
/// ([`kernel_rows`]).
fn outer_term_dynamic(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    point: &[f64],
    m: usize,
    max_order: u8,
    local: GradingPolicy,
    integrator: Option<GenericOdeSolverPolicy>,
) -> Result<HigherOrderDual> {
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
    let rows = match integrator {
        Some(solver) => {
            let seeds = (0..m).map(|a| coordinate(point[a], m, a)).collect();
            integrated_rows(model, subject, seeds, solver)?
        }
        None => kernel_rows(model, subject, &point[..m], max_order, local, &coordinate)?,
    };
    let sigma: Vec<HigherOrderDual> = (m..u).map(|a| coordinate(point[a], u, a)).collect();
    let slots: Vec<usize> = (0..m).collect();
    let mut total = HigherOrderDual::dimension_zeros_graded(
        u,
        max_order,
        local.tensor3_grading(0),
        local.tensor4_grading(0),
    );
    for (prediction, dual) in &rows {
        if state_likelihood::reads_state(prediction) {
            return Err(refused("a likelihood reads the state"));
        }
        let endpoint = &model.endpoints[prediction.endpoint];
        let pred = dual.embed(&slots, u, 0);
        if let Some(term) = record_nll_dual(
            prediction,
            &endpoint.residual,
            &pred,
            &sigma[endpoint.residual_range.clone()],
        )? {
            total = total.add_owned(&term);
        }
    }
    Ok(total)
}

/// The predictions of the kernel pass at `point`'s individual values, on the dynamic carrier:
/// what the log-space rerun's refusal names a record by where it does not cover the plan (issue
/// #357).
fn kernel_predictions(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    point: &[f64],
    m: usize,
    max_order: u8,
    local: GradingPolicy,
    integrator: Option<GenericOdeSolverPolicy>,
) -> Result<Vec<Prediction>> {
    let seeds: Vec<HigherOrderDual> = (0..m)
        .map(|a| {
            HigherOrderDual::seeded_coordinate_through_order(
                point[a],
                m,
                max_order,
                0,
                local,
                a,
                [1.0, 0.0, 0.0, 0.0],
                None,
            )
        })
        .collect();
    let rows = match integrator {
        Some(solver) => integrated_rows(model, subject, seeds, solver)?,
        None => kernel_pass(model, subject, seeds)?,
    };
    Ok(rows.into_iter().map(|(prediction, _)| prediction).collect())
}

/// The widest kernel the pass carries on a fixed-width jet ([`HigherOrderFixed`]); a kernel with
/// more individual values runs on the dynamic carrier.
const FIXED_WIDTH_LIMIT: usize = 8;

/// The kernel's pass over its `m` individual values as coordinates of their own, through
/// `max_order`, each row's prediction a dense carrier of `m` coordinates under `local`'s gradings:
/// on a fixed-width jet up to [`FIXED_WIDTH_LIMIT`] values, on the dynamic carrier past it.
fn kernel_rows(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    values: &[f64],
    max_order: u8,
    local: GradingPolicy,
    coordinate: &dyn Fn(f64, usize, usize) -> HigherOrderDual,
) -> Result<Vec<(Prediction, HigherOrderDual)>> {
    let m = values.len();
    macro_rules! fixed {
        ($m:literal, $p3:literal, $p4:literal) => {{
            let seeds = values
                .iter()
                .enumerate()
                .map(|(a, &value)| HigherOrderFixed::<$m, $p3, $p4>::coordinate(value, a))
                .collect();
            let (d3, d4) = (local.tensor3_grading(0), local.tensor4_grading(0));
            Ok(kernel_pass(model, subject, seeds)?
                .into_iter()
                .map(|(prediction, dual)| (prediction, dual.to_higher_order(d3, d4)))
                .collect())
        }};
    }
    match (m, max_order >= 4) {
        (1, false) => fixed!(1, 1, 0),
        (2, false) => fixed!(2, 4, 0),
        (3, false) => fixed!(3, 10, 0),
        (4, false) => fixed!(4, 20, 0),
        (5, false) => fixed!(5, 35, 0),
        (6, false) => fixed!(6, 56, 0),
        (7, false) => fixed!(7, 84, 0),
        (8, false) => fixed!(8, 120, 0),
        (1, true) => fixed!(1, 1, 1),
        (2, true) => fixed!(2, 4, 5),
        (3, true) => fixed!(3, 10, 15),
        (4, true) => fixed!(4, 20, 35),
        (5, true) => fixed!(5, 35, 70),
        (6, true) => fixed!(6, 56, 126),
        (7, true) => fixed!(7, 84, 210),
        (8, true) => fixed!(8, 120, 330),
        _ => {
            debug_assert!(m > FIXED_WIDTH_LIMIT || m == 0);
            let seeds = values
                .iter()
                .enumerate()
                .map(|(a, &value)| coordinate(value, m, a))
                .collect();
            kernel_pass(model, subject, seeds)
        }
    }
}

/// The kernel's individual values at `eta`, seeded in the joint `[fixed_log; eta]` coordinate,
/// in the order its `unpack` reads them.
fn joint_values(
    model: &ExecutableModelPlan,
    eta: &[f64],
    seeding: &JointJetSeeding<'_>,
) -> Result<Vec<HigherOrderDual>> {
    match &model.kernel {
        CompiledComponent::OneCompartmentLinear(_) => {
            let values = model.joint_higher_order_individual_values_seeded(eta, seeding)?;
            Ok([values.clearance, values.volume]
                .into_iter()
                .chain(values.absorption_rate)
                .collect())
        }
        CompiledComponent::MammillaryLinear(_) => {
            model.joint_higher_order_mammillary_values_seeded(eta, seeding)
        }
        CompiledComponent::OneCompartmentMichaelisMenten(_) => {
            model.joint_higher_order_michaelis_menten_values_seeded(eta, seeding)
        }
        CompiledComponent::OneCompartmentZeroOrderElimination(_) => {
            model.joint_higher_order_zero_order_elimination_values_seeded(eta, seeding)
        }
        // The individual parameters the dynamics read, by the definitions' walk over the leaves
        // the direct pass seeds the `generic_ode` with.
        CompiledComponent::GenericOde(_) => {
            let dynamics = model.factored_dynamics().map_err(refused)?;
            let (fixed, random) = model.seed_joint_higher_order_through_directed(
                eta,
                seeding.max_order,
                seeding.policy,
                seeding.fixed_direction,
            );
            model.individual_parameters_forward(&dynamics.values, &fixed, &random)
        }
        _ => unreachable!("`refusal` admits only kernels that read individual values"),
    }
}

/// The kernel's pass from `values` in its `unpack` order, with no initial amounts, no dose read
/// from the parameters and no breakpoint (what [`refusal`] admits). A `generic_ode` runs its
/// factored dynamics on the matrix exponential, under the subject's binding, from the leaves its
/// individual values are.
pub(crate) fn kernel_pass<T: DualNumber + 'static>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    mut values: Vec<T>,
) -> Result<Vec<(Prediction, T)>> {
    if let CompiledComponent::GenericOde(_) = &model.kernel {
        let dynamics = model.factored_dynamics().map_err(refused)?;
        let plan = dynamics.plan.bound_as(model);
        let mut fixed: BTreeMap<SemanticId, T> =
            dynamics.leaves.iter().cloned().zip(values).collect();
        plan.extend_fixed_with_covariates(&mut fixed);
        return crate::generic_ode_exponential::simulate_subject_forward(
            &plan,
            subject,
            &fixed,
            &BTreeMap::new(),
            None,
        );
    }
    let initial = InitialState::constant(Vec::new());
    let (breakpoints, categorical_breakpoints, active_covariates) =
        crate::initial_series_covariate_state(model, subject)?;
    let no_recompute = || {
        MantraError::Validation(
            "the factored joint pass reached a covariate breakpoint its plan does not have".into(),
        )
    };
    match &model.kernel {
        CompiledComponent::OneCompartmentLinear(_) => {
            let ka = (values.len() > 2).then(|| values.remove(2));
            let volume = values.remove(1);
            let clearance = values.remove(0);
            let recompute =
                |_: &ActiveCovariates| -> Result<(T, T, Option<T>)> { Err(no_recompute()) };
            crate::simulate_subject_forward(
                model,
                subject,
                clearance,
                volume,
                ka,
                &initial,
                None,
                breakpoints,
                categorical_breakpoints,
                active_covariates,
                &recompute,
                None,
            )
        }
        CompiledComponent::MammillaryLinear(kernel) => {
            let (central_cl, central_v, peripherals, depots, absorption_values) =
                mammillary::unpack(values, kernel);
            let recompute = |_: &ActiveCovariates| -> Result<_> { Err(no_recompute()) };
            mammillary::simulate_subject_forward(
                model,
                subject,
                central_cl,
                central_v,
                peripherals,
                depots,
                absorption_values,
                &initial,
                None,
                breakpoints,
                categorical_breakpoints,
                active_covariates,
                &recompute,
                None,
            )
        }
        CompiledComponent::OneCompartmentMichaelisMenten(_) => {
            let (vmax, km, volume) = michaelis_menten::unpack(values);
            michaelis_menten::simulate_subject_forward(
                model, subject, vmax, km, volume, &initial, None, None,
            )
        }
        CompiledComponent::OneCompartmentZeroOrderElimination(_) => {
            let (k0, volume) = zero_order_elimination::unpack(values);
            zero_order_elimination::simulate_subject_forward(
                model, subject, k0, volume, &initial, None, None,
            )
        }
        _ => unreachable!("`refusal` admits only kernels that read individual values"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::covariates::{bind_series_backed_covariates, bind_subject_covariates};
    use mantra_data::SegmentedPopulation;
    use mantra_model::load_model_package;
    use mantra_types::JointPassRealization;

    /// A package and its events, by their paths under the repository's root.
    fn fixture(model: &str, events: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
        let read = |name: &str| std::fs::read(format!("{root}{name}")).unwrap();
        let plan = load_model_package(&read(model))
            .unwrap()
            .package
            .compile()
            .unwrap();
        let document = mantra_data::load_event_document(&read(events))
            .unwrap()
            .document;
        let population = mantra_data::compile_event_document(&document).unwrap();
        let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
        (plan, population)
    }

    /// Every entry of a carrier: value, gradient, the lower triangle, the retained third- and
    /// fourth-order slots in packed order.
    fn entries(dual: &HigherOrderDual) -> [Vec<f64>; 5] {
        let n = dual.d1.len();
        let d2 = (0..n)
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .map(|(i, j)| dual.d2.get(i, j))
            .collect();
        [
            vec![dual.value],
            dual.d1.clone(),
            d2,
            dual.d3.as_packed_slice().to_vec(),
            dual.d4.as_packed_slice().to_vec(),
        ]
    }

    fn pass(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        order: u8,
        grading: GradingPolicy,
        literals: &[(usize, usize)],
        realization: JointPassRealization,
    ) -> Result<HigherOrderDual> {
        pass_under(
            model,
            subject,
            eta,
            order,
            grading,
            literals,
            realization,
            GenericOdeSolverPolicy::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn pass_under(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        order: u8,
        grading: GradingPolicy,
        literals: &[(usize, usize)],
        realization: JointPassRealization,
        solver: GenericOdeSolverPolicy,
    ) -> Result<HigherOrderDual> {
        mantra_model::with_graded_literals(grading, literals, || {
            crate::conditional_nll_joint_derivatives_realized(
                model,
                subject,
                eta,
                order,
                grading,
                solver,
                realization,
            )
        })
    }

    /// The factored pass is the direct pass's derivative, at third order under the gradient
    /// grading and at fourth under the Hessian one, with and without the closure's literal
    /// shapes: the same value to the bit, the same shape, and every entry of each order within
    /// `1e-11` of that order's largest entry plus `1e-10` of its own size. A Faà di Bruno term
    /// dropped or counted twice, a residual seeded in the wrong chart or a record scored in the
    /// wrong coordinate is off by the size of a whole term.
    #[test]
    fn the_factored_pass_is_the_direct_pass_derivative_on_every_admitted_kernel() {
        let cases = [
            (
                "fixtures/one_compartment_oral.model.json",
                "fixtures/one_compartment_oral.events.json",
            ),
            (
                "fixtures/one_compartment_oral_heavy_tail_t_dist.model.json",
                "fixtures/one_compartment_oral.events.json",
            ),
            (
                "fixtures/one_compartment_lag_proportional.model.json",
                "fixtures/one_compartment_lag_proportional.events.json",
            ),
            (
                "fixtures/mammillary_two_compartment.model.json",
                "fixtures/mammillary_two_compartment.events.json",
            ),
            (
                "fixtures/mammillary_four_compartment_extravascular.model.json",
                "fixtures/mammillary_four_compartment_extravascular.events.json",
            ),
            (
                "fixtures/mammillary_three_compartment.model.json",
                "fixtures/mammillary_three_compartment.events.json",
            ),
            (
                "fixtures/mammillary_dual_absorption.model.json",
                "fixtures/mammillary_dual_absorption.events.json",
            ),
            (
                "fixtures/one_compartment_michaelis_menten_multi_dose.model.json",
                "fixtures/one_compartment_michaelis_menten_multi_dose.events.json",
            ),
            (
                "fixtures/one_compartment_zero_order_elimination_multi_dose.model.json",
                "fixtures/one_compartment_zero_order_elimination_multi_dose.events.json",
            ),
        ];
        let (compared, refused_records) = agreement(&cases);
        // Both arms are exercised: the lag fixture's proportional error has a record at a zero
        // prediction, which every other subject pass compares.
        assert!(compared >= 40, "{compared} passes compared");
        assert!(refused_records > 0, "no refused record compared");
    }

    /// The same on `generic_ode` plans proved affine, through their factored dynamics on the
    /// matrix exponential.
    #[test]
    fn the_factored_pass_is_the_direct_pass_derivative_on_an_affine_generic_ode() {
        let cases = [
            (
                "fixtures/two_compartment_iv_bolus.model.json",
                "fixtures/two_compartment_iv_bolus.events.json",
            ),
            (
                "validation/ferx/cases/warfarin_ode_laplace/mantra/model.template.json",
                "validation/ferx/cases/warfarin_ode_laplace/mantra/events.json",
            ),
        ];
        let (compared, _) = agreement(&cases);
        assert!(compared >= 16, "{compared} passes compared");
    }

    /// The same on `generic_ode` plans the integrator solves, under the `rodas4_jet`
    /// higher-order method, which tests the state alone: both passes take the same steps, so the
    /// value is the same bits, where under `bdf` it moved by `1.3e-7` on the Michaelis-Menten
    /// fixture and `1.6e-4` on `mm_oral_ode`. Every entry within `1e-9` of its own size plus a
    /// tenth of its order's largest entry.
    #[test]
    fn the_factored_pass_is_the_direct_pass_derivative_on_an_integrated_generic_ode_under_rodas4_jet(
    ) {
        let cases = [
            (
                "fixtures/one_compartment_iv_bolus_michaelis_menten.model.json",
                "fixtures/one_compartment_iv_bolus_michaelis_menten.events.json",
            ),
            (
                "validation/ferx/cases/mm_oral_ode/mantra/model.template.json",
                "validation/ferx/cases/mm_oral_ode/mantra/events.json",
            ),
        ];
        let jet = GenericOdeSolverPolicy {
            higher_order: GenericOdeSolverMethod::Rodas4Jet,
            ..GenericOdeSolverPolicy::default()
        };
        // Measured at most `1.7e-10`: the stage solves carry the other order of a sum through
        // every step, where a closed form carries it through one expression.
        let (compared, _, worst) = agreement_under(&cases, jet, 1e-9);
        assert!(compared >= 16, "{compared} passes compared");
        assert!(
            worst > 0.0,
            "every entry kept its bits: the pass did not run factored"
        );
    }

    /// The same under `tsit45_jet` (issue #434), the explicit jet stepper whose steps read the
    /// state alone: a pass over the individual values takes the joint pass's steps.
    #[test]
    fn the_factored_pass_is_the_direct_pass_derivative_on_an_integrated_generic_ode_under_tsit45_jet(
    ) {
        let cases = [
            (
                "fixtures/one_compartment_iv_bolus_michaelis_menten.model.json",
                "fixtures/one_compartment_iv_bolus_michaelis_menten.events.json",
            ),
            (
                "validation/ferx/cases/mm_oral_ode/mantra/model.template.json",
                "validation/ferx/cases/mm_oral_ode/mantra/events.json",
            ),
        ];
        let jet = GenericOdeSolverPolicy {
            higher_order: GenericOdeSolverMethod::Tsit45Jet,
            ..GenericOdeSolverPolicy::default()
        };
        // Measured at most `3.1e-13` of the bound at `1e-11`: a stage is a linear combination of
        // right-hand sides, with no stage solve to carry a sum's other order through.
        let (compared, _, worst) = agreement_under(&cases, jet, 1e-11);
        assert!(compared >= 16, "{compared} passes compared");
        assert!(
            worst > 0.0,
            "every entry kept its bits: the pass did not run factored"
        );
    }

    /// Both passes on the first four subjects of each case, compared as the tests above state;
    /// the passes compared and the record refusals both passes gave.
    fn agreement(cases: &[(&str, &str)]) -> (usize, usize) {
        let (compared, refused_records, _) =
            agreement_under(cases, GenericOdeSolverPolicy::default(), 1e-10);
        (compared, refused_records)
    }

    /// [`agreement`] under `solver`, every entry within `tolerance` of its own size plus a tenth
    /// of its order's largest entry; with the largest such ratio met.
    fn agreement_under(
        cases: &[(&str, &str)],
        solver: GenericOdeSolverPolicy,
        tolerance: f64,
    ) -> (usize, usize, f64) {
        let (mut compared, mut refused_records, mut worst) = (0, 0, 0.0f64);
        for &(model_file, events_file) in cases {
            let (plan, population) = fixture(model_file, events_file);
            assert_eq!(
                refusal(&plan, solver),
                None,
                "{model_file} is an admitted plan"
            );
            let p = plan.fixed_parameter_ids.len();
            let r = plan.residual_parameter_count();
            let q = plan.eta_dimension();
            let eta: Vec<f64> = (0..q)
                .map(|k| 0.15 * if k % 2 == 0 { 1.0 } else { -1.0 } * (1.0 + 0.1 * k as f64))
                .collect();
            let shapes = [(p + q, p), (p + r + q, p + r)];
            for subject in population.subjects.iter().take(4) {
                let bound = bind_subject_covariates(&plan, subject).unwrap();
                let model = bound.as_ref().unwrap_or(&plan);
                for (order, grading) in [(3, GradingPolicy::Gradient), (4, GradingPolicy::Hessian)]
                {
                    for literals in [&[][..], &shapes[..]] {
                        let run = |realization| {
                            pass_under(
                                model,
                                subject,
                                &eta,
                                order,
                                grading,
                                literals,
                                realization,
                                solver,
                            )
                        };
                        let case =
                            format!("{model_file}, subject {:?}, order {order}", subject.subject);
                        // A record the likelihood refuses (a zero variance) is refused by both
                        // passes, in the same words.
                        let (direct, factored) = match (
                            run(JointPassRealization::Direct),
                            run(JointPassRealization::Factored),
                        ) {
                            (Ok(direct), Ok(factored)) => (direct, factored),
                            (Err(direct), Err(factored)) => {
                                assert_eq!(direct.to_string(), factored.to_string(), "{case}");
                                refused_records += 1;
                                continue;
                            }
                            (direct, factored) => {
                                panic!("{case}: {:?} against {:?}", direct.err(), factored.err())
                            }
                        };
                        compared += 1;
                        assert_eq!(direct.value.to_bits(), factored.value.to_bits(), "{case}");
                        assert_eq!(direct.d3.grading(), factored.d3.grading(), "{case}");
                        assert_eq!(direct.d4.grading(), factored.d4.grading(), "{case}");
                        for (rank, (a, b)) in
                            entries(&direct).iter().zip(&entries(&factored)).enumerate()
                        {
                            assert_eq!(a.len(), b.len(), "{case}: order {rank} slots");
                            let scale = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                            for (slot, (x, y)) in a.iter().zip(b).enumerate() {
                                assert!(
                                    (x - y).abs() <= tolerance * (0.1 * scale + x.abs()),
                                    "{case}: order {rank} slot {slot}: {x} against {y}"
                                );
                                let bound = 0.1 * scale + x.abs();
                                if bound > 0.0 {
                                    worst = worst.max((x - y).abs() / bound);
                                }
                            }
                        }
                    }
                }
            }
        }
        (compared, refused_records, worst)
    }

    /// A plan whose records read the joint coordinate other than through the kernel's
    /// individual values is refused by name, by the realized pass as by [`refusal`].
    #[test]
    fn a_plan_the_factored_pass_does_not_cover_is_refused_by_name() {
        let cases = [
            (
                "fixtures/two_compartment_matrix_exponential.model.json",
                "fixtures/two_compartment_matrix_exponential.events.json",
                "the kernel reads the plan's leaves",
            ),
            (
                "fixtures/neural_hybrid_ode.model.json",
                "fixtures/neural_hybrid_ode.events.json",
                "higher-order method solves",
            ),
            (
                "fixtures/one_compartment_oral_iov_lumped.model.json",
                "fixtures/one_compartment_oral_iov_lumped.events.json",
                "lumped occasion effects",
            ),
            (
                "fixtures/one_compartment_iv_initial_state.model.json",
                "fixtures/one_compartment_iv_initial_state.events.json",
                "the initial amounts read the parameters",
            ),
            (
                "fixtures/one_compartment_iv_bolus_michaelis_menten.model.json",
                "fixtures/one_compartment_iv_bolus_michaelis_menten.events.json",
                "higher-order method solves",
            ),
            (
                "fixtures/mammillary_complex_routes_iv.model.json",
                "fixtures/mammillary_complex_routes_iv.events.json",
                "a dose reads the parameters",
            ),
            (
                "fixtures/hidden_markov_fev1_emission_treatment.model.json",
                "fixtures/hidden_markov_fev1_emission_treatment.events.json",
                "an endpoint is behind a hidden chain",
            ),
        ];
        // Under `rodas4_jet` the integrator is covered, and a network's dynamics still are not.
        let jet = GenericOdeSolverPolicy {
            higher_order: GenericOdeSolverMethod::Rodas4Jet,
            ..GenericOdeSolverPolicy::default()
        };
        let neural = fixture(
            "fixtures/neural_hybrid_ode.model.json",
            "fixtures/neural_hybrid_ode.events.json",
        )
        .0;
        assert!(refusal(&neural, jet)
            .is_some_and(|r| r.contains("the generic_ode has no factored dynamics")));
        // An affine plan the policy sends to the integrator is refused as a nonlinear one is.
        let affine = fixture(
            "fixtures/two_compartment_iv_bolus.model.json",
            "fixtures/two_compartment_iv_bolus.events.json",
        )
        .0;
        let integrator = GenericOdeSolverPolicy {
            backend: mantra_model::GenericOdeBackendChoice::Integrator,
            ..GenericOdeSolverPolicy::default()
        };
        assert!(
            refusal(&affine, integrator).is_some_and(|r| r.contains("higher-order method solves"))
        );
        for method in [
            GenericOdeSolverMethod::Rodas4Jet,
            GenericOdeSolverMethod::Tsit45Jet,
        ] {
            assert_eq!(
                refusal(
                    &affine,
                    GenericOdeSolverPolicy {
                        higher_order: method,
                        ..integrator
                    }
                ),
                None,
                "{method:?}"
            );
        }
        // So is one whose dynamics read a parameter other than through an individual one.
        let mut package: serde_json::Value = serde_json::from_slice(
            &std::fs::read(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../fixtures/two_compartment_iv_bolus.model.json"
            ))
            .unwrap(),
        )
        .unwrap();
        package["scientific_model"]["components"][0]["derivatives"][0]["left"]["args"][0]
            ["numerator"] = serde_json::json!({"op": "fixed", "id": "Q"});
        let direct = load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let found = refusal(&direct, GenericOdeSolverPolicy::default()).unwrap();
        assert!(
            found.contains("the generic_ode has no factored dynamics")
                && found.contains("the dynamics read the parameter `Q` directly"),
            "{found}"
        );
        for (model_file, events_file, reason) in cases {
            let (plan, population) = fixture(model_file, events_file);
            let found = refusal(&plan, GenericOdeSolverPolicy::default())
                .unwrap_or_else(|| panic!("{model_file} is refused"));
            assert!(found.contains(reason), "{model_file}: {found}");
            let subject = &population.subjects[0];
            let bound = bind_subject_covariates(&plan, subject).unwrap();
            let model = bound.as_ref().unwrap_or(&plan);
            let eta = vec![0.0; model.eta_dimension()];
            let error = pass(
                model,
                subject,
                &eta,
                3,
                GradingPolicy::Gradient,
                &[],
                JointPassRealization::Factored,
            )
            .unwrap_err()
            .to_string();
            assert!(
                error.contains("factored joint pass") && error.contains(reason),
                "{model_file}: {error}"
            );
        }
    }
}
