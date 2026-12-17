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
//! declared realization (`JointPassRealization::Factored`), never a default nor a fallback, and
//! a plan it does not cover is refused by name ([`refusal`]).
//!
//! The kernel pass and the record terms are the kernels' and the likelihoods' own
//! (`simulate_subject_forward` of each, `record_nll_dual`), with no second implementation: what
//! differs is only the coordinate they are carried in.

use mantra_data::SubjectEvents;
use mantra_model::{
    CompiledComponent, DualNumber, ExecutableModelPlan, Grading, GradingPolicy, HigherOrderDual,
    JointJetSeeding,
};
use mantra_types::{MantraError, Result};

use crate::initial_state::InitialState;
use crate::{
    dose_events, hidden_markov, mammillary, michaelis_menten, record_nll_dual, state_likelihood,
    widen_structural, zero_order_elimination, ActiveCovariates, ConditionalJoint, Prediction,
};

/// Why `model` has no factored joint pass, if it has none: each is a path by which a record's
/// term reads the joint coordinate other than through the kernel's individual values and the
/// residual parameters, or a term that is not a sum over records.
pub fn refusal(model: &ExecutableModelPlan) -> Option<&'static str> {
    match model.kernel {
        CompiledComponent::OneCompartmentLinear(_)
        | CompiledComponent::MammillaryLinear(_)
        | CompiledComponent::OneCompartmentMichaelisMenten(_)
        | CompiledComponent::OneCompartmentZeroOrderElimination(_) => {}
        CompiledComponent::GenericOde(_)
        | CompiledComponent::TransitAbsorptionLinear(_)
        | CompiledComponent::MatrixExponential(_) => {
            return Some("the kernel reads the plan's leaves, not a list of individual values");
        }
    }
    if !model.iov_lumped.is_empty() {
        return Some("lumped occasion effects change the individual values within a subject");
    }
    if !model.series_backed_covariates.is_empty()
        || !model.series_backed_categorical_covariates.is_empty()
        || !model.has_covariate_occurred_series.is_empty()
    {
        return Some("a series-backed covariate changes the individual values within a subject");
    }
    if !model.initial_state.is_empty() {
        return Some("the initial amounts read the parameters");
    }
    if dose_events::resolves_doses_at_execution(model) {
        return Some("a dose reads the parameters");
    }
    if !ConditionalJoint::runs_on_the_model(model) {
        return Some("the structural model reads a covariance cell or a residual parameter");
    }
    if model
        .endpoints
        .iter()
        .any(|endpoint| hidden_markov::is_hidden_markov(&endpoint.residual))
    {
        return Some("an endpoint is behind a hidden chain, whose term is not a sum over records");
    }
    None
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
) -> Result<HigherOrderDual> {
    let model = joint.model;
    if let Some(reason) = refusal(model) {
        return Err(refused(reason));
    }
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
        let seeds = values
            .iter()
            .enumerate()
            .map(|(a, value)| coordinate(value.value, m, a))
            .collect();
        let rows = kernel_pass(model, subject, seeds)?;
        let sigma: Vec<HigherOrderDual> = residuals
            .iter()
            .enumerate()
            .map(|(a, residual)| coordinate(residual.value, u, m + a))
            .collect();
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
    })?;
    let inner: Vec<HigherOrderDual> = values.into_iter().chain(residuals).collect();
    Ok(HigherOrderDual::compose_through(&outer, &inner, &shape))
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
        _ => unreachable!("`refusal` admits only kernels that read individual values"),
    }
}

/// The kernel's pass from `values` in its `unpack` order, with no initial amounts, no dose read
/// from the parameters and no breakpoint (what [`refusal`] admits).
fn kernel_pass(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    mut values: Vec<HigherOrderDual>,
) -> Result<Vec<(Prediction, HigherOrderDual)>> {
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
            let recompute = |_: &ActiveCovariates| -> Result<(
                HigherOrderDual,
                HigherOrderDual,
                Option<HigherOrderDual>,
            )> { Err(no_recompute()) };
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
    use mantra_model::{load_model_package, GenericOdeSolverPolicy};
    use mantra_types::JointPassRealization;

    fn fixture(model: &str, events: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/");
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
        mantra_model::with_graded_literals(grading, literals, || {
            crate::conditional_nll_joint_derivatives_realized(
                model,
                subject,
                eta,
                order,
                grading,
                GenericOdeSolverPolicy::default(),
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
                "one_compartment_oral.model.json",
                "one_compartment_oral.events.json",
            ),
            (
                "one_compartment_oral_heavy_tail_t_dist.model.json",
                "one_compartment_oral.events.json",
            ),
            (
                "one_compartment_lag_proportional.model.json",
                "one_compartment_lag_proportional.events.json",
            ),
            (
                "mammillary_two_compartment.model.json",
                "mammillary_two_compartment.events.json",
            ),
            (
                "mammillary_four_compartment_extravascular.model.json",
                "mammillary_four_compartment_extravascular.events.json",
            ),
            (
                "mammillary_three_compartment.model.json",
                "mammillary_three_compartment.events.json",
            ),
            (
                "mammillary_dual_absorption.model.json",
                "mammillary_dual_absorption.events.json",
            ),
            (
                "one_compartment_michaelis_menten_multi_dose.model.json",
                "one_compartment_michaelis_menten_multi_dose.events.json",
            ),
            (
                "one_compartment_zero_order_elimination_multi_dose.model.json",
                "one_compartment_zero_order_elimination_multi_dose.events.json",
            ),
        ];
        let (mut compared, mut refused_records) = (0, 0);
        for (model_file, events_file) in cases {
            let (plan, population) = fixture(model_file, events_file);
            assert_eq!(refusal(&plan), None, "{model_file} is an admitted plan");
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
                            pass(model, subject, &eta, order, grading, literals, realization)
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
                                    (x - y).abs() <= 1e-11 * scale + 1e-10 * x.abs(),
                                    "{case}: order {rank} slot {slot}: {x} against {y}"
                                );
                            }
                        }
                    }
                }
            }
        }
        // Both arms are exercised: the lag fixture's proportional error has a record at a zero
        // prediction, which every other subject pass compares.
        assert!(compared >= 40, "{compared} passes compared");
        assert!(refused_records > 0, "no refused record compared");
    }

    /// A plan whose records read the joint coordinate other than through the kernel's
    /// individual values is refused by name, by the realized pass as by [`refusal`].
    #[test]
    fn a_plan_the_factored_pass_does_not_cover_is_refused_by_name() {
        let cases = [
            (
                "two_compartment_matrix_exponential.model.json",
                "two_compartment_matrix_exponential.events.json",
                "the kernel reads the plan's leaves",
            ),
            (
                "generic_ode_multi_route.model.json",
                "generic_ode_multi_route.events.json",
                "the kernel reads the plan's leaves",
            ),
            (
                "one_compartment_oral_iov_lumped.model.json",
                "one_compartment_oral_iov_lumped.events.json",
                "lumped occasion effects",
            ),
            (
                "one_compartment_iv_initial_state.model.json",
                "one_compartment_iv_initial_state.events.json",
                "the initial amounts read the parameters",
            ),
        ];
        for (model_file, events_file, reason) in cases {
            let (plan, population) = fixture(model_file, events_file);
            let found = refusal(&plan).unwrap_or_else(|| panic!("{model_file} is refused"));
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
