//! Shared by the tests that hold a kernel's propagation step to the step it replaced (issue #17).

use crate::second_order_pass::SecondOrderSeeding;
use crate::{kernel_dispatch, simulate_subject, simulate_subject_with_sensitivities};
use mantra_data::SubjectEvents;
use mantra_model::{
    DualNumber, ExecutableModelPlan, ForwardValue, GenericOdeSolverPolicy, GradingPolicy,
    HigherOrderDual, SecondOrderDual,
};

/// Every entry of every prediction a closed-form kernel's passes return, over each carrier the
/// kernel loop runs on: the value pass, the first-order pass, the second-order pass in both
/// coordinates over the fixed-width and the dynamic carrier, and the higher-order pass at
/// each grading policy (with its gradings and order, which a sum can change).
pub(crate) fn pass_bits(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Vec<(String, Vec<u64>)> {
    use crate::carrier::CarrierChoice;
    let solver = GenericOdeSolverPolicy::default();
    let of = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let mut out = Vec::new();
    let values: Vec<f64> = simulate_subject(plan, subject, eta, solver)
        .unwrap()
        .iter()
        .map(|prediction| prediction.prediction)
        .collect();
    out.push(("value".to_string(), of(&values)));
    for sensitivity in simulate_subject_with_sensitivities(plan, subject, eta, solver).unwrap() {
        let entries: Vec<f64> = std::iter::once(sensitivity.prediction.prediction)
            .chain(sensitivity.fixed_log_derivatives)
            .chain(sensitivity.eta_derivatives)
            .collect();
        out.push(("first order".to_string(), of(&entries)));
    }
    for seeding in [SecondOrderSeeding::Eta, SecondOrderSeeding::Joint] {
        for carrier in [CarrierChoice::ByWidth, CarrierChoice::Dynamic] {
            for pass in kernel_dispatch(&plan.kernel)
                .second_order_pass(plan, subject, eta, seeding, solver, None, carrier)
                .unwrap()
            {
                let entries: Vec<f64> = std::iter::once(pass.prediction.prediction)
                    .chain(pass.gradient)
                    .chain(pass.hessian.into_iter().flatten())
                    .collect();
                out.push((
                    format!("second order, {seeding:?}, {carrier:?}"),
                    of(&entries),
                ));
            }
        }
    }
    let direction: Vec<f64> = (0..plan.fixed_parameter_ids.len())
        .map(|i| 0.3 - 0.2 * i as f64)
        .collect();
    for (max_order, policy, direction) in [
        (4, GradingPolicy::Dense, None),
        (4, GradingPolicy::Hessian, None),
        (3, GradingPolicy::Gradient, None),
        (4, GradingPolicy::HessianVector, Some(direction.as_slice())),
    ] {
        for sensitivity in kernel_dispatch(&plan.kernel)
            .simulate_subject_with_joint_derivatives_through_order_directed(
                plan, subject, eta, max_order, policy, direction, solver,
            )
            .unwrap()
        {
            let dual = sensitivity.dual;
            let entries: Vec<f64> = std::iter::once(dual.value)
                .chain(dual.d1.iter().copied())
                .chain(dual.d2.as_flat_slice().iter().copied())
                .chain(dual.d3.as_packed_slice().iter().copied())
                .chain(dual.d4.as_packed_slice().iter().copied())
                .collect();
            out.push((
                format!(
                    "order {max_order}, {policy:?}: {:?} {:?} order {}",
                    dual.d3.grading(),
                    dual.d4.grading(),
                    dual.max_order
                ),
                of(&entries),
            ));
        }
    }
    out
}

/// A carrier a step test can build from a value and first derivatives and read back entry by
/// entry, value first.
pub(crate) trait StepEntries: DualNumber {
    fn with_first_derivatives(value: f64, derivatives: &[f64]) -> Self;
    fn entry_bits(&self) -> Vec<u64>;
}

impl StepEntries for ForwardValue {
    fn with_first_derivatives(value: f64, derivatives: &[f64]) -> Self {
        ForwardValue {
            value,
            derivatives: derivatives.to_vec(),
        }
    }

    fn entry_bits(&self) -> Vec<u64> {
        std::iter::once(&self.value)
            .chain(&self.derivatives)
            .map(|entry| entry.to_bits())
            .collect()
    }
}

impl StepEntries for SecondOrderDual {
    fn with_first_derivatives(value: f64, derivatives: &[f64]) -> Self {
        let mut out = SecondOrderDual::constant(value, derivatives.len());
        out.gradient.copy_from_slice(derivatives);
        out
    }

    fn entry_bits(&self) -> Vec<u64> {
        std::iter::once(&self.value)
            .chain(&self.gradient)
            .chain(self.hessian.as_flat())
            .map(|entry| entry.to_bits())
            .collect()
    }
}

impl<const N: usize> StepEntries for mantra_model::SecondOrderFixed<N> {
    fn with_first_derivatives(value: f64, derivatives: &[f64]) -> Self {
        Self::from_dynamic(&SecondOrderDual::with_first_derivatives(value, derivatives))
    }

    fn entry_bits(&self) -> Vec<u64> {
        self.to_dynamic().entry_bits()
    }
}

impl StepEntries for HigherOrderDual {
    fn with_first_derivatives(value: f64, derivatives: &[f64]) -> Self {
        let mut out = HigherOrderDual::constant(value, derivatives.len());
        out.d1.copy_from_slice(derivatives);
        out
    }

    fn entry_bits(&self) -> Vec<u64> {
        std::iter::once(&self.value)
            .chain(&self.d1)
            .chain(self.d2.as_flat_slice())
            .chain(self.d3.as_packed_slice())
            .chain(self.d4.as_packed_slice())
            .map(|entry| entry.to_bits())
            .collect()
    }
}
