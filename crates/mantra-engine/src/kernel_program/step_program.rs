//! The one-compartment step as a scalar program (issue #425).
//!
//! `kernel_steps::one_compartment::advance` is written once over the carrier. Run over a carrier
//! of recorded numbers (`mantra_model::lanes::recorded`) it writes down the `f64` operations it
//! performs, in its order, as a [`ScalarProgram`] a back end can interpret or compile. This
//! module is where a back end gets that program and the step it must reproduce: it adds no
//! arithmetic of its own.
//!
//! A step's numbers are laid out flat, carrier after carrier, each carrier's entries as
//! [`FlatCarrier`] gives them:
//!
//! the rates (`v`, `k` and, with a depot, `ka` and `ka - k`), then the interval, one number, then
//! the amounts (central, depot, infusion rate). A step returns the central and depot amounts.
//!
//! What changes slowest comes first. The rates are inputs, formed once by
//! [`OneCompartmentStep::rates`] as the engine forms them once per parameter set, so a program
//! holds the step and not the division behind `k`; and the first
//! [`OneCompartmentStep::interval_inputs`] numbers, the rates and the interval, are all that the
//! step's decay factors read, which is what lets a staged program (`staging`) form them once per
//! interval as the engine's own step does.
//!
//! A recording follows the arm its inputs take (an interval of exactly zero, an infusion
//! running, rates within the series band) and guards it, so a program is one arm of the step.
//! This is runtime machinery: nothing here is part of a model package, a hash or a result.

use mantra_model::lanes::recorded::{
    record, record_all_arms, Recorded, RecordingRefusal, ScalarProgram,
};
use mantra_model::lanes::{JetAlgebra, LaneScalar};
use mantra_model::{FirstOrderFixed, FlatCarrier, SecondOrderFixed};

use crate::kernel_steps::one_compartment::{
    advance, Amounts, OneCompartmentLanes, OneCompartmentRates,
};
use crate::kernel_steps::{Elapsed, LaneKernel};

/// The derivative order and width of a step: the carrier it runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StepOrder {
    /// Value and gradient over this many coordinates (`FirstOrderFixed`); zero is the value
    /// alone.
    First(usize),
    /// Value, gradient and Hessian over this many coordinates (`SecondOrderFixed`).
    Second(usize),
}

/// Runs `$body` with `$carrier` bound to the fixed carrier of `$order` over `$scalar`, as
/// `Some`, or gives `None` where no carrier of that width is instantiated.
macro_rules! with_carrier {
    ($order:expr, $scalar:ty, $carrier:ident => $body:expr) => {
        with_carrier!(@arms $order, $scalar, $carrier, $body;
            [0 1 2 3 4 5 6 7 8 9 10 11 12] [1 2 3 4 5 6 7 8 9])
    };
    (@arms $order:expr, $scalar:ty, $carrier:ident, $body:expr;
        [$($first:literal)*] [$($second:literal)*]) => {
        match $order {
            $(StepOrder::First($first) => {
                type $carrier = FirstOrderFixed<$first, $scalar>;
                Some($body)
            })*
            $(StepOrder::Second($second) => {
                type $carrier = SecondOrderFixed<$second, $scalar>;
                Some($body)
            })*
            _ => None,
        }
    };
}

// The lists above end at the widest instantiated widths.
const _: () = assert!(crate::carrier::FIRST_ORDER_FIXED_MAX == 12);

/// One-compartment steps of one order, with or without a depot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OneCompartmentStep {
    order: StepOrder,
    depot: bool,
    entries: usize,
}

impl OneCompartmentStep {
    /// The steps of `order`, or `None` where the engine has no fixed carrier of that width.
    pub fn new(order: StepOrder, depot: bool) -> Option<Self> {
        let entries = with_carrier!(order, f64, Carrier => <Carrier as FlatCarrier<f64>>::ENTRIES)?;
        Some(Self {
            order,
            depot,
            entries,
        })
    }

    /// How many numbers one carrier holds.
    pub fn entries(&self) -> usize {
        self.entries
    }

    /// How many numbers the rates hold.
    pub fn rate_inputs(&self) -> usize {
        rate_carriers(self.depot) * self.entries
    }

    /// How many leading numbers hold the rates and the interval.
    pub fn interval_inputs(&self) -> usize {
        self.rate_inputs() + 1
    }

    /// How many numbers a step reads: the rates, the interval and the three amounts.
    pub fn inputs(&self) -> usize {
        self.interval_inputs() + 3 * self.entries
    }

    /// How many numbers a step returns: the central and depot amounts.
    pub fn outputs(&self) -> usize {
        2 * self.entries
    }

    /// The rates' carriers (`v`, `k` and, with a depot, `ka` and `ka - k`) from the entries of
    /// `cl`, `v` and, with a depot, `ka`: `OneCompartmentRates::new`, flat.
    pub fn rates(&self, parameters: &[f64]) -> Vec<f64> {
        assert_eq!(
            parameters.len(),
            (if self.depot { 3 } else { 2 }) * self.entries,
            "the entries of cl, v and ka"
        );
        with_carrier!(self.order, f64, Carrier => rates::<f64, Carrier>(parameters, self.depot))
            .expect("the order was checked when the steps were made")
    }

    /// The engine's step at `at`, flat in and flat out: what a program of the step returns, bit
    /// for bit.
    pub fn step(&self, at: &[f64]) -> Vec<f64> {
        assert_eq!(at.len(), self.inputs(), "the step's inputs");
        with_carrier!(self.order, f64, Carrier => step::<f64, Carrier>(at, self.depot))
            .expect("the order was checked when the steps were made")
    }

    /// The order and width of the steps.
    pub fn order(&self) -> StepOrder {
        self.order
    }

    /// Steps the amounts of `start` (a step's inputs; its interval is not read) through
    /// `intervals` one after another under the same rates, as a pass does: the carriers stay
    /// typed between steps and the rates are formed once. Returns the amounts it ends with.
    pub fn steps(&self, start: &[f64], intervals: &[f64]) -> Vec<f64> {
        assert_eq!(start.len(), self.inputs(), "the step's inputs");
        with_carrier!(self.order, f64, Carrier => steps::<Carrier>(start, intervals, self.depot))
            .expect("the order was checked when the steps were made")
    }

    /// Records the step at `at`: the program of the arm those inputs take, and the amounts the
    /// step returns there.
    pub fn record(&self, at: &[f64]) -> Result<(ScalarProgram, Vec<f64>), RecordingRefusal> {
        assert_eq!(at.len(), self.inputs(), "the step's inputs");
        let depot = self.depot;
        with_carrier!(self.order, Recorded, Carrier => {
            record(at, |numbers| step::<Recorded, Carrier>(numbers, depot))
        })
        .expect("the order was checked when the steps were made")
    }

    /// Records the step over every arm (`record_all_arms`): one program with no guard, the
    /// step's bits whichever arm its inputs take.
    pub fn record_all_arms(
        &self,
        at: &[f64],
    ) -> Result<(ScalarProgram, Vec<f64>), RecordingRefusal> {
        assert_eq!(at.len(), self.inputs(), "the step's inputs");
        let depot = self.depot;
        with_carrier!(self.order, Recorded, Carrier => {
            record_all_arms(at, |numbers| step::<Recorded, Carrier>(numbers, depot))
        })
        .expect("the order was checked when the steps were made")
    }

    /// Records [`Self::rates`] at `parameters`: a program with no guard.
    pub fn record_rates(
        &self,
        parameters: &[f64],
    ) -> Result<(ScalarProgram, Vec<f64>), RecordingRefusal> {
        let depot = self.depot;
        with_carrier!(self.order, Recorded, Carrier => {
            record_all_arms(parameters, |numbers| rates::<Recorded, Carrier>(numbers, depot))
        })
        .expect("the order was checked when the steps were made")
    }

    /// Records what an observation reads of a step's inputs `at`: the kernel's own read-out, a
    /// program with no guard over the rates, the interval (not read) and the amounts.
    pub fn record_read_out(
        &self,
        at: &[f64],
    ) -> Result<(ScalarProgram, Vec<f64>), RecordingRefusal> {
        assert_eq!(at.len(), self.inputs(), "the step's inputs");
        let depot = self.depot;
        with_carrier!(self.order, Recorded, Carrier => {
            record_all_arms(at, |numbers| {
                let (central, gut, infusion_rate) = amounts_of::<Recorded, Carrier>(numbers, depot);
                let kernel = OneCompartmentLanes {
                    rates: &rates_of::<Recorded, Carrier>(numbers, depot),
                    amounts: Amounts { central, gut, infusion_rate },
                };
                let mut out = Vec::new();
                kernel.read_out(&[]).push_entries(&mut out);
                out
            })
        })
        .expect("the order was checked when the steps were made")
    }
}

fn rate_carriers(depot: bool) -> usize {
    if depot {
        4
    } else {
        2
    }
}

/// The rates of a step from its flat inputs.
fn rates_of<S, C>(entries: &[S], depot: bool) -> OneCompartmentRates<C>
where
    S: LaneScalar,
    C: JetAlgebra<Scalar = S> + FlatCarrier<S>,
{
    let at = |index: usize| C::from_entries(&entries[index * C::ENTRIES..]);
    OneCompartmentRates::from_parts(at(0), at(1), depot.then(|| (at(2), at(3))))
}

/// The central amount, the depot amount and the infusion rate of a step's flat inputs.
fn amounts_of<S, C>(entries: &[S], depot: bool) -> (C, C, C)
where
    S: LaneScalar,
    C: JetAlgebra<Scalar = S> + FlatCarrier<S>,
{
    let first = rate_carriers(depot) * C::ENTRIES + 1;
    let at = |index: usize| C::from_entries(&entries[first + index * C::ENTRIES..]);
    (at(0), at(1), at(2))
}

fn step<S, C>(entries: &[S], depot: bool) -> Vec<S>
where
    S: LaneScalar,
    C: JetAlgebra<Scalar = S> + FlatCarrier<S>,
{
    let (mut central, mut gut, infusion_rate) = amounts_of::<S, C>(entries, depot);
    let rates = rates_of::<S, C>(entries, depot);
    let interval = entries[rate_carriers(depot) * C::ENTRIES];
    advance(
        &mut central,
        &mut gut,
        &infusion_rate,
        &Elapsed::Fixed(interval),
        &rates,
    );
    let mut out = Vec::with_capacity(2 * C::ENTRIES);
    central.push_entries(&mut out);
    gut.push_entries(&mut out);
    out
}

fn steps<C>(start: &[f64], intervals: &[f64], depot: bool) -> Vec<f64>
where
    C: JetAlgebra<Scalar = f64> + FlatCarrier<f64>,
{
    let (mut central, mut gut, infusion_rate) = amounts_of::<f64, C>(start, depot);
    let rates = rates_of::<f64, C>(start, depot);
    for &interval in intervals {
        advance(
            &mut central,
            &mut gut,
            &infusion_rate,
            &Elapsed::Fixed(interval),
            &rates,
        );
    }
    let mut out = Vec::with_capacity(2 * C::ENTRIES);
    central.push_entries(&mut out);
    gut.push_entries(&mut out);
    out
}

fn rates<S, C>(parameters: &[S], depot: bool) -> Vec<S>
where
    S: LaneScalar,
    C: JetAlgebra<Scalar = S> + FlatCarrier<S>,
{
    let at = |index: usize| C::from_entries(&parameters[index * C::ENTRIES..]);
    let rates = OneCompartmentRates::new((at(0), at(1), depot.then(|| at(2))));
    let mut out = Vec::with_capacity(4 * C::ENTRIES);
    rates.v.push_entries(&mut out);
    rates.k.push_entries(&mut out);
    if let (Some(ka), Some(ka_minus_k)) = (&rates.ka, rates.ka_minus_k()) {
        ka.push_entries(&mut out);
        ka_minus_k.push_entries(&mut out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::lanes::recorded::ScalarScratch;

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    /// A step's inputs, and the entries of `cl`, `v` and `ka` its rates were formed from:
    /// amounts and parameters with derivative entries from a fixed stream.
    fn inputs_and_parameters(
        steps: &OneCompartmentStep,
        values: [f64; 6],
        interval: f64,
        seed: u64,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut state = seed;
        let mut carrier = |value: f64, constant: bool| {
            let mut out = vec![value];
            for _ in 1..steps.entries() {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let entry = ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
                out.push(if constant { 0.0 } else { entry });
            }
            out
        };
        let [central, gut, infusion, cl, v, ka] = values;
        let amounts = [
            carrier(central, false),
            carrier(gut, false),
            carrier(infusion, true),
        ]
        .concat();
        let mut parameters = [carrier(cl, false), carrier(v, false)].concat();
        if steps.depot {
            parameters.extend(carrier(ka, false));
        }
        let mut out = steps.rates(&parameters);
        out.push(interval);
        out.extend(amounts);
        (out, parameters)
    }

    fn inputs(steps: &OneCompartmentStep, values: [f64; 6], interval: f64, seed: u64) -> Vec<f64> {
        inputs_and_parameters(steps, values, interval, seed).0
    }

    /// A step given its rates formed is the step under the rates the engine forms from `cl`,
    /// `v` and `ka`: the flat form adds and loses nothing. A `from_parts` that formed a rate
    /// again, or dropped the mask `new` forms, fails this with an infusion running.
    #[test]
    fn a_step_from_formed_rates_is_the_step_under_the_engines_rates() {
        for order in [
            StepOrder::First(0),
            StepOrder::First(3),
            StepOrder::Second(3),
        ] {
            for depot in [true, false] {
                let steps = OneCompartmentStep::new(order, depot).unwrap();
                let (at, parameters) =
                    inputs_and_parameters(&steps, [12.0, 40.0, 3.0, 2.0, 10.0, 1.5], 0.75, 5);
                let found = steps.step(&at);
                let expected = with_carrier!(order, f64, Carrier => {
                    let entries = <Carrier as FlatCarrier<f64>>::ENTRIES;
                    let first = steps.interval_inputs();
                    let amount =
                        |index: usize| Carrier::from_entries(&at[first + index * entries..]);
                    let parameter =
                        |index: usize| Carrier::from_entries(&parameters[index * entries..]);
                    let (mut central, mut gut) = (amount(0), amount(1));
                    let rates = OneCompartmentRates::new((
                        parameter(0),
                        parameter(1),
                        depot.then(|| parameter(2)),
                    ));
                    advance(
                        &mut central,
                        &mut gut,
                        &amount(2),
                        &Elapsed::Fixed(0.75),
                        &rates,
                    );
                    let mut out = Vec::new();
                    central.push_entries(&mut out);
                    gut.push_entries(&mut out);
                    out
                })
                .unwrap();
                assert_eq!(bits(&found), bits(&expected), "{order:?}, depot {depot}");
                assert_eq!(found.len(), steps.outputs());
            }
        }
    }

    /// The recorded program of a step, run by the interpreter at other numbers on the same arm,
    /// is the engine's step there; and many steps one at a time are a pass's steps.
    #[test]
    fn a_recorded_step_is_the_engines_step_and_steps_compose() {
        let mut scratch = ScalarScratch::default();
        for order in [
            StepOrder::First(0),
            StepOrder::First(4),
            StepOrder::Second(2),
        ] {
            for depot in [true, false] {
                let steps = OneCompartmentStep::new(order, depot).unwrap();
                let at = inputs(&steps, [12.0, 40.0, 0.0, 2.0, 10.0, 1.5], 1.5, 7);
                let (program, recorded) = steps.record(&at).unwrap();
                assert_eq!(
                    bits(&recorded),
                    bits(&steps.step(&at)),
                    "{order:?}: as recorded"
                );
                assert_eq!(program.inputs, steps.inputs());
                let moved = inputs(&steps, [9.0, 31.0, 0.0, 2.5, 11.0, 1.25], 2.25, 11);
                let mut outputs = vec![0.0; steps.outputs()];
                assert!(program.evaluate(&moved, &mut outputs, &mut scratch));
                assert_eq!(
                    bits(&outputs),
                    bits(&steps.step(&moved)),
                    "{order:?}: moved"
                );

                // Three intervals, one recurring so that the pass reads its memo.
                let intervals = [1.5, 0.5, 1.5, 1.5];
                let mut current = at.clone();
                let first = steps.interval_inputs();
                for interval in intervals {
                    current[first - 1] = interval;
                    let next = steps.step(&current);
                    current[first..first + next.len()].copy_from_slice(&next);
                }
                assert_eq!(
                    bits(&current[first..first + steps.outputs()]),
                    bits(&steps.steps(&at, &intervals)),
                    "{order:?}: steps"
                );
            }
        }
    }

    #[test]
    fn a_width_with_no_carrier_has_no_steps() {
        assert!(OneCompartmentStep::new(StepOrder::First(13), true).is_none());
        assert!(OneCompartmentStep::new(StepOrder::Second(0), true).is_none());
        assert!(OneCompartmentStep::new(StepOrder::Second(10), false).is_none());
    }
}
