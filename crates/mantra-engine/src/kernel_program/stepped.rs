//! A stepped closed-form kernel as recorded programs (issue #480).
//!
//! Every stepped kernel is written once over its carrier (`kernel_steps`) and seeded per subject
//! by the scalar functions ([`crate::lane_seats::LaneSeed`]). A seed's carriers are everything
//! the kernel holds between two records: what it formed from the individual values (rates, a
//! spectral decomposition) and its amounts. Run over a carrier of recorded numbers, the
//! kernel's own step, dose and read-out write the scalar programs a back end runs from those
//! carriers, and a seed's carriers at a subject's random effects are where an item starts. This
//! module adds no arithmetic: a program is the kernel's source at other numbers.
//!
//! A constant-rate dose is not recorded. What stopping one leaves is decided on the host
//! (`kernel_steps::stop_rate`), and it is the records' numbers alone, so a caller keeps the rate
//! in force itself and writes it to [`Stepped::inflow`]'s carrier.

use mantra_model::lanes::recorded::{
    record, record_all_arms, Recorded, RecordingRefusal, ScalarProgram,
};
use mantra_model::lanes::{JetAlgebra, LaneMask, LaneScalar, MaskOf};
use mantra_model::{FirstOrderFixed, FlatCarrier};

use crate::kernel_steps::one_compartment::{Amounts, OneCompartmentLanes, OneCompartmentRates};
use crate::kernel_steps::{Elapsed, LaneKernel};
use crate::lane_seats::LaneSeed;
use crate::prepared::RecordKind;

/// The carrier of a value pass.
pub(crate) type Value = FirstOrderFixed<0>;
/// The same carrier over recorded numbers.
type Rec = FirstOrderFixed<0, Recorded>;

/// What a recorded program of a kernel computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Recording {
    /// The kernel over an interval: from the carriers and then the interval, to the carriers and
    /// then one where the scalar step reports an error, zero elsewhere.
    Step,
    /// A dose of this kind: from the carriers and then its number, to the carriers and then one
    /// where the kernel has no place for it.
    Dose(RecordKind),
    /// What a record of this endpoint reads: from the carriers, to one number.
    ReadOut(u32),
}

/// A stepped kernel seeded on the value carrier.
pub(crate) trait Stepped: Send + Sync {
    /// The seed's carriers' values, in the order every program takes them.
    fn carriers(&self) -> Vec<f64>;
    /// The carrier that holds the constant rate into the central compartment, where the kernel
    /// takes one.
    fn inflow(&self) -> Option<usize>;
    /// The carrier that holds the constant rate of an extravascular dose, where the kernel takes
    /// one as the records' number alone and holds it apart from [`Self::inflow`]'s.
    fn depot_inflow(&self) -> Option<usize> {
        None
    }
    /// Whether the step decides what it computes from its numbers (a scaling power, a pivot
    /// row), so that it records one path at a time and never every arm.
    fn one_path(&self) -> bool {
        false
    }
    /// Records `what` at `at`, a program's inputs: every arm, or the arm `at` takes, guarded.
    fn record(
        &self,
        what: Recording,
        at: &[f64],
        all_arms: bool,
    ) -> Result<(ScalarProgram, Vec<f64>), RecordingRefusal>;
}

fn carrier(number: &Recorded) -> Rec {
    Rec::from_entries(std::slice::from_ref(number))
}

/// `what` of `kernel`, whose carriers `carriers` lists once it has run: a program's outputs.
fn outputs<K: LaneKernel<Rec>>(
    kernel: &mut K,
    what: Recording,
    extra: Option<&Recorded>,
    carriers: impl Fn(&K) -> Vec<Recorded>,
) -> Vec<Recorded> {
    let extra = || *extra.expect("a step's interval or a dose's number");
    let fault = match what {
        Recording::ReadOut(endpoint) => return vec![kernel.read_out(&[endpoint]).value],
        Recording::Step => kernel.advance(&Elapsed::Fixed(extra())),
        Recording::Dose(kind) => kernel.dose(kind, MaskOf::<Rec>::splat(true), extra()),
    };
    let mut out = carriers(kernel);
    out.push(Recorded::select(
        fault,
        Recorded::splat(1.0),
        Recorded::splat(0.0),
    ));
    out
}

fn recorded(
    at: &[f64],
    all_arms: bool,
    body: impl FnOnce(&[Recorded]) -> Vec<Recorded>,
) -> Result<(ScalarProgram, Vec<f64>), RecordingRefusal> {
    if all_arms {
        record_all_arms(at, body)
    } else {
        record(at, body)
    }
}

/// A kernel whose seed lists its carriers.
pub(crate) struct Seeded<S> {
    pub seed: S,
    /// [`Stepped::inflow`] and [`Stepped::depot_inflow`].
    pub inflows: [Option<usize>; 2],
    /// [`Stepped::one_path`].
    pub one_path: bool,
}

impl<S> Seeded<S>
where
    S: LaneSeed<Value>,
{
    /// `seed`, its inflows the carriers `inflows` picks from it. One carrier picked twice holds
    /// both rates and is the first alone.
    pub(crate) fn new(seed: S, inflows: impl Fn(&S) -> [Option<&Value>; 2]) -> Self {
        let place = |inflow: Option<&Value>| {
            let inflow = inflow?;
            seed.carriers()
                .iter()
                .position(|carrier| std::ptr::eq(*carrier, inflow))
        };
        let [first, second] = inflows(&seed).map(place);
        let inflows = [first, second.filter(|second| Some(*second) != first)];
        Self {
            seed,
            inflows,
            one_path: false,
        }
    }
}

impl<S> Stepped for Seeded<S>
where
    S: LaneSeed<Value> + Send + Sync,
    S::Over<Rec>: LaneKernel<Rec> + LaneSeed<Rec>,
{
    fn carriers(&self) -> Vec<f64> {
        self.seed
            .carriers()
            .into_iter()
            .map(|carrier| carrier.value)
            .collect()
    }

    fn inflow(&self) -> Option<usize> {
        self.inflows[0]
    }

    fn depot_inflow(&self) -> Option<usize> {
        self.inflows[1]
    }

    fn one_path(&self) -> bool {
        self.one_path
    }

    fn record(
        &self,
        what: Recording,
        at: &[f64],
        all_arms: bool,
    ) -> Result<(ScalarProgram, Vec<f64>), RecordingRefusal> {
        let count = self.seed.carriers().len();
        recorded(at, all_arms, |numbers| {
            let mut kernel = self
                .seed
                .with_carriers::<Rec>(numbers[..count].iter().map(carrier).collect());
            outputs(&mut kernel, what, numbers.get(count), |kernel| {
                LaneSeed::carriers(kernel)
                    .into_iter()
                    .map(|carrier| carrier.value)
                    .collect()
            })
        })
    }
}

/// The one-compartment kernel: its rates as [`OneCompartmentRates`] forms them (`v`, `k` and,
/// with a depot, `ka` and `ka - k`), then the central amount, the depot amount and the constant
/// rate.
pub(crate) struct OneCompartment {
    pub depot: bool,
    /// The carriers of a seed.
    pub at: Vec<f64>,
}

impl OneCompartment {
    fn rates(depot: bool) -> usize {
        if depot {
            4
        } else {
            2
        }
    }

    /// The kernel as the per-subject pass seeds it from `cl`, `v` and, with a depot, `ka`, and
    /// the amounts it starts with.
    pub(crate) fn seeded(parameters: (Value, Value, Option<Value>), amounts: [Value; 2]) -> Self {
        let depot = parameters.2.is_some();
        let rates = OneCompartmentRates::new(parameters);
        let mut at = vec![rates.v.value, rates.k.value];
        if let (Some(ka), Some(ka_minus_k)) = (&rates.ka, rates.ka_minus_k()) {
            at.extend([ka.value, ka_minus_k.value]);
        }
        at.extend([amounts[0].value, amounts[1].value, 0.0]);
        Self { depot, at }
    }

    /// Records the carriers of a seed with no amount from the individual values (`cl`, `v` and,
    /// with a depot, `ka`): a program with no guard.
    pub(crate) fn record_seed(
        depot: bool,
        parameters: &[f64],
    ) -> Result<(ScalarProgram, Vec<f64>), RecordingRefusal> {
        record_all_arms(parameters, |numbers| {
            let at = |index: usize| carrier(&numbers[index]);
            let rates = OneCompartmentRates::new((at(0), at(1), depot.then(|| at(2))));
            let mut out = vec![rates.v.value, rates.k.value];
            if let (Some(ka), Some(ka_minus_k)) = (&rates.ka, rates.ka_minus_k()) {
                out.extend([ka.value, ka_minus_k.value]);
            }
            let zero = <Rec as JetAlgebra>::constant(0.0, 0).value;
            out.extend([zero; 3]);
            out
        })
    }
}

impl Stepped for OneCompartment {
    fn carriers(&self) -> Vec<f64> {
        self.at.clone()
    }

    fn inflow(&self) -> Option<usize> {
        Some(Self::rates(self.depot) + 2)
    }

    fn record(
        &self,
        what: Recording,
        at: &[f64],
        all_arms: bool,
    ) -> Result<(ScalarProgram, Vec<f64>), RecordingRefusal> {
        let (depot, first) = (self.depot, Self::rates(self.depot));
        recorded(at, all_arms, |numbers| {
            let of = |index: usize| carrier(&numbers[index]);
            let rates =
                OneCompartmentRates::from_parts(of(0), of(1), depot.then(|| (of(2), of(3))));
            let mut kernel = OneCompartmentLanes {
                rates: &rates,
                amounts: Amounts {
                    central: of(first),
                    gut: of(first + 1),
                    infusion_rate: of(first + 2),
                },
            };
            outputs(&mut kernel, what, numbers.get(first + 3), |kernel| {
                let amounts = &kernel.amounts;
                numbers[..first]
                    .iter()
                    .copied()
                    .chain([
                        amounts.central.value,
                        amounts.gut.value,
                        amounts.infusion_rate.value,
                    ])
                    .collect()
            })
        })
    }
}
