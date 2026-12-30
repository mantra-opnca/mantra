//! The arithmetic of a closed-form kernel's step, written once for one lane and for several
//! (issue #17).
//!
//! A step here is generic over [`JetAlgebra`]: a scalar caller runs it over any derivative
//! carrier, as before, and a lane pass runs the same source over a lane carrier. Where the
//! scalar step branched on a value it now takes a mask and goes through
//! [`mantra_model::lanes::branch`], which on one lane runs the one arm the `if` ran.
//!
//! This module and its children do not import `DualNumber`: the two traits share method names,
//! and a module that has both in method scope cannot call either (see `mantra_model::lanes`).

use mantra_model::lanes::{branch, JetAlgebra, LaneMask, LaneScalar, MaskOf};

use crate::prepared::{RecordKind, StreamColumns};

pub(crate) mod bolus_only;
pub(crate) mod mammillary;
pub(crate) mod matrix_exponential;
pub(crate) mod michaelis_menten;
pub(crate) mod one_compartment;
pub(crate) mod zero_order;

#[cfg(test)]
mod recorded_tests;

/// An elapsed time between consecutive events. `Fixed` is a plain data interval, one per lane;
/// `Dual` carries the derivative of an interval whose end points depend on model parameters.
#[derive(Debug, Clone)]
pub(crate) enum Elapsed<T: JetAlgebra> {
    Fixed(T::Scalar),
    Dual(T),
}

impl<T: JetAlgebra> Elapsed<T> {
    /// The lanes whose interval is an exactly-known zero; a zero-valued `Dual` still carries a
    /// derivative and must not be skipped.
    pub fn is_exactly_zero(&self) -> MaskOf<T> {
        match self {
            Self::Fixed(value) => value.equals(T::Scalar::splat(0.0)),
            Self::Dual(_) => MaskOf::<T>::splat(false),
        }
    }

    /// [`JetAlgebra::entries_within`] of the interval: `None` from a carrier that does not
    /// answer.
    pub fn entries_within(&self, bound: f64) -> Option<MaskOf<T>> {
        match self {
            Self::Fixed(value) => value.within_magnitude(bound),
            Self::Dual(dual) => dual.entries_within(bound),
        }
    }

    /// `rate * elapsed`.
    pub fn times(&self, rate: &T) -> T {
        match self {
            Self::Fixed(value) => rate.scale_by(*value),
            Self::Dual(dual) => rate.multiply(dual),
        }
    }

    /// `rate * elapsed`, reusing `rate`'s storage.
    pub fn times_owned(&self, rate: T) -> T {
        match self {
            Self::Fixed(value) => rate.scale_by_owned(*value),
            Self::Dual(dual) => rate.multiply_owned(dual),
        }
    }

    /// `exp(rate * elapsed)`.
    pub fn grow(&self, rate: &T) -> T {
        match self {
            Self::Fixed(value) => rate.scale_by(*value).exp(),
            Self::Dual(dual) => rate.multiply(dual).exp_owned(),
        }
    }

    /// `exp(-rate * elapsed)`.
    pub fn decay(&self, rate: &T) -> T {
        match self {
            Self::Fixed(value) => rate.scale_by(-*value).exp_owned(),
            Self::Dual(dual) => rate.multiply(dual).scale_owned(-1.0).exp_owned(),
        }
    }
}

/// Where [`one_minus_exp_neg_over`] and the convolutions built on it take the series: `|x|` at
/// most this. The direct quotient's `k`-th derivative carries a rounding of about `eps / |x|^k`
/// of the value (the cancellation in `1 - exp(-x)` reaches every derivative order, each
/// differentiation dividing by `x` once more), which is every digit of a fourth derivative at
/// `|x| = 1e-4` and `1e-8` of it at `1e-2`; from `0.5` it is at most `16 eps`. Below it the series
/// of [`PHI_SERIES_TERMS`] terms is exact to rounding through the fourth order (issue #285: it was
/// `1e-4` with five terms, exact at the value only).
pub(crate) const PHI_SERIES_BAND: f64 = 0.5;

/// Terms of the series `phi(x) = sum_n (-x)^n / (n + 1)!` taken within [`PHI_SERIES_BAND`]: the
/// remainder after 20 terms is below `0.5^20 / 21!`, about `2e-26`, and its fourth derivative
/// below `1e-21` of `phi''''(0) = 1/5`.
const PHI_SERIES_TERMS: i32 = 20;

/// Stable `phi(x) = (1 - exp(-x)) / x`, including its derivative at zero. The series branch
/// avoids both value cancellation and the incorrect coordinate derivatives produced by treating
/// the `Ka == k` limiting value as if `Ka` and `k` moved together, and keeps every derivative order
/// the carriers hold exact to rounding across the band where the direct quotient loses them
/// ([`PHI_SERIES_BAND`]). Generic over the carrier: first order for prediction-level
/// sensitivities, second order for the conditional-mode objective's exact gradient/Hessian, one
/// lane or several: one propagation kernel, not a duplicate per order or per width.
pub(crate) fn one_minus_exp_neg_over<T: JetAlgebra>(value: &T) -> T {
    let near_zero = value
        .value()
        .abs()
        .at_most(T::Scalar::splat(PHI_SERIES_BAND));
    branch(
        near_zero,
        || {
            // Horner from the last coefficient, `(-1)^n / (n + 1)!`.
            let dimension = value.dimension();
            let coefficient = |n: i32| {
                let factorial: f64 = (1..=n + 1).map(f64::from).product();
                if n % 2 == 0 {
                    1.0 / factorial
                } else {
                    -1.0 / factorial
                }
            };
            let mut sum = T::constant(coefficient(PHI_SERIES_TERMS - 1), dimension);
            for n in (0..PHI_SERIES_TERMS - 1).rev() {
                sum = sum
                    .multiply_owned(value)
                    .add_owned(&T::constant(coefficient(n), dimension));
            }
            sum
        },
        || {
            T::constant(1.0, value.dimension())
                .subtract_owned(&value.scale(-1.0).exp())
                .divide_owned(value)
        },
    )
}

/// `*held = next`, except in the lanes of `kept`, which keep what they hold: a lane whose
/// interval was an exactly-known zero, or one a term is left out of. A scalar caller never
/// reaches this with such a lane (it has returned, or skipped the term), so it is the assignment.
fn keep_where<T: JetAlgebra>(kept: MaskOf<T>, held: &mut T, next: T) {
    *held = if kept.any() {
        T::select(kept, held, &next)
    } else {
        next
    };
}

/// `*target = value` in the lanes of `mask`; the others keep what they hold.
fn assign_where<T: JetAlgebra>(mask: MaskOf<T>, target: &mut T, value: T) {
    *target = if mask.all() {
        value
    } else {
        T::select(mask, &value, target)
    };
}

/// What stopping `rate` of the constant rate `running` leaves, in the lanes of `stopping`, as
/// the scalar loops stop one: the difference, floored at zero, as a constant. Returns the lanes
/// that stop more than is running, which the scalar loops report as an error.
fn stop_rate<T: JetAlgebra>(stopping: MaskOf<T>, running: &mut T, rate: T::Scalar) -> MaskOf<T> {
    let (held, dimension) = (running.value(), running.dimension());
    let exceeds = stopping.and(MaskOf::<T>::from_lanes(|lane| {
        held.lane(lane) + 1e-12 < rate.lane(lane)
    }));
    let remaining = T::from_value(
        T::Scalar::from_lanes(|lane| (held.lane(lane) - rate.lane(lane)).max(0.0)),
        dimension,
    );
    assign_where(stopping, running, remaining);
    exceeds
}

/// A constant-rate dose into the central compartment on one lane's `running` rate, as every
/// kernel's own dose applies one: a start adds its rate and a stop is [`stop_rate`]. Returns
/// whether the scalar loops report an error. What it leaves is the records' numbers alone, so a
/// caller that keeps no kernel (a whole-item batch's tables, issue #480) keeps the rate with it.
pub(crate) fn constant_rate<T: JetAlgebra>(kind: RecordKind, running: &mut T, rate: f64) -> bool {
    let (all, rate) = (MaskOf::<T>::splat(true), T::Scalar::splat(rate));
    match kind {
        RecordKind::InfusionStart => {
            let started = running.add(&T::from_value(rate, running.dimension()));
            assign_where(all, running, started);
            false
        }
        RecordKind::InfusionStop => stop_rate(all, running, rate).any(),
        _ => true,
    }
}

/// [`stop_rate`] for a stop whose rate carries a derivative (a depot's share of a constant-rate
/// dose, through its fitted fraction): the running rate loses exactly what the start added, its
/// derivative included, so another input still running keeps its own (found under issue #171).
fn stop_dual_rate<T: JetAlgebra>(stopping: MaskOf<T>, running: &mut T, rate: &T) -> MaskOf<T> {
    let (held, stopped) = (running.value(), rate.value());
    let exceeds = stopping.and(MaskOf::<T>::from_lanes(|lane| {
        held.lane(lane) + 1e-12 < stopped.lane(lane)
    }));
    let remaining = running.subtract(rate);
    assign_where(stopping, running, remaining);
    exceeds
}

/// Whether a record of this kind reads the kernel out: an observation in any record state.
pub(crate) fn is_observation_class(kind: RecordKind) -> bool {
    matches!(
        kind,
        RecordKind::Observation
            | RecordKind::CensoredLeft
            | RecordKind::CensoredRight
            | RecordKind::CensoredInterval
            | RecordKind::AggregateObservation
            | RecordKind::MissingObservation
            | RecordKind::ExcludedObservation
    )
}

/// The record kinds that change a kernel's state at their own time: the statically lowered
/// doses.
const DOSE_KINDS: [RecordKind; 6] = [
    RecordKind::BolusDose,
    RecordKind::ExtravascularDose,
    RecordKind::InfusionStart,
    RecordKind::InfusionStop,
    RecordKind::ExtravascularInfusionStart,
    RecordKind::ExtravascularInfusionStop,
];

/// A closed-form kernel's state over one subject per lane, as [`lane_pass`] drives it.
pub(crate) trait LaneKernel<T: JetAlgebra> {
    /// Whether the kernel's lane pass executes a record of this kind. A record of any other kind
    /// (a reset, a dose resolved at execution, an analysis probe, a dose the kernel has no place
    /// for) keeps its subject on the scalar loop.
    fn executes(&self, kind: RecordKind) -> bool;
    /// Advances every lane by its own interval; a lane whose interval is an exactly-known zero
    /// keeps its bits. Returns the lanes in which the scalar step reports an error.
    fn advance(&mut self, elapsed: &Elapsed<T>) -> MaskOf<T>;
    /// Applies a dose record of `kind`, one of the kinds the kernel executes, in the lanes of
    /// `lanes`: `number` is each lane's amount or rate. Every other lane keeps its bits (it is
    /// selected, never added a zero, which would turn a `-0.0` into `+0.0`). Returns the lanes
    /// in which the scalar loop reports an error.
    fn dose(&mut self, kind: RecordKind, lanes: MaskOf<T>, number: T::Scalar) -> MaskOf<T>;
    /// What an observation-class record reads: the central amount over the central volume, or,
    /// for a kernel whose endpoints read different compartments, each lane's amount for the
    /// endpoint its record names. `endpoint` is each lane's entry of `StreamColumns::endpoint`.
    fn read_out(&self, endpoint: &[u32]) -> T;
}

/// Steps one subject per lane through its lowered stream, read from `columns`.
///
/// `subjects` names the subject of each lane; all have the same number of records, each of a kind
/// `kernel` executes. Step `s` takes, in every lane, the record its subject's scheduler steps to
/// `s`-th: the lanes share the trip count and nothing else, so a step may be a dose in one lane
/// and an observation in another, and each lane keeps what its own record does.
///
/// `read_out` receives every step at which some lane reads an observation-class record: the
/// stream index of each lane's record, the lanes that read out, and the kernel's read-out.
///
/// Returns the lanes that met a condition the scalar loop reports as an error (records out of
/// time order, a constant rate stopped at more than is running, a record the kernel does not
/// execute), and the kernel as every lane leaves it. What a faulted lane holds is not a result:
/// its subject is to be run through the scalar loop, which reports the error.
///
/// Each lane performs the scalar loop's operations on its own numbers in the scalar order: the
/// step is the scalar step, a dose adds the constant the scalar loop adds, and a lane a record
/// does not touch is selected.
///
/// **A lane that has not moved reads out from a kernel at rest.** A carrier's lanes are stored
/// one way, and how a scalar carrier stores a number can depend on what has been done to it: the
/// fourth-order carrier stores a declared amount, a literal, another way than an amount a step
/// has formed from seeded parameters. Once one lane has moved, the kernel's amounts are stored
/// as that lane's are, in every lane. A subject that reads out before it has moved (a sample
/// before its first dose) returns from the scalar loop the amount as it was seeded, so its lane
/// reads a second kernel, which takes that lane's doses and is never advanced. It is the kernel
/// of the lanes that have not moved, and is dropped from the work once every lane has.
pub(crate) fn lane_pass<T: JetAlgebra, K: LaneKernel<T> + Clone>(
    columns: &StreamColumns,
    subjects: &[usize],
    mut kernel: K,
    mut read_out: impl FnMut(&[usize], MaskOf<T>, &T),
) -> (MaskOf<T>, K) {
    let lanes = T::Scalar::LANES;
    assert_eq!(subjects.len(), lanes, "one subject per lane");
    let first: Vec<usize> = subjects.iter().map(|&s| columns.rows(s).start).collect();
    let steps = columns.rows(subjects[0]).len();
    assert!(
        subjects.iter().all(|&s| columns.rows(s).len() == steps),
        "the subjects of a lane group have one record count"
    );
    let mut time = T::Scalar::splat(0.0);
    let mut faulted = MaskOf::<T>::splat(false);
    let mut at_rest = kernel.clone();
    let mut moved = MaskOf::<T>::splat(false);
    let mut record = vec![0usize; lanes];
    let mut row = vec![0usize; lanes];
    let mut kind = vec![RecordKind::Observation; lanes];
    let mut endpoint = vec![0u32; lanes];
    for step in 0..steps {
        for lane in 0..lanes {
            record[lane] = columns.step_order[first[lane] + step] as usize;
            row[lane] = first[lane] + record[lane];
            kind[lane] = columns.kind[row[lane]];
            endpoint[lane] = columns.endpoint[row[lane]];
        }
        let target = T::Scalar::from_lanes(|lane| columns.time[row[lane]]);
        let elapsed = target - time;
        faulted = faulted.or(elapsed.less_than(T::Scalar::splat(0.0)));
        faulted = faulted.or(kernel.advance(&Elapsed::Fixed(elapsed)));
        // As the scalar loop: a lane that has not moved keeps the time it holds.
        let still = elapsed.equals(T::Scalar::splat(0.0));
        time = T::Scalar::select(still, time, target);
        moved = moved.or(still.not());

        for wanted in DOSE_KINDS {
            let dosed = MaskOf::<T>::from_lanes(|lane| kind[lane] == wanted);
            if dosed.any() && kernel.executes(wanted) {
                let number = T::Scalar::from_lanes(|lane| columns.value[row[lane]]);
                faulted = faulted.or(kernel.dose(wanted, dosed, number));
                let resting = dosed.and(moved.not());
                if resting.any() {
                    at_rest.dose(wanted, resting, number);
                }
            }
        }
        let observing = MaskOf::<T>::from_lanes(|lane| is_observation_class(kind[lane]));
        let (moving, resting) = (observing.and(moved), observing.and(moved.not()));
        if moving.any() {
            read_out(&record, moving, &kernel.read_out(&endpoint));
        }
        if resting.any() {
            read_out(&record, resting, &at_rest.read_out(&endpoint));
        }
        faulted = faulted.or(MaskOf::<T>::from_lanes(|lane| !kernel.executes(kind[lane])));
    }
    (faulted, kernel)
}

/// What the lane tests of every kernel build their two lanes from.
#[cfg(test)]
pub(crate) mod two_lanes {
    use mantra_data::{EventKind, EventRecord};
    use mantra_model::lanes::{F64x, LaneCarrier};
    use mantra_model::{FirstOrderFixed, SecondOrderFixed};
    use mantra_types::SubjectId;

    /// A carrier of two lanes a test can fill entry by entry and read back.
    pub(crate) trait TwoLanes: LaneCarrier<Scalar = F64x<2>> + Copy {
        /// The scalar carrier with `value` and every derivative entry `derivative`.
        fn filled(value: f64, derivative: f64) -> Self::One;
        fn bits(one: &Self::One) -> Vec<u64>;
    }

    impl TwoLanes for SecondOrderFixed<2, F64x<2>> {
        fn filled(value: f64, derivative: f64) -> SecondOrderFixed<2> {
            SecondOrderFixed {
                value,
                gradient: [derivative; 2],
                hessian: [[derivative; 2]; 2],
            }
        }

        fn bits(one: &SecondOrderFixed<2>) -> Vec<u64> {
            std::iter::once(one.value)
                .chain(one.gradient)
                .chain(one.hessian.into_iter().flatten())
                .map(f64::to_bits)
                .collect()
        }
    }

    impl TwoLanes for FirstOrderFixed<2, F64x<2>> {
        fn filled(value: f64, derivative: f64) -> FirstOrderFixed<2> {
            FirstOrderFixed {
                value,
                derivatives: [derivative; 2],
            }
        }

        fn bits(one: &FirstOrderFixed<2>) -> Vec<u64> {
            std::iter::once(one.value)
                .chain(one.derivatives)
                .map(f64::to_bits)
                .collect()
        }
    }

    pub(crate) fn pair<C: TwoLanes>(lane0: C::One, lane1: C::One) -> C {
        C::from_lanes(move |lane| {
            if lane == 0 {
                lane0.clone()
            } else {
                lane1.clone()
            }
        })
    }

    /// Amounts that are `-0.0` in every entry: what any added zero would turn into `+0.0`.
    pub(crate) fn negative_zero<C: TwoLanes>() -> C::One {
        C::filled(-0.0, -0.0)
    }

    pub(crate) fn record(subject: &str, row: usize, order: i32, event: EventKind) -> EventRecord {
        EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(subject.into()),
            time: 0.0,
            order: Some(order),
            source_row: row,
            event,
        }
    }
}
