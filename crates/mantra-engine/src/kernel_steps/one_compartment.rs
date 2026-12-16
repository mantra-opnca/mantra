//! The one-compartment step.

use std::cell::{OnceCell, RefCell};

use mantra_model::lanes::{branch, branch_on, JetAlgebra, LaneMask, LaneScalar, MaskOf};

use super::{
    assign_where, is_observation_class, keep_where, one_minus_exp_neg_over, stop_rate, Elapsed,
    LaneKernel, PHI_SERIES_BAND,
};
use crate::prepared::RecordKind;
#[cfg(test)]
use crate::prepared::StreamColumns;

/// The parameters of the one-compartment kernel with the two rates every propagation step reads.
///
/// `k = cl / v` and `ka - k` depend on the parameters alone, and a loop propagates many steps
/// between two changes of them (a covariate breakpoint, an occasion or period switch). They are
/// formed here, once per parameter set, by the operations the step used to repeat, so a step
/// reads the same values it used to compute (issue #17).
#[derive(Debug, Clone)]
pub(crate) struct OneCompartmentRates<T: JetAlgebra> {
    pub v: T,
    pub ka: Option<T>,
    pub(crate) k: T,
    /// The lanes in which `k` is positive and finite in every entry: what the step needs to know
    /// a zero infusion rate gives a zero infusion term.
    k_positive_and_finite: MaskOf<T>,
    ka_minus_k: Option<T>,
    /// What steps under these rates computed from their intervals alone (issue #362). It is
    /// built with the rates, so a change of them starts it empty.
    gaps: RefCell<GapMemo<T>>,
}

impl<T: JetAlgebra> OneCompartmentRates<T> {
    pub(crate) fn new((cl, v, ka): (T, T, Option<T>)) -> Self {
        let k = cl.divide(&v);
        let ka_minus_k = ka.as_ref().map(|ka| ka.subtract(&k));
        Self {
            v,
            ka,
            k_positive_and_finite: T::Scalar::splat(0.0)
                .less_than(k.value())
                .and_then(|| k.is_finite()),
            k,
            ka_minus_k,
            gaps: RefCell::new(GapMemo::default()),
        }
    }

    /// The rates from what [`Self::new`] forms: `v`, `k` and, with a depot, `ka` and `ka - k`.
    /// For a step whose rates arrive already formed (a recorded step program, issue #425).
    pub(crate) fn from_parts(v: T, k: T, absorption: Option<(T, T)>) -> Self {
        let (ka, ka_minus_k) = absorption.unzip();
        Self {
            v,
            ka,
            k_positive_and_finite: T::Scalar::splat(0.0)
                .less_than(k.value())
                .and_then(|| k.is_finite()),
            k,
            ka_minus_k,
            gaps: RefCell::new(GapMemo::default()),
        }
    }

    /// `ka - k`, as [`Self::new`] formed it.
    pub(crate) fn ka_minus_k(&self) -> Option<&T> {
        self.ka_minus_k.as_ref()
    }
}

/// What one step computes from its interval and the rates alone, by the operations the step
/// runs, in their order: the same interval under the same rates gives the same bits, so a step
/// may read them from an earlier step of the pass (issue #362). The factors only one arm of the
/// step reads are formed when that arm first runs.
#[derive(Debug, Clone)]
struct GapFactors<T: JetAlgebra> {
    /// `exp(-k t)`.
    exp_k: T,
    /// `1 - exp(-k t)`, the infusion term's.
    one_minus_exp_k: OnceCell<T>,
    absorption: Option<AbsorptionFactors<T>>,
}

/// The factors of the absorption term of a kernel with a depot.
#[derive(Debug, Clone)]
struct AbsorptionFactors<T: JetAlgebra> {
    /// `exp(-ka t)`.
    exp_ka: T,
    /// `(ka - k) t`.
    scaled_rate_difference: T,
    /// The lanes in which `|(ka - k) t|` is within the series band.
    near_equal_rates: MaskOf<T>,
    /// `phi((ka - k) t)`, the near-equal arm's.
    series: OnceCell<T>,
    /// `exp(-k t) - exp(-ka t)`, the other arm's.
    decay_difference: OnceCell<T>,
}

impl<T: JetAlgebra> GapFactors<T> {
    #[inline]
    fn new(elapsed: &Elapsed<T>, rates: &OneCompartmentRates<T>) -> Self {
        let exp_k = elapsed.decay(&rates.k);
        let absorption =
            rates
                .ka
                .as_ref()
                .zip(rates.ka_minus_k.as_ref())
                .map(|(ka, ka_minus_k)| {
                    let scaled_rate_difference = elapsed.times(ka_minus_k);
                    AbsorptionFactors {
                        exp_ka: elapsed.decay(ka),
                        near_equal_rates: scaled_rate_difference
                            .value()
                            .abs()
                            .at_most(T::Scalar::splat(PHI_SERIES_BAND)),
                        scaled_rate_difference,
                        series: OnceCell::new(),
                        decay_difference: OnceCell::new(),
                    }
                });
        Self {
            exp_k,
            one_minus_exp_k: OnceCell::new(),
            absorption,
        }
    }

    fn one_minus_exp_k(&self) -> &T {
        self.one_minus_exp_k
            .get_or_init(|| T::constant(1.0, self.exp_k.dimension()).subtract(&self.exp_k))
    }
}

impl<T: JetAlgebra> AbsorptionFactors<T> {
    fn series(&self) -> &T {
        self.series
            .get_or_init(|| one_minus_exp_neg_over(&self.scaled_rate_difference))
    }

    fn decay_difference(&self, exp_k: &T) -> &T {
        self.decay_difference
            .get_or_init(|| exp_k.subtract(&self.exp_ka))
    }
}

/// The factors of the last interval a pass under one set of rates stepped over.
///
/// On a regular regimen consecutive intervals recur: daily doses, records at the doses, the
/// same 24 hours between one step and the next. A step over the interval the previous step
/// covered reads the factors that step formed, and any other step forms its own in their place,
/// so a pass whose intervals all differ forms what it always formed and allocates nothing more
/// for it. An interval is matched by the bits of every lane, never by `==` (the two zeros decay
/// to derivatives of different signs). A moving interval is never matched.
#[derive(Debug, Clone)]
struct GapMemo<T: JetAlgebra> {
    last: Option<(T::Scalar, GapFactors<T>)>,
}

impl<T: JetAlgebra> Default for GapMemo<T> {
    fn default() -> Self {
        Self { last: None }
    }
}

#[cfg(test)]
thread_local! {
    /// Steps on this thread that read their factors from the memo, for the tests that must know
    /// a comparison reached it.
    static GAP_MEMO_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many steps on this thread have read their factors from a [`GapMemo`].
#[cfg(test)]
pub(crate) fn gap_memo_reads() -> usize {
    GAP_MEMO_READS.with(std::cell::Cell::get)
}

/// Whether two numbers hold the same bits in every lane.
fn same_bits<S: LaneScalar>(left: S, right: S) -> bool {
    (0..S::LANES).all(|lane| left.lane(lane).to_bits() == right.lane(lane).to_bits())
}

impl<T: JetAlgebra> GapMemo<T> {
    /// The factors of `interval` under `rates`: the last interval's, where it is the same.
    #[inline]
    fn factors(
        &mut self,
        interval: T::Scalar,
        elapsed: &Elapsed<T>,
        rates: &OneCompartmentRates<T>,
    ) -> &GapFactors<T> {
        let recurs = matches!(&self.last, Some((last, _)) if same_bits(*last, interval));
        if !recurs {
            return &self
                .last
                .insert((interval, GapFactors::new(elapsed, rates)))
                .1;
        }
        #[cfg(test)]
        GAP_MEMO_READS.with(|reads| reads.set(reads.get() + 1));
        match &self.last {
            Some((_, factors)) => factors,
            None => unreachable!("an interval recurs only after one was kept"),
        }
    }
}

/// Advances the amounts of a one-compartment state by `elapsed` under `rates`: `central` and,
/// for a kernel with a depot, `gut`. A lane whose interval is an exactly-known zero keeps its
/// amounts untouched.
///
/// Two terms are not computed when they are known. Each is then `+0.0` in every entry, and it is
/// added as that (`DualNumber::add_positive_zero_owned`), which gives the bits of computing it
/// and adding it:
///
/// - **No infusion running.** `infusion_rate` is `+0.0` in every entry (it never ran, or ran and
///   stopped), and `k` and `exp(-k t)` are finite in every entry with `k` positive. The term is
///   `(rate / k) * (1 - exp(-k t))`; every entry of it is a sum of signed zeros one of which is
///   `+0.0` times a value that is not negative, and such a sum is `+0.0`
///   (`a_positive_zero_rate_gives_a_positive_zero_infusion_term` in `mantra-model`). With an
///   entry that is not finite a zero times it is a NaN, not a zero, so the term is computed.
/// - **No depot.** The absorption term is the zero constant.
///
/// What a step computes from its interval and the rates alone (`exp(-k t)`, `exp(-ka t)` and the
/// absorption term's factor) it reads from the previous step where the interval is the same
/// ([`GapMemo`], issue #362): the same operations on the same operands, so the same bits.
///
/// `the_step_gives_the_bits_of_the_step_that_computed_every_term` holds the whole step to the
/// one that computed every term on every step, on every carrier.
pub(crate) fn advance<T: JetAlgebra>(
    central: &mut T,
    gut: &mut T,
    infusion_rate: &T,
    elapsed: &Elapsed<T>,
    rates: &OneCompartmentRates<T>,
) {
    let still = elapsed.is_exactly_zero();
    if still.all() {
        return;
    }
    let mut memo = rates.gaps.borrow_mut();
    let moving;
    let factors = match elapsed {
        Elapsed::Fixed(interval) => memo.factors(*interval, elapsed, rates),
        Elapsed::Dual(_) => {
            moving = GapFactors::new(elapsed, rates);
            &moving
        }
    };
    let zero = T::Scalar::splat(0.0);
    let k = &rates.k;
    let exp_k = &factors.exp_k;
    let decayed = central.multiply(exp_k);
    let no_infusion_term = rates
        .k_positive_and_finite
        .and_then(|| infusion_rate.is_positive_zero())
        .and_then(|| exp_k.is_finite());
    let with_infusion = branch_on(
        no_infusion_term,
        decayed,
        |decayed| decayed.add_positive_zero_owned(),
        |decayed| {
            branch_on(
                zero.less_than(k.value()),
                decayed,
                |decayed| {
                    decayed.add_owned(
                        &infusion_rate
                            .divide(k)
                            .multiply_owned(factors.one_minus_exp_k()),
                    )
                },
                |decayed| decayed.add_owned(&elapsed.times(infusion_rate)),
            )
        },
    );
    let (Some(ka), Some(ka_minus_k), Some(absorption_factors)) =
        (&rates.ka, &rates.ka_minus_k, &factors.absorption)
    else {
        keep_where(still, central, with_infusion.add_positive_zero_owned());
        return;
    };
    let absorption = branch(
        absorption_factors.near_equal_rates,
        || {
            elapsed
                .times_owned(ka.multiply(gut).multiply_owned(exp_k))
                .multiply_owned(absorption_factors.series())
        },
        || {
            // Preserve the established analytical evaluation order away from the cancellation
            // boundary; forward arithmetic still differentiates this expression exactly.
            ka.multiply(gut)
                .multiply_owned(absorption_factors.decay_difference(exp_k))
                .divide_owned(ka_minus_k)
        },
    );
    let advanced_gut = gut.multiply(&absorption_factors.exp_ka);
    keep_where(still, central, with_infusion.add_owned(&absorption));
    keep_where(still, gut, advanced_gut);
}

/// The amounts of one or several one-compartment states.
#[derive(Debug, Clone)]
pub(crate) struct Amounts<T: JetAlgebra> {
    pub central: T,
    pub gut: T,
    pub infusion_rate: T,
}

/// Whether a lane pass can execute a record of this kind. Anything else (a reset, a dose resolved
/// at execution, an analysis probe, a constant-rate extravascular input) keeps its subject on
/// the scalar loop.
pub(crate) fn lane_executable(kind: RecordKind) -> bool {
    is_observation_class(kind)
        || matches!(
            kind,
            RecordKind::BolusDose
                | RecordKind::ExtravascularDose
                | RecordKind::InfusionStart
                | RecordKind::InfusionStop
        )
}

/// The one-compartment kernel over one subject per lane: its rates and its amounts.
#[derive(Clone)]
pub(crate) struct OneCompartmentLanes<'a, T: JetAlgebra> {
    pub rates: &'a OneCompartmentRates<T>,
    pub amounts: Amounts<T>,
}

impl<T: JetAlgebra> LaneKernel<T> for OneCompartmentLanes<'_, T> {
    fn executes(&self, kind: RecordKind) -> bool {
        lane_executable(kind)
    }

    fn advance(&mut self, elapsed: &Elapsed<T>) -> MaskOf<T> {
        advance(
            &mut self.amounts.central,
            &mut self.amounts.gut,
            &self.amounts.infusion_rate,
            elapsed,
            self.rates,
        );
        MaskOf::<T>::splat(false)
    }

    fn dose(&mut self, kind: RecordKind, lanes: MaskOf<T>, number: T::Scalar) -> MaskOf<T> {
        let amounts = &mut self.amounts;
        let dimension = amounts.central.dimension();
        let target = match kind {
            RecordKind::BolusDose => &mut amounts.central,
            RecordKind::ExtravascularDose => &mut amounts.gut,
            RecordKind::InfusionStart => &mut amounts.infusion_rate,
            RecordKind::InfusionStop => {
                return stop_rate(lanes, &mut amounts.infusion_rate, number);
            }
            _ => return lanes,
        };
        let dosed = target.add(&T::from_value(number, dimension));
        assign_where(lanes, target, dosed);
        MaskOf::<T>::splat(false)
    }

    fn read_out(&self, _endpoint: &[u32]) -> T {
        self.amounts.central.divide(&self.rates.v)
    }
}

/// [`super::lane_pass`] of the one-compartment kernel from `amounts` under `rates`: the lanes
/// that faulted, and the amounts every lane ends with.
#[cfg(test)]
pub(crate) fn lane_pass<T: JetAlgebra>(
    columns: &StreamColumns,
    subjects: &[usize],
    rates: &OneCompartmentRates<T>,
    amounts: Amounts<T>,
    read_out: impl FnMut(&[usize], MaskOf<T>, &T),
) -> (MaskOf<T>, Amounts<T>) {
    let (faulted, kernel) = super::lane_pass(
        columns,
        subjects,
        OneCompartmentLanes { rates, amounts },
        read_out,
    );
    (faulted, kernel.amounts)
}

#[cfg(test)]
mod tests {
    //! Lanes do not touch each other, down to the sign of a zero.
    //!
    //! A whole pass seldom holds a `-0.0`, so a lane kernel that added a zero where it should
    //! have left a lane alone would pass a comparison of whole passes. These tests put `-0.0` in
    //! every entry of a lane's amounts and hold the lane to the bits it started with.
    use super::super::two_lanes::{negative_zero, pair, record, TwoLanes};
    use super::*;
    use crate::prepared::PreparedPopulation;
    use mantra_data::{compile_events, DoseAdministration, EventKind};
    use mantra_model::lanes::F64x;
    use mantra_model::{FirstOrderFixed, SecondOrderFixed};

    /// Rates with a depot, the same in both lanes.
    fn rates<C: TwoLanes>() -> OneCompartmentRates<C> {
        let same = |value: f64| pair::<C>(C::filled(value, 0.25), C::filled(value, 0.25));
        OneCompartmentRates::new((same(2.0), same(10.0), Some(same(1.5))))
    }

    fn a_lane_that_has_not_moved_keeps_its_bits<C: TwoLanes>() {
        let moving = C::filled(40.0, 0.5);
        let still = negative_zero::<C>();
        // Control: the entries are ones an added zero changes.
        assert_ne!(
            C::bits(&still.clone().add_positive_zero_owned()),
            C::bits(&still)
        );
        let mut central = pair::<C>(moving.clone(), still.clone());
        let mut gut = pair::<C>(moving.clone(), still.clone());
        let infusion_rate = pair::<C>(C::filled(3.0, 0.0), C::filled(3.0, 0.0));
        advance(
            &mut central,
            &mut gut,
            &infusion_rate,
            &Elapsed::Fixed(F64x([1.5, 0.0])),
            &rates::<C>(),
        );
        assert_eq!(C::bits(&central.lane(1)), C::bits(&still), "central");
        assert_eq!(C::bits(&gut.lane(1)), C::bits(&still), "gut");
        // The lane that moved holds what the scalar step gives it.
        let scalar_rates = OneCompartmentRates::new((
            C::filled(2.0, 0.25),
            C::filled(10.0, 0.25),
            Some(C::filled(1.5, 0.25)),
        ));
        let (mut scalar_central, mut scalar_gut) = (moving.clone(), moving);
        advance(
            &mut scalar_central,
            &mut scalar_gut,
            &C::filled(3.0, 0.0),
            &Elapsed::Fixed(1.5),
            &scalar_rates,
        );
        assert_eq!(C::bits(&central.lane(0)), C::bits(&scalar_central));
        assert_eq!(C::bits(&gut.lane(0)), C::bits(&scalar_gut));
        // Control: that lane did move.
        assert_ne!(C::bits(&central.lane(0)), C::bits(&C::filled(40.0, 0.5)));
    }

    #[test]
    fn a_lane_that_has_not_moved_in_time_keeps_its_bits_while_another_steps() {
        a_lane_that_has_not_moved_keeps_its_bits::<SecondOrderFixed<2, F64x<2>>>();
        a_lane_that_has_not_moved_keeps_its_bits::<FirstOrderFixed<2, F64x<2>>>();
    }

    fn a_record_touches_only_its_own_lane<C: TwoLanes>() {
        let iv = DoseAdministration::Iv;
        let doses = [
            EventKind::BolusDose { amount: 7.0 },
            EventKind::ExtravascularDose { amount: 7.0 },
            EventKind::InfusionStart {
                rate: 7.0,
                administration: iv,
            },
            EventKind::InfusionStop {
                rate: 7.0,
                administration: iv,
            },
        ];
        let untouched = negative_zero::<C>();
        // Lane 0 starts with nine of everything (a running rate a stop of seven does not
        // exceed), its derivative entries `-0.0` as well.
        let dosed = C::filled(9.0, -0.0);
        // Control: adding the zero constant a masked dose would add changes these entries.
        assert_ne!(
            C::bits(&untouched.add(&<C::One as JetAlgebra>::constant(0.0, 2))),
            C::bits(&untouched)
        );
        for dose in doses {
            // Everything is at time zero, so no lane is advanced and the amounts change only by
            // what a record does. Lane 0 takes the dose; lane 1 reads out twice.
            let population = compile_events(&[
                record("a", 0, 0, dose.clone()),
                record("a", 1, 1, EventKind::Observation { value: 1.0 }),
                record("b", 2, 0, EventKind::Observation { value: 1.0 }),
                record("b", 3, 1, EventKind::Observation { value: 1.0 }),
            ])
            .unwrap();
            let columns = PreparedPopulation::new(&population.subjects)
                .lowered_columns()
                .unwrap();
            let amounts = Amounts {
                central: pair::<C>(dosed.clone(), untouched.clone()),
                gut: pair::<C>(dosed.clone(), untouched.clone()),
                infusion_rate: pair::<C>(dosed.clone(), untouched.clone()),
            };
            let mut read_outs = Vec::new();
            let (faulted, after) = lane_pass(
                &columns,
                &[0, 1],
                &rates::<C>(),
                amounts,
                |_, observing, _| read_outs.push(observing),
            );
            assert!(!faulted.any(), "{dose:?}");
            // Lane 1 read out at both steps, lane 0 at the second only.
            assert_eq!(
                read_outs,
                [
                    MaskOf::<C>::from_lanes(|lane| lane == 1),
                    MaskOf::<C>::splat(true)
                ],
                "{dose:?}"
            );
            let mut changed_in_lane_0 = 0;
            for (name, amount) in [
                ("central", &after.central),
                ("gut", &after.gut),
                ("infusion rate", &after.infusion_rate),
            ] {
                assert_eq!(
                    C::bits(&amount.lane(1)),
                    C::bits(&untouched),
                    "{dose:?} in lane 0 changed lane 1's {name}"
                );
                changed_in_lane_0 += usize::from(C::bits(&amount.lane(0)) != C::bits(&dosed));
            }
            // Control: the dose did act, on exactly one amount of its own lane.
            assert_eq!(changed_in_lane_0, 1, "{dose:?}");
        }
    }

    #[test]
    fn a_record_in_one_lane_leaves_the_other_lanes_bits() {
        a_record_touches_only_its_own_lane::<SecondOrderFixed<2, F64x<2>>>();
        a_record_touches_only_its_own_lane::<FirstOrderFixed<2, F64x<2>>>();
    }
}
