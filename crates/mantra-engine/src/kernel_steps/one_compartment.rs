//! The one-compartment step.

use mantra_model::lanes::{branch, branch_on, JetAlgebra, LaneMask, LaneScalar, MaskOf};

use super::{one_minus_exp_neg_over, Elapsed};
use crate::prepared::{RecordKind, StreamColumns};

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
/// `the_step_gives_the_bits_of_the_step_that_computed_every_term` holds the whole step to the
/// one that computed both, on every carrier.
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
    let zero = T::Scalar::splat(0.0);
    let k = &rates.k;
    let exp_k = elapsed.decay(k);
    let decayed = central.multiply(&exp_k);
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
                    let one = T::constant(1.0, k.dimension());
                    decayed.add_owned(
                        &infusion_rate
                            .divide(k)
                            .multiply_owned(&one.subtract(&exp_k)),
                    )
                },
                |decayed| decayed.add_owned(&elapsed.times(infusion_rate)),
            )
        },
    );
    let (Some(ka), Some(ka_minus_k)) = (&rates.ka, &rates.ka_minus_k) else {
        keep_where_still(still, central, with_infusion.add_positive_zero_owned());
        return;
    };
    let exp_ka = elapsed.decay(ka);
    let scaled_rate_difference = elapsed.times(ka_minus_k);
    let near_equal_rates = scaled_rate_difference
        .value()
        .abs()
        .at_most(T::Scalar::splat(1e-4));
    let absorption = branch(
        near_equal_rates,
        || {
            elapsed
                .times_owned(ka.multiply(gut).multiply_owned(&exp_k))
                .multiply_owned(&one_minus_exp_neg_over(&scaled_rate_difference))
        },
        || {
            // Preserve the established analytical evaluation order away from the cancellation
            // boundary; forward arithmetic still differentiates this expression exactly.
            ka.multiply(gut)
                .multiply_owned(&exp_k.subtract(&exp_ka))
                .divide_owned(ka_minus_k)
        },
    );
    let advanced_gut = gut.multiply(&exp_ka);
    keep_where_still(still, central, with_infusion.add_owned(&absorption));
    keep_where_still(still, gut, advanced_gut);
}

/// `*amount = advanced`, except in a lane whose interval was an exactly-known zero. A scalar
/// caller never reaches this with such a lane (the step has returned), so it is the assignment.
fn keep_where_still<T: JetAlgebra>(still: MaskOf<T>, amount: &mut T, advanced: T) {
    *amount = if still.any() {
        T::select(still, amount, &advanced)
    } else {
        advanced
    };
}

/// The amounts of one or several one-compartment states.
#[derive(Debug, Clone)]
pub(crate) struct Amounts<T: JetAlgebra> {
    pub central: T,
    pub gut: T,
    pub infusion_rate: T,
}

/// Whether a lane pass can execute a record of this kind. Anything else (a reset, a dose resolved
/// at execution, an analysis probe) keeps its subject on the scalar loop.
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

fn is_observation_class(kind: RecordKind) -> bool {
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

/// Steps one subject per lane through its lowered stream, read from `columns`.
///
/// `subjects` names the subject of each lane; all have the same number of records, each of a kind
/// [`lane_executable`] accepts. Step `s` takes, in every lane, the record its subject's scheduler
/// steps to `s`-th: the lanes share the trip count and nothing else, so a step may be a dose in
/// one lane and an observation in another, and each lane keeps what its own record does.
///
/// `read_out` receives every step at which some lane reads an observation-class record: the
/// stream index of each lane's record, the lanes that read out, and `central / v`.
///
/// Returns the lanes that met a condition the scalar loop reports as an error (records out of
/// time order, an infusion stopped at more than its running rate), and the amounts every lane
/// ends with. What a faulted lane holds is not a result: its subject is to be run through the
/// scalar loop, which reports the error.
///
/// Each lane performs the scalar loop's operations on its own numbers in the scalar order: the
/// step is the scalar step (`advance`), a dose adds the constant the scalar loop adds, and a lane
/// a record does not touch is selected, never added a zero (which would turn a `-0.0` into
/// `+0.0`).
pub(crate) fn lane_pass<T: JetAlgebra>(
    columns: &StreamColumns,
    subjects: &[usize],
    rates: &OneCompartmentRates<T>,
    mut amounts: Amounts<T>,
    mut read_out: impl FnMut(&[usize], MaskOf<T>, &T),
) -> (MaskOf<T>, Amounts<T>) {
    let lanes = T::Scalar::LANES;
    assert_eq!(subjects.len(), lanes, "one subject per lane");
    let first: Vec<usize> = subjects.iter().map(|&s| columns.rows(s).start).collect();
    let steps = columns.rows(subjects[0]).len();
    assert!(
        subjects.iter().all(|&s| columns.rows(s).len() == steps),
        "the subjects of a lane group have one record count"
    );
    let dimension = amounts.central.dimension();
    let mut time = T::Scalar::splat(0.0);
    let mut faulted = MaskOf::<T>::splat(false);
    let mut record = vec![0usize; lanes];
    let mut row = vec![0usize; lanes];
    let mut kind = vec![RecordKind::Observation; lanes];
    for step in 0..steps {
        for lane in 0..lanes {
            record[lane] = columns.step_order[first[lane] + step] as usize;
            row[lane] = first[lane] + record[lane];
            kind[lane] = columns.kind[row[lane]];
        }
        let target = T::Scalar::from_lanes(|lane| columns.time[row[lane]]);
        let elapsed = target - time;
        faulted = faulted.or(elapsed.less_than(T::Scalar::splat(0.0)));
        advance(
            &mut amounts.central,
            &mut amounts.gut,
            &amounts.infusion_rate,
            &Elapsed::Fixed(elapsed),
            rates,
        );
        // As the scalar loop: a lane that has not moved keeps the time it holds.
        time = T::Scalar::select(elapsed.equals(T::Scalar::splat(0.0)), time, target);

        let lanes_of = |wanted: RecordKind| MaskOf::<T>::from_lanes(|lane| kind[lane] == wanted);
        let number = || T::Scalar::from_lanes(|lane| columns.value[row[lane]]);

        let bolus = lanes_of(RecordKind::BolusDose);
        if bolus.any() {
            let dosed = amounts.central.add(&T::from_value(number(), dimension));
            assign_where(bolus, &mut amounts.central, dosed);
        }
        let extravascular = lanes_of(RecordKind::ExtravascularDose);
        if extravascular.any() {
            let dosed = amounts.gut.add(&T::from_value(number(), dimension));
            assign_where(extravascular, &mut amounts.gut, dosed);
        }
        let start = lanes_of(RecordKind::InfusionStart);
        if start.any() {
            let running = amounts
                .infusion_rate
                .add(&T::from_value(number(), dimension));
            assign_where(start, &mut amounts.infusion_rate, running);
        }
        let stop = lanes_of(RecordKind::InfusionStop);
        if stop.any() {
            let (running, rate) = (amounts.infusion_rate.value(), number());
            faulted = faulted.or(stop.and(MaskOf::<T>::from_lanes(|lane| {
                running.lane(lane) + 1e-12 < rate.lane(lane)
            })));
            let remaining = T::from_value(
                T::Scalar::from_lanes(|lane| (running.lane(lane) - rate.lane(lane)).max(0.0)),
                dimension,
            );
            assign_where(stop, &mut amounts.infusion_rate, remaining);
        }
        let observing = MaskOf::<T>::from_lanes(|lane| is_observation_class(kind[lane]));
        if observing.any() {
            read_out(&record, observing, &amounts.central.divide(&rates.v));
        }
        faulted = faulted.or(MaskOf::<T>::from_lanes(|lane| !lane_executable(kind[lane])));
    }
    (faulted, amounts)
}

/// `*target = value` in the lanes of `mask`; the others keep what they hold.
fn assign_where<T: JetAlgebra>(mask: MaskOf<T>, target: &mut T, value: T) {
    *target = if mask.all() {
        value
    } else {
        T::select(mask, &value, target)
    };
}

#[cfg(test)]
mod tests {
    //! Lanes do not touch each other, down to the sign of a zero.
    //!
    //! A whole pass seldom holds a `-0.0`, so a lane kernel that added a zero where it should
    //! have left a lane alone would pass a comparison of whole passes. These tests put `-0.0` in
    //! every entry of a lane's amounts and hold the lane to the bits it started with.
    use super::*;
    use crate::prepared::PreparedPopulation;
    use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord};
    use mantra_model::lanes::{F64x, LaneCarrier};
    use mantra_model::{FirstOrderFixed, SecondOrderFixed};
    use mantra_types::SubjectId;

    /// A carrier of two lanes a test can fill entry by entry and read back.
    trait TwoLanes: LaneCarrier<Scalar = F64x<2>> + Copy {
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

    fn pair<C: TwoLanes>(lane0: C::One, lane1: C::One) -> C {
        C::from_lanes(move |lane| {
            if lane == 0 {
                lane0.clone()
            } else {
                lane1.clone()
            }
        })
    }

    /// Rates with a depot, the same in both lanes.
    fn rates<C: TwoLanes>() -> OneCompartmentRates<C> {
        let same = |value: f64| pair::<C>(C::filled(value, 0.25), C::filled(value, 0.25));
        OneCompartmentRates::new((same(2.0), same(10.0), Some(same(1.5))))
    }

    /// Amounts that are `-0.0` in every entry: what any added zero would turn into `+0.0`.
    fn negative_zero<C: TwoLanes>() -> C::One {
        C::filled(-0.0, -0.0)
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

    fn record(subject: &str, row: usize, order: i32, event: EventKind) -> EventRecord {
        EventRecord {
            endpoint: None,
            subject: SubjectId(subject.into()),
            time: 0.0,
            order: Some(order),
            source_row: row,
            event,
        }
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
