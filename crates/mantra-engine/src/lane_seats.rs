//! What the lane passes of every kernel share (issue #17): a subject's seat in a lane group, the
//! rows a lane's read-outs become, and the split of a group's seats between one lane pass and
//! the per-subject pass.
//!
//! A lane pass computes what the per-subject pass computes for each of its subjects, bit for
//! bit: the seeds are the per-subject pass's seeds, built per subject by the scalar functions and
//! gathered into lanes; the loop is `kernel_steps::lane_pass`, whose step is the scalar step; and
//! the rows are built by the function the scalar loops build them with. A subject a lane pass
//! cannot run, or whose lane meets a condition the scalar loop reports as an error, is run
//! through the per-subject pass, so its result or its error is that pass's by construction.

use crate::kernel_steps::{lane_pass, LaneKernel};
use crate::prepared::StreamColumns;
use crate::{dose_events, observation_class_prediction, Prediction};
use mantra_data::SubjectEvents;
use mantra_model::lanes::{JetAlgebra, LaneCarrier, LaneMask, LaneShape, Laned};
use mantra_model::{DualNumber, ExecutableModelPlan};
use mantra_types::Result;

/// One subject of a lane group: the plan with its covariates bound, its records, the random
/// effects the pass is taken at, and its index in the columns.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LaneSeat<'a> {
    pub model: &'a ExecutableModelPlan,
    pub subject: &'a SubjectEvents,
    pub eta: &'a [f64],
    pub column: usize,
}

/// One seat's pass, and whether a lane pass computed it (the per-subject pass did otherwise).
pub(crate) struct SeatPass<Rows> {
    pub rows: Result<Rows>,
    pub in_lane: bool,
}

/// What seeds one lane of a kernel: what the scalar loop holds before a subject's first record,
/// over the scalar carrier `C`. Its carriers can be listed and replaced as a whole, which is how
/// the seats of a lane pass are held to one shape ([`seed_shape`]) and gathered into lanes
/// ([`gather`]).
pub(crate) trait LaneSeed<C> {
    /// The seed over another carrier.
    type Over<U: JetAlgebra>;
    /// Every carrier the seed holds, in the order [`Self::with_carriers`] takes them.
    fn carriers(&self) -> Vec<&C>;
    /// The seed with its carriers replaced by `carriers`, which holds one for each of
    /// [`Self::carriers`] in that order. Everything that is not a carrier is copied.
    fn with_carriers<U: JetAlgebra>(&self, carriers: Vec<U>) -> Self::Over<U>;
}

/// How each carrier of a seed is stored. A lane carrier has one shape for all its lanes, so the
/// seats of a lane pass share this. Two subjects of one model can differ in it: a categorical
/// level, or a mixture class, can bind an individual parameter to a literal in one plan and to
/// a fixed effect in another, and a literal is not stored as a seeded parameter is.
pub(crate) fn seed_shape<C: DualNumber, S: LaneSeed<C>>(seed: &S) -> Vec<LaneShape> {
    seed.carriers()
        .into_iter()
        .map(DualNumber::lane_shape)
        .collect()
}

/// The seeds of a lane group as one seed over the lane carrier: lane `l` of every carrier is the
/// carrier of the seat [`seat_of`] names. `seeds` holds at most `L` seeds of one [`seed_shape`]
/// and one structure.
pub(crate) fn gather<const L: usize, C, S>(seeds: &[&S]) -> S::Over<C::Lanes>
where
    C: DualNumber + Laned<L>,
    S: LaneSeed<C>,
{
    let carriers: Vec<Vec<&C>> = seeds.iter().map(|seed| seed.carriers()).collect();
    let gathered = (0..carriers[0].len())
        .map(|entry| {
            <C::Lanes as LaneCarrier>::from_lanes(|lane| {
                carriers[seat_of(seeds.len(), lane)][entry].clone()
            })
        })
        .collect();
    seeds[0].with_carriers(gathered)
}

/// The carriers of `carriers` in order, for a [`LaneSeed::with_carriers`] to take one by one.
pub(crate) fn taking<U>(carriers: Vec<U>) -> impl FnMut() -> U {
    let mut carriers = carriers.into_iter();
    move || {
        carriers
            .next()
            .expect("one carrier for each the seed lists")
    }
}

/// `run` over the seats that have a seed of the first seeded seat's `shape`; a seat with no
/// seed, or one of another shape, has no rows.
pub(crate) fn run_seeded<S, Shape: PartialEq, Rows>(
    seats: &[&LaneSeat<'_>],
    seeds: &[Option<S>],
    shape: impl Fn(&S) -> Shape,
    run: impl FnOnce(&[&LaneSeat<'_>], &[&S]) -> Vec<Option<Rows>>,
) -> Vec<Option<Rows>> {
    let mut rows: Vec<Option<Rows>> = seats.iter().map(|_| None).collect();
    let Some(first) = seeds.iter().flatten().next().map(&shape) else {
        return rows;
    };
    let seeded: Vec<(usize, &S)> = seeds
        .iter()
        .enumerate()
        .filter_map(|(at, seed)| Some((at, seed.as_ref()?)))
        .filter(|(_, seed)| shape(seed) == first)
        .collect();
    let group: Vec<&LaneSeat<'_>> = seeded.iter().map(|&(at, _)| seats[at]).collect();
    let group_seeds: Vec<&S> = seeded.iter().map(|&(_, seed)| seed).collect();
    for (&(at, _), passed) in seeded.iter().zip(run(&group, &group_seeds)) {
        rows[at] = passed;
    }
    rows
}

/// The seat lane `lane` of a group of `seats` seats computes: its own, or, in a group with fewer
/// subjects than lanes, the last seat's again. What a spare lane computes is not read.
pub(crate) fn seat_of(seats: usize, lane: usize) -> usize {
    lane.min(seats - 1)
}

/// One lane pass of `L` lanes of `kernel`, which holds the seat [`seat_of`] names in each lane:
/// each seat's read-outs as `(stream index of the record, read-out)` in step order, or `None`
/// for a seat whose lane faulted. `seats` holds at most `L` subjects of one record count.
pub(crate) fn run_lanes<const L: usize, C, K>(
    columns: &StreamColumns,
    seats: &[&LaneSeat<'_>],
    kernel: K,
) -> Vec<Option<Vec<(usize, C)>>>
where
    C: DualNumber + Laned<L>,
    K: LaneKernel<C::Lanes> + Clone,
{
    let subjects: Vec<usize> = (0..L)
        .map(|lane| seats[seat_of(seats.len(), lane)].column)
        .collect();
    let mut rows: Vec<Vec<(usize, C)>> = seats.iter().map(|_| Vec::new()).collect();
    let (faulted, _) = lane_pass(
        columns,
        &subjects,
        kernel,
        |record, observing, ratio: &C::Lanes| {
            for (lane, rows) in rows.iter_mut().enumerate() {
                if observing.lane(lane) {
                    rows.push((record[lane], LaneCarrier::lane(ratio, lane)));
                }
            }
        },
    );
    rows.into_iter()
        .enumerate()
        .map(|(lane, rows)| (!faulted.lane(lane)).then_some(rows))
        .collect()
}

/// A lane's read-outs as the per-subject pass returns them: one row per observation-class
/// record, in step order, with the record data the per-subject pass attaches.
pub(crate) fn read_out<C: DualNumber, Row>(
    seat: &LaneSeat<'_>,
    rows: Vec<(usize, C)>,
    row: impl Fn(Prediction, C) -> Row,
) -> Result<Vec<Row>> {
    let stream = dose_events::lowered_events(seat.subject)?;
    let mut predictions: Vec<(Prediction, C)> = Vec::with_capacity(rows.len());
    for (record, ratio) in rows {
        let prediction = observation_class_prediction(
            seat.model,
            seat.subject,
            &stream.events[record],
            ratio.value(),
        )?
        .expect("a lane reads out at observation-class records");
        predictions.push((prediction, ratio));
    }
    crate::record_data::attach_record_data(
        seat.model,
        seat.subject,
        predictions.iter_mut().map(|(prediction, _)| prediction),
    )?;
    Ok(predictions
        .into_iter()
        .map(|(prediction, value)| row(prediction, value))
        .collect())
}

/// Every seat's pass from seeded seats: the seats `seeds` returns a seed for (a seat a lane pass
/// cannot run has none) go through one lane pass by `in_lanes`, which returns `None` for a
/// group it has no lane carrier for and for a seat whose lane it could not complete; every
/// other seat goes through `per_subject`. The seats of one lane pass share `shape`, the first
/// seeded seat's.
pub(crate) fn seats_in_lanes<Seeds, Shape: PartialEq, Rows>(
    seats: &[LaneSeat<'_>],
    seeds: impl Fn(&LaneSeat<'_>) -> Option<Seeds>,
    shape: impl Fn(&Seeds) -> Shape,
    in_lanes: impl FnOnce(&[&LaneSeat<'_>], &[&Seeds]) -> Option<Vec<Option<Result<Rows>>>>,
    per_subject: impl Fn(&LaneSeat<'_>) -> Result<Rows>,
) -> Vec<SeatPass<Rows>> {
    let mut results: Vec<Option<Result<Rows>>> = seats.iter().map(|_| None).collect();
    let mut laned: Vec<(usize, Seeds)> = Vec::new();
    for (seat, at) in seats.iter().zip(0..) {
        laned.extend(seeds(seat).map(|seed| (at, seed)));
    }
    // One width and one kernel shape per group: seats of one plan and one seeding have both.
    if let Some(first) = laned.first().map(|(_, seed)| shape(seed)) {
        laned.retain(|(_, seed)| shape(seed) == first);
        let group: Vec<&LaneSeat<'_>> = laned.iter().map(|&(at, _)| &seats[at]).collect();
        let group_seeds: Vec<&Seeds> = laned.iter().map(|(_, seed)| seed).collect();
        let passed = in_lanes(&group, &group_seeds);
        for (&(at, _), result) in laned.iter().zip(passed.into_iter().flatten()) {
            results[at] = result;
        }
    }
    results
        .into_iter()
        .zip(seats)
        .map(|(result, seat)| SeatPass {
            in_lane: result.is_some(),
            rows: result.unwrap_or_else(|| per_subject(seat)),
        })
        .collect()
}

/// What the lane tests of every kernel hold a lane pass to: the scalar passes, row for row.
#[cfg(test)]
pub(crate) mod conformance {
    use super::{LaneSeat, SeatPass};
    use crate::carrier::{SecondOrderPrediction, FIRST_ORDER_FIXED_MAX, SECOND_ORDER_FIXED_MAX};
    use crate::first_order_lanes::{self, FirstOrderRow};
    use crate::prepared::{PreparedPopulation, RecordKind, StreamColumns};
    use crate::second_order_pass::SecondOrderSeeding;
    use crate::{
        simulate_subject_with_joint_derivatives_through_order_directed,
        PredictionJointHigherOrderSensitivity,
    };
    use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord};
    use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy};
    use mantra_types::{Result, SubjectId};
    use std::collections::BTreeSet;

    /// The order, grading and direction column of a fourth-order pass.
    pub(crate) type HigherOrder<'a> = (u8, GradingPolicy, Option<&'a [f64]>);
    type HigherOrderRows = Vec<PredictionJointHigherOrderSensitivity>;

    /// A kernel's passes as a test calls them: the scalar second-order pass, and its lane passes
    /// at a lane count of 1, 2, 4 or 8.
    #[allow(clippy::type_complexity)]
    pub(crate) struct Passes<'a> {
        pub second_order:
            &'a dyn Fn(&LaneSeat<'_>, SecondOrderSeeding<'_>) -> Result<Vec<SecondOrderPrediction>>,
        pub second_order_in_lanes: &'a dyn Fn(
            usize,
            &StreamColumns,
            &[LaneSeat<'_>],
            SecondOrderSeeding<'_>,
        ) -> Vec<SeatPass<Vec<SecondOrderPrediction>>>,
        pub higher_order_in_lanes: &'a dyn Fn(
            usize,
            &StreamColumns,
            &[LaneSeat<'_>],
            HigherOrder<'_>,
            &dyn Fn(&LaneSeat<'_>) -> Result<HigherOrderRows>,
        ) -> Vec<SeatPass<HigherOrderRows>>,
        /// The first-order lane pass (issue #362), with the per-subject pass as its fallback.
        pub first_order_in_lanes: &'a dyn Fn(
            usize,
            &StreamColumns,
            &[LaneSeat<'_>],
            &dyn Fn(&LaneSeat<'_>) -> Result<Vec<FirstOrderRow>>,
        ) -> Vec<SeatPass<Vec<FirstOrderRow>>>,
    }

    /// `function::<L>(arguments)` for the lane count `lanes` holds at run time.
    macro_rules! at_lane_count {
        ($lanes:expr, $($function:ident)::+, ($($argument:expr),* $(,)?)) => {
            match $lanes {
                1 => $($function)::+::<1>($($argument),*),
                2 => $($function)::+::<2>($($argument),*),
                4 => $($function)::+::<4>($($argument),*),
                8 => $($function)::+::<8>($($argument),*),
                other => panic!("no lane pass of {other} lanes"),
            }
        };
    }
    pub(crate) use at_lane_count;

    pub(crate) type Rows = Vec<(f64, Option<i32>, EventKind)>;

    /// A NaN is one value: its sign and payload are not a property of the computation.
    fn bits(value: f64) -> u64 {
        if value.is_nan() {
            f64::NAN.to_bits()
        } else {
            value.to_bits()
        }
    }

    fn shown(result: &Result<Vec<SecondOrderPrediction>>) -> Vec<String> {
        match result {
            Err(error) => vec![format!("error: {error}")],
            Ok(rows) => rows
                .iter()
                .map(|row| {
                    let entries: Vec<u64> = std::iter::once(row.prediction.prediction)
                        .chain(row.gradient.iter().copied())
                        .chain(row.hessian.iter().flatten().copied())
                        .map(bits)
                        .collect();
                    format!("{:?} {entries:?}", row.prediction)
                })
                .collect(),
        }
    }

    fn shown_first(result: &Result<Vec<FirstOrderRow>>) -> Vec<String> {
        match result {
            Err(error) => vec![format!("error: {error}")],
            Ok(rows) => rows
                .iter()
                .map(|(prediction, gradient)| {
                    let entries: Vec<u64> = std::iter::once(prediction.prediction)
                        .chain(gradient.iter().copied())
                        .map(bits)
                        .collect();
                    format!("{prediction:?} {entries:?}")
                })
                .collect(),
        }
    }

    fn shown_higher(result: &Result<Vec<PredictionJointHigherOrderSensitivity>>) -> Vec<String> {
        match result {
            Err(error) => vec![format!("error: {error}")],
            Ok(rows) => rows
                .iter()
                .map(|row| {
                    let dual = &row.dual;
                    let entries: Vec<u64> = std::iter::once(dual.value)
                        .chain(dual.d1.iter().copied())
                        .chain(dual.d2.as_flat_slice().iter().copied())
                        .chain(dual.d3.as_packed_slice().iter().copied())
                        .chain(dual.d4.as_packed_slice().iter().copied())
                        .map(bits)
                        .collect();
                    format!(
                        "{:?} order {} {:?} {:?} {entries:?}",
                        row.prediction,
                        dual.max_order,
                        dual.d3.grading(),
                        dual.d4.grading()
                    )
                })
                .collect(),
        }
    }

    /// The lane passes of `plan` over `subjects` against the scalar passes, second order in both
    /// coordinates and fourth order as the closures ask for it, at 1, 2, 4 and 8 lanes.
    /// `in_lane` says which subjects a lane pass computes; `error` names the one whose stream is
    /// an error in the scalar loop and a word of that error.
    pub(crate) fn conforms(
        name: &str,
        plan: &ExecutableModelPlan,
        subjects: &[(&str, Rows)],
        in_lane: &[bool],
        error: (usize, &str),
        passes: &Passes<'_>,
    ) {
        let mut records = Vec::new();
        for (subject, rows) in subjects {
            for (time, order, event) in rows {
                records.push(EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId((*subject).into()),
                    time: *time,
                    order: *order,
                    source_row: records.len(),
                    event: event.clone(),
                });
            }
        }
        let population = compile_events(&records).unwrap();
        // The names sort in the order the cases are listed, so the population keeps it.
        for (subject, (listed, _)) in population.subjects.iter().zip(subjects) {
            assert_eq!(subject.subject.0, *listed, "{name}");
        }
        let etas: Vec<Vec<f64>> = (0..population.subjects.len())
            .map(|i| {
                (0..plan.eta_dimension())
                    .map(|k| 0.1 - 0.05 * i as f64 + 0.02 * k as f64)
                    .collect()
            })
            .collect();
        let prepared = PreparedPopulation::new(&population.subjects);
        let columns = prepared.lowered_columns().unwrap();
        let steps = columns.rows(0).len();
        for (subject, (listed, _)) in subjects.iter().enumerate() {
            assert_eq!(columns.rows(subject).len(), steps, "{name}: {listed}");
        }
        // Control: the lanes do not share control flow. At some step the subjects hold more than
        // two kinds of record between them, and at some step one has not moved in time while
        // another has.
        let at = |subject: usize, step: usize| {
            let first = columns.rows(subject).start;
            first + columns.step_order[first + step] as usize
        };
        assert!(
            (0..steps).any(|step| {
                let kinds: BTreeSet<RecordKind> = (0..columns.subjects())
                    .map(|subject| columns.kind[at(subject, step)])
                    .collect();
                kinds.len() > 2
            }),
            "{name}"
        );
        assert!(
            (1..steps).any(|step| {
                let still: BTreeSet<bool> = (0..columns.subjects())
                    .map(|s| columns.time[at(s, step)] == columns.time[at(s, step - 1)])
                    .collect();
                still.len() == 2
            }),
            "{name}"
        );

        let seats: Vec<LaneSeat<'_>> = population
            .subjects
            .iter()
            .zip(&etas)
            .enumerate()
            .map(|(column, (subject, eta))| LaneSeat {
                model: plan,
                subject,
                eta,
                column,
            })
            .collect();

        for seeding in [SecondOrderSeeding::Eta, SecondOrderSeeding::Joint] {
            let scalar: Vec<Vec<String>> = seats
                .iter()
                .map(|seat| shown(&(passes.second_order)(seat, seeding)))
                .collect();
            // Controls on the reference: the error and the rows are what the cases were built
            // for, and no two subjects have the same rows.
            assert!(
                scalar[error.0][0].contains(error.1),
                "{name}: {:?}",
                scalar[error.0]
            );
            for (rows, (listed, _)) in scalar.iter().zip(subjects) {
                assert!(
                    rows.len() > 1 || rows[0].starts_with("error"),
                    "{name}: {listed}"
                );
            }
            let distinct: BTreeSet<&Vec<String>> = scalar.iter().collect();
            assert_eq!(distinct.len(), scalar.len(), "{name}");
            // A pass wider than the widest fixed-width carrier has no lane carrier.
            let width = match seeding {
                SecondOrderSeeding::Eta => plan.eta_dimension(),
                _ => plan.fixed_parameter_ids.len() + plan.eta_dimension(),
            };
            let expected: Vec<bool> = in_lane
                .iter()
                .map(|&laned| laned && width <= SECOND_ORDER_FIXED_MAX)
                .collect();

            for lanes in [1, 2, 4, 8] {
                let laned: Vec<_> = seats
                    .chunks(lanes)
                    .flat_map(|group| {
                        (passes.second_order_in_lanes)(lanes, &columns, group, seeding)
                    })
                    .collect();
                assert_eq!(
                    laned.iter().map(|pass| pass.in_lane).collect::<Vec<_>>(),
                    expected,
                    "{name}: {seeding:?}, {lanes} lanes"
                );
                for ((laned, scalar), (listed, _)) in laned.iter().zip(&scalar).zip(subjects) {
                    assert_eq!(
                        &shown(&laned.rows),
                        scalar,
                        "{name}, {listed}: {seeding:?}, {lanes} lanes"
                    );
                }
            }
        }

        // The first-order pass in the joint coordinate (issue #362): a pass wider than the widest
        // fixed-width first-order carrier has no lane carrier.
        let per_subject = |seat: &LaneSeat<'_>| {
            first_order_lanes::per_subject(seat, GenericOdeSolverPolicy::default())
        };
        let scalar: Vec<Vec<String>> = seats
            .iter()
            .map(|seat| shown_first(&per_subject(seat)))
            .collect();
        assert!(scalar[error.0][0].contains(error.1), "{name}: first order");
        let distinct: BTreeSet<&Vec<String>> = scalar.iter().collect();
        assert_eq!(distinct.len(), scalar.len(), "{name}: first order");
        let width = plan.fixed_parameter_ids.len() + plan.eta_dimension();
        let expected: Vec<bool> = in_lane
            .iter()
            .map(|&laned| laned && width <= FIRST_ORDER_FIXED_MAX)
            .collect();
        for lanes in [1, 2, 4, 8] {
            let laned: Vec<_> = seats
                .chunks(lanes)
                .flat_map(|group| {
                    (passes.first_order_in_lanes)(lanes, &columns, group, &per_subject)
                })
                .collect();
            assert_eq!(
                laned.iter().map(|pass| pass.in_lane).collect::<Vec<_>>(),
                expected,
                "{name}: first order, {lanes} lanes"
            );
            for ((laned, scalar), (listed, _)) in laned.iter().zip(&scalar).zip(subjects) {
                assert_eq!(
                    &shown_first(&laned.rows),
                    scalar,
                    "{name}, {listed}: first order, {lanes} lanes"
                );
            }
        }

        let direction: Vec<f64> = (0..plan.fixed_parameter_ids.len())
            .map(|i| 0.3 - 0.2 * i as f64)
            .collect();
        for (max_order, policy, direction) in [
            (4, GradingPolicy::Hessian, None),
            (4, GradingPolicy::Dense, None),
            (3, GradingPolicy::Gradient, None),
            (4, GradingPolicy::HessianVector, Some(direction.as_slice())),
        ] {
            let per_subject = |seat: &LaneSeat<'_>| {
                simulate_subject_with_joint_derivatives_through_order_directed(
                    seat.model,
                    seat.subject,
                    seat.eta,
                    max_order,
                    policy,
                    direction,
                    GenericOdeSolverPolicy::default(),
                )
            };
            let scalar: Vec<Vec<String>> = seats
                .iter()
                .map(|seat| shown_higher(&per_subject(seat)))
                .collect();
            assert!(scalar[error.0][0].contains(error.1), "{name}");
            let distinct: BTreeSet<&Vec<String>> = scalar.iter().collect();
            assert_eq!(distinct.len(), scalar.len(), "{name}");
            for lanes in [1, 2, 4, 8] {
                let laned: Vec<_> = seats
                    .chunks(lanes)
                    .flat_map(|group| {
                        (passes.higher_order_in_lanes)(
                            lanes,
                            &columns,
                            group,
                            (max_order, policy, direction),
                            &per_subject,
                        )
                    })
                    .collect();
                assert_eq!(
                    laned.iter().map(|pass| pass.in_lane).collect::<Vec<_>>(),
                    in_lane,
                    "{name}: order {max_order}, {policy:?}, {lanes} lanes"
                );
                for ((laned, scalar), (listed, _)) in laned.iter().zip(&scalar).zip(subjects) {
                    assert_eq!(
                        &shown_higher(&laned.rows),
                        scalar,
                        "{name}, {listed}: order {max_order}, {policy:?}, {lanes} lanes"
                    );
                }
            }
        }
    }

    pub(crate) fn observation(value: f64) -> EventKind {
        EventKind::Observation { value }
    }

    pub(crate) fn start(rate: f64, administration: DoseAdministration) -> EventKind {
        EventKind::InfusionStart {
            rate,
            administration,
        }
    }

    pub(crate) fn stop(rate: f64, administration: DoseAdministration) -> EventKind {
        EventKind::InfusionStop {
            rate,
            administration,
        }
    }

    pub(crate) fn dose_over(
        administration: DoseAdministration,
        amount: f64,
        duration: f64,
    ) -> EventKind {
        EventKind::Dose {
            administration,
            amount: Some(amount),
            rate: None,
            duration: Some(duration),
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        }
    }
}
