//! The `one_compartment_linear` kernel pass of several subjects at once, one subject per lane
//! (issue #17).
//!
//! A lane pass computes what the per-subject pass computes for each of its subjects, bit for
//! bit: the seeds are the per-subject pass's seeds, built per subject by the scalar functions and
//! gathered into lanes; the loop is `kernel_steps::one_compartment::lane_pass`, whose step is the
//! scalar step; and the rows are built by the function the scalar loop builds them with. A
//! subject a lane pass cannot run, or whose lane meets a condition the scalar loop reports as an
//! error, is run through the per-subject pass, so its result or its error is that pass's by
//! construction.
//!
//! The pass is the same whatever the order of its carrier: [`run`] takes the seeds as scalar
//! carriers of any kind that has a lane form. The second-order pass seeds it in
//! `second_order_pass::lanes`, the fourth-order pass in [`higher_order`].
//!
//! `JetAlgebra` is named by path here and not imported (see `mantra_model::lanes`).

use crate::kernel_steps::one_compartment::{
    lane_executable, lane_pass, Amounts, OneCompartmentRates,
};
use crate::prepared::{RecordKind, StreamColumns};
use crate::{
    dose_events, dose_route, initial_state, observation_class_prediction, Prediction,
    PredictionJointHigherOrderSensitivity,
};
use mantra_data::SubjectEvents;
use mantra_model::lanes::{LaneCarrier, LaneMask, Laned};
use mantra_model::{
    CompiledComponent, DualNumber, ExecutableModelPlan, GradingPolicy, HigherOrderDual,
};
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

/// Whether a lane pass can run `subject`'s `one_compartment_linear` stream under `model`: the
/// plan's parameters hold over the whole stream (no series-backed covariate), every dose is
/// lowered before execution, and every record is one the lane loop executes and the plan's route
/// table admits. Anything else is the scalar loop's, including every stream it reports an error
/// for.
pub(crate) fn one_compartment_lane_eligible(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> bool {
    if !matches!(model.kernel, CompiledComponent::OneCompartmentLinear(_))
        || !model.series_backed_covariates.is_empty()
        || !model.series_backed_categorical_covariates.is_empty()
        || !model.has_covariate_occurred_series.is_empty()
        || dose_events::resolves_doses_at_execution(model)
    {
        return false;
    }
    let table = model.kernel.route_table();
    dose_events::lowered_events(subject).is_ok_and(|stream| {
        stream.events.iter().all(|record| {
            lane_executable(RecordKind::of(&record.event))
                && dose_route::admit_event(&table, &record.event).is_ok()
        })
    })
}

/// What seeds one lane: the per-subject pass's own seeds for that subject, over the scalar
/// carrier `C`.
pub(crate) struct LaneSeeds<C> {
    pub clearance: C,
    pub volume: C,
    pub absorption_rate: Option<C>,
    pub central: C,
    pub gut: C,
}

impl<C: DualNumber> LaneSeeds<C> {
    /// The seeds from a kernel's individual values and declared initial amounts.
    pub(crate) fn new(
        (clearance, volume, absorption_rate): (C, C, Option<C>),
        initial: &[Option<C>],
    ) -> Self {
        let dimension = clearance.dimension();
        Self {
            central: initial_state::amount_or_zero(initial, 0, dimension),
            gut: initial_state::amount_or_zero(initial, 1, dimension),
            clearance,
            volume,
            absorption_rate,
        }
    }

    /// What a group must share: the width of the pass and whether the kernel has a depot.
    pub(crate) fn shape(&self) -> (usize, bool) {
        (self.clearance.dimension(), self.absorption_rate.is_some())
    }
}

/// One lane pass of `L` lanes over the lane form of `C`: each seat's read-outs as
/// `(stream index of the record, central / v)` in step order, or `None` for a seat whose lane
/// faulted. `seats` and `seeds` hold at most `L` subjects of one record count and one
/// [`LaneSeeds::shape`].
pub(crate) fn run<const L: usize, C>(
    columns: &StreamColumns,
    seats: &[&LaneSeat<'_>],
    seeds: &[&LaneSeeds<C>],
) -> Vec<Option<Vec<(usize, C)>>>
where
    C: DualNumber + Laned<L>,
{
    // A group with fewer subjects than lanes repeats its last subject in the spare lanes; what
    // those lanes compute is not read.
    let seat_of = |lane: usize| lane.min(seats.len() - 1);
    let gather = |entry: &dyn Fn(&LaneSeeds<C>) -> C| {
        <C::Lanes as LaneCarrier>::from_lanes(|lane| entry(seeds[seat_of(lane)]))
    };
    let dimension = seeds[0].clearance.dimension();
    let rates = OneCompartmentRates::new((
        gather(&|seed| seed.clearance.clone()),
        gather(&|seed| seed.volume.clone()),
        seeds[0].absorption_rate.is_some().then(|| {
            gather(&|seed| {
                seed.absorption_rate
                    .clone()
                    .expect("one kernel shape per group")
            })
        }),
    ));
    let amounts = Amounts {
        central: gather(&|seed| seed.central.clone()),
        gut: gather(&|seed| seed.gut.clone()),
        infusion_rate: <C::Lanes as mantra_model::lanes::JetAlgebra>::constant(0.0, dimension),
    };
    let subjects: Vec<usize> = (0..L).map(|lane| seats[seat_of(lane)].column).collect();
    let mut rows: Vec<Vec<(usize, C)>> = seats.iter().map(|_| Vec::new()).collect();
    let (faulted, _) = lane_pass(
        columns,
        &subjects,
        &rates,
        amounts,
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

/// Every seat's pass from `seeded` seats: the seats `seeds` returns seeds for go through lane
/// passes of `L` lanes by `in_lanes` (which returns `None` for a group it has no lane carrier
/// for), every other seat, and every seat a lane pass does not return rows for, through
/// `per_subject`.
pub(crate) fn seats_in_lanes<C: DualNumber, Rows>(
    seats: &[LaneSeat<'_>],
    seeds: impl Fn(&LaneSeat<'_>) -> Option<LaneSeeds<C>>,
    in_lanes: impl FnOnce(&[&LaneSeat<'_>], &[&LaneSeeds<C>]) -> Option<Vec<Option<Result<Rows>>>>,
    per_subject: impl Fn(&LaneSeat<'_>) -> Result<Rows>,
) -> Vec<SeatPass<Rows>> {
    let mut results: Vec<Option<Result<Rows>>> = seats.iter().map(|_| None).collect();
    let mut laned: Vec<(usize, LaneSeeds<C>)> = Vec::new();
    for (seat, at) in seats.iter().zip(0..) {
        if one_compartment_lane_eligible(seat.model, seat.subject) {
            laned.extend(seeds(seat).map(|seed| (at, seed)));
        }
    }
    // One width and one kernel shape per group: seats of one plan and one seeding have both.
    if let Some(first) = laned.first().map(|(_, seed)| seed.shape()) {
        laned.retain(|(_, seed)| seed.shape() == first);
        let group: Vec<&LaneSeat<'_>> = laned.iter().map(|&(at, _)| &seats[at]).collect();
        let group_seeds: Vec<&LaneSeeds<C>> = laned.iter().map(|(_, seed)| seed).collect();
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

/// The fourth-order (or third-order) joint pass of every seat, the seats that can share a lane
/// pass of `L` lanes run in one. `seats` holds at most `L` subjects, all with the same number of
/// lowered records. Each seat's rows are what the kernel's own
/// `simulate_subject_with_joint_derivatives_through_order_directed` returns for it.
pub(crate) fn higher_order<const L: usize>(
    columns: &StreamColumns,
    seats: &[LaneSeat<'_>],
    max_order: u8,
    policy: GradingPolicy,
    fixed_direction: Option<&[f64]>,
    per_subject: impl Fn(&LaneSeat<'_>) -> Result<Vec<PredictionJointHigherOrderSensitivity>>,
) -> Vec<SeatPass<Vec<PredictionJointHigherOrderSensitivity>>> {
    assert!(seats.len() <= L, "at most one subject per lane");
    let seeding = mantra_model::JointJetSeeding {
        policy,
        fixed_direction,
        max_order,
    };
    // As the per-subject pass seeds: a third-order pass drops the fourth-order tensor.
    let truncate = move |value: HigherOrderDual| {
        if max_order == 3 {
            value.truncate_to_third_order()
        } else {
            value
        }
    };
    // A seed the scalar functions report an error for, or a dose context, is the per-subject
    // pass's.
    let seeds = |seat: &LaneSeat<'_>| {
        let individual = seat
            .model
            .joint_higher_order_individual_values_seeded(seat.eta, &seeding)
            .ok()?;
        let initial: Vec<Option<HigherOrderDual>> = initial_state::joint_higher_order(
            seat.model,
            seat.eta,
            max_order,
            policy,
            fixed_direction,
        )
        .ok()?
        .into_iter()
        .map(|amount| amount.map(truncate))
        .collect();
        if dose_events::styles::joint_higher_order(
            seat.model,
            seat.eta,
            max_order,
            policy,
            fixed_direction,
        )
        .is_some()
        {
            return None;
        }
        Some(LaneSeeds::new(
            (
                truncate(individual.clearance),
                truncate(individual.volume),
                individual.absorption_rate.map(truncate),
            ),
            &initial,
        ))
    };
    seats_in_lanes(
        seats,
        seeds,
        |group, group_seeds| {
            Some(
                run::<L, HigherOrderDual>(columns, group, group_seeds)
                    .into_iter()
                    .zip(group)
                    .map(|(rows, seat)| {
                        rows.map(|rows| {
                            read_out(seat, rows, |prediction, dual| {
                                PredictionJointHigherOrderSensitivity { prediction, dual }
                            })
                        })
                    })
                    .collect(),
            )
        },
        per_subject,
    )
}
