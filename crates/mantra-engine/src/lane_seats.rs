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
use mantra_model::lanes::{LaneCarrier, LaneMask, Laned};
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
    K: LaneKernel<C::Lanes>,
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
