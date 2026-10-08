//! The second-order pass of several subjects at once, one subject per lane (issue #17).
//!
//! A lane pass computes what the scalar pass computes for each of its subjects, bit for bit: the
//! seeds are the scalar pass's seeds, built per subject by the scalar functions and gathered
//! into lanes; the loop is `kernel_steps::one_compartment::lane_pass`, whose step is the scalar
//! step; and the rows are built by the function the scalar loop builds them with. A subject a
//! lane pass cannot run, or whose lane meets a condition the scalar loop reports as an error, is
//! run through the scalar pass, so its result or its error is the scalar one by construction.
//!
//! `JetAlgebra` is named by path here and not imported (see `mantra_model::lanes`).

use super::{one_compartment, SecondOrderSeeding};
use crate::carrier::{
    reported, with_fixed_second_order_width, CarrierChoice, SecondOrderCarrier,
    SecondOrderPrediction,
};
use crate::kernel_steps::one_compartment::{
    lane_executable, lane_pass, Amounts, OneCompartmentRates,
};
use crate::prepared::{RecordKind, StreamColumns};
use crate::{dose_events, dose_route, initial_state, observation_class_prediction, Prediction};
use mantra_data::SubjectEvents;
use mantra_model::lanes::{LaneCarrier, LaneMask, Laned};
use mantra_model::{CompiledComponent, DualNumber, ExecutableModelPlan, SecondOrderDual};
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

/// What seeds one lane: the scalar pass's own seeds for that subject.
struct Seeds {
    clearance: SecondOrderDual,
    volume: SecondOrderDual,
    absorption_rate: Option<SecondOrderDual>,
    central: SecondOrderDual,
    gut: SecondOrderDual,
}

/// The seeds of `seat`, or `None` where the scalar pass must run it: a seed the scalar functions
/// report an error for (the scalar pass reports it), or a dose context.
fn seeds(seat: &LaneSeat<'_>, seeding: SecondOrderSeeding<'_>) -> Option<Seeds> {
    let values = seeding.one_compartment_values(seat.model, seat.eta).ok()?;
    let initial = seeding.initial(seat.model, seat.eta).ok()?;
    if seeding.dose_context(seat.model, seat.eta).is_some() {
        return None;
    }
    let dimension = values.clearance.dimension();
    Some(Seeds {
        central: initial_state::amount_or_zero(&initial, 0, dimension),
        gut: initial_state::amount_or_zero(&initial, 1, dimension),
        clearance: values.clearance,
        volume: values.volume,
        absorption_rate: values.absorption_rate,
    })
}

/// One seat's pass, and whether a lane pass computed it (the scalar pass did otherwise).
pub(crate) struct SeatPass {
    pub rows: Result<Vec<SecondOrderPrediction>>,
    pub in_lane: bool,
}

/// The `one_compartment_linear` second-order pass of every seat, the seats that can share a lane
/// pass of `L` lanes run in one. `seats` holds at most `L` subjects, all with the same number of
/// lowered records. Each seat's rows are what [`one_compartment`] returns for it.
pub(crate) fn one_compartment_lanes<const L: usize>(
    columns: &StreamColumns,
    seats: &[LaneSeat<'_>],
    seeding: SecondOrderSeeding<'_>,
) -> Vec<SeatPass> {
    assert!(seats.len() <= L, "at most one subject per lane");
    let scalar = |seat: &LaneSeat<'_>| {
        one_compartment(
            seat.model,
            seat.subject,
            seat.eta,
            seeding,
            None,
            CarrierChoice::ByWidth,
        )
    };
    let mut results: Vec<Option<Result<Vec<SecondOrderPrediction>>>> =
        seats.iter().map(|_| None).collect();
    let mut laned: Vec<(usize, Seeds)> = Vec::new();
    for (seat, at) in seats.iter().zip(0..) {
        if let Some(seed) =
            one_compartment_lane_eligible(seat.model, seat.subject).then(|| seeds(seat, seeding))
        {
            laned.extend(seed.map(|seed| (at, seed)));
        }
    }
    // One width and one kernel shape per group: seats of one plan and one seeding have both.
    let shape = |seed: &Seeds| (seed.clearance.dimension(), seed.absorption_rate.is_some());
    if let Some(first) = laned.first().map(|(_, seed)| shape(seed)) {
        laned.retain(|(_, seed)| shape(seed) == first);
        let group: Vec<&LaneSeat<'_>> = laned.iter().map(|&(at, _)| &seats[at]).collect();
        let seeds: Vec<&Seeds> = laned.iter().map(|(_, seed)| seed).collect();
        let passed: Option<Vec<Option<Result<Vec<SecondOrderPrediction>>>>> = with_fixed_second_order_width!(
            first.0,
            Carrier => Some(run::<L, Carrier>(columns, &group, &seeds)),
            otherwise None
        );
        for (&(at, _), result) in laned.iter().zip(passed.into_iter().flatten()) {
            results[at] = result;
        }
    }
    results
        .into_iter()
        .zip(seats)
        .map(|(result, seat)| SeatPass {
            in_lane: result.is_some(),
            rows: result.unwrap_or_else(|| scalar(seat)),
        })
        .collect()
}

/// One lane pass over the carrier `C` in `L` lanes. A seat whose lane faulted is `None`.
fn run<const L: usize, C>(
    columns: &StreamColumns,
    seats: &[&LaneSeat<'_>],
    seeds: &[&Seeds],
) -> Vec<Option<Result<Vec<SecondOrderPrediction>>>>
where
    C: SecondOrderCarrier + Laned<L>,
{
    // A group with fewer subjects than lanes repeats its last subject in the spare lanes; what
    // those lanes compute is not read.
    let seat_of = |lane: usize| lane.min(seats.len() - 1);
    let gather = |entry: &dyn Fn(&Seeds) -> SecondOrderDual| {
        let lowered: Vec<C> = seeds.iter().map(|seed| C::lower(entry(seed))).collect();
        <C::Lanes as LaneCarrier>::from_lanes(|lane| lowered[seat_of(lane)].clone())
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
        .zip(seats)
        .enumerate()
        .map(|(lane, (rows, seat))| (!faulted.lane(lane)).then(|| read_out(seat, rows)))
        .collect()
}

/// A lane's read-outs as the scalar pass returns them: one row per observation-class record, in
/// step order, with the record data the scalar pass attaches.
fn read_out<C: SecondOrderCarrier>(
    seat: &LaneSeat<'_>,
    rows: Vec<(usize, C)>,
) -> Result<Vec<SecondOrderPrediction>> {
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
        .map(|(prediction, value)| reported(prediction, value))
        .collect())
}
