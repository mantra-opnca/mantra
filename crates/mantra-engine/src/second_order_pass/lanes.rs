//! The second-order pass of several subjects at once, one subject per lane (issue #17): the
//! seeds of `one_compartment_lanes`' lane pass in a second-order coordinate, over the fixed-width
//! carrier chosen for the pass's width.

use super::{one_compartment, SecondOrderSeeding};
use crate::carrier::{
    reported, with_fixed_second_order_width, CarrierChoice, SecondOrderCarrier,
    SecondOrderPrediction,
};
use crate::one_compartment_lanes::{read_out, run, seats_in_lanes, LaneSeat, LaneSeeds, SeatPass};
use crate::prepared::StreamColumns;
use mantra_model::lanes::Laned;
use mantra_model::SecondOrderDual;

/// The `one_compartment_linear` second-order pass of every seat, the seats that can share a lane
/// pass of `L` lanes run in one. `seats` holds at most `L` subjects, all with the same number of
/// lowered records. Each seat's rows are what [`one_compartment`] returns for it.
pub(crate) fn one_compartment_in_lanes<const L: usize>(
    columns: &StreamColumns,
    seats: &[LaneSeat<'_>],
    seeding: SecondOrderSeeding<'_>,
) -> Vec<SeatPass<Vec<SecondOrderPrediction>>> {
    assert!(seats.len() <= L, "at most one subject per lane");
    // A seed the scalar functions report an error for, or a dose context, is the per-subject
    // pass's.
    let seeds = |seat: &LaneSeat<'_>| {
        let values = seeding.one_compartment_values(seat.model, seat.eta).ok()?;
        let initial = seeding.initial(seat.model, seat.eta).ok()?;
        if seeding.dose_context(seat.model, seat.eta).is_some() {
            return None;
        }
        Some(LaneSeeds::new(
            (values.clearance, values.volume, values.absorption_rate),
            &initial,
        ))
    };
    seats_in_lanes(
        seats,
        seeds,
        |group, group_seeds| {
            // No lane carrier is instantiated for a width without a fixed-width carrier.
            with_fixed_second_order_width!(
                group_seeds[0].shape().0,
                Carrier => Some(lowered::<L, Carrier>(columns, group, group_seeds)),
                otherwise None
            )
        },
        |seat| {
            one_compartment(
                seat.model,
                seat.subject,
                seat.eta,
                seeding,
                None,
                CarrierChoice::ByWidth,
            )
        },
    )
}

/// One lane pass with the seeds lowered into the fixed-width carrier `C`.
fn lowered<const L: usize, C>(
    columns: &StreamColumns,
    seats: &[&LaneSeat<'_>],
    seeds: &[&LaneSeeds<SecondOrderDual>],
) -> Vec<Option<mantra_types::Result<Vec<SecondOrderPrediction>>>>
where
    C: SecondOrderCarrier + Laned<L>,
{
    let lowered: Vec<LaneSeeds<C>> = seeds
        .iter()
        .map(|seed| LaneSeeds {
            clearance: C::lower(seed.clearance.clone()),
            volume: C::lower(seed.volume.clone()),
            absorption_rate: seed.absorption_rate.clone().map(C::lower),
            central: C::lower(seed.central.clone()),
            gut: C::lower(seed.gut.clone()),
        })
        .collect();
    let lowered: Vec<&LaneSeeds<C>> = lowered.iter().collect();
    run::<L, C>(columns, seats, &lowered)
        .into_iter()
        .zip(seats)
        .map(|(rows, seat)| rows.map(|rows| read_out(seat, rows, reported)))
        .collect()
}
