//! The second-order pass of several subjects at once, one subject per lane (issue #17): the
//! seeds of each kernel's lane pass (`one_compartment_lanes`, `mammillary_lanes`) in a
//! second-order coordinate, over the fixed-width carrier chosen for the pass's width.

use super::{mammillary, one_compartment, SecondOrderSeeding};
use crate::carrier::{
    lower_all, lower_initial, reported, with_fixed_second_order_width, CarrierChoice,
    SecondOrderCarrier, SecondOrderPrediction,
};
use crate::initial_state::InitialAmounts;
use crate::kernel_steps::mammillary::MammillaryLanes;
use crate::lane_seats::{read_out, seats_in_lanes, LaneSeat, SeatPass};
use crate::mammillary_lanes::{mammillary_lane_eligible, run_seeded};
use crate::one_compartment_lanes::{one_compartment_lane_eligible, run, LaneSeeds};
use crate::prepared::StreamColumns;
use mantra_model::lanes::Laned;
use mantra_model::{CompiledComponent, DualNumber, SecondOrderDual};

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
        if !one_compartment_lane_eligible(seat.model, seat.subject) {
            return None;
        }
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
        LaneSeeds::shape,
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

/// A mammillary seat's seeds before they are lowered: its individual values in
/// `mammillary_component_ids` order, and its declared initial amounts.
type MammillarySeeds = (Vec<SecondOrderDual>, InitialAmounts<SecondOrderDual>);

/// The `mammillary_linear` second-order pass of every seat, the seats that can share a lane pass
/// of `L` lanes run in one. `seats` holds at most `L` subjects, all with the same number of
/// lowered records. Each seat's rows are what [`mammillary`] returns for it.
pub(crate) fn mammillary_in_lanes<const L: usize>(
    columns: &StreamColumns,
    seats: &[LaneSeat<'_>],
    seeding: SecondOrderSeeding<'_>,
) -> Vec<SeatPass<Vec<SecondOrderPrediction>>> {
    assert!(seats.len() <= L, "at most one subject per lane");
    // A seed the scalar functions report an error for, or a dose context, is the per-subject
    // pass's.
    let seeds = |seat: &LaneSeat<'_>| -> Option<MammillarySeeds> {
        if !mammillary_lane_eligible(seat.model, seat.subject) {
            return None;
        }
        let values = seeding.mammillary_values(seat.model, seat.eta).ok()?;
        let initial = seeding.initial(seat.model, seat.eta).ok()?;
        if seeding.dose_context(seat.model, seat.eta).is_some() {
            return None;
        }
        Some((values, initial))
    };
    let width = |(values, _): &MammillarySeeds| values.first().map_or(0, DualNumber::dimension);
    seats_in_lanes(
        seats,
        seeds,
        width,
        |group, group_seeds| {
            // No lane carrier is instantiated for a width without a fixed-width carrier.
            with_fixed_second_order_width!(
                width(group_seeds[0]),
                Carrier => Some(lowered_mammillary::<L, Carrier>(columns, group, group_seeds)),
                otherwise None
            )
        },
        |seat| {
            mammillary(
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

/// One mammillary lane pass with the seeds lowered into the fixed-width carrier `C`, as the
/// per-subject pass lowers them before it forms anything from them.
fn lowered_mammillary<const L: usize, C>(
    columns: &StreamColumns,
    seats: &[&LaneSeat<'_>],
    seeds: &[&MammillarySeeds],
) -> Vec<Option<mantra_types::Result<Vec<SecondOrderPrediction>>>>
where
    C: SecondOrderCarrier + Laned<L>,
{
    let lowered: Vec<Option<MammillaryLanes<C>>> = seats
        .iter()
        .zip(seeds)
        .map(|(seat, (values, initial))| {
            let CompiledComponent::MammillaryLinear(kernel) = &seat.model.kernel else {
                return None;
            };
            crate::mammillary::lane_seed(
                lower_all::<C>(values.clone()),
                kernel,
                &lower_initial(initial.clone()),
            )
        })
        .collect();
    run_seeded::<L, C>(columns, seats, &lowered)
        .into_iter()
        .zip(seats)
        .map(|(rows, seat)| rows.map(|rows| read_out(seat, rows, reported)))
        .collect()
}
