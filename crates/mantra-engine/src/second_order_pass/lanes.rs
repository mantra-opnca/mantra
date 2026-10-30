//! The second-order pass of several subjects at once, one subject per lane (issue #17): the
//! seeds of each kernel's lane pass (`one_compartment_lanes`, `mammillary_lanes`) in a
//! second-order coordinate, over the fixed-width carrier chosen for the pass's width.

use super::{
    mammillary, matrix_exponential, michaelis_menten, one_compartment, zero_order_elimination,
    LeafMaps, SecondOrderSeeding,
};
use crate::bolus_only_lanes::{self, bolus_only_lane_eligible};
use crate::carrier::{
    lower_all, lower_initial, lower_map, reported, with_fixed_second_order_width, CarrierChoice,
    SecondOrderCarrier, SecondOrderPrediction,
};
use crate::initial_state::InitialAmounts;
use crate::kernel_steps::bolus_only::BolusOnlyLanes;
use crate::kernel_steps::mammillary::MammillaryLanes;
use crate::kernel_steps::matrix_exponential::MatrixExponentialLanes;
use crate::lane_seats::{read_out, seats_in_lanes, LaneSeat, SeatPass};
use crate::mammillary_lanes::{mammillary_lane_eligible, run_seeded};
use crate::matrix_exponential_lanes::{self, matrix_exponential_lane_eligible};
use crate::one_compartment_lanes::{one_compartment_lane_eligible, run, LaneSeeds};
use crate::prepared::StreamColumns;
use mantra_model::lanes::Laned;
use mantra_model::{CompiledComponent, DualNumber, SecondOrderDual};

/// The `one_compartment_linear` second-order pass of every seat, the seats that can share a lane
/// pass of `L` lanes run in one. `seats` holds at most `L` subjects, all with the same number of
/// lowered records. Each seat's rows are what [`one_compartment`] returns for it.
// Compiled once per lane count and never inlined into a caller (see
// `lane_passes::higher_order_in_lanes`).
#[inline(never)]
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
        // A lane's subject has no state start or reset (neither kind is lane-executable), so its
        // baseline is the one at time zero.
        let initial = seeding
            .initial(seat.model, seat.subject, seat.eta)
            .ok()?
            .at_start()
            .to_vec();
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

/// A seat's seeds before they are lowered, for a kernel seeded from flat values: its individual
/// values in the kernel's own order, and its declared initial amounts.
type FlatSeeds = (Vec<SecondOrderDual>, InitialAmounts<SecondOrderDual>);

/// The `mammillary_linear` second-order pass of every seat, the seats that can share a lane pass
/// of `L` lanes run in one. `seats` holds at most `L` subjects, all with the same number of
/// lowered records. Each seat's rows are what [`mammillary`] returns for it.
// Compiled once per lane count and never inlined into a caller (see
// `lane_passes::higher_order_in_lanes`).
#[inline(never)]
pub(crate) fn mammillary_in_lanes<const L: usize>(
    columns: &StreamColumns,
    seats: &[LaneSeat<'_>],
    seeding: SecondOrderSeeding<'_>,
) -> Vec<SeatPass<Vec<SecondOrderPrediction>>> {
    assert!(seats.len() <= L, "at most one subject per lane");
    // A seed the scalar functions report an error for, or a dose context, is the per-subject
    // pass's.
    let seeds = |seat: &LaneSeat<'_>| -> Option<FlatSeeds> {
        if !mammillary_lane_eligible(seat.model, seat.subject) {
            return None;
        }
        let values = seeding.mammillary_values(seat.model, seat.eta).ok()?;
        // A lane's subject has no state start or reset (neither kind is lane-executable), so its
        // baseline is the one at time zero.
        let initial = seeding
            .initial(seat.model, seat.subject, seat.eta)
            .ok()?
            .at_start()
            .to_vec();
        if seeding.dose_context(seat.model, seat.eta).is_some() {
            return None;
        }
        Some((values, initial))
    };
    let width = |(values, _): &FlatSeeds| values.first().map_or(0, DualNumber::dimension);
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
    seeds: &[&FlatSeeds],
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

/// The second-order pass of every seat of a bolus-only kernel (`one_compartment_michaelis_menten`
/// or `one_compartment_zero_order_elimination`), the seats that can share a lane pass of `L`
/// lanes run in one. `seats` holds at most `L` subjects, all with the same number of lowered
/// records. Each seat's rows are what [`michaelis_menten`] or [`zero_order_elimination`] returns
/// for it.
// Compiled once per lane count and never inlined into a caller (see
// `lane_passes::higher_order_in_lanes`).
#[inline(never)]
pub(crate) fn bolus_only_in_lanes<const L: usize>(
    columns: &StreamColumns,
    seats: &[LaneSeat<'_>],
    seeding: SecondOrderSeeding<'_>,
) -> Vec<SeatPass<Vec<SecondOrderPrediction>>> {
    assert!(seats.len() <= L, "at most one subject per lane");
    let saturable = |seat: &LaneSeat<'_>| {
        matches!(
            seat.model.kernel,
            CompiledComponent::OneCompartmentMichaelisMenten(_)
        )
    };
    // A seed the scalar functions report an error for, or a dose context, is the per-subject
    // pass's. The seeds are those kernels' flat values, as the mammillary kernel's are.
    let seeds = |seat: &LaneSeat<'_>| -> Option<FlatSeeds> {
        if !bolus_only_lane_eligible(seat.model, seat.subject) {
            return None;
        }
        let values = if saturable(seat) {
            seeding.michaelis_menten_values(seat.model, seat.eta)
        } else {
            seeding.zero_order_elimination_values(seat.model, seat.eta)
        }
        .ok()?;
        // A lane's subject has no state start or reset (neither kind is lane-executable), so its
        // baseline is the one at time zero.
        let initial = seeding
            .initial(seat.model, seat.subject, seat.eta)
            .ok()?
            .at_start()
            .to_vec();
        if seeding.dose_context(seat.model, seat.eta).is_some() {
            return None;
        }
        Some((values, initial))
    };
    let width = |(values, _): &FlatSeeds| values.first().map_or(0, DualNumber::dimension);
    seats_in_lanes(
        seats,
        seeds,
        width,
        |group, group_seeds| {
            // No lane carrier is instantiated for a width without a fixed-width carrier.
            with_fixed_second_order_width!(
                width(group_seeds[0]),
                Carrier => Some(lowered_bolus_only::<L, Carrier>(columns, group, group_seeds)),
                otherwise None
            )
        },
        |seat| {
            let pass = if saturable(seat) {
                michaelis_menten
            } else {
                zero_order_elimination
            };
            pass(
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

/// One bolus-only lane pass with the seeds lowered into the fixed-width carrier `C`, as the
/// per-subject pass lowers them before it forms anything from them.
fn lowered_bolus_only<const L: usize, C>(
    columns: &StreamColumns,
    seats: &[&LaneSeat<'_>],
    seeds: &[&FlatSeeds],
) -> Vec<Option<mantra_types::Result<Vec<SecondOrderPrediction>>>>
where
    C: SecondOrderCarrier + Laned<L>,
{
    let lowered: Vec<Option<BolusOnlyLanes<C>>> = seats
        .iter()
        .zip(seeds)
        .map(|(seat, (values, initial))| {
            bolus_only_lanes::lane_seed(
                seat.model,
                lower_all::<C>(values.clone()),
                &lower_initial(initial.clone()),
            )
        })
        .collect();
    bolus_only_lanes::run_seeded::<L, C>(columns, seats, &lowered)
        .into_iter()
        .zip(seats)
        .map(|(rows, seat)| rows.map(|rows| read_out(seat, rows, reported)))
        .collect()
}

/// The `matrix_exponential` second-order pass of every seat, the seats that can share a lane pass
/// of `L` lanes run in one. `seats` holds at most `L` subjects, all with the same number of
/// lowered records. Each seat's rows are what [`matrix_exponential`] returns for it.
// Compiled once per lane count and never inlined into a caller (see
// `lane_passes::higher_order_in_lanes`).
#[inline(never)]
pub(crate) fn matrix_exponential_in_lanes<const L: usize>(
    columns: &StreamColumns,
    seats: &[LaneSeat<'_>],
    seeding: SecondOrderSeeding<'_>,
) -> Vec<SeatPass<Vec<SecondOrderPrediction>>> {
    assert!(seats.len() <= L, "at most one subject per lane");
    // The kernel evaluates its rate matrix from the seeded leaves, so a seat's seeds are its
    // leaf maps. A dose context is the per-subject pass's.
    let seeds = |seat: &LaneSeat<'_>| -> Option<LeafMaps> {
        if !matrix_exponential_lane_eligible(seat.model, seat.subject) {
            return None;
        }
        let leaves = seeding.leaf_maps(seat.model, seat.eta);
        if crate::dose_events::styles::seeded(seat.model, &leaves.0, &leaves.1).is_some() {
            return None;
        }
        Some(leaves)
    };
    let width = |(fixed, random): &LeafMaps| {
        fixed
            .values()
            .chain(random.values())
            .next()
            .map_or(0, DualNumber::dimension)
    };
    seats_in_lanes(
        seats,
        seeds,
        width,
        |group, group_seeds| {
            // No lane carrier is instantiated for a width without a fixed-width carrier.
            with_fixed_second_order_width!(
                width(group_seeds[0]),
                Carrier => Some(lowered_matrix_exponential::<L, Carrier>(
                    columns,
                    group,
                    group_seeds,
                )),
                otherwise None
            )
        },
        |seat| {
            matrix_exponential(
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

/// One `matrix_exponential` lane pass with the leaves lowered into the fixed-width carrier `C`,
/// as the per-subject pass lowers them before the kernel forms its rate matrix from them.
fn lowered_matrix_exponential<const L: usize, C>(
    columns: &StreamColumns,
    seats: &[&LaneSeat<'_>],
    seeds: &[&LeafMaps],
) -> Vec<Option<mantra_types::Result<Vec<SecondOrderPrediction>>>>
where
    C: SecondOrderCarrier + Laned<L>,
{
    let lowered: Vec<Option<MatrixExponentialLanes<C>>> = seats
        .iter()
        .zip(seeds)
        .map(|(seat, (fixed, random))| {
            crate::matrix_exponential::lane_seed(
                seat.model,
                &lower_map::<C>(fixed.clone()),
                &lower_map::<C>(random.clone()),
                &columns.endpoints,
            )
        })
        .collect();
    matrix_exponential_lanes::run_seeded::<L, C>(columns, seats, &lowered)
        .into_iter()
        .zip(seats)
        .map(|(rows, seat)| rows.map(|rows| read_out(seat, rows, reported)))
        .collect()
}
