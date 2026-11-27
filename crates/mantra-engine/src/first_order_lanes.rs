//! The first-order kernel pass of several subjects at once, one subject per lane (issue #362).
//!
//! The first-order pass is what the general first-order path runs per subject
//! ([`crate::observation_nll_joint_gradient`]: the posterior sampler's gradient, the quadrature
//! objective's gradient at its nodes): the kernel over the subject's events on [`ForwardValue`],
//! whose derivatives are a heap vector of the joint dimension. A lane pass runs the same kernel
//! loop over `FirstOrderFixed<N, F64x<L>>`, the derivative width fixed at compile time
//! ([`crate::carrier::with_fixed_first_order_width`]) and one subject in each lane.
//!
//! It computes what the per-subject pass computes for each of its subjects, bit for bit, as every
//! lane pass of issue #17 does: the seeds are the per-subject pass's, built per subject by the
//! functions that pass seeds itself with and gathered into lanes; the loop's step is the scalar
//! step; `FirstOrderFixed` evaluates each of `ForwardValue`'s owned operations in its order
//! (`fixed_first_order_matches_forward_value_bit_for_bit` in `mantra-model`); and the rows are
//! built by the function the scalar loop builds them with. A subject a lane pass cannot run (a
//! width with no fixed carrier, a dose context, a stream the kernel's lane form does not take),
//! or whose lane meets a condition the scalar loop reports as an error, is run through the
//! per-subject pass, so its rows or its error are that pass's by construction. Which pass runs a
//! subject is decided by its shape and width, never by a numerical failure.

use std::collections::BTreeMap;

use crate::bolus_only_lanes::{self, bolus_only_lane_eligible};
use crate::carrier::{with_fixed_first_order_width, FirstOrderCarrier};
use crate::initial_state::InitialAmounts;
use crate::kernel_steps::bolus_only::BolusOnlyLanes;
use crate::kernel_steps::mammillary::MammillaryLanes;
use crate::kernel_steps::matrix_exponential::MatrixExponentialLanes;
use crate::lane_seats::{read_out, seats_in_lanes, LaneSeat, SeatPass};
use crate::mammillary_lanes::{mammillary_lane_eligible, run_seeded};
use crate::matrix_exponential_lanes::{self, matrix_exponential_lane_eligible};
use crate::one_compartment_lanes::{one_compartment_lane_eligible, run, LaneSeeds};
use crate::prepared::StreamColumns;
use crate::{dose_events, initial_state, kernel_dispatch, ode, Prediction};
use mantra_model::lanes::Laned;
use mantra_model::{CompiledComponent, DualNumber, ForwardValue, GenericOdeSolverPolicy};
use mantra_types::{Result, SemanticId};

/// One row of a first-order pass: the prediction and its derivatives in the joint
/// `[fixed_log; eta]` coordinate, as the kernels' `simulate_subject_with_joint_gradients_probing`
/// returns them.
pub(crate) type FirstOrderRow = (Prediction, Vec<f64>);

/// The per-subject first-order kernel pass of `seat`: what a seat a lane pass does not compute
/// gets, and what a lane pass is held to.
pub(crate) fn per_subject(
    seat: &LaneSeat<'_>,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<FirstOrderRow>> {
    kernel_dispatch(&seat.model.kernel).simulate_subject_with_joint_gradients_probing(
        seat.model,
        seat.subject,
        seat.eta,
        generic_ode_solver,
        None,
    )
}

/// The `one_compartment_linear` first-order pass of every seat, the seats that can share a lane
/// pass of `L` lanes run in one. `seats` holds at most `L` subjects, all with the same number of
/// lowered records. Each seat's rows are what [`per_subject`] returns for it.
// Compiled once per lane count and never inlined into a caller, with the fallback behind a
// `&dyn Fn` (see `lane_passes::higher_order_in_lanes`).
#[inline(never)]
pub(crate) fn one_compartment_in_lanes<const L: usize>(
    columns: &StreamColumns,
    seats: &[LaneSeat<'_>],
    per_subject: &dyn Fn(&LaneSeat<'_>) -> Result<Vec<FirstOrderRow>>,
) -> Vec<SeatPass<Vec<FirstOrderRow>>> {
    assert!(seats.len() <= L, "at most one subject per lane");
    // The seeds of `OneCompartmentLinearDispatch::simulate_subject_with_joint_gradients_probing`
    // for a stream with no series-backed covariate (which `one_compartment_lane_eligible`
    // requires): the plan's own individual values, its declared initial amounts and no dose
    // context (a seat with one is the per-subject pass's).
    let seeds = |seat: &LaneSeat<'_>| {
        if !one_compartment_lane_eligible(seat.model, seat.subject)
            || dose_events::styles::first_order(seat.model, seat.eta).is_some()
        {
            return None;
        }
        let values = seat.model.differentiated_individual_values(seat.eta).ok()?;
        // A lane's subject has no state start or reset (neither kind is lane-executable), so its
        // baseline is the one at time zero.
        let initial = initial_state::first_order(seat.model, seat.subject, seat.eta)
            .ok()?
            .at_start()
            .to_vec();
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
            with_fixed_first_order_width!(
                group_seeds[0].shape().0,
                Carrier => Some(lowered::<L, Carrier>(columns, group, group_seeds)),
                otherwise None
            )
        },
        per_subject,
    )
}

/// One lane pass with the seeds lowered into the fixed-width carrier `C`.
fn lowered<const L: usize, C>(
    columns: &StreamColumns,
    seats: &[&LaneSeat<'_>],
    seeds: &[&LaneSeeds<ForwardValue>],
) -> Vec<Option<Result<Vec<FirstOrderRow>>>>
where
    C: FirstOrderCarrier + Laned<L>,
{
    let lowered: Vec<LaneSeeds<C>> = seeds
        .iter()
        .map(|seed| LaneSeeds {
            clearance: C::lower(&seed.clearance),
            volume: C::lower(&seed.volume),
            absorption_rate: seed.absorption_rate.as_ref().map(C::lower),
            central: C::lower(&seed.central),
            gut: C::lower(&seed.gut),
        })
        .collect();
    let lowered: Vec<&LaneSeeds<C>> = lowered.iter().collect();
    run::<L, C>(columns, seats, &lowered)
        .into_iter()
        .zip(seats)
        .map(|(read, seat)| read.map(|read| rows(seat, read)))
        .collect()
}

/// A seat's seeds before they are lowered, for a kernel seeded from flat values: its individual
/// values in the kernel's own order, and its declared initial amounts.
type FlatSeeds = (Vec<ForwardValue>, InitialAmounts<ForwardValue>);

/// The seeded `(fixed, random)` leaf maps of a kernel that evaluates its own expressions.
type LeafMaps = (
    BTreeMap<SemanticId, ForwardValue>,
    BTreeMap<SemanticId, ForwardValue>,
);

/// The width of a pass seeded from flat values.
fn flat_width((values, _): &FlatSeeds) -> usize {
    values.first().map_or(0, DualNumber::dimension)
}

/// Lowers a list of seeded values.
fn lower_all<C: FirstOrderCarrier>(values: &[ForwardValue]) -> Vec<C> {
    values.iter().map(C::lower).collect()
}

/// Lowers the declared initial amounts of a pass.
fn lower_initial<C: FirstOrderCarrier>(
    initial: &InitialAmounts<ForwardValue>,
) -> InitialAmounts<C> {
    initial
        .iter()
        .map(|amount| amount.as_ref().map(C::lower))
        .collect()
}

/// Lowers a seeded leaf map.
fn lower_map<C: FirstOrderCarrier>(
    map: &BTreeMap<SemanticId, ForwardValue>,
) -> BTreeMap<SemanticId, C> {
    map.iter()
        .map(|(id, value)| (id.clone(), C::lower(value)))
        .collect()
}

/// A lane's read-outs as rows of the first-order pass.
fn rows<C: FirstOrderCarrier>(
    seat: &LaneSeat<'_>,
    rows: Vec<(usize, C)>,
) -> Result<Vec<FirstOrderRow>> {
    read_out(seat, rows, |prediction, value: C| {
        (prediction, value.into_derivatives())
    })
}

/// The flat seeds of a kernel's first-order pass, from its individual values: what
/// `simulate_subject_with_joint_gradients_probing` seeds a stream with no series-backed covariate
/// with (which every lane form's eligibility requires). A seed the scalar functions report an
/// error for, or a dose context, is the per-subject pass's.
fn flat_seeds(
    seat: &LaneSeat<'_>,
    values: impl FnOnce() -> Result<Vec<ForwardValue>>,
) -> Option<FlatSeeds> {
    if dose_events::styles::first_order(seat.model, seat.eta).is_some() {
        return None;
    }
    let values = values().ok()?;
    // A lane's subject has no state start or reset (neither kind is lane-executable), so its
    // baseline is the one at time zero.
    let initial = initial_state::first_order(seat.model, seat.subject, seat.eta)
        .ok()?
        .at_start()
        .to_vec();
    Some((values, initial))
}

/// The `mammillary_linear` first-order pass of every seat, the seats that can share a lane pass
/// of `L` lanes run in one. `seats` holds at most `L` subjects, all with the same number of
/// lowered records. Each seat's rows are what [`per_subject`] returns for it.
// Compiled once per lane count and never inlined into a caller (see
// `lane_passes::higher_order_in_lanes`).
#[inline(never)]
pub(crate) fn mammillary_in_lanes<const L: usize>(
    columns: &StreamColumns,
    seats: &[LaneSeat<'_>],
    per_subject: &dyn Fn(&LaneSeat<'_>) -> Result<Vec<FirstOrderRow>>,
) -> Vec<SeatPass<Vec<FirstOrderRow>>> {
    assert!(seats.len() <= L, "at most one subject per lane");
    let seeds = |seat: &LaneSeat<'_>| {
        if !mammillary_lane_eligible(seat.model, seat.subject) {
            return None;
        }
        flat_seeds(seat, || {
            seat.model.differentiated_mammillary_values(seat.eta)
        })
    };
    seats_in_lanes(
        seats,
        seeds,
        flat_width,
        |group, group_seeds| {
            with_fixed_first_order_width!(
                flat_width(group_seeds[0]),
                Carrier => Some(lowered_mammillary::<L, Carrier>(columns, group, group_seeds)),
                otherwise None
            )
        },
        per_subject,
    )
}

/// One mammillary lane pass with the seeds lowered into the fixed-width carrier `C`, the
/// spectral decomposition of each seat formed from them as the per-subject pass forms it.
fn lowered_mammillary<const L: usize, C>(
    columns: &StreamColumns,
    seats: &[&LaneSeat<'_>],
    seeds: &[&FlatSeeds],
) -> Vec<Option<Result<Vec<FirstOrderRow>>>>
where
    C: FirstOrderCarrier + Laned<L>,
{
    let lowered: Vec<Option<MammillaryLanes<C>>> = seats
        .iter()
        .zip(seeds)
        .map(|(seat, (values, initial))| {
            let CompiledComponent::MammillaryLinear(kernel) = &seat.model.kernel else {
                return None;
            };
            crate::mammillary::lane_seed(lower_all::<C>(values), kernel, &lower_initial(initial))
        })
        .collect();
    run_seeded::<L, C>(columns, seats, &lowered)
        .into_iter()
        .zip(seats)
        .map(|(read, seat)| read.map(|read| rows(seat, read)))
        .collect()
}

/// The first-order pass of every seat of a bolus-only kernel (`one_compartment_michaelis_menten`
/// or `one_compartment_zero_order_elimination`), the seats that can share a lane pass of `L`
/// lanes run in one. `seats` holds at most `L` subjects, all with the same number of lowered
/// records. Each seat's rows are what [`per_subject`] returns for it.
// Compiled once per lane count and never inlined into a caller (see
// `lane_passes::higher_order_in_lanes`).
#[inline(never)]
pub(crate) fn bolus_only_in_lanes<const L: usize>(
    columns: &StreamColumns,
    seats: &[LaneSeat<'_>],
    per_subject: &dyn Fn(&LaneSeat<'_>) -> Result<Vec<FirstOrderRow>>,
) -> Vec<SeatPass<Vec<FirstOrderRow>>> {
    assert!(seats.len() <= L, "at most one subject per lane");
    let seeds = |seat: &LaneSeat<'_>| {
        if !bolus_only_lane_eligible(seat.model, seat.subject) {
            return None;
        }
        flat_seeds(seat, || match seat.model.kernel {
            CompiledComponent::OneCompartmentMichaelisMenten(_) => {
                seat.model.differentiated_michaelis_menten_values(seat.eta)
            }
            _ => seat
                .model
                .differentiated_zero_order_elimination_values(seat.eta),
        })
    };
    seats_in_lanes(
        seats,
        seeds,
        flat_width,
        |group, group_seeds| {
            with_fixed_first_order_width!(
                flat_width(group_seeds[0]),
                Carrier => Some(lowered_bolus_only::<L, Carrier>(columns, group, group_seeds)),
                otherwise None
            )
        },
        per_subject,
    )
}

/// One bolus-only lane pass with the seeds lowered into the fixed-width carrier `C`.
fn lowered_bolus_only<const L: usize, C>(
    columns: &StreamColumns,
    seats: &[&LaneSeat<'_>],
    seeds: &[&FlatSeeds],
) -> Vec<Option<Result<Vec<FirstOrderRow>>>>
where
    C: FirstOrderCarrier + Laned<L>,
{
    let lowered: Vec<Option<BolusOnlyLanes<C>>> = seats
        .iter()
        .zip(seeds)
        .map(|(seat, (values, initial))| {
            bolus_only_lanes::lane_seed(seat.model, lower_all::<C>(values), &lower_initial(initial))
        })
        .collect();
    bolus_only_lanes::run_seeded::<L, C>(columns, seats, &lowered)
        .into_iter()
        .zip(seats)
        .map(|(read, seat)| read.map(|read| rows(seat, read)))
        .collect()
}

/// The `matrix_exponential` first-order pass of every seat, the seats that can share a lane pass
/// of `L` lanes run in one. `seats` holds at most `L` subjects, all with the same number of
/// lowered records. Each seat's rows are what [`per_subject`] returns for it.
// Compiled once per lane count and never inlined into a caller (see
// `lane_passes::higher_order_in_lanes`).
#[inline(never)]
pub(crate) fn matrix_exponential_in_lanes<const L: usize>(
    columns: &StreamColumns,
    seats: &[LaneSeat<'_>],
    per_subject: &dyn Fn(&LaneSeat<'_>) -> Result<Vec<FirstOrderRow>>,
) -> Vec<SeatPass<Vec<FirstOrderRow>>> {
    assert!(seats.len() <= L, "at most one subject per lane");
    // The kernel evaluates its rate matrix from the seeded leaves, so a seat's seeds are its
    // leaf maps, as the per-subject pass seeds them. A dose context is the per-subject pass's.
    let seeds = |seat: &LaneSeat<'_>| -> Option<LeafMaps> {
        if !matrix_exponential_lane_eligible(seat.model, seat.subject) {
            return None;
        }
        let leaves = ode::seed_fixed_and_random(seat.model, seat.eta);
        if dose_events::styles::seeded(seat.model, &leaves.0, &leaves.1).is_some() {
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
            with_fixed_first_order_width!(
                width(group_seeds[0]),
                Carrier => Some(lowered_matrix_exponential::<L, Carrier>(
                    columns,
                    group,
                    group_seeds,
                )),
                otherwise None
            )
        },
        per_subject,
    )
}

/// One `matrix_exponential` lane pass with the leaves lowered into the fixed-width carrier `C`.
fn lowered_matrix_exponential<const L: usize, C>(
    columns: &StreamColumns,
    seats: &[&LaneSeat<'_>],
    seeds: &[&LeafMaps],
) -> Vec<Option<Result<Vec<FirstOrderRow>>>>
where
    C: FirstOrderCarrier + Laned<L>,
{
    let lowered: Vec<Option<MatrixExponentialLanes<C>>> = seats
        .iter()
        .zip(seeds)
        .map(|(seat, (fixed, random))| {
            crate::matrix_exponential::lane_seed(
                seat.model,
                &lower_map::<C>(fixed),
                &lower_map::<C>(random),
                &columns.endpoints,
            )
        })
        .collect();
    matrix_exponential_lanes::run_seeded::<L, C>(columns, seats, &lowered)
        .into_iter()
        .zip(seats)
        .map(|(read, seat)| read.map(|read| rows(seat, read)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::carrier::FIRST_ORDER_FIXED_MAX;
    use crate::prepared::PreparedPopulation;
    use mantra_model::load_model_package;

    /// Issue #362: a pass wider than the widest fixed-width first-order carrier has no lane
    /// carrier, and every seat is the per-subject pass's. The plan is the multi-route fixture with
    /// ten more fixed parameters, which no expression reads and which widen the pass.
    #[test]
    fn a_pass_wider_than_the_widest_carrier_is_the_per_subject_pass() {
        let mut package: serde_json::Value = serde_json::from_str(include_str!(
            "../../../fixtures/one_compartment_multi_route.model.json"
        ))
        .unwrap();
        let parameters = package["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap();
        let first = parameters[0].clone();
        for i in 0..10 {
            let mut padding = first.clone();
            padding["id"] = serde_json::json!(format!("PAD{i}"));
            parameters.push(padding);
        }
        let plan = load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
        assert!(plan.fixed_parameter_ids.len() + plan.eta_dimension() > FIRST_ORDER_FIXED_MAX);
        let population = mantra_data::compile_event_document(
            &mantra_data::load_event_document(include_bytes!(
                "../../../fixtures/one_compartment_multi_route.events.json"
            ))
            .unwrap()
            .document,
        )
        .unwrap();
        let prepared = PreparedPopulation::new(&population.subjects);
        let columns = prepared.lowered_columns().unwrap();
        let eta = vec![0.05; plan.eta_dimension()];
        let seats: Vec<LaneSeat<'_>> = population
            .subjects
            .iter()
            .enumerate()
            .map(|(column, subject)| LaneSeat {
                model: &plan,
                subject,
                eta: &eta,
                column,
            })
            .collect();
        assert!(seats.len() > 1);
        // Control: the width is what keeps them out: each seat is otherwise one a lane takes.
        for seat in &seats {
            assert!(one_compartment_lane_eligible(seat.model, seat.subject));
            assert!(dose_events::styles::first_order(seat.model, seat.eta).is_none());
        }
        let solver = GenericOdeSolverPolicy::default();
        let fallback = |seat: &LaneSeat<'_>| per_subject(seat, solver);
        let shown = |rows: &Result<Vec<FirstOrderRow>>| format!("{rows:?}");
        for group in seats.chunks(2) {
            for (pass, seat) in one_compartment_in_lanes::<2>(&columns, group, &fallback)
                .iter()
                .zip(group)
            {
                assert!(!pass.in_lane);
                assert_eq!(shown(&pass.rows), shown(&per_subject(seat, solver)));
            }
        }
    }
}
