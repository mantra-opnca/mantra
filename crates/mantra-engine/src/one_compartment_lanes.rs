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
    lane_executable, Amounts, OneCompartmentLanes, OneCompartmentRates,
};
use crate::lane_seats::{
    gather, read_out, run_lanes, seats_in_lanes, seed_shape, taking, LaneSeat, LaneSeed, SeatPass,
};
use crate::prepared::{RecordKind, StreamColumns};
use crate::{dose_events, dose_route, initial_state, PredictionJointHigherOrderSensitivity};
use mantra_data::SubjectEvents;
use mantra_model::lanes::{LaneShape, Laned};
use mantra_model::{
    CompiledComponent, DualNumber, ExecutableModelPlan, GradingPolicy, HigherOrderDual,
};
use mantra_types::Result;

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
        // A rule's events are in no lowered stream: a lane would drop them (issue #332).
        || !model.model_events.is_empty()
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

    /// What a group must share: the width of the pass, whether the kernel has a depot, and how
    /// each seed is stored.
    pub(crate) fn shape(&self) -> (usize, bool, Vec<LaneShape>) {
        (
            self.clearance.dimension(),
            self.absorption_rate.is_some(),
            seed_shape(self),
        )
    }
}

impl<C> LaneSeed<C> for LaneSeeds<C> {
    type Over<U: mantra_model::lanes::JetAlgebra> = LaneSeeds<U>;

    fn carriers(&self) -> Vec<&C> {
        [&self.clearance, &self.volume]
            .into_iter()
            .chain(&self.absorption_rate)
            .chain([&self.central, &self.gut])
            .collect()
    }

    fn with_carriers<U: mantra_model::lanes::JetAlgebra>(&self, carriers: Vec<U>) -> LaneSeeds<U> {
        let mut take = taking(carriers);
        LaneSeeds {
            clearance: take(),
            volume: take(),
            absorption_rate: self.absorption_rate.as_ref().map(|_| take()),
            central: take(),
            gut: take(),
        }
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
    let dimension = seeds[0].clearance.dimension();
    let laned = gather::<L, C, _>(seeds);
    let rates = OneCompartmentRates::new((laned.clearance, laned.volume, laned.absorption_rate));
    let amounts = Amounts {
        central: laned.central,
        gut: laned.gut,
        infusion_rate: <C::Lanes as mantra_model::lanes::JetAlgebra>::constant(0.0, dimension),
    };
    run_lanes(
        columns,
        seats,
        OneCompartmentLanes {
            rates: &rates,
            amounts,
        },
    )
}

/// The fourth-order (or third-order) joint pass of every seat, the seats that can share a lane
/// pass of `L` lanes run in one. `seats` holds at most `L` subjects, all with the same number of
/// lowered records. Each seat's rows are what the kernel's own
/// `simulate_subject_with_joint_derivatives_through_order_directed` returns for it.
// Compiled once per lane count and never inlined into a caller (see
// `lane_passes::higher_order_in_lanes`).
#[inline(never)]
pub(crate) fn higher_order<const L: usize>(
    columns: &StreamColumns,
    seats: &[LaneSeat<'_>],
    max_order: u8,
    policy: GradingPolicy,
    fixed_direction: Option<&[f64]>,
    per_subject: &dyn Fn(&LaneSeat<'_>) -> Result<Vec<PredictionJointHigherOrderSensitivity>>,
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
        if !one_compartment_lane_eligible(seat.model, seat.subject) {
            return None;
        }
        let individual = seat
            .model
            .joint_higher_order_individual_values_seeded(seat.eta, &seeding)
            .ok()?;
        let initial: Vec<Option<HigherOrderDual>> = initial_state::joint_higher_order(
            seat.model,
            seat.subject,
            seat.eta,
            max_order,
            policy,
            fixed_direction,
        )
        .ok()?
        // A lane's subject has no state start or reset (neither kind is lane-executable).
        .at_start()
        .iter()
        .cloned()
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
        LaneSeeds::shape,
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
