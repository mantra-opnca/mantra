//! The `matrix_exponential` kernel pass of several subjects at once, one subject per lane
//! (issue #17): the seeds of the shared lane loop for a linear compartmental system, on the plan
//! `lane_seats` describes.
//!
//! A subject's seed is what the scalar loop holds before its first record
//! (`matrix_exponential::lane_seed`): the rate matrix its own leaves give, its declared amounts,
//! and the compartment each endpoint reads. The step, with the matrix exponential it takes, runs
//! in lanes (`kernel_steps::matrix_exponential`).
//!
//! `JetAlgebra` is named by path here and not imported (see `mantra_model::lanes`).

use crate::kernel_steps::is_observation_class;
use crate::kernel_steps::matrix_exponential::{lane_executable, MatrixExponentialLanes};
use crate::lane_seats::{
    gather, read_out, run_lanes, seat_of, seats_in_lanes, seed_shape, LaneSeat, SeatPass,
};
use crate::prepared::{RecordKind, StreamColumns};
use crate::{
    dose_events, dose_route, matrix_exponential, ode, PredictionJointHigherOrderSensitivity,
};
use mantra_data::SubjectEvents;
use mantra_model::lanes::{LaneShape, Laned};
use mantra_model::{
    CompiledComponent, DualNumber, ExecutableModelPlan, GradingPolicy, HigherOrderDual,
};
use mantra_types::Result;

/// Whether a lane pass can run `subject`'s `matrix_exponential` stream under `model`: the plan's
/// parameters hold over the whole stream (no series-backed covariate), every dose is lowered
/// before execution, every record is one the lane loop executes and the plan's route table
/// admits, and every observation names an endpoint the plan resolves. Anything else is the
/// scalar loop's, including every stream it reports an error for.
pub(crate) fn matrix_exponential_lane_eligible(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> bool {
    if !matches!(model.kernel, CompiledComponent::MatrixExponential(_))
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
            let kind = RecordKind::of(&record.event);
            lane_executable(kind)
                && dose_route::admit_event(&table, &record.event).is_ok()
                && (!is_observation_class(kind)
                    || model.endpoint_index(record.endpoint.as_ref()).is_ok())
        })
    })
}

/// What the seeds of one lane pass share: the width of the pass, the number of compartments, the
/// compartments doses enter, and how each seed is stored.
pub(crate) type Shape = (usize, usize, usize, usize, Vec<LaneShape>);

pub(crate) fn shape<C: DualNumber>(seed: &MatrixExponentialLanes<C>) -> Shape {
    (
        seed.amounts.first().map_or(0, DualNumber::dimension),
        seed.amounts.len(),
        seed.intravenous,
        seed.extravascular,
        seed_shape(seed),
    )
}

/// One lane pass of `L` lanes over the lane form of `C`: each seat's read-outs as
/// `(stream index of the record, amount of the compartment its endpoint reads)` in step order,
/// or `None` for a seat whose lane faulted. `seats` and `seeds` hold at most `L` subjects of one
/// record count and one [`shape`].
pub(crate) fn run<const L: usize, C>(
    columns: &StreamColumns,
    seats: &[&LaneSeat<'_>],
    seeds: &[&MatrixExponentialLanes<C>],
) -> Vec<Option<Vec<(usize, C)>>>
where
    C: DualNumber + Laned<L>,
{
    let mut kernel = gather::<L, C, _>(seeds);
    // Each lane reads by its own plan's endpoints.
    kernel.read = (0..L)
        .map(|lane| seeds[seat_of(seats.len(), lane)].read[0].clone())
        .collect();
    run_lanes(columns, seats, kernel)
}

/// [`run`] over the seats that have a seed of the first seeded seat's [`shape`]; a seat with no
/// seed, or one of another shape, has no rows.
pub(crate) fn run_seeded<const L: usize, C>(
    columns: &StreamColumns,
    seats: &[&LaneSeat<'_>],
    seeds: &[Option<MatrixExponentialLanes<C>>],
) -> Vec<Option<Vec<(usize, C)>>>
where
    C: DualNumber + Laned<L>,
{
    crate::lane_seats::run_seeded(seats, seeds, shape, |group, group_seeds| {
        run::<L, C>(columns, group, group_seeds)
    })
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
    // A seed the scalar functions report an error for, or a dose context, is the per-subject
    // pass's.
    let seeds = |seat: &LaneSeat<'_>| {
        if !matrix_exponential_lane_eligible(seat.model, seat.subject) {
            return None;
        }
        let (fixed, random) = ode::seed_joint_higher_order_through_directed(
            seat.model,
            seat.eta,
            max_order,
            policy,
            fixed_direction,
        );
        if dose_events::styles::seeded(seat.model, &fixed, &random).is_some() {
            return None;
        }
        matrix_exponential::lane_seed(seat.model, &fixed, &random, &columns.endpoints)
    };
    seats_in_lanes(
        seats,
        seeds,
        shape,
        |group, group_seeds| {
            Some(
                run::<L, HigherOrderDual>(columns, group, group_seeds)
                    .into_iter()
                    .zip(group)
                    .map(|(rows, seat)| {
                        rows.map(|rows| {
                            read_out(seat, rows, |prediction, dual| {
                                // As the per-subject pass returns its rows: a third-order pass
                                // drops the fourth-order tensor.
                                PredictionJointHigherOrderSensitivity {
                                    prediction,
                                    dual: if max_order == 3 {
                                        dual.truncate_to_third_order()
                                    } else {
                                        dual
                                    },
                                }
                            })
                        })
                    })
                    .collect(),
            )
        },
        per_subject,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::carrier::{CarrierChoice, SECOND_ORDER_FIXED_MAX};
    use crate::lane_seats::conformance::{
        at_lane_count, conforms, dose_over, observation, start, stop, Passes, Rows,
    };
    use crate::second_order_pass::lanes::matrix_exponential_in_lanes;
    use crate::second_order_pass::matrix_exponential as scalar_second_order;
    use mantra_data::{CensoringDirection, DoseAdministration, EventKind};
    use mantra_model::load_model_package;

    /// The `matrix_exponential` passes as the conformance check calls them.
    fn passes() -> Passes<'static> {
        Passes {
            second_order: &|seat, seeding| {
                scalar_second_order(
                    seat.model,
                    seat.subject,
                    seat.eta,
                    seeding,
                    None,
                    CarrierChoice::ByWidth,
                )
            },
            second_order_in_lanes: &|lanes, columns, group, seeding| {
                at_lane_count!(
                    lanes,
                    matrix_exponential_in_lanes,
                    (columns, group, seeding)
                )
            },
            higher_order_in_lanes: &|lanes,
                                     columns,
                                     group,
                                     (max_order, policy, direction),
                                     per_subject| {
                at_lane_count!(
                    lanes,
                    higher_order,
                    (columns, group, max_order, policy, direction, per_subject)
                )
            },
            first_order_in_lanes: &|lanes, columns, group, per_subject| {
                at_lane_count!(
                    lanes,
                    crate::first_order_lanes::matrix_exponential_in_lanes,
                    (columns, group, per_subject)
                )
            },
        }
    }

    /// Issue #17: the lane form of the `matrix_exponential` passes returns, for every subject,
    /// the rows the scalar pass returns, bit for bit, at every lane count. The subjects of a case
    /// share a record count and nothing else: at one step one lane doses the depot, another
    /// starts or stops an inflow, another reads out, another has not moved in time, and their
    /// intervals scale the generator to different depths. One subject's stream is an error in
    /// the scalar loop and one cannot be run in a lane; both must come back as the scalar pass
    /// returns them.
    #[test]
    fn a_matrix_exponential_lane_pass_returns_the_scalar_passes_rows_for_every_subject() {
        let (iv, extravascular) = (DoseAdministration::Iv, DoseAdministration::Extravascular);
        let oral = |amount| EventKind::ExtravascularDose { amount };
        let bolus = |amount| EventKind::BolusDose { amount };
        let reset = |compartments: &[&str]| EventKind::Reset {
            compartments: compartments.iter().map(|name| name.to_string()).collect(),
            assignment: None,
            steady_state: None,
        };

        // A depot, a central and a peripheral compartment, with an intravenous route into
        // central and an extravascular one into the depot.
        let plan = load_model_package(include_bytes!(
            "../../../fixtures/two_compartment_depot_matrix_exponential_multi_route.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        assert!(
            plan.fixed_parameter_ids.len() + plan.eta_dimension() <= SECOND_ORDER_FIXED_MAX,
            "the joint second-order pass of this case has a lane carrier"
        );
        let subjects: Vec<(&str, Rows)> = vec![
            (
                "1 oral",
                vec![
                    (0.0, None, oral(100.0)),
                    (0.5, None, observation(1.0)),
                    (3.0, None, observation(2.0)),
                    (12.0, None, oral(80.0)),
                    (13.0, None, observation(3.0)),
                    (
                        14.0,
                        None,
                        EventKind::CensoredObservation {
                            direction: CensoringDirection::Left,
                            lloq: Some(0.1),
                            uloq: None,
                        },
                    ),
                    (15.0, None, EventKind::MissingObservation),
                    (24.0, None, observation(4.0)),
                ],
            ),
            (
                "2 bolus then infusion",
                vec![
                    (0.0, None, bolus(50.0)),
                    (1.0, None, observation(1.0)),
                    (2.0, None, start(10.0, iv)),
                    (3.0, None, observation(2.0)),
                    (4.0, Some(0), stop(10.0, iv)),
                    (4.0, Some(1), observation(3.0)),
                    (6.0, None, observation(4.0)),
                    (
                        7.0,
                        None,
                        EventKind::ExcludedObservation {
                            value: Some(2.0),
                            reason: "protocol deviation".into(),
                        },
                    ),
                ],
            ),
            (
                "3 infusion from the start, then both routes at once, read far out",
                vec![
                    (0.0, Some(0), start(4.0, iv)),
                    (0.0, Some(1), observation(1.0)),
                    (1.0, None, observation(2.0)),
                    (2.0, Some(0), stop(4.0, iv)),
                    (2.0, Some(1), bolus(20.0)),
                    (2.0, Some(2), oral(35.0)),
                    (5.0, None, observation(4.0)),
                    (900.0, None, observation(5.0)),
                ],
            ),
            (
                // Its first two read-outs are of amounts no step has touched: the declared
                // amount, then that amount with a dose added.
                "4 a read-out before the dose, one at the dose and one an instant after",
                vec![
                    (0.0, Some(0), observation(1.0)),
                    (0.0, Some(1), bolus(60.0)),
                    (0.0, Some(2), observation(2.0)),
                    (1.0e-7, None, observation(3.0)),
                    (3.0, None, oral(30.0)),
                    (3.5, None, observation(4.0)),
                    (5.0, None, observation(5.0)),
                    (8.0, None, observation(6.0)),
                ],
            ),
            (
                // This kernel floors what is left at zero and reports nothing.
                "5 an infusion stopped at more than its rate",
                vec![
                    (0.0, None, start(5.0, iv)),
                    (1.0, None, observation(1.0)),
                    (2.0, None, stop(9.0, iv)),
                    (3.0, None, observation(2.0)),
                    (4.0, None, observation(3.0)),
                    (5.0, None, observation(4.0)),
                    (6.0, None, observation(5.0)),
                    (7.0, None, observation(6.0)),
                ],
            ),
            (
                "6 a reset",
                vec![
                    (0.0, None, bolus(40.0)),
                    (1.0, None, observation(1.0)),
                    (2.0, None, reset(&[])),
                    (3.0, None, oral(40.0)),
                    (4.0, None, observation(2.0)),
                    (5.0, None, observation(3.0)),
                    (6.0, None, observation(4.0)),
                    (7.0, None, observation(5.0)),
                ],
            ),
            (
                "7 a unified dose given over two hours",
                vec![
                    (0.0, None, dose_over(iv, 100.0, 2.0)),
                    (0.5, None, observation(1.0)),
                    (1.0, None, observation(2.0)),
                    (3.0, None, observation(3.0)),
                    (4.0, None, observation(4.0)),
                    (6.0, None, observation(5.0)),
                    (9.0, None, observation(6.0)),
                ],
            ),
            (
                "8 a reset of a compartment the model does not have",
                vec![
                    (0.0, None, bolus(40.0)),
                    (1.0, None, observation(1.0)),
                    (2.0, None, reset(&["Nowhere"])),
                    (3.0, None, oral(40.0)),
                    (4.0, None, observation(2.0)),
                    (5.0, None, observation(3.0)),
                    (6.0, None, observation(4.0)),
                    (7.0, None, observation(5.0)),
                ],
            ),
            (
                "9 two constant-rate inputs into the depot that overlap",
                vec![
                    (0.0, None, start(5.0, extravascular)),
                    (1.0, None, start(3.0, extravascular)),
                    (2.0, None, observation(1.0)),
                    (4.0, None, stop(5.0, extravascular)),
                    (5.0, None, stop(3.0, extravascular)),
                    (9.0, None, observation(2.0)),
                    (10.0, None, observation(3.0)),
                    (40.0, None, observation(4.0)),
                ],
            ),
        ];
        conforms(
            "a depot and two compartments, two routes",
            &plan,
            &subjects,
            &[true, true, true, true, true, false, true, false, true],
            (7, "reset names compartment"),
            &passes(),
        );
    }
}
