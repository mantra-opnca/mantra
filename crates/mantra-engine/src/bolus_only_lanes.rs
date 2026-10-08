//! The kernel passes of the bolus-only one-compartment kernels (`one_compartment_michaelis_menten`
//! and `one_compartment_zero_order_elimination`) of several subjects at once, one subject per
//! lane (issue #17): the seeds of the shared lane loop for those kernels, on the plan
//! `lane_seats` describes.
//!
//! `JetAlgebra` is named by path here and not imported (see `mantra_model::lanes`).

use crate::kernel_steps::bolus_only::{lane_executable, BolusOnlyLanes, Elimination};
use crate::lane_seats::{read_out, run_lanes, seat_of, seats_in_lanes, LaneSeat, SeatPass};
use crate::prepared::{RecordKind, StreamColumns};
use crate::{
    dose_events, dose_route, initial_state, michaelis_menten, zero_order_elimination,
    PredictionJointHigherOrderSensitivity,
};
use mantra_data::SubjectEvents;
use mantra_model::lanes::{LaneCarrier, Laned};
use mantra_model::{
    CompiledComponent, DualNumber, ExecutableModelPlan, GradingPolicy, HigherOrderDual,
};
use mantra_types::Result;

/// Whether a lane pass can run `subject`'s stream under `model`, a plan of one of the two
/// bolus-only kernels: the plan reads no series-backed covariate, every dose is lowered before
/// execution, and every record is one the lane loop executes and the plan's route table admits. Anything else is the scalar loop's,
/// including every stream it reports an error for.
pub(crate) fn bolus_only_lane_eligible(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> bool {
    if !matches!(
        model.kernel,
        CompiledComponent::OneCompartmentMichaelisMenten(_)
            | CompiledComponent::OneCompartmentZeroOrderElimination(_)
    ) || !model.series_backed_covariates.is_empty()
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

/// What a lane pass seeds one subject's lane with: the parameters and amount the scalar loop of
/// `model`'s kernel holds before the subject's first record, under `values` (in the kernel's
/// own order) and `initial`. `None` for a plan of another kernel.
pub(crate) fn lane_seed<C: DualNumber>(
    model: &ExecutableModelPlan,
    values: Vec<C>,
    initial: &[Option<C>],
) -> Option<BolusOnlyLanes<C>> {
    let (elimination, volume) = match &model.kernel {
        CompiledComponent::OneCompartmentMichaelisMenten(_) => {
            let (vmax, km, volume) = michaelis_menten::unpack(values);
            (
                Elimination::MichaelisMenten {
                    vmax,
                    km,
                    carries_sensitivity: michaelis_menten::baseline_carries_sensitivity(model),
                },
                volume,
            )
        }
        CompiledComponent::OneCompartmentZeroOrderElimination(_) => {
            let (k0, volume) = zero_order_elimination::unpack(values);
            (Elimination::ZeroOrder { k0 }, volume)
        }
        _ => return None,
    };
    let central = initial_state::amount_or_zero(initial, 0, volume.dimension());
    Some(BolusOnlyLanes {
        elimination,
        volume,
        central,
    })
}

/// What the seeds of one lane pass share: the width of the pass and how the kernel eliminates.
pub(crate) fn shape<C: DualNumber>(seed: &BolusOnlyLanes<C>) -> (usize, u8) {
    let kinetics = match &seed.elimination {
        Elimination::MichaelisMenten {
            carries_sensitivity,
            ..
        } => u8::from(*carries_sensitivity),
        Elimination::ZeroOrder { .. } => 2,
    };
    (seed.volume.dimension(), kinetics)
}

/// One lane pass of `L` lanes over the lane form of `C`: each seat's read-outs as
/// `(stream index of the record, central / v)` in step order, or `None` for a seat whose lane
/// faulted. `seats` and `seeds` hold at most `L` subjects of one record count and one [`shape`].
pub(crate) fn run<const L: usize, C>(
    columns: &StreamColumns,
    seats: &[&LaneSeat<'_>],
    seeds: &[&BolusOnlyLanes<C>],
) -> Vec<Option<Vec<(usize, C)>>>
where
    C: DualNumber + Laned<L>,
{
    let gather = |entry: &dyn Fn(&BolusOnlyLanes<C>) -> &C| {
        <C::Lanes as LaneCarrier>::from_lanes(|lane| {
            entry(seeds[seat_of(seats.len(), lane)]).clone()
        })
    };
    let elimination = match &seeds[0].elimination {
        Elimination::MichaelisMenten {
            carries_sensitivity,
            ..
        } => {
            let of = |seed: &BolusOnlyLanes<C>, vmax: bool| match &seed.elimination {
                Elimination::MichaelisMenten { vmax: v, km, .. } => {
                    if vmax {
                        v.clone()
                    } else {
                        km.clone()
                    }
                }
                Elimination::ZeroOrder { .. } => unreachable!("one kernel shape per group"),
            };
            let both = |vmax: bool| {
                <C::Lanes as LaneCarrier>::from_lanes(|lane| {
                    of(seeds[seat_of(seats.len(), lane)], vmax)
                })
            };
            Elimination::MichaelisMenten {
                vmax: both(true),
                km: both(false),
                carries_sensitivity: *carries_sensitivity,
            }
        }
        Elimination::ZeroOrder { .. } => Elimination::ZeroOrder {
            k0: <C::Lanes as LaneCarrier>::from_lanes(|lane| {
                match &seeds[seat_of(seats.len(), lane)].elimination {
                    Elimination::ZeroOrder { k0 } => k0.clone(),
                    Elimination::MichaelisMenten { .. } => {
                        unreachable!("one kernel shape per group")
                    }
                }
            }),
        },
    };
    run_lanes(
        columns,
        seats,
        BolusOnlyLanes::<C::Lanes> {
            elimination,
            volume: gather(&|seed| &seed.volume),
            central: gather(&|seed| &seed.central),
        },
    )
}

/// [`run`] over the seats that have a seed of the first seeded seat's [`shape`]; a seat with no
/// seed, or one of another shape, has no rows.
pub(crate) fn run_seeded<const L: usize, C>(
    columns: &StreamColumns,
    seats: &[&LaneSeat<'_>],
    seeds: &[Option<BolusOnlyLanes<C>>],
) -> Vec<Option<Vec<(usize, C)>>>
where
    C: DualNumber + Laned<L>,
{
    let mut rows: Vec<Option<Vec<(usize, C)>>> = seats.iter().map(|_| None).collect();
    let Some(first) = seeds.iter().flatten().next().map(shape) else {
        return rows;
    };
    let seeded: Vec<(usize, &BolusOnlyLanes<C>)> = seeds
        .iter()
        .enumerate()
        .filter_map(|(at, seed)| Some((at, seed.as_ref()?)))
        .filter(|(_, seed)| shape(seed) == first)
        .collect();
    let group: Vec<&LaneSeat<'_>> = seeded.iter().map(|&(at, _)| seats[at]).collect();
    let group_seeds: Vec<&BolusOnlyLanes<C>> = seeded.iter().map(|&(_, seed)| seed).collect();
    for (&(at, _), passed) in seeded
        .iter()
        .zip(run::<L, C>(columns, &group, &group_seeds))
    {
        rows[at] = passed;
    }
    rows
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
    // As the per-subject pass: a third-order pass drops the fourth-order tensor of the declared
    // amounts it starts from and of every row it returns.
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
        if !bolus_only_lane_eligible(seat.model, seat.subject) {
            return None;
        }
        let values = match &seat.model.kernel {
            CompiledComponent::OneCompartmentMichaelisMenten(_) => seat
                .model
                .joint_higher_order_michaelis_menten_values_seeded(seat.eta, &seeding),
            _ => seat
                .model
                .joint_higher_order_zero_order_elimination_values_seeded(seat.eta, &seeding),
        }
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
        lane_seed(seat.model, values, &initial)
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
                                PredictionJointHigherOrderSensitivity {
                                    prediction,
                                    dual: truncate(dual),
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
    use crate::carrier::CarrierChoice;
    use crate::lane_seats::conformance::{
        at_lane_count, conforms, observation, start, Passes, Rows,
    };
    use crate::second_order_pass::lanes::bolus_only_in_lanes;
    use crate::second_order_pass::{michaelis_menten as saturable, zero_order_elimination};
    use mantra_data::{CensoringDirection, DoseAdministration, EventKind};
    use mantra_model::load_model_package;

    /// The bolus-only passes as the conformance check calls them.
    fn passes() -> Passes<'static> {
        Passes {
            second_order: &|seat, seeding| {
                let pass = match &seat.model.kernel {
                    CompiledComponent::OneCompartmentMichaelisMenten(_) => saturable,
                    _ => zero_order_elimination,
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
            second_order_in_lanes: &|lanes, columns, group, seeding| {
                at_lane_count!(lanes, bolus_only_in_lanes, (columns, group, seeding))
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
        }
    }

    /// Six records each, the same for both kernels: boluses and read-outs at different times,
    /// read-outs before anything is dosed, a long gap, an error and a stream no lane can run.
    fn subjects() -> Vec<(&'static str, Rows)> {
        let bolus = |amount| EventKind::BolusDose { amount };
        vec![
            (
                "1 one bolus",
                vec![
                    (0.0, None, bolus(100.0)),
                    (0.5, None, observation(1.0)),
                    (3.0, None, observation(2.0)),
                    (
                        5.0,
                        None,
                        EventKind::CensoredObservation {
                            direction: CensoringDirection::Left,
                            lloq: Some(0.1),
                            uloq: None,
                        },
                    ),
                    (6.0, None, EventKind::MissingObservation),
                    (24.0, None, observation(4.0)),
                ],
            ),
            (
                "2 a second bolus at a read-out",
                vec![
                    (0.0, None, bolus(50.0)),
                    (2.0, Some(0), observation(1.0)),
                    (2.0, Some(1), bolus(70.0)),
                    (2.0, Some(2), observation(2.0)),
                    (9.0, None, observation(3.0)),
                    (
                        10.0,
                        None,
                        EventKind::ExcludedObservation {
                            value: Some(2.0),
                            reason: "protocol deviation".into(),
                        },
                    ),
                ],
            ),
            (
                "3 read-outs before any dose",
                vec![
                    (0.0, None, observation(1.0)),
                    (1.0, None, observation(2.0)),
                    (2.0, Some(0), observation(3.0)),
                    (2.0, Some(1), bolus(20.0)),
                    (3.0, None, observation(4.0)),
                    (7.0, None, observation(5.0)),
                ],
            ),
            (
                "4 a small dose, a long gap and a dose after it",
                vec![
                    (0.0, None, bolus(1.0)),
                    (1.0, None, observation(1.0)),
                    (400.0, None, observation(2.0)),
                    (401.0, None, bolus(30.0)),
                    (402.0, None, observation(3.0)),
                    (410.0, None, observation(4.0)),
                ],
            ),
            (
                "5 a dose by a route the kernel has none for",
                vec![
                    (0.0, None, bolus(50.0)),
                    (1.0, None, observation(1.0)),
                    (2.0, None, start(5.0, DoseAdministration::Iv)),
                    (3.0, None, observation(2.0)),
                    (4.0, None, observation(3.0)),
                    (5.0, None, observation(4.0)),
                ],
            ),
            (
                "6 a reset",
                vec![
                    (0.0, None, bolus(40.0)),
                    (1.0, None, observation(1.0)),
                    (
                        2.0,
                        None,
                        EventKind::Reset {
                            compartments: Vec::new(),
                        },
                    ),
                    (3.0, None, bolus(40.0)),
                    (4.0, None, observation(2.0)),
                    (5.0, None, observation(3.0)),
                ],
            ),
        ]
    }

    /// Issue #17: the lane form of the bolus-only kernels' passes returns, for every subject, the
    /// rows the scalar pass returns, bit for bit, at every lane count: Michaelis-Menten
    /// elimination with and without a baseline that is a parameter, and zero-order elimination,
    /// whose amount runs out and is dosed again.
    #[test]
    fn a_bolus_only_lane_pass_returns_the_scalar_passes_rows_for_every_subject() {
        let compiled = |bytes: &[u8]| {
            load_model_package(bytes)
                .unwrap()
                .package
                .compile()
                .unwrap()
        };
        let in_lane = [true, true, true, true, false, false];

        let saturable = include_bytes!(
            "../../../fixtures/one_compartment_michaelis_menten_multi_dose.model.json"
        );
        conforms(
            "Michaelis-Menten elimination",
            &compiled(saturable),
            &subjects(),
            &in_lane,
            (4, "error"),
            &passes(),
        );

        // The same kernel from a baseline that is a parameter and exactly zero: `KM - 2`, at the
        // fixture's `KM` of 2. The amount is zero until the first dose and its derivative is not.
        let mut package: serde_json::Value = serde_json::from_slice(saturable).unwrap();
        {
            let model = &mut package["scientific_model"];
            let km = model["parameters"]
                .as_array()
                .unwrap()
                .iter()
                .find(|parameter| parameter["id"] == "KM")
                .unwrap()["value"]
                .as_f64()
                .unwrap();
            model["individual_parameters"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!({
                    "id": "A0_i",
                    "unit": {"symbol": "mg"},
                    "expression": {
                        "op": "subtract",
                        "left": {"op": "fixed", "id": "KM"},
                        "right": {"op": "constant", "value": km},
                    },
                }));
            model["components"][0]["initial_state"] =
                serde_json::json!({"central": {"source": "individual", "id": "A0_i"}});
        }
        let plan = compiled(&serde_json::to_vec(&package).unwrap());
        assert!(michaelis_menten::baseline_carries_sensitivity(&plan));
        conforms(
            "Michaelis-Menten elimination from a parameter baseline of zero",
            &plan,
            &subjects(),
            &in_lane,
            (4, "error"),
            &passes(),
        );

        conforms(
            "zero-order elimination",
            &compiled(include_bytes!(
                "../../../fixtures/one_compartment_zero_order_elimination_multi_dose.model.json"
            )),
            &subjects(),
            &in_lane,
            (4, "error"),
            &passes(),
        );
    }
}
