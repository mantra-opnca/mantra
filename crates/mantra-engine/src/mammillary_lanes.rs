//! The `mammillary_linear` kernel pass of several subjects at once, one subject per lane
//! (issue #17): the seeds of the shared lane loop for the mammillary kernel, on the plan
//! `lane_seats` describes.
//!
//! A subject's seed is what the scalar loop holds before its first record
//! (`mammillary::lane_seed`), its spectral decomposition included: the decomposition is formed
//! per subject by the scalar functions, whose roots branch on values, and gathered. Only the
//! step and the doses run in lanes.
//!
//! The lane pass is for the kernels whose state is stepped record by record: central dosing and
//! depots. A kernel with an absorption model reads each dose back from a history, which is
//! another loop, and stays per subject.
//!
//! `JetAlgebra` is named by path here and not imported (see `mantra_model::lanes`).

use crate::kernel_steps::mammillary::{lane_executable, MammillaryLanes};
use crate::lane_seats::{read_out, run_lanes, seat_of, seats_in_lanes, LaneSeat, SeatPass};
use crate::prepared::{RecordKind, StreamColumns};
use crate::{
    dose_events, dose_route, initial_state, mammillary, PredictionJointHigherOrderSensitivity,
};
use mantra_data::SubjectEvents;
use mantra_model::lanes::{LaneCarrier, Laned};
use mantra_model::{
    CompiledComponent, DualNumber, ExecutableModelPlan, GradingPolicy, HigherOrderDual,
    MammillaryDosing,
};
use mantra_types::Result;

/// Whether a lane pass can run `subject`'s `mammillary_linear` stream under `model`: the kernel
/// steps its doses through its state (no absorption model), the plan's parameters hold over the
/// whole stream (no series-backed covariate), every dose is lowered before execution, and every
/// record is one the lane loop executes and the plan's route table admits. Anything else is the
/// scalar loop's, including every stream it reports an error for.
pub(crate) fn mammillary_lane_eligible(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> bool {
    let CompiledComponent::MammillaryLinear(kernel) = &model.kernel else {
        return false;
    };
    if matches!(kernel.dosing, MammillaryDosing::Absorption { .. })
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

/// What the seeds of one lane pass share: the width of the pass, the number of modes and
/// compartments, and the depots with the doses each takes.
pub(crate) type Shape = (usize, usize, usize, usize, Vec<usize>, Vec<usize>);

pub(crate) fn shape<C: DualNumber>(seed: &MammillaryLanes<C>) -> Shape {
    let depots = |targets: &[(usize, C)]| targets.iter().map(|(depot, _)| *depot).collect();
    (
        seed.central_volume.dimension(),
        seed.eigenvalues.len(),
        seed.compartments.len(),
        seed.depot_rates.len(),
        depots(&seed.bolus_targets),
        depots(&seed.zero_order_targets),
    )
}

/// One lane pass of `L` lanes over the lane form of `C`: each seat's read-outs as
/// `(stream index of the record, central / v)` in step order, or `None` for a seat whose lane
/// faulted. `seats` and `seeds` hold at most `L` subjects of one record count and one [`shape`].
pub(crate) fn run<const L: usize, C>(
    columns: &StreamColumns,
    seats: &[&LaneSeat<'_>],
    seeds: &[&MammillaryLanes<C>],
) -> Vec<Option<Vec<(usize, C)>>>
where
    C: DualNumber + Laned<L>,
{
    let gather = |entry: &dyn Fn(&MammillaryLanes<C>) -> &C| {
        <C::Lanes as LaneCarrier>::from_lanes(|lane| {
            entry(seeds[seat_of(seats.len(), lane)]).clone()
        })
    };
    let first = seeds[0];
    let each = |count: usize, entry: &dyn Fn(&MammillaryLanes<C>, usize) -> &C| -> Vec<C::Lanes> {
        (0..count)
            .map(|index| gather(&|seed| entry(seed, index)))
            .collect()
    };
    let size = first.compartments.len();
    let kernel = MammillaryLanes::<C::Lanes> {
        central_volume: gather(&|seed| &seed.central_volume),
        eigenvalues: each(first.eigenvalues.len(), &|seed, mode| {
            &seed.eigenvalues[mode]
        }),
        projectors: (0..first.projectors.len())
            .map(|mode| {
                (0..size)
                    .map(|row| each(size, &|seed, col| &seed.projectors[mode][row][col]))
                    .collect()
            })
            .collect(),
        depot_rates: each(first.depot_rates.len(), &|seed, depot| {
            &seed.depot_rates[depot]
        }),
        bolus_targets: first
            .bolus_targets
            .iter()
            .enumerate()
            .map(|(at, (depot, _))| (*depot, gather(&|seed| &seed.bolus_targets[at].1)))
            .collect(),
        zero_order_targets: first
            .zero_order_targets
            .iter()
            .enumerate()
            .map(|(at, (depot, _))| (*depot, gather(&|seed| &seed.zero_order_targets[at].1)))
            .collect(),
        compartments: each(size, &|seed, index| &seed.compartments[index]),
        infusion_rate: gather(&|seed| &seed.infusion_rate),
        depot_amounts: each(first.depot_amounts.len(), &|seed, depot| {
            &seed.depot_amounts[depot]
        }),
        depot_forcing_rate: each(first.depot_forcing_rate.len(), &|seed, depot| {
            &seed.depot_forcing_rate[depot]
        }),
    };
    run_lanes(columns, seats, kernel)
}

/// [`run`] over the seats that have a seed of the first seeded seat's [`shape`]; a seat with no
/// seed, or one of another shape, has no rows.
pub(crate) fn run_seeded<const L: usize, C>(
    columns: &StreamColumns,
    seats: &[&LaneSeat<'_>],
    seeds: &[Option<MammillaryLanes<C>>],
) -> Vec<Option<Vec<(usize, C)>>>
where
    C: DualNumber + Laned<L>,
{
    let mut rows: Vec<Option<Vec<(usize, C)>>> = seats.iter().map(|_| None).collect();
    let Some(first) = seeds.iter().flatten().next().map(shape) else {
        return rows;
    };
    let seeded: Vec<(usize, &MammillaryLanes<C>)> = seeds
        .iter()
        .enumerate()
        .filter_map(|(at, seed)| Some((at, seed.as_ref()?)))
        .filter(|(_, seed)| shape(seed) == first)
        .collect();
    let group: Vec<&LaneSeat<'_>> = seeded.iter().map(|&(at, _)| seats[at]).collect();
    let group_seeds: Vec<&MammillaryLanes<C>> = seeded.iter().map(|&(_, seed)| seed).collect();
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
    // A seed the scalar functions report an error for, or a dose context, is the per-subject
    // pass's.
    let seeds = |seat: &LaneSeat<'_>| {
        if !mammillary_lane_eligible(seat.model, seat.subject) {
            return None;
        }
        let CompiledComponent::MammillaryLinear(kernel) = &seat.model.kernel else {
            return None;
        };
        let values = seat
            .model
            .joint_higher_order_mammillary_values_seeded(seat.eta, &seeding)
            .ok()?;
        // As the per-subject pass seeds: a third-order pass drops the fourth-order tensor of the
        // declared amounts.
        let initial: Vec<Option<HigherOrderDual>> = initial_state::joint_higher_order(
            seat.model,
            seat.eta,
            max_order,
            policy,
            fixed_direction,
        )
        .ok()?
        .into_iter()
        .map(|amount| {
            amount.map(|value| {
                if max_order == 3 {
                    value.truncate_to_third_order()
                } else {
                    value
                }
            })
        })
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
        mammillary::lane_seed(values, kernel, &initial)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::carrier::{CarrierChoice, SecondOrderPrediction, SECOND_ORDER_FIXED_MAX};
    use crate::prepared::PreparedPopulation;
    use crate::second_order_pass::lanes::mammillary_in_lanes;
    use crate::second_order_pass::{mammillary as scalar_second_order, SecondOrderSeeding};
    use crate::simulate_subject_with_joint_derivatives_through_order_directed;
    use mantra_data::{
        compile_events, CensoringDirection, DoseAdministration, EventKind, EventRecord,
    };
    use mantra_model::{load_model_package, GenericOdeSolverPolicy};
    use mantra_types::SubjectId;
    use std::collections::BTreeSet;

    type Rows = Vec<(f64, Option<i32>, EventKind)>;

    /// A NaN is one value: its sign and payload are not a property of the computation.
    fn bits(value: f64) -> u64 {
        if value.is_nan() {
            f64::NAN.to_bits()
        } else {
            value.to_bits()
        }
    }

    fn shown(result: &Result<Vec<SecondOrderPrediction>>) -> Vec<String> {
        match result {
            Err(error) => vec![format!("error: {error}")],
            Ok(rows) => rows
                .iter()
                .map(|row| {
                    let entries: Vec<u64> = std::iter::once(row.prediction.prediction)
                        .chain(row.gradient.iter().copied())
                        .chain(row.hessian.iter().flatten().copied())
                        .map(bits)
                        .collect();
                    format!("{:?} {entries:?}", row.prediction)
                })
                .collect(),
        }
    }

    fn shown_higher(result: &Result<Vec<PredictionJointHigherOrderSensitivity>>) -> Vec<String> {
        match result {
            Err(error) => vec![format!("error: {error}")],
            Ok(rows) => rows
                .iter()
                .map(|row| {
                    let dual = &row.dual;
                    let entries: Vec<u64> = std::iter::once(dual.value)
                        .chain(dual.d1.iter().copied())
                        .chain(dual.d2.as_flat_slice().iter().copied())
                        .chain(dual.d3.as_packed_slice().iter().copied())
                        .chain(dual.d4.as_packed_slice().iter().copied())
                        .map(bits)
                        .collect();
                    format!(
                        "{:?} order {} {:?} {:?} {entries:?}",
                        row.prediction,
                        dual.max_order,
                        dual.d3.grading(),
                        dual.d4.grading()
                    )
                })
                .collect(),
        }
    }

    /// The lane passes of `plan` over `subjects` against the scalar passes, second order in both
    /// coordinates and fourth order as the closures ask for it, at 1, 2, 4 and 8 lanes.
    /// `in_lane` says which subjects a lane pass computes; `error` names the one whose stream is
    /// an error in the scalar loop and a word of that error.
    fn conforms(
        name: &str,
        plan: &ExecutableModelPlan,
        subjects: &[(&str, Rows)],
        in_lane: &[bool],
        error: (usize, &str),
    ) {
        let mut records = Vec::new();
        for (subject, rows) in subjects {
            for (time, order, event) in rows {
                records.push(EventRecord {
                    endpoint: None,
                    subject: SubjectId((*subject).into()),
                    time: *time,
                    order: *order,
                    source_row: records.len(),
                    event: event.clone(),
                });
            }
        }
        let population = compile_events(&records).unwrap();
        // The names sort in the order the cases are listed, so the population keeps it.
        for (subject, (listed, _)) in population.subjects.iter().zip(subjects) {
            assert_eq!(subject.subject.0, *listed, "{name}");
        }
        let etas: Vec<Vec<f64>> = (0..population.subjects.len())
            .map(|i| {
                (0..plan.eta_dimension())
                    .map(|k| 0.1 - 0.05 * i as f64 + 0.02 * k as f64)
                    .collect()
            })
            .collect();
        let prepared = PreparedPopulation::new(&population.subjects);
        let columns = prepared.lowered_columns().unwrap();
        let steps = columns.rows(0).len();
        for (subject, (listed, _)) in subjects.iter().enumerate() {
            assert_eq!(columns.rows(subject).len(), steps, "{name}: {listed}");
        }
        // Control: the lanes do not share control flow. At some step the subjects hold more than
        // two kinds of record between them, and at some step one has not moved in time while
        // another has.
        let at = |subject: usize, step: usize| {
            let first = columns.rows(subject).start;
            first + columns.step_order[first + step] as usize
        };
        assert!(
            (0..steps).any(|step| {
                let kinds: BTreeSet<RecordKind> = (0..columns.subjects())
                    .map(|subject| columns.kind[at(subject, step)])
                    .collect();
                kinds.len() > 2
            }),
            "{name}"
        );
        assert!(
            (1..steps).any(|step| {
                let still: BTreeSet<bool> = (0..columns.subjects())
                    .map(|s| columns.time[at(s, step)] == columns.time[at(s, step - 1)])
                    .collect();
                still.len() == 2
            }),
            "{name}"
        );

        let seats: Vec<LaneSeat<'_>> = population
            .subjects
            .iter()
            .zip(&etas)
            .enumerate()
            .map(|(column, (subject, eta))| LaneSeat {
                model: plan,
                subject,
                eta,
                column,
            })
            .collect();

        for seeding in [SecondOrderSeeding::Eta, SecondOrderSeeding::Joint] {
            let scalar: Vec<Vec<String>> = seats
                .iter()
                .map(|seat| {
                    shown(&scalar_second_order(
                        seat.model,
                        seat.subject,
                        seat.eta,
                        seeding,
                        None,
                        CarrierChoice::ByWidth,
                    ))
                })
                .collect();
            // Controls on the reference: the error and the rows are what the cases were built
            // for, and no two subjects have the same rows.
            assert!(
                scalar[error.0][0].contains(error.1),
                "{name}: {:?}",
                scalar[error.0]
            );
            for (rows, (listed, _)) in scalar.iter().zip(subjects) {
                assert!(
                    rows.len() > 1 || rows[0].starts_with("error"),
                    "{name}: {listed}"
                );
            }
            let distinct: BTreeSet<&Vec<String>> = scalar.iter().collect();
            assert_eq!(distinct.len(), scalar.len(), "{name}");
            // A pass wider than the widest fixed-width carrier has no lane carrier.
            let width = match seeding {
                SecondOrderSeeding::Eta => plan.eta_dimension(),
                _ => plan.fixed_parameter_ids.len() + plan.eta_dimension(),
            };
            let expected: Vec<bool> = in_lane
                .iter()
                .map(|&laned| laned && width <= SECOND_ORDER_FIXED_MAX)
                .collect();

            macro_rules! at_lanes {
                ($($lanes:literal),*) => {$(
                    let laned: Vec<_> = seats
                        .chunks($lanes)
                        .flat_map(|group| mammillary_in_lanes::<$lanes>(&columns, group, seeding))
                        .collect();
                    assert_eq!(
                        laned.iter().map(|pass| pass.in_lane).collect::<Vec<_>>(),
                        expected,
                        "{name}: {seeding:?}, {} lanes",
                        $lanes
                    );
                    for ((laned, scalar), (listed, _)) in laned.iter().zip(&scalar).zip(subjects) {
                        assert_eq!(
                            &shown(&laned.rows),
                            scalar,
                            "{name}, {listed}: {seeding:?}, {} lanes",
                            $lanes
                        );
                    }
                )*};
            }
            at_lanes!(1, 2, 4, 8);
        }

        let direction: Vec<f64> = (0..plan.fixed_parameter_ids.len())
            .map(|i| 0.3 - 0.2 * i as f64)
            .collect();
        for (max_order, policy, direction) in [
            (4, GradingPolicy::Hessian, None),
            (4, GradingPolicy::Dense, None),
            (3, GradingPolicy::Gradient, None),
            (4, GradingPolicy::HessianVector, Some(direction.as_slice())),
        ] {
            let per_subject = |seat: &LaneSeat<'_>| {
                simulate_subject_with_joint_derivatives_through_order_directed(
                    seat.model,
                    seat.subject,
                    seat.eta,
                    max_order,
                    policy,
                    direction,
                    GenericOdeSolverPolicy::default(),
                )
            };
            let scalar: Vec<Vec<String>> = seats
                .iter()
                .map(|seat| shown_higher(&per_subject(seat)))
                .collect();
            assert!(scalar[error.0][0].contains(error.1), "{name}");
            let distinct: BTreeSet<&Vec<String>> = scalar.iter().collect();
            assert_eq!(distinct.len(), scalar.len(), "{name}");
            macro_rules! at_lanes {
                ($($lanes:literal),*) => {$(
                    let laned: Vec<_> = seats
                        .chunks($lanes)
                        .flat_map(|group| {
                            higher_order::<$lanes>(
                                &columns,
                                group,
                                max_order,
                                policy,
                                direction,
                                per_subject,
                            )
                        })
                        .collect();
                    assert_eq!(
                        laned.iter().map(|pass| pass.in_lane).collect::<Vec<_>>(),
                        in_lane,
                        "{name}: order {max_order}, {policy:?}, {} lanes",
                        $lanes
                    );
                    for ((laned, scalar), (listed, _)) in laned.iter().zip(&scalar).zip(subjects) {
                        assert_eq!(
                            &shown_higher(&laned.rows),
                            scalar,
                            "{name}, {listed}: order {max_order}, {policy:?}, {} lanes",
                            $lanes
                        );
                    }
                )*};
            }
            at_lanes!(1, 2, 4, 8);
        }
    }

    fn observation(value: f64) -> EventKind {
        EventKind::Observation { value }
    }

    fn start(rate: f64, administration: DoseAdministration) -> EventKind {
        EventKind::InfusionStart {
            rate,
            administration,
        }
    }

    fn stop(rate: f64, administration: DoseAdministration) -> EventKind {
        EventKind::InfusionStop {
            rate,
            administration,
        }
    }

    fn dose_over(administration: DoseAdministration, amount: f64, duration: f64) -> EventKind {
        EventKind::Dose {
            administration,
            amount: Some(amount),
            rate: None,
            duration: Some(duration),
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        }
    }

    /// Issue #17: the lane form of the mammillary passes returns, for every subject, the rows the
    /// scalar pass returns, bit for bit, at every lane count. The subjects of a case share a
    /// record count and nothing else: at one step one lane doses a depot, another starts or
    /// stops an infusion, another reads out, another has not moved in time. In each case one
    /// subject's stream is an error in the scalar loop and one cannot be run in a lane; both
    /// must come back as the scalar pass returns them.
    #[test]
    fn a_mammillary_lane_pass_returns_the_scalar_passes_rows_for_every_subject() {
        let (iv, extravascular) = (DoseAdministration::Iv, DoseAdministration::Extravascular);
        let oral = |amount| EventKind::ExtravascularDose { amount };
        let bolus = |amount| EventKind::BolusDose { amount };
        let reset = || EventKind::Reset {
            compartments: Vec::new(),
        };

        // Four compartments, an intravenous route into central and a depot.
        let plan = load_model_package(include_bytes!(
            "../../../fixtures/mammillary_multi_route_depot.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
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
                "3 infusion from the start, then both routes at once",
                vec![
                    (0.0, Some(0), start(4.0, iv)),
                    (0.0, Some(1), observation(1.0)),
                    (1.0, None, observation(2.0)),
                    (2.0, Some(0), stop(4.0, iv)),
                    (2.0, Some(1), bolus(20.0)),
                    (2.0, Some(2), oral(35.0)),
                    (5.0, None, observation(4.0)),
                    (90.0, None, observation(5.0)),
                ],
            ),
            (
                "4 a read-out before the dose and one an instant after",
                vec![
                    (0.0, Some(0), observation(1.0)),
                    (0.0, Some(1), oral(60.0)),
                    (1.0e-7, None, observation(2.0)),
                    (2.0, None, observation(3.0)),
                    (3.0, None, bolus(30.0)),
                    (3.5, None, observation(4.0)),
                    (5.0, None, observation(5.0)),
                    (8.0, None, observation(6.0)),
                ],
            ),
            (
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
                    (2.0, None, reset()),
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
        ];
        conforms(
            "four compartments, two routes",
            &plan,
            &subjects,
            &[true, true, true, true, false, false, true],
            (4, "infusion stop exceeds active rate"),
        );

        // Two compartments and one depot that takes a fraction of an instantaneous dose and of a
        // constant-rate one: the checked-in zero-order depot model with the fraction added.
        let mut package: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/mammillary_dual_absorption.model.json"
        ))
        .unwrap();
        {
            let model = &mut package["scientific_model"];
            let mut fraction = model["parameters"]
                .as_array()
                .unwrap()
                .iter()
                .find(|parameter| parameter["id"] == "KA")
                .unwrap()
                .clone();
            fraction["id"] = "FR".into();
            fraction["unit"]["symbol"] = "1".into();
            fraction["value"] = 0.6.into();
            model["parameters"].as_array_mut().unwrap().push(fraction);
            model["individual_parameters"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!({
                    "id": "FR_i",
                    "unit": {"symbol": "1"},
                    "expression": {"op": "fixed", "id": "FR"},
                }));
            let depot = &mut model["components"][0]["dosing"]["depots"][0];
            depot["dosing"] = "both".into();
            depot["dose_fraction"] = "FR_i".into();
        }
        let plan = load_model_package(&serde_json::to_vec(&package).unwrap())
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
                "1 instantaneous doses",
                vec![
                    (0.0, None, oral(100.0)),
                    (0.5, None, observation(1.0)),
                    (6.0, None, oral(40.0)),
                    (7.0, None, observation(2.0)),
                    (30.0, None, observation(3.0)),
                    (31.0, None, EventKind::MissingObservation),
                ],
            ),
            (
                "2 two constant-rate inputs that overlap",
                vec![
                    (0.0, None, start(5.0, extravascular)),
                    (1.0, None, start(3.0, extravascular)),
                    (2.0, None, observation(1.0)),
                    (4.0, None, stop(5.0, extravascular)),
                    (5.0, None, stop(3.0, extravascular)),
                    (9.0, None, observation(2.0)),
                ],
            ),
            (
                "3 a unified dose given over four hours, read at its end",
                vec![
                    (0.0, None, dose_over(extravascular, 20.0, 4.0)),
                    (2.0, None, observation(1.0)),
                    (4.0, Some(1), observation(2.0)),
                    (4.0, Some(2), observation(3.0)),
                    (12.0, None, observation(4.0)),
                ],
            ),
            (
                "4 a constant-rate input stopped at more than its rate",
                vec![
                    (0.0, None, start(5.0, extravascular)),
                    (1.0, None, observation(1.0)),
                    (2.0, None, stop(9.0, extravascular)),
                    (3.0, None, observation(2.0)),
                    (4.0, None, observation(3.0)),
                    (5.0, None, observation(4.0)),
                ],
            ),
            (
                "5 both kinds of dose at one time",
                vec![
                    (0.0, Some(0), observation(1.0)),
                    (0.0, Some(1), oral(30.0)),
                    (0.0, Some(2), start(2.0, extravascular)),
                    (3.0, None, observation(2.0)),
                    (6.0, None, stop(2.0, extravascular)),
                    (8.0, None, observation(3.0)),
                ],
            ),
            (
                "6 a reset",
                vec![
                    (0.0, None, oral(40.0)),
                    (1.0, None, observation(1.0)),
                    (2.0, None, reset()),
                    (3.0, None, oral(40.0)),
                    (4.0, None, observation(2.0)),
                    (5.0, None, observation(3.0)),
                ],
            ),
        ];
        conforms(
            "a depot taking a fraction of both kinds of dose",
            &plan,
            &subjects,
            &[true, true, true, false, true, false],
            (3, "infusion stop exceeds active rate"),
        );

        // One compartment and two depots that split an instantaneous dose between them.
        let plan = load_model_package(include_bytes!(
            "../../../fixtures/mammillary_multi_depot_absorption.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let subjects: Vec<(&str, Rows)> = vec![
            (
                "1 one dose",
                vec![
                    (0.0, None, oral(100.0)),
                    (0.5, None, observation(1.0)),
                    (3.0, None, observation(2.0)),
                    (24.0, None, observation(3.0)),
                ],
            ),
            (
                "2 two doses, the second at a read-out",
                vec![
                    (0.0, None, oral(50.0)),
                    (2.0, Some(0), observation(1.0)),
                    (2.0, Some(1), oral(70.0)),
                    (5.0, None, observation(2.0)),
                ],
            ),
            (
                "3 a dose this kernel has no route for",
                vec![
                    (0.0, None, bolus(50.0)),
                    (1.0, None, observation(1.0)),
                    (2.0, None, observation(2.0)),
                    (3.0, None, observation(3.0)),
                ],
            ),
            (
                "4 read-outs before any dose",
                vec![
                    (0.0, None, observation(1.0)),
                    (1.0, Some(0), observation(2.0)),
                    (1.0, Some(1), oral(20.0)),
                    (9.0, None, observation(3.0)),
                ],
            ),
        ];
        conforms(
            "two depots sharing a dose",
            &plan,
            &subjects,
            &[true, true, false, true],
            (2, "error"),
        );
    }
}
