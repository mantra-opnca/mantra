//! Kernel passes over several subjects at once (issue #17).
//!
//! A population-level operation that needs one pass per subject at known random effects asks for
//! all of them here, and gets, for every subject, exactly what the per-subject function returns.
//! How they are computed is this module's business: subjects whose lowered streams have the same
//! number of records, under a kernel with a lane form, go through one lane pass
//! (`one_compartment_lanes`); every other subject goes through the per-subject function. That
//! makes this the one place a wider lane, another kernel's lane form, or a device backend is
//! added.
//!
//! Lanes are an execution choice. They change no result, and whether they are used is the
//! caller's runtime policy, never part of a model.

use crate::one_compartment_lanes::{self, one_compartment_lane_eligible, LaneSeat, SeatPass};
use crate::prepared::{self, StreamColumns};
use crate::second_order_pass::lanes::one_compartment_in_lanes;
use crate::second_order_pass::SecondOrderSeeding;
use crate::{
    reject_group_level_random_effects, reject_non_subject_residual_effect_bindings,
    reject_occasion_level_random_effects,
    simulate_subject_with_joint_derivatives_through_order_directed,
    simulate_subject_with_joint_second_order_sensitivities, PredictionJointHigherOrderSensitivity,
    PredictionJointSecondOrderSensitivity,
};
use mantra_data::SubjectEvents;
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy};
use mantra_types::Result;
use std::collections::BTreeMap;

/// The lane counts a lane pass is instantiated for.
pub const LANE_COUNTS: [usize; 3] = [2, 4, 8];

/// One subject's pass in a batch: the plan with that subject's covariates bound, the subject, and
/// the random effects the pass is taken at.
#[derive(Debug, Clone, Copy)]
pub struct SubjectPass<'a> {
    pub model: &'a ExecutableModelPlan,
    pub subject: &'a SubjectEvents,
    pub eta: &'a [f64],
}

/// A batch of passes: each pass's result, in the order asked, and how many of them a lane pass
/// computed. The rest went through the per-subject function, so a caller can report what its
/// request for lanes amounted to.
#[derive(Debug)]
pub struct Batch<T> {
    pub results: Vec<Result<T>>,
    pub in_lanes: usize,
}

/// What one task of a batch computes.
enum Work {
    /// The passes at these indices in one lane pass, each with its subject's column.
    Lanes(Vec<(usize, usize)>),
    /// The pass at this index through the per-subject function.
    Single(usize),
}

/// Every pass of `passes`, in that order: through `single`, the per-subject function, or, for
/// passes that can share one, through a lane pass of `lanes` lanes run by `group`.
///
/// A lane pass reads the lowered columns of `subjects`, so it is used only inside a region over
/// `subjects` ([`prepared::region`]) and for a subject that is one of them, under a kernel with a
/// lane form, and where `guarded` says the per-subject function would go on to its kernel pass
/// (a pass it rejects, or sends to another loop, is its to report). Any other pass, and a `lanes`
/// that is not one of [`LANE_COUNTS`], is `single`'s. The tasks run on the enclosing region's
/// threads.
fn in_batches<Rows: Send>(
    subjects: &[SubjectEvents],
    passes: &[SubjectPass<'_>],
    lanes: usize,
    guarded: impl Fn(&SubjectPass<'_>) -> bool,
    single: impl Fn(&SubjectPass<'_>) -> Result<Rows> + Sync + Send,
    group: impl Fn(&StreamColumns, &[LaneSeat<'_>]) -> Vec<SeatPass<Rows>> + Sync + Send,
) -> Batch<Rows> {
    let columns = LANE_COUNTS
        .contains(&lanes)
        .then(|| prepared::columns_in_force(subjects))
        .flatten();
    let Some(columns) = columns else {
        return Batch {
            results: mantra_exec::map(mantra_exec::Axis::Subject, passes, single),
            in_lanes: 0,
        };
    };
    let column_of = |subject: &SubjectEvents| {
        let offset =
            (std::ptr::from_ref(subject) as usize).checked_sub(subjects.as_ptr() as usize)?;
        let stride = std::mem::size_of::<SubjectEvents>();
        (offset % stride == 0 && offset / stride < subjects.len()).then_some(offset / stride)
    };

    // Passes that can share a lane pass, by record count, in the order they were asked for.
    let mut by_length: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    let mut work = Vec::new();
    for (index, pass) in passes.iter().enumerate() {
        let laneable = guarded(pass) && one_compartment_lane_eligible(pass.model, pass.subject);
        match column_of(pass.subject).filter(|_| laneable) {
            Some(column) => by_length
                .entry(columns.rows(column).len())
                .or_default()
                .push((index, column)),
            None => work.push(Work::Single(index)),
        }
    }
    for seats in by_length.into_values() {
        work.extend(seats.chunks(lanes).map(|seats| Work::Lanes(seats.to_vec())));
    }

    let computed = mantra_exec::map(mantra_exec::Axis::Subject, &work, |work| match work {
        Work::Single(index) => vec![(*index, single(&passes[*index]), false)],
        Work::Lanes(seats) => {
            let seated: Vec<LaneSeat<'_>> = seats
                .iter()
                .map(|&(index, column)| LaneSeat {
                    model: passes[index].model,
                    subject: passes[index].subject,
                    eta: passes[index].eta,
                    column,
                })
                .collect();
            seats
                .iter()
                .zip(group(&columns, &seated))
                .map(|(&(index, _), pass)| (index, pass.rows, pass.in_lane))
                .collect()
        }
    });
    let mut results: Vec<Option<Result<Rows>>> = passes.iter().map(|_| None).collect();
    let mut in_lanes = 0;
    for (index, result, in_lane) in computed.into_iter().flatten() {
        results[index] = Some(result);
        in_lanes += usize::from(in_lane);
    }
    Batch {
        results: results
            .into_iter()
            .map(|result| result.expect("every pass is in exactly one task"))
            .collect(),
        in_lanes,
    }
}

/// Whether the per-subject functions' shared guards pass `pass` on to a plain kernel pass.
fn reaches_the_kernel_pass(pass: &SubjectPass<'_>, name: &str) -> bool {
    reject_occasion_level_random_effects(pass.model, name).is_ok()
        && reject_group_level_random_effects(pass.model, name).is_ok()
        && reject_non_subject_residual_effect_bindings(pass.model, name).is_ok()
        && pass.model.iov_lumped.is_empty()
}

/// [`simulate_subject_with_joint_second_order_sensitivities`] for every pass of `passes`, in
/// that order and bit for bit, the passes that can share a lane pass of `lanes` lanes run in one.
///
/// `subjects` is the population the passes' subjects belong to; see [`in_batches`] for which
/// passes a lane pass computes.
pub fn joint_second_order_sensitivities(
    subjects: &[SubjectEvents],
    passes: &[SubjectPass<'_>],
    lanes: usize,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Batch<Vec<PredictionJointSecondOrderSensitivity>> {
    let rows = |pass: SeatPass<Vec<crate::carrier::SecondOrderPrediction>>| SeatPass {
        rows: pass
            .rows
            .map(|rows| rows.into_iter().map(Into::into).collect()),
        in_lane: pass.in_lane,
    };
    in_batches(
        subjects,
        passes,
        lanes,
        |pass| {
            reaches_the_kernel_pass(
                pass,
                "simulate_subject_with_joint_second_order_sensitivities",
            )
        },
        |pass| {
            simulate_subject_with_joint_second_order_sensitivities(
                pass.model,
                pass.subject,
                pass.eta,
                generic_ode_solver,
            )
        },
        |columns, seats| {
            let joint = SecondOrderSeeding::Joint;
            match lanes {
                2 => one_compartment_in_lanes::<2>(columns, seats, joint),
                4 => one_compartment_in_lanes::<4>(columns, seats, joint),
                _ => one_compartment_in_lanes::<8>(columns, seats, joint),
            }
            .into_iter()
            .map(rows)
            .collect()
        },
    )
}

/// The joint pass through `max_order` (three or four) of every pass of `passes`, in that order
/// and bit for bit what the per-subject pass behind
/// [`crate::simulate_subject_with_joint_higher_order_sensitivities`] and its third-order and
/// directed siblings returns, the passes that can share a lane pass of `lanes` lanes run in one.
///
/// `subjects` is the population the passes' subjects belong to; see [`in_batches`] for which
/// passes a lane pass computes. The guards of the public per-subject functions are the caller's,
/// as they are for the per-subject pass.
#[allow(clippy::too_many_arguments)]
pub fn joint_higher_order_sensitivities(
    subjects: &[SubjectEvents],
    passes: &[SubjectPass<'_>],
    max_order: u8,
    policy: GradingPolicy,
    fixed_direction: Option<&[f64]>,
    lanes: usize,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Batch<Vec<PredictionJointHigherOrderSensitivity>> {
    let single = |pass: &SubjectPass<'_>| {
        simulate_subject_with_joint_derivatives_through_order_directed(
            pass.model,
            pass.subject,
            pass.eta,
            max_order,
            policy,
            fixed_direction,
            generic_ode_solver,
        )
    };
    let seat = |seat: &LaneSeat<'_>| {
        single(&SubjectPass {
            model: seat.model,
            subject: seat.subject,
            eta: seat.eta,
        })
    };
    in_batches(
        subjects,
        passes,
        lanes,
        |pass| pass.model.iov_lumped.is_empty(),
        single,
        |columns, seats| match lanes {
            2 => one_compartment_lanes::higher_order::<2>(
                columns,
                seats,
                max_order,
                policy,
                fixed_direction,
                seat,
            ),
            4 => one_compartment_lanes::higher_order::<4>(
                columns,
                seats,
                max_order,
                policy,
                fixed_direction,
                seat,
            ),
            _ => one_compartment_lanes::higher_order::<8>(
                columns,
                seats,
                max_order,
                policy,
                fixed_direction,
                seat,
            ),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::covariates;
    use mantra_data::SegmentedPopulation;
    use mantra_model::load_model_package;
    use std::collections::BTreeSet;

    macro_rules! fixture {
        ($model:literal, $events:literal) => {{
            let plan = load_model_package(include_bytes!(concat!("../../../", $model)))
                .unwrap()
                .package
                .compile()
                .unwrap();
            let population = mantra_data::compile_event_document(
                &mantra_data::load_event_document(include_bytes!(concat!("../../../", $events)))
                    .unwrap()
                    .document,
            )
            .unwrap();
            let plan =
                covariates::bind_series_backed_covariates(plan, &population.declarations).unwrap();
            (plan, population)
        }};
    }

    /// Each subject's plan with its covariates bound, and random effects that differ by subject.
    fn bound(
        plan: &ExecutableModelPlan,
        population: &SegmentedPopulation,
    ) -> (Vec<ExecutableModelPlan>, Vec<Vec<f64>>) {
        let plans = population
            .subjects
            .iter()
            .map(|subject| {
                covariates::bind_subject_covariates(plan, subject)
                    .unwrap()
                    .unwrap_or_else(|| plan.clone())
            })
            .collect();
        let etas = (0..population.subjects.len())
            .map(|subject| {
                (0..plan.eta_dimension())
                    .map(|i| 0.02 * (subject % 7) as f64 - 0.05 * (i as f64 + 1.0))
                    .collect()
            })
            .collect();
        (plans, etas)
    }

    /// A NaN is one value: its sign and payload are not a property of the computation.
    fn shown(result: &Result<Vec<PredictionJointSecondOrderSensitivity>>) -> Vec<String> {
        let bits = |value: f64| {
            if value.is_nan() {
                f64::NAN.to_bits()
            } else {
                value.to_bits()
            }
        };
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

    /// The batch at every lane count and thread count against the per-subject function, and the
    /// number of passes a lane pass computed at each lane count.
    fn check(
        name: &str,
        plan: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        expected_in_lanes: usize,
    ) {
        let solver = GenericOdeSolverPolicy::default();
        let (plans, etas) = bound(plan, population);
        let passes: Vec<SubjectPass<'_>> = population
            .subjects
            .iter()
            .zip(&plans)
            .zip(&etas)
            .map(|((subject, model), eta)| SubjectPass {
                model,
                subject,
                eta,
            })
            .collect();
        let single: Vec<Vec<String>> = passes
            .iter()
            .map(|pass| {
                shown(&simulate_subject_with_joint_second_order_sensitivities(
                    pass.model,
                    pass.subject,
                    pass.eta,
                    solver,
                ))
            })
            .collect();
        // Control: the subjects' passes differ, so a batch that returned them in another order,
        // or one subject's for another, would not match.
        let distinct: BTreeSet<&Vec<String>> = single.iter().collect();
        assert!(distinct.len() > single.len() / 2, "{name}");

        for threads in [1, 4] {
            for lanes in [2, 4, 8] {
                let batch = prepared::region(&population.subjects, Some(threads), || {
                    joint_second_order_sensitivities(&population.subjects, &passes, lanes, solver)
                })
                .unwrap();
                assert_eq!(
                    batch.in_lanes, expected_in_lanes,
                    "{name}: {lanes} lanes, {threads} threads"
                );
                for (subject, (batched, single)) in batch.results.iter().zip(&single).enumerate() {
                    assert_eq!(
                        &shown(batched),
                        single,
                        "{name}: subject {subject}, {lanes} lanes, {threads} threads"
                    );
                }
            }
        }
        // Not asked for lanes, asked for a count that is not instantiated, or asked outside a
        // region over the population: every pass is the per-subject function's.
        let unlaned = [
            prepared::region(&population.subjects, Some(2), || {
                joint_second_order_sensitivities(&population.subjects, &passes, 1, solver)
            })
            .unwrap(),
            prepared::region(&population.subjects, Some(2), || {
                joint_second_order_sensitivities(&population.subjects, &passes, 3, solver)
            })
            .unwrap(),
            joint_second_order_sensitivities(&population.subjects, &passes, 4, solver),
        ];
        for batch in unlaned {
            assert_eq!(batch.in_lanes, 0, "{name}");
            for (batched, single) in batch.results.iter().zip(&single) {
                assert_eq!(&shown(batched), single, "{name}");
            }
        }

        // The fourth-order pass the same way, as the closures ask for it: to fourth order under
        // the Hessian grading, to third order, and with a fixed-effect direction column.
        let direction: Vec<f64> = (0..plan.fixed_parameter_ids.len())
            .map(|i| 0.3 - 0.2 * i as f64)
            .collect();
        for (max_order, policy, direction) in [
            (4, GradingPolicy::Hessian, None),
            (3, GradingPolicy::Gradient, None),
            (4, GradingPolicy::HessianVector, Some(direction.as_slice())),
        ] {
            let single: Vec<Vec<String>> = passes
                .iter()
                .map(|pass| {
                    shown_higher(
                        &simulate_subject_with_joint_derivatives_through_order_directed(
                            pass.model,
                            pass.subject,
                            pass.eta,
                            max_order,
                            policy,
                            direction,
                            solver,
                        ),
                    )
                })
                .collect();
            let distinct: BTreeSet<&Vec<String>> = single.iter().collect();
            assert!(distinct.len() > single.len() / 2, "{name}");
            for (threads, lanes) in [(1, 2), (4, 4), (1, 8), (2, 1)] {
                let batch = prepared::region(&population.subjects, Some(threads), || {
                    joint_higher_order_sensitivities(
                        &population.subjects,
                        &passes,
                        max_order,
                        policy,
                        direction,
                        lanes,
                        solver,
                    )
                })
                .unwrap();
                assert_eq!(
                    batch.in_lanes,
                    if lanes == 1 { 0 } else { expected_in_lanes },
                    "{name}: order {max_order}, {policy:?}, {lanes} lanes"
                );
                for (subject, (batched, single)) in batch.results.iter().zip(&single).enumerate() {
                    assert_eq!(
                        &shown_higher(batched),
                        single,
                        "{name}: subject {subject}, order {max_order}, {policy:?}, {lanes} lanes"
                    );
                }
            }
        }
    }

    /// A fourth-order row: its prediction, its carrier's shape and every stored entry.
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
                        .map(|value| {
                            if value.is_nan() {
                                f64::NAN.to_bits()
                            } else {
                                value.to_bits()
                            }
                        })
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

    #[test]
    fn a_batch_returns_each_subjects_own_pass_whatever_the_lanes_and_threads() {
        let (plan, population) = fixture!(
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json"
        );
        check("eight subjects of one shape", &plan, &population, 8);

        // Subjects of several record counts, so that groups are formed by length and the last
        // group of a length is short of a full lane pass.
        let (plan, mut population) = fixture!(
            "validation/large_scale/fixtures/sparse_multidose_study_initial.model.json",
            "validation/large_scale/fixtures/sparse_multidose_study.events.json"
        );
        population.subjects = population
            .subjects
            .into_iter()
            .step_by(13)
            .take(23)
            .collect();
        let lengths: BTreeSet<usize> = population
            .subjects
            .iter()
            .map(|subject| subject.events.len())
            .collect();
        assert!(lengths.len() >= 3, "{lengths:?}");
        check("subjects of several lengths", &plan, &population, 23);

        // A covariate bound per subject: every lane has its own plan.
        let (plan, population) = fixture!(
            "validation/covariates/fixtures/initial_covariate.model.json",
            "validation/covariates/fixtures/population.events.json"
        );
        check(
            "a covariate per subject",
            &plan,
            &population,
            population.subjects.len(),
        );

        // A kernel with no lane form: every pass is the per-subject function's.
        let (plan, population) = fixture!(
            "fixtures/mammillary_k0ka.model.json",
            "fixtures/mammillary_k0ka.events.json"
        );
        check("a kernel without a lane form", &plan, &population, 0);
    }
}
