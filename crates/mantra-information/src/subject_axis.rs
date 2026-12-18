//! The subject axis of a population operation (issue #17): one place that runs a per-subject
//! task over a population under the runtime policy's thread request and failure policy.

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::lane_passes::SubjectPass;
use mantra_model::{ExecutableModelPlan, GradingPolicy, HigherOrderDual, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};

use crate::population_conditional_nll_closure::all_subjects_failed_error;

/// Runs `task` once per subject of `population`, in parallel under `policy.num_threads`, and
/// returns each successful subject with its result, in population order, and the ids of the
/// subjects that failed.
///
/// What a failure does is `policy.capture_subject_failures`:
///
/// * unset, the first failing subject in population order aborts the call with its error,
///   whatever the thread count, and no subject is reported as failed;
/// * set, a failing subject is left out of the results and named in the second list, so a
///   caller keeps it in its denominators. If every subject failed there is nothing to return,
///   and the error names `stage` and every subject's failure.
pub(crate) fn map_subjects<'a, T: Send>(
    population: &'a SegmentedPopulation,
    policy: &RuntimePolicy,
    stage: &str,
    task: impl Fn(&SubjectEvents) -> Result<T> + Sync + Send,
) -> Result<(Vec<(&'a SubjectEvents, T)>, Vec<SubjectId>)> {
    let results =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
            if policy.capture_subject_failures {
                Ok(mantra_exec::map(
                    mantra_exec::Axis::Subject,
                    &population.subjects,
                    |subject| task(subject),
                ))
            } else {
                mantra_exec::try_map(
                    mantra_exec::Axis::Subject,
                    &population.subjects,
                    |subject| task(subject).map(Ok),
                )
            }
        })??;
    accept(population, policy, stage, results)
}

/// The failure policy of [`map_subjects`] over every subject's result, in population order.
fn accept<'a, T>(
    population: &'a SegmentedPopulation,
    policy: &RuntimePolicy,
    stage: &str,
    results: Vec<Result<T>>,
) -> Result<(Vec<(&'a SubjectEvents, T)>, Vec<SubjectId>)> {
    let mut successful = Vec::with_capacity(results.len());
    let mut failed = Vec::new();
    for (subject, result) in population.subjects.iter().zip(results) {
        match result {
            Ok(value) => successful.push((subject, value)),
            Err(error) if policy.capture_subject_failures => {
                failed.push((subject.subject.clone(), error));
            }
            Err(error) => return Err(error),
        }
    }
    if policy.capture_subject_failures && successful.is_empty() {
        return Err(all_subjects_failed_error(
            stage,
            population.subjects.len(),
            failed,
        ));
    }
    Ok((successful, failed.into_iter().map(|(id, _)| id).collect()))
}

/// What a subject's task holds when it reaches its joint kernel pass: the plan the pass runs on
/// and the random effects it is taken at.
pub(crate) trait AtJointPass {
    fn plan(&self) -> &ExecutableModelPlan;
    fn eta(&self) -> &[f64];
    /// The joint derivative `before` took already at [`Self::eta`] under the task's pass, if it
    /// did (issue #434: the factored pass read the closure's second-order part from it); the
    /// task then takes no pass of its own.
    fn take_joint_derivative(&mut self) -> Option<HigherOrderDual> {
        None
    }
}

/// The joint conditional derivative a subject's task takes: its order (three or four) and the
/// grading of its tensors.
#[derive(Debug, Clone, Copy)]
pub(crate) struct JointPass<'a> {
    /// The plan every subject's pass is taken under, before anything of a subject is bound.
    pub model: &'a ExecutableModelPlan,
    pub max_order: u8,
    pub grading: GradingPolicy,
    /// The `(dimension, theta_count)` shapes every literal of the subject's task is built at under
    /// `grading` (`mantra_model::with_graded_literals`, issue #103): the carriers the task's pass
    /// and its `after` part build, where the caller knows them; empty for dense literals.
    pub literals: &'a [(usize, usize)],
}

/// [`map_subjects`] for a task that is `before`, then the subject's joint conditional derivative
/// (`mantra_engine::conditional_nll_joint_derivatives`) where `before` left off, then `after`.
///
/// Written as three parts, the task can be run two ways, and which is the runtime policy's
/// (`lanes`, issue #17):
///
/// * with no lanes asked for, each subject runs its three parts in turn, as one task;
/// * with lanes, every subject's `before` runs first, then the derivatives of all of them are
///   taken together, the kernel passes of subjects that can share one in lanes
///   (`mantra_engine::lane_passes`), and each subject's `after` runs as its derivative arrives;
/// * with lanes asked for where no pass would be in them (a kernel with no lane form, too few
///   subjects for the threads), each subject again runs its three parts as one task, so the
///   request costs nothing there.
///
/// Each part computes what it computes either way, so the results are the same bits, and so is
/// the failure policy: a subject fails with the error of the first part of its own that fails,
/// and without capture the call aborts with the error of the first failing subject in population
/// order. The count of passes taken in lanes goes to the caller's evaluation counts.
pub(crate) fn map_subjects_around_joint_passes<'a, Held, T>(
    population: &'a SegmentedPopulation,
    policy: &RuntimePolicy,
    stage: &str,
    pass: JointPass<'_>,
    before: impl Fn(&SubjectEvents) -> Result<Held> + Sync + Send,
    after: impl Fn(&SubjectEvents, &Held, HigherOrderDual) -> Result<T> + Sync + Send,
) -> Result<(Vec<(&'a SubjectEvents, T)>, Vec<SubjectId>)>
where
    Held: AtJointPass + Sync + Send,
    T: Send,
{
    let lanes = mantra_engine::lane_passes::requested(policy)?;
    refuse_uncovered_joint_pass(pass.model, policy)?;
    if lanes == 1 {
        return map_subjects(population, policy, stage, |subject| {
            in_turn(subject, policy, pass, &before, &after)
        });
    }
    let order: Vec<usize> = (0..population.subjects.len()).collect();
    let results = joint_passes_in_lanes(
        &population.subjects,
        &order,
        policy,
        lanes,
        pass,
        before,
        after,
    )?;
    accept(population, policy, stage, results)
}

/// A plan the policy's factored joint pass does not cover, refused before any subject runs, so
/// that no captured failure holds the refusal (issue #434).
pub(crate) fn refuse_uncovered_joint_pass(
    model: &mantra_model::ExecutableModelPlan,
    policy: &RuntimePolicy,
) -> Result<()> {
    if policy.execution.joint_pass.is_direct() {
        return Ok(());
    }
    match mantra_engine::factored_joint::refusal(model, policy.generic_ode_solver) {
        Some(reason) => Err(mantra_engine::factored_joint::refused(&reason)),
        None => Ok(()),
    }
}

/// One subject's three parts in turn: `before`, the joint conditional derivative where it left
/// off (by the policy's joint pass, `ExecutionPolicy::joint_pass`), `after`.
pub(crate) fn in_turn<Held: AtJointPass, T>(
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    pass: JointPass<'_>,
    before: impl Fn(&SubjectEvents) -> Result<Held>,
    after: impl Fn(&SubjectEvents, &Held, HigherOrderDual) -> Result<T>,
) -> Result<T> {
    mantra_model::with_graded_literals(pass.grading, pass.literals, || {
        let mut held = before(subject)?;
        let derivative = match held.take_joint_derivative() {
            Some(derivative) => derivative,
            None => mantra_engine::conditional_nll_joint_derivatives_realized(
                held.plan(),
                subject,
                held.eta(),
                pass.max_order,
                pass.grading,
                policy.generic_ode_solver,
                policy.execution.joint_pass,
            )?,
        };
        after(subject, &held, derivative)
    })
}

/// The three-part task of `order`'s subjects (indices into `subjects`) under a request for
/// `lanes` lanes (2, 4 or 8): each subject's result, in `order`. The arrangement is the one
/// [`map_subjects_around_joint_passes`] describes, for a caller that applies a failure policy of
/// its own to the results or wants them in an order of its own. Every subject runs, whichever
/// fail, and the count of passes taken in lanes goes to the caller's evaluation counts.
pub(crate) fn joint_passes_in_lanes<Held, T>(
    subjects: &[SubjectEvents],
    order: &[usize],
    policy: &RuntimePolicy,
    lanes: usize,
    pass: JointPass<'_>,
    before: impl Fn(&SubjectEvents) -> Result<Held> + Sync + Send,
    after: impl Fn(&SubjectEvents, &Held, HigherOrderDual) -> Result<T> + Sync + Send,
) -> Result<Vec<Result<T>>>
where
    Held: AtJointPass + Sync + Send,
    T: Send,
{
    refuse_uncovered_joint_pass(pass.model, policy)?;
    let offered_in_turn = std::sync::atomic::AtomicUsize::new(0);
    let (results, offered, in_lanes) =
        mantra_engine::prepared::region(subjects, policy.num_threads, || {
            // A lane pass is the direct pass's; the factored pass runs each subject in turn.
            if !policy.execution.joint_pass.is_direct()
                || !mantra_engine::lane_passes::conditional_passes_would_share_lanes(
                    pass.model, subjects, lanes,
                )
            {
                // Every subject runs, as it does around a batch, so that what was offered does
                // not depend on which subject a failure stopped the others at.
                let results = mantra_exec::map(mantra_exec::Axis::Subject, order, |&index| {
                    let counted = |subject: &SubjectEvents| {
                        let held = before(subject)?;
                        offered_in_turn.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        Ok(held)
                    };
                    in_turn(&subjects[index], policy, pass, counted, &after)
                });
                let offered = offered_in_turn.load(std::sync::atomic::Ordering::Relaxed);
                return (results, offered, 0);
            }
            let held = mantra_exec::map(mantra_exec::Axis::Subject, order, |&index| {
                before(&subjects[index])
            });
            let reached: Vec<(usize, &Held)> = held
                .iter()
                .zip(order)
                .filter_map(|(held, &index)| Some((index, held.as_ref().ok()?)))
                .collect();
            let passes: Vec<SubjectPass<'_>> = reached
                .iter()
                .map(|&(index, held)| SubjectPass {
                    model: held.plan(),
                    subject: &subjects[index],
                    eta: held.eta(),
                })
                .collect();
            let batch = mantra_engine::lane_passes::conditional_nll_joint_derivatives(
                subjects,
                &passes,
                pass.max_order,
                pass.grading,
                lanes,
                policy.generic_ode_solver,
                |pass, derivative| {
                    let (index, held) = reached[pass];
                    after(&subjects[index], held, derivative)
                },
            );
            let offered = passes.len();
            let mut finished = batch.results.into_iter();
            let results: Vec<Result<T>> = held
                .into_iter()
                .map(|held| match held {
                    Ok(_) => finished.next().expect("one result per pass"),
                    Err(error) => Err(error),
                })
                .collect();
            (results, offered, batch.in_lanes)
        })?;
    mantra_engine::eval_counts::bump_lane_passes(offered, in_lanes);
    Ok(results)
}

/// Applies the failure policy to per-subject results that were dispatched elsewhere (several
/// populations in one parallel region, or subjects in an order of the caller's own), given in
/// the order their failures are to be reported: the successful results in that order, and the
/// ids of the subjects that failed.
///
/// The policy is that of [`map_subjects`]. `abort_error` is the error a failing subject aborts
/// the call with when failures are not captured, given the subject and its own error. Unlike
/// [`map_subjects`], nothing accepted is an error under either policy: `total` subjects were
/// asked for and the caller has nothing to assemble.
pub(crate) fn settle<T>(
    results: Vec<(SubjectId, Result<T>)>,
    policy: &RuntimePolicy,
    stage: &str,
    total: usize,
    abort_error: impl Fn(&SubjectId, MantraError) -> MantraError,
) -> Result<(Vec<(SubjectId, T)>, Vec<SubjectId>)> {
    let mut accepted = Vec::with_capacity(results.len());
    let mut failures = Vec::new();
    for (subject, result) in results {
        match result {
            Ok(value) => accepted.push((subject, value)),
            Err(error) if policy.capture_subject_failures => failures.push((subject, error)),
            Err(error) => return Err(abort_error(&subject, error)),
        }
    }
    if accepted.is_empty() {
        return Err(all_subjects_failed_error(stage, total, failures));
    }
    let failed = failures.into_iter().map(|(id, _)| id).collect();
    Ok((accepted, failed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_event_document, load_event_document};

    fn population() -> SegmentedPopulation {
        let loaded = load_event_document(include_bytes!(
            "../../../validation/basic/fixtures/simple_population.events.json"
        ))
        .unwrap();
        compile_event_document(&loaded.document).unwrap()
    }

    fn policy(threads: usize, capture: bool) -> RuntimePolicy {
        RuntimePolicy {
            num_threads: Some(threads),
            capture_subject_failures: capture,
            ..RuntimePolicy::default()
        }
    }

    /// The task of these tests: a subject's record count, failing for the subjects at `failing`.
    fn task<'a>(
        population: &'a SegmentedPopulation,
        failing: &'a [usize],
    ) -> impl Fn(&SubjectEvents) -> Result<usize> + Sync + Send + 'a {
        move |subject| {
            let index = population
                .subjects
                .iter()
                .position(|candidate| candidate.subject == subject.subject)
                .unwrap();
            if failing.contains(&index) {
                // The earlier a failing subject is, the longer it takes to fail, so the first
                // failure to arrive is not the first in population order.
                std::thread::sleep(std::time::Duration::from_millis(
                    4 * (population.subjects.len() - index) as u64,
                ));
                Err(MantraError::Numerical(format!("subject {index} failed")))
            } else {
                Ok(subject.events.len())
            }
        }
    }

    /// Every subject succeeding: each subject with its own result, in population order, under
    /// either failure policy and at any thread count.
    #[test]
    fn successes_come_back_with_their_subjects_in_population_order() {
        let population = population();
        assert!(population.subjects.len() >= 6);
        for threads in [1, 4] {
            for capture in [false, true] {
                let (values, failed) = map_subjects(
                    &population,
                    &policy(threads, capture),
                    "a test stage",
                    task(&population, &[]),
                )
                .unwrap();
                assert!(failed.is_empty());
                assert_eq!(values.len(), population.subjects.len());
                for ((subject, records), expected) in values.iter().zip(&population.subjects) {
                    assert!(std::ptr::eq(*subject, expected));
                    assert_eq!(*records, expected.events.len());
                }
            }
        }
    }

    /// Without capture the call fails with the error of the first failing subject in population
    /// order, however the failures are timed; with capture the failing subjects are left out of
    /// the results and named, in population order.
    #[test]
    fn a_failure_aborts_with_the_first_in_population_order_or_is_named_and_left_out() {
        let population = population();
        let failing = [1, 4, 5];
        for threads in [1, 4] {
            let error = map_subjects(
                &population,
                &policy(threads, false),
                "a test stage",
                task(&population, &failing),
            )
            .unwrap_err();
            assert_eq!(error.to_string(), "numerical failure: subject 1 failed");

            let (values, failed) = map_subjects(
                &population,
                &policy(threads, true),
                "a test stage",
                task(&population, &failing),
            )
            .unwrap();
            let failed_expected: Vec<SubjectId> = failing
                .iter()
                .map(|&index| population.subjects[index].subject.clone())
                .collect();
            assert_eq!(failed, failed_expected);
            let kept: Vec<&SubjectEvents> = population
                .subjects
                .iter()
                .enumerate()
                .filter(|(index, _)| !failing.contains(index))
                .map(|(_, subject)| subject)
                .collect();
            assert_eq!(values.len(), kept.len());
            for ((subject, records), expected) in values.iter().zip(kept) {
                assert!(std::ptr::eq(*subject, expected));
                assert_eq!(*records, expected.events.len());
            }
        }
    }

    /// With capture, every subject failing is an error that names the stage and every failure:
    /// there is nothing to return and the failures must not vanish.
    #[test]
    fn every_subject_failing_under_capture_is_an_error_naming_the_stage() {
        let population = population();
        let everyone: Vec<usize> = (0..population.subjects.len()).collect();
        let error = map_subjects(
            &population,
            &policy(2, true),
            "a test stage",
            task(&population, &everyone),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains(&format!(
                "all {} subjects in the population failed numerical evaluation during a test stage",
                population.subjects.len()
            )),
            "{error}"
        );
        assert!(error.contains("subject 0 failed") && error.contains("subject 5 failed"));
    }

    /// What the three-part task of these tests holds between its parts.
    struct Held<'a> {
        plan: &'a ExecutableModelPlan,
        eta: Vec<f64>,
        index: usize,
    }

    impl AtJointPass for Held<'_> {
        fn plan(&self) -> &ExecutableModelPlan {
            self.plan
        }

        fn eta(&self) -> &[f64] {
            &self.eta
        }
    }

    /// A task written as three parts gives every subject what the three parts give it run in
    /// turn, whether or not the passes are taken in lanes, and fails as one task: a subject's
    /// error is its own first failing part's, and without capture the call's error is the first
    /// failing subject's in population order, whichever part failed.
    #[test]
    fn a_task_in_three_parts_is_one_task_with_or_without_lanes() {
        let population = population();
        let plan = mantra_model::load_model_package(include_bytes!(
            "../../../validation/basic/fixtures/simple_initial.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let pass = JointPass {
            model: &plan,
            max_order: 4,
            grading: GradingPolicy::Hessian,
            literals: &[],
        };
        let index_of = |subject: &SubjectEvents| {
            population
                .subjects
                .iter()
                .position(|candidate| std::ptr::eq(candidate, subject))
                .unwrap()
        };
        let eta = |index: usize| -> Vec<f64> {
            (0..plan.eta_dimension())
                .map(|k| 0.03 * index as f64 - 0.02 * k as f64)
                .collect()
        };
        let run = |policy: &RuntimePolicy, before_failing: &[usize], after_failing: &[usize]| {
            map_subjects_around_joint_passes(
                &population,
                policy,
                "a test stage",
                pass,
                |subject| {
                    let index = index_of(subject);
                    if before_failing.contains(&index) {
                        return Err(MantraError::Numerical(format!("{index} failed before")));
                    }
                    Ok(Held {
                        plan: &plan,
                        eta: eta(index),
                        index,
                    })
                },
                |subject, held, derivative| {
                    assert_eq!(index_of(subject), held.index);
                    if after_failing.contains(&held.index) {
                        return Err(MantraError::Numerical(format!(
                            "{} failed after",
                            held.index
                        )));
                    }
                    Ok((held.index, derivative.value.to_bits()))
                },
            )
        };
        // What each subject's three parts give, computed here one subject at a time.
        let expected: Vec<(usize, u64)> = population
            .subjects
            .iter()
            .enumerate()
            .map(|(index, subject)| {
                let derivative = mantra_engine::conditional_nll_joint_derivatives(
                    &plan,
                    subject,
                    &eta(index),
                    pass.max_order,
                    pass.grading,
                    mantra_model::GenericOdeSolverPolicy::default(),
                )
                .unwrap();
                (index, derivative.value.to_bits())
            })
            .collect();
        // Control: no two subjects share a value, so a result handed to the wrong subject shows.
        let distinct: std::collections::BTreeSet<u64> =
            expected.iter().map(|&(_, bits)| bits).collect();
        assert_eq!(distinct.len(), expected.len());

        // On eight threads the eight subjects are a task each whatever lanes are asked for, so
        // the task runs in turn under a lane request too.
        for lanes in [None, Some(2), Some(4), Some(8)] {
            for threads in [1, 4, 8] {
                let with = |capture: bool| RuntimePolicy {
                    lanes,
                    ..policy(threads, capture)
                };
                let (values, failed) = run(&with(false), &[], &[]).unwrap();
                assert!(failed.is_empty());
                let values: Vec<(usize, u64)> = values.into_iter().map(|(_, v)| v).collect();
                assert_eq!(values, expected, "{lanes:?} lanes, {threads} threads");

                // A later subject failing in its first part does not hide an earlier subject
                // failing in its last, and the other way round.
                for (before_failing, after_failing, first) in [
                    (&[4][..], &[2, 5][..], "2 failed after"),
                    (&[1][..], &[3][..], "1 failed before"),
                ] {
                    let error = run(&with(false), before_failing, after_failing).unwrap_err();
                    assert_eq!(
                        error.to_string(),
                        format!("numerical failure: {first}"),
                        "{lanes:?} lanes, {threads} threads"
                    );
                    let (values, failed) = run(&with(true), before_failing, after_failing).unwrap();
                    let mut failing: Vec<usize> = before_failing
                        .iter()
                        .chain(after_failing)
                        .copied()
                        .collect();
                    failing.sort_unstable();
                    let failed_expected: Vec<SubjectId> = failing
                        .iter()
                        .map(|&index| population.subjects[index].subject.clone())
                        .collect();
                    assert_eq!(failed, failed_expected);
                    let kept: Vec<(usize, u64)> = expected
                        .iter()
                        .filter(|(index, _)| !failing.contains(index))
                        .copied()
                        .collect();
                    let values: Vec<(usize, u64)> = values.into_iter().map(|(_, v)| v).collect();
                    assert_eq!(values, kept, "{lanes:?} lanes, {threads} threads");
                }
            }
        }
    }

    /// A request for lanes arranges the parts around a batch only where a pass would be in
    /// lanes. Where none would (a pass with no lane form, more threads than passes to share),
    /// each subject's parts run in turn as they do with no request.
    #[test]
    fn a_lane_request_that_reaches_no_pass_runs_each_subject_in_turn() {
        let load = |model: &[u8], events: &[u8]| {
            let plan = mantra_model::load_model_package(model)
                .unwrap()
                .package
                .compile()
                .unwrap();
            let population =
                compile_event_document(&load_event_document(events).unwrap().document).unwrap();
            (plan, population)
        };
        let one_compartment = load(
            include_bytes!("../../../validation/basic/fixtures/simple_initial.model.json"),
            include_bytes!("../../../validation/basic/fixtures/simple_population.events.json"),
        );
        // A plan that reads a residual parameter structurally takes its kernel pass on a shadow
        // plan, per subject (issue #97).
        let no_lane_form = load(
            include_bytes!(
                "../../../validation/omega_sigma_leaves/fixtures/sigma_mean_scale_variance_form.model.json"
            ),
            include_bytes!(
                "../../../validation/omega_sigma_leaves/fixtures/sigma_mean_scale.events.json"
            ),
        );
        // The parts in the order they ran: (part, subject). With `gate`, no subject but the first
        // starts its first part until the first has finished its last (or five seconds pass): a
        // run in turn is held up by nothing, and a run around a batch cannot satisfy the gate, so
        // the order tells the two apart whatever the speed of the work between the parts.
        let order = |(plan, population): &(ExecutableModelPlan, SegmentedPopulation),
                     lanes: Option<usize>,
                     threads: usize,
                     gate: bool| {
            let ran = std::sync::Mutex::new(Vec::new());
            let first_done = (std::sync::Mutex::new(false), std::sync::Condvar::new());
            let index_of = |subject: &SubjectEvents| {
                population
                    .subjects
                    .iter()
                    .position(|candidate| std::ptr::eq(candidate, subject))
                    .unwrap()
            };
            map_subjects_around_joint_passes(
                population,
                &RuntimePolicy {
                    lanes,
                    ..policy(threads, false)
                },
                "a test stage",
                JointPass {
                    model: plan,
                    max_order: 3,
                    grading: GradingPolicy::Gradient,
                    literals: &[],
                },
                |subject| {
                    let index = index_of(subject);
                    if gate && index != 0 {
                        let (done, signal) = &first_done;
                        let _ = signal
                            .wait_timeout_while(
                                done.lock().unwrap(),
                                std::time::Duration::from_secs(5),
                                |done| !*done,
                            )
                            .unwrap();
                    }
                    ran.lock().unwrap().push(("before", index));
                    Ok(Held {
                        plan,
                        eta: vec![0.0; plan.eta_dimension()],
                        index,
                    })
                },
                |_, held, _| {
                    ran.lock().unwrap().push(("after", held.index));
                    if held.index == 0 {
                        *first_done.0.lock().unwrap() = true;
                        first_done.1.notify_all();
                    }
                    Ok(())
                },
            )
            .unwrap();
            ran.into_inner().unwrap()
        };
        let in_turn = |subjects: usize| -> Vec<(&str, usize)> {
            (0..subjects)
                .flat_map(|index| [("before", index), ("after", index)])
                .collect()
        };
        let around_a_batch = |subjects: usize| -> Vec<(&str, usize)> {
            (0..subjects)
                .map(|index| ("before", index))
                .chain((0..subjects).map(|index| ("after", index)))
                .collect()
        };

        // On one thread the order is the order of the work.
        let subjects = one_compartment.1.subjects.len();
        assert_eq!(order(&one_compartment, None, 1, false), in_turn(subjects));
        assert_eq!(
            order(&one_compartment, Some(4), 1, false),
            around_a_batch(subjects)
        );
        let subjects = no_lane_form.1.subjects.len();
        assert!(subjects > 1);
        assert_eq!(order(&no_lane_form, None, 1, false), in_turn(subjects));
        assert_eq!(order(&no_lane_form, Some(4), 1, false), in_turn(subjects));

        // Eight subjects on eight threads are a task each. Held by the gate, the other subjects'
        // first parts follow the first subject's last part, which a run around a batch (every
        // first part before any last part) cannot do.
        let subjects = one_compartment.1.subjects.len();
        assert_eq!(subjects, 8);
        let ran = order(&one_compartment, Some(8), 8, true);
        let first_after = ran.iter().position(|(part, _)| *part == "after").unwrap();
        assert_eq!(ran[first_after], ("after", 0));
        assert!(
            ran[first_after..].iter().any(|(part, _)| *part == "before"),
            "the subjects did not run in turn: {ran:?}"
        );
    }

    /// Results dispatched elsewhere settle under the same policy, with the caller's own abort
    /// error, and nothing accepted is an error under either policy.
    #[test]
    fn settled_results_follow_the_policy_and_the_callers_abort_error() {
        let id = |name: &str| SubjectId(name.to_string());
        let results = || -> Vec<(SubjectId, Result<u8>)> {
            vec![
                (id("a"), Ok(1)),
                (id("b"), Err(MantraError::Numerical("b broke".into()))),
                (id("c"), Ok(3)),
                (id("d"), Err(MantraError::Numerical("d broke".into()))),
            ]
        };
        let (accepted, failed) = settle(
            results(),
            &policy(1, true),
            "a test stage",
            4,
            |_, error| error,
        )
        .unwrap();
        assert_eq!(accepted, vec![(id("a"), 1), (id("c"), 3)]);
        assert_eq!(failed, vec![id("b"), id("d")]);

        let error = settle(
            results(),
            &policy(1, false),
            "a test stage",
            4,
            |subject, error| {
                MantraError::Numerical(format!("subject {} stopped the call: {error}", subject.0))
            },
        )
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            "numerical failure: subject b stopped the call: numerical failure: b broke"
        );

        for capture in [false, true] {
            let error = settle(
                Vec::<(SubjectId, Result<u8>)>::new(),
                &policy(1, capture),
                "a test stage",
                0,
                |_, error| error,
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains("all 0 subjects"), "{error}");
        }
    }
}
