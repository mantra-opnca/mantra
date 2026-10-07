//! The subject axis of a population operation (issue #17): one place that runs a per-subject
//! task over a population under the runtime policy's thread request and failure policy.

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_model::RuntimePolicy;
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
    let mut successful = Vec::with_capacity(results.len());
    let mut failed = Vec::new();
    for (subject, result) in population.subjects.iter().zip(results) {
        match result {
            Ok(value) => successful.push((subject, value)),
            Err(error) => failed.push((subject.subject.clone(), error)),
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
