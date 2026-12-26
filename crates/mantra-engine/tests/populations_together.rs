//! Many points' mode searches run a pass at a time ([`evaluate_populations_together`], issue #480)
//! give each point what [`evaluate_population_with_cache`] gives it alone, bit for bit: values,
//! failures, seeds, stops and the error a run ends on.

use std::path::Path;

use mantra_engine::{
    check_populations_together, evaluate_population_with_cache, evaluate_populations_together,
    SubjectModeCache,
};
use mantra_model::{EtaOptimizerMode, ExecutableModelPlan, RuntimePolicy};
use mantra_types::Result;

fn example(name: &str, subjects: usize) -> (ExecutableModelPlan, mantra_data::SegmentedPopulation) {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/models");
    let read = |file: &str| std::fs::read(directory.join(name).join(file)).unwrap();
    let package = mantra_model::load_model_package(&read("model.json")).unwrap();
    let plan = package.package.compile().unwrap();
    let events = mantra_data::load_event_document(&read("events.json")).unwrap();
    let mut population = mantra_data::compile_event_document(&events.document).unwrap();
    population.subjects.truncate(subjects);
    let declared = &population.declarations;
    let plan = mantra_engine::covariates::bind_series_backed_covariates(plan, declared).unwrap();
    (plan, population)
}

/// The plan with every free fixed coordinate moved by `shift`, the further along the more.
fn moved(plan: &ExecutableModelPlan, shift: f64) -> ExecutableModelPlan {
    let coordinates: Vec<f64> = (plan.free_fixed_coordinates().iter().enumerate())
        .map(|(at, value)| value + shift * (1.0 + at as f64 / 7.0))
        .collect();
    plan.with_free_fixed_coordinates(&coordinates).unwrap()
}

fn text<T: std::fmt::Debug>(found: &Result<T>) -> String {
    format!("{found:?}")
}

/// Every point alone and together, at each thread count, with and without starts, failed
/// subjects kept and not, and searches cut short. How many points ended in an error, in failed
/// subjects and in searches stopped short.
fn hold(name: &str, subjects: usize, shifts: &[f64], threads: &[Option<usize>]) -> [usize; 3] {
    let (plan, population) = example(name, subjects);
    let plans: Vec<_> = shifts.iter().map(|shift| moved(&plan, *shift)).collect();
    let first = evaluate_population_with_cache(&plan, &population, &RuntimePolicy::default(), None);
    let mut cache = SubjectModeCache::new();
    for subject in first.unwrap().subjects {
        cache.record(subject.subject, subject.eta);
    }
    let mut seen = [0; 3];
    for (capture, iterations) in [(false, None), (true, None), (true, Some(2))] {
        let mut policy = RuntimePolicy {
            capture_subject_failures: capture,
            ..Default::default()
        };
        if let Some(iterations) = iterations {
            policy.eta_max_iterations = iterations;
        }
        // A batch mixes points with starts and points without.
        let starts = |at: usize| (at % 2 == 1).then_some(&cache);
        let alone: Vec<String> = (plans.iter().enumerate())
            .map(|(at, plan)| {
                let found = evaluate_population_with_cache(plan, &population, &policy, starts(at));
                match &found {
                    Err(_) => seen[0] += 1,
                    Ok(found) => {
                        seen[1] += usize::from(!found.failures.is_empty());
                        seen[2] += usize::from(found.subjects.iter().any(|s| !s.converged));
                    }
                }
                text(&found)
            })
            .collect();
        for &threads in threads {
            policy.num_threads = threads;
            let points: Vec<_> = plans
                .iter()
                .enumerate()
                .map(|(at, p)| (p, starts(at)))
                .collect();
            let together = evaluate_populations_together(&points, &population, &policy).unwrap();
            for (at, (together, alone)) in together.iter().zip(&alone).enumerate() {
                assert!(
                    text(together) == *alone,
                    "{name}: point {at}, {threads:?} threads"
                );
            }
            assert_eq!(together.len(), points.len());
        }
    }
    println!("{name}: {seen:?}");
    seen
}

/// Every example whose population one start a subject evaluates: analytical, matrix exponential and
/// stepped kernels, censored, count and event records, trajectories and correlated effects.
#[test]
fn points_evaluated_together_are_the_points_alone() {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/models");
    let (mut held, mut stopped) = (0, 0);
    let mut names: Vec<_> = (std::fs::read_dir(directory).unwrap())
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir())
        .map(|path| path.file_name().unwrap().to_str().unwrap().to_owned())
        .collect();
    names.sort();
    for name in names {
        let policy = RuntimePolicy::default();
        let (plan, population) = example(&name, 2);
        let taken = check_populations_together(&plan, &policy)
            .and_then(|()| evaluate_population_with_cache(&plan, &population, &policy, None));
        if let Err(why) = taken {
            println!("{name}: {why}");
            continue;
        }
        held += 1;
        stopped += hold(&name, 2, &[0.05, -0.1], &[Some(3)])[2];
    }
    assert!(held > 30, "{held}");
    assert!(stopped > 0, "no search was cut short");
}

/// Points so far out that solves fail: the subject a run names, the subjects a report keeps.
#[test]
fn points_that_fail_fail_together_as_alone() {
    let threads = [Some(1), Some(3), None];
    let shifts = [0.0, 6.0, -9.0, 40.0];
    let [errors, failed, _] = hold("friberg-myelosuppression", 4, &shifts, &threads);
    assert!(errors > 0 && failed > 0, "{errors} {failed}");
}

/// What is not searched this way is refused by name, and no point is no error.
#[test]
fn a_search_not_run_a_pass_at_a_time_is_refused_by_name() {
    let (plan, population) = example("friberg-myelosuppression", 2);
    let policy = RuntimePolicy::default();
    assert!(evaluate_populations_together(&[], &population, &policy)
        .unwrap()
        .is_empty());
    check_populations_together(&plan, &policy).unwrap();
    let other = RuntimePolicy {
        eta_optimizer: EtaOptimizerMode::FisherScoring,
        ..Default::default()
    };
    let refused = check_populations_together(&plan, &other)
        .unwrap_err()
        .to_string();
    assert!(refused.contains("damped Newton"), "{refused}");
    let (chain, _) = example("hmm-fev1", 2);
    let refused = check_populations_together(&chain, &policy)
        .unwrap_err()
        .to_string();
    assert!(refused.contains("hidden chain"), "{refused}");
}
