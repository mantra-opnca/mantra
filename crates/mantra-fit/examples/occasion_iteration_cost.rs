//! Issue #193's measurement (issue #185, stage 8): where one iteration of the occasion fit spends
//! its time at K = 181. An occasion joint-simultaneous step, the only consumer an exact
//! occasion-aware log-determinant contraction on `generic_ode` would have, saves the inner mode
//! searches and nothing else, so the question its decision rule asks first is what share of an
//! iteration those searches are.
//!
//! On the K = 181 fixture of `validation/iov_fitting/README.md` section 5 (or `--model`), at its
//! starting point, this times, with the default runtime policy and the fit's own settings:
//!
//! - `cold`: the occasion-aware population evaluation from no seed (every subject's mode search);
//! - `at_mode`: the same evaluation seeded at the modes `cold` found (a search that starts at its
//!   answer: what the closure's and the metric's own searches cost when seeded from the cache);
//! - `trial`: the evaluation at a point moved 1% in every structural parameter, seeded at those
//!   modes (what a trust-region trial costs);
//! - `closure`: `population_occasion_laplace_nll_closure` seeded at the modes (the gradient, the
//!   conditional-term Hessian and the log-determinant gradient by the default
//!   `LinearizedModeCentralFiniteDifference`);
//! - `metric`: `occasion_expected_information_blocks_cached` seeded at the modes.
//!
//! An iteration of the fit is one trial, one closure and one metric. The closure and the metric
//! each start with a mode search seeded at the trial's modes, so the share of an iteration spent
//! in mode searches is `(trial + 2 at_mode) / (trial + closure + metric)`.
//!
//!     cargo run --release -p mantra-fit --example occasion_iteration_cost -- [ROOT] [--model PATH] [--output PATH]

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::occasion_population::{
    evaluate_population_occasion_aware_with_cache, OccasionPopulationEvaluation,
    OccasionSubjectModeCache, OccasionSubjectOutcome,
};
use mantra_fit::occasion_fit::settings_for;
use mantra_information::{
    occasion_expected_information_blocks_cached, population_occasion_laplace_nll_closure,
    OccasionClosureSettings,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Instant;

const MODEL: &str = "validation/iov_fitting/fixtures/large_scale_ka_occasion_initial.model.json";
const EVENTS: &str = "validation/large_scale/fixtures/sparse_multidose_study.events.json";
const OUTPUT: &str =
    "validation/occasion_logdet_backend_spike/reports/occasion_iteration_cost_k181.json";

fn compile(package: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn timed<T>(work: impl FnOnce() -> T) -> (T, f64) {
    let start = Instant::now();
    let value = work();
    (value, start.elapsed().as_secs_f64())
}

fn inner_iterations(evaluation: &OccasionPopulationEvaluation) -> usize {
    evaluation
        .subjects
        .iter()
        .map(|outcome| match outcome {
            OccasionSubjectOutcome::Evaluated(subject) => subject.iterations,
            OccasionSubjectOutcome::Failed(_) => 0,
        })
        .sum()
}

fn evaluate(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&OccasionSubjectModeCache>,
) -> (OccasionPopulationEvaluation, f64) {
    let (evaluation, seconds) = timed(|| {
        evaluate_population_occasion_aware_with_cache(
            plan,
            population,
            &settings_for(policy),
            cache,
        )
        .unwrap()
    });
    assert_eq!(
        evaluation.failed_subjects, 0,
        "a subject's evaluation failed"
    );
    (evaluation, seconds)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut root = PathBuf::from(".");
    let mut model = PathBuf::from(MODEL);
    let mut output = PathBuf::from(OUTPUT);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => model = PathBuf::from(args.next().unwrap()),
            "--output" => output = PathBuf::from(args.next().unwrap()),
            other => root = PathBuf::from(other),
        }
    }
    let read = |path: &Path| std::fs::read(root.join(path)).unwrap();
    let package: Value = serde_json::from_slice(&read(&model)).unwrap();
    let plan = compile(&package);
    let events = load_event_document(&read(Path::new(EVENTS))).unwrap();
    let population = compile_event_document(&events.document).unwrap();
    let policy = RuntimePolicy::default();

    let (cold, cold_seconds) = evaluate(&plan, &population, &policy, None);
    let mut cache = OccasionSubjectModeCache::new();
    cache.record_from_evaluation(&cold);
    let (at_mode, at_mode_seconds) = evaluate(&plan, &population, &policy, Some(&cache));

    let mut moved = package.clone();
    for parameter in moved["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["role"] == "structural" {
            parameter["value"] = json!(parameter["value"].as_f64().unwrap() * 1.01);
        }
    }
    let (trial, trial_seconds) = evaluate(&compile(&moved), &population, &policy, Some(&cache));

    let (_, closure_seconds) = timed(|| {
        population_occasion_laplace_nll_closure(
            &plan,
            &population,
            &policy,
            &OccasionClosureSettings::default(),
            Some(&cache),
        )
        .unwrap()
    });
    let (_, metric_seconds) = timed(|| {
        occasion_expected_information_blocks_cached(
            &plan,
            &population,
            &policy,
            mantra_fit::FitConfig::default().finite_difference_step,
            Some(&cache),
        )
        .unwrap()
    });

    let iteration = trial_seconds + closure_seconds + metric_seconds;
    let searches = trial_seconds + 2.0 * at_mode_seconds;
    let mut report = json!({
        "schema": "mantra.validation.occasion-iteration-cost/v1",
        "model": model,
        "subjects": population.subjects.len(),
        "threads": mantra_exec::current_threads(),
        "seconds": {
            "cold": cold_seconds,
            "at_mode": at_mode_seconds,
            "trial": trial_seconds,
            "closure": closure_seconds,
            "metric": metric_seconds,
            "iteration": iteration,
        },
        "inner_newton_iterations": {
            "cold": inner_iterations(&cold),
            "at_mode": inner_iterations(&at_mode),
            "trial": inner_iterations(&trial),
        },
        "objective": cold.objective,
        "mode_search_share": searches / iteration,
    });
    evidence_provenance::stamp(&mut report, &root);
    let path = root.join(&output);
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!(
        "cold {cold_seconds:.1} s, at mode {at_mode_seconds:.1} s, trial {trial_seconds:.1} s, \
         closure {closure_seconds:.1} s, metric {metric_seconds:.1} s; mode-search share {:.2}",
        searches / iteration
    );
}
