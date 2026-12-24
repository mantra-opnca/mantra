//! What binding a subject's covariates costs a fit, and how often a fit compiles its model
//! (issue #17, stage 2).

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::telemetry::{self, ExecutionTelemetry};
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion, OccasionFitConfig, OccasionInnerTreatment,
};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_information::LogdetGradientCandidate;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

fn plan(bytes: &[u8]) -> ExecutableModelPlan {
    load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population(bytes: &[u8]) -> SegmentedPopulation {
    compile_event_document(&load_event_document(bytes).unwrap().document).unwrap()
}

fn counted<R>(operation: impl FnOnce() -> R) -> (R, ExecutionTelemetry) {
    let (result, recorder) = telemetry::record(operation);
    (result, recorder.execution())
}

/// The covariate binds of one evaluation from the prior mean at a fit's reported point: what a
/// single-level fit's closing evaluation adds by searching every mode from that second start
/// (issue #392), so the evidence can tell it from any other change in a fit's work.
fn cold_evaluation_binds(
    package: &[u8],
    fit: &FitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> u64 {
    let mut package = load_model_package(package).unwrap().package;
    package.scientific_model = fit.model.clone();
    let fitted = package.compile().unwrap();
    let (evaluation, binds) =
        counted(|| mantra_engine::evaluate_population(&fitted, population, policy));
    evaluation.unwrap();
    binds.covariate_plan_binds
}

#[test]
fn binding_covariates_shares_the_plan_and_scans_what_it_reads_once_per_body() {
    let policy = RuntimePolicy {
        num_threads: Some(2),
        ..RuntimePolicy::default()
    };
    let config = FitConfig {
        max_iterations: 8,
        ..FitConfig::default()
    };
    let fit = |plan: &ExecutableModelPlan, population: &SegmentedPopulation| -> FitResult {
        fit_with_optimizer(OptimizerKind::Rtr, plan, population, &policy, &config).unwrap()
    };

    // A numeric covariate: a bind sets two small maps beside the shared plan body. The body is
    // copied only where the fit itself writes a new parameter point into it, which happens per
    // candidate point, never per subject.
    let numeric_package =
        include_bytes!("../../../validation/covariates/fixtures/initial_covariate.model.json");
    let numeric_plan = plan(numeric_package);
    let numeric_population = population(include_bytes!(
        "../../../validation/covariates/fixtures/population.events.json"
    ));
    let (numeric_fit, numeric) = counted(|| fit(&numeric_plan, &numeric_population));
    let numeric_cold =
        cold_evaluation_binds(numeric_package, &numeric_fit, &numeric_population, &policy);
    let subjects = numeric_population.subjects.len() as u64;
    // A mode search's passes bind each subject once per kernel program (issue #425), not once
    // per evaluation, so a subject is bound tens of times in a fit rather than hundreds.
    assert!(numeric.covariate_plan_binds > 50 * subjects, "{numeric:?}");
    assert!(
        numeric.plan_body_copies * subjects < numeric.covariate_plan_binds,
        "body copies must not scale with subject binds: {numeric:?}"
    );
    // Whether the model reads a covariate is asked several times on every bind and answered
    // from one scan per body: the scans follow the bodies (the starting plan's, and each one a
    // fit compiles or copies; a value written in place keeps its body), not the binds.
    assert!(
        numeric.plan_data_read_scans <= 1 + numeric.plan_compiles + numeric.plan_body_copies,
        "{numeric:?}"
    );
    assert!(numeric.plan_data_read_scans < numeric.covariate_plan_binds);

    // A categorical covariate is resolved by rewriting the expressions that read it, which
    // copies the body. The rewritten body is kept per set of levels, so the copies follow the
    // number of level sets and of candidate parameter points, not the number of subject
    // bindings (every binding used to copy: 2,580 here).
    let categorical_package = include_bytes!(
        "../../../validation/categorical_covariates/fixtures/initial_sex_categorical_ocl.model.json"
    );
    let categorical_plan = plan(categorical_package);
    let categorical_population = population(include_bytes!(
        "../../../validation/categorical_covariates/fixtures/population_sex.events.json"
    ));
    let (categorical_fit, categorical) =
        counted(|| fit(&categorical_plan, &categorical_population));
    let categorical_cold = cold_evaluation_binds(
        categorical_package,
        &categorical_fit,
        &categorical_population,
        &policy,
    );
    assert!(categorical.covariate_plan_binds > 10 * subjects);
    assert!(categorical.plan_body_copies > 0);
    assert!(
        categorical.plan_body_copies * subjects < categorical.covariate_plan_binds,
        "body copies must not scale with subject binds: {categorical:?}"
    );

    // A model that reads no covariate binds nothing and scans nothing after compilation.
    let plain_plan = plan(include_bytes!(
        "../../../validation/basic/fixtures/simple_initial.model.json"
    ));
    let plain_population = population(include_bytes!(
        "../../../validation/basic/fixtures/simple_population.events.json"
    ));
    let (_, plain) = counted(|| fit(&plain_plan, &plain_population));
    assert_eq!(plain.covariate_plan_binds, 0);

    // A fit writes its model's values (or recompiles it) at each candidate parameter point and at
    // each point its metric differences, never per subject: the same number of iterations on 60
    // subjects and on 8 does so a similar number of times. (The residual block of the metric used
    // to recompile the perturbed plan inside its loop over subjects: 2,211 against 301 here.)
    assert!(plain_population.subjects.len() * 7 < numeric_population.subjects.len());
    let points = |t: &ExecutionTelemetry| t.plan_compiles + t.plan_value_updates;
    assert!(points(&plain) > 0, "{plain:?}");
    assert!(
        points(&numeric) < 2 * points(&plain),
        "parameter points must not scale with subjects: {numeric:?} against {plain:?}"
    );

    // An occasion fit differences the log-determinant term in every coordinate of theta. The
    // plans at theta plus and minus the step are shared by the subjects of an evaluation.
    let occasion_plan = plan(include_bytes!(
        "../../../validation/iov_lumped_eta/fixtures/initial_occasion.model.json"
    ));
    let occasion_population = population(include_bytes!(
        "../../../validation/iov_lumped_eta/fixtures/population.events.json"
    ));
    let occasion_config = OccasionFitConfig {
        fit: FitConfig {
            max_iterations: 4,
            ..FitConfig::default()
        },
        inner: OccasionInnerTreatment::WarmStart,
        logdet_gradient: LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
            step: 1e-4,
        },
        metric_density: Default::default(),
    };
    let (_, occasion) = counted(|| {
        fit_trust_region_occasion(
            &occasion_plan,
            &occasion_population,
            &policy,
            &occasion_config,
        )
        .unwrap()
    });
    // Fewer parameter points written or compiled in the whole fit than ten per subject;
    // rebuilding the plans for every subject cost 10,516 here.
    assert!(
        points(&occasion) < 10 * occasion_population.subjects.len() as u64,
        "{occasion:?}"
    );

    // Every one of these fits ran each of its leaf axes inside the region its thread request
    // opened. The occasion fit's objective is evaluated by a function that takes no policy, and
    // used to run on the ambient pool whatever thread count the fit was given.
    for snapshot in [&numeric, &categorical, &plain, &occasion] {
        assert!(snapshot.leaf_axes > 0);
        assert_eq!(snapshot.leaf_axes_outside_regions, 0, "{snapshot:?}");
        assert_eq!(snapshot.thread_requests_not_honoured, 0, "{snapshot:?}");
    }

    // None of these fits enumerated a per-record report entry: a fit reads an operator's numbers.
    // Each closure, metric block and occasion closure used to build one zero matrix per source
    // record per call and free them on the calling thread. The report of the same closure, asked
    // for once, enumerates every record of the population, which is what the counter counts.
    for snapshot in [&numeric, &categorical, &plain, &occasion] {
        assert_eq!(snapshot.record_report_entries, 0, "{snapshot:?}");
    }
    let (_, report) = counted(|| {
        mantra_information::population_laplace_nll_implicit_function_theorem_closure(
            &plain_plan,
            &plain_population,
            &policy,
        )
        .unwrap()
    });
    assert_eq!(
        report.record_report_entries,
        plain_population.total_records as u64
    );

    // The counts are deterministic, so the README's table is this test's own output: written
    // with `MANTRA_WRITE_EVIDENCE` set, compared with the committed report otherwise.
    // `closing_prior_mean_binds`: the binds of the single-level closing evaluation's second
    // start (issue #392); the occasion model binds no covariate, so its own second start (issue
    // #400) binds none.
    let row = |workload: &str,
               population: &SegmentedPopulation,
               snapshot: &ExecutionTelemetry,
               closing_prior_mean_binds: u64| {
        serde_json::json!({
            "workload": workload,
            "subjects": population.subjects.len(),
            "covariate_plan_binds": snapshot.covariate_plan_binds,
            "closing_prior_mean_binds": closing_prior_mean_binds,
            "plan_body_copies": snapshot.plan_body_copies,
            "plan_compiles": snapshot.plan_compiles,
            "plan_value_updates": snapshot.plan_value_updates,
            "plan_data_read_scans": snapshot.plan_data_read_scans,
        })
    };
    let evidence = serde_json::json!({
        "issue": 17,
        "stage": 2,
        "fit": "rtr, 8 iterations, 2 threads",
        "rows": [
            row("numeric covariate (validation/covariates)", &numeric_population, &numeric,
                numeric_cold),
            row("categorical covariate (validation/categorical_covariates, sex)",
                &categorical_population, &categorical, categorical_cold),
            row("no covariate (validation/basic)", &plain_population, &plain, 0),
            row("occasion model, 4 iterations (validation/iov_lumped_eta)",
                &occasion_population, &occasion, 0),
        ],
    });
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../validation/execution/reports/execution_prepared_counters.json");
    if std::env::var_os("MANTRA_WRITE_EVIDENCE").is_some() {
        std::fs::write(
            &path,
            serde_json::to_string_pretty(&evidence).unwrap() + "\n",
        )
        .unwrap();
    } else {
        let committed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(
            committed, evidence,
            "the plan-binding counters changed: rerun `just execution-prepared-counters`"
        );
    }
}

/// What a plan body's expressions read depends on the expressions alone, so a value-only update
/// keeps it (issue #341): a posterior sampler writes new values at every leapfrog step, and each
/// new body used to scan its expressions again (7% of a gradient on the calibration posterior).
#[test]
fn a_value_only_update_keeps_what_the_body_reads() {
    let plan = plan(include_bytes!(
        "../../../validation/basic/fixtures/simple_covariate.model.json"
    ));
    assert!(plan.values_reach_three_fields());
    let fixed: Vec<f64> = plan
        .free_fixed_coordinates()
        .iter()
        .map(|v| v + 0.1)
        .collect();
    let residual: Vec<f64> = plan
        .free_residual_log_coordinates()
        .iter()
        .map(|v| v - 0.1)
        .collect();
    // Updates from a plan nothing has asked yet, as a sampler's base plan is: the first one
    // scans the body it starts from, and no update's new body scans again.
    let (moved, counts) = counted(|| {
        let mut moved = None;
        for step in 0..4 {
            let shift = 0.01 * step as f64;
            let fixed: Vec<f64> = fixed.iter().map(|v| v + shift).collect();
            let next = plan
                .with_free_population_values(&fixed, &residual, None)
                .unwrap();
            assert!(next.uses_covariates());
            moved = Some(next);
        }
        moved.unwrap()
    });
    assert_eq!(counts.plan_value_updates, 4);
    assert_eq!(counts.plan_data_read_scans, 1, "{counts:?}");
    assert_eq!(moved.covariate_ids(), plan.covariate_ids());
    let moved = plan
        .with_free_population_values(&fixed, &residual, None)
        .unwrap();
    // The moved plan is the recompiled one, and its reads are the same.
    let recompiled = plan
        .with_free_fixed_coordinates(&fixed)
        .unwrap()
        .with_free_residual_log_coordinates(&residual)
        .unwrap();
    assert!(moved == recompiled);
    assert_eq!(moved.covariate_ids(), recompiled.covariate_ids());
}
