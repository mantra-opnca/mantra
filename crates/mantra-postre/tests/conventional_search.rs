//! The conventional sample-based searches on exact fits (issue #365): COSSAC, SAMBA and covSAMBA
//! through `search_covariates`, each structure refitted as `LaplaceContinuous` and its
//! conditional distributions sampled by the engine's chains at that fit.

mod support;

use mantra_model::RuntimePolicy;
use mantra_screening::covariate_search::request::{search_covariates, CovariateSearchRequest};
use mantra_screening::covariate_search::search::CovariateSearchReport;
use serde_json::json;
use support::base;

fn request(search: serde_json::Value, backend: serde_json::Value) -> CovariateSearchRequest {
    let group = |parameter: &str, covariate: &str, reference: f64| {
        json!({"individual_parameter": parameter, "covariate": covariate,
               "entry": "multiplicative", "chart": {"kind": "log"},
               "forms": [{"kind": "linear", "reference": reference}]})
    };
    serde_json::from_value(json!({
        "schema_version": "mantra.covariate-search-request/v1alpha1",
        "candidates": {"groups": [group("CL_i", "WT", 70.0), group("CL_i", "AGE", 40.0)]},
        "backend": backend,
        "search": search,
    }))
    .unwrap()
}

fn run(request: &CovariateSearchRequest, threads: Option<usize>) -> CovariateSearchReport {
    let base = base();
    let (population, _) = support::signal_population();
    let policy = RuntimePolicy {
        num_threads: threads,
        ..RuntimePolicy::default()
    };
    search_covariates(&base.package, &base.fit, &population, &policy, request).unwrap()
}

fn text(report: &CovariateSearchReport) -> String {
    serde_json::to_string(report).unwrap()
}

#[test]
fn cossac_on_exact_refits_adds_the_group_its_samples_rank_first() {
    let laplace = json!({"estimator": "laplace"});
    let request_ = request(json!({"method": "cossac", "seed": 365}), laplace.clone());
    let report = run(&request_, Some(1));
    assert!(report.failure.is_none(), "{:?}", report.failure);
    assert_eq!(report.method, "cossac");
    assert_eq!(report.objective, "LaplaceContinuous");
    assert!(
        report.selected_groups.contains(&"CL_i~WT".to_string()),
        "{report:#?}"
    );
    // The first pass is backward on a model with nothing to remove; the second ranks both
    // groups on the samples and fits weight first.
    assert_eq!(report.steps[0].phase, "backward");
    assert!(report.steps[0].candidates.is_empty());
    let forward = &report.steps[1];
    assert_eq!(forward.phase, "forward");
    assert_eq!(forward.tests.len(), 2);
    assert!(forward.candidates[0].change.starts_with("CL_i~WT"));
    assert_eq!(
        forward.chosen.as_deref(),
        Some(forward.candidates[0].change.as_str())
    );
    // Monolix's replicate rule: eight subjects take the ten-sample cap.
    let first = &report.samplers[0];
    assert_eq!(first.replicates, 10);
    assert!(first.proposals["random_walk"].proposed > 0);
    assert_eq!(first.failed_proposals, 0);
    // One set of samples per model: the two passes at the base model share the first.
    assert_eq!(report.samplers[0].iteration, 1);
    assert!(report.samplers.len() < report.steps.len());
    assert!(report.note.contains("no agreement with Monolix is claimed"));
    // The same report at every thread count; another seed draws other samples.
    for threads in [2, 8] {
        assert_eq!(text(&report), text(&run(&request_, Some(threads))));
    }
    let other = run(
        &request(json!({"method": "cossac", "seed": 366}), laplace),
        Some(1),
    );
    assert_ne!(
        report.steps[1].tests[0].p_value,
        other.steps[1].tests[0].p_value
    );
}

#[test]
fn samba_and_covsamba_differ_only_in_their_replicates() {
    let laplace = json!({"estimator": "laplace"});
    let samba = run(
        &request(json!({"method": "samba", "seed": 365}), laplace.clone()),
        Some(1),
    );
    let covsamba = run(
        &request(json!({"method": "covsamba", "seed": 365}), laplace.clone()),
        Some(1),
    );
    assert!(samba.failure.is_none() && covsamba.failure.is_none());
    assert_eq!(samba.samplers[0].replicates, 1);
    assert_eq!(covsamba.samplers[0].replicates, 10);
    assert!(covsamba.note.contains("no published description"));
    assert!(!samba.note.contains("no published description"));
    assert!(
        covsamba.selected_groups.contains(&"CL_i~WT".to_string()),
        "{covsamba:#?}"
    );
    assert!(covsamba.stop.starts_with("the selection returned"));
    // covSAMBA with one replicate is SAMBA, to the byte but for its name and note.
    let one = run(
        &request(
            json!({"method": "covsamba", "seed": 365, "replicates": 1}),
            laplace,
        ),
        Some(1),
    );
    assert_eq!(one.steps, samba.steps);
    assert_eq!(one.selected, samba.selected);
}

/// The Monolix-like estimator: each structure fitted by the SAEM reference stage and scored by
/// the importance-sampling evaluation, both on short declared schedules here.
fn saem_backend() -> serde_json::Value {
    let mut saem = serde_json::to_value(mantra_fit::SaemPolicy::default()).unwrap();
    for (rule, value) in [
        ("adaptation_iterations", 20),
        ("burn_in_iterations", 40),
        ("accumulation_iterations", 60),
        ("retained_iterations", 60),
    ] {
        saem[rule] = json!(value);
    }
    let mut importance =
        serde_json::to_value(mantra_fit::ImportanceSamplingPolicy::default()).unwrap();
    importance["draws"] = json!(300);
    importance["minimum_effective_sample_size"] = json!(50.0);
    json!({"estimator": "saem_importance", "saem": saem, "importance": importance})
}

#[test]
fn cossac_on_saem_fits_names_its_estimator_and_the_error_of_each_change() {
    let request_ = request(json!({"method": "cossac", "seed": 365}), saem_backend());
    let report = run(&request_, Some(1));
    assert!(report.failure.is_none(), "{:?}", report.failure);
    assert_eq!(report.objective, "ImportanceSamplingContinuous");
    assert!(report.note.contains("Monte Carlo estimate"));
    let fit = report.fit.as_ref().unwrap();
    assert!(fit.value_standard_error.is_some_and(|se| se > 0.0));
    let forward = report
        .steps
        .iter()
        .find(|step| step.phase == "forward")
        .unwrap();
    let first = &forward.candidates[0];
    assert!(first.change.starts_with("CL_i~WT"));
    assert!(first.delta_standard_error.is_some_and(|se| se > 0.0));
    assert!(
        report.selected_groups.contains(&"CL_i~WT".to_string()),
        "{report:#?}"
    );
    for threads in [2, 8] {
        assert_eq!(text(&report), text(&run(&request_, Some(threads))));
    }
}
