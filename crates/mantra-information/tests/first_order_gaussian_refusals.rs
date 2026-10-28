//! Issue #305: the `FirstOrderGaussianContinuous` objective refuses, by feature name and before
//! any subject is evaluated, every plan whose density has a term the first-order Gaussian law does
//! not: every hierarchy but single-level subject random effects, every likelihood but the built-in
//! normal family and the log-normal residual (custom, transform-both-sides and sample-size-scaled
//! desugar to custom; mixed, hidden-Markov and library distributions are custom too), residual-
//! effect bindings, observed lags, FREM covariate densities, and free omega/sigma leaf reads. An
//! aggregate record only reaches a plan with an aggregate likelihood, which is refused here. A
//! censored record (in each direction) fails its subject by name instead, with its rows.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_information::{
    first_order_gaussian_evaluation, FirstOrderInformationVariant, FirstOrderSubjectFailureCode,
    FirstOrderUnsupportedRecordState, FirstOrderWant,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn plan_of(bytes: &[u8]) -> ExecutableModelPlan {
    load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn plan(path: &str) -> ExecutableModelPlan {
    plan_of(&std::fs::read(root().join(path)).unwrap())
}

fn population(path: &str) -> SegmentedPopulation {
    let events = load_event_document(&std::fs::read(root().join(path)).unwrap()).unwrap();
    compile_event_document(&events.document).unwrap()
}

fn oral_population() -> SegmentedPopulation {
    population("validation/design_information/fixtures/oral.events.json")
}

fn refusal(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> String {
    first_order_gaussian_evaluation(
        plan,
        population,
        mantra_information::linearization::LinearizationPoint::Zero,
        FirstOrderInformationVariant::Full,
        FirstOrderWant::ValueScoreFisher,
        &RuntimePolicy::default(),
    )
    .unwrap_err()
    .to_string()
}

fn assert_refused(case: &str, plan: &ExecutableModelPlan, needle: &str) {
    let text = refusal(plan, &oral_population());
    assert!(
        text.contains(needle),
        "{case}: expected `{needle}` in the refusal, got: {text}"
    );
}

#[test]
fn every_unsupported_plan_feature_is_refused_by_name() {
    let cases: &[(&str, &str, &str)] = &[
        (
            "population mixture",
            "validation/population_mixture/fixtures/two_class_recovery.model.json",
            "population_mixture",
        ),
        (
            "occasion-level random effects",
            "fixtures/one_compartment_oral_iov_formulation.model.json",
            "occasion-level random effects",
        ),
        (
            "group-level random effects",
            "fixtures/one_compartment_iv_bolus_group_only.model.json",
            "group-level",
        ),
        (
            "iov_lumped",
            "fixtures/one_compartment_oral_iov_lumped.model.json",
            "iov_lumped",
        ),
        (
            "observed lag",
            "validation/observed_lag_likelihoods/fixtures/seizure_clustering.model.json",
            "observed-lag likelihood",
        ),
        (
            "transform both sides",
            "validation/tbs_likelihoods/fixtures/one_compartment_tbs_box_cox.model.json",
            "custom likelihood",
        ),
        (
            "sample-size scaled",
            "validation/mbma/fixtures/one_compartment_sample_size_scaled.model.json",
            "custom likelihood",
        ),
        (
            "hidden Markov",
            "validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json",
            "custom likelihood",
        ),
        (
            "mixed likelihood",
            "validation/mixed_likelihoods/fixtures/cub.model.json",
            "custom likelihood",
        ),
        (
            "library distribution",
            "validation/mixed_likelihoods/fixtures/zero_inflated_poisson.model.json",
            "custom likelihood",
        ),
        (
            "aggregate likelihood",
            "validation/mbma/fixtures/one_compartment_mbma_truncated_summary.model.json",
            "custom likelihood",
        ),
        (
            "FREM",
            "fixtures/frem/one_compartment_oral_frem.model.json",
            "FREM covariates",
        ),
        (
            "omega leaf read",
            "validation/linear_algebra/fixtures/solve_initial.model.json",
            "omega/sigma leaves",
        ),
        (
            "sigma leaf read",
            "validation/omega_sigma_leaves/fixtures/sigma_mean_scale_variance_form.model.json",
            "omega/sigma leaves",
        ),
    ];
    for (case, path, needle) in cases {
        assert_refused(case, &plan(path), needle);
    }
}

#[test]
fn a_residual_effect_binding_is_refused_by_name() {
    let mut value: serde_json::Value = serde_json::from_slice(
        &std::fs::read(
            root().join("validation/design_information/fixtures/oral_combined.model.json"),
        )
        .unwrap(),
    )
    .unwrap();
    value["scientific_model"]["residual_effects"] = serde_json::json!([
        {"id": "ROG_SIGMA", "scale": "SIGMA_ADD", "effect": "ETA_CL"}
    ]);
    let plan = plan_of(&serde_json::to_vec(&value).unwrap());
    assert!(!plan.residual_effect_bindings.is_empty());
    assert_refused("residual-effect binding", &plan, "residual");
}

/// A censored record in each direction fails its subject, with the record's state and source
/// rows, and leaves every other subject evaluated.
#[test]
fn a_censored_record_in_every_direction_fails_its_subject() {
    let source = root().join("validation/design_information/fixtures/oral.events.json");
    let base: serde_json::Value = serde_json::from_slice(&std::fs::read(source).unwrap()).unwrap();
    let plan = plan("validation/design_information/fixtures/oral_combined.model.json");
    for limits in [
        serde_json::json!({"lloq": 0.5}),
        serde_json::json!({"direction": "right", "uloq": 0.5}),
        serde_json::json!({"direction": "interval", "lloq": 0.1, "uloq": 0.5}),
    ] {
        let mut events = base.clone();
        let records = events["records"].as_array_mut().unwrap();
        let row = records
            .iter()
            .position(|r| r["kind"] == "observation")
            .unwrap();
        let mut censored = serde_json::json!({
            "subject": records[row]["subject"],
            "time": records[row]["time"],
            "order": null,
            "source_row": records[row]["source_row"],
            "kind": "censored_observation",
        });
        for (key, value) in limits.as_object().unwrap() {
            censored[key] = value.clone();
        }
        let source_row = records[row]["source_row"].as_u64().unwrap() as usize;
        records[row] = censored;
        let loaded = load_event_document(&serde_json::to_vec(&events).unwrap()).unwrap();
        let population = compile_event_document(&loaded.document).unwrap();
        let evaluation = first_order_gaussian_evaluation(
            &plan,
            &population,
            mantra_information::linearization::LinearizationPoint::Zero,
            FirstOrderInformationVariant::Full,
            FirstOrderWant::ValueScoreFisher,
            &RuntimePolicy::default(),
        )
        .unwrap();
        assert!(!evaluation.is_complete(), "{limits}");
        assert_eq!(evaluation.failures.len(), 1, "{limits}");
        let failed = &evaluation.failures[0];
        assert_eq!(failed.code, FirstOrderSubjectFailureCode::UnsupportedRecord);
        assert_eq!(
            failed.record_state,
            Some(FirstOrderUnsupportedRecordState::Censored)
        );
        assert_eq!(failed.source_rows, vec![source_row]);
        assert_eq!(
            evaluation.subjects.len() + 1,
            population.subjects.len(),
            "{limits}"
        );
        assert_eq!(evaluation.counts.censored, 1);
    }
}
