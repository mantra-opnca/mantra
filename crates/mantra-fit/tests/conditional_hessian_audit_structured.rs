//! Issue #271: the occasion, group, group-occasion and group-chain fitters audit their own
//! Laplace blocks through the same function `fit_with_optimizer` does.
//!
//! For each fitter: a fit that asks for nothing reports nothing (the key is not in the result);
//! the same fit asked to list every block lists one per subject, group or unit, every one
//! audited against the log-determinant the fit reported for it; the two results agree in
//! everything else; and the finding does not point at an adaptive-quadrature objective these
//! fitters do not have.

#[path = "support/group_chain.rs"]
mod chain;
#[path = "support/group_occasion_recovery_fixture.rs"]
mod group_occasion;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::group_chain_fit::fit_trust_region_group_chain_experimental;
use mantra_fit::group_fit::{fit_trust_region_group_experimental, GroupFitConfig};
use mantra_fit::group_occasion_fit::{
    fit_trust_region_group_occasion_experimental, GroupOccasionFitConfig,
};
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion_experimental, OccasionFitConfig, OccasionInnerTreatment,
};
use mantra_fit::{FitConfig, StoppingPolicy};
use mantra_information::LogdetGradientCandidate;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde::Serialize;
use serde_json::Value;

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

fn short(flag_below: Option<f64>) -> FitConfig {
    FitConfig {
        max_iterations: 3,
        conditional_hessian_flag_below: flag_below,
        ..FitConfig::default()
    }
}

/// Runs `fit` asking for nothing and asking for every block, and checks the pair.
fn check<R: Serialize>(
    fitter: &str,
    block_kind: &str,
    blocks: usize,
    fit: impl Fn(FitConfig) -> R,
) {
    let silent = serde_json::to_value(fit(short(None))).unwrap();
    assert!(
        silent.get("conditional_hessian_audit").is_none(),
        "{fitter}: {}",
        silent["conditional_hessian_audit"]
    );
    // Nor did any evaluation on the way regularise a block or stop a search short (issue #276).
    assert!(
        silent.get("block_evaluations").is_none(),
        "{fitter}: {}",
        silent["block_evaluations"]
    );
    let mut listed = serde_json::to_value(fit(short(Some(1e300)))).unwrap();
    let audit = listed
        .as_object_mut()
        .unwrap()
        .remove("conditional_hessian_audit")
        .unwrap_or_else(|| panic!("{fitter}: no audit"));
    // The finding is the last of the fit's boundary diagnostics, and the only difference.
    assert_eq!(
        listed["boundary_diagnostics"].as_array_mut().unwrap().pop(),
        Some(audit["message"].clone()),
        "{fitter}"
    );
    assert_eq!(listed, silent, "{fitter}: the threshold changed the fit");

    // The opt-in stop, declared above every block: the fit ends where it started, not converged,
    // with a block in its trace.
    let stopped = serde_json::to_value(fit(FitConfig {
        stopping: StoppingPolicy {
            conditional_hessian_stop_below: Some(1e300),
            ..StoppingPolicy::default()
        },
        ..short(None)
    }))
    .unwrap();
    assert_eq!(stopped["converged"], false, "{fitter}");
    let trace = stopped["iterations"].as_array().unwrap();
    assert_eq!(trace.len(), 1, "{fitter}");
    assert_eq!(
        trace[0]["rejection_reason"], "conditional-hessian-nearly-singular",
        "{fitter}"
    );
    assert!(trace[0]["rejection_detail"]
        .as_str()
        .unwrap()
        .contains("smallest prior-whitened eigenvalue of its conditional Hessian"));
    assert_ne!(
        stopped["model"], silent["model"],
        "{fitter}: the stopped fit moved"
    );

    assert_eq!(audit["objective"], "LaplaceContinuous");
    assert_eq!(audit["block_kind"], block_kind, "{fitter}");
    assert_eq!(audit["total_blocks"], blocks, "{fitter}");
    assert_eq!(audit["audited_blocks"], blocks, "{fitter}");
    assert_eq!(audit["blocks_without_evaluation"], 0);
    assert_eq!(audit["not_audited"], Value::Array(Vec::new()), "{fitter}");
    let flagged = audit["flagged"].as_array().unwrap();
    assert_eq!(flagged.len(), blocks);
    for block in flagged {
        assert_eq!(block["finding"], "nearly_singular", "{fitter}: {block}");
        assert!(
            block["smallest_prior_whitened_eigenvalue"]
                .as_f64()
                .unwrap()
                > 0.0
        );
        let recomputed = block["hessian_log_determinant"].as_f64().unwrap();
        let reported = block["reported_hessian_log_determinant"].as_f64().unwrap();
        assert!(
            (recomputed - reported).abs() <= 1e-9 * reported.abs().max(1.0),
            "{fitter}: {recomputed} vs {reported}"
        );
        assert!(!block["widest_direction"].as_array().unwrap().is_empty());
    }
    let message = audit["message"].as_str().unwrap();
    assert!(
        message.contains(&format!("{fitter} has no adaptive-quadrature objective")),
        "{message}"
    );
    assert!(!message.contains("--agq-nodes"), "{message}");
}

#[test]
fn the_occasion_fitter_audits_each_subjects_joint_block() {
    let plan = plan(include_bytes!(
        "../../../validation/iov_lumped_eta/fixtures/initial_occasion.model.json"
    ));
    let population = population(include_bytes!(
        "../../../validation/iov_lumped_eta/fixtures/population.events.json"
    ));
    check(
        "fit_trust_region_occasion_experimental",
        "subject_with_occasions",
        population.subjects.len(),
        |fit| {
            fit_trust_region_occasion_experimental(
                &plan,
                &population,
                &RuntimePolicy::default(),
                &OccasionFitConfig {
                    fit,
                    inner: OccasionInnerTreatment::WarmStart,
                    logdet_gradient:
                        LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                            step: 1e-4,
                        },
                },
            )
            .unwrap()
        },
    );
}

#[test]
fn the_group_fitter_audits_each_groups_joint_block() {
    let population = chain::generate_population(0x81_0081_0081_0D51);
    let plan = chain::group_chain_model(4.0, chain::TRUE_V, 0.4, 0.06, 0.04, None)
        .compile()
        .unwrap();
    let groups = fit_trust_region_group_experimental(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &GroupFitConfig {
            fit: short(None),
            logdet_step: 1e-4,
        },
    )
    .unwrap()
    .group_count;
    assert!(groups > 1);
    check(
        "fit_trust_region_group_experimental",
        "group",
        groups,
        |fit| {
            fit_trust_region_group_experimental(
                &plan,
                &population,
                &RuntimePolicy::default(),
                &GroupFitConfig {
                    fit,
                    logdet_step: 1e-4,
                },
            )
            .unwrap()
        },
    );
}

#[test]
fn the_group_chain_fitter_audits_each_units_joint_block() {
    let population = chain::generate_population(0x81_0081_0081_0D51);
    let plan = chain::group_chain_model(4.0, chain::TRUE_V, 0.4, 0.06, 0.04, Some(0.13))
        .compile()
        .unwrap();
    let config = |fit: FitConfig| {
        let mut config = chain::fit_config();
        config.fit = fit;
        config
    };
    let units = fit_trust_region_group_chain_experimental(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config(short(None)),
    )
    .unwrap()
    .unit_count;
    check(
        "fit_trust_region_group_chain_experimental",
        "group_chain_unit",
        units,
        |fit| {
            fit_trust_region_group_chain_experimental(
                &plan,
                &population,
                &RuntimePolicy::default(),
                &config(fit),
            )
            .unwrap()
        },
    );
}

#[test]
fn the_group_occasion_fitter_audits_each_groups_joint_block() {
    let population = group_occasion::generate_population(0x81_0C0D_E081_0C0D, 4, 3);
    let plan =
        group_occasion::group_occasion_model(3.0, group_occasion::TRUE_V, 0.6, 0.16, 0.12, 0.25);
    let config = |fit: FitConfig| GroupOccasionFitConfig {
        fit,
        logdet_step: 1e-4,
    };
    let groups = fit_trust_region_group_occasion_experimental(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config(short(None)),
    )
    .unwrap()
    .group_count;
    check(
        "fit_trust_region_group_occasion_experimental",
        "group_with_occasions",
        groups,
        |fit| {
            fit_trust_region_group_occasion_experimental(
                &plan,
                &population,
                &RuntimePolicy::default(),
                &config(fit),
            )
            .unwrap()
        },
    );
}
