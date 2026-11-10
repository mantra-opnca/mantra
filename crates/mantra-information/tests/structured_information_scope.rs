//! The occasion, group, group-chain and group-occasion information entry points refuse, by
//! name, a plan without the block they are built for (and the group and group-chain ones a group
//! block combined with an occasion block), instead of returning the eta-only information under
//! their name. A plan with the block they need is accepted.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_information::{
    group_chain_expected_information_blocks_cached, group_chain_fixed_information_at_zero,
    group_expected_information_blocks_cached, group_fixed_information_at_zero,
    group_occasion_expected_information_blocks_cached, occasion_expected_information_blocks_cached,
    occasion_fixed_information_at_conditional_modes,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

fn plan_of(bytes: &[u8]) -> ExecutableModelPlan {
    load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population_of(bytes: &[u8]) -> SegmentedPopulation {
    compile_event_document(&load_event_document(bytes).unwrap().document).unwrap()
}

fn assert_message(case: &str, result: mantra_types::Result<impl std::fmt::Debug>, needle: &str) {
    let error = result.err().map(|e| e.to_string()).unwrap_or_default();
    assert!(
        error.contains(needle),
        "{case}: expected `{needle}`, got `{error}`"
    );
}

#[test]
fn a_plan_without_the_block_is_refused_by_every_structured_entry_point() {
    let plan = plan_of(include_bytes!(
        "../../../validation/basic/fixtures/simple_initial.model.json"
    ));
    let population = population_of(include_bytes!(
        "../../../validation/basic/fixtures/simple_population.events.json"
    ));
    let policy = RuntimePolicy::default();
    let group = "needs a group-level random-effect block; use the eta-only expected information";
    assert_message(
        "group at zero",
        group_fixed_information_at_zero(&plan, &population, &policy),
        group,
    );
    assert_message(
        "group blocks",
        group_expected_information_blocks_cached(&plan, &population, &policy, 1e-6),
        group,
    );
    assert_message(
        "group chain at zero",
        group_chain_fixed_information_at_zero(&plan, &population, &policy),
        group,
    );
    assert_message(
        "group chain blocks",
        group_chain_expected_information_blocks_cached(&plan, &population, &policy, 1e-6),
        group,
    );
    assert_message(
        "occasion at modes",
        occasion_fixed_information_at_conditional_modes(&plan, &population, &policy, None),
        "occasion_fixed_information_at_conditional_modes needs an occasion-level random-effect block",
    );
    assert_message(
        "occasion blocks",
        occasion_expected_information_blocks_cached(&plan, &population, &policy, 1e-6, None),
        "occasion_expected_information_blocks_cached needs an occasion-level random-effect block",
    );
    assert_message(
        "group occasion blocks",
        group_occasion_expected_information_blocks_cached(&plan, &population, &policy, 1e-6),
        "needs a group-level random-effect block; use occasion_expected_information_blocks_cached",
    );
}

#[test]
fn a_group_block_with_an_occasion_block_is_refused_by_the_group_only_entry_points() {
    let group_occasion = plan_of(include_bytes!(
        "../../../fixtures/one_compartment_iv_bolus_group_iov.model.json"
    ));
    let population = population_of(include_bytes!(
        "../../../fixtures/one_compartment_iv_bolus_group_iov.events.json"
    ));
    let policy = RuntimePolicy::default();
    let combined =
        "does not support a group-level random-effect block combined with an occasion/period block";
    assert_message(
        "group at zero",
        group_fixed_information_at_zero(&group_occasion, &population, &policy),
        combined,
    );
    assert_message(
        "group chain at zero",
        group_chain_fixed_information_at_zero(&group_occasion, &population, &policy),
        combined,
    );
    // The group-only plan on the same design is accepted, and the group-occasion plan by its own
    // entry point.
    let group_only = plan_of(include_bytes!(
        "../../../fixtures/one_compartment_iv_bolus_group_only.model.json"
    ));
    let information = group_fixed_information_at_zero(&group_only, &population, &policy).unwrap();
    assert_eq!(information.len(), group_only.free_fixed_indices().len());
    assert!(information.iter().enumerate().all(|(i, row)| row[i] > 0.0));
    assert!(group_occasion_expected_information_blocks_cached(
        &group_occasion,
        &population,
        &policy,
        1e-6
    )
    .is_ok());
}

/// `bytes` with a subject-level residual-effect binding of `scale` to `ETA_CL`.
fn with_binding(bytes: &[u8], scale: &str) -> ExecutableModelPlan {
    let mut value: serde_json::Value = serde_json::from_slice(bytes).unwrap();
    value["scientific_model"]["residual_effects"] = serde_json::json!([
        {"id": "ROG_SIGMA", "scale": scale, "effect": "ETA_CL"}
    ]);
    let plan = plan_of(&serde_json::to_vec(&value).unwrap());
    assert!(!plan.residual_effect_bindings.is_empty());
    plan
}

/// At each unit's conditional mode a residual-effect binding would be scored against the declared
/// base scale, so every structured fixed-effect information at the modes refuses it by name.
#[test]
fn a_residual_effect_binding_is_refused_at_the_conditional_modes() {
    let policy = RuntimePolicy::default();
    let occasion = with_binding(
        include_bytes!("../../../fixtures/one_compartment_oral_iov_formulation.model.json"),
        "SIGMA_ADD",
    );
    let occasion_population = population_of(include_bytes!(
        "../../../fixtures/one_compartment_oral_iov.events.json"
    ));
    assert_message(
        "occasion",
        occasion_fixed_information_at_conditional_modes(
            &occasion,
            &occasion_population,
            &policy,
            None,
        ),
        "occasion_fixed_information_at_conditional_modes does not yet support a residual-effect binding",
    );

    let group_population = population_of(include_bytes!(
        "../../../fixtures/one_compartment_iv_bolus_group_iov.events.json"
    ));
    let group = with_binding(
        include_bytes!("../../../fixtures/one_compartment_iv_bolus_group_only.model.json"),
        "SIGMA_ADD",
    );
    assert_message(
        "group",
        mantra_information::group_fixed_information_at_conditional_modes(
            &group,
            &group_population,
            &policy,
            None,
        ),
        "group_fixed_information_at_conditional_modes does not yet support a residual-effect binding",
    );
    let group_occasion = with_binding(
        include_bytes!("../../../fixtures/one_compartment_iv_bolus_group_iov.model.json"),
        "SIGMA_ADD",
    );
    assert_message(
        "group occasion",
        mantra_information::group_occasion_fixed_information_at_conditional_modes(
            &group_occasion,
            &group_population,
            &policy,
            None,
        ),
        "group_occasion_fixed_information_at_conditional_modes does not yet support a residual-effect binding",
    );
    let chain = with_binding(
        include_bytes!("../../../validation/r_cli_parity/fixtures/group_chain.model.json"),
        "SIGMA_ADD",
    );
    let chain_population = population_of(include_bytes!(
        "../../../validation/r_cli_parity/fixtures/group_chain.events.json"
    ));
    assert_message(
        "group chain",
        mantra_information::group_chain_fixed_information_at_conditional_modes(
            &chain,
            &chain_population,
            &policy,
            None,
        ),
        "group_chain_fixed_information_at_conditional_modes does not yet support a residual-effect binding",
    );
    // Without the binding the occasion information at the modes is formed.
    let plain = plan_of(include_bytes!(
        "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
    ));
    assert!(occasion_fixed_information_at_conditional_modes(
        &plain,
        &occasion_population,
        &policy,
        None
    )
    .is_ok());
}
