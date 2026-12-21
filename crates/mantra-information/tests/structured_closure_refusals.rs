//! The structured Laplace closures, the occasion basis and the small request checks refuse, by
//! name, a plan without the block they are built for and a theta of the wrong length, instead of
//! returning a closure of another latent structure under their name (issues #81, #293, #54,
//! #329).

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_information::checkpointed_adjoint::refuse_unless_fixed_effects;
use mantra_information::efficient_information::efficient_information;
use mantra_information::louis::LouisRequest;
use mantra_information::score_shapes::NullShape;
use mantra_information::{
    group_chain_model_at_theta, group_chain_theta_coordinates, group_model_at_theta,
    group_occasion_model_at_theta, group_occasion_theta_coordinates, group_theta_coordinates,
    population_group_chain_laplace_nll_closure, population_group_chain_laplace_nll_closure_batched,
    population_group_laplace_nll_closure, population_group_laplace_nll_closure_batched,
    population_group_occasion_laplace_nll_closure,
    population_group_occasion_laplace_nll_closure_batched, MovingBasis,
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

fn refusal<T>(case: &str, result: mantra_types::Result<T>) -> String {
    match result {
        Ok(_) => panic!("{case}: accepted"),
        Err(error) => error.to_string(),
    }
}

fn assert_close(left: &[f64], right: &[f64]) {
    assert_eq!(left.len(), right.len());
    for (a, b) in left.iter().zip(right) {
        assert!(
            (a - b).abs() <= 1e-12 * (1.0 + b.abs()),
            "{left:?} vs {right:?}"
        );
    }
}

fn simple() -> (ExecutableModelPlan, SegmentedPopulation) {
    (
        plan_of(include_bytes!(
            "../../../validation/basic/fixtures/simple_initial.model.json"
        )),
        population_of(include_bytes!(
            "../../../validation/basic/fixtures/simple_population.events.json"
        )),
    )
}

#[test]
fn every_group_closure_refuses_a_plan_without_a_group_block() {
    let (plan, population) = simple();
    let policy = RuntimePolicy::default();
    let populations = std::slice::from_ref(&population);
    let cases = [
        (
            "population_group_laplace_nll_closure needs a group-level block",
            refusal(
                "group",
                population_group_laplace_nll_closure(&plan, &population, &policy, 1e-4, None),
            ),
        ),
        (
            "population_group_laplace_nll_closure_batched needs a group-level block",
            refusal(
                "group batched",
                population_group_laplace_nll_closure_batched(
                    &plan,
                    populations,
                    &policy,
                    1e-4,
                    None,
                ),
            ),
        ),
        (
            "population_group_chain_laplace_nll_closure needs a group-level block",
            refusal(
                "chain",
                population_group_chain_laplace_nll_closure(&plan, &population, &policy, 1e-4, None),
            ),
        ),
        (
            "population_group_chain_laplace_nll_closure_batched needs a group-level block",
            refusal(
                "chain batched",
                population_group_chain_laplace_nll_closure_batched(
                    &plan,
                    populations,
                    &policy,
                    1e-4,
                    None,
                ),
            ),
        ),
        (
            "population_group_occasion_laplace_nll_closure needs a group-level block",
            refusal(
                "group occasion",
                population_group_occasion_laplace_nll_closure(
                    &plan,
                    &population,
                    &policy,
                    1e-4,
                    None,
                ),
            ),
        ),
        (
            "population_group_occasion_laplace_nll_closure_batched needs a group-level block",
            refusal(
                "group occasion batched",
                population_group_occasion_laplace_nll_closure_batched(
                    &plan,
                    populations,
                    &policy,
                    1e-4,
                    None,
                ),
            ),
        ),
    ];
    for (needle, message) in cases {
        assert!(
            message.contains(needle),
            "expected `{needle}`, got `{message}`"
        );
    }
}

#[test]
fn the_group_occasion_closure_refuses_a_group_plan_without_an_occasion_block() {
    let plan = plan_of(include_bytes!(
        "../../../fixtures/one_compartment_iv_bolus_group_only.model.json"
    ));
    let population = population_of(include_bytes!(
        "../../../fixtures/one_compartment_iv_bolus_group_iov.events.json"
    ));
    let policy = RuntimePolicy::default();
    let single = refusal(
        "group occasion",
        population_group_occasion_laplace_nll_closure(&plan, &population, &policy, 1e-4, None),
    );
    assert!(
        single.contains(
            "population_group_occasion_laplace_nll_closure needs an occasion-level block"
        ),
        "{single}"
    );
    let batched = refusal(
        "group occasion batched",
        population_group_occasion_laplace_nll_closure_batched(
            &plan,
            std::slice::from_ref(&population),
            &policy,
            1e-4,
            None,
        ),
    );
    assert!(
        batched.contains(
            "population_group_occasion_laplace_nll_closure_batched needs an occasion-level block"
        ),
        "{batched}"
    );
}

#[test]
fn a_theta_of_the_wrong_length_is_refused_and_the_right_one_round_trips() {
    let group = plan_of(include_bytes!(
        "../../../fixtures/one_compartment_iv_bolus_group_only.model.json"
    ));
    let theta = group_theta_coordinates(&group).unwrap();
    let at = group_model_at_theta(&group, &theta).unwrap();
    assert_close(&group_theta_coordinates(&at).unwrap(), &theta);
    let short = refusal("group", group_model_at_theta(&group, &theta[1..]));
    assert_eq!(
        short,
        format!(
            "validation error: theta has {} coordinates; the plan needs {}",
            theta.len() - 1,
            theta.len()
        )
    );

    let group_occasion = plan_of(include_bytes!(
        "../../../fixtures/one_compartment_iv_bolus_group_iov.model.json"
    ));
    let theta = group_occasion_theta_coordinates(&group_occasion).unwrap();
    let at = group_occasion_model_at_theta(&group_occasion, &theta).unwrap();
    assert_close(&group_occasion_theta_coordinates(&at).unwrap(), &theta);
    let long: Vec<f64> = theta.iter().copied().chain([0.0]).collect();
    let message = refusal(
        "group occasion",
        group_occasion_model_at_theta(&group_occasion, &long),
    );
    assert!(
        message.contains(&format!(
            "theta has {} coordinates; the plan needs {}",
            theta.len() + 1,
            theta.len()
        )),
        "{message}"
    );

    let chain = plan_of(include_bytes!(
        "../../../validation/r_cli_parity/fixtures/group_chain.model.json"
    ));
    let theta = group_chain_theta_coordinates(&chain).unwrap();
    let at = group_chain_model_at_theta(&chain, &theta).unwrap();
    assert_close(&group_chain_theta_coordinates(&at).unwrap(), &theta);
    let message = refusal("chain", group_chain_model_at_theta(&chain, &[]));
    assert!(
        message.contains(&format!(
            "theta has 0 coordinates; the plan needs {}",
            theta.len()
        )),
        "{message}"
    );
}

#[test]
fn the_occasion_basis_refuses_a_plan_without_an_occasion_block() {
    let (plan, _) = simple();
    let message = refusal("occasion basis", MovingBasis::for_occasion(&plan, 2));
    assert!(
        message.contains("the occasion basis needs an occasion-level block"),
        "{message}"
    );
}

#[test]
fn a_segmented_occasion_null_has_no_score_test_and_the_others_are_classified() {
    let segmented = plan_of(include_bytes!(
        "../../../fixtures/one_compartment_oral_segmented_iov.model.json"
    ));
    let message = refusal("segmented", NullShape::of(&segmented));
    assert!(
        message.contains("a segmented occasion-level null"),
        "{message}"
    );
    let (plan, _) = simple();
    assert_eq!(NullShape::of(&plan).unwrap(), NullShape::SingleLevel);
    let group = plan_of(include_bytes!(
        "../../../fixtures/one_compartment_iv_bolus_group_only.model.json"
    ));
    assert_eq!(NullShape::of(&group).unwrap(), NullShape::Group);
}

#[test]
fn the_checkpointed_adjoint_refuses_a_plan_with_random_effects() {
    let (plan, _) = simple();
    let message = refusal(
        "adjoint",
        refuse_unless_fixed_effects(&plan, "a_probe_entry_point"),
    );
    assert!(
        message.contains("a_probe_entry_point: the checkpointed adjoint"),
        "{message}"
    );
    assert!(message.contains("declares random effects"), "{message}");
}

#[test]
fn a_louis_request_needs_two_chains_and_four_draws() {
    assert!(LouisRequest::default().validate().is_ok());
    let one_chain = LouisRequest {
        chains: 1,
        ..LouisRequest::default()
    };
    assert!(refusal("chains", one_chain.validate()).contains("louis.chains must be at least two"));
    let few_draws = LouisRequest {
        draws: 3,
        ..LouisRequest::default()
    };
    assert!(refusal("draws", few_draws.validate())
        .contains("louis.draws must be at least four per chain"));
}

#[test]
fn an_efficient_information_refuses_a_ragged_matrix_and_bad_coordinates() {
    let full = vec![vec![4.0, 1.0], vec![1.0, 2.0]];
    let efficient = efficient_information(&full, &[0]).unwrap();
    assert!((efficient.schur[0][0] - (4.0 - 1.0 / 2.0)).abs() < 1e-14);
    let ragged = vec![vec![1.0, 0.0], vec![0.0]];
    assert!(refusal("ragged", efficient_information(&ragged, &[0]))
        .contains("an efficient information needs a square matrix"));
    assert!(refusal("none", efficient_information(&full, &[]))
        .contains("needs at least one tested coordinate"));
    assert!(refusal("outside", efficient_information(&full, &[2]))
        .contains("tested coordinate 2 is outside the 2x2 matrix"));
    assert!(refusal("repeated", efficient_information(&full, &[1, 1]))
        .contains("tested coordinate 1 is repeated"));
}

#[test]
fn the_first_order_law_refuses_censored_records_by_row() {
    use mantra_information::first_order_marginal::{
        FirstOrderInformationVariant, FirstOrderUnsupportedRecordState,
    };
    use mantra_information::linearization::LinearizationPoint;
    use mantra_information::{
        first_order_gaussian_evaluation, information_decomposition, FirstOrderWant, InformationKind,
    };
    let plan = plan_of(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ));
    let population = population_of(include_bytes!(
        "../../../fixtures/one_compartment_oral.events.json"
    ));
    let policy = RuntimePolicy::default();
    let message = refusal(
        "information",
        information_decomposition(
            InformationKind::FirstOrderFisherRao {
                variant: FirstOrderInformationVariant::Full,
                linearization: LinearizationPoint::Zero,
            },
            &plan,
            &population,
            &policy,
            1e-6,
        ),
    );
    assert!(
        message.contains(
            "is censored; the Gaussian law of the records has no censored-record treatment"
        ),
        "{message}"
    );
    let evaluation = first_order_gaussian_evaluation(
        &plan,
        &population,
        LinearizationPoint::Zero,
        FirstOrderInformationVariant::Full,
        FirstOrderWant::Value,
        &policy,
    )
    .unwrap();
    assert!(evaluation.value.is_none());
    assert!(!evaluation.failures.is_empty());
    for failure in &evaluation.failures {
        assert_eq!(
            failure.record_state,
            Some(FirstOrderUnsupportedRecordState::Censored)
        );
        assert!(!failure.source_rows.is_empty());
        assert!(
            failure.message.contains("are censored"),
            "{}",
            failure.message
        );
    }
}
