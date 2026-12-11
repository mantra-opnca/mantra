//! Issue #386: a cold conditional-mode search of a subject in a plan with a hidden chain starts
//! from the prior mean and from one prior standard deviation either way along each whitened axis,
//! and keeps the lowest joint objective. Issue #404 added starts at two and three SDs
//! (`crates/mantra-fit/tests/hidden_markov_wide_cold_starts.rs`).
//!
//! The fixture is the bivariate FEV1 and PRO model of Brekkan et al. (2019) with its data, frozen
//! from the `hmm-fev1-pro-bivariate` example. A subject whose records look like the exacerbation
//! state from the population's level has a second conditional mode: its level one shift away,
//! every visit read as an exacerbation. From the prior mean a local search reaches that mode for
//! 14 of the 40 subjects at the package's values, and the three-node adaptive quadrature centred
//! there put the population objective at -484.6 where the lower modes give -592.7, and biased the
//! exacerbation-to-remission logit of a fit by one unit.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::{
    evaluate_population, evaluate_subject_detailed_seeded, joint_objective_gap, SubjectEvaluation,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

fn fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
    let package = load_model_package(include_bytes!(
        "../../../fixtures/hidden_markov_shared_chain_bivariate.model.json"
    ))
    .unwrap()
    .package;
    let events = load_event_document(include_bytes!(
        "../../../fixtures/hidden_markov_shared_chain_bivariate.events.json"
    ))
    .unwrap();
    (
        package.compile().unwrap(),
        compile_event_document(&events.document).unwrap(),
    )
}

fn threads(count: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(count),
        ..RuntimePolicy::default()
    }
}

fn search(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    subject: &str,
    seed: Option<&[f64]>,
) -> SubjectEvaluation {
    let subject = population
        .subjects
        .iter()
        .find(|s| s.subject.0 == subject)
        .unwrap();
    let evaluation = evaluate_subject_detailed_seeded(plan, subject, &threads(1), seed).unwrap();
    assert!(evaluation.converged, "{}", subject.subject.0);
    evaluation
}

/// Fails under a cold search from the prior mean alone: for these subjects it stops at the mode
/// that reads every visit as an exacerbation, 5 to 16 nats of joint objective above the lower
/// one. A search started at that mode stays there, so it is a mode, and a search started at the
/// kept one stays there too.
#[test]
fn a_cold_search_keeps_the_lower_mode_the_prior_mean_start_misses() {
    let (plan, population) = fixture();
    // Each subject's label-switched mode, as the prior-mean search alone found it.
    for (subject, switched_seed) in [
        ("s23", [-0.055, -0.235, 0.009]),
        ("s29", [-0.055, -0.277, 0.006]),
        ("s13", [-0.142, -0.377, 0.01]),
    ] {
        let cold = search(&plan, &population, subject, None);
        let switched = search(&plan, &population, subject, Some(&switched_seed));
        assert!(
            cold.conditional_nll < switched.conditional_nll - 5.0,
            "{subject}: cold {} against the switched mode's {}",
            cold.conditional_nll,
            switched.conditional_nll
        );
        let again = search(&plan, &population, subject, Some(&cold.eta));
        assert!(
            (again.conditional_nll - cold.conditional_nll).abs()
                <= joint_objective_gap(cold.conditional_nll),
            "{subject}: {} against {}",
            again.conditional_nll,
            cold.conditional_nll
        );
    }
}

/// The starts' choice is a fixed function of each subject's searches: the population evaluation
/// is the same on one thread and on four.
#[test]
fn the_cold_starts_choice_is_thread_invariant() {
    let (plan, population) = fixture();
    let one = evaluate_population(&plan, &population, &threads(1)).unwrap();
    let four = evaluate_population(&plan, &population, &threads(4)).unwrap();
    assert_eq!(
        serde_json::to_value(&one.subjects).unwrap(),
        serde_json::to_value(&four.subjects).unwrap()
    );
}
