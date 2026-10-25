//! A longitudinal FREM fit checks, at its starting point, that a trajectory's structural and
//! covariance pathways are identifiable apart (issue #212, `docs/frem.md`): a null refuses the fit
//! by name, and every other fit carries the check.

use mantra_data::{compile_event_document, load_event_document};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_information::PathwayOverlapOutcome;
use mantra_model::{load_model_package, RuntimePolicy};

const EVENTS: &[u8] =
    include_bytes!("../../../validation/frem/longitudinal/fixtures/linear_trajectory.events.json");

fn fit(model: &[u8]) -> mantra_types::Result<mantra_fit::FitResult> {
    let plan = load_model_package(model)
        .unwrap()
        .package
        .compile()
        .unwrap();
    // The fixture's four subjects three times over, renamed: a fit needs at least as many
    // subjects as Omega has free coordinates.
    let document = load_event_document(EVENTS).unwrap().document;
    let mut population = compile_event_document(&document).unwrap();
    let copies: Vec<_> = (1..3)
        .flat_map(|copy| {
            population.subjects.iter().map(move |subject| {
                let mut subject = subject.clone();
                subject.subject.0 = format!("{}_{copy}", subject.subject.0);
                for record in &mut subject.events {
                    record.subject = subject.subject.clone();
                }
                subject
            })
        })
        .collect();
    population.total_records *= 3;
    population.subjects.extend(copies);
    let config = FitConfig {
        max_iterations: 2,
        ..FitConfig::default()
    };
    fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config,
    )
}

#[test]
fn a_fit_of_a_flat_trajectory_with_both_pathways_is_refused_by_name() {
    let error = fit(include_bytes!(
        "../../../validation/frem/longitudinal/fixtures/flat_trajectory.model.json"
    ))
    .unwrap_err()
    .to_string();
    assert!(error.contains("pathway_overlap"), "{error}");
    assert!(error.contains("trajectory WT"), "{error}");
    assert!(error.contains("the fit's starting point"), "{error}");
}

#[test]
fn a_fit_with_separable_pathways_carries_its_check() {
    let fit = fit(include_bytes!(
        "../../../validation/frem/longitudinal/fixtures/linear_trajectory.model.json"
    ))
    .unwrap();
    let check = fit.pathway_overlap.unwrap();
    assert_eq!(check.operator, "laplace_expected_score_information");
    assert_eq!(check.virtual_subjects, 8);
    assert_eq!(
        check.trajectories[0].outcome,
        PathwayOverlapOutcome::Separable
    );
}
