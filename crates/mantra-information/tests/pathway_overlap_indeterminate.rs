//! Issue #212/#216: where the pathway-overlap check cannot decide, it says why and calls the
//! trajectory `indeterminate`, never `separable`:
//!
//! - the expected score information could not be formed (here: too few virtual subjects);
//! - one pathway has no free coordinate (its structural parameter held).
//!
//! A model with no overlapping trajectory has no check at all.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_information::{pathway_overlap, LaplaceDraws, PathwayOverlapOutcome};
use mantra_model::{held::HeldParameters, load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::SemanticId;

const MODEL: &[u8] =
    include_bytes!("../../../validation/frem/longitudinal/fixtures/linear_trajectory.model.json");
const EVENTS: &[u8] =
    include_bytes!("../../../validation/frem/longitudinal/fixtures/linear_trajectory.events.json");

fn plan() -> ExecutableModelPlan {
    load_model_package(MODEL)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population() -> SegmentedPopulation {
    compile_event_document(&load_event_document(EVENTS).unwrap().document).unwrap()
}

fn draws(virtual_subjects: usize) -> LaplaceDraws {
    LaplaceDraws {
        virtual_subjects,
        seed: 7,
        run_id: None,
    }
}

#[test]
fn an_information_that_cannot_be_formed_leaves_the_overlap_indeterminate() {
    let check = pathway_overlap(
        &plan(),
        &population(),
        &draws(1),
        "start",
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert_eq!(check.trajectories.len(), 1);
    let trajectory = &check.trajectories[0];
    assert_eq!(trajectory.covariate.0, "WT");
    assert_eq!(trajectory.outcome, PathwayOverlapOutcome::Indeterminate);
    assert!(trajectory.relative_eigenvalue.is_none());
    assert!(trajectory.least_informed_direction.is_empty());
    let reason = trajectory.reason.as_deref().unwrap();
    assert!(
        reason.starts_with("the expected score information could not be formed"),
        "{reason}"
    );
    // The tested coordinates are still named.
    assert!(!trajectory.structural_coordinates.is_empty());
    assert!(!trajectory.association_coordinates.is_empty());
    assert_eq!(check.nulls().count(), 0);
}

#[test]
fn a_pathway_with_no_free_coordinate_leaves_the_overlap_indeterminate() {
    let mut held = HeldParameters::default();
    held.structural.insert(SemanticId("G".into()));
    let plan = plan().with_held_parameters(&held).unwrap();
    let check = pathway_overlap(
        &plan,
        &population(),
        &draws(2),
        "start",
        &RuntimePolicy::default(),
    )
    .unwrap();
    let trajectory = &check.trajectories[0];
    assert_eq!(trajectory.outcome, PathwayOverlapOutcome::Indeterminate);
    let reason = trajectory.reason.as_deref().unwrap();
    assert!(
        reason.starts_with("a pathway has no free coordinate"),
        "{reason}"
    );
    assert!(trajectory.structural_coordinates.is_empty());
    assert!(!trajectory.association_coordinates.is_empty());

    // With G free and two virtual subjects per template the nuisance block is not informed by
    // itself, which is undecided too, for its own stated reason; with eight the pathways separate.
    let few = pathway_overlap(
        &self::plan(),
        &population(),
        &draws(2),
        "start",
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert_eq!(
        few.trajectories[0].outcome,
        PathwayOverlapOutcome::Indeterminate
    );
    let reason = few.trajectories[0].reason.as_deref().unwrap();
    assert!(
        reason.starts_with("the coordinates profiled out are not informed by themselves"),
        "{reason}"
    );
    let free = pathway_overlap(
        &self::plan(),
        &population(),
        &draws(8),
        "start",
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert_eq!(
        free.trajectories[0].outcome,
        PathwayOverlapOutcome::Separable,
        "{:?}",
        free.trajectories[0].reason
    );
    assert!(free.trajectories[0].reason.is_none());
    assert!(
        free.trajectories[0].relative_eigenvalue.unwrap()
            >= mantra_information::PATHWAY_OVERLAP_NULL_BELOW
    );
}
