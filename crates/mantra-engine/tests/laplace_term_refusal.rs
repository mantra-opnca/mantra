//! Issue #276: no evaluation reads a Laplace term from a shifted factor. A block whose
//! conditional Hessian has no Cholesky factor where its mode search ended has no Laplace term,
//! and its evaluation fails by name, for every layout of latent block.
//!
//! The population is `crates/support/indefinite_start.rs`'s: one block whose mode search, capped
//! at one step, stops where its whitened Hessian has the eigenvalue -0.317 in closed form,
//! although the Hessian is positive definite both at the prior mean the search starts from and
//! at the mode. Each layout's evaluation must refuse that block and say which it was, leave
//! every other block alone, and evaluate all of them once the search is let run.

use mantra_types::math;
#[path = "../../support/indefinite_start.rs"]
mod indefinite_start;

use indefinite_start::{capped, eigenvalue, first_step, Layout, LAYOUTS};
use mantra_data::SubjectEvents;
use mantra_engine::composed_latent_treatment::{ComposedLatentTreatmentPolicy, FallbackReason};
use mantra_engine::group_chain_execution::group_chain_joint_mode_search;
use mantra_engine::group_membership::{group_chain_units, resolve_group_membership};
use mantra_engine::group_occasion_population::{
    evaluate_population_group_aware, evaluate_population_group_occasion_aware,
    GroupOccasionPopulationSettings,
};
use mantra_engine::occasion_execution::occasion_aware_whitened_hessian_logdet;
use mantra_engine::occasion_population::{
    evaluate_population_occasion_aware, OccasionPopulationSettings, OccasionPopulationTreatment,
    OccasionSubjectOutcome,
};
use mantra_engine::occasions::build_subject_schedules_with_period;

/// One block of an evaluation: its summed mode, or why it has none.
type Blocks = Vec<(String, Result<f64, String>)>;

fn occasion_settings(
    treatment: OccasionPopulationTreatment,
    steps: usize,
) -> OccasionPopulationSettings {
    let policy = capped(steps);
    OccasionPopulationSettings {
        treatment,
        tolerance: policy.eta_tolerance,
        max_iterations: policy.eta_max_iterations,
        generic_ode_solver: policy.generic_ode_solver,
        population_carry_over_budget: None,
    }
}

/// Every block of `layout`'s population, evaluated with mode searches capped at `steps`. A
/// group-layout population evaluation stops at its first failing block, so its other blocks are
/// read from the ordinary population.
fn evaluate(layout: Layout, steps: usize) -> Blocks {
    let plan = indefinite_start::plan(layout);
    let policy = capped(steps);
    let group_settings = GroupOccasionPopulationSettings {
        tolerance: policy.eta_tolerance,
        max_iterations: policy.eta_max_iterations,
        generic_ode_solver: policy.generic_ode_solver,
        capture_failures: false,
    };
    let summed = |mode: &[f64]| mode.iter().sum::<f64>();
    let grouped = |population: &mantra_data::SegmentedPopulation| -> Result<Blocks, String> {
        match layout {
            Layout::Group => {
                evaluate_population_group_aware(&plan, population, &group_settings, None, None)
                    .map(|evaluation| {
                        evaluation
                            .groups
                            .into_iter()
                            .map(|g| (g.group_label, Ok(summed(&g.mode))))
                            .collect()
                    })
                    .map_err(|error| error.to_string())
            }
            Layout::GroupOccasion => evaluate_population_group_occasion_aware(
                &plan,
                population,
                &group_settings,
                None,
                None,
            )
            .map(|evaluation| {
                evaluation
                    .groups
                    .into_iter()
                    .map(|g| (g.group_label, Ok(summed(&g.mode))))
                    .collect()
            })
            .map_err(|error| error.to_string()),
            _ => unreachable!(),
        }
    };
    match layout {
        Layout::Occasion => evaluate_population_occasion_aware(
            &plan,
            &indefinite_start::population(layout),
            &occasion_settings(OccasionPopulationTreatment::JointLaplace, steps),
        )
        .unwrap()
        .subjects
        .into_iter()
        .map(|outcome| match outcome {
            OccasionSubjectOutcome::Evaluated(s) => (s.subject.0.clone(), Ok(summed(&s.mode))),
            OccasionSubjectOutcome::Failed(failure) => (failure.subject.0, Err(failure.message)),
        })
        .collect(),
        Layout::Group | Layout::GroupOccasion => {
            match grouped(&indefinite_start::population(layout)) {
                Ok(blocks) => blocks,
                Err(message) => {
                    let mut blocks = grouped(&indefinite_start::ordinary_population(layout))
                        .expect("the ordinary blocks evaluate");
                    blocks.push((layout.outlying_block().to_string(), Err(message)));
                    blocks
                }
            }
        }
        Layout::GroupChain => {
            let population = indefinite_start::population(layout);
            let membership = resolve_group_membership(&plan, &population).unwrap();
            group_chain_units(&plan, &membership)
                .iter()
                .map(|unit| {
                    let members: Vec<&SubjectEvents> = unit
                        .subject_ids
                        .iter()
                        .map(|id| {
                            population
                                .subjects
                                .iter()
                                .find(|subject| &subject.subject == id)
                                .unwrap()
                        })
                        .collect();
                    let result = group_chain_joint_mode_search(
                        &plan,
                        unit,
                        &membership.subject_group_path,
                        &members,
                        policy.eta_tolerance,
                        policy.eta_max_iterations,
                        policy.generic_ode_solver,
                        None,
                    );
                    (
                        unit.root_label.clone(),
                        result
                            .map(|result| summed(&result.mode))
                            .map_err(|error| error.to_string()),
                    )
                })
                .collect()
        }
    }
}

/// The fixture's closed form, against numbers worked out apart from it.
#[test]
fn the_constructed_block_is_indefinite_only_between_its_start_and_its_mode() {
    assert!((eigenvalue(0.0) - 0.502_996_689_52).abs() < 1e-10);
    assert!((first_step() - 0.993_546_672_34).abs() < 1e-10);
    assert!((eigenvalue(first_step()) + 0.317_127_642_86).abs() < 1e-10);
    assert!(eigenvalue(5.292_297_107_7) > 77.0);
}

/// Stopped after one step, the outlying block's Hessian has no factor: the block is refused by
/// name, with where its search stopped, and no other block is.
#[test]
fn every_layout_refuses_a_laplace_term_where_the_hessian_has_no_factor() {
    for layout in LAYOUTS {
        let blocks = evaluate(layout, 1);
        assert_eq!(blocks.len(), layout.blocks(), "{layout:?}");
        for (label, outcome) in blocks {
            if label == layout.outlying_block() {
                let message = outcome.expect_err("a Laplace term from a shifted factor");
                assert!(
                    message.contains(
                        "not positive definite where its mode search ended (IterationLimit \
                         after 1 iterations), so the block has no Laplace term"
                    ),
                    "{layout:?}: {message}"
                );
                // A population evaluation that stops on a block says which one.
                if matches!(layout, Layout::Group | Layout::GroupOccasion) {
                    assert!(message.contains("group `ODD`: "), "{layout:?}: {message}");
                }
            } else {
                assert!(outcome.is_ok(), "{layout:?} {label}: {outcome:?}");
            }
        }
    }
}

/// The refused block stays in the population evaluation's denominator: no objective, one
/// failed subject, and the others evaluated.
#[test]
fn a_refused_block_stays_in_the_denominator() {
    let evaluation = evaluate_population_occasion_aware(
        &indefinite_start::plan(Layout::Occasion),
        &indefinite_start::population(Layout::Occasion),
        &occasion_settings(OccasionPopulationTreatment::JointLaplace, 1),
    )
    .unwrap();
    assert_eq!(evaluation.objective, None);
    assert_eq!(
        (
            evaluation.total_subjects,
            evaluation.evaluated_subjects,
            evaluation.failed_subjects
        ),
        (5, 4, 1)
    );
}

/// Let run, the same search reaches the block's mode, where the Hessian has its factor.
#[test]
fn a_search_that_reaches_its_mode_has_its_laplace_term() {
    for layout in LAYOUTS {
        for (label, outcome) in evaluate(layout, 400) {
            let summed = outcome.unwrap_or_else(|error| panic!("{layout:?} {label}: {error}"));
            if label == layout.outlying_block() {
                assert!(eigenvalue(summed) > 1.0, "{layout:?}: {summed}");
            }
        }
    }
}

/// The log-determinant a closure differences off the mode is of the matrix at the point it is
/// given, or it is an error. At the prior mean the outlying subject's whitened Hessian has the
/// eigenvalues `{1, 0.503}`; at the first Newton step it has `{1, -0.317}` and no
/// log-determinant.
#[test]
fn the_off_mode_log_determinant_is_the_matrixs_own_or_none() {
    let plan = indefinite_start::plan(Layout::Occasion);
    let population = indefinite_start::population(Layout::Occasion);
    let odd = population
        .subjects
        .iter()
        .find(|subject| subject.subject.0 == "odd")
        .unwrap();
    let (schedule, period) = build_subject_schedules_with_period(&plan, odd).unwrap();
    // Each of the two effects carries half the summed effect, as its variance is half.
    let at = |summed: f64| {
        occasion_aware_whitened_hessian_logdet(
            &plan,
            odd,
            &schedule,
            period.as_ref(),
            &[0.5 * summed, 0.5 * summed],
            Default::default(),
        )
    };
    assert!((at(0.0).unwrap() - math::ln(eigenvalue(0.0))).abs() < 1e-9);
    let error = at(first_step()).unwrap_err().to_string();
    assert!(
        error.contains("not positive definite") && error.contains("no log-determinant there"),
        "{error}"
    );
}

/// The composed treatment's block attempt on the outlying subject fails for the same reason and
/// says where its search stopped; so does the joint carrier it falls back to, and the subject
/// is a failed outcome. The others fall back for an unconverged block search and evaluate.
#[test]
fn the_composed_treatment_refuses_the_same_block() {
    let evaluation = evaluate_population_occasion_aware(
        &indefinite_start::plan(Layout::Occasion),
        &indefinite_start::population(Layout::Occasion),
        &occasion_settings(
            OccasionPopulationTreatment::Composed(ComposedLatentTreatmentPolicy::production()),
            1,
        ),
    )
    .unwrap();
    assert_eq!(evaluation.failed_subjects, 1);
    for outcome in &evaluation.subjects {
        match outcome {
            OccasionSubjectOutcome::Failed(failure) => {
                assert_eq!(failure.subject.0, "odd");
                assert!(
                    failure.message.contains("so the block has no Laplace term"),
                    "{}",
                    failure.message
                );
            }
            OccasionSubjectOutcome::Evaluated(subject) => {
                let composed = subject.composed.as_ref().unwrap();
                assert!(
                    matches!(
                        composed.fallback,
                        Some(FallbackReason::BlockNotConverged { .. })
                    ),
                    "{}: {:?}",
                    subject.subject.0,
                    composed.fallback
                );
            }
        }
    }
}
