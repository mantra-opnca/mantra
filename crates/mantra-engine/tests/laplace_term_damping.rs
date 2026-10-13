//! Issue #276: an evaluation whose Laplace term was read from a damped factor says so, with the
//! damping, for every layout of latent block.
//!
//! The population is `crates/support/indefinite_start.rs`'s: one block whose mode search, capped
//! at one step, stops where its whitened Hessian has the eigenvalue -0.317 in closed form, and
//! is positive definite at the mode. Each layout's evaluation must report the damping its
//! factorization then needs (the Gershgorin shift of that matrix, also closed form) and report
//! none once the search is let run.

#[path = "../../support/indefinite_start.rs"]
mod indefinite_start;

use indefinite_start::{capped, eigenvalue, first_step, gershgorin_shift, Layout, LAYOUTS};
use mantra_data::SubjectEvents;
use mantra_engine::composed_latent_treatment::ComposedLatentTreatmentPolicy;
use mantra_engine::group_chain_execution::group_chain_joint_mode_search;
use mantra_engine::group_membership::{group_chain_units, resolve_group_membership};
use mantra_engine::group_occasion_population::{
    evaluate_population_group_aware, evaluate_population_group_occasion_aware,
    GroupOccasionPopulationSettings,
};
use mantra_engine::occasion_population::{
    evaluate_population_occasion_aware, OccasionPopulationSettings, OccasionPopulationTreatment,
    OccasionSubjectOutcome,
};
use mantra_model::DAMPING_FLOOR_MARGIN;

/// What one layout's evaluation reports for the outlying block and for the others.
struct Reported {
    /// The outlying block's mode, damping and convergence.
    mode: Vec<f64>,
    damping: f64,
    converged: bool,
    /// The largest damping any other block reported.
    others: f64,
}

fn evaluate(layout: Layout, steps: usize) -> Reported {
    let plan = indefinite_start::plan(layout);
    let population = indefinite_start::population(layout);
    let policy = capped(steps);
    let block = layout.outlying_block();
    let group_settings = GroupOccasionPopulationSettings {
        tolerance: policy.eta_tolerance,
        max_iterations: policy.eta_max_iterations,
        generic_ode_solver: policy.generic_ode_solver,
    };
    // (label, mode, damping, converged) per block.
    let blocks: Vec<(String, Vec<f64>, f64, bool)> = match layout {
        Layout::Occasion => evaluate_population_occasion_aware(
            &plan,
            &population,
            &OccasionPopulationSettings {
                treatment: OccasionPopulationTreatment::JointLaplace,
                tolerance: policy.eta_tolerance,
                max_iterations: policy.eta_max_iterations,
                generic_ode_solver: policy.generic_ode_solver,
                population_carry_over_budget: None,
            },
        )
        .unwrap()
        .subjects
        .into_iter()
        .map(|outcome| match outcome {
            OccasionSubjectOutcome::Evaluated(s) => {
                (s.subject.0.clone(), s.mode, s.hessian_damping, s.converged)
            }
            OccasionSubjectOutcome::Failed(failure) => panic!("{failure:?}"),
        })
        .collect(),
        Layout::Group => {
            evaluate_population_group_aware(&plan, &population, &group_settings, None, None)
                .unwrap()
                .groups
                .into_iter()
                .map(|g| (g.group_label, g.mode, g.hessian_damping, g.converged))
                .collect()
        }
        Layout::GroupOccasion => evaluate_population_group_occasion_aware(
            &plan,
            &population,
            &group_settings,
            None,
            None,
        )
        .unwrap()
        .groups
        .into_iter()
        .map(|g| (g.group_label, g.mode, g.hessian_damping, g.converged))
        .collect(),
        Layout::GroupChain => {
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
                    )
                    .unwrap();
                    (
                        unit.root_label.clone(),
                        result.mode,
                        result.hessian_damping,
                        result.converged,
                    )
                })
                .collect()
        }
    };
    assert_eq!(blocks.len(), layout.blocks(), "{layout:?}");
    let mut reported = None;
    let mut others = 0.0_f64;
    for (label, mode, damping, converged) in blocks {
        if label == block {
            reported = Some((mode, damping, converged));
        } else {
            others = others.max(damping);
        }
    }
    let (mode, damping, converged) = reported.unwrap_or_else(|| panic!("{layout:?}: no {block}"));
    Reported {
        mode,
        damping,
        converged,
        others,
    }
}

/// The closed form holds: the capped search stops at the first Newton step, where the Hessian is
/// not positive definite, having started where it is.
#[test]
fn the_constructed_block_is_indefinite_only_between_its_start_and_its_mode() {
    // The fixture's closed form, against numbers worked out apart from it.
    assert!((eigenvalue(0.0) - 0.502_996_689_52).abs() < 1e-10);
    assert!((first_step() - 0.993_546_672_34).abs() < 1e-10);
    assert!((eigenvalue(first_step()) + 0.317_127_642_86).abs() < 1e-10);
    assert!(eigenvalue(5.292_297_107_7) > 77.0);
    for layout in LAYOUTS {
        let one_step = evaluate(layout, 1);
        // Each effect moved in proportion to its variance, the summed effect to the closed form.
        let summed: f64 = one_step.mode.iter().sum();
        assert!(
            (summed - first_step()).abs() < 1e-9,
            "{layout:?}: {summed} vs {}",
            first_step()
        );
        assert!(!one_step.converged, "{layout:?}");
    }
}

/// A Laplace term read at a point where the Hessian has no factor reports the shift it was read
/// under: the first rung of the damping schedule for the closed-form matrix.
#[test]
fn every_layout_reports_the_damping_its_laplace_term_needed() {
    for layout in LAYOUTS {
        let one_step = evaluate(layout, 1);
        let expected = gershgorin_shift(layout, first_step()) + DAMPING_FLOOR_MARGIN;
        assert!(
            expected > -eigenvalue(first_step()),
            "{layout:?}: the shift lifts the negative eigenvalue"
        );
        assert!(
            (one_step.damping - expected).abs() < 1e-9,
            "{layout:?}: reported {} against {expected}",
            one_step.damping
        );
        assert_eq!(one_step.others, 0.0, "{layout:?}: an ordinary block");
    }
}

/// Let run, the same search reaches a mode, where the Hessian has a factor and nothing is
/// reported.
#[test]
fn a_search_that_reaches_its_mode_reports_no_damping() {
    for layout in LAYOUTS {
        let converged = evaluate(layout, 400);
        assert!(converged.converged, "{layout:?}");
        assert_eq!(converged.damping, 0.0, "{layout:?}");
        assert_eq!(converged.others, 0.0, "{layout:?}");
        let summed: f64 = converged.mode.iter().sum();
        assert!(eigenvalue(summed) > 1.0, "{layout:?}: {summed}");
    }
}

/// The log-determinant a closure differences off the mode is factored in the basis where the
/// prior is the identity, and reports its own shift there. At the prior mean the outlying
/// subject's whitened Hessian has the eigenvalues `{1, 0.503}` and a factor; at the first Newton
/// step it has `{1, -0.317}`, and the value returned is the log-determinant of that matrix
/// shifted by the amount reported.
#[test]
fn the_off_mode_log_determinant_reports_its_own_shift() {
    use mantra_engine::occasion_execution::occasion_aware_whitened_hessian_logdet;
    use mantra_engine::occasions::build_subject_schedules_with_period;
    let plan = indefinite_start::plan(Layout::Occasion);
    let population = indefinite_start::population(Layout::Occasion);
    let odd = population
        .subjects
        .iter()
        .find(|subject| subject.subject.0 == "odd")
        .unwrap();
    let (schedule, period) = build_subject_schedules_with_period(&plan, odd).unwrap();
    let at = |summed: f64| {
        // Each of the two effects carries half the summed effect, as its variance is half.
        occasion_aware_whitened_hessian_logdet(
            &plan,
            odd,
            &schedule,
            period.as_ref(),
            &[0.5 * summed, 0.5 * summed],
            Default::default(),
        )
        .unwrap()
    };
    let start = at(0.0);
    assert_eq!(start.damping, 0.0);
    assert!((start.log_determinant - eigenvalue(0.0).ln()).abs() < 1e-9);

    let stopped = at(first_step());
    let expected = gershgorin_shift(Layout::Occasion, first_step()) + DAMPING_FLOOR_MARGIN;
    assert!(
        (stopped.damping - expected).abs() < 1e-9,
        "{} against {expected}",
        stopped.damping
    );
    let shifted = ((1.0 + stopped.damping) * (eigenvalue(first_step()) + stopped.damping)).ln();
    assert!(
        (stopped.log_determinant - shifted).abs() < 1e-6 * shifted.abs(),
        "{} against {shifted}",
        stopped.log_determinant
    );
}

/// The damping is written where there is one and nowhere else, so an evaluation that had
/// nothing to regularise serializes as it did before the field existed.
#[test]
fn the_damping_is_serialized_only_where_it_was_applied() {
    let plan = indefinite_start::plan(Layout::Occasion);
    let population = indefinite_start::population(Layout::Occasion);
    let settings = |steps: usize| OccasionPopulationSettings {
        treatment: OccasionPopulationTreatment::JointLaplace,
        tolerance: 1e-9,
        max_iterations: steps,
        generic_ode_solver: Default::default(),
        population_carry_over_budget: None,
    };
    // The subjects that carry the key.
    let keyed = |steps: usize| -> Vec<String> {
        let evaluation =
            evaluate_population_occasion_aware(&plan, &population, &settings(steps)).unwrap();
        let subjects = serde_json::to_value(&evaluation).unwrap()["subjects"].clone();
        assert_eq!(subjects.as_array().unwrap().len(), 5);
        subjects
            .as_array()
            .unwrap()
            .iter()
            .filter(|subject| subject.get("hessian_damping").is_some())
            .map(|subject| subject["subject"].as_str().unwrap().to_string())
            .collect()
    };
    assert_eq!(keyed(1), ["odd"]);
    assert!(keyed(400).is_empty());
    // And it reads back.
    let evaluation = evaluate_population_occasion_aware(&plan, &population, &settings(1)).unwrap();
    let text = serde_json::to_string(&evaluation).unwrap();
    assert_eq!(
        serde_json::from_str::<mantra_engine::occasion_population::OccasionPopulationEvaluation>(
            &text
        )
        .unwrap(),
        evaluation
    );
}

/// The composed treatment reports the damping of the carrier it reports, and of the block
/// attempt it made on the way, each as that carrier's own evaluation gives it.
#[test]
fn the_composed_treatment_carries_its_carriers_damping() {
    let plan = indefinite_start::plan(Layout::Occasion);
    let population = indefinite_start::population(Layout::Occasion);
    let evaluation = evaluate_population_occasion_aware(
        &plan,
        &population,
        &OccasionPopulationSettings {
            treatment: OccasionPopulationTreatment::Composed(
                ComposedLatentTreatmentPolicy::production(),
            ),
            tolerance: 1e-9,
            max_iterations: 1,
            generic_ode_solver: Default::default(),
            population_carry_over_budget: None,
        },
    )
    .unwrap();
    for outcome in &evaluation.subjects {
        let OccasionSubjectOutcome::Evaluated(subject) = outcome else {
            panic!("{outcome:?}");
        };
        let composed = subject.composed.as_ref().unwrap();
        assert_eq!(subject.hessian_damping, composed.hessian_damping);
        // One step is not enough for the block search either, so the reported carrier is the
        // joint one; both stopped at the same first step, the arrow factor of the one and the
        // dense factor of the other shifted by the same closed-form amount.
        let attempt = composed.block_attempt.as_ref().unwrap();
        assert!(!attempt.converged);
        let expected = if subject.subject.0 == "odd" {
            gershgorin_shift(Layout::Occasion, first_step()) + DAMPING_FLOOR_MARGIN
        } else {
            0.0
        };
        for (what, damping) in [
            ("carrier", composed.hessian_damping),
            ("block attempt", attempt.hessian_damping),
        ] {
            assert!(
                (damping - expected).abs() < 1e-9,
                "{} {what}: {damping} against {expected}",
                subject.subject.0
            );
        }
    }
}
