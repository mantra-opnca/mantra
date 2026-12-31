//! Issue #512: a plan with occasion or group effects has every section a subject-level plan has. The
//! residuals are held to the dense law of a whole unit's records, `V = J Psi J' + Sigma`, with `J` by
//! central differences of the predictions and `Psi` written out from the declared covariances.

use mantra_data::{
    compile_event_document, load_event_document, SegmentedPopulation, SubjectEvents,
};
use mantra_engine::diagnostics::{
    compute_population_diagnostics_for_group_block, compute_population_diagnostics_for_group_chain,
    compute_population_diagnostics_for_group_occasion_block,
    compute_population_diagnostics_for_occasion_block, DiagnosticsConfig, DiagnosticsSection,
    PopulationDiagnostics,
};
use mantra_engine::group_diagnostics::{GroupDiagnosticsRequest, GroupOccasionDiagnosticsRequest};
use mantra_engine::group_occasion_population::{
    evaluate_population_group_aware, evaluate_population_group_chain_aware,
    evaluate_population_group_occasion_aware, GroupFailure, GroupOccasionPopulationSettings,
};
use mantra_engine::occasion_execution::simulate_subject_occasion_aware_with_period_and_group;
use mantra_engine::occasion_population::{
    evaluate_population_occasion_aware, OccasionPopulationSettings, OccasionPopulationTreatment,
    OccasionSubjectFailure, OccasionSubjectOutcome,
};
use mantra_engine::occasions::build_subject_schedules_with_period;
use mantra_engine::{simulate_subject_with_group, Prediction, PredictionRecordState};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

const OCCASION: &str =
    include_str!("../../../fixtures/one_compartment_oral_iov_formulation.model.json");
const OCCASION_EVENTS: &str =
    include_str!("../../../fixtures/one_compartment_oral_iov.events.json");
const GROUP: &str =
    include_str!("../../../fixtures/one_compartment_iv_bolus_group_only.model.json");
const GROUP_OCCASION: &str =
    include_str!("../../../fixtures/one_compartment_iv_bolus_group_iov.model.json");
const GROUP_EVENTS: &str =
    include_str!("../../../fixtures/one_compartment_iv_bolus_group_iov.events.json");
const TIERS: &str =
    include_str!("../../../validation/r_cli_parity/fixtures/group_chain.model.json");
const TIERS_EVENTS: &str =
    include_str!("../../../validation/r_cli_parity/fixtures/group_chain.events.json");

fn read(model: &str, events: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(model.as_bytes())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document = load_event_document(events.as_bytes()).unwrap().document;
    let population = compile_event_document(&document).unwrap();
    let plan =
        mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
            .unwrap();
    (plan, population)
}

fn settings(capture_failures: bool) -> GroupOccasionPopulationSettings {
    let policy = RuntimePolicy::default();
    GroupOccasionPopulationSettings {
        tolerance: policy.eta_tolerance,
        max_iterations: policy.eta_max_iterations,
        generic_ode_solver: policy.generic_ode_solver,
        capture_failures,
    }
}

fn config(npde_replicates: usize) -> DiagnosticsConfig {
    DiagnosticsConfig {
        npde_replicates,
        ..DiagnosticsConfig::default()
    }
}

/// A unit's predictions at a vector of its effects.
type Predict<'a> = Box<dyn Fn(&[f64]) -> Vec<Prediction> + 'a>;

/// One unit: its mode, the covariance of its effects, and its members' predictions there.
struct Unit<'a> {
    mode: Vec<f64>,
    prior: Vec<Vec<f64>>,
    predict: Predict<'a>,
}

/// Puts `block` on the diagonal of a square matrix of `width`, once at each of `offsets`.
fn place(matrix: &mut [Vec<f64>], block: &[Vec<f64>], offsets: impl IntoIterator<Item = usize>) {
    for offset in offsets {
        for (i, row) in block.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                matrix[offset + i][offset + j] = *value;
            }
        }
    }
}

fn whiten(covariance: &[Vec<f64>], rhs: &[f64]) -> Vec<f64> {
    let n = rhs.len();
    let mut lower = vec![vec![0.0; n]; n];
    let mut x = vec![0.0; n];
    for i in 0..n {
        for j in 0..=i {
            let sum: f64 = (0..j).map(|k| lower[i][k] * lower[j][k]).sum();
            lower[i][j] = if i == j {
                (covariance[i][i] - sum).sqrt()
            } else {
                (covariance[i][j] - sum) / lower[j][j]
            };
        }
        let sum: f64 = (0..i).map(|k| lower[i][k] * x[k]).sum();
        x[i] = (rhs[i] - sum) / lower[i][i];
    }
    x
}

/// Every scored record's CWRES and IPRED against the dense law of its unit.
fn hold(report: &PopulationDiagnostics, plan: &ExecutableModelPlan, units: &[Unit<'_>]) {
    let mut checked = 0;
    for unit in units {
        let scored = |mode: &[f64]| -> Vec<Prediction> {
            (unit.predict)(mode)
                .into_iter()
                .filter(|row| row.record_state == PredictionRecordState::Observed)
                .collect()
        };
        let at_mode = scored(&unit.mode);
        let step = 1e-5;
        let columns: Vec<Vec<f64>> = (0..unit.mode.len())
            .map(|k| {
                let moved = |by: f64| {
                    let mut mode = unit.mode.clone();
                    mode[k] += by;
                    scored(&mode)
                };
                moved(step)
                    .iter()
                    .zip(moved(-step))
                    .map(|(up, down)| (up.prediction - down.prediction) / (2.0 * step))
                    .collect()
            })
            .collect();
        let n = at_mode.len();
        let mut covariance = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                for (a, left) in columns.iter().enumerate() {
                    for (b, right) in columns.iter().enumerate() {
                        covariance[i][j] += left[i] * unit.prior[a][b] * right[j];
                    }
                }
            }
            covariance[i][i] += plan
                .endpoint_residual(at_mode[i].endpoint)
                .variance(at_mode[i].prediction, None);
        }
        let residual: Vec<f64> = at_mode
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let back: f64 = columns.iter().zip(&unit.mode).map(|(c, x)| c[i] * x).sum();
                row.observation.unwrap() - row.prediction + back
            })
            .collect();
        for (row, expected) in at_mode.iter().zip(whiten(&covariance, &residual)) {
            let found = report
                .residuals
                .iter()
                .find(|r| r.subject == row.subject && r.source_row == row.source_row)
                .unwrap();
            let cwres = found.cwres.unwrap();
            assert!(
                (cwres - expected).abs() < 1e-5,
                "{found:?} against {expected}"
            );
            assert!((found.ipred.unwrap() - row.prediction).abs() < 1e-9 * row.prediction.abs());
            checked += 1;
        }
    }
    let reported = report
        .residuals
        .iter()
        .filter(|r| r.cwres.is_some())
        .count();
    assert_eq!(checked, reported);
    assert!(checked > 5);
}

/// The sections beside the residuals.
fn is_whole(report: &PopulationDiagnostics, plan: &ExecutableModelPlan) {
    assert!(report.eta_level_diagnostics_computed);
    assert_eq!(report.eta_shrinkage.len(), plan.eta_dimension());
    assert!(report.epsilon_shrinkage.observation_count > 0);
    assert!(report
        .subjects
        .iter()
        .all(|s| s.information_distance.unwrap().is_finite()));
    let occasions = plan.occasion_block.is_some();
    assert_eq!(
        report
            .unavailable_sections
            .iter()
            .any(|entry| entry.section == DiagnosticsSection::IndividualParameters),
        occasions
    );
    assert!(report
        .subjects
        .iter()
        .all(|s| s.individual_parameters.is_empty() == occasions));
}

fn stacked(rows: impl IntoIterator<Item = Vec<Prediction>>) -> Vec<Prediction> {
    rows.into_iter().flatten().collect()
}

#[test]
fn nested_group_tiers_have_every_section_and_a_shrinkage_per_tier() {
    let (plan, population) = read(TIERS, TIERS_EVENTS);
    let evaluate = |capture| {
        evaluate_population_group_chain_aware(&plan, &population, &settings(capture)).unwrap()
    };
    let policy = RuntimePolicy::default();
    let request = GroupDiagnosticsRequest {
        candidates: serde_json::from_value(serde_json::json!([
            "posterior_variance",
            "pooled",
            "geometry_first"
        ]))
        .unwrap(),
        include_group_detail: true,
        ..GroupDiagnosticsRequest::default()
    };
    let mut evaluation = evaluate(false);
    let report = |evaluation: &_, replicates| {
        compute_population_diagnostics_for_group_chain(
            &plan,
            "hash",
            evaluation,
            &request,
            &policy,
            &config(replicates),
        )
        .unwrap()
    };
    let whole = report(&evaluation, 20);
    is_whole(&whole, &plan);
    assert!(whole.residuals.iter().any(|row| row.npde.is_some()));

    let (solver, model) = (policy.generic_ode_solver, &plan);
    let paths = &evaluation.membership.subject_group_path;
    let units: Vec<Unit<'_>> = evaluation
        .units
        .iter()
        .map(|unit| {
            let hub = unit.unit.hub_dimension;
            let width = unit.mode.len();
            let mut prior = vec![vec![0.0; width]; width];
            for ((tier, _), offset) in &unit.unit.offsets {
                place(&mut prior, &plan.group_chain[*tier].sigma_group, [*offset]);
            }
            place(
                &mut prior,
                &plan.omega,
                (0..unit.members.len()).map(|m| hub + m),
            );
            Unit {
                mode: unit.mode.clone(),
                prior,
                predict: Box::new(move |mode| {
                    stacked(unit.members.iter().enumerate().map(|(m, subject)| {
                        let group: Vec<f64> = paths[&subject.subject]
                            .iter()
                            .enumerate()
                            .map(|(tier, label)| mode[unit.unit.offsets[&(tier, label.clone())]])
                            .collect();
                        simulate_subject_with_group(
                            model,
                            subject,
                            &[mode[hub + m]],
                            &group,
                            solver,
                        )
                        .unwrap()
                    }))
                }),
            }
        })
        .collect();
    hold(&whole, &plan, &units);
    drop(units);

    // One report per tier, of each of its groups once.
    assert!(whole.kappa_group_shrinkage.is_none());
    let tiers: Vec<(&str, usize)> = whole
        .group_tier_shrinkage
        .iter()
        .map(|tier| (tier.covariate.0.as_str(), tier.shrinkage.groups.len()))
        .collect();
    let labels = &evaluation.membership.tier_labels;
    assert_eq!(
        tiers,
        [("SITE", labels[0].len()), ("STUDY", labels[1].len())]
    );
    for tier in &whole.group_tier_shrinkage {
        let members: usize = tier
            .shrinkage
            .groups
            .iter()
            .map(|g| g.member_subjects.len())
            .sum();
        assert_eq!(members, population.subjects.len());
        assert_eq!(tier.shrinkage.kappa_group_shrinkage.len(), 3);
    }

    let at = |threads| {
        mantra_exec::scope(Some(threads), || {
            serde_json::to_string(&report(&evaluate(true), 20)).unwrap()
        })
        .unwrap()
    };
    let one = at(1);
    assert!(one == at(2) && one == at(8));

    // A unit that has no mode loses its members, by name.
    let lost = evaluation.units.pop().unwrap();
    evaluation.failures.push(GroupFailure {
        group_label: lost.unit.root_label.clone(),
        members: lost.unit.subject_ids.clone(),
        message: "stopped".into(),
    });
    let partial = report(&evaluation, 0);
    let failures = partial.evaluation_failures.as_ref().unwrap();
    assert_eq!(failures.total_subjects, population.subjects.len());
    assert_eq!(failures.failed_subjects, lost.members.len());
    assert_eq!(
        failures.subjects[0].group.as_deref(),
        Some(lost.unit.root_label.as_str())
    );

    // Nested tiers beside occasions have no joint mode search, and one tier needs none.
    let (both, events) = read(GROUP_OCCASION, GROUP_EVENTS);
    let refused = evaluate_population_group_chain_aware(&both, &events, &settings(false));
    let refused = refused.err().unwrap().to_string();
    assert!(refused.contains("occasion effect"), "{refused}");
}

#[test]
fn a_groups_records_are_whitened_together() {
    let (plan, population) = read(GROUP, GROUP_EVENTS);
    let evaluation =
        evaluate_population_group_aware(&plan, &population, &settings(false), None, None).unwrap();
    let policy = RuntimePolicy::default();
    let report = compute_population_diagnostics_for_group_block(
        &plan,
        "hash",
        &evaluation,
        &GroupDiagnosticsRequest::default(),
        &policy,
        &config(20),
    )
    .unwrap();
    is_whole(&report, &plan);
    assert!(report.group_tier_shrinkage.is_empty());
    assert!(report.residuals.iter().any(|row| row.npde.is_some()));
    let solver = policy.generic_ode_solver;
    let units: Vec<Unit<'_>> = evaluation
        .groups
        .iter()
        .map(|group| {
            let width = group.mode.len();
            let mut prior = vec![vec![0.0; width]; width];
            place(&mut prior, &plan.group_chain[0].sigma_group, [0]);
            place(&mut prior, &plan.omega, 1..width);
            Unit {
                mode: group.mode.clone(),
                prior,
                predict: Box::new(|mode| {
                    stacked(group.members.iter().enumerate().map(|(m, subject)| {
                        simulate_subject_with_group(
                            &plan,
                            subject,
                            &mode[1 + m..2 + m],
                            &mode[..1],
                            solver,
                        )
                        .unwrap()
                    }))
                }),
            }
        })
        .collect();
    hold(&report, &plan, &units);
}

/// `[eta; one kappa per occasion]`: what one subject's own effects are.
fn own_prior(plan: &ExecutableModelPlan, width: usize) -> Vec<Vec<f64>> {
    let q = plan.eta_dimension();
    let pi = &plan.occasion_block.as_ref().unwrap().pi;
    let mut prior = vec![vec![0.0; width]; width];
    place(&mut prior, &plan.omega, [0]);
    place(&mut prior, pi, (q..width).step_by(pi.len()));
    prior
}

fn under_occasions(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    own: &[f64],
    group: &[f64],
) -> Vec<Prediction> {
    let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject).unwrap();
    let plan = bound.as_ref().unwrap_or(plan);
    let (occasions, periods) = build_subject_schedules_with_period(plan, subject).unwrap();
    simulate_subject_occasion_aware_with_period_and_group(
        plan,
        subject,
        &occasions,
        periods.as_ref(),
        own,
        group,
        RuntimePolicy::default().generic_ode_solver,
    )
    .unwrap()
}

#[test]
fn occasion_effects_are_in_the_law_of_the_subjects_records() {
    let (plan, population) = read(OCCASION, OCCASION_EVENTS);
    let policy = RuntimePolicy::default();
    let settings = OccasionPopulationSettings {
        treatment: OccasionPopulationTreatment::JointLaplace,
        tolerance: policy.eta_tolerance,
        max_iterations: policy.eta_max_iterations,
        generic_ode_solver: policy.generic_ode_solver,
        population_carry_over_budget: None,
    };
    let mut evaluation = evaluate_population_occasion_aware(&plan, &population, &settings).unwrap();
    let report = |evaluation: &_, replicates| {
        compute_population_diagnostics_for_occasion_block(
            &plan,
            &population,
            "hash",
            evaluation,
            &Default::default(),
            &policy,
            &config(replicates),
        )
        .unwrap()
    };
    let whole = report(&evaluation, 20);
    is_whole(&whole, &plan);
    assert!(whole.kappa_shrinkage.is_some());
    assert!(whole.residuals.iter().any(|row| row.npde.is_some()));
    let units: Vec<Unit<'_>> = population
        .subjects
        .iter()
        .zip(&evaluation.subjects)
        .map(|(subject, outcome)| {
            let OccasionSubjectOutcome::Evaluated(at) = outcome else {
                panic!("{outcome:?}")
            };
            assert_eq!(at.subject, subject.subject);
            Unit {
                mode: at.mode.clone(),
                prior: own_prior(&plan, at.mode.len()),
                predict: Box::new(|mode| under_occasions(&plan, subject, mode, &[])),
            }
        })
        .collect();
    hold(&whole, &plan, &units);
    drop(units);

    let lost = population.subjects[0].subject.clone();
    evaluation.subjects[0] = OccasionSubjectOutcome::Failed(OccasionSubjectFailure {
        subject: lost.clone(),
        message: "stopped".into(),
    });
    let partial = report(&evaluation, 0);
    let failures = partial.evaluation_failures.as_ref().unwrap();
    assert_eq!(failures.total_subjects, population.subjects.len());
    assert_eq!(failures.subjects[0].subject, lost);
    assert_eq!(partial.subjects.len(), population.subjects.len() - 1);
}

#[test]
fn a_groups_members_carry_their_own_occasions() {
    let (plan, population) = read(GROUP_OCCASION, GROUP_EVENTS);
    let evaluation =
        evaluate_population_group_occasion_aware(&plan, &population, &settings(false), None, None)
            .unwrap();
    let report = compute_population_diagnostics_for_group_occasion_block(
        &plan,
        "hash",
        &evaluation,
        &GroupOccasionDiagnosticsRequest::default(),
        &RuntimePolicy::default(),
        &config(20),
    )
    .unwrap();
    is_whole(&report, &plan);
    assert!(report.kappa_shrinkage.is_some() && report.kappa_group_shrinkage.is_some());
    assert!(report.residuals.iter().any(|row| row.npde.is_some()));
    let units: Vec<Unit<'_>> = evaluation
        .groups
        .iter()
        .map(|group| {
            let widths: Vec<usize> = group
                .schedules
                .iter()
                .map(|(occasions, _)| 1 + occasions.group_count())
                .collect();
            let starts: Vec<usize> = widths
                .iter()
                .scan(1, |start, width| {
                    let at = *start;
                    *start += width;
                    Some(at)
                })
                .collect();
            let width = group.mode.len();
            let mut prior = vec![vec![0.0; width]; width];
            place(&mut prior, &plan.group_chain[0].sigma_group, [0]);
            for (start, own) in starts.iter().zip(&widths) {
                place(&mut prior, &own_prior(&plan, *own), [*start]);
            }
            Unit {
                mode: group.mode.clone(),
                prior,
                predict: Box::new({
                    let plan = &plan;
                    move |mode| {
                        stacked(group.members.iter().zip(&starts).zip(&widths).map(
                            |((subject, start), width)| {
                                under_occasions(
                                    plan,
                                    subject,
                                    &mode[*start..start + width],
                                    &mode[..1],
                                )
                            },
                        ))
                    }
                }),
            }
        })
        .collect();
    hold(&report, &plan, &units);
}
