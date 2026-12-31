//! Issue #225: every fit reports its objective decomposed at its initial point, at every point it
//! accepted and at its final point, and the change between consecutive points reconciles to its
//! endpoint and shared parts. Run for every single-level local optimizer of the catalog on #46's
//! parent/metabolite cohort; an optimizer added to the catalog fails here until it is placed.

use mantra_engine::objective_decomposition::DecompositionStatus;
use mantra_fit::objective_trace::{AcceptanceCause, PointLabel, TraceKind};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

fn fixtures() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../validation/multi_endpoint/fixtures")
}

fn initial() -> ExecutableModelPlan {
    load_model_package(
        &std::fs::read(fixtures().join("parent_metabolite_two_endpoint_initial.model.json"))
            .unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap()
}

fn population() -> mantra_data::SegmentedPopulation {
    let loaded = mantra_data::load_event_document(
        &std::fs::read(fixtures().join("parent_metabolite_two_endpoint.population.events.json"))
            .unwrap(),
    )
    .unwrap();
    mantra_data::compile_event_document(&loaded.document).unwrap()
}

/// The single-level local optimizers whose accepted steps are optimizer iterations of the
/// declared objective, and why each other catalog entry is checked elsewhere.
const LOCAL: [OptimizerKind; 7] = [
    OptimizerKind::NaturalGradient,
    OptimizerKind::Fisher,
    OptimizerKind::Euclidean,
    OptimizerKind::Bfgs,
    OptimizerKind::Lbfgs,
    OptimizerKind::Rbfgs,
    OptimizerKind::Rtr,
];

fn check_path(optimizer: OptimizerKind, result: &FitResult) {
    let d = result
        .objective_decomposition
        .as_deref()
        .unwrap_or_else(|| panic!("{optimizer:?}: no decomposition"));
    assert_eq!(d.status, DecompositionStatus::Available, "{optimizer:?}");
    assert_eq!(d.trace_kind, TraceKind::OptimizerIterations);
    let initial = d.initial.as_ref().unwrap();
    assert_eq!(
        initial.units.len(),
        result.population_evaluation.subjects.len()
    );
    let final_point = d.final_point.as_ref().unwrap();
    assert_eq!(
        final_point.population.total_nll.unwrap().to_bits(),
        result.objective.to_bits(),
        "{optimizer:?}: the final point is the result's objective"
    );

    // Every trace entry that took a step labels exactly one accepted point, and every accepted
    // point is labelled by one.
    let stepped: Vec<usize> = result
        .iterations
        .iter()
        .filter(|entry| entry.step > 0.0 && entry.rejection_reason.is_none())
        .map(|entry| entry.iteration)
        .collect();
    let labelled: Vec<usize> = d
        .accepted
        .iter()
        .filter(|p| p.cause == AcceptanceCause::Step)
        .map(|p| p.iteration.unwrap())
        .collect();
    assert_eq!(labelled, stepped, "{optimizer:?}");
    assert!(
        !d.accepted.is_empty(),
        "{optimizer:?}: the budget takes at least one step"
    );

    // Initial, each accepted point and the final point, consecutively; each change reconciles.
    assert_eq!(d.transitions.len(), d.accepted.len() + 1);
    assert_eq!(d.transitions[0].from, PointLabel::Initial);
    assert_eq!(d.transitions.last().unwrap().to, PointLabel::Final);
    let mut chained = 0.0;
    for transition in &d.transitions {
        assert!(transition.comparable, "{optimizer:?}: {transition:?}");
        assert_eq!(
            transition.within_tolerance,
            Some(true),
            "{optimizer:?}: {transition:?}"
        );
        assert_eq!(transition.endpoints.len(), 2);
        chained += transition.delta_total_nll.unwrap();
    }
    let overall = d.initial_to_final.as_ref().unwrap();
    assert_eq!(overall.within_tolerance, Some(true));
    assert!((overall.delta_total_nll.unwrap() - chained).abs() < 1e-8);
    assert_eq!(
        overall.delta_total_ofv,
        Some(2.0 * overall.delta_total_nll.unwrap())
    );
    // The fit improved the objective.
    assert!(overall.delta_total_nll.unwrap() < 0.0, "{optimizer:?}");
}

#[test]
fn every_local_optimizer_decomposes_its_initial_accepted_and_final_points() {
    OptimizerKind::require_accounted_for(
        &LOCAL,
        &[
            (
                OptimizerKind::JointSimultaneous,
                "its iterations step a merit, not the declared objective",
            ),
            (
                OptimizerKind::Gage,
                "a population search: no accepted steps from a point",
            ),
            (
                OptimizerKind::CmaEs,
                "a population search: no accepted steps from a point",
            ),
            (
                OptimizerKind::Multistart,
                "a population search: no accepted steps from a point",
            ),
            (
                OptimizerKind::Ess,
                "a population search: no accepted steps from a point",
            ),
            (
                OptimizerKind::FullFisherRaoTrustRegion,
                "fits a first-order Gaussian law, which has no endpoint terms",
            ),
            (
                OptimizerKind::IterativeTwoStage,
                "an expectation-maximization stage",
            ),
            (OptimizerKind::Saem, "an expectation-maximization stage"),
            (
                OptimizerKind::ImportanceSampling,
                "an evaluation: it sums draws, not the terms a decomposition regroups",
            ),
            (
                OptimizerKind::ImportanceEm,
                "an expectation-maximization stage scored by an importance estimate, which sums \
                 draws",
            ),
            (
                OptimizerKind::Variational,
                "a variational stage: its result is a bound's point, not a marginal fit (issue #55)",
            ),
            (
                OptimizerKind::Nuts,
                "a posterior sampler: draws, with no point whose objective is decomposed",
            ),
            (
                OptimizerKind::MetropolisGibbs,
                "a posterior sampler: draws, with no point whose objective is decomposed",
            ),
            (
                OptimizerKind::Npag,
                "a support distribution: its objective is a sum over support points, not \
                 Laplace terms",
            ),
            (
                OptimizerKind::GroupLasso,
                "a penalized fit needs declared coefficient groups (issue #368): \
                 `tests/group_lasso_catalog.rs`",
            ),
        ],
    )
    .unwrap();
    let plan = initial();
    let population = population();
    let config = FitConfig {
        max_iterations: 2,
        ..FitConfig::default()
    };
    for optimizer in LOCAL {
        let result = fit_with_optimizer(
            optimizer,
            &plan,
            &population,
            &RuntimePolicy::default(),
            &config,
        )
        .unwrap_or_else(|error| panic!("{optimizer:?}: {error}"));
        check_path(optimizer, &result);
    }
}

#[path = "support/group_chain.rs"]
mod chain;
#[path = "support/structured_cohorts.rs"]
mod cohorts;
#[path = "support/group_hub_recovery.rs"]
mod group_hub;
#[path = "support/group_occasion_recovery_fixture.rs"]
mod group_occasion;

use mantra_fit::any_fit::{fit_any, AnyFitResult, LatentStructureSettings};
use mantra_fit::objective_trace::FitObjectiveDecomposition;

/// The path checks every optimizer iteration fitter's result answers to.
fn check_iterations(
    label: &str,
    d: &FitObjectiveDecomposition,
    objective: f64,
    trace: &[mantra_fit::FitIteration],
) {
    assert_eq!(d.status, DecompositionStatus::Available, "{label}");
    assert_eq!(d.trace_kind, TraceKind::OptimizerIterations, "{label}");
    assert!(!d.initial.as_ref().unwrap().units.is_empty(), "{label}");
    let final_point = d.final_point.as_ref().unwrap();
    assert_eq!(
        final_point.population.total_nll.unwrap().to_bits(),
        objective.to_bits(),
        "{label}: the final point is the result's objective"
    );
    assert!(
        final_point
            .population
            .reconciliation
            .as_ref()
            .unwrap()
            .within_tolerance,
        "{label}"
    );
    let stepped: Vec<usize> = trace
        .iter()
        .filter(|entry| entry.step > 0.0 && entry.rejection_reason.is_none())
        .map(|entry| entry.iteration)
        .collect();
    let labelled: Vec<usize> = d
        .accepted
        .iter()
        .filter(|p| p.cause == AcceptanceCause::Step)
        .map(|p| p.iteration.unwrap())
        .collect();
    assert_eq!(labelled, stepped, "{label}");
    assert!(
        !d.accepted.is_empty(),
        "{label}: the budget takes at least one step"
    );
    for transition in &d.transitions {
        assert!(transition.comparable, "{label}: {transition:?}");
        assert_eq!(
            transition.within_tolerance,
            Some(true),
            "{label}: {transition:?}"
        );
    }
    assert_eq!(
        d.initial_to_final.as_ref().unwrap().within_tolerance,
        Some(true)
    );
}

/// Every optimizer each occasion- and group-level structure lists, under a two-iteration budget:
/// the occasion problem's and the latent-closure problem's commits record every accepted point,
/// and a group-level unit's decomposition names its group prior once per group.
#[test]
fn every_structured_optimizer_decomposes_its_path() {
    use mantra_engine::objective_decomposition::{SharedTermKind, TermLevel};
    for case in cohorts::cases() {
        let structure = mantra_engine::latent_structure(&case.plan, "test").unwrap();
        for optimizer in OptimizerKind::ALL.into_iter().filter(|kind| {
            kind.fits_marginal_objective()
                && !kind.is_population_search()
                // Its request names coefficients these cohorts do not have:
                // `group_lasso_structured.rs` checks its path.
                && *kind != OptimizerKind::GroupLasso
                // Its iterations are of a merit, not of the objective, as on a single-level plan.
                && *kind != OptimizerKind::JointSimultaneous
                && kind.spec().latent_structures.contains(&structure)
        }) {
            let result = fit_any(
                optimizer,
                &case.plan,
                &case.population,
                &cohorts::policy(),
                &FitConfig {
                    max_iterations: 2,
                    ..cohorts::config()
                },
                &LatentStructureSettings::default(),
            )
            .unwrap_or_else(|error| panic!("{} {optimizer:?}: {error}", case.name));
            let label = format!("{} {optimizer:?}", case.name);
            let d = result.objective_decomposition().unwrap();
            check_iterations(&label, d, result.objective(), result.iterations());
            if !matches!(result, AnyFitResult::Occasion(_)) {
                let units = &d.final_point.as_ref().unwrap().units;
                for unit in units {
                    let group_priors: Vec<_> = unit
                        .decomposition
                        .shared
                        .iter()
                        .filter(|t| {
                            t.term == SharedTermKind::RandomEffectPrior
                                && t.level == TermLevel::Group
                        })
                        .collect();
                    assert!(!group_priors.is_empty(), "{label}");
                    assert!(!unit.decomposition.members.is_empty(), "{label}");
                    assert!(unit
                        .decomposition
                        .members
                        .iter()
                        .all(|m| m.shared.iter().all(|t| t.level != TermLevel::Group)));
                }
            }
        }
    }
}

/// The joint-simultaneous step reports the declared objective at its start and at its result,
/// and none of its merit iterates.
#[test]
fn the_joint_simultaneous_step_reports_its_start_and_its_result() {
    let config = FitConfig {
        max_iterations: 3,
        ..FitConfig::default()
    };
    let result = fit_with_optimizer(
        OptimizerKind::JointSimultaneous,
        &initial(),
        &population(),
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    let d = result.objective_decomposition.as_deref().unwrap();
    assert_eq!(d.trace_kind, TraceKind::JointMerit);
    assert!(d.accepted.is_empty());
    assert_eq!(
        d.final_point
            .as_ref()
            .unwrap()
            .population
            .total_nll
            .unwrap()
            .to_bits(),
        result.objective.to_bits()
    );
    assert_eq!(d.transitions.len(), 1);
    assert_eq!(d.transitions[0].within_tolerance, Some(true));
}

/// The iterative two-stage stage records every iterate it adopted, labelled by its own iteration.
#[test]
fn the_iterative_two_stage_stage_decomposes_each_adopted_iterate() {
    let config = FitConfig {
        max_iterations: 3,
        population_objective: mantra_fit::PopulationObjective::IterativeTwoStageGaussian,
        ..FitConfig::default()
    };
    // The stage has no M-step for a censored contribution: the cohort without its censored rows.
    let mut population = population();
    for subject in &mut population.subjects {
        subject
            .events
            .retain(|r| !matches!(r.event, mantra_data::EventKind::CensoredObservation { .. }));
    }
    population.total_records = population.subjects.iter().map(|s| s.events.len()).sum();
    let result = mantra_fit::iterative_two_stage::fit_iterative_two_stage(
        &initial(),
        &population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    let d = result.objective_decomposition.as_deref().unwrap();
    assert_eq!(d.status, DecompositionStatus::Available);
    assert_eq!(d.trace_kind, TraceKind::ExpectationMaximization);
    let adopted: Vec<usize> = result
        .iterations
        .iter()
        .filter(|i| i.accepted)
        .map(|i| i.iteration)
        .collect();
    let labelled: Vec<usize> = d.accepted.iter().map(|p| p.iteration.unwrap()).collect();
    assert_eq!(labelled, adopted);
    assert!(!adopted.is_empty());
    assert_eq!(
        d.final_point
            .as_ref()
            .unwrap()
            .population
            .total_nll
            .unwrap()
            .to_bits(),
        result.objective.to_bits()
    );
    for transition in &d.transitions {
        assert_eq!(transition.within_tolerance, Some(true), "{transition:?}");
    }
}

#[test]
fn two_decompositions_are_compared_endpoint_by_endpoint_on_the_records_they_score() {
    use mantra_engine::objective_decomposition::EndpointFingerprint;
    use mantra_fit::objective_trace::compare_populations;

    let config = FitConfig {
        max_iterations: 1,
        ..FitConfig::default()
    };
    let result = fit_with_optimizer(
        OptimizerKind::Rtr,
        &initial(),
        &population(),
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    let decomposition = result.objective_decomposition.as_deref().unwrap();
    let mut a = decomposition.initial.as_ref().unwrap().population.clone();
    assert_eq!(a.endpoints.len(), 2);
    // An endpoint is identified by the records it scores, never by its name.
    let unstamped = compare_populations(&a, &a, "the other run").unwrap_err();
    assert!(
        unstamped.contains("carries no fingerprint, so its records cannot be identified"),
        "{unstamped}"
    );
    for (index, endpoint) in a.endpoints.iter_mut().enumerate() {
        endpoint.fingerprint = Some(EndpointFingerprint {
            likelihood_digest: "likelihood".into(),
            records_digest: format!("records-{index}"),
        });
    }

    let same = compare_populations(&a, &a, "the other run").unwrap();
    assert_eq!(same.total_nll, a.total_nll.unwrap());
    assert_eq!(same.against_total_nll, same.total_nll);
    assert!(same
        .endpoints
        .iter()
        .all(|endpoint| endpoint.delta_nll == 0.0 && !endpoint.likelihood_differs));
    assert!(!same.shared.is_empty());
    assert!(same.shared.iter().all(|term| term.delta_nll == Some(0.0)));

    // The other run names its endpoints in the other order, scores the first 1.5 nats higher
    // under another likelihood, and has no first shared term.
    let mut b = a.clone();
    b.endpoints.reverse();
    let moved = b.endpoints.len() - 1;
    b.endpoints[moved].data_nll += 1.5;
    b.endpoints[moved]
        .fingerprint
        .as_mut()
        .unwrap()
        .likelihood_digest = "another".into();
    let dropped = b.shared.remove(0);
    let compared = compare_populations(&a, &b, "the other run").unwrap();
    let first = &compared.endpoints[0];
    assert_eq!(first.endpoint, a.endpoints[0].endpoint.0);
    assert_eq!(first.against_endpoint, first.endpoint);
    assert!(first.likelihood_differs);
    assert_eq!(first.delta_nll, -1.5);
    assert_eq!(first.delta_ofv, -3.0);
    assert_eq!(compared.endpoints[1].delta_nll, 0.0);
    assert!(!compared.endpoints[1].likelihood_differs);
    let missing: Vec<_> = compared
        .shared
        .iter()
        .filter(|term| term.against_nll.is_none())
        .collect();
    assert_eq!(missing.len(), 1);
    assert_eq!(missing[0].term, dropped.term);
    assert_eq!(missing[0].nll, Some(dropped.nll));
    assert_eq!(missing[0].delta_nll, None);
    // A term only the other run has is listed too, from its side.
    let reversed = compare_populations(&b, &a, "the first run").unwrap();
    assert_eq!(reversed.shared.len(), compared.shared.len());
    assert!(reversed
        .shared
        .iter()
        .any(|term| term.nll.is_none() && term.against_nll == Some(dropped.nll)));

    // Other records are another endpoint: no counterpart on either side.
    let mut other_records = a.clone();
    other_records.endpoints[1]
        .fingerprint
        .as_mut()
        .unwrap()
        .records_digest = "elsewhere".into();
    let refusal = compare_populations(&a, &other_records, "the other run").unwrap_err();
    assert!(
        refusal.contains("has 0 counterpart(s) scoring the same records in the other run"),
        "{refusal}"
    );
    let mut fewer = a.clone();
    fewer.endpoints.pop();
    let refusal = compare_populations(&fewer, &a, "the other run").unwrap_err();
    assert!(
        refusal.contains("of the other run has no counterpart scoring the same records"),
        "{refusal}"
    );
    let mut twice = a.clone();
    twice.endpoints[1].fingerprint = twice.endpoints[0].fingerprint.clone();
    let refusal = compare_populations(&a, &twice, "the other run").unwrap_err();
    assert!(refusal.contains("has 2 counterpart(s)"), "{refusal}");

    let mut failed = a.clone();
    failed.total_nll = None;
    assert_eq!(
        compare_populations(&a, &failed, "the other run").unwrap_err(),
        "an input has no objective value"
    );
}
