//! Issues #314 and #494: the population searches (`gage`, `cma-es`, `multistart`, `ess`) on
//! occasion- and group-level plans.
//!
//! On each structure's synthetic cohort (the cohorts `tests/structured_optimizers.rs` holds the
//! line-search optimizers to), each search over a box of the fixed effects and the structure's
//! own variance coordinate (`pi_log_cholesky_0_0`, `sigma_group_log_cholesky_0_0`,
//! `sigma_tier1_log_cholesky_0_0`), polished, reaches `rtr`'s optimum; an unpolished search
//! reports at its best candidate, whose cold value is the structure's own objective there; a
//! search is bitwise independent of the thread count; and what a structured plan cannot read is
//! refused by name.

#[path = "support/group_chain.rs"]
mod chain;
#[path = "support/structured_cohorts.rs"]
mod cohorts;
#[path = "support/group_hub_recovery.rs"]
mod group_hub;
#[path = "support/group_occasion_recovery_fixture.rs"]
mod group_occasion;

use cohorts::{cases, policy, Case, OBJECTIVE_AGREEMENT};
use mantra_fit::any_fit::{fit_any, AnyFitResult, LatentStructureSettings};
use mantra_fit::global_search::{
    polished_probe_config, probe_config, CoordinateBox, CoordinateRange, PolishSpec,
};
use mantra_fit::{FitConfig, OptimizerKind};
use mantra_model::RuntimePolicy;

/// The searches' polish budget: shorter than the line searches', which `rtr` and `lbfgs` need
/// nowhere near.
fn base() -> FitConfig {
    FitConfig {
        max_iterations: 200,
        ..cohorts::config()
    }
}

/// `config` with its search box widened to the structure's variance coordinate.
fn with_variance(mut config: FitConfig, case: &Case) -> FitConfig {
    let request = config.global_search.as_deref_mut().unwrap();
    request.coordinates.push(CoordinateBox {
        target: case.variance_target(),
        range: CoordinateRange::chart_offset(-0.5, 0.5),
        scale: None,
    });
    config
}

fn run(case: &Case, optimizer: OptimizerKind, config: &FitConfig) -> AnyFitResult {
    fit_any(
        optimizer,
        &case.plan,
        &case.population,
        &policy(),
        config,
        &LatentStructureSettings::default(),
    )
    .unwrap_or_else(|error| panic!("{} {optimizer:?}: {error}", case.name))
}

const SEARCHES: [OptimizerKind; 4] = [
    OptimizerKind::Gage,
    OptimizerKind::CmaEs,
    OptimizerKind::Multistart,
    OptimizerKind::Ess,
];

#[test]
fn every_polished_search_reaches_rtrs_optimum_on_every_structure() {
    for case in cases() {
        let structure = mantra_engine::latent_structure(&case.plan, "test").unwrap();
        let reference = run(&case, OptimizerKind::Rtr, &base());
        assert!(reference.converged(), "{}", case.name);
        for optimizer in SEARCHES {
            assert!(optimizer.spec().latent_structures.contains(&structure));
            let config =
                with_variance(polished_probe_config(optimizer, &case.plan, &base()), &case);
            let result = run(&case, optimizer, &config);
            let gap = result.objective() - reference.objective();
            eprintln!(
                "{} {}: objective gap {gap:+.3e}",
                case.name,
                optimizer.name()
            );
            assert!(result.converged(), "{} {optimizer:?}", case.name);
            assert_eq!(result.optimizer(), optimizer.name());
            assert_eq!(result.latent_structure(), structure);
            assert!(
                gap.abs() <= OBJECTIVE_AGREEMENT,
                "{} {optimizer:?}: gap {gap:e}",
                case.name
            );
            let report = result.global_search().expect("the search's report");
            let polish = report.polish.as_ref().expect("a polish");
            let selected = &polish.fits[polish.selected.expect("a converged polish fit")];
            assert!(selected.result.is_none());
            assert!(selected.point.is_some(), "the polished point is read back");
            assert!(result.boundary_diagnostics()[0].starts_with("population_search:"));
        }
        // A line-search polish, which the structure must list.
        let mut config = with_variance(
            polished_probe_config(OptimizerKind::Multistart, &case.plan, &base()),
            &case,
        );
        config.global_search.as_deref_mut().unwrap().polish = Some(PolishSpec {
            optimizer: OptimizerKind::Lbfgs,
            representatives: 2,
            alternative_optimum_tolerance: 0.0,
        });
        let result = run(&case, OptimizerKind::Multistart, &config);
        assert!(result.converged(), "{} lbfgs polish", case.name);
        assert!(
            (result.objective() - reference.objective()).abs() <= OBJECTIVE_AGREEMENT,
            "{} lbfgs polish",
            case.name
        );
    }
}

/// An unpolished search reports at its best candidate through the structure's own fitter, with no
/// step: its objective there is the candidate's cold value, its result names the search, and it
/// is bitwise independent of the thread count.
#[test]
fn an_unpolished_search_reports_its_best_candidate_on_every_structure() {
    for case in cases() {
        let config = with_variance(
            probe_config(OptimizerKind::Gage, &case.plan, &base()),
            &case,
        );
        let at = |threads: usize| {
            fit_any(
                OptimizerKind::Gage,
                &case.plan,
                &case.population,
                &RuntimePolicy {
                    num_threads: Some(threads),
                    ..policy()
                },
                &config,
                &LatentStructureSettings::default(),
            )
            .unwrap()
        };
        let result = at(1);
        let report = result.global_search().expect("the search's report");
        let best = report.best.value;
        assert!(
            (result.objective() - best).abs() <= 1e-6 * (1.0 + best.abs()),
            "{}: the fit's objective {} at the best candidate, ranked at {best}",
            case.name,
            result.objective()
        );
        assert_eq!(result.optimizer(), "gage");
        assert!(result.iterations().is_empty(), "{}", case.name);
        assert_eq!(
            serde_json::to_string(&result).unwrap(),
            serde_json::to_string(&at(4)).unwrap(),
            "{}",
            case.name
        );
    }
}

/// A search on a structured plan may be polished by the joint step, whose fit is then the result;
/// what it cannot read, gage's scale profiling, is refused by name before any candidate is scored.
#[test]
fn a_structured_search_takes_the_joint_step_and_refuses_scale_profiling_by_name() {
    let case = cases().remove(0);
    let mut config = with_variance(
        polished_probe_config(OptimizerKind::Multistart, &case.plan, &base()),
        &case,
    );
    config.global_search.as_deref_mut().unwrap().polish = Some(PolishSpec {
        optimizer: OptimizerKind::JointSimultaneous,
        representatives: 1,
        alternative_optimum_tolerance: 0.0,
    });
    let result = fit_any(
        OptimizerKind::Multistart,
        &case.plan,
        &case.population,
        &policy(),
        &config,
        &LatentStructureSettings::default(),
    )
    .unwrap();
    assert!(result.occasion().is_some());
    let polish = result.global_search().unwrap().polish.as_ref().unwrap();
    assert_eq!(polish.optimizer, "joint-simultaneous");
    assert!(polish.fits[0].failure.is_none(), "{:?}", polish.fits[0]);

    let mut config = probe_config(OptimizerKind::Gage, &case.plan, &base());
    if let mantra_fit::global_search::SearchAlgorithm::Gage(spec) =
        &mut config.global_search.as_deref_mut().unwrap().algorithm
    {
        spec.engineering.scale_profile = Some(mantra_fit::global_search::ScaleProfileSpec {
            target: mantra_fit::global_search::CoordinateTarget::parameter("V"),
            rule: mantra_fit::global_search::ScaleProfileRule::LikelihoodProfile,
        });
    }
    let error = fit_any(
        OptimizerKind::Gage,
        &case.plan,
        &case.population,
        &policy(),
        &config,
        &LatentStructureSettings::default(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("scale_profile"), "{error}");
}

#[test]
fn a_structured_search_without_its_own_request_is_refused_by_name() {
    let case = cases().remove(0);
    let fit = |optimizer, config: &FitConfig| {
        fit_any(
            optimizer,
            &case.plan,
            &case.population,
            &policy(),
            config,
            &LatentStructureSettings::default(),
        )
    };
    // The unmutated probe request runs; each mutation below is what is refused.
    let config = probe_config(OptimizerKind::CmaEs, &case.plan, &base());
    let error = fit(OptimizerKind::Gage, &config).unwrap_err().to_string();
    assert!(
        error.contains(
            "the fit names the gage optimizer but its search request declares the \
             cma_es algorithm"
        ),
        "{error}"
    );
    let mut without = config.clone();
    without.global_search = None;
    let error = fit(OptimizerKind::CmaEs, &without).unwrap_err().to_string();
    assert!(
        error.contains("the cma-es optimizer is a population search and needs a search request"),
        "{error}"
    );
    let mut invalid = config.clone();
    invalid
        .global_search
        .as_deref_mut()
        .unwrap()
        .budget
        .evaluations = 0;
    let error = fit(OptimizerKind::CmaEs, &invalid).unwrap_err().to_string();
    assert!(
        error.contains("the evaluation budget must be positive"),
        "{error}"
    );
}

/// An `ess` search's local fits run by the structure's own fitter (issue #494): each names the
/// optimizer the request declares, returns a point whose cold score is its own objective, and the
/// whole search is bitwise independent of the thread count. A local optimizer the structure does
/// not list is refused before any candidate is scored.
#[test]
fn a_scatter_search_fits_locally_through_the_structures_own_fitter() {
    use mantra_fit::global_search::{EssLocalSpec, SearchAlgorithm};
    for case in cases() {
        let mut config = with_variance(
            polished_probe_config(OptimizerKind::Ess, &case.plan, &base()),
            &case,
        );
        let local = |config: &mut FitConfig, optimizer| {
            let request = config.global_search.as_deref_mut().unwrap();
            let SearchAlgorithm::Ess(spec) = &mut request.algorithm else {
                panic!("an ess request")
            };
            spec.local = Some(EssLocalSpec {
                optimizer,
                first_after: 0,
                every: 1,
                balance: 0.0,
                max_fits: 1,
                max_iterations: 2,
            });
            // A walk past a better child goes on while it improves, to a side of this narrow box.
            spec.go_beyond = false;
            // Enough for the reference set and the first iteration, whose local fit this is.
            request.budget.evaluations = 16;
        };
        local(&mut config, OptimizerKind::Lbfgs);
        let at = |threads: usize| {
            fit_any(
                OptimizerKind::Ess,
                &case.plan,
                &case.population,
                &RuntimePolicy {
                    num_threads: Some(threads),
                    ..policy()
                },
                &config,
                &LatentStructureSettings::default(),
            )
            .unwrap()
        };
        let result = at(1);
        let report = result.global_search().expect("the search's report");
        assert!(!report.local_searches.is_empty(), "{}", case.name);
        for record in &report.local_searches {
            assert_eq!(record.optimizer, "lbfgs", "{}", case.name);
            assert!(record.end.is_some(), "{}: {record:?}", case.name);
        }
        assert_eq!(
            serde_json::to_string(&result).unwrap(),
            serde_json::to_string(&at(4)).unwrap(),
            "{}",
            case.name
        );
        local(&mut config, OptimizerKind::JointSimultaneous);
        let joint = fit_any(
            OptimizerKind::Ess,
            &case.plan,
            &case.population,
            &policy(),
            &config,
            &LatentStructureSettings::default(),
        )
        .unwrap();
        for record in &joint.global_search().unwrap().local_searches {
            assert_eq!(record.optimizer, "joint-simultaneous", "{}", case.name);
            assert!(record.end.is_some(), "{}: {record:?}", case.name);
        }
    }
}
