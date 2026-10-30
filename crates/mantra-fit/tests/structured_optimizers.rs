//! Issue #314: every optimizer an occasion- or group-level structure lists in
//! `OptimizerSpec::latent_structures` reaches the `rtr` fitter's optimum on that structure.
//!
//! Each structure is a synthetic cohort generated under its own model with a plain RNG (the
//! cohorts the structured fitters' recovery tests use), every variance well inside its cone. Each
//! fit starts from the same perturbed point, is run through `mantra_fit::fit_any` exactly as
//! `mantra fit` runs it, and must converge to `rtr`'s objective within `OBJECTIVE_AGREEMENT` and
//! to its estimates within `CHART_AGREEMENT` in each coordinate's chart (log variance, log
//! parameter). An optimizer the catalog does not list for a structure must be refused by name.

#[path = "support/group_chain.rs"]
mod chain;
#[path = "support/structured_cohorts.rs"]
mod cohorts;
#[path = "support/group_hub_recovery.rs"]
mod group_hub;
#[path = "support/group_occasion_recovery_fixture.rs"]
mod group_occasion;

use cohorts::{cases, chart_estimates, config, policy, Case, CHART_AGREEMENT, OBJECTIVE_AGREEMENT};
use mantra_fit::any_fit::{fit_any, AnyFitResult, LatentStructureSettings};
use mantra_fit::{LatentStructure, OptimizerKind};
use mantra_types::MantraError;

fn fit(case: &Case, optimizer: OptimizerKind) -> Result<AnyFitResult, MantraError> {
    fit_any(
        optimizer,
        &case.plan,
        &case.population,
        &policy(),
        &config(),
        &LatentStructureSettings::default(),
    )
}

/// The marginal-objective optimizers that step a fit themselves (not a population search, which
/// takes a search request and is held to the same optimum in `tests/global_search_structured.rs`).
fn stepping_optimizers() -> Vec<OptimizerKind> {
    OptimizerKind::ALL
        .into_iter()
        .filter(|kind| {
            kind.fits_marginal_objective()
                && !kind.is_population_search()
                && *kind != OptimizerKind::Rtr
        })
        .collect()
}

fn assert_reaches_rtrs_optimum(case: &Case) {
    let structure = mantra_engine::latent_structure(&case.plan, "test").unwrap();
    let reference = fit(case, OptimizerKind::Rtr).unwrap();
    assert!(reference.converged(), "{}: rtr did not converge", case.name);
    let reference_estimates = chart_estimates(reference.model());
    for optimizer in stepping_optimizers() {
        if !optimizer.spec().latent_structures.contains(&structure) {
            let error = fit(case, optimizer).unwrap_err();
            assert!(
                matches!(&error, MantraError::Unsupported(m)
                    if m.contains(optimizer.name()) && m.contains(structure.name())),
                "{}: {optimizer:?} is not listed and must be refused by name: {error}",
                case.name
            );
            continue;
        }
        let result = fit(case, optimizer).unwrap();
        let gap = result.objective() - reference.objective();
        eprintln!(
            "{} {}: objective gap {gap:+.3e}, {} iterations, converged {}",
            case.name,
            optimizer.name(),
            result.iterations().len(),
            result.converged()
        );
        assert!(
            result.converged(),
            "{} {optimizer:?} did not converge: {:?}",
            case.name,
            result.iterations().last()
        );
        assert!(
            result.optimizer().starts_with(optimizer.name()),
            "{}",
            result.optimizer()
        );
        assert_eq!(result.latent_structure(), structure);
        assert!(
            gap.abs() <= OBJECTIVE_AGREEMENT,
            "{} {optimizer:?}: objective {} against rtr's {} (gap {gap:e})",
            case.name,
            result.objective(),
            reference.objective()
        );
        for ((name, value), (_, reference)) in chart_estimates(result.model())
            .into_iter()
            .zip(&reference_estimates)
        {
            assert!(
                (value - reference).abs() <= CHART_AGREEMENT,
                "{} {optimizer:?}: {name} is {value} in its chart against rtr's {reference}",
                case.name
            );
        }
    }
}

#[test]
fn every_listed_optimizer_reaches_rtrs_optimum_on_an_occasion_level_plan() {
    assert_reaches_rtrs_optimum(&cases().remove(0));
}

#[test]
fn every_listed_optimizer_reaches_rtrs_optimum_on_a_group_level_plan() {
    assert_reaches_rtrs_optimum(&cases().remove(1));
}

#[test]
fn every_listed_optimizer_reaches_rtrs_optimum_on_a_group_and_occasion_level_plan() {
    assert_reaches_rtrs_optimum(&cases().remove(2));
}

#[test]
fn every_listed_optimizer_reaches_rtrs_optimum_on_a_group_chain_plan() {
    assert_reaches_rtrs_optimum(&cases().remove(3));
}

/// The catalog lists every structure for the optimizers this issue added, and refuses
/// joint-simultaneous by name with its reason.
#[test]
fn the_catalog_lists_the_structures_the_acceptance_fits_hold() {
    for case in cases() {
        let structure = mantra_engine::latent_structure(&case.plan, "test").unwrap();
        assert_ne!(structure, LatentStructure::SingleLevel, "{}", case.name);
        let error = fit(&case, OptimizerKind::JointSimultaneous).unwrap_err();
        assert!(
            matches!(&error, MantraError::Unsupported(m)
                if m.contains("joint-simultaneous") && m.contains("#193")),
            "{error}"
        );
    }
}
