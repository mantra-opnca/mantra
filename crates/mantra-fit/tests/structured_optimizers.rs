//! Issues #314 and #494: every line-search optimizer steps every occasion- and group-level
//! structure. The ones [`reaches_rtr`] names reach the `rtr` fitter's optimum there; the others
//! are slow on that structure, and must say so: they may stop short, and never report convergence
//! at a worse point.
//!
//! Each structure is a synthetic cohort generated under its own model with a plain RNG (the
//! cohorts the structured fitters' recovery tests use), every variance well inside its cone. Each
//! fit starts from the same perturbed point, is run through `mantra_fit::fit_any` exactly as
//! `mantra fit` runs it, and must converge to `rtr`'s objective within `OBJECTIVE_AGREEMENT` and
//! to its estimates within `CHART_AGREEMENT` in each coordinate's chart (log variance, log
//! parameter). `joint-simultaneous` steps the plan's single-level form (`joint_structured.rs`) and
//! is reported by the structure's own fitter, whose objective this holds to `rtr`'s: a form that
//! dropped a replica's tie or a group's shared effect would end elsewhere. Its own stationary
//! point is near the marginal optimum and not on it (the Laplace expression at the carried effects),
//! so it is held to `JOINT_GAP` above `rtr`, never below.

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
                // The group LASSO fits another objective (`tests/group_lasso_structured.rs`).
                && !kind.is_penalized()
                && *kind != OptimizerKind::Rtr
        })
        .collect()
}

/// How far above `rtr`'s optimum the joint step's own stationary point may lie, in nats.
const JOINT_GAP: f64 = 5e-3;

/// Whether `optimizer` reaches `rtr`'s optimum on `structure`'s cohort within the default budget
/// (`validation/structured_optimizers` measures every pair).
fn reaches_rtr(optimizer: OptimizerKind, structure: LatentStructure) -> bool {
    use LatentStructure as S;
    match optimizer {
        OptimizerKind::Bfgs | OptimizerKind::Lbfgs => true,
        OptimizerKind::Rbfgs => matches!(structure, S::Group | S::GroupChain),
        OptimizerKind::NaturalGradient => structure == S::Occasion,
        _ => false,
    }
}

/// A pair that is slow on its structure, under a budget too short for most: it runs, lowers the
/// objective, and is converged only at `rtr`'s optimum.
fn assert_runs_and_never_claims_a_worse_point(case: &Case, optimizer: OptimizerKind, best: f64) {
    let result = fit_any(
        optimizer,
        &case.plan,
        &case.population,
        &policy(),
        &mantra_fit::FitConfig {
            max_iterations: 40,
            ..config()
        },
        &LatentStructureSettings::default(),
    )
    .unwrap_or_else(|error| panic!("{} {optimizer:?}: {error}", case.name));
    let gap = result.objective() - best;
    eprintln!(
        "{} {}: objective gap {gap:+.3e}, {} iterations, converged {}, {:?}",
        case.name,
        optimizer.name(),
        result.iterations().len(),
        result.converged(),
        result
            .boundary_diagnostics()
            .iter()
            .filter(|line| line.starts_with("collapsed_variance"))
            .collect::<Vec<_>>()
    );
    assert!(gap >= -OBJECTIVE_AGREEMENT, "{} {optimizer:?}", case.name);
    assert!(
        result.objective() < result.iterations()[0].objective,
        "{} {optimizer:?} did not lower the objective",
        case.name
    );
    assert!(
        !result.converged() || gap <= OBJECTIVE_AGREEMENT,
        "{} {optimizer:?} reports convergence {gap:e} nats above rtr's optimum",
        case.name
    );
}

fn assert_reaches_rtrs_optimum(case: &Case) {
    let structure = mantra_engine::latent_structure(&case.plan, "test").unwrap();
    let reference = fit(case, OptimizerKind::Rtr).unwrap();
    assert!(reference.converged(), "{}: rtr did not converge", case.name);
    let reference_estimates = chart_estimates(reference.model());
    for optimizer in stepping_optimizers() {
        assert!(
            optimizer.spec().latent_structures.contains(&structure),
            "{}: {optimizer:?} steps every structure",
            case.name
        );
        if optimizer == OptimizerKind::JointSimultaneous {
            let result = fit(case, optimizer).unwrap();
            let gap = result.objective() - reference.objective();
            eprintln!("{} joint-simultaneous: objective gap {gap:+.3e}", case.name);
            assert!(result.converged(), "{}", case.name);
            assert!(result.optimizer().starts_with("joint_simultaneous"));
            assert_eq!(result.latent_structure(), structure);
            assert!(
                (-OBJECTIVE_AGREEMENT..JOINT_GAP).contains(&gap),
                "{}: {gap:e}",
                case.name
            );
            continue;
        }
        if !reaches_rtr(optimizer, structure) {
            assert_runs_and_never_claims_a_worse_point(case, optimizer, reference.objective());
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
