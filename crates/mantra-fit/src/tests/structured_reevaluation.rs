//! Issue #408: the trust region's fresh re-evaluation of its point (issue #34) for the structured
//! fitters, which `rtr` alone had. Each of the five fitters' problems is held to it directly, and
//! each fitter to its use in a fit.
//!
//! Every test of it fails where `reevaluate_cold` returns `None`, the default: the problem's state
//! would not change, and no trace would name a re-evaluation. The last of the problem tests holds
//! the group fitters' `commit`, which shares the same adoption of a point.

use super::failed_commit::{a_failed_commit_changes_nothing, state};
use super::structured_two_start::{
    bimodal_plan, branched_plan, group_occasion_fixture, group_only, population,
    GROUP_CHAIN_EVENTS, GROUP_CHAIN_MODEL,
};
use crate::structured_two_start::StructuredTwoStart;
use crate::trust_region::refresh_fault::{self, Stage};
use crate::trust_region::{CommitProbe, LatentClosureProblem};
use crate::FitConfig;
use mantra_data::SegmentedPopulation;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};

const OCCASION_MODEL: &[u8] =
    include_bytes!("../../../../validation/iov_lumped_eta/fixtures/initial_occasion.model.json");
const OCCASION_EVENTS: &[u8] =
    include_bytes!("../../../../validation/iov_lumped_eta/fixtures/population.events.json");
const SEGMENTED_MODEL: &[u8] =
    include_bytes!("../../../../validation/segmented_iov/fixtures/iv.model.json");
const SEGMENTED_EVENTS: &[u8] =
    include_bytes!("../../../../validation/segmented_iov/fixtures/iv.events.json");

fn group_occasion_model() -> Vec<u8> {
    let truth = group_occasion_fixture::group_occasion_model(
        3.0,
        group_occasion_fixture::TRUE_V,
        0.6,
        0.16,
        0.12,
        0.25,
    );
    serde_json::to_vec(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": serde_json::to_value(&truth.model).unwrap(),
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    }))
    .unwrap()
}

fn group_occasion_population() -> SegmentedPopulation {
    group_occasion_fixture::generate_population(0x81_0C0D_E081_0C0D, 4, 3)
}

fn occasion_config(fit: FitConfig) -> crate::occasion_fit::OccasionFitConfig {
    crate::occasion_fit::OccasionFitConfig {
        fit,
        inner: crate::occasion_fit::OccasionInnerTreatment::WarmStart,
        logdet_gradient:
            mantra_information::LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                step: 1e-4,
            },
        metric_density: Default::default(),
    }
}

fn segmented_config(fit: FitConfig) -> crate::segmented_fit::SegmentedFitConfig {
    crate::segmented_fit::SegmentedFitConfig {
        fit,
        request: serde_json::from_slice(include_bytes!(
            "../../../../validation/segmented_iov/fixtures/iv.segmentation-request.json"
        ))
        .unwrap(),
    }
}

/// What a test does with a constructor of one fitter's problem.
trait Check {
    fn check<P: CommitProbe + StructuredTwoStart>(
        &self,
        start: impl Fn() -> P,
        far: f64,
        stages: &[Stage],
    );
}

/// How a test writes each fixture's plan: from the package's bytes, its branch length and an edit.
type Plan<'a> = &'a dyn Fn(&[u8], f64, &dyn Fn(&mut Value)) -> ExecutableModelPlan;

/// Runs `check` on the problem of each of the five structured fitters. A group fitter's carries
/// the expected-information metric, so that its refresh has both stages that can fail. `far` is a
/// warm start on the plan's far branch, in units of the branch length.
fn every_problem(plan: Plan<'_>, far: f64, check: &impl Check) {
    let policy = RuntimePolicy::default();
    let fit = FitConfig::default();
    let floor = fit.covariance_pivot_floor().unwrap();
    let both = [Stage::Derivatives, Stage::Metric];
    {
        let plan = plan(OCCASION_MODEL, 0.3, &|_| {});
        let (population, config) = (population(OCCASION_EVENTS), occasion_config(fit.clone()));
        let start = || {
            crate::occasion_fit::OccasionProblem::for_fit(&plan, &population, &policy, &config)
                .unwrap()
        };
        check.check(start, far * 0.3, &both);
    }
    {
        let plan = plan(GROUP_CHAIN_MODEL, 0.4, &|document| {
            group_only(document, "group-only")
        });
        let population = population(GROUP_CHAIN_EVENTS);
        let coordinates = crate::read_coordinates(&plan).unwrap();
        let structure = crate::group_fit::GroupStructure {
            population: &population,
            policy: &policy,
            logdet_step: 1e-4,
            chart: &coordinates,
        };
        let start = || {
            LatentClosureProblem::start(
                &structure,
                plan.clone(),
                coordinates.to_vec(),
                Default::default(),
                floor,
                None,
                Some(&fit),
            )
            .unwrap()
        };
        check.check(start, far * 0.2, &both);
    }
    {
        let plan = plan(GROUP_CHAIN_MODEL, 0.6, &|_| {});
        let population = population(GROUP_CHAIN_EVENTS);
        let structure = crate::group_chain_fit::GroupChainStructure {
            population: &population,
            policy: &policy,
            logdet_step: 1e-4,
        };
        let point = mantra_information::group_chain_theta_coordinates(&plan).unwrap();
        let start = || {
            LatentClosureProblem::start(
                &structure,
                plan.clone(),
                point.clone(),
                Default::default(),
                floor,
                None,
                Some(&fit),
            )
            .unwrap()
        };
        check.check(start, far * 0.2, &both);
    }
    {
        let plan = plan(&group_occasion_model(), 0.6, &|_| {});
        let population = group_occasion_population();
        let coordinates = crate::read_coordinates(&plan).unwrap();
        let structure = crate::group_occasion_fit::GroupStructure {
            population: &population,
            policy: &policy,
            logdet_step: 1e-4,
            chart: &coordinates,
        };
        let start = || {
            LatentClosureProblem::start(
                &structure,
                plan.clone(),
                coordinates.to_vec(),
                Default::default(),
                floor,
                None,
                Some(&fit),
            )
            .unwrap()
        };
        check.check(start, far * 0.2, &both);
    }
    {
        let plan = plan(SEGMENTED_MODEL, 0.75, &|_| {});
        let (population, config) = (population(SEGMENTED_EVENTS), segmented_config(fit.clone()));
        let start = || {
            crate::segmented_fit::SegmentedProblem::start(
                &plan,
                &population,
                &policy,
                &config,
                None,
            )
            .unwrap()
        };
        // Its metric is the identity: only the derivatives can fail.
        check.check(start, far * 0.375, &both[..1]);
    }
}

/// From warm starts on the far branch, whose modes are higher, the point evaluated afresh is the
/// point as a problem started there has it, bit for bit; one whose refresh fails is as it was.
struct AdoptsTheFreshEvaluation;

impl Check for AdoptsTheFreshEvaluation {
    fn check<P: CommitProbe + StructuredTwoStart>(
        &self,
        start: impl Fn() -> P,
        far: f64,
        stages: &[Stage],
    ) {
        let cold = start();
        let mut problem = start();
        let noun = problem.reevaluated_block();
        problem.rewarm_for_test(far).unwrap();
        let warm = state(&problem);
        assert!(problem.objective() > cold.objective() + 1e-3, "{noun}");
        for &stage in stages {
            refresh_fault::arm(stage);
            let error = problem.reevaluate_cold().unwrap_err().to_string();
            assert!(error.contains("injected refresh fault"), "{noun}: {error}");
            assert!(state(&problem) == warm, "{noun}: {stage:?}");
        }
        let fresh = problem.reevaluate_cold().unwrap();
        assert_eq!(fresh, Some(cold.objective()), "{noun}");
        assert!(state(&problem) == state(&cold), "{noun}");
    }
}

#[test]
fn a_fresh_re_evaluation_is_a_cold_start_at_the_same_point() {
    every_problem(
        &|bytes, a, edit| bimodal_plan(bytes, a, edit),
        2.0,
        &AdoptsTheFreshEvaluation,
    );
}

/// `exp(A)` replaced by `exp(2 x (x - 1)^2 - 0.6)`, `x = A / a`: from `A = 0` a search climbs to
/// `x = 1/3`, where the exponent is still 0.3 short of what the data ask for, and stops there;
/// the far branch reaches it near `x = 1.42`. A fresh search then ends at the higher mode.
fn fresh_search_stops_short(
    bytes: &[u8],
    a: f64,
    edit: &dyn Fn(&mut Value),
) -> ExecutableModelPlan {
    let constant = |value: f64| json!({"op": "constant", "value": value});
    branched_plan(
        bytes,
        "stops-short",
        &|arg| {
            json!({"op": "add", "args": [
                {"op": "multiply", "args": [
                    constant(2.0 / a.powi(3)), arg.clone(), arg.clone(), arg.clone()]},
                {"op": "multiply", "args": [constant(-4.0 / a.powi(2)), arg.clone(), arg.clone()]},
                {"op": "multiply", "args": [constant(2.0 / a), arg]},
                constant(-0.6)
            ]})
        },
        edit,
    )
}

/// A block whose warm mode is the lower one keeps it, and the returned objective is still the
/// fresh evaluation's, which is what measures the objective's resolution.
struct KeepsALowerWarmMode;

impl Check for KeepsALowerWarmMode {
    fn check<P: CommitProbe + StructuredTwoStart>(
        &self,
        start: impl Fn() -> P,
        far: f64,
        _stages: &[Stage],
    ) {
        let cold = start();
        let mut problem = start();
        let noun = problem.reevaluated_block();
        problem.rewarm_for_test(far).unwrap();
        let warm = problem.objective();
        assert!(warm < cold.objective() - 1e-3, "{noun}: {warm}");
        let fresh = problem.reevaluate_cold().unwrap();
        assert_eq!(fresh, Some(cold.objective()), "{noun}");
        assert!(
            problem.objective() < cold.objective() - 1e-3,
            "{noun}: {} against {}",
            problem.objective(),
            cold.objective()
        );
        assert!(
            problem.objective() <= warm + 1e-6 * warm.abs().max(1.0),
            "{noun}: {} against {warm}",
            problem.objective()
        );
    }
}

#[test]
fn a_fresh_re_evaluation_keeps_a_warm_mode_that_is_lower() {
    // Half the branch lengths of the other fixtures: the far branch is then within the effects'
    // prior reach in every one.
    every_problem(
        &|bytes, a, edit| fresh_search_stops_short(bytes, 0.5 * a, edit),
        0.5 * 1.42,
        &KeepsALowerWarmMode,
    );
}

/// A group fitter's commit that fails leaves its problem where it was, whichever part of the
/// refresh failed. Before issue #408 the point was replaced before its derivatives existed.
#[test]
fn a_failed_commit_leaves_a_group_fit_at_its_point() {
    let plan = fixture(GROUP_CHAIN_MODEL, &|document| {
        group_only(document, "group-only")
    });
    let population = population(GROUP_CHAIN_EVENTS);
    let (policy, fit) = (RuntimePolicy::default(), FitConfig::default());
    let coordinates = crate::read_coordinates(&plan).unwrap();
    let structure = crate::group_fit::GroupStructure {
        population: &population,
        policy: &policy,
        logdet_step: 1e-4,
        chart: &coordinates,
    };
    let start = || {
        LatentClosureProblem::start(
            &structure,
            plan.clone(),
            coordinates.to_vec(),
            Default::default(),
            fit.covariance_pivot_floor().unwrap(),
            None,
            Some(&fit),
        )
        .unwrap()
    };
    for stage in [Stage::Derivatives, Stage::Metric] {
        a_failed_commit_changes_nothing(start, stage);
    }
}

fn fixture(bytes: &[u8], edit: &dyn Fn(&mut Value)) -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(bytes).unwrap();
    edit(&mut document);
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// A fit that cannot stop on its gradient or on a plateau: it goes on until a trial near the
/// optimum is refused, which is where the point is evaluated afresh.
fn until_refused() -> FitConfig {
    FitConfig {
        max_iterations: 200,
        gradient_tolerance: 1e-13,
        plateau_gradient_multiplier: 1e12,
        objective_tolerance: 1e-300,
        ..FitConfig::default()
    }
}

/// Fits under [`until_refused`] on one thread and on eight: the same result, a trace that names
/// the re-evaluation, and a stop at the objective's resolution.
fn a_fit_uses_it(noun: &str, fit: impl Fn(&RuntimePolicy, FitConfig) -> Value) {
    let run = |threads: usize| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        let mut result = fit(&policy, until_refused());
        for entry in result["iterations"].as_array_mut().unwrap() {
            // Wall-clock bookkeeping, not a result.
            let entry = entry.as_object_mut().unwrap();
            entry.retain(|key, _| !key.contains("seconds") && !key.contains("elapsed"));
        }
        result
    };
    let one = run(1);
    let details: Vec<&str> = one["iterations"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|entry| entry["rejection_detail"].as_str())
        .collect();
    assert!(
        details
            .iter()
            .any(|line| line.contains("evaluated again from fresh conditional-mode searches")),
        "{noun}: {details:?}"
    );
    assert_eq!(one["converged"], json!(true), "{noun}");
    assert_eq!(one["stopped_at_noise_floor"], json!(true), "{noun}");
    if let Some(decomposition) = one.get("objective_decomposition") {
        assert!(
            decomposition.to_string().contains("cold_reevaluation"),
            "{noun}"
        );
    }
    let eight = run(8);
    for key in ["model", "objective", "iterations", "boundary_diagnostics"] {
        assert!(one[key] == eight[key], "{noun}: {key}");
    }
}

#[test]
fn a_refused_trial_near_the_optimum_re_evaluates_the_occasion_fit() {
    let plan = fixture(OCCASION_MODEL, &|_| {});
    let population = population(OCCASION_EVENTS);
    a_fit_uses_it("subject", |policy, fit| {
        let config = occasion_config(fit);
        let result =
            crate::occasion_fit::fit_trust_region_occasion(&plan, &population, policy, &config);
        serde_json::to_value(result.unwrap()).unwrap()
    });
}

#[test]
fn a_refused_trial_near_the_optimum_re_evaluates_the_group_fit() {
    use crate::group_fit::{fit_trust_region_group, GroupFitConfig};
    let plan = fixture(GROUP_CHAIN_MODEL, &|document| {
        group_only(document, "group-only")
    });
    let population = population(GROUP_CHAIN_EVENTS);
    a_fit_uses_it("group", |policy, fit| {
        let config = GroupFitConfig {
            fit,
            logdet_step: 1e-4,
        };
        let result = fit_trust_region_group(&plan, &population, policy, &config);
        serde_json::to_value(result.unwrap()).unwrap()
    });
}

#[test]
fn a_refused_trial_near_the_optimum_re_evaluates_the_group_chain_fit() {
    use crate::group_chain_fit::{fit_trust_region_group_chain, GroupChainFitConfig};
    let plan = fixture(GROUP_CHAIN_MODEL, &|_| {});
    let population = population(GROUP_CHAIN_EVENTS);
    a_fit_uses_it("group-chain unit", |policy, fit| {
        let config = GroupChainFitConfig {
            fit,
            logdet_step: 1e-4,
        };
        let result = fit_trust_region_group_chain(&plan, &population, policy, &config);
        serde_json::to_value(result.unwrap()).unwrap()
    });
}

#[test]
fn a_refused_trial_near_the_optimum_re_evaluates_the_group_occasion_fit() {
    use crate::group_occasion_fit::{fit_trust_region_group_occasion, GroupOccasionFitConfig};
    let plan = fixture(&group_occasion_model(), &|_| {});
    let population = group_occasion_population();
    a_fit_uses_it("group", |policy, fit| {
        let config = GroupOccasionFitConfig {
            fit,
            logdet_step: 1e-4,
        };
        let result = fit_trust_region_group_occasion(&plan, &population, policy, &config);
        serde_json::to_value(result.unwrap()).unwrap()
    });
}

#[test]
fn a_refused_trial_near_the_optimum_re_evaluates_the_segmented_fit() {
    let plan = fixture(SEGMENTED_MODEL, &|_| {});
    let population = population(SEGMENTED_EVENTS);
    a_fit_uses_it("subject-segmentation term", |policy, fit| {
        let config = segmented_config(fit);
        let result = crate::segmented_fit::fit_segmented(&plan, &population, policy, &config);
        serde_json::to_value(result.unwrap()).unwrap()
    });
}
