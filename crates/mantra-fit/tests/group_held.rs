//! Issue #325: the group fitter reads a held-parameter request. Held at the value the all-free fit
//! estimates, each of a structural parameter, the residual scale and the subject-level Omega group
//! leaves the optimum on the slice, so the held fit must reach the free fit's objective with the
//! held number untouched; a closure that still differentiated the held coordinate, or sized a block
//! by the whole dimension, would misalign a slice and fail one of the two. The group tier's own
//! `Sigma_group` is not holdable (a group-level block is refused by name).

#[path = "support/group_hub_recovery.rs"]
mod support;

use mantra_fit::group_fit::{fit_trust_region_group, GroupFitConfig, GroupFitResult};
use mantra_fit::FitConfig;
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
use mantra_model::{ExecutableModelPlan, RuntimePolicy, SemanticId};
use support::{individual_cohort, individual_group_plan, INDIVIDUAL_TRUE_V};

fn config() -> GroupFitConfig {
    GroupFitConfig {
        fit: FitConfig {
            max_iterations: 80,
            gradient_tolerance: 1e-5,
            ..FitConfig::default()
        },
        logdet_step: 1e-4,
    }
}

fn parameter(result: &GroupFitResult, id: &str) -> f64 {
    result
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .expect("a declared parameter")
        .value
}

#[test]
fn a_held_parameter_leaves_the_group_optimum_where_the_free_fit_found_it() {
    let population = individual_cohort(0x9E37_79B9_7F4A_7C15, 16, 4);
    let policy = RuntimePolicy::default();
    let id = |name: &str| SemanticId(name.into());
    let start = |cl: f64, v: f64, sigma: f64, omega: f64, group: f64| {
        individual_group_plan(cl, v, sigma, omega, group)
    };
    let free_start = start(3.0, INDIVIDUAL_TRUE_V, 0.6, 0.16, 0.25);
    let free = fit_trust_region_group(&free_start, &population, &policy, &config())
        .expect("the all-free control fits");
    assert!(free.converged, "the control must converge");
    let v = parameter(&free, "V");
    let sigma = parameter(&free, "SIGMA");
    let omega = free
        .model
        .random_effects
        .iter()
        .find(|b| b.id.0 == "IIV_CL")
        .unwrap()
        .covariance[0][0];
    let group = free
        .model
        .random_effects
        .iter()
        .find(|b| b.id.0 == "IOG_STUDY")
        .unwrap()
        .covariance[0][0];
    type Reader = fn(&GroupFitResult) -> f64;
    let read_v: Reader = |r| parameter(r, "V");
    let read_sigma: Reader = |r| parameter(r, "SIGMA");
    let read_omega: Reader = |r| {
        r.model
            .random_effects
            .iter()
            .find(|b| b.id.0 == "IIV_CL")
            .unwrap()
            .covariance[0][0]
    };
    let cases: [(HeldTarget, ExecutablePlanStart, Reader, f64); 3] = [
        (
            HeldTarget::Parameter { id: id("V") },
            start(3.0, v, 0.6, 0.16, 0.25),
            read_v,
            v,
        ),
        (
            HeldTarget::Parameter { id: id("SIGMA") },
            start(3.0, INDIVIDUAL_TRUE_V, sigma, 0.16, 0.25),
            read_sigma,
            sigma,
        ),
        (
            HeldTarget::RandomEffectGroup {
                block: id("IIV_CL"),
                effects: vec![id("ETA_CL")],
            },
            start(3.0, INDIVIDUAL_TRUE_V, 0.6, omega, 0.25),
            read_omega,
            omega,
        ),
    ];
    let _ = group;
    for (target, plan, read, declared) in cases {
        let label = format!("{target:?}");
        let request = HeldParameterRequest::new(vec![target]);
        let held = plan
            .with_held_parameters(&resolve_held_parameters(&plan.model, &request).unwrap())
            .unwrap();
        let result = fit_trust_region_group(&held, &population, &policy, &config())
            .unwrap_or_else(|error| panic!("{label}: the group fit must read the hold: {error}"));
        assert!(result.converged, "{label}: did not converge");
        assert_eq!(read(&result), declared, "{label}: the held number moved");
        assert_eq!(
            result.held.as_ref().map(|h| h.held.len()),
            Some(1),
            "{label}: the result carries the request"
        );
        assert!(
            (result.objective - free.objective).abs() <= 1e-5 * free.objective.abs().max(1.0),
            "{label}: objective {} against the free optimum {}",
            result.objective,
            free.objective
        );
    }
}

type ExecutablePlanStart = ExecutableModelPlan;

/// The group tier's own covariance is not holdable: refused by name at resolution, never fitted
/// with a coordinate left over.
#[test]
fn a_group_level_block_is_refused_by_name() {
    let plan = individual_group_plan(3.0, INDIVIDUAL_TRUE_V, 0.6, 0.16, 0.25);
    let request = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
        block: SemanticId("IOG_STUDY".into()),
        effects: vec![SemanticId("KAPPA_STUDY".into())],
    }]);
    let error = resolve_held_parameters(&plan.model, &request).unwrap_err();
    assert!(error.to_string().contains("group-level"), "{error}");
}
