//! Issue #494: the group LASSO on occasion- and group-level plans and on population mixtures
//! (`docs/group-lasso.md` section 9).
//!
//! Each plan is held to `rtr` on the same likelihood, three ways: with no penalty the two reach
//! one optimum; under a penalty the estimate is `rtr`'s optimum with the penalized coefficient
//! held where the penalty put it, and the proximal condition holds there; and a coefficient the
//! penalty holds out is exactly zero, the rest of the fit being the model's without it.

#[path = "support/group_chain.rs"]
mod chain;
#[path = "support/structured_cohorts.rs"]
mod cohorts;
#[path = "support/group_hub_recovery.rs"]
mod group_hub;
#[path = "support/group_occasion_recovery_fixture.rs"]
mod group_occasion;
#[path = "support/population_mixture.rs"]
mod population_mixture;

use cohorts::{cases, policy, Case, OBJECTIVE_AGREEMENT};
use mantra_data::SegmentedPopulation;
use mantra_fit::any_fit::{
    estimate_uncertainty_for, fit_any, record_uncertainty_for, AnyFitResult, AnyUncertaintyRequest,
    LatentStructureSettings,
};
use mantra_fit::group_lasso::GroupLassoRecord;
use mantra_fit::{FitConfig, OptimizerKind};
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_types::Result;
use serde_json::{json, Value};

/// The coefficient every likelihood below reads: `V = exp(LOG_V)`.
const LOG_V: &str = "LOG_V";
/// A factor `exp(PROBE)` on the volume the data do not ask for.
const PROBE: &str = "PROBE";

fn replace(value: &mut Value, from: &Value, to: &Value) {
    if value == from {
        *value = to.clone();
        return;
    }
    match value {
        Value::Array(items) => items.iter_mut().for_each(|item| replace(item, from, to)),
        Value::Object(fields) => fields.values_mut().for_each(|item| replace(item, from, to)),
        _ => {}
    }
}

fn package_of(model: &Value) -> ModelPackage {
    load_model_package(
        &serde_json::to_vec(&json!({
            "schema_version": "mantra.model-package/v1alpha5", "scientific_model": model
        }))
        .unwrap(),
    )
    .unwrap()
    .package
}

/// `plan`'s model with its volume read through a real-domain coefficient: `exp(LOG_V)` in place
/// of the positive parameter `V`, at `value` (the model's own start where there is none).
fn with_log_volume(plan: &ExecutableModelPlan, value: Option<f64>) -> ModelPackage {
    let mut model = serde_json::to_value(&plan.model).unwrap();
    let parameter = model["parameters"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|parameter| parameter["id"] == "V")
        .expect("the fixture's volume");
    let start =
        value.unwrap_or_else(|| mantra_types::math::ln(parameter["value"].as_f64().unwrap()));
    *parameter = json!({"id": LOG_V, "value": start, "unit": {"symbol": "1"}, "domain": "real",
        "role": "structural"});
    let volume = json!({"op": "multiply", "args": [
        {"op": "constant", "value": 1.0},
        {"op": "exp", "arg": {"op": "fixed", "id": LOG_V}}]});
    replace(
        &mut model["individual_parameters"],
        &json!({"op": "fixed", "id": "V"}),
        &volume,
    );
    package_of(&model)
}

/// `plan`'s model with its volume multiplied by `exp(PROBE)`.
fn with_a_probe(plan: &ExecutableModelPlan) -> ModelPackage {
    let mut model = serde_json::to_value(&plan.model).unwrap();
    model["parameters"].as_array_mut().unwrap().push(json!({
        "id": PROBE, "value": 0.1, "unit": {"symbol": "1"}, "domain": "real",
        "role": "structural"}));
    let volume = json!({"op": "fixed", "id": "V"});
    replace(
        &mut model["individual_parameters"],
        &volume.clone(),
        &json!({"op": "multiply", "args": [volume,
            {"op": "exp", "arg": {"op": "fixed", "id": PROBE}}]}),
    );
    package_of(&model)
}

/// `V`'s coefficient held where the package has it.
fn held(package: &ModelPackage) -> ExecutableModelPlan {
    let request = HeldParameterRequest::new(vec![HeldTarget::Parameter {
        id: mantra_model::SemanticId(LOG_V.into()),
    }]);
    let plan = package.compile().unwrap();
    let resolved = resolve_held_parameters(&plan.model, &request).unwrap();
    plan.with_held_parameters(&resolved).unwrap()
}

fn penalized(coefficient: &str, lambda: f64) -> FitConfig {
    FitConfig {
        group_lasso: Some(Box::new(
            serde_json::from_value(json!({
                "groups": [{"id": "volume", "parameters": [coefficient]}], "lambda": lambda
            }))
            .unwrap(),
        )),
        ..cohorts::config()
    }
}

fn fit(
    optimizer: OptimizerKind,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<AnyFitResult> {
    fit_any(
        optimizer,
        plan,
        population,
        policy,
        config,
        &LatentStructureSettings::default(),
    )
}

fn value_of(fit: &AnyFitResult, id: &str) -> f64 {
    let parameter = |p: &&mantra_model::PopulationParameter| p.id.0 == id;
    fit.model().parameters.iter().find(parameter).unwrap().value
}

/// The record of a converged penalized fit: named, its parts adding to the objective, and the
/// proximal condition met at the reported point.
fn record_of<'a>(name: &str, fit: &'a AnyFitResult) -> &'a GroupLassoRecord {
    let record = fit.group_lasso().expect("a penalized fit's record");
    assert!(
        fit.converged() && record.settled,
        "{name}: {:?}",
        fit.boundary_diagnostics()
    );
    assert!(fit.optimizer().starts_with("group-lasso"), "{name}");
    assert_eq!(record.objective, "lasso(LaplaceContinuous)");
    assert!(
        fit.boundary_diagnostics()[0].starts_with("penalized_fit:"),
        "{name}"
    );
    assert_eq!(fit.objective(), record.components.total, "{name}");
    assert_eq!(
        record.components.total,
        record.components.likelihood + record.components.penalty
    );
    assert!(
        record.kkt_residual <= record.kkt_tolerance * (1.0 + record.components.total.abs()),
        "{name}: {}",
        record.kkt_residual
    );
    // The decomposition is the likelihood's, at the point reported.
    let decomposition = fit.objective_decomposition().unwrap();
    let last = &decomposition.final_point.as_ref().unwrap().population;
    assert_eq!(last.total_nll, Some(record.components.likelihood), "{name}");
    assert!(
        last.reconciliation.as_ref().unwrap().within_tolerance,
        "{name}"
    );
    for pair in record.path.windows(2) {
        assert!(pair[1][0] + pair[1][1] <= pair[0][0] + pair[0][1] + 1e-9);
    }
    record
}

/// Fails under: a step adopted from another evaluation than its trial's, a penalty left out of
/// the acceptance test or counted twice, a likelihood reported at another point, a soft
/// threshold that stops short of zero, or a result that depends on the thread count.
fn held_to_rtr(
    name: &str,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    lambda: f64,
) {
    let start = with_log_volume(plan, None).compile().unwrap();
    let rtr = |plan: &ExecutableModelPlan| {
        let result = fit(
            OptimizerKind::Rtr,
            plan,
            population,
            &policy(),
            &cohorts::config(),
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(result.converged(), "{name}: rtr");
        result
    };
    let lasso = |plan: &ExecutableModelPlan, coefficient: &str, lambda: f64, threads: usize| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..policy()
        };
        fit(
            OptimizerKind::GroupLasso,
            plan,
            population,
            &policy,
            &penalized(coefficient, lambda),
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"))
    };
    let agrees = |what: &str, mine: f64, reference: f64| {
        eprintln!("{name}, {what}: {:+.3e}", mine - reference);
        assert!(
            (mine - reference).abs() <= OBJECTIVE_AGREEMENT,
            "{name}, {what}: {mine} against {reference}"
        );
    };

    let reference = rtr(&start);
    let free = lasso(&start, LOG_V, 0.0, 8);
    agrees("no penalty", free.objective(), reference.objective());
    assert_eq!(record_of(name, &free).components.penalty, 0.0);

    let shrunk = lasso(&start, LOG_V, lambda, 8);
    let record = record_of(name, &shrunk);
    let estimate = value_of(&shrunk, LOG_V);
    assert!(
        estimate > 0.0 && estimate < value_of(&reference, LOG_V) - 1e-4,
        "{name}: {estimate} is no shrunk {}",
        value_of(&reference, LOG_V)
    );
    assert!((record.components.penalty - lambda * estimate).abs() < 1e-10);
    assert!(record.components.likelihood > reference.objective());
    let there = rtr(&held(&with_log_volume(plan, Some(estimate))));
    agrees(
        "the coefficient held at the estimate",
        record.components.likelihood,
        there.objective(),
    );
    assert_eq!(
        serde_json::to_string(&shrunk).unwrap(),
        serde_json::to_string(&lasso(&start, LOG_V, lambda, 1)).unwrap(),
        "{name}: one thread and eight"
    );

    let probed = lasso(&with_a_probe(plan).compile().unwrap(), PROBE, 1e3, 8);
    let record = record_of(name, &probed);
    assert!(record.groups[0].zeroed && record.groups[0].norm == 0.0);
    assert_eq!(value_of(&probed, PROBE), 0.0, "{name}");
    agrees(
        "the coefficient held out",
        record.components.likelihood,
        reference.objective(),
    );
}

fn case(name: &str) -> Case {
    cases().into_iter().find(|case| case.name == name).unwrap()
}

fn structure_held_to_rtr(name: &str) {
    let case = case(name);
    held_to_rtr(name, &case.plan, &case.population, 5.0);
}

#[test]
fn an_occasion_plan_is_held_to_rtr() {
    structure_held_to_rtr("occasion");
}

#[test]
fn a_group_plan_is_held_to_rtr() {
    structure_held_to_rtr("group");
}

#[test]
fn a_group_and_occasion_plan_is_held_to_rtr() {
    structure_held_to_rtr("group_occasion");
}

#[test]
fn a_nested_group_plan_is_held_to_rtr() {
    structure_held_to_rtr("group_chain");
}

/// Two classes with fitted weights: the weights' coordinates are unpenalized ones.
#[test]
fn a_mixture_with_fitted_weights_is_held_to_rtr() {
    let plan = population_mixture::two_class_mixture_model(
        2.5,
        6.0,
        json!({"kind": "fit", "initial": [0.5, 0.5]}),
    );
    // A penalty that leaves the collapsing variance of the volume where the data put it.
    let population = population_mixture::truth_population(4);
    held_to_rtr("mixture", &plan, &population, 0.5);
}

/// Fails under: an uncertainty report built on a penalized estimate, a default step that loses
/// the fit, or a plan whose coefficient is held fitted with no penalty on anything.
#[test]
fn a_structured_penalized_fit_is_refused_by_every_uncertainty_provider() {
    for case in cases() {
        let package = with_a_probe(&case.plan);
        let plan = package.compile().unwrap();
        let config = penalized(PROBE, 1e3);
        let mut result = fit(
            OptimizerKind::GroupLasso,
            &plan,
            &case.population,
            &policy(),
            &config,
        )
        .unwrap();
        let request =
            AnyUncertaintyRequest::parse(result.latent_structure(), None, None, false).unwrap();
        let error =
            estimate_uncertainty_for(&package, &mut result, &case.population, &policy(), &request)
                .unwrap_err()
                .to_string();
        assert!(
            error.contains("penalized estimate") && error.contains("lasso(LaplaceContinuous)"),
            "{}: {error}",
            case.name
        );
        let why =
            record_uncertainty_for(&package, &mut result, &case.population, &policy(), &request)
                .expect("a reason");
        assert!(!result.has_uncertainty());
        assert_eq!(result.uncertainty_unavailable(), Some(why.as_str()));

        // The coefficient the request names is held: there is nothing to penalize.
        let error = fit(
            OptimizerKind::GroupLasso,
            &held(&with_log_volume(&case.plan, None)),
            &case.population,
            &policy(),
            &penalized(LOG_V, 1.0),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains(LOG_V), "{}: {error}", case.name);
    }
}
