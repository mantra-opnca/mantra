//! The group LASSO as a catalog optimizer (issue #368, `docs/group-lasso.md`): the proximal
//! condition at the estimate, groups held out exactly at zero, the library fit's point, the same
//! bits at every thread count, and every misuse refused by name.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::SubjectModeCache;
use mantra_fit::group_lasso::{fit_group_lasso, GroupLassoRequest};
use mantra_fit::sir::{estimate_sir_uncertainty, SirRequest};
use mantra_fit::uncertainty::{
    estimate_parameter_uncertainty, record_parameter_uncertainty, ParameterUncertaintyRequest,
};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use serde_json::{json, Value};

/// The covariate fixture with two real-domain coefficients, `CL exp(BETA_CL (WT/70 - 1) +
/// ETA_CL)` and `V exp(BETA_V (WT/70 - 1))`, each started away from zero.
fn package() -> ModelPackage {
    let mut package: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/basic/fixtures/simple_covariate.model.json"
    ))
    .unwrap();
    let model = &mut package["scientific_model"];
    for id in ["BETA_CL", "BETA_V"] {
        model["parameters"].as_array_mut().unwrap().push(json!({
            "id": id, "value": 0.2, "unit": {"symbol": "1"}, "domain": "real",
            "role": "structural"
        }));
    }
    let centred = json!({
        "op": "subtract",
        "left": {"op": "divide",
                 "numerator": {"op": "covariate", "id": "WT"},
                 "denominator": {"op": "constant", "value": 70.0}},
        "right": {"op": "constant", "value": 1.0}
    });
    let effect = |coefficient: &str| json!({"op": "multiply", "args": [{"op": "fixed", "id": coefficient}, centred.clone()]});
    model["individual_parameters"][0]["expression"] = json!({
        "op": "multiply",
        "args": [
            {"op": "fixed", "id": "CL"},
            {"op": "exp", "arg": {"op": "add", "args": [
                effect("BETA_CL"), {"op": "random_effect", "id": "ETA_CL"}]}}
        ]
    });
    model["individual_parameters"][1]["expression"] = json!({
        "op": "multiply",
        "args": [{"op": "fixed", "id": "V"}, {"op": "exp", "arg": effect("BETA_V")}]
    });
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
}

fn population() -> SegmentedPopulation {
    compile_event_document(
        &load_event_document(include_bytes!(
            "../../../validation/basic/fixtures/simple_covariate.events.json"
        ))
        .unwrap()
        .document,
    )
    .unwrap()
}

fn request(lambda: f64) -> GroupLassoRequest {
    serde_json::from_value(json!({
        "groups": [{"id": "CL~WT", "parameters": ["BETA_CL"]},
                   {"id": "V~WT", "parameters": ["BETA_V"]}],
        "lambda": lambda,
        "units": {"BETA_V": 2.0}
    }))
    .unwrap()
}

fn config(lambda: f64) -> FitConfig {
    FitConfig {
        group_lasso: Some(Box::new(request(lambda))),
        ..FitConfig::default()
    }
}

fn fit(lambda: f64, threads: Option<usize>) -> FitResult {
    let policy = RuntimePolicy {
        num_threads: threads,
        ..RuntimePolicy::default()
    };
    fit_with_optimizer(
        OptimizerKind::GroupLasso,
        &package().compile().unwrap(),
        &population(),
        &policy,
        &config(lambda),
    )
    .unwrap()
}

fn coefficient(fit: &FitResult, id: &str) -> f64 {
    fit.model
        .parameters
        .iter()
        .find(|parameter| parameter.id.0 == id)
        .unwrap()
        .value
}

/// Fails under: a record whose parts are not the result's objective, a stop that is not the
/// proximal condition, a catalog fit that is another point than the library's, or a result that
/// depends on the thread count.
#[test]
fn a_penalized_fit_meets_the_proximal_condition_and_is_the_library_fit() {
    let result = fit(0.5, None);
    let record = result.group_lasso.as_deref().unwrap();
    assert_eq!(result.optimizer, "group-lasso");
    assert_eq!(record.objective, "lasso(LaplaceContinuous)");
    assert_eq!(result.penalized(), Some("lasso(LaplaceContinuous)"));
    assert!(result.converged && record.settled);
    assert!(record.kkt_residual <= record.kkt_tolerance * (1.0 + result.objective.abs()));
    // The objective is the likelihood plus the penalty, the likelihood the evaluation's own.
    let likelihood = result.population_evaluation.objective_value().unwrap();
    assert_eq!(record.components.likelihood, likelihood);
    assert_eq!(
        record.components.total,
        record.components.likelihood + record.components.penalty
    );
    assert_eq!(result.objective, record.components.total);
    // The penalty is lambda sum w ||u theta||, with BETA_V in its declared unit.
    let expected =
        0.5 * (coefficient(&result, "BETA_CL").abs() + 2.0 * coefficient(&result, "BETA_V").abs());
    assert!((record.components.penalty - expected).abs() < 1e-12);
    // The path starts at the package's point and its penalized value never rises.
    assert_eq!(record.path.len(), record.iterations + 1);
    for pair in record.path.windows(2) {
        assert!(pair[1][0] + pair[1][1] <= pair[0][0] + pair[0][1] + 1e-9);
    }
    // The library fit, from the same start, is the same point.
    let library = fit_group_lasso(
        &package().compile().unwrap(),
        &population(),
        &RuntimePolicy::default(),
        &request(0.5),
        SubjectModeCache::default(),
    )
    .unwrap();
    assert_eq!(library.value + library.penalty, {
        let last = record.path.last().unwrap();
        last[0] + last[1]
    });
    assert_eq!(library.objective, record.objective);
    for (group, mine) in library.groups.iter().zip(&record.groups) {
        assert_eq!(group.norm, mine.norm);
    }
    // No uncertainty is recorded, and the decomposition's path is start and end.
    assert!(result.uncertainty.is_none());
    assert!(result.boundary_diagnostics[0].starts_with("penalized_fit:"));
    // One thread and eight give the same bits.
    let one = serde_json::to_string(&fit(0.5, Some(1))).unwrap();
    let eight = serde_json::to_string(&fit(0.5, Some(8))).unwrap();
    assert_eq!(one, eight);
}

/// Fails under: a soft threshold that leaves a held-out coefficient near zero instead of at it,
/// or a zeroed group whose gradient exceeds its threshold.
#[test]
fn a_large_penalty_holds_every_group_at_exactly_zero() {
    let result = fit(1e4, None);
    let record = result.group_lasso.as_deref().unwrap();
    assert!(result.converged);
    for group in &record.groups {
        assert!(group.zeroed && group.norm == 0.0, "{group:?}");
        assert_eq!(group.kkt_residual, 0.0);
    }
    assert_eq!(coefficient(&result, "BETA_CL"), 0.0);
    assert_eq!(coefficient(&result, "BETA_V"), 0.0);
    assert_eq!(record.components.penalty, 0.0);
    // With no penalty the coefficients are the unpenalized fit's.
    let free = fit(0.0, None);
    let rtr = fit_with_optimizer(
        OptimizerKind::Rtr,
        &package().compile().unwrap(),
        &population(),
        &RuntimePolicy::default(),
        &FitConfig::default(),
    )
    .unwrap();
    assert!(
        (free.objective - rtr.objective).abs() < 1e-5,
        "{} {}",
        free.objective,
        rtr.objective
    );
    assert!(free
        .group_lasso
        .as_deref()
        .unwrap()
        .groups
        .iter()
        .all(|g| !g.zeroed));
}

/// Fails under: a request silently dropped by another optimizer, a penalized fit without its
/// request, or a marginal-fit reader accepting a penalized estimate.
#[test]
fn every_misuse_is_refused_by_name() {
    let plan = package().compile().unwrap();
    let population = population();
    let policy = RuntimePolicy::default();
    let refused = |optimizer, config: &FitConfig| {
        fit_with_optimizer(optimizer, &plan, &population, &policy, config)
            .unwrap_err()
            .to_string()
    };
    // Both directions.
    let error = refused(OptimizerKind::GroupLasso, &FitConfig::default());
    assert!(error.contains("needs a group-LASSO request"), "{error}");
    for optimizer in [
        OptimizerKind::Rtr,
        OptimizerKind::Lbfgs,
        OptimizerKind::Fisher,
    ] {
        let error = refused(optimizer, &config(0.5));
        assert!(
            error.contains("group-lasso optimizer") && error.contains("ignore"),
            "{error}"
        );
    }
    // A request that names no coefficient of the plan, a parameter twice, a bad penalty.
    let with = |edit: &dyn Fn(&mut GroupLassoRequest)| {
        let mut request = request(0.5);
        edit(&mut request);
        refused(
            OptimizerKind::GroupLasso,
            &FitConfig {
                group_lasso: Some(Box::new(request)),
                ..FitConfig::default()
            },
        )
    };
    assert!(with(&|r| r.groups[0].parameters = vec!["CL".into()]).contains("real-domain"));
    assert!(with(&|r| r.groups[1].parameters = vec!["BETA_CL".into()]).contains("two groups"));
    assert!(with(&|r| r.lambda = -1.0).contains("nonnegative"));
    assert!(with(&|r| r.groups.clear()).contains("needs a group"));
    // A declared knob of another family.
    let mut knob = config(0.5);
    knob.stopping.armijo_c1 = Some(0.3);
    assert!(refused(OptimizerKind::GroupLasso, &knob).contains("stopping"));
    // A population prior.
    let mut prior = config(0.5);
    prior.population_prior = Some(Box::new(
        serde_json::from_value(json!({
            "schema_version": "mantra.population-prior/v1alpha1",
            "factors": [{"kind": "flat", "parameters": ["CL"], "measure": "natural"}]
        }))
        .unwrap(),
    ));
    let error = refused(OptimizerKind::GroupLasso, &prior);
    assert!(
        error.contains("does not read a population prior"),
        "{error}"
    );

    // The readers of a marginal fit.
    let mut result = fit(0.5, None);
    let package = package();
    let error = estimate_parameter_uncertainty(
        &package,
        &result,
        &population,
        &policy,
        &ParameterUncertaintyRequest::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("penalized estimate") && error.contains("lasso(LaplaceContinuous)"),
        "{error}"
    );
    let error = estimate_sir_uncertainty(
        &package,
        &result,
        &population,
        &policy,
        &SirRequest::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("penalized estimate"), "{error}");
    // The default uncertainty step keeps the fit and names why it has none (issue #323).
    let why = record_parameter_uncertainty(
        &package,
        &mut result,
        &population,
        &policy,
        &ParameterUncertaintyRequest::default(),
    )
    .unwrap();
    assert!(why.contains("penalized estimate"));
    assert_eq!(
        result.uncertainty_unavailable.as_deref(),
        Some(why.as_str())
    );
}

/// Fails under: seeds moved by a trial read for its value alone (a trial and its adoption would
/// then be two different evaluations and a line search could accept a value its adopted point
/// does not have), or seeds that never follow (every search from the start's modes, which lost an
/// exact path's line search far from them). At a point away from the start, the value read as a
/// trial is the adopted evaluation's to the bit, and after the adoption a search at a nearby
/// point starts from the adopted point's modes: it agrees with the unfollowed objective only to
/// the modes' tolerance, not to the bit.
#[test]
fn a_followed_objective_reads_a_trial_and_its_adoption_as_one_evaluation() {
    use mantra_fit::group_lasso::{FollowedObjective, ProductionObjective};
    let plan = package().compile().unwrap();
    let objective = ProductionObjective::new(
        plan,
        &population(),
        &RuntimePolicy::default(),
        SubjectModeCache::new(),
    )
    .unwrap();
    let sum = |terms: &mantra_fit::group_lasso::SubjectTerms| terms.values.iter().sum::<f64>();
    let mut x = objective.base().to_vec();
    for (k, value) in x.iter_mut().enumerate() {
        *value += 0.2 * ((k % 3) as f64 - 1.0);
    }
    let followed = FollowedObjective::new(&objective);
    // Two trials, then the adoption of the second: no trial moved a seed.
    let mut elsewhere = x.clone();
    elsewhere[0] += 0.3;
    followed.terms(&elsewhere, false).unwrap();
    let trial = sum(&followed.terms(&x, false).unwrap());
    let adopted = followed.terms(&x, true).unwrap();
    assert_eq!(trial.to_bits(), sum(&adopted).to_bits());
    assert_eq!(
        trial.to_bits(),
        sum(&objective.terms(&x, false).unwrap()).to_bits()
    );
    // After the adoption the seeds are the adopted point's modes.
    let mut near = x.clone();
    near[0] += 1e-3;
    let (from_adopted, from_start) = (
        sum(&followed.terms(&near, false).unwrap()),
        sum(&objective.terms(&near, false).unwrap()),
    );
    assert!((from_adopted - from_start).abs() < 1e-6 * (1.0 + from_start.abs()));
    assert_ne!(from_adopted.to_bits(), from_start.to_bits());
}
