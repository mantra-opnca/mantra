//! Issue #494: a random effect held at zero under every method. Each result is compared, value by
//! value, with the same request's result on a package written by hand without the effect: where
//! the held result has one entry more it must be a zero (or the effect's name), and everything
//! else must agree. The held effect is the middle one of three, so a result put back in the wrong
//! position differs.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::any_fit::LatentStructureSettings;
use mantra_fit::global_search::probe_config;
use mantra_fit::stage::{fit_stage_with, StageResult};
use mantra_fit::{
    fit_with_optimizer, FitConfig, ImportanceEmPolicy, ImportanceSamplingPolicy, OptimizerKind,
    PopulationObjective, PosteriorSamplingPolicy,
};
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
use mantra_model::held_zero_form::HeldZeroForm;
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, SemanticId};
use serde_json::{json, Value};

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const HELD: &str = "ETA_V";

fn read(path: &str) -> Vec<u8> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    std::fs::read(root.join(path)).unwrap()
}

fn population() -> SegmentedPopulation {
    compile_event_document(&load_event_document(&read(EVENTS)).unwrap().document).unwrap()
}

/// The oral package with a real-domain coefficient (which the group LASSO penalizes), edited.
fn package(edit: impl FnOnce(&mut Value)) -> ModelPackage {
    try_package(edit).unwrap()
}

fn try_package(edit: impl FnOnce(&mut Value)) -> mantra_types::Result<ModelPackage> {
    let mut document: Value = serde_json::from_slice(&read(MODEL)).unwrap();
    let model = &mut document["scientific_model"];
    model["parameters"].as_array_mut().unwrap().push(json!(
        {"id": "PROBE", "value": 0.1, "unit": {"symbol": "1"}, "domain": "real",
         "role": "structural"}));
    let first = &mut model["individual_parameters"][0]["expression"];
    *first = json!({"op": "multiply", "args": [first.clone(),
        {"op": "exp", "arg": {"op": "fixed", "id": "PROBE"}}]});
    edit(model);
    Ok(load_model_package(&serde_json::to_vec(&document).unwrap())?.package)
}

fn hold(plan: &ExecutableModelPlan, effects: &[&str]) -> ExecutableModelPlan {
    try_hold(plan, effects).unwrap()
}

fn try_hold(
    plan: &ExecutableModelPlan,
    effects: &[&str],
) -> mantra_types::Result<ExecutableModelPlan> {
    let request = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
        block: SemanticId("IIV".into()),
        effects: effects.iter().map(|e| SemanticId((*e).into())).collect(),
    }]);
    plan.with_held_parameters(&resolve_held_parameters(&plan.model, &request)?)
}

/// Three effects, the middle one's variance zero and held.
fn held_package() -> ModelPackage {
    package(|model| {
        model["random_effects"][0]["covariance"] =
            json!([[0.055, 0.0, 0.01], [0.0, 0.0, 0.0], [0.01, 0.0, 0.075]]);
        model["random_effects"][0]["structure"] = json!(
            {"kind": "block_diagonal", "blocks": [["ETA_CL", "ETA_KA"], ["ETA_V"]]});
    })
}

fn held_plan() -> ExecutableModelPlan {
    hold(&held_package().compile().unwrap(), &[HELD])
}

/// The same model written without it.
fn plain_plan() -> ExecutableModelPlan {
    package(|model| {
        model["random_effects"][0]["effects"] = json!(["ETA_CL", "ETA_KA"]);
        model["random_effects"][0]["covariance"] = json!([[0.055, 0.01], [0.01, 0.075]]);
        model["individual_parameters"][1]["expression"] = json!({"op": "fixed", "id": "V"});
    })
    .compile()
    .unwrap()
}

/// A proper prior on every coordinate of the model without the effect.
fn prior() -> Value {
    let scalar = |id: &str, chart: &str, mean: f64| {
        json!({"kind": "scalar", "parameter": id, "measure": "chart", "chart": chart,
            "family": {"kind": "normal", "mean": mean, "dispersion": {"sd": 0.5}}})
    };
    json!({"schema_version": "mantra.population-prior/v1alpha1", "factors": [
        scalar("CL", "log_positive", 1.4),
        scalar("V", "log_positive", 2.9),
        scalar("Ka", "log_positive", 0.1),
        scalar("SIGMA_ADD", "log_positive", -3.0),
        scalar("SIGMA_PROP", "log_positive", -3.0),
        scalar("PROBE", "identity_euclidean", 0.0),
        {"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_CL", "ETA_KA"],
         "input": {"convention": "mode", "matrix": [[0.055, 0.01], [0.01, 0.075]], "df": 6}},
    ]})
}

fn config(optimizer: OptimizerKind, plan: &ExecutableModelPlan) -> FitConfig {
    let short = FitConfig {
        max_iterations: 4,
        ..FitConfig::default()
    };
    let config = probe_config(optimizer, plan, &short);
    let under = |population_objective| FitConfig {
        population_objective,
        ..config.clone()
    };
    match optimizer {
        OptimizerKind::IterativeTwoStage => under(PopulationObjective::IterativeTwoStageGaussian),
        OptimizerKind::Saem => FitConfig {
            saem: Some(mantra_fit::SaemPolicy {
                adaptation_iterations: 2,
                burn_in_iterations: 2,
                accumulation_iterations: 2,
                retained_iterations: 2,
                ..Default::default()
            }),
            ..under(PopulationObjective::StochasticApproximationEm)
        },
        OptimizerKind::ImportanceSampling => FitConfig {
            importance_sampling: Some(ImportanceSamplingPolicy {
                draws: 60,
                minimum_effective_sample_size: 1.0,
                ..Default::default()
            }),
            ..under(PopulationObjective::ImportanceSamplingContinuous)
        },
        OptimizerKind::ImportanceEm => FitConfig {
            importance_em: Some(ImportanceEmPolicy {
                iterations: 2,
                draws: 40,
                ..Default::default()
            }),
            ..under(PopulationObjective::ImportanceSamplingEm)
        },
        OptimizerKind::Variational => FitConfig {
            variational: Some(mantra_fit::VariationalPolicy {
                iterations: 2,
                ..Default::default()
            }),
            ..under(PopulationObjective::GaussianVariationalBound)
        },
        OptimizerKind::Nuts | OptimizerKind::MetropolisGibbs => FitConfig {
            population_prior: Some(Box::new(serde_json::from_value(prior()).unwrap())),
            posterior_sampling: Some(PosteriorSamplingPolicy {
                chains: 2,
                warmup: 4,
                draws: 6,
                retain_latent: true,
                ..PosteriorSamplingPolicy::default()
            }),
            ..under(PopulationObjective::BayesianJointContinuous)
        },
        OptimizerKind::Npag => {
            let side = |s: f64| vec![s * 0.7; plan.eta_ids.len()];
            FitConfig {
                support_distribution: Some(
                    serde_json::from_value(json!({
                        "box": {"lower": side(-1.0), "upper": side(1.0)},
                        "initial_points": 24, "probes": 4,
                        "bootstrap": {"replicates": 2, "seed": 5, "mode": "fixed_support"},
                    }))
                    .unwrap(),
                ),
                ..under(PopulationObjective::DiscreteMixingContinuous)
            }
        }
        OptimizerKind::Rtr
        | OptimizerKind::Rbfgs
        | OptimizerKind::Bfgs
        | OptimizerKind::Lbfgs
        | OptimizerKind::NaturalGradient
        | OptimizerKind::Fisher
        | OptimizerKind::Euclidean
        | OptimizerKind::JointSimultaneous
        | OptimizerKind::GroupLasso
        | OptimizerKind::Gage
        | OptimizerKind::CmaEs
        | OptimizerKind::Multistart
        | OptimizerKind::Ess
        | OptimizerKind::FullFisherRaoTrustRegion => config,
    }
}

fn run(optimizer: OptimizerKind, plan: &ExecutableModelPlan, threads: usize) -> StageResult {
    let policy = RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    fit_stage_with(
        "held-at-zero",
        optimizer,
        plan,
        &population(),
        &policy,
        &config(optimizer, plan),
        &LatentStructureSettings::default(),
    )
    .unwrap_or_else(|error| panic!("{}: {error}", optimizer.name()))
}

/// What a held result says that the other does not, or a hash of it.
const OWN: [&str; 12] = [
    "held",
    "held_zero_form",
    "wall_seconds",
    "model_hash",
    "sha256",
    "structure",
    "individual_parameters",
    "variability",
    "unavailable_variability",
    // The header's identities: the held block is listed apart.
    "active",
    "bounded_variability",
    "execution",
];

/// Whether `value` is what a result says of an effect held at zero.
fn is_nothing(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Number(x) => x.as_f64() == Some(0.0),
        Value::String(name) => name == HELD,
        Value::Array(items) => items.iter().all(is_nothing),
        Value::Object(map) => map
            .iter()
            .all(|(key, v)| (key == "name" && v == HELD) || is_nothing(v)),
        Value::Bool(_) => false,
    }
}

/// Every difference between a held result and the other, but the held effect's own zeros.
fn differences(held: &Value, plain: &Value, tolerance: f64, at: &str, out: &mut Vec<String>) {
    match (held, plain) {
        (Value::Object(a), Value::Object(b)) => {
            let keys: std::collections::BTreeSet<&String> = a.keys().chain(b.keys()).collect();
            for key in keys.into_iter().filter(|k| !OWN.contains(&k.as_str())) {
                let place = format!("{at}/{key}");
                match (a.get(key), b.get(key)) {
                    (Some(x), Some(y)) => differences(x, y, tolerance, &place, out),
                    (x, y) => out.push(format!("{place}: {x:?} against {y:?}")),
                }
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            let kept: Vec<&Value> = if a.len() == 3 && b.len() == 2 {
                // The box is the request's own over the held effect too.
                if !is_nothing(&a[1]) && !at.contains("/box/") {
                    out.push(format!("{at}[1] is {} and not zero", a[1]));
                }
                vec![&a[0], &a[2]]
            } else {
                a.iter().collect()
            };
            if kept.len() != b.len() {
                out.push(format!("{at}: {} against {}", a.len(), b.len()));
                return;
            }
            for (i, (x, y)) in kept.into_iter().zip(b).enumerate() {
                differences(x, y, tolerance, &format!("{at}[{i}]"), out);
            }
        }
        (Value::Number(a), Value::Number(b)) => {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            if (a - b).abs() > tolerance * a.abs().max(b.abs()).max(1.0) {
                out.push(format!("{at}: {a} against {b}"));
            }
        }
        _ if held == plain => {}
        _ => out.push(format!("{at}: {held} against {plain}")),
    }
}

/// The fields [`differences`] skips, checked against what they must say: the coordinates moved are
/// the other model's and the effect is held, not moved; every model in the result has the
/// package's own structure, expressions and variability; retained draws are those of the digest.
fn skipped_fields_are_the_packages_own(held: &Value, plain: &Value) {
    assert_eq!(held["header"]["active"], plain["header"]["active"]);
    assert!(held["header"]["held"].to_string().contains(HELD));
    let source = serde_json::to_value(&held_plan().model).unwrap();
    let mut models = 0;
    let mut waiting = vec![held];
    while let Some(value) = waiting.pop() {
        match value {
            // A model, and not a subject's values under the same key.
            Value::Object(map)
                if map.contains_key("individual_parameters") && map.contains_key("components") =>
            {
                models += 1;
                for key in ["individual_parameters", "bounded_variability"] {
                    assert_eq!(map.get(key), source.get(key), "{key}");
                }
                assert_eq!(
                    map["random_effects"][0]["structure"],
                    source["random_effects"][0]["structure"]
                );
            }
            Value::Object(map) => waiting.extend(map.values()),
            Value::Array(items) => waiting.extend(items),
            _ => {}
        }
    }
    assert!(models > 0, "the result has no model");
}

fn payload(result: &StageResult) -> Value {
    serde_json::to_value(result).unwrap()
}

/// `optimizer` on the held plan and on the hand-written model give one result, and the held one
/// is the same bytes at one thread and at four.
fn holds(optimizer: OptimizerKind) {
    let result = run(optimizer, &held_plan(), 1);
    if let Some(sample) = result.posterior_sample() {
        let draws = sample.verified_draws(None).unwrap();
        assert!(!draws.is_empty());
    }
    let mut held = payload(&result);
    let mut plain = payload(&run(optimizer, &plain_plan(), 1));
    let mut found = Vec::new();
    differences(&held, &plain, 1e-9, "", &mut found);
    assert!(
        found.is_empty(),
        "{}: {:#?}",
        optimizer.name(),
        &found[..found.len().min(12)]
    );
    let text = held.to_string();
    assert!(
        text.contains("held at zero: ETA_V. The method ran on the model without"),
        "{}: the result does not say what it ran on",
        optimizer.name()
    );
    // (A penalized fit says of its own groups that some are held at zero.)
    assert!(!plain.to_string().contains("held at zero: ETA_V"));
    skipped_fields_are_the_packages_own(&held, &plain);
    // The package comes back in its own form.
    let reported = held["header"]["model"].take();
    let block = &reported["random_effects"][0];
    assert_eq!(block["effects"], json!(["ETA_CL", "ETA_V", "ETA_KA"]));
    assert_eq!(block["covariance"][1], json!([0.0, 0.0, 0.0]));
    assert!(!held["header"]["held"].as_array().unwrap().is_empty());
    let mut again = payload(&run(optimizer, &held_plan(), 4));
    again["header"]["model"].take();
    for value in [&mut held, &mut again, &mut plain] {
        value["header"]["cost"].take();
    }
    assert_eq!(
        held.to_string(),
        again.to_string(),
        "{}: one and four threads differ",
        optimizer.name()
    );
}

#[test]
fn the_riemannian_fits_run_without_the_effect() {
    for optimizer in [
        OptimizerKind::Rtr,
        OptimizerKind::Rbfgs,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Fisher,
    ] {
        holds(optimizer);
    }
}

#[test]
fn the_euclidean_fits_run_without_the_effect() {
    for optimizer in [
        OptimizerKind::Euclidean,
        OptimizerKind::Bfgs,
        OptimizerKind::Lbfgs,
    ] {
        holds(optimizer);
    }
}

#[test]
fn the_joint_and_penalized_fits_run_without_the_effect() {
    holds(OptimizerKind::JointSimultaneous);
    holds(OptimizerKind::GroupLasso);
}

#[test]
fn the_expectation_maximization_stages_run_without_the_effect() {
    holds(OptimizerKind::IterativeTwoStage);
    holds(OptimizerKind::Saem);
    holds(OptimizerKind::ImportanceEm);
}

#[test]
fn the_importance_evaluation_and_the_bound_run_without_the_effect() {
    holds(OptimizerKind::ImportanceSampling);
    holds(OptimizerKind::Variational);
}

#[test]
fn the_posterior_samplers_run_without_the_effect() {
    holds(OptimizerKind::Nuts);
    holds(OptimizerKind::MetropolisGibbs);
}

#[test]
fn the_support_distribution_runs_without_the_effect() {
    holds(OptimizerKind::Npag);
}

/// The form's plan is the compiled hand-written model, with the rest of the hold: every other
/// entry of the request survives, a held cell at its new position.
#[test]
fn the_form_carries_the_rest_of_the_hold() {
    let rest = |first: Vec<HeldTarget>| {
        let mut targets = first;
        targets.push(HeldTarget::Parameter {
            id: SemanticId("PROBE".into()),
        });
        targets.push(HeldTarget::CovarianceCell {
            block: SemanticId("IIV".into()),
            effects: [SemanticId("ETA_CL".into()), SemanticId("ETA_KA".into())],
        });
        HeldParameterRequest::new(targets)
    };
    let apply = |plan: &ExecutableModelPlan, request: &HeldParameterRequest| {
        plan.with_held_parameters(&resolve_held_parameters(&plan.model, request).unwrap())
            .unwrap()
    };
    let source = apply(
        &held_package().compile().unwrap(),
        &rest(vec![HeldTarget::RandomEffectGroup {
            block: SemanticId("IIV".into()),
            effects: vec![SemanticId(HELD.into())],
        }]),
    );
    let form = HeldZeroForm::of(&source).unwrap().unwrap();
    let plain = apply(&plain_plan(), &rest(Vec::new()));
    assert_eq!(form.plan().eta_ids, plain.eta_ids);
    assert_eq!(form.plan().omega, plain.omega);
    assert_eq!(form.plan().omega_held, plain.omega_held);
    assert_eq!(form.plan().omega_held_cells, plain.omega_held_cells);
    assert_eq!(
        form.plan().held_parameter_request(),
        plain.held_parameter_request()
    );
    assert_eq!(
        form.plan().free_fixed_parameter_ids(),
        plain.free_fixed_parameter_ids()
    );
    // And a plan that holds nothing at zero has no such form.
    assert!(HeldZeroForm::of(&plain).unwrap().is_none());
}

/// A `generic_ode` plan, which the engine's mask does not carry.
#[test]
fn an_ode_plan_fits_without_the_effect() {
    let ode = |model: &mut Value| {
        let state = |id: &str| json!({"op": "state", "id": id});
        let individual = |id: &str| json!({"op": "individual", "id": id});
        let absorbed = json!({"op": "multiply", "args": [individual("Ka_i"), state("Depot")]});
        let rate = json!({"op": "divide", "numerator": individual("CL_i"),
            "denominator": individual("V_i")});
        let eliminated = json!({"op": "multiply", "args": [rate, state("Central")]});
        model["components"] = json!([{"kind": "generic_ode", "id": "PK",
            "compartments": ["Depot", "Central"],
            "derivatives": [{"op": "negate", "arg": absorbed.clone()},
                {"op": "add", "args": [absorbed, {"op": "negate", "arg": eliminated}]}],
            "dosing": {"mode": "routes",
                "extravascular": {"kind": "direct", "compartment": "Depot"}}}]);
        model["endpoints"][0]["prediction"] =
            json!({"compartment": {"id": "Central", "scale_by": "V_i"}});
    };
    let held = {
        let mut model = serde_json::to_value(&held_package().scientific_model).unwrap();
        ode(&mut model);
        hold(&compiled(model), &[HELD])
    };
    let plain = {
        let mut model = serde_json::to_value(&plain_plan().model).unwrap();
        ode(&mut model);
        compiled(model)
    };
    let mut found = Vec::new();
    differences(
        &payload(&run(OptimizerKind::Rtr, &held, 1)),
        &payload(&run(OptimizerKind::Rtr, &plain, 1)),
        1e-9,
        "",
        &mut found,
    );
    assert!(found.is_empty(), "{found:#?}");
}

fn compiled(model: Value) -> ExecutableModelPlan {
    let document = json!({"schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": model});
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// With every effect held at zero what is left is a model with no random effect: a marginal
/// optimizer fits its likelihood, and a stage over the effects refuses it as it refuses one.
#[test]
fn every_effect_held_at_zero_is_the_fixed_effects_likelihood() {
    let every = package(|model| {
        model["random_effects"][0]["covariance"] = json!(vec![vec![0.0; 3]; 3]);
    })
    .compile()
    .unwrap();
    let every = hold(&every, &["ETA_CL", "ETA_V", "ETA_KA"]);
    let config = config(OptimizerKind::Rtr, &every);
    let policy = RuntimePolicy::default();
    let fit =
        fit_with_optimizer(OptimizerKind::Rtr, &every, &population(), &policy, &config).unwrap();
    assert_eq!(
        fit.population_evaluation.objective_name,
        mantra_model::FIXED_EFFECTS_LIKELIHOOD_NAME
    );
    let none = package(|model| {
        model["random_effects"] = json!([]);
        for (i, id) in ["CL", "V", "Ka"].iter().enumerate() {
            let read = json!({"op": "fixed", "id": id});
            let expression = &mut model["individual_parameters"][i]["expression"];
            *expression = match i {
                0 => json!({"op": "multiply", "args": [read,
                    {"op": "exp", "arg": {"op": "fixed", "id": "PROBE"}}]}),
                _ => read,
            };
        }
    })
    .compile()
    .unwrap();
    let plain =
        fit_with_optimizer(OptimizerKind::Rtr, &none, &population(), &policy, &config).unwrap();
    assert!((fit.objective - plain.objective).abs() <= 1e-9 * plain.objective.abs());
    let values = |fit: &mantra_fit::FitResult| -> Vec<f64> {
        fit.model.parameters.iter().map(|p| p.value).collect()
    };
    for (a, b) in values(&fit).iter().zip(values(&plain)) {
        assert!((a - b).abs() <= 1e-9 * b.abs().max(1.0), "{a} against {b}");
    }
    assert!(fit
        .population_evaluation
        .subjects
        .iter()
        .all(|s| s.eta == [0.0; 3]));
    for optimizer in [
        OptimizerKind::IterativeTwoStage,
        OptimizerKind::Saem,
        OptimizerKind::Npag,
    ] {
        let error = fit_stage_with(
            "none-left",
            optimizer,
            &every,
            &population(),
            &policy,
            &self::config(optimizer, &every),
            &LatentStructureSettings::default(),
        )
        .unwrap_err();
        let text = error.to_string();
        assert!(matches!(error, MantraError::Unsupported(_)), "{text}");
        assert!(
            text.contains("with every random effect held at zero"),
            "{text}"
        );
    }
    // The stages a model with no random effect has a meaning for run as they do on that model.
    let stage = |optimizer, plan: &ExecutableModelPlan| {
        let mut request = self::config(optimizer, plan);
        // No variance is left to put a prior on, and no effect to retain.
        if request.population_prior.is_some() {
            let mut prior = prior();
            let factors = prior["factors"].as_array_mut().unwrap();
            factors.retain(|factor| factor["kind"] == "scalar");
            request.population_prior = Some(Box::new(serde_json::from_value(prior).unwrap()));
            request.posterior_sampling.as_mut().unwrap().retain_latent = false;
        }
        fit_stage_with(
            "none-left",
            optimizer,
            plan,
            &population(),
            &policy,
            &request,
            &LatentStructureSettings::default(),
        )
        .unwrap()
    };
    let importance = |plan| {
        let result = stage(OptimizerKind::ImportanceSampling, plan);
        let found = result.importance_evaluation().unwrap();
        assert_eq!(found.standard_error, 0.0);
        found.objective
    };
    let (held, declared) = (importance(&every), importance(&none));
    assert!(
        (held - declared).abs() <= 1e-9 * declared.abs(),
        "{held} {declared}"
    );
    for optimizer in [OptimizerKind::Nuts, OptimizerKind::MetropolisGibbs] {
        let means = |plan| -> Vec<f64> {
            let result = stage(optimizer, plan);
            let sample = result.posterior_sample().unwrap();
            sample.coordinates.iter().map(|c| c.mean).collect()
        };
        let (held, declared) = (means(&every), means(&none));
        assert_eq!(held.len(), declared.len());
        for (a, b) in held.iter().zip(&declared) {
            assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0), "{a} against {b}");
        }
    }
}

/// A SHASH effect at zero contributes the transform's own value at zero, `sinh(asinh(0) + e) / d`
/// and not zero, exactly as the engine's mask reads it.
#[test]
fn a_transformed_effect_is_read_at_the_transform_of_zero() {
    let mut document: Value =
        serde_json::from_slice(&read("fixtures/one_compartment_oral_shash.model.json")).unwrap();
    let block = &mut document["scientific_model"]["random_effects"][0];
    block["covariance"] = json!([[0.0, 0.0, 0.0], [0.0, 0.09, 0.0], [0.0, 0.0, 0.16]]);
    let plan = hold(&compiled(document["scientific_model"].take()), &["ETA_CL"]);
    let form = HeldZeroForm::of(&plan).unwrap().unwrap();
    assert!(form.plan().model.random_effect_transforms.is_empty());
    let eta = [0.2, -0.1];
    let reduced = form.plan().individual_values(&eta).unwrap();
    let whole = plan.individual_values(&form.expanded(&eta)).unwrap();
    assert_eq!(reduced, whole);
    // The control: at a skewness of 0.3 the transform of zero moves the clearance.
    let clearance = reduced.clearance.value;
    assert!((clearance / 4.0 - 1.0).abs() > 0.05, "{clearance}");
}

/// What has no form without the effect is refused by name, before any work.
#[test]
fn what_ties_the_effect_is_refused_by_name() {
    // A `same` replica: a tie and a hold are exclusive for one effect, at the hold itself.
    let tied = package(|model| {
        let block = &mut model["random_effects"][0];
        block["covariance"] = json!([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.075]]);
        block["same"] = json!([{"source": ["ETA_CL"], "replicas": [["ETA_V"]]}]);
    });
    let refused = match tied.compile() {
        Ok(plan) => try_hold(&plan, &[HELD]).unwrap_err(),
        Err(error) => error,
    };
    assert!(refused.to_string().contains("ETA_V"), "{refused}");
    // A prior on the held effect's variance has no coordinate to act on.
    let mut document = prior();
    document["factors"][6]["effects"] = json!([HELD]);
    document["factors"][6]["input"] = json!({"convention": "mode", "matrix": [[0.05]], "df": 5});
    let config = FitConfig {
        population_prior: Some(Box::new(serde_json::from_value(document).unwrap())),
        ..FitConfig::default()
    };
    let error = fit_with_optimizer(
        OptimizerKind::Rtr,
        &held_plan(),
        &population(),
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap_err();
    assert!(error.to_string().contains(HELD), "{error}");
    // A box that leaves zero out for the held effect.
    let mut config = self::config(OptimizerKind::Npag, &held_plan());
    let region = &mut config.support_distribution.as_mut().unwrap().region;
    (region.lower[1], region.upper[1]) = (0.1, 0.5);
    let error = mantra_fit::fit_support_distribution(
        &held_plan(),
        &population(),
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap_err();
    assert!(error.to_string().contains("held at zero"), "{error}");
}

/// The correlation of an effect of zero variance is undefined, and a model that reads one has no
/// form; its covariance is zero.
#[test]
fn a_read_of_the_held_cells_is_zero_or_refused() {
    let reads = |form: &str| {
        let plan = try_package(|model| {
            model["random_effects"][0]["covariance"] =
                json!([[0.055, 0.0, 0.01], [0.0, 0.0, 0.0], [0.01, 0.0, 0.075]]);
            model["individual_parameters"][2]["expression"] = json!({"op": "multiply", "args": [
            {"op": "fixed", "id": "Ka"},
            {"op": "exp", "arg": {"op": "add", "args": [
                {"op": "random_effect", "id": "ETA_KA"},
                {"op": "omega", "block": "IIV", "row": HELD, "col": "ETA_CL", "form": form}
            ]}}]});
        })?
        .compile()?;
        HeldZeroForm::of(&try_hold(&plan, &[HELD])?).map(|form| form.is_some())
    };
    assert!(reads("variance").unwrap());
    let error = reads("sd").unwrap_err().to_string();
    assert!(error.contains("requires a positive variance"), "{error}");
}

/// The uncertainty of such a fit is the hand-written model's: an effect held at zero has no
/// coordinate, and the report names the hold.
#[test]
fn the_uncertainty_is_that_of_the_model_without_the_effect() {
    let config = FitConfig::default();
    let policy = RuntimePolicy::default();
    let report = |package: &ModelPackage, plan: &ExecutableModelPlan| {
        let fit =
            fit_with_optimizer(OptimizerKind::Rtr, plan, &population(), &policy, &config).unwrap();
        mantra_fit::estimate_parameter_uncertainty(
            package,
            &fit,
            &population(),
            &policy,
            &mantra_fit::ParameterUncertaintyRequest::default(),
        )
        .unwrap()
    };
    let held = report(&held_package(), &held_plan());
    let plain_plan = plain_plan();
    let plain_package = {
        let mut package = held_package();
        package.scientific_model = plain_plan.model.clone();
        package
    };
    let plain = report(&plain_package, &plain_plan);
    assert_eq!(held.metric.parameters, plain.metric.parameters);
    for (a, b) in held.metric.values.iter().zip(&plain.metric.values) {
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= 1e-6 * y.abs().max(1.0), "{x} against {y}");
        }
    }
    assert_eq!(held.qualification.qualified, plain.qualification.qualified);
    assert!(held.held.is_some());
    assert!(held
        .diagnostics
        .iter()
        .any(|d| d.code == "random_effects_held_at_zero"));
}
