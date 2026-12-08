//! Grouped shrinkage priors under the posterior samplers (issue #379,
//! `docs/bayesian-covariate-search.md`): the non-centred target's gradient against central
//! differences over the coefficients' standardized slots and the hyperparameters, the map between
//! a state and its chart coordinates, both kernels as stages with the hyperparameters summarized
//! and in the draws artifact, the same bits at every thread count, and the refusal of every
//! reader that reports a point.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::population_prior::{PopulationPriorDocument, POPULATION_PRIOR_SCHEMA};
use mantra_fit::posterior_sampling::{
    PosteriorSampleResult, PosteriorSamplingPolicy, PosteriorTarget,
};
use mantra_fit::stage::fit_stage;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind, PopulationObjective};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};

const SAMPLERS: [OptimizerKind; 2] = [OptimizerKind::Nuts, OptimizerKind::MetropolisGibbs];

/// The covariate fixture with two real-domain coefficients: `CL exp(BETA_CL (WT/70 - 1) + ETA_CL)`
/// (mu-referenced, moved by the Gibbs sampler's mean block) and `V exp(BETA_V (WT/70 - 1))` (no
/// random effect, walked).
fn plan() -> ExecutableModelPlan {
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
        .compile()
        .unwrap()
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

fn prior(shrinkage: Value) -> PopulationPriorDocument {
    serde_json::from_value(
        json!({"schema_version": POPULATION_PRIOR_SCHEMA, "factors": [
            {"kind": "scalar", "parameter": "CL", "measure": "natural",
             "family": {"kind": "lognormal", "mu": 1.4, "sigma": 0.5}},
            {"kind": "scalar", "parameter": "V", "measure": "natural",
             "family": {"kind": "lognormal", "mu": 3.0, "sigma": 0.5}},
            {"kind": "scalar", "parameter": "SIGMA_ADD", "measure": "natural",
             "family": {"kind": "lognormal", "mu": -2.0, "sigma": 0.8}},
            {"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_CL"],
             "input": {"convention": "mode", "matrix": [[0.1]], "df": 5.0}},
            shrinkage
        ]}),
    )
    .unwrap()
}

const GROUPS: &str = r#"[{"id": "clearance", "parameters": ["BETA_CL"]},
                         {"id": "volume", "parameters": ["BETA_V"]}]"#;

fn groups() -> Value {
    serde_json::from_str(GROUPS).unwrap()
}

/// Every family and hyperprior shape: `(name, factor, hyperparameters)`.
fn priors() -> Vec<(&'static str, PopulationPriorDocument, usize)> {
    vec![
        (
            "horseshoe",
            prior(json!({"kind": "regularized_horseshoe", "groups": groups(),
                "units": {"BETA_CL": 2.0},
                "global": {"kind": "half_cauchy", "scale": 0.3},
                "local": {"kind": "half_cauchy", "scale": 1.0},
                "slab": {"kind": "student_t", "df": 3.0, "scale": 0.5}})),
            4,
        ),
        (
            "ridge",
            prior(json!({"kind": "regularized_horseshoe", "groups": groups(),
                "global": {"kind": "half_normal", "scale": 0.5},
                "local": {"kind": "fixed", "value": 1.0},
                "slab": {"kind": "fixed", "scale": 2.0}})),
            1,
        ),
        (
            "group lasso",
            prior(json!({"kind": "bayesian_group_lasso", "groups": groups(),
                "rate": {"kind": "gamma", "shape": 2.0, "rate": 0.5}})),
            3,
        ),
        (
            "group lasso, declared rate law",
            prior(json!({"kind": "bayesian_group_lasso", "groups": groups(),
                "rate": {"kind": "prior",
                         "distribution": {"kind": "lognormal", "mu": 0.5, "sigma": 0.5}}})),
            3,
        ),
    ]
}

fn state(target: &PosteriorTarget) -> Vec<f64> {
    let mut x = target.start().unwrap();
    for (i, value) in x.iter_mut().enumerate() {
        *value += 0.15 * math::sin(0.9 * i as f64 + 0.3);
    }
    x
}

/// Fails under: a pull-back that forgets a scale's dependence on a hyperparameter, the change of
/// variable's `-ln s`, a hyperparameter's own Jacobian, or a state read as chart coordinates.
#[test]
fn the_non_centred_gradient_is_the_derivative_of_the_potential() {
    let plan = plan();
    let population = population();
    let policy = RuntimePolicy::default();
    for (name, document, auxiliary) in priors() {
        let target = PosteriorTarget::new(&plan, &population, &policy, &document, "nuts").unwrap();
        assert_eq!(target.population_dimension(), 6, "{name}");
        assert_eq!(target.auxiliary_dimension(), auxiliary, "{name}");
        assert_eq!(
            target.dimension(),
            6 + population.subjects.len() + auxiliary,
            "{name}"
        );
        let x = state(&target);
        let with_gradient = target.potential_with_gradient(&x).unwrap();
        let value = target.potential(&x).unwrap();
        assert!(
            (with_gradient.parts.total() - value.total()).abs() <= 1e-10 * value.total().abs(),
            "{name}"
        );
        assert_eq!(with_gradient.parts.prior, value.prior, "{name}");
        assert_eq!(with_gradient.parts.jacobian, value.jacobian, "{name}");
        let h = 1e-5;
        for i in 0..x.len() {
            let at = |delta: f64| {
                let mut y = x.clone();
                y[i] += delta;
                target.potential(&y).unwrap().total()
            };
            let fd = (at(h) - at(-h)) / (2.0 * h);
            let exact = with_gradient.gradient[i];
            assert!(
                (fd - exact).abs() <= 2e-5 * (1.0 + exact.abs()),
                "{name}: coordinate {i}: finite difference {fd} against the gradient {exact}"
            );
        }
        // The same bits at every thread count.
        let bits = |threads: usize| {
            mantra_exec::scope(Some(threads), || {
                let g = target.potential_with_gradient(&x).unwrap();
                let mut bits: Vec<u64> = g.gradient.iter().map(|v| v.to_bits()).collect();
                bits.push(g.parts.total().to_bits());
                bits
            })
            .unwrap()
        };
        assert_eq!(bits(1), bits(8), "{name}");
    }
}

/// Fails under: a state whose coefficient slots are read as the coefficients, or a start that
/// does not standardize them.
#[test]
fn a_state_maps_to_its_chart_coordinates_and_back() {
    let plan = plan();
    let population = population();
    let policy = RuntimePolicy::default();
    let (_, document, _) = priors().remove(0);
    let target = PosteriorTarget::new(&plan, &population, &policy, &document, "nuts").unwrap();
    let start = target.start().unwrap();
    let chart = target.population_at(&start).unwrap();
    let labels = target.labels();
    let coefficient = |id: &str| labels.iter().position(|label| label == id).unwrap();
    // The package's coefficients, 0.2 each.
    for id in ["BETA_CL", "BETA_V"] {
        assert!((chart[coefficient(id)] - 0.2).abs() < 1e-14, "{id}");
        assert!((start[coefficient(id)] - 0.2).abs() > 1e-3, "{id}");
    }
    // BETA_CL's unit is 2: at one set of scales its standardized value is twice BETA_V's.
    let ratio = start[coefficient("BETA_CL")] / start[coefficient("BETA_V")];
    assert!((ratio - 2.0).abs() < 1e-12, "{ratio}");
    let again = target
        .state_at(&chart, target.auxiliary_at(&start))
        .unwrap();
    for (a, b) in again.iter().zip(&start) {
        assert!((a - b).abs() <= 1e-14 * b.abs().max(1.0));
    }
    assert_eq!(
        target.auxiliary_labels(),
        [
            "ln_tau",
            "ln_lambda[clearance]",
            "ln_lambda[volume]",
            "ln_slab_c2"
        ]
    );
}

fn config(document: PopulationPriorDocument) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::BayesianJointContinuous,
        population_prior: Some(Box::new(document)),
        posterior_sampling: Some(PosteriorSamplingPolicy {
            seed: 379,
            chains: 2,
            warmup: 30,
            draws: 20,
            ..PosteriorSamplingPolicy::default()
        }),
        ..FitConfig::default()
    }
}

fn sample(kernel: OptimizerKind, document: &PopulationPriorDocument) -> PosteriorSampleResult {
    let mut stage = fit_stage(
        "posterior",
        kernel,
        &plan(),
        &population(),
        &RuntimePolicy::default(),
        &config(document.clone()),
    )
    .unwrap();
    stage.posterior_sample_mut().unwrap().clone()
}

/// Fails under: hyperparameters left out of the summaries, the qualification rule or the draws;
/// draws whose `population` holds standardized coefficients; a Gibbs sweep that never moves the
/// hyperparameters; a result that depends on the thread count.
#[test]
fn both_samplers_carry_the_hyperparameters_through_their_draws() {
    for (name, document, auxiliary) in priors() {
        for kernel in SAMPLERS {
            let what = format!("{name} under {kernel:?}");
            let mut result = sample(kernel, &document);
            assert_eq!(result.auxiliary.len(), auxiliary, "{what}");
            assert_eq!(result.coordinates.len(), 6, "{what}");
            for summary in &result.auxiliary {
                assert_eq!(summary.draws, 40, "{what}: {}", summary.name);
                assert!(summary.sd > 0.0, "{what}: {} never moved", summary.name);
            }
            assert!(result.state.contains("hyperparameters"), "{what}");
            let header = result.draws_artifact.header.clone();
            assert_eq!(header.auxiliary.len(), auxiliary, "{what}");
            let draws = result.draws.clone().unwrap();
            // `population` is chart coordinates: applying a draw gives a plan whose coefficient is
            // the draw's, and the mean of the draws is the coordinate's summary.
            let k = header
                .parameters
                .iter()
                .position(|label| label == "BETA_V")
                .unwrap();
            let mean = draws.iter().map(|d| d.population[k]).sum::<f64>() / draws.len() as f64;
            assert!((mean - result.coordinates[k].mean).abs() < 1e-12, "{what}");
            assert!(
                draws.iter().all(|d| d.auxiliary.len() == auxiliary),
                "{what}"
            );
            let text = result.take_draws_ndjson().unwrap().unwrap();
            let first: Value = serde_json::from_str(text.lines().nth(1).unwrap()).unwrap();
            assert_eq!(first["auxiliary"].as_array().unwrap().len(), auxiliary);
        }
    }
    // Thread invariance, one family per kernel's distinct path.
    for (kernel, index) in [
        (OptimizerKind::Nuts, 0),
        (OptimizerKind::MetropolisGibbs, 0),
        (OptimizerKind::MetropolisGibbs, 3),
    ] {
        let (_, document, _) = priors().remove(index);
        let at = |threads: usize| {
            let policy = RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            };
            let mut stage = fit_stage(
                "posterior",
                kernel,
                &plan(),
                &population(),
                &policy,
                &config(document.clone()),
            )
            .unwrap();
            stage
                .posterior_sample_mut()
                .unwrap()
                .draws_artifact
                .sha256
                .clone()
        };
        let one = at(1);
        assert_eq!(one, at(2), "{kernel:?}");
        assert_eq!(one, at(8), "{kernel:?}");
    }
}

/// Fails under: the group LASSO's exact draws counted as walks, or the horseshoe's walks as
/// exact draws.
#[test]
fn the_gibbs_sampler_reports_how_it_moved_the_hyperparameters() {
    let all = priors();
    let counts = |index: usize| {
        let result = sample(OptimizerKind::MetropolisGibbs, &all[index].1);
        let value = serde_json::to_value(&result.chains).unwrap();
        let exact: u64 = value
            .as_array()
            .unwrap()
            .iter()
            .map(|chain| find(chain, "hyper_exact_draws"))
            .sum();
        let walked: u64 = value
            .as_array()
            .unwrap()
            .iter()
            .map(|chain| find(chain, "hyper_walk"))
            .sum();
        (exact, walked)
    };
    // Horseshoe: every hyperparameter walked.
    let (exact, walked) = counts(0);
    assert_eq!(exact, 0);
    assert!(walked > 0);
    // Conjugate group LASSO: exact only.
    let (exact, walked) = counts(2);
    assert!(exact > 0);
    assert_eq!(walked, 0);
    // A declared rate law: the scales exact, the rate walked.
    let (exact, walked) = counts(3);
    assert!(exact > 0);
    assert!(walked > 0);
}

/// The total of a count named `key` anywhere under `value` (a number, or a kernel's `proposed`).
fn find(value: &Value, key: &str) -> u64 {
    match value {
        Value::Object(map) => map
            .iter()
            .map(|(name, inner)| {
                if name == key {
                    inner
                        .as_u64()
                        .or_else(|| inner["proposed"].as_u64())
                        .unwrap_or(0)
                } else {
                    find(inner, key)
                }
            })
            .sum(),
        Value::Array(items) => items.iter().map(|item| find(item, key)).sum(),
        _ => 0,
    }
}

/// Fails under: a hierarchical factor read as a MAP term by any fitter.
#[test]
fn a_fit_that_reports_a_point_refuses_a_hierarchical_factor_by_name() {
    let plan = plan();
    let population = population();
    for (name, document, _) in priors() {
        let kind = if name.contains("lasso") {
            "bayesian_group_lasso"
        } else {
            "regularized_horseshoe"
        };
        for optimizer in [
            OptimizerKind::Rtr,
            OptimizerKind::Lbfgs,
            OptimizerKind::Fisher,
        ] {
            let config = FitConfig {
                population_prior: Some(Box::new(document.clone())),
                ..FitConfig::default()
            };
            let error = fit_with_optimizer(
                optimizer,
                &plan,
                &population,
                &RuntimePolicy::default(),
                &config,
            )
            .unwrap_err()
            .to_string();
            assert!(
                error.contains(kind) && error.contains("posterior sampler"),
                "{name} under {optimizer:?}: {error}"
            );
        }
    }
}

/// Fails under: a factor that accepts a coefficient it cannot shrink.
#[test]
fn a_shrinkage_factor_refuses_what_is_not_a_free_real_coefficient() {
    let plan = plan();
    let population = population();
    let policy = RuntimePolicy::default();
    let refusal = |shrinkage: Value| match serde_json::from_value::<PopulationPriorDocument>(
        json!({"schema_version": POPULATION_PRIOR_SCHEMA, "factors": [shrinkage]}),
    ) {
        Err(error) => error.to_string(),
        Ok(document) => match document.validate() {
            Err(error) => error.to_string(),
            Ok(()) => PosteriorTarget::new(&plan, &population, &policy, &document, "nuts")
                .unwrap_err()
                .to_string(),
        },
    };
    let horseshoe = |groups: Value| {
        json!({"kind": "regularized_horseshoe", "groups": groups,
            "global": {"kind": "half_cauchy", "scale": 0.3},
            "local": {"kind": "half_cauchy", "scale": 1.0},
            "slab": {"kind": "fixed", "scale": 1.0}})
    };
    // A positive-domain parameter is not a regression coefficient.
    let error = refusal(horseshoe(json!([{"id": "g", "parameters": ["CL"]}])));
    assert!(
        error.contains("`CL` is not a real-domain fixed effect"),
        "{error}"
    );
    // One coefficient in two groups.
    let error = refusal(horseshoe(json!([
        {"id": "a", "parameters": ["BETA_CL"]}, {"id": "b", "parameters": ["BETA_CL"]}])));
    assert!(error.contains("`BETA_CL` is in two groups"), "{error}");
    // A horseshoe applies no group weight.
    let error = refusal(horseshoe(
        json!([{"id": "g", "parameters": ["BETA_CL"], "weight": 2.0}]),
    ));
    assert!(error.contains("declares a weight"), "{error}");
    // A scale law is declared, never defaulted.
    let error = refusal(json!({"kind": "regularized_horseshoe",
        "groups": [{"id": "g", "parameters": ["BETA_CL"]}],
        "global": {"kind": "half_cauchy", "scale": 0.3},
        "slab": {"kind": "fixed", "scale": 1.0}}));
    assert!(error.contains("local"), "{error}");
}

/// A stage as bytes, without what a thread count is recorded in.
fn bytes(stage: &mantra_fit::stage::StageResult) -> String {
    fn strip(value: &mut Value) {
        match value {
            Value::Object(map) => {
                for key in ["execution", "lanes", "wall_seconds", "total_wall_seconds"] {
                    map.remove(key);
                }
                map.values_mut().for_each(strip);
            }
            Value::Array(items) => items.iter_mut().for_each(strip),
            _ => {}
        }
    }
    let mut value = serde_json::to_value(stage).unwrap();
    strip(&mut value);
    serde_json::to_string(&value).unwrap()
}

/// Fails under: a hyperparameter draw keyed by anything a thread count changes, a hyper step whose
/// state a checkpoint does not carry, or one resumed on another stream. Both samplers under a
/// horseshoe and a group LASSO: the same bytes (draws, hyperparameters, summaries, counts) at 1, 2
/// and 8 threads, and from a run interrupted and resumed from its checkpoints.
#[test]
fn the_hierarchical_samplers_are_the_same_at_every_thread_count_and_resumed() {
    let (plan, population) = (plan(), population());
    for (label, document, _) in priors().into_iter().filter(|(label, ..)| *label != "ridge") {
        for kernel in SAMPLERS {
            let run = |threads: usize| {
                let policy = RuntimePolicy {
                    num_threads: Some(threads),
                    ..RuntimePolicy::default()
                };
                fit_stage(
                    "posterior",
                    kernel,
                    &plan,
                    &population,
                    &policy,
                    &config(document.clone()),
                )
                .unwrap()
            };
            let plain = bytes(&run(1));
            assert!(plain.contains("\"auxiliary\""), "{label} {kernel:?}");
            for threads in [2, 8] {
                assert_eq!(
                    bytes(&run(threads)),
                    plain,
                    "{label} {kernel:?} {threads} threads"
                );
            }
            let root = std::env::temp_dir().join(format!(
                "mantra-shrinkage-resume-{}-{}-{}",
                kernel.name(),
                label.replace([' ', ','], "-"),
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&root);
            let checkpointed = |threads: usize| {
                let store = mantra_jobs::Checkpoint::new(&root, "request").unwrap();
                mantra_fit::checkpointing::Checkpointing::new(store, 10)
                    .unwrap()
                    .install(|| run(threads))
            };
            assert_eq!(
                bytes(&checkpointed(2)),
                plain,
                "{label} {kernel:?} checkpointed"
            );
            // 50 transitions per chain in segments of 10: every segment past the second removed.
            let mut removed = 0;
            let mut stack = vec![root.clone()];
            while let Some(dir) = stack.pop() {
                for entry in std::fs::read_dir(&dir).unwrap() {
                    let path = entry.unwrap().path();
                    if path.is_dir() {
                        stack.push(path);
                    } else if path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .and_then(|name| name.strip_prefix("segment-"))
                        .and_then(|rest| rest.strip_suffix(".json"))
                        .and_then(|k| k.parse::<usize>().ok())
                        .is_some_and(|k| k >= 2)
                    {
                        std::fs::remove_file(&path).unwrap();
                        removed += 1;
                    }
                }
            }
            assert_eq!(removed, 6, "{label} {kernel:?}");
            assert_eq!(bytes(&checkpointed(8)), plain, "{label} {kernel:?} resumed");
            let _ = std::fs::remove_dir_all(&root);
        }
    }
}
