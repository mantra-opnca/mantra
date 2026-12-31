//! Issue #308: the EM stages on a population mixture.
//!
//! The fixture is linear and Gaussian within a class: `y = A_i + B_i t + e`, with the typical slope
//! `B_ONE` in one class and `B_TWO + BETA x_i` in the other. Its marginal likelihood is a weighted
//! sum of two normal densities, written out here apart from every production path. The classes'
//! slopes lie three random-effect standard deviations apart, so some subjects are of either class.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::{
    fit_importance_em, fit_iterative_two_stage, fit_saem, fit_with_optimizer, FitConfig,
    ImportanceEmPolicy, IterativeTwoStagePolicy, OptimizerKind, PopulationObjective, SaemPolicy,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::math;
use serde_json::{json, Value};

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
use linear_gaussian::{root, Normals, LMM_MODEL, TIMES};

struct Subject {
    x: f64,
    y: Vec<f64>,
}

fn data(n: usize) -> (Vec<Subject>, SegmentedPopulation) {
    let mut z = Normals(3308);
    let (mut records, mut subjects) = (Vec::new(), Vec::new());
    for i in 0..n {
        let x = 0.5 * ((i % 5) as f64 - 2.0);
        let slope = if i % 5 < 2 || i % 7 == 0 {
            0.5
        } else {
            1.1 + 0.3 * x
        };
        let (a, b) = (10.0 + z.next(), slope + 0.2 * z.next());
        let id = format!("s{i:03}");
        let mut push = |mut record: Value| {
            record["subject"] = json!(id);
            record["order"] = Value::Null;
            record["source_row"] = json!(records.len());
            records.push(record);
        };
        push(json!({"time": 0.0, "kind": "covariate_value", "covariate": "X", "value": x}));
        let mut y = Vec::new();
        for &t in &TIMES {
            let value = a + b * t + 0.3 * z.next();
            y.push(value);
            push(json!({"time": t, "kind": "observation", "value": value}));
        }
        subjects.push(Subject { x, y });
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "X",
            "value": {"type": "numeric", "unit": "1", "lower": -10.0, "upper": 10.0},
            "missingness": {"policy": "forbidden"}}],
        "records": records});
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    (subjects, compile_event_document(&events.document).unwrap())
}

fn document(weights: Value) -> Value {
    let mut document: Value =
        serde_json::from_slice(&std::fs::read(root().join(LMM_MODEL)).unwrap()).unwrap();
    let model = &mut document["scientific_model"];
    let parameters = model["parameters"].as_array_mut().unwrap();
    parameters[1]["id"] = json!("B_ONE");
    parameters[1]["value"] = json!(0.3);
    let mut second = parameters[1].clone();
    second["id"] = json!("B_TWO");
    second["value"] = json!(1.4);
    let mut beta = second.clone();
    beta["id"] = json!("BETA");
    beta["value"] = json!(0.0);
    parameters.insert(2, second);
    parameters.insert(3, beta);
    model["population_mixture"] = json!({"id": "MIX",
        "classes": [{"id": "ONE"}, {"id": "TWO"}], "weights": weights});
    let covariate = json!({"op": "covariate", "id": "X"});
    model["individual_parameters"][1]["expression"] = json!({"op": "add", "args": [
        {"op": "mixture_condition", "mixture": "MIX", "equal_to": "ONE",
         "then": {"op": "fixed", "id": "B_ONE"},
         "otherwise": {"op": "add", "args": [{"op": "fixed", "id": "B_TWO"},
            {"op": "multiply", "args": [{"op": "fixed", "id": "BETA"}, covariate]}]}},
        {"op": "random_effect", "id": "ETA_B"}]});
    document
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn plan() -> ExecutableModelPlan {
    compile(&document(json!({"kind": "fit", "initial": [0.5, 0.5]})))
}

fn weights(model: &ScientificModel) -> Vec<f64> {
    let mixture = model.population_mixture.as_ref().unwrap();
    mixture.weights.values().to_vec()
}

/// Each subject's `ln w_k + ln p(y | k)` at `model`, written out as normal densities.
fn class_terms(model: &ScientificModel, subjects: &[Subject]) -> Vec<Vec<f64>> {
    let value = |id: &str| {
        let mut parameters = model.parameters.iter();
        parameters.find(|p| p.id.0 == id).unwrap().value
    };
    let omega = &model.random_effects[0].covariance;
    let s2 = value("SIGMA_ADD").powi(2);
    let n = TIMES.len();
    let density = |y: &[f64], slope: f64| -> f64 {
        let mut v = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                let (s, t) = (TIMES[i], TIMES[j]);
                v[i][j] = omega[0][0] + omega[0][1] * (s + t) + omega[1][1] * s * t;
            }
            v[i][i] += s2;
        }
        let mut r: Vec<f64> = (0..n)
            .map(|i| y[i] - value("A") - slope * TIMES[i])
            .collect();
        // Gaussian elimination: the pivots give the determinant, the reduced residual the form.
        let mut total = 0.0;
        for i in 0..n {
            let pivot = v[i][i];
            total -= 0.5 * (math::ln(2.0 * std::f64::consts::PI * pivot) + r[i] * r[i] / pivot);
            for j in i + 1..n {
                let factor = v[j][i] / pivot;
                let above = v[i].clone();
                for (entry, above) in v[j].iter_mut().zip(&above).skip(i) {
                    *entry -= factor * above;
                }
                r[j] -= factor * r[i];
            }
        }
        total
    };
    let w = weights(model);
    subjects
        .iter()
        .map(|subject| {
            let slopes = [value("B_ONE"), value("B_TWO") + value("BETA") * subject.x];
            (0..2)
                .map(|k| math::ln(w[k]) + density(&subject.y, slopes[k]))
                .collect()
        })
        .collect()
}

fn sum_exp(terms: &[f64]) -> f64 {
    let top = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let scaled: f64 = terms.iter().map(|t| math::exp(t - top)).sum();
    top + math::ln(scaled)
}

fn exact(model: &ScientificModel, subjects: &[Subject]) -> f64 {
    let terms = class_terms(model, subjects);
    -terms.iter().map(|terms| sum_exp(terms)).sum::<f64>()
}

fn policy(threads: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    }
}

fn two_stage(iterations: usize) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::IterativeTwoStageGaussian,
        iterative_two_stage: Some(IterativeTwoStagePolicy::default()),
        max_iterations: iterations,
        ..FitConfig::default()
    }
}

fn saem(burn_in: usize, accumulation: usize) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::StochasticApproximationEm,
        saem: Some(SaemPolicy {
            chains: 2,
            adaptation_iterations: burn_in / 2,
            burn_in_iterations: burn_in,
            accumulation_iterations: accumulation,
            ..SaemPolicy::default()
        }),
        ..FitConfig::default()
    }
}

fn importance_em(iterations: usize) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingEm,
        importance_em: Some(ImportanceEmPolicy::default()),
        max_iterations: iterations,
        ..FitConfig::default()
    }
}

/// `config` under the population prior `factors`.
fn under(factors: Value, config: FitConfig) -> FitConfig {
    let prior = serde_json::from_value(json!({
        "schema_version": "mantra.population-prior/v1alpha1", "factors": factors}));
    FitConfig {
        population_prior: Some(Box::new(prior.unwrap())),
        ..config
    }
}

fn marginal() -> FitConfig {
    FitConfig {
        max_iterations: 200,
        gradient_tolerance: 1e-7,
        ..FitConfig::default()
    }
}

fn optimum(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> ScientificModel {
    fit_with_optimizer(
        OptimizerKind::Rtr,
        plan,
        population,
        &policy(4),
        &marginal(),
    )
    .unwrap()
    .model
}

/// The two-stage stage's E-step is exact here, so its step is EM's: the exact optimum does not
/// move, and the stage reaches it from a start in which each class's slope is wrong. A closed form
/// that moved one mean for both classes, or weighted a subject once per class, has another fixed
/// point; class slopes left to the surrogate are nowhere near after these iterations.
#[test]
fn the_two_stage_stage_ends_at_the_exact_optimum() {
    let (subjects, population) = data(80);
    let plan = plan();
    let best = optimum(&plan, &population);
    let start = plan.with_model_values(best.clone()).unwrap();
    let moved = fit_iterative_two_stage(&start, &population, &policy(4), &two_stage(1)).unwrap();
    let change = moved.iterations[0].chart_change.expect("an iteration");
    assert!(change < 1e-4, "the optimum moved by {change}");
    let direct = exact(&best, &subjects);
    let value = moved.iterations[0].laplace_objective;
    assert!((value - direct).abs() < 1e-4 * direct, "{value} {direct}");
    let named: Vec<&str> = moved.iterations[0]
        .population_moves
        .iter()
        .map(|m| m.population.0.as_str())
        .collect();
    assert_eq!(named, ["A", "B_ONE", "B_TWO", "BETA"]);

    let fit = fit_iterative_two_stage(&plan, &population, &policy(4), &two_stage(60)).unwrap();
    let excess = exact(&fit.model, &subjects) - direct;
    assert!((-1e-3..0.05).contains(&excess), "it ends {excess} above");
}

/// Issue #494: under a Dirichlet on the class weights the weights' step is the posterior's, its
/// maximizer in closed form at the exact class probabilities, and the MAP estimate `rtr` finds is
/// the step's fixed point. A step that left the prior out moves from there, and gives the mean
/// probability.
#[test]
fn a_dirichlet_on_the_class_weights_moves_them_as_the_marginal_fit_does() {
    let (subjects, population) = data(40);
    let plan = plan();
    let factors = json!([{"kind": "dirichlet", "concentration": {"ONE": 9.0, "TWO": 4.0}}]);
    let terms = class_terms(&plan.model, &subjects);
    let count: f64 = (terms.iter())
        .map(|terms| math::exp(terms[0] - sum_exp(terms)))
        .sum();
    let step = under(factors.clone(), two_stage(1));
    let fit = fit_iterative_two_stage(&plan, &population, &policy(1), &step).unwrap();
    let (found, expected) = (weights(&fit.model)[0], (count + 8.0) / (40.0 + 11.0));
    assert!((found - expected).abs() < 1e-5, "{found} {expected}");

    let config = under(factors, marginal());
    let map = fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy(4), &config);
    let at = plan.with_model_values(map.unwrap().model).unwrap();
    let change = |config: &FitConfig| {
        let moved = fit_iterative_two_stage(&at, &population, &policy(4), config).unwrap();
        moved.iterations[0].chart_change.expect("an iteration")
    };
    let moved = change(&step);
    assert!(moved < 1e-4, "the posterior mode moved by {moved}");
    assert!(change(&two_stage(1)) > 1e-2);
    // Every draw stage takes the same step.
    let (_, population) = data(12);
    for config in [saem(2, 2), importance_em(1)] {
        let config = under(
            json!([{"kind": "dirichlet",
            "concentration": {"ONE": 1e7, "TWO": 1e7}}]),
            config,
        );
        let model = match config.saem {
            Some(_) => {
                fit_saem(&plan, &population, &policy(4), &config)
                    .unwrap()
                    .model
            }
            None => {
                fit_importance_em(&plan, &population, &policy(4), &config)
                    .unwrap()
                    .model
            }
        };
        assert!(
            (weights(&model)[0] - 0.5).abs() < 1e-5,
            "{:?}",
            weights(&model)
        );
    }
}

/// The class weights' update is the mean of the subjects' posterior probabilities, by the exact
/// densities at the iterate; declared weights stay where they are.
#[test]
fn the_class_weights_move_to_the_mean_posterior_probability() {
    let (subjects, population) = data(40);
    let plan = plan();
    let terms = class_terms(&plan.model, &subjects);
    let expected: f64 = terms
        .iter()
        .map(|terms| math::exp(terms[0] - sum_exp(terms)))
        .sum::<f64>()
        / subjects.len() as f64;
    let fit = fit_iterative_two_stage(&plan, &population, &policy(1), &two_stage(1)).unwrap();
    let found = weights(&fit.model);
    assert!((found[0] - expected).abs() < 1e-5, "{found:?} {expected}");
    assert!((found[0] + found[1] - 1.0).abs() < 1e-14);

    let held = compile(&document(json!({"kind": "fixed", "values": [0.4, 0.6]})));
    let fit = fit_iterative_two_stage(&held, &population, &policy(1), &two_stage(2)).unwrap();
    assert_eq!(weights(&fit.model), [0.4, 0.6]);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_draw_stages_reach_the_exact_optimum() {
    let (subjects, population) = data(80);
    let plan = plan();
    let direct = exact(&optimum(&plan, &population), &subjects);
    let fit = fit_saem(&plan, &population, &policy(8), &saem(150, 300)).unwrap();
    let excess = exact(&fit.model, &subjects) - direct;
    eprintln!("SAEM {excess} {:?}", fit.stop);
    assert!((-1e-3..0.2).contains(&excess), "SAEM ends {excess} above");
    let fit = fit_importance_em(&plan, &population, &policy(8), &importance_em(60)).unwrap();
    let excess = exact(&fit.model, &subjects) - direct;
    eprintln!("importance EM {excess} {:?}", fit.stop);
    assert!((-1e-3..0.2).contains(&excess), "it ends {excess} above");
}

#[test]
fn a_mixture_stage_is_the_same_at_any_thread_count() {
    let (_, population) = data(9);
    let plan = plan();
    let run = |threads: usize| {
        let policy = policy(threads);
        let stages = [
            fit_iterative_two_stage(&plan, &population, &policy, &two_stage(3))
                .unwrap()
                .model,
            fit_saem(&plan, &population, &policy, &saem(4, 4))
                .unwrap()
                .model,
            fit_importance_em(&plan, &population, &policy, &importance_em(2))
                .unwrap()
                .model,
        ];
        stages.map(|model| serde_json::to_string(&model).unwrap())
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(8));
}

/// One Omega update cannot serve a class with a covariance of its own.
#[test]
fn a_class_covariance_is_refused_by_name() {
    let mut document = document(json!({"kind": "fixed", "values": [0.4, 0.6]}));
    document["scientific_model"]["population_mixture"]["classes"][1]
        ["random_effect_covariance_overrides"] = json!({"IIV": [[2.0, 0.0], [0.0, 0.1]]});
    let plan = compile(&document);
    let (_, population) = data(5);
    let policy = policy(1);
    let refusals = [
        fit_iterative_two_stage(&plan, &population, &policy, &two_stage(1)).map(|_| ()),
        fit_saem(&plan, &population, &policy, &saem(2, 2)).map(|_| ()),
        fit_importance_em(&plan, &population, &policy, &importance_em(1)).map(|_| ()),
    ];
    for refusal in refusals {
        let message = refusal.unwrap_err().to_string();
        assert!(
            message.contains("mixture class TWO has a covariance of its own"),
            "{message}"
        );
    }
}
