//! Issue #494: the stages that draw, sample, support or bound the random effects on a plan with
//! process noise, each held to the exact law of the records.
//!
//! The amount follows `dX = -K X dt + SW dW` from a dose at time zero and is observed with
//! independent noise `SE`, with one random effect on `K`. Given the effect a subject's records are
//! one Gaussian vector with mean `D exp(-K t)` and covariance
//! `SW^2 / (2 K) (exp(-K |t - s|) - exp(-K (t + s))) + SE^2 [t = s]`, written out here from the
//! process's own covariance function: no filter, no record conditioned on the one before it. The
//! marginal over the effect is `record_families`' fixed Simpson rule.

#[path = "support/draw_families.rs"]
mod draw_families;
#[path = "support/record_families.rs"]
mod record_families;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::population_prior::{PopulationPriorDocument, POPULATION_PRIOR_SCHEMA};
use mantra_fit::posterior_sampling::PosteriorTarget;
use mantra_fit::{
    evaluate_importance_sampling, fit_importance_em, fit_iterative_two_stage, fit_saem,
    fit_support_distribution, fit_variational, FitConfig, ImportanceEmPolicy,
    IterativeTwoStagePolicy, PopulationObjective, SaemPolicy, VariationalPolicy,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::math::{exp, ln, log_sum_exp, sin};
use record_families::{shifted_expectation, Stream};
use serde_json::json;

const DOSE: f64 = 100.0;
const TIMES: [f64; 8] = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 18.0];

/// `K`, `SW`, `SE` and the variance of `ETA_K`.
#[derive(Debug, Clone, Copy)]
struct Point {
    k: f64,
    sw: f64,
    se: f64,
    omega: f64,
}

const TRUTH: Point = Point {
    k: 0.15,
    sw: 4.0,
    se: 2.0,
    omega: 0.09,
};
const START: Point = Point {
    k: 0.19,
    sw: 3.0,
    se: 2.6,
    omega: 0.05,
};

impl Point {
    fn chart(&self) -> Vec<f64> {
        vec![ln(self.k), ln(self.sw), ln(self.se), 0.5 * ln(self.omega)]
    }

    fn at(x: &[f64]) -> Self {
        Self {
            k: exp(x[0]),
            sw: exp(x[1]),
            se: exp(x[2]),
            omega: exp(2.0 * x[3]),
        }
    }

    fn of(model: &ScientificModel) -> Self {
        let value = |id: &str| {
            let parameter = model.parameters.iter().find(|p| p.id.0 == id);
            parameter.unwrap().value
        };
        Self {
            k: value("K"),
            sw: value("SW"),
            se: value("SE"),
            omega: model.random_effects[0].covariance[0][0],
        }
    }

    fn plan(&self) -> ExecutableModelPlan {
        self.plan_eliminating(json!({"op": "state", "id": "Central"}))
    }

    /// The same model, `eliminated` in the amount's place in its drift.
    fn plan_eliminating(&self, eliminated: serde_json::Value) -> ExecutableModelPlan {
        let positive = |id: &str, value: f64, role: &str| {
            json!({"id": id, "value": value, "unit": {"symbol": "1"},
                "domain": "positive", "role": role})
        };
        let times = |a, b| json!({"op": "multiply", "args": [a, b]});
        let individual = |id: &str| json!({"op": "individual", "id": id});
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "process-noise-stages",
                "parameters": [
                    positive("K", self.k, "structural"),
                    positive("SW", self.sw, "structural"),
                    positive("SE", self.se, "residual"),
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_K"], "covariance": [[self.omega]]}],
                "individual_parameters": [
                    {"id": "K_i", "unit": {"symbol": "1"}, "expression": times(
                        json!({"op": "fixed", "id": "K"}),
                        json!({"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}))},
                    {"id": "SW_i", "unit": {"symbol": "1"},
                        "expression": {"op": "fixed", "id": "SW"}},
                ],
                "components": [{
                    "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                    "derivatives": [{"op": "negate",
                        "arg": times(individual("K_i"), eliminated)}],
                    "dosing": {"mode": "routes",
                        "extravascular": {"kind": "direct", "compartment": "Central"}},
                    "process_noise": {"drivers": ["w"],
                        "diffusion": {"Central": {"w": individual("SW_i")}}},
                }],
                "endpoints": [{"id": "DV", "component": "PK",
                    "prediction": {"compartment": {"id": "Central"}},
                    "likelihood": {"kind": "additive_normal", "sigma_add": "SE"}}],
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {},
        });
        load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    /// Mean and lower Cholesky factor of a subject's records given its effect.
    fn law(&self, eta: f64) -> (Vec<f64>, Vec<Vec<f64>>) {
        let k = self.k * exp(eta);
        let mean = TIMES.iter().map(|t| DOSE * exp(-k * t)).collect();
        let n = TIMES.len();
        let mut lower = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..=i {
                let (t, s) = (TIMES[i], TIMES[j]);
                let mut value =
                    self.sw * self.sw / (2.0 * k) * (exp(-k * (t - s)) - exp(-k * (t + s)));
                if i == j {
                    value += self.se * self.se;
                }
                value -= (lower[i][..j].iter().zip(&lower[j][..j]))
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
                lower[i][j] = if i == j {
                    value.sqrt()
                } else {
                    value / lower[j][j]
                };
            }
        }
        (mean, lower)
    }

    /// `-ln p(y | eta)`.
    fn data_nll(&self, values: &[f64], eta: f64) -> f64 {
        let (mean, lower) = self.law(eta);
        let mut whitened: Vec<f64> = Vec::new();
        let mut total = 0.0;
        for i in 0..values.len() {
            let explained: f64 = whitened.iter().zip(&lower[i]).map(|(z, l)| z * l).sum();
            let z = (values[i] - mean[i] - explained) / lower[i][i];
            total += 0.5 * z * z + ln(lower[i][i]) + 0.5 * ln(2.0 * std::f64::consts::PI);
            whitened.push(z);
        }
        total
    }

    fn population_nll(&self, reference: &[Vec<f64>]) -> f64 {
        reference
            .iter()
            .map(|values| {
                let (baseline, mass) = shifted_expectation(
                    &|eta: f64| self.data_nll(values, eta),
                    self.omega.sqrt(),
                    &|_| 1.0,
                );
                baseline - ln(mass)
            })
            .sum()
    }
}

/// `subjects` drawn at the truth, and each one's values.
fn simulate(subjects: usize) -> (SegmentedPopulation, Vec<Vec<f64>>) {
    let mut stream = Stream(494);
    let (mut records, mut reference) = (Vec::new(), Vec::new());
    for i in 0..subjects {
        let subject = format!("s{i:03}");
        let (mean, lower) = TRUTH.law(TRUTH.omega.sqrt() * stream.normal());
        let z: Vec<f64> = TIMES.iter().map(|_| stream.normal()).collect();
        let values: Vec<f64> = mean
            .iter()
            .zip(&lower)
            .map(|(m, row)| m + row.iter().zip(&z).map(|(l, z)| l * z).sum::<f64>())
            .collect();
        records.push(
            json!({"subject": subject, "time": 0.0, "source_row": records.len(),
            "kind": "dose", "administration": "extravascular", "amount": DOSE}),
        );
        for (time, value) in TIMES.iter().zip(&values) {
            records.push(
                json!({"subject": subject, "time": time, "source_row": records.len(),
                "kind": "observation", "value": value}),
            );
        }
        reference.push(values);
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    (compile_event_document(&events.document).unwrap(), reference)
}

fn close(what: &str, found: f64, exact: f64, tolerance: f64) {
    assert!(
        (found - exact).abs() < tolerance * exact.abs().max(1.0),
        "{what}: {found} against {exact}"
    );
}

#[test]
fn the_observation_term_is_the_written_out_law() {
    let (population, reference) = simulate(4);
    let plan = START.plan();
    let solver = RuntimePolicy::default().generic_ode_solver;
    for (subject, values) in population.subjects.iter().zip(&reference) {
        for eta in [-0.7, 0.0, 0.4, 1.1] {
            let found = mantra_engine::observation_nll_at_eta(&plan, subject, &[eta], solver);
            close("term", found.unwrap(), START.data_nll(values, eta), 1e-9);
        }
    }
}

/// `nuts` and `metropolis-gibbs` read one target: its value is the written-out density and its
/// gradient the value's own difference.
#[test]
fn a_samplers_target_is_the_written_out_law() {
    let (population, reference) = simulate(5);
    let scalar = |id: &str| {
        json!({"kind": "scalar", "parameter": id, "measure": "chart", "chart": "log_positive",
            "family": {"kind": "normal", "mean": 0.0, "dispersion": {"sd": 2.0}}})
    };
    let prior: PopulationPriorDocument = serde_json::from_value(json!({
        "schema_version": POPULATION_PRIOR_SCHEMA,
        "factors": [scalar("K"), scalar("SW"), scalar("SE"),
            {"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_K"],
             "input": {"convention": "mode", "matrix": [[0.08]], "df": 6.0}}],
    }))
    .unwrap();
    let (plan, policy) = (START.plan(), RuntimePolicy::default());
    for kernel in ["nuts", "metropolis-gibbs"] {
        let target = PosteriorTarget::new(&plan, &population, &policy, &prior, kernel).unwrap();
        let p = target.population_dimension();
        let mut state = target.start().unwrap();
        for (i, x) in state.iter_mut().enumerate() {
            *x += 0.2 * sin(0.9 * i as f64 + 0.3);
        }
        let point = Point::of(&target.plan_at(&state).unwrap().model);
        let exact: f64 = reference
            .iter()
            .enumerate()
            .map(|(i, values)| point.data_nll(values, point.omega.sqrt() * state[p + i]))
            .sum();
        let found = target.potential_with_gradient(&state).unwrap();
        close(kernel, found.parts.likelihood, exact, 1e-9);
        for (i, gradient) in found.gradient.iter().enumerate() {
            let at = |delta: f64| {
                let mut moved = state.clone();
                moved[i] += delta;
                target.potential(&moved).unwrap().total()
            };
            let difference = (at(1e-5) - at(-1e-5)) / 2e-5;
            assert!(
                (gradient - difference).abs() < 1e-5 * (1.0 + gradient.abs()),
                "{kernel} coordinate {i}: {gradient} against {difference}"
            );
        }
    }
}

#[test]
fn a_support_distributions_likelihood_is_the_written_out_law() {
    let (population, reference) = simulate(12);
    let config = FitConfig {
        population_objective: PopulationObjective::DiscreteMixingContinuous,
        support_distribution: Some(
            serde_json::from_value(json!({
                "box": {"lower": [-1.2], "upper": [1.2]}, "initial_points": 32,
            }))
            .unwrap(),
        ),
        ..FitConfig::default()
    };
    let policy = RuntimePolicy::default();
    let found = fit_support_distribution(&TRUTH.plan(), &population, &policy, &config).unwrap();
    let point = Point::of(&found.model);
    for (subject, values) in found.subjects.iter().zip(&reference) {
        let terms: Vec<f64> = found
            .support
            .iter()
            .map(|s| ln(s.weight) - point.data_nll(values, s.eta[0]))
            .collect();
        close(
            &subject.subject.to_string(),
            subject.log_density,
            log_sum_exp(&terms),
            1e-8,
        );
    }
}

/// A bound is above the exact negative log marginal likelihood at its own point, and close to it
/// where the posteriors are nearly Gaussian; the importance estimate is that likelihood within its
/// error.
#[test]
fn the_bound_and_the_importance_estimate_sit_at_the_exact_marginal() {
    let (population, reference) = simulate(24);
    let (plan, policy) = (START.plan(), RuntimePolicy::default());
    let bound = fit_variational(
        &plan,
        &population,
        &policy,
        &FitConfig {
            population_objective: PopulationObjective::GaussianVariationalBound,
            variational: Some(VariationalPolicy {
                iterations: 40,
                ..VariationalPolicy::default()
            }),
            ..FitConfig::default()
        },
    )
    .unwrap();
    let exact = Point::of(&bound.model).population_nll(&reference);
    let gap = bound.objective.unwrap() - exact;
    let error = bound.objective_standard_error.unwrap();
    println!("bound: gap {gap:.4} (se {error:.4})");
    assert!(gap > -4.0 * error && gap < 0.05 * 24.0 + 4.0 * error);

    let estimate = evaluate_importance_sampling(
        &plan,
        &population,
        &policy,
        &FitConfig {
            population_objective: PopulationObjective::ImportanceSamplingContinuous,
            ..FitConfig::default()
        },
    )
    .unwrap();
    let exact = START.population_nll(&reference);
    assert_eq!(estimate.failed_draws, 0);
    let (found, error) = (estimate.objective, estimate.standard_error);
    println!("importance: {found:.4} against {exact:.4} (se {error:.4})");
    assert!((found - exact).abs() < 4.0 * error + 1e-6 && error < 0.2);
}

/// One two-stage iteration against the step written out: `ln K` moves by the mean of the
/// subjects' modes, and Omega becomes the modes' spread with their curvatures' inverses.
#[test]
fn one_two_stage_iteration_is_the_written_out_step() {
    let (population, reference) = simulate(24);
    let config = FitConfig {
        population_objective: PopulationObjective::IterativeTwoStageGaussian,
        iterative_two_stage: Some(IterativeTwoStagePolicy {
            conditional_maximization_steps: 60,
            ..IterativeTwoStagePolicy::default()
        }),
        max_iterations: 1,
        ..FitConfig::default()
    };
    let policy = RuntimePolicy {
        eta_tolerance: 1e-9,
        ..RuntimePolicy::default()
    };
    let found = fit_iterative_two_stage(&START.plan(), &population, &policy, &config).unwrap();
    assert!(found.iterations[0].accepted, "{:?}", found.iterations[0]);
    let curvature = |f: &dyn Fn(f64) -> f64, x: f64| {
        let h = 1e-3;
        (-f(x + 2.0 * h) + 16.0 * f(x + h) - 30.0 * f(x) + 16.0 * f(x - h) - f(x - 2.0 * h))
            / (12.0 * h * h)
    };
    let gaussians: Vec<(f64, f64)> = reference
        .iter()
        .map(|values| {
            let joint = |eta: f64| START.data_nll(values, eta) + 0.5 * eta * eta / START.omega;
            let mut mode = (-200..=200)
                .map(|i| f64::from(i) * 0.01)
                .min_by(|a, b| joint(*a).total_cmp(&joint(*b)))
                .unwrap();
            for _ in 0..6 {
                let h = 1e-4;
                let slope = (joint(mode + h) - joint(mode - h)) / (2.0 * h);
                mode -= slope / curvature(&joint, mode);
            }
            (mode, 1.0 / curvature(&joint, mode))
        })
        .collect();
    let n = gaussians.len() as f64;
    let mean = gaussians.iter().map(|g| g.0).sum::<f64>() / n;
    let variance = gaussians
        .iter()
        .map(|g| (g.0 - mean) * (g.0 - mean) + g.1)
        .sum::<f64>()
        / n;
    let point = Point::of(&found.model);
    let moved = ln(point.k / START.k);
    assert!(
        (moved - mean).abs() < 1e-5,
        "ln K moved {moved}, not {mean}"
    );
    assert!(
        (point.omega / variance - 1.0).abs() < 1e-5,
        "{} against {variance}",
        point.omega
    );
}

/// SAEM's and importance EM's estimates against the exact marginal's maximum, in its standard
/// errors.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_stages_over_draws_reach_the_exact_estimate() {
    let policy = RuntimePolicy::default();
    let (population, reference) = simulate(60);
    let exact = draw_families::reference_search(
        "process noise",
        &|x: &[f64]| Point::at(x).population_nll(&reference),
        START.chart(),
    );
    let check = |stage: &str, model: &ScientificModel| {
        let distances: Vec<f64> = Point::of(model)
            .chart()
            .iter()
            .zip(&exact.chart)
            .zip(&exact.standard_errors)
            .map(|((x, e), se)| (x - e) / se)
            .collect();
        let rms = (distances.iter().map(|d| d * d).sum::<f64>() / distances.len() as f64).sqrt();
        println!("{stage}: rms {rms:.3} of {distances:.3?}");
        rms < 0.35
    };
    let saem = fit_saem(
        &START.plan(),
        &population,
        &policy,
        &FitConfig {
            population_objective: PopulationObjective::StochasticApproximationEm,
            saem: Some(SaemPolicy {
                seed: 1,
                chains: 2,
                adaptation_iterations: 30,
                burn_in_iterations: 60,
                accumulation_iterations: 80,
                retained_iterations: 80,
                ..SaemPolicy::default()
            }),
            ..FitConfig::default()
        },
    )
    .unwrap();
    let by_saem = check("SAEM", &saem.model);
    let importance = fit_importance_em(
        &START.plan(),
        &population,
        &policy,
        &FitConfig {
            population_objective: PopulationObjective::ImportanceSamplingEm,
            importance_em: Some(ImportanceEmPolicy::default()),
            ..FitConfig::default()
        },
    )
    .unwrap();
    assert!(importance.failures.is_empty());
    let by_importance = check("importance EM", &importance.model);
    assert!(by_saem && by_importance, "see the distances above");
}

/// A saturable drift has no exact Kalman law. Every stage says so before it takes a step: none
/// counts the refusal as a failed draw, proposal or support point and carries on.
#[test]
fn a_drift_with_no_exact_law_is_refused_by_every_stage() {
    let (population, _) = simulate(4);
    let amount = json!({"op": "state", "id": "Central"});
    let plan = TRUTH.plan_eliminating(json!({"op": "divide", "numerator": amount,
        "denominator": {"op": "add", "args": [{"op": "constant", "value": 1.0},
            {"op": "divide", "numerator": amount, "denominator": {"op": "constant", "value": 50.0}}]}}));
    let policy = RuntimePolicy::default();
    let config = |population_objective| FitConfig {
        population_objective,
        ..FitConfig::default()
    };
    let refused = |stage: &str, error: Option<String>| {
        let error = error.unwrap_or_else(|| panic!("{stage} ran"));
        println!("{stage}: {error}");
        assert!(
            error.contains("needs the exact Kalman innovation law"),
            "{stage}: {error}"
        );
    };
    macro_rules! refused {
        ($stage:ident, $objective:ident $(, $field:ident: $value:expr)?) => {{
            let config = FitConfig {
                $($field: $value,)?
                ..config(PopulationObjective::$objective)
            };
            refused(
                stringify!($stage),
                $stage(&plan, &population, &policy, &config)
                    .err()
                    .map(|e| e.to_string()),
            );
        }};
    }
    refused!(fit_iterative_two_stage, IterativeTwoStageGaussian);
    refused!(fit_saem, StochasticApproximationEm);
    refused!(fit_importance_em, ImportanceSamplingEm);
    refused!(evaluate_importance_sampling, ImportanceSamplingContinuous);
    refused!(fit_variational, GaussianVariationalBound,
        variational: Some(VariationalPolicy::default()));
    refused!(fit_support_distribution, DiscreteMixingContinuous,
        support_distribution: Some(serde_json::from_value(json!({
            "box": {"lower": [-1.2], "upper": [1.2]}, "initial_points": 8,
        })).unwrap()));
    let scalar = |id: &str| {
        json!({"kind": "scalar", "parameter": id, "measure": "chart", "chart": "log_positive",
            "family": {"kind": "normal", "mean": 0.0, "dispersion": {"sd": 2.0}}})
    };
    let prior: PopulationPriorDocument = serde_json::from_value(json!({
        "schema_version": POPULATION_PRIOR_SCHEMA,
        "factors": [scalar("K"), scalar("SW"), scalar("SE"),
            {"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_K"],
             "input": {"convention": "mode", "matrix": [[0.08]], "df": 6.0}}],
    }))
    .unwrap();
    for kernel in ["nuts", "metropolis-gibbs"] {
        let error = PosteriorTarget::new(&plan, &population, &policy, &prior, kernel)
            .and_then(|target| target.potential_with_gradient(&target.start()?).map(|_| ()))
            .err()
            .map(|e| e.to_string());
        refused(kernel, error);
    }
}
