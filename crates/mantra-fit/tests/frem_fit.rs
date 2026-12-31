//! Issue #212: fitting a FREM plan.
//!
//! A linear-Gaussian FREM, where `LaplaceContinuous` is the exact joint likelihood: the default
//! `Rtr` fit converges, and its objective at the fitted point is `mantra-reference`'s dense
//! elimination of the stacked `(y, z_O)` vector there. Then every optimizer the FREM block's
//! metric is assembled for gives the same fit with the covariate's Gaussian coordinate written
//! in units `3.2e7` times smaller (age declared in seconds instead of years, the events recording
//! years): a density is per recorded unit, so the optimum objective is the same number, and the
//! FREM block's estimates are the year fit's mapped by the scale.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::covariates::bind_series_backed_covariates;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_reference::frem::{
    reference_frem_subject_loglik, ReferenceCovariateTransform, ReferenceFremSubject,
};
use serde_json::{json, Value};

const DOSE: f64 = 10.0;
const TIMES: [(f64, usize); 4] = [(1.0, 0), (3.0, 0), (2.0, 1), (6.0, 1)];
const SECONDS_PER_YEAR: f64 = 31_557_600.0;

/// `(eta1, eta2, z_wt, z_age)` with `z_age` in years.
const OMEGA: [[f64; 4]; 4] = [
    [0.30, 0.12, 0.06, -1.1],
    [0.12, 0.20, 0.02, 0.4],
    [0.06, 0.02, 0.05, 0.5],
    [-1.1, 0.4, 0.5, 90.0],
];

fn model(age_unit: &str, age_scale: f64) -> Value {
    // The age coordinate in `age_unit`: its row and column of the joint block, and its mean,
    // scaled by `age_scale` (`age_unit` per year).
    let scale = [1.0, 1.0, 1.0, age_scale];
    let covariance: Vec<Vec<f64>> = (0..4)
        .map(|i| {
            (0..4)
                .map(|j| 0.8 * OMEGA[i][j] * scale[i] * scale[j])
                .collect()
        })
        .collect();
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "frem-linear",
            "parameters": [
                {"id": "R1", "value": 0.6, "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "R2", "value": -0.3, "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "SIG1", "value": 0.7, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"},
                {"id": "SIG2", "value": 0.5, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"},
                {"id": "MU_WT", "value": 0.0, "unit": {"symbol": "1"}, "domain": "real", "role": "covariate_mean"},
                {"id": "MU_AGE", "value": 0.0, "unit": {"symbol": age_unit}, "domain": "real", "role": "covariate_mean"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA1", "ETA2", "Z_WT", "Z_AGE"], "covariance": covariance}
            ],
            "individual_parameters": [
                {"id": "r1_i", "unit": {"symbol": "1"}, "expression": {"op": "add", "args": [
                    {"op": "fixed", "id": "R1"}, {"op": "random_effect", "id": "ETA1"}]}},
                {"id": "r2_i", "unit": {"symbol": "1"}, "expression": {"op": "add", "args": [
                    {"op": "fixed", "id": "R2"}, {"op": "random_effect", "id": "ETA2"}]}}
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Central", "Periph"],
                "derivatives": [{"op": "individual", "id": "r1_i"}, {"op": "individual", "id": "r2_i"}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}
            }],
            "endpoints": [
                {"id": "DV1", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIG1"}},
                {"id": "DV2", "component": "PK", "prediction": {"compartment": {"id": "Periph"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIG2"}}
            ],
            "frem": {"covariates": [
                {"effect": "Z_WT", "covariate": "WT", "transform": {"kind": "log", "reference": 70.0},
                 "unit": {"symbol": "kg"}, "mean": "MU_WT"},
                {"effect": "Z_AGE", "covariate": "AGE",
                 "transform": {"kind": "identity", "reference": 40.0 * age_scale},
                 "unit": {"symbol": age_unit}, "mean": "MU_AGE"}
            ]}
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (a, b) = (self.uniform().max(1e-300), self.uniform());
        (-2.0 * mantra_types::math::ln(a)).sqrt()
            * mantra_types::math::cos(2.0 * std::f64::consts::PI * b)
    }
}

struct Subject {
    observations: Vec<(f64, usize, f64)>,
    covariates: [Option<f64>; 2],
}

/// Subjects drawn from the joint model (`R1 = 0.8`, `R2 = -0.4`, `SIG = 0.9, 0.6`,
/// `mu = (0.05, 3)` years), a fifth of each covariate missing completely at random.
fn subjects(count: usize) -> Vec<Subject> {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let lower =
        mantra_model::cholesky(&OMEGA.iter().map(|r| r.to_vec()).collect::<Vec<_>>()).unwrap();
    (0..count)
        .map(|_| {
            let u: Vec<f64> = (0..4).map(|_| rng.normal()).collect();
            let x: Vec<f64> = (0..4)
                .map(|i| (0..=i).map(|j| lower[i][j] * u[j]).sum())
                .collect();
            let observations = TIMES
                .iter()
                .map(|&(t, e)| {
                    let mean = if e == 0 {
                        DOSE + (0.8 + x[0]) * t
                    } else {
                        (-0.4 + x[1]) * t
                    };
                    let sd = [0.9, 0.6][e];
                    (t, e, mean + sd * rng.normal())
                })
                .collect();
            let wt = 70.0 * mantra_types::math::exp(0.05 + x[2]);
            let age = 40.0 + 3.0 + x[3];
            let mut covariates = [Some(wt), Some(age)];
            for value in &mut covariates {
                if rng.uniform() < 0.2 {
                    *value = None;
                }
            }
            Subject {
                observations,
                covariates,
            }
        })
        .collect()
}

fn events(subjects: &[Subject]) -> Value {
    let mut records = Vec::new();
    for (index, subject) in subjects.iter().enumerate() {
        let name = format!("s{index:03}");
        let mut row = 0;
        for (id, value) in [
            ("WT", subject.covariates[0]),
            ("AGE", subject.covariates[1]),
        ] {
            let mut record = json!({"subject": name, "time": 0.0, "order": null,
                "source_row": row, "kind": "covariate_value", "covariate": id});
            match value {
                Some(value) => record["value"] = json!(value),
                None => record["missing"] = json!("not_recorded"),
            }
            records.push(record);
            row += 1;
        }
        records.push(
            json!({"subject": name, "time": 0.0, "order": null, "source_row": row,
            "kind": "dose", "administration": "iv", "amount": DOSE}),
        );
        row += 1;
        for &(time, endpoint, value) in &subject.observations {
            let endpoint = ["DV1", "DV2"][endpoint];
            records.push(
                json!({"subject": name, "time": time, "order": null, "source_row": row,
                "kind": "observation", "value": value, "endpoint": endpoint}),
            );
            row += 1;
        }
    }
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "1", "concentration": "1"},
        "covariates": [
            {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.001},
             "missingness": {"policy": "explicit_states", "states": ["not_recorded"]}},
            {"id": "AGE", "value": {"type": "numeric", "unit": "a"},
             "missingness": {"policy": "explicit_states", "states": ["not_recorded"]}}
        ],
        "records": records
    })
}

fn setup(
    age_unit: &str,
    age_scale: f64,
    subjects: &[Subject],
) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(&serde_json::to_vec(&model(age_unit, age_scale)).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let population = compile_event_document(
        &load_event_document(&serde_json::to_vec(&events(subjects)).unwrap())
            .unwrap()
            .document,
    )
    .unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    (plan, population)
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-10,
        ..RuntimePolicy::default()
    }
}

fn config() -> FitConfig {
    FitConfig {
        max_iterations: 400,
        ..FitConfig::default()
    }
}

/// `-sum ln p(y, c_O)` by the oracle at a fitted model, in years.
fn oracle_objective(fitted: &mantra_model::ScientificModel, subjects: &[Subject]) -> f64 {
    let value = |id: &str| {
        fitted
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    };
    let block = &fitted.random_effects[0];
    let omega = match &block.covariance_cholesky {
        Some(lower) => mantra_model::covariance_from_lower(lower),
        None => block.covariance.clone(),
    };
    let (r1, r2, s1, s2) = (value("R1"), value("R2"), value("SIG1"), value("SIG2"));
    let mu = [value("MU_WT"), value("MU_AGE")];
    subjects
        .iter()
        .map(|subject| {
            let y: Vec<f64> = subject.observations.iter().map(|o| o.2).collect();
            let mean: Vec<f64> = subject
                .observations
                .iter()
                .map(|&(t, e, _)| if e == 0 { DOSE + r1 * t } else { r2 * t })
                .collect();
            let residual: Vec<f64> = subject
                .observations
                .iter()
                .map(|&(_, e, _)| if e == 0 { s1 * s1 } else { s2 * s2 })
                .collect();
            let loading: Vec<Vec<f64>> = subject
                .observations
                .iter()
                .map(|&(t, e, _)| if e == 0 { vec![t, 0.0] } else { vec![0.0, t] })
                .collect();
            -reference_frem_subject_loglik(
                &ReferenceFremSubject {
                    y: &y,
                    mean: &mean,
                    residual_variance: &residual,
                    loading: &loading,
                    covariates: &subject.covariates,
                    unit_scale: &[1.0, 1.0],
                },
                &omega,
                &mu,
                &[
                    ReferenceCovariateTransform::Log { reference: 70.0 },
                    ReferenceCovariateTransform::Identity { reference: 40.0 },
                ],
            )
        })
        .sum()
}

/// `parameters` as one group under the penalty `lambda` (issue #494).
fn penalized(parameters: &[&str], lambda: f64) -> FitConfig {
    FitConfig {
        group_lasso: Some(Box::new(
            serde_json::from_value(json!({
                "groups": [{"id": "coefficients", "parameters": parameters}], "lambda": lambda
            }))
            .unwrap(),
        )),
        ..config()
    }
}

#[test]
fn the_default_fit_converges_to_the_exact_joint_likelihood() {
    let subjects = subjects(120);
    let (plan, population) = setup("a", 1.0, &subjects);
    let fit =
        fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy(), &config()).unwrap();
    assert!(fit.converged, "{:?}", fit.boundary_diagnostics);
    let exact = oracle_objective(&fit.model, &subjects);
    assert!(
        (fit.objective - exact).abs() < 1e-8 * exact.abs(),
        "fit {} vs exact {exact}",
        fit.objective
    );
    assert!(fit.population_evaluation.frem.is_some());
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn every_optimizer_gives_the_same_fit_whatever_unit_the_covariate_coordinate_is_in() {
    let subjects = subjects(80);
    for optimizer in [
        OptimizerKind::Rtr,
        OptimizerKind::Rbfgs,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Fisher,
    ] {
        let (years, population) = setup("a", 1.0, &subjects);
        let (seconds, _) = setup("s", SECONDS_PER_YEAR, &subjects);
        let in_years =
            fit_with_optimizer(optimizer, &years, &population, &policy(), &config()).unwrap();
        let in_seconds =
            fit_with_optimizer(optimizer, &seconds, &population, &policy(), &config()).unwrap();
        assert!(in_years.converged && in_seconds.converged, "{optimizer}");
        assert!(
            (in_years.objective - in_seconds.objective).abs() < 1e-6,
            "{optimizer}: {} in years vs {} in seconds",
            in_years.objective,
            in_seconds.objective
        );
        let mean = |fit: &mantra_fit::FitResult| {
            fit.model
                .parameters
                .iter()
                .find(|p| p.id.0 == "MU_AGE")
                .unwrap()
                .value
        };
        assert!(
            (mean(&in_seconds) / SECONDS_PER_YEAR - mean(&in_years)).abs() < 1e-4,
            "{optimizer}: mean age {} years vs {} s",
            mean(&in_years),
            mean(&in_seconds)
        );
    }
}

/// Issue #325: a held covariance cell of the response block of a FREM plan. The joint likelihood is
/// exact here, so the held fit's objective at its own point is `mantra-reference`'s dense
/// elimination of the stacked vector, whatever the held chart did to the factor; and held at the
/// cell the all-free fit estimates it reaches that fit's objective with the cell untouched.
#[test]
fn a_held_response_cell_keeps_the_exact_joint_likelihood_and_the_free_optimum() {
    use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
    use mantra_model::SemanticId;

    let subjects = subjects(120);
    let (plan, population) = setup("a", 1.0, &subjects);
    let free =
        fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy(), &config()).unwrap();
    assert!(free.converged);
    let effects = free.model.random_effects[0].effects.clone();
    let (i, j) = (
        effects.iter().position(|e| e.0 == "ETA1").unwrap(),
        effects.iter().position(|e| e.0 == "ETA2").unwrap(),
    );
    let optimum = free.model.random_effects[0].covariance[j][i];

    let mut document = model("a", 1.0);
    document["scientific_model"]["random_effects"][0]["covariance"][0][1] = json!(optimum);
    document["scientific_model"]["random_effects"][0]["covariance"][1][0] = json!(optimum);
    let start = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let start = bind_series_backed_covariates(start, &population.declarations).unwrap();
    let request = HeldParameterRequest::new(vec![HeldTarget::CovarianceCell {
        block: SemanticId("IIV".into()),
        effects: [SemanticId("ETA1".into()), SemanticId("ETA2".into())],
    }]);
    let held = start
        .with_held_parameters(&resolve_held_parameters(&start.model, &request).unwrap())
        .unwrap();
    let result =
        fit_with_optimizer(OptimizerKind::Rtr, &held, &population, &policy(), &config()).unwrap();
    assert!(result.converged, "{:?}", result.boundary_diagnostics);
    assert_eq!(result.model.random_effects[0].covariance[j][i], optimum);
    let exact = oracle_objective(&result.model, &subjects);
    assert!(
        (result.objective - exact).abs() < 1e-8 * exact.abs(),
        "held fit {} vs the exact joint likelihood {exact}",
        result.objective
    );
    assert!(
        (result.objective - free.objective).abs() < 1e-6 * free.objective.abs(),
        "held at the free optimum: {} vs {}",
        result.objective,
        free.objective
    );
}

/// Issue #308: the EM stages on a FREM plan. The complete data are the records, the effects and
/// every covariate coordinate, so the shared M-step runs over the joint block with each missing
/// covariate at its conditional mean and variance. The fixture's Laplace value is the exact joint
/// likelihood, so every stage's fixed point is the marginal fit's optimum.
mod em_stages {
    use super::*;
    use mantra_fit::{
        evaluate_importance_sampling, fit_importance_em, fit_iterative_two_stage, fit_saem,
        ImportanceEmPolicy, ImportanceSamplingPolicy, IterativeTwoStagePolicy, PopulationObjective,
        SaemPolicy,
    };

    fn with(objective: PopulationObjective) -> FitConfig {
        FitConfig {
            population_objective: objective,
            ..config()
        }
    }

    fn two_stage() -> FitConfig {
        FitConfig {
            iterative_two_stage: Some(IterativeTwoStagePolicy::default()),
            ..with(PopulationObjective::IterativeTwoStageGaussian)
        }
    }

    fn at(
        plan: &ExecutableModelPlan,
        model: &mantra_model::ScientificModel,
    ) -> ExecutableModelPlan {
        plan.with_model_values(model.clone()).unwrap()
    }

    /// The fixture's plan with its joint covariance in two uncorrelated groups.
    fn grouped(subjects: &[Subject]) -> (ExecutableModelPlan, SegmentedPopulation) {
        let (_, population) = setup("a", 1.0, subjects);
        let mut document = model("a", 1.0);
        let block = &mut document["scientific_model"]["random_effects"][0];
        for (i, j) in [(0, 1), (0, 3), (1, 2), (2, 3)] {
            block["covariance"][i][j] = json!(0.0);
            block["covariance"][j][i] = json!(0.0);
        }
        block["structure"] = json!({"kind": "block_diagonal",
            "blocks": [["ETA1", "Z_WT"], ["ETA2", "Z_AGE"]]});
        let plan = load_model_package(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
        (plan, population)
    }

    /// The moment M-step is exact on this fixture, so its map leaves the likelihood's optimum
    /// where it is: a missing covariate filled in by its mean alone (no variance), or left out of
    /// the moments, moves the covariate rows from there. And from the start it only descends.
    #[test]
    fn the_exact_optimum_is_the_moment_steps_fixed_point() {
        let subjects = subjects(120);
        for (plan, population) in [setup("a", 1.0, &subjects), grouped(&subjects)] {
            let tight = FitConfig {
                gradient_tolerance: 1e-9,
                ..config()
            };
            let optimum =
                fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy(), &tight)
                    .unwrap();
            let one = FitConfig {
                max_iterations: 1,
                ..two_stage()
            };
            let start = at(&plan, &optimum.model);
            let moved = fit_iterative_two_stage(&start, &population, &policy(), &one).unwrap();
            let change = moved.iterations[0]
                .chart_change
                .expect("a completed iteration");
            assert!(change < 1e-5, "the optimum moved by {change}");

            let fit = fit_iterative_two_stage(&plan, &population, &policy(), &two_stage()).unwrap();
            let values: Vec<f64> = fit.iterations.iter().map(|i| i.laplace_objective).collect();
            assert!(
                values.windows(2).all(|w| w[1] <= w[0] + 1e-8),
                "an EM step rose: {values:?}"
            );
            let last = *values.last().unwrap();
            assert!(
                last - optimum.objective < 1e-2,
                "{last} against the optimum {} after {} iterations",
                optimum.objective,
                values.len()
            );
        }
    }

    /// The weights hold the observed covariates' density: with the exact conditional Gaussian as
    /// proposal every weight is the subject's exact joint likelihood.
    #[test]
    fn the_importance_evaluation_is_the_exact_joint_likelihood() {
        let subjects = subjects(40);
        let (plan, population) = setup("a", 1.0, &subjects);
        let request = FitConfig {
            importance_sampling: Some(ImportanceSamplingPolicy {
                draws: 400,
                ..ImportanceSamplingPolicy::default()
            }),
            ..with(PopulationObjective::ImportanceSamplingContinuous)
        };
        let found = evaluate_importance_sampling(&plan, &population, &policy(), &request).unwrap();
        let exact = oracle_objective(&plan.model, &subjects);
        let (value, error) = (found.objective, found.standard_error);
        assert!(
            (value - exact).abs() < 4.0 * error + 1e-9 * exact.abs(),
            "{value} (se {error}) against {exact}"
        );
    }

    #[test]
    #[ignore = "heavy: run with just check-heavy"]
    fn the_draw_stages_reach_the_exact_optimum() {
        let subjects = subjects(120);
        let (plan, population) = setup("a", 1.0, &subjects);
        let optimum =
            fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy(), &config())
                .unwrap()
                .objective;
        let saem = FitConfig {
            saem: Some(SaemPolicy {
                // The end's excess is the draws' own noise and falls as one over the chains (eight
                // seeds each: 0.03 at 2 chains, 0.004 at 8, 0.001 at 32); a bias would not.
                chains: 32,
                adaptation_iterations: 50,
                burn_in_iterations: 150,
                accumulation_iterations: 300,
                ..SaemPolicy::default()
            }),
            ..with(PopulationObjective::StochasticApproximationEm)
        };
        let fit = fit_saem(&plan, &population, &policy(), &saem).unwrap();
        let excess = oracle_objective(&fit.model, &subjects) - optimum;
        let test = fit.stationarity.as_ref().expect("the stage's own test");
        eprintln!("SAEM {excess} {:?}", test.newton_decrement);
        assert!((-1e-6..0.01).contains(&excess), "SAEM ends {excess} above");
        assert!(
            test.information_positive_definite && test.passed,
            "{test:?}"
        );

        let importance = FitConfig {
            importance_em: Some(ImportanceEmPolicy::default()),
            ..with(PopulationObjective::ImportanceSamplingEm)
        };
        let fit = fit_importance_em(&plan, &population, &policy(), &importance).unwrap();
        let excess = oracle_objective(&fit.model, &subjects) - optimum;
        eprintln!("importance EM {excess} {:?}", fit.stop);
        assert!(
            (-1e-6..0.1).contains(&excess),
            "importance EM ends {excess} above"
        );
    }

    #[test]
    fn the_stages_are_thread_invariant() {
        let subjects = subjects(12);
        let (plan, population) = setup("a", 1.0, &subjects);
        let saem = FitConfig {
            saem: Some(SaemPolicy {
                adaptation_iterations: 2,
                burn_in_iterations: 4,
                accumulation_iterations: 4,
                ..SaemPolicy::default()
            }),
            ..with(PopulationObjective::StochasticApproximationEm)
        };
        let importance = FitConfig {
            importance_em: Some(ImportanceEmPolicy {
                iterations: 2,
                draws: 100,
                ..ImportanceEmPolicy::default()
            }),
            ..with(PopulationObjective::ImportanceSamplingEm)
        };
        let run = |threads: usize| {
            let policy = RuntimePolicy {
                num_threads: Some(threads),
                ..policy()
            };
            let text = |model| serde_json::to_string(model).unwrap();
            (
                text(&fit_saem(&plan, &population, &policy, &saem).unwrap().model),
                text(
                    &fit_importance_em(&plan, &population, &policy, &importance)
                        .unwrap()
                        .model,
                ),
            )
        };
        let one = run(1);
        assert_eq!(one, run(2));
        assert_eq!(one, run(8));
    }
}

/// Issue #494: a coefficient outside the FREM section is penalized as on any plan.
#[test]
fn a_coefficient_beside_the_frem_section_is_shrunk() {
    let subjects = subjects(120);
    let (plan, population) = setup("a", 1.0, &subjects);
    let lasso = |id: &str, lambda: f64| {
        fit_with_optimizer(
            OptimizerKind::GroupLasso,
            &plan,
            &population,
            &policy(),
            &penalized(&[id], lambda),
        )
    };
    let reference =
        fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy(), &config()).unwrap();
    let free = lasso("R2", 0.0).unwrap();
    assert!(free.converged, "{:?}", free.boundary_diagnostics);
    assert!((free.objective - reference.objective).abs() < 1e-5);
    let shrunk = lasso("R2", 2.0).unwrap();
    assert!(shrunk.converged, "{:?}", shrunk.boundary_diagnostics);
    let norm = |fit: &mantra_fit::FitResult| fit.group_lasso.as_deref().unwrap().groups[0].norm;
    assert!(norm(&shrunk) > 0.0 && norm(&shrunk) < norm(&free));
    let exact = oracle_objective(&shrunk.model, &subjects);
    let likelihood = shrunk.group_lasso.as_deref().unwrap().components.likelihood;
    assert!((likelihood - exact).abs() < 1e-8 * exact.abs());
    let error = lasso("MU_WT", 1.0).unwrap_err().to_string();
    assert!(
        error.contains("distribution of a FREM covariate"),
        "{error}"
    );
}

/// Issue #494: with a linear-Gaussian likelihood and Gaussian covariates each subject's posterior
/// is Gaussian, so the structured bound is the joint marginal and its minimum the exact optimum.
/// A bound that left out the covariates' density, or an Omega step from the effects' second moment
/// alone (which the joint factor's covariate rows also read), would end elsewhere.
#[test]
fn the_variational_bound_reaches_the_exact_joint_optimum() {
    use mantra_fit::variational::PopulationOptimizer;
    use mantra_fit::{
        fit_variational, PopulationObjective, VariationalPolicy, VariationalSchedule,
    };
    let subjects = subjects(24);
    let (plan, population) = setup("a", 1.0, &subjects);
    let rtr =
        fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy(), &config()).unwrap();
    for schedule in [
        VariationalSchedule::Profiled { posterior_steps: 4 },
        VariationalSchedule::Alternating {
            posterior_steps: 4,
            population_steps: 1,
            population_optimizer: PopulationOptimizer::Lbfgs,
            closed_form: true,
        },
    ] {
        let request = FitConfig {
            population_objective: PopulationObjective::GaussianVariationalBound,
            variational: Some(VariationalPolicy {
                schedule,
                iterations: 250,
                draws: 40,
                gradient_tolerance: 1e-4,
                ..VariationalPolicy::default()
            }),
            ..config()
        };
        let fit = fit_variational(&plan, &population, &policy(), &request).unwrap();
        let exact = oracle_objective(&fit.model, &subjects);
        let excess = exact - rtr.objective;
        let gap = fit.training_objective.unwrap() - exact;
        eprintln!(
            "{:?}: {excess:.2e} above, gap {gap:.2e}, {:?}",
            fit.rules.schedule, fit.stop
        );
        assert!((-1e-6..1e-2).contains(&excess), "{:?}: {excess}", fit.stop);
        assert!(
            gap.abs() < 1e-3,
            "the bound is {gap} from the exact joint marginal"
        );
    }
}

/// The joint step on a FREM plan (issue #494). The model is linear in the effects, so the
/// Laplace log-determinant does not depend on them and the step's own stationary point is the
/// marginal optimum. Fails under a covariate term left out of the blocks or of the
/// log-determinant.
#[test]
fn the_joint_step_reaches_the_exact_optimum() {
    let subjects = subjects(120);
    let (plan, population) = setup("a", 1.0, &subjects);
    let rtr =
        fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy(), &config()).unwrap();
    let joint = fit_with_optimizer(
        OptimizerKind::JointSimultaneous,
        &plan,
        &population,
        &policy(),
        &config(),
    )
    .unwrap();
    assert!(joint.converged, "{:?}", joint.iterations.last());
    assert!(
        joint.optimizer.contains("latent_coordinates=non-centered"),
        "{}",
        joint.optimizer
    );
    assert!(
        (joint.objective - rtr.objective).abs() < 1e-5,
        "{} against rtr's {}",
        joint.objective,
        rtr.objective
    );
    let oracle = oracle_objective(&joint.model, &subjects);
    assert!(
        (joint.objective - oracle).abs() < 1e-7 * oracle.abs(),
        "{} against the dense elimination's {oracle}",
        joint.objective
    );
}
