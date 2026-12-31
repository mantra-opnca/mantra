//! Issue #302: fitting a FREM plan with a categorical covariate.
//!
//! A linear-Gaussian FREM with a three-level covariate under the general location model (each
//! level shifts a response effect and a continuous covariate's coordinate, with unequal cell
//! probabilities and a fifth of the categories missing completely at random), where
//! `LaplaceContinuous` is the exact joint likelihood. The default `Rtr` fit converges, and its
//! objective at the fitted point is `mantra-reference`'s finite sum over each subject's allowed
//! cells there. `Bfgs`, which takes no metric, reaches the same optimum, so the cell-weighted
//! metric shapes the steps and not the answer. The heavy test fits with every optimizer the
//! FREM metric is assembled for.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::covariates::bind_series_backed_covariates;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_reference::frem::{
    reference_frem_categorical_subject_loglik, ReferenceCovariateTransform, ReferenceFremCell,
    ReferenceFremSubject,
};
use serde_json::{json, Value};

const DOSE: f64 = 10.0;
const TIMES: [(f64, usize); 4] = [(1.0, 0), (3.0, 0), (2.0, 1), (6.0, 1)];
const LEVELS: [&str; 3] = ["W", "B", "A"];
/// The true cell probabilities.
const PI: [f64; 3] = [0.5, 0.3, 0.2];
/// The true shifts of `(ETA1, Z_WT)` by level.
const SHIFT: [[f64; 2]; 3] = [[0.0, 0.0], [0.4, -0.1], [-0.3, 0.15]];
/// Within-cell `(eta1, eta2, z_wt)`.
const OMEGA: [[f64; 3]; 3] = [[0.30, 0.12, 0.06], [0.12, 0.20, 0.02], [0.06, 0.02, 0.05]];
const R: [f64; 2] = [0.8, -0.4];
const SIG: [f64; 2] = [0.9, 0.6];
const MU_WT: f64 = 0.05;

fn model() -> Value {
    let covariance: Vec<Vec<f64>> = OMEGA
        .iter()
        .map(|row| row.iter().map(|v| 0.8 * v).collect())
        .collect();
    let parameter = |id: &str, value: f64, domain: &str, role: &str| json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": domain, "role": role});
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "frem-categorical-linear",
            "parameters": [
                parameter("R1", 0.6, "real", "structural"),
                parameter("R2", -0.3, "real", "structural"),
                parameter("SIG1", 0.7, "positive", "residual"),
                parameter("SIG2", 0.5, "positive", "residual"),
                parameter("MU_WT", 0.0, "real", "covariate_mean"),
                parameter("D_B_E1", 0.0, "real", "covariate_level_shift"),
                parameter("D_B_WT", 0.0, "real", "covariate_level_shift"),
                parameter("D_A_E1", 0.0, "real", "covariate_level_shift"),
                parameter("D_A_WT", 0.0, "real", "covariate_level_shift"),
                parameter("L_B", 0.0, "real", "covariate_cell_logit"),
                parameter("L_A", 0.0, "real", "covariate_cell_logit")
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA1", "ETA2", "Z_WT"], "covariance": covariance}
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
            "frem": {
                "covariates": [
                    {"effect": "Z_WT", "covariate": "WT", "transform": {"kind": "log", "reference": 70.0},
                     "unit": {"symbol": "kg"}, "mean": "MU_WT"}
                ],
                "categorical": [{"covariate": "RACE", "levels": LEVELS, "reference": "W",
                    "model": {"kind": "general_location", "shifts": [
                        {"level": "B", "parameters": {"ETA1": "D_B_E1", "Z_WT": "D_B_WT"}},
                        {"level": "A", "parameters": {"ETA1": "D_A_E1", "Z_WT": "D_A_WT"}}
                    ]}}],
                "cells": {"logits": [
                    {"levels": {"RACE": "B"}, "parameter": "L_B"},
                    {"levels": {"RACE": "A"}, "parameter": "L_A"}
                ]}
            }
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
    weight: Option<f64>,
    level: Option<usize>,
}

/// Subjects drawn from the general location model, a fifth of the categories and of the weights
/// missing completely at random.
fn subjects(count: usize) -> Vec<Subject> {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let lower =
        mantra_model::cholesky(&OMEGA.iter().map(|r| r.to_vec()).collect::<Vec<_>>()).unwrap();
    (0..count)
        .map(|_| {
            let draw = rng.uniform();
            let level = if draw < PI[0] {
                0
            } else if draw < PI[0] + PI[1] {
                1
            } else {
                2
            };
            let u: Vec<f64> = (0..3).map(|_| rng.normal()).collect();
            let x: Vec<f64> = (0..3)
                .map(|i| (0..=i).map(|j| lower[i][j] * u[j]).sum())
                .collect();
            let eta = [x[0] + SHIFT[level][0], x[1]];
            let z = MU_WT + SHIFT[level][1] + x[2];
            let observations = TIMES
                .iter()
                .map(|&(t, e)| {
                    let mean = if e == 0 {
                        DOSE + (R[0] + eta[0]) * t
                    } else {
                        (R[1] + eta[1]) * t
                    };
                    (t, e, mean + SIG[e] * rng.normal())
                })
                .collect();
            let weight = (rng.uniform() > 0.2).then(|| 70.0 * mantra_types::math::exp(z));
            let level = (rng.uniform() > 0.2).then_some(level);
            Subject {
                observations,
                weight,
                level,
            }
        })
        .collect()
}

fn events(subjects: &[Subject]) -> Value {
    let mut records = Vec::new();
    let mut row = 0;
    for (index, subject) in subjects.iter().enumerate() {
        let name = format!("s{index:04}");
        let mut push = |mut record: Value| {
            record["subject"] = json!(name);
            record["order"] = Value::Null;
            record["source_row"] = json!(row);
            row += 1;
            records.push(record);
        };
        let mut weight = json!({"time": 0.0, "kind": "covariate_value", "covariate": "WT"});
        match subject.weight {
            Some(value) => weight["value"] = json!(value),
            None => weight["missing"] = json!("not_recorded"),
        }
        push(weight);
        let mut race = json!({"time": 0.0, "kind": "covariate_value", "covariate": "RACE"});
        match subject.level {
            Some(level) => race["value"] = json!(LEVELS[level]),
            None => race["missing"] = json!("not_recorded"),
        }
        push(race);
        push(json!({"time": 0.0, "kind": "dose", "administration": "iv", "amount": DOSE}));
        for &(time, endpoint, value) in &subject.observations {
            let endpoint = ["DV1", "DV2"][endpoint];
            push(json!({"time": time, "kind": "observation", "value": value,
                        "endpoint": endpoint}));
        }
    }
    let missing = json!({"policy": "explicit_states", "states": ["not_recorded"]});
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "1", "concentration": "1"},
        "covariates": [
            {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.001},
             "missingness": missing},
            {"id": "RACE", "value": {"type": "categorical", "levels": LEVELS},
             "missingness": missing}
        ],
        "records": records
    })
}

fn setup(subjects: &[Subject]) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(&serde_json::to_vec(&model()).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let loaded = load_event_document(&serde_json::to_vec(&events(subjects)).unwrap()).unwrap();
    let population = compile_event_document(&loaded.document).unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    (plan, population)
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-10,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

fn config() -> FitConfig {
    FitConfig {
        max_iterations: 300,
        ..FitConfig::default()
    }
}

/// The oracle's joint objective at a fitted package.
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
    let r = [value("R1"), value("R2")];
    let sig = [value("SIG1"), value("SIG2")];
    let logits = [0.0, value("L_B"), value("L_A")];
    let total: f64 = logits.iter().map(|l| mantra_types::math::exp(*l)).sum();
    let shifts = [
        [0.0, 0.0],
        [value("D_B_E1"), value("D_B_WT")],
        [value("D_A_E1"), value("D_A_WT")],
    ];
    let levels = [[0usize], [1], [2]];
    let eta_shifts: Vec<[f64; 2]> = shifts.iter().map(|s| [s[0], 0.0]).collect();
    let z_shifts: Vec<[f64; 1]> = shifts.iter().map(|s| [s[1]]).collect();
    let cells: Vec<ReferenceFremCell<'_>> = (0..3)
        .map(|k| ReferenceFremCell {
            levels: &levels[k],
            probability: mantra_types::math::exp(logits[k]) / total,
            eta_shift: &eta_shifts[k],
            z_shift: &z_shifts[k],
        })
        .collect();
    -subjects
        .iter()
        .map(|subject| {
            let y: Vec<f64> = subject.observations.iter().map(|o| o.2).collect();
            let mean: Vec<f64> = subject
                .observations
                .iter()
                .map(|&(t, e, _)| if e == 0 { DOSE + r[0] * t } else { r[1] * t })
                .collect();
            let residual: Vec<f64> = subject
                .observations
                .iter()
                .map(|&(_, e, _)| sig[e] * sig[e])
                .collect();
            let loading: Vec<Vec<f64>> = subject
                .observations
                .iter()
                .map(|&(t, e, _)| if e == 0 { vec![t, 0.0] } else { vec![0.0, t] })
                .collect();
            reference_frem_categorical_subject_loglik(
                &ReferenceFremSubject {
                    y: &y,
                    mean: &mean,
                    residual_variance: &residual,
                    loading: &loading,
                    covariates: &[subject.weight],
                    unit_scale: &[1.0],
                },
                &[subject.level],
                &cells,
                &omega,
                &[value("MU_WT")],
                &[ReferenceCovariateTransform::Log { reference: 70.0 }],
            )
        })
        .sum::<f64>()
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
fn the_default_fit_converges_to_the_exact_joint_likelihood_and_bfgs_agrees() {
    let subjects = subjects(150);
    let (plan, population) = setup(&subjects);
    let fit =
        fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy(), &config()).unwrap();
    assert!(fit.converged, "{:?}", fit.boundary_diagnostics);
    let exact = oracle_objective(&fit.model, &subjects);
    assert!(
        (fit.objective - exact).abs() < 1e-8 * exact.abs(),
        "fit {} vs exact {exact}",
        fit.objective
    );
    let declaration = fit.population_evaluation.frem.as_ref().unwrap();
    assert_eq!(declaration.categorical.len(), 1);
    let bfgs = fit_with_optimizer(
        OptimizerKind::Bfgs,
        &plan,
        &population,
        &policy(),
        &config(),
    )
    .unwrap();
    assert!(bfgs.converged, "{:?}", bfgs.boundary_diagnostics);
    assert!(
        (bfgs.objective - fit.objective).abs() < 1e-5,
        "Bfgs {} vs Rtr {}",
        bfgs.objective,
        fit.objective
    );
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn every_metric_optimizer_reaches_the_same_optimum() {
    let subjects = subjects(150);
    let (plan, population) = setup(&subjects);
    let reference =
        fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy(), &config()).unwrap();
    for optimizer in [
        OptimizerKind::Rbfgs,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Fisher,
    ] {
        let fit = fit_with_optimizer(optimizer, &plan, &population, &policy(), &config()).unwrap();
        assert!(
            fit.converged,
            "{optimizer}: objective {} (Rtr {}) after {} iterations, last {:?}",
            fit.objective,
            reference.objective,
            fit.iterations.len(),
            fit.iterations.last()
        );
        assert!(
            (fit.objective - reference.objective).abs() < 1e-5,
            "{optimizer}: {} vs Rtr {}",
            fit.objective,
            reference.objective
        );
    }
}

#[test]
fn held_shifts_and_cell_logits_stay_where_they_are_declared() {
    use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
    let subjects = subjects(150);
    let (plan, population) = setup(&subjects);
    let package = load_model_package(&serde_json::to_vec(&model()).unwrap())
        .unwrap()
        .package;
    let held = |ids: &[&str]| {
        HeldParameterRequest::new(
            ids.iter()
                .map(|id| HeldTarget::Parameter {
                    id: mantra_types::SemanticId((*id).into()),
                })
                .collect(),
        )
    };
    // Some of the logits only is refused: the cell probabilities are one simplex.
    let partial = resolve_held_parameters(&package.scientific_model, &held(&["L_B"]))
        .unwrap_err()
        .to_string();
    assert!(partial.contains("all together"), "{partial}");
    let resolved = resolve_held_parameters(
        &package.scientific_model,
        &held(&["L_B", "L_A", "D_B_E1", "D_A_WT"]),
    )
    .unwrap();
    let plan = plan.with_held_parameters(&resolved).unwrap();
    let fit =
        fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy(), &config()).unwrap();
    assert!(fit.converged, "{:?}", fit.boundary_diagnostics);
    let value = |id: &str| {
        fit.model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    };
    for id in ["L_B", "L_A", "D_B_E1", "D_A_WT"] {
        assert_eq!(value(id), 0.0, "{id} moved");
    }
    assert!(value("D_A_E1") != 0.0 && value("D_B_WT") != 0.0);
}

/// The importance evaluation samples one integral per cell a subject can be in and sums them
/// under the cell probabilities (issue #308): an estimate that sampled one cell, or left a missing
/// category's cells out, would miss the exact finite sum by far more than its error.
#[test]
fn the_importance_evaluation_is_the_exact_sum_over_cells() {
    let subjects = subjects(60);
    let (plan, population) = setup(&subjects);
    let request = FitConfig {
        population_objective: mantra_fit::PopulationObjective::ImportanceSamplingContinuous,
        importance_sampling: Some(mantra_fit::ImportanceSamplingPolicy {
            draws: 400,
            ..Default::default()
        }),
        ..config()
    };
    let run = |threads| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..policy()
        };
        mantra_fit::evaluate_importance_sampling(&plan, &population, &policy, &request).unwrap()
    };
    let found = run(1);
    let exact = oracle_objective(&plan.model, &subjects);
    let (value, error) = (found.objective, found.standard_error);
    assert!(
        (value - exact).abs() < 4.0 * error + 1e-9 * exact.abs(),
        "{value} (se {error}) against {exact}"
    );
    for (subject, estimate) in subjects.iter().zip(&found.subjects) {
        let cells = if subject.level.is_some() { 1 } else { 3 };
        assert_eq!(estimate.classes.len(), cells);
        let total: f64 = estimate
            .classes
            .iter()
            .map(|c| c.posterior_probability)
            .sum();
        assert!((total - 1.0).abs() < 1e-12);
    }
    for threads in [2, 8] {
        assert_eq!(run(threads).subjects, found.subjects);
    }
}

/// Fails under: a refusal of every FREM plan, a penalized fit whose likelihood is not the exact
/// joint one at the point it reports, or a penalty accepted on a covariate's own distribution. A
/// level shift of a response effect is a coefficient: held out, the fit is `rtr`'s without it.
#[test]
fn a_level_shift_is_shrunk_and_a_covariates_own_distribution_is_not() {
    use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
    let subjects = subjects(150);
    let (plan, population) = setup(&subjects);
    let shifts = ["D_B_E1", "D_A_E1"];
    let lasso = |parameters: &[&str], lambda: f64| {
        fit_with_optimizer(
            OptimizerKind::GroupLasso,
            &plan,
            &population,
            &policy(),
            &penalized(parameters, lambda),
        )
    };
    let rtr = |plan: &ExecutableModelPlan| {
        let fit = fit_with_optimizer(OptimizerKind::Rtr, plan, &population, &policy(), &config())
            .unwrap();
        assert!(fit.converged, "{:?}", fit.boundary_diagnostics);
        fit
    };
    let free = lasso(&shifts, 0.0).unwrap();
    let reference = rtr(&plan);
    assert!(free.converged, "{:?}", free.boundary_diagnostics);
    assert!((free.objective - reference.objective).abs() < 1e-5);

    let shrunk = lasso(&shifts, 2.0).unwrap();
    let record = shrunk.group_lasso.as_deref().unwrap();
    assert!(shrunk.converged, "{:?}", shrunk.boundary_diagnostics);
    let exact = oracle_objective(&shrunk.model, &subjects);
    assert!((record.components.likelihood - exact).abs() < 1e-8 * exact.abs());
    let length = free.group_lasso.as_deref().unwrap().groups[0].norm;
    assert!(record.groups[0].norm > 0.0 && record.groups[0].norm < length);

    let out = lasso(&shifts, 1e3).unwrap();
    let record = out.group_lasso.as_deref().unwrap();
    assert!(out.converged && record.groups[0].zeroed);
    let request = HeldParameterRequest::new(
        shifts
            .iter()
            .map(|id| HeldTarget::Parameter {
                id: mantra_types::SemanticId((*id).into()),
            })
            .collect(),
    );
    let held = plan
        .with_held_parameters(&resolve_held_parameters(&plan.model, &request).unwrap())
        .unwrap();
    let without = rtr(&held);
    assert!((record.components.likelihood - without.objective).abs() < 1e-5);

    for id in ["MU_WT", "L_B"] {
        let error = lasso(&[id], 1.0).unwrap_err().to_string();
        assert!(
            error.contains(id) && error.contains("distribution of a FREM covariate"),
            "{error}"
        );
    }
}

/// The joint step on a FREM cell table (issue #494). The model is linear in the effects, so the
/// Laplace log-determinant does not depend on them and the step's own stationary point is the
/// marginal optimum. Fails under a covariate term left out of the blocks or of the
/// log-determinant, or a cell a subject cannot be in given a share.
#[test]
fn the_joint_step_reaches_the_exact_optimum() {
    let subjects = subjects(150);
    let (plan, population) = setup(&subjects);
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
