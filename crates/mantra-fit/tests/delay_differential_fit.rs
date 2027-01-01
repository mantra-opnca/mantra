//! Issue #22, DDE slice 1: a fixed-effects fit of a model whose dynamics read a delayed state.
//!
//! The model (`validation/differential_classes/fixtures/dde/delayed_inhibition.model.json`) is a
//! one-compartment bolus whose amount inhibits the production of a response `TAU` hours later:
//! `R' = KOUT (R0 IC50 / (IC50 + A(t - TAU)) - R)`, with the amount's history zero before the
//! dose. Four subjects are dosed 5 to 40 mg and observed in both states at times clear of the
//! breakpoints the lag moves.
//!
//! The model has no random effect, so its objective is `FixedEffectsLikelihood`, the records'
//! likelihood. The first fit is that objective at first order: the production observation term and
//! its gradient (`mantra_engine::observation_nll_joint_gradient`, at an empty random-effect
//! vector) summed over subjects through the execution layer, minimized by the production `lbfgs`
//! (`mantra_fit::objective_line_search`). It estimates every parameter, the lag and the residual
//! scales included; a gradient that missed the lag's jump correction (`dy/dTAU` 0.72 to 1.04 off
//! in the spike) would stop away from the truth. The same fit at 1, 2 and 8 threads returns the
//! same bits. The second is the library fit (`fit_with_optimizer`, the default optimizer), whose
//! second-order pass the delayed driver carries since slice 2; the third
//! (`a_laplace_fit_recovers_a_delay_model_with_a_random_effect`) fits a variant with a random
//! effect by `LaplaceContinuous`.

use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation};
use mantra_engine::simulate::{simulate_population_stochastic, SimulationConfig};
use mantra_exec::Axis;
use mantra_fit::objective_line_search::minimize_by_line_search;
use mantra_fit::rtr_core::{ManifoldObjective, ObjectiveEvaluation};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_information::construct_replicate_population;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    RuntimePolicy, SemanticId,
};
use mantra_types::{math, SubjectId};
use serde_json::Value;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../validation/differential_classes/fixtures/dde/delayed_inhibition.model.json"
);

const TRUTH: [(&str, f64); 5] = [
    ("K", 0.3),
    ("KOUT", 0.5),
    ("IC50", 2.0),
    ("R0", 10.0),
    ("TAU", 2.0),
];

fn plan_with(scale: &[(&str, f64)]) -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(&std::fs::read(FIXTURE).unwrap()).unwrap();
    for (id, by) in scale {
        let parameters = document["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap();
        let entry = parameters.iter_mut().find(|p| p["id"] == *id).unwrap();
        entry["value"] = (entry["value"].as_f64().unwrap() * by).into();
    }
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn solver() -> GenericOdeSolverPolicy {
    let mut solver = GenericOdeSolverPolicy {
        value_only: GenericOdeSolverMethod::Tsit45,
        first_order: GenericOdeSolverMethod::Tsit45,
        ..GenericOdeSolverPolicy::default()
    };
    solver.tolerances.rtol = 1e-9;
    solver.tolerances.atol = 1e-11;
    solver
}

fn policy(threads: usize) -> RuntimePolicy {
    RuntimePolicy {
        generic_ode_solver: solver(),
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    }
}

const OBSERVED: [f64; 10] = [0.5, 1.5, 3.2, 4.4, 5.7, 7.1, 9.3, 12.6, 17.9, 23.3];

/// Four subjects dosed at zero, observed in both states at the truth with a fixed wiggle.
fn population() -> SegmentedPopulation {
    let truth = plan_with(&[]);
    let mut records = Vec::new();
    let mut row = 0;
    for (s, dose) in [5.0, 10.0, 20.0, 40.0].into_iter().enumerate() {
        let subject = SubjectId(format!("s{s}"));
        let mut push = |time: f64, endpoint: Option<&str>, event: EventKind| {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: endpoint.map(|e| SemanticId(e.into())),
                subject: subject.clone(),
                time,
                order: None,
                source_row: row,
                event,
            });
            row += 1;
        };
        push(0.0, None, EventKind::BolusDose { amount: dose });
        for &time in &OBSERVED {
            push(time, Some("CP"), EventKind::Observation { value: 0.0 });
            push(time, Some("RESP"), EventKind::Observation { value: 0.0 });
        }
    }
    let mut population = compile_events(&records).unwrap();
    for (s, subject) in population.subjects.iter_mut().enumerate() {
        let predictions = mantra_engine::simulate_subject(&truth, subject, &[], solver()).unwrap();
        let mut index = 0;
        for record in &mut subject.events {
            if let EventKind::Observation { value } = &mut record.event {
                let wiggle = 1.0 + 0.01 * math::sin((7 * s + index) as f64 + 0.3);
                *value = predictions[index].prediction * wiggle;
                index += 1;
            }
        }
    }
    population
}

fn value_of(plan: &ExecutableModelPlan, id: &str) -> f64 {
    plan.model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .unwrap()
        .value
}

/// The plan at chart coordinates `z = [fixed; residual]`.
fn plan_at(start: &ExecutableModelPlan, z: &[f64]) -> mantra_types::Result<ExecutableModelPlan> {
    let p = start.fixed_parameter_ids.len();
    start
        .with_fixed_coordinates(&z[..p])?
        .with_residual_log_coordinates(&z[p..])
}

/// `FixedEffectsLikelihood` at first order: every subject's observation term and its gradient
/// over `[fixed; residual]`, summed in subject order.
struct Records<'a> {
    start: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    threads: usize,
}

impl Records<'_> {
    fn value_and_gradient(&self, z: &[f64]) -> mantra_types::Result<(f64, Vec<f64>)> {
        let plan = plan_at(self.start, z)?;
        let subjects: Vec<usize> = (0..self.population.subjects.len()).collect();
        let terms = mantra_exec::scope(Some(self.threads), || {
            mantra_exec::map(Axis::Subject, &subjects, |&k| {
                mantra_engine::observation_nll_joint_gradient(
                    &plan,
                    &self.population.subjects[k],
                    &[],
                    solver(),
                )
            })
        })?;
        let mut value = 0.0;
        let mut gradient = vec![0.0; z.len()];
        for term in terms {
            let (v, g) = term?;
            value += v;
            for (total, part) in gradient.iter_mut().zip(&g) {
                *total += part;
            }
        }
        Ok((value, gradient))
    }
}

impl ManifoldObjective for Records<'_> {
    fn evaluate(&mut self, z: &[f64]) -> mantra_types::Result<ObjectiveEvaluation> {
        Ok(match self.value_and_gradient(z) {
            Ok((value, gradient)) => ObjectiveEvaluation {
                value: Some(value),
                feasible: true,
                gradient,
                hessian: None,
                metric: None,
                note: None,
            },
            Err(error) => ObjectiveEvaluation {
                value: None,
                feasible: false,
                gradient: Vec::new(),
                hessian: None,
                metric: None,
                note: Some(error.to_string()),
            },
        })
    }
}

#[test]
fn a_fixed_effects_fit_recovers_the_lag_and_is_thread_invariant() {
    let start = plan_with(&[("K", 1.3), ("KOUT", 0.7), ("IC50", 1.5), ("TAU", 1.2)]);
    let population = population();
    let z0: Vec<f64> = start
        .fixed_coordinates()
        .into_iter()
        .chain(start.residual_log_coordinates())
        .collect();

    // The population value at first order is the value pass's to the solver's tolerance.
    let records = Records {
        start: &start,
        population: &population,
        threads: 1,
    };
    let (first_order, _) = records.value_and_gradient(&z0).unwrap();
    let value_pass: f64 = population
        .subjects
        .iter()
        .map(|subject| {
            mantra_engine::observation_nll_at_eta(&start, subject, &[], solver()).unwrap()
        })
        .sum();
    eprintln!("population value: first order {first_order}, value pass {value_pass}");
    assert!((first_order - value_pass).abs() <= 1e-6 * value_pass.abs().max(1.0));

    let config = FitConfig {
        max_iterations: 300,
        ..FitConfig::default()
    };
    let fits: Vec<_> = [1, 2, 8]
        .into_iter()
        .map(|threads| {
            let mut objective = Records {
                start: &start,
                population: &population,
                threads,
            };
            minimize_by_line_search(&mut objective, &z0, OptimizerKind::Lbfgs, &config, None)
                .unwrap()
        })
        .collect();
    let fit = &fits[0];
    eprintln!(
        "lbfgs: converged {} ({:?}) after {} iterations, objective {}",
        fit.converged,
        fit.stop,
        fit.iterations.len(),
        fit.value
    );
    assert!(fit.converged, "the fit did not converge: {:?}", fit.stop);
    let estimate = plan_at(&start, &fit.natural).unwrap();
    for (id, truth) in TRUTH {
        let found = value_of(&estimate, id);
        eprintln!("{id}: {found} (truth {truth})");
        assert!(
            (found - truth).abs() <= 0.02 * truth,
            "{id}: {found} against the truth {truth}"
        );
    }
    for other in &fits[1..] {
        assert_eq!(fit.value.to_bits(), other.value.to_bits());
        let bits = |z: &[f64]| z.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&fit.natural), bits(&other.natural));
    }
}

/// The fixture with a random effect on the elimination rate, `K_i = K exp(ETA_K)`, so the delayed
/// amount `A(t - TAU)` the response reads varies by subject: the conditional modes and the Laplace
/// curvature reach the delayed read at every order in `ETA_K`, through the time jets.
fn plan_with_random_effect(scale: &[(&str, f64)], omega: f64) -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(&std::fs::read(FIXTURE).unwrap()).unwrap();
    let model = &mut document["scientific_model"];
    for (id, by) in scale {
        let entry = model["parameters"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|p| p["id"] == *id)
            .unwrap();
        entry["value"] = (entry["value"].as_f64().unwrap() * by).into();
    }
    model["random_effects"] =
        serde_json::json!([{"id": "IIV", "effects": ["ETA_K"], "covariance": [[omega]]}]);
    model["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "id": "K_i", "unit": {"symbol": "1/h"},
            "expression": {"op": "multiply", "args": [
                {"op": "fixed", "id": "K"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}]}
        }));
    model["components"][0]["derivatives"][0] = serde_json::json!(
        {"op": "negate", "arg": {"op": "multiply", "args": [
            {"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}}
    );
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// The variance of `ETA_K` (a 20% coefficient of variation). With 32 subjects the standard error
/// of `log K` is about `0.2 / sqrt(32) = 3.5%`, so the 12% bound below is about three of them.
const OMEGA: f64 = 0.04;

/// `subjects` subjects dosed 5 to 40 mg in turn, simulated from `truth` with their random effects
/// and residual draws.
fn simulated(truth: &ExecutableModelPlan, subjects: usize, seed: u64) -> SegmentedPopulation {
    let mut records = Vec::new();
    for s in 0..subjects {
        let subject = SubjectId(format!("s{s:02}"));
        let dose = [5.0, 10.0, 20.0, 40.0][s % 4];
        let mut push = |time: f64, endpoint: Option<&str>, event: EventKind| {
            let row = records.len();
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: endpoint.map(|e| SemanticId(e.into())),
                subject: subject.clone(),
                time,
                order: None,
                source_row: row,
                event,
            });
        };
        push(0.0, None, EventKind::BolusDose { amount: dose });
        for &time in &OBSERVED {
            push(time, Some("CP"), EventKind::Observation { value: 0.0 });
            push(time, Some("RESP"), EventKind::Observation { value: 0.0 });
        }
    }
    let template = compile_events(&records).unwrap();
    let config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed,
        replicates: 1,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: None,
        capture_failures: false,
        generic_ode_solver: solver(),
    };
    let report =
        simulate_population_stochastic(truth, &template, &config, &policy(1), "dde-recovery")
            .unwrap();
    construct_replicate_population(truth, &template, &report.records).unwrap()
}

/// What slice 2 still does not carry is refused by name: the checkpointed adjoint
/// (`--ode-gradient adjoint`) on the fixed-effects plan.
#[test]
fn the_checkpointed_adjoint_refuses_a_delay_model_by_name() {
    let plan = plan_with(&[]);
    let error = mantra_information::checkpointed_adjoint::population_checkpointed_adjoint_gradient(
        &plan,
        &population(),
        &policy(1),
    )
    .err()
    .map(|e| e.to_string())
    .unwrap_or_default();
    assert!(
        error.contains("does not carry delayed state reads") && error.contains("adjoint"),
        "{error}"
    );
}

/// Issue #22, DDE slice 2: the `LaplaceContinuous` gradient of a delay model with a random effect
/// (the conditional modes on the second-order pass, the gradient's adjoint on the third) against
/// central differences of the objective in the lag and in `K`, whose random effect the delayed
/// amount carries; and the same bits at 1 and 8 threads.
#[test]
fn the_laplace_gradient_of_a_delay_model_matches_differences_and_is_thread_invariant() {
    let truth = plan_with_random_effect(&[], OMEGA);
    let population = simulated(&truth, 6, 5);
    let at = plan_with_random_effect(&[("K", 1.1), ("TAU", 0.9)], OMEGA);
    let gradients: Vec<_> = [1, 8]
        .into_iter()
        .map(|threads| {
            mantra_information::population_laplace_nll_implicit_adjoint_gradient(
                &at,
                &population,
                &policy(threads),
            )
            .unwrap()
        })
        .collect();
    let gradient = &gradients[0].gradient.gradient;
    let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&gradient.values),
        bits(&gradients[1].gradient.gradient.values)
    );
    eprintln!("chart {}: {:?}", gradient.chart, gradient.parameters);
    let objective = |plan: &ExecutableModelPlan| {
        mantra_engine::evaluate_population(plan, &population, &policy(1))
            .unwrap()
            .objective_value()
            .unwrap()
    };
    let log = at.fixed_log_coordinates();
    for id in ["K", "TAU"] {
        let i = at
            .fixed_parameter_ids
            .iter()
            .position(|p| p.0 == id)
            .unwrap();
        let g = gradient
            .parameters
            .iter()
            .position(|p| *p == format!("log_{id}"))
            .unwrap();
        let step = 1e-4;
        let moved = |by: f64| {
            let mut z = log.clone();
            z[i] += by;
            objective(&at.with_fixed_log_coordinates(&z).unwrap())
        };
        let difference = (moved(step) - moved(-step)) / (2.0 * step);
        let error = (gradient.values[g] - difference).abs() / difference.abs().max(1.0);
        eprintln!(
            "d/dlog {id}: adjoint {}, difference {difference}, relative {error:.2e}",
            gradient.values[g]
        );
        assert!(error < 1e-5, "{id}: {error:e}");
    }
}

/// Issue #22, DDE slice 2: parameter recovery through the library fit at its defaults
/// (`LaplaceContinuous`, the default optimizer) for a delay model with a random effect, from a
/// start moved off the truth.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn a_laplace_fit_recovers_a_delay_model_with_a_random_effect() {
    let truth = plan_with_random_effect(&[], OMEGA);
    let population = simulated(&truth, 32, 22);
    let start = plan_with_random_effect(
        &[("K", 1.25), ("KOUT", 0.8), ("IC50", 1.3), ("TAU", 1.15)],
        0.1,
    );
    let config = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };
    let begun = std::time::Instant::now();
    let fit = fit_with_optimizer(
        OptimizerKind::default_kind(),
        &start,
        &population,
        &policy(1),
        &config,
    )
    .unwrap();
    eprintln!(
        "{}: converged {} after {} iterations in {:.1} s, objective {}",
        fit.optimizer,
        fit.converged,
        fit.iterations.len(),
        begun.elapsed().as_secs_f64(),
        fit.objective
    );
    assert_eq!(
        fit.population_evaluation.objective_name,
        mantra_model::LAPLACE_CONTINUOUS_NAME
    );
    assert!(fit.converged, "the fit did not converge");
    let at_truth = mantra_engine::evaluate_population(&truth, &population, &policy(1))
        .unwrap()
        .objective_value()
        .unwrap();
    eprintln!("objective at the truth {at_truth}");
    assert!(
        fit.objective <= at_truth,
        "{} above the truth's {at_truth}",
        fit.objective
    );
    for (id, truth) in TRUTH {
        let found = fit
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value;
        eprintln!("{id}: {found} (truth {truth})");
        assert!(
            (found - truth).abs() <= 0.12 * truth,
            "{id}: {found} against the truth {truth}"
        );
    }
    let block = &fit.model.random_effects[0];
    let omega = match &block.covariance_cholesky {
        Some(factor) => factor[0][0] * factor[0][0],
        None => block.covariance[0][0],
    };
    eprintln!("omega: {omega} (truth {OMEGA})");
    assert!(
        (omega / OMEGA - 1.0).abs() < 0.6,
        "omega {omega} against the truth {OMEGA}"
    );
}

/// Issue #22, DDE slice 2: the library fit itself, at the default optimizer and objective. The
/// plan has no random effect, so the objective is `FixedEffectsLikelihood`; the fitter's
/// second-order pass (its curvature and final Hessian) is the carried delayed driver. It reaches
/// the first-order fit's estimate above, and the same bits at 1 and 8 threads.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_library_fit_of_a_delay_model_is_fixed_effects_likelihood_and_thread_invariant() {
    let start = plan_with(&[("K", 1.3), ("KOUT", 0.7), ("IC50", 1.5), ("TAU", 1.2)]);
    let population = population();
    let optimizer = OptimizerKind::default_kind();
    let config = FitConfig {
        max_iterations: 100,
        ..FitConfig::default()
    };
    let fits: Vec<_> = [1, 8]
        .into_iter()
        .map(|threads| {
            fit_with_optimizer(optimizer, &start, &population, &policy(threads), &config).unwrap()
        })
        .collect();
    let fit = &fits[0];
    eprintln!(
        "{}: converged {} after {} iterations, objective {}, metric {}",
        fit.optimizer,
        fit.converged,
        fit.iterations.len(),
        fit.objective,
        fit.metric
    );
    assert_eq!(
        fit.population_evaluation.objective_name,
        mantra_model::FIXED_EFFECTS_LIKELIHOOD_NAME
    );
    assert!(fit.converged, "the fit did not converge");
    for (id, truth) in TRUTH {
        let found = fit
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value;
        eprintln!("{id}: {found} (truth {truth})");
        assert!(
            (found - truth).abs() <= 0.02 * truth,
            "{id}: {found} against the truth {truth}"
        );
    }
    let other = &fits[1];
    assert_eq!(fit.objective.to_bits(), other.objective.to_bits());
    let bits = |model: &mantra_model::ScientificModel| {
        model
            .parameters
            .iter()
            .map(|p| p.value.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(&fit.model), bits(&other.model));
}
