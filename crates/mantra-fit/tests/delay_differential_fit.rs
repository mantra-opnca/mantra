//! Issue #22, DDE slice 1: a fixed-effects fit of a model whose dynamics read a delayed state.
//!
//! The model (`validation/differential_classes/fixtures/dde/delayed_inhibition.model.json`) is a
//! one-compartment bolus whose amount inhibits the production of a response `TAU` hours later:
//! `R' = KOUT (R0 IC50 / (IC50 + A(t - TAU)) - R)`, with the amount's history zero before the
//! dose. Four subjects are dosed 5 to 40 mg and observed in both states at times clear of the
//! breakpoints the lag moves.
//!
//! The model has no random effect, so its objective is `FixedEffectsLikelihood`, the records'
//! likelihood. The marginal fitters reach it through the conditional Hessian, a second-order
//! pass slice 1 does not carry, and refuse by name. The fit here is the same objective at first
//! order: the production observation term and its gradient
//! (`mantra_engine::observation_nll_joint_gradient`, at an empty random-effect vector) summed over
//! subjects through the execution layer, minimized by the production `lbfgs`
//! (`mantra_fit::objective_line_search`). It estimates every parameter, the lag and the residual
//! scales included; a gradient that missed the lag's jump correction (`dy/dTAU` 0.72 to 1.04 off
//! in the spike) would stop away from the truth. The same fit at 1, 2 and 8 threads returns the
//! same bits.

use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation};
use mantra_exec::Axis;
use mantra_fit::objective_line_search::minimize_by_line_search;
use mantra_fit::rtr_core::{ManifoldObjective, ObjectiveEvaluation};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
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

    // The marginal fitters read the second-order pass and refuse by name.
    let refused = fit_with_optimizer(
        OptimizerKind::Lbfgs,
        &start,
        &population,
        &policy(1),
        &FitConfig::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        refused.contains("does not carry delayed state reads"),
        "{refused}"
    );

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
