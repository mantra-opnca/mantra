//! Every workload that hands its solves to an installed back end, with one and without: the results
//! are the same bytes, and the back end solved something. The back end is the device's own source
//! compiled as C.
#![cfg(unix)]

#[path = "../support/host_c.rs"]
mod host_c;

use std::path::Path;
use std::sync::Arc;

use host_c::HostCompiler;
use mantra_data::SegmentedPopulation;
use mantra_engine::ode_batch::Installed;
use mantra_engine::simulate::{simulate_population_stochastic, SimulationConfig};
use mantra_fit::{
    AscentRule, FitConfig, ImportanceEmPolicy, ImportanceSamplingPolicy, OptimizerKind,
    PopulationObjective,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    RuntimePolicy,
};
use serde_json::{json, Value};

fn example(name: &str, subjects: usize) -> (ExecutableModelPlan, SegmentedPopulation) {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/models")
        .join(name);
    let read = |file: &str| std::fs::read(directory.join(file)).unwrap();
    let plan = load_model_package(&read("model.json"))
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events = mantra_data::load_event_document(&read("events.json"))
        .unwrap()
        .document;
    let mut events = mantra_data::compile_event_document(&events).unwrap();
    events.subjects.truncate(subjects);
    (plan, events)
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        generic_ode_solver: GenericOdeSolverPolicy {
            value_only: GenericOdeSolverMethod::Tsit45Jet,
            ..Default::default()
        },
        ..Default::default()
    }
}

/// A result without its wall times.
fn untimed(mut value: Value) -> Value {
    fn walk(value: &mut Value) {
        match value {
            Value::Object(map) => {
                map.retain(|key, _| !key.ends_with("seconds"));
                map.values_mut().for_each(walk);
            }
            Value::Array(items) => items.iter_mut().for_each(walk),
            _ => {}
        }
    }
    walk(&mut value);
    value
}

fn hold(name: &'static str, run: impl Fn() -> Value) {
    let installed = Installed::new(Arc::new(HostCompiler {
        name,
        ..Default::default()
    }));
    let alone = untimed(run());
    let batched = untimed(installed.run(&run));
    let report = installed.report();
    println!("{name}: {report:?}");
    assert!(
        alone == batched,
        "{name}: the installed back end moved the result"
    );
    assert!(report.solved > 0, "{name}: no item reached the back end");
}

fn fit(name: &str, optimizer: OptimizerKind, config: FitConfig) -> impl Fn() -> Value {
    let (plan, population) = example(name, 12);
    move || {
        let stage = mantra_fit::stage::fit_stage(
            "stage",
            optimizer,
            &plan,
            &population,
            &policy(),
            &config,
        )
        .unwrap();
        serde_json::to_value(&stage).unwrap()
    }
}

fn evaluation() -> ImportanceSamplingPolicy {
    ImportanceSamplingPolicy {
        draws: 60,
        minimum_effective_sample_size: 2.0,
        ..Default::default()
    }
}

#[test]
fn a_simulation_is_the_same_bytes() {
    let (plan, population) = example("indirect-response-type-1", 4);
    for capture_failures in [false, true] {
        let config = SimulationConfig {
            replicates: 5,
            capture_failures,
            generic_ode_solver: policy().generic_ode_solver,
            ..Default::default()
        };
        hold(
            if capture_failures {
                "simulate-captured"
            } else {
                "simulate"
            },
            || {
                let report =
                    simulate_population_stochastic(&plan, &population, &config, &policy(), "hash");
                serde_json::to_value(report.unwrap()).unwrap()
            },
        );
    }
}

#[test]
fn an_importance_sampling_evaluation_is_the_same_bytes() {
    let config = FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingContinuous,
        importance_sampling: Some(evaluation()),
        ..Default::default()
    };
    hold(
        "importance",
        fit(
            "indirect-response-type-1",
            OptimizerKind::ImportanceSampling,
            config,
        ),
    );
}

#[test]
fn an_importance_em_fit_is_the_same_bytes() {
    let config = FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingEm,
        importance_em: Some(ImportanceEmPolicy {
            draws: 40,
            ascent: AscentRule {
                maximum_draws: 80,
                ..Default::default()
            },
            iterations: 2,
            final_evaluation: evaluation(),
            ..Default::default()
        }),
        ..Default::default()
    };
    hold(
        "importance-em",
        fit(
            "indirect-response-type-1",
            OptimizerKind::ImportanceEm,
            config,
        ),
    );
}

#[test]
fn a_support_distribution_is_the_same_bytes() {
    let (plan, _) = example("tolerance-moderator", 1);
    let effects = plan.eta_dimension();
    let config = FitConfig {
        population_objective: PopulationObjective::DiscreteMixingContinuous,
        support_distribution: serde_json::from_value(json!({
            "box": {"lower": vec![-0.6; effects], "upper": vec![0.6; effects]},
            "initial_points": 32,
            "probes": 16,
            "grid": {"max_cycles": 3},
            "shared": {"max_rounds": 1, "steps": 1},
        }))
        .unwrap(),
        max_iterations: 2,
        ..Default::default()
    };
    hold(
        "npag",
        fit("tolerance-moderator", OptimizerKind::Npag, config),
    );
}

/// Two experiments a candidate, a constraint some candidates break and rules some fail: every
/// status a candidate's own evaluation gives, from one batch.
#[test]
fn a_virtual_patient_cohort_is_the_same_bytes() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model = std::fs::read(root.join("fixtures/reactions/binding.model.json")).unwrap();
    let package = load_model_package(&model).unwrap().package;
    let experiment = |id: &str| {
        json!({
            "id": id, "condition": "baseline", "split": "calibration",
            "initial_state": {"policy": "declared"}, "interventions": [],
            "outputs": [{"endpoint": "COMPLEX", "times": [0.5, 2.0, 8.0, 40.0]}]
        })
    };
    let protocol = serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "binding-cohort",
        "context_of_use": {"question": "Which constants bind?", "intended_outputs": ["complex"]},
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": [experiment("start"), experiment("again")]
    }))
    .unwrap();
    let request = serde_json::from_value(json!({
        "schema_version": "mantra.qsp-cohort-request/v1alpha1",
        "axes": [
            {"parameter": "KON", "unit": "L/(nmol.h)", "lower": 0.05, "upper": 5.0,
             "measure": {"kind": "uniform", "chart": "log"}},
            {"parameter": "KOFF", "unit": "1/h", "lower": 0.02, "upper": 2.0,
             "measure": {"kind": "log_normal", "median": 0.2, "sd_log": 1.5}}
        ],
        "constraints": [{
            "id": "affinity",
            "expression": {"op": "divide",
                           "numerator": {"op": "fixed", "id": "KOFF"},
                           "denominator": {"op": "fixed", "id": "KON"}},
            "upper": 2.0
        }],
        "rules": [
            {"id": "late_complex", "experiment": "start", "endpoint": "COMPLEX",
             "read": {"kind": "at", "time": 40.0}, "lower": 1.0, "upper": 2.2},
            {"id": "early_peak", "experiment": "again", "endpoint": "COMPLEX",
             "read": {"kind": "maximum_over", "times": [0.5, 2.0]}, "lower": 0.6}
        ],
        "candidates": 40,
        "seed": 11
    }))
    .unwrap();
    hold("cohort", || {
        let run = mantra_qsp::cohort::run(&package, &protocol, &request, &policy()).unwrap();
        json!({"report": run.report, "ledger": String::from_utf8(run.ledger).unwrap()})
    });
}

#[test]
fn a_plan_with_no_batched_form_is_refused_by_name() {
    let (plan, population) = example("one-compartment-oral", 2);
    let installed = Installed::new(Arc::new(HostCompiler::default()));
    let config = SimulationConfig {
        generic_ode_solver: policy().generic_ode_solver,
        ..Default::default()
    };
    let refused = installed
        .run(|| simulate_population_stochastic(&plan, &population, &config, &policy(), "hash"))
        .unwrap_err()
        .to_string();
    assert!(
        refused.contains("host C does not run this model"),
        "{refused}"
    );
}
