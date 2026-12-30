//! Every workload whose items are each one observation term, on a closed form, with a back end of
//! whole terms installed and without (issue #480): the results are the same bytes, and the back
//! end gave the terms. The back end is the device's own source compiled as C.
#![cfg(unix)]

#[allow(dead_code)]
#[path = "../support/host_c.rs"]
mod host_c;
#[path = "../support/host_values.rs"]
mod host_values;

use std::path::Path;
use std::sync::Arc;

use host_c::HostCompiler;
use host_values::HostValues;
use mantra_data::SegmentedPopulation;
use mantra_engine::ode_batch::{Installed, OdeBatchReport};
use mantra_fit::{
    AscentRule, FitConfig, ImportanceEmPolicy, ImportanceSamplingPolicy, OptimizerKind,
    PopulationObjective,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};

const ORAL: &str = "one-compartment-oral";
const INFUSION: &str = "one-compartment-iv-infusion";

fn example(name: &str, subjects: usize) -> (ExecutableModelPlan, SegmentedPopulation) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    // An example by its name, or a fixture by `fixtures/<stem>`.
    let (model, events) = match name.strip_prefix("fixtures/") {
        Some(_) => (format!("{name}.model.json"), format!("{name}.events.json")),
        None => (
            format!("examples/models/{name}/model.json"),
            format!("examples/models/{name}/events.json"),
        ),
    };
    let read = |file: &str| std::fs::read(root.join(file)).unwrap();
    let plan = load_model_package(&read(&model))
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events = mantra_data::load_event_document(&read(&events))
        .unwrap()
        .document;
    let mut events = mantra_data::compile_event_document(&events).unwrap();
    events.subjects.truncate(subjects);
    let plan = mantra_engine::covariates::bind_series_backed_covariates(plan, &events.declarations);
    (plan.unwrap(), events)
}

/// A result without its wall times and the thread count it records.
fn untimed(mut value: Value) -> Value {
    fn walk(value: &mut Value) {
        match value {
            Value::Object(map) => {
                map.retain(|key, _| !key.ends_with("seconds") && key != "threads");
                map.values_mut().for_each(walk);
            }
            Value::Array(items) => items.iter_mut().for_each(walk),
            _ => {}
        }
    }
    walk(&mut value);
    value
}

fn installed(name: &'static str) -> Arc<Installed> {
    let solver = Arc::new(HostCompiler {
        name,
        ..Default::default()
    });
    Installed::with_values(solver, Arc::new(HostValues(name)))
}

/// `run` alone and under the back end at 1, 2, 8 and all threads: one result, and one count of
/// what the back end gave whatever ran at once.
fn held(name: &'static str, run: impl Fn(&RuntimePolicy) -> Value) -> OdeBatchReport {
    let alone = untimed(run(&RuntimePolicy::default()));
    let mut counts: Option<OdeBatchReport> = None;
    for num_threads in [Some(1), Some(2), Some(8), None] {
        let policy = RuntimePolicy {
            num_threads,
            ..Default::default()
        };
        let installed = installed(name);
        let batched = untimed(installed.run(|| run(&policy)));
        assert!(
            alone == batched,
            "{name}: the installed back end moved the result at {num_threads:?} threads"
        );
        let report = OdeBatchReport {
            seconds: [0.0; 3],
            ..installed.report()
        };
        println!("{name}: {report:?}");
        assert!(report.scored > 0, "{name}: no term reached the back end");
        assert_eq!(report.scored, report.solved, "{name}: {report:?}");
        let first = counts.get_or_insert_with(|| report.clone());
        assert_eq!(*first, report, "{name}: {num_threads:?} threads");
    }
    counts.expect("a run")
}

fn stage(
    name: &'static str,
    example_name: &str,
    subjects: usize,
    optimizer: OptimizerKind,
    config: &FitConfig,
) -> OdeBatchReport {
    let (plan, population) = example(example_name, subjects);
    held(name, |policy| {
        let stage =
            mantra_fit::stage::fit_stage(name, optimizer, &plan, &population, policy, config);
        serde_json::to_value(stage.unwrap()).unwrap()
    })
}

fn evaluation() -> ImportanceSamplingPolicy {
    ImportanceSamplingPolicy {
        draws: 60,
        minimum_effective_sample_size: 2.0,
        ..Default::default()
    }
}

/// Every draw of every subject is the back end's, but each subject's first, which the engine
/// evaluates as well, and no draw is the engine's alone.
#[test]
fn an_importance_sampling_evaluation_of_a_closed_form_is_the_same_bytes() {
    let config = FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingContinuous,
        importance_sampling: Some(evaluation()),
        ..Default::default()
    };
    for (name, example_name) in [("values-importance", ORAL), ("values-infusion", INFUSION)] {
        let report = stage(
            name,
            example_name,
            6,
            OptimizerKind::ImportanceSampling,
            &config,
        );
        assert_eq!(
            (report.solved, report.checked, report.engine.len()),
            (6 * 60, 6, 0),
            "{name}: {report:?}"
        );
    }
}

/// The kernels the engine seeds an item of (issue #480): a mammillary model by its modes, with
/// and without a depot and under an infusion, and Michaelis-Menten elimination. Every draw is
/// the back end's as above.
#[test]
fn an_importance_sampling_evaluation_of_every_stepped_kernel_is_the_same_bytes() {
    let config = FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingContinuous,
        importance_sampling: Some(evaluation()),
        ..Default::default()
    };
    for (name, example_name) in [
        ("values-two-compartment", "two-compartment-iv"),
        ("values-two-compartment-oral", "two-compartment-oral"),
        ("values-three-compartment", "three-compartment-iv-infusion"),
        ("values-michaelis-menten", "michaelis-menten-elimination"),
    ] {
        let report = stage(
            name,
            example_name,
            6,
            OptimizerKind::ImportanceSampling,
            &config,
        );
        assert_eq!(
            (report.solved, report.checked, report.engine.len()),
            (6 * 60, 6, 0),
            "{name}: {report:?}"
        );
    }
}

#[test]
fn an_importance_em_fit_of_a_closed_form_is_the_same_bytes() {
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
    let report = stage(
        "values-importance-em",
        ORAL,
        6,
        OptimizerKind::ImportanceEm,
        &config,
    );
    assert!(report.engine.is_empty(), "{report:?}");
}

#[test]
fn a_support_distribution_of_a_closed_form_is_the_same_bytes() {
    let config = FitConfig {
        population_objective: PopulationObjective::DiscreteMixingContinuous,
        support_distribution: serde_json::from_value(json!({
            "box": {"lower": vec![-0.6; 3], "upper": vec![0.6; 3]},
            "initial_points": 32,
            "probes": 16,
            "grid": {"max_cycles": 3},
            "shared": {"max_rounds": 1, "steps": 1},
        }))
        .unwrap(),
        max_iterations: 2,
        ..Default::default()
    };
    stage("values-npag", ORAL, 4, OptimizerKind::Npag, &config);
}

/// SAEM's sweeps are the back end's; its second-order passes have no batched closed form and are
/// the engine's.
#[test]
fn a_saem_fit_of_a_closed_form_is_the_same_bytes() {
    let config = FitConfig {
        population_objective: PopulationObjective::StochasticApproximationEm,
        saem: Some(mantra_fit::SaemPolicy {
            seed: 480,
            chains: 2,
            initial_sweeps: 2,
            adaptation_iterations: 2,
            burn_in_iterations: 2,
            accumulation_iterations: 2,
            retained_iterations: 2,
            stationarity_test: false,
            marginal_evaluation: false,
            ..Default::default()
        }),
        ..Default::default()
    };
    let (plan, population) = example(ORAL, 5);
    let alone = |policy: &RuntimePolicy| {
        let optimizer = OptimizerKind::Saem;
        let stage =
            mantra_fit::stage::fit_stage("saem", optimizer, &plan, &population, policy, &config);
        untimed(serde_json::to_value(stage.unwrap()).unwrap())
    };
    let first = alone(&RuntimePolicy::default());
    let mut counts = None;
    for num_threads in [Some(1), Some(8)] {
        let policy = RuntimePolicy {
            num_threads,
            ..Default::default()
        };
        let installed = installed("values-saem");
        assert!(installed.run(|| alone(&policy)) == first, "{num_threads:?}");
        let report = OdeBatchReport {
            seconds: [0.0; 3],
            ..installed.report()
        };
        println!("values-saem: {report:?}");
        assert!(
            report.scored > 0 && report.scored == report.solved,
            "{report:?}"
        );
        // Nothing but a derivative pass is the engine's: the M-step's are, uncounted where the
        // step asks for no batch of them.
        let passes = "a closed form's derivative passes have no batched form";
        assert!(report.engine.keys().all(|why| why == passes), "{report:?}");
        let first = counts.get_or_insert_with(|| report.clone());
        assert_eq!(*first, report, "{num_threads:?} threads");
    }
}

/// A proper prior on every coordinate of the oral example.
fn oral_prior() -> Box<mantra_fit::population_prior::PopulationPriorDocument> {
    let lognormal = |parameter: &str, mean: f64| {
        json!({"kind": "scalar", "parameter": parameter, "measure": "natural",
               "family": {"kind": "lognormal", "mu": mantra_types::math::ln(mean), "sigma": 0.3}})
    };
    let mut factors: Vec<Value> = [
        ("CL", 4.0),
        ("V", 20.0),
        ("Ka", 1.2),
        ("SIGMA_ADD", 0.05),
        ("SIGMA_PROP", 0.1),
    ]
    .map(|(parameter, mean)| lognormal(parameter, mean))
    .into();
    factors.push(json!({
        "kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
        "input": {"convention": "mode", "df": 8.0,
                  "matrix": [[0.09, 0.0, 0.0], [0.0, 0.09, 0.0], [0.0, 0.0, 0.16]]}
    }));
    let document = json!({
        "schema_version": mantra_fit::population_prior::POPULATION_PRIOR_SCHEMA,
        "factors": factors
    });
    Box::new(serde_json::from_value(document).unwrap())
}

/// The Metropolis-within-Gibbs sampler's sweeps of the subjects' chains and its population
/// blocks' readings.
#[test]
fn a_gibbs_sample_of_a_closed_form_is_the_same_bytes() {
    let config = FitConfig {
        population_objective: PopulationObjective::BayesianJointContinuous,
        population_prior: Some(oral_prior()),
        posterior_sampling: Some(mantra_fit::posterior_sampling::PosteriorSamplingPolicy {
            seed: 480,
            chains: 2,
            warmup: 4,
            draws: 4,
            retain_latent: true,
            ..Default::default()
        }),
        ..Default::default()
    };
    let (plan, population) = example(ORAL, 4);
    let run = |policy: &RuntimePolicy| {
        let optimizer = OptimizerKind::MetropolisGibbs;
        let stage =
            mantra_fit::stage::fit_stage("gibbs", optimizer, &plan, &population, policy, &config);
        untimed(serde_json::to_value(stage.unwrap()).unwrap())
    };
    let first = run(&RuntimePolicy::default());
    let mut counts = None;
    for num_threads in [Some(1), Some(8)] {
        let policy = RuntimePolicy {
            num_threads,
            ..Default::default()
        };
        let installed = installed("values-gibbs");
        assert!(installed.run(|| run(&policy)) == first, "{num_threads:?}");
        let report = OdeBatchReport {
            seconds: [0.0; 3],
            ..installed.report()
        };
        println!("values-gibbs: {report:?}");
        assert!(report.scored > 0, "{report:?}");
        let first = counts.get_or_insert_with(|| report.clone());
        assert_eq!(*first, report, "{num_threads:?} threads");
    }
}

#[test]
fn a_held_out_density_of_a_closed_form_is_the_same_bytes() {
    use mantra_fit::geometric_uncertainty::coordinates_of;
    use mantra_fit::posterior_sampling::{held_out_density, HeldOutParameters};
    let (plan, population) = example(ORAL, 5);
    let base = coordinates_of(&plan).unwrap();
    let draws: Vec<Vec<f64>> = (0..9)
        .map(|s| {
            let moved = |(j, c): (usize, &f64)| c + 0.02 * ((s * 7 + j * 3) % 5) as f64;
            base.iter().enumerate().map(moved).collect()
        })
        .collect();
    let request = serde_json::from_value(json!({
        "schema_version": "mantra.held-out-density-request/v1alpha1",
        "seed": 480, "effect_draws": 7,
        "proposal": {"kind": "student_t", "degrees_of_freedom": 4.0},
        "proposal_scale": 1.0,
        "minimum_effective_sample_size": 2.0
    }))
    .unwrap();
    held("values-held-out", |policy| {
        let of = |parameters| {
            held_out_density(&plan, &population, policy, parameters, &request).unwrap()
        };
        json!([
            of(HeldOutParameters::Draws(&draws)),
            of(HeldOutParameters::Point)
        ])
    });
}

/// The Louis information's sweeps are the back end's and its score passes the engine's.
#[test]
fn the_louis_information_of_a_closed_form_is_the_same_bytes() {
    use mantra_information::louis::{
        complete_data_louis_information, LatentCentering, LouisRequest,
    };
    let (plan, population) = example(ORAL, 3);
    let request = LouisRequest {
        chains: 2,
        burn_in_sweeps: 4,
        draws: 6,
        ..Default::default()
    };
    let run = |policy: &RuntimePolicy| {
        let centering = LatentCentering::none();
        let louis =
            complete_data_louis_information(&plan, &population, policy, &centering, &request);
        untimed(serde_json::to_value(louis.unwrap()).unwrap())
    };
    let first = run(&RuntimePolicy::default());
    for num_threads in [Some(1), Some(8)] {
        let policy = RuntimePolicy {
            num_threads,
            ..Default::default()
        };
        let installed = installed("values-louis");
        assert!(installed.run(|| run(&policy)) == first, "{num_threads:?}");
        let report = installed.report();
        assert!(
            report.scored > 0 && report.scored == report.solved,
            "{report:?}"
        );
    }
}

/// A linear system by the matrix exponential: its step's arms are recorded as items meet them,
/// and every draw is still the back end's at any number of threads.
#[test]
fn an_importance_sampling_evaluation_of_a_matrix_exponential_is_the_same_bytes() {
    let config = FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingContinuous,
        importance_sampling: Some(evaluation()),
        ..Default::default()
    };
    for (name, fixture) in [
        (
            "values-matrix",
            "fixtures/two_compartment_matrix_exponential",
        ),
        (
            "values-metabolite",
            "fixtures/parent_metabolite_enterohepatic",
        ),
    ] {
        let optimizer = OptimizerKind::ImportanceSampling;
        let report = stage(name, fixture, 6, optimizer, &config);
        assert!(report.engine.is_empty(), "{name}: {report:?}");
    }
}

/// A closed form the back end has no form of is refused by name, and so is a workload of a
/// closed form that has no batch of whole terms.
#[test]
fn a_closed_form_with_no_batched_form_is_refused_by_name() {
    let config = FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingContinuous,
        importance_sampling: Some(evaluation()),
        ..Default::default()
    };
    let (plan, population) = example("transit-absorption", 3);
    let policy = RuntimePolicy::default();
    let optimizer = OptimizerKind::ImportanceSampling;
    let refused = installed("values-refused").run(|| {
        mantra_fit::stage::fit_stage("refused", optimizer, &plan, &population, &policy, &config)
    });
    let said = refused.unwrap_err().to_string();
    assert!(
        said.contains("does not run this model") && said.contains("has no batched closed form"),
        "{said}"
    );
}

/// A simulation of a closed form (issue #480): each replicate's predictions are the back end's,
/// the residual draws the engine's on its keyed streams, and the report the same bytes at any
/// number of threads.
#[test]
fn a_simulation_of_a_closed_form_is_the_same_bytes() {
    for (name, example_name) in [
        ("values-simulate", ORAL),
        ("values-simulate-infusion", INFUSION),
        ("values-simulate-modes", "two-compartment-oral"),
        (
            "values-simulate-matrix",
            "fixtures/two_compartment_matrix_exponential",
        ),
    ] {
        let (plan, population) = example(example_name, 6);
        let config = mantra_engine::simulate::SimulationConfig {
            replicates: 3,
            ..Default::default()
        };
        let report = held(name, |policy| {
            let report = mantra_engine::simulate::simulate_population_stochastic(
                &plan,
                &population,
                &config,
                policy,
                "hash",
            );
            serde_json::to_value(report.unwrap()).unwrap()
        });
        assert!(report.engine.is_empty(), "{name}: {report:?}");
    }
}
