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
use mantra_engine::ode_batch::{Installed, OdeBatchOrder, OdeBatchReport};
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
    let directory = Path::new("examples/models").join(name);
    package(
        &directory.join("model.json"),
        &directory.join("events.json"),
        subjects,
    )
}

fn package(
    model: &Path,
    events: &Path,
    subjects: usize,
) -> (ExecutableModelPlan, SegmentedPopulation) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    package_of(&std::fs::read(root.join(model)).unwrap(), events, subjects)
}

fn package_of(
    model: &[u8],
    events: &Path,
    subjects: usize,
) -> (ExecutableModelPlan, SegmentedPopulation) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let read = |file: &Path| std::fs::read(root.join(file)).unwrap();
    let plan = load_model_package(model)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events = mantra_data::load_event_document(&read(events))
        .unwrap()
        .document;
    let mut events = mantra_data::compile_event_document(&events).unwrap();
    events.subjects.truncate(subjects);
    let plan = mantra_engine::covariates::bind_series_backed_covariates(plan, &events.declarations);
    (plan.unwrap(), events)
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

/// As [`hold`], for work whose items are observation terms: the back end scores them all.
fn hold_scored(name: &'static str, run: impl Fn() -> Value) {
    let report = held(name, run);
    assert!(report.scored > 0, "{name}: no item was scored");
    assert_eq!(report.scored, report.solved, "{name}: {report:?}");
}

fn hold(name: &'static str, run: impl Fn() -> Value) {
    held(name, run);
}

fn held(name: &'static str, run: impl Fn() -> Value) -> OdeBatchReport {
    let installed = Installed::new(Arc::new(HostCompiler {
        name,
        ..Default::default()
    }));
    let alone = untimed(run());
    // Timed part by part, which moves nothing either.
    let split = mantra_exec::split::Split::new();
    let batched = untimed(split.run(|| installed.run(&run)));
    let timed = |name| split.parts().iter().any(|part| part.name == name);
    assert!(
        timed("batch: request") && timed("batch: back end"),
        "{name}"
    );
    let report = installed.report();
    println!("{name}: {report:?}");
    assert!(
        alone == batched,
        "{name}: the installed back end moved the result"
    );
    assert!(report.solved > 0, "{name}: no item reached the back end");
    report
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

/// A right-hand side that reads `asin`, `atan`, `lgamma`, `digamma` and `trigamma` of its state
/// (issue #480: they had no device form and such a model was refused). Fails for a back end that
/// refuses one of them, and for a wrong coefficient of `atan`; `tests/host_bits.rs` is what holds
/// each port to the last bit.
#[test]
fn a_right_hand_side_of_the_inverse_and_gamma_functions_is_the_same_bytes() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let directory = Path::new("examples/models/indirect-response-type-1");
    let mut model: Value =
        serde_json::from_slice(&std::fs::read(root.join(directory).join("model.json")).unwrap())
            .unwrap();
    let derivative = &mut model["scientific_model"]["components"][0]["derivatives"][0];
    // The drug's concentration over its IC50: it has no unit and is not negative, so `x / (1 + x)`
    // is inside `asin`'s domain and `1 + x` inside the gamma functions'.
    let amount = json!({"op": "state", "id": "A"});
    let volume = json!({"op": "fixed", "id": "V"});
    let x = json!({
        "op": "divide",
        "numerator": {"op": "divide", "numerator": amount, "denominator": volume},
        "denominator": {"op": "individual", "id": "IC50_i"},
    });
    let above = json!({"op": "add", "args": [{"op": "constant", "value": 1.0}, x]});
    let terms: Vec<Value> = [
        (
            "asin",
            json!({"op": "divide", "numerator": x, "denominator": above}),
        ),
        ("atan", x.clone()),
        ("lgamma", above.clone()),
        ("digamma", above.clone()),
        ("trigamma", above.clone()),
    ]
    .into_iter()
    .map(|(op, arg)| json!({"op": op, "arg": arg}))
    .collect();
    // A small part of the elimination, so the term has the derivative's unit.
    let rate = json!({
        "op": "divide",
        "numerator": {"op": "individual", "id": "CL_i"},
        "denominator": volume,
    });
    *derivative = json!({
        "op": "subtract",
        "left": derivative.clone(),
        "right": {"op": "multiply", "args": [
            {"op": "constant", "value": 0.001},
            rate,
            amount,
            {"op": "add", "args": terms},
        ]},
    });
    let (plan, population) = package_of(
        &serde_json::to_vec(&model).unwrap(),
        &directory.join("events.json"),
        4,
    );
    let config = SimulationConfig {
        replicates: 3,
        generic_ode_solver: policy().generic_ode_solver,
        ..Default::default()
    };
    let report = held("simulate-functions", || {
        let report = simulate_population_stochastic(&plan, &population, &config, &policy(), "hash");
        serde_json::to_value(report.unwrap()).unwrap()
    });
    assert_eq!(report.engine, Default::default(), "{report:?}");
}

/// A network in the right-hand side reads a covariate that steps at 12 h, between the records:
/// the solves after it run under the new value. Fails for a step that is missed, late or entered
/// by a lane at its start, and for a back end that is left out of it.
#[test]
fn a_covariate_that_steps_within_a_subject_is_the_same_bytes() {
    let fixture = |kind: &str| format!("fixtures/neural_hybrid_ode.{kind}.json");
    let (plan, population) = package(
        Path::new(&fixture("model")),
        Path::new(&fixture("events")),
        6,
    );
    let config = SimulationConfig {
        replicates: 5,
        generic_ode_solver: policy().generic_ode_solver,
        ..Default::default()
    };
    hold("covariate-step", || {
        let report = simulate_population_stochastic(&plan, &population, &config, &policy(), "hash");
        serde_json::to_value(report.unwrap()).unwrap()
    });
}

#[test]
fn an_importance_sampling_evaluation_is_the_same_bytes() {
    let config = FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingContinuous,
        importance_sampling: Some(evaluation()),
        ..Default::default()
    };
    hold_scored(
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
    hold_scored(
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
    hold_scored(
        "npag",
        fit("tolerance-moderator", OptimizerKind::Npag, config),
    );
}

/// A Laplace fit by an optimizer that reads the contracted adjoint (issue #480): every trial's
/// mode searches a pass at a time and every gradient's contracted passes in one batch, at the
/// back end, give the fit the threads give; `rbfgs`' metric and `rtr`'s metric and Hessian are
/// the threads' either way. Fails for a search seeded otherwise, a pass with other directions, or a gradient
/// assembled from another subject's pass.
#[test]
fn a_laplace_fit_by_the_contracted_adjoint_is_the_same_bytes() {
    let laplace = |method: GenericOdeSolverMethod| {
        let mut policy = policy();
        policy.generic_ode_solver.higher_order = method;
        policy.generic_ode_solver.second_order = method;
        policy.generic_ode_solver.first_order = method;
        policy.execution.ode_gradient = mantra_types::OdeGradientRealization::ContractedAdjoint;
        policy
    };
    for (name, optimizer, method) in [
        (
            "laplace-lbfgs",
            OptimizerKind::Lbfgs,
            GenericOdeSolverMethod::Tsit45Jet,
        ),
        (
            "laplace-bfgs",
            OptimizerKind::Bfgs,
            GenericOdeSolverMethod::Vern7Jet,
        ),
        (
            "laplace-rbfgs",
            OptimizerKind::Rbfgs,
            GenericOdeSolverMethod::Tsit45Jet,
        ),
        (
            "laplace-rtr",
            OptimizerKind::Rtr,
            GenericOdeSolverMethod::Tsit45Jet,
        ),
    ] {
        let (plan, population) = example("friberg-myelosuppression", 6);
        let config = FitConfig {
            max_iterations: 3,
            ..Default::default()
        };
        let policy = laplace(method);
        let report = held(name, || {
            let fit =
                mantra_fit::fit_with_optimizer(optimizer, &plan, &population, &policy, &config);
            serde_json::to_value(fit.unwrap()).unwrap()
        });
        assert!(report.engine.is_empty(), "{name}: {report:?}");
    }
}

/// The optimizers that read the forward gradient, which has no batched form: at a back end
/// their mode searches are its passes and their derivatives the threads' (issue #480). Fails for
/// a search the back end seeds or stops otherwise.
#[test]
fn a_laplace_fit_by_the_forward_gradient_searches_its_modes_at_the_back_end() {
    for (name, optimizer) in [
        ("laplace-natural-gradient", OptimizerKind::NaturalGradient),
        ("laplace-fisher", OptimizerKind::Fisher),
        ("laplace-euclidean", OptimizerKind::Euclidean),
        ("laplace-rtr-forward", OptimizerKind::Rtr),
        ("laplace-rbfgs-forward", OptimizerKind::Rbfgs),
    ] {
        let (plan, population) = example("friberg-myelosuppression", 6);
        let config = FitConfig {
            max_iterations: 3,
            ..Default::default()
        };
        let mut policy = policy();
        policy.generic_ode_solver.higher_order = GenericOdeSolverMethod::Tsit45Jet;
        policy.generic_ode_solver.second_order = GenericOdeSolverMethod::Tsit45Jet;
        policy.generic_ode_solver.first_order = GenericOdeSolverMethod::Tsit45Jet;
        held(name, || {
            let fit =
                mantra_fit::fit_with_optimizer(optimizer, &plan, &population, &policy, &config);
            serde_json::to_value(fit.unwrap()).unwrap()
        });
    }
}

/// Without the declared contracted adjoint a Laplace fit at a back end, by an optimizer that
/// reads it, is refused by name before it begins.
#[test]
fn a_laplace_fit_by_the_forward_gradient_is_refused_by_name() {
    let (plan, population) = example("friberg-myelosuppression", 2);
    let installed = Installed::new(Arc::new(HostCompiler::default()));
    let config = FitConfig::default();
    for optimizer in [OptimizerKind::Lbfgs, OptimizerKind::Bfgs] {
        let fit =
            || mantra_fit::fit_with_optimizer(optimizer, &plan, &population, &policy(), &config);
        let refused = installed.run(fit).unwrap_err().to_string();
        assert!(
            refused.contains("--ode-gradient contracted_adjoint"),
            "{optimizer:?}: {refused}"
        );
    }
}

fn binding_package() -> mantra_model::ModelPackage {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model = std::fs::read(root.join("fixtures/reactions/binding.model.json")).unwrap();
    load_model_package(&model).unwrap().package
}

/// The binding model observed in two experiments.
fn binding_protocol() -> mantra_qsp::QspProtocol {
    let experiment = |id: &str| {
        json!({
            "id": id, "condition": "baseline", "split": "calibration",
            "initial_state": {"policy": "declared"}, "interventions": [],
            "outputs": [{"endpoint": "COMPLEX", "times": [0.5, 2.0, 8.0, 40.0]}]
        })
    };
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "binding-cohort",
        "context_of_use": {"question": "Which constants bind?", "intended_outputs": ["complex"]},
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": [experiment("start"), experiment("again")]
    }))
    .unwrap()
}

fn binding_axes() -> Value {
    json!([
        {"parameter": "KON", "unit": "L/(nmol.h)", "lower": 0.05, "upper": 5.0,
         "measure": {"kind": "uniform", "chart": "log"}},
        {"parameter": "KOFF", "unit": "1/h", "lower": 0.02, "upper": 2.0,
         "measure": {"kind": "log_normal", "median": 0.2, "sd_log": 1.5}}
    ])
}

fn affinity() -> Value {
    json!([{
        "id": "affinity",
        "expression": {"op": "divide",
                       "numerator": {"op": "fixed", "id": "KOFF"},
                       "denominator": {"op": "fixed", "id": "KON"}},
        "upper": 2.0
    }])
}

fn cohort_request(candidates: usize) -> Value {
    json!({
        "schema_version": "mantra.qsp-cohort-request/v1alpha1",
        "axes": binding_axes(),
        "constraints": affinity(),
        "rules": [
            {"id": "late_complex", "experiment": "start", "endpoint": "COMPLEX",
             "read": {"kind": "at", "time": 40.0}, "lower": 1.0, "upper": 2.2},
            {"id": "early_peak", "experiment": "again", "endpoint": "COMPLEX",
             "read": {"kind": "maximum_over", "times": [0.5, 2.0]}, "lower": 0.6}
        ],
        "candidates": candidates,
        "seed": 11
    })
}

/// `run` alone and at a back end, at one, three and every thread: one result.
/// The last run's report.
fn hold_at_any_threads(
    name: &'static str,
    run: impl Fn(&RuntimePolicy) -> Value,
) -> OdeBatchReport {
    let first = untimed(run(&policy()));
    let mut counts = None;
    for num_threads in [Some(1), Some(2), Some(8), None] {
        let policy = RuntimePolicy {
            num_threads,
            ..policy()
        };
        let report = held(name, || {
            let found = run(&policy);
            assert!(
                untimed(found.clone()) == first,
                "{name}: {num_threads:?} threads"
            );
            found
        });
        // What is counted depends on the work alone, not on what ran at once.
        let counted = OdeBatchReport {
            seconds: [0.0; 3],
            ..report
        };
        let first = counts.get_or_insert_with(|| counted.clone());
        assert_eq!(*first, counted, "{name}: {num_threads:?} threads");
    }
    counts.expect("a run")
}

/// Two experiments a candidate, a constraint some candidates break and rules some fail: every
/// status a candidate's own evaluation gives, from one batch.
#[test]
fn a_virtual_patient_cohort_is_the_same_bytes() {
    let (package, protocol) = (binding_package(), binding_protocol());
    let request = serde_json::from_value(cohort_request(40)).unwrap();
    let bytes = |run: mantra_qsp::cohort::CohortRun| json!({"report": run.report, "ledger": String::from_utf8(run.ledger).unwrap()});
    hold("cohort", || {
        bytes(mantra_qsp::cohort::run(&package, &protocol, &request, &policy()).unwrap())
    });
    // One candidate a batch, batches that end inside the cohort, and all of it in one.
    let whole = bytes(mantra_qsp::cohort::run(&package, &protocol, &request, &policy()).unwrap());
    for solves_at_once in [1, 2, 7, 26, 80, 1000] {
        for threads in [1, 3] {
            let installed = Installed::new(Arc::new(HostCompiler {
                name: "cohort-batches",
                ..Default::default()
            }));
            let policy = RuntimePolicy {
                num_threads: Some(threads),
                ..policy()
            };
            let run = installed.run(|| {
                mantra_qsp::cohort::run_in_batches(
                    &package,
                    &protocol,
                    &request,
                    &policy,
                    solves_at_once,
                )
            });
            assert!(
                bytes(run.unwrap()) == whole,
                "{solves_at_once} solves a batch on {threads} threads moved the cohort"
            );
            assert!(installed.report().solved > 0);
        }
    }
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

/// A simulation with occasion-level effects makes no batch, so with a back end installed it is
/// refused by name; it used to run on the threads and end as if the back end had been used.
#[test]
fn an_occasion_simulation_is_refused_by_name() {
    let (plan, population) = example("iov-occasions", 2);
    let installed = Installed::new(Arc::new(HostCompiler::default()));
    let config = SimulationConfig::default();
    let run = || {
        mantra_engine::simulate_population_occasion_aware_stochastic_with_replicate_models(
            std::slice::from_ref(&plan),
            &population,
            &config,
            &policy(),
            "hash",
        )
    };
    let refused = installed.run(run).unwrap_err().to_string();
    assert!(
        refused.contains("host C does not run this model") && refused.contains("occasion-level"),
        "{refused}"
    );
    // With none installed it runs as it did.
    run().unwrap();
}

/// Candidates past the hold-out are screened or simulated, each in its place.
#[test]
fn a_surrogate_cohort_is_the_same_bytes() {
    let (package, protocol) = (binding_package(), binding_protocol());
    let request = serde_json::from_value(json!({
        "schema_version": "mantra.qsp-surrogate-cohort-request/v1alpha1",
        "cohort": cohort_request(120),
        "pilot": 30,
        "holdout": 10,
        "surrogate": {"length_scales": [0.1, 0.4, 1.6], "sweeps": 2, "nugget": 1e-6, "z": 0.5}
    }))
    .unwrap();
    hold_at_any_threads("surrogate", |policy| {
        let run = mantra_qsp::surrogate::run(&package, &protocol, &request, policy).unwrap();
        let ledger = String::from_utf8(run.ledger).unwrap();
        let rest: Vec<&str> = ledger.lines().skip(41).collect();
        let screened = |l: &&&str| l.contains("surrogate_screened");
        let of_rest = rest.iter().filter(screened).count();
        assert!(of_rest > 0 && of_rest < rest.len(), "{of_rest}");
        json!({"report": run.report, "ledger": ledger})
    });
}

/// Particles that take one attempt and many, proposals outside the support, proposals with no plan
/// (a rate below zero), a second generation on the first's particles, and one that runs out.
#[test]
fn an_abc_sample_is_the_same_bytes_and_counts_no_proposal_past_the_accepted_one() {
    let (package, protocol) = (binding_package(), binding_protocol());
    let rows: Vec<Value> = [
        ("start", 0.5, 1.0),
        ("start", 8.0, 1.9),
        ("again", 40.0, 1.9),
    ]
    .map(|(experiment, time, value)| {
        json!({"experiment": experiment, "endpoint": "COMPLEX", "time": time,
                   "record": {"kind": "observation", "value": value}})
    })
    .into();
    let measurements = serde_json::from_value(json!({
        "schema_version": "mantra.qsp-measurements/v1alpha1",
        "protocol": "binding-cohort",
        "rows": rows
    }))
    .unwrap();
    let request = |tolerances: Value, attempts: usize| {
        let mut axes = binding_axes();
        axes[0]["lower"] = json!(-1.0);
        axes[0]["measure"] = json!({"kind": "uniform", "chart": "natural"});
        serde_json::from_value(json!({
            "schema_version": "mantra.qsp-abc-request/v1alpha1",
            "axes": axes,
            "constraints": affinity(),
            "distance": {"kind": "scaled_euclidean", "scales": {"COMPLEX": 1.0}},
            "schedule": {"kind": "fixed", "tolerances": tolerances},
            "kernel": {"kind": "gaussian", "covariance_scale": 2.0},
            "particles": 25,
            "max_attempts_per_particle": attempts,
            "levels": [0.05, 0.5, 0.95],
            "seed": 5
        }))
        .unwrap()
    };
    for (tolerances, attempts, completes) in [
        (json!([1.2, 0.6]), 300, true),
        (json!([1.2, 0.3]), 6, false),
    ] {
        let request = request(tolerances, attempts);
        hold_at_any_threads("abc", |policy| {
            let report =
                mantra_qsp::abc::run(&package, &protocol, &measurements, &request, policy).unwrap();
            let first = &report.generations[0];
            assert!(
                first.outside_support > 0 && !first.failed.is_empty(),
                "{first:?}"
            );
            assert!(first.simulated > 25, "{first:?}");
            assert_eq!(report.generations.iter().all(|g| g.completed), completes);
            serde_json::to_value(&report).unwrap()
        });
    }
}

#[test]
fn a_sensitivity_of_an_output_is_the_same_bytes() {
    use mantra_qsp::sensitivity::{sensitivity, ProtocolTarget};
    let (package, protocol) = (binding_package(), binding_protocol());
    let target = ProtocolTarget::Output {
        experiment: "again".into(),
        endpoint: "COMPLEX".into(),
        time: 8.0,
    };
    let explored = |design: Value, summary: Value, far: f64, policy: &RuntimePolicy| {
        // `KON` overflows at the far end of its range: a failed point keeps its place.
        let axis = |id: &str, max: f64| {
            json!({"target": {"kind": "parameter", "id": id},
                   "range": {"chart_offset": [-1.0, max]}})
        };
        let request = serde_json::from_value(json!({
            "schema_version": "mantra.surface-exploration-request/v1alpha2",
            "anchor": {"kind": "model"},
            "axes": [axis("KON", far), axis("KOFF", 1.0)],
            "nuisance_treatment": {"kind": "held_at_anchor"},
            "evaluands": [{"id": "q", "kind": "supplied_quantity",
                           "supplied": {"name": target.name(), "likelihood_scale": false}}],
            "design": design,
            "summaries": summary
        }))
        .unwrap();
        let lineage = mantra_explore::Lineage {
            model_sha256: "m".into(),
            events_sha256: "e".into(),
            request_sha256: "r".into(),
            runtime_policy_sha256: "p".into(),
            engine_version: "test".into(),
        };
        sensitivity(
            &package, &protocol, &request, &target, None, policy, lineage,
        )
        .map(|run| json!({"result": run.result, "points": run.exploration.points}))
    };
    for (name, far, design, summary) in [
        (
            "morris",
            900.0,
            json!({"kind": "morris", "scheme": {"kind": "trajectory", "levels": 4, "jump": 2},
                   "trajectories": 8, "seed": 3}),
            json!([{"kind": "morris_elementary_effects", "evaluand": "q"}]),
        ),
        (
            "saltelli",
            2.0,
            json!({"kind": "saltelli_sobol", "log2_points": 3, "replicates": 2, "seed": 3}),
            json!([]),
        ),
        (
            "grid",
            900.0,
            json!({"kind": "tensor_grid", "points_per_axis": 5}),
            json!([]),
        ),
    ] {
        hold_at_any_threads(name, |policy| {
            let found = explored(design.clone(), summary.clone(), far, policy).unwrap();
            let failed = found["points"].to_string().contains("evaluation_failed");
            assert_eq!(failed, far > 2.0, "{name}");
            found
        });
    }
}

/// Every search that scores through the driver: candidates that cannot be solved keep their place
/// and their reason, and the local fits are the threads' own.
#[test]
fn a_cost_search_is_the_same_bytes() {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/models/qsp-ligand-receptor-signal");
    let read = |file: &str| std::fs::read(directory.join(file)).unwrap();
    let package = load_model_package(&read("model.json")).unwrap().package;
    let protocol = serde_json::from_slice(&read("protocol.json")).unwrap();
    let measurements = serde_json::from_slice(&read("measurements.json")).unwrap();
    let request = |search: Option<(&str, Value)>| {
        let mut request: Value = serde_json::from_slice(&read("request-wrc.json")).unwrap();
        request["max_iterations"] = json!(3);
        if let Some((optimizer, search)) = search {
            request["optimizer"] = json!(optimizer);
            request["global_search"] = search;
        }
        serde_json::from_value::<mantra_qsp::QspCalibrationRequest>(request).unwrap()
    };
    let search = |algorithm: Value, evaluations: usize| {
        let mut search = json!({
            "schema_version": "mantra.global-search-request/v1alpha2",
            "algorithm": algorithm,
            "coordinates": [
                {"target": {"kind": "parameter", "id": "KON"}, "range": {"chart_offset": [-1.0, 1.0]}},
                {"target": {"kind": "parameter", "id": "KDEG"}, "range": {"chart_offset": [-1.0, 1.0]}},
                {"target": {"kind": "parameter", "id": "KSYN"}, "range": {"chart": [-2.5, 60.0]}}
            ],
            "held": "package_values", "box_policy": {"kind": "reflect"},
            "budget": {"evaluations": evaluations}, "seed": 480,
            "polish": {"optimizer": "rtr", "representatives": 1,
                       "alternative_optimum_tolerance": 0.01}
        });
        if search["algorithm"]["kind"] != "multistart" {
            search["inventory"] = json!({"cluster_radius": 0.05, "value_quantile": 0.1});
        }
        search
    };
    let ess = |cooperation: Value| {
        json!({"kind": "ess", "refset_size": 5, "diverse_points": 20, "include_package_start": true,
               "go_beyond": true, "stagnation": 20, "proximity": 0.001,
               "local": {"optimizer": "rtr", "first_after": 1, "every": 2, "balance": 0.5,
                         "max_fits": 1, "max_iterations": 2},
               "cooperation": cooperation})
    };
    let multistart = json!({"kind": "multistart", "starts": 30, "include_package_start": true,
                            "same_optimum_radius": 0.001});
    let workers = json!({"other_workers": [{"refset_size": 6, "diverse_points": 20,
                                            "local_every": 3, "balance": 0.0}],
                         "exchange_every": 1, "threshold": 0.5, "cooperative_stagnation": 30});
    for (name, optimizer, search) in [
        ("multistart", "multistart", search(multistart, 31)),
        ("ess", "ess", search(ess(Value::Null), 70)),
        ("cooperative", "ess", search(ess(workers), 110)),
    ] {
        let request = request(Some((optimizer, search)));
        hold_at_any_threads(name, |policy| {
            let result =
                mantra_qsp::fit::fit(&package, &protocol, &measurements, &request, policy).unwrap();
            let search = result.wrc.as_deref().unwrap().search.as_deref().unwrap();
            assert!(!search.report.totals.failed.is_empty(), "{name}");
            serde_json::to_value(&result).unwrap()
        });
    }

    // What has no batch is refused before any work.
    let refused = |request, policy: &RuntimePolicy| {
        let installed = Installed::new(Arc::new(HostCompiler::default()));
        let run = || mantra_qsp::fit::fit(&package, &protocol, &measurements, &request, policy);
        let refused = installed.run(run).unwrap_err().to_string();
        assert_eq!(installed.report(), Default::default());
        refused
    };
    let said = refused(request(None), &policy());
    assert!(said.contains("this request has none"), "{said}");
    let multistart = search(
        json!({"kind": "multistart", "starts": 4, "include_package_start": false,
               "same_optimum_radius": 0.001}),
        4,
    );
    let said = refused(
        request(Some(("multistart", multistart))),
        &RuntimePolicy::default(),
    );
    assert!(said.contains("does not run this model"), "{said}");
}

/// A fit of one step with its uncertainty. That is no fit; only bytes are compared here, so it is
/// taken for one.
fn one_step_fit(
    name: &str,
    subjects: usize,
) -> (
    mantra_model::ModelPackage,
    SegmentedPopulation,
    mantra_fit::FitResult,
) {
    use mantra_fit::uncertainty::{record_parameter_uncertainty, ParameterUncertaintyRequest};
    let (plan, population) = example(name, subjects);
    let model = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/models")
        .join(name)
        .join("model.json");
    let package = load_model_package(&std::fs::read(model).unwrap())
        .unwrap()
        .package;
    let config = FitConfig {
        max_iterations: 1,
        ..Default::default()
    };
    let mut fit =
        mantra_fit::fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy(), &config)
            .unwrap();
    let request = ParameterUncertaintyRequest::default();
    let missing =
        record_parameter_uncertainty(&package, &mut fit, &population, &policy(), &request);
    assert!(missing.is_none(), "{missing:?}");
    fit.converged = true;
    fit.uncertainty.as_mut().unwrap().qualification.qualified = true;
    (package, population, fit)
}

/// A draw bank's draws, a round of redraws of subjects out of the bank's order, and draws whose
/// term is zero or fails, which keep their place and reason.
#[test]
fn a_draw_bank_and_its_redraws_are_the_same_bytes() {
    use mantra_postre::individual::{build_individual_bank, redraw_subjects, TailSubject};
    let (package, population, fit) = one_step_fit("indirect-response-type-1", 7);
    for proposal_scale in [1.0, 60.0] {
        let request = serde_json::from_value(json!({
            "schema_version": "mantra.postre-request/v1alpha1",
            "bank": {"axes": ["CL", "KIN", "IC50"],
                     "design": {"kind": "importance_draws", "draws": 100,
                                "proposal_scale": proposal_scale},
                     "seed": 480}
        }))
        .unwrap();
        hold_at_any_threads("draw-bank", |policy| {
            let inputs = mantra_postre::BankInputs {
                package: &package,
                fit: (&fit).into(),
                population: &population,
                policy,
                parent: None,
            };
            let mut bank = build_individual_bank(&inputs, &request).unwrap();
            let tails: Vec<TailSubject> = [5, 2]
                .map(|index| TailSubject {
                    subject: bank.subjects[index].subject.clone(),
                    index,
                    pareto_k: 1.0,
                    effective_sample_size: 10.0,
                    mean: bank.subjects[index].mode.iter().map(|m| m + 0.1).collect(),
                    covariance: bank.subjects[index].covariance.clone(),
                })
                .into();
            for round in [1, 2] {
                bank = redraw_subjects(&inputs, &bank, &tails, round).unwrap();
            }
            let drawn: Vec<usize> = bank.subjects.iter().map(|s| s.draws.len()).collect();
            assert_eq!(drawn, [100, 100, 300, 100, 100, 300, 100]);
            let without = bank.subjects.iter().flat_map(|s| &s.log_likelihood);
            let without = without.filter(|term| term.is_none()).count();
            assert_eq!(without > 0, proposal_scale > 1.0, "{without}");
            serde_json::to_value(&bank).unwrap()
        });
    }
}

/// Every parameter draw is a plan of its own, and each subject's effect draws follow one another
/// through them. A model with a covariate to bind to each, and far draws that fail.
#[test]
fn a_held_out_density_is_the_same_bytes() {
    use mantra_fit::geometric_uncertainty::coordinates_of;
    use mantra_fit::posterior_sampling::{held_out_density, HeldOutParameters};
    let neural = package(
        Path::new("fixtures/neural_hybrid_ode.model.json"),
        Path::new("fixtures/neural_hybrid_ode.events.json"),
        6,
    );
    for (name, (plan, population), far) in [
        ("held-out", example("indirect-response-type-1", 5), false),
        ("held-out-far", example("indirect-response-type-1", 3), true),
        ("held-out-covariate", neural, false),
    ] {
        let base = coordinates_of(&plan).unwrap();
        let draws: Vec<Vec<f64>> = (0..9)
            .map(|s| {
                let moved = |(j, c): (usize, &f64)| c + 0.02 * ((s * 7 + j * 3) % 5) as f64;
                base.iter().enumerate().map(moved).collect()
            })
            .collect();
        let request = serde_json::from_value(json!({
            "schema_version": "mantra.held-out-density-request/v1alpha1",
            "seed": 480, "effect_draws": if far { 40 } else { 7 },
            "proposal": {"kind": "student_t", "degrees_of_freedom": 4.0},
            "proposal_scale": if far { 300.0 } else { 1.0 },
            "minimum_effective_sample_size": 2.0
        }))
        .unwrap();
        hold_at_any_threads(name, |policy| {
            let of = |parameters| {
                held_out_density(&plan, &population, policy, parameters, &request).unwrap()
            };
            let report = of(HeldOutParameters::Draws(&draws));
            let subjects = report.subjects.iter();
            let lost: usize = subjects.map(|s| s.zero_weight_draws + s.failed_draws).sum();
            assert_eq!(lost + report.failures.len() > 0, far, "{lost}");
            json!([report, of(HeldOutParameters::Point)])
        });
    }
}

/// A proper prior on every coordinate of the friberg example.
fn friberg_prior() -> Box<mantra_fit::population_prior::PopulationPriorDocument> {
    let lognormal = |parameter: &str, mean: f64| {
        json!({"kind": "scalar", "parameter": parameter, "measure": "natural",
               "family": {"kind": "lognormal", "mu": mantra_types::math::ln(mean), "sigma": 0.3}})
    };
    let mut factors: Vec<Value> = [
        ("CL", 35.0),
        ("V", 50.0),
        ("CIRC0", 5.05),
        ("MTT", 88.7),
        ("GAMMA", 0.161),
        ("SLOPE", 10.6),
        ("PROP_CP", 0.15),
        ("PROP_ANC", 0.273),
    ]
    .map(|(parameter, mean)| lognormal(parameter, mean))
    .into();
    factors.push(json!({
        "kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_CIRC0", "ETA_SLOPE"],
        "input": {"convention": "mode", "df": 8.0,
                  "matrix": [[0.16, 0.0], [0.0, 0.3]]}
    }));
    let document = json!({
        "schema_version": mantra_fit::population_prior::POPULATION_PRIOR_SCHEMA,
        "factors": factors
    });
    Box::new(serde_json::from_value(document).unwrap())
}

/// A posterior sample's draws reach the back end through the population simulator, one plan a
/// replicate, for new subjects and for the sampled ones at their own effects.
#[test]
fn a_posterior_predictive_simulation_is_the_same_bytes() {
    use mantra_fit::posterior_sampling::{
        posterior_predictive, PosteriorPredictiveRequest, PosteriorSamplingPolicy,
        PredictiveSubjects,
    };
    let (plan, population) = example("friberg-myelosuppression", 4);
    let config = FitConfig {
        population_objective: PopulationObjective::BayesianJointContinuous,
        population_prior: Some(friberg_prior()),
        posterior_sampling: Some(PosteriorSamplingPolicy {
            seed: 480,
            chains: 2,
            warmup: 5,
            draws: 6,
            retain_latent: true,
            ..Default::default()
        }),
        ..Default::default()
    };
    let stage = mantra_fit::stage::fit_stage(
        "posterior",
        OptimizerKind::MetropolisGibbs,
        &plan,
        &population,
        &policy(),
        &config,
    )
    .unwrap();
    let sample = stage.posterior_sample().unwrap();
    let draws = sample.verified_draws(None).unwrap();
    let simulation = SimulationConfig {
        generic_ode_solver: policy().generic_ode_solver,
        ..Default::default()
    };
    for subjects in [PredictiveSubjects::New, PredictiveSubjects::Sampled] {
        let request = PosteriorPredictiveRequest { subjects, thin: 2 };
        hold_at_any_threads("posterior-predictive", |policy| {
            let report = posterior_predictive(
                sample,
                &draws,
                &plan,
                &population,
                policy,
                &simulation,
                &request,
                "hash",
            );
            let report = report.unwrap();
            assert_eq!(report.replicate_draws.len(), 6);
            serde_json::to_value(&report).unwrap()
        });
    }
}

/// The Louis information's chains and blocks, both batched (issue #480): friberg's initial states
/// come from its parameters, and the indirect response's doses act at several times.
#[test]
fn the_louis_information_is_the_same_bytes() {
    use mantra_information::louis::{
        complete_data_louis_information, LatentCentering, LouisRequest,
    };
    for (name, example_name) in [
        ("louis-friberg", "friberg-myelosuppression"),
        ("louis-indirect", "indirect-response-type-1"),
    ] {
        let (plan, population) = example(example_name, 3);
        let request = LouisRequest {
            chains: 2,
            burn_in_sweeps: 4,
            draws: 6,
            ..Default::default()
        };
        hold_at_any_threads(name, |policy| {
            let mut policy = policy.clone();
            policy.generic_ode_solver.second_order = GenericOdeSolverMethod::Tsit45Jet;
            let louis = complete_data_louis_information(
                &plan,
                &population,
                &policy,
                &LatentCentering::none(),
                &request,
            );
            serde_json::to_value(louis.unwrap()).unwrap()
        });
    }
}

/// A second-order method no batch steps is refused before any draw, by its own name.
#[test]
fn the_louis_information_refuses_a_second_order_method_with_no_batched_form() {
    use mantra_information::louis::{
        complete_data_louis_information, LatentCentering, LouisRequest,
    };
    let (plan, population) = example("friberg-myelosuppression", 2);
    let installed = Installed::new(Arc::new(HostCompiler::default()));
    let refused = installed
        .run(|| {
            complete_data_louis_information(
                &plan,
                &population,
                &policy(),
                &LatentCentering::none(),
                &LouisRequest::default(),
            )
        })
        .unwrap_err()
        .to_string();
    assert!(refused.contains("the second-order ODE method"), "{refused}");
    assert_eq!(installed.report().solved, 0);
}

/// `example_name`'s stage at any thread count, with the second-order method a batch steps where
/// `second_order`.
fn hold_stage(
    name: &'static str,
    example_name: &str,
    subjects: usize,
    optimizer: OptimizerKind,
    config: &FitConfig,
    second_order: bool,
) -> OdeBatchReport {
    let (plan, population) = example(example_name, subjects);
    hold_at_any_threads(name, |policy| {
        let mut policy = policy.clone();
        if second_order {
            policy.generic_ode_solver.second_order = GenericOdeSolverMethod::Tsit45Jet;
        }
        let stage =
            mantra_fit::stage::fit_stage(name, optimizer, &plan, &population, &policy, config);
        serde_json::to_value(stage.unwrap()).unwrap()
    })
}

fn saem_config() -> FitConfig {
    FitConfig {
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
    }
}

/// SAEM's sweeps, its scores, the chains' terms at the moved parameters and its M-step's passes
/// (issue #480).
#[test]
fn a_saem_fit_is_the_same_bytes() {
    for (name, example_name) in [
        ("saem-friberg", "friberg-myelosuppression"),
        ("saem-indirect", "indirect-response-type-1"),
    ] {
        let config = saem_config();
        let run = || hold_stage(name, example_name, 3, OptimizerKind::Saem, &config, true);
        let report = run();
        for _ in 0..2 {
            assert_eq!(run(), report, "{name}");
        }
        assert_eq!(report.checked, 3, "{name}");
        // The proposals' terms are formed where they are solved, those of the second example's
        // subjects, who all have a censored record, included; the rest are the stage's
        // second-order passes, as many in both, which read the states.
        assert_eq!(report.scored + 120, report.solved, "{name}: {report:?}");
    }
}

/// The M-step's passes reach the back end over the fixed effects the closed form leaves alone, and
/// over no other: fewer directions than the joint pass has, and not its first ones. The fit is the
/// threads' own.
#[test]
fn the_m_step_s_passes_are_solved_over_the_effects_it_moves() {
    let mut policy = policy();
    policy.generic_ode_solver.second_order = GenericOdeSolverMethod::Tsit45Jet;
    for (name, example_name, moved, positions) in [
        (
            "moved-friberg",
            "friberg-myelosuppression",
            &["CL", "V", "MTT", "GAMMA"][..],
            &[0, 1, 3, 4][..],
        ),
        (
            "moved-indirect",
            "indirect-response-type-1",
            &["V", "KOUT"][..],
            &[1, 3][..],
        ),
    ] {
        let (plan, population) = example(example_name, 3);
        let at = |id: &&str| plan.fixed_parameter_ids.iter().position(|p| p.0 == *id);
        let found: Vec<usize> = moved.iter().filter_map(at).collect();
        assert_eq!(found, positions, "{name}");
        let run = || {
            let config = saem_config();
            let saem = OptimizerKind::Saem;
            let stage =
                mantra_fit::stage::fit_stage(name, saem, &plan, &population, &policy, &config);
            untimed(serde_json::to_value(stage.unwrap()).unwrap())
        };
        let host = Arc::new(HostCompiler {
            name,
            ..Default::default()
        });
        let installed = Installed::new(host.clone());
        let batched = installed.run(run);
        assert!(batched == run(), "{name}: the back end moved the result");
        let report = installed.report();
        let solves = host.solves.lock().unwrap();
        let (mut calls, mut lanes) = (0, 0);
        for &(order, count) in solves.iter() {
            if let OdeBatchOrder::Second { width } = order {
                assert_eq!(width, moved.len(), "{name}");
                (calls, lanes) = (calls + 1, lanes + count);
            }
        }
        println!("{name}: {calls} second-order calls, {lanes} lanes, {report:?}");
        assert!(OdeBatchOrder::joint(&plan) != OdeBatchOrder::Second { width: moved.len() });
        // Every item solved and not scored is one of these passes.
        assert_eq!(report.solved - report.scored, 120, "{name}: {report:?}");
        assert!(lanes >= 120, "{name}: {lanes} lanes");
    }
}

/// A second-order method no batch steps is refused before any draw, by its own name.
#[test]
fn a_saem_fit_refuses_a_second_order_method_with_no_batched_form() {
    let (plan, population) = example("friberg-myelosuppression", 2);
    let installed = Installed::new(Arc::new(HostCompiler::default()));
    let refused = installed.run(|| {
        mantra_fit::stage::fit_stage(
            "saem",
            OptimizerKind::Saem,
            &plan,
            &population,
            &policy(),
            &saem_config(),
        )
    });
    let refused = refused.err().unwrap().to_string();
    assert!(refused.contains("the second-order ODE method"), "{refused}");
    assert_eq!(installed.report().solved, 0);
}

fn gibbs_config() -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::BayesianJointContinuous,
        population_prior: Some(friberg_prior()),
        posterior_sampling: Some(mantra_fit::posterior_sampling::PosteriorSamplingPolicy {
            seed: 480,
            chains: 2,
            warmup: 4,
            draws: 4,
            retain_latent: true,
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// The Metropolis-within-Gibbs sampler's sweeps of the subjects' chains (issue #480), the chains
/// of the sampler in step.
#[test]
fn a_gibbs_sample_is_the_same_bytes() {
    let config = gibbs_config();
    let optimizer = OptimizerKind::MetropolisGibbs;
    let friberg = "friberg-myelosuppression";
    let run = || hold_stage("gibbs", friberg, 3, optimizer, &config, false);
    let report = run();
    // The solves not scored are for the predictions the residual walks score, one of each subject
    // in each of the two chains' eight sweeps.
    assert_eq!(report.solved - report.scored, 3 * 2 * 8, "{report:?}");
    assert_eq!((report.checked, report.engine.len()), (3, 0), "{report:?}");
    for _ in 0..4 {
        assert_eq!(run(), report);
    }
}

/// No solve of a Gibbs sample is left to the threads: the back end scores every term the sampler
/// reports but those of the residual walks, whose predictions are held (issue #480).
#[test]
fn a_gibbs_sample_s_population_blocks_are_solved_at_the_back_end() {
    let (plan, population) = example("friberg-myelosuppression", 3);
    let (policy, config) = (policy(), gibbs_config());
    let installed = Installed::new(Arc::new(HostCompiler {
        name: "gibbs-blocks",
        ..Default::default()
    }));
    let gibbs = OptimizerKind::MetropolisGibbs;
    let stage = installed.run(|| {
        mantra_fit::stage::fit_stage("blocks", gibbs, &plan, &population, &policy, &config)
    });
    let stage = serde_json::to_value(stage.unwrap()).unwrap();
    // Two chains of eight sweeps, two residual walks a sweep, three subjects.
    let (passes, rescored) = (passes(&stage).unwrap(), 2 * 8 * 2 * 3);
    let report = installed.report();
    assert_eq!(passes, 768);
    assert_eq!(report.scored as u64, passes - rescored, "{report:?}");
}

/// The subject passes a stage result reports, warm-up included.
fn passes(value: &serde_json::Value) -> Option<u64> {
    let of = |key: &str| value.get(key)?.as_u64();
    let here = of("warmup_subject_passes").zip(of("sampling_subject_passes"));
    here.map(|(warmup, sampling)| warmup + sampling)
        .or_else(|| match value {
            serde_json::Value::Object(fields) => fields.values().find_map(passes),
            serde_json::Value::Array(items) => items.iter().find_map(passes),
            _ => None,
        })
}

/// Every file under `folder`, with its bytes.
fn checkpoints(folder: &Path) -> std::collections::BTreeMap<std::path::PathBuf, Vec<u8>> {
    let mut found = std::collections::BTreeMap::new();
    let mut folders = vec![folder.to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
            } else {
                let bytes = std::fs::read(&path).unwrap();
                found.insert(path, bytes);
            }
        }
    }
    found
}

/// The proposals of every chain of a Gibbs run are in one call to the back end, and a chain that
/// its checkpoints resume further on than another waits for it: the draws are the threads' own.
#[test]
fn the_chains_of_a_gibbs_sample_share_their_batches() {
    let (plan, population) = example("friberg-myelosuppression", 3);
    let (policy, config) = (policy(), gibbs_config());
    let run = || {
        let gibbs = OptimizerKind::MetropolisGibbs;
        let stage =
            mantra_fit::stage::fit_stage("shared", gibbs, &plan, &population, &policy, &config);
        untimed(serde_json::to_value(stage.unwrap()).unwrap())
    };
    let alone = run();
    let root = std::env::temp_dir().join(format!("mantra-gibbs-step-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let on_device = || {
        let host = Arc::new(HostCompiler {
            name: "gibbs-shared",
            ..Default::default()
        });
        let store = mantra_jobs::Checkpoint::new(&root, "request").unwrap();
        let checkpointing = mantra_fit::checkpointing::Checkpointing::new(store, 3).unwrap();
        let found = checkpointing.install(|| Installed::new(host.clone()).run(run));
        assert!(found == alone, "the back end moved the draws");
        let scores = host.scores.lock().unwrap();
        // A sweep's largest call is `prior_independence`'s, two proposals a subject of each chain.
        let calls = |lanes: usize| scores.iter().filter(|&&asked| asked == lanes).count();
        (calls(2 * 3 * 2), calls(2 * 3))
    };
    // Eight sweeps of two chains, none of one chain alone.
    let (both, _) = on_device();
    assert_eq!(both, 8);

    // Chain 1 back to its first segment of three sweeps, chain 0 done.
    let mut removed = 0;
    for path in checkpoints(&root).into_keys() {
        if path.parent().unwrap().ends_with("chain-1") && !path.ends_with("segment-0.json") {
            std::fs::remove_file(path).unwrap();
            removed += 1;
        }
    }
    assert_eq!(removed, 2);
    let (both, one) = on_device();
    assert_eq!(both, 0);
    assert!(one >= 5, "{one} calls of one chain's proposals");
    let _ = std::fs::remove_dir_all(&root);
}

/// A Gibbs chain that fails partway, at a checkpoint it cannot write, ends alone: the chains beside
/// it go on to their last sweep, and the run fails as it does on threads, with the error of the
/// lowest chain that failed, which need not be the first to fail.
#[test]
fn a_gibbs_chain_that_fails_partway_fails_the_run_as_on_threads() {
    let (plan, population) = example("friberg-myelosuppression", 3);
    let (policy, mut config) = (policy(), gibbs_config());
    config.posterior_sampling.as_mut().unwrap().chains = 3;
    let root = std::env::temp_dir().join(format!("mantra-gibbs-fails-{}", std::process::id()));
    let run = || {
        let store = mantra_jobs::Checkpoint::new(&root, "request").unwrap();
        let checkpointing = mantra_fit::checkpointing::Checkpointing::new(store, 3).unwrap();
        let gibbs = OptimizerKind::MetropolisGibbs;
        checkpointing.install(|| {
            mantra_fit::stage::fit_stage("fails", gibbs, &plan, &population, &policy, &config)
                .map(|_| ())
                .map_err(|error| error.to_string())
        })
    };
    let _ = std::fs::remove_dir_all(&root);
    run().unwrap();
    // Three segments a chain: after sweeps 3, 6 and 8.
    let whole = checkpoints(&root);
    assert_eq!(whole.len(), 9);
    let ends_with = |path: &Path, chain: usize, segment: usize| {
        path.ends_with(format!("chain-{chain}/segment-{segment}.json"))
    };
    // The segments that cannot be written, as `(chain, segment)`, and the failure reported. A
    // chain meets one in its first segment's place when it starts.
    for (blocked, reported) in [
        (&[(1, 1)][..], (1, 1)),
        (&[(1, 1), (0, 2)][..], (0, 2)),
        (&[(2, 0), (1, 2)][..], (1, 2)),
    ] {
        let attempt = |on_device: bool| {
            let _ = std::fs::remove_dir_all(&root);
            for path in whole.keys() {
                if blocked.iter().any(|&(c, k)| ends_with(path, c, k)) {
                    // A folder that holds a file is not replaced by one.
                    std::fs::create_dir_all(path).unwrap();
                    std::fs::write(path.join("in-the-way"), "").unwrap();
                }
            }
            let host = Arc::new(HostCompiler {
                name: "gibbs-fails",
                ..Default::default()
            });
            let error = if on_device {
                let failed = Installed::new(host.clone()).run(run).unwrap_err();
                assert!(!host.scores.lock().unwrap().is_empty());
                failed
            } else {
                run().unwrap_err()
            };
            let mut written = checkpoints(&root);
            written.retain(|path, _| whole.contains_key(path));
            (error, written)
        };
        let (error, written) = attempt(false);
        let (chain, segment) = reported;
        let named = format!("chain-{chain}/segment-{segment}");
        assert!(error.contains(&named), "{blocked:?}: {error}");
        // Every chain wrote what it writes alone, up to its own failure.
        let expected: std::collections::BTreeMap<_, _> = whole
            .iter()
            .filter(|(path, _)| {
                !(0..3).any(|k| {
                    let failed = |&(c, at): &(usize, usize)| k >= at && ends_with(path, c, k);
                    blocked.iter().any(failed)
                })
            })
            .map(|(path, bytes)| (path.clone(), bytes.clone()))
            .collect();
        assert!(written == expected, "{blocked:?}: on threads");
        assert!(
            attempt(true) == (error, written),
            "{blocked:?}: at the back end"
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// Importance EM's M-step takes the batch where its second-order method has a batched form; with
/// one that has none (`an_importance_em_fit_is_the_same_bytes`) the engine's passes stay.
#[test]
fn an_importance_em_fit_s_m_step_is_the_same_bytes() {
    let config = FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingEm,
        importance_em: Some(ImportanceEmPolicy {
            draws: 20,
            ascent: AscentRule {
                maximum_draws: 40,
                ..Default::default()
            },
            iterations: 1,
            final_evaluation: evaluation(),
            ..Default::default()
        }),
        ..Default::default()
    };
    let (name, optimizer) = ("importance-em-m-step", OptimizerKind::ImportanceEm);
    hold_stage(
        name,
        "indirect-response-type-1",
        // Omega has six free coordinates, and the stage wants more subjects than that.
        8,
        optimizer,
        &config,
        true,
    );
}

/// [`policy`] with the second-order method a batch steps: a mode search reads both orders.
fn searching(policy: &RuntimePolicy) -> RuntimePolicy {
    let mut policy = policy.clone();
    policy.generic_ode_solver.second_order = GenericOdeSolverMethod::Tsit45Jet;
    policy
}

/// SIR's candidates, each a population of mode searches, started cold and at the fit's modes; a
/// proposal wide enough that some candidates fail (issue #480).
#[test]
fn a_sir_report_is_the_same_bytes() {
    let (package, population, fit) = one_step_fit("indirect-response-type-1", 7);
    for (name, inflation, start) in [
        ("sir", 1.0, "cold"),
        ("sir-wide", 9.0, "cold"),
        ("sir-from-fitted", 1.0, "fitted_modes"),
    ] {
        let request: mantra_fit::SirRequest = serde_json::from_value(json!({
            "schema_version": mantra_fit::SIR_REQUEST_SCHEMA,
            "schedule": [{"candidates": 12, "resamples": 6}, {"candidates": 10, "resamples": 5}],
            "initial_variance_inflation": inflation,
            "mode_search_start": start,
            "seed": 480
        }))
        .unwrap();
        hold_at_any_threads(name, |policy| {
            let report = mantra_fit::estimate_sir_uncertainty(
                &package,
                &fit,
                &population,
                &searching(policy),
                &request,
            );
            let mut report = serde_json::to_value(report.unwrap()).unwrap();
            // The policy it records names the threads.
            report["uncertainty"]["runtime_policy"]["num_threads"] = Value::Null;
            report
        });
    }
}

/// A method no batch steps is refused before any candidate, by its own name.
#[test]
fn a_sir_report_refuses_a_second_order_method_with_no_batched_form() {
    let (package, population, fit) = one_step_fit("indirect-response-type-1", 7);
    let installed = Installed::new(Arc::new(HostCompiler::default()));
    let request = mantra_fit::SirRequest::default();
    let refused = installed.run(|| {
        mantra_fit::estimate_sir_uncertainty(&package, &fit, &population, &policy(), &request)
    });
    let refused = refused.unwrap_err().to_string();
    assert!(refused.contains("the second-order ODE method"), "{refused}");
    assert_eq!(installed.report().solved, 0);
}

/// A surface bank's points, from the base modes and cold, in a box whose corners fail or stop
/// short (issue #480).
#[test]
fn a_surface_bank_is_the_same_bytes() {
    let (package, population, fit) = one_step_fit("indirect-response-type-1", 7);
    for (name, inflation) in [("surface-bank", 1.0), ("surface-bank-wide", 60.0)] {
        let request = serde_json::from_value(json!({
            "schema_version": "mantra.postre-request/v1alpha1",
            "bank": {"axes": ["CL", "KIN", "IC50"],
                     "design": {"kind": "sobol_covariance", "points_per_scramble": 16,
                                "scrambles": 1, "diagnostic_scrambles": 0,
                                "inflation": inflation},
                     "cold_start_control_points": 3,
                     "seed": 480}
        }))
        .unwrap();
        hold_at_any_threads(name, |policy| {
            let mut policy = searching(policy);
            policy.eta_max_iterations = if inflation > 1.0 { 3 } else { 100 };
            let inputs = mantra_postre::BankInputs {
                package: &package,
                fit: (&fit).into(),
                population: &population,
                policy: &policy,
                parent: None,
            };
            let bank = mantra_postre::build_bank(&inputs, &request).unwrap();
            println!("{name}: {:?}", bank.totals);
            let mut bank = serde_json::to_value(&bank).unwrap();
            // Its wall time and its threads.
            bank.as_object_mut().unwrap().remove("cost");
            bank
        });
    }
}

/// A whole population search's candidates (issue #485): its archive, its report and the fit its
/// polish ends at.
fn hold_search(name: &'static str, kind: OptimizerKind, algorithm: Value, evaluations: usize) {
    let mut request = json!({
        "schema_version": mantra_fit::global_search::GLOBAL_SEARCH_REQUEST_SCHEMA,
        "algorithm": algorithm,
        "coordinates": [{"target": {"kind": "parameter", "id": "KIN"}, "range": {"chart_offset": [-1.0, 1.0]}},
                        {"target": {"kind": "parameter", "id": "IC50"}, "range": {"chart_offset": [-3.0, 3.0]}}],
        "held": "package_values",
        "box_policy": {"kind": "reflect"},
        "budget": {"evaluations": evaluations},
        "seed": 485
    });
    if matches!(kind, OptimizerKind::Gage | OptimizerKind::CmaEs) {
        request["stops"] = json!({"sigma_tolerance": 1e-3, "flat_window": 4,
                                  "flat_resolution": 1e-3, "max_consecutive_refusals": 2});
    } else {
        request["polish"] = json!({"optimizer": "rtr", "representatives": 1,
                                   "alternative_optimum_tolerance": 0.01});
    }
    if kind == OptimizerKind::Ess {
        request["inventory"] = json!({"cluster_radius": 0.05, "value_quantile": 0.1});
    }
    let request: mantra_fit::global_search::GlobalSearchRequest =
        serde_json::from_value(request).unwrap();
    let (plan, population) = example("indirect-response-type-1", 3);
    hold_at_any_threads(name, |policy| {
        let config = FitConfig {
            global_search: Some(Box::new(request.clone())),
            max_iterations: 2,
            ..Default::default()
        };
        let policy = searching(policy);
        let fit = mantra_fit::fit_with_optimizer(kind, &plan, &population, &policy, &config);
        serde_json::to_value(fit.unwrap()).unwrap()
    });
}

#[test]
fn a_cma_es_search_is_the_same_bytes() {
    let cma = json!({"kind": "cma_es", "population": 6, "initial_step": 0.3,
                     "initial_mean": "package_start", "restarts": {"kind": "none"}});
    hold_search("cma-es", OptimizerKind::CmaEs, cma, 19);
}

#[test]
fn a_genetic_search_is_the_same_bytes() {
    let gage = json!({"kind": "gage", "population": 8, "elite_fraction": 0.25, "max_parents": 4,
                      "archive_size": 8, "initial_population": "sobol",
                      "include_package_start": true,
                      "crossover": {"kind": "uniform", "split": 0.5},
                      "mutation": {"kind": "random_reset", "per_gene_probability": 0.2},
                      "engineering": {}});
    hold_search("gage", OptimizerKind::Gage, gage, 24);
}

#[test]
fn a_multistart_search_is_the_same_bytes() {
    let starts = json!({"kind": "multistart", "starts": 12, "include_package_start": true,
                        "same_optimum_radius": 0.001});
    hold_search("multistart", OptimizerKind::Multistart, starts, 13);
}

fn scatter(cooperation: Value) -> Value {
    json!({"kind": "ess", "refset_size": 3, "diverse_points": 6, "include_package_start": true,
           "go_beyond": true, "stagnation": 20, "proximity": 0.001,
           "local": {"optimizer": "rtr", "first_after": 1, "every": 2, "balance": 0.5,
                     "max_fits": 1, "max_iterations": 2},
           "cooperation": cooperation})
}

#[test]
fn a_scatter_search_is_the_same_bytes() {
    hold_search("ess", OptimizerKind::Ess, scatter(Value::Null), 24);
}

/// Two workers (issue #453), whose candidates of an iteration are one generation and one batch.
#[test]
fn a_cooperative_scatter_search_is_the_same_bytes() {
    let workers = json!({"other_workers": [{"refset_size": 4, "diverse_points": 6,
                                            "local_every": 3, "balance": 0.0}],
                         "exchange_every": 1, "threshold": 0.5, "cooperative_stagnation": 30});
    hold_search("cooperative", OptimizerKind::Ess, scatter(workers), 40);
}
