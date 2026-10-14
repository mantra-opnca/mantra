//! Issue #34 evidence: the sequential methods against the simultaneous fit, as estimators.
//!
//! Each replicate simulates a population from a monolith written by hand (never from the
//! flattener), fits the PK child alone on its own data, then builds and fits every mode of
//! `mantra_fit::composition_stage` (simultaneous, PPP&D, PPP, IPP, IPPSE, replay) and estimates
//! each fit's parameter uncertainty. Two PK/PD systems: an effect-compartment Emax model and an
//! indirect response with inhibited production. A third, PK whose clearance a PD-induced enzyme
//! drives (feedback), is fitted simultaneously only, since a sequential stage is refused there.
//!
//! `--mode full` (on demand, `just model-composition-sequential-full`; about an hour or two) runs
//! 100 replicates of 40 subjects and writes `reports/sequential_recovery.json`, stamped with the
//! revision it ran at. `--mode smoke` (every commit) runs two replicates of twelve subjects of the
//! indirect response and writes `reports/sequential_recovery_smoke.json`. The summaries (bias,
//! RMSE, coverage of the 95% intervals, cost, failures) are computed from the rows by
//! `validation/scripts/model_composition_evidence.py`. A fit or uncertainty estimate that fails is
//! a row with its error, never dropped.

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;

use std::collections::BTreeMap;
use std::time::Instant;

use mantra_data::SegmentedPopulation;
use mantra_engine::{simulate_population_stochastic, SimulationConfig};
use mantra_fit::composition_stage::{
    build_stage, CompositionStage, CompositionStageRequest, SequentialMode,
    COMPOSITION_STAGE_SCHEMA,
};
use mantra_fit::{
    estimate_parameter_uncertainty, fit_with_optimizer, FitConfig, FitResult, OptimizerKind,
    ParameterUncertaintyRequest,
};
use mantra_model::composition::document::ModelComposition;
use mantra_model::held::resolve_held_parameters;
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use serde_json::{json, Value};

const FIXTURES: &str = "validation/model_composition/fixtures";
const REPORTS: &str = "validation/model_composition/reports";
const PK_TIMES: [f64; 7] = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
const PD_TIMES: [f64; 7] = [1.0, 3.0, 6.0, 10.0, 16.0, 24.0, 36.0];

struct Case {
    name: &'static str,
    composition: &'static str,
    monolith: &'static str,
    pd_endpoint: &'static str,
    /// The parameters reported, by flattened id, with their true values.
    truth: &'static [(&'static str, f64)],
    sequential: bool,
}

const CASES: [Case; 3] = [
    Case {
        name: "effect-compartment Emax",
        composition: "pkpd_effect_emax",
        monolith: "pkpd_effect_emax_monolith",
        pd_endpoint: "EFFECT",
        truth: &[
            ("pd.KE0", 0.35),
            ("pd.E0", 5.0),
            ("pd.EMAX", 40.0),
            ("pd.EC50", 1.2),
            ("pd.SIGMA_EFFECT", 1.5),
            ("omega[pd.ETA_EC50]", 0.08),
        ],
        sequential: true,
    },
    Case {
        name: "indirect response",
        composition: "pkpd_irm",
        monolith: "pkpd_irm_monolith",
        pd_endpoint: "RESP",
        truth: &[
            ("pd.KIN", 12.0),
            ("pd.KOUT", 0.4),
            ("pd.IMAX", 0.8),
            ("pd.IC50", 0.9),
            ("pd.SIGMA_RESP", 1.0),
            ("omega[pd.ETA_IC50]", 0.08),
        ],
        sequential: true,
    },
    Case {
        name: "autoinduction (feedback)",
        composition: "autoinduction",
        monolith: "autoinduction_monolith",
        pd_endpoint: "ENZ",
        truth: &[
            ("pk.CL", 4.0),
            ("pk.V", 30.0),
            ("enz.KENZ", 0.05),
            ("enz.EMAX_E", 2.0),
            ("enz.EC50_E", 2.0),
            ("omega[enz.ETA_EC50_E]", 0.08),
        ],
        sequential: false,
    },
];

fn read(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn package(path: &str) -> ModelPackage {
    load_model_package(&std::fs::read(path).unwrap())
        .unwrap()
        .package
}

fn population(document: &Value) -> mantra_types::Result<SegmentedPopulation> {
    let bytes = serde_json::to_vec(document).unwrap();
    mantra_data::compile_event_document(&mantra_data::load_event_document(&bytes)?.document)
}

/// The design with the monolith's endpoint names, observation values to be simulated.
fn template(subjects: usize, pd_endpoint: &str, pd_namespace: &str) -> Value {
    let mut records = Vec::new();
    for s in 0..subjects {
        let subject = format!("S{:02}", s + 1);
        records.push(
            json!({"subject": subject, "time": 0.0, "order": 0, "kind": "dose",
                            "administration": "extravascular", "amount": 200.0}),
        );
        let mut times: Vec<f64> = PK_TIMES.iter().chain(&PD_TIMES).copied().collect();
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        times.dedup();
        for t in times {
            if PK_TIMES.contains(&t) {
                records.push(json!({"subject": subject, "time": t, "order": null,
                    "kind": "observation", "endpoint": "pk.CONC", "value": 1.0}));
            }
            if PD_TIMES.contains(&t) {
                records.push(json!({"subject": subject, "time": t, "order": null,
                    "kind": "observation", "endpoint": format!("{pd_namespace}.{pd_endpoint}"),
                    "value": 1.0}));
            }
        }
    }
    for (row, record) in records.iter_mut().enumerate() {
        record["source_row"] = json!(row);
    }
    json!({"schema_version": "mantra.events/v1alpha5",
           "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records})
}

/// One simulated data set, with the children's own endpoint names.
fn simulate(case: &Case, subjects: usize, seed: u64) -> Value {
    let monolith = package(&format!("{FIXTURES}/{}.model.json", case.monolith));
    let plan = monolith.compile().unwrap();
    let namespace = case.truth.iter().rev().find_map(|(id, _)| {
        id.split_once('.')
            .map(|(ns, _)| ns.trim_start_matches("omega[").to_string())
    });
    let namespace = namespace.unwrap();
    let mut document = template(subjects, case.pd_endpoint, &namespace);
    let report = simulate_population_stochastic(
        &plan,
        &population(&document).unwrap(),
        &SimulationConfig {
            seed,
            replicates: 1,
            ..SimulationConfig::default()
        },
        &RuntimePolicy::default(),
        &monolith.semantic_hash().unwrap(),
    )
    .unwrap();
    let values: BTreeMap<usize, f64> = report
        .records
        .iter()
        .filter_map(|r| r.simulated_observation.map(|v| (r.source_row, v)))
        .collect();
    for record in document["records"].as_array_mut().unwrap() {
        let row = record["source_row"].as_u64().unwrap() as usize;
        if let Some(value) = values.get(&row) {
            record["value"] = json!(value);
        }
        if let Some(endpoint) = record.get("endpoint").and_then(|e| e.as_str()) {
            let own = endpoint.split_once('.').unwrap().1.to_string();
            record["endpoint"] = json!(own);
        }
    }
    document
}

fn upstream_fit(events: &Value) -> mantra_types::Result<FitResult> {
    let mut document = events.clone();
    let records: Vec<Value> = events["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["kind"] == "dose" || r["endpoint"] == "CONC")
        .cloned()
        .map(|mut r| {
            r.as_object_mut().unwrap().remove("endpoint");
            r
        })
        .collect();
    document["records"] = json!(records);
    for (row, record) in document["records"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        record["source_row"] = json!(row);
    }
    let plan = package(&format!("{FIXTURES}/pk_oral_concentration.model.json")).compile()?;
    fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        &population(&document)?,
        &RuntimePolicy::default(),
        &FitConfig::default(),
    )
}

/// The reported parameters of one fit, by flattened id, with standard errors where the
/// uncertainty estimate gave them.
fn estimates(
    case: &Case,
    stage: &CompositionStage,
    fit: &FitResult,
    events: &SegmentedPopulation,
) -> (Value, Option<String>) {
    let bare = stage.package.scientific_model.id.0 == "pd-irm"
        || stage.package.scientific_model.id.0 == "pd-effect-emax";
    let qualify = |id: &str| {
        if bare {
            format!("pd.{id}")
        } else {
            id.to_string()
        }
    };
    let mut values: BTreeMap<String, f64> = fit
        .model
        .parameters
        .iter()
        .map(|p| (qualify(&p.id.0), p.value))
        .collect();
    let block = &fit.model.random_effects[0];
    for (i, effect) in block.effects.iter().enumerate() {
        values.insert(
            format!("omega[{}]", qualify(&effect.0)),
            block.covariance[i][i],
        );
    }
    let (errors, failure) = match estimate_parameter_uncertainty(
        &stage.package,
        fit,
        events,
        &RuntimePolicy::default(),
        &ParameterUncertaintyRequest::default(),
    ) {
        Ok(report) => (
            report
                .parameter_summaries
                .iter()
                .filter_map(|s| {
                    let name = &s.descriptor.parameter;
                    let id = if let Some(effect) = name
                        .strip_prefix("omega_variance[")
                        .and_then(|rest| rest.strip_suffix(']'))
                    {
                        format!("omega[{}]", qualify(effect))
                    } else {
                        qualify(name)
                    };
                    s.natural.standard_deviation.map(|sd| (id, sd))
                })
                .collect::<BTreeMap<_, _>>(),
            None,
        ),
        Err(error) => (BTreeMap::new(), Some(error.to_string())),
    };
    let parameters: BTreeMap<String, Value> = case
        .truth
        .iter()
        .map(|(id, _)| {
            (
                id.to_string(),
                json!({"estimate": values.get(*id), "standard_error": errors.get(*id)}),
            )
        })
        .collect();
    (json!(parameters), failure)
}

fn run_mode(
    case: &Case,
    mode: SequentialMode,
    events: &Value,
    upstream: Option<&FitResult>,
) -> Value {
    let (document, packages) = {
        let document: ModelComposition = serde_json::from_value(read(&format!(
            "{FIXTURES}/{}.composition.json",
            case.composition
        )))
        .unwrap();
        let packages: BTreeMap<String, ModelPackage> = document
            .children
            .iter()
            .map(|c| (c.namespace.clone(), package(c.source.as_deref().unwrap())))
            .collect();
        (document, packages)
    };
    let request = CompositionStageRequest {
        schema_version: COMPOSITION_STAGE_SCHEMA.into(),
        mode,
        upstream: Some("pk".into()),
        replay_every: Some(0.25),
    };
    let started = Instant::now();
    let outcome =
        (|| -> mantra_types::Result<(CompositionStage, FitResult, SegmentedPopulation)> {
            let stage = build_stage(&request, &document, &packages, events, upstream)?;
            let mut plan = stage.package.compile()?;
            if let Some(held) = &stage.held {
                plan = plan.with_held_parameters(&resolve_held_parameters(&plan.model, held)?)?;
            }
            let population = population(&stage.events)?;
            let fit = fit_with_optimizer(
                OptimizerKind::Rtr,
                &plan,
                &population,
                &RuntimePolicy::default(),
                &FitConfig::default(),
            )?;
            Ok((stage, fit, population))
        })();
    let fit_seconds = started.elapsed().as_secs_f64();
    match outcome {
        Ok((stage, fit, population)) => {
            let (parameters, uncertainty_failure) = estimates(case, &stage, &fit, &population);
            json!({"mode": mode.label(), "status": "fitted", "objective": fit.objective,
                   "converged": fit.converged, "iterations": fit.iterations.len(),
                   "seconds": fit_seconds, "parameters": parameters,
                   "uncertainty_failure": uncertainty_failure})
        }
        Err(error) => {
            // `MANTRA_SEQUENTIAL_DUMP=DIR` writes a failing stage's inputs for diagnosis.
            if let Ok(dir) = std::env::var("MANTRA_SEQUENTIAL_DUMP") {
                if let Ok(stage) = build_stage(&request, &document, &packages, events, upstream) {
                    let dir = format!("{dir}/{}-{}", case.composition, mode.label());
                    std::fs::create_dir_all(&dir).unwrap();
                    std::fs::write(
                        format!("{dir}/model.json"),
                        serde_json::to_vec_pretty(&stage.package).unwrap(),
                    )
                    .unwrap();
                    std::fs::write(
                        format!("{dir}/events.json"),
                        serde_json::to_vec_pretty(&stage.events).unwrap(),
                    )
                    .unwrap();
                }
            }
            json!({"mode": mode.label(), "status": "failed", "error": error.to_string(),
                   "seconds": fit_seconds})
        }
    }
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let mode = arguments
        .windows(2)
        .find(|pair| pair[0] == "--mode")
        .map(|pair| pair[1].clone())
        .expect("--mode smoke|full");
    let full = match mode.as_str() {
        "full" => true,
        "smoke" => false,
        other => panic!("--mode must be smoke or full, not {other}"),
    };
    let mut report = json!({"issue": 34, "mode": mode});
    if full {
        evidence_provenance::stamp(&mut report, std::path::Path::new("."));
    }
    let (replicates, subjects) = if full { (100, 40) } else { (2, 12) };
    let cases: Vec<&Case> = if full {
        CASES.iter().collect()
    } else {
        vec![&CASES[1]]
    };
    let mut rows = Vec::new();
    let started = Instant::now();
    for case in &cases {
        for replicate in 0..replicates {
            let seed = 34_000 + replicate as u64;
            let events = simulate(case, subjects, seed);
            let (upstream, upstream_row) = if case.sequential {
                let t = Instant::now();
                match upstream_fit(&events) {
                    Ok(fit) => {
                        let row = json!({"objective": fit.objective, "converged": fit.converged,
                                         "seconds": t.elapsed().as_secs_f64()});
                        (Some(fit), row)
                    }
                    Err(error) => (None, json!({"error": error.to_string()})),
                }
            } else {
                (None, Value::Null)
            };
            let modes: Vec<SequentialMode> = if case.sequential {
                SequentialMode::ALL.to_vec()
            } else {
                vec![SequentialMode::Simultaneous]
            };
            let fits: Vec<Value> = modes
                .into_iter()
                .map(|mode| {
                    if mode != SequentialMode::Simultaneous && upstream.is_none() {
                        return json!({"mode": mode.label(), "status": "failed",
                                      "error": "the upstream PK fit failed"});
                    }
                    run_mode(case, mode, &events, upstream.as_ref())
                })
                .collect();
            eprintln!(
                "{} replicate {replicate} ({:.0} s)",
                case.name,
                started.elapsed().as_secs_f64()
            );
            rows.push(
                json!({"case": case.name, "replicate": replicate, "seed": seed,
                             "upstream_fit": upstream_row, "fits": fits}),
            );
        }
    }
    report["design"] = json!({"replicates": replicates, "subjects": subjects, "dose": 200.0,
                              "pk_times": PK_TIMES, "pd_times": PD_TIMES});
    report["truth"] = json!(cases
        .iter()
        .map(|c| (
            c.name,
            c.truth
                .iter()
                .map(|(id, v)| (id.to_string(), *v))
                .collect::<BTreeMap<_, _>>()
        ))
        .collect::<BTreeMap<_, _>>());
    report["seconds"] = json!(started.elapsed().as_secs_f64());
    report["rows"] = json!(rows);
    std::fs::create_dir_all(REPORTS).unwrap();
    let path = if full {
        format!("{REPORTS}/sequential_recovery.json")
    } else {
        format!("{REPORTS}/sequential_recovery_smoke.json")
    };
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {path}");
}
