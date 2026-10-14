//! Issue #34 evidence: a block-diagonal Omega keeps the random effects of two disconnected
//! subsystems independent, so fitting them as one model is fitting them separately.
//!
//! Model: `validation/model_composition/fixtures/disconnected_pk_biomarker.model.json`, one
//! `generic_ode` holding an oral PK system and a biomarker that never reads the drug, with Omega
//! declared block-diagonal by subsystem. It is hand-written, the oracle a flattened composition is
//! later compared with. Each optimizer fits it and fits the two subsystems' own packages on their
//! own records. The unstructured control declares the same numbers and no structure.
//!
//! `--mode full` (on demand, `just model-composition-omega-structure-full`, about a minute) fits
//! under every production optimizer and writes `reports/omega_structure.json`, stamped with the
//! revision it ran at. `--mode smoke` (every commit, in `just validation`) fits under `Rtr` and both
//! states of `JointSimultaneous` and writes `reports/omega_structure_smoke.json`. The figures and
//! README tables are drawn from the full report by `validation/scripts/model_composition_evidence.py`.

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;

use std::collections::BTreeMap;
use std::time::Instant;

use mantra_data::SegmentedPopulation;
use mantra_fit::{
    estimate_parameter_uncertainty, fit_with_optimizer, FitConfig, FitResult, LatentCoordinates,
    OptimizerKind, ParameterUncertaintyRequest,
};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use serde_json::{json, Value};

const FIXTURES: &str = "validation/model_composition/fixtures";
const REPORTS: &str = "validation/model_composition/reports";

fn package(name: &str) -> ModelPackage {
    let bytes = std::fs::read(format!("{FIXTURES}/{name}.model.json")).unwrap();
    load_model_package(&bytes).unwrap().package
}

fn population(name: &str) -> SegmentedPopulation {
    let bytes = std::fs::read(format!("{FIXTURES}/{name}.events.json")).unwrap();
    let document = mantra_data::load_event_document(&bytes).unwrap().document;
    mantra_data::compile_event_document(&document).unwrap()
}

fn configurations(full: bool) -> Vec<(&'static str, OptimizerKind, FitConfig)> {
    let base = FitConfig::default();
    let all = vec![
        ("Rtr", OptimizerKind::Rtr, base.clone()),
        ("Rbfgs", OptimizerKind::Rbfgs, base.clone()),
        ("Fisher", OptimizerKind::Fisher, base.clone()),
        (
            "NaturalGradient",
            OptimizerKind::NaturalGradient,
            base.clone(),
        ),
        ("Bfgs", OptimizerKind::Bfgs, base.clone()),
        ("Lbfgs", OptimizerKind::Lbfgs, base.clone()),
        (
            "JointSimultaneous",
            OptimizerKind::JointSimultaneous,
            base.clone(),
        ),
        (
            "JointSimultaneous (non-centered)",
            OptimizerKind::JointSimultaneous,
            FitConfig {
                latent_coordinates: LatentCoordinates::NonCentered,
                ..base
            },
        ),
    ];
    all.into_iter()
        .filter(|(_, kind, _)| {
            full || matches!(kind, OptimizerKind::Rtr | OptimizerKind::JointSimultaneous)
        })
        .collect()
}

fn fit(
    kind: OptimizerKind,
    config: &FitConfig,
    package: &ModelPackage,
    population: &SegmentedPopulation,
) -> (FitResult, f64) {
    let plan = package.compile().unwrap();
    let started = Instant::now();
    let result =
        fit_with_optimizer(kind, &plan, population, &RuntimePolicy::default(), config).unwrap();
    (result, started.elapsed().as_secs_f64())
}

/// Every structural and residual parameter's fitted value, by id.
fn parameters(result: &FitResult) -> BTreeMap<String, f64> {
    result
        .model
        .parameters
        .iter()
        .map(|p| (p.id.0.clone(), p.value))
        .collect()
}

/// Every Omega cell by its effect ids, lower triangle.
fn omega(result: &FitResult) -> BTreeMap<(String, String), f64> {
    let block = &result.model.random_effects[0];
    let mut cells = BTreeMap::new();
    for (i, row) in block.effects.iter().enumerate() {
        for (j, column) in block.effects.iter().enumerate().take(i + 1) {
            cells.insert((row.0.clone(), column.0.clone()), block.covariance[i][j]);
        }
    }
    cells
}

fn omega_json(cells: &BTreeMap<(String, String), f64>) -> Value {
    Value::Array(
        cells
            .iter()
            .map(|((row, column), value)| json!({"row": row, "column": column, "value": value}))
            .collect(),
    )
}

/// The largest disagreement between the joint fit and the separate fits: relative for a
/// parameter, and for an Omega cell its difference over `sqrt(v_i v_j)` of the separate fit, a
/// difference of correlation units. Cells the separate fits do not have (the cross-subsystem
/// ones) are compared against zero.
fn agreement(
    joint: &FitResult,
    separate: &[&FitResult],
) -> (f64, f64, BTreeMap<(String, String), f64>) {
    let joint_parameters = parameters(joint);
    let mut parameter_gap: f64 = 0.0;
    let mut separate_omega = BTreeMap::new();
    for result in separate {
        for (id, value) in parameters(result) {
            let gap = (joint_parameters[&id] - value).abs() / value.abs();
            parameter_gap = parameter_gap.max(gap);
        }
        separate_omega.extend(omega(result));
    }
    let joint_omega = omega(joint);
    let variance = |id: &str| {
        separate_omega
            .get(&(id.to_string(), id.to_string()))
            .copied()
            .unwrap()
    };
    let mut omega_gap: f64 = 0.0;
    for ((row, column), value) in &joint_omega {
        let reference = separate_omega
            .get(&(row.clone(), column.clone()))
            .copied()
            .unwrap_or(0.0);
        let gap = (value - reference).abs() / (variance(row) * variance(column)).sqrt();
        omega_gap = omega_gap.max(gap);
    }
    (parameter_gap, omega_gap, separate_omega)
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
        // Before any work: the stamp describes the tree this binary was built from.
        evidence_provenance::stamp(&mut report, std::path::Path::new("."));
    }
    let pair = package("disconnected_pk_biomarker");
    let mut dense = pair.clone();
    dense.scientific_model.random_effects[0].structure = None;
    let pk = package("pk_oral_amount");
    let biomarker = package("biomarker_buildup");
    let pair_events = population("disconnected_pk_biomarker");
    let pk_events = population("pk_oral_amount");
    let biomarker_events = population("biomarker_buildup");
    let policy = RuntimePolicy::default();

    // At the declared point the joint objective is the sum of the separate ones.
    let objective = |package: &ModelPackage, population: &SegmentedPopulation| {
        mantra_engine::evaluate_population(&package.compile().unwrap(), population, &policy)
            .unwrap()
            .objective
    };
    let initial = json!({
        "joint": objective(&pair, &pair_events),
        "pk": objective(&pk, &pk_events),
        "biomarker": objective(&biomarker, &biomarker_events),
    });

    let coordinates = |package: &ModelPackage| {
        let plan = package.compile().unwrap();
        json!({
            "omega_coordinates": plan.omega_coordinate_dimension(),
            "omega_cells": plan.eta_dimension() * (plan.eta_dimension() + 1) / 2,
        })
    };

    let mut rows = Vec::new();
    let mut structured_rtr = None;
    for (name, kind, config) in configurations(full) {
        let (joint, joint_seconds) = fit(kind, &config, &pair, &pair_events);
        let (pk_fit, pk_seconds) = fit(kind, &config, &pk, &pk_events);
        let (biomarker_fit, biomarker_seconds) = fit(kind, &config, &biomarker, &biomarker_events);
        let (parameter_gap, omega_gap, _) = agreement(&joint, &[&pk_fit, &biomarker_fit]);
        let cross: Vec<f64> = omega(&joint)
            .iter()
            .filter(|((row, column), _)| {
                let pk_side = |id: &str| id == "ETA_KA" || id == "ETA_KE";
                pk_side(row) != pk_side(column)
            })
            .map(|(_, value)| *value)
            .collect();
        eprintln!(
            "{name}: joint {} vs {}",
            joint.objective,
            pk_fit.objective + biomarker_fit.objective
        );
        rows.push(json!({
            "optimizer": name,
            "joint": {
                "objective": joint.objective, "converged": joint.converged,
                "iterations": joint.iterations.len(), "seconds": joint_seconds,
                "parameters": parameters(&joint), "omega": omega_json(&omega(&joint)),
            },
            "separate": {
                "objective": pk_fit.objective + biomarker_fit.objective,
                "converged": pk_fit.converged && biomarker_fit.converged,
                "iterations": pk_fit.iterations.len() + biomarker_fit.iterations.len(),
                "seconds": pk_seconds + biomarker_seconds,
                "parameters": parameters(&pk_fit).into_iter().chain(parameters(&biomarker_fit)).collect::<BTreeMap<_, _>>(),
                "omega": omega_json(&omega(&pk_fit).into_iter().chain(omega(&biomarker_fit)).collect()),
            },
            "objective_gap": joint.objective - (pk_fit.objective + biomarker_fit.objective),
            "max_parameter_relative_gap": parameter_gap,
            "max_omega_correlation_gap": omega_gap,
            "max_abs_cross_covariance": cross.iter().fold(0.0_f64, |m, v| m.max(v.abs())),
        }));
        if name == "Rtr" {
            structured_rtr = Some(joint);
        }
    }

    // The control: the same numbers with no structure, so its cross covariances are estimated.
    let (control, control_seconds) = fit(
        OptimizerKind::Rtr,
        &FitConfig::default(),
        &dense,
        &pair_events,
    );
    let (pk_rtr, _) = fit(OptimizerKind::Rtr, &FitConfig::default(), &pk, &pk_events);
    let (biomarker_rtr, _) = fit(
        OptimizerKind::Rtr,
        &FitConfig::default(),
        &biomarker,
        &biomarker_events,
    );
    let (control_parameter_gap, control_omega_gap, _) =
        agreement(&control, &[&pk_rtr, &biomarker_rtr]);

    // What an uncertainty report says of each Omega cell under each declaration.
    let derivations = |package: &ModelPackage, result: &FitResult| -> Value {
        let report = estimate_parameter_uncertainty(
            package,
            result,
            &pair_events,
            &policy,
            &ParameterUncertaintyRequest::default(),
        )
        .unwrap();
        Value::Array(
            report
                .parameter_summaries
                .iter()
                .filter(|summary| summary.descriptor.parameter.starts_with("omega_"))
                .map(|summary| {
                    json!({
                        "parameter": summary.descriptor.parameter,
                        "derivation": summary.descriptor.derivation,
                        "estimate": summary.natural.estimate,
                        "standard_deviation": summary.natural.standard_deviation,
                        "has_coordinate": summary.coordinate.is_some(),
                    })
                })
                .collect(),
        )
    };
    let structured_rtr = structured_rtr.unwrap();

    let body = json!({
        "description": "Disconnected PK and biomarker subsystems fitted as one model with a block-diagonal Omega, and separately",
        "subjects": pair_events.subjects.len(),
        "initial_objective": initial,
        "chart": {"structured": coordinates(&pair), "unstructured": coordinates(&dense)},
        "optimizers": rows,
        "control": {
            "optimizer": "Rtr",
            "objective": control.objective, "converged": control.converged,
            "seconds": control_seconds,
            "separate_objective": pk_rtr.objective + biomarker_rtr.objective,
            "max_parameter_relative_gap": control_parameter_gap,
            "max_omega_correlation_gap": control_omega_gap,
            "omega": omega_json(&omega(&control)),
        },
        "uncertainty": {
            "structured": derivations(&pair, &structured_rtr),
            "unstructured": derivations(&dense, &control),
        },
    });
    for (key, value) in body.as_object().unwrap() {
        report[key] = value.clone();
    }
    let path = if full {
        format!("{REPORTS}/omega_structure.json")
    } else {
        format!("{REPORTS}/omega_structure_smoke.json")
    };
    std::fs::create_dir_all(REPORTS).unwrap();
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {path}");
}
