//! Issue #302's exactness evidence (`validation/frem/categorical/`), every commit.
//!
//! `cargo run --release -p mantra-frem --example frem_categorical_exactness -- <report.json>`
//! writes:
//!
//! - **oracle**: on a linear-Gaussian FREM with a four-level nominal covariate (general location
//!   model) and a log-weight coordinate, each subject's joint term against `mantra-reference`'s
//!   finite sum over the cells its observed category allows, each cell's stacked Gaussian dense;
//!   every category pattern crossed with the weight's;
//! - **mutants**: the objective a plausible wrong implementation would report, each by the oracle:
//!   every cell summed for every subject, the reference level's probability given to the first
//!   level, the shift of the weight left out, the shift of the response effects left out, a missing
//!   category imputed at the reference level;
//! - **ordinal**: on a linear model with two ordinal covariates under the threshold model, the
//!   covariate term at fixed response effects against the oracle's conditioning and rectangle, and
//!   the Laplace term's distance from the exact density for one and ten copies of the records;
//! - **bivariate**: Genz's `Phi_2` (the closures' and the engine's) against the oracle's adaptive
//!   quadrature on a grid covering every branch.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::covariates::{bind_series_backed_covariates, bind_subject_covariates};
use mantra_engine::evaluate_population;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_reference::frem::{
    reference_bivariate_normal_cdf, reference_frem_categorical_subject_loglik,
    reference_frem_ordinal_subject_loglik, reference_gaussian_conditional,
    reference_rectangle_probability, ReferenceCovariateTransform, ReferenceFremCell,
    ReferenceFremSubject,
};
use mantra_types::math::{exp, ln};
use serde_json::{json, Value};

const DOSE: f64 = 10.0;
const R: [f64; 2] = [0.8, -0.4];
const SIG: [f64; 2] = [0.9, 0.6];
const MU_WT: f64 = 0.05;

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population(document: &Value) -> SegmentedPopulation {
    compile_event_document(
        &load_event_document(&serde_json::to_vec(document).unwrap())
            .unwrap()
            .document,
    )
    .unwrap()
}

fn parameter(id: &str, value: f64, domain: &str, role: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": domain, "role": role})
}

fn linear_model(id: &str, parameters: Vec<Value>, block: Value, frem: Value) -> Value {
    let mut all = vec![
        parameter("R1", R[0], "real", "structural"),
        parameter("R2", R[1], "real", "structural"),
        parameter("SIG1", SIG[0], "nonnegative", "residual"),
        parameter("SIG2", SIG[1], "nonnegative", "residual"),
        parameter("MU_WT", MU_WT, "real", "covariate_mean"),
    ];
    all.extend(parameters);
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": id,
            "parameters": all,
            "random_effects": [block],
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
            "frem": frem
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

const WEIGHT: &str = r#"{"effect": "Z_WT", "covariate": "WT", "transform": {"kind": "log", "reference": 70.0}, "unit": {"symbol": "kg"}, "mean": "MU_WT"}"#;

fn observations(seed: usize) -> Vec<(f64, usize, f64)> {
    let patterns = [
        vec![
            (1.0, 0, 18.4),
            (3.0, 0, 11.5),
            (1.0, 1, -0.2),
            (6.0, 1, -1.5),
        ],
        vec![(2.0, 0, 13.1), (5.0, 0, 15.2), (5.0, 1, -3.0)],
        vec![(1.5, 0, 9.9), (4.0, 1, 0.7)],
        vec![(1.0, 0, 11.0), (2.0, 1, -1.0), (7.0, 1, -0.1)],
    ];
    patterns[seed % patterns.len()].clone()
}

/// The records of a subject: its covariate values (`None` missing) and its responses.
fn subject_records(
    name: &str,
    covariates: &[(&str, Option<Value>)],
    observations: &[(f64, usize, f64)],
    records: &mut Vec<Value>,
) {
    let mut push = |mut record: Value| {
        record["subject"] = json!(name);
        record["order"] = Value::Null;
        record["source_row"] = json!(records.len());
        records.push(record);
    };
    for (id, value) in covariates {
        let mut record = json!({"time": 0.0, "kind": "covariate_value", "covariate": id});
        match value {
            Some(value) => record["value"] = value.clone(),
            None => record["missing"] = json!("not_recorded"),
        }
        push(record);
    }
    push(json!({"time": 0.0, "kind": "dose", "administration": "iv", "amount": DOSE}));
    for &(time, endpoint, value) in observations {
        let endpoint = ["DV1", "DV2"][endpoint];
        push(json!({"time": time, "kind": "observation", "value": value, "endpoint": endpoint}));
    }
}

fn events(records: Vec<Value>, covariates: Vec<Value>) -> Value {
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "1", "concentration": "1"},
        "covariates": covariates,
        "records": records
    })
}

fn missing() -> Value {
    json!({"policy": "explicit_states", "states": ["not_recorded"]})
}

/// The linear response's mean, residual variance and loading on `(eta1, eta2)`.
type Linear = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<Vec<f64>>);

fn linear(observations: &[(f64, usize, f64)]) -> Linear {
    (
        observations.iter().map(|o| o.2).collect(),
        observations
            .iter()
            .map(|&(t, e, _)| if e == 0 { DOSE + R[0] * t } else { R[1] * t })
            .collect(),
        observations
            .iter()
            .map(|&(_, e, _)| SIG[e] * SIG[e])
            .collect(),
        observations
            .iter()
            .map(|&(t, e, _)| if e == 0 { vec![t, 0.0] } else { vec![0.0, t] })
            .collect(),
    )
}

// ---- the nominal covariate -----------------------------------------------------------------------

const LEVELS: [&str; 4] = ["W", "B", "A", "O"];
const LOGITS: [f64; 3] = [-0.5, -1.2, -2.3];
/// Each level's shift of (ETA1, ETA2, Z_WT).
const SHIFTS: [[f64; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [0.35, 0.0, -0.12],
    [0.0, -0.25, 0.0],
    [-0.2, 0.15, 0.08],
];
const OMEGA3: [[f64; 3]; 3] = [[0.30, 0.12, 0.06], [0.12, 0.20, 0.02], [0.06, 0.02, 0.05]];

fn nominal_model() -> Value {
    let mut parameters = Vec::new();
    let mut shifts = Vec::new();
    for (level, shift) in LEVELS.iter().zip(SHIFTS).skip(1) {
        let mut targets = serde_json::Map::new();
        for (target, value) in ["ETA1", "ETA2", "Z_WT"].iter().zip(shift) {
            if value != 0.0 {
                let id = format!("D_{level}_{target}");
                parameters.push(parameter(&id, value, "real", "covariate_level_shift"));
                targets.insert(target.to_string(), json!(id));
            }
        }
        shifts.push(json!({"level": level, "parameters": targets}));
    }
    let mut logits = Vec::new();
    for (level, value) in LEVELS.iter().skip(1).zip(LOGITS) {
        let id = format!("LOGIT_{level}");
        parameters.push(parameter(&id, value, "real", "covariate_cell_logit"));
        logits.push(json!({"levels": {"RACE": level}, "parameter": id}));
    }
    linear_model(
        "frem-categorical-exactness",
        parameters,
        json!({"id": "IIV", "effects": ["ETA1", "ETA2", "Z_WT"],
               "covariance": OMEGA3.iter().map(|r| r.to_vec()).collect::<Vec<_>>()}),
        json!({
            "covariates": [serde_json::from_str::<Value>(WEIGHT).unwrap()],
            "categorical": [{"covariate": "RACE", "levels": LEVELS, "reference": "W",
                             "model": {"kind": "general_location", "shifts": shifts}}],
            "cells": {"logits": logits}
        }),
    )
}

struct NominalSubject {
    name: String,
    observations: Vec<(f64, usize, f64)>,
    weight: Option<f64>,
    level: Option<usize>,
}

fn nominal_subjects() -> Vec<NominalSubject> {
    let mut subjects = Vec::new();
    for level in [None, Some(0), Some(1), Some(2), Some(3)] {
        for weight in [Some(82.0), None] {
            let index = subjects.len();
            subjects.push(NominalSubject {
                name: format!("s{index:02}"),
                observations: observations(index),
                weight,
                level,
            });
        }
    }
    subjects
}

fn nominal_events(subjects: &[NominalSubject]) -> Value {
    let mut records = Vec::new();
    for s in subjects {
        subject_records(
            &s.name,
            &[
                ("WT", s.weight.map(|w| json!(w))),
                ("RACE", s.level.map(|l| json!(LEVELS[l]))),
            ],
            &s.observations,
            &mut records,
        );
    }
    events(
        records,
        vec![
            json!({"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.001}, "missingness": missing()}),
            json!({"id": "RACE", "value": {"type": "categorical", "levels": LEVELS}, "missingness": missing()}),
        ],
    )
}

/// The oracle's objective of a subject, with a fault where one is named.
fn nominal_oracle(s: &NominalSubject, fault: Option<&str>) -> f64 {
    let (y, mean, residual, loading) = linear(&s.observations);
    let mut logits = vec![0.0];
    logits.extend(LOGITS);
    if fault == Some("reference_probability_swapped") {
        logits.swap(0, 1);
    }
    let total: f64 = logits.iter().map(|l| exp(*l)).sum();
    let levels: Vec<[usize; 1]> = (0..4).map(|l| [l]).collect();
    let eta: Vec<[f64; 2]> = SHIFTS
        .iter()
        .map(|s| {
            if fault == Some("response_shift_omitted") {
                [0.0, 0.0]
            } else {
                [s[0], s[1]]
            }
        })
        .collect();
    let z: Vec<[f64; 1]> = SHIFTS
        .iter()
        .map(|s| {
            if fault == Some("coordinate_shift_omitted") {
                [0.0]
            } else {
                [s[2]]
            }
        })
        .collect();
    let cells: Vec<ReferenceFremCell<'_>> = (0..4)
        .map(|l| ReferenceFremCell {
            levels: &levels[l],
            probability: exp(logits[l]) / total,
            eta_shift: &eta[l],
            z_shift: &z[l],
        })
        .collect();
    let category = match fault {
        Some("every_cell_summed") => None,
        Some("missing_imputed_at_reference") => s.level.or(Some(0)),
        _ => s.level,
    };
    -reference_frem_categorical_subject_loglik(
        &ReferenceFremSubject {
            y: &y,
            mean: &mean,
            residual_variance: &residual,
            loading: &loading,
            covariates: &[s.weight],
            unit_scale: &[1.0],
        },
        &[category],
        &cells,
        &OMEGA3.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
        &[MU_WT],
        &[ReferenceCovariateTransform::Log { reference: 70.0 }],
    )
}

fn nominal_section() -> (Value, Value) {
    let subjects = nominal_subjects();
    let population = population(&nominal_events(&subjects));
    let plan =
        bind_series_backed_covariates(compile(&nominal_model()), &population.declarations).unwrap();
    let evaluation = evaluate_population(&plan, &population, &policy()).unwrap();
    let mut rows = Vec::new();
    let mut exact = 0.0;
    for e in &evaluation.subjects {
        let s = subjects.iter().find(|s| s.name == e.subject.0).unwrap();
        let oracle = nominal_oracle(s, None);
        exact += oracle;
        rows.push(json!({
            "subject": s.name,
            "category": s.level.map_or("missing", |l| LEVELS[l]),
            "weight": if s.weight.is_some() { "recorded" } else { "missing" },
            "cells": e.mixture.as_ref().map_or(1, |m| m.classes.len()),
            "mantra": e.laplace_nll, "oracle": oracle,
            "absolute_error": (e.laplace_nll - oracle).abs()}));
    }
    let production = (evaluation.objective.unwrap() - exact).abs();
    let mutants: Vec<Value> = [
        (
            "every_cell_summed",
            "every subject the mixture over all four cells, its category ignored",
        ),
        (
            "reference_probability_swapped",
            "the reference cell's probability given to level B and B's to the reference",
        ),
        (
            "coordinate_shift_omitted",
            "the levels' shift of the weight coordinate left out",
        ),
        (
            "response_shift_omitted",
            "the levels' shift of the response effects left out",
        ),
        (
            "missing_imputed_at_reference",
            "a missing category imputed at the reference level and scored as observed",
        ),
    ]
    .iter()
    .map(|(name, description)| {
        let value: f64 = subjects.iter().map(|s| nominal_oracle(s, Some(name))).sum();
        json!({"mutant": name, "description": description, "objective": value,
               "distance_from_exact": (value - exact).abs(), "production_distance": production,
               "margin": (value - exact).abs() / production.max(f64::EPSILON * exact.abs())})
    })
    .collect();
    (json!(rows), json!(mutants))
}

// ---- the ordinal covariates ----------------------------------------------------------------------

const FACTOR: [[f64; 5]; 5] = [
    [0.55, 0.0, 0.0, 0.0, 0.0],
    [0.2, 0.4, 0.0, 0.0, 0.0],
    [0.1, 0.03, 0.18, 0.0, 0.0],
    [0.5, -0.3, 0.4, 1.0, 0.0],
    [-0.2, 0.3, 0.1, 0.3, 1.0],
];
const SEVERITY: [&str; 3] = ["mild", "moderate", "severe"];
const TAU_SEV: [f64; 2] = [-0.4, 0.9];
const GRADE: [&str; 2] = ["low", "high"];
const TAU_GRADE: f64 = 0.3;

fn omega5() -> Vec<Vec<f64>> {
    (0..5)
        .map(|i| {
            (0..5)
                .map(|j| (0..5).map(|c| FACTOR[i][c] * FACTOR[j][c]).sum())
                .collect()
        })
        .collect()
}

fn ordinal_model() -> Value {
    linear_model(
        "frem-ordinal-exactness",
        vec![
            parameter("TAU_SEV1", TAU_SEV[0], "real", "covariate_threshold"),
            parameter("TAU_SEV2", TAU_SEV[1], "real", "covariate_threshold"),
            parameter("TAU_GRADE", TAU_GRADE, "real", "covariate_threshold"),
        ],
        json!({"id": "IIV", "effects": ["ETA1", "ETA2", "Z_WT", "L_SEV", "L_GRADE"],
               "covariance_cholesky": FACTOR.iter().map(|r| r.to_vec()).collect::<Vec<_>>()}),
        json!({
            "covariates": [serde_json::from_str::<Value>(WEIGHT).unwrap()],
            "categorical": [
                {"covariate": "SEV", "levels": SEVERITY, "reference": "mild",
                 "model": {"kind": "threshold", "effect": "L_SEV", "thresholds": ["TAU_SEV1", "TAU_SEV2"]}},
                {"covariate": "GRADE", "levels": GRADE, "reference": "low",
                 "model": {"kind": "threshold", "effect": "L_GRADE", "thresholds": ["TAU_GRADE"]}}
            ]
        }),
    )
}

struct OrdinalSubject {
    name: String,
    observations: Vec<(f64, usize, f64)>,
    weight: Option<f64>,
    severity: Option<usize>,
    grade: Option<usize>,
}

fn ordinal_events(subjects: &[OrdinalSubject]) -> Value {
    let mut records = Vec::new();
    for s in subjects {
        subject_records(
            &s.name,
            &[
                ("WT", s.weight.map(|w| json!(w))),
                ("SEV", s.severity.map(|l| json!(SEVERITY[l]))),
                ("GRADE", s.grade.map(|l| json!(GRADE[l]))),
            ],
            &s.observations,
            &mut records,
        );
    }
    events(
        records,
        vec![
            json!({"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.001}, "missingness": missing()}),
            json!({"id": "SEV", "value": {"type": "categorical", "levels": SEVERITY}, "missingness": missing()}),
            json!({"id": "GRADE", "value": {"type": "categorical", "levels": GRADE}, "missingness": missing()}),
        ],
    )
}

fn interval(levels: &[f64], level: usize) -> (Option<f64>, Option<f64>) {
    (
        level.checked_sub(1).map(|i| levels[i]),
        levels.get(level).copied(),
    )
}

/// `-ln p(z_O, c_O | eta)` by the oracle's conditioning.
fn ordinal_conditional(s: &OrdinalSubject, eta: &[f64]) -> f64 {
    let omega = omega5();
    let mean = vec![0.0, 0.0, MU_WT, 0.0, 0.0];
    let mut nll = 0.0;
    let mut given = vec![0, 1];
    let mut values = eta.to_vec();
    if let Some(weight) = s.weight {
        let (m, c) = reference_gaussian_conditional(&mean, &omega, &[0, 1], eta, &[2]);
        let z = ln(weight / 70.0);
        nll += 0.5 * (z - m[0]) * (z - m[0]) / c[0][0]
            + 0.5 * ln(2.0 * std::f64::consts::PI * c[0][0])
            + ln(weight);
        given.push(2);
        values.push(z);
    }
    let mut targets = Vec::new();
    let mut rectangle = Vec::new();
    if let Some(level) = s.severity {
        targets.push(3);
        rectangle.push(interval(&TAU_SEV, level));
    }
    if let Some(level) = s.grade {
        targets.push(4);
        rectangle.push(interval(&[TAU_GRADE], level));
    }
    if !targets.is_empty() {
        let (m, c) = reference_gaussian_conditional(&mean, &omega, &given, &values, &targets);
        nll -= ln(reference_rectangle_probability(&m, &c, &rectangle));
    }
    nll
}

fn ordinal_exact(s: &OrdinalSubject) -> f64 {
    let (y, mean, residual, loading) = linear(&s.observations);
    let mut ordinal = Vec::new();
    if let Some(level) = s.severity {
        ordinal.push((0, interval(&TAU_SEV, level)));
    }
    if let Some(level) = s.grade {
        ordinal.push((1, interval(&[TAU_GRADE], level)));
    }
    -reference_frem_ordinal_subject_loglik(
        &ReferenceFremSubject {
            y: &y,
            mean: &mean,
            residual_variance: &residual,
            loading: &loading,
            covariates: &[s.weight],
            unit_scale: &[1.0],
        },
        &omega5(),
        &[MU_WT],
        &[ReferenceCovariateTransform::Log { reference: 70.0 }],
        2,
        &ordinal,
    )
}

fn ordinal_section() -> Value {
    let base = vec![
        (1.0, 0, 11.4),
        (3.0, 0, 12.5),
        (2.0, 1, -1.2),
        (6.0, 1, -2.1),
    ];
    let patterns = [
        (Some(82.0), Some(2), Some(1)),
        (None, Some(0), Some(1)),
        (Some(61.0), Some(1), None),
        (Some(70.0), None, Some(0)),
        (None, None, None),
    ];
    let subjects: Vec<OrdinalSubject> = patterns
        .iter()
        .enumerate()
        .map(|(i, &(weight, severity, grade))| OrdinalSubject {
            name: format!("o{i}"),
            observations: base.clone(),
            weight,
            severity,
            grade,
        })
        .collect();
    let population = population(&ordinal_events(&subjects));
    let plan =
        bind_series_backed_covariates(compile(&ordinal_model()), &population.declarations).unwrap();
    let lee = [[FACTOR[0][0], 0.0], [FACTOR[1][0], FACTOR[1][1]]];
    let mut largest_term_error = 0.0f64;
    let mut points = 0;
    for (s, events) in subjects.iter().zip(&population.subjects) {
        let bound = bind_subject_covariates(&plan, events).unwrap().unwrap();
        let term = bound.frem_subject_term().unwrap().unwrap();
        for eta in [[0.0, 0.0], [0.4, -0.3], [-0.9, 0.7], [1.2, 0.2]] {
            let z0 = eta[0] / lee[0][0];
            let z = [z0, (eta[1] - lee[1][0] * z0) / lee[1][1]];
            let exact = ordinal_conditional(s, &eta);
            largest_term_error =
                largest_term_error.max((term.value(&z) - exact).abs() / exact.abs().max(1.0));
            points += 1;
        }
    }
    // The Laplace term's distance from the exact density, as the records grow.
    let gaps: Vec<Value> = [1usize, 3, 10, 30]
        .iter()
        .map(|&copies| {
            let mut observations = Vec::new();
            for copy in 0..copies {
                for &(t, e, y) in &base {
                    observations.push((t + 0.01 * copy as f64, e, y));
                }
            }
            let subject = OrdinalSubject {
                name: "a".into(),
                observations,
                weight: Some(82.0),
                severity: Some(2),
                grade: Some(1),
            };
            let single = crate::population(&ordinal_events(std::slice::from_ref(&subject)));
            let plan =
                bind_series_backed_covariates(compile(&ordinal_model()), &single.declarations)
                    .unwrap();
            let laplace = evaluate_population(&plan, &single, &policy())
                .unwrap()
                .subjects[0]
                .laplace_nll;
            let exact = ordinal_exact(&subject);
            json!({"records_per_endpoint": 2 * copies, "laplace": laplace, "exact": exact,
                   "gap": laplace - exact})
        })
        .collect();
    let none_observed = &subjects[4];
    let evaluation = evaluate_population(&plan, &population, &policy()).unwrap();
    let laplace_none = evaluation
        .subjects
        .iter()
        .find(|e| e.subject.0 == none_observed.name)
        .unwrap()
        .laplace_nll;
    json!({
        "term_points": points,
        "largest_term_error": largest_term_error,
        "no_ordinal_recorded_error": (laplace_none - ordinal_exact(none_observed)).abs(),
        "laplace_gap": gaps,
    })
}

fn bivariate_section() -> Value {
    let mut largest = 0.0f64;
    let mut count = 0;
    for &rho in &[
        -0.99, -0.95, -0.8, -0.5, -0.2, 0.0, 0.2, 0.5, 0.8, 0.93, 0.97, 0.995,
    ] {
        for &h in &[-3.0, -1.2, -0.3, 0.0, 0.7, 1.9] {
            for &k in &[-2.5, -0.8, 0.0, 0.4, 2.2] {
                let genz = mantra_model::frem_ordinal::bvn_lower_value(h, k, rho).unwrap();
                let oracle = reference_bivariate_normal_cdf(h, k, rho);
                largest = largest.max((genz - oracle).abs());
                count += 1;
            }
        }
    }
    json!({"points": count, "largest_absolute_error": largest})
}

fn main() {
    let path = std::env::args().nth(1).expect("the report path");
    let (oracle, mutants) = nominal_section();
    let report = json!({
        "schema_version": "mantra.frem-categorical-exactness/v1alpha1",
        "oracle": oracle,
        "mutants": mutants,
        "ordinal": ordinal_section(),
        "bivariate": bivariate_section(),
    });
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
}
