//! The linear-Gaussian fixture with ordinal FREM covariates (issue #494): `y = A_i + B_i t + e`, the
//! weight less 70 kg and two ordinal covariates' latent coordinates jointly Gaussian with
//! `(A_i, B_i)`. Severity has four levels, so its thresholds have a gap no change of location and
//! scale reaches; grade has two. Each covariate is missing in some subjects. The likelihood is
//! `mantra-reference`'s: a normal density times a rectangle's probability, with no approximation.

#![allow(dead_code)]

use super::linear_gaussian::{root, Normals, LMM_MODEL, TIMES};
use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_model::{load_model_package, ExecutableModelPlan, ScientificModel};
use mantra_reference::frem::{
    reference_frem_ordinal_subject_loglik, ReferenceCovariateTransform, ReferenceFremSubject,
};
use serde_json::{json, Value};

pub const SEVERITY: [&str; 4] = ["none", "mild", "moderate", "severe"];
pub const GRADE: [&str; 2] = ["low", "high"];
pub const THRESHOLDS: [&str; 4] = ["TAU_SEV1", "TAU_SEV2", "TAU_SEV3", "TAU_GRADE"];

pub struct Subject {
    pub y: Vec<f64>,
    pub z: Option<f64>,
    pub severity: Option<usize>,
    pub grade: Option<usize>,
}

pub fn data(n: usize) -> (Vec<Subject>, SegmentedPopulation) {
    simulated(n, true)
}

/// [`data`] with every level a value not recorded.
pub fn data_without_levels(n: usize) -> (Vec<Subject>, SegmentedPopulation) {
    simulated(n, false)
}

fn simulated(n: usize, levels: bool) -> (Vec<Subject>, SegmentedPopulation) {
    let mut normals = Normals(494_303);
    let (mut records, mut subjects) = (Vec::new(), Vec::new());
    for i in 0..n {
        let u: Vec<f64> = (0..5).map(|_| normals.next()).collect();
        let (a, b) = (10.0 + u[0], 0.5 + 0.05 * u[0] + 0.2 * u[1]);
        let z = 1.0 + 4.0 * u[0] + 3.0 * u[1] + 8.0 * u[2];
        let severity = 0.8 * u[0] - 0.5 * u[1] + 0.4 * u[2] + u[3];
        let grade = -0.3 * u[0] + 0.9 * u[1] + 0.2 * u[2] + 0.6 * u[3] + u[4];
        let level = |latent: f64, cuts: &[f64]| cuts.iter().filter(|cut| latent > **cut).count();
        let subject = Subject {
            y: TIMES
                .iter()
                .map(|t| a + b * t + 0.3 * normals.next())
                .collect(),
            z: (i % 4 != 2).then_some(z),
            severity: (levels && i % 6 != 3).then_some(level(severity, &[-0.9, 0.2, 0.8])),
            grade: (levels && i % 5 != 1).then_some(level(grade, &[0.3])),
        };
        let id = format!("s{i:03}");
        let mut push = |mut record: Value| {
            record["subject"] = json!(id);
            record["order"] = Value::Null;
            record["source_row"] = json!(records.len());
            records.push(record);
        };
        let mut covariate = |id: &str, value: Option<Value>| {
            let mut record = json!({"time": 0.0, "kind": "covariate_value", "covariate": id});
            match value {
                Some(value) => record["value"] = value,
                None => record["missing"] = json!("not_recorded"),
            }
            push(record);
        };
        covariate("SEV", subject.severity.map(|k| json!(SEVERITY[k])));
        covariate("GRADE", subject.grade.map(|k| json!(GRADE[k])));
        covariate("WT", subject.z.map(|z| json!(z + 70.0)));
        for (t, y) in TIMES.iter().zip(&subject.y) {
            push(json!({"time": t, "kind": "observation", "value": y}));
        }
        subjects.push(subject);
    }
    let missing = json!({"policy": "explicit_states", "states": ["not_recorded"]});
    let categories = |id: &str, levels: &[&str]| json!({"id": id, "value": {"type": "categorical", "levels": levels}, "missingness": missing});
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [categories("SEV", &SEVERITY), categories("GRADE", &GRADE),
            {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.0, "upper": 400.0},
             "missingness": missing}],
        "records": records});
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    (subjects, compile_event_document(&events.document).unwrap())
}

pub fn plan() -> ExecutableModelPlan {
    let mut document: Value =
        serde_json::from_slice(&std::fs::read(root().join(LMM_MODEL)).unwrap()).unwrap();
    let model = &mut document["scientific_model"];
    let parameters = model["parameters"].as_array_mut().unwrap();
    let mut declare = |id: &str, value: f64, unit: &str, role: &str| {
        parameters.push(json!({"id": id, "value": value, "unit": {"symbol": unit},
            "domain": "real", "role": role}));
    };
    declare("MU_WT", 0.0, "kg", "covariate_mean");
    for (id, value) in THRESHOLDS.iter().zip([-0.5, 0.0, 0.5, 0.0]) {
        declare(id, value, "1", "covariate_threshold");
    }
    let threshold = |covariate: &str, levels: &[&str], effect: &str, thresholds: &[&str]| {
        json!({"covariate": covariate, "levels": levels, "reference": levels[0],
            "model": {"kind": "threshold", "effect": effect, "thresholds": thresholds}})
    };
    model["random_effects"] = json!([{"id": "IIV",
        "effects": ["ETA_A", "ETA_B", "Z_WT", "L_SEV", "L_GRADE"],
        "covariance_cholesky": [[1.2, 0.0, 0.0, 0.0, 0.0], [0.02, 0.28, 0.0, 0.0, 0.0],
            [1.0, 0.5, 12.0, 0.0, 0.0], [0.1, 0.1, 0.1, 1.0, 0.0], [0.1, 0.1, 0.1, 0.1, 1.0]]}]);
    model["frem"] = json!({
        "covariates": [{"effect": "Z_WT", "covariate": "WT", "unit": {"symbol": "kg"},
            "transform": {"kind": "identity", "reference": 70.0}, "mean": "MU_WT"}],
        "categorical": [threshold("SEV", &SEVERITY, "L_SEV", &THRESHOLDS[..3]),
            threshold("GRADE", &GRADE, "L_GRADE", &THRESHOLDS[3..])]});
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

pub fn value(model: &ScientificModel, id: &str) -> f64 {
    let mut parameters = model.parameters.iter();
    parameters.find(|p| p.id.0 == id).unwrap().value
}

/// The joint covariance of `(a, b, z, l_severity, l_grade)`, from the model as it is written.
pub fn covariance(model: &ScientificModel) -> Vec<Vec<f64>> {
    let block = &model.random_effects[0];
    let Some(factor) = &block.covariance_cholesky else {
        return block.covariance.clone();
    };
    let n = factor.len();
    let of = |i: usize, j: usize| (0..n).map(|k| factor[i][k] * factor[j][k]).sum();
    (0..n).map(|i| (0..n).map(|j| of(i, j)).collect()).collect()
}

/// `-ln p(y, z, levels)` of the population, exactly.
pub fn exact(model: &ScientificModel, subjects: &[Subject]) -> f64 {
    let omega = covariance(model);
    let (a, b) = (value(model, "A"), value(model, "B"));
    let variance = value(model, "SIGMA_ADD").powi(2);
    let cuts: Vec<f64> = THRESHOLDS.iter().map(|id| value(model, id)).collect();
    let interval = |cuts: &[f64], level: usize| {
        let lower = level.checked_sub(1).map(|t| cuts[t]);
        (lower, cuts.get(level).copied())
    };
    let of = |subject: &Subject| {
        let mean: Vec<f64> = TIMES.iter().map(|t| a + b * t).collect();
        let loading: Vec<Vec<f64>> = TIMES.iter().map(|t| vec![1.0, *t]).collect();
        let mut ordinal = Vec::new();
        ordinal.extend(subject.severity.map(|k| (0, interval(&cuts[..3], k))));
        ordinal.extend(subject.grade.map(|k| (1, interval(&cuts[3..], k))));
        reference_frem_ordinal_subject_loglik(
            &ReferenceFremSubject {
                y: &subject.y,
                mean: &mean,
                loading: &loading,
                residual_variance: &[variance; TIMES.len()],
                covariates: &[subject.z.map(|z| z + 70.0)],
                unit_scale: &[1.0],
            },
            &omega,
            &[value(model, "MU_WT")],
            &[ReferenceCovariateTransform::Identity { reference: 70.0 }],
            2,
            &ordinal,
        )
    };
    -subjects.iter().map(of).sum::<f64>()
}

/// One coordinate of the exact likelihood, in the model as it is written.
#[derive(Clone, Copy)]
pub enum Coordinate {
    Parameter(&'static str),
    /// An entry of the joint covariance's Cholesky factor.
    Factor(usize, usize),
}

pub fn factor(model: &ScientificModel) -> Vec<Vec<f64>> {
    mantra_model::cholesky(&covariance(model)).unwrap()
}

/// Every coordinate a fit moves, with its scale: the latent coordinates' means and factor diagonals
/// are fixed.
pub fn coordinates(model: &ScientificModel) -> Vec<(Coordinate, f64)> {
    let factor = factor(model);
    let scale = |i: usize| factor[i].iter().map(|v| v * v).sum::<f64>().sqrt();
    let means = ["A", "B", "MU_WT"].iter().enumerate();
    let mut found: Vec<(Coordinate, f64)> = means
        .map(|(i, id)| (Coordinate::Parameter(id), scale(i)))
        .collect();
    found.extend(THRESHOLDS.map(|id| (Coordinate::Parameter(id), 1.0)));
    found.push((
        Coordinate::Parameter("SIGMA_ADD"),
        value(model, "SIGMA_ADD"),
    ));
    for i in 0..5 {
        let free = (0..=i).filter(|&j| j < i || i < 3);
        found.extend(free.map(|j| (Coordinate::Factor(i, j), scale(i))));
    }
    found
}

fn moved(
    model: &ScientificModel,
    (coordinate, scale): (Coordinate, f64),
    h: f64,
) -> ScientificModel {
    let mut model = model.clone();
    match coordinate {
        Coordinate::Parameter(id) => {
            let mut parameters = model.parameters.iter_mut();
            parameters.find(|p| p.id.0 == id).unwrap().value += h * scale;
        }
        Coordinate::Factor(i, j) => {
            let mut factor = factor(&model);
            factor[i][j] += h * scale;
            model.random_effects[0].covariance_cholesky = Some(factor);
        }
    }
    model
}

/// [`exact`]'s derivatives by central differences, each over its coordinate's scale.
pub fn gradient(
    model: &ScientificModel,
    subjects: &[Subject],
    coordinates: &[(Coordinate, f64)],
) -> Vec<f64> {
    let h = 1e-4;
    let at = |c, h| exact(&moved(model, c, h), subjects);
    let of = |&c: &(Coordinate, f64)| (at(c, h) - at(c, -h)) / (2.0 * h);
    coordinates.iter().map(of).collect()
}

/// How far [`exact`] is above its minimum, to second order: half the Newton decrement squared.
pub fn excess(model: &ScientificModel, subjects: &[Subject]) -> f64 {
    let coordinates = coordinates(model);
    let slope = gradient(model, subjects, &coordinates);
    let (n, h) = (coordinates.len(), 1e-3);
    let at = |a: usize, x: f64, b: usize, y: f64| {
        let model = moved(&moved(model, coordinates[a], x), coordinates[b], y);
        exact(&model, subjects)
    };
    let mut hessian = vec![vec![0.0; n]; n];
    for (a, row) in hessian.iter_mut().enumerate() {
        for (b, entry) in row.iter_mut().enumerate() {
            let up = at(a, h, b, h) - at(a, h, b, -h);
            let down = at(a, -h, b, h) - at(a, -h, b, -h);
            *entry = (up - down) / (4.0 * h * h);
        }
    }
    let root = mantra_model::cholesky(&hessian).expect("near a minimum");
    let mut solved: Vec<f64> = Vec::new();
    for i in 0..n {
        let known: f64 = (0..i).map(|j| root[i][j] * solved[j]).sum();
        solved.push((slope[i] - known) / root[i][i]);
    }
    0.5 * solved.iter().map(|v| v * v).sum::<f64>()
}
