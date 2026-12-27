//! Shared by the PostRe tests: one qualified fit of the simple population, made once per test
//! binary.

use std::sync::OnceLock;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::uncertainty::{record_parameter_uncertainty, ParameterUncertaintyRequest};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_postre::{build_bank, BankInputs, PostreRequest, SurfaceBank};

const MODEL: &[u8] =
    include_bytes!("../../../../validation/basic/fixtures/simple_initial.model.json");
const EVENTS: &[u8] =
    include_bytes!("../../../../validation/basic/fixtures/simple_population.events.json");

pub struct Base {
    pub package: ModelPackage,
    pub population: SegmentedPopulation,
    pub fit: FitResult,
}

pub fn base() -> &'static Base {
    static BASE: OnceLock<Base> = OnceLock::new();
    BASE.get_or_init(|| {
        let package = load_model_package(MODEL).unwrap().package;
        let population = population_with_covariates();
        let plan = package.compile().unwrap();
        let policy = RuntimePolicy::default();
        let mut fit = fit_with_optimizer(
            OptimizerKind::Rtr,
            &plan,
            &population,
            &policy,
            &FitConfig::default(),
        )
        .unwrap();
        assert!(fit.converged);
        assert!(record_parameter_uncertainty(
            &package,
            &mut fit,
            &population,
            &policy,
            &ParameterUncertaintyRequest::default(),
        )
        .is_none());
        Base {
            package,
            population,
            fit,
        }
    })
}

pub fn request(bank: serde_json::Value) -> PostreRequest {
    serde_json::from_value(serde_json::json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": bank,
    }))
    .unwrap()
}

#[allow(dead_code)]
pub fn build(
    request: &PostreRequest,
    threads: Option<usize>,
    parent: Option<&SurfaceBank>,
) -> SurfaceBank {
    let base = base();
    let policy = RuntimePolicy {
        num_threads: threads,
        ..RuntimePolicy::default()
    };
    build_bank(
        &BankInputs {
            package: &base.package,
            fit: (&base.fit).into(),
            population: &base.population,
            policy: &policy,
            parent,
        },
        request,
    )
    .unwrap()
}

/// Each subject's declared weight and age.
pub fn covariates(i: usize) -> (f64, f64) {
    let weights = [52.0, 61.0, 70.0, 78.0, 85.0, 93.0, 104.0, 118.0];
    let ages = [44.0, 23.0, 67.0, 35.0, 51.0, 29.0, 60.0, 38.0];
    (weights[i % 8], ages[i % 8])
}

/// The simple population with two declared time-invariant covariates the model does not read.
pub fn population_with_covariates() -> SegmentedPopulation {
    population_with(&covariates)
}

/// The simple population with each subject's weight and age given by `values` (sorted subject
/// order).
pub fn population_with(values: &dyn Fn(usize) -> (f64, f64)) -> SegmentedPopulation {
    let mut document: serde_json::Value = serde_json::from_slice(EVENTS).unwrap();
    let mut subjects: Vec<String> = document["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["subject"].as_str().unwrap().to_owned())
        .collect();
    subjects.sort();
    subjects.dedup();
    let records = document["records"].as_array_mut().unwrap();
    for (i, subject) in subjects.iter().enumerate() {
        let (weight, age) = values(i);
        for (k, (id, value)) in [("WT", weight), ("AGE", age)].into_iter().enumerate() {
            records.push(serde_json::json!({
                "subject": subject, "time": 0.0, "order": null,
                "source_row": 10_000 + 2 * i + k, "kind": "covariate_value",
                "covariate": id, "value": value
            }));
        }
    }
    document["covariates"] = serde_json::json!([
        {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 30.0, "upper": 150.0},
         "missingness": {"policy": "forbidden"}},
        {"id": "AGE", "value": {"type": "numeric", "unit": "a", "lower": 18.0, "upper": 90.0},
         "missingness": {"policy": "forbidden"}}
    ]);
    let bytes = serde_json::to_vec(&document).unwrap();
    let document = load_event_document(&bytes).unwrap().document;
    compile_event_document(&document).unwrap()
}

/// A population whose weights carry most of each subject's clearance effect at the base fit, so
/// the draw bank holds a covariate signal; age is unrelated.
#[allow(dead_code)]
pub fn signal_population() -> (mantra_data::SegmentedPopulation, Vec<f64>) {
    let base = base();
    let mut subjects: Vec<_> = base.fit.population_evaluation.subjects.iter().collect();
    subjects.sort_by(|a, b| a.subject.cmp(&b.subject));
    let eta: Vec<f64> = subjects.iter().map(|s| s.eta[0]).collect();
    // Most of the effect, not all of it: a weight that carried it whole would leave clearance
    // no variance to estimate.
    let other = [0.9, -0.6, 0.2, -1.0, 0.7, -0.3, 1.0, -0.8];
    let spread = (eta.iter().map(|e| e * e).sum::<f64>() / eta.len() as f64).sqrt();
    let weights: Vec<f64> = eta
        .iter()
        .enumerate()
        .map(|(i, e)| {
            (70.0 * mantra_types::math::exp(0.5 * e + 0.5 * spread * other[i % 8]))
                .clamp(31.0, 149.0)
        })
        .collect();
    // Ages orthogonal to the weights' column, so nothing but sampling noise relates them to
    // clearance.
    let column: Vec<f64> = weights
        .iter()
        .map(|w| mantra_types::math::ln(w / 70.0))
        .collect();
    let n = column.len() as f64;
    let centre = |v: &[f64]| -> Vec<f64> {
        let mean = v.iter().sum::<f64>() / n;
        v.iter().map(|x| x - mean).collect()
    };
    let (x, mut z) = (
        centre(&column),
        centre(&[0.3, 1.0, -0.9, 0.1, -0.5, 0.8, -0.2, -0.6]),
    );
    let slope =
        x.iter().zip(&z).map(|(a, b)| a * b).sum::<f64>() / x.iter().map(|a| a * a).sum::<f64>();
    for (zi, xi) in z.iter_mut().zip(&x) {
        *zi -= slope * xi;
    }
    let ages: Vec<f64> = z.iter().map(|zi| 40.0 + 10.0 * zi).collect();
    let values = weights.clone();
    let population = population_with(&move |i| (values[i], ages[i]));
    (population, weights)
}

/// The covariate effect the synthetic subject terms carry: `CL` moved by `0.75 ln(WT / 70)`.
#[allow(dead_code)]
pub const BETA_WT: f64 = 0.75;

/// The bank with subject `i`'s term `1/2 sum_a h_a (z_a - m_ia)^2 + i`, `m_i,CL` moved by
/// `BETA_WT ln(WT_i / 70)`.
#[allow(dead_code)]
pub fn signal(bank: &SurfaceBank) -> SurfaceBank {
    let anchor: Vec<f64> = bank.axes.iter().map(|axis| axis.base).collect();
    let mut bank = bank.clone();
    for point in &mut bank.points {
        point.failures.clear();
        point.stopped_short.clear();
        let z = point.coordinates.clone();
        for (i, value) in point.nll.iter_mut().enumerate() {
            let (weight, _) = covariates(i);
            let m = [
                anchor[0] + BETA_WT * mantra_types::math::ln(weight / 70.0),
                anchor[1],
            ];
            let h = [400.0, 40.0];
            *value = Some(
                0.5 * (h[0] * (z[0] - m[0]).powi(2) + h[1] * (z[1] - m[1]).powi(2)) + i as f64,
            );
        }
    }
    bank.digest = Some(mantra_postre::bank_digest(&bank).unwrap());
    bank
}

/// A two-axis covariance bank of the simple population.
#[allow(dead_code)]
pub fn two_axis_bank() -> SurfaceBank {
    build(
        &request(serde_json::json!({
            "axes": ["CL", "V"],
            "design": {"kind": "sobol_covariance", "points_per_scramble": 32, "scrambles": 3,
                       "diagnostic_scrambles": 1, "inflation": 4.0},
            "seed": 318
        })),
        None,
        None,
    )
}

/// The simple population with weight, age and a declared categorical covariate `SEX` (levels
/// `F` and `M`), each subject's level given by `sex` (sorted subject order; none: no record).
#[allow(dead_code)]
pub fn population_with_sex(sex: &dyn Fn(usize) -> Option<&'static str>) -> SegmentedPopulation {
    let mut document: serde_json::Value = serde_json::from_slice(EVENTS).unwrap();
    let mut subjects: Vec<String> = document["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["subject"].as_str().unwrap().to_owned())
        .collect();
    subjects.sort();
    subjects.dedup();
    // A declaration admits a missing state only where a subject has one.
    let sex_missingness = if (0..subjects.len()).any(|i| sex(i).is_none()) {
        serde_json::json!({"policy": "explicit_states", "states": ["not_recorded"]})
    } else {
        serde_json::json!({"policy": "forbidden"})
    };
    let records = document["records"].as_array_mut().unwrap();
    for (i, subject) in subjects.iter().enumerate() {
        let (weight, age) = covariates(i);
        for (k, (id, value)) in [("WT", weight), ("AGE", age)].into_iter().enumerate() {
            records.push(serde_json::json!({
                "subject": subject, "time": 0.0, "order": null,
                "source_row": 10_000 + 3 * i + k, "kind": "covariate_value",
                "covariate": id, "value": value
            }));
        }
        let mut record = serde_json::json!({
            "subject": subject, "time": 0.0, "order": null,
            "source_row": 10_000 + 3 * i + 2, "kind": "covariate_value", "covariate": "SEX"
        });
        match sex(i) {
            Some(level) => record["value"] = serde_json::json!(level),
            None => record["missing"] = serde_json::json!("not_recorded"),
        }
        records.push(record);
    }
    document["covariates"] = serde_json::json!([
        {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 30.0, "upper": 150.0},
         "missingness": {"policy": "forbidden"}},
        {"id": "AGE", "value": {"type": "numeric", "unit": "a", "lower": 18.0, "upper": 90.0},
         "missingness": {"policy": "forbidden"}},
        {"id": "SEX", "value": {"type": "categorical", "levels": ["F", "M"]},
         "missingness": sex_missingness}
    ]);
    let bytes = serde_json::to_vec(&document).unwrap();
    let document = load_event_document(&bytes).unwrap().document;
    compile_event_document(&document).unwrap()
}
