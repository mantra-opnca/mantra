//! Issue #202's every-commit evidence: population priors against independent oracles and in
//! every estimator. Writes `validation/population_prior/reports/evidence.json`, which
//! `verify_population_prior.py` checks against SciPy and `render_population_prior.py` turns into
//! the README's tables.
//!
//! 1. Densities: each family and measure's value at a model's point, with what the verifier needs
//!    to recompute it with `scipy.stats` (the inverse-Wishart through `scipy.stats.invwishart`).
//! 2. The NWPRI reading: a 1 x 1 `nwpri` unit at `df = 2 alpha`, `omega_p = beta / alpha` against
//!    the inverse-gamma `(alpha, beta)` NONMEM's guide declares it to be; each reading's mode, mean
//!    and `E[Omega^-1]^-1`, which the verifier takes from SciPy.
//! 3. The Gaussian update on the linear mixed model, in every estimator, and the shrinkage path
//!    from the data's estimate to the prior's mean as the prior's precision grows.
//! 4. `posterior_local`: its fixed-effect precision block against `H_D + C^-1`.
//! 5. A prior made from a fit of one study, read by a fit of a second, against the pooled fit.
//! 6. The refusals, each by name.

#![allow(clippy::needless_range_loop)]

use std::path::{Path, PathBuf};

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::population_prior::{
    check_population_prior, population_prior_term_at_plan, prior_from_fit, ConversionSource,
    CovarianceCenter, DataOverlap, ParameterMapping, PopulationPriorDocument,
    PriorConversionRequest, PriorTransport,
};
use mantra_fit::{
    estimate_parameter_uncertainty, fit_first_order_gaussian, fit_iterative_two_stage,
    fit_with_optimizer, FitConfig, FitResult, IterativeTwoStagePolicy, LatentCoordinates,
    OptimizerKind, ParameterUncertaintyRequest, PopulationObjective,
};
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_reference::likelihood::reference_matrix_inverse;
use mantra_reference::population_prior::reference_gaussian_update;
use mantra_types::math;
use serde_json::{json, Value};

const ORAL: &str = "fixtures/one_compartment_oral.model.json";
const LMM: &str = "validation/design_information/fixtures/lmm.model.json";
const TIMES: [f64; 5] = [0.5, 1.0, 2.0, 4.0, 8.0];
const SIGMA: f64 = 0.3;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root().join(path)).unwrap()).unwrap()
}

fn package_of(document: &Value) -> ModelPackage {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
}

fn compile(document: &Value) -> ExecutableModelPlan {
    package_of(document).compile().unwrap()
}

fn prior(factors: Value) -> PopulationPriorDocument {
    serde_json::from_value(json!({
        "schema_version": "mantra.population-prior/v1alpha1",
        "factors": factors,
    }))
    .unwrap()
}

/// 1. Each family and measure at the oral model's own point.
fn densities() -> Value {
    let oral = read(ORAL);
    let plan = compile(&oral);
    let cases = vec![
        (
            "normal on CL, natural, truncated",
            json!({"kind": "scalar", "parameter": "CL", "measure": "natural",
            "family": {"kind": "normal", "mean": 5.0, "dispersion": {"historical_se": {"value": 1.5, "as": "prior_sd"}}},
            "support": "truncate_to_parameter_domain"}),
        ),
        (
            "normal on log CL, chart",
            json!({"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "log_positive",
            "family": {"kind": "normal", "mean": 1.5, "dispersion": {"interval": {"lower": 1.5 - 0.4, "upper": 1.5 + 0.4, "probability": 0.9}}}}),
        ),
        (
            "lognormal on V, natural",
            json!({"kind": "scalar", "parameter": "V", "measure": "natural",
            "family": {"kind": "lognormal", "median": 18.0, "gsd": 1.3}}),
        ),
        (
            "student_t on log Ka, chart",
            json!({"kind": "scalar", "parameter": "Ka", "measure": "chart", "chart": "log_positive",
            "family": {"kind": "student_t", "nu": 4.0, "location": 0.0, "dispersion": {"scale": 0.5}}}),
        ),
        (
            "half student_t on SIGMA_ADD, natural, truncated",
            json!({"kind": "scalar", "parameter": "SIGMA_ADD", "measure": "natural",
            "family": {"kind": "student_t", "nu": 3.0, "location": 0.0, "dispersion": {"sd": 0.2}},
            "support": "truncate_to_parameter_domain"}),
        ),
        (
            "inverse_gamma on SIGMA_PROP, natural",
            json!({"kind": "scalar", "parameter": "SIGMA_PROP", "measure": "natural",
            "family": {"kind": "inverse_gamma", "alpha": 3.0, "beta": 0.25}}),
        ),
        (
            "multivariate_normal on log CL, log V, chart",
            json!({"kind": "multivariate_normal", "parameters": ["CL", "V"],
            "measure": "chart", "charts": ["log_positive", "log_positive"], "mean": [1.5, 3.0],
            "covariance": [[0.04, 0.012], [0.012, 0.0225]]}),
        ),
        (
            "multivariate_normal on log CL, log V, by precision x 0.5",
            json!({"kind": "multivariate_normal", "parameters": ["CL", "V"],
            "measure": "chart", "charts": ["log_positive", "log_positive"], "mean": [1.5, 3.0],
            "precision": [[31.25, -16.666666666666668], [-16.666666666666668, 55.55555555555556]], "precision_multiplier": 0.5}),
        ),
        (
            "inverse_wishart on Omega, nwpri",
            json!({"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
            "input": {"convention": "nwpri", "omega_p": [[0.1, 0.02, 0.0], [0.02, 0.08, 0.01], [0.0, 0.01, 0.2]], "df": 9.0}}),
        ),
        (
            "inverse_wishart on Omega, mode, declared out of order",
            json!({"kind": "inverse_wishart", "effects": ["ETA_KA", "ETA_CL", "ETA_V"],
            "input": {"convention": "mode", "matrix": [[0.2, 0.0, 0.01], [0.0, 0.1, 0.02], [0.01, 0.02, 0.08]], "df": 7.0}}),
        ),
    ];
    let values: Value = oral["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| (p["id"].as_str().unwrap().to_string(), p["value"].clone()))
        .collect::<serde_json::Map<String, Value>>()
        .into();
    let omega = oral["scientific_model"]["random_effects"][0]["covariance"].clone();
    let rows: Vec<Value> = cases
        .into_iter()
        .map(|(case, factor)| {
            let term =
                population_prior_term_at_plan(&prior(json!([factor.clone()])), &plan).unwrap();
            json!({
                "case": case,
                "factor": factor,
                "labels": term.labels,
                "coordinates": term.coordinates,
                "value": term.value,
            })
        })
        .collect();
    json!({"model": ORAL, "parameter_values": values, "omega": omega,
           "omega_effects": ["ETA_CL", "ETA_V", "ETA_KA"], "cases": rows})
}

/// 2. The NWPRI reading against NONMEM's inverse-gamma substitution, and each reading's summaries.
fn nwpri() -> Value {
    let mut oral = read(ORAL);
    let block = &mut oral["scientific_model"]["random_effects"][0];
    block["structure"] =
        json!({"kind": "block_diagonal", "blocks": [["ETA_CL", "ETA_V"], ["ETA_KA"]]});
    let mut identity = Vec::new();
    for (alpha, beta) in [(2.5_f64, 0.3_f64), (6.0, 1.2), (15.0, 0.9)] {
        for variance in [0.05_f64, 0.16, 0.6] {
            let mut edited = oral.clone();
            edited["scientific_model"]["random_effects"][0]["covariance"][2][2] = json!(variance);
            let plan = compile(&edited);
            let document = prior(json!([{"kind": "inverse_wishart", "effects": ["ETA_KA"],
                "input": {"convention": "nwpri", "omega_p": [[beta / alpha]], "df": 2.0 * alpha}}]));
            let term = population_prior_term_at_plan(&document, &plan).unwrap();
            identity.push(
                json!({"alpha": alpha, "beta": beta, "variance": variance, "value": term.value}),
            );
        }
    }
    let plan = compile(&read(ORAL));
    let matrix = [[0.09, 0.01, 0.0], [0.01, 0.09, 0.0], [0.0, 0.0, 0.16]];
    let readings: Vec<Value> = ["nwpri", "mode"]
        .iter()
        .map(|convention| {
            let input = if *convention == "nwpri" {
                json!({"convention": "nwpri", "omega_p": matrix, "df": 12.0})
            } else {
                json!({"convention": "mode", "matrix": matrix, "df": 12.0})
            };
            let check = check_population_prior(
                &prior(json!([{"kind": "inverse_wishart", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "input": input}])),
                &plan,
            )
            .unwrap();
            json!({"convention": convention, "matrix": matrix, "df": 12.0,
                   "details": serde_json::to_value(&check.factors[0].details).unwrap()})
        })
        .collect();
    json!({"identity": identity, "readings": readings})
}

/// A deterministic standard normal stream (a 64-bit LCG through Box-Muller).
struct Normals(u64);

impl Normals {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn next(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * math::ln(u)).sqrt() * math::cos(2.0 * std::f64::consts::PI * v)
    }
}

/// `subjects` subjects of the linear mixed model at `(A, B) = (10, 0.5)`, with their
/// observations; `first` numbers the subjects (two studies stay distinct when pooled).
fn lmm_records(subjects: usize, seed: u64, first: usize) -> (Vec<Vec<f64>>, Vec<Value>) {
    let mut normals = Normals(seed);
    let mut records = Vec::new();
    let mut observations = Vec::new();
    for i in 0..subjects {
        let z1 = normals.next();
        let z2 = normals.next();
        let eta_b = 0.05 * z1 + (0.04f64 - 0.0025).sqrt() * z2;
        let mut y = Vec::new();
        for &t in &TIMES {
            let value = 10.0 + z1 + (0.5 + eta_b) * t + SIGMA * normals.next();
            y.push(value);
            records.push(json!({"subject": format!("s{:04}", first + i), "time": t, "order": null,
                                "source_row": records.len(), "kind": "observation", "value": value}));
        }
        observations.push(y);
    }
    (observations, records)
}

fn population(records: &[Value]) -> SegmentedPopulation {
    let records: Vec<Value> = records
        .iter()
        .enumerate()
        .map(|(row, r)| {
            let mut r = r.clone();
            r["source_row"] = json!(row);
            r
        })
        .collect();
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&events.document).unwrap()
}

fn lmm_plan() -> ExecutableModelPlan {
    let mut package = read(LMM);
    for parameter in package["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        match parameter["id"].as_str().unwrap() {
            "A" => parameter["value"] = json!(9.0),
            "B" => parameter["value"] = json!(0.7),
            _ => {}
        }
    }
    compile(&package)
}

/// `(H_D, x_hat)`: the GLS precision and estimate of `(A, B)` at Omega `omega` and sigma `sigma`.
fn gls(observations: &[Vec<f64>], omega: &[Vec<f64>], sigma: f64) -> (Vec<Vec<f64>>, Vec<f64>) {
    let n = TIMES.len();
    let mut v = vec![vec![0.0; n]; n];
    for a in 0..n {
        for b in 0..n {
            let za = [1.0, TIMES[a]];
            let zb = [1.0, TIMES[b]];
            v[a][b] = (0..2)
                .map(|i| (0..2).map(|j| za[i] * omega[i][j] * zb[j]).sum::<f64>())
                .sum::<f64>()
                + if a == b { sigma * sigma } else { 0.0 };
        }
    }
    let v_inverse = reference_matrix_inverse(&v).unwrap();
    let mut h = vec![vec![0.0; 2]; 2];
    let mut rhs = [0.0; 2];
    for y in observations {
        for i in 0..2 {
            for a in 0..n {
                for b in 0..n {
                    let xa = [1.0, TIMES[a]];
                    let xb = [1.0, TIMES[b]];
                    let w = xa[i] * v_inverse[a][b];
                    rhs[i] += w * y[b];
                    for j in 0..2 {
                        h[i][j] += w * xb[j];
                    }
                }
            }
        }
    }
    let covariance = reference_matrix_inverse(&h).unwrap();
    let x_hat = (0..2)
        .map(|i| (0..2).map(|j| covariance[i][j] * rhs[j]).sum())
        .collect();
    (h, x_hat)
}

fn value(model: &mantra_model::ScientificModel, id: &str) -> f64 {
    model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .unwrap()
        .value
}

const MEAN: [f64; 2] = [8.0, 0.9];
const C: [[f64; 2]; 2] = [[0.04, 0.002], [0.002, 0.0025]];

fn gaussian_prior(w: Option<f64>) -> PopulationPriorDocument {
    prior(
        json!([{"kind": "multivariate_normal", "parameters": ["A", "B"], "measure": "natural",
                  "mean": MEAN, "covariance": C, "precision_multiplier": w}]),
    )
}

fn config(document: PopulationPriorDocument) -> FitConfig {
    FitConfig {
        max_iterations: 400,
        gradient_tolerance: 1e-7,
        objective_tolerance: 1e-14,
        population_prior: Some(Box::new(document)),
        ..FitConfig::default()
    }
}

/// The analytic update at a fitted model's own Omega and sigma, with precision multiplier `w`.
fn update_at(
    model: &mantra_model::ScientificModel,
    observations: &[Vec<f64>],
    w: f64,
) -> (Vec<f64>, Vec<f64>) {
    let (h_d, x_hat) = gls(
        observations,
        &model.random_effects[0].covariance,
        value(model, "SIGMA_ADD"),
    );
    let c: Vec<Vec<f64>> = C
        .iter()
        .map(|row| row.iter().map(|v| v / w).collect())
        .collect();
    let (map, _) = reference_gaussian_update(&h_d, &x_hat, &c, &MEAN).unwrap();
    (map, x_hat)
}

/// 3. Every estimator against the update, and the shrinkage path.
fn gaussian_update() -> Value {
    let (observations, records) = lmm_records(30, 202, 0);
    let population = population(&records);
    let plan = lmm_plan();
    let policy = RuntimePolicy::default();
    let mut rows = Vec::new();
    let mut record =
        |name: &str, model: &mantra_model::ScientificModel, objective: f64, total: f64| {
            let (map, x_hat) = update_at(model, &observations, 1.0);
            let got = [value(model, "A"), value(model, "B")];
            let error = (0..2)
                .map(|k| (got[k] - map[k]).abs() / (1.0 + map[k].abs()))
                .fold(0.0, f64::max);
            rows.push(
                json!({"estimator": name, "estimate": got, "update": map, "data_estimate": x_hat,
                         "largest_relative_error": error,
                         "objective_is_likelihood_plus_prior": objective == total}),
            );
        };
    for optimizer in [
        OptimizerKind::Rtr,
        OptimizerKind::Rbfgs,
        OptimizerKind::Fisher,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Bfgs,
        OptimizerKind::Lbfgs,
        OptimizerKind::Euclidean,
    ] {
        let fit = fit_with_optimizer(
            optimizer,
            &plan,
            &population,
            &policy,
            &config(gaussian_prior(None)),
        )
        .unwrap();
        let total = fit.population_prior.as_ref().unwrap().components.total;
        record(optimizer.name(), &fit.model, fit.objective, total);
    }
    for coordinates in [LatentCoordinates::Centered, LatentCoordinates::NonCentered] {
        let fit = fit_with_optimizer(
            OptimizerKind::JointSimultaneous,
            &plan,
            &population,
            &policy,
            &FitConfig {
                latent_coordinates: coordinates,
                ..config(gaussian_prior(None))
            },
        )
        .unwrap();
        let total = fit.population_prior.as_ref().unwrap().components.total;
        record(
            &format!("joint-simultaneous ({coordinates:?})"),
            &fit.model,
            fit.objective,
            total,
        );
    }
    let fo = fit_first_order_gaussian(
        &plan,
        &population,
        &policy,
        &FitConfig {
            population_objective: PopulationObjective::FirstOrderGaussianContinuous {
                information: Default::default(),
            },
            gradient_tolerance: 1e-5,
            ..config(gaussian_prior(None))
        },
    )
    .unwrap();
    let total = fo.population_prior.as_ref().unwrap().components.total;
    record(
        "full-fisher-rao-trust-region (FirstOrderGaussianContinuous)",
        &fo.model,
        fo.objective,
        total,
    );
    let its = fit_iterative_two_stage(
        &plan,
        &population,
        &policy,
        &FitConfig {
            max_iterations: 500,
            gradient_tolerance: 1e-12,
            population_objective: PopulationObjective::IterativeTwoStageGaussian,
            iterative_two_stage: Some(IterativeTwoStagePolicy {
                conditional_maximization_steps: 60,
                fixed_point_tolerance: 1e-11,
                ..IterativeTwoStagePolicy::default()
            }),
            ..config(gaussian_prior(None))
        },
    )
    .unwrap();
    let total = its.population_prior.as_ref().unwrap().components.total;
    record(
        "iterative-two-stage (MAP-EM)",
        &its.model,
        its.objective,
        total,
    );
    // The shrinkage path: the posterior mode of A from the data's estimate to the prior's mean.
    let mut path = Vec::new();
    for k in -6..=6 {
        let w = math::powf(10.0, 0.5 * k as f64);
        let fit = fit_with_optimizer(
            OptimizerKind::Rtr,
            &plan,
            &population,
            &policy,
            &config(gaussian_prior(Some(w))),
        )
        .unwrap();
        let (map, x_hat) = update_at(&fit.model, &observations, w);
        path.push(
            json!({"precision_multiplier": w, "a": value(&fit.model, "A"), "a_update": map[0],
                         "a_data": x_hat[0], "b": value(&fit.model, "B"), "b_update": map[1]}),
        );
    }
    json!({"subjects": 30, "prior_mean": MEAN, "prior_covariance": C, "estimators": rows, "path": path})
}

fn lmm_package() -> ModelPackage {
    package_of(&read(LMM))
}

/// 4. The posterior's local precision on (A, B) against `H_D + C^-1`.
fn posterior_local() -> Value {
    let (observations, records) = lmm_records(30, 202, 0);
    let population = population(&records);
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &lmm_plan(),
        &population,
        &RuntimePolicy::default(),
        &config(gaussian_prior(None)),
    )
    .unwrap();
    let report = estimate_parameter_uncertainty(
        &lmm_package(),
        &fit,
        &population,
        &RuntimePolicy::default(),
        &ParameterUncertaintyRequest::default(),
    )
    .unwrap();
    let posterior = report.posterior_local.as_ref().unwrap();
    let precision = reference_matrix_inverse(
        posterior
            .coordinate_matrix_summary
            .covariance
            .as_ref()
            .unwrap(),
    )
    .unwrap();
    let (h_d, _) = gls(
        &observations,
        &fit.model.random_effects[0].covariance,
        value(&fit.model, "SIGMA_ADD"),
    );
    let c_inverse =
        reference_matrix_inverse(&C.iter().map(|r| r.to_vec()).collect::<Vec<_>>()).unwrap();
    let expected: Vec<Vec<f64>> = (0..2)
        .map(|i| (0..2).map(|j| h_d[i][j] + c_inverse[i][j]).collect())
        .collect();
    let got: Vec<Vec<f64>> = (0..2).map(|i| precision[i][..2].to_vec()).collect();
    json!({
        "precision": got,
        "expected": expected,
        "posterior_outcome": format!("{:?}", posterior.metric_spectrum.outcome),
        "posterior_ridge": posterior.effective_relative_ridge,
        "likelihood_outcome": format!("{:?}", report.metric_spectrum.outcome),
        "likelihood_ridge": report.provenance.effective_relative_ridge,
        "qualified": report.qualification.qualified,
    })
}

/// 5. Study A's fit as a prior for study B, against the pooled fit of both.
fn sequential() -> Value {
    let policy = RuntimePolicy::default();
    let (_, records_a) = lmm_records(40, 11, 0);
    let (_, records_b) = lmm_records(40, 29, 1000);
    let plan = lmm_plan();
    let fit_of = |records: &[Value], document: Option<PopulationPriorDocument>| -> FitResult {
        let config = FitConfig {
            population_prior: document.map(Box::new),
            ..FitConfig::default()
        };
        fit_with_optimizer(
            OptimizerKind::Rtr,
            &plan,
            &population(records),
            &policy,
            &config,
        )
        .unwrap()
    };
    let fit_a = fit_of(&records_a, None);
    let report_a = estimate_parameter_uncertainty(
        &lmm_package(),
        &fit_a,
        &population(&records_a),
        &policy,
        &ParameterUncertaintyRequest::default(),
    )
    .unwrap();
    let mut rows = Vec::new();
    for (transport, omega) in [
        (PriorTransport::Chart, None),
        (PriorTransport::Natural, None),
        (PriorTransport::Chart, Some((CovarianceCenter::Nwpri, 40.0))),
        (PriorTransport::Chart, Some((CovarianceCenter::Mode, 40.0))),
    ] {
        let request = PriorConversionRequest {
            mapping: ["A", "B"]
                .iter()
                .map(|id| ParameterMapping {
                    source: id.to_string(),
                    target: id.to_string(),
                })
                .collect(),
            covariance_units: omega
                .map(|(_, df)| {
                    vec![mantra_fit::population_prior::CovarianceUnitRequest {
                        source_effects: vec!["ETA_A".into(), "ETA_B".into()],
                        target_effects: vec!["ETA_A".into(), "ETA_B".into()],
                        df,
                    }]
                })
                .unwrap_or_default(),
            center: omega.map_or(CovarianceCenter::Nwpri, |(center, _)| center),
            transport,
            data_overlap: DataOverlap::DisjointSubjects,
            precision_multiplier: None,
            allow_unqualified: false,
            source_posterior_as_prior: false,
        };
        let source = ConversionSource {
            fit: &fit_a,
            report: &report_a,
            estimates_sha256: "study-a".into(),
            uncertainty_sha256: "study-a-uncertainty".into(),
            manifest_sha256: None,
            attempt: None,
            events_sha256: None,
            engine_version: env!("CARGO_PKG_VERSION").into(),
        };
        let document = prior_from_fit(&source, &request, &plan).unwrap();
        let fit_b = fit_of(&records_b, Some(document));
        let label = match omega {
            None => format!("{transport:?} (A, B)").to_lowercase(),
            Some((center, df)) => {
                format!("{transport:?} (A, B) + inverse-Wishart on Omega, {center:?}, df {df}")
                    .to_lowercase()
            }
        };
        rows.push((label, fit_b));
    }
    let pooled_records: Vec<Value> = records_a.iter().chain(&records_b).cloned().collect();
    let pooled = fit_of(&pooled_records, None);
    let pooled_report = estimate_parameter_uncertainty(
        &lmm_package(),
        &pooled,
        &population(&pooled_records),
        &policy,
        &ParameterUncertaintyRequest::default(),
    )
    .unwrap();
    let se = |name: &str| {
        let summary = &pooled_report.coordinate_matrix_summary;
        let i = summary.parameters.iter().position(|p| p == name).unwrap();
        summary.covariance.as_ref().unwrap()[i][i].sqrt()
    };
    let fit_b_alone = fit_of(&records_b, None);
    let rows: Vec<Value> = rows
        .iter()
        .map(|(label, fit)| {
            let omega = &fit.model.random_effects[0].covariance;
            json!({
                "prior": label,
                "omega": omega,
                "estimate": [value(&fit.model, "A"), value(&fit.model, "B")],
                "difference_in_pooled_se": [
                    (value(&fit.model, "A") - value(&pooled.model, "A")) / se("A"),
                    (value(&fit.model, "B") - value(&pooled.model, "B")) / se("B"),
                ],
            })
        })
        .collect();
    json!({
        "subjects": [40, 40],
        "pooled": [value(&pooled.model, "A"), value(&pooled.model, "B")],
        "pooled_omega": pooled.model.random_effects[0].covariance,
        "study_b_alone_omega": fit_b_alone.model.random_effects[0].covariance,
        "study_b_alone": [value(&fit_b_alone.model, "A"), value(&fit_b_alone.model, "B")],
        "study_b_alone_difference_in_pooled_se": [
            (value(&fit_b_alone.model, "A") - value(&pooled.model, "A")) / se("A"),
            (value(&fit_b_alone.model, "B") - value(&pooled.model, "B")) / se("B"),
        ],
        "sequential": rows,
    })
}

/// 6. Each rule's refusal.
fn refusals() -> Value {
    let plan = compile(&read(ORAL));
    let normal = json!({"kind": "normal", "mean": 1.0, "dispersion": {"sd": 1.0}});
    let cases: Vec<(&str, Value, &str)> = vec![
        (
            "an unknown parameter",
            json!([{"kind": "scalar", "parameter": "NOPE", "measure": "chart", "chart": "identity_euclidean", "family": normal}]),
            "not a parameter of the compiled model",
        ),
        (
            "a chart that is not the fit's",
            json!([{"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "identity_euclidean", "family": normal}]),
            "must name that chart",
        ),
        (
            "a natural normal on a bounded domain, undeclared truncation",
            json!([{"kind": "scalar", "parameter": "CL", "measure": "natural", "family": normal}]),
            "must declare `support: truncate_to_parameter_domain`",
        ),
        (
            "two factors on one coordinate",
            json!([{"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "log_positive", "family": normal},
            {"kind": "multivariate_normal", "parameters": ["V", "CL"], "measure": "chart", "charts": ["log_positive", "log_positive"], "mean": [0.0, 0.0], "covariance": [[1.0, 0.0], [0.0, 1.0]]}]),
            "both cover",
        ),
        (
            "a singular covariance",
            json!([{"kind": "multivariate_normal", "parameters": ["V", "CL"], "measure": "chart", "charts": ["log_positive", "log_positive"], "mean": [0.0, 0.0], "covariance": [[1.0, 1.0], [1.0, 1.0]]}]),
            "not numerically positive definite",
        ),
        (
            "covariance and precision both",
            json!([{"kind": "multivariate_normal", "parameters": ["V", "CL"], "measure": "chart", "charts": ["log_positive", "log_positive"], "mean": [0.0, 0.0], "covariance": [[1.0, 0.0], [0.0, 1.0]], "precision": [[1.0, 0.0], [0.0, 1.0]]}]),
            "exactly one of `covariance` and `precision`",
        ),
        (
            "an incomplete covariance table",
            json!([{"kind": "multivariate_normal", "parameters": ["V", "CL"], "measure": "chart", "charts": ["log_positive", "log_positive"], "mean": [0.0, 0.0], "covariance": [[1.0], [0.0, 1.0]]}]),
            "complete 2 x 2 matrix",
        ),
        (
            "a zero precision multiplier",
            json!([{"kind": "multivariate_normal", "parameters": ["V", "CL"], "measure": "chart", "charts": ["log_positive", "log_positive"], "mean": [0.0, 0.0], "covariance": [[1.0, 0.0], [0.0, 1.0]], "precision_multiplier": 0.0}]),
            "precision_multiplier must be finite and positive",
        ),
        (
            "a support that does not contain the domain",
            json!([{"kind": "scalar", "parameter": "SIGMA_ADD", "measure": "natural", "family": {"kind": "beta", "alpha": 2.0, "beta": 2.0}}]),
            "are not within it",
        ),
        (
            "lognormal natural moments",
            json!([{"kind": "scalar", "parameter": "CL", "measure": "natural", "family": {"kind": "lognormal", "mu": 1.0, "sigma": 0.5, "median": 3.0}}]),
            "never natural-scale moments",
        ),
        (
            "a Student-t SD at nu <= 2",
            json!([{"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "log_positive", "family": {"kind": "student_t", "nu": 2.0, "location": 0.0, "dispersion": {"sd": 1.0}}}]),
            "has no standard deviation",
        ),
        (
            "an interval not centred on the mean",
            json!([{"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "log_positive", "family": {"kind": "normal", "mean": 1.0, "dispersion": {"interval": {"lower": 0.0, "upper": 3.0, "probability": 0.9}}}}]),
            "must be central",
        ),
        (
            "an inverse-Wishart on a sub-block of a dense unit",
            json!([{"kind": "inverse_wishart", "effects": ["ETA_CL", "ETA_V"], "input": {"convention": "nwpri", "omega_p": [[0.1, 0.0], [0.0, 0.1]], "df": 5.0}}]),
            "not one covariance unit",
        ),
        (
            "NONMEM's flat sentinel df = -(q + 1)",
            json!([{"kind": "inverse_wishart", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "input": {"convention": "nwpri", "omega_p": [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]], "df": -4.0}}]),
            "flat sentinel",
        ),
        (
            "a block id the model does not have",
            json!([{"kind": "inverse_wishart", "block": "OTHER", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "input": {"convention": "nwpri", "omega_p": [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]], "df": 5.0}}]),
            "not a random-effect block",
        ),
    ];
    let rows: Vec<Value> = cases
        .into_iter()
        .map(|(case, factors, expected)| {
            let message = match serde_json::from_value::<PopulationPriorDocument>(json!({
                "schema_version": "mantra.population-prior/v1alpha1", "factors": factors})) {
                Err(error) => error.to_string(),
                Ok(document) => match check_population_prior(&document, &plan) {
                    Ok(_) => String::new(),
                    Err(error) => error.to_string(),
                },
            };
            json!({"case": case, "expected": expected, "refused": message.contains(expected), "message": message})
        })
        .collect();
    Value::Array(rows)
}

fn main() {
    let report = json!({
        "schema": "mantra.population-prior-evidence/v1alpha1",
        "issue": 202,
        "densities": densities(),
        "nwpri": nwpri(),
        "gaussian_update": gaussian_update(),
        "posterior_local": posterior_local(),
        "sequential": sequential(),
        "refusals": refusals(),
    });
    let dir = root().join("validation/population_prior/reports");
    std::fs::create_dir_all(&dir).unwrap();
    let mut bytes = serde_json::to_vec_pretty(&report).unwrap();
    bytes.push(b'\n');
    std::fs::write(dir.join("evidence.json"), bytes).unwrap();
    println!("wrote validation/population_prior/reports/evidence.json");
}
