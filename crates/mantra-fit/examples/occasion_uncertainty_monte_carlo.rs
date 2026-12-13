//! Issue #52 Stage 4: an independent Monte Carlo cross-check of
//! `estimate_occasion_parameter_uncertainty`'s dense `[fixed; omega; pi; residual]` covariance —
//! named as planned-but-not-attempted by Gate B (`validation/iov_fitting/README.md` §4). Two
//! questions:
//!
//! 1. Does the empirical covariance of repeated refits from independently simulated cohorts
//!    (same design, fresh noise and latent draws) agree with the analytic covariance
//!    `OccasionMetricField` reports?
//! 2. Does including the measured Omega x Pi / Omega x residual / Pi x residual cross-information
//!    terms (this module's whole point, per issue #52 Stage 4's own decision) calibrate better
//!    than a block-diagonal comparator that drops them — the same comparator
//!    `crate::occasion_fit::assemble_occasion_metric` uses for its own (unrelated) reason?
//!
//! On-demand only (`just iov-uncertainty-spike`), not part of `just validation`. The fixture
//! builder is duplicated from `occasion_fit.rs`'s tests and `iov_fitting_inner_treatments.rs`
//! (Cargo examples cannot share symbols; this repo duplicates rather than factoring into a shared
//! module).

#![allow(clippy::needless_range_loop, clippy::type_complexity)]

use std::fs;
use std::path::{Path, PathBuf};

use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_engine::occasion_execution::simulate_subject_occasion_aware;
use mantra_engine::occasions::build_subject_schedule;
use mantra_engine::KeyedRng;
use mantra_fit::geometric_uncertainty_occasion::{
    OccasionExperimentalMetricKind, OccasionMetricField,
};
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion, OccasionFitConfig, OccasionInnerTreatment,
};
use mantra_fit::{
    estimate_occasion_parameter_uncertainty, FitConfig, OccasionParameterUncertaintyRequest,
};
use mantra_information::{occasion_expected_information_blocks_cached, LogdetGradientCandidate};
use mantra_manifolds::MetricTensor;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, ModelPackage, RuntimePolicy,
};
use mantra_types::SubjectId;
use serde_json::json;

// ---------------------------------------------------------------------------------------------
// IOV fixture (duplicated from `occasion_fit.rs`'s tests / `iov_fitting_inner_treatments.rs`)
// ---------------------------------------------------------------------------------------------

fn iov_plan(
    cl: f64,
    v: f64,
    omega_variance: f64,
    pi_variance: f64,
    sigma_add: f64,
) -> ExecutableModelPlan {
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "occasion-uncertainty-monte-carlo",
            "parameters": [
                {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": sigma_add, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega_variance]]},
                {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[pi_variance]],
                 "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                           "before_first_boundary": "own_occasion"}}}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_CL"},
                        {"op": "random_effect", "id": "KAPPA_CL"}
                    ]}}
                ]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                 "clearance": "CL_i", "volume": "V_i"}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
            ]
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn package_for(model: &mantra_model::ScientificModel) -> ModelPackage {
    load_model_package(
        &serde_json::to_vec(&json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": model,
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        }))
        .unwrap(),
    )
    .unwrap()
    .package
}

const TRUTH: (f64, f64, f64, f64, f64) = (4.0, 20.0, 0.09, 0.04, 0.2);
const START: (f64, f64, f64, f64, f64) = (3.0, 24.0, 0.04, 0.01, 0.4);
const SUBJECTS: usize = 8;
const OCCASIONS: usize = 2;

/// The one-compartment-IV design (dose times, sample times) shared by every replicate: 8 subjects,
/// 2 occasions 24h apart, three samples per occasion.
fn design(subject_index: usize) -> (SubjectId, Vec<(f64, Option<f64>)>) {
    let subject = SubjectId(format!("subject-{subject_index:02}"));
    let mut rows = Vec::new();
    for occasion in 0..OCCASIONS {
        let start = 24.0 * occasion as f64;
        rows.push((start, Some(100.0)));
        rows.push((start + 1.0, None));
        rows.push((start + 3.0, None));
        rows.push((start + 8.0, None));
    }
    (subject, rows)
}

/// Deterministic fixed-noise-pattern cohort (the same shape `iov_fitting_inner_treatments.rs`'s
/// `iov_cohort` builds) — used only to supply the design to the analytic information blocks at
/// `truth`, not for any Monte Carlo replicate.
fn reference_cohort(truth: &ExecutableModelPlan) -> SegmentedPopulation {
    let etas = [-0.30, -0.15, -0.05, 0.05, 0.10, 0.20, 0.30, -0.20];
    let kappas = [
        (0.10, -0.20),
        (-0.15, 0.25),
        (0.05, 0.05),
        (-0.25, 0.10),
        (0.20, -0.05),
        (-0.10, -0.15),
        (0.30, 0.15),
        (0.00, -0.30),
    ];
    let noise = [-0.6, 0.3, 0.5, -0.3, 0.2, 0.1, -0.4];
    let sigma = TRUTH.4;
    simulate_cohort(
        truth,
        |i| {
            let mut latent = vec![etas[i % etas.len()]];
            latent.push(kappas[i % kappas.len()].0);
            latent.push(kappas[i % kappas.len()].1);
            latent
        },
        |index| sigma * noise[index % noise.len()],
    )
}

/// A Monte Carlo replicate: the identical design, fresh `N(0, omega)`/`N(0, pi)` latent draws and
/// fresh `N(0, sigma^2)` observation noise from `rng` — issue #52 Stage 4's independent
/// recovery-vs-reported-covariance cross-check.
fn random_cohort(truth: &ExecutableModelPlan, rng: &mut KeyedRng) -> SegmentedPopulation {
    let omega_sd = TRUTH.2.sqrt();
    let pi_sd = TRUTH.3.sqrt();
    let sigma = TRUTH.4;
    let mut etas = Vec::with_capacity(SUBJECTS);
    let mut kappas = Vec::with_capacity(SUBJECTS);
    for _ in 0..SUBJECTS {
        etas.push(omega_sd * rng.sample_standard_normal());
        kappas.push((
            pi_sd * rng.sample_standard_normal(),
            pi_sd * rng.sample_standard_normal(),
        ));
    }
    simulate_cohort(
        truth,
        |i| vec![etas[i], kappas[i].0, kappas[i].1],
        |_| sigma * rng.sample_standard_normal(),
    )
}

fn simulate_cohort(
    truth: &ExecutableModelPlan,
    latent_for: impl Fn(usize) -> Vec<f64>,
    mut noise_for: impl FnMut(usize) -> f64,
) -> SegmentedPopulation {
    let rule = &truth
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("this example")
        .unwrap();
    let mut records = Vec::new();
    let mut noise_index = 0;
    for i in 0..SUBJECTS {
        let (subject, design_rows) = design(i);
        let template: Vec<EventRecord> = design_rows
            .iter()
            .enumerate()
            .map(|(row, &(time, amount))| EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time,
                order: None,
                source_row: records.len() + row,
                event: match amount {
                    Some(amount) => EventKind::Dose {
                        administration: mantra_data::DoseAdministration::Iv,
                        amount: Some(amount),
                        rate: None,
                        duration: None,
                        lag: None,
                        bioavailability: None,
                        tags: Default::default(),
                    },
                    None => EventKind::Observation { value: 0.0 },
                },
            })
            .collect();
        let subject_events = SubjectEvents {
            subject: subject.clone(),
            events: template.clone(),
        };
        let schedule = build_subject_schedule(rule, &subject_events).unwrap();
        assert_eq!(schedule.group_count(), OCCASIONS);
        let latent = latent_for(i);
        let predictions = simulate_subject_occasion_aware(
            truth,
            &subject_events,
            &schedule,
            &latent,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let mut predicted = predictions.iter();
        for record in template {
            let event = match record.event {
                EventKind::Observation { .. } => {
                    let prediction = predicted.next().unwrap().prediction;
                    let value = prediction + noise_for(noise_index);
                    noise_index += 1;
                    EventKind::Observation { value }
                }
                other => other,
            };
            records.push(EventRecord {
                endpoint: None,
                event,
                ..record
            });
        }
    }
    compile_events(&records).unwrap()
}

// ---------------------------------------------------------------------------------------------
// Analytic covariance: dense (this round's metric) and a block-diagonal comparator (the fitter's
// own metric shape), both built directly from the public
// `occasion_expected_information_blocks_cached` blocks rather than through the crate-private
// `assemble_occasion_metric[_dense]` assemblers.
// ---------------------------------------------------------------------------------------------

fn assemble(
    blocks: &mantra_information::OccasionExpectedInformationBlocks,
    dense: bool,
) -> Vec<Vec<f64>> {
    // The fixed-effect block the production uncertainty field reads (issue #330): the linearized
    // marginal law's information at each unit's joint conditional mode, never `fixed`, the
    // `latent = 0` block the fit's metric reads.
    let p = blocks.fixed_linearized_marginal.len();
    let o = blocks.omega.len();
    let k = blocks.pi.len();
    let r = blocks.residual.len();
    let d = p + o + k + r;
    let mut values = vec![vec![0.0; d]; d];
    for i in 0..p {
        for j in 0..p {
            values[i][j] = blocks.fixed_linearized_marginal[i][j];
        }
    }
    for i in 0..o {
        for j in 0..o {
            values[p + i][p + j] = blocks.omega[i][j];
        }
    }
    for i in 0..k {
        for j in 0..k {
            values[p + o + i][p + o + j] = blocks.pi[i][j];
        }
    }
    for i in 0..r {
        for j in 0..r {
            values[p + o + k + i][p + o + k + j] = blocks.residual[i][j];
        }
    }
    if dense {
        for i in 0..o {
            for j in 0..k {
                let value = blocks.omega_pi_cross[i][j];
                values[p + i][p + o + j] = value;
                values[p + o + j][p + i] = value;
            }
        }
        for i in 0..o {
            for j in 0..r {
                let value = blocks.omega_residual_cross[i][j];
                values[p + i][p + o + k + j] = value;
                values[p + o + k + j][p + i] = value;
            }
        }
        for i in 0..k {
            for j in 0..r {
                let value = blocks.pi_residual_cross[i][j];
                values[p + o + i][p + o + k + j] = value;
                values[p + o + k + j][p + o + i] = value;
            }
        }
    }
    for i in 0..d {
        values[i][i] += 1e-6 * values[i][i].abs().max(1.0);
    }
    values
}

fn invert(values: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let metric = MetricTensor::new(values).expect("analytic metric factorization");
    let dimension = metric.dimension();
    let mut inverse = vec![vec![0.0; dimension]; dimension];
    for column in 0..dimension {
        let mut basis = vec![0.0; dimension];
        basis[column] = 1.0;
        let solution = metric
            .inverse_action(&basis)
            .expect("analytic metric solve");
        for row in 0..dimension {
            inverse[row][column] = solution[row];
        }
    }
    inverse
}

/// First-order Jacobian delta-method pushforward of a coordinate-space covariance to the natural
/// scale — duplicated from `uncertainty.rs`'s `pub(crate) delta_covariance` (not reachable from an
/// example) so this spike's SDs are directly comparable to the empirical natural-scale SDs, not
/// silently left on the log/log-Cholesky coordinate scale.
fn delta_covariance(jacobian: &[Vec<f64>], coordinate: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let dimension = jacobian.len();
    let mut result = vec![vec![0.0; dimension]; dimension];
    for i in 0..dimension {
        for j in 0..dimension {
            result[i][j] = (0..dimension)
                .flat_map(|a| {
                    (0..dimension).map(move |b| jacobian[i][a] * coordinate[a][b] * jacobian[j][b])
                })
                .sum();
        }
    }
    result
}

fn empirical_covariance(rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let d = rows[0].len();
    let means: Vec<f64> = (0..d)
        .map(|column| rows.iter().map(|row| row[column]).sum::<f64>() / rows.len() as f64)
        .collect();
    let mut covariance = vec![vec![0.0; d]; d];
    for row in rows {
        for i in 0..d {
            for j in 0..d {
                covariance[i][j] += (row[i] - means[i]) * (row[j] - means[j]);
            }
        }
    }
    for row in &mut covariance {
        for value in row {
            *value /= (rows.len() - 1) as f64;
        }
    }
    covariance
}

// ---------------------------------------------------------------------------------------------

fn parse_args() -> (PathBuf, usize, u64) {
    let mut output = None;
    let mut replicates = 300usize;
    let mut seed = 20260917u64;
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--output" => {
                output = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--replicates" => {
                replicates = args[i + 1].parse().expect("--replicates takes an integer");
                i += 2;
            }
            "--seed" => {
                seed = args[i + 1].parse().expect("--seed takes an integer");
                i += 2;
            }
            _ => i += 1,
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = output.unwrap_or_else(|| {
        root.join("validation/iov_uncertainty/reports/occasion_uncertainty_monte_carlo.json")
    });
    (output, replicates, seed)
}

fn main() {
    let (output, replicates, seed) = parse_args();

    let truth = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
    let start = iov_plan(START.0, START.1, START.2, START.3, START.4);
    let policy = RuntimePolicy {
        eta_tolerance: 1e-7,
        eta_max_iterations: 200,
        ..RuntimePolicy::default()
    };
    let fit_config = OccasionFitConfig {
        fit: FitConfig {
            max_iterations: 60,
            gradient_tolerance: 1e-4,
            ..FitConfig::default()
        },
        inner: OccasionInnerTreatment::WarmStartWithPredictor,
        logdet_gradient: LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
            step: 1e-4,
        },
        metric_density: Default::default(),
    };

    // ---- analytic covariance at truth, on the shared design ----
    let design_cohort = reference_cohort(&truth);
    let blocks =
        occasion_expected_information_blocks_cached(&truth, &design_cohort, &policy, 1e-4, None)
            .expect("analytic information blocks at truth");
    let dense_coordinate_covariance = invert(assemble(&blocks, true));
    let block_diagonal_coordinate_covariance = invert(assemble(&blocks, false));
    let truth_field = OccasionMetricField::new(
        &truth,
        &design_cohort,
        &policy,
        OccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
        1e-4,
        1e-6,
    )
    .unwrap();
    let descriptors = truth_field.natural_parameter_descriptors().unwrap();
    let parameter_names: Vec<String> = descriptors.iter().map(|d| d.parameter.clone()).collect();
    // Both analytic covariances above are in the `[fixed_log; omega_log_cholesky;
    // pi_log_cholesky; residual_log]` coordinate chart; the Monte Carlo replicates' fitted values
    // (and the empirical covariance built from them) are on the natural scale, so push the
    // analytic covariances forward through the same first-order Jacobian delta method the
    // production report uses, evaluated at truth's own coordinates.
    let truth_point = truth_field
        .parameter_point_at(&truth_field.coordinates().unwrap())
        .unwrap();
    let dense_covariance =
        delta_covariance(&truth_point.natural_jacobian, &dense_coordinate_covariance);
    let block_diagonal_covariance = delta_covariance(
        &truth_point.natural_jacobian,
        &block_diagonal_coordinate_covariance,
    );

    // ---- also run the full estimate_occasion_parameter_uncertainty report once, at a fit from
    // `start` on the reference cohort, so this spike also exercises (and can seed a fixture from)
    // the production entry point, not just the lower-level blocks. ----
    let reference_fit = fit_trust_region_occasion(&start, &design_cohort, &policy, &fit_config)
        .expect("reference fit for the production uncertainty report");
    let reference_package = package_for(&reference_fit.model);
    let reference_request = OccasionParameterUncertaintyRequest {
        draws: Some(mantra_fit::UncertaintyDrawRequest {
            count: 500,
            ..mantra_fit::UncertaintyDrawRequest::default()
        }),
        d_ofv: Some(mantra_fit::DofvQualificationPolicy::default()),
        ..OccasionParameterUncertaintyRequest::default()
    };
    let reference_report = estimate_occasion_parameter_uncertainty(
        &reference_package,
        &reference_fit,
        &design_cohort,
        &policy,
        &reference_request,
    )
    .expect("production uncertainty report at the reference fit");
    println!(
        "reference fit: converged={} qualified={}",
        reference_fit.converged, reference_report.qualification.qualified
    );

    // ---- Monte Carlo replicates ----
    let mut successful_natural_values: Vec<Vec<f64>> = Vec::new();
    let mut converged = 0usize;
    let mut non_converged = 0usize;
    let mut errored = 0usize;
    let mut replicate_records = Vec::with_capacity(replicates);
    for replicate in 0..replicates {
        let mut rng = KeyedRng::new(
            seed,
            Some("iov-uncertainty-monte-carlo"),
            replicate,
            "__population__",
            "latent_and_noise",
        );
        let cohort = random_cohort(&truth, &mut rng);
        match fit_trust_region_occasion(&start, &cohort, &policy, &fit_config) {
            Ok(result) if result.converged && result.non_converged_subjects == 0 => {
                let fitted_package = package_for(&result.model);
                let fitted_plan = fitted_package.compile().expect("recompile fitted plan");
                let field = OccasionMetricField::new(
                    &fitted_plan,
                    &cohort,
                    &policy,
                    OccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
                    1e-4,
                    1e-6,
                )
                .unwrap();
                let natural_values = field
                    .parameter_point_at(&field.coordinates().unwrap())
                    .unwrap()
                    .natural_values;
                replicate_records.push(json!({
                    "replicate": replicate,
                    "status": "converged",
                    "natural_values": natural_values,
                }));
                successful_natural_values.push(natural_values);
                converged += 1;
            }
            Ok(result) => {
                replicate_records.push(json!({
                    "replicate": replicate,
                    "status": "non_converged",
                    "non_converged_subjects": result.non_converged_subjects,
                }));
                non_converged += 1;
            }
            Err(error) => {
                replicate_records.push(json!({
                    "replicate": replicate,
                    "status": "error",
                    "error": error.to_string(),
                }));
                errored += 1;
            }
        }
    }
    println!(
        "replicates: {replicates} total, {converged} converged, {non_converged} non-converged, {errored} errored"
    );

    let empirical = if successful_natural_values.len() >= 2 {
        Some(empirical_covariance(&successful_natural_values))
    } else {
        None
    };

    let per_parameter = (0..parameter_names.len())
        .map(|i| {
            let dense_sd = dense_covariance[i][i].max(0.0).sqrt();
            let block_diagonal_sd = block_diagonal_covariance[i][i].max(0.0).sqrt();
            let empirical_sd = empirical.as_ref().map(|cov| cov[i][i].max(0.0).sqrt());
            json!({
                "parameter": parameter_names[i],
                "dense_analytic_sd": dense_sd,
                "block_diagonal_analytic_sd": block_diagonal_sd,
                "empirical_sd": empirical_sd,
                "empirical_over_dense_ratio": empirical_sd.map(|sd| sd / dense_sd),
                "empirical_over_block_diagonal_ratio": empirical_sd.map(|sd| sd / block_diagonal_sd),
            })
        })
        .collect::<Vec<_>>();

    let payload = json!({
        "study": "occasion_uncertainty_monte_carlo",
        "issue": 52,
        "stage": 4,
        "design": {"subjects": SUBJECTS, "occasions_per_subject": OCCASIONS},
        "truth": {"CL": TRUTH.0, "V": TRUTH.1, "omega_variance": TRUTH.2, "pi_variance": TRUTH.3, "SIGMA_ADD": TRUTH.4},
        "start": {"CL": START.0, "V": START.1, "omega_variance": START.2, "pi_variance": START.3, "SIGMA_ADD": START.4},
        "seed": seed,
        "replicate_counts": {
            "requested": replicates,
            "converged": converged,
            "non_converged": non_converged,
            "errored": errored,
        },
        "parameter_names": parameter_names,
        "dense_analytic_covariance": dense_covariance,
        "block_diagonal_analytic_covariance": block_diagonal_covariance,
        "empirical_covariance": empirical,
        "per_parameter": per_parameter,
        "replicates": replicate_records,
        "reference_fit": {
            "converged": reference_fit.converged,
            "qualified": reference_report.qualification.qualified,
        },
    });
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(&output, serde_json::to_vec_pretty(&payload).unwrap()).unwrap();
    println!("wrote {}", output.display());

    // Also drop the production request/report as checked-in schema-validation fixtures.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let request_path =
        root.join("validation/iov_uncertainty/fixtures/occasion.uncertainty-request.json");
    fs::create_dir_all(request_path.parent().unwrap()).unwrap();
    fs::write(
        &request_path,
        serde_json::to_vec_pretty(&reference_request).unwrap(),
    )
    .unwrap();
    let report_path =
        root.join("validation/iov_uncertainty/reports/occasion_uncertainty_round_trip.json");
    fs::create_dir_all(report_path.parent().unwrap()).unwrap();
    fs::write(
        &report_path,
        serde_json::to_vec_pretty(&reference_report).unwrap(),
    )
    .unwrap();
    println!("wrote {}", request_path.display());
    println!("wrote {}", report_path.display());
}
