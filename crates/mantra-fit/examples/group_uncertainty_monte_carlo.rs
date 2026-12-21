//! Issue #81 axis 1 phase 4b-ii-D-iv: an independent Monte Carlo cross-check of
//! `estimate_group_parameter_uncertainty`'s dense `[fixed; omega; sigma_group; residual]`
//! covariance, mirroring `occasion_uncertainty_monte_carlo.rs`'s own evidence bar exactly one
//! mechanism over.
//!
//! Does the empirical covariance of repeated refits from independently simulated group-hub
//! cohorts (same design, fresh per-group/per-subject latent draws and fresh observation noise)
//! agree with the analytic covariance `GroupMetricField` reports at the generating truth?
//!
//! On-demand only (`just group-uncertainty-full`), not part of `just validation`. The fixture
//! builder is duplicated from `crates/mantra-fit/tests/group_fit.rs`/`group_uncertainty.rs`'s own
//! unit test (Cargo examples cannot share symbols; this repo duplicates rather than factoring
//! into a shared module — the same convention `occasion_uncertainty_monte_carlo.rs` follows).

#![allow(clippy::needless_range_loop, clippy::type_complexity)]
use mantra_types::math;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use mantra_data::{
    CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
    EventRecord, MissingnessDeclaration, SegmentedPopulation, SeriesValue, SubjectEvents,
};
use mantra_engine::KeyedRng;
use mantra_fit::geometric_uncertainty_group::{GroupExperimentalMetricKind, GroupMetricField};
use mantra_fit::group_fit::{fit_trust_region_group, GroupFitConfig};
use mantra_fit::{
    estimate_group_parameter_uncertainty, FitConfig, GroupParameterUncertaintyRequest,
};
use mantra_information::group_expected_information_blocks_cached;
use mantra_manifolds::MetricTensor;
use mantra_model::{
    load_model_package, AdministrationRoute, Endpoint, ExecutableModelPlan, Expression,
    IndividualParameter, ModelPackage, ObservationLikelihood, ParameterDomain, ParameterRole,
    PopulationParameter, PredictionSource, RandomEffectBlock, RandomEffectLevel, RuntimePolicy,
    ScientificModel, SemanticId, StructuralComponent, Unit,
};
use mantra_types::SubjectId;
use serde_json::json;

// ---------------------------------------------------------------------------------------------
// Group-hub fixture (duplicated from `crates/mantra-fit/tests/group_fit.rs`/
// `crates/mantra-fit/src/group_uncertainty.rs`'s own unit test)
// ---------------------------------------------------------------------------------------------

const TRUTH: (f64, f64, f64, f64, f64) = (5.0, 20.0, 0.04, 0.09, 0.3);
const START: (f64, f64, f64, f64, f64) = (3.0, 20.0, 0.16, 0.25, 0.6);
const N_GROUPS: usize = 16;
const SUBJECTS_PER_GROUP: usize = 4;
const SAMPLE_TIMES: [f64; 3] = [0.5, 1.0, 4.0];

fn one_compartment_bolus(cl: f64, v: f64, dose: f64, t: f64) -> f64 {
    (dose / v) * math::exp(-(cl / v) * t)
}

fn group_model(
    cl: f64,
    v: f64,
    sigma_add: f64,
    omega_var: f64,
    sigma_group_var: f64,
) -> ExecutableModelPlan {
    let model = ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        id: SemanticId("group-uncertainty-monte-carlo".into()),
        parameters: vec![
            PopulationParameter {
                id: SemanticId("CL".into()),
                value: cl,
                unit: Unit::new("L/h").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("V".into()),
                value: v,
                unit: Unit::new("L").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("SIGMA".into()),
                value: sigma_add,
                unit: Unit::new("mg/L").unwrap(),
                domain: ParameterDomain::Nonnegative,
                role: ParameterRole::Residual,
            },
        ],
        random_effects: vec![
            RandomEffectBlock {
                id: SemanticId("IIV_CL".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![omega_var]],
                level: RandomEffectLevel::Subject,
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            },
            RandomEffectBlock {
                id: SemanticId("IOG_SITE".into()),
                effects: vec![SemanticId("KAPPA_SITE".into())],
                covariance: vec![vec![sigma_group_var]],
                level: RandomEffectLevel::Group {
                    covariate: SemanticId("SITE".into()),
                    parent: None,
                },
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            },
        ],
        individual_parameters: vec![
            IndividualParameter {
                id: SemanticId("CL_i".into()),
                unit: Unit::new("L/h").unwrap(),
                expression: Expression::Multiply {
                    args: vec![
                        Expression::Fixed {
                            id: SemanticId("CL".into()),
                        },
                        Expression::Exp {
                            arg: Box::new(Expression::Add {
                                args: vec![
                                    Expression::RandomEffect {
                                        id: SemanticId("ETA_CL".into()),
                                    },
                                    Expression::RandomEffect {
                                        id: SemanticId("KAPPA_SITE".into()),
                                    },
                                ],
                            }),
                        },
                    ],
                },
            },
            IndividualParameter {
                id: SemanticId("V_i".into()),
                unit: Unit::new("L").unwrap(),
                expression: Expression::Fixed {
                    id: SemanticId("V".into()),
                },
            },
        ],
        components: vec![StructuralComponent::OneCompartmentLinear {
            id: SemanticId("PK".into()),
            administration: Some(AdministrationRoute::IvBolus),
            routes: None,
            clearance: SemanticId("CL_i".into()),
            volume: SemanticId("V_i".into()),
            absorption_rate: None,
            initial_state: BTreeMap::new(),
        }],
        endpoints: vec![Endpoint {
            unit: None,
            id: SemanticId("DV".into()),
            component: SemanticId("PK".into()),
            prediction: PredictionSource::CentralConcentration,
            likelihood: ObservationLikelihood::AdditiveNormal {
                sigma_add: SemanticId("SIGMA".into()),
            },
        }],
        covariates: Vec::new(),
        iov_lumped: Vec::new(),
        random_effect_transforms: Vec::new(),
        residual_effects: Vec::new(),
        bounded_variability: Vec::new(),
        frem: None,
        processed_values: Vec::new(),
        dose_values: None,
        population_mixture: None,
        gauss_hermite_cohort: None,
        interface: None,
    };
    model.compile().expect("a group-bearing model compiles")
}

fn package_for(model: &ScientificModel) -> ModelPackage {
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

fn subject_events(id: &str, site: &str, observations: &[f64]) -> SubjectEvents {
    let covariate = EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(id.into()),
        time: 0.0,
        order: Some(-1),
        source_row: 0,
        event: EventKind::CovariateValue {
            covariate: "SITE".into(),
            value: Some(SeriesValue::Level(site.into())),
            missing: None,
        },
    };
    let dose = EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(id.into()),
        time: 0.0,
        order: None,
        source_row: 1,
        event: EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(100.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    };
    let mut events = vec![covariate, dose];
    for (index, (&time, &value)) in SAMPLE_TIMES.iter().zip(observations).enumerate() {
        events.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(id.into()),
            time,
            order: None,
            source_row: 2 + index,
            event: EventKind::Observation { value },
        });
    }
    SubjectEvents {
        subject: SubjectId(id.into()),
        events,
    }
}

fn declarations() -> EventDeclarations {
    EventDeclarations {
        covariates: vec![CovariateDeclaration {
            id: "SITE".into(),
            value: DeclaredValueType::Categorical {
                levels: (0..N_GROUPS).map(|g| format!("S{g}")).collect(),
            },
            missingness: MissingnessDeclaration::Forbidden,
        }],
        ..EventDeclarations::default()
    }
}

/// Deterministic fixed-scatter reference cohort (the same shape
/// `occasion_uncertainty_monte_carlo.rs`'s own `reference_cohort` builds) — used only to supply
/// the design to the analytic information blocks at `truth`, not for any Monte Carlo replicate.
fn reference_cohort(truth: &ExecutableModelPlan) -> SegmentedPopulation {
    let etas: [f64; 4] = [-0.20, -0.10, 0.05, 0.15];
    let kappas: [f64; 16] = [
        0.10, -0.15, 0.20, -0.10, 0.05, -0.05, 0.15, -0.20, 0.00, 0.25, -0.25, 0.10, 0.05, -0.10,
        0.20, -0.05,
    ];
    let noise: [f64; 6] = [-0.4, 0.3, 0.2, -0.2, 0.1, -0.1];
    let sigma = TRUTH.4;
    let mut subjects = Vec::with_capacity(N_GROUPS * SUBJECTS_PER_GROUP);
    let mut noise_index = 0;
    for group in 0..N_GROUPS {
        let site = format!("S{group}");
        let kappa_g = kappas[group % kappas.len()];
        for member in 0..SUBJECTS_PER_GROUP {
            let eta_i = etas[member % etas.len()];
            let cl_i = truth.model.parameters[0].value * math::exp(eta_i + kappa_g);
            let observations: Vec<f64> = SAMPLE_TIMES
                .iter()
                .map(|&t| {
                    let pred = one_compartment_bolus(cl_i, TRUTH.1, 100.0, t);
                    let value = (pred + sigma * noise[noise_index % noise.len()]).max(0.01);
                    noise_index += 1;
                    value
                })
                .collect();
            subjects.push(subject_events(
                &format!("g{group}s{member}"),
                &site,
                &observations,
            ));
        }
    }
    let total_records = subjects.iter().map(|s| s.events.len()).sum();
    SegmentedPopulation {
        subjects,
        total_records,
        declarations: declarations(),
    }
}

/// A Monte Carlo replicate: the identical design, fresh `N(0, omega)`/`N(0, sigma_group)` latent
/// draws and fresh `N(0, sigma_add^2)` observation noise from `rng`.
fn random_cohort(rng: &mut KeyedRng) -> SegmentedPopulation {
    let omega_sd = TRUTH.2.sqrt();
    let sigma_group_sd = TRUTH.3.sqrt();
    let sigma = TRUTH.4;
    let mut subjects = Vec::with_capacity(N_GROUPS * SUBJECTS_PER_GROUP);
    for group in 0..N_GROUPS {
        let site = format!("S{group}");
        let kappa_g = sigma_group_sd * rng.sample_standard_normal();
        for member in 0..SUBJECTS_PER_GROUP {
            let eta_i = omega_sd * rng.sample_standard_normal();
            let cl_i = TRUTH.0 * math::exp(eta_i + kappa_g);
            let observations: Vec<f64> = SAMPLE_TIMES
                .iter()
                .map(|&t| {
                    let pred = one_compartment_bolus(cl_i, TRUTH.1, 100.0, t);
                    (pred + sigma * rng.sample_standard_normal()).max(0.01)
                })
                .collect();
            subjects.push(subject_events(
                &format!("g{group}s{member}"),
                &site,
                &observations,
            ));
        }
    }
    let total_records = subjects.iter().map(|s| s.events.len()).sum();
    SegmentedPopulation {
        subjects,
        total_records,
        declarations: declarations(),
    }
}

// ---------------------------------------------------------------------------------------------
// Analytic covariance, built directly from the public `group_expected_information_blocks_cached`
// blocks rather than through the crate-private `assemble_group_metric_dense` assembler.
// ---------------------------------------------------------------------------------------------

fn assemble(blocks: &mantra_information::GroupExpectedInformationBlocks) -> Vec<Vec<f64>> {
    // The fixed-effect block the production uncertainty field reads (issue #330): the linearized
    // marginal law's information at each unit's joint conditional mode, never `fixed`, the
    // `latent = 0` block the fit's metric reads.
    let p = blocks.fixed_linearized_marginal.len();
    let o = blocks.omega.len();
    let t = blocks.sigma_group.len();
    let r = blocks.residual.len();
    let d = p + o + t + r;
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
    for i in 0..t {
        for j in 0..t {
            values[p + o + i][p + o + j] = blocks.sigma_group[i][j];
        }
    }
    for i in 0..r {
        for j in 0..r {
            values[p + o + t + i][p + o + t + j] = blocks.residual[i][j];
        }
    }
    for i in 0..o {
        for j in 0..t {
            let value = blocks.omega_sigma_group_cross[i][j];
            values[p + i][p + o + j] = value;
            values[p + o + j][p + i] = value;
        }
    }
    for i in 0..o {
        for j in 0..r {
            let value = blocks.omega_residual_cross[i][j];
            values[p + i][p + o + t + j] = value;
            values[p + o + t + j][p + i] = value;
        }
    }
    for i in 0..t {
        for j in 0..r {
            let value = blocks.sigma_group_residual_cross[i][j];
            values[p + o + i][p + o + t + j] = value;
            values[p + o + t + j][p + o + i] = value;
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
/// example), the same duplication `occasion_uncertainty_monte_carlo.rs` already carries.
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
    let mut replicates = 200usize;
    let mut seed = 20260926u64;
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
        root.join("validation/group_uncertainty/reports/group_uncertainty_monte_carlo.json")
    });
    (output, replicates, seed)
}

fn main() {
    let (output, replicates, seed) = parse_args();

    let truth = group_model(TRUTH.0, TRUTH.1, TRUTH.4, TRUTH.2, TRUTH.3);
    let start = group_model(START.0, START.1, START.4, START.2, START.3);
    let policy = RuntimePolicy {
        eta_tolerance: 1e-10,
        eta_max_iterations: 200,
        ..RuntimePolicy::default()
    };
    let fit_config = GroupFitConfig {
        fit: FitConfig {
            max_iterations: 100,
            gradient_tolerance: 1e-4,
            ..FitConfig::default()
        },
        logdet_step: 1e-4,
    };

    // ---- analytic covariance at truth, on the shared design ----
    let design_cohort = reference_cohort(&truth);
    let blocks = group_expected_information_blocks_cached(&truth, &design_cohort, &policy, 1e-4)
        .expect("analytic information blocks at truth");
    let coordinate_covariance = invert(assemble(&blocks));
    let truth_field = GroupMetricField::new(
        &truth,
        &design_cohort,
        &policy,
        GroupExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
        1e-4,
        1e-4,
        1e-6,
    )
    .unwrap();
    let parameter_names = truth_field.parameter_names();
    let truth_point = truth_field
        .parameter_point_at(&truth_field.coordinates().unwrap())
        .unwrap();
    let analytic_covariance =
        delta_covariance(&truth_point.natural_jacobian, &coordinate_covariance);

    // ---- also run the full estimate_group_parameter_uncertainty report once, at a fit from
    // `start` on the reference cohort, so this study also exercises (and can seed a fixture from)
    // the production entry point, not just the lower-level blocks. ----
    let reference_fit = fit_trust_region_group(&start, &design_cohort, &policy, &fit_config)
        .expect("reference fit for the production uncertainty report");
    let reference_package = package_for(&reference_fit.model);
    let reference_request = GroupParameterUncertaintyRequest {
        draws: Some(mantra_fit::UncertaintyDrawRequest {
            count: 50,
            ..mantra_fit::UncertaintyDrawRequest::default()
        }),
        d_ofv: Some(mantra_fit::DofvQualificationPolicy::default()),
        ..GroupParameterUncertaintyRequest::default()
    };
    let reference_report = estimate_group_parameter_uncertainty(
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
            Some("group-uncertainty-monte-carlo"),
            replicate,
            "__population__",
            "latent_and_noise",
        );
        let cohort = random_cohort(&mut rng);
        match fit_trust_region_group(&start, &cohort, &policy, &fit_config) {
            Ok(result) if result.converged && result.group_closures.iter().all(|c| c.converged) => {
                let fitted_package = package_for(&result.model);
                let fitted_plan = fitted_package.compile().expect("recompile fitted plan");
                let field = GroupMetricField::new(
                    &fitted_plan,
                    &cohort,
                    &policy,
                    GroupExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
                    1e-4,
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
                    "non_converged_groups": result
                        .group_closures
                        .iter()
                        .filter(|c| !c.converged)
                        .count(),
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
            let analytic_sd = analytic_covariance[i][i].max(0.0).sqrt();
            let empirical_sd = empirical.as_ref().map(|cov| cov[i][i].max(0.0).sqrt());
            json!({
                "parameter": parameter_names[i],
                "analytic_sd": analytic_sd,
                "empirical_sd": empirical_sd,
                "empirical_over_analytic_ratio": empirical_sd.map(|sd| sd / analytic_sd),
            })
        })
        .collect::<Vec<_>>();

    let payload = json!({
        "study": "group_uncertainty_monte_carlo",
        "issue": 81,
        "axis": 1,
        "phase": "4b-ii-D-iv",
        "design": {"groups": N_GROUPS, "subjects_per_group": SUBJECTS_PER_GROUP},
        "truth": {"CL": TRUTH.0, "V": TRUTH.1, "omega_variance": TRUTH.2, "sigma_group_variance": TRUTH.3, "SIGMA_ADD": TRUTH.4},
        "start": {"CL": START.0, "V": START.1, "omega_variance": START.2, "sigma_group_variance": START.3, "SIGMA_ADD": START.4},
        "seed": seed,
        "replicate_counts": {
            "requested": replicates,
            "converged": converged,
            "non_converged": non_converged,
            "errored": errored,
        },
        "parameter_names": parameter_names,
        "analytic_covariance": analytic_covariance,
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
        root.join("validation/group_uncertainty/fixtures/group.uncertainty-request.json");
    fs::create_dir_all(request_path.parent().unwrap()).unwrap();
    fs::write(
        &request_path,
        serde_json::to_vec_pretty(&reference_request).unwrap(),
    )
    .unwrap();
    let report_path =
        root.join("validation/group_uncertainty/reports/group_uncertainty_round_trip.json");
    fs::create_dir_all(report_path.parent().unwrap()).unwrap();
    fs::write(
        &report_path,
        serde_json::to_vec_pretty(&reference_report).unwrap(),
    )
    .unwrap();
    println!("wrote {}", request_path.display());
    println!("wrote {}", report_path.display());
}
