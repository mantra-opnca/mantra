//! Issue #212, value path: the FREM joint objective against independent oracles.
//!
//! - **Exact identity** (linear-Gaussian): a `generic_ode` ramp linear in the response effects
//!   with additive-normal residuals makes `p(y_i, c_iO)` exactly Gaussian in the stacked vector
//!   `(y_i, z_iO)`, so `LaplaceContinuous` must equal `mantra-reference`'s dense elimination of
//!   that vector (no Schur complement, no Laplace term) for complete, partially observed and
//!   all-missing subjects, and for a covariate recorded in another unit.
//! - **Translation identity** (nonlinear one-compartment): a complete subject's joint term
//!   minus its covariate density is the response-only Laplace term with the prior `N(0, V)` and
//!   each response effect shifted by `B (z - mu)` (the conditional moments computed by the
//!   oracle's sweep), since the two integrands are one affine change of variable apart.
//! - Refusals: an unbound plan, an undeclared covariate. A continuous covariate the events record
//!   as categorical is refused in `frem_categorical_value.rs` (issue #302).

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::covariates::bind_series_backed_covariates;
use mantra_engine::{evaluate_population, evaluate_subject};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_reference::frem::{
    reference_frem_conditional_moments, reference_frem_subject_loglik, ReferenceCovariateTransform,
    ReferenceFremSubject,
};
use mantra_types::math::ln;
use serde_json::{json, Value};

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population(document: &Value) -> SegmentedPopulation {
    let loaded = load_event_document(&serde_json::to_vec(document).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

const DOSE: f64 = 10.0;
const R1: f64 = 0.8;
const R2: f64 = -0.4;
const SIG1: f64 = 0.9;
const SIG2: f64 = 0.6;
const MU: [f64; 2] = [0.05, 3.0];
/// Joint over (ETA1, ETA2, Z_WT, Z_AGE).
const OMEGA: [[f64; 4]; 4] = [
    [0.30, 0.12, 0.06, -1.1],
    [0.12, 0.20, 0.02, 0.4],
    [0.06, 0.02, 0.05, 0.5],
    [-1.1, 0.4, 0.5, 90.0],
];

fn linear_frem_plan() -> ExecutableModelPlan {
    compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "frem-exact-gaussian",
            "parameters": [
                {"id": "R1", "value": R1, "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "R2", "value": R2, "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "SIG1", "value": SIG1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIG2", "value": SIG2, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
                {"id": "MU_WT", "value": MU[0], "unit": {"symbol": "1"}, "domain": "real", "role": "covariate_mean"},
                {"id": "MU_AGE", "value": MU[1], "unit": {"symbol": "a"}, "domain": "real", "role": "covariate_mean"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA1", "ETA2", "Z_WT", "Z_AGE"],
                 "covariance": OMEGA.iter().map(|row| row.to_vec()).collect::<Vec<_>>()}
            ],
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
            "frem": {"covariates": [
                {"effect": "Z_WT", "covariate": "WT", "transform": {"kind": "log", "reference": 70.0},
                 "unit": {"symbol": "kg"}, "mean": "MU_WT"},
                {"effect": "Z_AGE", "covariate": "AGE", "transform": {"kind": "identity", "reference": 40.0},
                 "unit": {"symbol": "a"}, "mean": "MU_AGE"}
            ]}
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    }))
}

struct LinearSubject {
    name: &'static str,
    observations: Vec<(f64, usize, f64)>,
    covariates: [Option<f64>; 2],
}

fn linear_subjects() -> Vec<LinearSubject> {
    vec![
        LinearSubject {
            name: "s1",
            observations: vec![
                (1.0, 0, 18.4),
                (3.0, 0, 11.5),
                (1.0, 1, -0.2),
                (6.0, 1, -1.5),
            ],
            covariates: [Some(82.0), Some(35.0)],
        },
        LinearSubject {
            name: "s2",
            observations: vec![(2.0, 0, 13.1), (5.0, 0, 15.2), (5.0, 1, -3.0)],
            covariates: [Some(61.0), None],
        },
        LinearSubject {
            name: "s3",
            observations: vec![(1.5, 0, 9.9), (4.0, 1, 0.7)],
            covariates: [None, Some(57.0)],
        },
        LinearSubject {
            name: "s4",
            observations: vec![(1.0, 0, 11.0), (2.0, 1, -1.0), (7.0, 1, -0.1)],
            covariates: [None, None],
        },
    ]
}

/// The events document, with WT recorded in `wt_unit` (`wt_scale` of it per kg).
fn linear_events(wt_unit: &str, wt_per_kg: f64) -> Value {
    let mut records = Vec::new();
    for subject in linear_subjects() {
        let mut row = 0;
        for (id, value, scale) in [
            ("WT", subject.covariates[0], wt_per_kg),
            ("AGE", subject.covariates[1], 1.0),
        ] {
            let mut record = json!({"subject": subject.name, "time": 0.0, "order": null,
                "source_row": row, "kind": "covariate_value", "covariate": id});
            match value {
                Some(value) => record["value"] = json!(value * scale),
                None => record["missing"] = json!("not_recorded"),
            }
            records.push(record);
            row += 1;
        }
        records.push(json!({"subject": subject.name, "time": 0.0, "order": null,
            "source_row": row, "kind": "dose", "administration": "iv", "amount": DOSE}));
        row += 1;
        for (time, endpoint, value) in subject.observations {
            let endpoint = ["DV1", "DV2"][endpoint];
            records.push(json!({"subject": subject.name, "time": time, "order": null,
                "source_row": row, "kind": "observation", "value": value,
                "endpoint": endpoint}));
            row += 1;
        }
    }
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "1", "concentration": "1"},
        "covariates": [
            {"id": "WT", "value": {"type": "numeric", "unit": wt_unit, "lower": 0.001},
             "missingness": {"policy": "explicit_states", "states": ["not_recorded"]}},
            {"id": "AGE", "value": {"type": "numeric", "unit": "a", "lower": 0.0},
             "missingness": {"policy": "explicit_states", "states": ["not_recorded"]}}
        ],
        "records": records
    })
}

fn linear_oracle_nll(subject: &LinearSubject, recorded_per_kg: f64) -> f64 {
    let y: Vec<f64> = subject.observations.iter().map(|o| o.2).collect();
    let mean: Vec<f64> = subject
        .observations
        .iter()
        .map(|&(t, e, _)| if e == 0 { DOSE + R1 * t } else { R2 * t })
        .collect();
    let residual: Vec<f64> = subject
        .observations
        .iter()
        .map(|&(_, e, _)| if e == 0 { SIG1 * SIG1 } else { SIG2 * SIG2 })
        .collect();
    let loading: Vec<Vec<f64>> = subject
        .observations
        .iter()
        .map(|&(t, e, _)| if e == 0 { vec![t, 0.0] } else { vec![0.0, t] })
        .collect();
    let covariates = [
        subject.covariates[0].map(|wt| wt * recorded_per_kg),
        subject.covariates[1],
    ];
    -reference_frem_subject_loglik(
        &ReferenceFremSubject {
            y: &y,
            mean: &mean,
            residual_variance: &residual,
            loading: &loading,
            covariates: &covariates,
            unit_scale: &[1.0 / recorded_per_kg, 1.0],
        },
        &OMEGA.iter().map(|row| row.to_vec()).collect::<Vec<_>>(),
        &MU,
        &[
            ReferenceCovariateTransform::Log { reference: 70.0 },
            ReferenceCovariateTransform::Identity { reference: 40.0 },
        ],
    )
}

fn evaluate_linear(wt_unit: &str, wt_per_kg: f64) {
    let population = population(&linear_events(wt_unit, wt_per_kg));
    let plan = bind_series_backed_covariates(linear_frem_plan(), &population.declarations).unwrap();
    let evaluation = evaluate_population(&plan, &population, &policy()).unwrap();
    assert_eq!(evaluation.failed_subjects, 0);
    let mut total = 0.0;
    for (subject, evaluated) in linear_subjects().iter().zip(&evaluation.subjects) {
        let exact = linear_oracle_nll(subject, wt_per_kg);
        assert!(
            (evaluated.laplace_nll - exact).abs() < 1e-9 * exact.abs().max(1.0),
            "{} ({wt_unit}): Laplace {} vs exact {exact}",
            subject.name,
            evaluated.laplace_nll
        );
        total += exact;
    }
    let objective = evaluation.objective.unwrap();
    assert!((objective - total).abs() < 1e-9 * total.abs());
    let declaration = evaluation
        .frem
        .as_ref()
        .expect("a FREM objective is declared");
    assert_eq!(declaration.objective, "joint_observed_data");
    assert_eq!(declaration.covariates.len(), 2);
}

#[test]
fn the_joint_objective_is_the_exact_stacked_gaussian_for_every_missingness_pattern() {
    evaluate_linear("kg", 1.0);
}

#[test]
fn a_covariate_recorded_in_another_unit_is_converted_and_its_density_is_per_recorded_unit() {
    evaluate_linear("g", 1000.0);
    // The density of a value recorded in grams is the per-kilogram density over 1000: the two
    // objectives differ by ln(1000) for each observed weight and by nothing else.
    let kg = population(&linear_events("kg", 1.0));
    let g = population(&linear_events("g", 1000.0));
    let in_kg = evaluate_population(
        &bind_series_backed_covariates(linear_frem_plan(), &kg.declarations).unwrap(),
        &kg,
        &policy(),
    )
    .unwrap();
    let in_g = evaluate_population(
        &bind_series_backed_covariates(linear_frem_plan(), &g.declarations).unwrap(),
        &g,
        &policy(),
    )
    .unwrap();
    let observed_weights = linear_subjects()
        .iter()
        .filter(|s| s.covariates[0].is_some())
        .count() as f64;
    let shift = in_g.objective.unwrap() - in_kg.objective.unwrap();
    assert!(
        (shift - observed_weights * ln(1000.0)).abs() < 1e-8,
        "{shift}"
    );
    for (a, b) in in_kg.subjects.iter().zip(&in_g.subjects) {
        for (x, y) in a.eta.iter().zip(&b.eta) {
            assert!((x - y).abs() < 1e-9);
        }
    }
}

#[test]
fn an_all_missing_subject_is_its_response_marginal_and_covariates_never_count_per_row() {
    let population = population(&linear_events("kg", 1.0));
    let plan = bind_series_backed_covariates(linear_frem_plan(), &population.declarations).unwrap();
    let evaluation = evaluate_population(&plan, &population, &policy()).unwrap();
    let s4 = &evaluation.subjects[3];
    assert_eq!(s4.covariate_density_nll, Some(0.0));
    // Subject s1 has four response rows and two covariates; its covariate density is the
    // closed-form marginal of its two coordinates, once.
    let s1 = &evaluation.subjects[0];
    let z = [ln(82.0 / 70.0) - MU[0], (35.0 - 40.0) - MU[1]];
    let (a, b, d) = (OMEGA[2][2], OMEGA[2][3], OMEGA[3][3]);
    let det = a * d - b * b;
    let quadratic = (d * z[0] * z[0] - 2.0 * b * z[0] * z[1] + a * z[1] * z[1]) / det;
    let expected = 0.5 * quadratic + 0.5 * ln(det) + ln(2.0 * std::f64::consts::PI) + ln(82.0);
    assert!((s1.covariate_density_nll.unwrap() - expected).abs() < 1e-12);
}

#[test]
fn a_frem_plan_never_scores_the_response_alone() {
    let events_population = population(&linear_events("kg", 1.0));
    // Not checked against the population's declarations: no subject can be bound.
    let error = evaluate_population(&linear_frem_plan(), &events_population, &policy())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("not checked against the event document"),
        "{error}"
    );
    // A FREM covariate the events do not declare.
    let mut events = linear_events("kg", 1.0);
    events["covariates"].as_array_mut().unwrap().remove(1);
    for record in events["records"].as_array_mut().unwrap() {
        if record["covariate"] == "AGE" {
            *record = json!(null);
        }
    }
    events["records"]
        .as_array_mut()
        .unwrap()
        .retain(|record| !record.is_null());
    let error =
        bind_series_backed_covariates(linear_frem_plan(), &population(&events).declarations)
            .unwrap_err()
            .to_string();
    assert!(error.contains("declares no such covariate"), "{error}");
}

// ---- nonlinear: the translation identity --------------------------------------------------------

const FIXTURE: &str = include_str!("../../../fixtures/frem/one_compartment_oral_frem.model.json");
const EVENTS: &str = include_str!("../../../fixtures/frem/one_compartment_oral_frem.events.json");

#[test]
fn a_complete_subjects_response_term_is_the_translated_conditional_model() {
    let document: Value = serde_json::from_str(FIXTURE).unwrap();
    let plan = compile(&document);
    let population =
        compile_event_document(&load_event_document(EVENTS.as_bytes()).unwrap().document).unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    let joint: Vec<Vec<f64>> = serde_json::from_value(
        document["scientific_model"]["random_effects"][0]["covariance"].clone(),
    )
    .unwrap();
    // Subjects S01, S02 and S06 have both covariates.
    let (b, v) = reference_frem_conditional_moments(&joint, 3, &[0, 1]);
    for (subject, wt, age) in [
        ("S01", 82.0f64, 35.0),
        ("S02", 61.5, 52.0),
        ("S06", 95.0, 61.0),
    ] {
        let events = population
            .subjects
            .iter()
            .find(|s| s.subject.0 == subject)
            .unwrap();
        let joint_term = evaluate_subject(&plan, events, &policy()).unwrap();
        let z = [ln(wt / 70.0) - 0.02, (age - 40.0) - 2.0];
        let shift: Vec<f64> = (0..3).map(|r| b[r][0] * z[0] + b[r][1] * z[1]).collect();
        let mut conditional = document.clone();
        let model = &mut conditional["scientific_model"];
        model["frem"] = Value::Null;
        model.as_object_mut().unwrap().remove("frem");
        let parameters = model["parameters"].as_array_mut().unwrap();
        parameters.retain(|p| p["role"] != "covariate_mean");
        model["random_effects"][0] = json!({"id": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
            "covariance": v});
        for (index, name) in ["ETA_CL", "ETA_V", "ETA_KA"].iter().enumerate() {
            model["individual_parameters"][index]["expression"]["args"][1]["arg"] = json!({
                "op": "add", "args": [{"op": "random_effect", "id": name},
                                      {"op": "constant", "value": shift[index]}]});
        }
        let conditional = compile(&conditional);
        let mut stripped = events.clone();
        stripped.events.retain(|record| {
            !matches!(record.event, mantra_data::EventKind::CovariateValue { .. })
        });
        let response = evaluate_subject(&conditional, &stripped, &policy()).unwrap();
        let difference = joint_term.laplace_nll
            - joint_term.covariate_density_nll.unwrap()
            - response.laplace_nll;
        assert!(difference.abs() < 1e-8, "{subject}: {difference}");
        for (eta, (e, s)) in joint_term.eta.iter().zip(response.eta.iter().zip(&shift)) {
            assert!(
                (eta - (e + s)).abs() < 1e-6,
                "{subject}: mode {eta} vs {}",
                e + s
            );
        }
    }
}

#[test]
fn the_audit_whitens_against_the_conditional_prior() {
    use mantra_engine::prior_whitened_curvature::subject_mode_curvature;
    let population = population(&linear_events("kg", 1.0));
    let plan = bind_series_backed_covariates(linear_frem_plan(), &population.declarations).unwrap();
    // A subject whose covariates are observed but whose responses are not: beyond the
    // covariates the data say nothing, so every audited eigenvalue is one. Whitened against the
    // marginal prior instead, the covariates' information would lift them above one.
    let mut silent = population.subjects[0].clone();
    silent
        .events
        .retain(|record| !matches!(record.event, mantra_data::EventKind::Observation { .. }));
    let curvature = subject_mode_curvature(&plan, &silent, &[0.0, 0.0], &policy())
        .unwrap()
        .unwrap();
    for eigenvalue in &curvature.curvature.eigenvalues {
        assert!((eigenvalue - 1.0).abs() < 1e-12, "{eigenvalue}");
    }
    // With responses, the log-determinant is the evaluation's own.
    let evaluation = evaluate_subject(&plan, &population.subjects[0], &policy()).unwrap();
    let curvature =
        subject_mode_curvature(&plan, &population.subjects[0], &evaluation.eta, &policy())
            .unwrap()
            .unwrap();
    assert!(
        (curvature.hessian_log_determinant.unwrap() - evaluation.hessian_log_determinant).abs()
            < 1e-9
    );
    assert!(curvature.curvature.smallest() > 1.0);
}

#[test]
fn adaptive_quadrature_refuses_a_frem_plan_by_name() {
    let population = population(&linear_events("kg", 1.0));
    let plan = bind_series_backed_covariates(linear_frem_plan(), &population.declarations).unwrap();
    let error = mantra_engine::evaluate_population_with_approximation(
        &plan,
        &population,
        &policy(),
        mantra_model::MarginalApproximation::from_nodes(3).unwrap(),
        None,
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("does not support FREM covariates"),
        "{error}"
    );
}

// ---- simulation: both experiments against the oracle's moments ---------------------------------

/// The response effects of a subject's simulated records on the linear model, read off its
/// residual-free predictions (`DV1 = DOSE + (R1 + eta1) t`, `DV2 = (R2 + eta2) t`).
fn simulated_etas(
    report: &mantra_engine::frem::FremSimulationReport,
) -> std::collections::BTreeMap<(usize, String), [f64; 2]> {
    let mut etas = std::collections::BTreeMap::new();
    for record in &report.simulation.records {
        let key = (record.replicate, record.subject.0.clone());
        let entry = etas.entry(key).or_insert([f64::NAN; 2]);
        let endpoint = record.endpoint.as_ref().map(|e| e.0.as_str());
        // Any record will do: the ramp is linear in t.
        match endpoint {
            Some("DV1") => entry[0] = (record.prediction - DOSE) / record.time - R1,
            Some("DV2") => entry[1] = record.prediction / record.time - R2,
            _ => {}
        }
    }
    etas
}

#[test]
fn both_simulation_experiments_reproduce_the_oracles_moments() {
    use mantra_engine::frem::{simulate_frem, FremSimulationExperiment};
    let population = population(&linear_events("kg", 1.0));
    let plan = bind_series_backed_covariates(linear_frem_plan(), &population.declarations).unwrap();
    let config = mantra_engine::simulate::SimulationConfig {
        replicates: 4_000,
        with_residual_noise: false,
        ..Default::default()
    };
    let omega: Vec<Vec<f64>> = OMEGA.iter().map(|row| row.to_vec()).collect();
    // Joint: the sample covariance of (eta, z) over every subject and replicate is Omega.
    let joint = simulate_frem(
        &plan,
        &population,
        &config,
        &policy(),
        "hash",
        FremSimulationExperiment::Joint,
    )
    .unwrap();
    assert_eq!(joint.experiment, FremSimulationExperiment::Joint);
    let etas = simulated_etas(&joint);
    let mut samples: Vec<[f64; 4]> = Vec::new();
    for ((replicate, subject), eta) in &etas {
        let z: Vec<f64> = joint
            .covariates
            .iter()
            .filter(|c| c.replicate == *replicate && c.subject.0 == *subject)
            .map(|c| c.coordinate)
            .collect();
        samples.push([eta[0], eta[1], z[0] - MU[0], z[1] - MU[1]]);
    }
    let n = samples.len() as f64;
    for i in 0..4 {
        for j in 0..=i {
            let estimate = samples.iter().map(|s| s[i] * s[j]).sum::<f64>() / n;
            let se = ((omega[i][i] * omega[j][j] + omega[i][j] * omega[i][j]) / n).sqrt();
            assert!(
                (estimate - omega[i][j]).abs() < 4.0 * se,
                "joint ({i},{j}): {estimate} vs {} (se {se})",
                omega[i][j]
            );
        }
    }
    // Conditional on subject s1's recorded covariates (both observed): mean B (z - mu), covariance
    // V, from the oracle's sweep.
    let conditional = simulate_frem(
        &plan,
        &population,
        &config,
        &policy(),
        "hash",
        FremSimulationExperiment::ConditionalOnRecordedCovariates,
    )
    .unwrap();
    assert!(conditional.covariates.is_empty());
    let (b, v) = mantra_reference::frem::reference_frem_conditional_moments(&omega, 2, &[0, 1]);
    let z = [ln(82.0 / 70.0) - MU[0], (35.0 - 40.0) - MU[1]];
    let s1: Vec<[f64; 2]> = simulated_etas(&conditional)
        .into_iter()
        .filter(|((_, subject), _)| subject == "s1")
        .map(|(_, eta)| eta)
        .collect();
    let n = s1.len() as f64;
    for r in 0..2 {
        let mean_expected = b[r][0] * z[0] + b[r][1] * z[1];
        let mean = s1.iter().map(|eta| eta[r]).sum::<f64>() / n;
        assert!(
            (mean - mean_expected).abs() < 4.0 * (v[r][r] / n).sqrt(),
            "conditional mean {r}: {mean} vs {mean_expected}"
        );
        let variance = s1.iter().map(|eta| (eta[r] - mean).powi(2)).sum::<f64>() / n;
        assert!(
            (variance - v[r][r]).abs() < 4.0 * v[r][r] * (2.0 / n).sqrt(),
            "conditional variance {r}: {variance} vs {}",
            v[r][r]
        );
    }
    // A subject with no recorded covariate draws from the marginal.
    let s4: Vec<[f64; 2]> = simulated_etas(&conditional)
        .into_iter()
        .filter(|((_, subject), _)| subject == "s4")
        .map(|(_, eta)| eta)
        .collect();
    let variance = s4.iter().map(|eta| eta[0] * eta[0]).sum::<f64>() / s4.len() as f64;
    assert!((variance - omega[0][0]).abs() < 4.0 * omega[0][0] * (2.0 / s4.len() as f64).sqrt());
    // Seeded: the same configuration simulates the same records.
    let again = simulate_frem(
        &plan,
        &population,
        &config,
        &policy(),
        "hash",
        FremSimulationExperiment::Joint,
    )
    .unwrap();
    assert_eq!(again, joint);
    // The generic stochastic simulation asks a FREM plan for its experiment.
    let error = mantra_engine::simulate::simulate_population_stochastic(
        &plan,
        &population,
        &config,
        &policy(),
        "hash",
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("name the experiment"), "{error}");
}

// ---- declaration and record refusals, deterministic simulation --------------------------------

/// The event declarations of the linear model's events, with `edit` applied.
fn edited_declarations(
    edit: impl FnOnce(&mut mantra_data::EventDeclarations),
) -> mantra_data::EventDeclarations {
    let mut declarations = population(&linear_events("kg", 1.0)).declarations;
    edit(&mut declarations);
    declarations
}

fn bind_error(declarations: &mantra_data::EventDeclarations) -> String {
    mantra_engine::frem::bind_frem_declarations(linear_frem_plan(), declarations)
        .map(|_| ())
        .unwrap_err()
        .to_string()
}

fn wt(declarations: &mut mantra_data::EventDeclarations) -> &mut mantra_data::CovariateDeclaration {
    declarations
        .covariates
        .iter_mut()
        .find(|c| c.id == "WT")
        .unwrap()
}

#[test]
fn a_continuous_covariate_s_declaration_is_refused_by_name_where_it_cannot_carry_a_coordinate() {
    use mantra_data::{DeclaredValueType, MissingnessDeclaration, SeriesDeclaration};
    // A time-varying series is not a baseline covariate.
    let series = edited_declarations(|d| {
        d.series.push(SeriesDeclaration {
            id: "WT".into(),
            value: DeclaredValueType::Numeric {
                unit: "kg".into(),
                lower: Some(0.001),
                upper: None,
            },
            missingness: MissingnessDeclaration::Forbidden,
        })
    });
    let error = bind_error(&series);
    assert!(
        error.contains("FREM covariate WT is declared as a time-varying series"),
        "{error}"
    );
    // A marker has no value at all.
    let marker = edited_declarations(|d| wt(d).value = DeclaredValueType::Marker);
    let error = bind_error(&marker);
    assert!(
        error.contains("FREM covariate WT is declared a marker"),
        "{error}"
    );
    // A log coordinate needs a positive lower bound.
    for lower in [None, Some(0.0)] {
        let unbounded = edited_declarations(|d| {
            wt(d).value = DeclaredValueType::Numeric {
                unit: "kg".into(),
                lower,
                upper: None,
            }
        });
        let error = bind_error(&unbounded);
        assert!(
            error.contains("FREM covariate WT is log-transformed"),
            "{lower:?}: {error}"
        );
    }
    // The recorded unit must parse and share the model's dimension.
    let numeric = |unit: &str| DeclaredValueType::Numeric {
        unit: unit.into(),
        lower: Some(0.001),
        upper: None,
    };
    let unparsed = edited_declarations(|d| wt(d).value = numeric("not_a_unit!"));
    let error = bind_error(&unparsed);
    assert!(
        error.contains("FREM covariate WT's declared unit not_a_unit!"),
        "{error}"
    );
    let litres = edited_declarations(|d| wt(d).value = numeric("L"));
    let error = bind_error(&litres);
    assert!(
        error.contains("WT is recorded in L, which is not a unit of the same dimension"),
        "{error}"
    );
    // The same dimension in another scale binds, recording the scale (1000 g per kg).
    let grams = edited_declarations(|d| wt(d).value = numeric("g"));
    let plan = mantra_engine::frem::bind_frem_declarations(linear_frem_plan(), &grams).unwrap();
    let scale = plan.frem().unwrap().covariates[0].recorded_scale.unwrap();
    assert!((scale - 1e-3).abs() < 1e-15, "{scale}");
}

/// The linear population, bound, with `edit` applied to subject `s1`'s records after binding.
fn edited_s1(
    edit: impl FnOnce(&mut Vec<mantra_data::EventRecord>),
) -> (ExecutableModelPlan, SegmentedPopulation) {
    let mut population = population(&linear_events("kg", 1.0));
    let plan = bind_series_backed_covariates(linear_frem_plan(), &population.declarations).unwrap();
    let s1 = population
        .subjects
        .iter_mut()
        .find(|s| s.subject.0 == "s1")
        .unwrap();
    edit(&mut s1.events);
    (plan, population)
}

fn wt_record(events: &mut [mantra_data::EventRecord]) -> &mut mantra_data::EventRecord {
    events
        .iter_mut()
        .find(|r| {
            matches!(&r.event, mantra_data::EventKind::CovariateValue { covariate, .. }
                if covariate == "WT")
        })
        .unwrap()
}

#[test]
fn a_subject_s_continuous_covariate_record_is_one_number_or_a_declared_missing_state() {
    use mantra_engine::frem::subject_frem_binding;
    // Two records for one covariate.
    let (plan, population) = edited_s1(|events| {
        let copy = wt_record(events).clone();
        events.push(copy);
    });
    let s1 = &population.subjects[0];
    assert_eq!(s1.subject.0, "s1");
    let error = subject_frem_binding(&plan, s1).unwrap_err().to_string();
    assert!(
        error.contains(
            "subject s1 must carry exactly one covariate_value record for FREM covariate WT"
        ),
        "{error}"
    );
    // A level where a number belongs.
    let (plan, population) = edited_s1(|events| {
        if let mantra_data::EventKind::CovariateValue { value, .. } = &mut wt_record(events).event {
            *value = Some(mantra_data::SeriesValue::Level("heavy".into()));
        }
    });
    let error = subject_frem_binding(&plan, &population.subjects[0])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "subject s1's FREM covariate WT must be a number or a declared missing state"
        ),
        "{error}"
    );
    // The intact record binds to its log coordinate and its Jacobian.
    let (plan, population) = edited_s1(|_| {});
    let binding = subject_frem_binding(&plan, &population.subjects[0])
        .unwrap()
        .unwrap();
    assert_eq!(binding.observed, vec![0, 1]);
    assert!((binding.coordinates[0] - ln(82.0 / 70.0)).abs() < 1e-14);
    assert!((binding.coordinates[1] - (35.0 - 40.0)).abs() < 1e-14);
    // `ln |dz/dc|` of the log coordinate at 82 kg, the identity's is zero.
    assert!((binding.log_jacobian + ln(82.0)).abs() < 1e-12);
}

#[test]
fn a_failed_subject_stays_in_the_simulation_report_or_names_itself() {
    use mantra_engine::frem::{simulate_frem, FremSimulationExperiment};
    let (plan, population) = edited_s1(|events| {
        if let mantra_data::EventKind::CovariateValue { value, .. } = &mut wt_record(events).event {
            *value = Some(mantra_data::SeriesValue::Level("heavy".into()));
        }
    });
    let config = mantra_engine::simulate::SimulationConfig {
        replicates: 2,
        with_residual_noise: false,
        capture_failures: true,
        ..Default::default()
    };
    let report = simulate_frem(
        &plan,
        &population,
        &config,
        &policy(),
        "hash",
        FremSimulationExperiment::ConditionalOnRecordedCovariates,
    )
    .unwrap();
    assert_eq!(report.simulation.failures.len(), 2);
    for (replicate, failure) in report.simulation.failures.iter().enumerate() {
        assert_eq!(failure.subject.0, "s1");
        assert_eq!(failure.replicate, replicate);
        assert!(
            failure.message.contains("must be a number"),
            "{}",
            failure.message
        );
    }
    // The other three subjects still simulate every record in both replicates.
    let records = linear_subjects()
        .iter()
        .filter(|s| s.name != "s1")
        .map(|s| s.observations.len())
        .sum::<usize>();
    assert_eq!(report.simulation.records.len(), 2 * records);
    assert!(report
        .simulation
        .records
        .iter()
        .all(|r| r.subject.0 != "s1"));
    // Without capture the first failure ends the run and names its replicate and subject.
    let config = mantra_engine::simulate::SimulationConfig {
        capture_failures: false,
        ..config
    };
    let error = simulate_frem(
        &plan,
        &population,
        &config,
        &policy(),
        "hash",
        FremSimulationExperiment::ConditionalOnRecordedCovariates,
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("replicate 0 subject s1 failed FREM simulation"),
        "{error}"
    );
    // A plan without FREM is not a FREM simulation.
    let plain = load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let error = simulate_frem(
        &plain,
        &population,
        &config,
        &policy(),
        "hash",
        FremSimulationExperiment::Joint,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("needs a FREM plan"), "{error}");
}

/// Without random effects, the joint experiment's covariates sit at their means and the
/// conditional experiment's response effects at the conditional mean `B (z_O - mu_O)`.
#[test]
fn without_random_effects_both_experiments_sit_at_their_means() {
    use mantra_engine::frem::{simulate_frem, FremSimulationExperiment};
    let population = population(&linear_events("kg", 1.0));
    let plan = bind_series_backed_covariates(linear_frem_plan(), &population.declarations).unwrap();
    let config = mantra_engine::simulate::SimulationConfig {
        replicates: 1,
        with_random_effects: false,
        with_residual_noise: false,
        ..Default::default()
    };
    let joint = simulate_frem(
        &plan,
        &population,
        &config,
        &policy(),
        "hash",
        FremSimulationExperiment::Joint,
    )
    .unwrap();
    assert_eq!(joint.covariates.len(), 2 * linear_subjects().len());
    for covariate in &joint.covariates {
        let (mean, value) = match covariate.covariate.0.as_str() {
            "WT" => (MU[0], 70.0 * mantra_types::math::exp(MU[0])),
            "AGE" => (MU[1], 40.0 + MU[1]),
            other => panic!("unexpected covariate {other}"),
        };
        assert_eq!(covariate.coordinate, mean);
        assert!((covariate.value - value).abs() < 1e-12, "{covariate:?}");
    }
    for ((_, subject), eta) in simulated_etas(&joint) {
        assert!(eta.iter().all(|e| e.abs() < 1e-9), "{subject}: {eta:?}");
    }
    let conditional = simulate_frem(
        &plan,
        &population,
        &config,
        &policy(),
        "hash",
        FremSimulationExperiment::ConditionalOnRecordedCovariates,
    )
    .unwrap();
    let omega: Vec<Vec<f64>> = OMEGA.iter().map(|row| row.to_vec()).collect();
    let (b, _) = reference_frem_conditional_moments(&omega, 2, &[0, 1]);
    let z = [ln(82.0 / 70.0) - MU[0], (35.0 - 40.0) - MU[1]];
    let etas = simulated_etas(&conditional);
    let s1 = etas[&(0, "s1".to_string())];
    for r in 0..2 {
        let expected = b[r][0] * z[0] + b[r][1] * z[1];
        assert!(
            (s1[r] - expected).abs() < 1e-8,
            "s1 eta {r}: {} vs {expected}",
            s1[r]
        );
    }
    // A subject with nothing recorded sits at the prior mean.
    let s4 = etas[&(0, "s4".to_string())];
    assert!(s4.iter().all(|e| e.abs() < 1e-9), "{s4:?}");
}

// ---- derived metrics under both experiments (issue #512) ---------------------------------------

/// The time the areas below end at.
const AREA_END: f64 = 4.0;

fn area_request(
    endpoint: &str,
    population: Value,
    experiment: Option<&str>,
) -> mantra_engine::derived_metrics::DerivedMetricRequest {
    let mut request = json!({
        "schema_version": "mantra.derived-metric-request/v1alpha2",
        "target": {"endpoint": endpoint},
        "trajectory": {"kind": "continuous_prediction",
            "window": {"start": 0.0, "end": AREA_END},
            "event_side": "after", "end_event_side": "before"},
        "metrics": [{"id": "auc", "kind": "integral"}],
        "population": population,
        "numerics": {"absolute_tolerance": 1e-10, "relative_tolerance": 1e-10,
            "maximum_refinements": 40}
    });
    if let Some(experiment) = experiment {
        request["frem_experiment"] = json!(experiment);
    }
    serde_json::from_value(request).unwrap()
}

/// `(subject, draw) -> (eta1, eta2, drawn covariates on their Gaussian coordinates)`: each ramp's
/// area is linear in its own effect, so the effect is read off it in closed form. The two
/// endpoints' requests draw the same subjects.
type DrawnEffects = std::collections::BTreeMap<(String, usize), ([f64; 2], Vec<f64>)>;

fn effects_of_areas(
    plan: &ExecutableModelPlan,
    events: &SegmentedPopulation,
    experiment: &str,
) -> DrawnEffects {
    let mut drawn = DrawnEffects::new();
    for (index, endpoint) in ["DV1", "DV2"].into_iter().enumerate() {
        let report = mantra_engine::derived_metrics::compute_derived_metrics(
            plan,
            events,
            &area_request(
                endpoint,
                json!({"kind": "population", "draws": 1_000, "seed": 11}),
                Some(experiment),
            ),
            &policy(),
            "hash",
        )
        .unwrap();
        assert!(report.failures.is_empty());
        let (start, rate) = [(DOSE, R1), (0.0, R2)][index];
        for result in &report.results {
            let area = result.metrics[0].value.unwrap();
            let eta = (area - start * AREA_END) / (0.5 * AREA_END * AREA_END) - rate;
            let covariates = &result.frem.as_ref().unwrap().covariates;
            let coordinates = covariates
                .iter()
                .map(|c| match c.covariate.0.as_str() {
                    "WT" => ln(c.value / 70.0),
                    _ => c.value - 40.0,
                })
                .collect();
            let entry = drawn
                .entry((result.subject.0.clone(), result.variability_draw.unwrap()))
                .or_insert(([f64::NAN; 2], coordinates));
            entry.0[index] = eta;
        }
    }
    drawn
}

/// The sample mean and covariance of `samples` lie within four standard errors of `mean` and
/// `covariance`.
fn hold_moments(what: &str, samples: &[Vec<f64>], mean: &[f64], covariance: &[Vec<f64>]) {
    let n = samples.len() as f64;
    for i in 0..mean.len() {
        let estimate = samples.iter().map(|s| s[i]).sum::<f64>() / n;
        let se = (covariance[i][i] / n).sqrt();
        assert!(
            (estimate - mean[i]).abs() < 4.0 * se,
            "{what}: mean {i} {estimate} against {} (se {se})",
            mean[i]
        );
        for j in 0..=i {
            let estimate = samples
                .iter()
                .map(|s| (s[i] - mean[i]) * (s[j] - mean[j]))
                .sum::<f64>()
                / n;
            let (v, c) = (covariance[i][i] * covariance[j][j], covariance[i][j]);
            let se = ((v + c * c) / n).sqrt();
            assert!(
                (estimate - c).abs() < 4.0 * se,
                "{what}: covariance ({i},{j}) {estimate} against {c} (se {se})"
            );
        }
    }
}

#[test]
fn metrics_draw_each_subject_under_the_experiment_named() {
    let events = population(&linear_events("kg", 1.0));
    let plan = bind_series_backed_covariates(linear_frem_plan(), &events.declarations).unwrap();
    let omega: Vec<Vec<f64>> = OMEGA.iter().map(|row| row.to_vec()).collect();

    // Given its recorded covariates a subject's effects have the oracle's conditional moments,
    // whichever of them are recorded.
    let drawn = effects_of_areas(&plan, &events, "conditional_on_recorded_covariates");
    for subject in linear_subjects() {
        let recorded: Vec<(usize, f64)> = [
            subject.covariates[0].map(|wt| ln(wt / 70.0) - MU[0]),
            subject.covariates[1].map(|age| age - 40.0 - MU[1]),
        ]
        .into_iter()
        .enumerate()
        .filter_map(|(k, z)| z.map(|z| (k, z)))
        .collect();
        let subset: Vec<usize> = recorded.iter().map(|(k, _)| *k).collect();
        let (b, v) = reference_frem_conditional_moments(&omega, 2, &subset);
        let mean: Vec<f64> = b
            .iter()
            .map(|row| row.iter().zip(&recorded).map(|(b, (_, z))| b * z).sum())
            .collect();
        let samples: Vec<Vec<f64>> = drawn
            .iter()
            .filter(|((name, _), _)| name == subject.name)
            .map(|(_, (eta, covariates))| {
                assert!(covariates.is_empty());
                eta.to_vec()
            })
            .collect();
        assert_eq!(samples.len(), 1_000);
        let events = events.subjects.iter().find(|s| s.subject.0 == subject.name);
        let (_, without) = mantra_engine::frem::effects_without_draws(
            &plan,
            events.unwrap(),
            mantra_engine::frem::FremSimulationExperiment::ConditionalOnRecordedCovariates,
        )
        .unwrap();
        for (one, exact) in without.iter().zip(&mean) {
            assert!(
                (one - exact).abs() < 1e-12,
                "{}: {one} {exact}",
                subject.name
            );
        }
        hold_moments(subject.name, &samples, &mean, &v);
    }

    // Under the joint experiment the effects and the covariates beside them have the joint law.
    let samples: Vec<Vec<f64>> = effects_of_areas(&plan, &events, "joint")
        .into_values()
        .map(|(eta, z)| vec![eta[0], eta[1], z[0], z[1]])
        .collect();
    assert_eq!(samples.len(), 4_000);
    hold_moments("joint", &samples, &[0.0, 0.0, MU[0], MU[1]], &omega);
}

#[test]
fn metrics_ask_for_an_experiment_where_subjects_are_drawn_and_nowhere_else() {
    let events = population(&linear_events("kg", 1.0));
    let plan = bind_series_backed_covariates(linear_frem_plan(), &events.declarations).unwrap();
    let compute = |plan: &ExecutableModelPlan, population: Value, experiment, threads| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..policy()
        };
        mantra_engine::derived_metrics::compute_derived_metrics(
            plan,
            &events,
            &area_request("DV1", population, experiment),
            &policy,
            "hash",
        )
    };
    let drawn = json!({"kind": "population", "draws": 7, "seed": 3});
    let error = compute(&plan, drawn.clone(), None, 1)
        .unwrap_err()
        .to_string();
    assert!(error.contains("name the experiment"), "{error}");
    let error = compute(&plan, json!({"kind": "typical"}), Some("joint"), 1)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("`typical` and `individual` draw none"),
        "{error}"
    );

    // A typical subject has every effect at zero, whatever covariates it has.
    let typical = compute(&plan, json!({"kind": "typical"}), None, 1).unwrap();
    for result in &typical.results {
        let exact = DOSE * AREA_END + 0.5 * R1 * AREA_END * AREA_END;
        assert!((result.metrics[0].value.unwrap() - exact).abs() < 1e-8);
        assert!(result.frem.is_none());
    }

    for experiment in ["joint", "conditional_on_recorded_covariates"] {
        let written = |threads| {
            let mut report = compute(&plan, drawn.clone(), Some(experiment), threads).unwrap();
            report.provenance.threads = 0;
            serde_json::to_string(&report).unwrap()
        };
        let one = written(1);
        assert!([2, 8].into_iter().all(|threads| written(threads) == one));
    }
}
