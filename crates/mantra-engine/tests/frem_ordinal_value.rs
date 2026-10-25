//! Issue #302: ordinal FREM covariates under the latent threshold model, against an independent
//! oracle.
//!
//! A `generic_ode` ramp linear in two response effects, a log-weight coordinate and two ordinal
//! covariates (three and two levels) whose latent coordinates trail the joint block. Given the
//! response effects, a subject's covariate term is the Gaussian density of its observed
//! continuous coordinates times its observed ordinal covariates' rectangle probability under
//! their conditional law: the engine's term at fixed response effects must equal the oracle's
//! (Gauss-Jordan conditioning of the joint covariance, the rectangle by the reference normal CDF
//! and an adaptive quadrature of the bivariate one) to rounding. The joint objective integrates
//! the response effects by `LaplaceContinuous`, which is not exact once a rectangle probability is
//! in the integrand: its distance from the oracle's exact stacked density is measured, and it
//! must shrink as the subject's response records grow.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::covariates::{bind_series_backed_covariates, bind_subject_covariates};
use mantra_engine::evaluate_population;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_reference::frem::{
    reference_frem_ordinal_subject_loglik, reference_gaussian_conditional,
    reference_rectangle_probability, ReferenceCovariateTransform, ReferenceFremSubject,
};
use mantra_types::math::{exp, ln};
use serde_json::{json, Value};

const DOSE: f64 = 10.0;
const R: [f64; 2] = [0.8, -0.4];
const SIG: [f64; 2] = [0.9, 0.6];
const MU_WT: f64 = 0.05;
/// Joint factor over (ETA1, ETA2, Z_WT, L_SEV, L_GRADE): the latent rows' diagonals are one.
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

fn omega() -> Vec<Vec<f64>> {
    (0..5)
        .map(|i| {
            (0..5)
                .map(|j| (0..5).map(|c| FACTOR[i][c] * FACTOR[j][c]).sum())
                .collect()
        })
        .collect()
}

fn model(grade: bool) -> Value {
    let n = if grade { 5 } else { 4 };
    let factor: Vec<Vec<f64>> = FACTOR.iter().take(n).map(|row| row[..n].to_vec()).collect();
    let mut effects = vec!["ETA1", "ETA2", "Z_WT", "L_SEV"];
    let mut categorical = vec![
        json!({"covariate": "SEV", "levels": SEVERITY, "reference": "mild",
        "model": {"kind": "threshold", "effect": "L_SEV", "thresholds": ["TAU_SEV1", "TAU_SEV2"]}}),
    ];
    let parameter = |id: &str, value: f64, domain: &str, role: &str| json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": domain, "role": role});
    let mut parameters = vec![
        parameter("R1", R[0], "real", "structural"),
        parameter("R2", R[1], "real", "structural"),
        parameter("SIG1", SIG[0], "nonnegative", "residual"),
        parameter("SIG2", SIG[1], "nonnegative", "residual"),
        parameter("MU_WT", MU_WT, "real", "covariate_mean"),
        parameter("TAU_SEV1", TAU_SEV[0], "real", "covariate_threshold"),
        parameter("TAU_SEV2", TAU_SEV[1], "real", "covariate_threshold"),
    ];
    if grade {
        effects.push("L_GRADE");
        categorical.push(
            json!({"covariate": "GRADE", "levels": GRADE, "reference": "low",
            "model": {"kind": "threshold", "effect": "L_GRADE", "thresholds": ["TAU_GRADE"]}}),
        );
        parameters.push(parameter(
            "TAU_GRADE",
            TAU_GRADE,
            "real",
            "covariate_threshold",
        ));
    }
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "frem-ordinal-exact",
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": effects, "covariance_cholesky": factor}],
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
            "frem": {
                "covariates": [{"effect": "Z_WT", "covariate": "WT",
                    "transform": {"kind": "log", "reference": 70.0},
                    "unit": {"symbol": "kg"}, "mean": "MU_WT"}],
                "categorical": categorical
            }
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

struct Subject {
    name: &'static str,
    observations: Vec<(f64, usize, f64)>,
    weight: Option<f64>,
    severity: Option<usize>,
    grade: Option<usize>,
}

fn subjects() -> Vec<Subject> {
    let observations = vec![
        (1.0, 0, 11.4),
        (3.0, 0, 12.5),
        (2.0, 1, -1.2),
        (6.0, 1, -2.1),
    ];
    vec![
        Subject {
            name: "a",
            observations: observations.clone(),
            weight: Some(82.0),
            severity: Some(2),
            grade: Some(1),
        },
        Subject {
            name: "b",
            observations: observations.clone(),
            weight: None,
            severity: Some(0),
            grade: Some(1),
        },
        Subject {
            name: "c",
            observations: observations.clone(),
            weight: Some(61.0),
            severity: Some(1),
            grade: None,
        },
        Subject {
            name: "d",
            observations: observations.clone(),
            weight: Some(70.0),
            severity: None,
            grade: Some(0),
        },
        Subject {
            name: "e",
            observations,
            weight: None,
            severity: None,
            grade: None,
        },
    ]
}

fn events(subjects: &[Subject], grade: bool) -> Value {
    let mut records = Vec::new();
    let mut row = 0;
    for subject in subjects {
        let mut push = |mut record: Value| {
            record["subject"] = json!(subject.name);
            record["order"] = Value::Null;
            record["source_row"] = json!(row);
            row += 1;
            records.push(record);
        };
        let covariate = |id: &str, value: Option<Value>| {
            let mut record = json!({"time": 0.0, "kind": "covariate_value", "covariate": id});
            match value {
                Some(value) => record["value"] = value,
                None => record["missing"] = json!("not_recorded"),
            }
            record
        };
        push(covariate("WT", subject.weight.map(|w| json!(w))));
        push(covariate(
            "SEV",
            subject.severity.map(|l| json!(SEVERITY[l])),
        ));
        if grade {
            push(covariate("GRADE", subject.grade.map(|l| json!(GRADE[l]))));
        }
        push(json!({"time": 0.0, "kind": "dose", "administration": "iv", "amount": DOSE}));
        for &(time, endpoint, value) in &subject.observations {
            let endpoint = ["DV1", "DV2"][endpoint];
            push(
                json!({"time": time, "kind": "observation", "value": value, "endpoint": endpoint}),
            );
        }
    }
    let missing = json!({"policy": "explicit_states", "states": ["not_recorded"]});
    let mut covariates = vec![
        json!({"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.001}, "missingness": missing}),
        json!({"id": "SEV", "value": {"type": "categorical", "levels": SEVERITY}, "missingness": missing}),
    ];
    if grade {
        covariates.push(json!({"id": "GRADE", "value": {"type": "categorical", "levels": GRADE}, "missingness": missing}));
    }
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "1", "concentration": "1"},
        "covariates": covariates,
        "records": records
    })
}

fn setup(subjects: &[Subject], grade: bool) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(&serde_json::to_vec(&model(grade)).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let loaded =
        load_event_document(&serde_json::to_vec(&events(subjects, grade)).unwrap()).unwrap();
    let population = compile_event_document(&loaded.document).unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    (plan, population)
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

fn bounds(levels: &[f64], level: usize) -> (Option<f64>, Option<f64>) {
    (
        level.checked_sub(1).map(|i| levels[i]),
        levels.get(level).copied(),
    )
}

/// `-ln p(z_O, c_O | eta)` by the oracle: the Gaussian density of the observed weight
/// coordinate given eta, times the rectangle of the observed latents given eta and the weight.
fn oracle_conditional_nll(subject: &Subject, eta: &[f64], grade: bool) -> f64 {
    let n = if grade { 5 } else { 4 };
    let omega: Vec<Vec<f64>> = omega()
        .iter()
        .take(n)
        .map(|row| row[..n].to_vec())
        .collect();
    let mean = vec![0.0, 0.0, MU_WT, 0.0, 0.0][..n].to_vec();
    let mut nll = 0.0;
    let mut given = vec![0, 1];
    let mut values = eta.to_vec();
    if let Some(weight) = subject.weight {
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
    if let Some(level) = subject.severity {
        targets.push(3);
        rectangle.push(bounds(&TAU_SEV, level));
    }
    if let (true, Some(level)) = (grade, subject.grade) {
        targets.push(4);
        rectangle.push(bounds(&[TAU_GRADE], level));
    }
    if !targets.is_empty() {
        let (m, c) = reference_gaussian_conditional(&mean, &omega, &given, &values, &targets);
        nll -= ln(reference_rectangle_probability(&m, &c, &rectangle));
    }
    nll
}

#[test]
fn the_covariate_term_at_fixed_response_effects_is_the_oracles() {
    for grade in [false, true] {
        let subjects = subjects();
        let (plan, population) = setup(&subjects, grade);
        let lee = [[FACTOR[0][0], 0.0], [FACTOR[1][0], FACTOR[1][1]]];
        for (subject, events) in subjects.iter().zip(&population.subjects) {
            let bound = bind_subject_covariates(&plan, events).unwrap().unwrap();
            let term = bound.frem_subject_term().unwrap().unwrap();
            for eta in [[0.0, 0.0], [0.4, -0.3], [-0.9, 0.7]] {
                // `z = Lee^-1 eta`.
                let z0 = eta[0] / lee[0][0];
                let z = [z0, (eta[1] - lee[1][0] * z0) / lee[1][1]];
                let production = term.value(&z);
                let exact = oracle_conditional_nll(subject, &eta, grade);
                assert!(
                    (production - exact).abs() < 1e-9 * exact.abs().max(1.0),
                    "{} grade={grade} eta={eta:?}: {production} vs {exact}",
                    subject.name
                );
            }
        }
    }
}

fn exact_nll(subject: &Subject, grade: bool) -> f64 {
    let n = if grade { 5 } else { 4 };
    let omega: Vec<Vec<f64>> = omega()
        .iter()
        .take(n)
        .map(|row| row[..n].to_vec())
        .collect();
    let y: Vec<f64> = subject.observations.iter().map(|o| o.2).collect();
    let mean: Vec<f64> = subject
        .observations
        .iter()
        .map(|&(t, e, _)| if e == 0 { DOSE + R[0] * t } else { R[1] * t })
        .collect();
    let residual: Vec<f64> = subject
        .observations
        .iter()
        .map(|&(_, e, _)| SIG[e] * SIG[e])
        .collect();
    let loading: Vec<Vec<f64>> = subject
        .observations
        .iter()
        .map(|&(t, e, _)| if e == 0 { vec![t, 0.0] } else { vec![0.0, t] })
        .collect();
    let mut ordinal = Vec::new();
    if let Some(level) = subject.severity {
        ordinal.push((0, bounds(&TAU_SEV, level)));
    }
    if let (true, Some(level)) = (grade, subject.grade) {
        ordinal.push((1, bounds(&[TAU_GRADE], level)));
    }
    -reference_frem_ordinal_subject_loglik(
        &ReferenceFremSubject {
            y: &y,
            mean: &mean,
            residual_variance: &residual,
            loading: &loading,
            covariates: &[subject.weight],
            unit_scale: &[1.0],
        },
        &omega,
        &[MU_WT],
        &[ReferenceCovariateTransform::Log { reference: 70.0 }],
        n - 3,
        &ordinal,
    )
}

#[test]
fn the_laplace_gap_to_the_exact_density_shrinks_as_the_response_records_grow() {
    // A subject with no ordinal covariate observed is exact: nothing non-Gaussian is in its
    // integrand.
    let (plan, population) = setup(&subjects(), true);
    let evaluation = evaluate_population(&plan, &population, &policy()).unwrap();
    let e = evaluation
        .subjects
        .iter()
        .find(|s| s.subject.0 == "e")
        .unwrap();
    let exact = exact_nll(&subjects()[4], true);
    assert!(
        (e.laplace_nll - exact).abs() < 1e-9 * exact.abs(),
        "{} vs {exact}",
        e.laplace_nll
    );
    // Subject `a` with its two records per endpoint, then with ten times as many.
    let gap = |copies: usize| {
        let mut subject = Subject {
            name: "a",
            observations: Vec::new(),
            weight: Some(82.0),
            severity: Some(2),
            grade: Some(1),
        };
        for copy in 0..copies {
            for &(t, e, y) in &[
                (1.0, 0, 11.4),
                (3.0, 0, 12.5),
                (2.0, 1, -1.2),
                (6.0, 1, -2.1),
            ] {
                subject.observations.push((t + 0.01 * copy as f64, e, y));
            }
        }
        let exact = exact_nll(&subject, true);
        let (plan, population) = setup(std::slice::from_ref(&subject), true);
        let laplace = evaluate_population(&plan, &population, &policy())
            .unwrap()
            .subjects[0]
            .laplace_nll;
        (laplace - exact).abs()
    };
    let (few, many) = (gap(1), gap(10));
    assert!(
        few > 1e-6,
        "the Laplace term is not exact with a rectangle in its integrand: {few}"
    );
    assert!(
        many < few / 2.0,
        "the gap shrinks with more response records: {few} then {many}"
    );
}

#[test]
fn the_threshold_model_refuses_what_it_cannot_score() {
    let compile = |document: &Value| {
        load_model_package(&serde_json::to_vec(document).unwrap())
            .and_then(|loaded| loaded.package.compile())
            .unwrap_err()
            .to_string()
    };
    let mut diagonal = model(false);
    diagonal["scientific_model"]["random_effects"][0]["covariance_cholesky"][3][3] = json!(1.3);
    assert!(
        compile(&diagonal).contains("diagonal one")
            || compile(&diagonal).contains("fixes it at one")
    );
    let mut order = model(false);
    order["scientific_model"]["parameters"][6]["value"] = json!(-1.0);
    assert!(compile(&order).contains("increase strictly"));
    let mut count = model(false);
    count["scientific_model"]["frem"]["categorical"][0]["levels"] = json!(["mild", "severe"]);
    assert!(compile(&count).contains("one fewer threshold"));
}

/// The joint experiment cuts each latent at its thresholds, so the levels' frequencies are the
/// latent's marginal interval probabilities; the conditional one draws the response effects
/// given a recorded level, whose mean is the latent regression times the truncated latent's mean.
#[test]
fn simulation_cuts_the_latents_and_conditions_on_recorded_levels() {
    use mantra_engine::frem::{simulate_frem, FremSimulationExperiment};
    let subjects = subjects();
    let (plan, population) = setup(&subjects, false);
    let config = mantra_engine::simulate::SimulationConfig {
        replicates: 4_000,
        with_residual_noise: false,
        ..Default::default()
    };
    let omega = omega();
    let sd = omega[3][3].sqrt();
    let cdf = mantra_reference::likelihood::reference_normal_cdf;
    let joint = simulate_frem(
        &plan,
        &population,
        &config,
        &policy(),
        "hash",
        FremSimulationExperiment::Joint,
    )
    .unwrap();
    let levels: Vec<&str> = joint
        .covariates
        .iter()
        .filter(|c| c.covariate.0 == "SEV")
        .map(|c| c.level.as_deref().unwrap())
        .collect();
    let n = levels.len() as f64;
    for (index, level) in SEVERITY.iter().enumerate() {
        let (lower, upper) = bounds(&TAU_SEV, index);
        let probability = upper.map_or(1.0, |u| cdf(u / sd)) - lower.map_or(0.0, |l| cdf(l / sd));
        let frequency = levels.iter().filter(|l| *l == level).count() as f64 / n;
        let se = (probability * (1.0 - probability) / n).sqrt();
        assert!(
            (frequency - probability).abs() < 4.0 * se,
            "{level}: {frequency} vs {probability}"
        );
    }
    // Subject `b` records only its severity (mild): `E[eta_1 | l <= tau_1]`.
    let conditional = simulate_frem(
        &plan,
        &population,
        &config,
        &policy(),
        "hash",
        FremSimulationExperiment::ConditionalOnRecordedCovariates,
    )
    .unwrap();
    let mut etas: std::collections::BTreeMap<usize, f64> = std::collections::BTreeMap::new();
    for record in conditional
        .simulation
        .records
        .iter()
        .filter(|r| r.subject.0 == "b")
    {
        if record.endpoint.as_ref().map(|e| e.0.as_str()) == Some("DV1") {
            etas.insert(
                record.replicate,
                (record.prediction - DOSE) / record.time - R[0],
            );
        }
    }
    let draws: Vec<f64> = etas.into_values().collect();
    let mean = draws.iter().sum::<f64>() / draws.len() as f64;
    let beta = TAU_SEV[0] / sd;
    let phi = |x: f64| exp(-0.5 * x * x) / (2.0 * std::f64::consts::PI).sqrt();
    // `E[l | l <= tau_1] = -sd phi(beta) / Phi(beta)`, and `E[eta_1 | l] = (Omega_1l / Omega_ll) l`.
    let latent_mean = -sd * phi(beta) / cdf(beta);
    let expected = omega[0][3] / omega[3][3] * latent_mean;
    let variance = draws.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / draws.len() as f64;
    let se = (variance / draws.len() as f64).sqrt();
    assert!(
        (mean - expected).abs() < 4.0 * se,
        "{mean} vs {expected} (se {se})"
    );
}
