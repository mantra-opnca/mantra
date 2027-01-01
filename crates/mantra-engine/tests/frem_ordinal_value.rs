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

#[test]
fn a_subject_s_ordinal_record_is_one_modelled_level_or_a_declared_missing_state() {
    use mantra_data::{EventKind, SeriesValue};
    use mantra_engine::frem::subject_frem_binding;
    let (plan, population) = setup(&subjects()[..1], false);
    let subject = population.subjects[0].clone();
    // Subject `a` records severity `severe`: covariate 1 (after WT) at level 2.
    let binding = subject_frem_binding(&plan, &subject).unwrap().unwrap();
    assert_eq!(binding.ordinal, vec![(1, 2)]);
    assert_eq!(binding.observed, vec![0]);
    let sev_record = |subject: &mantra_data::SubjectEvents| {
        subject
            .events
            .iter()
            .position(|r| {
                matches!(&r.event, EventKind::CovariateValue { covariate, .. } if covariate == "SEV")
            })
            .unwrap()
    };
    let with_value = |value: SeriesValue| {
        let mut edited = subject.clone();
        let index = sev_record(&edited);
        if let EventKind::CovariateValue { value: slot, .. } = &mut edited.events[index].event {
            *slot = Some(value);
        }
        subject_frem_binding(&plan, &edited)
            .unwrap_err()
            .to_string()
    };
    let error = with_value(SeriesValue::Level("critical".into()));
    assert!(
        error.contains("subject a's ordinal FREM covariate SEV is critical, which is not one of its modelled levels"),
        "{error}"
    );
    let error = with_value(SeriesValue::Number(2.0));
    assert!(
        error.contains(
            "subject a's ordinal FREM covariate SEV must be a level or a declared missing state"
        ),
        "{error}"
    );
    let mut doubled = subject.clone();
    let copy = doubled.events[sev_record(&doubled)].clone();
    doubled.events.push(copy);
    let error = subject_frem_binding(&plan, &doubled)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "subject a must carry exactly one covariate_value record for FREM covariate SEV"
        ),
        "{error}"
    );
}

/// Two recorded ordinal covariates: the conditional draw accepts `w` where both latents fall in
/// their recorded levels' rectangle, so a subject with no continuous covariate recorded has
/// `E[eta_1 | rectangle] = Omega_1L Omega_LL^-1 E[L | rectangle]`, the truncated bivariate mean
/// computed here by quadrature.
#[test]
fn two_recorded_levels_condition_the_draw_on_their_bivariate_rectangle() {
    use mantra_engine::frem::{simulate_frem, FremSimulationExperiment};
    // Subject `b`: WT missing, severity mild (`l_sev <= tau_1`), grade high (`l_grade > tau`).
    let subjects: Vec<Subject> = subjects().into_iter().filter(|s| s.name == "b").collect();
    let (plan, population) = setup(&subjects, true);
    let config = mantra_engine::simulate::SimulationConfig {
        replicates: 3_000,
        with_residual_noise: false,
        ..Default::default()
    };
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
    for record in &conditional.simulation.records {
        if record.endpoint.as_ref().map(|e| e.0.as_str()) == Some("DV1") {
            etas.insert(
                record.replicate,
                (record.prediction - DOSE) / record.time - R[0],
            );
        }
    }
    let draws: Vec<f64> = etas.into_values().collect();
    assert_eq!(draws.len(), 3_000);
    let n = draws.len() as f64;
    let mean = draws.iter().sum::<f64>() / n;
    let variance = draws.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / n;
    // The truncated bivariate normal's mean, by a midpoint rule over the rectangle.
    let omega = omega();
    let (a, b, d) = (omega[3][3], omega[3][4], omega[4][4]);
    let determinant = a * d - b * b;
    let density =
        |x: f64, y: f64| exp(-0.5 * (d * x * x - 2.0 * b * x * y + a * y * y) / determinant);
    let steps = 1_200;
    let (x0, x1) = (TAU_SEV[0] - 12.0, TAU_SEV[0]);
    let (y0, y1) = (TAU_GRADE, TAU_GRADE + 12.0);
    let (hx, hy) = ((x1 - x0) / steps as f64, (y1 - y0) / steps as f64);
    let (mut mass, mut mx, mut my) = (0.0, 0.0, 0.0);
    for i in 0..steps {
        let x = x0 + (i as f64 + 0.5) * hx;
        for j in 0..steps {
            let y = y0 + (j as f64 + 0.5) * hy;
            let p = density(x, y);
            mass += p;
            mx += p * x;
            my += p * y;
        }
    }
    let latent = [mx / mass, my / mass];
    // `Omega_1L Omega_LL^-1`.
    let gain = [
        (omega[0][3] * d - omega[0][4] * b) / determinant,
        (omega[0][4] * a - omega[0][3] * b) / determinant,
    ];
    let expected = gain[0] * latent[0] + gain[1] * latent[1];
    let se = (variance / n).sqrt();
    assert!(
        (mean - expected).abs() < 4.0 * se,
        "{mean} vs {expected} (se {se})"
    );
    // Conditioning on the second level moves the mean off the one-level answer.
    let sd = a.sqrt();
    let beta = TAU_SEV[0] / sd;
    let phi = |x: f64| exp(-0.5 * x * x) / (2.0 * std::f64::consts::PI).sqrt();
    let one_level = omega[0][3] / a
        * (-sd * phi(beta) / mantra_reference::likelihood::reference_normal_cdf(beta));
    assert!(
        (expected - one_level).abs() > 8.0 * se,
        "{expected} vs {one_level}"
    );
}

/// Without random effects the conditional experiment sits at the mean of the response effects
/// given every recorded covariate, a recorded level included (issue #512): the mean of the draws
/// with random effects on, for subjects with each pattern of recorded covariates, and for two
/// levels alone the truncated bivariate mean by quadrature. Reading the continuous covariates
/// only, the value before, misses both.
#[test]
fn without_random_effects_a_recorded_level_still_moves_the_conditional_mean() {
    use mantra_engine::frem::{simulate_frem, FremSimulationExperiment};
    let (plan, population) = setup(&subjects(), true);
    let etas = |with_random_effects: bool, replicates: usize| {
        let config = mantra_engine::simulate::SimulationConfig {
            replicates,
            with_random_effects,
            with_residual_noise: false,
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
        let mut by_subject: std::collections::BTreeMap<
            String,
            std::collections::BTreeMap<usize, f64>,
        > = Default::default();
        for record in &report.simulation.records {
            if record.endpoint.as_ref().map(|e| e.0.as_str()) == Some("DV1") {
                by_subject
                    .entry(record.subject.0.clone())
                    .or_default()
                    .insert(
                        record.replicate,
                        (record.prediction - DOSE) / record.time - R[0],
                    );
            }
        }
        by_subject
    };
    let noiseless = etas(false, 1);
    let drawn = etas(true, 4_000);
    assert_eq!(noiseless.len(), subjects().len());
    for (subject, value) in &noiseless {
        let draws: Vec<f64> = drawn[subject].values().copied().collect();
        let n = draws.len() as f64;
        let mean = draws.iter().sum::<f64>() / n;
        let se = (draws.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / n / n).sqrt();
        println!(
            "{subject}: noiseless {} mean of draws {mean} (se {se})",
            value[&0]
        );
        assert!(
            (value[&0] - mean).abs() < 4.0 * se,
            "{subject}: {} without random effects, {mean} (se {se}) on average with them",
            value[&0]
        );
    }
    // Subject `b`: WT missing, severity mild, grade high; the quadrature of the test above.
    let omega = omega();
    let (a, b, d) = (omega[3][3], omega[3][4], omega[4][4]);
    let determinant = a * d - b * b;
    let steps = 2_400;
    let h = 12.0 / steps as f64;
    let (mut mass, mut mx, mut my) = (0.0, 0.0, 0.0);
    for i in 0..steps {
        let x = TAU_SEV[0] - 12.0 + (i as f64 + 0.5) * h;
        for j in 0..steps {
            let y = TAU_GRADE + (j as f64 + 0.5) * h;
            let p = exp(-0.5 * (d * x * x - 2.0 * b * x * y + a * y * y) / determinant);
            mass += p;
            mx += p * x;
            my += p * y;
        }
    }
    let expected = ((omega[0][3] * d - omega[0][4] * b) * mx
        + (omega[0][4] * a - omega[0][3] * b) * my)
        / (determinant * mass);
    println!("b: {} by quadrature {expected}", noiseless["b"][&0]);
    assert!(
        (noiseless["b"][&0] - expected).abs() < 1e-5,
        "{} vs {expected}",
        noiseless["b"][&0]
    );
}

/// A recorded level the latent essentially never reaches exhausts the rejection draws: the
/// subject fails by name, counted in the report where failures are captured.
#[test]
fn an_unreachable_recorded_level_fails_the_subject_by_name() {
    use mantra_engine::frem::{simulate_frem, FremSimulationExperiment};
    let subjects: Vec<Subject> = subjects().into_iter().filter(|s| s.name == "a").collect();
    let plan = load_model_package(
        &serde_json::to_vec(&{
            let mut document = model(false);
            // `severe` is now `l_sev > 12`, some ten latent standard deviations out.
            document["scientific_model"]["parameters"][6]["value"] = json!(12.0);
            document
        })
        .unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap();
    let loaded =
        load_event_document(&serde_json::to_vec(&events(&subjects, false)).unwrap()).unwrap();
    let population = compile_event_document(&loaded.document).unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    let config = mantra_engine::simulate::SimulationConfig {
        replicates: 1,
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
    assert!(report.simulation.records.is_empty());
    assert_eq!(report.simulation.failures.len(), 1);
    let failure = &report.simulation.failures[0];
    assert_eq!(failure.subject.0, "a");
    assert!(
        failure
            .message
            .contains("no draw of subject a's random effects reached its recorded ordinal levels"),
        "{}",
        failure.message
    );
    assert_eq!(
        report.simulation.simulation_failure.as_deref(),
        Some("all 1 simulation tasks failed")
    );
}

/// Weighted draws of the response effects carry the rectangle probability exactly where the
/// Laplace term approximates it (issue #308): the importance estimate is the exact density.
#[test]
fn an_importance_estimate_is_the_exact_joint_density() {
    use mantra_engine::conditional_sampler::subject_whitening;
    use mantra_engine::importance_sampling::{
        ImportanceKey, ImportanceProposal, ImportanceSettings, ProposalSampler,
        SubjectImportanceDraws,
    };
    let subjects = subjects();
    let (plan, population) = setup(&subjects, true);
    let policy = RuntimePolicy {
        retain_conditional_covariance: true,
        ..policy()
    };
    let evaluation = evaluate_population(&plan, &population, &policy).unwrap();
    let whitening = subject_whitening(&plan).unwrap();
    let settings = ImportanceSettings {
        draws: 20_000,
        proposal: ImportanceProposal::StudentT {
            degrees_of_freedom: 5.0,
        },
        proposal_scale: 1.0,
    };
    let key = ImportanceKey {
        seed: 308,
        run: "ordinal",
        iteration: 0,
    };
    for ((subject, events), found) in subjects
        .iter()
        .zip(&population.subjects)
        .zip(&evaluation.subjects)
    {
        let bound = bind_subject_covariates(&plan, events).unwrap().unwrap();
        let mut sampler = ProposalSampler::new(
            2,
            found.eta_whitened.as_ref().unwrap(),
            found.conditional_covariance_whitened.as_ref().unwrap(),
            key,
            &settings,
            subject.name,
        )
        .unwrap();
        let mut draws = SubjectImportanceDraws::default();
        let solver = policy.generic_ode_solver;
        sampler.draw(
            &bound,
            events,
            &whitening,
            solver,
            settings.draws,
            &mut draws,
        );
        let estimate = draws.estimate(subject.name).unwrap();
        let (value, exact) = (-estimate.log_likelihood, exact_nll(subject, true));
        assert!(
            (value - exact).abs() < 4.0 * estimate.standard_error,
            "{}: {value} (se {}) against {exact}",
            subject.name,
            estimate.standard_error
        );
    }
}
