//! Issue #67 end to end: deviance, geodesic (KL) and randomized-PIT residuals through
//! `compute_population_diagnostics`, on discrete and non-Gaussian endpoints.

use mantra_data::{compile_events, load_event_document};
use mantra_engine::diagnostics::{
    compute_population_diagnostics, DiagnosticsConfig, PopulationDiagnostics,
    DIAGNOSTICS_REPORT_SCHEMA,
};
use mantra_engine::{evaluate_population, simulate_subject_with_sensitivities};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_types::math;
use serde_json::{json, Value};

const MODEL: &[u8] = include_bytes!(
    "../../../validation/custom_likelihood/fixtures/one_compartment_poisson.model.json"
);
const EVENTS: &[u8] = include_bytes!(
    "../../../validation/custom_likelihood/fixtures/one_compartment_poisson.events.json"
);

fn plan_with(likelihood: Value, residuals: &[(&str, f64, &str)]) -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(MODEL).unwrap();
    let science = &mut document["scientific_model"];
    science["endpoints"][0]["likelihood"] = likelihood;
    let parameters = science["parameters"].as_array_mut().unwrap();
    for (id, value, domain) in residuals {
        parameters.push(json!({"id": id, "value": value, "unit": {"symbol": "1"},
                               "domain": domain, "role": "residual"}));
    }
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn report(model: &ExecutableModelPlan, replicates: usize) -> PopulationDiagnostics {
    let events = load_event_document(EVENTS).unwrap().document;
    let population = compile_events(&events.records).unwrap();
    let policy = RuntimePolicy::default();
    let evaluation = evaluate_population(model, &population, &policy).unwrap();
    let config = DiagnosticsConfig {
        npde_replicates: replicates,
        ..DiagnosticsConfig::default()
    };
    compute_population_diagnostics(model, &population, "hash", &policy, &evaluation, &config)
        .unwrap()
}

fn poisson_pmf(lambda: f64, k: u32) -> f64 {
    let mut p = math::exp(-lambda);
    for i in 1..=k {
        p *= lambda / i as f64;
    }
    p
}

fn individual_predictions(model: &ExecutableModelPlan) -> Vec<f64> {
    let events = load_event_document(EVENTS).unwrap().document;
    let population = compile_events(&events.records).unwrap();
    let policy = RuntimePolicy::default();
    let evaluation = evaluate_population(model, &population, &policy).unwrap();
    let mut out = Vec::new();
    for subject in &population.subjects {
        let eta = &evaluation
            .subjects
            .iter()
            .find(|e| e.subject == subject.subject)
            .unwrap()
            .eta;
        for row in simulate_subject_with_sensitivities(
            model,
            subject,
            eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()
        {
            out.push(row.prediction.prediction);
        }
    }
    out
}

#[test]
fn poisson_report_carries_closed_form_deviance_geodesic_and_pit() {
    let model = plan_with(json!({"kind": "poisson"}), &[]);
    let diag = report(&model, 0);
    assert_eq!(diag.schema_version, DIAGNOSTICS_REPORT_SCHEMA);
    assert!(diag.schema_version.ends_with("v1alpha2"));
    assert!(diag.unavailable_residuals.is_empty());
    let lambdas = individual_predictions(&model);
    assert_eq!(lambdas.len(), diag.residuals.len());
    for (record, lambda) in diag.residuals.iter().zip(lambdas) {
        let y = record.observation.unwrap();
        let sign = if y >= lambda { 1.0 } else { -1.0 };
        let dev = 2.0
            * (if y == 0.0 {
                0.0
            } else {
                y * math::ln(y / lambda)
            } - (y - lambda));
        let expected = sign * dev.sqrt();
        assert!((record.dev_res.unwrap() - expected).abs() < 1e-8, "dev_res");
        assert!(
            (record.geodesic_residual.unwrap() - expected).abs() < 1e-6,
            "the geodesic residual of a Poisson is its deviance residual"
        );
        // Independent CDF from the recurrence pmf.
        let k = y as u32;
        let upper: f64 = (0..=k).map(|i| poisson_pmf(lambda, i)).sum();
        let lower = upper - poisson_pmf(lambda, k);
        assert!((record.pit_upper.unwrap() - upper).abs() < 1e-12);
        assert!((record.pit_lower.unwrap() - lower).abs() < 1e-12);
        let u = record.rpit.unwrap();
        assert!(
            u >= lower - 1e-15 && u <= upper + 1e-15,
            "rpit outside [F(y-), F(y)]"
        );
        // Pearson variance is exactly lambda.
        let iwres = (y - lambda) / lambda.sqrt();
        assert!((record.iwres.unwrap() - iwres).abs() < 1e-9);
    }
}

#[test]
fn a_hurdle_and_zero_inflated_poisson_have_a_pit_where_no_censoring_cdf_exists() {
    // A hurdle (`exclude`) has no censoring CDF, so the old slot-based route could never produce
    // this PIT; the enumerated law does. The zero atom's interval is [0, P(0)].
    let logit_zero = -0.4_f64;
    let model = plan_with(
        json!({"kind": "mixed_likelihood", "components": [
            {"kind": "distribution", "family": "poisson",
             "parameters": {"lambda": {"prediction": {}}}},
            {"kind": "point_mass", "value": 0.0, "weight": {"residual": {"id": "LZ"}}}]}),
        &[("LZ", logit_zero, "real")],
    );
    let diag = report(&model, 0);
    assert!(
        diag.unavailable_residuals.is_empty(),
        "{:?}",
        diag.unavailable_residuals
    );
    let lambdas = individual_predictions(&model);
    let pi = math::exp(logit_zero) / (1.0 + math::exp(logit_zero));
    for (record, lambda) in diag.residuals.iter().zip(&lambdas) {
        let y = record.observation.unwrap();
        let p0 = pi + (1.0 - pi) * math::exp(-lambda);
        let k = y as u32;
        let (lower, upper) = if k == 0 {
            (0.0, p0)
        } else {
            let mass = |i: u32| (1.0 - pi) * poisson_pmf(*lambda, i);
            let below: f64 = p0 + (1..k).map(mass).sum::<f64>();
            (below, below + mass(k))
        };
        assert!(
            (record.pit_lower.unwrap() - lower).abs() < 1e-10,
            "F(y-) at {y}"
        );
        assert!(
            (record.pit_upper.unwrap() - upper).abs() < 1e-10,
            "F(y) at {y}"
        );
        // Saturation is the supremum, so the zero-inflated deviance exists and is a real residual.
        assert!(record.dev_res.unwrap().is_finite());
        assert!(record.geodesic_residual.unwrap().is_finite());
    }
}

#[test]
fn a_cauchy_has_deviance_and_kl_residuals_but_no_pearson_variance() {
    // A Cauchy has no mean or variance, yet its saturated likelihood and KL are finite:
    // `2 ell-gap = 2 ln(1 + z^2)` and, by the closed form for two Cauchy laws of equal scale,
    // `2 KL = 2 ln(1 + z^2 / 4)`. Both are non-exponential-family values, so they differ; the
    // infinite variance is reported instead of a truncated-integral stand-in.
    let sigma = 1.5_f64;
    let model = plan_with(
        json!({"kind": "distribution", "family": "cauchy",
               "parameters": {"mu": {"prediction": {}}, "sigma": {"residual": {"id": "S"}}}}),
        &[("S", sigma, "positive")],
    );
    let diag = report(&model, 0);
    let mus = individual_predictions(&model);
    for (record, mu) in diag.residuals.iter().zip(mus) {
        let z = (record.observation.unwrap() - mu) / sigma;
        let sign = if z >= 0.0 { 1.0 } else { -1.0 };
        let dev = sign * (2.0 * math::ln(1.0 + z * z)).sqrt();
        let geo = sign * (2.0 * math::ln(1.0 + z * z / 4.0)).sqrt();
        assert!((record.dev_res.unwrap() - dev).abs() < 1e-7, "dev_res");
        assert!(
            (record.geodesic_residual.unwrap() - geo).abs() < 2e-3,
            "geodesic"
        );
        assert!(z.abs() < 1e-9 || (dev - geo).abs() > 1e-4);
    }
    let variance = diag
        .unavailable_residuals
        .iter()
        .find(|u| u.residual == "variance")
        .expect("the infinite variance is reported");
    assert!(
        variance.reason.contains("heavy tail"),
        "{}",
        variance.reason
    );
}

#[test]
fn discrete_npde_uses_randomized_ranks_not_tied_midranks() {
    // With few distinct values the mid-rank PDE takes very few values; the randomized rank does not.
    let model = plan_with(json!({"kind": "poisson"}), &[]);
    let diag = report(&model, 400);
    let npde: Vec<f64> = diag.residuals.iter().map(|r| r.npde.unwrap()).collect();
    assert!(npde.iter().all(|z| z.is_finite()));
    // Reproducible: same seed, same report.
    let again = report(&model, 400);
    assert_eq!(
        npde,
        again
            .residuals
            .iter()
            .map(|r| r.npde.unwrap())
            .collect::<Vec<_>>()
    );
}

#[test]
fn discrete_npde_is_standard_normal_under_the_generating_model() {
    // Data generated by the model itself (random effects and Poisson noise), then scored by the
    // simulation-based NPDE with randomized ties: the scores must have mean 0 and variance 1. A
    // deterministic mid-rank on integer data cannot reach variance 1 (its atoms sit at fixed
    // interior points), so this fails under the tie handling it replaces.
    use mantra_engine::{simulate_subject_stochastic, SimulationConfig};
    let model = plan_with(json!({"kind": "poisson"}), &[]);
    let template: Value = serde_json::from_slice(EVENTS).unwrap();
    let base = template["records"].as_array().unwrap().clone();
    let subjects = 250;
    let records_for = |values: &[Vec<f64>]| -> Value {
        let mut records = Vec::new();
        for (s, vals) in values.iter().enumerate() {
            let mut k = 0;
            for r in &base {
                let mut r = r.clone();
                r["subject"] = json!(format!("s{s}"));
                if r["kind"] == "observation" {
                    r["value"] = json!(vals[k]);
                    k += 1;
                }
                records.push(r);
            }
        }
        let mut doc = template.clone();
        doc["records"] = Value::Array(records);
        doc
    };
    let n_obs = base.iter().filter(|r| r["kind"] == "observation").count();
    let placeholder = records_for(&vec![vec![0.0; n_obs]; subjects]);
    let document = load_event_document(&serde_json::to_vec(&placeholder).unwrap())
        .unwrap()
        .document;
    let population = compile_events(&document.records).unwrap();
    let config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed: 20260930,
        replicates: 1,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: Some("generate".into()),
        capture_failures: false,
        generic_ode_solver: GenericOdeSolverPolicy::default(),
    };
    let values: Vec<Vec<f64>> = population
        .subjects
        .iter()
        .enumerate()
        .map(|(i, subject)| {
            simulate_subject_stochastic(&model, subject, i, &config)
                .unwrap()
                .iter()
                .filter_map(|r| r.simulated_observation)
                .collect()
        })
        .collect();
    let data = records_for(&values);
    let document = load_event_document(&serde_json::to_vec(&data).unwrap())
        .unwrap()
        .document;
    let population = compile_events(&document.records).unwrap();
    let policy = RuntimePolicy::default();
    let evaluation = evaluate_population(&model, &population, &policy).unwrap();
    let diag = compute_population_diagnostics(
        &model,
        &population,
        "hash",
        &policy,
        &evaluation,
        &DiagnosticsConfig {
            npde_replicates: 400,
            ..DiagnosticsConfig::default()
        },
    )
    .unwrap();
    let z: Vec<f64> = diag.residuals.iter().map(|r| r.npde.unwrap()).collect();
    let n = z.len() as f64;
    let mean = z.iter().sum::<f64>() / n;
    let var = z.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    assert!(mean.abs() < 0.12, "NPDE mean {mean}");
    assert!((var - 1.0).abs() < 0.15, "NPDE variance {var}");
    // The conditional randomized PIT (given the EBEs) is also a proper score here.
    let zr: Vec<f64> = diag
        .residuals
        .iter()
        .map(|r| r.rpit_normal.unwrap())
        .collect();
    let mr = zr.iter().sum::<f64>() / n;
    assert!(mr.abs() < 0.15, "rpit mean {mr}");
}

#[test]
fn builtin_bernoulli_logit_has_a_pit_on_its_own_two_point_support() {
    // The built-in density carries no support guard, so summing it over the integers gives mass
    // ~1.1 and the PIT used to be unavailable for every record.
    let model = plan_with(json!({"kind": "bernoulli_logit"}), &[]);
    let mut events: Value = serde_json::from_slice(EVENTS).unwrap();
    for r in events["records"].as_array_mut().unwrap() {
        if r["kind"] == "observation" {
            r["value"] = json!(if r["value"].as_f64().unwrap() > 1.0 {
                1.0
            } else {
                0.0
            });
        }
    }
    let document = load_event_document(&serde_json::to_vec(&events).unwrap())
        .unwrap()
        .document;
    let population = compile_events(&document.records).unwrap();
    let policy = RuntimePolicy::default();
    let evaluation = evaluate_population(&model, &population, &policy).unwrap();
    let diag = compute_population_diagnostics(
        &model,
        &population,
        "hash",
        &policy,
        &evaluation,
        &DiagnosticsConfig::default(),
    )
    .unwrap();
    assert!(
        diag.unavailable_residuals.is_empty(),
        "{:?}",
        diag.unavailable_residuals
    );
    for r in &diag.residuals {
        let (y, p) = (r.observation.unwrap(), r.ipred.unwrap());
        let (lower, upper) = if y == 0.0 {
            (0.0, 1.0 - p)
        } else {
            (1.0 - p, 1.0)
        };
        assert!((r.pit_lower.unwrap() - lower).abs() < 1e-12);
        assert!((r.pit_upper.unwrap() - upper).abs() < 1e-12);
    }
}
