//! Issue #46 Stage 2: every population optimizer and the uncertainty report run on a two-endpoint
//! model and estimate each endpoint's own error-model parameter.
//!
//! The data are simulated (independently of the fit) from a parent -> metabolite chain whose
//! parent endpoint is additive-normal and metabolite endpoint proportional-normal. The fit starts
//! from a perturbed point; a fit that scored every record with the first endpoint's error model
//! could not move `SIGMA_PROP` toward its truth, because no record would depend on it.

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::{simulate_subject_stochastic, SimulationConfig};
use mantra_fit::{estimate_parameter_uncertainty, ParameterUncertaintyRequest};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_types::math;
use mantra_types::{SemanticId, SubjectId};
use serde_json::json;

const TRUTH: [(&str, f64); 5] = [
    ("K12", 0.35),
    ("KE", 0.25),
    ("KM", 0.12),
    ("SIGMA_ADD", 3.0),
    ("SIGMA_PROP", 0.15),
];
const OMEGA: f64 = 0.09;
const DOSE: f64 = 100.0;
const SUBJECTS: usize = 16;
const TIMES: [f64; 6] = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0];

fn value_of(start: &[(&str, f64)], id: &str) -> f64 {
    start.iter().find(|(name, _)| *name == id).unwrap().1
}

fn plan_at(start: &[(&str, f64)]) -> ExecutableModelPlan {
    package_at(start).compile().unwrap()
}

fn package_at(start: &[(&str, f64)]) -> ModelPackage {
    let parameter = |id: &str, role: &str, domain: &str| {
        // A proportional residual SD is a plain number; the other coordinates are rates.
        let unit = if id == "SIGMA_PROP" { "1" } else { "1/h" };
        json!({"id": id, "value": value_of(start, id), "unit": {"symbol": unit},
               "domain": domain, "role": role})
    };
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "parent-metabolite-chain",
            "parameters": [
                parameter("K12", "structural", "positive"),
                parameter("KE", "structural", "positive"),
                parameter("KM", "structural", "positive"),
                parameter("SIGMA_ADD", "residual", "nonnegative"),
                parameter("SIGMA_PROP", "residual", "nonnegative"),
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_KE"], "covariance": [[OMEGA]]}
            ],
            "individual_parameters": [
                {"id": "k12", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "K12"}},
                {"id": "ke", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "KE"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KE"}}]}},
                {"id": "km", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "KM"}}
            ],
            "components": [{
                "kind": "matrix_exponential",
                "id": "PK",
                "compartments": ["Parent", "Metabolite"],
                "transfers": [{"from": "Parent", "to": "Metabolite", "rate": "k12"}],
                "eliminations": [
                    {"compartment": "Parent", "rate": "ke"},
                    {"compartment": "Metabolite", "rate": "km"}
                ],
                "dose_compartment": "Parent"
            }],
            "endpoints": [
                {"id": "PARENT", "component": "PK",
                 "prediction": {"compartment": {"id": "Parent"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}},
                {"id": "METABOLITE", "component": "PK",
                 "prediction": {"compartment": {"id": "Metabolite"}},
                 "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
            ]
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
}

fn record(
    subject: &str,
    row: usize,
    time: f64,
    endpoint: Option<&str>,
    event: EventKind,
) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: endpoint.map(|id| SemanticId(id.into())),
        subject: SubjectId(subject.into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

/// Simulated cohort: the truth plan generates every observation, endpoint by endpoint.
fn simulated_population() -> SegmentedPopulation {
    let truth = plan_at(&TRUTH);
    let mut records = Vec::new();
    for index in 0..SUBJECTS {
        let subject = format!("s{index:02}");
        let mut template = vec![record(
            &subject,
            0,
            0.0,
            None,
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(DOSE),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        )];
        for (slot, &time) in TIMES.iter().enumerate() {
            for (offset, endpoint) in ["PARENT", "METABOLITE"].into_iter().enumerate() {
                template.push(record(
                    &subject,
                    1 + 2 * slot + offset,
                    time,
                    Some(endpoint),
                    EventKind::Observation { value: 0.0 },
                ));
            }
        }
        let population = compile_events(&template).unwrap();
        let config = SimulationConfig {
            seed: 20260920,
            ..SimulationConfig::default()
        };
        let simulated =
            simulate_subject_stochastic(&truth, &population.subjects[0], index, &config).unwrap();
        for row in simulated {
            if let Some(value) = row.simulated_observation {
                let target = template
                    .iter_mut()
                    .find(|record| record.source_row == row.source_row)
                    .unwrap();
                target.event = EventKind::Observation { value };
            }
        }
        records.extend(template);
    }
    compile_events(&records).unwrap()
}

fn fitted_value(result: &FitResult, id: &str) -> f64 {
    result
        .model
        .parameters
        .iter()
        .find(|parameter| parameter.id.0 == id)
        .unwrap()
        .value
}

fn perturbed() -> ExecutableModelPlan {
    plan_at(&[
        ("K12", 0.35 * 1.25),
        ("KE", 0.25 * 0.8),
        ("KM", 0.12 * 1.3),
        ("SIGMA_ADD", 3.0 * 1.6),
        ("SIGMA_PROP", 0.15 * 0.6),
    ])
}

fn fit(optimizer: OptimizerKind) -> FitResult {
    let config = mantra_fit::global_search::polished_probe_config(
        optimizer,
        &perturbed(),
        &FitConfig {
            max_iterations: 25,
            ..FitConfig::default()
        },
    );
    fit_with_optimizer(
        optimizer,
        &perturbed(),
        &simulated_population(),
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap_or_else(|error| panic!("{optimizer:?} must run on two endpoints: {error}"))
}

fn assert_estimates_each_endpoints_own_sigma(optimizer: OptimizerKind) {
    let result = fit(optimizer);
    let first = result.iterations.first().unwrap().objective;
    assert!(
        result.objective.is_finite() && result.objective < first,
        "{optimizer:?}: objective {} did not improve on {first}",
        result.objective
    );
    // Each endpoint's error parameter moves toward its own truth; a fit that read the first
    // endpoint's error model for every record has no gradient on SIGMA_PROP at all.
    for (id, start) in [("SIGMA_ADD", 3.0 * 1.6), ("SIGMA_PROP", 0.15 * 0.6)] {
        let truth = value_of(&TRUTH, id);
        let fitted = fitted_value(&result, id);
        assert!(
            math::ln(fitted / truth).abs() < math::ln(start / truth).abs(),
            "{optimizer:?}: {id} fitted {fitted} is no closer to {truth} than the start {start}"
        );
    }
}

#[test]
fn every_optimizer_estimates_both_endpoints_error_models() {
    for optimizer in OptimizerKind::ALL {
        // The first-order recovery step optimizes another objective and returns a stage
        // result, not a marginal fit (issue #305; `tests/first_order_recovery.rs`).
        if !optimizer.fits_marginal_objective() {
            continue;
        }
        // A penalized fit needs coefficients to penalize (issue #368): `tests/group_lasso_catalog.rs`.
        if optimizer.is_penalized() {
            continue;
        }
        assert_estimates_each_endpoints_own_sigma(optimizer);
    }
}

#[test]
fn rtr_recovers_the_simulation_truth_for_both_endpoints() {
    let result = fit(OptimizerKind::Rtr);
    for (id, truth) in TRUTH {
        let fitted = fitted_value(&result, id);
        // 16 subjects x 6 times x 2 endpoints: structural and error parameters land within 25%.
        assert!(
            math::ln(fitted / truth).abs() < 0.25,
            "RTR {id}: fitted {fitted} vs simulation truth {truth}"
        );
    }
}

#[test]
fn uncertainty_report_names_the_owning_endpoint_of_each_residual_coordinate() {
    let result = fit(OptimizerKind::Rtr);
    let report = estimate_parameter_uncertainty(
        &package_at(&[
            ("K12", 0.35 * 1.25),
            ("KE", 0.25 * 0.8),
            ("KM", 0.12 * 1.3),
            ("SIGMA_ADD", 3.0 * 1.6),
            ("SIGMA_PROP", 0.15 * 0.6),
        ]),
        &result,
        &simulated_population(),
        &RuntimePolicy::default(),
        &ParameterUncertaintyRequest::default(),
    )
    .unwrap();
    let owner = |id: &str| {
        report
            .parameters
            .iter()
            .find(|descriptor| descriptor.parameter == id)
            .unwrap_or_else(|| panic!("{id} missing from the report"))
            .endpoint
            .clone()
    };
    assert_eq!(owner("SIGMA_ADD").as_deref(), Some("PARENT"));
    assert_eq!(owner("SIGMA_PROP").as_deref(), Some("METABOLITE"));
    assert_eq!(owner("K12"), None, "fixed effects belong to no endpoint");
    // Both residual coordinates carry finite, positive uncertainty of their own.
    for id in ["SIGMA_ADD", "SIGMA_PROP"] {
        let summary = report
            .parameter_summaries
            .iter()
            .find(|summary| summary.descriptor.parameter == id)
            .unwrap();
        let sd = summary
            .natural
            .standard_deviation
            .expect("estimated coordinate");
        assert!(sd.is_finite() && sd > 0.0, "{id}: standard deviation {sd}");
    }
}
