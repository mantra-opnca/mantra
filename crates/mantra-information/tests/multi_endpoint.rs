//! Issue #46 Stage 2: the information operators weight every record with its own endpoint's
//! error model.
//!
//! The system is a parent -> metabolite chain (`matrix_exponential`, IV bolus into the parent).
//! The parent endpoint is additive-normal (`SIGMA_ADD`) and the metabolite endpoint
//! proportional-normal (`SIGMA_PROP`), so scoring every record with the first endpoint's error
//! model changes the numbers rather than only a sigma value.
//!
//! Oracles are hand-derived. At `eta = 0` the parent amount is `A(t) = D e^{-(K12+KE) t}`, so
//! `dA/dlogK12 = -K12 t A` and `dA/dlogKE = -KE t A`, and the metabolite
//! amount `M` is differentiated in closed form below. The expected-FIM weight is `1/sigma^2` for
//! an additive record and `1/(sigma^2 f^2) + 2/f^2` for a proportional one (the variance-dependence
//! term included). With `Omega -> 0` the marginal covariance is diagonal, which makes the
//! residual-log information a per-record count: each included record contributes `2` to the
//! diagonal entry of its own endpoint's `log sigma` and nothing to any other entry.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord};
use mantra_information::{
    conditional_gauss_newton, expected_fim_eta_zero, expected_fim_eta_zero_decomposition,
    expected_information_residual_log_positive, matrix_free_expected_fim_eta_zero,
    MatrixFreeOperator,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_types::math;
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

const K12: f64 = 0.35;
const KE: f64 = 0.25;
const KM: f64 = 0.12;
const DOSE: f64 = 100.0;
const SIGMA_ADD: f64 = 0.6;
const SIGMA_PROP: f64 = 0.15;
const OMEGA: f64 = 0.09;

fn parameter(id: &str, value: f64, role: &str, domain: &str) -> Value {
    // A proportional residual SD is a plain number; the other coordinates are rates.
    let unit = if id == "SIGMA_PROP" { "1" } else { "1/h" };
    json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": role})
}

fn endpoint_parent() -> Value {
    json!({"id": "PARENT", "component": "PK",
           "prediction": {"compartment": {"id": "Parent"}},
           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}})
}

fn endpoint_metabolite() -> Value {
    json!({"id": "METABOLITE", "component": "PK",
           "prediction": {"compartment": {"id": "Metabolite"}},
           "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}})
}

fn document(endpoints: Vec<Value>) -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "parent-metabolite-chain",
            "parameters": [
                parameter("K12", K12, "structural", "positive"),
                parameter("KE", KE, "structural", "positive"),
                parameter("KM", KM, "structural", "positive"),
                parameter("SIGMA_ADD", SIGMA_ADD, "residual", "nonnegative"),
                parameter("SIGMA_PROP", SIGMA_PROP, "residual", "nonnegative"),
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
            "endpoints": endpoints
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    })
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn two_endpoint_plan() -> ExecutableModelPlan {
    compile(&document(vec![endpoint_parent(), endpoint_metabolite()]))
}

fn parent_only_plan() -> ExecutableModelPlan {
    compile(&document(vec![endpoint_parent()]))
}

fn metabolite_only_plan() -> ExecutableModelPlan {
    compile(&document(vec![endpoint_metabolite()]))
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

fn dose(subject: &str) -> EventRecord {
    record(
        subject,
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
    )
}

fn observed(subject: &str, row: usize, time: f64, endpoint: &str, value: f64) -> EventRecord {
    record(
        subject,
        row,
        time,
        Some(endpoint),
        EventKind::Observation { value },
    )
}

/// Two subjects; every record state on both endpoints (observed, censored, missing, excluded).
fn records() -> Vec<EventRecord> {
    let mut all = Vec::new();
    for (subject, scale) in [("s1", 1.0), ("s2", 0.8)] {
        all.extend([
            dose(subject),
            observed(subject, 1, 0.5, "PARENT", 78.0 * scale),
            observed(subject, 2, 0.5, "METABOLITE", 9.5 * scale),
            observed(subject, 3, 2.0, "PARENT", 47.0 * scale),
            observed(subject, 4, 2.0, "METABOLITE", 22.0 * scale),
            record(
                subject,
                5,
                4.0,
                Some("PARENT"),
                EventKind::left_censored(30.0),
            ),
            observed(subject, 6, 4.0, "METABOLITE", 25.5 * scale),
            record(
                subject,
                7,
                8.0,
                Some("METABOLITE"),
                EventKind::MissingObservation,
            ),
            observed(subject, 8, 8.0, "PARENT", 12.5 * scale),
            record(
                subject,
                9,
                12.0,
                Some("PARENT"),
                EventKind::ExcludedObservation {
                    value: Some(99.0),
                    reason: "sample mix-up".into(),
                },
            ),
            observed(subject, 10, 12.0, "METABOLITE", 15.0 * scale),
        ]);
    }
    all
}

fn only_endpoint(records: &[EventRecord], endpoint: &str) -> Vec<EventRecord> {
    records
        .iter()
        .filter(|r| r.endpoint.as_ref().is_none_or(|id| id.0 == endpoint))
        .cloned()
        .collect()
}

fn population(records: &[EventRecord]) -> mantra_data::SegmentedPopulation {
    compile_events(records).unwrap()
}

const STEP: f64 = 1e-6;

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn parent_amount(t: f64) -> f64 {
    DOSE * math::exp(-(K12 + KE) * t)
}

/// `M(t) = D K12 / (a - KM) (e^{-KM t} - e^{-a t})`, `a = K12 + KE`, at `eta = 0`.
fn metabolite_amount(k12: f64, ke: f64, km: f64, t: f64) -> f64 {
    let a = k12 + ke;
    DOSE * k12 / (a - km) * (math::exp(-km * t) - math::exp(-a * t))
}

/// Central difference of `f` in `log x`, an independent oracle for a sensitivity.
fn dlog(f: impl Fn(f64) -> f64, x: f64) -> f64 {
    let h: f64 = 1e-5;
    (f(x * math::exp(h)) - f(x * math::exp(-h))) / (2.0 * h)
}

/// Per-included-record fixed-effect sensitivities `[dK12, dKE, dKM]` (log chart) and the error
/// model's expected-FIM weight, by endpoint, at `eta = 0`.
fn hand_fim() -> [[f64; 3]; 3] {
    let mut fim = [[0.0; 3]; 3];
    let mut add = |gradient: [f64; 3], weight: f64| {
        for i in 0..3 {
            for j in 0..3 {
                fim[i][j] += weight * gradient[i] * gradient[j];
            }
        }
    };
    // Parent: observed at 0.5, 2, 8 and censored at 4 (the design approximation keeps its
    // sampling time); the row at 12 is excluded. Both subjects contribute identically at eta=0.
    for t in [0.5, 2.0, 4.0, 8.0] {
        let a = parent_amount(t);
        add(
            [-K12 * t * a, -KE * t * a, 0.0],
            1.0 / (SIGMA_ADD * SIGMA_ADD),
        );
    }
    // Metabolite: observed at 0.5, 2, 4, 12; the row at 8 is missing.
    for t in [0.5, 2.0, 4.0, 12.0] {
        let f = metabolite_amount(K12, KE, KM, t);
        let g = [
            dlog(|x| metabolite_amount(x, KE, KM, t), K12),
            dlog(|x| metabolite_amount(K12, x, KM, t), KE),
            dlog(|x| metabolite_amount(K12, KE, x, t), KM),
        ];
        let variance = SIGMA_PROP * SIGMA_PROP * f * f;
        let derivative = 2.0 * SIGMA_PROP * SIGMA_PROP * f;
        let weight = 1.0 / variance + 0.5 * (derivative / variance).powi(2);
        add(g, weight);
    }
    // Two identical subjects.
    for row in &mut fim {
        for cell in row.iter_mut() {
            *cell *= 2.0;
        }
    }
    fim
}

fn assert_matrix_close(actual: &[Vec<f64>], expected: &[[f64; 3]; 3], relative: f64, what: &str) {
    for i in 0..3 {
        for j in 0..3 {
            let scale = expected[i][i]
                .abs()
                .max(expected[j][j].abs())
                .sqrt()
                .max(1.0);
            let difference = (actual[i][j] - expected[i][j]).abs();
            assert!(
                difference <= relative * scale * scale,
                "{what}[{i}][{j}]: {} vs hand-derived {} (difference {difference:e})",
                actual[i][j],
                expected[i][j]
            );
        }
    }
}

/// Two subjects with identical sampling and a tiny random effect: `eta_hat ~ 0` and `J Omega J^T`
/// vanishes against `R`.
fn tiny_omega(plan: &ExecutableModelPlan) -> ExecutableModelPlan {
    plan.with_omega(&[vec![1e-12]]).unwrap()
}

#[test]
fn expected_fim_at_eta_zero_matches_the_hand_derived_per_endpoint_weights() {
    let plan = two_endpoint_plan();
    let pop = population(&records());
    let information = expected_fim_eta_zero(&plan, &pop, STEP, solver()).unwrap();
    assert_matrix_close(&information.values, &hand_fim(), 1e-6, "FIM");
    assert_eq!(
        information.observation_model,
        "per_endpoint: PARENT=continuous_additive_normal, \
         METABOLITE=continuous_proportional_normal"
    );
}

#[test]
fn expected_fim_factorizes_into_endpoint_filtered_single_endpoint_fims() {
    let all = records();
    let multi = expected_fim_eta_zero(&two_endpoint_plan(), &population(&all), STEP, solver())
        .unwrap()
        .values;
    let parent = expected_fim_eta_zero(
        &parent_only_plan(),
        &population(&only_endpoint(&all, "PARENT")),
        STEP,
        solver(),
    )
    .unwrap()
    .values;
    let metabolite = expected_fim_eta_zero(
        &metabolite_only_plan(),
        &population(&only_endpoint(&all, "METABOLITE")),
        STEP,
        solver(),
    )
    .unwrap()
    .values;
    for i in 0..3 {
        for j in 0..3 {
            let sum = parent[i][j] + metabolite[i][j];
            assert!(
                (multi[i][j] - sum).abs() <= 1e-10 * (1.0 + sum.abs()),
                "FIM[{i}][{j}]: multi {} vs endpoint sum {sum}",
                multi[i][j]
            );
        }
    }
    // The additive parent never informs KM (it does not read the metabolite), and the
    // two endpoints inform K12/KE with different weights, so the decomposition is not degenerate.
    assert_eq!(parent[2][2], 0.0);
    assert!(metabolite[2][2] > 0.0);
}

#[test]
fn record_attribution_names_the_endpoint_and_keeps_every_state() {
    let all = records();
    let decomposition = expected_fim_eta_zero_decomposition(
        &two_endpoint_plan(),
        &population(&all),
        STEP,
        solver(),
    )
    .unwrap();
    let observation_rows = all.iter().filter(|r| r.endpoint.is_some()).count();
    let attributed: Vec<_> = decomposition
        .records
        .iter()
        .filter(|record| record.endpoint.is_some())
        .collect();
    assert_eq!(attributed.len(), observation_rows);
    // Missing and excluded rows keep their own endpoint and an explicit zero contribution.
    for record in &attributed {
        let source = all
            .iter()
            .find(|r| r.subject == record.subject && r.source_row == record.source_row)
            .unwrap();
        assert_eq!(
            record.endpoint.as_deref(),
            source.endpoint.as_ref().map(|id| id.0.as_str())
        );
        if !record.included {
            assert!(record.values.iter().flatten().all(|&v| v == 0.0));
        }
    }
    // Per-endpoint record traces add up to the population matrix, and the additive parent
    // contributes nothing to the KM diagonal (attribution, not just totals).
    let mut per_endpoint = std::collections::BTreeMap::<String, f64>::new();
    for record in &attributed {
        let trace: f64 = (0..3).map(|i| record.values[i][i]).sum();
        *per_endpoint
            .entry(record.endpoint.clone().unwrap())
            .or_default() += trace;
        if record.endpoint.as_deref() == Some("PARENT") {
            assert_eq!(record.values[2][2], 0.0);
        }
    }
    let total: f64 = (0..3).map(|i| decomposition.information.values[i][i]).sum();
    let summed: f64 = per_endpoint.values().sum();
    assert!((total - summed).abs() <= 1e-9 * total.abs());
    assert!(per_endpoint["PARENT"] > 0.0 && per_endpoint["METABOLITE"] > 0.0);
}

#[test]
fn matrix_free_operator_applies_the_same_per_endpoint_weights_as_the_dense_matrix() {
    let plan = two_endpoint_plan();
    let pop = population(&records());
    let dense = expected_fim_eta_zero(&plan, &pop, STEP, solver())
        .unwrap()
        .values;
    let operator = matrix_free_expected_fim_eta_zero(&plan, &pop, solver()).unwrap();
    for j in 0..3 {
        let mut unit = vec![0.0; 3];
        unit[j] = 1.0;
        let column = operator.apply(&unit).unwrap();
        for i in 0..3 {
            assert!(
                (column[i] - dense[i][j]).abs() <= 1e-6 * (1.0 + dense[i][j].abs()),
                "matrix-free column {j} row {i}: {} vs dense {}",
                column[i],
                dense[i][j]
            );
        }
    }
}

#[test]
fn conditional_gauss_newton_uses_each_records_own_weight() {
    // With a tiny Omega the conditional mode is eta = 0, so the conditional Gauss-Newton matrix
    // equals the eta=0 expected FIM of the same plan.
    let plan = tiny_omega(&two_endpoint_plan());
    let pop = population(&records());
    let policy = RuntimePolicy::default();
    let conditional = conditional_gauss_newton(&plan, &pop, &policy, STEP)
        .unwrap()
        .values;
    assert_matrix_close(&conditional, &hand_fim(), 1e-5, "conditional Gauss-Newton");
}

#[test]
#[allow(clippy::needless_range_loop)]
fn residual_information_is_a_per_record_count_on_the_owning_endpoints_coordinate() {
    // Omega -> 0: V = R is diagonal, so the residual-log information is 0.5 (dR/dlog sigma / R)^2
    // per included record, on its own endpoint's coordinate only and exactly zero elsewhere.
    // The operator's R is 1/fisher_weight. For the additive parent that is sigma^2, giving 2 per
    // record. For the proportional metabolite it is sigma^2 f^2 / (1 + 2 sigma^2) (the weight
    // carries the variance-dependence term), so dlogR/dlogsigma = 2/(1 + 2 sigma^2) and each
    // record contributes 2/(1 + 2 sigma^2)^2. Existing single-endpoint behavior, unchanged here.
    // Parent: 3 observed + 1 censored per subject; metabolite: 4 observed per subject; 2 subjects.
    let plan = tiny_omega(&two_endpoint_plan());
    let pop = population(&records());
    let policy = RuntimePolicy::default();
    let information =
        expected_information_residual_log_positive(&plan, &pop, &policy, 1e-5).unwrap();
    assert_eq!(information.parameters, ["SIGMA_ADD", "SIGMA_PROP"]);
    let per_proportional = 2.0 / (1.0 + 2.0 * SIGMA_PROP * SIGMA_PROP).powi(2);
    let expected = [[2.0 * 4.0 * 2.0, 0.0], [0.0, per_proportional * 4.0 * 2.0]];
    for i in 0..2 {
        for j in 0..2 {
            assert!(
                (information.values[i][j] - expected[i][j]).abs() <= 1e-4,
                "residual information [{i}][{j}] = {} (expected {})",
                information.values[i][j],
                expected[i][j]
            );
        }
    }
}

#[test]
fn a_wrong_first_endpoint_error_model_would_change_the_result() {
    // Guard against a vacuous oracle: the metabolite records carry a very different weight
    // than the additive one would give them.
    let f = metabolite_amount(K12, KE, KM, 2.0);
    let proportional = 1.0 / (SIGMA_PROP * SIGMA_PROP * f * f) + 2.0 / (f * f);
    let additive = 1.0 / (SIGMA_ADD * SIGMA_ADD);
    assert!((proportional / additive - 1.0).abs() > 0.1);
}
