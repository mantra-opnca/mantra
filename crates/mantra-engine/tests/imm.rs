//! Issue #293, `mantra imm` (`docs/segmented-iov.md` section 10): the sequential interacting
//! multiple-model filter over a frozen support.
//!
//! - **The restart is exact.** With one support point nothing mixes, so the filter's summed
//!   predictive log densities are the subject's own log-likelihood at that point: an interval that
//!   restarts from the carried amounts reproduces the uninterrupted solution, an infusion running
//!   across an update and a recorded lag pending at one included, for bolus, infusion and oral
//!   dosing, at both update grids.
//! - **No jump is the multiple-model filter.** Its final probabilities are the posterior over the
//!   support from the whole record, and its log score the log of the mixture likelihood.
//! - **Mixing.** With two points and a jump, one update by hand: the mixed start, the predictive
//!   density and the filtered probabilities.
//! - **Thread-invariant**, bit for bit, and what it cannot carry refused by name.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::imm::{
    run_imm, ImmRequest, ImmSupport, Transition, UpdateGrid, IMM_REQUEST_SCHEMA,
};
use mantra_engine::observation_nll_at_eta;
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use serde_json::{json, Value};

fn plan(oral: bool) -> ExecutableModelPlan {
    let routes = if oral {
        json!({"extravascular": {"absorption_rate": "KA_i"}})
    } else {
        json!({"iv": {}})
    };
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "imm-test",
            "parameters": [
                {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "KA", "value": 1.2, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": 0.4, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V"],
                                "covariance": [[0.09, 0.0], [0.0, 0.04]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}},
                {"id": "KA_i", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "KA"}}
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "clearance": "CL_i",
                            "volume": "V_i", "routes": routes}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// Per subject: a bolus at 0, an infusion from 12 to 16 sampled during it, a dose at 24 with a
/// recorded lag of 2 sampled at 25 (the lag still pending) and after, and a last sample at 36.
fn population(oral: bool, subjects: usize) -> SegmentedPopulation {
    let administration = if oral { "extravascular" } else { "iv" };
    let mut records = Vec::new();
    let mut row = 0;
    for s in 0..subjects {
        let subject = format!("s{s}");
        let shift = 0.3 * s as f64;
        let mut push = |time: f64, order: i32, record: Value| {
            let mut record = record;
            record["subject"] = json!(subject);
            record["time"] = json!(time);
            record["order"] = json!(order);
            record["source_row"] = json!(row);
            row += 1;
            records.push(record);
        };
        push(
            0.0,
            0,
            json!({"kind": "dose", "administration": administration, "amount": 100.0}),
        );
        for (t, y) in [(1.0, 4.4), (6.0, 1.6)] {
            push(t, 1, json!({"kind": "observation", "value": y + shift}));
        }
        if oral {
            push(
                12.0,
                0,
                json!({"kind": "dose", "administration": administration, "amount": 80.0}),
            );
        } else {
            push(
                12.0,
                0,
                json!({"kind": "dose", "administration": administration, "amount": 80.0,
                                 "duration": 4.0}),
            );
        }
        for (t, y) in [(13.0, 1.9), (14.5, 2.6), (18.0, 2.3)] {
            push(t, 1, json!({"kind": "observation", "value": y + shift}));
        }
        push(
            24.0,
            0,
            json!({"kind": "dose", "administration": administration, "amount": 60.0,
                             "lag": 2.0}),
        );
        for (t, y) in [(25.0, 0.7), (28.0, 2.8), (36.0, 1.1)] {
            push(t, 1, json!({"kind": "observation", "value": y + shift}));
        }
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

fn request(grid: UpdateGrid, p_jump: f64) -> ImmRequest {
    ImmRequest {
        schema_version: IMM_REQUEST_SCHEMA.into(),
        support_digest: "sha256:test".into(),
        update_grid: grid,
        transition: Transition::StayOrJump { p_jump },
    }
}

fn support(points: Vec<Vec<f64>>) -> ImmSupport {
    let n = points.len();
    ImmSupport {
        points,
        weights: (0..n).map(|k| 1.0 + k as f64).collect(),
    }
}

#[test]
fn one_point_restarts_reproduce_the_uninterrupted_likelihood() {
    for oral in [false, true] {
        let plan = plan(oral);
        let population = population(oral, 2);
        for grid in [UpdateGrid::EachObservation, UpdateGrid::EachDoseInterval] {
            let eta = vec![0.2, -0.1];
            let report = run_imm(
                &plan,
                &population,
                &support(vec![eta.clone()]),
                &request(grid, 0.3),
                GenericOdeSolverPolicy::default(),
                None,
            )
            .unwrap();
            assert!(
                report.failed_subjects.is_empty(),
                "{:?}",
                report.failed_subjects
            );
            for (subject, filtered) in population.subjects.iter().zip(&report.subjects) {
                let whole =
                    observation_nll_at_eta(&plan, subject, &eta, GenericOdeSolverPolicy::default())
                        .unwrap();
                let gap = (filtered.log_score + whole).abs();
                assert!(
                    gap < 1e-10 * whole.abs().max(1.0),
                    "oral {oral}, {grid:?}: log score {} against -{whole}",
                    filtered.log_score
                );
                let expected = match grid {
                    UpdateGrid::EachObservation => 8,
                    UpdateGrid::EachDoseInterval => 3,
                };
                assert_eq!(filtered.updates.len(), expected);
            }
        }
    }
}

#[test]
fn no_jump_is_the_multiple_model_posterior() {
    let plan = plan(false);
    let population = population(false, 2);
    let points = vec![vec![0.0, 0.0], vec![0.3, -0.1], vec![-0.4, 0.2]];
    let report = run_imm(
        &plan,
        &population,
        &support(points.clone()),
        &request(UpdateGrid::EachObservation, 0.0),
        GenericOdeSolverPolicy::default(),
        None,
    )
    .unwrap();
    for (subject, filtered) in population.subjects.iter().zip(&report.subjects) {
        let log_w: Vec<f64> = points
            .iter()
            .enumerate()
            .map(|(k, eta)| {
                mantra_types::math::ln((1.0 + k as f64) / 6.0)
                    - observation_nll_at_eta(&plan, subject, eta, GenericOdeSolverPolicy::default())
                        .unwrap()
            })
            .collect();
        let total = mantra_types::math::log_sum_exp(&log_w);
        assert!((filtered.log_score - total).abs() < 1e-10 * total.abs().max(1.0));
        let last = filtered.updates.last().unwrap();
        for (p, w) in last.probabilities.iter().zip(&log_w) {
            assert!((p - mantra_types::math::exp(w - total)).abs() < 1e-12);
        }
    }
}

#[test]
fn a_jump_mixes_the_points_amounts_before_the_next_interval() {
    // Two points, two IV boluses; the second update by hand from the first update's report.
    let plan = plan(false);
    let population = population(false, 1);
    let points = vec![vec![0.0, 0.0], vec![0.5, 0.0]];
    let p_jump = 0.2;
    let report = run_imm(
        &plan,
        &population,
        &support(points.clone()),
        &request(UpdateGrid::EachObservation, p_jump),
        GenericOdeSolverPolicy::default(),
        None,
    )
    .unwrap();
    let updates = &report.subjects[0].updates;
    let mu = &updates[0].probabilities;
    let c = [
        (1.0 - p_jump) * mu[0] + p_jump * mu[1],
        p_jump * mu[0] + (1.0 - p_jump) * mu[1],
    ];
    // Each point's amount at t = 1 after the bolus of 100 at 0, and the mixed start of point j.
    let amount = |k: usize| {
        100.0 * mantra_types::math::exp(-4.0 * mantra_types::math::exp(points[k][0]) / 20.0)
    };
    let x = [amount(0), amount(1)];
    let start = |j: usize| {
        let to_j = |l: usize| if l == j { 1.0 - p_jump } else { p_jump };
        (to_j(0) * mu[0] * x[0] + to_j(1) * mu[1] * x[1]) / c[j]
    };
    // The second update scores y(6) = 1.6 from the mixed start under each point's rate.
    let likelihood = |j: usize| {
        let k = 4.0 * mantra_types::math::exp(points[j][0]) / 20.0;
        let prediction = start(j) * mantra_types::math::exp(-k * 5.0) / 20.0;
        let r = 1.6 - prediction;
        mantra_types::math::exp(-0.5 * r * r / 0.16) / (2.0 * std::f64::consts::PI * 0.16).sqrt()
    };
    let total = c[0] * likelihood(0) + c[1] * likelihood(1);
    assert!((updates[1].log_predictive_density - mantra_types::math::ln(total)).abs() < 1e-12);
    for (j, (p, c_j)) in updates[1].probabilities.iter().zip(c).enumerate() {
        assert!((p - c_j * likelihood(j) / total).abs() < 1e-12);
    }
}

#[test]
fn the_report_is_the_same_bits_at_any_thread_count() {
    let plan = plan(false);
    let population = population(false, 5);
    let points = vec![
        vec![0.0, 0.0],
        vec![0.3, -0.1],
        vec![-0.4, 0.2],
        vec![0.1, 0.3],
    ];
    let run = |threads: usize| {
        serde_json::to_string(
            &run_imm(
                &plan,
                &population,
                &support(points.clone()),
                &request(UpdateGrid::EachObservation, 0.1),
                GenericOdeSolverPolicy::default(),
                Some(threads),
            )
            .unwrap(),
        )
        .unwrap()
    };
    let one = run(1);
    for threads in [2, 7] {
        assert_eq!(one, run(threads));
    }
}

#[test]
fn what_the_filter_cannot_carry_is_refused_by_name() {
    // An absorption dose history is not a vector of amounts.
    let transit = load_model_package(
        &std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/one_compartment_transit_fixed_n.model.json"
        ))
        .unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap();
    let population = population(false, 1);
    let report = run_imm(
        &transit,
        &population,
        &support(vec![vec![0.0, 0.0, 0.0]]),
        &request(UpdateGrid::EachObservation, 0.1),
        GenericOdeSolverPolicy::default(),
        None,
    )
    .unwrap();
    assert_eq!(report.failed_subjects.len(), 1);
    assert!(
        report.failed_subjects[0]
            .reason
            .contains("absorption dose history"),
        "{}",
        report.failed_subjects[0].reason
    );
    // A transition matrix that is not row-stochastic, and a support of the wrong width.
    let plan = plan(false);
    let mut bad = request(UpdateGrid::EachObservation, 0.0);
    bad.transition = Transition::Matrix {
        rows: vec![vec![0.5, 0.4], vec![0.0, 1.0]],
    };
    let error = run_imm(
        &plan,
        &population,
        &support(vec![vec![0.0, 0.0]; 2]),
        &bad,
        GenericOdeSolverPolicy::default(),
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("not a probability vector"), "{error}");
    let error = run_imm(
        &plan,
        &population,
        &support(vec![vec![0.0]]),
        &request(UpdateGrid::EachObservation, 0.0),
        GenericOdeSolverPolicy::default(),
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("2 random effects per point"), "{error}");
}
