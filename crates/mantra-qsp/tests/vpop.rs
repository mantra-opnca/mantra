//! `mantra qsp vpop` (issue #329, slice 4; `docs/qsp-vpop.md`): the weights are the primal
//! minimizer, checked by the simplex's own optimality condition (every VP's gradient
//! `sum_t a_ti e_t / se_t^2 + lambda log(n w_i)` equal), not through the dual the solver uses;
//! weak targets leave the weights uniform; a held-out target moves no weight; a target no
//! weighting reaches is refused by name; a weighting below the declared ESS floor is named
//! `degenerate` with its weights kept; and only accepted VPs carry weight.

use mantra_qsp::cohort::{CandidateStatus, LedgerHeader, LedgerRow, COHORT_LEDGER_SCHEMA};
use mantra_qsp::compile::sha256_hex;
use mantra_qsp::vp::VpOutput;
use mantra_qsp::vpop::{run, VpopRequest, VpopStatus};
use serde_json::json;

/// A ledger of `values.len()` accepted VPs (endpoint `Y` of experiment `e` at time 1 and time 2,
/// the second `2 y + 1`), with two rejected candidates between them.
fn ledger(values: &[f64]) -> Vec<u8> {
    let mut rows = Vec::new();
    for (i, y) in values.iter().enumerate() {
        rows.push(LedgerRow {
            candidate: rows.len(),
            point: vec![*y],
            status: CandidateStatus::Accepted,
            rules: Vec::new(),
            outputs: vec![VpOutput {
                experiment: "e".into(),
                endpoint: "Y".into(),
                times: vec![1.0, 2.0],
                values: vec![*y, 2.0 * y + 1.0],
            }],
        });
        if i == 1 || i == 3 {
            rows.push(LedgerRow {
                candidate: rows.len(),
                point: vec![-1.0],
                status: CandidateStatus::Implausible {
                    rules: vec!["r".into()],
                },
                rules: Vec::new(),
                outputs: Vec::new(),
            });
        }
    }
    let header = LedgerHeader {
        schema_version: COHORT_LEDGER_SCHEMA.into(),
        request_digest: "0".repeat(64),
        model_semantic_hash: "m".into(),
        protocol_digest: "p".into(),
        axes: vec!["Y".into()],
        candidates: rows.len(),
    };
    let mut bytes = serde_json::to_vec(&header).unwrap();
    bytes.push(b'\n');
    for row in rows {
        bytes.extend(serde_json::to_vec(&row).unwrap());
        bytes.push(b'\n');
    }
    bytes
}

const VALUES: [f64; 8] = [0.3, 1.1, 1.9, 2.4, 3.0, 3.8, 4.6, 5.5];

fn request(bytes: &[u8], targets: serde_json::Value, lambda: f64, floor: f64) -> VpopRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-vpop-request/v1alpha1",
        "ledger_sha256": sha256_hex(bytes),
        "targets": targets,
        "regularization": lambda,
        "ess_floor": floor
    }))
    .unwrap()
}

fn calibration_targets() -> serde_json::Value {
    json!([
        {"id": "mean", "experiment": "e", "endpoint": "Y", "time": 1.0, "split": "calibration",
         "statistic": {"kind": "mean", "value": 3.6, "standard_error": 0.05}},
        {"id": "median", "experiment": "e", "endpoint": "Y", "time": 1.0, "split": "calibration",
         "statistic": {"kind": "quantile", "probability": 0.5, "value": 3.5,
                       "probability_standard_error": 0.02}},
        {"id": "high", "experiment": "e", "endpoint": "Y", "time": 1.0, "split": "calibration",
         "statistic": {"kind": "fraction", "lower": 4.0, "value": 0.3, "standard_error": 0.03}}
    ])
}

/// Each calibration target's per-VP term, target and standard error, by hand.
fn terms() -> Vec<(Vec<f64>, f64, f64)> {
    vec![
        (VALUES.to_vec(), 3.6, 0.05),
        (
            VALUES
                .iter()
                .map(|y| f64::from(u8::from(*y <= 3.5)))
                .collect(),
            0.5,
            0.02,
        ),
        (
            VALUES
                .iter()
                .map(|y| f64::from(u8::from(*y >= 4.0)))
                .collect(),
            0.3,
            0.03,
        ),
    ]
}

#[test]
fn the_weights_meet_the_simplex_optimality_condition_of_the_primal() {
    let bytes = ledger(&VALUES);
    let lambda = 0.2;
    let report = run(&bytes, &request(&bytes, calibration_targets(), lambda, 1.0)).unwrap();
    assert_eq!(report.status, VpopStatus::Weighted);
    let w: Vec<f64> = report.weights.iter().map(|v| v.weight).collect();
    // Accepted candidates only, by their ledger index (rejected rows sit at 2 and 5).
    let candidates: Vec<usize> = report.weights.iter().map(|v| v.candidate).collect();
    assert_eq!(candidates, [0, 1, 3, 4, 6, 7, 8, 9]);
    assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-14);
    assert!(w.iter().all(|w| *w > 0.0));
    let n = w.len() as f64;
    let errors: Vec<f64> = terms()
        .iter()
        .map(|(a, b, se)| (a.iter().zip(&w).map(|(a, w)| a * w).sum::<f64>() - b) / (se * se))
        .collect();
    let gradient: Vec<f64> = (0..w.len())
        .map(|i| {
            terms()
                .iter()
                .zip(&errors)
                .map(|((a, _, _), e)| a[i] * e)
                .sum::<f64>()
                + lambda * mantra_types::math::ln(n * w[i])
        })
        .collect();
    let spread = gradient.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - gradient.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(spread < 1e-7, "gradient spread {spread}: {gradient:?}");
    assert!(report.solver.duality_gap.abs() < 1e-9);
    assert!(report.solver.kkt_residual <= 1e-10);
    // The targets are reached to within a fraction of their standard errors.
    for target in &report.targets {
        assert!(target.normalized_residual.abs() < 1.0, "{target:?}");
    }
    let ess = 1.0 / w.iter().map(|w| w * w).sum::<f64>();
    assert_eq!(report.effective_sample_size, ess);
    assert_eq!(report.counts["accepted"], 8);
    assert_eq!(report.counts["implausible"], 2);
}

#[test]
fn weak_targets_leave_the_weights_uniform_and_a_held_out_target_moves_none() {
    let bytes = ledger(&VALUES);
    let weak = json!([
        {"id": "mean", "experiment": "e", "endpoint": "Y", "time": 1.0, "split": "calibration",
         "statistic": {"kind": "mean", "value": 3.6, "standard_error": 1e6}}
    ]);
    let report = run(&bytes, &request(&bytes, weak, 1.0, 1.0)).unwrap();
    for w in &report.weights {
        assert!((w.weight - 0.125).abs() < 1e-12);
    }
    let fitted = run(&bytes, &request(&bytes, calibration_targets(), 0.2, 1.0)).unwrap();
    let mut with_held_out = calibration_targets();
    with_held_out.as_array_mut().unwrap().push(json!(
        {"id": "later", "experiment": "e", "endpoint": "Y", "time": 2.0, "split": "held_out",
         "statistic": {"kind": "mean", "value": 8.2, "standard_error": 0.1}}
    ));
    let held = run(&bytes, &request(&bytes, with_held_out, 0.2, 1.0)).unwrap();
    assert_eq!(held.weights, fitted.weights);
    let later = held.targets.iter().find(|t| t.id == "later").unwrap();
    // The held-out mean of 2 y + 1 is 2 (weighted mean of y) + 1.
    let mean = fitted.targets.iter().find(|t| t.id == "mean").unwrap();
    assert!((later.weighted - (2.0 * mean.weighted + 1.0)).abs() < 1e-12);
}

#[test]
fn a_target_no_weighting_reaches_is_refused_and_a_concentrated_one_is_degenerate() {
    let bytes = ledger(&VALUES);
    let outside = json!([
        {"id": "mean", "experiment": "e", "endpoint": "Y", "time": 1.0, "split": "calibration",
         "statistic": {"kind": "mean", "value": 6.0, "standard_error": 0.1}}
    ]);
    let error = run(&bytes, &request(&bytes, outside, 0.2, 1.0))
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("`mean` (mean) is not covered"), "{error}");
    assert!(error.contains("[0.3, 5.5]"), "{error}");
    let none_above = json!([
        {"id": "top", "experiment": "e", "endpoint": "Y", "time": 1.0, "split": "calibration",
         "statistic": {"kind": "fraction", "lower": 6.0, "value": 0.1, "standard_error": 0.01}}
    ]);
    let error = run(&bytes, &request(&bytes, none_above, 0.2, 1.0))
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("`top` (fraction) is not covered"), "{error}");
    // A tight mean at the edge of the reachable range piles the weight on the top VP.
    let edge = json!([
        {"id": "mean", "experiment": "e", "endpoint": "Y", "time": 1.0, "split": "calibration",
         "statistic": {"kind": "mean", "value": 5.4, "standard_error": 0.001}}
    ]);
    let report = run(&bytes, &request(&bytes, edge, 0.01, 3.0)).unwrap();
    assert_eq!(report.status, VpopStatus::Degenerate);
    assert!(report.effective_sample_size < 3.0);
    assert!(report.maximum_weight > 0.5);
    assert_eq!(report.weights.len(), 8);
}

#[test]
fn a_request_that_is_not_well_posed_is_refused_by_name() {
    let bytes = ledger(&VALUES);
    let refused = |lambda: f64, floor: f64, targets: serde_json::Value, needle: &str| {
        let error = run(&bytes, &request(&bytes, targets, lambda, floor))
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains(needle), "{error}");
    };
    refused(0.0, 1.0, calibration_targets(), "must be positive");
    refused(0.1, 0.5, calibration_targets(), "at least one");
    refused(
        0.1,
        1.0,
        json!([{"id": "m", "experiment": "e", "endpoint": "Y", "time": 1.5,
                "split": "calibration",
                "statistic": {"kind": "mean", "value": 3.0, "standard_error": 0.1}}]),
        "does not output",
    );
    refused(
        0.1,
        1.0,
        json!([{"id": "m", "experiment": "e", "endpoint": "Y", "time": 1.0,
                "split": "held_out",
                "statistic": {"kind": "mean", "value": 3.0, "standard_error": 0.1}}]),
        "at least one calibration target",
    );
    let mut other = request(&bytes, calibration_targets(), 0.1, 1.0);
    other.ledger_sha256 = "0".repeat(64);
    let error = run(&bytes, &other).err().unwrap().to_string();
    assert!(error.contains("not the"), "{error}");
}
