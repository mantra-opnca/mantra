//! `mantra qsp simulate --vpop` (issue #329, slice 4; `docs/qsp-vpop.md`): a VP keeps its
//! candidate index across protocols, so its baseline outputs under a new protocol are the cohort's
//! bit for bit; each summary is the weighted sum by hand; a paired contrast is over the same VPs;
//! a derived metric is read per VP through the engine's reducer (a monotone rise's maximum is its
//! value at the window's end); the result does not depend on the threads; and a VPop weighted on
//! another model is refused by name.

use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_qsp::cohort::{read_ledger, CandidateStatus, CohortRequest};
use mantra_qsp::protocol::QspProtocol;
use mantra_qsp::vpop::{VpopRequest, VpopStatus};
use mantra_qsp::vpop_simulation::{run, Contrast};
use mantra_types::quantile::weighted_inverse_cdf;
use serde_json::{json, Value};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/reactions/binding.model.json"
);
const TIMES: [f64; 4] = [0.5, 2.0, 8.0, 40.0];

fn fixture() -> Value {
    serde_json::from_slice(&std::fs::read(FIXTURE).unwrap()).unwrap()
}

fn package_from(value: &Value) -> ModelPackage {
    load_model_package(&serde_json::to_vec(value).unwrap())
        .unwrap()
        .package
}

fn experiment(id: &str, dose: Option<f64>) -> Value {
    let interventions = dose.map_or_else(Vec::new, |amount| {
        vec![json!({"time": 1.0, "order": 1, "action":
            {"kind": "dose", "administration": "iv", "amount": amount}})]
    });
    json!({
        "id": id,
        "condition": "baseline",
        "split": "calibration",
        "initial_state": {"policy": "declared"},
        "interventions": interventions,
        "outputs": [{"endpoint": "COMPLEX", "times": TIMES}]
    })
}

fn protocol(experiments: Vec<Value>) -> QspProtocol {
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "binding-vpop",
        "context_of_use": {
            "question": "How does a ligand dose move the bound complex across a VPop?",
            "intended_outputs": ["complex concentration"]
        },
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": experiments
    }))
    .unwrap()
}

fn policy(threads: usize) -> RuntimePolicy {
    let mut policy = RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    policy.generic_ode_solver.tolerances.rtol = 1e-10;
    policy.generic_ode_solver.tolerances.atol = 1e-12;
    policy
}

fn cohort_request() -> CohortRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-cohort-request/v1alpha1",
        "axes": [
            {"parameter": "KON", "unit": "L/(nmol.h)", "lower": 0.05, "upper": 5.0,
             "measure": {"kind": "uniform", "chart": "log"}},
            {"parameter": "KOFF", "unit": "1/h", "lower": 0.02, "upper": 2.0,
             "measure": {"kind": "uniform", "chart": "log"}}
        ],
        "rules": [
            {"id": "late_complex", "experiment": "baseline", "endpoint": "COMPLEX",
             "read": {"kind": "at", "time": 40.0}, "lower": 0.5}
        ],
        "candidates": 24,
        "seed": 41
    }))
    .unwrap()
}

fn metric_request() -> mantra_engine::derived_metrics::DerivedMetricRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.derived-metric-request/v1alpha2",
        "target": {"endpoint": "COMPLEX"},
        "trajectory": {"kind": "continuous_prediction",
                       "window": {"start": 0.0, "end": 40.0}, "event_side": "after"},
        "metrics": [{"id": "cmax", "kind": "maximum"}]
    }))
    .unwrap()
}

#[test]
fn a_vpop_simulated_under_a_new_protocol_keeps_its_vps_and_its_weights() {
    let package = package_from(&fixture());
    let cohort_protocol = protocol(vec![experiment("baseline", None)]);
    let cohort =
        mantra_qsp::cohort::run(&package, &cohort_protocol, &cohort_request(), &policy(2)).unwrap();
    let ledger = read_ledger(&cohort.ledger, None).unwrap();
    let late: Vec<f64> = ledger
        .rows
        .iter()
        .filter(|r| r.status == CandidateStatus::Accepted)
        .map(|r| r.outputs[0].values[3])
        .collect();
    assert!(late.len() >= 6, "{} accepted", late.len());
    let (low, high) = late
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| {
            (l.min(*v), h.max(*v))
        });
    let vpop_request: VpopRequest = serde_json::from_value(json!({
        "schema_version": "mantra.qsp-vpop-request/v1alpha1",
        "ledger_sha256": cohort.report.ledger_sha256,
        "targets": [{"id": "late", "experiment": "baseline", "endpoint": "COMPLEX",
                     "time": 40.0, "split": "calibration",
                     "statistic": {"kind": "mean", "value": 0.3 * low + 0.7 * high,
                                   "standard_error": 0.01}}],
        "regularization": 0.05,
        "ess_floor": 1.0
    }))
    .unwrap();
    let vpop = mantra_qsp::vpop::run(&cohort.ledger, &vpop_request).unwrap();
    assert_eq!(vpop.status, VpopStatus::Weighted);

    let new_protocol = protocol(vec![
        experiment("baseline", None),
        experiment("dosed", Some(3.0)),
    ]);
    let contrasts = [Contrast {
        experiment: "dosed".into(),
        reference: "baseline".into(),
    }];
    let probabilities = [0.1, 0.5, 0.9];
    let metrics = metric_request();
    let simulation = run(
        &package,
        &new_protocol,
        &cohort.ledger,
        &vpop,
        &probabilities,
        &contrasts,
        Some(&metrics),
        &policy(1),
    )
    .unwrap();
    assert_eq!(
        simulation.estimand,
        "prevalence_weighted_virtual_population"
    );
    assert_eq!(simulation.vps.len(), vpop.weights.len());
    let rows: std::collections::BTreeMap<usize, _> =
        ledger.rows.iter().map(|r| (r.candidate, r)).collect();
    for (vp, weight) in simulation.vps.iter().zip(&vpop.weights) {
        assert_eq!(vp.candidate, weight.candidate);
        assert_eq!(vp.weight, weight.weight);
        assert_eq!(vp.failure, None);
        let baseline = vp
            .outputs
            .iter()
            .find(|o| o.experiment == "baseline")
            .unwrap();
        assert_eq!(baseline.values, rows[&vp.candidate].outputs[0].values);
        // The rise to equilibrium is monotone, so its maximum over the window is its last value.
        let cmax = vp.metrics[0].results[0].value.unwrap();
        assert!(
            (cmax - baseline.values[3]).abs() <= 1e-9 * cmax,
            "{cmax} against {}",
            baseline.values[3]
        );
    }
    let weights: Vec<f64> = simulation.vps.iter().map(|vp| vp.weight).collect();
    let read = |experiment: &str, k: usize| -> Vec<f64> {
        simulation
            .vps
            .iter()
            .map(|vp| {
                vp.outputs
                    .iter()
                    .find(|o| o.experiment == experiment)
                    .unwrap()
                    .values[k]
            })
            .collect()
    };
    for summary in &simulation.summaries {
        let k = TIMES.iter().position(|t| *t == summary.time).unwrap();
        let values = read(&summary.experiment, k);
        let mean: f64 = values.iter().zip(&weights).map(|(v, w)| v * w).sum();
        assert_eq!(summary.failed_weight, 0.0);
        assert!((summary.mean.unwrap() - mean).abs() <= 1e-15 * mean.abs().max(1.0));
        for q in &summary.quantiles {
            assert_eq!(
                q.value,
                weighted_inverse_cdf(&values, &weights, q.probability)
            );
        }
    }
    // The fitted target: the late baseline mean is the VPop's own weighted mean.
    let late_summary = simulation
        .summaries
        .iter()
        .find(|s| s.experiment == "baseline" && s.time == 40.0)
        .unwrap();
    assert!((late_summary.mean.unwrap() - vpop.targets[0].weighted).abs() < 1e-14);
    assert_eq!(simulation.contrasts.len(), TIMES.len());
    for contrast in &simulation.contrasts {
        let k = TIMES.iter().position(|t| *t == contrast.time).unwrap();
        let difference: Vec<f64> = read("dosed", k)
            .iter()
            .zip(read("baseline", k))
            .map(|(a, b)| a - b)
            .collect();
        let mean: f64 = difference.iter().zip(&weights).map(|(v, w)| v * w).sum();
        assert!((contrast.mean.unwrap() - mean).abs() <= 1e-15 * mean.abs().max(1.0));
        // Before the dose the two experiments are the same VP's same trajectory, to the solver's
        // tolerance: the dosed solve steps to the dose's time, so its steps are not the other's.
        if contrast.time < 1.0 {
            assert!(contrast.mean.unwrap().abs() < 1e-9, "{contrast:?}");
        }
    }
    let cmax = simulation
        .metric_summaries
        .iter()
        .find(|m| m.experiment == "baseline" && m.metric == "cmax")
        .unwrap();
    assert!(cmax.excluded.is_empty());
    assert!((cmax.summarised_weight - 1.0).abs() < 1e-12);
    assert_eq!(simulation.metric_contrasts.len(), 1);

    let wide = run(
        &package,
        &new_protocol,
        &cohort.ledger,
        &vpop,
        &probabilities,
        &contrasts,
        Some(&metrics),
        &policy(8),
    )
    .unwrap();
    assert_eq!(
        serde_json::to_vec(&wide).unwrap(),
        serde_json::to_vec(&simulation).unwrap()
    );

    let mut other = fixture();
    other["scientific_model"]["parameters"][2]["value"] = json!(2.0);
    let error = run(
        &package_from(&other),
        &new_protocol,
        &cohort.ledger,
        &vpop,
        &probabilities,
        &contrasts,
        None,
        &policy(1),
    )
    .err()
    .unwrap()
    .to_string();
    assert!(error.contains("weighted on model"), "{error}");
}
