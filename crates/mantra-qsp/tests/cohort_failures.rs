//! What a virtual patient that fails keeps (issue #329, slice 4; `docs/qsp-vpop.md`): a candidate
//! whose plan cannot be built, or whose equilibrated start fails its certificate, is a row of the
//! cohort's ledger with that status and its reason, never dropped; a weighted VP that fails under a
//! new protocol keeps its weight in every summary's failed weight; a metric that is not `ok` names
//! its status as the reason its weight is excluded; and every request or VPop a simulation cannot
//! honour is refused by name.

use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_qsp::cohort::{read_ledger, run, CandidateStatus, CohortRequest};
use mantra_qsp::protocol::QspProtocol;
use mantra_qsp::vp::VpEvaluator;
use mantra_qsp::vpop::{VpopReport, VpopRequest, VpopStatus};
use mantra_qsp::vpop_simulation::Contrast;
use serde_json::{json, Value};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/reactions/binding.model.json"
);
const TIMES: [f64; 4] = [0.5, 2.0, 8.0, 40.0];

fn package() -> ModelPackage {
    load_model_package(&std::fs::read(FIXTURE).unwrap())
        .unwrap()
        .package
}

fn declared(id: &str, times: &[f64]) -> Value {
    json!({
        "id": id,
        "condition": "baseline",
        "split": "calibration",
        "initial_state": {"policy": "declared"},
        "interventions": [],
        "outputs": [{"endpoint": "COMPLEX", "times": times}]
    })
}

/// An experiment whose start is integrated for far too short a run to settle under a tight
/// residual test: its certificate fails at every point.
fn unsettled(id: &str) -> Value {
    json!({
        "id": id,
        "condition": "baseline",
        "split": "calibration",
        "initial_state": {
            "policy": "equilibrated",
            "method": "integrate",
            "duration": 0.05,
            "residual_tolerance": 1e-12,
            "absolute_floor": 1e-9
        },
        "interventions": [],
        "outputs": [{"endpoint": "COMPLEX", "times": [0.0, 2.0]}]
    })
}

fn protocol(experiments: Vec<Value>) -> QspProtocol {
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "binding-failures",
        "context_of_use": {
            "question": "What does a failed virtual patient keep?",
            "intended_outputs": ["complex concentration"]
        },
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": experiments
    }))
    .unwrap()
}

fn policy() -> RuntimePolicy {
    let mut policy = RuntimePolicy {
        num_threads: Some(1),
        ..RuntimePolicy::default()
    };
    policy.generic_ode_solver.tolerances.rtol = 1e-10;
    policy.generic_ode_solver.tolerances.atol = 1e-12;
    policy
}

fn cohort_request(kon: Value, experiment: &str, read: Value, candidates: usize) -> CohortRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-cohort-request/v1alpha1",
        "axes": [{"parameter": "KON", "unit": "L/(nmol.h)", "lower": kon["lower"],
                  "upper": kon["upper"], "measure": kon["measure"]}],
        "rules": [{"id": "complex", "experiment": experiment, "endpoint": "COMPLEX",
                   "read": read, "lower": 0.0}],
        "candidates": candidates,
        "seed": 7
    }))
    .unwrap()
}

/// A natural-chart axis reaching below zero on a positive parameter: a point at or below zero has
/// no chart coordinate, so its plan cannot be built.
fn straddling_kon() -> Value {
    json!({"lower": -1.0, "upper": 1.0, "measure": {"kind": "uniform", "chart": "natural"}})
}

#[test]
fn a_candidate_whose_plan_cannot_be_built_is_solver_failed_and_a_minimum_reads_the_least_value() {
    let times = [0.5, 2.0, 8.0];
    let request = cohort_request(
        straddling_kon(),
        "baseline",
        json!({"kind": "minimum_over", "times": times}),
        12,
    );
    let protocol = protocol(vec![declared("baseline", &TIMES)]);
    let cohort = run(&package(), &protocol, &request, &policy()).unwrap();
    let ledger = read_ledger(&cohort.ledger, Some(&cohort.report.ledger_sha256)).unwrap();
    let (mut failed, mut simulated) = (0, 0);
    for row in &ledger.rows {
        let kon = row.point[0];
        // The natural chart is uniform on the box.
        assert!((-1.0..=1.0).contains(&kon), "{kon}");
        if kon <= 0.0 {
            failed += 1;
            match &row.status {
                CandidateStatus::SolverFailed { experiment, reason } => {
                    assert_eq!(experiment, "");
                    assert!(reason.contains("the plan at this point"), "{reason}");
                }
                other => panic!("KON = {kon} gave {other:?}"),
            }
            assert_eq!(row.status.key(), "solver_failed");
            assert!(row.outputs.is_empty() && row.rules.is_empty());
        } else {
            simulated += 1;
            let values = &row.outputs[0].values;
            let least = values[..3].iter().copied().fold(f64::INFINITY, f64::min);
            assert_eq!(row.rules[0].value, least);
            // The complex rises from zero, so its least value is the earliest one.
            assert_eq!(least, values[0]);
            assert_eq!(row.rules[0].margin, least);
        }
    }
    assert!(
        failed > 0 && simulated > 0,
        "{failed} failed, {simulated} simulated"
    );
    assert_eq!(cohort.report.counts["solver_failed"], failed);
    assert_eq!(
        cohort.report.rules[0].held + cohort.report.rules[0].refused,
        simulated
    );
}

#[test]
fn a_candidate_whose_start_does_not_settle_is_equilibrium_failed_with_its_residual() {
    let kon = json!({"lower": 0.1, "upper": 1.0, "measure": {"kind": "uniform", "chart": "log"}});
    let request = cohort_request(kon, "settled", json!({"kind": "at", "time": 2.0}), 3);
    let protocol = protocol(vec![unsettled("settled")]);
    let cohort = run(&package(), &protocol, &request, &policy()).unwrap();
    assert_eq!(cohort.report.counts["equilibrium_failed"], 3);
    let ledger = read_ledger(&cohort.ledger, None).unwrap();
    for row in &ledger.rows {
        let CandidateStatus::EquilibriumFailed { experiment, reason } = &row.status else {
            panic!("{:?}", row.status);
        };
        assert_eq!(experiment, "settled");
        assert!(
            reason.contains("scaled residual") && reason.contains("above the declared 1e-12"),
            "{reason}"
        );
        assert_eq!(row.status.key(), "equilibrium_failed");
    }
}

#[test]
fn a_vp_whose_plan_cannot_be_built_has_its_metrics_failed_by_experiment() {
    let protocol = protocol(vec![
        declared("baseline", &TIMES),
        declared("again", &TIMES),
    ]);
    let evaluator = VpEvaluator::new(
        &package(),
        &protocol,
        &["KON".to_string()],
        policy().generic_ode_solver,
    )
    .unwrap();
    let request: mantra_engine::derived_metrics::DerivedMetricRequest =
        serde_json::from_value(json!({
            "schema_version": "mantra.derived-metric-request/v1alpha2",
            "target": {"endpoint": "COMPLEX"},
            "trajectory": {"kind": "continuous_prediction",
                           "window": {"start": 0.0, "end": 40.0}, "event_side": "after"},
            "metrics": [{"id": "cmax", "kind": "maximum"}]
        }))
        .unwrap();
    let metrics = evaluator.metrics(&[-0.5], &request, &policy());
    assert_eq!(metrics.len(), 2);
    for (set, id) in metrics.iter().zip(["baseline", "again"]) {
        assert_eq!(set.experiment, id);
        assert!(set.results.is_empty());
        let failure = set.failure.as_deref().unwrap();
        assert!(failure.contains("the plan at this point"), "{failure}");
    }
    let simulation = evaluator.simulate(&[-0.5]);
    let mantra_qsp::vp::VpSimulation::SolverFailed { experiment, reason } = simulation else {
        panic!("{simulation:?}");
    };
    assert_eq!(experiment, "");
    assert!(reason.contains("the plan at this point"), "{reason}");
}

/// A weighted VPop of the binding model: its cohort's ledger and its weights.
fn weighted() -> (Vec<u8>, VpopReport) {
    let kon = json!({"lower": 0.1, "upper": 5.0, "measure": {"kind": "uniform", "chart": "log"}});
    let request = cohort_request(kon, "baseline", json!({"kind": "at", "time": 40.0}), 6);
    let cohort = run(
        &package(),
        &protocol(vec![declared("baseline", &TIMES)]),
        &request,
        &policy(),
    )
    .unwrap();
    let ledger = read_ledger(&cohort.ledger, None).unwrap();
    let late: Vec<f64> = ledger
        .rows
        .iter()
        .filter(|r| r.status == CandidateStatus::Accepted)
        .map(|r| r.outputs[0].values[3])
        .collect();
    assert_eq!(late.len(), 6);
    let mean = late.iter().sum::<f64>() / 6.0;
    let vpop_request: VpopRequest = serde_json::from_value(json!({
        "schema_version": "mantra.qsp-vpop-request/v1alpha1",
        "ledger_sha256": cohort.report.ledger_sha256,
        "targets": [{"id": "late", "experiment": "baseline", "endpoint": "COMPLEX",
                     "time": 40.0, "split": "calibration",
                     "statistic": {"kind": "mean", "value": mean, "standard_error": 0.5}}],
        "regularization": 0.1,
        "ess_floor": 1.0
    }))
    .unwrap();
    let vpop = mantra_qsp::vpop::run(&cohort.ledger, &vpop_request).unwrap();
    assert_eq!(vpop.status, VpopStatus::Weighted);
    (cohort.ledger, vpop)
}

#[test]
fn a_weighted_vp_that_fails_under_a_new_protocol_keeps_its_weight_as_failed() {
    let (ledger, vpop) = weighted();
    let protocol = protocol(vec![declared("baseline", &TIMES), unsettled("settled")]);
    // A crossing the complex never reaches: every VP's metric is `no_crossing`, never a value.
    let metrics: mantra_engine::derived_metrics::DerivedMetricRequest =
        serde_json::from_value(json!({
            "schema_version": "mantra.derived-metric-request/v1alpha2",
            "target": {"endpoint": "COMPLEX"},
            "trajectory": {"kind": "continuous_prediction",
                           "window": {"start": 0.0, "end": 40.0}, "event_side": "after"},
            "metrics": [{"id": "never", "kind": "first_crossing", "threshold": 1e6,
                         "direction": "either"}]
        }))
        .unwrap();
    let contrasts = [Contrast {
        experiment: "settled".into(),
        reference: "baseline".into(),
    }];
    let simulation = mantra_qsp::vpop_simulation::run(
        &package(),
        &protocol,
        &ledger,
        &vpop,
        &[0.5],
        &contrasts,
        Some(&metrics),
        &policy(),
    )
    .unwrap();
    let total: f64 = vpop.weights.iter().map(|w| w.weight).sum();
    for vp in &simulation.vps {
        let failure = vp.failure.as_deref().unwrap();
        assert!(
            failure.starts_with("equilibrium_failed in `settled`: scaled residual"),
            "{failure}"
        );
        assert!(vp.outputs.is_empty());
    }
    // Every VP failed, so every summary is over no weight and has no value.
    for summary in simulation
        .summaries
        .iter()
        .chain(simulation.contrasts.iter())
    {
        assert_eq!(summary.simulated_weight, 0.0);
        assert!((summary.failed_weight - total).abs() < 1e-12);
        assert_eq!(summary.mean, None);
        assert_eq!(summary.quantiles[0].value, None);
    }
    for summary in simulation
        .metric_summaries
        .iter()
        .chain(simulation.metric_contrasts.iter())
    {
        assert_eq!(summary.summarised_weight, 0.0);
        assert_eq!(summary.mean, None);
        let excluded: f64 = summary.excluded.values().sum();
        assert!((excluded - total).abs() < 1e-12, "{summary:?}");
    }
    let baseline = simulation
        .metric_summaries
        .iter()
        .find(|s| s.experiment == "baseline")
        .unwrap();
    assert_eq!(
        baseline.excluded.keys().collect::<Vec<_>>(),
        ["no_crossing"]
    );
}

#[test]
fn a_vpop_or_request_the_simulation_cannot_honour_is_refused_by_name() {
    let (ledger, vpop) = weighted();
    let package = package();
    let base = protocol(vec![declared("baseline", &TIMES)]);
    let refused = |protocol: &QspProtocol,
                   vpop: &VpopReport,
                   probabilities: &[f64],
                   contrasts: &[Contrast]| {
        match mantra_qsp::vpop_simulation::run(
            &package,
            protocol,
            &ledger,
            vpop,
            probabilities,
            contrasts,
            None,
            &policy(),
        ) {
            Ok(_) => panic!("the simulation was not refused"),
            Err(error) => error.to_string(),
        }
    };
    let mut unconverged = vpop.clone();
    unconverged.status = VpopStatus::NotConverged;
    let error = refused(&base, &unconverged, &[0.5], &[]);
    assert!(error.contains("did not converge"), "{error}");

    let error = refused(&base, &vpop, &[1.5], &[]);
    assert!(error.contains("not 1.5"), "{error}");

    let unknown = [Contrast {
        experiment: "dosed".into(),
        reference: "baseline".into(),
    }];
    let error = refused(&base, &vpop, &[0.5], &unknown);
    assert!(error.contains("names experiment `dosed`"), "{error}");

    // Two experiments with no output time in common have nothing to pair.
    let apart = protocol(vec![
        declared("baseline", &TIMES),
        declared("later", &[1.0, 3.0]),
    ]);
    let disjoint = [Contrast {
        experiment: "later".into(),
        reference: "baseline".into(),
    }];
    let error = refused(&apart, &vpop, &[0.5], &disjoint);
    assert!(error.contains("no endpoint and time both"), "{error}");

    let mut stray = vpop.clone();
    stray.weights[0].candidate = 999;
    let error = refused(&base, &stray, &[0.5], &[]);
    assert!(error.contains("VP 999 has a weight and no row"), "{error}");
}

#[test]
fn a_weight_on_a_candidate_the_cohort_did_not_accept_is_refused() {
    // A cohort whose only rule refuses some candidates: a weight on one of them is refused.
    let kon = json!({"lower": 0.05, "upper": 5.0, "measure": {"kind": "uniform", "chart": "log"}});
    let mut request = cohort_request(kon, "baseline", json!({"kind": "at", "time": 40.0}), 16);
    request.rules[0].lower = Some(1.4);
    let base = protocol(vec![declared("baseline", &TIMES)]);
    let cohort = run(&package(), &base, &request, &policy()).unwrap();
    let ledger = read_ledger(&cohort.ledger, None).unwrap();
    let refused = ledger
        .rows
        .iter()
        .find(|r| r.status.key() == "implausible")
        .expect("an implausible candidate");
    let accepted = ledger
        .rows
        .iter()
        .filter(|r| r.status == CandidateStatus::Accepted)
        .count();
    assert!(accepted > 0);
    let vpop: VpopReport = serde_json::from_value(json!({
        "schema_version": "mantra.qsp-vpop/v1alpha1",
        "request_digest": "0",
        "ledger_sha256": cohort.report.ledger_sha256,
        "model_semantic_hash": cohort.report.model_semantic_hash,
        "protocol_digest": cohort.report.protocol_digest,
        "status": "weighted",
        "counts": {},
        "regularization": 0.1,
        "ess_floor": 1.0,
        "solver": {"method": "hand", "iterations": 0, "kkt_residual": 0.0, "duality_gap": 0.0},
        "effective_sample_size": 1.0,
        "maximum_weight": 1.0,
        "kl_to_uniform": 0.0,
        "discrepancy": 0.0,
        "targets": [],
        "weights": [{"candidate": refused.candidate, "weight": 1.0}]
    }))
    .unwrap();
    let error = mantra_qsp::vpop_simulation::run(
        &package(),
        &base,
        &cohort.ledger,
        &vpop,
        &[0.5],
        &[],
        None,
        &policy(),
    )
    .err()
    .unwrap()
    .to_string();
    assert!(
        error.contains(&format!(
            "VP {} has a weight and the ledger's status `implausible`",
            refused.candidate
        )),
        "{error}"
    );
}
