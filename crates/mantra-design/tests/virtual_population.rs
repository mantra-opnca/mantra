//! A decision search over a prevalence-weighted virtual population (issue #452,
//! `docs/decision-analysis.md`): every candidate over the same VPs, each criterion the weighted
//! statistic `E_w[loss(metric_i)]`. The binding toy `L + R <-> C` (`fixtures/reactions/
//! binding.model.json`) has a closed form from its declared start, so a dose decision's weighted
//! target loss, attainment, mean and median are checked against it; a candidate agrees with
//! `qsp simulate --vpop --metrics` on the same protocol; equal weights reproduce the unweighted
//! report to the bit; the report does not depend on the threads; a not-ok VP keeps its weight and
//! is named by its candidate index; the decision gradient is the weighted sum of the VPs' with the
//! weights fixed; and every refusal is by name.

use mantra_data::CanonicalEventDocument;
use mantra_design::{
    decision_sensitivities_over_virtual_population, run_decision,
    run_decision_over_virtual_population, CandidateResult, DecisionReport, DecisionRequest,
};
use mantra_engine::derived_metrics::DerivedMetricRequest;
use mantra_engine::derived_metrics::SensitivityStatus;
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_qsp::cohort::{read_ledger, CandidateStatus, CohortRequest};
use mantra_qsp::protocol::QspProtocol;
use mantra_qsp::vpop::{VpopReport, VpopRequest, VpopStatus};
use mantra_qsp::vpop_simulation::vpop_digest;
use mantra_types::math;
use serde_json::{json, Value};
use std::sync::OnceLock;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/reactions/binding.model.json"
);
/// The declared start: `L0 = 4`, `R0 = 2.5` nmol/L in `V = 1.5` L, no complex.
const L0: f64 = 4.0;
const R0: f64 = 2.5;
const V: f64 = 1.5;
/// The time the decision's metric reads the complex at, and the protocol's own dose.
const READ_AT: f64 = 2.0;
const PROTOCOL_DOSE: f64 = 2.0;
const DOSES: [f64; 3] = [1.0, 2.0, 4.0];
const TARGET: f64 = 1.6;

fn fixture() -> Value {
    serde_json::from_slice(&std::fs::read(FIXTURE).unwrap()).unwrap()
}

fn package_from(value: &Value) -> ModelPackage {
    load_model_package(&serde_json::to_vec(value).unwrap())
        .unwrap()
        .package
}

fn protocol() -> QspProtocol {
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "binding-dose-decision",
        "context_of_use": {
            "question": "Which ligand dose brings the complex to its target across a VPop?",
            "intended_outputs": ["complex concentration"]
        },
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": [{
            "id": "dosed",
            "condition": "baseline",
            "split": "calibration",
            "initial_state": {"policy": "declared"},
            "interventions": [{"time": 0.0, "order": 1, "action":
                {"kind": "dose", "administration": "iv", "amount": PROTOCOL_DOSE}}],
            "outputs": [{"endpoint": "COMPLEX", "times": [1.0, READ_AT, 4.0]}]
        }]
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

/// The complex concentration at `t` after a ligand dose `dose` at time zero, from the declared
/// start: `dC/dt = a (Lt - C)(Rt - C) - koff C` in amounts, `a = kon / V`, whose roots
/// `c1 < c2` give `(C - c1)/(C - c2) = (c1/c2) exp(a (c1 - c2) t)` from `C(0) = 0`.
fn complex(kon: f64, koff: f64, dose: f64, t: f64) -> f64 {
    let (lt, rt, a) = (L0 * V + dose, R0 * V, kon / V);
    let b = a * (lt + rt) + koff;
    let disc = (b * b - 4.0 * a * a * lt * rt).sqrt();
    let (c1, c2) = (2.0 * a * lt * rt / (b + disc), (b + disc) / (2.0 * a));
    let q = (c1 / c2) * math::exp(a * (c1 - c2) * t);
    (c1 - q * c2) / (1.0 - q) / V
}

/// The cohort and its VPop, drawn and weighted once.
struct Population {
    package: ModelPackage,
    ledger: Vec<u8>,
    vpop: VpopReport,
}

fn population() -> &'static Population {
    static POPULATION: OnceLock<Population> = OnceLock::new();
    POPULATION.get_or_init(|| {
        let package = package_from(&fixture());
        let cohort_request: CohortRequest = serde_json::from_value(json!({
            "schema_version": "mantra.qsp-cohort-request/v1alpha1",
            "axes": [
                {"parameter": "KON", "unit": "L/(nmol.h)", "lower": 0.05, "upper": 5.0,
                 "measure": {"kind": "uniform", "chart": "log"}},
                {"parameter": "KOFF", "unit": "1/h", "lower": 0.02, "upper": 2.0,
                 "measure": {"kind": "uniform", "chart": "log"}}
            ],
            "rules": [
                {"id": "some_complex", "experiment": "dosed", "endpoint": "COMPLEX",
                 "read": {"kind": "at", "time": 4.0}, "lower": 0.05}
            ],
            "candidates": 16,
            "seed": 452
        }))
        .unwrap();
        let cohort =
            mantra_qsp::cohort::run(&package, &protocol(), &cohort_request, &policy(2)).unwrap();
        let ledger = read_ledger(&cohort.ledger, None).unwrap();
        let reads: Vec<f64> = ledger
            .rows
            .iter()
            .filter(|r| r.status == CandidateStatus::Accepted)
            .map(|r| r.outputs[0].values[1])
            .collect();
        assert!(reads.len() >= 8, "{} accepted", reads.len());
        let (low, high) = reads
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| {
                (l.min(*v), h.max(*v))
            });
        let vpop_request: VpopRequest = serde_json::from_value(json!({
            "schema_version": "mantra.qsp-vpop-request/v1alpha1",
            "ledger_sha256": cohort.report.ledger_sha256,
            "targets": [{"id": "at_two", "experiment": "dosed", "endpoint": "COMPLEX",
                         "time": READ_AT, "split": "calibration",
                         "statistic": {"kind": "mean", "value": 0.3 * low + 0.7 * high,
                                       "standard_error": 0.02}}],
            "regularization": 0.05,
            "ess_floor": 1.0
        }))
        .unwrap();
        let vpop = mantra_qsp::vpop::run(&cohort.ledger, &vpop_request).unwrap();
        assert_eq!(vpop.status, VpopStatus::Weighted);
        Population {
            package,
            ledger: cohort.ledger,
            vpop,
        }
    })
}

/// Every weighted VP: `(candidate, weight, kon, koff)`, in the VPop's order.
fn patients(vpop: &VpopReport) -> Vec<(usize, f64, f64, f64)> {
    let ledger = read_ledger(&population().ledger, None).unwrap();
    assert_eq!(ledger.header.axes, ["KON", "KOFF"]);
    vpop.weights
        .iter()
        .map(|w| {
            let row = ledger
                .rows
                .iter()
                .find(|r| r.candidate == w.candidate)
                .unwrap();
            (w.candidate, w.weight, row.point[0], row.point[1])
        })
        .collect()
}

fn plan_and_hash(package: &ModelPackage) -> (ExecutableModelPlan, String) {
    (package.compile().unwrap(), package.semantic_hash().unwrap())
}

/// The protocol's compiled event document: one subject, `dosed#1`, dosed at time zero.
fn template() -> CanonicalEventDocument {
    let protocol = protocol();
    let outputs = mantra_qsp::trajectories::output_measurements(&protocol, None).unwrap();
    mantra_qsp::compile(&population().package, &protocol, Some(&outputs), None)
        .unwrap()
        .events
}

fn metric(kind: Value) -> Value {
    json!({"target": {"endpoint": "COMPLEX"},
           "trajectory": {"kind": "continuous_prediction",
                          "window": {"start": 0.0, "end": 4.0}, "event_side": "after"},
           "metric": kind})
}

fn at_read() -> Value {
    metric(json!({"kind": "value_at_time", "time": READ_AT}))
}

fn source(vpop: &VpopReport) -> Value {
    json!({"ledger_sha256": vpop.ledger_sha256, "vpop_digest": vpop_digest(vpop).unwrap()})
}

/// A dose decision over `doses` with an MSE objective and report criteria: the weighted
/// attainment of `threshold`, the mean and the median of the complex at `READ_AT`.
fn request(vpop: Option<&VpopReport>, doses: &[f64], threshold: f64) -> Value {
    let mut request = json!({
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [{"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
                        "domain": {"kind": "discrete", "values": doses}, "unit": "nmol"}],
        "criteria": [
            {"id": "loss", "role": "objective",
             "statistic": {"kind": "target_loss", "metric": at_read(), "error": "absolute",
                           "target": TARGET, "reduction": "mean_squared_error"}},
            {"id": "attained", "role": "report",
             "statistic": {"kind": "attainment", "conditions": [
                 {"metric": at_read(), "relation": ">=", "value": threshold}]}},
            {"id": "mean", "role": "report",
             "statistic": {"kind": "metric_summary", "summary": "mean", "metric": at_read()}},
            {"id": "median", "role": "report",
             "statistic": {"kind": "metric_summary", "summary": "median", "metric": at_read()}}
        ],
        "strategy": {"kind": "enumerate"}
    });
    if let Some(vpop) = vpop {
        request["virtual_population"] = source(vpop);
    }
    request
}

fn parse(request: Value) -> DecisionRequest {
    serde_json::from_value(request).unwrap()
}

fn run_over(
    vpop: &VpopReport,
    request: &DecisionRequest,
    threads: usize,
) -> mantra_types::Result<DecisionReport> {
    let (plan, hash) = plan_and_hash(&population().package);
    run_decision_over_virtual_population(
        &plan,
        &template(),
        request,
        &policy(threads),
        &hash,
        vpop,
        &population().ledger,
    )
}

fn value(candidate: &CandidateResult, id: &str) -> f64 {
    candidate
        .criteria
        .iter()
        .find(|c| c.id == id)
        .unwrap_or_else(|| panic!("no criterion {id}"))
        .value
        .unwrap_or_else(|| panic!("criterion {id} has no value: {candidate:?}"))
}

/// The weighted median by hand: the smallest value whose cumulative weight reaches half.
fn weighted_median(pairs: &[(f64, f64)]) -> f64 {
    let mut sorted = pairs.to_vec();
    sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let total: f64 = sorted.iter().map(|p| p.1).sum();
    let mut cumulative = 0.0;
    for (v, w) in &sorted {
        cumulative += w;
        if cumulative >= 0.5 * total * (1.0 - 1e-12) {
            return *v;
        }
    }
    sorted.last().unwrap().0
}

/// A threshold midway between two neighbouring VP values near the middle, so no VP sits on it.
fn threshold_between(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let k = sorted.len() / 2;
    let (low, high) = (sorted[k - 1], sorted[k]);
    assert!(
        high - low > 1e-6,
        "neighbours {low} and {high} are too close"
    );
    0.5 * (low + high)
}

/// The fitted VPop with weights `k + 1` over its VPs (normalised): far from uniform, so a
/// reduction that ignored them, or took the loss of the weighted mean, reads a different number.
fn skewed() -> VpopReport {
    let vpop = &population().vpop;
    let n = vpop.weights.len();
    let total = (n * (n + 1) / 2) as f64;
    let weights: Vec<(usize, f64)> = vpop
        .weights
        .iter()
        .enumerate()
        .map(|(k, w)| (w.candidate, (k + 1) as f64 / total))
        .collect();
    reweighted(vpop, &weights)
}

#[test]
fn a_weighted_dose_decision_is_the_closed_form_expectation_over_the_vps() {
    let vpop = &skewed();
    let vps = patients(vpop);
    let total: f64 = vps.iter().map(|p| p.1).sum();
    let protocol_reads: Vec<f64> = vps
        .iter()
        .map(|(_, _, kon, koff)| complex(*kon, *koff, PROTOCOL_DOSE, READ_AT))
        .collect();
    let threshold = threshold_between(&protocol_reads);
    let report = run_over(vpop, &parse(request(Some(vpop), &DOSES, threshold)), 2).unwrap();
    assert_eq!(report.candidates.len(), DOSES.len());
    let block = report.virtual_population.as_ref().unwrap();
    assert_eq!(block.estimand, "prevalence_weighted_virtual_population");
    assert_eq!(block.quantile_definition, "weighted_inverse_cdf");
    assert_eq!(block.virtual_patients.len(), vps.len());
    // The estimand is named for what it is; no field names a posterior predictive.
    let text = serde_json::to_string(&report).unwrap();
    assert!(!text.contains("posterior_predictive"));

    for (candidate, dose) in report.candidates.iter().zip(DOSES) {
        assert!(candidate.failure.is_none(), "{candidate:?}");
        let reads: Vec<(f64, f64)> = vps
            .iter()
            .map(|(_, w, kon, koff)| (complex(*kon, *koff, dose, READ_AT), *w))
            .collect();
        let mse = reads
            .iter()
            .map(|(y, w)| w * (y - TARGET).powi(2))
            .sum::<f64>()
            / total;
        let mean = reads.iter().map(|(y, w)| w * y).sum::<f64>() / total;
        let attained = reads
            .iter()
            .filter(|(y, _)| *y >= threshold)
            .map(|(_, w)| w)
            .sum::<f64>()
            / total;
        // No VP sits within the solver's tolerance of the threshold, so the indicator is exact.
        assert!(reads
            .iter()
            .all(|(y, _)| (y - threshold).abs() > 1e-6 * threshold));
        assert!(
            (value(candidate, "loss") - mse).abs() < 1e-7 * mse,
            "dose {dose}: {} against {mse}",
            value(candidate, "loss")
        );
        assert!((value(candidate, "mean") - mean).abs() < 1e-8 * mean);
        assert!((value(candidate, "attained") - attained).abs() < 1e-12);
        let median = weighted_median(&reads);
        assert!((value(candidate, "median") - median).abs() < 1e-8 * median);

        // The plausible wrong reductions are far from the right one here, so the checks above
        // tell them apart: the loss of the weighted mean, and the unweighted loss.
        let loss_of_mean = (mean - TARGET).powi(2);
        let unweighted =
            reads.iter().map(|(y, _)| (y - TARGET).powi(2)).sum::<f64>() / reads.len() as f64;
        assert!(
            (loss_of_mean - mse).abs() > 1e-3 * mse,
            "{loss_of_mean} {mse}"
        );
        assert!((unweighted - mse).abs() > 1e-3 * mse, "{unweighted} {mse}");
        let weighted_denominators = candidate.criteria[0].denominators.weights.as_ref().unwrap();
        assert!((weighted_denominators.requested - total).abs() < 1e-12);
        assert_eq!(weighted_denominators.failed, 0.0);
    }
    // The unweighted attainment of the threshold is a half by construction, and the weights move
    // it: a reduction that ignored them would read 0.5 at the protocol's dose.
    let at_protocol = &report.candidates[1];
    assert!((value(at_protocol, "attained") - 0.5).abs() > 1e-3);
}

#[test]
fn a_candidate_agrees_with_qsp_simulate_vpop_metrics_on_the_same_protocol() {
    let population = population();
    let vpop = &population.vpop;
    let metrics: DerivedMetricRequest = serde_json::from_value(json!({
        "schema_version": "mantra.derived-metric-request/v1alpha2",
        "target": {"endpoint": "COMPLEX"},
        "trajectory": {"kind": "continuous_prediction",
                       "window": {"start": 0.0, "end": 4.0}, "event_side": "after"},
        "metrics": [{"id": "at_two", "kind": "value_at_time", "time": READ_AT}]
    }))
    .unwrap();
    let simulation = mantra_qsp::vpop_simulation::run(
        &population.package,
        &protocol(),
        &population.ledger,
        vpop,
        &[0.5],
        &[],
        Some(&metrics),
        &policy(2),
    )
    .unwrap();
    let summary = &simulation.metric_summaries[0];
    assert_eq!(summary.metric, "at_two");
    assert!(summary.excluded.is_empty());
    // The protocol's own dose is the candidate whose scenario is the protocol's compiled events.
    let report = run_over(vpop, &parse(request(Some(vpop), &[PROTOCOL_DOSE], 1.0)), 2).unwrap();
    let candidate = &report.candidates[0];
    // The mean: the decision sums `sum r y / sum r` with `r = w / max w` (so equal weights are
    // exactly one and reproduce the unweighted sum), `qsp simulate` sums `sum w y / sum w`. The
    // two differ only by the rounding of that rescaling: a few units in the last place.
    let ours = value(candidate, "mean");
    let theirs = summary.mean.unwrap();
    assert!(
        (ours - theirs).abs() <= 8.0 * f64::EPSILON * theirs.abs(),
        "{ours} against {theirs}"
    );
    // The median is one VP's value under the same weights and the same definition: to the bit.
    assert_eq!(
        value(candidate, "median").to_bits(),
        summary.quantiles[0].value.unwrap().to_bits()
    );
    assert_eq!(
        simulation.estimand,
        "prevalence_weighted_virtual_population"
    );
    assert_eq!(
        report.virtual_population.as_ref().unwrap().vpop_digest,
        simulation.vpop_digest
    );
}

/// `vpop` with its weights replaced by `weights` (in its order), and the matching ESS.
fn reweighted(vpop: &VpopReport, weights: &[(usize, f64)]) -> VpopReport {
    let mut out = vpop.clone();
    out.weights = weights
        .iter()
        .map(|(candidate, weight)| mantra_qsp::vpop::VpWeight {
            candidate: *candidate,
            weight: *weight,
        })
        .collect();
    out.effective_sample_size = 1.0 / weights.iter().map(|(_, w)| w * w).sum::<f64>();
    out
}

/// The report with what only a VPop adds removed: the VPop block, the request's source and every
/// weighted denominator.
fn without_vpop_fields(report: &DecisionReport) -> Value {
    let mut value = serde_json::to_value(report).unwrap();
    value.as_object_mut().unwrap().remove("virtual_population");
    value["request"]
        .as_object_mut()
        .unwrap()
        .remove("virtual_population");
    value.as_object_mut().unwrap().remove("request_hash");
    for candidate in value["candidates"].as_array_mut().unwrap() {
        for criterion in candidate["criteria"].as_array_mut().unwrap() {
            criterion["denominators"]
                .as_object_mut()
                .unwrap()
                .remove("weights");
        }
    }
    value
}

#[test]
fn equal_weights_reproduce_the_unweighted_report_to_the_bit() {
    let population = population();
    let vps = patients(&population.vpop);
    let (plan, hash) = plan_and_hash(&population.package);
    let mse_and_mean = |r: &DecisionReport| -> Vec<[f64; 3]> {
        r.candidates
            .iter()
            .map(|c| [value(c, "loss"), value(c, "mean"), value(c, "attained")])
            .collect()
    };
    let threshold = 1.0;
    // Each VP alone, by today's unweighted decision on its own plan.
    let mut alone = Vec::new();
    for (candidate, _, kon, koff) in &vps {
        let one = reweighted(&population.vpop, &[(*candidate, 1.0)]);
        let over_one = run_over(&one, &parse(request(Some(&one), &DOSES, threshold)), 1).unwrap();
        let mut coordinates = plan.fixed_coordinates();
        for (id, value) in [("KON", kon), ("KOFF", koff)] {
            let index = plan
                .fixed_parameter_ids
                .iter()
                .position(|p| p.0 == id)
                .unwrap();
            coordinates[index] = math::ln(*value);
        }
        let vp_plan = plan.with_fixed_coordinates(&coordinates).unwrap();
        let today = run_decision(
            &vp_plan,
            &template(),
            &parse(request(None, &DOSES, threshold)),
            &policy(1),
            &hash,
        )
        .unwrap();
        // A one-VP VPop is today's report on the VP's plan, byte for byte, but for the fields
        // only a VPop adds.
        let mut ours = without_vpop_fields(&over_one);
        let mut theirs = without_vpop_fields(&today);
        ours["request"]
            .as_object_mut()
            .unwrap()
            .remove("virtual_population");
        theirs.as_object_mut().unwrap().remove("virtual_population");
        assert_eq!(
            serde_json::to_string(&ours["candidates"]).unwrap(),
            serde_json::to_string(&theirs["candidates"]).unwrap()
        );
        assert_eq!(
            serde_json::to_string(&ours["selection"]).unwrap(),
            serde_json::to_string(&theirs["selection"]).unwrap()
        );
        alone.push(mse_and_mean(&today));
    }
    // All of them, equally weighted: each criterion is the unweighted mean of the VPs' own, in
    // the VPs' order, to the bit.
    let n = vps.len() as f64;
    let equal: Vec<(usize, f64)> = vps.iter().map(|p| (p.0, 1.0 / n)).collect();
    let uniform = reweighted(&population.vpop, &equal);
    let report = run_over(
        &uniform,
        &parse(request(Some(&uniform), &DOSES, threshold)),
        1,
    )
    .unwrap();
    for (k, values) in mse_and_mean(&report).iter().enumerate() {
        for (j, value) in values.iter().enumerate() {
            let by_hand = alone.iter().map(|vp| vp[k][j]).sum::<f64>() / n;
            assert_eq!(
                value.to_bits(),
                by_hand.to_bits(),
                "candidate {k}, statistic {j}"
            );
        }
    }
}

#[test]
fn a_virtual_population_decision_is_the_same_at_every_thread_count() {
    let vpop = &population().vpop;
    let request = parse(request(Some(vpop), &DOSES, 1.0));
    // Everything but the provenance's own thread count.
    let bytes = |threads: usize| {
        let mut report = run_over(vpop, &request, threads).unwrap();
        report.provenance.threads = 0;
        serde_json::to_string(&report).unwrap()
    };
    let one = bytes(1);
    for threads in [2, 8] {
        assert_eq!(one, bytes(threads), "{threads} threads");
    }
}

#[test]
fn a_vp_with_no_crossing_keeps_its_weight_and_is_named_by_its_candidate_index() {
    let vpop = &skewed();
    let vps = patients(vpop);
    // The complex rises monotonically, so a VP crosses `level` in the window iff its value at the
    // window's end reaches it. Take a level about half the VPs never reach.
    let ends: Vec<f64> = vps
        .iter()
        .map(|(_, _, kon, koff)| complex(*kon, *koff, PROTOCOL_DOSE, 4.0))
        .collect();
    let level = threshold_between(&ends);
    let never: Vec<(usize, f64)> = vps
        .iter()
        .zip(&ends)
        .filter(|(_, end)| **end < level)
        .map(|((candidate, w, _, _), _)| (*candidate, *w))
        .collect();
    let crossing = metric(json!({"kind": "first_crossing", "threshold": level,
                                 "direction": "rising"}));
    let mut base = request(Some(vpop), &[PROTOCOL_DOSE], 1.0);
    base["criteria"].as_array_mut().unwrap().push(json!(
        {"id": "crossed_early", "role": "report",
         "statistic": {"kind": "attainment", "conditions": [
             {"metric": crossing, "relation": "<=", "value": 4.0}]}}));
    let report = run_over(vpop, &parse(base.clone()), 2).unwrap();
    let candidate = &report.candidates[0];
    let total: f64 = vps.iter().map(|p| p.1).sum();
    let never_weight: f64 = never.iter().map(|p| p.1).sum();
    // An attainment counts a not-ok VP as not attaining, in the denominator with its weight.
    let attained = value(candidate, "crossed_early");
    assert!((attained - (total - never_weight) / total).abs() < 1e-12);
    let criterion = candidate
        .criteria
        .iter()
        .find(|c| c.id == "crossed_early")
        .unwrap();
    assert_eq!(criterion.denominators.not_ok, never.len());
    let weights = criterion.denominators.weights.as_ref().unwrap();
    assert!((weights.not_ok - never_weight).abs() < 1e-12);
    assert!((weights.requested - total).abs() < 1e-12);
    let named: Vec<usize> = criterion
        .not_ok_realisations
        .iter()
        .map(|r| r.virtual_patient.unwrap())
        .collect();
    let mut expected: Vec<usize> = never.iter().map(|p| p.0).collect();
    expected.sort_unstable();
    assert_eq!(named, expected);

    // A summary would drop them: the candidate fails, with the reason.
    let mut summary = base;
    summary["criteria"][4] = json!({"id": "crossing_time", "role": "report",
        "statistic": {"kind": "metric_summary", "summary": "mean",
                      "metric": metric(json!({"kind": "first_crossing", "threshold": level,
                                              "direction": "rising"}))}});
    let report = run_over(vpop, &parse(summary), 2).unwrap();
    let failure = report.candidates[0].failure.clone().unwrap();
    assert!(
        failure.contains("crossing_time") && failure.contains("not-ok"),
        "{failure}"
    );
}

#[test]
fn the_decision_gradient_is_the_weighted_sum_of_the_vps_gradients() {
    let population = population();
    let vpop = &skewed();
    let vps = patients(vpop);
    let total: f64 = vps.iter().map(|p| p.1).sum();
    let mut continuous = request(Some(vpop), &DOSES, 1.0);
    continuous["decisions"][0]["domain"] =
        json!({"kind": "continuous", "lower": 0.5, "upper": 6.0, "initial": PROTOCOL_DOSE});
    // The median and the attainment have no gradient to compare here.
    continuous["criteria"]
        .as_array_mut()
        .unwrap()
        .retain(|c| c["id"] == "loss" || c["id"] == "mean");
    let (plan, hash) = plan_and_hash(&population.package);
    let report = decision_sensitivities_over_virtual_population(
        &plan,
        &template(),
        &parse(continuous),
        None,
        &policy(2),
        &hash,
        vpop,
        &population.ledger,
    )
    .unwrap();
    assert!(report.virtual_population.is_some());
    // Central differences of the closed form's weighted statistics, the weights held fixed.
    let h = 1e-4;
    let weighted = |dose: f64, f: &dyn Fn(f64) -> f64| {
        vps.iter()
            .map(|(_, w, kon, koff)| w * f(complex(*kon, *koff, dose, READ_AT)))
            .sum::<f64>()
            / total
    };
    let difference = |f: &dyn Fn(f64) -> f64| {
        (weighted(PROTOCOL_DOSE + h, f) - weighted(PROTOCOL_DOSE - h, f)) / (2.0 * h)
    };
    let expected = [
        ("loss", difference(&|y| (y - TARGET).powi(2))),
        ("mean", difference(&|y| y)),
    ];
    for (id, slope) in expected {
        let criterion = report.criteria.iter().find(|c| c.id == id).unwrap();
        assert_eq!(criterion.status, SensitivityStatus::Differentiable, "{id}");
        assert!(
            (criterion.gradient[0] - slope).abs() < 1e-5 * slope.abs(),
            "{id}: {} against {slope}",
            criterion.gradient[0]
        );
    }
}

#[test]
fn a_vp_whose_plan_cannot_be_built_fails_in_every_candidate_and_keeps_its_weight() {
    let population = population();
    let mut vpop = skewed();
    let vps = patients(&vpop);
    // The ledger with the first weighted VP's KON negative, which its positive domain refuses.
    let broken = vps[0].0;
    let text = std::str::from_utf8(&population.ledger).unwrap();
    let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
    for line in lines.iter_mut().skip(1) {
        let mut row: Value = serde_json::from_str(line).unwrap();
        if row["candidate"] == json!(broken) {
            row["point"][0] = json!(-1.0);
            *line = serde_json::to_string(&row).unwrap();
        }
    }
    let mut ledger = lines.join("\n");
    if text.ends_with('\n') {
        ledger.push('\n');
    }
    let ledger = ledger.into_bytes();
    vpop.ledger_sha256 = mantra_qsp::compile::sha256_hex(&ledger);
    let (plan, hash) = plan_and_hash(&population.package);
    let report = run_decision_over_virtual_population(
        &plan,
        &template(),
        &parse(request(Some(&vpop), &DOSES, 1.0)),
        &policy(2),
        &hash,
        &vpop,
        &ledger,
    )
    .unwrap();
    let entry = &report.virtual_population.as_ref().unwrap().virtual_patients[0];
    assert_eq!(entry.candidate, broken);
    assert!(entry.failure.is_some());
    let total: f64 = vps.iter().map(|p| p.1).sum();
    for candidate in &report.candidates {
        // The loss would drop the VP: the candidate fails, naming it by its candidate index.
        let failure = candidate.failure.clone().unwrap();
        assert!(
            failure.contains("failed virtual patients by candidate index")
                && failure.contains(&format!(": {broken}")),
            "{failure}"
        );
        // An attainment keeps it in the denominator, with its weight, as not attaining.
        let attained = candidate
            .criteria
            .iter()
            .find(|c| c.id == "attained")
            .unwrap();
        let weights = attained.denominators.weights.as_ref().unwrap();
        assert_eq!(attained.denominators.failed, 1);
        assert!((weights.failed - vps[0].1).abs() < 1e-15);
        assert!((weights.requested - total).abs() < 1e-12);
    }
}

/// The minimiser of `f` on `[a, b]` by golden-section search.
fn golden(f: impl Fn(f64) -> f64, mut a: f64, mut b: f64) -> f64 {
    let ratio = 0.5 * (5f64.sqrt() - 1.0);
    for _ in 0..200 {
        let (c, d) = (b - ratio * (b - a), a + ratio * (b - a));
        if f(c) < f(d) {
            b = d;
        } else {
            a = c;
        }
    }
    0.5 * (a + b)
}

#[test]
fn an_optimized_dose_is_the_minimiser_of_the_weighted_closed_form_loss() {
    let vpop = &skewed();
    let vps = patients(vpop);
    let (lower, upper) = (0.5, 40.0);
    // The weighted mean complex at an interior dose: the loss's minimiser is near it, in the box.
    let total: f64 = vps.iter().map(|p| p.1).sum();
    let target = vps
        .iter()
        .map(|(_, w, kon, koff)| w * complex(*kon, *koff, 6.0, READ_AT))
        .sum::<f64>()
        / total;
    let loss = |dose: f64, weighted: bool| {
        let (mut sum, mut total) = (0.0, 0.0);
        for (_, w, kon, koff) in &vps {
            let w = if weighted { *w } else { 1.0 };
            sum += w * (complex(*kon, *koff, dose, READ_AT) - target).powi(2);
            total += w;
        }
        sum / total
    };
    let expected = golden(|d| loss(d, true), lower, upper);
    let unweighted = golden(|d| loss(d, false), lower, upper);
    assert!(
        expected > 1.1 * lower && expected < 0.9 * upper,
        "{expected}"
    );
    // The weights move the optimum well past the tolerance below.
    assert!(
        (expected - unweighted).abs() > 1e-2 * expected,
        "{expected} {unweighted}"
    );
    for metric in [
        json!({"kind": "euclidean_chart"}),
        json!({"kind": "target_jacobian_pullback"}),
        json!({"kind": "objective_gauss_newton"}),
    ] {
        let mut r = request(Some(vpop), &DOSES, 1.0);
        r["decisions"][0]["domain"] =
            json!({"kind": "continuous", "lower": lower, "upper": upper, "initial": 3.0});
        r["criteria"].as_array_mut().unwrap().truncate(1);
        r["criteria"][0]["statistic"]["target"] = json!(target);
        r["strategy"] = json!({"kind": "optimize", "metric": metric.clone()});
        let report = run_over(vpop, &parse(r), 2).unwrap();
        let start = &report.optimization.as_ref().unwrap().starts[0];
        assert!(
            start.converged,
            "{metric}: {:?} {:?}",
            start.reason, start.detail
        );
        let dose = start.final_point["dose"][0];
        assert!(
            (dose - expected).abs() < 1e-4 * expected,
            "{metric}: {dose} against the closed form's {expected}"
        );
    }
}

/// The message of the refusal of `request` over `vpop`, on `package`.
fn refusal_on(package: &ModelPackage, vpop: &VpopReport, request: Value) -> String {
    let (plan, hash) = (package.compile().unwrap(), package.semantic_hash().unwrap());
    run_decision_over_virtual_population(
        &plan,
        &template(),
        &parse(request),
        &policy(1),
        &hash,
        vpop,
        &population().ledger,
    )
    .expect_err("refused")
    .to_string()
}

fn assert_refused(expected: &str, vpop: &VpopReport, edit: impl FnOnce(&mut Value)) {
    let mut request = request(Some(vpop), &DOSES, 1.0);
    edit(&mut request);
    let error = refusal_on(&population().package, vpop, request);
    assert!(error.contains(expected), "`{error}` lacks `{expected}`");
}

#[test]
fn every_refusal_over_a_virtual_population_is_by_name() {
    let vpop = &population().vpop;
    // The base request runs, so each refusal below is its edit alone.
    run_over(vpop, &parse(request(Some(vpop), &DOSES, 1.0)), 1).unwrap();

    let mut degenerate = vpop.clone();
    degenerate.status = VpopStatus::Degenerate;
    assert_refused("`degenerate`", &degenerate, |r| {
        r["virtual_population"] = source(&degenerate)
    });
    let mut thin = vpop.clone();
    thin.ess_floor = thin.effective_sample_size * 2.0;
    assert_refused("below its declared floor", &thin, |r| {
        r["virtual_population"] = source(&thin)
    });
    let mut unconverged = vpop.clone();
    unconverged.status = VpopStatus::NotConverged;
    assert_refused("`not_converged`", &unconverged, |r| {
        r["virtual_population"] = source(&unconverged)
    });
    assert_refused("`expected_over_parameter_draws`", vpop, |r| {
        r["parameter_treatment"] = json!("expected_over_parameter_draws")
    });
    assert_refused("`worst_case_over_draws`", vpop, |r| {
        r["parameter_treatment"] = json!("worst_case_over_draws")
    });
    assert_refused("`separable`", vpop, |r| {
        r["strategy"] = json!({"kind": "enumerate", "separable": true})
    });
    assert_refused("`ordered_band_dp`", vpop, |r| {
        r["strategy"] = json!({"kind": "ordered_band_dp", "decision": "dose"})
    });
    assert_refused("`observed_outcome`", vpop, |r| {
        r["criteria"][2]["statistic"]["metric"]["trajectory"] = json!({
            "kind": "observed_outcome", "times": [1.0, 2.0],
            "interpolation": "linear_trapezoid", "noise_draws": 2, "seed": 1})
    });
    assert_refused("stays `typical`", vpop, |r| {
        r["population"] = json!({"kind": "population", "draws": 4, "seed": 1})
    });
    assert_refused("not the", vpop, |r| {
        r["virtual_population"]["vpop_digest"] = json!("0".repeat(64))
    });
    assert_refused("declares no `virtual_population`", vpop, |r| {
        r.as_object_mut().unwrap().remove("virtual_population");
    });

    // A model with a random effect.
    let mut with_effect = fixture();
    let model = &mut with_effect["scientific_model"];
    model["random_effects"] = json!([{"id": "IIV", "effects": ["ETA_L0"], "covariance": [[0.04]]}]);
    model["individual_parameters"][0]["expression"]["args"]
        .as_array_mut()
        .unwrap()
        .push(json!({"op": "exp", "arg": {"op": "random_effect", "id": "ETA_L0"}}));
    let error = refusal_on(
        &package_from(&with_effect),
        vpop,
        request(Some(vpop), &DOSES, 1.0),
    );
    assert!(error.contains("random-effect"), "{error}");

    // A request naming a VPop with none supplied.
    let (plan, hash) = plan_and_hash(&population().package);
    let error = run_decision(
        &plan,
        &template(),
        &parse(request(Some(vpop), &DOSES, 1.0)),
        &policy(1),
        &hash,
    )
    .expect_err("refused")
    .to_string();
    assert!(error.contains("supply the cohort ledger"), "{error}");
}
