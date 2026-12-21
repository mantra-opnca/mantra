//! Model reduction by manifold boundaries (issue #445, `docs/model-reduction.md`) on a closed-form
//! decay `y = A exp(-K t) / V`: with `K` small against the design times the weakest direction runs
//! to the boundary `K -> 0`, whose limit `y = A / V` is the rewrite `K = 0`; the child is accepted
//! where the held-out tolerance admits the late decay and rejected where it does not; an aliased
//! pair is a rank-deficient anchor; every refusal is by name and the trace does not depend on the
//! thread count.

use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_qsp::protocol::QspProtocol;
use mantra_qsp::reduction::limit::{QualificationStatus, RowStatus};
use mantra_qsp::reduction::trace::{BranchOutcome, BranchSign};
use mantra_qsp::reduction::{
    apply_limit, trace, LimitDeclaration, ReductionInputs, ReductionRequest, ReductionTrace,
};
use mantra_types::math;
use serde_json::{json, Value};

const A: f64 = 2.0;
const K: f64 = 0.02;

fn decay_model(extra_factor: bool) -> Value {
    let mut parameters = vec![
        json!({"id": "A", "value": A, "unit": {"symbol": "nmol"}, "domain": "positive", "role": "structural"}),
        json!({"id": "K", "value": K, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"}),
        json!({"id": "V", "value": 1.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"}),
        json!({"id": "SIGMA", "value": 0.1, "unit": {"symbol": "nmol/L"}, "domain": "positive", "role": "residual"}),
    ];
    let mut initial = json!({"op": "fixed", "id": "A"});
    if extra_factor {
        parameters.push(json!({"id": "B", "value": 1.0, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"}));
        initial = json!({"op": "multiply", "args": [{"op": "fixed", "id": "A"}, {"op": "fixed", "id": "B"}]});
    }
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "decay",
            "parameters": parameters,
            "random_effects": [],
            "individual_parameters": [
                {"id": "X0_i", "unit": {"symbol": "nmol"}, "expression": initial}
            ],
            "components": [{
                "kind": "generic_ode",
                "id": "D",
                "compartments": ["X"],
                "state_units": {"X": {"symbol": "nmol"}},
                "derivatives": [
                    {"op": "negate", "arg": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "K"}, {"op": "state", "id": "X"}]}}
                ],
                "initial_state": {"X": {"source": "individual", "id": "X0_i"}},
                "dosing": {"mode": "direct", "dose_compartment": "X"}
            }],
            "interface": {"outputs": [{"id": "Y", "expression": {"op": "divide",
                "numerator": {"op": "state", "id": "X"}, "denominator": {"op": "fixed", "id": "V"}}}]},
            "endpoints": [{"id": "Y", "component": "D", "unit": {"symbol": "nmol/L"},
                "prediction": {"output": {"id": "Y"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
        },
        "data_bindings": [],
        "extensions": {},
        "capability_requirements": []
    })
}

fn package(value: &Value) -> ModelPackage {
    load_model_package(&serde_json::to_vec(value).unwrap())
        .unwrap()
        .package
}

fn protocol() -> QspProtocol {
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "decay-reduction",
        "context_of_use": {
            "question": "Does the decay matter over the design window?",
            "intended_outputs": ["Y"]
        },
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": [
            {"id": "design", "condition": "baseline", "split": "calibration",
             "initial_state": {"policy": "declared"}, "interventions": [], "outputs": []},
            {"id": "late", "condition": "baseline", "split": "validation",
             "initial_state": {"policy": "declared"}, "interventions": [], "outputs": []}
        ]
    }))
    .unwrap()
}

fn request(tolerance: f64, held: &[&str]) -> ReductionRequest {
    let held: Vec<Value> = held
        .iter()
        .map(|id| json!({"kind": "parameter", "id": id}))
        .collect();
    let qois: Vec<Value> = [1.0, 2.0, 4.0]
        .iter()
        .map(|t| json!({"experiment": "design", "endpoint": "Y", "time": t, "scale": 0.1}))
        .collect();
    serde_json::from_value(json!({
        "schema_version": "mantra.reduction-request/v1alpha1",
        "held": {"schema_version": "mantra.held-parameter-request/v1alpha1",
                 "held": held},
        "qois": qois,
        "validation": [{"experiment": "late", "endpoint": "Y", "time": 6.0, "scale": 0.1,
                        "tolerance": tolerance, "protected": true}],
        "trace": {
            "rank_tolerance": 1e-8, "eigengap": 0.9, "max_time": 50.0, "initial_step": 0.01,
            "relative_tolerance": 1e-8, "absolute_tolerance": 1e-10, "max_steps": 4000,
            "min_step": 1e-12, "box_radius": 30.0,
            "boundary": {"singular_value_decline": 1e-3, "separation": 1e-2, "window": 5,
                         "plateau_tolerance": 1e-3, "loading_stability": 0.99},
            "refinement_factor": 10.0, "loading_agreement": 0.99
        },
        "calibration": {"optimizer": "rtr", "max_iterations": 100},
        "gates": {"max_scaled_error": 5.0, "approach_tolerance": 1e-2}
    }))
    .unwrap()
}

fn inputs() -> ReductionInputs {
    ReductionInputs {
        model_sha256: "m".into(),
        protocol_sha256: "p".into(),
        request_sha256: "r".into(),
        runtime_policy_sha256: "rp".into(),
    }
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

/// The branch along which `K` falls.
fn vanishing_branch(trace: &ReductionTrace) -> &mantra_qsp::reduction::trace::Branch {
    let k = trace.chart.iter().position(|c| c.parameter == "K").unwrap();
    trace
        .branches
        .iter()
        .find(|b| {
            b.points
                .last()
                .is_some_and(|p| p.coordinates[k] < trace.chart[k].anchor_coordinate)
        })
        .expect("a branch along which K falls")
}

fn limit(trace_sha: &str, sign: BranchSign) -> LimitDeclaration {
    serde_json::from_value(json!({
        "schema_version": "mantra.reduction-limit/v1alpha1",
        "trace_sha256": trace_sha,
        "branch": sign,
        "description": "K -> 0 with A finite: the decay vanishes over the window, y = A / V",
        "assumptions": ["K t << 1 over every protected time"],
        "limit": {"kind": "rewrite", "substitutions": [{"parameter": "K", "value": 0.0}]},
        "approach": {"parameters": [{"parameter": "K", "direction": "vanishing"}],
                     "factors": [10.0, 100.0, 1000.0]}
    }))
    .unwrap()
}

#[test]
fn the_weak_direction_of_a_slow_decay_runs_to_the_vanishing_rate() {
    let parent = package(&decay_model(false));
    let traced = trace(
        &parent,
        &protocol(),
        &request(0.2, &["V"]),
        inputs(),
        &policy(2),
    )
    .unwrap();
    assert_eq!(traced.metric, "prediction_gauss_newton_pullback");
    assert_eq!(
        traced
            .chart
            .iter()
            .map(|c| c.label.as_str())
            .collect::<Vec<_>>(),
        ["log_A", "log_K"]
    );
    // The anchor's Jacobian in closed form: r = A exp(-K t) / s; d/dlogA = r, d/dlogK = -K t r.
    let jacobian: Vec<[f64; 2]> = [1.0, 2.0, 4.0]
        .iter()
        .map(|t| {
            let r = A * math::exp(-K * t) / 0.1;
            [r, -K * t * r]
        })
        .collect();
    let g = [
        jacobian.iter().map(|j| j[0] * j[0]).sum::<f64>(),
        jacobian.iter().map(|j| j[0] * j[1]).sum::<f64>(),
        jacobian.iter().map(|j| j[1] * j[1]).sum::<f64>(),
    ];
    let mean = 0.5 * (g[0] + g[2]);
    let spread = (0.25 * (g[0] - g[2]).powi(2) + g[1] * g[1]).sqrt();
    let smallest = (mean - spread).sqrt();
    let largest = (mean + spread).sqrt();
    let reported = &traced.anchor.singular_values;
    assert!((reported[0] - largest).abs() < 1e-6 * largest);
    assert!(
        (reported[1] - smallest).abs() < 1e-6 * smallest,
        "{reported:?} {smallest}"
    );
    let branch = vanishing_branch(&traced);
    assert_eq!(
        branch.outcome,
        BranchOutcome::BoundaryCandidate,
        "{}",
        branch.detail
    );
    let evidence = branch.boundary.as_ref().unwrap();
    assert!(evidence.singular_value_decline <= 1e-3);
    // The boundary is the rate's: log K carries the velocity and the weakest direction.
    let k = &evidence.loads[1];
    assert_eq!(k.label, "log_K");
    assert!(k.velocity_load.abs() > 0.99, "{evidence:?}");
    assert!(k.weakest_load.abs() > 0.99);
    assert!(k.value < K * 1e-2);
    // The geodesic keeps unit metric speed while it is resolved.
    assert!(branch.max_speed_drift < 1e-4, "{}", branch.max_speed_drift);
    let refinement = branch.refinement.as_ref().unwrap();
    assert_eq!(refinement.outcome, BranchOutcome::BoundaryCandidate);
    assert!(refinement.loading_cosine.unwrap() > 0.999);
}

#[test]
fn the_rewritten_child_is_accepted_where_the_late_decay_is_within_tolerance() {
    let parent = package(&decay_model(false));
    let protocol = protocol();
    for (tolerance, accepted) in [(0.2, true), (0.01, false)] {
        let request = request(tolerance, &["V"]);
        let traced = trace(&parent, &protocol, &request, inputs(), &policy(2)).unwrap();
        let sign = vanishing_branch(&traced).sign;
        let outcome = apply_limit(
            &parent,
            &protocol,
            &request,
            &traced,
            "trace-digest",
            &limit("trace-digest", sign),
            None,
            inputs(),
            &policy(2),
        )
        .unwrap();
        let report = &outcome.report;
        assert!(report.candidate.valid, "{:?}", report.candidate.refusals);
        assert_eq!(report.candidate.parent.free_parameters, 2);
        assert_eq!(report.candidate.child.as_ref().unwrap().free_parameters, 1);
        // The parent approaches the child as K falls: the distance falls with each factor.
        let approach = report.approach.as_ref().unwrap();
        assert!(approach.converges, "{approach:?}");
        let calibration = report.calibration.as_ref().unwrap();
        assert_eq!(calibration.objective, "WeightedResidualCost");
        assert!(calibration.converged, "{calibration:?}");
        // The calibrated A / V is the least-squares constant: the mean of the design predictions.
        let mean = [1.0, 2.0, 4.0]
            .iter()
            .map(|t| A * math::exp(-K * t))
            .sum::<f64>()
            / 3.0;
        let a = calibration
            .estimates
            .iter()
            .find(|e| e.name == "A")
            .unwrap();
        assert!((a.value - mean).abs() < 1e-6, "{} {mean}", a.value);
        let row = &report.validation.rows[0];
        let full = A * math::exp(-K * 6.0);
        assert!((row.full.unwrap() - full).abs() < 1e-8);
        assert!((row.child.unwrap() - mean).abs() < 1e-6);
        if accepted {
            assert_eq!(row.status, RowStatus::Passed);
            assert_eq!(report.qualification.status, QualificationStatus::Accepted);
            let child = outcome.child.expect("an accepted child is returned");
            assert!(child
                .scientific_model
                .parameters
                .iter()
                .all(|p| p.id.0 != "K"));
        } else {
            assert_eq!(row.status, RowStatus::Failed);
            assert_eq!(report.qualification.status, QualificationStatus::Rejected);
            assert!(outcome.child.is_none(), "a rejected child is never written");
        }
    }
}

#[test]
fn an_aliased_pair_is_a_rank_deficient_anchor() {
    let parent = package(&decay_model(true));
    let traced = trace(
        &parent,
        &protocol(),
        &request(0.2, &["V"]),
        inputs(),
        &policy(1),
    )
    .unwrap();
    for branch in &traced.branches {
        assert_eq!(branch.outcome, BranchOutcome::RankDeficientAnchor);
        assert!(branch.detail.contains("identifiability"));
        assert!(branch.points.is_empty());
    }
}

#[test]
fn the_trace_does_not_depend_on_the_thread_count() {
    let parent = package(&decay_model(false));
    let runs: Vec<String> = [1, 2, 8]
        .iter()
        .map(|&threads| {
            serde_json::to_string(
                &trace(
                    &parent,
                    &protocol(),
                    &request(0.2, &["V"]),
                    inputs(),
                    &policy(threads),
                )
                .unwrap(),
            )
            .unwrap()
        })
        .collect();
    assert_eq!(runs[0], runs[1]);
    assert_eq!(runs[0], runs[2]);
}

#[test]
fn what_the_reduction_is_not_defined_for_is_refused_by_name() {
    let protocol = protocol();
    // Random effects.
    let mut value = decay_model(false);
    value["scientific_model"]["random_effects"] = json!([{
        "id": "OMEGA", "level": "subject", "effects": [{"id": "ETA_K", "unit": {"symbol": "1"}}],
        "covariance": [[0.1]]
    }]);
    if let Ok(loaded) = load_model_package(&serde_json::to_vec(&value).unwrap()) {
        let error = trace(
            &loaded.package,
            &protocol,
            &request(0.2, &["V"]),
            inputs(),
            &policy(1),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("random effect"), "{error}");
    }
    let parent = package(&decay_model(false));
    // A design QoI on a validation experiment.
    let mut wrong = request(0.2, &["V"]);
    wrong.qois[0].experiment = "late".into();
    let error = trace(&parent, &protocol, &wrong, inputs(), &policy(1))
        .unwrap_err()
        .to_string();
    assert!(error.contains("calibration split"), "{error}");
    // A limit read from another trace, and from a branch with no boundary.
    let request = request(0.2, &["V"]);
    let traced = trace(&parent, &protocol, &request, inputs(), &policy(1)).unwrap();
    let sign = vanishing_branch(&traced).sign;
    let error = apply_limit(
        &parent,
        &protocol,
        &request,
        &traced,
        "this-trace",
        &limit("another-trace", sign),
        None,
        inputs(),
        &policy(1),
    )
    .err()
    .unwrap()
    .to_string();
    assert!(error.contains("another trace"), "{error}");
    // A rewrite of a parameter the parent does not declare is an invalid candidate, reported.
    let mut unknown = limit("d", sign);
    unknown.limit = serde_json::from_value(
        json!({"kind": "rewrite", "substitutions": [{"parameter": "Q", "value": 0.0}]}),
    )
    .unwrap();
    let outcome = apply_limit(
        &parent,
        &protocol,
        &request,
        &traced,
        "d",
        &unknown,
        None,
        inputs(),
        &policy(1),
    )
    .unwrap();
    assert!(!outcome.report.candidate.valid);
    assert!(outcome.report.candidate.refusals[0].contains("Q"));
    assert_eq!(
        outcome.report.qualification.status,
        QualificationStatus::Rejected
    );
    assert!(outcome.child.is_none());
}

const NETWORK: &str =
    include_str!("../../../validation/model_reduction/fixtures/fast_equilibrium.model.json");
const LUMPED: &str =
    include_str!("../../../validation/model_reduction/fixtures/fast_equilibrium_lumped.model.json");
const NETWORK_PROTOCOL: &str =
    include_str!("../../../validation/model_reduction/fixtures/fast_equilibrium.protocol.json");
const LATE: &str =
    include_str!("../../../validation/model_reduction/fixtures/fast_equilibrium_late.request.json");
const EARLY: &str = include_str!(
    "../../../validation/model_reduction/fixtures/fast_equilibrium_early.request.json"
);

fn lumping(trace_sha: &str, map_parameter: &str) -> LimitDeclaration {
    serde_json::from_value(json!({
        "schema_version": "mantra.reduction-limit/v1alpha1",
        "trace_sha256": trace_sha,
        "branch": "plus",
        "description": "KF and KR diverge with KF/KR finite: A and B lump into one total",
        "assumptions": ["1/(KF+KR) is short against every protected time"],
        "limit": {"kind": "supplied",
            "map": [{"parameter": "K", "coefficient": 1.0,
                     "powers": {map_parameter: 1.0, "KR": -1.0}}],
            "objects": [
                {"kind": "state", "parent": "A", "child": "T"},
                {"kind": "state", "parent": "B", "child": "T"},
                {"kind": "state", "parent": "C", "child": "C"},
                {"kind": "reaction", "parent": "binding"},
                {"kind": "reaction", "parent": "conversion"}
            ]},
        "approach": {"parameters": [{"parameter": "KF", "direction": "diverging"},
                                    {"parameter": "KR", "direction": "diverging"}],
                     "factors": [10.0, 100.0, 1000.0]}
    }))
    .unwrap()
}

/// A reaction network with a fast equilibrium `A <-> B` and a slow `B -> C`: the weakest direction
/// runs out along `KF` and `KR` together, and a supplied lumped child (`T = A + B`, `K = KF / KR`)
/// is accepted on a later dosing experiment and rejected on a protected reading of `B` taken
/// before the equilibrium is reached, where it is never returned.
fn lumping_in_context(request: &str, accepted: bool) {
    let parent = package(&serde_json::from_str(NETWORK).unwrap());
    let child = package(&serde_json::from_str(LUMPED).unwrap());
    let protocol: QspProtocol = serde_json::from_str(NETWORK_PROTOCOL).unwrap();
    {
        let request: ReductionRequest = serde_json::from_str(request).unwrap();
        let traced = trace(&parent, &protocol, &request, inputs(), &policy(2)).unwrap();
        let plus = traced
            .branches
            .iter()
            .find(|b| b.sign == BranchSign::Plus)
            .unwrap();
        assert_eq!(
            plus.outcome,
            BranchOutcome::BoundaryCandidate,
            "{}",
            plus.detail
        );
        let loads = &plus.boundary.as_ref().unwrap().loads;
        let load = |label: &str| {
            loads
                .iter()
                .find(|l| l.label == label)
                .unwrap()
                .velocity_load
        };
        // Both rates diverge together, KC stays: the binding equilibrium's ratio is the survivor.
        assert!((load("log_KF") - load("log_KR")).abs() < 1e-2);
        assert!(load("log_KF") > 0.7 && load("log_KC").abs() < 1e-2);

        let outcome = apply_limit(
            &parent,
            &protocol,
            &request,
            &traced,
            "trace-digest",
            &lumping("trace-digest", "KF"),
            Some(&child),
            inputs(),
            &policy(2),
        )
        .unwrap();
        let report = &outcome.report;
        assert!(report.candidate.valid, "{:?}", report.candidate.refusals);
        assert_eq!(report.candidate.parent.states, 3);
        assert_eq!(report.candidate.child.as_ref().unwrap().states, 2);
        // The child starts from the map at the anchor: K = KF / KR = 2.
        let start = report
            .candidate
            .starts
            .iter()
            .find(|s| s.name == "K")
            .unwrap();
        assert!((start.value - 2.0).abs() < 1e-12);
        let approach = report.approach.as_ref().unwrap();
        assert!(approach.converges, "{approach:?}");
        let calibration = report.calibration.as_ref().unwrap();
        assert!(calibration.converged);
        let k = calibration
            .estimates
            .iter()
            .find(|e| e.name == "K")
            .unwrap()
            .value;
        assert!((k - 2.0).abs() < 1e-2, "{k}");
        if accepted {
            assert_eq!(report.qualification.status, QualificationStatus::Accepted);
            assert!(outcome.child.is_some());
        } else {
            assert_eq!(report.qualification.status, QualificationStatus::Rejected);
            assert!(
                outcome.child.is_none(),
                "a rejected child is never returned"
            );
            let early = &report.validation.rows[0];
            assert_eq!(early.status, RowStatus::Failed);
            // Before equilibrium most of the dose is still A: the child's B is far above.
            assert!(early.child.unwrap() > 2.0 * early.full.unwrap());
        }
    }
}

#[test]
fn a_supplied_lumping_of_a_fast_equilibrium_is_accepted_after_equilibrium() {
    lumping_in_context(LATE, true);
}

#[test]
fn a_supplied_lumping_of_a_fast_equilibrium_is_rejected_before_equilibrium() {
    lumping_in_context(EARLY, false);
}

#[test]
fn a_supplied_limit_names_only_what_exists_and_needs_its_package() {
    let parent = package(&serde_json::from_str(NETWORK).unwrap());
    let child = package(&serde_json::from_str(LUMPED).unwrap());
    let protocol: QspProtocol = serde_json::from_str(NETWORK_PROTOCOL).unwrap();
    let request: ReductionRequest = serde_json::from_str(LATE).unwrap();
    let traced = trace(&parent, &protocol, &request, inputs(), &policy(2)).unwrap();
    let missing = apply_limit(
        &parent,
        &protocol,
        &request,
        &traced,
        "d",
        &lumping("d", "KF"),
        None,
        inputs(),
        &policy(2),
    )
    .unwrap_err();
    assert!(missing.to_string().contains("supplied"), "{missing}");
    let outcome = apply_limit(
        &parent,
        &protocol,
        &request,
        &traced,
        "d",
        &lumping("d", "KX"),
        Some(&child),
        inputs(),
        &policy(2),
    )
    .unwrap();
    assert!(!outcome.report.candidate.valid);
    assert!(
        outcome
            .report
            .candidate
            .refusals
            .iter()
            .any(|r| r.contains("KX")),
        "{:?}",
        outcome.report.candidate.refusals
    );
    assert!(outcome.child.is_none());
}
