//! `mantra qsp sensitivity` (issue #329, slice 4; `docs/qsp-vpop.md`): every point's value is the
//! package's simulation with the point's values written into the model source; the binding
//! fixture's concentrations do not depend on the volume, so its Morris effect is at the solver's
//! noise while the binding constants' are not; the rise is monotone, so the maximum's effects are
//! the last output's; and a target the protocol does not hold, or an evaluand not named by the
//! target, is refused by name.

use mantra_explore::{EvaluandKind, Lineage, MorrisResult, SummaryResult};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_qsp::protocol::QspProtocol;
use mantra_qsp::sensitivity::{sensitivity, ProtocolTarget};
use mantra_qsp::trajectories::simulate;
use serde_json::{json, Value};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/reactions/binding.model.json"
);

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
        "id": "binding-sensitivity",
        "context_of_use": {
            "question": "Which constants move the late complex?",
            "intended_outputs": ["complex concentration"]
        },
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": [{
            "id": "baseline",
            "condition": "baseline",
            "split": "calibration",
            "initial_state": {"policy": "declared"},
            "interventions": [],
            "outputs": [{"endpoint": "COMPLEX", "times": [2.0, 40.0]}]
        }]
    }))
    .unwrap()
}

fn exploration(name: &str) -> mantra_explore::ExplorationRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.surface-exploration-request/v1alpha1",
        "anchor": {"kind": "model"},
        "axes": [
            {"coordinate": "log_KON", "range": {"kind": "chart_offset_from_anchor", "min": -1.0, "max": 1.0}},
            {"coordinate": "log_KOFF", "range": {"kind": "chart_offset_from_anchor", "min": -1.0, "max": 1.0}},
            {"coordinate": "log_V", "range": {"kind": "chart_offset_from_anchor", "min": -0.5, "max": 0.5}}
        ],
        "nuisance_treatment": {"kind": "held_at_anchor"},
        "evaluands": [{"id": "q", "kind": "supplied_quantity",
                       "supplied": {"name": name, "likelihood_scale": false}}],
        "design": {"kind": "morris", "scheme": {"kind": "trajectory", "levels": 4, "jump": 2},
                   "trajectories": 12, "seed": 3},
        "summaries": [{"kind": "morris_elementary_effects", "evaluand": "q"}]
    }))
    .unwrap()
}

fn lineage() -> Lineage {
    Lineage {
        model_sha256: "m".into(),
        events_sha256: "e".into(),
        request_sha256: "r".into(),
        runtime_policy_sha256: "p".into(),
        engine_version: "test".into(),
    }
}

fn policy() -> RuntimePolicy {
    let mut policy = RuntimePolicy {
        num_threads: Some(2),
        ..RuntimePolicy::default()
    };
    policy.generic_ode_solver.tolerances.rtol = 1e-10;
    policy.generic_ode_solver.tolerances.atol = 1e-12;
    policy
}

fn morris(report: &mantra_explore::ExplorationReport) -> &MorrisResult {
    match &report.summaries[0] {
        SummaryResult::MorrisElementaryEffects(m) => m,
        other => panic!("{other:?}"),
    }
}

fn output_target() -> ProtocolTarget {
    ProtocolTarget::Output {
        experiment: "baseline".into(),
        endpoint: "COMPLEX".into(),
        time: 40.0,
    }
}

#[test]
fn each_point_is_the_package_simulated_at_its_values_and_the_volume_has_no_effect() {
    let package = package_from(&fixture());
    let target = output_target();
    let run = sensitivity(
        &package,
        &protocol(),
        &exploration(&target.name()),
        &target,
        None,
        &policy(),
        lineage(),
    )
    .unwrap();
    assert_eq!(run.result.quantity, "protocol_output:baseline/COMPLEX@40");
    let names = &run.result.exploration.natural_parameter_names;
    for point in run.exploration.points.iter().step_by(7) {
        let natural = point.natural_values.as_ref().unwrap();
        let mut model = fixture();
        for (name, value) in names.iter().zip(natural) {
            let parameters = model["scientific_model"]["parameters"]
                .as_array_mut()
                .unwrap();
            parameters.iter_mut().find(|p| p["id"] == *name).unwrap()["value"] = json!(value);
        }
        let direct = simulate(&package_from(&model), &protocol(), None, &policy()).unwrap();
        assert_eq!(
            point.value,
            Some(direct.experiments[0].endpoints[0].values[1]),
            "point {}",
            point.point_id
        );
    }
    let m = morris(&run.result.exploration);
    let effect = |id: &str| m.factors.iter().find(|f| f.id == id).unwrap();
    let (kon, koff, v) = (effect("log_KON"), effect("log_KOFF"), effect("log_V"));
    assert!(kon.mu.unwrap() > 0.0 && koff.mu.unwrap() < 0.0);
    assert!(v.mu_star.unwrap() < 1e-6 * kon.mu_star.unwrap().min(koff.mu_star.unwrap()));
}

#[test]
fn the_maximum_s_effects_are_the_last_output_s_on_a_monotone_rise() {
    let package = package_from(&fixture());
    let metrics: mantra_engine::derived_metrics::DerivedMetricRequest =
        serde_json::from_value(json!({
            "schema_version": "mantra.derived-metric-request/v1alpha2",
            "target": {"endpoint": "COMPLEX"},
            "trajectory": {"kind": "continuous_prediction",
                           "window": {"start": 0.0, "end": 40.0}, "event_side": "after"},
            "metrics": [{"id": "cmax", "kind": "maximum"}]
        }))
        .unwrap();
    let metric = ProtocolTarget::Metric {
        experiment: "baseline".into(),
        metric: "cmax".into(),
        time: false,
    };
    let by_metric = sensitivity(
        &package,
        &protocol(),
        &exploration(&metric.name()),
        &metric,
        Some(&metrics),
        &policy(),
        lineage(),
    )
    .unwrap();
    let output = output_target();
    let by_output = sensitivity(
        &package,
        &protocol(),
        &exploration(&output.name()),
        &output,
        None,
        &policy(),
        lineage(),
    )
    .unwrap();
    for (a, b) in morris(&by_metric.result.exploration)
        .factors
        .iter()
        .zip(&morris(&by_output.result.exploration).factors)
    {
        assert!(
            (a.mu_star.unwrap() - b.mu_star.unwrap()).abs() <= 1e-7,
            "{}: {:?} against {:?}",
            a.id,
            a.mu_star,
            b.mu_star
        );
    }
}

#[test]
fn a_target_the_protocol_does_not_hold_or_an_unnamed_evaluand_is_refused() {
    let package = package_from(&fixture());
    let refused =
        |target: ProtocolTarget, request: mantra_explore::ExplorationRequest, needle: &str| {
            let error = sensitivity(
                &package,
                &protocol(),
                &request,
                &target,
                None,
                &policy(),
                lineage(),
            )
            .err()
            .unwrap()
            .to_string();
            assert!(error.contains(needle), "{error}");
        };
    let target = output_target();
    refused(
        target.clone(),
        exploration("another"),
        "supplied_quantity evaluand named",
    );
    let mut objective = exploration(&target.name());
    objective.evaluands[0].kind = EvaluandKind::SuppliedObjective;
    refused(target, objective, "supplied_quantity evaluand named");
    let late = ProtocolTarget::Output {
        experiment: "baseline".into(),
        endpoint: "COMPLEX".into(),
        time: 30.0,
    };
    refused(
        late.clone(),
        exploration(&late.name()),
        "declared output times",
    );
    let metric = ProtocolTarget::Metric {
        experiment: "baseline".into(),
        metric: "cmax".into(),
        time: false,
    };
    refused(
        metric.clone(),
        exploration(&metric.name()),
        "no metric request",
    );
}
