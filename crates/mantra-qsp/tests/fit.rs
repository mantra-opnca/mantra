//! `mantra qsp fit` under `DeterministicMechanisticLikelihood` (issue #329, `docs/qsp.md` "The
//! result"): one law with the engine's `FixedEffectsLikelihood`, bit for bit; a ledger that
//! names every failed experiment and never reports a partial sum; validation experiments never in
//! the value; the same bytes at every thread count.

use mantra_data::SegmentedPopulation;
use mantra_fit::deterministic_calibration::{
    DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME, QSP_FIT_RESULT_SCHEMA,
};
use mantra_fit::{FitConfig, OptimizerKind};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_qsp::fit::{fit, fit_reporting, LedgerPoint, Outcome, RowStatus};
use mantra_qsp::protocol::Split;
use mantra_qsp::{QspCalibrationRequest, QspMeasurements, QspProtocol};

const EXAMPLE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/models/qsp-ligand-receptor-signal"
);

fn read(name: &str) -> Vec<u8> {
    std::fs::read(format!("{EXAMPLE}/{name}")).unwrap()
}

fn package() -> ModelPackage {
    load_model_package(&read("model.json")).unwrap().package
}

fn protocol() -> QspProtocol {
    serde_json::from_slice(&read("protocol.json")).unwrap()
}

fn measurements() -> QspMeasurements {
    serde_json::from_slice(&read("measurements.json")).unwrap()
}

fn request() -> QspCalibrationRequest {
    serde_json::from_slice(&read("request.json")).unwrap()
}

fn threads(n: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(n),
        ..RuntimePolicy::default()
    }
}

/// The compiled events as `mantra fit` would read them from disk: serialized, loaded through the
/// ordinary loader and compiled, with the validation experiment's subject left out.
fn calibration_from_disk() -> SegmentedPopulation {
    let compiled = mantra_qsp::compile(
        &package(),
        &protocol(),
        Some(&measurements()),
        Some(&request()),
    )
    .unwrap();
    let bytes = serde_json::to_vec(&compiled.events).unwrap();
    let events = mantra_data::load_event_document(&bytes).unwrap().document;
    mantra_data::compile_event_document(&events)
        .unwrap()
        .filter_subjects(|s| !s.subject.0.starts_with("mid#"))
}

/// The QSP value is the `FixedEffectsLikelihood` value of the compiled pair, bit for bit, at the
/// same estimates: one law, one code path. The ledger regroups that value by experiment and
/// endpoint and reconciles with it; the validation experiment is counted and never scored.
#[test]
fn the_likelihood_objective_is_the_compiled_pairs_fixed_effects_likelihood() {
    let result = fit(
        &package(),
        &protocol(),
        &measurements(),
        &request(),
        &threads(1),
    )
    .unwrap();
    assert_eq!(result.schema_version, QSP_FIT_RESULT_SCHEMA);
    assert_eq!(
        result.header.objective_name,
        DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME
    );
    assert_eq!(
        result.header.evaluated_as.as_deref(),
        Some(mantra_model::FIXED_EFFECTS_LIKELIHOOD_NAME)
    );
    assert_eq!(result.outcome, Outcome::Fitted);
    let wrapped = result.fit.as_deref().unwrap();
    assert!(wrapped.converged, "{:?}", wrapped.boundary_diagnostics);

    let population = calibration_from_disk();
    let plan =
        mantra_fit::compile_with_held(&package(), request().held.as_ref(), &population).unwrap();
    let direct = mantra_fit::fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &threads(1),
        &FitConfig::default(),
    )
    .unwrap();
    assert_eq!(
        direct.population_evaluation.objective_name,
        mantra_model::FIXED_EFFECTS_LIKELIHOOD_NAME
    );
    let direct_value = direct.population_evaluation.objective.unwrap();
    let total = result.total.unwrap();
    assert_eq!(total.to_bits(), direct_value.to_bits());
    assert_eq!(
        wrapped.population_evaluation.objective.unwrap().to_bits(),
        direct_value.to_bits()
    );
    for (estimate, parameter) in result.estimates.iter().zip(&direct.model.parameters) {
        assert_eq!(estimate.parameter, parameter.id.0);
        assert_eq!(estimate.value.to_bits(), parameter.value.to_bits());
    }
    assert!(result
        .estimates
        .iter()
        .any(|e| e.parameter == "V" && e.held && e.value == 1.0));

    // The ledger: every calibration experiment's endpoints evaluated, the validation
    // experiment's counted and never scored, the rows reconciling with the total.
    assert_eq!(result.ledger.point, LedgerPoint::Reported);
    assert!(result.failures.is_empty());
    let validation: Vec<_> = result
        .ledger
        .rows
        .iter()
        .filter(|r| r.split == Split::Validation)
        .collect();
    assert_eq!(validation.len(), 2);
    for row in &validation {
        assert_eq!(row.experiment, "mid");
        assert_eq!(row.status, RowStatus::ValidationNotInObjective);
        assert_eq!(row.value, None);
        assert_eq!(row.records["observed"], 11);
    }
    let evaluated: Vec<_> = result
        .ledger
        .rows
        .iter()
        .filter(|r| r.status == RowStatus::Evaluated)
        .collect();
    assert_eq!(evaluated.len(), 8);
    let low_complex = evaluated
        .iter()
        .find(|r| r.experiment == "low" && r.endpoint == "COMPLEX")
        .unwrap();
    assert_eq!(low_complex.replicates, 2);
    assert_eq!(low_complex.records["observed"], 20);
    assert_eq!(low_complex.records["missing"], 1);
    assert_eq!(low_complex.records["excluded"], 1);
    let reconciliation = result.ledger.reconciliation.as_ref().unwrap();
    assert!(reconciliation.within_tolerance, "{reconciliation:?}");
    let sum: f64 = evaluated.iter().map(|r| r.value.unwrap()).sum();
    assert_eq!(reconciliation.sum_of_terms.to_bits(), sum.to_bits());
}

/// A calibration experiment that cannot be evaluated at the start: no fit runs, the total is
/// absent rather than the sum over the experiments that succeeded, and every failed replicate is
/// named with its experiment.
#[test]
fn a_failed_experiment_leaves_the_total_undefined_and_is_named() {
    let mut extreme = protocol();
    let inhibited = extreme
        .conditions
        .iter_mut()
        .find(|c| c.id == "high_ligand_inhibited")
        .unwrap();
    *inhibited.values.get_mut("L0").unwrap() =
        serde_json::from_value(serde_json::json!(1e300)).unwrap();
    let result = fit(
        &package(),
        &extreme,
        &measurements(),
        &request(),
        &threads(2),
    )
    .unwrap();
    assert_eq!(result.outcome, Outcome::StartNotEvaluable);
    assert_eq!(result.ledger.point, LedgerPoint::Start);
    assert_eq!(result.total, None);
    assert!(result.ledger.reconciliation.is_none());
    assert!(result.fit.is_none());
    let failed: Vec<(&str, &str)> = result
        .failures
        .iter()
        .map(|f| (f.experiment.as_str(), f.subject.as_str()))
        .collect();
    assert_eq!(
        failed,
        [
            ("high_inhibited", "high_inhibited#a"),
            ("high_inhibited", "high_inhibited#b")
        ]
    );
    for row in &result.ledger.rows {
        match row.experiment.as_str() {
            "high_inhibited" => {
                assert!(matches!(row.status, RowStatus::Failed { .. }), "{row:?}");
                assert_eq!(row.value, None);
            }
            "mid" => assert_eq!(row.status, RowStatus::ValidationNotInObjective),
            _ => assert!(row.value.is_some_and(f64::is_finite), "{row:?}"),
        }
    }

    // The engine, capturing, would have summed the experiments that succeeded: that number exists
    // and is not what the result reports.
    let compiled = mantra_qsp::compile(
        &package(),
        &extreme,
        Some(&measurements()),
        Some(&request()),
    )
    .unwrap();
    let partial = mantra_engine::evaluate_population(
        &compiled.plan,
        &compiled.split(Split::Calibration),
        &RuntimePolicy {
            capture_subject_failures: true,
            ..RuntimePolicy::default()
        },
    )
    .unwrap();
    assert!(partial.objective.is_some_and(f64::is_finite));
}

/// Captured failures would fit a partial sum, so the policy that asks for them is refused.
#[test]
fn a_capturing_runtime_policy_is_refused() {
    let error = fit(
        &package(),
        &protocol(),
        &measurements(),
        &request(),
        &RuntimePolicy {
            capture_subject_failures: true,
            ..RuntimePolicy::default()
        },
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("refuse_trial"), "{error}");
}

/// Changing only the validation experiment's measurements changes nothing in the value or the
/// estimates.
#[test]
fn validation_records_never_enter_the_value() {
    let mut moved = measurements();
    for row in moved.rows.iter_mut().filter(|r| r.experiment == "mid") {
        if let mantra_qsp::measurements::MeasuredRecord::Observation { value } = &mut row.record {
            *value *= 3.0;
        }
    }
    let a = fit(
        &package(),
        &protocol(),
        &measurements(),
        &request(),
        &threads(1),
    )
    .unwrap();
    let b = fit(&package(), &protocol(), &moved, &request(), &threads(1)).unwrap();
    assert_eq!(a.total.unwrap().to_bits(), b.total.unwrap().to_bits());
    assert_eq!(a.estimates, b.estimates);
}

/// Leaving the uncertainty out leaves the fit as it was.
#[test]
fn a_fit_without_its_uncertainty_differs_in_nothing_else() {
    let run = |uncertainty| {
        fit_reporting(
            &package(),
            &protocol(),
            &measurements(),
            &request(),
            &threads(1),
            uncertainty,
        )
        .unwrap()
    };
    let (mut with, without) = (run(true), run(false));
    assert!(with.fit.as_ref().unwrap().uncertainty.is_some());
    let left_out = without.fit.as_ref().unwrap();
    assert!(left_out.uncertainty.is_none() && left_out.uncertainty_unavailable.is_none());
    with.fit.as_mut().unwrap().uncertainty = None;
    assert_eq!(
        serde_json::to_value(&with).unwrap(),
        serde_json::to_value(&without).unwrap()
    );
}

/// The paths at which two JSON values differ.
fn differences(a: &serde_json::Value, b: &serde_json::Value, path: &str, out: &mut Vec<String>) {
    use serde_json::Value;
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for key in x.keys().chain(y.keys().filter(|k| !x.contains_key(*k))) {
                match (x.get(key), y.get(key)) {
                    (Some(u), Some(v)) => differences(u, v, &format!("{path}/{key}"), out),
                    _ => out.push(format!("{path}/{key}")),
                }
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            for (k, (u, v)) in x.iter().zip(y).enumerate() {
                differences(u, v, &format!("{path}/{k}"), out);
            }
        }
        _ if a != b => out.push(format!("{path}: {a} != {b}")),
        _ => {}
    }
}

/// The whole result is the same at one, two and eight threads, bit for bit, except the runtime
/// policy the uncertainty report records as its provenance.
#[test]
fn the_result_is_thread_invariant() {
    let value = |n: usize| {
        let result = fit(
            &package(),
            &protocol(),
            &measurements(),
            &request(),
            &threads(n),
        )
        .unwrap();
        let mut value = serde_json::to_value(&result).unwrap();
        let recorded = value
            .pointer_mut("/fit/uncertainty/runtime_policy/num_threads")
            .unwrap();
        assert_eq!(*recorded, serde_json::json!(n));
        *recorded = serde_json::Value::Null;
        value
    };
    let one = value(1);
    for n in [2, 8] {
        let mut out = Vec::new();
        differences(&one, &value(n), "", &mut out);
        assert!(out.is_empty(), "{n} threads: {out:#?}");
    }
}

/// Issue #413: the request's `trust_region_step` reaches the likelihood's fit through
/// `fit_with_optimizer`, as it reaches the cost's own trust region: the header and the fit name
/// the step, and under a box wide enough to hold the optimum it reaches `rtr`'s own optimum.
#[test]
fn the_conventional_trust_region_fits_the_likelihood() {
    let base = fit(
        &package(),
        &protocol(),
        &measurements(),
        &request(),
        &threads(1),
    )
    .unwrap();
    // A box on every structural coordinate; the residual SDs are unbounded.
    let chart = mantra_qsp::compile(
        &package(),
        &protocol(),
        Some(&measurements()),
        Some(&request()),
    )
    .unwrap()
    .plan
    .chart_coordinates(&[mantra_model::ChartBlock::Fixed]);
    let mut document: serde_json::Value = serde_json::from_slice(&read("request.json")).unwrap();
    document["trust_region_step"] = serde_json::json!({
        "kind": "conventional",
        "bounds": chart
            .iter()
            .map(|c| serde_json::json!({ "target": c.target, "range": { "chart_offset": [-10.0, 10.0] } }))
            .collect::<Vec<_>>(),
    });
    let request: QspCalibrationRequest = serde_json::from_value(document).unwrap();
    let boxed = fit(
        &package(),
        &protocol(),
        &measurements(),
        &request,
        &threads(1),
    )
    .unwrap();
    assert_eq!(boxed.header.optimizer, "rtr[trust_region=conventional]");
    let fitted = boxed.fit.as_deref().unwrap();
    assert!(fitted.converged);
    assert!(
        fitted.optimizer.ends_with("[trust_region=conventional]"),
        "{}",
        fitted.optimizer
    );
    let (a, b) = (boxed.total.unwrap(), base.total.unwrap());
    assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0), "{a} against {b}");
}

/// Issue #329, slice 5: the likelihood fit by `lbfgs` on the checkpointed adjoint's gradient
/// (`--ode-gradient checkpointed_adjoint`) reaches the forward-sensitivity fit's optimum, across
/// the protocol's experiments and their doses, and the result says how its gradient was taken.
#[test]
fn the_checkpointed_adjoint_fits_the_likelihood_with_lbfgs() {
    let mut document: serde_json::Value = serde_json::from_slice(&read("request.json")).unwrap();
    document["optimizer"] = "lbfgs".into();
    document["max_iterations"] = 300.into();
    let request: QspCalibrationRequest = serde_json::from_value(document).unwrap();
    let under = |ode_gradient| {
        let mut policy = threads(1);
        policy.generic_ode_solver.first_order = mantra_model::GenericOdeSolverMethod::Bdf;
        policy.execution.ode_gradient = ode_gradient;
        fit(&package(), &protocol(), &measurements(), &request, &policy)
    };
    let forward = under(mantra_types::OdeGradientRealization::Forward).unwrap();
    let adjoint = under(mantra_types::OdeGradientRealization::CheckpointedAdjoint).unwrap();
    let (f, a) = (
        forward.fit.as_deref().unwrap(),
        adjoint.fit.as_deref().unwrap(),
    );
    assert!(f.converged && a.converged);
    let (tf, ta) = (forward.total.unwrap(), adjoint.total.unwrap());
    assert!(
        (tf - ta).abs() <= 1e-6 * tf.abs().max(1.0),
        "{tf} against {ta}"
    );
    for (x, y) in forward.estimates.iter().zip(&adjoint.estimates) {
        assert_eq!(x.parameter, y.parameter);
        assert!(
            (x.value - y.value).abs() <= 1e-3 * x.value.abs().max(1e-6),
            "{}: {} against {}",
            x.parameter,
            x.value,
            y.value
        );
    }
    assert_eq!(
        a.execution.as_ref().map(|e| e.ode_gradient),
        Some(mantra_types::OdeGradientRealization::CheckpointedAdjoint)
    );
    // `rtr`, the request's own optimizer, reads curvature the adjoint does not give.
    let mut policy = threads(1);
    policy.execution.ode_gradient = mantra_types::OdeGradientRealization::CheckpointedAdjoint;
    let error = fit(
        &package(),
        &protocol(),
        &measurements(),
        &self::request(),
        &policy,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("bfgs and lbfgs"), "{error}");
}

/// Every parameter held: one evaluation of the likelihood, under each stiff integrator. The
/// multistep one indexes the first sensitivity, so a plan with none must not ask it for any
/// (issue #479).
#[test]
fn a_calibration_with_every_parameter_held_is_one_evaluation() {
    let mut held = request();
    held.held = serde_json::from_value(serde_json::json!({
        "schema_version": "mantra.held-parameter-request/v1alpha1",
        "held": package().scientific_model.parameters.iter()
            .map(|p| serde_json::json!({"kind": "parameter", "id": p.id.0}))
            .collect::<Vec<_>>(),
    }))
    .unwrap();
    let start = |request: &QspCalibrationRequest, policy: &RuntimePolicy| {
        fit(&package(), &protocol(), &measurements(), request, policy).unwrap()
    };
    let mut totals = Vec::new();
    for method in ["bdf", "esdirk34"] {
        let mut policy = threads(1);
        let stepper: mantra_model::GenericOdeSolverMethod =
            serde_json::from_value(serde_json::json!(method)).unwrap();
        policy.generic_ode_solver.value_only = stepper;
        policy.generic_ode_solver.first_order = stepper;
        let result = start(&held, &policy);
        assert_eq!(result.outcome, Outcome::Fitted, "{method}");
        let evaluated = result.fit.as_deref().unwrap();
        assert!(evaluated.converged, "{method}");
        assert!(
            evaluated.iterations.iter().all(|i| i.iteration == 0),
            "{method}"
        );
        assert!(result.estimates.iter().all(|e| e.held), "{method}");
        totals.push(result.total.unwrap());
    }
    let population = calibration_from_disk();
    let plan = package().compile().unwrap();
    let value = mantra_engine::evaluate_population(&plan, &population, &threads(1))
        .unwrap()
        .objective
        .unwrap();
    for total in totals {
        assert!(
            (total - value).abs() <= 1e-5 * value.abs(),
            "{total} vs {value}"
        );
    }
}
