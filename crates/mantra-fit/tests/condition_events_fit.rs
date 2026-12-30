//! Issue #479: a rule triggered by a condition is fitted. `time >= TRES_i`, giving the central
//! amount 50 more, is the rescue dose a `state_start` rule gives after a delay of `TRES_i`, whose
//! fit is held elsewhere (issue #194): two decision passes that share no code, one objective, one
//! optimum. A solve that lost the instant's derivatives ends at another one.

use mantra_data::{compile_event_document, CanonicalEventDocument, SegmentedPopulation};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math::{cos, exp, ln};
use serde_json::{json, Value};

fn individual(id: &str) -> Value {
    json!({"op": "individual", "id": id})
}

fn plan(rule: Value) -> ExecutableModelPlan {
    let parameter = |id: &str, value: f64, unit: &str, role: &str| {
        json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": "positive",
               "role": role})
    };
    let lognormal = |id: &str, fixed: &str, effect: &str, unit: &str| {
        json!({"id": id, "unit": {"symbol": unit}, "expression": {"op": "multiply", "args": [
            {"op": "fixed", "id": fixed},
            {"op": "exp", "arg": {"op": "random_effect", "id": effect}}]}})
    };
    let package = json!({"schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {"id": "rescue-by-condition",
            "parameters": [
                parameter("K", 0.15, "1/h", "structural"),
                parameter("TRES", 5.5, "h", "structural"),
                parameter("SIGMA", 0.06, "1", "residual")],
            "random_effects": [{"id": "IIV", "effects": ["ETA_K", "ETA_T"],
                "covariance": [[0.1, 0.0], [0.0, 0.02]],
                "structure": {"kind": "block_diagonal", "blocks": [["ETA_K"], ["ETA_T"]]}}],
            "individual_parameters": [
                lognormal("K_i", "K", "ETA_K", "1/h"),
                lognormal("TRES_i", "TRES", "ETA_T", "h")],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    individual("K_i"), {"op": "state", "id": "A"}]}}],
                "dosing": {"mode": "direct", "dose_compartment": "A"},
                "state_units": {"A": {"symbol": "mg"}}}],
            "endpoints": [{"id": "DV", "component": "PK",
                "prediction": {"compartment": {"id": "A"}},
                "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA"}}],
            "model_events": [rule]},
        "data_bindings": [], "capability_requirements": [], "extensions": {}});
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn scheduled() -> ExecutableModelPlan {
    plan(
        json!({"id": "rescue", "trigger": {"kind": "state_start"}, "events": [
        {"delay": {"source": "individual", "id": "TRES_i"}, "unit": {"symbol": "h"},
         "action": {"kind": "dose", "administration": "iv",
                    "amount": {"source": "literal", "value": 50.0}}}]}),
    )
}

fn conditional() -> ExecutableModelPlan {
    plan(json!({"id": "rescue",
        "trigger": {"kind": "condition", "initial_value": true, "persistent": true,
            "when": {"any": [{"all": [{"cmp": "ge",
                "lhs": {"op": "time", "unit": {"symbol": "h"}}, "rhs": individual("TRES_i")}]}]}},
        "events": [{"delay": {"source": "literal", "value": 0.0}, "unit": {"symbol": "h"},
            "state_read": "before_application",
            "action": {"kind": "assign", "targets": [{"compartment": "A", "value":
                {"op": "add", "args": [{"op": "state", "id": "A"},
                                       {"op": "constant", "value": 50.0}]}}]}}]}))
}

/// Twenty subjects from the closed form at `K = 0.2` and `TRES = 6`; no record lies where a
/// subject's rescue plausibly does.
fn data() -> SegmentedPopulation {
    let mut state = 479_u64;
    let mut uniform = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    let mut normal = || (-2.0 * ln(uniform())).sqrt() * cos(2.0 * std::f64::consts::PI * uniform());
    let mut records = Vec::new();
    for subject in 0..20 {
        let rate = 0.2 * exp(0.3 * normal());
        let rescue = 6.0 * exp(0.1 * normal());
        let mut push = |time: f64, order: u32, mut fields: Value| {
            fields["subject"] = json!(format!("{subject:02}"));
            fields["time"] = json!(time);
            fields["order"] = json!(order);
            fields["source_row"] = json!(records.len());
            records.push(fields);
        };
        push(
            0.0,
            0,
            json!({"kind": "dose", "administration": "iv", "amount": 100.0}),
        );
        for time in [1.0, 2.5, 4.0, 9.0, 11.0, 14.0, 18.0] {
            let mut amount = 100.0 * exp(-rate * time);
            if time > rescue {
                amount += 50.0 * exp(-rate * (time - rescue));
            }
            let value = amount * (1.0 + 0.03 * normal());
            push(time, 1, json!({"kind": "observation", "value": value}));
        }
    }
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg"},
        "records": records}))
    .unwrap();
    compile_event_document(&document).unwrap()
}

fn fit(optimizer: OptimizerKind, plan: &ExecutableModelPlan, threads: usize) -> FitResult {
    let policy = RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    fit_with_optimizer(optimizer, plan, &data(), &policy, &FitConfig::default()).unwrap()
}

fn estimates(fit: &FitResult) -> Vec<f64> {
    let covariance = &fit.model.random_effects[0].covariance;
    fit.model
        .parameters
        .iter()
        .map(|parameter| parameter.value)
        .chain([covariance[0][0], covariance[1][1]])
        .collect()
}

#[test]
fn a_condition_is_fitted_to_the_estimates_of_the_schedule_it_amounts_to() {
    for optimizer in [OptimizerKind::Rtr, OptimizerKind::Lbfgs] {
        let (known, found) = (
            fit(optimizer, &scheduled(), 4),
            fit(optimizer, &conditional(), 4),
        );
        let name = optimizer.name();
        assert!(known.converged && found.converged, "{name}");
        assert!(
            (known.objective - found.objective).abs() < 1e-5,
            "{name}: {} against {}",
            found.objective,
            known.objective
        );
        for (a, b) in estimates(&known).iter().zip(estimates(&found)) {
            assert!((a - b).abs() < 2e-3 * a.abs(), "{name}: {b} against {a}");
        }
        // The rescue's time is estimated: its derivative reached the optimizer.
        assert!((estimates(&found)[1] - 6.0).abs() < 0.4, "{name}");
    }
}

#[test]
fn a_fit_with_conditions_is_the_same_at_every_thread_count() {
    let one = fit(OptimizerKind::Rtr, &conditional(), 1);
    let many = fit(OptimizerKind::Rtr, &conditional(), 8);
    assert_eq!(one.objective.to_bits(), many.objective.to_bits());
    let bits = |fit: &FitResult| -> Vec<u64> {
        estimates(fit).iter().map(|value| value.to_bits()).collect()
    };
    assert_eq!(bits(&one), bits(&many));
}
