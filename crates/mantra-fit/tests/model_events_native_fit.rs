//! Issue #332: a model whose rules its closed form runs itself is fitted to the estimates of the
//! same model and rules written as the `generic_ode` it solves.

use mantra_data::{compile_event_document, CanonicalEventDocument, SegmentedPopulation};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, CompiledComponent, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math::{cos, exp, ln};
use serde_json::{json, Value};

fn compile(model: &Value) -> ExecutableModelPlan {
    let bytes = serde_json::to_vec(model).unwrap();
    let package = load_model_package(&bytes).unwrap().package;
    package.compile().unwrap()
}

/// An intravenous one-compartment model whose rule gives 50 mg at `TRES exp(ETA_T)`.
fn model() -> Value {
    let parameter = |id: &str, value: f64, unit: &str, role: &str| {
        json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": "positive",
               "role": role})
    };
    let individual = |id: &str, fixed: &str, effect: &str, unit: &str| {
        json!({"id": id, "unit": {"symbol": unit}, "expression": {"op": "multiply", "args": [
            {"op": "fixed", "id": fixed},
            {"op": "exp", "arg": {"op": "random_effect", "id": effect}}]}})
    };
    json!({"schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {"id": "native-rescue",
            "parameters": [
                parameter("CL", 3.0, "L/h", "structural"), parameter("V", 25.0, "L", "structural"),
                parameter("TRES", 5.5, "h", "structural"),
                parameter("SIGMA", 0.06, "1", "residual")],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_T"],
                "covariance": [[0.1, 0.0], [0.0, 0.02]],
                "structure": {"kind": "block_diagonal", "blocks": [["ETA_CL"], ["ETA_T"]]}}],
            "individual_parameters": [
                individual("CL_i", "CL", "ETA_CL", "L/h"),
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
                individual("TRES_i", "TRES", "ETA_T", "h")],
            "components": [{"kind": "one_compartment_linear", "id": "PK",
                "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA"}}],
            "model_events": [{"id": "rescue", "trigger": {"kind": "state_start"}, "events": [
                {"delay": {"source": "individual", "id": "TRES_i"}, "unit": {"symbol": "h"},
                 "action": {"kind": "dose", "administration": "iv",
                            "amount": {"source": "literal", "value": 50.0}}}]}]},
        "data_bindings": [], "capability_requirements": [], "extensions": {}})
}

/// Twenty subjects drawn from the written-out model at `CL = 4`, `V = 20`, `TRES = 6`; no record
/// lies where a subject's rescue plausibly does.
fn data() -> SegmentedPopulation {
    let mut state = 332_u64;
    let mut uniform = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    let mut normal = || (-2.0 * ln(uniform())).sqrt() * cos(2.0 * std::f64::consts::PI * uniform());
    let mut records = Vec::new();
    for subject in 0..20 {
        let rate = 4.0 * exp(0.3 * normal()) / 20.0;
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
            let value = amount / 20.0 * (1.0 + 0.03 * normal());
            push(time, 1, json!({"kind": "observation", "value": value}));
        }
    }
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records}))
    .unwrap();
    compile_event_document(&document).unwrap()
}

#[test]
fn a_native_fit_reaches_the_generic_ode_fits_estimates() {
    let native = compile(&model());
    assert!(matches!(
        native.kernel,
        CompiledComponent::OneCompartmentLinear(_)
    ));
    let (lowered, _) = mantra_model::composition::lower::lower_model(&native.model).unwrap();
    let mut package = model();
    package["scientific_model"] = serde_json::to_value(lowered).unwrap();
    let ode = compile(&package);
    assert!(matches!(ode.kernel, CompiledComponent::GenericOde(_)));

    let population = data();
    let policy = RuntimePolicy::default();
    let fit = |plan: &ExecutableModelPlan| -> FitResult {
        let start = std::time::Instant::now();
        let config = FitConfig::default();
        let fit =
            fit_with_optimizer(OptimizerKind::Rtr, plan, &population, &policy, &config).unwrap();
        eprintln!("{:?}", start.elapsed());
        fit
    };
    let (native, ode) = (fit(&native), fit(&ode));
    assert!(native.converged && ode.converged);
    assert!((native.objective - ode.objective).abs() < 1e-4);
    let estimates = |fit: &FitResult| -> Vec<f64> {
        let model = &fit.model;
        let covariance = &model.random_effects[0].covariance;
        let parameters = model.parameters.iter().map(|p| p.value);
        parameters
            .chain([covariance[0][0], covariance[1][1]])
            .collect()
    };
    let (native, ode) = (estimates(&native), estimates(&ode));
    eprintln!("{native:?}\n{ode:?}");
    for (native, ode) in native.iter().zip(&ode) {
        assert!((native / ode - 1.0).abs() < 1e-3, "{native} {ode}");
    }
    // The effect that moves the rescue is estimated, so its timing derivatives are in the fit.
    assert!(ode[5] > 1e-3 && ode[5] < 0.04, "{}", ode[5]);
    // The data are the declared model's, so its own values are found again.
    for (estimate, truth, within) in [(ode[0], 4.0, 0.3), (ode[1], 20.0, 0.1), (ode[2], 6.0, 0.1)] {
        assert!(
            (estimate / truth - 1.0).abs() < within,
            "{estimate} {truth}"
        );
    }
}
