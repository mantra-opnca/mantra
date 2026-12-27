//! Issue #34: a model package's interface. What a composition may connect is declared, checked
//! against the model, and refused by name where it does not resolve.

use mantra_model::{load_model_package, ModelPackage};
use serde_json::{json, Value};

fn individual(id: &str) -> Value {
    json!({"op": "individual", "id": id})
}

fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}

fn concentration() -> Value {
    json!({"op": "divide", "numerator": state("Central"), "denominator": individual("V_i")})
}

/// The oral fixture as a `generic_ode` with declared state units, a weight input port read by
/// clearance, and a concentration output port that the endpoint observes.
fn package() -> Value {
    let mut package: Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap();
    let model = &mut package["scientific_model"];
    model["components"] = json!([{
        "kind": "generic_ode",
        "id": "PK",
        "compartments": ["Depot", "Central"],
        "state_units": {"Depot": {"symbol": "mg"}, "Central": {"symbol": "mg"}},
        "derivatives": [
            {"op": "negate", "arg": {"op": "multiply", "args": [individual("Ka_i"), state("Depot")]}},
            {"op": "subtract",
             "left": {"op": "multiply", "args": [individual("Ka_i"), state("Depot")]},
             "right": {"op": "multiply", "args": [
                 {"op": "divide", "numerator": individual("CL_i"), "denominator": individual("V_i")},
                 state("Central")]}}
        ],
        "dosing": {"mode": "routes", "extravascular": {"kind": "direct", "compartment": "Depot"}}
    }]);
    let clearance = model["individual_parameters"][0]["expression"].clone();
    model["individual_parameters"][0]["expression"] = json!({"op": "multiply", "args": [
        clearance,
        {"op": "divide", "numerator": {"op": "covariate", "id": "WT"},
         "denominator": {"op": "fixed", "id": "WTREF"}}
    ]});
    model["parameters"].as_array_mut().unwrap().push(json!({
        "id": "WTREF", "value": 70.0, "unit": {"symbol": "kg"}, "domain": "positive",
        "role": "structural"}));
    model["interface"] = json!({
        "inputs": [{"id": "WEIGHT", "covariate": "WT", "unit": {"symbol": "kg"}}],
        "outputs": [{"id": "CONC", "unit": {"symbol": "mg/L"}, "expression": concentration()}]
    });
    model["endpoints"][0]["prediction"] = json!({"output": {"id": "CONC"}});
    model["endpoints"][0]["unit"] = json!({"symbol": "mg/L"});
    package
}

fn compile(package: &Value) -> Result<mantra_model::ExecutableModelPlan, String> {
    let package: ModelPackage =
        serde_json::from_value(package.clone()).map_err(|e| e.to_string())?;
    package.compile().map_err(|e| e.to_string())
}

fn refused(package: &Value, needles: &[&str]) {
    let error = compile(package).expect_err("the package should be refused");
    for needle in needles {
        assert!(error.contains(needle), "`{needle}` not in: {error}");
    }
}

#[test]
fn a_declared_interface_compiles_and_the_endpoint_observes_its_output() {
    let plan = compile(&package()).unwrap();
    assert_eq!(plan.outputs.len(), 1);
    assert_eq!(plan.endpoints[0].output, Some(0));
    assert_eq!(plan.endpoints[0].compartment_index, None);
    // The input port's unit is the covariate's unit for the model's own check.
    assert!(!plan
        .unit_report
        .unverified
        .iter()
        .any(|note| note.contains("covariate `WT` has no declared unit")));
}

#[test]
fn port_ids_are_unique_and_an_input_names_a_covariate_the_model_reads() {
    let mut duplicate = package();
    duplicate["scientific_model"]["interface"]["outputs"][0]["id"] = json!("WEIGHT");
    refused(&duplicate, &["port WEIGHT more than once"]);

    let mut unread = package();
    unread["scientific_model"]["interface"]["inputs"][0]["covariate"] = json!("AGE");
    refused(&unread, &["input port WEIGHT", "AGE", "reads"]);
}

#[test]
fn an_output_resolves_against_the_states_and_uses_no_desugared_node() {
    let mut unresolved = package();
    unresolved["scientific_model"]["interface"]["outputs"][0]["expression"] = state("Peripheral");
    refused(&unresolved, &["output port CONC", "Peripheral"]);

    let mut sugar = package();
    sugar["scientific_model"]["interface"]["outputs"][0]["expression"] = json!({
        "op": "multiply", "args": [concentration(),
            {"op": "omega", "block": "IIV", "row": "ETA_CL", "col": "ETA_CL", "form": "variance"}]});
    refused(&sugar, &["output port CONC", "`omega`"]);

    let mut undeclared = package();
    undeclared["scientific_model"]["endpoints"][0]["prediction"] =
        json!({"output": {"id": "EFFECT"}});
    refused(&undeclared, &["observes output EFFECT", "does not"]);
}

#[test]
fn an_output_prediction_on_an_analytical_kernel_runs_on_the_generic_ode_it_solves() {
    let mut analytical: Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap();
    analytical["scientific_model"]["interface"] = json!({"outputs": [
        {"id": "AMOUNT", "unit": {"symbol": "mg"}, "expression": state("central")}
    ]});
    // Declaring an output on an analytical kernel is legal (its states are its fixed names), and
    // the kernel keeps its own kind.
    let declared = compile(&analytical).unwrap();
    assert!(declared.compilation_notices().is_empty());
    // Observing one compiles the component as the generic_ode it solves, and says so (issue
    // #197; refused before it).
    analytical["scientific_model"]["endpoints"][0]["prediction"] =
        json!({"output": {"id": "AMOUNT"}});
    let observed = compile(&analytical).unwrap();
    let notices = observed.compilation_notices();
    assert_eq!(notices.len(), 1);
    assert_eq!(
        notices[0].code,
        mantra_model::CompilationNoticeCode::LoweredForOutputs
    );
    assert_eq!(notices[0].authored_kind, "one_compartment_linear");
    assert_eq!(observed.kernel.compartment_names(), ["central", "depot"]);
}

#[test]
fn units_of_an_output_and_of_the_endpoint_observing_it_are_checked() {
    let mut wrong_output = package();
    wrong_output["scientific_model"]["interface"]["outputs"][0]["unit"] = json!({"symbol": "mg"});
    wrong_output["scientific_model"]["endpoints"][0]["unit"] = json!({"symbol": "mg"});
    refused(&wrong_output, &["output port CONC", "declared"]);

    let mut wrong_endpoint = package();
    wrong_endpoint["scientific_model"]["endpoints"][0]["unit"] = json!({"symbol": "ug/L"});
    refused(&wrong_endpoint, &["observes output `CONC`"]);
}

#[test]
fn the_input_ports_unit_is_the_covariates_unit_in_the_models_own_check() {
    // Divided by a plain number, a weight in kg leaves clearance in L/h times kg.
    let mut unscaled = package();
    unscaled["scientific_model"]["individual_parameters"][0]["expression"]["args"][1]
        ["denominator"] = json!({"op": "constant", "value": 70.0});
    refused(&unscaled, &["individual parameter CL_i", "declared"]);
}

#[test]
fn a_package_without_an_interface_keeps_its_wire_form() {
    let bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
    let package = load_model_package(bytes).unwrap().package;
    assert!(!serde_json::to_string(&package)
        .unwrap()
        .contains("interface"));
    let declared: ModelPackage = serde_json::from_value(package_json_round_trip()).unwrap();
    assert!(declared.scientific_model.interface.is_some());
}

fn package_json_round_trip() -> Value {
    let declared: ModelPackage = serde_json::from_value(package()).unwrap();
    serde_json::to_value(&declared).unwrap()
}

/// Issue #388: lowering a closed-form component for execution leaves the model alone. The plan
/// carries the authored package, so a fit writes its values into the model it was given, and every
/// recompile from that model lowers it again and says so.
#[test]
fn a_lowered_plan_keeps_the_authored_model_and_lowers_again_on_every_recompile() {
    let fixture = || -> Value {
        serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
    };
    let mut observed = fixture();
    observed["scientific_model"]["interface"] = json!({"outputs": [{
        "id": "CONC", "unit": {"symbol": "mg/L"},
        "expression": {"op": "divide", "numerator": state("central"), "denominator": individual("V_i")}
    }]});
    observed["scientific_model"]["endpoints"][0]["prediction"] = json!({"output": {"id": "CONC"}});
    let mut with_rule = fixture();
    with_rule["scientific_model"]["model_events"] = json!([{
        "id": "stop",
        "trigger": {"kind": "state_start"},
        "events": [{"delay": {"source": "literal", "value": 24.0}, "unit": {"symbol": "h"},
                    "action": {"kind": "breakpoint"}}],
        // A guard is decided on the integrator's trajectory, so it keeps the model lowered.
        "guard": {"any": [{"all": [{"cmp": "gt", "lhs": {"op": "assessed", "endpoint": "DV"},
                                    "rhs": {"op": "constant", "value": 1.0}}]}]}
    }]);
    for (package, code) in [
        (observed, "lowered_for_outputs"),
        (with_rule, "lowered_for_model_events"),
    ] {
        let package = load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package;
        let plan = package.compile().unwrap();
        assert!(matches!(
            plan.kernel,
            mantra_model::CompiledComponent::GenericOde(_)
        ));
        assert_eq!(plan.model, package.scientific_model, "{code}");
        let notice = |plan: &mantra_model::ExecutableModelPlan| {
            serde_json::to_value(plan.compilation_notices()).unwrap()[0]["code"].clone()
        };
        assert_eq!(notice(&plan), code);

        // A recompile from the plan's model (here a move of every fixed coordinate) writes the
        // values into the authored component's model, and the plan it gives is lowered again.
        let moved: Vec<f64> = plan.fixed_coordinates().iter().map(|c| c + 0.125).collect();
        let refitted = plan.with_fixed_coordinates(&moved).unwrap();
        assert_eq!(notice(&refitted), code);
        assert!(matches!(
            refitted.kernel,
            mantra_model::CompiledComponent::GenericOde(_)
        ));
        assert_eq!(
            refitted.model.components, package.scientific_model.components,
            "{code}: the authored component is what a fit writes into"
        );
        assert_ne!(
            refitted.model.parameters,
            package.scientific_model.parameters
        );
        assert_eq!(
            refitted.model.interface, package.scientific_model.interface,
            "{code}"
        );
        assert_eq!(
            refitted.model.endpoints, package.scientific_model.endpoints,
            "{code}"
        );
    }
}

/// A covariate read only by an output port is read by the model (issue #329 found it missing): it
/// is listed with the covariates the model reads, so a subject's value is bound and checked
/// before the output is evaluated.
#[test]
fn a_covariate_an_output_alone_reads_is_read_by_the_model() {
    let mut package = package();
    package["scientific_model"]["interface"]["outputs"][0]["expression"] = json!({
        "op": "multiply", "args": [concentration(), {"op": "covariate", "id": "ASSAY"}]});
    let plan = compile(&package).unwrap();
    let read: Vec<String> = plan.covariate_ids().into_iter().map(|id| id.0).collect();
    assert_eq!(read, ["ASSAY", "WT"]);
    package["scientific_model"]["individual_parameters"][0]["expression"] =
        json!({"op": "fixed", "id": "CL"});
    package["scientific_model"]["interface"]
        .as_object_mut()
        .unwrap()
        .remove("inputs");
    let plan = compile(&package).unwrap();
    let read: Vec<String> = plan.covariate_ids().into_iter().map(|id| id.0).collect();
    assert_eq!(read, ["ASSAY"]);
    assert!(plan.uses_covariates());
}
