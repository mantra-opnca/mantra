//! Issue #329, slice 5: the structural identifiability test's refusals and its less common
//! constructs (a declared initial value, integer powers of the state, a pole at the start), each
//! refusal by name and each construct against an equivalent formulation or a closed-form answer.

use std::collections::BTreeMap;
use std::path::PathBuf;

use mantra_identifiability::{
    assess_structural, StructuralIdentifiabilityRequest, StructuralInput, StructuralStatus,
    StructuralUnknownKind, STRUCTURAL_IDENTIFIABILITY_REQUEST_SCHEMA,
};
use mantra_model::{load_model_package, ExecutableModelPlan, SemanticId};
use serde_json::{json, Value};

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}
fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}
fn constant(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}
fn mul(args: &[Value]) -> Value {
    json!({"op": "multiply", "args": args})
}
fn div(n: Value, d: Value) -> Value {
    json!({"op": "divide", "numerator": n, "denominator": d})
}
fn neg(a: Value) -> Value {
    json!({"op": "negate", "arg": a})
}
fn pow(base: Value, exponent: Value) -> Value {
    json!({"op": "pow", "base": base, "exponent": exponent})
}

fn id(text: &str) -> SemanticId {
    SemanticId(text.into())
}

/// A one-state `generic_ode` package `A' = derivative`, observed as `A`, dosed into `A`; `edit`
/// changes the scientific model before it is compiled.
fn one_state(
    parameters: &[(&str, &str, f64)],
    derivative: Value,
    edit: impl FnOnce(&mut Value),
) -> ExecutableModelPlan {
    let mut parameters: Vec<Value> = parameters
        .iter()
        .map(|(id, unit, value)| {
            json!({"id": id, "role": "structural", "domain": "positive", "value": value,
                   "unit": {"symbol": unit}})
        })
        .collect();
    parameters.push(
        json!({"id": "PROP", "role": "residual", "domain": "nonnegative",
                           "value": 0.1, "unit": {"symbol": "1"}}),
    );
    let mut scientific_model = json!({
        "id": "structural",
        "parameters": parameters,
        "random_effects": [],
        "individual_parameters": [],
        "interface": {"outputs": [{"id": "Y", "expression": state("A")}]},
        "components": [{
            "id": "PK", "kind": "generic_ode",
            "compartments": ["A"],
            "derivatives": [derivative],
            "dosing": {"mode": "direct", "dose_compartment": "A"},
            "state_units": {"A": {"symbol": "mg"}}
        }],
        "endpoints": [{"id": "Y", "component": "PK",
                       "prediction": {"output": {"id": "Y"}},
                       "likelihood": {"kind": "proportional_normal", "sigma_prop": "PROP"},
                       "unit": {"symbol": "mg"}}]
    });
    edit(&mut scientific_model);
    compile(json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "capability_requirements": ["pk.generic_ode"],
        "data_bindings": [],
        "extensions": {},
        "scientific_model": scientific_model
    }))
}

fn compile(document: Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap_or_else(|e| panic!("{e}"))
        .package
        .compile()
        .unwrap_or_else(|e| panic!("{e}"))
}

fn fixture(path: &str) -> ExecutableModelPlan {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path);
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    load_model_package(&bytes)
        .unwrap_or_else(|e| panic!("{e}"))
        .package
        .compile()
        .unwrap_or_else(|e| panic!("{e}"))
}

/// First-order elimination `A' = -K A`.
fn elimination() -> ExecutableModelPlan {
    one_state(
        &[("K", "1/h", 0.4)],
        neg(mul(&[fixed("K"), state("A")])),
        |_| {},
    )
}

fn request(input: StructuralInput) -> StructuralIdentifiabilityRequest {
    StructuralIdentifiabilityRequest {
        schema_version: STRUCTURAL_IDENTIFIABILITY_REQUEST_SCHEMA.into(),
        input,
        parameters: None,
        unknown_initial_states: Vec::new(),
        endpoints: None,
        covariates: BTreeMap::new(),
        orders: None,
        points: 2,
        seed: 11,
    }
}

fn refusal(plan: &ExecutableModelPlan, request: &StructuralIdentifiabilityRequest) -> String {
    assess_structural(plan, request)
        .expect_err("refused")
        .to_string()
}

#[test]
fn a_malformed_request_is_refused_by_what_it_gets_wrong() {
    let plan = elimination();
    let mut wrong_schema = request(StructuralInput::Bolus);
    wrong_schema.schema_version = "mantra.structural-identifiability-request/v0".into();
    let error = refusal(&plan, &wrong_schema);
    assert!(
        error.contains("not `mantra.structural-identifiability-request/v0`"),
        "{error}"
    );

    let mut no_points = request(StructuralInput::Bolus);
    no_points.points = 0;
    assert!(refusal(&plan, &no_points).contains("at least one point"));

    for orders in [0, 401] {
        let mut out_of_range = request(StructuralInput::Bolus);
        out_of_range.orders = Some(orders);
        let error = refusal(&plan, &out_of_range);
        assert!(
            error.contains(&format!("`orders` must be in 1..=400, got {orders}")),
            "{error}"
        );
    }

    let mut infinite = request(StructuralInput::Bolus);
    infinite.covariates.insert(id("WT"), f64::INFINITY);
    let error = refusal(&plan, &infinite);
    assert!(
        error.contains("covariate `WT` has the non-finite value inf"),
        "{error}"
    );
}

#[test]
fn undeclared_unknowns_and_endpoints_are_refused_by_name() {
    let plan = one_state(
        &[("K", "1/h", 0.4), ("UNREAD", "1", 2.0)],
        neg(mul(&[fixed("K"), state("A")])),
        |_| {},
    );
    let mut not_a_parameter = request(StructuralInput::Bolus);
    not_a_parameter.parameters = Some(vec![id("Q")]);
    assert!(refusal(&plan, &not_a_parameter).contains("`Q` is not a structural parameter"));

    let mut unread = request(StructuralInput::Bolus);
    unread.parameters = Some(vec![id("UNREAD")]);
    let error = refusal(&plan, &unread);
    assert!(
        error.contains("`UNREAD` is read by neither the dynamics"),
        "{error}"
    );

    let mut not_a_state = request(StructuralInput::Bolus);
    not_a_state.unknown_initial_states = vec![id("B")];
    assert!(refusal(&plan, &not_a_state).contains("`B` is not a state of the component"));

    let mut nothing_unknown = request(StructuralInput::Bolus);
    nothing_unknown.parameters = Some(Vec::new());
    assert!(refusal(&plan, &nothing_unknown).contains("needs at least one unknown"));

    let mut no_endpoint = request(StructuralInput::Bolus);
    no_endpoint.endpoints = Some(vec![id("CP")]);
    assert!(refusal(&plan, &no_endpoint).contains("the model has no endpoint `CP`"));

    // The default unknowns leave out the unread parameter; a declared endpoint list is reported.
    let mut declared = request(StructuralInput::Bolus);
    declared.endpoints = Some(vec![id("Y")]);
    let report = assess_structural(&plan, &declared).unwrap();
    assert_eq!(report.endpoints, vec![id("Y")]);
    assert_eq!(
        report
            .unknowns
            .iter()
            .map(|u| u.id.clone())
            .collect::<Vec<_>>(),
        vec![id("K")]
    );
    assert!(report.all_locally_identifiable);
}

#[test]
fn models_outside_the_autonomous_generic_ode_subset_are_refused_by_name() {
    let cases = [
        (
            "fixtures/one_compartment_oral.model.json",
            "a component other than `generic_ode`",
        ),
        (
            "validation/clocks/fixtures/delayed_input.model.json",
            "a model that reads time",
        ),
        (
            "validation/model_events/fixtures/grazing.model.json",
            "model-triggered events",
        ),
        (
            "fixtures/generic_ode_transit_fixed_n.model.json",
            "transit absorption dosing",
        ),
    ];
    for (path, needle) in cases {
        let plan = fixture(path);
        let error = refusal(&plan, &request(StructuralInput::Bolus));
        assert!(
            error.contains(&format!("does not support {needle}")),
            "{path}: {error}"
        );
    }
}

#[test]
fn a_transit_component_without_an_input_is_driven_by_its_unknown_initial_state() {
    // With no input the transit route never fires: the question is asked of the declared start.
    let plan = fixture("fixtures/generic_ode_transit_fixed_n.model.json");
    let ode = match &plan.kernel {
        mantra_model::CompiledComponent::GenericOde(ode) => ode.clone(),
        _ => unreachable!("a generic_ode fixture"),
    };
    let mut free_start = request(StructuralInput::None);
    free_start.unknown_initial_states = ode.compartments.clone();
    let report = assess_structural(&plan, &free_start).unwrap();
    assert_eq!(report.states, ode.compartments);
    assert!(report.generic_initial_state);
    assert!(report
        .unknowns
        .iter()
        .any(|u| u.kind == StructuralUnknownKind::InitialState));
}

#[test]
fn a_denominator_that_vanishes_at_every_start_is_refused_after_its_redraws() {
    // A' = -K / A from an empty compartment with no input: the quotient has no series at t = 0.
    let plan = one_state(
        &[("K", "mg2/h", 0.4)],
        neg(div(fixed("K"), state("A"))),
        |_| {},
    );
    let error = refusal(&plan, &request(StructuralInput::None));
    assert!(
        error.contains("a denominator of the dynamics or the outputs is zero at the start at 8 draws of point 0"),
        "{error}"
    );
}

#[test]
fn an_integer_power_of_the_state_matches_the_same_dynamics_written_as_a_quotient() {
    // A' = -K A^-1 and A' = -K / A are one model: the same rank and the same findings, with K and
    // the bolus's unknown start both identified.
    let mut unknown_start = request(StructuralInput::Bolus);
    unknown_start.unknown_initial_states = vec![id("A")];
    let as_power = one_state(
        &[("K", "mg2/h", 0.4)],
        neg(mul(&[fixed("K"), pow(state("A"), constant(-1.0))])),
        |_| {},
    );
    let as_quotient = one_state(
        &[("K", "mg2/h", 0.4)],
        neg(div(fixed("K"), state("A"))),
        |_| {},
    );
    let power = assess_structural(&as_power, &unknown_start).unwrap();
    let quotient = assess_structural(&as_quotient, &unknown_start).unwrap();
    assert_eq!(power.rank, 2);
    assert_eq!(power.rank, quotient.rank);
    assert_eq!(power.unknowns, quotient.unknowns);
    assert_eq!(power.rank_profile, quotient.rank_profile);
    assert!(power.all_locally_identifiable);

    // A' = -K A^2 against A' = -K A A.
    let squared = one_state(
        &[("K", "1/(mg.h)", 0.4)],
        neg(mul(&[fixed("K"), pow(state("A"), constant(2.0))])),
        |_| {},
    );
    let product = one_state(
        &[("K", "1/(mg.h)", 0.4)],
        neg(mul(&[fixed("K"), state("A"), state("A")])),
        |_| {},
    );
    let a = assess_structural(&squared, &request(StructuralInput::Bolus)).unwrap();
    let b = assess_structural(&product, &request(StructuralInput::Bolus)).unwrap();
    assert_eq!(a.rank_profile, b.rank_profile);
    assert_eq!(a.degree_bound, b.degree_bound);
    assert!(a.all_locally_identifiable);
}

#[test]
fn a_power_that_is_not_a_known_integer_is_refused_by_name() {
    // A' = -K (A / S)^p with p = 0.5 or the unknown N.
    for exponent in [constant(0.5), fixed("N")] {
        let plan = one_state(
            &[("K", "mg/h", 0.4), ("S", "mg", 1.0), ("N", "1", 2.0)],
            neg(mul(&[
                fixed("K"),
                pow(div(state("A"), fixed("S")), exponent.clone()),
            ])),
            |_| {},
        );
        let error = refusal(&plan, &request(StructuralInput::Bolus));
        assert!(
            error.contains("`pow` depends on an unknown or on the state"),
            "{exponent}: {error}"
        );
    }
}

#[test]
fn a_declared_initial_value_starts_the_series_and_can_carry_an_unknown() {
    // A literal start and no input: A(t) = A0 e^{-K t} identifies K alone.
    let literal = one_state(
        &[("K", "1/h", 0.4)],
        neg(mul(&[fixed("K"), state("A")])),
        |model| {
            model["components"][0]["initial_state"] =
                json!({"A": {"source": "literal", "value": 3.0}});
        },
    );
    let report = assess_structural(&literal, &request(StructuralInput::None)).unwrap();
    assert_eq!(report.rank, 1);
    assert!(report.all_locally_identifiable);
    assert!(!report.generic_initial_state);

    // A start written through an individual parameter, `A0_i = A0`: its typical value is read by
    // the initial state, so it is one of the default unknowns, and is identified beside K.
    let individual = one_state(
        &[("K", "1/h", 0.4), ("A0", "mg", 3.0)],
        neg(mul(&[fixed("K"), state("A")])),
        |model| {
            model["individual_parameters"] =
                json!([{"id": "A0_i", "unit": {"symbol": "mg"}, "expression": fixed("A0")}]);
            model["components"][0]["initial_state"] =
                json!({"A": {"source": "individual", "id": "A0_i"}});
        },
    );
    let report = assess_structural(&individual, &request(StructuralInput::None)).unwrap();
    let found: Vec<(String, StructuralStatus)> = report
        .unknowns
        .iter()
        .map(|u| (u.id.0.clone(), u.status))
        .collect();
    assert_eq!(
        found,
        vec![
            ("K".to_string(), StructuralStatus::LocallyIdentifiable),
            ("A0".to_string(), StructuralStatus::LocallyIdentifiable),
        ]
    );
    assert!(report.degree_bound >= 1.0);

    // A bolus on top of an unknown start confounds the two only in their sum: with the start and
    // the bolus both unknown, the start stays identifiable because the bolus amount is known.
    let mut both = request(StructuralInput::Bolus);
    both.parameters = Some(vec![id("K")]);
    both.unknown_initial_states = vec![id("A")];
    let report = assess_structural(&individual, &both).unwrap();
    assert!(report.all_locally_identifiable);
    assert!(report.generic_initial_state);
}

#[test]
fn known_individual_parameters_and_zero_terms_fold_to_the_same_dynamics() {
    // A' = -K A (AREA_i / SCALE_i) + 0 with AREA_i = SCALE_i * 1: the known factor is one and the
    // zero term adds nothing, so the report is that of A' = -K A.
    let individual = json!({"op": "individual", "id": "AREA_i"});
    let scale = json!({"op": "individual", "id": "SCALE_i"});
    let folded = one_state(
        &[("K", "1/h", 0.4)],
        json!({"op": "add", "args": [
            neg(mul(&[fixed("K"), state("A"), div(individual, scale.clone())])),
            constant(0.0),
        ]}),
        |model| {
            model["individual_parameters"] = json!([
                {"id": "SCALE_i", "unit": {"symbol": "1"}, "expression": constant(2.0)},
                {"id": "AREA_i", "unit": {"symbol": "1"}, "expression": mul(&[scale, constant(1.0)])}
            ]);
        },
    );
    let a = assess_structural(&folded, &request(StructuralInput::Bolus)).unwrap();
    let b = assess_structural(&elimination(), &request(StructuralInput::Bolus)).unwrap();
    assert_eq!(a.rank_profile, b.rank_profile);
    assert_eq!(a.unknowns, b.unknowns);
    assert!(a.all_locally_identifiable);
}
