//! Issue #329, slice 5: structural identifiability by Sedoglavic's rank test, against textbook
//! results for models whose answers are known in closed form.

use mantra_identifiability::{
    assess_structural, StructuralIdentifiabilityRequest, StructuralInput, StructuralStatus,
    StructuralUnknownKind, STRUCTURAL_IDENTIFIABILITY_REQUEST_SCHEMA,
};
use mantra_model::{load_model_package, ExecutableModelPlan, SemanticId};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}
fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}
fn eta(id: &str) -> Value {
    json!({"op": "random_effect", "id": id})
}
fn mul(args: &[Value]) -> Value {
    json!({"op": "multiply", "args": args})
}
fn add(args: &[Value]) -> Value {
    json!({"op": "add", "args": args})
}
fn div(n: Value, d: Value) -> Value {
    json!({"op": "divide", "numerator": n, "denominator": d})
}
fn sub(l: Value, r: Value) -> Value {
    json!({"op": "subtract", "left": l, "right": r})
}
fn neg(a: Value) -> Value {
    json!({"op": "negate", "arg": a})
}

struct Model<'a> {
    /// (id, unit, value)
    parameters: &'a [(&'a str, &'a str, f64)],
    /// (id, derivative)
    states: Vec<(&'a str, Value)>,
    dose: &'a str,
    output: Value,
    output_unit: &'a str,
    individual: Vec<Value>,
    random_effects: Vec<Value>,
    covariates: Vec<Value>,
}

fn compile(model: Model<'_>) -> ExecutableModelPlan {
    let mut parameters: Vec<Value> = model
        .parameters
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
    let compartments: Vec<&str> = model.states.iter().map(|(id, _)| *id).collect();
    let derivatives: Vec<Value> = model.states.iter().map(|(_, d)| d.clone()).collect();
    let state_units: serde_json::Map<String, Value> = compartments
        .iter()
        .map(|id| (id.to_string(), json!({"symbol": "mg"})))
        .collect();
    let mut scientific_model = json!({
        "id": "structural",
        "parameters": parameters,
        "random_effects": model.random_effects,
        "individual_parameters": model.individual,
        "interface": {"outputs": [{"id": "Y", "expression": model.output}]},
        "components": [{
            "id": "PK", "kind": "generic_ode",
            "compartments": compartments,
            "derivatives": derivatives,
            "dosing": {"mode": "direct", "dose_compartment": model.dose},
            "state_units": state_units
        }],
        "endpoints": [{"id": "Y", "component": "PK",
                       "prediction": {"output": {"id": "Y"}},
                       "likelihood": {"kind": "proportional_normal", "sigma_prop": "PROP"},
                       "unit": {"symbol": model.output_unit}}]
    });
    if !model.covariates.is_empty() {
        scientific_model["covariates"] = Value::Array(model.covariates);
    }
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "capability_requirements": ["pk.generic_ode"],
        "data_bindings": [],
        "extensions": {},
        "scientific_model": scientific_model
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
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
        seed: 7,
    }
}

/// Each unknown's status, by id.
fn statuses(
    plan: &ExecutableModelPlan,
    request: &StructuralIdentifiabilityRequest,
) -> Vec<(String, bool)> {
    let report = assess_structural(plan, request).unwrap();
    report
        .unknowns
        .iter()
        .map(|u| {
            (
                u.id.0.clone(),
                u.status == StructuralStatus::LocallyIdentifiable,
            )
        })
        .collect()
}

fn one_compartment_oral(with_f: bool) -> ExecutableModelPlan {
    let gut_out = mul(&[fixed("KA"), state("GUT")]);
    let into_central = if with_f {
        mul(&[fixed("F"), fixed("KA"), state("GUT")])
    } else {
        gut_out.clone()
    };
    let parameters: &[(&str, &str, f64)] = if with_f {
        &[
            ("KA", "1/h", 1.2),
            ("CL", "L/h", 3.0),
            ("V", "L", 20.0),
            ("F", "1", 0.7),
        ]
    } else {
        &[("KA", "1/h", 1.2), ("CL", "L/h", 3.0), ("V", "L", 20.0)]
    };
    compile(Model {
        parameters,
        states: vec![
            ("GUT", neg(gut_out)),
            (
                "CENTRAL",
                sub(
                    into_central,
                    mul(&[div(fixed("CL"), fixed("V")), state("CENTRAL")]),
                ),
            ),
        ],
        dose: "GUT",
        output: div(state("CENTRAL"), fixed("V")),
        output_unit: "mg/L",
        individual: vec![],
        random_effects: vec![],
        covariates: vec![],
    })
}

#[test]
fn one_compartment_oral_absorption_is_locally_identifiable() {
    let plan = one_compartment_oral(false);
    let request = request(StructuralInput::Bolus);
    let report = assess_structural(&plan, &request).unwrap();
    assert_eq!(report.rank, 3);
    assert!(report.all_locally_identifiable);
    // Full column rank is certain.
    assert_eq!(report.error_probability_bound, 0.0);
    assert!(report
        .unknowns
        .iter()
        .all(|u| u.status == StructuralStatus::LocallyIdentifiable
            && u.kind == StructuralUnknownKind::Parameter));
    // The central compartment starts empty, so order 0 says nothing; the rank grows to 3 and
    // stays there.
    assert_eq!(report.rank_profile[0], 0);
    assert_eq!(*report.rank_profile.last().unwrap(), 3);
}

#[test]
fn bioavailability_and_volume_are_confounded_after_an_oral_dose() {
    // y = F D KA / (V (KA - k)) (e^{-kt} - e^{-KA t}), k = CL / V: KA, k and F / V are
    // identifiable, so CL, V and F are not.
    let plan = one_compartment_oral(true);
    let report = assess_structural(&plan, &request(StructuralInput::Bolus)).unwrap();
    assert_eq!(report.rank, 3);
    assert!(!report.all_locally_identifiable);
    assert!(report.error_probability_bound > 0.0 && report.error_probability_bound < 1e-9);
    assert_eq!(
        statuses(&plan, &request(StructuralInput::Bolus)),
        vec![
            ("KA".to_string(), true),
            ("CL".to_string(), false),
            ("V".to_string(), false),
            ("F".to_string(), false),
        ]
    );
    // Declaring the volume known makes the rest identifiable.
    let mut known_volume = request(StructuralInput::Bolus);
    known_volume.parameters = Some(vec![
        SemanticId("KA".into()),
        SemanticId("CL".into()),
        SemanticId("F".into()),
    ]);
    let report = assess_structural(&plan, &known_volume).unwrap();
    assert!(report.all_locally_identifiable);
}

#[test]
fn a_two_compartment_bolus_model_is_locally_identifiable() {
    let plan = compile(Model {
        parameters: &[
            ("K10", "1/h", 0.3),
            ("K12", "1/h", 0.5),
            ("K21", "1/h", 0.2),
            ("V", "L", 10.0),
        ],
        states: vec![
            (
                "C1",
                add(&[
                    neg(mul(&[add(&[fixed("K10"), fixed("K12")]), state("C1")])),
                    mul(&[fixed("K21"), state("C2")]),
                ]),
            ),
            (
                "C2",
                sub(
                    mul(&[fixed("K12"), state("C1")]),
                    mul(&[fixed("K21"), state("C2")]),
                ),
            ),
        ],
        dose: "C1",
        output: div(state("C1"), fixed("V")),
        output_unit: "mg/L",
        individual: vec![],
        random_effects: vec![],
        covariates: vec![],
    });
    let report = assess_structural(&plan, &request(StructuralInput::Bolus)).unwrap();
    assert_eq!(report.rank, 4);
    assert!(report.all_locally_identifiable);
}

#[test]
fn bellman_and_astrom_elimination_from_both_compartments_is_not_identifiable() {
    // Bellman and Astrom (1970): with elimination from both compartments and the first observed,
    // only k01 + k21, k02 + k12 and k12 k21 are identifiable, so no rate is.
    let plan = compile(Model {
        parameters: &[
            ("K01", "1/h", 0.3),
            ("K21", "1/h", 0.5),
            ("K12", "1/h", 0.2),
            ("K02", "1/h", 0.1),
        ],
        states: vec![
            (
                "X1",
                add(&[
                    neg(mul(&[add(&[fixed("K01"), fixed("K21")]), state("X1")])),
                    mul(&[fixed("K12"), state("X2")]),
                ]),
            ),
            (
                "X2",
                sub(
                    mul(&[fixed("K21"), state("X1")]),
                    mul(&[add(&[fixed("K02"), fixed("K12")]), state("X2")]),
                ),
            ),
        ],
        dose: "X1",
        output: state("X1"),
        output_unit: "mg",
        individual: vec![],
        random_effects: vec![],
        covariates: vec![],
    });
    for input in [StructuralInput::Bolus, StructuralInput::Infusion] {
        let report = assess_structural(&plan, &request(input)).unwrap();
        assert_eq!(report.rank, 3, "{input:?}");
        assert!(report
            .unknowns
            .iter()
            .all(|u| u.status == StructuralStatus::NotLocallyIdentifiable));
        assert!(report.notes.iter().any(|n| n.contains("not generic")));
    }
}

#[test]
fn michaelis_menten_elimination_after_a_known_bolus_is_locally_identifiable() {
    // A' = -VM (A / V) / (KM + A / V); y = A / V.
    let concentration = div(state("A"), fixed("V"));
    let plan = compile(Model {
        parameters: &[("VM", "mg/h", 5.0), ("KM", "mg/L", 2.0), ("V", "L", 10.0)],
        states: vec![(
            "A",
            neg(div(
                mul(&[fixed("VM"), concentration.clone()]),
                add(&[fixed("KM"), concentration.clone()]),
            )),
        )],
        dose: "A",
        output: concentration,
        output_unit: "mg/L",
        individual: vec![],
        random_effects: vec![],
        covariates: vec![],
    });
    let report = assess_structural(&plan, &request(StructuralInput::Bolus)).unwrap();
    assert_eq!(report.rank, 3);
    assert!(report.all_locally_identifiable);
}

#[test]
fn an_unknown_initial_state_is_identified_beside_the_rate() {
    let plan = compile(Model {
        parameters: &[("K", "1/h", 0.4)],
        states: vec![("A", neg(mul(&[fixed("K"), state("A")])))],
        dose: "A",
        output: state("A"),
        output_unit: "mg",
        individual: vec![],
        random_effects: vec![],
        covariates: vec![],
    });
    let mut unknown_start = request(StructuralInput::None);
    unknown_start.unknown_initial_states = vec![SemanticId("A".into())];
    let report = assess_structural(&plan, &unknown_start).unwrap();
    assert!(report.generic_initial_state);
    assert!(report.all_locally_identifiable);
    assert_eq!(report.unknowns[1].kind, StructuralUnknownKind::InitialState);
    // With no input and a zero start the output is identically zero: nothing is identified.
    let report = assess_structural(&plan, &request(StructuralInput::None)).unwrap();
    assert_eq!(report.rank, 0);
}

#[test]
fn known_subexpressions_fold_and_unknown_transcendental_nodes_are_refused() {
    // CL_i = TVCL (WT / 70)^0.75 exp(ETA_CL): the covariate power and the random effect at zero
    // are known constants, so the model is rational in the unknowns.
    let plan = compile(Model {
        parameters: &[("TVCL", "L/h", 3.0), ("V", "L", 20.0)],
        states: vec![(
            "A",
            neg(mul(&[
                div(json!({"op": "individual", "id": "CL"}), fixed("V")),
                state("A"),
            ])),
        )],
        dose: "A",
        output: div(state("A"), fixed("V")),
        output_unit: "mg/L",
        individual: vec![
            json!({"id": "CL", "unit": {"symbol": "L/h"}, "expression": mul(&[
                fixed("TVCL"),
                json!({"op": "pow", "base": div(json!({"op": "covariate", "id": "WT"}), json!({"op": "constant", "value": 70.0})),
                       "exponent": json!({"op": "constant", "value": 0.75})}),
                json!({"op": "exp", "arg": eta("ETA_CL")}),
            ])}),
        ],
        random_effects: vec![
            json!({"id": "OMEGA_CL", "effects": ["ETA_CL"], "covariance": [[0.1]]}),
        ],
        covariates: vec![],
    });
    let missing = assess_structural(&plan, &request(StructuralInput::Bolus)).unwrap_err();
    assert!(missing.to_string().contains("covariate `WT`"), "{missing}");
    let mut with_weight = request(StructuralInput::Bolus);
    with_weight.covariates.insert(SemanticId("WT".into()), 82.0);
    let report = assess_structural(&plan, &with_weight).unwrap();
    assert!(report.all_locally_identifiable);

    // An exponential of the state is not rational: refused by name.
    let plan = compile(Model {
        parameters: &[("K", "mg/h", 0.4), ("S", "mg", 1.0)],
        states: vec![(
            "A",
            neg(mul(&[
                fixed("K"),
                json!({"op": "exp", "arg": div(state("A"), fixed("S"))}),
            ])),
        )],
        dose: "A",
        output: state("A"),
        output_unit: "mg",
        individual: vec![],
        random_effects: vec![],
        covariates: vec![],
    });
    let refused = assess_structural(&plan, &request(StructuralInput::Bolus)).unwrap_err();
    assert!(refused.to_string().contains("`exp`"), "{refused}");
}

#[test]
fn the_same_request_gives_the_same_report() {
    let plan = one_compartment_oral(true);
    let a = assess_structural(&plan, &request(StructuralInput::Bolus)).unwrap();
    let b = assess_structural(&plan, &request(StructuralInput::Bolus)).unwrap();
    assert_eq!(a, b);
    let mut other_seed = request(StructuralInput::Bolus);
    other_seed.seed = 8;
    let c = assess_structural(&plan, &other_seed).unwrap();
    assert_eq!(a.unknowns, c.unknowns);
    assert_eq!(a.rank, c.rank);
}
