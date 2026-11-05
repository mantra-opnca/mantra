use crate::ModelPackage;

const BASE: &str = include_str!("../../../fixtures/one_compartment_oral.model.json");

fn compile(json: &str) -> mantra_types::Result<crate::ExecutableModelPlan> {
    let package: ModelPackage = serde_json::from_str(json).expect("fixture parses");
    package.compile()
}

fn mutate(from: &str, to: &str) -> String {
    assert!(BASE.contains(from), "fixture lacks {from}");
    BASE.replacen(from, to, 1)
}

fn message(json: &str) -> String {
    compile(json).expect_err("must be rejected").to_string()
}

const V_I: &str = r#""id": "V_i", "unit": {"symbol": "L"}"#;

#[test]
fn consistent_units_compile() {
    let plan = compile(BASE).expect("baseline compiles");
    // The fixture's endpoint declares no unit, and that is the only thing left unverified.
    assert_eq!(
        plan.unit_report.unverified,
        vec!["endpoint DV: declares no unit, so its likelihood is not unit-checked".to_string()],
        "{:?}",
        plan.unit_report
    );
}

#[test]
fn empty_and_nonsense_individual_units_are_rejected() {
    let empty = mutate(V_I, r#""id": "V_i", "unit": {"symbol": ""}"#);
    assert!(message(&empty).contains("individual parameter V_i"));
    let nonsense = mutate(V_I, r#""id": "V_i", "unit": {"symbol": "flurble"}"#);
    assert!(message(&nonsense).contains("not valid UCUM"));
}

#[test]
fn declared_unit_must_match_the_expression_including_scale() {
    // V is authored in L; declaring the individual volume in mL is a scale error, not a
    // dimension error, and must still fail because no conversion is inserted.
    let scale = mutate(V_I, r#""id": "V_i", "unit": {"symbol": "mL"}"#);
    let m = message(&scale);
    assert!(m.contains("different scale"), "{m}");
    let dimension = mutate(V_I, r#""id": "V_i", "unit": {"symbol": "h"}"#);
    assert!(message(&dimension).contains("declared"));
}

#[test]
fn mixed_addition_and_transcendental_of_dimensioned_are_rejected() {
    let e = mutate(
        r#"{"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}"#,
        r#"{"op": "exp", "arg": {"op": "fixed", "id": "CL"}}"#,
    );
    assert!(message(&e).contains("exp needs a dimensionless argument"));
    let a = mutate(
        r#"{"op": "multiply", "args": [{"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}"#,
        r#"{"op": "add", "args": [{"op": "fixed", "id": "V"}, {"op": "fixed", "id": "Ka"}]}"#,
    );
    assert!(message(&a).contains("sum mixes"));
}

#[test]
fn component_roles_are_checked() {
    let m = mutate(
        r#""clearance": "CL_i", "volume": "V_i""#,
        r#""clearance": "V_i", "volume": "V_i""#,
    );
    assert!(message(&m).contains("clearance `V_i`"));
    let m = mutate(
        r#""absorption_rate": "Ka_i""#,
        r#""absorption_rate": "V_i""#,
    );
    assert!(message(&m).contains("absorption rate"));
}

#[test]
fn a_rescaled_parameter_without_an_explicit_conversion_is_rejected() {
    let m = mutate(
        r#""id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}"#,
        r#""id": "CL", "value": 4.0, "unit": {"symbol": "mL/min"}"#,
    );
    assert!(message(&m).contains("different scale"));
}

const ENDPOINT: &str = r#""prediction": "central_concentration", "likelihood""#;
const GENERIC: &str = include_str!("../../../fixtures/generic_ode_transit_fixed_n.model.json");
const DERIVATIVE: &str = r#"{"op": "divide", "numerator": {"op": "individual", "id": "CL_i"}, "denominator": {"op": "individual", "id": "V_i"}}"#;

fn with_endpoint_unit(unit: &str) -> String {
    mutate(
        ENDPOINT,
        &format!(
            r#""unit": {{"symbol": "{unit}"}}, "prediction": "central_concentration", "likelihood""#
        ),
    )
}

fn generic(from: &str, to: &str) -> String {
    assert!(GENERIC.contains(from), "generic fixture lacks {from}");
    GENERIC.replacen(from, to, 1)
}

fn with_state_unit(unit: &str) -> String {
    generic(
        r#""dosing": {"#,
        &format!(r#""state_units": {{"Central": {{"symbol": "{unit}"}}}}, "dosing": {{"#),
    )
}

#[test]
fn a_declared_endpoint_unit_checks_the_residual_scale() {
    let ok = compile(&with_endpoint_unit("mg/L")).expect("mg/L matches SIGMA_ADD");
    assert!(ok.unit_report.unverified.is_empty(), "{:?}", ok.unit_report);
    let scale = message(&with_endpoint_unit("ng/mL"));
    assert!(
        scale.contains("additive residual SD") && scale.contains("different scale"),
        "{scale}"
    );
    let dimension = message(&with_endpoint_unit("mg"));
    assert!(dimension.contains("additive residual SD"), "{dimension}");
}

#[test]
fn a_proportional_residual_must_be_a_plain_number() {
    let m = mutate(
        r#""id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}"#,
        r#""id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "mg/L"}"#,
    );
    assert!(message(&m).contains("proportional residual SD"));
}

#[test]
fn generic_ode_derivatives_are_checked_against_declared_state_units() {
    let plan = compile(&with_state_unit("mg")).expect("mg state with a 1/h rate");
    let implied = &plan.unit_report.implied_time_units;
    assert_eq!(implied.len(), 1, "{:?}", plan.unit_report);
    assert!((implied[0].1.scale() - 3600.0).abs() < 1e-9, "{implied:?}");
    // Dropping the volume leaves clearance (L/h) times an amount: not state/time.
    let wrong =
        with_state_unit("mg").replacen(DERIVATIVE, r#"{"op": "individual", "id": "CL_i"}"#, 1);
    let m = message(&wrong);
    assert!(m.contains("derivative must have that per time"), "{m}");
}

#[test]
fn an_undeclared_state_unit_is_reported_not_assumed() {
    let plan = compile(GENERIC).expect("compiles gradually");
    assert!(plan.unit_report.implied_time_units.is_empty());
    assert!(
        plan.unit_report
            .unverified
            .iter()
            .any(|n| n.contains("declares no unit (state_units)")),
        "{:?}",
        plan.unit_report
    );
}

#[test]
fn transit_dosing_roles_and_compartment_predictions_are_checked() {
    let m = generic(r#""rate": "KTR_i""#, r#""rate": "V_i""#);
    assert!(message(&m).contains("transit rate"));
    let with_endpoint = with_state_unit("mg").replacen(
        r#""prediction": {"compartment": {"id": "Central"}}"#,
        r#""unit": {"symbol": "mg/L"}, "prediction": {"compartment": {"id": "Central"}}"#,
        1,
    );
    let m = message(&with_endpoint);
    assert!(m.contains("predicts compartment `Central`"), "{m}");
}

#[test]
fn zero_order_elimination_rate_must_be_an_amount_per_time() {
    let mut value: serde_json::Value = serde_json::from_str(BASE).unwrap();
    let component = &mut value["scientific_model"]["components"][0];
    let volume = component["volume"].clone();
    *component = serde_json::json!({
        "kind": "one_compartment_zero_order_elimination",
        "id": "PK",
        "k0": "V_i",
        "volume": volume,
    });
    let m = message(&value.to_string());
    assert!(m.contains("zero-order elimination rate"), "{m}");
}

fn custom_endpoint(observed: &str, sigma_unit: &str) -> String {
    let mut value: serde_json::Value = serde_json::from_str(BASE).unwrap();
    let model = &mut value["scientific_model"];
    model["parameters"][3]["unit"] = serde_json::json!({"symbol": sigma_unit});
    model["endpoints"][0] = serde_json::json!({
        "id": "DV", "component": "PK", "prediction": "central_concentration",
        "unit": {"symbol": "mg/L"},
        "likelihood": {"kind": "custom", "parameters": ["SIGMA_ADD"],
                        "observed_nll": serde_json::from_str::<serde_json::Value>(observed).unwrap()},
    });
    value.to_string()
}

const RESIDUAL: &str = r#"{"op": "divide",
    "numerator": {"op": "subtract", "left": {"op": "observation"}, "right": {"op": "prediction"}},
    "denominator": {"op": "fixed", "id": "SIGMA_ADD"}}"#;

#[test]
fn a_custom_likelihood_needs_a_standardized_residual_and_a_plain_number() {
    let nll = format!(
        r#"{{"op": "multiply", "args": [{{"op": "constant", "value": 0.5}}, {RESIDUAL}, {RESIDUAL}]}}"#
    );
    compile(&custom_endpoint(&nll, "mg/L")).expect("(y - pred)/sigma is dimensionless");
    let m = message(&custom_endpoint(&nll, "ng/mL"));
    assert!(m.contains("observed_nll") || m.contains("mixes"), "{m}");
    // The normalization `ln(sigma)` of a dimensioned SD is allowed inside a likelihood.
    let with_log = format!(
        r#"{{"op": "add", "args": [{{"op": "log", "arg": {{"op": "fixed", "id": "SIGMA_ADD"}}}}, {{"op": "multiply", "args": [{{"op": "constant", "value": 0.5}}, {RESIDUAL}, {RESIDUAL}]}}]}}"#
    );
    compile(&custom_endpoint(&with_log, "mg/L")).expect("ln of a dimensioned SD is a constant");
    // A bare `y - pred` is a concentration, not a negative log density.
    let bare =
        r#"{"op": "subtract", "left": {"op": "observation"}, "right": {"op": "prediction"}}"#;
    let m = message(&custom_endpoint(bare, "mg/L"));
    assert!(m.contains("negative log density"), "{m}");
}

// ---- expression typing, by an extra individual parameter `X` the component never reads ----------

fn fixed(id: &str) -> serde_json::Value {
    serde_json::json!({"op": "fixed", "id": id})
}

fn constant(value: f64) -> serde_json::Value {
    serde_json::json!({"op": "constant", "value": value})
}

fn op1(op: &str, arg: serde_json::Value) -> serde_json::Value {
    serde_json::json!({"op": op, "arg": arg})
}

fn pow(base: serde_json::Value, exponent: serde_json::Value) -> serde_json::Value {
    serde_json::json!({"op": "pow", "base": base, "exponent": exponent})
}

fn x_model(expression: serde_json::Value, unit: &str) -> String {
    let mut value: serde_json::Value = serde_json::from_str(BASE).unwrap();
    // Dimensioned parameters whose values lie inside every function's domain, for the functions
    // that are evaluated before the units are checked: 0.5 L (W) and 1.5 L (W2).
    for (id, v) in [("W", 0.5), ("W2", 1.5)] {
        value["scientific_model"]["parameters"].as_array_mut().unwrap().push(
            serde_json::json!({"id": id, "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"}),
        );
    }
    value["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({"id": "X", "unit": {"symbol": unit}, "expression": expression}));
    value.to_string()
}

fn accepted(expression: serde_json::Value, unit: &str) -> crate::ExecutableModelPlan {
    compile(&x_model(expression, unit)).unwrap_or_else(|e| panic!("{unit}: {e}"))
}

fn refused(expression: serde_json::Value, unit: &str) -> String {
    message(&x_model(expression, unit))
}

#[test]
fn products_and_quotients_of_units_are_the_units_of_the_result() {
    // CL / V is a rate; V / CL is a time; a literal times a volume is a volume; a literal over a
    // volume is an inverse volume.
    accepted(
        serde_json::json!({"op": "divide", "numerator": fixed("CL"), "denominator": fixed("V")}),
        "1/h",
    );
    accepted(
        serde_json::json!({"op": "divide", "numerator": fixed("V"), "denominator": fixed("CL")}),
        "h",
    );
    accepted(
        serde_json::json!({"op": "multiply", "args": [constant(2.0), fixed("V")]}),
        "L",
    );
    accepted(
        serde_json::json!({"op": "divide", "numerator": constant(2.0), "denominator": fixed("V")}),
        "L-1",
    );
    let wrong = refused(
        serde_json::json!({"op": "divide", "numerator": fixed("CL"), "denominator": fixed("V")}),
        "h",
    );
    assert!(
        wrong.contains("individual parameter X") && wrong.contains("declared"),
        "{wrong}"
    );
}

#[test]
fn a_literal_is_taken_in_the_declared_unit_and_reported_as_such() {
    let plan = accepted(constant(3.0), "L");
    assert!(
        plan.unit_report.unverified.iter().any(|n| n
            == "individual parameter X: a numeric literal is taken to be in the declared unit"),
        "{:?}",
        plan.unit_report
    );
    // A dimensionless declaration needs no such note.
    let plan = accepted(constant(3.0), "1");
    assert!(!plan
        .unit_report
        .unverified
        .iter()
        .any(|n| n.contains("individual parameter X")));
}

#[test]
fn an_undeclared_covariate_unit_is_reported_not_assumed() {
    let plan = accepted(
        serde_json::json!({"op": "multiply", "args": [fixed("V"), {"op": "covariate", "id": "WT"}]}),
        "L",
    );
    let notes = &plan.unit_report.unverified;
    assert!(
        notes
            .iter()
            .any(|n| n == "individual parameter X: covariate `WT` has no declared unit"),
        "{notes:?}"
    );
    assert!(
        notes.iter().any(|n| n
            == "individual parameter X: declared unit not verified (expression depends on undeclared units)"),
        "{notes:?}"
    );
}

fn with_millilitre_volume(expression: serde_json::Value) -> String {
    let mut value: serde_json::Value = serde_json::from_str(BASE).unwrap();
    value["scientific_model"]["parameters"].as_array_mut().unwrap().push(
        serde_json::json!({"id": "V_ML", "value": 5.0, "unit": {"symbol": "mL"}, "domain": "positive", "role": "structural"}),
    );
    value["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({"id": "X", "unit": {"symbol": "L"}, "expression": expression}));
    value.to_string()
}

#[test]
fn sums_extrema_and_selects_need_one_unit_and_say_when_only_the_scale_differs() {
    accepted(
        serde_json::json!({"op": "add", "args": [fixed("V"), fixed("V"), constant(1.0)]}),
        "L",
    );
    let mixed = refused(
        serde_json::json!({"op": "add", "args": [fixed("V"), fixed("CL")]}),
        "L",
    );
    assert!(mixed.contains("sum mixes"), "{mixed}");
    assert!(
        !mixed.contains("same dimension, different scale"),
        "{mixed}"
    );
    // A volume in L and a volume in mL differ by scale alone, and the message says so.
    let scale = message(&with_millilitre_volume(
        serde_json::json!({"op": "add", "args": [fixed("V"), fixed("V_ML")]}),
    ));
    assert!(
        scale.contains("sum mixes")
            && scale.contains("same dimension, different scale: convert explicitly"),
        "{scale}"
    );
    for op in ["min", "max"] {
        accepted(
            serde_json::json!({"op": op, "left": fixed("V"), "right": fixed("V")}),
            "L",
        );
        let bad = refused(
            serde_json::json!({"op": op, "left": fixed("V"), "right": fixed("CL")}),
            "L",
        );
        assert!(bad.contains("difference/extremum mixes"), "{op}: {bad}");
    }
    let bad = refused(
        serde_json::json!({"op": "subtract", "left": fixed("V"), "right": fixed("Ka")}),
        "L",
    );
    assert!(bad.contains("difference/extremum mixes"), "{bad}");
}

#[test]
fn pass_through_operators_keep_the_unit_and_roots_halve_it() {
    for op in ["abs", "negate", "relu"] {
        accepted(op1(op, fixed("V")), "L");
    }
    // sqrt(V * V) is a volume again.
    let square = serde_json::json!({"op": "multiply", "args": [fixed("V"), fixed("V")]});
    accepted(op1("sqrt", square), "L");
    // The cube root of a volume (dm^3) is a length (dm).
    accepted(pow(fixed("V"), constant(1.0 / 3.0)), "dm");
    // sqrt of a volume is not a unit of the system.
    let bad = refused(op1("sqrt", fixed("V")), "L");
    assert!(bad.contains("individual parameter X"), "{bad}");
}

#[test]
fn powers_need_a_dimensionless_literal_exponent_unless_the_base_is_a_plain_number() {
    accepted(pow(fixed("V"), constant(2.0)), "L2");
    accepted(pow(fixed("CL"), constant(-1.0)), "h/L");
    let eta = serde_json::json!({"op": "random_effect", "id": "ETA_CL"});
    // A number to a computed power is a number.
    accepted(pow(constant(2.0), op1("exp", eta.clone())), "1");
    // A dimensioned base to a computed power has no unit.
    let bad = refused(pow(fixed("V"), op1("exp", eta)), "L");
    assert!(
        bad.contains("a power of") && bad.contains("needs a literal exponent"),
        "{bad}"
    );
    // The exponent itself must be dimensionless.
    let bad = refused(pow(fixed("V"), fixed("Ka")), "L");
    assert!(
        bad.contains("power exponent needs a dimensionless argument"),
        "{bad}"
    );
    // (x / literal)^p is the normalization idiom: dimensionless, and reported as assumed.
    let normalized = pow(
        serde_json::json!({"op": "divide", "numerator": fixed("V"), "denominator": constant(70.0)}),
        constant(0.75),
    );
    let plan = accepted(normalized, "1");
    assert!(
        plan.unit_report
            .unverified
            .iter()
            .any(|n| n.contains("normalizing literal in a fractional power")),
        "{:?}",
        plan.unit_report
    );
    // Without the literal denominator a fractional power of a volume is not valid.
    let bad = refused(pow(fixed("V"), constant(0.75)), "1");
    assert!(
        bad.contains("fractional power 0.75 of") && bad.contains("is not dimensionally valid"),
        "{bad}"
    );
}

#[test]
fn transcendental_functions_name_themselves_when_they_refuse_a_dimensioned_argument() {
    for (op, name) in [
        ("sin", "trigonometric function"),
        ("cos", "trigonometric function"),
        ("tan", "trigonometric function"),
        ("asin", "inverse trigonometric function"),
        ("acos", "inverse trigonometric function"),
        ("atan", "inverse trigonometric function"),
        ("sinh", "hyperbolic function"),
        ("cosh", "hyperbolic function"),
        ("tanh", "hyperbolic function"),
        ("asinh", "inverse hyperbolic function"),
        ("acosh", "inverse hyperbolic function"),
        ("atanh", "inverse hyperbolic function"),
        ("logit", "logit"),
        ("expit", "expit"),
        ("log1p", "log1p/expm1"),
        ("expm1", "log1p/expm1"),
        ("softplus", "softplus"),
        ("lgamma", "special function"),
        ("digamma", "special function"),
        ("erf", "special function"),
        ("log", "log"),
    ] {
        let argument = if op == "acosh" {
            fixed("W2")
        } else {
            fixed("W")
        };
        let bad = refused(op1(op, argument), "1");
        assert!(
            bad.contains(&format!("{name} needs a dimensionless argument")),
            "{op}: {bad}"
        );
        // The same function of a plain number is a plain number.
        accepted(
            op1(op, constant(if op == "acosh" { 1.5 } else { 0.5 })),
            "1",
        );
    }
}

#[test]
fn a_scaled_dimensionless_unit_is_not_a_plain_number() {
    let mut value: serde_json::Value = serde_json::from_str(BASE).unwrap();
    value["scientific_model"]["parameters"].as_array_mut().unwrap().push(
        serde_json::json!({"id": "PCT", "value": 5.0, "unit": {"symbol": "%"}, "domain": "positive", "role": "structural"}),
    );
    value["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({"id": "X", "unit": {"symbol": "1"}, "expression": op1("exp", fixed("PCT"))}));
    let bad = message(&value.to_string());
    assert!(
        bad.contains("exp needs a plain dimensionless argument, found a scaled unit"),
        "{bad}"
    );
}

/// The special functions are legal only inside likelihood expressions, so their argument units
/// are checked through a custom likelihood whose scale `SIGMA_ADD` is declared in `sigma_unit`.
fn nll_message(observed: serde_json::Value, sigma_unit: &str) -> String {
    message(&custom_endpoint(&observed.to_string(), sigma_unit))
}

fn nll_accepted(observed: serde_json::Value) {
    compile(&custom_endpoint(&observed.to_string(), "mg/L"))
        .unwrap_or_else(|e| panic!("{observed}: {e}"));
}

#[test]
fn special_function_arguments_must_be_dimensionless() {
    let sigma = || fixed("SIGMA_ADD");
    let pair = |op: &str, a: &str, b: &str, first: serde_json::Value, second: serde_json::Value| serde_json::json!({"op": op, a: first, b: second});
    let bad = nll_message(
        pair("lbeta", "left", "right", sigma(), constant(2.0)),
        "mg/L",
    );
    assert!(
        bad.contains("lbeta needs a dimensionless argument"),
        "{bad}"
    );
    nll_accepted(pair("lbeta", "left", "right", constant(1.5), constant(2.0)));
    for op in ["lgamma_p", "lgamma_q", "ln_lgamma_p", "ln_lgamma_q"] {
        let bad = nll_message(pair(op, "a", "x", constant(2.0), sigma()), "mg/L");
        assert!(
            bad.contains("incomplete gamma needs a dimensionless argument"),
            "{op}: {bad}"
        );
        nll_accepted(pair(op, "a", "x", constant(2.0), constant(1.0)));
    }
    let bad = nll_message(
        pair("ln_skew_normal_cdf", "z", "alpha", sigma(), constant(1.0)),
        "mg/L",
    );
    assert!(
        bad.contains("skew-normal cdf needs a dimensionless argument"),
        "{bad}"
    );
    nll_accepted(pair(
        "ln_skew_normal_cdf",
        "z",
        "alpha",
        constant(0.3),
        constant(1.0),
    ));
    for op in ["lgamma_ix", "ln_lgamma_ix"] {
        let incomplete_beta = |x: serde_json::Value| serde_json::json!({"op": op, "x": x, "a": constant(2.0), "b": constant(3.0)});
        let bad = nll_message(incomplete_beta(sigma()), "mg/L");
        assert!(
            bad.contains("incomplete beta needs a dimensionless argument"),
            "{op}: {bad}"
        );
        nll_accepted(incomplete_beta(constant(0.5)));
    }
    let lse = |args: Vec<serde_json::Value>| serde_json::json!({"op": "logsumexp", "args": args});
    let bad = nll_message(lse(vec![constant(1.0), sigma()]), "mg/L");
    assert!(
        bad.contains("logsumexp needs a dimensionless argument"),
        "{bad}"
    );
    nll_accepted(lse(vec![constant(1.0), constant(2.0)]));
    let box_cox = |lambda: serde_json::Value, arg: serde_json::Value| serde_json::json!({"op": "box_cox", "lambda": lambda, "arg": arg});
    let bad = nll_message(box_cox(constant(0.5), sigma()), "mg/L");
    assert!(
        bad.contains("box_cox argument needs a dimensionless argument"),
        "{bad}"
    );
    let bad = nll_message(box_cox(sigma(), constant(2.0)), "mg/L");
    assert!(
        bad.contains("box_cox lambda needs a dimensionless argument"),
        "{bad}"
    );
    nll_accepted(box_cox(constant(0.5), constant(2.0)));
}

#[test]
fn select_branches_in_a_likelihood_must_agree_in_unit() {
    // The scale is declared in mg while the endpoint is in mg/L: the two branches differ.
    let select = |then: serde_json::Value, otherwise: serde_json::Value| {
        serde_json::json!({"op": "select", "cmp": "gt", "lhs": {"op": "observation"},
                           "rhs": constant(0.0), "then": then, "otherwise": otherwise})
    };
    let bad = nll_message(
        select(fixed("SIGMA_ADD"), serde_json::json!({"op": "observation"})),
        "mg",
    );
    assert!(bad.contains("select branches mixes"), "{bad}");
}

// ---- structural roles of each built-in component, by mutating its fixture ----------------------

fn fixture_value(name: &str) -> serde_json::Value {
    let path = format!(
        "{}/../../fixtures/{name}.model.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn fixture_message(name: &str, edit: impl FnOnce(&mut serde_json::Value)) -> String {
    let mut value = fixture_value(name);
    edit(&mut value["scientific_model"]);
    message(&value.to_string())
}

fn fixture_compiles(name: &str, edit: impl FnOnce(&mut serde_json::Value)) {
    let mut value = fixture_value(name);
    edit(&mut value["scientific_model"]);
    compile(&value.to_string()).unwrap_or_else(|e| panic!("{name}: {e}"));
}

#[test]
fn a_mammillary_component_checks_every_clearance_and_volume_it_names() {
    let two = "mammillary_two_compartment";
    fixture_compiles(two, |_| {});
    for (field, wrong, role) in [
        ("central_clearance", "V_i", "central clearance `V_i`"),
        ("central_volume", "CL_i", "central volume `CL_i`"),
    ] {
        let m = fixture_message(two, |model| {
            model["components"][0][field] = serde_json::json!(wrong);
        });
        assert!(
            m.contains("component PK:") && m.contains(role),
            "{field}: {m}"
        );
    }
    let m = fixture_message(two, |model| {
        model["components"][0]["peripherals"][0]["clearance"] = serde_json::json!("V2_i");
    });
    assert!(m.contains("peripheral clearance `V2_i`"), "{m}");
    let m = fixture_message(two, |model| {
        model["components"][0]["peripherals"][0]["volume"] = serde_json::json!("Q1_i");
    });
    assert!(m.contains("peripheral volume `Q1_i`"), "{m}");
}

#[test]
fn michaelis_menten_needs_a_volume_and_a_first_order_ratio_of_its_rate_to_its_constant() {
    let name = "one_compartment_michaelis_menten_multi_dose";
    fixture_compiles(name, |_| {});
    let m = fixture_message(name, |model| {
        model["components"][0]["volume"] = serde_json::json!("Km_i");
    });
    assert!(m.contains("component PK: volume `Km_i`"), "{m}");
    // Vmax (mg/h) over a volume (L) is not a rate constant.
    let m = fixture_message(name, |model| {
        model["components"][0]["km"] = serde_json::json!("V_i");
    });
    assert!(
        m.contains("component PK: vmax/km has") && m.contains("but must have"),
        "{m}"
    );
}

#[test]
fn a_matrix_exponential_needs_a_rate_per_time_on_every_transfer_and_elimination() {
    let name = "two_compartment_matrix_exponential";
    fixture_compiles(name, |_| {});
    let m = fixture_message(name, |model| {
        model["components"][0]["transfers"][1]["rate"] = serde_json::json!("CL_i");
    });
    assert!(m.contains("transfer rate `CL_i`"), "{m}");
    let m = fixture_message(name, |model| {
        model["components"][0]["eliminations"][0]["rate"] = serde_json::json!("V1_i");
    });
    assert!(m.contains("elimination rate `V1_i`"), "{m}");
}

#[test]
fn zero_order_elimination_needs_a_volume() {
    let m = fixture_message(
        "one_compartment_zero_order_elimination_multi_dose",
        |model| {
            model["components"][0]["volume"] = serde_json::json!("K0_i");
        },
    );
    assert!(m.contains("component PK: volume `K0_i`"), "{m}");
}

#[test]
fn a_generic_ode_solve_has_one_time_unit_across_its_declared_states() {
    let name = "generic_ode_multi_route";
    let all_mg = |model: &mut serde_json::Value| {
        model["components"][0]["state_units"] = serde_json::json!({
            "Depot": {"symbol": "mg"}, "Central": {"symbol": "mg"}, "Peripheral": {"symbol": "mg"}});
    };
    fixture_compiles(name, all_mg);
    // Decouple the three states and give the absorption rate a per-minute unit: the depot's
    // derivative then implies minutes while the others imply hours.
    let m = fixture_message(name, |model| {
        all_mg(model);
        for parameter in ["parameters", "individual_parameters"] {
            for entry in model[parameter].as_array_mut().unwrap() {
                if entry["id"] == "Ka" || entry["id"] == "Ka_i" {
                    entry["unit"] = serde_json::json!({"symbol": "1/min"});
                }
            }
        }
        let rate = |id: &str, state: &str| {
            serde_json::json!({"op": "negate", "arg": {"op": "multiply", "args": [
                {"op": "individual", "id": id}, {"op": "state", "id": state}]}})
        };
        model["components"][0]["derivatives"] = serde_json::json!([
            rate("Ka_i", "Depot"),
            rate("k10_i", "Central"),
            rate("k21_i", "Peripheral")
        ]);
    });
    assert!(
        m.contains("one solve has one time unit") && m.contains("generic_ode PK: d(Central)/dt"),
        "{m}"
    );
    // A state in mg whose derivative is a rate constant (1/h) alone is not an amount per time.
    let m = fixture_message(name, |model| {
        all_mg(model);
        model["components"][0]["derivatives"][0] = serde_json::json!(
            {"op": "negate", "arg": {"op": "individual", "id": "Ka_i"}});
    });
    assert!(
        m.contains("generic_ode PK: d(Depot)/dt")
            && m.contains("derivative must have that per time"),
        "{m}"
    );
}

fn dose_value_model(slot: &str, unit: &str) -> String {
    let mut value = fixture_value("one_compartment_oral");
    let model = &mut value["scientific_model"];
    model["individual_parameters"].as_array_mut().unwrap().push(
        serde_json::json!({"id": "D_i", "unit": {"symbol": unit}, "expression": constant(1.0)}),
    );
    model["dose_values"] = serde_json::json!({ slot: {"source": "individual", "id": "D_i"} });
    value.to_string()
}

#[test]
fn a_model_level_dose_value_must_have_the_dimension_of_the_quantity_it_supplies() {
    for (slot, good, bad) in [
        ("amount", "mg", "L"),
        ("rate", "mg/h", "mg"),
        ("duration", "h", "mg"),
        ("lag", "min", "L"),
        ("bioavailability", "1", "h"),
    ] {
        compile(&dose_value_model(slot, good)).unwrap_or_else(|e| panic!("{slot} in {good}: {e}"));
        let m = message(&dose_value_model(slot, bad));
        assert!(
            m.contains(&format!("dose_values.{slot}"))
                && m.contains(&format!("which is not a valid {slot}")),
            "{slot}: {m}"
        );
    }
}

#[test]
fn a_custom_likelihoods_weight_and_expected_value_are_checked_against_the_endpoint_unit() {
    // The density itself is a plain number whatever the scale is declared in, so that only the
    // slot under test can fail.
    let nll = r#"{"op": "constant", "value": 1.0}"#;
    let with = |extra: &str, sigma_unit: &str| {
        let mut value: serde_json::Value =
            serde_json::from_str(&custom_endpoint(nll, sigma_unit)).unwrap();
        let likelihood = &mut value["scientific_model"]["endpoints"][0]["likelihood"];
        for (key, expression) in
            serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(extra).unwrap()
        {
            likelihood[key] = expression;
        }
        value.to_string()
    };
    // 1 / sigma^2 is the weight of a prediction in mg/L when sigma is in mg/L.
    let weight = r#"{"fisher_weight": {"op": "divide", "numerator": {"op": "constant", "value": 1.0},
        "denominator": {"op": "multiply", "args": [{"op": "fixed", "id": "SIGMA_ADD"}, {"op": "fixed", "id": "SIGMA_ADD"}]}}}"#;
    compile(&with(weight, "mg/L")).expect("1 / sigma^2 has the right unit");
    // A weight that is a bare concentration has the wrong unit.
    let wrong = r#"{"fisher_weight": {"op": "fixed", "id": "SIGMA_ADD"}}"#;
    let m = message(&with(wrong, "mg/L"));
    assert!(
        m.contains("fisher_weight") && m.contains("the Fisher weight of the prediction must have"),
        "{m}"
    );
    // E[Y] must be in the endpoint's unit.
    let expected = r#"{"expected_observation": {"op": "fixed", "id": "SIGMA_ADD"}}"#;
    compile(&with(expected, "mg/L")).expect("a concentration is the endpoint's unit");
    let m = message(&with(expected, "mg"));
    assert!(
        m.contains("expected_observation against the endpoint unit"),
        "{m}"
    );
    // Every censored slot is a negative log density, a plain number.
    for slot in [
        "censored_nll",
        "right_censored_nll",
        "interval_censored_nll",
    ] {
        let bare = format!(r#"{{"{slot}": {{"op": "lloq"}}}}"#);
        let m = message(&with(&bare, "mg/L"));
        assert!(
            m.contains(&format!("{slot} (a negative log density)")),
            "{slot}: {m}"
        );
    }
}

// ---- declared unit definitions (issue #240) -------------------------------------------------------

const OPIOIDS: &str = include_str!("../../../fixtures/opioids.unit-definitions.json");

fn cf(from: &str, to: &str) -> serde_json::Value {
    serde_json::json!({"op": "conversion_factor", "from": {"symbol": from}, "to": {"symbol": to}})
}

/// The base fixture with the opioid definitions, `parameters` added (id, value, unit) and `V_i`
/// replaced by `volume` when one is given.
fn opioid_model(
    parameters: &[(&str, f64, &str)],
    x: Option<(serde_json::Value, &str)>,
    volume: Option<serde_json::Value>,
) -> String {
    let mut value: serde_json::Value = serde_json::from_str(BASE).unwrap();
    let model = &mut value["scientific_model"];
    model["unit_definitions"] = serde_json::from_str(OPIOIDS).unwrap();
    for (id, v, unit) in parameters {
        model["parameters"].as_array_mut().unwrap().push(serde_json::json!(
            {"id": id, "value": v, "unit": {"symbol": unit}, "domain": "positive", "role": "structural"}
        ));
    }
    if let Some((expression, unit)) = x {
        model["individual_parameters"].as_array_mut().unwrap().push(
            serde_json::json!({"id": "X", "unit": {"symbol": unit}, "expression": expression}),
        );
    }
    if let Some(expression) = volume {
        let v_i = model["individual_parameters"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|p| p["id"] == "V_i")
            .unwrap();
        v_i["expression"] = expression;
    }
    value.to_string()
}

fn sum(a: serde_json::Value, b: serde_json::Value) -> serde_json::Value {
    serde_json::json!({"op": "add", "args": [a, b]})
}

fn product(args: Vec<serde_json::Value>) -> serde_json::Value {
    serde_json::json!({"op": "multiply", "args": args})
}

const OPIOID_DOSES: [(&str, f64, &str); 3] = [
    ("MOR", 10.0, "mg{morphine}"),
    ("HYD", 2.0, "mg{hydromorphone}"),
    ("PLAIN", 1.0, "mg"),
];

#[test]
fn masses_of_two_declared_substances_never_add() {
    let both = message(&opioid_model(
        &OPIOID_DOSES,
        Some((sum(fixed("MOR"), fixed("HYD")), "mg{morphine}")),
        None,
    ));
    assert!(both.contains("individual parameter X"), "{both}");
    // A tagged and an untagged mass do not add either: declare the substance.
    let untagged = message(&opioid_model(
        &OPIOID_DOSES,
        Some((sum(fixed("MOR"), fixed("PLAIN")), "mg{morphine}")),
        None,
    ));
    assert!(untagged.contains("individual parameter X"), "{untagged}");
    // Through the declared equivalence they do, in morphine.
    compile(&opioid_model(
        &OPIOID_DOSES,
        Some((
            sum(
                fixed("MOR"),
                product(vec![fixed("HYD"), cf("mg{hydromorphone}", "mg{morphine}")]),
            ),
            "mg{morphine}",
        )),
        None,
    ))
    .expect("morphine equivalents add");
    // Converted the wrong way round, the sum is in hydromorphone and refused against morphine.
    let backwards = message(&opioid_model(
        &OPIOID_DOSES,
        Some((
            sum(
                fixed("MOR"),
                product(vec![fixed("HYD"), cf("mg{morphine}", "mg{hydromorphone}")]),
            ),
            "mg{morphine}",
        )),
        None,
    ));
    assert!(backwards.contains("individual parameter X"), "{backwards}");
}

#[test]
fn an_estimated_relative_potency_is_a_parameter_with_a_substance_ratio_unit() {
    // Q1 of issue #240: a definition is fixed; a potency to estimate is an ordinary parameter.
    let mut parameters = OPIOID_DOSES.to_vec();
    parameters.push(("POT", 4.0, "mg{morphine}/mg{hydromorphone}"));
    compile(&opioid_model(
        &parameters,
        Some((
            sum(fixed("MOR"), product(vec![fixed("POT"), fixed("HYD")])),
            "mg{morphine}",
        )),
        None,
    ))
    .expect("an estimated potency types");
}

#[test]
fn a_conversion_factor_is_its_declared_value_in_its_declared_direction() {
    // V_i = V * factor(mg{oxycodone} -> umol{morphine}) * Q, with Q = 1 mg{oxycodone}/umol{morphine}:
    // the volume is V times the factor, 1.5 (mass basis) times 1000 / 285.34 umol per mg.
    let plan = compile(&opioid_model(
        &[("Q", 1.0, "mg{oxycodone}/umol{morphine}")],
        None,
        Some(product(vec![
            fixed("V"),
            cf("mg{oxycodone}", "umol{morphine}"),
            fixed("Q"),
            serde_json::json!({"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}),
        ])),
    ))
    .expect("compiles");
    let volume = plan.individual_values(&[0.0; 3]).unwrap().volume.value;
    let expected = 20.0 * 1.5 * 1000.0 / 285.34;
    assert!(
        (volume / expected - 1.0).abs() < 1e-12,
        "{volume} against {expected}"
    );
    // The plan keeps the authored leaf: the package and its hash are what was written.
    assert!(serde_json::to_string(&plan.model)
        .unwrap()
        .contains("conversion_factor"));
}

#[test]
fn a_conversion_factor_over_an_undeclared_substance_is_refused_by_name() {
    let refused = message(&opioid_model(
        &OPIOID_DOSES,
        Some((
            product(vec![fixed("MOR"), cf("mg{codeine}", "mg{morphine}")]),
            "mg{morphine}",
        )),
        None,
    ));
    assert!(refused.contains("conversion_factor"), "{refused}");
    // Two substances neither of which is the other's reference never convert.
    let refused = message(&opioid_model(
        &OPIOID_DOSES,
        Some((
            product(vec![fixed("HYD"), cf("mg{hydromorphone}", "mg{oxycodone}")]),
            "mg{oxycodone}",
        )),
        None,
    ));
    assert!(refused.contains("conversion_factor"), "{refused}");
}

#[test]
fn a_ucum_conversion_factor_needs_no_definitions() {
    let plan = accepted(product(vec![fixed("V"), cf("L", "mL")]), "mL");
    assert!(plan.unit_report.ignored_annotations.is_empty());
}

#[test]
fn an_undeclared_annotation_is_read_as_nothing_and_listed() {
    let plan = accepted(product(vec![fixed("V"), constant(2.0)]), "L{tank}");
    assert_eq!(
        plan.unit_report.ignored_annotations,
        vec!["individual parameter X: `{tank}` in `L{tank}`".to_string()],
    );
    // Declared definitions do not change that: `tank` is not a declared substance.
    let plan = compile(&opioid_model(
        &[],
        Some((product(vec![fixed("V"), constant(2.0)]), "L{tank}")),
        None,
    ))
    .unwrap();
    assert_eq!(plan.unit_report.ignored_annotations.len(), 1);
}

#[test]
fn a_package_with_unit_definitions_hashes_them() {
    let package = |json: &str| serde_json::from_str::<ModelPackage>(json).unwrap();
    let plain = package(BASE).semantic_hash().unwrap();
    let declared = package(&opioid_model(&[], None, None))
        .semantic_hash()
        .unwrap();
    assert_ne!(plain, declared);
}

#[test]
fn a_molar_factor_of_one_substance_never_applies_to_another() {
    // `nmol{morphine}/mg{morphine}` keeps its substance: morphine's molar mass turns an
    // oxycodone mass, or an untagged one, into nothing the model declares.
    let parameters = [("OXY", 3.0, "mg{oxycodone}"), ("PLAIN", 1.0, "mg")];
    for (dose, unit) in [("OXY", "nmol{oxycodone}"), ("PLAIN", "nmol")] {
        let refused = message(&opioid_model(
            &parameters,
            Some((
                product(vec![fixed(dose), cf("mg{morphine}", "nmol{morphine}")]),
                unit,
            )),
            None,
        ));
        assert!(
            refused.contains("individual parameter X"),
            "{dose}: {refused}"
        );
    }
    compile(&opioid_model(
        &parameters,
        Some((
            product(vec![fixed("OXY"), cf("mg{oxycodone}", "nmol{oxycodone}")]),
            "nmol{oxycodone}",
        )),
        None,
    ))
    .expect("oxycodone's own molar mass");
}
