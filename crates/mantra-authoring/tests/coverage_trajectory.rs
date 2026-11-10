//! `add_trajectory` (issue #216) on the shapes its in-file tests leave out: the refusals of every
//! form's parameter count, a spline's knots, a log-scale measurement, a doubled, chart-entry or
//! non-positive random effect, a doubled id and a closed-form component; and the subject blocks it
//! writes into — none (a new block), one without a block-diagonal structure, one held by its
//! Cholesky factor, two (refused) and one whose covariance does not match its effects (refused).

use mantra_authoring::{apply_operations, Gate, TransformError, TransformOperation, Transformed};
use serde_json::{json, Value};

/// A one-compartment `generic_ode` PK whose clearance and volume read body weight `BW` as data.
fn pk() -> Value {
    let path = format!(
        "{}/../../validation/frem/longitudinal/fixtures/weight_pk/pk_interpolated.model.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn oral() -> Value {
    let path = format!(
        "{}/../../fixtures/one_compartment_oral.model.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn parameter(id: &str, value: f64, unit: &str, domain: &str) -> Value {
    json!({"id": id, "value": value, "unit": unit, "domain": domain})
}

/// A linear trajectory in `BW` with one multiplicative effect on its intercept.
fn linear() -> Value {
    json!({
        "kind": "add_trajectory",
        "covariate": "BW",
        "curve": "BW_i",
        "unit": "kg",
        "clock": {"op": "time", "unit": {"symbol": "h"}},
        "form": {"kind": "linear"},
        "parameters": [
            parameter("BW0", 3.2, "kg", "positive"),
            parameter("BWSLOPE", 0.001, "kg/h", "real"),
        ],
        "random_effects": [
            {"parameter": "BW0", "effect": "ETA_BW0", "variance": 0.01, "entry": "multiplicative"}
        ],
        "measurement": {"scale": "identity",
                        "error": {"id": "SIGMA_BW", "value": 0.1, "unit": "kg",
                                  "domain": "positive"}},
        "output": "BW_OUT",
        "endpoint": "BW_OBS",
        "domain": "positive",
        "window": {"start": 0.0, "end": 672.0},
        "time_origin": 0.0,
        "structural_parameters": ["BWCL", "BWV"],
        "replace_covariate_reads": true
    })
}

fn run(source: &Value, operation: Value, gate: Gate) -> Result<Transformed, TransformError> {
    let operation: TransformOperation = serde_json::from_value(operation).unwrap();
    apply_operations(&serde_json::to_vec(source).unwrap(), &[operation], gate)
}

fn refusal(source: &Value, operation: Value) -> String {
    let error = run(source, operation, Gate::Load).expect_err("the trajectory is refused");
    assert_eq!(error.operation, Some(0), "{error}");
    error.message
}

fn document(transformed: &Transformed) -> Value {
    serde_json::from_slice(&transformed.bytes).unwrap()
}

#[test]
fn every_form_names_itself_and_its_slots_when_the_parameter_count_is_wrong() {
    let cases = [
        (
            json!({"kind": "linear"}),
            "a linear trajectory takes 2 parameters (intercept, slope), got 1",
        ),
        (
            json!({"kind": "exponential"}),
            "exponential trajectory takes 3 parameters (initial, asymptote, rate), got 1",
        ),
        (
            json!({"kind": "logistic"}),
            "logistic trajectory takes 4 parameters (lower, upper, rate, midpoint), got 1",
        ),
        (
            json!({"kind": "restricted_cubic_spline", "knots": [0.0, 100.0, 200.0, 400.0, 672.0]}),
            "restricted_cubic_spline trajectory takes 5 parameters \
             (intercept, slope, spline_1, spline_2, spline_3), got 1",
        ),
    ];
    for (form, needle) in cases {
        let mut op = linear();
        op["form"] = form;
        op["parameters"] = json!([parameter("BW0", 3.2, "kg", "positive")]);
        let message = refusal(&pk(), op);
        assert!(message.contains(needle), "expected `{needle}` in {message}");
        assert!(message.starts_with("add_trajectory: "), "{message}");
    }
}

#[test]
fn a_spline_needs_three_increasing_finite_knots() {
    let mut op = linear();
    op["form"] = json!({"kind": "restricted_cubic_spline", "knots": [0.0, 672.0]});
    let message = refusal(&pk(), op);
    assert!(
        message.contains("needs at least three knots, got 2"),
        "{message}"
    );
    for knots in [json!([0.0, 336.0, 336.0]), json!([0.0, 500.0, 300.0])] {
        let mut op = linear();
        op["form"] = json!({"kind": "restricted_cubic_spline", "knots": knots});
        let message = refusal(&pk(), op);
        assert!(
            message.contains("knots must be finite and increasing"),
            "{message}"
        );
    }
}

#[test]
fn a_log_scale_measurement_needs_a_positive_domain_and_writes_a_log_normal_endpoint() {
    let mut op = linear();
    op["measurement"]["scale"] = json!("log");
    op["domain"] = json!("real");
    let message = refusal(&pk(), op.clone());
    assert!(
        message.contains("a trajectory measured on the log scale has domain `positive`"),
        "{message}"
    );
    op["domain"] = json!("positive");
    let written = document(&run(&pk(), op, Gate::Compile).unwrap());
    let endpoint = written["scientific_model"]["endpoints"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["id"] == "BW_OBS")
        .unwrap()
        .clone();
    assert_eq!(endpoint["likelihood"]["kind"], "log_normal");
    assert_eq!(endpoint["likelihood"]["sigma_log"], "SIGMA_BW");
}

#[test]
fn a_trajectory_random_effect_is_one_per_parameter_off_the_chart_with_a_positive_variance() {
    let mut doubled = linear();
    doubled["random_effects"].as_array_mut().unwrap().push(
        json!({"parameter": "BW0", "effect": "ETA_BW1", "variance": 0.02,
                     "entry": "additive"}),
    );
    let message = refusal(&pk(), doubled);
    assert!(
        message.contains("parameter `BW0` carries more than one random effect"),
        "{message}"
    );

    let mut chart = linear();
    chart["random_effects"][0]["entry"] = json!("chart");
    let message = refusal(&pk(), chart);
    assert!(
        message.contains("a chart entry belongs to `bounded_variability`"),
        "{message}"
    );

    for variance in [json!(0.0), json!(-0.5)] {
        let mut op = linear();
        op["random_effects"][0]["variance"] = variance;
        let message = refusal(&pk(), op);
        assert!(
            message.contains("which is not positive and finite"),
            "{message}"
        );
    }
}

#[test]
fn an_id_the_trajectory_names_twice_is_refused() {
    let mut op = linear();
    op["output"] = json!("BW_OBS");
    let message = refusal(&pk(), op);
    assert!(
        message.contains("`BW_OBS` is named twice by the trajectory"),
        "{message}"
    );
}

#[test]
fn a_closed_form_component_cannot_read_a_curve() {
    let mut op = linear();
    op["covariate"] = json!("WT");
    op["replace_covariate_reads"] = json!(false);
    op["structural_parameters"] = json!([]);
    let message = refusal(&oral(), op);
    assert!(
        message.contains("a curve trajectory is read by a `generic_ode`"),
        "{message}"
    );
}

#[test]
fn an_additive_effect_is_added_to_its_parameter() {
    let mut op = linear();
    op["random_effects"][0]["entry"] = json!("additive");
    let written = document(&run(&pk(), op, Gate::Compile).unwrap());
    let curve = written["scientific_model"]["individual_parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "BW_i")
        .unwrap()["expression"]
        .clone();
    assert_eq!(
        curve["args"][0],
        json!({"op": "add", "args": [{"op": "fixed", "id": "BW0"},
                                     {"op": "random_effect", "id": "ETA_BW0"}]})
    );
}

/// The PK model without random effects: every read of one becomes zero.
fn without_random_effects() -> Value {
    fn zero(value: &mut Value) {
        match value {
            Value::Object(map) if map.get("op") == Some(&json!("random_effect")) => {
                *value = json!({"op": "constant", "value": 0.0});
            }
            Value::Object(map) => map.values_mut().for_each(zero),
            Value::Array(items) => items.iter_mut().for_each(zero),
            _ => {}
        }
    }
    let mut model = pk();
    zero(&mut model["scientific_model"]);
    model["scientific_model"]["random_effects"] = json!([]);
    model
}

#[test]
fn a_model_without_a_subject_block_gets_one_named_for_the_curve() {
    let source = without_random_effects();
    let transformed = run(&source, linear(), Gate::Load).unwrap();
    // The source had no subject block, which the compiler refuses; the result has one.
    assert!(transformed.compiles, "{:?}", transformed.compile_error);
    let written = document(&transformed);
    let blocks = written["scientific_model"]["random_effects"]
        .as_array()
        .unwrap();
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0]["id"], "BW_i_IIV");
    assert_eq!(blocks[0]["effects"], json!(["ETA_BW0"]));
    assert_eq!(blocks[0]["covariance"], json!([[0.01]]));
    assert!(blocks[0].get("structure").is_none(), "{}", blocks[0]);

    let mut associated = linear();
    associated["associated_effects"] = json!(["ETA_CL"]);
    let message = refusal(&source, associated);
    assert!(
        message.contains("the model has no subject block holding the associated effects"),
        "{message}"
    );
}

#[test]
fn a_trajectory_without_effects_writes_no_block_and_cannot_associate() {
    let mut op = linear();
    op["random_effects"] = json!([]);
    op["associated_effects"] = json!(["ETA_CL"]);
    let message = refusal(&pk(), op.clone());
    assert!(
        message.contains("a trajectory without random effects has nothing to associate with"),
        "{message}"
    );
    op["associated_effects"] = json!([]);
    let written = document(&run(&pk(), op, Gate::Load).unwrap());
    let block = &written["scientific_model"]["random_effects"][0];
    assert_eq!(block["effects"], json!(["ETA_CL", "ETA_V"]));
    assert_eq!(block["structure"]["blocks"], json!([["ETA_CL"], ["ETA_V"]]));
}

#[test]
fn an_unstructured_block_keeps_its_effects_as_one_group_beside_the_trajectory() {
    let mut source = pk();
    source["scientific_model"]["random_effects"][0]
        .as_object_mut()
        .unwrap()
        .remove("structure");
    let written = document(&run(&source, linear(), Gate::Compile).unwrap());
    let block = &written["scientific_model"]["random_effects"][0];
    assert_eq!(
        block["structure"]["blocks"],
        json!([["ETA_CL", "ETA_V"], ["ETA_BW0"]])
    );
    assert_eq!(
        block["covariance"],
        json!([[0.0925, 0.0, 0.0], [0.0, 0.0315, 0.0], [0.0, 0.0, 0.01]])
    );
}

#[test]
fn a_block_held_by_its_factor_takes_the_effect_as_a_new_factor_row() {
    let mut source = pk();
    let block = &mut source["scientific_model"]["random_effects"][0];
    block["covariance"] = json!([]);
    block["covariance_cholesky"] = json!([[0.3, 0.0], [0.0, 0.2]]);
    let mut op = linear();
    op["random_effects"][0]["variance"] = json!(0.0625);
    let written = document(&run(&source, op, Gate::Load).unwrap());
    let block = &written["scientific_model"]["random_effects"][0];
    assert_eq!(
        block["covariance_cholesky"],
        json!([[0.3, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.25]])
    );
    assert_eq!(block["effects"], json!(["ETA_CL", "ETA_V", "ETA_BW0"]));
}

#[test]
fn a_subject_block_must_be_single_and_hold_the_associated_effects() {
    let mut two = pk();
    let mut second = two["scientific_model"]["random_effects"][0].clone();
    second["id"] = json!("IIV2");
    second["effects"] = json!(["ETA_X", "ETA_Y"]);
    second["structure"]["blocks"] = json!([["ETA_X"], ["ETA_Y"]]);
    two["scientific_model"]["random_effects"]
        .as_array_mut()
        .unwrap()
        .push(second);
    let message = refusal(&two, linear());
    assert!(
        message.contains("the model has more than one subject-level block"),
        "{message}"
    );

    let mut op = linear();
    op["associated_effects"] = json!(["ETA_KA"]);
    let message = refusal(&pk(), op);
    assert!(
        message.contains("associated effect `ETA_KA` is not an effect of subject block `IIV`"),
        "{message}"
    );

    let mut mismatched = pk();
    mismatched["scientific_model"]["random_effects"][0]["covariance"] = json!([[0.0925]]);
    let message = refusal(&mismatched, linear());
    assert!(
        message.contains("block `IIV` declares 2 effects but a covariance of order 1"),
        "{message}"
    );
}

/// The rest of the form check, in the same binary as the refusals above so its every branch is
/// counted together (issue #324): a rate or Emax slot off the positive domain, a clock that is not
/// a clock leaf, an Emax curve in the event time before zero, and an effect on no parameter.
#[test]
fn a_slot_domain_a_clock_an_emax_window_and_an_effects_parameter_are_checked() {
    let emax = || {
        let mut op = linear();
        op["form"] = json!({"kind": "emax"});
        op["parameters"] = json!([
            parameter("BW0", 3.2, "kg", "positive"),
            parameter("BWMAX", 5.0, "kg", "positive"),
            parameter("BWT50", 200.0, "h", "positive"),
            parameter("BWHILL", 1.5, "1", "positive"),
        ]);
        op
    };
    let mut op = emax();
    op["parameters"][3]["domain"] = json!("real");
    let message = refusal(&pk(), op);
    assert!(
        message.contains(
            "the emax trajectory's hill `BWHILL` must have domain `positive`, not `real`"
        ),
        "{message}"
    );

    let mut op = linear();
    op["clock"] = json!({"op": "fixed", "id": "BW0"});
    let message = refusal(&pk(), op);
    assert!(
        message.contains("a trajectory's clock is a clock leaf (time, time_since, time_until")
            && message.ends_with("not `fixed`"),
        "{message}"
    );

    let mut op = emax();
    op["window"]["start"] = json!(-24.0);
    let message = refusal(&pk(), op);
    assert!(
        message.contains("an emax trajectory in the event time is not defined before time zero, but its window starts at -24"),
        "{message}"
    );

    let mut op = linear();
    op["random_effects"][0]["parameter"] = json!("BWCL");
    let message = refusal(&pk(), op);
    assert!(
        message.contains(
            "random effect `ETA_BW0` names `BWCL`, which is not one of the trajectory's parameters"
        ),
        "{message}"
    );
}
