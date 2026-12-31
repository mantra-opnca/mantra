//! Issue #508: which parameter a random effect spreads is read from the model's expressions and
//! declarations. What the effect is called changes no number, and an effect with no one law is
//! reported with the reason and no made-up value.

use mantra_engine::effect_variability::{extract_parameter_variabilities, ParameterVariabilities};
use mantra_engine::{ParameterVariabilityDiagnostic, VariabilityBasis};
use mantra_model::{load_model_package, ParameterDomain};
use mantra_types::math::exp;
use serde_json::{json, Value};

fn oral() -> Value {
    serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
}

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

fn effect(id: &str) -> Value {
    json!({"op": "random_effect", "id": id})
}

fn exponential(arg: Value) -> Value {
    json!({"op": "exp", "arg": arg})
}

/// The oral model with the expression of its `k`th individual parameter (CL, V, Ka) replaced.
fn with(k: usize, expression: Value) -> Value {
    let mut model = oral();
    model["scientific_model"]["individual_parameters"][k]["expression"] = expression;
    model
}

fn read(model: &Value) -> ParameterVariabilities {
    let package = load_model_package(&serde_json::to_vec(model).unwrap()).unwrap();
    extract_parameter_variabilities(&package.package.scientific_model.compile().unwrap())
}

fn rows<'a>(
    all: &'a ParameterVariabilities,
    effect: &str,
) -> Vec<&'a ParameterVariabilityDiagnostic> {
    all.reported.iter().filter(|r| r.eta_id == effect).collect()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-9 * b.abs().max(1.0), "{a} against {b}");
}

/// The exact law of `4 exp(eta)`, `eta ~ N(0, 0.09)`.
fn is_the_clearance(row: &ParameterVariabilityDiagnostic) {
    close(row.typical_value, 4.0);
    close(row.natural_mean, 4.0 * exp(0.045));
    close(
        row.conventional_integration_cv_percent,
        100.0 * (exp(0.09) - 1.0).sqrt(),
    );
    close(row.conventional_delta_cv_percent, 30.0);
}

/// The issue's reproduction: the clearance's effect under a neutral id, and under the id that
/// spells another parameter's.
#[test]
fn an_effects_name_changes_no_number() {
    for (cl, v) in [
        ("ETA_CL", "ETA_V"),
        ("other", "another"),
        ("ETA_V", "ETA_CL"),
    ] {
        let mut model = oral();
        let science = &mut model["scientific_model"];
        science["random_effects"][0]["effects"] = json!([cl, v, "ETA_KA"]);
        for (k, id) in [(0, cl), (1, v)] {
            science["individual_parameters"][k]["expression"]["args"][1]["arg"] = effect(id);
        }
        let all = read(&model);
        assert!(all.unavailable.is_empty());
        assert_eq!(all.reported.len(), 3);
        let [row] = rows(&all, cl)[..] else {
            panic!("one row for {cl}")
        };
        assert_eq!(row.parameter_id, "CL");
        assert_eq!(row.individual_parameter.as_deref(), Some("CL_i"));
        assert_eq!(row.basis, Some(VariabilityBasis::PopulationParameterChart));
        assert_eq!(row.domain, Some(ParameterDomain::Positive));
        is_the_clearance(row);
        assert_eq!(rows(&all, v)[0].parameter_id, "V");
    }
}

/// With two population parameters in the expression neither one's law is the individual
/// parameter's, whichever is written first.
#[test]
fn several_population_parameters_give_the_individual_parameters_own_law() {
    for (first, second) in [("CL", "FOLD"), ("FOLD", "CL")] {
        let mut model = with(
            0,
            json!({"op": "multiply",
                   "args": [fixed(first), fixed(second), exponential(effect("ETA_CL"))]}),
        );
        model["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap()
            .push(json!({"id": "FOLD", "value": 20.0, "unit": {"symbol": "1"},
                         "domain": "positive", "role": "structural"}));
        let all = read(&model);
        let row = rows(&all, "ETA_CL")[0];
        assert_eq!(row.parameter_id, "CL_i");
        assert_eq!(row.domain, None);
        assert_eq!(
            row.basis,
            Some(VariabilityBasis::IndividualParameterExpression)
        );
        close(row.typical_value, 80.0);
        close(row.natural_mean, 80.0 * exp(0.045));
        close(
            row.conventional_integration_cv_percent,
            100.0 * (exp(0.09) - 1.0).sqrt(),
        );
        close(row.conventional_delta_cv_percent, 30.0);
    }
}

/// An effect two parameters read has a row for each, and the other effect stays at zero in both.
#[test]
fn a_shared_effect_has_a_row_for_every_parameter_that_reads_it() {
    let all = read(&with(
        1,
        json!({"op": "multiply", "args": [fixed("V"), exponential(
            json!({"op": "add", "args": [effect("ETA_CL"), effect("ETA_V")]}))]}),
    ));
    let shared = rows(&all, "ETA_CL");
    let read: Vec<_> = shared.iter().map(|r| r.parameter_id.as_str()).collect();
    assert_eq!(read, ["CL", "V"]);
    is_the_clearance(shared[0]);
    close(shared[1].natural_mean, 20.0 * exp(0.045));
    assert_eq!(rows(&all, "ETA_V").len(), 1);
}

/// A covariate factor leaves the population parameter's own law; an expression no chart explains
/// has none over the effect alone, and says which covariate it reads.
#[test]
fn a_covariate_is_a_factor_or_the_reason_there_is_no_law() {
    let weight = json!({"op": "covariate", "id": "WT"});
    let factor = read(&with(
        0,
        json!({"op": "multiply",
               "args": [fixed("CL"), weight, exponential(effect("ETA_CL"))]}),
    ));
    is_the_clearance(rows(&factor, "ETA_CL")[0]);

    let mixed = read(&with(
        0,
        json!({"op": "add", "args": [fixed("CL"),
               {"op": "multiply", "args": [weight, exponential(effect("ETA_CL"))]}]}),
    ));
    assert!(rows(&mixed, "ETA_CL").is_empty());
    let [missing] = &mixed.unavailable[..] else {
        panic!("{:?}", mixed.unavailable)
    };
    assert_eq!(missing.eta_id, "ETA_CL");
    assert_eq!(missing.individual_parameter.as_deref(), Some("CL_i"));
    close(missing.omega, 0.3);
    assert!(
        missing.reason.contains("the covariate WT"),
        "{}",
        missing.reason
    );
}

/// A coefficient of variation is read against the size of the mean, and has no value at zero.
#[test]
fn a_mean_below_or_at_zero_is_not_a_spread_of_zero() {
    for (value, expected) in [(-2.0, Some(15.0)), (0.0, None)] {
        let mut model = with(
            0,
            json!({"op": "exp", "arg": {"op": "individual", "id": "SHIFT"}}),
        );
        let science = &mut model["scientific_model"];
        science["parameters"][0] = json!({"id": "B", "value": value, "unit": {"symbol": "1"},
                                          "domain": "real", "role": "structural"});
        let individual = science["individual_parameters"].as_array_mut().unwrap();
        individual.insert(
            0,
            json!({"id": "SHIFT", "unit": {"symbol": "1"},
                   "expression": {"op": "add", "args": [fixed("B"), effect("ETA_CL")]}}),
        );
        let all = read(&model);
        let row = rows(&all, "ETA_CL")[0];
        assert_eq!(row.parameter_id, "B");
        close(row.natural_standard_deviation, 0.3);
        let written = serde_json::to_value(row).unwrap();
        for field in [
            "conventional_integration_cv_percent",
            "conventional_delta_cv_percent",
        ] {
            match expected {
                Some(percent) => close(written[field].as_f64().unwrap(), percent),
                None => assert!(written[field].is_null(), "{field}: {}", written[field]),
            }
        }
    }
}
