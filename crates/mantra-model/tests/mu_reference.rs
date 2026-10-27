//! The mu-reference analysis (issue #307): which individual parameters an EM M-step may update in
//! closed form, from a `bounded_variability` declaration or a structural proof, and why the others
//! may not.

use mantra_model::mu_reference::{MuChart, MuReferenceSource, NotMuReferencedReason};
use mantra_model::{load_model_package, ExecutableModelPlan, SemanticId};
use serde_json::{json, Value};

fn fixture(name: &str) -> Value {
    let path = format!("{}/../../fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn compile(document: &Value) -> ExecutableModelPlan {
    let bytes = serde_json::to_vec(document).unwrap();
    load_model_package(&bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn id(s: &str) -> SemanticId {
    SemanticId(s.into())
}

#[test]
fn hand_written_lognormal_parameters_are_proved_on_the_log_chart() {
    let plan = compile(&fixture("one_compartment_oral.model.json"));
    let analysis = &plan.mu_reference;
    assert!(analysis.not_referenced.is_empty(), "{analysis:?}");
    let pairs: Vec<(&str, &str, &str)> = analysis
        .referenced
        .iter()
        .map(|r| {
            (
                r.parameter.0.as_str(),
                r.population.0.as_str(),
                r.effect.0.as_str(),
            )
        })
        .collect();
    assert_eq!(
        pairs,
        vec![
            ("CL_i", "CL", "ETA_CL"),
            ("V_i", "V", "ETA_V"),
            ("Ka_i", "Ka", "ETA_KA")
        ]
    );
    for reference in &analysis.referenced {
        assert_eq!(reference.chart, MuChart::Log);
        assert_eq!(reference.source, MuReferenceSource::Proved);
    }
}

#[test]
fn bounded_variability_declarations_are_recorded_where_they_are_expanded() {
    let plan = compile(&fixture("one_compartment_oral_bounded_iiv.model.json"));
    let analysis = &plan.mu_reference;
    assert!(analysis.not_referenced.is_empty(), "{analysis:?}");
    let ka = analysis.of_population(&id("Ka")).unwrap();
    assert_eq!(
        ka.chart,
        MuChart::Logit {
            lower: 0.01,
            upper: 10.0
        }
    );
    assert_eq!(
        ka.source,
        MuReferenceSource::Declared {
            declaration: id("BV_KA")
        }
    );
    // The desugared bounded form reads `Ka` three times; the declaration, not a proof over that
    // expression, is what makes it mu-referenced.
    assert_eq!(
        analysis.of_population(&id("CL")).unwrap().source,
        MuReferenceSource::Declared {
            declaration: id("BV_CL")
        }
    );
}

#[test]
fn several_effects_in_one_parameter_are_not_mu_referenced() {
    let plan = compile(&fixture("one_compartment_oral_iov_same.model.json"));
    let not = plan
        .mu_reference
        .not_referenced
        .iter()
        .find(|n| n.parameter == id("CL_i"))
        .unwrap();
    assert!(matches!(
        &not.reason,
        NotMuReferencedReason::SeveralRandomEffects { effects } if effects.len() == 3
    ));
    assert!(plan.mu_reference.of_population(&id("V")).is_some());
}

fn edit_individual(document: &mut Value, parameter: &str, expression: Value) {
    let parameters = document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap();
    let target = parameters
        .iter_mut()
        .find(|p| p["id"] == parameter)
        .unwrap();
    target["expression"] = expression;
}

#[test]
fn a_population_parameter_read_elsewhere_is_refused() {
    let mut document = fixture("one_compartment_oral.model.json");
    // V_i = V * exp(ETA_V) * (CL / CL): CL is read outside CL_i.
    edit_individual(
        &mut document,
        "V_i",
        json!({"op": "multiply", "args": [
            {"op": "fixed", "id": "V"},
            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}},
            {"op": "divide", "numerator": {"op": "fixed", "id": "CL"},
             "denominator": {"op": "fixed", "id": "CL"}}
        ]}),
    );
    let plan = compile(&document);
    let not = plan
        .mu_reference
        .not_referenced
        .iter()
        .find(|n| n.parameter == id("CL_i"))
        .unwrap();
    assert_eq!(
        not.reason,
        NotMuReferencedReason::PopulationReadElsewhere {
            population: id("CL")
        }
    );
    // V_i itself still has V and ETA_V alone.
    assert!(plan.mu_reference.of_population(&id("V")).is_some());
}

#[test]
fn the_other_proved_forms_and_the_unrecognized_ones() {
    let mut document = fixture("one_compartment_oral.model.json");
    // A dimensionless parameter F with its own effect, so `ln F` passes the unit check:
    // F_i = exp(ln F + ETA_F), the log chart.
    let model = &mut document["scientific_model"];
    model["parameters"].as_array_mut().unwrap().push(json!(
        {"id": "F", "value": 0.8, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"}
    ));
    let block = &mut model["random_effects"][0];
    block["effects"]
        .as_array_mut()
        .unwrap()
        .push(json!("ETA_F"));
    let covariance = block["covariance"].as_array_mut().unwrap();
    for row in covariance.iter_mut() {
        row.as_array_mut().unwrap().push(json!(0.0));
    }
    let width = covariance.len() + 1;
    let mut last = vec![json!(0.0); width];
    last[width - 1] = json!(0.04);
    covariance.push(Value::Array(last));
    model["individual_parameters"].as_array_mut().unwrap().push(json!(
        {"id": "F_i", "unit": {"symbol": "1"}, "expression": {"op": "exp", "arg": {"op": "add", "args": [
            {"op": "log", "arg": {"op": "fixed", "id": "F"}},
            {"op": "random_effect", "id": "ETA_F"}
        ]}}}
    ));
    // V * exp(2 * ETA_V): the effect does not enter with coefficient one.
    edit_individual(
        &mut document,
        "V_i",
        json!({"op": "multiply", "args": [
            {"op": "fixed", "id": "V"},
            {"op": "exp", "arg": {"op": "multiply", "args": [
                {"op": "constant", "value": 2.0},
                {"op": "random_effect", "id": "ETA_V"}
            ]}}
        ]}),
    );
    let plan = compile(&document);
    assert_eq!(
        plan.mu_reference.of_population(&id("F")).unwrap().chart,
        MuChart::Log
    );
    let not = plan
        .mu_reference
        .not_referenced
        .iter()
        .find(|n| n.parameter == id("V_i"))
        .unwrap();
    assert_eq!(not.reason, NotMuReferencedReason::FormNotRecognized);
}

#[test]
fn an_additive_effect_on_a_positive_parameter_is_not_on_its_chart() {
    let mut document = fixture("one_compartment_oral.model.json");
    edit_individual(
        &mut document,
        "CL_i",
        json!({"op": "add", "args": [
            {"op": "fixed", "id": "CL"},
            {"op": "random_effect", "id": "ETA_CL"}
        ]}),
    );
    let plan = compile(&document);
    let not = plan
        .mu_reference
        .not_referenced
        .iter()
        .find(|n| n.parameter == id("CL_i"))
        .unwrap();
    assert_eq!(
        not.reason,
        NotMuReferencedReason::DomainChart {
            population: id("CL")
        }
    );
}
