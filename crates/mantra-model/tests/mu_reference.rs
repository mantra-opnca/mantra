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

/// Two classes with their own typical clearance, on the fixture `document` after `edit`.
fn two_classes(edit: impl Fn(&mut Value)) -> Vec<mantra_model::mu_reference::MuReferenceAnalysis> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../validation/population_mixture/fixtures/two_class_recovery.model.json"
    );
    let mut document: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    edit(&mut document["scientific_model"]);
    let plan = compile(&document);
    mantra_model::mu_reference::by_mixture_class(&plan.model).unwrap()
}

/// Issue #308: `CL = select(class, CL_SLOW, CL_FAST) * exp(eta)` is mu-referenced within each
/// class, to that class's own typical value; the whole-model analysis has neither.
#[test]
fn a_typical_value_of_one_mixture_class_is_referenced_in_that_class() {
    let classes = two_classes(|_| {});
    let populations = |k: usize| -> Vec<String> {
        let referenced = classes[k].referenced.iter();
        referenced.map(|r| r.population.0.clone()).collect()
    };
    assert_eq!(classes.len(), 2);
    assert_eq!(populations(0), ["CL_SLOW", "V", "Ka"]);
    assert_eq!(populations(1), ["CL_FAST", "V", "Ka"]);
    for class in &classes {
        assert!(class.not_referenced.is_empty(), "{class:?}");
        assert_eq!(class.referenced[0].effect, id("ETA_CL"));
        assert_eq!(class.referenced[0].chart, MuChart::Log);
    }
    // No mixture, no classes.
    let plain = compile(&fixture("one_compartment_oral.model.json"));
    let none = mantra_model::mu_reference::by_mixture_class(&plain.model).unwrap();
    assert!(none.is_empty());
}

/// A value the other class reads outside its own mu-reference is moved by no closed form in either:
/// `CL = select(class, CL_SLOW * exp(eta), CL_SLOW + CL_FAST * exp(eta))`.
#[test]
fn a_typical_value_another_class_reads_otherwise_is_referenced_in_neither() {
    let classes = two_classes(|model| {
        let exp = json!({"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}});
        let fixed = |id: &str| json!({"op": "fixed", "id": id});
        model["individual_parameters"][0]["expression"] = json!({
            "op": "mixture_condition", "mixture": "COHORT", "equal_to": "SLOW",
            "then": {"op": "multiply", "args": [fixed("CL_SLOW"), exp.clone()]},
            "otherwise": {"op": "add", "args": [fixed("CL_SLOW"),
                {"op": "multiply", "args": [fixed("CL_FAST"), exp]}]}});
    });
    for class in &classes {
        assert!(class.of_population(&id("CL_SLOW")).is_none(), "{class:?}");
        assert!(class.of_population(&id("V")).is_some());
    }
    let reasons: Vec<_> = classes[0]
        .not_referenced
        .iter()
        .map(|n| &n.reason)
        .collect();
    assert!(
        matches!(reasons[..], [NotMuReferencedReason::PopulationReadElsewhere { population }]
            if *population == id("CL_SLOW")),
        "{reasons:?}"
    );
}

/// A sum chosen inside a sum is part of it, and a covariate term of one class alone is that
/// class's.
#[test]
fn a_covariate_term_of_one_class_is_that_classs() {
    let classes = two_classes(|model| {
        let fixed = |id: &str| json!({"op": "fixed", "id": id});
        let parameters = model["parameters"].as_array_mut().unwrap();
        parameters.push(json!({"id": "BETA", "value": 0.1, "unit": {"symbol": "1"},
            "domain": "real", "role": "structural"}));
        model["individual_parameters"][0]["expression"] = json!({"op": "multiply", "args": [
            {"op": "mixture_condition", "mixture": "COHORT", "equal_to": "SLOW",
             "then": fixed("CL_SLOW"), "otherwise": fixed("CL_FAST")},
            {"op": "exp", "arg": {"op": "add", "args": [
                {"op": "random_effect", "id": "ETA_CL"},
                {"op": "mixture_condition", "mixture": "COHORT", "equal_to": "FAST",
                 "then": {"op": "multiply", "args": [fixed("BETA"), {"op": "covariate", "id": "X"}]},
                 "otherwise": {"op": "constant", "value": 0.0}}]}}]});
    });
    assert!(classes[0].referenced[0].covariate_terms.is_empty());
    let terms = &classes[1].referenced[0].covariate_terms;
    assert_eq!(terms.len(), 1, "{classes:?}");
    assert_eq!(terms[0].coefficient, id("BETA"));
}

/// Issue #494: a categorical FREM covariate's shift of an effect, `eta' + delta_k` in every read,
/// leaves each parameter its mu-reference within every cell. On the identity chart the compiled
/// plan's own analysis cannot say which of the two added parameters is the mean.
#[test]
fn a_shifted_effect_is_mu_referenced_within_the_frem_cells() {
    let mut document = fixture("frem/one_compartment_oral_frem_categorical.model.json");
    let parameters = document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap();
    let volume = parameters.iter_mut().find(|p| p["id"] == "V_i").unwrap();
    volume["expression"] = json!({"op": "add", "args": [
        {"op": "fixed", "id": "V"}, {"op": "random_effect", "id": "ETA_V"}]});
    let declared = document["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap();
    let volume = declared.iter_mut().find(|p| p["id"] == "V").unwrap();
    volume["domain"] = json!("real");
    let plan = compile(&document);
    let populations = |analysis: &mantra_model::mu_reference::MuReferenceAnalysis| {
        let referenced = analysis.referenced.iter();
        referenced
            .map(|r| (r.population.0.clone(), r.effect.0.clone(), r.chart))
            .collect::<Vec<_>>()
    };
    let within = mantra_model::mu_reference::within_frem_cells(&plan.model)
        .unwrap()
        .unwrap();
    let expected = vec![
        ("CL".into(), "ETA_CL".into(), MuChart::Log),
        ("V".into(), "ETA_V".into(), MuChart::Identity),
        ("Ka".into(), "ETA_KA".into(), MuChart::Log),
    ];
    assert_eq!(populations(&within), expected);
    assert_ne!(populations(&plan.mu_reference), expected);
    // No cell table, nothing within one.
    for name in [
        "one_compartment_oral.model.json",
        "frem/linear_ordinal.model.json",
    ] {
        let plain = compile(&fixture(name));
        let none = mantra_model::mu_reference::within_frem_cells(&plain.model).unwrap();
        assert!(none.is_none(), "{name}");
    }
}
