//! Every refusal of a malformed population description, aggregation request, arm or plan, by the
//! phrase that names it. Each row starts from inputs that resolve (the first test holds that) and
//! changes one thing, so a refusal that fired for another reason, or a check that was dropped,
//! fails its row.

mod common;

use common::*;
use mantra_aggregation::population::{require_supported_plan, resolve};
use mantra_aggregation::request::NormalLaw;
use mantra_data::EventKind;
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest};
use mantra_model::{load_model_package, ExecutableModelPlan};
use serde_json::{json, Value};

struct Case {
    records: Vec<Value>,
    description: Value,
    request: Value,
}

fn base() -> Case {
    Case {
        records: arm_records(),
        description: description(vec![arm_description("A", normal_law())]),
        request: request(gauss_hermite(3)),
    }
}

fn outcome(plan: &ExecutableModelPlan, case: &Case) -> Result<usize, String> {
    resolved(
        plan,
        &document(case.records.clone()),
        &case.description,
        &case.request,
    )
    .map(|data| data.arms.len())
    .map_err(|error| error.to_string())
}

type Change = Box<dyn Fn(&mut Case)>;

fn check(plan: &ExecutableModelPlan, rows: Vec<(&str, Change)>) {
    for (phrase, change) in rows {
        let mut case = base();
        change(&mut case);
        match outcome(plan, &case) {
            Ok(_) => panic!("not refused: expected '{phrase}'"),
            Err(text) => assert!(text.contains(phrase), "expected '{phrase}' in '{text}'"),
        }
    }
}

fn law(change: impl Fn(&mut Value) + 'static) -> Change {
    Box::new(move |case| change(&mut case.description["arms"][0]["law"]))
}

fn arm(change: impl Fn(&mut Value) + 'static) -> Change {
    Box::new(move |case| change(&mut case.description["arms"][0]))
}

fn the_request(change: impl Fn(&mut Value) + 'static) -> Change {
    Box::new(move |case| change(&mut case.request))
}

fn records(change: impl Fn(&mut Vec<Value>) + 'static) -> Change {
    Box::new(move |case| change(&mut case.records))
}

fn empirical(covariates: Value, rows: Value) -> Value {
    json!({"kind": "empirical", "covariates": covariates, "rows": rows})
}

#[test]
fn the_unchanged_inputs_resolve() {
    let plan = compile(&weight_package());
    assert_eq!(outcome(&plan, &base()), Ok(1));
}

#[test]
fn a_malformed_description_is_refused_by_name() {
    let plan = compile(&weight_package());
    check(
        &plan,
        vec![
            (
                "population description: schema_version must be mantra.population-description/v1alpha1",
                Box::new(|case| case.description["schema_version"] = json!("v0")),
            ),
            (
                "arm 'A' is described twice",
                Box::new(|case| {
                    let again = case.description["arms"][0].clone();
                    case.description["arms"].as_array_mut().unwrap().push(again);
                }),
            ),
            (
                "arm 'A': sampling fixed_roster needs an empirical law",
                arm(|arm| arm["sampling"] = json!("fixed_roster")),
            ),
            (
                "derived from subjects with individual records (B, C)",
                arm(|arm| arm["derived_from"] = json!(["B", "C"])),
            ),
            (
                "arm 'A': two windows for source row 1",
                arm(|arm| {
                    let window = json!({"source_row": 1, "times": [1.0], "weights": [1.0]});
                    arm["windows"] = json!([window.clone(), window]);
                }),
            ),
            (
                "arm 'A': a window needs one weight per time",
                arm(|arm| {
                    arm["windows"] =
                        json!([{"source_row": 1, "times": [1.0, 2.0], "weights": [1.0]}]);
                }),
            ),
            (
                "window: weights sum to 0.9, not one",
                arm(|arm| {
                    arm["windows"] =
                        json!([{"source_row": 1, "times": [1.0, 2.0], "weights": [0.5, 0.4]}]);
                }),
            ),
            (
                "arm 'A': validation error: window: every weight must be positive",
                arm(|arm| {
                    arm["windows"] =
                        json!([{"source_row": 1, "times": [1.0, 2.0], "weights": [1.5, -0.5]}]);
                }),
            ),
        ],
    );
}

#[test]
fn a_malformed_law_is_refused_by_name() {
    let plan = compile(&weight_package());
    let two = json!([{"id": "WT", "scale": "log"}, {"id": "WT", "scale": "identity"}]);
    check(
        &plan,
        vec![
            (
                "multivariate_normal: covariance is not square in its covariates",
                law(|law| law["covariance"] = json!([[0.04, 0.0]])),
            ),
            (
                "multivariate_normal: covariance is not positive definite",
                law(|law| law["covariance"] = json!([[-0.04]])),
            ),
            (
                "multivariate_normal: covariance_cholesky is not square in its covariates",
                law(|law| {
                    law.as_object_mut().unwrap().remove("covariance");
                    law["covariance_cholesky"] = json!([[0.2], [0.1]]);
                }),
            ),
            (
                "covariance_cholesky must be lower triangular with a positive diagonal",
                law(|law| {
                    law.as_object_mut().unwrap().remove("covariance");
                    law["covariance_cholesky"] = json!([[-0.2]]);
                }),
            ),
            (
                "give exactly one of covariance and covariance_cholesky",
                law(|law| law["covariance_cholesky"] = json!([[0.2]])),
            ),
            (
                "give exactly one of covariance and covariance_cholesky",
                law(|law| {
                    law.as_object_mut().unwrap().remove("covariance");
                }),
            ),
            (
                "multivariate_normal: one mean per covariate, at least one covariate",
                law(|law| law["mean"] = json!([4.3, 4.3])),
            ),
            (
                "multivariate_normal: one mean per covariate, at least one covariate",
                law(|law| {
                    law["covariates"] = json!([]);
                    law["mean"] = json!([]);
                    law["covariance"] = json!([]);
                }),
            ),
            (
                "multivariate_normal: one reported_mean per covariate",
                law(|law| law["reported_mean"] = json!([4.3, 4.3])),
            ),
            (
                "covariate 'WT' is given twice by a law",
                law(move |law| {
                    law["covariates"] = two.clone();
                    law["mean"] = json!([4.3, 70.0]);
                    law["covariance"] = json!([[0.04, 0.0], [0.0, 100.0]]);
                }),
            ),
            (
                "empirical: one value per covariate in every row",
                law(|law| {
                    *law = empirical(
                        json!(["WT"]),
                        json!([{"values": [60.0, 61.0], "weight": 1.0}]),
                    );
                }),
            ),
            (
                "empirical: weights sum to 0.9, not one",
                law(|law| {
                    *law = empirical(
                        json!(["WT"]),
                        json!([{"values": [60.0], "weight": 0.5}, {"values": [80.0], "weight": 0.4}]),
                    );
                }),
            ),
            (
                "empirical: every weight must be positive",
                law(|law| *law = empirical(json!(["WT"]), json!([]))),
            ),
            (
                "covariate 'WT' is given twice by a law",
                law(|law| {
                    *law = empirical(
                        json!(["WT", "WT"]),
                        json!([{"values": [60.0, 60.0], "weight": 1.0}]),
                    );
                }),
            ),
            (
                "mixture: weights sum to 1.1, not one",
                law(|law| {
                    *law = json!({"kind": "mixture", "components": [
                        {"weight": 0.5, "law": normal_law()},
                        {"weight": 0.6, "law": normal_law()}
                    ]});
                }),
            ),
            (
                "mixture: every component must give the same covariates",
                law(|law| {
                    *law = json!({"kind": "mixture", "components": [
                        {"weight": 0.5, "law": normal_law()},
                        {"weight": 0.5, "law": {"kind": "none"}}
                    ]});
                }),
            ),
            (
                "categorical: weights sum to 0.7, not one",
                law(|law| {
                    *law = json!({"kind": "categorical", "covariate": "SEX", "cells": [
                        {"level": "F", "probability": 0.5, "law": normal_law()},
                        {"level": "M", "probability": 0.2, "law": normal_law()}
                    ]});
                }),
            ),
            (
                "categorical: level 'F' is given twice",
                law(|law| {
                    *law = json!({"kind": "categorical", "covariate": "SEX", "cells": [
                        {"level": "F", "probability": 0.5, "law": normal_law()},
                        {"level": "F", "probability": 0.5, "law": normal_law()}
                    ]});
                }),
            ),
            (
                "categorical: every cell must give the same covariates",
                law(|law| {
                    *law = json!({"kind": "categorical", "covariate": "SEX", "cells": [
                        {"level": "F", "probability": 0.5, "law": normal_law()},
                        {"level": "M", "probability": 0.5, "law": {"kind": "none"}}
                    ]});
                }),
            ),
            // A cell's law may not give the covariate its own cells are levels of.
            (
                "covariate 'WT' is given twice by a law",
                law(|law| {
                    *law = json!({"kind": "categorical", "covariate": "WT", "cells": [
                        {"level": "F", "probability": 1.0, "law": normal_law()}
                    ]});
                }),
            ),
        ],
    );
}

/// The factor a law declares is the one it is read by, and a factor with an entry above its
/// diagonal is no lower factor even where its diagonal is positive.
#[test]
fn a_declared_factor_is_read_as_it_is() {
    let law = |cholesky: Value| -> NormalLaw {
        serde_json::from_value(json!({
            "covariates": [{"id": "WT", "scale": "log"}, {"id": "AGE", "scale": "identity"}],
            "mean": [4.3, 40.0],
            "covariance_cholesky": cholesky
        }))
        .unwrap()
    };
    assert_eq!(
        law(json!([[0.2, 0.0], [3.0, 9.0]])).lower().unwrap(),
        vec![vec![0.2, 0.0], vec![3.0, 9.0]]
    );
    let upper = law(json!([[0.2, 0.5], [0.0, 9.0]])).lower().unwrap_err();
    assert!(
        upper
            .to_string()
            .contains("covariance_cholesky must be lower triangular with a positive diagonal"),
        "{upper}"
    );
}

#[test]
fn a_malformed_request_is_refused_by_name() {
    let plan = compile(&weight_package());
    check(
        &plan,
        vec![
            (
                "aggregation request: schema_version must be mantra.aggregation-request/v1alpha1",
                the_request(|request| request["schema_version"] = json!("v0")),
            ),
            (
                "gauss_hermite: order and node_budget must be positive",
                the_request(|request| request["method"]["order"] = json!(0)),
            ),
            (
                "gauss_hermite: order and node_budget must be positive",
                the_request(|request| request["method"]["node_budget"] = json!(0)),
            ),
            (
                "rqmc: at least two points",
                the_request(|request| request["method"] = json!({"kind": "rqmc", "points": 1})),
            ),
            (
                "control_variate: at least two points",
                the_request(|request| {
                    request["method"] = json!({"kind": "control_variate", "points": 1});
                }),
            ),
            (
                "shared_rule: order must be at least 3",
                the_request(|request| {
                    request["shared_rule"] = json!({"kind": "centred", "order": 2});
                }),
            ),
            (
                "individual_rule: order must be at least 3",
                the_request(|request| request["individual_rule"] = json!({"order": 1})),
            ),
            (
                "audit: at least two replicates to read a randomized method's error",
                the_request(|request| {
                    request["method"] = json!({"kind": "rqmc", "points": 8});
                    request["audit"] = json!({"replicates": 1});
                }),
            ),
            (
                "audit: at least two replicates to read a randomized method's error",
                the_request(|request| {
                    request["method"] = json!({"kind": "control_variate", "points": 8});
                    request["audit"] = json!({"doubled_order": true});
                }),
            ),
        ],
    );
}

#[test]
fn an_arm_the_operator_is_not_defined_for_is_refused_by_name() {
    let plan = compile(&weight_package());
    check(
        &plan,
        vec![
            (
                "arm 'A': source row 7 is an individual record; a subject is an arm or an \
                 individual, never both",
                records(|records| records.push(observation("A", 7, 2.0, 2.9))),
            ),
            (
                "arm 'A': source row 1 is a censored aggregate record",
                records(|records| {
                    records[2].as_object_mut().unwrap().remove("value");
                    records[2]["lloq"] = json!(0.5);
                }),
            ),
            (
                "arm 'A': source row 2 is a censored aggregate record",
                records(|records| {
                    records[3].as_object_mut().unwrap().remove("value");
                    records[3]["direction"] = json!("right");
                    records[3]["uloq"] = json!(50.0);
                }),
            ),
            (
                "arm 'A': source row 1 gives no sample size 'count'",
                the_request(|request| request["sample_size"] = json!("count")),
            ),
            (
                "arm 'A': unknown endpoint 'OTHER'",
                records(|records| records[3]["endpoint"] = json!("OTHER")),
            ),
            (
                "arm 'A': the window of source row 1 crosses a dose",
                Box::new(|case| {
                    case.records.push(dose("A", 9, 3.0));
                    case.description["arms"][0]["windows"] =
                        json!([{"source_row": 1, "times": [1.0, 4.0], "weights": [0.5, 0.5]}]);
                }),
            ),
            (
                "arm 'A': a window names source row 0, which is not one of its aggregate records",
                arm(|arm| {
                    arm["windows"] = json!([{"source_row": 0, "times": [1.0], "weights": [1.0]}]);
                }),
            ),
            (
                "arm 'A': it has several records and declares no `repeated`",
                arm(|arm| {
                    arm.as_object_mut().unwrap().remove("repeated");
                }),
            ),
            (
                "arm 'A': its records report different sample sizes",
                records(|records| records[3]["statistics"]["n"] = json!(23.0)),
            ),
            (
                "arm 'A': the law gives 'AGE', which the model does not read",
                law(|law| {
                    *law = empirical(
                        json!(["WT", "AGE"]),
                        json!([{"values": [60.0, 40.0], "weight": 1.0}]),
                    );
                }),
            ),
            (
                "arm 'A': an empirical value 0.5 of 'WT' is outside its declared bounds",
                law(|law| {
                    *law = empirical(
                        json!(["WT"]),
                        json!([{"values": [60.0], "weight": 0.5}, {"values": [0.5], "weight": 0.5}]),
                    );
                }),
            ),
            (
                "arm 'A': an empirical value 401 of 'WT' is outside its declared bounds",
                law(|law| {
                    *law = empirical(json!(["WT"]), json!([{"values": [401.0], "weight": 1.0}]));
                }),
            ),
            (
                "arm 'A': its law is estimated and the request does not say how its parameters \
                 are treated (estimated_law)",
                arm(|arm| arm["provenance"] = json!({"kind": "estimated", "from": "a table"})),
            ),
            (
                "arm 'A': estimated_law: coordinates needs a single multivariate_normal law",
                Box::new(|case| {
                    case.description["arms"][0]["provenance"] =
                        json!({"kind": "estimated", "from": "a table"});
                    case.description["arms"][0]["law"] =
                        empirical(json!(["WT"]), json!([{"values": [60.0], "weight": 1.0}]));
                    case.request["estimated_law"] = json!("coordinates");
                }),
            ),
        ],
    );
}

#[test]
fn subjects_and_arms_that_do_not_match_are_refused_by_name() {
    let plan = compile(&weight_package());
    let patient = |records: &mut Vec<Value>| {
        records.push(dose("B", 20, 0.0));
        records.push(weight("B", 21, 64.0));
        records.push(observation("B", 22, 2.0, 2.9));
    };
    check(
        &plan,
        vec![
            (
                "subject 'A' has aggregate records and the population description does not \
                 describe it",
                Box::new(|case| case.description["arms"] = json!([])),
            ),
            (
                "the population description describes 'B', which has no aggregate record",
                Box::new(move |case| {
                    patient(&mut case.records);
                    case.description["arms"]
                        .as_array_mut()
                        .unwrap()
                        .push(arm_description("B", normal_law()));
                }),
            ),
            (
                "the population description describes 'Z', which is not a subject of the events",
                Box::new(|case| {
                    case.description["arms"]
                        .as_array_mut()
                        .unwrap()
                        .push(arm_description("Z", normal_law()));
                }),
            ),
            (
                "the events hold no aggregate record; data with no arm are a `mantra fit`",
                Box::new(move |case| {
                    case.records.clear();
                    patient(&mut case.records);
                    case.description["arms"] = json!([]);
                }),
            ),
            (
                "the events hold subjects with individual records and the request declares no \
                 individual_rule",
                records(patient),
            ),
        ],
    );
    // With the rule declared, the same subject is an individual beside the arm.
    let mut case = base();
    patient(&mut case.records);
    case.request["individual_rule"] = json!({"order": 3});
    let data = resolved(
        &plan,
        &document(case.records),
        &case.description,
        &case.request,
    )
    .unwrap();
    assert_eq!((data.arms.len(), data.individuals.len()), (1, 1));
    assert_eq!(data.individuals[0].subject.subject.0, "B");
}

/// A covariate the events declare as a series has no trajectory law, and a likelihood with no
/// reported-scale mean has no arm.
#[test]
fn a_series_covariate_and_a_custom_likelihood_are_refused_by_name() {
    let plan = compile(&weight_package());
    let mut events = document(vec![
        json!({"subject": "A", "time": 0.0, "order": 0, "source_row": 50,
               "kind": "series_event", "series": "WT", "value": 70.0}),
        json!({"subject": "A", "time": 0.0, "order": 1, "source_row": 0,
               "kind": "dose", "administration": "extravascular", "amount": 100.0}),
        mean("A", 1, TIMES[0], REPORTED[0], N),
    ]);
    events["series"] = events["covariates"].take();
    events.as_object_mut().unwrap().remove("covariates");
    let error = resolved(
        &plan,
        &events,
        &description(vec![arm_description("A", normal_law())]),
        &request(gauss_hermite(3)),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("arm 'A': covariate 'WT' is a series; marginal laws at separate times"),
        "{error}"
    );

    let mut package = plain_package();
    package["scientific_model"]["endpoints"][0]["likelihood"] = json!({"kind": "poisson"});
    let counts = compile(&package);
    let error = resolved(
        &counts,
        &document(vec![
            dose("A", 0, 0.0),
            weight("A", 50, 70.0),
            mean("A", 1, 1.0, 3.0, N),
        ]),
        &description(vec![arm_description("A", json!({"kind": "none"}))]),
        &request(json!({"kind": "plug_in"})),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains(
            "arm 'A': endpoint 'DV' has a likelihood with no declared reported-scale mean"
        ),
        "{error}"
    );
}

/// Events that declare no weight at all: the law must give what the model reads, and an event
/// record the loader would not have written (a summary with neither a mean nor a limit) is
/// still refused where it is read.
#[test]
fn a_covariate_nobody_gives_and_a_record_with_no_mean_are_refused_by_name() {
    let plan = compile(&weight_package());
    let mut undeclared = document(vec![
        dose("A", 0, 0.0),
        mean("A", 1, TIMES[0], REPORTED[0], N),
    ]);
    undeclared.as_object_mut().unwrap().remove("covariates");
    let none = description(vec![arm_description("A", json!({"kind": "none"}))]);
    let error = resolved(&plan, &undeclared, &none, &request(gauss_hermite(3)))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "arm 'A': the model reads covariate 'WT', which neither the law nor the arm's own \
             records give"
        ),
        "{error}"
    );
    // The law gives it, and the virtual individual gains the record the arm never had.
    let given = description(vec![arm_description("A", normal_law())]);
    assert!(resolved(&plan, &undeclared, &given, &request(gauss_hermite(3))).is_ok());

    let mut population = events(&document(arm_records()));
    for record in &mut population.subjects[0].events {
        if record.source_row == 2 {
            let EventKind::AggregateObservation { value, .. } = &mut record.event else {
                panic!("row 2 is the arm's second mean");
            };
            *value = None;
        }
    }
    let error = resolve(
        &plan,
        &population,
        &parse_description(&given),
        &parse_request(&request(gauss_hermite(3))),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("arm 'A': source row 2 reports no mean"),
        "{error}"
    );
}

#[test]
fn a_group_tier_needs_its_rule_and_its_labels_are_no_law() {
    let (plan, events) = group_chain();
    let none = description(vec![arm_description("A", json!({"kind": "none"}))]);
    let mut with_rule = request(gauss_hermite(3));
    with_rule["shared_rule"] = json!({"kind": "centred", "order": 3});
    let data = resolved(&plan, &events, &none, &with_rule).unwrap();
    assert_eq!(data.arms[0].path.len(), 2);
    assert!(data.arms[0].path.contains(&"S0".to_owned()));
    assert!(data.arms[0].path.contains(&"T0".to_owned()));

    let error = resolved(&plan, &events, &none, &request(gauss_hermite(3)))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("the plan has a group tier and the request declares no shared_rule"),
        "{error}"
    );

    let labelled = description(vec![arm_description(
        "A",
        json!({"kind": "categorical", "covariate": "SITE", "cells": [
            {"level": "S0", "probability": 0.5, "law": {"kind": "none"}},
            {"level": "S1", "probability": 0.5, "law": {"kind": "none"}}
        ]}),
    )]);
    let error = resolved(&plan, &events, &labelled, &with_rule)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("arm 'A': 'SITE' is a group label, which an arm's law cannot vary"),
        "{error}"
    );
}

fn refusal_of(plan: &ExecutableModelPlan) -> String {
    require_supported_plan(plan).unwrap_err().to_string()
}

#[test]
fn a_plan_the_operator_is_not_derived_for_is_refused_by_name() {
    let fixture = |path: &str| compile(&read(path));
    assert!(require_supported_plan(&compile(&weight_package())).is_ok());
    assert!(require_supported_plan(&group_chain().0).is_ok());
    let section = "(docs/aggregate-integration.md, section 10)";
    for (path, what) in [
        (
            "fixtures/one_compartment_oral_iov_formulation.model.json",
            "a plan with occasion- or period-level effects",
        ),
        (
            "fixtures/one_compartment_iv_bolus_group_iov.model.json",
            "a plan with occasion- or period-level effects",
        ),
        (
            "fixtures/frem/one_compartment_oral_frem.model.json",
            "a FREM model",
        ),
        (
            "validation/population_mixture/fixtures/two_class_recovery.model.json",
            "a population mixture",
        ),
        (
            "validation/model_events/fixtures/grazing.model.json",
            "a model with event rules",
        ),
        (
            "fixtures/one_compartment_oral_iov_lumped.model.json",
            "an iov_lumped model",
        ),
        (
            "fixtures/one_compartment_oral_iov_same.model.json",
            "a subject-level covariance with held or replicated effects",
        ),
    ] {
        let text = refusal_of(&fixture(path));
        assert!(
            text.contains(&format!(
                "mantra aggregate is not defined for {what} {section}"
            )),
            "{path}: {text}"
        );
    }

    // A held subject-level effect.
    let package = plain_package();
    let loaded = load_model_package(&serde_json::to_vec(&package).unwrap()).unwrap();
    let request: HeldParameterRequest = serde_json::from_value(json!({
        "schema_version": "mantra.held-parameter-request/v1alpha1",
        "held": [{"kind": "random_effect_group", "block": "IIV", "effects": ["ETA_KA"]}]
    }))
    .unwrap();
    let held = resolve_held_parameters(&loaded.package.scientific_model, &request).unwrap();
    let plan = loaded
        .package
        .compile()
        .unwrap()
        .with_held_parameters(&held)
        .unwrap();
    assert!(
        refusal_of(&plan).contains("a subject-level covariance with held or replicated effects")
    );
}

#[test]
fn a_group_tier_of_three_effects_or_with_a_held_one_is_refused() {
    let mut package = read("fixtures/one_compartment_iv_bolus_group_only.model.json");
    let model = &mut package["scientific_model"];
    let block = model["random_effects"][1].clone();
    assert_eq!(block["effects"], json!(["KAPPA_SITE"]));

    // Held: the tier's one effect.
    let loaded = load_model_package(&serde_json::to_vec(&package).unwrap()).unwrap();
    let request: HeldParameterRequest = serde_json::from_value(json!({
        "schema_version": "mantra.held-parameter-request/v1alpha1",
        "held": [{"kind": "random_effect_group", "block": "IOG", "effects": ["KAPPA_SITE"]}]
    }))
    .unwrap();
    let held = resolve_held_parameters(&loaded.package.scientific_model, &request).unwrap();
    let plan = loaded.package.compile().unwrap();
    assert!(require_supported_plan(&plan).is_ok());
    let plan = plan.with_held_parameters(&held).unwrap();
    assert!(refusal_of(&plan).contains("a group tier with held effects"));

    // Three effects in the tier, each read by the clearance.
    let model = &mut package["scientific_model"];
    model["random_effects"][1]["effects"] = json!(["KAPPA_SITE", "KAPPA_B", "KAPPA_C"]);
    model["random_effects"][1]["covariance"] =
        json!([[0.09, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.01]]);
    let sum = &mut model["individual_parameters"][0]["expression"]["args"][1]["arg"]["args"];
    for id in ["KAPPA_B", "KAPPA_C"] {
        sum.as_array_mut()
            .unwrap()
            .push(json!({"op": "random_effect", "id": id}));
    }
    assert!(refusal_of(&compile(&package)).contains("a group tier of more than two effects"));
}
