//! Issue #237: the checks of an MIE request against the observed study and the plan, and of the
//! counterfactual template. Each study or template below differs from the committed one in one
//! respect, and each is refused naming it; none needs a fit.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_evidence::mie_be::roles::validate_roles;
use mantra_evidence::mie_be::{counterfactuals, MieBeRequest};
use mantra_model::{load_model_package, ExecutableModelPlan};
use serde_json::{json, Value};

const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../validation/mie_bioequivalence/fixtures"
);

fn read(name: &str) -> Vec<u8> {
    std::fs::read(format!("{FIXTURES}/{name}")).unwrap()
}

fn json(name: &str) -> Value {
    serde_json::from_slice(&read(name)).unwrap()
}

fn request() -> MieBeRequest {
    serde_json::from_value(json("typical.mie-request.json")).unwrap()
}

fn population(document: &Value) -> SegmentedPopulation {
    let bytes = serde_json::to_vec(document).unwrap();
    compile_event_document(&load_event_document(&bytes).unwrap().document).unwrap()
}

fn plan(study: &SegmentedPopulation) -> ExecutableModelPlan {
    let package = load_model_package(&read("analysis.model.json"))
        .unwrap()
        .package;
    let held: mantra_model::held::HeldParameterRequest =
        serde_json::from_slice(&read("independent_iiv.held-request.json")).unwrap();
    mantra_fit::compile_with_held(&package, Some(&held), study).unwrap()
}

/// The study's records with `keep` applied and each record's `order` renumbered.
fn with_records(study: &Value, edit: impl Fn(Vec<Value>) -> Vec<Value>) -> Value {
    let mut study = study.clone();
    let records = edit(study["records"].as_array().unwrap().clone());
    let records: Vec<Value> = records
        .into_iter()
        .enumerate()
        .map(|(order, mut record)| {
            record["order"] = json!(order);
            record
        })
        .collect();
    study["records"] = Value::Array(records);
    study
}

fn subject_of(record: &Value) -> &str {
    record["subject"].as_str().unwrap()
}

fn sequence_of(records: &[Value], subject: &str) -> f64 {
    records
        .iter()
        .find(|r| subject_of(r) == subject && r["covariate"] == "SEQ")
        .unwrap()["value"]
        .as_f64()
        .unwrap()
}

#[test]
fn a_request_the_plan_does_not_define_is_refused_by_name() {
    let study = population(&json("study_n24_rich.events.json"));
    let plan = plan(&study);
    validate_roles(&request(), &plan, &study).unwrap();
    type Edit = fn(&mut MieBeRequest);
    let cases: [(&str, Edit, &str); 6] = [
        (
            "undeclared formulation series",
            |r| r.design.formulation.covariate = "XX".into(),
            "the events declare no series `XX`",
        ),
        (
            "sequence not a covariate",
            |r| r.design.sequence.covariate = "TRTX".into(),
            "the events declare no covariate `TRTX`",
        ),
        (
            "effect not a parameter",
            |r| r.effects.treatment.push("NOPE".into()),
            "effect `NOPE` is not a parameter of the model",
        ),
        (
            "absorption parameter not individual",
            |r| r.effects.absorption_parameters.push("NOPE".into()),
            "absorption parameter `NOPE` is not an individual parameter",
        ),
        (
            "elimination declared absorption",
            |r| r.effects.absorption_parameters.push("CL_i".into()),
            "`CL_i` is declared an absorption parameter but the model reads it as",
        ),
        (
            "an unread period effect",
            |r| r.effects.period.push("CL".into()),
            "reaches `CL_i`, which is not a declared absorption parameter",
        ),
    ];
    for (name, edit, expected) in cases {
        let mut request = request();
        edit(&mut request);
        let error = validate_roles(&request, &plan, &study)
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{name}: {error}");
    }
}

#[test]
fn a_study_that_is_not_a_two_by_two_crossover_is_refused_by_name() {
    let committed = json("study_n24_rich.events.json");
    let plan = plan(&population(&committed));
    let first = subject_of(&committed["records"][0]).to_string();
    let first_sequence = sequence_of(committed["records"].as_array().unwrap(), &first);
    let mut wide = committed.clone();
    wide["covariates"][0]["value"]["upper"] = json!(9.0);
    let undeclared_sequence = with_records(&wide, |records| {
        records
            .into_iter()
            .map(|mut r| {
                if subject_of(&r) == first && r["covariate"] == "SEQ" {
                    r["value"] = json!(5.0);
                }
                r
            })
            .collect()
    });
    let one_dose = with_records(&committed, |records| {
        let mut seen = 0;
        records
            .into_iter()
            .filter(|r| {
                if subject_of(r) == first && r["kind"] == "dose" {
                    seen += 1;
                    return seen == 1;
                }
                true
            })
            .collect()
    });
    let rewrite_second_period = |series: &'static str| {
        let first = first.clone();
        with_records(&committed, move |records| {
            let mut seen = 0;
            records
                .into_iter()
                .map(|mut r| {
                    if subject_of(&r) == first && r["series"] == series {
                        seen += 1;
                        if seen == 2 {
                            let flipped = 1.0 - r["value"].as_f64().unwrap();
                            r["value"] = json!(flipped);
                        }
                    }
                    r
                })
                .collect()
        })
    };
    let wrong_period = rewrite_second_period("PER");
    let wrong_formulation = rewrite_second_period("TRT");
    let one_sequence = with_records(&committed, |records| {
        let all = records.clone();
        records
            .into_iter()
            .filter(|r| sequence_of(&all, subject_of(r)) == first_sequence)
            .collect()
    });
    let cases = [
        (
            "undeclared sequence",
            undeclared_sequence,
            "sequence 5 is not a declared level",
        ),
        ("one dose", one_dose, "1 doses"),
        ("wrong period", wrong_period, "is in period"),
        ("wrong formulation", wrong_formulation, "is of formulation"),
        ("one sequence", one_sequence, "no subject is in sequence"),
    ];
    for (name, document, expected) in cases {
        let study = population(&document);
        let error = validate_roles(&request(), &plan, &study)
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{name}: {error}");
    }
}

#[test]
fn a_counterfactual_template_that_cannot_set_every_role_is_refused_by_name() {
    let scenario = json("scenario.events.json");
    let document = |value: &Value| {
        load_event_document(&serde_json::to_vec(value).unwrap())
            .unwrap()
            .document
    };
    counterfactuals(&document(&scenario), &request()).unwrap();
    let without = |kind: &'static str, field: &'static str, id: &'static str| {
        with_records(&scenario, move |records| {
            records
                .into_iter()
                .filter(|r| !(r["kind"] == kind && (field.is_empty() || r[field] == id)))
                .collect()
        })
    };
    let cases = [
        (
            "no subject",
            with_records(&scenario, |_| Vec::new()),
            "has no subject",
        ),
        (
            "no period record",
            without("series_event", "series", "PER"),
            "has no period record",
        ),
        ("no dose", without("dose", "", ""), "has no dose"),
    ];
    for (name, template, expected) in cases {
        let error = counterfactuals(&document(&template), &request())
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains(expected), "{name}: {error}");
    }
}
