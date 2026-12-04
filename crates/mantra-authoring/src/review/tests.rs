use serde_json::{json, Value};

use super::*;
use crate::test_support::{fixture, model_files};
use crate::{apply_operations, Gate, TransformOperation};

fn package(bytes: &[u8]) -> ModelPackage {
    serde_json::from_value(crate::package_document(bytes, Gate::Load).unwrap()).unwrap()
}

fn oral() -> ModelPackage {
    package(&fixture("fixtures/one_compartment_oral.model.json"))
}

fn edited(operations: &[TransformOperation]) -> ModelPackage {
    let out = apply_operations(
        &fixture("fixtures/one_compartment_oral.model.json"),
        operations,
        Gate::Load,
    )
    .unwrap();
    package(&out.bytes)
}

/// The review reads any model the repository holds, and says of each that it proves nothing.
#[test]
fn every_fixture_is_reviewed_and_the_report_says_what_it_is() {
    let mut reviewed = 0;
    for path in model_files() {
        let bytes = std::fs::read(&path).unwrap();
        let Ok(loaded) = mantra_model::load_model_package(&bytes) else {
            continue;
        };
        let report = review(&loaded.package);
        assert_eq!(report.schema_version, MODEL_REVIEW_SCHEMA);
        assert_eq!(report.notice, REVIEW_NOTICE);
        assert_eq!(report.semantic_hash.is_some(), report.status.ready);
        // No covariate is ever reported bound by the package alone.
        assert!(report
            .covariates
            .iter()
            .all(|c| c.binding == Binding::RequiresBinding));
        // The report round-trips, and renders.
        let value = serde_json::to_value(&report).unwrap();
        assert_eq!(
            serde_json::from_value::<ModelReview>(value).unwrap(),
            report
        );
        assert!(render(&report).contains("An audit aid"));
        reviewed += 1;
    }
    assert!(reviewed > 100, "{reviewed}");
}

#[test]
fn a_variance_is_labelled_a_variance_with_its_standard_deviation_and_correlation() {
    let report = review(&oral());
    let block = &report.random_effects[0];
    assert_eq!(block.id, "IIV");
    assert_eq!(block.level, json!("subject"));
    assert_eq!(block.declared_by, "covariance");
    let eta_ka = block.effects.iter().find(|e| e.id == "ETA_KA").unwrap();
    assert_eq!(eta_ka.variance, Some(0.16));
    assert_eq!(eta_ka.sd, Some(0.4));
    assert_eq!(eta_ka.read_by, ["Ka_i"]);
    assert_eq!(block.correlations.len(), 1);
    let cell = &block.correlations[0];
    assert_eq!(
        (cell.row.as_str(), cell.column.as_str()),
        ("ETA_V", "ETA_CL")
    );
    assert_eq!(cell.covariance, 0.01);
    assert!((cell.correlation - 0.01 / 0.09).abs() < 1e-15);

    // The mistake the review is for: 0.3 typed as a variance where an SD of 0.3 was meant
    // reads back as an SD of 0.548, not 0.3.
    let mistaken = review(&edited(&[TransformOperation::SetCovariance {
        row: "ETA_CL".into(),
        column: "ETA_CL".into(),
        value: 0.3,
    }]));
    let eta_cl = &mistaken.random_effects[0].effects[0];
    assert_eq!(eta_cl.variance, Some(0.3));
    assert!((eta_cl.sd.unwrap() - 0.5477225575051661).abs() < 1e-15);
    let text = render(&mistaken);
    assert!(
        text.contains("ETA_CL: variance 0.3 (sd 0.547723), read by CL_i"),
        "{text}"
    );
    assert!(text.contains("the package stores variances and covariances"));
}

/// How an effect enters is read from the expression's structure, and anything that is not
/// exactly a named form is `other`.
#[test]
fn a_mapping_is_recognized_by_structure_or_called_other() {
    let report = review(&oral());
    for individual in &report.individual_parameters {
        assert_eq!(individual.mapping, "exponential", "{}", individual.id);
    }
    let declarations = Declarations::of_model(&oral().scientific_model);
    let set = |text: &str| TransformOperation::SetExpression {
        individual: "CL_i".into(),
        expression: parse(text, &declarations).unwrap(),
    };
    let mapping = |text: &str| -> String {
        review(&edited(&[set(text)])).individual_parameters[0]
            .mapping
            .clone()
    };
    assert_eq!(mapping("CL + ETA_CL"), "additive");
    assert_eq!(mapping("CL * (1 + ETA_CL)"), "proportional");
    assert_eq!(mapping("CL"), "none");
    // Near misses are not guessed at.
    assert_eq!(mapping("exp(ETA_CL) * CL"), "other");
    assert_eq!(mapping("CL * exp(2 * ETA_CL)"), "other");
    assert_eq!(mapping("CL * exp(ETA_CL + ETA_V)"), "other");
    assert_eq!(mapping("CL * V * exp(ETA_CL)"), "other");
    assert_eq!(mapping("CL * (covariate(WT) / 70) * exp(ETA_CL)"), "other");
}

#[test]
fn slots_routes_and_residual_scales_are_stated() {
    let report = review(&oral());
    let component = &report.components[0];
    assert_eq!(component.kind, "one_compartment_linear");
    assert_eq!(
        component.settings["administration"],
        "extravascular_first_order"
    );
    let slots: Vec<(&str, &str)> = component
        .slots
        .iter()
        .map(|s| (s.slot.as_str(), s.individual.as_str()))
        .collect();
    assert_eq!(
        slots,
        [
            ("absorption_rate", "Ka_i"),
            ("clearance", "CL_i"),
            ("volume", "V_i")
        ]
    );
    assert_eq!(
        component.slots[0].expression.as_deref(),
        Some("Ka * exp(ETA_KA)")
    );
    let FromPlan::Available { value: routes } = &component.routes else {
        panic!("a compiling model has its routes");
    };
    assert!(!routes.routes.is_empty());
    assert!(routes
        .dose_quantities
        .iter()
        .any(|q| q.quantity == "amount" && q.source == "dose_record"));

    let endpoint = &report.endpoints[0];
    assert_eq!(endpoint.likelihood, "combined_normal");
    assert!(endpoint
        .definition
        .as_deref()
        .unwrap()
        .contains("variances add"));
    let sigma_add = &endpoint.residual_parameters[0];
    assert_eq!(sigma_add.field, "sigma_add");
    assert_eq!(sigma_add.parameter, "SIGMA_ADD");
    assert_eq!(sigma_add.value, Some(0.05));
    assert_eq!(sigma_add.unit.as_deref(), Some("mg/L"));
    assert_eq!(sigma_add.scale.as_deref(), Some("sd"));
    let sigma = report
        .parameters
        .iter()
        .find(|p| p.id == "SIGMA_ADD")
        .unwrap();
    assert_eq!(sigma.read_by, ["DV"]);
    assert_eq!(sigma.role, "residual");
    assert!(report.covariates.is_empty() && report.other_declarations.is_empty());
    let text = render(&report);
    assert!(
        text.contains("sigma_add = SIGMA_ADD: 0.05 mg/L (scale: sd)"),
        "{text}"
    );
    assert!(text.contains("CL_i = CL * exp(ETA_CL) [L/h]  mapping: exponential"));
    assert!(text.contains("cov(ETA_V, ETA_CL) = 0.01 (correlation 0.111111)"));
    assert!(text.contains("none read"));
}

/// A covariate the model reads is listed with its readers and `requires_binding`; a draft that
/// does not compile keeps its document sections and says the plan's are unavailable.
#[test]
fn a_covariate_requires_binding_and_a_draft_says_what_is_unavailable() {
    let covariate = package(&fixture(
        "validation/basic/fixtures/simple_covariate.model.json",
    ));
    let report = review(&covariate);
    assert_eq!(report.covariates.len(), 1);
    assert_eq!(report.covariates[0].id, "WT");
    assert_eq!(report.covariates[0].read_by, ["CL_i"]);
    assert_eq!(report.covariates[0].binding, Binding::RequiresBinding);
    assert!(render(&report).contains("WT: read by CL_i; requires binding (no events given)"));
    let binding: Value = serde_json::to_value(&report.covariates[0].binding).unwrap();
    assert_eq!(binding, json!({"state": "requires_binding"}));

    let draft = review(&edited(&[TransformOperation::RemoveIndividual {
        id: "Ka_i".into(),
    }]));
    assert!(!draft.status.ready && draft.semantic_hash.is_none());
    assert_eq!(draft.individual_parameters.len(), 2);
    let component = &draft.components[0];
    assert!(matches!(component.routes, FromPlan::Unavailable { .. }));
    let slot = component
        .slots
        .iter()
        .find(|s| s.individual == "Ka_i")
        .unwrap();
    assert_eq!(slot.expression, None);
    let text = render(&draft);
    assert!(
        text.contains("absorption_rate <- Ka_i (not declared)"),
        "{text}"
    );
    assert!(text.contains("routes: unavailable"));
    assert!(text.contains("draft: does not compile"));
}

#[test]
fn optional_sections_beyond_the_review_are_named_not_dropped() {
    let mixture = model_files()
        .into_iter()
        .find(|p| p.to_string_lossy().contains("population_mixture/fixtures"))
        .expect("a mixture fixture");
    let report = review(&package(&std::fs::read(mixture).unwrap()));
    assert!(
        !report.other_declarations.is_empty(),
        "a mixture model declares more than the reviewed sections"
    );
    assert!(render(&report).contains("also declared (see `mantra model show`)"));
}

/// What a front end learned from the events is printed as it was recorded: a declared
/// covariate with its detail, a refused one with the refusal, and the data section whole.
#[test]
fn a_binding_and_the_data_section_are_printed_as_recorded() {
    let mut report = review(&package(&fixture(
        "validation/basic/fixtures/simple_covariate.model.json",
    )));
    report.covariates[0].binding = Binding::Declared {
        detail: "a series in kg".into(),
    };
    report.data =
        Some(json!({"events": "trial.events.json", "records": {"observed": 12, "censored": 3}}));
    let text = render(&report);
    assert!(
        text.contains("WT: read by CL_i; declared by the events (a series in kg)"),
        "{text}"
    );
    assert!(
        text.contains("\ndata\n  {\n    \"events\": \"trial.events.json\""),
        "{text}"
    );
    assert!(text.contains("\"censored\": 3"));
    report.covariates[0].binding = Binding::Refused {
        reason: "covariate `WT` is not declared".into(),
    };
    assert!(render(&report).contains("WT: read by CL_i; REFUSED: covariate `WT` is not declared"));
    assert_eq!(
        serde_json::to_value(&report.covariates[0].binding).unwrap()["state"],
        "refused"
    );
}

/// Every model the repository holds prints: each parameter, effect, endpoint and covariate the
/// review lists is on the page.
#[test]
fn the_text_view_names_everything_the_review_lists() {
    for path in model_files() {
        let bytes = std::fs::read(&path).unwrap();
        let Ok(loaded) = mantra_model::load_model_package(&bytes) else {
            continue;
        };
        let report = review(&loaded.package);
        let text = render(&report);
        assert!(text.contains(REVIEW_NOTICE), "{}", path.display());
        for id in report
            .parameters
            .iter()
            .map(|p| &p.id)
            .chain(report.endpoints.iter().map(|e| &e.id))
            .chain(report.covariates.iter().map(|c| &c.id))
            .chain(
                report
                    .random_effects
                    .iter()
                    .flat_map(|b| b.effects.iter().map(|e| &e.id)),
            )
        {
            assert!(text.contains(id.as_str()), "{}: {id}", path.display());
        }
    }
}
