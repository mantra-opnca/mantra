//! Catalog v2 (issue #50): a request pinning it screens the covariate axis through the typed
//! `add_covariate_effect`, the report stamps the catalog it was screened under, the frozen ledger
//! carries the declared nesting of no effect in an effect, and a v1 request may not propose on an
//! axis v1 does not list.

mod support;

use mantra_authoring::{CovariateForm, NewParameter, TransformOperation};
use mantra_data::{compile_event_document, load_event_document};
use mantra_model::RuntimePolicy;
use mantra_screening::{screen, Axis, Catalog, CatalogReference, Runtime, CATALOG_V2_ID};
use serde_json::{json, Value};
use support::*;

/// The basic population with a time-invariant weight per subject.
fn weighed_events() -> mantra_data::CanonicalEventDocument {
    let mut value: Value =
        serde_json::from_slice(&std::fs::read(root().join(BASE_EVENTS)).unwrap()).unwrap();
    value["covariates"] = json!([{
        "id": "WT",
        "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
        "missingness": {"policy": "forbidden"}
    }]);
    let records = value["records"].as_array_mut().unwrap();
    let subjects: Vec<String> = {
        let mut s: Vec<String> = records
            .iter()
            .map(|r| r["subject"].as_str().unwrap().to_string())
            .collect();
        s.dedup();
        s
    };
    let first_row = records.len();
    for (i, subject) in subjects.iter().enumerate() {
        records.push(json!({
            "subject": subject, "time": 0.0, "order": null, "source_row": first_row + i,
            "kind": "covariate_value", "covariate": "WT", "value": 50.0 + 7.0 * i as f64
        }));
    }
    load_event_document(&serde_json::to_vec(&value).unwrap())
        .unwrap()
        .document
}

fn v2_request(events: &mantra_data::CanonicalEventDocument) -> mantra_screening::ScreeningRequest {
    let mut request = small_request();
    request.catalog = CatalogReference {
        id: CATALOG_V2_ID.into(),
        version: 2,
        sha256: Some(Catalog::v2().sha256()),
    };
    request.base.data_binding.event_fingerprint =
        mantra_data::semantic_fingerprint(events).unwrap();
    request.proposals.disposition.clear();
    request.proposals.residual.truncate(1);
    request.proposals.iiv.truncate(1);
    request.proposals.covariate = vec![
        base_proposal_of("no_weight_effect", "the base has no weight effect", "none"),
        operations_proposal(
            "weight_on_clearance",
            "power_effect",
            "allometric weight on clearance",
            vec![TransformOperation::AddCovariateEffect {
                individual_parameter: "CL_i".into(),
                covariate: "WT".into(),
                form: CovariateForm::Power,
                reference: 70.0,
                coefficient: NewParameter {
                    id: "THETA_WT_CL".into(),
                    value: 0.75,
                    unit: "1".into(),
                    domain: "real".into(),
                },
            }],
        ),
    ];
    request.objective.fit.max_iterations = 15;
    request.predictive.in_sample_npde.replicates = 5;
    request.stability.multistart = None;
    // Version 3, so the first-order marginal-law separation runs on a covariate-bearing plan.
    request.policy.preset = Some(mantra_screening::PolicyPreset::V3);
    request.policy.separation_threshold = 7.68;
    request
}

#[test]
fn a_v2_request_screens_a_covariate_effect_and_stamps_its_catalog() {
    let events = weighed_events();
    let population = compile_event_document(&events).unwrap();
    let request = v2_request(&events);
    let report = screen(
        &base_model_bytes(),
        &events,
        &population,
        &request,
        &RuntimePolicy::default(),
        &Runtime::default(),
    )
    .unwrap()
    .report;
    assert_eq!(report.catalog.id, CATALOG_V2_ID);
    assert_eq!(report.catalog.version, 2);
    assert_eq!(report.catalog.sha256, Catalog::v2().sha256());
    assert_eq!(report.universe.catalog_sha256, Catalog::v2().sha256());
    assert_eq!(report.ledger.len(), 2);
    for record in &report.ledger {
        assert!(
            record.fitted(),
            "{}: {:?}",
            record.candidate_id,
            record.stages.objective
        );
    }
    let with = report
        .ledger
        .iter()
        .find(|r| r.axes.get(&Axis::Covariate).map(String::as_str) == Some("weight_on_clearance"))
        .unwrap();
    let without = report
        .ledger
        .iter()
        .find(|r| r.candidate_id != with.candidate_id)
        .unwrap();
    // No effect nests in the effect: the base tuple is a nested subset of the effect's.
    assert!(report
        .decisions
        .ledger
        .nested(&without.candidate_id, &with.candidate_id));
    assert!(!report
        .decisions
        .ledger
        .nested(&with.candidate_id, &without.candidate_id));
    // The fitted exponent is a real coefficient of the fitted package.
    let estimates = &with
        .stages
        .objective
        .output
        .as_ref()
        .unwrap()
        .comparison_result;
    let text = serde_json::to_string(estimates).unwrap();
    assert!(text.contains("THETA_WT_CL"), "{text}");
    // The marginal separation binds each subject's weight: the pair differs by the effect.
    assert_eq!(report.population_separations.len(), 1);
    let pair = &report.population_separations[0];
    assert_eq!(
        pair.status,
        mantra_screening::StageStatus::Completed,
        "{pair:?}"
    );
    assert!(pair.minimum.unwrap() > 0.0);
}

#[test]
fn a_v1_request_may_not_propose_on_an_axis_v1_does_not_list() {
    let events = weighed_events();
    let mut request = v2_request(&events);
    request.catalog = CatalogReference {
        id: mantra_screening::CATALOG_V1_ID.into(),
        version: 1,
        sha256: None,
    };
    let error = request.validate(&Catalog::v1()).unwrap_err().to_string();
    assert!(
        error.contains("on axis covariate, which the catalog does not list"),
        "{error}"
    );
}

/// A lumped-IOV proposal through every stage (issue #50): on a multiple-dose population, the
/// one-compartment oral base and the base with an occasion eta per dose on CL tied by `same`;
/// both are fitted, the lumped candidate's every stage ran to a typed status, its local and
/// population geometry, held-out folds, NPDE, stability refits and the pair's separation are
/// evaluated on the ordinary eta plan the lumped declaration compiles to, and the base nests in
/// it.
#[test]
fn a_lumped_iov_proposal_is_screened_through_every_stage() {
    let base_path = "fixtures/one_compartment_oral.model.json";
    let events_path = "fixtures/one_compartment_oral_iov_lumped.events.json";
    let base = std::fs::read(root().join(base_path)).unwrap();
    // The fixture's six subjects, three times under new ids: eighteen subjects, enough for the
    // block of six effects and its folds.
    let mut value: Value =
        serde_json::from_slice(&std::fs::read(root().join(events_path)).unwrap()).unwrap();
    let original = value["records"].as_array().unwrap().clone();
    let mut records = Vec::new();
    for copy in 0..3 {
        for r in &original {
            let mut r = r.clone();
            let subject = format!("{}-{copy}", r["subject"].as_str().unwrap());
            r["subject"] = json!(subject);
            r["source_row"] = json!(records.len());
            records.push(r);
        }
    }
    value["records"] = json!(records);
    let events = load_event_document(&serde_json::to_vec(&value).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&events).unwrap();
    let mut request = small_request();
    request.catalog = CatalogReference {
        id: CATALOG_V2_ID.into(),
        version: 2,
        sha256: None,
    };
    request.base.model_semantic_hash = mantra_model::load_model_package(&base)
        .unwrap()
        .package
        .semantic_hash()
        .unwrap();
    request.base.data_binding.event_fingerprint =
        mantra_data::semantic_fingerprint(&events).unwrap();
    request.proposals = mantra_screening::Proposals::default();
    let mut lumped = operations_proposal(
        "cl_iov",
        "iov_lumped_kappa",
        "clearance may vary between dosing occasions",
        vec![TransformOperation::AddIovLumped {
            effects: None,
            id: "CL_IOV".into(),
            individual_parameter: "CL_i".into(),
            block: "IIV".into(),
            rule: serde_json::from_value(json!({
                "trigger": {"kind": "dose"},
                "sharing": {"mode": "independent"},
                "before_first_boundary": "own_occasion"
            }))
            .unwrap(),
            max_groups: 3,
            variance: 0.03,
        }],
    );
    lumped.prespecified = true;
    request.proposals.iov = vec![
        base_proposal_of("no_iov", "no occasion effect in the base", "none"),
        lumped,
    ];
    request.predictive.held_out.folds = 2;
    request.policy.preset = Some(mantra_screening::PolicyPreset::V3);
    request.policy.separation_threshold = 7.68;
    request.objective.fit.max_iterations = 15;
    request.predictive.in_sample_npde.replicates = 5;
    request.stability.multistart = None;
    let report = screen(
        &base,
        &events,
        &population,
        &request,
        &RuntimePolicy::default(),
        &Runtime::default(),
    )
    .unwrap()
    .report;
    assert_eq!(report.ledger.len(), 2);
    let lumped = report
        .ledger
        .iter()
        .find(|r| r.axes.get(&Axis::Iov).map(String::as_str) == Some("cl_iov"))
        .unwrap();
    let base_record = report
        .ledger
        .iter()
        .find(|r| r.candidate_id != lumped.candidate_id)
        .unwrap();
    let stages = &lumped.stages;
    assert_eq!(
        stages.feasibility.status,
        mantra_screening::StageStatus::Completed
    );
    assert!(lumped.fitted(), "{:?}", stages.objective.failure);
    for (name, status) in [
        ("local_geometry", stages.local_geometry.status),
        ("population_geometry", stages.population_geometry[0].status),
        ("stability", stages.stability.status),
    ] {
        assert!(
            matches!(
                status,
                mantra_screening::StageStatus::Completed
                    | mantra_screening::StageStatus::Indeterminate
            ),
            "{name}: {status:?}"
        );
    }
    let objective = stages.objective.output.as_ref().unwrap();
    let held = objective
        .predictive
        .held_out_leave_subjects_out
        .output
        .as_ref()
        .unwrap();
    assert_eq!(held.folds.len(), 2);
    assert!(objective.predictive.in_sample_npde.output.is_some());
    assert_eq!(report.separations.len(), 1);
    assert_eq!(
        report.separations[0].status,
        mantra_screening::StageStatus::Completed
    );
    // The marginal separation reads the masked occasion sensitivities of the lumped plan.
    assert_eq!(report.population_separations.len(), 1);
    assert_eq!(
        report.population_separations[0].status,
        mantra_screening::StageStatus::Completed,
        "{:?}",
        report.population_separations[0]
    );
    assert!(report
        .decisions
        .ledger
        .nested(&base_record.candidate_id, &lumped.candidate_id));
}
