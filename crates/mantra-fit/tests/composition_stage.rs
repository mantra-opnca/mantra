//! Issue #34: sequential stages of a composition. Each mode is an ordinary package, held request
//! and event document built from the upstream child's own fit; these hold what each mode holds,
//! excludes and adds, and what it refuses. How the modes compare as estimators is
//! `validation/model_composition`'s sequential study.

use std::collections::BTreeMap;

use mantra_fit::composition_stage::{
    build_stage, CompositionStageRequest, SequentialMode, COMPOSITION_STAGE_SCHEMA,
};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::composition::document::ModelComposition;
use mantra_model::held::HeldTarget;
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use serde_json::{json, Value};

fn root(path: &str) -> String {
    format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))
}

fn read(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root(path)).unwrap()).unwrap()
}

fn package(path: &str) -> ModelPackage {
    load_model_package(&std::fs::read(root(path)).unwrap())
        .unwrap()
        .package
}

const FIXTURES: &str = "validation/model_composition/fixtures";

fn composition(name: &str) -> (ModelComposition, BTreeMap<String, ModelPackage>) {
    let document: ModelComposition =
        serde_json::from_value(read(&format!("{FIXTURES}/{name}.composition.json"))).unwrap();
    let packages = document
        .children
        .iter()
        .map(|c| (c.namespace.clone(), package(c.source.as_deref().unwrap())))
        .collect();
    (document, packages)
}

/// A short fit of the PK child on its own records of `pkpd_irm`.
fn upstream_fit(events: &Value) -> FitResult {
    let mut document = events.clone();
    let records: Vec<Value> = events["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["kind"] == "dose" || r["endpoint"] == "CONC")
        .cloned()
        .map(|mut r| {
            r.as_object_mut().unwrap().remove("endpoint");
            r
        })
        .collect();
    document["records"] = Value::Array(records);
    for (row, record) in document["records"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        record["source_row"] = row.into();
    }
    let document = mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    let population = mantra_data::compile_event_document(&document).unwrap();
    let plan = package(&format!("{FIXTURES}/pk_oral_concentration.model.json"))
        .compile()
        .unwrap();
    fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &RuntimePolicy::default(),
        &FitConfig {
            max_iterations: 3,
            ..FitConfig::default()
        },
    )
    .unwrap()
}

fn request(mode: SequentialMode) -> CompositionStageRequest {
    CompositionStageRequest {
        schema_version: COMPOSITION_STAGE_SCHEMA.into(),
        mode,
        upstream: Some("pk".into()),
        replay_every: Some(1.0),
    }
}

fn count(events: &Value, kind: &str) -> usize {
    events["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["kind"] == kind)
        .count()
}

#[test]
fn every_mode_holds_excludes_and_adds_what_it_says() {
    let (document, packages) = composition("pkpd_irm");
    let events = read(&format!("{FIXTURES}/pkpd_irm.events.json"));
    let fit = upstream_fit(&events);
    let observations = count(&events, "observation");
    let pk_observations = events["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["endpoint"] == "CONC")
        .count();
    let mut stages = BTreeMap::new();
    for mode in SequentialMode::ALL {
        let stage = build_stage(&request(mode), &document, &packages, &events, Some(&fit))
            .unwrap_or_else(|e| panic!("{mode:?}: {e}"));
        stage
            .package
            .compile()
            .unwrap_or_else(|e| panic!("{mode:?}: {e}"));
        mantra_data::load_event_document(&serde_json::to_vec(&stage.events).unwrap())
            .unwrap_or_else(|e| panic!("{mode:?} events: {e}"));
        stages.insert(mode.label(), stage);
    }
    let held_ids = |mode: &str| -> Vec<String> {
        stages[mode]
            .held
            .as_ref()
            .map(|h| {
                h.held
                    .iter()
                    .map(|t| match t {
                        HeldTarget::Parameter { id } => id.0.clone(),
                        HeldTarget::CovarianceCell { effects, .. }
                        | HeldTarget::CorrelationCell { effects, .. } => {
                            format!("cell:{},{}", effects[0].0, effects[1].0)
                        }
                        HeldTarget::RandomEffectGroup { effects, .. } => format!(
                            "group:{}",
                            effects
                                .iter()
                                .map(|e| e.0.as_str())
                                .collect::<Vec<_>>()
                                .join(",")
                        ),
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    assert!(stages["simultaneous"].held.is_none());
    assert_eq!(
        count(&stages["simultaneous"].events, "observation"),
        observations
    );
    // PPP&D: every PK parameter and the PK Omega group held, every record kept.
    let ppp_and_d = held_ids("ppp_and_d");
    for id in [
        "pk.CL",
        "pk.V",
        "pk.KA",
        "pk.SIGMA_CONC",
        "group:pk.ETA_CL,pk.ETA_V",
    ] {
        assert!(ppp_and_d.contains(&id.to_string()), "{id} in {ppp_and_d:?}");
    }
    assert!(!ppp_and_d.iter().any(|id| id.starts_with("pd.")));
    assert_eq!(
        count(&stages["ppp_and_d"].events, "observation"),
        observations
    );
    // PPP: the same hold, the PK observations excluded, never dropped.
    assert_eq!(held_ids("ppp"), ppp_and_d);
    assert_eq!(
        count(&stages["ppp"].events, "excluded_observation"),
        pk_observations
    );
    assert_eq!(stages["ppp"].record.excluded_observations, pk_observations);
    // IPP: the PK effects leave Omega as subject covariates holding the upstream modes.
    let ipp = &stages["ipp"];
    let effects = &ipp.package.scientific_model.random_effects[0].effects;
    assert!(
        effects.iter().all(|e| !e.0.starts_with("pk.")),
        "{effects:?}"
    );
    assert_eq!(
        ipp.record.covariates_added,
        vec!["ipp.pk.ETA_CL", "ipp.pk.ETA_V"]
    );
    let subjects = fit.population_evaluation.subjects.len();
    assert_eq!(count(&ipp.events, "covariate_value"), 2 * subjects);
    let first = &fit.population_evaluation.subjects[0];
    let carried = ipp.events["records"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| {
            r["kind"] == "covariate_value"
                && r["subject"] == first.subject.0.as_str()
                && r["covariate"] == "ipp.pk.ETA_CL"
        })
        .unwrap();
    assert_eq!(carried["value"].as_f64().unwrap(), first.eta[0]);
    // IPPSE: z effects of their own, held at the identity, and the factor's entries per subject.
    let ippse = &stages["ippse"];
    let block = &ippse.package.scientific_model.random_effects[0];
    assert!(block.effects.iter().any(|e| e.0 == "ippse.Z0"));
    assert!(held_ids("ippse").contains(&"group:ippse.Z0,ippse.Z1".to_string()));
    assert_eq!(count(&ippse.events, "covariate_value"), (2 + 3) * subjects);
    // Replay: the PD child alone, its input a smooth series; the PK doses and data are not its.
    let replay = &stages["replay"];
    assert_eq!(replay.package.scientific_model.id.0, "pd-irm");
    assert_eq!(count(&replay.events, "dose"), 0);
    assert_eq!(replay.record.doses_removed, count(&events, "dose"));
    assert_eq!(replay.record.observations_removed, pk_observations);
    assert!(count(&replay.events, "series_event") > 0);
    assert!(replay.record.objective.contains("not comparable"));
}

/// Issue #303: a signed timeline reaches every stage. Every record is moved 10 h before the origin
/// and each subject's state starts 5 h before its first one; the state start stays in the upstream
/// child's own data, whose population is compiled to re-read the fit's modes (it once kept the
/// doses and the child's own observations alone, which then lay before a state start of zero),
/// and in the stage's own document.
#[test]
fn every_stage_keeps_each_subjects_state_start() {
    let (document, packages) = composition("pkpd_irm");
    let base = read(&format!("{FIXTURES}/pkpd_irm.events.json"));
    let fit = upstream_fit(&base);
    let mut events = base.clone();
    events["timeline"] = json!({"origin": {"name": "first_dose"}});
    let mut records = Vec::new();
    let mut previous: Option<Value> = None;
    for record in base["records"].as_array().unwrap() {
        if previous.as_ref() != Some(&record["subject"]) {
            records.push(
                json!({"subject": record["subject"], "time": -15.0, "order": null,
                                "source_row": 0, "kind": "state_start"}),
            );
            previous = Some(record["subject"].clone());
        }
        let mut record = record.clone();
        record["time"] = json!(record["time"].as_f64().unwrap() - 10.0);
        records.push(record);
    }
    for (row, record) in records.iter_mut().enumerate() {
        record["source_row"] = row.into();
    }
    let subjects = records
        .iter()
        .filter(|r| r["kind"] == "state_start")
        .count();
    events["records"] = Value::Array(records);
    for mode in SequentialMode::ALL {
        let stage = build_stage(&request(mode), &document, &packages, &events, Some(&fit))
            .unwrap_or_else(|e| panic!("{mode:?}: {e}"));
        assert_eq!(count(&stage.events, "state_start"), subjects, "{mode:?}");
        mantra_data::load_event_document(&serde_json::to_vec(&stage.events).unwrap())
            .unwrap_or_else(|e| panic!("{mode:?} events: {e}"));
    }
}

#[test]
fn a_sequential_stage_on_a_child_that_reads_feedback_is_refused() {
    let (document, packages) = composition("autoinduction");
    let events = read(&format!("{FIXTURES}/autoinduction.events.json"));
    let fit = upstream_fit(&read(&format!("{FIXTURES}/pkpd_irm.events.json")));
    let error = build_stage(
        &request(SequentialMode::Ppp),
        &document,
        &packages,
        &events,
        Some(&fit),
    )
    .err()
    .unwrap()
    .to_string();
    assert!(error.contains("feedback"), "{error}");
}
