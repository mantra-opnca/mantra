//! The worked example's records (issue #274, the last Stage 2 item): recorded transforms,
//! compositions, imports of unknown history, warm starts by declared transfer, data corrections
//! and the staleness report, and the lineage listing. Each test targets the plausible wrong
//! implementation named in its comment.

use mantra_jobs::JobId;
use mantra_project::fixtures::{
    corrected_events, EVENTS_INPUT, GOLDEN_BUNDLE, GOLDEN_BUNDLE_B, MODEL_INPUT,
};
use mantra_project::provenance::{Capture, Derivation};
use mantra_project::transfer::{TransferRequest, Unmatched};
use mantra_project::*;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-authoring-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn recorder() -> Recorder {
    Recorder {
        agent: Agent {
            frontend: "test".into(),
            user: None,
        },
        recorded_at: "2026-10-18T09:00:00Z".into(),
    }
}

fn init(dir: &Path) -> Store {
    Store::init(
        dir,
        Project {
            schema_version: PROJECT_SCHEMA.into(),
            project_id: "proj-20261018-090000-0002".into(),
            name: "authoring-test".into(),
            created_at: "2026-10-18T09:00:00Z".into(),
            layout_version: layout::LAYOUT_VERSION,
            store: StoreDeclaration::Local,
        },
    )
    .unwrap()
}

fn root_revision(store: &Store) -> ModelRevision {
    register_model(
        store,
        &fs::read(root().join(MODEL_INPUT)).unwrap(),
        Derivation::Created,
        Capture::Recorded,
        None,
        &recorder(),
    )
    .unwrap()
}

fn manifest_files(dir: &Path) -> BTreeSet<String> {
    mantra_project::fixtures::tree_files(&dir.join("manifests"))
        .unwrap()
        .into_keys()
        .collect()
}

fn peripheral(q: f64) -> TransformOperation {
    TransformOperation::AddPeripheral {
        individuals: None,
        clearance: NewParameter {
            id: "Q".into(),
            value: q,
            unit: "L/h".into(),
            domain: "positive".into(),
        },
        volume: NewParameter {
            id: "VP".into(),
            value: 40.0,
            unit: "L".into(),
            domain: "positive".into(),
        },
    }
}

fn predictions(bytes: &[u8]) -> Vec<f64> {
    let plan = mantra_model::load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events =
        mantra_data::load_event_document(&fs::read(root().join(EVENTS_INPUT)).unwrap()).unwrap();
    let population = mantra_data::compile_event_document(&events.document).unwrap();
    population
        .subjects
        .iter()
        .flat_map(|subject| {
            mantra_engine::simulate_subject(
                &plan,
                subject,
                &vec![0.0; plan.eta_dimension()],
                mantra_model::GenericOdeSolverPolicy::default(),
            )
            .unwrap()
        })
        .map(|p| p.prediction)
        .collect()
}

/// Wrong implementation: an `add_peripheral` that rewires the dose or the central disposition.
/// With a vanishing intercompartmental clearance the two-compartment revision predicts what its
/// one-compartment source does; with a real one it does not.
#[test]
fn a_recorded_peripheral_transform_keeps_the_source_disposition_and_opens_alone() {
    let dir = scratch("peripheral");
    let store = init(&dir);
    let base = root_revision(&store);
    let tiny = transform_model(
        &store,
        &base.revision_id,
        vec![peripheral(1e-12)],
        None,
        &recorder(),
    )
    .unwrap();
    let source = predictions(&fs::read(root().join(MODEL_INPUT)).unwrap());
    let near = predictions(&revision_bytes(&store, &tiny).unwrap());
    assert_eq!(source.len(), near.len());
    for (a, b) in source.iter().zip(&near) {
        assert!((a - b).abs() <= 1e-9 * a.abs().max(1.0), "{a} vs {b}");
    }
    let real = transform_model(
        &store,
        &base.revision_id,
        vec![peripheral(2.0)],
        None,
        &recorder(),
    )
    .unwrap();
    let far = predictions(&revision_bytes(&store, &real).unwrap());
    assert!(source
        .iter()
        .zip(&far)
        .any(|(a, b)| (a - b).abs() > 1e-3 * a.abs()));
    // The revision records its operation and diff, captured, and names its source.
    assert_eq!(real.capture, Capture::Recorded);
    match &real.derivation {
        Derivation::TransformedFrom {
            source,
            operations,
            diff,
        } => {
            assert_eq!(source, &base.revision_id);
            assert_eq!(operations, &vec![peripheral(2.0)]);
            let paths: Vec<&str> = diff
                .as_ref()
                .unwrap()
                .changes
                .iter()
                .map(|c| c.path.as_str())
                .collect();
            assert!(
                paths.contains(&"scientific_model.parameters[id=Q]"),
                "{paths:?}"
            );
        }
        other => panic!("{}", other.kind()),
    }
    // It opens from its own digest: a store that holds only its object and manifest reads it.
    let lone = scratch("peripheral-lone");
    let other = init(&lone);
    other
        .publish_object(&revision_bytes(&store, &real).unwrap())
        .unwrap();
    fs::create_dir_all(lone.join(layout::REVISIONS_DIR)).unwrap();
    fs::copy(
        dir.join(layout::manifest_path(
            layout::REVISIONS_DIR,
            &real.revision_id,
        )),
        lone.join(layout::manifest_path(
            layout::REVISIONS_DIR,
            &real.revision_id,
        )),
    )
    .unwrap();
    let reopened = other.revision(&real.revision_id).unwrap();
    assert_eq!(
        revision_bytes(&other, &reopened).unwrap(),
        revision_bytes(&store, &real).unwrap()
    );
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&lone);
}

/// Wrong implementation: a refused transform that writes its object or manifest anyway.
#[test]
fn a_refused_transform_writes_nothing() {
    let dir = scratch("refused");
    let store = init(&dir);
    let base = root_revision(&store);
    let before = manifest_files(&dir);
    let objects = mantra_project::fixtures::tree_files(&dir.join("objects")).unwrap();
    for operations in [
        vec![TransformOperation::SetInitial {
            parameter: "CL".into(),
            value: 4.0,
        }],
        vec![TransformOperation::JsonPatch {
            patch: vec![serde_json::json!({"op": "remove", "path": "/scientific_model/endpoints"})],
        }],
        vec![],
    ] {
        assert!(transform_model(&store, &base.revision_id, operations, None, &recorder()).is_err());
    }
    assert_eq!(manifest_files(&dir), before);
    assert_eq!(
        mantra_project::fixtures::tree_files(&dir.join("objects")).unwrap(),
        objects
    );
    let _ = fs::remove_dir_all(&dir);
}

fn composition_fixture(name: &str) -> Vec<u8> {
    fs::read(
        root()
            .join("validation/model_composition/fixtures")
            .join(name),
    )
    .unwrap()
}

/// Wrong implementations: a composition recorded with one fabricated parent, or with mappings
/// that are not the flattener's, or one whose refused flattening still writes a revision.
#[test]
fn a_composition_records_every_child_with_the_flatteners_map_and_keeps_its_documents() {
    let dir = scratch("compose");
    let store = init(&dir);
    let pk = register_model(
        &store,
        &composition_fixture("pk_oral_concentration.model.json"),
        Derivation::Created,
        Capture::Recorded,
        None,
        &recorder(),
    )
    .unwrap();
    let pd = register_model(
        &store,
        &composition_fixture("pd_effect_emax.model.json"),
        Derivation::Created,
        Capture::Recorded,
        None,
        &recorder(),
    )
    .unwrap();
    let document = composition_fixture("pkpd_effect_emax.composition.json");
    let children = BTreeMap::from([
        ("pk".to_string(), pk.revision_id.clone()),
        ("pd".to_string(), pd.revision_id.clone()),
    ]);
    let composed = compose_models(&store, &document, &children, None, &recorder()).unwrap();
    let Derivation::ComposedFrom {
        sources,
        composition,
    } = &composed.derivation
    else {
        panic!("{}", composed.derivation.kind());
    };
    assert_eq!(
        sources
            .iter()
            .map(|s| s.source.as_str())
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([pk.revision_id.as_str(), pd.revision_id.as_str()])
    );
    let objects = composition.as_ref().unwrap();
    let record: serde_json::Value =
        serde_json::from_slice(&store.read_object(&objects.record).unwrap()).unwrap();
    for source in sources {
        let namespace = if source.source == pk.revision_id {
            "pk"
        } else {
            "pd"
        };
        let child = record["children"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["namespace"] == namespace)
            .unwrap();
        let ids: BTreeMap<String, String> = serde_json::from_value(child["ids"].clone()).unwrap();
        assert_eq!(source.mappings, ids, "{namespace}");
        assert_eq!(source.components.len(), 1);
    }
    assert_eq!(store.read_object(&objects.document).unwrap(), document);
    // The flattened package is what `mantra compose` writes for the same inputs.
    let monolith = mantra_model::composition::flatten::flatten(
        &serde_json::from_slice(&document).unwrap(),
        &BTreeMap::from([
            (
                "pk".to_string(),
                mantra_model::load_model_package(&composition_fixture(
                    "pk_oral_concentration.model.json",
                ))
                .unwrap()
                .package,
            ),
            (
                "pd".to_string(),
                mantra_model::load_model_package(&composition_fixture("pd_effect_emax.model.json"))
                    .unwrap()
                    .package,
            ),
        ]),
    )
    .unwrap();
    assert_eq!(
        composed.model.semantic_hash,
        monolith.package.semantic_hash().unwrap()
    );
    // The documents are payloads of the revision: verification and the archive carry them.
    let verification = store.verify().unwrap();
    assert!(verification.valid);
    for digest in [&objects.document, &objects.record] {
        assert!(verification
            .payloads
            .iter()
            .any(|p| &p.digest == digest && p.referenced_by.contains(&composed.revision_id)));
    }
    // A child that is not the one the document pins is refused, and nothing is written.
    let before = manifest_files(&dir);
    let swapped = BTreeMap::from([
        ("pk".to_string(), pd.revision_id.clone()),
        ("pd".to_string(), pk.revision_id.clone()),
    ]);
    let error = compose_models(&store, &document, &swapped, None, &recorder()).unwrap_err();
    assert!(error.to_string().contains("does not flatten"), "{error}");
    assert_eq!(manifest_files(&dir), before);
    let _ = fs::remove_dir_all(&dir);
}

/// Wrong implementation: an import recorded as a root, or one that drops its source.
#[test]
fn an_import_keeps_its_source_declares_unknown_history_and_travels_in_the_archive() {
    let dir = scratch("import");
    let store = init(&dir);
    let source = b"$PROBLEM legacy one-compartment run 5\n$PK CL=THETA(1)*EXP(ETA(1))\n";
    let revision = import_model(
        &store,
        &fs::read(root().join(MODEL_INPUT)).unwrap(),
        source,
        "hand-translation",
        None,
        Some("translated by hand from run5.ctl".into()),
        &recorder(),
    )
    .unwrap();
    assert_eq!(revision.capture, Capture::Unknown);
    assert!(
        revision.derivation.sources().is_empty(),
        "no ancestor invented"
    );
    let digest = identity::Digest::of_bytes(source);
    assert_eq!(store.read_object(&digest).unwrap(), source);
    let archive = dir.join("archive");
    let manifest =
        export_archive(&store, &archive, &ExportOptions::default(), &recorder()).unwrap();
    assert!(manifest.payloads.iter().any(|p| p.digest == digest));
    assert!(import_model(
        &store,
        &fs::read(root().join(MODEL_INPUT)).unwrap(),
        source,
        " ",
        None,
        None,
        &recorder()
    )
    .is_err());
    let _ = fs::remove_dir_all(&dir);
}

const GOLDEN_ATTEMPT: &str = "import-20261018-090000-0001";
const UNCONVERGED_ATTEMPT: &str = "import-20261018-090000-0002";

fn with_fits(dir: &Path) -> (Store, ModelRevision) {
    let store = init(dir);
    let base = root_revision(&store);
    for (bundle, attempt) in [
        (GOLDEN_BUNDLE, GOLDEN_ATTEMPT),
        (GOLDEN_BUNDLE_B, UNCONVERGED_ATTEMPT),
    ] {
        ingest_bundle(
            &store,
            &root().join(bundle),
            &JobId::parse(attempt).unwrap(),
            &recorder(),
        )
        .unwrap();
    }
    (store, base)
}

fn request(unmatched: Unmatched) -> TransferRequest {
    TransferRequest {
        mappings: BTreeMap::new(),
        only: None,
        unmatched,
        allow_unconverged: false,
    }
}

/// Wrong implementations: a transfer that copies values by position, drops the covariance, or
/// starts from an unconverged fit without saying so.
#[test]
fn a_transfer_writes_the_fits_values_by_id_and_records_the_sources_standing() {
    let dir = scratch("transfer");
    let (store, base) = with_fits(&dir);
    let two = transform_model(
        &store,
        &base.revision_id,
        vec![peripheral(2.0)],
        None,
        &recorder(),
    )
    .unwrap();
    let warm = transfer_parameters(
        &store,
        GOLDEN_ATTEMPT,
        &two.revision_id,
        &request(Unmatched::KeepDeclared),
        None,
        &recorder(),
    )
    .unwrap();
    let fit: mantra_fit::FitResult = serde_json::from_slice(
        &fs::read(root().join(GOLDEN_BUNDLE).join("estimates.json")).unwrap(),
    )
    .unwrap();
    let package = mantra_model::load_model_package(&revision_bytes(&store, &warm).unwrap())
        .unwrap()
        .package;
    for parameter in &fit.model.parameters {
        let written = package
            .scientific_model
            .parameters
            .iter()
            .find(|p| p.id == parameter.id)
            .unwrap();
        assert_eq!(written.value, parameter.value, "{}", parameter.id.0);
    }
    let q = package
        .scientific_model
        .parameters
        .iter()
        .find(|p| p.id.0 == "Q")
        .unwrap();
    assert_eq!(
        q.value, 2.0,
        "an unmatched parameter keeps its declared value"
    );
    let Derivation::InitializedFrom {
        attempt,
        base: kept,
        transfer,
    } = &warm.derivation
    else {
        panic!("{}", warm.derivation.kind());
    };
    assert_eq!(attempt, GOLDEN_ATTEMPT);
    assert_eq!(kept, &two.revision_id);
    assert_eq!(
        transfer.kept_declared,
        vec!["Q".to_string(), "VP".to_string()]
    );
    let omega = transfer.parameters["omega(ETA_CL,ETA_V)"];
    let fitted = serde_json::to_value(&fit.model.random_effects).unwrap()[0]["covariance"][0][1]
        .as_f64()
        .unwrap();
    assert_eq!(omega, fitted);
    // Refuse names what the source lacks; an unconverged source is refused unless accepted.
    let refused = transfer_parameters(
        &store,
        GOLDEN_ATTEMPT,
        &two.revision_id,
        &request(Unmatched::Refuse),
        None,
        &recorder(),
    )
    .unwrap_err();
    assert!(refused.to_string().contains("Q, VP"), "{refused}");
    let unconverged = transfer_parameters(
        &store,
        UNCONVERGED_ATTEMPT,
        &base.revision_id,
        &request(Unmatched::KeepDeclared),
        None,
        &recorder(),
    )
    .unwrap_err();
    assert!(
        unconverged.to_string().contains("did not converge"),
        "{unconverged}"
    );
    let accepted = transfer_parameters(
        &store,
        UNCONVERGED_ATTEMPT,
        &base.revision_id,
        &TransferRequest {
            allow_unconverged: true,
            ..request(Unmatched::KeepDeclared)
        },
        None,
        &recorder(),
    )
    .unwrap();
    let Derivation::InitializedFrom { transfer, .. } = &accepted.derivation else {
        panic!()
    };
    let status = transfer.source_status.as_ref().unwrap();
    assert!(!status.converged && status.accepted_unconverged);
    // A rename moves a value to another id; the old id keeps its declaration.
    let renamed_target = transform_model(
        &store,
        &base.revision_id,
        vec![TransformOperation::JsonPatch {
            patch: vec![serde_json::json!({
                "op": "replace", "path": "/scientific_model/parameters/2/value", "value": 0.5
            })],
        }],
        None,
        &recorder(),
    )
    .unwrap();
    let mapped = transfer_parameters(
        &store,
        GOLDEN_ATTEMPT,
        &renamed_target.revision_id,
        &TransferRequest {
            mappings: BTreeMap::from([("CL".to_string(), "V".to_string())]),
            only: Some(BTreeSet::from(["V".to_string()])),
            ..request(Unmatched::KeepDeclared)
        },
        None,
        &recorder(),
    )
    .unwrap();
    let Derivation::InitializedFrom { transfer, .. } = &mapped.derivation else {
        panic!()
    };
    let fitted_cl = fit
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "CL")
        .unwrap()
        .value;
    assert_eq!(
        transfer.parameters,
        BTreeMap::from([("V".to_string(), fitted_cl)])
    );
    assert!(
        transfer.not_transferred.contains(&"V".to_string()),
        "the source's own V is displaced by the rename and named: {:?}",
        transfer.not_transferred
    );
    let _ = fs::remove_dir_all(&dir);
}

/// Wrong implementations: a staleness report that guesses (marks every analysis stale, or
/// matches by revision alone), or a correction that rewrites the earlier evidence.
#[test]
fn a_correction_makes_exactly_the_analyses_on_the_earlier_cut_stale_until_recomputed() {
    let dir = scratch("correction");
    let store = init(&dir);
    let base = root_revision(&store);
    let events = fs::read(root().join(EVENTS_INPUT)).unwrap();
    let data = register_data(
        &store,
        &events,
        DataKind::CanonicalEvents,
        None,
        &recorder(),
    )
    .unwrap();
    let view = register_whole_view(&store, &data).unwrap();
    let policy = serde_json::to_vec_pretty(&mantra_model::RuntimePolicy::default()).unwrap();
    let analysis_on = |view: &DataView| {
        record_analysis(
            &store,
            &AnalysisInputs {
                command: "fit".into(),
                revision: &base,
                view,
                requests: BTreeMap::new(),
                runtime_policy: policy.clone(),
                arguments: vec!["--max-iterations".into(), "5".into()],
                engine_version: "0.1.0".into(),
                events_schema_version: data.events.as_ref().unwrap().schema_version.clone(),
            },
        )
        .unwrap()
    };
    let before = analysis_on(&view);
    let report = staleness_report(&store).unwrap();
    assert!(
        report.analyses.is_empty(),
        "nothing is stale before a correction"
    );
    let fixed = corrected_events(&events).unwrap();
    let fixed_data =
        register_data(&store, &fixed, DataKind::CanonicalEvents, None, &recorder()).unwrap();
    let fixed_view = register_whole_view(&store, &fixed_data).unwrap();
    let files_before = manifest_files(&dir);
    let correction = record_correction(
        &store,
        &view.view_id,
        &fixed_view.view_id,
        "a decimal point",
        "2026-10-18T09:00:00Z",
        recorder().agent,
    )
    .unwrap();
    let added: Vec<String> = manifest_files(&dir)
        .difference(&files_before)
        .cloned()
        .collect();
    assert_eq!(
        added.len(),
        1,
        "one manifest written, none changed: {added:?}"
    );
    assert!(files_before.is_subset(&manifest_files(&dir)));
    let report = staleness_report(&store).unwrap();
    assert_eq!(report.analyses.len(), 1);
    let stale = &report.analyses[0];
    assert_eq!(stale.analysis_id, before.analysis_id);
    assert_eq!(stale.corrections, vec![correction.correction_id.clone()]);
    assert_eq!(stale.latest_view, fixed_view.view_id);
    assert!(matches!(
        stale.recomputation,
        correction::Recomputation::RequiresRecomputation
    ));
    // The fingerprint the report predicts is the one recording the analysis on the new view
    // gives, through the same function.
    let after = analysis_on(&fixed_view);
    assert_eq!(stale.fingerprint_on_latest, after.fingerprint);
    assert_ne!(after.fingerprint, before.fingerprint);
    let report = staleness_report(&store).unwrap();
    assert!(matches!(
        &report.analyses[0].recomputation,
        correction::Recomputation::Pending { analysis_id, .. } if analysis_id == &after.analysis_id
    ));
    // The same revision on the new view but with another argument is not a recomputation.
    // Refusals: a second correction of a view, a self-correction, a loop.
    let again = record_correction(
        &store,
        &view.view_id,
        &fixed_view.view_id,
        "again",
        "2026-10-18T09:00:00Z",
        recorder().agent,
    )
    .unwrap_err();
    assert!(again.to_string().contains("already corrected"), "{again}");
    assert!(record_correction(
        &store,
        &fixed_view.view_id,
        &fixed_view.view_id,
        "x",
        "2026-10-18T09:00:00Z",
        recorder().agent
    )
    .is_err());
    let back = record_correction(
        &store,
        &fixed_view.view_id,
        &view.view_id,
        "x",
        "2026-10-18T09:00:00Z",
        recorder().agent,
    )
    .unwrap_err();
    assert!(back.to_string().contains("loop"), "{back}");
    assert!(record_correction(
        &store,
        &view.view_id,
        &fixed_view.view_id,
        " ",
        "2026-10-18T09:00:00Z",
        recorder().agent
    )
    .is_err());
    assert!(store.verify().unwrap().valid);
    let _ = fs::remove_dir_all(&dir);
}

/// Wrong implementation: a lineage that lists assessments as ancestry, or loses the attempt a
/// warm start came from.
#[test]
fn the_lineage_lists_derivations_both_ways_and_assessments_beside_attempts() {
    let dir = scratch("lineage");
    let (store, base) = with_fits(&dir);
    let two = transform_model(
        &store,
        &base.revision_id,
        vec![peripheral(2.0)],
        None,
        &recorder(),
    )
    .unwrap();
    let warm = transfer_parameters(
        &store,
        GOLDEN_ATTEMPT,
        &two.revision_id,
        &request(Unmatched::KeepDeclared),
        None,
        &recorder(),
    )
    .unwrap();
    let up = lineage(&store, &warm.revision_id).unwrap();
    let relations: Vec<(&str, &str)> = up
        .ancestors
        .iter()
        .map(|e| (e.relation.as_str(), e.source.as_str()))
        .collect();
    assert!(relations.contains(&("initialized_from_base", two.revision_id.as_str())));
    assert!(relations.contains(&("initialized_from_attempt", GOLDEN_ATTEMPT)));
    assert!(relations.contains(&("transformed_from", base.revision_id.as_str())));
    assert!(up.descendants.is_empty());
    let down = lineage(&store, &base.revision_id).unwrap();
    assert_eq!(
        down.descendants
            .iter()
            .map(|e| e.revision.as_str())
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([two.revision_id.as_str(), warm.revision_id.as_str()])
    );
    // The golden attempt's revision lists the warm start as a descendant through its attempt.
    let golden_revision = store
        .analysis(&store.attempt(GOLDEN_ATTEMPT).unwrap().analysis_id)
        .unwrap()
        .model;
    let from_fit = lineage(&store, &golden_revision).unwrap();
    assert!(from_fit
        .descendants
        .iter()
        .any(|e| e.relation == "initialized_from_attempt" && e.revision == warm.revision_id));
    // Both fits are of one model file, so of one revision (issue #477): each is its own analysis.
    assert_eq!(
        from_fit
            .analyses
            .iter()
            .map(|a| a.analysis_id.clone())
            .collect::<BTreeSet<_>>(),
        [GOLDEN_ATTEMPT, UNCONVERGED_ATTEMPT]
            .iter()
            .map(|id| store.attempt(id).unwrap().analysis_id)
            .collect::<BTreeSet<_>>()
    );
    assert_eq!(from_fit.analyses.len(), 2);
    assert!(!from_fit
        .ancestors
        .iter()
        .any(|e| e.relation.contains("compar")));
    let _ = fs::remove_dir_all(&dir);
}
