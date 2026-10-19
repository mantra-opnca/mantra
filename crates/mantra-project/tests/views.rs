//! Filtered data views (issue #274, the "Data views" row of its validation table): exclusions
//! that keep every record and state, population restrictions, bootstrap multiplicity with
//! synthetic subjects, identities that follow the semantics, and datasets derived from their
//! source rather than stored.

use mantra_interop::bundle::{
    verify_run_bundle, BundleEnvironment, RunBundleBuilder, RunBundleStatus,
};
use mantra_jobs::JobId;
use mantra_project::archive::{export_archive, import_archive, PayloadDisposition};
use mantra_project::fixtures::MODEL_INPUT;
use mantra_project::provenance::{Capture, Derivation};
use mantra_project::views::{bootstrap_draws, register_view, resolve, subjects, ViewBase};
use mantra_project::*;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-views-{label}-{}", std::process::id()));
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
        recorded_at: "2026-10-19T12:00:00Z".into(),
    }
}

/// Three subjects as the binder writes them: each source row's series value beside its dose or
/// observation at one explicit order, a weight covariate on the dose row, and an observed, a
/// censored (BLQ) and a missing observation.
fn document() -> Value {
    let mut records = Vec::new();
    for (index, subject) in ["s1", "s2", "s3"].iter().enumerate() {
        let base = index * 5;
        let rows: [(f64, Value); 5] = [
            (
                0.0,
                json!({"kind": "dose", "administration": "extravascular", "amount": 100.0}),
            ),
            (
                0.5,
                json!({"kind": "observation", "value": 1.5 + index as f64}),
            ),
            (
                1.0,
                json!({"kind": "observation", "value": 2.5 + index as f64}),
            ),
            (2.0, json!({"kind": "censored_observation", "lloq": 0.1})),
            (4.0, json!({"kind": "missing_observation"})),
        ];
        for (offset, (time, event)) in rows.into_iter().enumerate() {
            let row = base + offset;
            records.push(
                json!({"subject": subject, "time": time, "order": 0, "source_row": row,
                "kind": "series_event", "series": "crcl", "value": 90.0 + row as f64}),
            );
            if offset == 0 {
                records.push(json!({"subject": subject, "time": 0.0, "order": null,
                    "source_row": row, "kind": "covariate_value", "covariate": "weight",
                    "value": 60.0 + 10.0 * index as f64}));
            }
            let mut record =
                json!({"subject": subject, "time": time, "order": 0, "source_row": row});
            for (key, value) in event.as_object().unwrap() {
                record[key] = value.clone();
            }
            records.push(record);
        }
    }
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "crcl", "value": {"type": "numeric", "unit": "mL/min", "lower": 0.0},
                    "missingness": {"policy": "forbidden"}}],
        "covariates": [{"id": "weight", "value": {"type": "numeric", "unit": "kg", "lower": 0.0},
                        "missingness": {"policy": "forbidden"}}],
        "records": records,
    })
}

fn bytes() -> Vec<u8> {
    let mut out = serde_json::to_vec_pretty(&document()).unwrap();
    out.push(b'\n');
    out
}

fn select(operations: Value) -> Selection {
    serde_json::from_value(json!({"kind": "select", "operations": operations})).unwrap()
}

fn resolved_records(selection: &Selection) -> Vec<Value> {
    let resolved = resolve(&bytes(), selection).unwrap();
    let document: Value = serde_json::from_slice(&resolved.bytes).unwrap();
    document["records"].as_array().unwrap().clone()
}

fn refused(selection: Selection) -> String {
    resolve(&bytes(), &selection).unwrap_err().to_string()
}

#[test]
fn an_exclusion_keeps_every_record_and_changes_only_its_targets_state() {
    let source = document()["records"].as_array().unwrap().clone();
    let records = resolved_records(&select(json!([{"op": "exclude_records", "records": [
        {"subject": "s1", "source_row": 1, "reason": "sample hemolysed"},
        {"subject": "s3", "source_row": 12, "reason": "assay batch rejected"}]}])));
    assert_eq!(records.len(), source.len(), "no record is dropped");
    let mut changed = 0;
    for (before, after) in source.iter().zip(&records) {
        if before == after {
            continue;
        }
        changed += 1;
        assert_eq!(before["kind"], "observation");
        assert_eq!(after["kind"], "excluded_observation");
        assert_eq!(after["value"], before["value"], "the value is kept");
        assert!(after["reason"].as_str().unwrap().contains(' '));
        for key in ["subject", "time", "order", "source_row"] {
            assert_eq!(after[key], before[key]);
        }
    }
    assert_eq!(changed, 2);
}

#[test]
fn only_an_observed_value_can_be_excluded_and_every_other_state_is_refused_by_name() {
    let exclude = |subject: &str, row: u64, reason: &str| {
        select(json!([{"op": "exclude_records", "records": [
            {"subject": subject, "source_row": row, "reason": reason}]}]))
    };
    // BLQ and missing records keep their states.
    assert!(refused(exclude("s1", 3, "x")).contains("a censored record"));
    assert!(refused(exclude("s1", 4, "x")).contains("a missing record"));
    // A dose row holds no observation: its series, covariate and dose records are named.
    let dose = refused(exclude("s1", 0, "x"));
    assert!(
        dose.contains("holds no observation") && dose.contains("dose"),
        "{dose}"
    );
    assert!(refused(exclude("s1", 99, "x")).contains("not in the data"));
    assert!(refused(exclude("s9", 1, "x")).contains("not in the data"));
    assert!(refused(exclude("s1", 1, " ")).contains("gives no reason"));
    // Excluding a record twice is excluding an excluded record.
    let twice = refused(select(json!([{"op": "exclude_records", "records": [
        {"subject": "s1", "source_row": 1, "reason": "a"},
        {"subject": "s1", "source_row": 1, "reason": "b"}]}])));
    assert!(twice.contains("a excluded record"), "{twice}");
    assert!(refused(select(json!([]))).contains("no operation"));
    assert!(
        refused(select(json!([{"op": "exclude_records", "records": []}])))
            .contains("names no record")
    );
}

#[test]
fn a_population_restriction_keeps_each_remaining_subject_whole_with_its_covariate() {
    let kept = resolved_records(&select(
        json!([{"op": "keep_subjects", "subjects": ["s3", "s1"]}]),
    ));
    let source = document()["records"].as_array().unwrap().clone();
    let expected: Vec<Value> = source
        .iter()
        .filter(|r| r["subject"] != "s2")
        .cloned()
        .collect();
    assert_eq!(kept, expected, "source order, nothing else touched");
    let dropped = resolve(
        &bytes(),
        &select(
            json!([{"op": "drop_subjects", "subjects": ["s2"], "reason": "protocol deviation"}]),
        ),
    )
    .unwrap();
    assert_eq!(dropped.effective.subject_count, 2);
    assert_eq!(subjects(&dropped.bytes).unwrap(), ["s1", "s3"]);
    assert!(refused(select(
        json!([{"op": "keep_subjects", "subjects": ["s1", "s2", "s3"]}])
    ))
    .contains("selects nothing"));
    assert!(refused(select(
        json!([{"op": "drop_subjects", "subjects": ["s1", "s2", "s3"], "reason": "x"}])
    ))
    .contains("no data would remain"));
    assert!(refused(select(
        json!([{"op": "drop_subjects", "subjects": ["s2"], "reason": ""}])
    ))
    .contains("gives no reason"));
    assert!(refused(select(
        json!([{"op": "keep_subjects", "subjects": ["s1", "s1"]}])
    ))
    .contains("twice"));
}

#[test]
fn a_bootstrap_keeps_multiplicity_synthetic_subjects_covariates_and_draw_order() {
    let draws = json!([
        {"source_subject": "s3", "subject": "b1"},
        {"source_subject": "s1", "subject": "b2"},
        {"source_subject": "s1", "subject": "b3"}]);
    let resolved = resolve(
        &bytes(),
        &select(json!([{"op": "resample", "seed": 7, "draws": draws}])),
    )
    .unwrap();
    let document: Value = serde_json::from_slice(&resolved.bytes).unwrap();
    let records = document["records"].as_array().unwrap();
    let source = self::document()["records"].as_array().unwrap().clone();
    let of = |s: &str| source.iter().filter(|r| r["subject"] == s).count();
    assert_eq!(
        records.len(),
        of("s3") + 2 * of("s1"),
        "s1 drawn twice appears twice"
    );
    assert_eq!(resolved.effective.subject_count, 3);
    // Draw order, and each copy is its source subject's records under the synthetic id.
    let order: Vec<&str> = records
        .iter()
        .map(|r| r["subject"].as_str().unwrap())
        .collect();
    let first_b2 = order.iter().position(|s| *s == "b2").unwrap();
    assert!(order[..first_b2].iter().all(|s| *s == "b1"));
    for (synthetic, from) in [("b1", "s3"), ("b2", "s1"), ("b3", "s1")] {
        let copy: Vec<Value> = records
            .iter()
            .filter(|r| r["subject"] == synthetic)
            .map(|r| {
                let mut r = r.clone();
                r["subject"] = from.into();
                r
            })
            .collect();
        let original: Vec<Value> = source
            .iter()
            .filter(|r| r["subject"] == from)
            .cloned()
            .collect();
        assert_eq!(
            copy, original,
            "{synthetic} carries {from}'s records, covariate included"
        );
    }
    assert!(
        refused(select(json!([{"op": "resample", "seed": 1, "draws": [
        {"source_subject": "s1", "subject": "b"}, {"source_subject": "s2", "subject": "b"}]}])))
        .contains("twice")
    );
    assert!(
        refused(select(json!([{"op": "resample", "seed": 1, "draws": [
        {"source_subject": "s9", "subject": "b"}]}])))
        .contains("not in the data")
    );

    // The generator: a seed gives the same draws, written into the view.
    let names: Vec<String> = ["s1", "s2", "s3"].iter().map(|s| s.to_string()).collect();
    let a = bootstrap_draws(&names, 42, 3);
    assert_eq!(a, bootstrap_draws(&names, 42, 3));
    assert_ne!(a, bootstrap_draws(&names, 43, 3));
    assert!(a
        .iter()
        .enumerate()
        .all(|(k, d)| d.subject == format!("boot-42-{}-{}", k + 1, d.source_subject)));
    // Operations compose in order: an exclusion inside a resampled subject follows its copies.
    let composed = resolved_records(&select(json!([
        {"op": "exclude_records", "records": [{"subject": "s1", "source_row": 2, "reason": "r"}]},
        {"op": "resample", "seed": 7, "draws": [{"source_subject": "s1", "subject": "c1"},
                                                {"source_subject": "s1", "subject": "c2"}]}])));
    assert_eq!(
        composed
            .iter()
            .filter(|r| r["kind"] == "excluded_observation")
            .count(),
        2
    );
}

fn store_with_data(dir: &Path) -> (Store, DataArtifact) {
    let store = Store::init(
        &dir.join("project"),
        Project {
            schema_version: PROJECT_SCHEMA.into(),
            project_id: "proj-20261019-120000-0001".into(),
            name: "views".into(),
            created_at: "2026-10-19T12:00:00Z".into(),
            layout_version: layout::LAYOUT_VERSION,
            store: StoreDeclaration::Local,
        },
    )
    .unwrap();
    let data = register_data(
        &store,
        &bytes(),
        DataKind::CanonicalEvents,
        None,
        &recorder(),
    )
    .unwrap();
    register_whole_view(&store, &data).unwrap();
    (store, data)
}

fn drop_op(subject: &str) -> Vec<SelectionOperation> {
    vec![SelectionOperation::DropSubjects {
        subjects: vec![subject.into()],
        reason: "a reason".into(),
    }]
}

#[test]
fn changed_view_semantics_never_share_an_identity_and_a_filtered_dataset_is_derived_not_stored() {
    let dir = scratch("derive");
    let (store, data) = store_with_data(&dir);
    let objects_before = fs::read_dir(store.root().join("objects/sha256"))
        .unwrap()
        .count();
    let (a, _) =
        register_view(&store, &ViewBase::Data(data.data_id.clone()), drop_op("s2")).unwrap();
    let (b, _) =
        register_view(&store, &ViewBase::Data(data.data_id.clone()), drop_op("s3")).unwrap();
    assert_ne!(a.view_id, b.view_id);
    assert_ne!(a.effective.digest, b.effective.digest);
    let (again, _) =
        register_view(&store, &ViewBase::Data(data.data_id.clone()), drop_op("s2")).unwrap();
    assert_eq!(again, a, "the same selection is the same view");
    // A view extends another over the same source: its operations follow the base's.
    let (c, _) = register_view(&store, &ViewBase::View(a.view_id.clone()), drop_op("s3")).unwrap();
    assert_eq!(c.source, data.data_id);
    assert_eq!(c.effective.subject_count, 1);

    // Nothing was stored: the filtered datasets are derivable, not missing.
    assert_eq!(
        fs::read_dir(store.root().join("objects/sha256"))
            .unwrap()
            .count(),
        objects_before
    );
    assert!(!store.object_path(&a.effective.digest).exists());
    assert_eq!(
        store.payload_state(&a.effective.digest),
        PayloadState::Derivable {
            view: a.view_id.clone()
        }
    );
    let verification = store.verify().unwrap();
    assert!(verification.valid, "{verification:?}");
    assert_eq!(verification.counts["payloads_derivable"], 3);
    // Derived on demand into the cache and checked; a damaged cache entry is derived again.
    let path = store.payload_path(&a.effective.digest).unwrap();
    assert!(path.starts_with(store.root().join("cache/derived")));
    assert_eq!(
        Digest::of_bytes(&fs::read(&path).unwrap()),
        a.effective.digest
    );
    fs::write(&path, b"damaged").unwrap();
    let path = store.payload_path(&a.effective.digest).unwrap();
    assert_eq!(
        Digest::of_bytes(&fs::read(&path).unwrap()),
        a.effective.digest
    );
    assert_eq!(
        store.read_object(&a.effective.digest).unwrap(),
        resolve(&bytes(), &a.selection).unwrap().bytes
    );

    // A view pinning a digest its selection does not resolve to: the ordinary verification
    // cannot tell, the rederiving one names it, and materializing it is refused.
    let mut wrong = a.clone();
    wrong.effective.digest = Digest::of_bytes(b"not this selection");
    wrong.view_id = String::new();
    let wrong = wrong.with_id().unwrap();
    store.record_view(&wrong).unwrap();
    assert!(store.verify().unwrap().valid);
    let deep = store.verify_rederiving().unwrap();
    assert!(!deep.valid);
    let named = deep
        .manifests
        .iter()
        .find(|m| m.id == wrong.view_id)
        .unwrap();
    assert!(named.errors[0].contains("resolves to"), "{named:?}");
    let error = store
        .payload_path(&wrong.effective.digest)
        .unwrap_err()
        .to_string();
    assert!(error.contains("no longer resolves"), "{error}");

    // A damaged source: nothing derives from it, so the filtered dataset is missing.
    let source = store.object_path(&data.payload);
    let mut permissions = fs::metadata(&source).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    permissions.set_readonly(false);
    fs::set_permissions(&source, permissions).unwrap();
    fs::write(&source, b"{}").unwrap();
    fs::remove_dir_all(store.root().join("cache")).unwrap();
    assert_eq!(
        store.payload_state(&a.effective.digest),
        PayloadState::Missing
    );
    assert!(store.payload_path(&a.effective.digest).is_err());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_run_over_a_filtered_view_stores_no_events_and_still_materializes_and_travels() {
    let dir = scratch("run");
    let (store, data) = store_with_data(&dir);
    let (view, resolved) = register_view(
        &store,
        &ViewBase::Data(data.data_id.clone()),
        vec![SelectionOperation::Resample {
            seed: 3,
            draws: bootstrap_draws(&["s1".into(), "s2".into(), "s3".into()], 3, 3),
        }],
    )
    .unwrap();
    let model = fs::read(root().join(MODEL_INPUT)).unwrap();
    register_model(
        &store,
        &model,
        Derivation::Created,
        Capture::Recorded,
        None,
        &recorder(),
    )
    .unwrap();
    let builder = RunBundleBuilder::new(
        "placeholder",
        "simulate",
        RunBundleStatus::Success,
        BundleEnvironment {
            os: "test".into(),
            arch: "test".into(),
            rustc_version: "test".into(),
            cli_args: vec![],
            git_commit: None,
            frontend: None,
        },
        model,
        resolved.bytes.clone(),
        b"{}\n".to_vec(),
    )
    .with_artifact(
        "report",
        "report.json",
        "simulation",
        b"{\"ok\": true}\n".to_vec(),
    );
    let attempt = JobId::parse("simulate-20261019-120000-0001").unwrap();
    let published = publish_run(&store, &builder, &attempt, "2026-10-19T12:00:00Z".into()).unwrap();
    assert_eq!(published.record.events.digest, view.effective.digest);
    assert!(
        !store.object_path(&view.effective.digest).exists(),
        "no copy of the cut"
    );
    let bundle = dir.join("bundle");
    materialize_run(&store, &published.record.run_id, &bundle).unwrap();
    let report = verify_run_bundle(&bundle).unwrap();
    assert!(report.valid, "{:?}", report.errors);
    assert_eq!(
        fs::read(bundle.join("events.json")).unwrap(),
        resolved.bytes
    );

    // The archive carries the source and the view, never the derived bytes; imported, it derives.
    let archive = dir.join("archive");
    let manifest =
        export_archive(&store, &archive, &ExportOptions::default(), &recorder()).unwrap();
    let derived = manifest
        .payloads
        .iter()
        .find(|p| p.digest == view.effective.digest)
        .unwrap();
    assert_eq!(
        derived.disposition,
        PayloadDisposition::Derivable {
            view: view.view_id.clone()
        }
    );
    assert!(!archive
        .join("objects")
        .join(view.effective.digest.object_path())
        .exists());
    assert!(
        manifest.operations_unavailable.is_empty(),
        "{:?}",
        manifest.operations_unavailable
    );
    let (imported, verification) = import_archive(&archive, &dir.join("imported")).unwrap();
    assert!(verification.valid, "{verification:?}");
    assert_eq!(
        imported.read_object(&view.effective.digest).unwrap(),
        resolved.bytes
    );
    // Withholding the data makes the derived dataset unavailable too, by name.
    let restricted = export_archive(
        &store,
        &dir.join("restricted"),
        &ExportOptions {
            withhold_data: true,
            ..ExportOptions::default()
        },
        &recorder(),
    )
    .unwrap();
    assert!(
        restricted
            .operations_unavailable
            .iter()
            .any(|o| o.contains(&view.view_id) && o.contains("not derivable")),
        "{:?}",
        restricted.operations_unavailable
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_whole_selection_is_the_sources_own_bytes_and_an_empty_or_unknown_subject_list_is_refused() {
    // The whole document resolves to its own bytes, pinned by their digest and counts.
    let source = bytes();
    let whole = resolve(&source, &Selection::Whole).unwrap();
    assert_eq!(whole.bytes, source);
    assert_eq!(whole.effective.digest, Digest::of_bytes(&source));
    assert_eq!(
        whole.effective.record_count,
        document()["records"].as_array().unwrap().len() as u64
    );
    assert_eq!(whole.effective.subject_count, 3);

    // A subject list that names nothing, or names a subject the data do not hold.
    for (operation, word) in [
        (
            json!({"op": "keep_subjects", "subjects": []}),
            "keep_subjects names no subject",
        ),
        (
            json!({"op": "drop_subjects", "subjects": [], "reason": "none"}),
            "drop_subjects names no subject",
        ),
        (
            json!({"op": "keep_subjects", "subjects": ["s9"]}),
            "keep_subjects names subject `s9`, which is not in the data",
        ),
        (
            json!({"op": "drop_subjects", "subjects": ["s1", "s9"], "reason": "gone"}),
            "drop_subjects names subject `s9`, which is not in the data",
        ),
        (
            json!({"op": "drop_subjects", "subjects": ["s2", "s2"], "reason": "twice"}),
            "drop_subjects names subject `s2` twice",
        ),
        (
            json!({"op": "resample", "seed": 1, "draws": []}),
            "resample draws nothing",
        ),
    ] {
        let error = refused(select(json!([operation])));
        assert!(error.contains(word), "{error}");
        assert!(error.starts_with("selection: operation 1:"), "{error}");
    }
}

#[test]
fn a_row_that_holds_several_observations_names_none_of_them() {
    // A second observation-class record on subject s1's row 1: the row no longer names one
    // observation, and the exclusion is refused rather than applied to either.
    let mut doubled = document();
    doubled["records"].as_array_mut().unwrap().push(json!({
        "subject": "s1", "time": 0.5, "order": 1, "source_row": 1,
        "kind": "observation", "value": 9.0}));
    let mut source = serde_json::to_vec_pretty(&doubled).unwrap();
    source.push(b'\n');
    let selection = select(json!([{"op": "exclude_records", "records": [
        {"subject": "s1", "source_row": 1, "reason": "duplicate assay"}]}]));
    let error = resolve(&source, &selection).unwrap_err().to_string();
    assert!(
        error.contains("subject `s1` row 1, which holds 2 observations"),
        "{error}"
    );
    assert!(error.contains("does not name one"), "{error}");
    // The same exclusion on the unmodified document names exactly one record.
    assert!(resolve(&bytes(), &selection).is_ok());
}

#[test]
fn a_view_selects_from_canonical_events_with_at_least_one_operation() {
    let dir = scratch("base");
    let (store, data) = store_with_data(&dir);
    let csv = register_data(
        &store,
        b"id,time,dv\n1,0,0.5\n",
        DataKind::SourceCsv,
        None,
        &recorder(),
    )
    .unwrap();
    let error = register_view(&store, &ViewBase::Data(csv.data_id.clone()), drop_op("s1"))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(&csv.data_id) && error.contains("not a canonical events artifact"),
        "{error}"
    );
    let error = register_view(&store, &ViewBase::Data(data.data_id.clone()), vec![])
        .unwrap_err()
        .to_string();
    assert!(error.contains("at least one operation"), "{error}");
    // Extending the whole view with nothing is the same refusal: the whole view is add-data's.
    let whole = register_whole_view(&store, &data).unwrap();
    let error = register_view(&store, &ViewBase::View(whole.view_id.clone()), vec![])
        .unwrap_err()
        .to_string();
    assert!(error.contains("at least one operation"), "{error}");
    // Extending it with one operation is a view over the data, and nothing else was recorded.
    let (view, _) = register_view(
        &store,
        &ViewBase::View(whole.view_id.clone()),
        drop_op("s1"),
    )
    .unwrap();
    assert_eq!(view.source, data.data_id);
    assert_eq!(view.effective.subject_count, 2);
    assert_eq!(store.list_ids(layout::VIEWS_DIR).unwrap().len(), 2);
    let _ = fs::remove_dir_all(&dir);
}
