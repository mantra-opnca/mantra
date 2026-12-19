//! The run table and the project archive (issue #290): a table whose bytes are a function of
//! the store; an archive that moves to a clean root, imports, verifies and materializes a run
//! the standalone verifier accepts; a restricted archive whose withheld and external payloads
//! are reported by their own words and whose unavailable operations are named.

use mantra_interop::bundle::verify_run_bundle;
use mantra_jobs::{JobId, JobState};
use mantra_project::archive::{export_archive, import_archive, read_archive, PayloadDisposition};
use mantra_project::fixtures::{EVENTS_INPUT, GOLDEN_BUNDLE, MODEL_INPUT};
use mantra_project::provenance::{Capture, Derivation};
use mantra_project::*;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-archive-{label}-{}", std::process::id()));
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
        recorded_at: "2026-10-18T13:00:00Z".into(),
    }
}

fn init(dir: &Path, project_id: &str) -> Store {
    Store::init(
        dir,
        Project {
            schema_version: PROJECT_SCHEMA.into(),
            project_id: project_id.into(),
            name: "archive-test".into(),
            created_at: "2026-10-18T13:00:00Z".into(),
            layout_version: layout::LAYOUT_VERSION,
            store: StoreDeclaration::Local,
        },
    )
    .unwrap()
}

/// A project with a root revision and data of its own, a fit analysis, the golden bundle as a
/// completed attempt, a failed attempt of the analysis, and names.
fn populated(dir: &Path) -> Store {
    let store = init(dir, "proj-20261018-130000-0001");
    let revision = register_model(
        &store,
        &fs::read(root().join(MODEL_INPUT)).unwrap(),
        Derivation::Created,
        Capture::Recorded,
        None,
        &recorder(),
    )
    .unwrap();
    let data = register_data(
        &store,
        &fs::read(root().join(EVENTS_INPUT)).unwrap(),
        DataKind::CanonicalEvents,
        None,
        &recorder(),
    )
    .unwrap();
    let view = register_whole_view(&store, &data).unwrap();
    let analysis = record_analysis(
        &store,
        &AnalysisInputs {
            command: "fit".into(),
            revision: &revision,
            view: &view,
            requests: BTreeMap::new(),
            runtime_policy: serde_json::to_vec_pretty(&mantra_model::RuntimePolicy::default())
                .unwrap(),
            arguments: vec!["--max-iterations".into(), "2".into()],
            engine_version: "test".into(),
            events_schema_version: data.events.as_ref().unwrap().schema_version.clone(),
        },
    )
    .unwrap();
    let ingested = ingest_bundle(
        &store,
        &root().join(GOLDEN_BUNDLE),
        &JobId::parse("import-20261018-130000-0001").unwrap(),
        &recorder(),
    )
    .unwrap();
    store
        .record_attempt(&Attempt {
            schema_version: ATTEMPT_SCHEMA.into(),
            attempt_id: "fit-20261018-130000-0002".into(),
            analysis_id: analysis.analysis_id.clone(),
            fingerprint: analysis.fingerprint.clone(),
            job: None,
            execution: ExecutionRecord {
                state: JobState::Failed,
                started_at: Some("2026-10-18T13:00:00Z".into()),
                ended_at: Some("2026-10-18T13:01:00Z".into()),
                exit: None,
            },
            environment: ingested.run.environment.clone(),
            runtime: RuntimeRecord::default(),
            scientific_status: None,
            warnings_count: 0,
            failures_count: 0,
            run_id: None,
            reused_from: None,
            failure: None,
            external: None,
            activity: None,
        })
        .unwrap();
    store
        .set_ref(
            "base",
            RefTarget {
                kind: RefKind::Revision,
                id: revision.revision_id.clone(),
            },
        )
        .unwrap();
    store
        .set_ref(
            "golden",
            RefTarget {
                kind: RefKind::Attempt,
                id: ingested.attempt.attempt_id.clone(),
            },
        )
        .unwrap();
    store
}

#[test]
fn the_run_table_is_a_function_of_the_store_with_every_attempt_a_row() {
    let dir = scratch("run-table");
    let store = populated(&dir);
    let table = run_table(&store).unwrap();
    assert_eq!(table.schema_version, RUN_TABLE_SCHEMA);
    assert_eq!(table.rows.len(), 2);
    // Sorted by attempt id: `fit-...` before `import-...`.
    assert_eq!(table.rows[0].attempt_id, "fit-20261018-130000-0002");
    assert_eq!(table.rows[0].execution_state, JobState::Failed);
    assert!(table.rows[0].result.is_none());
    assert_eq!(
        table.rows[0].result_note.as_deref(),
        Some("no result was recorded")
    );
    assert_eq!(table.rows[0].revision_names, vec!["base".to_string()]);
    let golden = &table.rows[1];
    assert_eq!(golden.attempt_names, vec!["golden".to_string()]);
    assert_eq!(golden.command, "fit");
    let result = golden.result.as_ref().unwrap();
    assert_eq!(result.objective_name, "LaplaceContinuous");
    assert!(result.converged);
    let fit: mantra_fit::FitResult = serde_json::from_slice(
        &fs::read(root().join(GOLDEN_BUNDLE).join("estimates.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(result.objective, fit.objective);
    // Two readings are the same bytes; a renamed ref changes the names and nothing else.
    let again = serde_json::to_vec(&run_table(&store).unwrap()).unwrap();
    assert_eq!(again, serde_json::to_vec(&table).unwrap());
    store
        .update_refs(None, |refs| {
            refs.remove("golden");
        })
        .unwrap();
    let renamed = run_table(&store).unwrap();
    assert!(renamed.rows[1].attempt_names.is_empty());
    assert_eq!(renamed.rows[1].fingerprint, golden.fingerprint);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn an_archive_moves_to_a_clean_root_imports_verifies_and_materializes() {
    let dir = scratch("whole");
    let store = populated(&dir);
    let archive = dir.join("export");
    let manifest =
        export_archive(&store, &archive, &ExportOptions::default(), &recorder()).unwrap();
    assert_eq!(manifest.schema_version, PROJECT_ARCHIVE_SCHEMA);
    assert!(manifest
        .payloads
        .iter()
        .all(|p| p.disposition == PayloadDisposition::Included));
    assert!(manifest.operations_unavailable.is_empty());
    assert_eq!(manifest.manifests["attempts"].len(), 2);
    assert_eq!(manifest.manifests["runs"].len(), 1);
    // Each payload once: the archive's objects are the distinct digests the manifests name.
    let objects = count_files(&archive.join("objects/sha256"));
    assert_eq!(objects, manifest.payloads.len());
    assert!(!archive.join("jobs").exists() && !archive.join("lock").exists());
    // An export into a directory that exists is refused.
    let error = export_archive(&store, &archive, &ExportOptions::default(), &recorder())
        .unwrap_err()
        .to_string();
    assert!(error.contains("exists"), "{error}");

    let base = store.resolve("base").unwrap();
    // Move it: a clean root, nothing of the source store reachable.
    let moved_root = scratch("whole-moved");
    let moved = moved_root.join("received");
    fs::rename(&archive, &moved).unwrap();
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(read_archive(&moved).unwrap(), manifest);
    let into = moved_root.join("project");
    let (imported, verification) = import_archive(&moved, &into).unwrap();
    assert!(verification.valid, "{verification:?}");
    assert_eq!(verification.counts["attempts"], 2);
    assert_eq!(
        verification.counts["payloads_present"],
        manifest.payloads.len() as u64
    );
    assert_eq!(imported.project().project_id, "proj-20261018-130000-0001");
    assert_eq!(imported.resolve("base").unwrap(), base);
    // The run table of the imported project is the source's.
    let table = run_table(&imported).unwrap();
    assert_eq!(table.rows.len(), 2);
    assert!(table.rows[1].result.is_some());
    // The run materializes and the standalone verifier accepts it.
    let run_id = imported
        .attempt("import-20261018-130000-0001")
        .unwrap()
        .run_id
        .unwrap();
    let bundle = moved_root.join("bundle");
    materialize_run(&imported, &run_id, &bundle).unwrap();
    let report = verify_run_bundle(&bundle).unwrap();
    assert!(report.valid, "{:?}", report.errors);
    // Importing again merges: every manifest identical, nothing doubled.
    let (_, again) = import_archive(&moved, &into).unwrap();
    assert!(again.valid);
    assert_eq!(again.counts["attempts"], 2);
    // An altered payload in the archive is refused by name, not published under its name.
    let altered_root = scratch("whole-altered");
    let altered = altered_root.join("archive");
    copy_dir(&moved, &altered);
    let victim = manifest.payloads[0].digest.object_path();
    let path = altered.join("objects").join(&victim);
    let mut permissions = fs::metadata(&path).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    permissions.set_readonly(false);
    fs::set_permissions(&path, permissions).unwrap();
    fs::write(&path, b"tampered").unwrap();
    let error = import_archive(&altered, &altered_root.join("project"))
        .unwrap_err()
        .to_string();
    assert!(error.contains("is altered"), "{error}");
    let _ = fs::remove_dir_all(&moved_root);
    let _ = fs::remove_dir_all(&altered_root);
}

#[test]
fn a_restricted_archive_declares_withheld_and_external_payloads_and_what_they_stop() {
    let dir = scratch("restricted");
    let store = populated(&dir);
    let run = store
        .run(
            &store
                .attempt("import-20261018-130000-0001")
                .unwrap()
                .run_id
                .unwrap(),
        )
        .unwrap();
    let estimates = run
        .artifacts
        .iter()
        .find(|a| a.kind == "fit_estimates")
        .unwrap()
        .digest
        .clone();
    let mut external = BTreeMap::new();
    external.insert(
        estimates.hex.clone(),
        "s3://trial-archive/estimates".to_string(),
    );
    let archive = dir.join("restricted");
    let manifest = export_archive(
        &store,
        &archive,
        &ExportOptions {
            withhold_data: true,
            external,
        },
        &recorder(),
    )
    .unwrap();
    // Both events payloads (the project's own and the bundle's) are withheld; the estimates are
    // external; everything else is included.
    let withheld: Vec<&str> = manifest
        .payloads
        .iter()
        .filter(|p| matches!(p.disposition, PayloadDisposition::Withheld { .. }))
        .map(|p| p.digest.hex.as_str())
        .collect();
    assert_eq!(withheld.len(), 2, "{manifest:?}");
    assert!(withheld.contains(&run.events.digest.hex.as_str()));
    assert_eq!(
        manifest.payload(&estimates.hex).unwrap().disposition,
        PayloadDisposition::External {
            locator: "s3://trial-archive/estimates".into(),
            reason: "declared external at export".into()
        }
    );
    assert!(!archive
        .join("objects")
        .join(run.events.digest.object_path())
        .exists());
    assert!(archive
        .join("objects/withheld")
        .join(format!("{}.json", run.events.digest.hex))
        .exists());
    // What the archive cannot do, by name.
    let unavailable = manifest.operations_unavailable.join("\n");
    assert!(
        unavailable.contains(&format!("materialize run {}", run.run_id))
            && unavailable.contains("is withheld")
            && unavailable.contains("is external"),
        "{unavailable}"
    );
    assert!(
        unavailable.contains("compare attempt import-20261018-130000-0001"),
        "{unavailable}"
    );
    assert!(
        unavailable.contains("submit a step on view"),
        "{unavailable}"
    );
    // A locator for a payload no manifest names is refused.
    let mut stray = BTreeMap::new();
    stray.insert("0".repeat(64), "nowhere".to_string());
    let error = export_archive(
        &store,
        &dir.join("stray"),
        &ExportOptions {
            withhold_data: false,
            external: stray,
        },
        &recorder(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("no manifest names payload"), "{error}");

    // Imported on a clean root: the states are reported by their own words, the project is not
    // whole, and the operations refuse by the state's name. The table is still complete.
    let moved_root = scratch("restricted-moved");
    let moved = moved_root.join("archive");
    fs::rename(&archive, &moved).unwrap();
    let (imported, verification) = import_archive(&moved, &moved_root.join("project")).unwrap();
    assert!(!verification.valid);
    assert!(verification.manifests.iter().all(|m| m.errors.is_empty()));
    assert_eq!(verification.counts["payloads_withheld"], 2);
    assert_eq!(verification.counts["payloads_external"], 1);
    assert!(!verification.counts.contains_key("payloads_missing"));
    assert_eq!(
        imported.payload_state(&estimates),
        PayloadState::External {
            locator: "s3://trial-archive/estimates".into(),
            reason: "declared external at export".into()
        }
    );
    assert_eq!(
        imported.payload_state(&run.events.digest).word(),
        "withheld"
    );
    let error = materialize_run(&imported, &run.run_id, &moved_root.join("bundle"))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("is withheld") || error.contains("is external"),
        "{error}"
    );
    let error = compare(
        &imported,
        "import-20261018-130000-0001",
        &["fit-20261018-130000-0002".into()],
        None,
        &recorder(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("cannot be compared") && error.contains("is external"),
        "{error}"
    );
    let table = run_table(&imported).unwrap();
    assert_eq!(table.rows.len(), 2);
    assert!(table.rows[1].result.is_none());
    assert!(
        table.rows[1]
            .result_note
            .as_deref()
            .unwrap()
            .contains("is external"),
        "{:?}",
        table.rows[1].result_note
    );
    // `project artifact` (issue #430) refuses the external estimates and an attempt with no
    // run by name.
    let error = imported
        .run_artifact("import-20261018-130000-0001", "fit_estimates")
        .unwrap_err()
        .to_string();
    assert!(error.contains("is external"), "{error}");
    let error = imported
        .run_artifact("fit-20261018-130000-0002", "fit_estimates")
        .unwrap_err()
        .to_string();
    assert!(error.contains("recorded no run"), "{error}");
    let (_, configuration) = imported
        .run_artifact(&run.run_id, "fit_configuration")
        .unwrap();
    assert_eq!(configuration.kind, "fit_configuration");
    // Re-exporting the restricted project carries the states; nothing becomes "missing".
    let again = export_archive(
        &imported,
        &moved_root.join("again"),
        &ExportOptions::default(),
        &recorder(),
    )
    .unwrap();
    assert_eq!(
        again.payload(&estimates.hex).unwrap().disposition.word(),
        "external"
    );
    assert_eq!(
        again
            .payloads
            .iter()
            .filter(|p| p.disposition.word() == "withheld")
            .count(),
        2
    );
    // A merge into a store that holds the bytes keeps them: the import never withholds what is
    // present.
    let whole_root = scratch("restricted-into-whole");
    let whole = whole_root.join("project");
    copy_dir(&dir, &whole);
    let (merged, verification) = import_archive(&moved, &whole).unwrap();
    assert!(verification.valid, "{verification:?}");
    assert_eq!(merged.payload_state(&estimates), PayloadState::Present);
    // A different project is refused.
    let other_root = scratch("restricted-other");
    init(&other_root.join("other"), "proj-20261018-130000-0009");
    let error = import_archive(&moved, &other_root.join("other"))
        .unwrap_err()
        .to_string();
    assert!(error.contains("holds project"), "{error}");
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&moved_root);
    let _ = fs::remove_dir_all(&whole_root);
    let _ = fs::remove_dir_all(&other_root);
}

fn count_files(dir: &Path) -> usize {
    let mut count = 0;
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            count += count_files(&path);
        } else {
            count += 1;
        }
    }
    count
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn writable(path: &Path) {
    let mut permissions = fs::metadata(path).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    permissions.set_readonly(false);
    fs::set_permissions(path, permissions).unwrap();
}

#[cfg(unix)]
fn unreadable(path: &Path, on: bool) {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(
        path,
        fs::Permissions::from_mode(if on { 0o000 } else { 0o444 }),
    )
    .unwrap();
}

#[test]
fn a_run_record_naming_a_path_outside_its_bundle_is_refused_on_import_and_materialize() {
    for path in [
        "../../escaped.json",
        "/tmp/escaped.json",
        "./estimates.json",
        "",
    ] {
        assert!(run_record::safe_relative_path(path).is_err(), "{path:?}");
    }
    assert!(run_record::safe_relative_path("model/package.json").is_ok());

    let dir = scratch("traversal");
    let store = populated(&dir);
    let archive = dir.join("export");
    let manifest =
        export_archive(&store, &archive, &ExportOptions::default(), &recorder()).unwrap();
    let run_id = &manifest.manifests["runs"][0];
    let file = archive
        .join("manifests/runs")
        .join(format!("{run_id}.json"));
    writable(&file);
    let mut record: serde_json::Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
    record["artifacts"][0]["path"] = "../../escaped.json".into();
    fs::write(&file, serde_json::to_vec_pretty(&record).unwrap()).unwrap();
    let into = dir.join("imported");
    let error = import_archive(&archive, &into).unwrap_err().to_string();
    assert!(error.contains("leaves the bundle"), "{error}");
    assert!(!into.join("manifests/runs").exists(), "nothing written");

    // The same record placed in a store by hand: materialize refuses before writing anything.
    let in_store = store
        .root()
        .join("manifests/runs")
        .join(format!("{run_id}.json"));
    writable(&in_store);
    fs::write(&in_store, serde_json::to_vec_pretty(&record).unwrap()).unwrap();
    let bundle = dir.join("out/bundle");
    let error = materialize_run(&store, run_id, &bundle)
        .unwrap_err()
        .to_string();
    assert!(error.contains("leaves the bundle"), "{error}");
    assert!(!dir.join("escaped.json").exists() && !dir.join("out").exists());
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn an_export_or_import_interrupted_midway_leaves_no_record_naming_incomplete_content() {
    let dir = scratch("interrupted");
    let store = populated(&dir);
    let archive = dir.join("export");
    let manifest =
        export_archive(&store, &archive, &ExportOptions::default(), &recorder()).unwrap();
    // The largest payload, so the failure falls after other payloads were copied.
    let victim = manifest
        .payloads
        .iter()
        .max_by_key(|p| p.digest.size_bytes)
        .unwrap()
        .digest
        .clone();

    // Export: the copy fails after the project file, the refs and every manifest were staged
    // (a file stands where the staging directory's `objects/` must go). The export fails, and
    // neither the target nor its staging directory is left.
    let target = dir.join("export-2");
    let staging = dir.join(format!("export-2.staging.{}", std::process::id()));
    fs::create_dir_all(&staging).unwrap();
    fs::write(staging.join("objects"), b"in the way").unwrap();
    assert!(export_archive(&store, &target, &ExportOptions::default(), &recorder()).is_err());
    assert!(!target.exists());
    assert!(!staging.exists(), "the staging directory was removed");

    // Import: the archive's copy of that payload is unreadable midway through the objects. The
    // import fails before any manifest is written, so nothing in the new store names content it
    // lacks, and the store verifies.
    let archived = archive.join("objects").join(victim.object_path());
    unreadable(&archived, true);
    let into = dir.join("imported");
    assert!(import_archive(&archive, &into).is_err());
    unreadable(&archived, false);
    let partial = Store::open(&into).unwrap();
    let verification = partial.verify().unwrap();
    assert!(verification.valid, "{verification:?}");
    assert!(verification.manifests.is_empty(), "no manifest was written");
    assert_eq!(partial.payload_state(&victim), PayloadState::Missing);
    // Run again with the archive whole, the import completes over the partial one.
    let (_, whole) = import_archive(&archive, &into).unwrap();
    assert!(whole.valid);
    assert_eq!(whole.counts["attempts"], 2);
    let _ = fs::remove_dir_all(&dir);
}

// ---- identifying fields (issue #430) --------------------------------------------------------

/// Every file under `dir`, by its path relative to `dir` written with `/` on every platform, with
/// its bytes as text.
fn texts(dir: &Path) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(next) = stack.pop() {
        for entry in fs::read_dir(&next).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else {
                let relative = path
                    .strip_prefix(dir)
                    .unwrap()
                    .components()
                    .map(|part| part.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/");
                out.insert(
                    relative,
                    String::from_utf8_lossy(&fs::read(&path).unwrap()).into_owned(),
                );
            }
        }
    }
    out
}

#[test]
fn an_export_withholds_paths_user_and_host_from_its_copies_and_merges_back() {
    let dir = scratch("identifying");
    let store = populated(&dir);
    let someone = Recorder {
        agent: Agent {
            frontend: "test".into(),
            user: Some("someone".into()),
        },
        recorded_at: "2026-10-18T13:02:00Z".into(),
    };
    // A content-addressed record made by a named user: its id is a hash over that name.
    let source = register_data(
        &store,
        b"ID,TIME,DV\n1,0,1\n",
        DataKind::SourceCsv,
        None,
        &someone,
    )
    .unwrap();
    let failed = store.attempt("fit-20261018-130000-0002").unwrap();
    let inside = dir.join("inputs").join("events.csv");
    let mut attempt = failed.clone();
    attempt.attempt_id = "fit-20261018-130000-0003".into();
    attempt.environment.cli_args = vec![
        "/opt/someone/bin/mantra".into(),
        "fit".into(),
        inside.to_string_lossy().into_owned(),
        "/Users/someone/private/model.json".into(),
        format!("--output={}", dir.join("out.json").display()),
        "--bundle=/Users/someone/private/bundle".into(),
        "--max-iterations".into(),
        "2".into(),
    ];
    attempt.environment.frontend = Some(mantra_interop::bundle::BundleFrontend {
        name: "mantra-r".into(),
        version: "0.1.0".into(),
        call: "mantra_fit(model = \"/Users/someone/private/model.json\", events = 'e.json')".into(),
    });
    store.record_attempt(&attempt).unwrap();
    // A job record that names its host: jobs are never part of an archive.
    let job = dir.join("jobs").join("fit-20261018-130000-0003");
    fs::create_dir_all(&job).unwrap();
    fs::write(
        job.join("supervisor.json"),
        br#"{"hostname": "node07.cluster"}"#,
    )
    .unwrap();

    let archive = dir.join("export");
    let manifest = export_archive(&store, &archive, &ExportOptions::default(), &someone).unwrap();
    let files = texts(&archive);
    for (path, text) in &files {
        assert!(!text.contains("node07"), "{path} names the host");
        assert!(
            !text.contains("/Users/someone"),
            "{path} names a path outside the project"
        );
        assert!(
            !text.contains("/opt/someone"),
            "{path} names a path outside the project"
        );
        assert!(
            !text.contains(&*dir.to_string_lossy()),
            "{path} names the project's absolute root"
        );
    }
    // The user's name is only where an id is a hash over it, and the archive says so.
    let retained: Vec<&RetainedField> = manifest.retained_fields.iter().collect();
    assert_eq!(retained.len(), 1, "{retained:?}");
    assert_eq!(retained[0].field, IdentifyingField::AgentUser);
    assert_eq!(retained[0].manifests, vec![source.data_id.clone()]);
    for (path, text) in &files {
        if text.contains("someone") {
            assert!(path.starts_with("manifests/data/"), "{path} names the user");
        }
    }
    assert_eq!(manifest.agent.user, None);
    // The marker names each field withheld and the copies it changed.
    let withheld: Vec<(IdentifyingField, WithheldTreatment, Vec<String>)> = manifest
        .withheld_fields
        .iter()
        .map(|w| (w.field, w.treatment, w.manifests.clone()))
        .collect();
    assert_eq!(
        withheld,
        vec![
            (
                IdentifyingField::EnvironmentCliArgs,
                WithheldTreatment::PathsRelativeOrWithheld,
                vec!["fit-20261018-130000-0003".to_string()]
            ),
            (
                IdentifyingField::EnvironmentFrontendCall,
                WithheldTreatment::PathsRelativeOrWithheld,
                vec!["fit-20261018-130000-0003".to_string()]
            ),
            (
                IdentifyingField::AgentUser,
                WithheldTreatment::Dropped,
                vec!["archive".to_string()]
            ),
        ]
    );
    assert_eq!(read_archive(&archive).unwrap(), manifest);
    // The copy keeps relative paths and flags; the store keeps what it recorded.
    let copy: Attempt =
        serde_json::from_str(&files["manifests/attempts/fit-20261018-130000-0003.json"]).unwrap();
    assert_eq!(
        copy.environment.cli_args,
        vec![
            "<withheld>",
            "fit",
            "inputs/events.csv",
            "<withheld>",
            "--output=out.json",
            "--bundle=<withheld>",
            "--max-iterations",
            "2"
        ]
    );
    assert_eq!(
        copy.environment.frontend.as_ref().unwrap().call,
        "mantra_fit(model = \"<withheld>\", events = 'e.json')"
    );
    assert_eq!(
        store
            .attempt("fit-20261018-130000-0003")
            .unwrap()
            .environment,
        attempt.environment
    );

    // It imports into a new root, and merges back into the store it came from, which keeps its
    // own records.
    let into = scratch("identifying-into");
    let (imported, verification) = import_archive(&archive, &into.join("project")).unwrap();
    assert!(verification.valid, "{verification:?}");
    assert_eq!(
        imported
            .attempt("fit-20261018-130000-0003")
            .unwrap()
            .environment,
        copy.environment
    );
    let (merged, verification) = import_archive(&archive, &dir).unwrap();
    assert!(verification.valid, "{verification:?}");
    assert_eq!(
        merged
            .attempt("fit-20261018-130000-0003")
            .unwrap()
            .environment,
        attempt.environment
    );
    // Without the marker, an attempt that differs is still a conflict.
    let unmarked = into.join("unmarked");
    copy_dir(&archive, &unmarked);
    let mut bare = manifest.clone();
    bare.withheld_fields.clear();
    let path = unmarked.join("archive.json");
    writable(&path);
    fs::write(&path, serde_json::to_vec_pretty(&bare).unwrap()).unwrap();
    let error = import_archive(&unmarked, &dir).unwrap_err().to_string();
    assert!(error.contains("exists with different content"), "{error}");
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&into);
}

// ---- an archive's manifest directories, and the dispositions' words -----------------------

#[test]
fn every_disposition_has_its_word() {
    let words: Vec<&str> = [
        PayloadDisposition::Included,
        PayloadDisposition::Withheld { reason: "r".into() },
        PayloadDisposition::External {
            locator: "l".into(),
            reason: "r".into(),
        },
        PayloadDisposition::Derivable { view: "v".into() },
        PayloadDisposition::Collected {
            recorded_at: "t".into(),
            runs: Vec::new(),
        },
    ]
    .iter()
    .map(PayloadDisposition::word)
    .collect();
    assert_eq!(
        words,
        ["included", "withheld", "external", "derivable", "collected"]
    );
}

#[test]
fn an_archive_without_runs_imports_and_a_manifest_directory_that_is_a_file_or_a_stray_file_is_handled(
) {
    let dir = scratch("manifest-dirs");
    let store = init(&dir.join("project"), "proj-20261018-130000-0002");
    let revision = register_model(
        &store,
        &fs::read(root().join(MODEL_INPUT)).unwrap(),
        Derivation::Created,
        Capture::Recorded,
        None,
        &recorder(),
    )
    .unwrap();
    let archive = dir.join("archive");
    let manifest =
        export_archive(&store, &archive, &ExportOptions::default(), &recorder()).unwrap();
    assert_eq!(manifest.manifests["runs"], Vec::<String>::new());
    // No run was exported, so the archive holds no runs directory to check.
    assert!(!archive.join(layout::RUNS_DIR).exists());
    let (imported, verification) = import_archive(&archive, &dir.join("imported")).unwrap();
    assert!(verification.valid, "{verification:#?}");
    assert_eq!(
        imported.list_ids(layout::REVISIONS_DIR).unwrap(),
        vec![revision.revision_id.clone()]
    );

    // A file beside the manifests that is not one: not a manifest of any id.
    fs::write(archive.join(layout::REVISIONS_DIR).join("README"), b"notes").unwrap();
    let (imported, verification) = import_archive(&archive, &dir.join("imported-2")).unwrap();
    assert!(verification.valid, "{verification:#?}");
    assert_eq!(
        imported.list_ids(layout::REVISIONS_DIR).unwrap(),
        vec![revision.revision_id.clone()]
    );
    assert!(!imported
        .root()
        .join(layout::REVISIONS_DIR)
        .join("README")
        .exists());
    assert!(!imported
        .root()
        .join(layout::REVISIONS_DIR)
        .join("README.json")
        .exists());

    // A manifest directory that is a file: an error naming it, never an empty listing.
    let decisions = archive.join(layout::DECISIONS_DIR);
    assert!(!decisions.exists());
    fs::write(&decisions, b"not a directory").unwrap();
    let error = import_archive(&archive, &dir.join("imported-3")).unwrap_err();
    assert!(
        matches!(&error, StoreError::Io { path, .. } if *path == decisions),
        "{error}"
    );
    let _ = fs::remove_dir_all(&dir);
}
