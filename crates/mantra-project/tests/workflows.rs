//! The worked example's refusals and the branches its happy path never takes (issue #274):
//! what a transfer refuses by name, a block declared by its factor on either side, a correction
//! record's own validation, the staleness report's `recomputed` and `not_reproducible`
//! standings, the lineage of a composition and of a decided attempt, and what the run table says
//! of a fit whose result it cannot read. Each test names the plausible wrong implementation it
//! fails under.

use mantra_interop::bundle::RunBundleStatus;
use mantra_jobs::{JobId, JobState};
use mantra_project::correction::{fingerprint_on_view, latest_view, Recomputation};
use mantra_project::decision::Outcome;
use mantra_project::fixtures::{
    rewrite_bundle, GOLDEN_BUNDLE, MODEL_INPUT, STORE_FIXTURE, STORE_IMPORT_ATTEMPT,
    STORE_IMPORT_ATTEMPT_B, STORE_IMPORT_ATTEMPT_EXPLORE,
};
use mantra_project::layout::*;
use mantra_project::provenance::{Capture, Derivation};
use mantra_project::transfer::{TransferRequest, Unmatched};
use mantra_project::*;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

const RECORDED_AT: &str = "2026-10-19T13:00:00Z";
/// The golden fit's run record in the committed store.
/// The surface exploration's run record in the committed store: no `fit_estimates`.
const EXPLORE_RUN: &str = "run-run-20261001035609";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The golden bundle's own id, read from its manifest: `just validation` rewrites the bundle, and its
/// id with it, whenever its study moves.
fn golden_bundle_id() -> String {
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root().join("validation/run-bundle/golden_bundle/manifest.json")).unwrap(),
    )
    .unwrap();
    manifest["bundle_id"].as_str().unwrap().to_string()
}

/// The project run the golden bundle becomes.
fn golden_run_id() -> String {
    format!("run-{}", golden_bundle_id())
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-workflows-{label}-{}", std::process::id()));
    if dir.exists() {
        make_writable(&dir);
        fs::remove_dir_all(&dir).unwrap();
    }
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn make_writable(dir: &Path) {
    for entry in fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            make_writable(&path);
        } else {
            let mut permissions = fs::metadata(&path).unwrap().permissions();
            #[allow(clippy::permissions_set_readonly_false)]
            permissions.set_readonly(false);
            fs::set_permissions(&path, permissions).unwrap();
        }
    }
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap().flatten() {
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::write(&target, fs::read(entry.path()).unwrap()).unwrap();
        }
    }
}

fn cleanup(dir: &Path) {
    make_writable(dir);
    let _ = fs::remove_dir_all(dir);
}

/// A copy of the committed store, opened.
fn committed_copy(label: &str) -> (PathBuf, Store) {
    let dir = scratch(label);
    let store_dir = dir.join("store");
    copy_dir(&root().join(STORE_FIXTURE), &store_dir);
    let store = Store::open(&store_dir).unwrap();
    (dir, store)
}

fn recorder() -> Recorder {
    Recorder {
        agent: Agent {
            frontend: "test".into(),
            user: None,
        },
        recorded_at: RECORDED_AT.into(),
    }
}

fn init(dir: &Path) -> Store {
    Store::init(
        dir,
        Project {
            schema_version: PROJECT_SCHEMA.into(),
            project_id: "proj-20261019-130000-0001".into(),
            name: "workflows-test".into(),
            created_at: RECORDED_AT.into(),
            layout_version: layout::LAYOUT_VERSION,
            store: StoreDeclaration::Local,
        },
    )
    .unwrap()
}

fn register(store: &Store, bytes: &[u8]) -> ModelRevision {
    register_model(
        store,
        bytes,
        Derivation::Created,
        Capture::Recorded,
        None,
        &recorder(),
    )
    .unwrap()
}

/// The golden bundle with `edit` applied to its estimates, ingested as `attempt`.
fn ingest_edited_golden(
    store: &Store,
    dir: &Path,
    attempt: &str,
    edit: &dyn Fn(&mut Value),
) -> Ingested {
    let bundle = dir.join(attempt);
    rewrite_bundle(
        &root().join(GOLDEN_BUNDLE),
        &bundle,
        &format!("run-{}", &attempt[7..22]),
        &[("estimates.json", edit)],
    )
    .unwrap();
    ingest_bundle(store, &bundle, &JobId::parse(attempt).unwrap(), &recorder()).unwrap()
}

fn request(unmatched: Unmatched) -> TransferRequest {
    TransferRequest {
        mappings: BTreeMap::new(),
        only: None,
        unmatched,
        allow_unconverged: false,
    }
}

/// An attempt of the golden fit's analysis in `state`, with `status` and `run_id` as given.
fn attempt_like(
    store: &Store,
    id: &str,
    state: JobState,
    status: Option<RunBundleStatus>,
    run_id: Option<&str>,
) -> Attempt {
    let golden = store.attempt(STORE_IMPORT_ATTEMPT).unwrap();
    Attempt {
        schema_version: ATTEMPT_SCHEMA.into(),
        attempt_id: id.into(),
        analysis_id: golden.analysis_id.clone(),
        fingerprint: golden.fingerprint.clone(),
        job: None,
        execution: ExecutionRecord {
            state,
            started_at: Some(RECORDED_AT.into()),
            ended_at: Some(RECORDED_AT.into()),
            exit: None,
        },
        environment: golden.environment.clone(),
        runtime: RuntimeRecord::default(),
        scientific_status: status,
        warnings_count: 0,
        failures_count: 0,
        run_id: run_id.map(String::from),
        reused_from: None,
        failure: None,
        external: None,
        activity: None,
    }
}

fn transfer_error(store: &Store, attempt: &str, target: &str) -> String {
    transfer_parameters(
        store,
        attempt,
        target,
        &request(Unmatched::KeepDeclared),
        None,
        &recorder(),
    )
    .map(|r| r.revision_id)
    .unwrap_err()
    .to_string()
}

/// Wrong implementation: a policy word that round-trips to the other policy, or an unknown
/// word that falls back to one of them.
#[test]
fn an_unmatched_policy_is_named_and_an_unknown_word_is_refused() {
    for policy in [Unmatched::KeepDeclared, Unmatched::Refuse] {
        assert_eq!(Unmatched::parse(policy.word()), Ok(policy));
    }
    assert_eq!(Unmatched::KeepDeclared.word(), "keep_declared");
    assert_eq!(Unmatched::Refuse.word(), "refuse");
    assert_eq!(
        Unmatched::parse("keep-declared"),
        Ok(Unmatched::KeepDeclared)
    );
    let error = Unmatched::parse("drop").unwrap_err();
    assert_eq!(
        error,
        "unmatched policy `drop` is not keep_declared or refuse"
    );
}

/// Wrong implementation: a transfer that starts from whatever an attempt recorded (an
/// exploration, a failed or unfinished fit, a result that is not here or is not a fit result)
/// instead of refusing each by name.
#[test]
fn a_transfer_refuses_a_source_that_is_not_a_fits_readable_result() {
    let (dir, store) = committed_copy("transfer-refusals");
    let golden_run = golden_run_id();
    let base = store.resolve("base").unwrap();
    // A surface exploration is not a fit.
    let error = transfer_error(&store, STORE_IMPORT_ATTEMPT_EXPLORE, &base);
    assert!(
        error.contains("is a `surface-exploration`, not a fit"),
        "{error}"
    );
    // A fit that did not write its result: a failed execution.
    let failed = "import-20261019-130000-0001";
    store
        .record_attempt(&attempt_like(&store, failed, JobState::Failed, None, None))
        .unwrap();
    let error = transfer_error(&store, failed, &base);
    assert!(
        error.contains("is failed; a transfer takes a fit that wrote its result"),
        "{error}"
    );
    // A result whose own status is failed.
    let failed_result = "import-20261019-130000-0002";
    store
        .record_attempt(&attempt_like(
            &store,
            failed_result,
            JobState::Completed,
            Some(RunBundleStatus::Failed),
            Some(golden_run.as_str()),
        ))
        .unwrap();
    let error = transfer_error(&store, failed_result, &base);
    assert!(
        error.contains("result is failed; a failed fit is not a start"),
        "{error}"
    );
    // A completed attempt that recorded no run.
    let no_run = "import-20261019-130000-0003";
    store
        .record_attempt(&attempt_like(
            &store,
            no_run,
            JobState::Completed,
            Some(RunBundleStatus::Success),
            None,
        ))
        .unwrap();
    let error = transfer_error(&store, no_run, &base);
    assert!(error.contains("recorded no result"), "{error}");
    // A run with no fit_estimates artifact.
    let no_estimates = "import-20261019-130000-0004";
    store
        .record_attempt(&attempt_like(
            &store,
            no_estimates,
            JobState::Completed,
            Some(RunBundleStatus::Success),
            Some(EXPLORE_RUN),
        ))
        .unwrap();
    let error = transfer_error(&store, no_estimates, &base);
    assert!(
        error.contains(&format!(
            "run {EXPLORE_RUN} holds no fit result (an artifact of kind `fit_estimates`, \
             `fit_stage_result` or `qsp_fit_result`)"
        )),
        "{error}"
    );
    // Estimates that do not parse as a fit result.
    let garbage = "import-20261019-130000-0005";
    ingest_edited_golden(&store, &dir, garbage, &|estimates| {
        *estimates = json!({"not": "a fit result"});
    });
    let error = transfer_error(&store, garbage, &base);
    assert!(
        error.contains("estimates.json does not parse as a fit result"),
        "{error}"
    );
    // The golden fit's estimates withheld: the payload is named by its state.
    let run = store.run(&golden_run).unwrap();
    let estimates = run
        .artifacts
        .iter()
        .find(|a| a.kind == "fit_estimates")
        .unwrap();
    store
        .withhold(&estimates.digest, "restricted", RECORDED_AT)
        .unwrap();
    let error = transfer_error(&store, STORE_IMPORT_ATTEMPT, &base);
    assert!(
        error.contains(&format!("estimates.json of run {golden_run} is withheld")),
        "{error}"
    );
    cleanup(&dir);
}

/// Wrong implementations: a transfer that reads a source block's factor as its covariance, or
/// that writes cells into a target block declared by its factor (which it does not refactor).
#[test]
fn a_block_declared_by_its_factor_is_read_as_its_product_and_never_written() {
    let dir = scratch("transfer-factor");
    let store = init(&dir);
    let base = register(&store, &fs::read(root().join(MODEL_INPUT)).unwrap());
    let golden: Value = serde_json::from_slice(
        &fs::read(root().join(GOLDEN_BUNDLE).join("estimates.json")).unwrap(),
    )
    .unwrap();
    let factor: Vec<Vec<f64>> =
        serde_json::from_value(golden["model"]["random_effects"][0]["covariance_cholesky"].clone())
            .unwrap();
    let effects: Vec<String> =
        serde_json::from_value(golden["model"]["random_effects"][0]["effects"].clone()).unwrap();
    // The source: the golden fit with its block declared by the factor alone.
    let factor_only = "import-20261019-130000-0001";
    ingest_edited_golden(&store, &dir, factor_only, &|estimates| {
        let block = estimates["model"]["random_effects"][0]
            .as_object_mut()
            .unwrap();
        block.remove("covariance");
    });
    let warm = transfer_parameters(
        &store,
        factor_only,
        &base.revision_id,
        &request(Unmatched::KeepDeclared),
        None,
        &recorder(),
    )
    .unwrap();
    let Derivation::InitializedFrom { transfer, .. } = &warm.derivation else {
        panic!("{}", warm.derivation.kind());
    };
    let n = factor.len();
    for i in 0..n {
        for j in i..n {
            let product: f64 = (0..n).map(|k| factor[i][k] * factor[j][k]).sum();
            let taken = transfer.parameters[&format!("omega({},{})", effects[i], effects[j])];
            assert!(
                (taken - product).abs() <= 1e-15,
                "omega({},{}) {taken} is not the factor's product {product}",
                effects[i],
                effects[j]
            );
        }
    }
    assert_ne!(
        transfer.parameters["omega(ETA_CL,ETA_CL)"], factor[0][0],
        "the factor's own entry is not a covariance"
    );
    // The target: the same structure declared by its factor. A source cell for one of its
    // effects is refused; a block whose effects have no source cell is left as declared.
    let mut package: Value =
        serde_json::from_slice(&fs::read(root().join(MODEL_INPUT)).unwrap()).unwrap();
    let block = package["scientific_model"]["random_effects"][0]
        .as_object_mut()
        .unwrap();
    let covariance: Vec<Vec<f64>> =
        serde_json::from_value(block.remove("covariance").unwrap()).unwrap();
    let lower: Vec<Vec<f64>> = (0..covariance.len())
        .map(|i| {
            (0..covariance.len())
                .map(|j| if i == j { covariance[i][i].sqrt() } else { 0.0 })
                .collect()
        })
        .collect();
    block.insert("covariance_cholesky".into(), json!(lower));
    block.insert("id".into(), json!("IIV_FACTORED"));
    let target = register(&store, &serde_json::to_vec_pretty(&package).unwrap());
    let error = transfer_error(&store, factor_only, &target.revision_id);
    assert!(
        error.contains(
            "target block IIV_FACTORED is declared by its factor; a transfer writes covariance \
             cells and does not refactor a declared factor"
        ),
        "{error}"
    );
    let renamed = transfer_parameters(
        &store,
        factor_only,
        &target.revision_id,
        &TransferRequest {
            mappings: effects
                .iter()
                .map(|e| (e.clone(), format!("{e}_SOURCE")))
                .collect(),
            ..request(Unmatched::KeepDeclared)
        },
        None,
        &recorder(),
    )
    .unwrap();
    let Derivation::InitializedFrom { transfer, .. } = &renamed.derivation else {
        panic!("{}", renamed.derivation.kind());
    };
    assert!(
        transfer.parameters.keys().all(|k| !k.starts_with("omega(")),
        "no cell is written into a factor-declared block: {:?}",
        transfer.parameters
    );
    assert!(
        transfer
            .not_transferred
            .contains(&"omega(ETA_CL_SOURCE,ETA_V_SOURCE)".to_string()),
        "{:?}",
        transfer.not_transferred
    );
    let written: Value =
        serde_json::from_slice(&revision_bytes(&store, &renamed).unwrap()).unwrap();
    assert_eq!(
        written["scientific_model"]["random_effects"][0]["covariance_cholesky"],
        json!(lower),
        "the target's factor is kept as declared"
    );
    cleanup(&dir);
}

/// Wrong implementations: a rename to itself accepted as a no-op, a covariance cell the source
/// lacks filled with something under `refuse`, or an empty transfer recorded as a revision.
#[test]
fn a_transfer_refuses_an_idle_rename_an_unmatched_cell_and_nothing_to_transfer() {
    let dir = scratch("transfer-requests");
    let store = init(&dir);
    let base = register(&store, &fs::read(root().join(MODEL_INPUT)).unwrap());
    let golden = "import-20261019-130000-0001";
    ingest_bundle(
        &store,
        &root().join(GOLDEN_BUNDLE),
        &JobId::parse(golden).unwrap(),
        &recorder(),
    )
    .unwrap();
    let revisions_before = store.list_ids(REVISIONS_DIR).unwrap().len();
    let error = transfer_parameters(
        &store,
        golden,
        &base.revision_id,
        &TransferRequest {
            mappings: BTreeMap::from([("CL".to_string(), "CL".to_string())]),
            ..request(Unmatched::KeepDeclared)
        },
        None,
        &recorder(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("mapping CL=CL renames nothing"), "{error}");
    // A renamed effect leaves the target's cells for the old name without a source value.
    let renamed_effect = TransferRequest {
        mappings: BTreeMap::from([("ETA_V".to_string(), "ETA_W".to_string())]),
        ..request(Unmatched::Refuse)
    };
    let error = transfer_parameters(
        &store,
        golden,
        &base.revision_id,
        &renamed_effect,
        None,
        &recorder(),
    )
    .unwrap_err()
    .to_string();
    for cell in [
        "omega(ETA_CL,ETA_V)",
        "omega(ETA_V,ETA_V)",
        "omega(ETA_V,ETA_KA)",
    ] {
        assert!(error.contains(cell), "{error} does not name {cell}");
    }
    assert!(
        error.contains("the request refuses an unmatched parameter"),
        "{error}"
    );
    let kept = transfer_parameters(
        &store,
        golden,
        &base.revision_id,
        &TransferRequest {
            unmatched: Unmatched::KeepDeclared,
            ..renamed_effect
        },
        None,
        &recorder(),
    )
    .unwrap();
    let Derivation::InitializedFrom { transfer, .. } = &kept.derivation else {
        panic!("{}", kept.derivation.kind());
    };
    assert!(transfer
        .kept_declared
        .contains(&"omega(ETA_V,ETA_V)".to_string()));
    assert!(transfer
        .not_transferred
        .contains(&"omega(ETA_W,ETA_W)".to_string()));
    assert!(!transfer.parameters.contains_key("omega(ETA_V,ETA_V)"));
    // A scope that names nothing of the target transfers nothing, and records nothing.
    let error = transfer_parameters(
        &store,
        golden,
        &base.revision_id,
        &TransferRequest {
            only: Some(BTreeSet::from(["TVCL".to_string()])),
            ..request(Unmatched::KeepDeclared)
        },
        None,
        &recorder(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains(&format!(
            "attempt {golden} has no value for any parameter of {}; nothing to transfer",
            base.revision_id
        )),
        "{error}"
    );
    assert_eq!(
        store.list_ids(REVISIONS_DIR).unwrap().len(),
        revisions_before + 1,
        "the refusals wrote no revision; the kept transfer wrote one"
    );
    cleanup(&dir);
}

fn view_id(fill: char) -> String {
    format!("view:{}", std::iter::repeat_n(fill, 64).collect::<String>())
}

fn correction(supersedes: &str, by: &str, reason: &str) -> DataCorrection {
    DataCorrection {
        schema_version: DATA_CORRECTION_SCHEMA.into(),
        correction_id: String::new(),
        supersedes: supersedes.into(),
        by: by.into(),
        reason: reason.into(),
        recorded_at: RECORDED_AT.into(),
        agent: recorder().agent,
    }
    .with_id()
    .unwrap()
}

/// Wrong implementation: a correction record accepted on its id's form alone, with another
/// schema, a stale id, a view correcting itself or no reason.
#[test]
fn a_correction_record_validates_its_schema_id_views_and_reason() {
    let valid = correction(&view_id('a'), &view_id('b'), "a decimal point");
    valid.validate().unwrap();
    let mut other_schema = valid.clone();
    other_schema.schema_version = "mantra.data-correction/v0".into();
    assert_eq!(
        other_schema.validate().unwrap_err(),
        "correction schema `mantra.data-correction/v0`"
    );
    let mut edited = valid.clone();
    edited.reason = "a decimal point, and a unit".into();
    assert_eq!(
        edited.validate().unwrap_err(),
        format!(
            "correction id {} is not its content's id",
            valid.correction_id
        )
    );
    let itself = correction(&view_id('a'), &view_id('a'), "x");
    assert_eq!(
        itself.validate().unwrap_err(),
        format!("view {} cannot correct itself", view_id('a'))
    );
    let unexplained = correction(&view_id('a'), &view_id('b'), "  ");
    assert_eq!(
        unexplained.validate().unwrap_err(),
        "a correction states its reason"
    );
    let ill_formed = DataCorrection {
        supersedes: "view:short".into(),
        ..valid.clone()
    }
    .with_id()
    .unwrap();
    assert!(ill_formed.validate().unwrap_err().contains("view:short"));
}

/// Wrong implementation: a walk over corrections that loops forever where two records
/// correct each other.
#[test]
fn following_corrections_stops_where_they_close_a_loop() {
    let a_by_b = correction(&view_id('a'), &view_id('b'), "first");
    let b_by_a = correction(&view_id('b'), &view_id('a'), "second");
    let corrections = BTreeMap::from([
        (view_id('a'), a_by_b.clone()),
        (view_id('b'), b_by_a.clone()),
    ]);
    let (chain, head) = latest_view(&corrections, &view_id('a'));
    assert_eq!(chain, vec![a_by_b.correction_id, b_by_a.correction_id]);
    assert_eq!(
        head,
        view_id('a'),
        "the walk stops at the view it saw first"
    );
    let (chain, head) = latest_view(&corrections, &view_id('c'));
    assert!(chain.is_empty());
    assert_eq!(head, view_id('c'));
}

/// Wrong implementations: a report that calls an analysis recomputed from a recorded analysis
/// alone (no completed attempt), or that claims a standing on the latest view for an analysis
/// whose own fingerprint it cannot reproduce.
#[test]
fn the_staleness_report_finds_a_completed_recomputation_and_names_what_it_cannot_reproduce() {
    let (dir, store) = committed_copy("staleness");
    let stale_id = store.resolve("base-fit").unwrap();
    let stale = store.analysis(&stale_id).unwrap();
    let latest = store.resolve("trial-corrected").unwrap();
    let standing = |report: &StalenessReport, id: &str| -> Recomputation {
        report
            .analyses
            .iter()
            .find(|a| a.analysis_id == id)
            .unwrap_or_else(|| panic!("{id} is listed"))
            .recomputation
            .clone()
    };
    let report = staleness_report(&store).unwrap();
    assert_eq!(report.counts["analyses"], 1);
    assert!(matches!(
        standing(&report, &stale_id),
        Recomputation::RequiresRecomputation
    ));
    // The same analysis on the latest view, with the fingerprint the report predicted.
    let on_latest = Analysis {
        analysis_id: String::new(),
        data: latest.clone(),
        fingerprint: fingerprint_on_view(&store, &stale, &latest).unwrap(),
        ..stale.clone()
    }
    .with_id()
    .unwrap();
    assert_ne!(on_latest.fingerprint, stale.fingerprint);
    store.record_analysis(&on_latest).unwrap();
    let report = staleness_report(&store).unwrap();
    assert!(matches!(
        standing(&report, &stale_id),
        Recomputation::Pending { ref analysis_id, ref attempts }
            if analysis_id == &on_latest.analysis_id && attempts.is_empty()
    ));
    // A failed attempt of it is listed and is not a recomputation; a completed one is.
    let failed = "import-20261019-130000-0001";
    let completed = "import-20261019-130000-0002";
    let attempt_of = |id: &str, state: JobState| Attempt {
        analysis_id: on_latest.analysis_id.clone(),
        fingerprint: on_latest.fingerprint.clone(),
        ..attempt_like(&store, id, state, None, None)
    };
    store
        .record_attempt(&attempt_of(failed, JobState::Failed))
        .unwrap();
    let report = staleness_report(&store).unwrap();
    assert!(matches!(
        standing(&report, &stale_id),
        Recomputation::Pending { ref attempts, .. } if attempts.len() == 1
    ));
    assert_eq!(report.counts["pending"], 1);
    store
        .record_attempt(&attempt_of(completed, JobState::Completed))
        .unwrap();
    let report = staleness_report(&store).unwrap();
    let Recomputation::Recomputed {
        analysis_id,
        attempts,
    } = standing(&report, &stale_id)
    else {
        panic!("{:?}", standing(&report, &stale_id));
    };
    assert_eq!(analysis_id, on_latest.analysis_id);
    assert_eq!(
        attempts
            .iter()
            .map(|a| (a.attempt_id.as_str(), a.execution_state))
            .collect::<Vec<_>>(),
        vec![(failed, JobState::Failed), (completed, JobState::Completed)]
    );
    assert_eq!(report.counts["recomputed"], 1);
    assert_eq!(report.counts.get("pending"), None);
    // An analysis on the superseded view whose recorded fingerprint is not what its inputs
    // give: no claim about the latest view.
    let misrecorded = Analysis {
        analysis_id: String::new(),
        fingerprint: store.attempt(STORE_IMPORT_ATTEMPT).unwrap().fingerprint,
        ..stale.clone()
    }
    .with_id()
    .unwrap();
    store.record_analysis(&misrecorded).unwrap();
    // One whose runtime policy cannot be read.
    let policy = store
        .publish_object(br#"{"eta_max_iterations": 7, "note": "unreadable later"}"#)
        .unwrap();
    let unreadable = Analysis {
        analysis_id: String::new(),
        runtime_policy: policy.clone(),
        ..stale.clone()
    }
    .with_id()
    .unwrap();
    store.record_analysis(&unreadable).unwrap();
    store.withhold(&policy, "restricted", RECORDED_AT).unwrap();
    let report = staleness_report(&store).unwrap();
    let listed = |id: &str| {
        report
            .analyses
            .iter()
            .find(|a| a.analysis_id == id)
            .unwrap()
            .clone()
    };
    let Recomputation::NotReproducible { reason } = standing(&report, &misrecorded.analysis_id)
    else {
        panic!("{:?}", standing(&report, &misrecorded.analysis_id));
    };
    assert!(
        reason.contains(&format!(
            "the recorded fingerprint {} is not the {} its inputs give",
            misrecorded.fingerprint, stale.fingerprint
        )),
        "{reason}"
    );
    assert_eq!(listed(&misrecorded.analysis_id).fingerprint_on_latest, "");
    let Recomputation::NotReproducible { reason } = standing(&report, &unreadable.analysis_id)
    else {
        panic!("{:?}", standing(&report, &unreadable.analysis_id));
    };
    assert!(reason.contains(&policy.hex), "{reason}");
    assert_eq!(listed(&unreadable.analysis_id).fingerprint_on_latest, "");
    assert_eq!(report.counts["not_reproducible"], 2);
    assert_eq!(report.counts["recomputed"], 1);
    assert_eq!(report.counts["analyses"], 3);
    // The report says the same of the earlier cut: nothing it recorded there changed.
    assert_eq!(listed(&stale_id).latest_view, latest);
    assert!(matches!(
        standing(&report, &stale_id),
        Recomputation::Recomputed { .. }
    ));
    cleanup(&dir);
}

fn composition_fixture(name: &str) -> Vec<u8> {
    fs::read(
        root()
            .join("validation/model_composition/fixtures")
            .join(name),
    )
    .unwrap()
}

/// Wrong implementation: a lineage that lists one of a composition's children, or none.
#[test]
fn the_lineage_of_a_composition_names_every_child_both_ways() {
    let dir = scratch("lineage-composition");
    let store = init(&dir);
    let pk = register(
        &store,
        &composition_fixture("pk_oral_concentration.model.json"),
    );
    let pd = register(&store, &composition_fixture("pd_effect_emax.model.json"));
    let composed = compose_models(
        &store,
        &composition_fixture("pkpd_effect_emax.composition.json"),
        &BTreeMap::from([
            ("pk".to_string(), pk.revision_id.clone()),
            ("pd".to_string(), pd.revision_id.clone()),
        ]),
        None,
        &recorder(),
    )
    .unwrap();
    let up = lineage(&store, &composed.revision_id).unwrap();
    assert_eq!(
        up.ancestors
            .iter()
            .map(|e| (e.relation.as_str(), e.source.as_str(), e.depth))
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([
            ("composed_from", pk.revision_id.as_str(), 1),
            ("composed_from", pd.revision_id.as_str(), 1),
        ])
    );
    assert!(up.revisions.contains_key(&pk.revision_id));
    assert!(up.revisions.contains_key(&pd.revision_id));
    for child in [&pk, &pd] {
        let down = lineage(&store, &child.revision_id).unwrap();
        assert_eq!(
            down.descendants
                .iter()
                .map(|e| (e.relation.as_str(), e.revision.as_str()))
                .collect::<Vec<_>>(),
            vec![("composed_from", composed.revision_id.as_str())]
        );
        assert!(down.ancestors.is_empty());
    }
    cleanup(&dir);
}

/// Wrong implementations: a lineage that gives every decided attempt one standing, or that
/// fails on an attempt whose analysis names a revision the store no longer holds.
#[test]
fn the_lineage_gives_each_attempt_its_standing_in_every_decision() {
    let (dir, store) = committed_copy("lineage-decisions");
    let revision_of = |attempt: &str| {
        store
            .analysis(&store.attempt(attempt).unwrap().analysis_id)
            .unwrap()
            .model
    };
    let comparison = store.resolve("compared").unwrap();
    let decision = store.resolve("selected-for-report").unwrap();
    let standings = |attempt: &str| -> Vec<(String, String)> {
        let listing = lineage(&store, &revision_of(attempt)).unwrap();
        let node = listing
            .analyses
            .iter()
            .flat_map(|a| a.attempts.iter())
            .find(|a| a.attempt_id == attempt)
            .unwrap_or_else(|| panic!("{attempt} is listed"));
        assert_eq!(node.comparisons, vec![comparison.clone()]);
        node.decisions
            .iter()
            .map(|d| {
                assert_eq!(d.comparison_id, comparison);
                (d.decision_id.clone(), d.standing.clone())
            })
            .collect()
    };
    assert_eq!(
        standings(STORE_IMPORT_ATTEMPT),
        vec![(decision.clone(), "selected".to_string())]
    );
    assert_eq!(
        standings(STORE_IMPORT_ATTEMPT_B),
        vec![(decision.clone(), "not_selected".to_string())]
    );
    assert_eq!(
        standings(STORE_IMPORT_ATTEMPT_EXPLORE),
        vec![(decision.clone(), "excluded".to_string())]
    );
    let indeterminate = decide(
        &store,
        DecisionInput {
            comparison: comparison.clone(),
            exclusions: Vec::new(),
            criteria: Vec::new(),
            outcome: Outcome::Indeterminate,
            rationale: "the criteria were not yet agreed".into(),
            supersedes: None,
        },
        &recorder(),
    )
    .unwrap();
    store.record_decision(&indeterminate).unwrap();
    // Listed in the store's order, by decision id.
    let mut expected = vec![
        (decision.clone(), "selected".to_string()),
        (
            indeterminate.decision_id.clone(),
            "indeterminate".to_string(),
        ),
    ];
    expected.sort();
    assert_eq!(standings(STORE_IMPORT_ATTEMPT), expected);
    // The warm start was initialized from the golden attempt; with that attempt's revision
    // gone from the store, the edge is still listed and the walk goes on without the node.
    let warm = store.resolve("two-compartment-warm").unwrap();
    let golden_revision = revision_of(STORE_IMPORT_ATTEMPT);
    assert!(lineage(&store, &warm)
        .unwrap()
        .revisions
        .contains_key(&golden_revision));
    let file = dir
        .join("store")
        .join(REVISIONS_DIR)
        .join(format!("{}.json", golden_revision.replace(':', "-")));
    assert!(file.is_file(), "{}", file.display());
    fs::remove_file(&file).unwrap();
    let listing = lineage(&store, &warm).unwrap();
    assert!(listing
        .ancestors
        .iter()
        .any(|e| e.relation == "initialized_from_attempt" && e.source == STORE_IMPORT_ATTEMPT));
    assert!(!listing.revisions.contains_key(&golden_revision));
    cleanup(&dir);
}

/// Wrong implementation: a run table that drops a fit whose result it cannot read, or gives
/// it a result, instead of a row with the reason.
#[test]
fn the_run_table_says_why_a_fits_result_is_absent() {
    let (dir, store) = committed_copy("run-table");
    let garbage = "import-20261019-130000-0001";
    ingest_edited_golden(&store, &dir, garbage, &|estimates| {
        *estimates = json!({"not": "a fit result"});
    });
    let no_estimates = "import-20261019-130000-0002";
    store
        .record_attempt(&attempt_like(
            &store,
            no_estimates,
            JobState::Completed,
            Some(RunBundleStatus::Success),
            Some(EXPLORE_RUN),
        ))
        .unwrap();
    // A run record the store does not hold: written past the registration rule, as a damaged
    // store would present it.
    let missing_run = "import-20261019-130000-0003";
    store
        .write_manifest(
            ATTEMPTS_DIR,
            missing_run,
            &attempt_like(
                &store,
                missing_run,
                JobState::Completed,
                Some(RunBundleStatus::Success),
                Some("run-run-20261019130000"),
            ),
        )
        .unwrap();
    let table = run_table(&store).unwrap();
    let row = |id: &str| {
        table
            .rows
            .iter()
            .find(|r| r.attempt_id == id)
            .unwrap_or_else(|| panic!("{id} has a row"))
            .clone()
    };
    assert!(row(STORE_IMPORT_ATTEMPT).result.is_some());
    for (id, note) in [
        (garbage, "estimates.json does not parse"),
        (no_estimates, "the run holds no fit result"),
        (missing_run, "run-run-20261019130000"),
    ] {
        let row = row(id);
        assert!(row.result.is_none(), "{id}: {:?}", row.result);
        let written = row.result_note.clone().unwrap_or_default();
        assert!(written.contains(note), "{id}: {written}");
    }
    assert_eq!(table.rows.len(), 4 + 3);
    cleanup(&dir);
}
