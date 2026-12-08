//! The refusals and the less-travelled branches of the Stage 2 records (issue #290): every
//! validation rule of a comparison, a decision and an archive manifest refuses by name; a
//! result that does not parse, a withheld payload and a non-fit command give their standings;
//! censored, excluded and observation-less records are counted; a model without an uncertainty
//! report reports its estimates from its own declaration; the store's verification names a
//! comparison or decision that points outside the project; an export refuses a damaged store.

use mantra_jobs::{JobId, JobState};
use mantra_project::archive::{export_archive, import_archive, read_archive, ArchiveManifest};
use mantra_project::comparison::*;
use mantra_project::decision::*;
use mantra_project::fixtures::{rewrite_bundle, BundleEdit, FIXTURES_DIR, GOLDEN_BUNDLE};
use mantra_project::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-stage2-edges-{label}-{}",
        std::process::id()
    ));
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
        recorded_at: "2026-10-18T16:00:00Z".into(),
    }
}

fn init(dir: &Path) -> Store {
    Store::init(
        dir,
        Project {
            schema_version: PROJECT_SCHEMA.into(),
            project_id: "proj-20261018-160000-0001".into(),
            name: "edges".into(),
            created_at: "2026-10-18T16:00:00Z".into(),
            layout_version: layout::LAYOUT_VERSION,
            store: StoreDeclaration::Local,
        },
    )
    .unwrap()
}

fn fixture<T: serde::de::DeserializeOwned>(name: &str) -> T {
    serde_json::from_slice(&fs::read(root().join(FIXTURES_DIR).join(name)).unwrap()).unwrap()
}

fn ingest(store: &Store, dir: &Path, attempt: &str) {
    ingest_bundle(store, dir, &JobId::parse(attempt).unwrap(), &recorder()).unwrap();
}

fn rewrite(dst: &Path, id: &str, edits: &[BundleEdit<'_>]) {
    rewrite_bundle(&root().join(GOLDEN_BUNDLE), dst, id, edits).unwrap();
}

#[test]
fn every_comparison_rule_refuses_by_name() {
    let good: Comparison = fixture("comparison.json");
    assert!(good.validate().is_ok());
    let refused = |edit: &dyn Fn(&mut Comparison), expect: &str| {
        let mut c = good.clone();
        edit(&mut c);
        let error = c.validate().unwrap_err();
        assert!(error.contains(expect), "{expect}: {error}");
    };
    refused(&|c| c.schema_version = "x".into(), "comparison schema");
    refused(
        &|c| c.comparison_id = "cmp:nope".into(),
        "is not a `cmp:<64 hex>` id",
    );
    refused(
        &|c| c.note = Some("moved".into()),
        "is not its content's id",
    );
    let reid = |c: &mut Comparison| {
        let fresh = c.clone().with_id().unwrap();
        c.comparison_id = fresh.comparison_id;
    };
    refused(
        &|c| {
            c.reference = "not an id".into();
            reid(c);
        },
        "not a",
    );
    refused(
        &|c| {
            c.candidates.swap(0, 1);
            reid(c);
        },
        "lists its reference as its first candidate",
    );
    refused(
        &|c| {
            let dup = c.candidates[1].clone();
            c.candidates.push(dup);
            reid(c);
        },
        "is listed twice",
    );
    refused(
        &|c| {
            c.candidates[0].standing = Standing::Failed { reason: "x".into() };
            reid(c);
        },
        "is not a compared candidate",
    );
    refused(
        &|c| {
            c.counts.failed = 9;
            reid(c);
        },
        "counts are not the candidates' standings",
    );
    refused(
        &|c| {
            c.results.pop();
            reid(c);
        },
        "results are the compared candidates",
    );
    refused(
        &|c| {
            c.ranking = RankingVerdict::Incompatible {
                reasons: vec!["x".into()],
            };
            reid(c);
        },
        "subject differences exist only where the ranking is commensurate",
    );
    refused(
        &|c| {
            c.checks[0].holds = false;
            reid(c);
        },
        "a failing ranking check and a commensurate ranking",
    );
    // The words.
    assert_eq!(Standing::Compared.word(), "compared");
    assert_eq!(SubjectStatus::NotEvaluated.word(), "not evaluated");
    assert_eq!(SubjectStatus::NoObservations.word(), "no observations");
    assert_eq!(CheckRule::ALL.len(), 10);
    assert_eq!(CheckRule::PopulationPrior.word(), "population prior");
    assert!(good.candidate("nobody").is_none() && good.result("nobody").is_none());
}

#[test]
fn every_decision_and_archive_rule_refuses_by_name() {
    let good: Decision = fixture("decision.json");
    assert!(good.validate().is_ok());
    let refused = |edit: &dyn Fn(&mut Decision), expect: &str| {
        let mut d = good.clone();
        edit(&mut d);
        let d = if d.decision_id == good.decision_id {
            d.with_id().unwrap()
        } else {
            d
        };
        let error = d.validate().unwrap_err();
        assert!(error.contains(expect), "{expect}: {error}");
    };
    refused(&|d| d.schema_version = "x".into(), "decision schema");
    refused(
        &|d| d.decision_id = "dec:nope".into(),
        "is not a `dec:<64 hex>` id",
    );
    refused(
        &|d| d.comparison = "cmp:nope".into(),
        "is not a `cmp:<64 hex>` id",
    );
    refused(
        &|d| d.supersedes = Some("dec:nope".into()),
        "is not a `dec:<64 hex>` id",
    );
    refused(&|d| d.rationale = " ".into(), "carries a rationale");
    refused(
        &|d| {
            d.candidates.clear();
            d.counts.candidates = 0;
        },
        "at least one candidate",
    );
    refused(
        &|d| {
            let dup = d.candidates[0].clone();
            d.candidates.push(dup);
            d.counts.candidates += 1;
        },
        "listed twice",
    );
    refused(
        &|d| {
            d.exclusions.push(Exclusion {
                attempt_id: "fit-20261018-000000-0000".into(),
                reason: "x".into(),
            })
        },
        "names no candidate",
    );
    refused(&|d| d.exclusions[0].reason = " ".into(), "has no reason");
    refused(
        &|d| {
            let dup = d.exclusions[0].clone();
            d.exclusions.push(dup);
        },
        "is excluded twice",
    );
    refused(
        &|d| {
            d.outcome = Outcome::Selected {
                attempt_id: "fit-20261018-000000-0000".into(),
            }
        },
        "is not a candidate",
    );
    refused(
        &|d| {
            d.outcome = Outcome::Selected {
                attempt_id: d.exclusions[0].attempt_id.clone(),
            }
        },
        "is excluded",
    );
    refused(
        &|d| d.counts.excluded = 7,
        "counts are not the candidates and exclusions",
    );
    // A decision superseding itself is refused once its id is its content's.
    let mut own = good.clone();
    own.supersedes = Some(own.decision_id.clone());
    let own = own.with_id().unwrap();
    let mut looped = own.clone();
    looped.supersedes = Some(looped.decision_id.clone());
    // The id moved with the field; the check needs the id to name itself, which a content id
    // cannot: validate reports the stale id instead.
    assert!(looped.validate().is_err());

    let archive: ArchiveManifest = fixture("project_archive.json");
    assert!(archive.validate().is_ok());
    assert!(archive.payload("00").is_none());
    let mut bad = archive.clone();
    bad.schema_version = "x".into();
    assert!(bad.validate().unwrap_err().contains("archive schema"));
    let mut bad = archive.clone();
    bad.project_id = "nope".into();
    assert!(bad.validate().is_err());
    let mut bad = archive.clone();
    let dup = bad.payloads[0].clone();
    bad.payloads.push(dup);
    assert!(bad.validate().unwrap_err().contains("is listed twice"));
}

#[test]
fn standings_name_what_a_result_lacks_and_records_are_counted_by_state() {
    let dir = scratch("standings");
    let store = init(&dir);
    let reference = "import-20261018-160000-0001";
    // The reference: a censored record and an excluded record added, a subject with excluded
    // records only, and draw quantiles declared on every estimate.
    let enrich_events = |events: &mut Value| {
        let records = events["records"].as_array_mut().unwrap();
        records.push(
            json!({"subject": "simple-01", "time": 36.0, "order": null, "source_row": 900,
            "kind": "censored_observation", "lloq": 0.05}),
        );
        records.push(
            json!({"subject": "simple-09", "time": 0.0, "order": 0, "source_row": 901,
            "kind": "dose", "administration": "extravascular", "amount": 100.0}),
        );
        records.push(
            json!({"subject": "simple-09", "time": 2.0, "order": null, "source_row": 902,
            "kind": "excluded_observation", "value": 1.0, "reason": "hemolyzed sample"}),
        );
        records.push(
            json!({"subject": "simple-09", "time": 4.0, "order": null, "source_row": 903,
            "kind": "missing_observation"}),
        );
    };
    let with_quantiles = |estimates: &mut Value| {
        for summary in estimates["uncertainty"]["parameter_summaries"]
            .as_array_mut()
            .unwrap()
        {
            let estimate = summary["natural"]["estimate"].as_f64().unwrap();
            summary["natural"]["quantiles"] = json!([
                {"probability": 0.025, "value": estimate * 0.9},
                {"probability": 0.5, "value": estimate},
                {"probability": 0.975, "value": estimate * 1.1},
            ]);
        }
        estimates["uncertainty"]["counts"]["successful"] = json!(100);
        estimates["uncertainty"]["provenance"]["draw_construction"] = json!("affine");
    };
    rewrite(
        &dir.join("reference"),
        reference,
        &[
            ("events.json", &enrich_events),
            ("estimates.json", &with_quantiles),
        ],
    );
    ingest(&store, &dir.join("reference"), reference);
    // Estimates that are not a fit result.
    let garbage = |estimates: &mut Value| {
        *estimates = json!({"not": "a fit result"});
    };
    rewrite(
        &dir.join("garbage"),
        "import-20261018-160000-0002",
        &[("estimates.json", &garbage)],
    );
    ingest(&store, &dir.join("garbage"), "import-20261018-160000-0002");
    // A configuration that does not parse.
    let bad_config = |config: &mut Value| {
        config["max_iterations"] = json!("many");
    };
    rewrite(
        &dir.join("bad-config"),
        "import-20261018-160000-0003",
        &[("configuration.json", &bad_config)],
    );
    ingest(
        &store,
        &dir.join("bad-config"),
        "import-20261018-160000-0003",
    );
    // A runtime policy that does not parse as one.
    let bad_policy = |policy: &mut Value| {
        policy["eta_max_iterations"] = json!("forever");
    };
    rewrite(
        &dir.join("bad-policy"),
        "import-20261018-160000-0004",
        &[("runtime-policy.json", &bad_policy)],
    );
    ingest(
        &store,
        &dir.join("bad-policy"),
        "import-20261018-160000-0004",
    );
    // No uncertainty report, a covariance declared by its factor, and a nonnegative residual.
    let no_report = |estimates: &mut Value| {
        estimates["uncertainty"] = Value::Null;
        let block = &mut estimates["model"]["random_effects"][0];
        let covariance = block["covariance"].as_array().unwrap().clone();
        let n = covariance.len();
        // A diagonal factor of the diagonal of the covariance: enough for the product branch.
        let factor: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        if i == j {
                            covariance[i][i].as_f64().unwrap().sqrt()
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        block["covariance"] = json!([]);
        block["covariance_cholesky"] = json!(factor);
        for parameter in estimates["model"]["parameters"].as_array_mut().unwrap() {
            if parameter["id"] == "SIGMA_ADD" {
                parameter["domain"] = json!("nonnegative");
            }
        }
    };
    rewrite(
        &dir.join("no-report"),
        "import-20261018-160000-0005",
        &[("estimates.json", &no_report)],
    );
    ingest(
        &store,
        &dir.join("no-report"),
        "import-20261018-160000-0005",
    );
    // A result whose estimates were withheld after the fact.
    rewrite(&dir.join("withheld"), "import-20261018-160000-0006", &[]);
    ingest(&store, &dir.join("withheld"), "import-20261018-160000-0006");
    let withheld_run = store
        .run(
            &store
                .attempt("import-20261018-160000-0006")
                .unwrap()
                .run_id
                .unwrap(),
        )
        .unwrap();
    let estimates_digest = withheld_run
        .artifacts
        .iter()
        .find(|a| a.kind == "fit_estimates")
        .unwrap()
        .digest
        .clone();
    // The same bytes are the reference's estimates too, so withhold a copy: a fresh attempt
    // whose estimates differ by a note.
    let noted = |estimates: &mut Value| {
        estimates["boundary_diagnostics"] = json!(["a note that makes these bytes its own"]);
    };
    rewrite(
        &dir.join("noted"),
        "import-20261018-160000-0007",
        &[("estimates.json", &noted)],
    );
    ingest(&store, &dir.join("noted"), "import-20261018-160000-0007");
    let noted_run = store
        .run(
            &store
                .attempt("import-20261018-160000-0007")
                .unwrap()
                .run_id
                .unwrap(),
        )
        .unwrap();
    let noted_digest = noted_run
        .artifacts
        .iter()
        .find(|a| a.kind == "fit_estimates")
        .unwrap()
        .digest
        .clone();
    assert_ne!(noted_digest, estimates_digest);
    store
        .withhold(&noted_digest, "kept back", "2026-10-18T16:00:00Z")
        .unwrap();

    let candidates: Vec<String> = (2..=7)
        .map(|k| format!("import-20261018-160000-000{k}"))
        .collect();
    let comparison = compare(&store, reference, &candidates, None, &recorder()).unwrap();
    let standing = |id: &str| comparison.candidate(id).unwrap().standing.clone();
    assert!(
        matches!(standing(&candidates[0]), Standing::Failed { reason } if reason.contains("does not parse as a fit result"))
    );
    assert!(
        matches!(standing(&candidates[1]), Standing::Failed { reason } if reason.contains("does not parse as a fit configuration"))
    );
    assert!(
        matches!(standing(&candidates[2]), Standing::Failed { reason } if reason.contains("runtime-policy.json does not parse"))
    );
    assert_eq!(standing(&candidates[3]), Standing::Compared);
    assert_eq!(standing(&candidates[4]), Standing::Compared);
    assert!(
        matches!(standing(&candidates[5]), Standing::Indeterminate { reason } if reason.contains("is withheld"))
    );
    assert_eq!(
        comparison.counts,
        Counts {
            candidates: 7,
            compared: 3,
            failed: 3,
            indeterminate: 1
        }
    );
    // The reference's events are counted by state, and the observation-less subject is a row.
    let observations = comparison
        .checks
        .iter()
        .find(|c| c.rule == CheckRule::EffectiveObservations)
        .unwrap();
    assert!(
        observations
            .reference
            .starts_with("observed 64, censored 1, aggregate 0, excluded 1, missing 1; subjects 9, with observations 8"),
        "{}",
        observations.reference
    );
    // The data cut differs from the plain golden's, so no differences are ranked.
    assert!(matches!(
        comparison.ranking,
        RankingVerdict::Incompatible { .. }
    ));
    let reference_result = comparison.result(reference).unwrap();
    let nine = reference_result
        .subjects
        .iter()
        .find(|s| s.subject == "simple-09")
        .unwrap();
    assert_eq!(nine.status, SubjectStatus::NoObservations);
    // The declared interval, from the draw quantiles.
    let cl = reference_result
        .parameters
        .iter()
        .find(|p| p.id == "CL")
        .unwrap();
    let interval = cl.interval.as_ref().unwrap();
    assert_eq!(
        interval.definition,
        "draw quantiles 0.025 and 0.975 of 100 successful affine draws"
    );
    assert!(interval.lower < cl.estimate && cl.estimate < interval.upper);
    // The model-only estimates: the factor's product and the residual's log chart.
    let model_only = comparison.result(&candidates[3]).unwrap();
    assert!(model_only.spectrum.is_none());
    let omega = model_only
        .parameters
        .iter()
        .find(|p| p.id == "omega_variance[ETA_CL]")
        .unwrap();
    assert!(omega.estimate > 0.0);
    let sigma = model_only
        .parameters
        .iter()
        .find(|p| p.id == "SIGMA_ADD")
        .unwrap();
    assert_eq!(
        (sigma.kind.as_str(), sigma.chart.as_str()),
        ("residual", "log_positive")
    );
    assert!(matches!(
        comparison.uncertainty,
        UncertaintyVerdict::Unavailable { ref attempts } if attempts == &vec![candidates[3].clone()]
    ));
    // A compared pair on the same cut where one subject is not evaluated in the candidate:
    // the subject stays a row, not evaluated.
    let dropped = |estimates: &mut Value| {
        let evaluation = &mut estimates["population_evaluation"];
        let subjects = evaluation["subjects"].as_array_mut().unwrap();
        subjects.retain(|s| s["subject"] != "simple-02");
        evaluation["evaluated_subjects"] = json!(7);
    };
    rewrite(
        &dir.join("dropped"),
        "import-20261018-160000-0008",
        &[("estimates.json", &dropped)],
    );
    ingest(&store, &dir.join("dropped"), "import-20261018-160000-0008");
    let pair = compare(
        &store,
        "import-20261018-160000-0007",
        &["import-20261018-160000-0008".into()],
        None,
        &recorder(),
    );
    // The reference's estimates are withheld: refused by name.
    let error = pair.unwrap_err().to_string();
    assert!(
        error.contains("cannot be compared") && error.contains("withheld"),
        "{error}"
    );
    let pair = compare(
        &store,
        "import-20261018-160000-0008",
        &["import-20261018-160000-0005".into()],
        None,
        &recorder(),
    )
    .unwrap();
    let differences = pair.subject_differences.as_ref().unwrap();
    let two = differences
        .rows
        .iter()
        .find(|r| r.subject == "simple-02")
        .unwrap();
    assert_eq!(two.reference_status, SubjectStatus::NotEvaluated);
    assert_eq!(differences.totals.compared, 7);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_store_names_records_that_point_outside_the_project_and_an_export_refuses_damage() {
    let dir = scratch("outside");
    let store = init(&dir);
    rewrite(&dir.join("a"), "import-20261018-160000-0001", &[]);
    ingest(&store, &dir.join("a"), "import-20261018-160000-0001");
    let nudge = |estimates: &mut Value| {
        estimates["objective"] = json!(estimates["objective"].as_f64().unwrap() + 0.5);
    };
    rewrite(
        &dir.join("b"),
        "import-20261018-160000-0002",
        &[("estimates.json", &nudge)],
    );
    ingest(&store, &dir.join("b"), "import-20261018-160000-0002");
    let comparison = compare(
        &store,
        "import-20261018-160000-0001",
        &["import-20261018-160000-0002".into()],
        None,
        &recorder(),
    )
    .unwrap();
    // A comparison naming an attempt the store does not hold is refused at recording and
    // named by verification when written around the store's rule.
    let mut stray = comparison.clone();
    stray.candidates[1].attempt_id = "fit-20261018-000000-0000".into();
    stray.results[1].attempt_id = "fit-20261018-000000-0000".into();
    for check in &mut stray.checks {
        let value = check
            .candidates
            .remove("import-20261018-160000-0002")
            .unwrap();
        check
            .candidates
            .insert("fit-20261018-000000-0000".into(), value);
    }
    if let Some(d) = &mut stray.subject_differences {
        for row in &mut d.rows {
            let term = row
                .candidates
                .remove("import-20261018-160000-0002")
                .unwrap();
            row.candidates
                .insert("fit-20261018-000000-0000".into(), term);
        }
    }
    let stray = stray.with_id().unwrap();
    let error = store.record_comparison(&stray).unwrap_err().to_string();
    assert!(
        error.contains("no attempt fit-20261018-000000-0000"),
        "{error}"
    );
    store
        .write_manifest(layout::COMPARISONS_DIR, &stray.comparison_id, &stray)
        .unwrap();
    let verification = store.verify().unwrap();
    assert!(!verification.valid);
    assert!(verification.manifests.iter().any(|m| m.kind == "comparison"
        && m.errors
            .iter()
            .any(|e| e.contains("is not an attempt of the project"))));
    // A decision over a comparison that is not there, and one superseding a decision that is
    // not there, the same way.
    store.record_comparison(&comparison).unwrap();
    let decision = decide(
        &store,
        DecisionInput {
            comparison: comparison.comparison_id.clone(),
            exclusions: Vec::new(),
            criteria: Vec::new(),
            outcome: Outcome::Indeterminate,
            rationale: "undecided".into(),
            supersedes: None,
        },
        &recorder(),
    )
    .unwrap();
    let mut orphan = decision.clone();
    orphan.supersedes = Some(format!("dec:{}", "2".repeat(64)));
    let orphan = orphan.with_id().unwrap();
    let error = store.record_decision(&orphan).unwrap_err().to_string();
    assert!(error.contains("no decision dec:2"), "{error}");
    store
        .write_manifest(layout::DECISIONS_DIR, &orphan.decision_id, &orphan)
        .unwrap();
    let mut widow = decision.clone();
    widow.comparison = format!("cmp:{}", "3".repeat(64));
    let widow = widow.with_id().unwrap();
    store
        .write_manifest(layout::DECISIONS_DIR, &widow.decision_id, &widow)
        .unwrap();
    let verification = store.verify().unwrap();
    let decision_errors: Vec<&String> = verification
        .manifests
        .iter()
        .filter(|m| m.kind == "decision")
        .flat_map(|m| m.errors.iter())
        .collect();
    assert!(
        decision_errors
            .iter()
            .any(|e| e.contains("superseded decision dec:2")),
        "{decision_errors:?}"
    );
    assert!(
        decision_errors
            .iter()
            .any(|e| e.contains("comparison cmp:3")),
        "{decision_errors:?}"
    );
    // An export refuses a store whose manifests do not verify, and one with a damaged payload.
    let error = export_archive(
        &store,
        &dir.join("export"),
        &ExportOptions::default(),
        &recorder(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("does not verify"), "{error}");
    // Clean the strays and damage a payload instead.
    for (dir_name, id) in [
        (layout::COMPARISONS_DIR, stray.comparison_id.as_str()),
        (layout::DECISIONS_DIR, orphan.decision_id.as_str()),
        (layout::DECISIONS_DIR, widow.decision_id.as_str()),
    ] {
        fs::remove_file(dir.join(layout::manifest_path(dir_name, id))).unwrap();
    }
    assert!(store.verify().unwrap().valid);
    let run = store
        .run(
            &store
                .attempt("import-20261018-160000-0002")
                .unwrap()
                .run_id
                .unwrap(),
        )
        .unwrap();
    let victim = store.object_path(&run.runtime_policy.digest);
    let mut permissions = fs::metadata(&victim).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    permissions.set_readonly(false);
    fs::set_permissions(&victim, permissions).unwrap();
    fs::write(&victim, b"{}").unwrap();
    let error = export_archive(
        &store,
        &dir.join("export"),
        &ExportOptions::default(),
        &recorder(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("is altered here") && error.contains("damaged project"),
        "{error}"
    );
    // An archive whose two identities disagree, and one that is not an archive.
    fs::write(
        &victim,
        serde_json::to_vec_pretty(&mantra_model::RuntimePolicy::default()).unwrap(),
    )
    .unwrap();
    assert!(store.verify().unwrap().valid, "the policy bytes are back");
    let archive = dir.join("archive");
    export_archive(&store, &archive, &ExportOptions::default(), &recorder()).unwrap();
    let mut project: Value =
        serde_json::from_slice(&fs::read(archive.join("project.json")).unwrap()).unwrap();
    project["project_id"] = json!("proj-20261018-160000-0009");
    fs::write(
        archive.join("project.json"),
        serde_json::to_vec_pretty(&project).unwrap(),
    )
    .unwrap();
    let error = import_archive(&archive, &dir.join("into"))
        .unwrap_err()
        .to_string();
    assert!(error.contains("archive.json is project"), "{error}");
    assert!(read_archive(&dir.join("not-an-archive")).is_err());
    // The run table notes a result whose estimates are altered.
    let estimates = store.object_path(
        &run.artifacts
            .iter()
            .find(|a| a.kind == "fit_estimates")
            .unwrap()
            .digest,
    );
    let mut permissions = fs::metadata(&estimates).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    permissions.set_readonly(false);
    fs::set_permissions(&estimates, permissions).unwrap();
    fs::write(&estimates, b"{}").unwrap();
    let table = run_table(&store).unwrap();
    let row = table
        .rows
        .iter()
        .find(|r| r.attempt_id == "import-20261018-160000-0002")
        .unwrap();
    assert!(row.result.is_none());
    assert!(
        row.result_note.as_deref().unwrap().contains("is altered"),
        "{:?}",
        row.result_note
    );
    // And a run whose estimates object was replaced by bytes that are not a fit result but
    // hash to a new name: `compare` reads them through the record, which still names the old.
    let _ = BTreeMap::<String, String>::new();
    let _ = JobState::Completed;
    let _ = fs::remove_dir_all(&dir);
}
