//! Branches of the comparison and of the store's small helpers that the workflow tests do not
//! reach: an occasion-aware fit's estimates, intervals, failed subjects and absent uncertainty;
//! a result tagged as another structure's fit, a group-level fit; `compare_loaded`'s
//! refusals; the body's lookups; and the import, normalization, digest, path, descriptor and
//! fingerprint helpers on inputs the workflows never give them.

use mantra_jobs::{JobId, JobState};
use mantra_project::comparison::*;
use mantra_project::fixtures::{BundleEdit, GOLDEN_BUNDLE, MODEL_INPUT};
use mantra_project::*;
use serde_json::{json, Value};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// A committed occasion-aware fit result (`mantra fit` on an occasion-level plan), with its
/// uncertainty report.
const OCCASION_FIT: &str = "validation/iov_lumped_eta/reports/fit_occasion.json";
const OCCASION_EVENTS: &str = "validation/iov_lumped_eta/fixtures/population.events.json";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-comparison-branches-{label}-{}",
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
        recorded_at: "2026-10-22T12:00:00Z".into(),
    }
}

fn init(dir: &Path) -> Store {
    Store::init(
        dir,
        Project {
            schema_version: PROJECT_SCHEMA.into(),
            project_id: "proj-20261022-120000-0001".into(),
            name: "comparison-branches".into(),
            created_at: "2026-10-22T12:00:00Z".into(),
            layout_version: layout::LAYOUT_VERSION,
            store: StoreDeclaration::Local,
        },
    )
    .unwrap()
}

fn ingest(store: &Store, bundle: &Path, attempt: &str) {
    ingest_bundle(store, bundle, &JobId::parse(attempt).unwrap(), &recorder()).unwrap();
}

fn candidate(id: &str) -> Candidate {
    Candidate {
        attempt_id: id.into(),
        analysis_id: String::new(),
        revision_id: String::new(),
        view_id: String::new(),
        run_id: None,
        execution_state: JobState::Completed,
        scientific_status: None,
        standing: Standing::Compared,
    }
}

fn golden_policy() -> mantra_model::RuntimePolicy {
    serde_json::from_slice(
        &fs::read(root().join(GOLDEN_BUNDLE).join("runtime-policy.json")).unwrap(),
    )
    .unwrap()
}

/// The golden bundle's fit, loaded by hand under `id`.
fn golden_loaded(id: &str) -> Loaded {
    let dir = root().join(GOLDEN_BUNDLE);
    let read = |name: &str| fs::read(dir.join(name)).unwrap();
    let result: mantra_fit::FitResult = serde_json::from_slice(&read("estimates.json")).unwrap();
    let config: mantra_fit::FitConfig =
        serde_json::from_slice(&read("configuration.json")).unwrap();
    let events = mantra_data::load_event_document(&read("events.json"))
        .unwrap()
        .document;
    let model = mantra_model::load_model_package(&read("model/package.json"))
        .unwrap()
        .package
        .scientific_model;
    Loaded {
        candidate: candidate(id),
        fit: Some(LoadedFit {
            result: result.into(),
            config: Some(config),
            policy: golden_policy(),
            events,
            model,
            effective_digest: "cut".into(),
        }),
    }
}

/// The committed occasion-aware fit with `edit` applied to its JSON.
fn occasion_fit(edit: &dyn Fn(&mut Value)) -> LoadedFit {
    let mut value: Value =
        serde_json::from_slice(&fs::read(root().join(OCCASION_FIT)).unwrap()).unwrap();
    edit(&mut value);
    let result: mantra_fit::occasion_fit::OccasionFitResult =
        serde_json::from_value(value).unwrap();
    let events = mantra_data::load_event_document(&fs::read(root().join(OCCASION_EVENTS)).unwrap())
        .unwrap()
        .document;
    let model = result.model.clone();
    LoadedFit {
        result: result.into(),
        config: None,
        policy: golden_policy(),
        events,
        model,
        effective_digest: "occasion-cut".into(),
    }
}

/// Wrong implementation: an occasion-aware result read as if it had no report, an interval made
/// from fewer than two quantiles, or a failed occasion subject dropped from the terms.
#[test]
fn an_occasion_aware_fit_reports_its_draw_intervals_and_keeps_a_failed_subject_in_the_terms() {
    let fit = occasion_fit(&|value| {
        let report = &mut value["uncertainty"];
        report["counts"]["successful"] = json!(200);
        report["provenance"]["draw_construction"] = json!("connection_aware");
        let first = &mut report["parameter_summaries"][0]["natural"];
        let estimate = first["estimate"].as_f64().unwrap();
        first["quantiles"] = json!([
            {"probability": 0.05, "value": estimate * 0.5},
            {"probability": 0.95, "value": estimate * 2.0},
        ]);
        // One quantile alone declares no interval.
        report["parameter_summaries"][1]["natural"]["quantiles"] =
            json!([{"probability": 0.5, "value": 1.0}]);
        let subjects = value["occasion_population_evaluation"]["subjects"]
            .as_array_mut()
            .unwrap();
        let subject = subjects[0]["subject"].clone();
        subjects[0] = json!({
            "outcome": "failed",
            "subject": subject,
            "message": "the joint mode search diverged",
        });
    });
    let occasion = fit.result.occasion().unwrap();
    let report = occasion.uncertainty.as_ref().unwrap();
    let estimates = parameter_estimates(&fit);
    assert_eq!(estimates.len(), report.parameter_summaries.len());
    let first = &estimates[0];
    let summary = &report.parameter_summaries[0];
    assert_eq!(first.id, summary.descriptor.parameter);
    assert_eq!(first.estimate, summary.natural.estimate);
    let interval = first.interval.as_ref().unwrap();
    assert_eq!(
        interval.definition,
        "draw quantiles 0.05 and 0.95 of 200 successful connection_aware draws"
    );
    assert_eq!(interval.lower, summary.natural.estimate * 0.5);
    assert_eq!(interval.upper, summary.natural.estimate * 2.0);
    assert!(estimates[1].interval.is_none());

    let definition = fit_uncertainty_definition(&fit.result);
    assert!(
        definition.starts_with("occasion-aware provider geometry; request chart"),
        "{definition}"
    );
    assert!(
        definition.ends_with(&format!("spectrum of {}", report.metric_spectrum.operator)),
        "{definition}"
    );

    let counts = event_counts(&fit.events);
    let terms = subject_terms(&fit, &counts);
    let failed_id = match &occasion.occasion_population_evaluation.subjects[0] {
        mantra_engine::occasion_population::OccasionSubjectOutcome::Failed(f) => {
            f.subject.0.clone()
        }
        other => panic!("{other:?}"),
    };
    let failed = terms.iter().find(|t| t.subject == failed_id).unwrap();
    assert_eq!(
        failed.status,
        SubjectStatus::Failed {
            stage: "occasion_laplace".into(),
            error_kind: "evaluation_failed".into()
        }
    );
    assert!(failed.term.is_none());
    let evaluated: Vec<_> = terms
        .iter()
        .filter(|t| t.status == SubjectStatus::Evaluated)
        .collect();
    assert_eq!(evaluated.len(), terms.len() - 1);
    assert_eq!(evaluated[0].status.word(), "evaluated");
    assert!(evaluated.iter().all(|t| t.term.is_some()));
}

/// Wrong implementation: an occasion-aware fit without a report described by its population
/// sibling's wording, or given an interval.
#[test]
fn an_occasion_aware_fit_without_a_report_says_so_and_takes_no_interval() {
    let fit = occasion_fit(&|value| {
        value["uncertainty"] = Value::Null;
    });
    assert_eq!(
        fit_uncertainty_definition(&fit.result),
        "no uncertainty report"
    );
    assert!(!fit.result.has_uncertainty());
    let estimates = parameter_estimates(&fit);
    assert!(!estimates.is_empty());
    assert!(estimates.iter().all(|e| e.interval.is_none()));
    assert!(estimates.iter().all(|e| e.standard_deviation.is_none()));
}

/// Wrong implementation: a result tagged as another structure's fit read as the single-level fit
/// its body is (and compared), or a group-level fit compared on subject terms it does not have.
/// A fit is read by its `latent_structure` tag, never by the command that wrote it (issue #185).
#[test]
fn a_fit_is_read_by_its_tag_and_a_group_level_fit_is_not_compared() {
    let dir = scratch("tagged");
    let store = init(&dir);
    let reference = "import-20261022-120000-0001";
    ingest(&store, &root().join(GOLDEN_BUNDLE), reference);
    let rewrite = |estimates: Value, id: &str| {
        let bundle = dir.join(id);
        let edit = move |value: &mut Value| *value = estimates.clone();
        let edits: &[BundleEdit<'_>] = &[("estimates.json", &edit)];
        mantra_project::fixtures::rewrite_bundle(
            &root().join(GOLDEN_BUNDLE),
            &bundle,
            &format!("run-{id}"),
            edits,
        )
        .unwrap();
        bundle
    };
    // The golden single-level fit under the occasion tag.
    let mut mistagged: Value = serde_json::from_slice(
        &fs::read(root().join(GOLDEN_BUNDLE).join("estimates.json")).unwrap(),
    )
    .unwrap();
    mistagged["latent_structure"] = json!("occasion");
    let occasion = "import-20261022-120000-0002";
    ingest(&store, &rewrite(mistagged, "occasion"), occasion);
    // A group-level fit, as `mantra fit` writes one.
    let group_plan = mantra_model::load_model_package(
        &fs::read(root().join("fixtures/one_compartment_iv_bolus_group_only.model.json")).unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap();
    let group_population = mantra_data::compile_event_document(
        &mantra_data::load_event_document(
            &fs::read(root().join("fixtures/one_compartment_iv_bolus_group_iov.events.json"))
                .unwrap(),
        )
        .unwrap()
        .document,
    )
    .unwrap();
    let group_fit = mantra_fit::fit_any(
        mantra_fit::OptimizerKind::Rtr,
        &group_plan,
        &group_population,
        &mantra_model::RuntimePolicy::default(),
        &mantra_fit::FitConfig {
            max_iterations: 1,
            ..Default::default()
        },
        &Default::default(),
    )
    .unwrap();
    let group = "import-20261022-120000-0003";
    ingest(
        &store,
        &rewrite(serde_json::to_value(&group_fit).unwrap(), "group"),
        group,
    );

    let comparison = compare(
        &store,
        reference,
        &[occasion.into(), group.into()],
        None,
        &recorder(),
    )
    .unwrap();
    assert!(comparison.validate().is_ok());
    let Standing::Failed { reason } = comparison.candidate(occasion).unwrap().standing.clone()
    else {
        panic!("{:?}", comparison.candidate(occasion));
    };
    assert!(
        reason.starts_with("estimates.json does not parse as a fit result")
            && reason.contains("occasion-level fit"),
        "{reason}"
    );
    assert_eq!(comparison.counts.failed, 1);
    let Standing::Indeterminate { reason } = comparison.candidate(group).unwrap().standing.clone()
    else {
        panic!("{:?}", comparison.candidate(group));
    };
    assert!(reason.contains("group-level plans"), "{reason}");
    assert_eq!(comparison.compared(), vec![reference]);
    let _ = fs::remove_dir_all(&dir);
}

/// Wrong implementation: `compare_loaded` comparing under a reference that is not first, or
/// returning a comparison of one fit.
#[test]
fn compare_loaded_refuses_a_misplaced_reference_and_a_comparison_of_one() {
    let reference = golden_loaded("cand:reference");
    let other = golden_loaded("cand:other");
    let error = compare_loaded("cand:reference", &[other.clone(), reference.clone()]).unwrap_err();
    assert_eq!(
        error,
        "the reference cand:reference is the first of the loaded candidates"
    );
    let error = compare_loaded("cand:reference", &[]).unwrap_err();
    assert!(
        error.contains("is the first of the loaded candidates"),
        "{error}"
    );
    let error = compare_loaded("cand:reference", std::slice::from_ref(&reference)).unwrap_err();
    assert_eq!(error, "a comparison names at least one candidate");

    // The body's lookups find what is listed and nothing else.
    let body = compare_loaded("cand:reference", &[reference, other]).unwrap();
    assert_eq!(
        body.candidate("cand:other").unwrap().attempt_id,
        "cand:other"
    );
    assert!(body.candidate("cand:absent").is_none());
    assert_eq!(
        body.result("cand:reference").unwrap().attempt_id,
        "cand:reference"
    );
    assert!(body.result("cand:absent").is_none());
    let check = body.check(CheckRule::ObjectiveDeclaration).unwrap();
    assert_eq!(check.reference, "LaplaceContinuous");
    assert!(check.holds);
}

/// Wrong implementation: an import that drops its certificate, or keeps it without naming it.
#[test]
fn an_import_with_a_certificate_names_and_retains_it() {
    let dir = scratch("certificate");
    let store = init(&dir);
    let source = b"$PROBLEM run 7\n";
    let certificate = b"{\"certificate\": \"hand-checked\"}\n";
    let revision = import_model(
        &store,
        &fs::read(root().join(MODEL_INPUT)).unwrap(),
        source,
        "hand-translation",
        Some(certificate),
        None,
        &recorder(),
    )
    .unwrap();
    let certificate_hex = Digest::of_bytes(certificate).hex;
    match &revision.derivation {
        Derivation::ImportedFrom {
            certificate_digest,
            retained,
            ..
        } => {
            assert_eq!(
                certificate_digest.as_deref(),
                Some(certificate_hex.as_str())
            );
            assert_eq!(retained.len(), 2);
            assert_eq!(retained[1].hex, certificate_hex);
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(
        store.read_object(&Digest::of_bytes(certificate)).unwrap(),
        certificate
    );
    let _ = fs::remove_dir_all(&dir);
}

/// Wrong implementation: a normalization that returns the bytes as given, or accepts a document
/// that does not compile.
#[test]
fn a_normalized_package_is_the_current_grammar_and_a_non_package_is_refused() {
    let normalized =
        transform::normalized_package(&fs::read(root().join(MODEL_INPUT)).unwrap()).unwrap();
    assert_eq!(
        normalized["schema_version"],
        json!("mantra.model-package/v1alpha5")
    );
    assert!(normalized["scientific_model"]["parameters"].is_array());
    assert!(transform::normalized_package(b"{\"schema_version\": \"nothing\"}").is_err());
}

/// A reader that is interrupted once, then yields its bytes, then fails if asked to.
struct Flaky {
    bytes: Vec<u8>,
    interrupted: bool,
    fail: bool,
}

impl Read for Flaky {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        if !self.interrupted {
            self.interrupted = true;
            return Err(std::io::Error::from(std::io::ErrorKind::Interrupted));
        }
        if self.fail {
            return Err(std::io::Error::other("the disk went away"));
        }
        let n = self.bytes.len().min(buffer.len());
        buffer[..n].copy_from_slice(&self.bytes[..n]);
        self.bytes.drain(..n);
        Ok(n)
    }
}

/// Wrong implementation: an interrupted read treated as the end (an empty digest) or as a
/// failure, or a real failure swallowed.
#[test]
fn a_hashing_copy_retries_an_interrupted_read_and_returns_any_other_error() {
    let mut copied = Vec::new();
    let digest = Digest::copy_hashing(
        Flaky {
            bytes: b"payload".to_vec(),
            interrupted: false,
            fail: false,
        },
        &mut copied,
    )
    .unwrap();
    assert_eq!(copied, b"payload");
    assert_eq!(digest, Digest::of_bytes(b"payload"));
    let mut sink = Vec::new();
    let error = Digest::copy_hashing(
        Flaky {
            bytes: Vec::new(),
            interrupted: false,
            fail: true,
        },
        &mut sink,
    )
    .unwrap_err();
    assert_eq!(error.to_string(), "the disk went away");
    sink.flush().unwrap();
    assert!(sink.is_empty());
}

/// Wrong implementation: a Windows separator accepted inside a recorded relative path.
#[test]
fn a_relative_path_with_a_backslash_is_refused() {
    assert_eq!(
        run_record::safe_relative_path("model\\package.json"),
        Err("holds a backslash".into())
    );
    assert!(run_record::safe_relative_path("model/package.json").is_ok());
}

/// Wrong implementation: a step descriptor of another schema read as this one.
#[test]
fn a_step_descriptor_of_another_schema_is_refused_by_its_schema() {
    let mut descriptor: StepDescriptor = serde_json::from_slice(
        &fs::read(root().join("validation/project/fixtures/step.json")).unwrap(),
    )
    .unwrap();
    assert!(descriptor.validate().is_ok());
    descriptor.schema_version = "mantra.step/v0".into();
    assert_eq!(
        descriptor.validate(),
        Err("step schema `mantra.step/v0`".into())
    );
}

/// Wrong implementation: normalization that assumes the policy is an object (and panics or
/// drops the arguments' exclusions when it is not).
#[test]
fn a_fingerprint_over_a_policy_that_is_not_an_object_still_drops_presentation_arguments() {
    let digest = Digest::of_bytes(b"model");
    let analysis = ResolvedAnalysis {
        command: "fit".into(),
        model_digest: digest.clone(),
        model_semantic_hash: "hash".into(),
        view_id: "view".into(),
        effective_events_digest: digest,
        requests: Default::default(),
        runtime_policy: Value::Null,
        arguments: [
            ("color".to_string(), json!("always")),
            ("max-iterations".to_string(), json!(30)),
        ]
        .into_iter()
        .collect(),
        engine_version: "0.1.0".into(),
        schema_versions: Default::default(),
    };
    let normalized = analysis.normalized();
    assert_eq!(normalized.runtime_policy, Value::Null);
    assert!(!normalized.arguments.contains_key("color"));
    assert_eq!(normalized.arguments.get("max-iterations"), Some(&json!(30)));
}

/// Wrong implementation: a rewritten fixture bundle handed back though the standalone verifier
/// refuses it (here, a model whose id is no longer the one the manifest declares).
#[test]
fn a_rewritten_bundle_the_verifier_refuses_is_an_error_naming_the_verifier_s_finding() {
    let dir = scratch("unverified");
    let renamed = |model: &mut Value| {
        model["scientific_model"]["id"] = json!("another-model");
    };
    let error = mantra_project::fixtures::rewrite_bundle(
        &root().join(GOLDEN_BUNDLE),
        &dir.join("bundle"),
        "run-unverified",
        &[("model/package.json", &renamed)],
    )
    .unwrap_err();
    assert!(
        error.starts_with("the rewritten bundle does not verify"),
        "{error}"
    );
    assert!(error.contains("model ID mismatch"), "{error}");
    let _ = fs::remove_dir_all(&dir);
}
