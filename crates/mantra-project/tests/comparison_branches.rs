//! Branches of the comparison and of the store's small helpers that the workflow tests do not
//! reach: an occasion-aware fit's estimates, intervals, failed subjects and absent uncertainty;
//! a result tagged as another structure's fit, a group-level fit and its partition (issue #316);
//! `compare_loaded`'s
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

    // One whose uncertainty step ended in a named error says which (issue #323).
    let fit = occasion_fit(&|value| {
        value["uncertainty"] = Value::Null;
        value["uncertainty_unavailable"] = "numerical failure: an indefinite metric".into();
    });
    assert_eq!(
        fit_uncertainty_definition(&fit.result),
        "no uncertainty report: unavailable, numerical failure: an indefinite metric"
    );
    assert!(!fit.result.uncertainty_qualified());
}

/// Wrong implementation: a result tagged as another structure's fit read as the single-level fit
/// its body is (and compared), or a group-level fit compared on subject terms it does not have.
/// A fit is read by its `latent_structure` tag, never by the command that wrote it (issue #185).
#[test]
fn a_fit_is_read_by_its_tag_and_a_group_level_fit_is_compared_by_its_partition() {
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
    let group_fit = fit_sites(&site_model(Some("SITE")), &site_events(false), 1);
    let group = "import-20261022-120000-0003";
    // Its configuration is the group fitter's, which the comparison reads by the tag.
    let group_bundle = dir.join("group");
    let estimates = serde_json::to_value(&group_fit).unwrap();
    let set_estimates = move |value: &mut Value| *value = estimates.clone();
    let set_configuration = |value: &mut Value| {
        *value = json!({"fit": value.clone(), "logdet_step": 1e-4});
    };
    let edits: &[BundleEdit<'_>] = &[
        ("estimates.json", &set_estimates),
        ("configuration.json", &set_configuration),
    ];
    mantra_project::fixtures::rewrite_bundle(
        &root().join(GOLDEN_BUNDLE),
        &group_bundle,
        "run-group",
        edits,
    )
    .unwrap();
    ingest(&store, &group_bundle, group);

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
    // Issue #316: a group-level fit is compared, its configuration read by its tag; on other data
    // than the reference's it does not rank, by the data cut and its partition, never by being
    // left out.
    assert_eq!(
        comparison.candidate(group).unwrap().standing,
        Standing::Compared
    );
    assert_eq!(comparison.compared(), vec![reference, group]);
    let result = comparison.result(group).unwrap();
    assert_eq!(result.groups.len(), 2);
    assert!(result
        .settings
        .latent_treatment
        .as_deref()
        .unwrap()
        .contains("rtr[group]"));
    let check = comparison
        .checks
        .iter()
        .find(|c| c.rule == CheckRule::FactorPartition)
        .unwrap();
    assert!(!check.holds, "{check:?}");
    assert!(check.candidates[group].starts_with("groups by SITE: 2 blocks, sha256:"));
    assert!(comparison.group_differences.is_none() && comparison.subject_differences.is_none());
    let _ = fs::remove_dir_all(&dir);
}

// ---- issue #316: group-level fits ------------------------------------------------------------

const SITE_MODEL: &str = "fixtures/one_compartment_iv_bolus_group_only.model.json";
const SITE_EVENTS: &str = "fixtures/one_compartment_iv_bolus_group_iov.events.json";

/// The four-subject, two-site fixture's model: grouped by `covariate`, or single-level (the site
/// effect and its block removed) where none.
fn site_model(covariate: Option<&str>) -> Value {
    let mut model: Value =
        serde_json::from_slice(&fs::read(root().join(SITE_MODEL)).unwrap()).unwrap();
    let science = &mut model["scientific_model"];
    match covariate {
        Some(covariate) => {
            science["random_effects"][1]["level"]["group"]["covariate"] = json!(covariate);
        }
        None => {
            science["random_effects"]
                .as_array_mut()
                .unwrap()
                .truncate(1);
            science["individual_parameters"][0]["expression"]["args"][1]["arg"] =
                json!({"op": "random_effect", "id": "ETA_CL"});
        }
    }
    model
}

/// The fixture's events, with a second categorical covariate `REGION` crossing `SITE` (one
/// subject of each site in each region) where asked.
fn site_events(region: bool) -> Value {
    let mut events: Value =
        serde_json::from_slice(&fs::read(root().join(SITE_EVENTS)).unwrap()).unwrap();
    if region {
        let records = events["records"].as_array_mut().unwrap();
        let mut added = Vec::new();
        for record in records.iter() {
            if record["kind"] == "covariate_value" {
                let subject = record["subject"].as_str().unwrap();
                let mut copy = record.clone();
                copy["covariate"] = json!("REGION");
                copy["value"] = json!(if subject.ends_with("s0") { "R0" } else { "R1" });
                added.push(copy);
            }
        }
        records.extend(added);
        let mut region = events["covariates"][0].clone();
        region["id"] = json!("REGION");
        region["value"]["levels"] = json!(["R0", "R1"]);
        events["covariates"].as_array_mut().unwrap().push(region);
    }
    events
}

fn fit_sites(model: &Value, events: &Value, max_iterations: usize) -> mantra_fit::AnyFitResult {
    let plan = mantra_model::load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document = mantra_data::load_event_document(&serde_json::to_vec(events).unwrap())
        .unwrap()
        .document;
    let population = mantra_data::compile_event_document(&document).unwrap();
    mantra_fit::fit_any(
        mantra_fit::OptimizerKind::Rtr,
        &plan,
        &population,
        &mantra_model::RuntimePolicy::default(),
        &mantra_fit::FitConfig {
            max_iterations,
            ..Default::default()
        },
        &Default::default(),
    )
    .unwrap()
}

fn site_loaded(
    id: &str,
    model: &Value,
    events: &Value,
    result: mantra_fit::AnyFitResult,
) -> Loaded {
    Loaded {
        candidate: candidate(id),
        fit: Some(LoadedFit {
            result,
            config: Some(mantra_fit::FitConfig::default()),
            policy: mantra_model::RuntimePolicy::default(),
            events: mantra_data::load_event_document(&serde_json::to_vec(events).unwrap())
                .unwrap()
                .document,
            model: mantra_model::load_model_package(&serde_json::to_vec(model).unwrap())
                .unwrap()
                .package
                .scientific_model,
            effective_digest: "cut".into(),
        }),
    }
}

/// Wrong implementation: a group-level fit left out of the ranking, or its per-site rows not the
/// single-level fit's subject terms summed over each site's members.
#[test]
fn a_single_level_and_a_group_level_fit_rank_with_differences_by_site() {
    let events = site_events(false);
    let single_model = site_model(None);
    let group_model = site_model(Some("SITE"));
    let single = fit_sites(&single_model, &events, 3);
    let group = fit_sites(&group_model, &events, 3);
    let body = compare_loaded(
        "cand:single",
        &[
            site_loaded("cand:single", &single_model, &events, single.clone()),
            site_loaded("cand:group", &group_model, &events, group.clone()),
        ],
    )
    .unwrap();
    assert_eq!(
        body.ranking,
        RankingVerdict::Commensurate,
        "{:?}",
        body.ranking
    );
    let check = body.check(CheckRule::FactorPartition).unwrap();
    assert!(check.holds);
    assert_eq!(check.reference, "subjects (4)");
    assert!(body.subject_differences.is_none());
    let differences = body.group_differences.as_ref().unwrap();
    assert!(differences
        .partition
        .starts_with("groups by SITE: 2 blocks"));
    assert_eq!(differences.totals.units, 2);
    assert_eq!(differences.totals.compared, 2);
    assert_eq!(differences.totals.failed_in_any, 0);
    let single_fit = single.single_level().unwrap();
    let mantra_fit::AnyFitResult::Group(group_fit) = &group else {
        panic!("a group fit")
    };
    for row in &differences.rows {
        let expected: f64 = single_fit
            .population_evaluation
            .subjects
            .iter()
            .filter(|s| row.subjects.contains(&s.subject.0))
            .map(|s| s.laplace_nll)
            .sum();
        assert_eq!(row.reference_term, Some(expected), "{}", row.unit);
        let closure = group_fit
            .group_closures
            .iter()
            .find(|g| g.group_label == row.unit)
            .unwrap();
        let term = &row.candidates["cand:group"];
        assert_eq!(term.term, Some(closure.laplace_nll));
        assert_eq!(term.difference, Some(closure.laplace_nll - expected));
    }
    // The units' terms sum to the objectives they are terms of.
    let total: f64 = differences
        .rows
        .iter()
        .filter_map(|r| r.reference_term)
        .sum();
    assert!((total - single.objective()).abs() <= 1e-9 * single.objective().abs().max(1.0));
    // Each member of a group is evaluated inside its group's term.
    let group_result = body.result("cand:group").unwrap();
    assert!(group_result.subjects.iter().all(
        |s| matches!(&s.status, SubjectStatus::InGroupTerm { unit } if unit.starts_with('S'))
    ));
    assert_eq!(group_result.groups.len(), 2);
    body.validate().unwrap();
}

/// Two group-level fits over one partition rank with rows by their groups; two crossed
/// partitions (sites and regions, neither inside the other) fail the factor-partition check by
/// the values it compared.
#[test]
fn group_fits_rank_on_one_partition_and_crossed_partitions_do_not() {
    let events = site_events(true);
    let sites = site_model(Some("SITE"));
    let regions = site_model(Some("REGION"));
    let first = fit_sites(&sites, &events, 1);
    let second = fit_sites(&sites, &events, 3);
    let body = compare_loaded(
        "cand:first",
        &[
            site_loaded("cand:first", &sites, &events, first.clone()),
            site_loaded("cand:second", &sites, &events, second),
        ],
    )
    .unwrap();
    assert_eq!(body.ranking, RankingVerdict::Commensurate);
    let differences = body.group_differences.as_ref().unwrap();
    assert_eq!(
        differences.partition,
        body.check(CheckRule::FactorPartition).unwrap().reference
    );
    let units: Vec<&str> = differences.rows.iter().map(|r| r.unit.as_str()).collect();
    assert_eq!(units, ["S0", "S1"]);

    let crossed = fit_sites(&regions, &events, 1);
    let body = compare_loaded(
        "cand:first",
        &[
            site_loaded("cand:first", &sites, &events, first),
            site_loaded("cand:regions", &regions, &events, crossed),
        ],
    )
    .unwrap();
    let check = body.check(CheckRule::FactorPartition).unwrap();
    assert!(!check.holds);
    assert!(check.candidates["cand:regions"].starts_with("groups by REGION: 2 blocks"));
    let RankingVerdict::Incompatible { reasons } = &body.ranking else {
        panic!("{:?}", body.ranking)
    };
    assert!(
        reasons
            .iter()
            .any(|r| r.starts_with("factor partition differs")),
        "{reasons:?}"
    );
    assert!(body.group_differences.is_none());
}

/// Wrong implementation: a site whose subject failed in the single-level fit dropped from the
/// rows, or given the sum of its other members' terms.
#[test]
fn a_failed_subject_fails_its_unit_and_stays_counted() {
    let events = site_events(false);
    let single_model = site_model(None);
    let group_model = site_model(Some("SITE"));
    let mut single = fit_sites(&single_model, &events, 3);
    let mantra_fit::AnyFitResult::SingleLevel(fit) = &mut single else {
        panic!("a single-level fit")
    };
    let evaluation = &mut fit.population_evaluation;
    let position = evaluation
        .subjects
        .iter()
        .position(|s| s.subject.0 == "g1s0")
        .unwrap();
    let removed = evaluation.subjects.remove(position);
    evaluation.failures.push(mantra_engine::SubjectFailure {
        subject: removed.subject,
        stage: mantra_engine::EvaluationStage::ConditionalModeSearch,
        error_kind: mantra_engine::SubjectErrorKind::NumericalDivergence,
        message: "diverged".into(),
        partial_state: None,
    });
    let group = fit_sites(&group_model, &events, 3);
    let body = compare_loaded(
        "cand:single",
        &[
            site_loaded("cand:single", &single_model, &events, single),
            site_loaded("cand:group", &group_model, &events, group),
        ],
    )
    .unwrap();
    let differences = body.group_differences.as_ref().unwrap();
    assert_eq!(differences.totals.units, 2);
    assert_eq!(differences.totals.compared, 1);
    assert_eq!(differences.totals.failed_in_any, 1);
    let failed = differences.rows.iter().find(|r| r.unit == "S1").unwrap();
    assert!(matches!(
        failed.reference_status,
        SubjectStatus::Failed { .. }
    ));
    assert_eq!(failed.reference_term, None);
    assert_eq!(failed.candidates["cand:group"].difference, None);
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

/// A group-LASSO fit (issue #368) records its penalty as the comparison's tenth check, so two
/// fits under different penalties or groups are never ranked together, and it takes no
/// information criterion. Wrong implementation: the penalty left out of the check value (two
/// lambdas compare as one), or an information criterion read from a penalized objective.
#[test]
fn a_group_lasso_fit_records_its_penalty_and_takes_no_information_criterion() {
    let record = |lambda: f64| -> mantra_fit::group_lasso::GroupLassoRecord {
        serde_json::from_value(json!({
            "objective": "lasso(LaplaceContinuous)",
            "components": {"likelihood": 0.5, "penalty": 1.0, "total": 1.5},
            "lambda": lambda,
            "groups": [{
                "id": "CL~WT", "parameters": ["BETA_CL"], "weight": 1.0,
                "norm": 0.6, "zeroed": false, "kkt_residual": 1e-6
            }],
            "units": {"BETA_CL": 2.0},
            "kkt_residual": 1e-6,
            "kkt_tolerance": 1e-4,
            "iterations": 9,
            "settled": true,
            "path": [],
            "note": "A penalized estimate at one declared penalty."
        }))
        .unwrap()
    };
    let value_of = |fit: &LoadedFit| {
        let counts = event_counts(&fit.events);
        let estimates = parameter_estimates(fit);
        check_values(fit, &counts, &estimates).values[&CheckRule::GroupLasso].clone()
    };
    let plain = golden_loaded("plain").fit.unwrap();
    assert_eq!(value_of(&plain), "none");
    assert_eq!(information_criteria::refusal(&plain.result), None);
    let penalized = |lambda: f64| {
        let mut fit = golden_loaded("penalized").fit.unwrap();
        let mantra_fit::AnyFitResult::SingleLevel(result) = &mut fit.result else {
            unreachable!("the golden fit is single-level")
        };
        result.group_lasso = Some(Box::new(record(lambda)));
        fit
    };
    let half = penalized(0.5);
    let value = value_of(&half);
    assert!(
        value.starts_with("lasso(LaplaceContinuous) lambda 0.5 groups sha256:"),
        "{value}"
    );
    assert_ne!(value, value_of(&penalized(0.25)));
    let refusal = information_criteria::refusal(&half.result).unwrap();
    assert!(refusal.starts_with("an information criterion: the fit is a penalized estimate"));
}
