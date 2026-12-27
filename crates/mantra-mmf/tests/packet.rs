//! Issue #328: a packet from a real fit's bundles. Each test names the wrong implementation it
//! would catch: a criterion met by omission, a software report standing for a model, a damaged
//! packet that still verifies, a claim that outlives its inputs.

use mantra_data::compile_event_document;
use mantra_discrimination::dataset::fit_model;
use mantra_discrimination::request::FitSpec;
use mantra_fit::{record_uncertainty_for, AnyUncertaintyRequest, ParameterUncertaintyRequest};
use mantra_interop::bundle::{
    compute_sha256, BundleEnvironment, RunBundleBuilder, RunBundleManifest, RunBundleStatus,
};
use mantra_mmf::assess::document_bytes;
use mantra_mmf::assessment::{AssessmentResult, CriterionResult, Outcome};
use mantra_mmf::export::Disclosure;
use mantra_mmf::{assess, build, load, verify, Inputs, VerificationReport};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../validation/basic/fixtures"
);

struct Base {
    model: Vec<u8>,
    events: Vec<u8>,
    estimates: Value,
}

fn base() -> &'static Base {
    static BASE: OnceLock<Base> = OnceLock::new();
    BASE.get_or_init(|| {
        let model = fs::read(format!("{FIXTURES}/simple_initial.model.json")).unwrap();
        let events = fs::read(format!("{FIXTURES}/simple_population.events.json")).unwrap();
        let package = load_model_package(&model).unwrap().package;
        let document = mantra_data::load_event_document(&events).unwrap().document;
        let population = compile_event_document(&document).unwrap();
        let policy = RuntimePolicy::default();
        let mut fitted =
            fit_model(&package, &FitSpec::default(), &population, &policy, None).unwrap();
        let request = AnyUncertaintyRequest::SingleLevel(ParameterUncertaintyRequest::default());
        let failure =
            record_uncertainty_for(&package, &mut fitted.result, &population, &policy, &request);
        assert_eq!(failure, None);
        assert!(fitted.result.converged());
        Base {
            model,
            events,
            estimates: serde_json::to_value(&fitted.result).unwrap(),
        }
    })
}

/// A directory of its own, removed when the test ends.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("mantra-mmf-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn write(&self, name: &str, value: &Value) -> String {
        let bytes = document_bytes(value).unwrap();
        fs::write(self.path(name), &bytes).unwrap();
        compute_sha256(&bytes)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bundle(
    dir: &Path,
    command: &str,
    status: RunBundleStatus,
    artifact: Option<(&str, &str, Vec<u8>)>,
) -> RunBundleManifest {
    let base = base();
    let name = dir.file_name().unwrap().to_string_lossy().into_owned();
    let mut builder = RunBundleBuilder::new(
        format!("run-{name}"),
        command,
        status,
        BundleEnvironment::capture(vec!["mantra".into(), command.into()]),
        base.model.clone(),
        base.events.clone(),
        serde_json::to_vec(&RuntimePolicy::default()).unwrap(),
    )
    .with_created_at("2026-03-02T10:00:00Z");
    if let Some((path, kind, bytes)) = artifact {
        builder = builder.with_artifact(path, path, kind, bytes);
    }
    builder.write_atomically(dir, false).unwrap()
}

fn fit_bundle(dir: &Path, estimates: &Value) -> String {
    let bytes = serde_json::to_vec(estimates).unwrap();
    let digest = compute_sha256(&bytes);
    bundle(
        dir,
        "fit",
        RunBundleStatus::Success,
        Some(("estimates.json", "fit_estimates", bytes)),
    );
    digest
}

/// A simulation report's counts: `failed` of `replicates * subjects` tasks.
fn simulation(fit: Option<&str>, failed: usize) -> Vec<u8> {
    let mut provenance = json!({"replicates": 10, "seed": 1});
    if let Some(fit) = fit {
        provenance["fitted_estimates"] = json!({"digest": format!("sha256:{fit}")});
    }
    let failures: Vec<Value> = (0..failed).map(|i| json!({"replicate": i})).collect();
    serde_json::to_vec(&json!({"provenance": provenance, "records": [], "failures": failures}))
        .unwrap()
}

/// The three documents and one fit bundle, before they are written.
struct Case {
    dir: Dir,
    request: Value,
    plan: Value,
    assessment: Value,
}

impl Case {
    fn new(name: &str) -> Self {
        let dir = Dir::new(name);
        fit_bundle(&dir.path("fit"), &base().estimates);
        let manifest: RunBundleManifest =
            serde_json::from_slice(&fs::read(dir.path("fit/manifest.json")).unwrap()).unwrap();
        let request = json!({
            "schema_version": "mantra.mmf-request/v1alpha1",
            "request_id": "demo",
            "title": "A synthetic oral drug",
            "profile": "population_pk_nlme",
            "mmf_type": "product_model",
            "question": "What exposure does the dose give?",
            "intended_decision": "Choose a dose for a synthetic study.",
            "scientific_rationale": "One compartment with first-order absorption.",
            "context_of_use": {
                "id": "adults-oral",
                "statement": "Exposure of adults after one oral dose.",
                "scope": {
                    "population": "adults",
                    "product": "tablet A",
                    "routes": ["extravascular"],
                    "dose_amount": {"lower": 50.0, "upper": 150.0, "unit": "mg"}
                },
                "assumptions": ["Linear elimination."]
            },
            "model_influence": {"level": "medium", "rationale": "Data support it."},
            "decision_consequence": {"level": "low", "rationale": "Nobody is dosed."},
            "subject": {
                "models": [{"id": "final", "role": "assessed",
                            "semantic_hash": manifest.model.semantic_hash}],
                "data": [{"id": "study", "role": "development",
                          "sha256": manifest.events.sha256}],
                "objective": "LaplaceContinuous",
                "engine_version": manifest.engine_version
            }
        });
        let plan = json!({
            "schema_version": "mantra.mmf-evidence-plan/v1alpha1",
            "plan_id": "plan",
            "version": 1,
            "declared_on": "2026-03-01",
            "evidence": [
                {"id": "fit", "class": "model_estimation", "method": "Fit the model."}
            ],
            "criteria": [
                criterion("converged", "model_estimation", "fit",
                          json!({"kind": "state", "state": "converged"})),
                criterion("cl-rse", "model_estimation", "fit",
                          json!({"kind": "range", "upper": 1000.0,
                                 "measure": {"quantity": "parameter_rse_percent", "parameter": "CL"}})),
            ]
        });
        let assessment = json!({
            "schema_version": "mantra.mmf-assessment/v1alpha1",
            "assessment_id": "first",
            "assessed_on": "2026-03-03",
            "evidence": [{"evidence": "fit", "source": {"kind": "run_bundle", "path": "fit"}}]
        });
        Self {
            dir,
            request,
            plan,
            assessment,
        }
    }

    /// Plans one more piece of evidence, supplies it, and declares a criterion on it.
    fn add(&mut self, id: &str, class: &str, source: Option<Value>, rule: Value) {
        push(
            &mut self.plan["evidence"],
            json!({"id": id, "class": class, "method": "As planned."}),
        );
        push(
            &mut self.plan["criteria"],
            criterion(&format!("on-{id}"), class, id, rule),
        );
        if let Some(source) = source {
            push(
                &mut self.assessment["evidence"],
                json!({"evidence": id, "source": source}),
            );
        }
    }

    /// Writes the documents, each pinning the one before, and reads everything back.
    fn load(&mut self) -> Result<Inputs, String> {
        self.plan["request_sha256"] = json!(self.dir.write("request.json", &self.request));
        self.assessment["plan_sha256"] = json!(self.dir.write("plan.json", &self.plan));
        self.dir.write("assessment.json", &self.assessment);
        load(
            &self.dir.path("request.json"),
            &self.dir.path("plan.json"),
            Some(&self.dir.path("assessment.json")),
            None,
        )
    }

    fn assess(&mut self) -> AssessmentResult {
        assess(&self.load().unwrap()).unwrap()
    }

    fn refusal(&mut self) -> String {
        self.load()
            .and_then(|inputs| assess(&inputs))
            .expect_err("it is refused")
    }
}

fn push(list: &mut Value, item: Value) {
    if list.is_null() {
        *list = json!([]);
    }
    list.as_array_mut().unwrap().push(item);
}

fn criterion(id: &str, class: &str, evidence: &str, rule: Value) -> Value {
    json!({
        "id": id, "class": class, "context": "adults-oral",
        "statement": "A declared criterion.", "rationale": "Declared before the result.",
        "evidence": evidence, "rule": rule
    })
}

fn claim<'a>(result: &'a AssessmentResult, id: &str) -> &'a CriterionResult {
    result.criteria.iter().find(|c| c.criterion == id).unwrap()
}

fn codes(claim: &CriterionResult) -> Vec<&'static str> {
    claim.findings.iter().map(|f| f.code.name()).collect()
}

fn bundle_source(path: &str) -> Option<Value> {
    Some(json!({"kind": "run_bundle", "path": path}))
}

fn document_source(path: &str) -> Option<Value> {
    Some(json!({"kind": "document", "path": path}))
}

fn converged_rule() -> Value {
    json!({"kind": "state", "state": "converged"})
}

#[test]
fn a_real_fit_meets_its_criteria_and_the_ledger_quotes_it() {
    let mut case = Case::new("real");
    let result = case.assess();
    assert_eq!((result.counts.criteria, result.counts.met), (2, 2));
    let entry = &result.ledger[0];
    assert_eq!(entry.objective.as_deref(), Some("LaplaceContinuous"));
    assert_eq!(
        entry.model.as_ref().unwrap().pinned_as.as_deref(),
        Some("final")
    );
    assert_eq!(
        entry.data.as_ref().unwrap().pinned_as.as_deref(),
        Some("study")
    );
    let subjects = base().estimates["population_evaluation"]["total_subjects"]
        .as_u64()
        .unwrap();
    assert!(entry
        .counts
        .iter()
        .any(|c| c.name == "failed subjects" && (c.count, c.of) == (0, subjects)));
    let cl = base().estimates["uncertainty"]["parameter_summaries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["descriptor"]["parameter"] == "CL")
        .unwrap()["relative_standard_error_percent"]
        .as_f64()
        .unwrap();
    assert!((claim(&result, "cl-rse").observed.as_ref().unwrap().value - cl).abs() < 1e-12);
    // The classes the plan leaves out are gaps, and no sign-off is one too.
    for about in ["class external_validation", "sign-off", "holder"] {
        assert!(result.gaps.iter().any(|g| g.about == about), "{about}");
    }
}

#[test]
fn missing_evidence_is_not_run_and_an_absent_assessment_runs_nothing() {
    let mut case = Case::new("omission");
    case.add("external", "external_validation", None, converged_rule());
    let result = case.assess();
    assert_eq!(claim(&result, "on-external").outcome, Outcome::NotRun);
    assert_eq!(result.counts.not_run, 1);
    assert_eq!(result.counts.criteria, 3, "it stays in the denominator");

    let nothing = load(
        &case.dir.path("request.json"),
        &case.dir.path("plan.json"),
        None,
        None,
    )
    .unwrap();
    let result = assess(&nothing).unwrap();
    assert_eq!((result.counts.not_run, result.counts.met), (3, 0));
}

#[test]
fn a_software_report_cannot_stand_for_a_model() {
    let mut case = Case::new("miscast");
    case.dir.write(
        "software.json",
        &json!({"schema_version": "some.validation-report/v1", "passed": 40, "total": 40,
                "engine_version": "0.1.0", "created_at": "2026-03-02T00:00:00Z"}),
    );
    let rule = json!({"kind": "range", "lower": 40.0,
        "measure": {"quantity": "reported_value", "pointer": "/passed", "denominator": "/total"}});
    case.add(
        "software",
        "software_verification",
        document_source("software.json"),
        rule.clone(),
    );
    case.add(
        "miscast",
        "predictive_validation",
        document_source("software.json"),
        rule.clone(),
    );
    // Nor can a run of the model stand for the software.
    case.add(
        "run",
        "software_verification",
        bundle_source("fit"),
        converged_rule(),
    );
    let result = case.assess();
    assert_eq!(claim(&result, "on-software").outcome, Outcome::Met);
    for id in ["on-miscast", "on-run"] {
        let miscast = claim(&result, id);
        assert_eq!(miscast.outcome, Outcome::Indeterminate, "{id}");
        assert!(codes(miscast).contains(&"wrong_evidence_class"), "{id}");
    }
    // A plan cannot accept it in advance either.
    case.plan["criteria"][3]["accepts"] =
        json!([{"finding": "wrong_evidence_class", "rationale": "The suite is large."}]);
    assert!(case.refusal().contains("cannot be accepted in advance"));
}

#[test]
fn an_unconverged_or_partly_failed_fit_is_not_met_by_its_numbers() {
    let mut estimates = base().estimates.clone();
    estimates["converged"] = json!(false);
    estimates["population_evaluation"]["failed_subjects"] = json!(2);
    estimates["population_evaluation"]["subjects"][0]["converged"] = json!(false);
    let mut case = Case::new("unconverged");
    fit_bundle(&case.dir.path("bad"), &estimates);
    let estimate = json!({"kind": "range", "lower": 0.0,
        "measure": {"quantity": "parameter_estimate", "parameter": "CL"}});
    case.add("bad", "model_estimation", bundle_source("bad"), estimate);
    for (id, state) in [
        ("a", "converged"),
        ("b", "all_subjects_evaluated"),
        ("c", "all_mode_searches_converged"),
    ] {
        push(
            &mut case.plan["criteria"],
            criterion(
                id,
                "model_estimation",
                "bad",
                json!({"kind": "state", "state": state}),
            ),
        );
    }
    let fraction = json!({"kind": "range", "upper": 0.5,
        "measure": {"quantity": "failed_subject_fraction"}});
    push(
        &mut case.plan["criteria"],
        criterion("fraction", "model_estimation", "bad", fraction),
    );
    let result = case.assess();
    let number = claim(&result, "on-bad");
    assert_eq!(number.outcome, Outcome::Indeterminate);
    for code in [
        "fit_not_converged",
        "failed_subjects",
        "mode_search_stopped_short",
    ] {
        assert!(codes(number).contains(&code), "{code}");
    }
    for id in ["a", "b", "c"] {
        assert_eq!(claim(&result, id).outcome, Outcome::NotMet, "{id}");
    }
    let subjects = base().estimates["population_evaluation"]["total_subjects"]
        .as_u64()
        .unwrap();
    let fraction = claim(&result, "fraction");
    let observed = fraction.observed.as_ref().unwrap();
    assert_eq!(observed.denominator, Some(subjects));
    assert!((observed.value - 2.0 / subjects as f64).abs() < 1e-15);
    // Its own count does not stop it, the unconverged fit does.
    assert!(!codes(fraction).contains(&"failed_subjects"));
    assert_eq!(fraction.outcome, Outcome::Indeterminate);

    // Accepted in advance with a reason, the findings show and no longer block.
    case.plan["criteria"][2]["accepts"] = json!([
        {"finding": "fit_not_converged", "rationale": "Only the sign is read."},
        {"finding": "failed_subjects", "rationale": "Only the sign is read."},
        {"finding": "mode_search_stopped_short", "rationale": "Only the sign is read."}
    ]);
    let accepted = case.assess();
    let accepted = claim(&accepted, "on-bad");
    assert_eq!(accepted.outcome, Outcome::Met);
    assert!(accepted
        .findings
        .iter()
        .all(|f| f.accepted_because.is_some()));
}

#[test]
fn unqualified_uncertainty_blocks_what_reads_it_and_nothing_else() {
    let mut estimates = base().estimates.clone();
    estimates["uncertainty"]["qualification"]["qualified"] = json!(false);
    let mut case = Case::new("unqualified");
    fit_bundle(&case.dir.path("loose"), &estimates);
    let measure = |quantity: &str| {
        json!({"kind": "range", "upper": 1e6,
               "measure": {"quantity": quantity, "parameter": "CL"}})
    };
    case.add(
        "loose",
        "model_estimation",
        bundle_source("loose"),
        measure("parameter_rse_percent"),
    );
    push(
        &mut case.plan["criteria"],
        criterion(
            "value",
            "model_estimation",
            "loose",
            measure("parameter_estimate"),
        ),
    );
    push(
        &mut case.plan["criteria"],
        criterion(
            "state",
            "model_estimation",
            "loose",
            json!({"kind": "state", "state": "uncertainty_qualified"}),
        ),
    );
    let result = case.assess();
    let rse = claim(&result, "on-loose");
    assert_eq!(rse.outcome, Outcome::Indeterminate);
    assert_eq!(codes(rse), ["uncertainty_unqualified"]);
    assert_eq!(claim(&result, "value").outcome, Outcome::Met);
    assert_eq!(claim(&result, "state").outcome, Outcome::NotMet);

    // With no report at all there is no number, whatever was accepted.
    estimates["uncertainty"] = Value::Null;
    estimates["uncertainty_unavailable"] = json!("the metric has no factor");
    fs::remove_dir_all(case.dir.path("loose")).unwrap();
    fit_bundle(&case.dir.path("loose"), &estimates);
    case.plan["criteria"][2]["accepts"] =
        json!([{"finding": "uncertainty_unavailable", "rationale": "None."}]);
    let result = case.assess();
    assert_eq!(claim(&result, "on-loose").outcome, Outcome::Indeterminate);
    assert!(codes(claim(&result, "on-loose")).contains(&"measure_unavailable"));
}

#[test]
fn failed_replicates_and_their_check_carry_what_is_wrong_upstream() {
    let mut estimates = base().estimates.clone();
    estimates["converged"] = json!(false);
    let mut case = Case::new("simulation");
    let bad = fit_bundle(&case.dir.path("bad"), &estimates);
    bundle(
        &case.dir.path("sim"),
        "simulate",
        RunBundleStatus::Partial,
        Some((
            "simulation.json",
            "simulation_report",
            simulation(Some(&bad), 3),
        )),
    );
    bundle(
        &case.dir.path("orphan"),
        "simulate",
        RunBundleStatus::Success,
        Some((
            "simulation.json",
            "simulation_report",
            simulation(Some(&"0".repeat(64)), 0),
        )),
    );
    let fraction = json!({"kind": "range", "upper": 1.0,
        "measure": {"quantity": "failed_simulation_fraction"}});
    // The simulation is planned before the fit it was made from: the order must not hide it.
    case.add(
        "sim",
        "predictive_validation",
        bundle_source("sim"),
        fraction.clone(),
    );
    case.add(
        "orphan",
        "predictive_validation",
        bundle_source("orphan"),
        fraction,
    );
    case.add(
        "bad",
        "model_estimation",
        bundle_source("bad"),
        converged_rule(),
    );
    let events = mantra_data::load_event_document(&base().events)
        .unwrap()
        .document;
    let fingerprint =
        mantra_data::scenario_fingerprint(&compile_event_document(&events).unwrap()).unwrap();
    let bin = |observed: Option<f64>| {
        json!({"observed": [{"probability": 0.5, "value": observed}],
               "simulated": [{"probability": 0.5, "median": 1.0, "lower": 0.5, "upper": 1.5,
                              "defined_replicates": 10}]})
    };
    case.dir.write(
        "vpc.json",
        &json!({"schema_version": "mantra.vpc-summary/v1alpha1", "kind": "vpc", "replicates": 10,
                "strata": [{"name": "all", "bins": [bin(Some(1.0)), bin(Some(2.0)), bin(None)]}],
                "sources": {"events_fingerprint": fingerprint,
                            "fitted_estimates": format!("sha256:{bad}"),
                            "simulation_bundle": "run-sim"}}),
    );
    case.add(
        "vpc",
        "predictive_validation",
        document_source("vpc.json"),
        json!({"kind": "range", "upper": 0.4,
               "measure": {"quantity": "vpc_quantiles_outside_interval"}}),
    );
    let result = case.assess();
    let subjects = result.data[0].subjects.unwrap();
    let sim = claim(&result, "on-sim");
    let observed = sim.observed.as_ref().unwrap();
    assert_eq!(observed.denominator, Some(10 * subjects));
    assert!((observed.value - 3.0 / (10 * subjects) as f64).abs() < 1e-15);
    assert_eq!(codes(sim), ["fit_not_converged"]);
    assert_eq!(sim.outcome, Outcome::Indeterminate);
    assert!(codes(claim(&result, "on-orphan")).contains(&"upstream_not_in_ledger"));

    // One of three cells is outside; the cell with no value stays in the denominator.
    let vpc = claim(&result, "on-vpc");
    let observed = vpc.observed.as_ref().unwrap();
    assert_eq!(observed.denominator, Some(3));
    assert!((observed.value - 1.0 / 3.0).abs() < 1e-15);
    assert_eq!(vpc.outcome, Outcome::Indeterminate);
    for code in [
        "fit_not_converged",
        "failed_simulation_tasks",
        "undefined_check_cells",
        "provenance_not_recorded",
    ] {
        assert!(codes(vpc).contains(&code), "{code}");
    }
    let entry = result.ledger.iter().find(|e| e.evidence == "vpc").unwrap();
    assert_eq!(entry.made_from, ["bad", "sim"]);
}

#[test]
fn a_damaged_failed_or_cited_piece_of_evidence_stays_visible() {
    let mut case = Case::new("damaged");
    fit_bundle(&case.dir.path("damaged"), &base().estimates);
    let estimates = case.dir.path("damaged/estimates.json");
    let mut bytes = fs::read(&estimates).unwrap();
    let last = bytes.len() - 1;
    bytes[last] = b' ';
    fs::write(&estimates, bytes).unwrap();
    bundle(
        &case.dir.path("failed"),
        "fit",
        RunBundleStatus::Failed,
        None,
    );
    case.add(
        "damaged",
        "model_estimation",
        bundle_source("damaged"),
        converged_rule(),
    );
    case.add(
        "failed",
        "model_estimation",
        bundle_source("failed"),
        converged_rule(),
    );
    case.add(
        "cited",
        "model_estimation",
        Some(json!({"kind": "reference", "citation": "A letter.",
                    "supplied_by": {"name": "The holder"}})),
        converged_rule(),
    );
    case.add(
        "absent",
        "model_estimation",
        bundle_source("nowhere"),
        converged_rule(),
    );
    let result = case.assess();
    let text = serde_json::to_string(&result).unwrap();
    assert!(
        !text.contains(&case.dir.0.display().to_string()),
        "no local path"
    );
    for (id, code) in [
        ("on-absent", "payload_unavailable"),
        ("on-damaged", "payload_unavailable"),
        ("on-failed", "run_failed"),
        ("on-cited", "reference_without_payload"),
    ] {
        let claim = claim(&result, id);
        assert_eq!(claim.outcome, Outcome::Indeterminate, "{id}");
        assert_eq!(codes(claim), [code], "{id}");
        assert!(result
            .gaps
            .iter()
            .any(|g| g.about == format!("criterion {id}")));
    }
}

/// A run that dropped records says so in an artifact of its own, not in its fit.
#[test]
fn a_run_that_excluded_records_shows_how_many() {
    let mut case = Case::new("excluded");
    let base = base();
    RunBundleBuilder::new(
        "run-excluded",
        "fit",
        RunBundleStatus::Success,
        BundleEnvironment::capture(vec!["mantra".into()]),
        base.model.clone(),
        base.events.clone(),
        serde_json::to_vec(&RuntimePolicy::default()).unwrap(),
    )
    .with_created_at("2026-03-02T10:00:00Z")
    .with_artifact(
        "estimates",
        "estimates.json",
        "fit_estimates",
        serde_json::to_vec(&base.estimates).unwrap(),
    )
    .with_artifact(
        "zero_variance_exclusion",
        "zero-variance-exclusion.json",
        "analysis_request",
        serde_json::to_vec(&json!({"decided_at": "start", "excluded": [{}, {}],
            "record_states": {"observed": 7, "excluded": 3}}))
        .unwrap(),
    )
    .write_atomically(&case.dir.path("excluded"), false)
    .unwrap();
    case.add(
        "excluded",
        "model_estimation",
        bundle_source("excluded"),
        converged_rule(),
    );
    let result = case.assess();
    let claim = claim(&result, "on-excluded");
    assert_eq!(codes(claim), ["records_excluded"]);
    assert!(claim.findings[0].message.contains("2 of 10"));
    assert_eq!(claim.outcome, Outcome::Indeterminate);
}

/// Bytes that verify and are no fit result are kept as unreadable, and stop nothing else.
#[test]
fn an_unreadable_fit_leaves_the_other_claims() {
    let mut case = Case::new("unreadable");
    fit_bundle(&case.dir.path("odd"), &json!({"not": "a fit"}));
    fs::write(case.dir.path("odd.json"), "not json").unwrap();
    case.add(
        "odd",
        "model_estimation",
        bundle_source("odd"),
        converged_rule(),
    );
    case.add(
        "odd-document",
        "model_estimation",
        document_source("odd.json"),
        converged_rule(),
    );
    let result = case.assess();
    for id in ["on-odd", "on-odd-document"] {
        assert!(
            codes(claim(&result, id)).contains(&"payload_unavailable"),
            "{id}"
        );
        assert_eq!(claim(&result, id).outcome, Outcome::Indeterminate);
    }
    assert_eq!(result.counts.met, 2);
}

#[test]
fn evidence_about_another_subject_decides_nothing() {
    type Edit = fn(&mut Value);
    let edits: [(&str, Edit); 4] = [
        ("other_model", |r| {
            r["subject"]["models"][0]["semantic_hash"] = json!("1".repeat(64));
        }),
        ("other_data_cut", |r| {
            r["subject"]["data"][0]["sha256"] = json!("2".repeat(64));
        }),
        ("other_objective", |r| {
            r["subject"]["objective"] = json!("AdaptiveGaussHermiteContinuous(n=5)");
        }),
        ("other_engine_version", |r| {
            r["subject"]["engine_version"] = json!("0.2.0");
        }),
    ];
    for (code, edit) in edits {
        let mut case = Case::new(code);
        edit(&mut case.request);
        let result = case.assess();
        assert_eq!(result.counts.met, 0, "{code}");
        assert_eq!(codes(claim(&result, "converged")), [code]);
    }
    // Development data cannot stand as external validation.
    let mut case = Case::new("roles");
    case.add(
        "external",
        "external_validation",
        bundle_source("fit"),
        converged_rule(),
    );
    let result = case.assess();
    assert_eq!(
        codes(claim(&result, "on-external")),
        ["wrong_evidence_class"]
    );
    push(
        &mut case.request["subject"]["data"],
        json!({"id": "again", "role": "external_validation",
               "sha256": compute_sha256(&base().events)}),
    );
    assert!(case.refusal().contains("declared twice"));
}

#[test]
fn a_changed_input_invalidates_the_claims_that_rest_on_it() {
    let mut case = Case::new("previous");
    case.dir.write(
        "software.json",
        &json!({"passed": 1, "engine_version": "0.1.0",
                                            "created_at": "2026-03-02"}),
    );
    case.add(
        "software",
        "software_verification",
        document_source("software.json"),
        json!({"kind": "range", "lower": 1.0,
               "measure": {"quantity": "reported_value", "pointer": "/passed"}}),
    );
    let first = mantra_mmf::completed(&case.load().unwrap()).unwrap();
    let bytes = document_bytes(&first).unwrap();
    fs::write(case.dir.path("first.json"), &bytes).unwrap();
    case.assessment["previous"] = json!({"path": "first.json", "sha256": compute_sha256(&bytes)});
    let (request, plan) = (case.request.clone(), case.plan.clone());

    // A pin under another id is the same pin.
    case.request["subject"]["models"][0]["id"] = json!("renamed");
    let against = case.assess().against_previous.unwrap();
    assert!(against.invalidated.is_empty(), "{:?}", against.invalidated);
    assert_eq!(against.unchanged.len(), 3);

    type Edit = fn(&mut Value, &mut Value);
    let edits: [(&str, bool, Edit); 6] = [
        ("model revision", false, |r, _| {
            r["subject"]["models"][0]["semantic_hash"] = json!("1".repeat(64));
        }),
        ("data cut", false, |r, _| {
            r["subject"]["data"][0]["sha256"] = json!("2".repeat(64));
        }),
        ("objective", false, |r, _| {
            r["subject"]["objective"] = json!("FirstOrderGaussianContinuous");
        }),
        ("engine version", true, |r, _| {
            r["subject"]["engine_version"] = json!("0.2.0");
        }),
        ("context of use", false, |r, _| {
            r["context_of_use"]["scope"]["population"] = json!("adolescents");
        }),
        ("criterion or threshold", false, |_, p| {
            p["criteria"][0]["rule"] = json!({"kind": "state", "state": "all_subjects_evaluated"});
            p["criteria"][1]["rule"]["upper"] = json!(999.0);
        }),
    ];
    for (what, software_too, edit) in edits {
        case.request = request.clone();
        case.plan = plan.clone();
        edit(&mut case.request, &mut case.plan);
        let against = case.assess().against_previous.unwrap();
        let named: Vec<&str> = against
            .invalidated
            .iter()
            .map(|c| c.criterion.as_str())
            .collect();
        let expected: &[&str] = if software_too {
            &["converged", "cl-rse", "on-software"]
        } else {
            &["converged", "cl-rse"]
        };
        assert_eq!(named, expected, "{what}");
        assert!(
            against
                .invalidated
                .iter()
                .all(|c| { c.changed.iter().map(|x| x.words()).collect::<Vec<_>>() == [what] }),
            "{what}: {:?}",
            against.invalidated
        );
    }
}

#[test]
fn the_plan_is_pinned_before_the_results() {
    let mut case = Case::new("pinned");
    case.assess();
    // A threshold moved after the assessment pinned the plan.
    case.plan["criteria"][1]["rule"]["upper"] = json!(0.0001);
    case.dir.write("plan.json", &case.plan);
    let error = load(
        &case.dir.path("request.json"),
        &case.dir.path("plan.json"),
        Some(&case.dir.path("assessment.json")),
        None,
    )
    .and_then(|i| assess(&i))
    .unwrap_err();
    assert!(error.contains("pins the plan"), "{error}");

    // A plan declared after the run was made.
    case.plan["declared_on"] = json!("2026-03-02");
    assert_eq!(case.assess().counts.not_met, 1);
    case.plan["declared_on"] = json!("2026-03-05");
    let result = case.assess();
    assert_eq!(codes(claim(&result, "converged")), ["made_before_plan"]);
    assert_eq!(result.counts.met, 0);

    // A second version says what it supersedes and what was seen, and that shows on the claim.
    case.plan["version"] = json!(2);
    assert!(case.refusal().contains("supersedes"));
    case.plan["revision"] = json!({
        "supersedes_sha256": "3".repeat(64), "reason": "A wider limit.",
        "results_seen": {"kind": "seen", "evidence": ["fit"], "statement": "The fit was read."}
    });
    let result = case.assess();
    assert_eq!(codes(claim(&result, "converged")), ["seen_before_revision"]);
    assert_eq!(result.counts.met, 0);
    assert!(result.gaps.iter().any(|g| g.about == "plan revision"));
}

#[test]
fn a_use_outside_the_context_is_unsupported_and_an_unstated_one_undetermined() {
    let mut case = Case::new("uses");
    let scope = |dose: Value| {
        json!({"population": "adults", "product": "tablet A", "routes": ["extravascular"],
               "dose_amount": dose})
    };
    let dose = |lower: f64, unit: &str| json!({"lower": lower, "upper": 100.0, "unit": unit});
    let mut other_product = scope(dose(80.0, "mg"));
    other_product["product"] = json!("solution B");
    let mut unstated = scope(dose(80.0, "mg"));
    unstated.as_object_mut().unwrap().remove("population");
    for (id, scope) in [
        ("same", scope(dose(80.0, "mg"))),
        ("low-dose", scope(dose(10.0, "mg"))),
        ("grams", scope(dose(80.0, "g"))),
        ("product", other_product),
        ("unstated", unstated),
    ] {
        push(
            &mut case.assessment["candidate_uses"],
            json!({"id": id, "statement": "Another use.", "scope": scope}),
        );
    }
    let result = case.assess();
    let words: Vec<(&str, &str)> = result
        .applicability
        .iter()
        .map(|a| {
            (
                a.candidate_use.as_str(),
                a.standing.words().split(':').next().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        words,
        [
            ("same", "within the declared context"),
            ("low-dose", "unsupported"),
            ("grams", "undetermined"),
            ("product", "unsupported"),
            ("unstated", "undetermined"),
        ]
    );
    // The outcomes do not move with the uses put to the packet.
    assert_eq!(result.counts.met, 2);
}

#[test]
fn a_person_decides_only_what_the_plan_gives_a_person() {
    let mut case = Case::new("people");
    push(
        &mut case.plan["criteria"],
        criterion(
            "plausible",
            "model_estimation",
            "fit",
            json!({"kind": "human_judgement", "rule": "The estimates are plausible."}),
        ),
    );
    let result = case.assess();
    assert_eq!(claim(&result, "plausible").outcome, Outcome::Indeterminate);
    assert_eq!(codes(claim(&result, "plausible")), ["no_human_assertion"]);

    let assertion = json!({"id": "a1", "by": {"name": "A. Reviewer"}, "date": "2026-03-03",
        "text": "They are.", "criterion": "plausible", "verdict": "met"});
    case.assessment["assertions"] = json!([assertion]);
    let result = case.assess();
    let decided = claim(&result, "plausible");
    assert_eq!(decided.outcome, Outcome::Met);
    assert_eq!(decided.decided_by_assertion.as_deref(), Some("a1"));
    assert!(decided.reason.contains("human assertion"));

    // A signature holds for the claims it read and no others.
    case.assessment["sign_offs"] = json!([{"by": {"name": "A. Holder"}, "date": "2026-03-04",
        "statement": "Read.", "claims_sha256": result.claims_sha256}]);
    let signed = case.assess();
    assert!(signed.sign_offs[0].current);
    assert_eq!(signed.claims_sha256, result.claims_sha256);
    case.assessment["assertions"][0]["verdict"] = json!("not_met");
    let moved = case.assess();
    assert!(!moved.sign_offs[0].current);
    assert!(moved.gaps.iter().any(|g| g.about == "sign-off"));

    case.assessment["assertions"][0]["criterion"] = json!("converged");
    assert!(case.refusal().contains("no person can"));
}

#[test]
fn an_unbuilt_profile_an_unknown_field_and_a_single_level_model_are_refused() {
    let mut case = Case::new("refusals");
    case.request["profile"] = json!("qsp_context_of_use");
    let refusal = case.refusal();
    assert!(
        refusal.contains("`qsp_context_of_use` is not built"),
        "{refusal}"
    );
    case.request["profile"] = json!("population_pk_nlme");
    case.request["approved"] = json!(true);
    assert!(case.refusal().contains("unknown field"));
    case.request.as_object_mut().unwrap().remove("approved");
    push(
        &mut case.assessment["evidence"],
        json!({"evidence": "unplanned", "source": {"kind": "run_bundle", "path": "fit"}}),
    );
    assert!(case.refusal().contains("not in the plan"));
}

// --- the packet ---

fn built(case: &mut Case) -> PathBuf {
    let dir = case.dir.path("packet");
    build(&case.load().unwrap(), &dir).unwrap();
    dir
}

fn invalid(dir: &Path, words: &str) -> VerificationReport {
    let report = verify(dir, None).unwrap();
    assert!(!report.valid);
    assert!(
        report.errors.iter().any(|e| e.contains(words)),
        "{words}: {:?}",
        report.errors
    );
    report
}

#[test]
fn a_packet_is_deterministic_and_verifies_away_from_its_sources() {
    let mut case = Case::new("packet");
    let dir = built(&mut case);
    let again = case.dir.path("again");
    build(&case.load().unwrap(), &again).unwrap();
    let manifest = fs::read(dir.join("manifest.json")).unwrap();
    assert_eq!(manifest, fs::read(again.join("manifest.json")).unwrap());
    // The run's bytes are the packet's bytes.
    assert_eq!(
        fs::read(case.dir.path("fit/estimates.json")).unwrap(),
        fs::read(dir.join("evidence/fit/estimates.json")).unwrap()
    );
    assert!(build(&case.load().unwrap(), &dir)
        .unwrap_err()
        .contains("already exists"));

    let away = Dir::new("away");
    let moved = away.path("elsewhere");
    fs::rename(&dir, &moved).unwrap();
    fs::remove_dir_all(case.dir.path("fit")).unwrap();
    let report = verify(&moved, None).unwrap();
    assert!(report.valid, "{:?}", report.errors);
    assert!(report.recomputed);
    assert!(report.taken_as_recorded.is_empty());
    assert_eq!(report.disclosure, Some(Disclosure::Full));
    let digest = compute_sha256(&manifest);
    assert!(verify(&moved, Some(&digest)).unwrap().valid);
    assert!(!verify(&moved, Some(&"4".repeat(64))).unwrap().valid);

    let text = fs::read_to_string(moved.join("report/model-analysis-report.md")).unwrap()
        + &fs::read_to_string(moved.join("report/orientation.md")).unwrap();
    for word in ["approved", "qualified by", "compliant", "submission-ready"] {
        assert!(!text.to_lowercase().contains(word), "{word}");
    }
    assert!(text.contains("DMF number | not supplied"));
}

#[test]
fn a_changed_missing_extra_or_unsafe_file_fails() {
    let mut case = Case::new("tamper");
    let dir = built(&mut case);
    let estimates = dir.join("evidence/fit/estimates.json");
    let bytes = fs::read(&estimates).unwrap();
    let mut one = bytes.clone();
    one[bytes.len() / 2] ^= 1;
    fs::write(&estimates, one).unwrap();
    invalid(&dir, "has sha256");
    fs::remove_file(&estimates).unwrap();
    invalid(&dir, "missing file");
    fs::write(&estimates, &bytes).unwrap();
    assert!(verify(&dir, None).unwrap().valid);

    fs::write(dir.join("extra.txt"), "x").unwrap();
    invalid(&dir, "not in its manifest");
    fs::remove_file(dir.join("extra.txt")).unwrap();

    let path = dir.join("manifest.json");
    let manifest = fs::read(&path).unwrap();
    let mut value: Value = serde_json::from_slice(&manifest).unwrap();
    value["files"][0]["path"] = json!("../request.json");
    fs::write(&path, document_bytes(&value).unwrap()).unwrap();
    invalid(&dir, "unsafe path");
    fs::write(&path, &manifest).unwrap();

    #[cfg(unix)]
    {
        let outside = case.dir.path("outside.json");
        fs::write(&outside, &bytes).unwrap();
        fs::remove_file(&estimates).unwrap();
        std::os::unix::fs::symlink(&outside, &estimates).unwrap();
        invalid(&dir, "is a link");
    }
}

/// Edits a file of the packet and makes the manifest agree with it, as a careful forger would.
fn forge(dir: &Path, path: &str, edit: impl Fn(String) -> String) {
    let file = dir.join(path);
    let before = fs::read_to_string(&file).unwrap();
    let after = edit(before.clone());
    assert_ne!(before, after);
    fs::write(&file, &after).unwrap();
    let manifest = dir.join("manifest.json");
    let mut value: Value = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
    let entry = value["files"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|f| f["path"] == path)
        .unwrap();
    entry["sha256"] = json!(compute_sha256(after.as_bytes()));
    entry["size_bytes"] = json!(after.len());
    fs::write(&manifest, document_bytes(&value).unwrap()).unwrap();
}

#[test]
fn a_report_or_a_claim_that_the_evidence_does_not_give_fails() {
    let mut case = Case::new("forge");
    case.plan["criteria"][1]["rule"]["upper"] = json!(0.0001);
    let dir = built(&mut case);
    forge(&dir, "report/model-analysis-report.md", |text| {
        text.replacen("not_met", "met", 1)
    });
    invalid(&dir, "report/model-analysis-report.md");

    fs::remove_dir_all(&dir).unwrap();
    let dir = built(&mut case);
    forge(&dir, "assessment-result.json", |text| {
        text.replacen("\"outcome\": \"not_met\"", "\"outcome\": \"met\"", 1)
    });
    invalid(&dir, "the recorded claim of `cl-rse`");
}

#[test]
fn a_withheld_dataset_is_listed_and_never_silently_absent() {
    let mut case = Case::new("withheld");
    push(
        &mut case.assessment["withheld"],
        json!({"item": {"kind": "data", "id": "study"}, "reason": "Holds subject records."}),
    );
    // The same bytes under another name are withheld too.
    fs::write(case.dir.path("copy.json"), &base().events).unwrap();
    case.assessment["supporting_files"] = json!([{"id": "copy", "path": "copy.json",
        "role": "source_data", "description": "A copy of the data."}]);
    let dir = built(&mut case);
    let manifest: Value =
        serde_json::from_slice(&fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["disclosure"], "restricted");
    let held: Vec<&str> = manifest["files"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|f| f["disposition"]["status"] == "withheld")
        .map(|f| f["path"].as_str().unwrap())
        .collect();
    assert_eq!(held, ["evidence/fit/events.json", "files/copy/copy.json"]);
    assert!(held.iter().all(|path| !dir.join(path).exists()));
    assert_eq!(
        manifest["derived_from_withheld_data"],
        json!(["evidence/fit/estimates.json"])
    );
    let report = verify(&dir, None).unwrap();
    assert!(report.valid, "{:?}", report.errors);
    assert!(report.recomputed);
    assert_eq!(report.files_withheld, 2);
    assert_eq!(report.taken_as_recorded, ["data study"]);
    let text = fs::read_to_string(dir.join("report/orientation.md")).unwrap();
    assert!(text.contains("restricted export") && text.contains("Holds subject records."));

    // It cannot be passed off as a full one.
    forge_disclosure(&dir);
    invalid(&dir, "disclosure");
}

fn forge_disclosure(dir: &Path) {
    let path = dir.join("manifest.json");
    let mut value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    value["disclosure"] = json!("full");
    fs::write(&path, document_bytes(&value).unwrap()).unwrap();
}

#[test]
fn withheld_evidence_keeps_its_claims_and_says_they_were_not_read_again() {
    let mut case = Case::new("withheld-evidence");
    push(
        &mut case.assessment["withheld"],
        json!({"item": {"kind": "evidence", "id": "fit"}, "reason": "Confidential."}),
    );
    let dir = built(&mut case);
    assert!(!dir.join("evidence").exists());
    let report = verify(&dir, None).unwrap();
    assert!(report.valid, "{:?}", report.errors);
    assert_eq!(report.taken_as_recorded, ["evidence fit", "data study"]);
    assert_eq!(report.disclosure, Some(Disclosure::Restricted));
}

/// Every optional part of the three documents at once: each is printed as whose word it is, and
/// the packet that holds them verifies away from its sources.
#[test]
fn a_full_packet_says_whose_word_each_part_is() {
    let mut case = Case::new("full");
    let party = |name: &str| json!({"name": name, "role": "statistician"});
    let study = format!("{FIXTURES}/../../mie_bioequivalence/fixtures/study_n24_rich.events.json");
    let crossover = fs::read(study).unwrap();
    fs::write(case.dir.path("crossover.json"), &crossover).unwrap();
    fs::write(case.dir.path("notes.txt"), "how it was run").unwrap();

    case.request["holder"] = party("H. Holder");
    case.request["cited_material"] = json!([{"id": "guide", "citation": "A guide, 2025.",
        "supplied_by": party("C. Citer"), "date": "2026-02-01"}]);
    case.request["holder_statements"] = json!([{"operation": "letter_of_intent",
        "statement": "Sent by the holder.", "supplied_by": party("H. Holder"),
        "date": "2026-02-02"}]);
    push(
        &mut case.request["subject"]["data"],
        json!({"id": "crossover", "role": "external_validation",
               "sha256": compute_sha256(&crossover)}),
    );
    // The crossover holds SEQ from 0 to 1, and no dataset holds an age.
    case.request["context_of_use"]["scope"]["covariates"] = json!([
        {"covariate": "SEQ", "range": {"lower": 0.0, "upper": 1.0, "unit": "1"}},
        {"covariate": "AGE", "range": {"lower": 18.0, "upper": 60.0, "unit": "y"}}
    ]);
    case.plan["declared_by"] = party("P. Planner");
    case.plan["evidence"][0]["command"] = json!("mantra fit model events");
    push(
        &mut case.plan["criteria"],
        criterion(
            "plausible",
            "model_estimation",
            "fit",
            json!({"kind": "human_judgement", "rule": "The estimates are plausible."}),
        ),
    );
    case.add(
        "literature",
        "external_validation",
        Some(json!({"kind": "reference", "citation": "A paper, 2024.",
                    "supplied_by": party("C. Citer")})),
        converged_rule(),
    );
    case.assessment["datasets"] = json!([{"data": "crossover", "path": "crossover.json"}]);
    case.assessment["supporting_files"] = json!([{"id": "notes", "path": "notes.txt",
        "role": "protocol", "description": "How the runs were made."}]);
    case.assessment["withheld"] = json!([{"item": {"kind": "supporting_file", "id": "notes"},
        "reason": "Names a site."}]);
    case.assessment["assertions"] = json!([
        {"id": "a1", "by": party("A. Reviewer"), "date": "2026-03-03", "text": "Not sure.",
         "criterion": "plausible", "verdict": "indeterminate"},
        {"id": "a2", "by": party("B. Reviewer"), "date": "2026-03-03", "text": "A remark."}
    ]);
    case.assessment["candidate_uses"] = json!([{"id": "infusion", "statement": "An infusion.",
        "scope": {"routes": ["iv"], "covariates": [
            {"covariate": "SEQ", "range": {"lower": 0.0, "upper": 2.0, "unit": "1"}}]}}]);
    let first = case.assess();
    assert_eq!(
        claim(&first, "plausible").reason,
        "A. Reviewer judged it indeterminate (human assertion `a1`)"
    );
    assert_eq!(
        codes(claim(&first, "on-literature")),
        ["reference_without_payload"]
    );
    let support = |name: &str| {
        let found = first.context_support.iter().find(|d| d.dimension == name);
        serde_json::to_value(found.unwrap()).unwrap()["fit"].clone()
    };
    assert_eq!(support("covariate SEQ"), "within");
    assert_eq!(support("covariate AGE"), "undetermined");
    let outside: Vec<&str> = first.applicability[0]
        .dimensions
        .iter()
        .filter(|d| serde_json::to_value(d).unwrap()["fit"] == "outside")
        .map(|d| d.dimension.as_str())
        .collect();
    assert_eq!(outside, ["route", "covariate SEQ"]);
    case.assessment["sign_offs"] = json!([
        {"by": party("S. Signer"), "date": "2026-03-04", "statement": "Read.",
         "claims_sha256": first.claims_sha256},
        {"by": party("S. Signer"), "date": "2026-03-02", "statement": "Read before.",
         "claims_sha256": "5".repeat(64)}
    ]);

    let dir = built(&mut case);
    let text = fs::read_to_string(dir.join("report/model-analysis-report.md")).unwrap()
        + &fs::read_to_string(dir.join("report/orientation.md")).unwrap();
    for words in [
        "H. Holder (statistician)",
        "Sent by the holder.",
        "by P. Planner (statistician)",
        "cited by C. Citer (statistician): A paper, 2024.",
        "A. Reviewer (statistician)",
        "no: it signed other claims",
        "covariate AGE",
        "An infusion.",
        "withheld file notes",
    ] {
        assert!(text.contains(words), "{words}");
    }
    assert!(!dir.join("files/notes/notes.txt").exists());
    assert!(dir.join("data/crossover.events.json").exists());
    let away = Dir::new("full-away");
    let moved = away.path("packet");
    fs::rename(&dir, &moved).unwrap();
    let report = verify(&moved, None).unwrap();
    assert!(report.valid && report.recomputed, "{:?}", report.errors);
    assert_eq!(report.disclosure, Some(Disclosure::Restricted));
    // A withheld file put back is not the packet that was built.
    fs::create_dir_all(moved.join("files/notes")).unwrap();
    fs::write(moved.join("files/notes/notes.txt"), "how it was run").unwrap();
    invalid(&moved, "listed as withheld and is in the packet");

    // A dataset under a pinned name with other bytes is refused.
    fs::write(case.dir.path("crossover.json"), &base().events).unwrap();
    assert!(case.refusal().contains("is not the pinned one"));
}

#[test]
fn a_revised_packet_names_what_it_replaces_and_carries_both_files() {
    let mut case = Case::new("revised");
    push(
        &mut case.plan["criteria"],
        criterion("dropped", "model_estimation", "fit", converged_rule()),
    );
    case.assess();
    let first_plan = fs::read(case.dir.path("plan.json")).unwrap();
    fs::write(case.dir.path("plan-1.json"), &first_plan).unwrap();
    let completed = mantra_mmf::assess::completed(&case.load().unwrap()).unwrap();
    let earlier = case
        .dir
        .write("earlier.json", &serde_json::to_value(&completed).unwrap());

    case.plan["criteria"].as_array_mut().unwrap().pop();
    case.plan["criteria"][1]["rule"]["upper"] = json!(500.0);
    case.plan["version"] = json!(2);
    case.plan["revision"] = json!({"supersedes_sha256": compute_sha256(&first_plan),
        "reason": "A narrower limit.", "results_seen": {"kind": "none"}});
    let pinned = json!({"path": "plan-1.json", "sha256": compute_sha256(&first_plan)});
    case.assessment["superseded_plan"] = pinned.clone();
    case.assessment["previous"] = json!({"path": "earlier.json", "sha256": earlier});
    let result = case.assess();
    let against = result.against_previous.as_ref().unwrap();
    let moved: Vec<(&str, Vec<&str>)> = against
        .invalidated
        .iter()
        .map(|c| {
            let words = c.changed.iter().map(|x| x.words()).collect();
            (c.criterion.as_str(), words)
        })
        .collect();
    assert_eq!(
        moved,
        [
            ("cl-rse", vec!["criterion or threshold"]),
            ("dropped", vec!["criterion removed"])
        ]
    );
    assert_eq!(against.unchanged, ["converged"]);

    let dir = built(&mut case);
    let report = verify(&dir, None).unwrap();
    assert!(report.valid && report.recomputed, "{:?}", report.errors);
    let text = fs::read_to_string(dir.join("report/model-analysis-report.md")).unwrap();
    assert!(text.contains("no result had been seen when it was written"));
    assert!(text.contains("| dropped | met | criterion removed |"));

    // Neither file can be another one.
    case.assessment["previous"]["sha256"] = json!("6".repeat(64));
    assert!(case.refusal().contains("not the 6666"));
    case.assessment.as_object_mut().unwrap().remove("previous");
    case.dir.write("plan-1.json", &json!({"other": true}));
    assert!(case.refusal().contains("the revision supersedes"));
    case.assessment["superseded_plan"] = pinned;
    case.plan["version"] = json!(1);
    case.plan.as_object_mut().unwrap().remove("revision");
    assert!(case.refusal().contains("the plan revises none"));
}

#[test]
fn a_measure_the_evidence_lacks_leaves_its_criterion_open() {
    let mut case = Case::new("measures");
    case.dir
        .write("report.json", &json!({"share": 0.9, "n": 4, "name": "x"}));
    let range = |measure: Value| json!({"kind": "range", "lower": 0.0, "measure": measure});
    let on_fit =
        |id: &str, measure: Value| criterion(id, "model_estimation", "fit", range(measure));
    let shrinkage = base().estimates["diagnostics"]["eta_shrinkage"][0].clone();
    let effect = shrinkage["name"].as_str().unwrap();
    for one in [
        on_fit(
            "shrinkage",
            json!({"quantity": "eta_shrinkage_percent", "effect": effect}),
        ),
        on_fit(
            "no-effect",
            json!({"quantity": "eta_shrinkage_percent", "effect": "ETA_X"}),
        ),
        on_fit(
            "no-parameter",
            json!({"quantity": "parameter_estimate", "parameter": "Q"}),
        ),
        on_fit("flagged", json!({"quantity": "flagged_block_fraction"})),
        on_fit(
            "simulated",
            json!({"quantity": "failed_simulation_fraction"}),
        ),
    ] {
        push(&mut case.plan["criteria"], one);
    }
    let mut value = range(json!({"quantity": "reported_value", "pointer": "/share",
                                 "denominator": "/n"}));
    value["minimum_denominator"] = json!(5);
    case.add(
        "report",
        "software_verification",
        document_source("report.json"),
        value,
    );
    let mut bare = range(json!({"quantity": "reported_value", "pointer": "/share"}));
    bare["minimum_denominator"] = json!(1);
    let on_report = |id: &str, rule: Value| criterion(id, "software_verification", "report", rule);
    for one in [
        on_report("bare", bare),
        on_report(
            "words",
            range(json!({"quantity": "reported_value", "pointer": "/name"})),
        ),
        on_report(
            "no-count",
            range(json!({"quantity": "reported_value", "pointer": "/share",
                                           "denominator": "/share"})),
        ),
        on_report("state", converged_rule()),
    ] {
        push(&mut case.plan["criteria"], one);
    }
    let result = case.assess();
    let found = claim(&result, "shrinkage").observed.as_ref().unwrap().value;
    assert_eq!(Some(found), shrinkage["sd_shrinkage_percent"].as_f64());
    for (id, words) in [
        ("no-effect", "no shrinkage of `ETA_X`"),
        ("no-parameter", "no parameter `Q`"),
        ("flagged", "no conditional-Hessian audit"),
        ("simulated", "no simulation"),
        ("on-report", "over 4 units, and the rule needs 5"),
        ("bare", "states no denominator"),
        ("words", "no number at `/name`"),
        ("no-count", "no count at `/share`"),
        ("state", "no marginal fit"),
    ] {
        let claim = claim(&result, id);
        assert_eq!(claim.outcome, Outcome::Indeterminate, "{id}: {claim:?}");
        assert!(claim.reason.contains(words), "{id}: {}", claim.reason);
    }
}

/// One edit to a whole set of documents, and the words that refuse it.
fn refuse(name: &str, document: &str, cases: Vec<(&str, Value, &str)>) {
    for (i, (pointer, value, words)) in cases.into_iter().enumerate() {
        let mut case = Case::new(&format!("{name}-{i}"));
        let target = match document {
            "request" => &mut case.request,
            "plan" => &mut case.plan,
            _ => &mut case.assessment,
        };
        let (parent, key) = pointer.rsplit_once('/').unwrap();
        let parent = target.pointer_mut(parent).unwrap();
        match parent.as_array_mut() {
            Some(list) => list.push(value),
            None => parent[key] = value,
        }
        let error = case.refusal();
        assert!(error.contains(words), "{pointer}: {error}");
    }
}

#[test]
fn a_request_that_does_not_hold_together_is_refused_by_name() {
    let by = json!({"name": "A"});
    let cited = |date: &str| json!([{"id": "c", "citation": "x", "supplied_by": by, "date": date}]);
    let stated = json!({"operation": "submission", "statement": "x", "supplied_by": by,
                        "date": "2026-01-01"});
    refuse(
        "request",
        "request",
        vec![
            ("/schema_version", json!("v0"), "schema version `v0`"),
            ("/request_id", json!("a b"), "is not made of ASCII letters"),
            ("/question", json!(" "), "question is empty"),
            ("/holder", json!({"name": ""}), "the holder's name is empty"),
            (
                "/context_of_use/scope/dose_amount/lower",
                json!(200.0),
                "not a finite interval: 200 to 150",
            ),
            (
                "/subject/models/0/role",
                json!("simulation_truth"),
                "role `assessed`, not 0",
            ),
            (
                "/subject/data/0/role",
                json!("simulated"),
                "names its development data",
            ),
            (
                "/subject/models/0/semantic_hash",
                json!("xyz"),
                "model `final`",
            ),
            // 2100 is no leap year, 2000 was.
            (
                "/cited_material",
                cited("2100-02-29"),
                "is not a YYYY-MM-DD date",
            ),
            (
                "/cited_material",
                cited("2026-04-31"),
                "is not a YYYY-MM-DD date",
            ),
            (
                "/holder_statements",
                json!([stated, stated]),
                "submission is stated twice",
            ),
        ],
    );
    let mut case = Case::new("leap");
    case.request["cited_material"] = cited("2000-02-29");
    // A framework names no product model, and a use of it says what that leaves open.
    case.request["mmf_type"] = json!("framework");
    case.assessment["candidate_uses"] = json!([{"id": "u", "statement": "A use.",
        "scope": {"population": "adults"}}]);
    let result = case.assess();
    assert!(result.applicability[0]
        .message
        .contains("a product model built with it needs its own assessment"));
    assert!(result.gaps.iter().any(|g| g.about == "product models"));
}

#[test]
fn a_plan_that_does_not_hold_together_is_refused_by_name() {
    let range = |lower: Value, upper: Value| {
        json!({"kind": "range", "lower": lower, "upper": upper,
               "measure": {"quantity": "failed_subject_fraction"}})
    };
    let accepts = |code: &str, why: &str| json!([{"finding": code, "rationale": why}]);
    refuse(
        "plan",
        "plan",
        vec![
            ("/schema_version", json!("v0"), "schema version `v0`"),
            (
                "/declared_on",
                json!("2026-13-01"),
                "is not a YYYY-MM-DD date",
            ),
            (
                "/declared_by",
                json!({"name": " "}),
                "declared_by's name is empty",
            ),
            ("/version", json!(0), "versions start at 1"),
            (
                "/revision",
                json!({"supersedes_sha256": "3".repeat(64), "reason": "r",
                       "results_seen": {"kind": "none"}}),
                "version 1 supersedes no plan",
            ),
            ("/criteria", json!([]), "at least one criterion"),
            (
                "/evidence/0/reads",
                json!(["later"]),
                "not planned before it",
            ),
            (
                "/criteria/0/evidence",
                json!("other"),
                "`other` is not planned",
            ),
            (
                "/criteria/0/class",
                json!("applicability"),
                "is planned as model_estimation evidence",
            ),
            (
                "/criteria/0/context",
                json!("children"),
                "applies to context `children`",
            ),
            (
                "/criteria/0/rule",
                range(Value::Null, Value::Null),
                "a lower or an upper bound",
            ),
            (
                "/criteria/0/rule",
                range(json!(2.0), json!(1.0)),
                "is above the upper",
            ),
            (
                "/criteria/0/accepts",
                accepts("other_model", "why"),
                "cannot be accepted",
            ),
            (
                "/criteria/0/accepts",
                accepts("too_few_units", ""),
                "rationale is empty",
            ),
        ],
    );
}

#[test]
fn an_assessment_that_does_not_hold_together_is_refused_by_name() {
    let assertion = |criterion: Value, verdict: Value| {
        json!([{"id": "a", "by": {"name": "A"}, "date": "2026-03-03", "text": "t",
                "criterion": criterion, "verdict": verdict}])
    };
    let held = |id: &str| json!({"item": {"kind": "supporting_file", "id": id}, "reason": "r"});
    let fit = json!({"item": {"kind": "evidence", "id": "fit"}, "reason": "r"});
    refuse(
        "assessment",
        "assessment",
        vec![
            ("/schema_version", json!("v0"), "schema version `v0`"),
            (
                "/assertions",
                assertion(Value::Null, json!("met")),
                "a verdict on no criterion",
            ),
            (
                "/assertions",
                assertion(json!("none"), Value::Null),
                "names no criterion `none`",
            ),
            (
                "/withheld",
                json!([held("none")]),
                "the packet has no such item",
            ),
            ("/withheld", json!([fit, fit]), "withheld twice"),
            (
                "/datasets",
                json!([{"data": "other", "path": "fit/events.json"}]),
                "pins no data `other`",
            ),
            (
                "/sign_offs",
                json!([{"by": {"name": "A"}, "date": "2026-03-04", "statement": "s",
                        "claims_sha256": "short"}]),
                "claims_sha256",
            ),
            (
                "/supporting_files",
                json!([{"id": "f", "path": "absent.txt", "role": "other", "description": "d"}]),
                "supporting file `f`",
            ),
        ],
    );
    // Two people deciding one criterion decide nothing.
    let mut case = Case::new("two-people");
    push(
        &mut case.plan["criteria"],
        criterion(
            "plausible",
            "model_estimation",
            "fit",
            json!({"kind": "human_judgement", "rule": "They are plausible."}),
        ),
    );
    let one = |id: &str| {
        json!({"id": id, "by": {"name": id}, "date": "2026-03-03", "text": "t",
               "criterion": "plausible", "verdict": "met"})
    };
    case.assessment["assertions"] = json!([one("a"), one("b")]);
    let result = case.assess();
    let open = claim(&result, "plausible");
    assert_eq!(open.outcome, Outcome::Indeterminate);
    assert!(open.reason.contains("2 assertions decide it"));
}
