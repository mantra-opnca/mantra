//! Issue #328: `mantra mmf` on real runs, from bundles and from a project's attempts. A ref is a
//! name and pins nothing, so moving one changes no claim and naming one is refused; a run the
//! store holds is the same evidence as its bundle.

use mantra_api::jobs::JobState;
use mantra_api::project::manifests::{AttemptJob, JobsRootKind};
use mantra_api::project::Store;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn json_of(args: &[&str]) -> Value {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn s(path: &Path) -> String {
    path.display().to_string()
}

fn write(path: &Path, value: &Value) -> String {
    let bytes = serde_json::to_vec_pretty(value).unwrap();
    fs::write(path, &bytes).unwrap();
    mantra_api::interop::bundle::compute_sha256(&bytes)
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

struct Packet {
    dir: PathBuf,
    assessment: Value,
}

impl Drop for Packet {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

impl Packet {
    /// A fit bundle, a request that pins what it records, and a plan with one criterion on it.
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mantra-mmf-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let fit = mantra(&["fit", MODEL, EVENTS, "--bundle", &s(&dir.join("fit"))]);
        assert!(fit.status.success());
        let manifest = read(&dir.join("fit/manifest.json"));
        let request = write(
            &dir.join("request.json"),
            &json!({
                "schema_version": "mantra.mmf-request/v1alpha1",
                "request_id": "cli", "title": "A synthetic drug",
                "profile": "population_pk_nlme", "mmf_type": "product_model",
                "question": "What exposure?", "intended_decision": "None.",
                "scientific_rationale": "One compartment.",
                "context_of_use": {"id": "adults", "statement": "Adults.", "scope": {}},
                "model_influence": {"level": "low", "rationale": "A test."},
                "decision_consequence": {"level": "low", "rationale": "A test."},
                "subject": {
                    "models": [{"id": "final", "role": "assessed",
                                "semantic_hash": manifest["model"]["semantic_hash"]}],
                    "data": [{"id": "study", "role": "development",
                              "sha256": manifest["events"]["sha256"]}],
                    "objective": "LaplaceContinuous",
                    "engine_version": manifest["engine_version"]
                }
            }),
        );
        let plan = write(
            &dir.join("plan.json"),
            &json!({
                "schema_version": "mantra.mmf-evidence-plan/v1alpha1",
                "plan_id": "plan", "version": 1, "declared_on": "2026-01-01",
                "request_sha256": request,
                "evidence": [{"id": "fit", "class": "model_estimation", "method": "Fit."}],
                "criteria": [{
                    "id": "converged", "class": "model_estimation", "context": "adults",
                    "statement": "The fit converged.", "rationale": "Needed.",
                    "evidence": "fit", "rule": {"kind": "state", "state": "converged"}
                }]
            }),
        );
        let assessment = json!({
            "schema_version": "mantra.mmf-assessment/v1alpha1",
            "assessment_id": "one", "assessed_on": "2026-01-02", "plan_sha256": plan,
            "evidence": [{"evidence": "fit", "source": {"kind": "run_bundle", "path": "fit"}}]
        });
        write(&dir.join("assessment.json"), &assessment);
        Self { dir, assessment }
    }

    fn path(&self, name: &str) -> String {
        s(&self.dir.join(name))
    }

    fn use_attempt(&mut self, id: &str) {
        self.assessment["evidence"][0]["source"] =
            json!({"kind": "project_attempt", "attempt_id": id});
        write(&self.dir.join("assessment.json"), &self.assessment);
    }

    fn check(&self, extra: &[&str]) -> Output {
        let (r, p, a) = (
            self.path("request.json"),
            self.path("plan.json"),
            self.path("assessment.json"),
        );
        let mut args = vec!["mmf", "check", &r, &p, &a];
        args.extend(extra);
        mantra(&args)
    }
}

#[test]
fn check_build_and_verify_a_bundle() {
    let packet = Packet::new("bundle");
    let (request, plan, assessment, out) = (
        packet.path("request.json"),
        packet.path("plan.json"),
        packet.path("assessment.json"),
        packet.path("packet"),
    );
    let checked = json_of(&["mmf", "check", &request, &plan, &assessment]);
    assert_eq!(checked["result"]["counts"]["met"], 1);
    let nothing = json_of(&["mmf", "check", &request, &plan]);
    assert_eq!(nothing["result"]["criteria"][0]["outcome"], "not_run");

    let manifest = json_of(&[
        "mmf",
        "build",
        &request,
        &plan,
        &assessment,
        "--output-dir",
        &out,
    ]);
    assert_eq!(
        manifest["claims_sha256"], checked["result"]["claims_sha256"],
        "a sign-off can be written from `check`"
    );
    assert_eq!(manifest["disclosure"], "full");
    let report = json_of(&["mmf", "verify", &out]);
    assert_eq!(
        (&report["valid"], &report["recomputed"]),
        (&json!(true), &json!(true))
    );

    fs::write(Path::new(&out).join("extra"), "x").unwrap();
    let output = mantra(&["mmf", "verify", &out]);
    assert_eq!(output.status.code(), Some(1));
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["valid"], false);

    let again = mantra(&[
        "mmf",
        "build",
        &request,
        &plan,
        &assessment,
        "--output-dir",
        &out,
    ]);
    assert!(!again.status.success());
    assert!(String::from_utf8_lossy(&again.stderr).contains("already exists"));
}

/// The predictive check names its events, its fit and its simulation as the commands write them, and
/// the ledger traces all three. Without the simulation in the ledger it decides nothing.
#[test]
fn a_predictive_check_is_traced_to_its_runs() {
    let mut packet = Packet::new("chain");
    let (fit, simulation, vpc, request) = (
        packet.path("fit"),
        packet.path("simulation"),
        packet.path("vpc.json"),
        packet.path("vpc-request.json"),
    );
    let done = mantra(&[
        "simulate",
        MODEL,
        EVENTS,
        "--fit",
        &fit,
        "--replicates",
        "20",
        "--seed",
        "1",
        "--bundle",
        &simulation,
    ]);
    assert!(done.status.success());
    write(
        Path::new(&request),
        &json!({
            "schema_version": "mantra.vpc-request/v1alpha1", "x": {"kind": "time"},
            "binning": {"kind": "distinct_x", "maximum": 40}, "quantiles": [0.5],
            "quantile_type": "type7", "interval": 0.9, "correction": {"kind": "none"},
            "minimum_records": 1, "design_assumptions": "As recorded.",
            "failure_policy": "keep_in_denominator"
        }),
    );
    let done = mantra(&[
        "vpc",
        MODEL,
        EVENTS,
        "--fit",
        &fit,
        "--simulation",
        &simulation,
        "--request",
        &request,
        "--output",
        &vpc,
    ]);
    assert!(
        done.status.success(),
        "{}",
        String::from_utf8_lossy(&done.stderr)
    );

    let mut plan = read(&packet.dir.join("plan.json"));
    for (id, quantity) in [
        ("simulation", "failed_simulation_fraction"),
        ("vpc", "vpc_quantiles_outside_interval"),
    ] {
        plan["evidence"].as_array_mut().unwrap().push(json!({
            "id": id, "class": "predictive_validation", "method": "As planned."}));
        plan["criteria"].as_array_mut().unwrap().push(json!({
            "id": id, "class": "predictive_validation", "context": "adults",
            "statement": "A limit.", "rationale": "Declared.", "evidence": id,
            "rule": {"kind": "range", "upper": 1.0, "measure": {"quantity": quantity}},
            "accepts": [{"finding": "provenance_not_recorded", "rationale": "Its runs record it."}]
        }));
    }
    packet.assessment["plan_sha256"] = json!(write(&packet.dir.join("plan.json"), &plan));
    let evidence = packet.assessment["evidence"].as_array_mut().unwrap();
    evidence.push(json!({"evidence": "vpc", "source": {"kind": "document", "path": "vpc.json"}}));
    write(&packet.dir.join("assessment.json"), &packet.assessment);
    let outcome = |value: &Value, id: &str| {
        let criteria = value["result"]["criteria"].as_array().unwrap();
        let claim = criteria.iter().find(|c| c["criterion"] == id).unwrap();
        (claim["outcome"].clone(), claim["findings"].to_string())
    };
    let without: Value = serde_json::from_slice(&packet.check(&[]).stdout).unwrap();
    let (vpc_outcome, findings) = outcome(&without, "vpc");
    assert_eq!(vpc_outcome, "indeterminate");
    assert!(findings.contains("upstream_not_in_ledger"), "{findings}");

    packet.assessment["evidence"].as_array_mut().unwrap().push(
        json!({"evidence": "simulation", "source": {"kind": "run_bundle", "path": "simulation"}}),
    );
    write(&packet.dir.join("assessment.json"), &packet.assessment);
    let with: Value = serde_json::from_slice(&packet.check(&[]).stdout).unwrap();
    for id in ["simulation", "vpc"] {
        let (outcome, findings) = outcome(&with, id);
        assert_eq!(outcome, "met", "{id}: {findings}");
    }
}

#[test]
fn a_project_attempt_is_pinned_by_id_and_a_ref_moves_nothing() {
    let mut packet = Packet::new("project");
    let project = packet.path("project");
    json_of(&["project", "init", &project, "--name", "mmf"]);
    let recorded = json_of(&[
        "project",
        "record-attempt",
        "--project",
        &project,
        "--bundle",
        &packet.path("fit"),
    ]);
    let id = recorded
        .pointer("/attempt/attempt_id")
        .or_else(|| recorded.get("attempt_id"))
        .and_then(Value::as_str)
        .unwrap()
        .to_string();
    json_of(&[
        "project",
        "set-ref",
        "--project",
        &project,
        "candidate",
        &id,
    ]);

    packet.use_attempt("candidate");
    let refused = packet.check(&["--project", &project]);
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("a ref is not pinned evidence"));

    packet.use_attempt(&id);
    let refused = packet.check(&[]);
    assert!(String::from_utf8_lossy(&refused.stderr).contains("--project"));
    let first = packet.check(&["--project", &project]);
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let value: Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(value["result"]["counts"]["met"], 1);
    json_of(&["project", "set-ref", "--project", &project, "final", &id]);
    mantra(&["project", "remove-ref", "--project", &project, "candidate"]);
    let second = packet.check(&["--project", &project]);
    assert_eq!(
        first.stdout, second.stdout,
        "an alias is no input of a claim"
    );

    let out = packet.path("packet");
    json_of(&[
        "mmf",
        "build",
        &packet.path("request.json"),
        &packet.path("plan.json"),
        &packet.path("assessment.json"),
        "--project",
        &project,
        "--output-dir",
        &out,
    ]);
    // The store's bytes are the bundle's, and the packet needs no project to verify.
    assert_eq!(
        fs::read(packet.dir.join("fit/estimates.json")).unwrap(),
        fs::read(packet.dir.join("packet/evidence/fit/estimates.json")).unwrap()
    );
    fs::remove_dir_all(&project).unwrap();
    assert_eq!(json_of(&["mmf", "verify", &out])["valid"], true);
}

/// An attempt that ended with no run is evidence of a failure, not an absence.
#[test]
fn a_failed_attempt_is_shown_as_one() {
    let mut packet = Packet::new("failed");
    let project = packet.path("project");
    json_of(&["project", "init", &project, "--name", "mmf"]);
    json_of(&[
        "project",
        "record-attempt",
        "--project",
        &project,
        "--bundle",
        &packet.path("fit"),
    ]);
    let store = Store::open(Path::new(&project)).unwrap();
    let ids = store
        .list_ids(mantra_api::project::layout::ATTEMPTS_DIR)
        .unwrap();
    let mut attempt = store.attempt(&ids[0]).unwrap();
    let id = "fit-20260101-090100-0a0a";
    attempt.attempt_id = id.into();
    attempt.job = Some(AttemptJob {
        job_id: id.into(),
        jobs_root: JobsRootKind::Project,
    });
    attempt.execution.state = JobState::Failed;
    attempt.execution.started_at = Some("2026-01-01T09:01:00Z".into());
    attempt.execution.ended_at = Some("2026-01-01T09:02:00Z".into());
    attempt.scientific_status = None;
    attempt.run_id = None;
    attempt.failure = Some("the solver gave up".into());
    store.record_attempt(&attempt).unwrap();

    packet.use_attempt(id);
    let output = packet.check(&["--project", &project]);
    let value: Value = serde_json::from_slice(&output.stdout).unwrap();
    let claim = &value["result"]["criteria"][0];
    assert_eq!(claim["outcome"], "indeterminate");
    assert_eq!(claim["findings"][0]["code"], "run_failed");
    let message = claim["findings"][0]["message"].as_str().unwrap();
    assert!(message.contains("the solver gave up"), "{message}");
}

/// The documents are registered contracts: shown, and checked by their own rules.
#[test]
fn the_documents_are_checked_by_their_own_rules() {
    let packet = Packet::new("documents");
    let mut request = read(&packet.dir.join("request.json"));
    request["profile"] = json!("physiologically_based_pk");
    write(&packet.dir.join("request.json"), &request);
    let output = mantra(&["document", "check", "--file", &packet.path("request.json")]);
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(text.contains("is not built"), "{text}");
}
