//! Population priors on the command line (issue #202): `prior check`, `prior predictive`, and a
//! fit that reads `--population-prior`, records it and bundles the document.

use serde_json::Value;
use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const MODEL: &str = "fixtures/one_compartment_oral.model.json";
const EVENTS: &str = "fixtures/one_compartment_oral.events.json";
const PRIOR: &str = "fixtures/population_prior/one_compartment_oral.prior.json";

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn stdout_json(output: &Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn prior_check_reports_each_factor_and_the_nwpri_reading() {
    let report = stdout_json(&mantra(&["prior", "check", MODEL, "--request", PRIOR]));
    assert_eq!(
        report["schema_version"],
        "mantra.population-prior-check/v1alpha1"
    );
    let factors = report["factors"].as_array().unwrap();
    assert_eq!(factors.len(), 4);
    assert_eq!(
        factors[0]["details"]["dispersion"],
        "historical_se_as_prior_sd"
    );
    // nwpri: Psi = df * omega_p, so E[Omega^-1]^-1 is the declared matrix and the mode is not.
    let summaries = &factors[2]["details"]["summaries"];
    let declared = 0.09;
    let inverse_mean_precision = summaries["inverse_mean_precision"][0][0].as_f64().unwrap();
    assert!((inverse_mean_precision - declared).abs() < 1e-12);
    let mode = summaries["mode"][0][0].as_f64().unwrap();
    assert!((mode - declared * 20.0 / 24.0).abs() < 1e-12, "{mode}");
}

#[test]
fn a_fit_with_a_population_prior_records_and_bundles_it() {
    let bundle = std::env::temp_dir().join(format!("mantra-prior-bundle-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&bundle);
    let output = bundle.with_extension("json");
    let run = mantra(&[
        "fit",
        MODEL,
        EVENTS,
        "--population-prior",
        PRIOR,
        "--bundle",
        bundle.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let fit: Value = serde_json::from_slice(&std::fs::read(&output).unwrap()).unwrap();
    let _ = std::fs::remove_file(&output);
    let record = &fit["population_prior"];
    assert_eq!(record["objective"], "map(LaplaceContinuous)");
    assert_eq!(record["components"]["total"], fit["objective"]);
    assert!(fit["uncertainty"]["posterior_local"].is_object());
    // The information share (docs/population-priors.md section 6) is reported beside it, on this
    // data set's subjects, with I_D named as the likelihood block names it.
    let share = &fit["uncertainty"]["posterior_local"]["information_share"];
    assert!(share["subjects"].as_u64().unwrap() > 0, "{share}");
    assert_eq!(
        share["likelihood_metric"],
        fit["uncertainty"]["coordinate_matrix_summary"]["method"]
    );
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(bundle.join("manifest.json")).unwrap()).unwrap();
    assert!(manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .any(|a| a["kind"] == "population_prior"));
    let _ = std::fs::remove_dir_all(&bundle);
    // Draws are calibrated for a likelihood and refused under a prior, before the fit runs
    // (issue #323): the refusal is the pre-fit check's.
    let refused = mantra(&[
        "fit",
        MODEL,
        EVENTS,
        "--population-prior",
        PRIOR,
        "--uncertainty-draws",
        "10",
    ]);
    assert!(!refused.status.success());
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(stderr.contains("maximum a posteriori"), "{stderr}");
    assert!(
        stderr.contains("the fit's parameter uncertainty"),
        "{stderr}"
    );
}

#[test]
fn prior_predictive_draws_and_simulates() {
    let report = stdout_json(&mantra(&[
        "prior",
        "predictive",
        MODEL,
        EVENTS,
        "--request",
        PRIOR,
        "--replicates",
        "3",
    ]));
    assert_eq!(report["draws"], 3);
    assert_eq!(report["draw_coordinates"].as_array().unwrap().len(), 3);
    assert_eq!(report["coordinate_labels"].as_array().unwrap().len(), 10);
}

#[test]
fn a_prior_from_a_bundle_is_checked_recorded_and_refused_on_its_own_data() {
    let out =
        std::env::temp_dir().join(format!("mantra-prior-from-fit-{}.json", std::process::id()));
    let made = mantra(&[
        "prior",
        "from-fit",
        "validation/run-bundle/golden_bundle",
        "--model",
        MODEL,
        "--map",
        "CL=CL",
        "--map",
        "V=V",
        "--omega",
        "ETA_CL,ETA_V,ETA_KA=ETA_CL,ETA_V,ETA_KA",
        "--omega-df",
        "30",
        "--transport",
        "chart",
        "--data-overlap",
        "none",
        "--output",
        out.to_str().unwrap(),
    ]);
    assert!(
        made.status.success(),
        "{}",
        String::from_utf8_lossy(&made.stderr)
    );
    let document: Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    let provenance = &document["provenance"];
    assert_eq!(provenance["transport"], "chart");
    assert_eq!(provenance["covariance_units"][0]["df"], 30.0);
    assert_eq!(
        provenance["covariance_units"][0]["karlsson_reference_df"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    // The bundle's own events: the data would be counted twice.
    let reuse = mantra(&[
        "fit",
        MODEL,
        "validation/run-bundle/golden_bundle/events.json",
        "--population-prior",
        out.to_str().unwrap(),
    ]);
    assert!(!reuse.status.success());
    assert!(String::from_utf8_lossy(&reuse.stderr).contains("counted twice"));
    // The same check guards a discrimination of those observed events (issue #383): it is the
    // library's one check, so the two commands refuse alike.
    let request = std::env::temp_dir().join(format!(
        "mantra-prior-discriminate-{}.json",
        std::process::id()
    ));
    let fit = serde_json::json!({"population_prior": document});
    std::fs::write(
        &request,
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "mantra.model-discrimination-request/v1alpha1",
            "models": {"a": {"label": "a", "fit": fit}, "b": {"label": "b", "fit": fit}},
            "statistic": {"kind": "map_objective_difference"},
            "decision": {"reject_a_above": {"provider": "never"},
                         "reject_b_below": {"provider": "never"}},
        }))
        .unwrap(),
    )
    .unwrap();
    let reuse = mantra(&[
        "discriminate",
        "apply",
        MODEL,
        MODEL,
        "validation/run-bundle/golden_bundle/events.json",
        request.to_str().unwrap(),
    ]);
    assert!(!reuse.status.success());
    assert!(
        String::from_utf8_lossy(&reuse.stderr).contains("counted twice"),
        "{}",
        String::from_utf8_lossy(&reuse.stderr)
    );
    let _ = std::fs::remove_file(&request);
    let _ = std::fs::remove_file(&out);
    // A covariance unit without its degrees of freedom is refused: an estimate is no strength.
    let missing = mantra(&[
        "prior",
        "from-fit",
        "validation/run-bundle/golden_bundle",
        "--model",
        MODEL,
        "--omega",
        "ETA_CL,ETA_V,ETA_KA=ETA_CL,ETA_V,ETA_KA",
        "--transport",
        "chart",
        "--data-overlap",
        "none",
    ]);
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("degrees of freedom"));
}

/// A single-tier group fit reads `--population-prior` as the chain fit does: the result records
/// it and the bundle carries the document. The single-tier branch once dropped it silently.
#[test]
fn a_single_tier_group_fit_records_and_bundles_its_population_prior() {
    let dir = std::env::temp_dir().join(format!("mantra-group-prior-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let prior = dir.join("prior.json");
    std::fs::write(
        &prior,
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "mantra.population-prior/v1alpha1",
            "factors": [
                {"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "log_positive",
                 "family": {"kind": "normal", "mean": 1.0, "dispersion": {"sd": 0.1}}}
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let bundle = dir.join("bundle");
    let output = dir.join("fit.json");
    let run = mantra(&[
        "fit",
        "fixtures/one_compartment_iv_bolus_group_only.model.json",
        "fixtures/one_compartment_iv_bolus_group_iov.events.json",
        "--max-iterations",
        "4",
        "--no-uncertainty",
        "--population-prior",
        prior.to_str().unwrap(),
        "--bundle",
        bundle.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let fit: Value = serde_json::from_slice(&std::fs::read(&output).unwrap()).unwrap();
    let record = &fit["population_prior"];
    assert_eq!(record["objective"], "map(LaplaceContinuous)");
    assert_eq!(record["components"]["total"], fit["objective"]);
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(bundle.join("manifest.json")).unwrap()).unwrap();
    assert!(manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .any(|a| a["kind"] == "population_prior"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn prior_policy_derives_a_recorded_prior_and_writes_a_hold_as_a_held_request() {
    let dir = std::env::temp_dir().join(format!("mantra-prior-policy-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let request = dir.join("policy.json");
    let (out, held) = (dir.join("derived.json"), dir.join("held.json"));
    std::fs::write(
        &request,
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "mantra.prior-policy/v1alpha1", "label": "release Ka, hold CL",
            "steps": [{"kind": "release", "parameters": ["Ka"]},
                      {"kind": "hold", "parameters": ["CL"]}]}))
        .unwrap(),
    )
    .unwrap();
    let args = |extra: &[&str]| -> Vec<String> {
        [
            "prior",
            "policy",
            PRIOR,
            "--request",
            request.to_str().unwrap(),
            "--model",
            MODEL,
            "--output",
            out.to_str().unwrap(),
        ]
        .iter()
        .chain(extra)
        .map(|s| s.to_string())
        .collect()
    };
    // A hold needs somewhere to write the held request the analysis must declare.
    let refused = mantra(&args(&[]).iter().map(String::as_str).collect::<Vec<_>>());
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("--held-output"));
    let made = mantra(
        &args(&["--held-output", held.to_str().unwrap()])
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
    );
    assert!(
        made.status.success(),
        "{}",
        String::from_utf8_lossy(&made.stderr)
    );
    let document: Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    // CL's factor is gone (held), V keeps its marginal variance alone, the rest unchanged.
    let factors = document["factors"].as_array().unwrap();
    assert_eq!(factors.len(), 3, "{factors:?}");
    assert_eq!(factors[0]["parameter"], "V");
    assert_eq!(factors[0]["family"]["dispersion"]["sd"], 0.2);
    assert_eq!(document["policy"]["held"][0], "CL");
    assert_eq!(document["policy"]["steps"].as_array().unwrap().len(), 2);
    let held: Value = serde_json::from_slice(&std::fs::read(&held).unwrap()).unwrap();
    assert_eq!(held["held"][0]["id"], "CL");
    // The derived prior is checked against the model with CL held: a fit reads it.
    let check = mantra(&[
        "prior",
        "check",
        MODEL,
        "--request",
        out.to_str().unwrap(),
        "--held-request",
        dir.join("held.json").to_str().unwrap(),
    ]);
    assert!(
        check.status.success(),
        "{}",
        String::from_utf8_lossy(&check.stderr)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `prior from-fit`'s declared readings are recorded as declared (the mode centre, the natural
/// transport, each data-overlap statement), a project attempt is read as its bundle is, and a
/// malformed unit, a missing or doubled source and a fit with no uncertainty are refused by name.
#[test]
fn a_prior_from_a_fit_records_its_declared_readings_and_reads_a_project_attempt() {
    let dir = std::env::temp_dir().join(format!("mantra-prior-readings-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let golden = "validation/run-bundle/golden_bundle";
    let unit = "ETA_CL,ETA_V,ETA_KA=ETA_CL,ETA_V,ETA_KA";
    let from_fit = |source: &[&str], extra: &[&str]| -> Output {
        let mut args = vec!["prior", "from-fit"];
        args.extend_from_slice(source);
        args.extend_from_slice(&["--model", MODEL, "--map", "CL=CL", "--omega-df", "30"]);
        args.extend_from_slice(extra);
        mantra(&args)
    };
    let refused = |output: Output| -> String {
        assert!(!output.status.success());
        String::from_utf8_lossy(&output.stderr).into_owned()
    };

    let error = refused(from_fit(
        &[golden],
        &[
            "--omega",
            "ETA_CL,ETA_V,ETA_KA",
            "--transport",
            "chart",
            "--data-overlap",
            "none",
        ],
    ));
    assert!(
        error.contains("--omega ETA_CL,ETA_V,ETA_KA: expected SOURCE_EFFECTS=TARGET_EFFECTS"),
        "{error}"
    );

    let document = stdout_json(&from_fit(
        &[golden],
        &[
            "--omega",
            unit,
            "--omega-center",
            "mode",
            "--transport",
            "natural",
            "--data-overlap",
            "disjoint-subjects",
        ],
    ));
    let provenance = &document["provenance"];
    assert_eq!(provenance["transport"], "natural");
    assert_eq!(provenance["data_overlap"], "disjoint_subjects");
    assert_eq!(provenance["covariance_units"][0]["center_as"], "mode");
    assert!(provenance["source_manifest_sha256"].is_string());
    assert!(provenance.get("source_attempt").is_none());

    // The same bundle recorded as a project attempt: read by its id, its estimates and
    // uncertainty the same objects, and no manifest digest (a project holds no bundle manifest).
    let project = dir.join("project");
    let project = project.to_str().unwrap();
    stdout_json(&mantra(&["project", "init", project, "--name", "priors"]));
    let attempt = stdout_json(&mantra(&[
        "project",
        "record-attempt",
        "--project",
        project,
        "--bundle",
        golden,
    ]))["attempt_id"]
        .as_str()
        .unwrap()
        .to_string();
    let recorded = stdout_json(&from_fit(
        &["--project", project, "--attempt", &attempt],
        &[
            "--omega",
            unit,
            "--transport",
            "chart",
            "--data-overlap",
            "unknown",
        ],
    ));
    let from_project = &recorded["provenance"];
    assert_eq!(from_project["source_attempt"], attempt.as_str());
    assert_eq!(from_project["data_overlap"], "unknown");
    assert_eq!(from_project["covariance_units"][0]["center_as"], "nwpri");
    assert!(from_project.get("source_manifest_sha256").is_none());
    for key in [
        "estimates_sha256",
        "uncertainty_sha256",
        "source_events_sha256",
    ] {
        assert_eq!(from_project[key], provenance[key], "{key}");
    }

    let chart = [
        "--omega",
        unit,
        "--transport",
        "chart",
        "--data-overlap",
        "none",
    ];
    for source in [
        &[][..],
        &[golden, "--project", project, "--attempt", &attempt][..],
    ] {
        let error = refused(from_fit(source, &chart));
        assert!(
            error.contains("give a bundle directory, or --project and --attempt, not both"),
            "{error}"
        );
    }
    // A fit with no uncertainty is a point estimate, never a prior.
    let bundle = dir.join("no-uncertainty");
    let fit = mantra(&[
        "fit",
        &format!("{golden}/model/package.json"),
        &format!("{golden}/events.json"),
        "--max-iterations",
        "1",
        "--no-uncertainty",
        "--bundle",
        bundle.to_str().unwrap(),
    ]);
    assert!(
        fit.status.success(),
        "{}",
        String::from_utf8_lossy(&fit.stderr)
    );
    let error = refused(from_fit(&[bundle.to_str().unwrap()], &chart));
    assert!(
        error.contains(
            "the bundle has no `parameter_uncertainty_report` artifact (a point estimate alone \
             is not a prior)"
        ),
        "{error}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `prior policy` writes a held request only for a `hold` step, and checks the derived prior
/// against the analysis's own held set: a factor on a parameter that set holds is refused.
#[test]
fn prior_policy_reads_the_analysis_held_set_and_refuses_a_held_output_without_a_hold() {
    let dir = std::env::temp_dir().join(format!("mantra-prior-held-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let release = dir.join("release.json");
    std::fs::write(
        &release,
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "mantra.prior-policy/v1alpha1", "label": "release Ka",
            "steps": [{"kind": "release", "parameters": ["Ka"]}]}))
        .unwrap(),
    )
    .unwrap();
    let held = dir.join("held.json");
    std::fs::write(
        &held,
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "mantra.held-parameter-request/v1alpha1",
            "held": [{"kind": "parameter", "id": "CL"}]}))
        .unwrap(),
    )
    .unwrap();
    let policy = |extra: &[&str]| -> Output {
        let mut args = vec![
            "prior",
            "policy",
            PRIOR,
            "--request",
            release.to_str().unwrap(),
            "--model",
            MODEL,
        ];
        args.extend_from_slice(extra);
        mantra(&args)
    };
    let unused = dir.join("unused.json");
    let output = policy(&["--held-output", unused.to_str().unwrap()]);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("--held-output is written only by a policy with a `hold` step"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!unused.exists());
    // Released alone, the prior keeps CL's factor: checked against the analysis that holds CL,
    // it is refused by name.
    let output = policy(&["--held-request", held.to_str().unwrap()]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr
            .contains("population prior: `CL` is held: it has no coordinate for a prior to act on"),
        "{stderr}"
    );
    // Without that held set the same policy is accepted.
    let document = stdout_json(&policy(&[]));
    assert_eq!(document["factors"][0]["parameter"], "CL");
    let _ = std::fs::remove_dir_all(&dir);
}
