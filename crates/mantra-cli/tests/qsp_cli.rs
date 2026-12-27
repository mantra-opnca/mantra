//! `mantra qsp` and the QSP calibration result on the command line (issue #329, `docs/qsp.md`).

use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const MODEL: &str = "validation/design_information/fixtures/oral_combined.model.json";
const EVENTS: &str = "validation/design_information/fixtures/oral.events.json";

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-qsp-cli-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A QSP calibration result given to a reader of a marginal fit is refused under its objective's
/// name, never parsed as a fit's estimates and failed for a missing field.
#[test]
fn readers_of_a_marginal_fit_refuse_a_qsp_result_by_its_objective_name() {
    let dir = scratch("readers");
    for objective in [
        mantra_api::fit::deterministic_calibration::DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME,
        mantra_api::fit::deterministic_calibration::WEIGHTED_RESIDUAL_COST_NAME,
    ] {
        let path = dir.join(format!("{objective}.json"));
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "schema_version": mantra_api::fit::deterministic_calibration::QSP_FIT_RESULT_SCHEMA,
                "header": {"objective_name": objective},
            }))
            .unwrap(),
        )
        .unwrap();
        let path = path.to_str().unwrap();
        for args in [
            vec!["uncertainty", MODEL, EVENTS, "--fit-result", path],
            vec!["simulate", MODEL, EVENTS, "--fit", path],
        ] {
            let output = mantra(&args);
            assert!(!output.status.success(), "{args:?}");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains(&format!("is a {objective} calibration result")),
                "{args:?}: {stderr}"
            );
        }
    }
}

const DEMONSTRATOR: &str = "examples/models/qsp-ligand-receptor-signal";

/// `mantra qsp fit` on the demonstrator: a fitted result whose own readers refuse it by name, the
/// same as a written one.
#[test]
fn a_qsp_fit_result_is_written_and_refused_by_marginal_readers() {
    let dir = scratch("fit");
    let out = dir.join("fit.json");
    let output = mantra(&[
        "qsp",
        "fit",
        &format!("{DEMONSTRATOR}/model.json"),
        &format!("{DEMONSTRATOR}/protocol.json"),
        &format!("{DEMONSTRATOR}/measurements.json"),
        &format!("{DEMONSTRATOR}/request.json"),
        "--threads",
        "1",
        "--output",
        out.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: serde_json::Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(result["outcome"], "fitted");
    let objective =
        mantra_api::fit::deterministic_calibration::DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME;
    assert_eq!(result["header"]["objective_name"], objective);
    assert!(result["total"].is_f64());
    let path = out.to_str().unwrap();
    for args in [
        vec!["uncertainty", MODEL, EVENTS, "--fit-result", path],
        vec!["simulate", MODEL, EVENTS, "--fit", path],
    ] {
        let output = mantra(&args);
        assert!(!output.status.success(), "{args:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(&format!("is a {objective} calibration result")),
            "{args:?}: {stderr}"
        );
    }
}

/// A calibration experiment that fails at the start: the result is written with no total and the
/// failed experiment named, and the command exits with a failure.
#[test]
fn a_failed_experiment_is_written_and_exits_with_a_failure() {
    let dir = scratch("failed");
    let mut protocol: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root().join(DEMONSTRATOR).join("protocol.json")).unwrap(),
    )
    .unwrap();
    for condition in protocol["conditions"].as_array_mut().unwrap() {
        if condition["id"] == "high_ligand_inhibited" {
            condition["values"]["L0"] = serde_json::json!(1e300);
        }
    }
    let protocol_path = dir.join("protocol.json");
    std::fs::write(&protocol_path, serde_json::to_vec(&protocol).unwrap()).unwrap();
    let out = dir.join("fit.json");
    let output = mantra(&[
        "qsp",
        "fit",
        &format!("{DEMONSTRATOR}/model.json"),
        protocol_path.to_str().unwrap(),
        &format!("{DEMONSTRATOR}/measurements.json"),
        &format!("{DEMONSTRATOR}/request.json"),
        "--output",
        out.to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("high_inhibited (high_inhibited#a)"),
        "{stderr}"
    );
    let result: serde_json::Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(result["outcome"], "start_not_evaluable");
    assert!(result.get("total").is_none());
    assert_eq!(result["failures"].as_array().unwrap().len(), 2);
}

/// `mantra qsp profile` anchored at a `WeightedResidualCost` fit: a slice scored under the cost's
/// own name, its points written with their header, the local rank of `J'WJ`; a Wilks set on a
/// cost with relative weights is refused by name.
#[test]
fn a_qsp_profile_is_written_under_the_objective_name() {
    let dir = scratch("profile");
    let fit = dir.join("fit.json");
    let input = |name: &str| format!("{DEMONSTRATOR}/{name}");
    let fitted = mantra(&[
        "qsp",
        "fit",
        &input("model.json"),
        &input("protocol.json"),
        &input("measurements.json"),
        &input("request-wrc.json"),
        "--threads",
        "1",
        "--output",
        fit.to_str().unwrap(),
    ]);
    assert!(
        fitted.status.success(),
        "{}",
        String::from_utf8_lossy(&fitted.stderr)
    );
    let request = |summaries: serde_json::Value| {
        serde_json::json!({
            "schema_version": "mantra.surface-exploration-request/v1alpha1",
            "anchor": {"kind": "fit_report"},
            "axes": [{"coordinate": "log_KON",
                      "range": {"kind": "chart_offset_from_anchor", "min": -0.2, "max": 0.2}}],
            "nuisance_treatment": {"kind": "held_at_anchor"},
            "evaluands": [{"id": "objective", "kind": "supplied_objective"}],
            "design": {"kind": "tensor_grid", "points_per_axis": 3},
            "summaries": summaries,
        })
    };
    let slice = dir.join("slice.json");
    std::fs::write(
        &slice,
        serde_json::to_vec(&request(serde_json::json!([]))).unwrap(),
    )
    .unwrap();
    let (out, points) = (dir.join("profile.json"), dir.join("points.ndjson"));
    let profile = |exploration: &std::path::Path| {
        mantra(&[
            "qsp",
            "profile",
            &input("model.json"),
            &input("protocol.json"),
            &input("measurements.json"),
            &input("request-wrc.json"),
            exploration.to_str().unwrap(),
            "--fit",
            fit.to_str().unwrap(),
            "--threads",
            "1",
            "--points",
            points.to_str().unwrap(),
            "--output",
            out.to_str().unwrap(),
        ])
    };
    let output = profile(&slice);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: serde_json::Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    let objective = mantra_api::fit::deterministic_calibration::WEIGHTED_RESIDUAL_COST_NAME;
    assert_eq!(result["objective_name"], objective);
    assert_eq!(result["likelihood_scale"], false);
    assert_eq!(result["anchor"], "fit");
    assert_eq!(
        result["exploration"]["evaluands"][0]["kind"],
        "supplied_objective"
    );
    assert!(result["local_rank"]["operator"]
        .as_str()
        .unwrap()
        .contains("J'WJ"));
    assert_eq!(std::fs::read_to_string(&points).unwrap().lines().count(), 4);

    // `mantra plot slice` draws the result from the exploration it carries, against the points
    // the profile wrote, and names the result as its source.
    let figure = dir.join("figure.json");
    let drawn = mantra(&[
        "plot",
        "slice",
        out.to_str().unwrap(),
        "--points",
        points.to_str().unwrap(),
        "--output",
        figure.to_str().unwrap(),
    ]);
    assert!(
        drawn.status.success(),
        "{}",
        String::from_utf8_lossy(&drawn.stderr)
    );
    let spec: serde_json::Value = serde_json::from_slice(&std::fs::read(&figure).unwrap()).unwrap();
    assert_eq!(spec["analysis"], "exploration_slice");
    let sources = spec["provenance"]["sources"].as_array().unwrap();
    assert!(
        sources.iter().any(|s| s["kind"] == "qsp_profile_result"),
        "{sources:?}"
    );

    let wilks = dir.join("wilks.json");
    std::fs::write(
        &wilks,
        serde_json::to_vec(&request(serde_json::json!([
            {"kind": "profile_confidence_set", "evaluand": "objective", "level": 0.95}
        ])))
        .unwrap(),
    )
    .unwrap();
    let output = profile(&wilks);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(&format!("{objective} is not on a likelihood scale")),
        "{stderr}"
    );
}

/// `mantra qsp simulate --fit`: the trajectories at the estimates with every measured record and
/// its band, drawn by `mantra plot qsp-fit`; a band under relative weights is refused by name.
#[test]
fn a_fitted_view_is_written_and_drawn() {
    let dir = scratch("view");
    let input = |name: &str| format!("{DEMONSTRATOR}/{name}");
    let fit = dir.join("fit.json");
    let fitted = mantra(&[
        "qsp",
        "fit",
        &input("model.json"),
        &input("protocol.json"),
        &input("measurements.json"),
        &input("request.json"),
        "--threads",
        "1",
        "--output",
        fit.to_str().unwrap(),
    ]);
    assert!(fitted.status.success());
    let view = dir.join("view.json");
    let simulate = |request: &str, out: &std::path::Path| {
        mantra(&[
            "qsp",
            "simulate",
            &input("model.json"),
            &input("protocol.json"),
            "--fit",
            fit.to_str().unwrap(),
            "--measurements",
            &input("measurements.json"),
            "--request",
            &input(request),
            "--band-level",
            "0.9",
            "--band-draws",
            "200",
            "--threads",
            "1",
            "--output",
            out.to_str().unwrap(),
        ])
    };
    let output = simulate("request.json", &view);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let written: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&view).unwrap()).unwrap();
    let records = written["fitted"]["records"].as_array().unwrap();
    assert!(records
        .iter()
        .any(|r| r["role"] == "held_out_protocol_prediction"));
    assert!(records
        .iter()
        .all(|r| r["state"] != "observed" || r["band"].is_array()));
    let figure = dir.join("figure.json");
    let drawn = mantra(&[
        "plot",
        "qsp-fit",
        view.to_str().unwrap(),
        "--output",
        figure.to_str().unwrap(),
    ]);
    assert!(
        drawn.status.success(),
        "{}",
        String::from_utf8_lossy(&drawn.stderr)
    );
    let spec: serde_json::Value = serde_json::from_slice(&std::fs::read(&figure).unwrap()).unwrap();
    assert_eq!(spec["analysis"], "qsp_fit");

    // A fit under relative weights states no measurement law, so no band.
    let refitted = mantra(&[
        "qsp",
        "fit",
        &input("model.json"),
        &input("protocol.json"),
        &input("measurements.json"),
        &input("request-wrc.json"),
        "--threads",
        "1",
        "--output",
        fit.to_str().unwrap(),
    ]);
    assert!(refitted.status.success());
    let output = simulate("request-wrc.json", &dir.join("refused.json"));
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("under `relative` weights states none"),
        "{stderr}"
    );
}

/// `mantra qsp compile` writes one event document and its compilation report, every record
/// counted; a request's declared digests are checked against the files given, a mismatch refused
/// naming the file and both digests, and the digests the report records pass the check.
#[test]
fn compile_writes_the_events_and_report_and_checks_the_requests_digests() {
    let dir = scratch("compile");
    let file = |name: &str| format!("{DEMONSTRATOR}/{name}");
    let compile = |out: &std::path::Path, request: Option<&str>| -> Output {
        let (model, protocol, measurements) = (
            file("model.json"),
            file("protocol.json"),
            file("measurements.json"),
        );
        let mut args = vec![
            "qsp",
            "compile",
            &model,
            &protocol,
            "--measurements",
            &measurements,
            "--out-dir",
            out.to_str().unwrap(),
        ];
        if let Some(request) = request {
            args.extend(["--request", request]);
        }
        mantra(&args)
    };
    let read = |path: std::path::PathBuf| -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    };
    let out = dir.join("plain");
    let output = compile(&out, None);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report = read(out.join("compilation.json"));
    let events = read(out.join("events.json"));
    assert_eq!(report["schema_version"], "mantra.qsp-compilation/v1alpha1");
    assert_eq!(report["protocol"], "ligand-inhibitor-panel");
    assert_eq!(events["schema_version"], "mantra.events/v1alpha5");
    // Every record of the event document has its origin in the report.
    assert_eq!(
        report["source_rows"].as_array().unwrap().len(),
        events["records"].as_array().unwrap().len()
    );
    assert_eq!(report["experiments"].as_array().unwrap().len(), 5);
    assert!(report["digests"].get("request").is_none());

    // A request declaring digests the files do not have is refused naming the first file whose
    // digest differs, in the order model, protocol, measurement set; each refusal names the file's
    // own digest, and once all three are the files' own the request is read.
    let mut request: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root().join(file("request.json"))).unwrap()).unwrap();
    request["digests"] = serde_json::json!({"model": "00", "protocol": "00", "measurements": "00"});
    let declared = dir.join("request.json");
    for (key, what, path) in [
        ("model", "model", file("model.json")),
        ("protocol", "protocol", file("protocol.json")),
        ("measurements", "measurement set", file("measurements.json")),
    ] {
        std::fs::write(&declared, serde_json::to_vec(&request).unwrap()).unwrap();
        let output = compile(&dir.join("refused"), Some(declared.to_str().unwrap()));
        assert!(!output.status.success(), "{key}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        let prefix =
            format!("the request was written for a {what} with SHA-256 00, but {path} has ");
        let actual = stderr
            .lines()
            .find_map(|l| l.split(&prefix).nth(1))
            .unwrap_or_else(|| panic!("{key}: {stderr}"))
            .trim()
            .to_string();
        assert_eq!(actual.len(), 64, "{stderr}");
        assert!(!dir.join("refused").exists());
        request["digests"][key] = actual.into();
    }
    std::fs::write(&declared, serde_json::to_vec(&request).unwrap()).unwrap();
    let checked = dir.join("checked");
    let output = compile(&checked, Some(declared.to_str().unwrap()));
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let with_request = read(checked.join("compilation.json"));
    assert_eq!(
        with_request["digests"]["request"].as_str().unwrap().len(),
        64
    );
    assert_eq!(with_request["held"].as_array().unwrap().len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

/// An equilibrated experiment whose run does not pass its residual test is simulated, certified
/// failing in the result, and said on stderr with its residual; a run the solver cannot finish is
/// said with the solver's reason.
#[test]
fn an_equilibration_that_does_not_settle_is_said_on_stderr_with_its_reason() {
    let dir = scratch("equilibria");
    let protocol = |duration: f64| {
        serde_json::json!({
            "schema_version": "mantra.qsp-protocol/v1alpha1",
            "id": "binding-equilibrium",
            "context_of_use": {
                "question": "Where does the closed binding system settle?",
                "intended_outputs": ["complex concentration"]
            },
            "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
            "conditions": [{"id": "baseline", "values": {}}],
            "experiments": [{
                "id": "settled",
                "condition": "baseline",
                "split": "calibration",
                "initial_state": {
                    "policy": "equilibrated",
                    "method": "integrate",
                    "duration": duration,
                    "residual_tolerance": 1e-8,
                    "absolute_floor": 1e-9
                },
                "interventions": [],
                "outputs": [{"endpoint": "COMPLEX", "times": [0.0, 2.0]}]
            }]
        })
    };
    let simulate = |duration: f64, extra: &[&str]| -> (String, serde_json::Value) {
        let path = dir.join(format!("protocol-{duration}.json"));
        std::fs::write(&path, serde_json::to_vec(&protocol(duration)).unwrap()).unwrap();
        let out = dir.join(format!("trajectories-{duration}.json"));
        let mut args = vec![
            "qsp",
            "simulate",
            "fixtures/reactions/binding.model.json",
            path.to_str().unwrap(),
            "--output",
            out.to_str().unwrap(),
        ];
        args.extend_from_slice(extra);
        let output = mantra(&args);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        (
            String::from_utf8_lossy(&output.stderr).into_owned(),
            serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap(),
        )
    };
    let (stderr, result) = simulate(0.05, &[]);
    let certificate = &result["equilibria"][0];
    assert_eq!(certificate["passed"], false);
    let residual = certificate["residual"].as_f64().unwrap();
    assert!(residual > 1e-8, "{certificate}");
    assert!(
        stderr.contains(&format!(
            "experiment settled's equilibration did not pass its residual test: residual \
             {residual:e} (tolerance 0.00000001); its initial state is the end of a 0.05-long run"
        )),
        "{stderr}"
    );
    let (stderr, result) = simulate(200.0, &["--generic-ode-step-budget", "1"]);
    let certificate = &result["equilibria"][0];
    assert_eq!(certificate["passed"], false);
    assert!(certificate.get("residual").is_none_or(|r| r.is_null()));
    let failure = certificate["failure"].as_str().unwrap();
    assert!(failure.contains("StepBudgetExceeded"), "{failure}");
    assert!(
        stderr.contains(&format!(
            "experiment settled's equilibration did not pass its residual test: {failure} \
             (tolerance 0.00000001); its initial state is the end of a 200-long run"
        )),
        "{stderr}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `mantra qsp posterior` (issue #450): the draws go to their own artifact, `mantra plot
/// posterior-trace` draws them under the digest the result records and refuses altered ones, and
/// the reader of a population posterior refuses the sample by its objective's name.
#[test]
fn a_calibration_posterior_is_drawn_under_its_digest_and_refused_as_a_population_one() {
    let dir = scratch("posterior");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_owned();
    let (result, draws, trace) = (
        path("result.json"),
        path("draws.ndjson"),
        path("trace.json"),
    );
    let fixture = |name: &str| format!("validation/r_cli_parity/fixtures/qsp/{name}");
    let output = mantra(&[
        "qsp",
        "posterior",
        &fixture("binding_wash.model.json"),
        &fixture("two.protocol.json"),
        &fixture("two.measurements.json"),
        &fixture("posterior.request.json"),
        "--draws",
        &draws,
        "--output",
        &result,
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    // 160 draws of a four-chain smoke are not a qualified sample, and the command says so.
    assert!(stderr.contains("the sample is not qualified"), "{stderr}");
    let written: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&result).unwrap()).unwrap();
    assert_eq!(
        written["header"]["objective_name"],
        "DeterministicMechanisticPosterior"
    );
    assert_eq!(written["sample"]["draws_artifact"]["rows"], 160);
    let plot = [
        "plot",
        "posterior-trace",
        &result,
        "--coordinate",
        "log_KON",
        "--output",
        &trace,
    ];
    assert!(mantra(&plot).status.success());
    let figure: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&trace).unwrap()).unwrap();
    assert_eq!(figure["schema_version"], "mantra.plot-spec/v1alpha2");
    assert!(figure.to_string().contains("log_KON"));

    let refused = mantra(&["simulate", MODEL, EVENTS, "--posterior-sample", &result]);
    assert!(!refused.status.success());
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(
        stderr.contains("is a sample of DeterministicMechanisticPosterior"),
        "{stderr}"
    );

    let text = std::fs::read_to_string(&draws).unwrap();
    std::fs::write(&draws, text.replacen("\"draw\":0", "\"draw\":1", 1)).unwrap();
    let altered = mantra(&plot);
    assert!(!altered.status.success());
    let stderr = String::from_utf8_lossy(&altered.stderr);
    assert!(stderr.contains("these are not its draws"), "{stderr}");
}

/// `mantra qsp pareto` writes an archive no member of which another dominates, and counts the
/// subproblems its budget left unsolved.
#[test]
fn a_pareto_archive_is_written_and_counts_what_its_budget_left_unsolved() {
    let dir = scratch("pareto");
    let fixtures = "validation/r_cli_parity/fixtures/qsp";
    let run = |request: &str, out: &std::path::Path| {
        mantra(&[
            "qsp",
            "pareto",
            "fixtures/reactions/binding.model.json",
            &format!("{fixtures}/two.protocol.json"),
            &format!("{fixtures}/two.measurements.json"),
            request,
            "--threads",
            "1",
            "--output",
            out.to_str().unwrap(),
        ])
    };
    let declared = format!("{fixtures}/pareto.request.json");
    let out = dir.join("archive.json");
    let output = run(&declared, &out);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    let whole: serde_json::Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(whole["counts"]["subproblems_unsolved"], 0);
    let members = whole["members"].as_array().unwrap();
    assert!(members.len() >= 2);
    // Nothing in the archive is dominated: along it one cost falls as the other rises.
    let mut values: Vec<(f64, f64)> = members
        .iter()
        .map(|m| {
            (
                m["values"][0].as_f64().unwrap(),
                m["values"][1].as_f64().unwrap(),
            )
        })
        .collect();
    values.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert!(values.windows(2).all(|w| w[0].1 > w[1].1), "{values:?}");

    let mut request: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root().join(&declared)).unwrap()).unwrap();
    request["search"]["maximum_iterations"] = 1.into();
    let short = dir.join("short.json");
    std::fs::write(&short, serde_json::to_vec(&request).unwrap()).unwrap();
    let out = dir.join("short-archive.json");
    let output = run(short.to_str().unwrap(), &out);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    let result: serde_json::Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    // A subproblem its budget left unsolved is counted, and gives the archive no member.
    let counts = &result["counts"];
    assert_eq!(counts["subproblems"], whole["counts"]["subproblems"]);
    assert!(
        counts["subproblems_unsolved"].as_u64().unwrap() > 0,
        "{counts}"
    );
    assert!(result["members"].as_array().unwrap().len() < members.len());
    let _ = std::fs::remove_dir_all(&dir);
}
