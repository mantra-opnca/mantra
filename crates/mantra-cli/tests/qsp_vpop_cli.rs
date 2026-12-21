//! `mantra qsp cohort|vpop|simulate --vpop|surrogate-cohort|abc|sensitivity` on the command line
//! (issue #329, slices 4 and 5; `docs/qsp-vpop.md`, `docs/qsp-sbi.md`): each leaf's document
//! written with the counts and digests it states, the warnings each outcome owes on stderr, and
//! each refusal by name. The inputs are the R parity fixtures (`validation/r_cli_parity/fixtures/
//! qsp/`) on the closed binding model.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const BINDING: &str = "fixtures/reactions/binding.model.json";
const FIXTURES: &str = "validation/r_cli_parity/fixtures/qsp";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture(name: &str) -> String {
    format!("{FIXTURES}/{name}")
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mantra-qsp-vpop-cli-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn read(path: &Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn fixture_json(name: &str) -> serde_json::Value {
    read(&root().join(fixture(name)))
}

fn write(path: &Path, value: &serde_json::Value) -> String {
    std::fs::write(path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
    path.to_str().unwrap().to_string()
}

fn succeeded(output: &Output) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(output.status.success(), "{stderr}");
    stderr
}

fn refused(output: &Output) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(!output.status.success(), "accepted: {stderr}");
    stderr
}

fn sha256(bytes: &[u8]) -> String {
    mantra_api::qsp::compile::sha256_hex(bytes)
}

fn metric_request(dir: &Path) -> String {
    write(
        &dir.join("metrics.json"),
        &serde_json::json!({
            "schema_version": "mantra.derived-metric-request/v1alpha2",
            "target": {"endpoint": "COMPLEX"},
            "trajectory": {"kind": "continuous_prediction",
                           "window": {"start": 0.0, "end": 6.0}, "event_side": "after"},
            "metrics": [{"id": "cmax", "kind": "maximum"}]
        }),
    )
}

/// The cohort's report counts every candidate by status and names the ledger it wrote by the
/// SHA-256 of its bytes; the ledger holds a header and one row per candidate.
#[test]
fn a_cohort_writes_its_ledger_and_names_it_by_digest() {
    let dir = scratch("cohort");
    let ledger = dir.join("ledger.ndjson");
    let report = dir.join("report.json");
    let output = mantra(&[
        "qsp",
        "cohort",
        BINDING,
        &fixture("cohort.protocol.json"),
        &fixture("cohort.request.json"),
        "--ledger",
        ledger.to_str().unwrap(),
        "--threads",
        "1",
        "--output",
        report.to_str().unwrap(),
    ]);
    let stderr = succeeded(&output);
    assert!(!stderr.contains("no candidate was accepted"), "{stderr}");
    let report = read(&report);
    assert_eq!(
        report["schema_version"],
        "mantra.qsp-cohort-report/v1alpha1"
    );
    assert_eq!(report["candidates"], 24);
    let counted: u64 = report["counts"]
        .as_object()
        .unwrap()
        .values()
        .map(|v| v.as_u64().unwrap())
        .sum();
    assert_eq!(counted, 24);
    assert!(report["counts"]["accepted"].as_u64().unwrap() > 0);
    let bytes = std::fs::read(&ledger).unwrap();
    assert_eq!(report["ledger_sha256"], sha256(&bytes));
    let lines = String::from_utf8(bytes).unwrap();
    assert_eq!(
        lines.lines().count(),
        25,
        "a header and one row per candidate"
    );
    assert_eq!(report["ledger_rows"], 24);
}

/// A cohort whose rules no candidate can meet accepts none, and says on stderr that it has
/// nothing to weight; the report and ledger are still written.
#[test]
fn a_cohort_that_accepts_no_candidate_says_so() {
    let dir = scratch("cohort-none");
    let mut request = fixture_json("cohort.request.json");
    request["rules"][0]["lower"] = serde_json::json!(1e6);
    request["candidates"] = serde_json::json!(4);
    let request = write(&dir.join("request.json"), &request);
    let ledger = dir.join("ledger.ndjson");
    let report = dir.join("report.json");
    let output = mantra(&[
        "qsp",
        "cohort",
        BINDING,
        &fixture("cohort.protocol.json"),
        &request,
        "--ledger",
        ledger.to_str().unwrap(),
        "--output",
        report.to_str().unwrap(),
    ]);
    let stderr = succeeded(&output);
    assert!(
        stderr.contains("no candidate was accepted: the cohort has nothing to weight"),
        "{stderr}"
    );
    let report = read(&report);
    assert_eq!(report["counts"]["accepted"], 0);
    assert_eq!(report["counts"]["implausible"], 4);
    assert!(ledger.exists());
}

/// A cohort under a protocol no candidate's solve survives: every candidate is in the ledger as
/// `solver_failed`, counted and said on stderr, and nothing is accepted.
#[test]
fn a_cohort_whose_candidates_fail_keeps_them_in_its_ledger() {
    let dir = scratch("cohort-failed");
    let protocol = contrast_protocol(&dir, true);
    let mut request = fixture_json("cohort.request.json");
    request["candidates"] = serde_json::json!(3);
    let request = write(&dir.join("request.json"), &request);
    let ledger = dir.join("ledger.ndjson");
    let report = dir.join("report.json");
    let stderr = succeeded(&mantra(&[
        "qsp",
        "cohort",
        BINDING,
        &protocol,
        &request,
        "--ledger",
        ledger.to_str().unwrap(),
        "--output",
        report.to_str().unwrap(),
    ]));
    assert!(
        stderr.contains("3 candidate(s) could not be simulated; each is in the ledger"),
        "{stderr}"
    );
    assert!(stderr.contains("no candidate was accepted"), "{stderr}");
    let report = read(&report);
    assert_eq!(report["counts"]["solver_failed"], 3);
    let rows = std::fs::read_to_string(&ledger).unwrap();
    assert_eq!(rows.matches("solver_failed").count(), 3);
}

/// The VPop weights the committed ledger's accepted candidates, the weights summing to one; a
/// declared ESS floor above what the weighting reaches is reported `degenerate` and said; a
/// request naming another ledger is refused by its digest.
#[test]
fn a_vpop_is_weighted_and_a_degenerate_one_is_said() {
    let dir = scratch("vpop");
    let out = dir.join("vpop.json");
    let output = mantra(&[
        "qsp",
        "vpop",
        &fixture("cohort.ledger.ndjson"),
        &fixture("vpop.request.json"),
        "--output",
        out.to_str().unwrap(),
    ]);
    succeeded(&output);
    let vpop = read(&out);
    assert_eq!(vpop["schema_version"], "mantra.qsp-vpop/v1alpha1");
    assert_eq!(vpop["status"], "weighted");
    let weights = vpop["weights"].as_array().unwrap();
    assert_eq!(
        weights.len() as u64,
        vpop["counts"]["accepted"].as_u64().unwrap()
    );
    let total: f64 = weights.iter().map(|w| w["weight"].as_f64().unwrap()).sum();
    assert!((total - 1.0).abs() < 1e-12, "{total}");

    let mut request = fixture_json("vpop.request.json");
    request["ess_floor"] = serde_json::json!(1e6);
    let degenerate = write(&dir.join("degenerate.request.json"), &request);
    let out = dir.join("degenerate.json");
    let output = mantra(&[
        "qsp",
        "vpop",
        &fixture("cohort.ledger.ndjson"),
        &degenerate,
        "--output",
        out.to_str().unwrap(),
    ]);
    let stderr = succeeded(&output);
    assert!(stderr.contains("the weighting is degenerate"), "{stderr}");
    assert_eq!(read(&out)["status"], "degenerate");

    let mut request = fixture_json("vpop.request.json");
    request["ledger_sha256"] = serde_json::json!("0".repeat(64));
    let other = write(&dir.join("other.request.json"), &request);
    let stderr = refused(&mantra(&[
        "qsp",
        "vpop",
        &fixture("cohort.ledger.ndjson"),
        &other,
    ]));
    assert!(stderr.contains("ledger"), "{stderr}");
}

/// The cohort protocol with a second dosed experiment at twice the dose (outputs at the same
/// times, so a paired contrast is defined) and, with `flood`, one whose dose no solve survives.
fn contrast_protocol(dir: &Path, flood: bool) -> String {
    let mut protocol = fixture_json("cohort.protocol.json");
    let experiments = protocol["experiments"].as_array_mut().unwrap();
    let dosed = experiments
        .iter()
        .find(|e| e["id"] == "dosed")
        .unwrap()
        .clone();
    let mut high = dosed.clone();
    high["id"] = serde_json::json!("dosed_high");
    high["interventions"][0]["action"]["amount"] = serde_json::json!(6.0);
    experiments.push(high);
    if flood {
        let mut flooded = dosed;
        flooded["id"] = serde_json::json!("flooded");
        flooded["interventions"][0]["action"]["amount"] = serde_json::json!(1e306);
        experiments.push(flooded);
    }
    write(&dir.join(format!("protocol-{flood}.json")), &protocol)
}

/// `qsp simulate --vpop`: every weighted VP simulated under the protocol, kept by its candidate,
/// with weighted summaries at every declared output, a paired contrast over the same VPs and a
/// derived metric's summaries; a VP that fails under an experiment keeps its weight and is said
/// on stderr; a contrast not written `EXPERIMENT:REFERENCE` is refused.
#[test]
fn a_vpop_is_simulated_with_quantiles_contrasts_and_metrics() {
    let dir = scratch("vpop-simulate");
    let vpop = dir.join("vpop.json");
    succeeded(&mantra(&[
        "qsp",
        "vpop",
        &fixture("cohort.ledger.ndjson"),
        &fixture("vpop.request.json"),
        "--output",
        vpop.to_str().unwrap(),
    ]));
    let metrics = metric_request(&dir);
    let protocol = contrast_protocol(&dir, false);
    let out = dir.join("simulation.json");
    let stderr = succeeded(&mantra(&[
        "qsp",
        "simulate",
        BINDING,
        &protocol,
        "--vpop",
        vpop.to_str().unwrap(),
        "--ledger",
        &fixture("cohort.ledger.ndjson"),
        "--quantiles",
        "0.1,0.5,0.9",
        "--contrast",
        "dosed_high:dosed",
        "--metrics",
        &metrics,
        "--threads",
        "1",
        "--output",
        out.to_str().unwrap(),
    ]));
    assert!(!stderr.contains("failed under this protocol"), "{stderr}");
    let simulation = read(&out);
    assert_eq!(
        simulation["schema_version"],
        "mantra.qsp-vpop-simulation/v1alpha1"
    );
    let weighted = read(&vpop)["weights"].as_array().unwrap().len();
    let vps = simulation["vps"].as_array().unwrap();
    assert_eq!(vps.len(), weighted);
    assert!(vps.iter().all(|vp| vp.get("failure").is_none()));
    let summaries = simulation["summaries"].as_array().unwrap();
    // One output of the equilibrium experiment and four of each dosed one.
    assert_eq!(summaries.len(), 9);
    for summary in summaries {
        assert_eq!(
            summary["quantiles"].as_array().unwrap().len(),
            3,
            "{summary}"
        );
    }
    // The paired contrast at each of the four shared output times.
    assert_eq!(simulation["contrasts"].as_array().unwrap().len(), 4);
    let metric_summaries = simulation["metric_summaries"].as_array().unwrap();
    assert!(metric_summaries
        .iter()
        .any(|m| m["experiment"] == "dosed_high" && m["metric"] == "cmax"));
    assert_eq!(simulation["metric_contrasts"].as_array().unwrap().len(), 1);

    let flooded = contrast_protocol(&dir, true);
    let out = dir.join("flooded.json");
    let stderr = succeeded(&mantra(&[
        "qsp",
        "simulate",
        BINDING,
        &flooded,
        "--vpop",
        vpop.to_str().unwrap(),
        "--ledger",
        &fixture("cohort.ledger.ndjson"),
        "--output",
        out.to_str().unwrap(),
    ]));
    assert!(
        stderr.contains(&format!(
            "{weighted} virtual patient(s) failed under this protocol; each keeps its weight"
        )),
        "{stderr}"
    );
    let simulation = read(&out);
    assert!(simulation["vps"]
        .as_array()
        .unwrap()
        .iter()
        .all(|vp| vp["failure"].as_str().unwrap().contains("flooded")));

    let stderr = refused(&mantra(&[
        "qsp",
        "simulate",
        BINDING,
        &fixture("cohort.protocol.json"),
        "--vpop",
        vpop.to_str().unwrap(),
        "--ledger",
        &fixture("cohort.ledger.ndjson"),
        "--contrast",
        "dosed",
    ]));
    assert!(
        stderr.contains("--contrast `dosed` is not EXPERIMENT:REFERENCE"),
        "{stderr}"
    );
}

/// The surrogate-screened cohort writes `qsp cohort`'s ledger format, its report counting every
/// candidate (screened ones as `surrogate_screened`) with the hold-out's error rates.
#[test]
fn a_surrogate_cohort_writes_its_ledger_and_hold_out_rates() {
    let dir = scratch("surrogate");
    let ledger = dir.join("ledger.ndjson");
    let out = dir.join("report.json");
    succeeded(&mantra(&[
        "qsp",
        "surrogate-cohort",
        BINDING,
        &fixture("sbi.protocol.json"),
        &fixture("surrogate.request.json"),
        "--ledger",
        ledger.to_str().unwrap(),
        "--threads",
        "1",
        "--output",
        out.to_str().unwrap(),
    ]));
    let report = read(&out);
    assert_eq!(
        report["schema_version"],
        "mantra.qsp-surrogate-cohort-report/v1alpha1"
    );
    let counted: u64 = report["counts"]
        .as_object()
        .unwrap()
        .values()
        .map(|v| v.as_u64().unwrap())
        .sum();
    assert_eq!(counted, 60);
    assert!(report["holdout"].is_object(), "{report}");
    let bytes = std::fs::read(&ledger).unwrap();
    assert_eq!(report["ledger_sha256"], sha256(&bytes));

    // With no margin for the surrogates' error (`z` below zero), the screen rejects hold-out
    // candidates the simulation accepts, and says the accepted VPs under-cover.
    let mut request = fixture_json("surrogate.request.json");
    request["surrogate"]["z"] = serde_json::json!(-1.0);
    let request = write(&dir.join("bold.request.json"), &request);
    let out = dir.join("bold.json");
    let stderr = succeeded(&mantra(&[
        "qsp",
        "surrogate-cohort",
        BINDING,
        &fixture("sbi.protocol.json"),
        &request,
        "--ledger",
        dir.join("bold.ndjson").to_str().unwrap(),
        "--output",
        out.to_str().unwrap(),
    ]));
    assert!(
        stderr.contains("the screen rejected plausible hold-out candidates"),
        "{stderr}"
    );
    assert!(read(&out)["holdout"]["false_reject_rate"].as_f64().unwrap() > 0.0);
}

/// ABC-SMC writes a sample of its named law with every generation's counts; a schedule its
/// particles cannot reach within their attempts ends `attempts_exhausted`, said on stderr; an
/// invalid request is refused by name.
#[test]
fn abc_writes_its_named_sample_and_says_when_attempts_run_out() {
    let dir = scratch("abc");
    let out = dir.join("abc.json");
    succeeded(&mantra(&[
        "qsp",
        "abc",
        BINDING,
        &fixture("sbi.protocol.json"),
        &fixture("abc.measurements.json"),
        &fixture("abc.request.json"),
        "--threads",
        "1",
        "--output",
        out.to_str().unwrap(),
    ]));
    let report = read(&out);
    assert_eq!(report["law"], "ApproximateBayesianComputationPosterior");
    assert_eq!(report["status"]["kind"], "completed");
    assert_eq!(report["generations"].as_array().unwrap().len(), 2);
    assert_eq!(report["particles"].as_array().unwrap().len(), 20);
    assert_eq!(report["final_tolerance"], 4.0);

    let mut request = fixture_json("abc.request.json");
    request["schedule"]["tolerances"] = serde_json::json!([1e-9]);
    request["max_attempts_per_particle"] = serde_json::json!(2);
    request["particles"] = serde_json::json!(2);
    let exhausted = write(&dir.join("exhausted.request.json"), &request);
    let out = dir.join("exhausted.json");
    let stderr = succeeded(&mantra(&[
        "qsp",
        "abc",
        BINDING,
        &fixture("sbi.protocol.json"),
        &fixture("abc.measurements.json"),
        &exhausted,
        "--output",
        out.to_str().unwrap(),
    ]));
    assert!(
        stderr.contains("a particle of generation 0 ran out of attempts"),
        "{stderr}"
    );
    assert_eq!(read(&out)["status"]["kind"], "attempts_exhausted");

    let mut request = fixture_json("abc.request.json");
    request["particles"] = serde_json::json!(1);
    let invalid = write(&dir.join("invalid.request.json"), &request);
    let stderr = refused(&mantra(&[
        "qsp",
        "abc",
        BINDING,
        &fixture("sbi.protocol.json"),
        &fixture("abc.measurements.json"),
        &invalid,
    ]));
    assert!(
        stderr.contains("an ABC request needs at least two particles"),
        "{stderr}"
    );
}

/// Global sensitivity of a protocol output and of a derived metric, each named as the supplied
/// quantity it explores, its points written; a target named neither way is refused.
#[test]
fn sensitivity_explores_an_output_or_a_metric_and_refuses_no_target() {
    let dir = scratch("sensitivity");
    let points = dir.join("points.ndjson");
    let out = dir.join("output.json");
    succeeded(&mantra(&[
        "qsp",
        "sensitivity",
        BINDING,
        &fixture("cohort.protocol.json"),
        &fixture("sensitivity.request.json"),
        "--experiment",
        "dosed",
        "--endpoint",
        "COMPLEX",
        "--time",
        "1.5",
        "--points",
        points.to_str().unwrap(),
        "--threads",
        "1",
        "--output",
        out.to_str().unwrap(),
    ]));
    let result = read(&out);
    let text = serde_json::to_string(&result).unwrap();
    assert!(text.contains("protocol_output:dosed/COMPLEX@1.5"));
    assert_eq!(result["exploration"]["denominators"]["failed"], 0);
    let rows = std::fs::read_to_string(&points).unwrap();
    // A header, then the Morris design's points: four trajectories of four points each.
    assert_eq!(rows.lines().count(), 1 + 4 * 4);

    let mut exploration = fixture_json("sensitivity.request.json");
    exploration["evaluands"][0]["supplied"]["name"] =
        serde_json::json!("derived_metric:dosed/cmax");
    let exploration = write(&dir.join("metric.request.json"), &exploration);
    let metrics = metric_request(&dir);
    let out = dir.join("metric.json");
    succeeded(&mantra(&[
        "qsp",
        "sensitivity",
        BINDING,
        &fixture("cohort.protocol.json"),
        &exploration,
        "--experiment",
        "dosed",
        "--metric",
        "cmax",
        "--metrics",
        &metrics,
        "--threads",
        "1",
        "--output",
        out.to_str().unwrap(),
    ]));
    let text = std::fs::read_to_string(&out).unwrap();
    assert!(text.contains("derived_metric:dosed/cmax"), "{text}");

    let stderr = refused(&mantra(&[
        "qsp",
        "sensitivity",
        BINDING,
        &fixture("cohort.protocol.json"),
        &fixture("sensitivity.request.json"),
        "--experiment",
        "dosed",
    ]));
    assert!(
        stderr.contains("name the target: --endpoint with --time, or --metric with --metrics"),
        "{stderr}"
    );
}
