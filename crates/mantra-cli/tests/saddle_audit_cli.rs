//! `mantra fit --saddle-*` (issue #286): the saddle audit reaches the fit, is recorded in the
//! result and the hashed bundle configuration only when declared, and a request the fit cannot
//! honour is refused by name.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn run_fit(extra: &[&str]) -> std::process::Output {
    let mut args = vec![
        "fit",
        MODEL,
        EVENTS,
        "--max-iterations",
        "30",
        "--no-uncertainty",
        "--quiet",
    ];
    args.extend_from_slice(extra);
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(&args)
        .output()
        .unwrap()
}

fn result(extra: &[&str]) -> Value {
    let output = run_fit(extra);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

/// Fails under: the flags not reaching `FitConfig`, and a minimum the audit moves or calls a
/// saddle.
#[test]
fn a_declared_audit_reports_the_converged_minimum_without_moving_it() {
    let plain = result(&[]);
    assert!(plain.get("saddle_audit").is_none());
    let audited = result(&[
        "--saddle-policy",
        "escape",
        "--saddle-metric",
        "unit-reference",
    ]);
    let report = &audited["saddle_audit"];
    assert_eq!(report["request"]["policy"], "escape");
    assert_eq!(report["request"]["metric"]["kind"], "unit_reference");
    assert_eq!(report["resets_attempted"], 0);
    assert_eq!(report["outcome"], "no_negative_curvature_to_tolerance");
    assert_eq!(audited["objective"], plain["objective"]);
    assert_eq!(audited["model"], plain["model"]);
}

/// Fails under: a request recorded in the result but not in the bundle's hashed configuration,
/// or a default configuration that grows a key (the golden bundle would change).
#[test]
fn the_bundle_configuration_records_the_audit_only_when_declared() {
    let bundle = |label: &str, extra: &[&str]| -> Value {
        let dir = std::env::temp_dir().join(format!(
            "mantra-saddle-audit-{label}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut args = vec!["--bundle", dir.to_str().unwrap(), "--overwrite"];
        args.extend_from_slice(extra);
        let output = run_fit(&args);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let configuration = fs::read(dir.join("configuration.json")).unwrap();
        let _ = fs::remove_dir_all(&dir);
        serde_json::from_slice(&configuration).unwrap()
    };
    assert!(bundle("default", &[]).get("saddle_audit").is_none());
    let declared = bundle(
        "declared",
        &["--saddle-policy", "audit", "--saddle-metric", "information"],
    );
    assert_eq!(declared["saddle_audit"]["policy"], "audit");
    assert_eq!(declared["saddle_audit"]["metric"]["kind"], "information");
}

/// Fails under: an undeclared metric that is not the unit-reference one.
#[test]
fn an_undeclared_metric_is_the_unit_reference_one() {
    let audited = result(&["--saddle-policy", "audit"]);
    let report = &audited["saddle_audit"];
    assert!(report["request"].get("metric").is_none());
    assert_eq!(report["resolved"]["metric"]["kind"], "unit_reference");
    assert_eq!(report["audits"][0]["metric"]["kind"], "unit_reference");
}

/// Fails under: a knob silently ignored, and a fitter with no audit accepting the request.
#[test]
fn a_request_the_fit_cannot_honour_is_refused_by_name() {
    let refused = |extra: &[&str], needle: &str| {
        let output = run_fit(extra);
        assert!(!output.status.success(), "{extra:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(needle), "{extra:?}: {stderr}");
    };
    refused(
        &[
            "--saddle-policy",
            "audit",
            "--saddle-metric",
            "unit-reference",
            "--saddle-max-resets",
            "2",
        ],
        "has no effect under policy audit",
    );
    refused(
        &["--saddle-metric", "information", "--saddle-scale", "CL=1"],
        "unit-reference",
    );
    refused(
        &[
            "--saddle-policy",
            "escape",
            "--saddle-metric",
            "unit-reference",
            "--optimizer",
            "joint-simultaneous",
        ],
        "issue #286",
    );
}
