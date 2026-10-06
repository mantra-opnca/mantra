//! The declared stopping and step-acceptance policy (issue #263) on every `fit*` command: a flag
//! reaches the fitter (the capped radius shows in the trace), is stated in the result and the
//! bundle's `configuration.json`, and is rejected rather than ignored where the command cannot
//! honor it.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// One command, its fixtures, and the flags that make it cheap.
struct Case {
    command: &'static str,
    model: &'static str,
    events: &'static str,
}

const CASES: [Case; 4] = [
    Case {
        command: "fit",
        model: "validation/basic/fixtures/simple_initial.model.json",
        events: "validation/basic/fixtures/simple_population.events.json",
    },
    Case {
        command: "fit-occasion",
        model: "fixtures/one_compartment_oral_iov_formulation.model.json",
        events: "fixtures/one_compartment_oral_iov.events.json",
    },
    Case {
        command: "fit-group",
        model: "fixtures/one_compartment_iv_bolus_group_only.model.json",
        events: "fixtures/one_compartment_iv_bolus_group_iov.events.json",
    },
    Case {
        command: "fit-group-occasion",
        model: "fixtures/one_compartment_iv_bolus_group_iov.model.json",
        events: "fixtures/one_compartment_iv_bolus_group_iov.events.json",
    },
];

fn run(case: &Case, extra: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            case.command,
            case.model,
            case.events,
            "--max-iterations",
            "2",
            "--no-uncertainty",
        ])
        .args(extra)
        .output()
        .unwrap()
}

fn largest_radius(result: &Value) -> f64 {
    result["iterations"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|entry| entry["trust_region_radius"].as_f64())
        .fold(0.0, f64::max)
}

/// Fails under: the flags not reaching `FitConfig::stopping` (the radius stays 1), a result that
/// does not state a declared policy, or a default run that states one.
#[test]
fn every_fit_command_runs_and_states_a_declared_policy() {
    for case in &CASES {
        let default = run(case, &[]);
        assert!(
            default.status.success(),
            "{}: {}",
            case.command,
            String::from_utf8_lossy(&default.stderr)
        );
        let default: Value = serde_json::from_slice(&default.stdout).unwrap();
        assert!(default.get("stopping_policy").is_none(), "{}", case.command);
        assert!(largest_radius(&default) >= 1.0, "{}", case.command);

        let declared = run(
            case,
            &[
                "--radius-max",
                "0.25",
                "--acceptance-ratio",
                "0.01",
                "--plateau-objective",
                "relative",
                "--plateau-step-gate",
                "1e-3",
            ],
        );
        assert!(
            declared.status.success(),
            "{}: {}",
            case.command,
            String::from_utf8_lossy(&declared.stderr)
        );
        let declared: Value = serde_json::from_slice(&declared.stdout).unwrap();
        let policy = &declared["stopping_policy"];
        assert_eq!(policy["radius_max"], 0.25, "{}", case.command);
        assert_eq!(policy["acceptance_ratio"], 0.01);
        assert_eq!(policy["plateau_objective"], "relative");
        assert_eq!(policy["plateau_step_gate"]["below"], 1e-3);
        assert!(largest_radius(&declared) <= 0.25, "{}", case.command);
    }
}

/// Fails under: an Armijo rule silently ignored by a command that runs no line search.
#[test]
fn every_fit_command_rejects_an_armijo_rule_it_cannot_honor() {
    for case in &CASES {
        let output = run(case, &["--armijo-c1", "0.1"]);
        assert!(!output.status.success(), "{}", case.command);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("armijo_c1") && stderr.contains("#263"),
            "{}: {stderr}",
            case.command
        );
    }
}

/// Fails under: `mantra fit` accepting trust-region rules for a line-search optimizer, or not
/// passing the Armijo rules to it.
#[test]
fn fit_routes_each_rule_to_the_family_that_reads_it() {
    let case = &CASES[0];
    let output = run(case, &["--optimizer", "bfgs", "--acceptance-ratio", "0.1"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("acceptance_ratio"));

    let output = run(
        case,
        &[
            "--optimizer",
            "bfgs",
            "--armijo-max-trials",
            "2",
            "--armijo-c1",
            "0.1",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["stopping_policy"]["armijo_max_trials"], 2);
    assert_eq!(result["stopping_policy"]["armijo_c1"], 0.1);

    let output = run(case, &["--plateau-step-gate", "fast"]);
    assert!(!output.status.success());
}

/// Fails under: a policy that is in the result but not in the hashed bundle configuration, or a
/// default configuration that grows a `stopping` key (the golden bundle would change).
#[test]
fn the_bundle_configuration_records_the_policy_only_when_declared() {
    let case = &CASES[0];
    let bundle = |label: &str, extra: &[&str]| -> Value {
        let dir = std::env::temp_dir().join(format!(
            "mantra-stopping-policy-{label}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut args = vec!["--bundle", dir.to_str().unwrap(), "--overwrite"];
        args.extend_from_slice(extra);
        let output = run(case, &args);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let configuration = fs::read(dir.join("configuration.json")).unwrap();
        let _ = fs::remove_dir_all(&dir);
        serde_json::from_slice(&configuration).unwrap()
    };
    assert!(bundle("default", &[]).get("stopping").is_none());
    let declared = bundle("declared", &["--plateau-step-gate", "none"]);
    assert_eq!(declared["stopping"]["plateau_step_gate"], "disabled");
}

/// Fails under: a flag missing from a command's help.
#[test]
fn every_fit_command_advertises_the_policy_flags() {
    for case in &CASES {
        let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
            .current_dir(root())
            .args([case.command, "--help"])
            .output()
            .unwrap();
        let help = String::from_utf8_lossy(&output.stdout);
        for flag in [
            "--plateau-objective",
            "--plateau-step-gate",
            "--acceptance-ratio",
            "--radius-min",
            "--radius-max",
            "--armijo-c1",
            "--armijo-backtrack",
            "--armijo-max-trials",
        ] {
            assert!(help.contains(flag), "{} help lacks {flag}", case.command);
        }
    }
}
