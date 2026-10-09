//! The conditional-Hessian audit on the command line (issue #271): every `fit*` command carries
//! the audit in its result, says a finding on stderr, takes the audit's threshold as a flag, and
//! takes the opt-in stop as a stopping-policy flag.

use serde_json::Value;
use std::process::{Command, Output};

struct Case {
    command: &'static str,
    model: &'static str,
    events: &'static str,
    block_kind: &'static str,
}

const CASES: [Case; 4] = [
    Case {
        command: "fit",
        model: "validation/basic/fixtures/simple_initial.model.json",
        events: "validation/basic/fixtures/simple_population.events.json",
        block_kind: "subject",
    },
    Case {
        command: "fit-occasion",
        model: "fixtures/one_compartment_oral_iov_formulation.model.json",
        events: "fixtures/one_compartment_oral_iov.events.json",
        block_kind: "subject_with_occasions",
    },
    Case {
        command: "fit-group",
        model: "fixtures/one_compartment_iv_bolus_group_only.model.json",
        events: "fixtures/one_compartment_iv_bolus_group_iov.events.json",
        block_kind: "group",
    },
    Case {
        command: "fit-group-occasion",
        model: "fixtures/one_compartment_iv_bolus_group_iov.model.json",
        events: "fixtures/one_compartment_iv_bolus_group_iov.events.json",
        block_kind: "group_with_occasions",
    },
];

fn run(case: &Case, extra: &[&str]) -> Output {
    let mut args = vec![
        case.command,
        case.model,
        case.events,
        "--max-iterations",
        "2",
        "--no-uncertainty",
    ];
    args.extend_from_slice(extra);
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args(args)
        .output()
        .unwrap()
}

fn result(output: &Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

/// With the threshold above every eigenvalue each command lists its blocks, of its own kind, and
/// warns on stderr with the finding's own message; the result is otherwise the fit it would have
/// written anyway.
#[test]
fn every_fit_command_reports_its_audit_and_warns_on_stderr() {
    for case in &CASES {
        let plain = run(case, &["--conditional-hessian-flag-below", "0"]);
        let silent = result(&plain);
        assert!(
            silent.get("conditional_hessian_audit").is_none(),
            "{}",
            case.command
        );
        assert!(
            !String::from_utf8_lossy(&plain.stderr).contains("conditional Hessian"),
            "{}",
            case.command
        );

        let listed = run(case, &["--conditional-hessian-flag-below", "1e300"]);
        let mut fit = result(&listed);
        let audit = fit
            .as_object_mut()
            .unwrap()
            .remove("conditional_hessian_audit")
            .unwrap_or_else(|| panic!("{}: no audit", case.command));
        assert_eq!(audit["block_kind"], case.block_kind, "{}", case.command);
        assert_eq!(audit["flag_below"], 1e300);
        assert_eq!(audit["audited_blocks"], audit["total_blocks"]);
        assert_eq!(
            audit["flagged"].as_array().unwrap().len() as u64,
            audit["total_blocks"].as_u64().unwrap()
        );
        let message = audit["message"].as_str().unwrap();
        assert_eq!(
            String::from_utf8_lossy(&listed.stderr).trim(),
            format!("warning: {message}"),
            "{}",
            case.command
        );
        // The message is also the last boundary diagnostic; nothing else differs.
        assert_eq!(
            fit["boundary_diagnostics"].as_array_mut().unwrap().pop(),
            Some(Value::from(message))
        );
        assert_eq!(fit, silent, "{}", case.command);
    }
}

/// The opt-in stop reaches every fitter: declared above every block, the fit ends where it
/// started with the block in its trace.
#[test]
fn every_fit_command_takes_the_opt_in_stop() {
    for case in &CASES {
        let stopped = result(&run(
            case,
            &[
                "--conditional-hessian-stop-below",
                "1e300",
                "--conditional-hessian-flag-below",
                "0",
            ],
        ));
        assert_eq!(stopped["converged"], false, "{}", case.command);
        let trace = stopped["iterations"].as_array().unwrap();
        assert_eq!(trace.len(), 1, "{}", case.command);
        assert_eq!(
            trace[0]["rejection_reason"], "conditional-hessian-nearly-singular",
            "{}",
            case.command
        );
        assert_eq!(
            stopped["stopping_policy"]["conditional_hessian_stop_below"],
            1e300
        );
    }
}

/// A threshold that is not a usable number is an error before the fit runs, by name.
#[test]
fn an_unusable_threshold_is_refused_by_name() {
    for (flag, name) in [
        (
            "--conditional-hessian-flag-below",
            "conditional_hessian_flag_below",
        ),
        (
            "--conditional-hessian-stop-below",
            "conditional_hessian_stop_below",
        ),
    ] {
        let output = run(&CASES[0], &[flag, "NaN"]);
        assert!(!output.status.success());
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(name),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
