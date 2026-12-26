//! `mantra fit --variational-step-check` (issue #484) through the binary: it sets the request's
//! `step_check`, the result records it, `same-draws` leaves the output alone, and the flag
//! without a request, or with one it is not defined for, is refused by name.

use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::{Command, Output};

fn fit(request: Option<&PathBuf>, extra: &[&str]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mantra"));
    command
        .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args([
            "fit",
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json",
            "--no-uncertainty",
            "--optimizer",
            "variational",
            "--population-objective",
            "gaussian-variational-bound",
        ]);
    if let Some(request) = request {
        command.arg("--variational-request").arg(request);
    }
    command.args(extra).output().unwrap()
}

fn refusal(output: &Output) -> String {
    assert!(!output.status.success());
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn the_step_check_is_the_request_s_field() {
    let dir = std::env::temp_dir().join(format!("mantra-step-check-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, draw_rule: &str| {
        let path = dir.join(name);
        let request = json!({"seed": 3, "family": {"kind": "structured"}, "draws": 8,
            "draw_rule": draw_rule, "schedule": {"kind": "joint", "optimizer": "adam"},
            "posterior_optimizer": "natural_gradient", "posterior_start": "prior",
            "iterations": 3, "gradient_tolerance": 1e-3, "posterior_tolerance": 1e-5,
            "evaluation_draws": 4});
        std::fs::write(&path, request.to_string()).unwrap();
        path
    };
    let fresh = write("fresh.json", "fresh");
    let flag = |value| ["--variational-step-check", value];
    let plain = fit(Some(&fresh), &[]);
    assert!(
        plain.status.success(),
        "{}",
        String::from_utf8_lossy(&plain.stderr)
    );
    // The run's own clock is all that may differ.
    let lines = |of: &Output| -> Vec<String> {
        let text = String::from_utf8(of.stdout.clone()).unwrap();
        let kept = text.lines().filter(|line| !line.contains("wall_seconds"));
        kept.map(str::to_string).collect()
    };
    let same = fit(Some(&fresh), &flag("same-draws"));
    assert_eq!(lines(&plain), lines(&same));
    let next: Value =
        serde_json::from_slice(&fit(Some(&fresh), &flag("next-draws")).stdout).unwrap();
    let plain: Value = serde_json::from_slice(&plain.stdout).unwrap();
    let find = |of: &Value, name: &str| of.to_string().contains(name);
    assert!(find(&next, r#""step_check":"next_draws""#) && !find(&plain, "step_check"));

    assert!(refusal(&fit(None, &flag("next-draws"))).contains("--variational-request"));
    let fixed = write("fixed.json", "fixed");
    let error = refusal(&fit(Some(&fixed), &flag("next-draws")));
    assert!(error.contains("the draws are `fixed`"), "{error}");
    std::fs::remove_dir_all(&dir).unwrap();
}
