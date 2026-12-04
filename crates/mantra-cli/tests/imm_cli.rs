//! `mantra imm` (issue #293, `docs/segmented-iov.md` section 10): the sequential IMM over an NPAG
//! stage's support, run on the committed fixtures of `validation/segmented_iov`, and a request that
//! names another support refused by name.

use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const FIXTURES: &str = "validation/segmented_iov/fixtures";

fn run(request: &str) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "imm",
            &format!("{FIXTURES}/imm.model.json"),
            &format!("{FIXTURES}/imm.events.json"),
            "--imm-request",
            request,
            "--support-distribution",
            &format!("{FIXTURES}/imm.support-stage.json"),
        ])
        .output()
        .unwrap()
}

#[test]
fn the_filter_runs_over_the_named_support_and_another_is_refused() {
    let output = run(&format!("{FIXTURES}/imm.imm-request.json"));
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["schema_version"], "mantra.imm-report/v1alpha1");
    assert!(report["failed_subjects"].as_array().unwrap().is_empty());
    for subject in report["subjects"].as_array().unwrap() {
        for update in subject["updates"].as_array().unwrap() {
            let total: f64 = update["probabilities"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| p.as_f64().unwrap())
                .sum();
            assert!((total - 1.0).abs() < 1e-12);
        }
    }
    // The same request naming another digest.
    let mut request: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root().join(FIXTURES).join("imm.imm-request.json")).unwrap(),
    )
    .unwrap();
    request["support_digest"] = serde_json::json!("sha256:0000");
    let path = std::env::temp_dir().join(format!("mantra-imm-{}.json", std::process::id()));
    std::fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
    let output = run(path.to_str().unwrap());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(stderr.contains("names support sha256:0000"), "{stderr}");
    std::fs::remove_file(&path).ok();
}
