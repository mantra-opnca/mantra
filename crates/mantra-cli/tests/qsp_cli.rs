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
