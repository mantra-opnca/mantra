//! `mantra search-covariates` (issue #365): the conventional COSSAC on exact refits from a
//! committed fit names its estimator, its chains and the group it selected; the report is the
//! same at every thread count; and a request the exact backend cannot honour is refused by name.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MODEL: &str = "validation/covariates/fixtures/initial_naive.model.json";
const EVENTS: &str = "validation/covariates/fixtures/population.events.json";
const FIT: &str = "validation/covariates/reports/fit_naive.json";
const REQUEST: &str = "fixtures/screening/wt_covariates.covariate-search-request.json";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-covariate-search-cli-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn search(request: &str, threads: &str, output: &Path) -> Output {
    mantra(&[
        "search-covariates",
        MODEL,
        EVENTS,
        "--fit-result",
        FIT,
        "--request",
        request,
        "--threads",
        threads,
        "--output",
        output.to_str().unwrap(),
    ])
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

#[test]
fn a_search_from_a_fit_result_is_the_same_at_every_thread_count() {
    let dir = scratch("threads");
    let mut reports = Vec::new();
    for threads in ["1", "2", "8"] {
        let output = dir.join(format!("report-{threads}.json"));
        let run = search(REQUEST, threads, &output);
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        reports.push(fs::read(&output).unwrap());
    }
    assert!(reports.windows(2).all(|pair| pair[0] == pair[1]));
    // `--bundle` (issue #380) holds the same report beside its request and the base fit.
    let bundle = dir.join("bundle");
    let run = mantra(&[
        "search-covariates",
        MODEL,
        EVENTS,
        "--fit-result",
        FIT,
        "--request",
        REQUEST,
        "--threads",
        "2",
        "--bundle",
        bundle.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let manifest: Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(manifest["command"], "search-covariates");
    assert_eq!(manifest["status"], "success");
    let kinds: Vec<&str> = manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["kind"].as_str().unwrap())
        .collect();
    for kind in [
        "covariate_search_report",
        "covariate_search_request",
        "fit_estimates",
    ] {
        assert!(kinds.contains(&kind), "{kind} among {kinds:?}");
    }
    assert_eq!(
        fs::read(bundle.join("covariate-search.json")).unwrap(),
        reports[0]
    );
    let verified = mantra(&["verify-bundle", bundle.to_str().unwrap()]);
    assert!(verified.status.success());
    let report = read(&dir.join("report-1.json"));
    assert_eq!(report["schema_version"], "mantra.covariate-search/v1alpha1");
    assert_eq!(report["method"], "cossac");
    assert_eq!(report["objective"], "LaplaceContinuous");
    assert_eq!(report["selected_groups"], serde_json::json!(["CL_i~WT"]));
    assert_eq!(report["failed_fits"], 0);
    // Volume has no random effect in this model: its group has no test and is tried stepwise
    // once the sample-based search has ended.
    let steps = report["steps"].as_array().unwrap();
    let last = steps.last().unwrap();
    assert_eq!(last["phase"], "forward_without_variability");
    assert!(last["candidates"][0]["change"]
        .as_str()
        .unwrap()
        .starts_with("V_i~WT"));
    assert!(last.get("chosen").is_none());
    let sampler = &report["samplers"][0];
    assert_eq!(sampler["replicates"], 10);
    assert_eq!(sampler["failed_proposals"], 0);
}

#[test]
fn a_request_an_exact_search_cannot_honour_is_refused_by_name() {
    let dir = scratch("refusals");
    let mut request = read(&root().join(REQUEST));
    request["candidates"]["missing"] = serde_json::json!({"rule": "marginalize"});
    let path = dir.join("marginalize.json");
    fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
    let run = search(path.to_str().unwrap(), "1", &dir.join("out.json"));
    assert!(!run.status.success());
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(stderr.contains("marginalize"), "{stderr}");

    let mut request = read(&root().join(REQUEST));
    request["schema_version"] = "mantra.postre-request/v1alpha1".into();
    let path = dir.join("schema.json");
    fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
    let run = search(path.to_str().unwrap(), "1", &dir.join("out.json"));
    assert!(!run.status.success());
    assert!(
        String::from_utf8_lossy(&run.stderr).contains("mantra.covariate-search-request/v1alpha1")
    );
}
