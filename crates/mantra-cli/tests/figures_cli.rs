//! Plotsets and figures in a project (issue #87, slice 4): a plotset recorded and drawn from the
//! project's runs, unchanged plots left alone, lifecycle moves forward only, every figure verified
//! by drawing it again, a detached copy traced to its manifest, and a tampered one named.

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-figures-{label}-{}", std::process::id()));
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

fn json_of(args: &[&str]) -> Value {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}\n{}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn failure(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(
        !output.status.success(),
        "mantra {} succeeded",
        args.join(" ")
    );
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn s(path: &Path) -> String {
    path.display().to_string()
}

/// A project holding the committed fit bundle and a simulation of its fitted model.
fn project(label: &str) -> (PathBuf, PathBuf) {
    let dir = scratch(label);
    let project = dir.join("project");
    let golden = root().join("validation/plotting/fixtures/golden_bundle");
    let simulation = dir.join("simulation");
    json_of(&["project", "init", &s(&project), "--name", "figures"]);
    json_of(&[
        "project",
        "record-attempt",
        "--project",
        &s(&project),
        "--bundle",
        &s(&golden),
        "--name",
        "fit",
    ]);
    let output = mantra(&[
        "simulate",
        &s(&golden.join("model/package.json")),
        &s(&golden.join("events.json")),
        "--fit",
        &s(&golden),
        "--replicates",
        "20",
        "--seed",
        "87",
        "--bundle",
        &s(&simulation),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    json_of(&[
        "project",
        "record-attempt",
        "--project",
        &s(&project),
        "--bundle",
        &s(&simulation),
        "--name",
        "sim",
    ]);
    (dir, project)
}

#[test]
fn a_plotset_is_drawn_from_the_projects_runs_and_its_figures_verify_move_and_resolve() {
    let (dir, project) = project("flow");
    let p = s(&project);
    let starter = dir.join("starter.json");
    let output = mantra(&[
        "project",
        "starter-plotset",
        "--project",
        &p,
        "--fit",
        "fit",
        "--simulation",
        "sim",
        "--vpc-request",
        &s(&root().join("validation/vpc/fixtures/requests/vpc.json")),
        "--output",
        &s(&starter),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let checked = json_of(&["project", "validate-plotset", "--project", &p, &s(&starter)]);
    assert_eq!(checked["valid"], true, "{checked}");
    let plotset = json_of(&[
        "project",
        "add-plotset",
        "--project",
        &p,
        &s(&starter),
        "--name",
        "diag",
    ]);
    assert!(plotset["plotset_id"].as_str().unwrap().starts_with("pls:"));
    // A pinned source keeps the attempt it names.
    assert_eq!(plotset["sources"]["fit"]["kind"], "attempt");

    let exports = dir.join("exports");
    let rendered = json_of(&[
        "project",
        "render-plotset",
        "--project",
        &p,
        "diag",
        "--export-dir",
        &s(&exports),
    ]);
    let plots = rendered["plots"].as_array().unwrap();
    assert_eq!(rendered["failed"], 0, "{rendered}");
    assert_eq!(rendered["written"].as_u64().unwrap(), plots.len() as u64);
    let names: Vec<&str> = plots.iter().map(|p| p["plot"].as_str().unwrap()).collect();
    for expected in ["observations", "cwres-qq", "trace", "forest", "vpc"] {
        assert!(names.contains(&expected), "{names:?}");
    }
    assert!(exports.join("vpc.png").is_file() && exports.join("vpc.svg").is_file());

    // Drawn again with nothing changed, every plot is unchanged and nothing is recorded.
    let again = json_of(&["project", "render-plotset", "--project", &p, "diag"]);
    assert_eq!(again["unchanged"].as_u64().unwrap(), plots.len() as u64);
    assert_eq!(again["written"], 0);
    // A rendering patch changes how it is drawn: a new draft supersedes the old one.
    let patch = dir.join("print.json");
    fs::write(&patch, json!({"footer": {"separator": " | "}}).to_string()).unwrap();
    let patched = json_of(&[
        "project",
        "render-plotset",
        "--project",
        &p,
        "diag",
        "--plot",
        "trace",
        "--theme-patch",
        &s(&patch),
    ]);
    let trace = &patched["plots"][0];
    assert_eq!(trace["outcome"], "written");
    let first_trace = plots.iter().find(|p| p["plot"] == "trace").unwrap();
    assert_eq!(trace["supersedes"], first_trace["figure_id"]);

    // The VPC's figure: the check's summary and the request document are objects it names.
    let vpc = plots.iter().find(|p| p["plot"] == "vpc").unwrap();
    let vpc_id = vpc["figure_id"].as_str().unwrap().to_string();
    let short = vpc["short_id"].as_str().unwrap().to_string();
    assert_eq!(short.len(), "fig:".len() + 12);
    let manifest = json_of(&["project", "show", "--project", &p, &vpc_id]);
    assert_eq!(manifest["check"]["command"], "vpc");
    assert!(manifest["documents"]["vpc_request"]["hex"].is_string());
    assert_eq!(manifest["lifecycle"], "draft");
    assert_eq!(manifest["sources"].as_array().unwrap().len(), 2);
    // The footer prints the short id, and the SVG names the whole one.
    let svg = fs::read_to_string(exports.join("vpc.svg")).unwrap();
    assert!(svg.contains(&format!("figure {short}")));
    assert!(svg.contains(&format!("\"figure_id\":\"{vpc_id}\"")));
    assert!(svg.contains("watermark: DRAFT"));

    // Lifecycle: forward only, each move a new figure superseding the last.
    let reviewed = json_of(&[
        "project",
        "figure-status",
        "--project",
        &p,
        &short,
        "--to",
        "reviewed",
        "--note",
        "intervals checked",
    ]);
    assert_eq!(reviewed["supersedes"], vpc_id.as_str());
    assert!(failure(&[
        "project",
        "figure-status",
        "--project",
        &p,
        &short,
        "--to",
        "final"
    ])
    .contains("is superseded by"));
    let reviewed_id = reviewed["figure_id"].as_str().unwrap();
    let final_figure = json_of(&[
        "project",
        "figure-status",
        "--project",
        &p,
        reviewed_id,
        "--to",
        "final",
        "--name",
        "vpc-final",
    ]);
    assert!(failure(&[
        "project",
        "figure-status",
        "--project",
        &p,
        "vpc-final",
        "--to",
        "reviewed"
    ])
    .contains("moves forward only"));
    let listing = json_of(&["project", "figures", "--project", &p]);
    let current_vpc: Vec<&Value> = listing["figures"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|f| f["plot"] == "vpc")
        .collect();
    assert_eq!(current_vpc.len(), 1);
    assert_eq!(current_vpc[0]["lifecycle"], "final");
    assert_eq!(current_vpc[0]["figure_id"], final_figure["figure_id"]);

    // A final figure carries no watermark; its export is traced back from a detached copy.
    let copy = dir.join("detached.svg");
    json_of(&[
        "project",
        "export-figure",
        "--project",
        &p,
        "vpc-final",
        "--format",
        "svg",
        "--output",
        &s(&copy),
    ]);
    let final_svg = fs::read_to_string(&copy).unwrap();
    assert!(!final_svg.contains("id=\"watermark\""));
    assert!(final_svg.contains("· final ·"));
    let resolved = json_of(&[
        "project",
        "resolve-figure",
        "--project",
        &p,
        "--file",
        &s(&copy),
    ]);
    assert_eq!(resolved["by"], "bytes");
    assert_eq!(resolved["figure_id"], final_figure["figure_id"]);
    let altered = dir.join("altered.svg");
    fs::write(
        &altered,
        final_svg.replace("· final ·", "· final, approved ·"),
    )
    .unwrap();
    let traced = json_of(&[
        "project",
        "resolve-figure",
        "--project",
        &p,
        "--file",
        &s(&altered),
    ]);
    assert_eq!(traced["by"], "embedded id");
    assert_eq!(traced["file_matches"], false);
    let refused = failure(&[
        "project",
        "verify-figure",
        "--project",
        &p,
        "vpc-final",
        "--file",
        &s(&altered),
    ]);
    assert!(refused.contains("it was altered"), "{refused}");

    // Every figure draws again to its own bytes, and the project verifies whole.
    let verified = json_of(&["project", "verify-figure", "--project", &p]);
    assert_eq!(verified["valid"], true, "{verified}");
    let store = json_of(&["project", "verify", "--project", &p]);
    assert_eq!(store["valid"], true);
    assert!(store["counts"]["figures"].as_u64().unwrap() >= plots.len() as u64 + 3);

    // A tampered export is named by both verifications.
    let export = final_figure["exports"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["format"] == "svg")
        .unwrap();
    let hex = export["digest"]["hex"].as_str().unwrap();
    let object = project.join("objects/sha256").join(&hex[..2]).join(hex);
    let mut permissions = fs::metadata(&object).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    permissions.set_readonly(false);
    fs::set_permissions(&object, permissions).unwrap();
    fs::write(&object, final_svg.replace("· final ·", "· draft ·")).unwrap();
    let tampered = failure(&["project", "verify-figure", "--project", &p, "vpc-final"]);
    assert!(tampered.contains("is altered"), "{tampered}");
    let store = json_of_failure(&["project", "verify", "--project", &p]);
    assert_eq!(store["valid"], false);
    let _ = fs::remove_dir_all(&dir);
}

fn json_of_failure(args: &[&str]) -> Value {
    let output = mantra(args);
    assert!(!output.status.success());
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn a_plotset_that_names_no_builder_an_unknown_input_or_a_backward_source_is_refused_by_name() {
    let (dir, project) = project("refusals");
    let p = s(&project);
    let document = |plots: Value, sources: Value| {
        let path = dir.join("plotset.json");
        fs::write(
            &path,
            json!({
                "schema_version": "mantra.plotset/v1alpha1",
                "name": "checks",
                "sources": sources,
                "plots": plots,
            })
            .to_string(),
        )
        .unwrap();
        path
    };
    let fit = json!({"fit": {"kind": "ref", "name": "fit"}});
    let refused = |path: &Path| {
        let output = mantra(&["project", "validate-plotset", "--project", &p, &s(path)]);
        assert!(!output.status.success());
        let report: Value = serde_json::from_slice(&output.stdout).unwrap();
        report["problems"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_str().unwrap().to_string())
            .collect::<Vec<_>>()
            .join("\n")
    };
    let problems = refused(&document(
        json!([{"name": "drawn", "builder": "render", "arguments": [{"source": "fit"}]}]),
        fit.clone(),
    ));
    assert!(problems.contains("draws or checks a figure"), "{problems}");
    let problems = refused(&document(
        json!([{"name": "obs", "builder": "observations",
                "arguments": [{"source": "fit"}, "--no-such-flag"]}]),
        fit.clone(),
    ));
    assert!(problems.contains("--no-such-flag"), "{problems}");
    let problems = refused(&document(
        json!([{"name": "obs", "builder": "observations",
                "arguments": [{"source": "fit"}, "--output", "x.json"]}]),
        fit.clone(),
    ));
    assert!(
        problems.contains("`--output` is the rendering's to give"),
        "{problems}"
    );
    let problems = refused(&document(
        json!([{"name": "obs", "builder": "observations", "arguments": [{"source": "other"}]}]),
        fit.clone(),
    ));
    assert!(
        problems.contains("no source `other` is declared"),
        "{problems}"
    );
    let problems = refused(&document(
        json!([{"name": "obs", "builder": "observations", "arguments": [{"source": "fit"}]}]),
        json!({"fit": {"kind": "run", "run": "run-not-here"}}),
    ));
    assert!(
        problems.contains("run run-not-here is not in the project"),
        "{problems}"
    );

    // A ref that names no run is refused when the plot is drawn, with the others still drawn.
    let path = document(
        json!([
            {"name": "trace", "builder": "trace", "arguments": [{"source": "fit"}]},
            {"name": "gone", "builder": "shrinkage", "arguments": [{"source": "missing"}]}
        ]),
        json!({"fit": {"kind": "ref", "name": "fit"}, "missing": {"kind": "ref", "name": "nowhere"}}),
    );
    json_of(&[
        "project",
        "add-plotset",
        "--project",
        &p,
        &s(&path),
        "--name",
        "checks",
    ]);
    let output = mantra(&["project", "render-plotset", "--project", &p, "checks"]);
    assert!(!output.status.success());
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["written"], 1);
    assert_eq!(report["failed"], 1);
    let gone = &report["plots"][1];
    assert_eq!(gone["outcome"], "failed");
    assert!(
        gone["reason"].as_str().unwrap().contains("no ref nowhere"),
        "{gone}"
    );
    let _ = fs::remove_dir_all(&dir);
}
