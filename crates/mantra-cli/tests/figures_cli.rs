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

/// `project show`'s manifest, from its `mantra.project-show/v1alpha1` document (issue #430).
fn manifest(args: &[&str]) -> Value {
    let shown = json_of(args);
    assert_eq!(shown["schema_version"], "mantra.project-show/v1alpha1");
    assert!(shown["payloads"].is_null(), "no --payloads, no payloads");
    shown["manifest"].clone()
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
    let manifest = manifest(&["project", "show", "--project", &p, &vpc_id]);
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

/// A scene in a plotset (issue #361): its HTML page recorded beside its SVG, verified by drawing
/// it again, exported, and traced back from a detached copy by its bytes or by the id in its head.
#[test]
fn a_surface_plotset_records_its_html_page_and_a_copy_traces_back_to_it() {
    let dir = scratch("surface");
    let project = dir.join("project");
    let p = s(&project);
    json_of(&["project", "init", &p, "--name", "surfaces"]);
    json_of(&[
        "project",
        "record-attempt",
        "--project",
        &p,
        "--bundle",
        &s(&root().join("validation/surfaces/fixtures/objective.bundle")),
        "--name",
        "objective",
    ]);
    let plotset = dir.join("surfaces.plotset.json");
    fs::write(
        &plotset,
        json!({
            "schema_version": "mantra.plotset/v1alpha1",
            "name": "surfaces",
            "theme": {"base": "light"},
            "size": {"width": 720.0, "height": 480.0, "dpi": 96.0},
            "formats": ["svg", "html"],
            "sources": {"exploration": {"kind": "ref", "name": "objective"}},
            "plots": [{
                "name": "objective",
                "builder": "surface",
                "arguments": [{"source": "exploration"}, "--elevation", "35"]
            }]
        })
        .to_string(),
    )
    .unwrap();
    let checked = json_of(&["project", "validate-plotset", "--project", &p, &s(&plotset)]);
    assert_eq!(checked["valid"], true, "{checked}");
    json_of(&[
        "project",
        "add-plotset",
        "--project",
        &p,
        &s(&plotset),
        "--name",
        "surfaces",
    ]);
    let exports = dir.join("exports");
    let rendered = json_of(&[
        "project",
        "render-plotset",
        "--project",
        &p,
        "surfaces",
        "--export-dir",
        &s(&exports),
    ]);
    assert_eq!(rendered["failed"], 0, "{rendered}");
    let figure_id = rendered["plots"][0]["figure_id"]
        .as_str()
        .unwrap()
        .to_string();
    let page = fs::read_to_string(exports.join("objective.html")).unwrap();
    assert!(page.contains(&format!(
        "<meta name=\"mantra:figure\" content=\"{figure_id}\">"
    )));
    let svg = fs::read_to_string(exports.join("objective.svg")).unwrap();
    assert!(page.contains(svg.trim_start_matches("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n")));
    let manifest = manifest(&["project", "show", "--project", &p, &figure_id]);
    let formats: Vec<&str> = manifest["exports"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["format"].as_str().unwrap())
        .collect();
    assert_eq!(formats, ["svg", "html"]);
    // Drawn again, the page is its own bytes; a copy is traced by them, an altered one by its id.
    let verified = json_of(&["project", "verify-figure", "--project", &p]);
    assert_eq!(verified["valid"], true, "{verified}");
    let copy = dir.join("detached.html");
    json_of(&[
        "project",
        "export-figure",
        "--project",
        &p,
        &figure_id,
        "--format",
        "html",
        "--output",
        &s(&copy),
    ]);
    assert_eq!(fs::read(&copy).unwrap(), page.as_bytes());
    let resolved = json_of(&[
        "project",
        "resolve-figure",
        "--project",
        &p,
        "--file",
        &s(&copy),
    ]);
    assert_eq!(resolved["by"], "bytes");
    let altered = dir.join("altered.html");
    fs::write(&altered, page.replace("<h1>", "<h1>Draft: ")).unwrap();
    let traced = json_of(&[
        "project",
        "resolve-figure",
        "--project",
        &p,
        "--file",
        &s(&altered),
    ]);
    assert_eq!(traced["by"], "embedded id");
    assert_eq!(traced["figure_id"], figure_id.as_str());
    assert_eq!(traced["file_matches"], false);
    // A figure without a scene has no page: the plotset's rendering names it.
    let flat = dir.join("flat.plotset.json");
    fs::write(
        &flat,
        json!({
            "schema_version": "mantra.plotset/v1alpha1",
            "name": "flat",
            "theme": {"base": "light"},
            "size": {"width": 720.0, "height": 480.0, "dpi": 96.0},
            "formats": ["html"],
            "sources": {"exploration": {"kind": "ref", "name": "objective"}},
            "plots": [{
                "name": "objective-top",
                "builder": "slice",
                "arguments": [{"source": "exploration"}]
            }]
        })
        .to_string(),
    )
    .unwrap();
    json_of(&[
        "project",
        "add-plotset",
        "--project",
        &p,
        &s(&flat),
        "--name",
        "flat",
    ]);
    let output = mantra(&["project", "render-plotset", "--project", &p, "flat"]);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(text.contains("this figure has no scene"), "{text}");
    let _ = fs::remove_dir_all(&dir);
}

/// Issue #471: a plot drawn under a base theme of its own, and the warnings on colour patches set
/// for another base.
#[test]
fn a_plot_is_drawn_under_its_own_base_and_colour_patches_set_for_another_are_warned_of() {
    let (dir, project) = project("own-base");
    let p = s(&project);
    let write = |name: &str, value: &Value| {
        let path = dir.join(name);
        fs::write(&path, value.to_string()).unwrap();
        s(&path)
    };
    let dark = json_of(&["plot", "theme", "dark"]);
    let ground = dark["colors"]["background"].as_str().unwrap().to_string();
    let house = json_of(&[
        "project",
        "add-theme",
        "--project",
        &p,
        "--base",
        "dark",
        "--name",
        "house",
    ]);
    let mut plotset = json!({
        "schema_version": "mantra.plotset/v1alpha1",
        "name": "slides",
        "theme": {"base": "light", "patches": [{"legend": "bottom"}]},
        "formats": ["svg"],
        "sources": {"fit": {"kind": "ref", "name": "fit"}},
        "plots": [
            {"name": "slide", "builder": "trace", "arguments": [{"source": "fit"}],
             "theme_base": "house"},
            {"name": "report", "builder": "trace", "arguments": [{"source": "fit"}]}
        ]
    });
    let validate = |path: &str| json_of(&["project", "validate-plotset", "--project", &p, path]);
    // A base of its own under patches that set no colour is nothing to warn of, and nothing is
    // written for it.
    let plain = write("plain.json", &plotset);
    let checked = validate(&plain);
    assert_eq!(checked["valid"], true, "{checked}");
    assert!(checked.get("warnings").is_none(), "{checked}");
    let recorded = json_of(&[
        "project",
        "add-plotset",
        "--project",
        &p,
        &plain,
        "--name",
        "slides",
    ]);
    assert_eq!(recorded["plots"][0]["theme_base"], house["theme_id"]);
    let exports = dir.join("exports");
    let rendered = json_of(&[
        "project",
        "render-plotset",
        "--project",
        &p,
        "slides",
        "--export-dir",
        &s(&exports),
    ]);
    assert_eq!(rendered["written"], 2, "{rendered}");
    let svg = |plot: &str| fs::read_to_string(exports.join(format!("{plot}.svg"))).unwrap();
    assert!(svg("slide").contains(&ground));
    assert!(!svg("report").contains(&ground));
    let slide = manifest(&[
        "project",
        "show",
        "--project",
        &p,
        rendered["plots"][0]["figure_id"].as_str().unwrap(),
    ]);
    assert_eq!(slide["theme"]["base"], house["theme_id"]);

    // The plotset's colour patch is drawn over the slide's dark base: a warning, still valid.
    plotset["theme"]["patches"] = json!([{"colors": {"panel": "#F4F4F4", "text": "#101010"}}]);
    let warned = validate(&write("coloured.json", &plotset));
    assert_eq!(warned["valid"], true);
    let warnings = warned["warnings"].as_array().unwrap();
    assert_eq!(warnings.len(), 1, "{warned}");
    let first = warnings[0].as_str().unwrap();
    assert!(
        first.starts_with("plots[0] (slide): its own base theme")
            && first.contains("`colors.panel`, `colors.text`")
            && first.ends_with("set for `light`"),
        "{first}"
    );
    // A plot that sets those colours itself, or names the same base by its id, is not.
    plotset["plots"][0]["theme_patches"] =
        json!([{"colors": {"panel": "#202020", "text": "#EEEEEE"}}]);
    let cleared = validate(&write("cleared.json", &plotset));
    assert!(cleared.get("warnings").is_none(), "{cleared}");
    plotset["plots"][0]
        .as_object_mut()
        .unwrap()
        .remove("theme_patches");
    plotset["theme"]["base"] = house["theme_id"].clone();
    let same = validate(&write("same.json", &plotset));
    assert!(same.get("warnings").is_none(), "{same}");

    // A member the theme does not have is refused before anything is drawn, by both commands.
    let mut unknown = plotset.clone();
    unknown["plots"][1]["theme_patches"] = json!([{"numbers": {"digits": {"places": 2}}}]);
    let unknown = write("unknown.json", &unknown);
    let output = mantra(&["project", "validate-plotset", "--project", &p, &unknown]);
    assert!(!output.status.success());
    let checked: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(checked["valid"], false);
    let problem = checked["problems"][0].as_str().unwrap();
    assert!(
        problem.starts_with("plot report: the theme is invalid") && problem.contains("places"),
        "{problem}"
    );
    assert!(failure(&["project", "add-plotset", "--project", &p, &unknown]).contains("places"));

    // A plotset that changes the base and keeps the colour patches of the one it supersedes.
    plotset["theme"]["base"] = json!("light");
    plotset["plots"].as_array_mut().unwrap().remove(0);
    let light = json_of(&[
        "project",
        "add-plotset",
        "--project",
        &p,
        &write("light.json", &plotset),
    ]);
    plotset["theme"]["base"] = json!("dark");
    let output = mantra(&[
        "project",
        "add-plotset",
        "--project",
        &p,
        &write("dark.json", &plotset),
        "--supersedes",
        light["plotset_id"].as_str().unwrap(),
    ]);
    assert!(output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    assert!(
        stderr.contains("theme.patches: the colour patches kept from the plotset it supersedes")
            && stderr.contains("the base theme `light`, and the base is now `dark`"),
        "{stderr}"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// Issue #469's own steps: a simulation over parameter uncertainty is an attempt's run, and a
/// plotset draws it.
#[test]
fn a_plotset_draws_a_simulation_over_parameter_uncertainty() {
    let (dir, project) = project("uncertain");
    let p = s(&project);
    let golden = root().join("validation/plotting/fixtures/golden_bundle");
    let (model, events) = (
        s(&golden.join("model/package.json")),
        s(&golden.join("events.json")),
    );
    let report = dir.join("uncertainty.json");
    let bundle = dir.join("uncertain");
    let run = |args: &[&str]| {
        let output = mantra(args);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    };
    run(&[
        "uncertainty",
        &model,
        &events,
        "--fit-result",
        &s(&golden.join("estimates.json")),
        "--draws",
        "20",
        "--output",
        &s(&report),
    ]);
    run(&[
        "simulate",
        &model,
        &events,
        "--parameter-uncertainty-report",
        &s(&report),
        "--replicates",
        "20",
        "--bundle",
        &s(&bundle),
    ]);
    json_of(&[
        "project",
        "record-attempt",
        "--project",
        &p,
        "--bundle",
        &s(&bundle),
        "--name",
        "uncertain",
    ]);
    let plotset = dir.join("plotset.json");
    let mut plots: Vec<Value> = ["envelope", "trajectories", "simulation"]
        .iter()
        .map(|b| json!({"name": b, "builder": b, "arguments": [{"source": "sim"}]}))
        .collect();
    plots.push(json!({
        "name": "ridgeline",
        "builder": "ridgeline",
        "arguments": ["--source", {"source": "sim", "label": "uncertain"}, "--design-records"]
    }));
    fs::write(
        &plotset,
        json!({
            "schema_version": "mantra.plotset/v1alpha1",
            "name": "uncertain",
            "formats": ["svg"],
            "sources": {"sim": {"kind": "ref", "name": "uncertain"}},
            "plots": plots
        })
        .to_string(),
    )
    .unwrap();
    json_of(&[
        "project",
        "add-plotset",
        "--project",
        &p,
        &s(&plotset),
        "--name",
        "uncertain-plots",
    ]);
    let rendered = json_of(&[
        "project",
        "render-plotset",
        "--project",
        &p,
        "uncertain-plots",
    ]);
    assert_eq!(rendered["written"], 4, "{rendered}");
    let ridgeline = manifest(&[
        "project",
        "show",
        "--project",
        &p,
        rendered["plots"][3]["figure_id"].as_str().unwrap(),
    ]);
    assert_eq!(
        ridgeline["arguments"],
        json!(["--source", "uncertain=<source:sim>", "--design-records"])
    );
    // A label the flag could not read back is refused before the plotset is recorded.
    let mut unreadable: Value = serde_json::from_slice(&fs::read(&plotset).unwrap()).unwrap();
    unreadable["plots"][3]["arguments"][1]["label"] = json!("a=b");
    fs::write(&plotset, unreadable.to_string()).unwrap();
    assert!(
        failure(&["project", "add-plotset", "--project", &p, &s(&plotset)])
            .contains("holds no `=`")
    );
    let _ = fs::remove_dir_all(&dir);
}

/// Issue #466: one recorded plotset drawn on other runs, each set of bindings with a line of
/// figures of its own.
#[test]
fn a_plotset_bound_to_another_run_keeps_its_own_line_of_figures() {
    let (dir, project) = project("bind");
    let p = s(&project);
    let golden = root().join("validation/plotting/fixtures/golden_bundle");
    let other = dir.join("other-simulation");
    let output = mantra(&[
        "simulate",
        &s(&golden.join("model/package.json")),
        &s(&golden.join("events.json")),
        "--fit",
        &s(&golden),
        "--replicates",
        "20",
        "--seed",
        "466",
        "--bundle",
        &s(&other),
    ]);
    assert!(output.status.success());
    let attempt = json_of(&[
        "project",
        "record-attempt",
        "--project",
        &p,
        "--bundle",
        &s(&other),
        "--name",
        "other",
    ]);
    let mut plotset = json!({
        "schema_version": "mantra.plotset/v1alpha1",
        "name": "shelf",
        "formats": ["svg"],
        "sources": {
            "fit": {"kind": "ref", "name": "fit"},
            "sim": {"kind": "ref", "name": "sim"}
        },
        "plots": [
            {"name": "simulated", "builder": "simulation", "arguments": [{"source": "sim"}]},
            {"name": "trace", "builder": "trace", "arguments": [{"source": "fit"}]}
        ]
    });
    let record = |document: &Value, name: &str| {
        let path = dir.join(format!("{name}.json"));
        fs::write(&path, document.to_string()).unwrap();
        json_of(&[
            "project",
            "add-plotset",
            "--project",
            &p,
            &s(&path),
            "--name",
            name,
        ]);
    };
    record(&plotset, "shelf");
    let render = |extra: &[&str]| {
        let mut args = vec!["project", "render-plotset", "--project", &p, "shelf"];
        args.extend_from_slice(extra);
        json_of(&args)
    };
    let shown = |id: &Value| manifest(&["project", "show", "--project", &p, id.as_str().unwrap()]);

    let own = render(&[]);
    assert_eq!(own["written"], 2, "{own}");
    let own_figure = shown(&own["plots"][0]["figure_id"]);
    // A figure of the plotset's own sources says nothing of bindings, so recorded ids hold.
    assert!(own_figure["plotset"].get("bindings").is_none());

    // Bound, only the plot that reads the source is another figure, and it supersedes nothing.
    let bound = render(&["--bind", "sim=other"]);
    assert_eq!(
        (&bound["written"], &bound["unchanged"]),
        (&json!(1), &json!(1)),
        "{bound}"
    );
    assert!(bound["plots"][0]
        .get("supersedes")
        .is_none_or(Value::is_null));
    let bound_id = bound["plots"][0]["figure_id"].clone();
    let figure = shown(&bound_id);
    assert_eq!(
        figure["plotset"]["bindings"],
        json!({"sim": {"kind": "ref", "name": "other"}})
    );
    assert_ne!(
        figure["sources"][0]["run_id"], own_figure["sources"][0]["run_id"],
        "{figure}"
    );

    // Neither rendering disturbs the other's current figures.
    assert_eq!(render(&[])["unchanged"], 2);
    assert_eq!(render(&["--bind", "sim=other"])["unchanged"], 2);
    // The plotset's own rule given again is no binding.
    assert_eq!(render(&["--bind", "sim=sim"])["unchanged"], 2);
    // The same run by its attempt is another rule, with a line of its own.
    let id = attempt["attempt_id"].as_str().unwrap();
    let by_attempt = render(&["--bind", &format!("sim={id}")]);
    assert_eq!(by_attempt["written"], 1, "{by_attempt}");

    // Drawn again, a bound figure supersedes the figure of its own bindings alone.
    let again = render(&["--bind", "sim=other", "--plot", "simulated", "--force"]);
    assert_eq!(again["plots"][0]["supersedes"], bound_id, "{again}");
    let listed = json_of(&["project", "figures", "--project", &p]);
    let current: Vec<&Value> = listed["figures"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|f| f["plot"] == "simulated")
        .collect();
    assert_eq!(current.len(), 3, "{listed}");
    assert_eq!(
        current
            .iter()
            .filter(|f| f.get("bindings").is_none())
            .count(),
        1,
        "{listed}"
    );
    // A move forward keeps the bindings.
    let moved = json_of(&[
        "project",
        "figure-status",
        "--project",
        &p,
        again["plots"][0]["figure_id"].as_str().unwrap(),
        "--to",
        "reviewed",
    ]);
    assert_eq!(moved["plotset"]["bindings"], figure["plotset"]["bindings"]);
    let verified = json_of(&["project", "verify-figure", "--project", &p]);
    assert_eq!(verified["valid"], true, "{verified}");

    // Every refusal names what is wrong, and draws nothing.
    let refused = |bind: &[&str]| {
        let mut args = vec!["project", "render-plotset", "--project", &p, "shelf"];
        for b in bind {
            args.extend_from_slice(&["--bind", b]);
        }
        failure(&args)
    };
    let text = refused(&["simulation=other"]);
    assert!(
        text.contains("declares no source `simulation` to bind (it has fit, sim)"),
        "{text}"
    );
    assert!(refused(&["sim=other", "sim=sim"]).contains("names the source `sim` twice"));
    assert!(refused(&["sim"]).contains("is not SOURCE=RUN|ATTEMPT|REF"));
    assert!(refused(&["sim=nowhere"]).contains("nowhere"));

    // A plotset with a destination of its own is never overwritten by a bound rendering.
    plotset["name"] = json!("placed");
    plotset["destination"] = json!("figures");
    record(&plotset, "placed");
    let text = failure(&[
        "project",
        "render-plotset",
        "--project",
        &p,
        "placed",
        "--bind",
        "sim=other",
    ]);
    assert!(text.contains("give --export-dir"), "{text}");
    let _ = fs::remove_dir_all(&dir);
}

/// Issue #466: the starter kinds with the inputs each reads, and the starters' own refusals read
/// from the same table.
#[test]
fn the_starter_kinds_are_listed_with_the_inputs_the_starters_hold_to() {
    let listed = json_of(&["project", "starter-kinds"]);
    assert_eq!(listed["schema_version"], "mantra.starter-kinds/v1alpha1");
    let kinds = listed["kinds"].as_array().unwrap();
    let names: Vec<&str> = kinds.iter().map(|k| k["kind"].as_str().unwrap()).collect();
    assert_eq!(
        names,
        ["fit-diagnostics", "covariate-frem", "covariate-search"]
    );
    let defaults: Vec<&Value> = kinds.iter().map(|k| &k["plotset_name"]).collect();
    assert_eq!(
        defaults,
        ["diagnostics", "covariates-frem", "covariates-search"]
    );
    assert_eq!(kinds[0]["default"], true);

    let (dir, project) = project("kinds");
    let p = s(&project);
    let every = [
        "--fit",
        "--simulation",
        "--vpc-request",
        "--frem-report",
        "--search",
        "--refit",
        "--refit-simulation",
        "--full-model",
    ];
    let request = s(&root().join("validation/vpc/fixtures/requests/vpc.json"));
    for kind in kinds {
        let name = kind["kind"].as_str().unwrap();
        assert!(!kind["description"].as_str().unwrap().is_empty());
        let inputs = kind["inputs"].as_array().unwrap();
        let flags: Vec<&str> = inputs.iter().map(|i| i["flag"].as_str().unwrap()).collect();
        let start = [
            "project",
            "starter-plotset",
            "--project",
            &p,
            "--kind",
            name,
        ];
        // Without its required input a starter is refused by the flag the table marks.
        let required: Vec<&str> = inputs
            .iter()
            .filter(|i| i["required"] == true)
            .map(|i| i["flag"].as_str().unwrap())
            .collect();
        assert_eq!(required.len(), 1);
        let text = failure(&start);
        assert!(
            text.contains(&format!("a `{name}` starter needs {}", required[0])),
            "{text}"
        );
        // A flag the table does not list is refused; one it lists is not refused for that.
        for flag in every {
            let mut args = start.to_vec();
            for given in [flag, required[0]] {
                if !args.contains(&given) {
                    args.extend_from_slice(&[given, "nowhere"]);
                }
            }
            if flag.contains("simulation") {
                args.extend_from_slice(&["--vpc-request", &request]);
            }
            if flag == "--vpc-request" {
                let at = args.iter().position(|a| *a == flag).unwrap();
                args[at + 1] = &request;
            }
            let text = failure(&args);
            assert_eq!(
                text.contains(&format!("{flag} is not read by a `{name}` starter")),
                !flags.contains(&flag),
                "{name} {flag}: {text}"
            );
        }
    }

    // The source an input names is the source the starter writes, so `--bind` can name it.
    let plotset = json_of(&[
        "project",
        "starter-plotset",
        "--project",
        &p,
        "--fit",
        "fit",
        "--simulation",
        "sim",
        "--vpc-request",
        &request,
    ]);
    let written: Vec<&String> = plotset["sources"].as_object().unwrap().keys().collect();
    let mut named: Vec<&str> = kinds[0]["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|i| i.get("source").and_then(Value::as_str))
        .collect();
    named.sort_unstable();
    assert_eq!(written, named);
    let _ = fs::remove_dir_all(&dir);
}

/// Issue #517: what a figure was drawn from, exported, draws it again through `plot render`.
#[test]
fn a_figures_specification_and_theme_are_exported_and_draw_the_figure_again() {
    let (dir, project) = project("export-source");
    let p = s(&project);
    for (name, aliases) in [
        ("plain", json!({})),
        ("aliased", json!({"simple-population-initial": "pilot"})),
    ] {
        let plotset = dir.join(format!("{name}.plotset.json"));
        let document = json!({
            "schema_version": "mantra.plotset/v1alpha1",
            "name": name,
            "theme": {"base": "print"},
            "size": {"width": 640.0, "height": 420.0, "dpi": 96.0},
            "formats": ["svg"],
            "aliases": aliases,
            "sources": {"fit": {"kind": "ref", "name": "fit"}},
            "plots": [{"name": "trace", "builder": "trace", "arguments": [{"source": "fit"}]}]
        });
        fs::write(&plotset, document.to_string()).unwrap();
        let plotset = s(&plotset);
        let add = ["project", "add-plotset", "--project", &p, &plotset];
        json_of(&[&add[..], &["--name", name]].concat());
        let drawn = json_of(&["project", "render-plotset", "--project", &p, name]);
        let id = drawn["plots"][0]["figure_id"].as_str().unwrap().to_string();
        let recorded = manifest(&["project", "show", "--project", &p, &id]);
        let export = |format: &str| {
            let path = dir.join(format!("{name}.{format}"));
            let output = s(&path);
            let what = ["project", "export-figure", "--project", &p, &id];
            let how = ["--format", format, "--output", &output];
            let report = json_of(&[&what[..], &how].concat());
            assert_eq!(report["format"], format);
            (path, report["digest"].clone())
        };
        let (svg, _) = export("svg");
        let (spec, spec_digest) = export("spec");
        let (theme, theme_digest) = export("theme");
        assert_eq!(spec_digest, recorded["spec"]);
        assert_eq!(theme_digest, recorded["theme"]["object"]);
        let read = json_of(&["plot", "validate", &s(&spec)]);
        assert_eq!(read["digest"], recorded["figure_digest"]);
        // Neither is an export of the manifest: what a figure's record names is unchanged.
        assert_eq!(recorded["exports"].as_array().unwrap().len(), 1);

        let again = s(&dir.join(format!("{name}-again.svg")));
        let (spec, theme) = (s(&spec), s(&theme));
        let pair = ["plot", "render", &spec, "--theme", &theme];
        let size = ["--width", "640", "--height", "420", "--dpi", "96"];
        let rest = ["--status", "draft", "--format", "svg", "--output", &again];
        json_of(&[&pair[..], &size, &rest].concat());

        // The figure's id belongs to the project's own exports, and a plotset's aliases are no part
        // of either file: with the two put back, the drawings are the same to the byte.
        let original = fs::read_to_string(&svg).unwrap();
        let again = fs::read_to_string(&again).unwrap();
        let short = format!(" · figure {}", &id[..16]);
        assert_eq!(original.matches(&short).count(), 2, "{name}");
        assert_eq!(
            original.matches("model pilot ").count() > 0,
            name == "aliased"
        );
        let original = original
            .replace(&short, "")
            .replace(&format!("\"{id}\""), "null")
            .replace("model pilot ", "model simple-population-initial ");
        for (a, b) in original.lines().zip(again.lines()) {
            assert_eq!(a, b, "{name}");
        }
        assert_eq!(original, again, "{name}");
    }

    // No figure, no file.
    let missing = s(&dir.join("missing.json"));
    let figure = [
        "project",
        "export-figure",
        "--project",
        &p,
        "fig:000000000000",
    ];
    let how = ["--format", "spec", "--output", &missing];
    failure(&[&figure[..], &how].concat());
    assert!(!Path::new(&missing).exists());
    let _ = fs::remove_dir_all(&dir);
}
