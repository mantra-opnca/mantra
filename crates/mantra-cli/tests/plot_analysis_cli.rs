//! The analysis views of issue #87's close-out, end to end through the binary: a project
//! comparison drawn headlessly, a surface exploration's slice (the curve is the report's point
//! table, a design with no slice refused by name), and a local sensitivity report as a trajectory
//! and as a tornado ranked by the report's own numbers.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-plot-analysis-{label}-{}",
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

fn ok(args: &[&str]) -> Value {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or(Value::Null)
}

fn refused(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(
        !output.status.success(),
        "mantra {} succeeded",
        args.join(" ")
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn numbers(figure: &Value, table: &str, column: &str) -> Vec<f64> {
    let t = figure["tables"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["id"] == table)
        .unwrap();
    let c = t["columns"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == column)
        .unwrap();
    c["values"]["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

const STORE: &str = "validation/project/fixtures/store";
const EXPLORE: &str = "validation/explore/fixtures";

#[test]
fn a_project_comparison_is_drawn_without_the_workspace_and_a_stray_candidate_is_refused() {
    let estimates = ok(&["plot", "comparison", "--project", STORE, "compared"]);
    assert_eq!(estimates["schema_version"], "mantra.plot-spec/v1alpha2");
    assert!(estimates["provenance"]["sources"][0]["id"]
        .as_str()
        .unwrap()
        .starts_with("cmp:"));
    let subjects = ok(&[
        "plot",
        "comparison",
        "--project",
        STORE,
        "compared",
        "--view",
        "subjects",
    ]);
    assert_ne!(subjects["title"], estimates["title"]);
    let error = refused(&[
        "plot",
        "comparison",
        "--project",
        STORE,
        "compared",
        "--view",
        "subjects",
        "--candidate",
        "nowhere",
    ]);
    assert!(error.contains("is not a compared candidate"), "{error}");
}

#[test]
fn a_slice_is_the_point_table_and_a_design_without_one_is_refused() {
    let dir = scratch("slice");
    let bundle = dir.join("held");
    let b = bundle.display().to_string();
    ok(&[
        "explore",
        &format!("{EXPLORE}/simple.model.json"),
        &format!("{EXPLORE}/simple.events.json"),
        &format!("{EXPLORE}/cl_held.request.json"),
        "--bundle",
        &b,
    ]);
    let figure = ok(&["plot", "slice", &b]);
    // The curve runs through every evaluated point of the table, in axis order.
    let text = fs::read_to_string(bundle.join("points.ndjson")).unwrap();
    let mut rows: Vec<(f64, f64)> = text
        .lines()
        .filter(|l| !l.starts_with("{\"stream_header\""))
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .filter(|p| p["status"] == "evaluated")
        .map(|p| {
            (
                p["axis_values"][0].as_f64().unwrap(),
                p["value"].as_f64().unwrap(),
            )
        })
        .collect();
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert_eq!(
        numbers(&figure, "points", "x"),
        rows.iter().map(|r| r.0).collect::<Vec<_>>()
    );
    assert_eq!(
        numbers(&figure, "points", "y"),
        rows.iter().map(|r| r.1).collect::<Vec<_>>()
    );
    // The report alone needs its table, and only its own.
    let report = bundle.join("report.json").display().to_string();
    assert!(refused(&["plot", "slice", &report]).contains("--points"));
    let other = dir.join("other.ndjson");
    fs::write(&other, text.replace("\"point_id\":0", "\"point_id\":99")).unwrap();
    let error = refused(&[
        "plot",
        "slice",
        &report,
        "--points",
        &other.display().to_string(),
    ]);
    assert!(error.contains("is not the report's point table"), "{error}");
    // A Sobol' cloud has no slice.
    let sobol = dir.join("sobol").display().to_string();
    ok(&[
        "explore",
        &format!("{EXPLORE}/simple.model.json"),
        &format!("{EXPLORE}/simple.events.json"),
        &format!("{EXPLORE}/sobol_held.request.json"),
        "--bundle",
        &sobol,
    ]);
    let error = refused(&["plot", "slice", &sobol]);
    assert!(error.contains("has no slice to draw"), "{error}");
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_tornado_ranks_the_reports_sensitivities_and_a_trajectory_draws_every_parameter() {
    let dir = scratch("sensitivity");
    let metrics = dir.join("metrics.json").display().to_string();
    ok(&[
        "explore-sensitivity",
        &format!("{EXPLORE}/simple.model.json"),
        &format!("{EXPLORE}/simple.events.json"),
        &format!("{EXPLORE}/sensitivity_metrics.request.json"),
        "--output",
        &metrics,
    ]);
    let report: Value = serde_json::from_slice(&fs::read(&metrics).unwrap()).unwrap();
    let figure = ok(&[
        "plot",
        "sensitivity",
        &metrics,
        "--view",
        "tornado",
        "--metric",
        "cmax",
    ]);
    let row = report["metric_rows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["metric"] == "cmax" && r["quantity"] == "value")
        .unwrap();
    let parameters: Vec<&str> = report["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p.as_str().unwrap())
        .collect();
    let mut expected: Vec<(&str, f64)> = parameters
        .iter()
        .zip(row["sensitivities"].as_array().unwrap())
        .filter_map(|(p, s)| s.as_f64().map(|v| (*p, v)))
        .collect();
    expected.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    let levels: Vec<&str> = figure["y"]["levels"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l.as_str().unwrap())
        .collect();
    assert_eq!(levels, expected.iter().map(|e| e.0).collect::<Vec<_>>());
    // Each bar runs from minus to plus its sensitivity.
    let values = numbers(&figure, "bars", "value");
    for (_, s) in &expected {
        assert!(
            values.iter().any(|v| (v - s).abs() < 1e-15)
                && values.iter().any(|v| (v + s).abs() < 1e-15)
        );
    }
    assert!(refused(&["plot", "sensitivity", &metrics]).contains("tornado"));
    let trajectory = dir.join("trajectory.json").display().to_string();
    ok(&[
        "explore-sensitivity",
        &format!("{EXPLORE}/simple.model.json"),
        &format!("{EXPLORE}/simple.events.json"),
        &format!("{EXPLORE}/sensitivity_trajectory.request.json"),
        "--output",
        &trajectory,
    ]);
    let lines = ok(&["plot", "sensitivity", &trajectory, "--layout", "panels"]);
    assert_eq!(
        lines["facet"]["variables"][0]["levels"]
            .as_array()
            .unwrap()
            .len(),
        parameters.len()
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn group_kappas_are_drawn_from_the_groups_detail_and_a_report_of_rollups_only_is_refused() {
    let dir = scratch("group");
    let request = dir.join("request.json");
    fs::write(
        &request,
        r#"{"schema_version":"mantra.group-diagnostics-request/v1alpha1","include_group_detail":true}"#,
    )
    .unwrap();
    let report = dir.join("diagnostics.json").display().to_string();
    ok(&[
        "diagnostics",
        "fixtures/one_compartment_iv_bolus_group_only.model.json",
        "fixtures/one_compartment_iv_bolus_group_iov.events.json",
        "--group-diagnostics-request",
        &request.display().to_string(),
        "--output",
        &report,
    ]);
    let diagnostics: Value = serde_json::from_slice(&fs::read(&report).unwrap()).unwrap();
    let groups = diagnostics["kappa_group_shrinkage"]["groups"]
        .as_array()
        .unwrap();
    let figure = ok(&[
        "plot",
        "random-effects",
        &report,
        "--level",
        "group",
        "--view",
        "qq",
    ]);
    let sd = diagnostics["kappa_group_shrinkage"]["kappa_group_shrinkage"]
        .as_array()
        .unwrap()
        .iter()
        .find_map(|e| e["population_variance"].as_f64())
        .unwrap()
        .sqrt();
    let mut expected: Vec<f64> = groups
        .iter()
        .map(|g| g["kappa_group"][0].as_f64().unwrap() / sd)
        .collect();
    expected.sort_by(f64::total_cmp);
    assert_eq!(numbers(&figure, "qq0", "sample"), expected);
    // A report keeping only the rollups names the request that keeps the detail.
    let error = refused(&[
        "plot",
        "random-effects",
        "validation/iov/reports/kappa_shrinkage_diagnostics_smoke.json",
        "--level",
        "occasion",
    ]);
    assert!(error.contains("include_subject_detail"), "{error}");
    let _ = fs::remove_dir_all(dir);
}

const VECTORS: &str = "validation/vectors/fixtures/activity.bundle";
const CURVATURE: &str = "validation/curvature_geometry/reports/oral_curvature_report.json";

fn layer<'a>(figure: &'a Value, id: &str) -> &'a Value {
    figure["layers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|l| l["id"] == id)
        .unwrap()
}

#[test]
fn a_differential_is_drawn_only_under_a_declared_reading_or_raised_by_a_named_metric() {
    // A bare covector is refused, with both ways out named.
    let error = refused(&[
        "plot",
        "vectors",
        VECTORS,
        "--from",
        "gradients",
        "--axes",
        "CL,V",
    ]);
    assert!(error.contains("a differential is not a tangent"), "{error}");
    assert!(
        error.contains("--representation identity-chart-euclidean") && error.contains("--metric"),
        "{error}"
    );
    let figure = ok(&[
        "plot",
        "vectors",
        VECTORS,
        "--from",
        "gradients",
        "--axes",
        "CL,V",
        "--representation",
        "identity-chart-euclidean",
        "--budget",
        "10",
        "--seed",
        "3",
    ]);
    let vector = layer(&figure, "vector");
    assert_eq!(vector["geom"]["kind"], "vector");
    assert_eq!(vector["name"], "differential");
    assert_eq!(vector["vector"]["kind"], "covector");
    assert_eq!(
        vector["vector"]["representation"],
        "identity_chart_euclidean"
    );
    assert_eq!(vector["vector"]["restriction"], "restricted");
    assert_eq!(
        vector["vector"]["display"]["length"]["kind"],
        "direction_only"
    );
    assert_eq!(vector["stat"]["algorithm"], "seeded_rank_v1");
    assert_eq!(vector["stat"]["parameters"]["supplied"], 32);
    assert_eq!(vector["stat"]["parameters"]["selected"], 10);
    assert_eq!(numbers(&figure, "arrows", "u").len(), 10);
    assert_eq!(numbers(&figure, "vectors", "x").len(), 32);
    // The bundle, its report and its point table are the figure's sources.
    let kinds: Vec<&str> = figure["provenance"]["sources"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["kind"].as_str().unwrap())
        .collect();
    assert_eq!(
        kinds,
        [
            "run_bundle:surface_exploration_report",
            "surface_exploration_points"
        ]
    );
    assert_eq!(
        figure["provenance"]["objective"],
        "laplace_continuous_observed_nll"
    );
    // Raised by a geometry report's information, with the sense said.
    let raised = ok(&[
        "plot",
        "vectors",
        VECTORS,
        "--from",
        "gradients",
        "--axes",
        "CL,V",
        "--metric",
        CURVATURE,
        "--sense",
        "descent",
        "--length",
        "signed",
        "--scale",
        "0.5",
    ]);
    let vector = layer(&raised, "vector");
    assert_eq!(vector["name"], "descent direction");
    assert_eq!(vector["vector"]["kind"], "raised_direction");
    assert_eq!(vector["vector"]["sense"], "descent");
    assert_eq!(vector["vector"]["restriction"], "restricted_then_raised");
    assert_eq!(
        vector["vector"]["metric"]["kind"],
        "individual_expected_fim_at_eta_zero"
    );
    assert_eq!(vector["vector"]["metric"]["base"]["kind"], "frozen_at");
    assert_eq!(
        vector["vector"]["display"]["length"],
        serde_json::json!({"kind": "signed_raw", "scale": 0.5})
    );
    assert_eq!(raised["provenance"]["sources"].as_array().unwrap().len(), 3);
    for (args, expected) in [
        (
            vec!["--metric", CURVATURE],
            "say which way with --sense ascent|descent",
        ),
        (
            vec![
                "--representation",
                "identity-chart-euclidean",
                "--metric",
                CURVATURE,
            ],
            "give one",
        ),
        (
            vec![
                "--representation",
                "identity-chart-euclidean",
                "--sense",
                "ascent",
            ],
            "--sense is a raised direction's",
        ),
        (
            vec![
                "--representation",
                "identity-chart-euclidean",
                "--length",
                "signed",
            ],
            "give --scale",
        ),
        (
            vec![
                "--representation",
                "identity-chart-euclidean",
                "--scale",
                "2",
            ],
            "--scale is the factor of `--length signed`",
        ),
        (
            vec![
                "--representation",
                "identity-chart-euclidean",
                "--length",
                "signed",
                "--scale",
                "1",
                "--length-px",
                "9",
            ],
            "--length-px is a fixed or direction-only length",
        ),
        (
            vec![
                "--representation",
                "identity-chart-euclidean",
                "--ids",
                "nope",
            ],
            "the source supplies no vector `nope`",
        ),
        (
            vec![
                "--representation",
                "identity-chart-euclidean",
                "--stride",
                "2,2",
            ],
            "a grid stride selects by grid index",
        ),
        (
            vec![
                "--representation",
                "identity-chart-euclidean",
                "--stride",
                "2",
            ],
            "--stride takes two values `A,B`",
        ),
    ] {
        let mut all = vec![
            "plot",
            "vectors",
            VECTORS,
            "--from",
            "gradients",
            "--axes",
            "CL,V",
        ];
        all.extend(args);
        let error = refused(&all);
        assert!(error.contains(expected), "{expected}: {error}");
    }
    let error = refused(&[
        "plot",
        "vectors",
        VECTORS,
        "--from",
        "gradients",
        "--axes",
        "CL",
        "--representation",
        "identity-chart-euclidean",
    ]);
    assert!(error.contains("--axes takes two values `A,B`"), "{error}");
    // The comma inside a target is the target's own, and a name MANTRA built names nothing.
    for (axes, expected) in [
        (
            "CL,factor(ETA_V, ETA_CL)",
            "no coordinate for the factor entry of ETA_V and ETA_CL",
        ),
        ("CL,log_V", "no coordinate for log_V (it has CL, V, Ka)"),
        ("CL,CL", "CL is named for both axes"),
    ] {
        let error = refused(&[
            "plot",
            "vectors",
            VECTORS,
            "--from",
            "gradients",
            "--axes",
            axes,
            "--representation",
            "identity-chart-euclidean",
        ]);
        assert!(error.contains(expected), "{axes}: {error}");
    }
    // The report alone needs its own point table.
    let report = format!("{VECTORS}/report.json");
    let error = refused(&[
        "plot",
        "vectors",
        &report,
        "--from",
        "gradients",
        "--axes",
        "CL,V",
        "--representation",
        "identity-chart-euclidean",
    ]);
    assert!(error.contains("--points"), "{error}");
    let dir = scratch("vectors");
    let other = dir.join("other.ndjson");
    let text = fs::read_to_string(root().join(VECTORS).join("points.ndjson")).unwrap();
    fs::write(&other, text.replace("\"point_id\":0,", "\"point_id\":99,")).unwrap();
    let error = refused(&[
        "plot",
        "vectors",
        &report,
        "--from",
        "gradients",
        "--axes",
        "CL,V",
        "--representation",
        "identity-chart-euclidean",
        "--points",
        &other.display().to_string(),
    ]);
    assert!(error.contains("is not the report's point table"), "{error}");
    let points = format!("{VECTORS}/points.ndjson");
    let ids = ok(&[
        "plot",
        "vectors",
        &report,
        "--from",
        "gradients",
        "--axes",
        "CL,V",
        "--representation",
        "identity-chart-euclidean",
        "--points",
        &points,
        "--ids",
        "03, 17",
    ]);
    assert_eq!(numbers(&ids, "arrows", "x").len(), 2);
    // No Fisher-radial audit in this exploration.
    let error = refused(&["plot", "vectors", VECTORS, "--from", "radial"]);
    assert!(error.contains("holds no Fisher-radial audit"), "{error}");
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_geometry_report_s_tangents_steps_and_axes_are_each_drawn_as_what_they_are() {
    let tangents = ok(&[
        "plot", "vectors", CURVATURE, "--from", "tangents", "--axes", "CL,V",
    ]);
    let vector = layer(&tangents, "vector");
    assert_eq!(vector["vector"]["kind"], "point_tangent");
    assert_eq!(vector["vector"]["restriction"], "projected_ambient");
    assert_eq!(
        vector["vector"]["omitted_axes"],
        serde_json::json!(["log_Ka"])
    );
    assert_eq!(
        vector["vector"]["display"]["length"]["kind"],
        "fixed_length"
    );
    assert_eq!(vector["vector"]["display"]["head"], "arrow");
    assert_eq!(numbers(&tangents, "arrows", "u").len(), 4);
    assert_eq!(
        tangents["provenance"]["sources"][0]["kind"],
        "geometry_report"
    );
    let steps = ok(&[
        "plot",
        "vectors",
        CURVATURE,
        "--from",
        "displacements",
        "--axes",
        "V,Ka",
        "--anchor",
        "middle",
    ]);
    let vector = layer(&steps, "vector");
    assert_eq!(vector["vector"]["kind"], "displacement");
    assert_eq!(
        vector["vector"]["display"]["length"],
        serde_json::json!({"kind": "signed_raw", "scale": 1.0})
    );
    assert!(vector["vector"]["display"].get("anchor").is_none());
    assert_eq!(numbers(&steps, "arrows", "xend").len(), 8);
    let axes = ok(&[
        "plot",
        "vectors",
        CURVATURE,
        "--from",
        "eigenaxes",
        "--axes",
        "CL,V",
        "--anchor",
        "middle",
        "--length-px",
        "40",
    ]);
    let vector = layer(&axes, "vector");
    assert_eq!(vector["vector"]["kind"], "eigenaxis");
    assert_eq!(vector["vector"]["display"]["head"], "headless");
    assert_eq!(vector["vector"]["display"]["anchor"], "middle");
    assert_eq!(
        vector["vector"]["display"]["length"],
        serde_json::json!({"kind": "fixed_length", "length_px": 40.0})
    );
    // The natural-scale tangents sit at the natural values the report records, labelled approximate.
    let natural = ok(&[
        "plot",
        "vectors",
        CURVATURE,
        "--from",
        "natural-tangents",
        "--axes",
        "CL,V",
    ]);
    let vector = layer(&natural, "vector");
    assert_eq!(vector["vector"]["chart"], "natural");
    assert!(vector["vector"]["approximate"]
        .as_str()
        .unwrap()
        .contains("central difference"));
    // What belongs to a differential is refused elsewhere, and a wrong kind of report by name.
    for flag in [
        vec!["--representation", "identity-chart-euclidean"],
        vec!["--metric", CURVATURE],
        vec!["--sense", "ascent"],
        vec!["--points", "x"],
    ] {
        let mut all = vec![
            "plot", "vectors", CURVATURE, "--from", "tangents", "--axes", "CL,V",
        ];
        all.extend(flag.clone());
        let error = refused(&all);
        assert!(
            error.contains(&format!("{} applies to `--from gradients`", flag[0])),
            "{error}"
        );
    }
    let error = refused(&["plot", "vectors", CURVATURE, "--from", "tangents"]);
    assert!(error.contains("name the two to plot"), "{error}");
    let error = refused(&[
        "plot",
        "vectors",
        &format!("{VECTORS}/report.json"),
        "--from",
        "tangents",
        "--axes",
        "a,b",
    ]);
    assert!(error.contains("is not a geometry report"), "{error}");
    let error = refused(&["plot", "vectors", CURVATURE, "--from", "radial"]);
    assert!(
        error.contains("is not a surface exploration report"),
        "{error}"
    );
    // The figure renders, and its record carries each row's outcome by id.
    let dir = scratch("vector-render");
    let spec = dir.join("tangents.figure.json");
    ok(&[
        "plot",
        "vectors",
        CURVATURE,
        "--from",
        "tangents",
        "--axes",
        "CL,V",
        "--output",
        &spec.display().to_string(),
    ]);
    let record = ok(&[
        "plot",
        "render",
        &spec.display().to_string(),
        "--format",
        "svg",
        "--output",
        &dir.join("tangents.svg").display().to_string(),
    ]);
    let glyphs = record["glyphs"].as_array().unwrap();
    assert_eq!(glyphs.len(), 4);
    assert!(glyphs
        .iter()
        .all(|g| g["outcome"] == "drawn" && g["layer"] == "vector"));
    assert_eq!(glyphs[0]["id"], "direction 1+");
    let _ = fs::remove_dir_all(dir);
}

const SURFACES: &str = "validation/surfaces/fixtures";

#[test]
fn an_exploration_s_objective_and_a_decision_criterion_are_drawn_as_surfaces() {
    let dir = scratch("surface");
    let bundle = dir.join("objective.bundle").display().to_string();
    ok(&[
        "explore",
        &format!("{SURFACES}/simple.model.json"),
        &format!("{SURFACES}/simple.events.json"),
        &format!("{SURFACES}/objective.request.json"),
        "--bundle",
        &bundle,
    ]);
    let figure = ok(&[
        "plot",
        "surface",
        &bundle,
        "--azimuth",
        "-35",
        "--elevation",
        "25",
        "--projection",
        "perspective",
        "--distance",
        "3",
        "--box-aspect",
        "1,1,0.5",
        "--mesh-lines",
    ]);
    assert_eq!(figure["layers"][0]["geom"]["kind"], "surface");
    assert_eq!(
        figure["layers"][0]["name"],
        "laplace_continuous_observed_nll"
    );
    assert_eq!(
        figure["scene"]["camera"]["projection"]["kind"],
        "perspective"
    );
    assert_eq!(figure["scene"]["camera"]["azimuth_deg"], -35.0);
    assert_eq!(
        figure["scene"]["box_aspect"],
        serde_json::json!([1.0, 1.0, 0.5])
    );
    assert_eq!(figure["scene"]["mesh_lines"], true);
    // Flat shading unless asked: the default is not written.
    assert!(figure["scene"].get("shading").is_none());
    let two_sided = ok(&["plot", "surface", &bundle, "--shading", "two-sided"]);
    assert_eq!(two_sided["scene"]["shading"], "two_sided_v1");
    assert_eq!(numbers(&figure, "samples", "x").len(), 225);
    let kinds: Vec<&str> = figure["provenance"]["sources"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["kind"].as_str().unwrap())
        .collect();
    assert_eq!(
        kinds,
        [
            "run_bundle:surface_exploration_report",
            "surface_exploration_points"
        ]
    );
    // It renders, as the scene and from above.
    let spec = dir.join("objective.figure.json");
    fs::write(&spec, serde_json::to_vec(&figure).unwrap()).unwrap();
    let spec = spec.display().to_string();
    let record = ok(&[
        "plot",
        "render",
        &spec,
        "--format",
        "svg",
        "--output",
        &dir.join("objective.svg").display().to_string(),
    ]);
    assert_eq!(record["scenes"][0]["cells"], 196);
    assert_eq!(record["scenes"][0]["triangles_drawn"], 392);
    let top = ok(&[
        "plot",
        "render",
        &spec,
        "--format",
        "svg",
        "--view",
        "top-down",
        "--output",
        &dir.join("top.svg").display().to_string(),
    ]);
    assert!(top.get("scenes").is_none());
    let svg = fs::read_to_string(dir.join("top.svg")).unwrap();
    assert!(svg.contains("url(#field-"));
    // The flags that choose a decision's axes are refused for an exploration, and a camera's.
    for (args, expected) in [
        (
            vec!["--criterion", "auc"],
            "--criterion chooses a decision report's criterion",
        ),
        (
            vec!["--distance", "3"],
            "--distance is a perspective camera's",
        ),
        (vec!["--projection", "perspective"], "give it"),
        (vec!["--box-aspect", "1,1"], "--box-aspect takes `X,Y,Z`"),
        (
            vec!["--elevation", "95"],
            "scene.camera.elevation_deg: 95 is not in [-90, 90]",
        ),
        (vec!["--max-cells", "100"], "the scene draws at most 100"),
    ] {
        let mut all = vec!["plot", "surface", bundle.as_str()];
        all.extend(args);
        let error = refused(&all);
        assert!(error.contains(expected), "{expected}: {error}");
    }
    // A decision report whose enumeration declared its grid.
    let report = dir.join("decision.json").display().to_string();
    let request = dir.join("grid.decision-request.json");
    let mut grid: Value = serde_json::from_slice(
        &fs::read(root().join(format!("{SURFACES}/dose_interval.decision-request.json"))).unwrap(),
    )
    .unwrap();
    grid["strategy"]["declare_grid"] = Value::Bool(true);
    fs::write(&request, serde_json::to_vec(&grid).unwrap()).unwrap();
    ok(&[
        "design",
        "validation/decision/fixtures/decision_oral.model.json",
        "validation/decision/fixtures/decision_oral.events.json",
        &request.display().to_string(),
        "--output",
        &report,
    ]);
    let figure = ok(&[
        "plot",
        "surface",
        &report,
        "--criterion",
        "auc",
        "--x",
        "dose",
        "--y",
        "interval",
        "--hold",
        "heavy=200",
    ]);
    assert_eq!(figure["title"], "Criterion auc over dose and interval");
    assert_eq!(figure["x"]["unit"], "mg");
    assert_eq!(figure["y"]["unit"], "h");
    assert_eq!(numbers(&figure, "samples", "x").len(), 9);
    for (args, expected) in [
        (vec!["--criterion", "auc"], "give --criterion, --x and --y"),
        (
            vec!["--criterion", "auc", "--x", "dose", "--y", "interval"],
            "the grid's axis `heavy[0]` is neither plotted, the frames, nor held",
        ),
        (
            vec![
                "--criterion",
                "auc",
                "--x",
                "dose",
                "--y",
                "interval",
                "--hold",
                "heavy",
            ],
            "--hold takes `axis=value`",
        ),
    ] {
        let mut all = vec!["plot", "surface", report.as_str()];
        all.extend(args);
        let error = refused(&all);
        assert!(error.contains(expected), "{expected}: {error}");
    }
    // The held axis as the frames instead (issue #361): every frame on the union of the domains,
    // drawn alone or in order, each the frame inside the sequence.
    let framed = ok(&[
        "plot",
        "surface",
        &report,
        "--criterion",
        "auc",
        "--x",
        "dose",
        "--y",
        "interval",
        "--frame-axis",
        "heavy",
        "--poster",
        "frame 1",
        "--interval-ms",
        "500",
        "--loop",
    ]);
    assert_eq!(framed["frame"]["label"], "heavy");
    assert_eq!(framed["frame"]["poster"], "frame 1");
    assert_eq!(framed["frame"]["playback"]["interval_ms"], 500);
    assert_eq!(numbers(&framed, "samples", "x").len(), 18);
    let spec = dir.join("framed.figure.json");
    fs::write(&spec, serde_json::to_vec(&framed).unwrap()).unwrap();
    let spec = spec.display().to_string();
    let poster = ok(&[
        "plot",
        "render",
        &spec,
        "--format",
        "svg",
        "--output",
        &dir.join("poster.svg").display().to_string(),
    ]);
    assert_eq!(poster["frame"], "frame 1");
    assert_eq!(poster["frames"].as_array().unwrap().len(), 2);
    let first = ok(&[
        "plot",
        "render",
        &spec,
        "--format",
        "svg",
        "--frame",
        "frame 0",
        "--output",
        &dir.join("first.svg").display().to_string(),
    ]);
    assert_eq!(first["frame"], "frame 0");
    assert_eq!(first["frames"][0]["digest"], poster["frames"][0]["digest"]);
    let frames_dir = dir.join("frames");
    let records = ok(&[
        "plot",
        "frames",
        &spec,
        "--format",
        "svg",
        "--output-dir",
        &frames_dir.display().to_string(),
    ]);
    assert_eq!(records.as_array().unwrap().len(), 2);
    assert_eq!(
        fs::read(frames_dir.join("1.svg")).unwrap(),
        fs::read(dir.join("first.svg")).unwrap()
    );
    assert_eq!(
        fs::read(frames_dir.join("2.svg")).unwrap(),
        fs::read(dir.join("poster.svg")).unwrap()
    );
    for (args, expected) in [
        (
            vec![
                "plot",
                "surface",
                &report,
                "--criterion",
                "auc",
                "--x",
                "dose",
                "--y",
                "interval",
                "--frame-axis",
                "dose",
            ],
            "`dose` is a plotted axis; the frames step another",
        ),
        (
            vec!["plot", "surface", &bundle, "--frame-axis", "heavy"],
            "--frame-axis",
        ),
        (
            vec!["plot", "surface", &bundle, "--loop"],
            "this surface has none",
        ),
        (
            vec![
                "plot", "render", &spec, "--format", "svg", "--frame", "frame 7", "--output",
                "x.svg",
            ],
            "the figure has no frame `frame 7` (it has frame 0, frame 1)",
        ),
    ] {
        let error = refused(&args);
        assert!(error.contains(expected), "{expected}: {error}");
    }
    // One page holds every frame, opening on the poster.
    let page = dir.join("framed.html");
    let record = ok(&[
        "plot",
        "render",
        &spec,
        "--format",
        "html",
        "--output",
        &page.display().to_string(),
    ]);
    assert_eq!(record["format"], "html");
    assert_eq!(record["frame"], "frame 1");
    assert_eq!(record["viewer"]["name"], "mantra-surface-viewer");
    let html = fs::read_to_string(&page).unwrap();
    assert!(html.contains(
        &String::from_utf8(fs::read(dir.join("poster.svg")).unwrap())
            .unwrap()
            .trim_start_matches("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n")
            .to_string()
    ));
    let error = refused(&[
        "plot",
        "frames",
        &spec,
        "--format",
        "html",
        "--output-dir",
        &frames_dir.display().to_string(),
    ]);
    assert!(error.contains("one HTML page holds every frame"), "{error}");
    let objective = dir.join("objective.figure.json").display().to_string();
    let error = refused(&[
        "plot",
        "frames",
        &objective,
        "--format",
        "svg",
        "--output-dir",
        &frames_dir.display().to_string(),
    ]);
    assert!(error.contains("has no frame axis"), "{error}");
    let _ = fs::remove_dir_all(dir);
}
