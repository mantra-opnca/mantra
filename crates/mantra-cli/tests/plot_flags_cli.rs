//! The plot command's options and refusals, end to end through the binary: every contour option of
//! `plot slice` recorded on the figure it sets (issue #351) or refused by name, its equal aspect
//! declared (issue #360), a non-time x of an
//! observation–prediction profile drawn as points or as a path in time order and refused where it
//! is not monotone (issue #327), each source that is not what its schema says refused naming
//! the file, and an exploration's retained differentials drawn over its surface (issue #363).

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const EXPLORE: &str = "validation/explore/fixtures";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mantra-plot-flags-{label}-{}", std::process::id()));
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
    serde_json::from_slice(&output.stdout).unwrap()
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

fn s(path: &Path) -> String {
    path.display().to_string()
}

/// A 7 x 7 surface exploration of `log_CL` by `log_V`, as a run bundle.
fn surface(dir: &Path) -> PathBuf {
    let bundle = dir.join("surface");
    let output = mantra(&[
        "explore",
        &format!("{EXPLORE}/simple.model.json"),
        &format!("{EXPLORE}/simple.events.json"),
        &format!("{EXPLORE}/two_axis_held.request.json"),
        "--bundle",
        &s(&bundle),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    bundle
}

#[test]
fn each_contour_option_is_recorded_on_the_figure_it_sets() {
    let dir = scratch("contours");
    let b = s(&surface(&dir));
    // The surface's values run from about -27 to -2.5: both limits cut it.
    let filled = ok(&[
        "plot",
        "slice",
        &b,
        "--view",
        "filled-contours",
        "--palette",
        "diverging",
        "--midpoint=-12",
        "--value-transform",
        "linear",
        "--limits=-20,-5",
        "--out-of-range",
        "clip",
        "--contour-missing",
        "mask",
        "--contour-levels=-15,-10",
    ]);
    let fill = &filled["fill"];
    assert_eq!(fill["palette"], "diverging");
    assert_eq!(fill["midpoint"], -12.0);
    assert_eq!(fill["limits"], serde_json::json!([-20.0, -5.0]));
    assert_eq!(fill["out_of_range"], "clip");
    assert_eq!(fill["breaks"], serde_json::json!([-15.0, -10.0]));
    assert_eq!(
        fill["steps"],
        serde_json::json!([-20.0, -15.0, -10.0, -5.0])
    );
    let bands = &filled["layers"][0];
    assert_eq!(bands["geom"]["kind"], "polygon");
    assert_eq!(bands["tiled"], true);
    let parameters = &bands["stat"]["parameters"];
    assert_eq!(parameters["missing_policy"], "mask");
    assert_eq!(parameters["value_transform"], "linear");
    assert_eq!(parameters["level_rule"]["rule"], "explicit");

    let gradient = ok(&[
        "plot",
        "slice",
        &b,
        "--view",
        "gradient-contours",
        "--palette",
        "sequential",
        "--strip-height",
        "3",
        "--limits=-20,-5",
        "--out-of-range",
        "extend",
        "--contour-missing",
        "refuse",
        "--contour-levels=-15,-10",
    ]);
    assert_eq!(gradient["fill"]["palette"], "sequential");
    assert_eq!(gradient["fill"]["out_of_range"], "extend");
    let field = &gradient["layers"][0]["geom"];
    assert_eq!(field["kind"], "field");
    assert_eq!(field["strip_height"], 3.0);

    // An equal aspect is recorded on the figure, with the note saying it is the request's
    // (issue #360), on the tile view as on a contour view.
    for view in ["tiles", "filled-contours"] {
        let equal = ok(&["plot", "slice", &b, "--view", view, "--aspect", "equal"]);
        assert_eq!(equal["aspect"], "equal", "{view}");
        assert!(
            equal["notes"].as_array().unwrap().iter().any(|n| n
                .as_str()
                .unwrap()
                .starts_with("equal aspect, as requested:")),
            "{view}"
        );
    }
    let free = ok(&["plot", "slice", &b, "--view", "tiles"]);
    assert!(free.get("aspect").is_none());

    // A transform the values cannot take is refused at the first value outside it.
    let error = refused(&[
        "plot",
        "slice",
        &b,
        "--view",
        "contours",
        "--value-transform",
        "log10",
    ]);
    assert!(
        error.contains("is outside the value scale's log10 transform"),
        "{error}"
    );

    // An option the view does not read, or a value that does not parse, is refused by name
    // before the source is read.
    for (args, message) in [
        (
            &["--view", "tiles", "--contour-levels", "5"][..],
            "--contour-levels applies to a contour view (--view contours, filled-contours, tiles-contours or gradient-contours); the tile view takes none",
        ),
        (
            &["--view", "contours", "--strip-height", "2"][..],
            "--strip-height applies to the gradient-contours view only",
        ),
        (
            &["--view", "contours", "--contour-levels", "bogus"][..],
            "--contour-levels: `bogus` is neither a list of levels nor `equal:N`, `pretty:N` or `quantile:N`",
        ),
        (
            &["--view", "contours", "--limits", "1"][..],
            "--limits takes two numbers, LOW,HIGH; got `1`",
        ),
        (
            &["--view", "contours", "--midpoint", "x"][..],
            "--midpoint takes a number; got `x`",
        ),
    ] {
        let mut full = vec!["plot", "slice", "nowhere.json"];
        full.extend(args);
        let error = refused(&full);
        assert!(error.contains(message), "{args:?}: {error}");
    }

    // A bundle whose point table no longer matches its manifest is no source.
    let tampered = dir.join("tampered");
    fs::create_dir_all(&tampered).unwrap();
    for entry in fs::read_dir(&b).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            fs::copy(entry.path(), tampered.join(entry.file_name())).unwrap();
        }
    }
    let points = tampered.join("points.ndjson");
    let mut text = fs::read_to_string(&points).unwrap();
    text.push('\n');
    fs::write(&points, text).unwrap();
    let error = refused(&["plot", "slice", &s(&tampered)]);
    assert!(error.contains("is not a valid run bundle"), "{error}");
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_non_time_x_is_drawn_as_points_or_a_time_ordered_path_and_never_as_a_function() {
    let dir = scratch("x-path");
    let events =
        "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json";
    let trace = dir.join("typical.trace.json");
    let output = mantra(&[
        "outputs",
        "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json",
        events,
        "validation/observation_profiles/fixtures/multi_endpoint_typical.request.json",
        "--output",
        &s(&trace),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let t = s(&trace);
    let profile = |path: &str| {
        let mut args = vec![
            "plot",
            "observations",
            events,
            "--curve-source",
            "trace",
            "--trace",
            &t,
            "--curve",
            "typical",
            "--subject",
            "subject-01",
            "--endpoint",
            "DV_Metabolite",
            "--x-quantity",
            "parent",
        ];
        if !path.is_empty() {
            args.extend(["--x-path", path]);
        }
        args.into_iter().map(str::to_string).collect::<Vec<_>>()
    };
    let run = |path: &str| {
        let args = profile(path);
        ok(&args.iter().map(String::as_str).collect::<Vec<_>>())
    };
    let curve = |figure: &Value| -> Value {
        figure["layers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|l| l["name"] == "typical curve (typical_for_subject trace)")
            .unwrap()
            .clone()
    };
    let notes = |figure: &Value| -> Vec<String> {
        figure["notes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_str().unwrap().to_string())
            .collect()
    };
    let points = run("points");
    assert_eq!(points["x"]["label"], "parent");
    assert_eq!(curve(&points)["geom"]["kind"], "point");
    assert!(curve(&points)["mapping"].get("group").is_none());
    assert!(notes(&points)
        .contains(&"each probe is a point against `parent`; no line is implied".to_string()));
    let path = run("time-ordered");
    assert_eq!(curve(&path)["geom"]["kind"], "line");
    assert_eq!(curve(&path)["mapping"]["group"], "segment_group");
    assert!(notes(&path).contains(
        &"each curve is a path in time order against `parent`, not a function of it".to_string()
    ));
    // The default refuses a curve that is not single-valued in its x, as `--x-path refuse` does.
    for given in ["", "refuse"] {
        let args = profile(given);
        let error = refused(&args.iter().map(String::as_str).collect::<Vec<_>>());
        assert!(
            error.contains("`parent` is not monotone along the typical curve of subject `subject-01`, endpoint `DV_Metabolite`"),
            "{given}: {error}"
        );
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_trace_source_must_hold_an_output_trace() {
    let dir = scratch("traces");
    let events = "validation/observation_profiles/fixtures/sparse.events.json";
    // No trace given, even with a diagnostics report as a file.
    let error = refused(&[
        "plot",
        "observations",
        events,
        "--curve-source",
        "trace",
        "--diagnostics",
        "validation/plotting/fixtures/golden_bundle/diagnostics.json",
    ]);
    assert!(
        error.contains(
            "`--curve-source trace` reads its curves from output-trace reports: give --trace"
        ),
        "{error}"
    );
    // A valid bundle of another kind holds none.
    let bundle = surface(&dir);
    let error = refused(&[
        "plot",
        "observations",
        events,
        "--curve-source",
        "trace",
        "--trace",
        &s(&bundle),
        "--subject",
        "simple-01",
    ]);
    assert!(
        error.contains(&format!(
            "the bundle {} holds no output-trace report (an artifact of kind output_trace_report)",
            bundle.display()
        )),
        "{error}"
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_source_that_is_not_what_its_schema_says_is_refused_naming_the_file() {
    let dir = scratch("schemas");
    let fake = |name: &str, schema: &str| {
        let path = dir.join(name);
        fs::write(&path, format!("{{\"schema_version\":\"{schema}\"}}")).unwrap();
        s(&path)
    };
    let geometry = fake("geometry.json", "mantra.geometry-report/v1alpha2");
    let surface = fake("surface.json", "mantra.surface-exploration-report/v1alpha1");
    let sensitivity = fake(
        "sensitivity.json",
        "mantra.local-sensitivity-report/v1alpha1",
    );
    let derived = fake("derived.json", "mantra.derived-metric-vpc-summary/v1alpha1");
    let categorical = fake(
        "categorical.json",
        "mantra.categorical-vpc-summary/v1alpha1",
    );
    let survival = fake("survival.json", "mantra.survival-vpc-summary/v1alpha1");
    let process = fake("process.json", "mantra.event-process-vpc-summary/v1alpha1");
    let text = dir.join("trace.txt");
    fs::write(&text, "not json").unwrap();
    let text = s(&text);
    for (args, message) in [
        (
            vec!["slice", &geometry],
            format!("{geometry} is not a geometry report"),
        ),
        (
            vec!["spectrum", &geometry],
            format!("{geometry} is not a geometry report"),
        ),
        (
            vec!["slice", &surface],
            format!("{surface} is not a surface exploration report"),
        ),
        (
            vec!["sensitivity", &sensitivity],
            format!("{sensitivity} is not a local sensitivity report"),
        ),
        (
            vec!["vpc", &derived],
            format!("{derived} is not a derived-metric VPC summary"),
        ),
        (
            vec!["vpc", &categorical],
            format!("{categorical} is not a categorical VPC summary"),
        ),
        (
            vec!["vpc", &survival],
            format!("{survival} is not a Kaplan-Meier VPC summary"),
        ),
        (
            vec!["vpc", &process],
            format!("{process} is not an event-process VPC summary"),
        ),
        (vec!["trace", &text], format!("{text} is not JSON")),
        // A geometry report's probes are curves, with no point table.
        (
            vec!["slice", &geometry, "--view", "contours"],
            "a geometry report's profile probes are curves: a contour view is of a surface exploration over two coordinates".into(),
        ),
        (
            vec!["slice", &geometry, "--points", "points.ndjson"],
            "--points is a surface exploration's point table; a geometry report holds its probes"
                .into(),
        ),
        (
            vec!["slice", &geometry, "--aspect", "equal"],
            "--aspect is of a surface exploration over two coordinates; a geometry report's profile probes are curves".into(),
        ),
    ] {
        let mut full = vec!["plot"];
        full.extend(args.iter().copied());
        let error = refused(&full);
        assert!(error.contains(&message), "{args:?}: {error}");
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_tornado_reads_a_metric_and_quantity_a_trajectory_does_not() {
    let dir = scratch("tornado");
    let report = dir.join("sensitivity.json");
    let r = s(&report);
    let output = mantra(&[
        "explore-sensitivity",
        &format!("{EXPLORE}/simple.model.json"),
        &format!("{EXPLORE}/simple.events.json"),
        &format!("{EXPLORE}/sensitivity_metrics.request.json"),
        "--output",
        &r,
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let time = ok(&[
        "plot",
        "sensitivity",
        &r,
        "--view",
        "tornado",
        "--metric",
        "tmax",
        "--quantity",
        "time",
    ]);
    assert_eq!(time["x"]["label"], "relative sensitivity of tmax (time)");
    let value = ok(&[
        "plot",
        "sensitivity",
        &r,
        "--view",
        "tornado",
        "--metric",
        "tmax",
    ]);
    assert_eq!(value["x"]["label"], "relative sensitivity of tmax (value)");
    let error = refused(&[
        "plot",
        "sensitivity",
        &r,
        "--view",
        "trajectory",
        "--metric",
        "tmax",
    ]);
    assert!(
        error.contains("--metric and --quantity choose the tornado's metric"),
        "{error}"
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_model_map_tile_counts_from_one_within_declared_columns() {
    let model = "fixtures/one_compartment_oral.model.json";
    let error = refused(&["plot", "model-map", model, "--tile-columns", "0"]);
    assert!(error.contains("--tile-columns: at least one"), "{error}");
    for args in [
        &["--tile", "2"][..],
        &["--tile-columns", "2", "--tile", "0"][..],
    ] {
        let mut full = vec!["plot", "model-map", model];
        full.extend(args);
        let error = refused(&full);
        assert!(
            error.contains("--tile counts from 1 and is read with --tile-columns"),
            "{args:?}: {error}"
        );
    }
}

#[test]
fn a_grid_s_differentials_are_drawn_over_its_surface_and_their_flags_need_vectors() {
    let grid = "validation/vectors/fixtures/grid.bundle";
    let figure = ok(&[
        "plot",
        "slice",
        grid,
        "--view",
        "contours",
        "--vectors",
        "--representation",
        "identity-chart-euclidean",
        "--stride",
        "2,2",
    ]);
    let vector = figure["layers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|l| l["geom"]["kind"] == "vector")
        .unwrap();
    // Centred on its point, one length, every second grid point on each axis.
    assert_eq!(vector["vector"]["display"]["anchor"], "middle");
    assert_eq!(
        vector["vector"]["display"]["length"]["kind"],
        "direction_only"
    );
    assert_eq!(
        vector["stat"]["parameters"]["selected"],
        serde_json::json!(25)
    );
    let sources: Vec<&str> = figure["provenance"]["sources"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["kind"].as_str().unwrap())
        .collect();
    assert!(
        sources.contains(&"surface_exploration_points"),
        "{sources:?}"
    );
    // Without --vectors no table is read beyond the surface's, and nothing is drawn.
    let plain = ok(&["plot", "slice", grid, "--view", "contours"]);
    assert!(!plain.to_string().contains("\"vector\""));
    // A vector flag alone is refused, as is a bare covector.
    assert!(refused(&[
        "plot",
        "slice",
        grid,
        "--stride",
        "2,2",
        "--length-px",
        "20"
    ])
    .contains("--length-px, --stride draws the exploration's differentials: give --vectors"));
    assert!(
        refused(&["plot", "slice", grid, "--vectors"]).contains("a differential is not a tangent")
    );
    // An exploration that kept none says which summaries keep them.
    let dir = scratch("differentials");
    let bare = surface(&dir);
    assert!(refused(&[
        "plot",
        "slice",
        &s(&bare),
        "--vectors",
        "--representation",
        "identity-chart-euclidean"
    ])
    .contains("`gradient_activity` or `grid_differential` summary"));
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_grid_s_differentials_are_lifted_onto_its_surface_and_their_flags_need_vectors() {
    let grid = "validation/vectors/fixtures/grid.bundle";
    let figure = ok(&[
        "plot",
        "surface",
        grid,
        "--vectors",
        "--representation",
        "identity-chart-euclidean",
        "--stride",
        "2,2",
        "--offset",
        "1,1",
        "--bias-px",
        "8",
    ]);
    let layers = figure["layers"].as_array().unwrap();
    let vector = layers
        .iter()
        .find(|l| l["geom"]["kind"] == "vector")
        .unwrap();
    assert_eq!(vector["graph_lift"]["surface"], "surface");
    assert_eq!(vector["graph_lift"]["bias_px"], 8.0);
    assert!(vector["graph_lift"]["height_derivative"]
        .as_str()
        .unwrap()
        .contains("never the mesh's"));
    assert_eq!(vector["mapping"]["w"], "w");
    assert_eq!(vector["vector"]["display"]["anchor"], "middle");
    assert_eq!(
        vector["stat"]["parameters"]["selected"],
        serde_json::json!(16)
    );
    // Each arrow's height change is its own gradient times its drawn components: |g|^2.
    let arrows = figure["tables"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["id"] == vector["table"])
        .unwrap();
    let column = |name: &str| -> Vec<f64> {
        arrows["columns"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == name)
            .unwrap()["values"]["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    };
    let (u, v, w) = (column("u"), column("v"), column("w"));
    for k in 0..u.len() {
        assert_eq!(w[k], u[k] * u[k] + v[k] * v[k]);
    }
    // A vector flag alone is refused; a decision report holds no differentials.
    assert!(refused(&["plot", "surface", grid, "--bias-px", "8"])
        .contains("--bias-px draws the exploration's differentials: give --vectors"));
    let dir = scratch("lifted");
    let decision = dir.join("decision.json");
    fs::write(
        &decision,
        br#"{"schema_version": "mantra.decision-report/v1alpha1"}"#,
    )
    .unwrap();
    assert!(refused(&["plot", "surface", &s(&decision), "--vectors"])
        .contains("a decision or design report holds none"));
    let _ = fs::remove_dir_all(dir);
}
