//! Builds the contour-view figures of `validation/contours/` (issue #351) from the committed grid
//! fixtures, for `validation/scripts/contours_evidence.py` to check against its own oracle and to
//! render through `mantra plot render`.
//!
//!     contour_evidence FIXTURES_DIR OUT_DIR
//!
//! Each fixture (`*.grid.json`) holds a grid's vertices and the views to build from it; each view
//! is written as `OUT_DIR/<id>.figure.json`, or, where the fixture expects a refusal, its message
//! is recorded. Every figure is built a second time from the vertices in another order (reversed,
//! then rotated by a third), and both digests are written to `OUT_DIR/builds.json` with the
//! refusals, so the study can hold the figure to its row order.

use mantra_plot::contour::{grid_figure, ContourRequest, LevelRule, MissingPolicy, SurfaceView};
use mantra_plot::{Aspect, OutOfRange, PaletteKind, Scale, Transform};
use serde_json::{json, Value};
use std::path::Path;

fn transform(word: Option<&str>) -> Transform {
    match word.unwrap_or("linear") {
        "log10" => Transform::Log10,
        "sqrt" => Transform::Sqrt,
        _ => Transform::Linear,
    }
}

fn view_of(word: &str) -> SurfaceView {
    match word {
        "contours" => SurfaceView::Contours,
        "filled_contours" => SurfaceView::FilledContours,
        "tiles_contours" => SurfaceView::TilesContours,
        "gradient_contours" => SurfaceView::GradientContours,
        other => panic!("unknown view {other}"),
    }
}

fn request(view: &Value) -> ContourRequest {
    let mut r = ContourRequest::default();
    if let Some(levels) = view["levels"].as_str() {
        r.levels = LevelRule::parse(levels).expect("levels");
    }
    r.value_transform = transform(view["value_transform"].as_str());
    if view["palette"].as_str() == Some("diverging") {
        r.palette = PaletteKind::Diverging;
    }
    if let Some([a, b]) = view["limits"].as_array().map(|l| l.as_slice()) {
        r.limits = Some([a.as_f64().unwrap(), b.as_f64().unwrap()]);
    }
    r.midpoint = view["midpoint"].as_f64();
    if view["out_of_range"].as_str() == Some("clip") {
        r.out_of_range = OutOfRange::Clip;
    }
    if view["missing"].as_str() == Some("mask") {
        r.missing = MissingPolicy::Mask;
    }
    if let Some(h) = view["strip_height"].as_f64() {
        r.strip_height = h;
    }
    r
}

fn axis(spec: &Value) -> Scale {
    Scale::continuous(spec["label"].as_str().unwrap_or("x"))
        .with_transform(transform(spec["transform"].as_str()))
        .with_reverse(spec["reverse"].as_bool().unwrap_or(false))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (fixtures, out) = match args.as_slice() {
        [_, f, o] => (Path::new(f), Path::new(o)),
        _ => panic!("usage: contour_evidence FIXTURES_DIR OUT_DIR"),
    };
    std::fs::create_dir_all(out).expect("output directory");
    let mut paths: Vec<_> = std::fs::read_dir(fixtures)
        .expect("fixtures")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.to_string_lossy().ends_with(".grid.json"))
        .collect();
    paths.sort();
    let mut builds = Vec::new();
    for path in paths {
        let fixture: Value =
            serde_json::from_slice(&std::fs::read(&path).expect("read")).expect("fixture JSON");
        let vertices: Vec<(f64, f64, Option<f64>)> = fixture["vertices"]
            .as_array()
            .expect("vertices")
            .iter()
            .map(|v| {
                (
                    v[0].as_f64().unwrap(),
                    v[1].as_f64().unwrap(),
                    v[2].as_f64(),
                )
            })
            .collect();
        let mut permuted = vertices.clone();
        permuted.reverse();
        let third = permuted.len() / 3;
        permuted.rotate_left(third);
        for spec in fixture["views"].as_array().expect("views") {
            let id = spec["id"].as_str().expect("id");
            let build = |v: &[(f64, f64, Option<f64>)]| {
                grid_figure(
                    fixture["title"].as_str().unwrap_or(id),
                    axis(&fixture["x"]),
                    axis(&fixture["y"]),
                    fixture["value_label"].as_str().unwrap_or("value"),
                    fixture["unit"].as_str(),
                    v,
                    view_of(spec["view"].as_str().expect("view")),
                    &request(spec),
                )
                .map(|mut figure| {
                    // A view may declare its panel's aspect (issue #360).
                    match spec["aspect"].as_str() {
                        Some("equal") => figure.aspect = Some(Aspect::Equal),
                        Some(other) => panic!("{id}: unknown aspect {other}"),
                        None => {}
                    }
                    figure
                })
            };
            match (build(&vertices), build(&permuted)) {
                (Ok(figure), Ok(again)) => {
                    let problems = figure.problems(&[]);
                    assert!(problems.is_empty(), "{id}: {problems:?}");
                    std::fs::write(
                        out.join(format!("{id}.figure.json")),
                        mantra_plot::to_json(&figure),
                    )
                    .expect("write");
                    builds.push(json!({
                        "id": id,
                        "fixture": fixture["name"],
                        "digest": figure.digest(),
                        "permuted_digest": again.digest(),
                        "refusal": null,
                    }));
                }
                (Err(e), Err(again)) => builds.push(json!({
                    "id": id,
                    "fixture": fixture["name"],
                    "digest": null,
                    "permuted_digest": null,
                    "refusal": e.0,
                    "permuted_refusal": again.0,
                })),
                (a, b) => panic!(
                    "{id}: built {} in one order and {} in the other",
                    a.is_ok(),
                    b.is_ok()
                ),
            }
        }
    }
    std::fs::write(
        out.join("builds.json"),
        serde_json::to_string_pretty(&builds).expect("json") + "\n",
    )
    .expect("write");
    println!("wrote {} builds to {}", builds.len(), out.display());
}
