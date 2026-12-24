//! Builds the surface figures of `validation/surfaces/` (issue #361) from the committed fixtures,
//! for `validation/scripts/surfaces_evidence.py` to check against its own oracle and to render
//! through `mantra plot render`.
//!
//!     surface_evidence FIXTURES_DIR OUT_DIR
//!
//! Each fixture (`*.surface.json`) holds a grid's samples with their states, the axes and the
//! scenes to draw them in; each scene is written as `OUT_DIR/<id>.figure.json`, or, where the
//! scene expects a refusal, its message is recorded. Every figure is built a second time from the
//! samples in another order, and both digests are written to `OUT_DIR/builds.json`.

use mantra_plot::surface::{
    surface, SampleState, SurfaceAxes, SurfaceGridSource, SurfaceRequest, SurfaceSample,
};
use mantra_plot::{
    Camera, FrameAxis, FrameDomains, PaletteKind, Playback, Projection, Scale, Scene3d, Shading,
    Transform,
};
use serde_json::{json, Value};
use std::path::Path;

fn scale(spec: &Value) -> Scale {
    let limits = spec["limits"]
        .as_array()
        .map(|l| [l[0].as_f64().unwrap(), l[1].as_f64().unwrap()]);
    Scale::Continuous {
        label: spec["label"].as_str().unwrap_or("x").to_string(),
        unit: spec["unit"].as_str().map(str::to_string),
        transform: match spec["transform"].as_str().unwrap_or("linear") {
            "log10" => Transform::Log10,
            "sqrt" => Transform::Sqrt,
            _ => Transform::Linear,
        },
        limits,
        breaks: None,
        reverse: spec["reverse"].as_bool().unwrap_or(false),
        numbers: None,
    }
}

struct Fixture {
    axes: SurfaceAxes,
    samples: Vec<SurfaceSample>,
    frame: Option<FrameAxis>,
}

impl SurfaceGridSource for Fixture {
    fn axes(&self) -> SurfaceAxes {
        self.axes.clone()
    }
    fn samples(&self) -> Vec<SurfaceSample> {
        self.samples.clone()
    }
    fn frame(&self) -> Option<FrameAxis> {
        self.frame.clone()
    }
}

fn samples(fixture: &Value) -> Vec<SurfaceSample> {
    fixture["samples"]
        .as_array()
        .expect("samples")
        .iter()
        .map(|s| {
            let reason = || s["reason"].as_str().unwrap_or("no reason").to_string();
            SurfaceSample {
                id: s["id"].as_str().expect("id").to_string(),
                x: s["x"].as_f64().expect("x"),
                y: s["y"].as_f64().expect("y"),
                state: match s["state"].as_str().unwrap_or("finite") {
                    "finite" => SampleState::Finite(s["z"].as_f64().unwrap_or(f64::NAN)),
                    "missing" => SampleState::Missing,
                    "failed" => SampleState::Failed(reason()),
                    "excluded" => SampleState::Excluded(reason()),
                    "out_of_bounds" => SampleState::OutOfBounds(reason()),
                    other => panic!("unknown state {other}"),
                },
                producer_state: s["producer_state"].as_str().map(str::to_string),
                frame: s["frame"].as_str().map(str::to_string),
            }
        })
        .collect()
}

fn request(view: &Value) -> SurfaceRequest {
    let camera = &view["camera"];
    let mut scene = Scene3d {
        camera: Camera {
            azimuth_deg: camera["azimuth_deg"].as_f64().unwrap_or(-60.0),
            elevation_deg: camera["elevation_deg"].as_f64().unwrap_or(30.0),
            roll_deg: camera["roll_deg"].as_f64().unwrap_or(0.0),
            projection: match camera["distance"].as_f64() {
                Some(distance) => Projection::Perspective { distance },
                None => Projection::Orthographic,
            },
        },
        mesh_lines: view["mesh_lines"].as_bool().unwrap_or(false),
        shading: match view["shading"].as_str() {
            Some("two_sided_v1") => Shading::TwoSidedV1,
            _ => Shading::FlatV1,
        },
        ..Scene3d::default()
    };
    if let Some(a) = view["box_aspect"].as_array() {
        scene.box_aspect = [0, 1, 2].map(|k| a[k].as_f64().unwrap());
    }
    if let Some(n) = view["max_cells"].as_u64() {
        scene.max_cells = n as usize;
    }
    SurfaceRequest {
        scene,
        palette: if view["palette"].as_str() == Some("diverging") {
            PaletteKind::Diverging
        } else {
            PaletteKind::Sequential
        },
        color_limits: view["color_limits"]
            .as_array()
            .map(|l| [l[0].as_f64().unwrap(), l[1].as_f64().unwrap()]),
        midpoint: view["midpoint"].as_f64(),
        poster: view["poster"].as_str().map(str::to_string),
        domains: view
            .get("domains")
            .map(|d| serde_json::from_value::<FrameDomains>(d.clone()).expect("domains"))
            .unwrap_or_default(),
        playback: Playback::default(),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (fixtures, out) = match args.as_slice() {
        [_, f, o] => (Path::new(f), Path::new(o)),
        _ => panic!("usage: surface_evidence FIXTURES_DIR OUT_DIR"),
    };
    std::fs::create_dir_all(out).expect("output directory");
    let mut paths: Vec<_> = std::fs::read_dir(fixtures)
        .expect("fixtures")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.to_string_lossy().ends_with(".surface.json"))
        .collect();
    paths.sort();
    let mut builds = Vec::new();
    for path in paths {
        let fixture: Value =
            serde_json::from_slice(&std::fs::read(&path).expect("read")).expect("fixture JSON");
        let axes = SurfaceAxes {
            x: scale(&fixture["x"]),
            y: scale(&fixture["y"]),
            z: scale(&fixture["z"]),
            quantity: fixture["quantity"].as_str().expect("quantity").to_string(),
            objective: fixture["objective"].as_str().map(str::to_string),
        };
        let original = samples(&fixture);
        let mut permuted = original.clone();
        permuted.reverse();
        let third = permuted.len() / 3;
        permuted.rotate_left(third);
        for view in fixture["views"].as_array().expect("views") {
            let id = view["id"].as_str().expect("id");
            let build = |s: &[SurfaceSample]| {
                surface(
                    fixture["title"].as_str().unwrap_or(id),
                    &Fixture {
                        axes: axes.clone(),
                        samples: s.to_vec(),
                        frame: fixture
                            .get("frame_axis")
                            .map(|a| serde_json::from_value(a.clone()).expect("frame axis")),
                    },
                    &request(view),
                )
            };
            match (build(&original), build(&permuted)) {
                (Ok(figure), Ok(again)) => {
                    let problems = figure.problems(&[]);
                    assert!(problems.is_empty(), "{id}: {problems:?}");
                    std::fs::write(
                        out.join(format!("{id}.figure.json")),
                        mantra_plot::to_json(&figure),
                    )
                    .expect("write");
                    builds.push(json!({
                        "id": id, "fixture": fixture["name"], "digest": figure.digest(),
                        "permuted_digest": again.digest(), "refusal": null,
                    }));
                }
                (Err(e), Err(again)) => builds.push(json!({
                    "id": id, "fixture": fixture["name"], "digest": null,
                    "refusal": e, "permuted_refusal": again,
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
