//! Surfaces (issue #361): one regular-grid contract and one builder draw a named objective over an
//! exploration's tensor grid, with a failed evaluation left as a hole and every state kept, and a
//! decision criterion over a declared grid of candidates, with no change to the renderer. The
//! builder refuses a scattered or oversized grid, a duplicated id and a disguised non-finite value
//! by name.

use mantra_explore::{ExplorationReport, PointRecord};
use mantra_plot::surface::{
    surface, SampleState, SurfaceAxes, SurfaceGridSource, SurfaceRequest, SurfaceSample,
};
use mantra_plot::surface_sources::{
    decision_surface, dose_time_surface, exploration_surface, sampling_surface,
};
use mantra_plot::*;
use mantra_plot_render::{render_svg, RenderSettings};
use mantra_plot_spec::theme::resolve;
use serde_json::{json, Value};
use std::path::Path;

struct Samples(Vec<SurfaceSample>);

impl SurfaceGridSource for Samples {
    fn axes(&self) -> SurfaceAxes {
        SurfaceAxes {
            x: Scale::continuous("dose").with_unit(Some("mg".into())),
            y: Scale::continuous("time").with_unit(Some("h".into())),
            z: Scale::continuous("criterion"),
            quantity: "a declared criterion".into(),
            objective: Some("criterion".into()),
        }
    }
    fn samples(&self) -> Vec<SurfaceSample> {
        self.0.clone()
    }
    fn notes(&self) -> Vec<String> {
        vec!["the source's own note".into()]
    }
    fn source(&self) -> Option<SourceRef> {
        Some(SourceRef {
            kind: "fixture".into(),
            id: None,
            digest: None,
        })
    }
}

fn sample(id: &str, x: f64, y: f64, state: SampleState) -> SurfaceSample {
    SurfaceSample {
        id: id.into(),
        x,
        y,
        state,
        producer_state: None,
        frame: None,
    }
}

/// A 3 x 3 grid of `x y`, one sample failed, one missing, one excluded, one out of bounds.
fn grid() -> Vec<SurfaceSample> {
    let mut out = Vec::new();
    for (j, y) in [1.0, 2.0, 3.0].iter().enumerate() {
        for (i, x) in [10.0, 20.0, 30.0].iter().enumerate() {
            let k = j * 3 + i;
            let state = match k {
                1 => SampleState::Failed("the simulation failed".into()),
                3 => SampleState::Missing,
                5 => SampleState::Excluded("outside the declared region".into()),
                7 => SampleState::OutOfBounds("past a declared bound".into()),
                _ => SampleState::Finite(x * y),
            };
            out.push(sample(&format!("s{k}"), *x, *y, state));
        }
    }
    out
}

#[test]
fn every_sample_is_kept_with_its_state_and_the_finite_heights_are_the_surface() {
    let mut samples = grid();
    samples.reverse();
    let figure = surface("surface", &Samples(samples), &SurfaceRequest::default()).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    // The same figure whatever order the samples come in.
    assert_eq!(
        to_json(&figure),
        to_json(&surface("surface", &Samples(grid()), &SurfaceRequest::default()).unwrap())
    );
    let table = figure.table("samples").unwrap();
    assert_eq!(table.rows(), 9);
    let state = table.column("state").unwrap();
    let words: Vec<&str> = (0..9).map(|r| state.values.text_at(r).unwrap()).collect();
    assert_eq!(
        words,
        [
            "finite",
            "failed",
            "finite",
            "missing",
            "finite",
            "excluded",
            "finite",
            "out_of_bounds",
            "finite"
        ]
    );
    let z = table.column("z").unwrap();
    assert_eq!(z.values.number_at(0), Some(10.0));
    assert_eq!(z.values.number_at(1), None);
    assert_eq!(
        table.column("reason").unwrap().values.text_at(1),
        Some("the simulation failed")
    );
    assert_eq!(figure.layers.len(), 1);
    assert_eq!(figure.layers[0].geom, Geom::Surface);
    assert_eq!(figure.layers[0].name, "a declared criterion");
    assert!(figure.scene.is_some());
    assert_eq!(figure.z.as_ref().unwrap().label(), "criterion");
    assert_eq!(figure.provenance.objective.as_deref(), Some("criterion"));
    assert_eq!(
        figure.notes,
        [
            "a declared criterion: 9 samples on a 3 x 3 grid (4 cells), 5 finite; 1 missing; 1 failed; 1 excluded; 1 out of bounds",
            "a sample without a finite value is a hole: every triangle touching it is left undrawn, and nothing is filled in",
            "`s1` failed: the simulation failed",
            "`s5` excluded: outside the declared region",
            "`s7` out of bounds: past a declared bound",
            "the source's own note",
        ]
    );
    // It draws, every cell touching a sample without a value a hole.
    let theme = resolve(&Theme::light(), &[]).unwrap();
    let rendered = render_svg(&figure, &theme, &RenderSettings::default()).unwrap();
    assert_eq!(rendered.scenes[0].cells, 4);
    assert_eq!(rendered.scenes[0].hole_cells, 4);
}

#[test]
fn a_scattered_oversized_or_disguised_set_of_samples_is_refused_by_name() {
    let refuse = |samples: Vec<SurfaceSample>, request: &SurfaceRequest| {
        surface("s", &Samples(samples), request).unwrap_err()
    };
    let mut scattered = grid();
    scattered[8].x = 31.0;
    assert_eq!(
        refuse(scattered, &SurfaceRequest::default()),
        "the samples are not one complete grid: 9 vertices on 4 x and 3 y: an irregular or scattered table is not a rectilinear grid"
    );
    let mut twice = grid();
    twice[2].id = "s0".into();
    assert_eq!(
        refuse(twice, &SurfaceRequest::default()),
        "the sample id `s0` is supplied twice"
    );
    let mut disguised = grid();
    disguised[0].state = SampleState::Finite(f64::NAN);
    assert_eq!(
        refuse(disguised, &SurfaceRequest::default()),
        "the sample `s0` is `finite` with the value NaN: a non-finite value is a state, not a number"
    );
    let mut small = SurfaceRequest::default();
    small.scene.max_cells = 3;
    assert_eq!(
        refuse(grid(), &small),
        "the surface has 4 cells; the scene draws at most 3 (`max_cells`): a surface is never decimated"
    );
    let mut line = grid();
    line.truncate(3);
    assert!(refuse(line, &SurfaceRequest::default())
        .starts_with("the samples are not one complete grid: 3 distinct x and 1 distinct y"));
}

fn bundle(name: &str) -> Vec<u8> {
    std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../validation/plotting/fixtures/cl_held.bundle")
            .join(name),
    )
    .unwrap()
}

/// A 3 x 3 tensor grid over log_CL and log_V, its centre failed and a corner's profile stopped.
fn exploration() -> (ExplorationReport, Vec<PointRecord>) {
    let mut raw: Value = serde_json::from_slice(&bundle("report.json")).unwrap();
    let template: Value = String::from_utf8(bundle("points.ndjson"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .find(|v| v.get("stream_header").is_none())
        .unwrap();
    let mut a = raw["axes"][0].clone();
    a["values"] = json!([1.0, 1.5, 2.5]);
    raw["axes"] = json!([a, {
        "coordinate": "log_V", "coordinate_index": 1, "chart": "log_positive",
        "anchor_value": 3.0, "min": 2.0, "max": 4.0, "values": [2.0, 3.0, 4.0]
    }]);
    let mut points = Vec::new();
    for i in 0..3 {
        for j in 0..3 {
            let mut p = template.clone();
            let (x, y) = ([1.0, 1.5, 2.5][i], [2.0, 3.0, 4.0][j]);
            p["point_id"] = json!(i * 3 + j);
            p["grid_index"] = json!([i, j]);
            p["axis_values"] = json!([x, y]);
            p["value"] = json!((x - 1.5f64).powi(2) + (y - 3.0f64).powi(2));
            points.push(p);
        }
    }
    points[4]["status"] = json!("evaluation_failed");
    points[4]["value"] = Value::Null;
    points[4]["failure"] = json!("a mode search failed");
    points[8]["status"] = json!("profile_at_bound");
    (
        serde_json::from_value(raw).unwrap(),
        points
            .iter()
            .map(|p| serde_json::from_value(p.clone()).unwrap())
            .collect(),
    )
}

#[test]
fn an_exploration_s_objective_is_a_surface_named_exactly_with_its_failure_a_hole() {
    let (report, points) = exploration();
    let source = exploration_surface(&report, &points).unwrap();
    assert_eq!(source.axes.quantity, "laplace_continuous_observed_nll");
    assert_eq!(source.axes.x.label(), "log_CL (log_positive)");
    assert_eq!(source.axes.y.label(), "log_V (log_positive)");
    assert_eq!(
        source.samples[4].state,
        SampleState::Failed("a mode search failed".into())
    );
    assert_eq!(
        source.samples[4].producer_state.as_deref(),
        Some("evaluation_failed")
    );
    assert!(matches!(source.samples[8].state, SampleState::Finite(_)));
    assert_eq!(
        source.samples[8].producer_state.as_deref(),
        Some("profile_at_bound")
    );
    let figure = surface(&source.title, &source, &SurfaceRequest::default()).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    assert_eq!(
        figure.title,
        "The laplace continuous observed nll over log_CL and log_V"
    );
    // Never a bare "likelihood": the layer, the scale and the provenance name the evaluand.
    assert_eq!(figure.layers[0].name, "laplace_continuous_observed_nll");
    assert_eq!(
        figure.provenance.objective.as_deref(),
        Some("laplace_continuous_observed_nll")
    );
    assert!(figure
        .notes
        .iter()
        .any(|n| n == "1 profiles at a declared bound, drawn at their bounded minimum"));
    assert!(figure
        .notes
        .iter()
        .any(|n| n.starts_with("held_at_anchor nuisance coordinates")));
    let producer = figure
        .table("samples")
        .unwrap()
        .column("producer_state")
        .unwrap();
    assert_eq!(producer.values.text_at(8), Some("profile_at_bound"));
    // A design that is not a grid, or a grid of another dimension, is refused.
    let mut sobol = report.clone();
    sobol.design = "scrambled_sobol:2^4x2".into();
    assert!(exploration_surface(&sobol, &points)
        .unwrap_err()
        .starts_with("a `scrambled_sobol:2^4x2` design is not a grid"));
    let mut one = report;
    one.axes.truncate(1);
    assert_eq!(
        exploration_surface(&one, &points).unwrap_err(),
        "a surface is over two coordinates; this exploration scanned 1"
    );
}

fn decision() -> mantra_design::DecisionReport {
    let root = format!(
        "{}/../../validation/decision/fixtures",
        env!("CARGO_MANIFEST_DIR")
    );
    let package = mantra_model::load_model_package(
        &std::fs::read(format!("{root}/decision_oral.model.json")).unwrap(),
    )
    .unwrap()
    .package;
    let hash = package.semantic_hash().unwrap();
    let events = mantra_data::load_event_document(
        &std::fs::read(format!("{root}/decision_oral.events.json")).unwrap(),
    )
    .unwrap()
    .document;
    let request: mantra_design::DecisionRequest = serde_json::from_value(json!({
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [
            {"id": "dose", "kind": "event_amount",
             "selector": {"kind": "dose_tag", "tag": "GROUP", "level": "LIGHT"},
             "domain": {"kind": "discrete", "values": [25.0, 50.0, 100.0]}, "unit": "mg"},
            {"id": "interval", "kind": "dose_interval",
             "selector": {"kind": "dose_tag", "tag": "GROUP", "level": "LIGHT"},
             "domain": {"kind": "discrete", "values": [6.0, 8.0, 12.0]}, "unit": "h"},
            {"id": "heavy", "kind": "event_amount",
             "selector": {"kind": "dose_tag", "tag": "GROUP", "level": "HEAVY"},
             "domain": {"kind": "discrete", "values": [50.0, 200.0]}, "unit": "mg"}
        ],
        "criteria": [{"id": "auc", "role": "objective",
            "statistic": {"kind": "target_loss",
                "metric": {"target": {"endpoint": "DV"},
                           "trajectory": {"kind": "continuous_prediction",
                                          "window": {"start": 0.0, "end": 24.0},
                                          "event_side": "after"},
                           "metric": {"kind": "integral"}},
                "error": "log_ratio", "target": 12.0, "reduction": "rmse"}}],
        "strategy": {"kind": "enumerate", "declare_grid": true}
    }))
    .unwrap();
    mantra_design::run_decision(
        &package.compile().unwrap(),
        &events,
        &request,
        &mantra_model::RuntimePolicy::default(),
        &hash,
    )
    .unwrap()
}

#[test]
fn a_decision_criterion_over_its_declared_grid_is_the_same_kind_of_surface() {
    let report = decision();
    let source = decision_surface(
        &report,
        "auc",
        "dose",
        "interval",
        None,
        &[("heavy".into(), 200.0)],
    )
    .unwrap();
    assert_eq!(source.samples.len(), 9);
    assert_eq!(source.axes.x.label(), "dose");
    assert_eq!(source.axes.x.unit(), Some("mg"));
    assert_eq!(source.axes.y.unit(), Some("h"));
    // Each sample is its candidate's criterion value at its grid coordinates.
    let grid = report.grid.as_ref().unwrap();
    for s in &source.samples {
        let index: usize = s.id.trim_start_matches("candidate ").parse().unwrap();
        let candidate = &report.candidates[index];
        assert_eq!(candidate.assignment["dose"][0], s.x);
        assert_eq!(candidate.assignment["interval"][0], s.y);
        assert_eq!(candidate.assignment["heavy"][0], 200.0);
        let at = grid.coordinates(index);
        assert_eq!(grid.axes[2].values[at[2]], 200.0);
        let value = candidate
            .criteria
            .iter()
            .find(|c| c.id == "auc")
            .unwrap()
            .value;
        assert_eq!(s.state.value(), value);
    }
    let figure = surface(&source.title, &source, &SurfaceRequest::default()).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    assert_eq!(figure.title, "Criterion auc over dose and interval");
    assert!(figure.notes.iter().any(|n| n == "held: heavy = 200"));
    // The same renderer, unchanged, draws it.
    let theme = resolve(&Theme::light(), &[]).unwrap();
    let rendered = render_svg(&figure, &theme, &RenderSettings::default()).unwrap();
    assert_eq!(rendered.scenes[0].cells, 4);
    // Every refusal names what it needs.
    let refuse = |c: &str, x: &str, y: &str, fixed: &[(String, f64)]| {
        decision_surface(&report, c, x, y, None, fixed).unwrap_err()
    };
    assert_eq!(
        refuse("auc", "dose", "interval", &[]),
        "the grid's axis `heavy[0]` is neither plotted, the frames, nor held: hold it at one of [50.0, 200.0]"
    );
    assert_eq!(
        refuse("auc", "dose", "dose", &[]),
        "`dose` is named for both axes"
    );
    assert_eq!(
        refuse("auc", "dose", "lag", &[]),
        "the grid has no axis `lag` (it has dose[0], interval[0], heavy[0])"
    );
    assert_eq!(
        refuse("auc", "dose", "interval", &[("heavy".into(), 75.0)]),
        "75 is not a value of `heavy` ([50.0, 200.0])"
    );
    assert_eq!(
        refuse("auc", "dose", "interval", &[("dose".into(), 25.0)]),
        "`dose` is a plotted axis; it is not held"
    );
    assert_eq!(
        refuse("cmax", "dose", "interval", &[("heavy".into(), 200.0)]),
        "the request has no criterion `cmax` (it has auc)"
    );
    let mut bare = report.clone();
    bare.grid = None;
    assert_eq!(
        decision_surface(&bare, "auc", "dose", "interval", None, &[]).unwrap_err(),
        "the decision report declares no grid: run an `enumerate` or `points_per_axis` `scan` request with `declare_grid`"
    );
}

#[test]
fn a_decision_grid_s_third_axis_is_the_frames_and_each_frame_is_its_candidates() {
    let report = decision();
    let source = decision_surface(&report, "auc", "dose", "interval", Some("heavy"), &[]).unwrap();
    assert_eq!(source.samples.len(), 18);
    let axis = source.frame.as_ref().unwrap();
    assert_eq!(axis.label, "heavy");
    assert_eq!(axis.unit.as_deref(), Some("mg"));
    assert_eq!(axis.frames.len(), 2);
    let figure = surface(&source.title, &source, &SurfaceRequest::default()).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    assert_eq!(figure.frame_ids(), ["frame 0", "frame 1"]);
    // Each frame is the candidates at that value of `heavy`, nothing else.
    let grid = report.grid.as_ref().unwrap();
    for (k, id) in figure.frame_ids().iter().enumerate() {
        let frame = figure.select_frame(id).unwrap();
        let table = frame.table("samples").unwrap();
        let ids = table.column("id").unwrap();
        assert_eq!(table.rows(), 9);
        for r in 0..9 {
            let index: usize = ids
                .values
                .text_at(r)
                .unwrap()
                .trim_start_matches("candidate ")
                .parse()
                .unwrap();
            assert_eq!(grid.coordinates(index)[2], k);
        }
        assert_eq!(
            frame.notes[0],
            format!("heavy = {} mg ({} of 2)", grid.axes[2].values[k], k + 1)
        );
    }
    let refuse = |frame: &str, fixed: &[(String, f64)]| {
        decision_surface(&report, "auc", "dose", "interval", Some(frame), fixed).unwrap_err()
    };
    assert_eq!(
        refuse("dose", &[]),
        "`dose` is a plotted axis; the frames step another"
    );
    assert_eq!(
        refuse("heavy", &[("heavy".into(), 50.0)]),
        "`heavy` is the frame axis; it is not held"
    );
}

#[test]
fn an_exploration_s_frame_coordinate_is_the_figure_s_frame_axis() {
    let (mut report, base) = exploration();
    report.design = "tensor_grid:3_per_axis_by_2_frames".into();
    report.frame_axis = Some(
        serde_json::from_value(json!({
            "coordinate": "log_KA", "coordinate_index": 2, "chart": "log_positive",
            "anchor_value": 0.0, "min": -0.5, "max": 0.5, "values": [0.5, -0.5]
        }))
        .unwrap(),
    );
    let mut points = Vec::new();
    for k in 0..2 {
        for p in &base {
            let mut p = p.clone();
            p.point_id += 9 * k;
            p.frame_index = Some(k);
            p.value = p.value.map(|v| v + k as f64);
            points.push(p);
        }
    }
    let source = exploration_surface(&report, &points).unwrap();
    let axis = source.frame.as_ref().unwrap();
    assert_eq!(axis.label, "log_KA (log_positive)");
    assert_eq!(axis.frames.len(), 2);
    let figure = surface(&source.title, &source, &SurfaceRequest::default()).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    // The second frame is its own nine points, the failed centre a hole there too, on the
    // domain of both.
    let second = figure.select_frame("frame 1").unwrap();
    let table = second.table("samples").unwrap();
    assert_eq!(table.rows(), 9);
    assert_eq!(table.column("id").unwrap().values.text_at(4), Some("13"));
    assert_eq!(table.column("z").unwrap().values.number_at(4), None);
    assert_eq!(second.notes[0], "log_KA (log_positive) = -0.5 (2 of 2)");
    assert!(matches!(
        second.z,
        Some(mantra_plot::Scale::Continuous {
            limits: Some([0.25, 3.0]),
            ..
        })
    ));
    // A point that names no frame of a framed exploration is refused.
    points[3].frame_index = None;
    assert_eq!(
        exploration_surface(&report, &points).unwrap_err(),
        "point 3 names no frame of the exploration's frame axis"
    );
}

/// A source that declares only its axes and samples: no notes, no reference, no frame axis.
struct Bare(Vec<SurfaceSample>);

impl SurfaceGridSource for Bare {
    fn axes(&self) -> SurfaceAxes {
        Samples(Vec::new()).axes()
    }
    fn samples(&self) -> Vec<SurfaceSample> {
        self.0.clone()
    }
}

/// [`Bare`] repeated over the frames `a` and `b`.
struct Framed(Vec<SurfaceSample>);

impl SurfaceGridSource for Framed {
    fn axes(&self) -> SurfaceAxes {
        Samples(Vec::new()).axes()
    }
    fn samples(&self) -> Vec<SurfaceSample> {
        self.0.clone()
    }
    fn frame(&self) -> Option<FrameAxis> {
        Some(FrameAxis {
            label: "arm".into(),
            unit: None,
            frames: ["a", "b"]
                .iter()
                .enumerate()
                .map(|(k, id)| Frame {
                    id: (*id).into(),
                    value: FrameValue::Number { value: k as f64 },
                    label: None,
                })
                .collect(),
            poster: None,
            domains: FrameDomains::default(),
            playback: Playback::default(),
        })
    }
}

#[test]
fn a_source_s_defaults_add_nothing_and_a_frame_is_named_only_where_declared() {
    let figure = surface("s", &Bare(grid()), &SurfaceRequest::default()).unwrap();
    assert!(figure.provenance.sources.is_empty());
    assert!(figure.frame.is_none());
    assert!(!figure
        .notes
        .iter()
        .any(|n| n.contains("the source's own note")));
    // A sample naming a frame where the source declares none.
    let mut named = grid();
    named[4].frame = Some("a".into());
    assert_eq!(
        surface("s", &Bare(named), &SurfaceRequest::default()).unwrap_err(),
        "the sample `s4` names a frame; the source declares no frame axis"
    );
    // Over frames: each sample names a declared one, and every frame is the same grid.
    let framed = |b: &dyn Fn(&mut SurfaceSample)| {
        let mut out = Vec::new();
        for frame in ["a", "b"] {
            for mut s in grid() {
                s.id = format!("{frame}-{}", s.id);
                s.frame = Some(frame.into());
                if frame == "b" {
                    b(&mut s);
                }
                out.push(s);
            }
        }
        out
    };
    let figure = surface("s", &Framed(framed(&|_| {})), &SurfaceRequest::default()).unwrap();
    assert_eq!(figure.frame_ids(), ["a", "b"]);
    assert_eq!(
        surface(
            "s",
            &Framed(framed(&|s| s.frame = Some("c".into()))),
            &SurfaceRequest::default()
        )
        .unwrap_err(),
        "the sample `b-s0` names the frame `c`, not a declared frame"
    );
    assert_eq!(
        surface(
            "s",
            &Framed(framed(&|s| s.frame = None)),
            &SurfaceRequest::default()
        )
        .unwrap_err(),
        "the sample `b-s0` names no frame, not a declared frame"
    );
    let moved = surface(
        "s",
        &Framed(framed(&|s| s.x *= 2.0)),
        &SurfaceRequest::default(),
    )
    .unwrap_err();
    assert!(moved.contains("frame"), "{moved}");
}

/// The oral design fixture's three sampling times, searched with the grid comparator's candidates
/// kept (issue #372).
fn sampling_design(retain: bool) -> mantra_design::sampling::ExperimentalDesignReport {
    sampling_design_at(retain, None)
}

/// As [`sampling_design`], with the grid kept at each dose of `dose_axis` too (issue #429).
fn sampling_design_at(
    retain: bool,
    dose_axis: Option<Value>,
) -> mantra_design::sampling::ExperimentalDesignReport {
    let root = format!(
        "{}/../../validation/design_sampling/fixtures",
        env!("CARGO_MANIFEST_DIR")
    );
    let package: mantra_model::ModelPackage =
        serde_json::from_slice(&std::fs::read(format!("{root}/oral.model.json")).unwrap()).unwrap();
    let template: mantra_data::CanonicalEventDocument =
        serde_json::from_slice(&std::fs::read(format!("{root}/oral.events.json")).unwrap())
            .unwrap();
    let subjects: Vec<String> = (1..=24).map(|i| format!("subject-{i}")).collect();
    let request: mantra_design::sampling::ExperimentalDesignRequest =
        serde_json::from_value(json!({
            "schema_version": mantra_design::sampling::EXPERIMENTAL_DESIGN_REQUEST_SCHEMA,
            "information": {"operator": {"kind": "individual_expected_fim_at_eta_zero", "step": 1e-6},
                            "local_point": {"coordinates": [
                                {"target": {"kind": "parameter", "id": "CL"}, "natural_value": 4.0},
                                {"target": {"kind": "parameter", "id": "V"}, "natural_value": 20.0},
                                {"target": {"kind": "parameter", "id": "Ka"}, "natural_value": 1.2}]}},
            "design": {"horizon": {"start": 0.0, "end": 24.0},
                       "groups": [{"id": "all", "subjects": subjects, "samples": [
                           {"id": "early", "time": 2.0}, {"id": "mid", "time": 6.0},
                           {"id": "late", "time": 12.0}]}]},
            "search": {"starts": 1, "seed": 7, "max_iterations": 40, "gradient_tolerance": 1e-6,
                       "start_spread": 1.0,
                       "comparators": {"grid_points": 7, "grid_limit": 20000, "euclidean": false,
                                       "retain_grid": retain,
                                       "dose_axis": dose_axis}}
        }))
        .unwrap();
    mantra_design::sampling::run_experimental_design(
        &package,
        &template,
        &request,
        &mantra_model::RuntimePolicy::default(),
    )
    .unwrap()
}

/// Issue #372: a design's criterion over two searched times, the third held, each sample its
/// kept candidate's value at that candidate's times, and a selection out of order a hole that
/// says it is not a design. Fails under: an index read with the axes' digits reversed (a value
/// at another candidate's times), an out-of-order cell drawn or filled, or a missing hold accepted.
#[test]
fn a_design_grid_s_criterion_over_two_searched_times_is_a_surface() {
    let report = sampling_design(true);
    let comparison = report
        .search
        .as_ref()
        .unwrap()
        .grid_comparator
        .as_ref()
        .unwrap();
    let grid = comparison.grid.as_ref().unwrap();
    let mid = grid.axes[1].values[3];
    let source = sampling_surface(&report, "early", "all:late", &[("mid".into(), mid)]).unwrap();
    assert_eq!(source.samples.len(), 49);
    assert_eq!(source.axes.x.label(), "early");
    assert_eq!(source.axes.y.label(), "late");
    let mut finite = 0;
    for s in &source.samples {
        let index: usize = s.id.trim_start_matches("candidate ").parse().unwrap();
        let at = grid.coordinates(index);
        assert_eq!(grid.axes[0].values[at[0]], s.x);
        assert_eq!(grid.axes[1].values[at[1]], mid);
        assert_eq!(grid.axes[2].values[at[2]], s.y);
        let kept = grid.candidates.iter().find(|c| c.index == index);
        match (&s.state, kept.map(|c| &c.state)) {
            (
                SampleState::Finite(v),
                Some(mantra_design::sampling::SamplingGridState::Evaluated { value }),
            ) => {
                assert_eq!(v.to_bits(), value.to_bits());
                finite += 1;
            }
            (SampleState::Excluded(reason), None) => {
                assert!(!(s.x < mid && mid < s.y), "{index} is ordered");
                assert!(reason.starts_with("not a design"), "{reason}");
            }
            (state, kept) => panic!("candidate {index}: {state:?} for {kept:?}"),
        }
    }
    // Three interior times below the held one and three above: nine designs.
    assert_eq!(finite, 9);
    let figure = surface(&source.title, &source, &SurfaceRequest::default()).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    assert!(figure
        .notes
        .iter()
        .any(|n| n == "40 grid points are selections out of order, not designs"));
    assert_eq!(
        sampling_surface(&report, "early", "late", &[]).unwrap_err(),
        format!(
            "the grid's searched time `all:mid` is neither plotted nor held: hold it at one of {:?}",
            grid.axes[1].values
        )
    );
    assert_eq!(
        sampling_surface(&sampling_design(false), "early", "late", &[]).unwrap_err(),
        "the grid comparator kept no grid: run the search with `comparators.retain_grid`"
    );
}

/// Issue #429: a design's criterion over dose and one searched time, the others held. Each row is
/// the grid kept at that dose, each cell that dose's kept candidate at the searched time, to the
/// bit; a selection out of order is a hole that says so. Fails under: a row from another dose, a
/// cell at the wrong candidate, the dose axis read as a searched time, or a report with no dose
/// grid drawn rather than refused.
#[test]
fn a_design_grid_kept_by_dose_is_a_surface_over_dose_and_a_searched_time() {
    let report = sampling_design_at(
        true,
        Some(json!({"amounts": [50.0, 100.0, 200.0], "unit": "mg"})),
    );
    let comparison = report
        .search
        .as_ref()
        .unwrap()
        .grid_comparator
        .as_ref()
        .unwrap();
    let grid = comparison.grid.as_ref().unwrap();
    let doses = comparison.dose_grid.as_ref().unwrap();
    let (early, mid) = (grid.axes[0].values[1], grid.axes[1].values[3]);
    let held = [("early".to_string(), early), ("mid".to_string(), mid)];
    let source = dose_time_surface(&report, "late", &held).unwrap();
    assert_eq!(source.samples.len(), 3 * 7);
    assert_eq!(source.axes.x.label(), "dose");
    assert_eq!(source.axes.x.unit(), Some("mg"));
    assert_eq!(source.axes.y.label(), "late");
    let mut finite = 0;
    for s in &source.samples {
        let (dose, index) =
            s.id.trim_start_matches("dose ")
                .split_once(" candidate ")
                .unwrap();
        let (dose, index): (f64, usize) = (dose.parse().unwrap(), index.parse().unwrap());
        assert_eq!(dose, s.x);
        let at = grid.coordinates(index);
        assert_eq!(
            (grid.axes[0].values[at[0]], grid.axes[1].values[at[1]]),
            (early, mid)
        );
        assert_eq!(grid.axes[2].values[at[2]], s.y);
        let slice = doses.slices.iter().find(|d| d.amount == dose).unwrap();
        let mantra_design::sampling::DoseSliceState::Kept { grid: at_dose } = &slice.state else {
            panic!("dose {dose} kept no grid");
        };
        match (
            &s.state,
            at_dose
                .candidates
                .iter()
                .find(|c| c.index == index)
                .map(|c| &c.state),
        ) {
            (
                SampleState::Finite(v),
                Some(mantra_design::sampling::SamplingGridState::Evaluated { value }),
            ) => {
                assert_eq!(v.to_bits(), value.to_bits());
                finite += 1;
            }
            (SampleState::Excluded(reason), None) => {
                assert!(s.y <= mid, "{index} is ordered");
                assert!(reason.starts_with("not a design"), "{reason}");
            }
            (state, kept) => panic!("dose {dose} candidate {index}: {state:?} for {kept:?}"),
        }
    }
    // Three interior times above the held middle one, at each of three doses.
    assert_eq!(finite, 9);
    // The criterion moves with dose along a row.
    let at = |dose: f64| {
        source
            .samples
            .iter()
            .find(|s| s.x == dose && s.y == grid.axes[2].values[6])
            .map(|s| match s.state {
                SampleState::Finite(v) => v,
                ref other => panic!("{other:?}"),
            })
            .unwrap()
    };
    assert_ne!(at(50.0).to_bits(), at(200.0).to_bits());
    let figure = surface(&source.title, &source, &SurfaceRequest::default()).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    assert_eq!(
        dose_time_surface(&report, "late", &held[..1]).unwrap_err(),
        format!(
            "the grid's searched time `all:mid` is neither plotted nor held: hold it at one of {:?}",
            grid.axes[1].values
        )
    );
    assert_eq!(
        dose_time_surface(&sampling_design(true), "late", &held).unwrap_err(),
        "the grid comparator kept no grid by dose: run the search with `comparators.dose_axis`"
    );
}

/// Every state a point or a candidate can be in is a sample of its own kind, named (issue #432):
/// a profile that did not converge and a point read where a mode search stopped short are drawn
/// at their value and counted in a note; a point with no value is a hole; a point short of an
/// axis is refused. A failed candidate is a hole with its reason (or the words for none), an
/// unevaluable criterion a hole with its own, an infeasible candidate is drawn and counted.
#[test]
fn every_point_and_candidate_state_is_drawn_and_named() {
    let (report, mut points) = exploration();
    points[0].status = mantra_explore::PointStatus::ProfileNotConverged;
    points[1].unconverged_blocks = vec!["s01".into()];
    points[2].value = None;
    let source = exploration_surface(&report, &points).unwrap();
    assert_eq!(
        source.samples[0].producer_state.as_deref(),
        Some("profile_not_converged")
    );
    assert!(matches!(source.samples[0].state, SampleState::Finite(_)));
    assert_eq!(
        source.samples[1].producer_state.as_deref(),
        Some("unconverged_blocks")
    );
    assert_eq!(source.samples[2].state, SampleState::Missing);
    for note in [
        "1 profiles that did not converge, drawn at the value they reached",
        "1 points read where a conditional-mode search stopped short",
    ] {
        assert!(source.notes.iter().any(|n| n == note), "{:?}", source.notes);
    }
    points[3].axis_values.truncate(1);
    assert_eq!(
        exploration_surface(&report, &points).unwrap_err(),
        "point 3 has 1 axis values for 2 axes"
    );

    let mut report = decision();
    let grid = report.grid.clone().unwrap();
    let at = |index: usize| grid.coordinates(index);
    // The candidates drawn with heavy held at 200 (its axis value 1).
    let drawn: Vec<usize> = (0..report.candidates.len())
        .filter(|&i| at(i)[2] == 1)
        .collect();
    let (failed, silent, unevaluable, infeasible) = (drawn[0], drawn[1], drawn[2], drawn[3]);
    report.candidates[failed].status = mantra_design::CandidateStatus::Failed;
    report.candidates[failed].failure = Some("the scenario did not materialize".into());
    report.candidates[silent].status = mantra_design::CandidateStatus::Failed;
    report.candidates[silent].failure = None;
    let criterion = &mut report.candidates[unevaluable].criteria[0];
    criterion.value = None;
    criterion.not_evaluable = Some("every realisation failed".into());
    report.candidates[infeasible].feasible = false;
    let source = decision_surface(
        &report,
        "auc",
        "dose",
        "interval",
        None,
        &[("heavy".into(), 200.0)],
    )
    .unwrap();
    let state = |index: usize| {
        source
            .samples
            .iter()
            .find(|s| s.id == format!("candidate {index}"))
            .unwrap()
    };
    assert_eq!(
        state(failed).state,
        SampleState::Failed("the scenario did not materialize".into())
    );
    assert_eq!(
        state(silent).state,
        SampleState::Failed("the candidate failed".into())
    );
    assert_eq!(
        state(unevaluable).state,
        SampleState::Failed("every realisation failed".into())
    );
    assert_eq!(
        state(infeasible).producer_state.as_deref(),
        Some("infeasible")
    );
    assert!(source
        .notes
        .iter()
        .any(|n| n == "1 candidates break a hard constraint, drawn at their value"));
    // A missing value with no reason is a hole, never a zero.
    report.candidates[unevaluable].criteria[0].not_evaluable = None;
    let source = decision_surface(
        &report,
        "auc",
        "dose",
        "interval",
        None,
        &[("heavy".into(), 200.0)],
    )
    .unwrap();
    assert_eq!(
        source
            .samples
            .iter()
            .find(|s| s.id == format!("candidate {unevaluable}"))
            .unwrap()
            .state,
        SampleState::Missing
    );
    assert_eq!(
        decision_surface(&report, "auc", "dose[x]", "interval", None, &[]).unwrap_err(),
        "`dose[x]` is not `decision` or `decision[slot]`"
    );
}

/// A kept grid's every cell state is its own kind of hole, and every name a caller can get wrong
/// is refused in words that say what to write instead (issue #432). Fails under: a non-finite
/// value drawn as a height, an infeasible or unevaluable design drawn or merged with an
/// out-of-order selection, an ambiguous sample name resolved to either group.
#[test]
fn a_design_grid_s_cell_states_and_name_refusals_are_each_named() {
    use mantra_design::sampling::SamplingGridState;
    let mut report = sampling_design(true);
    let comparison = report
        .search
        .as_mut()
        .unwrap()
        .grid_comparator
        .as_mut()
        .unwrap();
    let grid = comparison.grid.as_mut().unwrap();
    let mid = grid.axes[1].values[3];
    let kept: Vec<usize> = grid.candidates.iter().map(|c| c.index).collect();
    // Three kept designs at the held mid time, each given another state.
    let at_mid: Vec<usize> = kept
        .iter()
        .copied()
        .filter(|&i| grid.axes[1].values[grid.coordinates(i)[1]] == mid)
        .collect();
    let states = [
        SamplingGridState::Evaluated { value: f64::NAN },
        SamplingGridState::Infeasible {
            reason: "two samples closer than the spacing".into(),
        },
        SamplingGridState::NotEvaluable {
            reason: "the information is singular".into(),
        },
    ];
    for (index, state) in at_mid.iter().zip(states) {
        grid.candidates
            .iter_mut()
            .find(|c| c.index == *index)
            .unwrap()
            .state = state;
    }
    let source = sampling_surface(&report, "early", "late", &[("mid".into(), mid)]).unwrap();
    let cell = |index: usize| {
        &source
            .samples
            .iter()
            .find(|s| s.id == format!("candidate {index}"))
            .unwrap()
            .state
    };
    assert_eq!(
        cell(at_mid[0]),
        &SampleState::Failed("the criterion is NaN".into())
    );
    assert_eq!(
        cell(at_mid[1]),
        &SampleState::Excluded("infeasible: two samples closer than the spacing".into())
    );
    assert_eq!(
        cell(at_mid[2]),
        &SampleState::Failed("the information is singular".into())
    );

    let refuse =
        |report: &mantra_design::sampling::ExperimentalDesignReport,
         x: &str,
         y: &str,
         fixed: &[(String, f64)]| { sampling_surface(report, x, y, fixed).unwrap_err() };
    assert_eq!(
        refuse(&report, "early", "early", &[]),
        "`early` is named for both axes"
    );
    assert_eq!(
        refuse(&report, "early", "late", &[("late".into(), mid)]),
        "`late` is a plotted axis; it is not held"
    );
    assert!(refuse(&report, "early", "late", &[("mid".into(), -1.0)])
        .starts_with("-1 is not a time of `mid`"));
    assert_eq!(
        refuse(&report, "early", "trough", &[]),
        "the grid has no searched time `trough` (it has all:early, all:mid, all:late)"
    );
    // A sample id two groups share must be named with its group.
    let mut shared = report.clone();
    let grid = shared
        .search
        .as_mut()
        .unwrap()
        .grid_comparator
        .as_mut()
        .unwrap()
        .grid
        .as_mut()
        .unwrap();
    grid.axes[2].group = "other".into();
    grid.axes[2].sample = "early".into();
    assert_eq!(
        refuse(&shared, "early", "mid", &[]),
        "`early` is a sample of more than one group: name it `group:sample` (all:early, all:mid, other:early)"
    );
    // A skipped comparator says why it kept no grid.
    let comparison = report
        .search
        .as_mut()
        .unwrap()
        .grid_comparator
        .as_mut()
        .unwrap();
    comparison.grid = None;
    comparison.skipped = Some("the grid exceeds grid_limit".into());
    assert_eq!(
        refuse(&report, "early", "late", &[]),
        "the grid comparator was skipped (the grid exceeds grid_limit), so it kept no grid"
    );
}
