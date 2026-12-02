//! Layers lifted onto a surface's graph (issue #361): a vector or point layer of a scene names
//! its surface, maps what the lift reads, and every row sits on a vertex of that surface by id,
//! at its x, y, height and frame; anything else is refused by name. Seen from above, a lifted
//! layer is the 2-D layer it was; a frame drawn alone keeps only that frame's rows.

use mantra_plot_spec::*;

/// A 3 x 2 grid of heights `2 x + 3 y`, its vertices named `v0`..`v5`.
fn surface() -> Figure {
    let mut figure = Figure::new("s", Scale::continuous("CL"), Scale::continuous("V"));
    let xs = [1.0, 2.0, 3.0, 1.0, 2.0, 3.0];
    let ys = [5.0, 5.0, 5.0, 7.0, 7.0, 7.0];
    figure.tables.push(
        DataTable::new("grid")
            .with(Column::text(
                "id",
                ColumnRole::SourceRow,
                (0..6).map(|k| Some(format!("v{k}"))).collect(),
            ))
            .with(Column::finite("x", xs))
            .with(Column::finite("y", ys))
            .with(Column::finite(
                "z",
                xs.iter().zip(ys).map(|(x, y)| 2.0 * x + 3.0 * y),
            )),
    );
    let mut layer = Layer::new("s", "objective", SeriesRole::Distribution, Geom::Surface);
    layer.table = Some("grid".into());
    layer.mapping = Mapping {
        z: Some("z".into()),
        fill: Some("z".into()),
        id: Some("id".into()),
        ..Mapping::xy("x", "y")
    };
    figure.layers.push(layer);
    figure.fill = Some(ColorScale::continuous("objective", PaletteKind::Sequential));
    figure.z = Some(Scale::continuous("objective"));
    figure.scene = Some(Scene3d::default());
    figure
}

fn semantics() -> VectorSemantics {
    VectorSemantics {
        kind: VectorKind::Covector,
        sense: Sense::Ascent,
        quantity: "d(objective)".into(),
        objective: Some("objective".into()),
        chart: "identity".into(),
        axes: vec!["CL".into(), "V".into()],
        omitted_axes: Vec::new(),
        reference_scales: None,
        metric: None,
        restriction: Restriction::FullChart,
        representation: Representation::IdentityChartEuclidean,
        sampled_field: true,
        approximate: None,
        magnitude: None,
        qualification: Qualification::Qualified,
        display: VectorDisplay {
            length: VectorLength::DirectionOnly { length_px: 28.0 },
            anchor: VectorAnchor::Tail,
            head: VectorHead::Arrow,
            head_px: 7.0,
            geometry: ArrowGeometry::ArrowV1,
        },
    }
}

/// The surface with its gradient `(2, 3)` at `v1` and `v4`, lifted (`w = 2 u + 3 v = 13`), and a
/// failed derivative marked at `v2`.
fn lifted() -> Figure {
    let mut figure = surface();
    figure.tables.push(
        DataTable::new("arrows")
            .with(Column::text(
                "id",
                ColumnRole::SourceRow,
                vec![Some("v1".into()), Some("v4".into())],
            ))
            .with(Column::finite("x", [2.0, 2.0]))
            .with(Column::finite("y", [5.0, 7.0]))
            .with(Column::finite("z", [19.0, 25.0]))
            .with(Column::finite("u", [2.0, 2.0]))
            .with(Column::finite("v", [3.0, 3.0]))
            .with(Column::finite("w", [13.0, 13.0])),
    );
    let mut layer = Layer::new("vector", "gradient", SeriesRole::Estimate, Geom::Vector);
    layer.table = Some("arrows".into());
    layer.mapping = Mapping {
        z: Some("z".into()),
        u: Some("u".into()),
        v: Some("v".into()),
        w: Some("w".into()),
        id: Some("id".into()),
        ..Mapping::xy("x", "y")
    };
    layer.vector = Some(semantics());
    layer.graph_lift = Some(GraphLift {
        surface: "s".into(),
        height_derivative: Some(
            "the objective's change along each arrow, from its gradient".into(),
        ),
        bias_px: None,
    });
    figure.layers.push(layer);
    figure.tables.push(
        DataTable::new("failed")
            .with(Column::text(
                "id",
                ColumnRole::SourceRow,
                vec![Some("v2".into())],
            ))
            .with(Column::finite("x", [3.0]))
            .with(Column::finite("y", [5.0]))
            .with(Column::finite("z", [21.0])),
    );
    let mut marks = Layer::new(
        "failed",
        "derivative failed",
        SeriesRole::Failed,
        Geom::Point,
    );
    marks.table = Some("failed".into());
    marks.mapping = Mapping {
        z: Some("z".into()),
        id: Some("id".into()),
        ..Mapping::xy("x", "y")
    };
    marks.graph_lift = Some(GraphLift {
        surface: "s".into(),
        height_derivative: None,
        bias_px: None,
    });
    figure.layers.push(marks);
    figure
}

fn messages(figure: &Figure) -> Vec<String> {
    figure
        .problems(&[])
        .iter()
        .map(ToString::to_string)
        .collect()
}

fn only(figure: &Figure, expected: &str) {
    assert_eq!(messages(figure), [expected]);
}

fn set(figure: &mut Figure, table: &str, column: &str, row: usize, value: f64) {
    let c = figure
        .tables
        .iter_mut()
        .find(|t| t.id == table)
        .unwrap()
        .columns
        .iter_mut()
        .find(|c| c.name == column)
        .unwrap();
    if let ColumnValues::Number { data } = &mut c.values {
        data[row] = Some(value);
    }
}

#[test]
fn a_lifted_layer_round_trips_and_a_figure_without_one_writes_none() {
    let f = lifted();
    assert_eq!(messages(&f), Vec::<String>::new());
    let bytes = to_json(&f);
    let read = read_figure(&bytes, &[]).unwrap();
    assert_eq!(read, f);
    assert_eq!(to_json(&read), bytes);
    let text = String::from_utf8(bytes).unwrap();
    for word in ["\"graph_lift\"", "\"w\": \"w\"", "\"height_derivative\""] {
        assert!(text.contains(word), "{word} in {text}");
    }
    let text = String::from_utf8(to_json(&surface())).unwrap();
    assert!(!text.contains("graph_lift") && !text.contains("\"w\""));
    assert_eq!(GlyphDisplay::Hidden.name(), "hidden");
    assert_eq!(GlyphDisplay::PartlyHidden.name(), "partly_hidden");
}

#[test]
fn a_scene_draws_a_vector_or_point_layer_only_lifted_onto_its_surface() {
    let mut f = lifted();
    f.layers[1].graph_lift = None;
    let m = messages(&f);
    assert!(
        m.contains(&"layers[1].geom: a vector layer is not drawn in a 3-D scene unless it declares the surface it is lifted onto (`graph_lift`)".to_string()),
        "{m:?}"
    );
    assert!(
        m.contains(&"layers[1].mapping.w: `w` is a lifted vector's change in height: the layer declares no `graph_lift`".to_string()),
        "{m:?}"
    );
    // Without the scene, the lift has nowhere to draw.
    let mut f = lifted();
    f.scene = None;
    f.z = None;
    f.layers.remove(0);
    let m = messages(&f);
    assert!(
        m.contains(
            &"layers[0].graph_lift: a graph lift draws on a scene's surface; the figure has no scene"
                .to_string()
        ),
        "{m:?}"
    );
    // A line is not lifted.
    let mut f = lifted();
    f.layers[2].geom = Geom::Line;
    let m = messages(&f);
    assert!(
        m.contains(&"layers[2].graph_lift: a line layer is not lifted onto a surface: vectors and points are".to_string()),
        "{m:?}"
    );
}

#[test]
fn a_lift_names_a_surface_and_maps_what_it_reads() {
    let mut f = lifted();
    f.layers[1].graph_lift.as_mut().unwrap().surface = "vector".into();
    only(
        &f,
        "layers[1].graph_lift.surface: `vector` is not a surface layer of the figure",
    );
    let mut f = lifted();
    f.layers[1].mapping.w = None;
    only(
        &f,
        "layers[1].mapping.w: a layer lifted onto a surface maps `w`",
    );
    let mut f = lifted();
    f.layers[2].mapping.z = None;
    only(
        &f,
        "layers[2].mapping.z: a layer lifted onto a surface maps `z`",
    );
    let mut f = lifted();
    f.layers[1].graph_lift.as_mut().unwrap().height_derivative = None;
    only(
        &f,
        "layers[1].graph_lift.height_derivative: a lifted vector says what its height change `w` is",
    );
    for bad in [0.0, -2.0, f64::INFINITY] {
        let mut f = lifted();
        f.layers[1].graph_lift.as_mut().unwrap().bias_px = Some(bad);
        only(
            &f,
            &format!("layers[1].graph_lift.bias_px: {bad} is not a lift above the surface: a bias is a positive number of pixels"),
        );
    }
    let mut f = lifted();
    f.layers[1].graph_lift.as_mut().unwrap().bias_px = Some(6.0);
    assert_eq!(messages(&f), Vec::<String>::new());
    let mut f = lifted();
    f.layers[2].mapping.w = Some("z".into());
    only(
        &f,
        "layers[2].mapping.w: a lifted point has no change in height to read",
    );
    let mut f = lifted();
    f.layers[0].mapping.id = None;
    let m = messages(&f);
    assert!(
        m.contains(&"layers[1].graph_lift.surface: the surface `s` maps no id: a lifted row is joined to its vertex by id".to_string()),
        "{m:?}"
    );
    // A displacement would need the surface's height at its end.
    let mut f = lifted();
    {
        let v = f.layers[1].vector.as_mut().unwrap();
        v.kind = VectorKind::Displacement;
        v.sense = Sense::Signed;
        v.representation = Representation::Tangent;
    }
    let m = messages(&f);
    assert!(
        m.iter()
            .any(|p| p.starts_with("layers[1].graph_lift: a displacement ends at another point")),
        "{m:?}"
    );
}

#[test]
fn every_lifted_row_sits_on_its_vertex_by_id_position_and_height() {
    let mut f = lifted();
    if let ColumnValues::Text { data } = &mut f.tables[1].columns[0].values {
        data[0] = Some("v9".into());
    }
    only(
        &f,
        "layers[1].table: row `v9` names no vertex of the surface `s`",
    );
    let mut f = lifted();
    set(&mut f, "arrows", "x", 1, 2.0 + 1e-12);
    only(
        &f,
        "layers[1].table: row `v4` is not at its vertex of the surface `s`: it differs in x, y",
    );
    // The height is the surface's own, to the bit: never a height of the glyph's.
    let mut f = lifted();
    set(&mut f, "failed", "z", 0, 21.000_000_000_001);
    only(
        &f,
        "layers[2].table: row `v2` is not at its vertex of the surface `s`: it differs in height",
    );
}

#[test]
fn seen_from_above_a_lifted_layer_is_the_layer_it_was() {
    let f = lifted();
    let flat = f.top_down().unwrap();
    assert_eq!(flat.problems(&[]), Vec::new());
    for layer in &flat.layers[1..] {
        assert!(layer.graph_lift.is_none());
        assert!(layer.mapping.z.is_none() && layer.mapping.w.is_none());
    }
    assert_eq!(flat.layers[1].mapping.u.as_deref(), Some("u"));
    assert!(flat.notes[1]
        .starts_with("seen from above, each arrow lifted onto the surface is its (u, v)"));
    // Without a lifted vector, no such note.
    let mut points = lifted();
    points.layers.remove(1);
    let flat = points.top_down().unwrap();
    assert!(!flat.notes.iter().any(|n| n.starts_with("seen from above")));
}

#[test]
fn a_frame_drawn_alone_keeps_its_own_rows_of_every_framed_layer() {
    let mut f = lifted();
    // Two frames of the same grid; the arrows and marks name theirs.
    let grid = f.tables[0].clone();
    let mut both = DataTable::new("grid");
    for c in &grid.columns {
        let values = match &c.values {
            ColumnValues::Number { data } => ColumnValues::Number {
                data: data.iter().chain(data).copied().collect(),
            },
            ColumnValues::Text { data } => ColumnValues::Text {
                data: data
                    .iter()
                    .cloned()
                    .chain(data.iter().map(|v| v.as_ref().map(|s| format!("{s}b"))))
                    .collect(),
            },
            ColumnValues::Category { .. } => unreachable!(),
        };
        both.columns.push(Column {
            values,
            ..c.clone()
        });
    }
    both = both.with(Column::text(
        "frame",
        ColumnRole::Value,
        (0..12)
            .map(|k| Some(if k < 6 { "a" } else { "b" }.to_string()))
            .collect(),
    ));
    f.tables[0] = both;
    f.tables[1] = f.tables[1].clone().with(Column::text(
        "frame",
        ColumnRole::Value,
        vec![Some("a".into()), Some("a".into())],
    ));
    f.tables[2] = DataTable::new("failed")
        .with(Column::text(
            "id",
            ColumnRole::SourceRow,
            vec![Some("v2b".into())],
        ))
        .with(Column::finite("x", [3.0]))
        .with(Column::finite("y", [5.0]))
        .with(Column::finite("z", [21.0]))
        .with(Column::text(
            "frame",
            ColumnRole::Value,
            vec![Some("b".into())],
        ));
    for layer in &mut f.layers {
        layer.mapping.frame = Some("frame".into());
    }
    f.frame = Some(FrameAxis {
        label: "KA".into(),
        unit: None,
        frames: ["a", "b"]
            .iter()
            .enumerate()
            .map(|(k, id)| Frame {
                id: id.to_string(),
                value: FrameValue::Number { value: k as f64 },
                label: None,
            })
            .collect(),
        poster: None,
        domains: Default::default(),
        playback: Default::default(),
    });
    assert_eq!(messages(&f), Vec::<String>::new());
    let a = f.select_frame("a").unwrap();
    assert_eq!(a.tables[0].rows(), 6);
    assert_eq!(a.tables[1].rows(), 2);
    assert_eq!(a.tables[2].rows(), 0);
    let b = f.select_frame("b").unwrap();
    assert_eq!((b.tables[1].rows(), b.tables[2].rows()), (0, 1));
    // A row in another frame than its vertex's is refused.
    if let ColumnValues::Text { data } = &mut f.tables[2].columns[4].values {
        data[0] = Some("a".into());
    }
    only(
        &f,
        "layers[2].table: row `v2b` is not at its vertex of the surface `s`: it differs in frame",
    );
    // A lifted layer of a framed figure maps its frame.
    f.layers[2].mapping.frame = None;
    let m = messages(&f);
    assert!(
        m.contains(
            &"layers[2].mapping.frame: a layer lifted onto a surface maps `frame`".to_string()
        ),
        "{m:?}"
    );
}
