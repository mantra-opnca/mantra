//! 3-D scenes (issue #361): a surface figure round-trips with its camera, box and rules, a figure
//! without one serializes as before, every request a scene cannot draw is refused by the field it
//! is in, the terminal refuses a scene by name, and the top-down view is the same surface as a
//! bilinear field with its holes left as holes.

use mantra_plot_spec::*;

/// A 3 x 2 grid of heights `x + 10 y`, one vertex without a height.
fn surface() -> Figure {
    let mut figure = Figure::new("s", Scale::continuous("CL"), Scale::continuous("V"));
    let xs = [1.0, 2.0, 3.0, 1.0, 2.0, 3.0];
    let ys = [5.0, 5.0, 5.0, 7.0, 7.0, 7.0];
    let z: Vec<Option<f64>> = xs
        .iter()
        .zip(ys)
        .enumerate()
        .map(|(k, (x, y))| (k != 4).then_some(x + 10.0 * y))
        .collect();
    figure.tables.push(
        DataTable::new("grid")
            .with(Column::finite("x", xs))
            .with(Column::finite("y", ys))
            .with(Column::number("z", z)),
    );
    let mut layer = Layer::new("s", "objective", SeriesRole::Distribution, Geom::Surface);
    layer.table = Some("grid".into());
    layer.mapping = Mapping {
        z: Some("z".into()),
        fill: Some("z".into()),
        ..Mapping::xy("x", "y")
    };
    figure.layers.push(layer);
    figure.fill = Some(ColorScale::continuous("objective", PaletteKind::Sequential));
    figure.z = Some(Scale::continuous("objective"));
    figure.scene = Some(Scene3d::default());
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

fn scene(figure: &mut Figure) -> &mut Scene3d {
    figure.scene.as_mut().unwrap()
}

#[test]
fn a_scene_round_trips_with_its_camera_box_and_rules() {
    let mut f = surface();
    *scene(&mut f) = Scene3d {
        camera: Camera {
            azimuth_deg: 35.0,
            elevation_deg: -20.0,
            roll_deg: 5.0,
            projection: Projection::Perspective { distance: 4.0 },
        },
        box_aspect: [2.0, 1.0, 0.5],
        tessellation: Tessellation::QuadSplitV1,
        depth: DepthRule::HeightFieldPainterV1,
        shading: Shading::FlatV1,
        mesh_lines: true,
        max_cells: 9,
    };
    assert_eq!(messages(&f), Vec::<String>::new());
    let bytes = to_json(&f);
    let read = read_figure(&bytes, &[]).unwrap();
    assert_eq!(read, f);
    assert_eq!(to_json(&read), bytes);
    let text = String::from_utf8(bytes).unwrap();
    for word in [
        "\"kind\": \"surface\"",
        "\"kind\": \"perspective\"",
        "\"distance\": 4.0",
        "\"roll_deg\": 5.0",
        "\"mesh_lines\": true",
        "\"z\": \"z\"",
    ] {
        assert!(text.contains(word), "{word} in {text}");
    }
    // The default rules are not written: they are the versioned defaults.
    let text = String::from_utf8(to_json(&surface())).unwrap();
    for absent in ["tessellation", "depth", "shading", "roll_deg", "mesh_lines"] {
        assert!(!text.contains(absent), "{absent} in {text}");
    }
    assert_eq!(Tessellation::QuadSplitV1.name(), "quad_split_v1");
    assert_eq!(
        DepthRule::HeightFieldPainterV1.name(),
        "height_field_painter_v1"
    );
    assert_eq!(Shading::FlatV1.name(), "flat_v1");
    assert_eq!(Projection::Orthographic.name(), "orthographic");
    assert!(Geom::Surface.is_region());
    assert_eq!(Geom::Surface.name(), "surface");
}

#[test]
fn a_figure_without_a_scene_writes_no_scene_or_height() {
    let mut f = Figure::new("f", Scale::continuous("x"), Scale::continuous("y"));
    f.push_series(SeriesData::new("obs", SeriesRole::Observed, Geom::Point).points(&[(1.0, 2.0)]));
    let text = String::from_utf8(to_json(&f)).unwrap();
    assert!(!text.contains("scene") && !text.contains("\"z\""), "{text}");
    assert!(f.top_down().is_none());
}

#[test]
fn a_surface_needs_its_scene_and_a_scene_its_surfaces_and_height_scale() {
    let mut f = surface();
    f.scene = None;
    f.z = None;
    only(
        &f,
        "scene: a surface is drawn in a declared scene: the figure's `scene` says how",
    );
    let mut f = surface();
    f.layers[0].geom = Geom::Point;
    f.layers[0].mapping.z = None;
    f.layers[0].mapping.fill = None;
    f.fill = None;
    assert_eq!(
        messages(&f),
        [
            "scene: a scene draws surface layers; the figure has none",
            "layers[0].geom: a point layer is not drawn in a 3-D scene unless it declares the surface it is lifted onto (`graph_lift`)",
        ]
    );
    let mut f = surface();
    f.z = None;
    only(&f, "z: a scene draws its heights on the figure's `z` scale");
    let mut f = surface();
    f.z = Some(Scale::Discrete {
        label: "z".into(),
        levels: vec!["a".into()],
    });
    only(&f, "z: a scene's height scale is continuous");
    let mut f = Figure::new("f", Scale::continuous("x"), Scale::continuous("y"));
    f.z = Some(Scale::continuous("z"));
    only(
        &f,
        "z: `z` is a scene's height scale; the figure has no scene",
    );
}

#[test]
fn a_scene_takes_one_continuous_panel() {
    let mut f = surface();
    f.x = Scale::Discrete {
        label: "CL".into(),
        levels: vec!["1".into()],
    };
    let found = messages(&f);
    assert!(
        found.contains(&"x: a scene's x scale is continuous".to_string()),
        "{found:?}"
    );
    let mut f = surface();
    f.aspect = Some(Aspect::Equal);
    only(
        &f,
        "aspect: a scene's proportions are its `box_aspect`, not a panel aspect",
    );
    let mut f = surface();
    f.tables[0]
        .columns
        .push(Column::category("arm", vec!["a".into()], vec![Some(0); 6]));
    f.facet = Some(Facet::Wrap {
        variables: vec![FacetVariable {
            column: "arm".into(),
            label: "arm".into(),
            levels: vec!["a".into()],
        }],
        columns: 1,
        scales: FacetScales::Fixed,
        empty: EmptyPanels::Show,
    });
    only(&f, "facet: a scene is one panel: it takes no facet");
}

#[test]
fn a_camera_or_box_a_scene_cannot_draw_is_refused_by_field() {
    let mut f = surface();
    scene(&mut f).camera.elevation_deg = 91.0;
    scene(&mut f).camera.azimuth_deg = f64::NAN;
    scene(&mut f).camera.roll_deg = f64::INFINITY;
    assert_eq!(
        messages(&f),
        [
            "scene.camera.azimuth_deg: NaN is not a finite angle",
            "scene.camera.roll_deg: inf is not a finite angle",
            "scene.camera.elevation_deg: 91 is not in [-90, 90]",
        ]
    );
    let mut f = surface();
    scene(&mut f).box_aspect = [1.0, 0.0, 1.0];
    only(
        &f,
        "scene.box_aspect: each of the box's extents is a positive finite number",
    );
    // An eye inside the box's bounding sphere would see part of it from behind.
    let mut f = surface();
    scene(&mut f).box_aspect = [2.0, 2.0, 1.0];
    scene(&mut f).camera.projection = Projection::Perspective { distance: 1.5 };
    only(
        &f,
        "scene.camera.projection.distance: 1.5 box units from the centre puts part of the box behind the eye: it must exceed the box's half-diagonal, 1.5",
    );
    scene(&mut f).camera.projection = Projection::Perspective { distance: 1.5001 };
    assert_eq!(messages(&f), Vec::<String>::new());
    let mut f = surface();
    scene(&mut f).max_cells = 0;
    let found = messages(&f);
    assert!(found.contains(&"scene.max_cells: a scene draws at least one cell".to_string()));
}

#[test]
fn a_surface_is_one_complete_grid_within_the_cell_cap_and_its_heights_are_numbers() {
    let mut f = surface();
    scene(&mut f).max_cells = 1;
    only(
        &f,
        "layers[0].table: 2 cells where the scene draws at most 1: a surface is refused, never decimated",
    );
    // A scattered table is not a grid.
    let mut f = surface();
    if let ColumnValues::Number { data } = &mut f.tables[0].columns[0].values {
        data[5] = Some(3.5);
    }
    only(
        &f,
        "layers[0].table: 6 vertices on 4 x and 2 y: an irregular or scattered table is not a rectilinear grid",
    );
    let mut f = surface();
    f.tables[0].columns.push(Column::text(
        "label",
        ColumnRole::Label,
        vec![Some("a".into()); 6],
    ));
    f.layers[0].mapping.z = Some("label".into());
    only(
        &f,
        "layers[0].mapping.z: `label` is a text column; a height is a number",
    );
    let mut f = surface();
    f.layers[0].mapping.z = None;
    only(&f, "layers[0].mapping.z: a surface layer maps `z`");
}

#[test]
fn the_terminal_refuses_a_scene_by_name() {
    let mut f = surface();
    f.analysis = Some("surface".into());
    let flat = f.flatten(&PanelKey::default());
    assert!(flat.series.is_empty());
    assert!(
        flat.notes[0].starts_with("this view is not drawn here: `surface` is a 3-D surface"),
        "{:?}",
        flat.notes
    );
}

#[test]
fn the_top_down_view_is_the_same_surface_as_a_field_with_its_holes() {
    let f = surface();
    let flat = f.top_down().unwrap();
    assert_eq!(flat.problems(&[]), Vec::new());
    assert!(flat.scene.is_none() && flat.z.is_none());
    let layer = &flat.layers[0];
    assert_eq!(
        layer.geom,
        Geom::Field {
            interpolation: FieldInterpolation::BilinearV1,
            strip_height: 1.0
        }
    );
    assert_eq!(layer.mapping.fill.as_deref(), Some("z"));
    assert!(layer.mapping.z.is_none());
    assert_eq!(layer.stat.transform, "bilinear_field");
    // The same table: the hole is still a vertex without a value.
    assert_eq!(flat.tables, f.tables);
    assert!(flat.notes[0].starts_with("top-down view of a 3-D surface"));
    // Without a fill mapped, the field is coloured by the height on a scale made from z.
    let mut plain = surface();
    plain.layers[0].mapping.fill = None;
    plain.fill = None;
    let flat = plain.top_down().unwrap();
    assert_eq!(flat.layers[0].mapping.fill.as_deref(), Some("z"));
    assert!(matches!(
        &flat.fill,
        Some(ColorScale::Continuous { label, .. }) if label == "objective"
    ));
    assert_eq!(flat.problems(&[]), Vec::new());
}
