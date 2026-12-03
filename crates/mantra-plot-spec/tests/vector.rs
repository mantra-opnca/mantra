//! Vector layers (issue #363): the declaration of what the rows are survives a round trip exactly,
//! a figure without one serializes as it did before, and each claim an arrow could make beyond
//! its rows is refused by the field it is in.

use mantra_plot_spec::v1alpha1::Marker;
use mantra_plot_spec::*;

fn semantics(kind: VectorKind) -> VectorSemantics {
    VectorSemantics {
        kind,
        sense: Sense::Signed,
        quantity: "geodesic initial tangent of direction 0".into(),
        objective: Some("LaplaceContinuous".into()),
        chart: "log".into(),
        axes: vec!["CL".into(), "V".into()],
        omitted_axes: vec!["KA".into()],
        reference_scales: Some(vec![1.0, 2.0]),
        metric: None,
        restriction: Restriction::ProjectedAmbient,
        representation: Representation::Tangent,
        sampled_field: false,
        approximate: None,
        magnitude: Some(MagnitudeDeclaration {
            column: "norm".into(),
            definition: "metric norm of the full tangent".into(),
        }),
        qualification: Qualification::Qualified,
        display: VectorDisplay {
            length: VectorLength::FixedLength { length_px: 30.0 },
            anchor: VectorAnchor::Tail,
            head: VectorHead::Arrow,
            head_px: 7.0,
            geometry: ArrowGeometry::ArrowV1,
        },
    }
}

fn metric() -> MetricDeclaration {
    MetricDeclaration {
        kind: "expected_fisher_information".into(),
        chart: "log".into(),
        expectation: Some("model".into()),
        random_effect_treatment: Some("laplace".into()),
        regularization: Some("none".into()),
        base: MetricBase::FrozenAt {
            point: "anchor".into(),
        },
        digest: Some("sha256:00".into()),
    }
}

/// Two rows with components, an end, an id, a norm and a text column; one vector layer over them.
fn figure(vector: VectorSemantics) -> Figure {
    let mut figure = Figure::new("f", Scale::continuous("CL"), Scale::continuous("V"));
    figure.tables.push(
        DataTable::new("arrows")
            .with(Column::finite("x", [1.0, 2.0]))
            .with(Column::finite("y", [3.0, 4.0]))
            .with(Column::finite("u", [0.5, -0.25]))
            .with(Column::finite("v", [-1.0, 0.0]))
            .with(Column::finite("xend", [1.5, 1.75]))
            .with(Column::finite("yend", [2.0, 4.0]))
            .with(Column::finite("norm", [1.0, 1.0]))
            .with(Column::text(
                "id",
                ColumnRole::SourceRow,
                vec![Some("p0+".into()), Some("p0-".into())],
            )),
    );
    let displacement = vector.kind == VectorKind::Displacement;
    let mut layer = Layer::new("v", "tangents", SeriesRole::Estimate, Geom::Vector);
    layer.table = Some("arrows".into());
    layer.mapping = Mapping {
        id: Some("id".into()),
        ..Mapping::xy("x", "y")
    };
    if displacement {
        layer.mapping.xend = Some("xend".into());
        layer.mapping.yend = Some("yend".into());
    } else {
        layer.mapping.u = Some("u".into());
        layer.mapping.v = Some("v".into());
    }
    layer.vector = Some(vector);
    figure.layers.push(layer);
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

fn vector(figure: &mut Figure) -> &mut VectorSemantics {
    figure.layers[0].vector.as_mut().unwrap()
}

#[test]
fn every_declared_field_of_a_vector_layer_round_trips() {
    let mut declared = semantics(VectorKind::RaisedDirection);
    declared.sense = Sense::Descent;
    declared.metric = Some(metric());
    declared.restriction = Restriction::RestrictedThenRaised;
    declared.sampled_field = true;
    declared.approximate = Some("central difference, eps = 1e-6".into());
    declared.qualification = Qualification::Unqualified {
        reason: "the point's profile did not converge".into(),
    };
    declared.display.length = VectorLength::SignedRaw { scale: 0.125 };
    declared.display.anchor = VectorAnchor::Middle;
    let figure = figure(declared.clone());
    assert_eq!(messages(&figure), Vec::<String>::new());
    let bytes = to_json(&figure);
    let read = read_figure(&bytes, &[]).unwrap();
    assert_eq!(read, figure);
    assert_eq!(read.layers[0].vector.as_ref(), Some(&declared));
    assert_eq!(to_json(&read), bytes);
    let text = String::from_utf8(bytes).unwrap();
    for word in [
        "\"kind\": \"raised_direction\"",
        "\"sense\": \"descent\"",
        "\"restriction\": \"restricted_then_raised\"",
        "\"kind\": \"frozen_at\"",
        "\"kind\": \"signed_raw\"",
        "\"anchor\": \"middle\"",
        "\"geometry\": \"arrow_v1\"",
        "\"sampled_field\": true",
    ] {
        assert!(text.contains(word), "{word} in {text}");
    }
}

#[test]
fn a_figure_without_a_vector_layer_serializes_no_vector_field() {
    let mut figure = Figure::new("f", Scale::continuous("x"), Scale::continuous("y"));
    figure.push_series(
        SeriesData::new("obs", SeriesRole::Observed, Geom::Point).points(&[(1.0, 2.0)]),
    );
    let text = String::from_utf8(to_json(&figure)).unwrap();
    for absent in ["vector", "\"u\"", "\"v\""] {
        assert!(!text.contains(absent), "{absent} in {text}");
    }
    // The default anchor and representation are not written either.
    let text =
        String::from_utf8(to_json(&self::figure(semantics(VectorKind::PointTangent)))).unwrap();
    assert!(
        !text.contains("anchor") && !text.contains("representation"),
        "{text}"
    );
}

#[test]
fn a_vector_layer_without_its_declaration_and_a_declaration_on_another_layer_are_refused() {
    let mut f = figure(semantics(VectorKind::PointTangent));
    let declared = f.layers[0].vector.take();
    only(
        &f,
        "layers[0].vector: a vector layer says what its rows are",
    );
    f.layers[0].geom = Geom::Point;
    f.layers[0].vector = declared;
    f.layers[0].mapping.u = None;
    f.layers[0].mapping.v = None;
    only(&f, "layers[0].vector: a point layer is not a vector layer");
}

#[test]
fn a_bare_covector_is_not_drawn_as_a_tangent_arrow() {
    let mut f = figure(semantics(VectorKind::Covector));
    only(
        &f,
        "layers[0].vector.representation: a covector is not a tangent: it is drawn as an arrow only under the declared `identity_chart_euclidean` representation, or raised by a declared metric into a `raised_direction`",
    );
    vector(&mut f).representation = Representation::IdentityChartEuclidean;
    assert_eq!(messages(&f), Vec::<String>::new());
    vector(&mut f).kind = VectorKind::PointTangent;
    only(
        &f,
        "layers[0].vector.representation: `identity_chart_euclidean` is a covector's representation; the rows are a `point_tangent`",
    );
}

#[test]
fn a_raised_direction_names_its_metric_and_its_sense() {
    let mut f = figure(semantics(VectorKind::RaisedDirection));
    assert_eq!(
        messages(&f),
        [
            "layers[0].vector.metric: a raised direction names the metric that raised it",
            "layers[0].vector.sense: a raised direction is an ascent or a descent direction",
        ]
    );
    vector(&mut f).metric = Some(metric());
    vector(&mut f).sense = Sense::Ascent;
    assert_eq!(messages(&f), Vec::<String>::new());
}

#[test]
fn an_eigenaxis_is_unsigned_and_headless_and_nothing_signed_is_headless() {
    let mut f = figure(semantics(VectorKind::Eigenaxis));
    only(
        &f,
        "layers[0].vector.sense: an eigenaxis has no sign: its sense is `unsigned`",
    );
    vector(&mut f).sense = Sense::Unsigned;
    only(
        &f,
        "layers[0].vector.display.head: an unsigned axis is drawn `headless`: a head would give it a direction",
    );
    vector(&mut f).display.head = VectorHead::Headless;
    assert_eq!(messages(&f), Vec::<String>::new());
    let mut f = figure(semantics(VectorKind::PointTangent));
    vector(&mut f).display.head = VectorHead::Headless;
    only(
        &f,
        "layers[0].vector.display.head: a `signed` vector is drawn with its head: `headless` is an unsigned axis's",
    );
}

#[test]
fn a_tangent_reads_components_and_a_displacement_reads_its_end() {
    let mut f = figure(semantics(VectorKind::PointTangent));
    f.layers[0].mapping.v = None;
    f.layers[0].mapping.xend = Some("xend".into());
    assert_eq!(
        messages(&f),
        [
            "layers[0].mapping.v: a `point_tangent` reads its components: it maps `v`",
            "layers[0].mapping.xend: a `point_tangent` reads its components, never `xend`",
        ]
    );
    let mut declared = semantics(VectorKind::Displacement);
    declared.display.length = VectorLength::SignedRaw { scale: 1.0 };
    let mut f = figure(declared);
    assert_eq!(messages(&f), Vec::<String>::new());
    f.layers[0].mapping.u = Some("u".into());
    f.layers[0].mapping.yend = None;
    assert_eq!(
        messages(&f),
        [
            "layers[0].mapping.yend: a `displacement` reads its end: it maps `yend`",
            "layers[0].mapping.u: a `displacement` reads its end, never `u`",
        ]
    );
    let mut f = figure(semantics(VectorKind::Displacement));
    only(
        &f,
        "layers[0].vector.display.length: a displacement is drawn from its start to its end: its length is `signed_raw` with scale 1",
    );
    vector(&mut f).display.length = VectorLength::SignedRaw { scale: 2.0 };
    assert_eq!(messages(&f).len(), 1);
    vector(&mut f).display.length = VectorLength::SignedRaw { scale: 1.0 };
    vector(&mut f).display.anchor = VectorAnchor::Middle;
    only(
        &f,
        "layers[0].vector.display.anchor: a displacement starts at its row's (x, y): its anchor is `tail`",
    );
}

#[test]
fn a_component_that_is_not_a_number_and_a_discrete_axis_are_refused() {
    let mut f = figure(semantics(VectorKind::PointTangent));
    f.layers[0].mapping.u = Some("id".into());
    only(
        &f,
        "layers[0].mapping.u: `id` is a text column; a vector's u is a number",
    );
    let mut f = figure(semantics(VectorKind::PointTangent));
    f.y = Scale::Discrete {
        label: "V".into(),
        levels: vec!["a".into()],
    };
    let found = messages(&f);
    assert!(
        found.contains(
            &"layers[0]: a vector layer needs continuous scales; y is discrete".to_string()
        ),
        "{found:?}"
    );
}

#[test]
fn display_numbers_axes_scales_and_the_magnitude_column_are_checked() {
    let mut f = figure(semantics(VectorKind::PointTangent));
    vector(&mut f).display.length = VectorLength::DirectionOnly { length_px: 0.0 };
    vector(&mut f).display.head_px = f64::NAN;
    vector(&mut f).axes.pop();
    vector(&mut f).reference_scales = Some(vec![1.0, -1.0]);
    vector(&mut f).magnitude.as_mut().unwrap().column = "absent".into();
    assert_eq!(
        messages(&f),
        [
            "layers[0].vector.axes: 1 coordinates named for the two plotted axes",
            "layers[0].vector.reference_scales: one positive finite scale for each plotted coordinate",
            "layers[0].vector.display.length.length_px: 0 is not a positive finite number",
            "layers[0].vector.display.head_px: NaN is not a finite number of pixels",
            "layers[0].vector.magnitude.column: table `arrows` has no column `absent`",
        ]
    );
    let mut f = figure(semantics(VectorKind::PointTangent));
    vector(&mut f).display.length = VectorLength::SignedRaw { scale: -1.0 };
    vector(&mut f).magnitude.as_mut().unwrap().column = "id".into();
    assert_eq!(
        messages(&f),
        [
            "layers[0].vector.display.length.scale: -1 is not a positive finite number",
            "layers[0].vector.magnitude.column: `id` is a text column; a magnitude is a number",
        ]
    );
}

#[test]
fn the_flat_view_names_a_vector_layer_and_never_draws_it_as_a_line() {
    let f = figure(semantics(VectorKind::PointTangent));
    let flat = f.flatten(&PanelKey::default());
    assert!(flat.series.iter().all(|s| s.marker != Marker::Line));
    assert!(flat.series.is_empty());
    assert_eq!(
        flat.notes,
        ["tangents: a vector layer is not drawn in this view"]
    );
}

#[test]
fn every_kind_sense_restriction_and_length_has_its_own_name() {
    let kinds = [
        VectorKind::Covector,
        VectorKind::RaisedDirection,
        VectorKind::PointTangent,
        VectorKind::Displacement,
        VectorKind::Eigenaxis,
        VectorKind::SuppliedVector,
    ];
    let names: std::collections::BTreeSet<_> = kinds.iter().map(|k| k.name()).collect();
    assert_eq!(names.len(), kinds.len());
    for k in kinds {
        assert_eq!(serde_json::to_value(k).unwrap(), k.name());
    }
    for s in [
        Sense::Ascent,
        Sense::Descent,
        Sense::Signed,
        Sense::Unsigned,
    ] {
        assert_eq!(serde_json::to_value(s).unwrap(), s.name());
    }
    for r in [
        Restriction::Restricted,
        Restriction::RestrictedThenRaised,
        Restriction::ProjectedAmbient,
        Restriction::GOrthogonalProjection,
        Restriction::ComponentView,
        Restriction::FullChart,
    ] {
        assert_eq!(serde_json::to_value(r).unwrap(), r.name());
    }
    assert_eq!(ArrowGeometry::ArrowV1.name(), "arrow_v1");
    let mut declared = semantics(VectorKind::PointTangent);
    assert_eq!(declared.length_words(), "fixed length");
    assert_eq!(declared.display.length.name(), "fixed_length");
    declared.display.length = VectorLength::DirectionOnly { length_px: 20.0 };
    assert_eq!(declared.length_words(), "direction only");
    assert_eq!(declared.display.length.name(), "direction_only");
    declared.display.length = VectorLength::SignedRaw { scale: 0.5 };
    assert_eq!(declared.length_words(), "0.5 x components");
    assert_eq!(declared.display.length.name(), "signed_raw");
    let outcomes = [
        GlyphDisplay::Drawn,
        GlyphDisplay::Clipped,
        GlyphDisplay::OutsideView,
        GlyphDisplay::ZeroPixels,
        GlyphDisplay::ZeroVector,
        GlyphDisplay::NotPlaced,
        GlyphDisplay::PartlyHidden,
        GlyphDisplay::Hidden,
    ];
    for o in outcomes {
        assert_eq!(serde_json::to_value(o).unwrap(), o.name());
    }
}
