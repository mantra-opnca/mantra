//! Every way a v1alpha2 figure can be malformed is refused with the path of the field it is in,
//! one problem per fault, and a well-formed figure has none.

use mantra_plot_spec::*;

fn small() -> Figure {
    let mut figure = Figure::new("f", Scale::continuous("x"), Scale::continuous("y"));
    figure.push_series(
        SeriesData::new("obs", SeriesRole::Observed, Geom::Point).points(&[(1.0, 2.0)]),
    );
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

/// A table `c` of one row with a number `x`, a category `group` and a text `name`.
fn categorical() -> Figure {
    let mut figure = Figure::new("f", Scale::continuous("x"), Scale::continuous("y"));
    figure.tables.push(
        DataTable::new("c")
            .with(Column::finite("x", [1.0, 2.0]))
            .with(Column::finite("y", [3.0, 4.0]))
            .with(Column::category(
                "group",
                vec!["a".into(), "b".into()],
                vec![Some(0), Some(1)],
            ))
            .with(Column::text(
                "name",
                ColumnRole::Label,
                vec![Some("p".into()), Some("q".into())],
            )),
    );
    let mut layer = Layer::new("l", "points", SeriesRole::Observed, Geom::Point);
    layer.table = Some("c".into());
    layer.mapping = Mapping::xy("x", "y");
    figure.layers.push(layer);
    assert!(figure.problems(&[]).is_empty(), "{:?}", messages(&figure));
    figure
}

#[test]
fn a_wrong_schema_version_is_named() {
    let mut figure = small();
    figure.schema_version = "mantra.plot-spec/v0".into();
    only(
        &figure,
        "schema_version: expected mantra.plot-spec/v1alpha2, found mantra.plot-spec/v0",
    );
}

#[test]
fn duplicate_tables_and_columns_and_codes_without_a_level_are_named() {
    let mut figure = small();
    let copy = figure.tables[0].clone();
    figure.tables.push(copy);
    only(&figure, "tables[1]: duplicate table id `t0`");

    let mut figure = categorical();
    let table = &mut figure.tables[0];
    let x = table.columns[0].clone();
    table.columns.push(x);
    only(&figure, "tables[0].columns[4]: duplicate column `x`");

    let mut figure = categorical();
    figure.tables[0].columns[2] =
        Column::category("group", vec!["a".into()], vec![Some(0), Some(3)]);
    only(
        &figure,
        "tables[0].columns[2]: code 3 has no level (there are 1)",
    );
}

#[test]
fn a_reference_line_reads_no_table_and_its_band_is_not_empty() {
    let mut figure = small();
    let id = figure.push_reference("band", ReferenceLine::VerticalBand { from: 2.0, to: 2.0 });
    only(&figure, "layers[1]: the band [2, 2] is empty");
    let layer = figure.layers.iter_mut().find(|l| l.id == id).unwrap();
    layer.geom = Geom::Reference {
        line: ReferenceLine::VerticalBand { from: 1.0, to: 2.0 },
    };
    layer.table = Some("t0".into());
    only(&figure, "layers[1]: a reference line reads no table");
}

#[test]
fn a_layer_without_a_table_is_named_by_its_geometry() {
    let mut figure = small();
    figure.layers[0].table = None;
    only(&figure, "layers[0]: a point layer needs a table");
}

#[test]
fn an_offset_must_be_a_number() {
    let mut figure = categorical();
    figure.layers[0].mapping.x_offset = Some("group".into());
    only(
        &figure,
        "layers[0].mapping.x_offset: `group` is a category column; an offset is a number",
    );
}

#[test]
fn a_fill_needs_a_scale_of_its_kind_and_its_levels() {
    let mut figure = categorical();
    figure.layers[0].mapping.fill = Some("group".into());
    only(
        &figure,
        "layers[0].mapping.fill: a fill is mapped, so the figure declares its fill scale",
    );

    figure.fill = Some(ColorScale::Discrete {
        label: "group".into(),
        levels: vec!["a".into()],
    });
    only(
        &figure,
        "layers[0].mapping.fill: `b` (row 1) is not a level of the fill scale",
    );

    figure.fill = Some(ColorScale::Discrete {
        label: "group".into(),
        levels: vec!["a".into(), "b".into()],
    });
    assert!(figure.problems(&[]).is_empty());

    // A number on a discrete fill, and a category on a continuous one.
    figure.layers[0].mapping.fill = Some("y".into());
    only(
        &figure,
        "layers[0].mapping.fill: `y` is a number column on the wrong kind of fill scale",
    );
    figure.fill = Some(ColorScale::Continuous {
        label: "y".into(),
        unit: None,
        palette: PaletteKind::Sequential,
        limits: None,
        midpoint: None,
        transform: Transform::Linear,
        breaks: None,
        steps: None,
        out_of_range: None,
    });
    assert!(figure.problems(&[]).is_empty());
    figure.layers[0].mapping.fill = Some("name".into());
    only(
        &figure,
        "layers[0].mapping.fill: `name` is a text column on the wrong kind of fill scale",
    );
}

#[test]
fn a_column_must_suit_its_scale() {
    let mut figure = categorical();
    figure.layers[0].mapping.x = Some("group".into());
    only(
        &figure,
        "layers[0].mapping.x: `group` is a category column on a continuous scale",
    );

    let mut figure = categorical();
    figure.x = Scale::Discrete {
        label: "group".into(),
        levels: vec!["a".into()],
    };
    figure.layers[0].mapping.x = Some("group".into());
    only(
        &figure,
        "layers[0].mapping.x: `b` (row 1) is not a level of the scale",
    );
}

#[test]
fn an_error_bar_maps_a_whole_interval_and_says_what_it_is() {
    let mut figure = categorical();
    let layer = &mut figure.layers[0];
    layer.geom = Geom::ErrorBar;
    layer.mapping.ymin = Some("y".into());
    let found = messages(&figure);
    assert_eq!(
        found,
        [
            "layers[0].mapping: an error bar maps `xmin` and `xmax`, or `ymin` and `ymax`",
            "layers[0].interval: an interval is drawn, so the layer says what it is",
        ]
    );
    figure.layers[0].mapping.ymax = Some("y".into());
    figure.layers[0].interval = Some(IntervalDefinition::described("a band"));
    assert!(figure.problems(&[]).is_empty(), "{:?}", messages(&figure));
}

#[test]
fn an_attached_layer_names_an_existing_one() {
    let mut figure = small();
    figure.layers[0].attached_to = Some("ghost".into());
    only(&figure, "layers[0].attached_to: no layer `ghost`");
}

#[test]
fn opacities_are_fractions_and_a_fully_transparent_mark_is_refused() {
    let mut figure = small();
    figure.layers[0].opacity = Some(1.5);
    figure.layers[0].outline_opacity = Some(-0.1);
    assert_eq!(
        messages(&figure),
        [
            "layers[0].opacity: 1.5 is not in [0, 1]",
            "layers[0].outline_opacity: -0.1 is not in [0, 1]",
        ]
    );

    let mut figure = small();
    figure.layers[0].opacity = Some(0.0);
    only(
        &figure,
        "layers[0].opacity: a mark that is not a filled region has nothing but its stroke: fully transparent, it draws nothing",
    );

    // A region: transparent fill is allowed alone, not with a transparent outline or occluding.
    let mut figure = Figure::new("f", Scale::continuous("x"), Scale::continuous("y"));
    figure.tables.push(
        DataTable::new("r")
            .with(Column::finite("xmin", [0.0]))
            .with(Column::finite("xmax", [1.0]))
            .with(Column::finite("ymin", [0.0]))
            .with(Column::finite("ymax", [1.0])),
    );
    let mut rect = Layer::new("rect", "bins", SeriesRole::Observed, Geom::Rect);
    rect.table = Some("r".into());
    rect.mapping = Mapping {
        xmin: Some("xmin".into()),
        xmax: Some("xmax".into()),
        ymin: Some("ymin".into()),
        ymax: Some("ymax".into()),
        ..Mapping::default()
    };
    rect.opacity = Some(0.0);
    figure.layers.push(rect);
    assert!(figure.problems(&[]).is_empty(), "{:?}", messages(&figure));
    figure.layers[0].outline_opacity = Some(0.0);
    only(
        &figure,
        "layers[0]: a fill and an outline both fully transparent draw nothing",
    );
    figure.layers[0].outline_opacity = None;
    figure.layers[0].occlude = true;
    only(
        &figure,
        "layers[0]: an occluding layer paints its fill: it takes no transparent one",
    );
}

#[test]
fn a_facet_reads_a_carried_text_column_of_its_levels_with_a_column_to_wrap_into() {
    let wrap = |column: &str, levels: &[&str], columns: u32| Facet::Wrap {
        variables: vec![FacetVariable {
            column: column.into(),
            label: column.into(),
            levels: levels.iter().map(|s| s.to_string()).collect(),
        }],
        columns,
        scales: FacetScales::Fixed,
        empty: EmptyPanels::Show,
    };
    let mut figure = categorical();
    figure.facet = Some(wrap("group", &["a", "b"], 2));
    assert!(figure.problems(&[]).is_empty(), "{:?}", messages(&figure));

    figure.facet = Some(wrap("stratum", &["a"], 1));
    only(
        &figure,
        "facet: no table carries the facet column `stratum`",
    );

    figure.facet = Some(wrap("x", &["1"], 1));
    only(&figure, "facet: the facet column `x` is a number column");

    figure.facet = Some(wrap("name", &["p"], 1));
    only(
        &figure,
        "facet: `q` of `name` is not one of the facet's levels",
    );

    figure.facet = Some(wrap("group", &["a", "b"], 0));
    only(&figure, "facet.columns: a wrap needs at least one column");
}
