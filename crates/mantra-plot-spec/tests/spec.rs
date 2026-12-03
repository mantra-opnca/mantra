//! The v1alpha2 contract: migration from v1alpha1 without loss, the flat view, facets,
//! validation that names the field, and versioned extensions.

use mantra_plot_spec::v1alpha1::{self, AxisScale, Band, Marker, PlotKind, PlotSpec, Point};
use mantra_plot_spec::*;

fn v1_series(
    name: &str,
    role: SeriesRole,
    marker: Marker,
    points: &[(f64, f64)],
) -> v1alpha1::Series {
    v1alpha1::Series {
        name: name.into(),
        role,
        marker,
        points: points.iter().map(|&(x, y)| Point { x, y }).collect(),
        labels: points
            .iter()
            .enumerate()
            .map(|(i, _)| format!("row {i}"))
            .collect(),
        uncertainty: None,
        records: Vec::new(),
    }
}

fn v1_scatter() -> PlotSpec {
    let mut spec = PlotSpec::new(
        "estimates",
        PlotKind::Scatter,
        v1alpha1::Axis {
            label: "time".into(),
            unit: Some("h".into()),
            scale: AxisScale::Linear,
        },
        v1alpha1::Axis {
            label: "conc".into(),
            unit: Some("mg/L".into()),
            scale: AxisScale::Log10,
        },
    );
    let mut paired = v1_series(
        "a",
        SeriesRole::Estimate,
        Marker::Point,
        &[(1.0, 2.0), (2.0, 3.0)],
    );
    paired.uncertainty = Some(Band {
        definition: "95% interval from the reported covariance".into(),
        lower: vec![Point { x: 0.5, y: 2.0 }, Point { x: 1.5, y: 3.0 }],
        upper: vec![Point { x: 1.5, y: 2.0 }, Point { x: 2.5, y: 3.0 }],
    });
    let mut unpaired = v1_series(
        "b",
        SeriesRole::Observed,
        Marker::Point,
        &[(1.0, 1.0), (2.0, 4.0)],
    );
    unpaired.uncertainty = Some(Band {
        definition: "±1 standard deviation".into(),
        lower: vec![Point { x: 0.0, y: 1.0 }],
        upper: vec![Point { x: 2.0, y: 1.0 }],
    });
    spec.series = vec![
        paired,
        unpaired,
        v1_series(
            "prediction",
            SeriesRole::Predicted,
            Marker::Line,
            &[(0.0, 1.0), (3.0, 2.0)],
        ),
        v1_series("doses", SeriesRole::Dose, Marker::Tick, &[(0.0, 1.0)]),
        v1_series("bars", SeriesRole::Other, Marker::Bar, &[(1.0, 1.0)]),
    ];
    spec.notes = vec!["3 missing records are not drawn".into()];
    spec.provenance.model_semantic_hash = Some("abc".into());
    spec.provenance.run_id = Some("run-1".into());
    spec
}

#[test]
fn a_v1alpha1_spec_migrates_and_flattens_back_to_itself() {
    let old = v1_scatter();
    let figure = migrate::from_v1alpha1(&old);
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    assert_eq!(figure.schema_version, PLOT_SPEC_SCHEMA);
    let back = figure.flatten(&PanelKey::default());
    assert_eq!(back.series, old.series);
    assert_eq!(back.x, old.x);
    assert_eq!(back.y, old.y);
    assert_eq!(back.notes, old.notes);
    assert_eq!(back.provenance, old.provenance);
    // A band that cannot be paired row by row is its own layer, attached to its series.
    let detached = figure
        .layers
        .iter()
        .find(|l| l.geom == Geom::ErrorBar)
        .unwrap();
    assert_eq!(detached.attached_to.as_deref(), Some("l1"));
    // The old words are kept, and v1alpha1 never qualified an interval.
    let interval = figure.layers[0].interval.as_ref().unwrap();
    assert_eq!(
        interval.description,
        "95% interval from the reported covariance"
    );
    assert_eq!(interval.qualification, Qualification::NotStated);
}

#[test]
fn a_timeline_migrates_to_a_discrete_scale_and_keeps_its_lanes() {
    let mut old = PlotSpec::new(
        "timeline",
        PlotKind::Timeline,
        v1alpha1::Axis::new("Time"),
        v1alpha1::Axis::new("record state"),
    );
    old.series = vec![
        v1_series(
            "dose",
            SeriesRole::Dose,
            Marker::Tick,
            &[(0.0, 1.0), (12.0, 1.0)],
        ),
        v1_series(
            "observed",
            SeriesRole::Observed,
            Marker::Point,
            &[(1.0, 0.0)],
        ),
    ];
    let figure = migrate::from_v1alpha1(&old);
    assert!(matches!(&figure.y, Scale::Discrete { levels, .. } if levels == &["dose", "observed"]));
    assert_eq!(figure.flatten(&PanelKey::default()), old);
}

#[test]
fn read_figure_takes_either_version_and_refuses_an_unknown_one_by_name() {
    let old = serde_json::to_vec(&v1_scatter()).unwrap();
    let figure = read_figure(&old, &[]).unwrap();
    assert_eq!(figure.schema_version, PLOT_SPEC_SCHEMA);
    let again = read_figure(&to_json(&figure), &[]).unwrap();
    assert_eq!(again, figure);
    let mut value: serde_json::Value = serde_json::from_slice(&old).unwrap();
    value["schema_version"] = "mantra.plot-spec/v9".into();
    let error = read_figure(&serde_json::to_vec(&value).unwrap(), &[]).unwrap_err();
    assert_eq!(
        error,
        ReadError::UnknownVersion("mantra.plot-spec/v9".into())
    );
    assert!(error.to_string().contains("mantra.plot-spec/v1alpha2"));
    assert!(matches!(
        read_figure(b"{}", &[]),
        Err(ReadError::Malformed(_))
    ));
}

fn small() -> Figure {
    let mut figure = Figure::new("f", Scale::continuous("x"), Scale::continuous("y"));
    figure.push_series(
        SeriesData::new("obs", SeriesRole::Observed, Geom::Point).points(&[(1.0, 2.0)]),
    );
    figure
}

fn messages(figure: &Figure, supported: &[&str]) -> Vec<String> {
    figure
        .problems(supported)
        .iter()
        .map(ToString::to_string)
        .collect()
}

#[test]
fn every_broken_reference_is_named_with_its_field() {
    let mut figure = small();
    figure.layers[0].table = Some("nowhere".into());
    assert_eq!(messages(&figure, &[]), ["layers[0]: no table `nowhere`"]);

    let mut figure = small();
    figure.layers[0].mapping.y = Some("absent".into());
    assert_eq!(
        messages(&figure, &[]),
        ["layers[0].mapping.y: table `t0` has no column `absent`"]
    );

    let mut figure = small();
    figure.tables[0].columns[1] = Column::number("y", vec![Some(1.0), Some(2.0)]);
    assert!(messages(&figure, &[])[0].contains("has 2 rows where the table has 1"));

    let mut figure = small();
    figure.layers[0].mapping.ymin = Some("y".into());
    assert_eq!(
        messages(&figure, &[]),
        ["layers[0].interval: an interval is drawn, so the layer says what it is"]
    );

    let mut figure = small();
    figure.layers[0].geom = Geom::Ribbon;
    let found = messages(&figure, &[]);
    assert!(
        found
            .iter()
            .any(|m| m == "layers[0].mapping.ymin: a ribbon layer maps `ymin`"),
        "{found:?}"
    );

    let mut figure = small();
    figure.y = Scale::Discrete {
        label: "state".into(),
        levels: vec!["a".into()],
    };
    assert_eq!(
        messages(&figure, &[]),
        ["layers[0].mapping.y: `y` is a number column on a discrete scale"]
    );

    let mut figure = small();
    figure.push_series(
        SeriesData::new("obs", SeriesRole::Observed, Geom::Point).points(&[(1.0, 2.0)]),
    );
    figure.layers[1].id = "l0".into();
    assert_eq!(
        messages(&figure, &[]),
        ["layers[1]: duplicate layer id `l0`"]
    );

    let mut figure = small();
    figure.layers[0].interval = Some(IntervalDefinition {
        level: Some(95.0),
        ..IntervalDefinition::described("95%")
    });
    assert_eq!(
        messages(&figure, &[]),
        ["layers[0].interval.level: 95 is not in (0, 1)"]
    );
}

#[test]
fn a_required_extension_the_reader_does_not_know_is_refused_by_name() {
    let mut figure = small();
    figure.extensions.push(Extension {
        capability: "vpc-bins/v1".into(),
        required: true,
        payload: serde_json::json!({"edges": [0, 1]}),
    });
    figure.extensions.push(Extension {
        capability: "hover-hints/v1".into(),
        required: false,
        payload: serde_json::Value::Null,
    });
    assert_eq!(
        messages(&figure, &[]),
        ["extensions: the required capability `vpc-bins/v1` is not supported by this reader"]
    );
    assert!(figure.problems(&["vpc-bins/v1"]).is_empty());
    let error = read_figure(&to_json(&figure), &[]).unwrap_err();
    assert!(error.to_string().contains("vpc-bins/v1"), "{error}");
}

fn faceted() -> Figure {
    let mut figure = Figure::new(
        "by dose",
        Scale::continuous("time"),
        Scale::continuous("conc"),
    );
    figure.tables.push(
        DataTable::new("obs")
            .with(Column::finite("time", [1.0, 2.0, 1.0, 2.0]))
            .with(Column::finite("conc", [5.0, 4.0, 9.0, 8.0]))
            .with(Column::category(
                "dose",
                vec!["low".into(), "high".into(), "none".into()],
                vec![Some(0), Some(0), Some(1), Some(1)],
            )),
    );
    let mut layer = Layer::new("o", "observed", SeriesRole::Observed, Geom::Point);
    layer.table = Some("obs".into());
    layer.mapping = Mapping::xy("time", "conc");
    figure.layers.push(layer);
    figure.push_reference("zero", ReferenceLine::Horizontal { y: 0.0 });
    figure.facet = Some(Facet::Wrap {
        variables: vec![FacetVariable {
            column: "dose".into(),
            label: "dose".into(),
            levels: vec!["low".into(), "high".into(), "none".into()],
        }],
        columns: 2,
        scales: FacetScales::Fixed,
        empty: EmptyPanels::Show,
    });
    figure.panel_notes.push(PanelNote {
        panel: PanelKey(vec![("dose".into(), "high".into())]),
        text: "2 subjects".into(),
    });
    figure
}

#[test]
fn panels_follow_the_declared_levels_keep_an_empty_one_and_carry_their_own_notes() {
    let figure = faceted();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    let panels = figure.panels();
    let levels: Vec<&str> = panels.iter().map(|p| p.level_of("dose").unwrap()).collect();
    assert_eq!(levels, ["low", "high", "none"]);
    let high = figure.flatten(&panels[1]);
    assert_eq!(high.title, "by dose (dose = high)");
    assert_eq!(
        high.series[0]
            .points
            .iter()
            .map(|p| p.y)
            .collect::<Vec<_>>(),
        [9.0, 8.0]
    );
    assert!(high.notes.contains(&"2 subjects".to_string()));
    // The reference reads no facet column, so it is in every panel.
    assert_eq!(high.series[1].name, "zero");
    let none = figure.flatten(&panels[2]);
    assert!(none
        .series
        .iter()
        .all(|s| s.points.is_empty() || s.name == "zero"));

    let mut dropped = figure.clone();
    if let Some(Facet::Wrap { empty, .. }) = &mut dropped.facet {
        *empty = EmptyPanels::Drop;
    }
    assert_eq!(dropped.panels().len(), 2);
}

#[test]
fn a_facet_value_outside_its_levels_is_named() {
    let mut figure = faceted();
    if let Some(Facet::Wrap { variables, .. }) = &mut figure.facet {
        variables[0].levels.truncate(1);
    }
    assert!(messages(&figure, &[])
        .iter()
        .any(|m| m == "facet: `high` of `dose` is not one of the facet's levels"));
}

#[test]
fn grouped_lines_and_ribbons_flatten_to_one_line_per_group_and_edge() {
    let mut figure = Figure::new("spaghetti", Scale::continuous("t"), Scale::continuous("y"));
    let mut lines = SeriesData::new("simulated", SeriesRole::Simulated, Geom::Line).points(&[
        (0.0, 1.0),
        (1.0, 2.0),
        (0.0, 3.0),
        (1.0, 4.0),
    ]);
    lines.group = Some(vec!["r1".into(), "r1".into(), "r2".into(), "r2".into()]);
    figure.push_series(lines);
    let mut ribbon = SeriesData::new("90% interval", SeriesRole::SimulatedStatistic, Geom::Ribbon)
        .points(&[(0.0, f64::NAN), (1.0, f64::NAN)]);
    ribbon.interval = Some(SeriesInterval {
        definition: IntervalDefinition {
            level: Some(0.9),
            source: Some("simulation replicates".into()),
            qualification: Qualification::Qualified,
            ..IntervalDefinition::described("90% interval of the replicates")
        },
        xmin: None,
        xmax: None,
        ymin: Some(vec![Some(0.5), Some(1.5)]),
        ymax: Some(vec![Some(3.5), Some(4.5)]),
    });
    figure.push_series(ribbon);
    figure.layers[1].mapping.y = None;
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    let flat = figure.flatten(&PanelKey::default());
    let names: Vec<&str> = flat.series.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "simulated r1",
            "simulated r2",
            "90% interval (lower)",
            "90% interval (upper)"
        ]
    );
    assert_eq!(flat.kind, PlotKind::Line);
    assert_eq!(flat.series[3].points[1].y, 4.5);
}

#[test]
fn the_digest_is_the_canonical_json_and_moves_with_any_value() {
    let figure = small();
    let digest = figure.digest();
    assert!(digest.starts_with("sha256:") && digest.len() == 71);
    assert_eq!(figure.clone().digest(), digest);
    let mut moved = figure.clone();
    if let ColumnValues::Number { data } = &mut moved.tables[0].columns[1].values {
        data[0] = Some(2.000_000_1);
    }
    assert_ne!(moved.digest(), digest);
}

#[test]
fn a_column_s_unit_a_level_s_position_and_a_categorical_frame_s_words_are_read_back() {
    let column = Column::finite("dose", [1.0, 2.0]).with_unit(Some("mg".into()));
    assert_eq!(column.unit.as_deref(), Some("mg"));
    assert!(!column.values.is_empty());
    assert!(Column::finite("none", Vec::<f64>::new()).values.is_empty());
    let scale = Scale::Discrete {
        label: "arm".into(),
        levels: vec!["placebo".into(), "active".into()],
    };
    assert_eq!(scale.level_index("active"), Some(1));
    assert_eq!(scale.level_index("other"), None);
    assert_eq!(Scale::continuous("x").level_index("active"), None);
    let level = FrameValue::Level {
        value: "week 2".into(),
    };
    assert_eq!(level.words(), "week 2");
    assert_eq!(FrameValue::Number { value: 0.25 }.words(), "0.25");
}
