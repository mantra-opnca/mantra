//! The layout's less travelled branches: references a scale cannot place are said (and still
//! printed when they overflow the notes' space), every marker shape and geometry draws one mark
//! per row, region opacities, empty panels and annotations, rows-only grids, angled discrete
//! labels, the bottom and hidden legends, and every footer field; declared bar widths, rows and
//! intervals without a position, a reference on a discrete scale, ticks thinned to fit a narrow
//! panel, values off a log y scale in a panel, an extension drawer's pixel placement and a
//! bottom legend with no fill key.

use mantra_plot_render::scene::{polyline, Element, Stroke};
use mantra_plot_render::{
    render_svg, render_svg_with, text, ExtensionDrawer, PanelGeometry, RenderSettings, Rendered,
};
use mantra_plot_spec::theme::{resolve, ResolvedTheme};
use mantra_plot_spec::*;
use serde_json::json;

fn light(patches: &[serde_json::Value]) -> ResolvedTheme {
    resolve(&Theme::light(), patches).unwrap()
}

fn render(figure: &Figure, theme: &ResolvedTheme) -> Rendered {
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    render_svg(figure, theme, &RenderSettings::default()).unwrap()
}

/// The children of the group with id `id`.
fn group<'a>(svg: &'a str, id: &str) -> &'a str {
    let open = format!("id=\"{id}\"");
    let start = svg
        .find(&open)
        .unwrap_or_else(|| panic!("no group {id} in {svg}"));
    &svg[start..start + svg[start..].find("</g>").unwrap()]
}

fn rows_in(svg: &str, id: &str) -> usize {
    group(svg, id).matches("data-row=").count()
}

/// A table `t` of `x` and `y`, and a layer `id` reading it.
fn table(id: &str, x: &[f64], y: &[f64]) -> DataTable {
    DataTable::new(id)
        .with(Column::finite("x", x.iter().copied()))
        .with(Column::finite("y", y.iter().copied()))
}

fn layer(id: &str, role: SeriesRole, geom: Geom, table: &str, mapping: Mapping) -> Layer {
    let mut l = Layer::new(id, id, role, geom);
    l.table = Some(table.into());
    l.mapping = mapping;
    l
}

#[test]
fn references_a_scale_cannot_place_are_said_even_past_the_notes_space() {
    let mut figure = Figure::new(
        "references",
        Scale::continuous("dose").with_transform(Transform::Log10),
        Scale::continuous("response").with_transform(Transform::Log10),
    );
    figure.tables.push(table("t", &[1.0, 10.0], &[1.0, 10.0]));
    figure.layers.push(layer(
        "obs",
        SeriesRole::Observed,
        Geom::Point,
        "t",
        Mapping::xy("x", "y"),
    ));
    figure.push_reference(
        "band",
        ReferenceLine::VerticalBand {
            from: -2.0,
            to: -1.0,
        },
    );
    figure.push_reference("vertical", ReferenceLine::Vertical { x: -1.0 });
    figure.push_reference(
        "flat",
        ReferenceLine::Line {
            intercept: -100.0,
            slope: 0.0,
        },
    );
    // Placed: an identity across the panel and a band inside it.
    figure.push_reference("identity", ReferenceLine::Identity);
    figure.push_reference("inside", ReferenceLine::VerticalBand { from: 2.0, to: 5.0 });
    let rendered = render(&figure, &light(&[]));
    assert_eq!(
        rendered.rendered_notes,
        [
            "band: the band is outside the scale",
            "vertical: the reference line is outside the scale",
            "flat: the reference line is outside the scale",
        ]
    );
    // The figure had no notes of its own: the facts found while drawing are still printed.
    let notes = group(&rendered.svg, "notes");
    assert!(
        notes.contains("3 more note lines in the figure&#39;s metadata"),
        "{notes}"
    );
    assert!(rendered.svg.contains("data-band=\"2-5\""));
}

#[test]
fn every_marker_shape_and_mark_geometry_draws_one_mark_per_row() {
    let mut figure = Figure::new("marks", Scale::continuous("x"), Scale::continuous("y"));
    figure
        .tables
        .push(table("t", &[1.0, 2.0, 3.0], &[1.0, 3.0, 2.0]));
    figure.tables.push(table("one", &[2.0], &[2.5]));
    for (id, role) in [
        ("excluded", SeriesRole::Excluded),
        ("event", SeriesRole::Event),
        ("dose", SeriesRole::Dose),
        ("reset", SeriesRole::Reset),
        ("aggregate", SeriesRole::Aggregate),
        ("censored", SeriesRole::Censored),
        ("missing", SeriesRole::Missing),
        ("other", SeriesRole::Other),
    ] {
        figure
            .layers
            .push(layer(id, role, Geom::Point, "t", Mapping::xy("x", "y")));
    }
    figure.layers.push(layer(
        "ticks",
        SeriesRole::Event,
        Geom::Tick,
        "t",
        Mapping::xy("x", "y"),
    ));
    figure.layers.push(layer(
        "arrows",
        SeriesRole::Dose,
        Geom::Tick,
        "t",
        Mapping::xy("x", "y"),
    ));
    figure.layers.push(layer(
        "vh",
        SeriesRole::Predicted,
        Geom::Step {
            direction: StepDirection::Vh,
        },
        "t",
        Mapping::xy("x", "y"),
    ));
    // A line through one point is a dot.
    figure.layers.push(layer(
        "lone",
        SeriesRole::Predicted,
        Geom::Line,
        "one",
        Mapping::xy("x", "y"),
    ));
    let svg = render(&figure, &light(&[])).svg;
    for id in [
        "excluded",
        "event",
        "dose",
        "reset",
        "aggregate",
        "censored",
        "missing",
        "other",
        "ticks",
        "arrows",
    ] {
        assert_eq!(rows_in(&svg, &format!("layer-{id}-all")), 3, "{id}");
    }
    // A vertical-first step: three points become five, each corner at the previous x.
    let vh = group(&svg, "layer-vh-all");
    assert_eq!(vh.matches("<path").count(), 1);
    let d = &vh[vh.find("<path d=\"").unwrap() + 9..];
    let d = &d[..d.find('"').unwrap()];
    let vertices: Vec<(f64, f64)> = d
        .split(['M', 'L'])
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            let mut it = s
                .split_whitespace()
                .map(|v| v.parse::<f64>().unwrap_or_else(|_| panic!("{d}")));
            (it.next().unwrap(), it.next().unwrap())
        })
        .collect();
    assert_eq!(vertices.len(), 5, "{d}");
    assert_eq!(vertices[1].0, vertices[0].0);
    assert_eq!(vertices[1].1, vertices[2].1);
    assert_eq!(vertices[3].0, vertices[2].0);
    let lone = group(&svg, "layer-lone-all");
    assert_eq!(lone.matches("<path").count(), 1);
}

#[test]
fn a_bar_without_neighbours_takes_a_bounded_width_and_on_a_log_scale_its_spacing() {
    let mut figure = Figure::new("bars", Scale::continuous("x"), Scale::continuous("y"));
    figure.tables.push(table("t", &[5.0], &[2.0]));
    figure.layers.push(layer(
        "bar",
        SeriesRole::Estimate,
        Geom::Bar {
            baseline: 0.0,
            width: None,
        },
        "t",
        Mapping::xy("x", "y"),
    ));
    let svg = render(&figure, &light(&[])).svg;
    assert!(
        group(&svg, "layer-bar-all").contains(" width=\"24\""),
        "{}",
        group(&svg, "layer-bar-all")
    );

    let mut figure = Figure::new(
        "bars",
        Scale::continuous("x").with_transform(Transform::Log10),
        Scale::continuous("y"),
    );
    figure
        .tables
        .push(table("t", &[1.0, 10.0, 100.0], &[2.0, 3.0, 1.0]));
    figure.layers.push(layer(
        "bar",
        SeriesRole::Estimate,
        Geom::Bar {
            baseline: 0.0,
            width: Some(0.5),
        },
        "t",
        Mapping::xy("x", "y"),
    ));
    let svg = render(&figure, &light(&[])).svg;
    let bars = group(&svg, "layer-bar-all");
    assert_eq!(bars.matches("<rect").count(), 3);
    // Equal spacing in log units: every bar is as wide as the others.
    let widths: Vec<&str> = bars
        .split(" width=\"")
        .skip(1)
        .map(|s| &s[..s.find('"').unwrap()])
        .collect();
    assert!(widths.windows(2).all(|w| w[0] == w[1]), "{widths:?}");
}

fn rectangle(id: &str) -> Layer {
    let mut l = layer(
        id,
        SeriesRole::Distribution,
        Geom::Rect,
        "r",
        Mapping {
            xmin: Some("x0".into()),
            xmax: Some("x1".into()),
            ymin: Some("y0".into()),
            ymax: Some("y1".into()),
            ..Mapping::default()
        },
    );
    l.opacity = Some(0.5);
    l
}

#[test]
fn a_region_drops_its_fill_or_outline_as_declared_and_an_occluding_one_paints_the_panel() {
    let mut figure = Figure::new("regions", Scale::continuous("x"), Scale::continuous("y"));
    figure.tables.push(
        DataTable::new("r")
            .with(Column::finite("x0", [0.0]))
            .with(Column::finite("x1", [1.0]))
            .with(Column::finite("y0", [0.0]))
            .with(Column::finite("y1", [1.0])),
    );
    figure
        .tables
        .push(table("p", &[0.0, 1.0, 1.0, 0.0], &[0.0, 0.0, 1.0, 1.0]));
    let mut outline_only = rectangle("outline_only");
    outline_only.opacity = Some(0.0);
    outline_only.outline_opacity = Some(0.4);
    let mut fill_only = rectangle("fill_only");
    fill_only.outline_opacity = Some(0.0);
    figure.layers.extend([outline_only, fill_only]);
    let mut ridge = layer(
        "ridge",
        SeriesRole::Distribution,
        Geom::Polygon,
        "p",
        Mapping::xy("x", "y"),
    );
    ridge.occlude = true;
    figure.layers.push(ridge);
    let theme = light(&[]);
    let svg = render(&figure, &theme).svg;
    let outline = group(&svg, "layer-outline_only-all");
    assert!(outline.contains("fill=\"none\""), "{outline}");
    assert!(outline.contains("stroke-opacity=\"0.4\""), "{outline}");
    let fill = group(&svg, "layer-fill_only-all");
    assert!(!fill.contains("stroke="), "{fill}");
    let ridge = group(&svg, "layer-ridge-all");
    assert!(
        ridge.contains(&format!("fill=\"{}\"", theme.theme.colors.panel)),
        "{ridge}"
    );
}

#[test]
fn an_empty_panel_says_so_annotations_land_in_their_panel_and_dropped_values_name_it() {
    let mut figure = Figure::new(
        "panels",
        Scale::continuous("x").with_transform(Transform::Sqrt),
        Scale::continuous("y"),
    );
    let dose = |codes: Vec<Option<u32>>| {
        Column::category(
            "dose",
            vec!["10 mg".into(), "50 mg".into(), "90 mg".into()],
            codes,
        )
    };
    figure.tables.push(
        table("t", &[1.0, 4.0, -1.0, 9.0], &[1.0, 2.0, 3.0, 4.0]).with(dose(vec![
            Some(0),
            Some(0),
            Some(1),
            Some(1),
        ])),
    );
    figure.layers.push(layer(
        "obs",
        SeriesRole::Observed,
        Geom::Point,
        "t",
        Mapping::xy("x", "y"),
    ));
    figure.facet = Some(Facet::Grid {
        rows: Some(FacetVariable {
            column: "dose".into(),
            label: "dose".into(),
            levels: vec!["10 mg".into(), "50 mg".into(), "90 mg".into()],
        }),
        cols: None,
        scales: FacetScales::Free,
        empty: EmptyPanels::Show,
    });
    let key = |level: &str| PanelKey(vec![("dose".into(), level.into())]);
    figure.annotations.push(Annotation {
        text: "only in 50 mg".into(),
        x: 4.0,
        y: 3.0,
        panel: Some(key("50 mg")),
    });
    figure.annotations.push(Annotation {
        text: "everywhere".into(),
        x: 1.0,
        y: 1.0,
        panel: None,
    });
    figure.annotations.push(Annotation {
        text: "never placed".into(),
        x: -4.0,
        y: 1.0,
        panel: None,
    });
    let rendered = render(&figure, &light(&[]));
    let svg = &rendered.svg;
    assert_eq!(svg.matches(">only in 50 mg<").count(), 1);
    assert_eq!(svg.matches(">everywhere<").count(), 3);
    assert!(!svg.contains(">never placed<"));
    assert_eq!(svg.matches(">no data in this panel<").count(), 1);
    assert!(
        rendered
            .rendered_notes
            .iter()
            .any(|n| n == "obs: 1 values not on the square-root x scale in panel dose = 50 mg"),
        "{:?}",
        rendered.rendered_notes
    );
    // The rows-only grid labels each row in a side strip.
    for level in ["10 mg", "50 mg", "90 mg"] {
        assert!(svg.contains(&format!(">{level}<")), "{level}");
    }
    assert!(svg.contains("rotate(90 "));
    assert!(group(svg, "notes").contains("panels by dose (rows)"));
}

#[test]
fn long_discrete_labels_are_angled() {
    let levels: Vec<String> = (0..6)
        .map(|i| format!("a rather long category name {i}"))
        .collect();
    let mut figure = Figure::new(
        "categories",
        Scale::Discrete {
            label: "group".into(),
            levels: levels.clone(),
        },
        Scale::continuous("y"),
    );
    figure.tables.push(
        DataTable::new("t")
            .with(Column::category(
                "g",
                levels.clone(),
                (0..6).map(|i| Some(i as u32)).collect(),
            ))
            .with(Column::finite("y", (0..6).map(|i| i as f64))),
    );
    figure.layers.push(layer(
        "obs",
        SeriesRole::Observed,
        Geom::Point,
        "t",
        Mapping::xy("g", "y"),
    ));
    let svg = render(&figure, &light(&[])).svg;
    assert_eq!(svg.matches("rotate(-40 ").count(), 6);
}

fn many_layers() -> Figure {
    let mut figure = Figure::new("legend", Scale::continuous("x"), Scale::continuous("y"));
    figure
        .tables
        .push(table("t", &[1.0, 2.0], &[1.0, 2.0]).with(Column::finite("value", [0.2, 0.8])));
    for i in 0..10 {
        figure.layers.push(layer(
            &format!("l{i}"),
            SeriesRole::Estimate,
            Geom::Point,
            "t",
            Mapping::xy("x", "y"),
        ));
        figure.layers[i].name = format!("a long legend entry name number {i}");
    }
    figure.layers[0].mapping.fill = Some("value".into());
    figure.fill = Some(ColorScale::Continuous {
        label: "exposure".into(),
        unit: Some("mg*h/L".into()),
        palette: PaletteKind::Sequential,
        limits: None,
        midpoint: None,
        transform: Transform::Linear,
        breaks: None,
        steps: None,
        out_of_range: None,
        numbers: None,
    });
    figure
}

#[test]
fn a_bottom_legend_wraps_its_entries_and_a_hidden_one_draws_nothing() {
    let figure = many_layers();
    let svg = render(&figure, &light(&[json!({"legend": "bottom"})])).svg;
    let legend = group(&svg, "legend");
    for i in 0..10 {
        assert!(legend.contains(&format!(">a long legend entry name number {i}<")));
    }
    assert!(legend.contains(">exposure (mg*h/L)<"), "{legend}");
    // Ten entries do not fit on one row: the entries take more than one baseline.
    let mut ys: Vec<&str> = legend
        .split("<text x=\"")
        .skip(1)
        .filter(|t| t.contains("legend entry"))
        .map(|t| {
            let y = &t[t.find("y=\"").unwrap() + 3..];
            &y[..y.find('"').unwrap()]
        })
        .collect();
    ys.dedup();
    assert!(ys.len() > 1, "{ys:?}");
    let right = render(&figure, &light(&[])).svg;
    assert!(group(&right, "legend").contains(">exposure (mg*h/L)<"));
    let hidden = render(&figure, &light(&[json!({"legend": "hidden"})])).svg;
    assert!(!hidden.contains("id=\"legend\""));
}

#[test]
fn every_footer_field_is_written_from_the_provenance_and_settings() {
    let mut figure = Figure::new("footer", Scale::continuous("x"), Scale::continuous("y"));
    figure.tables.push(table("t", &[1.0], &[1.0]));
    figure.layers.push(layer(
        "obs",
        SeriesRole::Observed,
        Geom::Point,
        "t",
        Mapping::xy("x", "y"),
    ));
    figure.provenance.model_id = Some("warfarin".into());
    figure.provenance.endpoint = Some("DV".into());
    figure.provenance.subject = Some("s01".into());
    figure.provenance.project_revision = Some("rev:abc".into());
    figure.provenance.objective = Some("200 replicates".into());
    let theme = light(&[json!({"footer": {"fields": [
        "title", "model", "run", "revision", "endpoint", "objective", "status", "figure_id",
        "software"
    ]}})]);
    let settings = RenderSettings {
        status: Some("draft".into()),
        software: "mantra 9.9".into(),
        ..RenderSettings::default()
    };
    let svg = render_svg(&figure, &theme, &settings).unwrap().svg;
    let footer = group(&svg, "footer");
    for part in [
        "model warfarin",
        "revision rev:abc",
        "endpoint DV, subject s01",
        "200 replicates",
        "draft",
        "mantra 9.9",
    ] {
        assert!(footer.contains(part), "{part}: {footer}");
    }
    assert!(!footer.contains("run "));
    figure.provenance.endpoint = None;
    figure.provenance.model_id = None;
    let svg = render_svg(&figure, &theme, &settings).unwrap().svg;
    let footer = group(&svg, "footer");
    assert!(footer.contains("subject s01"), "{footer}");
    assert!(!footer.contains("model"), "{footer}");
}

/// The value of attribute `name` on a one-element line.
fn attr<'a>(line: &'a str, name: &str) -> &'a str {
    let key = format!(" {name}=\"");
    let start = line
        .find(&key)
        .unwrap_or_else(|| panic!("no {name} in {line}"))
        + key.len();
    &line[start..start + line[start..].find('"').unwrap()]
}

fn number(line: &str, name: &str) -> f64 {
    attr(line, name).parse().unwrap()
}

/// The first panel's clip rectangle: (x, y, width, height).
fn clip(svg: &str) -> (f64, f64, f64, f64) {
    let line = svg
        .lines()
        .find(|l| l.contains("<clipPath id=\"clip-0\">"))
        .unwrap();
    let rect = &line[line.find("<rect").unwrap()..];
    (
        number(rect, "x"),
        number(rect, "y"),
        number(rect, "width"),
        number(rect, "height"),
    )
}

#[test]
fn a_declared_bar_width_is_in_x_units() {
    let bars = |width: f64| {
        let mut figure = Figure::new("bars", Scale::continuous("x"), Scale::continuous("y"));
        figure
            .tables
            .push(table("t", &[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]));
        figure.layers.push(layer(
            "bar",
            SeriesRole::Estimate,
            Geom::Bar {
                baseline: 0.0,
                width: Some(width),
            },
            "t",
            Mapping::xy("x", "y"),
        ));
        render(&figure, &light(&[])).svg
    };
    for width in [0.25, 0.5] {
        let svg = bars(width);
        let (_, _, panel_w, _) = clip(&svg);
        let rects: Vec<&str> = group(&svg, "layer-bar-all")
            .lines()
            .filter(|l| l.contains("data-row="))
            .collect();
        assert_eq!(rects.len(), 3);
        // The x domain is the data's 1 to 3 padded by 5% each side: 2.2 units.
        for rect in rects {
            assert!(
                (number(rect, "width") - width / 2.2 * panel_w).abs() < 0.02,
                "{width}: {rect}"
            );
        }
    }
}

#[test]
fn a_row_or_an_interval_end_without_a_value_draws_no_mark() {
    let mut figure = Figure::new("gaps", Scale::continuous("x"), Scale::continuous("y"));
    let some = |v: [f64; 5], hole: usize| -> Vec<Option<f64>> {
        v.iter()
            .enumerate()
            .map(|(i, x)| (i != hole).then_some(*x))
            .collect()
    };
    figure.tables.push(
        DataTable::new("t")
            .with(Column::finite("x", [1.0, 2.0, 3.0, 4.0, 5.0]))
            .with(Column::number("y", some([1.0, 2.0, 3.0, 4.0, 5.0], 2)))
            .with(Column::number("xmin", some([0.5, 1.5, 2.5, 3.5, 4.5], 1)))
            .with(Column::number("xmax", some([1.5, 2.5, 3.5, 4.5, 5.5], 2)))
            .with(Column::number("ymin", some([0.5, 1.5, 2.5, 3.5, 4.5], 3)))
            .with(Column::number("ymax", some([1.5, 2.5, 3.5, 4.5, 5.5], 4)))
            .with(Column::text(
                "label",
                ColumnRole::Label,
                vec![
                    Some("a".into()),
                    None,
                    Some("c".into()),
                    Some("d".into()),
                    Some("e".into()),
                ],
            )),
    );
    let interval = Mapping {
        xmin: Some("xmin".into()),
        xmax: Some("xmax".into()),
        ymin: Some("ymin".into()),
        ymax: Some("ymax".into()),
        ..Mapping::xy("x", "y")
    };
    figure.layers.push(layer(
        "est",
        SeriesRole::Estimate,
        Geom::Point,
        "t",
        interval.clone(),
    ));
    figure.layers[0].interval = Some(IntervalDefinition::described("a 90% interval"));
    let bar = Geom::Bar {
        baseline: 0.0,
        width: None,
    };
    figure.layers.push(layer(
        "bar",
        SeriesRole::Estimate,
        bar,
        "t",
        Mapping::xy("x", "y"),
    ));
    figure.layers.push(layer(
        "tick",
        SeriesRole::Observed,
        Geom::Tick,
        "t",
        Mapping::xy("x", "y"),
    ));
    figure.layers.push(layer(
        "rect",
        SeriesRole::Estimate,
        Geom::Rect,
        "t",
        Mapping {
            x: None,
            y: None,
            ..interval
        },
    ));
    figure.layers.push(layer(
        "text",
        SeriesRole::Observed,
        Geom::Text,
        "t",
        Mapping {
            label: Some("label".into()),
            ..Mapping::xy("x", "y")
        },
    ));
    let svg = render(&figure, &light(&[])).svg;
    let drawn = |id: &str, needle: &str| -> Vec<String> {
        group(&svg, &format!("layer-{id}-all"))
            .lines()
            .filter(|l| l.contains(needle))
            .map(|l| attr(l, "data-row").to_string())
            .collect()
    };
    // A whisker needs both ends on each axis it spans: row 1 has no xmin, 2 no xmax, 3 no ymin
    // and 4 no ymax.
    assert_eq!(drawn("est", "data-part=\"interval\""), ["0"]);
    // The mark needs its own position: row 2 has no y.
    assert_eq!(drawn("bar", "data-row="), ["0", "1", "3", "4"]);
    assert_eq!(drawn("tick", "data-row="), ["0", "1", "3", "4"]);
    // A rectangle needs its four sides.
    assert_eq!(drawn("rect", "data-row="), ["0"]);
    // Text needs its position and its label.
    let texts = group(&svg, "layer-text-all");
    for label in [">a<", ">d<", ">e<"] {
        assert!(texts.contains(label), "{texts}");
    }
    assert!(!texts.contains(">c<"), "{texts}");
    assert_eq!(texts.matches("<text ").count(), 3);
}

#[test]
fn a_reference_on_a_discrete_scale_is_said_and_not_drawn() {
    let discrete = |levels: [&str; 2]| Scale::Discrete {
        label: "arm".into(),
        levels: levels.map(String::from).to_vec(),
    };
    let mut figure = Figure::new("discrete", discrete(["a", "b"]), discrete(["c", "d"]));
    for (id, line) in [
        ("v", ReferenceLine::Vertical { x: 1.0 }),
        ("h", ReferenceLine::Horizontal { y: 1.0 }),
    ] {
        figure.layers.push(Layer::new(
            id,
            id,
            SeriesRole::Reference,
            Geom::Reference { line },
        ));
    }
    let rendered = render(&figure, &light(&[]));
    for id in ["v", "h"] {
        assert!(
            rendered
                .rendered_notes
                .iter()
                .any(|n| *n == format!("{id}: the reference line is outside the scale")),
            "{:?}",
            rendered.rendered_notes
        );
        assert!(!rendered.svg.contains(&format!("id=\"layer-{id}-all\"")));
    }
    // Every level still labels its axis though no row places anything on it.
    for level in ["a", "b", "c", "d"] {
        assert!(rendered.svg.contains(&format!(">{level}<")), "{level}");
    }
}

#[test]
fn x_ticks_are_thinned_until_their_labels_fit_a_narrow_panel() {
    let mut figure = Figure::new("ticks", Scale::continuous("x"), Scale::continuous("y"));
    figure
        .tables
        .push(table("t", &[1234.0, 1234.1], &[0.0, 1.0]));
    figure.layers.push(layer(
        "obs",
        SeriesRole::Observed,
        Geom::Point,
        "t",
        Mapping::xy("x", "y"),
    ));
    let theme = light(&[]);
    let x_labels = |width: f64| -> (Vec<(String, f64)>, f64) {
        let settings = RenderSettings {
            width,
            ..RenderSettings::default()
        };
        let svg = render_svg(&figure, &theme, &settings).unwrap().svg;
        let (_, top, panel_w, panel_h) = clip(&svg);
        let labels = svg
            .lines()
            .filter(|l| l.starts_with("    <text ") || l.starts_with("      <text "))
            .filter(|l| l.contains("text-anchor=\"middle\""))
            .filter(|l| number(l, "y") > top + panel_h && number(l, "y") < top + panel_h + 30.0)
            .map(|l| {
                let t = &l[l.find('>').unwrap() + 1..l.rfind("</text>").unwrap()];
                (t.to_string(), number(l, "font-size"))
            })
            .collect();
        (labels, panel_w)
    };
    // Across widths every axis keeps at least two ticks and, on a panel wide enough for three,
    // labels that fit it; at some widths the panel's own target, a tick per 70 pixels, would not
    // have fit.
    let mut thinned = 0;
    for width in (300..=900).step_by(25) {
        let (labels, panel_w) = x_labels(width as f64);
        assert!(labels.len() >= 2, "{width}: {labels:?}");
        let needed: f64 = labels
            .iter()
            .map(|(l, size)| text::width(l, *size, false) + 10.0)
            .sum();
        // Below a panel of three targets the two-tick floor wins over the fit.
        assert!(
            panel_w < 210.0 || needed <= panel_w,
            "{width}: {needed} > {panel_w}"
        );
        if labels.len() < (panel_w / 70.0).clamp(2.0, 10.0) as usize {
            thinned += 1;
        }
    }
    assert!(thinned > 0);
}

#[test]
fn values_off_a_log_y_scale_are_counted_in_their_panel() {
    let mut figure = Figure::new(
        "panels",
        Scale::continuous("x"),
        Scale::continuous("y").with_transform(Transform::Log10),
    );
    let arm =
        |codes: Vec<Option<u32>>| Column::category("arm", vec!["a".into(), "b".into()], codes);
    figure.tables.push(
        table("t", &[1.0, 2.0, 3.0, 4.0], &[1.0, 2.0, -3.0, 4.0]).with(arm(vec![
            Some(0),
            Some(0),
            Some(1),
            Some(1),
        ])),
    );
    figure.layers.push(layer(
        "obs",
        SeriesRole::Observed,
        Geom::Point,
        "t",
        Mapping::xy("x", "y"),
    ));
    figure.facet = Some(Facet::Wrap {
        variables: vec![FacetVariable {
            column: "arm".into(),
            label: "arm".into(),
            levels: vec!["a".into(), "b".into()],
        }],
        columns: 2,
        scales: FacetScales::Fixed,
        empty: EmptyPanels::Show,
    });
    let rendered = render(&figure, &light(&[]));
    assert_eq!(
        rendered
            .rendered_notes
            .iter()
            .filter(|n| n.contains("not on the log10 y scale"))
            .collect::<Vec<_>>(),
        ["obs: 1 values not on the log10 y scale in panel arm = b"]
    );
}

/// Draws a vertical line at the payload's `x` through the panel's own placement.
struct Probe;

impl ExtensionDrawer for Probe {
    fn capability(&self) -> &str {
        "probe/v1"
    }

    fn draw(
        &self,
        payload: &serde_json::Value,
        panel: &PanelGeometry,
        _theme: &Theme,
    ) -> Result<Vec<Element>, String> {
        let x = payload["x"].as_f64().ok_or("no x")?;
        let px = panel.px(x).ok_or("not on the scale")?;
        Ok(vec![Element::Path {
            d: polyline(&[(px, panel.y), (px, panel.y + panel.h)]),
            fill: None,
            stroke: Some(Stroke::solid("#000000", 1.0)),
            data: vec![("probe".into(), format!("{x}"))],
        }])
    }
}

#[test]
fn an_extension_drawer_places_its_marks_with_the_panels_x_scale() {
    let probe = |reverse: bool, x: f64| {
        let mut figure = Figure::new(
            "probe",
            Scale::continuous("x").with_reverse(reverse),
            Scale::continuous("y"),
        );
        figure.tables.push(table("t", &[0.0, 10.0], &[0.0, 1.0]));
        figure.layers.push(layer(
            "obs",
            SeriesRole::Observed,
            Geom::Point,
            "t",
            Mapping::xy("x", "y"),
        ));
        for (capability, required) in [("probe/v1", true), ("absent/v1", false)] {
            figure.extensions.push(Extension {
                capability: capability.into(),
                required,
                payload: json!({ "x": x }),
            });
        }
        let svg = render_svg_with(&figure, &light(&[]), &RenderSettings::default(), &[&Probe])
            .unwrap()
            .svg;
        // An optional capability with no drawer is passed over.
        assert!(!svg.contains("extension-absent"));
        let line = group(&svg, "extension-probe-v1-all")
            .lines()
            .find(|l| l.contains("data-probe="))
            .unwrap()
            .to_string();
        let d = attr(&line, "d");
        let drawn: f64 = d[1..].split_whitespace().next().unwrap().parse().unwrap();
        (drawn, clip(&svg))
    };
    // The domain is 0 to 10 padded by 5% each side: 5 is the middle, 0 is 1/22 in from its end.
    let (middle, (x, _, w, _)) = probe(false, 5.0);
    assert!((middle - (x + w / 2.0)).abs() < 0.02, "{middle} {x} {w}");
    let (low, (x, _, w, _)) = probe(false, 0.0);
    assert!((low - (x + w / 22.0)).abs() < 0.02, "{low}");
    let (reversed, (x, _, w, _)) = probe(true, 0.0);
    assert!(
        (reversed - (x + w * 21.0 / 22.0)).abs() < 0.02,
        "{reversed}"
    );
}

#[test]
fn a_bottom_legend_without_a_fill_scale_keeps_no_room_for_a_key() {
    let mut figure = many_layers();
    let bottom = light(&[json!({"legend": "bottom"})]);
    let with_key = render(&figure, &bottom).svg;
    figure.fill = None;
    figure.layers[0].mapping.fill = None;
    let without = render(&figure, &bottom).svg;
    assert!(!group(&without, "legend").contains("exposure"));
    assert!(!group(&without, "legend").contains("<rect "));
    // The panel takes back the row the key would have used.
    let (h_with, h_without) = (clip(&with_key).3, clip(&without).3);
    assert!(h_without > h_with, "{h_without} <= {h_with}");
}

/// Every panel clip rectangle: (x, y, width, height), in panel order.
fn clips(svg: &str) -> Vec<(f64, f64, f64, f64)> {
    svg.lines()
        .filter(|l| l.contains("<clipPath id=\"clip-"))
        .map(|line| {
            let rect = &line[line.find("<rect").unwrap()..];
            (
                number(rect, "x"),
                number(rect, "y"),
                number(rect, "width"),
                number(rect, "height"),
            )
        })
        .collect()
}

#[test]
fn an_equal_aspect_draws_a_unit_of_x_as_long_as_a_unit_of_y_and_centres_the_block() {
    let theme = light(&[]);
    // Data spans of 10 by 1 (padded alike, so 11 by 1.1) and 1 by 10: one panel wide and
    // short, one narrow and tall, each as large as the space allows along one side.
    for (xs, ys, wide) in [
        ([0.0, 10.0], [0.0, 1.0], true),
        ([0.0, 1.0], [0.0, 10.0], false),
    ] {
        let mut figure = Figure::new("aspect", Scale::continuous("x"), Scale::continuous("y"));
        figure.tables.push(table("t", &xs, &ys));
        figure.layers.push(layer(
            "obs",
            SeriesRole::Observed,
            Geom::Point,
            "t",
            Mapping::xy("x", "y"),
        ));
        let free = render(&figure, &theme).svg;
        assert!(!free.contains("data-aspect"));
        let (fx, fy, fw, fh) = clip(&free);
        figure.aspect = Some(Aspect::Equal);
        let svg = render(&figure, &theme).svg;
        let (x, y, w, h) = clip(&svg);
        let ratio = (xs[1] - xs[0]) / (ys[1] - ys[0]);
        assert!(
            (w / h - ratio).abs() < 0.02 * ratio,
            "{w} x {h}, wanted {ratio}:1"
        );
        if wide {
            assert!((w - fw).abs() < 0.02 && h < fh, "{w} {h} against {fw} {fh}");
            assert!(
                ((y + h / 2.0) - (fy + fh / 2.0)).abs() < 0.02,
                "centred vertically"
            );
        } else {
            assert!((h - fh).abs() < 0.02 && w < fw, "{w} {h} against {fw} {fh}");
            assert!(
                ((x + w / 2.0) - (fx + fw / 2.0)).abs() < 0.02,
                "centred horizontally"
            );
        }
        let k: f64 = attr(
            svg.lines()
                .find(|l| l.contains("data-aspect=\"equal\""))
                .unwrap(),
            "data-pixels-per-unit",
        )
        .parse()
        .unwrap();
        assert!((k - w / ((xs[1] - xs[0]) * 1.1)).abs() < 0.01, "{k}");
        // The axis titles stay centred on the panel they title.
        let x_title = svg
            .lines()
            .find(|l| l.contains(">x</text>"))
            .expect("x title");
        assert!((number(x_title, "x") - (x + w / 2.0)).abs() < 0.02);
        let y_title = svg
            .lines()
            .find(|l| l.contains(">y</text>"))
            .expect("y title");
        assert!((number(y_title, "y") - (y + h / 2.0)).abs() < 0.02);
        assert!(
            number(y_title, "x") < x,
            "the y title stays left of the panel"
        );
    }
}

#[test]
fn an_equal_aspect_holds_in_every_panel_of_a_fixed_facet_and_reads_declared_limits() {
    let mut figure = Figure::new(
        "facets",
        Scale::Continuous {
            label: "x".into(),
            unit: None,
            transform: Transform::Linear,
            limits: Some([-1.0, 1.0]),
            breaks: None,
            reverse: false,
            numbers: None,
        },
        Scale::Continuous {
            label: "y".into(),
            unit: None,
            transform: Transform::Linear,
            limits: Some([-2.0, 2.0]),
            breaks: None,
            reverse: true,
            numbers: None,
        },
    );
    figure.tables.push(
        table("t", &[0.0, 0.5, -0.5], &[0.0, 1.0, -1.0]).with(Column::category(
            "arm",
            vec!["a".into(), "b".into(), "c".into()],
            vec![Some(0), Some(1), Some(2)],
        )),
    );
    figure.layers.push(layer(
        "obs",
        SeriesRole::Observed,
        Geom::Point,
        "t",
        Mapping::xy("x", "y"),
    ));
    figure.facet = Some(Facet::Wrap {
        variables: vec![FacetVariable {
            column: "arm".into(),
            label: "arm".into(),
            levels: vec!["a".into(), "b".into(), "c".into()],
        }],
        columns: 3,
        scales: FacetScales::Fixed,
        empty: EmptyPanels::Show,
    });
    figure.aspect = Some(Aspect::Equal);
    let svg = render(&figure, &light(&[])).svg;
    let panels = clips(&svg);
    assert_eq!(panels.len(), 3);
    for (_, _, w, h) in &panels {
        // Declared limits are not padded: 2 by 4.
        assert!((h / w - 2.0).abs() < 0.01, "{w} x {h}");
    }
    assert_eq!(svg.matches("data-aspect=\"equal\"").count(), 3);
}

/// An error-bar layer's legend entry is a whisker, as it is drawn, never the disc a point would
/// be (issue #329's fitted view, whose band read as a dot in the legend).
#[test]
fn an_error_bar_layer_is_a_whisker_in_the_legend() {
    let mut figure = Figure::new("bands", Scale::continuous("x"), Scale::continuous("y"));
    figure.tables.push(
        table("t", &[1.0, 2.0], &[1.0, 2.0])
            .with(Column::finite("lower", [0.5, 1.5]))
            .with(Column::finite("upper", [1.5, 2.5])),
    );
    figure.layers.push(layer(
        "observed",
        SeriesRole::Observed,
        Geom::Point,
        "t",
        Mapping::xy("x", "y"),
    ));
    let mut bars = layer(
        "band",
        SeriesRole::SimulatedStatistic,
        Geom::ErrorBar,
        "t",
        Mapping {
            x: Some("x".into()),
            ymin: Some("lower".into()),
            ymax: Some("upper".into()),
            ..Mapping::default()
        },
    );
    bars.interval = Some(IntervalDefinition::described("a declared band"));
    figure.layers.push(bars);
    let svg = render(&figure, &light(&[])).svg;
    let legend = group(&svg, "legend");
    assert!(legend.contains(">band<"), "{legend}");
    let paths: Vec<&str> = legend
        .split("<path d=\"")
        .skip(1)
        .map(|p| &p[..p.find('"').unwrap()])
        .collect();
    // One disc, the point's (drawn as arcs), and one whisker: a shaft and two caps.
    assert_eq!(
        paths.iter().filter(|d| d.contains(" a ")).count(),
        1,
        "{legend}"
    );
    assert!(
        paths
            .iter()
            .any(|d| !d.contains(" a ") && d.matches('M').count() == 3),
        "{legend}"
    );
}
