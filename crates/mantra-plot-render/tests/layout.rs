//! The layout's less travelled branches: references a scale cannot place are said (and still
//! printed when they overflow the notes' space), every marker shape and geometry draws one mark
//! per row, region opacities, empty panels and annotations, rows-only grids, angled discrete
//! labels, the bottom and hidden legends, and every footer field.

use mantra_plot_render::{render_svg, RenderSettings, Rendered};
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
