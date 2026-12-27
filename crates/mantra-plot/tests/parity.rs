//! Terminal and high-resolution semantic parity (issue #87): every builder's figure, drawn by
//! the terminal's flat view and by the SVG renderer, shows the same marks per layer, the same
//! intervals and the same notes, panel by panel. A layer the terminal does not draw (a segment,
//! a text or a polygon layer) says so in the terminal's notes and is drawn on the SVG.
//!
//! Every input is frozen: `validation/plotting/fixtures/` (copies the plotting study reads),
//! `tests/fixtures/` (a copy of the error-handling study's partial simulation; the original is
//! rewritten by `just validation`), the predictive summaries, or data built here.

#[path = "support/predictive.rs"]
mod predictive;

use mantra_engine::diagnostics::PopulationDiagnostics;
use mantra_engine::SimulationReport;
use mantra_plot::comparison::{
    estimate_differences, information_spectrum, EstimatePoint, EstimateRow, SpectrumRun,
};
use mantra_plot::diagnostics::{eta_shrinkage, residuals, ResidualAxis, ResidualKind};
use mantra_plot::distribution::{self, Group};
use mantra_plot::nca::{percentiles_figure, statistics_figure};
use mantra_plot::simulation::{simulated_observations, SampledValue};
use mantra_plot::stat::{
    Bins, BoxRequest, Closed, DensityRequest, HistogramRequest, Normalization,
};
use mantra_plot::timeline::{event_timeline, observations_vs_time};
use mantra_plot::vpc::{vpc_figure, VpcFigure};
use mantra_plot::vpc_derived::derived_figure;
use mantra_plot::vpc_discrete::{categorical_figure, survival_figure};
use mantra_plot::{Figure, Geom, GroupLayout, PanelKey, Scale};
use mantra_plot_render::{render_svg, RenderSettings};
use mantra_plot_spec::theme::resolve;
use mantra_plot_spec::v1alpha1::Series;
use mantra_plot_spec::Theme;
use std::collections::BTreeSet;
use std::path::Path;

fn root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read<T: serde::de::DeserializeOwned>(path: &str) -> T {
    serde_json::from_slice(&std::fs::read(root().join(path)).unwrap()).unwrap()
}

fn groups() -> Vec<Group> {
    let wave = |offset: f64, amplitude: f64, rate: f64| -> Vec<f64> {
        (0..40)
            .map(|i| {
                offset + amplitude * mantra_types::math::sin(i as f64 * rate) + (i % 5) as f64 * 0.2
            })
            .collect()
    };
    vec![
        Group::new("10 mg", wave(4.0, 1.5, 0.7)),
        Group::new("50 mg", wave(9.0, 2.5, 0.43)),
    ]
}

fn figures() -> Vec<Figure> {
    let events = mantra_data::load_event_document(
        &std::fs::read(root().join("fixtures/one_compartment_oral.events.json")).unwrap(),
    )
    .unwrap()
    .document;
    let diagnostics: PopulationDiagnostics =
        read("validation/plotting/fixtures/golden_bundle/diagnostics.json");
    let simulation: SimulationReport =
        read("validation/plotting/fixtures/oral_simulation_replicates.json");
    let partial: SimulationReport =
        read("crates/mantra-plot/tests/fixtures/simulation_partial_success.json");
    let point = |estimate: f64, sd: Option<f64>, interval: Option<(f64, f64)>| EstimatePoint {
        estimate,
        standard_deviation: sd,
        interval,
    };
    let rows = vec![
        EstimateRow {
            parameter: "CL".into(),
            reference: point(1.0, Some(0.1), Some((0.8, 1.2))),
            candidates: vec![Some(point(1.1, Some(0.1), Some((0.9, 1.3))))],
        },
        EstimateRow {
            parameter: "V".into(),
            reference: point(10.0, Some(1.0), None),
            candidates: vec![None],
        },
    ];
    let value = Scale::continuous("Cmax").with_unit(Some("mg/L".into()));
    let density = DensityRequest {
        boundary: mantra_plot::stat::Boundary::Reflect {
            lower: Some(0.0),
            upper: None,
        },
        ..DensityRequest::default()
    };
    let histogram = HistogramRequest {
        bins: Bins::Sturges,
        closed: Closed::Left,
        normalization: Normalization::Density,
    };
    let vpc_options = VpcFigure {
        x_unit: Some("h".into()),
        y_unit: Some("mg/L".into()),
        points: true,
        ..VpcFigure::default()
    };
    let cells: Vec<(String, String, Option<f64>)> = ["CL", "V"]
        .iter()
        .flat_map(|c| {
            ["CL", "V"].iter().map(move |r| {
                (
                    c.to_string(),
                    r.to_string(),
                    Some(if c == r { 1.0 } else { 0.4 }),
                )
            })
        })
        .collect();
    let levels = vec!["CL".to_string(), "V".to_string()];
    let derived: mantra_predictive_check::derived::DerivedMetricVpcSummary =
        predictive::load("derived.json");
    let nca: mantra_predictive_check::nca::NcaCheckSummary =
        predictive::load("nca_first_dose.json");
    let mut figures = vec![
        event_timeline(&events, None),
        observations_vs_time(&events, None),
        residuals(&diagnostics, ResidualKind::Cwres, ResidualAxis::Time, None),
        residuals(
            &diagnostics,
            ResidualKind::Npde,
            ResidualAxis::Prediction,
            None,
        ),
        eta_shrinkage(&diagnostics),
        simulated_observations(
            &simulation,
            None,
            None,
            SampledValue::Observations,
            GroupLayout::Panels,
        )
        .unwrap(),
        simulated_observations(
            &partial,
            None,
            None,
            SampledValue::Observations,
            GroupLayout::Panels,
        )
        .unwrap(),
        estimate_differences("a", &["b"], &rows, Some("90% draw interval"), None),
        information_spectrum(
            &[SpectrumRun {
                name: "a".into(),
                operator: "expected".into(),
                chart: "log".into(),
                eigenvalues: vec![10.0, 1.0, 1e-3],
                signs: vec![],
                numerical_rank: 3,
                rank_tolerance: 1e-9,
                outcome: "full rank".into(),
            }],
            1e-10,
        ),
        // Ribbons, step functions and region layers.
        vpc_figure(&predictive::load("vpc_edges_tad.json"), &vpc_options),
        vpc_figure(
            &predictive::load("vpc_binless_aqr_stratified.json"),
            &vpc_options,
        ),
        survival_figure(
            &predictive::load("survival_stratified.json"),
            GroupLayout::Panels,
        ),
        survival_figure(
            &predictive::load("survival_stratified.json"),
            GroupLayout::Overlay,
        ),
        categorical_figure(
            &predictive::load("categorical_counts_kernel.json"),
            GroupLayout::Panels,
        ),
        distribution::histogram(
            "Cmax",
            value.clone(),
            &groups(),
            &histogram,
            GroupLayout::Panels,
        )
        .unwrap(),
        distribution::density(
            "Cmax",
            value.clone(),
            &groups(),
            &density,
            GroupLayout::Overlay,
        )
        .unwrap(),
        distribution::ecdf("Cmax", value.clone(), &groups(), GroupLayout::Overlay).unwrap(),
        distribution::boxes("Cmax", value.clone(), &groups(), &BoxRequest::default()).unwrap(),
        distribution::violins("Cmax", value.clone(), &groups(), &density).unwrap(),
        distribution::tiles(
            "Correlation",
            Scale::Discrete {
                label: "parameter".into(),
                levels: levels.clone(),
            },
            Scale::Discrete {
                label: "parameter".into(),
                levels,
            },
            distribution::correlation_scale("correlation"),
            &cells,
            2,
        ),
        distribution::tornado(
            "Sensitivity",
            "AUC",
            100.0,
            "AUC at the 5th and 95th percentile of each parameter",
            &[("CL".into(), 80.0, 125.0), ("V".into(), 95.0, 104.0)],
        ),
        distribution::paired(
            "Paired",
            value,
            "day 1",
            "day 7",
            &[("1".into(), 4.0, 6.0), ("2".into(), 5.0, 5.5)],
        ),
        statistics_figure(&nca, 1).unwrap(),
        percentiles_figure(&nca, 10).unwrap(),
    ];
    // Every view of a derived-metric check: series, incidence, responder shares, whiskers.
    for index in 0..derived.views.len() {
        figures.push(derived_figure(&derived, index, GroupLayout::Panels).unwrap());
    }
    figures
}

/// The renderer's name for a panel in a layer's group id.
fn panel_slug(key: &PanelKey) -> String {
    if key.0.is_empty() {
        return "all".into();
    }
    key.0
        .iter()
        .map(|(_, l)| {
            l.chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("-")
}

/// The element lines of a layer's group in one panel, or `None` when the SVG has no such group.
fn svg_layer<'a>(svg: &'a str, layer: &str, panel: &str) -> Option<Vec<&'a str>> {
    let open = format!("id=\"layer-{layer}-{panel}\"");
    let start = svg.find(&open)?;
    let end = start + svg[start..].find("</g>").unwrap();
    Some(svg[start..end].lines().skip(1).map(str::trim).collect())
}

fn marks(lines: &[&str]) -> usize {
    lines
        .iter()
        .filter(|l| l.contains("data-row=") && !l.contains("data-part=\"interval\""))
        .count()
}

fn intervals(lines: &[&str]) -> usize {
    lines
        .iter()
        .filter(|l| l.contains("data-part=\"interval\""))
        .count()
}

/// The `d` of every path, split into the closed regions and the open polylines.
fn paths<'a>(lines: &[&'a str]) -> (Vec<&'a str>, Vec<&'a str>) {
    let ds = lines.iter().filter_map(|l| {
        let l = l.strip_prefix("<path d=\"")?;
        Some(&l[..l.find('"').unwrap()])
    });
    ds.partition(|d| d.ends_with('Z'))
}

/// The vertices of a path written by `polyline`/`polygon`.
fn vertices(d: &str) -> usize {
    d.split_whitespace()
        .filter(|t| t.starts_with('M') || t.starts_with('L'))
        .count()
}

fn finite(series: &[&Series]) -> usize {
    series
        .iter()
        .flat_map(|s| &s.points)
        .filter(|p| p.x.is_finite() && p.y.is_finite())
        .count()
}

/// Rows of a two-edge ribbon whose x and both edges are finite.
fn finite_pairs(series: &[&Series]) -> usize {
    series
        .chunks(2)
        .map(|pair| {
            pair[0]
                .points
                .iter()
                .zip(&pair[1].points)
                .filter(|(a, b)| a.x.is_finite() && a.y.is_finite() && b.y.is_finite())
                .count()
        })
        .sum()
}

/// The rows of a layer's table in a panel.
fn rows_in_panel(figure: &Figure, layer: &mantra_plot::Layer, panel: &PanelKey) -> usize {
    layer
        .table
        .as_ref()
        .and_then(|t| figure.table(t))
        .map_or(0, |table| {
            (0..table.rows())
                .filter(|&r| figure.row_in_panel(table, r, panel))
                .count()
        })
}

/// How many series the flat view writes for a layer in a panel: one per group (two, the
/// edges, for a ribbon), one for a rectangle or whisker layer, none for a layer it does not draw.
/// Reference lines come last, after every other layer's.
fn flat_series_count(figure: &Figure, layer: &mantra_plot::Layer, panel: &PanelKey) -> usize {
    let Some(table) = layer.table.as_ref().and_then(|t| figure.table(t)) else {
        return 0;
    };
    let groups = match layer.mapping.group.as_ref().and_then(|g| table.column(g)) {
        None => 1,
        Some(column) => (0..table.rows())
            .filter(|&r| figure.row_in_panel(table, r, panel))
            .map(|r| column.values.text_at(r))
            .collect::<BTreeSet<_>>()
            .len(),
    };
    match layer.geom {
        Geom::Point
        | Geom::Line
        | Geom::Step { .. }
        | Geom::Area { .. }
        | Geom::Tick
        | Geom::Bar { .. } => groups,
        Geom::Ribbon => 2 * groups,
        Geom::ErrorBar | Geom::Rect => 1,
        _ => 0,
    }
}

#[test]
fn the_terminal_view_and_the_svg_show_the_same_marks_intervals_and_notes() {
    let theme = resolve(&Theme::light(), &[]).unwrap();
    let (mut marks_compared, mut whiskers_compared, mut vertices_compared) = (0, 0, 0);
    let mut drawn_only_on_svg = 0;
    let mut geoms = BTreeSet::new();
    for figure in figures() {
        let title = figure.title.clone();
        assert!(
            figure.problems(&[]).is_empty(),
            "{title}: {:?}",
            figure.problems(&[])
        );
        let rendered = render_svg(&figure, &theme, &RenderSettings::default()).unwrap();
        let svg = &rendered.svg;
        for panel in figure.panels() {
            let slug = panel_slug(&panel);
            let flat = figure.flatten(&panel);
            let mut next = flat.series.iter();
            for layer in figure.layers.iter().filter(|l| l.attached_to.is_none()) {
                let at = format!("{title} [{slug}]: {} ({})", layer.name, layer.geom.name());
                let series: Vec<&Series> = next
                    .by_ref()
                    .take(flat_series_count(&figure, layer, &panel))
                    .collect();
                for s in &series {
                    assert!(s.name.starts_with(&layer.name), "{at}: series {}", s.name);
                }
                let lines = svg_layer(svg, &layer.id, &slug);
                let in_panel = series.iter().any(|s| !s.points.is_empty())
                    || series.iter().any(|s| s.uncertainty.is_some());
                geoms.insert(layer.geom.name());
                match &layer.geom {
                    Geom::Reference { .. } => {
                        // Drawn across the panel in both views, as a bare path on the SVG (no
                        // layer group); the terminal's series comes after every other layer's.
                        assert!(lines.is_none(), "{at}");
                        continue;
                    }
                    Geom::Segment | Geom::Text | Geom::Polygon => {
                        let note = format!(
                            "{}: a {} layer is not drawn in this view",
                            layer.name,
                            layer.geom.name()
                        );
                        let rows = rows_in_panel(&figure, layer, &panel);
                        if rows == 0 {
                            continue;
                        }
                        assert!(flat.notes.contains(&note), "{at}: {:?}", flat.notes);
                        let lines = lines.unwrap_or_default();
                        match layer.geom {
                            Geom::Segment => assert_eq!(marks(&lines), rows, "{at}"),
                            Geom::Text => assert_eq!(
                                lines.iter().filter(|l| l.starts_with("<text")).count(),
                                rows,
                                "{at}"
                            ),
                            _ => assert!(!paths(&lines).0.is_empty(), "{at}: no region drawn"),
                        }
                        drawn_only_on_svg += rows;
                        continue;
                    }
                    _ => {}
                }
                let Some(lines) = lines else {
                    assert!(!in_panel, "{at}: the terminal has marks the SVG lacks");
                    continue;
                };
                let (closed, open) = paths(&lines);
                match &layer.geom {
                    Geom::Point | Geom::Tick | Geom::Bar { .. } | Geom::Rect => {
                        let n = finite(&series);
                        assert_eq!(marks(&lines), n, "{at}");
                        marks_compared += n;
                        let whiskers: usize = series
                            .iter()
                            .map(|s| s.uncertainty.as_ref().map_or(0, |b| b.lower.len()))
                            .sum();
                        assert_eq!(intervals(&lines), whiskers, "{at}");
                        whiskers_compared += whiskers;
                    }
                    Geom::ErrorBar => {
                        let whiskers: usize = series
                            .iter()
                            .map(|s| s.uncertainty.as_ref().map_or(0, |b| b.lower.len()))
                            .sum();
                        assert_eq!(intervals(&lines), whiskers, "{at}");
                        whiskers_compared += whiskers;
                    }
                    Geom::Line => {
                        let n = finite(&series);
                        let drawn: usize = open.iter().map(|d| vertices(d)).sum();
                        assert_eq!(drawn, n, "{at}");
                        vertices_compared += n;
                    }
                    // A step function holds y to the next x: one corner between every two points.
                    Geom::Step { .. } => {
                        let n = finite(&series);
                        let drawn: usize = open.iter().map(|d| vertices(d)).sum();
                        assert_eq!(drawn, 2 * n - open.len(), "{at}");
                        vertices_compared += n;
                    }
                    // A density: its outline through every point, closed down to the baseline.
                    Geom::Area { .. } => {
                        let n = finite(&series);
                        let drawn: usize = open.iter().map(|d| vertices(d)).sum();
                        assert_eq!(drawn, n, "{at}");
                        assert_eq!(closed.len(), open.len(), "{at}");
                        let filled: usize = closed.iter().map(|d| vertices(d)).sum();
                        assert_eq!(filled, n + 2 * closed.len(), "{at}");
                        vertices_compared += n;
                    }
                    // A band: the terminal's lower and upper edges, the SVG's region along both.
                    Geom::Ribbon => {
                        assert_eq!(series.len() % 2, 0, "{at}");
                        let n = finite_pairs(&series);
                        let drawn: usize = closed.iter().map(|d| vertices(d)).sum();
                        assert_eq!(drawn, 2 * n, "{at}");
                        vertices_compared += n;
                    }
                    other => unreachable!("{at}: {}", other.name()),
                }
            }
            let references: Vec<&str> = figure
                .layers
                .iter()
                .filter(|l| matches!(l.geom, Geom::Reference { .. }))
                .map(|l| l.name.as_str())
                .collect();
            for rest in next {
                assert!(
                    references.contains(&rest.name.as_str()),
                    "{title}: {}",
                    rest.name
                );
            }
            // Every note the terminal prints is on the SVG, except the terminal's own account
            // of what it cannot draw.
            for note in flat.notes.iter().filter(|n| !n.ends_with("in this view")) {
                let escaped = mantra_plot_render::scene::escape(note);
                assert!(
                    svg.contains(&escaped),
                    "{title}: `{note}` is not on the SVG"
                );
            }
        }
    }
    let every: BTreeSet<&str> = [
        "point",
        "line",
        "step",
        "bar",
        "tick",
        "ribbon",
        "error_bar",
        "area",
        "rect",
        "segment",
        "text",
        "reference",
        "polygon",
    ]
    .into();
    assert!(
        every.is_subset(&geoms),
        "geometries not compared: {:?}",
        every.difference(&geoms).collect::<Vec<_>>()
    );
    assert!(
        marks_compared >= 200,
        "only {marks_compared} marks compared"
    );
    assert!(
        whiskers_compared >= 2,
        "only {whiskers_compared} whiskers compared"
    );
    assert!(
        vertices_compared >= 100,
        "only {vertices_compared} vertices compared"
    );
    assert!(
        drawn_only_on_svg >= 10,
        "only {drawn_only_on_svg} SVG-only rows compared"
    );
}
