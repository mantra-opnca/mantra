//! The extension fixtures of issue #87.
//!
//! A: a new kind of result (a measured covariate trajectory per subject, with slope estimates,
//! defined only here) offers two existing capabilities and is drawn by the existing builders,
//! facets, themes and export with no change to any of them.
//!
//! B: a downstream layer (a therapeutic window, `therapeutic-window/v1`) the renderer does not
//! know is drawn by a drawer defined only here, through the renderer's own layout, panels,
//! clipping, theme and provenance; without the drawer a figure that requires it is refused by
//! name.

use mantra_plot::source::{
    estimates, ordered_series, Axes, OrderedSeries, OrderedSeriesSource, QualifiedEstimate,
    QualifiedEstimateSource,
};
use mantra_plot::{
    Extension, Figure, IntervalDefinition, Qualification, RecordIdentity, Scale, SeriesRole,
    SourceRef,
};
use mantra_plot_render::scene::{Element, Fill};
use mantra_plot_render::{
    render_png_with, render_svg, render_svg_with, ExtensionDrawer, PanelGeometry, RenderError,
    RenderSettings,
};
use mantra_plot_spec::theme::{resolve, Theme};

/// A result type the plotting crates have never seen: body weight measured over weeks.
struct WeightTrajectories {
    subjects: Vec<(String, Vec<(f64, f64)>)>,
}

impl OrderedSeriesSource for WeightTrajectories {
    fn axes(&self) -> Axes {
        Axes {
            x: Scale::continuous("Time").with_unit(Some("wk".into())),
            y: Scale::continuous("Body weight").with_unit(Some("kg".into())),
        }
    }

    fn series(&self) -> Vec<OrderedSeries> {
        self.subjects
            .iter()
            .map(|(id, points)| OrderedSeries {
                name: "measured weight".into(),
                role: SeriesRole::CovariateMeasurement,
                panel: Some(id.clone()),
                points: points.clone(),
                identity: (0..points.len())
                    .map(|i| RecordIdentity {
                        subject: Some(id.clone()),
                        source_row: Some(i as u64),
                        ..RecordIdentity::default()
                    })
                    .collect(),
            })
            .collect()
    }

    fn notes(&self) -> Vec<String> {
        vec!["1 measurement below the scale's range is excluded".into()]
    }

    fn source(&self) -> Option<SourceRef> {
        Some(SourceRef {
            kind: "weight_trajectories".into(),
            id: Some("fixture-a".into()),
            digest: None,
        })
    }
}

impl QualifiedEstimateSource for WeightTrajectories {
    fn estimates(&self) -> Vec<QualifiedEstimate> {
        self.subjects
            .iter()
            .map(|(id, points)| {
                let slope = (points[points.len() - 1].1 - points[0].1)
                    / (points[points.len() - 1].0 - points[0].0);
                QualifiedEstimate {
                    run: "least squares".into(),
                    parameter: format!("{id} slope"),
                    estimate: slope,
                    interval: Some((slope - 0.1, slope + 0.1)),
                    definition: IntervalDefinition {
                        level: Some(0.95),
                        source: Some("ordinary least squares".into()),
                        qualification: Qualification::Unqualified {
                            reason: "two-point slope; no residual degrees of freedom".into(),
                        },
                        ..IntervalDefinition::described("95% interval of the slope")
                    },
                }
            })
            .collect()
    }
}

fn weights() -> WeightTrajectories {
    WeightTrajectories {
        subjects: vec![
            (
                "S1".into(),
                vec![(0.0, 70.0), (4.0, 71.2), (8.0, 72.5), (12.0, 73.1)],
            ),
            (
                "S2".into(),
                vec![(0.0, 58.0), (4.0, 57.4), (8.0, 57.9), (12.0, 56.8)],
            ),
            (
                "S3".into(),
                vec![(0.0, 81.0), (4.0, 82.2), (8.0, 83.0), (12.0, 84.6)],
            ),
        ],
    }
}

#[test]
fn fixture_a_a_new_result_source_is_drawn_by_the_existing_builders_unchanged() {
    let source = weights();
    let trajectories = ordered_series("Body weight by subject", &source);
    let slopes = estimates("Weight slopes", &source);
    for figure in [&trajectories, &slopes] {
        assert!(
            figure.problems(&[]).is_empty(),
            "{}: {:?}",
            figure.title,
            figure.problems(&[])
        );
        for name in Theme::BUILT_IN {
            let theme = resolve(&Theme::built_in(name).unwrap(), &[]).unwrap();
            let svg = render_svg(figure, &theme, &RenderSettings::default())
                .unwrap()
                .svg;
            assert!(svg.contains("<metadata"), "{name}");
        }
    }
    // Faceted by the source's panels, its role's glyph, its notes and its source named.
    assert_eq!(trajectories.panels().len(), 3);
    assert_eq!(
        trajectories.layers[0].role,
        SeriesRole::CovariateMeasurement
    );
    assert!(trajectories.notes.iter().any(|n| n.contains("excluded")));
    assert_eq!(
        trajectories.provenance.sources[0].kind,
        "weight_trajectories"
    );
    // The estimates keep their qualification: unqualified, with the reason, on the figure.
    let svg = render_svg(
        &slopes,
        &resolve(&Theme::light(), &[]).unwrap(),
        &RenderSettings::default(),
    )
    .unwrap()
    .svg;
    assert!(
        svg.contains("unqualified: two-point slope"),
        "the reason is printed"
    );
}

/// A downstream drawer: a shaded band between declared concentrations, in every panel.
struct TherapeuticWindow;

impl ExtensionDrawer for TherapeuticWindow {
    fn capability(&self) -> &str {
        "therapeutic-window/v1"
    }

    fn draw(
        &self,
        payload: &serde_json::Value,
        panel: &PanelGeometry,
        theme: &Theme,
    ) -> Result<Vec<Element>, String> {
        let lower = payload["lower"].as_f64().ok_or("no `lower`")?;
        let upper = payload["upper"].as_f64().ok_or("no `upper`")?;
        if upper.partial_cmp(&lower) != Some(std::cmp::Ordering::Greater) {
            return Err(format!("the window [{lower}, {upper}] is empty"));
        }
        let (Some(top), Some(bottom)) = (panel.py(upper), panel.py(lower)) else {
            return Err("the window is not on the y scale".into());
        };
        Ok(vec![Element::Rect {
            x: panel.x,
            y: top,
            w: panel.w,
            h: bottom - top,
            fill: Some(Fill {
                color: theme.palette.qualitative[3].clone(),
                opacity: 0.15,
            }),
            stroke: None,
            data: vec![("window".into(), format!("{lower}-{upper}"))],
        }])
    }
}

#[test]
fn fixture_b_a_downstream_layer_is_drawn_by_its_drawer_and_refused_without_it() {
    let mut figure: Figure = ordered_series("Body weight by subject", &weights());
    figure.extensions.push(Extension {
        capability: "therapeutic-window/v1".into(),
        required: true,
        payload: serde_json::json!({"lower": 60.0, "upper": 80.0}),
    });
    let theme = resolve(&Theme::light(), &[]).unwrap();
    let settings = RenderSettings::default();
    // Without the drawer: refused, the capability named.
    let error = render_svg(&figure, &theme, &settings).unwrap_err();
    assert!(
        matches!(&error, RenderError::Invalid(p) if p.iter().any(|m| m.contains("therapeutic-window/v1"))),
        "{error}"
    );
    // With it: drawn in every panel, under the theme, with the figure's provenance, bytes stable.
    let (png, rendered) =
        render_png_with(&figure, &theme, &settings, &[&TherapeuticWindow]).unwrap();
    let (again, _) = render_png_with(&figure, &theme, &settings, &[&TherapeuticWindow]).unwrap();
    assert_eq!(png, again);
    assert_eq!(
        rendered.svg.matches("class=\"extension\"").count(),
        figure.panels().len()
    );
    assert!(rendered.svg.contains("data-window=\"60-80\""));
    assert!(rendered.svg.contains(&figure.digest()));
    // A payload the drawer refuses is an error naming the capability.
    figure.extensions[0].payload = serde_json::json!({"lower": 80.0, "upper": 60.0});
    let error = render_svg_with(&figure, &theme, &settings, &[&TherapeuticWindow]).unwrap_err();
    assert_eq!(
        error,
        RenderError::Extension(
            "therapeutic-window/v1".into(),
            "the window [80, 60] is empty".into()
        )
    );
    // An optional extension no drawer knows is named on the figure, not silently dropped.
    figure.extensions[0].required = false;
    let rendered = render_svg(&figure, &theme, &settings).unwrap();
    assert!(rendered
        .rendered_notes
        .iter()
        .any(|n| n.contains("`therapeutic-window/v1` is not drawn")));
}

/// A source that offers its series and nothing else: no note and no reference.
struct BareSeries;

impl OrderedSeriesSource for BareSeries {
    fn axes(&self) -> Axes {
        Axes {
            x: Scale::continuous("Time"),
            y: Scale::continuous("Concentration"),
        }
    }
    fn series(&self) -> Vec<OrderedSeries> {
        let series = |name: &str, role, panel: Option<&str>| OrderedSeries {
            name: name.into(),
            role,
            panel: panel.map(str::to_string),
            points: vec![(0.0, 1.0), (1.0, 2.0)],
            identity: vec![RecordIdentity::default(); 2],
        };
        vec![
            series("simulated", SeriesRole::Simulated, Some("A")),
            series("observed", SeriesRole::Observed, None),
        ]
    }
}

#[test]
fn a_bare_series_source_adds_no_note_and_a_simulated_series_is_a_line() {
    let figure = ordered_series("bare", &BareSeries);
    assert!(figure.provenance.sources.is_empty());
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    let geoms: Vec<_> = figure.layers.iter().map(|l| l.geom.clone()).collect();
    assert_eq!(geoms, [mantra_plot::Geom::Line, mantra_plot::Geom::Point]);
    // The series that names no panel carries no panel code beside the one that does.
    let observed = figure
        .table(figure.layers[1].table.as_deref().unwrap())
        .unwrap();
    let panel = observed.column("panel").unwrap();
    assert_eq!(
        panel.values,
        mantra_plot::ColumnValues::Category {
            levels: vec!["A".into()],
            codes: vec![None, None],
        }
    );
}
