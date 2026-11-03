//! Terminal and high-resolution semantic parity (issue #87): every builder's figure, drawn by
//! the terminal's flat view and by the SVG renderer, shows the same marks per layer, the same
//! intervals and the same notes.

use mantra_engine::diagnostics::PopulationDiagnostics;
use mantra_engine::SimulationReport;
use mantra_plot::comparison::{
    estimate_differences, information_spectrum, EstimatePoint, EstimateRow, SpectrumRun,
};
use mantra_plot::diagnostics::{eta_shrinkage, residuals, ResidualAxis, ResidualKind};
use mantra_plot::simulation::simulated_observations;
use mantra_plot::timeline::{event_timeline, observations_vs_time};
use mantra_plot::{Figure, Geom, PanelKey};
use mantra_plot_render::{render_svg, RenderSettings};
use mantra_plot_spec::theme::resolve;
use mantra_plot_spec::Theme;
use std::path::Path;

fn root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read<T: serde::de::DeserializeOwned>(path: &str) -> T {
    serde_json::from_slice(&std::fs::read(root().join(path)).unwrap()).unwrap()
}

fn figures() -> Vec<Figure> {
    let events = mantra_data::load_event_document(
        &std::fs::read(root().join("fixtures/one_compartment_oral.events.json")).unwrap(),
    )
    .unwrap()
    .document;
    let diagnostics: PopulationDiagnostics =
        read("validation/run-bundle/golden_bundle/diagnostics.json");
    let simulation: SimulationReport =
        read("validation/simulation/reports/oral_simulation_replicates.json");
    let partial: SimulationReport =
        read("validation/error-handling/reports/simulation_partial_success.json");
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
    vec![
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
        simulated_observations(&simulation, None, None, mantra_plot::GroupLayout::Panels).unwrap(),
        simulated_observations(&partial, None, None, mantra_plot::GroupLayout::Panels).unwrap(),
        estimate_differences("a", &["b"], &rows, Some("90% draw interval"), None),
        information_spectrum(
            &[SpectrumRun {
                name: "a".into(),
                operator: "expected".into(),
                chart: "log".into(),
                eigenvalues: vec![10.0, 1.0, 1e-3],
                rank_tolerance: 1e-9,
                outcome: "full rank".into(),
            }],
            1e-10,
        ),
    ]
}

/// The number of marks (elements carrying a row, not an interval part) in a layer's group.
fn svg_marks(svg: &str, layer: &str) -> usize {
    let open = format!("id=\"layer-{layer}-all\"");
    let Some(start) = svg.find(&open) else {
        return 0;
    };
    let end = start + svg[start..].find("</g>").unwrap();
    svg[start..end]
        .lines()
        .filter(|l| l.contains("data-row=") && !l.contains("data-part=\"interval\""))
        .count()
}

fn svg_intervals(svg: &str, layer: &str) -> usize {
    let open = format!("id=\"layer-{layer}-all\"");
    let Some(start) = svg.find(&open) else {
        return 0;
    };
    let end = start + svg[start..].find("</g>").unwrap();
    svg[start..end]
        .lines()
        .filter(|l| l.contains("data-part=\"interval\""))
        .count()
}

#[test]
fn the_terminal_view_and_the_svg_show_the_same_marks_intervals_and_notes() {
    let theme = resolve(&Theme::light(), &[]).unwrap();
    let mut compared = 0usize;
    let mut whiskers_compared = 0usize;
    for figure in figures() {
        assert!(
            figure.problems(&[]).is_empty(),
            "{}: {:?}",
            figure.title,
            figure.problems(&[])
        );
        let flat = figure.flatten(&PanelKey::default());
        let rendered = render_svg(&figure, &theme, &RenderSettings::default()).unwrap();
        let svg = &rendered.svg;
        let mut series = flat.series.iter();
        for layer in &figure.layers {
            if layer.attached_to.is_some() {
                continue;
            }
            match layer.geom {
                Geom::Point | Geom::Tick | Geom::Bar { .. } => {
                    let s = series.next().unwrap();
                    assert_eq!(s.name, layer.name);
                    let finite = s
                        .points
                        .iter()
                        .filter(|p| p.x.is_finite() && p.y.is_finite())
                        .count();
                    assert_eq!(
                        svg_marks(svg, &layer.id),
                        finite,
                        "{}: {}",
                        figure.title,
                        layer.name
                    );
                    compared += finite;
                    let whiskers = s.uncertainty.as_ref().map_or(0, |b| b.lower.len());
                    whiskers_compared += whiskers;
                    assert_eq!(
                        svg_intervals(svg, &layer.id),
                        whiskers,
                        "{}: {}",
                        figure.title,
                        layer.name
                    );
                }
                Geom::Line | Geom::Reference { .. } => {
                    let s = series.next().unwrap();
                    assert_eq!(s.name, layer.name);
                    assert!(
                        svg.contains(&format!("id=\"layer-{}-all\"", layer.id))
                            || matches!(layer.geom, Geom::Reference { .. })
                    );
                }
                ref other => panic!(
                    "{}: a builder wrote a {} layer this test does not cover",
                    figure.title,
                    other.name()
                ),
            }
        }
        // Every note the terminal prints is on the figure.
        for note in &flat.notes {
            let escaped = mantra_plot_render::scene::escape(note);
            assert!(
                svg.contains(&escaped),
                "{}: `{note}` is not on the SVG",
                figure.title
            );
        }
    }
    assert!(compared >= 200, "only {compared} marks compared");
    assert!(
        whiskers_compared >= 2,
        "only {whiskers_compared} whiskers compared"
    );
}
