//! The catalog figures (issue #87, slice 2), shared by `tests/catalog.rs` and the
//! `plot_catalog` example that writes them for `validation/plotting`.

use mantra_plot::contour::{grid_figure, ContourRequest, SurfaceView};
use mantra_plot::distribution::{self, Group, Spread};
use mantra_plot::stat::{
    Bins, BoxRequest, Closed, DensityRequest, HistogramRequest, Normalization,
};
use mantra_plot::{uncertainty, Figure, GroupLayout, Scale};

pub fn catalog() -> Vec<(&'static str, Figure)> {
    let groups = vec![
        Group::new(
            "10 mg",
            (0..60)
                .map(|i| 4.0 + 1.5 * mantra_types::math::sin(i as f64 * 0.7) + (i % 7) as f64 * 0.2)
                .collect(),
        ),
        Group::new(
            "50 mg",
            (0..60)
                .map(|i| {
                    9.0 + 2.5 * mantra_types::math::cos(i as f64 * 0.43) + (i % 5) as f64 * 0.3
                })
                .chain([19.0])
                .collect(),
        ),
        Group::new(
            "100 mg",
            (0..60)
                .map(|i| 14.0 + 3.0 * mantra_types::math::sin(i as f64 * 0.29))
                .collect(),
        ),
    ];
    let value = Scale::continuous("Cmax").with_unit(Some("mg/L".into()));
    let density = DensityRequest {
        boundary: mantra_plot::stat::Boundary::Reflect {
            lower: Some(0.0),
            upper: None,
        },
        ..DensityRequest::default()
    };
    let hist = HistogramRequest {
        bins: Bins::Sturges,
        closed: Closed::Left,
        normalization: Normalization::Density,
    };
    let levels = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let params = levels(&["CL", "V", "Ka", "SIGMA"]);
    let correlation = [
        [1.0, 0.42, -0.1, 0.05],
        [0.42, 1.0, 0.3, -0.2],
        [-0.1, 0.3, 1.0, 0.0],
        [0.05, -0.2, 0.0, 1.0],
    ];
    let mut cells = Vec::new();
    for (i, c) in params.iter().enumerate() {
        for (j, r) in params.iter().enumerate() {
            cells.push((
                c.clone(),
                r.clone(),
                (i != 3 || j != 2).then_some(correlation[i][j]),
            ));
        }
    }
    let report: mantra_fit::uncertainty::ParameterUncertaintyReport = serde_json::from_slice(
        &std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../validation/run-bundle/golden_bundle/parameter-uncertainty.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let mut ridged = report.clone();
    ridged.qualification.qualified = false;
    ridged.qualification.metric =
        mantra_fit::metric_spectrum::MetricOutcome::RegularizedRankDeficient;
    let runs = [
        uncertainty::NamedReport {
            name: "observed Hessian".into(),
            report: &report,
            source: None,
        },
        uncertainty::NamedReport {
            name: "ridged (illustration)".into(),
            report: &ridged,
            source: None,
        },
    ];
    let diagnostics: mantra_engine::diagnostics::PopulationDiagnostics = serde_json::from_slice(
        &std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../validation/run-bundle/golden_bundle/diagnostics.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let simulation: mantra_engine::SimulationReport = serde_json::from_slice(
        &std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../validation/simulation/reports/oral_simulation_replicates.json"
        ))
        .unwrap(),
    )
    .unwrap();
    use mantra_plot::diagnostics::{residual_histogram, residual_qq, ResidualKind};
    // A second model for the relative forest: every estimate moved by its own factor.
    let mut refit = report.clone();
    for (i, p) in refit.parameter_summaries.iter_mut().enumerate() {
        let factor = 0.8 + 0.05 * i as f64;
        p.natural.estimate *= factor;
        p.natural.standard_deviation = p.natural.standard_deviation.map(|sd| sd * factor * 1.3);
    }
    let models = [
        uncertainty::NamedReport {
            name: "base".into(),
            report: &report,
            source: None,
        },
        uncertainty::NamedReport {
            name: "covariate model".into(),
            report: &refit,
            source: None,
        },
    ];
    let relative = uncertainty::forest(
        "Estimates relative to the base model",
        &models,
        &uncertainty::ModelForest {
            level: 0.95,
            scale: uncertainty::IntervalScale::Natural,
            relative_to: Some("base".into()),
            half_eye: true,
            layout: mantra_plot::GroupLayout::Overlay,
        },
    )
    .unwrap();
    // Exposure by body weight: the population metrics report scaled per stratum.
    let metrics: mantra_engine::derived_metrics::DerivedMetricReport = serde_json::from_slice(
        &std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../validation/derived_metrics/reports/oral_population.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let stratum = |auc: f64, cmax: f64| {
        let mut r = metrics.clone();
        for result in r.results.iter_mut() {
            for m in result.metrics.iter_mut() {
                let f = match m.id.as_str() {
                    "auc_0_24" => auc,
                    _ => cmax,
                };
                m.value = m.value.map(|v| v * f);
            }
        }
        r
    };
    let (light, heavy) = (stratum(1.35, 1.2), stratum(0.72, 0.86));
    let strata = [
        mantra_plot::forest::MetricSource {
            label: "WT < 60 kg".into(),
            report: &light,
        },
        mantra_plot::forest::MetricSource {
            label: "WT 60-90 kg".into(),
            report: &metrics,
        },
        mantra_plot::forest::MetricSource {
            label: "WT > 90 kg".into(),
            report: &heavy,
        },
    ];
    let (rows, _) = mantra_plot::forest::exposure_rows(
        &strata,
        "WT 60-90 kg",
        &["auc_0_24".to_string(), "cmax".to_string()],
        0.9,
        mantra_plot::forest::Pairing::ReferenceMedian,
    )
    .unwrap();
    let mut request = mantra_plot::forest::ForestRequest::new(
        Scale::continuous("ratio to WT 60-90 kg").with_transform(mantra_plot::Transform::Log10),
    );
    request.reference = Some(1.0);
    request.half_eye = true;
    request.band = Some(mantra_plot::forest::Band {
        from: 0.8,
        to: 1.25,
        label: "equivalence band".into(),
    });
    let exposure = mantra_plot::forest::forest("Exposure by body weight", &rows, &request).unwrap();
    vec![
        ("residual_histogram", residual_histogram(&diagnostics, ResidualKind::Cwres, None).unwrap()),
        ("residual_qq", residual_qq(&diagnostics, ResidualKind::Cwres, None).unwrap()),
        ("trajectories", mantra_plot::simulation::trajectories(&simulation, None, 50, GroupLayout::Panels).unwrap()),
        ("envelope", mantra_plot::simulation::envelope(&simulation, 0.05, 0.95, 5, mantra_plot::simulation::SampledValue::Observations, GroupLayout::Panels).unwrap()),
        ("forest", uncertainty::forest("Estimates with 95% intervals", &runs, &uncertainty::ModelForest { level: 0.95, scale: uncertainty::IntervalScale::Natural, relative_to: None, half_eye: false, layout: mantra_plot::GroupLayout::Overlay }).unwrap()),
        ("forest_relative", relative),
        ("forest_exposure", exposure),
        ("correlation", uncertainty::correlation("Correlation of the estimates", &report, 0.05).unwrap()),
        ("spectrum", uncertainty::spectrum("fit", &report).unwrap()),
        ("histogram", distribution::histogram("Cmax by dose", value.clone(), &groups, &hist, GroupLayout::Panels).unwrap()),
        ("density", distribution::density("Cmax density by dose", value.clone(), &groups, &density, GroupLayout::Panels).unwrap()),
        ("ecdf", distribution::ecdf("Cmax empirical CDF", value.clone(), &groups, GroupLayout::Panels).unwrap()),
        ("qq", distribution::normal_qq("Normal QQ of CWRES", "CWRES", &groups[0].values.iter().map(|v| v - 4.0).collect::<Vec<_>>()).unwrap()),
        ("box", distribution::boxes("Cmax by dose", value.clone(), &groups, &BoxRequest::default()).unwrap()),
        ("violin", distribution::violins("Cmax by dose", value.clone(), &groups, &density).unwrap()),
        ("ridgeline", distribution::ridgeline("Cmax by dose", value.clone(), &groups, &density).unwrap()),
        ("jitter", distribution::strip("Cmax by dose", value.clone(), &groups, Spread::Jitter { width: 0.25, seed: 87 })),
        ("beeswarm", distribution::strip("Cmax by dose", value.clone(), &groups, Spread::Beeswarm { bin: 0.4, step: 0.06 })),
        (
            "tiles",
            distribution::tiles(
                "Correlation of the estimates",
                Scale::Discrete { label: "".into(), levels: params.clone() },
                Scale::Discrete { label: "".into(), levels: params.clone() },
                distribution::correlation_scale("correlation"),
                &cells,
                2,
            ),
        ),
        (
            "stacked",
            distribution::stacked_bars(
                "Responders by arm",
                Scale::Discrete { label: "arm".into(), levels: levels(&["placebo", "10 mg", "50 mg"]) },
                "subjects",
                &levels(&["responder", "partial", "non-responder"]),
                &[
                    ("placebo".into(), vec![2.0, 3.0, 15.0]),
                    ("10 mg".into(), vec![6.0, 5.0, 9.0]),
                    ("50 mg".into(), vec![12.0, 4.0, 4.0]),
                ],
            ),
        ),
        (
            "tornado",
            distribution::tornado(
                "AUC sensitivity",
                "AUC (mg·h/L)",
                100.0,
                "one-at-a-time: each parameter at its 5th and 95th percentile, the others at their estimates",
                &[("CL".into(), 70.0, 150.0), ("V".into(), 96.0, 103.0), ("Ka".into(), 92.0, 106.0), ("F".into(), 80.0, 118.0)],
            ),
        ),
        (
            "paired",
            distribution::paired(
                "Trough before and after",
                Scale::continuous("Ctrough").with_unit(Some("mg/L".into())),
                "day 1",
                "day 8",
                &(0..12).map(|i| (format!("s{i}"), 1.0 + i as f64 * 0.2, 1.4 + i as f64 * 0.25 - (i % 3) as f64 * 0.2)).collect::<Vec<_>>(),
            ),
        ),
        ("contours", surface(SurfaceView::Contours)),
        ("filled_contours", surface(SurfaceView::FilledContours)),
        ("tiles_contours", surface(SurfaceView::TilesContours)),
        ("gradient_contours", surface(SurfaceView::GradientContours)),
    ]
}

/// A response surface over two dose coordinates (issue #351): two optima and a dip, so its bands
/// have several components and a hole; each contour view of it.
fn surface(view: SurfaceView) -> Figure {
    let xs: Vec<f64> = (0..25).map(|i| -2.5 + 5.0 * i as f64 / 24.0).collect();
    let ys: Vec<f64> = (0..19).map(|j| -2.0 + 4.5 * j as f64 / 18.0).collect();
    let mut vertices = Vec::new();
    for &y in &ys {
        for &x in &xs {
            let e = |v: f64| mantra_types::math::exp(v);
            let f = e(-((x - 1.0).powi(2) + (y - 1.0).powi(2)))
                + 0.8 * e(-((x + 1.2).powi(2) + y * y) / 0.5)
                - 0.3 * e(-(x * x + (y + 1.2).powi(2)) * 4.0);
            vertices.push((x, y, Some(f)));
        }
    }
    grid_figure(
        "Response over two doses",
        Scale::continuous("dose A").with_unit(Some("mg".into())),
        Scale::continuous("dose B").with_unit(Some("mg".into())),
        "response",
        None,
        &vertices,
        view,
        &ContourRequest::default(),
    )
    .expect("a complete grid")
}
