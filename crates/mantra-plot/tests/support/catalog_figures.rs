//! The catalog figures (issue #87, slice 2), shared by `tests/catalog.rs` and the
//! `plot_catalog` example that writes them for `validation/plotting`.

use mantra_plot::distribution::{self, Group, Spread};
use mantra_plot::stat::{
    Bins, BoxRequest, Closed, DensityRequest, HistogramRequest, Normalization,
};
use mantra_plot::{uncertainty, Figure, Scale};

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
    vec![
        ("residual_histogram", residual_histogram(&diagnostics, ResidualKind::Cwres, None).unwrap()),
        ("residual_qq", residual_qq(&diagnostics, ResidualKind::Cwres, None).unwrap()),
        ("trajectories", mantra_plot::simulation::trajectories(&simulation, None, 50)),
        ("envelope", mantra_plot::simulation::envelope(&simulation, 0.05, 0.95, 5)),
        ("forest", uncertainty::forest("Estimates with 95% intervals", &runs, 0.95, uncertainty::IntervalScale::Natural)),
        ("correlation", uncertainty::correlation("Correlation of the estimates", &report, 0.05).unwrap()),
        ("spectrum", uncertainty::spectrum("fit", &report).unwrap()),
        ("histogram", distribution::histogram("Cmax by dose", value.clone(), &groups, &hist).unwrap()),
        ("density", distribution::density("Cmax density by dose", value.clone(), &groups, &density).unwrap()),
        ("ecdf", distribution::ecdf("Cmax empirical CDF", value.clone(), &groups).unwrap()),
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
    ]
}
