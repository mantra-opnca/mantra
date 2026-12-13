//! Stage 5: binned projections keep every point (evaluated or failed) in exactly one cell per
//! projection, and their minima are the minima of the point table, which a binning that dropped
//! failures, shifted an edge or merged cells would not reproduce.

use mantra_explore::*;

fn lineage() -> Lineage {
    Lineage {
        model_sha256: "m".into(),
        events_sha256: "e".into(),
        request_sha256: "r".into(),
        runtime_policy_sha256: "p".into(),
        engine_version: "test".into(),
    }
}

fn request(bins: usize, design: DesignSpec) -> ExplorationRequest {
    ExplorationRequest {
        schema_version: SURFACE_EXPLORATION_REQUEST_SCHEMA.into(),
        marginal_approximation: Default::default(),
        anchor: AnchorSpec::Model,
        axes: (0..2)
            .map(|i| AxisSpec {
                coordinate: format!("x{i}"),
                range: Some(AxisRange::ChartAbsolute {
                    min: -1.0,
                    max: 1.0,
                }),
            })
            .collect(),
        nuisance_treatment: NuisanceTreatment::HeldAtAnchor,
        evaluands: vec![EvaluandSpec {
            id: "f".into(),
            kind: EvaluandKind::LaplaceContinuousObservedNll,
            metric: None,
            derived_metric: None,
            supplied: None,
        }],
        design,
        summaries: vec![SummarySpec::Projections {
            evaluand: "f".into(),
            bins,
        }],
    }
}

fn run(request: &ExplorationRequest) -> Exploration {
    let f = |x: &[f64]| {
        if x[1] > 0.9 {
            Err("surface ends".to_string())
        } else {
            Ok(x[0] * x[0] + 0.1 * x[1])
        }
    };
    let natural = |c: &[f64]| Ok(c.to_vec());
    let labels = vec!["x0".to_string(), "x1".to_string()];
    let ctx = SurfaceContext {
        anchor_kind: "model".into(),
        coordinate_labels: labels.clone(),
        natural_parameter_names: labels,
        anchor: vec![0.0; 2],
        charts: vec!["identity".into(); 2],
        evaluand_description: "analytic".into(),
        gradient_objective: None,
        objective_name: None,
        random_effect_treatment: "none".into(),
        objective: &f,
        blocks: None,
        natural: &natural,
        gradient: None,
        metric: None,
        metric_description: String::new(),
    };
    explore_surface(request, &ctx, lineage()).unwrap()
}

#[test]
fn every_point_lands_in_one_cell_and_failures_are_counted_not_dropped() {
    let bins = 4;
    let out = run(&request(
        bins,
        DesignSpec::ScrambledSobol {
            log2_points: 8,
            replicates: 1,
            seed: 7,
            max_candidates: 1 << 20,
        },
    ));
    let Some(SummaryResult::Projections(p)) = out.report.summaries.first() else {
        panic!("expected projections");
    };
    let failed_true = out.points.iter().filter(|q| q.axis_values[1] > 0.9).count();
    assert!(failed_true > 0);
    assert_eq!(out.report.denominators.failed, failed_true);
    for axis in &p.axes {
        assert_eq!(axis.cells.iter().map(|c| c.points).sum::<usize>(), 256);
        assert_eq!(
            axis.cells.iter().map(|c| c.failed).sum::<usize>(),
            failed_true
        );
        assert_eq!(axis.edges.len(), bins + 1);
        assert!((axis.edges[0] + 1.0).abs() < 1e-15 && (axis.edges[bins] - 1.0).abs() < 1e-15);
    }
    assert_eq!(p.pairs.len(), 1);
    assert_eq!(p.pairs[0].cells.len(), bins * bins);
    assert_eq!(
        p.pairs[0].cells.iter().map(|c| c.points).sum::<usize>(),
        256
    );
    // Minima equal an independent brute-force binning of the point table.
    for (ix, cell) in p.axes[0].cells.iter().enumerate() {
        let (lo, hi) = (-1.0 + 0.5 * ix as f64, -0.5 + 0.5 * ix as f64);
        let brute = out
            .points
            .iter()
            .filter(|q| q.status != PointStatus::EvaluationFailed)
            .filter(|q| {
                let x = q.axis_values[0];
                x >= lo && (x < hi || (ix == bins - 1 && x <= hi))
            })
            .map(|q| q.value.unwrap())
            .fold(f64::INFINITY, f64::min);
        assert_eq!(cell.min_value, Some(brute), "bin {ix}");
    }
    // Closed form: the outer-right bin's minimum is near 0.25 - 0.1 and never below it.
    let right = p.axes[0].cells[bins - 1].min_value.unwrap();
    assert!(
        (0.25 - 0.1 - 1e-12..0.25 - 0.1 + 0.05).contains(&right),
        "{right}"
    );
}

#[test]
fn projection_requests_are_validated() {
    let grid = DesignSpec::TensorGrid {
        points_per_axis: 3,
        max_candidates: 100,
        frame: None,
    };
    request(5, grid.clone()).validate().unwrap();
    assert!(request(0, grid.clone()).validate().is_err());
    assert!(request(201, grid).validate().is_err());
}
