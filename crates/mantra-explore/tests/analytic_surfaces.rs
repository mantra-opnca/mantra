//! Stage 1 evidence on exact surfaces: a correlated quadratic has closed-form held slices,
//! profiles and confidence crossings, so a profile that silently fixed nuisance coordinates (or a
//! slice that pretended to be a profile) would fail these comparisons.

use mantra_explore::*;
use mantra_model::{GridFactor, MarginalApproximation};

// f(x, y, z) = 0.5 [x y z] H [x y z]^T with a strong x-y correlation; z is an uncorrelated nuisance.
const H: [[f64; 3]; 3] = [[2.0, 1.8, 0.0], [1.8, 2.0, 0.0], [0.0, 0.0, 3.0]];

fn quad(c: &[f64]) -> Result<f64, String> {
    let mut v = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            v += 0.5 * c[i] * H[i][j] * c[j];
        }
    }
    Ok(v)
}

fn lineage() -> Lineage {
    Lineage {
        model_sha256: "m".into(),
        events_sha256: "e".into(),
        request_sha256: "r".into(),
        runtime_policy_sha256: "p".into(),
        engine_version: "test".into(),
    }
}

fn run(
    request: &ExplorationRequest,
    objective: &(dyn Fn(&[f64]) -> Result<f64, String> + Sync),
    anchor: Vec<f64>,
) -> Result<Exploration, String> {
    let natural = |c: &[f64]| Ok(c.to_vec());
    let ctx = SurfaceContext {
        anchor_kind: "model".into(),
        coordinate_labels: vec!["x".into(), "y".into(), "z".into()],
        natural_parameter_names: vec!["x".into(), "y".into(), "z".into()],
        anchor,
        charts: vec!["identity".into(); 3],
        evaluand_description: "analytic quadratic".into(),
        gradient_objective: None,
        objective_name: None,
        random_effect_treatment: "none".into(),
        objective,
        blocks: None,
        natural: &natural,
        gradient: None,
        metric: None,
        metric_description: String::new(),
    };
    explore_surface(request, &ctx, lineage())
}

fn request(
    nuisance: NuisanceTreatment,
    n: usize,
    summaries: Vec<SummarySpec>,
) -> ExplorationRequest {
    ExplorationRequest {
        schema_version: SURFACE_EXPLORATION_REQUEST_SCHEMA.into(),
        marginal_approximation: Default::default(),
        anchor: AnchorSpec::Model,
        axes: vec![AxisSpec {
            coordinate: "x".into(),
            range: Some(AxisRange::ChartAbsolute {
                min: -3.0,
                max: 3.0,
            }),
        }],
        nuisance_treatment: nuisance,
        evaluands: vec![EvaluandSpec {
            id: "nll".into(),
            kind: EvaluandKind::LaplaceContinuousObservedNll,
            metric: None,
            derived_metric: None,
            supplied: None,
        }],
        design: DesignSpec::TensorGrid {
            points_per_axis: n,
            max_candidates: 1000,
            frame: None,
        },
        summaries,
    }
}

#[test]
fn held_slice_is_exact_and_differs_from_the_profile() {
    let held = run(
        &request(NuisanceTreatment::HeldAtAnchor, 13, vec![]),
        &quad,
        vec![0.0; 3],
    )
    .unwrap();
    let profiled = run(
        &request(
            NuisanceTreatment::Profiled {
                profile: ProfilePolicy::default(),
            },
            13,
            vec![],
        ),
        &quad,
        vec![0.0; 3],
    )
    .unwrap();
    let schur = H[0][0] - H[0][1] * H[0][1] / H[1][1];
    for (h, p) in held.points.iter().zip(&profiled.points) {
        let x = h.axis_values[0];
        assert!((h.value.unwrap() - 0.5 * H[0][0] * x * x).abs() < 1e-12);
        assert!(
            (p.value.unwrap() - 0.5 * schur * x * x).abs() < 1e-8,
            "x = {x}"
        );
    }
    // The ridge: at |x| = 3 the held slice overstates the profile by a factor Hxx / Schur ~ 5.3.
    let (h, p) = (held.points.last().unwrap(), profiled.points.last().unwrap());
    assert!(h.value.unwrap() > 4.0 * p.value.unwrap());
}

#[test]
fn profile_crossings_match_closed_form_and_count_range_end() {
    let schur = H[0][0] - H[0][1] * H[0][1] / H[1][1];
    let level = 0.95;
    let summaries = vec![SummarySpec::ProfileConfidenceSet {
        evaluand: "nll".into(),
        level,
    }];
    // A fine grid so linear interpolation of a parabola is within 1e-3 of the exact crossing.
    let mut wide = request(
        NuisanceTreatment::Profiled {
            profile: ProfilePolicy::default(),
        },
        401,
        summaries.clone(),
    );
    wide.axes[0].range = Some(AxisRange::ChartAbsolute {
        min: -5.0,
        max: 5.0,
    });
    let out = run(&wide, &quad, vec![0.0; 3]).unwrap();
    let SummaryResult::ProfileConfidenceSet {
        lower_crossing,
        upper_crossing,
        threshold,
        ..
    } = &out.report.summaries[0]
    else {
        panic!("expected a confidence set")
    };
    assert!((threshold - 0.5 * 3.841458820694124).abs() < 1e-6);
    let exact = (2.0 * threshold / schur).sqrt();
    assert!((upper_crossing.unwrap() - exact).abs() < 1e-3);
    assert!((lower_crossing.unwrap() + exact).abs() < 1e-3);
    // A range too short to contain the crossing must say so rather than invent one.
    let mut short = request(
        NuisanceTreatment::Profiled {
            profile: ProfilePolicy::default(),
        },
        41,
        summaries,
    );
    short.axes[0].range = Some(AxisRange::ChartAbsolute {
        min: -0.5,
        max: 0.5,
    });
    let out = run(&short, &quad, vec![0.0; 3]).unwrap();
    let SummaryResult::ProfileConfidenceSet {
        lower_crossing,
        range_ended_before_lower_crossing,
        range_ended_before_upper_crossing,
        ..
    } = &out.report.summaries[0]
    else {
        panic!("expected a confidence set")
    };
    assert!(lower_crossing.is_none());
    assert_eq!(*range_ended_before_lower_crossing, Some(true));
    assert_eq!(*range_ended_before_upper_crossing, Some(true));
}

#[test]
fn profile_values_are_traversal_order_invariant() {
    let warm = ProfilePolicy::default();
    let cold = ProfilePolicy {
        warm_start: false,
        ..ProfilePolicy::default()
    };
    let a = run(
        &request(NuisanceTreatment::Profiled { profile: warm }, 21, vec![]),
        &quad,
        vec![0.7, -0.4, 0.9],
    )
    .unwrap();
    let b = run(
        &request(NuisanceTreatment::Profiled { profile: cold }, 21, vec![]),
        &quad,
        vec![0.7, -0.4, 0.9],
    )
    .unwrap();
    for (p, q) in a.points.iter().zip(&b.points) {
        assert!((p.value.unwrap() - q.value.unwrap()).abs() < 1e-7);
    }
}

#[test]
fn failed_points_stay_in_the_denominator() {
    let failing = |c: &[f64]| {
        if c[0] > 1.0 {
            Err("injected inner-mode failure".to_string())
        } else {
            quad(c)
        }
    };
    let out = run(
        &request(NuisanceTreatment::HeldAtAnchor, 13, vec![]),
        &failing,
        vec![0.0; 3],
    )
    .unwrap();
    let d = &out.report.denominators;
    assert_eq!(d.requested, 13);
    assert_eq!(d.attempted, 13);
    assert_eq!(d.failed, 4); // x in {1.5, 2, 2.5, 3}
    assert_eq!(d.successful + d.failed, d.requested);
    assert!(out
        .points
        .iter()
        .filter(|p| p.status == PointStatus::EvaluationFailed)
        .all(|p| p.value.is_none() && p.failure.is_some()));
}

#[test]
fn point_table_hash_matches_the_table_and_requests_are_validated() {
    let out = run(
        &request(NuisanceTreatment::HeldAtAnchor, 5, vec![]),
        &quad,
        vec![0.0; 3],
    )
    .unwrap();
    let table = point_table_ndjson(&out.header, &out.points).unwrap();
    // The header line, then one row per point.
    assert_eq!(table.lines().count(), out.report.point_table.rows + 1);
    let mut bad = request(
        NuisanceTreatment::HeldAtAnchor,
        5,
        vec![SummarySpec::ProfileConfidenceSet {
            evaluand: "nll".into(),
            level: 0.95,
        }],
    );
    assert!(bad.validate().unwrap_err().contains("not a profile"));
    bad.summaries.clear();
    bad.design = DesignSpec::TensorGrid {
        points_per_axis: 200,
        max_candidates: 100,
        frame: None,
    };
    bad.axes.push(bad.axes[0].clone());
    assert!(bad.validate().is_err());
}

#[test]
fn chi_square_quantiles() {
    assert!((chi_square_quantile(0.95, 1).unwrap() - 3.841458820694124).abs() < 1e-6);
    assert!((chi_square_quantile(0.99, 1).unwrap() - 6.634896601021213).abs() < 1e-6);
    assert!((chi_square_quantile(0.95, 2).unwrap() - 5.991464547107979).abs() < 1e-12);
    // Any df: the incomplete-gamma inversion against SciPy's `chi2.ppf`.
    for (level, df, expected) in [
        (0.95, 3, 7.8147279032511765),
        (0.95, 5, 11.070497693516351),
        (0.99, 10, 23.209251158954356),
        (0.5, 4, 3.3566939800333224),
        (0.95, 30, 43.77297182574216),
        (0.8, 7, 9.803249900240836),
        (0.999, 12, 32.90949040736021),
    ] {
        let got = chi_square_quantile(level, df).unwrap();
        assert!(
            (got - expected).abs() < 1e-8,
            "df {df} level {level}: {got}"
        );
    }
    assert!(chi_square_quantile(0.95, 0).is_err() && chi_square_quantile(1.0, 3).is_err());
}

// ---- Stage 2: scrambled Sobol' designs ------------------------------------------------------

fn sobol_request(
    log2_points: u32,
    replicates: usize,
    seed: u64,
    axes: usize,
) -> ExplorationRequest {
    let mut r = request(NuisanceTreatment::HeldAtAnchor, 2, vec![]);
    r.axes = ["x", "y", "z"][..axes]
        .iter()
        .map(|c| AxisSpec {
            coordinate: (*c).into(),
            range: Some(AxisRange::ChartAbsolute {
                min: -1.0,
                max: 1.0,
            }),
        })
        .collect();
    r.design = DesignSpec::ScrambledSobol {
        log2_points,
        replicates,
        seed,
        max_candidates: 1 << 20,
    };
    r
}

fn run_with(
    request: &ExplorationRequest,
    objective: &(dyn Fn(&[f64]) -> Result<f64, String> + Sync),
    options: &ExploreOptions,
) -> Result<Exploration, String> {
    let natural = |c: &[f64]| Ok(c.to_vec());
    let ctx = SurfaceContext {
        anchor_kind: "model".into(),
        coordinate_labels: vec!["x".into(), "y".into(), "z".into()],
        natural_parameter_names: vec!["x".into(), "y".into(), "z".into()],
        anchor: vec![0.0; 3],
        charts: vec!["identity".into(); 3],
        evaluand_description: "analytic".into(),
        gradient_objective: None,
        objective_name: None,
        random_effect_treatment: "none".into(),
        objective,
        blocks: None,
        natural: &natural,
        gradient: None,
        metric: None,
        metric_description: String::new(),
    };
    explore_surface_with(request, &ctx, lineage(), options)
}

#[test]
fn sobol_design_integrates_a_known_surface_better_than_its_replicate_spread() {
    // Mean of the quadratic over the cube [-1, 1]^3 is tr(diag H) / 6 = 7 / 6.
    let exact = (H[0][0] + H[1][1] + H[2][2]) / 6.0;
    let out = run_with(
        &sobol_request(8, 8, 3, 3),
        &quad,
        &ExploreOptions::default(),
    )
    .unwrap();
    assert_eq!(out.report.denominators.requested, 8 * 256);
    let mut means = Vec::new();
    for r in 0..8 {
        let vals: Vec<f64> = out
            .points
            .iter()
            .filter(|p| p.replicate == Some(r))
            .map(|p| p.value.unwrap())
            .collect();
        assert_eq!(vals.len(), 256);
        means.push(vals.iter().sum::<f64>() / 256.0);
    }
    let grand = means.iter().sum::<f64>() / 8.0;
    assert!((grand - exact).abs() < 5e-3, "grand {grand} exact {exact}");
    // The points really cover the box (a degenerate or constant design would fail this).
    for k in 0..3 {
        let lo = out
            .points
            .iter()
            .map(|p| p.axis_values[k])
            .fold(f64::MAX, f64::min);
        let hi = out
            .points
            .iter()
            .map(|p| p.axis_values[k])
            .fold(f64::MIN, f64::max);
        assert!(lo > -1.0 && lo < -0.98 && hi < 1.0 && hi > 0.98);
    }
}

#[test]
fn sobol_values_are_bitwise_thread_count_invariant() {
    let req = sobol_request(7, 2, 11, 3);
    let one = run_with(
        &req,
        &quad,
        &ExploreOptions {
            threads: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    let many = run_with(
        &req,
        &quad,
        &ExploreOptions {
            threads: Some(6),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        one.report.point_table.sha256,
        many.report.point_table.sha256
    );
    assert_eq!(one.points, many.points);
}

#[test]
fn sobol_resume_reuses_verified_points_and_rejects_foreign_ones() {
    let req = sobol_request(6, 1, 5, 2);
    let full = run_with(&req, &quad, &ExploreOptions::default()).unwrap();
    // Resume from the first half; the objective must only be called for the missing half.
    let calls = std::sync::atomic::AtomicUsize::new(0);
    let counting = |c: &[f64]| {
        calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        quad(c)
    };
    let half = full.points[..32].to_vec();
    let resumed = run_with(
        &req,
        &counting,
        &ExploreOptions {
            threads: None,
            resume: half,
            resume_header: Some(full.header.clone()),
        },
    )
    .unwrap();
    // 32 new points plus the one anchor evaluation.
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 33);
    assert_eq!(
        resumed.report.point_table.sha256,
        full.report.point_table.sha256
    );
    // A checkpoint from another seed must not be spliced in.
    let other = run_with(
        &sobol_request(6, 1, 6, 2),
        &quad,
        &ExploreOptions::default(),
    )
    .unwrap();
    let err = run_with(
        &req,
        &quad,
        &ExploreOptions {
            threads: None,
            resume: other.points[..4].to_vec(),
            // The header of the *other* request is refused before any point is looked at.
            resume_header: Some(other.header.clone()),
        },
    )
    .unwrap_err();
    assert!(err.contains("request hash"), "{err}");
    // Even with this request's own header, foreign points do not splice in.
    let err = run_with(
        &req,
        &quad,
        &ExploreOptions {
            threads: None,
            resume: other.points[..4].to_vec(),
            resume_header: Some(full.header.clone()),
        },
    )
    .unwrap_err();
    assert!(err.contains("does not match"), "{err}");
}

// Issue #266: the stream header pins the objective, request and anchor a checkpoint was scored under.
#[test]
fn resume_refuses_a_header_for_another_objective_request_or_anchor() {
    let req = sobol_request(5, 1, 5, 2);
    let full = run_with(&req, &quad, &ExploreOptions::default()).unwrap();
    let points = full.points[..8].to_vec();
    let attempt = |header: Option<StreamHeader>| {
        run_with(
            &req,
            &quad,
            &ExploreOptions {
                threads: None,
                resume: points.clone(),
                resume_header: header,
            },
        )
    };
    assert!(attempt(Some(full.header.clone())).is_ok());

    // A Laplace stream under an adaptive objective, and under another grid factor: both named.
    let adaptive = |grid_factor| MarginalApproximation::AdaptiveGaussHermiteContinuous {
        nodes_per_dimension: std::num::NonZeroUsize::new(3).unwrap(),
        grid_factor,
        anchor: mantra_model::GridAnchor::default(),
    };
    let mut header = full.header.clone();
    header.marginal_approximation = adaptive(GridFactor::default());
    let err = attempt(Some(header.clone())).unwrap_err();
    assert!(
        err.contains("objective (marginal_approximation)")
            && err.contains("adaptive_gauss_hermite_continuous")
            && err.contains("laplace_continuous"),
        "{err}"
    );
    // The same node count under a different grid factor is a different objective.
    let mut a = full.header.clone();
    a.marginal_approximation = adaptive(GridFactor::default());
    let mut b = a.clone();
    b.marginal_approximation = adaptive(GridFactor::InverseTransposeCholesky);
    let err = b.check_matches(&a).unwrap_err();
    assert!(err.contains("inverse_transpose_cholesky"), "{err}");

    // An edited request, a different anchor kind, different anchor coordinates.
    let mut header = full.header.clone();
    header.request_sha256 = "0".repeat(64);
    assert!(attempt(Some(header)).unwrap_err().contains("request hash"));
    let mut header = full.header.clone();
    header.anchor_kind = "fit_report".into();
    assert!(attempt(Some(header)).unwrap_err().contains("anchor kind"));
    let mut header = full.header.clone();
    header.anchor_coordinates[0] = 0.5;
    assert!(attempt(Some(header))
        .unwrap_err()
        .contains("anchor coordinates"));

    // Points with no header cannot be attributed to anything.
    assert!(attempt(None).unwrap_err().contains("has no header"));

    // The header is the first line of the table and round-trips through the stream parser.
    let table = point_table_ndjson(&full.header, &full.points).unwrap();
    let (parsed, rows) = parse_point_stream(&table).unwrap();
    assert_eq!(parsed.as_ref(), Some(&full.header));
    assert_eq!(rows, full.points);
    // A header anywhere but the first line is malformed.
    let mut lines: Vec<&str> = table.lines().collect();
    lines.swap(0, 1);
    assert!(parse_point_stream(&lines.join("\n")).is_err());

    // Reformatting the request does not change its canonical hash; changing it does.
    let other = run_with(
        &sobol_request(5, 1, 6, 2),
        &quad,
        &ExploreOptions::default(),
    )
    .unwrap();
    assert_ne!(full.header.request_sha256, other.header.request_sha256);
}

#[test]
fn sobol_failures_stay_in_the_denominator_and_profiles_work_per_point() {
    let failing = |c: &[f64]| {
        if c[0] > 0.5 {
            Err("injected".to_string())
        } else {
            quad(c)
        }
    };
    let out = run_with(
        &sobol_request(6, 1, 1, 2),
        &failing,
        &ExploreOptions::default(),
    )
    .unwrap();
    let d = &out.report.denominators;
    assert_eq!(d.requested, 64);
    assert!(d.failed > 0 && d.successful + d.failed == 64);
    // A profiled Sobol' design reproduces the Schur complement at every random point.
    let mut req = sobol_request(5, 1, 2, 1);
    req.nuisance_treatment = NuisanceTreatment::Profiled {
        profile: ProfilePolicy::default(),
    };
    let out = run_with(&req, &quad, &ExploreOptions::default()).unwrap();
    let schur = H[0][0] - H[0][1] * H[0][1] / H[1][1];
    for p in &out.points {
        let x = p.axis_values[0];
        assert!((p.value.unwrap() - 0.5 * schur * x * x).abs() < 1e-8);
    }
}

#[test]
fn sobol_requests_are_validated() {
    let mut r = sobol_request(6, 1, 1, 2);
    r.summaries = vec![SummarySpec::ProfileConfidenceSet {
        evaluand: "nll".into(),
        level: 0.9,
    }];
    assert!(r.validate().is_err());
    let mut r = sobol_request(6, 1, 1, 2);
    r.design = DesignSpec::ScrambledSobol {
        log2_points: 6,
        replicates: 0,
        seed: 1,
        max_candidates: 100,
    };
    assert!(r.validate().is_err());
    r.design = DesignSpec::ScrambledSobol {
        log2_points: 6,
        replicates: 3,
        seed: 1,
        max_candidates: 100,
    };
    assert!(r.validate().unwrap_err().contains("exceed"));
}

// Issue #247: a neighbour's optimum that no longer evaluates must not fail the rest of the grid.
// The objective is undefined near y = 0 once x > 0 (the profile optimum is y = -0.9 x), but the anchor
// start (y = 2) is fine, so a point whose warm start (y ~ 0 from the x = 0 optimum) fails has to be re-profiled from the
// anchor, with the fallback recorded.
#[test]
fn failed_warm_start_falls_back_to_the_anchor_and_is_recorded() {
    let fragile = |c: &[f64]| {
        if c[0] > 0.0 && c[1].abs() < 0.3 {
            Err("matrix is not numerically positive definite".to_string())
        } else {
            quad(c)
        }
    };
    let out = run(
        &request(
            NuisanceTreatment::Profiled {
                profile: ProfilePolicy::default(),
            },
            7,
            vec![],
        ),
        &fragile,
        vec![0.0, 2.0, 0.9],
    )
    .unwrap();
    let positive: Vec<_> = out
        .points
        .iter()
        .filter(|p| p.axis_values[0] > 0.0)
        .collect();
    assert_eq!(positive.len(), 3);
    assert!(positive.iter().all(|p| p.value.is_some()));
    assert!(positive.iter().any(|p| p.start_fallback.is_some()));
    assert!(out
        .points
        .iter()
        .filter(|p| p.start_fallback.is_none())
        .all(|p| p.status != PointStatus::EvaluationFailed));
}

// Issue #247: opt-in nuisance bounds. The free z optimum of the quadratic is 0; with z >= 0.5 the
// profile sits on the bound, must say so, and must report the bounded minimum, not the free one.
fn bounded_request(bounds: Vec<ChartBound>) -> ExplorationRequest {
    request(
        NuisanceTreatment::Profiled {
            profile: ProfilePolicy {
                bounds,
                ..ProfilePolicy::default()
            },
        },
        5,
        vec![],
    )
}

#[test]
fn profile_at_a_declared_bound_is_flagged_and_reports_the_bounded_minimum() {
    let out = run(
        &bounded_request(vec![ChartBound {
            coordinate: "z".into(),
            min: Some(0.5),
            max: None,
        }]),
        &quad,
        vec![0.0, 0.0, 1.0],
    )
    .unwrap();
    assert_eq!(out.report.denominators.profile_at_bound, 5);
    assert_eq!(out.report.denominators.profile_not_converged, 0);
    for p in &out.points {
        assert_eq!(p.status, PointStatus::ProfileAtBound);
        let x = p.axis_values[0];
        // y = -0.9 x at the x-y optimum; the profiled x-y part is 0.5 * (2 - 1.62) x^2 = 0.19 x^2.
        let expected = 0.19 * x * x + 0.5 * 3.0 * 0.25;
        assert!((p.value.unwrap() - expected).abs() < 1e-6, "{x}");
        assert!((p.coordinates.as_ref().unwrap()[2] - 0.5).abs() < 1e-12);
    }
    // A bound that is not active leaves the profile an ordinary converged one.
    let loose = run(
        &bounded_request(vec![ChartBound {
            coordinate: "z".into(),
            min: Some(-5.0),
            max: Some(5.0),
        }]),
        &quad,
        vec![0.0, 0.0, 1.0],
    )
    .unwrap();
    assert!(loose
        .points
        .iter()
        .all(|p| p.status == PointStatus::Evaluated));
    assert_eq!(loose.report.denominators.profile_at_bound, 0);
}

#[test]
fn bounds_on_axes_unknown_coordinates_and_empty_boxes_are_rejected() {
    for bound in [
        ChartBound {
            coordinate: "x".into(),
            min: Some(0.0),
            max: None,
        },
        ChartBound {
            coordinate: "nope".into(),
            min: Some(0.0),
            max: None,
        },
        ChartBound {
            coordinate: "z".into(),
            min: Some(1.0),
            max: Some(1.0),
        },
    ] {
        assert!(run(&bounded_request(vec![bound]), &quad, vec![0.0; 3]).is_err());
    }
}

fn nv(c: &str, v: f64) -> NuisanceValue {
    NuisanceValue {
        coordinate: c.into(),
        value: v,
    }
}

#[test]
fn materialized_point_holds_the_nuisance_at_the_stated_point_not_the_anchor() {
    // Held at y = 0.7, z = -0.4 the slice in x is 0.5 Hxx x^2 + Hxy x y0 + 0.5 Hyy y0^2 + 0.5 Hzz z0^2.
    // A materialization that fell back to the anchor (y = z = 0) or re-optimized would miss it.
    let (y0, z0) = (0.7, -0.4);
    let out = run(
        &request(
            NuisanceTreatment::MaterializedPoint {
                values: vec![nv("y", y0), nv("z", z0)],
            },
            13,
            vec![],
        ),
        &quad,
        vec![0.0; 3],
    )
    .unwrap();
    assert_eq!(out.report.nuisance_treatment, "materialized_point");
    for p in &out.points {
        let x = p.axis_values[0];
        let exact = 0.5 * H[0][0] * x * x
            + H[0][1] * x * y0
            + 0.5 * H[1][1] * y0 * y0
            + 0.5 * H[2][2] * z0 * z0;
        assert!((p.value.unwrap() - exact).abs() < 1e-12, "x = {x}");
        assert_eq!(p.coordinates.as_ref().unwrap()[1], y0);
        assert_eq!(p.coordinates.as_ref().unwrap()[2], z0);
        assert_eq!(p.iterations, 0);
    }
}

#[test]
fn materialized_point_must_state_every_nuisance_coordinate_exactly_once() {
    let go = |values: Vec<NuisanceValue>| {
        run(
            &request(NuisanceTreatment::MaterializedPoint { values }, 3, vec![]),
            &quad,
            vec![0.0; 3],
        )
        .err()
        .unwrap_or_default()
    };
    assert!(go(vec![nv("y", 1.0)]).contains("missing"));
    assert!(go(vec![nv("y", 1.0), nv("y", 2.0), nv("z", 0.0)]).contains("more than once"));
    assert!(go(vec![nv("x", 1.0), nv("y", 1.0), nv("z", 0.0)]).contains("scanned axis"));
    assert!(go(vec![nv("w", 1.0), nv("y", 1.0), nv("z", 0.0)]).contains("not a model chart"));
    assert!(go(vec![nv("y", f64::NAN), nv("z", 0.0)]).contains("finite"));
}

// Double-well nuisance y: g(y) = (y^2 - 1)^2 + 0.3 y has a global minimum near y = -1.04 and a
// local one near y = +0.96. A start on the right-hand side converges to the local one.
fn wells(c: &[f64]) -> Result<f64, String> {
    Ok(0.5 * c[0] * c[0] + (c[1] * c[1] - 1.0).powi(2) + 0.3 * c[1] + 0.5 * c[2] * c[2])
}

fn well_min(mut y: f64) -> f64 {
    for _ in 0..60 {
        let g = 4.0 * y * (y * y - 1.0) + 0.3;
        let h = 12.0 * y * y - 4.0;
        y -= g / h;
    }
    (y * y - 1.0).powi(2) + 0.3 * y
}

fn start(label: &str, y: f64) -> ProfileStart {
    ProfileStart {
        label: label.into(),
        values: vec![nv("y", y)],
    }
}

fn profiled_with(starts: Vec<ProfileStart>) -> Exploration {
    run(
        &request(
            NuisanceTreatment::Profiled {
                profile: ProfilePolicy {
                    // Cold primary starts: a warm primary would inherit the neighbor's basin.
                    warm_start: false,
                    extra_starts: starts,
                    ..ProfilePolicy::default()
                },
            },
            5,
            vec![],
        ),
        &wells,
        vec![0.0, 0.5, 0.0],
    )
    .unwrap()
}

#[test]
fn multi_start_finds_the_global_basin_a_single_start_misses_and_flags_the_disagreement() {
    let (local, global) = (well_min(0.9), well_min(-1.0));
    assert!(local - global > 0.5, "fixture needs distinct basins");
    // Single start from the anchor stays in the local basin: this is what multi-start must beat.
    let single = profiled_with(vec![]);
    for p in &single.points {
        let x = p.axis_values[0];
        assert!((p.value.unwrap() - (0.5 * x * x + local)).abs() < 1e-6);
        assert!(p.starts.is_empty() && p.multi_start_disagreement.is_none());
    }
    assert_eq!(single.report.denominators.multi_start_disagreement, 0);

    let multi = profiled_with(vec![start("left", -1.1)]);
    for p in &multi.points {
        let x = p.axis_values[0];
        assert!(
            (p.value.unwrap() - (0.5 * x * x + global)).abs() < 1e-6,
            "x = {x}"
        );
        assert!(p.coordinates.as_ref().unwrap()[1] < 0.0);
        assert_eq!(p.multi_start_disagreement, Some(true));
        // Every start is kept with its own status; the primary one is the local optimum.
        assert_eq!(p.starts.len(), 2);
        assert_eq!(p.starts[0].label, "primary");
        assert!((p.starts[0].value.unwrap() - (0.5 * x * x + local)).abs() < 1e-6);
        assert!(!p.starts[0].selected && p.starts[1].selected);
        assert!(p.starts.iter().all(|s| s.status == "converged"));
    }
    assert_eq!(multi.report.denominators.multi_start_disagreement, 5);
    assert_eq!(multi.report.denominators.successful, 5);
}

#[test]
fn multi_start_result_is_start_order_invariant_and_agreeing_starts_are_not_flagged() {
    let a = profiled_with(vec![start("left", -1.1), start("far_left", -1.2)]);
    let b = profiled_with(vec![start("far_left", -1.2), start("left", -1.1)]);
    for (p, q) in a.points.iter().zip(&b.points) {
        assert!((p.value.unwrap() - q.value.unwrap()).abs() < 1e-8);
        assert_eq!(p.starts.len(), 3);
    }
    // Two starts in the same basin agree: the extra start finds nothing new, so no flag.
    let same = run(
        &request(
            NuisanceTreatment::Profiled {
                profile: ProfilePolicy {
                    extra_starts: vec![start("also_right", 0.7)],
                    ..ProfilePolicy::default()
                },
            },
            3,
            vec![],
        ),
        &wells,
        vec![0.0, 0.5, 0.0],
    )
    .unwrap();
    assert!(same
        .points
        .iter()
        .all(|p| p.multi_start_disagreement == Some(false)));
    assert_eq!(same.report.denominators.multi_start_disagreement, 0);
}

#[test]
fn a_failed_extra_start_is_recorded_and_does_not_fail_the_point() {
    // The objective errors for y < -1.2, so the "left" start fails at its start point.
    let guarded = |c: &[f64]| -> Result<f64, String> {
        if c[1] < -1.2 {
            Err("outside the model domain".into())
        } else {
            wells(c)
        }
    };
    let out = run(
        &request(
            NuisanceTreatment::Profiled {
                profile: ProfilePolicy {
                    extra_starts: vec![start("bad", -1.3)],
                    ..ProfilePolicy::default()
                },
            },
            3,
            vec![],
        ),
        &guarded,
        vec![0.0, 0.5, 0.0],
    )
    .unwrap();
    assert_eq!(out.report.denominators.failed, 0);
    for p in &out.points {
        assert_eq!(p.starts[1].status, "evaluation_failed");
        assert!(p.starts[1].failure.as_ref().unwrap().contains("domain"));
        assert!(p.starts[0].selected);
    }
}

#[test]
fn extra_start_validation_is_explicit() {
    let go = |starts: Vec<ProfileStart>| {
        run(
            &request(
                NuisanceTreatment::Profiled {
                    profile: ProfilePolicy {
                        extra_starts: starts,
                        ..ProfilePolicy::default()
                    },
                },
                3,
                vec![],
            ),
            &wells,
            vec![0.0, 0.5, 0.0],
        )
        .err()
        .unwrap_or_default()
    };
    assert!(go(vec![start("primary", 0.0)]).contains("label"));
    assert!(go(vec![start("a", 0.0), start("a", 1.0)]).contains("duplicate"));
    assert!(go(vec![ProfileStart {
        label: "a".into(),
        values: vec![nv("x", 1.0)]
    }])
    .contains("scanned axis"));
    assert!(go(vec![ProfileStart {
        label: "a".into(),
        values: vec![nv("w", 1.0)]
    }])
    .contains("not a model chart"));
}

fn metric_evaluand(kind: EvaluandKind, metric: Option<RadialMetric>) -> EvaluandSpec {
    EvaluandSpec {
        id: "nll".into(),
        kind,
        metric,
        derived_metric: None,
        supplied: None,
    }
}

#[test]
fn non_nll_evaluands_need_their_inputs_and_refuse_nll_only_machinery() {
    let base =
        |evaluand: EvaluandSpec, nuisance: NuisanceTreatment, summaries: Vec<SummarySpec>| {
            let mut r = request(nuisance, 5, summaries);
            r.evaluands = vec![evaluand];
            r.validate().err().unwrap_or_default()
        };
    let held = || NuisanceTreatment::HeldAtAnchor;
    // A functional of "the" information is never defaulted: the metric must be named.
    assert!(base(
        metric_evaluand(EvaluandKind::MetricLogDeterminant, None),
        held(),
        vec![]
    )
    .contains("need `metric`"));
    // ...and is rejected where it means nothing.
    assert!(base(
        metric_evaluand(
            EvaluandKind::LaplaceContinuousObservedNll,
            Some(RadialMetric::ObservedLaplaceHessian)
        ),
        held(),
        vec![]
    )
    .contains("takes no"));
    let ok = metric_evaluand(
        EvaluandKind::MetricMinEigenvalue,
        Some(RadialMetric::ObservedLaplaceHessian),
    );
    assert_eq!(base(ok.clone(), held(), vec![]), "");
    // Profiling minimizes the NLL; Wilks sets, the adjoint gradient and the radial audit are its own.
    assert!(base(
        ok.clone(),
        NuisanceTreatment::Profiled {
            profile: ProfilePolicy::default()
        },
        vec![]
    )
    .contains("negative log likelihood"));
    assert!(base(
        ok.clone(),
        held(),
        vec![SummarySpec::ProfileConfidenceSet {
            evaluand: "nll".into(),
            level: 0.95
        }]
    )
    .contains("negative log likelihood evaluand only"));
    // A derived-metric evaluand without its request is an explicit error, never a default.
    assert!(base(
        metric_evaluand(EvaluandKind::DerivedMetric, None),
        held(),
        vec![]
    )
    .contains("needs `derived_metric`"));
    // Exactly one evaluand: the engine evaluates one surface per request.
    let mut two = request(held(), 5, vec![]);
    two.evaluands.push(two.evaluands[0].clone());
    assert!(two.validate().unwrap_err().contains("exactly one evaluand"));
}

fn quad_gradient(c: &[f64]) -> Result<Vec<f64>, String> {
    Ok((0..3)
        .map(|i| (0..3).map(|j| H[i][j] * c[j]).sum::<f64>())
        .collect())
}

#[test]
fn gradient_activity_of_a_profile_is_the_envelope_gradient_not_the_held_one() {
    // One scanned axis x on [-1, 1] over the correlated quadratic. Held: df/dx = Hxx x, so
    // C = Hxx^2 E[x^2] = Hxx^2 / 3. Profiled: d(profile)/dx = Schur x, so C = Schur^2 / 3. A profile
    // that reported the held gradient (or a held design that reported the envelope one) would miss.
    let schur = H[0][0] - H[0][1] * H[0][1] / H[1][1];
    let natural = |c: &[f64]| Ok(c.to_vec());
    let go = |nuisance: NuisanceTreatment| {
        let mut r = sobol_request(11, 1, 5, 1);
        r.nuisance_treatment = nuisance;
        r.summaries = vec![SummarySpec::GradientActivity {
            evaluand: "nll".into(),
        }];
        let ctx = SurfaceContext {
            anchor_kind: "model".into(),
            coordinate_labels: vec!["x".into(), "y".into(), "z".into()],
            natural_parameter_names: vec!["x".into(), "y".into(), "z".into()],
            anchor: vec![0.0; 3],
            charts: vec!["identity".into(); 3],
            evaluand_description: "analytic".into(),
            gradient_objective: None,
            objective_name: None,
            random_effect_treatment: "none".into(),
            objective: &quad,
            blocks: None,
            natural: &natural,
            gradient: Some(&quad_gradient),
            metric: None,
            metric_description: String::new(),
        };
        let out = explore_surface_with(&r, &ctx, lineage(), &ExploreOptions::default()).unwrap();
        match out.report.summaries.into_iter().next().unwrap() {
            SummaryResult::GradientActivity(g) => g,
            other => panic!("unexpected summary {other:?}"),
        }
    };
    let held = go(NuisanceTreatment::HeldAtAnchor);
    assert!((held.matrix[0][0] - H[0][0] * H[0][0] / 3.0).abs() < 2e-3);
    assert_eq!(held.points_not_converged, 0);
    let prof = go(NuisanceTreatment::Profiled {
        profile: ProfilePolicy::default(),
    });
    assert!(
        (prof.matrix[0][0] - schur * schur / 3.0).abs() < 2e-3,
        "{} vs {}",
        prof.matrix[0][0],
        schur * schur / 3.0
    );
    assert!(prof.matrix[0][0] < 0.5 * held.matrix[0][0]);
    assert_eq!(prof.points_used, prof.points_total);
    assert!(prof.gradient.contains("envelope theorem"));
}

#[test]
fn confidence_set_on_a_sobol_design_is_the_fraction_of_the_box_inside_the_region() {
    // Two scanned axes (x, y) over [-1, 1]^2, z profiled: the profile is 0.5 [x y] H2 [x y]^T and the
    // 95% df = 2 set is the ellipse where it is below threshold. The Sobol' fraction inside must match a
    // brute-force 400 x 400 count of the same predicate, with the anchor (the true minimum, 0) as reference.
    let level = 0.8;
    let thr = 0.5 * chi_square_quantile(level, 2).unwrap();
    let mut brute = 0usize;
    for i in 0..400 {
        for j in 0..400 {
            let (x, y) = (
                -1.0 + (i as f64 + 0.5) / 200.0,
                -1.0 + (j as f64 + 0.5) / 200.0,
            );
            let v = 0.5 * (H[0][0] * x * x + 2.0 * H[0][1] * x * y + H[1][1] * y * y);
            brute += (v <= thr) as usize;
        }
    }
    let expected = brute as f64 / 160000.0;
    let mut r = sobol_request(12, 1, 11, 2);
    r.nuisance_treatment = NuisanceTreatment::Profiled {
        profile: ProfilePolicy::default(),
    };
    r.summaries = vec![SummarySpec::ProfileConfidenceSet {
        evaluand: "nll".into(),
        level,
    }];
    let out = run_with(&r, &quad, &ExploreOptions::default()).unwrap();
    let SummaryResult::ProfileConfidenceSet {
        points_in_set,
        points_evaluated,
        lower_crossing,
        reference_minimum_source,
        degrees_of_freedom,
        ..
    } = &out.report.summaries[0]
    else {
        panic!("not a confidence set")
    };
    assert_eq!(*degrees_of_freedom, 2);
    assert_eq!(*points_evaluated, 4096);
    assert!(lower_crossing.is_none(), "no crossings on a Sobol' design");
    assert_eq!(reference_minimum_source, "anchor_objective");
    let got = *points_in_set as f64 / *points_evaluated as f64;
    assert!((got - expected).abs() < 0.01, "{got} vs {expected}");
    // The fraction is not trivially 0 or 1: it discriminates a wrong threshold.
    assert!(expected > 0.1 && expected < 0.9);
}

/// A two-axis grid repeated over `z` held at three values (issue #361).
fn framed(values: Vec<f64>) -> ExplorationRequest {
    let mut req = request(NuisanceTreatment::HeldAtAnchor, 3, vec![]);
    req.axes.push(AxisSpec {
        coordinate: "y".into(),
        range: Some(AxisRange::ChartAbsolute {
            min: -1.0,
            max: 1.0,
        }),
    });
    req.design = DesignSpec::TensorGrid {
        points_per_axis: 3,
        max_candidates: 1000,
        frame: Some(FrameSpec {
            coordinate: "z".into(),
            values,
        }),
    };
    req
}

#[test]
fn a_frame_coordinate_repeats_the_grid_held_at_each_value_and_resumes() {
    let values = vec![2.0, -1.0, 0.5];
    let req = framed(values.clone());
    let full = run_with(&req, &quad, &ExploreOptions::default()).unwrap();
    assert_eq!(full.points.len(), 27);
    assert_eq!(full.report.design, "tensor_grid:3_per_axis_by_3_frames");
    assert_eq!(full.report.axes.len(), 2);
    let frame = full.report.frame_axis.as_ref().unwrap();
    assert_eq!((frame.coordinate.as_str(), &frame.values), ("z", &values));
    for (k, point) in full.points.iter().enumerate() {
        // The frame is slowest: nine points per frame, in the declared order.
        assert_eq!(point.frame_index, Some(k / 9));
        assert_eq!(point.axis_values.len(), 2);
        assert_eq!(point.grid_index.len(), 2);
        let (x, y, z) = (point.axis_values[0], point.axis_values[1], values[k / 9]);
        assert_eq!(point.value.unwrap(), quad(&[x, y, z]).unwrap());
    }
    // Resumed from its first ten points, the same table; the rest evaluated afresh.
    let resumed = run_with(
        &req,
        &quad,
        &ExploreOptions {
            threads: None,
            resume: full.points[..10].to_vec(),
            resume_header: Some(full.header.clone()),
        },
    )
    .unwrap();
    assert_eq!(resumed.points, full.points);
    assert_eq!(
        resumed.report.point_table.sha256,
        full.report.point_table.sha256
    );
    // A point recorded under another frame is not this request's.
    let mut foreign = full.points[..1].to_vec();
    foreign[0].frame_index = Some(1);
    assert!(run_with(
        &req,
        &quad,
        &ExploreOptions {
            threads: None,
            resume: foreign,
            resume_header: Some(full.header.clone()),
        },
    )
    .unwrap_err()
    .contains("does not match"));
    // Without a frame, nothing of it is written.
    let mut plain = framed(values);
    plain.design = DesignSpec::TensorGrid {
        points_per_axis: 3,
        max_candidates: 1000,
        frame: None,
    };
    let plain = run_with(&plain, &quad, &ExploreOptions::default()).unwrap();
    let report = serde_json::to_string(&plain.report).unwrap();
    let points = serde_json::to_string(&plain.points).unwrap();
    assert!(!report.contains("frame") && !points.contains("frame"));
}

#[test]
fn a_frame_coordinate_is_refused_where_it_is_ambiguous_or_scanned() {
    let refused = |req: ExplorationRequest| req.validate().unwrap_err();
    assert_eq!(
        refused(framed(vec![1.0, 1.0])),
        "a frame coordinate's values are distinct: a frame is never ambiguous"
    );
    assert_eq!(
        refused(framed(vec![])),
        "a frame coordinate declares at least one value"
    );
    assert_eq!(
        refused(framed(vec![f64::NAN])),
        "a frame coordinate's values are finite"
    );
    let mut scanned = framed(vec![1.0]);
    if let DesignSpec::TensorGrid { frame: Some(f), .. } = &mut scanned.design {
        f.coordinate = "x".into();
    }
    assert_eq!(
        refused(scanned),
        "the frame coordinate \"x\" is a scanned axis; a frame steps another coordinate"
    );
    let mut summarized = framed(vec![1.0]);
    summarized.summaries = vec![SummarySpec::Projections {
        evaluand: "nll".into(),
        bins: 4,
    }];
    assert!(refused(summarized).starts_with("a frame axis repeats the grid"));
    let mut big = framed(vec![1.0, 2.0]);
    if let DesignSpec::TensorGrid { max_candidates, .. } = &mut big.design {
        *max_candidates = 10;
    }
    assert_eq!(
        refused(big),
        "tensor grid of 3^2 points x 2 frames exceeds max_candidates = 10"
    );
    let mut unknown = framed(vec![1.0]);
    if let DesignSpec::TensorGrid { frame: Some(f), .. } = &mut unknown.design {
        f.coordinate = "w".into();
    }
    assert!(run_with(&unknown, &quad, &ExploreOptions::default())
        .unwrap_err()
        .starts_with("frame coordinate \"w\" is not a model chart coordinate"));
}

// The correlated quadratic plus an x-z coupling, so a gradient read at the wrong frame value of z
// (or with z's component left in) would miss: df/dx = 2x + 1.8y + 0.7z, df/dy = 1.8x + 2y.
fn coupled(c: &[f64]) -> Result<f64, String> {
    if c[0] < -0.9 && c[1] < -0.9 {
        return Err("objective fails in the corner".into());
    }
    Ok(quad(c)? + 0.7 * c[0] * c[2])
}

fn coupled_gradient(c: &[f64]) -> Result<Vec<f64>, String> {
    if c[0] > 0.9 && c[1] > 0.9 {
        return Err("gradient fails in the corner".into());
    }
    let mut g = quad_gradient(c)?;
    g[0] += 0.7 * c[2];
    g[2] += 0.7 * c[0];
    Ok(g)
}

fn run_with_gradient(
    request: &ExplorationRequest,
    threads: Option<usize>,
) -> Result<Exploration, String> {
    let natural = |c: &[f64]| Ok(c.to_vec());
    let ctx = SurfaceContext {
        anchor_kind: "model".into(),
        coordinate_labels: vec!["x".into(), "y".into(), "z".into()],
        natural_parameter_names: vec!["x".into(), "y".into(), "z".into()],
        anchor: vec![0.0, 0.0, 0.25],
        charts: vec!["identity".into(); 3],
        evaluand_description: "analytic".into(),
        gradient_objective: None,
        objective_name: None,
        random_effect_treatment: "none".into(),
        objective: &coupled,
        blocks: None,
        natural: &natural,
        gradient: Some(&coupled_gradient),
        metric: None,
        metric_description: String::new(),
    };
    explore_surface_with(
        request,
        &ctx,
        lineage(),
        &ExploreOptions {
            threads,
            ..ExploreOptions::default()
        },
    )
}

fn differential() -> Vec<SummarySpec> {
    vec![SummarySpec::GridDifferential {
        evaluand: "nll".into(),
    }]
}

/// The closed-form differential on the scanned axes at a point held at `z`.
fn closed_form(x: f64, y: f64, z: f64) -> [f64; 2] {
    [2.0 * x + 1.8 * y + 0.7 * z, 1.8 * x + 2.0 * y]
}

#[test]
fn a_grid_differential_keeps_the_exact_gradient_at_every_grid_point() {
    // Unframed: z held at the anchor's 0.25.
    let mut req = framed(vec![1.0]);
    req.design = DesignSpec::TensorGrid {
        points_per_axis: 3,
        max_candidates: 1000,
        frame: None,
    };
    req.summaries = differential();
    let out = run_with_gradient(&req, None).unwrap();
    let mut seen = (0, 0, 0);
    for p in &out.points {
        let (x, y) = (p.axis_values[0], p.axis_values[1]);
        match (&p.axis_gradient, &p.gradient_failure, p.value) {
            (Some(g), None, Some(_)) => {
                assert_eq!(g.len(), 2, "the gradient is over the scanned axes");
                let want = closed_form(x, y, 0.25);
                for k in 0..2 {
                    assert!((g[k] - want[k]).abs() <= 1e-15 * (1.0 + want[k].abs()));
                }
                seen.0 += 1;
            }
            (None, Some(reason), Some(_)) => {
                assert!(x > 0.9 && y > 0.9);
                assert_eq!(reason, "gradient fails in the corner");
                seen.1 += 1;
            }
            (None, None, None) => {
                assert!(x < -0.9 && y < -0.9);
                assert_eq!(p.status, PointStatus::EvaluationFailed);
                seen.2 += 1;
            }
            other => panic!("point {}: {other:?}", p.point_id),
        }
    }
    assert_eq!(seen, (7, 1, 1));
    let [SummaryResult::GridDifferential(summary)] = out.report.summaries.as_slice() else {
        panic!("{:?}", out.report.summaries);
    };
    assert_eq!(summary.coordinates, ["x", "y"]);
    assert_eq!(
        (
            summary.points_total,
            summary.points_with_gradient,
            summary.points_gradient_failed,
            summary.points_failed,
            summary.points_not_converged
        ),
        (9, 7, 1, 1, 0)
    );
    assert!(summary.gradient.contains("held-at-anchor"));

    // The same grid without the summary keeps no gradient: its table is unchanged by the option.
    req.summaries = vec![];
    let plain = run_with_gradient(&req, None).unwrap();
    assert!(plain
        .points
        .iter()
        .all(|p| p.axis_gradient.is_none() && p.gradient_failure.is_none()));
    let text = serde_json::to_string(&plain.points).unwrap();
    assert!(!text.contains("axis_gradient") && !text.contains("gradient_failure"));
}

#[test]
fn a_framed_grid_differential_is_read_at_each_frame_and_keeps_the_scanned_axes_only() {
    let values = vec![2.0, -1.0, 0.5];
    let mut req = framed(values.clone());
    req.summaries = differential();
    let one = run_with_gradient(&req, Some(1)).unwrap();
    for p in one.points.iter().filter(|p| p.axis_gradient.is_some()) {
        let g = p.axis_gradient.as_ref().unwrap();
        assert_eq!(g.len(), 2, "the frame coordinate's component is not kept");
        let z = values[p.frame_index.unwrap()];
        let want = closed_form(p.axis_values[0], p.axis_values[1], z);
        for k in 0..2 {
            assert!((g[k] - want[k]).abs() <= 1e-15 * (1.0 + want[k].abs()));
        }
    }
    let [SummaryResult::GridDifferential(summary)] = one.report.summaries.as_slice() else {
        panic!("{:?}", one.report.summaries);
    };
    assert_eq!(summary.coordinates, ["x", "y"]);
    assert_eq!(
        (summary.points_total, summary.points_with_gradient),
        (27, 21)
    );
    // Thread-invariant to the bit, table and report alike.
    for threads in [2, 8] {
        let other = run_with_gradient(&req, Some(threads)).unwrap();
        assert_eq!(other.points, one.points);
        assert_eq!(
            serde_json::to_string(&other.report).unwrap(),
            serde_json::to_string(&one.report).unwrap()
        );
    }
    // Resumed from its first ten points (already split by frame), the same table.
    let natural = |c: &[f64]| Ok(c.to_vec());
    let ctx = SurfaceContext {
        anchor_kind: "model".into(),
        coordinate_labels: vec!["x".into(), "y".into(), "z".into()],
        natural_parameter_names: vec!["x".into(), "y".into(), "z".into()],
        anchor: vec![0.0, 0.0, 0.25],
        charts: vec!["identity".into(); 3],
        evaluand_description: "analytic".into(),
        gradient_objective: None,
        objective_name: None,
        random_effect_treatment: "none".into(),
        objective: &coupled,
        blocks: None,
        natural: &natural,
        gradient: Some(&coupled_gradient),
        metric: None,
        metric_description: String::new(),
    };
    let resumed = explore_surface_with(
        &req,
        &ctx,
        lineage(),
        &ExploreOptions {
            threads: None,
            resume: one.points[..10].to_vec(),
            resume_header: Some(one.header.clone()),
        },
    )
    .unwrap();
    assert_eq!(resumed.points, one.points);
}

#[test]
fn a_grid_differential_is_refused_off_a_tensor_grid_or_off_the_likelihood() {
    let mut sobol = sobol_request(4, 1, 5, 1);
    sobol.summaries = differential();
    assert_eq!(
        sobol.validate().unwrap_err(),
        "grid_differential requires a tensor_grid design"
    );
    let mut metric = framed(vec![1.0]);
    metric.summaries = differential();
    assert!(metric.validate().is_ok(), "a frame takes grid_differential");
    metric.evaluands = vec![metric_evaluand(
        EvaluandKind::MetricLogDeterminant,
        Some(RadialMetric::ExpectedBlockProduct),
    )];
    metric.summaries = vec![SummarySpec::GridDifferential {
        evaluand: metric.evaluands[0].id.clone(),
    }];
    assert!(metric.validate().unwrap_err().contains("grid_differential"));
    // Without a gradient provider, the summary is refused before any point is evaluated.
    let mut req = framed(vec![1.0]);
    req.summaries = differential();
    assert!(run_with(&req, &quad, &ExploreOptions::default())
        .unwrap_err()
        .starts_with(
            "gradient_activity and grid_differential need a surface that provides a gradient"
        ));
}

// ---- Refusals and degenerate summaries of the driver (issue #432) ---------------------------

/// Fails everywhere except at the anchor (the origin), so every off-anchor point fails.
fn only_at_origin(c: &[f64]) -> Result<f64, String> {
    if c.iter().all(|v| *v == 0.0) {
        quad(c)
    } else {
        Err("off the synthetic support".into())
    }
}

#[test]
fn a_stream_header_names_a_schema_or_objective_mismatch_and_a_malformed_header_is_refused() {
    let header = StreamHeader {
        schema_version: "mantra.surface-exploration-points/v1alpha1".into(),
        request_sha256: "0".repeat(64),
        marginal_approximation: MarginalApproximation::default(),
        objective_name: None,
        anchor_kind: "model".into(),
        anchor_coordinates: vec![0.0, 1.0],
    };
    assert!(header.check_matches(&header.clone()).is_ok());
    let mut other = header.clone();
    other.schema_version = "mantra.surface-exploration-points/v0".into();
    let err = other.check_matches(&header).unwrap_err();
    assert!(
        err.contains(
            "stream schema \"mantra.surface-exploration-points/v0\" vs \
             \"mantra.surface-exploration-points/v1alpha1\""
        ),
        "{err}"
    );
    // A stream scored as the fixed-effects likelihood is not a stream of the declared approximation,
    // whichever side names it.
    let mut named = header.clone();
    named.objective_name = Some("FixedEffectsLikelihood".into());
    let err = named.check_matches(&header).unwrap_err();
    assert!(
        err.contains(
            "objective FixedEffectsLikelihood in the stream vs (the declared approximation) in \
             this run"
        ),
        "{err}"
    );
    let err = header.check_matches(&named).unwrap_err();
    assert!(
        err.contains(
            "objective (the declared approximation) in the stream vs FixedEffectsLikelihood in \
             this run"
        ),
        "{err}"
    );
    // A header line that does not parse is refused with its line number.
    let err = parse_point_stream("{\"stream_header\": {\"schema_version\": 3}}\n").unwrap_err();
    assert!(err.starts_with("line 1: "), "{err}");
}

#[test]
fn an_unknown_axis_and_a_resume_point_outside_the_design_are_refused_by_name() {
    let mut unknown = request(NuisanceTreatment::HeldAtAnchor, 3, vec![]);
    unknown.axes[0].coordinate = "w".into();
    let err = run(&unknown, &quad, vec![0.0; 3]).unwrap_err();
    assert_eq!(
        err,
        "axis coordinate \"w\" is not a model chart coordinate; available: [\"x\", \"y\", \"z\"]"
    );
    let req = request(NuisanceTreatment::HeldAtAnchor, 3, vec![]);
    let full = run(&req, &quad, vec![0.0; 3]).unwrap();
    let mut outside = full.points[0].clone();
    outside.point_id = 7;
    let err = explore_surface_with(
        &req,
        &SurfaceContext {
            anchor_kind: "model".into(),
            coordinate_labels: vec!["x".into(), "y".into(), "z".into()],
            natural_parameter_names: vec!["x".into(), "y".into(), "z".into()],
            anchor: vec![0.0; 3],
            charts: vec!["identity".into(); 3],
            evaluand_description: "analytic quadratic".into(),
            gradient_objective: None,
            objective_name: None,
            random_effect_treatment: "none".into(),
            objective: &quad,
            blocks: None,
            natural: &|c: &[f64]| Ok(c.to_vec()),
            gradient: None,
            metric: None,
            metric_description: String::new(),
        },
        lineage(),
        &ExploreOptions {
            threads: None,
            resume: vec![outside],
            resume_header: Some(full.header.clone()),
        },
    )
    .unwrap_err();
    assert_eq!(err, "resume point 7 is outside this request's design");
}

#[test]
fn a_confidence_set_with_no_successful_point_is_refused_and_a_design_minimum_is_named() {
    let set = vec![SummarySpec::ProfileConfidenceSet {
        evaluand: "nll".into(),
        level: 0.95,
    }];
    let profiled = || NuisanceTreatment::Profiled {
        profile: ProfilePolicy::default(),
    };
    // Four grid points, none at the origin: every point fails and no set can be read.
    let err = run(
        &request(profiled(), 4, set.clone()),
        &only_at_origin,
        vec![0.0; 3],
    )
    .unwrap_err();
    assert_eq!(err, "no successful point: the confidence set is undefined");

    // On a Sobol' design whose anchor (x = 0.9, objective 0.81) lies above the design's profile
    // minimum, the reference is the design minimum, and the report says it may exceed the true one.
    let mut r = sobol_request(6, 1, 3, 1);
    r.nuisance_treatment = profiled();
    r.summaries = set;
    let out = run(&r, &quad, vec![0.9, 0.0, 0.0]).unwrap();
    let SummaryResult::ProfileConfidenceSet {
        points_in_set,
        points_evaluated,
        reference_minimum,
        reference_minimum_source,
        ..
    } = &out.report.summaries[0]
    else {
        panic!("not a confidence set")
    };
    assert_eq!(
        reference_minimum_source,
        "design_minimum_may_exceed_true_minimum"
    );
    let values: Vec<f64> = out.points.iter().filter_map(|p| p.value).collect();
    let min = values.iter().cloned().fold(f64::INFINITY, f64::min);
    assert_eq!(*reference_minimum, min);
    assert!(min < 0.81);
    let threshold = 0.5 * chi_square_quantile(0.95, 1).unwrap();
    assert_eq!(*points_evaluated, values.len());
    assert_eq!(
        *points_in_set,
        values.iter().filter(|v| **v - min <= threshold).count()
    );
}

type Gradient = dyn Fn(&[f64]) -> Result<Vec<f64>, String> + Sync;

#[test]
fn gradient_activity_needs_one_gradient_and_names_a_declared_objective() {
    let natural = |c: &[f64]| Ok(c.to_vec());
    let go = |nuisance: NuisanceTreatment, gradient: &Gradient, objective_name: Option<String>| {
        let mut r = sobol_request(5, 1, 5, 1);
        r.nuisance_treatment = nuisance;
        r.summaries = vec![SummarySpec::GradientActivity {
            evaluand: "nll".into(),
        }];
        let ctx = SurfaceContext {
            anchor_kind: "model".into(),
            coordinate_labels: vec!["x".into(), "y".into(), "z".into()],
            natural_parameter_names: vec!["x".into(), "y".into(), "z".into()],
            anchor: vec![0.0; 3],
            charts: vec!["identity".into(); 3],
            evaluand_description: "analytic".into(),
            gradient_objective: objective_name,
            objective_name: None,
            random_effect_treatment: "none".into(),
            objective: &quad,
            blocks: None,
            natural: &natural,
            gradient: Some(gradient),
            metric: None,
            metric_description: String::new(),
        };
        explore_surface_with(&r, &ctx, lineage(), &ExploreOptions::default())
    };
    // A gradient that fails at every point leaves the matrix with no row.
    let failing = |_: &[f64]| -> Result<Vec<f64>, String> { Err("no gradient here".into()) };
    let err = go(NuisanceTreatment::HeldAtAnchor, &failing, None).unwrap_err();
    assert_eq!(err, "no point has both an objective value and a gradient");
    // A profiled surface of a declared objective names that objective and the envelope theorem.
    let out = go(
        NuisanceTreatment::Profiled {
            profile: ProfilePolicy::default(),
        },
        &quad_gradient,
        Some("AdaptiveGaussHermiteContinuous".into()),
    )
    .unwrap();
    let SummaryResult::GradientActivity(g) = &out.report.summaries[0] else {
        panic!("not a gradient activity")
    };
    assert!(
        g.gradient.starts_with(
            "axis components of the exact chart gradient of the observed \
             AdaptiveGaussHermiteContinuous objective"
        ) && g.gradient.contains("envelope theorem"),
        "{}",
        g.gradient
    );
    assert_eq!(g.points_used, g.points_total);
}

#[test]
fn every_start_keeps_its_own_status_at_a_bound_short_of_convergence_or_failed() {
    let profiled = |policy: ProfilePolicy, points: usize| {
        request(
            NuisanceTreatment::Profiled { profile: policy },
            points,
            vec![],
        )
    };
    let high_z = ProfileStart {
        label: "high_z".into(),
        values: vec![nv("z", 2.0)],
    };
    // Both starts end on the declared bound z >= 0.5: each is `at_bound`, and they agree.
    let out = run(
        &profiled(
            ProfilePolicy {
                bounds: vec![ChartBound {
                    coordinate: "z".into(),
                    min: Some(0.5),
                    max: None,
                }],
                extra_starts: vec![high_z.clone()],
                ..ProfilePolicy::default()
            },
            3,
        ),
        &quad,
        vec![0.0, 0.0, 1.0],
    )
    .unwrap();
    for p in &out.points {
        assert_eq!(p.status, PointStatus::ProfileAtBound);
        let statuses: Vec<&str> = p.starts.iter().map(|s| s.status.as_str()).collect();
        assert_eq!(statuses, ["at_bound", "at_bound"]);
        let x = p.axis_values[0];
        let expected = 0.19 * x * x + 0.5 * 3.0 * 0.25;
        for s in &p.starts {
            assert!((s.value.unwrap() - expected).abs() < 1e-6, "{x}: {s:?}");
        }
        assert_eq!(p.multi_start_disagreement, Some(false));
    }

    // One iteration from cold starts on the double well stops short at every start.
    let out = run(
        &profiled(
            ProfilePolicy {
                warm_start: false,
                max_iterations: 1,
                gradient_tolerance: 1e-12,
                extra_starts: vec![start("left", -1.4)],
                ..ProfilePolicy::default()
            },
            3,
        ),
        &wells,
        vec![0.0, 0.5, 0.0],
    )
    .unwrap();
    assert_eq!(out.report.denominators.profile_not_converged, 3);
    for p in &out.points {
        assert_eq!(p.status, PointStatus::ProfileNotConverged);
        assert!(p.starts.iter().all(|s| s.status == "not_converged"));
        // Neither converged, so the lower of the two is kept and no disagreement is claimed.
        assert_eq!(p.multi_start_disagreement, Some(false));
        assert_eq!(p.starts.iter().filter(|s| s.selected).count(), 1);
    }

    // Where every start fails, the point fails with the primary start's reason.
    let out = run(
        &profiled(
            ProfilePolicy {
                extra_starts: vec![high_z],
                ..ProfilePolicy::default()
            },
            2,
        ),
        &only_at_origin,
        vec![0.0; 3],
    )
    .unwrap();
    assert_eq!(out.report.denominators.failed, 2);
    for p in &out.points {
        assert_eq!(p.status, PointStatus::EvaluationFailed);
        assert!(p
            .starts
            .iter()
            .all(|s| s.status == "evaluation_failed" && !s.selected));
        assert!(p.failure.as_deref().unwrap().contains("synthetic support"));
    }
}
