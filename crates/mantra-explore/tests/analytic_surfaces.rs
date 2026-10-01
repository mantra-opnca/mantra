//! Stage 1 evidence on exact surfaces: a correlated quadratic has closed-form held slices,
//! profiles and confidence crossings, so a profile that silently fixed nuisance coordinates (or a
//! slice that pretended to be a profile) would fail these comparisons.

use mantra_explore::*;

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
        random_effect_treatment: "none".into(),
        objective,
        natural: &natural,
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
        anchor: AnchorSpec::Model,
        axes: vec![AxisSpec {
            coordinate: "x".into(),
            range: AxisRange::ChartAbsolute {
                min: -3.0,
                max: 3.0,
            },
        }],
        nuisance_treatment: nuisance,
        evaluands: vec![EvaluandSpec {
            id: "nll".into(),
            kind: EvaluandKind::LaplaceContinuousObservedNll,
        }],
        design: DesignSpec::TensorGrid {
            points_per_axis: n,
            max_candidates: 1000,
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
        assert!((h.nll.unwrap() - 0.5 * H[0][0] * x * x).abs() < 1e-12);
        assert!(
            (p.nll.unwrap() - 0.5 * schur * x * x).abs() < 1e-8,
            "x = {x}"
        );
    }
    // The ridge: at |x| = 3 the held slice overstates the profile by a factor Hxx / Schur ~ 5.3.
    let (h, p) = (held.points.last().unwrap(), profiled.points.last().unwrap());
    assert!(h.nll.unwrap() > 4.0 * p.nll.unwrap());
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
    wide.axes[0].range = AxisRange::ChartAbsolute {
        min: -5.0,
        max: 5.0,
    };
    let out = run(&wide, &quad, vec![0.0; 3]).unwrap();
    let SummaryResult::ProfileConfidenceSet {
        lower_crossing,
        upper_crossing,
        threshold,
        ..
    } = &out.report.summaries[0];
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
    short.axes[0].range = AxisRange::ChartAbsolute {
        min: -0.5,
        max: 0.5,
    };
    let out = run(&short, &quad, vec![0.0; 3]).unwrap();
    let SummaryResult::ProfileConfidenceSet {
        lower_crossing,
        range_ended_before_lower_crossing,
        range_ended_before_upper_crossing,
        ..
    } = &out.report.summaries[0];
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
        assert!((p.nll.unwrap() - q.nll.unwrap()).abs() < 1e-7);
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
        .all(|p| p.nll.is_none() && p.failure.is_some()));
}

#[test]
fn point_table_hash_matches_the_table_and_requests_are_validated() {
    let out = run(
        &request(NuisanceTreatment::HeldAtAnchor, 5, vec![]),
        &quad,
        vec![0.0; 3],
    )
    .unwrap();
    let table = point_table_ndjson(&out.points).unwrap();
    assert_eq!(table.lines().count(), out.report.point_table.rows);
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
    };
    bad.axes.push(bad.axes[0].clone());
    assert!(bad.validate().is_err());
}

#[test]
fn chi_square_quantiles() {
    assert!((chi_square_quantile(0.95, 1).unwrap() - 3.841458820694124).abs() < 1e-6);
    assert!((chi_square_quantile(0.99, 1).unwrap() - 6.634896601021213).abs() < 1e-6);
    assert!((chi_square_quantile(0.95, 2).unwrap() - 5.991464547107979).abs() < 1e-12);
    assert!(chi_square_quantile(0.95, 3).is_err());
}
