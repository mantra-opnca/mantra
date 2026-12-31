//! Stage 3 evidence: Saltelli first/total indices and gradient activity against closed forms.
//! Ishigami and Sobol-G have analytical indices, so an estimator with the wrong pairing (A and B
//! sharing a scramble), a wrong normalization, or silently dropped failures would miss them.

use mantra_explore::*;
use mantra_types::math;
use std::f64::consts::PI;

type Obj = dyn Fn(&[f64]) -> Result<f64, String> + Sync;
type Grad = dyn Fn(&[f64]) -> Result<Vec<f64>, String> + Sync;

fn lineage() -> Lineage {
    Lineage {
        model_sha256: "m".into(),
        events_sha256: "e".into(),
        request_sha256: "r".into(),
        runtime_policy_sha256: "p".into(),
        engine_version: "test".into(),
    }
}

fn request(
    d: usize,
    min: f64,
    max: f64,
    design: DesignSpec,
    summaries: Vec<SummarySpec>,
) -> ExplorationRequest {
    ExplorationRequest {
        schema_version: SURFACE_EXPLORATION_REQUEST_SCHEMA.into(),
        marginal_approximation: Default::default(),
        anchor: AnchorSpec::Model,
        axes: (0..d)
            .map(|i| AxisSpec {
                target: CoordinateTarget::parameter(format!("x{i}")),
                range: Some(CoordinateRange::chart(min, max)),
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
        summaries,
    }
}

fn run(
    d: usize,
    request: &ExplorationRequest,
    f: &Obj,
    g: Option<&Grad>,
    options: &ExploreOptions,
) -> Result<Exploration, String> {
    let natural = |c: &[f64]| Ok(c.to_vec());
    let labels: Vec<String> = (0..d).map(|i| format!("x{i}")).collect();
    let ctx = SurfaceContext {
        anchor_kind: "model".into(),
        coordinates: labels.iter().map(ChartCoordinate::unmodelled).collect(),
        natural_parameter_names: labels,
        anchor: vec![0.0; d],
        plan: None,
        evaluand_description: "analytic".into(),
        gradient_objective: None,
        objective_name: None,
        random_effect_treatment: "none".into(),
        objective: f,
        blocks: None,
        natural: &natural,
        gradient: g,
        metric: None,
        metric_description: String::new(),
    };
    explore_surface_with(request, &ctx, lineage(), options)
}

fn saltelli(log2: u32, reps: usize, seed: u64) -> DesignSpec {
    DesignSpec::SaltelliSobol {
        log2_points: log2,
        replicates: reps,
        seed,
        max_candidates: 1 << 22,
    }
}

fn indices(out: &Exploration) -> &SobolIndicesResult {
    out.report
        .summaries
        .iter()
        .find_map(|s| match s {
            SummaryResult::SobolIndices(r) => Some(r),
            _ => None,
        })
        .expect("sobol summary")
}

const A: f64 = 7.0;
const B: f64 = 0.1;

fn ishigami(x: &[f64]) -> Result<f64, String> {
    Ok(math::sin(x[0]) + A * math::sin(x[1]).powi(2) + B * x[2].powi(4) * math::sin(x[0]))
}

/// Closed-form Ishigami first-order and total indices.
fn ishigami_exact() -> ([f64; 3], [f64; 3], f64) {
    let v = A * A / 8.0 + B * PI.powi(4) / 5.0 + B * B * PI.powi(8) / 18.0 + 0.5;
    let v1 = 0.5 * (1.0 + B * PI.powi(4) / 5.0).powi(2);
    let v2 = A * A / 8.0;
    let v13 = 8.0 * B * B * PI.powi(8) / 225.0;
    ([v1 / v, v2 / v, 0.0], [(v1 + v13) / v, v2 / v, v13 / v], v)
}

#[test]
fn ishigami_indices_match_the_closed_form() {
    let (s, st, var) = ishigami_exact();
    let req = request(
        3,
        -PI,
        PI,
        saltelli(12, 8, 11),
        vec![SummarySpec::SobolIndices {
            evaluand: "f".into(),
            bootstrap: None,
        }],
    );
    let out = run(3, &req, &ishigami, None, &ExploreOptions::default()).unwrap();
    let r = indices(&out);
    assert_eq!(out.report.denominators.requested, (1 << 12) * 5 * 8);
    assert_eq!(r.rows_complete, r.rows_total);
    assert!((r.variance.unwrap() - var).abs() < 0.25, "{:?}", r.variance);
    for (i, ix) in r.indices.iter().enumerate() {
        assert!(
            (ix.first_order.unwrap() - s[i]).abs() < 0.02,
            "S{i}: {:?} vs {}",
            ix.first_order,
            s[i]
        );
        assert!(
            (ix.total.unwrap() - st[i]).abs() < 0.02,
            "ST{i}: {:?} vs {}",
            ix.total,
            st[i]
        );
        // The replicate SD is reported and is small next to the tolerance above.
        assert!(ix.total_replicate_sd.unwrap() < 0.05);
    }
    // x3 has no first-order effect but a large total one (interaction with x1): a first-order-only
    // screen would call it inert.
    assert!(r.indices[2].first_order.unwrap().abs() < 0.02);
    assert!(r.indices[2].total.unwrap() > 0.2);
    // No failures: the indicator is constant and has no indices.
    assert_eq!(r.failure_indicator.failure_probability, 0.0);
    assert!(r.failure_indicator.indices.is_none());
}

#[test]
fn sobol_g_indices_match_the_closed_form() {
    let a = [0.0, 1.0, 4.5, 9.0, 99.0, 99.0];
    let d = a.len();
    let g = move |x: &[f64]| -> Result<f64, String> {
        Ok(x.iter()
            .zip(a)
            .map(|(x, a)| ((4.0 * x - 2.0).abs() + a) / (1.0 + a))
            .product())
    };
    let vi: Vec<f64> = a.iter().map(|a| 1.0 / (3.0 * (1.0 + a).powi(2))).collect();
    let v: f64 = vi.iter().map(|v| 1.0 + v).product::<f64>() - 1.0;
    let req = request(
        d,
        0.0,
        1.0,
        saltelli(12, 8, 5),
        vec![SummarySpec::SobolIndices {
            evaluand: "f".into(),
            bootstrap: None,
        }],
    );
    let out = run(d, &req, &g, None, &ExploreOptions::default()).unwrap();
    let r = indices(&out);
    for i in 0..d {
        let s = vi[i] / v;
        let st = vi[i]
            * (0..d)
                .filter(|&j| j != i)
                .map(|j| 1.0 + vi[j])
                .product::<f64>()
            / v;
        let ix = &r.indices[i];
        assert!((ix.first_order.unwrap() - s).abs() < 0.02, "S{i}");
        assert!((ix.total.unwrap() - st).abs() < 0.02, "ST{i}");
    }
}

#[test]
fn failures_stay_counted_and_get_their_own_indices() {
    // Fails exactly when x0 > 1.5 (about a 0.24 fraction of the box [-pi, pi]); the objective
    // elsewhere is the Ishigami function.
    let f = |x: &[f64]| -> Result<f64, String> {
        if x[0] > 1.5 {
            Err("injected".into())
        } else {
            ishigami(x)
        }
    };
    let req = request(
        3,
        -PI,
        PI,
        saltelli(11, 6, 3),
        vec![SummarySpec::SobolIndices {
            evaluand: "f".into(),
            bootstrap: None,
        }],
    );
    let out = run(3, &req, &f, None, &ExploreOptions::default()).unwrap();
    let d = &out.report.denominators;
    assert!(d.failed > 0 && d.attempted == d.requested);
    let r = indices(&out);
    assert!(r.rows_complete < r.rows_total, "selection must be visible");
    // Failure probability is (pi - 1.5) / 2 pi up to AB points reusing B's column.
    let p = r.failure_indicator.failure_probability;
    assert!((p - (PI - 1.5) / (2.0 * PI)).abs() < 0.02, "p = {p}");
    // Only x0 drives failure: its first-order index is ~1, the others' totals ~0.
    let fi = r.failure_indicator.indices.as_ref().unwrap();
    assert!(fi[0].first_order.unwrap() > 0.95, "{:?}", fi[0]);
    assert!(fi[1].total.unwrap() < 0.02 && fi[2].total.unwrap() < 0.02);
}

#[test]
fn clipped_copies_are_flagged_and_raw_values_are_kept() {
    // x1 and x2 are inert, so their first-order estimates are noise around zero and some lie
    // below zero in at least one coordinate/replicate combination; the raw value must survive.
    let f = |x: &[f64]| Ok(x[0] + 1e-3 * math::sin(7.0 * x[1]));
    let req = request(
        3,
        -1.0,
        1.0,
        saltelli(6, 3, 17),
        vec![SummarySpec::SobolIndices {
            evaluand: "f".into(),
            bootstrap: None,
        }],
    );
    let out = run(3, &req, &f, None, &ExploreOptions::default()).unwrap();
    let r = indices(&out);
    for ix in &r.indices {
        let raw = ix.first_order.unwrap();
        assert_eq!(ix.first_order_clipped.unwrap(), raw.clamp(0.0, 1.0));
        assert_eq!(
            ix.clipped,
            ix.first_order_clipped != ix.first_order || ix.total_clipped != ix.total
        );
    }
    assert!((r.indices[0].first_order.unwrap() - 1.0).abs() < 1e-2);
}

#[test]
fn saltelli_design_is_thread_invariant_and_resumable() {
    let req = request(
        3,
        -PI,
        PI,
        saltelli(7, 2, 9),
        vec![SummarySpec::SobolIndices {
            evaluand: "f".into(),
            bootstrap: None,
        }],
    );
    let one = ExploreOptions {
        threads: Some(1),
        ..Default::default()
    };
    let many = ExploreOptions {
        threads: Some(4),
        ..Default::default()
    };
    let a = run(3, &req, &ishigami, None, &one).unwrap();
    let b = run(3, &req, &ishigami, None, &many).unwrap();
    assert_eq!(a.report.point_table.sha256, b.report.point_table.sha256);
    assert_eq!(a.report.summaries, b.report.summaries);
    // Resume from the first half: identical table and summary.
    let half = a.points[..a.points.len() / 2].to_vec();
    let resumed = run(
        3,
        &req,
        &ishigami,
        None,
        &ExploreOptions {
            resume: half,
            resume_header: Some(a.header.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        a.report.point_table.sha256,
        resumed.report.point_table.sha256
    );
    // Roles are recorded: A, B and one AB block per axis.
    let roles: std::collections::BTreeSet<_> =
        a.points.iter().filter_map(|p| p.role.clone()).collect();
    assert_eq!(roles.len(), 5);
}

fn activity(out: &Exploration) -> &GradientActivityResult {
    out.report
        .summaries
        .iter()
        .find_map(|s| match s {
            SummaryResult::GradientActivity(r) => Some(r),
            _ => None,
        })
        .expect("activity summary")
}

fn sobol(log2: u32, reps: usize) -> DesignSpec {
    DesignSpec::ScrambledSobol {
        log2_points: log2,
        replicates: reps,
        seed: 4,
        max_candidates: 1 << 22,
    }
}

#[test]
fn linear_function_has_a_rank_one_activity_matrix_along_its_gradient() {
    // f = a . x: C = a a^T exactly (rank one), top eigenvector parallel to a.
    let a = [3.0, -4.0, 0.0];
    let f = move |x: &[f64]| Ok(a.iter().zip(x).map(|(a, x)| a * x).sum());
    let g = move |_: &[f64]| Ok(a.to_vec());
    let req = request(
        3,
        -1.0,
        1.0,
        sobol(6, 1),
        vec![SummarySpec::GradientActivity {
            evaluand: "f".into(),
        }],
    );
    let out = run(3, &req, &f, Some(&g), &ExploreOptions::default()).unwrap();
    let r = activity(&out);
    assert!((r.eigenvalues[0] - 25.0).abs() < 1e-9);
    assert!(r.eigenvalues[1].abs() < 1e-9 && r.eigenvalues[2].abs() < 1e-9);
    let v = &r.eigenvectors[0];
    assert!((v[0].abs() - 0.6).abs() < 1e-9 && (v[1].abs() - 0.8).abs() < 1e-9);
    assert!(v[0] * v[1] < 0.0, "sign pattern of (3, -4)");
    assert!((r.matrix[0][1] + 12.0).abs() < 1e-9);
    // DGSM bound is exact for a linear function on a uniform box: S_T,i = a_i^2 / sum a^2 and
    // (b-a)^2 nu / (pi^2 V) = 4 a_i^2 / (pi^2 sum a^2 / 3) = (12/pi^2) S_T,i >= S_T,i.
    let st0 = 9.0 / 25.0;
    let bound = r.dgsm[0].total_index_upper_bound.unwrap();
    assert!(
        bound >= st0 && (bound - 12.0 / (PI * PI) * st0).abs() < 0.02,
        "{bound}"
    );
}

#[test]
fn ishigami_dgsm_matches_closed_form_and_bounds_total_indices() {
    let grad = |x: &[f64]| -> Result<Vec<f64>, String> {
        Ok(vec![
            math::cos(x[0]) * (1.0 + B * x[2].powi(4)),
            A * math::sin(2.0 * x[1]),
            4.0 * B * x[2].powi(3) * math::sin(x[0]),
        ])
    };
    let req = request(
        3,
        -PI,
        PI,
        sobol(12, 8),
        vec![SummarySpec::GradientActivity {
            evaluand: "f".into(),
        }],
    );
    let out = run(3, &req, &ishigami, Some(&grad), &ExploreOptions::default()).unwrap();
    let r = activity(&out);
    let nu = [
        0.5 * (1.0 + 0.2 * PI.powi(4) / 5.0 + 0.01 * PI.powi(8) / 9.0),
        A * A / 2.0,
        0.08 * PI.powi(6) / 7.0,
    ];
    let (_, st, _) = ishigami_exact();
    for i in 0..3 {
        let rel = (r.dgsm[i].nu - nu[i]).abs() / nu[i];
        assert!(rel < 0.01, "nu{i}: {} vs {}", r.dgsm[i].nu, nu[i]);
        assert!(
            r.dgsm[i].total_index_upper_bound.unwrap() >= st[i],
            "bound {i}"
        );
    }
    let trace: f64 = r.eigenvalues.iter().sum();
    assert!((trace - nu.iter().sum::<f64>()).abs() / trace < 0.01);
    assert!(r.eigenvalues.windows(2).all(|w| w[0] >= w[1]));
    assert_eq!(r.points_gradient_failed, 0);
}

#[test]
fn gradient_failures_are_counted_not_dropped() {
    let g = |x: &[f64]| -> Result<Vec<f64>, String> {
        if x[0] > 0.5 {
            Err("no gradient".into())
        } else {
            Ok(vec![1.0, 0.0])
        }
    };
    let f = |x: &[f64]| Ok(x[0]);
    let req = request(
        2,
        -1.0,
        1.0,
        sobol(6, 1),
        vec![SummarySpec::GradientActivity {
            evaluand: "f".into(),
        }],
    );
    let out = run(2, &req, &f, Some(&g), &ExploreOptions::default()).unwrap();
    let r = activity(&out);
    assert!(r.points_gradient_failed > 0);
    assert_eq!(r.points_used + r.points_gradient_failed, r.points_total);
    assert!(out
        .points
        .iter()
        .any(|p| p.gradient_failure.is_some() && p.value.is_some()));
}

#[test]
fn sensitivity_requests_are_validated() {
    let idx = || {
        vec![SummarySpec::SobolIndices {
            evaluand: "f".into(),
            bootstrap: None,
        }]
    };
    let act = || {
        vec![SummarySpec::GradientActivity {
            evaluand: "f".into(),
        }]
    };
    // Indices need the pick-freeze design.
    assert!(request(2, 0.0, 1.0, sobol(4, 1), idx()).validate().is_err());
    // Activity needs a Sobol' design; a profiled surface is allowed (its envelope gradient is tested in
    // `gradient_activity_of_a_profile_is_the_envelope_gradient_not_the_held_one`).
    assert!(request(2, 0.0, 1.0, saltelli(4, 1, 1), act())
        .validate()
        .is_err());
    let mut profiled = request(2, 0.0, 1.0, sobol(4, 1), act());
    profiled.nuisance_treatment = NuisanceTreatment::Profiled {
        profile: Default::default(),
    };
    assert!(profiled.validate().is_ok());
    // The candidate cap counts the (d + 2) matrices.
    let capped = request(
        3,
        0.0,
        1.0,
        DesignSpec::SaltelliSobol {
            log2_points: 10,
            replicates: 2,
            seed: 1,
            max_candidates: 1024 * 4 * 2,
        },
        idx(),
    );
    assert!(capped.validate().is_err());
    assert!(request(3, 0.0, 1.0, saltelli(10, 2, 1), idx())
        .validate()
        .is_ok());
    // A surface with no gradient is an explicit error, not a silent skip.
    let f = |x: &[f64]| Ok(x[0]);
    let err = run(
        2,
        &request(2, 0.0, 1.0, sobol(3, 1), act()),
        &f,
        None,
        &ExploreOptions::default(),
    )
    .unwrap_err();
    assert!(err.contains("gradient"));
}

#[test]
fn bootstrap_intervals_cover_the_closed_form_shrink_with_n_and_are_deterministic() {
    let (s, st, _) = ishigami_exact();
    let go = |log2: u32, seed: u64| {
        let req = request(
            3,
            -PI,
            PI,
            saltelli(log2, 1, 21),
            vec![SummarySpec::SobolIndices {
                evaluand: "f".into(),
                bootstrap: Some(BootstrapSpec {
                    resamples: 400,
                    seed,
                    level: 0.95,
                }),
            }],
        );
        let out = run(3, &req, &ishigami, None, &ExploreOptions::default()).unwrap();
        indices(&out).clone()
    };
    let small = go(10, 7);
    let large = go(13, 7);
    for i in 0..3 {
        for (r, label) in [(&small, "N=2^10"), (&large, "N=2^13")] {
            let ix = &r.indices[i];
            let (fo, to) = (ix.first_order_interval.unwrap(), ix.total_interval.unwrap());
            // The truth is inside the interval, and so is the point estimate.
            assert!(
                fo[0] <= s[i] && s[i] <= fo[1],
                "{label} S{i} {fo:?} vs {}",
                s[i]
            );
            assert!(
                to[0] <= st[i] && st[i] <= to[1],
                "{label} ST{i} {to:?} vs {}",
                st[i]
            );
            assert!(fo[0] <= ix.first_order.unwrap() && ix.first_order.unwrap() <= fo[1]);
        }
        // 8x the points: the interval narrows by about sqrt(8); a constant-width or point-estimate
        // "interval" would not.
        let w = |r: &SobolIndicesResult| {
            let v = r.indices[i].total_interval.unwrap();
            v[1] - v[0]
        };
        assert!(
            w(&large) < 0.6 * w(&small),
            "ST{i}: {} vs {}",
            w(&large),
            w(&small)
        );
    }
    // Deterministic for a seed, different for another.
    assert_eq!(go(10, 7), small);
    assert_ne!(
        go(10, 8).indices[0].total_interval,
        small.indices[0].total_interval
    );
    assert_eq!(small.bootstrap.as_ref().unwrap().resamples, 400);
}

#[test]
fn indices_are_invariant_to_a_constant_shift_of_the_output() {
    // A population NLL has a mean far larger than its spread; an uncentered first-order estimator
    // multiplies that mean by a noisy difference. Centering makes the estimate shift invariant.
    let go = |shift: f64| {
        let f = move |x: &[f64]| ishigami(x).map(|v| v + shift);
        let req = request(
            3,
            -PI,
            PI,
            saltelli(9, 1, 3),
            vec![SummarySpec::SobolIndices {
                evaluand: "f".into(),
                bootstrap: None,
            }],
        );
        let out = run(3, &req, &f, None, &ExploreOptions::default()).unwrap();
        indices(&out).clone()
    };
    let (base, shifted) = (go(0.0), go(1.0e4));
    for (a, b) in base.indices.iter().zip(&shifted.indices) {
        assert!((a.first_order.unwrap() - b.first_order.unwrap()).abs() < 1e-6);
        assert!((a.total.unwrap() - b.total.unwrap()).abs() < 1e-6);
    }
}

#[test]
fn a_constant_or_entirely_failed_output_has_no_index_and_no_interval() {
    let summaries = vec![SummarySpec::SobolIndices {
        evaluand: "f".into(),
        bootstrap: Some(BootstrapSpec {
            resamples: 100,
            seed: 3,
            level: 0.9,
        }),
    }];
    let req = request(2, -1.0, 1.0, saltelli(4, 2, 5), summaries);
    let empty = |r: &SobolIndicesResult| {
        assert_eq!(r.rows_complete, 0);
        assert_eq!(r.rows_total, 32);
        assert_eq!(r.variance, None);
        for ix in &r.indices {
            assert_eq!(
                (ix.first_order, ix.total, ix.first_order_clipped, ix.clipped),
                (None, None, None, false)
            );
            assert_eq!(ix.first_order_replicate_sd, None);
            assert_eq!((ix.first_order_interval, ix.total_interval), (None, None));
        }
    };
    // Every row is complete but the output has no variance: no replicate, and no resample, has an
    // index, so none is averaged and no interval is read.
    let flat = |_: &[f64]| Ok(3.0);
    let out = run(2, &req, &flat, None, &ExploreOptions::default()).unwrap();
    let r = indices(&out);
    empty(r);
    assert_eq!(r.failure_indicator.failure_probability, 0.0);
    assert!(r.failure_indicator.indices.is_none());
    // Every point off the anchor fails: no replicate has two complete rows, and the failure
    // indicator (constant 1) has no index either.
    let failing = |x: &[f64]| {
        if x.iter().all(|v| *v == 0.0) {
            Ok(0.0)
        } else {
            Err("off the support".to_string())
        }
    };
    let out = run(2, &req, &failing, None, &ExploreOptions::default()).unwrap();
    assert_eq!(out.report.denominators.failed, 2 * 16 * 4);
    let r = indices(&out);
    empty(r);
    assert_eq!(r.failure_indicator.failure_probability, 1.0);
    let indicator = r.failure_indicator.indices.as_ref().unwrap();
    assert!(indicator.iter().all(|ix| ix.first_order.is_none()));
}
