//! Subject surfaces (issue #318, `docs/postre.md` section 6), on a bank of the simple population
//! whose subject terms are replaced by declared functions of the chart point, so the truth is known
//! everywhere:
//!
//! - a quadratic is reproduced exactly by both surfaces, values, gradients and Hessians;
//! - the radial surface equals the reference oracle's saddle-point solve (`mantra-reference`'s
//!   `postre.rs`, Gaussian elimination, no Cholesky), including for a subject fitted alone on its
//!   usable rows;
//! - on a non-quadratic term the radial surface is closer than the local quadratic at the
//!   diagnostic points;
//! - the certificate names a query outside the design, far from usable rows or near a failed row;
//! - the report is the same at 1 and 8 threads, and a bank whose digest does not match is refused.

#![allow(clippy::needless_range_loop)]

mod support;

use mantra_postre::surface::{
    fit_surfaces, realize, Geometry, Support, SupportRule, SupportVerdict, SurfaceKind,
    SurfaceRequest,
};
use mantra_postre::{bank_digest, RowFailure, SurfaceBank};
use mantra_types::math;
use serde_json::json;
use support::{build, request};

fn bank() -> SurfaceBank {
    build(
        &request(json!({
            "axes": ["CL", "V"],
            "design": {"kind": "sobol_covariance", "points_per_scramble": 16, "scrambles": 3,
                       "diagnostic_scrambles": 1, "inflation": 3.0},
            "seed": 318
        })),
        None,
        None,
    )
}

/// The bank with every subject term replaced by `f(i, z)`.
fn with_terms(bank: &SurfaceBank, f: impl Fn(usize, &[f64]) -> f64) -> SurfaceBank {
    let mut bank = bank.clone();
    for point in &mut bank.points {
        point.failures.clear();
        point.stopped_short.clear();
        let z = point.coordinates.clone();
        for (i, value) in point.nll.iter_mut().enumerate() {
            *value = Some(f(i, &z));
        }
    }
    bank.digest = Some(bank_digest(&bank).unwrap());
    bank
}

/// Subject `i`'s quadratic `a_i + g_i'(z - m) + 1/2 (z - m)' H_i (z - m)`.
fn quadratic(i: usize, z: &[f64]) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
    let s = i as f64;
    let m = [1.39 + 0.01 * s, 2.89 - 0.02 * s];
    let h = [[40.0 + s, 3.0 - 0.5 * s], [3.0 - 0.5 * s, 25.0 + 2.0 * s]];
    let g = [0.5 * s - 1.0, 2.0 - 0.3 * s];
    let u = [z[0] - m[0], z[1] - m[1]];
    let hu = [
        h[0][0] * u[0] + h[0][1] * u[1],
        h[1][0] * u[0] + h[1][1] * u[1],
    ];
    let value = 3.0 - s + g[0] * u[0] + g[1] * u[1] + 0.5 * (u[0] * hu[0] + u[1] * hu[1]);
    (
        value,
        vec![g[0] + hu[0], g[1] + hu[1]],
        vec![h[0].to_vec(), h[1].to_vec()],
    )
}

fn nonquadratic(i: usize, z: &[f64]) -> f64 {
    let s = 1.0 + 0.1 * i as f64;
    let u = [z[0] - 1.39, z[1] - 2.89];
    // Log-cosh in one direction, exponential in the other: nowhere a quadratic.
    20.0 * math::ln(math::cosh(3.0 * s * u[0])) + 5.0 * math::exp(2.0 * u[1]) - 10.0 * u[1]
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance * a.abs().max(b.abs()).max(1.0)
}

#[test]
fn a_quadratic_term_is_reproduced_exactly_by_both_surfaces() {
    let bank = with_terms(&bank(), |i, z| quadratic(i, z).0);
    for kind in [SurfaceKind::SharedRadial, SurfaceKind::LocalQuadratic] {
        let surfaces = realize(&bank, kind, 1.3, Some(1e-6), Some(1)).unwrap();
        for i in 0..bank.subjects.len() {
            for z in [[1.2, 2.7], [1.5, 3.1], [1.39, 2.89]] {
                let jet = surfaces.jet(i, &z).unwrap();
                let (value, gradient, hessian) = quadratic(i, &z);
                assert!(
                    close(jet.value, value, 1e-8),
                    "{kind:?} {i}: {} vs {value}",
                    jet.value
                );
                for a in 0..2 {
                    assert!(
                        close(jet.gradient[a], gradient[a], 1e-7),
                        "{kind:?} gradient"
                    );
                    for b in 0..2 {
                        assert!(
                            close(jet.hessian[a][b], hessian[a][b], 1e-6),
                            "{kind:?} Hessian"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn the_radial_surface_is_the_oracles_saddle_point_solve() {
    let mut bank = with_terms(&bank(), nonquadratic);
    // Subject 1 loses a training row, so it is fitted alone.
    let lost = 5;
    bank.points[lost].nll[1] = None;
    bank.points[lost].failures.push(RowFailure {
        subject: 1,
        reason: "declared for the test".into(),
    });
    bank.digest = Some(bank_digest(&bank).unwrap());
    let geometry = Geometry::of(&bank).unwrap();
    let (width, ridge) = (1.1, 1e-6);
    let surfaces = realize(
        &bank,
        SurfaceKind::SharedRadial,
        width,
        Some(ridge),
        Some(1),
    )
    .unwrap();
    for i in [0usize, 1] {
        let rows: Vec<usize> = geometry
            .training
            .iter()
            .copied()
            .filter(|&id| bank.points[id].nll[i].is_some())
            .collect();
        assert_eq!(rows.len(), geometry.training.len() - usize::from(i == 1));
        let centres: Vec<Vec<f64>> = rows.iter().map(|&id| geometry.points[id].clone()).collect();
        let values: Vec<f64> = rows
            .iter()
            .map(|&id| bank.points[id].nll[i].unwrap())
            .collect();
        let oracle = mantra_reference::postre::fit_radial(&centres, &values, width, ridge).unwrap();
        for &id in &geometry.diagnostic {
            let z = &bank.points[id].coordinates;
            let x = surfaces.whiten(z);
            let (value, gx, hx) = oracle.jet(&x);
            let jet = surfaces.jet(i, z).unwrap();
            assert!(
                close(jet.value, value, 1e-8),
                "{i}: {} vs {value}",
                jet.value
            );
            // The oracle's derivatives are in whitened units; compare there.
            let production_gx = {
                // grad_z = M' grad_x, so grad_x = L' grad_z with L = bank.scaling.
                let l = &bank.scaling;
                (0..2)
                    .map(|a| (0..2).map(|b| l[b][a] * jet.gradient[b]).sum::<f64>())
                    .collect::<Vec<f64>>()
            };
            for a in 0..2 {
                assert!(close(production_gx[a], gx[a], 1e-6), "gradient {a}");
            }
            let l = &bank.scaling;
            for a in 0..2 {
                for b in 0..2 {
                    let hxab: f64 = (0..2)
                        .flat_map(|c| (0..2).map(move |e| (c, e)))
                        .map(|(c, e)| l[c][a] * jet.hessian[c][e] * l[e][b])
                        .sum();
                    assert!(
                        close(hxab, hx[a][b], 1e-5),
                        "Hessian {a}{b}: {hxab} vs {}",
                        hx[a][b]
                    );
                }
            }
        }
    }
}

#[test]
fn on_a_nonquadratic_term_the_radial_surface_beats_the_local_quadratic() {
    let bank = with_terms(&bank(), nonquadratic);
    let request = SurfaceRequest {
        primary: SurfaceKind::SharedRadial,
        comparators: vec![SurfaceKind::LocalQuadratic],
        width_multiples: vec![0.5, 1.0, 2.0],
        ridges: vec![1e-8, 1e-6, 1e-4],
        bandwidth_multiples: vec![1.0, 2.0, 1e6],
        support: SupportRule::default(),
    };
    let (report, surfaces) = fit_surfaces(&bank, &request, Some(1)).unwrap();
    assert!(surfaces.is_some());
    let radial = report.primary.diagnostic_absolute.as_ref().unwrap();
    let local = report.comparators[0].diagnostic_absolute.as_ref().unwrap();
    assert!(
        radial.median < local.median,
        "{} vs {}",
        radial.median,
        local.median
    );
    // Tuning read the three training scrambles; the diagnostic scramble was never a fold.
    assert_eq!(report.primary.tuning.len(), 9);
    assert!(report.primary.tuning.iter().all(|row| row.rmse.is_some()));
    // The anchor is a training point, so a smoothing surface sits close to it.
    assert!(report.primary.anchor_reproduction.as_ref().unwrap().max < 1e-2);
    // The same report at 8 threads.
    let (eight, _) = fit_surfaces(&bank, &request, Some(8)).unwrap();
    assert_eq!(
        serde_json::to_string(&report).unwrap(),
        serde_json::to_string(&eight).unwrap()
    );
    // A bank edited without its digest is refused.
    let mut edited = bank.clone();
    edited.points[3].nll[0] = Some(0.0);
    let error = fit_surfaces(&edited, &request, None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("digest"), "{error}");
}

#[test]
fn the_certificate_names_what_is_not_supported() {
    let mut bank = with_terms(&bank(), nonquadratic);
    let surfaces = realize(&bank, SurfaceKind::SharedRadial, 1.0, Some(1e-6), Some(1)).unwrap();
    let support = Support::of(&bank, &surfaces, &SupportRule::default()).unwrap();
    let anchor = bank.points[0].coordinates.clone();
    assert_eq!(
        support.certify(&surfaces, 0, &anchor).verdict,
        SupportVerdict::Qualified
    );
    // Far outside the design's region.
    let far = [anchor[0] + 5.0, anchor[1] - 5.0];
    let record = support.certify(&surfaces, 0, &far);
    assert_eq!(record.verdict, SupportVerdict::RefitRequired);
    assert!(record.reasons.iter().any(|r| r.contains("outside")));
    // A failed row at the query is nearer than any usable one.
    let id = 7;
    let at = bank.points[id].coordinates.clone();
    bank.points[id].nll[2] = None;
    bank.points[id].failures.push(RowFailure {
        subject: 2,
        reason: "declared for the test".into(),
    });
    bank.digest = Some(bank_digest(&bank).unwrap());
    let surfaces = realize(&bank, SurfaceKind::SharedRadial, 1.0, Some(1e-6), Some(1)).unwrap();
    let support = Support::of(&bank, &surfaces, &SupportRule::default()).unwrap();
    let record = support.certify(&surfaces, 2, &at);
    assert_eq!(record.verdict, SupportVerdict::AugmentationRequired);
    assert!(record
        .reasons
        .iter()
        .any(|r| r.contains("failed or stopped-short")));
    // Another subject at the same point is unaffected.
    assert_ne!(
        support.certify(&surfaces, 3, &at).verdict,
        SupportVerdict::RefitRequired
    );
}
