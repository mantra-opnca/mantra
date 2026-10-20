//! Analytic-fixture evidence for the curvature kernel (issue #48): prints JSON that
//! `validation/scripts/curvature_geometry_evidence.py` turns into the tables and plots in
//! `validation/curvature_geometry/README.md`.
//!
//! Every reference value is a closed form (sphere K = +1, hyperbolic plane K = -1, flat polar chart
//! K = 0, an oblique great circle, the hyperbolic vertical geodesic `y = y0 e^t`), never a second
//! numerical implementation. The "frozen anchor" and "sign swapped" rows are the plausible wrong
//! implementations the fixtures must reject.

use mantra_manifolds::{
    curvature_at, integrate_geodesic, sectional_curvature, GeodesicTermination, MetricTensor,
};
use mantra_types::math;
use mantra_types::Result;
use serde_json::json;

fn m2(a: f64, c: f64) -> Result<MetricTensor> {
    MetricTensor::new(vec![vec![a, 0.0], vec![0.0, c]])
}

type Field = fn(&[f64]) -> Result<MetricTensor>;

fn euclid(_: &[f64]) -> Result<MetricTensor> {
    m2(1.0, 1.0)
}
// Flat plane in polar coordinates (r, phi): nonzero Christoffels, K = 0.
fn polar(x: &[f64]) -> Result<MetricTensor> {
    m2(1.0, x[0] * x[0])
}
// Unit sphere (theta, phi): K = +1.
fn sphere(x: &[f64]) -> Result<MetricTensor> {
    m2(1.0, math::sin(x[0]).powi(2))
}
// Same sphere in the chart (u = cos theta, phi).
fn sphere_u(x: &[f64]) -> Result<MetricTensor> {
    m2(1.0 / (1.0 - x[0] * x[0]), 1.0 - x[0] * x[0])
}
// Hyperbolic upper half plane: K = -1.
fn hyperbolic(x: &[f64]) -> Result<MetricTensor> {
    m2(1.0 / (x[1] * x[1]), 1.0 / (x[1] * x[1]))
}

fn sectional_and_scalar(field: Field, x: &[f64], h: f64) -> (f64, f64) {
    let c = curvature_at(x, h, &|p: &[f64]| field(p)).unwrap();
    let s = sectional_curvature(&c, &[1.0, 0.0], &[0.0, 1.0]).unwrap();
    (s.value, c.scalar)
}

fn main() {
    let steps = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4];
    let fixtures: [(&str, Field, [f64; 2], f64); 5] = [
        ("euclidean", euclid, [0.7, 0.4], 0.0),
        ("flat polar chart", polar, [1.3, 0.4], 0.0),
        ("unit sphere (theta, phi)", sphere, [0.9, 0.3], 1.0),
        ("unit sphere (cos theta, phi)", sphere_u, [0.4, 0.3], 1.0),
        ("hyperbolic half plane", hyperbolic, [0.3, 1.4], -1.0),
    ];
    let mut curvature = Vec::new();
    for (name, f, x, truth) in fixtures {
        let rows: Vec<_> = steps
            .iter()
            .map(|&h| {
                let (k, s) = sectional_and_scalar(f, &x, h);
                json!({"step": h, "sectional": k, "scalar": s,
                       "sectional_error": (k - truth).abs(), "scalar_error": (s - 2.0 * truth).abs()})
            })
            .collect();
        let c = curvature_at(&x, 1e-3, &|p: &[f64]| f(p)).unwrap();
        curvature.push(json!({"fixture": name, "exact_sectional": truth, "exact_scalar": 2.0 * truth,
            "antisymmetry_residual": c.antisymmetry_residual, "bianchi_residual": c.bianchi_residual,
            "rows": rows}));
    }
    // Plausible wrong implementations on the sphere.
    let frozen = [0.9_f64, 0.3];
    let frozen_metric = sphere(&frozen).unwrap();
    let c_frozen = curvature_at(&frozen, 1e-3, &|_: &[f64]| Ok(frozen_metric.clone())).unwrap();
    let (k_sphere, s_sphere) = sectional_and_scalar(sphere, &frozen, 1e-3);
    let negative_controls = json!([
        {"implementation": "correct", "sectional": k_sphere, "scalar": s_sphere},
        {"implementation": "frozen anchor metric", "sectional":
            sectional_curvature(&c_frozen, &[1.0, 0.0], &[0.0, 1.0]).unwrap().value, "scalar": c_frozen.scalar},
        {"implementation": "sign swapped", "sectional": -k_sphere, "scalar": -s_sphere},
    ]);

    // 1-D: intrinsic curvature is exactly zero for any metric (no planes), connection is not.
    let one_d = |x: &[f64]| MetricTensor::new(vec![vec![math::exp(2.0 * x[0])]]);
    let c1 = curvature_at(&[0.3], 1e-3, &one_d).unwrap();

    // Geodesics. Sphere: oblique great circle from the equator, exact endpoint in 3-D.
    let alpha: f64 = 0.6;
    let t_end: f64 = 0.9;
    let (st, ct) = math::sin_cos(t_end);
    let exact = [
        math::acos(-st * math::cos(alpha)),
        math::atan2(st * math::sin(alpha), ct),
    ];
    let mut geodesics = Vec::new();
    for n in [4_usize, 8, 16, 32, 64] {
        let p = integrate_geodesic(
            &[std::f64::consts::FRAC_PI_2, 0.0],
            &[math::cos(alpha), math::sin(alpha)],
            t_end,
            n,
            1e-4,
            5,
            &sphere,
        )
        .unwrap();
        let err = ((p.endpoint[0] - exact[0]).powi(2) + (p.endpoint[1] - exact[1]).powi(2)).sqrt();
        geodesics.push(json!({"fixture": "sphere oblique great circle", "steps": n, "endpoint_error": err,
            "norm_drift": p.max_norm_drift, "completed": p.termination == GeodesicTermination::Completed,
            "samples": p.samples.iter().map(|s| s.coordinates.clone()).collect::<Vec<_>>()}));
        // hyperbolic vertical geodesic: x const, y = y0 exp(t).
        let q = integrate_geodesic(&[0.0, 1.0], &[0.0, 1.0], 1.0, n, 1e-4, 5, &hyperbolic).unwrap();
        let herr = (q.endpoint[1] - math::exp(1.0_f64))
            .abs()
            .max(q.endpoint[0].abs());
        geodesics.push(
            json!({"fixture": "hyperbolic vertical geodesic", "steps": n,
            "endpoint_error": herr, "norm_drift": q.max_norm_drift}),
        );
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "curvature": curvature,
            "negative_controls": negative_controls,
            "one_dimensional": {"scalar": c1.scalar, "dimension": 1},
            "geodesics": geodesics,
            "sphere_exact_endpoint": exact,
        }))
        .unwrap()
    );
}
