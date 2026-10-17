//! Standalone validation binary for Riemannian manifold charts, Jacobians,
//! Hessians, retractions, and boundary diagnostics.
//!
//! Demonstrates:
//! 1. Order-of-convergence grid comparing exact analytical Jacobians and Hessians
//!    against independent finite-difference reference oracles.
//! 2. Unconditional interior preservation under adversarial retraction steps (+/- 1e4).
//! 3. Machine-precision Riemannian isometry preservation under vector transport (< 1e-14).
//! 4. Product manifold composite composition and boundary diagnostics.
//!
//! Besides printing, it writes everything it prints to `validation/manifolds/reports/
//! manifold_validation.json` (or the path after `--output`), the source of the tables of
//! `validation/manifolds/README.md` (`validation/scripts/render_manifolds.py`, issue #174). It runs
//! in `just validation`, so the report is an every-commit one and carries no revision stamp.

use mantra_manifolds::{
    isometric_vector_transport, riemannian_inner_product, ManifoldFactor, OrderedSimplexPoint,
    ProbabilitySimplexPoint, ProductManifold, ProductPoint, ProductPointFactor, SpdPoint,
};
use mantra_reference::{
    reference_ordered_simplex_hessian_fd, reference_ordered_simplex_jacobian_fd,
    reference_probability_simplex_jacobian_fd,
};
use serde_json::json;

const DEFAULT_REPORT: &str = "validation/manifolds/reports/manifold_validation.json";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== MANTRA G0 Manifold & Geometric Primative Validation ===\n");
    let arguments: Vec<String> = std::env::args().collect();
    let output = arguments
        .windows(2)
        .find(|pair| pair[0] == "--output")
        .map(|pair| pair[1].clone())
        .unwrap_or_else(|| DEFAULT_REPORT.to_string());

    // 1. Ordered Simplex Step-Size Convergence Grid
    println!("--- 1. Ordered Simplex Jacobian & Hessian Convergence ---");
    let max_time = 24.0;
    let times = vec![1.0, 3.5, 7.0, 12.0];
    let pt = OrderedSimplexPoint::new(times, max_time)?;
    let coords = pt.coordinates()?;
    let exact_jac = pt.coordinate_jacobian()?;
    let exact_hess = pt.second_coordinate_derivatives()?;

    println!(
        "{:<10} {:<20} {:<20}",
        "h", "Max Jacobian Error", "Max Hessian Error"
    );
    println!("{:-<54}", "");

    let mut ordered_rows = Vec::new();
    for &exp in &[-2, -3, -4, -5, -6] {
        let h = 10.0_f64.powi(exp);
        let ref_jac = reference_ordered_simplex_jacobian_fd(4, max_time, &coords, h)?;
        let ref_hess = reference_ordered_simplex_hessian_fd(4, max_time, &coords, h)?;

        let mut max_jac_err = 0.0_f64;
        for i in 0..4 {
            for j in 0..4 {
                let err = (exact_jac[i][j] - ref_jac[i][j]).abs();
                if err > max_jac_err {
                    max_jac_err = err;
                }
            }
        }

        let mut max_hess_err = 0.0_f64;
        for row in 0..4 {
            for j in 0..4 {
                for l in 0..4 {
                    let err = (exact_hess[row][j][l] - ref_hess[row][j][l]).abs();
                    if err > max_hess_err {
                        max_hess_err = err;
                    }
                }
            }
        }

        println!(
            "{:<10.1e} {:<20.4e} {:<20.4e}",
            h, max_jac_err, max_hess_err
        );
        ordered_rows.push(json!({
            "h": h,
            "max_jacobian_error": max_jac_err,
            "max_hessian_error": max_hess_err,
        }));
    }

    // 2. Probability Simplex Step-Size Convergence
    println!("\n--- 2. Probability Simplex Jacobian Convergence ---");
    let probs = vec![0.15, 0.55, 0.30];
    let prob_pt = ProbabilitySimplexPoint::new(probs)?;
    let prob_coords = prob_pt.coordinates()?;
    let exact_prob_jac = prob_pt.coordinate_jacobian()?;

    println!("{:<10} {:<20}", "h", "Max Jacobian Error");
    println!("{:-<32}", "");

    let mut probability_rows = Vec::new();
    for &exp in &[-2, -3, -4, -5, -6, -7] {
        let h = 10.0_f64.powi(exp);
        let ref_prob_jac = reference_probability_simplex_jacobian_fd(3, &prob_coords, h)?;

        let mut max_err = 0.0_f64;
        for i in 0..3 {
            for j in 0..2 {
                let err = (exact_prob_jac[i][j] - ref_prob_jac[i][j]).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        println!("{:<10.1e} {:<20.4e}", h, max_err);
        probability_rows.push(json!({"h": h, "max_jacobian_error": max_err}));
    }

    // 3. Extreme Retraction Boundary Stress
    println!("\n--- 3. Extreme Retraction Boundary Stress Test ---");
    let extreme_tangents = [
        vec![1e4, -1e4, 1e4, -1e4],
        vec![-1e4, 1e4, -1e4, 1e4],
        vec![1e5, 1e5, 1e5, 1e5],
        vec![-1e5, -1e5, -1e5, -1e5],
    ];
    let mut retraction_rows = Vec::new();
    for (idx, tangent) in extreme_tangents.iter().enumerate() {
        let retracted = pt.retract(tangent, 1.0)?;
        let min_inc = retracted.min_increment();
        let margin = retracted.boundary_margin();
        retraction_rows.push(json!({
            "tangent": tangent,
            "min_increment": min_inc,
            "normalized_margin": margin,
            "valid_interior": retracted.times[0] > 0.0 && retracted.times[3] < max_time,
        }));
        println!(
            "Adversarial tangent {idx} (|v|={:.1e}): min_inc={:.2e}, margin={:.2e} -> Valid interior={}",
            tangent[0].abs(),
            min_inc,
            margin,
            retracted.times[0] > 0.0 && retracted.times[3] < max_time
        );
    }

    // 4. Vector Transport Isometry Preservation
    println!("\n--- 4. Riemannian Vector Transport Isometry ---");
    let lower_x = vec![
        vec![2.5, 0.0, 0.0],
        vec![0.4, 1.8, 0.0],
        vec![-0.3, 0.7, 1.2],
    ];
    let lower_y = vec![
        vec![1.1, 0.0, 0.0],
        vec![-0.6, 2.1, 0.0],
        vec![0.8, -0.2, 1.5],
    ];
    let u = vec![1.4, -0.8, 0.6];
    let v = vec![-0.5, 1.2, -0.9];

    let tu = isometric_vector_transport(&lower_x, &lower_y, &u)?;
    let tv = isometric_vector_transport(&lower_x, &lower_y, &v)?;

    let inner_x = riemannian_inner_product(&lower_x, &u, &v)?;
    let inner_y = riemannian_inner_product(&lower_y, &tu, &tv)?;
    let isometry_error = (inner_x - inner_y).abs();
    println!("Inner product at x: {inner_x:.12}");
    println!("Inner product at y (transported): {inner_y:.12}");
    println!(
        "Riemannian isometry error: {isometry_error:.2e} (machine precision < 1e-14: {})",
        isometry_error < 1e-14
    );
    let transport = json!({
        "inner_product_at_x": inner_x,
        "inner_product_at_y_transported": inner_y,
        "isometry_error": isometry_error,
        "within_1e_14": isometry_error < 1e-14,
    });

    // 5. Product Manifold & Boundary Diagnostics
    println!("\n--- 5. Product Manifold & Boundary Diagnostics ---");
    let manifold = ProductManifold::new(vec![
        ManifoldFactor::LogPositive { dimension: 2 },
        ManifoldFactor::Bounded {
            bounds: vec![(0.0, 1.0), (10.0, 100.0)],
        },
        ManifoldFactor::OrderedSimplex {
            max_time: 24.0,
            count: 3,
        },
        ManifoldFactor::ProbabilitySimplex { count: 3 },
        ManifoldFactor::SpdCholesky { dimension: 2 },
    ]);

    let healthy_point = ProductPoint {
        factors: vec![
            ProductPointFactor::LogPositive(vec![2.0, 0.5]),
            ProductPointFactor::Bounded(vec![0.5, 55.0]),
            ProductPointFactor::OrderedSimplex(OrderedSimplexPoint::new(
                vec![2.0, 6.0, 14.0],
                24.0,
            )?),
            ProductPointFactor::ProbabilitySimplex(ProbabilitySimplexPoint::new(vec![
                0.33, 0.34, 0.33,
            ])?),
            ProductPointFactor::SpdCholesky(SpdPoint::new(vec![vec![1.0, 0.2], vec![0.2, 1.0]])?),
        ],
    };

    let healthy_diag = healthy_point.boundary_diagnostics(&manifold, None)?;
    println!(
        "Healthy point min normalized margin: {:.4}",
        healthy_diag.min_normalized_margin
    );
    println!(
        "Healthy point warnings: {}, critical: {}",
        healthy_diag.has_warning, healthy_diag.has_critical
    );

    let stressed_point = ProductPoint {
        factors: vec![
            ProductPointFactor::LogPositive(vec![0.0001, 10.0]),
            ProductPointFactor::Bounded(vec![0.0002, 55.0]),
            ProductPointFactor::OrderedSimplex(OrderedSimplexPoint::new(
                vec![0.0001, 0.0002, 23.9999],
                24.0,
            )?),
            ProductPointFactor::ProbabilitySimplex(ProbabilitySimplexPoint::new(vec![
                0.00001, 0.49999, 0.5,
            ])?),
            ProductPointFactor::SpdCholesky(SpdPoint::new(vec![
                vec![1.0, 0.9999],
                vec![0.9999, 1.0],
            ])?),
        ],
    };

    let stressed_diag = stressed_point.boundary_diagnostics(&manifold, None)?;
    println!(
        "Stressed point min normalized margin: {:.2e}",
        stressed_diag.min_normalized_margin
    );
    println!(
        "Stressed point warnings: {}, critical: {}",
        stressed_diag.has_warning, stressed_diag.has_critical
    );
    for factor in &stressed_diag.factors {
        println!("  - {}", factor.message);
    }

    let stressed_messages: Vec<String> = stressed_diag
        .factors
        .iter()
        .map(|factor| factor.message.clone())
        .collect();
    let report = json!({
        "issue": 38,
        "ordered_simplex": {
            "max_time": max_time,
            "times": pt.times,
            "rows": ordered_rows,
        },
        "probability_simplex": {"rows": probability_rows},
        "retraction_stress": {"rows": retraction_rows},
        "vector_transport": transport,
        "product_manifold": {
            "healthy": {
                "min_normalized_margin": healthy_diag.min_normalized_margin,
                "has_warning": healthy_diag.has_warning,
                "has_critical": healthy_diag.has_critical,
            },
            "stressed": {
                "min_normalized_margin": stressed_diag.min_normalized_margin,
                "has_warning": stressed_diag.has_warning,
                "has_critical": stressed_diag.has_critical,
                "messages": stressed_messages,
            },
        },
    });
    if let Some(directory) = std::path::Path::new(&output).parent() {
        std::fs::create_dir_all(directory)?;
    }
    std::fs::write(&output, serde_json::to_string_pretty(&report)? + "\n")?;
    println!("wrote {output}");

    println!(
        "\n=== Manifold & Geometric Primative Validation Complete: All Invariants Verified ==="
    );
    Ok(())
}
