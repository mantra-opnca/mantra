//! Step-size error grid and boundary validation for bounded parameter domains against the
//! independent finite-difference oracle in `mantra-reference::parameter_domains`, for
//! `validation/parameter_domains/`.
//!
//! Run with `cargo run --release -p mantra-engine --example parameter_domain_step_size_grid` and
//! commit the regenerated `validation/parameter_domains/reports/parameter_domain_step_size_grid.json`
//! whenever the underlying algorithms change.

use mantra_types::math;
use std::fs;

use mantra_model::ParameterDomain;
use mantra_reference::parameter_domains::reference_bounded_finite_difference_derivatives;
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;

fn main() {
    // 1. Step-size error grid across orders 1..=4 for canonical fixture domain (0.01, 10.0) at Ka = 1.2
    let lower = 0.01;
    let upper = 10.0;
    let p = 1.2;
    let domain = ParameterDomain::Bounded { lower, upper };
    let theta = domain.to_coordinate(p).expect("to_coordinate");
    let (exact_d1, exact_d2, exact_d3, exact_d4) = domain.coordinate_derivatives(p);

    let steps = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8];
    let mut grid_rows = Vec::new();

    for &h in &steps {
        let (fd_d1, fd_d2, fd_d3, fd_d4) =
            reference_bounded_finite_difference_derivatives(lower, upper, theta, h);

        let d1_error = (exact_d1 - fd_d1).abs();
        let d2_error = (exact_d2 - fd_d2).abs();
        let d3_error = (exact_d3 - fd_d3).abs();
        let d4_error = (exact_d4 - fd_d4).abs();

        grid_rows.push(serde_json::json!({
            "step": h,
            "d1_error": d1_error,
            "d2_error": d2_error,
            "d3_error": d3_error,
            "d4_error": d4_error,
            "fd_d1": fd_d1,
            "fd_d2": fd_d2,
            "fd_d3": fd_d3,
            "fd_d4": fd_d4,
        }));
    }

    // 2. Unit interval domain (0.0, 1.0) step-size error grid at p = 0.65
    let unit_domain = ParameterDomain::Bounded {
        lower: 0.0,
        upper: 1.0,
    };
    let unit_p = 0.65;
    let unit_theta = unit_domain.to_coordinate(unit_p).expect("to_coordinate");
    let (unit_exact_d1, unit_exact_d2, unit_exact_d3, unit_exact_d4) =
        unit_domain.coordinate_derivatives(unit_p);

    let mut unit_grid_rows = Vec::new();
    for &h in &steps {
        let (fd_d1, fd_d2, fd_d3, fd_d4) =
            reference_bounded_finite_difference_derivatives(0.0, 1.0, unit_theta, h);

        unit_grid_rows.push(serde_json::json!({
            "step": h,
            "d1_error": (unit_exact_d1 - fd_d1).abs(),
            "d2_error": (unit_exact_d2 - fd_d2).abs(),
            "d3_error": (unit_exact_d3 - fd_d3).abs(),
            "d4_error": (unit_exact_d4 - fd_d4).abs(),
        }));
    }

    // 3. Boundary asymptotics as epsilon -> 0
    let epsilons = [1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10];
    let mut boundary_rows = Vec::new();

    for &eps in &epsilons {
        let p_near_lower = lower + eps;
        let p_near_upper = upper - eps;

        let theta_lower = domain.to_coordinate(p_near_lower).unwrap();
        let (d1_l, d2_l, d3_l, d4_l) = domain.coordinate_derivatives(p_near_lower);

        let theta_upper = domain.to_coordinate(p_near_upper).unwrap();
        let (d1_u, d2_u, d3_u, d4_u) = domain.coordinate_derivatives(p_near_upper);

        boundary_rows.push(serde_json::json!({
            "epsilon": eps,
            "near_lower": {
                "p": p_near_lower,
                "theta": theta_lower,
                "d1": d1_l,
                "d2": d2_l,
                "d3": d3_l,
                "d4": d4_l,
            },
            "near_upper": {
                "p": p_near_upper,
                "theta": theta_upper,
                "d1": d1_u,
                "d2": d2_u,
                "d3": d3_u,
                "d4": d4_u,
            }
        }));
    }

    // 4. Uncertainty sampling verification: 10,000 draws from unconstrained Gaussian in chart space
    let n_samples = 10_000;
    let mut rng = ChaCha20Rng::seed_from_u64(20260904);
    use rand::Rng;

    let mu_theta = theta;
    let sigma_theta = 2.0; // Wide uncertainty in chart space (-5 to +6)
    let mut samples_p = Vec::with_capacity(n_samples);
    let mut min_p = f64::INFINITY;
    let mut max_p = f64::NEG_INFINITY;

    for _ in 0..n_samples {
        // Box-Muller normal sample
        let u1: f64 = rng.random();
        let u2: f64 = rng.random();
        let z0 = (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2);
        let sample_theta = mu_theta + sigma_theta * z0;

        let sample_p = domain.from_coordinate(sample_theta).unwrap();
        assert!(
            sample_p > lower && sample_p < upper,
            "Sample {sample_p} breached domain ({lower}, {upper})"
        );

        if sample_p < min_p {
            min_p = sample_p;
        }
        if sample_p > max_p {
            max_p = sample_p;
        }
        samples_p.push(sample_p);
    }

    samples_p.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean_p = samples_p.iter().sum::<f64>() / n_samples as f64;
    let q025 = samples_p[(n_samples as f64 * 0.025) as usize];
    let q25 = samples_p[(n_samples as f64 * 0.25) as usize];
    let median_p = samples_p[(n_samples as f64 * 0.50) as usize];
    let q75 = samples_p[(n_samples as f64 * 0.75) as usize];
    let q975 = samples_p[(n_samples as f64 * 0.975) as usize];

    // Compute histogram for plotting (50 bins)
    let num_bins = 50;
    let bin_width = (upper - lower) / num_bins as f64;
    let mut bin_counts = vec![0usize; num_bins];
    for &val in &samples_p {
        let mut idx = ((val - lower) / bin_width).floor() as usize;
        if idx >= num_bins {
            idx = num_bins - 1;
        }
        bin_counts[idx] += 1;
    }
    let bin_edges: Vec<f64> = (0..=num_bins)
        .map(|i| lower + i as f64 * bin_width)
        .collect();

    let report = serde_json::json!({
        "description": "Validation evidence for bounded parameter domains: exact 1st-4th order derivatives vs. independent finite-difference oracle, boundary asymptotics, and uncertainty sampling boundary preservation.",
        "canonical_fixture": {
            "parameter": "Ka",
            "domain": {
                "lower": lower,
                "upper": upper,
            },
            "nominal_value": p,
            "chart_coordinate": theta,
            "exact_derivatives": {
                "d1": exact_d1,
                "d2": exact_d2,
                "d3": exact_d3,
                "d4": exact_d4,
            },
            "step_size_grid": grid_rows,
        },
        "unit_interval_fixture": {
            "domain": {
                "lower": 0.0,
                "upper": 1.0,
            },
            "nominal_value": unit_p,
            "chart_coordinate": unit_theta,
            "exact_derivatives": {
                "d1": unit_exact_d1,
                "d2": unit_exact_d2,
                "d3": unit_exact_d3,
                "d4": unit_exact_d4,
            },
            "step_size_grid": unit_grid_rows,
        },
        "boundary_asymptotics": boundary_rows,
        "uncertainty_sampling": {
            "n_samples": n_samples,
            "mu_theta": mu_theta,
            "sigma_theta": sigma_theta,
            "min_p": min_p,
            "max_p": max_p,
            "mean_p": mean_p,
            "median_p": median_p,
            "q025": q025,
            "q25": q25,
            "q75": q75,
            "q975": q975,
            "boundary_breaches": 0,
            "histogram": {
                "bin_edges": bin_edges,
                "counts": bin_counts,
            },
            "sample_subset": &samples_p[..200],
        }
    });

    let path = "validation/parameter_domains/reports/parameter_domain_step_size_grid.json";
    fs::create_dir_all("validation/parameter_domains/reports")
        .expect("create validation reports directory");
    fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");

    println!("Successfully generated {path}");
}
