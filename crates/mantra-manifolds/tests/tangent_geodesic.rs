//! The geodesic equation from a field of tangent rows (issue #446): the forcing is the twice
//! contracted Christoffel symbols of `G = T'T`, held to the closed form of the univariate
//! Gaussian law's metric and to the Levi-Civita connection of a mixed model's information, and
//! the embedded form, which is right only where the rows are a Jacobian, is shown to be wrong
//! there.

use mantra_manifolds::{
    finite_difference_metric_jet, geodesic_forcing, levi_civita_connection, MetricTensor,
};
use mantra_reference::population_reduction::LinearMixedLaw;
use mantra_types::{math, MantraError, Result};

const TIMES: [f64; 5] = [0.3, 1.1, 1.7, 4.0, 6.5];

/// Rows whose Gram matrix is `g`: the transpose of its lower Cholesky factor.
fn rows_of(g: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let lower = mantra_model::cholesky(g)?;
    let p = g.len();
    Ok((0..p)
        .map(|k| (0..p).map(|a| lower[a][k]).collect())
        .collect())
}

fn mixed_information(x: &[f64]) -> Vec<Vec<f64>> {
    LinearMixedLaw::new(&TIMES, &x.try_into().unwrap()).information()
}

/// `N(mu, s^2)` over `(mu, ln s)`: `G = diag(s^-2, 2)`, whose rows are `T = diag(1/s, sqrt 2)`.
fn normal_rows(x: &[f64]) -> Vec<Vec<f64>> {
    vec![vec![math::exp(-x[1]), 0.0], vec![0.0, 2.0_f64.sqrt()]]
}

#[test]
fn the_forcing_is_the_closed_form_of_the_normal_laws_metric() {
    let (x, v) = ([0.4, -0.3], [0.7, -1.2]);
    let forcing = geodesic_forcing(&x, &v, 0.01, |points| {
        points.iter().map(|p| Ok(normal_rows(p))).collect()
    })
    .unwrap();
    // L = 1/2 (e^(-2 l) m'^2 + 2 l'^2): f_m = -2 e^(-2 l) l' m', f_l = e^(-2 l) m'^2.
    let precision = math::exp(-2.0 * x[1]);
    let exact = [-2.0 * precision * v[0] * v[1], precision * v[0] * v[0]];
    for (value, exact) in forcing.values.iter().zip(exact) {
        assert!((value - exact).abs() < 1e-8, "{value} {exact}");
    }
    // The error estimate bounds the error it stands for.
    for ((value, exact), error) in forcing.values.iter().zip(exact).zip(&forcing.error) {
        assert!((value - exact).abs() <= error.abs() + 1e-12);
    }
    // The embedded form `T' D_v T v` leaves out the curl of the rows.
    let h = 1e-5;
    let along = |sign: f64| -> Vec<f64> {
        let p = [x[0] + sign * h * v[0], x[1] + sign * h * v[1]];
        normal_rows(&p)
            .iter()
            .map(|row| row[0] * v[0] + row[1] * v[1])
            .collect()
    };
    let (plus, minus) = (along(1.0), along(-1.0));
    let embedded: Vec<f64> = (0..2)
        .map(|a| {
            normal_rows(&x)
                .iter()
                .zip(plus.iter().zip(&minus))
                .map(|(row, (up, down))| row[a] * (up - down) / (2.0 * h))
                .sum()
        })
        .collect();
    assert!((embedded[1] - exact[1]).abs() > 0.1, "{embedded:?}");
}

#[test]
fn the_forcing_is_the_connection_of_a_mixed_models_information() {
    let x = [10.0, 0.3, -0.69, -0.22, 0.1, -3.0];
    let v = [0.4, -0.2, 0.3, 0.5, 0.02, -0.8];
    let forcing = geodesic_forcing(&x, &v, 0.01, |points| {
        points
            .iter()
            .map(|p| rows_of(&mixed_information(p)))
            .collect()
    })
    .unwrap();
    let jet = finite_difference_metric_jet(&x, 1e-4, &|p: &[f64]| {
        MetricTensor::new(mixed_information(p))
    })
    .unwrap();
    let connection = levi_civita_connection(&jet).unwrap();
    let raised: Vec<f64> = connection
        .coefficients
        .iter()
        .map(|gamma| {
            gamma
                .iter()
                .zip(v)
                .map(|(row, vi)| vi * row.iter().zip(v).map(|(g, vj)| g * vj).sum::<f64>())
                .sum()
        })
        .collect();
    let g = mixed_information(&x);
    for (a, value) in forcing.values.iter().enumerate() {
        let lowered: f64 = g[a].iter().zip(&raised).map(|(g, r)| g * r).sum();
        assert!(
            (value - lowered).abs() < 1e-5 * (1.0 + lowered.abs()),
            "{a}: {value} {lowered}"
        );
    }
}

#[test]
fn a_stencil_point_that_fails_fails_the_forcing() {
    let refused = geodesic_forcing(&[0.0, 0.0], &[1.0, 0.0], 0.01, |points| {
        points
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if i == 7 {
                    Err(MantraError::Numerical("refused here".into()))
                } else {
                    Ok(normal_rows(p))
                }
            })
            .collect()
    });
    assert!(refused.unwrap_err().to_string().contains("refused here"));
    let short = geodesic_forcing(&[0.0, 0.0], &[1.0, 0.0], 0.01, |points| {
        points.iter().skip(1).map(|p| Ok(normal_rows(p))).collect()
    });
    assert!(short.is_err());
    for (v, step) in [([0.0, 0.0], 0.01), ([1.0, 0.0], 0.0)] {
        assert!(geodesic_forcing(&[0.0, 0.0], &v, step, |points| {
            points.iter().map(|p| Ok(normal_rows(p))).collect()
        })
        .is_err());
    }
}
