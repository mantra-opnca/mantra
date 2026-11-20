//! Gauss-Hermite quadrature nodes and weights (issue #175), computed via the Golub-Welsch
//! algorithm rather than a hardcoded table, so any quadrature order `N` is supported.
//!
//! Krzyzanski (2026, *Cohort population analysis of sparse data*, `refs/Krzyzanski-2026-Mixture.pdf`)
//! approximates a `Normal(theta, omega^2)` random effect by `N` point masses ("cohorts") at
//! `theta + sqrt(2) * omega * xi_i`, with probability `w_i / sqrt(pi)`, where `xi_i`/`w_i` are the
//! physicists'-Hermite quadrature nodes/weights for the weight function `exp(-x^2)` on
//! `(-infinity, infinity)`. This module computes exactly `xi_i`/`w_i`; the `theta`/`omega` scaling
//! and mixture-class construction live in `ScientificModel::desugar_gauss_hermite_cohort`.
//!
//! **Golub-Welsch.** The monic physicists'-Hermite polynomials satisfy the three-term recurrence
//! `p_{k+1}(x) = x p_k(x) - b_k p_{k-1}(x)` with `b_k = k/2`. The nodes are the eigenvalues of the
//! symmetric tridiagonal `N x N` Jacobi matrix with zero diagonal and off-diagonal entries
//! `sqrt(b_{k+1}) = sqrt((k+1)/2)`; the weight for node `i` is `mu_0 * v_i[0]^2`, where `v_i` is
//! node `i`'s normalized eigenvector and `mu_0 = integral of exp(-x^2) dx = sqrt(pi)` (Golub &
//! Welsch, 1969, *Calculation of Gauss Quadrature Rules*, Math. Comp. 23).

use mantra_types::{MantraError, Result};
use nalgebra::{linalg::SymmetricEigen, DMatrix};

/// One quadrature node/weight pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussHermiteNode {
    /// The raw Hermite node `xi_i` (not yet scaled by `sqrt(2) * omega` or shifted by `theta`).
    pub node: f64,
    /// The probability weight `w_i / sqrt(pi)` — sums to 1 across all `N` nodes.
    pub weight: f64,
}

/// Computes the `N` physicists'-Hermite quadrature nodes/weights via Golub-Welsch, sorted by
/// ascending node. `order` must be at least 1; `order == 1` is the trivial single-node case
/// (`node = 0`, `weight = 1`), equivalent to the naive-pooled (no discretization) case.
pub fn nodes_and_weights(order: usize) -> Result<Vec<GaussHermiteNode>> {
    if order == 0 {
        return Err(MantraError::Validation(
            "gauss_hermite_cohort order must be at least 1".into(),
        ));
    }
    if order == 1 {
        return Ok(vec![GaussHermiteNode {
            node: 0.0,
            weight: 1.0,
        }]);
    }
    let jacobi = DMatrix::from_fn(order, order, |row, col| {
        if row == col {
            0.0
        } else if row + 1 == col || col + 1 == row {
            let k = row.min(col) + 1;
            (k as f64 / 2.0).sqrt()
        } else {
            0.0
        }
    });
    let eigen = SymmetricEigen::new(jacobi);
    // The *probability* weight `w_i / sqrt(pi)` the paper uses is exactly the normalized
    // eigenvector's squared first component — no `mu_0 = sqrt(pi)` factor: that factor converts
    // to the raw quadrature weight (which sums to `mu_0`, the weight function's own integral),
    // but `sum_i v_i[0]^2 = 1` already, by completeness of the orthonormal eigenbasis applied to
    // the standard basis vector `e_1`.
    let mut nodes: Vec<GaussHermiteNode> = (0..order)
        .map(|i| GaussHermiteNode {
            node: eigen.eigenvalues[i],
            weight: eigen.eigenvectors[(0, i)].powi(2),
        })
        .collect();
    nodes.sort_by(|a, b| {
        a.node
            .partial_cmp(&b.node)
            .expect("Gauss-Hermite nodes are always finite")
    });
    let total_weight: f64 = nodes.iter().map(|n| n.weight).sum();
    if (total_weight - 1.0).abs() > 1e-8 {
        return Err(MantraError::Numerical(format!(
            "gauss_hermite quadrature weights summed to {total_weight}, expected 1.0 (order {order})"
        )));
    }
    Ok(nodes)
}

/// The same rule for a standard normal, `E[f(Z)] ~ sum_i w_i f(z_i)`: nodes `z_i = sqrt(2) xi_i`
/// in ascending order and the probability weights `w_i` (summing to one). The one Gauss-Hermite rule
/// every standard-normal integral reads (issue #348: the variability report and the design worlds
/// built their own).
pub fn standard_normal_rule(order: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let nodes = nodes_and_weights(order)?;
    Ok((
        nodes
            .iter()
            .map(|n| std::f64::consts::SQRT_2 * n.node)
            .collect(),
        nodes.iter().map(|n| n.weight).collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Table S1 values quoted in Krzyzanski (2026) for the symmetric roots of the physicists'-
    /// Hermite polynomial, `N <= 5` (Abramowitz & Stegun Table 25.10 gives the same values):
    /// N=2: xi = +-0.70710678, w = 0.88622693 (= sqrt(pi)/2, i.e. weight/sqrt(pi) = 0.5 each).
    /// N=3: xi = 0, +-1.22474487; w/sqrt(pi) = 2/3, 1/6, 1/6.
    #[test]
    fn order_2_matches_known_values() {
        let nodes = nodes_and_weights(2).unwrap();
        assert_eq!(nodes.len(), 2);
        assert!((nodes[0].node - (-std::f64::consts::FRAC_1_SQRT_2)).abs() < 1e-8);
        assert!((nodes[1].node - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-8);
        assert!((nodes[0].weight - 0.5).abs() < 1e-8);
        assert!((nodes[1].weight - 0.5).abs() < 1e-8);
    }

    #[test]
    fn order_3_matches_known_values() {
        let nodes = nodes_and_weights(3).unwrap();
        assert_eq!(nodes.len(), 3);
        assert!((nodes[0].node - (-1.224_744_871_391_589)).abs() < 1e-8);
        assert!((nodes[1].node - 0.0).abs() < 1e-8);
        assert!((nodes[2].node - 1.224_744_871_391_589).abs() < 1e-8);
        assert!((nodes[0].weight - 1.0 / 6.0).abs() < 1e-8);
        assert!((nodes[1].weight - 2.0 / 3.0).abs() < 1e-8);
        assert!((nodes[2].weight - 1.0 / 6.0).abs() < 1e-8);
    }

    #[test]
    fn order_1_is_trivial() {
        let nodes = nodes_and_weights(1).unwrap();
        assert_eq!(
            nodes,
            vec![GaussHermiteNode {
                node: 0.0,
                weight: 1.0
            }]
        );
    }

    #[test]
    fn order_0_rejected() {
        assert!(nodes_and_weights(0).is_err());
    }

    /// Weights always sum to 1, and nodes are symmetric about 0, for every order up to 10 — a
    /// property of Gauss-Hermite quadrature for the even weight function `exp(-x^2)`, so this
    /// would fail under a Jacobi-matrix sign or ordering bug that a single hardcoded-order test
    /// might miss.
    #[test]
    fn weights_sum_to_one_and_nodes_are_symmetric_up_to_order_10() {
        for order in 1..=10 {
            let nodes = nodes_and_weights(order).unwrap();
            let total: f64 = nodes.iter().map(|n| n.weight).sum();
            assert!((total - 1.0).abs() < 1e-7, "order {order}: total {total}");
            for i in 0..nodes.len() {
                let mirror = nodes[nodes.len() - 1 - i].node;
                assert!(
                    (nodes[i].node + mirror).abs() < 1e-6,
                    "order {order} not symmetric: node[{i}]={} mirror={mirror}",
                    nodes[i].node
                );
            }
        }
    }
}
