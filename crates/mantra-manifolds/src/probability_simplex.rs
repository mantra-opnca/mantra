//! Probability simplex manifold chart representing discrete probability distributions,
//! mixture proportions, or allocation weights: `\sum_{i=1}^K p_i = 1`, `p_i > 0`.
//!
//! Maps between the standard open (K-1)-simplex and unconstrained `\mathbb{R}^{K-1}` via
//! the additive log-ratio (multinomial logit) diffeomorphism with exact Jacobians,
//! Hessians, retractions, and boundary diagnostics.

use mantra_types::math;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// A point on the open probability simplex `\Delta^{K-1} = \{ p \in \mathbb{R}^K \mid p_i > 0, \sum p_i = 1 \}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProbabilitySimplexPoint {
    /// Strictly positive probabilities summing to 1.
    pub probabilities: Vec<f64>,
}

impl ProbabilitySimplexPoint {
    /// Creates and validates a point on the probability simplex.
    pub fn new(probabilities: Vec<f64>) -> Result<Self> {
        if probabilities.len() < 2 {
            return Err(MantraError::Validation(format!(
                "probability simplex requires at least 2 components, got {}",
                probabilities.len()
            )));
        }

        let mut sum = 0.0;
        for (i, &p) in probabilities.iter().enumerate() {
            if !p.is_finite() || p <= 0.0 {
                return Err(MantraError::Validation(format!(
                    "probability at index {i} must be finite and strictly positive, got {p}"
                )));
            }
            sum += p;
        }

        if (sum - 1.0).abs() > 1e-6 {
            return Err(MantraError::Validation(format!(
                "probabilities must sum to 1.0, got sum {sum}"
            )));
        }

        // Normalize tiny numerical rounding discrepancies so sum is exactly 1.0.
        let normalized = probabilities.into_iter().map(|p| p / sum).collect();
        Ok(Self {
            probabilities: normalized,
        })
    }

    /// Number of discrete categories $K$.
    #[inline]
    pub fn count(&self) -> usize {
        self.probabilities.len()
    }

    /// Unconstrained coordinate dimension $K - 1$.
    #[inline]
    pub fn coordinate_dimension(&self) -> usize {
        self.probabilities.len() - 1
    }

    /// Unconstrained additive log-ratio coordinates in $\mathbb{R}^{K-1}$:
    /// `\xi_i = \ln(p_i / p_K)` for $i = 1, \dots, K-1$.
    pub fn coordinates(&self) -> Result<Vec<f64>> {
        let k = self.probabilities.len();
        let p_ref = self.probabilities[k - 1];
        if p_ref <= 0.0 {
            return Err(MantraError::Validation(
                "reference probability must be positive".into(),
            ));
        }

        let mut coords = Vec::with_capacity(k - 1);
        for &p in &self.probabilities[..k - 1] {
            coords.push(math::ln(p / p_ref));
        }
        Ok(coords)
    }

    /// Constructs a `ProbabilitySimplexPoint` from unconstrained coordinates $\xi \in \mathbb{R}^{K-1}$.
    pub fn from_coordinates(count: usize, coordinates: &[f64]) -> Result<Self> {
        if count < 2 {
            return Err(MantraError::Validation(format!(
                "probability simplex count must be at least 2, got {count}"
            )));
        }
        if coordinates.len() != count - 1 {
            return Err(MantraError::Validation(format!(
                "coordinate dimension mismatch: expected {}, got {}",
                count - 1,
                coordinates.len()
            )));
        }

        let mut u = Vec::with_capacity(count);
        let mut max_u = 0.0_f64;
        for &c in coordinates {
            if !c.is_finite() {
                return Err(MantraError::Validation(
                    "coordinate values must be finite".into(),
                ));
            }
            u.push(c);
            if c > max_u {
                max_u = c;
            }
        }
        u.push(0.0); // reference coordinate p_K is 0 in log-ratio space

        let mut exp_u = Vec::with_capacity(count);
        let mut sum_exp = 0.0;
        for &val in &u {
            let e = math::exp(val - max_u);
            exp_u.push(e);
            sum_exp += e;
        }

        let eps = 1e-15;
        let mut probs = Vec::with_capacity(count);
        for e in exp_u {
            let p = (e / sum_exp).clamp(eps, 1.0 - eps);
            probs.push(p);
        }

        // Re-normalize after clamp
        let final_sum: f64 = probs.iter().sum();
        for p in &mut probs {
            *p /= final_sum;
        }

        Self::new(probs)
    }

    /// Coordinate Jacobian matrix $J_{ij} = \frac{\partial p_i}{\partial \xi_j}$ of size $K \times (K-1)$:
    ///
    /// $$J_{ij} = p_i (\delta_{ij} - p_j)$$
    /// for row $i \in \{0, \dots, K-1\}$ and column $j \in \{0, \dots, K-2\}$.
    #[allow(clippy::needless_range_loop)]
    pub fn coordinate_jacobian(&self) -> Result<Vec<Vec<f64>>> {
        let k = self.probabilities.len();
        let k_minus_1 = k - 1;
        let p = &self.probabilities;
        let mut jac = vec![vec![0.0; k_minus_1]; k];

        for row in 0..k {
            let p_i = p[row];
            for col in 0..k_minus_1 {
                let p_j = p[col];
                let delta = if row == col { 1.0 } else { 0.0 };
                jac[row][col] = p_i * (delta - p_j);
            }
        }

        Ok(jac)
    }

    /// Second coordinate derivatives $H_i[j][l] = \frac{\partial^2 p_i}{\partial \xi_j \partial \xi_l}$
    /// of size $(K-1) \times (K-1)$ for each $i \in \{0, \dots, K-1\}$:
    ///
    /// $$H_i[j][l] = p_i (\delta_{il} - p_l)(\delta_{ij} - p_j) - p_i p_j (\delta_{jl} - p_l)$$
    #[allow(clippy::needless_range_loop)]
    pub fn second_coordinate_derivatives(&self) -> Result<Vec<Vec<Vec<f64>>>> {
        let k = self.probabilities.len();
        let m = k - 1;
        let p = &self.probabilities;
        let mut hessians = Vec::with_capacity(k);

        for i in 0..k {
            let p_i = p[i];
            let mut hess = vec![vec![0.0; m]; m];
            for j in 0..m {
                let p_j = p[j];
                let delta_ij = if i == j { 1.0 } else { 0.0 };
                for l in 0..=j {
                    let p_l = p[l];
                    let delta_il = if i == l { 1.0 } else { 0.0 };
                    let delta_jl = if j == l { 1.0 } else { 0.0 };

                    let val =
                        p_i * (delta_il - p_l) * (delta_ij - p_j) - p_i * p_j * (delta_jl - p_l);
                    hess[j][l] = val;
                    hess[l][j] = val;
                }
            }
            hessians.push(hess);
        }

        Ok(hessians)
    }

    /// Retracts along an unconstrained coordinate tangent vector $v \in \mathbb{R}^{K-1}$.
    pub fn retract(&self, tangent: &[f64], step: f64) -> Result<Self> {
        let coords = self.coordinates()?;
        if coords.len() != tangent.len() {
            return Err(MantraError::Validation(format!(
                "tangent length {} != coordinate dimension {}",
                tangent.len(),
                coords.len()
            )));
        }
        if !step.is_finite() {
            return Err(MantraError::Validation("step must be finite".into()));
        }

        let updated: Vec<f64> = coords
            .iter()
            .zip(tangent)
            .map(|(c, v)| c + step * v)
            .collect();
        Self::from_coordinates(self.count(), &updated)
    }

    /// Normalized boundary margin $\mu = K \cdot \min_i p_i \in (0, 1]$.
    ///
    /// - $\mu = 1.0$ corresponds to uniform distribution: $p_i = 1/K$.
    /// - $\mu \to 0$ indicates one or more probabilities vanishing.
    pub fn boundary_margin(&self) -> f64 {
        let min_p = self
            .probabilities
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let k = self.probabilities.len() as f64;
        (k * min_p).clamp(0.0, 1.0)
    }

    /// Smallest probability in the distribution.
    pub fn min_probability(&self) -> f64 {
        self.probabilities
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    }
}
