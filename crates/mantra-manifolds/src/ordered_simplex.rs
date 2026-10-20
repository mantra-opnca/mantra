//! Ordered simplex manifold chart representing strictly ordered sampling times
//! `0 < t_1 < t_2 < ... < t_K < T_max`.
//!
//! Sampling schedules in pharmacometrics and NLME optimal design naturally live on
//! the bounded open cone of strictly ascending event times below an observation horizon `T_max`.
//! This module parameterizes the increments `Δ_1 = t_1, Δ_2 = t_2 - t_1, ..., Δ_{K+1} = T_max - t_K`
//! via the additive log-ratio (ALR) diffeomorphism to unconstrained `R^K`, providing exact
//! closed-form coordinate Jacobians, Hessians, retractions, and boundary diagnostics.
use mantra_types::math;

use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// A point on the ordered-time simplex `0 < t_1 < t_2 < ... < t_K < T_max`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OrderedSimplexPoint {
    /// Ascending sampling times strictly within `(0, max_time)`.
    pub times: Vec<f64>,
    /// Upper time horizon `T_max`.
    pub max_time: f64,
}

impl OrderedSimplexPoint {
    /// Creates and validates a new point on the ordered simplex.
    pub fn new(times: Vec<f64>, max_time: f64) -> Result<Self> {
        if !max_time.is_finite() || max_time <= 0.0 {
            return Err(MantraError::Validation(format!(
                "ordered simplex max_time must be finite and strictly positive, got {max_time}"
            )));
        }
        if times.is_empty() {
            return Err(MantraError::Validation(
                "ordered simplex must have at least one time point".into(),
            ));
        }

        let mut prev = 0.0;
        for (i, &t) in times.iter().enumerate() {
            if !t.is_finite() {
                return Err(MantraError::Validation(format!(
                    "ordered simplex time at index {i} is not finite: {t}"
                )));
            }
            if t <= prev {
                return Err(MantraError::Validation(format!(
                    "ordered simplex times must be strictly ascending: times[{i}]={t} <= previous={prev}"
                )));
            }
            prev = t;
        }

        let last = *times.last().unwrap();
        if last >= max_time {
            return Err(MantraError::Validation(format!(
                "ordered simplex last time {last} must be strictly less than max_time {max_time}"
            )));
        }

        Ok(Self { times, max_time })
    }

    /// Number of timepoints $K$.
    #[inline]
    pub fn dimension(&self) -> usize {
        self.times.len()
    }

    /// Computes the $K + 1$ positive increments
    /// `Δ_1 = t_1, Δ_2 = t_2 - t_1, ..., Δ_K = t_K - t_{K-1}, Δ_{K+1} = T_max - t_K`.
    pub fn increments(&self) -> Vec<f64> {
        let k = self.times.len();
        let mut deltas = Vec::with_capacity(k + 1);
        let mut prev = 0.0;
        for &t in &self.times {
            deltas.push(t - prev);
            prev = t;
        }
        deltas.push(self.max_time - prev);
        deltas
    }

    /// Computes normalized increment proportions `p_i = Δ_i / T_max`, summing to 1.
    pub fn proportions(&self) -> Vec<f64> {
        let deltas = self.increments();
        deltas.into_iter().map(|d| d / self.max_time).collect()
    }

    /// Unconstrained additive log-ratio (ALR) coordinates in $\mathbb{R}^K$:
    /// `ξ_k = ln(Δ_k / Δ_{K+1}) = ln(p_k / p_{K+1})` for $k = 1, \dots, K$.
    pub fn coordinates(&self) -> Result<Vec<f64>> {
        let deltas = self.increments();
        let k = self.times.len();
        let delta_ref = deltas[k];
        if delta_ref <= 0.0 {
            return Err(MantraError::Validation(
                "reference increment must be positive".into(),
            ));
        }

        let mut coords = Vec::with_capacity(k);
        for &d in &deltas[..k] {
            if d <= 0.0 {
                return Err(MantraError::Validation(
                    "all increments must be positive".into(),
                ));
            }
            coords.push(math::ln(d / delta_ref));
        }
        Ok(coords)
    }

    /// Constructs an `OrderedSimplexPoint` from unconstrained coordinates $\xi \in \mathbb{R}^K$.
    ///
    /// Guarantees that the resulting times are strictly interior:
    /// `0 < t_1 < t_2 < ... < t_K < T_max`.
    pub fn from_coordinates(count: usize, max_time: f64, coordinates: &[f64]) -> Result<Self> {
        if coordinates.len() != count {
            return Err(MantraError::Validation(format!(
                "ordered simplex coordinate dimension mismatch: expected {count}, got {}",
                coordinates.len()
            )));
        }
        if count == 0 {
            return Err(MantraError::Validation(
                "ordered simplex count must be at least 1".into(),
            ));
        }
        if !max_time.is_finite() || max_time <= 0.0 {
            return Err(MantraError::Validation(
                "ordered simplex max_time must be positive and finite".into(),
            ));
        }

        // Numerical stability: subtract max coordinate before exponentiation.
        let mut u = Vec::with_capacity(count + 1);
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
        u.push(0.0); // reference coordinate is 0 in unconstrained logit space

        let mut exp_u = Vec::with_capacity(count + 1);
        let mut sum_exp = 0.0;
        for &val in &u {
            let e = math::exp(val - max_u);
            exp_u.push(e);
            sum_exp += e;
        }

        // Clamp each proportion away from boundary to guarantee strict interior
        // even under extreme coordinate values.
        let eps = 1e-12;
        let mut probs = Vec::with_capacity(count + 1);
        for e in exp_u {
            probs.push((e / sum_exp).max(eps));
        }
        let total_p: f64 = probs.iter().sum();
        for p in &mut probs {
            *p /= total_p;
        }

        let mut times = Vec::with_capacity(count);
        let mut cumsum = 0.0;
        for &p in &probs[..count] {
            cumsum += p * max_time;
            times.push(cumsum);
        }

        // Numerical safety clamp: strictly interior to (0, max_time)
        if let Some(last) = times.last_mut() {
            if *last >= max_time {
                *last = max_time - eps * max_time;
            }
        }
        for i in (0..count.saturating_sub(1)).rev() {
            if times[i] >= times[i + 1] {
                times[i] = times[i + 1] - eps * max_time;
            }
        }

        Self::new(times, max_time)
    }

    /// Coordinate Jacobian matrix $J_{kj} = \frac{\partial t_k}{\partial \xi_j}$ of size $K \times K$:
    ///
    /// Since $t_k = T_{max} \sum_{i=1}^k p_i$ and $\frac{\partial p_i}{\partial \xi_j} = p_i (\delta_{ij} - p_j)$,
    /// $$J_{kj} = T_{max} p_j \left( \mathbb{I}(j \le k) - \frac{t_k}{T_{max}} \right)$$
    /// (using 0-based indexing for row $k$ and column $j$).
    #[allow(clippy::needless_range_loop)]
    pub fn coordinate_jacobian(&self) -> Result<Vec<Vec<f64>>> {
        let k = self.times.len();
        let p = self.proportions();
        let mut jac = vec![vec![0.0; k]; k];

        for row in 0..k {
            let tk = self.times[row];
            let tk_ratio = tk / self.max_time;
            for col in 0..k {
                let p_j = p[col];
                let indicator = if col <= row { 1.0 } else { 0.0 };
                jac[row][col] = self.max_time * p_j * (indicator - tk_ratio);
            }
        }

        Ok(jac)
    }

    /// Second coordinate derivatives (Hessians) of each time component $t_k$ with respect
    /// to coordinates $\xi_j, \xi_l$:
    ///
    /// $$H_k[j][l] = \frac{\partial^2 t_k}{\partial \xi_j \partial \xi_l} =
    /// T_{max} p_j (\delta_{jl} - p_l) \left( \mathbb{I}(j \le k) - \frac{t_k}{T_{max}} \right)
    /// - p_j J_{kl}$$
    ///
    /// Returns a vector of $K$ symmetric $K \times K$ matrices.
    #[allow(clippy::needless_range_loop)]
    pub fn second_coordinate_derivatives(&self) -> Result<Vec<Vec<Vec<f64>>>> {
        let k = self.times.len();
        let p = self.proportions();
        let jac = self.coordinate_jacobian()?;
        let mut hessians = Vec::with_capacity(k);

        for row in 0..k {
            let tk = self.times[row];
            let tk_ratio = tk / self.max_time;
            let mut hess = vec![vec![0.0; k]; k];

            for j in 0..k {
                let p_j = p[j];
                let ind_j = if j <= row { 1.0 } else { 0.0 };
                for l in 0..=j {
                    let p_l = p[l];
                    let delta_jl = if j == l { 1.0 } else { 0.0 };
                    let val = self.max_time * p_j * (delta_jl - p_l) * (ind_j - tk_ratio)
                        - p_j * jac[row][l];
                    hess[j][l] = val;
                    hess[l][j] = val;
                }
            }
            hessians.push(hess);
        }

        Ok(hessians)
    }

    /// Retracts along an unconstrained coordinate tangent vector $v \in \mathbb{R}^K$:
    ///
    /// Maps $R_t(v, step) = \text{from\_coordinates}(\xi + step \cdot v)$.
    /// Preserves strict ordering and boundaries unconditionally.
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
        Self::from_coordinates(self.dimension(), self.max_time, &updated)
    }

    /// Normalized boundary margin $\mu = (K + 1) \frac{\min \Delta_i}{T_{max}} \in (0, 1]$.
    ///
    /// - $\mu = 1.0$ corresponds to ideal uniform spacing: $\Delta_i = T_{max} / (K + 1)$.
    /// - $\mu \to 0$ indicates timepoints coalescing or approaching the boundary $0$ or $T_{max}$.
    pub fn boundary_margin(&self) -> f64 {
        let deltas = self.increments();
        let min_delta = deltas.iter().copied().fold(f64::INFINITY, f64::min);
        let k_plus_1 = (self.times.len() + 1) as f64;
        (k_plus_1 * min_delta / self.max_time).clamp(0.0, 1.0)
    }

    /// Smallest time interval between consecutive events (including $0$ and $T_{max}$).
    pub fn min_increment(&self) -> f64 {
        let deltas = self.increments();
        deltas.iter().copied().fold(f64::INFINITY, f64::min)
    }
}
