//! A chart for an ordered sequence of times inside per-time feasibility windows with a strict
//! minimum spacing (issue #49).
//!
//! The feasible set is the open polytope
//!
//! ```text
//! a_i < t_i < b_i,   t_i - t_{i-1} > g_i   (i = 2..K)
//! ```
//!
//! of `K` times, each in its own window `(a_i, b_i)`, consecutive times at least `g_i` apart. It is
//! charted sequentially: with the constant upper limits
//!
//! ```text
//! B_i = min over j >= i of (b_j - g_{i+1} - ... - g_j)
//! ```
//!
//! (the latest `t_i` that still leaves room for every later time) and the lower limit
//! `l_i = max(a_i, t_{i-1} + g_i)` (`l_1 = a_1`),
//!
//! ```text
//! t_i = l_i + (B_i - l_i) sigma(z_i),   z in R^K.
//! ```
//!
//! The map is a diffeomorphism of `R^K` onto the feasible set away from the set where
//! `t_{i-1} + g_i = a_i` exactly (the `max` switches branch there: the chart is continuous but its
//! derivative jumps). [`WindowedSequencePoint::kink_margin`] reports how far an iterate is from that
//! set; the Jacobian (lower triangular) and the second derivatives are exact on either side of it.
//! The feasible set is empty, and the chart refused, when some `B_i <= a_i`.

use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The windows and gaps of a [`WindowedSequencePoint`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WindowedSequenceSpec {
    /// `a_i`.
    pub lower: Vec<f64>,
    /// `b_i`.
    pub upper: Vec<f64>,
    /// `g_i` for `i = 2..K` (`K - 1` entries), each nonnegative.
    pub gaps: Vec<f64>,
}

impl WindowedSequenceSpec {
    pub fn count(&self) -> usize {
        self.lower.len()
    }

    fn validate(&self) -> Result<()> {
        let k = self.lower.len();
        if k == 0 || self.upper.len() != k || self.gaps.len() + 1 != k {
            return Err(MantraError::Validation(format!(
                "a windowed sequence needs K >= 1 windows and K - 1 gaps; got {} lower, {} upper, \
                 {} gaps",
                k,
                self.upper.len(),
                self.gaps.len()
            )));
        }
        for i in 0..k {
            if !(self.lower[i].is_finite() && self.upper[i].is_finite())
                || self.lower[i] >= self.upper[i]
            {
                return Err(MantraError::Validation(format!(
                    "window {i} ({}, {}) is not a nonempty finite interval",
                    self.lower[i], self.upper[i]
                )));
            }
        }
        if self.gaps.iter().any(|g| !(g.is_finite() && *g >= 0.0)) {
            return Err(MantraError::Validation(
                "windowed sequence gaps must be finite and nonnegative".into(),
            ));
        }
        let limits = self.upper_limits();
        for (i, (&b, &a)) in limits.iter().zip(&self.lower).enumerate() {
            if b <= a {
                return Err(MantraError::Validation(format!(
                    "the windows and spacing leave no room for time {i}: its latest feasible value \
                     {b} is not above its window's start {a}"
                )));
            }
        }
        // The earliest feasible sequence must also fit.
        let mut earliest = self.lower[0];
        for (i, &limit) in limits.iter().enumerate().skip(1) {
            earliest = self.lower[i].max(earliest + self.gaps[i - 1]);
            if earliest >= limit {
                return Err(MantraError::Validation(format!(
                    "the windows and spacing leave no room for time {i}: its earliest feasible \
                     value {earliest} is not below its latest {limit}"
                )));
            }
        }
        Ok(())
    }

    /// `B_i`.
    pub fn upper_limits(&self) -> Vec<f64> {
        let k = self.lower.len();
        let mut limits = vec![0.0; k];
        for i in (0..k).rev() {
            limits[i] = if i + 1 == k {
                self.upper[i]
            } else {
                self.upper[i].min(limits[i + 1] - self.gaps[i])
            };
        }
        limits
    }
}

/// A point of the windowed-sequence chart.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WindowedSequencePoint {
    pub times: Vec<f64>,
    pub spec: WindowedSequenceSpec,
}

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + math::exp(-z))
    } else {
        let e = math::exp(z);
        e / (1.0 + e)
    }
}

impl WindowedSequencePoint {
    /// Validates `times` against `spec` (strictly inside every window and gap).
    pub fn new(times: Vec<f64>, spec: WindowedSequenceSpec) -> Result<Self> {
        spec.validate()?;
        if times.len() != spec.count() {
            return Err(MantraError::Validation(format!(
                "windowed sequence has {} windows but {} times",
                spec.count(),
                times.len()
            )));
        }
        let limits = spec.upper_limits();
        for i in 0..times.len() {
            let t = times[i];
            let lower = if i == 0 {
                spec.lower[0]
            } else {
                spec.lower[i].max(times[i - 1] + spec.gaps[i - 1])
            };
            if !(t.is_finite() && t > lower && t < limits[i]) {
                return Err(MantraError::Validation(format!(
                    "time {i} = {t} is not strictly inside its feasible interval ({lower}, {})",
                    limits[i]
                )));
            }
        }
        Ok(Self { times, spec })
    }

    pub fn dimension(&self) -> usize {
        self.times.len()
    }

    /// `l_i` at this point and whether it is the spacing branch (`t_{i-1} + g_i > a_i`).
    fn lower_limits(&self) -> (Vec<f64>, Vec<bool>) {
        let k = self.times.len();
        let mut lower = Vec::with_capacity(k);
        let mut spacing = Vec::with_capacity(k);
        for i in 0..k {
            if i == 0 {
                lower.push(self.spec.lower[0]);
                spacing.push(false);
            } else {
                let after = self.times[i - 1] + self.spec.gaps[i - 1];
                let active = after > self.spec.lower[i];
                lower.push(if active { after } else { self.spec.lower[i] });
                spacing.push(active);
            }
        }
        (lower, spacing)
    }

    /// `u_i = sigma(z_i)` at this point.
    fn fractions(&self) -> Vec<f64> {
        let (lower, _) = self.lower_limits();
        let limits = self.spec.upper_limits();
        (0..self.times.len())
            .map(|i| (self.times[i] - lower[i]) / (limits[i] - lower[i]))
            .collect()
    }

    pub fn coordinates(&self) -> Result<Vec<f64>> {
        Ok(self
            .fractions()
            .into_iter()
            .map(|u| math::ln(u / (1.0 - u)))
            .collect())
    }

    pub fn from_coordinates(spec: &WindowedSequenceSpec, coordinates: &[f64]) -> Result<Self> {
        spec.validate()?;
        let k = spec.count();
        if coordinates.len() != k || coordinates.iter().any(|z| !z.is_finite()) {
            return Err(MantraError::Validation(format!(
                "windowed sequence needs {k} finite coordinates"
            )));
        }
        let limits = spec.upper_limits();
        let mut times = Vec::with_capacity(k);
        for i in 0..k {
            let lower = if i == 0 {
                spec.lower[0]
            } else {
                spec.lower[i].max(times[i - 1] + spec.gaps[i - 1])
            };
            let span = limits[i] - lower;
            // A fraction a hair from 0 or 1 still gives a time strictly inside.
            let u = sigmoid(coordinates[i]).clamp(1e-15, 1.0 - 1e-15);
            times.push(lower + span * u);
        }
        Self::new(times, spec.clone())
    }

    /// `d t_i / d z_j`, lower triangular.
    #[allow(clippy::needless_range_loop)]
    pub fn coordinate_jacobian(&self) -> Result<Vec<Vec<f64>>> {
        let k = self.times.len();
        let (lower, spacing) = self.lower_limits();
        let limits = self.spec.upper_limits();
        let u = self.fractions();
        let mut jacobian = vec![vec![0.0; k]; k];
        for i in 0..k {
            if spacing[i] {
                for j in 0..i {
                    jacobian[i][j] = (1.0 - u[i]) * jacobian[i - 1][j];
                }
            }
            jacobian[i][i] = (limits[i] - lower[i]) * u[i] * (1.0 - u[i]);
        }
        Ok(jacobian)
    }

    /// `d^2 t_i / d z_j d z_l`, one symmetric `K x K` matrix per time.
    #[allow(clippy::needless_range_loop)]
    pub fn second_coordinate_derivatives(&self) -> Result<Vec<Vec<Vec<f64>>>> {
        let k = self.times.len();
        let (lower, spacing) = self.lower_limits();
        let limits = self.spec.upper_limits();
        let u = self.fractions();
        let jacobian = self.coordinate_jacobian()?;
        let mut second = vec![vec![vec![0.0; k]; k]; k];
        for i in 0..k {
            let s = u[i] * (1.0 - u[i]);
            if spacing[i] {
                for j in 0..i {
                    for l in 0..i {
                        second[i][j][l] = (1.0 - u[i]) * second[i - 1][j][l];
                    }
                }
                // The mixed terms with z_i: d/dz_i of (1 - u_i) dt_{i-1}/dz_j.
                for j in 0..i {
                    let value = -s * jacobian[i - 1][j];
                    second[i][j][i] = value;
                    second[i][i][j] = value;
                }
            }
            second[i][i][i] = (limits[i] - lower[i]) * s * (1.0 - 2.0 * u[i]);
        }
        Ok(second)
    }

    pub fn retract(&self, tangent: &[f64], step: f64) -> Result<Self> {
        let z = self.coordinates()?;
        if tangent.len() != z.len() || !step.is_finite() {
            return Err(MantraError::Validation(
                "windowed sequence retraction needs a tangent of the chart's dimension and a \
                 finite step"
                    .into(),
            ));
        }
        let moved: Vec<f64> = z.iter().zip(tangent).map(|(a, b)| a + step * b).collect();
        Self::from_coordinates(&self.spec, &moved)
    }

    /// The smallest distance from a time to a constraint it is bounded by (its window, the spacing
    /// to its predecessor, the latest time that leaves room for its successors).
    pub fn min_slack(&self) -> f64 {
        let (lower, _) = self.lower_limits();
        let limits = self.spec.upper_limits();
        (0..self.times.len())
            .map(|i| (self.times[i] - lower[i]).min(limits[i] - self.times[i]))
            .fold(f64::INFINITY, f64::min)
    }

    /// The smallest `|t_{i-1} + g_i - a_i|`: how far the point is from the set where the chart's
    /// lower limit switches between the window and the spacing (its derivative jumps there).
    pub fn kink_margin(&self) -> f64 {
        (1..self.times.len())
            .map(|i| (self.times[i - 1] + self.spec.gaps[i - 1] - self.spec.lower[i]).abs())
            .fold(f64::INFINITY, f64::min)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> WindowedSequenceSpec {
        WindowedSequenceSpec {
            lower: vec![0.25, 0.5, 3.0, 6.0],
            upper: vec![2.0, 4.0, 8.0, 7.0],
            gaps: vec![0.5, 0.5, 1.0],
        }
    }

    #[test]
    fn coordinates_round_trip_and_stay_feasible() {
        for seed in 0..50 {
            let z: Vec<f64> = (0..4)
                .map(|i| ((seed * 7 + i * 13) % 17) as f64 - 8.0)
                .collect();
            let point = WindowedSequencePoint::from_coordinates(&spec(), &z).unwrap();
            let back = point.coordinates().unwrap();
            for (a, b) in z.iter().zip(&back) {
                assert!((a - b).abs() < 1e-6 * (1.0 + a.abs()), "{z:?} {back:?}");
            }
        }
    }

    fn times_at(z: &[f64]) -> Vec<f64> {
        WindowedSequencePoint::from_coordinates(&spec(), z)
            .unwrap()
            .times
    }

    #[test]
    fn jacobian_and_second_derivatives_match_central_differences() {
        // On both sides of the kink: the second time's spacing branch active and inactive.
        for z in [
            vec![0.3, -0.2, 0.1, 0.4],
            vec![2.5, 1.0, -1.5, 0.2],
            vec![-1.0, 0.7, 0.9, -0.4],
        ] {
            let point = WindowedSequencePoint::from_coordinates(&spec(), &z).unwrap();
            assert!(point.kink_margin() > 1e-3, "{z:?}");
            let jacobian = point.coordinate_jacobian().unwrap();
            let second = point.second_coordinate_derivatives().unwrap();
            let h = 1e-5;
            for j in 0..4 {
                let mut up = z.clone();
                up[j] += h;
                let mut down = z.clone();
                down[j] -= h;
                let (tu, td) = (times_at(&up), times_at(&down));
                let pu = WindowedSequencePoint::from_coordinates(&spec(), &up)
                    .unwrap()
                    .coordinate_jacobian()
                    .unwrap();
                let pd = WindowedSequencePoint::from_coordinates(&spec(), &down)
                    .unwrap()
                    .coordinate_jacobian()
                    .unwrap();
                for i in 0..4 {
                    let fd = (tu[i] - td[i]) / (2.0 * h);
                    assert!((jacobian[i][j] - fd).abs() < 1e-7, "J[{i}][{j}] at {z:?}");
                    for l in 0..4 {
                        let fd2 = (pu[i][l] - pd[i][l]) / (2.0 * h);
                        assert!(
                            (second[i][l][j] - fd2).abs() < 1e-6,
                            "H[{i}][{l}][{j}] {} vs {fd2} at {z:?}",
                            second[i][l][j]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn an_empty_feasible_set_is_refused() {
        let crowded = WindowedSequenceSpec {
            lower: vec![0.0, 0.0],
            upper: vec![1.0, 1.0],
            gaps: vec![1.5],
        };
        assert!(WindowedSequencePoint::from_coordinates(&crowded, &[0.0, 0.0]).is_err());
    }
}
