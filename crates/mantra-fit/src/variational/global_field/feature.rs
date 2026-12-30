//! The finite-feature Gaussian process a learned correction is drawn from (issue #337), and the
//! linear map between its whitened coefficients and the plan's.
//!
//! For fixed inducing locations `Z`, a kernel `k` and `L L' = K_ZZ`,
//!
//! ```text
//! phi(s) = L^-1 k_Zs,   r_M(s) = (phi(s) - phi(s0))' w,   w ~ N(0, I_M)
//! ```
//!
//! is a finite-rank process with covariance `(phi(s) - phi(s0))' (phi(t) - phi(s0))`. It leaves out
//! the full process's conditional residual `k(s, s) - phi(s)' phi(s)`, which is reported
//! ([`FeatureMap::omitted_variance`]) and never added.
//!
//! The plan carries the deterministic function `r(s) = sum_l a_l (k(z_l, s) - k(z_l, s0))` with
//! `a = L^-T w`, so its smooth expressions hold the kernel alone and `a` by its parameter ids. The
//! two are the same function, by triangular solves and no inverse. No jitter is added: a pair of
//! inducing points too close to tell apart, and a kernel matrix with no usable factor, are errors
//! by name.

use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Inducing points closer than this many length scales are refused.
pub const DISTINCT_INDUCING_POINTS: f64 = 1e-4;
/// The smallest pivot of `K_ZZ`'s factorization, as a share of its diagonal, that is used.
pub const KERNEL_PIVOT_FLOOR: f64 = 1e-10;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FieldKernel {
    /// `a^2 exp(-d^2 / 2)`, `d = |s - t| / length_scale`.
    SquaredExponential,
    /// `a^2 (1 + sqrt(5) d + 5 d^2 / 3) exp(-sqrt(5) d)`.
    Matern52,
}

/// A declared finite-feature process over one dimensionless input. Every number is fixed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FiniteFeatureGp {
    pub kernel: FieldKernel,
    /// The full process's standard deviation.
    pub amplitude: f64,
    /// In the input's units.
    pub length_scale: f64,
    pub inducing: Vec<f64>,
    /// Where the correction is zero. Without one the process is not anchored, and a constant
    /// correction is interchangeable with the rate it multiplies.
    pub anchor: Option<f64>,
    /// The inputs the study speaks of. Outside it the features decay and say nothing.
    pub support: [f64; 2],
}

/// How the plan's coefficients are made from whitened ones.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FieldPrior {
    FiniteFeatureGp(FiniteFeatureGp),
    /// Independent `N(0, sd^2)` coefficients of any other function the plan holds: a network's
    /// weights, a spline basis's coefficients.
    Independent {
        sd: Vec<f64>,
    },
}

/// A process with its factor.
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureMap {
    process: FiniteFeatureGp,
    lower: Vec<Vec<f64>>,
}

/// The coefficients' map, ready to apply.
#[derive(Debug, Clone, PartialEq)]
pub enum CoefficientMap {
    Kernel(FeatureMap),
    Independent(Vec<f64>),
}

fn invalid(what: String) -> MantraError {
    MantraError::Validation(format!("the global field's prior: {what}"))
}

impl FiniteFeatureGp {
    pub fn kernel(&self, s: f64, t: f64) -> f64 {
        let d = (s - t).abs() / self.length_scale;
        let shape = match self.kernel {
            FieldKernel::SquaredExponential => math::exp(-0.5 * d * d),
            FieldKernel::Matern52 => {
                let r = 5f64.sqrt() * d;
                (1.0 + r + r * r / 3.0) * math::exp(-r)
            }
        };
        self.amplitude * self.amplitude * shape
    }

    /// The process with `K_ZZ` factored, or why it cannot be used.
    pub fn factored(&self) -> Result<FeatureMap> {
        let positive = |v: f64| v.is_finite() && v > 0.0;
        if !positive(self.amplitude) || !positive(self.length_scale) {
            return Err(invalid(format!(
                "amplitude and length_scale must be positive, got {} and {}",
                self.amplitude, self.length_scale
            )));
        }
        if self.inducing.is_empty() || self.inducing.iter().any(|z| !z.is_finite()) {
            return Err(invalid(
                "inducing must be a non-empty list of finite locations".into(),
            ));
        }
        let [low, high] = self.support;
        if !(low.is_finite() && high.is_finite() && low < high) {
            return Err(invalid(format!(
                "support must be an interval, got [{low}, {high}]"
            )));
        }
        if self.anchor.is_some_and(|s| !s.is_finite()) {
            return Err(invalid("the anchor is not finite".into()));
        }
        for (i, a) in self.inducing.iter().enumerate() {
            for b in &self.inducing[..i] {
                if (a - b).abs() < DISTINCT_INDUCING_POINTS * self.length_scale {
                    return Err(invalid(format!(
                        "near-duplicate inducing points {b} and {a}: closer than \
                         {DISTINCT_INDUCING_POINTS:e} length scales. No jitter is added; drop one"
                    )));
                }
            }
        }
        let gram: Vec<Vec<f64>> = (self.inducing.iter())
            .map(|a| self.inducing.iter().map(|b| self.kernel(*a, *b)).collect())
            .collect();
        let refuse = |smallest: String| {
            invalid(format!(
                "the kernel matrix of {} inducing points has no usable factor ({smallest}). No \
                 jitter is added; space the points further apart, shorten the length scale or \
                 declare a rougher kernel",
                gram.len()
            ))
        };
        let lower = mantra_model::cholesky(&gram).map_err(|e| refuse(e.to_string()))?;
        let smallest = (lower.iter().enumerate())
            .map(|(i, row)| row[i] * row[i] / gram[i][i])
            .fold(f64::INFINITY, f64::min);
        if smallest < KERNEL_PIVOT_FLOOR {
            return Err(refuse(format!(
                "its smallest pivot is {smallest:.2e} of its diagonal, below {KERNEL_PIVOT_FLOOR:e}"
            )));
        }
        Ok(FeatureMap {
            process: self.clone(),
            lower,
        })
    }
}

/// `L^-1 v`.
fn forward(lower: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(v.len());
    for (i, row) in lower.iter().enumerate() {
        let done: f64 = row[..i].iter().zip(&out).map(|(l, x)| l * x).sum();
        out.push((v[i] - done) / row[i]);
    }
    out
}

/// `L^-T v`.
fn backward(lower: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    let mut out = v.to_vec();
    for i in (0..v.len()).rev() {
        let done: f64 = (i + 1..v.len()).map(|j| lower[j][i] * out[j]).sum();
        out[i] = (out[i] - done) / lower[i][i];
    }
    out
}

impl FeatureMap {
    pub fn process(&self) -> &FiniteFeatureGp {
        &self.process
    }

    /// The features at `s`, less the anchor's where there is one.
    pub fn features(&self, s: f64) -> Vec<f64> {
        let p = &self.process;
        let column: Vec<f64> = (p.inducing.iter())
            .map(|z| p.kernel(*z, s) - p.anchor.map_or(0.0, |s0| p.kernel(*z, s0)))
            .collect();
        forward(&self.lower, &column)
    }

    /// The finite-rank process's covariance.
    pub fn covariance(&self, s: f64, t: f64) -> f64 {
        let (a, b) = (self.features(s), self.features(t));
        a.iter().zip(&b).map(|(a, b)| a * b).sum()
    }

    /// `k(s, s) - phi(s)' phi(s)`: the conditional variance of the full process, before any
    /// anchor, that the finite features leave out.
    pub fn omitted_variance(&self, s: f64) -> f64 {
        let p = &self.process;
        let column: Vec<f64> = p.inducing.iter().map(|z| p.kernel(*z, s)).collect();
        let phi = forward(&self.lower, &column);
        p.kernel(s, s) - phi.iter().map(|v| v * v).sum::<f64>()
    }
}

impl FieldPrior {
    pub fn mapped(&self) -> Result<CoefficientMap> {
        match self {
            Self::FiniteFeatureGp(process) => Ok(CoefficientMap::Kernel(process.factored()?)),
            Self::Independent { sd } => {
                if sd.is_empty() || sd.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
                    return Err(invalid("every sd must be positive".into()));
                }
                Ok(CoefficientMap::Independent(sd.clone()))
            }
        }
    }

    /// The name of the bound a fit under this prior minimizes the negative of.
    pub fn objective(&self) -> &'static str {
        match self {
            Self::FiniteFeatureGp(_) => super::FINITE_FEATURE_GP_ODE_ELBO,
            Self::Independent { .. } => super::GAUSSIAN_COEFFICIENT_ODE_ELBO,
        }
    }
}

impl CoefficientMap {
    pub fn dimension(&self) -> usize {
        match self {
            Self::Kernel(map) => map.lower.len(),
            Self::Independent(sd) => sd.len(),
        }
    }

    /// The plan's coefficients at whitened ones: `L^-T w`, or `sd * w`.
    pub fn coefficients(&self, w: &[f64]) -> Vec<f64> {
        match self {
            Self::Kernel(map) => backward(&map.lower, w),
            Self::Independent(sd) => sd.iter().zip(w).map(|(s, w)| s * w).collect(),
        }
    }

    /// A gradient over the plan's coefficients, over the whitened ones.
    pub fn pull_back(&self, g: &[f64]) -> Vec<f64> {
        match self {
            Self::Kernel(map) => forward(&map.lower, g),
            Self::Independent(sd) => sd.iter().zip(g).map(|(s, g)| s * g).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn process(kernel: FieldKernel) -> FiniteFeatureGp {
        FiniteFeatureGp {
            kernel,
            amplitude: 0.7,
            length_scale: 1.3,
            inducing: vec![0.0, 0.9, 2.1, 3.7],
            anchor: Some(0.4),
            support: [0.0, 4.0],
        }
    }

    /// The function the plan holds, `sum_l a_l (k(z_l, s) - k(z_l, s0))`, is `features(s)' w`, and
    /// the two gradient maps are transposes.
    #[test]
    fn the_plan_s_coefficients_give_the_whitened_function() {
        for kernel in [FieldKernel::SquaredExponential, FieldKernel::Matern52] {
            let p = process(kernel);
            let map = p.factored().unwrap();
            let w = [0.3, -1.1, 0.8, 0.2];
            let coefficients = CoefficientMap::Kernel(map.clone());
            let a = coefficients.coefficients(&w);
            for s in [0.0, 0.4, 1.5, 5.0] {
                let held: f64 = (p.inducing.iter().zip(&a))
                    .map(|(z, a)| a * (p.kernel(*z, s) - p.kernel(*z, 0.4)))
                    .sum();
                let whitened: f64 = map.features(s).iter().zip(&w).map(|(f, w)| f * w).sum();
                assert!((held - whitened).abs() < 1e-13, "{kernel:?} {s}");
            }
            let g = [0.5, -0.2, 1.4, 0.9];
            let left: f64 = a.iter().zip(&g).map(|(a, g)| a * g).sum();
            let right: f64 = (coefficients.pull_back(&g).iter().zip(&w))
                .map(|(a, b)| a * b)
                .sum();
            assert!((left - right).abs() < 1e-13);
            assert!(map.features(0.4).iter().all(|f| f.abs() < 1e-15));
            // At an inducing point the features hold the whole process.
            assert!(map.omitted_variance(0.9).abs() < 1e-14);
            assert!(map.omitted_variance(1.5) > 0.0);
        }
    }

    #[test]
    fn an_unusable_kernel_factor_is_named_and_never_jittered() {
        let mut close = process(FieldKernel::Matern52);
        close.inducing[1] = 1e-5;
        let error = close.factored().unwrap_err().to_string();
        assert!(error.contains("near-duplicate"), "{error}");
        let dense = FiniteFeatureGp {
            inducing: (0..32).map(|i| 4.0 * f64::from(i) / 31.0).collect(),
            ..process(FieldKernel::SquaredExponential)
        };
        let error = dense.factored().unwrap_err().to_string();
        assert!(error.contains("no usable factor"), "{error}");
        let rougher = FiniteFeatureGp {
            kernel: FieldKernel::Matern52,
            ..dense
        };
        assert!(rougher.factored().is_ok());
    }
}
