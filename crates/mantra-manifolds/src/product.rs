//! Product manifold composition.
//!
//! Provides a unified Riemannian product manifold `\mathcal{M} = \prod_i \mathcal{M}_i`
//! combining heterogeneous factors: unconstrained Euclidean reals, log-positive scalars,
//! bounded intervals, ordered sampling simplices, probability simplices, and SPD covariance blocks.
//! Supports composite coordinates, block-diagonal Jacobians, component retractions,
//! and aggregate boundary diagnostics.

use crate::boundary::{BoundaryDiagnostics, FactorBoundaryStatus};
use crate::ordered_simplex::OrderedSimplexPoint;
use crate::probability_simplex::ProbabilitySimplexPoint;
use crate::windowed_sequence::{WindowedSequencePoint, WindowedSequenceSpec};
use crate::{
    bounded_coordinate_jacobian, log_positive_coordinate_jacobian, symmetric_eigenvalues, SpdPoint,
};
use mantra_types::math;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Specification of an individual Riemannian manifold factor within a product manifold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ManifoldFactor {
    /// Unconstrained Euclidean space `\mathbb{R}^d`.
    Real { dimension: usize },
    /// Strictly positive scalars `(0, \infty)^d` via the logarithmic chart.
    LogPositive { dimension: usize },
    /// Bounded scalars `\prod (lower_i, upper_i)` via scaled logit charts.
    Bounded { bounds: Vec<(f64, f64)> },
    /// Ordered sampling times `0 < t_1 < ... < t_K < T_max`.
    OrderedSimplex { max_time: f64, count: usize },
    /// Discrete probability distribution `\Delta^{K-1}` summing to 1.
    ProbabilitySimplex { count: usize },
    /// Symmetric positive-definite matrices `\mathcal{S}_{++}^p` via log-Cholesky.
    SpdCholesky { dimension: usize },
    /// Ordered times in per-time windows with a minimum spacing, by the sequential logit chart.
    WindowedSequence { spec: WindowedSequenceSpec },
}

impl ManifoldFactor {
    /// Unconstrained coordinate dimension for this factor.
    pub fn coordinate_dimension(&self) -> usize {
        match self {
            Self::Real { dimension } => *dimension,
            Self::LogPositive { dimension } => *dimension,
            Self::Bounded { bounds } => bounds.len(),
            Self::OrderedSimplex { count, .. } => *count,
            Self::ProbabilitySimplex { count } => count.saturating_sub(1),
            Self::SpdCholesky { dimension } => dimension * (dimension + 1) / 2,
            Self::WindowedSequence { spec } => spec.count(),
        }
    }

    /// Natural-scale parameter dimension for this factor.
    pub fn natural_dimension(&self) -> usize {
        match self {
            Self::Real { dimension } => *dimension,
            Self::LogPositive { dimension } => *dimension,
            Self::Bounded { bounds } => bounds.len(),
            Self::OrderedSimplex { count, .. } => *count,
            Self::ProbabilitySimplex { count } => *count,
            Self::SpdCholesky { dimension } => dimension * (dimension + 1) / 2,
            Self::WindowedSequence { spec } => spec.count(),
        }
    }
}

/// A product manifold definition composed of an ordered list of factors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProductManifold {
    pub factors: Vec<ManifoldFactor>,
}

impl ProductManifold {
    /// Creates a new product manifold from its factors.
    pub fn new(factors: Vec<ManifoldFactor>) -> Self {
        Self { factors }
    }

    /// Total unconstrained coordinate dimension $D = \sum d_i$.
    pub fn total_coordinate_dimension(&self) -> usize {
        self.factors.iter().map(|f| f.coordinate_dimension()).sum()
    }

    /// Total natural parameter dimension.
    pub fn total_natural_dimension(&self) -> usize {
        self.factors.iter().map(|f| f.natural_dimension()).sum()
    }
}

/// A specific point on an individual factor of a product manifold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProductPointFactor {
    Real(Vec<f64>),
    LogPositive(Vec<f64>),
    Bounded(Vec<f64>),
    OrderedSimplex(OrderedSimplexPoint),
    ProbabilitySimplex(ProbabilitySimplexPoint),
    SpdCholesky(SpdPoint),
    WindowedSequence(WindowedSequencePoint),
}

/// A composite point on a product manifold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProductPoint {
    pub factors: Vec<ProductPointFactor>,
}

impl ProductPoint {
    /// Flattens the point into unconstrained coordinate space $\Xi \in \mathbb{R}^D$.
    pub fn coordinates(&self) -> Result<Vec<f64>> {
        let mut all_coords = Vec::new();
        for factor in &self.factors {
            match factor {
                ProductPointFactor::Real(v) => all_coords.extend_from_slice(v),
                ProductPointFactor::LogPositive(v) => {
                    for &x in v {
                        if x <= 0.0 || !x.is_finite() {
                            return Err(MantraError::Validation(format!(
                                "positive factor value {x} is non-positive"
                            )));
                        }
                        all_coords.push(math::ln(x));
                    }
                }
                ProductPointFactor::Bounded(_) => {
                    // For bounded factor without stored bounds in the point, coordinates
                    // are handled via from_coordinates/to_coordinates paired with factor spec.
                    return Err(MantraError::Validation(
                        "bounded factor coordinates require manifold factor specification".into(),
                    ));
                }
                ProductPointFactor::OrderedSimplex(pt) => {
                    all_coords.extend(pt.coordinates()?);
                }
                ProductPointFactor::ProbabilitySimplex(pt) => {
                    all_coords.extend(pt.coordinates()?);
                }
                ProductPointFactor::SpdCholesky(pt) => {
                    all_coords.extend(pt.coordinates()?);
                }
                ProductPointFactor::WindowedSequence(pt) => {
                    all_coords.extend(pt.coordinates()?);
                }
            }
        }
        Ok(all_coords)
    }

    /// Flattens the point into unconstrained coordinates with respect to a manifold definition.
    pub fn to_coordinates(&self, manifold: &ProductManifold) -> Result<Vec<f64>> {
        if self.factors.len() != manifold.factors.len() {
            return Err(MantraError::Validation(format!(
                "factor count mismatch: point has {}, manifold has {}",
                self.factors.len(),
                manifold.factors.len()
            )));
        }

        let mut all_coords = Vec::with_capacity(manifold.total_coordinate_dimension());
        for (pt_factor, mf_factor) in self.factors.iter().zip(&manifold.factors) {
            match (pt_factor, mf_factor) {
                (ProductPointFactor::Real(v), ManifoldFactor::Real { dimension }) => {
                    if v.len() != *dimension {
                        return Err(MantraError::Validation(
                            "dimension mismatch in Real factor".into(),
                        ));
                    }
                    all_coords.extend_from_slice(v);
                }
                (ProductPointFactor::LogPositive(v), ManifoldFactor::LogPositive { dimension }) => {
                    if v.len() != *dimension {
                        return Err(MantraError::Validation(
                            "dimension mismatch in LogPositive factor".into(),
                        ));
                    }
                    for &x in v {
                        if x <= 0.0 || !x.is_finite() {
                            return Err(MantraError::Validation(
                                "positive factor value is non-positive".into(),
                            ));
                        }
                        all_coords.push(math::ln(x));
                    }
                }
                (ProductPointFactor::Bounded(v), ManifoldFactor::Bounded { bounds }) => {
                    if v.len() != bounds.len() {
                        return Err(MantraError::Validation(
                            "dimension mismatch in Bounded factor".into(),
                        ));
                    }
                    for (&val, &(l, u)) in v.iter().zip(bounds) {
                        if val <= l || val >= u {
                            return Err(MantraError::Validation(format!(
                                "bounded value {val} outside ({l}, {u})"
                            )));
                        }
                        all_coords.push(math::ln((val - l) / (u - val)));
                    }
                }
                (ProductPointFactor::OrderedSimplex(pt), ManifoldFactor::OrderedSimplex { .. }) => {
                    all_coords.extend(pt.coordinates()?);
                }
                (
                    ProductPointFactor::ProbabilitySimplex(pt),
                    ManifoldFactor::ProbabilitySimplex { .. },
                ) => {
                    all_coords.extend(pt.coordinates()?);
                }
                (ProductPointFactor::SpdCholesky(pt), ManifoldFactor::SpdCholesky { .. }) => {
                    all_coords.extend(pt.coordinates()?);
                }
                (
                    ProductPointFactor::WindowedSequence(pt),
                    ManifoldFactor::WindowedSequence { .. },
                ) => {
                    all_coords.extend(pt.coordinates()?);
                }
                _ => return Err(MantraError::Validation("factor type mismatch".into())),
            }
        }

        Ok(all_coords)
    }

    /// Reconstructs a `ProductPoint` from unconstrained coordinates and manifold definition.
    pub fn from_coordinates(manifold: &ProductManifold, coordinates: &[f64]) -> Result<Self> {
        let expected_dim = manifold.total_coordinate_dimension();
        if coordinates.len() != expected_dim {
            return Err(MantraError::Validation(format!(
                "coordinate dimension mismatch: expected {expected_dim}, got {}",
                coordinates.len()
            )));
        }

        let mut factors = Vec::with_capacity(manifold.factors.len());
        let mut cursor = 0;

        for mf_factor in &manifold.factors {
            let dim = mf_factor.coordinate_dimension();
            let slice = &coordinates[cursor..cursor + dim];
            cursor += dim;

            let pt_factor = match mf_factor {
                ManifoldFactor::Real { .. } => ProductPointFactor::Real(slice.to_vec()),
                ManifoldFactor::LogPositive { .. } => {
                    ProductPointFactor::LogPositive(slice.iter().map(|&c| math::exp(c)).collect())
                }
                ManifoldFactor::Bounded { bounds } => {
                    let mut vals = Vec::with_capacity(bounds.len());
                    for (&c, &(l, u)) in slice.iter().zip(bounds) {
                        let s = if c >= 0.0 {
                            1.0 / (1.0 + math::exp(-c))
                        } else {
                            let e = math::exp(c);
                            e / (1.0 + e)
                        };
                        let eps = f64::EPSILON * (u - l);
                        let val = (l + (u - l) * s).clamp(l + eps, u - eps);
                        vals.push(val);
                    }
                    ProductPointFactor::Bounded(vals)
                }
                ManifoldFactor::OrderedSimplex { max_time, count } => {
                    let pt = OrderedSimplexPoint::from_coordinates(*count, *max_time, slice)?;
                    ProductPointFactor::OrderedSimplex(pt)
                }
                ManifoldFactor::ProbabilitySimplex { count } => {
                    let pt = ProbabilitySimplexPoint::from_coordinates(*count, slice)?;
                    ProductPointFactor::ProbabilitySimplex(pt)
                }
                ManifoldFactor::SpdCholesky { dimension } => {
                    let pt = SpdPoint::from_coordinates(*dimension, slice)?;
                    ProductPointFactor::SpdCholesky(pt)
                }
                ManifoldFactor::WindowedSequence { spec } => ProductPointFactor::WindowedSequence(
                    WindowedSequencePoint::from_coordinates(spec, slice)?,
                ),
            };
            factors.push(pt_factor);
        }

        Ok(Self { factors })
    }

    /// Computes concatenated natural-scale parameter values and the block-diagonal
    /// coordinate Jacobian matrix $J = \frac{\partial \theta_{nat}}{\partial \Xi}$
    /// of size $(N_{nat} \times N_{coord})$.
    pub fn natural_and_coordinate_jacobian(
        &self,
        manifold: &ProductManifold,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        let n_nat = manifold.total_natural_dimension();
        let n_coord = manifold.total_coordinate_dimension();

        let mut natural_values = Vec::with_capacity(n_nat);
        let mut jacobian = vec![vec![0.0; n_coord]; n_nat];

        let mut row_offset = 0;
        let mut col_offset = 0;

        for (pt_factor, mf_factor) in self.factors.iter().zip(&manifold.factors) {
            match (pt_factor, mf_factor) {
                (ProductPointFactor::Real(v), ManifoldFactor::Real { dimension }) => {
                    for (i, &val) in v.iter().enumerate() {
                        natural_values.push(val);
                        jacobian[row_offset + i][col_offset + i] = 1.0;
                    }
                    row_offset += dimension;
                    col_offset += dimension;
                }
                (ProductPointFactor::LogPositive(v), ManifoldFactor::LogPositive { dimension }) => {
                    let diag = log_positive_coordinate_jacobian(v);
                    for (i, &val) in v.iter().enumerate() {
                        natural_values.push(val);
                        jacobian[row_offset + i][col_offset + i] = diag[i];
                    }
                    row_offset += dimension;
                    col_offset += dimension;
                }
                (ProductPointFactor::Bounded(v), ManifoldFactor::Bounded { bounds }) => {
                    let diag = bounded_coordinate_jacobian(v, bounds)?;
                    for (i, &val) in v.iter().enumerate() {
                        natural_values.push(val);
                        jacobian[row_offset + i][col_offset + i] = diag[i];
                    }
                    row_offset += bounds.len();
                    col_offset += bounds.len();
                }
                (
                    ProductPointFactor::OrderedSimplex(pt),
                    ManifoldFactor::OrderedSimplex { count, .. },
                ) => {
                    let block = pt.coordinate_jacobian()?;
                    for (i, &t) in pt.times.iter().enumerate() {
                        natural_values.push(t);
                        for j in 0..*count {
                            jacobian[row_offset + i][col_offset + j] = block[i][j];
                        }
                    }
                    row_offset += count;
                    col_offset += count;
                }
                (
                    ProductPointFactor::ProbabilitySimplex(pt),
                    ManifoldFactor::ProbabilitySimplex { count },
                ) => {
                    let block = pt.coordinate_jacobian()?;
                    let m = count - 1;
                    for (i, &p) in pt.probabilities.iter().enumerate() {
                        natural_values.push(p);
                        for j in 0..m {
                            jacobian[row_offset + i][col_offset + j] = block[i][j];
                        }
                    }
                    row_offset += count;
                    col_offset += m;
                }
                (
                    ProductPointFactor::SpdCholesky(pt),
                    ManifoldFactor::SpdCholesky { dimension },
                ) => {
                    let (vals, block) = pt.natural_lower_triangle_and_coordinate_jacobian()?;
                    let coord_dim = dimension * (dimension + 1) / 2;
                    for (i, &val) in vals.iter().enumerate() {
                        natural_values.push(val);
                        for j in 0..coord_dim {
                            jacobian[row_offset + i][col_offset + j] = block[i][j];
                        }
                    }
                    row_offset += coord_dim;
                    col_offset += coord_dim;
                }
                (
                    ProductPointFactor::WindowedSequence(pt),
                    ManifoldFactor::WindowedSequence { spec },
                ) => {
                    let block = pt.coordinate_jacobian()?;
                    let count = spec.count();
                    for (i, &t) in pt.times.iter().enumerate() {
                        natural_values.push(t);
                        for j in 0..count {
                            jacobian[row_offset + i][col_offset + j] = block[i][j];
                        }
                    }
                    row_offset += count;
                    col_offset += count;
                }
                _ => return Err(MantraError::Validation("factor type mismatch".into())),
            }
        }

        Ok((natural_values, jacobian))
    }

    /// Retracts the product point along an unconstrained tangent vector:
    /// $R_p(v, step) = \text{from\_coordinates}(\Xi + step \cdot v)$.
    pub fn retract(&self, manifold: &ProductManifold, tangent: &[f64], step: f64) -> Result<Self> {
        let coords = self.to_coordinates(manifold)?;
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
        Self::from_coordinates(manifold, &updated)
    }

    /// Evaluates aggregate boundary diagnostics across all factors of the product manifold.
    pub fn boundary_diagnostics(
        &self,
        manifold: &ProductManifold,
        labels: Option<&[String]>,
    ) -> Result<BoundaryDiagnostics> {
        let mut factor_statuses = Vec::with_capacity(self.factors.len());

        for (idx, (pt_factor, mf_factor)) in self.factors.iter().zip(&manifold.factors).enumerate()
        {
            let label = labels
                .and_then(|l| l.get(idx))
                .cloned()
                .unwrap_or_else(|| format!("factor_{idx}"));

            let status = match (pt_factor, mf_factor) {
                (ProductPointFactor::Real(_), ManifoldFactor::Real { .. }) => {
                    FactorBoundaryStatus::new(label, "real", f64::INFINITY, 1.0, None)
                }
                (ProductPointFactor::LogPositive(v), ManifoldFactor::LogPositive { .. }) => {
                    let min_val = v.iter().copied().fold(f64::INFINITY, f64::min);
                    let margin = (min_val / (min_val + 1.0)).clamp(0.0, 1.0);
                    FactorBoundaryStatus::new(
                        label,
                        "log_positive",
                        min_val,
                        margin,
                        Some(&format!("min positive value = {min_val:.2e}")),
                    )
                }
                (ProductPointFactor::Bounded(v), ManifoldFactor::Bounded { bounds }) => {
                    let mut min_dist = f64::INFINITY;
                    let mut min_margin = 1.0_f64;
                    for (&val, &(l, u)) in v.iter().zip(bounds) {
                        let span = u - l;
                        let d_l = val - l;
                        let d_u = u - val;
                        let d = d_l.min(d_u);
                        if d < min_dist {
                            min_dist = d;
                        }
                        let m = (2.0 * d / span).clamp(0.0, 1.0);
                        if m < min_margin {
                            min_margin = m;
                        }
                    }
                    FactorBoundaryStatus::new(
                        label,
                        "bounded",
                        min_dist,
                        min_margin,
                        Some(&format!("min bound distance = {min_dist:.2e}")),
                    )
                }
                (ProductPointFactor::OrderedSimplex(pt), ManifoldFactor::OrderedSimplex { .. }) => {
                    let min_inc = pt.min_increment();
                    let margin = pt.boundary_margin();
                    FactorBoundaryStatus::new(
                        label,
                        "ordered_simplex",
                        min_inc,
                        margin,
                        Some(&format!(
                            "min increment = {min_inc:.2e}, margin = {margin:.4}"
                        )),
                    )
                }
                (
                    ProductPointFactor::ProbabilitySimplex(pt),
                    ManifoldFactor::ProbabilitySimplex { .. },
                ) => {
                    let min_p = pt.min_probability();
                    let margin = pt.boundary_margin();
                    FactorBoundaryStatus::new(
                        label,
                        "probability_simplex",
                        min_p,
                        margin,
                        Some(&format!(
                            "min probability = {min_p:.2e}, margin = {margin:.4}"
                        )),
                    )
                }
                (ProductPointFactor::SpdCholesky(pt), ManifoldFactor::SpdCholesky { .. }) => {
                    let evals = symmetric_eigenvalues(&pt.matrix)?;
                    let min_ev = evals.iter().copied().fold(f64::INFINITY, f64::min);
                    let max_ev = evals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let cond_margin = if max_ev > 0.0 && min_ev > 0.0 {
                        (min_ev / max_ev).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    FactorBoundaryStatus::new(
                        label,
                        "spd_cholesky",
                        min_ev,
                        cond_margin,
                        Some(&format!(
                            "min_eval = {min_ev:.2e}, max_eval = {max_ev:.2e}, ratio = {cond_margin:.2e}"
                        )),
                    )
                }
                (
                    ProductPointFactor::WindowedSequence(pt),
                    ManifoldFactor::WindowedSequence { .. },
                ) => {
                    let slack = pt.min_slack();
                    let kink = pt.kink_margin();
                    FactorBoundaryStatus::new(
                        label,
                        "windowed_sequence",
                        slack,
                        slack.clamp(0.0, 1.0),
                        Some(&format!(
                            "min slack = {slack:.2e}, kink margin = {kink:.2e}"
                        )),
                    )
                }
                _ => return Err(MantraError::Validation("factor type mismatch".into())),
            };
            factor_statuses.push(status);
        }

        Ok(BoundaryDiagnostics::new(factor_statuses))
    }
}
