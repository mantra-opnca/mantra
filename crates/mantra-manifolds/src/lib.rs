//! Riemannian product-manifold charts, sampling-time simplices, and vector transport.

use mantra_types::math;
pub mod boundary;
pub mod cholesky_pattern;
pub mod connection;
pub mod covariance_chart;
pub mod curvature;
/// The one production symmetric eigensolver, owned by `mantra-model` beside `cholesky` (issue #348)
/// so that every crate above it reads the same one.
pub mod eigen {
    pub use mantra_model::eigen::*;
}
pub mod factor_jets;
pub mod operator;
pub mod ordered_simplex;
pub mod probability_simplex;
pub mod product;
pub mod second_order_path;
pub mod tangent_geodesic;
pub mod transport;

pub use boundary::{BoundaryDiagnostics, BoundaryThreatLevel, FactorBoundaryStatus};
pub use cholesky_pattern::{CholeskyPattern, HeldCell, HeldKind};
pub use connection::{
    exponential_map, finite_difference_metric_jet, levi_civita_connection, GeodesicConfig,
    GeodesicResult, LeviCivitaConnection, MetricJet, MetricTensor,
};
pub use covariance_chart::CovarianceChart;
pub use curvature::{
    curvature_at, integrate_geodesic, sectional_curvature, CurvatureAtPoint, GeodesicPath,
    GeodesicTermination, PathSample, SectionalCurvature,
};
pub use eigen::{symmetric_eigen, symmetric_eigenvalues, EigenSystem};
pub use factor_jets::FactorJets;
pub use operator::MatrixFreeOperator;
pub use ordered_simplex::OrderedSimplexPoint;
pub mod windowed_sequence;
pub use probability_simplex::ProbabilitySimplexPoint;
pub use product::{ManifoldFactor, ProductManifold, ProductPoint, ProductPointFactor};
pub use second_order_path::{
    integrate_second_order_path, SecondOrderPath, SecondOrderPathConfig, SecondOrderTermination,
};
pub use tangent_geodesic::{geodesic_forcing, GeodesicForcing, TangentRows};
pub use transport::{
    isometric_vector_transport, riemannian_inner_product, transport_coordinate_tangent,
};
pub use windowed_sequence::{WindowedSequencePoint, WindowedSequenceSpec};

use std::sync::Arc;

use mantra_model::cholesky;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// A symmetric positive definite matrix with its lower Cholesky factor: a point of the
/// log-Cholesky chart.
///
/// The factor is held, not recomputed (issue #278). A point made from a matrix carries the factor
/// of that matrix; a point made from a factor ([`Self::from_lower`]) carries that factor, and its
/// matrix is the product. The chart's coordinates and their derivatives are read from the factor,
/// so a point reads back the coordinates it was made from.
///
/// A point may carry a [`CholeskyPattern`] (issue #34): a block-diagonal covariance whose
/// cross-group entries are structural zeros. Its coordinates are then the free ones only, and the
/// Jacobians have a column for each free coordinate; their rows still follow the whole lower
/// triangle of the matrix, whose structural rows are zero. The pattern belongs to the chart, not to
/// the matrix, so the wire form does not carry it: whoever reads a point back attaches it again.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(try_from = "SpdPointDocument", into = "SpdPointDocument")]
#[schemars(with = "SpdPointDocument")]
pub struct SpdPoint {
    matrix: Vec<Vec<f64>>,
    lower: Vec<Vec<f64>>,
    /// `None` for the dense chart; never a dense pattern, so a dense point is one thing.
    pattern: Option<Arc<CholeskyPattern>>,
}

/// The wire form of an [`SpdPoint`]: the matrix alone.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(rename = "SpdPoint")]
struct SpdPointDocument {
    matrix: Vec<Vec<f64>>,
}

impl TryFrom<SpdPointDocument> for SpdPoint {
    type Error = MantraError;
    fn try_from(document: SpdPointDocument) -> Result<Self> {
        Self::new(document.matrix)
    }
}

impl From<SpdPoint> for SpdPointDocument {
    fn from(point: SpdPoint) -> Self {
        Self {
            matrix: point.matrix,
        }
    }
}

impl SpdPoint {
    pub fn new(matrix: Vec<Vec<f64>>) -> Result<Self> {
        let lower = cholesky(&matrix)?;
        Ok(Self {
            matrix,
            lower,
            pattern: None,
        })
    }

    /// The point whose lower Cholesky factor is `lower`, checked as a factor
    /// (`mantra_model::validate_covariance_factor`): its matrix is the product, which is not
    /// factored again.
    pub fn from_lower(lower: Vec<Vec<f64>>) -> Result<Self> {
        mantra_model::validate_covariance_factor(&lower, lower.len(), false)?;
        Ok(Self {
            matrix: mantra_model::covariance_from_lower(&lower),
            lower,
            pattern: None,
        })
    }

    /// The point `matrix` with the factor `lower` that is carried for it: a plan's covariance
    /// and the factor the plan holds for that covariance (`ExecutableModelPlan::omega_lower` and
    /// its siblings), which is the factor of the matrix where the matrix is all that was declared
    /// and the declared factor otherwise. `lower` is checked as a factor; that it is this
    /// matrix's is the caller's statement.
    pub fn from_matrix_and_lower(matrix: Vec<Vec<f64>>, lower: Vec<Vec<f64>>) -> Result<Self> {
        if matrix.len() != lower.len() || matrix.iter().any(|row| row.len() != lower.len()) {
            return Err(MantraError::Validation(
                "SPD matrix and factor dimensions differ".into(),
            ));
        }
        // A block with every effect held (issue #325) has no free sub-block: the point of zero
        // dimension, with no coordinate.
        if lower.is_empty() {
            return Ok(Self {
                matrix,
                lower,
                pattern: None,
            });
        }
        mantra_model::validate_covariance_factor(&lower, lower.len(), false)?;
        Ok(Self {
            matrix,
            lower,
            pattern: None,
        })
    }

    /// This point on the chart of `pattern`: an error unless the factor and the matrix are exactly
    /// zero in every structural cell. A dense pattern leaves the point dense.
    ///
    /// A pattern that holds cells (issue #209) also needs the point to be on the slice: the matrix
    /// and the product of the factor both hold each cell's value to the covariance-cell
    /// tolerance, and the matrix is then made to carry the declared number to the bit.
    pub fn with_pattern(mut self, pattern: Arc<CholeskyPattern>) -> Result<Self> {
        pattern.check_structural_zeros(&self.lower, "Cholesky factor")?;
        pattern.check_structural_zeros(&self.matrix, "covariance")?;
        if pattern.has_held_cells() {
            let product = mantra_model::covariance_from_lower(&self.lower);
            for cell in pattern.held_cells() {
                let (vi, vj) = (self.matrix[cell.i][cell.i], self.matrix[cell.j][cell.j]);
                if cell.kind == HeldKind::Correlation {
                    // A held correlation (issue #325) is the cosine of two rows of the factor: the
                    // matrix's own ratio and the product's must hold it to rounding, and no cell of
                    // the matrix is overwritten, its covariance following the variances.
                    for (what, matrix) in
                        [("covariance", &self.matrix), ("factor product", &product)]
                    {
                        let rho = matrix[cell.i][cell.j]
                            / (matrix[cell.i][cell.i] * matrix[cell.j][cell.j]).sqrt();
                        if (rho - cell.value).abs() > 1e-12 {
                            return Err(MantraError::Validation(format!(
                                "the {what} correlation ({}, {}) is {rho}, but the chart holds it at {}",
                                cell.i, cell.j, cell.value
                            )));
                        }
                    }
                    continue;
                }
                for (what, value) in [
                    ("covariance", self.matrix[cell.i][cell.j]),
                    ("factor product", product[cell.i][cell.j]),
                ] {
                    if !mantra_model::covariance_cells_agree(value, cell.value, vi, vj) {
                        return Err(MantraError::Validation(format!(
                            "the {what} entry ({}, {}) is {value}, but the chart holds it at {}",
                            cell.i, cell.j, cell.value
                        )));
                    }
                }
                self.matrix[cell.i][cell.j] = cell.value;
                self.matrix[cell.j][cell.i] = cell.value;
            }
        }
        self.pattern = (!pattern.is_dense()).then_some(pattern);
        Ok(self)
    }

    /// The point whose free log-Cholesky coordinates under `pattern` are `coordinates`: the
    /// inverse of `coordinates()` on a point carrying `pattern`.
    pub fn from_pattern_coordinates(
        pattern: &Arc<CholeskyPattern>,
        coordinates: &[f64],
    ) -> Result<Self> {
        let dense = pattern.scatter(coordinates)?;
        let dimension = pattern.dimension();
        let mut lower = vec![vec![0.0; dimension]; dimension];
        for &(i, j) in pattern.entries() {
            let position = i * (i + 1) / 2 + j;
            lower[i][j] = if i == j {
                math::exp(dense[position])
            } else {
                dense[position]
            };
        }
        // A held cell's entry is solved from the entries before it (issue #209).
        for cell in pattern.held_cells() {
            lower[cell.i][cell.j] = CholeskyPattern::solve_held_entry(cell, &lower);
        }
        Self::from_lower(lower)?.with_pattern(Arc::clone(pattern))
    }

    /// The structure this point's chart carries; `None` for the dense chart.
    pub fn pattern(&self) -> Option<&Arc<CholeskyPattern>> {
        self.pattern.as_ref()
    }

    /// The number of log-Cholesky coordinates of this point's chart.
    pub fn coordinate_count(&self) -> usize {
        let dimension = self.matrix.len();
        self.pattern
            .as_ref()
            .map_or(dimension * (dimension + 1) / 2, |pattern| {
                pattern.coordinate_count()
            })
    }

    fn restrict_columns(&self, rows: Vec<Vec<f64>>) -> Result<Vec<Vec<f64>>> {
        match &self.pattern {
            None => Ok(rows),
            Some(pattern) => rows.iter().map(|row| pattern.restrict(row)).collect(),
        }
    }

    pub fn matrix(&self) -> &Vec<Vec<f64>> {
        &self.matrix
    }

    pub fn into_matrix(self) -> Vec<Vec<f64>> {
        self.matrix
    }

    /// The lower Cholesky factor this point carries.
    pub fn lower(&self) -> &Vec<Vec<f64>> {
        &self.lower
    }

    /// The smallest pivot of the factor as a fraction of the variance it is the pivot of,
    /// `min_i L_ii^2 / sum_k L_ik^2`: the share of an effect's variance that the effects before
    /// it leave unexplained, read from the factor itself (issue #278). It is what
    /// `mantra_model::cholesky` tests on the matrix, where it can be read no further down than
    /// rounding; here it is exact however small.
    pub fn min_pivot_fraction(&self) -> f64 {
        mantra_model::min_pivot_fraction_of_factor(&self.lower)
    }

    /// Log-Cholesky coordinates: diagonal entries are logged; strict lower entries are direct.
    /// Under a pattern, the free entries only.
    pub fn coordinates(&self) -> Result<Vec<f64>> {
        let lower = &self.lower;
        let mut coordinates = Vec::new();
        for (i, row) in lower.iter().enumerate() {
            for (j, value) in row.iter().enumerate().take(i + 1) {
                coordinates.push(if i == j { math::ln(*value) } else { *value });
            }
        }
        match &self.pattern {
            None => Ok(coordinates),
            Some(pattern) => pattern.restrict(&coordinates),
        }
    }

    pub fn from_coordinates(dimension: usize, coordinates: &[f64]) -> Result<Self> {
        if coordinates.len() != dimension * (dimension + 1) / 2 {
            return Err(MantraError::Validation(
                "SPD coordinate dimension mismatch".into(),
            ));
        }
        let mut lower = vec![vec![0.0; dimension]; dimension];
        let mut cursor = 0;
        for (i, row) in lower.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate().take(i + 1) {
                *value = if i == j {
                    math::exp(coordinates[cursor])
                } else {
                    coordinates[cursor]
                };
                cursor += 1;
            }
        }
        // The point is its factor (issue #278). Its matrix is the product; factoring that again
        // to "check" it refused a point of the chart whose pivot the product had lost, and gave
        // every other point a factor that was not the one its coordinates say.
        Self::from_lower(lower)
    }

    /// Natural-scale lower triangle of the SPD matrix and its Jacobian with respect to the
    /// point's row-major log-Cholesky coordinates.
    ///
    /// Rows follow the lower triangle of `matrix` (`(0,0), (1,0), (1,1), ...`); columns follow
    /// [`Self::coordinates`] in the same order. For `Omega = L L^T`, a coordinate attached to
    /// `L[i,j]` has derivative multiplier `L[i,i]` when `i == j` (because that coordinate is
    /// logarithmic) and `1` otherwise.
    pub fn natural_lower_triangle_and_coordinate_jacobian(
        &self,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        if let Some(pattern) = self.pattern.as_ref().filter(|p| p.has_held_cells()) {
            return self.held_natural_jacobian(pattern);
        }
        let dimension = self.matrix.len();
        let lower = &self.lower;
        let coordinate_count = dimension * (dimension + 1) / 2;
        let mut coordinate_entries = Vec::with_capacity(coordinate_count);
        for i in 0..dimension {
            for j in 0..=i {
                coordinate_entries.push((i, j));
            }
        }

        let mut values = Vec::with_capacity(coordinate_count);
        let mut jacobian = Vec::with_capacity(coordinate_count);
        for a in 0..dimension {
            for b in 0..=a {
                values.push(self.matrix[a][b]);
                let mut row = vec![0.0; coordinate_count];
                for (column, &(i, j)) in coordinate_entries.iter().enumerate() {
                    let multiplier = if i == j { lower[i][i] } else { 1.0 };
                    let left = if a == i { lower[b][j] } else { 0.0 };
                    let right = if b == i { lower[a][j] } else { 0.0 };
                    row[column] = multiplier * (left + right);
                }
                jacobian.push(row);
            }
        }
        Ok((values, self.restrict_columns(jacobian)?))
    }

    /// Second derivative of each natural-scale lower-triangle entry `Omega[a][b]` with respect to
    /// two log-Cholesky coordinates — extends `natural_lower_triangle_and_coordinate_jacobian`'s
    /// first derivative one order further. Needed to exactly chain-rule a *Hessian* (not just a
    /// gradient) through the log-Cholesky reparametrization: `H_theta = J^T H_natural J +
    /// sum_row (df/d(natural_row)) * (this row's coordinate Hessian)`, the standard second-order
    /// chain rule under a nonlinear change of coordinates. Used by issue #25's exact population-
    /// level Omega curvature.
    ///
    /// Returns `(values, hessians)`: `values` matches
    /// `natural_lower_triangle_and_coordinate_jacobian`'s row order (`(0,0), (1,0), (1,1), ...`);
    /// `hessians[row]` is the `coordinate_count x coordinate_count` matrix
    /// `d²(values[row])/d(theta_c)/d(theta_e)` in the same column order as
    /// [`Self::coordinates`].
    #[allow(clippy::type_complexity)]
    pub fn natural_lower_triangle_second_coordinate_derivatives(
        &self,
    ) -> Result<(Vec<f64>, Vec<Vec<Vec<f64>>>)> {
        if let Some(pattern) = self.pattern.as_ref().filter(|p| p.has_held_cells()) {
            return self.held_natural_hessians(pattern);
        }
        let dimension = self.matrix.len();
        let lower = &self.lower;
        let mut coordinate_entries = Vec::new();
        for i in 0..dimension {
            for j in 0..=i {
                coordinate_entries.push((i, j));
            }
        }
        let coordinate_count = coordinate_entries.len();

        let mut values = Vec::with_capacity(coordinate_count);
        let mut hessians = Vec::with_capacity(coordinate_count);
        for a in 0..dimension {
            for b in 0..=a {
                values.push(self.matrix[a][b]);
                let mut hessian = vec![vec![0.0; coordinate_count]; coordinate_count];
                for (c, &(i, j)) in coordinate_entries.iter().enumerate() {
                    // d(Omega[a][b])/d(theta_ij), reused from the first-derivative formula.
                    let multiplier_ij = if i == j { lower[i][i] } else { 1.0 };
                    for (e, &(k, l)) in coordinate_entries.iter().enumerate() {
                        let multiplier_kl = if k == l { lower[k][k] } else { 1.0 };
                        // d(multiplier_ij)/d(theta_kl): nonzero only when theta_ij is a diagonal
                        // (logarithmic) coordinate and theta_kl is that exact same coordinate —
                        // d(L[i][i])/d(theta_ii) = L[i][i].
                        let d_multiplier_ij = if i == j && k == i && l == i {
                            lower[i][i]
                        } else {
                            0.0
                        };
                        // d(L[b][j])/d(theta_kl) (resp. d(L[a][j])/d(theta_kl)) is nonzero only
                        // when theta_kl is exactly that entry's own coordinate.
                        let d_l_bj = if b == k && j == l { multiplier_kl } else { 0.0 };
                        let d_l_aj = if a == k && j == l { multiplier_kl } else { 0.0 };
                        hessian[c][e] = d_multiplier_ij
                            * ((if a == i { lower[b][j] } else { 0.0 })
                                + (if b == i { lower[a][j] } else { 0.0 }))
                            + multiplier_ij
                                * ((if a == i { d_l_bj } else { 0.0 })
                                    + (if b == i { d_l_aj } else { 0.0 }));
                    }
                }
                hessians.push(match &self.pattern {
                    None => hessian,
                    Some(pattern) => self.restrict_columns(pattern.restrict(&hessian)?)?,
                });
            }
        }
        Ok((values, hessians))
    }

    /// The factor entries' values and derivatives over this point's free coordinates (issue
    /// #209), for a chart that holds cells; `None` for any other chart, whose coordinates each
    /// write one entry.
    pub fn factor_jets(&self, second: bool) -> Result<Option<FactorJets>> {
        match self
            .pattern
            .as_ref()
            .filter(|pattern| pattern.has_held_cells())
        {
            None => Ok(None),
            Some(pattern) => pattern.factor_jets(&self.coordinates()?, second).map(Some),
        }
    }

    /// The natural lower triangle and its coordinate Jacobian on a chart that holds cells: the
    /// covariance's derivative through every factor entry's own derivative, a held cell's row
    /// exactly zero (its value is the declared number, whatever the coordinates).
    fn held_natural_jacobian(
        &self,
        pattern: &CholeskyPattern,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        let jets = pattern.factor_jets(&self.coordinates()?, false)?;
        let dimension = self.matrix.len();
        let mut values = Vec::new();
        let mut jacobian = Vec::new();
        for a in 0..dimension {
            for b in 0..=a {
                values.push(self.matrix[a][b]);
                jacobian.push(
                    if pattern
                        .held_cell(a, b)
                        .is_some_and(|c| c.kind == HeldKind::Covariance)
                    {
                        vec![0.0; pattern.coordinate_count()]
                    } else {
                        jets.covariance_gradient(&self.lower, a, b)
                    },
                );
            }
        }
        Ok((values, jacobian))
    }

    #[allow(clippy::type_complexity)]
    fn held_natural_hessians(
        &self,
        pattern: &CholeskyPattern,
    ) -> Result<(Vec<f64>, Vec<Vec<Vec<f64>>>)> {
        let jets = pattern.factor_jets(&self.coordinates()?, true)?;
        let dimension = self.matrix.len();
        let count = pattern.coordinate_count();
        let mut values = Vec::new();
        let mut hessians = Vec::new();
        for a in 0..dimension {
            for b in 0..=a {
                values.push(self.matrix[a][b]);
                hessians.push(
                    if pattern
                        .held_cell(a, b)
                        .is_some_and(|c| c.kind == HeldKind::Covariance)
                    {
                        vec![vec![0.0; count]; count]
                    } else {
                        jets.covariance_hessian(&self.lower, a, b)
                    },
                );
            }
        }
        Ok((values, hessians))
    }

    pub fn retract_coordinates(&self, tangent: &[f64], step: f64) -> Result<Self> {
        let current = self.coordinates()?;
        if current.len() != tangent.len() || !step.is_finite() {
            return Err(MantraError::Validation("invalid SPD tangent step".into()));
        }
        let updated: Vec<f64> = current
            .iter()
            .zip(tangent)
            .map(|(x, v)| x + step * v)
            .collect();
        match &self.pattern {
            None => Self::from_coordinates(self.matrix.len(), &updated),
            Some(pattern) => Self::from_pattern_coordinates(pattern, &updated),
        }
    }
}

/// Jacobian of the log-positive chart (`parameter = exp(log_coordinate)`) for a vector of
/// independent positive scalars, e.g. fixed effects or residual-error parameters: since
/// `d(exp(theta))/d(theta) = exp(theta) = parameter`, the Jacobian is diagonal with each entry
/// equal to that parameter's own natural-scale value. Makes explicit, and gives a single reusable
/// definition for, an identity `differentiated_individual_values` (mantra-model) already bakes
/// into its dual-number seeding and `expected_information_residual_log_positive_decomposition`
/// (mantra-information) currently leaves implicit inside a finite-difference stencil.
pub fn log_positive_coordinate_jacobian(values: &[f64]) -> Vec<f64> {
    values.to_vec()
}

pub fn log_retract(point: &[f64], tangent: &[f64], step: f64) -> Result<Vec<f64>> {
    if point.len() != tangent.len() || point.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return Err(MantraError::Validation(
            "invalid positive-manifold point or tangent".into(),
        ));
    }
    Ok(point
        .iter()
        .zip(tangent)
        .map(|(x, v)| math::exp(math::mul_add(math::ln(*x), 1.0, step * v)))
        .collect())
}

/// Jacobian of the scaled-logit chart (`parameter = lower + (upper - lower) / (1 + exp(-theta))`)
/// for a vector of independent bounded scalars: diagonal entries are
/// `(parameter - lower) * (upper - parameter) / (upper - lower)`.
pub fn bounded_coordinate_jacobian(values: &[f64], bounds: &[(f64, f64)]) -> Result<Vec<f64>> {
    if values.len() != bounds.len() {
        return Err(MantraError::Validation(
            "bounded coordinate dimension mismatch".into(),
        ));
    }
    let mut jac = Vec::with_capacity(values.len());
    for (&val, &(lower, upper)) in values.iter().zip(bounds) {
        if !lower.is_finite() || !upper.is_finite() || lower >= upper {
            return Err(MantraError::Validation(
                "invalid bounds for bounded coordinate".into(),
            ));
        }
        if val <= lower || val >= upper {
            return Err(MantraError::Validation(format!(
                "value {val} outside open bounds ({lower}, {upper})"
            )));
        }
        jac.push((val - lower) * (upper - val) / (upper - lower));
    }
    Ok(jac)
}

/// Retracts along a tangent vector in unconstrained coordinate space for bounded parameters.
pub fn bounded_retract(
    point: &[f64],
    bounds: &[(f64, f64)],
    tangent: &[f64],
    step: f64,
) -> Result<Vec<f64>> {
    if point.len() != bounds.len() || point.len() != tangent.len() || !step.is_finite() {
        return Err(MantraError::Validation(
            "invalid bounded point, bounds, or tangent".into(),
        ));
    }
    let mut updated = Vec::with_capacity(point.len());
    for ((&val, &(lower, upper)), &v) in point.iter().zip(bounds).zip(tangent) {
        if !lower.is_finite() || !upper.is_finite() || lower >= upper {
            return Err(MantraError::Validation("invalid bounds".into()));
        }
        if val <= lower || val >= upper {
            return Err(MantraError::Validation(format!(
                "point value {val} outside open bounds ({lower}, {upper})"
            )));
        }
        let coord = math::ln((val - lower) / (upper - val));
        let next_coord = coord + step * v;
        let s = if next_coord >= 0.0 {
            1.0 / (1.0 + math::exp(-next_coord))
        } else {
            let e = math::exp(next_coord);
            e / (1.0 + e)
        };
        let eps = f64::EPSILON * (upper - lower);
        let next_val = (lower + (upper - lower) * s).clamp(lower + eps, upper - eps);
        updated.push(next_val);
    }
    Ok(updated)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_reference::finite_difference_log_cholesky_omega_jacobian;

    #[test]
    fn bounded_coordinate_jacobian_and_retraction_remain_strictly_interior() {
        let bounds = [(0.0, 1.0), (10.0, 50.0)];
        let point = [0.5, 20.0];
        let jac = bounded_coordinate_jacobian(&point, &bounds).unwrap();
        assert!((jac[0] - 0.25).abs() < 1e-12);
        assert!((jac[1] - 7.5).abs() < 1e-12);

        let tangent = [100.0, -100.0];
        let retracted = bounded_retract(&point, &bounds, &tangent, 10.0).unwrap();
        assert!(retracted[0] > 0.0 && retracted[0] < 1.0);
        assert!(retracted[1] > 10.0 && retracted[1] < 50.0);
    }
    #[test]
    fn spd_coordinate_round_trip_and_retraction_remain_positive() {
        let point = SpdPoint::new(vec![vec![0.2, 0.05], vec![0.05, 0.3]]).unwrap();
        let coordinates = point.coordinates().unwrap();
        let rebuilt = SpdPoint::from_coordinates(2, &coordinates).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!((point.matrix[i][j] - rebuilt.matrix[i][j]).abs() < 1e-12);
            }
        }
        assert!(point.retract_coordinates(&[0.1, -0.2, 0.1], 10.0).is_ok());
    }

    #[test]
    fn log_cholesky_to_natural_omega_jacobian_matches_formula_and_independent_oracle() {
        // L = [[a, 0], [b, c]], so lower(Omega) = [a^2, ab, b^2 + c^2].
        let (a, b, c) = (0.4_f64, -0.12_f64, 0.7_f64);
        let coordinates = vec![math::ln(a), b, math::ln(c)];
        let point = SpdPoint::from_coordinates(2, &coordinates).unwrap();
        let (values, jacobian) = point
            .natural_lower_triangle_and_coordinate_jacobian()
            .unwrap();
        assert_eq!(values.len(), 3);
        for (actual, expected) in values.iter().zip([a * a, a * b, b * b + c * c]) {
            assert!((actual - expected).abs() < 1e-13);
        }
        let expected = [
            [2.0 * a * a, 0.0, 0.0],
            [a * b, a, 0.0],
            [0.0, 2.0 * b, 2.0 * c * c],
        ];
        for (row, expected_row) in jacobian.iter().zip(expected) {
            for (actual, expected) in row.iter().zip(expected_row) {
                assert!((actual - expected).abs() < 1e-13);
            }
        }

        // This independently finite-differenced oracle exercises a dense 3x3 factor so a
        // plausible implementation that only transforms diagonal variances cannot pass.
        for dense_coordinates in [
            vec![
                math::ln(0.2_f64),
                0.07,
                math::ln(0.8_f64),
                -0.03,
                0.11,
                math::ln(1.4_f64),
            ],
            vec![
                math::ln(0.02_f64),
                -0.4,
                math::ln(2.0_f64),
                0.15,
                -1.2,
                math::ln(5.0_f64),
            ],
        ] {
            let dense = SpdPoint::from_coordinates(3, &dense_coordinates).unwrap();
            let (_, production) = dense
                .natural_lower_triangle_and_coordinate_jacobian()
                .unwrap();
            let reference =
                finite_difference_log_cholesky_omega_jacobian(3, &dense_coordinates, 1e-6).unwrap();
            for (production_row, reference_row) in production.iter().zip(reference) {
                for (actual, expected) in production_row.iter().zip(reference_row) {
                    let tolerance = 2e-8 * expected.abs().max(1.0);
                    assert!(
                        (actual - expected).abs() < tolerance,
                        "{actual} != {expected}"
                    );
                }
            }
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn natural_lower_triangle_second_coordinate_derivatives_is_symmetric_and_matches_finite_differences(
    ) {
        let dimension = 3;
        let coordinates = vec![
            math::ln(0.2_f64),
            0.07,
            math::ln(0.8_f64),
            -0.03,
            0.11,
            math::ln(1.4_f64),
        ];
        let point = SpdPoint::from_coordinates(dimension, &coordinates).unwrap();
        let (values, hessians) = point
            .natural_lower_triangle_second_coordinate_derivatives()
            .unwrap();
        let mut rows = Vec::new();
        for a in 0..dimension {
            for b in 0..=a {
                rows.push((a, b));
            }
        }
        assert_eq!(rows.len(), values.len());
        let n = coordinates.len();

        let entry_value = |row: usize, coords: &[f64]| -> f64 {
            let (a, b) = rows[row];
            SpdPoint::from_coordinates(dimension, coords)
                .unwrap()
                .matrix[a][b]
        };

        for (row, hessian) in hessians.iter().enumerate() {
            // Symmetry (Clairaut) is a strong independent check on the derivation itself.
            for c in 0..n {
                for e in 0..n {
                    assert!(
                        (hessian[c][e] - hessian[e][c]).abs() < 1e-10,
                        "row {row}: hessian[{c}][{e}]={} != hessian[{e}][{c}]={}",
                        hessian[c][e],
                        hessian[e][c]
                    );
                }
            }
            for c in 0..n {
                let h = 1e-4;
                let mut plus = coordinates.clone();
                let mut minus = coordinates.clone();
                plus[c] += h;
                minus[c] -= h;
                let fd = (entry_value(row, &plus) - 2.0 * entry_value(row, &coordinates)
                    + entry_value(row, &minus))
                    / (h * h);
                assert!(
                    (hessian[c][c] - fd).abs() < 1e-3 * fd.abs().max(1.0),
                    "row {row} diag[{c}]: analytic={}, fd={fd}",
                    hessian[c][c]
                );
                for e in 0..c {
                    let he = 1e-4;
                    let mut pp = coordinates.clone();
                    let mut pm = coordinates.clone();
                    let mut mp = coordinates.clone();
                    let mut mm = coordinates.clone();
                    pp[c] += h;
                    pp[e] += he;
                    pm[c] += h;
                    pm[e] -= he;
                    mp[c] -= h;
                    mp[e] += he;
                    mm[c] -= h;
                    mm[e] -= he;
                    let fd_mixed =
                        (entry_value(row, &pp) - entry_value(row, &pm) - entry_value(row, &mp)
                            + entry_value(row, &mm))
                            / (4.0 * h * he);
                    assert!(
                        (hessian[c][e] - fd_mixed).abs() < 1e-3 * fd_mixed.abs().max(1.0),
                        "row {row} mixed[{c}][{e}]: analytic={}, fd={fd_mixed}",
                        hessian[c][e]
                    );
                }
            }
        }
    }

    #[test]
    fn log_positive_coordinate_jacobian_matches_finite_differences() {
        let values = vec![0.3_f64, 1.7, 0.05];
        let log_coordinates: Vec<f64> = values.iter().map(|v| math::ln(*v)).collect();
        let jacobian = log_positive_coordinate_jacobian(&values);
        assert_eq!(jacobian, values);
        for i in 0..values.len() {
            let h = 1e-6;
            let mut plus = log_coordinates.clone();
            let mut minus = log_coordinates.clone();
            plus[i] += h;
            minus[i] -= h;
            let fd = (math::exp(plus[i]) - math::exp(minus[i])) / (2.0 * h);
            assert!((jacobian[i] - fd).abs() < 1e-6, "index {i}");
        }
    }

    #[test]
    fn ordered_simplex_round_trips_and_preserves_interior_under_extreme_steps() {
        let times = vec![0.5, 2.0, 4.0, 8.0];
        let max_time = 12.0;
        let pt = OrderedSimplexPoint::new(times.clone(), max_time).unwrap();
        assert_eq!(pt.dimension(), 4);

        let coords = pt.coordinates().unwrap();
        assert_eq!(coords.len(), 4);

        let rebuilt = OrderedSimplexPoint::from_coordinates(4, max_time, &coords).unwrap();
        for (actual, expected) in rebuilt.times.iter().zip(&times) {
            assert!((actual - expected).abs() < 1e-12);
        }

        // Retract with massive tangent steps (+/- 1000)
        let large_tangent = vec![1000.0, -500.0, 200.0, -100.0];
        let step = 10.0;
        let retracted = pt.retract(&large_tangent, step).unwrap();
        assert_eq!(retracted.times.len(), 4);
        assert!(retracted.times[0] > 0.0);
        for i in 0..3 {
            assert!(retracted.times[i] < retracted.times[i + 1]);
        }
        assert!(retracted.times[3] < max_time);

        // Retract negative extreme
        let retracted_neg = pt.retract(&large_tangent, -10.0).unwrap();
        assert!(retracted_neg.times[0] > 0.0);
        assert!(retracted_neg.times[3] < max_time);
    }

    #[test]
    fn ordered_simplex_jacobian_and_hessian_match_independent_reference_oracle() {
        use mantra_reference::{
            reference_ordered_simplex_hessian_fd, reference_ordered_simplex_jacobian_fd,
        };

        let times = vec![1.0, 3.5, 7.0, 11.5];
        let max_time = 24.0;
        let pt = OrderedSimplexPoint::new(times, max_time).unwrap();
        let coords = pt.coordinates().unwrap();

        let prod_jac = pt.coordinate_jacobian().unwrap();
        let ref_jac = reference_ordered_simplex_jacobian_fd(4, max_time, &coords, 1e-6).unwrap();

        for i in 0..4 {
            for j in 0..4 {
                let diff = (prod_jac[i][j] - ref_jac[i][j]).abs();
                let tol = 1e-5 * ref_jac[i][j].abs().max(1.0);
                assert!(
                    diff < tol,
                    "Jacobian mismatch at ({i}, {j}): prod={}, ref={}",
                    prod_jac[i][j],
                    ref_jac[i][j]
                );
            }
        }

        let prod_hess = pt.second_coordinate_derivatives().unwrap();
        let ref_hess = reference_ordered_simplex_hessian_fd(4, max_time, &coords, 1e-4).unwrap();

        for row in 0..4 {
            for j in 0..4 {
                for l in 0..4 {
                    // Clairaut symmetry check
                    assert!(
                        (prod_hess[row][j][l] - prod_hess[row][l][j]).abs() < 1e-12,
                        "Hessian symmetry failed at row {row}, ({j}, {l})"
                    );

                    let diff = (prod_hess[row][j][l] - ref_hess[row][j][l]).abs();
                    let tol = 5e-3 * ref_hess[row][j][l].abs().max(1.0);
                    assert!(
                        diff < tol,
                        "Hessian mismatch at row {row}, ({j}, {l}): prod={}, ref={}",
                        prod_hess[row][j][l],
                        ref_hess[row][j][l]
                    );
                }
            }
        }
    }

    #[test]
    fn probability_simplex_round_trips_and_jacobian_matches_independent_oracle() {
        use mantra_reference::reference_probability_simplex_jacobian_fd;

        let probs = vec![0.2, 0.5, 0.3];
        let pt = ProbabilitySimplexPoint::new(probs.clone()).unwrap();
        assert_eq!(pt.count(), 3);
        assert_eq!(pt.coordinate_dimension(), 2);

        let coords = pt.coordinates().unwrap();
        let rebuilt = ProbabilitySimplexPoint::from_coordinates(3, &coords).unwrap();
        for (a, e) in rebuilt.probabilities.iter().zip(&probs) {
            assert!((a - e).abs() < 1e-12);
        }

        let prod_jac = pt.coordinate_jacobian().unwrap();
        let ref_jac = reference_probability_simplex_jacobian_fd(3, &coords, 1e-6).unwrap();

        for i in 0..3 {
            for j in 0..2 {
                let diff = (prod_jac[i][j] - ref_jac[i][j]).abs();
                let tol = 1e-5 * ref_jac[i][j].abs().max(1.0);
                assert!(
                    diff < tol,
                    "Probability Jacobian mismatch at ({i}, {j}): prod={}, ref={}",
                    prod_jac[i][j],
                    ref_jac[i][j]
                );
            }
        }

        // Extreme step retraction remains strictly interior
        let tangent = [100.0, -200.0];
        let retracted = pt.retract(&tangent, 10.0).unwrap();
        for &p in &retracted.probabilities {
            assert!(p > 0.0 && p < 1.0);
        }
        let sum: f64 = retracted.probabilities.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
    }

    #[test]
    fn product_manifold_composition_round_trips_and_evaluates_diagnostics() {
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

        assert_eq!(manifold.total_coordinate_dimension(), 12);
        assert_eq!(manifold.total_natural_dimension(), 13);

        let pt = ProductPoint {
            factors: vec![
                ProductPointFactor::LogPositive(vec![2.5, 0.8]),
                ProductPointFactor::Bounded(vec![0.4, 45.0]),
                ProductPointFactor::OrderedSimplex(
                    OrderedSimplexPoint::new(vec![1.0, 4.0, 12.0], 24.0).unwrap(),
                ),
                ProductPointFactor::ProbabilitySimplex(
                    ProbabilitySimplexPoint::new(vec![0.3, 0.5, 0.2]).unwrap(),
                ),
                ProductPointFactor::SpdCholesky(
                    SpdPoint::new(vec![vec![0.4, 0.1], vec![0.1, 0.5]]).unwrap(),
                ),
            ],
        };

        let coords = pt.to_coordinates(&manifold).unwrap();
        assert_eq!(coords.len(), 12);

        let rebuilt = ProductPoint::from_coordinates(&manifold, &coords).unwrap();
        let (nat_orig, jac) = pt.natural_and_coordinate_jacobian(&manifold).unwrap();
        let (nat_rebuilt, _) = rebuilt.natural_and_coordinate_jacobian(&manifold).unwrap();

        assert_eq!(nat_orig.len(), 13);
        assert_eq!(jac.len(), 13);
        assert_eq!(jac[0].len(), 12);

        for (a, e) in nat_orig.iter().zip(&nat_rebuilt) {
            assert!((a - e).abs() < 1e-10);
        }

        // Retract product manifold
        let tangent = vec![0.1; 12];
        let retracted = pt.retract(&manifold, &tangent, 1.0).unwrap();
        assert_eq!(retracted.factors.len(), 5);

        // Boundary diagnostics
        let diag = pt.boundary_diagnostics(&manifold, None).unwrap();
        assert_eq!(diag.factors.len(), 5);
        assert!(diag.min_normalized_margin > 0.0);
        assert!(!diag.has_critical);
    }

    /// Issue #275: a 16x16 SPD factor is past what the old 100-rotation eigenvalue routine could
    /// diagonalize; it overstated the smallest eigenvalue and understated the largest, so the
    /// margin it reported was too wide. `a_ij = min(i, j)` has a closed-form spectrum.
    #[test]
    fn spd_factor_margin_is_exact_for_a_sixteen_dimensional_factor() {
        let n = 16;
        let matrix: Vec<Vec<f64>> = (1..=n)
            .map(|i| (1..=n).map(|j| i.min(j) as f64).collect())
            .collect();
        let eigenvalue = |k: usize| {
            let angle = (2 * k - 1) as f64 * std::f64::consts::PI / (4 * n + 2) as f64;
            1.0 / (4.0 * math::sin(angle).powi(2))
        };
        let (largest, smallest) = (eigenvalue(1), eigenvalue(n));

        let manifold = ProductManifold::new(vec![ManifoldFactor::SpdCholesky { dimension: n }]);
        let point = ProductPoint {
            factors: vec![ProductPointFactor::SpdCholesky(
                SpdPoint::new(matrix).unwrap(),
            )],
        };
        let diagnostics = point.boundary_diagnostics(&manifold, None).unwrap();
        let status = &diagnostics.factors[0];
        assert!(
            (status.min_distance / smallest - 1.0).abs() < 1e-10,
            "smallest eigenvalue {:e}, expected {smallest:e}",
            status.min_distance
        );
        assert!(
            (status.normalized_margin / (smallest / largest) - 1.0).abs() < 1e-10,
            "margin {:e}, expected {:e}",
            status.normalized_margin,
            smallest / largest
        );
        assert_eq!(status.threat_level, BoundaryThreatLevel::Warning);
    }

    #[test]
    fn vector_transport_preserves_inner_product() {
        let lower_x = vec![vec![2.0, 0.0], vec![0.5, 1.5]];
        let lower_y = vec![vec![1.2, 0.0], vec![-0.4, 1.8]];

        let u = vec![1.0, -2.0];
        let v = vec![0.5, 3.0];

        let tu = isometric_vector_transport(&lower_x, &lower_y, &u).unwrap();
        let tv = isometric_vector_transport(&lower_x, &lower_y, &v).unwrap();

        let inner_x = riemannian_inner_product(&lower_x, &u, &v).unwrap();
        let inner_y = riemannian_inner_product(&lower_y, &tu, &tv).unwrap();

        assert!(
            (inner_x - inner_y).abs() < 1e-14,
            "isometry error: inner_x={inner_x}, inner_y={inner_y}"
        );
    }

    /// A covariance with groups `{0,2}` and `{1,3}`: zero between groups, a full block within each.
    fn interleaved_block_diagonal_covariance() -> Vec<Vec<f64>> {
        vec![
            vec![0.30, 0.00, 0.07, 0.00],
            vec![0.00, 0.12, 0.00, -0.04],
            vec![0.07, 0.00, 0.25, 0.00],
            vec![0.00, -0.04, 0.00, 0.09],
        ]
    }

    fn interleaved_pattern() -> Arc<CholeskyPattern> {
        Arc::new(CholeskyPattern::block_diagonal(4, &[vec![0, 2], vec![1, 3]]).unwrap())
    }

    #[test]
    fn block_diagonal_covariance_factor_is_exactly_zero_between_groups() {
        // Interleaved and uneven groups: an argument that only holds for contiguous blocks fails.
        for (covariance, groups) in [
            (
                interleaved_block_diagonal_covariance(),
                vec![vec![0, 2], vec![1, 3]],
            ),
            (
                vec![
                    vec![0.40, 0.00, 0.00, 0.11],
                    vec![0.00, 0.20, 0.00, 0.00],
                    vec![0.00, 0.00, 0.05, 0.00],
                    vec![0.11, 0.00, 0.00, 0.33],
                ],
                vec![vec![0, 3], vec![1], vec![2]],
            ),
        ] {
            let pattern = Arc::new(CholeskyPattern::block_diagonal(4, &groups).unwrap());
            let point = SpdPoint::new(covariance).unwrap();
            for i in 0..4 {
                for j in 0..i {
                    if !pattern.contains(i, j) {
                        assert_eq!(point.lower()[i][j], 0.0, "L[{i}][{j}] is not exactly zero");
                    }
                }
            }
            let patterned = point.with_pattern(Arc::clone(&pattern)).unwrap();
            assert_eq!(patterned.coordinate_count(), pattern.coordinate_count());
        }
    }

    #[test]
    fn patterned_coordinates_round_trip_to_the_same_factor() {
        let pattern = interleaved_pattern();
        let point = SpdPoint::new(interleaved_block_diagonal_covariance())
            .unwrap()
            .with_pattern(Arc::clone(&pattern))
            .unwrap();
        let coordinates = point.coordinates().unwrap();
        assert_eq!(coordinates.len(), 6);
        let rebuilt = SpdPoint::from_pattern_coordinates(&pattern, &coordinates).unwrap();
        assert_eq!(rebuilt.coordinates().unwrap(), coordinates);
        for i in 0..4 {
            for j in 0..4 {
                assert!((rebuilt.lower()[i][j] - point.lower()[i][j]).abs() < 1e-15);
                assert!((rebuilt.matrix()[i][j] - point.matrix()[i][j]).abs() < 1e-15);
            }
        }
        assert_eq!(rebuilt.pattern(), Some(&pattern));
        let stepped = point
            .retract_coordinates(&[0.3, -0.2, 0.1, 0.05, -0.1, 0.2], 0.5)
            .unwrap();
        assert_eq!(stepped.pattern(), Some(&pattern));
        assert_eq!(stepped.matrix()[1][0], 0.0);
        assert_eq!(stepped.matrix()[3][2], 0.0);
    }

    #[test]
    fn patterned_jacobians_are_the_dense_ones_restricted_and_match_central_differences() {
        let pattern = interleaved_pattern();
        let dense = SpdPoint::new(interleaved_block_diagonal_covariance()).unwrap();
        let point = dense.clone().with_pattern(Arc::clone(&pattern)).unwrap();
        let (values, jacobian) = point
            .natural_lower_triangle_and_coordinate_jacobian()
            .unwrap();
        let (dense_values, dense_jacobian) = dense
            .natural_lower_triangle_and_coordinate_jacobian()
            .unwrap();
        assert_eq!(values, dense_values);
        assert_eq!(jacobian.len(), 10, "rows follow the whole lower triangle");
        for (row, dense_row) in jacobian.iter().zip(&dense_jacobian) {
            assert_eq!(row, &pattern.restrict(dense_row).unwrap());
        }
        let (_, hessians) = point
            .natural_lower_triangle_second_coordinate_derivatives()
            .unwrap();

        // Central differences of the patterned chart itself, the oracle for both orders.
        let coordinates = point.coordinates().unwrap();
        let h = 1e-5;
        let shifted = |c: usize, by: f64| {
            let mut moved = coordinates.clone();
            moved[c] += by;
            SpdPoint::from_pattern_coordinates(&pattern, &moved).unwrap()
        };
        for c in 0..coordinates.len() {
            let (plus, _) = shifted(c, h)
                .natural_lower_triangle_and_coordinate_jacobian()
                .unwrap();
            let (minus, _) = shifted(c, -h)
                .natural_lower_triangle_and_coordinate_jacobian()
                .unwrap();
            for row in 0..values.len() {
                let difference = (plus[row] - minus[row]) / (2.0 * h);
                assert!(
                    (jacobian[row][c] - difference).abs() < 1e-8,
                    "d(row {row})/d(coordinate {c}): {} vs {difference}",
                    jacobian[row][c]
                );
            }
            let (_, jacobian_plus) = shifted(c, h)
                .natural_lower_triangle_and_coordinate_jacobian()
                .unwrap();
            let (_, jacobian_minus) = shifted(c, -h)
                .natural_lower_triangle_and_coordinate_jacobian()
                .unwrap();
            for row in 0..values.len() {
                assert_eq!(hessians[row].len(), coordinates.len());
                for e in 0..coordinates.len() {
                    let difference = (jacobian_plus[row][e] - jacobian_minus[row][e]) / (2.0 * h);
                    assert!(
                        (hessians[row][e][c] - difference).abs() < 1e-8,
                        "d2(row {row})/d({e})d({c}): {} vs {difference}",
                        hessians[row][e][c]
                    );
                }
            }
        }
    }

    #[test]
    fn a_pattern_is_refused_where_the_factor_is_not_zero_and_a_dense_one_changes_nothing() {
        let correlated = SpdPoint::new(vec![
            vec![0.30, 0.02, 0.07, 0.00],
            vec![0.02, 0.12, 0.00, -0.04],
            vec![0.07, 0.00, 0.25, 0.00],
            vec![0.00, -0.04, 0.00, 0.09],
        ])
        .unwrap();
        assert!(correlated
            .clone()
            .with_pattern(interleaved_pattern())
            .is_err());

        let dense = correlated
            .clone()
            .with_pattern(Arc::new(CholeskyPattern::dense(4)))
            .unwrap();
        assert!(dense.pattern().is_none());
        assert_eq!(dense, correlated);
        assert_eq!(
            dense.coordinates().unwrap(),
            correlated.coordinates().unwrap()
        );
        assert_eq!(
            dense
                .natural_lower_triangle_and_coordinate_jacobian()
                .unwrap(),
            correlated
                .natural_lower_triangle_and_coordinate_jacobian()
                .unwrap()
        );
    }
}
