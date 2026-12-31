//! Design criteria on a declared information matrix (issue #49): the chart they are stated in, the
//! parameters they are about (full, a principal block, or the Schur complement over the nuisance
//! parameters), the singularity policy, and the D-, A- and c-criteria with their exact gradients
//! in the information matrix.
//!
//! Every criterion is a utility to maximize. With `R` the reduced information,
//!
//! ```text
//! D:  ln det R                 dPhi/dR = R^-1
//! A:  -tr(W R^-1)              dPhi/dR = R^-1 W R^-1
//! c:  -c^T R^-1 c              dPhi/dR = R^-1 c c^T R^-1
//! ```
//!
//! and the gradient is carried back through the reduction (for the Schur complement
//! `R = G_II - G_IN G_NN^-1 G_NI`, `dPhi/dG = [[P, -P B], [-B^T P, B^T P B]]`, `B = G_IN G_NN^-1`)
//! and through the chart (`G_natural = J^-T G J^-1`). The derivative of the design in time is then
//! `tr(dPhi/dG dG/dt)`, with `dG/dt` the information operator's own.

use mantra_manifolds::CovarianceChart;
use mantra_model::{
    find_coordinate, labels_of, ChartBlock, ChartCoordinate, ChartLaw, CoordinateTarget,
    ExecutableModelPlan, ParameterDomain,
};
use mantra_types::{math, MantraError, Result};
use nalgebra::{DMatrix, DVector};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::request::{
    BaseCriterionSpec, ContrastSpec, CriterionChart, EstimandSpec, LabelledMatrix,
    ParameterTreatment, SingularityPolicy,
};

pub(crate) type Matrix = Vec<Vec<f64>>;

/// The map of a sandwich criterion's gradient back to `(dPhi/dS, dPhi/dH)`.
pub(crate) type SandwichBack = Box<dyn Fn(&[Vec<f64>]) -> (Matrix, Matrix)>;

fn dm(m: &[Vec<f64>]) -> DMatrix<f64> {
    let n = m.len();
    DMatrix::from_fn(n, n, |i, j| m[i][j])
}

fn vm(m: &DMatrix<f64>) -> Matrix {
    (0..m.nrows())
        .map(|i| (0..m.ncols()).map(|j| m[(i, j)]).collect())
        .collect()
}

/// The natural quantities an operator with `d` coordinates is about, in its order, each with its
/// value on `plan`: the free fixed effects and residual parameters themselves, and the covariance
/// cell of each Omega coordinate's row and column. An operator on the fixed effects alone has the
/// first of them only.
pub(crate) fn natural_point(
    plan: &ExecutableModelPlan,
    d: usize,
) -> Result<Vec<(ChartCoordinate, f64)>> {
    let coordinate = |target, label| ChartCoordinate {
        target,
        law: ChartLaw::Domain(ParameterDomain::Real),
        label,
    };
    let values: std::collections::BTreeMap<String, f64> =
        plan.fixed_parameter_values().into_iter().collect();
    let mut out = Vec::with_capacity(d);
    let fixed = plan.free_fixed_parameter_ids();
    let residual = if d > fixed.len() {
        plan.free_residual_parameter_ids()
    } else {
        Vec::new()
    };
    for id in fixed.iter().chain(&residual) {
        let declared = plan.model.parameters.iter().find(|p| p.id == *id);
        let value = values
            .get(&id.0)
            .copied()
            .or(declared.map(|p| p.value))
            .ok_or_else(|| MantraError::Numerical(format!("no compiled parameter {}", id.0)))?;
        let target = CoordinateTarget::Parameter { id: id.clone() };
        out.push((coordinate(target, id.0.clone()), value));
    }
    if d > fixed.len() {
        let free = plan.omega_free_indices();
        for (a, b) in plan.omega_free_coordinate_entries() {
            let (row, column) = (free[a], free[b]);
            let (first, second) = (&plan.eta_ids[row], &plan.eta_ids[column]);
            out.push((
                coordinate(
                    CoordinateTarget::Covariance {
                        effects: [first.clone(), second.clone()],
                    },
                    format!("omega[{},{}]", first.0, second.0),
                ),
                plan.omega[row][column],
            ));
        }
    }
    if out.len() != d {
        return Err(MantraError::Numerical(format!(
            "the natural chart has {} coordinates, the operator {d}",
            out.len()
        )));
    }
    Ok(out)
}

/// The coordinates a request's treatment, weights and contrasts name: the operator's own, or in
/// the natural chart the quantities they stand for.
pub(crate) fn criterion_coordinates(
    chart: CriterionChart,
    plan: &ExecutableModelPlan,
    operator: &[ChartCoordinate],
) -> Result<Vec<ChartCoordinate>> {
    Ok(match chart {
        CriterionChart::Operator => operator.to_vec(),
        CriterionChart::Natural => natural_point(plan, operator.len())?
            .into_iter()
            .map(|(coordinate, _)| coordinate)
            .collect(),
    })
}

/// The natural-chart labels and the Jacobian `J = d natural / d operator coordinate` on `plan`, for
/// an operator whose coordinates are `labels` (the population closures' layout, or the free fixed
/// effects alone).
pub(crate) fn natural_chart(
    plan: &ExecutableModelPlan,
    labels: &[String],
) -> Result<(Vec<String>, Matrix)> {
    let d = labels.len();
    let point = natural_point(plan, d)?;
    let mut jacobian = vec![vec![0.0; d]; d];
    let fixed = plan.free_fixed_parameter_ids().len();
    for (at, coordinate) in plan
        .chart_coordinates(&[ChartBlock::Fixed])
        .iter()
        .enumerate()
    {
        if let ChartLaw::Domain(domain) = coordinate.law {
            jacobian[at][at] = domain.coordinate_derivatives(point[at].1).0;
        }
    }
    if d > fixed {
        let chart = plan.residual_chart_derivatives();
        let residual = plan.free_residual_indices();
        for (c, &index) in residual.iter().enumerate() {
            jacobian[fixed + c][fixed + c] = chart[index].0;
        }
        let at = fixed + residual.len();
        let entries = plan.omega_free_coordinate_entries();
        let (_, omega_jacobian) = plan
            .free_omega_chart_point()?
            .natural_lower_triangle_and_coordinate_jacobian()?;
        for (row, (a, b)) in entries.iter().enumerate() {
            let cell = a * (a + 1) / 2 + b;
            for col in 0..entries.len() {
                jacobian[at + row][at + col] = omega_jacobian[cell][col];
            }
        }
    }
    let coordinates: Vec<ChartCoordinate> = point.into_iter().map(|(c, _)| c).collect();
    Ok((labels_of(&coordinates), jacobian))
}

/// The information in the criterion chart, and the map back of a gradient.
pub(crate) struct ChartedInformation {
    pub labels: Vec<String>,
    pub matrix: Matrix,
    /// `J^-1` (identity in the operator chart).
    inverse_jacobian: Option<DMatrix<f64>>,
}

impl ChartedInformation {
    pub fn new(
        matrix: &[Vec<f64>],
        operator_labels: &[String],
        chart: CriterionChart,
        natural: Option<&(Vec<String>, Matrix)>,
    ) -> Result<Self> {
        match chart {
            CriterionChart::Operator => Ok(Self {
                labels: operator_labels.to_vec(),
                matrix: matrix.to_vec(),
                inverse_jacobian: None,
            }),
            CriterionChart::Natural => {
                let (labels, jacobian) = natural
                    .ok_or_else(|| MantraError::Numerical("no natural chart was built".into()))?;
                let inverse = dm(jacobian).try_inverse().ok_or_else(|| {
                    MantraError::Numerical(
                        "the natural chart's Jacobian is singular at this point".into(),
                    )
                })?;
                let g = inverse.transpose() * dm(matrix) * &inverse;
                Ok(Self {
                    labels: labels.clone(),
                    matrix: vm(&g),
                    inverse_jacobian: Some(inverse),
                })
            }
        }
    }

    /// `dPhi / dG` in the operator chart from `dPhi / dG_chart`.
    pub fn back(&self, gradient: &[Vec<f64>]) -> Matrix {
        match &self.inverse_jacobian {
            None => gradient.to_vec(),
            Some(inverse) => vm(&(inverse * dm(gradient) * inverse.transpose())),
        }
    }
}

/// The parameter treatment resolved against the chart's coordinates.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Treatment {
    pub kind: TreatmentKind,
    pub interest: Vec<usize>,
    pub nuisance: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TreatmentKind {
    Full,
    PrincipalBlock,
    SchurComplement,
}

impl Treatment {
    pub fn resolve(spec: &ParameterTreatment, coordinates: &[ChartCoordinate]) -> Result<Self> {
        let index = |targets: &[CoordinateTarget]| -> Result<Vec<usize>> {
            let mut out = Vec::with_capacity(targets.len());
            for target in targets {
                let i = find_coordinate("parameters.treatment", coordinates, None, target)?;
                if out.contains(&i) {
                    return Err(MantraError::Validation(format!(
                        "parameters.treatment: {target} is repeated"
                    )));
                }
                out.push(i);
            }
            if out.is_empty() {
                return Err(MantraError::Validation(
                    "a reduced treatment needs at least one parameter of interest".into(),
                ));
            }
            Ok(out)
        };
        let (kind, interest) = match spec {
            ParameterTreatment::Full => (TreatmentKind::Full, (0..coordinates.len()).collect()),
            ParameterTreatment::PrincipalBlock { interest } => {
                (TreatmentKind::PrincipalBlock, index(interest)?)
            }
            ParameterTreatment::SchurComplement { interest } => {
                (TreatmentKind::SchurComplement, index(interest)?)
            }
        };
        let nuisance = (0..coordinates.len())
            .filter(|i| !interest.contains(i))
            .collect();
        Ok(Self {
            kind,
            interest,
            nuisance,
        })
    }

    fn block(g: &DMatrix<f64>, rows: &[usize], cols: &[usize]) -> DMatrix<f64> {
        DMatrix::from_fn(rows.len(), cols.len(), |i, j| g[(rows[i], cols[j])])
    }

    /// The reduced information and the map of its gradient back to `G`'s.
    fn reduce(
        &self,
        g: &DMatrix<f64>,
    ) -> std::result::Result<(DMatrix<f64>, Option<DMatrix<f64>>), String> {
        match self.kind {
            TreatmentKind::Full | TreatmentKind::PrincipalBlock => {
                Ok((Self::block(g, &self.interest, &self.interest), None))
            }
            TreatmentKind::SchurComplement => {
                if self.nuisance.is_empty() {
                    return Ok((Self::block(g, &self.interest, &self.interest), None));
                }
                let full: Vec<Vec<f64>> = (0..g.nrows())
                    .map(|i| (0..g.ncols()).map(|j| g[(i, j)]).collect())
                    .collect();
                let reduced = mantra_information::efficient_information::efficient_information(
                    &full,
                    &self.interest,
                )
                .map_err(|_| {
                    "the nuisance block G_NN is not positive definite, so the Schur complement \
                         is not defined"
                        .to_string()
                })?;
                debug_assert_eq!(reduced.nuisance, self.nuisance);
                let k = self.interest.len();
                let schur = DMatrix::from_fn(k, k, |i, j| reduced.schur[i][j]);
                // B = G_IN G_NN^-1.
                let b = DMatrix::from_fn(k, self.nuisance.len(), |i, j| reduced.projection[i][j]);
                Ok((schur, Some(b)))
            }
        }
    }

    fn embed(&self, d: usize, psi: &DMatrix<f64>, b: Option<&DMatrix<f64>>) -> DMatrix<f64> {
        let mut out = DMatrix::zeros(d, d);
        for (i, &a) in self.interest.iter().enumerate() {
            for (j, &c) in self.interest.iter().enumerate() {
                out[(a, c)] = psi[(i, j)];
            }
        }
        if let Some(b) = b {
            let pb = -(psi * b);
            let bpb = b.transpose() * psi * b;
            for (i, &a) in self.interest.iter().enumerate() {
                for (j, &n) in self.nuisance.iter().enumerate() {
                    out[(a, n)] = pb[(i, j)];
                    out[(n, a)] = pb[(i, j)];
                }
            }
            for (i, &n) in self.nuisance.iter().enumerate() {
                for (j, &m) in self.nuisance.iter().enumerate() {
                    out[(n, m)] = bpb[(i, j)];
                }
            }
        }
        out
    }
}

/// A base criterion resolved against the parameters of interest.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Base {
    D,
    A(DMatrix<f64>),
    C(DVector<f64>),
}

impl Base {
    pub fn name(&self) -> &'static str {
        match self {
            Self::D => "d_optimality",
            Self::A(_) => "a_optimality",
            Self::C(_) => "c_optimality",
        }
    }

    pub fn formula(&self) -> &'static str {
        match self {
            Self::D => "Phi = ln det R",
            Self::A(_) => "Phi = -tr(W R^-1)",
            Self::C(_) => "Phi = -c^T R^-1 c",
        }
    }
}

/// The c of an estimand, in the criterion chart, with what it is.
pub(crate) struct ResolvedContrast {
    pub values: Vec<f64>,
    pub provenance: String,
}

/// The place of `target` among the parameters of interest.
pub(crate) fn of_interest(
    reader: &str,
    reduced: &[ChartCoordinate],
    target: &CoordinateTarget,
) -> Result<usize> {
    let place = reduced.iter().position(|c| c.is_named_by(target));
    if place.is_none() && !matches!(target, CoordinateTarget::Label(_)) {
        let about: Vec<String> = reduced.iter().map(ChartCoordinate::describe).collect();
        return Err(MantraError::Validation(format!(
            "{reader}: {target} is not a parameter of interest; the criterion is about {}",
            about.join(", ")
        )));
    }
    place.map_or_else(|| find_coordinate(reader, reduced, None, target), Ok)
}

/// The place of each target among the parameters of interest, each at most once.
fn places(
    reader: &str,
    targets: &[CoordinateTarget],
    reduced: &[ChartCoordinate],
) -> Result<Vec<usize>> {
    let mut out = Vec::with_capacity(targets.len());
    for target in targets {
        let i = of_interest(reader, reduced, target)?;
        if out.contains(&i) {
            return Err(MantraError::Validation(format!(
                "{reader}: {target} is repeated"
            )));
        }
        out.push(i);
    }
    Ok(out)
}

fn reorder_matrix(spec: &LabelledMatrix, reduced: &[ChartCoordinate]) -> Result<DMatrix<f64>> {
    let k = reduced.len();
    if spec.values.len() != spec.targets.len()
        || spec.values.iter().any(|r| r.len() != spec.targets.len())
    {
        return Err(MantraError::Validation(
            "the weight matrix is not square in its targets".into(),
        ));
    }
    let mut out = DMatrix::zeros(k, k);
    let place = places("the weight matrix", &spec.targets, reduced)?;
    for (row, &i) in spec.values.iter().zip(&place) {
        for (value, &j) in row.iter().zip(&place) {
            out[(i, j)] = *value;
        }
    }
    if (0..k).any(|i| {
        (0..k).any(|j| (out[(i, j)] - out[(j, i)]).abs() > 1e-12 * (1.0 + out[(i, j)].abs()))
    }) || out.iter().any(|v| !v.is_finite())
    {
        return Err(MantraError::Validation(
            "the weight matrix must be finite and symmetric".into(),
        ));
    }
    let eigen = mantra_engine::dense::eigenvalues(&out)?;
    let scale = eigen.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if eigen.iter().any(|&v| v < -1e-12 * scale.max(1e-300)) {
        return Err(MantraError::Validation(
            "the weight matrix must be positive semidefinite".into(),
        ));
    }
    if scale == 0.0 {
        return Err(MantraError::Validation("the weight matrix is zero".into()));
    }
    Ok(out)
}

impl Base {
    pub fn resolve(
        spec: &BaseCriterionSpec,
        reduced: &[ChartCoordinate],
        estimand: &dyn Fn(&EstimandSpec) -> Result<ResolvedContrast>,
    ) -> Result<(Self, Option<String>)> {
        Ok(match spec {
            BaseCriterionSpec::D => (Self::D, None),
            BaseCriterionSpec::A { weight } => (Self::A(reorder_matrix(weight, reduced)?), None),
            BaseCriterionSpec::C { contrast } => {
                let (values, place, provenance) = match contrast {
                    ContrastSpec::Explicit { targets, values } => (
                        values.clone(),
                        places("the contrast", targets, reduced)?,
                        "explicit contrast".to_string(),
                    ),
                    ContrastSpec::Estimand { estimand: e } => {
                        let resolved = estimand(e)?;
                        (
                            resolved.values,
                            (0..reduced.len()).collect(),
                            resolved.provenance,
                        )
                    }
                };
                if values.len() != place.len() {
                    return Err(MantraError::Validation(
                        "the contrast's targets and values differ in length".into(),
                    ));
                }
                let mut c = DVector::zeros(reduced.len());
                for (&i, v) in place.iter().zip(&values) {
                    c[i] = *v;
                }
                if c.iter().any(|v| !v.is_finite()) || c.norm() == 0.0 {
                    return Err(MantraError::Validation(
                        "the contrast must be finite and nonzero".into(),
                    ));
                }
                (Self::C(c), Some(provenance))
            }
        })
    }
}

/// A criterion's value at one information matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CriterionAtInformation {
    pub value: f64,
    /// The reduced information's numerical rank (its dimension unless a pseudo-inverse dropped
    /// directions).
    pub rank: usize,
    pub reduced_labels: Vec<String>,
    pub reduced: Matrix,
    /// `sqrt(diag(R^-1))` (or of the pseudo-inverse): the design-predicted standard errors of the
    /// parameters of interest in the criterion chart.
    pub predicted_se: Vec<f64>,
    /// The regularization or generalized inverse applied, named; absent when none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regularization: Option<String>,
}

/// A criterion's value and its gradient in the operator-chart information.
#[derive(Debug, Clone)]
pub(crate) struct Evaluated {
    pub report: CriterionAtInformation,
    pub gradient: Matrix,
}

/// Evaluates `base` under `treatment` and `policy` on `information` (already in the criterion
/// chart). `Err` carries why the design is not evaluable.
pub(crate) fn evaluate(
    charted: &ChartedInformation,
    treatment: &Treatment,
    base: &Base,
    policy: &SingularityPolicy,
) -> std::result::Result<Evaluated, String> {
    let d = charted.matrix.len();
    let mut g = dm(&charted.matrix);
    g = 0.5 * (&g + g.transpose());
    if g.iter().any(|v| !v.is_finite()) {
        return Err("the information matrix is not finite".into());
    }
    let mut regularization = None;
    if let SingularityPolicy::Ridge { ridge } = policy {
        for i in 0..d {
            g[(i, i)] += ridge;
        }
        regularization = Some(format!("ridge {ridge:e} added to every diagonal entry"));
    }
    let (r, b) = treatment.reduce(&g)?;
    let k = r.nrows();
    let reduced_labels: Vec<String> = treatment
        .interest
        .iter()
        .map(|&i| charted.labels[i].clone())
        .collect();
    let eigen = mantra_engine::dense::eigen(&r).map_err(|e| e.to_string())?;
    let (lo, hi) = (eigen.values[eigen.values.len() - 1], eigen.values[0]);
    // The (generalized) inverse and log-determinant.
    let (inverse, log_det, rank) = match policy {
        SingularityPolicy::PseudoInverse { rank_tolerance } => {
            if hi.is_nan() || hi <= 0.0 {
                return Err("the reduced information has no positive eigenvalue".into());
            }
            let mut inverse = DMatrix::zeros(k, k);
            let mut log_det = 0.0;
            let mut rank = 0;
            for (i, &lambda) in eigen.values.iter().enumerate() {
                if lambda > rank_tolerance * hi {
                    let v = DVector::from_column_slice(&eigen.vectors[i]);
                    inverse += (1.0 / lambda) * &v * v.transpose();
                    log_det += math::ln(lambda);
                    rank += 1;
                }
            }
            regularization = Some(format!(
                "Moore-Penrose pseudo-inverse and pseudo-determinant over the {rank} of {k} \
                 eigenvalues above {rank_tolerance:e} times the largest"
            ));
            (inverse, log_det, rank)
        }
        SingularityPolicy::NonEvaluable {
            reciprocal_condition_floor,
        } => {
            if !(lo > 0.0 && lo / hi >= *reciprocal_condition_floor) {
                return Err(format!(
                    "the reduced information is numerically rank deficient: lambda_min/lambda_max = \
                     {:e} < floor {reciprocal_condition_floor:e}",
                    lo / hi
                ));
            }
            let chol = mantra_engine::dense::Factor::of(&r)
                .ok_or("the reduced information is not positive definite")?;
            (chol.inverse(), chol.log_determinant(), k)
        }
        SingularityPolicy::Ridge { .. } => {
            let chol = mantra_engine::dense::Factor::of(&r)
                .ok_or("the reduced information is not positive definite even with its ridge")?;
            (chol.inverse(), chol.log_determinant(), k)
        }
    };
    let (value, psi) = match base {
        Base::D => (log_det, inverse.clone()),
        Base::A(w) => {
            let wi = w * &inverse;
            (-wi.trace(), &inverse * w * &inverse)
        }
        Base::C(c) => {
            if let SingularityPolicy::PseudoInverse { .. } = policy {
                // c must lie in the range of R.
                let projected = &r * (&inverse * c);
                if (&projected - c).norm() > 1e-8 * c.norm() {
                    return Err("the contrast is not estimable: it is not in the range of the reduced information".into());
                }
            }
            let ic = &inverse * c;
            (-(c.dot(&ic)), &ic * ic.transpose())
        }
    };
    let gradient_chart = treatment.embed(d, &psi, b.as_ref());
    let predicted_se = (0..k).map(|i| inverse[(i, i)].max(0.0).sqrt()).collect();
    Ok(Evaluated {
        report: CriterionAtInformation {
            value,
            rank,
            reduced_labels,
            reduced: vm(&r),
            predicted_se,
            regularization,
        },
        gradient: charted.back(&vm(&gradient_chart)),
    })
}

/// The information a Laplace sandwich criterion reads, `H S^-1 H` (the inverse of the sandwich
/// covariance `H^-1 S H^-1`), and the map of its gradient `A` back to `(dPhi/dS, dPhi/dH)`:
/// `dPhi/dS = -S^-1 H A H S^-1`, `dPhi/dH = S^-1 H A + A H S^-1`.
pub(crate) fn sandwich_information(
    score: &[Vec<f64>],
    hessian: &[Vec<f64>],
) -> std::result::Result<(Matrix, SandwichBack), String> {
    let s = dm(score);
    let h = dm(hessian);
    let s_inverse = mantra_engine::dense::Factor::of(&s)
        .ok_or("the score outer product is not positive definite, so the sandwich is not defined")?
        .inverse();
    let info = &h * &s_inverse * &h;
    let info = 0.5 * (&info + info.transpose());
    let back = move |a: &[Vec<f64>]| {
        let a = dm(a);
        let shs = &s_inverse * &h;
        let d_s = -(&shs * &a * shs.transpose());
        let d_h = &shs * &a + &a * shs.transpose();
        (vm(&d_s), vm(&d_h))
    };
    Ok((vm(&info), Box::new(back)))
}

/// `ln Eff` of a component relative to its reference value, and the factor its gradient is
/// scaled by (`d ln Eff = factor * dPhi`): `(Phi - ref) / k` for D, `ln(-ref) - ln(-Phi)` for A
/// and c (both negative utilities).
pub(crate) fn log_efficiency(base: &Base, value: f64, reference: f64, k: usize) -> (f64, f64) {
    match base {
        Base::D => ((value - reference) / k as f64, 1.0 / k as f64),
        Base::A(_) | Base::C(_) => (math::ln(-reference) - math::ln(-value), -1.0 / value),
    }
}

/// `tr(A B)` for symmetric `B`.
pub(crate) fn trace_product(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    let mut total = 0.0;
    for (ra, rb) in a.iter().zip(b) {
        for (x, y) in ra.iter().zip(rb) {
            total += x * y;
        }
    }
    total
}
