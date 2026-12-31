//! The conventional trust-region step (issue #413, `docs/conventional-trust-region.md`): a declared
//! alternative to `rtr`'s Riemannian step, for an `rtr` fit only, chosen by
//! [`crate::FitConfig::trust_region_step`]. `rtr`'s own step is the default and is not changed by
//! anything here.
//!
//! The step is Coleman and Li's interior trust region for a box of chart coordinates, as fides
//! 0.8.2 implements it (Fröhlich and Sorger, 2022): each coordinate scaled by its chart unit, the
//! box's affine scaling `v` and its Jacobian `dv` (Coleman and Li 1994, Definition 2), the model's
//! Hessian in the scaled coordinates augmented by `diag(|g| dv)`, the subproblem solved exactly on
//! a two-dimensional subspace, and a step that meets the box compared with the scaled-gradient
//! step and the truncated re-solves (fides's `truncate` step-back). A coordinate with no declared
//! bound is unscaled, so without a box this is a two-dimensional trust region in chart units.

use mantra_model::eigen::symmetric_eigen;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::global_search::{CoordinateBox, CoordinateRange, CoordinateTarget};

/// Which step an `rtr` fit takes (issue #413). An analysis request; the default, `rtr`'s own
/// Riemannian step, serializes to nothing.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TrustRegionStep {
    /// `rtr`'s step: the truncated conjugate-gradient solve of the trust-region subproblem in the
    /// fit's own metric.
    #[default]
    Riemannian,
    /// Coleman and Li's interior trust region over a declared box, in chart units.
    Conventional(ConventionalTrustRegion),
}

impl TrustRegionStep {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// The step's name, as a result's optimizer label carries it.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Riemannian => "riemannian",
            Self::Conventional(_) => "conventional",
        }
    }
}

/// The contract of a [`ConventionalTrustRegion`] read on its own (`mantra fit
/// --trust-region-bounds FILE`).
pub const CONVENTIONAL_TRUST_REGION_SCHEMA: &str = "mantra.conventional-trust-region/v1alpha2";

/// The box and units of a conventional trust region.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConventionalTrustRegion {
    /// The bounded coordinates, each the declared parameter or random effect it moves and a range
    /// that states its scale (`natural`, `natural_offset`, `chart` or `chart_offset`), with the
    /// unit of a coordinate that has none of its own. A `null` side is open. Every coordinate not
    /// named is unbounded.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bounds: Vec<CoordinateBox>,
    /// The unit of each unbounded coordinate that has none of its own (a `real`-domain fixed
    /// effect on the identity chart). Such a coordinate named nowhere is refused.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scales: Vec<CoordinateScale>,
}

/// The unit an unbounded coordinate with none of its own is stepped in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CoordinateScale {
    #[serde(alias = "label")]
    pub target: CoordinateTarget,
    pub scale: f64,
}

/// The fraction of the distance to the box a step that meets it keeps, at least: Coleman and
/// Li's `theta`, `max(THETA_MAX, 1 - |v g|_inf)` (fides's `theta_max`).
pub const THETA_MAX: f64 = 0.95;
/// A trial is accepted where the agreement ratio is above this (fides: any decrease).
pub const ACCEPT_ABOVE: f64 = 0.0;
/// At or below this agreement ratio the radius shrinks (fides's `mu`).
pub const SHRINK_AT_OR_BELOW: f64 = 0.25;
/// At or above this agreement ratio, on a step that reached the radius, it grows (fides's `eta`).
pub const GROW_AT_OR_ABOVE: f64 = 0.75;
/// The factor a shrinking radius takes (fides's `gamma1`), also applied to the step's own length.
pub const SHRINK_FACTOR: f64 = 0.25;
/// The factor a growing radius takes (fides's `gamma2`).
pub const GROW_FACTOR: f64 = 2.0;
/// A proposal shorter than this fraction of the radius is interior and never grows it.
pub const INTERIOR_FRACTION: f64 = 0.9;
/// How near a declared side, in the coordinate's units, an estimate is reported held there
/// (`estimate_at_declared_bound`): the step-back keeps every iterate strictly inside, so an
/// estimate the box holds approaches its side geometrically and never reaches it.
pub const AT_DECLARED_BOUND_WITHIN: f64 = 1e-3;

/// Each coordinate's unit and sides, in chart coordinates: `-inf`/`+inf` where unbounded. Made by
/// [`resolve_geometry`] from a declared [`ConventionalTrustRegion`] and the fit's chart.
#[derive(Debug, Clone, PartialEq)]
pub struct StepGeometry {
    pub(crate) unit: Vec<f64>,
    pub(crate) lower: Vec<f64>,
    pub(crate) upper: Vec<f64>,
}

impl StepGeometry {
    /// No box and every unit one: a plain two-dimensional trust region in chart coordinates.
    #[cfg(test)]
    pub(crate) fn unbounded(dimension: usize) -> Self {
        Self {
            unit: vec![1.0; dimension],
            lower: vec![f64::NEG_INFINITY; dimension],
            upper: vec![f64::INFINITY; dimension],
        }
    }

    /// The geometry of the same coordinates in another order: `order[p]` is the new index of
    /// coordinate `p`.
    pub(crate) fn reordered(self, order: &[usize]) -> Self {
        let mut unit = vec![f64::NAN; order.len()];
        let mut lower = vec![f64::NAN; order.len()];
        let mut upper = vec![f64::NAN; order.len()];
        for (position, &index) in order.iter().enumerate() {
            unit[index] = self.unit[position];
            lower[index] = self.lower[position];
            upper[index] = self.upper[position];
        }
        Self { unit, lower, upper }
    }

    fn check(&self, x: &[f64]) -> Result<()> {
        let n = x.len();
        if self.unit.len() != n || self.lower.len() != n || self.upper.len() != n {
            return Err(MantraError::Validation(format!(
                "conventional trust region: the box has {} coordinates and the point {n}",
                self.unit.len()
            )));
        }
        Ok(())
    }

    /// Whether every coordinate of `x` is strictly inside its sides.
    #[cfg(test)]
    pub(crate) fn strictly_contains(&self, x: &[f64]) -> bool {
        x.iter()
            .zip(self.lower.iter().zip(&self.upper))
            .all(|(&xi, (&lo, &hi))| xi > lo && xi < hi)
    }

    /// Refuses a fit's own start that is not strictly inside the box (`start_outside_box`),
    /// naming the first coordinate outside it by its position in the step's order. A
    /// start is never clipped. Each loop checks the point it starts from, not where the box is
    /// resolved: a search's polishes start where the search put them, not at the package's point
    /// the box is read against.
    pub(crate) fn require_start_inside(&self, x: &[f64]) -> Result<()> {
        if x.len() != self.unit.len() {
            return Err(MantraError::Validation(format!(
                "conventional trust region: the box has {} coordinates and the start {}",
                self.unit.len(),
                x.len()
            )));
        }
        match (0..x.len()).find(|&i| !(x[i] > self.lower[i] && x[i] < self.upper[i])) {
            None => Ok(()),
            Some(i) => Err(MantraError::Validation(format!(
                "conventional trust region: start_outside_box: the start puts coordinate {i} at \
                 {}, not strictly inside its box [{}, {}]; a start is never clipped",
                x[i], self.lower[i], self.upper[i]
            ))),
        }
    }
}

impl StepGeometry {
    /// A geometry stated directly: each coordinate's positive unit and its sides (`-inf`/`+inf`
    /// where unbounded), for an objective with no model plan behind it (`rtr_core`'s own callers
    /// and the trace example). A fit resolves its geometry with [`resolve_geometry`].
    pub fn new(unit: Vec<f64>, lower: Vec<f64>, upper: Vec<f64>) -> Result<Self> {
        if unit.len() != lower.len() || unit.len() != upper.len() {
            return Err(MantraError::Validation(format!(
                "conventional trust region: {} units, {} lower sides and {} upper sides",
                unit.len(),
                lower.len(),
                upper.len()
            )));
        }
        for i in 0..unit.len() {
            if !(unit[i].is_finite() && unit[i] > 0.0) {
                return Err(MantraError::Validation(format!(
                    "conventional trust region: coordinate {i} has unit {}; a unit is a positive \
                     number",
                    unit[i]
                )));
            }
            if lower[i].is_nan() || upper[i].is_nan() || lower[i] >= upper[i] {
                return Err(MantraError::Validation(format!(
                    "conventional trust region: coordinate {i} has box [{}, {}], with no interior",
                    lower[i], upper[i]
                )));
            }
        }
        Ok(Self { unit, lower, upper })
    }

    /// The chart's labels of the bounded coordinates, with their sides, in chart order.
    pub fn bounded(&self) -> impl Iterator<Item = (usize, f64, f64)> + '_ {
        (0..self.unit.len())
            .filter(|&i| self.lower[i].is_finite() || self.upper[i].is_finite())
            .map(|i| (i, self.lower[i], self.upper[i]))
    }

    /// The coordinates of `x` within `fraction` of their unit of a declared side, with the side.
    pub fn at_bounds(&self, x: &[f64], fraction: f64) -> Vec<(usize, BoundSide, f64)> {
        let mut out = Vec::new();
        for (i, lower, upper) in self.bounded() {
            let reach = fraction * self.unit[i];
            if lower.is_finite() && x[i] - lower <= reach {
                out.push((i, BoundSide::Lower, lower));
            } else if upper.is_finite() && upper - x[i] <= reach {
                out.push((i, BoundSide::Upper, upper));
            }
        }
        out
    }
}

/// A side of a declared box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BoundSide {
    Lower,
    Upper,
}

/// The step with every offset side written as the chart side it names at `chart`'s point.
/// A population search's polishes each start from their own point, and a box is the search's,
/// read from the searched package's value as the search's own box is; anchored here, a polish
/// reads the same box whatever it starts from. A target the chart does not hold is left as
/// declared, for the polish's resolver to refuse by name.
pub(crate) fn anchored_at(
    step: &TrustRegionStep,
    chart: &dyn crate::global_search::SearchChart,
) -> Result<TrustRegionStep> {
    let TrustRegionStep::Conventional(request) = step else {
        return Ok(step.clone());
    };
    let is_offset = |range: &CoordinateRange| match range {
        CoordinateRange::NaturalOffset(_) | CoordinateRange::ChartOffset(_) => true,
        CoordinateRange::Natural(_) | CoordinateRange::Chart(_) => false,
    };
    if !request.bounds.iter().any(|bound| is_offset(&bound.range)) {
        return Ok(step.clone());
    }
    let coordinates = chart.chart_coordinates()?;
    let point = chart.coordinates()?;
    let mut anchored = request.clone();
    for bound in &mut anchored.bounds {
        if !is_offset(&bound.range) {
            continue;
        }
        if let Some(index) = coordinates
            .iter()
            .position(|c| c.is_named_by(&bound.target))
        {
            bound.range =
                CoordinateRange::Chart(bound.range.sides(&coordinates[index], point[index])?);
        }
    }
    Ok(TrustRegionStep::Conventional(anchored))
}

/// Resolves a conventional trust region's box and units against `chart` (read at `plan`, the
/// fit's start): every bounded coordinate's sides and unit, every declared scale, each other
/// coordinate's chart unit. Refused by name: an unknown target, a coordinate named twice, a side
/// that is not a number or a box with no interior or no side, a scale on a coordinate with a unit of its own, a
/// `real`-domain coordinate with no declared unit (`unitless_real_coordinate`). An offset side is
/// read from the package's point; whether a fit's own start lies inside the box is its loop's check
/// (`StepGeometry::require_start_inside`), since a search's polish starts elsewhere.
pub fn resolve_geometry(
    chart: &dyn crate::global_search::SearchChart,
    plan: &mantra_model::ExecutableModelPlan,
    request: &ConventionalTrustRegion,
) -> Result<StepGeometry> {
    use crate::chart_box::{
        coordinate_index, coordinate_unit, resolve_coordinate, BoxContext, ChartCoordinates,
    };
    let context = BoxContext {
        prefix: "conventional trust region",
        verb: "stepped",
    };
    let labels = chart.chart_coordinates()?;
    let start = chart.coordinates()?;
    let units = chart.chart_units(plan)?;
    if units.len() != labels.len() || start.len() != labels.len() {
        return Err(MantraError::Validation(format!(
            "conventional trust region: the model's coordinates ({}), values ({}) and chart \
             units ({}) do not line up",
            labels.len(),
            start.len(),
            units.len()
        )));
    }
    let coordinates = ChartCoordinates {
        plan,
        coordinates: &labels,
        start: &start,
        units: &units,
    };
    let n = labels.len();
    let mut unit = vec![f64::NAN; n];
    let mut lower = vec![f64::NEG_INFINITY; n];
    let mut upper = vec![f64::INFINITY; n];
    let mut named = vec![false; n];
    let mut name = |index: usize| -> Result<()> {
        if std::mem::replace(&mut named[index], true) {
            return Err(MantraError::Validation(format!(
                "conventional trust region: {} is named twice",
                labels[index].target
            )));
        }
        Ok(())
    };
    for bound in &request.bounds {
        let resolved = resolve_coordinate(context, &coordinates, bound)?;
        name(resolved.index)?;
        if resolved.low.is_nan() || resolved.high.is_nan() || resolved.low >= resolved.high {
            return Err(MantraError::Validation(format!(
                "conventional trust region: the box of {} is [{}, {}] on its {}; a declared box \
                 has an interior",
                bound.target,
                resolved.low,
                resolved.high,
                labels[resolved.index].scale_name()
            )));
        }
        unit[resolved.index] = resolved.unit;
        lower[resolved.index] = resolved.low;
        upper[resolved.index] = resolved.high;
    }
    for scale in &request.scales {
        let index = coordinate_index(context, &coordinates, &scale.target)?;
        name(index)?;
        if !(scale.scale.is_finite() && scale.scale > 0.0) {
            return Err(MantraError::Validation(format!(
                "conventional trust region: the scale of {} is {}; a scale is a positive number",
                scale.target, scale.scale
            )));
        }
        unit[index] = coordinate_unit(context, &coordinates, index, Some(scale.scale))?;
    }
    for (index, unit) in unit.iter_mut().enumerate() {
        if unit.is_nan() {
            *unit = coordinate_unit(context, &coordinates, index, None)?;
        }
    }
    Ok(StepGeometry { unit, lower, upper })
}

/// Which proposal a step is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProposalKind {
    /// The subproblem's solution on the two-dimensional subspace (or the Newton step alone where
    /// it lies inside the radius), shortened where it meets the box.
    Subspace,
    /// The scaled-gradient step, tried where the subspace step met the box.
    Gradient,
    /// A re-solve with the coordinates that blocked the previous proposal fixed at their
    /// breakpoints.
    Truncated,
}

impl ProposalKind {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Subspace => "subspace",
            Self::Gradient => "gradient",
            Self::Truncated => "truncated",
        }
    }
}

/// One conventional step.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ConventionalStep {
    /// The step, in chart coordinates.
    pub(crate) step: Vec<f64>,
    /// The decrease the augmented model predicts, `-(sg' s + s' Ĥ s / 2)` in the scaled
    /// coordinates; at most zero only where no decrease is predicted.
    pub(crate) predicted_reduction: f64,
    /// The augmentation `s' diag(|g| dv) s / 2` of the model, which a trial's observed decrease
    /// is reduced by before the two are compared (Coleman and Li's `C_k`).
    pub(crate) augmentation: f64,
    /// The step's length in the scaled coordinates, which a shrinking radius is held below.
    pub(crate) step_norm: f64,
    /// Whether the proposal, before it was shortened at the box, lay inside the radius: such a
    /// step never grows it.
    pub(crate) interior: bool,
    pub(crate) kind: ProposalKind,
}

/// The coordinates the step is taken in: each divided by its unit.
struct Scaled {
    x: Vec<f64>,
    g: Vec<f64>,
    h: Vec<Vec<f64>>,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

fn scaled(x: &[f64], g: &[f64], h: &[Vec<f64>], geometry: &StepGeometry) -> Scaled {
    let u = &geometry.unit;
    Scaled {
        x: x.iter().zip(u).map(|(a, b)| a / b).collect(),
        g: g.iter().zip(u).map(|(a, b)| a * b).collect(),
        h: h.iter()
            .enumerate()
            .map(|(i, row)| {
                row.iter()
                    .enumerate()
                    .map(|(j, a)| a * u[i] * u[j])
                    .collect()
            })
            .collect(),
        lower: geometry.lower.iter().zip(u).map(|(a, b)| a / b).collect(),
        upper: geometry.upper.iter().zip(u).map(|(a, b)| a / b).collect(),
    }
}

/// Coleman and Li's affine scaling (1994, Definition 2) and the diagonal of its Jacobian: where
/// the gradient points toward a finite bound, `v` is the signed distance to it and `dv` one;
/// elsewhere `v` is `sign(g)` (one where `g` is zero) and `dv` zero.
fn affine_scaling(x: &[f64], g: &[f64], lower: &[f64], upper: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut v = Vec::with_capacity(x.len());
    let mut dv = Vec::with_capacity(x.len());
    for i in 0..x.len() {
        let bound = if g[i] < 0.0 { upper[i] } else { lower[i] };
        if bound.is_finite() {
            v.push(x[i] - bound);
            dv.push(1.0);
        } else {
            v.push(if g[i] < 0.0 { -1.0 } else { 1.0 });
            dv.push(0.0);
        }
    }
    (v, dv)
}

/// The boundary diagnostics of an estimate `point` (labels and coordinates in `geometry`'s
/// order): one `estimate_at_declared_bound` line for each coordinate within
/// [`AT_DECLARED_BOUND_WITHIN`] of its units from a declared side. The box, not the data, holds
/// such a coordinate, so a fit that reports one carries no qualified uncertainty (issue #413).
pub fn declared_bound_diagnostics(
    labels: &[String],
    point: &[f64],
    geometry: &StepGeometry,
) -> Result<Vec<String>> {
    geometry.check(point)?;
    if labels.len() != point.len() {
        return Err(MantraError::Validation(format!(
            "conventional trust region: {} labels for {} coordinates",
            labels.len(),
            point.len()
        )));
    }
    let mut lines = Vec::new();
    for (i, label) in labels.iter().enumerate() {
        for (side, bound) in [("lower", geometry.lower[i]), ("upper", geometry.upper[i])] {
            if bound.is_finite()
                && (point[i] - bound).abs() / geometry.unit[i] < AT_DECLARED_BOUND_WITHIN
            {
                lines.push(format!(
                    "estimate_at_declared_bound: {label} = {} is within {AT_DECLARED_BOUND_WITHIN} \
                     of its units ({}) of its declared {side} side {bound}; the conventional \
                     trust region's box holds it there, not the data, and its uncertainty is not \
                     qualified (issue #413)",
                    point[i], geometry.unit[i]
                ));
            }
        }
    }
    Ok(lines)
}

/// [`declared_bound_diagnostics`] of a fit of `structure`'s plan started at `initial`, whose box
/// `request` declared, at the values `fitted` reports.
pub(crate) fn plan_declared_bound_diagnostics(
    structure: mantra_engine::LatentStructure,
    initial: &mantra_model::ExecutableModelPlan,
    fitted: &mantra_model::ScientificModel,
    request: &ConventionalTrustRegion,
) -> Result<Vec<String>> {
    use crate::global_search::SearchChart;
    let start = crate::global_search::structured::StructuredChart {
        structure,
        base: initial,
    };
    let geometry = resolve_geometry(&start, initial, request)?;
    let fitted_plan = initial.with_model_values(fitted.clone())?;
    let at = crate::global_search::structured::StructuredChart {
        structure,
        base: &fitted_plan,
    };
    declared_bound_diagnostics(
        &start
            .chart_coordinates()?
            .iter()
            .map(|coordinate| coordinate.describe())
            .collect::<Vec<_>>(),
        &at.coordinates()?,
        &geometry,
    )
}

/// The metric gradient norm the conventional step's gradient stop reads, `rtr`'s own
/// `sqrt(g' G^-1 g)` under Coleman and Li's scaling of the box: `sqrt(sg' M^-1 sg)` with
/// `sg = D g` and `M = D G D + diag(|g| dv)`, every quantity in the scaled coordinates. Where
/// nothing is bounded it is `rtr`'s number; at a first-order optimum on the box it vanishes. `x`
/// is strictly inside the box and `metric` positive definite.
pub(crate) fn scaled_metric_gradient_norm(
    x: &[f64],
    g: &[f64],
    metric: &[Vec<f64>],
    geometry: &StepGeometry,
) -> Result<f64> {
    geometry.check(x)?;
    let n = x.len();
    let sc = scaled(x, g, metric, geometry);
    let (v, dv) = affine_scaling(&sc.x, &sc.g, &sc.lower, &sc.upper);
    let d: Vec<f64> = v.iter().map(|vi| vi.abs().sqrt()).collect();
    let sg: Vec<f64> = d.iter().zip(&sc.g).map(|(a, b)| a * b).collect();
    let m: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let mut a = d[i] * sc.h[i][j] * d[j];
                    if i == j {
                        a += sc.g[i].abs() * dv[i];
                    }
                    a
                })
                .collect()
        })
        .collect();
    let lower = mantra_model::cholesky(&m).map_err(|error| {
        MantraError::Numerical(format!(
            "conventional trust region: the scaled metric has no Cholesky factor: {error}"
        ))
    })?;
    // |L^-1 sg| by forward substitution.
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut a = sg[i];
        for k in 0..i {
            a -= lower[i][k] * y[k];
        }
        y[i] = a / lower[i][i];
    }
    Ok(norm(&y))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn mat_vec(m: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    m.iter().map(|row| dot(row, v)).collect()
}

/// `S' M S` and `S' v` for a basis `S` held as columns.
fn project(basis: &[Vec<f64>], m: &[Vec<f64>], v: &[f64]) -> (Vec<Vec<f64>>, Vec<f64>) {
    let images: Vec<Vec<f64>> = basis.iter().map(|column| mat_vec(m, column)).collect();
    let reduced = basis
        .iter()
        .map(|a| images.iter().map(|mb| dot(a, mb)).collect())
        .collect();
    (reduced, basis.iter().map(|a| dot(a, v)).collect())
}

/// The exact minimizer of `c' g + c' H c / 2` over `|c| <= radius` (Moré and Sorensen), from the
/// eigendecomposition of the small matrix `h`: the Newton point where it is a minimum inside the
/// radius, otherwise the boundary point of the shifted system by bisection on the shift, with
/// the hard case completed along the eigenvector of the smallest eigenvalue.
fn solve_subproblem(g: &[f64], h: &[Vec<f64>], radius: f64) -> Result<Vec<f64>> {
    let k = g.len();
    if k == 0 || radius <= 0.0 {
        return Ok(vec![0.0; k]);
    }
    let system = symmetric_eigen(h)?;
    // Ascending order: the smallest eigenvalue first.
    let lam: Vec<f64> = system.values.iter().rev().copied().collect();
    let q: Vec<Vec<f64>> = system.vectors.iter().rev().cloned().collect();
    let gq: Vec<f64> = q.iter().map(|qj| dot(qj, g)).collect();
    let at = |mu: f64| -> Vec<f64> {
        let mut s = vec![0.0; k];
        for j in 0..k {
            let c = -gq[j] / (lam[j] + mu);
            for (si, qji) in s.iter_mut().zip(&q[j]) {
                *si += c * qji;
            }
        }
        s
    };
    let largest = lam.iter().fold(0.0_f64, |m, l| m.max(l.abs()));
    if lam[0] > 0.0 {
        let newton = at(0.0);
        if norm(&newton) <= radius {
            return Ok(newton);
        }
    }
    let shift_floor = (-lam[0]).max(0.0);
    let mut lo = if lam[0] > 0.0 {
        0.0
    } else {
        shift_floor + 1e-14 * largest.max(1.0)
    };
    if lam[0] <= 0.0 && norm(&at(lo)) <= radius {
        // The hard case: the gradient has no component along the smallest eigenvector, and the
        // shifted step is short of the radius; complete it along that eigenvector.
        let s = at(lo);
        let tau = (radius * radius - dot(&s, &s)).max(0.0).sqrt();
        return Ok(s.iter().zip(&q[0]).map(|(a, b)| a + tau * b).collect());
    }
    let mut hi = lo + norm(g) / radius + largest;
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if norm(&at(mid)) > radius {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(at(hi))
}

/// Orthonormal columns spanning `columns`, a column dependent on the earlier ones (its remainder
/// below `1e-12` of its length) dropped.
fn orthonormal(columns: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for column in columns {
        let length = norm(column);
        if length == 0.0 {
            continue;
        }
        let mut r = column.clone();
        for b in &basis {
            let c = dot(b, &r);
            for (ri, bi) in r.iter_mut().zip(b) {
                *ri -= c * bi;
            }
        }
        let remainder = norm(&r);
        if remainder > 1e-12 * length {
            basis.push(r.iter().map(|a| a / remainder).collect());
        }
    }
    basis
}

/// The step-back and model of one proposal, as fides's `Step` computes them.
#[derive(Debug, Clone)]
struct Proposal {
    kind: ProposalKind,
    basis: Vec<Vec<f64>>,
    /// The part of the step already taken in `x` (to the breakpoints of earlier proposals) and in
    /// the scaled coordinates.
    s0: Vec<f64>,
    ss0: Vec<f64>,
    /// The proposal before it was shortened, in `x` and scaled.
    og_s: Vec<f64>,
    og_ss: Vec<f64>,
    br: Vec<f64>,
    blocking: Vec<usize>,
    alpha: f64,
    s: Vec<f64>,
    ss: Vec<f64>,
    model: f64,
}

struct Problem<'a> {
    x: &'a [f64],
    d: Vec<f64>,
    sg: Vec<f64>,
    hs: Vec<Vec<f64>>,
    lower: &'a [f64],
    upper: &'a [f64],
    theta: f64,
    delta: f64,
}

impl Problem<'_> {
    fn propose(
        &self,
        kind: ProposalKind,
        basis: Vec<Vec<f64>>,
        s0: Vec<f64>,
        ss0: Vec<f64>,
    ) -> Result<Proposal> {
        let n = self.x.len();
        let ss = if basis.is_empty() {
            vec![0.0; n]
        } else {
            let radius = (self.delta * self.delta - dot(&ss0, &ss0)).max(0.0).sqrt();
            let mut gradient = mat_vec(&self.hs, &ss0);
            for (a, b) in gradient.iter_mut().zip(&self.sg) {
                *a += b;
            }
            let (reduced_h, reduced_g) = project(&basis, &self.hs, &gradient);
            let c = solve_subproblem(&reduced_g, &reduced_h, radius)?;
            let mut ss = vec![0.0; n];
            for (cj, column) in c.iter().zip(&basis) {
                for (si, bi) in ss.iter_mut().zip(column) {
                    *si += cj * bi;
                }
            }
            ss
        };
        let s: Vec<f64> = ss.iter().zip(&self.d).map(|(a, b)| a * b).collect();
        // The fraction of the proposal at which each coordinate meets its side, from the point
        // the earlier proposals reached.
        let br: Vec<f64> = (0..n)
            .map(|i| {
                if s[i] == 0.0 {
                    return f64::INFINITY;
                }
                let at = self.x[i] + s0[i];
                ((self.upper[i] - at) / s[i]).max((self.lower[i] - at) / s[i])
            })
            .collect();
        let minbr = br.iter().copied().fold(f64::INFINITY, f64::min);
        let blocking = (0..n).filter(|&i| br[i] == minbr).collect();
        let alpha = (self.theta * minbr).clamp(0.0, 1.0);
        let total: Vec<f64> = ss.iter().zip(&ss0).map(|(a, b)| alpha * a + b).collect();
        let model = dot(&self.sg, &total) + 0.5 * dot(&total, &mat_vec(&self.hs, &total));
        Ok(Proposal {
            kind,
            basis,
            og_s: s.clone(),
            og_ss: ss.clone(),
            s: s.iter().map(|a| alpha * a).collect(),
            ss: ss.iter().map(|a| alpha * a).collect(),
            s0,
            ss0,
            br,
            blocking,
            alpha,
            model,
        })
    }

    /// The re-solve with the coordinates that blocked `previous` moved to their breakpoints (at
    /// `theta` of the way) and fixed there.
    fn truncate(&self, previous: &Proposal) -> Result<Proposal> {
        let mut s0 = previous.s0.clone();
        let mut ss0 = previous.ss0.clone();
        for &i in &previous.blocking {
            s0[i] += self.theta * previous.br[i] * previous.og_s[i];
            ss0[i] += self.theta * previous.br[i] * previous.og_ss[i];
        }
        let zeroed: Vec<Vec<f64>> = previous
            .basis
            .iter()
            .map(|column| {
                let mut column = column.clone();
                for &i in &previous.blocking {
                    column[i] = 0.0;
                }
                column
            })
            .collect();
        self.propose(ProposalKind::Truncated, orthonormal(&zeroed), s0, ss0)
    }
}

/// The conventional trust-region step at `x` with chart gradient `g` and Hessian model `h`
/// within radius `delta` (in scaled coordinates), under `geometry`'s units and box. `x` is
/// strictly inside the box; every step keeps it so.
pub(crate) fn conventional_step(
    x: &[f64],
    g: &[f64],
    h: &[Vec<f64>],
    geometry: &StepGeometry,
    delta: f64,
) -> Result<ConventionalStep> {
    geometry.check(x)?;
    let n = x.len();
    if g.len() != n || h.len() != n || h.iter().any(|row| row.len() != n) {
        return Err(MantraError::Validation(format!(
            "conventional trust region: a gradient of {} and a Hessian of {} rows at a point of \
             {n} coordinates",
            g.len(),
            h.len()
        )));
    }
    let sc = scaled(x, g, h, geometry);
    let (v, dv) = affine_scaling(&sc.x, &sc.g, &sc.lower, &sc.upper);
    let d: Vec<f64> = v.iter().map(|vi| vi.abs().sqrt()).collect();
    let sg: Vec<f64> = d.iter().zip(&sc.g).map(|(a, b)| a * b).collect();
    let hs: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let mut a = d[i] * sc.h[i][j] * d[j];
                    if i == j {
                        a += sc.g[i].abs() * dv[i];
                    }
                    a
                })
                .collect()
        })
        .collect();
    let theta = THETA_MAX.max(
        1.0 - v
            .iter()
            .zip(&sc.g)
            .fold(0.0_f64, |m, (vi, gi)| m.max((vi * gi).abs())),
    );
    let problem = Problem {
        x: &sc.x,
        d,
        sg,
        hs,
        lower: &sc.lower,
        upper: &sc.upper,
        theta,
        delta,
    };

    // The subspace (Coleman and Li 1994, Figure 12, as fides 0.8.2's `steps.py` cites it): the Newton direction alone where the
    // scaled model is convex and its minimum lies inside the radius; the Newton direction and the
    // scaled gradient where it is convex otherwise; the direction of most negative curvature and
    // the scaled sign of the gradient where it is not.
    let system = symmetric_eigen(&problem.hs)?;
    let largest = system.values.iter().fold(0.0_f64, |m, l| m.max(l.abs()));
    let smallest = *system.values.last().expect("a non-empty matrix");
    let positive_definite = smallest > -f64::EPSILON * largest;
    let basis = if positive_definite {
        let cutoff = f64::EPSILON * largest;
        let mut newton = vec![0.0; n];
        for (value, vector) in system.values.iter().zip(&system.vectors) {
            if *value > cutoff {
                let c = -dot(vector, &problem.sg) / value;
                for (a, b) in newton.iter_mut().zip(vector) {
                    *a += c * b;
                }
            }
        }
        if norm(&newton) < delta {
            orthonormal(&[newton])
        } else {
            orthonormal(&[newton, problem.sg.clone()])
        }
    } else {
        let curvature = system.vectors.last().expect("a non-empty matrix").clone();
        let signed: Vec<f64> = problem
            .d
            .iter()
            .zip(&problem.sg)
            .map(|(di, gi)| di * if *gi < 0.0 { -1.0 } else { 1.0 })
            .collect();
        orthonormal(&[curvature, signed])
    };
    let zero = vec![0.0; n];
    let first = problem.propose(ProposalKind::Subspace, basis, zero.clone(), zero.clone())?;
    let mut proposals = vec![first.clone()];
    if first.alpha < 1.0 && n > 1 {
        let gradient = orthonormal(std::slice::from_ref(&problem.sg));
        proposals.push(problem.propose(
            ProposalKind::Gradient,
            gradient,
            zero.clone(),
            zero.clone(),
        )?);
        let mut previous = problem.truncate(&first)?;
        loop {
            let done = previous.basis.is_empty() || previous.alpha == 1.0;
            proposals.push(previous.clone());
            if done {
                break;
            }
            previous = problem.truncate(&previous)?;
        }
    }
    // The lowest model value wins; the first proposal of equal value is kept.
    let best = proposals
        .iter()
        .fold(None::<&Proposal>, |best, p| match best {
            Some(b) if b.model <= p.model => Some(b),
            _ => Some(p),
        })
        .expect("at least one proposal");
    let total_ss: Vec<f64> = best.ss.iter().zip(&best.ss0).map(|(a, b)| a + b).collect();
    let total_s: Vec<f64> = best.s.iter().zip(&best.s0).map(|(a, b)| a + b).collect();
    let augmentation = 0.5
        * total_ss
            .iter()
            .zip(sc.g.iter().zip(&dv))
            .map(|(s, (gi, dvi))| s * s * gi.abs() * dvi)
            .sum::<f64>();
    let proposal: Vec<f64> = best
        .og_ss
        .iter()
        .zip(&best.ss0)
        .map(|(a, b)| a + b)
        .collect();
    Ok(ConventionalStep {
        step: total_s
            .iter()
            .zip(&geometry.unit)
            .map(|(a, u)| a * u)
            .collect(),
        predicted_reduction: -best.model,
        augmentation,
        step_norm: norm(&total_ss),
        interior: norm(&proposal) < INTERIOR_FRACTION * delta,
        kind: best.kind,
    })
}

/// How a trial ended, for the radius.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum TrialOutcome {
    /// The trial evaluated, with this agreement ratio.
    Ratio(f64),
    /// The trial could not be evaluated or compared.
    Failed,
}

/// The agreement ratio of a trial: its observed decrease less the model's augmentation, over the
/// predicted decrease; zero where no decrease was predicted.
pub(crate) fn agreement_ratio(actual_reduction: f64, step: &ConventionalStep) -> f64 {
    if step.predicted_reduction <= 0.0 {
        0.0
    } else {
        (actual_reduction - step.augmentation) / step.predicted_reduction
    }
}

/// Whether a trial with this outcome is accepted.
pub(crate) fn accepts(outcome: TrialOutcome) -> bool {
    matches!(outcome, TrialOutcome::Ratio(rho) if rho > ACCEPT_ABOVE)
}

/// The next radius (fides's `update_tr_radius`), capped at `delta_max`.
pub(crate) fn next_radius(
    delta: f64,
    outcome: TrialOutcome,
    step: &ConventionalStep,
    delta_max: f64,
) -> f64 {
    let shrunk = || {
        let by_step = step.step_norm * SHRINK_FACTOR;
        if by_step.is_nan() {
            delta * SHRINK_FACTOR
        } else {
            (delta * SHRINK_FACTOR).min(by_step)
        }
    };
    match outcome {
        TrialOutcome::Failed => shrunk(),
        TrialOutcome::Ratio(rho) if rho >= GROW_AT_OR_ABOVE && !step.interior => {
            (delta * GROW_FACTOR).min(delta_max)
        }
        TrialOutcome::Ratio(rho) if rho <= SHRINK_AT_OR_BELOW => shrunk(),
        TrialOutcome::Ratio(_) => delta,
    }
}
