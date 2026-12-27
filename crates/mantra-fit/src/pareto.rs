//! Several objectives at once: a deterministic epsilon-constraint traversal of a Pareto front
//! (issues #350 and #450), stated over any vector of smooth objectives on a product manifold.
//!
//! One objective, the *primary* one, is minimized while each other objective is held under a cap.
//! A schedule of caps between each objective's best value and its worst value among the single-
//! objective optima (the payoff table's ideal and nadir) gives one subproblem per cap vector. What
//! comes out is a set of feasible points and the ones no other point dominates: a *nondominated
//! archive*, an approximation of the front, never a certificate of it.
//!
//! # Why an augmented Lagrangian
//!
//! [`crate::rtr_core`] treats a hard constraint as a trial-acceptance test. Where the constraint's
//! boundary crosses the descent direction at an angle, that search stops against it: the radius
//! collapses at a feasible point that is not the constrained optimum (up to 2% above it on a pair
//! of quadratics). Here each constraint `c(x) <= 0` enters the objective through its multiplier
//! `mu` and a penalty weight `rho`,
//!
//! ```text
//! L(x) = f(x) + sum_c (max(0, mu_c + rho c(x))^2 - mu_c^2) / (2 rho),
//! ```
//!
//! minimized by the unchanged trust-region core, with `mu <- max(0, mu + rho c)` between solves.
//! It is a declared algorithm of this module, never a change to that core. A solution is reported
//! `converged` only on its own optimality test at the reported point ([`Certificate`]): the
//! constraints hold, their multipliers are complementary, and the gradient of the Lagrangian
//! vanishes in every coordinate off a side of the box and points outward on one.
//!
//! Subproblems are independent, run on an outer axis and collected by index, so nothing depends on
//! the thread count.

use crate::rtr_core::{
    minimize_on_manifold, ManifoldObjective, MetricFrame, ObjectiveEvaluation, RtrCoreConfig,
    RtrCoreReason,
};
use mantra_manifolds::{ManifoldFactor, ProductManifold, ProductPoint};
use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The range of an objective over the anchors, in tolerances of its size, below which it is the
/// anchors' own error.
const RESOLVED_RANGE: f64 = 100.0;

/// The algorithm's name and version, as a report states it.
pub const EPSILON_CONSTRAINT_ALGORITHM: &str = "epsilon_constraint_augmented_lagrangian/v1";

/// One smooth function's value and its gradient in natural coordinates; the gradient is empty
/// where the function is not differentiable.
#[derive(Debug, Clone, PartialEq)]
pub struct Smooth {
    pub value: f64,
    pub gradient: Vec<f64>,
}

/// Every objective (to be minimized) and every constraint (`<= 0` where it holds) at one point.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorEvaluation {
    pub objectives: Vec<Smooth>,
    pub constraints: Vec<Smooth>,
    /// Why a gradient is missing.
    pub note: Option<String>,
}

/// A vector of objectives and constraints. An `Err` is a point that has no value: the trial is
/// refused, and nothing is substituted for it.
pub trait VectorObjective: Sync {
    fn evaluate(&self, natural: &[f64]) -> Result<VectorEvaluation>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct TraversalConfig {
    /// The objective minimized in every subproblem.
    pub primary: usize,
    /// Caps on each other objective, equally spaced from its ideal (left out) to its nadir.
    pub caps_per_objective: usize,
    pub maximum_subproblems: usize,
    /// Starts tried in each subproblem: the best of the declared starts and the single-objective
    /// optima, ranked at the subproblem's own caps.
    pub starts_per_subproblem: usize,
    pub maximum_iterations: usize,
    pub maximum_multiplier_updates: usize,
    /// The largest constraint excess and stationarity residual of a converged solution, in the
    /// scaled problem.
    pub tolerance: f64,
    /// The problem's own constraints are held this far inside, so that a solution satisfies them
    /// exactly; the caps, which only place a subproblem, are not.
    pub constraint_margin: f64,
}

impl Default for TraversalConfig {
    fn default() -> Self {
        Self {
            primary: 0,
            caps_per_objective: 8,
            maximum_subproblems: 256,
            starts_per_subproblem: 2,
            maximum_iterations: 100,
            maximum_multiplier_updates: 30,
            tolerance: 1e-6,
            constraint_margin: 1e-6,
        }
    }
}

/// How one solve of a subproblem ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SolveStatus {
    /// The certificate holds at the reported point.
    Converged,
    /// The updates ran out before the certificate held; the point is kept, and named as this.
    Budget,
    /// The updates ran out with a constraint or cap still exceeded.
    Infeasible,
    /// A needed function has no gradient at a point the search reached: never smoothed.
    NotDifferentiable,
    /// The start has no value.
    Failed,
}

/// The first-order optimality test at a solution, in the scaled problem.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Certificate {
    /// The largest excess over a cap or constraint; zero where every one holds.
    pub excess: f64,
    /// The largest `min(-c, mu)`: a constraint that is slack carries no multiplier.
    pub complementarity: f64,
    /// The largest component of the Lagrangian's gradient per width of its coordinate, one that
    /// points out of the box at a side excluded.
    pub stationarity: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Solve {
    pub start: Vec<f64>,
    pub status: SolveStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// The last point, whatever the status; absent only where the start has no value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point: Option<Vec<f64>>,
    /// The objectives at `point`.
    pub objectives: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub certificate: Option<Certificate>,
    /// The multipliers of the caps (one per objective, zero for the primary), then the constraints.
    pub multipliers: Vec<f64>,
    pub multiplier_updates: usize,
    pub iterations: usize,
    pub evaluations: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Subproblem {
    /// The objective minimized.
    pub minimized: usize,
    /// The cap on each objective; `None` for the one minimized and for an uncapped one.
    pub caps: Vec<Option<f64>>,
    pub solves: Vec<Solve>,
    /// The solve kept: a converged one with the lowest minimized objective, the first on a tie.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best: Option<usize>,
}

impl Subproblem {
    pub fn solution(&self) -> Option<&Solve> {
        self.best.map(|i| &self.solves[i])
    }
}

/// Everything a traversal attempted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Traversal {
    /// Each objective minimized alone.
    pub anchors: Vec<Subproblem>,
    /// Each objective's lowest value among the anchors.
    pub ideal: Vec<f64>,
    /// Each objective's largest value among the anchors: the payoff table's estimate, which for
    /// three or more objectives can lie on either side of the front's own nadir.
    pub nadir: Vec<f64>,
    pub subproblems: Vec<Subproblem>,
    /// The objectives every anchor agrees on within what a solve resolves (`RESOLVED_RANGE`
    /// tolerances of their size): each conflicts with no other and is given no cap. Where that
    /// is every objective but the primary one, there is no trade-off to trace and no subproblem.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub without_range: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incomplete: Option<String>,
}

impl Traversal {
    /// The anchors, then the subproblems.
    pub fn all(&self) -> impl Iterator<Item = &Subproblem> {
        self.anchors.iter().chain(&self.subproblems)
    }
}

/// The side a natural coordinate is bounded by.
#[derive(Clone, Copy)]
enum Range {
    Real,
    Positive,
    Bounded(f64, f64),
}

fn ranges(manifold: &ProductManifold) -> Result<Vec<Range>> {
    let mut out = Vec::new();
    for factor in &manifold.factors {
        match factor {
            ManifoldFactor::Real { dimension } => out.extend(vec![Range::Real; *dimension]),
            ManifoldFactor::LogPositive { dimension } => {
                out.extend(vec![Range::Positive; *dimension])
            }
            ManifoldFactor::Bounded { bounds } => {
                out.extend(bounds.iter().map(|(l, u)| Range::Bounded(*l, *u)))
            }
            other => {
                return Err(MantraError::Unsupported(format!(
                    "a Pareto traversal covers real, log-positive and bounded coordinates; \
{other:?} is not implemented"
                )))
            }
        }
    }
    Ok(out)
}

/// How far inside a bounded coordinate's box a solve starts: at a side the logit chart's
/// derivative vanishes, so a start there would look stationary whatever the objective.
const INTERIOR_FRACTION: f64 = 0.02;
/// A coordinate this close to a side, as a fraction of its width, is on it.
const SIDE_FRACTION: f64 = 1e-6;

impl Range {
    fn interior(self, x: f64) -> f64 {
        match self {
            Range::Bounded(l, u) => x.clamp(
                l + INTERIOR_FRACTION * (u - l),
                u - INTERIOR_FRACTION * (u - l),
            ),
            _ => x,
        }
    }

    fn chart(self, x: f64) -> f64 {
        match self {
            Range::Real => x,
            Range::Positive => math::ln(x),
            Range::Bounded(l, u) => {
                let s = ((x - l) / (u - l)).clamp(1e-12, 1.0 - 1e-12);
                math::ln(s / (1.0 - s))
            }
        }
    }

    /// The length a gradient component is measured per.
    fn width(self, x: f64) -> f64 {
        match self {
            Range::Real => x.abs().max(1.0),
            Range::Positive => x,
            Range::Bounded(l, u) => u - l,
        }
    }

    /// The coordinate's share of the stationarity residual: `g` per width, zero where it points
    /// out of a side the coordinate is on.
    fn residual(self, x: f64, g: f64) -> f64 {
        if let Range::Bounded(l, u) = self {
            let near = SIDE_FRACTION * (u - l);
            if (x - l <= near && g >= 0.0) || (u - x <= near && g <= 0.0) {
                return 0.0;
            }
        }
        (g * self.width(x)).abs()
    }
}

/// One scaled subproblem: `f_min / s_min` under `(f_j - cap_j) / s_j <= 0` and the problem's own
/// constraints held `margin` inside.
struct Scaled<'a> {
    problem: &'a dyn VectorObjective,
    minimized: usize,
    caps: &'a [Option<f64>],
    scales: &'a [f64],
    margin: f64,
}

struct ScaledPoint {
    raw: Vec<f64>,
    objective: Smooth,
    /// The caps in objective order, then the constraints.
    constraints: Vec<Smooth>,
    note: Option<String>,
}

impl Scaled<'_> {
    fn at(&self, natural: &[f64]) -> Result<ScaledPoint> {
        let e = self.problem.evaluate(natural)?;
        let scaled = |s: &Smooth, shift: f64, scale: f64| Smooth {
            value: (s.value - shift) / scale,
            gradient: s.gradient.iter().map(|g| g / scale).collect(),
        };
        let mut constraints: Vec<Smooth> = Vec::new();
        for (j, cap) in self.caps.iter().enumerate() {
            if let Some(cap) = cap {
                constraints.push(scaled(&e.objectives[j], *cap, self.scales[j]));
            }
        }
        constraints.extend(e.constraints.iter().map(|c| scaled(c, -self.margin, 1.0)));
        let objective = scaled(
            &e.objectives[self.minimized],
            0.0,
            self.scales[self.minimized],
        );
        let raw: Vec<f64> = e.objectives.iter().map(|o| o.value).collect();
        if raw
            .iter()
            .chain(constraints.iter().map(|c| &c.value))
            .any(|v| !v.is_finite())
        {
            return Err(MantraError::Numerical(
                "an objective or constraint is not finite at this point".into(),
            ));
        }
        Ok(ScaledPoint {
            raw,
            objective,
            constraints,
            note: e.note,
        })
    }
}

/// `sum_i w_i g_i` where every gradient with a nonzero weight exists.
fn combine(parts: &[(f64, &Smooth)], n: usize) -> Option<Vec<f64>> {
    let mut out = vec![0.0; n];
    for (w, s) in parts.iter().filter(|(w, _)| *w != 0.0) {
        if s.gradient.len() != n {
            return None;
        }
        for (o, g) in out.iter_mut().zip(&s.gradient) {
            *o += w * g;
        }
    }
    Some(out)
}

struct Lagrangian<'a, 'b> {
    scaled: &'b Scaled<'a>,
    multipliers: Vec<f64>,
    rho: f64,
    /// The evaluations its curvature took, which the core does not count.
    curvature_evaluations: usize,
}

impl Lagrangian<'_, '_> {
    /// `max(0, mu + rho c)`: each constraint's multiplier estimate at a point.
    fn estimates(&self, p: &ScaledPoint) -> Vec<f64> {
        self.multipliers
            .iter()
            .zip(&p.constraints)
            .map(|(m, c)| (m + self.rho * c.value).max(0.0))
            .collect()
    }

    fn value(&self, p: &ScaledPoint) -> f64 {
        let penalty: f64 = self
            .estimates(p)
            .iter()
            .zip(&self.multipliers)
            .map(|(e, m)| (e * e - m * m) / (2.0 * self.rho))
            .sum();
        p.objective.value + penalty
    }

    fn weighted_gradient(p: &ScaledPoint, weights: &[f64], n: usize) -> Option<Vec<f64>> {
        let mut parts = vec![(1.0, &p.objective)];
        parts.extend(weights.iter().copied().zip(&p.constraints));
        combine(&parts, n)
    }
}

fn natural_and_jacobian(
    manifold: &ProductManifold,
    z: &[f64],
) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    ProductPoint::from_coordinates(manifold, z)?.natural_and_coordinate_jacobian(manifold)
}

/// `J' g`.
fn pull(jacobian: &[Vec<f64>], gradient: &[f64], d: usize) -> Vec<f64> {
    (0..d)
        .map(|j| {
            jacobian
                .iter()
                .zip(gradient)
                .map(|(row, g)| row[j] * g)
                .sum()
        })
        .collect()
}

impl ManifoldObjective for Lagrangian<'_, '_> {
    fn evaluate(&mut self, natural: &[f64]) -> Result<ObjectiveEvaluation> {
        let p = self.scaled.at(natural)?;
        let gradient =
            Self::weighted_gradient(&p, &self.estimates(&p), natural.len()).unwrap_or_default();
        Ok(ObjectiveEvaluation {
            value: Some(self.value(&p)),
            feasible: true,
            note: gradient.is_empty().then(|| {
                p.note
                    .clone()
                    .unwrap_or_else(|| "a function has no gradient here".into())
            }),
            gradient,
            hessian: None,
            metric: None,
        })
    }

    /// The smooth part's Hessian by central differences of its exact gradient in the chart, every
    /// multiplier estimate held at this point's value, plus `rho c' c'^T` of each constraint that
    /// is in force: no difference is taken across the penalty's kink.
    fn chart_hessian(
        &mut self,
        manifold: &ProductManifold,
        point: &ProductPoint,
    ) -> Result<Option<Vec<Vec<f64>>>> {
        let z = point.to_coordinates(manifold)?;
        let d = z.len();
        let (natural, jacobian) = natural_and_jacobian(manifold, &z)?;
        self.curvature_evaluations += 1 + 2 * d;
        let here = self.scaled.at(&natural)?;
        let weights = self.estimates(&here);
        let mut hessian = vec![vec![0.0; d]; d];
        for j in 0..d {
            let h = 1e-5 * z[j].abs().max(1.0);
            let side = |delta: f64| -> Option<Vec<f64>> {
                let mut moved = z.clone();
                moved[j] += delta;
                let (x, jac) = natural_and_jacobian(manifold, &moved).ok()?;
                let p = self.scaled.at(&x).ok()?;
                Some(pull(
                    &jac,
                    &Self::weighted_gradient(&p, &weights, x.len())?,
                    d,
                ))
            };
            let (Some(up), Some(down)) = (side(h), side(-h)) else {
                // No curvature on one side: the core falls back to its metric.
                return Ok(None);
            };
            for i in 0..d {
                hessian[i][j] = (up[i] - down[i]) / (2.0 * h);
            }
        }
        for (weight, c) in weights.iter().zip(&here.constraints) {
            if *weight > 0.0 {
                let g = pull(&jacobian, &c.gradient, d);
                for i in 0..d {
                    for j in 0..d {
                        hessian[i][j] += self.rho * g[i] * g[j];
                    }
                }
            }
        }
        let symmetric = (0..d)
            .map(|i| {
                (0..d)
                    .map(|j| 0.5 * (hessian[i][j] + hessian[j][i]))
                    .collect()
            })
            .collect();
        Ok(Some(symmetric))
    }
}

fn certificate(
    p: &ScaledPoint,
    natural: &[f64],
    multipliers: &[f64],
    ranges: &[Range],
) -> Option<Certificate> {
    let gradient = Lagrangian::weighted_gradient(p, multipliers, natural.len())?;
    let largest = |values: &mut dyn Iterator<Item = f64>| values.fold(0.0, f64::max);
    Some(Certificate {
        excess: largest(&mut p.constraints.iter().map(|c| c.value)),
        complementarity: largest(
            &mut p
                .constraints
                .iter()
                .zip(multipliers)
                .map(|(c, m)| (-c.value).min(*m)),
        ),
        stationarity: largest(
            &mut ranges
                .iter()
                .zip(natural)
                .zip(&gradient)
                .map(|((r, x), g)| r.residual(*x, *g)),
        ),
    })
}

/// The multipliers by objective (zero where it has no cap), then by constraint.
fn by_name(caps: &[Option<f64>], multipliers: &[f64]) -> Vec<f64> {
    let mut rest = multipliers.iter().copied();
    let mut out: Vec<f64> = caps
        .iter()
        .map(|c| c.map_or(0.0, |_| rest.next().unwrap_or(0.0)))
        .collect();
    out.extend(rest);
    out
}

fn solve(
    manifold: &ProductManifold,
    ranges: &[Range],
    scaled: &Scaled<'_>,
    start: &[f64],
    config: &TraversalConfig,
) -> Result<Solve> {
    let mut natural: Vec<f64> = start
        .iter()
        .zip(ranges)
        .map(|(x, r)| r.interior(*x))
        .collect();
    let mut out = Solve {
        start: start.to_vec(),
        status: SolveStatus::Failed,
        detail: None,
        point: None,
        objectives: Vec::new(),
        certificate: None,
        multipliers: Vec::new(),
        multiplier_updates: 0,
        iterations: 0,
        evaluations: 1,
    };
    let first = match scaled.at(&natural) {
        Ok(p) => p,
        Err(error) => {
            out.detail = Some(error.to_string());
            return Ok(out);
        }
    };
    let mut core = RtrCoreConfig {
        max_iterations: config.maximum_iterations,
        // Near what the certificate asks, and tightened below only where the certificate still
        // fails on it (the chart's derivative is small beside its box near a side): far below it
        // the penalty's own rounding, `rho` times the constraints', is all there is to follow.
        gradient_tolerance: 0.1 * config.tolerance,
        // Steps shorter than this move no reported digit; the certificate, not the search's own
        // stop, says whether the point is a solution.
        minimum_radius: 1e-2 * config.tolerance,
        metric_frame: MetricFrame::Chart,
        ..RtrCoreConfig::default()
    };
    let mut lagrangian = Lagrangian {
        scaled,
        multipliers: vec![0.0; first.constraints.len()],
        rho: 10.0,
        curvature_evaluations: 0,
    };
    let mut last_gap = f64::INFINITY;
    out.status = SolveStatus::Budget;
    for update in 1..=config.maximum_multiplier_updates.max(1) {
        out.multiplier_updates = update;
        let z: Vec<f64> = natural
            .iter()
            .zip(ranges)
            .map(|(x, r)| r.chart(*x))
            .collect();
        let run = minimize_on_manifold(
            manifold,
            &mut lagrangian,
            &ProductPoint::from_coordinates(manifold, &z)?,
            &core,
        )?;
        out.iterations += run.iterations.len();
        out.evaluations += run.evaluations + std::mem::take(&mut lagrangian.curvature_evaluations);
        natural = run.natural;
        let p = match scaled.at(&natural) {
            Ok(p) => p,
            Err(error) => {
                out.status = SolveStatus::Failed;
                out.detail = Some(error.to_string());
                break;
            }
        };
        out.evaluations += 1;
        out.point = Some(natural.clone());
        out.objectives = p.raw.clone();
        if run.reason == RtrCoreReason::NotDifferentiable {
            out.status = SolveStatus::NotDifferentiable;
            out.detail = run.detail;
            break;
        }
        // How far the constraints are from holding with complementary multipliers.
        let gap = p
            .constraints
            .iter()
            .zip(&lagrangian.multipliers)
            .map(|(c, m)| c.value.max(-m / lagrangian.rho).abs())
            .fold(0.0, f64::max);
        lagrangian.multipliers = lagrangian.estimates(&p);
        out.multipliers = by_name(scaled.caps, &lagrangian.multipliers);
        out.certificate = certificate(&p, &natural, &lagrangian.multipliers, ranges);
        let Some(c) = out.certificate else {
            out.status = SolveStatus::NotDifferentiable;
            out.detail = p.note;
            break;
        };
        if c.excess <= config.tolerance
            && c.complementarity <= config.tolerance
            && c.stationarity <= config.tolerance
        {
            out.status = SolveStatus::Converged;
            break;
        }
        if c.stationarity > config.tolerance {
            core.gradient_tolerance = (0.1 * core.gradient_tolerance).max(1e-4 * config.tolerance);
        }
        // A coordinate stranded on a side its gradient points away from is moved back inside,
        // where the chart's derivative no longer hides it.
        if let Some(g) = Lagrangian::weighted_gradient(&p, &lagrangian.multipliers, natural.len()) {
            for ((x, r), g) in natural.iter_mut().zip(ranges).zip(&g) {
                if r.interior(*x) != *x && r.residual(*x, *g) > config.tolerance {
                    *x = r.interior(*x);
                }
            }
        }
        // Raised only while a constraint is off by more than a solution may be: below that the gap
        // is rounding, and a larger weight would only magnify it.
        if gap > config.tolerance && gap > 0.25 * last_gap {
            lagrangian.rho = (lagrangian.rho * 5.0).min(1e8);
        }
        last_gap = gap;
        if c.excess > config.tolerance {
            out.status = SolveStatus::Infeasible;
            out.detail = Some(format!(
                "a cap or constraint is exceeded by {:e} of its scale",
                c.excess
            ));
        } else {
            out.status = SolveStatus::Budget;
            out.detail = None;
        }
    }
    Ok(out)
}

fn subproblem(
    manifold: &ProductManifold,
    ranges: &[Range],
    scaled: &Scaled<'_>,
    starts: &[Vec<f64>],
    config: &TraversalConfig,
) -> Result<Subproblem> {
    let solves: Vec<Solve> = starts
        .iter()
        .map(|s| solve(manifold, ranges, scaled, s, config))
        .collect::<Result<_>>()?;
    let mut best: Option<usize> = None;
    for (i, s) in solves.iter().enumerate() {
        let value = |k: usize| solves[k].objectives[scaled.minimized];
        if s.status == SolveStatus::Converged && best.is_none_or(|b| value(i) < value(b)) {
            best = Some(i);
        }
    }
    Ok(Subproblem {
        minimized: scaled.minimized,
        caps: scaled.caps.to_vec(),
        solves,
        best,
    })
}

/// Traverses the front of `problem` (`objectives` of them) from `starts`.
pub fn traverse(
    manifold: &ProductManifold,
    problem: &dyn VectorObjective,
    objectives: usize,
    starts: &[Vec<f64>],
    config: &TraversalConfig,
    threads: Option<usize>,
) -> Result<Traversal> {
    let ranges = ranges(manifold)?;
    if objectives < 2 || config.primary >= objectives {
        return Err(MantraError::Validation(format!(
            "a Pareto traversal needs at least two objectives and a primary one among them; there \
are {objectives}"
        )));
    }
    if starts.is_empty() || starts.iter().any(|s| s.len() != ranges.len()) {
        return Err(MantraError::Validation(
            "a Pareto traversal needs a start with a value for every coordinate".into(),
        ));
    }
    if config.caps_per_objective == 0 || config.starts_per_subproblem == 0 {
        return Err(MantraError::Validation(
            "a Pareto traversal needs at least one cap per objective and one start per subproblem"
                .into(),
        ));
    }
    let others: Vec<usize> = (0..objectives).filter(|j| *j != config.primary).collect();
    config
        .caps_per_objective
        .checked_pow(others.len() as u32)
        .filter(|c| *c <= config.maximum_subproblems)
        .ok_or_else(|| {
            MantraError::Validation(format!(
                "{} caps on each of {} objectives are more than `maximum_subproblems` = {}",
                config.caps_per_objective,
                others.len(),
                config.maximum_subproblems
            ))
        })?;

    // Each objective alone, in units of its size at the first start that has a value.
    let sizes: Vec<f64> = starts
        .iter()
        .find_map(|s| problem.evaluate(s).ok())
        .map(|e| {
            e.objectives
                .iter()
                .map(|o| {
                    let size = o.value.abs();
                    if size.is_finite() && size > 0.0 {
                        size
                    } else {
                        1.0
                    }
                })
                .collect()
        })
        .unwrap_or_else(|| vec![1.0; objectives]);
    let uncapped = vec![None; objectives];
    let anchors: Vec<Subproblem> =
        mantra_exec::map_outer(mantra_exec::Axis::Candidate, threads, objectives, |k| {
            let scaled = Scaled {
                problem,
                minimized: k,
                caps: &uncapped,
                scales: &sizes,
                margin: config.constraint_margin,
            };
            subproblem(manifold, &ranges, &scaled, starts, config)
        })?
        .into_iter()
        .collect::<Result<_>>()?;
    let solutions: Vec<&Solve> = anchors.iter().filter_map(Subproblem::solution).collect();
    let extreme = |j: usize, pick: fn(f64, f64) -> f64, from: f64| {
        solutions.iter().map(|s| s.objectives[j]).fold(from, pick)
    };
    let unsolved: Vec<usize> = (0..objectives)
        .filter(|k| anchors[*k].best.is_none())
        .collect();
    if !unsolved.is_empty() {
        // Without every anchor there is no ideal and nadir to place the caps between.
        return Ok(Traversal {
            anchors,
            ideal: Vec::new(),
            nadir: Vec::new(),
            subproblems: Vec::new(),
            without_range: Vec::new(),
            incomplete: Some(format!(
                "no converged single-objective optimum for objective(s) {unsolved:?}: the caps \
have no range, and no subproblem was run"
            )),
        });
    }
    let ideal: Vec<f64> = (0..objectives)
        .map(|j| extreme(j, f64::min, f64::INFINITY))
        .collect();
    let nadir: Vec<f64> = (0..objectives)
        .map(|j| extreme(j, f64::max, f64::NEG_INFINITY))
        .collect();
    // An objective every anchor agrees on conflicts with none. The anchors are known to
    // `tolerance` of its size, so a range near that is their error and places no cap: scaled by
    // it, a constraint's own margin would be thousands of ranges wide.
    let without_range: Vec<usize> = (0..objectives)
        .filter(|j| nadir[*j] - ideal[*j] <= RESOLVED_RANGE * config.tolerance * sizes[*j])
        .collect();
    let scales: Vec<f64> = (0..objectives)
        .map(|j| {
            if without_range.contains(&j) {
                sizes[j]
            } else {
                nadir[j] - ideal[j]
            }
        })
        .collect();
    let capped: Vec<usize> = others
        .iter()
        .copied()
        .filter(|j| !without_range.contains(j))
        .collect();
    // With no cap to place, the primary objective's anchor is the front.
    let count = if capped.is_empty() {
        0
    } else {
        config.caps_per_objective.pow(capped.len() as u32)
    };
    let pool: Vec<Vec<f64>> = solutions
        .iter()
        .filter_map(|s| s.point.clone())
        .chain(starts.iter().cloned())
        .collect();
    let known: Vec<Option<VectorEvaluation>> =
        pool.iter().map(|x| problem.evaluate(x).ok()).collect();
    let subproblems: Vec<Subproblem> =
        mantra_exec::map_outer(mantra_exec::Axis::Candidate, threads, count, |index| {
            let mut caps = vec![None; objectives];
            let mut rest = index;
            for j in capped.iter().rev() {
                let step = rest % config.caps_per_objective + 1;
                rest /= config.caps_per_objective;
                let share = step as f64 / config.caps_per_objective as f64;
                caps[*j] = Some(ideal[*j] + share * (nadir[*j] - ideal[*j]));
            }
            // The starts nearest to this subproblem: least excess, then the lowest objective.
            let mut ranked: Vec<(f64, f64, usize)> = known
                .iter()
                .enumerate()
                .filter_map(|(i, e)| {
                    let e = e.as_ref()?;
                    let excess = caps
                        .iter()
                        .enumerate()
                        .filter_map(|(j, c)| c.map(|c| (e.objectives[j].value - c) / scales[j]))
                        .chain(e.constraints.iter().map(|c| c.value))
                        .fold(0.0, f64::max);
                    Some((excess, e.objectives[config.primary].value, i))
                })
                .collect();
            ranked.sort_by(|a, b| {
                a.0.total_cmp(&b.0)
                    .then(a.1.total_cmp(&b.1))
                    .then(a.2.cmp(&b.2))
            });
            let chosen: Vec<Vec<f64>> = ranked
                .iter()
                .take(config.starts_per_subproblem)
                .map(|(_, _, i)| pool[*i].clone())
                .collect();
            let scaled = Scaled {
                problem,
                minimized: config.primary,
                caps: &caps,
                scales: &scales,
                margin: config.constraint_margin,
            };
            subproblem(manifold, &ranges, &scaled, &chosen, config)
        })?
        .into_iter()
        .collect::<Result<_>>()?;
    Ok(Traversal {
        anchors,
        ideal,
        nadir,
        subproblems,
        without_range,
        incomplete: None,
    })
}

/// Why a member of a set is not in its nondominated archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DominatedBy {
    pub count: usize,
    /// The first dominating member.
    pub example: usize,
}

/// Whether `a` dominates `b`, every objective to be minimized: worse than `b` by no more than the
/// tolerance anywhere, better by more than it somewhere, and better in the sum of the objectives
/// over `scales`. With a zero tolerance the last condition follows from the others and this is
/// Pareto dominance; with a positive one it keeps the relation free of cycles, so that a finite
/// set always has a member no other dominates.
pub fn dominates(a: &[f64], b: &[f64], scales: &[f64], tolerance: f64) -> bool {
    let mut better = false;
    let mut sum = 0.0;
    for ((x, y), s) in a.iter().zip(b).zip(scales) {
        let difference = (x - y) / s;
        if difference > tolerance {
            return false;
        }
        better |= difference < -tolerance;
        sum += difference;
    }
    better && sum < 0.0
}

/// For each member, what dominates it (`None` for a member of the nondominated archive).
pub fn nondominated(
    costs: &[Vec<f64>],
    scales: &[f64],
    tolerance: f64,
) -> Vec<Option<DominatedBy>> {
    costs
        .iter()
        .map(|b| {
            let mut found: Option<DominatedBy> = None;
            for (i, a) in costs.iter().enumerate() {
                if dominates(a, b, scales, tolerance) {
                    found = Some(DominatedBy {
                        count: found.map_or(0, |f| f.count) + 1,
                        example: found.map_or(i, |f| f.example),
                    });
                }
            }
            found
        })
        .collect()
}

/// The member each member repeats: the first one whose every coordinate lies within `tolerance` of
/// its own, as fractions of `widths`; its own index where it repeats none.
pub fn duplicates(points: &[Vec<f64>], widths: &[f64], tolerance: f64) -> Vec<usize> {
    let mut first: Vec<usize> = Vec::with_capacity(points.len());
    for (i, p) in points.iter().enumerate() {
        let same = (0..i).find(|k| {
            first[*k] == *k
                && points[*k].len() == p.len()
                && points[*k]
                    .iter()
                    .zip(p)
                    .zip(widths)
                    .all(|((a, b), w)| (a - b).abs() <= tolerance * w)
        });
        first.push(same.unwrap_or(i));
    }
    first
}
