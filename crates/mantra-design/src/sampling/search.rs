//! The search over designs (issues #45, #49): per branch, a multi-start Riemannian trust region on
//! the branch's chart (`rtr_core`, the chart's Jacobian and curvature exact), the criterion's
//! gradient from the problem, and a Hessian model in the chart coordinates; the comparators (an
//! exhaustive grid over the searched times and a Euclidean search in the natural times); and the
//! boundary diagnostics of a design.

use std::cell::RefCell;

use mantra_engine::rng::KeyedRng;
use mantra_fit::rtr_core::{
    minimize_on_manifold, ManifoldObjective, MetricFrame, ObjectiveEvaluation, RtrCoreConfig,
    RtrCoreIteration, RtrCoreReason,
};
use mantra_manifolds::{ManifoldFactor, ProductManifold, ProductPoint, ProductPointFactor};
use mantra_types::Result;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::problem::{Evaluation, Problem};
use super::request::{HessianModel, NamedDesign, SearchSpec};
use super::space::{Branch, BranchChart, DesignPoint, DesignSpace};

/// One start of one branch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StartResult {
    pub index: usize,
    pub label: String,
    pub start: NamedDesign,
    pub start_value: Option<f64>,
    pub final_design: NamedDesign,
    pub final_value: Option<f64>,
    pub converged: bool,
    pub reason: String,
    pub gradient_norm: f64,
    pub optimizer_evaluations: usize,
    pub trace: Vec<RtrCoreIteration>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

/// One branch's search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BranchResult {
    pub branch: Branch,
    /// The searched coordinates, in natural order.
    pub coordinates: Vec<String>,
    pub starts: Vec<StartResult>,
    /// The start the branch's best design came from, when any start was evaluable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_start: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_value: Option<f64>,
    /// Starts whose final value is within `1e-6 (1 + |best|)` of the best.
    pub agreeing_starts: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

/// The trust-region objective: minus the search value over the chart's natural coordinates.
pub(crate) struct Objective<'a, 'b> {
    pub problem: &'a Problem<'b>,
    pub hessian_problem: Option<&'a Problem<'b>>,
    pub space: &'a DesignSpace,
    pub chart: &'a BranchChart,
    pub hessian_model: &'a HessianModel,
    pub evaluations: RefCell<usize>,
    pub failures: RefCell<usize>,
    /// Exact designs only (integer sizes).
    pub exact: bool,
}

impl Objective<'_, '_> {
    fn natural_gradient(&self, problem: &Problem<'_>, point: &DesignPoint) -> Option<Vec<f64>> {
        let e = problem.evaluate(point, &self.chart.searched_times(), true);
        e.search_value?;
        Some(
            self.chart
                .natural_gradient(&e.d_times, &e.d_sizes)
                .into_iter()
                .map(|v| -v)
                .collect(),
        )
    }

    fn feasible(&self, point: &DesignPoint) -> std::result::Result<(), String> {
        self.space
            .check(point, self.exact)
            .map_err(|e| e.to_string())
    }

    /// The chart gradient `J^T g` at a chart coordinate vector.
    fn chart_gradient(&self, problem: &Problem<'_>, z: &[f64]) -> Option<Vec<f64>> {
        let point = ProductPoint::from_coordinates(&self.chart.manifold, z).ok()?;
        let (natural, jacobian) = point
            .natural_and_coordinate_jacobian(&self.chart.manifold)
            .ok()?;
        let design = self.chart.point(&natural);
        self.feasible(&design).ok()?;
        let g = self.natural_gradient(problem, &design)?;
        let d = z.len();
        Some(
            (0..d)
                .map(|j| (0..g.len()).map(|i| jacobian[i][j] * g[i]).sum())
                .collect(),
        )
    }
}

impl ManifoldObjective for Objective<'_, '_> {
    fn evaluate(&mut self, natural: &[f64]) -> Result<ObjectiveEvaluation> {
        let point = self.chart.point(natural);
        *self.evaluations.borrow_mut() += 1;
        if let Err(note) = self.feasible(&point) {
            return Ok(ObjectiveEvaluation {
                value: None,
                feasible: false,
                gradient: Vec::new(),
                hessian: None,
                metric: None,
                note: Some(note),
            });
        }
        let e: Evaluation = self
            .problem
            .evaluate(&point, &self.chart.searched_times(), true);
        let Some(value) = e.search_value else {
            *self.failures.borrow_mut() += 1;
            return Ok(ObjectiveEvaluation {
                value: None,
                feasible: true,
                gradient: Vec::new(),
                hessian: None,
                metric: None,
                note: e.message,
            });
        };
        let gradient = self
            .chart
            .natural_gradient(&e.d_times, &e.d_sizes)
            .into_iter()
            .map(|v| -v)
            .collect();
        Ok(ObjectiveEvaluation {
            value: Some(-value),
            feasible: true,
            gradient,
            hessian: None,
            metric: None,
            note: e
                .tie
                .then(|| "a tie between worlds at the aggregate".into()),
        })
    }

    fn chart_hessian(
        &mut self,
        manifold: &ProductManifold,
        point: &ProductPoint,
    ) -> Result<Option<Vec<Vec<f64>>>> {
        let problem = match self.hessian_model {
            HessianModel::Identity => return Ok(None),
            HessianModel::GradientDifference => self.problem,
            HessianModel::FirstOrderCriterion { .. } => self
                .hessian_problem
                .expect("built with its first-order problem"),
        };
        let z = point.to_coordinates(manifold)?;
        let d = z.len();
        let h = 1e-4;
        let mut hessian = vec![vec![0.0; d]; d];
        for j in 0..d {
            let mut up = z.clone();
            up[j] += h;
            let mut down = z.clone();
            down[j] -= h;
            let (Some(gu), Some(gd)) = (
                self.chart_gradient(problem, &up),
                self.chart_gradient(problem, &down),
            ) else {
                return Ok(None);
            };
            for (i, row) in hessian.iter_mut().enumerate() {
                row[j] = (gu[i] - gd[i]) / (2.0 * h);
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

/// The starts of a branch: the baseline (when it lies in the branch's chart), the chart's centre,
/// then keyed random chart coordinates.
pub(crate) fn starts(
    space: &DesignSpace,
    chart: &BranchChart,
    baseline: Option<&DesignPoint>,
    spec: &SearchSpec,
    branch: &str,
) -> Vec<(String, ProductPoint)> {
    let mut out = Vec::new();
    // Under a budget, the allocation that spends least: every group at its floor and the rest of the
    // subjects in the cheapest group (the baseline's times, projected into the chart).
    if let (Some(_), Some(allocation), Some(baseline)) =
        (&space.budget, &space.allocation, baseline)
    {
        let mut point = baseline.clone();
        let total = allocation.total_subjects as f64;
        let floors: Vec<f64> = space.groups.iter().map(|g| g.min_size as f64).collect();
        let cheapest = (0..space.groups.len())
            .min_by(|&a, &b| {
                space
                    .subject_cost(baseline, a)
                    .partial_cmp(&space.subject_cost(baseline, b))
                    .unwrap()
                    .then(a.cmp(&b))
            })
            .unwrap_or(0);
        for (g, group) in point.groups.iter_mut().enumerate() {
            group.size = floors[g];
        }
        point.groups[cheapest].size += total - floors.iter().sum::<f64>();
        if let Some(start) = chart.project(&point) {
            out.push(("cheapest_allocation".into(), start));
        }
    }
    if let Some(baseline) = baseline {
        match chart.product_point(baseline) {
            Some(point) => out.push(("baseline".into(), point)),
            None => {
                if let Some(point) = chart.project(baseline) {
                    out.push(("projected_baseline".into(), point));
                }
            }
        }
    }
    if let Ok(centre) = chart.centre() {
        out.push(("chart_centre".into(), centre));
    }
    let d = chart.manifold.total_coordinate_dimension();
    let mut i = 0;
    while out.len() < spec.starts.max(1) {
        i += 1;
        let mut rng = KeyedRng::new(spec.seed, Some(branch), i, "design", "start");
        let z: Vec<f64> = (0..d)
            .map(|_| spec.start_spread * rng.sample_standard_normal())
            .collect();
        if let Ok(point) = ProductPoint::from_coordinates(&chart.manifold, &z) {
            out.push((format!("random_{i}"), point));
        }
        if i > 10 * spec.starts.max(1) {
            break;
        }
    }
    out.truncate(spec.starts.max(1));
    out
}

fn natural(manifold: &ProductManifold, point: &ProductPoint) -> Vec<f64> {
    point
        .natural_and_coordinate_jacobian(manifold)
        .map(|(n, _)| n)
        .unwrap_or_default()
}

/// The criterion at a design the space admits; `None` for an infeasible design (it is never a
/// branch's best, whatever value its information would give).
pub(crate) fn feasible_value(
    problem: &Problem<'_>,
    space: &DesignSpace,
    point: &DesignPoint,
    exact: bool,
) -> Option<f64> {
    space.check(point, exact).ok()?;
    problem.evaluate(point, &[], false).value
}

/// Searches one branch from every start.
#[allow(clippy::too_many_arguments)]
pub(crate) fn search_branch(
    problem: &Problem<'_>,
    hessian_problem: Option<&Problem<'_>>,
    space: &DesignSpace,
    branch: &Branch,
    baseline: Option<&DesignPoint>,
    spec: &SearchSpec,
    exact: bool,
    template: Option<&DesignPoint>,
) -> (BranchResult, Option<DesignPoint>) {
    let mut chart = match space.chart(branch) {
        Ok(chart) => chart,
        Err(e) => {
            return (
                BranchResult {
                    branch: branch.clone(),
                    coordinates: Vec::new(),
                    starts: Vec::new(),
                    best_start: None,
                    best_value: None,
                    agreeing_starts: 0,
                    failure: Some(e.to_string()),
                },
                None,
            )
        }
    };
    if exact {
        // An exact design holds its sizes: drop the allocation factor, keep the template's sizes.
        let keep: Vec<usize> = (0..chart.maps.len())
            .filter(|&i| !matches!(chart.maps[i], super::space::FactorMap::Allocation { .. }))
            .collect();
        chart.manifold = ProductManifold::new(
            keep.iter()
                .map(|&i| chart.manifold.factors[i].clone())
                .collect(),
        );
        chart.maps = keep.iter().map(|&i| chart.maps[i].clone()).collect();
        chart.labels.retain(|l| !l.ends_with(":weight"));
    }
    if let Some(template) = template {
        for (g, t) in chart.template.groups.iter_mut().zip(&template.groups) {
            g.size = t.size;
        }
    }
    let config = RtrCoreConfig {
        max_iterations: spec.max_iterations,
        gradient_tolerance: spec.gradient_tolerance,
        metric_frame: MetricFrame::Chart,
        ..RtrCoreConfig::default()
    };
    let mut results = Vec::new();
    let mut best: Option<(usize, f64, DesignPoint)> = None;
    if chart.manifold.factors.is_empty() {
        // Nothing to search: the branch's design is fixed.
        let point = chart.template.clone();
        let value = feasible_value(problem, space, &point, exact);
        results.push(StartResult {
            index: 0,
            label: "fixed".into(),
            start: space.to_named(&point, "fixed"),
            start_value: value,
            final_design: space.to_named(&point, "fixed"),
            final_value: value,
            converged: value.is_some(),
            reason: "nothing_to_search".into(),
            gradient_norm: 0.0,
            optimizer_evaluations: 1,
            trace: Vec::new(),
            failure: None,
        });
        if let Some(v) = value {
            best = Some((0, v, point));
        }
    } else {
        for (index, (label, start)) in starts(space, &chart, baseline, spec, &branch.id)
            .into_iter()
            .enumerate()
        {
            let start_point = chart.point(&natural(&chart.manifold, &start));
            let start_value = feasible_value(problem, space, &start_point, exact);
            let mut objective = Objective {
                problem,
                hessian_problem,
                space,
                chart: &chart,
                hessian_model: &spec.hessian_model,
                evaluations: RefCell::new(0),
                failures: RefCell::new(0),
                exact,
            };
            let outcome = minimize_on_manifold(&chart.manifold, &mut objective, &start, &config);
            let result = match outcome {
                Ok(result) => {
                    let final_point = chart.point(&result.natural);
                    let final_value = feasible_value(problem, space, &final_point, exact);
                    let converged = result.converged
                        && matches!(
                            result.reason,
                            RtrCoreReason::GradientTolerance | RtrCoreReason::ObjectivePlateau
                        );
                    if let Some(v) = final_value {
                        if best.as_ref().is_none_or(|b| v > b.1) {
                            best = Some((index, v, final_point.clone()));
                        }
                    }
                    StartResult {
                        index,
                        label,
                        start: space.to_named(&start_point, "start"),
                        start_value,
                        final_design: space.to_named(&final_point, "final"),
                        final_value,
                        converged,
                        reason: format!("{:?}", result.reason),
                        gradient_norm: result.gradient_norm,
                        optimizer_evaluations: result.evaluations,
                        trace: result.iterations,
                        failure: result.detail,
                    }
                }
                Err(error) => StartResult {
                    index,
                    label,
                    start: space.to_named(&start_point, "start"),
                    start_value,
                    final_design: space.to_named(&start_point, "final"),
                    final_value: start_value,
                    converged: false,
                    reason: "error".into(),
                    gradient_norm: f64::NAN,
                    optimizer_evaluations: *objective.evaluations.borrow(),
                    trace: Vec::new(),
                    failure: Some(error.to_string()),
                },
            };
            results.push(result);
        }
    }
    let agreeing = best.as_ref().map_or(0, |(_, b, _)| {
        results
            .iter()
            .filter(|s| {
                s.final_value
                    .is_some_and(|v| (v - b).abs() <= 1e-6 * (1.0 + b.abs()))
            })
            .count()
    });
    let coordinates = chart.labels.clone();
    (
        BranchResult {
            branch: branch.clone(),
            coordinates,
            starts: results,
            best_start: best.as_ref().map(|b| b.0),
            best_value: best.as_ref().map(|b| b.1),
            agreeing_starts: agreeing,
            failure: None,
        },
        best.map(|b| b.2),
    )
}

/// The grid comparator's result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GridComparison {
    pub grid_points: usize,
    pub combinations: usize,
    pub evaluated: usize,
    pub not_evaluable: usize,
    pub infeasible: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best: Option<NamedDesign>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_value: Option<f64>,
    /// `Phi(selected) - Phi(best grid design)`: `>= 0` up to tolerance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_minus_best: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped: Option<String>,
    /// `comparators.retain_grid` only (issue #372): every candidate the comparator met.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<SamplingTimeGrid>,
    /// `comparators.dose_axis` only (issue #429): the kept grid at each declared dose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dose_grid: Option<DoseTimeGrid>,
}

/// The grid comparator's kept grid at each declared dose (issue #429): one slice per dose, in the
/// axis's order, each the grid the design gives with every template dose at that amount, or the
/// named reason it has none. Every slice has the template grid's time axes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DoseTimeGrid {
    /// The amounts' unit: the template's amount unit.
    pub unit: String,
    pub slices: Vec<DoseGridSlice>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DoseGridSlice {
    pub amount: f64,
    pub state: DoseSliceState,
}

/// A dose's grid, or why it has none.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum DoseSliceState {
    Kept {
        grid: SamplingTimeGrid,
    },
    /// The design at this dose did not run, or kept no grid.
    Failed {
        reason: String,
    },
}

/// The grid comparator's candidates, kept (issue #372): one axis per searched time, each at the
/// comparator's interior times, and every candidate at its row-major index over the axes (the last
/// axis fastest, [`crate::DECISION_GRID_ORDER`]). Only ordered selections are candidates (times
/// within one endpoint sequence strictly increase), so an index the list does not hold is not a
/// design; each candidate held is a value or a named reason it has none.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SamplingTimeGrid {
    /// Always [`crate::DECISION_GRID_ORDER`].
    pub order: String,
    pub axes: Vec<SamplingTimeAxis>,
    pub candidates: Vec<SamplingGridCandidate>,
}

/// A searched time: its group and sample, and the times it takes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SamplingTimeAxis {
    pub group: String,
    pub sample: String,
    pub values: Vec<f64>,
}

/// A kept candidate. (Not `deny_unknown_fields`: serde cannot combine it with the flattened
/// state, which then reads its own tag as unknown; the state itself denies unknown fields.)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SamplingGridCandidate {
    /// The candidate's row-major index over the axes.
    pub index: usize,
    #[serde(flatten)]
    pub state: SamplingGridState,
}

/// A candidate's criterion (the design's aggregate value, the one the comparator ranks), or why
/// it has none.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum SamplingGridState {
    Evaluated {
        value: f64,
    },
    /// The design breaks a window, spacing, horizon or budget constraint; never evaluated.
    Infeasible {
        reason: String,
    },
    NotEvaluable {
        reason: String,
    },
}

impl SamplingTimeGrid {
    /// The value index on each axis of candidate `index`.
    pub fn coordinates(&self, index: usize) -> Vec<usize> {
        let mut rest = index;
        let mut out = vec![0; self.axes.len()];
        for (k, axis) in self.axes.iter().enumerate().rev() {
            out[k] = rest % axis.values.len();
            rest /= axis.values.len();
        }
        out
    }
}

/// Exhaustive search over `grid_points` equally spaced interior times of the horizon for every
/// searched time of `branch` (sizes as in `sizes`), each combination checked for feasibility.
pub(crate) fn grid_comparator(
    problem: &Problem<'_>,
    space: &DesignSpace,
    branch: &Branch,
    sizes: &DesignPoint,
    grid_points: usize,
    limit: usize,
    retain: bool,
) -> GridComparison {
    let mut out = GridComparison {
        grid_points,
        combinations: 0,
        evaluated: 0,
        not_evaluable: 0,
        infeasible: 0,
        best: None,
        best_value: None,
        selected_minus_best: None,
        skipped: None,
        grid: None,
        dose_grid: None,
    };
    let Ok(chart) = space.chart(branch) else {
        out.skipped = Some("the branch has no chart".into());
        return out;
    };
    let searched = chart.searched_times();
    if searched.is_empty() || grid_points == 0 {
        out.skipped = Some("nothing to search on a grid".into());
        return out;
    }
    let h = space.horizon;
    let axis: Vec<f64> = (1..=grid_points)
        .map(|i| h.start + (h.end - h.start) * i as f64 / (grid_points + 1) as f64)
        .collect();
    // Times within one endpoint sequence are increasing: count ordered selections per run.
    let total = (axis.len() as f64).powi(searched.len() as i32);
    if total > limit as f64 * 1e3 {
        out.skipped = Some(format!(
            "{} searched times on {grid_points} grid points is beyond the comparator's limit",
            searched.len()
        ));
        return out;
    }
    let mut template = chart.template.clone();
    for (g, s) in template.groups.iter_mut().zip(&sizes.groups) {
        g.size = s.size;
    }
    let mut best: Option<(f64, DesignPoint)> = None;
    let mut index = vec![0usize; searched.len()];
    let n = axis.len();
    let mut grid = retain.then(|| SamplingTimeGrid {
        order: crate::DECISION_GRID_ORDER.to_string(),
        axes: searched
            .iter()
            .map(|&(g, s)| SamplingTimeAxis {
                group: space.groups[g].id.clone(),
                sample: space.groups[g].samples[s].id.clone(),
                values: axis.clone(),
            })
            .collect(),
        candidates: Vec::new(),
    });
    loop {
        // Only strictly increasing selections within a group's endpoint sequence are candidates.
        let mut point = template.clone();
        for (k, &(g, s)) in searched.iter().enumerate() {
            point.groups[g].times[s] = Some(axis[index[k]]);
        }
        let ordered = searched.windows(2).enumerate().all(|(k, w)| {
            let same_sequence = w[0].0 == w[1].0
                && space.groups[w[0].0]
                    .sequences
                    .iter()
                    .any(|seq| seq.contains(&w[0].1) && seq.contains(&w[1].1));
            !same_sequence || index[k] < index[k + 1]
        });
        if ordered {
            out.combinations += 1;
            if out.combinations > limit {
                out.skipped = Some(format!("more than {limit} ordered combinations"));
                out.best = None;
                out.best_value = None;
                return out;
            }
            let state = if let Err(error) = space.check(&point, false) {
                out.infeasible += 1;
                SamplingGridState::Infeasible {
                    reason: error.to_string(),
                }
            } else {
                out.evaluated += 1;
                let evaluation = problem.evaluate(&point, &[], false);
                match evaluation.value {
                    Some(v) => {
                        if best.as_ref().is_none_or(|b| v > b.0) {
                            best = Some((v, point));
                        }
                        SamplingGridState::Evaluated { value: v }
                    }
                    None => {
                        out.not_evaluable += 1;
                        SamplingGridState::NotEvaluable {
                            reason: evaluation
                                .message
                                .unwrap_or_else(|| "the design is not evaluable".into()),
                        }
                    }
                }
            };
            if let Some(grid) = grid.as_mut() {
                let at = index.iter().fold(0, |at, &i| at * n + i);
                grid.candidates
                    .push(SamplingGridCandidate { index: at, state });
            }
        }
        // Next index (odometer).
        let mut k = searched.len();
        loop {
            if k == 0 {
                if let Some((v, p)) = best {
                    out.best_value = Some(v);
                    out.best = Some(space.to_named(&p, "grid_best"));
                }
                out.grid = grid;
                return out;
            }
            k -= 1;
            index[k] += 1;
            if index[k] < n {
                break;
            }
            index[k] = 0;
        }
    }
}

/// The Euclidean comparator: the trust region on the identity chart of the searched natural
/// times (a trial outside the feasible set is refused, never projected), from the same starts.
pub(crate) fn euclidean_comparator(
    problem: &Problem<'_>,
    space: &DesignSpace,
    branch: &Branch,
    baseline: Option<&DesignPoint>,
    spec: &SearchSpec,
) -> Option<BranchResult> {
    let chart = space.chart(branch).ok()?;
    let searched = chart.searched_times();
    if searched.is_empty() {
        return None;
    }
    let to_point = |natural: &[f64]| {
        let mut point = chart.template.clone();
        for (k, &(g, s)) in searched.iter().enumerate() {
            point.groups[g].times[s] = Some(natural[k]);
        }
        point
    };
    struct Flat<'a, 'b, F: Fn(&[f64]) -> DesignPoint> {
        problem: &'a Problem<'b>,
        space: &'a DesignSpace,
        to_point: F,
        searched: Vec<(usize, usize)>,
    }
    impl<F: Fn(&[f64]) -> DesignPoint> ManifoldObjective for Flat<'_, '_, F> {
        fn evaluate(&mut self, natural: &[f64]) -> Result<ObjectiveEvaluation> {
            let point = (self.to_point)(natural);
            if let Err(e) = self.space.check(&point, false) {
                return Ok(ObjectiveEvaluation {
                    value: None,
                    feasible: false,
                    gradient: Vec::new(),
                    hessian: None,
                    metric: None,
                    note: Some(e.to_string()),
                });
            }
            let e = self.problem.evaluate(&point, &self.searched, true);
            let Some(value) = e.search_value else {
                return Ok(ObjectiveEvaluation {
                    value: None,
                    feasible: true,
                    gradient: Vec::new(),
                    hessian: None,
                    metric: None,
                    note: e.message,
                });
            };
            Ok(ObjectiveEvaluation {
                value: Some(-value),
                feasible: true,
                gradient: self
                    .searched
                    .iter()
                    .map(|&(g, s)| -e.d_times[g][s])
                    .collect(),
                hessian: None,
                metric: None,
                note: None,
            })
        }
    }
    let manifold = ProductManifold::new(vec![ManifoldFactor::Real {
        dimension: searched.len(),
    }]);
    let config = RtrCoreConfig {
        max_iterations: spec.max_iterations,
        gradient_tolerance: spec.gradient_tolerance,
        metric_frame: MetricFrame::Chart,
        initial_radius: 0.1 * (space.horizon.end - space.horizon.start)
            / (searched.len() as f64).sqrt(),
        ..RtrCoreConfig::default()
    };
    let mut results = Vec::new();
    let mut best: Option<(usize, f64)> = None;
    for (index, (label, start)) in starts(space, &chart, baseline, spec, &branch.id)
        .into_iter()
        .enumerate()
    {
        let start_point = chart.point(&natural(&chart.manifold, &start));
        let x0: Vec<f64> = searched
            .iter()
            .map(|&(g, s)| start_point.groups[g].times[s].unwrap())
            .collect();
        let mut objective = Flat {
            problem,
            space,
            to_point,
            searched: searched.clone(),
        };
        let point = ProductPoint {
            factors: vec![ProductPointFactor::Real(x0)],
        };
        let start_value = feasible_value(problem, space, &start_point, false);
        match minimize_on_manifold(&manifold, &mut objective, &point, &config) {
            Ok(result) => {
                let final_point = to_point(&result.natural);
                let final_value = feasible_value(problem, space, &final_point, false);
                if let Some(v) = final_value {
                    if best.is_none_or(|b| v > b.1) {
                        best = Some((index, v));
                    }
                }
                results.push(StartResult {
                    index,
                    label,
                    start: space.to_named(&start_point, "start"),
                    start_value,
                    final_design: space.to_named(&final_point, "final"),
                    final_value,
                    converged: result.converged,
                    reason: format!("{:?}", result.reason),
                    gradient_norm: result.gradient_norm,
                    optimizer_evaluations: result.evaluations,
                    trace: result.iterations,
                    failure: result.detail,
                });
            }
            Err(e) => results.push(StartResult {
                index,
                label,
                start: space.to_named(&start_point, "start"),
                start_value,
                final_design: space.to_named(&start_point, "final"),
                final_value: start_value,
                converged: false,
                reason: "error".into(),
                gradient_norm: f64::NAN,
                optimizer_evaluations: 0,
                trace: Vec::new(),
                failure: Some(e.to_string()),
            }),
        }
    }
    let agreeing = best.map_or(0, |(_, b)| {
        results
            .iter()
            .filter(|s| {
                s.final_value
                    .is_some_and(|v| (v - b).abs() <= 1e-6 * (1.0 + b.abs()))
            })
            .count()
    });
    Some(BranchResult {
        branch: branch.clone(),
        coordinates: chart
            .labels
            .iter()
            .filter(|l| !l.ends_with(":weight"))
            .cloned()
            .collect(),
        starts: results,
        best_start: best.map(|b| b.0),
        best_value: best.map(|b| b.1),
        agreeing_starts: agreeing,
        failure: None,
    })
}

/// One constraint of a design at its searched times.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BoundaryConstraint {
    /// `horizon_start:<sample>`, `horizon_end:<sample>`, `window_start:<sample>`,
    /// `window_end:<sample>` or `spacing:<sample>..<sample>`.
    pub label: String,
    /// The slack: the distance to the constraint (minus the spacing, for a spacing constraint).
    pub gap: f64,
    pub gap_fraction_of_horizon: f64,
    pub active: bool,
    /// `dPhi / d(closing the gap)`; positive means the criterion still increases into the
    /// constraint, so an active constraint with a positive derivative is a boundary supremum.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub closing_derivative: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BoundaryDiagnostics {
    pub active_gap_fraction: f64,
    /// A closing derivative above this (`1e-6` of the largest closing derivative, and of one) is a
    /// press; below it, rounding.
    pub pressing_threshold: f64,
    pub constraints: Vec<BoundaryConstraint>,
    pub active: Vec<String>,
    /// Active constraints the criterion presses into: the value is a supremum on the open design
    /// space, not an interior optimum.
    pub pressing: Vec<String>,
}

/// A constraint is reported active when its slack is below this fraction of the horizon; a
/// recorded definition, not a tolerance on optimality.
pub const ACTIVE_GAP_FRACTION: f64 = 0.01;

/// A closing derivative presses only above this fraction of the largest one (and of one).
pub const PRESSING_FRACTION: f64 = 1e-6;

/// The boundary diagnostics of `point` from the gradient `d_times`.
pub(crate) fn boundary(
    space: &DesignSpace,
    point: &DesignPoint,
    d_times: Option<&[Vec<f64>]>,
) -> BoundaryDiagnostics {
    let h = space.horizon;
    let span = h.end - h.start;
    let mut constraints = Vec::new();
    let mut push = |label: String, gap: f64, closing: Option<f64>| {
        let fraction = gap / span;
        constraints.push(BoundaryConstraint {
            label,
            gap,
            gap_fraction_of_horizon: fraction,
            active: fraction < ACTIVE_GAP_FRACTION,
            closing_derivative: closing,
        });
    };
    for (gi, (g, p)) in space.groups.iter().zip(&point.groups).enumerate() {
        let d = |s: usize| d_times.map(|d| d[gi][s]);
        for (si, s) in g.samples.iter().enumerate() {
            let Some(t) = p.times[si] else { continue };
            if s.role == super::request::SampleRole::Fixed {
                continue;
            }
            push(
                format!("horizon_start:{}", s.id),
                t - h.start,
                d(si).map(|v| -v),
            );
            push(format!("horizon_end:{}", s.id), h.end - t, d(si));
            if let Some(w) = s.windows.iter().find(|w| t > w.0 && t < w.1) {
                push(format!("window_start:{}", s.id), t - w.0, d(si).map(|v| -v));
                push(format!("window_end:{}", s.id), w.1 - t, d(si));
            }
        }
        for seq in &g.sequences {
            let included: Vec<usize> = seq
                .iter()
                .copied()
                .filter(|&i| p.times[i].is_some())
                .collect();
            for w in included.windows(2) {
                let (a, b) = (w[0], w[1]);
                let fixed = |i: usize| g.samples[i].role == super::request::SampleRole::Fixed;
                if fixed(a) && fixed(b) {
                    continue;
                }
                let gap = p.times[b].unwrap() - p.times[a].unwrap() - g.min_spacing;
                let closing = d_times.map(|_| {
                    let da = if fixed(a) { 0.0 } else { d(a).unwrap() };
                    let db = if fixed(b) { 0.0 } else { d(b).unwrap() };
                    let movers = (!fixed(a)) as u8 + (!fixed(b)) as u8;
                    (da - db) / movers.max(1) as f64
                });
                push(
                    format!("spacing:{}..{}", g.samples[a].id, g.samples[b].id),
                    gap,
                    closing,
                );
            }
        }
    }
    // A closing derivative is a press only above rounding: `1e-6` of the largest one (and of one).
    let threshold = PRESSING_FRACTION
        * constraints
            .iter()
            .filter_map(|c| c.closing_derivative.map(f64::abs))
            .fold(1.0_f64, f64::max);
    let labels = |pressing: bool| {
        constraints
            .iter()
            .filter(|c| {
                c.active && (!pressing || c.closing_derivative.is_some_and(|d| d > threshold))
            })
            .map(|c| c.label.clone())
            .collect()
    };
    BoundaryDiagnostics {
        active_gap_fraction: ACTIVE_GAP_FRACTION,
        pressing_threshold: threshold,
        active: labels(false),
        pressing: labels(true),
        constraints,
    }
}
