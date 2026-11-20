//! NPAG's adaptive grid (issue #304, `docs/extended-inference.md` section 6, "The adaptive grid";
//! Yamada et al. 2021, Algorithms 1 to 3).
//!
//! Each cycle solves the fixed-grid problem on the current points ([`super::interior_point`]),
//! condenses to the points whose weight exceeds `condensation x` the largest and solves again
//! (the change in the log-likelihood from pruning is reported), then expands: for each kept point
//! and each effect `d`, the daughters `eta +- eps (b_d - a_d) e_d` that lie in the box and are at
//! least `minimum_distance` from every point in the normalized L1 distance
//! `sum_d |delta_d| / (b_d - a_d)`. Only the daughters are evaluated; every kept point's column is
//! carried.
//!
//! **The precision schedule.** Where a cycle's log-likelihood changed by at most
//! `likelihood_tolerance` and `eps` exceeds `eps_floor`, `eps` halves. When `eps` reaches the
//! floor, the log-likelihood is compared with the one at the previous such point: within
//! `restart_tolerance` the search stops (`converged_grid`); otherwise `eps` resets to its start and
//! the search continues. `cycle_budget` is the named budget stop.
//!
//! **Failures.** A point whose evaluation failed for any subject is recorded with its reason, and
//! is never weighted or expanded. A subject with no positive likelihood at any point that did not
//! fail is refused by name.
//!
//! Every point carries a stable id, assigned in the order points are made; a cycle's daughters are
//! made in the order of their parents' ids, effect by effect, `+` before `-`, so the grid is a
//! function of the evaluations alone.

use mantra_engine::support_likelihood::{FailedSupportPoint, SupportBox, SupportLikelihoods};
use mantra_types::{MantraError, ReductionOrder, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::interior_point::{
    scale_rows, solve_fixed_grid, FixedGridSolution, InteriorPointSettings,
};

/// The adaptive grid's declared settings; the defaults are the paper's.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct GridSettings {
    /// `eps`'s starting value, as a fraction of each effect's box width (0.2).
    pub initial_eps: f64,
    /// `Delta_e`, the floor `eps` halves to (1e-4).
    pub eps_floor: f64,
    /// `Delta_L`, the change in the log-likelihood under which `eps` halves (1e-4).
    pub likelihood_tolerance: f64,
    /// `Delta_F`, the change between two floors under which the search stops (1e-2).
    pub restart_tolerance: f64,
    /// `Delta_D`, the least normalized L1 distance of a daughter from every point (1e-4).
    pub minimum_distance: f64,
    /// `Delta_lambda`, the fraction of the largest weight a point must exceed to be kept (1e-3).
    pub condensation: f64,
    /// The cycles allowed before the named budget stop.
    pub max_cycles: usize,
}

impl Default for GridSettings {
    fn default() -> Self {
        Self {
            initial_eps: 0.2,
            eps_floor: 1e-4,
            likelihood_tolerance: 1e-4,
            restart_tolerance: 1e-2,
            minimum_distance: 1e-4,
            condensation: 1e-3,
            max_cycles: 1000,
        }
    }
}

impl GridSettings {
    pub fn validate(&self) -> Result<()> {
        let positive = |name: &str, value: f64| {
            if value.is_finite() && value > 0.0 {
                Ok(())
            } else {
                Err(MantraError::Validation(format!(
                    "npag grid: {name} must be positive and finite, got {value}"
                )))
            }
        };
        positive("initial_eps", self.initial_eps)?;
        positive("eps_floor", self.eps_floor)?;
        positive("likelihood_tolerance", self.likelihood_tolerance)?;
        positive("restart_tolerance", self.restart_tolerance)?;
        positive("minimum_distance", self.minimum_distance)?;
        if !(self.condensation > 0.0 && self.condensation < 1.0) {
            return Err(MantraError::Validation(format!(
                "npag grid: condensation must lie in (0, 1), got {}",
                self.condensation
            )));
        }
        if self.eps_floor >= self.initial_eps {
            return Err(MantraError::Validation(format!(
                "npag grid: eps_floor {} must be below initial_eps {}",
                self.eps_floor, self.initial_eps
            )));
        }
        if self.max_cycles == 0 {
            return Err(MantraError::Validation(
                "npag grid: max_cycles must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// How the adaptive search stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GridStop {
    /// Two successive floors of `eps` within `restart_tolerance`.
    ConvergedGrid,
    CycleBudget,
}

/// One cycle of the search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GridCycle {
    pub cycle: usize,
    /// `eps` the cycle's expansion used.
    pub eps: f64,
    /// Points solved over (failed points left out), and kept by the condensation.
    pub points: usize,
    pub kept: usize,
    /// The log-likelihood on every point, on the kept points, and their difference (the pruning's
    /// cost, at most rounding when the condensation removes only zero weights).
    pub log_likelihood: f64,
    pub condensed_log_likelihood: f64,
    pub pruning_change: f64,
    /// Daughters made and, of them, failed.
    pub daughters: usize,
    pub failed_daughters: usize,
    pub interior_point_iterations: usize,
}

/// A support point: its stable id and coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SupportPoint {
    pub id: usize,
    pub eta: Vec<f64>,
}

/// A failed point and why.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FailedPoint {
    pub id: usize,
    pub eta: Vec<f64>,
    pub failure: FailedSupportPoint,
}

/// The search's outcome: the last cycle's condensed support and its solution.
#[derive(Debug, Clone, PartialEq)]
pub struct GridOutcome {
    pub support: Vec<SupportPoint>,
    /// `ln Psi` on the support, a row per subject.
    pub log_psi: Vec<Vec<f64>>,
    pub solution: FixedGridSolution,
    pub stop: GridStop,
    pub cycles: Vec<GridCycle>,
    pub failed: Vec<FailedPoint>,
    /// Points evaluated over the search.
    pub evaluated: usize,
}

/// The current points: their ids, coordinates and columns.
struct Grid {
    points: Vec<SupportPoint>,
    /// A row per subject, a column per point.
    log_psi: Vec<Vec<f64>>,
}

impl Grid {
    fn keep(&self, columns: &[usize]) -> Self {
        Self {
            points: columns.iter().map(|&k| self.points[k].clone()).collect(),
            log_psi: self
                .log_psi
                .iter()
                .map(|row| columns.iter().map(|&k| row[k]).collect())
                .collect(),
        }
    }
}

fn distance(a: &[f64], b: &[f64], widths: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .zip(widths)
        .map(|((x, y), w)| (x - y).abs() / w)
        .sum()
}

/// The daughters of `parents` at `eps`, in order.
pub fn daughters(
    parents: &[Vec<f64>],
    region: &SupportBox,
    eps: f64,
    minimum_distance: f64,
) -> Vec<Vec<f64>> {
    let widths = region.widths();
    let mut all: Vec<Vec<f64>> = parents.to_vec();
    let mut made = Vec::new();
    for parent in parents {
        for d in 0..region.dimension() {
            for sign in [1.0, -1.0] {
                let mut child = parent.clone();
                child[d] += sign * eps * widths[d];
                if !region.contains(&child) {
                    continue;
                }
                if all
                    .iter()
                    .any(|p| distance(p, &child, &widths) < minimum_distance)
                {
                    continue;
                }
                all.push(child.clone());
                made.push(child);
            }
        }
    }
    made
}

/// Solves the fixed grid on `grid`, failing points already left out.
fn solve(
    grid: &Grid,
    subjects: &[String],
    settings: &InteriorPointSettings,
    order: ReductionOrder,
) -> Result<FixedGridSolution> {
    let (maxima, psi) = scale_rows(&grid.log_psi, subjects)?;
    solve_fixed_grid(&psi, &maxima, settings, order)
}

/// Runs the adaptive search from `initial` points. `evaluate` returns `ln Psi` at the points it is
/// given (a row per subject), with each failed point named.
#[allow(clippy::too_many_arguments)]
pub fn adaptive_grid(
    initial: Vec<Vec<f64>>,
    region: &SupportBox,
    subjects: &[String],
    settings: &GridSettings,
    interior: &InteriorPointSettings,
    order: ReductionOrder,
    evaluate: &dyn Fn(&[Vec<f64>]) -> Result<SupportLikelihoods>,
) -> Result<GridOutcome> {
    settings.validate()?;
    let mut next_id = 0;
    let mut failed = Vec::new();
    let mut evaluated = 0;
    // Evaluates `points`, records the failures, and returns the good ones as a grid.
    let admit = |points: Vec<Vec<f64>>,
                 next_id: &mut usize,
                 failed: &mut Vec<FailedPoint>,
                 evaluated: &mut usize|
     -> Result<(Grid, usize)> {
        let values = evaluate(&points)?;
        *evaluated += points.len();
        let mut good = Vec::new();
        let mut columns = Vec::new();
        let mut failures = 0;
        for (k, eta) in points.into_iter().enumerate() {
            let id = *next_id;
            *next_id += 1;
            match &values.failed[k] {
                Some(failure) => {
                    failures += 1;
                    failed.push(FailedPoint {
                        id,
                        eta,
                        failure: failure.clone(),
                    });
                }
                None => {
                    good.push(SupportPoint { id, eta });
                    columns.push(k);
                }
            }
        }
        let log_psi = values
            .log_psi
            .iter()
            .map(|row| columns.iter().map(|&k| row[k]).collect())
            .collect();
        Ok((
            Grid {
                points: good,
                log_psi,
            },
            failures,
        ))
    };
    let (mut grid, _) = admit(initial, &mut next_id, &mut failed, &mut evaluated)?;
    if grid.points.is_empty() {
        return Err(MantraError::Numerical(
            "npag: every point of the initial grid failed to evaluate".into(),
        ));
    }
    let mut eps = settings.initial_eps;
    let mut last = f64::NEG_INFINITY;
    let mut floor_before: Option<f64> = None;
    let mut cycles = Vec::new();
    let mut cycle = 0;
    loop {
        cycle += 1;
        let full = solve(&grid, subjects, interior, order)?;
        let largest = full.weights.iter().copied().fold(0.0, f64::max);
        let kept: Vec<usize> = (0..grid.points.len())
            .filter(|&k| full.weights[k] > settings.condensation * largest)
            .collect();
        let condensed_grid = grid.keep(&kept);
        let condensed = solve(&condensed_grid, subjects, interior, order)?;
        let mut record = GridCycle {
            cycle,
            eps,
            points: grid.points.len(),
            kept: kept.len(),
            log_likelihood: full.log_likelihood,
            condensed_log_likelihood: condensed.log_likelihood,
            pruning_change: condensed.log_likelihood - full.log_likelihood,
            daughters: 0,
            failed_daughters: 0,
            interior_point_iterations: full.iterations + condensed.iterations,
        };
        let new = condensed.log_likelihood;
        // The precision schedule.
        let mut stop = None;
        if (new - last).abs() <= settings.likelihood_tolerance && eps > settings.eps_floor {
            eps /= 2.0;
        }
        if eps <= settings.eps_floor {
            match floor_before {
                Some(before) if (new - before).abs() <= settings.restart_tolerance => {
                    stop = Some(GridStop::ConvergedGrid);
                }
                _ => {
                    floor_before = Some(new);
                    eps = settings.initial_eps;
                }
            }
        }
        last = new;
        if stop.is_none() && cycle == settings.max_cycles {
            stop = Some(GridStop::CycleBudget);
        }
        if let Some(stop) = stop {
            cycles.push(record);
            return Ok(GridOutcome {
                support: condensed_grid.points,
                log_psi: condensed_grid.log_psi,
                solution: condensed,
                stop,
                cycles,
                failed,
                evaluated,
            });
        }
        // Expand.
        let parents: Vec<Vec<f64>> = condensed_grid
            .points
            .iter()
            .map(|p| p.eta.clone())
            .collect();
        let children = daughters(&parents, region, eps, settings.minimum_distance);
        record.daughters = children.len();
        let (added, failures) = if children.is_empty() {
            (
                Grid {
                    points: Vec::new(),
                    log_psi: vec![Vec::new(); subjects.len()],
                },
                0,
            )
        } else {
            admit(children, &mut next_id, &mut failed, &mut evaluated)?
        };
        record.failed_daughters = failures;
        cycles.push(record);
        let mut points = condensed_grid.points;
        points.extend(added.points);
        let log_psi = condensed_grid
            .log_psi
            .into_iter()
            .zip(added.log_psi)
            .map(|(mut a, b)| {
                a.extend(b);
                a
            })
            .collect();
        grid = Grid { points, log_psi };
    }
}
