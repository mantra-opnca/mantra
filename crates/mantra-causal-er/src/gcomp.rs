//! The Monte Carlo approximation of the g-formula under constant static interventions.
//!
//! For each subject of the target population (its own baseline and first-interval mediators) and
//! each draw `k`, the mediators of intervals `2..n` are drawn from their fitted transitions with the
//! exposure set to the level `e`, and the subject's cumulative risk is accumulated analytically,
//! `1 - prod_i (1 - q_i)`: events are never sampled. The innovations come from
//! `KeyedRng(seed, run_id, k, subject, purpose)`, a stream that does not depend on the level, so
//! every level reuses the same innovations (common random numbers) and contrasts are paired.
//! Population sums go through `mantra_exec::reduce::Accumulator` in the policy's order.

use crate::nuisance::fit::Model;
use crate::request::{
    FEATURE_EXPOSURE, FEATURE_EXPOSURE_LAG1, FEATURE_INTERVAL, FEATURE_INTERVAL_LENGTH,
    FEATURE_INTERVAL_START, LAG1_SUFFIX,
};
use crate::table::{SubjectHistory, Table};
use mantra_engine::rng::KeyedRng;
use mantra_exec::reduce::Accumulator;
use mantra_types::{ReductionOrder, Result, SemanticId};
use std::collections::BTreeMap;

/// A nuisance model at its fitted (or supplied) values.
#[derive(Debug, Clone)]
pub struct FittedModel {
    pub model: Model,
    pub theta: Vec<f64>,
    values: BTreeMap<SemanticId, f64>,
}

impl FittedModel {
    pub fn new(model: Model, theta: Vec<f64>) -> Self {
        let values = model
            .parameters()
            .iter()
            .zip(&theta)
            .map(|(id, v)| (SemanticId(id.clone()), *v))
            .collect();
        Self {
            model,
            theta,
            values,
        }
    }

    fn location(&self, row: &BTreeMap<String, f64>) -> Result<f64> {
        self.model.predictor.value(&self.theta, row)
    }

    /// A draw of a normal-family response at `row` from the standard normal `z`.
    fn draw(&self, row: &BTreeMap<String, f64>, z: f64) -> Result<(f64, bool)> {
        let mu = self.location(row)?;
        let variance = self
            .model
            .family
            .variance(&self.values, mu)?
            .ok_or_else(|| {
                mantra_types::MantraError::Validation(format!(
                    "{} is not a normal family",
                    self.model.role
                ))
            })?;
        let value = mu + variance.sqrt() * z;
        if !value.is_finite() {
            return Err(mantra_types::MantraError::Numerical(format!(
                "{}: a simulated value is not finite",
                self.model.role
            )));
        }
        Ok(match self.model.floor {
            Some(floor) if value < floor => (floor, true),
            _ => (value, false),
        })
    }

    /// `E[y]` at `row`: the event probability of the hazard.
    fn probability(&self, row: &BTreeMap<String, f64>) -> Result<f64> {
        let eta = self.location(row)?;
        self.model.family.mean(&self.values, eta)
    }
}

/// The run's key: the stream of draw `k` of a subject never depends on the level.
#[derive(Debug, Clone)]
pub struct Keys {
    pub seed: u64,
    pub run_id: Option<String>,
    pub purpose: String,
}

impl Keys {
    pub fn layout(&self) -> String {
        format!(
            "KeyedRng(seed={}, run_id={:?}, replicate=draw k, subject=subject id, purpose='{}'); \
one standard normal per mediator per interval 2..n, in declared order; the level is not in the key",
            self.seed, self.run_id, self.purpose
        )
    }
}

/// One subject's simulation under every level.
#[derive(Debug, Clone)]
pub struct SubjectPaths {
    /// `[level][draw]`: the cumulative risk at the end of each interval.
    pub risk: Vec<Vec<Vec<f64>>>,
    /// `[level][interval]`: the first mediator's simulated values over the draws.
    pub first_mediator: Vec<Vec<Vec<f64>>>,
    pub floored: Vec<usize>,
    pub draws: usize,
}

/// Simulates `subject` under every level of `levels`.
pub fn simulate_subject(
    table: &Table,
    subject: &SubjectHistory,
    levels: &[f64],
    transitions: &[FittedModel],
    hazard: &FittedModel,
    draws: usize,
    keys: &Keys,
) -> Result<SubjectPaths> {
    let grid = &table.grid;
    let n = grid.intervals();
    let m = table.mediators.len();
    let initial: Vec<f64> = subject.rows[0]
        .mediators
        .iter()
        .map(|v| v.expect("the target population has every first-interval mediator"))
        .collect();
    let mut risk = vec![Vec::with_capacity(draws); levels.len()];
    let mut first_mediator = vec![vec![Vec::with_capacity(draws); n]; levels.len()];
    let mut floored = vec![0usize; m];
    for k in 0..draws {
        let mut rng = KeyedRng::new(
            keys.seed,
            keys.run_id.as_deref(),
            k,
            &subject.id,
            &keys.purpose,
        );
        let innovations: Vec<Vec<f64>> = (1..n)
            .map(|_| (0..m).map(|_| rng.sample_standard_normal()).collect())
            .collect();
        for (l, &level) in levels.iter().enumerate() {
            let mut current = initial.clone();
            let mut survival = 1.0;
            let mut path = Vec::with_capacity(n);
            for i in 0..n {
                let mut row = subject.baseline.clone();
                row.insert(FEATURE_INTERVAL.into(), (i + 1) as f64);
                row.insert(FEATURE_INTERVAL_START.into(), grid.start(i));
                row.insert(FEATURE_INTERVAL_LENGTH.into(), grid.end(i) - grid.start(i));
                if i > 0 {
                    row.insert(FEATURE_EXPOSURE_LAG1.into(), level);
                    for (name, value) in table.mediators.iter().zip(&current) {
                        row.insert(format!("{name}{LAG1_SUFFIX}"), *value);
                    }
                    let mut next = Vec::with_capacity(m);
                    for (j, transition) in transitions.iter().enumerate() {
                        let (value, was_floored) = transition.draw(&row, innovations[i - 1][j])?;
                        floored[j] += usize::from(was_floored);
                        next.push(value);
                    }
                    current = next;
                }
                row.insert(FEATURE_EXPOSURE.into(), level);
                for (name, value) in table.mediators.iter().zip(&current) {
                    row.insert(name.clone(), *value);
                }
                if let Some(first) = current.first() {
                    first_mediator[l][i].push(*first);
                }
                let q = hazard.probability(&row)?;
                survival *= 1.0 - q;
                path.push(1.0 - survival);
            }
            risk[l].push(path);
        }
    }
    Ok(SubjectPaths {
        risk,
        first_mediator,
        floored,
        draws,
    })
}

/// A level's curve over the target population.
#[derive(Debug, Clone, PartialEq)]
pub struct LevelCurve {
    pub cumulative_risk: Vec<f64>,
    pub mc_standard_error: Option<f64>,
}

/// The mean of `values` over draws and its between-draw variance (`None` with one draw).
fn mean_and_variance(
    values: impl Iterator<Item = f64> + Clone,
    draws: usize,
) -> (f64, Option<f64>) {
    let mean = values.clone().sum::<f64>() / draws as f64;
    if draws < 2 {
        return (mean, None);
    }
    let ss: f64 = values.map(|v| (v - mean) * (v - mean)).sum();
    (mean, Some(ss / (draws - 1) as f64))
}

/// `psi_k(e)` by interval and the horizon's Monte Carlo standard error, per level: the mean over
/// subjects of each subject's mean over draws; `Var_MC = sum_s var_s / (K N^2)`.
pub fn curves(
    paths: &[SubjectPaths],
    levels: usize,
    intervals: usize,
    order: ReductionOrder,
) -> Vec<LevelCurve> {
    let n_subjects = paths.len() as f64;
    (0..levels)
        .map(|l| {
            let mut risk = Accumulator::new(order, vec![0.0; intervals]);
            let mut variance = Accumulator::new(order, 0.0);
            let mut have_variance = true;
            for p in paths {
                let means: Vec<f64> = (0..intervals)
                    .map(|i| mean_and_variance(p.risk[l].iter().map(|d| d[i]), p.draws).0)
                    .collect();
                risk.add(&means);
                let (_, var) =
                    mean_and_variance(p.risk[l].iter().map(|d| d[intervals - 1]), p.draws);
                match var {
                    Some(v) => variance.add(&(v / p.draws as f64)),
                    None => have_variance = false,
                }
            }
            LevelCurve {
                cumulative_risk: risk.finish().into_iter().map(|r| r / n_subjects).collect(),
                mc_standard_error: (have_variance && !paths.is_empty())
                    .then(|| variance.finish().sqrt() / n_subjects),
            }
        })
        .collect()
}

/// `psi(to) - psi(from)` at the horizon and its Monte Carlo standard error from the paired
/// per-draw differences.
pub fn contrast(
    paths: &[SubjectPaths],
    from: usize,
    to: usize,
    intervals: usize,
    order: ReductionOrder,
) -> (f64, Option<f64>) {
    let n_subjects = paths.len() as f64;
    let mut difference = Accumulator::new(order, 0.0);
    let mut variance = Accumulator::new(order, 0.0);
    let mut have_variance = true;
    for p in paths {
        let paired = p.risk[to]
            .iter()
            .zip(&p.risk[from])
            .map(|(a, b)| a[intervals - 1] - b[intervals - 1]);
        let (mean, var) = mean_and_variance(paired, p.draws);
        difference.add(&mean);
        match var {
            Some(v) => variance.add(&(v / p.draws as f64)),
            None => have_variance = false,
        }
    }
    (
        difference.finish() / n_subjects,
        (have_variance && !paths.is_empty()).then(|| variance.finish().sqrt() / n_subjects),
    )
}
