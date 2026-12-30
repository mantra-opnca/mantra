//! The Monte Carlo approximation of the g-formula under the declared arms.
//!
//! For each subject of the target population (its own baseline and first-interval mediators) and
//! each draw `k`, the mediators of intervals `2..n` are drawn from their fitted transitions under
//! the arm's exposure history, and the subject's cumulative risk is accumulated analytically,
//! `1 - prod_i (1 - q_i)`: events are never sampled. The innovations come from
//! `KeyedRng(seed, run_id, k, subject, purpose)`, a stream that does not depend on the arm, so
//! every arm reuses the same innovations (common random numbers) and contrasts are paired.
//! Population sums go through `mantra_exec::reduce::Accumulator` in the policy's order.
//!
//! Issue #338 adds the dynamic arms, whose rule is read after the interval's mediators are drawn
//! (a rule read before them is the wrong implementation the evidence's mutant holds), and the
//! competing event, whose cause-specific hazard is decided in the declared within-interval order.

use crate::nuisance::fit::Model;
use crate::request::{
    CompetingEstimand, DoseAction, DoseAssignment, ExposureAction, Regime, WithinIntervalOrder,
    FEATURE_EXPOSURE, FEATURE_EXPOSURE_LAG1, FEATURE_INTERVAL, FEATURE_INTERVAL_LENGTH,
    FEATURE_INTERVAL_START, LAG1_SUFFIX,
};
use crate::table::{SubjectHistory, Table};
use mantra_engine::rng::KeyedRng;
use mantra_exec::reduce::Accumulator;
use mantra_types::{MantraError, ReductionOrder, Result, SemanticId};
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
                MantraError::Validation(format!("{} is not a normal family", self.model.role))
            })?;
        let value = mu + variance.sqrt() * z;
        if !value.is_finite() {
            return Err(MantraError::Numerical(format!(
                "{}: a simulated value is not finite",
                self.model.role
            )));
        }
        Ok(match self.model.floor {
            Some(floor) if value < floor => (floor, true),
            _ => (value, false),
        })
    }

    /// A normal family's mean and variance at `row`.
    pub fn normal_moments(&self, row: &BTreeMap<String, f64>) -> Result<(f64, f64)> {
        let mu = self.location(row)?;
        let variance = self
            .model
            .family
            .variance(&self.values, mu)?
            .ok_or_else(|| {
                MantraError::Validation(format!("{} is not a normal family", self.model.role))
            })?;
        if !(mu.is_finite() && variance.is_finite() && variance > 0.0) {
            return Err(MantraError::Numerical(format!(
                "{}: the moments are not finite and positive ({mu}, {variance})",
                self.model.role
            )));
        }
        Ok((mu, variance))
    }

    /// `E[y]` at `row`: the event probability of a hazard.
    pub fn probability(&self, row: &BTreeMap<String, f64>) -> Result<f64> {
        let eta = self.location(row)?;
        self.model.family.mean(&self.values, eta)
    }
}

/// The run's key: the stream of draw `k` of a subject never depends on the arm.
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
one standard normal per mediator per interval 2..n, in declared order; the arm is not in the key",
            self.seed, self.run_id, self.purpose
        )
    }
}

/// The exposure of one interval under a dose rule: from the doses decided so far and the mediators
/// drawn so far, by the fitted popPK model at the subject's conditional mode.
pub trait DoseExposure: Sync {
    /// `doses[k]` is the amount given at the start of interval `k`, `mediators[k]` the mediator
    /// values of interval `k`, for `k <= interval`.
    fn interval_exposure(
        &self,
        subject: &SubjectHistory,
        doses: &[f64],
        mediators: &[Vec<f64>],
        interval: usize,
    ) -> Result<f64>;
}

/// One arm of the g-computation.
pub enum ArmSpec<'a> {
    /// The constant history `(e, ..., e)`.
    Constant(f64),
    /// A rule on a drawn mediator setting the interval's exposure.
    ExposureRule {
        regime: &'a Regime,
        mediator_index: usize,
    },
    /// A rule on a drawn mediator holding or reducing the interval's dose.
    DoseRule {
        regime: &'a Regime,
        mediator_index: usize,
        exposure: &'a dyn DoseExposure,
    },
}

/// The competing event's cause-specific hazard and how it enters (issue #338).
pub struct Competing {
    pub hazard: FittedModel,
    pub order: WithinIntervalOrder,
    pub estimand: CompetingEstimand,
}

/// One subject's simulation under every arm.
#[derive(Debug, Clone)]
pub struct SubjectPaths {
    /// `[arm][draw][interval]`: the primary event's cumulative risk at the end of each interval.
    pub risk: Vec<Vec<Vec<f64>>>,
    /// `[arm][draw][interval]`: the competing event's cumulative incidence, under one.
    pub competing: Option<Vec<Vec<Vec<f64>>>>,
    /// `[arm][interval]`: the first mediator's simulated values over the draws.
    pub first_mediator: Vec<Vec<Vec<f64>>>,
    /// `[arm][interval]`: the exposure assigned in the interval over the draws.
    pub assigned_exposure: Vec<Vec<Vec<f64>>>,
    /// `[arm][interval]`: how many draws' rule fired in the interval.
    pub fired: Vec<Vec<usize>>,
    pub floored: Vec<usize>,
    pub draws: usize,
    /// Dose-rule exposure integrals attempted.
    pub exposure_integrals: usize,
}

/// Simulates `subject` under every arm of `arms`.
#[allow(clippy::too_many_arguments)]
pub fn simulate_subject(
    table: &Table,
    subject: &SubjectHistory,
    arms: &[ArmSpec<'_>],
    transitions: &[FittedModel],
    hazard: &FittedModel,
    competing: Option<&Competing>,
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
    let mut risk = vec![Vec::with_capacity(draws); arms.len()];
    let mut competing_incidence = competing.map(|_| vec![Vec::with_capacity(draws); arms.len()]);
    let mut first_mediator = vec![vec![Vec::with_capacity(draws); n]; arms.len()];
    let mut assigned_exposure = vec![vec![Vec::with_capacity(draws); n]; arms.len()];
    let mut fired = vec![vec![0usize; n]; arms.len()];
    let mut floored = vec![0usize; m];
    let mut exposure_integrals = 0;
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
        for (l, arm) in arms.iter().enumerate() {
            let mut current = initial.clone();
            let mut history: Vec<Vec<f64>> = Vec::with_capacity(n);
            let mut doses: Vec<f64> = Vec::with_capacity(n);
            let mut previous_exposure: Option<f64> = None;
            let mut survival = 1.0;
            let mut primary = 0.0;
            let mut competing_total = 0.0;
            let mut path = Vec::with_capacity(n);
            let mut competing_path = Vec::with_capacity(n);
            for i in 0..n {
                let mut row = subject.baseline.clone();
                row.insert(FEATURE_INTERVAL.into(), (i + 1) as f64);
                row.insert(FEATURE_INTERVAL_START.into(), grid.start(i));
                row.insert(FEATURE_INTERVAL_LENGTH.into(), grid.end(i) - grid.start(i));
                if i > 0 {
                    row.insert(
                        FEATURE_EXPOSURE_LAG1.into(),
                        previous_exposure.expect("an exposure was assigned"),
                    );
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
                history.push(current.clone());
                // The arm's exposure, read after the interval's mediators are drawn.
                let exposure = match arm {
                    ArmSpec::Constant(level) => *level,
                    ArmSpec::ExposureRule {
                        regime,
                        mediator_index,
                    } => {
                        let Regime::ExposureRule {
                            baseline_level,
                            then,
                            ..
                        } = regime
                        else {
                            unreachable!("an exposure-rule arm holds an exposure rule")
                        };
                        if regime.fires(current[*mediator_index]) {
                            fired[l][i] += 1;
                            match then {
                                ExposureAction::SetLevel { level } => *level,
                                ExposureAction::HoldZero => 0.0,
                            }
                        } else {
                            *baseline_level
                        }
                    }
                    ArmSpec::DoseRule {
                        regime,
                        mediator_index,
                        exposure,
                    } => {
                        let Regime::DoseRule { dose, then, .. } = regime else {
                            unreachable!("a dose-rule arm holds a dose rule")
                        };
                        let assigned = match dose {
                            DoseAssignment::Constant { amount } => *amount,
                            DoseAssignment::Covariate { id } => {
                                *subject.baseline.get(id).ok_or_else(|| {
                                    MantraError::Validation(format!(
                                        "subject {} has no value of the dose covariate '{id}'",
                                        subject.id
                                    ))
                                })?
                            }
                        };
                        let amount = if regime.fires(current[*mediator_index]) {
                            fired[l][i] += 1;
                            match then {
                                DoseAction::Hold => 0.0,
                                DoseAction::Reduce { fraction } => assigned * fraction,
                            }
                        } else {
                            assigned
                        };
                        doses.push(amount);
                        exposure_integrals += 1;
                        exposure.interval_exposure(subject, &doses, &history, i)?
                    }
                };
                row.insert(FEATURE_EXPOSURE.into(), exposure);
                assigned_exposure[l][i].push(exposure);
                previous_exposure = Some(exposure);
                for (name, value) in table.mediators.iter().zip(&current) {
                    row.insert(name.clone(), *value);
                }
                if let Some(first) = current.first() {
                    first_mediator[l][i].push(*first);
                }
                let q = hazard.probability(&row)?;
                match competing {
                    None => {
                        survival *= 1.0 - q;
                        path.push(1.0 - survival);
                    }
                    Some(c) => {
                        let r = match c.estimand {
                            CompetingEstimand::TotalEffect => c.hazard.probability(&row)?,
                            CompetingEstimand::ControlledDirectEffect => 0.0,
                        };
                        let (dp, dc) = match c.order {
                            WithinIntervalOrder::CompetingFirst => {
                                (survival * (1.0 - r) * q, survival * r)
                            }
                            WithinIntervalOrder::PrimaryFirst => {
                                (survival * q, survival * (1.0 - q) * r)
                            }
                        };
                        primary += dp;
                        competing_total += dc;
                        survival *= (1.0 - r) * (1.0 - q);
                        path.push(primary);
                        competing_path.push(competing_total);
                    }
                }
            }
            risk[l].push(path);
            if let Some(ci) = competing_incidence.as_mut() {
                ci[l].push(competing_path);
            }
        }
    }
    Ok(SubjectPaths {
        risk,
        competing: competing_incidence,
        first_mediator,
        assigned_exposure,
        fired,
        floored,
        draws,
        exposure_integrals,
    })
}

/// An arm's curve over the target population.
#[derive(Debug, Clone, PartialEq)]
pub struct LevelCurve {
    pub cumulative_risk: Vec<f64>,
    /// The competing event's cumulative incidence, under one.
    pub competing_incidence: Option<Vec<f64>>,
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

fn population_mean(
    paths: &[SubjectPaths],
    intervals: usize,
    order: ReductionOrder,
    pick: impl Fn(&SubjectPaths) -> &Vec<Vec<f64>>,
) -> Vec<f64> {
    let n_subjects = paths.len() as f64;
    let mut sum = Accumulator::new(order, vec![0.0; intervals]);
    for p in paths {
        let values = pick(p);
        let means: Vec<f64> = (0..intervals)
            .map(|i| mean_and_variance(values.iter().map(|d| d[i]), p.draws).0)
            .collect();
        sum.add(&means);
    }
    sum.finish().into_iter().map(|r| r / n_subjects).collect()
}

/// `psi_k` by interval and the horizon's Monte Carlo standard error, per arm: the mean over
/// subjects of each subject's mean over draws; `Var_MC = sum_s var_s / (K N^2)`.
pub fn curves(
    paths: &[SubjectPaths],
    arms: usize,
    intervals: usize,
    order: ReductionOrder,
) -> Vec<LevelCurve> {
    let n_subjects = paths.len() as f64;
    (0..arms)
        .map(|l| {
            let cumulative_risk = population_mean(paths, intervals, order, |p| &p.risk[l]);
            let competing_incidence = paths.first().and_then(|p| p.competing.as_ref()).map(|_| {
                population_mean(paths, intervals, order, |p| {
                    &p.competing
                        .as_ref()
                        .expect("every path has the competing event")[l]
                })
            });
            let mut variance = Accumulator::new(order, 0.0);
            let mut have_variance = true;
            for p in paths {
                let (_, var) =
                    mean_and_variance(p.risk[l].iter().map(|d| d[intervals - 1]), p.draws);
                match var {
                    Some(v) => variance.add(&(v / p.draws as f64)),
                    None => have_variance = false,
                }
            }
            LevelCurve {
                cumulative_risk,
                competing_incidence,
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
