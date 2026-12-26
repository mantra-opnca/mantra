//! Metropolis-within-Gibbs on the centred state (issue #304, `docs/extended-inference.md`
//! section 5, "Kernels").
//!
//! The state is the population chart coordinates `c` (the posterior target's theta order) and each
//! subject's random effects `eta_i`, carried as the whitened `z_i` of the current Omega's factor
//! (`eta_i = L z_i`, `mantra_engine::conditional_sampler::ConditionalChain`). The target is the
//! same posterior the non-centred NUTS samples,
//!
//! ```text
//! -ln p(c, eta | y) = sum_i [ obs_i(theta(c), eta_i) + 1/2 eta_i' Omega(c)^-1 eta_i ]
//!                     + (N/2) ln|Omega(c)| - ln pi_c(c) + const,
//! ```
//!
//! written in `eta` rather than `w`. One sweep updates, in a fixed order:
//!
//! 1. **each subject's `eta_i | c`**: the conditional chains' sweeps, unchanged;
//! 2. **Omega `| eta`**, with no data evaluation: an inverse-Wishart unit with nothing held and no
//!    `same` replica by its exact conjugate draw `IW(nu + N, Psi + sum eta eta')`, every other Omega
//!    coordinate by a random walk on the chart;
//! 3. **the mu-referenced coefficients** by the shear that holds every individual parameter: the
//!    coefficients move by `delta` and each `eta_i` by `-X_i delta`, a unit-Jacobian move under
//!    which the observation terms do not change. The conditional of `delta` is the shared M-step's
//!    GLS Gaussian (`m_step::MeanRegression`) times the prior. It is proposed from that Gaussian
//!    with the prior's local quadratic and accepted on the exact ratio, which is one where the
//!    prior is Gaussian on the chart. The observation terms are read again after the move, and a
//!    move under which they changed beyond rounding is refused by name: the run-time check of the
//!    mu-reference claim;
//! 4. **every other coordinate** (other fixed effects, residual parameters, a coefficient whose fit
//!    chart is not its mu-reference's): a random walk, one coordinate at a time, on value-only
//!    evaluations of every subject. A residual parameter moves no prediction, so its proposals
//!    score the predictions held from the state's last evaluation instead of solving again, where
//!    the observation term reads the predictions alone
//!    (`mantra_engine::residual_term::ResidualTerm::reads_predictions_alone`, issue #480).
//!
//! Every random walk's scale adapts during the warm-up only. A numerically failed proposal is a
//! rejection that is counted and named, never a draw. A proposal of zero density is an ordinary
//! rejection, counted as `zero_density`; that includes one refused for zero residual variance far
//! in the tail, where the density is zero to every digit
//! (`mantra_engine::zero_variance::is_zero_density`, gate GB). Every draw comes from a stream keyed by
//! `(seed, run, iteration)` and the subject or `__population__`, the chain and the block, and
//! every population sum goes through `mantra_exec::reduce::Accumulator` in subject order, so a
//! chain is the same bits at any thread count.

#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;

use mantra_engine::conditional_sampler::{
    adapt_scale, subject_whitening, sweep_together, ChainOfSubject, ConditionalChain, KernelCounts,
    SweepKey, SweepSettings,
};
use mantra_engine::prior_whitening::PriorWhitening;
use mantra_engine::residual_term::{HeldPredictions, ResidualTerm};
use mantra_engine::KeyedRng;
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_model::{cholesky, ExecutableModelPlan, ParameterDomain, SemanticId};
use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::nuts::ChainSchedule;
use super::target::{PosteriorTarget, PotentialParts};
use crate::checkpointing::Segments;
use crate::expectation_maximization::m_step::{MeanRegression, MuDesign};
use crate::population_prior::inverse_wishart::InverseWishartDensity;
use crate::population_prior::resolve::{BlockKey, ResolvedFactor};
use crate::ParameterBlockKind;

/// How a Metropolis-within-Gibbs run sweeps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct GibbsSettings {
    /// Each subject's sweep of its conditional chain. It adapts during the warm-up only, whatever
    /// its own `adapt` says.
    pub subject_sweep: SweepSettings,
    /// The acceptance rate a population random walk's scale adapts toward (0.44, the
    /// one-dimensional Gaussian optimum).
    pub walk_acceptance_target: f64,
    /// A population random walk's starting scale, in chart units.
    pub initial_walk_scale: f64,
}

impl Default for GibbsSettings {
    fn default() -> Self {
        Self {
            subject_sweep: SweepSettings::default(),
            walk_acceptance_target: 0.44,
            initial_walk_scale: 0.1,
        }
    }
}

impl GibbsSettings {
    pub fn validate(&self) -> Result<()> {
        self.subject_sweep.validate()?;
        if !(self.walk_acceptance_target > 0.0 && self.walk_acceptance_target < 1.0) {
            return Err(MantraError::Validation(format!(
                "metropolis-gibbs: walk_acceptance_target must lie strictly between 0 and 1, got \
                 {}",
                self.walk_acceptance_target
            )));
        }
        if !(self.initial_walk_scale.is_finite() && self.initial_walk_scale > 0.0) {
            return Err(MantraError::Validation(format!(
                "metropolis-gibbs: initial_walk_scale must be positive and finite, got {}",
                self.initial_walk_scale
            )));
        }
        Ok(())
    }

    /// The subjects' sweep in one of the sampler's.
    fn sweep(&self, adapting: bool) -> SweepSettings {
        SweepSettings {
            adapt: adapting,
            zero_variance_is_zero_density: true,
            ..self.subject_sweep
        }
    }
}

/// Where a chain starts: population chart coordinates and each subject's random effects.
#[derive(Debug, Clone, PartialEq)]
pub struct GibbsStart {
    pub population: Vec<f64>,
    pub latent: Vec<Vec<f64>>,
    /// The hyperparameters of the prior's hierarchical factors (issue #379); empty without one.
    pub auxiliary: Vec<f64>,
}

impl GibbsStart {
    /// The centred state of a non-centred posterior state (`eta_i = B(c) w_i`): the same point of
    /// the posterior, so the two samplers can start together.
    pub fn of_state(target: &PosteriorTarget, state: &[f64]) -> Result<Self> {
        let plan = target.plan_at(state)?;
        let basis = mantra_information::MovingBasis::for_omega(&plan)?;
        let p = target.population_dimension();
        let k = target.latent_dimension();
        Ok(Self {
            population: target.population_at(state)?,
            latent: (0..target.subjects())
                .map(|i| basis.eta(&state[p + i * k..p + (i + 1) * k]))
                .collect(),
            auxiliary: target.auxiliary_at(state).to_vec(),
        })
    }
}

/// What the population blocks proposed, and the inverse-Wishart draws.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GibbsCounts {
    /// Each subject kernel, summed over subjects, in `conditional_sampler::KERNELS`' order.
    pub subjects: [KernelCounts; 3],
    /// Exact conjugate draws of an inverse-Wishart unit.
    pub omega_exact_draws: usize,
    /// The random walk on Omega coordinates no exact draw covers.
    pub omega_walk: KernelCounts,
    /// The mu-referenced coefficients' move.
    pub mean: KernelCounts,
    /// The random walk on every other population coordinate.
    pub walk: KernelCounts,
    /// Exact draws of a hierarchical factor's scales from their conditional (issue #379: the
    /// Bayesian group LASSO's). Omitted where none was.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub hyper_exact_draws: usize,
    /// The random walk on the hyperparameters no exact draw covers (the regularized
    /// horseshoe's). Omitted where it proposed nothing.
    #[serde(default, skip_serializing_if = "is_unused")]
    pub hyper_walk: KernelCounts,
}

fn is_zero(count: &usize) -> bool {
    *count == 0
}

fn is_unused(counts: &KernelCounts) -> bool {
    *counts == KernelCounts::default()
}

impl GibbsCounts {
    fn minus(&self, earlier: &Self) -> Self {
        let less = |a: &KernelCounts, b: &KernelCounts| KernelCounts {
            proposed: a.proposed - b.proposed,
            accepted: a.accepted - b.accepted,
            failed: a.failed - b.failed,
            zero_density: a.zero_density - b.zero_density,
        };
        Self {
            subjects: [0, 1, 2].map(|k| less(&self.subjects[k], &earlier.subjects[k])),
            omega_exact_draws: self.omega_exact_draws - earlier.omega_exact_draws,
            omega_walk: less(&self.omega_walk, &earlier.omega_walk),
            mean: less(&self.mean, &earlier.mean),
            walk: less(&self.walk, &earlier.walk),
            hyper_exact_draws: self.hyper_exact_draws - earlier.hyper_exact_draws,
            hyper_walk: less(&self.hyper_walk, &earlier.hyper_walk),
        }
    }

    /// Proposals whose evaluation failed, in every block.
    pub fn failed(&self) -> usize {
        self.subjects.iter().map(|k| k.failed).sum::<usize>()
            + self.omega_walk.failed
            + self.mean.failed
            + self.walk.failed
            + self.hyper_walk.failed
    }
}

/// One sweep's state: the population coordinates, the random effects where retained, and the
/// centred target's parts there (`latent` is `sum_i [1/2 eta_i' Omega^-1 eta_i] + (N/2) ln|Omega|`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GibbsDraw {
    pub population: Vec<f64>,
    /// The prior's hyperparameters (issue #379); empty without a hierarchical factor.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub auxiliary: Vec<f64>,
    pub latent: Option<Vec<Vec<f64>>>,
    pub parts: PotentialParts,
}

/// The first failure of each block, by block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GibbsFailure {
    pub block: String,
    pub message: String,
}

/// One chain's run.
#[derive(Debug, Clone, PartialEq)]
pub struct GibbsChainRun {
    pub chain: usize,
    pub draws: Vec<GibbsDraw>,
    pub warmup: GibbsCounts,
    pub sampling: GibbsCounts,
    /// Each population random walk's scale at the end, labelled by its coordinate.
    pub walk_scales: Vec<(String, f64)>,
    /// The first failure of each block and subject after warm-up.
    pub failures: Vec<GibbsFailure>,
    /// The same in warm-up.
    pub warmup_failures: Vec<GibbsFailure>,
    /// How often every subject's observation term was read after Omega or the mu-referenced
    /// coefficients moved, in warm-up and after it.
    pub readings: [usize; 2],
}

impl GibbsChainRun {
    /// The chain's cost in subject passes, one subject's observation term each, in warm-up and
    /// after it: one a subject proposal, and every subject's at each population proposal that
    /// walks and each move of Omega or the mu-referenced coefficients. A term scored from held
    /// predictions counts as one solved for, so the count is the same on any route.
    pub fn subject_passes(&self, subjects: usize) -> [u64; 2] {
        [0, 1].map(|at| {
            let counts = [&self.warmup, &self.sampling][at];
            let of_subjects: usize = counts.subjects.iter().map(|k| k.proposed).sum();
            (of_subjects + subjects * (counts.walk.proposed + self.readings[at])) as u64
        })
    }
}

/// An inverse-Wishart unit drawn exactly.
#[derive(Debug, Clone)]
struct ExactUnit {
    factor: usize,
    density: InverseWishartDensity,
    /// The unit's effects in the plan's eta order.
    effects: Vec<usize>,
    /// Its chart coordinates in the state, in `lower_entries` order.
    coordinates: Vec<usize>,
}

/// The mu-referenced coefficients the shear moves.
#[derive(Debug, Clone)]
struct MeanBlock {
    design: MuDesign,
    /// The regression's columns kept, and each one's state coordinate.
    columns: Vec<usize>,
    coordinates: Vec<usize>,
}

/// A Gaussian proposal `N(mean, precision^-1)`, `factor` its precision's lower Cholesky factor.
struct ShearProposal {
    precision: Vec<Vec<f64>>,
    factor: Vec<Vec<f64>>,
    mean: Vec<f64>,
}

impl ShearProposal {
    /// `mean + L^-T xi`.
    fn draw(&self, xi: &[f64]) -> Vec<f64> {
        let k = self.mean.len();
        let mut step = vec![0.0; k];
        for x in (0..k).rev() {
            let tail: f64 = (x + 1..k).map(|y| self.factor[y][x] * step[y]).sum();
            step[x] = (xi[x] - tail) / self.factor[x][x];
        }
        self.mean.iter().zip(&step).map(|(m, s)| m + s).collect()
    }

    /// The log density at `x`, up to the constant every such proposal shares.
    fn log_density(&self, x: &[f64]) -> f64 {
        let k = self.mean.len();
        let d: Vec<f64> = x.iter().zip(&self.mean).map(|(a, b)| a - b).collect();
        let quadratic: f64 = (0..k)
            .map(|i| d[i] * (0..k).map(|j| self.precision[i][j] * d[j]).sum::<f64>())
            .sum();
        let half_log_determinant: f64 = (0..k).map(|i| math::ln(self.factor[i][i])).sum();
        -0.5 * quadratic + half_log_determinant
    }
}

/// Which block moves each population coordinate, decided once from the plan and the prior.
#[derive(Debug, Clone)]
struct Blocks {
    exact: Vec<ExactUnit>,
    omega_walk: Vec<usize>,
    mean: Option<MeanBlock>,
    walk: Vec<usize>,
    /// The walked coordinates that score held predictions: the residual parameters, where the plan
    /// allows it.
    rescored: Vec<usize>,
}

/// Whether moving `id`'s mu-reference value by `d` moves its fit chart coordinate by exactly `d`
/// (the chart's map from one to the other has slope one), checked at the plan's value and one
/// unit either side.
fn slope_one(
    plan: &ExecutableModelPlan,
    id: &SemanticId,
    forward: &dyn Fn(f64) -> f64,
    inverse: &dyn Fn(f64) -> f64,
) -> bool {
    let Some(parameter) = plan.model.parameters.iter().find(|p| p.id == *id) else {
        return false;
    };
    let domain: ParameterDomain = parameter.domain;
    let value = parameter.value;
    let Ok(origin) = domain.to_coordinate(value) else {
        return false;
    };
    [-1.0, 1.0].iter().all(|d| {
        let moved = inverse(forward(value) + d);
        moved.is_finite()
            && domain
                .to_coordinate(moved)
                .is_ok_and(|c| ((c - origin) - d).abs() <= 1e-9)
    })
}

impl Blocks {
    fn new(target: &PosteriorTarget) -> Result<Self> {
        let plan = target.plan();
        let prior = target.prior();
        let layout = crate::read_coordinates(plan)?.layout().clone();
        let fixed = layout.theta_range(ParameterBlockKind::Fixed);
        let residual = layout.theta_range(ParameterBlockKind::Residual);
        let omega = layout.theta_range(ParameterBlockKind::Omega);
        let factors = prior.resolved_factors();
        let read_by = |index: usize| -> usize {
            (0..factors.len())
                .filter(|&f| prior.factor_indices(f).contains(&index))
                .count()
        };

        // 2. Omega: exact where the conjugate draw is the conditional.
        let free = plan.omega_free_indices();
        let mut exact = Vec::new();
        for (f, factor) in factors.iter().enumerate() {
            let ResolvedFactor::InverseWishart {
                level: BlockKey::Omega,
                positions,
                density,
                ..
            } = factor
            else {
                continue;
            };
            let coordinates = prior.factor_indices(f).to_vec();
            if !density.held.is_empty()
                || !plan.omega_replicas.is_empty()
                || coordinates.iter().any(|&c| read_by(c) != 1)
            {
                continue;
            }
            exact.push(ExactUnit {
                factor: f,
                density: density.clone(),
                effects: positions.iter().map(|&p| free[p]).collect(),
                coordinates,
            });
        }
        let omega_walk: Vec<usize> = omega
            .clone()
            .filter(|c| !exact.iter().any(|unit| unit.coordinates.contains(c)))
            .collect();

        // 3. The mu-referenced coefficients whose fit chart moves with their mu-reference.
        let covariates: Vec<_> = target
            .population()
            .subjects
            .iter()
            .map(mantra_engine::covariates::resolve_subject_covariates)
            .collect();
        let design = MuDesign::new(plan, covariates);
        let free_fixed = plan.free_fixed_parameter_ids();
        let mut columns = Vec::new();
        let mut coordinates = Vec::new();
        for (index, column) in MeanRegression::columns(plan, &design)?.iter().enumerate() {
            let Some(position) = free_fixed.iter().position(|id| *id == column.coefficient) else {
                continue;
            };
            let keeps = if column.intercept {
                let Some(reference) = plan.mu_reference.of_population(&column.coefficient) else {
                    continue;
                };
                let chart = reference.chart;
                slope_one(plan, &column.coefficient, &|v| chart.forward(v), &|c| {
                    chart.inverse(c)
                })
            } else {
                slope_one(plan, &column.coefficient, &|v| v, &|c| c)
            };
            if keeps {
                columns.push(index);
                coordinates.push(fixed.start + position);
            }
        }
        let mean = (!columns.is_empty()).then_some(MeanBlock {
            design,
            columns,
            coordinates: coordinates.clone(),
        });

        // 4. Everything else.
        let walk: Vec<usize> = fixed
            .chain(residual.clone())
            .filter(|c| !coordinates.contains(c))
            .collect();
        let rescored = if ResidualTerm::reads_predictions_alone(plan) {
            walk.iter()
                .copied()
                .filter(|c| residual.contains(c))
                .collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            exact,
            omega_walk,
            mean,
            walk,
            rescored,
        })
    }

    /// The walked coordinates, Omega's first: the order of the chain's scales.
    fn walked(&self) -> Vec<usize> {
        self.omega_walk.iter().chain(&self.walk).copied().collect()
    }
}

/// A chain's state between two sweeps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct GibbsState {
    population: Vec<f64>,
    /// The prior's hyperparameters; their walk scales follow the population's in `walk_scales`.
    #[serde(default)]
    auxiliary: Vec<f64>,
    chains: Vec<ConditionalChain>,
    walk_scales: Vec<f64>,
    walk_adapted: Vec<usize>,
    /// The population blocks' counts (the subjects' are in their chains).
    counts: GibbsCounts,
    /// The counts at the end of the warm-up, once it ended.
    warmup_counts: Option<GibbsCounts>,
    failures: BTreeMap<String, String>,
    /// Each block's and subject's first failure in warm-up, set aside when the warm-up ended.
    #[serde(default)]
    warmup_failures: Vec<GibbsFailure>,
    /// [`GibbsChainRun::readings`] so far.
    #[serde(default)]
    readings: [usize; 2],
}

/// One Metropolis-within-Gibbs chain.
struct GibbsChain<'t, 'a> {
    target: &'t PosteriorTarget<'a>,
    settings: &'t GibbsSettings,
    blocks: &'t Blocks,
    seed: u64,
    run: String,
    chain: usize,
    state: GibbsState,
    /// Whether a residual parameter's proposals score held predictions.
    holds: bool,
    /// Every subject's predictions at the state, while its last evaluation left them. Never
    /// checkpointed: a chain without them solves for them.
    held: Option<Vec<HeldPredictions>>,
}

/// The plan bound to subject `i`'s covariates, or the plan itself.
fn bound<'p>(
    plan: &'p ExecutableModelPlan,
    target: &PosteriorTarget,
    i: usize,
) -> Result<std::borrow::Cow<'p, ExecutableModelPlan>> {
    Ok(
        match mantra_engine::covariates::bind_subject_covariates(
            plan,
            &target.population().subjects[i],
        )? {
            Some(bound) => std::borrow::Cow::Owned(bound),
            None => std::borrow::Cow::Borrowed(plan),
        },
    )
}

impl<'t, 'a> GibbsChain<'t, 'a> {
    fn new(
        target: &'t PosteriorTarget<'a>,
        settings: &'t GibbsSettings,
        blocks: &'t Blocks,
        schedule: &ChainSchedule,
        chain: usize,
        start: &GibbsStart,
    ) -> Result<Self> {
        if start.population.len() != target.population_dimension()
            || start.latent.len() != target.subjects()
            || start.auxiliary.len() != target.auxiliary_dimension()
        {
            return Err(MantraError::Validation(format!(
                "metropolis-gibbs: chain {chain}'s start has {} population coordinates and {} \
                 subjects, where the target has {} and {}",
                start.population.len(),
                start.latent.len(),
                target.population_dimension(),
                target.subjects()
            )));
        }
        let plan = target.plan_at_population(&start.population)?;
        let whitening = subject_whitening(&plan)?;
        let solver = target.policy().generic_ode_solver;
        let indices: Vec<usize> = (0..target.subjects()).collect();
        let chains = mantra_exec::try_map(Axis::Subject, &indices, |&i| {
            let plan_i = bound(&plan, target, i)?;
            ConditionalChain::start(
                &plan_i,
                &target.population().subjects[i],
                &whitening,
                whitening.coordinates(&start.latent[i])?,
                solver,
            )
            .map_err(|error| {
                MantraError::Numerical(format!(
                    "metropolis-gibbs: chain {chain} cannot start at subject {}: {error}",
                    target.population().subjects[i].subject.0
                ))
            })
        })?;
        let walked = blocks.walked().len() + target.auxiliary_dimension();
        Ok(Self {
            target,
            settings,
            blocks,
            seed: schedule.seed,
            run: schedule.run.clone(),
            chain,
            state: GibbsState {
                population: start.population.clone(),
                auxiliary: start.auxiliary.clone(),
                chains,
                walk_scales: vec![settings.initial_walk_scale; walked],
                walk_adapted: vec![0; walked],
                counts: GibbsCounts::default(),
                warmup_counts: None,
                failures: BTreeMap::new(),
                warmup_failures: Vec::new(),
                readings: [0; 2],
            },
            holds: !blocks.rescored.is_empty(),
            held: None,
        })
    }

    fn stream(&self, iteration: usize, block: &str) -> KeyedRng {
        KeyedRng::new(
            self.seed,
            Some(&self.run),
            iteration,
            "__population__",
            &format!("chain/{}/{block}", self.chain),
        )
    }

    fn fail(&mut self, block: &str, message: String) {
        self.state.failures.entry(block.into()).or_insert(message);
    }

    /// Each population block's and subject's first failure since the last call, in that order,
    /// and the record cleared.
    fn take_failures(&mut self) -> Vec<GibbsFailure> {
        let population = std::mem::take(&mut self.state.failures)
            .into_iter()
            .map(|(block, message)| GibbsFailure { block, message });
        let subjects = self
            .state
            .chains
            .iter_mut()
            .zip(&self.target.population().subjects)
            .filter_map(|(c, s)| {
                c.first_failure.take().map(|message| GibbsFailure {
                    block: format!("subject {}", s.subject.0),
                    message,
                })
            })
            .collect::<Vec<_>>();
        population.chain(subjects).collect()
    }

    fn order(&self) -> mantra_types::ReductionOrder {
        self.target.policy().execution.reduction()
    }

    /// `sum_i 1/2 |L^-1 eta_i|^2 + (N/2) ln|Omega|` for the effects `eta` under `whitening`.
    fn latent_term(&self, whitening: &PriorWhitening, eta: &[Vec<f64>]) -> Result<f64> {
        let mut sum = Accumulator::scalar(self.order());
        for eta_i in eta {
            let z = whitening.coordinates(eta_i)?;
            sum.add(&(0.5 * z.iter().map(|v| v * v).sum::<f64>()));
        }
        Ok(sum.finish() + 0.5 * eta.len() as f64 * whitening.prior_log_determinant())
    }

    fn prior_term(&self, population: &[f64]) -> Result<f64> {
        let (density, _) = self
            .target
            .prior()
            .chart_density_with(population, &self.state.auxiliary)?;
        Ok(density.prior + density.jacobian)
    }

    fn observation_sum(&self) -> f64 {
        let mut sum = Accumulator::scalar(self.order());
        for chain in &self.state.chains {
            sum.add(&chain.observation_nll);
        }
        sum.finish()
    }

    /// Every subject's observation term at `plan` with its effects `eta`, or the first failure:
    /// the predictions `held` there scored, or else each subject solved, and then its predictions
    /// as well where the chain holds them.
    fn observations(
        &self,
        plan: &ExecutableModelPlan,
        eta: &[Vec<f64>],
        held: Option<&[HeldPredictions]>,
    ) -> Result<(Vec<f64>, Option<Vec<HeldPredictions>>)> {
        let solver = self.target.policy().generic_ode_solver;
        let indices: Vec<usize> = (0..eta.len()).collect();
        let evaluated = mantra_exec::try_map(Axis::Subject, &indices, |&i| {
            let plan_i = bound(plan, self.target, i)?;
            let subject = &self.target.population().subjects[i];
            let solved = (held.is_none() && self.holds)
                .then(|| HeldPredictions::at(&plan_i, subject, &eta[i], solver))
                .flatten();
            let scored = held
                .map(|held| &held[i])
                .or(solved.as_ref())
                .and_then(|rows| rows.observation_nll(&plan_i, &eta[i]));
            let value = match scored {
                Some(value) => value,
                None => mantra_engine::zero_variance::observation_nll_at_eta_or_zero_density(
                    &plan_i, subject, &eta[i], solver,
                )?,
            };
            if value.is_nan() {
                return Err(MantraError::Numerical(format!(
                    "subject {}'s observation term is not a number",
                    subject.subject.0
                )));
            }
            Ok((value, solved.filter(|_| scored.is_some())))
        })?;
        let (values, solved): (Vec<f64>, Vec<_>) = evaluated.into_iter().unzip();
        Ok((values, solved.into_iter().collect()))
    }

    /// Solves for the predictions at the state, whose effects are `eta`, where a chain that holds
    /// them has none.
    fn hold(&mut self, eta: &[Vec<f64>]) -> Result<()> {
        if !self.holds || self.held.is_some() {
            return Ok(());
        }
        let plan = self.target.plan_at_population(&self.state.population)?;
        let solver = self.target.policy().generic_ode_solver;
        let indices: Vec<usize> = (0..eta.len()).collect();
        let held = mantra_exec::map(Axis::Subject, &indices, |&i| {
            let plan_i = bound(&plan, self.target, i).ok()?;
            HeldPredictions::at(
                &plan_i,
                &self.target.population().subjects[i],
                &eta[i],
                solver,
            )
        });
        self.held = held.into_iter().collect();
        // A subject without them at a state that has a density: a likelihood that reads more.
        self.holds = self.held.is_some();
        Ok(())
    }

    /// The chains' states as effects under `whitening`.
    fn effects(&self, whitening: &PriorWhitening) -> Vec<Vec<f64>> {
        self.state
            .chains
            .iter()
            .map(|chain| chain.eta(whitening))
            .collect()
    }

    /// Re-expresses every chain in the factor of `plan` (the effects unchanged) and reads its
    /// observation term there.
    fn rebase_to(&mut self, from: &PriorWhitening, plan: &ExecutableModelPlan) -> Result<()> {
        let to = subject_whitening(plan)?;
        let indices: Vec<usize> = (0..self.state.chains.len()).collect();
        let read = mantra_exec::try_map(Axis::Subject, &indices, |&i| {
            let mut chain = self.state.chains[i].clone();
            chain.rebase(from, &to)?;
            let held = self.read_again(&mut chain, i, plan, &to)?;
            Ok((chain, held))
        })?;
        self.take_states(read);
        Ok(())
    }

    /// Reads subject `i`'s observation term at `chain`'s state under `plan`, and its predictions
    /// where the chain holds them.
    fn read_again(
        &self,
        chain: &mut ConditionalChain,
        i: usize,
        plan: &ExecutableModelPlan,
        whitening: &PriorWhitening,
    ) -> Result<Option<HeldPredictions>> {
        let solver = self.target.policy().generic_ode_solver;
        let subject = &self.target.population().subjects[i];
        let plan_i = bound(plan, self.target, i)?;
        if self.holds {
            chain.refresh_holding(&plan_i, subject, whitening, solver)
        } else {
            chain.refresh(&plan_i, subject, whitening, solver)?;
            Ok(None)
        }
    }

    /// Every subject's state read again, with the predictions there.
    fn take_states(&mut self, read: Vec<(ConditionalChain, Option<HeldPredictions>)>) {
        let (chains, held): (_, Vec<_>) = read.into_iter().unzip();
        self.state.chains = chains;
        self.held = held.into_iter().collect();
    }

    fn adapt(&mut self, walked: usize, accepted: bool, adapting: bool) {
        if adapting {
            adapt_scale(
                &mut self.state.walk_scales[walked],
                &mut self.state.walk_adapted[walked],
                accepted,
                self.settings.walk_acceptance_target,
            );
        }
    }

    /// 1. Every subject's conditional chain.
    fn sweep_subjects(
        &mut self,
        plan: &ExecutableModelPlan,
        iteration: usize,
        adapting: bool,
    ) -> Result<()> {
        let whitening = subject_whitening(plan)?;
        let settings = self.settings.sweep(adapting);
        let solver = self.target.policy().generic_ode_solver;
        let run = self.run.clone();
        let key = SweepKey {
            seed: self.seed,
            run: &run,
            iteration,
            chain: self.chain,
        };
        let indices: Vec<usize> = (0..self.state.chains.len()).collect();
        let swept = mantra_exec::map(Axis::Subject, &indices, |&i| {
            let mut chain = self.state.chains[i].clone();
            match bound(plan, self.target, i) {
                Ok(plan_i) => {
                    chain.sweep(
                        &plan_i,
                        &self.target.population().subjects[i],
                        &whitening,
                        key,
                        &settings,
                        solver,
                    );
                    Ok(chain)
                }
                Err(error) => Err(error.to_string()),
            }
        });
        for (i, outcome) in swept.into_iter().enumerate() {
            match outcome {
                Ok(chain) => self.state.chains[i] = chain,
                Err(message) => self.fail("subjects", message),
            }
        }
        Ok(())
    }

    /// 2. Omega, given the effects: the exact units, then a walk on the rest.
    fn sweep_omega(&mut self, iteration: usize, adapting: bool) -> Result<()> {
        let plan = self.target.plan_at_population(&self.state.population)?;
        let whitening = subject_whitening(&plan)?;
        let eta = self.effects(&whitening);
        let mut population = self.state.population.clone();
        let mut moved = false;
        for unit in &self.blocks.exact {
            let q = unit.effects.len();
            let mut scatter = Accumulator::matrix(self.order(), q, q);
            for eta_i in &eta {
                let term: Vec<Vec<f64>> = (0..q)
                    .map(|a| {
                        (0..q)
                            .map(|b| eta_i[unit.effects[a]] * eta_i[unit.effects[b]])
                            .collect()
                    })
                    .collect();
                scatter.add(&term);
            }
            let scatter = scatter.finish();
            let scale: Vec<Vec<f64>> = (0..q)
                .map(|a| {
                    (0..q)
                        .map(|b| unit.density.scale[a][b] + scatter[a][b])
                        .collect()
                })
                .collect();
            let posterior = InverseWishartDensity::new(unit.density.nu + eta.len() as f64, scale)?;
            let mut rng = self.stream(iteration, &format!("omega_exact/{}", unit.factor));
            let coordinates =
                crate::population_prior::predictive::draw_inverse_wishart(&posterior, &mut rng)?;
            for (&index, value) in unit.coordinates.iter().zip(coordinates) {
                population[index] = value;
            }
            self.state.counts.omega_exact_draws += 1;
            moved = true;
        }
        if !self.blocks.omega_walk.is_empty() {
            let mut rng = self.stream(iteration, "omega_walk");
            let current_plan = self.target.plan_at_population(&population)?;
            let mut current = self.latent_term(&subject_whitening(&current_plan)?, &eta)?
                + self.prior_term(&population)?;
            for (walked, &index) in self.blocks.omega_walk.iter().enumerate() {
                let xi = rng.sample_standard_normal();
                let uniform = rng.sample_uniform();
                let mut candidate = population.clone();
                candidate[index] += self.state.walk_scales[walked] * xi;
                self.state.counts.omega_walk.proposed += 1;
                let value = self
                    .target
                    .plan_at_population(&candidate)
                    .and_then(|plan| subject_whitening(&plan))
                    .and_then(|whitening| {
                        Ok(self.latent_term(&whitening, &eta)? + self.prior_term(&candidate)?)
                    });
                let accepted = match value {
                    Ok(value) if value.is_finite() && math::ln(uniform) < current - value => {
                        population = candidate;
                        current = value;
                        self.state.counts.omega_walk.accepted += 1;
                        moved = true;
                        true
                    }
                    Ok(_) => false,
                    Err(error) => {
                        self.state.counts.omega_walk.failed += 1;
                        self.fail("omega_walk", error.to_string());
                        false
                    }
                };
                self.adapt(walked, accepted, adapting);
            }
        }
        if moved {
            let to = self.target.plan_at_population(&population)?;
            let before = self.state.chains.clone();
            self.state.readings[usize::from(!adapting)] += 1;
            match self.rebase_to(&whitening, &to) {
                Ok(()) => self.state.population = population,
                Err(error) => {
                    self.state.chains = before;
                    self.fail(
                        "omega",
                        format!("the effects have no density at Omega's new draw: {error}"),
                    );
                }
            }
        }
        Ok(())
    }

    /// The mean step's Gaussian proposal for `delta` at population `c`, where the effects'
    /// Gaussian in `delta` has precision `g` and linear term `r`: that Gaussian times the prior's
    /// local quadratic on `coordinates` at `c` (its Hessian and gradient there), or the effects'
    /// Gaussian alone where the sum has no factor. Built the same way at both ends of a move, so the
    /// step's ratio is exact under any prior and one where the prior is Gaussian on the chart.
    fn shear_proposal(
        &self,
        coordinates: &[usize],
        g: &[Vec<f64>],
        r: &[f64],
        c: &[f64],
    ) -> Result<ShearProposal> {
        let prior = self.target.prior();
        let (density, _) = prior.chart_density_with(c, &self.state.auxiliary)?;
        let hessian = prior.hessian_with(c, &self.state.auxiliary)?;
        let k = coordinates.len();
        let mut with_prior = g.to_vec();
        for (x, &i) in coordinates.iter().enumerate() {
            for (y, &j) in coordinates.iter().enumerate() {
                with_prior[x][y] += hessian[i][j];
            }
        }
        let (precision, linear, factor) = match cholesky(&with_prior) {
            Ok(factor) => (
                with_prior,
                (0..k)
                    .map(|x| r[x] - density.gradient[coordinates[x]])
                    .collect::<Vec<f64>>(),
                factor,
            ),
            Err(_) => {
                let factor = cholesky(g).map_err(|error| {
                    MantraError::Numerical(format!(
                        "metropolis-gibbs: the mean regression has no factor ({error})"
                    ))
                })?;
                (g.to_vec(), r.to_vec(), factor)
            }
        };
        let mean = mantra_engine::solve_cholesky(&factor, &linear)?;
        Ok(ShearProposal {
            precision,
            factor,
            mean,
        })
    }

    /// 3. The mu-referenced coefficients, by the shear that holds every individual parameter.
    fn sweep_mean(&mut self, iteration: usize, adapting: bool) -> Result<()> {
        let Some(block) = &self.blocks.mean else {
            return Ok(());
        };
        let plan = self.target.plan_at_population(&self.state.population)?;
        let basis = plan.omega_lower()?.to_vec();
        let zs: Vec<Vec<f64>> = self.state.chains.iter().map(|c| c.z.clone()).collect();
        let regression = MeanRegression::new(&plan, &block.design, &basis, &zs, self.order())?;
        let k = block.columns.len();
        let g: Vec<Vec<f64>> = block
            .columns
            .iter()
            .map(|&a| {
                block
                    .columns
                    .iter()
                    .map(|&b| regression.gram[a][b])
                    .collect()
            })
            .collect();
        let r: Vec<f64> = block.columns.iter().map(|&a| regression.rhs[a]).collect();
        let c0 = self.state.population.clone();
        let forward = match self.shear_proposal(&block.coordinates, &g, &r, &c0) {
            Ok(found) => found,
            Err(error) => {
                self.state.counts.mean.proposed += 1;
                self.state.counts.mean.failed += 1;
                self.fail("mean", error.to_string());
                return Ok(());
            }
        };
        let mut rng = self.stream(iteration, "mean");
        let xi = rng.sample_standard_normal_vector(k);
        let uniform = rng.sample_uniform();
        let delta = forward.draw(&xi);
        let mut candidate = c0.clone();
        for (x, &index) in block.coordinates.iter().enumerate() {
            candidate[index] += delta[x];
        }
        self.state.counts.mean.proposed += 1;
        // The proposal from the candidate back: the effects' linear term there is `r - G delta`.
        let gd: Vec<f64> = (0..k)
            .map(|x| (0..k).map(|y| g[x][y] * delta[y]).sum::<f64>())
            .collect();
        let r_then: Vec<f64> = r.iter().zip(&gd).map(|(a, b)| a - b).collect();
        let evaluated = self.prior_term(&candidate).and_then(|prior_then| {
            let backward = self.shear_proposal(&block.coordinates, &g, &r_then, &candidate)?;
            Ok((prior_then, backward))
        });
        let (prior_then, backward) = match evaluated {
            Ok(found) => found,
            Err(error) => {
                self.state.counts.mean.failed += 1;
                self.fail("mean", error.to_string());
                return Ok(());
            }
        };
        let prior_now = self.prior_term(&c0)?;
        // ln T(delta) - ln T(0): the effects' Gaussian in delta, exact, and the prior.
        let dot = |u: &[f64], v: &[f64]| -> f64 { u.iter().zip(v).map(|(a, b)| a * b).sum() };
        let target_change = -0.5 * dot(&delta, &gd) + dot(&delta, &r) - (prior_then - prior_now);
        let back: Vec<f64> = delta.iter().map(|d| -d).collect();
        let log_ratio = target_change + backward.log_density(&back) - forward.log_density(&delta);
        if !(prior_then.is_finite() && math::ln(uniform) < log_ratio) {
            return Ok(());
        }
        // The move: every effect sheared, and the observation terms read again.
        let shift = regression.shift(&block.columns, &delta, self.state.chains.len());
        let candidate_plan = self.target.plan_at_population(&candidate)?;
        let whitening = subject_whitening(&candidate_plan)?;
        self.state.readings[usize::from(!adapting)] += 1;
        let indices: Vec<usize> = (0..self.state.chains.len()).collect();
        let moved = mantra_exec::try_map(Axis::Subject, &indices, |&i| {
            let mut chain = self.state.chains[i].clone();
            let before = chain.observation_nll;
            for (z, d) in chain.z.iter_mut().zip(&shift[i]) {
                *z -= d;
            }
            let held = self.read_again(&mut chain, i, &candidate_plan, &whitening)?;
            let tolerance = 1e-9 * before.abs().max(1.0);
            if (chain.observation_nll - before).abs() > tolerance {
                return Err(MantraError::Numerical(format!(
                    "subject {}'s observation term moved from {before} to {} under the move of \
                     its mu-referenced coefficients that holds its individual parameters: the \
                     plan's mu-reference does not hold there",
                    self.target.population().subjects[i].subject.0,
                    chain.observation_nll
                )));
            }
            Ok((chain, held))
        });
        match moved {
            Ok(read) => {
                self.take_states(read);
                self.state.population = candidate;
                self.state.counts.mean.accepted += 1;
            }
            Err(error) => {
                self.state.counts.mean.failed += 1;
                self.fail("mean", error.to_string());
            }
        }
        Ok(())
    }

    /// 4. A random walk on every other coordinate, one at a time.
    fn sweep_walk(&mut self, iteration: usize, adapting: bool) -> Result<()> {
        if self.blocks.walk.is_empty() {
            return Ok(());
        }
        let plan = self.target.plan_at_population(&self.state.population)?;
        let whitening = subject_whitening(&plan)?;
        let eta = self.effects(&whitening);
        let offset = self.blocks.omega_walk.len();
        let mut rng = self.stream(iteration, "walk");
        let mut current = self.observation_sum() + self.prior_term(&self.state.population)?;
        for (w, &index) in self.blocks.walk.iter().enumerate() {
            let walked = offset + w;
            let xi = rng.sample_standard_normal();
            let uniform = rng.sample_uniform();
            let mut candidate = self.state.population.clone();
            candidate[index] += self.state.walk_scales[walked] * xi;
            self.state.counts.walk.proposed += 1;
            let rescored = self.blocks.rescored.contains(&index);
            if rescored {
                self.hold(&eta)?;
            }
            let evaluated = self
                .target
                .plan_at_population(&candidate)
                .and_then(|plan| {
                    let held = self.held.as_deref().filter(|_| rescored);
                    self.observations(&plan, &eta, held)
                })
                .and_then(|(terms, solved)| {
                    let mut sum = Accumulator::scalar(self.order());
                    for term in &terms {
                        sum.add(term);
                    }
                    Ok(((terms, solved), sum.finish() + self.prior_term(&candidate)?))
                });
            let accepted = match evaluated {
                Ok(((terms, solved), value))
                    if value.is_finite() && math::ln(uniform) < current - value =>
                {
                    if !rescored {
                        self.held = solved;
                    }
                    for (chain, term) in self.state.chains.iter_mut().zip(terms) {
                        chain.observation_nll = term;
                    }
                    self.state.population = candidate;
                    current = value;
                    self.state.counts.walk.accepted += 1;
                    true
                }
                Ok((_, value)) => {
                    if value == f64::INFINITY {
                        self.state.counts.walk.zero_density += 1;
                    }
                    false
                }
                Err(error) => {
                    self.state.counts.walk.failed += 1;
                    self.fail("walk", error.to_string());
                    false
                }
            };
            self.adapt(walked, accepted, adapting);
        }
        Ok(())
    }

    /// Step 5: the hyperparameters of the prior's hierarchical factors (issue #379), given the
    /// coefficients alone (no data pass): drawn exactly where the conditional has a sampler (the
    /// Bayesian group LASSO's scales, and its rate under the conjugate gamma), walked one at a
    /// time on their log scales elsewhere (the regularized horseshoe's, a rate under any other
    /// declared law).
    fn sweep_hyper(&mut self, iteration: usize, adapting: bool) -> Result<()> {
        let prior = self.target.prior();
        let factors = prior.shrinkage_factors();
        if factors.is_empty() {
            return Ok(());
        }
        let offset = self.blocks.walked().len();
        let mut rng = self.stream(iteration, "hyper");
        for (f, shrinkage, range) in factors {
            let beta: Vec<f64> = prior
                .factor_indices(f)
                .iter()
                .map(|&i| self.state.population[i])
                .collect();
            let current = self.state.auxiliary[range.clone()].to_vec();
            let (mut a, walked_indices) =
                shrinkage.conditional_auxiliary(&beta, &current, &mut rng)?;
            if walked_indices.len() < a.len() {
                self.state.counts.hyper_exact_draws += 1;
            }
            if walked_indices.is_empty() {
                self.state.auxiliary[range].copy_from_slice(&a);
                continue;
            }
            let mut value = shrinkage.centred(&beta, &a)?.value;
            for j in walked_indices {
                let walked = offset + range.start + j;
                let xi = rng.sample_standard_normal();
                let uniform = rng.sample_uniform();
                let mut candidate = a.clone();
                candidate[j] += self.state.walk_scales[walked] * xi;
                self.state.counts.hyper_walk.proposed += 1;
                let accepted = match shrinkage.centred(&beta, &candidate) {
                    Ok(term)
                        if term.value.is_finite() && math::ln(uniform) < value - term.value =>
                    {
                        a = candidate;
                        value = term.value;
                        self.state.counts.hyper_walk.accepted += 1;
                        true
                    }
                    Ok(_) => false,
                    Err(error) => {
                        self.state.counts.hyper_walk.failed += 1;
                        self.fail("hyper", error.to_string());
                        false
                    }
                };
                self.adapt(walked, accepted, adapting);
            }
            self.state.auxiliary[range].copy_from_slice(&a);
        }
        Ok(())
    }

    fn counts(&self) -> GibbsCounts {
        let mut counts = self.state.counts.clone();
        for chain in &self.state.chains {
            for k in 0..3 {
                counts.subjects[k].add(&chain.counts[k]);
            }
        }
        counts
    }

    /// One sweep at `iteration`, and the draw it ends at.
    fn sweep(
        &mut self,
        iteration: usize,
        adapting: bool,
        retain_latent: bool,
    ) -> Result<GibbsDraw> {
        let plan = self.target.plan_at_population(&self.state.population)?;
        self.sweep_subjects(&plan, iteration, adapting)?;
        self.sweep_population(iteration, adapting, retain_latent)
    }

    /// A sweep after its subjects' blocks: blocks 2 to 5, and the draw.
    fn sweep_population(
        &mut self,
        iteration: usize,
        adapting: bool,
        retain_latent: bool,
    ) -> Result<GibbsDraw> {
        // The subjects' sweeps moved the state.
        self.held = None;
        self.sweep_omega(iteration, adapting)?;
        self.sweep_mean(iteration, adapting)?;
        self.sweep_walk(iteration, adapting)?;
        self.sweep_hyper(iteration, adapting)?;
        let plan = self.target.plan_at_population(&self.state.population)?;
        let whitening = subject_whitening(&plan)?;
        let eta = self.effects(&whitening);
        let (density, _) = self
            .target
            .prior()
            .chart_density_with(&self.state.population, &self.state.auxiliary)?;
        Ok(GibbsDraw {
            population: self.state.population.clone(),
            auxiliary: self.state.auxiliary.clone(),
            parts: PotentialParts {
                likelihood: self.observation_sum(),
                latent: self.latent_term(&whitening, &eta)?,
                prior: density.prior,
                jacobian: density.jacobian,
            },
            latent: retain_latent.then_some(eta),
        })
    }
}

/// One Metropolis-within-Gibbs chain per start on the posterior `target`, each warmed up and then
/// sampled on its own keyed streams, on the chain axis of the execution layer; with
/// `retain_latent`, every draw keeps each subject's random effects. A chain that cannot start
/// fails the run, the lowest such chain named. Checkpointed where checkpoints are installed
/// (`crate::checkpointing`), in segments of `every` sweeps.
pub fn run_gibbs_chains(
    target: &PosteriorTarget,
    settings: &GibbsSettings,
    schedule: &ChainSchedule,
    starts: &[GibbsStart],
    retain_latent: bool,
    threads: Option<usize>,
) -> Result<Vec<GibbsChainRun>> {
    settings.validate()?;
    if starts.is_empty() {
        return Err(MantraError::Validation(
            "metropolis-gibbs: a run needs at least one chain".into(),
        ));
    }
    let blocks = Blocks::new(target)?;
    if mantra_engine::ode_batch::is_installed() {
        return mantra_exec::scope(threads, || {
            run_chains_in_step(target, settings, &blocks, schedule, starts, retain_latent)
        })?;
    }
    let runs = mantra_exec::map_outer(Axis::Chain, threads, starts.len(), |chain| {
        run_chain(
            target,
            settings,
            &blocks,
            schedule,
            chain,
            &starts[chain],
            retain_latent,
        )
    })?;
    runs.into_iter().collect()
}

fn run_chain(
    target: &PosteriorTarget,
    settings: &GibbsSettings,
    blocks: &Blocks,
    schedule: &ChainSchedule,
    chain: usize,
    start: &GibbsStart,
    retain_latent: bool,
) -> Result<GibbsChainRun> {
    let mut run = RunningChain::start(target, settings, blocks, schedule, chain, start)?;
    for iteration in run.draws.len()..run.total {
        run.before(iteration);
        let adapting = iteration < run.warmup;
        let draw = run.sampler.sweep(iteration, adapting, retain_latent)?;
        run.after(iteration, draw)?;
    }
    Ok(run.finish())
}

/// [`run_chain`] of every start, a sweep of each at a time, so that one batch at the installed back
/// end (issue #480) holds the subjects' proposals of all the chains. A chain reads its own streams in
/// its own order and nothing of another's, so each is the run it is alone, its failure included; one
/// resumed further on waits for the others.
fn run_chains_in_step(
    target: &PosteriorTarget,
    settings: &GibbsSettings,
    blocks: &Blocks,
    schedule: &ChainSchedule,
    starts: &[GibbsStart],
    retain_latent: bool,
) -> Result<Vec<GibbsChainRun>> {
    let unit = mantra_exec::progress::Unit::Axis(Axis::Chain);
    let progress = mantra_exec::progress::counter(unit, Some(starts.len()));
    let subjects = &target.population().subjects;
    let solver = target.policy().generic_ode_solver;
    let mut runs: Vec<Result<RunningChain>> = starts
        .iter()
        .enumerate()
        .map(|(chain, start)| RunningChain::start(target, settings, blocks, schedule, chain, start))
        .collect();
    for iteration in 0..schedule.warmup + schedule.draws {
        let adapting = iteration < schedule.warmup;
        // Each chain's plan and factor, or its failure, with which it ends.
        let mut plans = Vec::new();
        for (chain, entry) in runs.iter_mut().enumerate() {
            let Some(run) = entry
                .as_mut()
                .ok()
                .filter(|run| run.draws.len() == iteration)
            else {
                continue;
            };
            run.before(iteration);
            let plan = target.plan_at_population(&run.sampler.state.population);
            match plan.and_then(|plan| Ok((subject_whitening(&plan)?, plan))) {
                Ok((whitening, plan)) => plans.push((chain, plan, whitening)),
                Err(error) => *entry = Err(error),
            }
        }
        // Each subject under each of those plans, chain by chain.
        let pairs: Vec<(usize, usize)> = (0..plans.len())
            .flat_map(|at| (0..subjects.len()).map(move |i| (at, i)))
            .collect();
        let bound_plans = mantra_exec::map(Axis::Subject, &pairs, |&(at, i)| {
            bound(&plans[at].1, target, i)
        });
        let mut lanes = Vec::with_capacity(pairs.len());
        let mut of_chain = bound_plans.chunks(subjects.len().max(1));
        for (chain, run) in runs.iter_mut().enumerate() {
            let Some((_, _, whitening)) = plans.iter().find(|(at, _, _)| *at == chain) else {
                continue;
            };
            let sampler = &mut run.as_mut().expect("a chain with a plan").sampler;
            let key = SweepKey {
                seed: sampler.seed,
                run: &sampler.run,
                iteration,
                chain,
            };
            let bound_plans = of_chain.next().unwrap_or_default();
            let states = sampler.state.chains.iter_mut().zip(bound_plans);
            lanes.extend(states.zip(subjects).filter_map(|((state, plan), subject)| {
                Some(ChainOfSubject {
                    model: plan.as_ref().ok()?,
                    subject,
                    whitening,
                    key,
                    chain: state,
                })
            }));
        }
        sweep_together(&mut lanes, &settings.sweep(adapting), solver)?;
        // The other blocks of each chain, on its own.
        let mut of_chain = bound_plans.chunks(subjects.len().max(1));
        for (chain, _, _) in &plans {
            let run = runs[*chain].as_mut().expect("a chain with a plan");
            for unbound in of_chain.next().unwrap_or_default() {
                if let Err(error) = unbound {
                    run.sampler.fail("subjects", error.to_string());
                }
            }
            let swept = run
                .sampler
                .sweep_population(iteration, adapting, retain_latent)
                .and_then(|draw| run.after(iteration, draw));
            if let Err(error) = swept {
                runs[*chain] = Err(error);
            }
        }
    }
    let finished = runs.into_iter().map(|run| {
        progress.tick();
        Ok(run?.finish())
    });
    finished.collect()
}

/// A chain of a run, with the draws it has made and where they are checkpointed.
struct RunningChain<'t, 'a> {
    sampler: GibbsChain<'t, 'a>,
    segments: Segments,
    draws: Vec<GibbsDraw>,
    warmup: usize,
    total: usize,
}

impl<'t, 'a> RunningChain<'t, 'a> {
    /// The chain at its start, or after the draws its checkpoints hold.
    fn start(
        target: &'t PosteriorTarget<'a>,
        settings: &'t GibbsSettings,
        blocks: &'t Blocks,
        schedule: &ChainSchedule,
        chain: usize,
        start: &GibbsStart,
    ) -> Result<Self> {
        let total = schedule.warmup + schedule.draws;
        let (segments, draws, resumed) = Segments::resume::<GibbsDraw, GibbsState>(
            &format!("metropolis-gibbs/{}/chain-{chain}", schedule.run),
            total,
        )?;
        let mut sampler = GibbsChain::new(target, settings, blocks, schedule, chain, start)?;
        if let Some(state) = resumed {
            sampler.state = state;
        }
        Ok(Self {
            sampler,
            segments,
            draws,
            warmup: schedule.warmup,
            total,
        })
    }

    /// Before the sweep at `iteration`: where the warm-up has ended, its counts are set aside.
    fn before(&mut self, iteration: usize) {
        if iteration == self.warmup && self.sampler.state.warmup_counts.is_none() {
            self.sampler.state.warmup_counts = Some(self.sampler.counts());
            self.sampler.state.warmup_failures = self.sampler.take_failures();
        }
    }

    /// Keeps the draw of the sweep at `iteration`.
    fn after(&mut self, iteration: usize, draw: GibbsDraw) -> Result<()> {
        self.draws.push(draw);
        let (draws, sampler) = (&self.draws, &self.sampler);
        self.segments.after(
            iteration + 1,
            self.total,
            |range| draws[range].to_vec(),
            || sampler.state.clone(),
        )
    }

    fn finish(self) -> GibbsChainRun {
        let Self {
            mut sampler,
            mut draws,
            warmup,
            ..
        } = self;
        let blocks = sampler.blocks;
        let total_counts = sampler.counts();
        let warmup_counts = sampler
            .state
            .warmup_counts
            .clone()
            .unwrap_or_else(|| total_counts.clone());
        let sampling_draws = draws.split_off(warmup);
        let labels = sampler.target.labels();
        GibbsChainRun {
            chain: sampler.chain,
            draws: sampling_draws,
            sampling: total_counts.minus(&warmup_counts),
            warmup: warmup_counts,
            walk_scales: blocks
                .walked()
                .iter()
                .zip(&sampler.state.walk_scales)
                .map(|(&index, &scale)| (labels[index].clone(), scale))
                .chain(
                    sampler
                        .target
                        .auxiliary_labels()
                        .iter()
                        .zip(&sampler.state.walk_scales[blocks.walked().len()..])
                        .filter(|_| sampler.state.counts.hyper_walk.proposed > 0)
                        .map(|(label, &scale)| (label.clone(), scale)),
                )
                .collect(),
            failures: sampler.take_failures(),
            warmup_failures: sampler.state.warmup_failures.clone(),
            readings: sampler.state.readings,
        }
    }
}
