//! The complete-data (Louis) information of a single-level plan at a point (issue #54,
//! `docs/saem.md`).
//!
//! Louis' identity writes the observed information of the marginal likelihood as a conditional
//! expectation over each subject's latent vector given its records:
//!
//! ```text
//! I(theta) = sum_i  E[ d2 Q_i | y_i ]  -  Cov[ d Q_i | y_i ],     Q_i = -ln p(y_i, latent_i | theta)
//! ```
//!
//! and Fisher's identity writes the marginal score as `sum_i E[d Q_i | y_i]`. Both expectations
//! are estimated here from Metropolis-Hastings draws of `p(eta_i | y_i, theta)`
//! (`mantra_engine::conditional_sampler`), the derivatives from the exact joint blocks the
//! closures read (`subject_whitened_joint_blocks_at`), over the closures' chart `[fixed;
//! residual; omega_log_cholesky]`. It is the exact marginal likelihood's observed information, to
//! Monte Carlo error: no Laplace approximation enters, which is what it is for (auditing a
//! Laplace-based curvature where the conditional distribution is far from Gaussian). It is never
//! "the FIM": it is an observed information at the realized records, estimated stochastically,
//! and every result carries its seed, its draw counts and its Monte Carlo error.
//!
//! **Which latent variable.** The identity holds for any latent variable in bijection with the
//! random effects, and its two terms depend on the choice while their difference does not. With
//! the effects themselves held fixed, a mu-referenced population parameter acts through every
//! record: the two terms are then each of the size of the records' information and cancel to the
//! (much smaller) marginal information, and a Monte Carlo estimate of the difference has no
//! digits (on the linear-Gaussian fixture 98.5% of the first term is cancelled). With the
//! individual parameter held fixed instead, `phi = mu + x'beta + eta`, the population parameter
//! acts through the prior alone and the cancellation is the shrinkage, no more. A
//! [`LatentCentering`] declares that change of variable for the coordinates it lists, and the
//! derivatives at fixed `phi` are the chain rule on the blocks at fixed `eta`:
//!
//! ```text
//! D_c = d/d theta_c - sum_j K_cj d/d eta_j,     K_cj = d phi_j / d theta_c
//! ```
//!
//! exact where `phi_j` is affine in the chart coordinates, which is what a centering lists.
//!
//! **FREM plans** (issue #213). A baseline FREM subject's observed covariates are data: the
//! chains sample `p(eta | y, c_O)` and the complete-data density carries the covariate term, over
//! the chart `[fixed; residual; omega; frem]`. The result is the observed information of the
//! joint observed-data likelihood `p(y, c_O)` under each subject's own covariate mask, with the
//! missing covariates integrated in closed form (see `frem_scope`). The covariate term is
//! differentiated in the basis that moves with Omega's chart, `eta = B(c) w`, and the latent
//! variable is still the effects themselves (or a centered coordinate's individual parameter):
//! [`HeldEffects`] is the chain rule from the blocks at fixed `w` to the derivatives at fixed
//! `eta`. With `w` held instead, an Omega coordinate acts through every record as an uncentered
//! mean does, and the estimate of its entries has no digits.

#![allow(clippy::needless_range_loop)]

use crate::population_conditional_nll_closure::{
    subject_moving_joint_blocks_at, subject_whitened_joint_blocks_at, theta_parameter_names,
    OmegaPrecomputedDerivatives, SubjectJointBlocks,
};
use crate::{InformationKind, InformationMatrix};
use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::chain_diagnostics::{batch_means_error, split_r_hat};
use mantra_engine::conditional_sampler::{
    subject_whitening, sweep_together, ChainOfSubject, ConditionalChain, KernelCounts, SweepKey,
    SweepSettings,
};
use mantra_engine::ode_batch::{self, OdeBatchOrder};
use mantra_engine::prior_whitening::PriorWhitening;
use mantra_engine::solve_cholesky_forward_substitution;
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// One chart coordinate whose individual parameter, not its random effect, is the latent
/// variable: `phi_j = ... + value_i * theta_c + eta_j` for subject `i`.
#[derive(Debug, Clone, PartialEq)]
pub struct CenteredCoordinate {
    /// The coordinate's position in the closures' theta.
    pub theta: usize,
    /// The random effect's position.
    pub effect: usize,
    /// `d phi_j / d theta_c` per subject, in the population's order: one for an intercept on its
    /// own chart, the regressor for a covariate coefficient.
    pub values: Vec<f64>,
    pub name: String,
}

/// The latent variable Louis' identity is taken over (see the module doc).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LatentCentering {
    pub coordinates: Vec<CenteredCoordinate>,
}

impl LatentCentering {
    /// The random effects themselves.
    pub fn none() -> Self {
        Self::default()
    }

    pub fn names(&self) -> Vec<String> {
        self.coordinates.iter().map(|c| c.name.clone()).collect()
    }

    /// The complete-data gradient and Hessian over theta at fixed individual parameters, from
    /// the blocks at fixed effects, for subject `subject` (its index in the population).
    /// `lower` is the factor the blocks' whitened coordinates are in.
    pub fn apply(
        &self,
        subject: usize,
        lower: &[Vec<f64>],
        blocks: &SubjectJointBlocks,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        let mut gradient = blocks.theta_gradient.clone();
        let mut hessian = blocks.theta_hessian.clone();
        if self.coordinates.is_empty() {
            return Ok((gradient, hessian));
        }
        let k = gradient.len();
        let q = lower.len();
        // K_c = value_ic (L^-1 e_j)': d/d eta_j in the whitened coordinates.
        let mut shift = vec![vec![0.0; q]; k];
        for coordinate in &self.coordinates {
            let value = *coordinate.values.get(subject).ok_or_else(|| {
                MantraError::Validation("a latent centering for another population".into())
            })?;
            let mut unit = vec![0.0; q];
            unit[coordinate.effect] = 1.0;
            let direction = solve_cholesky_forward_substitution(lower, &unit)?;
            for r in 0..q {
                shift[coordinate.theta][r] += value * direction[r];
            }
        }
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        // H_zz K_d', once per column.
        let curved: Vec<Vec<f64>> = (0..k)
            .map(|d| {
                (0..q)
                    .map(|r| dot(&blocks.eta_hessian[r], &shift[d]))
                    .collect()
            })
            .collect();
        for c in 0..k {
            gradient[c] -= dot(&shift[c], &blocks.eta_gradient);
            for d in 0..k {
                hessian[c][d] += -dot(&shift[c], &blocks.cross[d])
                    - dot(&shift[d], &blocks.cross[c])
                    + dot(&shift[c], &curved[d]);
            }
        }
        Ok((gradient, hessian))
    }
}

/// How the conditional distributions are sampled.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LouisRequest {
    pub seed: u64,
    /// Chains per subject, each started at the prior mean. The Monte Carlo error is read across
    /// chains, so at least two.
    pub chains: usize,
    /// Sweeps discarded at the start of each chain, during which the random-walk scales adapt;
    /// they are frozen for the kept sweeps.
    pub burn_in_sweeps: usize,
    /// Kept sweeps per chain: one draw each.
    pub draws: usize,
    #[serde(default)]
    pub sweep: SweepSettings,
}

impl Default for LouisRequest {
    fn default() -> Self {
        Self {
            seed: 20_260_054,
            chains: 4,
            burn_in_sweeps: 200,
            draws: 500,
            sweep: SweepSettings::default(),
        }
    }
}

impl LouisRequest {
    pub fn validate(&self) -> Result<()> {
        if self.chains < 2 {
            return Err(MantraError::Validation(
                "louis.chains must be at least two: the Monte Carlo error is read across chains"
                    .into(),
            ));
        }
        if self.draws < 4 {
            return Err(MantraError::Validation(
                "louis.draws must be at least four per chain".into(),
            ));
        }
        self.sweep.validate()
    }
}

/// The run id of every chain stream of the operator.
const STREAM_RUN: &str = "louis/v1";

/// The Louis information at a point, with what its estimate rests on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LouisInformation {
    /// The observed information of the marginal negative log-likelihood, by Louis' identity.
    pub information: InformationMatrix,
    /// The Monte Carlo standard error of each entry: the standard deviation of the chains' own
    /// estimates over the square root of their number. It assumes each chain is long against its
    /// autocorrelation time, and it does not see a mode no chain visited. It is itself an estimate
    /// from `chains` values: an entry's error over its standard error follows a Student's t with
    /// `standard_error_degrees_of_freedom`, not a normal (with four chains, 14% of entries are
    /// more than two standard errors out and 6% more than three).
    pub standard_error: Vec<Vec<f64>>,
    /// `chains - 1`.
    pub standard_error_degrees_of_freedom: usize,
    /// The marginal negative log-likelihood's gradient by Fisher's identity, and its standard
    /// error across chains.
    pub score: Vec<f64>,
    pub score_standard_error: Vec<f64>,
    /// The first term of the identity, `sum_i E[d2 Q_i | y_i]`, under the declared latent
    /// variable.
    pub expected_complete_information: Vec<Vec<f64>>,
    /// The chart coordinates whose individual parameter is the latent variable.
    pub centered: Vec<String>,
    pub request: LouisRequest,
    pub subjects: usize,
    /// Per kernel, over every chain and subject, burn-in included.
    pub proposals: [KernelCounts; 3],
    /// Subjects with a proposal whose evaluation failed numerically (counted in its kernel's
    /// `failed`, never accepted), with the first message.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_proposals: Vec<(SubjectId, String)>,
    /// The largest split R-hat of a random effect over subjects, and the subject and effect it
    /// is at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_r_hat: Option<(f64, SubjectId, String)>,
    /// The smallest batch-means effective sample size of a random effect over subjects.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smallest_effective_sample_size: Option<(f64, SubjectId, String)>,
}

/// One chain's sums over its kept draws, for one subject.
struct ChainTerms {
    gradient: Vec<f64>,
    hessian: Vec<Vec<f64>>,
    outer: Vec<Vec<f64>>,
}

struct SubjectTerms {
    chains: Vec<ChainTerms>,
    proposals: [KernelCounts; 3],
    first_failure: Option<String>,
    r_hat: Vec<Option<f64>>,
    effective: Vec<Option<f64>>,
}

/// One subject's Louis term from sums over `count` draws: `mean(H) - (mean(g g') - mean(g)
/// mean(g)')`, with the mean gradient.
fn louis_term(
    gradient: &[f64],
    hessian: &[Vec<f64>],
    outer: &[Vec<f64>],
    count: f64,
) -> (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let k = gradient.len();
    let mean: Vec<f64> = gradient.iter().map(|g| g / count).collect();
    let mut complete = vec![vec![0.0; k]; k];
    let mut information = vec![vec![0.0; k]; k];
    for a in 0..k {
        for b in 0..k {
            complete[a][b] = hessian[a][b] / count;
            information[a][b] = complete[a][b] - (outer[a][b] / count - mean[a] * mean[b]);
        }
    }
    (mean, complete, information)
}

/// The derivatives of a FREM subject's complete-data objective with the effects held fixed, from
/// its blocks in the moving basis (see the module doc).
///
/// With `u = B(c) w + K (theta - theta_0)` held (`K` the centering, zero where none is declared),
/// `w(theta) = B(c)^-1 (u - K (theta - theta_0))` and, for `Q(theta, w)` the blocks' objective
/// plus the prior's normalizing term `ln|B(c)|` that a density of `eta` has and one of `w` has
/// not,
///
/// ```text
/// D_a Q     = Q_a + Q_w . w_a
/// D_a D_b Q = Q_ab + Q_aw . w_b + Q_bw . w_a + w_a' Q_ww w_b + Q_w . w_ab
/// w_a  = -B^-1 K_a                      (a centered coordinate)
/// w_d  = -B^-1 (dB/dc_d) w              (a chart coordinate)
/// w_ad = -B^-1 (dB/dc_d) w_a            (plus the same with a and d exchanged where both are
///                                        chart coordinates, less B^-1 (d2B/dc_a dc_d) w)
/// ```
struct HeldEffects {
    /// The position of the first chart coordinate in theta.
    offset: usize,
    lower: Vec<Vec<f64>>,
    /// Per chart coordinate, the nonzero cells of `dB/dc`.
    first: Vec<Vec<(usize, usize, f64)>>,
    /// The chart pairs `(d, e)`, `d <= e`, with a nonzero `d2B/dc_d dc_e`, and its cells.
    second: Vec<(usize, usize, Vec<(usize, usize, f64)>)>,
    /// `d ln|B| / dc`.
    log_determinant_gradient: Vec<f64>,
}

impl HeldEffects {
    fn new(precomputed: &OmegaPrecomputedDerivatives, theta: usize) -> Result<Self> {
        let basis = precomputed.moving_basis()?;
        let chart = basis.coordinates();
        let mut second = Vec::new();
        for d in 0..chart {
            for e in d..chart {
                let cells = basis.factor_second_derivative(d, e);
                if !cells.is_empty() {
                    second.push((d, e, cells));
                }
            }
        }
        Ok(Self {
            offset: theta - chart,
            lower: basis.factor().to_vec(),
            first: (0..chart)
                .map(|d| basis.factor_first_derivative(d))
                .collect(),
            second,
            log_determinant_gradient: basis
                .log_determinant_gradient()
                .iter()
                .map(|value| 0.5 * value)
                .collect(),
        })
    }

    fn apply(
        &self,
        subject: usize,
        centering: &LatentCentering,
        w: &[f64],
        blocks: &SubjectJointBlocks,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        let k = blocks.theta_gradient.len();
        let q = w.len();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let times = |cells: &[(usize, usize, f64)], v: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; q];
            for &(row, column, value) in cells {
                out[row] += value * v[column];
            }
            out
        };
        // `w_a`, zero for a coordinate that moves no latent coordinate.
        let mut moved = vec![vec![0.0; q]; k];
        let mut shift = vec![vec![0.0; q]; k];
        let mut centered = vec![false; k];
        for coordinate in &centering.coordinates {
            let value = *coordinate.values.get(subject).ok_or_else(|| {
                MantraError::Validation("a latent centering for another population".into())
            })?;
            shift[coordinate.theta][coordinate.effect] += value;
            centered[coordinate.theta] = true;
        }
        for a in 0..k {
            if centered[a] {
                let solved = solve_cholesky_forward_substitution(&self.lower, &shift[a])?;
                moved[a] = solved.iter().map(|v| -v).collect();
            }
        }
        for (d, cells) in self.first.iter().enumerate() {
            if !cells.is_empty() {
                let solved = solve_cholesky_forward_substitution(&self.lower, &times(cells, w))?;
                moved[self.offset + d] = solved.iter().map(|v| -v).collect();
            }
        }
        // `B^-T Q_w`, so that `Q_w . B^-1 x` is a dot product with `x`.
        let mut pulled = vec![0.0; q];
        for i in (0..q).rev() {
            let mut value = blocks.eta_gradient[i];
            for j in i + 1..q {
                value -= self.lower[j][i] * pulled[j];
            }
            pulled[i] = value / self.lower[i][i];
        }
        let curved: Vec<Vec<f64>> = (0..k)
            .map(|a| {
                (0..q)
                    .map(|i| dot(&blocks.eta_hessian[i], &moved[a]))
                    .collect()
            })
            .collect();
        let mut gradient = vec![0.0; k];
        let mut hessian = vec![vec![0.0; k]; k];
        for a in 0..k {
            gradient[a] = blocks.theta_gradient[a] + dot(&blocks.eta_gradient, &moved[a]);
            for b in 0..k {
                hessian[a][b] = blocks.theta_hessian[a][b]
                    + dot(&blocks.cross[a], &moved[b])
                    + dot(&blocks.cross[b], &moved[a])
                    + dot(&moved[a], &curved[b]);
            }
        }
        for (d, cells) in self.first.iter().enumerate() {
            gradient[self.offset + d] += self.log_determinant_gradient[d];
            if cells.is_empty() {
                continue;
            }
            // `Q_w . w_ad = -(B^-T Q_w) . (dB/dc_d) w_a`, in row and column `d`.
            for a in 0..k {
                let term = -dot(&pulled, &times(cells, &moved[a]));
                hessian[a][self.offset + d] += term;
                hessian[self.offset + d][a] += term;
            }
        }
        for (d, e, cells) in &self.second {
            let term = -dot(&pulled, &times(cells, w));
            hessian[self.offset + d][self.offset + e] += term;
            if d != e {
                hessian[self.offset + e][self.offset + d] += term;
            }
        }
        Ok((gradient, hessian))
    }
}

/// The complete-data derivatives of a FREM plan's subjects with the individual parameters held
/// fixed, for a reader that has its own draws (SAEM's stationarity score, issue #308).
pub struct FremCompleteData {
    held: HeldEffects,
}

impl FremCompleteData {
    /// `None` on a plan without FREM; a FREM plan the identity does not cover is refused by name.
    pub fn new(
        model: &ExecutableModelPlan,
        precomputed: &OmegaPrecomputedDerivatives,
    ) -> Result<Option<Self>> {
        if !frem_scope(model, precomputed)? {
            return Ok(None);
        }
        let held = HeldEffects::new(precomputed, theta_parameter_names(model).len())?;
        Ok(Some(Self { held }))
    }

    /// The gradient and Hessian over theta of subject `index` at its whitened effects `z`, `plan`
    /// bound to its covariates.
    #[allow(clippy::too_many_arguments)]
    pub fn derivatives(
        &self,
        index: usize,
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        z: &[f64],
        centering: &LatentCentering,
        precomputed: &OmegaPrecomputedDerivatives,
        solver: GenericOdeSolverPolicy,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        let blocks = subject_moving_joint_blocks_at(plan, subject, z, precomputed, solver)?;
        self.held.apply(index, centering, z, &blocks)
    }
}

const WHAT: &str = "the Louis information (issue #54)";

/// A draw's complete-data gradient and Hessian over the closures' theta.
type Derivatives = (Vec<f64>, Vec<Vec<f64>>);

/// Draws whose blocks are taken together: enough to fill a back end's batch, few enough to hold.
const SCORED_TOGETHER: usize = 1 << 15;

impl ChainTerms {
    fn new(k: usize) -> Self {
        Self {
            gradient: vec![0.0; k],
            hessian: vec![vec![0.0; k]; k],
            outer: vec![vec![0.0; k]; k],
        }
    }

    fn add(&mut self, (gradient, hessian): &Derivatives) {
        for a in 0..gradient.len() {
            self.gradient[a] += gradient[a];
            for b in 0..gradient.len() {
                self.hessian[a][b] += hessian[a][b];
                self.outer[a][b] += gradient[a] * gradient[b];
            }
        }
    }
}

/// One chain's kept draws: each effect's values, and the sums over their blocks.
struct Kept {
    series: Vec<Vec<f64>>,
    sums: ChainTerms,
}

/// The draws of every subject's chains and what is summed over them.
struct Draws<'a> {
    model: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    centering: &'a LatentCentering,
    request: &'a LouisRequest,
    solver: GenericOdeSolverPolicy,
    whitening: PriorWhitening,
    lower: Vec<Vec<f64>>,
    precomputed: OmegaPrecomputedDerivatives,
    held: Option<HeldEffects>,
    k: usize,
}

impl Draws<'_> {
    fn named(&self, subject: &SubjectEvents, error: MantraError) -> MantraError {
        MantraError::Numerical(format!("{WHAT}: subject {}: {error}", subject.subject.0))
    }

    /// The plan bound to `subject`'s covariates, where it reads any.
    fn bound(&self, subject: &SubjectEvents) -> Result<Option<ExecutableModelPlan>> {
        mantra_engine::covariates::bind_subject_covariates(self.model, subject)
            .map_err(|error| self.named(subject, error))
    }

    fn start(
        &self,
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
    ) -> Result<ConditionalChain> {
        let origin = vec![0.0; self.lower.len()];
        ConditionalChain::start(plan, subject, &self.whitening, origin, self.solver)
            .map_err(|error| self.named(subject, error))
    }

    fn sweeps(&self) -> usize {
        self.request.burn_in_sweeps + self.request.draws
    }

    fn settings(&self, sweep: usize) -> SweepSettings {
        SweepSettings {
            adapt: sweep < self.request.burn_in_sweeps,
            ..self.request.sweep
        }
    }

    fn key(&self, sweep: usize, chain: usize) -> SweepKey<'static> {
        SweepKey {
            seed: self.request.seed,
            run: STREAM_RUN,
            iteration: sweep,
            chain,
        }
    }

    fn kept(&self) -> Kept {
        Kept {
            series: vec![Vec::with_capacity(self.request.draws); self.lower.len()],
            sums: ChainTerms::new(self.k),
        }
    }

    fn keep(&self, chain: &ConditionalChain, kept: &mut Kept) {
        for (series, eta) in kept.series.iter_mut().zip(chain.eta(&self.whitening)) {
            series.push(eta);
        }
    }

    /// The complete-data derivatives of subject `i` at a chain's whitened state `z`.
    fn derivatives(
        &self,
        i: usize,
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        z: &[f64],
    ) -> Result<Derivatives> {
        let (precomputed, solver) = (&self.precomputed, self.solver);
        match &self.held {
            // The chain's whitened state is the moving basis' latent vector here
            // ([`frem_scope`]), and its blocks carry the covariate term.
            Some(held) => {
                let blocks = subject_moving_joint_blocks_at(plan, subject, z, precomputed, solver)
                    .map_err(|error| self.named(subject, error))?;
                held.apply(i, self.centering, z, &blocks)
            }
            None => {
                let eta = self.whitening.latent(z);
                let blocks =
                    subject_whitened_joint_blocks_at(plan, subject, &eta, precomputed, solver)
                        .map_err(|error| self.named(subject, error))?;
                self.centering.apply(i, &self.lower, &blocks)
            }
        }
    }

    /// One subject's terms from its chains, in order.
    fn terms(&self, chains: Vec<(ConditionalChain, Kept)>) -> SubjectTerms {
        let mut found = SubjectTerms {
            chains: Vec::with_capacity(chains.len()),
            proposals: [KernelCounts::default(); 3],
            first_failure: None,
            r_hat: Vec::new(),
            effective: Vec::new(),
        };
        // Per effect, per chain, the kept draws: what the chain diagnostics read.
        let mut series = vec![Vec::with_capacity(chains.len()); self.lower.len()];
        for (chain, kept) in chains {
            for kernel in 0..3 {
                found.proposals[kernel].add(&chain.counts[kernel]);
            }
            if found.first_failure.is_none() {
                found.first_failure = chain.first_failure;
            }
            for (effect, of_chain) in series.iter_mut().zip(kept.series) {
                effect.push(of_chain);
            }
            found.chains.push(kept.sums);
        }
        let batches = (self.request.draws / 25).clamp(2, 20);
        for effect in &series {
            found.r_hat.push(split_r_hat(effect));
            found
                .effective
                .push(batch_means_error(effect, batches).map(|(_, effective)| effective));
        }
        found
    }

    /// Every subject's terms, a subject at a time.
    fn by_subject(&self) -> Result<Vec<SubjectTerms>> {
        let indices: Vec<usize> = (0..self.population.subjects.len()).collect();
        mantra_exec::try_map(Axis::Subject, &indices, |&i| {
            let subject = &self.population.subjects[i];
            let bound = self.bound(subject)?;
            let plan = bound.as_ref().unwrap_or(self.model);
            let mut chains = Vec::with_capacity(self.request.chains);
            for index in 0..self.request.chains {
                let mut chain = self.start(plan, subject)?;
                let mut kept = self.kept();
                for sweep in 0..self.sweeps() {
                    let key = self.key(sweep, index);
                    let settings = self.settings(sweep);
                    chain.sweep(plan, subject, &self.whitening, key, &settings, self.solver);
                    if sweep >= self.request.burn_in_sweeps {
                        self.keep(&chain, &mut kept);
                        kept.sums
                            .add(&self.derivatives(i, plan, subject, &chain.z)?);
                    }
                }
                chains.push((chain, kept));
            }
            Ok(self.terms(chains))
        })
    }

    /// [`Self::by_subject`] with every chain's proposals, and every kept draw's blocks, evaluated
    /// together at the back end of the run (issue #480). No chain reads a block, so the chains run
    /// on while their draws wait to be scored. The same terms, and the same error where one fails:
    /// the lowest subject's first, in its chains' order.
    fn together(&self) -> Result<Vec<SubjectTerms>> {
        let order = OdeBatchOrder::joint(self.model);
        ode_batch::check_terms(self.model, &self.solver)?;
        ode_batch::check_passes_beside_terms(self.model, &self.solver, order)?;
        let subjects = &self.population.subjects;
        let bound = mantra_exec::try_map(Axis::Subject, subjects, |subject| self.bound(subject));
        // A subject that cannot be bound or started fails the evaluation, after any failure of a
        // lower subject: the subjects in turn end in that error, and give no result.
        let bound = match bound {
            Ok(bound) => bound,
            Err(_) => return self.by_subject(),
        };
        let plans: Vec<(&ExecutableModelPlan, &SubjectEvents)> = bound
            .iter()
            .zip(subjects)
            .map(|(bound, subject)| (bound.as_ref().unwrap_or(self.model), subject))
            .collect();
        let owners: Vec<(usize, usize)> = (0..subjects.len())
            .flat_map(|i| (0..self.request.chains).map(move |index| (i, index)))
            .collect();
        let started = mantra_exec::try_map(Axis::Point, &owners, |&(i, _)| {
            let (plan, subject) = plans[i];
            self.start(plan, subject)
        });
        let Ok(mut chains) = started else {
            return self.by_subject();
        };
        let mut kept: Vec<Kept> = owners.iter().map(|_| self.kept()).collect();
        // The kept draws not scored yet, each with its chain.
        let mut waiting: Vec<(usize, Vec<f64>)> = Vec::new();
        // The first failure of the lowest chain, which is the first of the lowest subject.
        let mut failed: Option<(usize, MantraError)> = None;
        for sweep in 0..self.sweeps() {
            let mut lanes: Vec<ChainOfSubject<'_>> = chains
                .iter_mut()
                .zip(&owners)
                .map(|(chain, &(i, index))| ChainOfSubject {
                    model: plans[i].0,
                    subject: plans[i].1,
                    whitening: &self.whitening,
                    key: self.key(sweep, index),
                    chain,
                })
                .collect();
            sweep_together(&mut lanes, &self.settings(sweep), self.solver)?;
            if sweep < self.request.burn_in_sweeps {
                continue;
            }
            for (at, (chain, kept)) in chains.iter().zip(&mut kept).enumerate() {
                self.keep(chain, kept);
                waiting.push((at, chain.z.clone()));
            }
            if waiting.len() < SCORED_TOGETHER && sweep + 1 < self.sweeps() {
                continue;
            }
            let items: Vec<usize> = waiting.iter().map(|(at, _)| owners[*at].0).collect();
            let axis = Axis::Point;
            let scored = ode_batch::batched_passes_beside_terms(
                axis,
                &self.solver,
                order,
                &plans,
                &items,
                |item| {
                    let i = items[item];
                    self.derivatives(i, plans[i].0, plans[i].1, &waiting[item].1)
                },
            )?;
            for ((at, _), scored) in waiting.drain(..).zip(scored) {
                match scored {
                    Ok(derivatives) => kept[at].sums.add(&derivatives),
                    // A chain's draws are in their order here, so its first failure is kept.
                    Err(error) if failed.as_ref().is_none_or(|(lowest, _)| at < *lowest) => {
                        failed = Some((at, error));
                    }
                    Err(_) => {}
                }
            }
        }
        if let Some((_, error)) = failed {
            return Err(error);
        }
        let mut chains = chains.into_iter().zip(kept);
        Ok(subjects
            .iter()
            .map(|_| self.terms(chains.by_ref().take(self.request.chains).collect()))
            .collect())
    }
}

/// Whether `model` is a FREM plan this identity covers (issue #213), refusing by name the ones
/// it does not.
///
/// A covariate trajectory (issue #212, stage 2) needs nothing here: its measurements are
/// observation records of an endpoint, and a plan with trajectories alone has no FREM block.
///
/// A baseline FREM subject's complete data are `(y, c_O, eta)`: the missing covariates are
/// integrated in closed form (the covariate term is the density of the observed ones given the
/// effects), the chart is `[fixed; residual; omega; frem]`, and the blocks are the ones the
/// Laplace closures read in the basis that moves with Omega's chart, taken to fixed effects by
/// [`HeldEffects`]. A square factor is what that chain rule solves against.
fn frem_scope(
    model: &ExecutableModelPlan,
    precomputed: &OmegaPrecomputedDerivatives,
) -> Result<bool> {
    let Some(block) = model.frem() else {
        return Ok(false);
    };
    let refuse = |what: &str| {
        Err(MantraError::Unsupported(format!(
            "the Louis information (issue #54) covers a FREM plan's continuous baseline \
             covariates only (issue #213): {what}"
        )))
    };
    if block.categories.is_some() {
        return refuse("this plan declares a categorical cell table");
    }
    if (0..block.dimension()).any(|covariate| block.is_ordinal(covariate)) {
        return refuse("this plan declares an ordinal covariate under the latent threshold model");
    }
    if precomputed.moving_basis()?.has_replicas() {
        return refuse("this plan's Omega has a `same` replica");
    }
    Ok(true)
}

/// The Louis information of `model` at its own parameter values (see the module doc).
///
/// Single-level plans only; a plan the conditional sampler or the joint blocks do not cover is
/// refused by the routine that does not cover it. A subject whose chains cannot be started, or
/// whose blocks cannot be evaluated at a draw, fails the evaluation by name: the identity has no
/// term for it and a sum without it is another population's information.
pub fn complete_data_louis_information(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    centering: &LatentCentering,
    request: &LouisRequest,
) -> Result<LouisInformation> {
    request.validate()?;
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        evaluate(model, population, policy, centering, request)
    })?
}

/// Refuses by name a plan this identity is not evaluated on, before any draw.
pub(crate) fn require_louis_scope(model: &ExecutableModelPlan) -> Result<()> {
    require_single_level(model)?;
    frem_scope(model, &OmegaPrecomputedDerivatives::for_omega(model)?).map(|_| ())
}

fn require_single_level(model: &ExecutableModelPlan) -> Result<()> {
    mantra_engine::reject_population_mixture_for_fitting(model, WHAT)?;
    mantra_engine::reject_occasion_level_random_effects(model, WHAT)?;
    mantra_engine::reject_group_level_random_effects(model, WHAT)?;
    mantra_engine::reject_iov_lumped(model, WHAT)
}

#[allow(clippy::too_many_lines)]
fn evaluate(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    centering: &LatentCentering,
    request: &LouisRequest,
) -> Result<LouisInformation> {
    require_single_level(model)?;
    let parameters = theta_parameter_names(model);
    let k = parameters.len();
    let whitening = subject_whitening(model)?;
    let lower = model.omega_lower()?.to_vec();
    let precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
    let frem = frem_scope(model, &precomputed)?;
    let held = if frem {
        Some(HeldEffects::new(&precomputed, k)?)
    } else {
        None
    };
    let chains = request.chains;
    let sampled = Draws {
        model,
        population,
        centering,
        request,
        solver: policy.generic_ode_solver,
        whitening,
        lower,
        precomputed,
        held,
        k,
    };
    let terms = if ode_batch::is_installed() {
        sampled.together()?
    } else {
        sampled.by_subject()?
    };

    // The pooled estimate over every chain's draws, and each chain's own for the error.
    let order = policy.execution.reduction();
    let draws = request.draws as f64;
    let mut score = Accumulator::vector(order, k);
    let mut complete = Accumulator::matrix(order, k, k);
    let mut information = Accumulator::matrix(order, k, k);
    let mut by_chain: Vec<(Accumulator<Vec<f64>>, Accumulator<Vec<Vec<f64>>>)> = (0..chains)
        .map(|_| {
            (
                Accumulator::vector(order, k),
                Accumulator::matrix(order, k, k),
            )
        })
        .collect();
    let mut proposals = [KernelCounts::default(); 3];
    let mut failed_proposals = Vec::new();
    let mut worst_r_hat: Option<(f64, SubjectId, String)> = None;
    let mut smallest: Option<(f64, SubjectId, String)> = None;
    for (subject, term) in population.subjects.iter().zip(&terms) {
        let mut gradient = vec![0.0; k];
        let mut hessian = vec![vec![0.0; k]; k];
        let mut outer = vec![vec![0.0; k]; k];
        for (chain, accumulators) in term.chains.iter().zip(&mut by_chain) {
            let (mean, _, own) = louis_term(&chain.gradient, &chain.hessian, &chain.outer, draws);
            accumulators.0.add(&mean);
            accumulators.1.add(&own);
            for a in 0..k {
                gradient[a] += chain.gradient[a];
                for b in 0..k {
                    hessian[a][b] += chain.hessian[a][b];
                    outer[a][b] += chain.outer[a][b];
                }
            }
        }
        let (mean, expected, own) = louis_term(&gradient, &hessian, &outer, draws * chains as f64);
        score.add(&mean);
        complete.add(&expected);
        information.add(&own);
        for kernel in 0..3 {
            proposals[kernel].add(&term.proposals[kernel]);
        }
        if let Some(message) = &term.first_failure {
            failed_proposals.push((subject.subject.clone(), message.clone()));
        }
        for (j, effect) in model.eta_ids.iter().enumerate() {
            if let Some(r_hat) = term.r_hat[j] {
                if worst_r_hat
                    .as_ref()
                    .is_none_or(|(worst, ..)| r_hat > *worst)
                {
                    worst_r_hat = Some((r_hat, subject.subject.clone(), effect.0.clone()));
                }
            }
            if let Some(effective) = term.effective[j] {
                if smallest
                    .as_ref()
                    .is_none_or(|(least, ..)| effective < *least)
                {
                    smallest = Some((effective, subject.subject.clone(), effect.0.clone()));
                }
            }
        }
    }
    let score = score.finish();
    let expected_complete_information = complete.finish();
    let mut values = information.finish();
    for a in 0..k {
        for b in 0..a {
            let mean = 0.5 * (values[a][b] + values[b][a]);
            values[a][b] = mean;
            values[b][a] = mean;
        }
    }
    let by_chain: Vec<(Vec<f64>, Vec<Vec<f64>>)> = by_chain
        .into_iter()
        .map(|(score, information)| (score.finish(), information.finish()))
        .collect();
    let spread = |values: &[f64]| -> f64 {
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0) / n).sqrt()
    };
    let score_standard_error: Vec<f64> = (0..k)
        .map(|a| spread(&by_chain.iter().map(|(s, _)| s[a]).collect::<Vec<_>>()))
        .collect();
    let standard_error: Vec<Vec<f64>> = (0..k)
        .map(|a| {
            (0..k)
                .map(|b| {
                    spread(
                        &by_chain
                            .iter()
                            .map(|(_, m)| 0.5 * (m[a][b] + m[b][a]))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect()
        })
        .collect();
    let factorization_status = match mantra_model::cholesky(&values) {
        Ok(_) => "positive_definite".to_string(),
        Err(error) => format!("no Cholesky factor: {error}"),
    };
    let centered = centering.names();
    Ok(LouisInformation {
        information: InformationMatrix {
            kind: InformationKind::CompleteDataLouis,
            parameters,
            chart: if frem {
                "the population closures' chart: fixed effects on their domain charts, log \
                 residual scales, log-Cholesky Omega, then the FREM block (covariate means and \
                 the joint factor's covariate rows, diagonals logged)"
            } else {
                "the population closures' chart: fixed effects on their domain charts, log \
                 residual scales, log-Cholesky Omega"
            }
            .into(),
            expectation: format!(
                "conditional on the realized records{}, over each subject's random effects \
                 given {}: {} Metropolis-Hastings draws per chain, {} chains per subject, \
                 after {} adapting sweeps, seed {}; an observed information, estimated \
                 stochastically",
                if frem {
                    " and each subject's observed baseline covariates (the joint observed-data \
                     likelihood under its own covariate mask)"
                } else {
                    ""
                },
                if frem {
                    "its records and observed covariates"
                } else {
                    "its records"
                },
                request.draws,
                request.chains,
                request.burn_in_sweeps,
                request.seed
            ),
            random_effect_treatment: if centered.is_empty() {
                "integrated exactly in expectation (Louis' identity over the random effects): no \
                 Laplace approximation"
                    .into()
            } else {
                format!(
                    "integrated exactly in expectation (Louis' identity): no Laplace \
                     approximation; the latent variable is the individual parameter for {} and \
                     the random effect for every other coordinate",
                    centered.join(", ")
                )
            },
            observation_model: "the plan's own likelihoods".into(),
            censoring_treatment: "as the conditional objective scores them".into(),
            missing_treatment: if frem {
                "as the conditional objective scores them; a missing baseline covariate is \
                 integrated in closed form, never imputed"
            } else {
                "as the conditional objective scores them"
            }
            .into(),
            regularization: 0.0,
            factorization_status,
            values,
        },
        standard_error,
        standard_error_degrees_of_freedom: request.chains - 1,
        score,
        score_standard_error,
        expected_complete_information,
        centered,
        request: request.clone(),
        subjects: population.subjects.len(),
        proposals,
        failed_proposals,
        worst_r_hat,
        smallest_effective_sample_size: smallest,
    })
}
