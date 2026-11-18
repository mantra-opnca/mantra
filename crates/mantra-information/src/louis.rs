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

#![allow(clippy::needless_range_loop)]

use crate::population_conditional_nll_closure::{
    subject_whitened_joint_blocks_at, theta_parameter_names, OmegaPrecomputedDerivatives,
    SubjectJointBlocks,
};
use crate::{InformationKind, InformationMatrix};
use mantra_data::SegmentedPopulation;
use mantra_engine::chain_diagnostics::{batch_means_error, split_r_hat};
use mantra_engine::conditional_sampler::{
    subject_whitening, ConditionalChain, KernelCounts, SweepKey, SweepSettings,
};
use mantra_engine::solve_cholesky_forward_substitution;
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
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

#[allow(clippy::too_many_lines)]
fn evaluate(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    centering: &LatentCentering,
    request: &LouisRequest,
) -> Result<LouisInformation> {
    const WHAT: &str = "the Louis information (issue #54)";
    mantra_engine::reject_population_mixture_for_fitting(model, WHAT)?;
    mantra_engine::reject_occasion_level_random_effects(model, WHAT)?;
    mantra_engine::reject_group_level_random_effects(model, WHAT)?;
    mantra_engine::reject_iov_lumped(model, WHAT)?;
    mantra_engine::reject_frem_covariate_density(model, WHAT)?;
    let parameters = theta_parameter_names(model);
    let k = parameters.len();
    let whitening = subject_whitening(model)?;
    let lower = model.omega_lower()?.to_vec();
    let q = lower.len();
    let precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
    let solver = policy.generic_ode_solver;
    let chains = request.chains;
    let indices: Vec<usize> = (0..population.subjects.len()).collect();

    let terms = mantra_exec::try_map(Axis::Subject, &indices, |&i| -> Result<SubjectTerms> {
        let subject = &population.subjects[i];
        let name = |error: MantraError| {
            MantraError::Numerical(format!("{WHAT}: subject {}: {error}", subject.subject.0))
        };
        let bound =
            mantra_engine::covariates::bind_subject_covariates(model, subject).map_err(name)?;
        let plan = bound.as_ref().unwrap_or(model);
        let mut found = SubjectTerms {
            chains: Vec::with_capacity(chains),
            proposals: [KernelCounts::default(); 3],
            first_failure: None,
            r_hat: Vec::new(),
            effective: Vec::new(),
        };
        // Per effect, per chain, the kept draws: what the chain diagnostics read.
        let mut series = vec![vec![Vec::with_capacity(request.draws); chains]; q];
        for chain_index in 0..chains {
            let mut chain =
                ConditionalChain::start(plan, subject, &whitening, vec![0.0; q], solver)
                    .map_err(name)?;
            let mut sums = ChainTerms {
                gradient: vec![0.0; k],
                hessian: vec![vec![0.0; k]; k],
                outer: vec![vec![0.0; k]; k],
            };
            for sweep in 0..request.burn_in_sweeps + request.draws {
                let settings = SweepSettings {
                    adapt: sweep < request.burn_in_sweeps,
                    ..request.sweep
                };
                let key = SweepKey {
                    seed: request.seed,
                    run: STREAM_RUN,
                    iteration: sweep,
                    chain: chain_index,
                };
                chain.sweep(plan, subject, &whitening, key, &settings, solver);
                if sweep < request.burn_in_sweeps {
                    continue;
                }
                let eta = chain.eta(&whitening);
                for j in 0..q {
                    series[j][chain_index].push(eta[j]);
                }
                let blocks =
                    subject_whitened_joint_blocks_at(plan, subject, &eta, &precomputed, solver)
                        .map_err(name)?;
                let (gradient, hessian) = centering.apply(i, &lower, &blocks)?;
                for a in 0..k {
                    sums.gradient[a] += gradient[a];
                    for b in 0..k {
                        sums.hessian[a][b] += hessian[a][b];
                        sums.outer[a][b] += gradient[a] * gradient[b];
                    }
                }
            }
            for kernel in 0..3 {
                found.proposals[kernel].add(&chain.counts[kernel]);
            }
            if found.first_failure.is_none() {
                found.first_failure.clone_from(&chain.first_failure);
            }
            found.chains.push(sums);
        }
        let batches = (request.draws / 25).clamp(2, 20);
        for effect in &series {
            found.r_hat.push(split_r_hat(effect));
            found
                .effective
                .push(batch_means_error(effect, batches).map(|(_, effective)| effective));
        }
        Ok(found)
    })?;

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
            chart: "the population closures' chart: fixed effects on their domain charts, log \
                    residual scales, log-Cholesky Omega"
                .into(),
            expectation: format!(
                "conditional on the realized records, over each subject's random effects given \
                 its records: {} Metropolis-Hastings draws per chain, {} chains per subject, \
                 after {} adapting sweeps, seed {}; an observed information, estimated \
                 stochastically",
                request.draws, request.chains, request.burn_in_sweeps, request.seed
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
            missing_treatment: "as the conditional objective scores them".into(),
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
