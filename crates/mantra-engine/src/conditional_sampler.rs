//! Metropolis-Hastings chains on one subject's conditional distribution of its random effects,
//! `p(eta | y, psi)` (issue #54).
//!
//! The chain's state is the whitened vector `z`, `eta = L z` with `L L^T` the prior covariance, so
//! the target's negative log density is `obs(L z) + 0.5 z'z` up to a constant: the observation
//! term of [`crate::conditional_nll`] and an identity prior, never `Omega^-1` (issue #280).
//!
//! One sweep runs three named kernels in a fixed order, each a declared number of times:
//!
//! - `prior_independence`: `z' ~ N(0, I)`, accepted on the observation term alone;
//! - `random_walk`: `z' = z + s xi`, every coordinate at once;
//! - `coordinate_walk`: `z'_j = z_j + s_j xi`, one coordinate at a time, in order.
//!
//! A step scale adapts only while the caller says so ([`SweepSettings::adapt`]): a chain whose
//! scales still move has no fixed stationary distribution, and a caller that reads draws as
//! draws of the target freezes them first. A scale is the chain's own (its history alone moves
//! it), and every draw of a sweep comes from streams keyed by `(seed, run, iteration, subject,
//! chain, kernel)`, so a chain is a pure function of its key and its starting state: no thread
//! count, lane count or order of evaluation reaches it.
//!
//! A proposal whose evaluation fails numerically is not a draw of zero density: it is counted in
//! [`KernelCounts::failed`], its first message kept, and the chain stays where it is. A proposal
//! whose density is zero (an infinite negative log density) is an ordinary rejection.

use crate::prior_whitening::PriorWhitening;
use crate::rng::KeyedRng;
use crate::SubjectEvents;
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The kernels of one sweep, in the order they run.
pub const KERNELS: [&str; 3] = ["prior_independence", "random_walk", "coordinate_walk"];

/// What one kernel proposed over a chain's life.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct KernelCounts {
    pub proposed: usize,
    pub accepted: usize,
    /// Proposals whose evaluation failed numerically: counted in `proposed`, never accepted.
    pub failed: usize,
}

impl KernelCounts {
    pub fn add(&mut self, other: &Self) {
        self.proposed += other.proposed;
        self.accepted += other.accepted;
        self.failed += other.failed;
    }

    /// Accepted over proposed, or none where nothing was proposed.
    pub fn acceptance(&self) -> Option<f64> {
        (self.proposed > 0).then(|| self.accepted as f64 / self.proposed as f64)
    }
}

/// How one sweep runs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SweepSettings {
    /// Proposals of the prior-independence kernel per sweep.
    pub prior_independence: usize,
    /// Proposals of the full-vector random walk per sweep.
    pub random_walk: usize,
    /// Passes of the coordinate-wise random walk per sweep (one proposal per coordinate each).
    pub coordinate_walk: usize,
    /// The acceptance rate a random-walk scale is adapted toward.
    pub acceptance_target: f64,
    /// Whether this sweep adapts the random-walk scales.
    pub adapt: bool,
}

impl Default for SweepSettings {
    fn default() -> Self {
        Self {
            prior_independence: 2,
            random_walk: 2,
            coordinate_walk: 2,
            acceptance_target: 0.4,
            adapt: false,
        }
    }
}

impl SweepSettings {
    pub fn validate(&self) -> Result<()> {
        if self.prior_independence + self.random_walk + self.coordinate_walk == 0 {
            return Err(MantraError::Validation(
                "conditional sampler: a sweep with no proposal of any kernel".into(),
            ));
        }
        if !(self.acceptance_target > 0.0 && self.acceptance_target < 1.0) {
            return Err(MantraError::Validation(format!(
                "conditional sampler: acceptance_target must lie strictly between 0 and 1, got {}",
                self.acceptance_target
            )));
        }
        Ok(())
    }
}

/// The streams of one sweep: `(seed, run, iteration)`; the subject and chain complete the key.
#[derive(Debug, Clone, Copy)]
pub struct SweepKey<'a> {
    pub seed: u64,
    pub run: &'a str,
    pub iteration: usize,
    pub chain: usize,
}

/// One chain on one subject.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConditionalChain {
    /// The state in whitened coordinates.
    pub z: Vec<f64>,
    /// The observation term at the state.
    pub observation_nll: f64,
    /// The full-vector random walk's scale, in prior standard deviations.
    pub walk_scale: f64,
    /// The coordinate-wise random walk's scales.
    pub coordinate_scale: Vec<f64>,
    /// Per kernel, in [`KERNELS`]' order.
    pub counts: [KernelCounts; 3],
    /// Proposals a scale was adapted on, for the full-vector walk and each coordinate.
    pub adapted: Vec<usize>,
    /// The first numerical failure of a proposal, if any.
    pub first_failure: Option<String>,
}

fn observation(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    whitening: &PriorWhitening,
    z: &[f64],
    solver: GenericOdeSolverPolicy,
) -> Result<f64> {
    let value = crate::observation_nll_at_eta(model, subject, &whitening.latent(z), solver)?;
    if value.is_nan() {
        return Err(MantraError::Numerical(
            "conditional sampler: the observation term is not a number".into(),
        ));
    }
    Ok(value)
}

impl ConditionalChain {
    /// A chain at `z`, with the default starting scales (`2.4 / sqrt(q)` for the full-vector
    /// walk, `2.4` for a single coordinate: the Gaussian-target optimum in prior standard
    /// deviations, shrunk by adaptation where the data are more informative than the prior).
    ///
    /// `model` is the plan bound to this subject's covariates. A state that cannot be evaluated,
    /// or has no density, is an error: there is no chain to start.
    pub fn start(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        whitening: &PriorWhitening,
        z: Vec<f64>,
        solver: GenericOdeSolverPolicy,
    ) -> Result<Self> {
        let q = whitening.dimension();
        if z.len() != q {
            return Err(MantraError::Validation(format!(
                "conditional sampler: a state of dimension {} for {q} random effects",
                z.len()
            )));
        }
        let mut chain = Self {
            z,
            observation_nll: 0.0,
            walk_scale: 2.4 / (q.max(1) as f64).sqrt(),
            coordinate_scale: vec![2.4; q],
            counts: [KernelCounts::default(); 3],
            adapted: vec![0; q + 1],
            first_failure: None,
        };
        chain.refresh(model, subject, whitening, solver)?;
        Ok(chain)
    }

    /// Re-evaluates the state after the population parameters moved. Where Omega moved, the
    /// caller first re-expresses the state ([`Self::rebase`]).
    pub fn refresh(
        &mut self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        whitening: &PriorWhitening,
        solver: GenericOdeSolverPolicy,
    ) -> Result<()> {
        let value = observation(model, subject, whitening, &self.z, solver)?;
        if !value.is_finite() {
            return Err(MantraError::Numerical(format!(
                "conditional sampler: subject {} has no density at its chain's state",
                subject.subject.0.as_str()
            )));
        }
        self.observation_nll = value;
        Ok(())
    }

    /// The same latent vector in another prior factor's whitened coordinates: `z = L_new^-1 L_old z`.
    pub fn rebase(&mut self, from: &PriorWhitening, to: &PriorWhitening) -> Result<()> {
        self.z = to.coordinates(&from.latent(&self.z))?;
        Ok(())
    }

    /// The latent vector of the state.
    pub fn eta(&self, whitening: &PriorWhitening) -> Vec<f64> {
        whitening.latent(&self.z)
    }

    fn propose(
        &mut self,
        kernel: usize,
        candidate: Vec<f64>,
        // The prior's part of the log acceptance ratio: `0.5 (|z|^2 - |z'|^2)` for a walk, zero
        // for a proposal from the prior.
        prior_log_ratio: f64,
        uniform: f64,
        evaluate: &dyn Fn(&[f64]) -> Result<f64>,
    ) -> bool {
        self.counts[kernel].proposed += 1;
        let value = match evaluate(&candidate) {
            Ok(value) => value,
            Err(error) => {
                self.counts[kernel].failed += 1;
                if self.first_failure.is_none() {
                    self.first_failure = Some(error.to_string());
                }
                return false;
            }
        };
        let log_ratio = self.observation_nll - value + prior_log_ratio;
        // `ln u < log_ratio`, with a zero-density candidate (`value = inf`) never accepted.
        if value.is_finite() && math::ln(uniform) < log_ratio {
            self.z = candidate;
            self.observation_nll = value;
            self.counts[kernel].accepted += 1;
            true
        } else {
            false
        }
    }

    /// One Robbins-Monro move of a log scale toward the acceptance target, with gain
    /// `1 / sqrt(n)` over the proposals this scale was adapted on.
    fn adapt(scale: &mut f64, adapted: &mut usize, accepted: bool, target: f64) {
        *adapted += 1;
        let gain = 1.0 / (*adapted as f64).sqrt();
        let move_by = if accepted { 1.0 - target } else { -target };
        *scale *= math::exp(gain * move_by);
    }

    /// One sweep. `model` is the plan bound to this subject's covariates.
    pub fn sweep(
        &mut self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        whitening: &PriorWhitening,
        key: SweepKey<'_>,
        settings: &SweepSettings,
        solver: GenericOdeSolverPolicy,
    ) {
        let q = self.z.len();
        let subject_id = subject.subject.0.as_str();
        let stream = |kernel: usize| {
            KeyedRng::new(
                key.seed,
                Some(key.run),
                key.iteration,
                subject_id,
                &format!(
                    "conditional_sampler/chain/{}/{}",
                    key.chain, KERNELS[kernel]
                ),
            )
        };
        let evaluate =
            |z: &[f64]| -> Result<f64> { observation(model, subject, whitening, z, solver) };
        let norm2 = |z: &[f64]| z.iter().map(|v| v * v).sum::<f64>();

        let mut rng = stream(0);
        for _ in 0..settings.prior_independence {
            let candidate = rng.sample_standard_normal_vector(q);
            let uniform = rng.sample_uniform();
            self.propose(0, candidate, 0.0, uniform, &evaluate);
        }

        let mut rng = stream(1);
        for _ in 0..settings.random_walk {
            let step = rng.sample_standard_normal_vector(q);
            let uniform = rng.sample_uniform();
            let candidate: Vec<f64> = self
                .z
                .iter()
                .zip(&step)
                .map(|(z, xi)| z + self.walk_scale * xi)
                .collect();
            let prior = 0.5 * (norm2(&self.z) - norm2(&candidate));
            let accepted = self.propose(1, candidate, prior, uniform, &evaluate);
            if settings.adapt {
                Self::adapt(
                    &mut self.walk_scale,
                    &mut self.adapted[0],
                    accepted,
                    settings.acceptance_target,
                );
            }
        }

        let mut rng = stream(2);
        for _ in 0..settings.coordinate_walk {
            for j in 0..q {
                let xi = rng.sample_standard_normal();
                let uniform = rng.sample_uniform();
                let mut candidate = self.z.clone();
                candidate[j] += self.coordinate_scale[j] * xi;
                let prior = 0.5 * (self.z[j] * self.z[j] - candidate[j] * candidate[j]);
                let accepted = self.propose(2, candidate, prior, uniform, &evaluate);
                if settings.adapt {
                    Self::adapt(
                        &mut self.coordinate_scale[j],
                        &mut self.adapted[j + 1],
                        accepted,
                        settings.acceptance_target,
                    );
                }
            }
        }
    }
}

/// The whitening of a single-level plan's subject prior.
pub fn subject_whitening(model: &ExecutableModelPlan) -> Result<PriorWhitening> {
    PriorWhitening::single(model.omega_lower()?.to_vec())
}

/// Split R-hat of one scalar over several chains (Gelman et al., *Bayesian Data Analysis*, 3rd
/// ed., section 11.4): each chain is cut in two halves and the halves compared as chains. None
/// where there are fewer than four draws per chain, or no variance at all.
pub fn split_r_hat(chains: &[Vec<f64>]) -> Option<f64> {
    let length = chains.iter().map(Vec::len).min()?;
    let half = length / 2;
    if half < 2 {
        return None;
    }
    let halves: Vec<&[f64]> = chains
        .iter()
        .flat_map(|chain| [&chain[..half], &chain[half..2 * half]])
        .collect();
    let m = halves.len() as f64;
    let n = half as f64;
    let means: Vec<f64> = halves.iter().map(|h| h.iter().sum::<f64>() / n).collect();
    let grand = means.iter().sum::<f64>() / m;
    let between = n / (m - 1.0) * means.iter().map(|v| (v - grand).powi(2)).sum::<f64>();
    let within = halves
        .iter()
        .zip(&means)
        .map(|(h, mean)| h.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0))
        .sum::<f64>()
        / m;
    if within <= 0.0 {
        return None;
    }
    Some((((n - 1.0) / n * within + between / n) / within).sqrt())
}

/// The standard error of the mean of several chains' draws by batch means: each chain is cut into
/// `batches` equal batches, and the batch means across every chain are read as independent draws
/// of the mean. The assumption it rests on is that a batch is long against the chain's
/// autocorrelation time; with batches too short it understates the error.
///
/// Returns the standard error and the effective sample size it implies (`variance / se^2`),
/// or none with fewer than two batches in all or no variance.
pub fn batch_means_error(chains: &[Vec<f64>], batches: usize) -> Option<(f64, f64)> {
    let length = chains.iter().map(Vec::len).min()?;
    let size = length / batches.max(1);
    if size == 0 {
        return None;
    }
    let mut means = Vec::new();
    let mut all = Vec::new();
    for chain in chains {
        for b in 0..batches {
            let batch = &chain[b * size..(b + 1) * size];
            means.push(batch.iter().sum::<f64>() / size as f64);
            all.extend_from_slice(batch);
        }
    }
    let k = means.len() as f64;
    if means.len() < 2 {
        return None;
    }
    let grand = means.iter().sum::<f64>() / k;
    let batch_variance = means.iter().map(|v| (v - grand).powi(2)).sum::<f64>() / (k - 1.0);
    let n = all.len() as f64;
    let variance = all.iter().map(|v| (v - grand).powi(2)).sum::<f64>() / (n - 1.0);
    if variance <= 0.0 {
        return None;
    }
    let standard_error = (batch_variance / k).sqrt();
    let effective = if batch_variance > 0.0 {
        variance / (batch_variance / k)
    } else {
        n
    };
    Some((standard_error, effective))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_r_hat_is_one_for_identical_halves_and_large_for_separated_chains() {
        let wave: Vec<f64> = (0..40).map(|i| f64::from(i % 4)).collect();
        let together = split_r_hat(&[wave.clone(), wave.clone()]).unwrap();
        assert!((together - 1.0).abs() < 0.05, "{together}");
        let shifted: Vec<f64> = wave.iter().map(|v| v + 100.0).collect();
        assert!(split_r_hat(&[wave, shifted]).unwrap() > 10.0);
        assert!(split_r_hat(&[vec![1.0, 2.0, 3.0]]).is_none());
    }

    #[test]
    fn batch_means_recovers_the_error_of_independent_draws() {
        // An independent stream: the batch-means error is the plain standard error to within its
        // own sampling noise, and a constant chain has none.
        let mut rng = KeyedRng::new(54, None, 0, "s", "batch_means_test");
        let chain: Vec<f64> = (0..4000).map(|_| rng.sample_standard_normal()).collect();
        let (se, ess) = batch_means_error(&[chain], 40).unwrap();
        let plain = 1.0 / 4000f64.sqrt();
        assert!((se / plain - 1.0).abs() < 0.4, "{se} against {plain}");
        assert!(ess > 2000.0 && ess < 8000.0, "{ess}");
        assert!(batch_means_error(&[vec![2.0; 100]], 10).is_none());
    }

    #[test]
    fn the_scale_moves_up_on_acceptance_and_down_on_rejection() {
        let (mut scale, mut adapted) = (1.0, 0);
        ConditionalChain::adapt(&mut scale, &mut adapted, true, 0.4);
        assert!(scale > 1.0);
        let (mut scale, mut adapted) = (1.0, 0);
        ConditionalChain::adapt(&mut scale, &mut adapted, false, 0.4);
        assert!(scale < 1.0 && adapted == 1);
    }

    #[test]
    fn a_sweep_with_no_proposals_is_refused() {
        let settings = SweepSettings {
            prior_independence: 0,
            random_walk: 0,
            coordinate_walk: 0,
            ..SweepSettings::default()
        };
        assert!(settings.validate().is_err());
        assert!(SweepSettings {
            acceptance_target: 1.0,
            ..SweepSettings::default()
        }
        .validate()
        .is_err());
        assert!(SweepSettings::default().validate().is_ok());
    }
}
