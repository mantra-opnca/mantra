//! Metropolis-Hastings chains on one subject's conditional distribution of its random effects,
//! `p(eta | y, psi)` (issue #54).
//!
//! The chain's state is the whitened vector `z`, `eta = L z` with `L L^T` the prior covariance, so
//! the target's negative log density is `obs(L z) + 0.5 z'z` up to a constant: the observation
//! term of [`crate::conditional_nll`] and an identity prior, never `Omega^-1` (issue #280).
//! On a FREM plan bound to its subject (issue #213) the observation term carries the subject's
//! observed covariates as well, `-ln p(c_O | z)`, so the target is `p(eta | y, c_O)`.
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
//! whose density is zero (an infinite negative log density) is an ordinary rejection, counted in
//! [`KernelCounts::zero_density`].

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
    /// Proposals whose density is zero (an infinite negative log density): counted in `proposed`,
    /// never accepted, and not failures. Omitted where none was.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub zero_density: usize,
}

fn is_zero(count: &usize) -> bool {
    *count == 0
}

impl KernelCounts {
    pub fn add(&mut self, other: &Self) {
        self.proposed += other.proposed;
        self.accepted += other.accepted;
        self.failed += other.failed;
        self.zero_density += other.zero_density;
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
    /// Whether a proposal refused for zero residual variance where its density is zero
    /// ([`crate::zero_variance::is_zero_density`]) is a rejection of zero density rather than a
    /// failure. Set by the posterior samplers (issue #304, gate GB), never by a request.
    #[serde(skip)]
    #[schemars(skip)]
    pub zero_variance_is_zero_density: bool,
}

impl Default for SweepSettings {
    fn default() -> Self {
        Self {
            prior_independence: 2,
            random_walk: 2,
            coordinate_walk: 2,
            acceptance_target: 0.4,
            adapt: false,
            zero_variance_is_zero_density: false,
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
    observation_through(model, whitening, z, |eta| {
        crate::observation_nll_at_eta(model, subject, eta, solver)
    })
}

/// The target's observation term at `z`, its `observation_nll_at_eta` taken from `term`.
fn observation_through(
    model: &ExecutableModelPlan,
    whitening: &PriorWhitening,
    z: &[f64],
    term: impl FnOnce(&[f64]) -> Result<f64>,
) -> Result<f64> {
    let mut value = term(&whitening.latent(z))?;
    // A FREM subject's observed covariates (issue #212) are data of the same subject: their
    // density given the effects is part of the target, `p(eta | y, c_O)` (issue #213). The term
    // is a function of the whitened state itself, and a FREM plan that was not bound to its
    // subject fails here by name.
    if let Some(term) = model.frem_subject_term()? {
        value += term.value(z);
    }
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
        if value == f64::INFINITY {
            self.counts[kernel].zero_density += 1;
            return false;
        }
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
        self.sweep_evaluating(model, subject, whitening, key, settings, solver, true);
    }

    /// [`Self::sweep`], its observation terms through the subject's value program
    /// (`in_program`) or each through the per-subject function: the same sweep either way,
    /// which `a_sweep_through_the_value_program_is_the_sweep_through_the_function` holds.
    #[allow(clippy::too_many_arguments)]
    fn sweep_evaluating(
        &mut self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        whitening: &PriorWhitening,
        key: SweepKey<'_>,
        settings: &SweepSettings,
        solver: GenericOdeSolverPolicy,
        in_program: bool,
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
        // A sweep evaluates one subject at several latent vectors: through its value program
        // where it has one (issue #425), which is `observation_nll_at_eta` bit for bit and
        // error for error with the subject's rows and columns made once.
        let program = std::cell::RefCell::new(crate::kernel_program::SubjectValue::of_bound_plan(
            model, subject, solver,
        ));
        let evaluate = |z: &[f64]| -> Result<f64> {
            let value = observation_through(model, whitening, z, |eta| {
                if in_program {
                    program.borrow_mut().observation_nll(eta)
                } else {
                    crate::observation_nll_at_eta(model, subject, eta, solver)
                }
            });
            match value {
                Err(error)
                    if settings.zero_variance_is_zero_density
                        && crate::zero_variance::is_zero_density(
                            model,
                            subject,
                            &whitening.latent(z),
                            solver,
                            &error,
                        ) =>
                {
                    Ok(f64::INFINITY)
                }
                other => other,
            }
        };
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
                adapt_scale(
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
                    adapt_scale(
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

/// One Robbins-Monro move of a random walk's log scale toward the acceptance rate `target`, with
/// gain `1 / sqrt(n)` over the proposals this scale was adapted on (`adapted`, counted here). The
/// conditional chains' walks and the posterior samplers' population walks (issue #304) adapt by it.
pub fn adapt_scale(scale: &mut f64, adapted: &mut usize, accepted: bool, target: f64) {
    *adapted += 1;
    let gain = 1.0 / (*adapted as f64).sqrt();
    let move_by = if accepted { 1.0 - target } else { -target };
    *scale *= math::exp(gain * move_by);
}

/// The whitening of a single-level plan's subject prior.
pub fn subject_whitening(model: &ExecutableModelPlan) -> Result<PriorWhitening> {
    PriorWhitening::single(model.omega_lower()?.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scale_moves_up_on_acceptance_and_down_on_rejection() {
        let (mut scale, mut adapted) = (1.0, 0);
        adapt_scale(&mut scale, &mut adapted, true, 0.4);
        assert!(scale > 1.0);
        let (mut scale, mut adapted) = (1.0, 0);
        adapt_scale(&mut scale, &mut adapted, false, 0.4);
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

    /// Issue #425: a sweep whose observation terms come from the subject's value program is
    /// the sweep whose terms come from the per-subject function: every state, term, scale and
    /// count, on a subject that has a program, over adapting and kept sweeps. Fails for a
    /// program that differs from the function in a bit of any proposal's term, which moves an
    /// acceptance.
    #[test]
    fn a_sweep_through_the_value_program_is_the_sweep_through_the_function() {
        let plan = mantra_model::load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let population = mantra_data::compile_event_document(
            &mantra_data::load_event_document(include_bytes!(
                "../../../fixtures/one_compartment_oral.events.json"
            ))
            .unwrap()
            .document,
        )
        .unwrap();
        let solver = GenericOdeSolverPolicy::default();
        let whitening = subject_whitening(&plan).unwrap();
        let q = whitening.dimension();
        let mut accepted = 0;
        for subject in &population.subjects {
            assert!(
                crate::kernel_program::SubjectValue::of_bound_plan(&plan, subject, solver)
                    .in_program()
            );
            let start =
                ConditionalChain::start(&plan, subject, &whitening, vec![0.0; q], solver).unwrap();
            let (mut through_program, mut through_function) = (start.clone(), start);
            for iteration in 0..60 {
                let settings = SweepSettings {
                    adapt: iteration < 20,
                    ..SweepSettings::default()
                };
                let key = SweepKey {
                    seed: 425,
                    run: "test",
                    iteration,
                    chain: 0,
                };
                through_program.sweep(&plan, subject, &whitening, key, &settings, solver);
                through_function
                    .sweep_evaluating(&plan, subject, &whitening, key, &settings, solver, false);
                assert_eq!(
                    through_program.observation_nll.to_bits(),
                    through_function.observation_nll.to_bits(),
                    "sweep {iteration}"
                );
                assert_eq!(through_program, through_function, "sweep {iteration}");
            }
            accepted += through_program
                .counts
                .iter()
                .map(|kernel| kernel.accepted)
                .sum::<usize>();
        }
        // Control: the chains moved, so the terms compared were of many states.
        assert!(accepted >= 50, "{accepted} proposals accepted");
    }
}
