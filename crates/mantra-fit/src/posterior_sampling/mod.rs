//! Bayesian posterior sampling (issue #304, `docs/extended-inference.md` section 5): the joint
//! posterior of the population parameters and every subject's random effects under a declared
//! population prior, sampled by NUTS and by Metropolis-within-Gibbs. Draws, never a point
//! estimate.
//!
//! [`target`] is the posterior both kernels sample, written on the state a sampler steps in;
//! [`nuts`] is the no-U-turn kernel over any [`nuts::Potential`], on the non-centred state;
//! [`gibbs`] is Metropolis-within-Gibbs on the centred one.

pub mod gibbs;
pub mod nuts;
pub mod target;

pub use target::{PosteriorTarget, PotentialParts, PotentialWithGradient};
