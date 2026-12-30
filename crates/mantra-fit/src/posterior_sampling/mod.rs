//! Bayesian posterior sampling (issue #304, `docs/extended-inference.md` section 5,
//! `docs/posterior-sampling.md`): the joint posterior of the population parameters and every
//! subject's random effects under a declared population prior, sampled by NUTS and by
//! Metropolis-within-Gibbs. Draws, never a point estimate.
//!
//! [`target`] is the posterior both kernels sample, written on the state a sampler steps in;
//! [`nuts`] is the no-U-turn kernel over any [`nuts::Potential`], on the non-centred state;
//! [`gibbs`] is Metropolis-within-Gibbs on the centred one. [`fit_posterior_sampling`] is the
//! stage both optimizers run (`nuts`, `metropolis-gibbs`), with its rules in [`policy`] and its
//! result in [`result`]. [`predictive`] simulates the model at the retained draws.

mod fit;
pub mod gibbs;
pub mod held_out;
pub mod nuts;
pub mod policy;
pub mod predictive;
pub mod result;
pub mod target;

pub use fit::{fit_posterior_sampling, sample_fixed_effects_posterior, POSTERIOR_DRAWS_FILENAME};
pub use held_out::{
    held_out_density, HeldOutDensityReport, HeldOutDensityRequest, HeldOutParameters,
    HELD_OUT_DENSITY_REQUEST_SCHEMA, HELD_OUT_DENSITY_SCHEMA,
};
pub use policy::{
    OutputModel, PosteriorSamplingPolicy, QualificationRule, StartPolicy,
    POSTERIOR_SAMPLING_OBJECTIVE,
};
pub use predictive::{
    posterior_predictive, PosteriorPredictiveReport, PosteriorPredictiveRequest,
    PosteriorPredictiveSource, PredictiveSubjects, ReplicateDraw,
    POSTERIOR_PREDICTIVE_REPORT_SCHEMA,
};
pub(crate) use result::{draws_ndjson, sha256_hex};
pub use result::{
    ChainReport, DrawsArtifactRecord, DrawsHeader, NaturalSummary, PosteriorDraw,
    PosteriorSampleResult, PosteriorSummary, Qualification, SampleCounts, SamplingPriorRecord,
    StartRecord, WalkScale, POSTERIOR_DRAWS_SCHEMA,
};
pub use target::{PosteriorTarget, PotentialParts, PotentialWithGradient};
