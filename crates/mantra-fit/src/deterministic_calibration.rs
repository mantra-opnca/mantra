//! The names a deterministic mechanistic calibration (issue #329, `docs/qsp.md`) reports its
//! objectives under, and the schema of its result.
//!
//! A QSP calibration fits one mechanistic model, with no random effect, to several experiments.
//! Its result is not a marginal population fit. Every reader of a marginal fit meets it through
//! [`crate::stage::FitDocument`] and refuses it under its objective's own name. The result type
//! itself is `mantra-qsp`'s. This module holds only what a reader in this crate needs to recognize
//! it, because the dependency runs from `mantra-qsp` to here.

/// The likelihood of a protocol's calibration records under each endpoint's declared residual
/// law, the model deterministic given its parameters, with experiments as its unit. On the
/// compiled pair it is the value the engine reports as
/// [`mantra_model::FIXED_EFFECTS_LIKELIHOOD_NAME`]: one law, one code path.
pub const DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME: &str = "DeterministicMechanisticLikelihood";

/// `0.5 * sum w (T(y) - T(h))^2` over a protocol's calibration records with declared weights.
/// It is never a log likelihood: it has no normalization and reads no residual parameter.
pub const WEIGHTED_RESIDUAL_COST_NAME: &str = "WeightedResidualCost";

/// The posterior of a protocol's calibrated parameters under
/// [`DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME`] and a declared prior (issue #450): no random
/// effect, so never a population posterior.
pub const DETERMINISTIC_MECHANISTIC_POSTERIOR_NAME: &str = "DeterministicMechanisticPosterior";

/// The schema of a QSP calibration's result (`mantra-qsp`'s `QspFitResult`).
pub const QSP_FIT_RESULT_SCHEMA: &str = "mantra.qsp-fit-result/v1alpha1";

/// The objectives a QSP calibration declares, in the order the request's enum lists them.
pub const QSP_OBJECTIVE_NAMES: [&str; 2] = [
    DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME,
    WEIGHTED_RESIDUAL_COST_NAME,
];
