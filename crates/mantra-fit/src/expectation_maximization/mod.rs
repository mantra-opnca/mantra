//! The shared EM substrate (issue #307, `docs/iterative-two-stage.md`): the sufficient statistics
//! every E-step provider fills, the closed-form M-step (Omega in its factor, mu-referenced
//! population parameters by GLS) and the declared surrogate the remaining parameters maximize.
//! The iterative two-stage stage is the first provider; SAEM (#54) and importance-sampling EM
//! (#304) add their own providers and call this M-step unchanged.

pub mod held_cell;
pub mod m_step;
pub mod statistics;
pub mod surrogate;

pub use m_step::{
    closed_form_m_step, latent_centering, ClosedFormUpdate, MuDesign, PopulationMove,
};
pub use statistics::{
    BlockStatistics, LatentPoint, SubjectLatentSet, SubjectUpdateFailure, SufficientStatistics,
};
pub use surrogate::{
    ConditionalSurrogate, SurrogateCoordinate, SurrogatePoint, SurrogateValue,
    CONDITIONAL_GAUSSIAN_MOMENT_SURROGATE,
};

use mantra_data::{EventKind, SegmentedPopulation};
use mantra_model::{ExecutableModelPlan, LikelihoodFamily, ResidualError};
use mantra_types::{MantraError, Result};

/// Refuses, by name, every plan and population the shared M-step is not derived for. `what`
/// names the stage that asks.
pub(crate) fn refuse_unsupported(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    what: &str,
) -> Result<()> {
    mantra_engine::reject_population_mixture_for_fitting(plan, what)?;
    mantra_engine::reject_occasion_level_random_effects(plan, what)?;
    mantra_engine::reject_group_level_random_effects(plan, what)?;
    mantra_engine::reject_iov_lumped(plan, what)?;
    mantra_engine::reject_frem_covariate_density(plan, what)?;
    mantra_engine::reject_non_subject_residual_effect_bindings(plan, what)?;
    mantra_engine::reject_free_omega_sigma_reads(plan, what)?;
    if plan.uses_observed_lag() {
        return Err(MantraError::Unsupported(format!(
            "{what}: an observed-lag likelihood has no derived M-step"
        )));
    }
    if plan.chart_scale.is_some() {
        return Err(MantraError::Unsupported(format!(
            "{what}: a plan on a scaled chart has no derived M-step"
        )));
    }
    if plan.omega_held.iter().any(|group| group.zero) {
        return Err(MantraError::Unsupported(format!(
            "{what}: a held-zero random effect has no whitened conditional mode to read"
        )));
    }
    for endpoint in 0..plan.endpoint_count() {
        if let ResidualError::Custom(custom) = plan.endpoint_residual(endpoint) {
            let refused = match custom.family {
                LikelihoodFamily::Poisson
                | LikelihoodFamily::NegativeBinomial
                | LikelihoodFamily::BernoulliLogit
                | LikelihoodFamily::ExponentialTte
                | LikelihoodFamily::MixedLikelihood
                | LikelihoodFamily::ObservedLagLikelihood
                | LikelihoodFamily::HiddenMarkovLikelihood => true,
                LikelihoodFamily::Distribution(family) => family.is_discrete(),
                LikelihoodFamily::UserDefined => false,
            };
            if refused {
                return Err(MantraError::Unsupported(format!(
                    "{what}: endpoint {} has a {} likelihood; the first release covers continuous \
                     likelihoods only",
                    plan.model.endpoints[endpoint].id.0,
                    custom.family.name()
                )));
            }
        }
    }
    for subject in &population.subjects {
        for record in &subject.events {
            let censored = match &record.event {
                EventKind::CensoredObservation { .. } => true,
                EventKind::AggregateObservation { lloq, uloq, .. } => {
                    lloq.is_some() || uloq.is_some()
                }
                _ => false,
            };
            if censored {
                return Err(MantraError::Unsupported(format!(
                    "{what}: subject {} has a censored record (source row {}); a censored \
                     contribution has no derived M-step",
                    subject.subject.0, record.source_row
                )));
            }
        }
    }
    Ok(())
}
