//! The shared EM substrate (issue #307, `docs/iterative-two-stage.md`): the sufficient statistics
//! every E-step provider fills, the closed-form M-step (Omega in its factor, mu-referenced
//! population parameters by GLS) and the declared surrogate the remaining parameters maximize.
//! The iterative two-stage stage is the first provider; SAEM (#54) and importance-sampling EM
//! (#304) add their own providers and call this M-step unchanged.

pub(crate) mod first_order_maximization;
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

/// What a refusal of [`refuse_unsupported_for`] is for: the iterative two-stage stage's moment
/// M-step, the M-step over draws (SAEM and importance-sampling EM, issue #355), a posterior
/// sampler's target or NPAG's support likelihood (issue #304), each covering the same plans and
/// saying why in its own words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Consumer {
    /// The iterative two-stage stage (issue #307): its E-step is a Gaussian at each subject's
    /// mode, and its `ConditionalGaussianMomentSurrogate` adds the spread term `1/2 tr(C A)`, read
    /// from the observation term's fourth-order joint pass at every point. It takes left-censored
    /// records on the built-in normal residual errors where the M-step over draws does (issue
    /// #440).
    MomentMStep,
    /// SAEM (issue #54) and importance-sampling EM (issue #304): the E-step is draws of each
    /// subject's conditional distribution, scored by the observation term's value, and the
    /// surrogate over them is the plain Monte Carlo EM objective, which reads only the observation
    /// term's value and its second-order joint pass at each draw (`covariance: None`). The
    /// closed form reads the draws' moments alone. Censored records on a built-in normal
    /// residual error and `poisson` likelihoods are taken from chains and from importance draws
    /// (issues #355 and #356, `validation/saem/README.md` section 7), and so are hidden chains
    /// (issue #404); every other record family is refused, naming what is not shown.
    DrawMStep,
    PosteriorSampling,
    Nonparametric,
    /// The variational stage (issue #55): it reads the observation term's value and first-order
    /// joint pass at each draw, for the plans the M-step over draws takes.
    Variational,
}

impl Consumer {
    /// What a refused feature lacks.
    fn lacks(self) -> &'static str {
        match self {
            Self::MomentMStep | Self::DrawMStep => "has no derived M-step",
            Self::PosteriorSampling => "is not part of the posterior sampler's target (issue #308)",
            Self::Variational => "is not shown under the variational stage (issue #55)",
            Self::Nonparametric => "is not part of NPAG's support likelihood (issue #308)",
        }
    }
}

/// Refuses, by name, every plan and population the iterative two-stage stage's moment M-step is
/// not derived for. `what` names the stage that asks.
pub(crate) fn refuse_unsupported(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    what: &str,
) -> Result<()> {
    refuse_unsupported_for(plan, population, what, Consumer::MomentMStep)
}

/// Why the M-step over draws refuses an endpoint's likelihood family, or none where it takes it
/// (issue #355). Every family here is scored by the production record terms the draws' surrogate
/// and the sampler's target read, so a refusal names the evidence that is missing, never a term
/// the surrogate lacks.
fn draw_m_step_family_refusal(family: LikelihoodFamily) -> Option<&'static str> {
    match family {
        // Recovered from chains and from importance draws against the exact marginal likelihood
        // by an independent quadrature (`validation/saem/README.md` section 7). A far-tail
        // importance draw keeps a positive weight where the rate is tiny; the record's
        // second-order pass is taken in the rate's binary units there (issue #356), so it is
        // finite wherever the record's value is.
        LikelihoodFamily::Poisson => None,
        // A continuous library family was never refused: the stage's first release covered it.
        LikelihoodFamily::Distribution(family) if !family.is_discrete() => None,
        LikelihoodFamily::NegativeBinomial
        | LikelihoodFamily::BernoulliLogit
        | LikelihoodFamily::ExponentialTte
        | LikelihoodFamily::Distribution(_) => Some(
            "the M-step over draws reads only each record's likelihood and its second-order pass, \
             which this family has, but the stage's recovery of the exact maximum-likelihood \
             estimate on it is not shown (issue #355 shows `poisson` and left-censored normal \
             records)",
        ),
        LikelihoodFamily::MixedLikelihood => Some(
            "a mixed likelihood's point masses and components are scored record by record, but \
             the stage's recovery of the exact maximum-likelihood estimate on one is not shown \
             (issue #355 shows `poisson` and left-censored normal records)",
        ),
        LikelihoodFamily::ObservedLagLikelihood => Some(
            "an observed-lag likelihood conditions each record on the previous observed record, \
             and the stage's recovery on one is not shown (issue #355)",
        ),
        // A chain's forward-algorithm marginal is a subject-level term, and every reader here takes
        // the subject's whole observation term (the sampler's target, the importance weights and
        // the surrogate's joint pass), never a record's alone. Issue #404 holds the importance
        // evaluation to an independent quadrature (`tests/hidden_markov_em.rs`); recovery on a
        // chain is part of issue #308.
        LikelihoodFamily::HiddenMarkovLikelihood | LikelihoodFamily::HiddenMarkovMember => None,
        LikelihoodFamily::TimeToEvent => Some(
            "a time_to_event record reads its cumulative hazard from the subject's solve, and the \
             stage's recovery on one is not shown (issues #355, #387)",
        ),
        // Issue #22: the stochastic stages are not taught the Kalman innovation law.
        LikelihoodFamily::KalmanInnovation => Some(
            "a plan with process noise is scored by the subject-level Kalman innovation law, \
             which the stochastic stages are not taught (issue #22, slice 1)",
        ),
        LikelihoodFamily::UserDefined => None,
    }
}

/// Whether the iterative two-stage stage, a posterior sampler or NPAG refuses `family`: every
/// discrete, time-to-event, mixed, lagged and hidden-Markov family.
fn continuous_only_refuses(family: LikelihoodFamily) -> bool {
    match family {
        LikelihoodFamily::Poisson
        | LikelihoodFamily::NegativeBinomial
        | LikelihoodFamily::BernoulliLogit
        | LikelihoodFamily::ExponentialTte
        | LikelihoodFamily::MixedLikelihood
        | LikelihoodFamily::ObservedLagLikelihood
        | LikelihoodFamily::HiddenMarkovLikelihood
        | LikelihoodFamily::HiddenMarkovMember
        | LikelihoodFamily::KalmanInnovation
        | LikelihoodFamily::TimeToEvent => true,
        LikelihoodFamily::Distribution(family) => family.is_discrete(),
        LikelihoodFamily::UserDefined => false,
    }
}

/// [`refuse_unsupported`] for `consumer`: the same plans, refused in its words.
pub(crate) fn refuse_unsupported_for(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    what: &str,
    consumer: Consumer,
) -> Result<()> {
    let lacks = consumer.lacks();
    mantra_engine::reject_population_mixture_for_fitting(plan, what)?;
    mantra_engine::reject_occasion_level_random_effects(plan, what)?;
    mantra_engine::reject_group_level_random_effects(plan, what)?;
    mantra_engine::reject_iov_lumped(plan, what)?;
    mantra_engine::reject_frem_covariate_density(plan, what)?;
    mantra_engine::reject_non_subject_residual_effect_bindings(plan, what)?;
    mantra_engine::reject_free_omega_sigma_reads(plan, what)?;
    if plan.uses_observed_lag() {
        return Err(MantraError::Unsupported(format!(
            "{what}: an observed-lag likelihood {lacks}"
        )));
    }
    if plan.chart_scale.is_some() {
        return Err(MantraError::Unsupported(format!(
            "{what}: a plan on a scaled chart {lacks}"
        )));
    }
    if plan.omega_held.iter().any(|group| group.zero) {
        return Err(MantraError::Unsupported(match consumer {
            Consumer::MomentMStep | Consumer::DrawMStep | Consumer::Variational => format!(
                "{what}: a held-zero random effect has no whitened conditional mode to read"
            ),
            Consumer::PosteriorSampling => {
                format!("{what}: a held-zero random effect has no density to sample")
            }
            Consumer::Nonparametric => {
                format!("{what}: a held-zero random effect is not a coordinate of the support")
            }
        }));
    }
    for endpoint in 0..plan.endpoint_count() {
        if let ResidualError::Custom(custom) = plan.endpoint_residual(endpoint) {
            let id = &plan.model.endpoints[endpoint].id.0;
            let family = custom.family.name();
            let why = match consumer {
                Consumer::DrawMStep => draw_m_step_family_refusal(custom.family),
                Consumer::Variational => continuous_only_refuses(custom.family)
                    .then_some("the variational stage is shown on continuous likelihoods only"),
                Consumer::MomentMStep | Consumer::PosteriorSampling | Consumer::Nonparametric => {
                    continuous_only_refuses(custom.family)
                        .then_some("the first release covers continuous likelihoods only")
                }
            };
            if let Some(why) = why {
                return Err(MantraError::Unsupported(format!(
                    "{what}: endpoint {id} has a {family} likelihood; {why}"
                )));
            }
        }
    }
    for subject in &population.subjects {
        for record in &subject.events {
            let why = match &record.event {
                EventKind::CensoredObservation { .. } => match consumer {
                    // A censored record on a built-in normal residual error is scored by its
                    // tail probability (`-ln Phi`) in the sampler's target, in the draws'
                    // surrogate and in the Laplace evaluations alike: one record term,
                    // `censored_nll_joint_derivatives` (issue #355's evidence). The moment
                    // M-step's spread term `1/2 tr(C A)` reads the same term's curvature from the
                    // fourth-order joint pass, which differentiates `-ln Phi` to every order it
                    // needs (issue #440; `validation/iterative_two_stage` holds the stage to an
                    // independent censored two-stage iteration). A right or interval limit on a
                    // built-in normal error is refused by the record term itself, by name.
                    Consumer::MomentMStep
                        if !matches!(
                            &record.event,
                            EventKind::CensoredObservation {
                                direction: mantra_data::CensoringDirection::Left,
                                ..
                            }
                        ) =>
                    {
                        Some(
                            "a right- or interval-censored record: the stage's moment M-step is \
                             shown on left-censored records only (issue #440)"
                                .to_string(),
                        )
                    }
                    Consumer::DrawMStep | Consumer::MomentMStep => {
                        let endpoint = plan.endpoint_index(record.endpoint.as_ref())?;
                        match plan.endpoint_residual(endpoint) {
                            ResidualError::Custom(custom) => Some(format!(
                                "a censored record on a {} likelihood is scored by that \
                                 likelihood's own censored slot, and the stage's recovery on one \
                                 is not shown (issues #355 and #440 show left-censored records on \
                                 the built-in normal residual errors)",
                                custom.family.name()
                            )),
                            ResidualError::Additive { .. }
                            | ResidualError::Proportional { .. }
                            | ResidualError::Combined { .. }
                            | ResidualError::Power { .. }
                            | ResidualError::CombinedSd { .. }
                            | ResidualError::LogNormal { .. } => None,
                        }
                    }
                    Consumer::PosteriorSampling
                    | Consumer::Nonparametric
                    | Consumer::Variational => Some(format!("a censored contribution {lacks}")),
                },
                EventKind::AggregateObservation { lloq, uloq, .. }
                    if lloq.is_some() || uloq.is_some() =>
                {
                    Some(match consumer {
                        Consumer::DrawMStep => "a censored aggregate record is scored by its \
                                                aggregate likelihood's terms, and the stage's \
                                                recovery on one is not shown (issue #355)"
                            .to_string(),
                        Consumer::MomentMStep
                        | Consumer::PosteriorSampling
                        | Consumer::Nonparametric
                        | Consumer::Variational => format!("a censored contribution {lacks}"),
                    })
                }
                _ => None,
            };
            if let Some(why) = why {
                return Err(MantraError::Unsupported(format!(
                    "{what}: subject {} has a censored record (source row {}); {why}",
                    subject.subject.0, record.source_row
                )));
            }
        }
    }
    Ok(())
}
