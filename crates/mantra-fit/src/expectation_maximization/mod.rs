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

/// What a refusal of [`refuse_unsupported_for`] is for: the iterative two-stage stage's moment
/// M-step, the M-step over draws (SAEM and importance-sampling EM, issue #355), a posterior
/// sampler's target or NPAG's support likelihood (issue #304), each covering the same plans and
/// saying why in its own words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Consumer {
    /// The iterative two-stage stage (issue #307): its E-step is a Gaussian at each subject's
    /// mode, and its `ConditionalGaussianMomentSurrogate` adds the spread term `1/2 tr(C A)`, read
    /// from the observation term's fourth-order joint pass at every point.
    MomentMStep,
    /// SAEM (issue #54) and importance-sampling EM (issue #304): the E-step is draws of each
    /// subject's conditional distribution, scored by the observation term's value, and the
    /// surrogate over them is the plain Monte Carlo EM objective, which reads only the observation
    /// term's value and its second-order joint pass at each draw (`covariance: None`). The
    /// closed form reads the draws' moments alone. Censored records on a built-in normal
    /// residual error are taken from both sources and `poisson` likelihoods from chains (issue
    /// #355, `validation/saem/README.md` section 7); every other record family is refused,
    /// naming what is not shown or what fails.
    DrawMStep(DrawSource),
    PosteriorSampling,
    Nonparametric,
}

/// Where the M-step over draws gets its draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DrawSource {
    /// Metropolis-Hastings chain states (SAEM): every point was accepted on the target density.
    Chains,
    /// Importance draws from a heavy-tailed proposal (importance-sampling EM): every draw with a
    /// positive weight is a point, however far in the proposal's tail.
    Importance,
}

impl Consumer {
    /// What a refused feature lacks.
    fn lacks(self) -> &'static str {
        match self {
            Self::MomentMStep | Self::DrawMStep(_) => "has no derived M-step",
            Self::PosteriorSampling => "is not part of the posterior sampler's target (issue #308)",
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
fn draw_m_step_family_refusal(
    family: LikelihoodFamily,
    source: DrawSource,
) -> Option<&'static str> {
    match family {
        // Recovered from chains against the exact marginal likelihood by an independent
        // quadrature (`validation/saem/README.md` section 7).
        LikelihoodFamily::Poisson => match source {
            DrawSource::Chains => None,
            // A count's record term is differentiated in its rate, where its curvature
            // `y / lambda^2` overflows once `lambda` is below about `1e-154`, while its value
            // `lambda - y ln lambda` is still finite: a far-tail draw keeps a positive weight and
            // its second-order pass fails, which refuses the M-step. A chain never accepts a
            // state there; an importance draw is a point wherever it lands.
            DrawSource::Importance => Some(
                "a draw far in the proposal's tail keeps a positive weight where the count's \
                 curvature in its rate, y / lambda^2, overflows (lambda below about 1e-154) while \
                 its value is finite, so the M-step over that draw is refused (issue #355: one \
                 of two seeds on the poisson fixture stopped at m_step_failed)",
            ),
        },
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
        LikelihoodFamily::HiddenMarkovLikelihood => Some(
            "a hidden-Markov likelihood is a subject-level forward-algorithm marginal, not a sum \
             of record terms, and the stage's recovery on one is not shown (issue #355)",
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
        | LikelihoodFamily::HiddenMarkovLikelihood => true,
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
            Consumer::MomentMStep | Consumer::DrawMStep(_) => format!(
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
                Consumer::DrawMStep(source) => draw_m_step_family_refusal(custom.family, source),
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
                    // `censored_nll_joint_derivatives` (issue #355's evidence).
                    Consumer::DrawMStep(_) => {
                        let endpoint = plan.endpoint_index(record.endpoint.as_ref())?;
                        match plan.endpoint_residual(endpoint) {
                            ResidualError::Custom(custom) => Some(format!(
                                "a censored record on a {} likelihood is scored by that \
                                 likelihood's own censored slot, and the stage's recovery on one \
                                 is not shown (issue #355 shows left-censored records on the \
                                 built-in normal residual errors)",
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
                    Consumer::MomentMStep
                    | Consumer::PosteriorSampling
                    | Consumer::Nonparametric => Some(format!("a censored contribution {lacks}")),
                },
                EventKind::AggregateObservation { lloq, uloq, .. }
                    if lloq.is_some() || uloq.is_some() =>
                {
                    Some(match consumer {
                        Consumer::DrawMStep(_) => "a censored aggregate record is scored by its \
                                                aggregate likelihood's terms, and the stage's \
                                                recovery on one is not shown (issue #355)"
                            .to_string(),
                        Consumer::MomentMStep
                        | Consumer::PosteriorSampling
                        | Consumer::Nonparametric => format!("a censored contribution {lacks}"),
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
