//! The shared EM substrate (issue #307, `docs/iterative-two-stage.md`): the sufficient statistics
//! every E-step provider fills, the closed-form M-step (Omega in its factor, mu-referenced
//! population parameters by GLS) and the declared surrogate the remaining parameters maximize.
//! The iterative two-stage stage is the first provider; SAEM (#54) and importance-sampling EM
//! (#304) add their own providers and call this M-step unchanged.

pub(crate) mod classes;
pub(crate) mod first_order_maximization;
pub mod frem;
mod group_units;
pub mod held_cell;
pub mod m_step;
pub(crate) mod occasion_replicas;
pub mod omega_read;
pub mod statistics;
pub mod surrogate;

pub use m_step::{
    closed_form_m_step, latent_centering, ClosedFormUpdate, MuDesign, PopulationMove,
};
pub use omega_read::OmegaMoments;
pub use statistics::{
    BlockStatistics, LatentPoint, PointClasses, SubjectLatentSet, SubjectUpdateFailure,
    SufficientStatistics,
};
pub use surrogate::{
    ConditionalSurrogate, SurrogateBlock, SurrogateCoordinate, SurrogatePoint, SurrogateValue,
    CONDITIONAL_GAUSSIAN_MOMENT_SURROGATE,
};

use mantra_data::{EventKind, SegmentedPopulation};
use mantra_model::{ExecutableModelPlan, LikelihoodFamily, ResidualError};
use mantra_types::{MantraError, Result};

/// The single-level plan and population a stage runs `plan` on where it has occasion or group
/// effects (issues #308 and #494), or `None` where it is one already: what a stage's result calls
/// its single-level form.
pub fn single_level_form(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &mantra_model::RuntimePolicy,
) -> Result<Option<(ExecutableModelPlan, SegmentedPopulation)>> {
    let form =
        occasion_replicas::OccasionReplicas::of(plan, population, policy, "single_level_form")?;
    Ok(form.map(|form| (form.plan, form.population)))
}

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
    /// closed form reads the draws' moments alone.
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
            Self::PosteriorSampling => {
                "has no declared measure for the posterior sampler's prior on its scale"
            }
            Self::Variational => "has no derived step of the variational bound's scale",
            Self::Nonparametric => "has no derived step of NPAG's shared parameters",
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

/// Why every stage here refuses an endpoint's likelihood family, or none where they take it
/// (issues #355, #308). Every stage reads a subject's whole observation term: its value at a draw,
/// a state or a support point, its first-order pass (`nuts`, the variational bound), its
/// second-order one (the M-step over draws) or its fourth-order one (the moment M-step's spread
/// term), so a family with that term needs nothing of its own. `tests/draw_m_step_families.rs`
/// holds the stages over draws to exact estimates, and `tests/record_family_consumers.rs` the
/// others to each family's written-out density.
fn family_refusal(family: LikelihoodFamily) -> Option<&'static str> {
    match family {
        // A lagged record is conditioned on the previous observed value, which is data; a hidden
        // chain's forward-algorithm marginal is a subject-level term (issue #404).
        LikelihoodFamily::Poisson
        | LikelihoodFamily::Distribution(_)
        | LikelihoodFamily::NegativeBinomial
        | LikelihoodFamily::BernoulliLogit
        | LikelihoodFamily::ExponentialTte
        | LikelihoodFamily::MixedLikelihood
        | LikelihoodFamily::ObservedLagLikelihood
        | LikelihoodFamily::HiddenMarkovLikelihood
        | LikelihoodFamily::HiddenMarkovMember
        // A time-to-event record reads its hazard and cumulative hazard from the subject's solve,
        // as every record reads its prediction (issue #387).
        | LikelihoodFamily::TimeToEvent
        // Process noise is scored by the Kalman innovation law of the subject's whole record
        // sequence, a subject-level term as a hidden chain's is, at every order these stages
        // read (issue #494; `tests/process_noise_stages.rs`).
        | LikelihoodFamily::KalmanInnovation
        // A distance to the predicted curve is one more subject-level term (issue #501).
        | LikelihoodFamily::GeometricDistance
        | LikelihoodFamily::UserDefined => None,
    }
}

/// Why an endpoint's likelihood has no probability for a record censored in `direction`, or none
/// where it has one: said before a stage starts, rather than by its first evaluation. A censored
/// record's term is `-ln` of a tail probability in the subject's one observation term, so every
/// stage that reads the term takes it (issues #355, #440, #308).
fn censoring_refusal(
    residual: &ResidualError,
    direction: mantra_data::CensoringDirection,
) -> Option<String> {
    use mantra_data::CensoringDirection as Direction;
    match residual {
        ResidualError::Additive { .. }
        | ResidualError::Proportional { .. }
        | ResidualError::Combined { .. }
        | ResidualError::Power { .. }
        | ResidualError::CombinedSd { .. }
        | ResidualError::LogNormal { .. } => (direction != Direction::Left).then(|| {
            "the built-in Gaussian likelihoods define only the lower tail's probability; the \
             `distribution` likelihood family `normal` defines all three"
                .to_string()
        }),
        ResidualError::Custom(custom) => {
            // A hidden chain's states carry their own censored terms, and a time-to-event record's
            // censoring is its survival; both are checked where they are scored.
            if custom.hidden_markov.is_some() || custom.family == LikelihoodFamily::TimeToEvent {
                return None;
            }
            let term = match direction {
                Direction::Left => &custom.censored_nll,
                Direction::Right => &custom.right_censored_nll,
                Direction::Interval => &custom.interval_censored_nll,
            };
            term.is_none().then(|| {
                format!(
                    "its {} likelihood defines no probability for one",
                    custom.family.name()
                )
            })
        }
    }
}

/// Refuses, by name, a plan whose expressions read a free Omega cell (issues #97, #308) where the
/// consumer does not differentiate the read. The guard shared with the Laplace chain passes such a
/// plan, because that chain folds the read onto the covariance chart, and so does the EM M-step's
/// surrogate (issue #494, [`omega_read`]); a FREM plan's M-step updates Omega with the covariate
/// rows of the joint factor, which that surrogate does not move. A `sigma` read is folded inside
/// the engine's joint passes, which every stage here differentiates through.
fn refuse_free_omega_reads(
    plan: &ExecutableModelPlan,
    what: &str,
    consumer: Consumer,
) -> Result<()> {
    let cells: Vec<String> = plan
        .free_omega_cell_reads()
        .iter()
        .map(|cell| {
            format!(
                "omega[{}, {}]",
                plan.eta_ids[cell.row].0, plan.eta_ids[cell.col].0
            )
        })
        .collect();
    if cells.is_empty() {
        return Ok(());
    }
    let why = match consumer {
        Consumer::MomentMStep | Consumer::DrawMStep => {
            if plan.frem().is_none() {
                return Ok(());
            }
            "a FREM plan's M-step updates Omega with the covariates' joint second moments, which \
             leave out how the records depend on Omega once the effects are given"
        }
        // Issue #494: `subject_gradient` folds the read onto Omega's chart.
        Consumer::PosteriorSampling | Consumer::Variational => return Ok(()),
        Consumer::Nonparametric => {
            "the stage estimates a discrete distribution of the effects and has no Omega to read"
        }
    };
    Err(MantraError::Unsupported(format!(
        "{what}: an expression reads {} (issue #97), which is estimated; {why}. Hold the cell, or \
         fit with a marginal optimizer such as `rtr`",
        cells.join(", ")
    )))
}

/// [`refuse_unsupported`] for `consumer`: the same plans, refused in its words.
pub(crate) fn refuse_unsupported_for(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    what: &str,
    consumer: Consumer,
) -> Result<()> {
    let lacks = consumer.lacks();
    match consumer {
        // Issue #308: a point carries its class (`classes`).
        Consumer::MomentMStep | Consumer::DrawMStep => {
            classes::refuse_unsupported_mixture(plan, what)?;
        }
        Consumer::Nonparametric => {
            mantra_engine::reject_population_mixture_for_fitting(plan, what)?;
        }
        // Issue #494: a subject's term is its classes' together (`subject_gradient`).
        Consumer::PosteriorSampling | Consumer::Variational => {}
    }
    mantra_engine::sde_kalman::refuse_without_exact_law(plan, what)?;
    mantra_engine::reject_occasion_level_random_effects(plan, what)?;
    mantra_engine::reject_group_level_random_effects(plan, what)?;
    match consumer {
        // Issue #308: the M-step's moments are over the joint block of effects and covariates.
        // Lumped occasion effects are subject-level ones: the engine's schedule decides which a
        // record reads, in the observation term and its joint pass alike, and a parameter that
        // reads several is never mu-referenced (`mu_reference::analyze`), so the surrogate moves
        // it.
        Consumer::MomentMStep | Consumer::DrawMStep => frem::refuse_unsupported_block(plan, what)?,
        // These read the same schedule through the observation term's value and first-order pass.
        Consumer::Nonparametric => mantra_engine::reject_frem_covariate_density(plan, what)?,
        // Issue #494: the covariates' density is part of the subject's term.
        Consumer::PosteriorSampling | Consumer::Variational => {}
    }
    mantra_engine::reject_non_subject_residual_effect_bindings(plan, what)?;
    mantra_engine::reject_free_omega_sigma_reads(plan, what)?;
    refuse_free_omega_reads(plan, what, consumer)?;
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
            let why = family_refusal(custom.family);
            if let Some(why) = why {
                return Err(MantraError::Unsupported(format!(
                    "{what}: endpoint {id} has a {family} likelihood; {why}"
                )));
            }
        }
    }
    for subject in &population.subjects {
        for record in &subject.events {
            if let EventKind::CensoredObservation { direction, .. } = &record.event {
                let endpoint = plan.endpoint_index(record.endpoint.as_ref())?;
                if let Some(why) = censoring_refusal(plan.endpoint_residual(endpoint), *direction) {
                    return Err(MantraError::Unsupported(format!(
                        "{what}: subject {} has a {}-censored record (source row {}); {why}",
                        subject.subject.0,
                        direction.as_str(),
                        record.source_row
                    )));
                }
            }
        }
    }
    Ok(())
}
