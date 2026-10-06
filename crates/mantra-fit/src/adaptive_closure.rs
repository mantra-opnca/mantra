//! The adaptive Gauss-Hermite objective's closure, chosen once (issue #252).
//!
//! A fit under `AdaptiveGaussHermiteContinuous { n }` needs the exact gradient (and, for the
//! trust-region optimizers, observed Hessian and mode sensitivities) of the *same* finite-`n`
//! function it accepts steps against. That function is the single-class closure for an ordinary
//! plan and the class-marginalized closure for a `population_mixture` plan; every shared
//! derivative entry point (`derivatives.rs`, `rtr.rs`) asks this module instead of branching on
//! the plan shape itself, so an optimizer never repeats the choice and a new closure kind is added
//! in one place.

use mantra_data::SegmentedPopulation;
use mantra_engine::{MixtureModeCache, SubjectModeCache};
use mantra_information::{
    population_agq_nll_gradient_cached, population_agq_nll_observed_hessian_cached,
    population_mixture_agq_nll_closure_with_sensitivities_cached,
    population_mixture_agq_nll_gradient_with_sensitivities_cached, PopulationMixtureWeightBlock,
};
use mantra_model::{AgqSpec, ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};

use crate::SensitivityRecord;
use crate::{record_failed_closure_subjects, record_unconverged_closure_subjects};

/// What the caller needs beyond the theta gradient.
#[derive(Clone, Copy, Default)]
pub(crate) struct ClosureNeeds {
    /// The exact observed Hessian of the same objective.
    pub hessian: bool,
    /// Each subject's (or, for a mixture, each class's) mode sensitivity `d eta_hat / d theta`,
    /// for the eta predictor.
    pub sensitivities: bool,
    /// The number of fitted mixture-weight coordinates the caller's `JointCoordinates` carries; a
    /// closure that returns no weight block for a nonzero count is an error, not a silent drop.
    pub weight_coordinates: usize,
}

pub(crate) struct AdaptiveClosure {
    /// `d marginal_nll / d theta`, `[free fixed_log; free residual_log; omega_log_cholesky]`.
    pub theta_gradient: Vec<f64>,
    /// The theta observed Hessian, when requested.
    pub theta_hessian: Option<Vec<Vec<f64>>>,
    /// The fitted mixture-weight gradient (additive-log-ratio chart), when the plan fits its
    /// weights.
    pub weight_gradient: Option<Vec<f64>>,
    /// The full weight block (gradient, Hessian, cross block), present exactly when the Hessian was
    /// requested.
    pub weight: Option<PopulationMixtureWeightBlock>,
    /// Mode sensitivities, when requested.
    pub sensitivities: Option<SensitivityRecord>,
}

impl AdaptiveClosure {
    /// The weight-gradient block `JointCoordinates::with_theta_order_blocks` takes (empty when the
    /// plan fits no weights).
    pub(crate) fn weight_gradient(&self) -> Vec<f64> {
        self.weight_gradient.clone().unwrap_or_default()
    }

    pub(crate) fn hessian(&self) -> Result<&Vec<Vec<f64>>> {
        self.theta_hessian.as_ref().ok_or_else(|| {
            MantraError::Numerical("the adaptive Gauss-Hermite closure returned no Hessian".into())
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn adaptive_closure(
    candidate: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    nodes: AgqSpec,
    cache: Option<&SubjectModeCache>,
    mixture_cache: Option<&MixtureModeCache>,
    needs: ClosureNeeds,
) -> Result<AdaptiveClosure> {
    let closure = if candidate.population_mixture.is_some() && !needs.hessian {
        // Gradient only: the finite-mixture score identity over each class's adaptive gradient,
        // with first-order node blocks and no Louis term.
        let (agq, sensitivities, eta_hat) =
            population_mixture_agq_nll_gradient_with_sensitivities_cached(
                candidate,
                population,
                policy,
                nodes,
                mixture_cache,
            )?;
        record_unconverged_closure_subjects(&agq.unconverged_subjects);
        AdaptiveClosure {
            theta_gradient: agq.gradient.gradient.values,
            theta_hessian: None,
            weight_gradient: agq.weight.map(|w| w.gradient),
            weight: None,
            sensitivities: needs.sensitivities.then_some(SensitivityRecord::Mixture {
                sensitivities,
                eta_hat,
            }),
        }
    } else if candidate.population_mixture.is_some() {
        // Quadrature inside each class marginal; the Hessian is formed (the finite-mixture algebra
        // needs each class's curvature for the Louis term).
        let (closure, sensitivities, eta_hat) =
            population_mixture_agq_nll_closure_with_sensitivities_cached(
                candidate,
                population,
                policy,
                nodes,
                mixture_cache,
            )?;
        record_unconverged_closure_subjects(&closure.unconverged_subjects);
        record_failed_closure_subjects(&closure.hessian.failed_subjects);
        AdaptiveClosure {
            theta_gradient: closure.gradient.gradient.values,
            theta_hessian: Some(closure.hessian.information.values),
            weight_gradient: closure.weight.as_ref().map(|w| w.gradient.clone()),
            weight: closure.weight,
            sensitivities: needs.sensitivities.then_some(SensitivityRecord::Mixture {
                sensitivities,
                eta_hat,
            }),
        }
    } else {
        let agq = if needs.hessian {
            population_agq_nll_observed_hessian_cached(candidate, population, policy, nodes, cache)?
        } else {
            population_agq_nll_gradient_cached(candidate, population, policy, nodes, cache)?
        };
        record_unconverged_closure_subjects(&agq.unconverged_subjects);
        record_failed_closure_subjects(&agq.failed_subjects);
        AdaptiveClosure {
            theta_gradient: agq.gradient.gradient.values,
            theta_hessian: agq.hessian.map(|h| h.information.values),
            weight_gradient: None,
            weight: None,
            sensitivities: needs
                .sensitivities
                .then_some(SensitivityRecord::Single(agq.sensitivities)),
        }
    };
    if needs.weight_coordinates > 0 && closure.weight_gradient.is_none() {
        return Err(MantraError::Numerical(
            "JointCoordinates carries mixture weight coordinates but the adaptive closure \
             returned no weight block (issue #252)"
                .into(),
        ));
    }
    if needs.hessian && closure.theta_hessian.is_none() {
        return Err(MantraError::Numerical(
            "the adaptive Gauss-Hermite closure returned no Hessian".into(),
        ));
    }
    Ok(closure)
}
