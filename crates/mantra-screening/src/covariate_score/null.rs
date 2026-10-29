//! The fitted null a covariate screen scores at, from whichever fitter produced it (issue #300):
//! a population fit (`mantra fit`, under `LaplaceContinuous` or `AdaptiveGaussHermiteContinuous`),
//! or the occasion, group, group-occasion and group-chain fitters.

use mantra_fit::group_chain_fit::GroupChainFitResult;
use mantra_fit::group_fit::GroupFitResult;
use mantra_fit::group_occasion_fit::GroupOccasionFitResult;
use mantra_fit::occasion_fit::OccasionFitResult;
use mantra_fit::{ConditionalHessianAudit, FitResult};
use mantra_model::held::HeldParameterRequest;
use mantra_model::{AgqSpec, MarginalApproximation, ScientificModel};
use mantra_types::{MantraError, Result};

/// What a screen needs of a fit: the fitted model, its objective under its own name, whether it
/// converged, what it held and its conditional-Hessian audit.
#[derive(Debug, Clone, PartialEq)]
pub struct NullFit {
    pub model: ScientificModel,
    pub objective: f64,
    pub converged: bool,
    pub optimizer: String,
    pub held: Option<HeldParameterRequest>,
    pub conditional_hessian_audit: Option<ConditionalHessianAudit>,
    pub approximation: MarginalApproximation,
    /// The digest of the population prior the fit was a maximum a posteriori fit under (issue
    /// #202); a score test is the likelihood's and refuses one.
    pub population_prior: Option<String>,
}

impl From<&FitResult> for NullFit {
    fn from(fit: &FitResult) -> Self {
        let approximation = fit
            .marginal_approximation
            .as_ref()
            .and_then(|declaration| {
                MarginalApproximation::from_spec(AgqSpec::new(
                    declaration.nodes_per_dimension,
                    declaration.grid_factor,
                ))
                .ok()
            })
            .unwrap_or_default();
        Self {
            model: fit.model.clone(),
            objective: fit.objective,
            converged: fit.converged,
            optimizer: fit.optimizer.clone(),
            held: fit.held.clone(),
            conditional_hessian_audit: fit.conditional_hessian_audit.clone(),
            approximation,
            population_prior: fit.population_prior.as_ref().map(|r| r.digest.clone()),
        }
    }
}

macro_rules! structured_null {
    ($result:ty) => {
        impl From<&$result> for NullFit {
            /// The structured fitters refuse held parameters and fit `LaplaceContinuous` only.
            fn from(fit: &$result) -> Self {
                Self {
                    model: fit.model.clone(),
                    objective: fit.objective,
                    converged: fit.converged,
                    optimizer: fit.optimizer.clone(),
                    held: None,
                    conditional_hessian_audit: fit.conditional_hessian_audit.clone(),
                    approximation: MarginalApproximation::LaplaceContinuous,
                    population_prior: fit.population_prior.as_ref().map(|r| r.digest.clone()),
                }
            }
        }
    };
}

structured_null!(OccasionFitResult);
structured_null!(GroupFitResult);
structured_null!(GroupOccasionFitResult);
structured_null!(GroupChainFitResult);

impl NullFit {
    /// A fit result written by any of the five fitters, read as the one it is.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        if let Ok(fit) = serde_json::from_slice::<FitResult>(bytes) {
            return Ok(Self::from(&fit));
        }
        if let Ok(fit) = serde_json::from_slice::<OccasionFitResult>(bytes) {
            return Ok(Self::from(&fit));
        }
        if let Ok(fit) = serde_json::from_slice::<GroupOccasionFitResult>(bytes) {
            return Ok(Self::from(&fit));
        }
        if let Ok(fit) = serde_json::from_slice::<GroupFitResult>(bytes) {
            return Ok(Self::from(&fit));
        }
        if let Ok(fit) = serde_json::from_slice::<GroupChainFitResult>(bytes) {
            return Ok(Self::from(&fit));
        }
        Err(MantraError::Validation(
            "the fit result is none of a population, occasion, group, group-occasion or \
             group-chain fit"
                .into(),
        ))
    }

    /// The objective's name as every report carries it.
    pub fn objective_name(&self) -> String {
        match self.approximation.resolve() {
            MarginalApproximation::LaplaceContinuous
            | MarginalApproximation::LaplaceExpectedCurvatureContinuous => {
                self.approximation.objective_name().to_string()
            }
            MarginalApproximation::AdaptiveGaussHermiteContinuous {
                nodes_per_dimension,
                grid_factor,
            } => format!(
                "{} ({})",
                self.approximation.objective_name(),
                AgqSpec::new(nodes_per_dimension.get(), grid_factor).label()
            ),
        }
    }
}
