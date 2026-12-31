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
use mantra_types::Result;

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
    /// The objective of a penalized fit, `lasso(<objective>)` (issue #368), which no score test
    /// reads; none for a marginal fit.
    pub penalized: Option<String>,
    /// How the fit was executed, for a screen on the solver it chose for itself (issue #476).
    pub execution: Option<mantra_types::ExecutionProvenance>,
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
            penalized: fit.penalized().map(str::to_string),
            execution: fit.execution,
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
                    penalized: fit.group_lasso.as_ref().map(|r| r.objective.clone()),
                    execution: None,
                }
            }
        }
    };
}

structured_null!(OccasionFitResult);
structured_null!(GroupFitResult);
structured_null!(GroupOccasionFitResult);
structured_null!(GroupChainFitResult);

impl From<&mantra_fit::AnyFitResult> for NullFit {
    fn from(fit: &mantra_fit::AnyFitResult) -> Self {
        match fit {
            mantra_fit::AnyFitResult::SingleLevel(r) => Self::from(r.as_ref()),
            mantra_fit::AnyFitResult::Occasion(r) => Self::from(r.as_ref()),
            mantra_fit::AnyFitResult::Group(r) => Self::from(r.as_ref()),
            mantra_fit::AnyFitResult::GroupChain(r) => Self::from(r.as_ref()),
            mantra_fit::AnyFitResult::GroupOccasion(r) => Self::from(r.as_ref()),
            mantra_fit::AnyFitResult::SegmentedOccasion(_) => {
                unreachable!("a segmented null is refused by `NullFit::from_json` (issue #293)")
            }
        }
    }
}

impl NullFit {
    /// A fit result written by any of the five fitters, read by its `latent_structure` tag
    /// (issue #185), or a stage result that is a marginal fit (`docs/fit-pipeline.md`); any other
    /// stage is refused under its own objective's name (issue #339).
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let fit = mantra_fit::stage::FitDocument::from_json(bytes)?
            .into_marginal_fit()
            .map_err(|refused| {
                mantra_types::MantraError::Validation(refused.describe("the null fit"))
            })?;
        if let mantra_fit::AnyFitResult::SegmentedOccasion(r) = &fit {
            return Err(mantra_types::MantraError::Unsupported(format!(
                "the null fit minimizes {}, an inferred occasion process's objective, whose score \
                 test is not derived (issue #293)",
                r.objective_name
            )));
        }
        Ok(Self::from(&fit))
    }

    /// The objective's name as every report carries it.
    pub fn objective_name(&self) -> String {
        self.approximation.declared_objective_name()
    }
}
