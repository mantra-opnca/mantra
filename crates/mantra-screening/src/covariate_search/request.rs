//! A covariate structure search on exact fits (issue #365, `mantra search-covariates`): the
//! request, and the run that builds the dictionary over every location the base fit's plan
//! proves, picks the declared backend and hands both to the shared drivers.
//!
//! The backend is the estimator and is always declared in the report's `objective`:
//! `laplace` refits each structure as `LaplaceContinuous`; `saem_importance` fits it by the SAEM
//! reference stage and scores it by the importance-sampling evaluation. Neither is Monolix's
//! estimator and no agreement with it is claimed.

use mantra_data::SegmentedPopulation;
use mantra_fit::{FitResult, ImportanceSamplingPolicy, SaemPolicy};
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::conditional::SamplerSettings;
use super::dictionary::{dictionary, CandidatesRequest};
use super::direct::{exact_axes, DirectFitter};
use super::missing::MissingCovariates;
use super::saem_backend::SaemFitter;
use super::search::{search, CovariateSearchReport, SearchRequest};

pub const COVARIATE_SEARCH_REQUEST_SCHEMA: &str = "mantra.covariate-search-request/v1alpha1";

/// How each structure is fitted and its objective evaluated.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "estimator", rename_all = "snake_case", deny_unknown_fields)]
// One per request, so the difference between the variants' sizes costs nothing.
#[allow(clippy::large_enum_variant)]
pub enum SearchBackend {
    /// A `LaplaceContinuous` refit by the default optimizer under the base fit's held
    /// parameters.
    #[default]
    Laplace,
    /// A `StochasticApproximationEm` fit scored by `ImportanceSamplingContinuous` at its
    /// estimate: both reference stages, each objective a Monte Carlo estimate with its standard
    /// error.
    SaemImportance {
        #[serde(default)]
        saem: SaemPolicy,
        #[serde(default)]
        importance: ImportanceSamplingPolicy,
    },
}

/// `mantra.covariate-search-request/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CovariateSearchRequest {
    pub schema_version: String,
    /// The candidate groups, in the score screen's vocabulary.
    pub candidates: CandidatesRequest,
    #[serde(default)]
    pub backend: SearchBackend,
    /// How the conditional distributions are sampled at each fit.
    #[serde(default)]
    pub sampler: SamplerSettings,
    pub search: SearchRequest,
}

impl CovariateSearchRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != COVARIATE_SEARCH_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "a covariate search request is `{COVARIATE_SEARCH_REQUEST_SCHEMA}`, not `{}`",
                self.schema_version
            )));
        }
        if matches!(
            self.candidates.missing,
            MissingCovariates::Marginalize { .. }
        ) {
            return Err(MantraError::Validation(
                "an exact covariate search writes each term into the model, which has no value \
                 for a covariate a subject lacks: the `marginalize` rule is a draw bank's \
                 (`mantra postre search`); declare `refuse` or `reference`"
                    .into(),
            ));
        }
        self.sampler.validate()?;
        self.search.validate()
    }
}

/// Runs `request` from `fit`, a converged single-level `LaplaceContinuous` fit of `package` on
/// `population`.
pub fn search_covariates(
    package: &ModelPackage,
    fit: &FitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &CovariateSearchRequest,
) -> Result<CovariateSearchReport> {
    request.validate()?;
    if !fit.converged {
        return Err(MantraError::Validation(
            "a covariate search starts from a converged fit".into(),
        ));
    }
    let (located, axes) = exact_axes(package, fit, population)?;
    if located.is_empty() {
        return Err(MantraError::Validation(
            "the fitted plan proves no population location (a mu-referenced parameter, or one \
             with no random effect that is `theta` on its chart): there is nothing a covariate \
             group can move"
                .into(),
        ));
    }
    let subjects: Vec<String> = population
        .subjects
        .iter()
        .map(|subject| subject.subject.0.clone())
        .collect();
    let dictionary = dictionary(
        &axes,
        &subjects,
        &fit.model,
        population,
        &request.candidates,
    )?;
    let (mut report, samplers) = match &request.backend {
        SearchBackend::Laplace => {
            let fitter = DirectFitter::new(package, fit, population, policy, &dictionary)
                .with_sampling(located, request.sampler);
            let report = search(&fitter, &request.search, policy.num_threads)?;
            (report, fitter.sampler_summaries())
        }
        SearchBackend::SaemImportance { saem, importance } => {
            let fitter = SaemFitter::new(
                package,
                fit,
                population,
                policy,
                &dictionary,
                saem.clone(),
                importance.clone(),
                located,
                request.sampler,
            );
            let report = search(&fitter, &request.search, policy.num_threads)?;
            (report, fitter.sampler_summaries())
        }
    };
    debug_assert_eq!(report.samplers, samplers);
    report.samplers = samplers;
    Ok(report)
}
