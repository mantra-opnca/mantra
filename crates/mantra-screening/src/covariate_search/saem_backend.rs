//! The Monolix-like exact backend of a covariate structure search (issue #365): each structure
//! is the base fit's package with its groups' terms written in, fitted by the SAEM reference
//! stage (`StochasticApproximationEm`, `mantra_fit::fit_saem`) and scored by the
//! importance-sampling evaluation at that estimate (`ImportanceSamplingContinuous`), whose
//! standard error every fit carries. Its conditional samples are `super::conditional`'s chains
//! at the SAEM estimate.
//!
//! Neither stage is the production estimator: a SAEM stage that completed its schedule without
//! reaching its stationarity test, and an importance estimate its own rule does not qualify, are
//! noted on the fit, never hidden and never a refusal. A change in the objective between two
//! structures is a difference of two Monte Carlo estimates.

use mantra_data::SegmentedPopulation;
use mantra_fit::{
    evaluate_importance_sampling, fit_saem, FitConfig, FitResult, ImportanceSamplingPolicy,
    PopulationObjective, SaemPolicy,
};
use mantra_model::{ModelPackage, RuntimePolicy};

use super::axes::LocatedAxis;
use super::conditional::{SamplerSettings, SamplerSummary};
use super::dictionary::Dictionary;
use super::direct::{
    fitted_values, scored_records, structure_package, ExactState, FittedStructure,
};
use super::fitter::{ConditionalSamples, SampleKey, StructureFit, StructureFitter};

/// SAEM fits of the dictionary's structures from one base fit, each scored by importance
/// sampling.
pub struct SaemFitter<'a> {
    pub base: &'a ModelPackage,
    pub fit: &'a FitResult,
    pub population: &'a SegmentedPopulation,
    pub policy: &'a RuntimePolicy,
    pub dictionary: &'a Dictionary,
    pub saem: SaemPolicy,
    pub importance: ImportanceSamplingPolicy,
    located: Vec<LocatedAxis>,
    sampler: SamplerSettings,
    state: ExactState,
}

impl<'a> SaemFitter<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        base: &'a ModelPackage,
        fit: &'a FitResult,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        dictionary: &'a Dictionary,
        saem: SaemPolicy,
        importance: ImportanceSamplingPolicy,
        located: Vec<LocatedAxis>,
        sampler: SamplerSettings,
    ) -> Self {
        Self {
            base,
            fit,
            population,
            policy,
            dictionary,
            saem,
            importance,
            located,
            sampler,
            state: ExactState::default(),
        }
    }

    /// Every set of samples the fitter drew, in the order it drew them.
    pub fn sampler_summaries(&self) -> Vec<SamplerSummary> {
        self.state.summaries()
    }
}

impl StructureFitter for SaemFitter<'_> {
    fn objective_name(&self) -> &str {
        mantra_fit::IMPORTANCE_SAMPLING_OBJECTIVE
    }

    fn dictionary(&self) -> &Dictionary {
        self.dictionary
    }

    fn fit(
        &self,
        structure: &[usize],
        from: Option<(&[usize], &StructureFit)>,
        _max_iterations: usize,
    ) -> std::result::Result<StructureFit, String> {
        let text = |error: mantra_types::MantraError| error.to_string();
        let start = match from {
            Some((from, fit)) => self.dictionary.carry(from, &fit.coefficients, structure),
            None => vec![0.0; self.dictionary.columns(structure).len()],
        };
        let package = structure_package(
            self.base,
            &self.fit.model,
            self.dictionary,
            structure,
            &start,
        )
        .map_err(text)?;
        let compile = |package: &ModelPackage| {
            mantra_fit::uncertainty::compile_with_held(
                package,
                self.fit.held.as_ref(),
                self.population,
            )
        };
        let plan = compile(&package).map_err(text)?;
        let config = FitConfig {
            population_objective: PopulationObjective::StochasticApproximationEm,
            saem: Some(self.saem.clone()),
            ..FitConfig::default()
        };
        let saem = fit_saem(&plan, self.population, self.policy, &config).map_err(text)?;
        if !saem.finite_accepted_point {
            return Err(format!(
                "the SAEM stage's last iterate has no complete evaluation ({} subject(s) without \
                 a mode)",
                saem.failures.len()
            ));
        }
        let mut fitted = package;
        fitted.scientific_model = saem.model.clone();
        let plan = compile(&fitted).map_err(text)?;
        let config = FitConfig {
            population_objective: PopulationObjective::ImportanceSamplingContinuous,
            importance_sampling: Some(self.importance.clone()),
            ..FitConfig::default()
        };
        let scored = evaluate_importance_sampling(&plan, self.population, self.policy, &config)
            .map_err(text)?;
        let mut out = fitted_values(
            self.dictionary,
            &self.fit.model,
            &saem.model,
            structure,
            scored.objective,
        )?;
        out.value_standard_error = Some(scored.standard_error);
        out.stop = serde_json::to_value(saem.stop)
            .ok()
            .and_then(|stop| stop.as_str().map(str::to_owned))
            .unwrap_or_else(|| format!("{:?}", saem.stop));
        if !saem.converged {
            out.notes.push(format!(
                "the SAEM stage stopped as `{}`, not at its stationarity test",
                out.stop
            ));
        }
        if !scored.qualified {
            out.notes.push(format!(
                "the importance-sampling estimate is not qualified: {}",
                scored.unqualified.join("; ")
            ));
        }
        self.state.keep(
            structure,
            FittedStructure {
                plan,
                modes: saem
                    .latent_seed
                    .map(|seed| seed.subjects.into_iter().collect())
                    .unwrap_or_default(),
            },
        );
        Ok(out)
    }

    fn observations(&self) -> Option<usize> {
        Some(scored_records(self.fit))
    }

    fn conditional_samples(
        &self,
        structure: &[usize],
        _fit: &StructureFit,
        replicates: usize,
        key: SampleKey,
    ) -> std::result::Result<ConditionalSamples, String> {
        self.state.samples(
            &self.located,
            self.population,
            self.policy,
            &self.sampler,
            structure,
            replicates,
            key,
        )
    }
}
