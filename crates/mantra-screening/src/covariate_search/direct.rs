//! The exact backend of a covariate structure search: each structure is the base fit's package
//! with its groups' terms written in, refitted as `LaplaceContinuous` by the default optimizer
//! under the base fit's held parameters. It is what a recycled backend's fits are compared with,
//! and the direct stepwise search (SCM) through the shared driver.
//!
//! Its conditional samples (issue #365's conventional COSSAC and SAMBA) are
//! `super::conditional`'s chains at each structure's fit, started at that fit's modes.

use mantra_authoring::{apply_operations, Gate, TransformOperation};
use mantra_data::SegmentedPopulation;
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy, ScientificModel};
use mantra_types::{MantraError, Result};

use std::collections::BTreeMap;
use std::sync::Mutex;

use mantra_model::ExecutableModelPlan;
use mantra_types::SubjectId;

use super::axes::{located_axes, LocatedAxis};
use super::conditional::{AxisBinding, SamplerSettings, SamplerSummary};
use super::dictionary::{Dictionary, LocationAxis, Structure};
use super::fitter::{ConditionalSamples, SampleKey, SharedValue, StructureFit, StructureFitter};

/// The base fit's package with `structure`'s terms written in at `beta`.
pub fn structure_package(
    base: &ModelPackage,
    fitted_model: &ScientificModel,
    dictionary: &Dictionary,
    structure: &[usize],
    beta: &[f64],
) -> Result<ModelPackage> {
    let mut fitted = base.clone();
    fitted.scientific_model = fitted_model.clone();
    let mut operations: Vec<TransformOperation> = Vec::new();
    let columns = dictionary.columns(structure);
    let mut cursor = 0;
    for (g, &level) in structure.iter().enumerate() {
        if level == 0 {
            continue;
        }
        let form = &dictionary.groups[g].forms[level - 1];
        let mut operation = form.covariate_operation()?.clone();
        if let TransformOperation::AddCovariateTerm { coefficients, .. } = &mut operation {
            for coefficient in coefficients.iter_mut() {
                debug_assert_eq!(columns[cursor].group, g);
                coefficient.value = beta[cursor];
                cursor += 1;
            }
        }
        operations.push(operation);
    }
    if operations.is_empty() {
        return Ok(fitted);
    }
    let source =
        serde_json::to_vec(&fitted).map_err(|e| MantraError::Serialization(e.to_string()))?;
    let transformed = apply_operations(&source, &operations, Gate::Compile)
        .map_err(|error| MantraError::Validation(format!("{error:?}")))?;
    Ok(load_model_package(&transformed.bytes)?.package)
}

/// The base fit's plan, the locations it proves and the dictionary's axes over them: what an
/// exact backend's dictionary is built on (a bank names its own axes).
pub fn exact_axes(
    base: &ModelPackage,
    fit: &FitResult,
    population: &SegmentedPopulation,
) -> Result<(Vec<LocatedAxis>, Vec<LocationAxis>)> {
    let mut fitted = base.clone();
    fitted.scientific_model = fit.model.clone();
    let plan = mantra_fit::uncertainty::compile_with_held(&fitted, fit.held.as_ref(), population)?;
    let located = located_axes(&plan);
    let axes = located
        .iter()
        .map(|axis| axis.location_axis(format!("{}_{}", axis.chart_name(), axis.population)))
        .collect();
    Ok((located, axes))
}

/// A structure's fitted plan and its conditional modes in the whitened basis: where an exact
/// backend's chains are run and started.
pub(crate) struct FittedStructure {
    pub plan: ExecutableModelPlan,
    pub modes: BTreeMap<SubjectId, Vec<f64>>,
}

/// The fitted structures an exact backend keeps for its samples, and every sampler summary.
#[derive(Default)]
pub(crate) struct ExactState {
    pub fitted: Mutex<BTreeMap<Structure, std::sync::Arc<FittedStructure>>>,
    pub samplers: Mutex<Vec<SamplerSummary>>,
}

impl ExactState {
    pub fn summaries(&self) -> Vec<SamplerSummary> {
        self.samplers.lock().expect("sampler summaries").clone()
    }

    pub fn keep(&self, structure: &[usize], fitted: FittedStructure) {
        self.fitted
            .lock()
            .expect("fitted structures")
            .insert(structure.to_vec(), std::sync::Arc::new(fitted));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn samples(
        &self,
        located: &[LocatedAxis],
        population: &SegmentedPopulation,
        policy: &RuntimePolicy,
        settings: &SamplerSettings,
        structure: &[usize],
        replicates: usize,
        key: SampleKey,
    ) -> std::result::Result<ConditionalSamples, String> {
        let fitted = self
            .fitted
            .lock()
            .expect("fitted structures")
            .get(structure)
            .cloned()
            .ok_or("the structure has no fit to sample at")?;
        let axes = located
            .iter()
            .map(|axis| AxisBinding::of(&fitted.plan, axis))
            .collect::<Result<Vec<_>>>()
            .map_err(|error| error.to_string())?;
        let (samples, summary) = super::conditional::draw(
            &fitted.plan,
            population,
            &fitted.modes,
            &axes,
            settings,
            replicates,
            key,
            policy,
        )
        .map_err(|error| error.to_string())?;
        self.samplers
            .lock()
            .expect("sampler summaries")
            .push(summary);
        Ok(samples)
    }
}

/// The records a fit's objective scored: observed, censored and aggregate ones.
pub(crate) fn scored_records(fit: &FitResult) -> usize {
    use mantra_engine::PredictionRecordState as State;
    fit.population_evaluation
        .subjects
        .iter()
        .flat_map(|subject| &subject.predictions)
        .filter(|prediction| match prediction.record_state {
            State::Observed | State::Censored | State::Aggregate => true,
            State::Missing | State::Excluded => false,
        })
        .count()
}

/// A fitted model as a structure's fit: its coefficients by parameter id, and every parameter
/// the base fit also holds beside its value there.
pub(crate) fn fitted_values(
    dictionary: &Dictionary,
    base: &mantra_model::ScientificModel,
    model: &mantra_model::ScientificModel,
    structure: &[usize],
    objective: f64,
) -> std::result::Result<StructureFit, String> {
    let value = |model: &mantra_model::ScientificModel, id: &str| {
        model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .map(|p| p.value)
    };
    let coefficients = dictionary
        .columns(structure)
        .iter()
        .map(|c| &dictionary.groups[c.group].forms[c.form].coefficients[c.function])
        .map(|id| value(model, id).ok_or_else(|| format!("the fit has no `{id}`")))
        .collect::<std::result::Result<Vec<f64>, String>>()?;
    let shared = model
        .parameters
        .iter()
        .filter_map(|p| {
            value(base, &p.id.0).map(|base| SharedValue {
                coordinate: p.id.0.clone(),
                target: Some(mantra_model::CoordinateTarget::parameter(p.id.0.as_str())),
                value: p.value,
                base,
                natural: Some(p.value),
                natural_base: Some(base),
                natural_unavailable: None,
            })
        })
        .collect();
    Ok(StructureFit {
        coefficients,
        value: objective,
        shared,
        stop: "converged".into(),
        pareto: None,
        value_standard_error: None,
        notes: Vec::new(),
    })
}

/// Exact `LaplaceContinuous` fits of the dictionary's structures from one base fit.
pub struct DirectFitter<'a> {
    pub base: &'a ModelPackage,
    pub fit: &'a FitResult,
    pub population: &'a SegmentedPopulation,
    pub policy: &'a RuntimePolicy,
    pub dictionary: &'a Dictionary,
    /// The dictionary's axes as the plan proves them and how the conditional distributions are
    /// sampled; none where the fitter is asked for fits alone.
    sampling: Option<(Vec<LocatedAxis>, SamplerSettings)>,
    state: ExactState,
}

impl<'a> DirectFitter<'a> {
    /// A fitter of structures alone: it draws no conditional samples.
    pub fn new(
        base: &'a ModelPackage,
        fit: &'a FitResult,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        dictionary: &'a Dictionary,
    ) -> Self {
        Self {
            base,
            fit,
            population,
            policy,
            dictionary,
            sampling: None,
            state: ExactState::default(),
        }
    }

    /// The fitter with conditional samples over `located` (the dictionary's axes, in order).
    pub fn with_sampling(mut self, located: Vec<LocatedAxis>, settings: SamplerSettings) -> Self {
        self.sampling = Some((located, settings));
        self
    }

    /// Every set of samples the fitter drew, in the order it drew them.
    pub fn sampler_summaries(&self) -> Vec<SamplerSummary> {
        self.state.summaries()
    }

    /// The fitted model of `structure` started at `beta` (the base fit's other parameters).
    pub fn refit(
        &self,
        structure: &[usize],
        beta: &[f64],
        max_iterations: usize,
    ) -> Result<FitResult> {
        let package =
            structure_package(self.base, &self.fit.model, self.dictionary, structure, beta)?;
        let plan = mantra_fit::uncertainty::compile_with_held(
            &package,
            self.fit.held.as_ref(),
            self.population,
        )?;
        let config = FitConfig {
            max_iterations,
            ..FitConfig::default()
        };
        let fit = fit_with_optimizer(
            OptimizerKind::Rtr,
            &plan,
            self.population,
            self.policy,
            &config,
        )?;
        if self.sampling.is_some() && fit.converged {
            let mut fitted = package;
            fitted.scientific_model = fit.model.clone();
            self.state.keep(
                structure,
                FittedStructure {
                    plan: mantra_fit::uncertainty::compile_with_held(
                        &fitted,
                        self.fit.held.as_ref(),
                        self.population,
                    )?,
                    modes: fit
                        .population_evaluation
                        .subjects
                        .iter()
                        .filter_map(|s| Some((s.subject.clone(), s.eta_whitened.clone()?)))
                        .collect(),
                },
            );
        }
        Ok(fit)
    }
}

impl StructureFitter for DirectFitter<'_> {
    fn objective_name(&self) -> &str {
        mantra_model::quadrature::LAPLACE_CONTINUOUS_NAME
    }

    fn dictionary(&self) -> &Dictionary {
        self.dictionary
    }

    fn fit(
        &self,
        structure: &[usize],
        from: Option<(&[usize], &StructureFit)>,
        max_iterations: usize,
    ) -> std::result::Result<StructureFit, String> {
        let columns = self.dictionary.columns(structure);
        let start = match from {
            Some((from, fit)) => self.dictionary.carry(from, &fit.coefficients, structure),
            None => vec![0.0; columns.len()],
        };
        let fit = self
            .refit(structure, &start, max_iterations)
            .map_err(|error| error.to_string())?;
        if !fit.converged {
            return Err("the exact fit did not converge".into());
        }
        fitted_values(
            self.dictionary,
            &self.fit.model,
            &fit.model,
            structure,
            fit.objective,
        )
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
        let Some((located, settings)) = &self.sampling else {
            return Err(format!(
                "this {} backend was not given its axes and sampler settings, so it draws no \
                 conditional samples",
                self.objective_name()
            ));
        };
        self.state.samples(
            located,
            self.population,
            self.policy,
            settings,
            structure,
            replicates,
            key,
        )
    }
}
