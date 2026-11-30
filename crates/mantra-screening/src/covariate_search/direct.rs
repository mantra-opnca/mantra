//! The exact backend of a covariate structure search: each structure is the base fit's package
//! with its groups' terms written in, refitted as `LaplaceContinuous` by the default optimizer
//! under the base fit's held parameters. It is what a recycled backend's fits are compared with,
//! and the direct stepwise search (SCM) through the shared driver.
//!
//! Conditional samples of the random effects (issue #365's COSSAC and SAMBA read them from
//! `mantra_engine::conditional_sampler`) are not wired here yet.

use mantra_authoring::{apply_operations, Gate, TransformOperation};
use mantra_data::SegmentedPopulation;
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};

use super::dictionary::Dictionary;
use super::fitter::{SharedValue, StructureFit, StructureFitter};

/// The base fit's package with `structure`'s terms written in at `beta`.
pub fn structure_package(
    base: &ModelPackage,
    fit: &FitResult,
    dictionary: &Dictionary,
    structure: &[usize],
    beta: &[f64],
) -> Result<ModelPackage> {
    let mut fitted = base.clone();
    fitted.scientific_model = fit.model.clone();
    let mut operations: Vec<TransformOperation> = Vec::new();
    let columns = dictionary.columns(structure);
    let mut cursor = 0;
    for (g, &level) in structure.iter().enumerate() {
        if level == 0 {
            continue;
        }
        let form = &dictionary.groups[g].forms[level - 1];
        let mut operation = form.operation.clone();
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

/// Exact `LaplaceContinuous` fits of the dictionary's structures from one base fit.
pub struct DirectFitter<'a> {
    pub base: &'a ModelPackage,
    pub fit: &'a FitResult,
    pub population: &'a SegmentedPopulation,
    pub policy: &'a RuntimePolicy,
    pub dictionary: &'a Dictionary,
}

impl DirectFitter<'_> {
    /// The fitted model of `structure` started at `beta` (the base fit's other parameters).
    pub fn refit(
        &self,
        structure: &[usize],
        beta: &[f64],
        max_iterations: usize,
    ) -> Result<FitResult> {
        let package = structure_package(self.base, self.fit, self.dictionary, structure, beta)?;
        let plan = mantra_fit::uncertainty::compile_with_held(
            &package,
            self.fit.held.as_ref(),
            self.population,
        )?;
        let config = FitConfig {
            max_iterations,
            ..FitConfig::default()
        };
        fit_with_optimizer(
            OptimizerKind::Rtr,
            &plan,
            self.population,
            self.policy,
            &config,
        )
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
        let value = |model: &mantra_model::ScientificModel, id: &str| {
            model
                .parameters
                .iter()
                .find(|p| p.id.0 == id)
                .map(|p| p.value)
        };
        let ids: Vec<&String> = columns
            .iter()
            .map(|c| &self.dictionary.groups[c.group].forms[c.form].coefficients[c.function])
            .collect();
        let coefficients = ids
            .iter()
            .map(|id| value(&fit.model, id).ok_or_else(|| format!("the fit has no `{id}`")))
            .collect::<std::result::Result<Vec<f64>, String>>()?;
        // Every parameter the base fit also holds, beside its value there.
        let shared = fit
            .model
            .parameters
            .iter()
            .filter_map(|p| {
                value(&self.fit.model, &p.id.0).map(|base| SharedValue {
                    coordinate: p.id.0.clone(),
                    value: p.value,
                    base,
                    natural: None,
                    natural_base: None,
                })
            })
            .collect();
        Ok(StructureFit {
            coefficients,
            value: fit.objective,
            shared,
            stop: "converged".into(),
            pareto: None,
        })
    }
}
