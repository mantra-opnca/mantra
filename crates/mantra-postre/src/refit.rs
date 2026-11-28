//! The exact refit and the comparison (`docs/postre.md` section 8). Each structure the selection
//! names (selected, best predictive, the full reference, the near-equivalent ones) is written as a
//! package by `add_covariate_term`, started from its point projection, and fitted twice under
//! `LaplaceContinuous`:
//!
//! - **refit**: the population parameters, Omega and Sigma free, with the fit's own convergence and
//!   uncertainty rules;
//! - **frozen-nuisance fit**: Omega, Sigma and every fixed effect that is not an axis held at the
//!   base fit, so its optimum is `FrozenNuisanceLaplaceContinuous`'s, the decomposition arm.
//!
//! The recycled fit is never the authoritative final fit; only a converged refit with a
//! qualified uncertainty report is one, and every objective is reported under its own name.

use std::collections::BTreeSet;

use mantra_data::SegmentedPopulation;
use mantra_fit::uncertainty::{record_parameter_uncertainty, ParameterUncertaintyRequest};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::held::{HeldParameterRequest, HeldTarget};
use mantra_model::{ModelPackage, RuntimePolicy, SemanticId};
use mantra_types::Result;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::bank::SurfaceBank;
use crate::objective::{frozen_nuisance, structure_package, Recycled};
use crate::select::SelectionReport;
use crate::surface::{tuned_surfaces, Support, SurfaceRequest};

pub const POSTRE_REFIT_SCHEMA: &str = "mantra.postre-refit/v1alpha1";

/// One fit of one structure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FitSummary {
    pub objective_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    pub converged: bool,
    /// The fit's own uncertainty qualification (refit only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty_qualified: Option<bool>,
    /// The fitted values of the structure's coefficients, in its column order.
    pub coefficients: Vec<f64>,
    /// The fitted Omega diagonal and residual parameters, by id.
    pub nuisance: Vec<(String, f64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

/// One structure's comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StructureRefit {
    pub label: String,
    pub structure: Vec<usize>,
    /// Which selection roles it holds (`selected`, `best_predictive`, `full_reference`,
    /// `near_equivalent`).
    pub roles: Vec<String>,
    pub coefficient_ids: Vec<String>,
    /// The point projection it started from.
    pub recycled_coefficients: Vec<f64>,
    /// `SurfaceRecycledLaplaceContinuous` and `FrozenNuisanceLaplaceContinuous` there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recycled_objective: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frozen_objective_at_start: Option<f64>,
    pub frozen_fit: FitSummary,
    pub refit: FitSummary,
    /// The refit is converged with a qualified uncertainty report.
    pub authoritative: bool,
    /// The package the refit was fitted from, with its start written in.
    #[schemars(with = "serde_json::Value")]
    pub package: ModelPackage,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RefitReport {
    pub schema_version: String,
    pub maturity: String,
    pub bank_digest: String,
    pub base_objective: f64,
    pub structures: Vec<StructureRefit>,
    /// The structures in the order of their refitted `LaplaceContinuous` objective, converged
    /// refits only.
    pub refit_ranking: Vec<String>,
    /// The selected structure's refitted objective is not the lowest among the refitted
    /// structures with no more coefficients.
    pub selection_reversed: bool,
    pub note: String,
}

/// Every random-effect block, residual parameter and non-axis fixed effect, held.
fn frozen_request(
    fit: &FitResult,
    bank: &SurfaceBank,
    coefficients: &[String],
) -> HeldParameterRequest {
    let axes: BTreeSet<&str> = bank.axes.iter().map(|a| a.population.as_str()).collect();
    let mut held: Vec<HeldTarget> = fit
        .held
        .as_ref()
        .map(|h| h.held.clone())
        .unwrap_or_default();
    for parameter in &fit.model.parameters {
        let id = parameter.id.0.as_str();
        if axes.contains(id) || coefficients.iter().any(|c| c == id) {
            continue;
        }
        let target = HeldTarget::Parameter {
            id: parameter.id.clone(),
        };
        if !held.contains(&target) {
            held.push(target);
        }
    }
    for block in &fit.model.random_effects {
        held.push(HeldTarget::RandomEffectGroup {
            block: block.id.clone(),
            effects: block.effects.clone(),
        });
    }
    HeldParameterRequest::new(held)
}

fn summarize(
    objective_name: &str,
    fit: std::result::Result<FitResult, String>,
    coefficients: &[String],
    qualified: Option<bool>,
) -> FitSummary {
    match fit {
        Ok(fit) => {
            let value = |id: &str| {
                fit.model
                    .parameters
                    .iter()
                    .find(|p| p.id.0 == id)
                    .map(|p| p.value)
                    .unwrap_or(f64::NAN)
            };
            let mut nuisance: Vec<(String, f64)> = fit
                .model
                .parameters
                .iter()
                .filter(|p| matches!(p.role, mantra_model::ParameterRole::Residual))
                .map(|p| (p.id.0.clone(), p.value))
                .collect();
            for block in &fit.model.random_effects {
                for (k, effect) in block.effects.iter().enumerate() {
                    if let Some(row) = block.covariance.get(k) {
                        nuisance.push((format!("omega({})", effect.0), row[k]));
                    }
                }
            }
            FitSummary {
                objective_name: objective_name.into(),
                objective: Some(fit.objective),
                converged: fit.converged,
                uncertainty_qualified: qualified.map(|_| {
                    fit.uncertainty
                        .as_ref()
                        .is_some_and(|u| u.qualification.qualified)
                }),
                coefficients: coefficients.iter().map(|c| value(c)).collect(),
                nuisance,
                failure: None,
            }
        }
        Err(error) => FitSummary {
            objective_name: objective_name.into(),
            objective: None,
            converged: false,
            uncertainty_qualified: None,
            coefficients: Vec::new(),
            nuisance: Vec::new(),
            failure: Some(error),
        },
    }
}

/// Inputs of the refit.
pub struct RefitInputs<'a> {
    pub package: &'a ModelPackage,
    pub fit: &'a FitResult,
    pub population: &'a SegmentedPopulation,
    pub policy: &'a RuntimePolicy,
    pub bank: &'a SurfaceBank,
    pub selection: &'a SelectionReport,
    pub surface: &'a SurfaceRequest,
    pub threads: Option<usize>,
}

/// Refits the structures the selection names.
pub fn refit(inputs: &RefitInputs<'_>) -> Result<RefitReport> {
    let report = inputs.selection;
    let selection = &report.selection;
    let dictionary = &report.dictionary;
    let mut chosen: Vec<(usize, Vec<String>)> = Vec::new();
    let mut add = |k: usize, role: &str| match chosen.iter_mut().find(|(i, _)| *i == k) {
        Some((_, roles)) => roles.push(role.into()),
        None => chosen.push((k, vec![role.into()])),
    };
    if let Some(k) = selection.selected {
        add(k, "selected");
    }
    if let Some(k) = selection.best_predictive {
        add(k, "best_predictive");
    }
    add(selection.full_reference, "full_reference");
    for &k in &selection.near_equivalent {
        add(k, "near_equivalent");
    }
    let surfaces = tuned_surfaces(
        inputs.bank,
        report.surface,
        inputs.surface,
        None,
        inputs.threads,
    )?;
    let support = Support::of(inputs.bank, &surfaces, &inputs.surface.support)?;
    let anchor: Vec<f64> = inputs.bank.axes.iter().map(|a| a.base).collect();
    let order = inputs.policy.execution.reduction();
    let mut structures = Vec::new();
    for (k, roles) in chosen {
        let record = &selection.structures[k];
        let structure = record.structure.clone();
        let columns = dictionary.columns(&structure);
        let coefficient_ids: Vec<String> = columns
            .iter()
            .map(|c| dictionary.groups[c.group].forms[c.form].coefficients[c.function].clone())
            .collect();
        let start = if record.point_coefficients.len() == columns.len() {
            record.point_coefficients.clone()
        } else {
            vec![0.0; columns.len()]
        };
        let recycled = Recycled::new(dictionary, &surfaces, &support, &anchor, &structure, order);
        let recycled_objective = recycled.evaluate(&start).ok().map(|e| e.value);
        let frozen_at_start = frozen_nuisance(
            inputs.package,
            inputs.fit,
            inputs.population,
            inputs.policy,
            dictionary,
            &structure,
            &start,
        )
        .ok()
        .and_then(|(objective, _)| objective);
        let package =
            structure_package(inputs.package, inputs.fit, dictionary, &structure, &start)?;
        let fit_one = |held: Option<&HeldParameterRequest>, with_uncertainty: bool| {
            let plan =
                mantra_fit::uncertainty::compile_with_held(&package, held, inputs.population)
                    .map_err(|e| e.to_string())?;
            let mut fit = fit_with_optimizer(
                OptimizerKind::Rtr,
                &plan,
                inputs.population,
                inputs.policy,
                &FitConfig::default(),
            )
            .map_err(|e| e.to_string())?;
            if with_uncertainty {
                let _ = record_parameter_uncertainty(
                    &package,
                    &mut fit,
                    inputs.population,
                    inputs.policy,
                    &ParameterUncertaintyRequest::default(),
                );
            }
            Ok::<_, String>(fit)
        };
        let frozen_held = frozen_request(inputs.fit, inputs.bank, &coefficient_ids);
        let frozen_fit = summarize(
            crate::FROZEN_NUISANCE_OBJECTIVE,
            fit_one(Some(&frozen_held), false),
            &coefficient_ids,
            None,
        );
        let refit = summarize(
            mantra_model::quadrature::LAPLACE_CONTINUOUS_NAME,
            fit_one(inputs.fit.held.as_ref(), true),
            &coefficient_ids,
            Some(true),
        );
        let authoritative = refit.converged && refit.uncertainty_qualified == Some(true);
        structures.push(StructureRefit {
            label: record.label.clone(),
            structure,
            roles,
            coefficient_ids,
            recycled_coefficients: start,
            recycled_objective,
            frozen_objective_at_start: frozen_at_start,
            frozen_fit,
            refit,
            authoritative,
            package,
        });
    }
    let mut ranked: Vec<&StructureRefit> = structures
        .iter()
        .filter(|s| s.refit.converged && s.refit.objective.is_some())
        .collect();
    ranked.sort_by(|a, b| {
        a.refit
            .objective
            .unwrap()
            .total_cmp(&b.refit.objective.unwrap())
    });
    let refit_ranking = ranked.iter().map(|s| s.label.clone()).collect();
    let selection_reversed = structures
        .iter()
        .find(|s| s.roles.iter().any(|r| r == "selected"))
        .is_some_and(|selected| {
            let size = selected.coefficient_ids.len();
            structures.iter().any(|other| {
                other.coefficient_ids.len() <= size
                    && other.label != selected.label
                    && matches!(
                        (other.refit.objective, selected.refit.objective),
                        (Some(a), Some(b)) if a < b
                    )
            })
        });
    Ok(RefitReport {
        schema_version: POSTRE_REFIT_SCHEMA.into(),
        maturity: crate::MATURITY.into(),
        bank_digest: report.bank_digest.clone(),
        base_objective: inputs.fit.objective,
        structures,
        refit_ranking,
        selection_reversed,
        note: "Each objective is reported under its own name: LaplaceContinuous for the refit \
               (Omega, Sigma and the population parameters free), FrozenNuisanceLaplaceContinuous \
               for the frozen fit, SurfaceRecycledLaplaceContinuous for the recycled start. The \
               recycled fit is never the authoritative final fit, and no refit carries a \
               post-selection p-value."
            .into(),
    })
}

/// The held ids of a frozen-nuisance fit (exposed for the tests).
pub fn frozen_held_ids(
    fit: &FitResult,
    bank: &SurfaceBank,
    coefficients: &[String],
) -> Vec<SemanticId> {
    frozen_request(fit, bank, coefficients)
        .held
        .into_iter()
        .filter_map(|t| match t {
            HeldTarget::Parameter { id } => Some(id),
            _ => None,
        })
        .collect()
}
