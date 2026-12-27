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
//! The selection's ties (`near_equivalent`: the other adequate structures of the selected size) are
//! refitted up to a declared number (`RefitRequest`, default 8), those that could reverse the
//! selection first, each group by mean projection loss; how many there were and how many were
//! refitted is reported.
//!
//! Under a missing-covariate rule (`crate::missing`) the exact paths read what the recycled
//! objective reads. Under `reference` the population is refitted with the imputed values written
//! in. Under `marginalize`, a structure that reads a covariate some subjects lack is evaluated
//! exactly per node: `FrozenNuisanceLaplaceContinuous` at its start sums each complete subject's
//! term and, for each lacking subject, `-ln sum_q w_q exp(-nll_iq)` over its nodes, each node
//! evaluated with the subject's covariates set to the node's values. Its full refit is MANTRA's
//! FREM model of the structure's covariates, fitted under `LaplaceContinuous` (the joint
//! likelihood of the outcomes and the observed covariates, reported as
//! [`crate::FREM_JOINT_OBJECTIVE`], never compared with a candidate's objective). The
//! frozen-nuisance fit of such a structure needs that marginal inside a fit, which no fitter
//! evaluates, so it is a named failure.
//!
//! The recycled fit is never the authoritative final fit; only a converged refit with a
//! qualified uncertainty report is one, and every objective is reported under its own name.

use std::collections::BTreeSet;

use mantra_data::SegmentedPopulation;
use mantra_fit::any_fit::{
    fit_any, record_uncertainty_for, AnyFitResult, AnyUncertaintyRequest, LatentStructureSettings,
};
use mantra_fit::uncertainty::ParameterUncertaintyRequest;
use mantra_fit::{FitConfig, OptimizerKind};
use mantra_model::held::{HeldParameterRequest, HeldTarget};
use mantra_model::{ModelPackage, RuntimePolicy, SemanticId};
use mantra_types::Result;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::bank::SurfaceBank;
use crate::base_fit::BaseFit;
use crate::objective::{frozen_nuisance, structure_package, Recycled};
use crate::select::SelectionReport;
use crate::surface::{tuned_surfaces, Support, SurfaceRequest};

pub const POSTRE_REFIT_SCHEMA: &str = "mantra.postre-refit/v1alpha1";

/// The most near-equivalent structures a refit fits unless the request says otherwise.
pub const DEFAULT_MAX_NEAR_EQUIVALENT_REFITS: usize = 8;

/// Which structures `mantra postre refit` fits beyond the selected, best predictive and full
/// reference ones.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RefitRequest {
    /// At most this many near-equivalent structures: first those with no more coefficients than
    /// the selected one (the ones that can reverse it), then the rest, each by mean projection
    /// loss (ties by visiting order).
    #[serde(default = "default_max_near_equivalent")]
    pub max_near_equivalent: usize,
}

fn default_max_near_equivalent() -> usize {
    DEFAULT_MAX_NEAR_EQUIVALENT_REFITS
}

impl Default for RefitRequest {
    fn default() -> Self {
        Self {
            max_near_equivalent: DEFAULT_MAX_NEAR_EQUIVALENT_REFITS,
        }
    }
}

/// The near-equivalent structures the selection found and the ones refitted.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NearEquivalentRefits {
    /// The selection's near-equivalent structures that hold no other role.
    pub found: usize,
    /// How many of them were refitted.
    pub refitted: usize,
    /// How many of them have no more coefficients than the selected structure, so could reverse
    /// the selection, and how many of those were not refitted: `selection_reversed` is judged
    /// only against the refitted ones.
    #[serde(default)]
    pub could_reverse: usize,
    #[serde(default)]
    pub could_reverse_not_refitted: usize,
    pub max_near_equivalent: usize,
}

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
    /// Subjects whose term this structure averages over quadrature nodes (a marginalizing
    /// missing rule); its refit is then FREM's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub marginalized_subjects: Option<usize>,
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
    /// structures with no more coefficients (only those refitted: see `near_equivalent`).
    pub selection_reversed: bool,
    #[serde(default)]
    pub near_equivalent: NearEquivalentRefits,
    /// The dictionary's missing-covariate rule and what it did, where it did anything.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<crate::missing::MissingRecord>,
    pub note: String,
}

/// The population with each imputed covariate written in for the subjects that lack it.
fn imputed_population(
    inputs: &RefitInputs<'_>,
    dictionary: &crate::candidates::Dictionary,
    record: &crate::missing::MissingRecord,
) -> Result<SegmentedPopulation> {
    let mut fills: std::collections::BTreeMap<
        String,
        std::collections::BTreeMap<String, mantra_data::SeriesValue>,
    > = std::collections::BTreeMap::new();
    for imputed in &record.imputed {
        for group in dictionary
            .groups
            .iter()
            .filter(|g| g.covariate == imputed.covariate)
        {
            for &i in &group.missing {
                fills
                    .entry(inputs.bank.subjects[i].clone())
                    .or_default()
                    .insert(imputed.covariate.clone(), imputed.value.clone());
            }
        }
    }
    crate::missing::filled_population(inputs.population, &fills, None)
}

/// `FrozenNuisanceLaplaceContinuous` of a structure that averages `marginalized` subjects over
/// their nodes: the complete subjects' terms from one evaluation, and each lacking subject's
/// `-ln sum_q w_q exp(-nll_iq)`, node `q` evaluated alone with the subject's covariates set to its
/// values. `None` where any term failed.
fn frozen_nuisance_marginal(
    inputs: &RefitInputs<'_>,
    dictionary: &crate::candidates::Dictionary,
    structure: &[usize],
    beta: &[f64],
    marginalized: &[usize],
) -> Result<Option<f64>> {
    use std::collections::{BTreeMap, BTreeSet};
    let names: BTreeSet<String> = marginalized
        .iter()
        .map(|&i| inputs.bank.subjects[i].clone())
        .collect();
    let complete: BTreeSet<String> = inputs
        .population
        .subjects
        .iter()
        .map(|s| s.subject.0.clone())
        .filter(|id| !names.contains(id))
        .collect();
    let covariates: BTreeSet<String> = dictionary
        .groups
        .iter()
        .map(|g| g.covariate.clone())
        .collect();
    let forbid = |mut population: SegmentedPopulation| {
        for declaration in &mut population.declarations.covariates {
            if covariates.contains(&declaration.id) {
                declaration.missingness = mantra_data::MissingnessDeclaration::Forbidden;
            }
        }
        population
    };
    let mut total = 0.0;
    if !complete.is_empty() {
        let population = forbid(crate::missing::filled_population(
            inputs.population,
            &BTreeMap::new(),
            Some(&complete),
        )?);
        let (objective, _) = frozen_nuisance(
            inputs.package,
            inputs.fit,
            &population,
            inputs.policy,
            dictionary,
            structure,
            beta,
        )?;
        let Some(objective) = objective else {
            return Ok(None);
        };
        total += objective;
    }
    for &i in marginalized {
        let name = inputs.bank.subjects[i].clone();
        let keep = BTreeSet::from([name.clone()]);
        let mut weights = Vec::new();
        let mut values = Vec::new();
        for node in &dictionary.nodes[&i] {
            let fills = BTreeMap::from([(name.clone(), node.values.clone())]);
            let population = forbid(crate::missing::filled_population(
                inputs.population,
                &fills,
                Some(&keep),
            )?);
            let (objective, _) = frozen_nuisance(
                inputs.package,
                inputs.fit,
                &population,
                inputs.policy,
                dictionary,
                structure,
                beta,
            )?;
            let Some(objective) = objective else {
                return Ok(None);
            };
            weights.push(node.weight);
            values.push(objective);
        }
        total += crate::missing::marginal_value(&weights, &values).0;
    }
    Ok(Some(total))
}

/// MANTRA's FREM model of a structure's covariates over the base fit: each continuous covariate
/// on its covariate model's scale about its forms' reference, each categorical one about its
/// contrasts' reference level, every response effect a target.
fn frem_package(
    inputs: &RefitInputs<'_>,
    dictionary: &crate::candidates::Dictionary,
    structure: &[usize],
) -> Result<(ModelPackage, Option<HeldParameterRequest>)> {
    use mantra_authoring::CovariateTerm;
    let model = dictionary
        .missing
        .as_ref()
        .and_then(|record| record.model.as_ref());
    let mut continuous: Vec<serde_json::Value> = Vec::new();
    let mut categorical: Vec<serde_json::Value> = Vec::new();
    let mut seen = BTreeSet::new();
    for (g, &level) in structure.iter().enumerate() {
        if level == 0 {
            continue;
        }
        let group = &dictionary.groups[g];
        if !seen.insert(group.covariate.clone()) {
            continue;
        }
        match group.forms[level - 1].covariate_term()? {
            CovariateTerm::TreatmentContrasts {
                reference_level, ..
            } => categorical.push(serde_json::json!({
                "covariate": group.covariate,
                "reference": reference_level,
            })),
            CovariateTerm::Linear { reference, .. }
            | CovariateTerm::FractionalPolynomial { reference, .. }
            | CovariateTerm::RestrictedCubicSpline { reference, .. } => {
                let log = model.is_some_and(|m| {
                    m.continuous
                        .iter()
                        .position(|c| *c == group.covariate)
                        .is_some_and(|k| m.transforms[k] == crate::missing::CovariateTransform::Log)
                });
                continuous.push(serde_json::json!({
                    "covariate": group.covariate,
                    "transform": {"kind": if log { "log" } else { "identity" }, "reference": reference},
                }));
            }
        }
    }
    let request: mantra_frem::FremConstructionRequest = serde_json::from_value(serde_json::json!({
        "schema_version": mantra_frem::request::FREM_CONSTRUCTION_REQUEST_SCHEMA,
        "covariates": continuous,
        "categorical": categorical,
    }))
    .map_err(|e| mantra_types::MantraError::Serialization(e.to_string()))?;
    let mut fitted = inputs.package.clone();
    fitted.scientific_model = inputs.fit.model().clone();
    let bytes = serde_json::to_vec(&fitted)
        .map_err(|e| mantra_types::MantraError::Serialization(e.to_string()))?;
    let construction = mantra_frem::construct(&bytes, inputs.population, &request)?;
    let package = mantra_model::load_model_package(&construction.package)?.package;
    Ok((package, construction.held_request))
}

/// `package` with estimated mixing weights declared fixed where they are: nuisance the frozen fit
/// holds, and no held-parameter target names them.
fn frozen_package(package: &ModelPackage) -> ModelPackage {
    use mantra_model::MixtureWeights;
    let mut package = package.clone();
    if let Some(mixture) = &mut package.scientific_model.population_mixture {
        mixture.weights = MixtureWeights::Fixed {
            values: mixture.weights.values().to_vec(),
        };
    }
    package
}

/// Every random-effect block, residual parameter and non-axis fixed effect, held.
fn frozen_request(
    fit: BaseFit<'_>,
    bank: &SurfaceBank,
    coefficients: &[String],
) -> HeldParameterRequest {
    // A mixture axis locates one individual parameter through a parameter of every class.
    let axes: BTreeSet<&str> = bank
        .axes
        .iter()
        .flat_map(|a| std::iter::once(&a.population).chain(&a.moves_with))
        .map(String::as_str)
        .collect();
    let mut held: Vec<HeldTarget> = fit.held().map(|h| h.held.clone()).unwrap_or_default();
    for parameter in &fit.model().parameters {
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
    for block in &fit.model().random_effects {
        held.push(HeldTarget::RandomEffectGroup {
            block: block.id.clone(),
            effects: block.effects.clone(),
        });
    }
    HeldParameterRequest::new(held)
}

fn summarize(
    objective_name: &str,
    fit: std::result::Result<AnyFitResult, String>,
    coefficients: &[String],
    qualified: Option<bool>,
) -> FitSummary {
    match fit {
        Ok(fit) => {
            let value = |id: &str| {
                fit.model()
                    .parameters
                    .iter()
                    .find(|p| p.id.0 == id)
                    .map(|p| p.value)
                    .unwrap_or(f64::NAN)
            };
            let mut nuisance: Vec<(String, f64)> = fit
                .model()
                .parameters
                .iter()
                .filter(|p| matches!(p.role, mantra_model::ParameterRole::Residual))
                .map(|p| (p.id.0.clone(), p.value))
                .collect();
            for block in &fit.model().random_effects {
                for (k, effect) in block.effects.iter().enumerate() {
                    if let Some(row) = block.covariance.get(k) {
                        nuisance.push((format!("omega({})", effect.0), row[k]));
                    }
                }
            }
            FitSummary {
                objective_name: objective_name.into(),
                objective: Some(fit.objective()),
                converged: fit.converged(),
                uncertainty_qualified: qualified.map(|_| fit.uncertainty_qualified()),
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
    pub fit: BaseFit<'a>,
    pub population: &'a SegmentedPopulation,
    pub policy: &'a RuntimePolicy,
    pub bank: &'a SurfaceBank,
    pub selection: &'a SelectionReport,
    pub surface: &'a SurfaceRequest,
    pub refit: &'a RefitRequest,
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
    let mut near: Vec<usize> = selection
        .near_equivalent
        .iter()
        .copied()
        .filter(|&k| {
            Some(k) != selection.selected
                && Some(k) != selection.best_predictive
                && k != selection.full_reference
        })
        .collect();
    let found = near.len();
    // Those that could reverse the selection (no more coefficients than the selected structure)
    // first, then the rest, each by mean projection loss.
    let selected_size = selection
        .selected
        .map(|k| selection.structures[k].coefficients);
    let key = |k: usize| {
        let record = &selection.structures[k];
        let could_reverse = selected_size.is_some_and(|n| record.coefficients <= n);
        (!could_reverse, record.mean_loss.unwrap_or(f64::INFINITY))
    };
    near.sort_by(|&a, &b| {
        let (ra, la) = key(a);
        let (rb, lb) = key(b);
        ra.cmp(&rb).then(la.total_cmp(&lb)).then(a.cmp(&b))
    });
    let could_reverse = near.iter().filter(|&&k| !key(k).0).count();
    near.truncate(inputs.refit.max_near_equivalent);
    let refitted_could_reverse = near.iter().filter(|&&k| !key(k).0).count();
    let near_equivalent = NearEquivalentRefits {
        found,
        refitted: near.len(),
        could_reverse,
        could_reverse_not_refitted: could_reverse - refitted_could_reverse,
        max_near_equivalent: inputs.refit.max_near_equivalent,
    };
    near.sort_unstable();
    for k in near {
        add(k, "near_equivalent");
    }
    // A selected, best-predictive or full-reference structure that is also near-equivalent keeps
    // that role too.
    for &k in &selection.near_equivalent {
        if let Some((_, roles)) = chosen.iter_mut().find(|(i, _)| *i == k) {
            if !roles.iter().any(|r| r == "near_equivalent") {
                roles.push("near_equivalent".into());
            }
        }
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
    // Under `reference`, the exact paths read the population with the imputed values written in.
    let imputed_population = match &dictionary.missing {
        Some(record) if !record.imputed.is_empty() => {
            Some(imputed_population(inputs, dictionary, record)?)
        }
        _ => None,
    };
    let population = imputed_population.as_ref().unwrap_or(inputs.population);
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
        let marginalized: Vec<usize> = (0..inputs.bank.subjects.len())
            .filter(|&i| dictionary.nodes_for(&columns, i).len() > 1)
            .collect();
        let frozen_at_start = if marginalized.is_empty() {
            frozen_nuisance(
                inputs.package,
                inputs.fit,
                population,
                inputs.policy,
                dictionary,
                &structure,
                &start,
            )
            .ok()
            .and_then(|(objective, _)| objective)
        } else {
            frozen_nuisance_marginal(inputs, dictionary, &structure, &start, &marginalized)
                .ok()
                .flatten()
        };
        let package = structure_package(
            inputs.package,
            inputs.fit.model(),
            dictionary,
            &structure,
            &start,
        )?;
        let fit_one = |package: &ModelPackage,
                       held: Option<&HeldParameterRequest>,
                       population: &SegmentedPopulation,
                       with_uncertainty: bool| {
            let plan = mantra_fit::uncertainty::compile_with_held(package, held, population)
                .map_err(|e| e.to_string())?;
            // By `rtr` under the defaults of the plan's latent structure.
            let mut fit = fit_any(
                OptimizerKind::Rtr,
                &plan,
                population,
                inputs.policy,
                &FitConfig::default(),
                &LatentStructureSettings::default(),
            )
            .map_err(|e| e.to_string())?;
            if with_uncertainty {
                let request = match &fit {
                    AnyFitResult::Occasion(_) => {
                        AnyUncertaintyRequest::Occasion(Default::default())
                    }
                    _ => AnyUncertaintyRequest::SingleLevel(ParameterUncertaintyRequest::default()),
                };
                let _ =
                    record_uncertainty_for(package, &mut fit, population, inputs.policy, &request);
            }
            Ok::<_, String>(fit)
        };
        let frozen_held = frozen_request(inputs.fit, inputs.bank, &coefficient_ids);
        let (frozen_fit, refit) = if marginalized.is_empty() {
            (
                summarize(
                    crate::FROZEN_NUISANCE_OBJECTIVE,
                    fit_one(
                        &frozen_package(&package),
                        Some(&frozen_held),
                        population,
                        false,
                    ),
                    &coefficient_ids,
                    None,
                ),
                summarize(
                    mantra_model::quadrature::LAPLACE_CONTINUOUS_NAME,
                    fit_one(&package, inputs.fit.held(), population, true),
                    &coefficient_ids,
                    Some(true),
                ),
            )
        } else {
            let frozen_fit = FitSummary {
                objective_name: crate::FROZEN_NUISANCE_OBJECTIVE.into(),
                objective: None,
                converged: false,
                uncertainty_qualified: None,
                coefficients: Vec::new(),
                nuisance: Vec::new(),
                failure: Some(format!(
                    "marginalized_frozen_fit_unavailable: {} subject(s) are averaged over \
                     quadrature nodes, and no fitter evaluates that marginal inside a fit; \
                     `frozen_objective_at_start` is the exact marginal at the recycled start",
                    marginalized.len()
                )),
            };
            let refit = match frem_package(inputs, dictionary, &structure) {
                Ok((frem, held)) => summarize(
                    crate::FREM_JOINT_OBJECTIVE,
                    fit_one(&frem, held.as_ref(), inputs.population, true),
                    &[],
                    Some(true),
                ),
                Err(error) => FitSummary {
                    objective_name: crate::FREM_JOINT_OBJECTIVE.into(),
                    objective: None,
                    converged: false,
                    uncertainty_qualified: None,
                    coefficients: Vec::new(),
                    nuisance: Vec::new(),
                    failure: Some(format!("the FREM construction was refused: {error}")),
                },
            };
            (frozen_fit, refit)
        };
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
            marginalized_subjects: (!marginalized.is_empty()).then_some(marginalized.len()),
        });
    }
    // A FREM refit's objective includes the covariates' own likelihood: it is never ranked against
    // a candidate's.
    let laplace = |s: &StructureRefit| {
        s.refit.objective_name == mantra_model::quadrature::LAPLACE_CONTINUOUS_NAME
    };
    let mut ranked: Vec<&StructureRefit> = structures
        .iter()
        .filter(|s| laplace(s) && s.refit.converged && s.refit.objective.is_some())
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
            laplace(selected)
                && structures.iter().any(|other| {
                    laplace(other)
                        && other.coefficient_ids.len() <= size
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
        base_objective: inputs.fit.objective(),
        structures,
        refit_ranking,
        selection_reversed,
        near_equivalent,
        missing: dictionary.missing.clone(),
        note: "Each objective is reported under its own name: LaplaceContinuous for the refit \
               (Omega, Sigma and the population parameters free), FrozenNuisanceLaplaceContinuous \
               for the frozen fit, SurfaceRecycledLaplaceContinuous for the recycled start. The \
               recycled fit is never the authoritative final fit, and no refit carries a \
               post-selection p-value."
            .into(),
    })
}

/// The held ids of a frozen-nuisance fit (exposed for the tests).
pub fn frozen_held_ids<'a>(
    fit: impl Into<BaseFit<'a>>,
    bank: &SurfaceBank,
    coefficients: &[String],
) -> Vec<SemanticId> {
    frozen_request(fit.into(), bank, coefficients)
        .held
        .into_iter()
        .filter_map(|t| match t {
            HeldTarget::Parameter { id } => Some(id),
            _ => None,
        })
        .collect()
}
