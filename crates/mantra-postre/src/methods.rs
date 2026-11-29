//! Classical selection methods on the bank (`docs/postre.md` section 7, "Other methods on the
//! bank"): what PostRe is for is that a selection method needs no model refit, since every
//! candidate's objective is the recycled one. Two are built beside the projection:
//!
//! - **recycled stepwise** (`mantra postre stepwise`, `mantra.postre-stepwise/v1alpha1`): forward
//!   addition then backward elimination by the change in `2 x SurfaceRecycledLaplaceContinuous`
//!   at declared chi-square thresholds (forward at 0.05, backward at 0.01: 3.84 and 6.63 for one
//!   degree of freedom, the direct SCM's), each structure's coefficients fitted on the surfaces by
//!   `rtr_core` with no prior;
//! - **recycled group LASSO** (`mantra postre lasso`, `mantra.postre-lasso/v1alpha1`): the path of
//!   `SurfaceRecycledLaplaceContinuous(beta) + lambda sum_g sqrt(p_g) ||u_g beta_g||` over a
//!   declared grid, by proximal Newton with block coordinate descent, `u` each column's standard
//!   deviation by default, a forced group unpenalized; `lambda` chosen by subject-fold
//!   cross-validation of the held-out recycled score, by its minimum or the largest `lambda`
//!   within the paired-difference standard error of it.
//!
//! Neither change in the recycled objective is a likelihood-ratio test of the exact likelihood,
//! and no selected structure carries a post-selection p-value; Omega and Sigma are held at the base
//! fit, as in every recycled objective. A structure whose fit leaves support, or does not reach a
//! stationary point, is a named failure and is never chosen. Candidates are fitted through
//! `mantra_exec::map_outer` and read in canonical order, folds likewise, so every report is the
//! same at every thread count.

use mantra_data::SegmentedPopulation;
use mantra_fit::rtr_core::{
    minimize_on_manifold, ManifoldObjective, MetricFrame, ObjectiveEvaluation, RtrCoreConfig,
};
use mantra_manifolds::{ManifoldFactor, ProductManifold, ProductPoint};
use mantra_model::ScientificModel;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::bank::SurfaceBank;
use crate::candidates::{dictionary, Column, Dictionary, Structure};
use crate::objective::Recycled;
use crate::reference::CoefficientScale;
use crate::request::PostreRequest;
use crate::select::subject_folds;
use crate::surface::{tuned_surfaces, Support, SurfaceRequest, Surfaces};
use crate::{MATURITY, SURFACE_RECYCLED_OBJECTIVE};

pub const POSTRE_STEPWISE_SCHEMA: &str = "mantra.postre-stepwise/v1alpha1";
pub const POSTRE_LASSO_SCHEMA: &str = "mantra.postre-lasso/v1alpha1";

/// A fit's remaining predicted decrease, `g' H^-1 g / 2` in nats, at or below which a stop the
/// trust region named otherwise (its radius collapsed on the surfaces' rounding) is a stationary
/// point.
pub const NEWTON_DECREMENT_TOLERANCE: f64 = 1e-6;

const NOTE: &str = "Each change is in 2 x SurfaceRecycledLaplaceContinuous, with Omega and Sigma \
                    held at the base fit: it is not a likelihood-ratio test of the exact \
                    likelihood, and no selected structure carries a post-selection p-value.";

// ---------------------------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------------------------

/// Recycled stepwise selection (`mantra postre stepwise`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StepwiseRequest {
    /// A group is added where the decrease is above the chi-square quantile at `1 - alpha` on
    /// the degrees of freedom it adds.
    #[serde(default = "default_forward_alpha")]
    pub forward_alpha: f64,
    /// A group is removed where the increase is below the chi-square quantile at `1 - alpha`.
    #[serde(default = "default_backward_alpha")]
    pub backward_alpha: f64,
    /// The trust region's iteration budget per structure fit.
    #[serde(default = "default_fit_iterations")]
    pub max_iterations: usize,
}

fn default_forward_alpha() -> f64 {
    0.05
}

fn default_backward_alpha() -> f64 {
    0.01
}

fn default_fit_iterations() -> usize {
    200
}

impl StepwiseRequest {
    pub fn validate(&self) -> Result<()> {
        for (name, alpha) in [
            ("forward_alpha", self.forward_alpha),
            ("backward_alpha", self.backward_alpha),
        ] {
            if !(alpha > 0.0 && alpha < 1.0) {
                return Err(MantraError::Validation(format!(
                    "a stepwise {name} lies in (0, 1), not {alpha}"
                )));
            }
        }
        if self.max_iterations == 0 {
            return Err(MantraError::Validation(
                "a stepwise fit needs at least one iteration".into(),
            ));
        }
        Ok(())
    }
}

/// How the LASSO's penalty is chosen from its cross-validated scores.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LambdaRule {
    /// The penalty with the lowest held-out score.
    Min,
    /// The largest penalty whose held-out score is within the standard error of its paired,
    /// subject-by-subject difference from the lowest.
    #[default]
    OneSe,
}

/// Recycled group LASSO (`mantra postre lasso`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LassoRequest {
    /// Penalties on the grid, from the smallest that keeps every penalized group out down to
    /// `min_ratio` of it, equally spaced in their logarithm.
    #[serde(default = "default_lambdas")]
    pub lambdas: usize,
    #[serde(default = "default_min_ratio")]
    pub min_ratio: f64,
    #[serde(default = "default_folds")]
    pub folds: usize,
    pub fold_seed: u64,
    #[serde(default)]
    pub rule: LambdaRule,
    /// The unit each coefficient is penalized in (default: its column's standard deviation).
    #[serde(default = "default_lasso_scale")]
    pub coefficient_scale: CoefficientScale,
    /// Proximal Newton iterations per penalty.
    #[serde(default = "default_lasso_iterations")]
    pub max_iterations: usize,
}

fn default_lambdas() -> usize {
    30
}

fn default_min_ratio() -> f64 {
    1e-3
}

fn default_folds() -> usize {
    5
}

fn default_lasso_scale() -> CoefficientScale {
    CoefficientScale::PerColumnSd
}

fn default_lasso_iterations() -> usize {
    100
}

impl LassoRequest {
    pub fn validate(&self) -> Result<()> {
        if self.lambdas < 2 {
            return Err(MantraError::Validation(
                "a LASSO path has at least two penalties".into(),
            ));
        }
        if !(self.min_ratio > 0.0 && self.min_ratio < 1.0) {
            return Err(MantraError::Validation(format!(
                "a LASSO path's min_ratio lies in (0, 1), not {}",
                self.min_ratio
            )));
        }
        if self.folds < 2 {
            return Err(MantraError::Validation(
                "a LASSO's cross-validation needs at least two folds".into(),
            ));
        }
        if self.max_iterations == 0 {
            return Err(MantraError::Validation(
                "a LASSO fit needs at least one iteration".into(),
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// What both methods read
// ---------------------------------------------------------------------------------------------

/// The dictionary, surfaces and support of a checked bank.
pub struct Prepared {
    pub digest: String,
    pub dictionary: Dictionary,
    pub surfaces: Surfaces,
    pub support: Support,
    pub anchor: Vec<f64>,
    pub surface_request: SurfaceRequest,
    pub order: mantra_types::ReductionOrder,
}

/// Checks the bank's digest and builds the dictionary, the surfaces and their support.
pub fn prepare(
    bank: &SurfaceBank,
    model: &ScientificModel,
    population: &SegmentedPopulation,
    request: &PostreRequest,
    command: &str,
    order: mantra_types::ReductionOrder,
    threads: Option<usize>,
) -> Result<Prepared> {
    request.validate()?;
    let candidates = request.candidates.as_ref().ok_or_else(|| {
        MantraError::Validation(format!(
            "`mantra postre {command}` needs the request's `candidates` section"
        ))
    })?;
    let surface_request: SurfaceRequest = match &request.surface {
        Some(surface) => surface.clone(),
        None => serde_json::from_value(serde_json::json!({}))
            .map_err(|e| MantraError::Serialization(e.to_string()))?,
    };
    let digest = bank
        .digest
        .clone()
        .ok_or_else(|| MantraError::Validation("the bank has no digest".into()))?;
    if digest != crate::bank::bank_digest(bank)? {
        return Err(MantraError::Validation(
            "the bank's digest does not match its content (`mantra postre check`)".into(),
        ));
    }
    let dictionary = dictionary(bank, model, population, candidates)?;
    if dictionary.groups.is_empty() {
        return Err(MantraError::Validation(format!(
            "no candidate group joined the dictionary: {:?}",
            dictionary.refused
        )));
    }
    let surfaces = tuned_surfaces(
        bank,
        surface_request.primary,
        &surface_request,
        None,
        threads,
    )?;
    let support = Support::of(bank, &surfaces, &surface_request.support)?;
    let anchor = bank.axes.iter().map(|axis| axis.base).collect();
    Ok(Prepared {
        digest,
        dictionary,
        surfaces,
        support,
        anchor,
        surface_request,
        order,
    })
}

/// One structure's coefficients fitted on the recycled objective, with no prior.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecycledFit {
    pub coefficients: Vec<f64>,
    /// `SurfaceRecycledLaplaceContinuous` at the coefficients.
    pub value: f64,
    /// The trust region's stop, and the Newton decrement where it named another stop than
    /// convergence.
    pub stop: String,
}

struct Plain<'a, 'b> {
    recycled: &'a Recycled<'b>,
}

impl ManifoldObjective for Plain<'_, '_> {
    fn evaluate(&mut self, beta: &[f64]) -> Result<ObjectiveEvaluation> {
        Ok(match self.recycled.evaluate(beta) {
            Ok(e) => ObjectiveEvaluation {
                value: Some(e.value),
                feasible: true,
                gradient: e.gradient,
                hessian: Some(e.hessian.clone()),
                metric: Some(e.hessian),
                note: None,
            },
            Err(exit) => ObjectiveEvaluation {
                value: None,
                feasible: false,
                gradient: Vec::new(),
                hessian: None,
                metric: None,
                note: Some(format!(
                    "leaves support: {} subject(s) need augmentation, {} a refit",
                    exit.augmentation_required, exit.refit_required
                )),
            },
        })
    }
}

/// `g' H^-1 g / 2`, or `None` where `H` is not positive definite.
pub(crate) fn newton_decrement(gradient: &[f64], hessian: &[Vec<f64>]) -> Option<f64> {
    let lower = mantra_model::cholesky(hessian).ok()?;
    let step = mantra_engine::solve_cholesky(&lower, gradient).ok()?;
    Some(0.5 * gradient.iter().zip(&step).map(|(g, s)| g * s).sum::<f64>())
}

/// Fits a structure's coefficients from `start`; an error names why there is no fit.
pub fn fit_structure(
    recycled: &Recycled<'_>,
    start: &[f64],
    max_iterations: usize,
) -> std::result::Result<RecycledFit, String> {
    let p = recycled.dimension();
    if p == 0 {
        return match recycled.evaluate(&[]) {
            Ok(e) => Ok(RecycledFit {
                coefficients: Vec::new(),
                value: e.value,
                stop: "no coefficient".into(),
            }),
            Err(exit) => Err(format!(
                "the anchor leaves support ({} subject(s) need augmentation, {} a refit)",
                exit.augmentation_required, exit.refit_required
            )),
        };
    }
    let manifold = ProductManifold::new(vec![ManifoldFactor::Real { dimension: p }]);
    let defaults = mantra_fit::FitConfig::default();
    let config = RtrCoreConfig {
        max_iterations,
        gradient_tolerance: defaults.gradient_tolerance,
        objective_tolerance: defaults.objective_tolerance,
        metric_frame: MetricFrame::Chart,
        ..RtrCoreConfig::default()
    };
    let mut objective = Plain { recycled };
    let result = ProductPoint::from_coordinates(&manifold, start)
        .and_then(|point| minimize_on_manifold(&manifold, &mut objective, &point, &config))
        .map_err(|error| error.to_string())?;
    let at = recycled
        .evaluate(&result.natural)
        .map_err(|_| "the fit ended outside support".to_string())?;
    let stop = if result.converged {
        format!("{:?}", result.reason)
    } else {
        match newton_decrement(&at.gradient, &at.hessian) {
            Some(decrement) if decrement <= NEWTON_DECREMENT_TOLERANCE => {
                format!("{:?}, Newton decrement {decrement:.1e}", result.reason)
            }
            Some(decrement) => {
                return Err(format!(
                    "not stationary: {:?} with a Newton decrement of {decrement:.3e} nats",
                    result.reason
                ))
            }
            None => {
                return Err(format!(
                    "not stationary: {:?} where the Hessian is not positive definite",
                    result.reason
                ))
            }
        }
    };
    Ok(RecycledFit {
        coefficients: result.natural,
        value: at.value,
        stop,
    })
}

/// `beta` of `from`'s columns carried to `to`'s, a new column at zero.
fn carry(dictionary: &Dictionary, from: &[usize], beta: &[f64], to: &[usize]) -> Vec<f64> {
    let old = dictionary.columns(from);
    dictionary
        .columns(to)
        .iter()
        .map(|c| {
            old.iter()
                .position(|o| (o.group, o.form, o.function) == (c.group, c.form, c.function))
                .map_or(0.0, |k| beta[k])
        })
        .collect()
}

fn present_groups(dictionary: &Dictionary, structure: &[usize]) -> Vec<String> {
    dictionary
        .groups
        .iter()
        .zip(structure)
        .filter(|(_, &level)| level > 0)
        .map(|(group, _)| group.id.clone())
        .collect()
}

fn coefficient_labels(dictionary: &Dictionary, columns: &[Column]) -> Vec<String> {
    columns
        .iter()
        .map(|c| {
            let group = &dictionary.groups[c.group];
            format!(
                "{}:{}",
                group.id, group.forms[c.form].coefficients[c.function]
            )
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Recycled stepwise
// ---------------------------------------------------------------------------------------------

/// One structure a step tried.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StepwiseCandidate {
    /// The group added or removed, with its form (`CL_i~WT:linear`).
    pub change: String,
    pub structure: String,
    /// The decrease (forward) or increase (backward) in `2 x` the recycled objective.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_ofv: Option<f64>,
    pub df: usize,
    pub threshold: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

/// One step: the structure it started from, everything it tried and what it chose.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StepwiseStep {
    /// `forward` or `backward`.
    pub phase: String,
    pub from: String,
    pub candidates: Vec<StepwiseCandidate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chosen: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StepwiseReport {
    pub schema_version: String,
    pub maturity: String,
    pub bank_digest: String,
    pub objective: String,
    pub request: StepwiseRequest,
    pub steps: Vec<StepwiseStep>,
    /// The structure the steps ended at; none where the starting structure has no fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_structure: Option<Structure>,
    pub selected_groups: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<RecycledFit>,
    pub coefficient_labels: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    /// Distinct structures fitted, and how many of them have no fit.
    pub fits: usize,
    pub failed_fits: usize,
    /// The dictionary the steps searched, its groups' operations included.
    pub dictionary: Dictionary,
    pub note: String,
}

/// Forward then backward selection on the recycled objective.
pub fn stepwise(
    prepared: &Prepared,
    request: &StepwiseRequest,
    threads: Option<usize>,
) -> Result<StepwiseReport> {
    request.validate()?;
    let dictionary = &prepared.dictionary;
    let mut cache: std::collections::BTreeMap<Structure, std::result::Result<RecycledFit, String>> =
        std::collections::BTreeMap::new();
    let recycled = |structure: &[usize]| {
        Recycled::new(
            dictionary,
            &prepared.surfaces,
            &prepared.support,
            &prepared.anchor,
            structure,
            prepared.order,
        )
    };
    // Fits the structures not yet fitted, each from `from`'s coefficients, in parallel.
    let fit_all = |from: &[usize],
                   beta: &[f64],
                   structures: &[Structure],
                   cache: &mut std::collections::BTreeMap<
        Structure,
        std::result::Result<RecycledFit, String>,
    >|
     -> Result<()> {
        let todo: Vec<&Structure> = structures
            .iter()
            .filter(|s| !cache.contains_key(*s))
            .collect();
        let fits =
            mantra_exec::map_outer(mantra_exec::Axis::Candidate, threads, todo.len(), |k| {
                let start = carry(dictionary, from, beta, todo[k]);
                fit_structure(&recycled(todo[k]), &start, request.max_iterations)
            })?;
        for (structure, fit) in todo.into_iter().zip(fits) {
            cache.insert(structure.clone(), fit);
        }
        Ok(())
    };
    let mut current = dictionary.forced_only();
    fit_all(&current, &[], &[current.clone()], &mut cache)?;
    let mut steps = Vec::new();
    let label = |structure: &[usize]| dictionary.label(structure);
    let change = |g: usize, level: usize| {
        format!(
            "{}:{}",
            dictionary.groups[g].id,
            dictionary.groups[g].forms[level - 1].label
        )
    };
    let width = |structure: &[usize]| dictionary.columns(structure).len();
    let failure = match &cache[&current] {
        Err(why) => Some(format!("the starting structure has no fit: {why}")),
        Ok(_) => None,
    };
    if failure.is_none() {
        // Forward.
        loop {
            let at = cache[&current]
                .clone()
                .expect("the current structure has a fit");
            let mut tried = Vec::new();
            for (g, group) in dictionary.groups.iter().enumerate() {
                if current[g] != 0 {
                    continue;
                }
                for level in 1..=group.forms.len() {
                    let mut next = current.clone();
                    next[g] = level;
                    if dictionary.admissible(&next) {
                        tried.push((g, level, next));
                    }
                }
            }
            if tried.is_empty() {
                break;
            }
            let structures: Vec<Structure> = tried.iter().map(|t| t.2.clone()).collect();
            fit_all(&current, &at.coefficients, &structures, &mut cache)?;
            let mut candidates = Vec::new();
            let mut best: Option<(f64, usize)> = None;
            for (k, (g, level, next)) in tried.iter().enumerate() {
                let df = width(next) - width(&current);
                let threshold =
                    mantra_model::chi_square::quantile(1.0 - request.forward_alpha, df)?;
                let (delta, failure) = match &cache[next] {
                    Ok(fit) => (Some(2.0 * (at.value - fit.value)), None),
                    Err(why) => (None, Some(why.clone())),
                };
                if let Some(delta) = delta {
                    if delta > threshold && best.is_none_or(|(b, _)| delta > b) {
                        best = Some((delta, k));
                    }
                }
                candidates.push(StepwiseCandidate {
                    change: change(*g, *level),
                    structure: label(next),
                    delta_ofv: delta,
                    df,
                    threshold,
                    failure,
                });
            }
            let chosen = best.map(|(_, k)| tried[k].clone());
            steps.push(StepwiseStep {
                phase: "forward".into(),
                from: label(&current),
                candidates,
                chosen: chosen.as_ref().map(|(g, level, _)| change(*g, *level)),
            });
            match chosen {
                Some((_, _, next)) => current = next,
                None => break,
            }
        }
        // Backward.
        loop {
            let at = cache[&current]
                .clone()
                .expect("the current structure has a fit");
            let tried: Vec<(usize, Structure)> = dictionary
                .groups
                .iter()
                .enumerate()
                .filter(|(g, group)| current[*g] != 0 && !group.forced)
                .map(|(g, _)| {
                    let mut next = current.clone();
                    next[g] = 0;
                    (g, next)
                })
                .collect();
            if tried.is_empty() {
                break;
            }
            let structures: Vec<Structure> = tried.iter().map(|t| t.1.clone()).collect();
            fit_all(&current, &at.coefficients, &structures, &mut cache)?;
            let mut candidates = Vec::new();
            let mut best: Option<(f64, usize)> = None;
            for (k, (g, next)) in tried.iter().enumerate() {
                let df = width(&current) - width(next);
                let threshold =
                    mantra_model::chi_square::quantile(1.0 - request.backward_alpha, df)?;
                let (delta, failure) = match &cache[next] {
                    Ok(fit) => (Some(2.0 * (fit.value - at.value)), None),
                    Err(why) => (None, Some(why.clone())),
                };
                if let Some(delta) = delta {
                    if delta < threshold && best.is_none_or(|(b, _)| delta < b) {
                        best = Some((delta, k));
                    }
                }
                candidates.push(StepwiseCandidate {
                    change: change(*g, current[*g]),
                    structure: label(next),
                    delta_ofv: delta,
                    df,
                    threshold,
                    failure,
                });
            }
            let chosen = best.map(|(_, k)| tried[k].clone());
            steps.push(StepwiseStep {
                phase: "backward".into(),
                from: label(&current),
                candidates,
                chosen: chosen.as_ref().map(|(g, _)| change(*g, current[*g])),
            });
            match chosen {
                Some((_, next)) => current = next,
                None => break,
            }
        }
    }
    let fits = cache.len();
    let failed_fits = cache.values().filter(|fit| fit.is_err()).count();
    let fit = failure
        .is_none()
        .then(|| cache[&current].clone().ok())
        .flatten();
    Ok(StepwiseReport {
        schema_version: POSTRE_STEPWISE_SCHEMA.into(),
        maturity: MATURITY.into(),
        bank_digest: prepared.digest.clone(),
        objective: SURFACE_RECYCLED_OBJECTIVE.into(),
        request: request.clone(),
        steps,
        selected: failure.is_none().then(|| label(&current)),
        selected_structure: failure.is_none().then(|| current.clone()),
        selected_groups: if failure.is_none() {
            present_groups(dictionary, &current)
        } else {
            Vec::new()
        },
        coefficient_labels: coefficient_labels(dictionary, &dictionary.columns(&current)),
        fit,
        failure,
        fits,
        failed_fits,
        dictionary: dictionary.clone(),
        note: NOTE.into(),
    })
}

// ---------------------------------------------------------------------------------------------
// Recycled group LASSO
// ---------------------------------------------------------------------------------------------

/// The penalized objective's solution at one penalty.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LassoPoint {
    pub lambda: f64,
    /// The coefficients of the full structure's columns (zero where a group is out).
    pub coefficients: Vec<f64>,
    pub active_groups: Vec<String>,
    /// `SurfaceRecycledLaplaceContinuous` and the penalty there.
    pub value: f64,
    pub penalty: f64,
    pub iterations: usize,
}

/// One penalty of the path: the solution on every subject, and its cross-validated score.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LassoPathEntry {
    pub lambda: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point: Option<LassoPoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    /// The held-out subjects' summed surface values under each fold's solution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out_score: Option<f64>,
    /// The standard error of the paired, subject-by-subject difference from the lowest score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out_difference_se: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub held_out_failures: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LassoReport {
    pub schema_version: String,
    pub maturity: String,
    pub bank_digest: String,
    pub objective: String,
    pub request: LassoRequest,
    pub coefficient_labels: Vec<String>,
    /// Each coefficient's unit `u_k`: the penalty reads `u_k beta_k`.
    pub units: Vec<f64>,
    /// The groups no penalty reaches (forced).
    pub unpenalized: Vec<String>,
    pub lambda_max: f64,
    pub path: Vec<LassoPathEntry>,
    pub folds: Vec<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_chosen: Option<f64>,
    pub selected_groups: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    pub note: String,
}

/// The penalty's layout over the full structure's columns, in standardized coordinates
/// `gamma = u beta`.
struct Penalty {
    /// Column indices per group (groups with no column are absent).
    blocks: Vec<Vec<usize>>,
    /// The dictionary group of each block.
    block_group: Vec<usize>,
    /// `sqrt(p_g)`, zero for a forced group.
    weights: Vec<f64>,
}

impl Penalty {
    fn new(dictionary: &Dictionary, columns: &[Column]) -> Self {
        let mut blocks: Vec<Vec<usize>> = Vec::new();
        let mut block_group = Vec::new();
        for (k, column) in columns.iter().enumerate() {
            match block_group.iter().position(|&g| g == column.group) {
                Some(b) => blocks[b].push(k),
                None => {
                    block_group.push(column.group);
                    blocks.push(vec![k]);
                }
            }
        }
        let weights = blocks
            .iter()
            .zip(&block_group)
            .map(|(block, &g)| {
                if dictionary.groups[g].forced {
                    0.0
                } else {
                    (block.len() as f64).sqrt()
                }
            })
            .collect();
        Self {
            blocks,
            block_group,
            weights,
        }
    }

    fn value(&self, lambda: f64, gamma: &[f64]) -> f64 {
        self.blocks
            .iter()
            .zip(&self.weights)
            .map(|(block, w)| lambda * w * norm(block.iter().map(|&k| gamma[k])))
            .sum()
    }
}

fn norm(values: impl Iterator<Item = f64>) -> f64 {
    values.map(|v| v * v).sum::<f64>().sqrt()
}

/// The Hessian made positive definite: eigenvalues below `1e-8` of the largest raised to it.
fn floored(hessian: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let system = mantra_model::eigen::symmetric_eigen(hessian)?;
    let largest = system.values.iter().copied().fold(0.0_f64, f64::max);
    let level = if largest > 0.0 { 1e-8 * largest } else { 1e-8 };
    let p = hessian.len();
    let mut out = vec![vec![0.0; p]; p];
    for (value, vector) in system.values.iter().zip(&system.vectors) {
        let value = value.max(level);
        for i in 0..p {
            for j in 0..p {
                out[i][j] += value * vector[i] * vector[j];
            }
        }
    }
    Ok(out)
}

/// The proximal Newton direction: `min_d g'd + d'Hd/2 + penalty(gamma + d)` by block coordinate
/// descent, every quantity in standardized coordinates.
fn newton_direction(
    gradient: &[f64],
    hessian: &[Vec<f64>],
    gamma: &[f64],
    penalty: &Penalty,
    lambda: f64,
) -> Vec<f64> {
    let p = gamma.len();
    let mut d = vec![0.0; p];
    for _cycle in 0..500 {
        let mut largest_change = 0.0_f64;
        for (block, &w) in penalty.blocks.iter().zip(&penalty.weights) {
            // The block's linear term with the other blocks' directions held.
            let r: Vec<f64> = block
                .iter()
                .map(|&a| {
                    gradient[a]
                        + (0..p)
                            .filter(|b| !block.contains(b))
                            .map(|b| hessian[a][b] * d[b])
                            .sum::<f64>()
                })
                .collect();
            let x_old: Vec<f64> = block.iter().map(|&a| gamma[a] + d[a]).collect();
            let x = if block.len() == 1 {
                let a = block[0];
                let h = hessian[a][a];
                let v = gamma[a] - r[0] / h;
                let t = lambda * w / h;
                vec![v.signum() * (v.abs() - t).max(0.0)]
            } else {
                // Proximal gradient on the block, step one over a bound on its largest
                // eigenvalue (the largest absolute row sum).
                let step = block
                    .iter()
                    .map(|&a| block.iter().map(|&b| hessian[a][b].abs()).sum::<f64>())
                    .fold(0.0_f64, f64::max);
                let mut x = x_old.clone();
                for _ in 0..200 {
                    let v: Vec<f64> = (0..block.len())
                        .map(|i| {
                            let curvature: f64 = (0..block.len())
                                .map(|j| hessian[block[i]][block[j]] * (x[j] - gamma[block[j]]))
                                .sum();
                            x[i] - (curvature + r[i]) / step
                        })
                        .collect();
                    let length = norm(v.iter().copied());
                    let shrink = if length > 0.0 {
                        (1.0 - lambda * w / step / length).max(0.0)
                    } else {
                        0.0
                    };
                    let next: Vec<f64> = v.iter().map(|vi| shrink * vi).collect();
                    let moved = next
                        .iter()
                        .zip(&x)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f64, f64::max);
                    x = next;
                    if moved <= 1e-14 * (1.0 + norm(x.iter().copied())) {
                        break;
                    }
                }
                x
            };
            for (i, &a) in block.iter().enumerate() {
                largest_change = largest_change.max((x[i] - x_old[i]).abs());
                d[a] = x[i] - gamma[a];
            }
        }
        if largest_change <= 1e-13 * (1.0 + norm(gamma.iter().map(|g| g.abs()))) {
            break;
        }
    }
    d
}

/// A penalized fit: the coefficients, the recycled objective and the penalty there, and the
/// iterations taken.
type PenalizedFit = (Vec<f64>, f64, f64, usize);

/// The penalized fit at `lambda` from `start` (coefficients `beta`).
fn penalized_fit(
    recycled: &Recycled<'_>,
    units: &[f64],
    penalty: &Penalty,
    lambda: f64,
    start: &[f64],
    max_iterations: usize,
) -> std::result::Result<PenalizedFit, String> {
    let p = start.len();
    let to_beta = |gamma: &[f64]| -> Vec<f64> { (0..p).map(|k| gamma[k] / units[k]).collect() };
    let mut gamma: Vec<f64> = (0..p).map(|k| start[k] * units[k]).collect();
    let evaluate = |gamma: &[f64]| recycled.evaluate(&to_beta(gamma));
    let mut at = evaluate(&gamma).map_err(|exit| {
        format!(
            "the start leaves support ({} subject(s) need augmentation, {} a refit)",
            exit.augmentation_required, exit.refit_required
        )
    })?;
    for iteration in 0..max_iterations {
        let gradient: Vec<f64> = (0..p).map(|k| at.gradient[k] / units[k]).collect();
        let raw: Vec<Vec<f64>> = (0..p)
            .map(|i| {
                (0..p)
                    .map(|j| at.hessian[i][j] / (units[i] * units[j]))
                    .collect()
            })
            .collect();
        let hessian = floored(&raw).map_err(|e| e.to_string())?;
        let d = newton_direction(&gradient, &hessian, &gamma, penalty, lambda);
        let objective = at.value + penalty.value(lambda, &gamma);
        let trial_penalty = |t: f64| {
            let x: Vec<f64> = (0..p).map(|k| gamma[k] + t * d[k]).collect();
            penalty.value(lambda, &x)
        };
        let quadratic: f64 = (0..p)
            .map(|i| {
                gradient[i] * d[i] + 0.5 * d[i] * (0..p).map(|j| hessian[i][j] * d[j]).sum::<f64>()
            })
            .sum();
        let predicted = quadratic + trial_penalty(1.0) - penalty.value(lambda, &gamma);
        if predicted > -1e-10 * (1.0 + objective.abs()) {
            return Ok((
                to_beta(&gamma),
                at.value,
                penalty.value(lambda, &gamma),
                iteration,
            ));
        }
        let mut t = 1.0;
        let mut accepted = None;
        for _ in 0..40 {
            let x: Vec<f64> = (0..p).map(|k| gamma[k] + t * d[k]).collect();
            if let Ok(e) = evaluate(&x) {
                let value = e.value + penalty.value(lambda, &x);
                if value <= objective + 1e-2 * t * predicted {
                    accepted = Some((x, e));
                    break;
                }
            }
            t *= 0.5;
        }
        match accepted {
            Some((x, e)) => {
                gamma = x;
                at = e;
            }
            None => {
                return Err(format!(
                    "no step along the proximal Newton direction decreased the penalized \
                     objective (predicted {predicted:.3e})"
                ))
            }
        }
    }
    Err(format!(
        "the proximal Newton iteration did not settle in {max_iterations} iterations"
    ))
}

/// A path over `lambdas` with warm starts; an entry is the fit or why there is none (a failed
/// penalty restarts the next from the last fit).
fn path(
    recycled: &Recycled<'_>,
    units: &[f64],
    penalty: &Penalty,
    lambdas: &[f64],
    max_iterations: usize,
) -> Vec<std::result::Result<PenalizedFit, String>> {
    let mut start = vec![0.0; units.len()];
    lambdas
        .iter()
        .map(|&lambda| {
            let fit = penalized_fit(recycled, units, penalty, lambda, &start, max_iterations);
            if let Ok((beta, ..)) = &fit {
                start = beta.clone();
            }
            fit
        })
        .collect()
}

fn paired_difference_se(a: &[f64], b: &[f64]) -> Option<f64> {
    let d: Vec<f64> = a
        .iter()
        .zip(b)
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|(x, y)| x - y)
        .collect();
    if d.is_empty() {
        return None;
    }
    let n = d.len() as f64;
    let mean = d.iter().sum::<f64>() / n;
    let variance = d.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    Some((n * variance).sqrt())
}

/// The group LASSO path on the recycled objective, `lambda` chosen by cross-validation.
pub fn lasso(
    bank: &SurfaceBank,
    prepared: &Prepared,
    request: &LassoRequest,
    threads: Option<usize>,
) -> Result<LassoReport> {
    request.validate()?;
    let dictionary = &prepared.dictionary;
    let full = dictionary.full();
    let columns = dictionary.columns(&full);
    let recycled_full = Recycled::new(
        dictionary,
        &prepared.surfaces,
        &prepared.support,
        &prepared.anchor,
        &full,
        prepared.order,
    );
    let units = request.coefficient_scale.units(&recycled_full)?;
    let penalty = Penalty::new(dictionary, &columns);
    let p = columns.len();
    // The smallest penalty that keeps every penalized group out, at the fit of the forced groups
    // alone (a penalty no smaller than the gradient can be).
    let forced_fit = penalized_fit(
        &recycled_full,
        &units,
        &penalty,
        f64::MAX / 4.0,
        &vec![0.0; p],
        request.max_iterations,
    )
    .map_err(|why| MantraError::Numerical(format!("the forced groups have no fit: {why}")))?;
    let at = recycled_full
        .evaluate(&forced_fit.0)
        .map_err(|_| MantraError::Numerical("the forced fit is outside support".into()))?;
    let lambda_max = penalty
        .blocks
        .iter()
        .zip(&penalty.weights)
        .filter(|(_, w)| **w > 0.0)
        .map(|(block, w)| norm(block.iter().map(|&k| at.gradient[k] / units[k])) / w)
        .fold(0.0_f64, f64::max);
    if !(lambda_max > 0.0 && lambda_max.is_finite()) {
        return Err(MantraError::Numerical(format!(
            "the penalized groups' gradient gives no path (lambda_max {lambda_max})"
        )));
    }
    let n = request.lambdas;
    let lambdas: Vec<f64> = (0..n)
        .map(|k| {
            lambda_max * mantra_types::math::powf(request.min_ratio, k as f64 / (n - 1) as f64)
        })
        .collect();
    let group_ids = |beta: &[f64]| -> Vec<String> {
        penalty
            .blocks
            .iter()
            .zip(&penalty.block_group)
            .filter(|(block, _)| block.iter().any(|&k| beta[k] != 0.0))
            .map(|(_, &g)| dictionary.groups[g].id.clone())
            .collect()
    };
    let on_all = path(
        &recycled_full,
        &units,
        &penalty,
        &lambdas,
        request.max_iterations,
    );
    // Cross-validation: each fold's surfaces tuned on its training subjects, the path refitted
    // there, each held-out subject scored at its own mapped location.
    let subjects = prepared.surfaces.len();
    let folds = subject_folds(subjects, request.folds, request.fold_seed);
    let per_fold = mantra_exec::map_outer(
        mantra_exec::Axis::Candidate,
        threads,
        folds.len(),
        |f| -> Result<Vec<Vec<std::result::Result<f64, String>>>> {
            let held = &folds[f];
            let training: Vec<usize> = (0..subjects).filter(|i| !held.contains(i)).collect();
            let surfaces = tuned_surfaces(
                bank,
                prepared.surface_request.primary,
                &prepared.surface_request,
                Some(&training),
                threads,
            )?;
            let support = Support::of(bank, &surfaces, &prepared.surface_request.support)?;
            let recycled = Recycled::new(
                dictionary,
                &surfaces,
                &support,
                &prepared.anchor,
                &full,
                prepared.order,
            )
            .over(training);
            let fits = path(
                &recycled,
                &units,
                &penalty,
                &lambdas,
                request.max_iterations,
            );
            Ok(fits
                .iter()
                .map(|fit| {
                    held.iter()
                        .map(|&i| {
                            let beta = &fit.as_ref().map_err(|why| format!("fold {f}: {why}"))?.0;
                            // The marginal value for a subject averaged over nodes.
                            crate::projection::held_out_value(
                                dictionary,
                                &surfaces,
                                &support,
                                &prepared.anchor,
                                &columns,
                                beta,
                                i,
                            )
                            .ok_or_else(|| format!("fold {f}: subject {i} outside support"))
                        })
                        .collect()
                })
                .collect())
        },
    )?
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    // Per penalty: every subject's held-out score in subject order.
    let mut scores: Vec<Vec<f64>> = vec![vec![f64::NAN; subjects]; n];
    let mut failures: Vec<Vec<String>> = vec![Vec::new(); n];
    for (f, fold) in per_fold.iter().enumerate() {
        for (l, row) in fold.iter().enumerate() {
            for (position, score) in row.iter().enumerate() {
                match score {
                    Ok(value) => scores[l][folds[f][position]] = *value,
                    Err(why) => {
                        if !failures[l].contains(why) {
                            failures[l].push(why.clone())
                        }
                    }
                }
            }
        }
    }
    let totals: Vec<Option<f64>> = (0..n)
        .map(|l| {
            failures[l]
                .is_empty()
                .then(|| scores[l].iter().sum::<f64>())
        })
        .collect();
    let best = totals
        .iter()
        .enumerate()
        .filter_map(|(l, s)| s.map(|s| (l, s)))
        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
        .map(|(l, _)| l);
    let difference_se: Vec<Option<f64>> = (0..n)
        .map(|l| {
            best.filter(|_| totals[l].is_some())
                .and_then(|b| paired_difference_se(&scores[l], &scores[b]))
        })
        .collect();
    let chosen = best.map(|b| match request.rule {
        LambdaRule::Min => b,
        // The penalties run from the largest down: the first within the margin is the largest.
        LambdaRule::OneSe => (0..=b)
            .find(|&l| match (totals[l], totals[b], difference_se[l]) {
                (Some(s), Some(m), Some(se)) => s <= m + se,
                _ => false,
            })
            .unwrap_or(b),
    });
    let path_entries: Vec<LassoPathEntry> = (0..n)
        .map(|l| {
            let (point, failure) = match &on_all[l] {
                Ok((beta, value, pen, iterations)) => (
                    Some(LassoPoint {
                        lambda: lambdas[l],
                        coefficients: beta.clone(),
                        active_groups: group_ids(beta),
                        value: *value,
                        penalty: *pen,
                        iterations: *iterations,
                    }),
                    None,
                ),
                Err(why) => (None, Some(why.clone())),
            };
            LassoPathEntry {
                lambda: lambdas[l],
                point,
                failure,
                held_out_score: totals[l],
                held_out_difference_se: difference_se[l],
                held_out_failures: failures[l].clone(),
            }
        })
        .collect();
    let chosen_point = chosen.and_then(|l| path_entries[l].point.clone());
    let failure = match (chosen, &chosen_point) {
        (None, _) => Some("no penalty has a held-out score on every subject".to_string()),
        (Some(l), None) => Some(format!(
            "the chosen penalty {} has no fit on every subject: {}",
            lambdas[l],
            path_entries[l].failure.clone().unwrap_or_default()
        )),
        _ => None,
    };
    let selected_groups = chosen_point
        .as_ref()
        .map(|point| point.active_groups.clone())
        .unwrap_or_default();
    let selected = chosen_point.as_ref().map(|point| {
        let structure: Structure = dictionary
            .groups
            .iter()
            .enumerate()
            .map(|(g, group)| {
                if point.active_groups.contains(&group.id) {
                    full[g]
                } else {
                    0
                }
            })
            .collect();
        dictionary.label(&structure)
    });
    Ok(LassoReport {
        schema_version: POSTRE_LASSO_SCHEMA.into(),
        maturity: MATURITY.into(),
        bank_digest: prepared.digest.clone(),
        objective: SURFACE_RECYCLED_OBJECTIVE.into(),
        request: request.clone(),
        coefficient_labels: coefficient_labels(dictionary, &columns),
        units,
        unpenalized: penalty
            .block_group
            .iter()
            .zip(&penalty.weights)
            .filter(|(_, w)| **w == 0.0)
            .map(|(&g, _)| dictionary.groups[g].id.clone())
            .collect(),
        lambda_max,
        path: path_entries,
        folds,
        lambda_min: best.map(|l| lambdas[l]),
        lambda_chosen: chosen.map(|l| lambdas[l]),
        selected_groups,
        selected,
        failure,
        note: "The penalty is on the recycled objective, Omega and Sigma held at the base fit; \
               the selected groups carry no post-selection p-value, and the LASSO's coefficients \
               are shrunk: refit the selected structure for its estimates."
            .into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Penalty with one single-column and one two-column group.
    fn layout(forced: bool) -> Penalty {
        Penalty {
            blocks: vec![vec![0], vec![1, 2]],
            block_group: vec![0, 1],
            weights: vec![if forced { 0.0 } else { 1.0 }, 2f64.sqrt()],
        }
    }

    /// On a separable quadratic `f = sum (gamma - c)^2 / 2` the group LASSO's solution is the
    /// group soft threshold of `c` in closed form: the proximal Newton direction from zero must
    /// land on it in one step.
    #[test]
    fn the_newton_direction_on_a_quadratic_is_the_group_soft_threshold() {
        let c: [f64; 3] = [3.0, 1.0, -2.0];
        let identity: Vec<Vec<f64>> = (0..3)
            .map(|i| (0..3).map(|j| f64::from(i == j)).collect())
            .collect();
        let gradient: Vec<f64> = c.iter().map(|v| -v).collect();
        for lambda in [0.5, 1.0, 2.5, 4.0] {
            let d = newton_direction(&gradient, &identity, &[0.0; 3], &layout(false), lambda);
            let single = c[0].signum() * (c[0].abs() - lambda).max(0.0);
            let length = (c[1] * c[1] + c[2] * c[2]).sqrt();
            let shrink = (1.0 - lambda * 2f64.sqrt() / length).max(0.0);
            assert!((d[0] - single).abs() < 1e-10, "{lambda}: {d:?}");
            assert!((d[1] - shrink * c[1]).abs() < 1e-10, "{lambda}: {d:?}");
            assert!((d[2] - shrink * c[2]).abs() < 1e-10, "{lambda}: {d:?}");
        }
        // A forced group is never shrunk.
        let d = newton_direction(&gradient, &identity, &[0.0; 3], &layout(true), 10.0);
        assert!((d[0] - c[0]).abs() < 1e-10 && d[1] == 0.0 && d[2] == 0.0);
    }

    /// With correlated columns the block coordinate descent must still find the joint optimum:
    /// at the solution of `min g'd + d'Hd/2 + lambda |d_0|` (one penalized column) the
    /// unpenalized columns' gradient is zero and the penalized one's subgradient holds.
    #[test]
    fn block_coordinate_descent_reaches_the_coupled_optimum() {
        let hessian = vec![
            vec![2.0, 0.9, 0.3],
            vec![0.9, 1.5, 0.4],
            vec![0.3, 0.4, 1.0],
        ];
        let gradient = vec![-2.0, 0.5, -1.0];
        let penalty = Penalty {
            blocks: vec![vec![0], vec![1], vec![2]],
            block_group: vec![0, 1, 2],
            weights: vec![1.0, 0.0, 0.0],
        };
        let lambda = 0.7;
        let d = newton_direction(&gradient, &hessian, &[0.0; 3], &penalty, lambda);
        let grad: Vec<f64> = (0..3)
            .map(|i| gradient[i] + (0..3).map(|j| hessian[i][j] * d[j]).sum::<f64>())
            .collect();
        assert!(grad[1].abs() < 1e-9 && grad[2].abs() < 1e-9, "{grad:?}");
        if d[0] != 0.0 {
            assert!((grad[0] + lambda * d[0].signum()).abs() < 1e-9, "{grad:?}");
        } else {
            assert!(grad[0].abs() <= lambda + 1e-12);
        }
        assert!(d[0] != 0.0, "this case has the penalized column in");
    }

    #[test]
    fn requests_are_validated() {
        let stepwise: StepwiseRequest = serde_json::from_value(serde_json::json!({})).unwrap();
        assert_eq!(
            (stepwise.forward_alpha, stepwise.backward_alpha),
            (0.05, 0.01)
        );
        assert!(StepwiseRequest {
            forward_alpha: 1.0,
            ..stepwise.clone()
        }
        .validate()
        .is_err());
        let lasso: LassoRequest =
            serde_json::from_value(serde_json::json!({"fold_seed": 1})).unwrap();
        assert_eq!(lasso.rule, LambdaRule::OneSe);
        assert_eq!(lasso.coefficient_scale, CoefficientScale::PerColumnSd);
        assert!(LassoRequest {
            lambdas: 1,
            ..lasso.clone()
        }
        .validate()
        .is_err());
        assert!(LassoRequest { folds: 1, ..lasso }.validate().is_err());
    }
}
