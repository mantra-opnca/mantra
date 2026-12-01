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
//! and no selected structure carries a post-selection p-value. A bank's shared axes (Omega's
//! entries, residual parameters, fixed effects that are not location axes) are free in every fit
//! beside the coefficients and reported with it, unpenalized by the LASSO; a coordinate that is
//! not an axis is held at the base fit. A structure whose fit leaves support, or does not reach a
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

use crate::aalasso::LassoWeights;
use crate::bank::SurfaceBank;
use crate::candidates::{dictionary, Column, Dictionary, Structure};
use crate::objective::{BankObjective, Recycled};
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

const NOTE: &str =
    "Each change is in 2 x SurfaceRecycledLaplaceContinuous, with the bank's shared \
                    axes re-estimated in every fit and every other coordinate held at the base \
                    fit: it is not a likelihood-ratio test of the exact likelihood, and no \
                    selected structure carries a post-selection p-value.";

const EXACT_NOTE: &str = "Each structure is evaluated on the production objective, \
                          LaplaceContinuous, with every free parameter re-estimated: the exact \
                          counterpart of the bank's method. No selected structure carries a \
                          post-selection p-value.";

// ---------------------------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------------------------

pub use mantra_screening::covariate_search::fitter::{
    SharedValue, StructureFit as RecycledFit, StructureFitter,
};
pub use mantra_screening::covariate_search::stepwise::{
    StepwiseCandidate, StepwiseRequest, StepwiseStep,
};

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
    /// How the penalty is chosen. Undeclared: `one_se` under the group LASSO, and `min` under
    /// AALASSO and ALASSO (PsN takes the penalty where the held-out objective stops falling, and
    /// its coefficient cutoff presumes that: at the one-SE penalty a group has only just entered).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule: Option<LambdaRule>,
    /// The unit each coefficient is penalized in (default: its column's standard deviation).
    #[serde(default = "default_lasso_scale")]
    pub coefficient_scale: CoefficientScale,
    /// Proximal Newton iterations per penalty.
    #[serde(default = "default_lasso_iterations")]
    pub max_iterations: usize,
    /// The groups' weights: `group_size` (the group LASSO), or `adaptive_adjusted` (AALASSO) and
    /// `adaptive` (ALASSO), which `crate::aalasso` computes from the full model's fit.
    #[serde(default, skip_serializing_if = "LassoWeights::is_group_size")]
    pub weights: LassoWeights,
    /// A group whose standardized coefficients at the chosen penalty are all at or below this in
    /// magnitude is not selected (PsN's cutoff on a final LASSO coefficient). Undeclared: 0.005
    /// under AALASSO and ALASSO, as PsN; none under the group LASSO.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coefficient_cutoff: Option<f64>,
    /// Which penalties are solved: the `fixed` grid of `lambdas` values, or an `adaptive` one.
    #[serde(default, skip_serializing_if = "LassoGrid::is_fixed")]
    pub grid: LassoGrid,
}

/// The penalties a LASSO solves.
///
/// `adaptive` is the adaptive grid of NPAG (Yamada et al.) on the one coordinate `ln lambda`. The
/// coarse grid (`lambdas` values over `min_ratio`) is walked from the largest penalty down and
/// left once the held-out score has risen `patience` times in a row, or a penalty has no score:
/// the small-penalty end costs the most and is never chosen. Then, in cycles, the grid is
/// condensed to its best penalty and expanded by one penalty at `eps` either side of it in
/// `ln lambda`; `eps` starts at half the coarse spacing and is halved whenever a cycle does not
/// move the best penalty. It stops by name: `eps_below_minimum`, or `budget` at `max_penalties`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LassoGrid {
    #[default]
    Fixed,
    Adaptive {
        #[serde(default = "default_patience")]
        patience: usize,
        /// The spacing in `ln lambda` below which the refinement stops.
        #[serde(default = "default_min_eps")]
        min_eps: f64,
        #[serde(default = "default_max_penalties")]
        max_penalties: usize,
    },
}

impl LassoGrid {
    pub fn is_fixed(&self) -> bool {
        matches!(self, LassoGrid::Fixed)
    }
}

fn default_patience() -> usize {
    2
}

fn default_min_eps() -> f64 {
    0.05
}

fn default_max_penalties() -> usize {
    40
}

/// One cycle of an adaptive grid: the penalties it added and the best penalty after it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GridCycle {
    pub eps: f64,
    pub added: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best: Option<f64>,
}

/// What an adaptive grid did.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GridRecord {
    /// The coarse penalties solved, and why the walk down them ended (`every_penalty`,
    /// `score_rose`, `no_score`).
    pub coarse: usize,
    pub coarse_stop: String,
    pub cycles: Vec<GridCycle>,
    /// `eps_below_minimum`, `budget`, or `no_score` where no penalty has a held-out score.
    pub stop: String,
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
        if let LassoGrid::Adaptive {
            patience,
            min_eps,
            max_penalties,
        } = self.grid
        {
            if patience == 0
                || !(min_eps > 0.0 && min_eps.is_finite())
                || max_penalties < self.lambdas
            {
                return Err(MantraError::Validation(
                    "an adaptive LASSO grid needs a positive patience and min_eps, and \
                     max_penalties of at least `lambdas`"
                        .into(),
                ));
            }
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
    /// The marginal bank's surfaces and their support; a draw bank has none.
    pub surfaces: Option<Surfaces>,
    pub support: Option<Support>,
    /// The number of subjects.
    pub subjects: usize,
    pub anchor: Vec<f64>,
    pub surface_request: SurfaceRequest,
    pub order: mantra_types::ReductionOrder,
    /// The coordinates free in every fit after the coefficients, as indices of `axes`: the
    /// marginal bank's shared axes, or an individual bank's locations, Omega and shared axes.
    pub shared: Vec<usize>,
    pub axes: Vec<crate::bank::BankAxis>,
    /// The individual-likelihood bank the objective is read on, where it is one.
    pub individual: Option<crate::individual::IndividualBank>,
    /// The full structure's fit where one was followed on this bank (`crate::follow`): the
    /// start of a method's own full-model fit.
    pub full_start: Option<Vec<f64>>,
    /// On a draw bank: the subjects whose support a structure's fit left before it was
    /// stationary, with their posteriors where it stopped. A method reports them with its tails,
    /// so a redraw round covers them and the method's next run fits the structure.
    pub stalled: std::sync::Mutex<Vec<crate::individual::TailSubject>>,
    /// The exact backend (`crate::exact`): the production objective in place of a bank's.
    pub exact: Option<crate::exact::ExactBackend>,
}

impl Prepared {
    /// The objective over `structure` on the bank, every nuisance coordinate free.
    pub fn objective(&self, structure: &[usize]) -> Box<dyn BankObjective + '_> {
        self.objective_over(structure, None)
    }

    /// The same summed over `subjects` (every subject when `None`).
    pub fn objective_over(
        &self,
        structure: &[usize],
        subjects: Option<Vec<usize>>,
    ) -> Box<dyn BankObjective + '_> {
        if let Some(backend) = &self.exact {
            let objective = crate::exact::ExactObjective::new(backend, &self.dictionary, structure);
            return Box::new(match subjects {
                Some(subjects) => objective.over(subjects),
                None => objective,
            });
        }
        match &self.individual {
            Some(bank) => {
                let objective = crate::individual::IndividualObjective::new(
                    bank,
                    &self.dictionary,
                    structure,
                    self.order,
                );
                Box::new(match subjects {
                    Some(subjects) => objective.over(subjects),
                    None => objective,
                })
            }
            None => self.objective_on(
                self.surfaces.as_ref().expect("a marginal bank's surfaces"),
                self.support.as_ref().expect("a marginal bank's support"),
                structure,
                subjects,
            ),
        }
    }

    /// The marginal bank's objective on other surfaces (a fold's).
    pub fn objective_on<'a>(
        &'a self,
        surfaces: &'a Surfaces,
        support: &'a Support,
        structure: &[usize],
        subjects: Option<Vec<usize>>,
    ) -> Box<dyn BankObjective + 'a> {
        let objective = self.recycled_on(surfaces, support, structure);
        Box::new(match subjects {
            Some(subjects) => objective.over(subjects),
            None => objective,
        })
    }

    /// The objective's name.
    pub fn objective_name(&self) -> &'static str {
        if self.exact.is_some() {
            mantra_model::quadrature::LAPLACE_CONTINUOUS_NAME
        } else if self.individual.is_some() {
            crate::DRAW_RECYCLED_OBJECTIVE
        } else {
            SURFACE_RECYCLED_OBJECTIVE
        }
    }

    /// The marginal bank's recycled objective over `structure`, every shared axis free.
    pub fn recycled(&self, structure: &[usize]) -> Recycled<'_> {
        Recycled::new(
            &self.dictionary,
            self.surfaces.as_ref().expect("a marginal bank's surfaces"),
            self.support.as_ref().expect("a marginal bank's support"),
            &self.anchor,
            structure,
            self.order,
        )
        .with_shared(self.shared.clone())
    }

    /// The same on other surfaces (a fold's).
    pub fn recycled_on<'a>(
        &'a self,
        surfaces: &'a Surfaces,
        support: &'a Support,
        structure: &[usize],
    ) -> Recycled<'a> {
        Recycled::new(
            &self.dictionary,
            surfaces,
            support,
            &self.anchor,
            structure,
            self.order,
        )
        .with_shared(self.shared.clone())
    }

    /// A fit's start on `structure` from `from`'s fit: its coefficients carried, a new column at
    /// zero, and its shared axes (the anchor's where it has none).
    pub fn start(&self, from: &[usize], fit: Option<&RecycledFit>, to: &[usize]) -> Vec<f64> {
        let mut start = match fit {
            Some(fit) => self.dictionary.carry(from, &fit.coefficients, to),
            None => vec![0.0; self.dictionary.columns(to).len()],
        };
        match fit.filter(|f| f.shared.len() == self.shared.len()) {
            Some(fit) => start.extend(fit.shared.iter().map(|v| v.value)),
            None => start.extend(self.shared.iter().map(|&axis| self.axes[axis].base)),
        }
        start
    }

    /// The subjects recorded by fits that left support, in a canonical order (subject, then the
    /// larger Pareto `k`, then the mean), emptied.
    pub fn take_stalled(&self) -> Vec<crate::individual::TailSubject> {
        let mut stalled = std::mem::take(&mut *self.stalled.lock().expect("the stalled subjects"));
        stalled.sort_by(|a, b| {
            a.index
                .cmp(&b.index)
                .then(b.pareto_k.total_cmp(&a.pareto_k))
                .then_with(|| {
                    a.mean
                        .iter()
                        .zip(&b.mean)
                        .map(|(x, y)| x.total_cmp(y))
                        .find(|o| o.is_ne())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        });
        stalled.dedup();
        stalled
    }

    /// The shared axes' values in a fit's argument `x` (after its `p` coefficients).
    pub fn shared_values(&self, x: &[f64], p: usize) -> Vec<SharedValue> {
        shared_values(&self.axes, &self.shared, &x[p..])
    }
}

/// The values `values` of the shared axes `shared` (axis indices) of `axes`.
pub fn shared_values(
    axes: &[crate::bank::BankAxis],
    shared: &[usize],
    values: &[f64],
) -> Vec<SharedValue> {
    // An Omega row with a free off-diagonal entry: its variance is not `exp(2 c)`.
    let row_of = |label: &str| -> Option<(usize, usize)> {
        let rest = label.strip_prefix("omega_log_cholesky_")?;
        let (a, b) = rest.split_once('_')?;
        Some((a.parse().ok()?, b.parse().ok()?))
    };
    let rows_with_lower: Vec<usize> = axes
        .iter()
        .filter_map(|axis| row_of(&axis.coordinate))
        .filter(|(a, b)| a != b)
        .map(|(a, _)| a)
        .collect();
    let natural = |axis: &crate::bank::BankAxis, c: f64| -> Option<f64> {
        match axis.chart.as_str() {
            "identity" => Some(c),
            "log" => Some(mantra_types::math::exp(c)),
            "log_cholesky_diagonal" => row_of(&axis.coordinate)
                .filter(|(a, _)| !rows_with_lower.contains(a))
                .map(|_| mantra_types::math::exp(2.0 * c)),
            _ => None,
        }
    };
    shared
        .iter()
        .zip(values)
        .map(|(&k, &value)| {
            let axis = &axes[k];
            SharedValue {
                coordinate: axis.coordinate.clone(),
                value,
                base: axis.base,
                natural: natural(axis, value),
                natural_base: natural(axis, axis.base),
            }
        })
        .collect()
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
    let anchor: Vec<f64> = bank.axes.iter().map(|axis| axis.base).collect();
    let shared: Vec<usize> = bank
        .axes
        .iter()
        .enumerate()
        .filter(|(_, axis)| !axis.kind.is_location())
        .map(|(k, _)| k)
        .collect();
    Ok(Prepared {
        digest,
        dictionary,
        subjects: surfaces.len(),
        surfaces: Some(surfaces),
        support: Some(support),
        anchor,
        surface_request,
        order,
        shared,
        axes: bank.axes.clone(),
        individual: None,
        full_start: None,
        stalled: Default::default(),
        exact: None,
    })
}

/// The same for an individual-likelihood bank: its surfaces in unit coordinates, and every
/// location, Omega's free coordinates and the shared axes free beside the coefficients.
pub fn prepare_individual(
    bank: &crate::individual::IndividualBank,
    model: &ScientificModel,
    population: &SegmentedPopulation,
    request: &PostreRequest,
    command: &str,
    order: mantra_types::ReductionOrder,
) -> Result<Prepared> {
    request.validate()?;
    let candidates = request.candidates.as_ref().ok_or_else(|| {
        MantraError::Validation(format!(
            "`mantra postre {command}` needs the request's `candidates` section"
        ))
    })?;
    let digest = crate::individual::individual_bank_digest(bank)?;
    if bank.digest.as_deref() != Some(digest.as_str()) {
        return Err(MantraError::Validation(
            "the draw bank's digest does not match its content".into(),
        ));
    }
    let dictionary = dictionary(&bank.dictionary_view(), model, population, candidates)?;
    if dictionary.groups.is_empty() {
        return Err(MantraError::Validation(format!(
            "no candidate group joined the dictionary: {:?}",
            dictionary.refused
        )));
    }
    let mut axes: Vec<crate::bank::BankAxis> = bank.axes.clone();
    for ((label, &(a, b)), &base) in bank
        .omega
        .labels
        .iter()
        .zip(&bank.omega.entries)
        .zip(&bank.omega.base)
    {
        axes.push(crate::bank::BankAxis {
            kind: crate::bank::AxisKind::Shared,
            population: label.clone(),
            individual_parameter: String::new(),
            effect: None,
            coordinate: label.clone(),
            chart: if a == b {
                "log_cholesky_diagonal".into()
            } else {
                "log_cholesky_lower".into()
            },
            base,
        });
    }
    let surface_request: SurfaceRequest = serde_json::from_value(serde_json::json!({}))
        .map_err(|e| MantraError::Serialization(e.to_string()))?;
    Ok(Prepared {
        digest,
        dictionary,
        surfaces: None,
        support: None,
        subjects: bank.subjects.len(),
        anchor: Vec::new(),
        surface_request,
        order,
        shared: (0..axes.len()).collect(),
        axes,
        individual: Some(bank.clone()),
        full_start: None,
        stalled: Default::default(),
        exact: None,
    })
}

/// The exact backend over a bank's dictionary (`crate::exact`): `prepared`'s objectives become
/// the production objective of each structure's package, every other free parameter a nuisance
/// coordinate. The bank gives the axes and subjects the dictionary was built over; its surfaces
/// or draws are not read.
pub fn with_exact_backend(
    mut prepared: Prepared,
    package: &mantra_model::ModelPackage,
    fit: &mantra_fit::FitResult,
    population: &SegmentedPopulation,
    policy: &mantra_model::RuntimePolicy,
) -> Result<Prepared> {
    let backend =
        crate::exact::ExactBackend::new(package, fit, population, policy, &prepared.dictionary)?;
    prepared.axes = backend.axes.clone();
    prepared.shared = (0..prepared.axes.len()).collect();
    prepared.surfaces = None;
    prepared.support = None;
    prepared.individual = None;
    prepared.full_start = None;
    prepared.exact = Some(backend);
    Ok(prepared)
}

struct Plain<'a> {
    recycled: &'a dyn BankObjective,
    /// The first unqualified subject of every trial refused for leaving support.
    blocked: std::collections::BTreeSet<usize>,
}

/// A fit that did not reach a stationary point: why, where the trust region stopped (inside
/// support), and the subjects whose support its refused trials left (bank order).
#[derive(Debug, Clone, PartialEq)]
pub struct Stall {
    pub why: String,
    pub at: Option<Vec<f64>>,
    pub blocked: Vec<usize>,
    /// The trust region's iteration budget ran out (it had not stopped).
    pub budget: bool,
}

/// What a Hessian that is not positive definite says of the fit: its smallest eigenvalue beside
/// its largest, and the coordinates that direction loads on most.
fn curvature_note(hessian: &[Vec<f64>], labels: &[String]) -> String {
    let Ok(system) = mantra_model::eigen::symmetric_eigen(hessian) else {
        return String::new();
    };
    let largest = system
        .values
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let Some((k, smallest)) = system
        .values
        .iter()
        .copied()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(&b.1))
    else {
        return String::new();
    };
    let mut loadings: Vec<(usize, f64)> = system.vectors[k]
        .iter()
        .map(|v| v.abs())
        .enumerate()
        .collect();
    loadings.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let named: Vec<String> = loadings
        .iter()
        .take(4)
        .map(|(i, v)| {
            format!(
                "{} ({v:.2})",
                labels.get(*i).cloned().unwrap_or_else(|| format!("x{i}"))
            )
        })
        .collect();
    format!(
        ": smallest eigenvalue {smallest:.3e} against the largest {largest:.3e}, along {}",
        named.join(", ")
    )
}

impl ManifoldObjective for Plain<'_> {
    fn evaluate(&mut self, beta: &[f64]) -> Result<ObjectiveEvaluation> {
        Ok(match self.recycled.evaluate(beta) {
            Ok(e) => {
                // The trust region's metric is the Hessian where it is positive definite. Where
                // it is not (the importance objective is not convex along a sparsely informed
                // variance), its eigenvalues are floored: the model keeps the true curvature,
                // and the step is measured in a metric that is one.
                let metric = if mantra_model::cholesky(&e.hessian).is_ok() {
                    e.hessian.clone()
                } else {
                    floored(&e.hessian)?
                };
                ObjectiveEvaluation {
                    value: Some(e.value),
                    feasible: true,
                    gradient: e.gradient,
                    hessian: Some(e.hessian),
                    metric: Some(metric),
                    note: None,
                }
            }
            Err(exit) => {
                self.blocked.insert(exit.first_subject);
                ObjectiveEvaluation {
                    value: None,
                    feasible: false,
                    gradient: Vec::new(),
                    hessian: None,
                    metric: None,
                    note: Some(format!(
                        "leaves support: {} subject(s) need augmentation, {} a refit",
                        exit.augmentation_required, exit.refit_required
                    )),
                }
            }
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
/// `prepared` names the nuisance coordinates the fit reports.
pub fn fit_structure(
    recycled: &dyn BankObjective,
    start: &[f64],
    max_iterations: usize,
    prepared: Option<&Prepared>,
) -> std::result::Result<RecycledFit, String> {
    fit_structure_traced(recycled, start, max_iterations, prepared).map_err(|stall| stall.why)
}

/// The same, a failure carrying where the fit stopped and which subjects' support it left.
pub fn fit_structure_traced(
    recycled: &dyn BankObjective,
    start: &[f64],
    max_iterations: usize,
    prepared: Option<&Prepared>,
) -> std::result::Result<RecycledFit, Stall> {
    let plain = |why: String| Stall {
        why,
        at: None,
        blocked: Vec::new(),
        budget: false,
    };
    let p = recycled.dimension();
    if p == 0 {
        return match recycled.evaluate(&[]) {
            Ok(e) => Ok(RecycledFit {
                coefficients: Vec::new(),
                value: e.value,
                shared: Vec::new(),
                stop: "no coefficient".into(),
                pareto: recycled.pareto_check(&[]),
            }),
            Err(exit) => Err(plain(format!(
                "the anchor leaves support ({} subject(s) need augmentation, {} a refit)",
                exit.augmentation_required, exit.refit_required
            ))),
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
    let mut objective = Plain {
        recycled,
        blocked: Default::default(),
    };
    let result = ProductPoint::from_coordinates(&manifold, start)
        .and_then(|point| minimize_on_manifold(&manifold, &mut objective, &point, &config))
        .map_err(|error| plain(error.to_string()))?;
    let at = recycled
        .evaluate(&result.natural)
        .map_err(|_| plain("the fit ended outside support".to_string()))?;
    let stalled = |why: String| Stall {
        why,
        at: Some(result.natural.clone()),
        blocked: objective.blocked.iter().copied().collect(),
        budget: matches!(
            result.reason,
            mantra_fit::rtr_core::RtrCoreReason::MaxIterations
        ),
    };
    let stop = if result.converged {
        format!("{:?}", result.reason)
    } else {
        match newton_decrement(&at.gradient, &at.hessian) {
            Some(decrement) if decrement <= recycled.stationarity_tolerance() => {
                format!("{:?}, Newton decrement {decrement:.1e}", result.reason)
            }
            Some(decrement) => {
                return Err(stalled(format!(
                    "not stationary: {:?} with a Newton decrement of {decrement:.3e} nats",
                    result.reason
                )))
            }
            None => {
                let mut labels = recycled.dictionary().coefficient_labels(recycled.columns());
                if let Some(prepared) = prepared {
                    labels.extend(
                        prepared
                            .shared
                            .iter()
                            .map(|&axis| prepared.axes[axis].coordinate.clone()),
                    );
                }
                return Err(stalled(format!(
                    "not stationary: {:?} where the Hessian is not positive definite{}",
                    result.reason,
                    curvature_note(&at.hessian, &labels)
                )));
            }
        }
    };
    let k = recycled.coefficients();
    Ok(RecycledFit {
        coefficients: result.natural[..k].to_vec(),
        value: at.value,
        shared: prepared.map_or_else(Vec::new, |prepared| {
            prepared.shared_values(&result.natural, k)
        }),
        stop,
        pareto: recycled.pareto_check(&result.natural),
    })
}

// ---------------------------------------------------------------------------------------------
// Recycled stepwise
// ---------------------------------------------------------------------------------------------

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
    /// On a draw bank, every subject above the Pareto threshold at any structure's fit, in
    /// structure order: what a redraw round reads.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tails: Vec<crate::individual::TailSubject>,
    /// The redraw rounds run before this report's bank.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub redraws: Vec<crate::individual::RedrawRound>,
    pub note: String,
}

/// Forward then backward selection on the recycled objective (the shared driver,
/// `mantra_screening::covariate_search::stepwise`, over the bank).
pub fn stepwise(
    prepared: &Prepared,
    request: &StepwiseRequest,
    threads: Option<usize>,
) -> Result<StepwiseReport> {
    let outcome =
        mantra_screening::covariate_search::stepwise::stepwise(prepared, request, threads)?;
    let dictionary = &prepared.dictionary;
    let selected = outcome.failure.is_none();
    let mut tails: Vec<crate::individual::TailSubject> = outcome
        .fits
        .values()
        .filter_map(|fit| fit.as_ref().ok())
        .filter_map(|fit| fit.pareto.as_ref())
        .flat_map(|check| check.over.iter().cloned())
        .collect();
    tails.extend(prepared.take_stalled());
    Ok(StepwiseReport {
        schema_version: POSTRE_STEPWISE_SCHEMA.into(),
        maturity: MATURITY.into(),
        bank_digest: prepared.digest.clone(),
        objective: prepared.objective_name().into(),
        request: request.clone(),
        selected: selected.then(|| dictionary.label(&outcome.current)),
        selected_structure: selected.then(|| outcome.current.clone()),
        selected_groups: if selected {
            dictionary.present_groups(&outcome.current)
        } else {
            Vec::new()
        },
        coefficient_labels: dictionary.coefficient_labels(&dictionary.columns(&outcome.current)),
        fit: outcome.fit().cloned(),
        fits: outcome.fits.len(),
        failed_fits: outcome.failed_fits(),
        failure: outcome.failure,
        steps: outcome.steps,
        tails,
        redraws: Vec::new(),
        dictionary: dictionary.clone(),
        note: if prepared.exact.is_some() {
            EXACT_NOTE.into()
        } else {
            NOTE.into()
        },
    })
}

impl StructureFitter for Prepared {
    fn objective_name(&self) -> &str {
        Prepared::objective_name(self)
    }

    fn dictionary(&self) -> &Dictionary {
        &self.dictionary
    }

    fn fit(
        &self,
        structure: &[usize],
        from: Option<(&[usize], &RecycledFit)>,
        max_iterations: usize,
    ) -> std::result::Result<RecycledFit, String> {
        let start = match from {
            Some((from, fit)) => self.start(from, Some(fit), structure),
            None => self.start(structure, None, structure),
        };
        let objective = self.objective(structure);
        fit_structure_traced(objective.as_ref(), &start, max_iterations, Some(self)).map_err(
            |stall| {
                if let (Some(bank), Some(at), false) =
                    (&self.individual, &stall.at, stall.blocked.is_empty())
                {
                    let draws = crate::individual::IndividualObjective::new(
                        bank,
                        &self.dictionary,
                        structure,
                        self.order,
                    );
                    self.stalled
                        .lock()
                        .expect("the stalled subjects")
                        .extend(draws.posterior_of(at, &stall.blocked));
                }
                stall.why
            },
        )
    }

    fn conditional_samples(
        &self,
        structure: &[usize],
        fit: &RecycledFit,
        replicates: usize,
        key: mantra_screening::covariate_search::fitter::SampleKey,
    ) -> std::result::Result<mantra_screening::covariate_search::fitter::ConditionalSamples, String>
    {
        let Some(bank) = &self.individual else {
            return Err(format!(
                "a marginal bank's {} holds each subject's marginal term, not its individual \
                 parameters: the sample-based searches run on a draw bank \
                 (`importance_draws`)",
                Prepared::objective_name(self)
            ));
        };
        let objective = crate::individual::IndividualObjective::new(
            bank,
            &self.dictionary,
            structure,
            self.order,
        );
        let mut x = fit.coefficients.clone();
        x.extend(fit.shared.iter().map(|value| value.value));
        objective.conditional_samples(&x, replicates, key)
    }
}

/// A sample-based search (COSSAC-like, SAMBA-like) on the bank: the shared driver's report with
/// the bank's digest.
pub fn search(
    prepared: &Prepared,
    request: &mantra_screening::covariate_search::search::SearchRequest,
    threads: Option<usize>,
) -> Result<mantra_screening::covariate_search::search::CovariateSearchReport> {
    let mut report =
        mantra_screening::covariate_search::search::search(prepared, request, threads)?;
    report.bank_digest = Some(prepared.digest.clone());
    report.tails.extend(prepared.take_stalled());
    Ok(report)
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
    /// The recycled objective and the penalty there.
    pub value: f64,
    pub penalty: f64,
    pub iterations: usize,
    /// The bank's shared axes, unpenalized, re-estimated with the coefficients.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared: Vec<SharedValue>,
    /// On a draw bank, each subject's Pareto `k` at the solution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pareto: Option<crate::individual::ParetoCheck>,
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
    /// On a draw bank, every subject above the Pareto threshold at any solution of the path on
    /// every subject, in path order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tails: Vec<crate::individual::TailSubject>,
    /// The redraw rounds run before this report's bank.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub redraws: Vec<crate::individual::RedrawRound>,
    /// The rule the penalty was chosen by.
    pub rule: LambdaRule,
    /// Under an adaptive grid: what it did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<GridRecord>,
    /// The groups active at the chosen penalty whose standardized coefficients are all at or
    /// below the request's `coefficient_cutoff`: not selected.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub below_cutoff: Vec<String>,
    /// Under AALASSO or ALASSO weights: the full model's fit and the weights it gave.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aalasso: Option<crate::aalasso::AalassoRecord>,
    pub note: String,
}

/// The penalty's layout over the full structure's columns, in standardized coordinates
/// `gamma = u beta`.
#[derive(Clone)]
pub(crate) struct Penalty {
    /// Column indices per group (groups with no column are absent).
    pub(crate) blocks: Vec<Vec<usize>>,
    /// The dictionary group of each block.
    pub(crate) block_group: Vec<usize>,
    /// `sqrt(p_g)` (or the weights a method hands in), zero for a forced group.
    pub(crate) weights: Vec<f64>,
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

    /// Coordinates `from..from + count` added as unpenalized single-coordinate blocks (the shared
    /// axes), outside every group.
    fn with_free(mut self, from: usize, count: usize) -> Self {
        for k in from..from + count {
            self.blocks.push(vec![k]);
            self.block_group.push(usize::MAX);
            self.weights.push(0.0);
        }
        self
    }

    /// The same layout under other block weights (AALASSO's).
    fn with_weights(&self, weights: Vec<f64>) -> Self {
        Self {
            weights,
            ..self.clone()
        }
    }

    fn value(&self, lambda: f64, gamma: &[f64]) -> f64 {
        self.blocks
            .iter()
            .zip(&self.weights)
            .map(|(block, w)| {
                // A group held out (an infinite weight) is at zero and costs nothing there.
                let length = norm(block.iter().map(|&k| gamma[k]));
                if length == 0.0 {
                    0.0
                } else {
                    lambda * w * length
                }
            })
            .sum()
    }
}

fn norm(values: impl Iterator<Item = f64>) -> f64 {
    values.map(|v| v * v).sum::<f64>().sqrt()
}

/// The Hessian made positive definite: eigenvalues below `1e-8` of the largest raised to it.
pub(crate) fn floored(hessian: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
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
    recycled: &dyn BankObjective,
    units: &[f64],
    penalty: &Penalty,
    lambda: f64,
    start: &[f64],
    max_iterations: usize,
    stalled: &std::sync::Mutex<Vec<crate::individual::TailSubject>>,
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
        // Trials read the value alone; the derivatives are formed once, at the accepted point.
        let mut t = 1.0;
        let mut accepted = None;
        for _ in 0..40 {
            let x: Vec<f64> = (0..p).map(|k| gamma[k] + t * d[k]).collect();
            if let Ok(value) = recycled.value(&to_beta(&x)) {
                if value + penalty.value(lambda, &x) <= objective + 1e-2 * t * predicted {
                    if let Ok(e) = evaluate(&x) {
                        accepted = Some((x, e));
                        break;
                    }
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
                // On a draw bank the step may have been refused for a subject's coverage: those
                // subjects are reported for a redraw at their posteriors here.
                let full: Vec<f64> = (0..p).map(|k| gamma[k] + d[k]).collect();
                stalled
                    .lock()
                    .expect("the stalled subjects")
                    .extend(recycled.stalled_tails(&to_beta(&gamma), &to_beta(&full)));
                return Err(format!(
                    "no step along the proximal Newton direction decreased the penalized \
                     objective (predicted {predicted:.3e})"
                ));
            }
        }
    }
    Err(format!(
        "the proximal Newton iteration did not settle in {max_iterations} iterations"
    ))
}

/// The solutions at `new` penalties (descending) beside those already in `solved` (descending):
/// each starts from the solution at the nearest larger penalty (`start` where there is none). A
/// penalty below one with no fit is not solved: every smaller penalty frees the coefficients
/// further, and on PMX-CovEval each of them failed in turn after spending its whole line search
/// (the draws stop covering the subjects the near-unpenalized coefficients move); it is recorded
/// as not reached.
#[allow(clippy::too_many_arguments)]
fn extend_path(
    recycled: &dyn BankObjective,
    units: &[f64],
    penalty: &Penalty,
    solved: &[(f64, std::result::Result<PenalizedFit, String>)],
    new: &[f64],
    max_iterations: usize,
    start: &[f64],
    stalled: &std::sync::Mutex<Vec<crate::individual::TailSubject>>,
) -> Vec<(f64, std::result::Result<PenalizedFit, String>)> {
    let mut known: Vec<(f64, std::result::Result<PenalizedFit, String>)> = solved.to_vec();
    let mut out = Vec::with_capacity(new.len());
    for &lambda in new {
        // The nearest larger penalty: the last of the descending list above this one.
        let above = known.iter().rev().find(|(l, _)| *l > lambda);
        let fit = match above {
            Some((larger, Err(why))) => Err(if why.starts_with("not reached") {
                why.clone()
            } else {
                format!("not reached: the path stopped at lambda {larger:.6e}, which has no fit")
            }),
            other => {
                let from = other
                    .and_then(|(_, fit)| fit.as_ref().ok())
                    .map_or(start, |fit| fit.0.as_slice());
                penalized_fit(
                    recycled,
                    units,
                    penalty,
                    lambda,
                    from,
                    max_iterations,
                    stalled,
                )
            }
        };
        let position = known
            .iter()
            .position(|(l, _)| *l < lambda)
            .unwrap_or(known.len());
        known.insert(position, (lambda, fit.clone()));
        out.push((lambda, fit));
    }
    out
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
    let recycled_full = prepared.objective(&full);
    let recycled_full = recycled_full.as_ref();
    let p = columns.len();
    let free = recycled_full.dimension() - p;
    let mut units = request
        .coefficient_scale
        .units_of(recycled_full.dictionary(), recycled_full.columns())?;
    units.extend(std::iter::repeat_n(1.0, free));
    let layout = Penalty::new(dictionary, &columns).with_free(p, free);
    let zero_start = prepared.start(&full, None, &full);
    // AALASSO's weights from the full model on every subject; the group LASSO keeps its own.
    let adaptive = match request.weights {
        LassoWeights::GroupSize => None,
        LassoWeights::AdaptiveAdjusted => Some(
            crate::aalasso::from_full_model(recycled_full, prepared, &layout, &zero_start)
                .map_err(MantraError::Numerical)?,
        ),
        // ALASSO: the group LASSO first, by its own cross-validation.
        LassoWeights::Adaptive => {
            let first = lasso(
                bank,
                prepared,
                &LassoRequest {
                    weights: LassoWeights::GroupSize,
                    ..request.clone()
                },
                threads,
            )?;
            let chosen = first
                .lambda_chosen
                .and_then(|lambda| first.path.iter().find(|entry| entry.lambda == lambda))
                .and_then(|entry| entry.point.as_ref())
                .ok_or_else(|| {
                    MantraError::Numerical(format!(
                        "the first LASSO gives no draw ALASSO weights: {}",
                        first.failure.clone().unwrap_or_default()
                    ))
                })?;
            Some(crate::aalasso::from_lasso(
                dictionary,
                &units,
                &layout,
                chosen.lambda,
                &chosen.coefficients,
            ))
        }
    };
    let penalty = match &adaptive {
        Some(weights) => layout.with_weights(weights.blocks.clone()),
        None => layout.clone(),
    };
    // The smallest penalty that keeps every penalized group out, at the fit of the forced groups
    // alone (a penalty no smaller than the gradient can be).
    let forced_fit = penalized_fit(
        recycled_full,
        &units,
        &penalty,
        // Large enough to keep every penalized group out, and finite under the largest weight.
        f64::MAX
            / 4.0
            / penalty
                .weights
                .iter()
                .copied()
                .filter(|w| w.is_finite())
                .fold(1.0_f64, f64::max),
        &zero_start,
        request.max_iterations,
        &prepared.stalled,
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
    let coarse: Vec<f64> = (0..request.lambdas)
        .map(|k| {
            lambda_max
                * mantra_types::math::powf(
                    request.min_ratio,
                    k as f64 / (request.lambdas - 1) as f64,
                )
        })
        .collect();
    let group_ids = |beta: &[f64]| -> Vec<String> {
        penalty
            .blocks
            .iter()
            .zip(&penalty.block_group)
            .filter(|(block, &g)| g != usize::MAX && block.iter().any(|&k| beta[k] != 0.0))
            .map(|(_, &g)| dictionary.groups[g].id.clone())
            .collect()
    };
    // Cross-validation: each fold's surfaces tuned on its training subjects, the path refitted
    // there, each held-out subject scored at its own mapped location. A marginal bank's fold
    // refits its surfaces on the training subjects; a draw bank's subject terms read only their
    // own draws.
    let subjects = prepared.subjects;
    let folds = subject_folds(subjects, request.folds, request.fold_seed);
    let trainings: Vec<Vec<usize>> = folds
        .iter()
        .map(|held| (0..subjects).filter(|i| !held.contains(i)).collect())
        .collect();
    let fold_surfaces = mantra_exec::map_outer(
        mantra_exec::Axis::Candidate,
        threads,
        folds.len(),
        |f| -> Result<Option<(Surfaces, Support)>> {
            match prepared.surfaces {
                None => Ok(None),
                Some(_) => {
                    let surfaces = tuned_surfaces(
                        bank,
                        prepared.surface_request.primary,
                        &prepared.surface_request,
                        Some(&trainings[f]),
                        threads,
                    )?;
                    let support = Support::of(bank, &surfaces, &prepared.surface_request.support)?;
                    Ok(Some((surfaces, support)))
                }
            }
        },
    )?
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    type Solved = Vec<(f64, std::result::Result<PenalizedFit, String>)>;
    // Every penalty solved so far, descending: on every subject, and in each fold with the
    // held-out subjects' scores.
    let mut all: Solved = Vec::new();
    let mut in_fold: Vec<Solved> = vec![Vec::new(); folds.len()];
    let mut held_out: Vec<(f64, Vec<f64>, Vec<String>)> = Vec::new();
    let insert = |list: &mut Solved, entries: Solved| {
        for (lambda, fit) in entries {
            let position = list
                .iter()
                .position(|(l, _)| *l < lambda)
                .unwrap_or(list.len());
            list.insert(position, (lambda, fit));
        }
    };
    // Solves `new` penalties (descending) on every subject and in every fold, and scores them.
    let solve = |new: &[f64],
                 all: &mut Solved,
                 in_fold: &mut Vec<Solved>,
                 held_out: &mut Vec<(f64, Vec<f64>, Vec<String>)>|
     -> Result<()> {
        let on_all = extend_path(
            recycled_full,
            &units,
            &penalty,
            all,
            new,
            request.max_iterations,
            &zero_start,
            &prepared.stalled,
        );
        insert(all, on_all);
        let per_fold = mantra_exec::map_outer(
            mantra_exec::Axis::Candidate,
            threads,
            folds.len(),
            |f| -> (Solved, Vec<Vec<std::result::Result<f64, String>>>) {
                let (scorer, recycled) = match &fold_surfaces[f] {
                    Some((surfaces, support)) => (
                        prepared.objective_on(surfaces, support, &full, None),
                        prepared.objective_on(surfaces, support, &full, Some(trainings[f].clone())),
                    ),
                    None => (
                        prepared.objective_over(&full, None),
                        prepared.objective_over(&full, Some(trainings[f].clone())),
                    ),
                };
                let fits = extend_path(
                    recycled.as_ref(),
                    &units,
                    &penalty,
                    &in_fold[f],
                    new,
                    request.max_iterations,
                    &zero_start,
                    &prepared.stalled,
                );
                let scores = fits
                    .iter()
                    .map(|(_, fit)| {
                        folds[f]
                            .iter()
                            .map(|&i| {
                                let x = &fit.as_ref().map_err(|why| format!("fold {f}: {why}"))?.0;
                                // The marginal value for a subject averaged over nodes.
                                scorer
                                    .held_out(x, i)
                                    .ok_or_else(|| format!("fold {f}: subject {i} outside support"))
                            })
                            .collect()
                    })
                    .collect();
                (fits, scores)
            },
        )?;
        // Per penalty: every subject's held-out score in subject order.
        let mut rows: Vec<(Vec<f64>, Vec<String>)> =
            vec![(vec![f64::NAN; subjects], Vec::new()); new.len()];
        for (f, (fits, scores)) in per_fold.into_iter().enumerate() {
            insert(&mut in_fold[f], fits);
            for (l, row) in scores.iter().enumerate() {
                for (position, score) in row.iter().enumerate() {
                    match score {
                        Ok(value) => rows[l].0[folds[f][position]] = *value,
                        Err(why) => {
                            if !rows[l].1.contains(why) {
                                rows[l].1.push(why.clone())
                            }
                        }
                    }
                }
            }
        }
        for (&lambda, (scores, failures)) in new.iter().zip(rows) {
            let position = held_out
                .iter()
                .position(|(l, _, _)| *l < lambda)
                .unwrap_or(held_out.len());
            held_out.insert(position, (lambda, scores, failures));
        }
        Ok(())
    };
    // A penalty's total held-out score: none unless every subject has one.
    let total_of = |entry: &(f64, Vec<f64>, Vec<String>)| -> Option<f64> {
        entry.2.is_empty().then(|| entry.1.iter().sum::<f64>())
    };
    let best_of = |held_out: &[(f64, Vec<f64>, Vec<String>)]| -> Option<(f64, f64)> {
        held_out
            .iter()
            .filter_map(|entry| total_of(entry).map(|total| (entry.0, total)))
            .min_by(|a, b| a.1.total_cmp(&b.1).then(b.0.total_cmp(&a.0)))
    };
    let grid_record = match request.grid {
        LassoGrid::Fixed => {
            solve(&coarse, &mut all, &mut in_fold, &mut held_out)?;
            None
        }
        LassoGrid::Adaptive {
            patience,
            min_eps,
            max_penalties,
        } => {
            // The walk down the coarse grid, left once the score has risen `patience` times.
            let mut coarse_stop = "every_penalty";
            let (mut lowest, mut rises) = (f64::INFINITY, 0);
            let mut walked = 0;
            for &lambda in &coarse {
                solve(&[lambda], &mut all, &mut in_fold, &mut held_out)?;
                walked += 1;
                let entry = held_out
                    .iter()
                    .find(|(l, _, _)| *l == lambda)
                    .expect("the penalty");
                match total_of(entry) {
                    None => {
                        coarse_stop = "no_score";
                        break;
                    }
                    Some(total) if total < lowest => {
                        lowest = total;
                        rises = 0;
                    }
                    Some(_) => {
                        rises += 1;
                        if rises >= patience {
                            coarse_stop = "score_rose";
                            break;
                        }
                    }
                }
            }
            // Condense to the best penalty, expand at `eps` either side of it in `ln lambda`.
            let floor = lambda_max * request.min_ratio;
            let mut eps =
                -0.5 * mantra_types::math::ln(request.min_ratio) / (request.lambdas - 1) as f64;
            let mut cycles = Vec::new();
            let stop = loop {
                let Some((best, _)) = best_of(&held_out) else {
                    break "no_score";
                };
                if eps < min_eps {
                    break "eps_below_minimum";
                }
                if held_out.len() >= max_penalties {
                    break "budget";
                }
                let mut added: Vec<f64> = [eps, -eps]
                    .into_iter()
                    .map(|step| best * mantra_types::math::exp(step))
                    .filter(|&lambda| lambda <= lambda_max && lambda >= floor)
                    .filter(|&lambda| {
                        held_out
                            .iter()
                            .all(|(l, _, _)| (l / lambda - 1.0).abs() > 1e-9)
                    })
                    .collect();
                added.truncate(max_penalties - held_out.len());
                if !added.is_empty() {
                    solve(&added, &mut all, &mut in_fold, &mut held_out)?;
                }
                let after = best_of(&held_out).map(|(lambda, _)| lambda);
                cycles.push(GridCycle {
                    eps,
                    added,
                    best: after,
                });
                // A cycle that leaves the best penalty where it was halves the spacing.
                if after == Some(best) {
                    eps *= 0.5;
                }
            };
            Some(GridRecord {
                coarse: walked,
                coarse_stop: coarse_stop.into(),
                cycles,
                stop: stop.into(),
            })
        }
    };
    let n = all.len();
    let lambdas: Vec<f64> = all.iter().map(|(lambda, _)| *lambda).collect();
    let on_all: Vec<std::result::Result<PenalizedFit, String>> =
        all.into_iter().map(|(_, fit)| fit).collect();
    let scores: Vec<Vec<f64>> = held_out.iter().map(|(_, s, _)| s.clone()).collect();
    let failures: Vec<Vec<String>> = held_out.iter().map(|(_, _, f)| f.clone()).collect();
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
    let rule = request.rule.unwrap_or(match request.weights {
        LassoWeights::GroupSize => LambdaRule::OneSe,
        _ => LambdaRule::Min,
    });
    let chosen = best.map(|b| match rule {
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
                Ok((x, value, pen, iterations)) => (
                    Some(LassoPoint {
                        lambda: lambdas[l],
                        coefficients: x[..p].to_vec(),
                        active_groups: group_ids(x),
                        value: *value,
                        penalty: *pen,
                        iterations: *iterations,
                        shared: prepared.shared_values(x, p),
                        pareto: recycled_full.pareto_check(x),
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
    // PsN's cutoff on the final coefficients: a group below it everywhere is not selected.
    let cutoff = request.coefficient_cutoff.unwrap_or(match request.weights {
        LassoWeights::GroupSize => 0.0,
        _ => crate::aalasso::PSN_COEFFICIENT_CUTOFF,
    });
    let below_cutoff: Vec<String> = match &chosen_point {
        Some(point) if cutoff > 0.0 => penalty
            .blocks
            .iter()
            .zip(&penalty.block_group)
            .filter(|(block, &g)| {
                g != usize::MAX
                    && block.iter().any(|&k| point.coefficients[k] != 0.0)
                    && block
                        .iter()
                        .all(|&k| (units[k] * point.coefficients[k]).abs() <= cutoff)
            })
            .map(|(_, &g)| dictionary.groups[g].id.clone())
            .collect(),
        _ => Vec::new(),
    };
    let selected_groups: Vec<String> = chosen_point
        .as_ref()
        .map(|point| {
            point
                .active_groups
                .iter()
                .filter(|id| !below_cutoff.contains(id))
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    let selected = chosen_point.as_ref().map(|_| {
        let structure: Structure = dictionary
            .groups
            .iter()
            .enumerate()
            .map(|(g, group)| {
                if selected_groups.contains(&group.id) {
                    full[g]
                } else {
                    0
                }
            })
            .collect();
        dictionary.label(&structure)
    });
    let mut path_entries_tails: Vec<crate::individual::TailSubject> = path_entries
        .iter()
        .filter_map(|entry| entry.point.as_ref())
        .filter_map(|point| point.pareto.as_ref())
        .flat_map(|check| check.over.iter().cloned())
        .collect();
    // The subjects whose coverage refused a step of the path, on every subject or in a fold.
    path_entries_tails.extend(prepared.take_stalled());
    Ok(LassoReport {
        schema_version: POSTRE_LASSO_SCHEMA.into(),
        maturity: MATURITY.into(),
        bank_digest: prepared.digest.clone(),
        objective: prepared.objective_name().into(),
        request: request.clone(),
        coefficient_labels: dictionary.coefficient_labels(&columns),
        units: units[..p].to_vec(),
        unpenalized: penalty
            .block_group
            .iter()
            .zip(&penalty.weights)
            .filter(|(&g, w)| **w == 0.0 && g != usize::MAX)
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
        tails: path_entries_tails,
        redraws: Vec::new(),
        rule,
        grid: grid_record,
        below_cutoff,
        aalasso: adaptive.map(|weights| weights.record),
        note: if prepared.exact.is_some() {
            format!(
                "{EXACT_NOTE} The LASSO's coefficients are shrunk: refit the selected structure \
                 for its estimates."
            )
        } else {
            "The penalty is on the recycled objective, the shared axes unpenalized and every \
               other coordinate held at the base fit; \
               the selected groups carry no post-selection p-value, and the LASSO's coefficients \
               are shrunk: refit the selected structure for its estimates."
                .into()
        },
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
        assert_eq!(lasso.rule, None);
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
