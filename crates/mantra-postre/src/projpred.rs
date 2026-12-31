//! Projection predictive selection on a draw bank (`docs/postre.md` section 7c, "Projection
//! predictive selection"; `mantra postre projpred`, `mantra.postre-projpred/v1alpha1`).
//!
//! The procedure is projpred's (Piironen, Paasiniemi and Vehtari 2020), on the bank's objective
//! with no model refit:
//!
//! - **Reference.** The full structure's posterior under a declared prior on the coefficients,
//!   every location and Omega free and unpenalized beside them: a Gaussian prior's mode with
//!   Laplace draws (`gaussian`); the same with each group's scale by type-II maximum Laplace
//!   evidence (`ard`, MacKay's fixed point); the same with one scale chosen by subject-fold
//!   cross-validation (`cv_gaussian`); or the grouped regularized horseshoe sampled by NUTS
//!   (`horseshoe`). A draw is the whole argument `[beta; theta; Omega's coordinates]`. Omega's
//!   log-Cholesky coordinates carry a declared weak Gaussian prior about the base fit's
//!   (`omega_scale`, 1 by default, null for none), which makes the reference a proper posterior
//!   where a fold's subjects do not inform a variance.
//! - **Projection.** A reference draw says each subject's individual parameters are
//!   `N(mu_R,i, Omega_R)`. A structure `S` says `N(theta + X_S,i beta, Omega_S)`. The observation
//!   model given the individual parameters is the same under both, so the Kullback-Leibler
//!   divergence between their joint laws of the individual parameters and the outcomes is that
//!   between the two Gaussians, summed over the subjects. Its minimizer is in closed form by
//!   alternation: generalized least squares of the reference's locations on `S`'s columns, and
//!   `Omega_S = Omega_R + mean residual outer product`, restricted to Omega's blocks. No
//!   objective is evaluated, and the divergence at the minimum is
//!   `(N / 2) (ln det Omega_S - ln det Omega_R)`.
//! - **Search.** One forward path from the forced-only structure: each step raises the one group
//!   by one form whose projection has the smallest mean divergence over the search draws.
//! - **Size.** Subject folds: in each, the reference is refitted on the training subjects, the
//!   path is searched again from its draws, and each size's projected draws score the held-out
//!   subjects by the bank's own terms (a mixture over the draws). The selected size is the
//!   smallest whose held-out score is within `se_multiplier` standard errors of the reference's,
//!   by their paired subject-by-subject difference.
//! - **Reference gate.** Where the reference does not predict better than the forced-only
//!   structure by that margin, the forced-only structure is selected.
//!
//! No selected structure carries a post-selection p-value.

use mantra_engine::chain_diagnostics::{ess_bulk, ess_tail, rank_normalized_r_hat};
use mantra_engine::KeyedRng;
use mantra_fit::population_prior::{ShrinkageFamily, ShrinkagePrior};
use mantra_fit::posterior_sampling::nuts::{run_chains, ChainSchedule, NutsSettings, Potential};
use mantra_model::cholesky;
use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::candidates::{Column, Dictionary, Structure};
use crate::individual::{IndividualBank, IndividualObjective, OmegaLayout, TailSubject};
use crate::methods::{fit_structure_traced, Prepared};
use crate::objective::{BankObjective, RecycledEvaluation, SupportExit};
use crate::reference::{log_half_cauchy_of_log, CoefficientDiagnostics, CoefficientScale};
use crate::MATURITY;

pub const POSTRE_PROJPRED_SCHEMA: &str = "mantra.postre-projpred/v1alpha1";
pub const PROJECTION_METHOD: &str = "drawwise_projection(latent_gaussian_kl)";
pub const DRAW_MAP_GAUSSIAN: &str = "draw_map(gaussian_group)";
pub const DRAW_MAP_ARD: &str = "draw_map(ard_group)";
pub const DRAW_MAP_CV_GAUSSIAN: &str = "draw_map(cv_gaussian_group)";
pub const DRAW_POSTERIOR_HORSESHOE: &str = "draw_posterior(grouped_regularized_horseshoe)";
/// A sampled reference under a declared shrinkage family (issue #379): `draw_posterior(<family>)`.
pub fn draw_posterior_name(family: &ShrinkageFamily) -> String {
    format!("draw_posterior({})", family.name())
}

const RUN: &str = "postre-projpred";
/// A group's precision at or above this, in its standardized units, is pruned.
const ARD_PRUNED: f64 = 1e10;
const ARD_TOLERANCE: f64 = 1e-4;

/// The projection predictive section of a PostRe request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProjpredRequest {
    pub reference: DrawReference,
    pub seed: u64,
    /// Reference draws kept.
    #[serde(default = "default_draws")]
    pub draws: usize,
    /// Of them, how many the path search reads (evenly thinned).
    #[serde(default = "default_search_draws")]
    pub search_draws: usize,
    /// And how many a held-out score's mixture reads.
    #[serde(default = "default_prediction_draws")]
    pub prediction_draws: usize,
    /// The unit a prior scale is declared in.
    #[serde(default = "default_scale_unit")]
    pub coefficient_scale: CoefficientScale,
    #[serde(default = "default_folds")]
    pub folds: usize,
    pub fold_seed: u64,
    /// A size is adequate where its held-out score is within this many standard errors of the
    /// paired difference from the reference's.
    #[serde(default = "one")]
    pub se_multiplier: f64,
    #[serde(default = "yes")]
    pub reference_gate: bool,
    /// What a size's held-out score is held against: the reference's (projpred's default), or
    /// the best size's on the path.
    #[serde(default)]
    pub baseline: Baseline,
    /// The most steps the path takes; to the full structure where absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_terms: Option<usize>,
    /// The trust region's budget for a reference fit.
    #[serde(default = "default_iterations")]
    pub max_iterations: usize,
    /// The standard deviation of a Gaussian prior on each of Omega's log-Cholesky coordinates
    /// about the base fit's, in every reference fit; none where null. With none, a variance the
    /// subjects of a fold do not inform has no mode and the fold's reference is a named failure.
    #[serde(default = "default_omega_scale")]
    pub omega_scale: Option<f64>,
    /// Keep the reference's draws in its record (issue #379): the arguments the projection
    /// reads, and a declared shrinkage reference's hyperparameters at each.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub retain_reference_draws: bool,
    /// Fit the reference and stop (issue #379): no projection, path or fold is run, and the
    /// report says so. For a study that reads the reference's posterior alone.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reference_only: bool,
}

/// The yardstick of a size's held-out score.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Baseline {
    /// The fold-refitted reference, behind the reference gate.
    #[default]
    Reference,
    /// The size of the path with the lowest held-out score. The forced-only structure is on the
    /// path, so no gate is read: a reference that predicts worse than its own projections still
    /// orders the path.
    Best,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DrawReference {
    /// `beta_k u_k ~ N(0, scale^2)`.
    Gaussian { scale: f64 },
    /// One scale per group, by type-II maximum Laplace evidence from `initial_scale`.
    Ard {
        #[serde(default = "one")]
        initial_scale: f64,
        #[serde(default = "default_ard_rounds")]
        max_rounds: usize,
    },
    /// One scale of `scales`, the one with the lowest subject-fold held-out score at the mode.
    CvGaussian { scales: Vec<f64> },
    /// The grouped regularized horseshoe, by NUTS.
    Horseshoe {
        global_scale: f64,
        slab_scale: f64,
        #[serde(default = "default_chains")]
        chains: usize,
        #[serde(default = "default_warmup")]
        warmup: usize,
        #[serde(default = "default_warmup")]
        samples_per_chain: usize,
        #[serde(default = "horseshoe_nuts")]
        nuts: NutsSettings,
    },
    /// A declared grouped shrinkage prior by NUTS (issue #379): the regularized horseshoe with
    /// declared scale laws and slab, or the Bayesian group LASSO, the same density a direct fit's
    /// population-prior factor reads (`mantra_fit::population_prior::ShrinkagePrior`), over the
    /// full structure's groups in the request's coefficient units. Its hyperparameters are
    /// sampled, summarized and held to the qualification rule with the coefficients.
    Shrinkage {
        prior: ShrinkageFamily,
        #[serde(default = "default_chains")]
        chains: usize,
        #[serde(default = "default_warmup")]
        warmup: usize,
        #[serde(default = "default_warmup")]
        samples_per_chain: usize,
        #[serde(default = "horseshoe_nuts")]
        nuts: NutsSettings,
    },
}

fn default_draws() -> usize {
    400
}
fn default_search_draws() -> usize {
    20
}
fn default_prediction_draws() -> usize {
    100
}
fn default_scale_unit() -> CoefficientScale {
    CoefficientScale::PerColumnSd
}
fn default_folds() -> usize {
    5
}
fn one() -> f64 {
    1.0
}
fn yes() -> bool {
    true
}
fn default_iterations() -> usize {
    crate::aalasso::FULL_FIT_ITERATIONS
}
fn default_omega_scale() -> Option<f64> {
    Some(1.0)
}
fn default_ard_rounds() -> usize {
    100
}
fn default_chains() -> usize {
    4
}
fn default_warmup() -> usize {
    500
}
fn horseshoe_nuts() -> NutsSettings {
    NutsSettings {
        target_acceptance: 0.95,
        ..NutsSettings::default()
    }
}

impl ProjpredRequest {
    pub fn validate(&self) -> Result<()> {
        let refuse = |message: &str| Err(MantraError::Validation(message.into()));
        if self.draws == 0 || self.search_draws == 0 || self.prediction_draws == 0 {
            return refuse("projpred reads at least one reference, search and prediction draw");
        }
        if self.folds < 2 {
            return refuse("projpred's size is chosen over at least two subject folds");
        }
        if !(self.se_multiplier >= 0.0 && self.se_multiplier.is_finite()) {
            return refuse("projpred's standard-error multiplier is a nonnegative number");
        }
        if self.max_iterations == 0 {
            return refuse("a reference fit needs at least one iteration");
        }
        if self
            .omega_scale
            .is_some_and(|s| !(s.is_finite() && s > 0.0))
        {
            return refuse("Omega's prior scale is positive, or null for no prior");
        }
        let positive = |v: f64| v.is_finite() && v > 0.0;
        match &self.reference {
            DrawReference::Gaussian { scale } if !positive(*scale) => {
                refuse("a Gaussian reference's scale is positive")
            }
            DrawReference::Ard {
                initial_scale,
                max_rounds,
            } if !positive(*initial_scale) || *max_rounds == 0 => {
                refuse("an ARD reference has a positive initial scale and at least one round")
            }
            DrawReference::CvGaussian { scales }
                if scales.is_empty() || scales.iter().any(|s| !positive(*s)) =>
            {
                refuse("a cross-validated Gaussian reference names at least one positive scale")
            }
            DrawReference::Horseshoe {
                global_scale,
                slab_scale,
                chains,
                samples_per_chain,
                ..
            } if !positive(*global_scale)
                || !positive(*slab_scale)
                || *chains == 0
                || *samples_per_chain == 0 =>
            {
                refuse("a horseshoe reference has positive scales, a chain and a draw per chain")
            }
            DrawReference::Shrinkage {
                chains,
                samples_per_chain,
                ..
            } if *chains == 0 || *samples_per_chain == 0 => {
                refuse("a sampled reference has a chain and a draw per chain")
            }
            _ => Ok(()),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The report
// ---------------------------------------------------------------------------------------------

/// A group's prior scale in a reference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupScale {
    pub group: String,
    /// The prior standard deviation of the group's standardized coefficients; absent where the
    /// evidence pruned the group.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    pub pruned: bool,
    /// An ARD reference's count of the group's coefficients the bank determines,
    /// `gamma_g = sum_k (1 - alpha_g u_k^2 Sigma_kk)`, at its last round; at the fixed point
    /// `scale^2 gamma_g` is the group's summed squared standardized coefficients.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub determined: Option<f64>,
}

/// One scale of a cross-validated Gaussian reference's grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScaleScore {
    pub scale: f64,
    /// The held-out score summed over the subjects, at each fold's mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<String>,
}

/// A reference's retained draws: the draws its projections read, in order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RetainedDraws {
    /// The coordinates of each draw: the coefficients, then every sampled nuisance coordinate.
    pub labels: Vec<String>,
    pub draws: Vec<Vec<f64>>,
    /// A declared shrinkage reference's hyperparameters, each on its log scale, and their
    /// values at each draw.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hyperparameters: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub auxiliary: Vec<Vec<f64>>,
}

/// One group's shrinkage under a sampled reference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupShrinkage {
    pub group: String,
    /// The posterior mean and 5%/95% quantiles of the group's prior scale `s_g`.
    pub scale_mean: f64,
    pub scale_q05: f64,
    pub scale_q95: f64,
    /// The posterior mean of `1 / (1 + s_g^2)`.
    pub kappa_mean: f64,
}

/// What a reference fit reports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DrawReferenceRecord {
    pub objective: String,
    pub labels: Vec<String>,
    /// The mode (a MAP arm) or the posterior mean (the horseshoe) of the coefficients.
    pub point: Vec<f64>,
    pub point_kind: String,
    /// The bank's objective at the point.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_value: Option<f64>,
    pub draws: usize,
    /// Laplace draws outside the draws' coverage, dropped.
    pub draws_out_of_support: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub group_scales: Vec<GroupScale>,
    /// The prior standard deviation of Omega's log-Cholesky coordinates about the base fit's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub omega_scale: Option<f64>,
    /// An ARD reference's rounds, and whether its scales settled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ard_rounds: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scale_grid: Vec<ScaleScore>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<CoefficientDiagnostics>,
    /// A declared shrinkage reference's sampled hyperparameters, each on its log scale (issue
    /// #379), with the same diagnostics as the coefficients.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hyperparameters: Vec<CoefficientDiagnostics>,
    /// Per group, the posterior mean of the shrinkage factor `kappa_g = 1 / (1 + s_g^2)` of its
    /// standardized coefficients' prior scale `s_g`: near one where the group is shrunk to zero,
    /// near zero where it is left alone. A summary of the prior's scales, not a selection.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shrinkage: Vec<GroupShrinkage>,
    /// The reference's draws, where the request retains them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retained: Option<RetainedDraws>,
    /// What the reference did with every coordinate that is not a candidate coefficient.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nuisance: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub divergences: Option<usize>,
    pub qualified: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unqualified_because: Vec<String>,
}

/// One size of the path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PathStep {
    pub size: usize,
    pub structure: Vec<usize>,
    pub label: String,
    pub coefficients: usize,
    /// The group this step raised.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub added: Option<String>,
    /// The mean divergence from the reference over the search draws, in nats.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_divergence: Option<f64>,
    /// Search draws with no projection (singular normal equations).
    pub failed_draws: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out_score: Option<f64>,
    /// The score minus the reference's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out_difference: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out_difference_se: Option<f64>,
    /// The score minus the best size's, and that paired difference's standard error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub difference_from_best: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub difference_from_best_se: Option<f64>,
    /// Folds whose own path holds this structure at this size.
    pub folds_agreeing: usize,
    /// Held-out terms a projected draw had no value for (kept in the mixture's denominator).
    pub held_out_draws_without_term: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unscored_because: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProjpredGate {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin: Option<f64>,
    pub passed: bool,
}

/// A coefficient of the selected structure over its projected draws.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProjectedCoefficient {
    pub label: String,
    pub mean: f64,
    pub sd: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProjpredReport {
    pub schema_version: String,
    pub maturity: String,
    pub bank_digest: String,
    pub objective: String,
    pub method: String,
    pub dictionary: Dictionary,
    pub reference: DrawReferenceRecord,
    pub folds: Vec<Vec<usize>>,
    pub path: Vec<PathStep>,
    /// The fold-refitted reference's held-out score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_held_out_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_gate: Option<ProjpredGate>,
    /// The size of `path` with the lowest held-out score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_size: Option<usize>,
    /// The smallest size within the margin of the best size's score, whatever the declared
    /// baseline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_by_best: Option<usize>,
    /// And the smallest within the margin of the reference's, behind the gate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_by_reference: Option<usize>,
    pub baseline: Baseline,
    /// The selected size of `path` under the declared baseline; absent where no size was scored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_size: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub selected_groups: Vec<String>,
    /// The selected structure's coefficients over the reference draws' projections.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub projected: Vec<ProjectedCoefficient>,
    /// Why there is no selection, or what a fold could not do.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<String>,
    /// Choices made on every subject, outside the folds.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fold_leakage: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tails: Vec<TailSubject>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub redraws: Vec<crate::individual::RedrawRound>,
    pub note: String,
}

const NOTE: &str = "The reference and every projection are of the bank's importance estimate of \
the marginal likelihood, with the residual parameters held at the base fit. The projection is \
the Kullback-Leibler projection of the individual parameters' Gaussian law; a held-out score is \
a mixture over projected draws. No structure carries a post-selection p-value.";

// ---------------------------------------------------------------------------------------------
// The reference
// ---------------------------------------------------------------------------------------------

/// The bank's objective plus a Gaussian prior on its coefficients.
struct WithPrior<'a, 'b> {
    inner: &'a IndividualObjective<'b>,
    /// One precision per coordinate of the argument (zero: no prior), about `centre`.
    precision: &'a [f64],
    centre: &'a [f64],
}

impl WithPrior<'_, '_> {
    fn prior(&self, x: &[f64]) -> f64 {
        0.5 * self
            .precision
            .iter()
            .zip(x.iter().zip(self.centre))
            .map(|(w, (b, c))| w * (b - c) * (b - c))
            .sum::<f64>()
    }
}

impl BankObjective for WithPrior<'_, '_> {
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }
    fn coefficients(&self) -> usize {
        self.inner.coefficients()
    }
    fn evaluate(&self, x: &[f64]) -> std::result::Result<RecycledEvaluation, SupportExit> {
        let mut e = self.inner.evaluate(x)?;
        e.value += self.prior(x);
        for (k, w) in self.precision.iter().enumerate() {
            e.gradient[k] += w * (x[k] - self.centre[k]);
            e.hessian[k][k] += w;
        }
        Ok(e)
    }
    fn value(&self, x: &[f64]) -> std::result::Result<f64, SupportExit> {
        self.inner
            .evaluate_gradient(x)
            .map(|(value, _)| value + self.prior(x))
    }
    fn held_out(&self, x: &[f64], i: usize) -> Option<f64> {
        self.inner.held_out(x, i)
    }
    fn columns(&self) -> &[Column] {
        &self.inner.columns
    }
    fn dictionary(&self) -> &Dictionary {
        self.inner.dictionary
    }
    fn pareto_check(&self, x: &[f64]) -> Option<crate::individual::ParetoCheck> {
        Some(self.inner.pareto_check(x))
    }
    fn stalled_tails(&self, at: &[f64], trial: &[f64]) -> Vec<TailSubject> {
        BankObjective::stalled_tails(self.inner, at, trial)
    }
}

/// What every reference fit and projection reads.
struct Context<'a> {
    prepared: &'a Prepared,
    bank: &'a IndividualBank,
    request: &'a ProjpredRequest,
    full: Structure,
    /// The full structure's columns, their units, and each one's group among `groups`.
    columns: Vec<Column>,
    units: Vec<f64>,
    group_of: Vec<usize>,
    /// The dictionary groups the full structure holds, in column order.
    groups: Vec<usize>,
    /// Omega's block of each effect.
    blocks: Vec<usize>,
    /// The prior on the argument's coordinates after the coefficients: each one's precision
    /// (zero: none) about the base fit's value.
    nuisance_precision: Vec<f64>,
    /// The priors' centre: zero for a coefficient, the base fit's value after them.
    centre: Vec<f64>,
}

impl Context<'_> {
    fn q(&self) -> usize {
        self.bank.effect_count()
    }

    fn objective<'s>(
        &'s self,
        structure: &[usize],
        subjects: Option<&[usize]>,
    ) -> IndividualObjective<'s> {
        let objective = IndividualObjective::new(
            self.bank,
            &self.prepared.dictionary,
            structure,
            self.prepared.order,
        );
        match subjects {
            Some(subjects) => objective.over(subjects.to_vec()),
            None => objective,
        }
    }

    /// Each coefficient's precision from each group's precision in standardized units.
    fn precision(&self, group_precision: &[f64]) -> Vec<f64> {
        self.units
            .iter()
            .zip(&self.group_of)
            .map(|(u, &g)| group_precision[g] * u * u)
            .chain(self.nuisance_precision.iter().copied())
            .collect()
    }
}

/// A fitted reference: its point and draws as whole arguments of the full structure's objective.
struct Fitted {
    point: Vec<f64>,
    draws: Vec<Vec<f64>>,
    record: DrawReferenceRecord,
}

/// A mode: the argument, the penalized Hessian there and the bank's objective.
type Mode = (Vec<f64>, Vec<Vec<f64>>, f64);

/// The mode of the objective plus the prior.
fn map_fit(
    ctx: &Context<'_>,
    objective: &IndividualObjective<'_>,
    precision: &[f64],
    start: &[f64],
) -> std::result::Result<Mode, String> {
    fit_from_starts(ctx, objective, precision, start, false)
}

/// The mode of the objective plus the prior, searched from `start` and, where that search has no
/// stationary point, from the base fit with every coefficient at zero: a followed full model's
/// fit is far from a tightly penalized mode, and the trust region can leave the draws' coverage
/// on the way. With `loose`, a search that ran out of iterations gives the point it stopped at
/// (an intermediate round of ARD, whose last fit is not loose).
fn fit_from_starts(
    ctx: &Context<'_>,
    objective: &IndividualObjective<'_>,
    precision: &[f64],
    start: &[f64],
    loose: bool,
) -> std::result::Result<Mode, String> {
    let penalized = WithPrior {
        inner: objective,
        precision,
        centre: &ctx.centre,
    };
    let mode = |x: Vec<f64>| -> std::result::Result<Mode, String> {
        let at = penalized
            .evaluate(&x)
            .map_err(|_| "the mode is outside the draws' coverage".to_string())?;
        let unpenalized = at.value - penalized.prior(&x);
        Ok((x, at.hessian, unpenalized))
    };
    let mut stalls = Vec::new();
    for from in [start, ctx.centre.as_slice()] {
        if !stalls.is_empty() && from == start {
            break;
        }
        match fit_structure_traced(
            &penalized,
            from,
            ctx.request.max_iterations,
            Some(ctx.prepared),
        ) {
            Ok(fit) => {
                let mut x = fit.coefficients;
                x.extend(fit.shared.iter().map(|value| value.value));
                return mode(x);
            }
            Err(stall) => {
                if let (true, true, Some(at)) = (loose, stall.budget, &stall.at) {
                    return mode(at.clone());
                }
                stalls.push(stall);
            }
        }
    }
    for stall in &stalls {
        ctx.prepared.record_stall(&ctx.full, stall);
    }
    let reasons: Vec<&str> = stalls.iter().map(|stall| stall.why.as_str()).collect();
    Err(reasons.join("; from the base fit: "))
}

/// Laplace draws at `point` under `hessian`, those outside the draws' coverage dropped.
fn laplace_draws(
    ctx: &Context<'_>,
    objective: &IndividualObjective<'_>,
    point: &[f64],
    hessian: &[Vec<f64>],
    stream: &str,
) -> std::result::Result<(Vec<Vec<f64>>, usize), String> {
    let lower = cholesky(hessian).map_err(|error| {
        format!("the reference's Hessian at its mode is not positive definite: {error}")
    })?;
    let mut draws = Vec::new();
    let mut outside = 0;
    for d in 0..ctx.request.draws {
        let mut rng = KeyedRng::new(ctx.request.seed, Some(RUN), d, stream, "laplace_draw");
        let normal: Vec<f64> = (0..point.len())
            .map(|_| rng.sample_standard_normal())
            .collect();
        let shift = mantra_engine::solve_cholesky_transpose_back_substitution(&lower, &normal)
            .map_err(|e| e.to_string())?;
        let draw: Vec<f64> = point.iter().zip(&shift).map(|(a, b)| a + b).collect();
        if objective.evaluate_gradient(&draw).is_ok() {
            draws.push(draw);
        } else {
            outside += 1;
        }
    }
    Ok((draws, outside))
}

fn record_of(ctx: &Context<'_>, name: &str, kind: &str, point: &[f64]) -> DrawReferenceRecord {
    DrawReferenceRecord {
        objective: name.into(),
        labels: ctx.prepared.dictionary.coefficient_labels(&ctx.columns),
        point: point[..ctx.columns.len()].to_vec(),
        point_kind: kind.into(),
        objective_value: None,
        draws: 0,
        draws_out_of_support: 0,
        group_scales: Vec::new(),
        omega_scale: ctx.request.omega_scale,
        ard_rounds: None,
        scale_grid: Vec::new(),
        diagnostics: Vec::new(),
        hyperparameters: Vec::new(),
        shrinkage: Vec::new(),
        retained: None,
        nuisance: None,
        divergences: None,
        qualified: true,
        unqualified_because: Vec::new(),
    }
}

fn group_scales(ctx: &Context<'_>, group_precision: &[f64]) -> Vec<GroupScale> {
    ctx.groups
        .iter()
        .zip(group_precision)
        .map(|(&g, &alpha)| {
            let pruned = alpha >= ARD_PRUNED;
            GroupScale {
                group: ctx.prepared.dictionary.groups[g].id.clone(),
                scale: (!pruned).then(|| 1.0 / alpha.sqrt()),
                pruned,
                determined: None,
            }
        })
        .collect()
}

/// A Gaussian reference at the groups' precisions.
fn gaussian(
    ctx: &Context<'_>,
    objective: &IndividualObjective<'_>,
    group_precision: &[f64],
    start: &[f64],
    stream: &str,
    name: &str,
) -> std::result::Result<Fitted, String> {
    let precision = ctx.precision(group_precision);
    let (point, hessian, value) = map_fit(ctx, objective, &precision, start)?;
    let (draws, outside) = laplace_draws(ctx, objective, &point, &hessian, stream)?;
    let mut record = record_of(ctx, name, "mode", &point);
    record.objective_value = Some(value);
    record.draws = draws.len();
    record.draws_out_of_support = outside;
    record.group_scales = group_scales(ctx, group_precision);
    if draws.is_empty() {
        record.qualified = false;
        record
            .unqualified_because
            .push("no Laplace draw is inside the draws' coverage".into());
    }
    Ok(Fitted {
        point,
        draws,
        record,
    })
}

/// Type-II maximum Laplace evidence over the groups' precisions (MacKay's fixed point):
/// `alpha_g = gamma_g / sum_k (u_k beta_k)^2`, `gamma_g = sum_k (1 - alpha_g u_k^2 Sigma_kk)`,
/// `Sigma` the coefficients' block of the inverse Hessian at the mode.
fn ard(
    ctx: &Context<'_>,
    objective: &IndividualObjective<'_>,
    initial_scale: f64,
    max_rounds: usize,
    start: &[f64],
    stream: &str,
) -> std::result::Result<Fitted, String> {
    let mut alpha = vec![1.0 / (initial_scale * initial_scale); ctx.groups.len()];
    let mut x = start.to_vec();
    let mut rounds = 0;
    let mut settled = false;
    let mut determined = vec![None; alpha.len()];
    while rounds < max_rounds {
        rounds += 1;
        let precision = ctx.precision(&alpha);
        let (point, hessian, _) = fit_from_starts(ctx, objective, &precision, &x, true)?;
        x = point;
        let lower = cholesky(&hessian).map_err(|error| {
            format!("the ARD reference's Hessian is not positive definite: {error}")
        })?;
        let covariance = mantra_engine::prior_whitening::inverse_from_cholesky(&lower)
            .map_err(|e| e.to_string())?;
        let mut change: f64 = 0.0;
        for g in 0..alpha.len() {
            if alpha[g] >= ARD_PRUNED {
                continue;
            }
            let (mut gamma, mut norm) = (0.0, 0.0);
            for (k, u) in ctx.units.iter().enumerate() {
                if ctx.group_of[k] == g {
                    gamma += 1.0 - alpha[g] * u * u * covariance[k][k];
                    norm += (u * x[k]) * (u * x[k]);
                }
            }
            determined[g] = Some(gamma);
            let next = if gamma <= 0.0 || norm <= gamma / ARD_PRUNED {
                ARD_PRUNED
            } else {
                gamma / norm
            };
            change = change.max((math::ln(next) - math::ln(alpha[g])).abs());
            alpha[g] = next;
        }
        if change < ARD_TOLERANCE {
            settled = true;
            break;
        }
    }
    let mut fitted = gaussian(ctx, objective, &alpha, &x, stream, DRAW_MAP_ARD)?;
    fitted.record.ard_rounds = Some(rounds);
    for (group, gamma) in fitted.record.group_scales.iter_mut().zip(determined) {
        group.determined = gamma.filter(|_| !group.pruned);
    }
    if !settled {
        fitted.record.qualified = false;
        fitted.record.unqualified_because.push(format!(
            "the groups' scales had not settled after {rounds} round(s)"
        ));
    }
    Ok(fitted)
}

/// The horseshoe's potential over `[beta~ (p); theta and Omega (r); ln tau; ln lambda_g (G)]`.
pub struct Horseshoe<'a, 'b> {
    objective: &'a IndividualObjective<'b>,
    group_of: Vec<usize>,
    units: Vec<f64>,
    groups: usize,
    global_scale: f64,
    slab_scale: f64,
    /// A Gaussian prior on the coordinates after the coefficients: precisions and centres.
    nuisance: Option<(Vec<f64>, Vec<f64>)>,
}

impl<'a, 'b> Horseshoe<'a, 'b> {
    /// The same potential with a Gaussian prior of `precision` about `centre` on each coordinate
    /// after the coefficients.
    pub fn with_nuisance_prior(mut self, precision: Vec<f64>, centre: Vec<f64>) -> Self {
        assert_eq!(precision.len(), self.nuisance());
        assert_eq!(centre.len(), self.nuisance());
        self.nuisance = Some((precision, centre));
        self
    }
}

/// The horseshoe potential over `objective`'s argument, each coefficient's group in the order
/// its columns first appear and its prior in units `units`.
pub fn horseshoe_potential<'a, 'b>(
    objective: &'a IndividualObjective<'b>,
    units: Vec<f64>,
    global_scale: f64,
    slab_scale: f64,
) -> Horseshoe<'a, 'b> {
    let mut order: Vec<usize> = Vec::new();
    let group_of: Vec<usize> = objective
        .columns
        .iter()
        .map(|c| match order.iter().position(|g| *g == c.group) {
            Some(k) => k,
            None => {
                order.push(c.group);
                order.len() - 1
            }
        })
        .collect();
    assert_eq!(units.len(), group_of.len());
    Horseshoe {
        objective,
        group_of,
        units,
        groups: order.len(),
        global_scale,
        slab_scale,
        nuisance: None,
    }
}

impl Horseshoe<'_, '_> {
    fn nuisance(&self) -> usize {
        self.objective.dimension() - self.group_of.len()
    }

    /// The objective's argument at `q`, each group's `r_g` and `w_g`.
    fn argument(&self, q: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (p, r) = (self.group_of.len(), self.nuisance());
        let tau = math::exp(q[p + r]);
        let c2 = self.slab_scale * self.slab_scale;
        let mut scale = Vec::with_capacity(self.groups);
        let mut w = Vec::with_capacity(self.groups);
        for g in 0..self.groups {
            let lambda = math::exp(q[p + r + 1 + g]);
            let t2l2 = tau * tau * lambda * lambda;
            scale.push(tau * lambda * (c2 / (c2 + t2l2)).sqrt());
            w.push(c2 / (c2 + t2l2));
        }
        let mut x: Vec<f64> = (0..p)
            .map(|k| q[k] * scale[self.group_of[k]] / self.units[k])
            .collect();
        x.extend_from_slice(&q[p..p + r]);
        (x, scale, w)
    }
}

impl Potential for Horseshoe<'_, '_> {
    fn dimension(&self) -> usize {
        self.objective.dimension() + 1 + self.groups
    }

    fn potential_with_gradient(&self, q: &[f64]) -> Result<(f64, Vec<f64>)> {
        let (p, r) = (self.group_of.len(), self.nuisance());
        let (x, scale, w) = self.argument(q);
        // Outside the draws' coverage the bank has no density: a rejection.
        let Ok((value, dx)) = self.objective.evaluate_gradient(&x) else {
            return Ok((f64::INFINITY, vec![0.0; q.len()]));
        };
        let mut gradient = vec![0.0; q.len()];
        let mut potential = value;
        for k in 0..p {
            let g = self.group_of[k];
            potential += 0.5 * q[k] * q[k];
            gradient[k] = dx[k] * scale[g] / self.units[k] + q[k];
            let through = dx[k] * x[k] * w[g];
            gradient[p + r] += through;
            gradient[p + r + 1 + g] += through;
        }
        gradient[p..p + r].copy_from_slice(&dx[p..p + r]);
        if let Some((precision, centre)) = &self.nuisance {
            for a in 0..r {
                let d = q[p + a] - centre[a];
                potential += 0.5 * precision[a] * d * d;
                gradient[p + a] += precision[a] * d;
            }
        }
        let (log_tau, d_tau) = log_half_cauchy_of_log(q[p + r], self.global_scale);
        potential -= log_tau;
        gradient[p + r] -= d_tau;
        for g in 0..self.groups {
            let (log_lambda, d_lambda) = log_half_cauchy_of_log(q[p + r + 1 + g], 1.0);
            potential -= log_lambda;
            gradient[p + r + 1 + g] -= d_lambda;
        }
        Ok((potential, gradient))
    }
}

#[allow(clippy::too_many_arguments)]
fn horseshoe(
    ctx: &Context<'_>,
    objective: &IndividualObjective<'_>,
    global_scale: f64,
    slab_scale: f64,
    chains: usize,
    warmup: usize,
    samples_per_chain: usize,
    nuts: &NutsSettings,
    start: &[f64],
    stream: &str,
    threads: Option<usize>,
) -> std::result::Result<Fitted, String> {
    let p = ctx.columns.len();
    let potential = horseshoe_potential(objective, ctx.units.clone(), global_scale, slab_scale)
        .with_nuisance_prior(ctx.nuisance_precision.clone(), ctx.centre[p..].to_vec());
    let schedule = ChainSchedule {
        seed: ctx.request.seed,
        run: format!("{RUN}-horseshoe-{stream}"),
        warmup,
        draws: samples_per_chain,
    };
    let starts: Vec<Vec<f64>> = (0..chains)
        .map(|chain| {
            let mut rng = KeyedRng::new(ctx.request.seed, Some(RUN), chain, stream, "start");
            // About `start`, a point the draws cover: its coefficients in the non-centred
            // coordinates at the scales the chain starts with.
            let log_tau = math::ln(global_scale) + 0.1 * rng.sample_standard_normal();
            let log_lambda: Vec<f64> = (0..ctx.groups.len())
                .map(|_| 0.1 * rng.sample_standard_normal())
                .collect();
            let c2 = slab_scale * slab_scale;
            let mut q: Vec<f64> = (0..p)
                .map(|k| {
                    let t2l2 = math::exp(2.0 * (log_tau + log_lambda[ctx.group_of[k]]));
                    let scale = (t2l2 * c2 / (c2 + t2l2)).sqrt();
                    start[k] * ctx.units[k] / scale
                })
                .collect();
            q.extend_from_slice(&start[p..]);
            q.push(log_tau);
            q.extend(log_lambda);
            q
        })
        .collect();
    let runs =
        run_chains(&potential, nuts, &schedule, &starts, threads).map_err(|e| e.to_string())?;
    let mut sampled: Vec<Vec<f64>> = Vec::new();
    let mut per_coefficient: Vec<Vec<Vec<f64>>> = vec![Vec::new(); p];
    let mut divergences = 0;
    for run in &runs {
        divergences += run.sampling.divergences;
        let arguments: Vec<Vec<f64>> = run
            .draws
            .iter()
            .map(|t| potential.argument(&t.q).0)
            .collect();
        for (k, chain) in per_coefficient.iter_mut().enumerate() {
            chain.push(arguments.iter().map(|x| x[k]).collect());
        }
        sampled.extend(arguments);
    }
    let n = sampled.len().max(1) as f64;
    let dimension = objective.dimension();
    let point: Vec<f64> = (0..dimension)
        .map(|k| sampled.iter().map(|x| x[k]).sum::<f64>() / n)
        .collect();
    let mut record = record_of(ctx, DRAW_POSTERIOR_HORSESHOE, "posterior_mean", &point);
    record.diagnostics = (0..p)
        .map(|k| {
            let sd = (sampled
                .iter()
                .map(|x| (x[k] - point[k]).powi(2))
                .sum::<f64>()
                / (n - 1.0).max(1.0))
            .sqrt();
            CoefficientDiagnostics {
                label: record.labels[k].clone(),
                mean: point[k],
                sd,
                r_hat: rank_normalized_r_hat(&per_coefficient[k]),
                ess_bulk: ess_bulk(&per_coefficient[k]),
                ess_tail: ess_tail(&per_coefficient[k]),
            }
        })
        .collect();
    record.divergences = Some(divergences);
    if divergences > 0 {
        record.unqualified_because.push(format!(
            "{divergences} divergent transition(s) after warm-up"
        ));
    }
    for d in &record.diagnostics {
        if d.r_hat.is_none_or(|r| r > 1.01) {
            record
                .unqualified_because
                .push(format!("{}: R-hat {:?} above 1.01", d.label, d.r_hat));
        }
        let short = |e: Option<f64>| e.is_none_or(|e| e < 100.0);
        if short(d.ess_bulk) || short(d.ess_tail) {
            record
                .unqualified_because
                .push(format!("{}: bulk or tail ESS below 100", d.label));
        }
    }
    record.objective_value = objective.evaluate_gradient(&point).ok().map(|(v, _)| v);
    let draws = thin(&sampled, ctx.request.draws);
    record.draws = draws.len();
    record.qualified = record.unqualified_because.is_empty();
    Ok(Fitted {
        point,
        draws,
        record,
    })
}

/// A declared shrinkage prior's potential over `[z (p); theta and Omega (r); a (m)]` (issue
/// #379): the coefficients standardized, `beta_k = z_k s_g(a) / u_k`, the bank's objective at the
/// argument, the prior's centred density with the change of variable's `-sum ln(s_g / u_k)`, and
/// an optional Gaussian prior on the coordinates after the coefficients.
pub struct ShrinkagePotential<'a, 'b> {
    objective: &'a IndividualObjective<'b>,
    prior: ShrinkagePrior,
    nuisance: Option<(Vec<f64>, Vec<f64>)>,
}

impl<'a, 'b> ShrinkagePotential<'a, 'b> {
    /// `family` over `objective`'s coefficients, each one's group in the order its columns first
    /// appear and its prior in units `units`.
    pub fn new(
        objective: &'a IndividualObjective<'b>,
        units: Vec<f64>,
        family: ShrinkageFamily,
    ) -> Result<Self> {
        let mut order: Vec<usize> = Vec::new();
        let group_of: Vec<usize> = objective
            .columns
            .iter()
            .map(|c| match order.iter().position(|g| *g == c.group) {
                Some(k) => k,
                None => {
                    order.push(c.group);
                    order.len() - 1
                }
            })
            .collect();
        Ok(Self {
            objective,
            prior: ShrinkagePrior::new(family, group_of, units, None)?,
            nuisance: None,
        })
    }

    /// The same potential with a Gaussian prior of `precision` about `centre` on each coordinate
    /// after the coefficients.
    pub fn with_nuisance_prior(mut self, precision: Vec<f64>, centre: Vec<f64>) -> Self {
        assert_eq!(precision.len(), self.nuisance());
        assert_eq!(centre.len(), self.nuisance());
        self.nuisance = Some((precision, centre));
        self
    }

    pub fn prior(&self) -> &ShrinkagePrior {
        &self.prior
    }

    fn nuisance(&self) -> usize {
        self.objective.dimension() - self.prior.coefficients()
    }

    /// The hyperparameters of a state.
    pub fn auxiliary<'q>(&self, q: &'q [f64]) -> &'q [f64] {
        &q[self.objective.dimension()..]
    }

    /// The objective's argument at `q`.
    pub fn argument(&self, q: &[f64]) -> Result<Vec<f64>> {
        let p = self.prior.coefficients();
        let sd = self.prior.standard_deviations(self.auxiliary(q))?;
        let mut x: Vec<f64> = (0..p).map(|k| q[k] * sd[k]).collect();
        x.extend_from_slice(&q[p..self.objective.dimension()]);
        Ok(x)
    }

    /// The state whose argument is `x` at hyperparameters `a`.
    pub fn state(&self, x: &[f64], a: &[f64]) -> Result<Vec<f64>> {
        let p = self.prior.coefficients();
        let sd = self.prior.standard_deviations(a)?;
        let mut q: Vec<f64> = (0..p).map(|k| x[k] / sd[k]).collect();
        q.extend_from_slice(&x[p..]);
        q.extend_from_slice(a);
        Ok(q)
    }
}

impl Potential for ShrinkagePotential<'_, '_> {
    fn dimension(&self) -> usize {
        self.objective.dimension() + self.prior.auxiliary_dimension()
    }

    fn potential_with_gradient(&self, q: &[f64]) -> Result<(f64, Vec<f64>)> {
        let (p, r) = (self.prior.coefficients(), self.nuisance());
        let a = self.auxiliary(q);
        let x = self.argument(q)?;
        // Outside the draws' coverage the bank has no density: a rejection.
        let Ok((value, dx)) = self.objective.evaluate_gradient(&x) else {
            return Ok((f64::INFINITY, vec![0.0; q.len()]));
        };
        let scales = self.prior.scales(a)?;
        let (hyper, hyper_gradient) = self.prior.hyper(a)?;
        let mut gradient = vec![0.0; q.len()];
        gradient[p + r..].copy_from_slice(&hyper_gradient);
        let mut potential = value + hyper;
        for k in 0..p {
            let g = self.prior.group_of()[k];
            potential += 0.5 * q[k] * q[k];
            gradient[k] = dx[k] * scales.scale[g] / self.prior.units()[k] + q[k];
            // d beta_k / d a_j = beta_k d ln s_g / d a_j.
            let through = dx[k] * x[k];
            for &(j, derivative) in &scales.log_derivatives[g] {
                gradient[p + r + j] += through * derivative;
            }
        }
        gradient[p..p + r].copy_from_slice(&dx[p..p + r]);
        if let Some((precision, centre)) = &self.nuisance {
            for i in 0..r {
                let d = q[p + i] - centre[i];
                potential += 0.5 * precision[i] * d * d;
                gradient[p + i] += precision[i] * d;
            }
        }
        Ok((potential, gradient))
    }
}

/// A quantile by the repository's default rule; not a number where there is no value.
fn quantile_of(values: &[f64], p: f64) -> f64 {
    mantra_types::quantile::quantile(values, p, mantra_types::quantile::QuantileType::Type7)
        .0
        .unwrap_or(f64::NAN)
}

/// Mean, sample standard deviation and chain diagnostics of one quantity, by chain.
fn diagnostics_of(label: &str, chains: &[Vec<f64>]) -> CoefficientDiagnostics {
    let all: Vec<f64> = chains.iter().flatten().copied().collect();
    let n = all.len().max(1) as f64;
    let mean = all.iter().sum::<f64>() / n;
    let sd = (all.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt();
    CoefficientDiagnostics {
        label: label.into(),
        mean,
        sd,
        r_hat: rank_normalized_r_hat(chains),
        ess_bulk: ess_bulk(chains),
        ess_tail: ess_tail(chains),
    }
}

/// A sampled reference under a declared shrinkage family.
#[allow(clippy::too_many_arguments)]
fn shrinkage(
    ctx: &Context<'_>,
    objective: &IndividualObjective<'_>,
    family: ShrinkageFamily,
    chains: usize,
    warmup: usize,
    samples_per_chain: usize,
    nuts: &NutsSettings,
    start: &[f64],
    stream: &str,
    threads: Option<usize>,
) -> std::result::Result<Fitted, String> {
    let p = ctx.columns.len();
    let potential = ShrinkagePotential::new(objective, ctx.units.clone(), family)
        .map_err(|e| e.to_string())?
        .with_nuisance_prior(ctx.nuisance_precision.clone(), ctx.centre[p..].to_vec());
    let schedule = ChainSchedule {
        seed: ctx.request.seed,
        run: format!("{RUN}-{}-{stream}", family.name()),
        warmup,
        draws: samples_per_chain,
    };
    let reference = potential.prior().reference_auxiliary();
    let starts = (0..chains)
        .map(|chain| {
            let mut rng = KeyedRng::new(ctx.request.seed, Some(RUN), chain, stream, "start");
            // About `start`, a point the draws cover, at scales jittered about their reference.
            let a: Vec<f64> = reference
                .iter()
                .map(|value| value + 0.1 * rng.sample_standard_normal())
                .collect();
            potential.state(start, &a)
        })
        .collect::<Result<Vec<Vec<f64>>>>()
        .map_err(|e| e.to_string())?;
    let runs =
        run_chains(&potential, nuts, &schedule, &starts, threads).map_err(|e| e.to_string())?;
    let dimension = objective.dimension();
    let auxiliary = potential.prior().auxiliary_dimension();
    let groups = ctx.groups.len();
    let mut sampled: Vec<Vec<f64>> = Vec::new();
    let mut per_coefficient: Vec<Vec<Vec<f64>>> = vec![Vec::new(); p];
    let mut per_hyper: Vec<Vec<Vec<f64>>> = vec![Vec::new(); auxiliary];
    let mut group_scales: Vec<Vec<f64>> = vec![Vec::new(); groups];
    let mut divergences = 0;
    for run in &runs {
        divergences += run.sampling.divergences;
        let arguments = run
            .draws
            .iter()
            .map(|t| potential.argument(&t.q))
            .collect::<Result<Vec<Vec<f64>>>>()
            .map_err(|e| e.to_string())?;
        for (k, chain) in per_coefficient.iter_mut().enumerate() {
            chain.push(arguments.iter().map(|x| x[k]).collect());
        }
        for (j, chain) in per_hyper.iter_mut().enumerate() {
            chain.push(run.draws.iter().map(|t| t.q[dimension + j]).collect());
        }
        for t in &run.draws {
            let scales = potential
                .prior()
                .scales(potential.auxiliary(&t.q))
                .map_err(|e| e.to_string())?;
            for (g, scale) in scales.scale.iter().enumerate() {
                group_scales[g].push(*scale);
            }
        }
        sampled.extend(arguments.into_iter().zip(&run.draws).map(|(mut x, t)| {
            x.extend_from_slice(&t.q[dimension..]);
            x
        }));
    }
    let n = sampled.len().max(1) as f64;
    let point: Vec<f64> = (0..dimension)
        .map(|k| sampled.iter().map(|x| x[k]).sum::<f64>() / n)
        .collect();
    let mut record = record_of(ctx, &draw_posterior_name(&family), "posterior_mean", &point);
    record.diagnostics = (0..p)
        .map(|k| diagnostics_of(&record.labels[k], &per_coefficient[k]))
        .collect();
    let ids: Vec<String> = ctx
        .groups
        .iter()
        .map(|&g| ctx.prepared.dictionary.groups[g].id.clone())
        .collect();
    record.hyperparameters = potential
        .prior()
        .auxiliary_labels(&ids)
        .iter()
        .zip(&per_hyper)
        .map(|(label, chains)| diagnostics_of(label, chains))
        .collect();
    record.shrinkage = ids
        .iter()
        .zip(&group_scales)
        .map(|(id, scales)| {
            let count = scales.len().max(1) as f64;
            GroupShrinkage {
                group: id.clone(),
                scale_mean: scales.iter().sum::<f64>() / count,
                scale_q05: quantile_of(scales, 0.05),
                scale_q95: quantile_of(scales, 0.95),
                kappa_mean: scales.iter().map(|s| 1.0 / (1.0 + s * s)).sum::<f64>() / count,
            }
        })
        .collect();
    record.nuisance = Some(match ctx.request.omega_scale {
        Some(scale) => format!(
            "every other population location and Omega's log-Cholesky coordinates are sampled \
             with the coefficients; Omega's under a Gaussian prior of standard deviation {scale} \
             about the base fit's, the locations under none; residual parameters are held at \
             the base fit's (the bank's draws carry their observation terms)"
        ),
        None => "every other population location and Omega's log-Cholesky coordinates are \
                 sampled with the coefficients under no prior; residual parameters are held at \
                 the base fit's (the bank's draws carry their observation terms)"
            .into(),
    });
    record.divergences = Some(divergences);
    if divergences > 0 {
        record.unqualified_because.push(format!(
            "{divergences} divergent transition(s) after warm-up"
        ));
    }
    for d in record.diagnostics.iter().chain(&record.hyperparameters) {
        if d.r_hat.is_none_or(|r| r > 1.01) {
            record
                .unqualified_because
                .push(format!("{}: R-hat {:?} above 1.01", d.label, d.r_hat));
        }
        let short = |e: Option<f64>| e.is_none_or(|e| e < 100.0);
        if short(d.ess_bulk) || short(d.ess_tail) {
            record
                .unqualified_because
                .push(format!("{}: bulk or tail ESS below 100", d.label));
        }
    }
    record.objective_value = objective.evaluate_gradient(&point).ok().map(|(v, _)| v);
    let kept = thin(&sampled, ctx.request.draws);
    let draws: Vec<Vec<f64>> = kept.iter().map(|x| x[..dimension].to_vec()).collect();
    if ctx.request.retain_reference_draws {
        let mut labels = record.labels.clone();
        labels.extend(objective.nuisance_labels());
        record.retained = Some(RetainedDraws {
            labels,
            draws: draws.clone(),
            hyperparameters: record
                .hyperparameters
                .iter()
                .map(|d| d.label.clone())
                .collect(),
            auxiliary: kept.iter().map(|x| x[dimension..].to_vec()).collect(),
        });
    }
    record.draws = draws.len();
    record.qualified = record.unqualified_because.is_empty();
    Ok(Fitted {
        point,
        draws,
        record,
    })
}

/// `count` of `draws`, evenly spaced (all of them where there are no more).
fn thin(draws: &[Vec<f64>], count: usize) -> Vec<Vec<f64>> {
    let total = draws.len();
    if total <= count {
        return draws.to_vec();
    }
    (0..count)
        .map(|k| draws[k * total / count].clone())
        .collect()
}

/// The declared reference on `objective`, from `start`. `scale` is a cross-validated Gaussian
/// reference's chosen scale.
fn fit_arm(
    ctx: &Context<'_>,
    objective: &IndividualObjective<'_>,
    start: &[f64],
    stream: &str,
    scale: Option<f64>,
    threads: Option<usize>,
) -> std::result::Result<Fitted, String> {
    let uniform = |scale: f64| vec![1.0 / (scale * scale); ctx.groups.len()];
    match &ctx.request.reference {
        DrawReference::Gaussian { scale } => gaussian(
            ctx,
            objective,
            &uniform(*scale),
            start,
            stream,
            DRAW_MAP_GAUSSIAN,
        ),
        DrawReference::Ard {
            initial_scale,
            max_rounds,
        } => ard(ctx, objective, *initial_scale, *max_rounds, start, stream),
        DrawReference::CvGaussian { .. } => gaussian(
            ctx,
            objective,
            &uniform(scale.expect("a chosen scale")),
            start,
            stream,
            DRAW_MAP_CV_GAUSSIAN,
        ),
        DrawReference::Horseshoe {
            global_scale,
            slab_scale,
            chains,
            warmup,
            samples_per_chain,
            nuts,
        } => horseshoe(
            ctx,
            objective,
            *global_scale,
            *slab_scale,
            *chains,
            *warmup,
            *samples_per_chain,
            nuts,
            start,
            stream,
            threads,
        ),
        DrawReference::Shrinkage {
            prior,
            chains,
            warmup,
            samples_per_chain,
            nuts,
        } => shrinkage(
            ctx,
            objective,
            *prior,
            *chains,
            *warmup,
            *samples_per_chain,
            nuts,
            start,
            stream,
            threads,
        ),
    }
}

/// A cross-validated Gaussian reference's grid: each scale's held-out score at its folds' modes.
fn scale_grid(
    ctx: &Context<'_>,
    scales: &[f64],
    folds: &[Vec<usize>],
    start: &[f64],
    threads: Option<usize>,
) -> Result<Vec<ScaleScore>> {
    let n = ctx.bank.subjects.len();
    mantra_exec::map_outer(mantra_exec::Axis::Candidate, threads, scales.len(), |s| {
        let precision = ctx.precision(&vec![1.0 / (scales[s] * scales[s]); ctx.groups.len()]);
        let mut total = 0.0;
        let mut failures = Vec::new();
        for (fold, held) in folds.iter().enumerate() {
            let training: Vec<usize> = (0..n).filter(|i| !held.contains(i)).collect();
            let objective = ctx.objective(&ctx.full, Some(&training));
            match map_fit(ctx, &objective, &precision, start) {
                Ok((x, _, _)) => {
                    for &i in held {
                        match objective.held_out(&x, i) {
                            Some(value) => total += value,
                            None => failures.push(format!(
                                "fold {fold}: subject {i} has no term at the training mode"
                            )),
                        }
                    }
                }
                Err(why) => failures.push(format!("fold {fold}: {why}")),
            }
        }
        ScaleScore {
            scale: scales[s],
            held_out_score: failures.is_empty().then_some(total),
            failures,
        }
    })
}

// ---------------------------------------------------------------------------------------------
// The projection
// ---------------------------------------------------------------------------------------------

/// Omega's block of each effect, where its free log-Cholesky entries are whole blocks: every
/// diagonal entry, and every pair of a set of effects joined by an off-diagonal one.
fn omega_blocks(layout: &OmegaLayout, q: usize) -> std::result::Result<Vec<usize>, String> {
    let mut block: Vec<usize> = (0..q).collect();
    for &(a, b) in &layout.entries {
        if a != b {
            let (from, to) = (block[a].max(block[b]), block[a].min(block[b]));
            for v in block.iter_mut() {
                if *v == from {
                    *v = to;
                }
            }
        }
    }
    for a in 0..q {
        for b in 0..=a {
            let free = layout.entries.contains(&(a, b));
            if block[a] == block[b] && !free {
                return Err(format!(
                    "Omega's entry ({a}, {b}) is not a free coordinate of the bank while its \
                     effects share a block: the projection's Omega has a closed form only where \
                     every block is whole"
                ));
            }
        }
    }
    Ok(block)
}

/// The second moments of the design over a set of subjects: `G = sum_rows w v v'`, `v` the values
/// of every form's columns of every group and one intercept per effect.
struct Design {
    /// Every group's every form's columns.
    universe: Vec<Column>,
    /// The effect each of `v`'s entries moves.
    axis: Vec<usize>,
    gram: Vec<Vec<f64>>,
    /// The number of subjects.
    n: f64,
}

impl Design {
    fn new(dictionary: &Dictionary, q: usize, subjects: &[usize]) -> Self {
        let mut universe = Vec::new();
        for (g, group) in dictionary.groups.iter().enumerate() {
            for (form, entry) in group.forms.iter().enumerate() {
                for function in 0..entry.coefficients.len() {
                    universe.push(Column {
                        group: g,
                        form,
                        function,
                        axis: group.axis,
                    });
                }
            }
        }
        let size = universe.len() + q;
        let mut axis: Vec<usize> = universe.iter().map(|c| c.axis).collect();
        axis.extend(0..q);
        let mut gram = vec![vec![0.0; size]; size];
        for &i in subjects {
            for (weight, node) in dictionary.nodes_for(&universe, i) {
                let mut v: Vec<f64> = universe
                    .iter()
                    .map(|c| dictionary.value(c, i, node))
                    .collect();
                v.extend(std::iter::repeat_n(1.0, q));
                for a in 0..size {
                    for b in 0..size {
                        gram[a][b] += weight * v[a] * v[b];
                    }
                }
            }
        }
        Self {
            universe,
            axis,
            gram,
            n: subjects.len() as f64,
        }
    }

    /// The universe index of each of `columns`.
    fn index(&self, columns: &[Column]) -> Vec<usize> {
        columns
            .iter()
            .map(|c| {
                self.universe
                    .iter()
                    .position(|u| (u.group, u.form, u.function) == (c.group, c.form, c.function))
                    .expect("a dictionary column")
            })
            .collect()
    }
}

fn log_det(lower: &[Vec<f64>]) -> f64 {
    2.0 * (0..lower.len()).map(|a| math::ln(lower[a][a])).sum::<f64>()
}

/// The projection of the reference draw `x_r` (over `full`'s columns) onto the structure whose
/// columns are `columns`: its argument `[beta; theta; Omega's coordinates]` and the divergence,
/// in nats. `None` where the normal equations are singular.
fn project(
    design: &Design,
    layout: &OmegaLayout,
    blocks: &[usize],
    full: &[usize],
    columns: &[usize],
    x_r: &[f64],
) -> Option<(Vec<f64>, f64)> {
    let q = blocks.len();
    let u_len = design.universe.len();
    let size = u_len + q;
    let p_r = full.len();
    let mut u_r = vec![0.0; size];
    for (k, &j) in full.iter().enumerate() {
        u_r[j] = x_r[k];
    }
    u_r[u_len..].copy_from_slice(&x_r[p_r..p_r + q]);
    let lower_r = layout.lower(q, &x_r[p_r + q..]);
    let omega_r: Vec<Vec<f64>> = (0..q)
        .map(|a| {
            (0..q)
                .map(|b| (0..q).map(|k| lower_r[a][k] * lower_r[b][k]).sum())
                .collect()
        })
        .collect();
    let base = log_det(&lower_r);
    let active: Vec<usize> = columns.iter().copied().chain(u_len..size).collect();
    let m = active.len();
    let mut omega = omega_r.clone();
    let mut previous = f64::INFINITY;
    let mut solution = vec![0.0; m];
    let mut divergence = 0.0;
    for _ in 0..200 {
        let lower = cholesky(&omega).ok()?;
        let precision = mantra_engine::prior_whitening::inverse_from_cholesky(&lower).ok()?;
        let mut normal = vec![vec![0.0; m]; m];
        let mut rhs = vec![0.0; m];
        for (a, &j) in active.iter().enumerate() {
            for (b, &k) in active.iter().enumerate() {
                normal[a][b] = precision[design.axis[j]][design.axis[k]] * design.gram[j][k];
            }
            rhs[a] = (0..size)
                .map(|k| precision[design.axis[j]][design.axis[k]] * design.gram[j][k] * u_r[k])
                .sum();
        }
        solution = mantra_engine::solve_cholesky(&cholesky(&normal).ok()?, &rhs).ok()?;
        let mut error = u_r.clone();
        for (a, &j) in active.iter().enumerate() {
            error[j] -= solution[a];
        }
        let mut next = omega_r.clone();
        for j in 0..size {
            if error[j] == 0.0 {
                continue;
            }
            for k in 0..size {
                next[design.axis[j]][design.axis[k]] +=
                    error[j] * design.gram[j][k] * error[k] / design.n;
            }
        }
        for a in 0..q {
            for b in 0..q {
                if blocks[a] != blocks[b] {
                    next[a][b] = 0.0;
                }
            }
        }
        omega = next;
        divergence = 0.5 * design.n * (log_det(&cholesky(&omega).ok()?) - base);
        if (previous - divergence).abs() <= 1e-12 * (1.0 + divergence.abs()) {
            break;
        }
        previous = divergence;
    }
    let lower = cholesky(&omega).ok()?;
    let p_s = columns.len();
    let mut x = solution[..p_s].to_vec();
    x.extend_from_slice(&solution[p_s..]);
    x.extend(layout.entries.iter().map(|&(a, b)| {
        if a == b {
            math::ln(lower[a][a])
        } else {
            lower[a][b]
        }
    }));
    Some((x, divergence.max(0.0)))
}

struct Step {
    structure: Structure,
    added: Option<String>,
    mean_divergence: Option<f64>,
    failed_draws: usize,
}

/// The mean divergence of `structure` over `draws`, and the draws with no projection.
fn mean_divergence(
    ctx: &Context<'_>,
    design: &Design,
    full: &[usize],
    structure: &[usize],
    draws: &[Vec<f64>],
) -> (Option<f64>, usize) {
    let columns = design.index(&ctx.prepared.dictionary.columns(structure));
    let mut total = 0.0;
    let mut failed = 0;
    for draw in draws {
        match project(design, &ctx.bank.omega, &ctx.blocks, full, &columns, draw) {
            Some((_, divergence)) => total += divergence,
            None => failed += 1,
        }
    }
    let scored = draws.len() - failed;
    ((scored > 0).then(|| total / scored as f64), failed)
}

/// The forward path from the forced-only structure over the search draws.
fn search_path(ctx: &Context<'_>, design: &Design, draws: &[Vec<f64>]) -> Vec<Step> {
    let dictionary = &ctx.prepared.dictionary;
    let full = design.index(&ctx.columns);
    let mut current = dictionary.forced_only();
    let (mean, failed) = mean_divergence(ctx, design, &full, &current, draws);
    let mut path = vec![Step {
        structure: current.clone(),
        added: None,
        mean_divergence: mean,
        failed_draws: failed,
    }];
    let limit = ctx.request.max_terms.unwrap_or(usize::MAX);
    while path.len() <= limit {
        let mut best: Option<(usize, f64, usize)> = None;
        for g in 0..current.len() {
            if current[g] >= dictionary.groups[g].forms.len() {
                continue;
            }
            let mut candidate = current.clone();
            candidate[g] += 1;
            let (mean, failed) = mean_divergence(ctx, design, &full, &candidate, draws);
            // A structure some draw cannot be projected onto is never taken.
            let (Some(mean), 0) = (mean, failed) else {
                continue;
            };
            if best.as_ref().is_none_or(|(_, b, _)| mean < *b) {
                best = Some((g, mean, failed));
            }
        }
        let Some((g, mean, failed)) = best else {
            break;
        };
        current[g] += 1;
        path.push(Step {
            structure: current.clone(),
            added: Some(dictionary.groups[g].id.clone()),
            mean_divergence: Some(mean),
            failed_draws: failed,
        });
    }
    path
}

/// A subject's held-out score under a mixture of `values` (`None`: the draw has no term there,
/// a zero density kept in the denominator), and how many had none.
fn mixture(values: &[Option<f64>]) -> (Option<f64>, usize) {
    let present: Vec<f64> = values.iter().flatten().map(|v| -v).collect();
    let missing = values.len() - present.len();
    if present.is_empty() {
        return (None, missing);
    }
    (
        Some(math::ln(values.len() as f64) - math::log_sum_exp(&present)),
        missing,
    )
}

/// Held-out scores by subject.
type SubjectScores = Vec<(usize, Option<f64>)>;

/// One fold: its reference, its path, and each size's held-out scores by subject.
struct FoldResult {
    path: Vec<Structure>,
    /// Per size, `(subject, score)` over the held-out subjects, and draws without a term.
    scores: Vec<(SubjectScores, usize)>,
    reference: SubjectScores,
    failure: Option<String>,
}

fn fold(
    ctx: &Context<'_>,
    index: usize,
    held: &[usize],
    start: &[f64],
    scale: Option<f64>,
    threads: Option<usize>,
) -> FoldResult {
    let n = ctx.bank.subjects.len();
    let training: Vec<usize> = (0..n).filter(|i| !held.contains(i)).collect();
    let objective = ctx.objective(&ctx.full, Some(&training));
    let stream = format!("fold{index}");
    let fitted = match fit_arm(ctx, &objective, start, &stream, scale, threads) {
        Ok(fitted) if !fitted.draws.is_empty() => fitted,
        Ok(_) => {
            return FoldResult {
                path: Vec::new(),
                scores: Vec::new(),
                reference: Vec::new(),
                failure: Some(format!("fold {index}: the reference has no draw")),
            }
        }
        Err(why) => {
            return FoldResult {
                path: Vec::new(),
                scores: Vec::new(),
                reference: Vec::new(),
                failure: Some(format!("fold {index}: {why}")),
            }
        }
    };
    let design = Design::new(&ctx.prepared.dictionary, ctx.q(), &training);
    let search = thin(&fitted.draws, ctx.request.search_draws);
    let prediction = thin(&fitted.draws, ctx.request.prediction_draws);
    let path = search_path(ctx, &design, &search);
    let full = design.index(&ctx.columns);
    let reference: Vec<(usize, Option<f64>)> = held
        .iter()
        .map(|&i| {
            let values: Vec<Option<f64>> = prediction
                .iter()
                .map(|x| objective.held_out(x, i))
                .collect();
            (i, mixture(&values).0)
        })
        .collect();
    let mut scores = Vec::new();
    for step in &path {
        let columns = design.index(&ctx.prepared.dictionary.columns(&step.structure));
        let reduced = ctx.objective(&step.structure, None);
        let projected: Vec<Option<Vec<f64>>> = prediction
            .iter()
            .map(|x| {
                project(&design, &ctx.bank.omega, &ctx.blocks, &full, &columns, x).map(|p| p.0)
            })
            .collect();
        let mut without = 0;
        let by_subject = held
            .iter()
            .map(|&i| {
                let values: Vec<Option<f64>> = projected
                    .iter()
                    .map(|x| x.as_ref().and_then(|x| reduced.held_out(x, i)))
                    .collect();
                let (score, missing) = mixture(&values);
                without += missing;
                (i, score)
            })
            .collect();
        scores.push((by_subject, without));
    }
    FoldResult {
        path: path.into_iter().map(|step| step.structure).collect(),
        scores,
        reference,
        failure: None,
    }
}

// ---------------------------------------------------------------------------------------------
// The selection
// ---------------------------------------------------------------------------------------------

/// The size: the smallest whose held-out score is within `multiplier` standard errors of the
/// paired difference from the reference's; the forced-only structure where a declared gate finds
/// the reference no better than it by that margin; none where the reference has no score.
fn choose_size(
    steps: &[PathStep],
    reference_score: Option<f64>,
    multiplier: f64,
    gated: bool,
) -> (Option<ProjpredGate>, Option<usize>) {
    let within = |step: &PathStep| match (step.held_out_difference, step.held_out_difference_se) {
        (Some(difference), Some(se)) => difference <= multiplier * se,
        _ => false,
    };
    let gate = gated.then(|| {
        let base = &steps[0];
        let margin = base.held_out_difference_se.map(|se| multiplier * se);
        let passed = match (base.held_out_difference, margin) {
            (Some(difference), Some(margin)) => difference > margin,
            _ => false,
        };
        ProjpredGate {
            base_score: base.held_out_score,
            reference_score,
            margin,
            passed,
        }
    });
    let size = if reference_score.is_none() {
        None
    } else if gate.as_ref().is_some_and(|gate| !gate.passed) {
        steps[0].held_out_score.map(|_| 0)
    } else {
        steps
            .iter()
            .position(within)
            .or_else(|| steps.iter().rposition(|s| s.held_out_score.is_some()))
    };
    (gate, size)
}

/// The size with the lowest held-out score, and the smallest whose score is within `multiplier`
/// standard errors of it by their paired subject-by-subject difference (`by_size`: each size's
/// scores by subject). Each step is given its difference from the best.
fn choose_by_best(
    steps: &mut [PathStep],
    by_size: &[Vec<f64>],
    multiplier: f64,
) -> (Option<usize>, Option<usize>) {
    let Some((best, best_score)) = steps
        .iter()
        .enumerate()
        .filter_map(|(k, step)| step.held_out_score.map(|score| (k, score)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
    else {
        return (None, None);
    };
    for (k, step) in steps.iter_mut().enumerate() {
        if let Some(score) = step.held_out_score {
            step.difference_from_best = Some(score - best_score);
            step.difference_from_best_se =
                crate::projection::paired_difference_se(&by_size[k], &by_size[best]);
        }
    }
    let chosen = steps.iter().position(|step| {
        match (step.difference_from_best, step.difference_from_best_se) {
            (Some(difference), Some(se)) => difference <= multiplier * se,
            _ => false,
        }
    });
    (Some(best), chosen.or(Some(best)))
}

/// Projection predictive selection on a prepared draw bank.
pub fn projpred(
    prepared: &Prepared,
    request: &ProjpredRequest,
    threads: Option<usize>,
) -> Result<ProjpredReport> {
    request.validate()?;
    let Some(bank) = &prepared.individual else {
        return Err(MantraError::Validation(
            "`mantra postre projpred` reads a draw bank (`importance_draws`): the projection is \
             of each subject's individual parameters' law"
                .into(),
        ));
    };
    let dictionary = &prepared.dictionary;
    let full = dictionary.full();
    let columns = dictionary.columns(&full);
    if columns.is_empty() {
        return Err(MantraError::Validation(
            "the dictionary has no coefficient to fit".into(),
        ));
    }
    let mut groups: Vec<usize> = Vec::new();
    let group_of: Vec<usize> = columns
        .iter()
        .map(|c| match groups.iter().position(|g| *g == c.group) {
            Some(k) => k,
            None => {
                groups.push(c.group);
                groups.len() - 1
            }
        })
        .collect();
    let q = bank.effect_count();
    let ctx = Context {
        prepared,
        bank,
        request,
        units: request.coefficient_scale.units_of(dictionary, &columns)?,
        group_of,
        groups,
        blocks: omega_blocks(&bank.omega, q).map_err(MantraError::Validation)?,
        full: full.clone(),
        nuisance_precision: {
            let omega = request.omega_scale.map_or(0.0, |sd| 1.0 / (sd * sd));
            let mut precision = vec![0.0; q];
            precision.extend(std::iter::repeat_n(omega, bank.omega.entries.len()));
            precision
        },
        centre: {
            let mut centre = vec![0.0; columns.len()];
            centre.extend(bank.axes.iter().map(|axis| axis.base));
            centre.extend(&bank.omega.base);
            centre
        },
        columns,
    };
    let n = bank.subjects.len();
    let folds = crate::select::subject_folds(n, request.folds, request.fold_seed);
    let start = prepared
        .full_start
        .clone()
        .unwrap_or_else(|| prepared.start(&full, None, &full));
    let everyone = ctx.objective(&full, None);
    let mut fold_leakage = Vec::new();
    let mut scale_scores = Vec::new();
    let mut failures = Vec::new();
    let scale = match &request.reference {
        DrawReference::CvGaussian { scales } => {
            scale_scores = scale_grid(&ctx, scales, &folds, &start, threads)?;
            fold_leakage.push(
                "the Gaussian reference's scale is chosen once, on every subject's folds; the \
                 size's folds refit the reference at it"
                    .to_string(),
            );
            let chosen = scale_scores
                .iter()
                .filter_map(|s| s.held_out_score.map(|score| (s.scale, score)))
                .min_by(|a, b| a.1.total_cmp(&b.1).then(b.0.total_cmp(&a.0)))
                .map(|(scale, _)| scale);
            if chosen.is_none() {
                failures.push("no scale of the grid has a held-out score".to_string());
            }
            chosen
        }
        _ => None,
    };
    let empty = |reference: DrawReferenceRecord, failures: Vec<String>| ProjpredReport {
        schema_version: POSTRE_PROJPRED_SCHEMA.into(),
        maturity: MATURITY.into(),
        bank_digest: prepared.digest.clone(),
        objective: prepared.objective_name().into(),
        method: PROJECTION_METHOD.into(),
        dictionary: dictionary.clone(),
        reference,
        folds: folds.clone(),
        path: Vec::new(),
        reference_held_out_score: None,
        reference_gate: None,
        best_size: None,
        size_by_best: None,
        size_by_reference: None,
        baseline: request.baseline,
        selected_size: None,
        selected: None,
        selected_groups: Vec::new(),
        projected: Vec::new(),
        failures,
        fold_leakage: fold_leakage.clone(),
        tails: prepared.take_stalled(),
        redraws: Vec::new(),
        note: NOTE.into(),
    };
    let needs_scale = matches!(request.reference, DrawReference::CvGaussian { .. });
    let fitted = if needs_scale && scale.is_none() {
        Err("no scale was chosen".to_string())
    } else {
        fit_arm(&ctx, &everyone, &start, "all", scale, threads)
    };
    let mut fitted = match fitted {
        Ok(fitted) => fitted,
        Err(why) => {
            failures.push(format!("the reference has no fit: {why}"));
            let mut record = record_of(&ctx, "none", "none", &start);
            record.qualified = false;
            record.unqualified_because = failures.clone();
            record.scale_grid = scale_scores;
            return Ok(empty(record, failures));
        }
    };
    fitted.record.scale_grid = scale_scores;
    if request.retain_reference_draws && fitted.record.retained.is_none() {
        let mut labels = fitted.record.labels.clone();
        labels.extend(everyone.nuisance_labels());
        fitted.record.retained = Some(RetainedDraws {
            labels,
            draws: fitted.draws.clone(),
            hyperparameters: Vec::new(),
            auxiliary: Vec::new(),
        });
    }
    if fitted.draws.is_empty() {
        failures.push("the reference has no draw to project".into());
        return Ok(empty(fitted.record, failures));
    }
    if request.reference_only {
        // The subjects to redraw are the full run's: a reference sampled on a bank whose draws
        // do not cover it is redrawn at its posterior mean before it is reported.
        let mut tails = prepared.take_stalled();
        tails.extend(everyone.pareto_check(&fitted.point).over);
        let mut report = empty(fitted.record, failures);
        report.tails = tails;
        report.note = format!(
            "The request declared `reference_only`: the reference was fitted on every subject \
             and no projection, path or fold was run. {NOTE}"
        );
        return Ok(report);
    }
    // The path on every subject.
    let everyone_subjects: Vec<usize> = (0..n).collect();
    let design = Design::new(dictionary, q, &everyone_subjects);
    let search = thin(&fitted.draws, request.search_draws);
    let path = search_path(&ctx, &design, &search);
    // The folds: reference, path and held-out scores, each on its own streams.
    let results =
        mantra_exec::map_outer(mantra_exec::Axis::Candidate, threads, folds.len(), |f| {
            fold(&ctx, f, &folds[f], &fitted.point, scale, threads)
        })?;
    for result in &results {
        failures.extend(result.failure.clone());
    }
    let scored = failures.is_empty();
    let mut reference_by_subject = vec![f64::NAN; n];
    if scored {
        for result in &results {
            for &(i, score) in &result.reference {
                match score {
                    Some(score) => reference_by_subject[i] = score,
                    None => failures.push(format!(
                        "subject {i}: no reference draw has a held-out term"
                    )),
                }
            }
        }
    }
    let scored = failures.is_empty();
    let reference_score = scored.then(|| reference_by_subject.iter().sum::<f64>());
    let mut by_size: Vec<Vec<f64>> = Vec::new();
    let mut steps: Vec<PathStep> = Vec::new();
    for (size, step) in path.iter().enumerate() {
        let mut by_subject = vec![f64::NAN; n];
        let mut unscored = Vec::new();
        let mut without = 0;
        let mut agreeing = 0;
        if scored {
            for (f, result) in results.iter().enumerate() {
                let Some((scores, missing)) = result.scores.get(size) else {
                    unscored.push(format!("fold {f}: its path ends before this size"));
                    continue;
                };
                without += missing;
                if result.path[size] == step.structure {
                    agreeing += 1;
                }
                for &(i, score) in scores {
                    match score {
                        Some(score) => by_subject[i] = score,
                        None => unscored.push(format!(
                            "fold {f}: subject {i} has no held-out term under any projected draw"
                        )),
                    }
                }
            }
        } else {
            unscored.push("a fold has no reference".into());
        }
        let score = unscored.is_empty().then(|| by_subject.iter().sum::<f64>());
        let se = score.and_then(|_| {
            crate::projection::paired_difference_se(&by_subject, &reference_by_subject)
        });
        steps.push(PathStep {
            size,
            structure: step.structure.clone(),
            label: dictionary.label(&step.structure),
            coefficients: dictionary.columns(&step.structure).len(),
            added: step.added.clone(),
            mean_divergence: step.mean_divergence,
            failed_draws: step.failed_draws,
            held_out_score: score,
            held_out_difference: score.zip(reference_score).map(|(a, b)| a - b),
            held_out_difference_se: se,
            difference_from_best: None,
            difference_from_best_se: None,
            folds_agreeing: agreeing,
            held_out_draws_without_term: without,
            unscored_because: unscored,
        });
        by_size.push(by_subject);
    }
    let (gate, size_by_reference) = choose_size(
        &steps,
        reference_score,
        request.se_multiplier,
        request.reference_gate,
    );
    let (best_size, size_by_best) = choose_by_best(&mut steps, &by_size, request.se_multiplier);
    let selected_size = match request.baseline {
        Baseline::Reference => size_by_reference,
        Baseline::Best => size_by_best,
    };
    let selected = selected_size.map(|size| steps[size].structure.clone());
    let mut projected = Vec::new();
    if let Some(structure) = &selected {
        let reduced = dictionary.columns(structure);
        let index = design.index(&reduced);
        let full_index = design.index(&ctx.columns);
        let draws: Vec<Vec<f64>> = fitted
            .draws
            .iter()
            .filter_map(|x| {
                project(&design, &bank.omega, &ctx.blocks, &full_index, &index, x).map(|p| p.0)
            })
            .collect();
        let count = draws.len().max(1) as f64;
        for (k, label) in dictionary
            .coefficient_labels(&reduced)
            .into_iter()
            .enumerate()
        {
            let mean = draws.iter().map(|x| x[k]).sum::<f64>() / count;
            let sd = (draws.iter().map(|x| (x[k] - mean).powi(2)).sum::<f64>()
                / (count - 1.0).max(1.0))
            .sqrt();
            projected.push(ProjectedCoefficient { label, mean, sd });
        }
    }
    let mut tails = prepared.take_stalled();
    tails.extend(everyone.pareto_check(&fitted.point).over);
    let mut report = empty(fitted.record, failures);
    report.tails = tails;
    report.path = steps;
    report.reference_held_out_score = reference_score;
    report.reference_gate = gate;
    report.selected_size = selected_size;
    report.best_size = best_size;
    report.size_by_best = size_by_best;
    report.size_by_reference = size_by_reference;
    report.selected_groups = selected
        .as_ref()
        .map(|s| dictionary.present_groups(s))
        .unwrap_or_default();
    report.selected = selected;
    report.projected = projected;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(entries: &[(usize, usize)]) -> OmegaLayout {
        OmegaLayout {
            labels: entries
                .iter()
                .map(|(a, b)| format!("omega_log_cholesky_{a}_{b}"))
                .collect(),
            entries: entries.to_vec(),
            base: vec![0.0; entries.len()],
            targets: Vec::new(),
            laws: Vec::new(),
        }
    }

    #[test]
    fn omega_blocks_are_whole_or_refused() {
        assert_eq!(
            omega_blocks(&layout(&[(0, 0), (1, 1), (2, 2)]), 3).unwrap(),
            vec![0, 1, 2]
        );
        assert_eq!(
            omega_blocks(&layout(&[(0, 0), (1, 0), (1, 1), (2, 2)]), 3).unwrap(),
            vec![0, 0, 2]
        );
        // Effects 0-1 and 1-2 joined, 0-2 not free: no closed form.
        let chain = layout(&[(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)]);
        assert!(omega_blocks(&chain, 3).unwrap_err().contains("(2, 0)"));
        // A held variance.
        assert!(omega_blocks(&layout(&[(0, 0)]), 2).is_err());
    }

    /// Rows of a two-effect design: columns 0 and 2 move effect 0, column 1 effect 1.
    fn rows() -> Vec<(f64, Vec<f64>)> {
        let covariates = [
            (0.4, -0.3, 0.9),
            (-0.7, 0.5, 0.1),
            (0.2, 0.8, -0.6),
            (1.1, -0.2, 0.3),
            (-0.5, -0.9, -0.4),
            (-0.3, 0.1, 0.7),
            (0.6, 0.4, -0.8),
        ];
        let mut rows: Vec<(f64, Vec<f64>)> = covariates
            .iter()
            .map(|&(a, b, c)| (1.0, vec![a, b, c, 1.0, 1.0]))
            .collect();
        // One subject averaged over two nodes.
        rows.push((0.3, vec![0.9, 0.2, -0.1, 1.0, 1.0]));
        rows.push((0.7, vec![-0.4, 0.2, 0.5, 1.0, 1.0]));
        rows
    }

    fn design() -> Design {
        let universe: Vec<Column> = [0, 1, 0]
            .iter()
            .enumerate()
            .map(|(g, &axis)| Column {
                group: g,
                form: 0,
                function: 0,
                axis,
            })
            .collect();
        let mut gram = vec![vec![0.0; 5]; 5];
        for (w, v) in rows() {
            for a in 0..5 {
                for b in 0..5 {
                    gram[a][b] += w * v[a] * v[b];
                }
            }
        }
        Design {
            universe,
            axis: vec![0, 1, 0, 0, 1],
            gram,
            n: 8.0,
        }
    }

    fn covariance(layout: &OmegaLayout, coordinates: &[f64]) -> Vec<Vec<f64>> {
        let l = layout.lower(2, coordinates);
        (0..2)
            .map(|a| {
                (0..2)
                    .map(|b| (0..2).map(|k| l[a][k] * l[b][k]).sum())
                    .collect()
            })
            .collect()
    }

    /// The divergence row by row: `sum_r w_r KL(N(mu_R, Omega_R) || N(mu_S, Omega_S))`, the
    /// submodel reading `columns` of the design.
    fn divergence_by_rows(
        layout: &OmegaLayout,
        x_r: &[f64],
        columns: &[usize],
        x_s: &[f64],
    ) -> f64 {
        let axis = [0usize, 1, 0];
        let (omega_r, omega_s) = (
            covariance(layout, &x_r[5..]),
            covariance(layout, &x_s[columns.len() + 2..]),
        );
        let det = |m: &[Vec<f64>]| m[0][0] * m[1][1] - m[0][1] * m[1][0];
        let d = det(&omega_s);
        let inverse = [
            [omega_s[1][1] / d, -omega_s[0][1] / d],
            [-omega_s[1][0] / d, omega_s[0][0] / d],
        ];
        let trace: f64 = (0..2)
            .map(|a| (0..2).map(|b| inverse[a][b] * omega_r[b][a]).sum::<f64>())
            .sum();
        let mut total = 0.0;
        for (w, v) in rows() {
            let mut delta = [x_r[3] - x_s[columns.len()], x_r[4] - x_s[columns.len() + 1]];
            for k in 0..3 {
                delta[axis[k]] += v[k] * x_r[k];
            }
            for (j, &k) in columns.iter().enumerate() {
                delta[axis[k]] -= v[k] * x_s[j];
            }
            let quadratic: f64 = (0..2)
                .map(|a| {
                    (0..2)
                        .map(|b| delta[a] * inverse[a][b] * delta[b])
                        .sum::<f64>()
                })
                .sum();
            total += w * 0.5 * (math::ln(d) - math::ln(det(&omega_r)) - 2.0 + trace + quadratic);
        }
        total
    }

    /// The projection is the minimizer of the divergence computed row by row, under a full and
    /// under a diagonal Omega: its reported divergence is that sum at its argument, every
    /// perturbed argument is further from the reference, and the full structure's projection is
    /// the draw itself.
    #[test]
    fn the_projection_minimizes_the_divergence_between_the_individual_parameters_laws() {
        let design = design();
        for entries in [vec![(0, 0), (1, 0), (1, 1)], vec![(0, 0), (1, 1)]] {
            let layout = layout(&entries);
            let blocks = omega_blocks(&layout, 2).unwrap();
            let mut x_r = vec![0.6, -0.4, 0.3, 1.2, -0.5];
            x_r.extend(
                entries
                    .iter()
                    .map(|&(a, b)| if a == b { -0.6 } else { 0.25 }),
            );
            let full = [0, 1, 2];
            let (same, zero) = project(&design, &layout, &blocks, &full, &full, &x_r).unwrap();
            assert!(zero < 1e-10, "{zero}");
            for (a, b) in same.iter().zip(&x_r) {
                assert!((a - b).abs() < 1e-9, "{same:?} against {x_r:?}");
            }
            for columns in [vec![0usize], vec![1], vec![], vec![0, 1]] {
                let (x_s, reported) =
                    project(&design, &layout, &blocks, &full, &columns, &x_r).unwrap();
                let direct = divergence_by_rows(&layout, &x_r, &columns, &x_s);
                assert!(reported > 1e-3, "{columns:?}: {reported}");
                assert!(
                    (reported - direct).abs() < 1e-9 * (1.0 + direct),
                    "{columns:?}: {reported} against {direct}"
                );
                for k in 0..x_s.len() {
                    for step in [-1e-3, 1e-3] {
                        let mut moved = x_s.clone();
                        moved[k] += step;
                        let other = divergence_by_rows(&layout, &x_r, &columns, &moved);
                        assert!(
                            other > direct,
                            "{columns:?}: coordinate {k} moved by {step} lowers the divergence"
                        );
                    }
                }
            }
        }
    }

    fn step(size: usize, difference: f64, se: f64) -> PathStep {
        PathStep {
            size,
            structure: vec![size],
            label: String::new(),
            coefficients: size,
            added: None,
            mean_divergence: None,
            failed_draws: 0,
            held_out_score: Some(100.0 + difference),
            held_out_difference: Some(difference),
            held_out_difference_se: Some(se),
            difference_from_best: None,
            difference_from_best_se: None,
            folds_agreeing: 0,
            held_out_draws_without_term: 0,
            unscored_because: Vec::new(),
        }
    }

    #[test]
    fn the_size_is_the_smallest_within_the_margin_behind_the_reference_gate() {
        // The reference beats the base by 20 nats against a standard error of 4; size 2 is the
        // first within its own standard error.
        let steps = vec![
            step(0, 20.0, 4.0),
            step(1, 6.0, 3.0),
            step(2, 1.5, 2.0),
            step(3, 0.0, 0.0),
        ];
        let (gate, size) = choose_size(&steps, Some(100.0), 1.0, true);
        assert!(gate.unwrap().passed);
        assert_eq!(size, Some(2));
        // A wider margin takes a smaller size; with twice the standard error, size 1.
        assert_eq!(choose_size(&steps, Some(100.0), 2.0, true).1, Some(1));
        // A reference no better than the base by the margin: the base, whatever the path says.
        let flat = vec![step(0, 3.0, 4.0), step(1, -1.0, 3.0), step(2, 0.0, 0.0)];
        let (gate, size) = choose_size(&flat, Some(100.0), 1.0, true);
        assert!(!gate.unwrap().passed);
        assert_eq!(size, Some(0));
        // A reference worse than the base is no better either.
        let worse = vec![step(0, -8.0, 4.0), step(1, 0.0, 0.0)];
        assert_eq!(choose_size(&worse, Some(100.0), 1.0, true).1, Some(0));
        // With no gate the same path is read as it stands.
        let (gate, size) = choose_size(&flat, Some(100.0), 1.0, false);
        assert!(gate.is_none());
        assert_eq!(size, Some(0));
        // No reference score, no selection.
        assert_eq!(choose_size(&steps, None, 1.0, true).1, None);
    }

    #[test]
    fn the_best_baseline_takes_the_smallest_size_within_the_margin_of_the_best_score() {
        // Size 2 scores lowest. Size 1 is 3 nats worse on a paired standard error of
        // sqrt(4) * sd = about 4.6; size 0 is 40 worse, the same on every subject (no spread).
        let mut steps = vec![
            step(0, 40.0, 1.0),
            step(1, 3.0, 1.0),
            step(2, 0.0, 1.0),
            step(3, 1.0, 1.0),
        ];
        let by_size = vec![
            vec![10.0, 10.0, 10.0, 10.0],
            vec![4.0, -3.0, 2.0, 0.0],
            vec![0.0, 0.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0, 0.0],
        ];
        let (best, chosen) = choose_by_best(&mut steps, &by_size, 1.0);
        assert_eq!(best, Some(2));
        assert_eq!(chosen, Some(1));
        assert_eq!(steps[0].difference_from_best, Some(40.0));
        assert!(steps[0].difference_from_best_se.unwrap() < 1e-9);
        // With no margin only the best is within it.
        assert_eq!(choose_by_best(&mut steps, &by_size, 0.0).1, Some(2));
        // No scored size, no choice.
        let mut unscored = vec![step(0, 0.0, 0.0)];
        unscored[0].held_out_score = None;
        assert_eq!(choose_by_best(&mut unscored, &by_size, 1.0), (None, None));
    }

    #[test]
    fn a_mixture_keeps_a_draw_without_a_term_in_its_denominator() {
        let (score, missing) = mixture(&[Some(2.0), None]);
        assert_eq!(missing, 1);
        assert!((score.unwrap() - (2.0 + math::ln(2.0))).abs() < 1e-12);
        assert_eq!(mixture(&[None, None]), (None, 2));
        let (score, _) = mixture(&[Some(1.0), Some(1.0)]);
        assert!((score.unwrap() - 1.0).abs() < 1e-12);
    }
}
