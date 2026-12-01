//! AALASSO on the bank (`docs/postre.md` section 7, "Draw AALASSO"): the adjusted adaptive LASSO
//! of Haem, Harling, Ayatollahi, Zare and Karlsson (J Pharmacokinet Pharmacodyn 2017;44:55–66),
//! and their adaptive LASSO beside it, as PsN's `lasso -adjusted` and `-adaptive` run them (its
//! user guide, "Lasso procedure"). They are methods of their own beside the group LASSO, which
//! they call and do not change.
//!
//! - `adaptive_adjusted` (**AALASSO**): the full model, every group at its richest form, is fitted
//!   on every subject with no penalty, and a group's weight is `sqrt(p_g) / sqrt(b_g' C_gg^-1 b_g)`,
//!   with `C` the coefficients' covariance from the objective's Hessian there. For one column it
//!   is the paper's `SE(b) / |b|` (its equation 11; PsN's coefficient `|b| / SE` multiplies the
//!   covariate, which is the same penalty); the group form, one over the root of the group's Wald
//!   statistic per column, is MANTRA's and is invariant to the columns' units.
//! - `adaptive` (**ALASSO**): the group LASSO is run first, penalty chosen by its own
//!   cross-validation, and a group's weight is `sqrt(p_g) / ||u_g b_g||` at that solution. A group
//!   the LASSO left out stays out.
//!
//! The LASSO's path, cross-validation and rule then run with those weights in place of
//! `sqrt(p_g)`. As in PsN the weights are computed once, on every subject, and held in every fold.
//! PsN takes the penalty at the cross-validation minimum (`lasso.rule: min`) and then drops a
//! group whose standardized coefficients there are all at or below 0.005 in magnitude
//! (`lasso.coefficient_cutoff`; the report lists it under `below_cutoff`). AALASSO's undeclared
//! rule is `one_se`, with no cutoff: a departure from PsN, made on the recorded runs
//! (`docs/postre.md` section 7). ALASSO keeps PsN's rule and cutoff.
//! A full model with no stationary fit in support, or whose Hessian there is not positive
//! definite, gives no AALASSO weights: the method is refused by name, never given a ridge.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::methods::{fit_structure, Penalty, Prepared, RecycledFit};
use crate::objective::BankObjective;

/// PsN's cutoff on a final (adaptive) LASSO coefficient of a standardized covariate: at or below
/// it the coefficient is set to zero (its user guide, "Computing final lasso coefficients").
pub const PSN_COEFFICIENT_CUTOFF: f64 = 0.005;

/// The trust region's budget for the full model's unpenalized fit.
pub const FULL_FIT_ITERATIONS: usize = 500;

/// The weights a LASSO request's groups are penalized with.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LassoWeights {
    /// The group LASSO: `sqrt(p_g)`.
    #[default]
    GroupSize,
    /// ALASSO: the full model's estimate.
    Adaptive,
    /// AALASSO: the full model's estimate against its standard error.
    AdaptiveAdjusted,
}

impl LassoWeights {
    pub fn is_group_size(&self) -> bool {
        *self == LassoWeights::GroupSize
    }

    /// The method's name on a bank.
    pub fn method(&self) -> &'static str {
        self.method_on(false)
    }

    /// The method's name: on the bank's objective, or on the production objective (`exact`).
    pub fn method_on(&self, exact: bool) -> &'static str {
        match (self, exact) {
            (LassoWeights::GroupSize, false) => "draw LASSO",
            (LassoWeights::Adaptive, false) => "draw ALASSO",
            (LassoWeights::AdaptiveAdjusted, false) => "draw AALASSO",
            (LassoWeights::GroupSize, true) => "exact LASSO",
            (LassoWeights::Adaptive, true) => "exact ALASSO",
            (LassoWeights::AdaptiveAdjusted, true) => "exact AALASSO",
        }
    }
}

/// One penalized group's weight.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupWeight {
    pub group: String,
    /// The group's columns.
    pub df: usize,
    /// None where ALASSO's first LASSO left the group out: it stays out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
    /// AALASSO: `b_g' C_gg^-1 b_g` at the full fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wald: Option<f64>,
}

/// What AALASSO (or ALASSO) read before its path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AalassoRecord {
    /// `draw AALASSO` or `draw ALASSO`.
    pub method: String,
    /// AALASSO: the full model's unpenalized fit on every subject.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_fit: Option<RecycledFit>,
    /// AALASSO: each full-model coefficient's standard error, from the objective's Hessian there.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub standard_errors: Vec<f64>,
    /// ALASSO: the penalty its first LASSO chose, and that solution's coefficients.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_lambda: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub initial_coefficients: Vec<f64>,
    pub groups: Vec<GroupWeight>,
}

/// The weights of `penalty`'s blocks from the full model's fit on `recycled`.
pub(crate) struct Weights {
    pub record: AalassoRecord,
    /// One per block of the penalty: zero where the block is unpenalized, infinite where the
    /// group is held out.
    pub blocks: Vec<f64>,
}

/// ALASSO's weights from its first LASSO's solution `beta` (the full structure's columns).
pub(crate) fn from_lasso(
    dictionary: &crate::candidates::Dictionary,
    units: &[f64],
    penalty: &Penalty,
    lambda: f64,
    beta: &[f64],
) -> Weights {
    let mut groups = Vec::new();
    let mut blocks = Vec::with_capacity(penalty.blocks.len());
    for ((block, &g), &base) in penalty
        .blocks
        .iter()
        .zip(&penalty.block_group)
        .zip(&penalty.weights)
    {
        if base == 0.0 {
            blocks.push(0.0);
            continue;
        }
        let strength = block
            .iter()
            .map(|&k| (units[k] * beta[k]).powi(2))
            .sum::<f64>()
            .sqrt();
        let weight = (strength > 0.0).then(|| (block.len() as f64).sqrt() / strength);
        groups.push(GroupWeight {
            group: dictionary.groups[g].id.clone(),
            df: block.len(),
            weight,
            wald: None,
        });
        blocks.push(weight.unwrap_or(f64::INFINITY));
    }
    Weights {
        record: AalassoRecord {
            method: LassoWeights::Adaptive.method().into(),
            full_fit: None,
            standard_errors: Vec::new(),
            initial_lambda: Some(lambda),
            initial_coefficients: beta.to_vec(),
            groups,
        },
        blocks,
    }
}

/// AALASSO's weights from the full model's fit on `recycled`.
pub(crate) fn from_full_model(
    recycled: &dyn BankObjective,
    prepared: &Prepared,
    penalty: &Penalty,
    start: &[f64],
) -> std::result::Result<Weights, String> {
    let kind = LassoWeights::AdaptiveAdjusted;
    let name = kind.method_on(prepared.exact.is_some());
    let refuse = |why: String| format!("the full model gives no {name} weights: {why}");
    let start = prepared.full_start.as_deref().unwrap_or(start);
    let full_fit =
        fit_structure(recycled, start, FULL_FIT_ITERATIONS, Some(prepared)).map_err(refuse)?;
    let p = recycled.coefficients();
    let mut x = full_fit.coefficients.clone();
    x.extend(full_fit.shared.iter().map(|value| value.value));
    let at = recycled
        .evaluate(&x)
        .map_err(|_| refuse("its fit is outside support".into()))?;
    let lower = mantra_model::cholesky(&at.hessian)
        .map_err(|_| refuse("its Hessian is not positive definite".into()))?;
    let covariance = mantra_engine::prior_whitening::inverse_from_cholesky(&lower)
        .map_err(|error| refuse(error.to_string()))?;
    let standard_errors: Vec<f64> = (0..p).map(|k| covariance[k][k].sqrt()).collect();
    let dictionary = recycled.dictionary();
    let mut groups = Vec::new();
    let mut blocks = Vec::with_capacity(penalty.blocks.len());
    for ((block, &g), &base) in penalty
        .blocks
        .iter()
        .zip(&penalty.block_group)
        .zip(&penalty.weights)
    {
        if base == 0.0 {
            blocks.push(0.0);
            continue;
        }
        let id = dictionary.groups[g].id.clone();
        let b: Vec<f64> = block.iter().map(|&k| x[k]).collect();
        let sub: Vec<Vec<f64>> = block
            .iter()
            .map(|&i| block.iter().map(|&j| covariance[i][j]).collect())
            .collect();
        let wald = mantra_model::cholesky(&sub)
            .and_then(|l| mantra_engine::solve_cholesky(&l, &b))
            .map(|solved| b.iter().zip(&solved).map(|(u, v)| u * v).sum::<f64>())
            .map_err(|error| refuse(format!("`{id}`: {error}")))?;
        if !(wald > 0.0 && wald.is_finite()) {
            return Err(refuse(format!(
                "`{id}` has no finite nonzero estimate there (Wald statistic {wald})"
            )));
        }
        let weight = (block.len() as f64).sqrt() / wald.sqrt();
        groups.push(GroupWeight {
            group: id,
            df: block.len(),
            weight: Some(weight),
            wald: Some(wald),
        });
        blocks.push(weight);
    }
    Ok(Weights {
        record: AalassoRecord {
            method: name.into(),
            full_fit: Some(full_fit),
            standard_errors,
            initial_lambda: None,
            initial_coefficients: Vec::new(),
            groups,
        },
        blocks,
    })
}
