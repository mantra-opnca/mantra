//! FREM on the draw bank (`docs/postre.md` section 7b, "FREM on the bank"): the full
//! random-effects reading of the covariates with no model refit. Each subject's individual
//! parameters and its covariate coordinates are jointly Gaussian,
//! `(phi_i, z_i) ~ N((theta, mu_z), Sigma)`, and the bank's draws integrate the individual
//! parameters out exactly as they do for a covariate map:
//!
//! `-ln p(y_i, z_i,O) = -ln N(z_O; mu_O, Sigma_OO) - ln (1/K) sum_k a_k N(phi_k; m_i, V_O)`,
//!
//! with `O` the covariates subject `i` has, `m_i = theta + B_O (z_i,O - mu_O)`,
//! `B_O = Sigma_phi,O Sigma_OO^-1` and `V_O = Sigma_phi,phi - B_O Sigma_O,phi`. The second term is
//! the draw objective's subject term at the location `m_i` and covariance `V_O`; a subject's
//! missing covariates are marginalized by leaving them out of `O`, never imputed. On complete data
//! this is the full fixed-effects model on the same coordinates plus the covariates' own Gaussian
//! density, as the native model is.
//!
//! The argument is `x = [theta; mu_z; c]`, `c` the joint factor's free log-Cholesky coordinates
//! (response rows first, as the native block). `B_O` and `V_O` are `mantra-frem`'s
//! `conditional_coefficients`, the function the native report reads, evaluated on second-order
//! duals once per missingness pattern; each subject's term is then differentiated in
//! `y_i = (m_i, c(V_O))` by the draw objective's closed forms and carried through that map, so the
//! value, gradient and Hessian are exact. The report is in the native report's shape
//! (`mantra_frem::report::FremSubsetReport`): conditional coefficients, remaining variance and
//! fraction explained per covariate subset, with delta-method standard errors from the
//! objective's Hessian.
//!
//! The estimand is the exact joint observed-data likelihood by importance sampling
//! (`ImportanceRecycledFremJointContinuous`), which the native model reads under
//! `LaplaceContinuous`; it is never ranked against a response-only objective.
//!
//! Categorical covariates take the native model's general location model (`categorical`): each
//! occupied cell of their levels has a probability (logits against the reference cell) and shifts
//! the means of the individual parameters and of the numeric covariates, the covariance shared.
//! A subject's cell is read, so the cells' term is the multinomial likelihood of the counts and
//! each subject's Gaussian is its cell's; a subject with no value of a categorical covariate is
//! refused by name (the native model's mixture over its cells is not on the bank). A cell with
//! fewer than `minimum_cell_subjects` subjects is refused, never pooled. The report gives each
//! cell's probability and its shift of every individual parameter given no numeric covariate and
//! given all of them, `delta_phi - B_S delta_z,S`.

// The dual arithmetic indexes several matrices by one counter.
#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;

use mantra_data::{SegmentedPopulation, SeriesValue};
use mantra_fit::rtr_core::{
    minimize_on_manifold, ManifoldObjective, MetricFrame, ObjectiveEvaluation, RtrCoreConfig,
};
use mantra_frem::coefficients::{cholesky_generic, conditional_coefficients, solve_generic};
use mantra_frem::report::{FremEffectReport, FremEstimate, FremParameterLink, FremSubsetReport};
use mantra_frem::FremCovariateRequest;
use mantra_manifolds::{ManifoldFactor, ProductManifold, ProductPoint};
use mantra_model::{DualNumber, FlatSquare, ForwardValue, SecondOrderDual};
use mantra_screening::covariate_score::candidates::CovariateFacts;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::individual::{gaussian_term, DrawSupportRule, IndividualBank, NoTerm};
use crate::objective::{RecycledEvaluation, SupportExit};
use crate::MATURITY;

pub const POSTRE_FREM_BANK_SCHEMA: &str = "mantra.postre-frem-bank/v1alpha1";
pub const DRAW_FREM_OBJECTIVE: &str = "ImportanceRecycledFremJointContinuous";

const HALF_LN_TWO_PI: f64 = 0.918_938_533_204_672_7;

/// FREM on the bank (`mantra postre frem`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremBankRequest {
    /// The modelled covariates, as `mantra frem construct` declares them.
    pub covariates: Vec<FremCovariateRequest>,
    /// Categorical covariates under the general location model, as `mantra frem construct`
    /// declares them: each cell of their levels has its probability and shifts the means of the
    /// individual parameters and of the numeric covariates, the covariance shared.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub categorical: Vec<mantra_frem::FremCategoricalRequest>,
    /// A cell with fewer subjects is refused by name, never pooled.
    #[serde(default = "default_minimum_cell_subjects")]
    pub minimum_cell_subjects: usize,
    /// The trust region's iteration budget.
    #[serde(default = "default_iterations")]
    pub max_iterations: usize,
}

fn default_iterations() -> usize {
    crate::aalasso::FULL_FIT_ITERATIONS
}

fn default_minimum_cell_subjects() -> usize {
    mantra_frem::DEFAULT_MINIMUM_CELL_SUBJECTS
}

/// One covariate as the bank read it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremBankCovariate {
    pub covariate: String,
    /// `identity` or `log`, and its reference.
    pub transform: String,
    pub reference: f64,
    /// Subjects with a value.
    pub observed: usize,
    /// The coordinate's estimated mean.
    pub mean: FremEstimate,
}

/// One occupied cell of the categorical covariates' levels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremBankCell {
    /// One level per categorical covariate; the first cell is the reference.
    pub levels: Vec<String>,
    pub subjects: usize,
    pub probability: FremEstimate,
}

/// A cell's shift of each individual parameter against the reference cell, given a subset of
/// the numeric covariates: `delta_phi - B_S delta_z,S`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremBankCellShift {
    pub levels: Vec<String>,
    /// The numeric covariates conditioned on.
    pub subset: Vec<String>,
    /// One per response effect, in the bank's order.
    pub effects: Vec<FremEstimate>,
}

/// The categorical covariates as the bank read them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremBankCategorical {
    pub covariates: Vec<String>,
    pub cells: Vec<FremBankCell>,
    /// Every non-reference cell, given no numeric covariate and given all of them.
    pub shifts: Vec<FremBankCellShift>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremBankReport {
    pub schema_version: String,
    pub maturity: String,
    pub bank_digest: String,
    pub objective: String,
    pub request: FremBankRequest,
    /// The joint objective at its fit, and the trust region's stop.
    pub value: f64,
    pub stop: String,
    pub covariates: Vec<FremBankCovariate>,
    /// The response effects, in the bank's order, then the covariates.
    pub joint_labels: Vec<String>,
    pub joint_covariance: Vec<Vec<f64>>,
    /// The response locations' estimates.
    pub locations: Vec<FremEstimate>,
    /// No covariate, each alone, and all, in the native report's shape.
    pub subsets: Vec<FremSubsetReport>,
    /// The categorical covariates' cells and their shifts, where any is declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub categorical: Option<FremBankCategorical>,
    /// The missingness patterns and how many subjects have each.
    pub patterns: Vec<(Vec<String>, usize)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub redraws: Vec<crate::individual::RedrawRound>,
    pub note: String,
}

const NOTE: &str = "Associations conditional on the named subset, from the joint Gaussian of the \
                    individual parameters and the covariate coordinates fitted on the bank's \
                    draws; the standard errors are from that objective's Hessian and carry \
                    neither the held parameters' uncertainty nor the importance estimate's Monte \
                    Carlo error. Not ranked against a response-only objective.";

/// The covariate coordinates of the bank's subjects.
pub struct FremData {
    pub names: Vec<String>,
    /// `[subject][covariate]`, none where the subject lacks the covariate.
    pub z: Vec<Vec<Option<f64>>>,
    /// The categorical covariates, and the cells of their levels the subjects occupy: the
    /// reference cell first (one empty cell where there is no categorical covariate).
    pub categorical: Vec<String>,
    pub cells: Vec<Vec<String>>,
    /// Each subject's cell.
    pub cell_of: Vec<usize>,
}

/// Reads the request's covariates for the bank's subjects.
pub fn frem_data(
    bank: &IndividualBank,
    population: &SegmentedPopulation,
    request: &FremBankRequest,
) -> Result<FremData> {
    let refuse = |message: String| Err(MantraError::Validation(message));
    if request.covariates.is_empty() && request.categorical.is_empty() {
        return refuse("FREM on the bank needs at least one covariate".into());
    }
    let mut names = Vec::new();
    let mut z = vec![Vec::new(); bank.subjects.len()];
    for covariate in &request.covariates {
        if names.contains(&covariate.covariate) {
            return refuse(format!(
                "covariate `{}` is declared twice",
                covariate.covariate
            ));
        }
        let Some(facts) = CovariateFacts::of(population, &covariate.covariate) else {
            return refuse(format!(
                "the events declare no covariate `{}`",
                covariate.covariate
            ));
        };
        if !facts.time_invariant {
            return refuse(format!(
                "`{}` is a series; FREM on the bank reads time-invariant covariates",
                covariate.covariate
            ));
        }
        for (i, subject) in bank.subjects.iter().enumerate() {
            let value = match facts.values.get(&subject.subject).and_then(|v| v.first()) {
                Some(SeriesValue::Number(value)) => Some(covariate.transform.coordinate(*value)?),
                Some(SeriesValue::Level(_)) => {
                    return refuse(format!(
                        "`{}` is categorical: declare it under `categorical`",
                        covariate.covariate
                    ))
                }
                None => None,
            };
            z[i].push(value);
        }
        names.push(covariate.covariate.clone());
    }
    for (k, name) in names.iter().enumerate() {
        if z.iter().filter(|row| row[k].is_some()).count() < 2 {
            return refuse(format!("fewer than two subjects carry `{name}`"));
        }
    }
    // The categorical covariates' cells.
    let mut categorical = Vec::new();
    let mut levels: Vec<Vec<String>> = vec![Vec::new(); bank.subjects.len()];
    let mut reference = Vec::new();
    for covariate in &request.categorical {
        let name = &covariate.covariate;
        if categorical.contains(name) || names.contains(name) {
            return refuse(format!("covariate `{name}` is declared twice"));
        }
        if covariate.model != Default::default() || covariate.shifts.is_some() {
            return refuse(format!(
                "`{name}`: FREM on the bank models a categorical covariate by the general \
                 location model with every mean shifted (no threshold model, no `shifts` list)"
            ));
        }
        let Some(facts) = CovariateFacts::of(population, name) else {
            return refuse(format!("the events declare no covariate `{name}`"));
        };
        if !facts.time_invariant {
            return refuse(format!("`{name}` is a series"));
        }
        for (i, subject) in bank.subjects.iter().enumerate() {
            match facts.values.get(&subject.subject).and_then(|v| v.first()) {
                Some(SeriesValue::Level(level)) => levels[i].push(level.clone()),
                Some(SeriesValue::Number(_)) => {
                    return refuse(format!(
                        "`{name}` is numeric: declare it under `covariates`"
                    ))
                }
                None => {
                    return refuse(format!(
                        "subject `{}` has no value of the categorical covariate `{name}`: the \
                         mixture over its cells is not on the bank yet (the native model \
                         marginalizes it)",
                        subject.subject
                    ))
                }
            }
        }
        categorical.push(name.clone());
        reference.push(covariate.reference.clone());
    }
    let mut cells: Vec<Vec<String>> = levels.clone();
    cells.sort();
    cells.dedup();
    if !categorical.is_empty() {
        let Some(position) = cells.iter().position(|cell| *cell == reference) else {
            return refuse(format!("no subject is in the reference cell {reference:?}"));
        };
        let first = cells.remove(position);
        cells.insert(0, first);
    }
    let cell_of: Vec<usize> = levels
        .iter()
        .map(|cell| {
            cells
                .iter()
                .position(|c| c == cell)
                .expect("an occupied cell")
        })
        .collect();
    for (c, cell) in cells.iter().enumerate() {
        let count = cell_of.iter().filter(|&&k| k == c).count();
        if !categorical.is_empty() && count < request.minimum_cell_subjects {
            return refuse(format!(
                "the cell {cell:?} holds {count} subject(s), fewer than `minimum_cell_subjects` \
                 ({}); a sparse cell is refused, never pooled",
                request.minimum_cell_subjects
            ));
        }
    }
    Ok(FremData {
        names,
        z,
        categorical,
        cells,
        cell_of,
    })
}

/// A pattern: the observed covariates and the cell, with the subjects (bank order) that have it.
type Pattern = ((Vec<usize>, usize), Vec<usize>);

/// The joint objective over one bank.
pub struct FremObjective<'a> {
    pub bank: &'a IndividualBank,
    pub data: &'a FremData,
    pub rule: DrawSupportRule,
    /// The joint factor's free coordinates `(row, column)`, row-major, dense.
    entries: Vec<(usize, usize)>,
    /// The response block's dense coordinates `(row, column)`.
    response_entries: Vec<(usize, usize)>,
    /// Subjects (bank order) per pattern of observed covariates and cell, patterns by first
    /// subject.
    patterns: Vec<Pattern>,
}

fn dense_entries(n: usize) -> Vec<(usize, usize)> {
    (0..n).flat_map(|a| (0..=a).map(move |b| (a, b))).collect()
}

fn variable(value: f64, index: usize, n: usize) -> SecondOrderDual {
    let mut gradient = vec![0.0; n];
    gradient[index] = 1.0;
    SecondOrderDual {
        value,
        gradient,
        hessian: FlatSquare::zeros(n),
    }
}

impl<'a> FremObjective<'a> {
    pub fn new(bank: &'a IndividualBank, data: &'a FremData) -> Self {
        let (q, k) = (bank.axes.len(), data.names.len());
        let mut patterns: Vec<Pattern> = Vec::new();
        for (i, row) in data.z.iter().enumerate() {
            let observed: Vec<usize> = (0..k).filter(|&c| row[c].is_some()).collect();
            let key = (observed, data.cell_of[i]);
            match patterns.iter_mut().find(|(o, _)| *o == key) {
                Some((_, subjects)) => subjects.push(i),
                None => patterns.push((key, vec![i])),
            }
        }
        Self {
            bank,
            data,
            rule: DrawSupportRule::default(),
            entries: dense_entries(q + k),
            response_entries: dense_entries(q),
            patterns,
        }
    }

    fn q(&self) -> usize {
        self.bank.axes.len()
    }

    fn k(&self) -> usize {
        self.data.names.len()
    }

    pub fn dimension(&self) -> usize {
        let extra = self.data.cells.len() - 1;
        self.shifts_from() + extra * (self.q() + self.k()) + extra
    }

    /// The first coordinate after the locations, means and joint factor.
    fn shifts_from(&self) -> usize {
        self.q() + self.k() + self.entries.len()
    }

    /// The coordinate of cell `cell`'s shift of individual parameter `a` (`cell > 0`).
    fn shift_parameter(&self, cell: usize, a: usize) -> usize {
        self.shifts_from() + (cell - 1) * (self.q() + self.k()) + a
    }

    /// The coordinate of cell `cell`'s shift of covariate `c`'s mean (`cell > 0`).
    fn shift_covariate(&self, cell: usize, c: usize) -> usize {
        self.shift_parameter(cell, self.q()) + c
    }

    /// The coordinate of cell `cell`'s logit against the reference cell (`cell > 0`).
    fn logit(&self, cell: usize) -> usize {
        self.shifts_from() + (self.data.cells.len() - 1) * (self.q() + self.k()) + cell - 1
    }

    /// The coordinate labels: locations, covariate means, the joint factor.
    pub fn labels(&self) -> Vec<String> {
        let mut labels: Vec<String> = self
            .bank
            .axes
            .iter()
            .map(|a| a.coordinate.clone())
            .collect();
        labels.extend(
            self.data
                .names
                .iter()
                .map(|name| format!("frem_mean_{name}")),
        );
        labels.extend(
            self.entries
                .iter()
                .map(|(a, b)| format!("frem_joint_log_cholesky_{a}_{b}")),
        );
        let cells = &self.data.cells;
        for cell in &cells[1..] {
            let name = cell.join("_");
            labels.extend(
                self.bank
                    .axes
                    .iter()
                    .map(|a| format!("frem_shift_{name}_{}", a.coordinate)),
            );
            labels.extend(
                self.data
                    .names
                    .iter()
                    .map(|c| format!("frem_shift_{name}_{c}")),
            );
        }
        labels.extend(
            cells[1..]
                .iter()
                .map(|cell| format!("frem_cell_logit_{}", cell.join("_"))),
        );
        labels
    }

    /// The start: the base fit's locations and Omega factor, each covariate's observed mean and
    /// standard deviation, no association.
    pub fn start(&self) -> Vec<f64> {
        let (q, k) = (self.q(), self.k());
        let mut x: Vec<f64> = self.bank.axes.iter().map(|axis| axis.base).collect();
        let mut spreads = Vec::new();
        for c in 0..k {
            let values: Vec<f64> = self.data.z.iter().filter_map(|row| row[c]).collect();
            let n = values.len() as f64;
            let mean = values.iter().sum::<f64>() / n;
            let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
            x.push(mean);
            spreads.push(variance.max(f64::MIN_POSITIVE).sqrt());
        }
        let base = self.bank.omega.lower(q, &self.bank.omega.base);
        for &(a, b) in &self.entries {
            x.push(if a < q {
                if a == b {
                    mantra_types::math::ln(base[a][a])
                } else {
                    base[a][b]
                }
            } else if a == b {
                mantra_types::math::ln(spreads[a - q])
            } else {
                0.0
            });
        }
        // No shift, and each cell's observed share.
        let cells = self.data.cells.len();
        x.extend(std::iter::repeat_n(0.0, (cells - 1) * (q + k)));
        let count = |cell: usize| self.data.cell_of.iter().filter(|&&c| c == cell).count() as f64;
        x.extend((1..cells).map(|cell| mantra_types::math::ln(count(cell) / count(0))));
        x
    }

    /// The joint covariance on duals seeded at `x`, lower triangle.
    fn joint<T: DualNumber>(
        &self,
        seed: &dyn Fn(f64, usize) -> T,
        x: &[f64],
    ) -> Result<Vec<Vec<T>>> {
        let n = self.q() + self.k();
        let dimension = self.dimension();
        let mut lower: Vec<Vec<T>> = (0..n)
            .map(|_| (0..n).map(|_| T::constant(0.0, dimension)).collect())
            .collect();
        for (e, &(a, b)) in self.entries.iter().enumerate() {
            let coordinate = seed(x[n + e], n + e);
            lower[a][b] = if a == b { coordinate.exp() } else { coordinate };
        }
        Ok((0..n)
            .map(|a| {
                (0..=a)
                    .map(|b| {
                        let mut value = T::constant(0.0, dimension);
                        for c in 0..=b {
                            value = value.add(&lower[a][c].multiply(&lower[b][c]));
                        }
                        value
                    })
                    .collect()
            })
            .collect())
    }

    /// The joint covariance at `x`.
    pub fn covariance(&self, x: &[f64]) -> Result<Vec<Vec<f64>>> {
        let n = self.q() + self.k();
        let sigma = self.joint::<ForwardValue>(
            &|value, _| ForwardValue {
                value,
                derivatives: Vec::new(),
            },
            x,
        )?;
        Ok((0..n)
            .map(|a| (0..n).map(|b| sigma[a.max(b)][a.min(b)].value).collect())
            .collect())
    }

    /// A pattern's map to each subject's Gaussian: `B_O`, and `V_O`'s factor coordinates.
    #[allow(clippy::type_complexity)]
    fn conditional<T: DualNumber>(
        &self,
        sigma: &[Vec<T>],
        observed: &[usize],
    ) -> Result<(Vec<Vec<T>>, Vec<T>, Vec<Vec<T>>)> {
        let q = self.q();
        let omega = |a: usize, b: usize| sigma[a.max(b)][a.min(b)].clone();
        let conditional = conditional_coefficients(&omega, q, observed)?;
        let factor = cholesky_generic(&conditional.remaining)?;
        let mut coordinates = Vec::with_capacity(self.response_entries.len());
        for &(a, b) in &self.response_entries {
            coordinates.push(if a == b {
                factor[a][a].log()?
            } else {
                factor[a][b].clone()
            });
        }
        Ok((conditional.coefficients, coordinates, factor))
    }

    /// Subject `i`'s location and covariance factor under `x` (values only).
    pub fn subject_gaussian(&self, x: &[f64], i: usize) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        let (q, k) = (self.q(), self.k());
        let sigma = self.joint::<ForwardValue>(
            &|value, _| ForwardValue {
                value,
                derivatives: Vec::new(),
            },
            x,
        )?;
        let observed: Vec<usize> = (0..k).filter(|&c| self.data.z[i][c].is_some()).collect();
        let (b, _, factor) = self.conditional(&sigma, &observed)?;
        let cell = self.data.cell_of[i];
        let shift = |index: usize| if cell > 0 { x[index] } else { 0.0 };
        let mu = (0..q)
            .map(|a| {
                x[a] + shift(self.shift_parameter(cell.max(1), a))
                    + observed
                        .iter()
                        .enumerate()
                        .map(|(j, &c)| {
                            b[a][j].value
                                * (self.data.z[i][c].unwrap()
                                    - x[q + c]
                                    - shift(self.shift_covariate(cell.max(1), c)))
                        })
                        .sum::<f64>()
            })
            .collect();
        let lower = (0..q)
            .map(|a| (0..q).map(|c| factor[a][c].value).collect())
            .collect();
        Ok((mu, lower))
    }

    /// The objective with its gradient and Hessian, or which subjects' draws do not cover it.
    #[allow(clippy::needless_range_loop)]
    pub fn evaluate(&self, x: &[f64]) -> std::result::Result<RecycledEvaluation, FremExit> {
        let q = self.q();
        let n = self.dimension();
        let numerical = |error: MantraError| FremExit::Numerical(error.to_string());
        let sigma = self
            .joint::<SecondOrderDual>(&|value, index| variable(value, index, n), x)
            .map_err(numerical)?;
        let dy = q + self.response_entries.len();
        let mut value = 0.0;
        let mut gradient = vec![0.0; n];
        let mut hessian = vec![vec![0.0; n]; n];
        let mut blocked: Vec<(usize, bool)> = Vec::new();
        // The cells' multinomial term, in the logits against the reference cell.
        let cells = self.data.cells.len();
        if cells > 1 {
            let total = self.data.cell_of.len() as f64;
            let logits: Vec<f64> = (0..cells)
                .map(|cell| if cell == 0 { 0.0 } else { x[self.logit(cell)] })
                .collect();
            let normalizer = mantra_types::math::log_sum_exp(&logits);
            let share: Vec<f64> = logits
                .iter()
                .map(|a| mantra_types::math::exp(a - normalizer))
                .collect();
            for cell in 0..cells {
                let count = self.data.cell_of.iter().filter(|&&c| c == cell).count() as f64;
                value -= count * (logits[cell] - normalizer);
                if cell > 0 {
                    gradient[self.logit(cell)] += total * share[cell] - count;
                    for other in 1..cells {
                        hessian[self.logit(cell)][self.logit(other)] += total
                            * (f64::from(cell == other) * share[cell] - share[cell] * share[other]);
                    }
                }
            }
        }
        for ((observed, cell), subjects) in &self.patterns {
            let cell = *cell;
            let s = observed.len();
            // A cell's shift of a mean: the reference cell's is zero and has no coordinate.
            let shift = |index: usize| if cell > 0 { x[index] } else { 0.0 };
            let (b, coordinates, factor) = self.conditional(&sigma, observed).map_err(numerical)?;
            // The covariates' own density over the pattern's subjects, from their moments about
            // the means.
            if s > 0 {
                let count = subjects.len() as f64;
                let means: Vec<SecondOrderDual> = observed
                    .iter()
                    .map(|&c| {
                        let mean = variable(x[q + c], q + c, n);
                        if cell > 0 {
                            let index = self.shift_covariate(cell, c);
                            mean.add(&variable(x[index], index, n))
                        } else {
                            mean
                        }
                    })
                    .collect();
                let block: Vec<Vec<SecondOrderDual>> = observed
                    .iter()
                    .map(|&c| {
                        observed
                            .iter()
                            .map(|&d| sigma[(q + c).max(q + d)][(q + c).min(q + d)].clone())
                            .collect()
                    })
                    .collect();
                let lower = cholesky_generic(&block).map_err(numerical)?;
                let mut term = SecondOrderDual::constant(count * s as f64 * HALF_LN_TWO_PI, n);
                for j in 0..s {
                    term = term.add(&lower[j][j].log().map_err(numerical)?.scale(count));
                }
                let z = |i: usize, j: usize| self.data.z[i][observed[j]].expect("observed");
                for l in 0..s {
                    // Column `l` of `S = sum_i (z_i - mu)(z_i - mu)'`.
                    let column: Vec<SecondOrderDual> = (0..s)
                        .map(|j| {
                            let cross: f64 = subjects.iter().map(|&i| z(i, j) * z(i, l)).sum();
                            let sum_j: f64 = subjects.iter().map(|&i| z(i, j)).sum();
                            let sum_l: f64 = subjects.iter().map(|&i| z(i, l)).sum();
                            SecondOrderDual::constant(cross, n)
                                .subtract(&means[l].scale(sum_j))
                                .subtract(&means[j].scale(sum_l))
                                .add(&means[j].multiply(&means[l]).scale(count))
                        })
                        .collect();
                    term = term.add(&solve_generic(&lower, &column)[l].scale(0.5));
                }
                value += term.value;
                for a in 0..n {
                    gradient[a] += term.gradient[a];
                    for c in 0..n {
                        hessian[a][c] += term.hessian[a][c];
                    }
                }
            }
            // Each subject's draw term in `y = (m_i, c(V_O))`.
            let lower: Vec<Vec<f64>> = (0..q)
                .map(|a| (0..q).map(|c| factor[a][c].value).collect())
                .collect();
            let terms = mantra_exec::map(mantra_exec::Axis::Subject, subjects, |&i| {
                let subject = &self.bank.subjects[i];
                let d: Vec<f64> = observed
                    .iter()
                    .map(|&c| {
                        self.data.z[i][c].expect("observed")
                            - x[q + c]
                            - shift(self.shift_covariate(cell.max(1), c))
                    })
                    .collect();
                let mu: Vec<f64> = (0..q)
                    .map(|a| {
                        x[a] + shift(self.shift_parameter(cell.max(1), a))
                            + (0..s).map(|j| b[a][j].value * d[j]).sum::<f64>()
                    })
                    .collect();
                if !subject.failed.is_empty() {
                    return (d, Err(NoTerm::Failed));
                }
                (
                    d,
                    gaussian_term(
                        subject,
                        &mu,
                        &lower,
                        &self.response_entries,
                        &self.rule,
                        true,
                    ),
                )
            });
            // Sums over the pattern of what multiplies the map's second derivatives.
            let mut weight_b = vec![vec![0.0; s]; q];
            let mut weight_mu = vec![0.0; q];
            let mut weight_c = vec![0.0; dy - q];
            for (&i, (d, term)) in subjects.iter().zip(terms) {
                let term = match term {
                    Ok(term) => term,
                    Err(why) => {
                        blocked.push((i, matches!(why, NoTerm::Failed)));
                        continue;
                    }
                };
                value += term.value;
                // The map's Jacobian rows.
                let mut jacobian = vec![vec![0.0; n]; dy];
                for a in 0..q {
                    jacobian[a][a] = 1.0;
                    if cell > 0 {
                        jacobian[a][self.shift_parameter(cell, a)] = 1.0;
                    }
                    for j in 0..s {
                        for t in 0..n {
                            jacobian[a][t] += d[j] * b[a][j].gradient[t];
                        }
                        jacobian[a][q + observed[j]] -= b[a][j].value;
                        if cell > 0 {
                            jacobian[a][self.shift_covariate(cell, observed[j])] -= b[a][j].value;
                        }
                    }
                }
                for e in 0..dy - q {
                    jacobian[q + e].copy_from_slice(&coordinates[e].gradient);
                }
                let gy: Vec<f64> = term.mean.iter().map(|m| -m).collect();
                for a in 0..dy {
                    for t in 0..n {
                        gradient[t] += jacobian[a][t] * gy[a];
                    }
                }
                let carried: Vec<Vec<f64>> = (0..dy)
                    .map(|a| {
                        (0..n)
                            .map(|t| (0..dy).map(|c| term.hessian[a][c] * jacobian[c][t]).sum())
                            .collect()
                    })
                    .collect();
                for t in 0..n {
                    for u in 0..n {
                        hessian[t][u] +=
                            (0..dy).map(|a| jacobian[a][t] * carried[a][u]).sum::<f64>();
                    }
                }
                for a in 0..q {
                    weight_mu[a] += gy[a];
                    for j in 0..s {
                        weight_b[a][j] += gy[a] * d[j];
                    }
                }
                for e in 0..dy - q {
                    weight_c[e] += gy[q + e];
                }
            }
            for a in 0..q {
                for j in 0..s {
                    let mean = q + observed[j];
                    for t in 0..n {
                        for u in 0..n {
                            hessian[t][u] += weight_b[a][j] * b[a][j].hessian[t][u];
                        }
                        // d m_a = ... - B_aj d mu_j: the cross term of B's gradient with mu_j, and
                        // with the cell's shift of that mean.
                        hessian[t][mean] -= weight_mu[a] * b[a][j].gradient[t];
                        hessian[mean][t] -= weight_mu[a] * b[a][j].gradient[t];
                        if cell > 0 {
                            let moved = self.shift_covariate(cell, observed[j]);
                            hessian[t][moved] -= weight_mu[a] * b[a][j].gradient[t];
                            hessian[moved][t] -= weight_mu[a] * b[a][j].gradient[t];
                        }
                    }
                }
            }
            for e in 0..dy - q {
                for t in 0..n {
                    for u in 0..n {
                        hessian[t][u] += weight_c[e] * coordinates[e].hessian[t][u];
                    }
                }
            }
        }
        if !blocked.is_empty() {
            blocked.sort_unstable();
            return Err(FremExit::Support(SupportExit {
                augmentation_required: blocked.iter().filter(|(_, failed)| !failed).count(),
                refit_required: blocked.iter().filter(|(_, failed)| *failed).count(),
                first_subject: blocked[0].0,
            }));
        }
        Ok(RecycledEvaluation {
            value,
            gradient,
            hessian,
        })
    }
}

/// Why the joint objective has no value at a point.
#[derive(Debug, Clone, PartialEq)]
pub enum FremExit {
    /// Subjects' draws do not cover their terms there.
    Support(SupportExit),
    /// The joint covariance has no factor there.
    Numerical(String),
}

struct Adapter<'a, 'b> {
    objective: &'a FremObjective<'b>,
    blocked: std::collections::BTreeSet<usize>,
}

impl ManifoldObjective for Adapter<'_, '_> {
    fn evaluate(&mut self, x: &[f64]) -> Result<ObjectiveEvaluation> {
        Ok(match self.objective.evaluate(x) {
            Ok(e) => {
                let metric = if mantra_model::cholesky(&e.hessian).is_ok() {
                    e.hessian.clone()
                } else {
                    mantra_fit::group_lasso::floored(&e.hessian)?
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
                if let FremExit::Support(exit) = &exit {
                    self.blocked.insert(exit.first_subject);
                }
                ObjectiveEvaluation {
                    value: None,
                    feasible: false,
                    gradient: Vec::new(),
                    hessian: None,
                    metric: None,
                    note: Some(format!("{exit:?}")),
                }
            }
        })
    }
}

/// The joint fit from `start`: the point, its evaluation and the stop; or why there is none, with
/// where it stopped and the subjects whose support it left.
#[allow(clippy::type_complexity)]
pub fn fit_frem(
    objective: &FremObjective<'_>,
    start: &[f64],
    max_iterations: usize,
) -> std::result::Result<
    (Vec<f64>, RecycledEvaluation, String),
    (String, Option<Vec<f64>>, Vec<usize>),
> {
    let n = objective.dimension();
    let manifold = ProductManifold::new(vec![ManifoldFactor::Real { dimension: n }]);
    let defaults = mantra_fit::FitConfig::default();
    let config = RtrCoreConfig {
        max_iterations,
        gradient_tolerance: defaults.gradient_tolerance,
        objective_tolerance: defaults.objective_tolerance,
        metric_frame: MetricFrame::Chart,
        ..RtrCoreConfig::default()
    };
    let mut adapter = Adapter {
        objective,
        blocked: Default::default(),
    };
    let result = ProductPoint::from_coordinates(&manifold, start)
        .and_then(|point| minimize_on_manifold(&manifold, &mut adapter, &point, &config))
        .map_err(|error| (error.to_string(), None, Vec::new()))?;
    let at = objective
        .evaluate(&result.natural)
        .map_err(|exit| (format!("the fit ended at {exit:?}"), None, Vec::new()))?;
    if result.converged {
        return Ok((result.natural, at, format!("{:?}", result.reason)));
    }
    let decrement = crate::methods::newton_decrement(&at.gradient, &at.hessian);
    match decrement {
        Some(decrement) if decrement <= crate::methods::NEWTON_DECREMENT_TOLERANCE => Ok((
            result.natural,
            at,
            format!("{:?}, Newton decrement {decrement:.1e}", result.reason),
        )),
        other => Err((
            match other {
                Some(decrement) => format!(
                    "not stationary: {:?} with a Newton decrement of {decrement:.3e} nats",
                    result.reason
                ),
                None => format!(
                    "not stationary: {:?} where the Hessian is not positive definite",
                    result.reason
                ),
            },
            Some(result.natural),
            adapter.blocked.into_iter().collect(),
        )),
    }
}

/// The report at the fit `x` (its evaluation `at`).
#[allow(clippy::needless_range_loop)]
pub fn frem_report(
    objective: &FremObjective<'_>,
    request: &FremBankRequest,
    x: &[f64],
    at: &RecycledEvaluation,
    stop: String,
) -> Result<FremBankReport> {
    let (q, k) = (objective.q(), objective.k());
    let n = objective.dimension();
    let lower = mantra_model::cholesky(&at.hessian).map_err(|_| {
        MantraError::Numerical(
            "FREM on the bank: the Hessian at the fit is not positive definite".into(),
        )
    })?;
    let covariance = mantra_engine::prior_whitening::inverse_from_cholesky(&lower)?;
    let estimate = |value: &ForwardValue| -> FremEstimate {
        let g = &value.derivatives;
        let variance: f64 = (0..n)
            .map(|a| g[a] * (0..n).map(|b| covariance[a][b] * g[b]).sum::<f64>())
            .sum();
        FremEstimate {
            estimate: value.value,
            standard_error: Some(variance.max(0.0).sqrt()),
            draw_quantiles: None,
        }
    };
    let seed = |value: f64, index: usize| {
        let mut derivatives = vec![0.0; n];
        derivatives[index] = 1.0;
        ForwardValue { value, derivatives }
    };
    let sigma = objective.joint::<ForwardValue>(&seed, x)?;
    let omega = |a: usize, b: usize| sigma[a.max(b)][a.min(b)].clone();
    let mut subsets: Vec<(Vec<usize>, &str)> = vec![(Vec::new(), "none")];
    subsets.extend((0..k).map(|c| (vec![c], "marginal")));
    if k > 1 {
        subsets.push(((0..k).collect(), "all"));
    }
    let one = ForwardValue::constant(1.0, n);
    let mut reports = Vec::new();
    for (subset, kind) in subsets {
        let conditional = conditional_coefficients(&omega, q, &subset)?;
        let effects = (0..q)
            .map(|r| {
                let axis = &objective.bank.axes[r];
                let marginal = omega(r, r);
                let remaining = &conditional.remaining[r][r];
                FremEffectReport {
                    effect: axis
                        .effect
                        .clone()
                        .unwrap_or_else(|| axis.coordinate.clone()),
                    link: match axis.chart.as_str() {
                        "log" => FremParameterLink::Log {
                            individual: axis.individual_parameter.clone(),
                            theta: axis.population.clone(),
                        },
                        "identity" => FremParameterLink::Identity {
                            individual: axis.individual_parameter.clone(),
                            theta: axis.population.clone(),
                        },
                        _ => FremParameterLink::Unrecognized,
                    },
                    coefficients: conditional.coefficients[r].iter().map(&estimate).collect(),
                    marginal_variance: estimate(&marginal),
                    remaining_variance: estimate(remaining),
                    fraction_explained: estimate(&one.subtract(&remaining.divide(&marginal))),
                    contrasts: Vec::new(),
                }
            })
            .collect();
        reports.push(FremSubsetReport {
            subset: subset
                .iter()
                .map(|&c| objective.data.names[c].clone())
                .collect(),
            kind: kind.into(),
            effects,
            remaining_covariance: conditional
                .remaining
                .iter()
                .map(|row| row.iter().map(|v| v.value).collect())
                .collect(),
        });
    }
    let mut joint_labels: Vec<String> = objective
        .bank
        .axes
        .iter()
        .map(|axis| {
            axis.effect
                .clone()
                .unwrap_or_else(|| axis.coordinate.clone())
        })
        .collect();
    joint_labels.extend(objective.data.names.iter().cloned());
    let covariates = request
        .covariates
        .iter()
        .enumerate()
        .map(|(c, covariate)| FremBankCovariate {
            covariate: covariate.covariate.clone(),
            transform: covariate.transform.name().into(),
            reference: covariate.transform.reference(),
            observed: objective
                .data
                .z
                .iter()
                .filter(|row| row[c].is_some())
                .count(),
            mean: estimate(&seed(x[q + c], q + c)),
        })
        .collect();
    // The cells: each one's probability, and its shift of every individual parameter given no
    // numeric covariate and given all of them.
    let cells = objective.data.cells.len();
    let categorical = if cells > 1 {
        let logit = |cell: usize| -> ForwardValue {
            if cell == 0 {
                ForwardValue::constant(0.0, n)
            } else {
                seed(x[objective.logit(cell)], objective.logit(cell))
            }
        };
        let mut total = ForwardValue::constant(0.0, n);
        for cell in 0..cells {
            total = total.add(&logit(cell).exp());
        }
        let cell_reports = (0..cells)
            .map(|cell| FremBankCell {
                levels: objective.data.cells[cell].clone(),
                subjects: objective
                    .data
                    .cell_of
                    .iter()
                    .filter(|&&c| c == cell)
                    .count(),
                probability: estimate(&logit(cell).exp().divide(&total)),
            })
            .collect();
        let mut shifts = Vec::new();
        let subsets: Vec<Vec<usize>> = if k > 0 {
            vec![Vec::new(), (0..k).collect()]
        } else {
            vec![Vec::new()]
        };
        for cell in 1..cells {
            for subset in &subsets {
                let conditional = conditional_coefficients(&omega, q, subset)?;
                let effects = (0..q)
                    .map(|r| {
                        let index = objective.shift_parameter(cell, r);
                        let mut value = seed(x[index], index);
                        for (position, &c) in subset.iter().enumerate() {
                            let moved = objective.shift_covariate(cell, c);
                            value = value.subtract(
                                &conditional.coefficients[r][position]
                                    .multiply(&seed(x[moved], moved)),
                            );
                        }
                        estimate(&value)
                    })
                    .collect();
                shifts.push(FremBankCellShift {
                    levels: objective.data.cells[cell].clone(),
                    subset: subset
                        .iter()
                        .map(|&c| objective.data.names[c].clone())
                        .collect(),
                    effects,
                });
            }
        }
        Some(FremBankCategorical {
            covariates: objective.data.categorical.clone(),
            cells: cell_reports,
            shifts,
        })
    } else {
        None
    };
    let mut patterns: BTreeMap<Vec<String>, usize> = BTreeMap::new();
    for ((observed, _), subjects) in &objective.patterns {
        let names = observed
            .iter()
            .map(|&c| objective.data.names[c].clone())
            .collect();
        *patterns.entry(names).or_default() += subjects.len();
    }
    Ok(FremBankReport {
        schema_version: POSTRE_FREM_BANK_SCHEMA.into(),
        maturity: MATURITY.into(),
        bank_digest: objective.bank.digest.clone().unwrap_or_default(),
        objective: DRAW_FREM_OBJECTIVE.into(),
        request: request.clone(),
        value: at.value,
        stop,
        covariates,
        joint_labels,
        joint_covariance: objective.covariance(x)?,
        locations: (0..q).map(|a| estimate(&seed(x[a], a))).collect(),
        subsets: reports,
        categorical,
        patterns: patterns.into_iter().collect(),
        redraws: Vec::new(),
        note: NOTE.into(),
    })
}

/// FREM on `bank`, its fit followed through redraws where it leaves a subject's support
/// (`crate::follow`): where the fit stops, the subjects whose draws no longer cover their terms
/// are redrawn at their posteriors under the joint model there, and the fit continues.
pub fn run_frem(
    inputs: &crate::BankInputs<'_>,
    bank: &IndividualBank,
    request: &FremBankRequest,
    follow_rounds: usize,
) -> Result<FremBankReport> {
    use crate::individual::{log_weights, moments, normalized, redraw_subjects, RedrawRound};
    let mut bank = bank.clone();
    let mut rounds: Vec<RedrawRound> = Vec::new();
    let mut start: Option<Vec<f64>> = None;
    loop {
        let data = frem_data(&bank, inputs.population, request)?;
        let objective = FremObjective::new(&bank, &data);
        let from = start.clone().unwrap_or_else(|| objective.start());
        match fit_frem(&objective, &from, request.max_iterations) {
            Ok((x, at, stop)) => {
                let mut report = frem_report(&objective, request, &x, &at, stop)?;
                report.redraws = rounds;
                return Ok(report);
            }
            Err((why, at, blocked)) => {
                let (Some(at), false, true) =
                    (at, blocked.is_empty(), rounds.len() < follow_rounds)
                else {
                    return Err(MantraError::Numerical(format!(
                        "FREM on the bank has no fit: {why} (after {} redraw round(s))",
                        rounds.len()
                    )));
                };
                let mut tails = Vec::with_capacity(blocked.len());
                for &i in &blocked {
                    let (mu, lower) = objective.subject_gaussian(&at, i)?;
                    let subject = &bank.subjects[i];
                    let log_weights = log_weights(subject, &mu, &lower);
                    let (_, weights) = normalized(&log_weights);
                    let ess = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
                    let k = mantra_engine::importance_sampling::pareto_k_hat(&log_weights)
                        .unwrap_or(f64::NEG_INFINITY);
                    tails.push(moments(i, subject, k, ess, &weights));
                }
                let round = rounds.len() + 1;
                let next = redraw_subjects(inputs, &bank, &tails, round)?;
                rounds.push(RedrawRound {
                    round,
                    subjects: tails.iter().map(|tail| tail.subject.clone()).collect(),
                    bank_digest: next.digest.clone().unwrap_or_default(),
                });
                bank = next;
                start = Some(at);
            }
        }
    }
}

/// The exact comparator: the native FREM model of the same covariates (`mantra_frem::construct`
/// on the base fit), fitted under `LaplaceContinuous` with its uncertainty, and its report.
pub fn native_frem(
    inputs: &crate::BankInputs<'_>,
    request: &FremBankRequest,
) -> Result<mantra_frem::FremReport> {
    let serialization = |e: serde_json::Error| MantraError::Serialization(e.to_string());
    let construction: mantra_frem::FremConstructionRequest =
        serde_json::from_value(serde_json::json!({
            "schema_version": mantra_frem::request::FREM_CONSTRUCTION_REQUEST_SCHEMA,
            "covariates": request.covariates,
            "categorical": request.categorical,
            "minimum_cell_subjects": request.minimum_cell_subjects,
        }))
        .map_err(serialization)?;
    let mut fitted = inputs.package.clone();
    fitted.scientific_model = inputs.fit.model().clone();
    let bytes = serde_json::to_vec(&fitted).map_err(serialization)?;
    let construction = mantra_frem::construct(&bytes, inputs.population, &construction)?;
    let package = mantra_model::load_model_package(&construction.package)?.package;
    let plan = mantra_fit::uncertainty::compile_with_held(
        &package,
        construction.held_request.as_ref(),
        inputs.population,
    )?;
    let mut fit = mantra_fit::fit_with_optimizer(
        mantra_fit::OptimizerKind::Rtr,
        &plan,
        inputs.population,
        inputs.policy,
        &mantra_fit::FitConfig::default(),
    )?;
    if !fit.converged {
        return Err(MantraError::Numerical(
            "the native FREM fit did not converge".into(),
        ));
    }
    let _ = mantra_fit::uncertainty::record_parameter_uncertainty(
        &package,
        &mut fit,
        inputs.population,
        inputs.policy,
        &mantra_fit::uncertainty::ParameterUncertaintyRequest::default(),
    );
    let mut fitted = package.clone();
    fitted.scientific_model = fit.model.clone();
    let bytes = serde_json::to_vec(&fitted).map_err(serialization)?;
    let report_request: mantra_frem::FremReportRequest =
        serde_json::from_value(serde_json::json!({
            "schema_version": mantra_frem::FREM_REPORT_REQUEST_SCHEMA,
        }))
        .map_err(serialization)?;
    mantra_frem::report(
        &bytes,
        inputs.population,
        fit.uncertainty.as_ref(),
        &report_request,
    )
}
