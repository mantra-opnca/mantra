//! The closed-form part of the EM M-step (issue #307, `docs/iterative-two-stage.md`): Omega's new
//! free factor and the mu-referenced population parameters, from the sufficient statistics alone.
//!
//! The mu-referenced means come first (a GLS of the expected chart values on the population
//! intercepts and the regressed covariate terms, solved as least squares in the whitened basis), then Omega from the second moments
//! centered at the new means: each a conditional maximization of the complete-data likelihood,
//! together an ECM cycle. Omega's update is the constrained maximizer of every structure a
//! single-level plan can declare, never a projection of the unconstrained average.

#![allow(clippy::needless_range_loop)]

use crate::population_prior::inverse_wishart::InverseWishartDensity;
use crate::population_prior::resolve::ResolvedFactor;
use std::collections::{BTreeMap, BTreeSet};

use mantra_engine::solve_cholesky_forward_substitution;
use mantra_exec::reduce::Accumulator;
use mantra_model::frem_categorical::ShiftTarget;
use mantra_model::mu_reference::{MuChart, MuReferenceAnalysis};
use mantra_model::{cholesky, ExecutableModelPlan, SemanticId};
use mantra_types::{MantraError, ReductionOrder, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::statistics::SufficientStatistics;

/// A mu-referenced population parameter's closed-form move.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationMove {
    pub population: SemanticId,
    pub effect: SemanticId,
    pub from: f64,
    pub to: f64,
}

/// What the closed form wrote.
#[derive(Debug, Clone)]
pub struct ClosedFormUpdate {
    /// The plan with the new mu-referenced population values and the new Omega.
    pub plan: ExecutableModelPlan,
    /// The plan with the new population values and the E-step's Omega: the surrogate's base
    /// (issue #307).
    pub base: ExecutableModelPlan,
    /// Each subject's whitened shift of its points (in the statistics' basis), in the statistics'
    /// subject order: the effects move as `z -> z - shift_i` so that every individual parameter
    /// stays where the E-step found it. Under a population mixture each subject has one shift per
    /// class, together and in the classes' order (issue #308; [`Self::shift_of`]).
    pub shift: Vec<Vec<f64>>,
    /// How many shifts each subject has: the mixture's classes, or one.
    pub classes: usize,
    pub moves: Vec<PopulationMove>,
    /// The positions, among Omega's free effects, of the whitened coordinates no draw had moved
    /// and that took the caller's declared share of their variance (`unmoved_share`).
    pub unmoved: Vec<usize>,
    /// The moved population parameters' new natural values: what a caller writes into a plan
    /// that keeps the E-step's Omega (the surrogate's base, issue #307).
    pub values: Vec<(SemanticId, f64)>,
    /// The new free factor of Omega.
    pub free_factor: Vec<Vec<f64>>,
    /// A FREM plan's new covariate means and covariate rows of the joint factor (issue #308).
    pub frem: Option<super::frem::FremUpdate>,
    /// The effects' centred second moments where the records read a free Omega cell (issue #494).
    /// `free_factor` is then no maximizer and is written nowhere: the surrogate moves Omega, and
    /// `plan` keeps the E-step's.
    pub omega_moments: Option<super::omega_read::OmegaMoments>,
}

impl ClosedFormUpdate {
    /// The shift of a subject's points of `class` (none without a population mixture).
    pub(crate) fn shift_of(&self, subject: usize, class: Option<usize>) -> &[f64] {
        &self.shift[subject * self.classes + class.unwrap_or(0)]
    }

    /// `plan` with the new covariance: Omega's free factor, and a FREM plan's covariate block. A
    /// plan whose records read Omega comes from the surrogate with its own.
    pub(crate) fn with_covariance(
        &self,
        plan: &ExecutableModelPlan,
    ) -> Result<ExecutableModelPlan> {
        if self.omega_moments.is_some() {
            return Ok(plan.clone());
        }
        let moved = plan.with_free_omega_factor(&self.free_factor)?;
        match &self.frem {
            Some(frem) => frem.apply_to(&moved),
            None => Ok(moved),
        }
    }
}

fn product_lower(left: &[Vec<f64>], right: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = left.len();
    let mut out = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            out[i][j] = (j..=i).map(|k| left[i][k] * right[k][j]).sum();
        }
    }
    out
}

pub(super) fn congruence(factor: &[Vec<f64>], middle: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = factor.len();
    let mut out = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            out[i][j] = (0..n)
                .flat_map(|a| (0..n).map(move |b| (a, b)))
                .map(|(a, b)| factor[i][a] * middle[a][b] * factor[j][b])
                .sum();
        }
    }
    out
}

fn sub(matrix: &[Vec<f64>], rows: &[usize], columns: &[usize]) -> Vec<Vec<f64>> {
    rows.iter()
        .map(|&i| columns.iter().map(|&j| matrix[i][j]).collect())
        .collect()
}

fn no_factor(what: &str, err: MantraError) -> MantraError {
    MantraError::Numerical(format!(
        "the M-step's {what} has no Cholesky factor ({err}); the moment update is not positive \
definite"
    ))
}

/// The mu-referenced effects the closed form moves: free, not a replica, population not held.
pub(crate) fn mu_referenced_effects(
    plan: &ExecutableModelPlan,
) -> Vec<(usize, &mantra_model::mu_reference::MuReference)> {
    moved_effects(plan, &plan.mu_reference)
}

/// Those of `analysis`, the plan's own or one mixture class's.
pub(crate) fn moved_effects<'a>(
    plan: &ExecutableModelPlan,
    analysis: &'a MuReferenceAnalysis,
) -> Vec<(usize, &'a mantra_model::mu_reference::MuReference)> {
    let free = plan.omega_free_indices();
    analysis
        .referenced
        .iter()
        .filter(|r| !plan.held_fixed_parameter_ids.contains(&r.population))
        .filter_map(|r| {
            let index = plan.eta_ids.iter().position(|id| *id == r.effect)?;
            free.contains(&index).then_some((index, r))
        })
        .collect()
}

/// Which mu-referenced covariate terms join the closed form's regression, and every subject's
/// resolved covariates, in the statistics' subject order. Decided once, on the plan bound to the
/// population's declarations: a term joins when its coefficient is a free `real` parameter and its
/// regressor reads only covariates that are constant within a subject (declared once per subject,
/// never an event series), evaluated for every subject. Any other term's coefficient is moved by
/// the surrogate, and its parameter's intercept keeps its closed form all the same.
#[derive(Debug, Clone, PartialEq)]
pub struct MuDesign {
    pub covariates: Vec<BTreeMap<SemanticId, f64>>,
    pub regressed: BTreeSet<SemanticId>,
    /// The coefficients left to the surrogate, each with why.
    pub not_regressed: Vec<(SemanticId, String)>,
    /// Each mixture class's mu-references, in the classes' order; empty without a population
    /// mixture (issue #308, [`mantra_model::mu_reference::by_mixture_class`]). The classes of a
    /// categorical FREM plan are its cells, which share one analysis
    /// ([`mantra_model::mu_reference::within_frem_cells`]).
    pub by_class: Vec<MuReferenceAnalysis>,
    /// The categorical FREM level shifts the regression moves, as positions in the cell table's
    /// shifts (issue #494): every free one.
    pub shifts: Vec<usize>,
}

impl MuDesign {
    pub fn new(plan: &ExecutableModelPlan, covariates: Vec<BTreeMap<SemanticId, f64>>) -> Self {
        Self::with_classes(plan, covariates, Vec::new())
    }

    /// The design of a plan that may have a population mixture: each class's own mu-references
    /// join one regression, whose units are then the subjects in each class (issue #308).
    pub fn of_plan(
        plan: &ExecutableModelPlan,
        covariates: Vec<BTreeMap<SemanticId, f64>>,
    ) -> Result<Self> {
        let Some(categories) = plan.frem().and_then(|block| block.categories.as_ref()) else {
            let by_class = mantra_model::mu_reference::by_mixture_class(&plan.model)?;
            return Ok(Self::with_classes(plan, covariates, by_class));
        };
        let within = mantra_model::mu_reference::within_frem_cells(&plan.model)?
            .ok_or_else(|| MantraError::Validation("a cell table with no model of it".into()))?;
        let by_class = vec![within; categories.cells.len()];
        let mut design = Self::with_classes(plan, covariates, by_class);
        let free_fixed = plan.free_fixed_parameter_ids();
        let free_coordinates = categories.free_coordinate_shifts();
        design.shifts = (0..categories.shifts.len())
            .filter(|&index| {
                let shift = &categories.shifts[index];
                match shift.target {
                    ShiftTarget::Response(_) => free_fixed.contains(&shift.parameter),
                    ShiftTarget::Coordinate(_) => free_coordinates.contains(&index),
                }
            })
            .collect();
        Ok(design)
    }

    /// The regression's units per subject: the mixture's classes, or one.
    pub(crate) fn classes(&self) -> usize {
        self.by_class.len().max(1)
    }

    /// The mu-reference analyses the closed form reads, one per class.
    fn analyses<'a>(&'a self, plan: &'a ExecutableModelPlan) -> Vec<&'a MuReferenceAnalysis> {
        if self.by_class.is_empty() {
            vec![&plan.mu_reference]
        } else {
            self.by_class.iter().collect()
        }
    }

    fn with_classes(
        plan: &ExecutableModelPlan,
        covariates: Vec<BTreeMap<SemanticId, f64>>,
        by_class: Vec<MuReferenceAnalysis>,
    ) -> Self {
        let series: BTreeSet<&SemanticId> = plan
            .series_backed_covariates
            .keys()
            .chain(plan.series_backed_categorical_covariates.keys())
            .collect();
        // A group's members each have covariates of their own, and the group's effect takes one
        // shift for them all (issue #494).
        let of_groups = mantra_engine::subject_unit::of(plan).is_some();
        let mut regressed = BTreeSet::new();
        let mut not_regressed = Vec::new();
        let analyses = if by_class.is_empty() {
            std::slice::from_ref(&plan.mu_reference)
        } else {
            &by_class[..]
        };
        for (_, reference) in analyses.iter().flat_map(|a| moved_effects(plan, a)) {
            for term in &reference.covariate_terms {
                let coefficient = &term.coefficient;
                let domain = plan
                    .model
                    .parameters
                    .iter()
                    .find(|p| p.id == *coefficient)
                    .map(|p| p.domain);
                let read = mantra_model::mu_reference::covariates_read(&term.regressor);
                let why = if plan.held_fixed_parameter_ids.contains(coefficient) {
                    Some("it is held".to_string())
                } else if of_groups {
                    Some("its regressor may differ between the members of a group".to_string())
                } else if domain != Some(mantra_model::ParameterDomain::Real) {
                    Some("its domain is not real, so a linear move could leave it".to_string())
                } else if let Some(varying) = read.iter().find(|c| series.contains(c)) {
                    Some(format!(
                        "its regressor reads the time-varying covariate {}",
                        varying.0
                    ))
                } else if let Some((i, error)) = covariates.iter().enumerate().find_map(|(i, c)| {
                    mantra_model::mu_reference::evaluate_data_expression(&term.regressor, c)
                        .err()
                        .map(|e| (i, e))
                }) {
                    Some(format!(
                        "its regressor has no value for subject {} of the population ({error})",
                        i + 1
                    ))
                } else {
                    None
                };
                match why {
                    None => {
                        regressed.insert(coefficient.clone());
                    }
                    Some(why) => not_regressed.push((coefficient.clone(), why)),
                }
            }
        }
        // A coefficient one class's term leaves to the surrogate is left there by every class.
        for (coefficient, _) in &not_regressed {
            regressed.remove(coefficient);
        }
        Self {
            covariates,
            regressed,
            not_regressed,
            by_class,
            shifts: Vec::new(),
        }
    }
}

/// One column of the mean regression: an effect's intercept or one of its regressed terms.
pub(crate) struct Column {
    pub(crate) effect: usize,
    pub(crate) coefficient: SemanticId,
    pub(crate) intercept: bool,
    /// The FREM covariate whose mean this is, where it is one: `effect` is then the covariate's
    /// position in the joint block.
    pub(crate) covariate_mean: Option<usize>,
    /// The categorical FREM level shift of a covariate's mean this is, where it is one, as its
    /// position in the cell table's shifts: a coordinate of the FREM block. A shift of a response
    /// effect is a fixed effect of the plan and has none.
    pub(crate) covariate_shift: Option<usize>,
    /// An intercept's mu-reference chart.
    chart: Option<MuChart>,
    /// The regressor per subject (one for an intercept); under a population mixture per subject
    /// and class, zero in a class that does not read the coefficient.
    pub(crate) values: Vec<f64>,
}

/// The mean regression's least squares in the whitened basis, at each subject's first moment:
/// `min sum_i |zbar_i - X_i delta|^2`, column `c` of `X_i` being `u_{j(c)} a_ic` with
/// `u_j = L^-1 e_j` the whitened direction of a moved effect. The M-step solves it; a posterior
/// sampler's shear draws `delta` from it (issue #304), `gram` being the precision of the
/// effects' Gaussian in `delta` and `rhs` its linear term.
pub(crate) struct MeanRegression {
    pub(crate) columns: Vec<Column>,
    /// The effects' dimension `q`.
    dimension: usize,
    directions: BTreeMap<usize, Vec<f64>>,
    pub(crate) gram: Vec<Vec<f64>>,
    pub(crate) rhs: Vec<f64>,
}

impl MeanRegression {
    /// The regression's columns at `plan` under `design`, in its order.
    pub(crate) fn columns(plan: &ExecutableModelPlan, design: &MuDesign) -> Result<Vec<Column>> {
        mean_columns(plan, design)
    }

    /// The regression at `plan` under `design`, with `basis` the factor `L` the first moments
    /// `subject_first` are whitened by, summed over subjects under `order`. Under a population
    /// mixture a unit is a subject in one class: `weights` holds its posterior probability, which
    /// `subject_first` already carries; it is empty where every unit is a whole subject.
    pub(crate) fn new(
        plan: &ExecutableModelPlan,
        design: &MuDesign,
        basis: &[Vec<f64>],
        subject_first: &[Vec<f64>],
        weights: &[f64],
        order: ReductionOrder,
    ) -> Result<Self> {
        let q = basis.len();
        let mut columns = mean_columns(plan, design)?;
        // Over a FREM plan's joint block, each free covariate mean is one more intercept.
        if let Some(block) = plan
            .frem()
            .filter(|block| q == block.response_dimension + block.dimension())
        {
            columns.extend(block.free_means().into_iter().map(|k| Column {
                effect: block.response_dimension + k,
                coefficient: block.covariates[k].mean.clone(),
                intercept: true,
                covariate_mean: Some(k),
                covariate_shift: None,
                chart: None,
                values: vec![1.0; subject_first.len()],
            }));
            // So is the latent mean of an ordinal covariate with free thresholds, which take it over
            // (`super::frem::restore_latent_scales`).
            columns.extend(block.free_thresholds().into_iter().map(|k| Column {
                effect: block.response_dimension + k,
                coefficient: block.covariates[k].effect.clone(),
                intercept: true,
                covariate_mean: Some(k),
                covariate_shift: None,
                chart: None,
                values: vec![1.0; subject_first.len()],
            }));
            columns.extend(shift_columns(block, design, subject_first.len()));
        }
        let moved: BTreeSet<usize> = mu_referenced_effects(plan)
            .iter()
            .map(|(index, _)| *index)
            .chain(columns.iter().map(|column| column.effect))
            .collect();
        let directions: BTreeMap<usize, Vec<f64>> = moved
            .into_iter()
            .map(|index| {
                let mut unit = vec![0.0; q];
                unit[index] = 1.0;
                Ok((index, solve_cholesky_forward_substitution(basis, &unit)?))
            })
            .collect::<Result<_>>()?;
        let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
        let k = columns.len();
        if k == 0 {
            return Ok(Self {
                columns,
                dimension: q,
                directions,
                gram: Vec::new(),
                rhs: Vec::new(),
            });
        }
        let inner: Vec<Vec<f64>> = (0..k)
            .map(|c| {
                (0..k)
                    .map(|d| {
                        dot(
                            &directions[&columns[c].effect],
                            &directions[&columns[d].effect],
                        )
                    })
                    .collect()
            })
            .collect();
        let mut gram = Accumulator::matrix(order, k, k);
        let mut rhs = Accumulator::vector(order, k);
        for (i, first) in subject_first.iter().enumerate() {
            let a: Vec<f64> = columns.iter().map(|c| c.values[i]).collect();
            let term: Vec<Vec<f64>> = (0..k)
                .map(|c| {
                    (0..k)
                        .map(|d| {
                            let cell = a[c] * a[d] * inner[c][d];
                            weights.get(i).map_or(cell, |weight| weight * cell)
                        })
                        .collect()
                })
                .collect();
            gram.add(&term);
            let projected: Vec<f64> = (0..k)
                .map(|c| a[c] * dot(&directions[&columns[c].effect], first))
                .collect();
            rhs.add(&projected);
        }
        Ok(Self {
            columns,
            dimension: q,
            directions,
            gram: gram.finish(),
            rhs: rhs.finish(),
        })
    }

    /// Each subject's whitened shift `d_i = X_i delta` over the columns `columns` (indices into
    /// the regression's), `delta` holding one entry per column listed, for `subjects` subjects.
    pub(crate) fn shift(&self, columns: &[usize], delta: &[f64], subjects: usize) -> Vec<Vec<f64>> {
        (0..subjects)
            .map(|i| {
                (0..self.dimension)
                    .map(|r| {
                        columns
                            .iter()
                            .map(|&c| &self.columns[c])
                            .zip(delta)
                            .map(|(c, d)| self.directions[&c.effect][r] * c.values[i] * d)
                            .sum()
                    })
                    .collect()
            })
            .collect()
    }
}

/// A categorical FREM plan's level shifts as columns over the joint block: one for each moved shift,
/// one in the units whose cell it applies to and zero in the others (issue #494).
fn shift_columns(
    block: &mantra_model::frem::CompiledFremBlock,
    design: &MuDesign,
    units: usize,
) -> Vec<Column> {
    let Some(categories) = &block.categories else {
        return Vec::new();
    };
    let classes = design.classes();
    design
        .shifts
        .iter()
        .map(|&index| {
            let shift = &categories.shifts[index];
            let (effect, covariate_shift) = match shift.target {
                ShiftTarget::Response(effect) => (effect, None),
                ShiftTarget::Coordinate(row) => (block.response_dimension + row, Some(index)),
            };
            Column {
                effect,
                coefficient: shift.parameter.clone(),
                intercept: false,
                covariate_mean: None,
                covariate_shift,
                chart: None,
                values: (0..units)
                    .map(|unit| {
                        f64::from(u8::from(categories.matches(&shift.term, unit % classes)))
                    })
                    .collect(),
            }
        })
        .collect()
}

/// The mean regression's columns: each moved effect's intercept, then its regressed terms. A
/// coefficient several mixture classes read is one column over all of them.
fn mean_columns(plan: &ExecutableModelPlan, design: &MuDesign) -> Result<Vec<Column>> {
    let subjects = design.covariates.len();
    let classes = design.classes();
    let mut columns: Vec<Column> = Vec::new();
    let mut set = |column: Column, class: usize, values: &[f64]| {
        let at = columns
            .iter()
            .position(|c| c.coefficient == column.coefficient)
            .unwrap_or_else(|| {
                columns.push(column);
                columns.len() - 1
            });
        for (subject, value) in values.iter().enumerate() {
            columns[at].values[subject * classes + class] = *value;
        }
    };
    for (class, analysis) in design.analyses(plan).into_iter().enumerate() {
        for (effect, reference) in moved_effects(plan, analysis) {
            let column = |coefficient: &SemanticId, chart: Option<MuChart>| Column {
                effect,
                coefficient: coefficient.clone(),
                intercept: chart.is_some(),
                covariate_mean: None,
                covariate_shift: None,
                chart,
                values: vec![0.0; subjects * classes],
            };
            let intercept = column(&reference.population, Some(reference.chart));
            set(intercept, class, &vec![1.0; subjects]);
            for term in &reference.covariate_terms {
                if design.regressed.contains(&term.coefficient) {
                    let values = design
                        .covariates
                        .iter()
                        .map(|c| {
                            mantra_model::mu_reference::evaluate_data_expression(&term.regressor, c)
                        })
                        .collect::<Result<Vec<f64>>>()?;
                    set(column(&term.coefficient, None), class, &values);
                }
            }
        }
    }
    Ok(columns)
}

/// The latent variable under which Louis' identity is well conditioned at `plan` (issue #54,
/// `mantra_information::louis`): the individual parameter, not the random effect, for every
/// coordinate the closed form's regression moves. An intercept is listed where its mu-reference's
/// chart is its fit chart (so the individual parameter's chart value is affine in the coordinate
/// with slope one), a regressed coefficient with its regressor.
pub fn latent_centering(
    plan: &ExecutableModelPlan,
    design: &MuDesign,
) -> Result<mantra_information::louis::LatentCentering> {
    // Under a population mixture the individual parameter differs between classes, so no
    // coordinate has the one regressor per subject a centering takes.
    if !design.by_class.is_empty() {
        return Ok(mantra_information::louis::LatentCentering {
            coordinates: Vec::new(),
        });
    }
    let free = plan.free_fixed_parameter_ids();
    let coordinates = plan.free_fixed_coordinates();
    let labels = plan.free_fixed_coordinate_labels();
    let mut centered = Vec::new();
    for column in mean_columns(plan, design)? {
        let Some(theta) = free.iter().position(|id| *id == column.coefficient) else {
            continue;
        };
        if column.intercept {
            let reference = plan
                .mu_reference
                .of_population(&column.coefficient)
                .ok_or_else(|| MantraError::Numerical("a mu-reference disappeared".into()))?;
            let on_chart = reference
                .chart
                .forward(parameter_value(plan, &column.coefficient)?);
            let scale = on_chart.abs().max(coordinates[theta].abs()).max(1.0);
            if (on_chart - coordinates[theta]).abs() > 1e-12 * scale {
                continue;
            }
        }
        centered.push(mantra_information::louis::CenteredCoordinate {
            theta,
            effect: column.effect,
            values: column.values,
            name: labels[theta].clone(),
        });
    }
    Ok(mantra_information::louis::LatentCentering {
        coordinates: centered,
    })
}

/// The closed-form M-step at `plan` (the point the statistics were formed at), with `design`'s
/// regressors, summing over subjects under `order`.
pub fn closed_form_m_step(
    plan: &ExecutableModelPlan,
    stats: &SufficientStatistics,
    design: &MuDesign,
    order: ReductionOrder,
) -> Result<ClosedFormUpdate> {
    closed_form_m_step_with_prior(plan, stats, design, order, None, None)
}

/// [`closed_form_m_step`] maximizing the expected complete-data log-likelihood plus a fit's
/// population prior (issue #202, `docs/population-priors.md` section 11): the conditional
/// maximization of a MAP-EM step. A prior on a mu-referenced coefficient joins its GLS (exactly,
/// for a Gaussian on its chart coordinate, by Newton otherwise), each other coefficient held
/// where it is; an inverse-Wishart on a group of Omega's free effects gives that group's moments
/// the conjugate update `(N S + Psi) / (N + nu + q + 1)`, and a group repeated by `R` `same`
/// replicas `(N sum_r S_r + Psi) / (N (1 + R) + nu + q + 1)`, every copy being a draw.
///
/// `unmoved_share` is a caller's declared floor under how far a variance may fall in one step
/// (SAEM's annealing): a whitened coordinate whose second moment is exactly zero, because no chain
/// has moved along it yet, takes that share of its present variance and no correlation. Without one
/// such a coordinate leaves the moments with no factor, and the step is refused.
pub(crate) fn closed_form_m_step_with_prior(
    plan: &ExecutableModelPlan,
    stats: &SufficientStatistics,
    design: &MuDesign,
    order: ReductionOrder,
    prior: Option<&crate::population_prior::BoundPopulationPrior>,
    unmoved_share: Option<f64>,
) -> Result<ClosedFormUpdate> {
    let block = &stats.blocks[0];
    let basis = &block.basis;
    let q = basis.len();
    let subjects = stats.subjects;
    let n = subjects as f64;
    // A unit is a subject, or a subject in one mixture class, weighted by its probability of it.
    let units = subjects * design.classes();
    let weights = &block.unit_weights;
    if design.covariates.len() != subjects
        || block.subject_first.len() != units
        || (design.classes() > 1 && weights.len() != units)
    {
        return Err(MantraError::Validation(
            "an M-step design over another population than its statistics".into(),
        ));
    }

    // The GLS in the whitened basis (`MeanRegression`).
    let regression =
        MeanRegression::new(plan, design, basis, &block.subject_first, weights, order)?;
    let columns = &regression.columns;
    let k = columns.len();
    let delta: Vec<f64> = if k == 0 {
        Vec::new()
    } else {
        match prior {
            Some(prior) => {
                penalized_regression(plan, columns, &regression.gram, &regression.rhs, prior)?
            }
            None => {
                let gram_factor =
                    cholesky(&regression.gram).map_err(|e| no_factor("mean regression", e))?;
                mantra_engine::solve_cholesky(&gram_factor, &regression.rhs)?
            }
        }
    };
    // Each unit's whitened shift d_i = X_i delta.
    let all: Vec<usize> = (0..k).collect();
    let shift = regression.shift(&all, &delta, units);

    // The second moments centered at the new means:
    // (1/N) [sum w z z' + C - sum_i (zbar_i d_i' + d_i zbar_i' - d_i d_i')].
    let mut correction = Accumulator::matrix(order, q, q);
    for i in 0..units {
        correction.add(&super::statistics::shift_correction(
            &block.subject_first[i],
            &shift[i],
            weights.get(i).copied(),
        ));
    }
    let correction = correction.finish();
    let mut centered = vec![vec![0.0; q]; q];
    for r in 0..q {
        for c in 0..q {
            centered[r][c] = (block.second[r][c] - correction[r][c]) / n;
        }
    }

    // Over a FREM plan's joint block every coordinate is free: a held one is refused by name.
    let joint = plan.frem().filter(|_| q > plan.eta_ids.len());
    let free = match joint {
        Some(_) => (0..q).collect(),
        None => plan.omega_free_indices(),
    };
    let free_basis = sub(basis, &free, &free);
    let mut free_moments = sub(&centered, &free, &free);
    let on_replicated = match prior {
        Some(prior) => conjugate_inverse_wishart(plan, &free_basis, &mut free_moments, n, prior)?,
        None => Vec::new(),
    };
    let mut unmoved = Vec::new();
    if let Some(share) = unmoved_share {
        for i in 0..free.len() {
            // Whitened, the present variance is one.
            if free_moments[i].iter().all(|v| *v == 0.0) {
                free_moments[i][i] = share;
                unmoved.push(i);
            }
        }
    }
    let free_factor = if joint.is_some() {
        // Each uncorrelated group of the joint block has its own average.
        let group = super::frem::joint_groups(plan);
        for (i, row) in free_moments.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                if group[i] != group[j] {
                    *cell = 0.0;
                }
            }
        }
        let root = cholesky(&free_moments).map_err(|e| no_factor("second-moment matrix", e))?;
        product_lower(&free_basis, &root)
    } else if !plan.omega_held_cells.is_empty() {
        if !plan.omega_replicas.is_empty() {
            return Err(MantraError::Unsupported(
                "a held covariance cell beside a `same` replica has no derived joint M-step \
                 (issue #209)"
                    .into(),
            ));
        }
        // The constrained maximizer of a held interior cell has no closed form: it is solved on
        // the held chart (issue #209), with the structure's cross-group moments left out as above.
        if let Some(groups) = plan.free_omega_structure() {
            let mut group_of = vec![0usize; free.len()];
            for (g, members) in groups.iter().enumerate() {
                for &position in members {
                    group_of[position] = g;
                }
            }
            for (i, row) in free_moments.iter_mut().enumerate() {
                for (j, cell) in row.iter_mut().enumerate() {
                    if group_of[i] != group_of[j] {
                        *cell = 0.0;
                    }
                }
            }
        }
        let pattern = mantra_manifolds::covariance_chart::free_omega_pattern(plan)?
            .ok_or_else(|| MantraError::Validation("a held cell has no chart".into()))?;
        use mantra_manifolds::CovarianceChart;
        super::held_cell::held_cell_factor(
            &pattern,
            &plan.free_omega_chart_point()?,
            &congruence(&free_basis, &free_moments),
        )?
    } else if plan.omega_replicas.is_empty() {
        // The constrained maximizer of a block-diagonal structure is each group's own average: the
        // cross-group moments are not part of it.
        if let Some(groups) = plan.free_omega_structure() {
            let mut group_of = vec![0usize; free.len()];
            for (g, members) in groups.iter().enumerate() {
                for &position in members {
                    group_of[position] = g;
                }
            }
            for (i, row) in free_moments.iter_mut().enumerate() {
                for (j, cell) in row.iter_mut().enumerate() {
                    if group_of[i] != group_of[j] {
                        *cell = 0.0;
                    }
                }
            }
        }
        let root = cholesky(&free_moments).map_err(|e| no_factor("second-moment matrix", e))?;
        product_lower(&free_basis, &root)
    } else {
        let moments = ReplicaMoments {
            basis,
            centered: &centered,
            free: &free,
            free_basis: &free_basis,
            free_moments: &free_moments,
            subjects: n,
        };
        replica_free_factor(plan, &moments, &on_replicated)?
    };

    // The new population values: an intercept on its population parameter's chart, a regressed
    // coefficient on its own (real) value.
    let mut moves = Vec::new();
    let mut values: Vec<(SemanticId, f64)> = Vec::new();
    let mut frem = joint.map(|block| super::frem::FremUpdate {
        means: block.means.clone(),
        rows: free_factor[block.response_dimension..].to_vec(),
        shifts: Vec::new(),
        latents: Vec::new(),
    });
    let mut latent_means = vec![0.0; joint.map_or(0, |block| block.dimension())];
    for (column, d) in columns.iter().zip(&delta) {
        if let (Some(k), Some(frem), Some(block)) = (column.covariate_mean, &mut frem, joint) {
            if block.is_ordinal(k) {
                latent_means[k] = *d;
                continue;
            }
            let from = block.means[k];
            frem.means[k] = from + d;
            moves.push(PopulationMove {
                population: column.coefficient.clone(),
                effect: block.covariates[k].effect.clone(),
                from,
                to: from + d,
            });
            continue;
        }
        if let (Some(index), Some(frem), Some(block)) = (column.covariate_shift, &mut frem, joint) {
            let from = parameter_value(plan, &column.coefficient)?;
            frem.shifts.push((index, from + d));
            moves.push(PopulationMove {
                population: column.coefficient.clone(),
                effect: block.covariates[column.effect - block.response_dimension]
                    .effect
                    .clone(),
                from,
                to: from + d,
            });
            continue;
        }
        let from = parameter_value(plan, &column.coefficient)?;
        let to = match column.chart {
            Some(chart) => chart.inverse(chart.forward(from) + d),
            None => from + d,
        };
        if !to.is_finite() {
            return Err(MantraError::Numerical(format!(
                "the closed-form update of {} left its chart ({from} by {d})",
                column.coefficient.0
            )));
        }
        moves.push(PopulationMove {
            population: column.coefficient.clone(),
            effect: plan.eta_ids[column.effect].clone(),
            from,
            to,
        });
        values.push((column.coefficient.clone(), to));
    }
    if let (Some(block), Some(frem)) = (joint, &mut frem) {
        frem.latents = super::frem::restore_latent_scales(block, &mut frem.rows, &latent_means);
    }
    let with_values = with_fixed_values(plan, &values)?;
    let free_factor = match joint {
        Some(block) => {
            let q = block.response_dimension;
            free_factor[..q]
                .iter()
                .map(|row| row[..q].to_vec())
                .collect()
        }
        None => free_factor,
    };
    let mut update = ClosedFormUpdate {
        plan: with_values.clone(),
        base: with_values,
        shift,
        classes: design.classes(),
        moves,
        unmoved,
        values,
        free_factor,
        frem,
        omega_moments: super::omega_read::moments_of(plan, basis, &centered, n),
    };
    update.plan = update.with_covariance(&update.base)?;
    Ok(update)
}

/// What [`replica_free_factor`] reads: the whitened moments about the new means, over the whole
/// Omega and over its free effects, and the number of subjects they average.
struct ReplicaMoments<'a> {
    basis: &'a [Vec<f64>],
    centered: &'a [Vec<f64>],
    free: &'a [usize],
    free_basis: &'a [Vec<f64>],
    free_moments: &'a [Vec<f64>],
    subjects: f64,
}

/// Omega's free factor where `same` replicas tie a principal sub-block of the free effects to
/// replica blocks uncorrelated with everything else. With the source ordered first in its group,
/// `p(eta_s) p(eta_o | eta_s)` separates the complete-data likelihood into
/// `Omega_ss = (S_ss + sum_r S_rr) / (1 + R)`, `B = S_os S_ss^-1` and
/// `Omega_o|s = S_oo - S_os S_ss^-1 S_so`, all in latent units; the new free matrix is assembled
/// from them and factored once (the free block's structure kept). An inverse-Wishart
/// (`on_replicated`) on exactly a source block joins that block's pooled update.
fn replica_free_factor(
    plan: &ExecutableModelPlan,
    moments: &ReplicaMoments,
    on_replicated: &[(Vec<usize>, InverseWishartDensity)],
) -> Result<Vec<Vec<f64>>> {
    let &ReplicaMoments {
        basis,
        centered,
        free,
        free_basis,
        free_moments,
        subjects,
    } = moments;
    let latent_free = congruence(free_basis, free_moments);
    let m = free.len();
    let groups: Vec<Vec<usize>> = plan
        .free_omega_structure()
        .unwrap_or_else(|| vec![(0..m).collect()]);
    let mut omega = vec![vec![0.0; m]; m];
    // The replicas of each source, in the source's order (one compiled replica per block).
    let mut sources: Vec<(Vec<usize>, Vec<Vec<usize>>)> = Vec::new();
    for replica in &plan.omega_replicas {
        match sources
            .iter_mut()
            .find(|(source, _)| *source == replica.source_indices)
        {
            Some((_, blocks)) => blocks.push(replica.replica_indices.clone()),
            None => sources.push((
                replica.source_indices.clone(),
                vec![replica.replica_indices.clone()],
            )),
        }
    }
    let mut done = vec![false; groups.len()];
    for (source_indices, replicas) in &sources {
        let source: Vec<usize> = source_indices
            .iter()
            .map(|index| {
                free.iter().position(|f| f == index).ok_or_else(|| {
                    MantraError::Validation("a covariance replica's source is not free".into())
                })
            })
            .collect::<Result<_>>()?;
        let g = groups
            .iter()
            .position(|members| members.contains(&source[0]))
            .ok_or_else(|| {
                MantraError::Validation("a replica source outside every group".into())
            })?;
        if done[g] || !source.iter().all(|p| groups[g].contains(p)) {
            return Err(MantraError::Unsupported(
                "replica sources that share a group or span groups have no derived joint update \
(issue #307)"
                    .into(),
            ));
        }
        done[g] = true;
        let others: Vec<usize> = groups[g]
            .iter()
            .copied()
            .filter(|p| !source.contains(p))
            .collect();
        // Every replica block of this source, in latent units, in the source's order.
        let mut pooled = sub(&latent_free, &source, &source);
        for indices in replicas {
            let local_basis = sub(basis, indices, indices);
            let local = congruence(&local_basis, &sub(centered, indices, indices));
            for (a, row) in pooled.iter_mut().enumerate() {
                for (b, cell) in row.iter_mut().enumerate() {
                    *cell += local[a][b];
                }
            }
        }
        let count = 1.0 + replicas.len() as f64;
        let prior = on_replicated
            .iter()
            .find(|(positions, _)| positions.iter().any(|p| groups[g].contains(p)));
        match prior {
            None => {
                for cell in pooled.iter_mut().flatten() {
                    *cell /= count;
                }
            }
            Some((positions, density)) => {
                if positions.len() != source.len() {
                    return Err(MantraError::Unsupported(
                        "an inverse-Wishart on a covariance group of which only a part is \
                         repeated by `same` replicas has no conjugate M-step: the replicas are \
                         further draws of that part alone; fit it with a marginal optimizer"
                            .into(),
                    ));
                }
                // The density is in its unit's own order, ascending; so are `positions`.
                let at: Vec<usize> = source
                    .iter()
                    .map(|p| positions.iter().take_while(|q| *q != p).count())
                    .collect();
                let total = subjects * count + density.nu + source.len() as f64 + 1.0;
                for (row, &i) in pooled.iter_mut().zip(&at) {
                    for (cell, &j) in row.iter_mut().zip(&at) {
                        *cell = (subjects * *cell + density.scale[i][j]) / total;
                    }
                }
            }
        }
        let s_ss = sub(&latent_free, &source, &source);
        let s_os = sub(&latent_free, &others, &source);
        let s_oo = sub(&latent_free, &others, &others);
        let ss_factor = cholesky(&s_ss).map_err(|e| no_factor("source moment block", e))?;
        // B = S_os S_ss^-1, row by row.
        let b: Vec<Vec<f64>> = s_os
            .iter()
            .map(|row| mantra_engine::solve_cholesky(&ss_factor, row))
            .collect::<Result<_>>()?;
        // Omega_os = B Omega_ss; Omega_oo = Omega_o|s + B Omega_ss B^T with
        // Omega_o|s = S_oo - B S_so.
        let o = others.len();
        let s = source.len();
        for (a, &pa) in source.iter().enumerate() {
            for (c, &pc) in source.iter().enumerate() {
                omega[pa][pc] = pooled[a][c];
            }
        }
        for i in 0..o {
            for (c, &pc) in source.iter().enumerate() {
                let value: f64 = (0..s).map(|a| b[i][a] * pooled[a][c]).sum();
                omega[others[i]][pc] = value;
                omega[pc][others[i]] = value;
            }
            for j in 0..o {
                let conditional = s_oo[i][j] - (0..s).map(|a| b[i][a] * s_os[j][a]).sum::<f64>();
                let explained: f64 = (0..s)
                    .flat_map(|a| (0..s).map(move |c| (a, c)))
                    .map(|(a, c)| b[i][a] * pooled[a][c] * b[j][c])
                    .sum();
                omega[others[i]][others[j]] = conditional + explained;
            }
        }
    }
    for (g, members) in groups.iter().enumerate() {
        if done[g] {
            continue;
        }
        for &i in members {
            for &j in members {
                omega[i][j] = latent_free[i][j];
            }
        }
    }
    cholesky(&omega).map_err(|e| no_factor("replica-tied Omega", e))
}

fn parameter_value(plan: &ExecutableModelPlan, id: &SemanticId) -> Result<f64> {
    plan.model
        .parameters
        .iter()
        .find(|p| p.id == *id)
        .map(|p| p.value)
        .ok_or_else(|| MantraError::Validation(format!("no population parameter {}", id.0)))
}

/// The plan with the given structural parameters at the given natural values, every other free
/// fixed effect where it is.
pub(crate) fn with_fixed_values(
    plan: &ExecutableModelPlan,
    values: &[(SemanticId, f64)],
) -> Result<ExecutableModelPlan> {
    if values.is_empty() {
        return Ok(plan.clone());
    }
    let free = plan.free_fixed_parameter_ids();
    let mut coordinates = plan.free_fixed_coordinates();
    for (id, value) in values {
        let position = free.iter().position(|f| f == id).ok_or_else(|| {
            MantraError::Validation(format!("{} is not a free fixed effect", id.0))
        })?;
        let domain = plan
            .model
            .parameters
            .iter()
            .find(|p| p.id == *id)
            .map(|p| p.domain)
            .ok_or_else(|| MantraError::Validation(format!("no population parameter {}", id.0)))?;
        coordinates[position] = domain.to_coordinate(*value)?;
    }
    plan.with_free_fixed_coordinates(&coordinates)
}

/// The GLS `gram delta = rhs` with the population prior added at the plan's point moved by
/// `delta` along each column's chart coordinate (the mu chart is the fit chart, and a regressed
/// coefficient's is its value): Newton on `1/2 d'Gd - d'r - log pi`, with the prior's positive
/// semidefinite metric in place of its Hessian where the sum is not positive definite, and a
/// backtracking test on the objective. A Gaussian on the coordinates is one exact step.
fn penalized_regression(
    plan: &ExecutableModelPlan,
    columns: &[Column],
    gram: &[Vec<f64>],
    rhs: &[f64],
    prior: &crate::population_prior::BoundPopulationPrior,
) -> Result<Vec<f64>> {
    let point = crate::read_coordinates(plan)?;
    let fixed = point.layout().range(crate::ParameterBlockKind::Fixed);
    let free_ids = plan.free_fixed_parameter_ids();
    // None for an ordinal covariate's latent mean, which is no coordinate of the fit's.
    let index: Vec<Option<usize>> = columns
        .iter()
        .map(|column| {
            if let (Some(k), Some(block)) = (column.covariate_mean, plan.frem()) {
                if block.is_ordinal(k) {
                    return Ok(None);
                }
                // The FREM chart's first coordinates are the free covariate means.
                let start = point.layout().range(crate::ParameterBlockKind::Frem).start;
                let position = block.free_means().iter().position(|&free| free == k);
                return position.map(|offset| Some(start + offset)).ok_or_else(|| {
                    MantraError::Numerical(format!(
                        "the covariate mean {} has no free coordinate",
                        column.coefficient.0
                    ))
                });
            }
            if let (Some(shift), Some(block)) = (column.covariate_shift, plan.frem()) {
                // Then the free level shifts of the covariates' means (issue #302).
                let start = point.layout().range(crate::ParameterBlockKind::Frem).start;
                let position = block.free_shifts().iter().position(|&free| free == shift);
                return position
                    .map(|offset| Some(start + block.free_means().len() + offset))
                    .ok_or_else(|| {
                        MantraError::Numerical(format!(
                            "the level shift {} has no free coordinate",
                            column.coefficient.0
                        ))
                    });
            }
            free_ids
                .iter()
                .position(|id| *id == column.coefficient)
                .map(|offset| Some(fixed.start + offset))
                .ok_or_else(|| {
                    MantraError::Numerical(format!(
                        "the mu-referenced coefficient {} has no free coordinate",
                        column.coefficient.0
                    ))
                })
        })
        .collect::<Result<_>>()?;
    let x0 = point.to_vec();
    let k = columns.len();
    let at = |delta: &[f64]| -> Vec<f64> {
        let mut x = x0.clone();
        for (at, d) in index.iter().zip(delta) {
            if let Some(i) = *at {
                x[i] += d;
            }
        }
        x
    };
    let objective = |delta: &[f64]| -> Result<f64> {
        let quadratic: f64 = (0..k)
            .map(|c| {
                0.5 * delta[c] * (0..k).map(|d| gram[c][d] * delta[d]).sum::<f64>()
                    - delta[c] * rhs[c]
            })
            .sum();
        Ok(quadratic + prior.value(&at(delta))?)
    };
    damped_newton(k, objective, |delta| {
        let x = at(delta);
        let term = prior.term(&x)?;
        let gradient: Vec<f64> = (0..k)
            .map(|c| {
                (0..k).map(|d| gram[c][d] * delta[d]).sum::<f64>() - rhs[c]
                    + index[c].map_or(0.0, |i| term.gradient[i])
            })
            .collect();
        let with = |matrix: &[Vec<f64>]| -> Vec<Vec<f64>> {
            (0..k)
                .map(|c| {
                    (0..k)
                        .map(|d| {
                            let prior = index[c].zip(index[d]).map_or(0.0, |(i, j)| matrix[i][j]);
                            gram[c][d] + prior
                        })
                        .collect()
                })
                .collect()
        };
        let factor = match cholesky(&with(&term.hessian)) {
            Ok(factor) => factor,
            Err(_) => {
                let mut metric = vec![vec![0.0; x.len()]; x.len()];
                prior.add_metric(&x, &mut metric)?;
                cholesky(&with(&metric)).map_err(|e| no_factor("penalized mean regression", e))?
            }
        };
        Ok((gradient, factor))
    })
}

/// Newton on `objective` from zero over `k` coordinates, each step halved until it does not raise
/// it: `system` gives the gradient and a Cholesky factor of the curvature at a point.
pub(super) fn damped_newton(
    k: usize,
    objective: impl Fn(&[f64]) -> Result<f64>,
    system: impl Fn(&[f64]) -> Result<(Vec<f64>, Vec<Vec<f64>>)>,
) -> Result<Vec<f64>> {
    let mut delta = vec![0.0; k];
    let mut value = objective(&delta)?;
    for _ in 0..100 {
        let (gradient, factor) = system(&delta)?;
        let step: Vec<f64> = mantra_engine::solve_cholesky(&factor, &gradient)?
            .into_iter()
            .map(|g| -g)
            .collect();
        let mut alpha = 1.0;
        let mut accepted = None;
        for _ in 0..40 {
            let trial: Vec<f64> = delta
                .iter()
                .zip(&step)
                .map(|(d, s)| d + alpha * s)
                .collect();
            if let Ok(trial_value) = objective(&trial) {
                if trial_value.is_finite() && trial_value <= value {
                    accepted = Some((trial, trial_value));
                    break;
                }
            }
            alpha *= 0.5;
        }
        let Some((next, next_value)) = accepted else {
            break;
        };
        let size = step.iter().map(|s| (alpha * s).abs()).fold(0.0, f64::max);
        let scale = next.iter().map(|d| d.abs()).fold(1.0, f64::max);
        delta = next;
        value = next_value;
        if size <= 1e-14 * scale {
            break;
        }
    }
    Ok(delta)
}

/// The conjugate update of each Omega group an inverse-Wishart covers: its whitened moments
/// `S_w` become `(N S_w + B^-1 Psi B^-T) / (N + nu + q + 1)`, `B` the group's block of the free
/// factor the statistics are whitened by, which is `(N S + Psi) / (N + nu + q + 1)` in latent
/// units. A group with replicas is left for [`replica_free_factor`], which pools them, and its
/// positions and density are returned. A factor's positions are read from the chart coordinates it
/// is bound to, because a single-level form's Omega holds every level of the package's (issue #494).
fn conjugate_inverse_wishart(
    plan: &ExecutableModelPlan,
    free_basis: &[Vec<f64>],
    free_moments: &mut [Vec<f64>],
    n: f64,
    prior: &crate::population_prior::BoundPopulationPrior,
) -> Result<Vec<(Vec<usize>, InverseWishartDensity)>> {
    let point = crate::read_coordinates(plan)?;
    let omega = point.layout().range(crate::ParameterBlockKind::Omega);
    let entries = plan.omega_free_coordinate_entries();
    // A FREM plan's joint block is Omega's rows, then the covariates' (issue #494).
    let joint = plan.frem().map(|block| {
        let start = point.layout().range(crate::ParameterBlockKind::Frem).start;
        let factor = start + block.coordinate_dimension() - block.factor_entries.len();
        (factor, &block.factor_entries)
    });
    let free = plan.omega_free_indices();
    let mut on_replicated = Vec::new();
    for (f, factor) in prior.resolved_factors().iter().enumerate() {
        let ResolvedFactor::InverseWishart { density, .. } = factor else {
            continue;
        };
        let mut positions = Vec::with_capacity(density.q);
        for index in prior.factor_indices(f) {
            let entry = match &joint {
                Some((start, rows)) if index >= start => rows.get(index - start),
                _ => index.checked_sub(omega.start).and_then(|i| entries.get(i)),
            };
            let &(row, column) = entry.ok_or_else(|| {
                MantraError::Validation(
                    "an inverse-Wishart factor reads a coordinate outside Omega's chart".into(),
                )
            })?;
            if row == column {
                positions.push(row);
            }
        }
        let replicated = (plan.omega_replicas.iter())
            .flat_map(|replica| &replica.source_indices)
            .any(|index| positions.iter().any(|&p| free[p] == *index));
        if replicated {
            on_replicated.push((positions, density.clone()));
            continue;
        }
        let q = positions.len();
        let block = sub(free_basis, &positions, &positions);
        // B^-1 Psi B^-T, column by column through triangular solves.
        let scale = &density.scale;
        let mut half = vec![vec![0.0; q]; q];
        for j in 0..q {
            let column: Vec<f64> = (0..q).map(|i| scale[i][j]).collect();
            let solved = solve_cholesky_forward_substitution(&block, &column)?;
            for i in 0..q {
                half[i][j] = solved[i];
            }
        }
        let mut whitened = vec![vec![0.0; q]; q];
        for i in 0..q {
            let row = half[i].clone();
            let solved = solve_cholesky_forward_substitution(&block, &row)?;
            whitened[i][..q].copy_from_slice(&solved[..q]);
        }
        let denominator = n + density.nu + q as f64 + 1.0;
        for (a, &i) in positions.iter().enumerate() {
            for (b, &j) in positions.iter().enumerate() {
                free_moments[i][j] = (n * free_moments[i][j]
                    + 0.5 * (whitened[a][b] + whitened[b][a]))
                    / denominator;
            }
        }
    }
    Ok(on_replicated)
}
