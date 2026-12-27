//! The design criterion as a function of a design (issue #49): per world, the groups' information
//! from the declared operator, its total `G = sum_g n_g M_g`, the criterion on it in the declared
//! chart and treatment, the aggregate over the worlds, and the aggregate's derivative in every
//! searched time (`tr(dPhi/dG n_g dM_g/dt)`) and every group size (`tr(dPhi/dG M_g)`).

use mantra_types::Result;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::criteria::{
    evaluate as evaluate_criterion, log_efficiency, natural_chart, sandwich_information,
    trace_product, Base, ChartedInformation, CriterionAtInformation, Matrix, Treatment,
};
use super::information::{total, GroupInformation, GroupMatrix, InformationSource};
use super::request::{CriterionChart, LaplaceFormSpec, SingularityPolicy};
use super::space::DesignPoint;
use super::worlds::{aggregate, Rule};

/// A world's criterion: its value, terms, `dValue/dS` (or `/dG`), `dValue/dH`, the likelihood
/// information read and, under an analysis prior, the approximate posterior precision the
/// criterion was taken of.
type WorldValue = (
    f64,
    Vec<TermEvaluation>,
    Matrix,
    Option<Matrix>,
    Matrix,
    Option<Matrix>,
);

/// An analysis prior's exact curvature `P_A` at each world's point (issue #383), in the operator's
/// coordinates; a world where it is not positive semidefinite holds the reason instead.
#[derive(Debug, Clone)]
pub(crate) struct PriorCurvature {
    pub digest: String,
    /// By the information source's world index.
    pub per_world: Vec<std::result::Result<Matrix, String>>,
}

/// The natural chart's labels and Jacobian.
pub(crate) type NaturalChart = (Vec<String>, Matrix);

/// One base criterion term of the objective: alone (weight one, no reference) or a compound's
/// component.
#[derive(Debug, Clone)]
pub(crate) struct Term {
    pub id: String,
    pub base: Base,
    pub treatment: Treatment,
    /// `None` for a plain criterion; the reference value per world for a compound component.
    pub references: Option<Vec<f64>>,
    pub weight: f64,
}

/// The whole objective.
pub(crate) struct Problem<'a> {
    pub source: &'a InformationSource<'a>,
    pub labels: Vec<String>,
    pub chart: CriterionChart,
    pub natural_charts: Vec<Option<NaturalChart>>,
    pub terms: Vec<Term>,
    pub singularity: SingularityPolicy,
    pub rule: Rule,
    pub weights: Vec<f64>,
    pub world_ids: Vec<String>,
    /// The information source's world index of each of this problem's worlds.
    pub world_indices: Vec<usize>,
    /// Robust minimax: each world's reference value of the (single) term.
    pub robust_references: Option<Vec<f64>>,
    /// The analysis prior's curvature, when the request declares one: the criterion then reads
    /// `Q = I_L + P_A`, the approximate posterior precision.
    pub prior: Option<std::rc::Rc<PriorCurvature>>,
}

/// One world's evaluation, as reported.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WorldEvaluation {
    pub world: String,
    /// The world's value entering the aggregate (the criterion, a compound's sum, or a robust
    /// rule's efficiency); `None` when not evaluable.
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// Each term's criterion at this world (one for a plain criterion).
    pub terms: Vec<TermEvaluation>,
    /// The total likelihood information in the operator's chart (for the Laplace operator, the
    /// form the criterion reads: the score outer product, the expected observed Hessian, or
    /// `H S^-1 H`): the data's alone, with or without an analysis prior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub information: Option<Matrix>,
    /// Under an analysis prior (issue #383), the matrix the criterion was taken of: `information`
    /// plus the prior's exact curvature at this world's point, an approximate posterior precision
    /// and never expected likelihood information.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approximate_posterior_precision: Option<Matrix>,
    /// The Laplace operator's two forms and their Monte Carlo standard errors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laplace: Option<LaplaceTotals>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LaplaceTotals {
    pub score_outer_product: Matrix,
    pub score_outer_product_standard_error: Matrix,
    pub expected_observed_hessian: Matrix,
    pub expected_observed_hessian_standard_error: Matrix,
    /// `E[H]^-1 E[s s^T] E[H]^-1`, when `E[H]` is positive definite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sandwich_covariance: Option<Matrix>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TermEvaluation {
    pub id: String,
    pub criterion: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<CriterionAtInformation>,
    /// `ln Eff` against the term's reference (a compound component or a robust world).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_efficiency: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<f64>,
}

/// A design's evaluation.
#[derive(Debug, Clone)]
pub(crate) struct Evaluation {
    pub value: Option<f64>,
    pub search_value: Option<f64>,
    pub tie: bool,
    pub message: Option<String>,
    pub worlds: Vec<WorldEvaluation>,
    /// `d (search value) / d t[group][sample]` (zero where not searched).
    pub d_times: Vec<Vec<f64>>,
    pub d_sizes: Vec<f64>,
    pub has_gradient: bool,
}

/// One world's information at a design, by group.
struct WorldInformation {
    groups: Vec<GroupInformation>,
    total: GroupMatrix,
}

/// The matrix the criterion reads from a total, and how to map its gradient back to the total's
/// forms.
enum Readout {
    Single,
    Score,
    Hessian,
    Sandwich(super::criteria::SandwichBack),
}

fn sym_inverse(m: &[Vec<f64>]) -> Option<Matrix> {
    let n = m.len();
    let d = nalgebra::DMatrix::from_fn(n, n, |i, j| m[i][j]);
    let inv = mantra_engine::dense::Factor::of(&d)?.inverse();
    Some(
        (0..n)
            .map(|i| (0..n).map(|j| inv[(i, j)]).collect())
            .collect(),
    )
}

impl Problem<'_> {
    fn laplace_form(&self) -> Option<LaplaceFormSpec> {
        match &self.source.operator {
            super::information::Operator::Laplace { form, .. } => Some(*form),
            _ => None,
        }
    }

    fn readout(&self, total: &GroupMatrix) -> std::result::Result<(Matrix, Readout), String> {
        match (total, self.laplace_form()) {
            (GroupMatrix::Single(g), _) => Ok((g.clone(), Readout::Single)),
            (GroupMatrix::Laplace { score, .. }, Some(LaplaceFormSpec::ScoreOuterProduct)) => {
                Ok((score.clone(), Readout::Score))
            }
            (
                GroupMatrix::Laplace { hessian, .. },
                Some(LaplaceFormSpec::ExpectedObservedHessian),
            ) => Ok((hessian.clone(), Readout::Hessian)),
            (GroupMatrix::Laplace { score, hessian, .. }, Some(LaplaceFormSpec::Sandwich)) => {
                let (info, back) = sandwich_information(score, hessian)?;
                Ok((info, Readout::Sandwich(back)))
            }
            _ => Err("the information's form does not match the operator".into()),
        }
    }

    fn laplace_totals(total: &GroupMatrix) -> Option<LaplaceTotals> {
        let GroupMatrix::Laplace {
            score,
            hessian,
            score_se,
            hessian_se,
            ..
        } = total
        else {
            return None;
        };
        let sandwich = sym_inverse(hessian).map(|hi| {
            let n = hi.len();
            let h = nalgebra::DMatrix::from_fn(n, n, |i, j| hi[i][j]);
            let s = nalgebra::DMatrix::from_fn(n, n, |i, j| score[i][j]);
            let c = &h * s * &h;
            (0..n)
                .map(|i| (0..n).map(|j| c[(i, j)]).collect())
                .collect()
        });
        Some(LaplaceTotals {
            score_outer_product: score.clone(),
            score_outer_product_standard_error: score_se.clone(),
            expected_observed_hessian: hessian.clone(),
            expected_observed_hessian_standard_error: hessian_se.clone(),
            sandwich_covariance: sandwich,
        })
    }

    /// The analysis prior's curvature for this problem's world `w`; `Ok(None)` without a prior.
    fn prior_at(&self, w: usize) -> std::result::Result<Option<Matrix>, String> {
        match &self.prior {
            None => Ok(None),
            Some(prior) => prior.per_world[self.world_indices[w]].clone().map(Some),
        }
    }

    /// The weighted mean of the worlds' prior curvatures, which the criterion of the expected
    /// information adds to the averaged likelihood information: `E[I_L + P_A]`.
    fn expected_prior(&self) -> std::result::Result<Option<Matrix>, String> {
        let mut out: Option<Matrix> = None;
        for (w, &weight) in self.weights.iter().enumerate() {
            let Some(p) = self.prior_at(w)? else {
                return Ok(None);
            };
            let acc = out.get_or_insert_with(|| vec![vec![0.0; p.len()]; p.len()]);
            for (a, row) in acc.iter_mut().zip(&p) {
                for (x, y) in a.iter_mut().zip(row) {
                    *x += weight * y;
                }
            }
        }
        Ok(out)
    }

    /// The criterion of one world at a total, its terms, and `dValue/d(total's forms)`; under an
    /// analysis prior, of the total plus `prior` (which no design moves, so the derivatives are
    /// the same expressions).
    fn world_value(
        &self,
        w: usize,
        total: &GroupMatrix,
        prior: Option<&Matrix>,
    ) -> std::result::Result<WorldValue, String> {
        let (matrix, readout) = self.readout(total)?;
        let posterior = prior.map(|p| {
            matrix
                .iter()
                .zip(p)
                .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x + y).collect())
                .collect::<Matrix>()
        });
        let charted = ChartedInformation::new(
            posterior.as_ref().unwrap_or(&matrix),
            &self.labels,
            self.chart,
            self.natural_charts[self.world_indices[w]].as_ref(),
        )
        .map_err(|e| e.to_string())?;
        let d = matrix.len();
        let mut gradient = vec![vec![0.0; d]; d];
        let mut value = 0.0;
        let mut terms = Vec::with_capacity(self.terms.len());
        for term in &self.terms {
            let evaluated =
                evaluate_criterion(&charted, &term.treatment, &term.base, &self.singularity)
                    .map_err(|e| format!("{}: {e}", term.id))?;
            let k = evaluated.report.reduced_labels.len();
            let (contribution, factor, log_eff, reference) =
                match (&term.references, &self.robust_references) {
                    (Some(refs), _) => {
                        let (le, f) =
                            log_efficiency(&term.base, evaluated.report.value, refs[w], k);
                        (term.weight * le, term.weight * f, Some(le), Some(refs[w]))
                    }
                    (None, Some(refs)) => {
                        let (le, f) =
                            log_efficiency(&term.base, evaluated.report.value, refs[w], k);
                        let eff = mantra_types::math::exp(le);
                        (eff, eff * f, Some(le), Some(refs[w]))
                    }
                    (None, None) => (evaluated.report.value, 1.0, None, None),
                };
            value += contribution;
            for (gr, er) in gradient.iter_mut().zip(&evaluated.gradient) {
                for (x, y) in gr.iter_mut().zip(er) {
                    *x += factor * y;
                }
            }
            terms.push(TermEvaluation {
                id: term.id.clone(),
                criterion: term.base.name().into(),
                at: Some(evaluated.report),
                log_efficiency: log_eff,
                reference,
            });
        }
        let (d_score, d_hessian) = match readout {
            Readout::Single | Readout::Score => (gradient.clone(), None),
            Readout::Hessian => (vec![vec![0.0; d]; d], Some(gradient.clone())),
            Readout::Sandwich(back) => {
                let (s, h) = back(&gradient);
                (s, Some(h))
            }
        };
        Ok((value, terms, d_score, d_hessian, matrix, posterior))
    }

    /// `tr(dPhi/dforms * delta)` for a total's (or a group's) forms.
    fn pair_trace(d_score: &Matrix, d_hessian: Option<&Matrix>, delta: &GroupMatrix) -> f64 {
        match delta {
            GroupMatrix::Single(m) => trace_product(d_score, m),
            GroupMatrix::Laplace { score, hessian, .. } => {
                trace_product(d_score, score) + d_hessian.map_or(0.0, |h| trace_product(h, hessian))
            }
        }
    }

    /// Evaluates the objective at `point`, with its derivatives in `searched` times and the group
    /// sizes when `gradient`.
    pub fn evaluate(
        &self,
        point: &DesignPoint,
        searched: &[(usize, usize)],
        gradient: bool,
    ) -> Evaluation {
        let groups = point.groups.len();
        let mut d_times: Vec<Vec<f64>> = point
            .groups
            .iter()
            .map(|g| vec![0.0; g.times.len()])
            .collect();
        let mut d_sizes = vec![0.0; groups];
        let failed = |message: String, worlds: Vec<WorldEvaluation>| Evaluation {
            value: None,
            search_value: None,
            tie: false,
            message: Some(message),
            worlds,
            d_times: Vec::new(),
            d_sizes: Vec::new(),
            has_gradient: false,
        };
        // Every world's information.
        let mut infos: Vec<std::result::Result<WorldInformation, String>> = Vec::new();
        for &w in &self.world_indices {
            let mut group_infos = Vec::with_capacity(groups);
            let mut error = None;
            for g in 0..groups {
                let samples: Vec<usize> = searched
                    .iter()
                    .filter(|(gg, _)| *gg == g)
                    .map(|(_, s)| *s)
                    .collect();
                match self.source.group_information(
                    w,
                    g,
                    &point.groups[g].times,
                    &samples,
                    gradient,
                ) {
                    Ok(info) => group_infos.push(info),
                    Err(e) => {
                        error = Some(format!("group {}: {e}", self.source.space.groups[g].id));
                        break;
                    }
                }
            }
            infos.push(match error {
                Some(e) => Err(e),
                None => {
                    let total = total(&group_infos, point);
                    Ok(WorldInformation {
                        groups: group_infos,
                        total,
                    })
                }
            });
        }
        // The criterion of the averaged information is one evaluation on the weighted total.
        if self.rule == Rule::CriterionOfExpectedInformation {
            let mut averaged = None;
            for (info, &weight) in infos.iter().zip(&self.weights) {
                match info {
                    Ok(info) => info.total.scaled_add(&mut averaged, weight),
                    Err(e) => return failed(e.clone(), Vec::new()),
                }
            }
            let averaged = averaged.expect("worlds");
            let prior = match self.expected_prior() {
                Ok(p) => p,
                Err(e) => return failed(e, Vec::new()),
            };
            return match self.world_value(0, &averaged, prior.as_ref()) {
                Ok((value, terms, d_score, d_hessian, matrix, posterior)) => {
                    if gradient {
                        for (info, &weight) in infos.iter().zip(&self.weights) {
                            let info = info.as_ref().unwrap();
                            self.accumulate(
                                info,
                                point,
                                weight,
                                &d_score,
                                d_hessian.as_ref(),
                                &mut d_times,
                                &mut d_sizes,
                            );
                        }
                    }
                    Evaluation {
                        value: Some(value),
                        search_value: Some(value),
                        tie: false,
                        message: None,
                        worlds: vec![WorldEvaluation {
                            world: "expected_information".into(),
                            value: Some(value),
                            message: None,
                            terms,
                            information: Some(matrix),
                            approximate_posterior_precision: posterior,
                            laplace: Self::laplace_totals(&averaged),
                        }],
                        d_times,
                        d_sizes,
                        has_gradient: gradient,
                    }
                }
                Err(e) => failed(e, Vec::new()),
            };
        }
        let mut values = Vec::with_capacity(infos.len());
        let mut worlds = Vec::with_capacity(infos.len());
        let mut grads = Vec::with_capacity(infos.len());
        let mut first_failure = None;
        for (w, info) in infos.iter().enumerate() {
            let id = self.world_id(w);
            match info.as_ref().map_err(|e| e.clone()).and_then(|i| {
                let prior = self.prior_at(w)?;
                self.world_value(w, &i.total, prior.as_ref())
            }) {
                Ok((value, terms, d_score, d_hessian, matrix, posterior)) => {
                    values.push(value);
                    grads.push((d_score, d_hessian));
                    worlds.push(WorldEvaluation {
                        world: id,
                        value: Some(value),
                        message: None,
                        terms,
                        information: Some(matrix),
                        approximate_posterior_precision: posterior,
                        laplace: info
                            .as_ref()
                            .ok()
                            .and_then(|i| Self::laplace_totals(&i.total)),
                    });
                }
                Err(e) => {
                    first_failure.get_or_insert_with(|| format!("world {id}: {e}"));
                    worlds.push(WorldEvaluation {
                        world: id,
                        value: None,
                        message: Some(e),
                        terms: Vec::new(),
                        information: None,
                        approximate_posterior_precision: None,
                        laplace: info
                            .as_ref()
                            .ok()
                            .and_then(|i| Self::laplace_totals(&i.total)),
                    });
                }
            }
        }
        if let Some(message) = first_failure {
            // A failed world stays in the denominator: the aggregate is not evaluable.
            return failed(message, worlds);
        }
        let agg = aggregate(&self.rule, &self.weights, &values);
        if gradient {
            for (w, info) in infos.iter().enumerate() {
                let coefficient = agg.coefficients[w];
                if coefficient == 0.0 {
                    continue;
                }
                let info = info.as_ref().unwrap();
                let (d_score, d_hessian) = &grads[w];
                self.accumulate(
                    info,
                    point,
                    coefficient,
                    d_score,
                    d_hessian.as_ref(),
                    &mut d_times,
                    &mut d_sizes,
                );
            }
        }
        Evaluation {
            value: Some(agg.value),
            search_value: Some(agg.search_value),
            tie: agg.tie,
            message: None,
            worlds,
            d_times,
            d_sizes,
            has_gradient: gradient,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate(
        &self,
        info: &WorldInformation,
        point: &DesignPoint,
        coefficient: f64,
        d_score: &Matrix,
        d_hessian: Option<&Matrix>,
        d_times: &mut [Vec<f64>],
        d_sizes: &mut [f64],
    ) {
        for (g, group) in info.groups.iter().enumerate() {
            let size = point.groups[g].size;
            d_sizes[g] += coefficient * Self::pair_trace(d_score, d_hessian, &group.matrix);
            for (s, derivative) in group.time_derivatives.iter().enumerate() {
                if let Some(derivative) = derivative {
                    d_times[g][s] +=
                        coefficient * size * Self::pair_trace(d_score, d_hessian, derivative);
                }
            }
        }
    }

    pub fn world_id(&self, w: usize) -> String {
        self.world_ids
            .get(w)
            .cloned()
            .unwrap_or_else(|| w.to_string())
    }
}

/// Builds the natural charts of every world when the criterion asks for them.
pub(crate) fn natural_charts(
    chart: CriterionChart,
    source: &InformationSource<'_>,
    labels: &[String],
) -> Result<Vec<Option<NaturalChart>>> {
    source
        .plans
        .iter()
        .map(|plan| match chart {
            CriterionChart::Operator => Ok(None),
            CriterionChart::Natural => natural_chart(plan, labels).map(Some),
        })
        .collect()
}
