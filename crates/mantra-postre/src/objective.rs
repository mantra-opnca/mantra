//! The recycled objective and its exact counterpart (`docs/postre.md` section 2).
//!
//! `SurfaceRecycledLaplaceContinuous(beta) = sum_i nll_hat_i(z_i(beta))`, half the sum of the
//! subject terms `D_i = 2 nll_i`, where `z_i(beta)` is subject `i`'s location under a structure.
//! Its gradient and Hessian are exact through the surfaces: `J_i' grad f_i` and `J_i' H_i J_i`,
//! with `J_i` the columns' values on their axes. A coefficient vector at which any subject's
//! location is not `qualified` by the support certificate is not evaluated.
//!
//! `FrozenNuisanceLaplaceContinuous(beta)` is the same sum with each term evaluated exactly: the
//! structure's package (the base fit with the groups' terms written in at `beta`), compiled and
//! evaluated by the production population evaluator, each subject seeded from its base-fit mode.
//! Since every axis is a mu-referenced population location or a fixed location (a parameter
//! with no random effect), this is the candidate's `LaplaceContinuous` with Omega and Sigma held
//! at the base fit.

use mantra_authoring::{apply_operations, Gate, TransformOperation};
use mantra_data::SegmentedPopulation;
use mantra_engine::{evaluate_population_with_cache, SubjectModeCache};
use mantra_exec::reduce::Accumulator;
use mantra_fit::FitResult;
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::candidates::{Column, Dictionary, Structure};
use crate::surface::{Support, SupportVerdict, Surfaces};

/// One evaluation of the recycled objective.
#[derive(Debug, Clone, PartialEq)]
pub struct RecycledEvaluation {
    pub value: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
}

/// Where a coefficient vector leaves support.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SupportExit {
    pub augmentation_required: usize,
    pub refit_required: usize,
    /// The first subject (bank order) that is not qualified.
    pub first_subject: usize,
}

/// What the methods on a bank (stepwise, LASSO) read of an objective over one structure: its
/// argument `x = [coefficients; nuisance coordinates]`, its value, gradient and Hessian, and each
/// subject's held-out term. The marginal bank's [`Recycled`] and the individual bank's
/// [`crate::individual::IndividualObjective`] are the two.
pub trait BankObjective: Sync {
    /// The argument's length.
    fn dimension(&self) -> usize;
    /// The number of coefficients, which lead the argument.
    fn coefficients(&self) -> usize;
    fn evaluate(&self, x: &[f64]) -> std::result::Result<RecycledEvaluation, SupportExit>;
    /// The value alone, for a line search's trials.
    fn value(&self, x: &[f64]) -> std::result::Result<f64, SupportExit> {
        self.evaluate(x).map(|e| e.value)
    }
    /// Subject `i`'s term at `x` where it is in support.
    fn held_out(&self, x: &[f64], i: usize) -> Option<f64>;
    fn columns(&self) -> &[Column];
    fn dictionary(&self) -> &Dictionary;
    /// Each subject's Pareto `k` at a fitted point, where the objective is an importance
    /// estimate (a draw bank); `None` otherwise.
    fn pareto_check(&self, _x: &[f64]) -> Option<crate::individual::ParetoCheck> {
        None
    }
}

impl BankObjective for Recycled<'_> {
    fn dimension(&self) -> usize {
        Recycled::dimension(self)
    }
    fn coefficients(&self) -> usize {
        Recycled::coefficients(self)
    }
    fn evaluate(&self, x: &[f64]) -> std::result::Result<RecycledEvaluation, SupportExit> {
        Recycled::evaluate(self, x)
    }
    fn held_out(&self, x: &[f64], i: usize) -> Option<f64> {
        Recycled::held_out(self, x, i)
    }
    fn columns(&self) -> &[Column] {
        &self.columns
    }
    fn dictionary(&self) -> &Dictionary {
        self.dictionary
    }
}

impl BankObjective for crate::individual::IndividualObjective<'_> {
    fn dimension(&self) -> usize {
        crate::individual::IndividualObjective::dimension(self)
    }
    fn coefficients(&self) -> usize {
        crate::individual::IndividualObjective::coefficients(self)
    }
    fn evaluate(&self, x: &[f64]) -> std::result::Result<RecycledEvaluation, SupportExit> {
        crate::individual::IndividualObjective::evaluate(self, x)
    }
    fn held_out(&self, x: &[f64], i: usize) -> Option<f64> {
        crate::individual::IndividualObjective::held_out(self, x, i)
    }
    fn pareto_check(&self, x: &[f64]) -> Option<crate::individual::ParetoCheck> {
        Some(crate::individual::IndividualObjective::pareto_check(
            self, x,
        ))
    }
    fn value(&self, x: &[f64]) -> std::result::Result<f64, SupportExit> {
        crate::individual::IndividualObjective::evaluate_gradient(self, x).map(|(value, _)| value)
    }
    fn columns(&self) -> &[Column] {
        &self.columns
    }
    fn dictionary(&self) -> &Dictionary {
        self.dictionary
    }
}

/// The recycled objective over one structure.
pub struct Recycled<'a> {
    pub dictionary: &'a Dictionary,
    pub surfaces: &'a Surfaces,
    pub support: &'a Support,
    pub anchor: &'a [f64],
    pub columns: Vec<Column>,
    pub order: mantra_types::ReductionOrder,
    /// The subjects summed over (bank order); every subject when `None`.
    pub subjects: Option<Vec<usize>>,
    /// The bank's shared axes (axis indices) the argument carries after the coefficients, in
    /// this order; every other shared axis is held at the anchor.
    pub shared: Vec<usize>,
}

impl<'a> Recycled<'a> {
    pub fn new(
        dictionary: &'a Dictionary,
        surfaces: &'a Surfaces,
        support: &'a Support,
        anchor: &'a [f64],
        structure: &[usize],
        order: mantra_types::ReductionOrder,
    ) -> Self {
        Self {
            dictionary,
            surfaces,
            support,
            anchor,
            columns: dictionary.columns(structure),
            order,
            subjects: None,
            shared: Vec::new(),
        }
    }

    /// The same objective with the shared axes `shared` free: its argument gains their chart
    /// coordinates after the coefficients, one each in this order.
    pub fn with_shared(mut self, shared: Vec<usize>) -> Self {
        self.shared = shared;
        self
    }

    /// The same objective summed over `subjects` only.
    pub fn over(mut self, subjects: Vec<usize>) -> Self {
        self.subjects = Some(subjects);
        self
    }

    fn subject_list(&self) -> Vec<usize> {
        match &self.subjects {
            Some(subjects) => subjects.clone(),
            None => (0..self.surfaces.len()).collect(),
        }
    }

    /// The argument's length: the coefficients, then the free shared axes.
    pub fn dimension(&self) -> usize {
        self.columns.len() + self.shared.len()
    }

    /// The number of coefficients (the columns), without the shared axes.
    pub fn coefficients(&self) -> usize {
        self.columns.len()
    }

    /// The bank point every subject's location starts from at `x`: the anchor with the free
    /// shared axes at `x`'s trailing coordinates.
    pub fn origin(&self, x: &[f64]) -> Vec<f64> {
        let p = self.columns.len();
        let mut origin = self.anchor.to_vec();
        for (k, &axis) in self.shared.iter().enumerate() {
            origin[axis] = x[p + k];
        }
        origin
    }

    /// Every subject's support verdict at `x`.
    pub fn support_at(&self, x: &[f64]) -> Option<SupportExit> {
        let p = self.columns.len();
        let origin = self.origin(x);
        let mut exit: Option<SupportExit> = None;
        for i in self.subject_list() {
            // A subject averaged over nodes is in support where every node is.
            let verdict = self
                .dictionary
                .locations(&origin, &self.columns, &x[..p], i)
                .iter()
                .map(|(_, _, z)| self.support.certify(self.surfaces, i, z).verdict)
                .find(|v| *v != SupportVerdict::Qualified)
                .unwrap_or(SupportVerdict::Qualified);
            if verdict == SupportVerdict::Qualified {
                continue;
            }
            let entry = exit.get_or_insert(SupportExit {
                augmentation_required: 0,
                refit_required: 0,
                first_subject: i,
            });
            match verdict {
                SupportVerdict::AugmentationRequired => entry.augmentation_required += 1,
                SupportVerdict::RefitRequired => entry.refit_required += 1,
                SupportVerdict::Qualified => {}
            }
        }
        exit
    }

    /// The objective, its gradient and Hessian at `x`, or where it leaves support.
    pub fn evaluate(&self, x: &[f64]) -> std::result::Result<RecycledEvaluation, SupportExit> {
        if let Some(exit) = self.support_at(x) {
            return Err(exit);
        }
        Ok(self.evaluate_unchecked(x))
    }

    /// The argument's map to subject `i`'s bank point at one node: row `a` holds the axis each
    /// coordinate moves and by how much (`z = origin + sum_a x_a J_a`).
    fn jacobian(&self, i: usize, node: Option<usize>) -> Vec<(usize, f64)> {
        self.columns
            .iter()
            .map(|c| (c.axis, self.dictionary.value(c, i, node)))
            .chain(self.shared.iter().map(|&axis| (axis, 1.0)))
            .collect()
    }

    /// The Hessian in the coefficients of the surfaces' quadratic continuation: what the objective's
    /// curvature tends to far from every design point, where each kernel term has decayed. The
    /// objective is the continuation plus bounded kernel terms, so where this is positive definite
    /// the objective is bounded below over every coefficient vector, inside support or not.
    pub fn continuation_hessian(&self) -> Vec<Vec<f64>> {
        let n = self.dimension();
        let mut hessian = vec![vec![Accumulator::scalar(self.order); n]; n];
        for i in self.subject_list() {
            let Some(trend) = self.surfaces.trend_hessian(i) else {
                continue;
            };
            // A subject averaged over nodes contributes its nodes' curvatures by their weights:
            // the expected curvature, a diagnostic of the continuation rather than a bound.
            for (weight, node) in self.dictionary.nodes_for(&self.columns, i) {
                let jacobian = self.jacobian(i, node);
                for (a, &(axis_a, ja)) in jacobian.iter().enumerate() {
                    for (b, &(axis_b, jb)) in jacobian.iter().enumerate() {
                        let term = ja * trend[axis_a][axis_b] * jb;
                        hessian[a][b].add(&if node.is_some() { weight * term } else { term });
                    }
                }
            }
        }
        hessian
            .into_iter()
            .map(|row| row.into_iter().map(Accumulator::finish).collect())
            .collect()
    }

    /// The same, without the support check: the surfaces' own continuation outside support (arm
    /// H's dynamics under draw certification, and diagnostics). `x` is the coefficients followed
    /// by the free shared axes.
    pub fn evaluate_unchecked(&self, x: &[f64]) -> RecycledEvaluation {
        let n = self.dimension();
        let mut value = Accumulator::scalar(self.order);
        let mut gradient = vec![Accumulator::scalar(self.order); n];
        let mut hessian = vec![vec![Accumulator::scalar(self.order); n]; n];
        for i in self.subject_list() {
            let Some(term) = self.subject_term(x, i) else {
                continue;
            };
            value.add(&term.value);
            for ((g, row), (tg, trow)) in gradient
                .iter_mut()
                .zip(hessian.iter_mut())
                .zip(term.gradient.iter().zip(&term.hessian))
            {
                g.add(tg);
                for (h, t) in row.iter_mut().zip(trow) {
                    h.add(t);
                }
            }
        }
        RecycledEvaluation {
            value: value.finish(),
            gradient: gradient.into_iter().map(Accumulator::finish).collect(),
            hessian: hessian
                .into_iter()
                .map(|row| row.into_iter().map(Accumulator::finish).collect())
                .collect(),
        }
    }

    /// Subject `i`'s term at `x` where every location it reads is in support (its held-out score
    /// under a fold's fit); `None` otherwise or where it has no surface.
    pub fn held_out(&self, x: &[f64], i: usize) -> Option<f64> {
        let p = self.columns.len();
        crate::projection::held_out_value(
            self.dictionary,
            self.surfaces,
            self.support,
            &self.origin(x),
            &self.columns,
            &x[..p],
            i,
        )
    }

    /// The free shared axes' values at `x`, by axis index.
    pub fn shared_at(&self, x: &[f64]) -> Vec<(usize, f64)> {
        let p = self.columns.len();
        self.shared
            .iter()
            .enumerate()
            .map(|(k, &axis)| (axis, x[p + k]))
            .collect()
    }

    /// Subject `i`'s term: a single location's, or its nodes' average where it is marginalized.
    /// `None` where the subject has no surface.
    pub fn subject_term(&self, x: &[f64], i: usize) -> Option<RecycledEvaluation> {
        let nodes = self.dictionary.nodes_for(&self.columns, i);
        if nodes.len() > 1 {
            return self.marginal_term(x, i, &nodes);
        }
        let node = nodes.first().and_then(|(_, node)| *node);
        self.node_term(x, i, node)
    }

    /// Subject `i`'s term at one of its nodes (or its own values, `None`): the surface at its
    /// bank point, with its gradient `J' grad f` and Hessian `J' H J` in `x`.
    fn node_term(&self, x: &[f64], i: usize, node: Option<usize>) -> Option<RecycledEvaluation> {
        let p = self.columns.len();
        let origin = self.origin(x);
        let z = self
            .dictionary
            .location_at(&origin, &self.columns, &x[..p], i, node);
        let jet = self.surfaces.jet(i, &z)?;
        let jacobian = self.jacobian(i, node);
        let gradient = jacobian
            .iter()
            .map(|&(axis, j)| j * jet.gradient[axis])
            .collect();
        let hessian = jacobian
            .iter()
            .map(|&(axis_a, ja)| {
                jacobian
                    .iter()
                    .map(|&(axis_b, jb)| ja * jet.hessian[axis_a][axis_b] * jb)
                    .collect()
            })
            .collect();
        Some(RecycledEvaluation {
            value: jet.value,
            gradient,
            hessian,
        })
    }

    /// A subject's term averaged over its nodes: `f = -ln sum_q w_q exp(-l_q)`, with
    /// `grad f = sum_q pi_q a_q` and
    /// `hess f = sum_q pi_q H_q - (sum_q pi_q a_q a_q' - abar abar')`, where `l_q`, `a_q` and
    /// `H_q` are the node term's value, gradient and Hessian in `x`, and `pi_q` the node's
    /// posterior weight. `None` where the subject has no surface.
    pub fn marginal_term(
        &self,
        x: &[f64],
        i: usize,
        nodes: &[(f64, Option<usize>)],
    ) -> Option<RecycledEvaluation> {
        let n = self.dimension();
        let mut weights = Vec::with_capacity(nodes.len());
        let mut values = Vec::with_capacity(nodes.len());
        let mut scores = Vec::with_capacity(nodes.len());
        let mut curvatures = Vec::with_capacity(nodes.len());
        for &(weight, node) in nodes {
            let term = self.node_term(x, i, node)?;
            weights.push(weight);
            values.push(term.value);
            scores.push(term.gradient);
            curvatures.push(term.hessian);
        }
        let (value, posterior) = crate::missing::marginal_value(&weights, &values);
        let mean: Vec<f64> = (0..n)
            .map(|a| posterior.iter().zip(&scores).map(|(w, s)| w * s[a]).sum())
            .collect();
        let hessian = (0..n)
            .map(|a| {
                (0..n)
                    .map(|b| {
                        let within: f64 = posterior
                            .iter()
                            .zip(&curvatures)
                            .map(|(w, h)| w * h[a][b])
                            .sum();
                        let spread: f64 = posterior
                            .iter()
                            .zip(&scores)
                            .map(|(w, s)| w * s[a] * s[b])
                            .sum::<f64>()
                            - mean[a] * mean[b];
                        within - spread
                    })
                    .collect()
            })
            .collect();
        Some(RecycledEvaluation {
            value,
            gradient: mean,
            hessian,
        })
    }
}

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

/// `FrozenNuisanceLaplaceContinuous` of `structure` at `beta`: the population objective of its
/// package with Omega, Sigma and every other parameter at the base fit, and each subject's term.
pub fn frozen_nuisance(
    base: &ModelPackage,
    fit: &FitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    dictionary: &Dictionary,
    structure: &[usize],
    beta: &[f64],
) -> Result<(Option<f64>, Vec<Option<f64>>)> {
    frozen_nuisance_at(
        base,
        fit,
        population,
        policy,
        dictionary,
        structure,
        beta,
        &[],
    )
}

/// The same with the chart coordinates `shared` (label, value: the bank's shared axes) moved
/// from the base fit: the exact counterpart of the recycled objective with shared axes free,
/// every other parameter at the base fit.
#[allow(clippy::too_many_arguments)]
pub fn frozen_nuisance_at(
    base: &ModelPackage,
    fit: &FitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    dictionary: &Dictionary,
    structure: &[usize],
    beta: &[f64],
    shared: &[(String, f64)],
) -> Result<(Option<f64>, Vec<Option<f64>>)> {
    let package = structure_package(base, fit, dictionary, structure, beta)?;
    let mut plan =
        mantra_fit::uncertainty::compile_with_held(&package, fit.held.as_ref(), population)?;
    if !shared.is_empty() {
        plan = crate::bank::with_chart_coordinates(&plan, shared)?;
    }
    let mut seeds = SubjectModeCache::new();
    for subject in &fit.population_evaluation.subjects {
        seeds.record(subject.subject.clone(), subject.eta.clone());
    }
    let mut policy = policy.clone();
    policy.capture_subject_failures = true;
    let evaluation = evaluate_population_with_cache(&plan, population, &policy, Some(&seeds))?;
    let mut subjects: Vec<_> = population
        .subjects
        .iter()
        .map(|s| s.subject.clone())
        .collect();
    subjects.sort();
    let terms = subjects
        .iter()
        .map(|id| {
            evaluation
                .subjects
                .iter()
                .find(|s| &s.subject == id)
                .map(|s| s.laplace_nll)
        })
        .collect();
    let objective = evaluation
        .failures
        .is_empty()
        .then_some(evaluation.objective)
        .flatten();
    Ok((objective, terms))
}

/// A structure's admissibility for the projection search and the reference: `true` when every
/// forced group is present.
pub fn admissible(dictionary: &Dictionary, structure: &Structure) -> bool {
    dictionary.admissible(structure)
}
