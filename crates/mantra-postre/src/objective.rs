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
        }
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

    pub fn dimension(&self) -> usize {
        self.columns.len()
    }

    /// Every subject's support verdict at `beta`.
    pub fn support_at(&self, beta: &[f64]) -> Option<SupportExit> {
        let mut exit: Option<SupportExit> = None;
        for i in self.subject_list() {
            // A subject averaged over nodes is in support where every node is.
            let verdict = self
                .dictionary
                .locations(self.anchor, &self.columns, beta, i)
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

    /// The objective, its gradient and Hessian at `beta`, or where it leaves support.
    pub fn evaluate(&self, beta: &[f64]) -> std::result::Result<RecycledEvaluation, SupportExit> {
        if let Some(exit) = self.support_at(beta) {
            return Err(exit);
        }
        Ok(self.evaluate_unchecked(beta))
    }

    /// The Hessian in the coefficients of the surfaces' quadratic continuation: what the objective's
    /// curvature tends to far from every design point, where each kernel term has decayed. The
    /// objective is the continuation plus bounded kernel terms, so where this is positive definite
    /// the objective is bounded below over every coefficient vector, inside support or not.
    pub fn continuation_hessian(&self) -> Vec<Vec<f64>> {
        let p = self.columns.len();
        let mut hessian = vec![vec![Accumulator::scalar(self.order); p]; p];
        for i in self.subject_list() {
            let Some(trend) = self.surfaces.trend_hessian(i) else {
                continue;
            };
            // A subject averaged over nodes contributes its nodes' curvatures by their weights:
            // the expected curvature, a diagnostic of the continuation rather than a bound.
            for (weight, node) in self.dictionary.nodes_for(&self.columns, i) {
                let design: Vec<f64> = self
                    .columns
                    .iter()
                    .map(|c| self.dictionary.value(c, i, node))
                    .collect();
                for a in 0..p {
                    for b in 0..p {
                        let term = design[a]
                            * trend[self.columns[a].axis][self.columns[b].axis]
                            * design[b];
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
    /// H's dynamics under draw certification, and diagnostics).
    pub fn evaluate_unchecked(&self, beta: &[f64]) -> RecycledEvaluation {
        let p = self.columns.len();
        let mut value = Accumulator::scalar(self.order);
        let mut gradient = vec![Accumulator::scalar(self.order); p];
        let mut hessian = vec![vec![Accumulator::scalar(self.order); p]; p];
        for i in self.subject_list() {
            let nodes = self.dictionary.nodes_for(&self.columns, i);
            if nodes.len() > 1 {
                if let Some(term) = self.marginal_term(beta, i, &nodes) {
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
                continue;
            }
            let z = self
                .dictionary
                .location(self.anchor, &self.columns, beta, i);
            let Some(jet) = self.surfaces.jet(i, &z) else {
                continue;
            };
            value.add(&jet.value);
            let design: Vec<f64> = self
                .columns
                .iter()
                .map(|c| self.dictionary.groups[c.group].forms[c.form].columns[i][c.function])
                .collect();
            for a in 0..p {
                gradient[a].add(&(design[a] * jet.gradient[self.columns[a].axis]));
                for b in 0..p {
                    hessian[a][b].add(
                        &(design[a]
                            * jet.hessian[self.columns[a].axis][self.columns[b].axis]
                            * design[b]),
                    );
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
}

impl Recycled<'_> {
    /// A subject's term averaged over its nodes: `f = -ln sum_q w_q exp(-l_q)`, with
    /// `grad f = sum_q pi_q a_q` and
    /// `hess f = sum_q pi_q J_q' H_q J_q - (sum_q pi_q a_q a_q' - abar abar')`, where
    /// `l_q`, `a_q = J_q' grad l_q` and `H_q` are the surface's value, coefficient gradient and
    /// Hessian at node `q`, and `pi_q` the node's posterior weight. `None` where the subject has no
    /// surface.
    pub fn marginal_term(
        &self,
        beta: &[f64],
        i: usize,
        nodes: &[(f64, Option<usize>)],
    ) -> Option<RecycledEvaluation> {
        let p = self.columns.len();
        let mut weights = Vec::with_capacity(nodes.len());
        let mut values = Vec::with_capacity(nodes.len());
        let mut scores = Vec::with_capacity(nodes.len());
        let mut curvatures = Vec::with_capacity(nodes.len());
        for &(weight, node) in nodes {
            let z = self
                .dictionary
                .location_at(self.anchor, &self.columns, beta, i, node);
            let jet = self.surfaces.jet(i, &z)?;
            let design: Vec<f64> = self
                .columns
                .iter()
                .map(|c| self.dictionary.value(c, i, node))
                .collect();
            let score: Vec<f64> = (0..p)
                .map(|a| design[a] * jet.gradient[self.columns[a].axis])
                .collect();
            let curvature: Vec<Vec<f64>> = (0..p)
                .map(|a| {
                    (0..p)
                        .map(|b| {
                            design[a]
                                * jet.hessian[self.columns[a].axis][self.columns[b].axis]
                                * design[b]
                        })
                        .collect()
                })
                .collect();
            weights.push(weight);
            values.push(jet.value);
            scores.push(score);
            curvatures.push(curvature);
        }
        let (value, posterior) = crate::missing::marginal_value(&weights, &values);
        let mean: Vec<f64> = (0..p)
            .map(|a| posterior.iter().zip(&scores).map(|(w, s)| w * s[a]).sum())
            .collect();
        let hessian = (0..p)
            .map(|a| {
                (0..p)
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
    let package = structure_package(base, fit, dictionary, structure, beta)?;
    let plan = mantra_fit::uncertainty::compile_with_held(&package, fit.held.as_ref(), population)?;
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
