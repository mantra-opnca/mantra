// Every tensor-shaped loop below indexes several parallel matrices/vectors at once (class,
// coordinate, and weight-block indices) — matching `laplace_hessian_vector.rs`/`rtr.rs`'s own
// crate-local convention of allowing this lint for the same reason.
#![allow(clippy::needless_range_loop)]

//! Matrix-free Hessian-vector operator for `population_mixture` under `Rtr`'s `ImplicitAdjoint`
//! gradient backend (issue #175).
//!
//! `Bfgs`/`Lbfgs` already support `ImplicitAdjoint` for a mixture plan via
//! [`crate::population_mixture_laplace_nll_implicit_adjoint_gradient_cached`] — gradient only,
//! since quasi-Newton needs no curvature. `Rtr`'s trust-region subproblem additionally needs a
//! Hessian action; forming the dense mixture Hessian
//! ([`crate::population_mixture_laplace_nll_implicit_function_theorem_closure_cached`]) would
//! defeat the point of choosing `ImplicitAdjoint` (avoiding the `O(theta_dim^2)` dense assembly
//! `FullImplicitClosure` pays for). This module instead applies `mixture_information.rs`'s own
//! Louis'-identity combination matrix-free. Per subject `i`, with posterior class probability
//! `P_ik`, class-`k` gradient `g_ik`, and `g_bar = sum_k P_ik * g_ik` (identical to
//! `mixture_information.rs`'s own notation):
//!
//! `H_bar . v = sum_k P_ik * (H_ik . v) - sum_k P_ik * (g_ik - g_bar) * [(g_ik - g_bar) . v]`
//!
//! — `K` per-class *exact* matrix-free Hessian-vector applications
//! ([`crate::SubjectLaplaceHessianVectorOperator::apply_joint`], one per
//! `mantra_engine::bind_mixture_class` result, never forming any per-class `H_ik`) plus a cheap
//! rank-`K` outer-product correction built only from the already-available per-class adjoint
//! gradients `g_ik` (`subject_laplace_implicit_adjoint_gradient_with_precomputed_cached`, the same
//! call `population_mixture_laplace_nll_implicit_adjoint_gradient_cached`'s own per-class loop
//! already uses).
//!
//! The `MixtureWeights::Fit` weight block (`K - 1` additive-log-ratio coordinates) needs no
//! matrix-free treatment at all: `mixture_information.rs`'s own module doc derives its
//! gradient/Hessian/theta-cross terms from the per-class gradients alone, never from any `H_ik` —
//! and `K` (the number of mixture classes) is always small (2-5 in practice), so the whole weight
//! block (its own small `(K-1) x (K-1)` Hessian, and its `(K-1) x theta_dim` cross-block with
//! theta, chart-chained through `mantra_manifolds::ProbabilitySimplexPoint`) is cheap dense
//! computation. Because none of it depends on the eventual direction `v`, it is computed once at
//! construction time rather than inside every `apply()` call.
//!
//! Each class's per-subject conditional-mode search is run *twice* here, exactly like
//! `mixture_information.rs`'s own per-class loops: once via `evaluate_subject_detailed_seeded` to
//! get `nll_ik` (needed for the posterior weight), and once — warm-started from the first call's
//! `eta_hat` — to build that class's own matrix-free operator and adjoint gradient together. As
//! with the non-mixture `ImplicitAdjoint` backend
//! ([`crate::PopulationLaplaceHessianVectorOperator::new_with_scope`]'s own doc comment), this pays
//! for two independent per-subject-per-class third-order-jet sweeps (one for the adjoint gradient,
//! one for the Hessian-vector operator's own construction) — a known, documented cost, not an
//! oversight.
use mantra_types::math;

use std::sync::Arc;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::{bind_mixture_class, evaluate_subject_detailed_seeded, SubjectModeCache};
use mantra_exec::reduce::Accumulator;
use mantra_manifolds::MatrixFreeOperator;
use mantra_model::{ExecutableModelPlan, MixtureWeights, RuntimePolicy};
use mantra_types::{MantraError, ReductionOrder, Result, SubjectId};

use crate::mixture_information::{mask_theta_vector, mixture_class_omega_override_segment};
use crate::population_conditional_nll_closure::{
    subject_laplace_implicit_adjoint_gradient_with_precomputed_cached, theta_parameter_names,
    OmegaPrecomputedDerivatives,
};
use crate::SubjectLaplaceHessianVectorOperator;

/// One mixture class's direction-independent construction inputs, built once per class (not once
/// per subject-per-class, unlike `mixture_information.rs`'s own per-subject loops) and shared via
/// `Arc` across every subject's per-class operator — the same efficiency convention
/// [`crate::PopulationLaplaceHessianVectorOperator::new_with_scope`] already uses for its single
/// (non-mixture) model.
struct MixtureClassOperatorTemplate {
    class_label: String,
    /// The closure-order Omega segment this class does not depend on because it declares its own
    /// covariance (issue #260), else `None`; see [`mixture_class_omega_override_segment`].
    omega_override: Option<std::ops::Range<usize>>,
    model: Arc<ExecutableModelPlan>,
    precomputed: OmegaPrecomputedDerivatives,
}

/// One subject's own per-class matrix-free operators, gradients, and posterior — everything
/// [`PopulationMixtureLaplaceHessianVectorOperator::apply`] needs to combine via the Louis'-identity
/// rank-`K` correction, plus this subject's own natural (pre-simplex-chart) weight-block
/// contribution (always computed — cheap reuse of quantities already in hand — regardless of
/// whether `mixture.weights` is `Fixed` or `Fit`; the population constructor decides whether to
/// fold it into [`MixtureWeightHessianBlock`]).
struct SubjectMixtureHessianVectorOperator {
    class_operators: Vec<SubjectLaplaceHessianVectorOperator>,
    /// Per class, the Omega segment projected out of its operator (issue #260): `P H_ik P`.
    omega_overrides: Vec<Option<std::ops::Range<usize>>>,
    /// Each class's own adjoint theta-gradient, closure order `[fixed; residual; omega]`.
    class_gradients: Vec<Vec<f64>>,
    posterior: Vec<f64>,
    g_bar: Vec<f64>,
    converged: bool,
    damping: f64,
    /// `-P_ik/w_k`, `K`-length — `mixture_information.rs`'s own `weight_gradient` field.
    weight_gradient: Vec<f64>,
    /// `(P_ik/w_k)*(P_il/w_l)`, `K x K`.
    weight_hessian: Vec<Vec<f64>>,
    /// `(P_ik/w_k)*(g_ik[c] - g_bar[c])`, `K x theta_dim` (closure order).
    weight_theta_cross: Vec<Vec<f64>>,
}

fn build_subject_operator(
    all_templates: &[MixtureClassOperatorTemplate],
    all_weights: &[f64],
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    theta_dim: usize,
) -> Result<SubjectMixtureHessianVectorOperator> {
    // A FREM cell table's subject is a mixture over the cells its observed categories allow
    // (issue #302); the per-class fields below are over those, the weight blocks over all `K`,
    // zero at a class it cannot be in.
    let admissible = mantra_engine::frem::admissible_classes(&all_templates[0].model, subject)?;
    let templates: Vec<&MixtureClassOperatorTemplate> =
        admissible.iter().map(|&k| &all_templates[k]).collect();
    let weights: Vec<f64> = admissible.iter().map(|&k| all_weights[k]).collect();
    let mut nll = Vec::with_capacity(templates.len());
    let mut gradients: Vec<Vec<f64>> = Vec::with_capacity(templates.len());
    let mut class_operators = Vec::with_capacity(templates.len());
    let mut converged = true;
    let mut damping = 0.0_f64;

    for template in templates.iter().copied() {
        let evaluation = evaluate_subject_detailed_seeded(&template.model, subject, policy, None)
            .map_err(|failure| {
            MantraError::Numerical(format!(
                "subject {} failed evaluating mixture class {} during \
PopulationMixtureLaplaceHessianVectorOperator construction ({:?}): {}",
                failure.subject.0, template.class_label, failure.stage, failure.message
            ))
        })?;
        let mut warm_start = SubjectModeCache::new();
        warm_start.record(subject.subject.clone(), evaluation.eta.clone());

        let adjoint = subject_laplace_implicit_adjoint_gradient_with_precomputed_cached(
            &template.model,
            subject,
            policy,
            &template.precomputed,
            Some(&warm_start),
        )?;
        if adjoint.gradient.len() != theta_dim {
            return Err(MantraError::Numerical(format!(
                "mixture class {} produced an adjoint theta gradient of dimension {}, expected \
{theta_dim}",
                template.class_label,
                adjoint.gradient.len()
            )));
        }
        let operator = SubjectLaplaceHessianVectorOperator::new_with_precomputed_and_shared_model(
            &template.model,
            Arc::clone(&template.model),
            subject,
            policy,
            &template.precomputed,
            Some(&warm_start),
            None,
        )?;

        converged = converged && evaluation.converged && adjoint.converged && operator.converged();
        damping = damping
            .max(adjoint.eta_hessian_damping)
            .max(operator.eta_hessian_damping());
        nll.push(evaluation.laplace_nll);
        let mut class_gradient = adjoint.gradient;
        if let Some(segment) = &template.omega_override {
            mask_theta_vector(&mut class_gradient, segment);
        }
        gradients.push(class_gradient);
        class_operators.push(operator);
    }

    let ln_terms: Vec<f64> = weights
        .iter()
        .zip(&nll)
        .map(|(weight, subject_nll)| math::ln(*weight) - subject_nll)
        .collect();
    let log_marginal = mantra_types::math::log_sum_exp(&ln_terms);
    let posterior: Vec<f64> = ln_terms
        .iter()
        .map(|term| math::exp(term - log_marginal))
        .collect();

    let mut g_bar = vec![0.0; theta_dim];
    for (probability, gradient) in posterior.iter().zip(&gradients) {
        for (total, value) in g_bar.iter_mut().zip(gradient) {
            *total += probability * value;
        }
    }

    let k = all_weights.len();
    let mut posterior_over_weight = vec![0.0; k];
    for (&class, (p, w)) in admissible.iter().zip(posterior.iter().zip(&weights)) {
        posterior_over_weight[class] = p / w;
    }
    let weight_gradient: Vec<f64> = posterior_over_weight.iter().map(|pw| -pw).collect();
    let mut weight_hessian = vec![vec![0.0; k]; k];
    for a in 0..k {
        for b in 0..k {
            weight_hessian[a][b] = posterior_over_weight[a] * posterior_over_weight[b];
        }
    }
    let mut weight_theta_cross = vec![vec![0.0; theta_dim]; k];
    for (&class_index, class_gradient) in admissible.iter().zip(&gradients) {
        for c in 0..theta_dim {
            weight_theta_cross[class_index][c] =
                posterior_over_weight[class_index] * (class_gradient[c] - g_bar[c]);
        }
    }

    Ok(SubjectMixtureHessianVectorOperator {
        class_operators,
        omega_overrides: templates
            .iter()
            .map(|template| template.omega_override.clone())
            .collect(),
        class_gradients: gradients,
        posterior,
        g_bar,
        converged,
        damping,
        weight_gradient,
        weight_hessian,
        weight_theta_cross,
    })
}

impl SubjectMixtureHessianVectorOperator {
    /// This subject's contribution to the Louis'-identity Hessian-vector product, `w` in closure
    /// order `[fixed; residual; omega]`, length `theta_dim`.
    fn apply_joint(&self, w: &[f64]) -> Result<Vec<f64>> {
        let theta_dim = w.len();
        let mut total = vec![0.0; theta_dim];
        let mut deviations: Vec<Vec<f64>> = Vec::with_capacity(self.class_operators.len());
        for (class_index, operator) in self.class_operators.iter().enumerate() {
            // `P H_ik P`: an overridden class never sees the base-Omega coordinates (issue #260).
            let hv = match &self.omega_overrides[class_index] {
                Some(segment) => {
                    let mut projected = w.to_vec();
                    mask_theta_vector(&mut projected, segment);
                    let mut hv = operator.apply_joint(&projected)?;
                    mask_theta_vector(&mut hv, segment);
                    hv
                }
                None => operator.apply_joint(w)?,
            };
            let probability = self.posterior[class_index];
            for (total_value, value) in total.iter_mut().zip(&hv) {
                *total_value += probability * value;
            }
            let deviation: Vec<f64> = self.class_gradients[class_index]
                .iter()
                .zip(&self.g_bar)
                .map(|(g, g_bar)| g - g_bar)
                .collect();
            deviations.push(deviation);
        }
        for (class_index, deviation) in deviations.iter().enumerate() {
            let probability = self.posterior[class_index];
            let dot: f64 = deviation.iter().zip(w).map(|(d, wi)| d * wi).sum();
            for (total_value, d) in total.iter_mut().zip(deviation) {
                *total_value -= probability * dot * d;
            }
        }
        Ok(total)
    }
}

/// The `MixtureWeights::Fit` weight block's own direction-independent Hessian/cross-block,
/// precomputed once at construction — see the module doc for why this needs no matrix-free
/// treatment. `None` for `MixtureWeights::Fixed`.
struct MixtureWeightHessianBlock {
    /// `(K-1) x (K-1)`, additive-log-ratio chart coordinates.
    hessian: Vec<Vec<f64>>,
    /// `(K-1) x theta_dim`, columns in closure order `[fixed; residual; omega]`.
    theta_cross: Vec<Vec<f64>>,
}

/// Population-level matrix-free Hessian-vector operator for a `population_mixture`-bearing plan's
/// class-marginalized `laplace_nll` objective, for `Rtr`'s `ImplicitAdjoint` gradient backend
/// (issue #175). See the module doc for the Louis'-identity combination this applies.
///
/// `H * v = sum_i (subject operator_i) * v`, summed in subject order for bitwise thread-count
/// invariance — the same convention [`crate::PopulationLaplaceHessianVectorOperator`] uses.
pub struct PopulationMixtureLaplaceHessianVectorOperator {
    p: usize,
    r: usize,
    m: usize,
    /// `K - 1` when `MixtureWeights::Fit`, else `0`.
    weight_free_dim: usize,
    subjects: Vec<(SubjectId, SubjectMixtureHessianVectorOperator)>,
    weight_block: Option<MixtureWeightHessianBlock>,
    num_threads: Option<usize>,
    /// `policy.execution.reduction()` at construction time: the order `apply` sums the subjects'
    /// products in (issue #17).
    reduction: ReductionOrder,
}

impl PopulationMixtureLaplaceHessianVectorOperator {
    /// Builds this operator for `model`'s `population_mixture` at the coordinates `model` is
    /// already resolved to. Returns an error if `model.population_mixture` is `None`, or if
    /// `model` carries any held (non-free) fixed/residual coordinate — the same scope boundary
    /// [`crate::PopulationLaplaceHessianVectorOperator::new_with_scope`] already documents (issue
    /// #199): this operator assumes every fixed/residual coordinate it is handed is a genuine
    /// fitting coordinate.
    pub fn new(
        model: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        policy: &RuntimePolicy,
    ) -> Result<Self> {
        let mixture = model.population_mixture.as_ref().ok_or_else(|| {
            MantraError::Unsupported(
                "PopulationMixtureLaplaceHessianVectorOperator needs a population_mixture-bearing \
plan"
                    .into(),
            )
        })?;
        model.reject_any_held("PopulationMixtureLaplaceHessianVectorOperator")?;

        let names = theta_parameter_names(model);
        let theta_dim = names.len();
        let p = model.free_fixed_coordinate_labels().len();
        let r = model.free_residual_coordinate_labels().len();
        let m = theta_dim - p - r;

        let templates: Vec<MixtureClassOperatorTemplate> = mixture
            .classes
            .iter()
            .map(|class| {
                let class_model = bind_mixture_class(model, class)?;
                let precomputed = OmegaPrecomputedDerivatives::for_omega(&class_model)?;
                Ok(MixtureClassOperatorTemplate {
                    class_label: class.id.0.clone(),
                    omega_override: mixture_class_omega_override_segment(model, class),
                    model: Arc::new(class_model),
                    precomputed,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let weight_values = mixture.weights.values().to_vec();
        let num_classes = mixture.classes.len();

        let build_all = || -> Result<Vec<(SubjectId, SubjectMixtureHessianVectorOperator)>> {
            mantra_exec::try_map(
                mantra_exec::Axis::Subject,
                &population.subjects,
                |subject| {
                    let operator = build_subject_operator(
                        &templates,
                        &weight_values,
                        subject,
                        policy,
                        theta_dim,
                    )?;
                    Ok((subject.subject.clone(), operator))
                },
            )
        };
        let subjects =
            mantra_engine::prepared::region(&population.subjects, policy.num_threads, build_all)??;

        let (weight_block, weight_free_dim) = if matches!(
            mixture.weights,
            MixtureWeights::Fit { .. }
        ) {
            let order = policy.execution.reduction();
            let mut weight_gradient_natural = Accumulator::vector(order, num_classes);
            let mut weight_hessian_natural = Accumulator::matrix(order, num_classes, num_classes);
            let mut weight_theta_cross_natural = Accumulator::matrix(order, num_classes, theta_dim);
            for (_, operator) in &subjects {
                weight_gradient_natural.add(&operator.weight_gradient);
                weight_hessian_natural.add(&operator.weight_hessian);
                weight_theta_cross_natural.add(&operator.weight_theta_cross);
            }
            let (weight_gradient_natural, weight_hessian_natural, weight_theta_cross_natural) = (
                weight_gradient_natural.finish(),
                weight_hessian_natural.finish(),
                weight_theta_cross_natural.finish(),
            );

            let simplex = mantra_manifolds::ProbabilitySimplexPoint::new(weight_values.clone())?;
            let jacobian = simplex.coordinate_jacobian()?;
            let second_derivatives = simplex.second_coordinate_derivatives()?;
            let free_dim = num_classes - 1;

            let mut hessian = vec![vec![0.0; free_dim]; free_dim];
            for a in 0..free_dim {
                for b in 0..free_dim {
                    let mut value = 0.0;
                    for k_index in 0..num_classes {
                        for l_index in 0..num_classes {
                            value += weight_hessian_natural[k_index][l_index]
                                * jacobian[k_index][a]
                                * jacobian[l_index][b];
                        }
                        value +=
                            weight_gradient_natural[k_index] * second_derivatives[k_index][a][b];
                    }
                    hessian[a][b] = value;
                }
            }

            let mut theta_cross = vec![vec![0.0; theta_dim]; free_dim];
            for a in 0..free_dim {
                for c in 0..theta_dim {
                    let mut value = 0.0;
                    for k_index in 0..num_classes {
                        value += weight_theta_cross_natural[k_index][c] * jacobian[k_index][a];
                    }
                    theta_cross[a][c] = value;
                }
            }

            (
                Some(MixtureWeightHessianBlock {
                    hessian,
                    theta_cross,
                }),
                free_dim,
            )
        } else {
            (None, 0)
        };

        Ok(Self {
            p,
            r,
            m,
            weight_free_dim,
            subjects,
            weight_block,
            num_threads: policy.num_threads,
            reduction: policy.execution.reduction(),
        })
    }

    /// Subjects whose conditional-mode search (any class) did not converge — see
    /// [`crate::PopulationLaplaceHessianVectorOperator::unconverged_subjects`]'s own doc.
    pub fn unconverged_subjects(&self) -> Vec<SubjectId> {
        self.subjects
            .iter()
            .filter(|(_, operator)| !operator.converged)
            .map(|(subject, _)| subject.clone())
            .collect()
    }

    /// Subjects whose eta-eta Hessian block needed damping (any class) — see
    /// [`crate::PopulationLaplaceHessianVectorOperator::damped_subjects`]'s own doc.
    pub fn damped_subjects(&self) -> Vec<SubjectId> {
        self.subjects
            .iter()
            .filter(|(_, operator)| operator.damping > 0.0)
            .map(|(subject, _)| subject.clone())
            .collect()
    }

    /// Always empty: like `mixture_information.rs`'s own closures, this operator has no
    /// partial-subject-failure capture support (`RuntimePolicy.capture_subject_failures` is not
    /// consulted) — any class evaluation failure for any subject fails construction outright.
    pub fn failed_subjects(&self) -> Vec<SubjectId> {
        Vec::new()
    }

    /// RTR-order (`[fixed; omega; residual]`) index `i` -> closure-order (`[fixed; residual;
    /// omega]`) index — the identical permutation
    /// [`crate::PopulationLaplaceHessianVectorOperator`]'s own `HessianVectorScope::JointRtrOrder`
    /// applies, and `rtr.rs`'s `full_gradient_and_hessian`'s `coord_to_closure` closure.
    fn to_closure_index(&self, i: usize) -> usize {
        let (p, r, m) = (self.p, self.r, self.m);
        if i < p {
            i
        } else if i < p + m {
            p + r + (i - p)
        } else {
            p + (i - p - m)
        }
    }
}

impl MatrixFreeOperator for PopulationMixtureLaplaceHessianVectorOperator {
    fn dimension(&self) -> usize {
        self.p + self.r + self.m + self.weight_free_dim
    }

    fn apply(&self, vector: &[f64]) -> Result<Vec<f64>> {
        let dimension = self.dimension();
        if vector.len() != dimension {
            return Err(MantraError::Validation(format!(
                "vector dimension mismatch: expected {dimension}, got {}",
                vector.len()
            )));
        }
        let theta_dim = self.p + self.r + self.m;
        let (v_theta_rtr, v_phi) = vector.split_at(theta_dim);

        let mut w_closure = vec![0.0; theta_dim];
        for (i, &value) in v_theta_rtr.iter().enumerate() {
            w_closure[self.to_closure_index(i)] = value;
        }

        // Issue #160-style convention (see `PopulationLaplaceHessianVectorOperator::apply_with_
        // logdet_directional_trace`): parallelize the per-subject map, reduce serially in subject
        // order for bitwise thread-count invariance.
        let run = || -> Result<Vec<Vec<f64>>> {
            mantra_exec::try_map(
                mantra_exec::Axis::Subject,
                &self.subjects,
                |(_, operator)| operator.apply_joint(&w_closure),
            )
        };
        let contributions: Vec<Vec<f64>> = mantra_exec::scope(self.num_threads, run)??;

        let mut total_closure = Accumulator::vector(self.reduction, theta_dim);
        for contribution in &contributions {
            total_closure.add(contribution);
        }
        let total_closure = total_closure.finish();

        let mut y_theta_rtr = vec![0.0; theta_dim];
        for i in 0..theta_dim {
            y_theta_rtr[i] = total_closure[self.to_closure_index(i)];
        }

        let Some(block) = &self.weight_block else {
            return Ok(y_theta_rtr);
        };
        let free_dim = self.weight_free_dim;

        let mut cross_contribution_closure = vec![0.0; theta_dim];
        for a in 0..free_dim {
            for c in 0..theta_dim {
                cross_contribution_closure[c] += block.theta_cross[a][c] * v_phi[a];
            }
        }
        for i in 0..theta_dim {
            y_theta_rtr[i] += cross_contribution_closure[self.to_closure_index(i)];
        }

        let mut y_phi = vec![0.0; free_dim];
        for a in 0..free_dim {
            let mut value = 0.0;
            for b in 0..free_dim {
                value += block.hessian[a][b] * v_phi[b];
            }
            for c in 0..theta_dim {
                value += block.theta_cross[a][c] * w_closure[c];
            }
            y_phi[a] = value;
        }

        let mut output = Vec::with_capacity(dimension);
        output.extend_from_slice(&y_theta_rtr);
        output.extend_from_slice(&y_phi);
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_events, EventKind, EventRecord};
    use mantra_model::{load_model_package, Expression, MixtureConditionTarget, PopulationMixture};
    use mantra_types::SemanticId;

    /// Same fixture shape as `mixture_information.rs`'s own `mixture_fixture()`/
    /// `mixture_population()` test helpers, duplicated here per this crate's own convention of not
    /// sharing test-only fixtures across modules (see `mixture_information.rs`'s `apply_theta` doc
    /// comment).
    fn mixture_fixture(weights: MixtureWeights) -> ExecutableModelPlan {
        mixture_fixture_with_override(weights, false)
    }

    /// `fast_omega_override`: the FAST class declares its own subject-block covariance (issue
    /// #260).
    fn mixture_fixture_with_override(
        weights: MixtureWeights,
        fast_omega_override: bool,
    ) -> ExecutableModelPlan {
        use mantra_model::MixtureClass;
        let mut package = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package;
        package.scientific_model.population_mixture = Some(PopulationMixture {
            id: SemanticId("COHORT".into()),
            classes: vec![
                MixtureClass {
                    id: SemanticId("SLOW".into()),
                    random_effect_covariance_overrides: std::collections::BTreeMap::new(),
                    random_effect_covariance_cholesky_overrides: Default::default(),
                },
                MixtureClass {
                    id: SemanticId("FAST".into()),
                    random_effect_covariance_overrides: if fast_omega_override {
                        std::collections::BTreeMap::from([(
                            SemanticId("IIV".into()),
                            vec![
                                vec![0.25, 0.02, 0.0],
                                vec![0.02, 0.20, 0.0],
                                vec![0.0, 0.0, 0.30],
                            ],
                        )])
                    } else {
                        std::collections::BTreeMap::new()
                    },
                    random_effect_covariance_cholesky_overrides: Default::default(),
                },
            ],
            weights,
        });
        package.scientific_model.individual_parameters[0].expression = Expression::Multiply {
            args: vec![
                Expression::MixtureCondition {
                    target: Box::new(MixtureConditionTarget {
                        mixture: SemanticId("COHORT".into()),
                        equal_to: Some(SemanticId("SLOW".into())),
                        not_equal_to: None,
                    }),
                    then: Box::new(Expression::Constant { value: 2.0 }),
                    otherwise: Box::new(Expression::Constant { value: 8.0 }),
                },
                Expression::Exp {
                    arg: Box::new(Expression::RandomEffect {
                        id: SemanticId("ETA_CL".into()),
                    }),
                },
            ],
        };
        package.compile().expect("mixture fixture compiles")
    }

    fn mixture_population() -> SegmentedPopulation {
        let mut records = vec![EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time: 0.0,
            order: Some(0),
            source_row: 0,
            event: EventKind::ExtravascularDose { amount: 100.0 },
        }];
        for (i, (time, value)) in [
            (0.5, 3.0_f64),
            (1.0, 4.2),
            (2.0, 3.6),
            (4.0, 1.9),
            (8.0, 0.5),
        ]
        .into_iter()
        .enumerate()
        {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time,
                order: None,
                source_row: i + 1,
                event: EventKind::Observation { value },
            });
        }
        records.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s2".into()),
            time: 0.0,
            order: Some(0),
            source_row: 0,
            event: EventKind::ExtravascularDose { amount: 150.0 },
        });
        for (i, (time, value)) in [
            (0.5, 4.0_f64),
            (1.5, 5.5),
            (3.0, 4.0),
            (6.0, 1.6),
            (10.0, 0.4),
        ]
        .into_iter()
        .enumerate()
        {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s2".into()),
                time,
                order: None,
                source_row: i + 1,
                event: EventKind::Observation { value },
            });
        }
        compile_events(&records).unwrap()
    }

    /// Construction sanity + a Hessian must be symmetric, an independent-of-any-oracle property:
    /// the Louis'-identity rank-K correction is a sum of `probability * outer_product`, and each
    /// per-class `H_ik . v` is itself symmetric, so the combination must be too — a real bug in the
    /// combination (e.g. the wrong sign, or a transposed cross term) would very likely break this.
    /// The stronger cross-check against the dense `FullImplicitClosure` closure's own Hessian lives
    /// in `mantra-fit`'s `rtr.rs`, alongside `matrix_free_hessian_action_matches_dense_hessian_action`
    /// (both backends' dense RTR-order assembly, including the weight-block splice, already lives
    /// there — duplicating it here would just be a second copy of the same permutation logic).
    #[test]
    fn population_mixture_hessian_vector_operator_is_symmetric_fixed_weights() {
        let model = mixture_fixture(MixtureWeights::Fixed {
            values: vec![0.5, 0.5],
        });
        let population = mixture_population();
        let policy = RuntimePolicy::default();
        let operator =
            PopulationMixtureLaplaceHessianVectorOperator::new(&model, &population, &policy)
                .unwrap();
        assert!(operator.unconverged_subjects().is_empty());

        let dense = operator.to_explicit_matrix().unwrap();
        let n = dense.len();
        assert_eq!(n, operator.dimension());
        for i in 0..n {
            for j in 0..n {
                assert!(
                    (dense[i][j] - dense[j][i]).abs() < 1e-6 * dense[i][j].abs().max(1.0),
                    "not symmetric at [{i}][{j}]: {} vs {}",
                    dense[i][j],
                    dense[j][i]
                );
            }
        }
    }

    #[test]
    fn population_mixture_hessian_vector_operator_is_symmetric_fit_weights() {
        let model = mixture_fixture(MixtureWeights::Fit {
            initial: vec![0.35, 0.65],
        });
        let population = mixture_population();
        let policy = RuntimePolicy::default();
        let operator =
            PopulationMixtureLaplaceHessianVectorOperator::new(&model, &population, &policy)
                .unwrap();
        assert!(operator.unconverged_subjects().is_empty());
        assert_eq!(operator.weight_free_dim, 1);

        let dense = operator.to_explicit_matrix().unwrap();
        let n = dense.len();
        assert_eq!(n, operator.dimension());
        for i in 0..n {
            for j in 0..n {
                assert!(
                    (dense[i][j] - dense[j][i]).abs() < 1e-6 * dense[i][j].abs().max(1.0),
                    "not symmetric at [{i}][{j}]: {} vs {}",
                    dense[i][j],
                    dense[j][i]
                );
            }
        }
    }
    /// Issue #260: with an Omega override on one class, the matrix-free operator must equal the
    /// dense class-marginalized Hessian (both mask the overridden class's base-Omega coordinates),
    /// in both weight modes. The operator's RTR order is `[fixed; omega; residual; weights]`, the
    /// dense closure's `[fixed; residual; omega]`.
    #[test]
    fn population_mixture_hessian_vector_operator_matches_dense_closure_with_omega_override() {
        let population = mixture_population();
        let policy = RuntimePolicy::default();
        for weights in [
            MixtureWeights::Fixed {
                values: vec![0.5, 0.5],
            },
            MixtureWeights::Fit {
                initial: vec![0.35, 0.65],
            },
        ] {
            let fit = matches!(weights, MixtureWeights::Fit { .. });
            let model = mixture_fixture_with_override(weights, true);
            let operator =
                PopulationMixtureLaplaceHessianVectorOperator::new(&model, &population, &policy)
                    .unwrap();
            let matrix_free = operator.to_explicit_matrix().unwrap();
            let closure =
                crate::population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
                    &model,
                    &population,
                    &policy,
                    None,
                )
                .unwrap();
            let dense = &closure.hessian.information.values;
            let theta_dim = dense.len();
            let (p, r) = (operator.p, operator.r);
            // RTR index -> closure index, as in `to_closure_index`.
            let to_closure = |i: usize| operator.to_closure_index(i);
            let mut worst = 0.0_f64;
            for i in 0..theta_dim {
                for j in 0..theta_dim {
                    let reference = dense[to_closure(i)][to_closure(j)];
                    worst = worst.max((matrix_free[i][j] - reference).abs());
                    assert!(
                        (matrix_free[i][j] - reference).abs() < 1e-6 * reference.abs().max(1.0),
                        "fit={fit} theta[{i}][{j}] (p={p}, r={r}): operator {} vs dense {reference}",
                        matrix_free[i][j]
                    );
                }
            }
            if fit {
                let weight = closure.weight.as_ref().expect("Fit has a weight block");
                for j in 0..theta_dim {
                    let reference = weight.theta_cross[0][to_closure(j)];
                    assert!(
                        (matrix_free[theta_dim][j] - reference).abs()
                            < 1e-6 * reference.abs().max(1.0),
                        "fit weight cross [{j}]: operator {} vs dense {reference}",
                        matrix_free[theta_dim][j]
                    );
                }
            }
            assert!(worst.is_finite());
        }
    }
}
