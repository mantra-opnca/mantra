//! Class-marginalized population Laplace NLL gradient/Hessian for a `population_mixture`-bearing
//! plan (issue #175).
//!
//! Each mixture class, once bound via `mantra_engine::bind_mixture_class`, is an ordinary
//! non-mixture plan (only `resolved_mixture_class`/that class's own `random_effect_covariance_overrides`
//! differ), so its own Laplace NLL gradient/Hessian w.r.t. shared `theta = [fixed_log; residual_log;
//! omega_log_cholesky]` is already exactly produced by
//! [`subject_laplace_implicit_function_theorem_closure_with_precomputed_cached`] — no new structural
//! derivative code is needed here, only a closed-form combination across the K already-
//! differentiated per-class closures (the standard finite-mixture score/Hessian identity, the same
//! algebra behind Louis' identity for EM). Per subject `i`, with `nll_ik(theta)` the class-`k`
//! Laplace NLL, `g_ik`/`H_ik` its gradient/Hessian, `w_k` the (currently always `Fixed`) class
//! weight, and posterior `P_ik = w_k * exp(-nll_ik) / S_i` (`S_i = sum_k w_k * exp(-nll_ik)`,
//! matching `mantra_engine::evaluate_subject_seeded_mixture`'s own posterior exactly):
//!
//! - gradient: `sum_k P_ik * g_ik` (a posterior-weighted average of per-class gradients).
//! - Hessian: `sum_k P_ik * H_ik - sum_k P_ik * (g_ik - g_bar)(g_ik - g_bar)^T`, `g_bar = sum_k
//!   P_ik * g_ik` — expected per-class curvature *minus* the between-class score covariance
//!   (Louis' missing-information identity: observed information = expected-complete information
//!   minus missing information; the minus sign carries through unchanged working in NLL rather
//!   than log-likelihood, since both the complete-data Hessian and the covariance term keep the
//!   same overall sign under negation). Derived directly from `d/d(theta_b)[sum_k P_ik * g_ik]`
//!   via the quotient rule on `P_ik = w_k*exp(-nll_ik)/S_i` and FD-validated in this module's own
//!   tests — an earlier version of this module had the sign backwards (`+` instead of `-`), which
//!   passed a sparse gradient-only check but failed the Hessian FD oracle at every theta
//!   coordinate whose random effect's typical value actually differs by class.
//!
//! `MixtureWeights::Fit` is not supported yet — that needs the probability-simplex chart wired
//! into `mantra-fit`'s `JointCoordinates` (issue #175's own follow-up) — every class weight here
//! is read from `mixture.weights.values()` as a fixed constant, never differentiated.
//!
//! Each class's per-subject conditional-mode search is run twice: once via
//! `evaluate_subject_detailed_seeded` to get `nll_ik` (needed for the posterior weight, which the
//! gradient/Hessian closure below does not itself return), and once — warm-started from the first
//! call's `eta_hat`, so it converges immediately — via the exact closure to get `g_ik`/`H_ik`.
//! Like `evaluate_subject_seeded_mixture`, this has no partial-subject-failure capture support
//! (`RuntimePolicy.capture_subject_failures` is not consulted): any class evaluation failure for
//! any subject fails the whole population closure.

use rayon::prelude::*;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::{bind_mixture_class, evaluate_subject_detailed_seeded, SubjectModeCache};
use mantra_model::{ExecutableModelPlan, MixtureWeights, PopulationMixture, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};

use crate::population_conditional_nll_closure::{
    subject_laplace_implicit_function_theorem_closure_with_precomputed_cached,
    theta_parameter_names, OmegaPrecomputedDerivatives, PopulationGradientDecomposition,
    PopulationGradientKind, PopulationGradientVector, SubjectGradientContribution,
};
use crate::{
    add_matrix, factorization_status, observation_model_label, subject_only_record_contributions,
    zero_matrix, InformationDecomposition, InformationKind, InformationMatrix,
    SubjectInformationContribution,
};

fn logsumexp(terms: &[f64]) -> f64 {
    let max = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return max;
    }
    max + terms
        .iter()
        .map(|term| (term - max).exp())
        .sum::<f64>()
        .ln()
}

struct SubjectMixtureClosure {
    gradient: Vec<f64>,
    hessian: Vec<Vec<f64>>,
    converged: bool,
    damping: f64,
}

/// Combines every class's own exact `theta`-gradient/Hessian for one subject via the
/// posterior-weighted finite-mixture identity (this module's own doc comment).
fn subject_mixture_closure(
    model: &ExecutableModelPlan,
    mixture: &PopulationMixture,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    theta_dim: usize,
) -> Result<SubjectMixtureClosure> {
    let weights = mixture.weights.values();
    let mut nll = Vec::with_capacity(mixture.classes.len());
    let mut gradients: Vec<Vec<f64>> = Vec::with_capacity(mixture.classes.len());
    let mut hessians: Vec<Vec<Vec<f64>>> = Vec::with_capacity(mixture.classes.len());
    let mut converged = true;
    let mut damping = 0.0_f64;

    for class in &mixture.classes {
        let class_model = bind_mixture_class(model, class)?;
        let evaluation = evaluate_subject_detailed_seeded(&class_model, subject, policy, None)
            .map_err(|failure| {
                MantraError::Numerical(format!(
                    "subject {} failed evaluating mixture class {} during {:?}: {}",
                    failure.subject.0, class.id.0, failure.stage, failure.message
                ))
            })?;
        let mut warm_start = SubjectModeCache::new();
        warm_start.record(subject.subject.clone(), evaluation.eta.clone());
        let class_precomputed = OmegaPrecomputedDerivatives::for_omega(&class_model)?;
        let closure = subject_laplace_implicit_function_theorem_closure_with_precomputed_cached(
            &class_model,
            subject,
            policy,
            &class_precomputed,
            Some(&warm_start),
        )?;
        if closure.gradient.len() != theta_dim {
            return Err(MantraError::Numerical(format!(
                "mixture class {} produced a theta gradient of dimension {}, expected {theta_dim}",
                class.id.0,
                closure.gradient.len()
            )));
        }
        converged = converged && evaluation.converged && closure.converged;
        damping = damping.max(closure.eta_hessian_damping);
        nll.push(evaluation.laplace_nll);
        gradients.push(closure.gradient);
        hessians.push(closure.hessian);
    }

    let ln_terms: Vec<f64> = weights
        .iter()
        .zip(&nll)
        .map(|(weight, subject_nll)| weight.ln() - subject_nll)
        .collect();
    let log_marginal = logsumexp(&ln_terms);
    let posterior: Vec<f64> = ln_terms
        .iter()
        .map(|term| (term - log_marginal).exp())
        .collect();

    let mut g_bar = vec![0.0; theta_dim];
    for (probability, gradient) in posterior.iter().zip(&gradients) {
        for (total, value) in g_bar.iter_mut().zip(gradient) {
            *total += probability * value;
        }
    }

    let mut hessian = zero_matrix(theta_dim);
    for ((probability, class_hessian), class_gradient) in
        posterior.iter().zip(&hessians).zip(&gradients)
    {
        for a in 0..theta_dim {
            let da = class_gradient[a] - g_bar[a];
            for b in 0..theta_dim {
                let db = class_gradient[b] - g_bar[b];
                hessian[a][b] += probability * (class_hessian[a][b] - da * db);
            }
        }
    }

    Ok(SubjectMixtureClosure {
        gradient: g_bar,
        hessian,
        converged,
        damping,
    })
}

/// Exact population-level gradient and curvature of the class-marginalized `laplace_nll`
/// objective for a `population_mixture`-bearing plan, summed additively across subjects — the
/// mixture analogue of `population_laplace_nll_implicit_function_theorem_closure_cached_with_unconverged`.
/// Returns an error if `model.population_mixture` is `None`, or if its weights are
/// `MixtureWeights::Fit` (not supported yet; see this module's doc comment).
pub fn population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<(
    PopulationGradientDecomposition,
    InformationDecomposition,
    Vec<SubjectId>,
    Vec<SubjectId>,
)> {
    let mixture = model.population_mixture.as_ref().ok_or_else(|| {
        MantraError::Unsupported(
            "population_mixture_laplace_nll_implicit_function_theorem_closure_cached needs a \
population_mixture-bearing plan"
                .into(),
        )
    })?;
    if matches!(mixture.weights, MixtureWeights::Fit { .. }) {
        return Err(MantraError::Unsupported(
            "fitting a population_mixture model with MixtureWeights::Fit is not supported yet \
(issue #175): only Fixed weights (including gauss_hermite_cohort's own quadrature weights) can be \
fit today — the probability-simplex chart is not yet wired into JointCoordinates"
                .into(),
        ));
    }

    let names = theta_parameter_names(model);
    let theta_dim = names.len();

    let evaluate_all = || -> Result<Vec<(SubjectId, SubjectMixtureClosure)>> {
        population
            .subjects
            .par_iter()
            .map(|subject| {
                let closure = subject_mixture_closure(model, mixture, subject, policy, theta_dim)?;
                Ok((subject.subject.clone(), closure))
            })
            .collect()
    };
    let results = if let Some(threads) = policy.num_threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|error| {
                MantraError::Numerical(format!("failed to initialize thread pool: {error}"))
            })?;
        pool.install(evaluate_all)?
    } else {
        evaluate_all()?
    };

    let mut gradient_values = vec![0.0; theta_dim];
    let mut hessian_values = zero_matrix(theta_dim);
    let mut gradient_subjects = Vec::with_capacity(results.len());
    let mut hessian_subjects = Vec::with_capacity(results.len());
    let mut record_contributions = Vec::with_capacity(population.total_records);
    let mut unconverged_subjects = Vec::new();
    let mut damped_subjects = Vec::new();

    for (subject_events, (subject_id, closure)) in population.subjects.iter().zip(&results) {
        debug_assert_eq!(&subject_events.subject, subject_id);
        for (total, value) in gradient_values.iter_mut().zip(&closure.gradient) {
            *total += value;
        }
        add_matrix(&mut hessian_values, &closure.hessian);
        gradient_subjects.push(SubjectGradientContribution {
            subject: subject_id.clone(),
            values: closure.gradient.clone(),
        });
        hessian_subjects.push(SubjectInformationContribution {
            subject: subject_id.clone(),
            values: closure.hessian.clone(),
            damping: closure.damping,
        });
        if !closure.converged {
            unconverged_subjects.push(subject_id.clone());
        }
        if closure.damping > 0.0 {
            damped_subjects.push(subject_id.clone());
        }
        record_contributions.extend(subject_only_record_contributions(
            subject_events,
            theta_dim,
            "class-marginalized implicit-function-theorem closure stops at subject granularity; \
record-level attribution is not defined for a profiled, class-marginalized objective's \
gradient/Hessian",
        ));
    }

    let random_effect_treatment = "each class's own conditional mode differentiated exactly via \
the implicit function theorem, identically to a non-mixture plan; the discrete class assignment \
is marginalized via the posterior-weighted finite-mixture score/Hessian identity (not a \
continuous random effect, and not treated as one)"
        .to_string();
    let chart =
        "log-positive (fixed effects, residual parameters); log-cholesky (Omega)".to_string();
    let censoring_treatment = "BLQ/M3 likelihood contribution included via the declared \
conditional likelihood, per class; not separately decomposed by record for this operator"
        .to_string();
    let missing_treatment =
        "excluded from the likelihood; not separately decomposed by record for this operator"
            .to_string();

    let gradient = PopulationGradientDecomposition {
        gradient: PopulationGradientVector {
            kind: PopulationGradientKind::PopulationMixtureLaplaceNllGradient,
            parameters: names.clone(),
            chart: chart.clone(),
            expectation:
                "none - exact total derivative of the class-marginalized (population_mixture) \
Laplace NLL objective at the realized data and current theta"
                    .into(),
            random_effect_treatment: random_effect_treatment.clone(),
            observation_model: observation_model_label(model),
            censoring_treatment: censoring_treatment.clone(),
            missing_treatment: missing_treatment.clone(),
            values: gradient_values,
        },
        subjects: gradient_subjects,
    };
    let regularization = hessian_subjects
        .iter()
        .map(|s| s.damping)
        .fold(0.0_f64, f64::max);
    let hessian = InformationDecomposition {
        information: InformationMatrix {
            kind: InformationKind::PopulationMixtureLaplaceNllObservedHessian,
            parameters: names,
            chart,
            expectation: "none - exact total derivative (observed curvature) of the \
class-marginalized (population_mixture) Laplace NLL objective at the realized data and current \
theta"
                .into(),
            random_effect_treatment,
            observation_model: observation_model_label(model),
            censoring_treatment,
            missing_treatment,
            regularization,
            factorization_status: factorization_status(&hessian_values),
            values: hessian_values,
        },
        subjects: hessian_subjects,
        records: record_contributions,
        failed_subjects: Vec::new(),
    };
    Ok((gradient, hessian, unconverged_subjects, damped_subjects))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_events, EventKind, EventRecord};
    use mantra_engine::evaluate_subject_seeded;
    use mantra_manifolds::SpdPoint;
    use mantra_model::{load_model_package, Expression, MixtureConditionTarget};
    use mantra_types::SemanticId;

    /// The standard oral one-compartment fixture, with `CL_i` rewritten to a `mixture_condition`
    /// picking a very different clearance per class, and a 2-class `population_mixture` declared
    /// — mirrors `mantra_engine`'s own `mixture_fixture()` test helper (issue #175).
    fn mixture_fixture() -> ExecutableModelPlan {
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
                },
                MixtureClass {
                    id: SemanticId("FAST".into()),
                    random_effect_covariance_overrides: std::collections::BTreeMap::new(),
                },
            ],
            weights: MixtureWeights::Fixed {
                values: vec![0.5, 0.5],
            },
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

    /// Two richly observed subjects (enough timepoints to identify all three random effects, so
    /// each class's conditional-mode search has one well-conditioned mode rather than a nearly
    /// flat/degenerate landscape that a warm-started re-solve could wander away from) with
    /// different dose/observation patterns, so the population gradient/Hessian isn't just one
    /// subject's contribution doubled — a real test of the additive aggregation.
    fn mixture_population() -> SegmentedPopulation {
        let mut records = vec![EventRecord {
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
                endpoint: None,
                subject: SubjectId("s1".into()),
                time,
                order: None,
                source_row: i + 1,
                event: EventKind::Observation { value },
            });
        }
        records.push(EventRecord {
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

    /// Rebuilds `model` at `theta = [fixed_log; residual_log; omega_log_cholesky]` — mirrors
    /// `crate::tests::apply_theta`, duplicated here since it's test-only and this module has no
    /// held-parameter/replica cases to share the more general machinery for.
    fn apply_theta(model: &ExecutableModelPlan, theta: &[f64]) -> ExecutableModelPlan {
        let p = model.fixed_parameter_ids.len();
        let r = model.residual_parameter_ids().len();
        let free_dim = model.omega_free_dimension();
        let (fixed_log, rest) = theta.split_at(p);
        let (residual_log, omega_coordinates) = rest.split_at(r);
        let updated = model
            .with_fixed_log_coordinates(fixed_log)
            .unwrap()
            .with_residual_log_coordinates(residual_log)
            .unwrap();
        let free_omega = SpdPoint::from_coordinates(free_dim, omega_coordinates)
            .unwrap()
            .matrix;
        let omega = model.expand_omega_like(&free_omega);
        updated.with_omega(&omega).unwrap()
    }

    fn theta_coordinates(model: &ExecutableModelPlan) -> Vec<f64> {
        let mut theta = model.fixed_log_coordinates();
        theta.extend(model.residual_log_coordinates());
        theta.extend(
            SpdPoint::new(model.free_omega_matrix())
                .unwrap()
                .coordinates()
                .unwrap(),
        );
        theta
    }

    /// Independent oracle: the TRUE class-marginalized population objective, read straight from
    /// `evaluate_subject_seeded` (which dispatches to `evaluate_subject_seeded_mixture` and never
    /// touches this module's own closed-form combination) at every perturbed theta.
    fn population_marginal_laplace_nll(
        model: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        policy: &RuntimePolicy,
    ) -> f64 {
        population
            .subjects
            .iter()
            .map(|subject| {
                evaluate_subject_seeded(model, subject, policy, None)
                    .unwrap()
                    .laplace_nll
            })
            .sum()
    }

    #[test]
    fn population_mixture_gradient_matches_finite_difference_oracle() {
        let model = mixture_fixture();
        let population = mixture_population();
        let policy = RuntimePolicy::default();
        let (gradient, _hessian, unconverged, _damped) =
            population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
                &model,
                &population,
                &policy,
            )
            .unwrap();
        assert!(
            unconverged.is_empty(),
            "unconverged subjects: {unconverged:?}"
        );

        let theta0 = theta_coordinates(&model);
        let objective = |plan: &ExecutableModelPlan| {
            population_marginal_laplace_nll(plan, &population, &policy)
        };

        let h = 1e-4;
        for c in 0..theta0.len() {
            let mut plus = theta0.clone();
            let mut minus = theta0.clone();
            plus[c] += h;
            minus[c] -= h;
            let fd = (objective(&apply_theta(&model, &plus))
                - objective(&apply_theta(&model, &minus)))
                / (2.0 * h);
            let analytic = gradient.gradient.values[c];
            assert!(
                (analytic - fd).abs() < 1e-2 * fd.abs().max(1.0),
                "c={c}: analytic={analytic}, fd={fd}"
            );
        }
    }

    #[test]
    fn population_mixture_hessian_matches_finite_difference_oracle() {
        let model = mixture_fixture();
        let population = mixture_population();
        let policy = RuntimePolicy::default();
        let (_gradient, hessian, unconverged, _damped) =
            population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
                &model,
                &population,
                &policy,
            )
            .unwrap();
        assert!(
            unconverged.is_empty(),
            "unconverged subjects: {unconverged:?}"
        );

        let theta0 = theta_coordinates(&model);
        let objective = |plan: &ExecutableModelPlan| {
            population_marginal_laplace_nll(plan, &population, &policy)
        };
        let center = objective(&model);

        let h = 1e-3;
        for c in 0..theta0.len() {
            let mut plus = theta0.clone();
            let mut minus = theta0.clone();
            plus[c] += h;
            minus[c] -= h;
            let fd = (objective(&apply_theta(&model, &plus)) - 2.0 * center
                + objective(&apply_theta(&model, &minus)))
                / (h * h);
            let analytic = hessian.information.values[c][c];
            assert!(
                (analytic - fd).abs() < 3e-1 * fd.abs().max(1.0),
                "diag c={c}: analytic={analytic}, fd={fd}"
            );
        }

        // A representative mixed partial (fixed effect vs. Omega) via a mixed central-difference
        // stencil.
        let p = model.fixed_parameter_ids.len();
        let r = model.residual_parameter_ids().len();
        let (a, b) = (0usize, p + r);
        let h2 = 2e-3;
        let mixed = {
            let mut pp = theta0.clone();
            let mut pm = theta0.clone();
            let mut mp = theta0.clone();
            let mut mm = theta0.clone();
            pp[a] += h2;
            pp[b] += h2;
            pm[a] += h2;
            pm[b] -= h2;
            mp[a] -= h2;
            mp[b] += h2;
            mm[a] -= h2;
            mm[b] -= h2;
            (objective(&apply_theta(&model, &pp))
                - objective(&apply_theta(&model, &pm))
                - objective(&apply_theta(&model, &mp))
                + objective(&apply_theta(&model, &mm)))
                / (4.0 * h2 * h2)
        };
        assert!(
            (hessian.information.values[a][b] - mixed).abs() < 3e-1 * mixed.abs().max(1.0),
            "mixed ({a},{b}): analytic={}, fd={mixed}",
            hessian.information.values[a][b]
        );

        let n = theta0.len();
        for i in 0..n {
            for j in 0..n {
                assert!(
                    (hessian.information.values[i][j] - hessian.information.values[j][i]).abs()
                        < 1e-8,
                    "hessian not symmetric at [{i}][{j}]"
                );
            }
        }
    }

    #[test]
    fn population_mixture_rejects_fit_weights() {
        let mut model = mixture_fixture();
        let mixture = model.population_mixture.as_mut().unwrap();
        mixture.weights = MixtureWeights::Fit {
            initial: vec![0.5, 0.5],
        };
        let population = mixture_population();
        let policy = RuntimePolicy::default();
        match population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &model,
            &population,
            &policy,
        ) {
            Err(MantraError::Unsupported(message)) => {
                assert!(message.contains("issue #175"), "{message}")
            }
            other => panic!("expected an explicit rejection, got {other:?}"),
        }
    }

    #[test]
    fn population_mixture_rejects_a_non_mixture_plan() {
        let model = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let population = mixture_population();
        let policy = RuntimePolicy::default();
        match population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &model,
            &population,
            &policy,
        ) {
            Err(MantraError::Unsupported(_)) => {}
            other => panic!("expected an explicit rejection, got {other:?}"),
        }
    }
}
