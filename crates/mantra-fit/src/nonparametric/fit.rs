//! The NPAG stage (issue #304, `docs/nonparametric.md`): nonparametric maximum likelihood of the
//! random effects' mixing distribution on a support in a declared box, by the adaptive grid
//! ([`super::grid`]) at fixed shared parameters, alternating with an exact EM step for the shared
//! parameters at fixed support.
//!
//! **The shared parameters** are the residual parameters and every free fixed effect no random
//! effect is mu-referenced to. Each round runs the adaptive search at their values, from the last
//! round's support (the first from a scrambled Sobol' grid), then one conditional maximization of
//! the shared surrogate over the support points weighted by each subject's posterior weights
//! (`expectation_maximization::surrogate`, unchanged; exact zeros dropped), which cannot lower the
//! log-likelihood at that support and those weights. A fixed effect a random effect is
//! mu-referenced to is confounded with the support's location and is held at its package value as
//! the support's reference. The rounds stop when a step gains less than the tolerance, and the last
//! search ran at its values, so the reported support is the grid's maximum for the reported shared
//! parameters.
//!
//! Omega is never read. On a plan with occasion effects ([`super::occasions`], issue #494) each
//! subject's term is integrated over them under their own `N(0, Pi)`, and `Pi` is one more shared
//! parameter.
//!
//! Every evaluation is a value-only observation term per subject and support
//! point on the subject axis, and every sum over subjects goes through `Accumulator`, so the result
//! is the same bits at any thread count.

use mantra_data::SegmentedPopulation;
use mantra_engine::occasion_integral::NestedGrid;
use mantra_engine::support_likelihood::{
    sobol_grid, support_log_likelihoods, support_log_likelihoods_over, SupportLikelihoods,
};
use mantra_exec::reduce::Accumulator;
use mantra_model::parameter_relations::RelationTarget;
use mantra_model::{ExecutableModelPlan, RuntimePolicy, SemanticId};
use mantra_types::{math, MantraError, ReductionOrder, Result};

use super::grid::{adaptive_grid, GridOutcome};
use super::interior_point::{directional_derivative_at, scale_rows, solve_fixed_grid};
use super::occasions::OccasionForm;
use super::policy::{
    BootstrapMode, SupportDistributionPolicy, DEFAULT_OCCASION_NODES_PER_EFFECT,
    DISCRETE_MIXING_OBJECTIVE,
};
use super::result::{
    BootstrapReplicate, BootstrapReport, GridCertificate, OffGridProbes, SharedRound, SharedStop,
    SubjectPosterior, SupportDistributionResult, SupportMoments, WeightedSupportPoint,
    SUPPORT_DISTRIBUTION_SCHEMA,
};
use crate::expectation_maximization::surrogate::{conditional_maximization, SurrogatePoint};
use crate::expectation_maximization::{refuse_unsupported_for, Consumer};
use crate::held_zero_form::HeldAtZero;
use crate::FitConfig;

const ENTRY_POINT: &str = "fit_support_distribution";
const NAME: &str = crate::OptimizerKind::Npag.name();

/// Estimates the mixing distribution of `initial`'s random effects on `population` by
/// `config.support_distribution`'s rules.
pub fn fit_support_distribution(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<SupportDistributionResult> {
    crate::model_events_support::check_model_events_fit_on(
        crate::OptimizerKind::Npag,
        initial,
        config,
        ENTRY_POINT,
    )?;
    // Issue #494: a plan with effects held at zero runs without them.
    let bound = crate::dispatch::bind_for_fit(initial, population)?;
    if let Some(held) = HeldAtZero::of_stage(&bound, config, NAME)? {
        let result = fit_support_distribution(held.plan(), population, policy, &held.config)?;
        return held.support_distribution(result);
    }
    if !bound.group_chain.is_empty() {
        return Err(MantraError::Unsupported(format!(
            "{NAME}: {WHY_NOT_GROUPS}"
        )));
    }
    // Issue #494: a plan with occasion effects runs in its single-level form.
    let nodes = config
        .support_distribution
        .as_ref()
        .map_or(DEFAULT_OCCASION_NODES_PER_EFFECT, |rules| {
            rules.occasion_nodes_per_effect
        });
    if let Some(form) = OccasionForm::of(&bound, population, policy, nodes, NAME)? {
        let subjects = &form.replicas.population.subjects;
        return mantra_engine::prepared::region(subjects, policy.num_threads, || {
            let (plan, population) = (&form.replicas.plan, &form.replicas.population);
            fit_in_region(plan, population, policy, config, Some(&form))
        })?;
    }
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        fit_in_region(initial, population, policy, config, None)
    })?
}

/// Why a discrete mixing distribution of subjects has no estimate on a group-level plan.
pub(crate) const WHY_NOT_GROUPS: &str =
    "a group-level effect ties a group's subjects together, so the likelihood is the logarithm of an \
     integral, over that effect, of a product of the subjects' mixtures. It is not concave in the \
     support's weights, so neither the interior point's optimum nor the fixed-grid certificate \
     exists; and groups of different sizes share no one support to mix over instead";

/// Refuses every plan the stage is not defined for, by name.
fn refuse(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> Result<()> {
    if plan.frem().is_some() {
        return Err(MantraError::Unsupported(format!(
            "{NAME}: a FREM model takes the covariates and the effects as jointly normal and reads \
             each covariate effect off their covariance, and a discrete distribution of the effects \
             has no such joint law. Read the covariates in the individual parameters instead, or fit \
             this model with `rtr`"
        )));
    }
    if plan.population_mixture.is_some() {
        return Err(MantraError::Unsupported(format!(
            "{NAME}: a population mixture's classes are a second discrete mixing distribution over \
             the one the stage estimates, and the likelihood does not tell the two apart: the \
             support itself shows a subpopulation as points of its own. Remove the mixture, or fit \
             it with `rtr`"
        )));
    }
    refuse_unsupported_for(plan, population, NAME, Consumer::Nonparametric)?;
    if let Some(relation) = plan
        .parameter_relations
        .iter()
        .find(|relation| matches!(relation.target, RelationTarget::Effects { .. }))
    {
        return Err(MantraError::Unsupported(format!(
            "{NAME}: Omega relation {} (issue #98) relates covariance cells, and a discrete \
             mixing distribution has none",
            relation.id.0
        )));
    }
    if plan.eta_dimension() == 0 {
        return Err(MantraError::Unsupported(format!(
            "{NAME}: the plan has no random effect, so there is no mixing distribution to estimate"
        )));
    }
    Ok(())
}

/// The free fixed effects held as the support's reference (each a random effect's
/// mu-reference), with their values.
fn held_as_reference(plan: &ExecutableModelPlan) -> Vec<(SemanticId, f64)> {
    let free = plan.free_fixed_parameter_ids();
    let values = plan.free_fixed_coordinates();
    free.iter()
        .zip(values)
        .filter(|(id, _)| plan.mu_reference.of_population(id).is_some())
        .map(|(id, value)| ((*id).clone(), value))
        .collect()
}

/// What a support point's likelihoods are read from: the subjects, and the grid over the occasion
/// effects of a plan that has some.
#[derive(Clone, Copy)]
struct Records<'a> {
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    occasions: Option<&'a NestedGrid>,
}

impl Records<'_> {
    fn evaluate(
        &self,
        plan: &ExecutableModelPlan,
        points: &[Vec<f64>],
    ) -> Result<SupportLikelihoods> {
        let (population, policy) = (self.population, self.policy);
        match self.occasions {
            None => support_log_likelihoods(plan, population, points, policy.generic_ode_solver),
            Some(grid) => support_log_likelihoods_over(plan, population, points, grid, policy),
        }
    }
}

/// Each subject's `ln sum_k p_k Psi_ik` from `ln Psi` and weights, by its own largest term.
fn subject_log_likelihoods(log_psi: &[Vec<f64>], weights: &[f64]) -> Vec<f64> {
    log_psi
        .iter()
        .map(|row| {
            let top = row
                .iter()
                .zip(weights)
                .filter(|(_, w)| **w > 0.0)
                .map(|(l, _)| *l)
                .fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = row
                .iter()
                .zip(weights)
                .map(|(l, w)| w * math::exp(l - top))
                .sum();
            top + math::ln(sum)
        })
        .collect()
}

fn total(values: &[f64], order: ReductionOrder) -> f64 {
    let mut sum = Accumulator::scalar(order);
    for v in values {
        sum.add(v);
    }
    sum.finish()
}

/// Each subject's posterior weights over the support, by column.
fn posterior_weights(log_psi: &[Vec<f64>], weights: &[f64], densities: &[f64]) -> Vec<Vec<f64>> {
    log_psi
        .iter()
        .zip(densities)
        .map(|(row, d)| {
            row.iter()
                .zip(weights)
                .map(|(l, w)| if *w > 0.0 { w * math::exp(l - d) } else { 0.0 })
                .collect()
        })
        .collect()
}

fn subject_names(population: &SegmentedPopulation) -> Vec<String> {
    population
        .subjects
        .iter()
        .map(|s| s.subject.0.clone())
        .collect()
}

#[allow(clippy::too_many_lines)]
fn fit_in_region(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    form: Option<&OccasionForm>,
) -> Result<SupportDistributionResult> {
    crate::first_order::validate_population_objective(crate::OptimizerKind::Npag, config)?;
    policy.generic_ode_solver.tolerances.validate()?;
    if config.population_prior.is_some() {
        return Err(MantraError::Unsupported(format!(
            "{NAME}: a population prior is not read by nonparametric maximum likelihood (issue \
             #304): the support distribution has no parameters for it to describe"
        )));
    }
    let Some(rules) = config.support_distribution.clone() else {
        return Err(MantraError::Unsupported(format!(
            "{NAME} needs a declared support request: at least the box of random-effect \
             coordinates the support lives in (`mantra fit --support-request`, \
             FitConfig::support_distribution; docs/nonparametric.md)"
        )));
    };
    let bound = crate::dispatch::bind_for_fit(initial, population)?;
    let start = bound.as_ref();
    crate::catalog::validate_plan_structure(start, ENTRY_POINT)?;
    refuse(start, population)?;
    let dimension = form.map_or(start.eta_dimension(), |form| form.effects);
    rules.validate(dimension, population.subjects.len())?;
    let grid = form.map(|form| form.grid(policy, 0)).transpose()?;
    let records = Records {
        population,
        policy,
        occasions: grid.as_ref(),
    };
    let order = policy.execution.reduction();
    let names = subject_names(population);
    let held = match form {
        Some(form) => form.held_as_reference()?,
        None => held_as_reference(start),
    };
    let shared_ids: Vec<String> =
        crate::expectation_maximization::surrogate::coordinates_after(start, &held)
            .iter()
            .map(|c| c.id.0.clone())
            .collect();
    let mut plan = start.clone();
    let mut support: Vec<Vec<f64>> = sobol_grid(&rules.region, rules.initial_points, rules.seed)?;
    let mut rounds = Vec::new();
    let mut evaluated = 0;
    let mut failed_points = Vec::new();
    let covariance_moves = rules.shared.update && form.is_some();
    let moving = rules.shared.update && (!shared_ids.is_empty() || form.is_some());
    let search = |plan: &ExecutableModelPlan, from: Vec<Vec<f64>>| -> Result<GridOutcome> {
        let evaluator = |points: &[Vec<f64>]| records.evaluate(plan, points);
        adaptive_grid(
            from,
            &rules.region,
            &names,
            &rules.grid,
            &rules.interior_point,
            order,
            &evaluator,
        )
    };
    let (outcome, shared_stop) = loop {
        let round = rounds.len() + 1;
        let outcome = search(&plan, support)?;
        evaluated += outcome.evaluated;
        failed_points.extend(outcome.failed.iter().cloned());
        let mut record = SharedRound {
            round,
            log_likelihood: outcome.solution.log_likelihood,
            grid_stop: outcome.stop,
            cycles: outcome.cycles.len(),
            surrogate_before: None,
            surrogate_after: None,
            log_likelihood_after_step: None,
        };
        if !moving {
            rounds.push(record);
            break (outcome, SharedStop::Held);
        }
        // The EM step at the search's support and each subject's posterior weights.
        let posterior = posterior_weights(
            &outcome.log_psi,
            &outcome.solution.weights,
            &outcome.solution.subject_log_densities,
        );
        let etas: Vec<Vec<f64>> = outcome.support.iter().map(|p| p.eta.clone()).collect();
        let (base, points) = match form {
            Some(form) => form.expectation(&plan, &etas, &posterior, policy, order)?,
            None => (plan.clone(), points_of(&posterior, &etas)),
        };
        let step = conditional_maximization(
            base,
            population,
            policy,
            points,
            &held,
            None,
            None,
            rules.shared.steps,
            rules.shared.gradient_tolerance,
        )?
        .map_err(|why| {
            MantraError::Numerical(format!(
                "{NAME}: the shared parameters' EM step was refused in round {round}: {why}"
            ))
        })?;
        record.surrogate_before = step.before;
        record.surrogate_after = step.after;
        let after = records.evaluate(&step.plan, &etas)?;
        evaluated += etas.len();
        if let Some((k, failure)) = after
            .failed
            .iter()
            .enumerate()
            .find_map(|(k, f)| f.as_ref().map(|f| (k, f)))
        {
            return Err(MantraError::Numerical(format!(
                "{NAME}: support point {} failed for subject {} at the shared parameters' EM \
                 step in round {round}: {}",
                outcome.support[k].id, failure.subject, failure.reason
            )));
        }
        let gained = total(
            &subject_log_likelihoods(&after.log_psi, &outcome.solution.weights),
            order,
        );
        record.log_likelihood_after_step = Some(gained);
        let gain = gained - outcome.solution.log_likelihood;
        support = etas;
        plan = step.plan;
        rounds.push(record);
        let stop = if gain <= rules.shared.tolerance {
            Some(SharedStop::Settled)
        } else if round == rules.shared.max_rounds {
            Some(SharedStop::RoundBudget)
        } else {
            None
        };
        if let Some(stop) = stop {
            // The last search, at the values the last step reached.
            let last = search(&plan, support)?;
            evaluated += last.evaluated;
            failed_points.extend(last.failed.iter().cloned());
            rounds.push(SharedRound {
                round: round + 1,
                log_likelihood: last.solution.log_likelihood,
                grid_stop: last.stop,
                cycles: last.cycles.len(),
                surrogate_before: None,
                surrogate_after: None,
                log_likelihood_after_step: None,
            });
            break (last, stop);
        }
    };

    let solution = &outcome.solution;
    let effects: Vec<String> = plan.eta_ids[..dimension]
        .iter()
        .map(|id| id.0.clone())
        .collect();
    let support_points: Vec<WeightedSupportPoint> = outcome
        .support
        .iter()
        .zip(&solution.weights)
        .map(|(p, w)| WeightedSupportPoint {
            id: p.id,
            eta: p.eta.clone(),
            weight: *w,
        })
        .collect();
    // Probes off the support: the Sobol' points after the initial grid's prefix.
    let probe_points: Vec<Vec<f64>> = sobol_grid(
        &rules.region,
        rules.initial_points + rules.probes,
        rules.seed,
    )?[rules.initial_points..]
        .to_vec();
    let probes = probe(&plan, records, &probe_points, solution, order)?;
    evaluated += probe_points.len();
    let posterior = posterior_weights(
        &outcome.log_psi,
        &solution.weights,
        &solution.subject_log_densities,
    );
    let subjects = names
        .iter()
        .zip(&posterior)
        .zip(&solution.subject_log_densities)
        .map(|((name, row), density)| {
            let (points, weights): (Vec<usize>, Vec<f64>) = row
                .iter()
                .zip(&outcome.support)
                .filter(|(w, _)| **w > 0.0)
                .map(|(w, p)| (p.id, *w))
                .unzip();
            SubjectPosterior {
                subject: name.clone(),
                log_density: *density,
                points,
                weights,
            }
        })
        .collect();
    let moments = moments(&effects, &support_points);
    let bootstrap = match &rules.bootstrap {
        None => None,
        Some(declared) => Some(bootstrap(
            &plan, records, &rules, &effects, &outcome, declared, order,
        )?),
    };
    let mut boundary_diagnostics = Vec::new();
    for (k, point) in support_points.iter().enumerate() {
        let on_edge = point
            .eta
            .iter()
            .enumerate()
            .any(|(d, x)| *x <= rules.region.lower[d] || *x >= rules.region.upper[d]);
        if on_edge {
            boundary_diagnostics.push(format!(
                "support point {} (weight {:.3}) lies on the box's edge: the mixing \
                 distribution may extend beyond the declared box",
                point.id, solution.weights[k]
            ));
        }
    }
    if !held.is_empty() {
        boundary_diagnostics.push(format!(
            "held at the package's values as the support's reference (each a random effect's \
             mu-reference, confounded with where the support lies): {}",
            held.iter()
                .map(|(id, _)| id.0.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    boundary_diagnostics.push(
        "the package's Omega is not read and not estimated: the random effects' distribution is \
         the support"
            .into(),
    );
    let mut occasion_integral = None;
    let mut model = plan.model.clone();
    if let Some(form) = form {
        let closer = form.grid(policy, 2)?;
        let etas: Vec<Vec<f64>> = support_points.iter().map(|p| p.eta.clone()).collect();
        let closer = Records {
            occasions: Some(&closer),
            ..records
        }
        .evaluate(&plan, &etas)?;
        let value = match closer.failed.iter().flatten().next() {
            Some(failure) => {
                return Err(MantraError::Numerical(format!(
                    "{NAME}: with two more nodes an occasion effect the reported support failed \
                     for subject {}: {}",
                    failure.subject, failure.reason
                )))
            }
            None => total(
                &subject_log_likelihoods(&closer.log_psi, &solution.weights),
                order,
            ),
        };
        let report = form.report(policy, covariance_moves, closer.unconverged_modes, value)?;
        if report.unconverged_modes > 0 {
            boundary_diagnostics.push(format!(
                "{} mode searches over the occasion effects stopped short at the reported support",
                report.unconverged_modes
            ));
        }
        occasion_integral = Some(report);
        // Held, the package's own document: nothing was written that could round.
        model = if moving {
            form.restored(&model)?
        } else {
            form.package().clone()
        };
    }
    Ok(SupportDistributionResult {
        held: None,
        held_zero_form: None,
        occasion_integral,
        schema_version: SUPPORT_DISTRIBUTION_SCHEMA.into(),
        objective_name: DISCRETE_MIXING_OBJECTIVE.into(),
        optimizer: NAME.into(),
        rules: rules.clone(),
        model,
        effects,
        region: rules.region.clone(),
        log_likelihood: solution.log_likelihood,
        support: support_points,
        certificate: GridCertificate {
            stop: solution.stop,
            iterations: solution.iterations,
            mu: solution.mu,
            complementarity_residual: solution.complementarity_residual,
            dual_residual: solution.dual_residual,
            duality_gap: solution.duality_gap,
            largest_directional_derivative: solution.largest_directional_derivative,
        },
        probes,
        cycles: outcome.cycles.clone(),
        grid_stop: outcome.stop,
        shared_stop,
        shared_rounds: rounds,
        shared_parameters: if moving { shared_ids } else { Vec::new() },
        held_as_reference: held.iter().map(|(id, _)| id.0.clone()).collect(),
        failed_points,
        evaluated_points: evaluated,
        subjects,
        moments,
        bootstrap,
        total_subjects: population.subjects.len(),
        boundary_diagnostics,
        execution: (!policy.execution.is_default()).then(|| policy.execution.provenance()),
    })
}

/// Each subject's support points of positive posterior weight, as the surrogate reads them.
fn points_of(posterior: &[Vec<f64>], support: &[Vec<f64>]) -> Vec<Vec<SurrogatePoint>> {
    posterior
        .iter()
        .map(|row| {
            row.iter()
                .zip(support)
                .filter(|(w, _)| **w > 0.0)
                .map(|(w, eta)| SurrogatePoint {
                    eta: eta.clone(),
                    weight: *w,
                    covariance: None,
                    class: None,
                    predictions: None,
                })
                .collect()
        })
        .collect()
}

fn probe(
    plan: &ExecutableModelPlan,
    records: Records<'_>,
    points: &[Vec<f64>],
    solution: &super::interior_point::FixedGridSolution,
    order: ReductionOrder,
) -> Result<OffGridProbes> {
    let values = records.evaluate(plan, points)?;
    let mut failed = 0;
    let mut best: Option<(f64, usize)> = None;
    for k in 0..points.len() {
        if values.failed[k].is_some() {
            failed += 1;
            continue;
        }
        let column: Vec<f64> = values.log_psi.iter().map(|row| row[k]).collect();
        let d = directional_derivative_at(&column, &solution.subject_log_densities, order);
        if best.is_none_or(|(b, _)| d > b) {
            best = Some((d, k));
        }
    }
    Ok(OffGridProbes {
        points: points.len(),
        failed,
        largest_directional_derivative: best.map(|(d, _)| d),
        at: best.map(|(_, k)| points[k].clone()),
    })
}

fn moments(effects: &[String], support: &[WeightedSupportPoint]) -> SupportMoments {
    let q = effects.len();
    let mut mean = vec![0.0; q];
    for point in support {
        for (m, x) in mean.iter_mut().zip(&point.eta) {
            *m += point.weight * x;
        }
    }
    let mut covariance = vec![vec![0.0; q]; q];
    for point in support {
        for a in 0..q {
            for b in 0..q {
                covariance[a][b] +=
                    point.weight * (point.eta[a] - mean[a]) * (point.eta[b] - mean[b]);
            }
        }
    }
    SupportMoments {
        note: "summaries of the discrete support, not an Omega: they enter a parametric stage \
               only where a request declares them"
            .into(),
        effects: effects.to_vec(),
        mean,
        covariance,
    }
}

/// The declared subject bootstrap: each replicate resamples the subjects with replacement
/// (`mantra_data::replication::bootstrap_indices`, seeded by the declared seed and the replicate)
/// and re-solves the weights on the stage's support (`fixed_support`, from the cached rows) or
/// reruns the search at the stage's shared parameters (`adaptive`). A failed replicate is
/// counted and kept.
#[allow(clippy::too_many_arguments)]
fn bootstrap(
    plan: &ExecutableModelPlan,
    records: Records<'_>,
    rules: &SupportDistributionPolicy,
    effects: &[String],
    outcome: &GridOutcome,
    declared: &super::policy::BootstrapRules,
    order: ReductionOrder,
) -> Result<BootstrapReport> {
    let population = records.population;
    let n = population.subjects.len();
    let replicates = mantra_exec::map_outer(
        mantra_exec::Axis::Replicate,
        records.policy.num_threads,
        declared.replicates,
        |r| {
            let mut rng = mantra_engine::KeyedRng::new(
                declared.seed,
                Some("npag/v1"),
                r,
                "__population__",
                "bootstrap/rows",
            );
            let rows: Vec<usize> = (0..n)
                .map(|_| ((rng.sample_uniform() * n as f64) as usize).min(n - 1))
                .collect();
            let outcome_of = || -> Result<(f64, Vec<f64>, usize)> {
                match declared.mode {
                    BootstrapMode::FixedSupport => {
                        let log_psi: Vec<Vec<f64>> =
                            rows.iter().map(|&i| outcome.log_psi[i].clone()).collect();
                        let names: Vec<String> = rows.iter().map(|i| format!("row {i}")).collect();
                        let (maxima, psi) = scale_rows(&log_psi, &names)?;
                        let fit = solve_fixed_grid(&psi, &maxima, &rules.interior_point, order)?;
                        let support: Vec<WeightedSupportPoint> = outcome
                            .support
                            .iter()
                            .zip(&fit.weights)
                            .map(|(p, w)| WeightedSupportPoint {
                                id: p.id,
                                eta: p.eta.clone(),
                                weight: *w,
                            })
                            .collect();
                        let kept = fit.weights.iter().filter(|w| **w > 0.0).count();
                        Ok((fit.log_likelihood, moments(effects, &support).mean, kept))
                    }
                    BootstrapMode::Adaptive => {
                        let subjects: Vec<_> = rows
                            .iter()
                            .enumerate()
                            .map(|(j, &i)| {
                                let mut subject = population.subjects[i].clone();
                                subject.subject.0 = format!("{}#{j}", subject.subject.0);
                                subject
                            })
                            .collect();
                        let resampled = SegmentedPopulation {
                            total_records: subjects.iter().map(|s| s.events.len()).sum(),
                            subjects,
                            declarations: population.declarations.clone(),
                        };
                        let names = subject_names(&resampled);
                        let resampled = Records {
                            population: &resampled,
                            ..records
                        };
                        let evaluator = |points: &[Vec<f64>]| resampled.evaluate(plan, points);
                        let start: Vec<Vec<f64>> =
                            outcome.support.iter().map(|p| p.eta.clone()).collect();
                        let fit = adaptive_grid(
                            start,
                            &rules.region,
                            &names,
                            &rules.grid,
                            &rules.interior_point,
                            order,
                            &evaluator,
                        )?;
                        let support: Vec<WeightedSupportPoint> = fit
                            .support
                            .iter()
                            .zip(&fit.solution.weights)
                            .map(|(p, w)| WeightedSupportPoint {
                                id: p.id,
                                eta: p.eta.clone(),
                                weight: *w,
                            })
                            .collect();
                        Ok((
                            fit.solution.log_likelihood,
                            moments(effects, &support).mean,
                            support.len(),
                        ))
                    }
                }
            };
            match outcome_of() {
                Ok((log_likelihood, mean, points)) => BootstrapReplicate {
                    replicate: r,
                    log_likelihood: Some(log_likelihood),
                    mean: Some(mean),
                    support_points: Some(points),
                    failure: None,
                },
                Err(error) => BootstrapReplicate {
                    replicate: r,
                    log_likelihood: None,
                    mean: None,
                    support_points: None,
                    failure: Some(error.to_string()),
                },
            }
        },
    )?;
    let failed = replicates.iter().filter(|r| r.failure.is_some()).count();
    Ok(BootstrapReport { replicates, failed })
}
