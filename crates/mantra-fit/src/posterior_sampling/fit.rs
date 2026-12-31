//! The posterior-sampling stage (issue #304, `docs/posterior-sampling.md`): `nuts` and
//! `metropolis-gibbs` on the joint posterior under a declared population prior, each chain on its
//! own keyed streams on the chain axis, summarized on the chart and the natural scale, with every
//! retained draw in an NDJSON artifact.

use std::sync::Arc;

use mantra_data::SegmentedPopulation;
use mantra_engine::rng::KeyedRng;
use mantra_exec::Axis;
use mantra_information::MovingBasis;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, OdeGradientRealization, Result};

use super::gibbs::{run_gibbs_chains, GibbsChainRun, GibbsFailure, GibbsStart};
use super::nuts::{run_chains, ChainRun, ChainSchedule};
use super::policy::{
    OutputModel, PosteriorSamplingPolicy, StartPolicy, POSTERIOR_SAMPLING_OBJECTIVE,
};
use super::result::{
    draws_ndjson, sha256_hex, ChainReport, DrawsArtifactRecord, DrawsHeader, NaturalSummary,
    PosteriorDraw, PosteriorSampleResult, PosteriorSummary, Qualification, SampleCounts,
    SamplingPriorRecord, StartRecord, WalkScale, POSTERIOR_DRAWS_SCHEMA,
};
use super::target::{PosteriorTarget, PotentialParts};
use crate::expectation_maximization::occasion_replicas::OccasionReplicas;
use crate::geometric_uncertainty::{
    apply_coordinates_of, natural_parameter_descriptors_of, parameter_point_at_of,
};
use crate::held_zero_form::HeldAtZero;
use crate::population_prior::{PopulationPriorDocument, ResolvedPopulationPrior};
use crate::{FitConfig, OptimizerKind};

const ENTRY_POINT: &str = "fit_posterior_sampling";

/// The artifact's file name in a run bundle.
pub const POSTERIOR_DRAWS_FILENAME: &str = "posterior-draws.ndjson";

/// E-BFMI below this is flagged (Betancourt 2016).
const E_BFMI_FLAG: f64 = 0.3;

/// Samples the joint posterior of `initial` on `population` under `config`'s population prior with
/// `kernel` (`nuts` or `metropolis-gibbs`), by `config.posterior_sampling`'s rules.
pub fn fit_posterior_sampling(
    kernel: OptimizerKind,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<PosteriorSampleResult> {
    if !matches!(kernel, OptimizerKind::Nuts | OptimizerKind::MetropolisGibbs) {
        return Err(MantraError::Validation(format!(
            "{} is not a posterior sampler (nuts, metropolis-gibbs)",
            kernel.name()
        )));
    }
    crate::population_prior::require_read_by(config, ENTRY_POINT)?;
    crate::model_events_support::check_model_events_fit_on(kernel, initial, config, ENTRY_POINT)?;
    // Issue #494: a plan with effects held at zero runs without them.
    let bound = crate::dispatch::bind_for_fit(initial, population)?;
    if let Some(held) = HeldAtZero::of(&bound, config)? {
        let result = fit_posterior_sampling(kernel, held.plan(), population, policy, &held.config)?;
        return held.posterior_sample(result);
    }
    // Issue #494: a plan with occasion effects is sampled in its single-level form, whose
    // population coordinates are the plan's own.
    if let Some(form) = OccasionReplicas::of(&bound, population, policy, kernel.name())? {
        let mut result = mantra_engine::prepared::region(
            &form.population.subjects,
            policy.num_threads,
            || fit_in_region(kernel, &bound, &form.plan, &form.population, policy, config),
        )??;
        result.single_level_form = Some(form.sampling_note());
        return Ok(result);
    }
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        let bound = crate::dispatch::bind_for_fit(initial, population)?;
        fit_in_region(kernel, &bound, &bound, population, policy, config)
    })?
}

/// Samples `named`'s posterior on `plan`, itself or the form it is sampled in
/// (`PosteriorTarget::named_by`).
fn fit_in_region(
    kernel: OptimizerKind,
    named: &ExecutableModelPlan,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<PosteriorSampleResult> {
    let name = kernel.name();
    crate::first_order::validate_population_objective(kernel, config)?;
    policy.generic_ode_solver.tolerances.validate()?;
    let Some(document) = &config.population_prior else {
        return Err(MantraError::Unsupported(format!(
            "{name} samples the posterior under a declared population prior, and none was given \
             (`mantra fit --population-prior`, FitConfig::population_prior; \
             docs/posterior-sampling.md)"
        )));
    };
    crate::catalog::validate_plan_structure(plan, ENTRY_POINT)?;
    let rules = config.posterior_sampling.clone().unwrap_or_default();
    rules.validate_for(name)?;
    if rules.retain_latent && plan.eta_ids.is_empty() {
        return Err(MantraError::Validation(format!(
            "{name}: `retain_latent` keeps each subject's random effects, and the model has none"
        )));
    }
    if let Some(class) = rules
        .retain_latent
        .then(|| class_with_own_covariance(plan))
        .flatten()
    {
        return Err(MantraError::Unsupported(format!(
            "{name}: `retain_latent` keeps each subject's random effects, and mixture class {class} \
             has a covariance of its own: the class is summed out of the posterior, so a draw has a \
             latent vector and no one set of effects"
        )));
    }
    sample(
        kernel,
        POSTERIOR_SAMPLING_OBJECTIVE,
        named,
        plan,
        population,
        policy,
        document,
        rules,
    )
}

/// Samples the posterior of a plan with no random effect (issue #450, `docs/qsp.md`) by `nuts`:
/// its records' likelihood under `prior`, over the population coordinates alone. The caller names
/// the law in `objective`; it is never the population posterior ([`POSTERIOR_SAMPLING_OBJECTIVE`]).
/// The gradient is the forward sensitivities', or under `--ode-gradient checkpointed_adjoint` one
/// backward solve per subject; the metric adapts from the draws and needs no curvature.
pub fn sample_fixed_effects_posterior(
    objective: &str,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    prior: &PopulationPriorDocument,
    rules: &PosteriorSamplingPolicy,
) -> Result<PosteriorSampleResult> {
    let name = OptimizerKind::Nuts.name();
    if !initial.eta_ids.is_empty()
        || initial.population_mixture.is_some()
        || initial.occasion_block.is_some()
        || initial.group_dimension() > 0
    {
        return Err(MantraError::Unsupported(format!(
            "{objective} is the posterior of a plan with no random effect; this plan declares \
             some, whose posterior is {POSTERIOR_SAMPLING_OBJECTIVE} (`mantra fit --optimizer \
             nuts`)"
        )));
    }
    if rules.retain_latent {
        return Err(MantraError::Validation(format!(
            "{objective}: `retain_latent` keeps each subject's random effects, and there are none"
        )));
    }
    rules.validate_for(name)?;
    policy.generic_ode_solver.tolerances.validate()?;
    match policy.execution.ode_gradient {
        OdeGradientRealization::Forward => {}
        OdeGradientRealization::CheckpointedAdjoint => {
            crate::dispatch::refuse_checkpointed_adjoint_plan(objective, initial, policy)?
        }
        OdeGradientRealization::ContractedAdjoint => {
            return Err(MantraError::Unsupported(format!(
                "{objective}: the contracted adjoint differentiates the Laplace objective of a \
                 plan with random effects; `--ode-gradient checkpointed_adjoint` differentiates \
                 this one"
            )))
        }
    }
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        let bound = crate::dispatch::bind_for_fit(initial, population)?;
        sample(
            OptimizerKind::Nuts,
            objective,
            bound.as_ref(),
            bound.as_ref(),
            population,
            policy,
            prior,
            rules.clone(),
        )
    })?
}

#[allow(clippy::too_many_arguments)]
fn sample(
    kernel: OptimizerKind,
    objective: &str,
    named: &ExecutableModelPlan,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    document: &PopulationPriorDocument,
    mut rules: PosteriorSamplingPolicy,
) -> Result<PosteriorSampleResult> {
    let name = kernel.name();
    let target = PosteriorTarget::named_by(named, plan, population, policy, document, name)?;
    let resolved = Arc::new(ResolvedPopulationPrior::resolve(document, named)?);
    let (starts, start) = starts(&target, plan, population, policy, &rules, &resolved)?;
    let schedule = ChainSchedule {
        seed: rules.seed,
        run: format!("{name}/v1"),
        warmup: rules.warmup,
        draws: rules.draws,
    };
    if kernel != OptimizerKind::Nuts && target.has_layers() {
        return Err(MantraError::Unsupported(format!(
            "{name}: its Gibbs steps draw Omega and the mu-referenced effects given each subject's \
             effects alone, and this plan's FREM covariates, mixture classes or Omega reads depend \
             on them too; `nuts` samples it"
        )));
    }
    let threads = policy.num_threads;
    let n = population.subjects.len() as u64;
    let p = target.population_dimension();
    // The entry admits exactly the two samplers, so a kernel that is not NUTS is
    // Metropolis-within-Gibbs.
    let nuts = kernel == OptimizerKind::Nuts;
    let (rows, chains, counts, mut reasons, mut diagnostics) = if nuts {
        target.check_gradients(name)?;
        let settings = rules.nuts_settings();
        rules.nuts = Some(settings.clone());
        let runs = run_chains(&target, &settings, &schedule, &starts, threads)?;
        let rows = nuts_rows(&target, &runs, rules.retain_latent, threads)?;
        let (chains, counts, reasons, diagnostics) = nuts_report(&runs, &rules, n);
        (rows, chains, counts, reasons, diagnostics)
    } else {
        let settings = rules.gibbs_settings();
        rules.metropolis_gibbs = Some(settings.clone());
        let gibbs_starts = starts
            .iter()
            .map(|state| GibbsStart::of_state(&target, state))
            .collect::<Result<Vec<_>>>()?;
        let runs = run_gibbs_chains(
            &target,
            &settings,
            &schedule,
            &gibbs_starts,
            rules.retain_latent,
            threads,
        )?;
        let rows = gibbs_rows(&target, &runs, threads)?;
        let (chains, counts, reasons, diagnostics) =
            gibbs_report(&runs, &rules, population.subjects.len());
        (rows, chains, counts, reasons, diagnostics)
    };

    // Summaries: each chain's retained draws, chain by chain.
    let by_chain = |value: &dyn Fn(&Row) -> f64| -> Vec<Vec<f64>> {
        rows.iter()
            .map(|chain| chain.iter().map(value).collect())
            .collect()
    };
    let labels = target.labels();
    let coordinates = (0..p)
        .map(|j| PosteriorSummary::of(labels[j].clone(), &by_chain(&|row| row.draw.population[j])))
        .collect::<Result<Vec<_>>>()?;
    let auxiliary = target
        .auxiliary_labels()
        .iter()
        .enumerate()
        .map(|(j, label)| {
            PosteriorSummary::of(label.clone(), &by_chain(&|row| row.draw.auxiliary[j]))
        })
        .collect::<Result<Vec<_>>>()?;
    let descriptors = natural_parameter_descriptors_of(named)?;
    let natural = descriptors
        .iter()
        .enumerate()
        .map(|(k, descriptor)| {
            Ok(NaturalSummary {
                kind: descriptor.kind,
                chart: descriptor.chart.clone(),
                summary: PosteriorSummary::of(
                    descriptor.parameter.clone(),
                    &by_chain(&|row| row.natural[k]),
                )?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    type Part = fn(&PotentialParts) -> f64;
    let parts: [(&str, Part); 5] = [
        ("likelihood", |parts| parts.likelihood),
        ("latent", |parts| parts.latent),
        ("prior", |parts| parts.prior),
        ("jacobian", |parts| parts.jacobian),
        ("total", PotentialParts::total),
    ];
    let potential = parts
        .iter()
        .map(|(part, read)| {
            PosteriorSummary::of(*part, &by_chain(&|row| read(&row.draw.potential)))
        })
        .collect::<Result<Vec<_>>>()?;
    let posterior_mean_observation_term = potential[0].mean;

    let rule = rules.qualification;
    let minimum_ess = rule.minimum_ess_per_chain * rules.chains as f64;
    for summary in coordinates.iter().chain(&auxiliary) {
        match summary.r_hat {
            Some(r) if r <= rule.maximum_r_hat => {}
            Some(r) => reasons.push(format!(
                "R-hat of {} is {r:.4}, above {}",
                summary.name, rule.maximum_r_hat
            )),
            None => reasons.push(format!("R-hat of {} is undefined", summary.name)),
        }
        for (what, ess) in [("bulk", summary.ess_bulk), ("tail", summary.ess_tail)] {
            match ess {
                Some(e) if e >= minimum_ess => {}
                Some(e) => reasons.push(format!(
                    "{what} ESS of {} is {e:.1}, below {minimum_ess} ({} per chain)",
                    summary.name, rule.minimum_ess_per_chain
                )),
                None => reasons.push(format!("{what} ESS of {} is undefined", summary.name)),
            }
        }
    }

    if plan.eta_ids.is_empty() && objective == POSTERIOR_SAMPLING_OBJECTIVE {
        diagnostics.push(format!(
            "the model has no random effect: the posterior is that of the population coordinates \
             under {} and the prior",
            mantra_model::FIXED_EFFECTS_LIKELIHOOD_NAME
        ));
    }

    let output_model = rules.output_model;
    let model = match output_model {
        OutputModel::Start => named.model.clone(),
        OutputModel::PosteriorMean | OutputModel::PosteriorMedian => {
            let point: Vec<f64> = coordinates
                .iter()
                .map(|s| {
                    if output_model == OutputModel::PosteriorMean {
                        s.mean
                    } else {
                        s.q50
                    }
                })
                .collect();
            diagnostics.push(format!(
                "the output model is the {} of each chart coordinate over the retained draws, \
                 declared as a summary: not an estimate, and not a point of highest density",
                output_model.name().replace('_', " ")
            ));
            apply_coordinates_of(named, &point)?.model.clone()
        }
    };
    if !start.subjects_at_prior_mean.is_empty() {
        diagnostics.push(format!(
            "{} subjects had no conditional mode at the package point and started at their \
             prior mean",
            start.subjects_at_prior_mean.len()
        ));
    }

    let retained = rules.retain_latent;
    let header = DrawsHeader {
        schema_version: POSTERIOR_DRAWS_SCHEMA.into(),
        objective: objective.into(),
        optimizer: name.into(),
        parameters: labels.to_vec(),
        auxiliary: target.auxiliary_labels().to_vec(),
        effects: if retained {
            plan.eta_ids.iter().map(|id| id.0.clone()).collect()
        } else {
            Vec::new()
        },
        subjects: if retained {
            population
                .subjects
                .iter()
                .map(|s| s.subject.clone())
                .collect()
        } else {
            Vec::new()
        },
    };
    let draws: Vec<PosteriorDraw> = rows.into_iter().flatten().map(|row| row.draw).collect();
    let text = draws_ndjson(&header, &draws)?;
    let draws_artifact = DrawsArtifactRecord {
        filename: POSTERIOR_DRAWS_FILENAME.into(),
        header,
        rows: draws.len(),
        sha256: sha256_hex(text.as_bytes()),
    };

    Ok(PosteriorSampleResult {
        held_zero_form: None,
        single_level_form: None,
        objective_name: objective.into(),
        optimizer: name.into(),
        state: match (nuts, auxiliary.is_empty()) {
            _ if plan.eta_ids.is_empty() => {
                "population chart coordinates c, and the hyperparameters of a hierarchical prior \
                 where it has any; the plan has no random effect, so there is no latent vector"
            }
            (true, true) => {
                "non-centred: population chart coordinates c and each subject's w_i ~ N(0, I), \
                 eta_i = B(c) w_i"
            }
            (false, true) => "centred: population chart coordinates c and each subject's eta_i",
            (true, false) => {
                "non-centred: population chart coordinates c, each subject's w_i ~ N(0, I) with \
                 eta_i = B(c) w_i, and the prior's hyperparameters a, each shrunk coefficient \
                 carried as z_k ~ N(0, 1) with beta_k = z_k s_g(a) / u_k"
            }
            (false, false) => {
                "centred: population chart coordinates c, each subject's eta_i and the prior's \
                 hyperparameters a"
            }
        }
        .into(),
        output_model,
        model,
        parameters: labels.to_vec(),
        coordinates,
        auxiliary,
        natural,
        potential,
        chains,
        counts,
        qualification: Qualification {
            qualified: reasons.is_empty(),
            reasons,
        },
        start,
        total_subjects: population.subjects.len(),
        posterior_mean_observation_term,
        boundary_diagnostics: diagnostics,
        draws_artifact,
        draws: Some(draws),
        population_prior: SamplingPriorRecord {
            schema_version: crate::population_prior::document::POPULATION_PRIOR_SCHEMA.into(),
            digest: resolved.digest.clone(),
            declaration: document.clone(),
        },
        held: named.held_parameter_request(),
        lanes: target.lane_use(),
        execution: (!policy.execution.is_default()).then(|| policy.execution.provenance()),
        rules,
    })
}

/// A retained draw and its natural values, as the summaries read it.
struct Row {
    draw: PosteriorDraw,
    natural: Vec<f64>,
}

/// The first mixture class whose effects have a covariance of their own.
fn class_with_own_covariance(plan: &ExecutableModelPlan) -> Option<&str> {
    let mixture = plan.population_mixture.as_ref()?;
    (mixture.classes.iter())
        .find(|class| {
            mantra_information::mixture_class_omega_override_segment(plan, class).is_some()
        })
        .map(|class| class.id.0.as_str())
}

/// Where each chain starts: full non-centred states.
fn starts(
    target: &PosteriorTarget,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    rules: &PosteriorSamplingPolicy,
    resolved: &Arc<ResolvedPopulationPrior>,
) -> Result<(Vec<Vec<f64>>, StartRecord)> {
    let p = target.population_dimension();
    let k = target.latent_dimension();
    match rules.start {
        StartPolicy::Package { jitter } => {
            let mut base = target.start()?;
            let mut subjects_at_prior_mean = Vec::new();
            // A plan with no random effect has no conditional mode to start from.
            let modes = if k > 0 {
                let mut evaluation_policy = policy.clone();
                evaluation_policy.capture_subject_failures = true;
                evaluation_policy.retry_captured_subjects = true;
                Some((
                    mantra_engine::evaluate_population(plan, population, &evaluation_policy)?,
                    MovingBasis::for_omega(plan)?,
                ))
            } else {
                None
            };
            for (i, subject) in population.subjects.iter().enumerate() {
                let Some((evaluation, basis)) = &modes else {
                    break;
                };
                let mode = evaluation
                    .subjects
                    .iter()
                    .find(|s| s.subject == subject.subject)
                    .and_then(|s| s.eta_whitened.as_ref());
                match mode {
                    Some(z) => {
                        let w = basis.latent_mode(z)?;
                        base[p + i * k..p + (i + 1) * k].copy_from_slice(&w);
                    }
                    None => subjects_at_prior_mean.push(subject.subject.clone()),
                }
            }
            let starts = (0..rules.chains)
                .map(|chain| {
                    let mut state = base.clone();
                    // The hyperparameters on a stream of their own, so a prior without any
                    // starts where it did.
                    if jitter > 0.0 && target.auxiliary_dimension() > 0 {
                        let mut rng = KeyedRng::new(
                            rules.seed,
                            Some("posterior-start/v1"),
                            chain,
                            "__auxiliary__",
                            "jitter",
                        );
                        let offset = state.len() - target.auxiliary_dimension();
                        for value in state.iter_mut().skip(offset) {
                            *value += jitter * (2.0 * rng.sample_uniform() - 1.0);
                        }
                    }
                    if jitter > 0.0 {
                        let mut rng = KeyedRng::new(
                            rules.seed,
                            Some("posterior-start/v1"),
                            chain,
                            "__population__",
                            "jitter",
                        );
                        for value in state.iter_mut().take(p) {
                            *value += jitter * (2.0 * rng.sample_uniform() - 1.0);
                        }
                    }
                    state
                })
                .collect();
            Ok((
                starts,
                StartRecord {
                    policy: rules.start,
                    subjects_at_prior_mean,
                    prior_rejections: 0,
                },
            ))
        }
        StartPolicy::Prior => {
            let (draws, _, prior_rejections, auxiliaries) =
                crate::population_prior::predictive::draw_population_prior_with_auxiliary(
                    resolved,
                    target.named(),
                    rules.seed,
                    rules.chains,
                )?;
            let layout = crate::read_coordinates(target.named())?.layout().clone();
            let starts = draws
                .iter()
                .zip(&auxiliaries)
                .map(|(chart, auxiliary)| target.state_at(&layout.to_theta_order(chart), auxiliary))
                .collect::<Result<Vec<_>>>()?;
            Ok((
                starts,
                StartRecord {
                    policy: rules.start,
                    subjects_at_prior_mean: Vec::new(),
                    prior_rejections,
                },
            ))
        }
    }
}

/// Each NUTS chain's retained draws with the potential's parts, the natural values and (where
/// retained) the effects, every draw evaluated on the draw axis.
fn nuts_rows(
    target: &PosteriorTarget,
    runs: &[ChainRun],
    retain_latent: bool,
    threads: Option<usize>,
) -> Result<Vec<Vec<Row>>> {
    let plan = target.named();
    runs.iter()
        .map(|run| {
            let rows = mantra_exec::map_outer(Axis::Draw, threads, run.draws.len(), |d| {
                let q = &run.draws[d].q;
                let failed = |error: MantraError| {
                    MantraError::Numerical(format!(
                        "nuts: chain {} draw {d} could not be evaluated again: {error}",
                        run.chain
                    ))
                };
                let potential = target.potential(q).map_err(failed)?;
                let eta = retain_latent
                    .then(|| target.effects_at(q))
                    .transpose()
                    .map_err(failed)?;
                let population = target.population_at(q).map_err(failed)?;
                Ok(Row {
                    natural: parameter_point_at_of(plan, &population)?.natural_values,
                    draw: PosteriorDraw {
                        chain: run.chain,
                        draw: d,
                        population,
                        auxiliary: target.auxiliary_at(q).to_vec(),
                        potential,
                        eta,
                    },
                })
            })?;
            rows.into_iter().collect()
        })
        .collect()
}

/// Each Metropolis-within-Gibbs chain's retained draws, which carry their parts and effects, with
/// the natural values, every draw mapped on the draw axis.
fn gibbs_rows(
    target: &PosteriorTarget,
    runs: &[GibbsChainRun],
    threads: Option<usize>,
) -> Result<Vec<Vec<Row>>> {
    let plan = target.named();
    runs.iter()
        .map(|run| {
            let rows = mantra_exec::map_outer(Axis::Draw, threads, run.draws.len(), |d| {
                let draw = &run.draws[d];
                Ok(Row {
                    natural: parameter_point_at_of(plan, &draw.population)?.natural_values,
                    draw: PosteriorDraw {
                        chain: run.chain,
                        draw: d,
                        population: draw.population.clone(),
                        auxiliary: draw.auxiliary.clone(),
                        potential: draw.parts.clone(),
                        eta: draw.latent.clone(),
                    },
                })
            })?;
            rows.into_iter().collect()
        })
        .collect()
}

type Report = (Vec<ChainReport>, SampleCounts, Vec<String>, Vec<String>);

fn nuts_report(runs: &[ChainRun], rules: &PosteriorSamplingPolicy, n: u64) -> Report {
    let mut reasons = Vec::new();
    let mut diagnostics = Vec::new();
    let mut counts = SampleCounts {
        chains: runs.len(),
        warmup: rules.warmup,
        draws: rules.draws,
        divergences: 0,
        warmup_divergences: 0,
        failed_transitions: 0,
        warmup_failed_transitions: 0,
        failed_proposals: 0,
        warmup_failed_proposals: 0,
        saturations: 0,
        cost_kind: "gradient".into(),
        warmup_subject_passes: 0,
        sampling_subject_passes: 0,
    };
    for run in runs {
        counts.divergences += run.sampling.divergences;
        counts.warmup_divergences += run.warmup.divergences;
        counts.failed_transitions += run.sampling.failed_transitions();
        counts.warmup_failed_transitions += run.warmup.failed_transitions();
        counts.saturations += run.sampling.saturations;
        counts.warmup_subject_passes += run.warmup.leapfrog_steps * n;
        counts.sampling_subject_passes += run.sampling.leapfrog_steps * n;
        if let Some(e) = run.sampling.e_bfmi.filter(|&e| e < E_BFMI_FLAG) {
            diagnostics.push(format!(
                "chain {}: E-BFMI is {e:.3}, below {E_BFMI_FLAG}: the momentum resampling explores \
                 the energy distribution poorly",
                run.chain
            ));
        }
        // Warm-up only chooses the step size and metric, and the kernel keeps the target at any
        // choice, so what failed there cannot reach a retained draw: reported, not unqualifying.
        if !run.heuristic_failures.is_empty() {
            diagnostics.push(format!(
                "chain {}: the step-size heuristic could not evaluate the posterior {} times ({}); \
                 warm-up only, so the sample is not unqualified by it",
                run.chain,
                run.heuristic_failures.len(),
                run.heuristic_failures[0]
            ));
        }
    }
    if counts.warmup_failed_transitions > 0 {
        diagnostics.push(format!(
            "{} warm-up transitions were ended by a numerically failed gradient; warm-up only, so \
             the sample is not unqualified by them",
            counts.warmup_failed_transitions
        ));
    }
    if counts.failed_transitions > 0 {
        reasons.push(format!(
            "{} transitions after warm-up were ended by a numerically failed gradient",
            counts.failed_transitions
        ));
    }
    if counts.divergences > rules.qualification.maximum_divergences {
        let target = rules.nuts.clone().unwrap_or_default().target_acceptance;
        reasons.push(format!(
            "{} divergent transitions after warm-up, above {}; a higher `nuts.target_acceptance` \
             (here {target}) takes a smaller step and often removes them, at more gradients per \
             draw, and `metropolis-gibbs` samples the centred state where its exact blocks apply",
            counts.divergences, rules.qualification.maximum_divergences
        ));
    }
    if counts.saturations > 0 {
        diagnostics.push(format!(
            "{} transitions after warm-up reached the largest tree depth",
            counts.saturations
        ));
    }
    let chains = runs
        .iter()
        .map(|run| ChainReport::Nuts {
            chain: run.chain,
            warmup: run.warmup.clone(),
            sampling: run.sampling.clone(),
            step_size: run.step_size,
            inverse_metric: run.inverse_metric.clone(),
            heuristic_failures: run.heuristic_failures.clone(),
        })
        .collect();
    (chains, counts, reasons, diagnostics)
}

fn gibbs_report(
    runs: &[GibbsChainRun],
    rules: &PosteriorSamplingPolicy,
    subjects: usize,
) -> Report {
    let mut reasons = Vec::new();
    let mut counts = SampleCounts {
        chains: runs.len(),
        warmup: rules.warmup,
        draws: rules.draws,
        divergences: 0,
        warmup_divergences: 0,
        failed_transitions: 0,
        warmup_failed_transitions: 0,
        failed_proposals: 0,
        warmup_failed_proposals: 0,
        saturations: 0,
        cost_kind: "value".into(),
        warmup_subject_passes: 0,
        sampling_subject_passes: 0,
    };
    let mut diagnostics = Vec::new();
    for run in runs {
        counts.failed_proposals += run.sampling.failed();
        counts.warmup_failed_proposals += run.warmup.failed();
        let [warmup, sampling] = run.subject_passes(subjects);
        counts.warmup_subject_passes += warmup;
        counts.sampling_subject_passes += sampling;
    }
    let first = |failures: fn(&GibbsChainRun) -> &[GibbsFailure]| {
        runs.iter()
            .flat_map(|run| failures(run).iter().map(move |f| (run.chain, f)))
            .next()
            .map(|(chain, f)| format!(" (first: chain {chain}, {}: {})", f.block, f.message))
            .unwrap_or_default()
    };
    if counts.warmup_failed_proposals > 0 {
        diagnostics.push(format!(
            "{} warm-up proposals were rejected because the posterior could not be evaluated{}; \
             warm-up only, so the sample is not unqualified by them",
            counts.warmup_failed_proposals,
            first(|run| &run.warmup_failures)
        ));
    }
    if counts.failed_proposals > 0 {
        reasons.push(format!(
            "{} proposals after warm-up were rejected because the posterior could not be \
             evaluated{}",
            counts.failed_proposals,
            first(|run| &run.failures)
        ));
    }
    let chains = runs
        .iter()
        .map(|run| ChainReport::MetropolisGibbs {
            chain: run.chain,
            warmup: Box::new(run.warmup.clone()),
            sampling: Box::new(run.sampling.clone()),
            walk_scales: run
                .walk_scales
                .iter()
                .map(|(coordinate, scale)| WalkScale {
                    coordinate: coordinate.clone(),
                    scale: *scale,
                })
                .collect(),
            failures: run.failures.clone(),
            warmup_failures: run.warmup_failures.clone(),
        })
        .collect();
    (chains, counts, reasons, diagnostics)
}
