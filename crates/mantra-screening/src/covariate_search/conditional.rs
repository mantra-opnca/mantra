//! Samples of every subject's individual parameters from their conditional distributions at a
//! fitted plan (issue #365): what an exact backend hands the sample-based searches. The chains
//! are `mantra_engine::conditional_sampler`'s (Metropolis-Hastings in the whitened basis), one
//! per subject, started at the fit's conditional mode, adapted over a burn-in and then read
//! every `thinning` sweeps. Every draw is on a stream keyed by the request's seed, the search's
//! iteration, the sweep, the subject and the kernel, so the samples are the same at every thread
//! count. A proposal that fails numerically is counted and named, never a draw; a subject whose
//! chain cannot be started fails the samples by name.

use std::collections::BTreeMap;

use mantra_data::SegmentedPopulation;
use mantra_engine::conditional_sampler::{
    subject_whitening, ConditionalChain, KernelCounts, SweepKey, SweepSettings, KERNELS,
};
use mantra_model::mu_reference::MuChart;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::axes::LocatedAxis;
use super::fitter::{ConditionalSamples, SampleKey};

/// How an exact backend samples the conditional distributions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SamplerSettings {
    /// Proposals of the prior-independence kernel per sweep.
    #[serde(default = "two")]
    pub prior_independence: usize,
    /// Proposals of the full-vector random walk per sweep.
    #[serde(default = "two")]
    pub random_walk: usize,
    /// Passes of the coordinate-wise random walk per sweep.
    #[serde(default = "two")]
    pub coordinate_walk: usize,
    /// The acceptance rate the random-walk scales are adapted toward during the burn-in.
    #[serde(default = "default_acceptance_target")]
    pub acceptance_target: f64,
    /// Sweeps before the first retained draw, the scales adapted throughout (50: the length of
    /// Monolix's convergence interval, Ayral et al. 2021, Appendix S1).
    #[serde(default = "default_burn_in")]
    pub burn_in_sweeps: usize,
    /// Sweeps between retained draws (5: the same appendix keeps one sample in five).
    #[serde(default = "default_thinning")]
    pub thinning: usize,
}

fn two() -> usize {
    2
}
fn default_acceptance_target() -> f64 {
    0.4
}
fn default_burn_in() -> usize {
    50
}
fn default_thinning() -> usize {
    5
}

impl Default for SamplerSettings {
    fn default() -> Self {
        Self {
            prior_independence: 2,
            random_walk: 2,
            coordinate_walk: 2,
            acceptance_target: default_acceptance_target(),
            burn_in_sweeps: default_burn_in(),
            thinning: default_thinning(),
        }
    }
}

impl SamplerSettings {
    fn sweep(&self, adapt: bool) -> SweepSettings {
        SweepSettings {
            prior_independence: self.prior_independence,
            random_walk: self.random_walk,
            coordinate_walk: self.coordinate_walk,
            acceptance_target: self.acceptance_target,
            adapt,
            zero_variance_is_zero_density: false,
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.sweep(false).validate()?;
        if self.thinning == 0 {
            return Err(MantraError::Validation(
                "conditional sampler: thinning keeps one sweep in at least one".into(),
            ));
        }
        Ok(())
    }
}

/// What the chains of one set of samples proposed, over every subject.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SamplerSummary {
    /// The search iteration the samples were drawn for.
    pub iteration: usize,
    pub replicates: usize,
    /// Per kernel, in the order a sweep runs them.
    pub proposals: BTreeMap<String, KernelCounts>,
    /// Proposals whose evaluation failed numerically (counted, never a draw), the subjects that
    /// had one, and the first failure's message.
    pub failed_proposals: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subjects_with_failed_proposals: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_failure: Option<String>,
}

/// One dictionary axis as the sampler reads it: the individual parameter, the index of its
/// random effect in the plan's effect order (none for a parameter without variability) and the
/// chart.
#[derive(Debug, Clone, PartialEq)]
pub struct AxisBinding {
    pub individual_parameter: String,
    pub effect: Option<usize>,
    pub chart: MuChart,
}

impl AxisBinding {
    /// Binds a located axis to `plan`'s effect order.
    pub fn of(plan: &ExecutableModelPlan, axis: &LocatedAxis) -> Result<Self> {
        let effect = match &axis.effect {
            None => None,
            Some(effect) => Some(
                plan.eta_ids
                    .iter()
                    .position(|id| id.0 == *effect)
                    .ok_or_else(|| {
                        MantraError::Validation(format!(
                            "the plan has no random effect `{effect}` for `{}`",
                            axis.individual_parameter
                        ))
                    })?,
            ),
        };
        Ok(Self {
            individual_parameter: axis.individual_parameter.clone(),
            effect,
            chart: axis.chart,
        })
    }
}

struct SubjectDraws {
    location: Vec<f64>,
    samples: Vec<Vec<f64>>,
    counts: [KernelCounts; 3],
    first_failure: Option<String>,
}

/// `replicates` samples per subject at `plan`'s own parameter values, in `population`'s subject
/// order and `axes`' order. `modes` are the fit's conditional modes in the whitened basis; a
/// subject without one starts at the prior mean.
#[allow(clippy::too_many_arguments)]
pub fn draw(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    modes: &BTreeMap<SubjectId, Vec<f64>>,
    axes: &[AxisBinding],
    settings: &SamplerSettings,
    replicates: usize,
    key: SampleKey,
    policy: &RuntimePolicy,
) -> Result<(ConditionalSamples, SamplerSummary)> {
    settings.validate()?;
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        draw_in_region(
            plan, population, modes, axes, settings, replicates, key, policy,
        )
    })?
}

#[allow(clippy::too_many_arguments)]
fn draw_in_region(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    modes: &BTreeMap<SubjectId, Vec<f64>>,
    axes: &[AxisBinding],
    settings: &SamplerSettings,
    replicates: usize,
    key: SampleKey,
    policy: &RuntimePolicy,
) -> Result<(ConditionalSamples, SamplerSummary)> {
    const WHAT: &str = "a covariate search's conditional samples (issue #365)";
    mantra_engine::reject_population_mixture_for_fitting(plan, WHAT)?;
    mantra_engine::reject_occasion_level_random_effects(plan, WHAT)?;
    mantra_engine::reject_group_level_random_effects(plan, WHAT)?;
    mantra_engine::reject_iov_lumped(plan, WHAT)?;
    mantra_engine::reject_frem_covariate_density(plan, WHAT)?;
    let whitening = subject_whitening(plan)?;
    let q = whitening.dimension();
    let solver = policy.generic_ode_solver;
    let run = format!("covariate_search/conditional/{}", key.iteration);
    let indices: Vec<usize> = (0..population.subjects.len()).collect();
    let drawn = mantra_exec::try_map(
        mantra_exec::Axis::Subject,
        &indices,
        |&i| -> Result<SubjectDraws> {
            let subject = &population.subjects[i];
            let name = |error: MantraError| {
                MantraError::Numerical(format!("subject {}: {error}", subject.subject.0))
            };
            let bound =
                mantra_engine::covariates::bind_subject_covariates(plan, subject).map_err(name)?;
            let bound = bound.as_ref().unwrap_or(plan);
            let typical = bound
                .evaluate_all_individual_parameters(&vec![0.0; q])
                .map_err(name)?;
            let location = axes
                .iter()
                .map(|axis| {
                    typical
                        .iter()
                        .find(|(id, _)| *id == axis.individual_parameter)
                        .map(|(_, value)| axis.chart.forward(*value))
                        .ok_or_else(|| {
                            MantraError::Validation(format!(
                                "the plan has no individual parameter `{}`",
                                axis.individual_parameter
                            ))
                        })
                })
                .collect::<Result<Vec<f64>>>()?;
            let start = modes
                .get(&subject.subject)
                .filter(|mode| mode.len() == q)
                .cloned()
                .unwrap_or_else(|| vec![0.0; q]);
            let mut chain =
                ConditionalChain::start(bound, subject, &whitening, start, solver).map_err(name)?;
            let mut samples = Vec::with_capacity(replicates);
            let sweeps = settings.burn_in_sweeps + replicates * settings.thinning;
            for sweep in 0..sweeps {
                let adapt = sweep < settings.burn_in_sweeps;
                let sweep_key = SweepKey {
                    seed: key.seed,
                    run: &run,
                    iteration: sweep,
                    chain: 0,
                };
                chain.sweep(
                    bound,
                    subject,
                    &whitening,
                    sweep_key,
                    &settings.sweep(adapt),
                    solver,
                );
                if adapt || !(sweep - settings.burn_in_sweeps + 1).is_multiple_of(settings.thinning)
                {
                    continue;
                }
                let eta = chain.eta(&whitening);
                samples.push(
                    axes.iter()
                        .zip(&location)
                        .map(|(axis, at)| at + axis.effect.map_or(0.0, |k| eta[k]))
                        .collect(),
                );
            }
            Ok(SubjectDraws {
                location,
                samples,
                counts: chain.counts,
                first_failure: chain.first_failure.clone(),
            })
        },
    )?;
    let mut summary = SamplerSummary {
        iteration: key.iteration,
        replicates,
        ..SamplerSummary::default()
    };
    let mut totals = [KernelCounts::default(); 3];
    let mut out = ConditionalSamples::default();
    for (subject, draws) in population.subjects.iter().zip(drawn) {
        for (total, counts) in totals.iter_mut().zip(&draws.counts) {
            total.add(counts);
        }
        if draws.counts.iter().any(|counts| counts.failed > 0) {
            summary
                .subjects_with_failed_proposals
                .push(subject.subject.0.clone());
        }
        if summary.first_failure.is_none() {
            summary.first_failure = draws
                .first_failure
                .map(|why| format!("subject {}: {why}", subject.subject.0));
        }
        out.location.push(draws.location);
        out.samples.push(draws.samples);
    }
    summary.failed_proposals = totals.iter().map(|counts| counts.failed).sum();
    summary.proposals = KERNELS
        .iter()
        .zip(totals)
        .map(|(kernel, counts)| ((*kernel).to_string(), counts))
        .collect();
    out.fixed_axes = axes.iter().map(|axis| axis.effect.is_none()).collect();
    out.sampler = Some(summary.clone());
    Ok((out, summary))
}
