//! `mantra qsp abc` (issue #329, slice 5, research; `docs/qsp-sbi.md`): one patient's
//! measurements calibrated by approximate Bayesian computation with sequential Monte Carlo,
//! the population Monte Carlo sampler of Beaumont, Cornuet, Marin and Robert (2009).
//!
//! The target is the posterior of the cohort axes given that the simulated outputs lie within a
//! tolerance of the observed ones under a declared distance, never the posterior given the data:
//! the law is named `ApproximateBayesianComputationPosterior` with its final tolerance and
//! distance. Its particles are a posterior sample of one patient, never prevalence weights of a
//! virtual population.
//!
//! Every generation's particles are drawn on keyed streams, one per `(generation, particle,
//! attempt)`, and each particle's attempts run in order on its own stream, so the result does not
//! depend on the threads. A proposal outside the prior's support is counted and never simulated;
//! a failed simulation is counted by its kind and never accepted.

use crate::cohort::{
    check_constraints, check_units, validate_axis, violations, AxisMeasure, CohortAxis,
    ParameterConstraint, SamplingChart,
};
use crate::compile::sha256_hex;
use crate::measurements::MeasuredRecord;
use crate::points::SOLVES_AT_ONCE;
use crate::protocol::QspProtocol;
use crate::request::InputDigests;
use crate::vp::{VpEvaluator, VpSimulation};
use crate::QspMeasurements;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const ABC_REQUEST_SCHEMA: &str = "mantra.qsp-abc-request/v1alpha1";
pub const ABC_REPORT_SCHEMA: &str = "mantra.qsp-abc-report/v1alpha1";
/// The law the particles are a sample of.
pub const ABC_POSTERIOR: &str = "ApproximateBayesianComputationPosterior";
const PARTICLE_PURPOSE: &str = "qsp_abc_particle";

/// The request: the prior (the axes' measures within their bounds and the constraints), the
/// distance, the tolerance schedule, the perturbation kernel, the particle count, the attempt
/// budget and the seed. Nothing is defaulted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AbcRequest {
    pub schema_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digests: Option<InputDigests>,
    /// The prior: each axis's measure restricted to its bounds, independently.
    pub axes: Vec<CohortAxis>,
    /// Joint constraints that restrict the prior's support.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<ParameterConstraint>,
    pub distance: AbcDistance,
    pub schedule: AbcSchedule,
    pub kernel: AbcKernel,
    pub particles: usize,
    /// The most proposals one particle of one generation may take; a particle that runs out
    /// ends the run at that generation.
    pub max_attempts_per_particle: usize,
    /// The levels of the posterior and posterior-predictive quantiles reported.
    pub levels: Vec<f64>,
    pub seed: u64,
}

/// The distance between the simulated and the observed records.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum AbcDistance {
    /// `sqrt(sum_r ((simulated_r - observed_r) / scale_e)^2)` over the observed records, `e`
    /// each record's endpoint; every scored endpoint declares its scale, in its unit.
    ScaledEuclidean { scales: BTreeMap<String, f64> },
}

/// The tolerances of the generations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum AbcSchedule {
    /// One generation per tolerance, strictly decreasing.
    Fixed { tolerances: Vec<f64> },
    /// Generation 0 draws the prior with no tolerance (every simulated proposal accepted); each
    /// later generation's tolerance is the weighted `alpha` quantile of the last generation's
    /// distances, never below `final_tolerance`. The run stops after `generations` generations
    /// (generation 0 included) or after the first generation at `final_tolerance`.
    Quantile {
        alpha: f64,
        generations: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        final_tolerance: Option<f64>,
    },
}

/// The perturbation kernel: a Gaussian in the axes' sampling charts (the logarithm for a
/// log-uniform or log-normal axis, the value otherwise) with `covariance_scale` times the last
/// generation's weighted covariance (Beaumont et al. take twice it).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum AbcKernel {
    Gaussian { covariance_scale: f64 },
}

/// How a run ended.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum AbcStatus {
    /// Every scheduled generation completed.
    Completed,
    /// A particle of `generation` ran out of attempts; the result is the last generation that
    /// completed (none if it was generation 0).
    AttemptsExhausted {
        generation: usize,
        particles_short: usize,
    },
}

/// One generation's counts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AbcGeneration {
    pub generation: usize,
    /// `None` for a quantile schedule's generation 0, which accepts every simulated proposal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
    pub proposals: usize,
    /// Proposals outside the prior's support, never simulated.
    pub outside_support: usize,
    pub simulated: usize,
    /// Failed simulations by kind (`solver_failed`, `output_failed`, `equilibrium_failed`).
    pub failed: BTreeMap<String, usize>,
    pub accepted: usize,
    pub completed: bool,
    /// `(sum w)^2 / sum w^2` of a completed generation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_sample_size: Option<f64>,
}

/// A particle of the final generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AbcParticle {
    /// The axes' values, in natural units, in the request's order.
    pub point: Vec<f64>,
    /// The normalized weight.
    pub weight: f64,
    pub distance: f64,
}

/// An axis's weighted posterior summary, in natural units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AbcAxisSummary {
    pub parameter: String,
    pub mean: f64,
    /// The weighted quantiles at the request's levels (the inverse weighted distribution
    /// function).
    pub quantiles: Vec<f64>,
}

/// A scored record's posterior predictive check: the observed value against the weighted
/// quantiles of the final particles' accepted simulations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AbcPredictiveCheck {
    pub experiment: String,
    pub endpoint: String,
    pub time: f64,
    pub observed: f64,
    pub quantiles: Vec<f64>,
}

/// The report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AbcReport {
    pub schema_version: String,
    pub law: String,
    pub request_digest: String,
    pub model_semantic_hash: String,
    pub protocol_digest: String,
    pub axes: Vec<String>,
    /// Records scored by the distance, and those carried and not scored, by state.
    pub scored_records: usize,
    pub unscored_records: BTreeMap<String, usize>,
    pub status: AbcStatus,
    pub generations: Vec<AbcGeneration>,
    /// Every simulation the run made.
    pub simulations: usize,
    /// The final completed generation's tolerance (`None` if none completed, or only a
    /// quantile schedule's generation 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_tolerance: Option<f64>,
    pub particles: Vec<AbcParticle>,
    pub levels: Vec<f64>,
    pub summaries: Vec<AbcAxisSummary>,
    pub predictive_checks: Vec<AbcPredictiveCheck>,
    pub notes: Vec<String>,
}

impl AbcRequest {
    pub fn validate(&self) -> Result<()> {
        let refuse = |message: String| Err(MantraError::Validation(message));
        if self.schema_version != ABC_REQUEST_SCHEMA {
            return refuse(format!(
                "ABC request schema `{}` is not {ABC_REQUEST_SCHEMA}",
                self.schema_version
            ));
        }
        if self.axes.is_empty() {
            return refuse("an ABC request declares at least one axis".into());
        }
        let mut seen = BTreeSet::new();
        for axis in &self.axes {
            if !seen.insert(axis.parameter.as_str()) {
                return refuse(format!("axis `{}` is declared twice", axis.parameter));
            }
            validate_axis(axis)?;
        }
        if self.particles < 2 {
            return refuse("an ABC request needs at least two particles".into());
        }
        if self.max_attempts_per_particle == 0 {
            return refuse("`max_attempts_per_particle` must be positive".into());
        }
        if self
            .levels
            .iter()
            .any(|p| !(p.is_finite() && (0.0..=1.0).contains(p)))
        {
            return refuse("every level must lie in [0, 1]".into());
        }
        let AbcDistance::ScaledEuclidean { scales } = &self.distance;
        if let Some((endpoint, scale)) = scales.iter().find(|(_, s)| !(s.is_finite() && **s > 0.0))
        {
            return refuse(format!(
                "the distance's scale of `{endpoint}` is {scale}; it must be positive and finite"
            ));
        }
        match &self.schedule {
            AbcSchedule::Fixed { tolerances } => {
                if tolerances.is_empty()
                    || tolerances.iter().any(|t| !(t.is_finite() && *t > 0.0))
                    || tolerances.windows(2).any(|w| w[1] >= w[0])
                {
                    return refuse(
                        "a fixed schedule's tolerances are positive, finite and strictly \
                         decreasing"
                            .into(),
                    );
                }
            }
            AbcSchedule::Quantile {
                alpha,
                generations,
                final_tolerance,
            } => {
                if !(alpha.is_finite() && *alpha > 0.0 && *alpha < 1.0) {
                    return refuse("a quantile schedule's `alpha` lies in (0, 1)".into());
                }
                if *generations < 2 {
                    return refuse(
                        "a quantile schedule runs at least two generations (generation 0 draws \
                         the prior)"
                            .into(),
                    );
                }
                if final_tolerance.is_some_and(|t| !(t.is_finite() && t > 0.0)) {
                    return refuse("`final_tolerance` must be positive and finite".into());
                }
            }
        }
        let AbcKernel::Gaussian { covariance_scale } = &self.kernel;
        if !(covariance_scale.is_finite() && *covariance_scale > 0.0) {
            return refuse("the kernel's `covariance_scale` must be positive and finite".into());
        }
        Ok(())
    }
}

/// A record the distance scores.
struct Scored {
    experiment: String,
    endpoint: String,
    time: f64,
    observed: f64,
    scale: f64,
}

fn scored_records(
    request: &AbcRequest,
    measurements: &QspMeasurements,
    evaluator: &VpEvaluator,
) -> Result<(Vec<Scored>, BTreeMap<String, usize>)> {
    let AbcDistance::ScaledEuclidean { scales } = &request.distance;
    let declared: BTreeSet<(String, String, u64)> = evaluator
        .declared_outputs()
        .into_iter()
        .map(|(e, p, t)| (e, p, t.to_bits()))
        .collect();
    let mut replicates: BTreeMap<&str, &str> = BTreeMap::new();
    let mut scored = Vec::new();
    let mut unscored: BTreeMap<String, usize> = BTreeMap::new();
    for row in &measurements.rows {
        if let Some(other) = replicates.insert(&row.experiment, row.replicate()) {
            if other != row.replicate() {
                return Err(MantraError::Validation(format!(
                    "experiment `{}` has replicates `{other}` and `{}`: ABC calibrates one \
                     patient, one replicate of each experiment",
                    row.experiment,
                    row.replicate()
                )));
            }
        }
        let observed = match &row.record {
            MeasuredRecord::Observation { value } => *value,
            MeasuredRecord::CensoredObservation { .. } => {
                return Err(MantraError::Unsupported(format!(
                    "a censored record of `{}` in `{}` at {}: the ABC distance is defined on \
                     observed values only",
                    row.endpoint, row.experiment, row.time
                )))
            }
            other => {
                *unscored.entry(other.state().into()).or_default() += 1;
                continue;
            }
        };
        if !declared.contains(&(
            row.experiment.clone(),
            row.endpoint.clone(),
            row.time.to_bits(),
        )) {
            return Err(MantraError::Validation(format!(
                "`{}` of `{}` at {} is not a declared output of the protocol",
                row.endpoint, row.experiment, row.time
            )));
        }
        let Some(scale) = scales.get(&row.endpoint) else {
            return Err(MantraError::Validation(format!(
                "the distance declares no scale for endpoint `{}`",
                row.endpoint
            )));
        };
        scored.push(Scored {
            experiment: row.experiment.clone(),
            endpoint: row.endpoint.clone(),
            time: row.time,
            observed,
            scale: *scale,
        });
    }
    if scored.is_empty() {
        return Err(MantraError::Validation(
            "the measurements hold no observed record to score".into(),
        ));
    }
    Ok((scored, unscored))
}

/// Each axis's chart: the logarithm or the value.
fn is_log(axis: &CohortAxis) -> bool {
    !matches!(
        axis.measure,
        AxisMeasure::Uniform {
            chart: SamplingChart::Natural
        }
    )
}

fn to_chart(axes: &[CohortAxis], point: &[f64]) -> Vec<f64> {
    axes.iter()
        .zip(point)
        .map(|(a, x)| if is_log(a) { math::ln(*x) } else { *x })
        .collect()
}

fn to_natural(axes: &[CohortAxis], chart: &[f64]) -> Vec<f64> {
    axes.iter()
        .zip(chart)
        .map(|(a, c)| if is_log(a) { math::exp(*c) } else { *c })
        .collect()
}

/// The prior's log density in the charts, up to a constant, for a point in its support.
fn log_prior(axes: &[CohortAxis], chart: &[f64]) -> f64 {
    axes.iter()
        .zip(chart)
        .map(|(axis, c)| match &axis.measure {
            AxisMeasure::Uniform { .. } => 0.0,
            AxisMeasure::LogNormal { median, sd_log } => {
                let z = (c - math::ln(*median)) / sd_log;
                -0.5 * z * z
            }
        })
        .sum()
}

/// A generation's particles in the charts, their normalized weights and what each simulated.
struct Population {
    chart: Vec<Vec<f64>>,
    weights: Vec<f64>,
    distances: Vec<f64>,
    simulated: Vec<Vec<f64>>,
}

enum ParticleOutcome {
    Accepted {
        chart: Vec<f64>,
        distance: f64,
        simulated: Vec<f64>,
        counts: Counts,
    },
    Exhausted {
        counts: Counts,
    },
}

#[derive(Default, Clone)]
struct Counts {
    proposals: usize,
    outside_support: usize,
    simulated: usize,
    failed: BTreeMap<String, usize>,
}

impl Counts {
    fn add(&mut self, other: &Counts) {
        self.proposals += other.proposals;
        self.outside_support += other.outside_support;
        self.simulated += other.simulated;
        for (k, v) in &other.failed {
            *self.failed.entry(k.clone()).or_default() += v;
        }
    }
}

/// The kernel's lower factor: `covariance_scale` times the population's weighted covariance.
fn kernel_factor(population: &Population, scale: f64) -> Result<Vec<Vec<f64>>> {
    let d = population.chart[0].len();
    let mut mean = vec![0.0; d];
    for (c, w) in population.chart.iter().zip(&population.weights) {
        for (m, x) in mean.iter_mut().zip(c) {
            *m += w * x;
        }
    }
    let mut covariance = vec![vec![0.0; d]; d];
    for (c, w) in population.chart.iter().zip(&population.weights) {
        for i in 0..d {
            for j in 0..d {
                covariance[i][j] += scale * w * (c[i] - mean[i]) * (c[j] - mean[j]);
            }
        }
    }
    mantra_model::cholesky(&covariance).map_err(|_| {
        MantraError::Validation(
            "the particles' weighted covariance is not positive definite: the population has \
             collapsed onto fewer dimensions than the axes, so the Gaussian kernel is undefined"
                .into(),
        )
    })
}

/// `-0.5 |L^-1 (x - y)|^2`.
fn log_kernel(lower: &[Vec<f64>], x: &[f64], y: &[f64]) -> f64 {
    let d = x.len();
    let mut z = vec![0.0; d];
    let mut sum = 0.0;
    for i in 0..d {
        let mut v = x[i] - y[i];
        for k in 0..i {
            v -= lower[i][k] * z[k];
        }
        z[i] = v / lower[i][i];
        sum += z[i] * z[i];
    }
    -0.5 * sum
}

fn effective_sample_size(weights: &[f64]) -> f64 {
    let total: f64 = weights.iter().sum();
    let squares: f64 = weights.iter().map(|w| w * w).sum();
    total * total / squares
}

/// Runs ABC-SMC.
pub fn run(
    package: &ModelPackage,
    protocol: &QspProtocol,
    measurements: &QspMeasurements,
    request: &AbcRequest,
    policy: &RuntimePolicy,
) -> Result<AbcReport> {
    policy.validate()?;
    request.validate()?;
    let axes: Vec<String> = request.axes.iter().map(|a| a.parameter.clone()).collect();
    let evaluator = VpEvaluator::new(package, protocol, &axes, policy.generic_ode_solver)?;
    check_units(&request.axes, &evaluator)?;
    let plan = package.compile()?;
    check_constraints(&request.axes, &request.constraints, &plan, &evaluator)?;
    let (scored, unscored) = scored_records(request, measurements, &evaluator)?;
    mantra_engine::ode_batch::check(evaluator.plan(), &policy.generic_ode_solver)?;
    let AbcKernel::Gaussian { covariance_scale } = request.kernel;

    let tolerance_of = |generation: usize, last: Option<&Population>| -> Option<f64> {
        match &request.schedule {
            AbcSchedule::Fixed { tolerances } => Some(tolerances[generation]),
            AbcSchedule::Quantile {
                alpha,
                final_tolerance,
                ..
            } => last.map(|population| {
                let q = mantra_types::quantile::weighted_inverse_cdf(
                    &population.distances,
                    &population.weights,
                    *alpha,
                )
                .expect("finite distances and weights");
                final_tolerance.map_or(q, |f| q.max(f))
            }),
        }
    };
    let scheduled = match &request.schedule {
        AbcSchedule::Fixed { tolerances } => tolerances.len(),
        AbcSchedule::Quantile { generations, .. } => *generations,
    };

    let mut generations = Vec::new();
    let mut last: Option<Population> = None;
    let mut status = AbcStatus::Completed;
    let mut simulations = 0;
    let mut last_tolerance = None;
    for generation in 0..scheduled {
        let tolerance = tolerance_of(generation, last.as_ref());
        let lower = match &last {
            Some(population) => Some(kernel_factor(population, covariance_scale)?),
            None => None,
        };
        let sampler = Sampler {
            request,
            plan: &plan,
            evaluator: &evaluator,
            scored: &scored,
            generation,
            tolerance,
            last: last.as_ref().zip(lower.as_ref()),
        };
        let outcomes = if mantra_engine::ode_batch::is_installed() {
            mantra_exec::scope(policy.num_threads, || sampler.in_rounds(SOLVES_AT_ONCE))??
        } else {
            mantra_exec::map_outer(
                mantra_exec::Axis::Draw,
                policy.num_threads,
                request.particles,
                |particle| sampler.particle(particle),
            )?
        };
        let mut counts = Counts::default();
        let mut short = 0;
        let mut accepted = Vec::new();
        for outcome in outcomes {
            match outcome {
                ParticleOutcome::Accepted {
                    chart,
                    distance,
                    simulated,
                    counts: c,
                } => {
                    counts.add(&c);
                    accepted.push((chart, distance, simulated));
                }
                ParticleOutcome::Exhausted { counts: c } => {
                    counts.add(&c);
                    short += 1;
                }
            }
        }
        simulations += counts.simulated;
        let mut record = AbcGeneration {
            generation,
            tolerance,
            proposals: counts.proposals,
            outside_support: counts.outside_support,
            simulated: counts.simulated,
            failed: counts.failed,
            accepted: accepted.len(),
            completed: short == 0,
            effective_sample_size: None,
        };
        if short > 0 {
            generations.push(record);
            status = AbcStatus::AttemptsExhausted {
                generation,
                particles_short: short,
            };
            break;
        }
        let weights = match (&last, &lower) {
            (Some(population), Some(lower)) => {
                let log_weights: Vec<f64> = accepted
                    .iter()
                    .map(|(chart, _, _)| {
                        let terms: Vec<f64> = population
                            .chart
                            .iter()
                            .zip(&population.weights)
                            .map(|(c, w)| math::ln(*w) + log_kernel(lower, chart, c))
                            .collect();
                        log_prior(&request.axes, chart) - math::log_sum_exp(&terms)
                    })
                    .collect();
                let total = math::log_sum_exp(&log_weights);
                log_weights
                    .iter()
                    .map(|w| math::exp(w - total))
                    .collect::<Vec<_>>()
            }
            _ => vec![1.0 / accepted.len() as f64; accepted.len()],
        };
        record.effective_sample_size = Some(effective_sample_size(&weights));
        generations.push(record);
        last_tolerance = tolerance;
        let reached_final = matches!(
            (&request.schedule, tolerance),
            (AbcSchedule::Quantile { final_tolerance: Some(f), .. }, Some(t)) if t <= *f
        );
        last = Some(Population {
            chart: accepted.iter().map(|a| a.0.clone()).collect(),
            distances: accepted.iter().map(|a| a.1).collect(),
            simulated: accepted.into_iter().map(|a| a.2).collect(),
            weights,
        });
        if reached_final {
            break;
        }
    }

    let mut particles = Vec::new();
    let mut summaries = Vec::new();
    let mut predictive_checks = Vec::new();
    if let Some(population) = &last {
        let points: Vec<Vec<f64>> = population
            .chart
            .iter()
            .map(|c| to_natural(&request.axes, c))
            .collect();
        for ((point, weight), distance) in points
            .iter()
            .zip(&population.weights)
            .zip(&population.distances)
        {
            particles.push(AbcParticle {
                point: point.clone(),
                weight: *weight,
                distance: *distance,
            });
        }
        let quantiles = |values: &[f64]| -> Vec<f64> {
            request
                .levels
                .iter()
                .map(|p| {
                    mantra_types::quantile::weighted_inverse_cdf(values, &population.weights, *p)
                        .expect("finite values and weights")
                })
                .collect()
        };
        for (k, axis) in request.axes.iter().enumerate() {
            let values: Vec<f64> = points.iter().map(|p| p[k]).collect();
            summaries.push(AbcAxisSummary {
                parameter: axis.parameter.clone(),
                mean: values
                    .iter()
                    .zip(&population.weights)
                    .map(|(v, w)| v * w)
                    .sum(),
                quantiles: quantiles(&values),
            });
        }
        for (r, record) in scored.iter().enumerate() {
            let values: Vec<f64> = population.simulated.iter().map(|s| s[r]).collect();
            predictive_checks.push(AbcPredictiveCheck {
                experiment: record.experiment.clone(),
                endpoint: record.endpoint.clone(),
                time: record.time,
                observed: record.observed,
                quantiles: quantiles(&values),
            });
        }
    }
    let notes = vec![
        format!(
            "{ABC_POSTERIOR}: the posterior of the axes given that the simulated records lie \
             within the final tolerance of the observed ones under the declared distance; it is \
             not the posterior given the data, which it approaches only as the tolerance shrinks"
        ),
        "the particles are one patient's posterior sample, never prevalence weights of a virtual \
         population"
            .into(),
    ];
    Ok(AbcReport {
        schema_version: ABC_REPORT_SCHEMA.into(),
        law: ABC_POSTERIOR.into(),
        request_digest: sha256_hex(
            &serde_json::to_vec(request).map_err(|e| MantraError::Serialization(e.to_string()))?,
        ),
        model_semantic_hash: evaluator.model_semantic_hash().into(),
        protocol_digest: evaluator.protocol_digest().into(),
        axes,
        scored_records: scored.len(),
        unscored_records: unscored,
        status,
        generations,
        simulations,
        final_tolerance: last.as_ref().and(last_tolerance),
        particles,
        levels: request.levels.clone(),
        summaries,
        predictive_checks,
        notes,
    })
}

/// What one simulated proposal gave: its distance and scored records, or its failure's kind.
type Reading = std::result::Result<(f64, Vec<f64>), String>;

/// One generation's sampler: each particle's proposals in order on its own streams until one is
/// accepted or the attempts run out.
struct Sampler<'a> {
    request: &'a AbcRequest,
    plan: &'a mantra_model::ExecutableModelPlan,
    evaluator: &'a VpEvaluator,
    scored: &'a [Scored],
    generation: usize,
    tolerance: Option<f64>,
    last: Option<(&'a Population, &'a Vec<Vec<f64>>)>,
}

impl Sampler<'_> {
    /// A particle's proposals one after another, each simulated before the next is drawn.
    fn particle(&self, particle: usize) -> ParticleOutcome {
        let mut counts = Counts::default();
        for attempt in 0..self.request.max_attempts_per_particle {
            let point = self.propose(particle, attempt);
            let accepted = self.judge(&mut counts, point, |point| {
                self.read(self.evaluator.simulate(point))
            });
            if let Some((chart, distance, simulated)) = accepted {
                return ParticleOutcome::Accepted {
                    chart,
                    distance,
                    simulated,
                    counts,
                };
            }
        }
        ParticleOutcome::Exhausted { counts }
    }

    /// Every particle's outcome, its proposals simulated in batches at the installed back end. A
    /// round draws ahead, twice as many attempts of each particle still running as the round
    /// before, and reads them in the particle's own order: a proposal past the accepted one is
    /// neither read nor counted, and each has its own stream, so the outcomes are
    /// [`Self::particle`]'s.
    fn in_rounds(&self, solves_at_once: usize) -> Result<Vec<ParticleOutcome>> {
        use mantra_exec::Axis;
        let attempts = self.request.max_attempts_per_particle;
        let points_at_once = solves_at_once / self.evaluator.experiments_simulated().max(1);
        let mut outcomes: Vec<Option<ParticleOutcome>> = Vec::new();
        outcomes.resize_with(self.request.particles, || None);
        let mut running: Vec<(usize, Counts)> = (0..self.request.particles)
            .map(|particle| (particle, Counts::default()))
            .collect();
        let (mut next, mut ahead) = (0, 1);
        while !running.is_empty() && next < attempts {
            let round = ahead
                .min((points_at_once / running.len()).max(1))
                .min(attempts - next);
            let drawn = mantra_exec::map_indexed(Axis::Draw, running.len() * round, |k| {
                self.propose(running[k / round].0, next + k % round)
            });
            let points: Vec<Vec<f64>> = drawn.iter().flatten().cloned().collect();
            let mut readings = self
                .evaluator
                .simulate_batch(&points, solves_at_once, |_, simulation| {
                    self.read(simulation)
                })?
                .into_iter();
            let mut drawn = drawn.into_iter();
            running.retain_mut(|(particle, counts)| {
                let mut accepted = None;
                for point in drawn.by_ref().take(round) {
                    let reading = point
                        .is_some()
                        .then(|| readings.next().expect("one per simulated proposal"));
                    if accepted.is_none() {
                        accepted = self.judge(counts, point, |_| reading.expect("simulated"));
                    }
                }
                let Some((chart, distance, simulated)) = accepted else {
                    return true;
                };
                outcomes[*particle] = Some(ParticleOutcome::Accepted {
                    chart,
                    distance,
                    simulated,
                    counts: std::mem::take(counts),
                });
                false
            });
            next += round;
            ahead = ahead.saturating_mul(2);
        }
        for (particle, counts) in running {
            outcomes[particle] = Some(ParticleOutcome::Exhausted { counts });
        }
        Ok(outcomes
            .into_iter()
            .map(|outcome| outcome.expect("accepted or exhausted"))
            .collect())
    }

    /// Counts one proposal, and gives it back in the charts where it is accepted.
    fn judge(
        &self,
        counts: &mut Counts,
        point: Option<Vec<f64>>,
        read: impl FnOnce(&[f64]) -> Reading,
    ) -> Option<(Vec<f64>, f64, Vec<f64>)> {
        counts.proposals += 1;
        let Some(point) = point else {
            counts.outside_support += 1;
            return None;
        };
        counts.simulated += 1;
        match read(&point) {
            Err(kind) => {
                *counts.failed.entry(kind).or_default() += 1;
                None
            }
            Ok((distance, simulated)) => self
                .tolerance
                .is_none_or(|t| distance <= t)
                .then(|| (to_chart(&self.request.axes, &point), distance, simulated)),
        }
    }

    /// One proposal, or `None` outside the prior's support.
    fn propose(&self, particle: usize, attempt: usize) -> Option<Vec<f64>> {
        let request = self.request;
        let generation = self.generation;
        let mut rng = mantra_engine::rng::KeyedRng::new(
            request.seed,
            Some("qsp_abc"),
            particle,
            &format!("{generation}/{attempt}"),
            PARTICLE_PURPOSE,
        );
        let point = match self.last {
            None => crate::cohort::draw_from(&request.axes, &mut rng),
            Some((population, lower)) => {
                // An ancestor by its weight, then the Gaussian perturbation in the charts.
                let u = rng.sample_uniform();
                let mut cumulative = 0.0;
                let mut ancestor = population.weights.len() - 1;
                for (j, w) in population.weights.iter().enumerate() {
                    cumulative += w;
                    if u <= cumulative {
                        ancestor = j;
                        break;
                    }
                }
                let z = rng.sample_standard_normal_vector(lower.len());
                let centre = &population.chart[ancestor];
                let chart: Vec<f64> = (0..lower.len())
                    .map(|i| centre[i] + (0..=i).map(|k| lower[i][k] * z[k]).sum::<f64>())
                    .collect();
                to_natural(&request.axes, &chart)
            }
        };
        let inside = point.iter().all(|v| v.is_finite())
            && violations(&request.axes, &request.constraints, self.plan, &point).is_empty();
        inside.then_some(point)
    }

    /// The distance of a simulation's scored records from the observed ones.
    fn read(&self, simulation: VpSimulation) -> Reading {
        let outputs = match simulation {
            VpSimulation::Simulated { outputs } => outputs,
            failed => return Err(crate::cohort::failed_status(failed).key().to_string()),
        };
        let simulated: Vec<f64> = self
            .scored
            .iter()
            .map(|s| {
                outputs
                    .iter()
                    .find(|o| o.experiment == s.experiment && o.endpoint == s.endpoint)
                    .and_then(|o| o.at(s.time))
                    .expect("a declared output")
            })
            .collect();
        let distance = self
            .scored
            .iter()
            .zip(&simulated)
            .map(|(s, v)| {
                let r = (v - s.observed) / s.scale;
                r * r
            })
            .sum::<f64>()
            .sqrt();
        Ok((distance, simulated))
    }
}
