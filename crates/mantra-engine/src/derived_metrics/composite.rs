//! Derived metrics of a composite item score (issue #422, `docs/composite-scores.md`).
//!
//! A composite score is defined at assessment times, where each item is a record of its own
//! endpoint, so it has no continuous trajectory: a `continuous_prediction` is refused by name. On
//! a schedule, each item endpoint's prediction is read through its own kernel sampler and its law
//! resolved at the realisation's effects, and at each time
//!
//! * `sampled_prediction` reduces the score's expectation `E[T(t) | effects]`, computed from the
//!   score's law (never the score of the items' expected values, which is another quantity for any
//!   score that is not affine);
//! * `observed_outcome` draws every item from its law on the realisation's noise stream (one
//!   uniform per item and time, items in declared order within a time) and reduces the realised
//!   score, a trajectory_value reference reading the expectation;
//! * `probability_of_condition` is the score law's exact tail, and on a series that is an absolute
//!   change from a `trajectory_value` reference, the exact law of the realised change: both visits
//!   are scored under the same effects and are independent given them, which the model's records
//!   are.
//!
//! The reduction itself is the sampled-schedule one, unchanged. Decision sensitivities are not
//! built for a composite score: a decision-seeded plan is refused by name.

use std::collections::BTreeMap;

use crate::composite_score::{item_law, score_law, ItemLaw, ScoreBudget, ScoreLaw, ScoreMethod};
use crate::derived_metrics::extended::is_extended;
use crate::derived_metrics::probability::{CompositeTails, TailSource};
use crate::derived_metrics::probe::AnalysisProbeSide;
use crate::derived_metrics::report::{MetricResult, MetricStatus};
use crate::derived_metrics::request::{
    CompositeTarget, DerivedMetricRequest, MetricKind, ReferenceSpec, SeriesTransform,
    TrajectorySpec,
};
use crate::derived_metrics::series::{Bounded, SampledContext, SampledSeries};
use crate::derived_metrics::trajectory::{
    reduce_samples, sampled_inputs, segments_for, validate_schedule, KernelSampler, LevelEffects,
    NoiseCounts,
};
use crate::rng::KeyedRng;
use mantra_data::SubjectEvents;
use mantra_model::score_definition::{CompiledScore, ItemValue, ScoreValue};
use mantra_model::{ExecutableModelPlan, ResidualError, RuntimePolicy};
use mantra_types::{MantraError, Result};

/// The purpose a declared Monte Carlo score law's stream is keyed by.
pub(crate) const SCORE_LAW_PURPOSE: &str = "derived_metrics:composite_score_law";

/// Compiles the target's score against `model`, refusing by name what a composite score's items
/// cannot be read from: a record law that is not a per-record law of its own (a hidden-Markov or
/// aggregate endpoint, an observed-lag chain, a density that reads the record's clock).
pub(crate) fn compile(
    model: &ExecutableModelPlan,
    target: &CompositeTarget,
) -> Result<CompiledScore> {
    let score = target
        .composite
        .compile(model)
        .map_err(MantraError::Validation)?;
    for item in &score.items {
        let endpoint = &model.endpoints[item.endpoint_index];
        let refuse = |why: &str| {
            Err(MantraError::Unsupported(format!(
                "composite score `{}` item `{}` (endpoint `{}`): {why}, so its records are not \
                 independent given the effects and the score has no law here",
                score.definition.id.0, item.id, item.endpoint
            )))
        };
        if crate::hidden_markov::is_subject_scored(model.endpoint_residual(item.endpoint_index)) {
            return refuse(
                "its records are scored with their subject (a hidden-Markov path or a distance to \
the curve), not one by one",
            );
        }
        if endpoint.reads_observed_lag {
            return refuse("an observed-lag likelihood reads the previous observation");
        }
        if !endpoint.summary_statistic_ids.is_empty()
            || matches!(&endpoint.residual, ResidualError::Custom(c) if c.aggregate.is_some())
        {
            return refuse("an aggregate record summarizes an underlying sample");
        }
        if matches!(&endpoint.residual, ResidualError::Custom(c) if c.density_reads_clocks()) {
            return refuse(
                "the density reads the record's clock, which a metric time does not carry",
            );
        }
    }
    Ok(score)
}

/// Every metric of a composite-score request on one scenario.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate(
    model: &ExecutableModelPlan,
    scenario: &SubjectEvents,
    eta: &[f64],
    request: &DerivedMetricRequest,
    target: &CompositeTarget,
    policy: &RuntimePolicy,
    noise: Option<&mut KeyedRng>,
    levels: &LevelEffects,
    cuts: &[f64],
) -> Result<Vec<MetricResult>> {
    if model.decision_seeds.is_some() {
        return Err(MantraError::Unsupported(
            "decision sensitivities of a composite score are not built: the score's law is \
             exact in its items' predictions, but no decision gradient is propagated through it"
                .into(),
        ));
    }
    let score = compile(model, target)?;
    let (times, interpolation, event_side, observed) = match &request.trajectory {
        TrajectorySpec::ContinuousPrediction { .. } => {
            return Err(MantraError::Unsupported(format!(
                "composite score `{}`: a composite score is defined at assessment times, where \
                 each item is a record, and has no continuous trajectory; use sampled_prediction \
                 or observed_outcome",
                score.definition.id.0
            )))
        }
        TrajectorySpec::SampledPrediction {
            times,
            interpolation,
            event_side,
        } => (times, *interpolation, *event_side, false),
        TrajectorySpec::ObservedOutcome {
            times,
            interpolation,
            event_side,
            censoring,
            ..
        } => {
            if censoring.is_some() {
                return Err(MantraError::Unsupported(format!(
                    "composite score `{}`: reporting-limit censoring of an observed_outcome is \
                     declared on one endpoint's values; a score's items are scored by category",
                    score.definition.id.0
                )));
            }
            (times, *interpolation, *event_side, true)
        }
    };
    let kind = if observed {
        "observed_outcome"
    } else {
        "sampled_prediction"
    };
    let side = validate_schedule(times, event_side, cuts, kind)?;
    let points: Vec<(f64, AnalysisProbeSide)> = times.iter().map(|&t| (t, side)).collect();
    // Each item endpoint's predictions at the schedule, and its law resolved at the effects.
    let mut predictions: Vec<Vec<f64>> = Vec::with_capacity(score.items.len());
    let mut residuals: Vec<ResidualError> = Vec::with_capacity(score.items.len());
    let mut evaluations = 0;
    for item in &score.items {
        let mut sampler = KernelSampler {
            model,
            scenario,
            eta,
            solver: policy.generic_ode_solver,
            endpoint: model.endpoints[item.endpoint_index].id.clone(),
            endpoint_index: item.endpoint_index,
            factor: 1.0,
            segments: segments_for(&request.trajectory, cuts)?,
            evaluations: 0,
            track: false,
            phase_cuts: Vec::new(),
            cache: Default::default(),
            levels: levels.clone(),
            horizon: crate::derived_metrics::trajectory::event_horizon(model, &request.trajectory),
        };
        predictions.push(sampler.read(&points)?);
        evaluations += sampler.evaluations;
        residuals.push(
            model
                .resolved_endpoint_residual(item.endpoint_index, eta, &levels.group)?
                .into_owned(),
        );
    }
    let budget = ScoreBudget {
        enumeration_limit: target
            .enumeration_limit
            .unwrap_or(ScoreBudget::default().enumeration_limit),
        monte_carlo_draws: target.monte_carlo.map(|m| m.draws),
    };
    let mut laws: Vec<(f64, ScoreLaw)> = Vec::with_capacity(times.len());
    let mut items_at: Vec<Vec<ItemLaw>> = Vec::with_capacity(times.len());
    let mut exact = true;
    for (k, &time) in times.iter().enumerate() {
        let items: Vec<ItemLaw> = score
            .items
            .iter()
            .zip(&residuals)
            .zip(&predictions)
            .map(|((item, residual), p)| item_law(item, residual, p[k]))
            .collect::<Result<_>>()?;
        let mut rng = target
            .monte_carlo
            .map(|m| KeyedRng::new(m.seed, None, k, &scenario.subject.0, SCORE_LAW_PURPOSE));
        let (law, method) = score_law(&score, &items, budget, rng.as_mut())?;
        exact &= !matches!(method, ScoreMethod::MonteCarlo { .. });
        laws.push((time, law));
        items_at.push(items);
    }
    let expected: Vec<(f64, f64)> = laws.iter().map(|(t, law)| (*t, law.mean())).collect();
    let samples: Vec<(f64, f64)> = if observed {
        let rng = noise.ok_or_else(|| {
            MantraError::Validation("observed_outcome needs a residual-noise stream".into())
        })?;
        let mut drawn = Vec::with_capacity(times.len());
        for (&time, items) in times.iter().zip(&items_at) {
            let values: Vec<ItemValue> = score
                .items
                .iter()
                .zip(items)
                .map(|(item, law)| {
                    ItemValue::Value(item.categories[law.draw(rng.sample_uniform())].value)
                })
                .collect();
            match score.evaluate(&values).map_err(MantraError::Numerical)? {
                ScoreValue::Complete(value) => drawn.push((time, value)),
                other => {
                    return Err(MantraError::Numerical(format!(
                        "a drawn assessment of every item scored as {other:?}"
                    )))
                }
            }
        }
        drawn
    } else {
        expected.clone()
    };
    let changes = responder_changes(request);
    let extended = if request.metrics.iter().any(is_extended) {
        let slot = SampledSeries {
            times: times.clone(),
            values: samples.iter().map(|s| Ok(Bounded::known(s.1))).collect(),
            shortened: vec![false; times.len()],
        };
        let probability = request
            .metrics
            .iter()
            .any(|m| matches!(m.kind, MetricKind::ProbabilityOfCondition { .. }))
            .then_some(TailSource::Composite(CompositeTails {
                laws,
                changes,
                exact,
            }));
        Some(sampled_inputs(
            &request.series,
            slot,
            SampledContext {
                scenario,
                predictions: &expected,
                observed,
                interpolation,
            },
            &request.numerics,
            probability,
        )?)
    } else {
        None
    };
    let mut results = reduce_samples(
        &samples,
        times,
        &request.metrics,
        interpolation,
        &request.numerics,
        cuts,
        evaluations,
        observed.then_some(NoiseCounts {
            censored: 0,
            non_positive: samples.iter().filter(|s| s.1 <= 0.0).count(),
        }),
        None,
        None,
        extended.as_ref(),
    )?;
    if !exact {
        for result in &mut results {
            if result.status == MetricStatus::Ok {
                result.certificate.termination_reason = format!(
                    "{}:{}",
                    result.certificate.termination_reason,
                    crate::derived_metrics::probability::MONTE_CARLO_SCORE_BASIS
                );
            }
        }
    }
    Ok(results)
}

/// The declared series a responder condition may name: an absolute change of the score itself
/// from a `trajectory_value` reference, by id, with its reference time and direction.
fn responder_changes(
    request: &DerivedMetricRequest,
) -> BTreeMap<String, (f64, crate::derived_metrics::request::ChangeDirection)> {
    request
        .series
        .iter()
        .filter(|spec| spec.source.is_none())
        .filter_map(|spec| match &spec.transform {
            SeriesTransform::AbsoluteChangeFromReference {
                reference: ReferenceSpec::TrajectoryValue { time, .. },
                direction,
            } => Some((spec.id.clone(), (*time, *direction))),
            _ => None,
        })
        .collect()
}
