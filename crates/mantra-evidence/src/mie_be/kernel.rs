//! The MIE simulation kernel (issue #237): per parameter draw, every virtual subject's paired
//! test and reference metrics, and the draw's geometric mean of the paired ratios.
//!
//! The order of operations is the estimand's: each virtual subject's test and reference metric
//! pair under one draw, the log ratios reduced within the draw, and only then a distribution
//! across draws (`decision.rs`). Nothing is a metric of a mean curve, a ratio of means, or a pool
//! of subjects across draws.
//!
//! # Streams
//!
//! A virtual subject's effects are `KeyedRng(seed, "mie-be-v1", draw position, "virtual/<j>",
//! purpose)`: `mie_be/iiv` for its between-subject effects (read once and used under both
//! formulations: the pairing is structural), `mie_be/iov:<group>` for a shared occasion effect and
//! `mie_be/iov:<formulation>:<group>` for an independent one (`mie_be/period...` likewise). The key
//! names no thread, lane or chunk, so every result is bitwise independent of the thread count.

use mantra_engine::derived_metrics::report::{MetricResult, MetricStatus};
use mantra_engine::derived_metrics::request::{
    DerivedMetricRequest, EndpointTarget, PopulationSpec, TrajectorySpec,
};
use mantra_engine::derived_metrics::{evaluate_subject_metrics, SubjectLatent};
use mantra_engine::KeyedRng;
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_fit::EnsembleMember;
use mantra_model::{ExecutableModelPlan, RuntimePolicy, SemanticId};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::mie_be::counterfactual::Counterfactuals;
use crate::mie_be::request::{Formulation, IovPairing, MieBeRequest, SimulationTarget};

/// The run id every MIE stream is keyed under.
pub const STREAM_RUN: &str = "mie-be-v1";

/// One metric of one parameter draw.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricDraw {
    pub metric: String,
    /// `exp(mean_j(ln M^T_j - ln M^R_j))`, present only when every pair succeeded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gmr: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_gmr: Option<f64>,
    /// Virtual subjects (pairs) requested, successful and failed.
    pub pairs_requested: usize,
    pub pairs_successful: usize,
    pub pairs_failed: usize,
    /// The first failed pairs, each with its reason (at most ten).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<PairFailure>,
    /// Every pair's metric values, when the request asks for them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pairs: Option<Vec<SubjectPair>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PairFailure {
    pub virtual_subject: usize,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectPair {
    pub virtual_subject: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<f64>,
}

/// One parameter draw of the ensemble.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DrawResult {
    /// The draw's position in the ensemble (the stream key's index).
    pub draw: usize,
    /// The draw's index in the provider's report.
    pub source_draw: usize,
    /// The index of the model the draw is of in the report's `models` (one model in v1).
    pub model: usize,
    /// Why the draw has no plan, when it has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed: Option<String>,
    pub metrics: Vec<MetricDraw>,
}

/// One virtual subject's paired values by metric, or why it has none.
type SubjectOutcome =
    std::result::Result<Vec<(String, std::result::Result<(f64, f64), String>)>, String>;

/// One trajectory's metrics, evaluated together.
struct MetricGroup {
    request: DerivedMetricRequest,
}

fn metric_groups(request: &MieBeRequest) -> Vec<MetricGroup> {
    let mut groups: Vec<(
        TrajectorySpec,
        Vec<mantra_model::metric_contract::MetricSpec>,
    )> = Vec::new();
    for metric in &request.metrics {
        match groups
            .iter_mut()
            .find(|(trajectory, _)| trajectory == &metric.trajectory)
        {
            Some((_, specs)) => specs.push(metric.metric.clone()),
            None => groups.push((metric.trajectory.clone(), vec![metric.metric.clone()])),
        }
    }
    groups
        .into_iter()
        .map(|(trajectory, metrics)| MetricGroup {
            request: DerivedMetricRequest {
                frem_experiment: None,
                schema_version:
                    mantra_engine::derived_metrics::request::DERIVED_METRIC_REQUEST_SCHEMA.into(),
                target: EndpointTarget {
                    endpoint: SemanticId(request.endpoint.clone()),
                    scale: None,
                }
                .into(),
                trajectory,
                series: Vec::new(),
                metrics,
                population: PopulationSpec::Typical,
                numerics: request.numerics,
                summary: None,
                regimen: None,
            },
        })
        .collect()
}

/// The virtual subjects of a draw: one at zero effects for the typical target, `N` otherwise,
/// the `j`-th reading template subject `j mod templates`.
fn virtual_subjects(request: &MieBeRequest) -> usize {
    match request.target {
        SimulationTarget::Typical => 1,
        SimulationTarget::Population { virtual_subjects } => virtual_subjects,
    }
}

/// A virtual subject's effects under `formulation`.
#[allow(clippy::too_many_arguments)]
fn latent(
    plan: &ExecutableModelPlan,
    scenario: &mantra_data::SubjectEvents,
    request: &MieBeRequest,
    draw: usize,
    virtual_subject: usize,
    formulation: Formulation,
) -> Result<SubjectLatent> {
    let (occasion_groups, period_groups) = if plan.occasion_block.is_some() {
        let (schedule, period) =
            mantra_engine::occasions::build_subject_schedules_with_period(plan, scenario)?;
        (
            schedule.group_count(),
            period.as_ref().map_or(
                0,
                mantra_engine::occasions::SubjectPeriodSchedule::group_count,
            ),
        )
    } else {
        (0, 0)
    };
    let zeros = |width: usize, count: usize| vec![vec![0.0; width]; count];
    let SimulationTarget::Population { .. } = request.target else {
        return Ok(SubjectLatent {
            eta: vec![0.0; plan.eta_dimension()],
            occasion: zeros(plan.kappa_dimension(), occasion_groups),
            period: zeros(plan.period_dimension(), period_groups),
            ..SubjectLatent::default()
        });
    };
    let key = format!("virtual/{virtual_subject}");
    let stream = |purpose: &str| KeyedRng::new(request.seed, Some(STREAM_RUN), draw, &key, purpose);
    let eta = if plan.eta_dimension() > 0 {
        mantra_engine::simulate::sample_eta(plan.omega_lower()?, &mut stream("mie_be/iiv"))
    } else {
        Vec::new()
    };
    let pairing = if occasion_groups + period_groups > 0 {
        request.iov_pairing.ok_or_else(|| {
            MantraError::Validation(
                "the plan has occasion-level effects and the request declares no iov_pairing"
                    .into(),
            )
        })?
    } else {
        IovPairing::Zero
    };
    let tier = |lower: Option<Vec<Vec<f64>>>, width: usize, count: usize, label: &str| {
        (0..count)
            .map(|group| match (pairing, &lower) {
                (IovPairing::Zero, _) | (_, None) => vec![0.0; width],
                (IovPairing::Shared, Some(lower)) => mantra_engine::simulate::sample_eta(
                    lower,
                    &mut stream(&format!("mie_be/{label}:{group}")),
                ),
                (IovPairing::Independent, Some(lower)) => mantra_engine::simulate::sample_eta(
                    lower,
                    &mut stream(&format!("mie_be/{label}:{}:{group}", formulation.name())),
                ),
            })
            .collect::<Vec<_>>()
    };
    let pi = if occasion_groups > 0 && plan.kappa_dimension() > 0 {
        Some(plan.pi_lower()?.to_vec())
    } else {
        None
    };
    let rho = if period_groups > 0 && plan.period_dimension() > 0 {
        Some(plan.rho_lower()?.to_vec())
    } else {
        None
    };
    Ok(SubjectLatent {
        eta,
        occasion: tier(pi, plan.kappa_dimension(), occasion_groups, "iov"),
        period: tier(rho, plan.period_dimension(), period_groups, "period"),
        ..SubjectLatent::default()
    })
}

/// One formulation's metric values of one virtual subject, by metric name, or why there are none.
fn subject_metrics(
    plan: &ExecutableModelPlan,
    scenario: &mantra_data::SubjectEvents,
    latent: &SubjectLatent,
    groups: &[MetricGroup],
    policy: &RuntimePolicy,
) -> Vec<(String, std::result::Result<f64, String>)> {
    let mut values = Vec::new();
    for group in groups {
        match evaluate_subject_metrics(plan, scenario, latent, &group.request, policy) {
            Ok(results) => values.extend(results.into_iter().map(read_metric)),
            Err(error) => values.extend(
                group
                    .request
                    .metrics
                    .iter()
                    .map(|metric| (metric.id.clone(), Err(error.to_string()))),
            ),
        }
    }
    values
}

/// A metric's value where it is a positive finite number, its typed reason otherwise.
fn read_metric(result: MetricResult) -> (String, std::result::Result<f64, String>) {
    let value = match (result.status, result.value) {
        (MetricStatus::Ok, Some(value)) if value.is_finite() && value > 0.0 => Ok(value),
        (MetricStatus::Ok, Some(value)) => Err(format!(
            "the metric is {value}, not a positive finite number, and has no logarithm"
        )),
        (status, _) => Err(format!(
            "the metric's status is {status:?}{}",
            if result.certificate.termination_reason.is_empty() {
                String::new()
            } else {
                format!(" ({})", result.certificate.termination_reason)
            }
        )),
    };
    (result.id, value)
}

/// Every draw's result, in the ensemble's order.
pub fn run_kernel(
    request: &MieBeRequest,
    counterfactuals: &Counterfactuals,
    members: &[EnsembleMember],
    policy: &RuntimePolicy,
) -> Result<Vec<DrawResult>> {
    let groups = metric_groups(request);
    let subjects = virtual_subjects(request);
    let names: Vec<String> = request
        .metrics
        .iter()
        .map(|metric| metric.metric.id.clone())
        .collect();
    let order = policy.execution.reduction();
    mantra_exec::map_outer(Axis::Draw, policy.num_threads, members.len(), |draw| {
        let member = &members[draw];
        let plan = match &member.plan {
            Ok(plan) => plan,
            Err(reason) => {
                return DrawResult {
                    draw,
                    source_draw: member.source_draw,
                    model: 0,
                    failed: Some(reason.clone()),
                    metrics: names
                        .iter()
                        .map(|name| MetricDraw {
                            metric: name.clone(),
                            gmr: None,
                            log_gmr: None,
                            pairs_requested: subjects,
                            pairs_successful: 0,
                            pairs_failed: 0,
                            failures: Vec::new(),
                            pairs: None,
                        })
                        .collect(),
                };
            }
        };
        // Each virtual subject's pair, in subject order.
        let pairs: Vec<SubjectOutcome> =
            mantra_exec::map_indexed(Axis::Subject, subjects, |virtual_subject| {
                let template = virtual_subject % counterfactuals.templates();
                let mut sides = Vec::with_capacity(2);
                for formulation in [Formulation::Test, Formulation::Reference] {
                    let scenario = &counterfactuals.of(formulation).subjects[template];
                    let latent =
                        latent(plan, scenario, request, draw, virtual_subject, formulation)
                            .map_err(|error| error.to_string())?;
                    sides.push(subject_metrics(plan, scenario, &latent, &groups, policy));
                }
                let reference = sides.pop().expect("two sides");
                let test = sides.pop().expect("two sides");
                Ok(names
                    .iter()
                    .map(|name| {
                        let find = |side: &[(String, std::result::Result<f64, String>)]| {
                            side.iter()
                                .find(|(id, _)| id == name)
                                .map(|(_, value)| value.clone())
                                .unwrap_or_else(|| Err("the metric was not evaluated".into()))
                        };
                        let pair = match (find(&test), find(&reference)) {
                            (Ok(t), Ok(r)) => Ok((t, r)),
                            (Err(error), _) => Err(format!("test: {error}")),
                            (_, Err(error)) => Err(format!("reference: {error}")),
                        };
                        (name.clone(), pair)
                    })
                    .collect())
            });
        let metrics = names
            .iter()
            .enumerate()
            .map(|(index, name)| {
                let mut failures = Vec::new();
                let mut failed = 0usize;
                let mut successful = 0usize;
                let mut sum = Accumulator::new(order, 0.0);
                let mut values = Vec::new();
                for (virtual_subject, pair) in pairs.iter().enumerate() {
                    let pair = match pair {
                        Ok(metrics) => metrics[index].1.clone(),
                        Err(error) => Err(error.clone()),
                    };
                    match pair {
                        Ok((test, reference)) => {
                            successful += 1;
                            sum.add(
                                &(mantra_types::math::ln(test) - mantra_types::math::ln(reference)),
                            );
                            values.push(SubjectPair {
                                virtual_subject,
                                test: Some(test),
                                reference: Some(reference),
                            });
                        }
                        Err(reason) => {
                            failed += 1;
                            if failures.len() < 10 {
                                failures.push(PairFailure {
                                    virtual_subject,
                                    reason,
                                });
                            }
                            values.push(SubjectPair {
                                virtual_subject,
                                test: None,
                                reference: None,
                            });
                        }
                    }
                }
                // A one-sided or failed pair never enters a GMR: the draw has none for this
                // metric, and stays in its denominator.
                let log_gmr = (failed == 0).then(|| sum.finish() / subjects as f64);
                MetricDraw {
                    metric: name.clone(),
                    gmr: log_gmr.map(mantra_types::math::exp),
                    log_gmr,
                    pairs_requested: subjects,
                    pairs_successful: successful,
                    pairs_failed: failed,
                    failures,
                    pairs: request.report_subject_metrics.then_some(values),
                }
            })
            .collect();
        DrawResult {
            draw,
            source_draw: member.source_draw,
            model: 0,
            failed: None,
            metrics,
        }
    })
}
