//! `mantra qsp sensitivity` (issue #329, slice 4; `docs/qsp-vpop.md`): global sensitivity of a
//! protocol output over the model's chart coordinates, by the explorer's Morris or Saltelli
//! designs, with the output as the explorer's `supplied_quantity` evaluand. The target is one
//! experiment's endpoint at one of its declared output times, or one derived metric of that
//! experiment's scenario. The designs' measure is independent and uniform on the chart box:
//! a VPop's weights or a correlated measure are not representable in an exploration request,
//! and this command takes neither.

use crate::protocol::QspProtocol;
use crate::vp::{VpEvaluator, VpSimulation};
use mantra_engine::derived_metrics::{DerivedMetricRequest, MetricStatus};
use mantra_explore::{
    explore_surface_in_batches, EvaluandKind, Exploration, ExplorationReport, ExplorationRequest,
    ExploreOptions, Lineage, ObjectiveBatch, SurfaceContext,
};
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const QSP_SENSITIVITY_RESULT_SCHEMA: &str = "mantra.qsp-sensitivity-result/v1alpha1";

/// What the sensitivity is of.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProtocolTarget {
    /// An experiment's endpoint at one of its declared output times.
    Output {
        experiment: String,
        endpoint: String,
        time: f64,
    },
    /// A derived metric of an experiment's scenario: its value, or its time
    /// (`time_of_maximum`, `first_crossing`, ...). A non-`ok` status is a failed point.
    Metric {
        experiment: String,
        metric: String,
        time: bool,
    },
}

impl ProtocolTarget {
    /// The quantity's name, as the exploration reports it.
    pub fn name(&self) -> String {
        match self {
            Self::Output {
                experiment,
                endpoint,
                time,
            } => format!("protocol_output:{experiment}/{endpoint}@{time}"),
            Self::Metric {
                experiment,
                metric,
                time,
            } => format!(
                "derived_metric:{experiment}/{metric}{}",
                if *time { "@time" } else { "" }
            ),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QspSensitivityResult {
    pub schema_version: String,
    pub target: ProtocolTarget,
    pub quantity: String,
    pub protocol: String,
    pub model_semantic_hash: String,
    pub protocol_digest: String,
    pub exploration: ExplorationReport,
}

pub struct Sensitivity {
    pub result: QspSensitivityResult,
    pub exploration: Exploration,
}

/// Explores `target` over `exploration`'s design. Its one evaluand must be a
/// `supplied_quantity` named by the target (`ProtocolTarget::name`).
#[allow(clippy::too_many_arguments)]
pub fn sensitivity(
    package: &ModelPackage,
    protocol: &QspProtocol,
    exploration: &ExplorationRequest,
    target: &ProtocolTarget,
    metrics: Option<&DerivedMetricRequest>,
    policy: &RuntimePolicy,
    lineage: Lineage,
) -> Result<Sensitivity> {
    policy.validate()?;
    let name = target.name();
    let evaluand = exploration.evaluands.first();
    let named = evaluand.is_some_and(|e| {
        e.kind == EvaluandKind::SuppliedQuantity
            && e.supplied.as_ref().is_some_and(|s| s.name == name)
    });
    if !named {
        return Err(MantraError::Validation(format!(
            "a QSP sensitivity explores a supplied_quantity evaluand named `{name}`"
        )));
    }
    let experiment = match target {
        ProtocolTarget::Output {
            experiment,
            endpoint,
            time,
        } => {
            crate::cohort::check_declared_output(protocol, &name, experiment, endpoint, &[*time])?;
            experiment
        }
        ProtocolTarget::Metric {
            experiment, metric, ..
        } => {
            let Some(request) = metrics else {
                return Err(MantraError::Validation(format!(
                    "target `{name}` reads a derived metric and no metric request was given"
                )));
            };
            if !request.metrics.iter().any(|m| &m.id == metric) {
                return Err(MantraError::Validation(format!(
                    "the metric request has no metric `{metric}`"
                )));
            }
            if !protocol.experiments.iter().any(|e| &e.id == experiment) {
                return Err(MantraError::Validation(format!(
                    "target `{name}` reads experiment `{experiment}`, which the protocol does not \
                     declare"
                )));
            }
            experiment
        }
    };
    let evaluator = VpEvaluator::new(package, protocol, &[], policy.generic_ode_solver)?;
    let (anchor, labels) = evaluator.coordinates();
    let anchor = anchor.to_vec();
    let plan = evaluator.plan();
    let charts: Vec<String> = plan
        .fixed_parameter_ids
        .iter()
        .map(|id| {
            plan.model
                .parameters
                .iter()
                .find(|p| p.id == *id)
                .map_or("unknown", |p| p.domain.chart_name())
                .to_string()
        })
        .collect();
    let output = |simulation: VpSimulation, endpoint: &String, time: f64| match simulation {
        VpSimulation::Simulated { outputs } => outputs
            .iter()
            .find(|o| &o.experiment == experiment && &o.endpoint == endpoint)
            .and_then(|o| o.at(time))
            .ok_or_else(|| "the output was not simulated".to_string()),
        failed => Err(format!("{failed:?}")),
    };
    let objective = |c: &[f64]| -> std::result::Result<f64, String> {
        match target {
            ProtocolTarget::Output { endpoint, time, .. } => {
                output(evaluator.simulate_at_coordinates(c), endpoint, *time)
            }
            ProtocolTarget::Metric { metric, time, .. } => {
                let request = metrics.expect("checked");
                let sets = evaluator.metrics_at_coordinates(c, request, policy);
                let set = sets
                    .iter()
                    .find(|s| &s.experiment == experiment)
                    .expect("every experiment");
                if let Some(failure) = &set.failure {
                    return Err(failure.clone());
                }
                let result = set
                    .results
                    .iter()
                    .find(|r| &r.id == metric)
                    .ok_or_else(|| format!("no result for metric `{metric}`"))?;
                if result.status != MetricStatus::Ok {
                    return Err(format!("metric status {:?}", result.status));
                }
                let value = if *time { result.time } else { result.value };
                value.ok_or_else(|| "the metric reports no value".to_string())
            }
        }
    };
    let natural = |c: &[f64]| -> std::result::Result<Vec<f64>, String> {
        let candidate = plan
            .with_free_fixed_coordinates(c)
            .map_err(|error| error.to_string())?;
        Ok(candidate
            .fixed_parameter_ids
            .iter()
            .map(|id| {
                candidate
                    .model
                    .parameters
                    .iter()
                    .find(|p| p.id == *id)
                    .map_or(f64::NAN, |p| p.value)
            })
            .collect())
    };
    let context = SurfaceContext {
        anchor_kind: "model".into(),
        coordinate_labels: labels,
        natural_parameter_names: plan
            .fixed_parameter_ids
            .iter()
            .map(|id| id.0.clone())
            .collect(),
        anchor,
        charts,
        evaluand_description: format!(
            "{name}: the residual-free prediction of the protocol's compiled experiment at the \
             model's values with the axes' chart coordinates in place"
        ),
        gradient_objective: None,
        objective_name: Some(name.clone()),
        random_effect_treatment: "none: the model declares no random effect; one subject per \
                                  experiment"
            .into(),
        objective: &objective,
        blocks: None,
        natural: &natural,
        gradient: None,
        metric: None,
        metric_description: String::new(),
    };
    // An output's points are one batch at an installed back end (issue #480).
    let in_batches = |points: &[Vec<f64>]| {
        let ProtocolTarget::Output { endpoint, time, .. } = target else {
            unreachable!("only an output's points are batched");
        };
        mantra_exec::scope(policy.num_threads, || {
            evaluator.simulate_batch_at_coordinates(points, |_, s| output(s, endpoint, *time))
        })
        .and_then(|values| values)
        .map_err(|error| error.to_string())
    };
    let batch = match (mantra_engine::ode_batch::is_installed(), target) {
        (false, _) => None,
        (true, ProtocolTarget::Output { .. }) => {
            mantra_engine::ode_batch::check(plan, &policy.generic_ode_solver)?;
            Some(&in_batches as &ObjectiveBatch<'_>)
        }
        (true, ProtocolTarget::Metric { .. }) => {
            return Err(MantraError::Unsupported(format!(
                "`{name}` is a derived metric, whose reducer solves the model itself: a back end \
                 takes a protocol output's points only"
            )))
        }
    };
    let explored = explore_surface_in_batches(
        exploration,
        &context,
        lineage,
        &ExploreOptions {
            threads: policy.num_threads,
            ..ExploreOptions::default()
        },
        batch,
    )
    .map_err(MantraError::Validation)?;
    Ok(Sensitivity {
        result: QspSensitivityResult {
            schema_version: QSP_SENSITIVITY_RESULT_SCHEMA.into(),
            target: target.clone(),
            quantity: name,
            protocol: protocol.id.clone(),
            model_semantic_hash: evaluator.model_semantic_hash().into(),
            protocol_digest: evaluator.protocol_digest().into(),
            exploration: explored.report.clone(),
        },
        exploration: explored,
    })
}
