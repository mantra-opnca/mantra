//! Simulated summaries: each arm's individuals drawn from its declared law and the plan's
//! covariances, observed with residual error, and averaged; and each subject with individual
//! records observed the same way. The generator of `mantra aggregate simulate`, never a patient
//! reconstruction: the individuals are discarded and only what the arm would have reported is
//! kept.

use crate::coordinates::image;
use crate::population::{write_covariate, Arm, Data};
use crate::request::{CovariateScale, Sampling};
use mantra_data::declared_values::SeriesValue;
use mantra_data::{EventKind, SubjectEvents};
use mantra_engine::covariates::bind_subject_covariates;
use mantra_engine::{
    simulate_subject, simulate_subject_with_group, variance_joint_derivatives, KeyedRng,
};
use mantra_exec::Axis;
use mantra_model::{ExecutableModelPlan, ResidualError, RuntimePolicy};
use mantra_types::{math, MantraError, Result};
use std::collections::BTreeMap;

const RUN: &str = "aggregate-simulate-v1";

/// One simulated value, by the record it replaces.
#[derive(Debug, Clone, PartialEq)]
pub struct Simulated {
    pub subject: String,
    pub source_row: usize,
    pub value: f64,
}

fn observed(residual: &ResidualError, prediction: f64, z: f64) -> Result<f64> {
    match residual {
        ResidualError::Custom(_) => Err(MantraError::Validation(
            "aggregation: a custom likelihood has no declared reported-scale mean".into(),
        )),
        ResidualError::LogNormal { sigma_log } => Ok(prediction * math::exp(sigma_log * z)),
        _ => {
            let (variance, _, _) = variance_joint_derivatives(residual, prediction);
            Ok(prediction + math::powf(variance, 0.5) * z)
        }
    }
}

/// Each tier's effects for a path of labels, drawn once per label.
fn group_effects(
    plan: &ExecutableModelPlan,
    path: &[String],
    seed: u64,
    replicate: usize,
) -> Result<Vec<f64>> {
    let mut effects = Vec::with_capacity(plan.group_dimension());
    for (tier, compiled) in plan.group_chain.iter().enumerate() {
        let lower = plan.sigma_group_lower(tier)?;
        let mut rng = KeyedRng::new(
            seed,
            Some(RUN),
            replicate,
            &format!("tier/{}/{}", compiled.covariate.0, path[tier]),
            "group",
        );
        let z: Vec<f64> = (0..lower.len())
            .map(|_| rng.sample_standard_normal())
            .collect();
        effects.extend(image(lower, &z));
    }
    Ok(effects)
}

fn predictions(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    group: &[f64],
    policy: &RuntimePolicy,
) -> Result<BTreeMap<usize, f64>> {
    let bound = bind_subject_covariates(plan, subject)?;
    let bound = bound.as_ref().unwrap_or(plan);
    let predictions = if group.is_empty() {
        simulate_subject(bound, subject, eta, policy.generic_ode_solver)?
    } else {
        simulate_subject_with_group(bound, subject, eta, group, policy.generic_ode_solver)?
    };
    Ok(predictions
        .into_iter()
        .map(|prediction| (prediction.source_row, prediction.prediction))
        .collect())
}

fn arm(
    plan: &ExecutableModelPlan,
    arm: &Arm,
    policy: &RuntimePolicy,
    seed: u64,
    replicate: usize,
) -> Result<Vec<Simulated>> {
    if arm.n.fract() != 0.0 {
        return Err(MantraError::Validation(format!(
            "arm '{}': a sample size of {} is not a number of individuals",
            arm.subject, arm.n
        )));
    }
    let n = arm.n as usize;
    let group = group_effects(plan, &arm.path, seed, replicate)?;
    let omega = if plan.eta_dimension() > 0 {
        plan.omega_lower()?.to_vec()
    } else {
        Vec::new()
    };
    let mut totals = vec![0.0; arm.records.len()];
    for individual in 0..n {
        let mut rng = KeyedRng::new(
            seed,
            Some(RUN),
            replicate,
            &arm.subject,
            &format!("individual/{individual}"),
        );
        // A roster's components are its individuals, taken in turn; a population's are drawn.
        let position = match arm.sampling {
            Sampling::FixedRoster => (individual as f64 + 0.5) / n as f64,
            Sampling::RandomPopulation => rng.sample_uniform(),
        };
        let mut cumulative = 0.0;
        let mut chosen = arm.components.len() - 1;
        for (index, component) in arm.components.iter().enumerate() {
            cumulative += component.weight;
            if position < cumulative {
                chosen = index;
                break;
            }
        }
        let component = &arm.components[chosen];
        let mut subject = arm.template.clone();
        for (id, level) in &component.levels {
            write_covariate(&mut subject, id, SeriesValue::Level(level.clone()));
        }
        for (id, value) in &component.fixed {
            write_covariate(&mut subject, id, SeriesValue::Number(*value));
        }
        if let Some(normal) = &component.normal {
            let u: Vec<f64> = (0..normal.ids.len())
                .map(|_| rng.sample_standard_normal())
                .collect();
            let moved = image(&normal.lower, &u);
            for (j, id) in normal.ids.iter().enumerate() {
                let located = normal.mean[j] + moved[j];
                let value = match normal.scales[j] {
                    CovariateScale::Identity => located,
                    CovariateScale::Log => math::exp(located),
                };
                write_covariate(&mut subject, &id.0, SeriesValue::Number(value));
            }
        }
        let w: Vec<f64> = (0..omega.len())
            .map(|_| rng.sample_standard_normal())
            .collect();
        let eta = image(&omega, &w);
        let predicted = predictions(plan, &subject, &eta, &group, policy)?;
        for (t, record) in arm.records.iter().enumerate() {
            // Over a window the individual is observed once, at a time drawn by the weights.
            let position = rng.sample_uniform();
            let mut cumulative = 0.0;
            let mut row = record.readings[record.readings.len() - 1].0;
            for (candidate, weight) in &record.readings {
                cumulative += weight;
                if position < cumulative {
                    row = *candidate;
                    break;
                }
            }
            let prediction = *predicted.get(&row).ok_or_else(|| {
                MantraError::Validation(format!(
                    "arm '{}': the model gave no prediction at source row {row}",
                    arm.subject
                ))
            })?;
            totals[t] += observed(
                plan.endpoint_residual(record.endpoint),
                prediction,
                rng.sample_standard_normal(),
            )?;
        }
    }
    Ok(arm
        .records
        .iter()
        .zip(totals)
        .map(|(record, total)| Simulated {
            subject: arm.subject.clone(),
            source_row: record.source_row,
            value: total / arm.n,
        })
        .collect())
}

fn individual(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    path: &[String],
    policy: &RuntimePolicy,
    seed: u64,
    replicate: usize,
) -> Result<Vec<Simulated>> {
    let name = &subject.subject.0;
    let group = group_effects(plan, path, seed, replicate)?;
    let mut rng = KeyedRng::new(seed, Some(RUN), replicate, name, "subject");
    let eta = if plan.eta_dimension() > 0 {
        let lower = plan.omega_lower()?;
        let w: Vec<f64> = (0..lower.len())
            .map(|_| rng.sample_standard_normal())
            .collect();
        image(lower, &w)
    } else {
        Vec::new()
    };
    let predicted = predictions(plan, subject, &eta, &group, policy)?;
    let mut simulated = Vec::new();
    for record in &subject.events {
        if !matches!(record.event, EventKind::Observation { .. }) {
            continue;
        }
        let endpoint = match &record.endpoint {
            None => 0,
            Some(id) => plan
                .endpoints
                .iter()
                .position(|endpoint| endpoint.id == *id)
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "subject '{name}': unknown endpoint '{}'",
                        id.0
                    ))
                })?,
        };
        let prediction = *predicted.get(&record.source_row).ok_or_else(|| {
            MantraError::Validation(format!(
                "subject '{name}': the model gave no prediction at source row {}",
                record.source_row
            ))
        })?;
        simulated.push(Simulated {
            subject: name.clone(),
            source_row: record.source_row,
            value: observed(
                plan.endpoint_residual(endpoint),
                prediction,
                rng.sample_standard_normal(),
            )?,
        });
    }
    Ok(simulated)
}

/// Every arm's simulated means and every individual subject's simulated observations, in the
/// data's order. A censored or otherwise non-plain individual record keeps its value.
pub fn simulate(
    plan: &ExecutableModelPlan,
    data: &Data,
    policy: &RuntimePolicy,
    seed: u64,
    replicate: usize,
) -> Result<Vec<Simulated>> {
    let units = data.arms.len() + data.individuals.len();
    let outcomes = mantra_exec::map_outer(Axis::Subject, policy.num_threads, units, |index| {
        if index < data.arms.len() {
            arm(plan, &data.arms[index], policy, seed, replicate)
        } else {
            let own = &data.individuals[index - data.arms.len()];
            individual(plan, &own.subject, &own.path, policy, seed, replicate)
        }
    })?;
    let mut simulated = Vec::new();
    for outcome in outcomes {
        simulated.extend(outcome?);
    }
    Ok(simulated)
}
