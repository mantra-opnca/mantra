//! The joint-model route (issue #338): PK, biomarker and event are endpoints of one fitted
//! package, and the g-formula is simulation under each constant level with the latent exposure
//! drawn from the fitted model.
//!
//! The fitted joint model's estimates are written into the declared intervention package by
//! `mantra_model::estimate_transfer` (every parameter and covariance cell by id; a target the fit
//! does not hold is refused), the package is compiled, and for each subject, draw and level the
//! random effects are `L z` with `L` the fitted covariance's Cholesky factor
//! (`ExecutableModelPlan::omega_lower`) and `z` standard normal from
//! `KeyedRng(seed, run_id, draw, subject, "causal_er/joint_latent/<grid>")`, the same `z` under
//! every level. The event endpoint's hazard is integrated along the solve over each grid interval
//! by `endpoint_window_integral`, and the cumulative risk at a boundary is `1 - exp(-H)`. No
//! discrete-time hazard is fit and no conditional mode is plugged in: a draw's exposure follows
//! from its own random effects through the fitted model.

use crate::exposure::ExposureModel;
use crate::gcomp::{contrast, curves, Keys, SubjectPaths};
use crate::positivity;
use crate::report::*;
use crate::request::{Arm, CausalErRequest, IntervalGrid, JointModelRoute};
use crate::run::{
    count, excluded_failures, intervention_result, person_interval_rows, table_for, table_summary,
    GridEstimate,
};
use mantra_data::{EventKind, EventRecord, SegmentedPopulation, SeriesValue, SubjectEvents};
use mantra_engine::derived_metrics::endpoint_window_integral;
use mantra_engine::rng::KeyedRng;
use mantra_model::estimate_transfer::{transfer_estimates, EstimateTransferRequest, Unmatched};
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};
use std::collections::BTreeMap;

/// Source row of the exposure covariate record this module writes.
const SYNTHETIC_ROW: usize = (1 << 40) + 7;

pub fn key_layout(keys: &Keys) -> String {
    format!(
        "KeyedRng(seed={}, run_id={:?}, replicate=draw k, subject=subject id, purpose='{}'); one \
standard normal per random effect, eta = L z with L the fitted covariance's Cholesky factor; the \
level is not in the key",
        keys.seed, keys.run_id, keys.purpose
    )
}

/// The intervention package with the fitted joint model's estimates written in, compiled.
pub fn fitted_intervention_plan(
    intervention: &ModelPackage,
    fitted_model: &mantra_model::ScientificModel,
) -> Result<ExecutableModelPlan> {
    let source = serde_json::to_value(fitted_model)
        .map_err(|e| MantraError::Serialization(e.to_string()))?;
    let document = serde_json::to_value(intervention)
        .map_err(|e| MantraError::Serialization(e.to_string()))?;
    let request = EstimateTransferRequest {
        mappings: BTreeMap::new(),
        only: None,
        unmatched: Unmatched::Refuse,
    };
    let outcome = transfer_estimates(&source, document, &request).map_err(|e| {
        MantraError::Validation(format!(
            "the joint route could not write the fitted joint model's estimates into the \
intervention package: {e:?}"
        ))
    })?;
    let package = load_model_package(&outcome.bytes)?.package;
    let plan = package.compile()?;
    if plan.occasion_block.is_some() {
        return Err(MantraError::Unsupported(
            "the joint route simulates single-level plans only; the intervention package declares \
an occasion level"
                .into(),
        ));
    }
    Ok(plan)
}

/// The subject's events under level `e`: its covariate records, the exposure covariate replaced.
fn events_under(
    subject: &SubjectEvents,
    exposure_covariate: &str,
    level: f64,
    time: f64,
) -> SubjectEvents {
    let mut events: Vec<EventRecord> = subject
        .events
        .iter()
        .filter(|r| {
            matches!(&r.event, EventKind::CovariateValue { covariate, .. }
                if covariate != exposure_covariate)
        })
        .cloned()
        .collect();
    let template = events.first().cloned();
    let mut record = match template {
        Some(t) => t,
        None => EventRecord {
            subject: subject.subject.clone(),
            time,
            order: None,
            source_row: SYNTHETIC_ROW,
            endpoint: None,
            nominal_time: None,
            record_values: BTreeMap::new(),
            event: EventKind::CovariateValue {
                covariate: exposure_covariate.to_string(),
                value: None,
                missing: None,
            },
        },
    };
    record.time = time;
    record.order = None;
    record.source_row = SYNTHETIC_ROW;
    record.endpoint = None;
    record.event = EventKind::CovariateValue {
        covariate: exposure_covariate.to_string(),
        value: Some(SeriesValue::Number(level)),
        missing: None,
    };
    events.push(record);
    events.sort_by(|a, b| {
        a.time
            .total_cmp(&b.time)
            .then(a.source_row.cmp(&b.source_row))
    });
    SubjectEvents {
        subject: subject.subject.clone(),
        events,
    }
}

/// The joint route's estimate on one grid.
#[allow(clippy::too_many_arguments)]
pub(crate) fn estimate_grid(
    request: &CausalErRequest,
    route: &JointModelRoute,
    grid: &IntervalGrid,
    population: &SegmentedPopulation,
    exposure: &ExposureModel<'_>,
    intervention: &ModelPackage,
    fitted_model: &mantra_model::ScientificModel,
    policy: &RuntimePolicy,
    run_id: Option<String>,
) -> Result<GridEstimate> {
    let order = policy.execution.reduction();
    let table = table_for(request, grid, population, exposure)?;
    let plan = fitted_intervention_plan(intervention, fitted_model)?;
    let endpoint_index = plan.endpoint_index(Some(&route.event_endpoint))?;
    let Some(event) = &plan.endpoints[endpoint_index].time_to_event else {
        return Err(MantraError::Unsupported(format!(
            "the joint route integrates a hazard: endpoint '{}' of the intervention package is \
not a time_to_event endpoint, and no other likelihood kind is taken as the event",
            route.event_endpoint.0
        )));
    };
    if event.reads_records() || event.causes.is_some() {
        return Err(MantraError::Unsupported(format!(
            "the joint route's risk is that of one event from the start of its intervals: endpoint \
'{}' declares an event process (a delayed entry, risk gaps, recurrence, assessments or competing \
causes, issue #401), whose risk under an intervention is a different estimand",
            route.event_endpoint.0
        )));
    }
    let lower: Vec<Vec<f64>> = plan.omega_lower()?.to_vec();
    let d = plan.eta_dimension();
    if lower.len() != d {
        return Err(MantraError::Validation(format!(
            "the intervention package's covariance factor is {}x{} for {d} random effects",
            lower.len(),
            lower.len()
        )));
    }
    let levels: Vec<f64> = request.estimand.interventions.levels.clone();
    let arms = request.arms();
    let draws = request.numerics.draws_per_subject;
    let n = grid.intervals();
    let keys = Keys {
        seed: request.numerics.seed,
        run_id,
        purpose: format!("causal_er/joint_latent/{}", grid.id),
    };
    let target: Vec<&crate::table::SubjectHistory> = table.subjects.iter().collect();
    let simulated = mantra_exec::map(mantra_exec::Axis::Subject, &target, |subject| {
        let events = &population.subjects[subject.index];
        let mut risk = vec![Vec::with_capacity(draws); levels.len()];
        let mut assigned = vec![vec![Vec::with_capacity(draws); n]; levels.len()];
        let mut integrals = 0;
        for k in 0..draws {
            let mut rng = KeyedRng::new(
                keys.seed,
                keys.run_id.as_deref(),
                k,
                &subject.id,
                &keys.purpose,
            );
            let z: Vec<f64> = (0..d).map(|_| rng.sample_standard_normal()).collect();
            let eta: Vec<f64> = (0..d)
                .map(|i| (0..=i).map(|j| lower[i][j] * z[j]).sum())
                .collect();
            for (l, level) in levels.iter().enumerate() {
                let under = events_under(events, &route.exposure_covariate, *level, grid.start(0));
                let mut cumulative = 0.0;
                let mut path = Vec::with_capacity(n);
                for (i, assigned_at) in assigned[l].iter_mut().enumerate() {
                    integrals += 1;
                    let metric = endpoint_window_integral(
                        &plan,
                        &under,
                        &eta,
                        policy,
                        &route.event_endpoint,
                        endpoint_index,
                        grid.start(i),
                        grid.end(i),
                    )?;
                    let h = match metric.value {
                        Some(v) if v.is_finite() && v >= 0.0 => v,
                        Some(v) => {
                            return Err(MantraError::Numerical(format!(
                                "subject {} draw {k} level {level}: the hazard integral over \
interval {} is {v}",
                                subject.id,
                                i + 1
                            )))
                        }
                        None => {
                            return Err(MantraError::Numerical(format!(
                                "subject {} draw {k} level {level}: the hazard integral over \
interval {}'s status is {:?}",
                                subject.id,
                                i + 1,
                                metric.status
                            )))
                        }
                    };
                    cumulative += h;
                    path.push(1.0 - mantra_types::math::exp(-cumulative));
                    assigned_at.push(*level);
                }
                risk[l].push(path);
            }
        }
        Ok::<_, MantraError>(SubjectPaths {
            risk,
            competing: None,
            first_mediator: vec![vec![Vec::new(); n]; levels.len()],
            assigned_exposure: assigned,
            fired: vec![vec![0; n]; levels.len()],
            floored: Vec::new(),
            draws,
            exposure_integrals: integrals,
        })
    });
    let mut paths = Vec::new();
    let mut failures = excluded_failures(&table, &grid.id);
    let mut trajectory_failures = 0;
    for (subject, outcome) in target.iter().zip(simulated) {
        match outcome {
            Ok(p) => paths.push(p),
            Err(error) => {
                trajectory_failures += 1;
                failures.push(SubjectFailure {
                    grid: grid.id.clone(),
                    subject: subject.id.clone(),
                    stage: "trajectory".into(),
                    reason: error.to_string(),
                });
            }
        }
    }
    if paths.is_empty() {
        let first = failures
            .iter()
            .find(|f| f.stage == "trajectory")
            .map(|f| format!("; subject {}: {}", f.subject, f.reason))
            .unwrap_or_default();
        return Err(MantraError::Numerical(format!(
            "no subject of grid '{}' could be simulated under the joint route ({} of {} failed{first})",
            grid.id,
            trajectory_failures,
            target.len(),
        )));
    }
    let level_curves = curves(&paths, levels.len(), n, order);
    let curve: Vec<InterventionResult> = arms
        .iter()
        .zip(&level_curves)
        .map(|(arm, c)| intervention_result(arm, &c.cumulative_risk, None, c.mc_standard_error))
        .collect();
    let index = |arm: &Arm| arms.iter().position(|a| a == arm).expect("validated arm");
    let contrasts = request
        .estimand
        .contrasts
        .iter()
        .map(|c| {
            let (difference, se) = contrast(&paths, index(&c.from), index(&c.to), n, order);
            ContrastResult {
                from: c.from.clone(),
                to: c.to.clone(),
                risk_difference: difference,
                mc_standard_error: se,
                interval: None,
                influence_curve: None,
            }
        })
        .collect();
    let positivity = positivity::diagnose(&table, &paths, &arms, &request.positivity);
    let analysis = GridAnalysis {
        grid: grid.id.clone(),
        boundaries: grid.boundaries.clone(),
        table: table_summary(
            population,
            &table,
            paths.len(),
            exposure.unconverged_modes(&table),
            BTreeMap::new(),
            None,
        ),
        nuisance_fits: Vec::new(),
        curve,
        contrasts,
        positivity,
        regimes: Vec::new(),
        dropout_sensitivity: Vec::new(),
        doubly_robust: None,
        rows: request
            .outputs
            .person_interval_rows
            .then(|| person_interval_rows(&table, false)),
    };
    Ok(GridEstimate {
        analysis,
        floors: Vec::new(),
        failures,
        trajectories: count(target.len(), trajectory_failures),
    })
}
