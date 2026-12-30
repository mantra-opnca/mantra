//! Each observed record of an endpoint against its subject's predicted curve.

use std::borrow::Cow;

use mantra_data::{CanonicalEventUnits, EventKind, SegmentedPopulation, SubjectEvents};
use mantra_engine::geometric::{
    is_knot, refuse_unresolved, with_curve_knots, with_knots_on, Curve, Foot, GeometricScales,
    KnotInterval, Law,
};
use mantra_engine::{Prediction, PredictionRecordState};
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_model::{
    geometric_distance, CustomSupport, ExecutableModelPlan, LikelihoodFamily, ModelPackage,
    ResidualError, RuntimePolicy,
};
use mantra_types::{math, MantraError, Result, SemanticId, Unit};

use crate::fit::{minimize, MinimumDistance, MINIMUM_DISTANCE_OBJECTIVE, NOT_A_LIKELIHOOD};
use crate::report::{
    FootPoint, GeometricFailure, GeometricRecord, GeometricResidualReport, Loss, Metric,
    ProjectionStatus, RecordCounts, RecordLaw, GEOMETRIC_RESIDUAL_REPORT_SCHEMA,
};
use crate::request::{GeometricResidualRequest, Geometry, MinimumDistanceFit, RandomEffects};

/// What the analysis reads: a package with its compiled plan, the events with the units they are
/// in, and the runtime policy.
pub struct Inputs<'a> {
    pub package: &'a ModelPackage,
    pub plan: &'a ExecutableModelPlan,
    pub population: &'a SegmentedPopulation,
    pub units: &'a CanonicalEventUnits,
    pub request: &'a GeometricResidualRequest,
    pub policy: &'a RuntimePolicy,
}

/// The request's geometry against the plan.
pub(crate) struct Resolved {
    pub endpoint: usize,
    pub id: SemanticId,
    pub scales: GeometricScales,
    pub start: f64,
    pub end: f64,
    pub dispersion: Option<f64>,
    time_unit: Unit,
    response_unit: Unit,
    response_unit_verified: bool,
}

impl Resolved {
    pub(crate) fn has_knots(&self, subject: &SubjectEvents) -> bool {
        subject
            .events
            .iter()
            .any(|r| is_knot(r.source_row) && r.endpoint.as_ref() == Some(&self.id))
    }
}

fn invalid<T>(why: String) -> Result<T> {
    Err(MantraError::Validation(why))
}

fn unsupported<T>(why: String) -> Result<T> {
    Err(MantraError::Unsupported(why))
}

/// Refuses an endpoint whose prediction is not a value of the response: a distance to it would
/// compare two different things.
fn check_continuous(id: &SemanticId, residual: &ResidualError) -> Result<()> {
    let ResidualError::Custom(custom) = residual else {
        return Ok(());
    };
    match custom.family {
        LikelihoodFamily::GeometricDistance => Ok(()),
        LikelihoodFamily::UserDefined
            if custom.declared_support != Some(CustomSupport::Discrete) =>
        {
            Ok(())
        }
        family => unsupported(format!(
            "endpoint {}: a distance to the predicted curve needs a prediction that is a value of \
             the response, which a {} likelihood's need not be",
            id.0,
            family.name()
        )),
    }
}

fn resolve(inputs: &Inputs<'_>) -> Result<Resolved> {
    let (plan, request) = (inputs.plan, inputs.request);
    let id = &request.endpoint;
    let Some(endpoint) = plan.endpoints.iter().position(|e| &e.id == id) else {
        let known: Vec<&str> = plan.endpoints.iter().map(|e| e.id.0.as_str()).collect();
        return invalid(format!(
            "endpoint {}: the model has no such endpoint, only {}",
            id.0,
            known.join(", ")
        ));
    };
    let compiled = &plan.endpoints[endpoint];
    check_continuous(id, &compiled.residual)?;
    geometric_distance::refuse_no_single_curve(plan, id)?;
    if plan.population_mixture.is_some() {
        return unsupported(format!(
            "endpoint {}: a population mixture gives a subject one curve in each class",
            id.0
        ));
    }
    let authored = plan.model.endpoints.iter().find(|e| &e.id == id);
    let declared_unit = authored.and_then(|e| e.unit.clone());
    let own = geometric_distance::of(&compiled.residual);
    let (geometry, time_unit, response_unit, dispersion) = match (&request.geometry, own) {
        (Geometry::Model, None) => {
            return invalid(format!(
                "geometry: endpoint {} does not declare a geometric_distance likelihood to take \
                 the scales from; declare them here",
                id.0
            ))
        }
        (Geometry::Declared { .. }, Some(_)) => {
            return invalid(format!(
                "geometry: endpoint {} declares its own geometric_distance; ask for `model`",
                id.0
            ))
        }
        (Geometry::Model, Some(own)) => {
            let Some(mantra_model::ObservationLikelihood::GeometricDistance {
                interval,
                response_scale,
                ..
            }) = authored.map(|e| &e.likelihood)
            else {
                return invalid(format!("endpoint {}: its declaration was not found", id.0));
            };
            let ResidualError::Custom(custom) = &compiled.residual else {
                unreachable!("only a custom likelihood carries a distance law")
            };
            (
                own.clone(),
                interval.unit.clone(),
                response_scale.unit.clone(),
                custom.parameter_values.first().copied(),
            )
        }
        (
            Geometry::Declared {
                time_scale,
                response_scale,
                interval,
                dispersion,
            },
            None,
        ) => (
            geometric_distance::compile(time_scale, response_scale, interval)?,
            interval.unit.clone(),
            response_scale.unit.clone(),
            *dispersion,
        ),
    };
    let definitions = mantra_engine::unit_boundary::boundary_definitions(plan, None)?;
    let same = |what: &str, given: &str, found: &str, of: &str| -> Result<()> {
        let (a, b) = (definitions.signature(given)?, definitions.signature(found)?);
        if a.agrees(&b, 1e-12) {
            return Ok(());
        }
        invalid(format!(
            "geometry: the {what} is in `{given}` and {of} in `{found}`; no conversion is inserted"
        ))
    };
    same(
        "time scale",
        &time_unit.symbol,
        &inputs.units.time,
        "the events' times are",
    )?;
    if let Some(unit) = &declared_unit {
        same(
            "response scale",
            &response_unit.symbol,
            &unit.symbol,
            "the endpoint is",
        )?;
    }
    Ok(Resolved {
        endpoint,
        id: id.clone(),
        scales: GeometricScales {
            time: geometry.time_scale,
            response: geometry.response_scale,
        },
        start: geometry.start,
        end: geometry.end,
        dispersion,
        time_unit,
        response_unit,
        response_unit_verified: declared_unit.is_some(),
    })
}

/// The population with the endpoint's knots, which a `geometric_distance` endpoint's events may
/// already carry.
fn knotted<'a>(
    inputs: &'a Inputs<'_>,
    geometry: &Resolved,
) -> Result<Cow<'a, SegmentedPopulation>> {
    let population = with_curve_knots(&inputs.plan.model, inputs.population)?;
    if inputs.request.geometry == Geometry::Model {
        return Ok(population);
    }
    let interval = KnotInterval {
        endpoint: &geometry.id,
        start: geometry.start,
        end: geometry.end,
    };
    with_knots_on(&population, inputs.plan.endpoints.len() > 1, &[interval]).map(Cow::Owned)
}

fn free_coordinates(plan: &ExecutableModelPlan, fit: &MinimumDistanceFit) -> Result<Vec<usize>> {
    fit.estimate
        .iter()
        .map(|id| {
            plan.fixed_parameter_ids
                .iter()
                .position(|known| known == id)
                .map_or_else(
                    || {
                        invalid(format!(
                            "minimum_distance_fit: {} is not a structural parameter of the model",
                            id.0
                        ))
                    },
                    Ok,
                )
        })
        .collect()
}

/// One subject's part of the report.
#[derive(Default)]
struct SubjectPart {
    records: Vec<GeometricRecord>,
    counts: RecordCounts,
    failures: Vec<GeometricFailure>,
}

/// Runs `inputs.request`.
pub fn geometric_residuals(inputs: &Inputs<'_>) -> Result<GeometricResidualReport> {
    inputs.request.validate()?;
    inputs.policy.validate()?;
    let geometry = resolve(inputs)?;
    let effects = inputs.plan.eta_ids.len();
    if inputs.request.random_effects == RandomEffects::ConditionalMode && effects == 0 {
        return invalid(
            "random_effects: the model has none, so there is no conditional mode; ask for `zero`"
                .into(),
        );
    }
    let population = knotted(inputs, &geometry)?;
    let (fit, fitted) = match &inputs.request.minimum_distance_fit {
        None => (None, None),
        Some(request) => {
            let objective = MinimumDistance {
                plan: inputs.plan,
                population: &population,
                geometry: &geometry,
                policy: inputs.policy,
                free: free_coordinates(inputs.plan, request)?,
                base: inputs.plan.fixed_coordinates(),
            };
            let (result, plan) = minimize(objective, request)?;
            (Some(result), Some(plan))
        }
    };
    let plan = fitted.as_ref().unwrap_or(inputs.plan);
    let indices: Vec<usize> = (0..population.subjects.len()).collect();
    let parts = mantra_exec::scope(inputs.policy.num_threads, || {
        mantra_exec::map(Axis::Subject, &indices, |&k| {
            subject_part(inputs, &geometry, plan, &population.subjects[k])
        })
    })?;
    let mut counts = RecordCounts::default();
    let (mut records, mut failures) = (Vec::new(), Vec::new());
    for part in parts {
        counts.observed += part.counts.observed;
        counts.measured += part.counts.measured;
        counts.missing += part.counts.missing;
        counts.excluded += part.counts.excluded;
        counts.ties += part.counts.ties;
        records.extend(part.records);
        failures.extend(part.failures);
    }
    let sum = (counts.measured == counts.observed).then(|| {
        let mut sum = Accumulator::scalar(inputs.policy.execution.reduction());
        for record in &records {
            sum.add(&(record.distance * record.distance));
        }
        sum.finish()
    });
    Ok(GeometricResidualReport {
        schema_version: GEOMETRIC_RESIDUAL_REPORT_SCHEMA.into(),
        model_semantic_hash: inputs.package.semantic_hash()?,
        request: inputs.request.clone(),
        metric: Metric {
            time_scale: geometry.scales.time,
            response_scale: geometry.scales.response,
            interval_start: geometry.start,
            interval_end: geometry.end,
            time_unit: geometry.time_unit.clone(),
            response_unit: geometry.response_unit.clone(),
            response_unit_verified: geometry.response_unit_verified,
            dispersion: geometry.dispersion,
            support: "every real response at the record's fixed time".into(),
            signed_distance: "the distance with the sign of observation minus prediction at the \
                              record's time"
                .into(),
        },
        random_effects: match inputs.request.random_effects {
            RandomEffects::Zero => "zero".into(),
            RandomEffects::ConditionalMode => {
                "each subject's conditional mode under the model's own likelihood".into()
            }
        },
        records,
        counts,
        loss: Loss {
            objective: MINIMUM_DISTANCE_OBJECTIVE.into(),
            sum_of_squared_distances: sum,
            not_a_likelihood: NOT_A_LIKELIHOOD.into(),
        },
        failures,
        fit,
    })
}

fn subject_part(
    inputs: &Inputs<'_>,
    geometry: &Resolved,
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> SubjectPart {
    let mut part = SubjectPart::default();
    let several = plan.endpoints.len() > 1;
    for record in subject.events.iter().filter(|r| !is_knot(r.source_row)) {
        if !record
            .endpoint
            .as_ref()
            .map_or(!several, |e| *e == geometry.id)
        {
            continue;
        }
        match record.event {
            EventKind::Observation { .. } => part.counts.observed += 1,
            EventKind::MissingObservation => part.counts.missing += 1,
            EventKind::ExcludedObservation { .. } => part.counts.excluded += 1,
            _ => {}
        }
    }
    if part.counts.observed == 0 {
        return part;
    }
    if let Err(error) = measure(inputs, geometry, plan, subject, &mut part) {
        part.records.clear();
        part.counts.measured = 0;
        part.counts.ties = 0;
        part.failures = vec![GeometricFailure {
            subject: subject.subject.clone(),
            source_row: None,
            reason: error.to_string(),
        }];
    }
    part
}

/// The random effects the subject's curve is drawn at.
fn effects_of(
    inputs: &Inputs<'_>,
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<Vec<f64>> {
    match inputs.request.random_effects {
        RandomEffects::Zero => Ok(vec![0.0; plan.eta_ids.len()]),
        RandomEffects::ConditionalMode => {
            let evaluation = mantra_engine::evaluate_subject(plan, subject, inputs.policy)?;
            if !evaluation.converged {
                return Err(MantraError::Numerical(format!(
                    "the search for its conditional mode stopped short after {} iterations",
                    evaluation.iterations
                )));
            }
            Ok(evaluation.eta)
        }
    }
}

fn measure(
    inputs: &Inputs<'_>,
    geometry: &Resolved,
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    part: &mut SubjectPart,
) -> Result<()> {
    let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject)?;
    let plan = bound.as_ref().unwrap_or(plan);
    let eta = effects_of(inputs, plan, subject)?;
    let predictions =
        mantra_engine::simulate_subject(plan, subject, &eta, inputs.policy.generic_ode_solver)?;
    let of_endpoint: Vec<&Prediction> = predictions
        .iter()
        .filter(|p| p.endpoint == geometry.endpoint)
        .collect();
    let curve = Curve::new(
        geometry.start,
        geometry.end,
        of_endpoint
            .iter()
            .filter(|p| is_knot(p.source_row))
            .map(|p| p.prediction)
            .collect(),
    )?;
    refuse_unresolved(
        &curve,
        geometry.scales,
        geometry.dispersion.unwrap_or(1.0).min(1.0),
    )?;
    for prediction in of_endpoint {
        let (PredictionRecordState::Observed, Some(y)) =
            (prediction.record_state, prediction.observation)
        else {
            continue;
        };
        let mut record = projected(geometry, &curve, prediction, y);
        if let Some(dispersion) = geometry.dispersion {
            match law_of(geometry, &curve, prediction.time, y, dispersion) {
                Ok(law) => record.law = Some(law),
                Err(error) => part.failures.push(GeometricFailure {
                    subject: subject.subject.clone(),
                    source_row: Some(prediction.source_row),
                    reason: error.to_string(),
                }),
            }
        }
        part.counts.measured += 1;
        part.counts.ties += usize::from(record.status == ProjectionStatus::Tie);
        part.records.push(record);
    }
    Ok(())
}

fn projected(
    geometry: &Resolved,
    curve: &Curve,
    prediction: &Prediction,
    y: f64,
) -> GeometricRecord {
    let (time, scales) = (prediction.time, geometry.scales);
    let projection = curve.project(scales, time, y);
    let foot: Foot = projection.foot();
    let status = if projection.is_tie() {
        ProjectionStatus::Tie
    } else if !foot.at_end {
        ProjectionStatus::Interior
    } else if foot.time <= geometry.start {
        ProjectionStatus::AtStart
    } else {
        ProjectionStatus::AtEnd
    };
    let distance = foot.squared_distance.sqrt();
    let vertical = y - prediction.prediction;
    let direction = status != ProjectionStatus::Tie;
    let vector = [time - foot.time, y - foot.ordinate];
    let scaled = [vector[0] / scales.time, vector[1] / scales.response];
    let slope = curve.at(foot.time).1 * scales.time / scales.response;
    GeometricRecord {
        subject: prediction.subject.clone(),
        source_row: prediction.source_row,
        time,
        observation: y,
        prediction: prediction.prediction,
        vertical_residual: vertical,
        status,
        feet: projection
            .feet
            .iter()
            .map(|f| FootPoint {
                time: f.time,
                response: f.ordinate,
            })
            .collect(),
        distance,
        signed_distance: if vertical < 0.0 { -distance } else { distance },
        vector: direction.then_some(vector),
        scaled_vector: direction.then_some(scaled),
        tangential_cosine: (direction && distance > 0.0)
            .then(|| (scaled[0] + scaled[1] * slope) / (distance * (1.0 + slope * slope).sqrt())),
        squared_distance_gap: projection.gap,
        law: None,
    }
}

fn law_of(
    geometry: &Resolved,
    curve: &Curve,
    time: f64,
    y: f64,
    dispersion: f64,
) -> Result<RecordLaw> {
    let law = Law {
        curve,
        scales: geometry.scales,
        time,
        dispersion,
    };
    let panels = law.panels()?;
    let (mean, variance) = law.moments(&panels);
    let probability = law.cdf(&panels, y);
    Ok(RecordLaw {
        negative_log_density: law.nll(&panels, y),
        log_normalizer: math::ln(panels.normalizer),
        mean,
        standard_deviation: variance.sqrt(),
        probability,
        normal_score: (probability > 0.0 && probability < 1.0)
            .then(|| mantra_engine::diagnostics::refined_standard_normal_quantile(probability)),
        quadrature_error: panels.quadrature_error,
        searches: panels.searches,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_engine::geometric::knot_times;

    fn geometry() -> Resolved {
        Resolved {
            endpoint: 0,
            id: SemanticId("DV".into()),
            scales: GeometricScales {
                time: 0.5,
                response: 1.0,
            },
            start: 0.0,
            end: 2.0,
            dispersion: None,
            time_unit: Unit { symbol: "h".into() },
            response_unit: Unit {
                symbol: "mg/L".into(),
            },
            response_unit_verified: true,
        }
    }

    fn row(time: f64, prediction: f64) -> Prediction {
        serde_json::from_value(serde_json::json!({
            "subject": "1", "time": time, "source_row": 3, "prediction": prediction,
            "record_state": "observed", "observation": 0.0, "lloq": null, "exclusion_reason": null,
        }))
        .unwrap()
    }

    /// A parabola's axis is equally far from both of its sides: the distance is given, and no
    /// side is chosen. Just off the axis one side is nearer, and below the bend there is one foot.
    #[test]
    fn a_tie_has_a_distance_and_no_direction() {
        let geometry = geometry();
        let f = |u: f64| 4.0 * (u - 1.0) * (u - 1.0);
        let curve = Curve::new(0.0, 2.0, knot_times(0.0, 2.0).into_iter().map(f).collect());
        let curve = curve.unwrap();
        let tie = projected(&geometry, &curve, &row(1.0, 0.0), 2.0);
        assert_eq!(tie.status, ProjectionStatus::Tie);
        assert_eq!(tie.feet.len(), 2);
        assert!((tie.feet[0].time + tie.feet[1].time - 2.0).abs() < 1e-9);
        assert!(tie.distance > 0.0 && tie.vector.is_none() && tie.scaled_vector.is_none());
        let off = projected(&geometry, &curve, &row(1.01, f(1.01)), 2.0);
        assert_eq!(off.status, ProjectionStatus::Interior);
        assert!(off.feet[0].time > 1.0);
        let below = projected(&geometry, &curve, &row(1.0, 0.0), -0.5);
        assert_eq!(below.feet.len(), 1);
        assert_eq!(below.signed_distance, -below.distance);
        assert!((below.distance - 0.5).abs() < 1e-12);
    }

    /// Past an end the vector need not be perpendicular, and the status says which end.
    #[test]
    fn an_end_is_named() {
        let geometry = geometry();
        let curve = Curve::new(
            0.0,
            2.0,
            knot_times(0.0, 2.0).into_iter().map(|u| 3.0 * u).collect(),
        )
        .unwrap();
        let start = projected(&geometry, &curve, &row(0.0, 0.0), -1.0);
        assert_eq!(start.status, ProjectionStatus::AtStart);
        assert!(start.tangential_cosine.unwrap().abs() > 0.1);
        let end = projected(&geometry, &curve, &row(2.0, 6.0), 7.0);
        assert_eq!(end.status, ProjectionStatus::AtEnd);
        let inside = projected(&geometry, &curve, &row(1.0, 3.0), 3.5);
        assert_eq!(inside.status, ProjectionStatus::Interior);
        assert!(inside.tangential_cosine.unwrap().abs() < 1e-10);
    }
}
