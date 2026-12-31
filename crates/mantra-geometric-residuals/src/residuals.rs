//! Each observed record of an endpoint against its subject's predicted curve.

use std::borrow::Cow;

use mantra_data::{CanonicalEventUnits, SegmentedPopulation, SubjectEvents};
use mantra_engine::geometric::{
    is_knot, with_curve_knots, with_knots_on, GeometricScales, KnotInterval, MeasuredGeometry,
    MeasuredRecords,
};
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_model::{
    geometric_distance, CustomSupport, ExecutableModelPlan, LikelihoodFamily, ModelPackage,
    ResidualError, RuntimePolicy,
};
use mantra_types::{MantraError, Result, SemanticId, Unit};

use crate::fit::{minimize, MinimumDistance, MINIMUM_DISTANCE_OBJECTIVE, NOT_A_LIKELIHOOD};
use crate::report::{GeometricResidualReport, Loss, Metric, GEOMETRIC_RESIDUAL_REPORT_SCHEMA};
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
    fn measured(&self) -> MeasuredGeometry {
        MeasuredGeometry {
            scales: self.scales,
            start: self.start,
            end: self.end,
            dispersion: self.dispersion,
        }
    }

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
            measured(inputs, &geometry, plan, &population.subjects[k])
        })
    })?;
    let mut all = MeasuredRecords::default();
    for part in parts {
        all.append(part);
    }
    let MeasuredRecords {
        records,
        counts,
        failures,
    } = all;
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

/// The subject's records against the curve at its random effects.
fn measured(
    inputs: &Inputs<'_>,
    geometry: &Resolved,
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> MeasuredRecords {
    let several = plan.endpoints.len() > 1;
    let endpoint = (geometry.endpoint, &geometry.id);
    geometry.measured().measure(subject, endpoint, several, || {
        let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject)?;
        let plan = bound.as_ref().unwrap_or(plan);
        let eta = effects_of(inputs, plan, subject)?;
        mantra_engine::simulate_subject(plan, subject, &eta, inputs.policy.generic_ode_solver)
    })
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
