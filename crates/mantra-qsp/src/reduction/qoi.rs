//! The QoIs as compiled predictions: each a missing record of its experiment, so no observation
//! is made for it, evaluated with its Jacobian and directional second derivative in the plan's
//! fixed chart by the engine's own sensitivity passes.

use std::collections::BTreeMap;

use mantra_model::held::HeldParameterRequest;
use mantra_model::{GenericOdeSolverPolicy, ModelPackage};
use mantra_types::{MantraError, Result};

use crate::compile::{compile, Compiled, Origin};
use crate::measurements::{MeasuredRecord, MeasurementRow, QspMeasurements, MEASUREMENTS_SCHEMA};
use crate::protocol::{Action, QspProtocol};

/// One QoI's identity and scale.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct QoiKey {
    pub experiment: String,
    pub endpoint: String,
    pub time: f64,
    pub scale: f64,
}

/// What one evaluation computes.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Order<'a> {
    Values,
    Jacobian,
    /// The Jacobian and `D^2 r[v, v]` along this chart direction.
    Directional(&'a [f64]),
}

/// One evaluation: each QoI's prediction `h` (in its unit), and where asked the scaled Jacobian
/// `dr/dc` (`r = h / s`) and `D^2 r[v, v]`. An experiment that failed leaves its QoIs `None` and is
/// named in `failures`.
#[derive(Debug, Clone)]
pub(crate) struct Evaluation {
    pub values: Vec<Option<f64>>,
    pub jacobian: Vec<Vec<f64>>,
    pub second: Vec<f64>,
    pub failures: Vec<(String, String)>,
}

impl Evaluation {
    /// The evaluation with every QoI present, or the first failed experiment by name.
    pub fn complete(self) -> Result<Self> {
        match self.failures.first() {
            Some((experiment, message)) => Err(MantraError::Numerical(format!(
                "experiment {experiment} failed: {message}"
            ))),
            None => Ok(self),
        }
    }

    pub fn scaled(&self, keys: &[QoiKey]) -> Vec<f64> {
        self.values
            .iter()
            .zip(keys)
            .map(|(value, key)| value.map_or(f64::NAN, |h| h / key.scale))
            .collect()
    }
}

/// A package's QoIs, compiled once.
pub(crate) struct QoiModel {
    pub compiled: Compiled,
    pub keys: Vec<QoiKey>,
    origin: BTreeMap<usize, usize>,
}

impl QoiModel {
    /// Compiles `keys` as missing records of their experiments, `held` applied to the plan. A QoI
    /// at an intervention's time is refused: which side of it the QoI reads is not declared.
    pub fn compile(
        package: &ModelPackage,
        protocol: &QspProtocol,
        held: Option<&HeldParameterRequest>,
        keys: Vec<QoiKey>,
    ) -> Result<Self> {
        let mut rows = Vec::with_capacity(keys.len());
        for (index, key) in keys.iter().enumerate() {
            let experiment = protocol
                .experiments
                .iter()
                .find(|e| e.id == key.experiment)
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "QoI {index} names experiment {}, which the protocol does not declare",
                        key.experiment
                    ))
                })?;
            if experiment
                .interventions
                .iter()
                .any(|i| i.time == key.time && !matches!(i.action, Action::StateStart))
            {
                return Err(MantraError::Validation(format!(
                    "QoI {index} ({} {} at {}) shares its time with an intervention: which side \
                     of it the QoI reads is ambiguous; move the QoI off the intervention's time",
                    key.experiment, key.endpoint, key.time
                )));
            }
            rows.push(MeasurementRow {
                experiment: key.experiment.clone(),
                replicate: None,
                endpoint: key.endpoint.clone(),
                time: key.time,
                order: None,
                weight: None,
                record_values: Default::default(),
                record: MeasuredRecord::MissingObservation,
            });
        }
        let measurements = QspMeasurements {
            schema_version: MEASUREMENTS_SCHEMA.into(),
            protocol: protocol.id.clone(),
            record_values: Vec::new(),
            rows,
        };
        let mut compiled = compile(package, protocol, Some(&measurements), None)?;
        if let Some(held) = held {
            let resolved =
                mantra_model::held::resolve_held_parameters(&package.scientific_model, held)?;
            compiled.plan = compiled.plan.with_held_parameters(&resolved)?;
        }
        let origin = compiled
            .report
            .source_rows
            .iter()
            .filter_map(|row| match row.origin {
                Origin::Measurement { index } => Some((row.source_row, index)),
                Origin::ConditionValue { .. }
                | Origin::Intervention { .. }
                | Origin::EquilibrationStart => None,
            })
            .collect();
        Ok(Self {
            compiled,
            keys,
            origin,
        })
    }

    /// The plan's fixed chart labels, in coordinate order.
    pub fn labels(&self) -> Vec<String> {
        self.compiled.plan.fixed_coordinate_labels()
    }

    pub fn anchor(&self) -> Vec<f64> {
        self.compiled.plan.fixed_coordinates()
    }

    /// The QoIs at chart coordinates `c`, experiments in subject order on the enclosing scope's
    /// threads; the result does not depend on how many.
    pub fn evaluate(
        &self,
        coordinates: &[f64],
        order: Order<'_>,
        solver: GenericOdeSolverPolicy,
    ) -> Result<Evaluation> {
        let plan = self
            .compiled
            .plan
            .with_free_fixed_coordinates(coordinates)?;
        let p = coordinates.len();
        let n = self.keys.len();
        type Row = (usize, f64, Vec<f64>, f64);
        let per_subject = mantra_exec::map(
            mantra_exec::Axis::Subject,
            &self.compiled.population.subjects,
            |subject| -> Result<Vec<Row>> {
                let bound = mantra_engine::covariates::bind_subject_covariates(&plan, subject)?;
                let plan = bound.as_ref().unwrap_or(&plan);
                let mut rows = Vec::new();
                match order {
                    Order::Values => {
                        for prediction in
                            mantra_engine::simulate_subject(plan, subject, &[], solver)?
                        {
                            if let Some(&k) = self.origin.get(&prediction.source_row) {
                                rows.push((k, prediction.prediction, Vec::new(), 0.0));
                            }
                        }
                    }
                    Order::Jacobian => {
                        for row in
                            mantra_engine::kernel_program::simulate_subject_with_sensitivities(
                                plan,
                                subject,
                                &[],
                                solver,
                            )?
                        {
                            if let Some(&k) = self.origin.get(&row.prediction.source_row) {
                                rows.push((
                                    k,
                                    row.prediction.prediction,
                                    row.fixed_log_derivatives,
                                    0.0,
                                ));
                            }
                        }
                    }
                    Order::Directional(direction) => {
                        for row in
                            mantra_engine::simulate_subject_with_joint_second_order_sensitivities(
                                plan,
                                subject,
                                &[],
                                solver,
                            )?
                        {
                            let Some(&k) = self.origin.get(&row.prediction.source_row) else {
                                continue;
                            };
                            // Over the log-space carrier the gradient and Hessian are the unit
                            // value's: the prediction's are `2^exponent` times them.
                            let factor = row
                                .binary_units
                                .map_or(1.0, |(exponent, _)| 2f64.powi(exponent as i32));
                            let gradient: Vec<f64> =
                                row.gradient[..p].iter().map(|g| factor * g).collect();
                            let mut curvature = 0.0;
                            for (a, va) in direction.iter().enumerate() {
                                for (b, vb) in direction.iter().enumerate() {
                                    curvature += va * row.hessian[a][b] * vb;
                                }
                            }
                            rows.push((k, row.prediction.prediction, gradient, factor * curvature));
                        }
                    }
                }
                Ok(rows)
            },
        );
        let mut evaluation = Evaluation {
            values: vec![None; n],
            jacobian: match order {
                Order::Values => Vec::new(),
                _ => vec![vec![0.0; p]; n],
            },
            second: match order {
                Order::Directional(_) => vec![0.0; n],
                _ => Vec::new(),
            },
            failures: Vec::new(),
        };
        for (subject, result) in self.compiled.population.subjects.iter().zip(per_subject) {
            match result {
                Err(error) => {
                    let experiment = self
                        .compiled
                        .experiment_of(&subject.subject.0)
                        .map_or(subject.subject.0.clone(), |(e, _)| e.id.clone());
                    evaluation.failures.push((experiment, error.to_string()));
                }
                Ok(rows) => {
                    for (k, value, gradient, curvature) in rows {
                        let scale = self.keys[k].scale;
                        evaluation.values[k] = Some(value);
                        if !evaluation.jacobian.is_empty() {
                            evaluation.jacobian[k] = gradient.iter().map(|g| g / scale).collect();
                        }
                        if !evaluation.second.is_empty() {
                            evaluation.second[k] = curvature / scale;
                        }
                    }
                }
            }
        }
        // A QoI with no prediction from a subject that did not fail is a compile defect.
        if evaluation.failures.is_empty() {
            if let Some(k) = evaluation.values.iter().position(Option::is_none) {
                return Err(MantraError::Numerical(format!(
                    "QoI {k} ({} {} at {}) received no prediction",
                    self.keys[k].experiment, self.keys[k].endpoint, self.keys[k].time
                )));
            }
        }
        Ok(evaluation)
    }
}
