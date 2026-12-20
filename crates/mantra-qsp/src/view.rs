//! A fitted calibration's residual and trajectory views (issue #329, slice 2, `docs/qsp.md`):
//! `mantra qsp simulate --fit` writes the protocol's trajectories at the fit's estimates and,
//! beside them, every measured record with its prediction and residual. A record of a validation
//! experiment is labelled a held-out protocol prediction: the fit never read it.
//!
//! A prediction band is the interval the declared measurement law gives each record around its
//! prediction. Under `DeterministicMechanisticLikelihood` it is read from keyed draws of the
//! endpoint's own residual law (any family the engine draws), Type 7 quantiles; under
//! `WeightedResidualCost` only when the weights are `known_inverse_variance`, where
//! `T(h) -/+ z / sqrt(w)` is that law. Other weights carry no measurement law, and a band is
//! refused by name.

use crate::compile::{compile, CompilationDigests, Compiled, Origin};
use crate::fit::QspFitResult;
use crate::measurements::{MeasuredRecord, QspMeasurements};
use crate::profile::fitted_package;
use crate::protocol::{QspProtocol, Split};
use crate::request::{
    ObjectiveDeclaration, QspCalibrationRequest, ResidualTransform, VarianceMeaning,
};
use crate::trajectories::Trajectories;
use mantra_engine::rng::KeyedRng;
use mantra_engine::simulate::sample_observation_noise_at;
use mantra_engine::Prediction;
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_types::quantile::{quantile_sorted, QuantileType};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// What a fitted view adds to the trajectories.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FittedRecords {
    /// The fit's objective, by name.
    pub objective_name: String,
    /// The inputs the fit was compiled from, which these were checked against.
    pub digests: CompilationDigests,
    /// What `residual` is: `y - h` under the likelihood objective, `T(y) - T(h)` under the
    /// residual cost, its transform named.
    pub residual_scale: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub band: Option<BandDeclaration>,
    /// Every measured record, in the measurements' row order.
    pub records: Vec<RecordResidual>,
}

/// How each record's band was formed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BandDeclaration {
    /// The central probability of each interval.
    pub level: f64,
    pub method: BandMethod,
    /// The draws per record and their seed, for `measurement_law_draws`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draws: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BandMethod {
    /// Type 7 quantiles of keyed draws from each endpoint's declared residual law.
    MeasurementLawDraws,
    /// `T^-1(T(h) -/+ z / sqrt(w))` from `known_inverse_variance` weights.
    KnownInverseVarianceClosedForm,
}

/// Whether the fit read the record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RecordRole {
    /// A record of a calibration experiment.
    Calibration,
    /// A record of a validation experiment: the fit never read it, so its residual is a
    /// prediction of a protocol the calibration did not see.
    HeldOutProtocolPrediction,
}

/// The record's state as measured; the four stay distinct.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RecordState {
    Observed,
    Censored,
    Missing,
    Excluded,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordResidual {
    /// The index of the record's row in the measurements.
    pub row: usize,
    pub experiment: String,
    pub replicate: String,
    pub endpoint: String,
    pub time: f64,
    pub split: Split,
    pub role: RecordRole,
    pub state: RecordState,
    /// The observed value; present for `observed` records only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation: Option<f64>,
    /// The prediction at the estimates; absent when the experiment could not be simulated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prediction: Option<f64>,
    /// On `residual_scale`; for observed records with a prediction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual: Option<f64>,
    /// `sqrt(w) * residual` under the residual cost, where the record has a weight.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weighted_residual: Option<f64>,
    /// The band's lower and upper ends, on the observation's scale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub band: Option<[f64; 2]>,
    /// Why the record has no prediction: its experiment's failure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

/// A band request: the central probability and, for draws, how many and from which seed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandRequest {
    pub level: f64,
    pub draws: usize,
    pub seed: u64,
}

/// The trajectories at the fit's estimates, and every measured record with its residual.
#[allow(clippy::too_many_arguments)]
pub fn fitted_view(
    package: &ModelPackage,
    protocol: &QspProtocol,
    measurements: &QspMeasurements,
    request: &QspCalibrationRequest,
    fit: &QspFitResult,
    grid_points: Option<usize>,
    band: Option<BandRequest>,
    traces: crate::trajectories::TraceSelection,
    policy: &RuntimePolicy,
) -> Result<Trajectories> {
    let compiled = compile(package, protocol, Some(measurements), Some(request))?;
    let fitted = fitted_package(package, &compiled, request, fit)?;
    let (residual_scale, transform, method) = match &request.objective {
        ObjectiveDeclaration::DeterministicMechanisticLikelihood => (
            "y - h, on the observation's scale",
            None,
            BandMethod::MeasurementLawDraws,
        ),
        ObjectiveDeclaration::WeightedResidualCost {
            transform,
            variance_meaning,
            ..
        } => {
            let meaning = match variance_meaning {
                VarianceMeaning::KnownInverseVariance => None,
                VarianceMeaning::Relative => Some("relative"),
                VarianceMeaning::Uninterpreted => Some("uninterpreted"),
            };
            if let (Some(_), Some(meaning)) = (band, meaning) {
                return Err(MantraError::Validation(format!(
                    "a prediction band needs a measurement law, and {} under `{meaning}` weights \
                     states none; only `known_inverse_variance` weights do",
                    fit.header.objective_name
                )));
            }
            let scale = match transform {
                ResidualTransform::Identity => "T(y) - T(h), T the identity",
                ResidualTransform::Log => "T(y) - T(h), T the natural logarithm",
            };
            (
                scale,
                Some(*transform),
                BandMethod::KnownInverseVarianceClosedForm,
            )
        }
    };
    if let Some(band) = band {
        if !(band.level > 0.0 && band.level < 1.0) {
            return Err(MantraError::Validation(format!(
                "a band's level is a probability strictly between 0 and 1, not {}",
                band.level
            )));
        }
        if method == BandMethod::MeasurementLawDraws && band.draws < 2 {
            return Err(MantraError::Validation(
                "a band from draws needs at least two draws per record".into(),
            ));
        }
    }
    let mut trajectories =
        crate::trajectories::simulate_with(&fitted, protocol, grid_points, traces, policy)?;
    let refitted = compile(&fitted, protocol, Some(measurements), Some(request))?;
    let records = mantra_exec::scope(policy.num_threads, || {
        records_of(
            &refitted,
            measurements,
            request,
            transform,
            band.map(|b| (b, method)),
            policy,
        )
    })??;
    trajectories.fitted = Some(FittedRecords {
        objective_name: fit.header.objective_name.clone(),
        digests: compiled.report.digests.clone(),
        residual_scale: residual_scale.into(),
        band: band.map(|b| {
            let drawn = method == BandMethod::MeasurementLawDraws;
            BandDeclaration {
                level: b.level,
                method,
                draws: drawn.then_some(b.draws),
                seed: drawn.then_some(b.seed),
            }
        }),
        records,
    });
    Ok(trajectories)
}

fn records_of(
    compiled: &Compiled,
    measurements: &QspMeasurements,
    request: &QspCalibrationRequest,
    transform: Option<ResidualTransform>,
    band: Option<(BandRequest, BandMethod)>,
    policy: &RuntimePolicy,
) -> Result<Vec<RecordResidual>> {
    let plan = &compiled.plan;
    let solver = policy.generic_ode_solver;
    let simulated = mantra_exec::map(
        mantra_exec::Axis::Subject,
        &compiled.population.subjects,
        |subject| {
            let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject)?;
            mantra_engine::simulate_subject(bound.as_ref().unwrap_or(plan), subject, &[], solver)
        },
    );
    // Each subject's measured rows: (source row, measurement row).
    let mut rows: BTreeMap<&str, Vec<(usize, usize)>> = BTreeMap::new();
    for row in &compiled.report.source_rows {
        if let Origin::Measurement { index } = row.origin {
            rows.entry(row.subject.as_str())
                .or_default()
                .push((row.source_row, index));
        }
    }
    let scaled = |v: f64| match transform {
        Some(ResidualTransform::Log) => mantra_types::math::ln(v),
        Some(ResidualTransform::Identity) | None => v,
    };
    let mut out: BTreeMap<usize, RecordResidual> = BTreeMap::new();
    for (subject, result) in compiled.population.subjects.iter().zip(simulated) {
        let id = subject.subject.0.as_str();
        let (experiment, replicate) = compiled
            .experiment_of(id)
            .expect("every compiled subject is an experiment's");
        let role = match experiment.split {
            Split::Calibration => RecordRole::Calibration,
            Split::Validation => RecordRole::HeldOutProtocolPrediction,
        };
        let (predictions, failure): (BTreeMap<usize, Prediction>, Option<String>) = match result {
            Ok(predictions) => (
                predictions.into_iter().map(|p| (p.source_row, p)).collect(),
                None,
            ),
            Err(error) => (BTreeMap::new(), Some(error.to_string())),
        };
        for &(source_row, index) in rows.get(id).map(Vec::as_slice).unwrap_or(&[]) {
            let measured = &measurements.rows[index];
            let (state, observation) = match &measured.record {
                MeasuredRecord::Observation { value } => (RecordState::Observed, Some(*value)),
                MeasuredRecord::CensoredObservation { .. } => (RecordState::Censored, None),
                MeasuredRecord::MissingObservation => (RecordState::Missing, None),
                MeasuredRecord::ExcludedObservation { .. } => (RecordState::Excluded, None),
            };
            let predicted = predictions.get(&source_row);
            let prediction = predicted.map(|p| p.prediction);
            let weight = measured
                .weight
                .or_else(|| request.rule_weight(&measured.experiment, &measured.endpoint));
            let residual = match (observation, prediction) {
                (Some(y), Some(h)) => Some(scaled(y) - scaled(h)),
                _ => None,
            };
            let weighted_residual = match (transform, residual, weight) {
                (Some(_), Some(r), Some(w)) => Some(w.sqrt() * r),
                _ => None,
            };
            let band = match (band, predicted) {
                (Some((band, BandMethod::MeasurementLawDraws)), Some(predicted)) => {
                    Some(drawn_band(plan, predicted, band, id)?)
                }
                (Some((band, BandMethod::KnownInverseVarianceClosedForm)), Some(predicted)) => {
                    let h = predicted.prediction;
                    let w = weight.ok_or_else(|| {
                        MantraError::Validation(format!(
                            "measurement row {index} has no weight, so no band"
                        ))
                    })?;
                    Some(closed_form_band(
                        transform.unwrap_or(ResidualTransform::Identity),
                        h,
                        w,
                        band.level,
                    ))
                }
                _ => None,
            };
            out.insert(
                index,
                RecordResidual {
                    row: index,
                    experiment: measured.experiment.clone(),
                    replicate: replicate.replicate.clone(),
                    endpoint: measured.endpoint.clone(),
                    time: measured.time,
                    split: experiment.split,
                    role,
                    state,
                    observation,
                    prediction,
                    residual,
                    weighted_residual,
                    band,
                    failure: failure.clone(),
                },
            );
        }
    }
    Ok(out.into_values().collect())
}

/// The central `level` interval of `draws` keyed draws from the endpoint's residual law at the
/// record's prediction, reading the record's own data (a declared record value such as a known
/// SD, issue #329), never its observation. Each record has its own stream, so the band depends
/// on neither order nor threads.
fn drawn_band(
    plan: &ExecutableModelPlan,
    predicted: &Prediction,
    band: BandRequest,
    subject: &str,
) -> Result<[f64; 2]> {
    let endpoint = predicted.endpoint;
    let residual = plan.endpoint_residual(endpoint);
    let record = predicted.likelihood_record();
    let mut rng = KeyedRng::new(
        band.seed,
        Some("qsp-band"),
        predicted.source_row,
        subject,
        "band",
    );
    let mut values = Vec::with_capacity(band.draws);
    for _ in 0..band.draws {
        values.push(
            sample_observation_noise_at(residual, predicted.prediction, &record, &mut rng)
                .map_err(|error| {
                    MantraError::Unsupported(format!(
                        "endpoint {}'s law cannot be drawn for a band: {error}",
                        plan.model.endpoints[endpoint].id.0
                    ))
                })?,
        );
    }
    values.sort_by(f64::total_cmp);
    let tail = (1.0 - band.level) / 2.0;
    match (
        quantile_sorted(&values, tail, QuantileType::Type7),
        quantile_sorted(&values, 1.0 - tail, QuantileType::Type7),
    ) {
        (Some(lower), Some(upper)) => Ok([lower, upper]),
        _ => Err(MantraError::Numerical(
            "a band's draws gave no quantile".into(),
        )),
    }
}

/// `T^-1(T(h) -/+ z / sqrt(w))`, `z` the standard normal quantile at `(1 + level) / 2`.
fn closed_form_band(transform: ResidualTransform, h: f64, w: f64, level: f64) -> [f64; 2] {
    let z = mantra_engine::diagnostics::refined_standard_normal_quantile(0.5 + level / 2.0);
    let half = z / w.sqrt();
    match transform {
        ResidualTransform::Identity => [h - half, h + half],
        ResidualTransform::Log => {
            let center = mantra_types::math::ln(h);
            [
                mantra_types::math::exp(center - half),
                mantra_types::math::exp(center + half),
            ]
        }
    }
}
