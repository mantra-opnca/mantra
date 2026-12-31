//! Each observed record against its subject's predicted curve: the nearest point, the distance and
//! its direction, and what the normalized distance law says of the record. One implementation for
//! `mantra geometric-residuals` and the population diagnostics (issues #501, #512).

use mantra_data::{EventKind, SubjectEvents};
use mantra_types::{math, MantraError, Result, SemanticId, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::{is_knot, refuse_unresolved, Curve, Foot, GeometricScales, Law};
use crate::{Prediction, PredictionRecordState};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProjectionStatus {
    /// One nearest point inside the interval, where the scaled vector is perpendicular to the
    /// scaled tangent.
    Interior,
    /// The nearest point is an end of the interval and need not be perpendicular.
    AtStart,
    AtEnd,
    /// Several points of the curve are equally near: `feet` lists them and no direction is given.
    Tie,
}

/// A nearest point of the curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FootPoint {
    pub time: f64,
    pub response: f64,
}

/// One observed record against its subject's curve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeometricRecord {
    pub subject: SubjectId,
    pub source_row: usize,
    pub time: f64,
    pub observation: f64,
    /// The curve at the recorded time, and the ordinary residual there.
    pub prediction: f64,
    pub vertical_residual: f64,
    pub status: ProjectionStatus,
    /// Every nearest point, in time order: one unless `status` is `tie`.
    pub feet: Vec<FootPoint>,
    pub distance: f64,
    /// The distance with the sign of the vertical residual.
    pub signed_distance: f64,
    /// Observation minus foot, in time and response units and in the metric's; absent at a tie.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vector: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scaled_vector: Option<[f64; 2]>,
    /// The scaled vector along the scaled tangent, over the distance: the cosine of their angle,
    /// zero at a perpendicular foot. Absent at a tie and at a distance of zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tangential_cosine: Option<f64>,
    /// How far below the squared distance the search leaves the true one able to lie.
    pub squared_distance_gap: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub law: Option<RecordLaw>,
}

/// The normalized law `exp(-d^2 / (2 s^2)) / Z(t)` of the response at the record's time.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordLaw {
    pub negative_log_density: f64,
    pub log_normalizer: f64,
    pub mean: f64,
    pub standard_deviation: f64,
    /// The probability of a response at or below the observation: uniform under the law.
    pub probability: f64,
    /// Its standard normal quantile; absent where the probability is 0 or 1 to the last bit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal_score: Option<f64>,
    /// What the last refinement moved the normalizer by, relative to it.
    pub quadrature_error: f64,
    /// The nearest-point searches the normalizer took.
    pub searches: usize,
}

/// The endpoint's records by state; only observed ones are measured.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordCounts {
    pub observed: usize,
    pub measured: usize,
    pub missing: usize,
    pub excluded: usize,
    pub ties: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeometricFailure {
    pub subject: SubjectId,
    /// The record, or none where the subject's whole curve failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_row: Option<usize>,
    pub reason: String,
}

/// The records of one endpoint measured, with the ones that could not be.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MeasuredRecords {
    pub records: Vec<GeometricRecord>,
    pub counts: RecordCounts,
    pub failures: Vec<GeometricFailure>,
}

impl MeasuredRecords {
    /// Adds another subject's.
    pub fn append(&mut self, later: Self) {
        self.counts.observed += later.counts.observed;
        self.counts.measured += later.counts.measured;
        self.counts.missing += later.counts.missing;
        self.counts.excluded += later.counts.excluded;
        self.counts.ties += later.counts.ties;
        self.records.extend(later.records);
        self.failures.extend(later.failures);
    }
}

/// What an endpoint's records are measured in: the scales, the curve's interval, and the law's
/// dispersion where the records have a law.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeasuredGeometry {
    pub scales: GeometricScales,
    pub start: f64,
    pub end: f64,
    pub dispersion: Option<f64>,
}

impl MeasuredGeometry {
    /// Measures `subject`'s records of endpoint `index`, whose id is `endpoint`, against the curve
    /// `predictions` gives. A subject whose curve cannot be predicted or resolved keeps its counts
    /// and is one failure; a record whose law fails keeps its distance and is one failure.
    /// `several` says the model has other endpoints, so a record that names none is not this one's.
    pub fn measure(
        &self,
        subject: &SubjectEvents,
        (index, endpoint): (usize, &SemanticId),
        several: bool,
        predictions: impl FnOnce() -> Result<Vec<Prediction>>,
    ) -> MeasuredRecords {
        let mut counts = RecordCounts::default();
        for record in subject.events.iter().filter(|r| !is_knot(r.source_row)) {
            if !record.endpoint.as_ref().map_or(!several, |e| e == endpoint) {
                continue;
            }
            match record.event {
                EventKind::Observation { .. } => counts.observed += 1,
                EventKind::MissingObservation => counts.missing += 1,
                EventKind::ExcludedObservation { .. } => counts.excluded += 1,
                _ => {}
            }
        }
        if counts.observed == 0 {
            return MeasuredRecords {
                counts,
                ..Default::default()
            };
        }
        match predictions().and_then(|rows| self.records(&rows, index)) {
            Ok((records, failures)) => {
                counts.measured = records.len();
                counts.ties = records
                    .iter()
                    .filter(|record| record.status == ProjectionStatus::Tie)
                    .count();
                MeasuredRecords {
                    records,
                    counts,
                    failures,
                }
            }
            Err(error) => MeasuredRecords {
                records: Vec::new(),
                counts,
                failures: vec![GeometricFailure {
                    subject: subject.subject.clone(),
                    source_row: None,
                    reason: error.to_string(),
                }],
            },
        }
    }

    fn records(
        &self,
        predictions: &[Prediction],
        endpoint: usize,
    ) -> Result<(Vec<GeometricRecord>, Vec<GeometricFailure>)> {
        let of_endpoint = || predictions.iter().filter(|p| p.endpoint == endpoint);
        let curve = Curve::new(
            self.start,
            self.end,
            of_endpoint()
                .filter(|p| is_knot(p.source_row))
                .map(|p| p.prediction)
                .collect(),
        )?;
        refuse_unresolved(&curve, self.scales, self.dispersion.unwrap_or(1.0).min(1.0))?;
        let (mut records, mut failures) = (Vec::new(), Vec::new());
        for prediction in of_endpoint() {
            let (PredictionRecordState::Observed, Some(y)) =
                (prediction.record_state, prediction.observation)
            else {
                continue;
            };
            let mut record = match self.projected(&curve, prediction, y) {
                Ok(record) => record,
                Err(error) => {
                    failures.push(failed(prediction, &error));
                    continue;
                }
            };
            if let Some(dispersion) = self.dispersion {
                match self.law_of(&curve, prediction.time, y, dispersion) {
                    Ok(law) => record.law = Some(law),
                    Err(error) => failures.push(failed(prediction, &error)),
                }
            }
            records.push(record);
        }
        Ok((records, failures))
    }

    fn projected(&self, curve: &Curve, prediction: &Prediction, y: f64) -> Result<GeometricRecord> {
        let (time, scales) = (prediction.time, self.scales);
        let projection = curve.project(scales, time, y);
        projection.require_distance(time, y)?;
        let foot: Foot = projection.foot();
        let status = if projection.is_tie() {
            ProjectionStatus::Tie
        } else if !foot.at_end {
            ProjectionStatus::Interior
        } else if foot.time <= self.start {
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
        Ok(GeometricRecord {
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
            tangential_cosine: (direction && distance > 0.0).then(|| {
                (scaled[0] + scaled[1] * slope) / (distance * (1.0 + slope * slope).sqrt())
            }),
            squared_distance_gap: projection.gap,
            law: None,
        })
    }

    fn law_of(&self, curve: &Curve, time: f64, y: f64, dispersion: f64) -> Result<RecordLaw> {
        let law = Law {
            curve,
            scales: self.scales,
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
                .then(|| crate::diagnostics::refined_standard_normal_quantile(probability)),
            quadrature_error: panels.quadrature_error,
            searches: panels.searches,
        })
    }
}

/// The geometry endpoint `index` of `model` declares, if its likelihood is `geometric_distance`.
pub(crate) fn declared_geometry(
    model: &mantra_model::ExecutableModelPlan,
    index: usize,
) -> Result<Option<MeasuredGeometry>> {
    let residual = &model.endpoints[index].residual;
    let (Some(own), mantra_model::ResidualError::Custom(custom)) =
        (mantra_model::geometric_distance::of(residual), residual)
    else {
        return Ok(None);
    };
    let Some(dispersion) = custom.parameter_values.first().copied() else {
        return Err(MantraError::Validation(format!(
            "endpoint {}: its geometric_distance law carries no dispersion",
            model.endpoints[index].id.0
        )));
    };
    Ok(Some(MeasuredGeometry {
        scales: GeometricScales {
            time: own.time_scale,
            response: own.response_scale,
        },
        start: own.start,
        end: own.end,
        dispersion: Some(dispersion),
    }))
}

/// The failure of one record of a subject whose others are measured.
fn failed(prediction: &Prediction, error: &MantraError) -> GeometricFailure {
    GeometricFailure {
        subject: prediction.subject.clone(),
        source_row: Some(prediction.source_row),
        reason: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::super::knot_times;
    use super::*;

    const GEOMETRY: MeasuredGeometry = MeasuredGeometry {
        scales: GeometricScales {
            time: 0.5,
            response: 1.0,
        },
        start: 0.0,
        end: 2.0,
        dispersion: None,
    };

    fn row(time: f64, prediction: f64) -> Prediction {
        serde_json::from_value(serde_json::json!({
            "subject": "1", "time": time, "source_row": 3, "prediction": prediction,
            "record_state": "observed", "observation": 0.0, "lloq": null, "exclusion_reason": null,
        }))
        .unwrap()
    }

    fn curve(f: impl Fn(f64) -> f64) -> Curve {
        Curve::new(0.0, 2.0, knot_times(0.0, 2.0).into_iter().map(f).collect()).unwrap()
    }

    /// A parabola's axis is equally far from both of its sides: the distance is given, and no
    /// side is chosen. Just off the axis one side is nearer, and below the bend there is one foot.
    #[test]
    fn a_tie_has_a_distance_and_no_direction() {
        let f = |u: f64| 4.0 * (u - 1.0) * (u - 1.0);
        let curve = curve(f);
        let tie = GEOMETRY.projected(&curve, &row(1.0, 0.0), 2.0).unwrap();
        assert_eq!(tie.status, ProjectionStatus::Tie);
        assert_eq!(tie.feet.len(), 2);
        assert!((tie.feet[0].time + tie.feet[1].time - 2.0).abs() < 1e-9);
        assert!(tie.distance > 0.0 && tie.vector.is_none() && tie.scaled_vector.is_none());
        let off = GEOMETRY
            .projected(&curve, &row(1.01, f(1.01)), 2.0)
            .unwrap();
        assert_eq!(off.status, ProjectionStatus::Interior);
        assert!(off.feet[0].time > 1.0);
        let below = GEOMETRY.projected(&curve, &row(1.0, 0.0), -0.5).unwrap();
        assert_eq!(below.feet.len(), 1);
        assert_eq!(below.signed_distance, -below.distance);
        assert!((below.distance - 0.5).abs() < 1e-12);
    }

    /// Past an end the vector need not be perpendicular, and the status says which end.
    #[test]
    fn an_end_is_named() {
        let curve = curve(|u| 3.0 * u);
        let start = GEOMETRY.projected(&curve, &row(0.0, 0.0), -1.0).unwrap();
        assert_eq!(start.status, ProjectionStatus::AtStart);
        assert!(start.tangential_cosine.unwrap().abs() > 0.1);
        let end = GEOMETRY.projected(&curve, &row(2.0, 6.0), 7.0).unwrap();
        assert_eq!(end.status, ProjectionStatus::AtEnd);
        let inside = GEOMETRY.projected(&curve, &row(1.0, 3.0), 3.5).unwrap();
        assert_eq!(inside.status, ProjectionStatus::Interior);
        assert!(inside.tangential_cosine.unwrap().abs() < 1e-10);
    }
}
