//! Plots built from a fit result (issue #189, Stage 1): the outer trace and a subject's
//! observations beside its individual prediction. The fit result has no schema of its own, so
//! the inputs here are the few fields the plots read, filled by whoever parsed the result.

use crate::{Axis, Marker, PlotKind, PlotSpec, Point, Series, SeriesRole};

/// One outer iteration of a fit, as the trace stores it.
#[derive(Debug, Clone, PartialEq)]
pub struct TraceIteration {
    pub iteration: u64,
    pub objective: f64,
    pub gradient_norm: f64,
    /// The rejection's name where the step was rejected.
    pub rejection: Option<String>,
}

/// A subject's predictions from the population evaluation at the fitted point.
#[derive(Debug, Clone, PartialEq)]
pub struct SubjectPredictions {
    pub subject: String,
    pub points: Vec<PredictedPoint>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PredictedPoint {
    pub time: f64,
    pub prediction: f64,
    pub observation: Option<f64>,
    /// The population prediction at the record (random effects at their prior mean), where a
    /// diagnostics report supplied one; the fit result itself carries none.
    pub population_prediction: Option<f64>,
    /// `observed`, `censored`, `aggregate`, `missing` or `excluded`: the record's own state.
    pub record_state: String,
    pub source_row: Option<u64>,
}

/// The role a record state's observation is drawn under.
pub fn role_of_state(state: &str) -> SeriesRole {
    match state {
        "observed" => SeriesRole::Observed,
        "censored" => SeriesRole::Censored,
        "aggregate" => SeriesRole::Aggregate,
        "missing" => SeriesRole::Missing,
        "excluded" => SeriesRole::Excluded,
        _ => SeriesRole::Other,
    }
}

/// Objective and gradient norm per outer iteration, each a line, rejected steps as points
/// labelled with the rejection's name.
pub fn fit_trace(title: &str, iterations: &[TraceIteration]) -> PlotSpec {
    let mut spec = PlotSpec::new(
        title,
        PlotKind::Line,
        Axis::new("iteration"),
        Axis::new("value"),
    );
    let mut objective = Series {
        name: "objective".into(),
        role: SeriesRole::Iteration,
        marker: Marker::Line,
        points: Vec::new(),
        labels: Vec::new(),
        uncertainty: None,
    };
    let mut gradient = Series {
        name: "gradient norm".into(),
        role: SeriesRole::Other,
        marker: Marker::Line,
        points: Vec::new(),
        labels: Vec::new(),
        uncertainty: None,
    };
    let mut rejected = Series {
        name: "rejected step".into(),
        role: SeriesRole::RejectedIteration,
        marker: Marker::Point,
        points: Vec::new(),
        labels: Vec::new(),
        uncertainty: None,
    };
    for it in iterations {
        let x = it.iteration as f64;
        objective.points.push(Point { x, y: it.objective });
        objective.labels.push(format!("iteration {}", it.iteration));
        gradient.points.push(Point {
            x,
            y: it.gradient_norm,
        });
        if let Some(rejection) = &it.rejection {
            rejected.points.push(Point { x, y: it.objective });
            rejected.labels.push(rejection.clone());
        }
    }
    for series in [objective, gradient, rejected] {
        if !series.points.is_empty() {
            spec.series.push(series);
        }
    }
    spec
}

/// The observations of `subject` (or of every subject) by their record state, and the
/// selected subject's individual prediction as a line, with its population prediction as a
/// second line where the points carry one (a note says so where none does). With no subject
/// selected neither prediction is drawn and the spec says so; a record with no observation is
/// counted.
pub fn observations_with_predictions(
    title: &str,
    subjects: &[SubjectPredictions],
    subject: Option<&str>,
) -> PlotSpec {
    let mut spec = PlotSpec::new(
        title,
        PlotKind::Scatter,
        Axis::new("Time"),
        Axis::new("Observation"),
    );
    spec.provenance.subject = subject.map(str::to_string);
    let chosen: Vec<&SubjectPredictions> = subjects
        .iter()
        .filter(|s| subject.is_none_or(|id| s.subject == id))
        .collect();
    let mut without_value = 0usize;
    for role in [
        SeriesRole::Observed,
        SeriesRole::Censored,
        SeriesRole::Aggregate,
        SeriesRole::Excluded,
    ] {
        let mut series = Series {
            name: role.word().to_string(),
            role,
            marker: Marker::Point,
            points: Vec::new(),
            labels: Vec::new(),
            uncertainty: None,
        };
        for s in &chosen {
            for p in s
                .points
                .iter()
                .filter(|p| role_of_state(&p.record_state) == role)
            {
                match p.observation {
                    Some(y) => {
                        series.points.push(Point { x: p.time, y });
                        series.labels.push(format!(
                            "{} row {}",
                            s.subject,
                            p.source_row.unwrap_or(0)
                        ));
                    }
                    None => without_value += 1,
                }
            }
        }
        if !series.points.is_empty() {
            spec.series.push(series);
        }
    }
    let missing: usize = chosen
        .iter()
        .flat_map(|s| s.points.iter())
        .filter(|p| p.record_state == "missing")
        .count();
    if missing > 0 {
        spec.notes
            .push(format!("{missing} missing records are not drawn"));
    }
    if without_value > 0 {
        spec.notes.push(format!(
            "{without_value} observation-class records have no value to draw"
        ));
    }
    let mut predicted = Series {
        name: SeriesRole::Predicted.word().into(),
        role: SeriesRole::Predicted,
        marker: Marker::Line,
        points: Vec::new(),
        labels: Vec::new(),
        uncertainty: None,
    };
    let mut population = Series {
        name: SeriesRole::PopulationPredicted.word().into(),
        role: SeriesRole::PopulationPredicted,
        marker: Marker::Line,
        points: Vec::new(),
        labels: Vec::new(),
        uncertainty: None,
    };
    for s in &chosen {
        for p in &s.points {
            predicted.points.push(Point {
                x: p.time,
                y: p.prediction,
            });
            if let Some(y) = p.population_prediction {
                population.points.push(Point { x: p.time, y });
            }
        }
    }
    if !predicted.points.is_empty() {
        if subject.is_some() {
            spec.series.push(predicted);
            if population.points.is_empty() {
                spec.notes.push(
                    "no population prediction: the artifact has no diagnostics report".into(),
                );
            } else {
                spec.series.push(population);
            }
        } else {
            spec.notes
                .push("select a subject to draw its predictions".into());
        }
    }
    spec
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_trace_marks_rejected_steps_with_their_reason() {
        let iterations = vec![
            TraceIteration {
                iteration: 1,
                objective: 10.0,
                gradient_norm: 1.0,
                rejection: None,
            },
            TraceIteration {
                iteration: 2,
                objective: 9.0,
                gradient_norm: 0.5,
                rejection: Some("insufficient decrease".into()),
            },
        ];
        let spec = fit_trace("trace", &iterations);
        assert_eq!(spec.series.len(), 3);
        let rejected = &spec.series[2];
        assert_eq!(rejected.role, SeriesRole::RejectedIteration);
        assert_eq!(rejected.labels, ["insufficient decrease"]);
        assert_eq!(fit_trace("empty", &[]).series.len(), 0);
    }

    #[test]
    fn predictions_are_drawn_for_a_selected_subject_and_states_stay_apart() {
        let subjects = vec![SubjectPredictions {
            subject: "a".into(),
            points: vec![
                PredictedPoint {
                    time: 1.0,
                    prediction: 2.0,
                    observation: Some(2.1),
                    population_prediction: Some(2.5),
                    record_state: "observed".into(),
                    source_row: Some(1),
                },
                PredictedPoint {
                    time: 2.0,
                    prediction: 1.0,
                    observation: Some(0.5),
                    population_prediction: Some(1.5),
                    record_state: "censored".into(),
                    source_row: Some(2),
                },
                PredictedPoint {
                    time: 3.0,
                    prediction: 0.5,
                    observation: None,
                    population_prediction: None,
                    record_state: "missing".into(),
                    source_row: Some(3),
                },
            ],
        }];
        let all = observations_with_predictions("obs", &subjects, None);
        assert!(all.series.iter().all(|s| s.role != SeriesRole::Predicted));
        assert!(all.notes.iter().any(|n| n.contains("select a subject")));
        assert!(all.notes.iter().any(|n| n.starts_with("1 missing")));
        let one = observations_with_predictions("obs", &subjects, Some("a"));
        let roles: Vec<SeriesRole> = one.series.iter().map(|s| s.role).collect();
        assert_eq!(
            roles,
            [
                SeriesRole::Observed,
                SeriesRole::Censored,
                SeriesRole::Predicted,
                SeriesRole::PopulationPredicted
            ]
        );
        assert_eq!(one.series[2].points.len(), 3);
        assert_eq!(
            one.series[3].points.len(),
            2,
            "the population line has the points that carry one"
        );
        assert!(!one
            .notes
            .iter()
            .any(|n| n.contains("no population prediction")));
        assert!(observations_with_predictions("obs", &subjects, Some("b"))
            .series
            .is_empty());
    }

    #[test]
    fn every_record_state_has_a_role_and_a_valueless_record_is_counted() {
        assert_eq!(role_of_state("aggregate"), SeriesRole::Aggregate);
        assert_eq!(role_of_state("excluded"), SeriesRole::Excluded);
        assert_eq!(role_of_state("missing"), SeriesRole::Missing);
        assert_eq!(role_of_state("something"), SeriesRole::Other);
        let subjects = vec![SubjectPredictions {
            subject: "a".into(),
            points: vec![
                PredictedPoint {
                    time: 1.0,
                    prediction: 2.0,
                    observation: None,
                    population_prediction: None,
                    record_state: "excluded".into(),
                    source_row: None,
                },
                PredictedPoint {
                    time: 2.0,
                    prediction: 2.0,
                    observation: Some(3.0),
                    population_prediction: None,
                    record_state: "aggregate".into(),
                    source_row: Some(4),
                },
            ],
        }];
        let spec = observations_with_predictions("obs", &subjects, Some("a"));
        assert!(spec
            .notes
            .iter()
            .any(|n| n == "1 observation-class records have no value to draw"));
        assert!(
            spec.notes
                .iter()
                .any(|n| n.starts_with("no population prediction")),
            "{:?}",
            spec.notes
        );
        assert!(spec
            .series
            .iter()
            .all(|s| s.role != SeriesRole::PopulationPredicted));
        assert_eq!(spec.series[0].role, SeriesRole::Aggregate);
        assert_eq!(spec.series[0].labels, ["a row 4"]);
    }
}
