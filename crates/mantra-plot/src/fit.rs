//! Plots built from a fit result (issue #189, Stage 1): the outer trace and a subject's
//! observations beside its individual prediction. The fit result has no schema of its own, so
//! the inputs here are the few fields the plots read, filled by whoever parsed the result.

use crate::{builder, Figure, Geom, RecordIdentity, Scale, SeriesData, SeriesRole};
use mantra_engine::PredictionRecordState;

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
    /// The record's own state.
    pub record_state: PredictionRecordState,
    pub source_row: Option<u64>,
    /// The record's endpoint, where the model has several: lines are never joined across them.
    pub endpoint: Option<String>,
}

/// The outer iterations a fit result (`estimates.json`) stores, read from its JSON: each one's
/// `iteration`, `objective`, `gradient_norm` and `rejection_reason`. `None` where the result
/// holds no `iterations` array.
pub fn trace_of_result(result: &serde_json::Value) -> Option<Vec<TraceIteration>> {
    let iterations = result.get("iterations")?.as_array()?;
    Some(
        iterations
            .iter()
            .map(|it| TraceIteration {
                iteration: it.get("iteration").and_then(|v| v.as_u64()).unwrap_or(0),
                objective: it
                    .get("objective")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(f64::NAN),
                gradient_norm: it
                    .get("gradient_norm")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(f64::NAN),
                rejection: match it.get("rejection_reason") {
                    None | Some(serde_json::Value::Null) => None,
                    Some(serde_json::Value::String(s)) => Some(s.clone()),
                    Some(other) => Some(other.to_string()),
                },
            })
            .collect(),
    )
}

/// The role a record state's observation is drawn under: every state its own.
pub fn role_of(state: PredictionRecordState) -> SeriesRole {
    match state {
        PredictionRecordState::Observed => SeriesRole::Observed,
        PredictionRecordState::Censored => SeriesRole::Censored,
        PredictionRecordState::Aggregate => SeriesRole::Aggregate,
        PredictionRecordState::Missing => SeriesRole::Missing,
        PredictionRecordState::Excluded => SeriesRole::Excluded,
    }
}

/// Objective and gradient norm per outer iteration, each a line, rejected steps as points
/// labelled with the rejection's name.
pub fn fit_trace(title: &str, iterations: &[TraceIteration]) -> Figure {
    let mut figure = Figure::new(
        title,
        Scale::continuous("iteration"),
        Scale::continuous("value"),
    );
    builder::stamp(&mut figure, "fit_trace");
    let mut objective = SeriesData::new("objective", SeriesRole::Iteration, Geom::Line);
    let mut gradient = SeriesData::new("gradient norm", SeriesRole::Other, Geom::Line);
    let mut rejected = SeriesData::new("rejected step", SeriesRole::RejectedIteration, Geom::Point);
    for it in iterations {
        let x = it.iteration as f64;
        objective.push_labeled(x, it.objective, format!("iteration {}", it.iteration));
        gradient.push(x, it.gradient_norm);
        if let Some(rejection) = &it.rejection {
            rejected.push_labeled(x, it.objective, rejection.clone());
        }
    }
    for series in [objective, gradient, rejected] {
        if !series.is_empty() {
            figure.push_series(series);
        }
    }
    figure
}

/// The observations of `subject` (or of every subject) by their record state, and the
/// selected subject's individual prediction as a line, with its population prediction as a
/// second line where the points carry one (a note says so where none does). With no subject
/// selected neither prediction is drawn and the figure says so; a record with no observation is
/// counted.
pub fn observations_with_predictions(
    title: &str,
    subjects: &[SubjectPredictions],
    subject: Option<&str>,
) -> Figure {
    let mut figure = Figure::new(
        title,
        Scale::continuous("Time"),
        Scale::continuous("Observation"),
    );
    builder::stamp(&mut figure, "observations_with_predictions");
    figure.provenance.subject = subject.map(str::to_string);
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
        let mut series = SeriesData::new(role.word(), role, Geom::Point);
        for s in &chosen {
            for p in s.points.iter().filter(|p| role_of(p.record_state) == role) {
                match p.observation {
                    Some(y) => series.push_record(
                        p.time,
                        y,
                        format!("{} row {}", s.subject, p.source_row.unwrap_or(0)),
                        RecordIdentity {
                            subject: Some(s.subject.clone()),
                            source_row: p.source_row,
                            endpoint: p.endpoint.clone(),
                            ..RecordIdentity::default()
                        },
                    ),
                    None => without_value += 1,
                }
            }
        }
        if !series.is_empty() {
            figure.push_series(series);
        }
    }
    let missing: usize = chosen
        .iter()
        .flat_map(|s| s.points.iter())
        .filter(|p| p.record_state == PredictionRecordState::Missing)
        .count();
    if missing > 0 {
        figure
            .notes
            .push(format!("{missing} missing records are not drawn"));
    }
    if without_value > 0 {
        figure.notes.push(format!(
            "{without_value} observation-class records have no value to draw"
        ));
    }
    let mut predicted = SeriesData::new(
        SeriesRole::Predicted.word(),
        SeriesRole::Predicted,
        Geom::Line,
    );
    let mut population = SeriesData::new(
        SeriesRole::PopulationPredicted.word(),
        SeriesRole::PopulationPredicted,
        Geom::Line,
    );
    let (mut predicted_lines, mut population_lines) = (Vec::new(), Vec::new());
    for s in &chosen {
        for p in &s.points {
            let identity = RecordIdentity {
                subject: Some(s.subject.clone()),
                source_row: p.source_row,
                endpoint: p.endpoint.clone(),
                ..RecordIdentity::default()
            };
            let line = p.endpoint.clone().unwrap_or_default();
            let label = format!("{} row {}", s.subject, p.source_row.unwrap_or(0));
            predicted.push_record(p.time, p.prediction, label.clone(), identity.clone());
            predicted_lines.push(line.clone());
            if let Some(y) = p.population_prediction {
                population.push_record(p.time, y, label, identity);
                population_lines.push(line);
            }
        }
    }
    // Several endpoints are each their own line (one subject's predictions are drawn).
    if chosen
        .iter()
        .any(|s| s.points.iter().any(|p| p.endpoint.is_some()))
    {
        predicted.group = Some(predicted_lines);
        population.group = Some(population_lines);
    }
    if !predicted.is_empty() {
        if subject.is_some() {
            figure.push_series(predicted);
            if population.is_empty() {
                figure.notes.push(
                    "no population prediction: the artifact has no diagnostics report".into(),
                );
            } else {
                figure.push_series(population);
            }
        } else {
            figure
                .notes
                .push("select a subject to draw its predictions".into());
        }
    }
    figure
}

/// `base` (a document's own observations) with the individual and population prediction layers
/// of `fitted` drawn over it, and `fitted`'s notes about those predictions; the title is
/// `fitted`'s. The predictions keep their own tables and roles.
pub fn overlay_predictions(mut base: Figure, fitted: &Figure) -> Figure {
    for layer in &fitted.layers {
        if matches!(
            layer.role,
            SeriesRole::Predicted | SeriesRole::PopulationPredicted
        ) {
            base.adopt_layer(fitted, &layer.id);
        }
    }
    for note in &fitted.notes {
        if note.contains("select a subject") || note.contains("population prediction") {
            base.notes.push(note.clone());
        }
    }
    base.title = fitted.title.clone();
    builder::stamp(&mut base, "observations_with_predictions");
    base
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
        let spec = crate::flat(&fit_trace("trace", &iterations));
        assert_eq!(spec.series.len(), 3);
        let rejected = &spec.series[2];
        assert_eq!(rejected.role, SeriesRole::RejectedIteration);
        assert_eq!(rejected.labels, ["insufficient decrease"]);
        assert_eq!(crate::flat(&fit_trace("empty", &[])).series.len(), 0);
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
                    record_state: PredictionRecordState::Observed,
                    source_row: Some(1),
                    endpoint: None,
                },
                PredictedPoint {
                    time: 2.0,
                    prediction: 1.0,
                    observation: Some(0.5),
                    population_prediction: Some(1.5),
                    record_state: PredictionRecordState::Censored,
                    source_row: Some(2),
                    endpoint: None,
                },
                PredictedPoint {
                    time: 3.0,
                    prediction: 0.5,
                    observation: None,
                    population_prediction: None,
                    record_state: PredictionRecordState::Missing,
                    source_row: Some(3),
                    endpoint: None,
                },
            ],
        }];
        let all = crate::flat(&observations_with_predictions("obs", &subjects, None));
        assert!(all.series.iter().all(|s| s.role != SeriesRole::Predicted));
        assert!(all.notes.iter().any(|n| n.contains("select a subject")));
        assert!(all.notes.iter().any(|n| n.starts_with("1 missing")));
        let one = crate::flat(&observations_with_predictions("obs", &subjects, Some("a")));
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
        assert!(
            crate::flat(&observations_with_predictions("obs", &subjects, Some("b")))
                .series
                .is_empty()
        );
    }

    #[test]
    fn every_record_state_has_a_role_and_a_valueless_record_is_counted() {
        assert_eq!(
            role_of(PredictionRecordState::Aggregate),
            SeriesRole::Aggregate
        );
        assert_eq!(
            role_of(PredictionRecordState::Excluded),
            SeriesRole::Excluded
        );
        assert_eq!(role_of(PredictionRecordState::Missing), SeriesRole::Missing);
        let subjects = vec![SubjectPredictions {
            subject: "a".into(),
            points: vec![
                PredictedPoint {
                    time: 1.0,
                    prediction: 2.0,
                    observation: None,
                    population_prediction: None,
                    record_state: PredictionRecordState::Excluded,
                    source_row: None,
                    endpoint: None,
                },
                PredictedPoint {
                    time: 2.0,
                    prediction: 2.0,
                    observation: Some(3.0),
                    population_prediction: None,
                    record_state: PredictionRecordState::Aggregate,
                    source_row: Some(4),
                    endpoint: None,
                },
            ],
        }];
        let spec = crate::flat(&observations_with_predictions("obs", &subjects, Some("a")));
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
