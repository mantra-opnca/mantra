//! Plots built from a diagnostics report (issue #189, Stage 1): a residual against time or
//! against the prediction, and the eta shrinkage by random effect. A record whose residual
//! could not be produced is counted, with the report's reason where it names one.

use crate::fit::role_of_state;
use crate::{builder, Figure, Geom, RecordIdentity, ReferenceLine, Scale, SeriesData, SeriesRole};
use mantra_engine::diagnostics::{PopulationDiagnostics, ResidualRecord};
use mantra_engine::PredictionRecordState;

/// Which residual of a record is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidualKind {
    Cwres,
    Npde,
    Iwres,
    Wres,
    Res,
    Ires,
    DevRes,
    Geodesic,
}

impl ResidualKind {
    pub const ALL: [ResidualKind; 8] = [
        Self::Cwres,
        Self::Npde,
        Self::Iwres,
        Self::Wres,
        Self::Res,
        Self::Ires,
        Self::DevRes,
        Self::Geodesic,
    ];

    pub fn parse(text: &str) -> Option<Self> {
        Some(match text.to_ascii_lowercase().as_str() {
            "cwres" => Self::Cwres,
            "npde" => Self::Npde,
            "iwres" => Self::Iwres,
            "wres" => Self::Wres,
            "res" => Self::Res,
            "ires" => Self::Ires,
            "dev_res" | "devres" | "deviance" => Self::DevRes,
            "geodesic" | "geodesic_residual" => Self::Geodesic,
            _ => return None,
        })
    }

    /// The report's own name for the residual.
    pub fn name(self) -> &'static str {
        match self {
            Self::Cwres => "cwres",
            Self::Npde => "npde",
            Self::Iwres => "iwres",
            Self::Wres => "wres",
            Self::Res => "res",
            Self::Ires => "ires",
            Self::DevRes => "dev_res",
            Self::Geodesic => "geodesic_residual",
        }
    }

    pub fn of(self, record: &ResidualRecord) -> Option<f64> {
        match self {
            Self::Cwres => record.cwres,
            Self::Npde => record.npde,
            Self::Iwres => record.iwres,
            Self::Wres => record.wres,
            Self::Res => record.res,
            Self::Ires => record.ires,
            Self::DevRes => record.dev_res,
            Self::Geodesic => record.geodesic_residual,
        }
    }
}

/// What the residual is drawn against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidualAxis {
    Time,
    /// The population prediction (`pred`), or the individual one where that is absent.
    Prediction,
}

fn state_word(state: PredictionRecordState) -> &'static str {
    match state {
        PredictionRecordState::Observed => "observed",
        PredictionRecordState::Censored => "censored",
        PredictionRecordState::Aggregate => "aggregate",
        PredictionRecordState::Missing => "missing",
        PredictionRecordState::Excluded => "excluded",
    }
}

/// The subjects of a report, in order.
pub fn subjects(report: &PopulationDiagnostics) -> Vec<String> {
    report
        .subjects
        .iter()
        .map(|s| s.subject.0.clone())
        .collect()
}

/// `kind` against time or the prediction for `subject` (or every subject), by record state,
/// with a zero line; records without that residual are counted, and the report's reasons for
/// an unavailable residual are repeated.
pub fn residuals(
    report: &PopulationDiagnostics,
    kind: ResidualKind,
    against: ResidualAxis,
    subject: Option<&str>,
) -> Figure {
    let x_label = match against {
        ResidualAxis::Time => "Time",
        ResidualAxis::Prediction => "Population prediction",
    };
    let title = match subject {
        Some(s) => format!(
            "{} vs {} (subject {s})",
            kind.name().to_uppercase(),
            x_label.to_lowercase()
        ),
        None => format!(
            "{} vs {}",
            kind.name().to_uppercase(),
            x_label.to_lowercase()
        ),
    };
    let mut figure = Figure::new(
        title,
        Scale::continuous(x_label),
        Scale::continuous(kind.name().to_uppercase()),
    );
    builder::stamp(&mut figure, "residuals");
    figure.provenance.subject = subject.map(str::to_string);
    let chosen = report
        .residuals
        .iter()
        .filter(|r| subject.is_none_or(|s| r.subject.0 == s));
    let mut without = 0usize;
    let mut no_x = 0usize;
    let mut drawn = 0usize;
    for role in [
        SeriesRole::Observed,
        SeriesRole::Censored,
        SeriesRole::Aggregate,
        SeriesRole::Excluded,
        SeriesRole::Missing,
    ] {
        let mut series = SeriesData::new(role.word(), role, Geom::Point);
        for record in chosen
            .clone()
            .filter(|r| role_of_state(state_word(r.record_state)) == role)
        {
            let x = match against {
                ResidualAxis::Time => Some(record.time),
                ResidualAxis::Prediction => record.pred.or(record.ipred),
            };
            match (x, kind.of(record)) {
                (Some(x), Some(y)) => {
                    series.push_record(
                        x,
                        y,
                        format!("{} row {}", record.subject.0, record.source_row),
                        RecordIdentity {
                            subject: Some(record.subject.0.clone()),
                            source_row: Some(record.source_row as u64),
                            replicate: None,
                            endpoint: record.endpoint.as_ref().map(|e| e.0.clone()),
                        },
                    );
                    if x.is_finite() {
                        drawn += 1;
                    }
                }
                (None, _) => no_x += 1,
                (_, None) => without += 1,
            }
        }
        if !series.is_empty() {
            figure.push_series(series);
        }
    }
    if drawn > 0 {
        figure.push_reference("zero", ReferenceLine::Horizontal { y: 0.0 });
    }
    if without > 0 {
        figure
            .notes
            .push(format!("{without} records have no {}", kind.name()));
    }
    if no_x > 0 {
        figure
            .notes
            .push(format!("{no_x} records have no prediction to draw against"));
    }
    for unavailable in report
        .unavailable_residuals
        .iter()
        .filter(|u| u.residual == kind.name())
    {
        figure.notes.push(format!(
            "{} unavailable for {} records: {}",
            unavailable.residual, unavailable.affected_records, unavailable.reason
        ));
    }
    figure
}

/// The observations of `subject` (or of every subject) in a diagnostics report by record state,
/// with the subject's individual (`ipred`) and population (`pred`) predictions as lines: the
/// observations view of an artifact that has a diagnostics report and no event document. The
/// same shape as `fit::observations_with_predictions`, built from the report's own records.
pub fn observations_with_predictions(
    report: &PopulationDiagnostics,
    subject: Option<&str>,
) -> Figure {
    let subjects: Vec<String> = subjects(report);
    let chosen: Vec<&str> = subjects
        .iter()
        .map(String::as_str)
        .filter(|s| subject.is_none_or(|id| *s == id))
        .collect();
    let predictions: Vec<crate::fit::SubjectPredictions> = chosen
        .iter()
        .map(|id| crate::fit::SubjectPredictions {
            subject: id.to_string(),
            points: report
                .residuals
                .iter()
                .filter(|r| r.subject.0 == *id && r.ipred.is_some())
                .map(|r| crate::fit::PredictedPoint {
                    time: r.time,
                    prediction: r.ipred.unwrap_or(f64::NAN),
                    observation: r.observation,
                    population_prediction: r.pred,
                    record_state: state_word(r.record_state).to_string(),
                    source_row: Some(r.source_row as u64),
                    endpoint: r.endpoint.as_ref().map(|e| e.0.clone()),
                })
                .collect(),
        })
        .collect();
    let title = match subject {
        Some(id) => format!("Observations (subject {id})"),
        None => "Observations".to_string(),
    };
    let mut figure = crate::fit::observations_with_predictions(&title, &predictions, subject);
    builder::stamp(&mut figure, "diagnostics_observations_with_predictions");
    let without_ipred = report
        .residuals
        .iter()
        .filter(|r| subject.is_none_or(|id| r.subject.0 == id) && r.ipred.is_none())
        .count();
    if without_ipred > 0 {
        figure.notes.push(format!(
            "{without_ipred} records have no individual prediction and are not drawn"
        ));
    }
    figure
}

/// SD shrinkage per random effect as bars, in percent, with the empirical and population SDs
/// as labels; a bar per effect, in the report's order.
pub fn eta_shrinkage(report: &PopulationDiagnostics) -> Figure {
    let mut figure = Figure::new(
        "Eta shrinkage (SD, percent)",
        Scale::Discrete {
            label: "random effect".into(),
            levels: report
                .eta_shrinkage
                .iter()
                .map(|e| e.name.clone())
                .collect(),
        },
        Scale::continuous("shrinkage %"),
    );
    builder::stamp(&mut figure, "eta_shrinkage");
    let mut series = SeriesData::new(
        "sd shrinkage",
        SeriesRole::Other,
        Geom::Bar {
            baseline: 0.0,
            width: None,
        },
    );
    let mut x = Vec::new();
    let mut y = Vec::new();
    for effect in &report.eta_shrinkage {
        x.push(effect.name.clone());
        y.push(effect.sd_shrinkage_percent);
        series.labels.push(format!(
            "{}: empirical SD {:.4}, population SD {:.4}",
            effect.name, effect.empirical_sd, effect.population_sd
        ));
    }
    if !x.is_empty() {
        series.x = crate::Positions::Levels(x);
        series.y = crate::Positions::finite(y);
        figure.push_series(series);
    }
    figure.notes.push(format!(
        "epsilon SD shrinkage {:.1}% over {} observations",
        report.epsilon_shrinkage.sd_shrinkage_percent, report.epsilon_shrinkage.observation_count
    ));
    figure
}

/// The finite values of `kind` for `subject` (or every subject) over records of the observed
/// state, with the count of records that have none.
fn residual_values(
    report: &PopulationDiagnostics,
    kind: ResidualKind,
    subject: Option<&str>,
) -> (Vec<f64>, usize) {
    let mut values = Vec::new();
    let mut without = 0usize;
    for record in report.residuals.iter().filter(|r| {
        subject.is_none_or(|s| r.subject.0 == s)
            && r.record_state == PredictionRecordState::Observed
    }) {
        match kind.of(record) {
            Some(v) if v.is_finite() => values.push(v),
            _ => without += 1,
        }
    }
    (values, without)
}

/// The distribution of `kind` over observed records: a density histogram with the standard
/// normal density drawn over it (what a well-specified model's CWRES or NPDE follows).
pub fn residual_histogram(
    report: &PopulationDiagnostics,
    kind: ResidualKind,
    subject: Option<&str>,
) -> Result<Figure, crate::stat::StatError> {
    use crate::stat::{Bins, Closed, HistogramRequest, Normalization};
    let (values, without) = residual_values(report, kind, subject);
    let name = kind.name().to_uppercase();
    let request = HistogramRequest {
        bins: Bins::FreedmanDiaconis,
        closed: Closed::Left,
        normalization: Normalization::Density,
    };
    let mut figure = crate::distribution::histogram(
        &format!("{name} distribution"),
        Scale::continuous(name.clone()),
        &[crate::distribution::Group::new(name.clone(), values)],
        &request,
        crate::GroupLayout::Panels,
    )?;
    builder::stamp(&mut figure, "residual_histogram");
    let grid: Vec<f64> = (0..=200).map(|i| -4.0 + 8.0 * i as f64 / 200.0).collect();
    let normal: Vec<f64> = grid
        .iter()
        .map(|z| mantra_types::math::exp(-0.5 * z * z) / (2.0 * std::f64::consts::PI).sqrt())
        .collect();
    let mut reference =
        SeriesData::new("standard normal density", SeriesRole::Reference, Geom::Line);
    reference.x = crate::Positions::finite(grid);
    reference.y = crate::Positions::finite(normal);
    figure.push_series(reference);
    figure.provenance.model_semantic_hash = Some(report.model_hash.clone());
    figure.provenance.subject = subject.map(str::to_string);
    if without > 0 {
        figure.notes.push(format!(
            "{without} observed records have no {}",
            kind.name()
        ));
    }
    figure.notes.push("observed records only; censored, aggregate and excluded records are not in the distribution".into());
    Ok(figure)
}

/// `kind` over observed records against standard-normal quantiles.
pub fn residual_qq(
    report: &PopulationDiagnostics,
    kind: ResidualKind,
    subject: Option<&str>,
) -> Result<Figure, crate::stat::StatError> {
    let (values, without) = residual_values(report, kind, subject);
    let name = kind.name().to_uppercase();
    let mut figure =
        crate::distribution::normal_qq(&format!("Normal QQ of {name}"), &name, &values)?;
    builder::stamp(&mut figure, "residual_qq");
    figure.provenance.model_semantic_hash = Some(report.model_hash.clone());
    figure.provenance.subject = subject.map(str::to_string);
    if without > 0 {
        figure.notes.push(format!(
            "{without} observed records have no {}",
            kind.name()
        ));
    }
    figure.notes.push("observed records only".into());
    Ok(figure)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report() -> PopulationDiagnostics {
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../validation/run-bundle/golden_bundle/diagnostics.json"
        ))
        .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[test]
    fn residuals_are_drawn_by_state_with_a_zero_line_and_absent_ones_counted() {
        let report = report();
        let cwres = crate::flat(&residuals(
            &report,
            ResidualKind::Cwres,
            ResidualAxis::Time,
            None,
        ));
        let drawn = report
            .residuals
            .iter()
            .filter(|r| r.cwres.is_some())
            .count();
        assert_eq!(cwres.point_count(), drawn + 2);
        assert_eq!(cwres.series.last().unwrap().name, "zero");
        // NPDE was not requested in the golden bundle: every record is counted, none drawn.
        let npde = crate::flat(&residuals(
            &report,
            ResidualKind::Npde,
            ResidualAxis::Prediction,
            None,
        ));
        assert_eq!(npde.point_count(), 0);
        assert!(
            npde.notes.iter().any(|n| n.ends_with("have no npde")),
            "{:?}",
            npde.notes
        );
        let one = crate::flat(&residuals(
            &report,
            ResidualKind::Iwres,
            ResidualAxis::Prediction,
            Some(&report.subjects[0].subject.0),
        ));
        assert!(one.point_count() < cwres.point_count());
        assert_eq!(one.x.label, "Population prediction");
        assert_eq!(ResidualKind::parse("CWRES"), Some(ResidualKind::Cwres));
        assert_eq!(ResidualKind::parse("deviance"), Some(ResidualKind::DevRes));
        assert_eq!(ResidualKind::parse("nothing"), None);
    }

    #[test]
    fn a_report_s_observations_carry_both_predictions_for_one_subject() {
        let mut report = report();
        let subject = report.subjects[0].subject.0.clone();
        let all = crate::flat(&observations_with_predictions(&report, None));
        assert!(all.notes.iter().any(|n| n.contains("select a subject")));
        assert!(all.series.iter().all(|s| !matches!(
            s.role,
            SeriesRole::Predicted | SeriesRole::PopulationPredicted
        )));
        let one = crate::flat(&observations_with_predictions(&report, Some(&subject)));
        let roles: Vec<SeriesRole> = one.series.iter().map(|s| s.role).collect();
        assert!(roles.contains(&SeriesRole::Observed), "{roles:?}");
        assert!(roles.contains(&SeriesRole::Predicted), "{roles:?}");
        assert!(
            roles.contains(&SeriesRole::PopulationPredicted),
            "{roles:?}"
        );
        let records = report
            .residuals
            .iter()
            .filter(|r| r.subject.0 == subject)
            .count();
        for role in [SeriesRole::Predicted, SeriesRole::PopulationPredicted] {
            let series = one.series.iter().find(|s| s.role == role).unwrap();
            assert_eq!(series.points.len(), records);
            assert_eq!(series.name, role.word());
        }
        let pred = one
            .series
            .iter()
            .find(|s| s.role == SeriesRole::PopulationPredicted)
            .unwrap();
        let first = report
            .residuals
            .iter()
            .find(|r| r.subject.0 == subject)
            .unwrap();
        assert_eq!(
            pred.points[0].y,
            first.pred.unwrap(),
            "pred is the report's own"
        );
        // A record without an individual prediction is counted, never drawn.
        let index = report
            .residuals
            .iter()
            .position(|r| r.subject.0 == subject)
            .unwrap();
        report.residuals[index].ipred = None;
        let fewer = crate::flat(&observations_with_predictions(&report, Some(&subject)));
        assert!(fewer
            .notes
            .iter()
            .any(|n| n == "1 records have no individual prediction and are not drawn"));
    }

    #[test]
    fn shrinkage_is_one_bar_per_effect_in_percent() {
        let report = report();
        let spec = crate::flat(&eta_shrinkage(&report));
        assert_eq!(spec.kind, crate::v1alpha1::PlotKind::Bar);
        assert_eq!(spec.series[0].points.len(), report.eta_shrinkage.len());
        assert_eq!(spec.series[0].marker, crate::v1alpha1::Marker::Bar);
        assert!(spec.series[0].labels[0].starts_with(&report.eta_shrinkage[0].name));
        assert!(spec.notes[0].starts_with("epsilon SD shrinkage"));
        assert_eq!(subjects(&report).len(), report.subjects.len());
    }

    #[test]
    fn every_kind_names_itself_reads_its_field_and_the_report_s_reasons_are_repeated() {
        let mut report = report();
        for kind in ResidualKind::ALL {
            assert_eq!(ResidualKind::parse(kind.name()), Some(kind));
        }
        let record = &report.residuals[0];
        let values: Vec<Option<f64>> = ResidualKind::ALL.iter().map(|k| k.of(record)).collect();
        assert_eq!(values[0], record.cwres);
        assert_eq!(values[3], record.wres);
        assert_eq!(values[4], record.res);
        assert_eq!(values[5], record.ires);
        assert_eq!(values[6], record.dev_res);
        assert_eq!(values[7], record.geodesic_residual);
        // One record of each state, one without a prediction, and a reason the report names.
        let states = [
            PredictionRecordState::Censored,
            PredictionRecordState::Aggregate,
            PredictionRecordState::Missing,
            PredictionRecordState::Excluded,
        ];
        for (i, state) in states.iter().enumerate() {
            report.residuals[i].record_state = *state;
        }
        report.residuals[5].pred = None;
        report.residuals[5].ipred = None;
        report
            .unavailable_residuals
            .push(mantra_engine::diagnostics::UnavailableResidual {
                endpoint: None,
                residual: "cwres".into(),
                reason: "V is not positive definite for one subject".into(),
                affected_records: 8,
            });
        let spec = crate::flat(&residuals(
            &report,
            ResidualKind::Cwres,
            ResidualAxis::Prediction,
            None,
        ));
        let roles: Vec<SeriesRole> = spec.series.iter().map(|s| s.role).collect();
        for role in [
            SeriesRole::Censored,
            SeriesRole::Aggregate,
            SeriesRole::Missing,
            SeriesRole::Excluded,
        ] {
            assert!(roles.contains(&role), "{roles:?}");
        }
        assert!(spec
            .notes
            .iter()
            .any(|n| n == "1 records have no prediction to draw against"));
        assert!(spec
            .notes
            .iter()
            .any(|n| n.starts_with("cwres unavailable for 8 records")));
        assert!(spec.title.starts_with("CWRES vs population prediction"));
        let time = crate::flat(&residuals(
            &report,
            ResidualKind::Cwres,
            ResidualAxis::Time,
            Some("simple-01"),
        ));
        assert!(time.title.contains("(subject simple-01)"));
    }
}
