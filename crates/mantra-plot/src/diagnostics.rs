//! Plots built from a diagnostics report (issue #189, Stage 1): a residual against time or
//! against the prediction, and the eta shrinkage by random effect. A record whose residual
//! could not be produced is counted, with the report's reason where it names one.

use crate::fit::role_of;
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
    /// The population prediction (`pred`). A record without one is counted, never drawn against
    /// another prediction (issue #439).
    Prediction,
}

/// Which prediction of a record a goodness-of-fit figure draws the observation against (issue
/// #439). Each is `E[Y]` of the endpoint's law at its point, as the report states it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredictionKind {
    Pred,
    Ipred,
    Cpred,
}

impl PredictionKind {
    pub const ALL: [PredictionKind; 3] = [Self::Pred, Self::Ipred, Self::Cpred];

    pub fn parse(text: &str) -> Option<Self> {
        Some(match text.to_ascii_lowercase().as_str() {
            "pred" => Self::Pred,
            "ipred" => Self::Ipred,
            "cpred" => Self::Cpred,
            _ => return None,
        })
    }

    /// The report's own name for the prediction.
    pub fn name(self) -> &'static str {
        match self {
            Self::Pred => "pred",
            Self::Ipred => "ipred",
            Self::Cpred => "cpred",
        }
    }

    /// The definition printed with a figure.
    pub fn definition(self) -> &'static str {
        match self {
            Self::Pred => "PRED: E[Y] of the endpoint's law at eta = 0",
            Self::Ipred => "IPRED: E[Y] of the endpoint's law at the conditional mode of eta",
            Self::Cpred => {
                "CPRED: the first-order linearization of IPRED about the conditional mode, read \
                 at eta = 0 (IPRED - J eta_hat, J = dE[Y]/d eta at the mode), the quantity CWRES \
                 is centred on; not NONMEM's CPRED"
            }
        }
    }

    pub fn of(self, record: &ResidualRecord) -> Option<f64> {
        match self {
            Self::Pred => record.pred,
            Self::Ipred => record.ipred,
            Self::Cpred => record.cpred,
        }
    }
}

/// The observations of a report against `kind`, one panel per endpoint on its own scales, with
/// an identity line (issue #439). Only observed records are drawn; censored, missing, excluded
/// and aggregate records are counted by state, never drawn as observed values. `endpoint`
/// keeps one endpoint; `log` draws both axes on log10, counting records with a non-positive
/// coordinate. A discrete endpoint (one whose records carry a PIT interval) is refused by name:
/// an observation against a location is not its goodness-of-fit view, and its calibration view is
/// not built. A kind the report does not hold is refused by name.
pub fn goodness_of_fit(
    report: &PopulationDiagnostics,
    kind: PredictionKind,
    endpoint: Option<&str>,
    log: bool,
) -> Result<Figure, String> {
    let endpoint_of = |r: &ResidualRecord| r.endpoint.as_ref().map(|e| e.0.clone());
    let chosen: Vec<&ResidualRecord> = report
        .residuals
        .iter()
        .filter(|r| endpoint.is_none_or(|e| endpoint_of(r).as_deref() == Some(e)))
        .collect();
    if let Some(e) = endpoint {
        if chosen.is_empty() {
            let known: std::collections::BTreeSet<String> =
                report.residuals.iter().filter_map(endpoint_of).collect();
            return Err(format!(
                "the report has no record of endpoint `{e}` (endpoints: {}); a single-endpoint \
                 report names no endpoint",
                known.into_iter().collect::<Vec<_>>().join(", ")
            ));
        }
    }
    if let Some(discrete) = chosen.iter().find(|r| r.pit_lower.is_some()) {
        return Err(format!(
            "endpoint {} is discrete: an observation against a location is not its \
             goodness-of-fit view, and the calibration view (observed against expected \
             frequency) is not built (issue #439); filter to a continuous endpoint with \
             --endpoint",
            endpoint_of(discrete).unwrap_or_else(|| "of the report".into())
        ));
    }
    let observed: Vec<&&ResidualRecord> = chosen
        .iter()
        .filter(|r| r.record_state == PredictionRecordState::Observed)
        .collect();
    if !observed.is_empty() && observed.iter().all(|r| kind.of(r).is_none()) {
        return Err(format!(
            "the report holds no {} for any observed record{}",
            kind.name(),
            match kind {
                PredictionKind::Cpred => {
                    " (it is written where CWRES is formed: a single-level diagnostics report \
                     from this version or later)"
                }
                PredictionKind::Pred | PredictionKind::Ipred => "",
            }
        ));
    }
    let transform = if log {
        mantra_plot_spec::Transform::Log10
    } else {
        mantra_plot_spec::Transform::Linear
    };
    let label = kind.name().to_uppercase();
    let mut figure = Figure::new(
        format!("Observations vs {label}"),
        Scale::continuous(label.clone()).with_transform(transform),
        Scale::continuous("Observation").with_transform(transform),
    );
    builder::stamp(&mut figure, "goodness_of_fit");
    let mut series = SeriesData::new("observed", SeriesRole::Observed, Geom::Point);
    let (mut without, mut nonpositive) = (0usize, 0usize);
    for record in &observed {
        let (Some(x), Some(y)) = (kind.of(record), record.observation) else {
            without += 1;
            continue;
        };
        if log && (x <= 0.0 || y <= 0.0) {
            nonpositive += 1;
            continue;
        }
        series.push_record(
            x,
            y,
            format!("{} row {}", record.subject.0, record.source_row),
            RecordIdentity {
                subject: Some(record.subject.0.clone()),
                source_row: Some(record.source_row as u64),
                replicate: None,
                endpoint: endpoint_of(record),
            },
        );
    }
    let drawn = series.len();
    let endpoints: Vec<String> = {
        let mut seen = Vec::new();
        for record in &observed {
            if let Some(e) = endpoint_of(record) {
                if !seen.contains(&e) {
                    seen.push(e);
                }
            }
        }
        seen
    };
    if !series.is_empty() {
        figure.push_series(series);
        figure.push_reference("identity", ReferenceLine::Identity);
        figure
            .notes
            .push("line: observation = prediction (identity)".to_string());
    }
    if endpoints.len() > 1 {
        figure.facet = Some(mantra_plot_spec::Facet::Wrap {
            variables: vec![mantra_plot_spec::FacetVariable {
                column: "endpoint".into(),
                label: "endpoint".into(),
                levels: endpoints.clone(),
            }],
            columns: endpoints.len().min(3) as u32,
            scales: mantra_plot_spec::FacetScales::Free,
            empty: mantra_plot_spec::EmptyPanels::Show,
        });
        figure
            .notes
            .push("one panel per endpoint, each on its own scales and in its own unit".to_string());
    }
    figure.notes.push(kind.definition().to_string());
    figure.notes.push(format!("{drawn} observed records drawn"));
    for (state, word) in [
        (PredictionRecordState::Censored, "censored"),
        (PredictionRecordState::Missing, "missing"),
        (PredictionRecordState::Excluded, "excluded"),
        (PredictionRecordState::Aggregate, "aggregate"),
    ] {
        let count = chosen.iter().filter(|r| r.record_state == state).count();
        if count > 0 {
            figure
                .notes
                .push(format!("{count} {word} records counted, not drawn"));
        }
    }
    if without > 0 {
        figure.notes.push(format!(
            "{without} observed records have no {} and are not drawn",
            kind.name()
        ));
    }
    if nonpositive > 0 {
        figure.notes.push(format!(
            "{nonpositive} observed records with a non-positive coordinate are not drawn on log \
             axes"
        ));
    }
    Ok(figure)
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
        for record in chosen.clone().filter(|r| role_of(r.record_state) == role) {
            let x = match against {
                ResidualAxis::Time => Some(record.time),
                ResidualAxis::Prediction => record.pred,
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
                    record_state: r.record_state,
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
        .map(|z| crate::stat::standard_normal_density(*z))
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
    fn goodness_of_fit_draws_observed_records_against_the_kind_with_an_identity_line() {
        let mut report = report();
        let observed = report
            .residuals
            .iter()
            .filter(|r| r.record_state == PredictionRecordState::Observed)
            .count();
        let figure = goodness_of_fit(&report, PredictionKind::Ipred, None, false).unwrap();
        let flat = crate::flat(&figure);
        assert_eq!(
            flat.point_count(),
            observed + 2,
            "points and the identity line"
        );
        assert_eq!(flat.series.last().unwrap().name, "identity");
        assert_eq!(flat.x.label, "IPRED");
        assert!(flat.notes.iter().any(|n| n.starts_with("IPRED: E[Y]")));
        // Each point is the record's own pair.
        let first = report
            .residuals
            .iter()
            .find(|r| r.record_state == PredictionRecordState::Observed)
            .unwrap();
        let points = &flat.series[0].points;
        assert_eq!(
            (points[0].x, points[0].y),
            (first.ipred.unwrap(), first.observation.unwrap())
        );
        // A report from before CPRED holds none: refused by name, never drawn as another kind.
        let mut before = report.clone();
        before.residuals.iter_mut().for_each(|r| r.cpred = None);
        let error = goodness_of_fit(&before, PredictionKind::Cpred, None, false).unwrap_err();
        assert!(error.contains("no cpred"), "{error}");
        // The fixture's report holds it: each point is the record's own CPRED.
        let cpred =
            crate::flat(&goodness_of_fit(&report, PredictionKind::Cpred, None, false).unwrap());
        assert_eq!(cpred.series[0].points[0].x, first.cpred.unwrap());
        // A censored record is counted, never drawn as an observed value.
        let index = report
            .residuals
            .iter()
            .position(|r| r.record_state == PredictionRecordState::Observed)
            .unwrap();
        report.residuals[index].record_state = PredictionRecordState::Censored;
        let censored =
            crate::flat(&goodness_of_fit(&report, PredictionKind::Pred, None, true).unwrap());
        assert_eq!(censored.point_count(), observed - 1 + 2);
        assert!(censored
            .notes
            .iter()
            .any(|n| n == "1 censored records counted, not drawn"));
        // A discrete endpoint's records carry a PIT interval: refused by name.
        report.residuals[index + 1].pit_lower = Some(0.1);
        let error = goodness_of_fit(&report, PredictionKind::Pred, None, false).unwrap_err();
        assert!(error.contains("is discrete"), "{error}");
        // An endpoint the report lacks is refused by name.
        let error =
            goodness_of_fit(&report, PredictionKind::Pred, Some("NONE"), false).unwrap_err();
        assert!(error.contains("no record of endpoint `NONE`"), "{error}");
        assert_eq!(PredictionKind::parse("CPRED"), Some(PredictionKind::Cpred));
        assert_eq!(PredictionKind::parse("epred"), None);
    }

    #[test]
    fn goodness_of_fit_panels_endpoints_and_counts_what_it_cannot_draw() {
        let mut report = report();
        let total = report.residuals.len();
        let half = total / 2;
        for (i, record) in report.residuals.iter_mut().enumerate() {
            let id = if i < half { "CP" } else { "PD" };
            record.endpoint = Some(mantra_types::SemanticId(id.into()));
        }
        // One endpoint kept: only its records are drawn, and no facet is made.
        let cp = goodness_of_fit(&report, PredictionKind::Pred, Some("CP"), false).unwrap();
        assert_eq!(crate::flat(&cp).point_count(), half + 2);
        assert!(cp.facet.is_none());
        assert!(cp
            .notes
            .iter()
            .any(|n| n == &format!("{half} observed records drawn")));
        // Both endpoints: a free-scaled panel per endpoint, in the order the records meet them.
        let both = goodness_of_fit(&report, PredictionKind::Pred, None, false).unwrap();
        match both.facet.as_ref().unwrap() {
            mantra_plot_spec::Facet::Wrap {
                variables,
                columns,
                scales,
                ..
            } => {
                assert_eq!(variables[0].column, "endpoint");
                assert_eq!(variables[0].levels, ["CP", "PD"]);
                assert_eq!(*columns, 2);
                assert_eq!(*scales, mantra_plot_spec::FacetScales::Free);
            }
            other => panic!("{other:?}"),
        }
        assert!(both
            .notes
            .iter()
            .any(|n| n == "one panel per endpoint, each on its own scales and in its own unit"));
        // No IPRED anywhere: refused by name, with no CPRED explanation appended.
        let mut no_ipred = report.clone();
        no_ipred.residuals.iter_mut().for_each(|r| r.ipred = None);
        assert_eq!(
            goodness_of_fit(&no_ipred, PredictionKind::Ipred, None, false).unwrap_err(),
            "the report holds no ipred for any observed record"
        );
        // A record with no observation and one with a negative prediction on log axes are
        // counted, each by its own reason, never drawn.
        report.residuals[0].observation = None;
        report.residuals[1].pred = Some(-1.0);
        let linear = goodness_of_fit(&report, PredictionKind::Pred, None, false).unwrap();
        assert_eq!(crate::flat(&linear).point_count(), total - 1 + 2);
        assert!(linear
            .notes
            .iter()
            .any(|n| n == "1 observed records have no pred and are not drawn"));
        assert!(!linear.notes.iter().any(|n| n.contains("non-positive")));
        let log = goodness_of_fit(&report, PredictionKind::Pred, None, true).unwrap();
        assert_eq!(crate::flat(&log).point_count(), total - 2 + 2);
        assert!(log
            .notes
            .iter()
            .any(|n| n
                == "1 observed records with a non-positive coordinate are not drawn on log axes"));
        assert!(log
            .notes
            .iter()
            .any(|n| n == &format!("{} observed records drawn", total - 2)));
    }

    #[test]
    fn residual_distributions_count_records_without_the_kind_and_refuse_an_empty_one() {
        let mut report = report();
        let error = residual_histogram(&report, ResidualKind::Npde, None).unwrap_err();
        assert_eq!(
            error.to_string(),
            "a histogram of no finite values has no range to bin"
        );
        report.residuals[0].cwres = None;
        report.residuals[1].cwres = Some(f64::NAN);
        let histogram = residual_histogram(&report, ResidualKind::Cwres, None).unwrap();
        assert!(histogram
            .notes
            .iter()
            .any(|n| n == "2 observed records have no cwres"));
        assert_eq!(histogram.title, "CWRES distribution");
        let qq = residual_qq(&report, ResidualKind::Cwres, None).unwrap();
        assert!(qq
            .notes
            .iter()
            .any(|n| n == "2 observed records have no cwres"));
        assert_eq!(qq.notes.last().unwrap(), "observed records only");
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
