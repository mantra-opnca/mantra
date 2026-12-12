//! A QSP calibration's fitted view (issue #329, `docs/qsp.md` "Residual and trajectory views"):
//! `mantra qsp simulate --fit` drawn as one panel per experiment and endpoint. The fit's
//! trajectory is a line, each observed record a point (a validation experiment's in its own layer,
//! named a held-out protocol prediction), each band an error bar at the record's time, and every
//! missing, excluded or censored record its own layer at its prediction, so nothing is dropped.

use crate::{
    EmptyPanels, Facet, FacetScales, FacetVariable, Figure, Geom, IntervalDefinition, Positions,
    Qualification, RecordIdentity, Scale, SeriesData, SeriesInterval, SeriesRole,
};

use mantra_qsp::trajectories::Trajectories;
use mantra_qsp::view::{BandMethod, RecordRole, RecordState};

/// The figure of a fitted view; refused when the trajectories carry no fit.
pub fn fitted(view: &Trajectories) -> Result<Figure, String> {
    let fitted = view.fitted.as_ref().ok_or(
        "these trajectories carry no fit: write them with `mantra qsp simulate --fit`".to_string(),
    )?;
    let mut figure = Figure::new(
        format!("{}: fitted trajectories", view.protocol),
        Scale::continuous("Time"),
        Scale::continuous("Value"),
    );
    crate::builder::stamp(&mut figure, "qsp_fit");
    figure.provenance.model_semantic_hash = Some(view.model_semantic_hash.clone());
    figure.notes.push(format!(
        "objective {}; residuals on the scale {}",
        fitted.objective_name, fitted.residual_scale
    ));
    let identity = |experiment: &str, endpoint: &str, row: Option<usize>| RecordIdentity {
        subject: Some(experiment.to_string()),
        source_row: row.map(|r| r as u64),
        endpoint: Some(endpoint.to_string()),
        ..RecordIdentity::default()
    };

    let mut lines = SeriesData::new("fitted trajectory", SeriesRole::Predicted, Geom::Line);
    let mut groups = Vec::new();
    let mut experiments: Vec<String> = Vec::new();
    let mut endpoints: Vec<String> = Vec::new();
    for experiment in &view.experiments {
        experiments.push(experiment.id.clone());
        if let Some(failure) = &experiment.failure {
            figure.notes.push(format!(
                "experiment {} could not be simulated: {failure}",
                experiment.id
            ));
        }
        for endpoint in &experiment.endpoints {
            if !endpoints.contains(&endpoint.endpoint) {
                endpoints.push(endpoint.endpoint.clone());
            }
            for (t, v) in endpoint.times.iter().zip(&endpoint.values) {
                lines.push_record(
                    *t,
                    *v,
                    format!("{} {} at {t}", experiment.id, endpoint.endpoint),
                    identity(&experiment.id, &endpoint.endpoint, None),
                );
                groups.push(format!("{} {}", experiment.id, endpoint.endpoint));
            }
        }
    }
    lines.group = Some(groups);
    if !lines.is_empty() {
        figure.push_series(lines);
    }

    // The bands first, so the points are drawn over them.
    if let Some(band) = &fitted.band {
        let rows: Vec<_> = fitted
            .records
            .iter()
            .filter(|r| r.band.is_some() && r.prediction.is_some())
            .collect();
        let mut bars = SeriesData::new(
            format!("{:.0}% band under the measurement law", 100.0 * band.level),
            SeriesRole::SimulatedStatistic,
            Geom::ErrorBar,
        );
        bars.x = Positions::finite(rows.iter().map(|r| r.time));
        bars.y = Positions::finite(rows.iter().map(|r| r.prediction.unwrap()));
        bars.identity = rows
            .iter()
            .map(|r| identity(&r.experiment, &r.endpoint, Some(r.row)))
            .collect();
        let description = match band.method {
            BandMethod::MeasurementLawDraws => format!(
                "Hyndman-Fan type 7 quantiles of {} keyed draws (seed {}) from each endpoint's \
                 declared residual law at the record's prediction",
                band.draws.unwrap_or_default(),
                band.seed.unwrap_or_default()
            ),
            BandMethod::KnownInverseVarianceClosedForm => {
                "T^-1(T(h) -/+ z / sqrt(w)) from known_inverse_variance weights".to_string()
            }
        };
        bars.interval = Some(SeriesInterval {
            definition: IntervalDefinition {
                source: Some(fitted.objective_name.clone()),
                level: Some(band.level),
                qualification: Qualification::NotStated,
                ..IntervalDefinition::described(description)
            },
            xmin: None,
            xmax: None,
            ymin: Some(rows.iter().map(|r| r.band.map(|b| b[0])).collect()),
            ymax: Some(rows.iter().map(|r| r.band.map(|b| b[1])).collect()),
        });
        if !bars.is_empty() {
            figure.push_series(bars);
        }
    }

    let layer = |name: &str,
                 role: SeriesRole,
                 keep: &dyn Fn(&mantra_qsp::view::RecordResidual) -> bool,
                 at_observation: bool| {
        let mut series = SeriesData::new(name, role, Geom::Point);
        for r in fitted.records.iter().filter(|r| keep(r)) {
            let y = if at_observation {
                r.observation
            } else {
                r.prediction
            };
            if let Some(y) = y {
                series.push_record(
                    r.time,
                    y,
                    format!("{} {} row {}", r.experiment, r.endpoint, r.row),
                    identity(&r.experiment, &r.endpoint, Some(r.row)),
                );
            }
        }
        series
    };
    let observed = |role: RecordRole| {
        move |r: &mantra_qsp::view::RecordResidual| {
            r.state == RecordState::Observed && r.role == role
        }
    };
    let state = |state: RecordState| move |r: &mantra_qsp::view::RecordResidual| r.state == state;
    for series in [
        layer(
            "observed (calibration)",
            SeriesRole::Observed,
            &observed(RecordRole::Calibration),
            true,
        ),
        layer(
            "observed (held-out protocol prediction)",
            SeriesRole::ObservedStatistic,
            &observed(RecordRole::HeldOutProtocolPrediction),
            true,
        ),
        layer(
            "censored record (at its prediction)",
            SeriesRole::Censored,
            &state(RecordState::Censored),
            false,
        ),
        layer(
            "missing record (at its prediction)",
            SeriesRole::Missing,
            &state(RecordState::Missing),
            false,
        ),
        layer(
            "excluded record (at its prediction)",
            SeriesRole::Excluded,
            &state(RecordState::Excluded),
            false,
        ),
    ] {
        if !series.is_empty() {
            figure.push_series(series);
        }
    }
    let unplaced = fitted
        .records
        .iter()
        .filter(|r| r.prediction.is_none())
        .count();
    if unplaced > 0 {
        figure.notes.push(format!(
            "{unplaced} records have no prediction (their experiment failed) and are not drawn"
        ));
    }

    let mut variables = Vec::new();
    if experiments.len() > 1 {
        variables.push(FacetVariable {
            column: "subject".into(),
            label: "experiment".into(),
            levels: experiments,
        });
    }
    let columns = endpoints.len().max(1) as u32;
    if endpoints.len() > 1 {
        variables.push(FacetVariable {
            column: "endpoint".into(),
            label: "endpoint".into(),
            levels: endpoints,
        });
    }
    if !variables.is_empty() {
        figure.facet = Some(Facet::Wrap {
            columns,
            variables,
            scales: FacetScales::FreeY,
            empty: EmptyPanels::Show,
        });
    }
    Ok(figure)
}
