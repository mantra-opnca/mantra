//! Plots built from a diagnostics report (issue #189, Stage 1): a residual against time or
//! against the prediction, and the eta shrinkage by random effect. A record whose residual
//! could not be produced is counted, with the report's reason where it names one.

use crate::fit::role_of;
use crate::{builder, Figure, Geom, RecordIdentity, ReferenceLine, Scale, SeriesData, SeriesRole};
use mantra_engine::diagnostics::{PopulationDiagnostics, ResidualRecord};
use mantra_engine::{PredictionRecordState, SimulationReport};
use std::collections::BTreeMap;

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
/// #439). Each is `E[Y]` of the endpoint's law at its point, as the report states it; EPRED is
/// read from a simulation of the same design (`SimulationMeans`), never from the report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredictionKind {
    Pred,
    Ipred,
    Cpred,
    Epred,
}

impl PredictionKind {
    pub const ALL: [PredictionKind; 4] = [Self::Pred, Self::Ipred, Self::Cpred, Self::Epred];

    pub fn parse(text: &str) -> Option<Self> {
        Some(match text.to_ascii_lowercase().as_str() {
            "pred" => Self::Pred,
            "ipred" => Self::Ipred,
            "cpred" => Self::Cpred,
            "epred" => Self::Epred,
            _ => return None,
        })
    }

    /// The report's own name for the prediction.
    pub fn name(self) -> &'static str {
        match self {
            Self::Pred => "pred",
            Self::Ipred => "ipred",
            Self::Cpred => "cpred",
            Self::Epred => "epred",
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
            Self::Epred => {
                "EPRED: the mean of the record's simulated observations over a simulation's \
                 replicates (random effects drawn from their prior, residual error drawn), a \
                 Monte Carlo estimate of the marginal E[Y]; a record any replicate did not \
                 simulate has none"
            }
        }
    }

    /// The record's value of the kind: from the report, or for EPRED from the simulation means.
    pub fn of_with(self, record: &ResidualRecord, means: Option<&SimulationMeans>) -> Option<f64> {
        match self {
            Self::Pred => record.pred,
            Self::Ipred => record.ipred,
            Self::Cpred => record.cpred,
            Self::Epred => means.and_then(|m| m.mean_of(record)),
        }
    }

    pub fn of(self, record: &ResidualRecord) -> Option<f64> {
        self.of_with(record, None)
    }
}

/// The key a simulation's record and a diagnostics record share: subject, source row, endpoint.
type RecordKey = (String, usize, Option<String>);

/// EPRED by record (issue #439): the mean of each design record's simulated observations over a
/// simulation's replicates. A record that some replicate did not simulate (a failed subject, a
/// censored draw with no value) has no mean and is counted, never averaged over fewer replicates.
#[derive(Debug, Clone)]
pub struct SimulationMeans {
    means: BTreeMap<RecordKey, f64>,
    pub replicates: usize,
    /// Design records lacking a simulated value in at least one replicate.
    pub incomplete: usize,
}

impl SimulationMeans {
    /// Reads a simulation of the report's own fitted model (`simulate --fit`, the model hash
    /// checked) with random effects and residual error both drawn; grid records are left out.
    pub fn from_simulation(
        simulation: &SimulationReport,
        model_hash: &str,
    ) -> Result<Self, String> {
        if simulation.model_hash != model_hash {
            return Err(format!(
                "the simulation is of model {}, the diagnostics of {model_hash}: EPRED is read \
                 only from a simulation of the same model",
                simulation.model_hash
            ));
        }
        let provenance = &simulation.provenance;
        if !(provenance.with_random_effects && provenance.with_residual_noise) {
            return Err(
                "EPRED is the mean of simulated observations with random effects and \
                        residual error both drawn; this simulation omits one"
                    .into(),
            );
        }
        let replicates = provenance.replicates;
        let mut sums: BTreeMap<RecordKey, (f64, usize)> = BTreeMap::new();
        let mut seen: BTreeMap<RecordKey, usize> = BTreeMap::new();
        for record in simulation.records.iter().filter(|r| !r.grid) {
            let key = (
                record.subject.0.clone(),
                record.source_row,
                record.endpoint.as_ref().map(|e| e.0.clone()),
            );
            *seen.entry(key.clone()).or_default() += 1;
            if let Some(y) = record.simulated_observation {
                let entry = sums.entry(key).or_insert((0.0, 0));
                entry.0 += y;
                entry.1 += 1;
            }
        }
        let mut means = BTreeMap::new();
        let mut incomplete = 0;
        for (key, _) in seen {
            match sums.get(&key) {
                Some((sum, n)) if *n == replicates => {
                    means.insert(key, sum / replicates as f64);
                }
                _ => incomplete += 1,
            }
        }
        Ok(Self {
            means,
            replicates,
            incomplete,
        })
    }

    pub fn mean_of(&self, record: &ResidualRecord) -> Option<f64> {
        self.means
            .get(&(
                record.subject.0.clone(),
                record.source_row,
                record.endpoint.as_ref().map(|e| e.0.clone()),
            ))
            .copied()
    }
}

/// The observations of a report against `kind`, one panel per endpoint on its own scales, with
/// an identity line (issue #439). Observed records are drawn; a censored record is drawn at its
/// one declared limit with its own marker, never as an observed value; missing, excluded and
/// aggregate records are counted by state. `endpoint`
/// keeps one endpoint; `log` draws both axes on log10, counting records with a non-positive
/// coordinate. A discrete endpoint (one whose records carry a PIT interval) is refused by name:
/// an observation against a location is not its goodness-of-fit view, and its calibration view is
/// not built. A kind the report does not hold is refused by name.
pub fn goodness_of_fit(
    report: &PopulationDiagnostics,
    kind: PredictionKind,
    endpoint: Option<&str>,
    log: bool,
    means: Option<&SimulationMeans>,
) -> Result<Figure, String> {
    if kind == PredictionKind::Epred && means.is_none() {
        return Err(
            "EPRED is read from a simulation of the fitted model (--simulation), never \
                    from the diagnostics report"
                .into(),
        );
    }
    let value = |r: &ResidualRecord| kind.of_with(r, means);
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
             goodness-of-fit view; draw its calibration view (--view calibration --bins N) or \
             filter to a continuous endpoint with --endpoint",
            endpoint_of(discrete).unwrap_or_else(|| "of the report".into())
        ));
    }
    let observed: Vec<&&ResidualRecord> = chosen
        .iter()
        .filter(|r| r.record_state == PredictionRecordState::Observed)
        .collect();
    if !observed.is_empty() && observed.iter().all(|r| value(r).is_none()) {
        return Err(format!(
            "the report holds no {} for any observed record{}",
            kind.name(),
            match kind {
                PredictionKind::Cpred => {
                    " (it is written where CWRES is formed: a single-level diagnostics report \
                     from this version or later)"
                }
                PredictionKind::Epred => {
                    " (the simulation holds a value in every replicate for none of them)"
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
    let mut censored_series = SeriesData::new(
        "censored (drawn at its limit)",
        SeriesRole::Censored,
        Geom::Point,
    );
    let (mut without, mut nonpositive) = (0usize, 0usize);
    let (mut censored_without, mut censored_unlimited) = (0usize, 0usize);
    let identity = |record: &ResidualRecord| RecordIdentity {
        subject: Some(record.subject.0.clone()),
        source_row: Some(record.source_row as u64),
        replicate: None,
        endpoint: endpoint_of(record),
    };
    for record in &observed {
        let (Some(x), Some(y)) = (value(record), record.observation) else {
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
            identity(record),
        );
    }
    // A censored record is drawn at its one declared limit against the prediction, with its own
    // marker, never as an observed value; an interval-censored record has no one value and is
    // counted (issue #439).
    let censored: Vec<&&ResidualRecord> = chosen
        .iter()
        .filter(|r| r.record_state == PredictionRecordState::Censored)
        .collect();
    for record in &censored {
        let limit = match (record.lloq, record.uloq) {
            (Some(l), None) => l,
            (None, Some(u)) => u,
            _ => {
                censored_unlimited += 1;
                continue;
            }
        };
        let Some(x) = value(record) else {
            censored_without += 1;
            continue;
        };
        if log && (x <= 0.0 || limit <= 0.0) {
            nonpositive += 1;
            continue;
        }
        censored_series.push_record(
            x,
            limit,
            format!("{} row {} (censored)", record.subject.0, record.source_row),
            identity(record),
        );
    }
    let drawn = series.len();
    let censored_drawn = censored_series.len();
    let endpoints: Vec<String> = {
        let mut seen = Vec::new();
        for record in observed.iter().chain(censored.iter()) {
            if let Some(e) = endpoint_of(record) {
                if !seen.contains(&e) {
                    seen.push(e);
                }
            }
        }
        seen
    };
    // A legend names series apart, so it is drawn only when there are two.
    let series_count = usize::from(drawn > 0) + usize::from(censored_drawn > 0);
    for data in [series, censored_series] {
        if !data.is_empty() {
            figure.push_series(data);
            if series_count < 2 {
                if let Some(layer) = figure.layers.last_mut() {
                    layer.in_legend = false;
                }
            }
        }
    }
    if drawn + censored_drawn > 0 {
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
        // The renderer names what the panels are by; each has its own scales.
        figure
            .notes
            .push("each panel on its own scales".to_string());
    }
    figure.notes.push(kind.definition().to_string());
    if let Some(m) = means.filter(|_| kind == PredictionKind::Epred) {
        figure.notes.push(epred_note(m));
    }
    let records = |n: usize| if n == 1 { "record" } else { "records" };
    figure
        .notes
        .push(format!("{drawn} observed {} drawn", records(drawn)));
    if censored_drawn > 0 {
        figure.notes.push(format!(
            "{censored_drawn} censored {} drawn at {} declared limit, never as an observed value",
            records(censored_drawn),
            if censored_drawn == 1 { "its" } else { "their" }
        ));
    }
    if censored_unlimited > 0 {
        figure.notes.push(format!(
            "{censored_unlimited} censored {} with no single declared limit in the report \
             (an interval, or a report written before limits were recorded) counted, not drawn",
            records(censored_unlimited)
        ));
    }
    if censored_without > 0 {
        figure.notes.push(format!(
            "{censored_without} censored {} with no {} counted, not drawn",
            records(censored_without),
            kind.name()
        ));
    }
    for (state, word) in [
        (PredictionRecordState::Missing, "missing"),
        (PredictionRecordState::Excluded, "excluded"),
        (PredictionRecordState::Aggregate, "aggregate"),
    ] {
        let count = chosen.iter().filter(|r| r.record_state == state).count();
        if count > 0 {
            figure.notes.push(format!(
                "{count} {word} {} counted, not drawn",
                records(count)
            ));
        }
    }
    if without > 0 {
        figure.notes.push(format!(
            "{without} observed {} no {} and {} not drawn",
            if without == 1 {
                "record has"
            } else {
                "records have"
            },
            kind.name(),
            if without == 1 { "is" } else { "are" }
        ));
    }
    if nonpositive > 0 {
        figure.notes.push(format!(
            "{nonpositive} {} with a non-positive coordinate {} not drawn on log axes",
            records(nonpositive),
            if nonpositive == 1 { "is" } else { "are" }
        ));
    }
    Ok(figure)
}

fn epred_note(means: &SimulationMeans) -> String {
    let mut note = format!("EPRED over {} replicates", means.replicates);
    if means.incomplete > 0 {
        note += &format!(
            "; {} design {} without a simulated value in some replicate {} no EPRED",
            means.incomplete,
            if means.incomplete == 1 {
                "record"
            } else {
                "records"
            },
            if means.incomplete == 1 { "has" } else { "have" }
        );
    }
    note
}

/// The calibration view of a report's records (issue #439): the records ordered by `kind`, cut
/// into `bins` bins of equal count (by rank; the first bins take one record more where the count
/// does not divide, and tied predictions are split by record order), each drawn at its mean
/// prediction against its mean observation, with an identity line. For a binary endpoint that is
/// the observed frequency against the mean predicted probability; for a count or ordered category,
/// the mean observation against the mean E[Y]. It is the view a discrete endpoint takes, where an
/// observation against a location is not. Observed records only; censored, missing, excluded and
/// aggregate records are counted, and no interval is drawn.
pub fn calibration(
    report: &PopulationDiagnostics,
    kind: PredictionKind,
    endpoint: Option<&str>,
    bins: usize,
    means: Option<&SimulationMeans>,
) -> Result<Figure, String> {
    if bins < 2 {
        return Err(format!(
            "a calibration view needs at least 2 bins, got {bins}"
        ));
    }
    if kind == PredictionKind::Epred && means.is_none() {
        return Err(
            "EPRED is read from a simulation of the fitted model (--simulation), never \
                    from the diagnostics report"
                .into(),
        );
    }
    let endpoint_of = |r: &ResidualRecord| r.endpoint.as_ref().map(|e| e.0.clone());
    let chosen: Vec<&ResidualRecord> = report
        .residuals
        .iter()
        .filter(|r| endpoint.is_none_or(|e| endpoint_of(r).as_deref() == Some(e)))
        .collect();
    if chosen.is_empty() {
        return Err(match endpoint {
            Some(e) => format!("the report has no record of endpoint `{e}`"),
            None => "the report has no record".into(),
        });
    }
    let endpoints: Vec<String> = {
        let mut seen = Vec::new();
        for r in &chosen {
            if let Some(e) = endpoint_of(r) {
                if !seen.contains(&e) {
                    seen.push(e);
                }
            }
        }
        seen
    };
    if endpoints.len() > 1 {
        return Err(format!(
            "a calibration view bins one endpoint's predictions; choose one of {} with --endpoint",
            endpoints.join(", ")
        ));
    }
    let mut pairs = Vec::new();
    let mut without = 0usize;
    for r in chosen
        .iter()
        .filter(|r| r.record_state == PredictionRecordState::Observed)
    {
        match (kind.of_with(r, means), r.observation) {
            (Some(x), Some(y)) => pairs.push((x, y)),
            _ => without += 1,
        }
    }
    if pairs.len() < bins {
        return Err(format!(
            "{} observed records with a {} cannot fill {bins} bins",
            pairs.len(),
            kind.name()
        ));
    }
    // A stable sort keeps record order among ties.
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let label = kind.name().to_uppercase();
    let mut figure = Figure::new(
        format!("Calibration: mean observation vs mean {label}"),
        Scale::continuous(format!("Mean {label} in bin")),
        Scale::continuous("Mean observation in bin"),
    );
    builder::stamp(&mut figure, "goodness_of_fit_calibration");
    let mut series = SeriesData::new("bin", SeriesRole::Observed, Geom::Point);
    let (base, extra) = (pairs.len() / bins, pairs.len() % bins);
    let mut start = 0;
    let mut sizes = Vec::with_capacity(bins);
    for b in 0..bins {
        let n = base + usize::from(b < extra);
        let slice = &pairs[start..start + n];
        let mean_x = slice.iter().map(|p| p.0).sum::<f64>() / n as f64;
        let mean_y = slice.iter().map(|p| p.1).sum::<f64>() / n as f64;
        series.push_record(
            mean_x,
            mean_y,
            format!("bin {} (n = {n})", b + 1),
            RecordIdentity::default(),
        );
        sizes.push(n);
        start += n;
    }
    figure.push_series(series);
    if let Some(layer) = figure.layers.last_mut() {
        layer.in_legend = false;
    }
    figure.push_reference("identity", ReferenceLine::Identity);
    figure
        .notes
        .push("line: mean observation = mean prediction (identity)".to_string());
    figure.notes.push(kind.definition().to_string());
    if let Some(m) = means.filter(|_| kind == PredictionKind::Epred) {
        figure.notes.push(epred_note(m));
    }
    figure.notes.push(format!(
        "{bins} bins of equal count by the rank of {} (records per bin: {}); no interval drawn",
        kind.name(),
        sizes
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ));
    let records = |n: usize| if n == 1 { "record" } else { "records" };
    if without > 0 {
        figure.notes.push(format!(
            "{without} observed {} without a {} or an observation not binned",
            records(without),
            kind.name()
        ));
    }
    for (state, word) in [
        (PredictionRecordState::Censored, "censored"),
        (PredictionRecordState::Missing, "missing"),
        (PredictionRecordState::Excluded, "excluded"),
        (PredictionRecordState::Aggregate, "aggregate"),
    ] {
        let count = chosen.iter().filter(|r| r.record_state == state).count();
        if count > 0 {
            figure.notes.push(format!(
                "{count} {word} {} counted, not binned",
                records(count)
            ));
        }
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
        let figure = goodness_of_fit(&report, PredictionKind::Ipred, None, false, None).unwrap();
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
        let error = goodness_of_fit(&before, PredictionKind::Cpred, None, false, None).unwrap_err();
        assert!(error.contains("no cpred"), "{error}");
        // The fixture's report holds it: each point is the record's own CPRED.
        let cpred = crate::flat(
            &goodness_of_fit(&report, PredictionKind::Cpred, None, false, None).unwrap(),
        );
        assert_eq!(cpred.series[0].points[0].x, first.cpred.unwrap());
        // One observed series: no legend (it would name one series).
        assert!(figure.layers.iter().all(|l| !l.in_legend));
        // A censored record with no limit in the report (one written before limits were
        // recorded) is counted, never drawn as an observed value.
        let index = report
            .residuals
            .iter()
            .position(|r| r.record_state == PredictionRecordState::Observed)
            .unwrap();
        report.residuals[index].record_state = PredictionRecordState::Censored;
        let censored =
            crate::flat(&goodness_of_fit(&report, PredictionKind::Pred, None, true, None).unwrap());
        assert_eq!(censored.point_count(), observed - 1 + 2);
        assert!(censored.notes.iter().any(|n| n
            == "1 censored record with no single declared limit in the report (an interval, or \
                a report written before limits were recorded) counted, not drawn"));
        // With its limit it is drawn at the limit against the prediction, in its own series,
        // and the legend then names the two series (issue #439).
        report.residuals[index].lloq = Some(0.5);
        let at_limit = goodness_of_fit(&report, PredictionKind::Pred, None, false, None).unwrap();
        let flat = crate::flat(&at_limit);
        let series = flat
            .series
            .iter()
            .find(|s| s.name == "censored (drawn at its limit)")
            .unwrap();
        assert_eq!(
            (series.points[0].x, series.points[0].y),
            (report.residuals[index].pred.unwrap(), 0.5)
        );
        assert_eq!(at_limit.layers.iter().filter(|l| l.in_legend).count(), 2);
        assert!(at_limit
            .notes
            .iter()
            .any(|n| n
                == "1 censored record drawn at its declared limit, never as an observed value"));
        // CPRED is formed for observed records only: a censored one is counted.
        report.residuals[index].cpred = None;
        let cpred_censored =
            goodness_of_fit(&report, PredictionKind::Cpred, None, false, None).unwrap();
        assert!(cpred_censored
            .notes
            .iter()
            .any(|n| n == "1 censored record with no cpred counted, not drawn"));
        report.residuals[index].lloq = None;
        // A discrete endpoint's records carry a PIT interval: refused by name.
        report.residuals[index + 1].pit_lower = Some(0.1);
        let error = goodness_of_fit(&report, PredictionKind::Pred, None, false, None).unwrap_err();
        assert!(error.contains("is discrete"), "{error}");
        // An endpoint the report lacks is refused by name.
        let error =
            goodness_of_fit(&report, PredictionKind::Pred, Some("NONE"), false, None).unwrap_err();
        assert!(error.contains("no record of endpoint `NONE`"), "{error}");
        assert_eq!(PredictionKind::parse("CPRED"), Some(PredictionKind::Cpred));
        assert_eq!(PredictionKind::parse("EPRED"), Some(PredictionKind::Epred));
        assert_eq!(PredictionKind::parse("eipred"), None);
        // EPRED is never read from the report.
        let error = goodness_of_fit(&report, PredictionKind::Epred, None, false, None).unwrap_err();
        assert!(error.contains("--simulation"), "{error}");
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
        let cp = goodness_of_fit(&report, PredictionKind::Pred, Some("CP"), false, None).unwrap();
        assert_eq!(crate::flat(&cp).point_count(), half + 2);
        assert!(cp.facet.is_none());
        assert!(cp
            .notes
            .iter()
            .any(|n| n == &format!("{half} observed records drawn")));
        // Both endpoints: a free-scaled panel per endpoint, in the order the records meet them.
        let both = goodness_of_fit(&report, PredictionKind::Pred, None, false, None).unwrap();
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
            .any(|n| n == "each panel on its own scales"));
        assert!(!both.notes.iter().any(|n| n.contains("unit")));
        // No IPRED anywhere: refused by name, with no CPRED explanation appended.
        let mut no_ipred = report.clone();
        no_ipred.residuals.iter_mut().for_each(|r| r.ipred = None);
        assert_eq!(
            goodness_of_fit(&no_ipred, PredictionKind::Ipred, None, false, None).unwrap_err(),
            "the report holds no ipred for any observed record"
        );
        // A record with no observation and one with a negative prediction on log axes are
        // counted, each by its own reason, never drawn.
        report.residuals[0].observation = None;
        report.residuals[1].pred = Some(-1.0);
        let linear = goodness_of_fit(&report, PredictionKind::Pred, None, false, None).unwrap();
        assert_eq!(crate::flat(&linear).point_count(), total - 1 + 2);
        assert!(linear
            .notes
            .iter()
            .any(|n| n == "1 observed record has no pred and is not drawn"));
        assert!(!linear.notes.iter().any(|n| n.contains("non-positive")));
        let log = goodness_of_fit(&report, PredictionKind::Pred, None, true, None).unwrap();
        assert_eq!(crate::flat(&log).point_count(), total - 2 + 2);
        assert!(log
            .notes
            .iter()
            .any(|n| n == "1 record with a non-positive coordinate is not drawn on log axes"));
        assert!(log
            .notes
            .iter()
            .any(|n| n == &format!("{} observed records drawn", total - 2)));
    }

    #[test]
    fn a_calibration_view_bins_records_by_rank_with_equal_counts_and_their_means() {
        // Issue #439: ten binary records, predictions 0.05..0.95; three bins of 4, 3, 3.
        let mut report = report();
        report.residuals.truncate(10);
        for (i, r) in report.residuals.iter_mut().enumerate() {
            r.record_state = PredictionRecordState::Observed;
            r.endpoint = None;
            r.pred = Some(0.05 + 0.1 * (9 - i) as f64);
            r.observation = Some(if i % 2 == 0 { 1.0 } else { 0.0 });
            r.pit_lower = Some(0.0);
        }
        report.residuals[9].record_state = PredictionRecordState::Missing;
        let figure = calibration(&report, PredictionKind::Pred, None, 3, None).unwrap();
        let flat = crate::flat(&figure);
        let bins = &flat.series[0].points;
        assert_eq!(bins.len(), 3);
        // Nine observed records sorted by prediction (0.15, 0.25, ..., 0.95), bins of 3: the
        // first holds i = 8, 7, 6 (pred 0.15, 0.25, 0.35; observations 1, 0, 1).
        let close = |a: f64, b: f64| (a - b).abs() < 1e-12;
        assert!(
            close(bins[0].x, 0.25) && close(bins[0].y, 2.0 / 3.0),
            "{:?}",
            bins[0]
        );
        assert!(figure.notes.iter().any(|n| n
            .starts_with("3 bins of equal count by the rank of pred (records per bin: 3, 3, 3)")));
        assert!(figure
            .notes
            .iter()
            .any(|n| n == "1 missing record counted, not binned"));
        assert!(figure.layers.iter().all(|l| !l.in_legend));
        // Too few records, one bin, and two endpoints are refused by name.
        assert!(calibration(&report, PredictionKind::Pred, None, 10, None)
            .unwrap_err()
            .contains("cannot fill 10 bins"));
        assert!(calibration(&report, PredictionKind::Pred, None, 1, None)
            .unwrap_err()
            .contains("at least 2 bins"));
        report.residuals[0].endpoint = Some(mantra_types::SemanticId("A".into()));
        report.residuals[1].endpoint = Some(mantra_types::SemanticId("B".into()));
        assert!(calibration(&report, PredictionKind::Pred, None, 3, None)
            .unwrap_err()
            .contains("choose one of A, B"));
    }

    #[test]
    fn epred_is_the_mean_over_every_replicate_and_a_record_missing_one_has_none() {
        let report = report();
        let hash = report.model_hash.clone();
        let observed: Vec<&ResidualRecord> = report
            .residuals
            .iter()
            .filter(|r| r.record_state == PredictionRecordState::Observed)
            .collect();
        let template = |replicate: usize, r: &ResidualRecord, y: Option<f64>| {
            serde_json::json!({
                "replicate": replicate, "subject": r.subject.0, "time": r.time,
                "source_row": r.source_row, "prediction": 1.0,
                "simulated_observation": y, "record_state": "observed", "eta": []
            })
        };
        let mut records = Vec::new();
        for k in 0..2 {
            for (i, r) in observed.iter().enumerate() {
                // The first record lacks a value in replicate 1.
                let y = (!(i == 0 && k == 1)).then_some((i + k) as f64);
                records.push(template(k, r, y));
            }
        }
        let simulation: SimulationReport = serde_json::from_value(serde_json::json!({
            "schema_version": "mantra.simulation-report/v1alpha1",
            "model_id": report.model_id, "model_hash": hash,
            "provenance": {"rng_algorithm": "x", "seed": 1, "replicates": 2,
                           "with_random_effects": true, "with_residual_noise": true,
                           "execution": serde_json::to_value(
                               mantra_types::ExecutionProvenance::default()).unwrap(),
                           "threads": 1},
            "records": records
        }))
        .unwrap();
        let means = SimulationMeans::from_simulation(&simulation, &hash).unwrap();
        assert_eq!((means.replicates, means.incomplete), (2, 1));
        assert_eq!(means.mean_of(observed[0]), None);
        assert_eq!(means.mean_of(observed[1]), Some(1.5));
        let figure =
            goodness_of_fit(&report, PredictionKind::Epred, None, false, Some(&means)).unwrap();
        assert!(figure.notes.iter().any(|n| n
            == "EPRED over 2 replicates; 1 design record without a simulated value in some \
                replicate has no EPRED"));
        assert!(figure
            .notes
            .iter()
            .any(|n| n == "1 observed record has no epred and is not drawn"));
        // Another model's simulation is refused.
        assert!(
            SimulationMeans::from_simulation(&simulation, "sha256:other")
                .unwrap_err()
                .contains("same model")
        );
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

    /// A simulation of `report`'s model: every observed record in each of `replicates`
    /// replicates at `value(replicate, index)`, a grid record that is never read, and the draws
    /// `random_effects`/`residual_noise` declared.
    fn simulation_of(
        report: &PopulationDiagnostics,
        replicates: usize,
        random_effects: bool,
        residual_noise: bool,
        value: impl Fn(usize, usize) -> Option<f64>,
    ) -> SimulationReport {
        let mut records = Vec::new();
        for k in 0..replicates {
            for (i, r) in report
                .residuals
                .iter()
                .filter(|r| r.record_state == PredictionRecordState::Observed)
                .enumerate()
            {
                records.push(serde_json::json!({
                    "replicate": k, "subject": r.subject.0, "time": r.time,
                    "source_row": r.source_row, "prediction": 1.0,
                    "simulated_observation": value(k, i), "record_state": "observed", "eta": []
                }));
            }
            let first = &report.residuals[0];
            records.push(serde_json::json!({
                "replicate": k, "subject": first.subject.0, "time": 1000.0,
                "source_row": first.source_row, "prediction": 1.0,
                "simulated_observation": 1.0e6, "record_state": "observed", "eta": [],
                "grid": true
            }));
        }
        serde_json::from_value(serde_json::json!({
            "schema_version": "mantra.simulation-report/v1alpha1",
            "model_id": report.model_id, "model_hash": report.model_hash,
            "provenance": {"rng_algorithm": "x", "seed": 1, "replicates": replicates,
                           "with_random_effects": random_effects,
                           "with_residual_noise": residual_noise,
                           "execution": serde_json::to_value(
                               mantra_types::ExecutionProvenance::default()).unwrap(),
                           "threads": 1},
            "records": records
        }))
        .unwrap()
    }

    #[test]
    fn epred_reaches_the_calibration_view_and_every_record_it_cannot_bin_is_counted() {
        let mut report = report();
        let hash = report.model_hash.clone();
        // A simulation that omits a draw is no EPRED source.
        for (effects, noise) in [(false, true), (true, false)] {
            let partial = simulation_of(&report, 2, effects, noise, |_, _| Some(1.0));
            assert!(SimulationMeans::from_simulation(&partial, &hash)
                .unwrap_err()
                .contains("this simulation omits one"));
        }
        // Every record lacks a value in some replicate: no EPRED at all, named as such.
        let thin = simulation_of(&report, 2, true, true, |k, _| (k == 0).then_some(1.0));
        let none = SimulationMeans::from_simulation(&thin, &hash).unwrap();
        let observed = report
            .residuals
            .iter()
            .filter(|r| r.record_state == PredictionRecordState::Observed)
            .count();
        assert_eq!(none.incomplete, observed);
        assert_eq!(
            goodness_of_fit(&report, PredictionKind::Epred, None, false, Some(&none)).unwrap_err(),
            "the report holds no epred for any observed record (the simulation holds a value in \
             every replicate for none of them)"
        );
        // A complete simulation: the grid record is not a design record, the means are exact.
        let full = simulation_of(&report, 2, true, true, |k, i| Some((i + k) as f64));
        let means = SimulationMeans::from_simulation(&full, &hash).unwrap();
        assert_eq!((means.replicates, means.incomplete), (2, 0));
        let figure =
            goodness_of_fit(&report, PredictionKind::Epred, None, false, Some(&means)).unwrap();
        assert!(figure.notes.iter().any(|n| n == "EPRED over 2 replicates"));
        assert_eq!(figure.title, "Observations vs EPRED");

        // The calibration view: EPRED only from a simulation, its means binned, and each record
        // it cannot bin counted by its own reason.
        let observed_rows: Vec<usize> = report
            .residuals
            .iter()
            .enumerate()
            .filter(|(_, r)| r.record_state == PredictionRecordState::Observed)
            .map(|(i, _)| i)
            .collect();
        for (offset, state) in [
            PredictionRecordState::Censored,
            PredictionRecordState::Excluded,
            PredictionRecordState::Aggregate,
        ]
        .into_iter()
        .enumerate()
        {
            report.residuals[observed_rows[offset]].record_state = state;
        }
        report.residuals[observed_rows[3]].observation = None;
        assert!(calibration(&report, PredictionKind::Epred, None, 2, None)
            .unwrap_err()
            .contains("--simulation"));
        let figure = calibration(&report, PredictionKind::Epred, None, 2, Some(&means)).unwrap();
        assert_eq!(figure.title, "Calibration: mean observation vs mean EPRED");
        let sizes = figure
            .notes
            .iter()
            .find_map(|n| {
                n.strip_prefix("2 bins of equal count by the rank of epred (records per bin: ")
            })
            .unwrap();
        let binned: usize = sizes
            .trim_end_matches("); no interval drawn")
            .split(", ")
            .map(|n| n.parse::<usize>().unwrap())
            .sum();
        assert_eq!(binned, observed - 4);
        for note in [
            "EPRED over 2 replicates",
            "1 observed record without a epred or an observation not binned",
            "1 censored record counted, not binned",
            "1 excluded record counted, not binned",
            "1 aggregate record counted, not binned",
        ] {
            assert!(
                figure.notes.iter().any(|n| n == note),
                "{note}: {:?}",
                figure.notes
            );
        }
        // An endpoint the report lacks, and a report with no record, are refused by name.
        assert_eq!(
            calibration(&report, PredictionKind::Pred, Some("PD"), 2, None).unwrap_err(),
            "the report has no record of endpoint `PD`"
        );
        let mut empty = report.clone();
        empty.residuals.clear();
        assert_eq!(
            calibration(&empty, PredictionKind::Pred, None, 2, None).unwrap_err(),
            "the report has no record"
        );
    }

    #[test]
    fn a_censored_record_is_drawn_at_its_upper_limit_and_a_non_positive_limit_is_off_log_axes() {
        let mut report = report();
        let rows: Vec<usize> = report
            .residuals
            .iter()
            .enumerate()
            .filter(|(_, r)| r.record_state == PredictionRecordState::Observed)
            .map(|(i, _)| i)
            .take(3)
            .collect();
        for &i in &rows {
            report.residuals[i].record_state = PredictionRecordState::Censored;
        }
        report.residuals[rows[0]].uloq = Some(40.0);
        report.residuals[rows[1]].lloq = Some(0.0);
        // Both limits: an interval, no one value.
        report.residuals[rows[2]].lloq = Some(0.1);
        report.residuals[rows[2]].uloq = Some(10.0);
        let linear = goodness_of_fit(&report, PredictionKind::Pred, None, false, None).unwrap();
        let flat = crate::flat(&linear);
        let censored = flat
            .series
            .iter()
            .find(|s| s.name == "censored (drawn at its limit)")
            .unwrap();
        let ys: Vec<f64> = censored.points.iter().map(|p| p.y).collect();
        assert_eq!(ys, [40.0, 0.0]);
        assert!(linear
            .notes
            .iter()
            .any(|n| n
                == "2 censored records drawn at their declared limit, never as an observed value"));
        let log = goodness_of_fit(&report, PredictionKind::Pred, None, true, None).unwrap();
        assert!(log
            .notes
            .iter()
            .any(|n| n
                == "1 censored record drawn at its declared limit, never as an observed value"));
        assert!(log
            .notes
            .iter()
            .any(|n| n.starts_with("1 record with a non-positive coordinate")));
        assert!(log.notes.iter().any(
            |n| n.starts_with("1 censored record with no single declared limit in the report")
        ));
    }
}
