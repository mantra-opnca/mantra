//! Observation–prediction profiles (issue #327, `docs/plotting.md` section 2): a declared set of
//! subjects' observations by record state with residual-free prediction curves read from
//! verified output-trace reports (`docs/output-traces.md`), never interpolated here.
//!
//! The **individual curve** is `endpoint_prediction` from a `conditional_modes` trace and the
//! **typical curve** from a `typical_for_subject` trace (every random effect zero, the subject's
//! own covariates and events). Each is labelled by its context, never called PRED or IPRED; the
//! diagnostics report's PRED and IPRED at the fitted records may be drawn beside them as points.
//! A curve is a sampled model evaluation: its probes are joined only within one segment, and a
//! segment ends at every record that can move the prediction discontinuously (a dose, an
//! infusion start or stop, a reset, a series event or covariate value, a state start or an
//! occasion switch), wherever the occasion or period in force changes, and at every probe that
//! did not evaluate, which is kept in the table and counted, never bridged. A probe exactly at a
//! boundary belongs to the side the trace declares for it. Lines never join across subjects,
//! endpoints or contexts. The largest probe value is a **sampled-grid maximum**, never Cmax.

use crate::{
    builder, ColorScale, Column, ColumnRole, EmptyPanels, Facet, FacetScales, FacetVariable,
    Figure, Geom, GroupLayout, PanelNote, RecordIdentity, Scale, SeriesData, SeriesRole,
};
use mantra_data::{CanonicalEventDocument, EventKind, EventRecord};
use mantra_engine::diagnostics::PopulationDiagnostics;
use mantra_engine::output_trace::{
    OutputTraceReport, RowOrigin, RowSource, Side, TraceContext, TraceRow, ValueStatus,
    OUTPUT_TRACE_REPORT_SCHEMA,
};
use std::cmp::Ordering;
use std::collections::BTreeMap;

/// The optional extension a profile figure records each trace's provenance in (its request hash,
/// report digest, model and events stamps, fit, probe counts and range, segments, failures,
/// solver policy, threads and approximations).
pub const PROFILE_TRACES_CAPABILITY: &str = "observation-profile-traces/v1";

/// The largest declared subject set a profile figure draws by default.
pub const DEFAULT_MAX_SUBJECTS: usize = 12;

/// A residual-free prediction curve, by the latent context it is evaluated in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Curve {
    /// At the fitted package and the fit's conditional modes (`conditional_modes`).
    Individual,
    /// At the fitted package, every random effect zero, the subject's own covariates and events
    /// (`typical_for_subject`).
    Typical,
}

impl Curve {
    pub const ALL: [Curve; 2] = [Curve::Individual, Curve::Typical];

    /// The output-trace context the curve is read from.
    pub fn context(self) -> &'static str {
        match self {
            Self::Individual => "conditional_modes",
            Self::Typical => "typical_for_subject",
        }
    }

    pub fn word(self) -> &'static str {
        match self {
            Self::Individual => "individual",
            Self::Typical => "typical",
        }
    }

    /// The role (and so the theme's line style) the curve is drawn under.
    pub fn role(self) -> SeriesRole {
        match self {
            Self::Individual => SeriesRole::Predicted,
            Self::Typical => SeriesRole::PopulationPredicted,
        }
    }

    /// The legend's name: the curve and its context, never PRED or IPRED.
    pub fn layer_name(self) -> &'static str {
        match self {
            Self::Individual => "individual curve (conditional_modes trace)",
            Self::Typical => "typical curve (typical_for_subject trace)",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "individual" | "conditional_modes" => Some(Self::Individual),
            "typical" | "typical_for_subject" => Some(Self::Typical),
            _ => None,
        }
    }

    fn of_context(context: &TraceContext) -> Result<Self, String> {
        match context {
            TraceContext::ConditionalModes { .. } => Ok(Self::Individual),
            TraceContext::TypicalForSubject => Ok(Self::Typical),
            TraceContext::ExplicitLatents { .. } => Err(
                "an explicit_latents trace is neither the individual curve (conditional_modes) nor \
                 the typical curve (typical_for_subject): a profile reads only those two contexts"
                    .into(),
            ),
        }
    }
}

/// How a curve is drawn against a variable other than time where that variable is not a
/// single-valued function of time order within a segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum XPath {
    /// Refuse a nonmonotone or repeated mapping by name: no implied single-valued curve.
    #[default]
    Refuse,
    /// Join the probes in time order: a path, not a function of x.
    TimeOrdered,
    /// Draw the probes as points, joined by nothing.
    Points,
}

/// What a profile is drawn against.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum XAxis {
    #[default]
    Time,
    /// A row quantity of the traces, read at each probe of the same row (an evaluated trace
    /// quantity: a time-varying covariate is read through its individual parameter or an
    /// expression, never from a column of the events).
    Quantity { id: String, path: XPath },
}

/// The declared request of a profile figure.
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileRequest {
    /// The declared subjects, at least one and at most `max_subjects`, in their order.
    pub subjects: Vec<String>,
    /// The curves to draw; each must have its trace.
    pub curves: Vec<Curve>,
    /// The endpoints drawn; empty is every endpoint the traces predict.
    pub endpoints: Vec<String>,
    /// Several subjects in a panel each (the default) or overlaid in their own colours.
    pub subject_layout: GroupLayout,
    /// Several endpoints in a panel each (the default) or overlaid in their own colours.
    pub endpoint_layout: GroupLayout,
    /// The diagnostics report's IPRED and PRED at the fitted records, as points.
    pub record_predictions: bool,
    pub x: XAxis,
    /// Mark each curve's sampled-grid maximum.
    pub mark_sampled_maximum: bool,
    /// Declared time-invariant covariates printed in each subject's panel.
    pub annotate: Vec<String>,
    pub max_subjects: usize,
}

impl ProfileRequest {
    pub fn new(subjects: Vec<String>, curves: Vec<Curve>) -> Self {
        Self {
            subjects,
            curves,
            endpoints: Vec::new(),
            subject_layout: GroupLayout::Panels,
            endpoint_layout: GroupLayout::Panels,
            record_predictions: false,
            x: XAxis::Time,
            mark_sampled_maximum: false,
            annotate: Vec::new(),
            max_subjects: DEFAULT_MAX_SUBJECTS,
        }
    }
}

/// A verified output-trace report and where it came from.
#[derive(Debug, Clone)]
pub struct ProfileTrace<'a> {
    pub report: &'a OutputTraceReport,
    /// `sha256:<hex>` of the report's bytes.
    pub digest: Option<String>,
    /// The fit run (bundle id) the report was read from, where it came from a fit's bundle.
    pub fit_bundle: Option<String>,
}

/// What a profile is built from.
#[derive(Debug, Clone)]
pub struct ProfileSources<'a> {
    pub events: &'a CanonicalEventDocument,
    /// `mantra_data::semantic_fingerprint` of `events`.
    pub events_fingerprint: &'a str,
    /// The diagnostics report and the fit run it was read from.
    pub diagnostics: Option<(&'a PopulationDiagnostics, Option<String>)>,
    pub traces: Vec<ProfileTrace<'a>>,
    /// The objective of the fit the traces are of, where the caller knows it.
    pub objective: Option<String>,
}

// ------------------------------------------------------------------ total event order

/// A record's place in the total execution order (`mantra_data::execution_order`'s key).
#[derive(Debug, Clone, Copy)]
struct RecordKey {
    time: f64,
    state_start: bool,
    order: i32,
    source_row: u64,
    /// An infusion stop sorts before a simultaneous start of the same key.
    stop: bool,
}

impl RecordKey {
    fn of(record: &EventRecord) -> Self {
        Self {
            time: record.time,
            state_start: record.event.is_state_start(),
            order: record.order.unwrap_or(0),
            source_row: record.source_row as u64,
            stop: matches!(record.event, EventKind::InfusionStop { .. }),
        }
    }

    fn cmp(&self, other: &Self) -> Ordering {
        self.time
            .total_cmp(&other.time)
            .then_with(|| other.state_start.cmp(&self.state_start))
            .then_with(|| self.order.cmp(&other.order))
            .then_with(|| self.source_row.cmp(&other.source_row))
            .then_with(|| other.stop.cmp(&self.stop))
    }
}

/// A probe's place: before every record at a time, at a record's side, or after every record at
/// a time.
#[derive(Debug, Clone, Copy)]
enum Position {
    TimeBefore(f64),
    Event(RecordKey, Side),
    TimeAfter(f64),
}

impl Position {
    fn of(row: &TraceRow) -> Self {
        match (row.origin, row.side) {
            (RowOrigin::Time, Side::Before) => Self::TimeBefore(row.time),
            (RowOrigin::Time, Side::After) => Self::TimeAfter(row.time),
            (RowOrigin::Event, side) => Self::Event(
                RecordKey {
                    time: row.time,
                    state_start: row.event_kind.as_deref() == Some("state_start"),
                    order: row.order.unwrap_or(0),
                    source_row: row.source_row.unwrap_or(0) as u64,
                    stop: row.event_kind.as_deref() == Some("infusion_stop"),
                },
                side,
            ),
        }
    }

    fn time(&self) -> f64 {
        match self {
            Self::TimeBefore(t) | Self::TimeAfter(t) => *t,
            Self::Event(k, _) => k.time,
        }
    }

    /// Whether the boundary record `b` comes before this position in the total order.
    fn after_boundary(&self, b: &RecordKey) -> bool {
        match self {
            Self::TimeBefore(t) => b.time < *t,
            Self::TimeAfter(t) => b.time <= *t,
            Self::Event(k, Side::Before) => b.cmp(k) == Ordering::Less,
            Self::Event(k, Side::After) => b.cmp(k) != Ordering::Greater,
        }
    }

    fn cmp(&self, other: &Self) -> Ordering {
        let class = |p: &Self| match p {
            Self::TimeBefore(_) => 0u8,
            Self::Event(..) => 1,
            Self::TimeAfter(_) => 2,
        };
        self.time()
            .total_cmp(&other.time())
            .then_with(|| class(self).cmp(&class(other)))
            .then_with(|| match (self, other) {
                (Self::Event(a, sa), Self::Event(b, sb)) => a.cmp(b).then_with(|| {
                    let rank = |s: &Side| u8::from(*s == Side::After);
                    rank(sa).cmp(&rank(sb))
                }),
                _ => Ordering::Equal,
            })
    }
}

/// The event-state names (`output_trace`'s `event_kind`) of the records a prediction may jump at.
const BOUNDARY_KINDS: [&str; 10] = [
    "dose",
    "bolus_dose",
    "extravascular_dose",
    "infusion_start",
    "infusion_stop",
    "reset",
    "series_event",
    "covariate_value",
    "state_start",
    "occasion_switch",
];

fn is_boundary(event: &EventKind) -> bool {
    matches!(
        event,
        EventKind::Dose { .. }
            | EventKind::BolusDose { .. }
            | EventKind::ExtravascularDose { .. }
            | EventKind::InfusionStart { .. }
            | EventKind::InfusionStop { .. }
            | EventKind::Reset { .. }
            | EventKind::SeriesEvent { .. }
            | EventKind::CovariateValue { .. }
            | EventKind::StateStart { .. }
            | EventKind::OccasionSwitch { .. }
    )
}

/// The boundary records of one subject: its own records of a boundary kind, and the boundary
/// records the traces anchored rows on (an infusion's lowered stop, which the document holds as
/// part of its dose).
fn boundaries(
    records: &[&EventRecord],
    traces: &[(Curve, &OutputTraceReport)],
    subject: &str,
) -> Vec<RecordKey> {
    let mut keys: Vec<RecordKey> = records
        .iter()
        .filter(|r| is_boundary(&r.event))
        .map(|r| RecordKey::of(r))
        .collect();
    for (_, report) in traces {
        for row in report.rows.iter().filter(|r| r.subject == subject) {
            if row.origin == RowOrigin::Event
                && row
                    .event_kind
                    .as_deref()
                    .is_some_and(|k| BOUNDARY_KINDS.contains(&k))
            {
                if let Position::Event(key, _) = Position::of(row) {
                    keys.push(key);
                }
            }
        }
    }
    keys.sort_by(|a, b| a.cmp(b));
    keys.dedup_by(|a, b| a.cmp(b) == Ordering::Equal);
    keys
}

// ------------------------------------------------------------------ validation

fn endpoint_quantities(report: &OutputTraceReport) -> Result<Vec<(String, String)>, String> {
    let mut out: Vec<(String, String)> = Vec::new();
    for quantity in &report.request.row_quantities {
        if let RowSource::EndpointPrediction { endpoint } = &quantity.source {
            if out.iter().any(|(e, _)| e == &endpoint.0) {
                return Err(format!(
                    "the {} trace asks for endpoint `{}` twice: which quantity is its curve is \
                     ambiguous",
                    report.provenance.context, endpoint.0
                ));
            }
            out.push((endpoint.0.clone(), quantity.id.0.clone()));
        }
    }
    Ok(out)
}

fn quantity_value(row: &TraceRow, id: &str) -> Option<(ValueStatus, Option<f64>, Option<String>)> {
    row.values
        .iter()
        .find(|v| v.id.0 == id)
        .map(|v| (v.status, v.value, v.reason.clone()))
}

fn status_word(status: ValueStatus) -> &'static str {
    match status {
        ValueStatus::Ok => "ok",
        ValueStatus::NonFinite => "non_finite",
        ValueStatus::Unavailable => "unavailable",
        ValueStatus::Failed => "failed",
    }
}

fn side_word(side: Side) -> &'static str {
    match side {
        Side::Before => "before",
        Side::After => "after",
    }
}

/// Every fit identity the sources name must be the same run.
fn check_fit_identity(
    sources: &ProfileSources<'_>,
    curves: &[(Curve, &ProfileTrace<'_>)],
) -> Result<(), String> {
    let mut named: Vec<(String, String)> = Vec::new();
    if let Some((_, Some(bundle))) = &sources.diagnostics {
        named.push(("the diagnostics report".into(), bundle.clone()));
    }
    for (curve, trace) in curves {
        if let Some(bundle) = &trace.fit_bundle {
            named.push((format!("the {} trace", curve.context()), bundle.clone()));
        }
        if let Some(bundle) = trace
            .report
            .provenance
            .fit
            .as_ref()
            .and_then(|f| f.bundle_id.clone())
        {
            named.push((format!("the {} trace's fit", curve.context()), bundle));
        }
    }
    if let Some((first_name, first)) = named.first() {
        if let Some((name, other)) = named.iter().find(|(_, b)| b != first) {
            return Err(format!(
                "{first_name} is of fit run {first} and {name} of fit run {other}: a profile reads \
                 one fit"
            ));
        }
    }
    // Two reports evaluated at fits read from files: their estimates' digests must agree.
    let digests: Vec<(Curve, &str)> = curves
        .iter()
        .filter_map(|(c, t)| {
            t.report
                .provenance
                .fit
                .as_ref()
                .map(|f| (*c, f.digest.as_str()))
        })
        .collect();
    if let Some((c0, d0)) = digests.first() {
        if let Some((c1, d1)) = digests.iter().find(|(_, d)| d != d0) {
            return Err(format!(
                "the {} trace was evaluated at the fit {d0} and the {} trace at the fit {d1}: a \
                 profile reads one fit",
                c0.context(),
                c1.context()
            ));
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ the figure

struct CurveRows {
    x: Vec<f64>,
    y: Vec<f64>,
    labels: Vec<String>,
    identity: Vec<RecordIdentity>,
    group: Vec<String>,
    origin: Vec<Option<String>>,
    side: Vec<Option<String>>,
    requested_row: Vec<Option<f64>>,
    status: Vec<Option<String>>,
    segment: Vec<Option<f64>>,
    event_kind: Vec<Option<String>>,
}

impl CurveRows {
    fn new() -> Self {
        Self {
            x: Vec::new(),
            y: Vec::new(),
            labels: Vec::new(),
            identity: Vec::new(),
            group: Vec::new(),
            origin: Vec::new(),
            side: Vec::new(),
            requested_row: Vec::new(),
            status: Vec::new(),
            segment: Vec::new(),
            event_kind: Vec::new(),
        }
    }
}

/// Adds `columns` to the table of `layer_id`.
fn extend_table(figure: &mut Figure, layer_id: &str, columns: Vec<Column>) {
    let Some(table_id) = figure.layer(layer_id).and_then(|l| l.table.clone()) else {
        return;
    };
    if let Some(table) = figure.tables.iter_mut().find(|t| t.id == table_id) {
        table.columns.extend(columns);
    }
}

fn text(name: &str, values: Vec<Option<String>>) -> Column {
    Column::text(name, ColumnRole::Value, values)
}

/// The value an observation-class record is drawn at (the timeline's reading: an observation's
/// value, a censored record's limit, an excluded record's kept value, an aggregate's summary).
fn plotted_value(record: &EventRecord) -> Option<f64> {
    match &record.event {
        EventKind::Observation { value } => Some(*value),
        EventKind::CensoredObservation { lloq, uloq, .. } => lloq.or(*uloq),
        EventKind::ExcludedObservation { value, .. } => *value,
        EventKind::AggregateObservation {
            value, lloq, uloq, ..
        } => value.or(*lloq).or(*uloq),
        _ => None,
    }
}

fn record_role(record: &EventRecord) -> Option<SeriesRole> {
    match &record.event {
        EventKind::Observation { .. } => Some(SeriesRole::Observed),
        EventKind::CensoredObservation { .. } => Some(SeriesRole::Censored),
        EventKind::AggregateObservation { .. } => Some(SeriesRole::Aggregate),
        EventKind::MissingObservation => Some(SeriesRole::Missing),
        EventKind::ExcludedObservation { .. } => Some(SeriesRole::Excluded),
        _ => None,
    }
}

fn format_number(value: f64) -> String {
    let text = format!("{value:.6}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    // `{:.6}` always writes a decimal point, so the trim stops at it: a value that rounds to
    // zero from below is `-0`, written `0`.
    if text == "-0" {
        "0".into()
    } else {
        text.to_string()
    }
}

/// The observation–prediction profiles of the declared subjects (see the module's doc). Every
/// mismatch between the sources (model, events, fit, subject, endpoint, context) and every curve
/// requested without its trace is refused by name.
pub fn observation_profiles(
    request: &ProfileRequest,
    sources: &ProfileSources<'_>,
) -> Result<Figure, String> {
    // -- the request
    if request.subjects.is_empty() {
        return Err("a profile draws a declared set of subjects: name at least one".into());
    }
    if request.subjects.len() > request.max_subjects {
        return Err(format!(
            "{} subjects were declared; a profile figure draws at most {} (declare fewer, or raise \
             the bound)",
            request.subjects.len(),
            request.max_subjects
        ));
    }
    for (i, s) in request.subjects.iter().enumerate() {
        if request.subjects[..i].contains(s) {
            return Err(format!("subject `{s}` is declared twice"));
        }
    }
    if request.curves.is_empty() {
        return Err("a profile draws at least one curve (individual or typical)".into());
    }
    for (i, c) in request.curves.iter().enumerate() {
        if request.curves[..i].contains(c) {
            return Err(format!("the {} curve is requested twice", c.word()));
        }
    }
    if request.record_predictions && sources.diagnostics.is_none() {
        return Err(
            "fitted-record predictions are read from a diagnostics report: give one".into(),
        );
    }

    // -- the traces: one per requested curve, each verified
    let mut by_curve: Vec<(Curve, &ProfileTrace<'_>)> = Vec::new();
    for trace in &sources.traces {
        let report = trace.report;
        if report.schema_version != OUTPUT_TRACE_REPORT_SCHEMA {
            return Err(format!(
                "a trace is a {OUTPUT_TRACE_REPORT_SCHEMA} report, not {}",
                report.schema_version
            ));
        }
        let recomputed = mantra_data::canonical_hash(&report.request).map_err(|e| e.to_string())?;
        if recomputed != report.request_hash {
            return Err(format!(
                "the {} trace's request hashes to {recomputed}, not the {} the report records: \
                 the report was altered",
                report.provenance.context, report.request_hash
            ));
        }
        let curve = Curve::of_context(&report.request.context)?;
        if report.provenance.context != curve.context() {
            return Err(format!(
                "a trace's request is a {} request and its provenance says {}",
                curve.context(),
                report.provenance.context
            ));
        }
        if by_curve.iter().any(|(c, _)| *c == curve) {
            return Err(format!(
                "two {} traces were given: which is the {} curve is ambiguous",
                curve.context(),
                curve.word()
            ));
        }
        if !request.curves.contains(&curve) {
            return Err(format!(
                "a {} trace was given but the {} curve was not requested",
                curve.context(),
                curve.word()
            ));
        }
        by_curve.push((curve, trace));
    }
    for curve in &request.curves {
        if !by_curve.iter().any(|(c, _)| c == curve) {
            return Err(format!(
                "the {} curve was requested and no {} trace was given: a missing curve is never \
                 replaced by the other",
                curve.word(),
                curve.context()
            ));
        }
    }
    by_curve.sort_by_key(|(c, _)| request.curves.iter().position(|r| r == c));
    let reports: Vec<(Curve, &OutputTraceReport)> =
        by_curve.iter().map(|(c, t)| (*c, t.report)).collect();

    // -- one model, one events document, one fit
    let (_, first) = reports[0];
    for (curve, report) in &reports {
        if report.model_hash != first.model_hash {
            return Err(format!(
                "the {} trace is of model {} and the {} trace of model {}",
                reports[0].0.context(),
                first.model_hash,
                curve.context(),
                report.model_hash
            ));
        }
        if report.event_fingerprint != sources.events_fingerprint {
            return Err(format!(
                "the {} trace was evaluated on events {}, not the given events ({})",
                curve.context(),
                report.event_fingerprint,
                sources.events_fingerprint
            ));
        }
        if let Some(hash) = &report.provenance.evaluation_model_hash {
            if *curve == Curve::Individual && hash != &report.model_hash {
                return Err(format!(
                    "the conditional_modes trace's modes are of model {hash}, its rows of model {}",
                    report.model_hash
                ));
            }
        }
    }
    if let Some((diagnostics, _)) = sources.diagnostics {
        if diagnostics.model_hash != first.model_hash {
            return Err(format!(
                "the diagnostics report is of model {} and the traces of model {}: a fit's \
                 diagnostics and its traces are of its fitted model",
                diagnostics.model_hash, first.model_hash
            ));
        }
    }
    check_fit_identity(sources, &by_curve)?;

    // -- endpoints
    let mut endpoint_quantity: Vec<BTreeMap<String, String>> = Vec::new();
    for (curve, report) in &reports {
        let quantities = endpoint_quantities(report)?;
        if quantities.is_empty() {
            return Err(format!(
                "the {} trace has no endpoint_prediction quantity: it holds no curve",
                curve.context()
            ));
        }
        endpoint_quantity.push(quantities.into_iter().collect());
    }
    let endpoints: Vec<String> = if request.endpoints.is_empty() {
        reports[0]
            .1
            .request
            .row_quantities
            .iter()
            .filter_map(|q| match &q.source {
                RowSource::EndpointPrediction { endpoint } => Some(endpoint.0.clone()),
                _ => None,
            })
            .collect()
    } else {
        request.endpoints.clone()
    };
    for endpoint in &endpoints {
        for ((curve, _), quantities) in reports.iter().zip(&endpoint_quantity) {
            if !quantities.contains_key(endpoint) {
                return Err(format!(
                    "the {} trace predicts no endpoint `{endpoint}` (it predicts {})",
                    curve.context(),
                    quantities.keys().cloned().collect::<Vec<_>>().join(", ")
                ));
            }
        }
    }

    // -- subjects and their records
    let subject_records: Vec<Vec<&EventRecord>> = request
        .subjects
        .iter()
        .map(|s| {
            let mut records: Vec<&EventRecord> = sources
                .events
                .records
                .iter()
                .filter(|r| r.subject.0 == *s)
                .collect();
            records.sort_by(|a, b| mantra_data::execution_order(a, b));
            records
        })
        .collect();
    for (subject, records) in request.subjects.iter().zip(&subject_records) {
        if records.is_empty() {
            return Err(format!("subject `{subject}` has no record in the events"));
        }
        for (curve, report) in &reports {
            let present = report.rows.iter().any(|r| r.subject == *subject)
                || report.failures.iter().any(|f| f.subject == *subject);
            if !present {
                return Err(format!(
                    "subject `{subject}` is not in the {} trace",
                    curve.context()
                ));
            }
        }
        if let Some((diagnostics, _)) = sources.diagnostics {
            if request.record_predictions
                && !diagnostics.subjects.iter().any(|d| d.subject.0 == *subject)
            {
                return Err(format!(
                    "subject `{subject}` is not in the diagnostics report"
                ));
            }
            // The report's records must be the events' own records.
            for residual in diagnostics
                .residuals
                .iter()
                .filter(|r| r.subject.0 == *subject)
            {
                let matched = records.iter().any(|r| {
                    r.source_row == residual.source_row
                        && r.event.is_observation()
                        && (r.time - residual.time).abs() <= 1e-9 * residual.time.abs().max(1.0)
                });
                if !matched {
                    return Err(format!(
                        "the diagnostics report's record at source row {} of subject `{subject}` is \
                         not an observation-class record of the given events: the report is of \
                         other events",
                        residual.source_row
                    ));
                }
            }
        }
    }
    // Endpoints the records name.
    let named_endpoints = subject_records
        .iter()
        .flatten()
        .any(|r| r.event.is_observation() && r.endpoint.is_some());
    let single_unnamed = endpoints.len() == 1 && !named_endpoints;
    let mut left_out: BTreeMap<String, usize> = BTreeMap::new();
    for record in subject_records
        .iter()
        .flatten()
        .filter(|r| r.event.is_observation())
    {
        match &record.endpoint {
            None if !single_unnamed => {
                return Err(format!(
                    "the record at source row {} of subject `{}` names no endpoint, and the curves \
                     are of {} endpoints",
                    record.source_row,
                    record.subject.0,
                    endpoints.len()
                ))
            }
            Some(e) if !endpoints.contains(&e.0) => {
                if request.endpoints.is_empty() {
                    return Err(format!(
                        "subject `{}` has records of endpoint `{}`, which the traces predict no \
                         curve of",
                        record.subject.0, e.0
                    ));
                }
                *left_out.entry(e.0.clone()).or_default() += 1;
            }
            _ => {}
        }
    }
    let endpoint_of = |e: &str| (!single_unnamed).then(|| e.to_string());
    let record_drawn = |r: &EventRecord| match &r.endpoint {
        Some(e) => endpoints.contains(&e.0),
        None => single_unnamed,
    };

    // -- the figure
    let title = match request.subjects.as_slice() {
        [one] => format!("Observation–prediction profile (subject {one})"),
        many => format!("Observation–prediction profiles ({} subjects)", many.len()),
    };
    let time_unit = sources.events.units.as_ref().map(|u| u.time.clone());
    let x_scale = match &request.x {
        XAxis::Time => Scale::continuous("Time").with_unit(time_unit),
        XAxis::Quantity { id, .. } => {
            let unit = reports
                .iter()
                .flat_map(|(_, r)| r.rows.iter())
                .flat_map(|row| row.values.iter())
                .find(|v| v.id.0 == *id)
                .and_then(|v| v.unit.clone());
            Scale::continuous(id.clone()).with_unit(unit)
        }
    };
    let mut figure = Figure::new(
        title,
        x_scale,
        Scale::continuous("Observation and prediction").with_unit(
            sources
                .events
                .units
                .as_ref()
                .map(|u| u.concentration.clone()),
        ),
    );
    builder::stamp(&mut figure, "observation_profiles");

    // The x of a probe: its time, or the x quantity of its row.
    let x_quantity = match &request.x {
        XAxis::Quantity { id, .. } => {
            let present = reports
                .iter()
                .all(|(_, r)| r.request.row_quantities.iter().any(|q| q.id.0 == *id));
            if !present {
                return Err(format!(
                    "the x quantity `{id}` is not a row quantity of every trace: an x other than \
                     time is an evaluated trace quantity, read at each probe"
                ));
            }
            Some(id.clone())
        }
        XAxis::Time => None,
    };
    let x_of = |row: &TraceRow| -> Option<f64> {
        match &x_quantity {
            None => Some(row.time),
            Some(id) => match quantity_value(row, id) {
                Some((ValueStatus::Ok, Some(v), _)) => Some(v),
                _ => None,
            },
        }
    };

    // Observations by state, from the events.
    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut without_value = 0usize;
    let mut without_x = 0usize;
    for record in subject_records.iter().flatten() {
        if let Some(role) = record_role(record) {
            *counts.entry(role.word()).or_default() += 1;
        } else if matches!(
            record.event,
            EventKind::Dose { .. }
                | EventKind::BolusDose { .. }
                | EventKind::ExtravascularDose { .. }
                | EventKind::InfusionStart { .. }
        ) {
            *counts.entry("dose").or_default() += 1;
        }
    }
    let x_trace = reports[0].1;
    for role in [
        SeriesRole::Observed,
        SeriesRole::Censored,
        SeriesRole::Aggregate,
        SeriesRole::Excluded,
    ] {
        let mut series = SeriesData::new(role.word(), role, Geom::Point);
        let mut state = Vec::new();
        for record in subject_records
            .iter()
            .flatten()
            .filter(|r| record_role(r) == Some(role) && record_drawn(r))
        {
            let Some(value) = plotted_value(record) else {
                without_value += 1;
                continue;
            };
            let x = match &x_quantity {
                None => Some(record.time),
                Some(_) => x_trace
                    .rows
                    .iter()
                    .find(|row| {
                        row.subject == record.subject.0
                            && row.origin == RowOrigin::Event
                            && row.source_row == Some(record.source_row)
                    })
                    .and_then(x_of),
            };
            let Some(x) = x else {
                without_x += 1;
                continue;
            };
            series.push_record(
                x,
                value,
                format!("{} row {}", record.subject.0, record.source_row),
                RecordIdentity {
                    subject: Some(record.subject.0.clone()),
                    source_row: Some(record.source_row as u64),
                    replicate: None,
                    endpoint: record.endpoint.as_ref().and_then(|e| endpoint_of(&e.0)),
                },
            );
            state.push(Some(role.word().to_string()));
        }
        if !series.is_empty() {
            let n = state.len();
            let id = figure.push_series(series);
            extend_table(
                &mut figure,
                &id,
                vec![
                    text("origin", vec![Some("record".into()); n]),
                    text("record_state", state),
                ],
            );
        }
    }

    // The diagnostics report's predictions at the fitted records, as points.
    let mut record_notes = Vec::new();
    if request.record_predictions {
        let diagnostics = sources
            .diagnostics
            .as_ref()
            .map(|(d, _)| *d)
            .expect("checked above");
        for curve in &request.curves {
            let (name, quantity) = match curve {
                Curve::Individual => ("IPRED at fitted records (conditional modes)", "ipred"),
                Curve::Typical => ("PRED at fitted records (random effects zero)", "pred"),
            };
            let mut series = SeriesData::new(name, curve.role(), Geom::Point);
            let mut none = 0usize;
            for subject in &request.subjects {
                for residual in diagnostics
                    .residuals
                    .iter()
                    .filter(|r| r.subject.0 == *subject)
                {
                    let drawn = match &residual.endpoint {
                        Some(e) => endpoints.contains(&e.0),
                        None => single_unnamed || endpoints.len() == 1,
                    };
                    if !drawn {
                        continue;
                    }
                    let value = match curve {
                        Curve::Individual => residual.ipred,
                        Curve::Typical => residual.pred,
                    };
                    let x = match &x_quantity {
                        None => Some(residual.time),
                        Some(_) => x_trace
                            .rows
                            .iter()
                            .find(|row| {
                                row.subject == *subject
                                    && row.origin == RowOrigin::Event
                                    && row.source_row == Some(residual.source_row)
                            })
                            .and_then(x_of),
                    };
                    match (x, value) {
                        (Some(x), Some(y)) => series.push_record(
                            x,
                            y,
                            format!("{subject} row {} {quantity}", residual.source_row),
                            RecordIdentity {
                                subject: Some(subject.clone()),
                                source_row: Some(residual.source_row as u64),
                                replicate: None,
                                endpoint: residual
                                    .endpoint
                                    .as_ref()
                                    .map(|e| e.0.clone())
                                    .or_else(|| (!single_unnamed).then(|| endpoints[0].clone())),
                            },
                        ),
                        _ => none += 1,
                    }
                }
            }
            let n = series.len();
            if n > 0 {
                let id = figure.push_series(series);
                extend_table(
                    &mut figure,
                    &id,
                    vec![
                        text("origin", vec![Some("record".into()); n]),
                        text("quantity", vec![Some(quantity.into()); n]),
                    ],
                );
            }
            if none > 0 {
                record_notes.push(format!(
                    "{none} fitted records have no {} to draw",
                    quantity.to_uppercase()
                ));
            }
        }
    }

    // The curves.
    let mut curve_notes = Vec::new();
    let mut trace_records = Vec::new();
    let mut maxima = SeriesData::new(
        "sampled-grid maximum (not Cmax)",
        SeriesRole::Other,
        Geom::Point,
    );
    let mut maxima_curve: Vec<Option<String>> = Vec::new();
    for (((curve, report), quantities), (_, trace)) in
        reports.iter().zip(&endpoint_quantity).zip(&by_curve)
    {
        let geom = match &request.x {
            XAxis::Quantity {
                path: XPath::Points,
                ..
            } => Geom::Point,
            _ => Geom::Line,
        };
        let mut rows_out = CurveRows::new();
        let mut not_ok: BTreeMap<&'static str, usize> = BTreeMap::new();
        let mut reasons: Vec<String> = Vec::new();
        let (mut time_rows, mut event_rows) = (0usize, 0usize);
        let (mut t_min, mut t_max) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut segments_drawn = 0usize;
        for (subject, records) in request.subjects.iter().zip(&subject_records) {
            let keys = boundaries(records, &reports, subject);
            let mut rows: Vec<&TraceRow> = report
                .rows
                .iter()
                .filter(|r| r.subject == *subject)
                .collect();
            rows.sort_by(|a, b| {
                Position::of(a)
                    .cmp(&Position::of(b))
                    .then_with(|| a.requested_row.cmp(&b.requested_row))
            });
            for row in &rows {
                match row.origin {
                    RowOrigin::Time => {
                        time_rows += 1;
                        t_min = t_min.min(row.time);
                        t_max = t_max.max(row.time);
                    }
                    RowOrigin::Event => event_rows += 1,
                }
            }
            for endpoint in &endpoints {
                let quantity = &quantities[endpoint];
                let mut gap = 0usize;
                let mut previous: Option<(Option<usize>, Option<usize>, Option<usize>)> = None;
                let mut best: Option<(f64, f64, &TraceRow)> = None;
                let mut segment_xs: BTreeMap<String, Vec<f64>> = BTreeMap::new();
                for row in &rows {
                    let position = Position::of(row);
                    let crossed = keys.iter().filter(|k| position.after_boundary(k)).count();
                    let draw = (row.occasion_group, row.occasion, row.period_group);
                    let (status, value, reason) = quantity_value(row, quantity).unwrap_or((
                        ValueStatus::Unavailable,
                        None,
                        None,
                    ));
                    let x = x_of(row);
                    let ok = status == ValueStatus::Ok && value.is_some() && x.is_some();
                    if previous.is_some_and(|p| p != draw) {
                        gap += 1;
                    }
                    previous = Some(draw);
                    if !ok {
                        gap += 1;
                        *not_ok
                            .entry(if status == ValueStatus::Ok {
                                "without x"
                            } else {
                                status_word(status)
                            })
                            .or_default() += 1;
                        if let Some(reason) = reason {
                            if !reasons.contains(&reason) {
                                reasons.push(reason);
                            }
                        }
                    }
                    let group = format!("{subject}|{endpoint}|{}|{crossed}.{gap}", curve.word());
                    if ok {
                        segment_xs
                            .entry(group.clone())
                            .or_default()
                            .push(x.unwrap_or(f64::NAN));
                        let y = value.unwrap_or(f64::NAN);
                        if best.is_none_or(|(_, by, _)| y > by) {
                            best = Some((x.unwrap_or(f64::NAN), y, row));
                        }
                    }
                    rows_out.x.push(x.unwrap_or(f64::NAN));
                    rows_out.y.push(if ok {
                        value.unwrap_or(f64::NAN)
                    } else {
                        f64::NAN
                    });
                    rows_out.labels.push(format!(
                        "{subject} {} probe {} at {} ({})",
                        curve.word(),
                        row.requested_row,
                        format_number(row.time),
                        side_word(row.side)
                    ));
                    rows_out.identity.push(RecordIdentity {
                        subject: Some(subject.clone()),
                        source_row: row.source_row.map(|r| r as u64),
                        replicate: None,
                        endpoint: endpoint_of(endpoint),
                    });
                    rows_out.group.push(group);
                    rows_out.origin.push(Some(
                        match row.origin {
                            RowOrigin::Time => "time_probe",
                            RowOrigin::Event => "event_probe",
                        }
                        .into(),
                    ));
                    rows_out.side.push(Some(side_word(row.side).into()));
                    rows_out.requested_row.push(Some(row.requested_row as f64));
                    rows_out.status.push(Some(status_word(status).into()));
                    rows_out.segment.push(Some(crossed as f64));
                    rows_out.event_kind.push(row.event_kind.clone());
                    if !ok {
                        gap += 1;
                    }
                }
                segments_drawn += segment_xs.len();
                if let XAxis::Quantity {
                    id,
                    path: XPath::Refuse,
                } = &request.x
                {
                    for xs in segment_xs.values() {
                        let increasing = xs.windows(2).all(|w| w[1] > w[0]);
                        let decreasing = xs.windows(2).all(|w| w[1] < w[0]);
                        if !(increasing || decreasing) {
                            return Err(format!(
                                "`{id}` is not monotone along the {} curve of subject \
                                 `{subject}`, endpoint `{endpoint}`: a prediction curve against \
                                 it would not be single-valued; draw it as a path in time order \
                                 or as points",
                                curve.word()
                            ));
                        }
                    }
                }
                if request.mark_sampled_maximum {
                    if let Some((x, y, row)) = best {
                        maxima.push_record(
                            x,
                            y,
                            format!(
                                "{subject} {} sampled-grid maximum {} at {} ({}); not Cmax",
                                curve.word(),
                                format_number(y),
                                format_number(row.time),
                                side_word(row.side)
                            ),
                            RecordIdentity {
                                subject: Some(subject.clone()),
                                source_row: row.source_row.map(|r| r as u64),
                                replicate: None,
                                endpoint: endpoint_of(endpoint),
                            },
                        );
                        maxima_curve.push(Some(curve.word().into()));
                    }
                }
            }
        }
        let n = rows_out.x.len();
        let mut series = SeriesData::new(curve.layer_name(), curve.role(), geom.clone());
        for i in 0..n {
            series.push_record(
                rows_out.x[i],
                rows_out.y[i],
                rows_out.labels[i].clone(),
                rows_out.identity[i].clone(),
            );
        }
        let id = figure.push_series(series);
        // The line's segments: one polyline per value, a view that flattens the figure keeping
        // them one named series (`SEGMENT_GROUP`).
        let columns = vec![
            text(
                crate::SEGMENT_GROUP,
                rows_out.group.into_iter().map(Some).collect(),
            ),
            text("context", vec![Some(curve.context().into()); n]),
            text("origin", rows_out.origin),
            text("side", rows_out.side),
            Column::number("requested_row", rows_out.requested_row),
            text("status", rows_out.status),
            Column::number("segment", rows_out.segment),
            text("event_kind", rows_out.event_kind),
        ];
        extend_table(&mut figure, &id, columns);
        if geom == Geom::Line {
            if let Some(layer) = figure.layers.iter_mut().find(|l| l.id == id) {
                layer.mapping.group = Some(crate::SEGMENT_GROUP.into());
            }
        }

        // What the curve is.
        let range = if time_rows > 0 {
            format!(
                "{time_rows} time probes on [{}, {}]",
                format_number(t_min),
                format_number(t_max)
            )
        } else {
            "no time probes".to_string()
        };
        let mut note = format!(
            "{} curve: endpoint_prediction of a {} trace (request {}), {range} and \
             {event_rows} event-row probes over {} subject(s), {segments_drawn} segment(s)",
            curve.word(),
            curve.context(),
            &report.request_hash[..report.request_hash.len().min(12)],
            request.subjects.len(),
        );
        trace_records.push(serde_json::json!({
            "curve": curve.word(),
            "context": curve.context(),
            "request_hash": report.request_hash,
            "report_digest": trace.digest,
            "model_hash": report.model_hash,
            "event_fingerprint": report.event_fingerprint,
            "fit": report.provenance.fit,
            "fit_bundle": trace.fit_bundle,
            "time_probes": time_rows,
            "event_probes": event_rows,
            "time_range": (time_rows > 0).then_some([t_min, t_max]),
            "segments": segments_drawn,
            "requested_rows": report.requested_rows,
            "failed_rows": report.failed_rows,
            "failed_subjects": report.failed_subjects,
            "solver": report.provenance.solver,
            "threads": report.provenance.threads,
            "approximations": report.provenance.approximations,
        }));
        if !report.provenance.approximations.is_empty() {
            note.push_str(&format!(
                "; approximations: {}",
                report.provenance.approximations.join(", ")
            ));
        }
        curve_notes.push(note);
        if !not_ok.is_empty() {
            let total: usize = not_ok.values().sum();
            let parts: Vec<String> = not_ok.iter().map(|(k, v)| format!("{v} {k}")).collect();
            curve_notes.push(format!(
                "{} curve: {total} of {n} probes have no value ({}) and break the line{}",
                curve.word(),
                parts.join(", "),
                if reasons.is_empty() {
                    String::new()
                } else {
                    format!(": {}", reasons.join("; "))
                }
            ));
        }
        for failure in report
            .failures
            .iter()
            .filter(|f| request.subjects.contains(&f.subject))
        {
            curve_notes.push(format!(
                "{} curve: subject `{}` failed in the {} trace: {}",
                curve.word(),
                failure.subject,
                curve.context(),
                failure.message
            ));
        }
    }
    if request.mark_sampled_maximum && !maxima.is_empty() {
        let n = maxima.len();
        let id = figure.push_series(maxima);
        extend_table(
            &mut figure,
            &id,
            vec![
                text("context", maxima_curve),
                text("origin", vec![Some("probe_maximum".into()); n]),
            ],
        );
    }

    // -- layout: subjects and endpoints, a panel each or overlaid
    let subject_split = request.subjects.len() > 1;
    let endpoint_split = !single_unnamed && endpoints.len() > 1;
    let mut variables = Vec::new();
    if subject_split && request.subject_layout == GroupLayout::Panels {
        variables.push(FacetVariable {
            column: "subject".into(),
            label: "subject".into(),
            levels: request.subjects.clone(),
        });
    }
    if endpoint_split && request.endpoint_layout == GroupLayout::Panels {
        variables.push(FacetVariable {
            column: "endpoint".into(),
            label: "endpoint".into(),
            levels: endpoints.clone(),
        });
    }
    let mut overlay: Option<(&str, Vec<String>)> = None;
    if subject_split && request.subject_layout == GroupLayout::Overlay {
        overlay = Some(("subject", request.subjects.clone()));
    }
    if endpoint_split && request.endpoint_layout == GroupLayout::Overlay {
        if overlay.is_some() {
            return Err(
                "the subjects and the endpoints cannot both be overlaid: the colours show one of \
                 them; draw the other in panels"
                    .into(),
            );
        }
        overlay = Some(("endpoint", endpoints.clone()));
    }
    if !variables.is_empty() {
        let columns = if variables.len() == 2 {
            endpoints.len() as u32
        } else {
            (variables[0].levels.len() as f64).sqrt().ceil() as u32
        };
        let scales = if endpoint_split {
            FacetScales::FreeY
        } else {
            FacetScales::Fixed
        };
        figure.facet = Some(Facet::Wrap {
            variables,
            columns,
            scales,
            empty: EmptyPanels::Show,
        });
    }
    if let Some((column, levels)) = overlay {
        figure.fill = Some(ColorScale::Discrete {
            label: column.into(),
            levels,
        });
        let carrying: Vec<String> = figure
            .tables
            .iter()
            .filter(|t| t.column(column).is_some())
            .map(|t| t.id.clone())
            .collect();
        for layer in &mut figure.layers {
            if layer.table.as_ref().is_some_and(|t| carrying.contains(t))
                && layer.mapping.fill.is_none()
            {
                layer.mapping.fill = Some(column.into());
            }
        }
    }

    // -- a subject a trace failed: named in each of its panels, where no curve is drawn
    if figure.facet.is_some() {
        for (curve, report) in &reports {
            for failure in report
                .failures
                .iter()
                .filter(|f| request.subjects.contains(&f.subject))
            {
                for panel in figure
                    .panels()
                    .into_iter()
                    .filter(|p| p.level_of("subject").is_none_or(|s| s == failure.subject))
                {
                    figure.panel_notes.push(PanelNote {
                        panel,
                        text: format!(
                            "no {} curve for {}: it failed in the trace",
                            curve.word(),
                            failure.subject
                        ),
                    });
                }
            }
        }
    }

    // -- annotations: declared time-invariant covariates
    for id in &request.annotate {
        if sources.events.series.iter().any(|s| s.id == *id) {
            return Err(format!(
                "`{id}` is a time-varying series: it is read through its declared mapping as an \
                 evaluated trace quantity (an individual parameter or expression), never \
                 annotated as one value"
            ));
        }
        let covariate = crate::random_effects::baseline_covariate(sources.events, id)?;
        for subject in &request.subjects {
            let value = match covariate.values.get(subject) {
                Some(crate::random_effects::CovariateValue::Number(v)) => format!(
                    "{id} = {}{}",
                    format_number(*v),
                    covariate
                        .unit
                        .as_ref()
                        .map(|u| format!(" {u}"))
                        .unwrap_or_default()
                ),
                Some(crate::random_effects::CovariateValue::Level(l)) => format!("{id} = {l}"),
                None => format!("{id}: no declared value"),
            };
            let panels: Vec<_> = figure
                .panels()
                .into_iter()
                .filter(|p| p.level_of("subject") == Some(subject.as_str()))
                .collect();
            if panels.is_empty() {
                figure.notes.push(format!("subject {subject}: {value}"));
            } else {
                for panel in panels {
                    figure.panel_notes.push(PanelNote {
                        panel,
                        text: value.clone(),
                    });
                }
            }
        }
    }

    // -- notes and provenance
    let states: Vec<String> = [
        "observed",
        "censored",
        "aggregate",
        "missing",
        "excluded",
        "dose",
    ]
    .iter()
    .map(|w| format!("{} {w}", counts.get(w).copied().unwrap_or(0)))
    .collect();
    figure.notes.push(format!(
        "records of the selected subjects: {}",
        states.join(", ")
    ));
    if let Some(missing) = counts.get("missing") {
        figure.notes.push(format!(
            "{missing} missing records have no value and are not drawn"
        ));
    }
    if without_value > 0 {
        figure.notes.push(format!(
            "{without_value} observation-class records have no value to draw"
        ));
    }
    if without_x > 0 {
        figure.notes.push(format!(
            "{without_x} observation records have no trace row to read their x from and are not \
             drawn"
        ));
    }
    for (endpoint, n) in &left_out {
        figure.notes.push(format!(
            "{n} records of endpoint {endpoint} are not drawn: no curve of it was requested"
        ));
    }
    figure.notes.extend(record_notes);
    figure.notes.extend(curve_notes);
    figure.notes.push(
        "curves are sampled residual-free model evaluations (output traces), joined only within \
         segments that end at every dose, infusion change, reset, series or covariate event and \
         occasion change; a smooth line is a dense sample, not a continuous guarantee, and neither \
         curve is a stochastic simulation or an uncertainty band"
            .into(),
    );
    if request.mark_sampled_maximum {
        figure.notes.push(
            "a sampled-grid maximum is the largest probe value of its curve: the true maximum may \
             lie between probes, and it is not Cmax"
                .into(),
        );
    }
    if let XAxis::Quantity { id, path } = &request.x {
        figure.notes.push(match path {
            XPath::TimeOrdered => {
                format!("each curve is a path in time order against `{id}`, not a function of it")
            }
            XPath::Points => format!("each probe is a point against `{id}`; no line is implied"),
            XPath::Refuse => format!(
                "each curve is monotone in `{id}` within every segment; observations are placed at \
                 `{id}` read from the {} trace's row at their record",
                reports[0].0.context()
            ),
        });
    }
    // Each trace's whole provenance, for a reader of the figure: optional, so a reader that does
    // not know it draws the figure all the same.
    figure.extensions.push(crate::Extension {
        capability: PROFILE_TRACES_CAPABILITY.into(),
        required: false,
        payload: serde_json::json!({ "traces": trace_records }),
    });
    figure.provenance.model_id = Some(first.model_id.0.clone());
    figure.provenance.model_semantic_hash = Some(first.model_hash.clone());
    figure.provenance.events_fingerprint = Some(sources.events_fingerprint.to_string());
    figure.provenance.objective = sources.objective.clone().or_else(|| {
        reports
            .iter()
            .find_map(|(_, r)| r.provenance.fit.as_ref().and_then(|f| f.objective.clone()))
    });
    if reports.len() == 1 {
        figure.provenance.request_digest = Some(first.request_hash.clone());
    }
    if let [one] = request.subjects.as_slice() {
        figure.provenance.subject = Some(one.clone());
    }
    if let [one] = endpoints.as_slice() {
        figure.provenance.endpoint = Some(one.clone());
    }
    Ok(figure)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn events(records: Value) -> CanonicalEventDocument {
        let document = json!({
            "schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "records": records,
        });
        mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .document
    }

    fn record(subject: &str, time: f64, row: u64, kind: Value) -> Value {
        let mut value = json!({"subject": subject, "time": time, "order": null, "source_row": row});
        for (k, v) in kind.as_object().unwrap() {
            value[k] = v.clone();
        }
        value
    }

    /// A trace row at `time` on `side`, anchored on `(source row, event kind)` where given, with
    /// its `conc` value (a failed status where none).
    fn row(
        subject: &str,
        time: f64,
        side: &str,
        anchor: Option<(u64, &str)>,
        value: Option<f64>,
        n: usize,
    ) -> Value {
        let mut row = json!({
            "subject": subject,
            "time": time,
            "origin": if anchor.is_some() { "event" } else { "time" },
            "requested_row": n,
            "side": side,
            "values": [match value {
                Some(v) => json!({"id": "conc", "status": "ok", "value": v}),
                None => json!({"id": "conc", "status": "failed", "reason": "the solver stopped"}),
            }],
        });
        if let Some((source_row, kind)) = anchor {
            row["source_row"] = json!(source_row);
            row["event_kind"] = json!(kind);
        }
        row
    }

    fn solver() -> Value {
        json!({
            "value_only": "bdf", "first_order": "bdf", "second_order": "auto",
            "higher_order": "bdf",
            "tolerances": {"rtol": 1e-08, "atol": 1e-10, "deriv_atol_factor": 100.0}
        })
    }

    fn report(
        context: &str,
        document: &CanonicalEventDocument,
        rows: Vec<Value>,
    ) -> OutputTraceReport {
        let context = match context {
            "conditional_modes" => json!({"kind": "conditional_modes", "source": "fit_result"}),
            other => json!({"kind": other}),
        };
        let request = json!({
            "schema_version": "mantra.output-trace-request/v1alpha1",
            "context": context,
            "schedule": {"kind": "times", "values": [0.0], "event_side": "after"},
            "row_quantities": [
                {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}
            ],
        });
        let request: mantra_engine::output_trace::OutputTraceRequest =
            serde_json::from_value(request).unwrap();
        let n = rows.len();
        serde_json::from_value(json!({
            "schema_version": OUTPUT_TRACE_REPORT_SCHEMA,
            "model_id": "m",
            "model_hash": "model-hash",
            "event_fingerprint": mantra_data::semantic_fingerprint(document).unwrap(),
            "scenario_fingerprint": "s",
            "request_hash": mantra_data::canonical_hash(&request).unwrap(),
            "request": request,
            "provenance": {"context": context["kind"], "solver": solver(), "threads": 1},
            "rows": rows,
            "requested_rows": n,
            "failed_rows": 0,
            "failed_subjects": 0,
        }))
        .unwrap()
    }

    fn bolus(amount: f64) -> Value {
        json!({"kind": "dose", "administration": "iv", "amount": amount})
    }

    fn observed(value: f64) -> Value {
        json!({"kind": "observation", "value": value})
    }

    fn build(
        document: &CanonicalEventDocument,
        traces: &[OutputTraceReport],
        request: &ProfileRequest,
    ) -> Result<Figure, String> {
        let fingerprint = mantra_data::semantic_fingerprint(document).unwrap();
        observation_profiles(
            request,
            &ProfileSources {
                events: document,
                events_fingerprint: &fingerprint,
                diagnostics: None,
                traces: traces
                    .iter()
                    .map(|report| ProfileTrace {
                        report,
                        digest: None,
                        fit_bundle: None,
                    })
                    .collect(),
                objective: None,
            },
        )
    }

    fn typical(subjects: &[&str]) -> ProfileRequest {
        ProfileRequest::new(
            subjects.iter().map(|s| s.to_string()).collect(),
            vec![Curve::Typical],
        )
    }

    fn curve_layer(figure: &Figure, curve: Curve) -> &crate::Layer {
        figure
            .layers
            .iter()
            .find(|l| l.name == curve.layer_name())
            .expect("the curve's layer")
    }

    /// The curve layer's rows: `(x, y, group, side)`.
    fn curve_rows(figure: &Figure, curve: Curve) -> Vec<(f64, Option<f64>, String, String)> {
        let layer = curve_layer(figure, curve);
        let table = figure.table(layer.table.as_ref().unwrap()).unwrap();
        let column = |name: &str| table.column(name).unwrap();
        (0..table.rows())
            .map(|r| {
                (
                    column("x").values.number_at(r).unwrap(),
                    column("y").values.number_at(r),
                    column(crate::SEGMENT_GROUP)
                        .values
                        .text_at(r)
                        .unwrap()
                        .to_string(),
                    column("side").values.text_at(r).unwrap().to_string(),
                )
            })
            .collect()
    }

    fn two_bolus_subject() -> CanonicalEventDocument {
        events(json!([
            record("a", 0.0, 0, bolus(100.0)),
            record("a", 1.0, 1, observed(6.0)),
            record("a", 2.0, 2, bolus(100.0)),
            record("a", 3.0, 3, observed(9.0)),
        ]))
    }

    #[test]
    fn a_line_never_crosses_a_bolus_and_a_probe_at_it_takes_its_declared_side() {
        let document = two_bolus_subject();
        // Probes in a scrambled request order: the builder orders them by the total event order.
        let rows = vec![
            row("a", 2.0, "after", None, Some(13.0), 0),
            row("a", 0.5, "after", None, Some(8.0), 1),
            row("a", 2.0, "before", None, Some(4.0), 2),
            row("a", 1.5, "after", None, Some(5.0), 3),
            row("a", 2.0, "before", Some((2, "dose")), Some(4.0), 4),
            row("a", 2.0, "after", Some((2, "dose")), Some(13.0), 5),
            row("a", 2.5, "after", None, Some(11.0), 6),
            row("a", 0.0, "after", None, Some(10.0), 7),
        ];
        let trace = report("typical_for_subject", &document, rows);
        let figure = build(&document, &[trace], &typical(&["a"])).unwrap();
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
        let rows = curve_rows(&figure, Curve::Typical);
        let xs: Vec<f64> = rows.iter().map(|r| r.0).collect();
        assert_eq!(xs, [0.0, 0.5, 1.5, 2.0, 2.0, 2.0, 2.0, 2.5]);
        // Before the second dose: the time probe before every record at 2, then the probe
        // anchored before the dose; after it: the anchored probe, then the time probe after
        // every record at 2.
        let sides: Vec<&str> = rows.iter().map(|r| r.3.as_str()).collect();
        assert_eq!(&sides[3..7], ["before", "before", "after", "after"]);
        let ys: Vec<f64> = rows.iter().map(|r| r.1.unwrap()).collect();
        assert_eq!(&ys[3..7], [4.0, 4.0, 13.0, 13.0]);
        let before: Vec<&str> = rows[..5].iter().map(|r| r.2.as_str()).collect();
        let after: Vec<&str> = rows[5..].iter().map(|r| r.2.as_str()).collect();
        assert!(before.iter().all(|g| *g == before[0]), "{before:?}");
        assert!(after.iter().all(|g| *g == after[0]), "{after:?}");
        assert_ne!(
            before[0], after[0],
            "no segment joins values across the bolus"
        );
        let layer = curve_layer(&figure, Curve::Typical);
        assert_eq!(layer.geom, Geom::Line);
        assert_eq!(layer.mapping.group.as_deref(), Some(crate::SEGMENT_GROUP));
        assert_eq!(layer.role, SeriesRole::PopulationPredicted);
    }

    #[test]
    fn simultaneous_doses_each_end_a_segment_in_their_declared_order() {
        let mut first = record("a", 2.0, 2, bolus(50.0));
        first["order"] = json!(0);
        let mut second = record("a", 2.0, 3, bolus(50.0));
        second["order"] = json!(1);
        let document = events(json!([
            record("a", 0.0, 0, bolus(100.0)),
            record("a", 1.0, 1, observed(6.0)),
            first,
            second,
        ]));
        let rows = vec![
            row("a", 2.0, "after", Some((3, "dose")), Some(12.0), 0),
            row("a", 2.0, "before", Some((2, "dose")), Some(4.0), 1),
            row("a", 2.0, "before", Some((3, "dose")), Some(8.0), 2),
            row("a", 2.0, "after", Some((2, "dose")), Some(8.0), 3),
        ];
        let trace = report("typical_for_subject", &document, rows);
        let figure = build(&document, &[trace], &typical(&["a"])).unwrap();
        let rows = curve_rows(&figure, Curve::Typical);
        assert_eq!(
            rows.iter().map(|r| r.1.unwrap()).collect::<Vec<_>>(),
            [4.0, 8.0, 8.0, 12.0],
            "before the first, after the first, before the second, after the second"
        );
        let groups: Vec<&str> = rows.iter().map(|r| r.2.as_str()).collect();
        assert_eq!(groups[1], groups[2], "after the first is before the second");
        assert_ne!(groups[0], groups[1]);
        assert_ne!(groups[2], groups[3]);
    }

    #[test]
    fn a_failed_probe_is_kept_counted_and_bridged_by_no_line() {
        let document = two_bolus_subject();
        let rows = vec![
            row("a", 0.0, "after", None, Some(10.0), 0),
            row("a", 0.5, "after", None, Some(8.0), 1),
            row("a", 1.0, "after", None, None, 2),
            row("a", 1.5, "after", None, Some(5.0), 3),
        ];
        let trace = report("typical_for_subject", &document, rows);
        let figure = build(&document, &[trace], &typical(&["a"])).unwrap();
        let rows = curve_rows(&figure, Curve::Typical);
        assert_eq!(rows.len(), 4, "the failed probe stays in the table");
        assert_eq!(rows[2].1, None, "with no value");
        assert_ne!(rows[1].2, rows[3].2, "no line spans it");
        assert_ne!(rows[2].2, rows[1].2);
        assert_ne!(rows[2].2, rows[3].2);
        assert!(
            figure.notes.iter().any(|n| n
                .starts_with("typical curve: 1 of 4 probes have no value (1 failed)")
                && n.contains("the solver stopped")),
            "{:?}",
            figure.notes
        );
    }

    #[test]
    fn every_record_state_keeps_its_layer_and_its_count() {
        let document = events(json!([
            record("a", 0.0, 0, bolus(100.0)),
            record("a", 1.0, 1, observed(6.0)),
            record(
                "a",
                2.0,
                2,
                json!({"kind": "censored_observation", "lloq": 0.5})
            ),
            record("a", 3.0, 3, json!({"kind": "missing_observation"})),
            record(
                "a",
                4.0,
                4,
                json!({"kind": "excluded_observation", "value": 2.0, "reason": "assay"})
            ),
            record(
                "a",
                5.0,
                5,
                json!({"kind": "excluded_observation", "reason": "lost"})
            ),
        ]));
        let trace = report(
            "typical_for_subject",
            &document,
            vec![row("a", 1.0, "after", None, Some(6.5), 0)],
        );
        let figure = build(&document, &[trace], &typical(&["a"])).unwrap();
        let roles: Vec<SeriesRole> = figure.layers.iter().map(|l| l.role).collect();
        assert_eq!(
            roles,
            [
                SeriesRole::Observed,
                SeriesRole::Censored,
                SeriesRole::Excluded,
                SeriesRole::PopulationPredicted
            ]
        );
        let notes = figure.notes.join("\n");
        assert!(
            notes.contains("1 observed, 1 censored, 0 aggregate, 1 missing, 2 excluded, 1 dose"),
            "{notes}"
        );
        assert!(notes.contains("1 missing records have no value"), "{notes}");
        assert!(
            notes.contains("1 observation-class records have no value to draw"),
            "{notes}"
        );
        // Observation rows say they are records; probes say they are probes.
        let observed = figure
            .table(figure.layers[0].table.as_ref().unwrap())
            .unwrap();
        assert_eq!(
            observed.column("origin").unwrap().values.text_at(0),
            Some("record")
        );
        let curve = figure
            .table(figure.layers[3].table.as_ref().unwrap())
            .unwrap();
        assert_eq!(
            curve.column("origin").unwrap().values.text_at(0),
            Some("time_probe")
        );
        assert_eq!(
            curve.column("context").unwrap().values.text_at(0),
            Some("typical_for_subject")
        );
        // Each trace's provenance is an optional extension: a reader that does not know it still
        // draws the figure.
        let extension = &figure.extensions[0];
        assert_eq!(extension.capability, PROFILE_TRACES_CAPABILITY);
        assert!(!extension.required);
        let trace = &extension.payload["traces"][0];
        assert_eq!(trace["context"], "typical_for_subject");
        assert_eq!(trace["time_probes"], 1);
        assert_eq!(trace["time_range"], json!([1.0, 1.0]));
        assert!(figure.problems(&[]).is_empty());
    }

    #[test]
    fn mismatched_sources_and_missing_curves_are_refused_by_name() {
        let document = two_bolus_subject();
        let one_row = || vec![row("a", 1.0, "after", None, Some(6.0), 0)];
        let typical_trace = report("typical_for_subject", &document, one_row());
        let individual = report("conditional_modes", &document, one_row());
        let both = ProfileRequest::new(vec!["a".into()], Curve::ALL.to_vec());
        let error = build(&document, std::slice::from_ref(&typical_trace), &both).unwrap_err();
        assert!(
            error.contains("the individual curve was requested and no conditional_modes trace"),
            "{error}"
        );
        // Another model.
        let mut other = individual.clone();
        other.model_hash = "another".into();
        let error = build(&document, &[typical_trace.clone(), other], &both).unwrap_err();
        assert!(
            error.contains("of model model-hash") && error.contains("of model another"),
            "{error}"
        );
        // Other events.
        let elsewhere = events(json!([
            record("a", 0.0, 0, bolus(1.0)),
            record("a", 1.0, 1, observed(1.0))
        ]));
        let error = build(
            &elsewhere,
            &[typical_trace.clone(), individual.clone()],
            &both,
        )
        .unwrap_err();
        assert!(error.contains("not the given events"), "{error}");
        // A subject not in a trace, and one not in the events.
        let document_b = events(json!([
            record("a", 0.0, 0, bolus(1.0)),
            record("b", 0.0, 1, bolus(1.0)),
        ]));
        let typical_b = report("typical_for_subject", &document_b, one_row());
        let error = build(
            &document_b,
            std::slice::from_ref(&typical_b),
            &typical(&["b"]),
        )
        .unwrap_err();
        assert_eq!(error, "subject `b` is not in the typical_for_subject trace");
        let error = build(
            &document_b,
            std::slice::from_ref(&typical_b),
            &typical(&["z"]),
        )
        .unwrap_err();
        assert_eq!(error, "subject `z` has no record in the events");
        // An endpoint the trace does not predict.
        let mut request = typical(&["a"]);
        request.endpoints = vec!["PD".into()];
        let error = build(&document, std::slice::from_ref(&typical_trace), &request).unwrap_err();
        assert!(error.contains("predicts no endpoint `PD`"), "{error}");
        // An explicit-latents trace is neither curve.
        let mut explicit = typical_trace.clone();
        explicit.request.context = TraceContext::ExplicitLatents {
            subjects: Vec::new(),
        };
        explicit.request_hash = mantra_data::canonical_hash(&explicit.request).unwrap();
        let error = build(&document, &[explicit], &typical(&["a"])).unwrap_err();
        assert!(error.contains("explicit_latents"), "{error}");
        // An altered report.
        let mut altered = typical_trace.clone();
        altered.request.schedule = mantra_engine::output_trace::TraceSchedule::Times {
            values: vec![9.0],
            event_side: Side::After,
        };
        let error = build(&document, &[altered], &typical(&["a"])).unwrap_err();
        assert!(error.contains("the report was altered"), "{error}");
        // A trace for a curve not requested, and two of one context.
        let error = build(
            &document,
            &[typical_trace.clone(), individual.clone()],
            &typical(&["a"]),
        )
        .unwrap_err();
        assert!(
            error.contains("the individual curve was not requested"),
            "{error}"
        );
        let error = build(
            &document,
            &[typical_trace.clone(), typical_trace.clone()],
            &typical(&["a"]),
        )
        .unwrap_err();
        assert!(error.contains("ambiguous"), "{error}");
        // Too many subjects.
        let mut many = typical(&["a", "b"]);
        many.max_subjects = 1;
        assert!(build(&document_b, &[typical_b], &many)
            .unwrap_err()
            .contains("at most 1"));
    }

    #[test]
    fn subjects_are_panels_by_default_or_overlaid_and_lines_never_join_them() {
        let document = events(json!([
            record("a", 0.0, 0, bolus(100.0)),
            record("a", 1.0, 1, observed(6.0)),
            record("b", 0.0, 2, bolus(100.0)),
            record("b", 1.0, 3, observed(7.0)),
        ]));
        let rows = vec![
            row("a", 0.5, "after", None, Some(8.0), 0),
            row("a", 1.0, "after", None, Some(6.0), 1),
            row("b", 0.5, "after", None, Some(9.0), 0),
            row("b", 1.0, "after", None, Some(7.0), 1),
        ];
        let trace = report("typical_for_subject", &document, rows);
        let request = typical(&["a", "b"]);
        let figure = build(&document, std::slice::from_ref(&trace), &request).unwrap();
        match &figure.facet {
            Some(Facet::Wrap { variables, .. }) => {
                assert_eq!(variables[0].column, "subject");
                assert_eq!(variables[0].levels, ["a", "b"]);
            }
            other => panic!("{other:?}"),
        }
        let rows = curve_rows(&figure, Curve::Typical);
        assert!(rows[0].2.starts_with("a|") && rows[2].2.starts_with("b|"));
        assert_ne!(rows[1].2, rows[2].2);
        let mut overlay = request.clone();
        overlay.subject_layout = GroupLayout::Overlay;
        let figure = build(&document, std::slice::from_ref(&trace), &overlay).unwrap();
        assert!(figure.facet.is_none());
        assert!(
            matches!(&figure.fill, Some(ColorScale::Discrete { label, .. }) if label == "subject")
        );
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
        let curve = curve_layer(&figure, Curve::Typical);
        assert_eq!(curve.mapping.fill.as_deref(), Some("subject"));
        assert_eq!(curve.mapping.group.as_deref(), Some(crate::SEGMENT_GROUP));
    }

    #[test]
    fn an_occasion_change_ends_a_segment() {
        let document = two_bolus_subject();
        let mut rows = vec![
            row("a", 0.5, "after", None, Some(8.0), 0),
            row("a", 1.0, "after", None, Some(6.0), 1),
            row("a", 1.5, "after", None, Some(7.0), 2),
        ];
        rows[0]["occasion"] = json!(0);
        rows[1]["occasion"] = json!(0);
        rows[2]["occasion"] = json!(1);
        let trace = report("typical_for_subject", &document, rows);
        let figure = build(&document, &[trace], &typical(&["a"])).unwrap();
        let rows = curve_rows(&figure, Curve::Typical);
        assert_eq!(rows[0].2, rows[1].2);
        assert_ne!(rows[1].2, rows[2].2);
    }

    #[test]
    fn a_nonmonotone_x_is_refused_unless_a_path_or_points_are_declared() {
        let document = two_bolus_subject();
        let mut rows = vec![
            row("a", 0.5, "after", None, Some(8.0), 0),
            row("a", 1.0, "after", None, Some(6.0), 1),
            row("a", 1.5, "after", None, Some(5.0), 2),
        ];
        for (row, x) in rows.iter_mut().zip([1.0, 3.0, 2.0]) {
            row["values"]
                .as_array_mut()
                .unwrap()
                .push(json!({"id": "effect", "status": "ok", "value": x}));
        }
        let mut trace = report("typical_for_subject", &document, rows);
        trace.request.row_quantities.push(
            serde_json::from_value(json!({
                "id": "effect",
                "source": {"kind": "individual_parameter", "parameter": "E"}
            }))
            .unwrap(),
        );
        trace.request_hash = mantra_data::canonical_hash(&trace.request).unwrap();
        let mut request = typical(&["a"]);
        let with = |path| XAxis::Quantity {
            id: "effect".into(),
            path,
        };
        request.x = with(XPath::Refuse);
        let error = build(&document, std::slice::from_ref(&trace), &request).unwrap_err();
        assert!(error.contains("`effect` is not monotone"), "{error}");
        request.x = with(XPath::TimeOrdered);
        let figure = build(&document, std::slice::from_ref(&trace), &request).unwrap();
        assert_eq!(
            curve_rows(&figure, Curve::Typical)
                .iter()
                .map(|r| r.0)
                .collect::<Vec<_>>(),
            [1.0, 3.0, 2.0],
            "a path in time order"
        );
        assert!(figure
            .notes
            .iter()
            .any(|n| n.contains("a path in time order")));
        request.x = with(XPath::Points);
        let figure = build(&document, std::slice::from_ref(&trace), &request).unwrap();
        assert_eq!(curve_layer(&figure, Curve::Typical).geom, Geom::Point);
        request.x = XAxis::Quantity {
            id: "nothing".into(),
            path: XPath::Points,
        };
        assert!(build(&document, &[trace], &request)
            .unwrap_err()
            .contains("not a row quantity"));
    }

    #[test]
    fn a_declared_baseline_covariate_annotates_each_subject_s_panel() {
        let document = json!({
            "schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "covariates": [{"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 1.0,
                "upper": 400.0}, "missingness": {"policy": "forbidden"}}],
            "series": [{"id": "ALB", "value": {"type": "numeric", "unit": "g/L"},
                "missingness": {"policy": "forbidden"}}],
            "records": [
                record("a", 0.0, 0, bolus(100.0)),
                record("a", 0.0, 1, json!({"kind": "covariate_value", "covariate": "WT", "value": 61.5})),
                record("a", 1.0, 2, observed(6.0)),
                record("b", 0.0, 3, bolus(100.0)),
                record("b", 0.0, 4, json!({"kind": "covariate_value", "covariate": "WT", "value": 84.0})),
                record("b", 1.0, 5, observed(7.0)),
            ],
        });
        let document = mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .document;
        let rows = vec![
            row("a", 0.5, "after", None, Some(8.0), 0),
            row("b", 0.5, "after", None, Some(9.0), 0),
        ];
        let trace = report("typical_for_subject", &document, rows);
        let mut request = typical(&["a", "b"]);
        request.annotate = vec!["WT".into()];
        let figure = build(&document, std::slice::from_ref(&trace), &request).unwrap();
        let notes: Vec<(Option<&str>, &str)> = figure
            .panel_notes
            .iter()
            .map(|n| (n.panel.level_of("subject"), n.text.as_str()))
            .collect();
        assert_eq!(
            notes,
            [(Some("a"), "WT = 61.5 kg"), (Some("b"), "WT = 84 kg")]
        );
        // Overlaid, the subjects share a panel: the values are figure notes.
        request.subject_layout = GroupLayout::Overlay;
        let figure = build(&document, std::slice::from_ref(&trace), &request).unwrap();
        assert!(figure
            .notes
            .contains(&"subject a: WT = 61.5 kg".to_string()));
        // A series is time-varying: never one value per subject.
        request.annotate = vec!["ALB".into()];
        let error = build(&document, std::slice::from_ref(&trace), &request).unwrap_err();
        assert!(error.contains("`ALB` is a time-varying series"), "{error}");
        request.annotate = vec!["HT".into()];
        let error = build(&document, &[trace], &request).unwrap_err();
        assert!(error.contains("declare no covariate `HT`"), "{error}");
    }

    #[test]
    fn the_sampled_maximum_is_marked_and_never_called_cmax() {
        let document = two_bolus_subject();
        let rows = vec![
            row("a", 0.5, "after", None, Some(8.0), 0),
            row("a", 1.25, "after", None, Some(9.5), 1),
            row("a", 1.5, "after", None, Some(7.0), 2),
        ];
        let trace = report("typical_for_subject", &document, rows);
        let mut request = typical(&["a"]);
        request.mark_sampled_maximum = true;
        let figure = build(&document, &[trace], &request).unwrap();
        let layer = figure
            .layers
            .iter()
            .find(|l| l.name.starts_with("sampled-grid maximum"))
            .unwrap();
        assert_eq!(layer.name, "sampled-grid maximum (not Cmax)");
        let table = figure.table(layer.table.as_ref().unwrap()).unwrap();
        assert_eq!(table.column("x").unwrap().values.number_at(0), Some(1.25));
        assert_eq!(table.column("y").unwrap().values.number_at(0), Some(9.5));
        assert!(table
            .column("label")
            .unwrap()
            .values
            .text_at(0)
            .unwrap()
            .ends_with("not Cmax"));
        assert!(figure.notes.iter().any(|n| n.contains("it is not Cmax")));
    }

    /// A trace report of `context` whose request asks for `quantities` (row-quantity JSON).
    fn report_of(
        context: &str,
        document: &CanonicalEventDocument,
        rows: Vec<Value>,
        quantities: Value,
    ) -> OutputTraceReport {
        let mut report = report(context, document, rows);
        report.request.row_quantities = serde_json::from_value(quantities).unwrap();
        report.request_hash = mantra_data::canonical_hash(&report.request).unwrap();
        report
    }

    fn endpoint_quantity(id: &str, endpoint: &str) -> Value {
        json!({"id": id, "source": {"kind": "endpoint_prediction", "endpoint": endpoint}})
    }

    /// A time probe with the given quantity values.
    fn probe(subject: &str, time: f64, n: usize, values: Value) -> Value {
        json!({"subject": subject, "time": time, "origin": "time", "requested_row": n,
               "side": "after", "values": values})
    }

    fn ok(id: &str, value: f64) -> Value {
        json!({"id": id, "status": "ok", "value": value})
    }

    fn diagnostics(subjects: &[&str], residuals: Value) -> PopulationDiagnostics {
        let subjects: Vec<Value> = subjects
            .iter()
            .map(|s| {
                json!({"subject": s, "eta": [], "eta_standard_errors": [],
                       "individual_parameters": [], "individual_shrinkage_percent": [],
                       "information_distance": 0.0, "mean_leverage": null})
            })
            .collect();
        serde_json::from_value(json!({
            "schema_version": "mantra.diagnostics-report/v1alpha2",
            "model_id": "m",
            "model_hash": "model-hash",
            "eta_shrinkage": [],
            "epsilon_shrinkage": {"sd_shrinkage_fraction": 0.0, "sd_shrinkage_percent": 0.0,
                                  "sd_iwres": 1.0, "sd_npde": null, "observation_count": 0},
            "subjects": subjects,
            "residuals": residuals,
            "provenance": {"cwres_linearization": "-", "npde_replicates": null,
                           "npde_seed": null, "shrinkage_definition": "-",
                           "geometry_metric": "-"},
        }))
        .unwrap()
    }

    /// A residual record of an observed record with its PRED and IPRED.
    fn residual(
        subject: &str,
        time: f64,
        row: u64,
        endpoint: Option<&str>,
        pred: Option<f64>,
        ipred: Option<f64>,
    ) -> Value {
        let mut value = json!({"subject": subject, "time": time, "source_row": row,
            "record_state": "observed", "observation": 1.0, "pred": pred, "ipred": ipred,
            "res": null, "ires": null, "wres": null, "iwres": null, "cwres": null, "pde": null,
            "npde": null, "geometric_leverage": null, "geodesic_residual": null});
        if let Some(e) = endpoint {
            value["endpoint"] = json!(e);
        }
        value
    }

    /// The profile from `traces` (each with its fit bundle) and a diagnostics report.
    fn profile(
        document: &CanonicalEventDocument,
        traces: &[(&OutputTraceReport, Option<&str>)],
        request: &ProfileRequest,
        diagnostics: Option<(&PopulationDiagnostics, Option<&str>)>,
        objective: Option<&str>,
    ) -> Result<Figure, String> {
        let fingerprint = mantra_data::semantic_fingerprint(document).unwrap();
        observation_profiles(
            request,
            &ProfileSources {
                events: document,
                events_fingerprint: &fingerprint,
                diagnostics: diagnostics.map(|(d, b)| (d, b.map(str::to_string))),
                traces: traces
                    .iter()
                    .map(|(report, bundle)| ProfileTrace {
                        report,
                        digest: Some("sha256:report".into()),
                        fit_bundle: bundle.map(str::to_string),
                    })
                    .collect(),
                objective: objective.map(str::to_string),
            },
        )
    }

    /// A layer's `(x, y)` rows, by its name.
    fn points_of(figure: &Figure, name: &str) -> Vec<(f64, f64)> {
        let layer = figure
            .layers
            .iter()
            .find(|l| l.name == name)
            .unwrap_or_else(|| panic!("no layer `{name}`"));
        let table = figure.table(layer.table.as_ref().unwrap()).unwrap();
        (0..table.rows())
            .map(|r| {
                (
                    table.column("x").unwrap().values.number_at(r).unwrap(),
                    table.column("y").unwrap().values.number_at(r).unwrap(),
                )
            })
            .collect()
    }

    #[test]
    fn a_curve_is_named_by_its_word_or_context_and_a_malformed_request_is_refused_by_name() {
        assert_eq!(Curve::parse("individual"), Some(Curve::Individual));
        assert_eq!(Curve::parse("conditional_modes"), Some(Curve::Individual));
        assert_eq!(Curve::parse("typical"), Some(Curve::Typical));
        assert_eq!(Curve::parse("typical_for_subject"), Some(Curve::Typical));
        // Never PRED or IPRED, and no other context.
        for word in ["PRED", "IPRED", "explicit_latents", ""] {
            assert_eq!(Curve::parse(word), None, "{word}");
        }
        let document = two_bolus_subject();
        let trace = report(
            "typical_for_subject",
            &document,
            vec![row("a", 1.0, "after", None, Some(6.0), 0)],
        );
        let traces = std::slice::from_ref(&trace);
        assert_eq!(
            build(&document, traces, &typical(&[])).unwrap_err(),
            "a profile draws a declared set of subjects: name at least one"
        );
        assert_eq!(
            build(&document, traces, &typical(&["a", "a"])).unwrap_err(),
            "subject `a` is declared twice"
        );
        assert_eq!(
            build(
                &document,
                traces,
                &ProfileRequest::new(vec!["a".into()], vec![])
            )
            .unwrap_err(),
            "a profile draws at least one curve (individual or typical)"
        );
        assert_eq!(
            build(
                &document,
                traces,
                &ProfileRequest::new(vec!["a".into()], vec![Curve::Typical, Curve::Typical])
            )
            .unwrap_err(),
            "the typical curve is requested twice"
        );
        let mut request = typical(&["a"]);
        request.record_predictions = true;
        assert_eq!(
            build(&document, traces, &request).unwrap_err(),
            "fitted-record predictions are read from a diagnostics report: give one"
        );
    }

    #[test]
    fn a_trace_that_is_not_a_curve_of_this_model_is_refused_by_name() {
        let document = two_bolus_subject();
        let rows = || vec![row("a", 1.0, "after", None, Some(6.0), 0)];
        let typical_trace = report("typical_for_subject", &document, rows());
        let mut other_schema = typical_trace.clone();
        other_schema.schema_version = "mantra.output-trace-report/v0".into();
        let error = build(&document, &[other_schema], &typical(&["a"])).unwrap_err();
        assert_eq!(
            error,
            format!(
                "a trace is a {OUTPUT_TRACE_REPORT_SCHEMA} report, not mantra.output-trace-report/v0"
            )
        );
        // The provenance names another context than the request.
        let mut relabelled = typical_trace.clone();
        relabelled.provenance.context = "conditional_modes".into();
        assert_eq!(
            build(&document, &[relabelled], &typical(&["a"])).unwrap_err(),
            "a trace's request is a typical_for_subject request and its provenance says \
             conditional_modes"
        );
        // The individual curve's modes must be of the model its rows are of.
        let individual = ProfileRequest::new(vec!["a".into()], vec![Curve::Individual]);
        let mut modes = report("conditional_modes", &document, rows());
        modes.provenance.evaluation_model_hash = Some("model-hash".into());
        assert!(build(&document, std::slice::from_ref(&modes), &individual).is_ok());
        modes.provenance.evaluation_model_hash = Some("another".into());
        assert_eq!(
            build(&document, &[modes], &individual).unwrap_err(),
            "the conditional_modes trace's modes are of model another, its rows of model \
             model-hash"
        );
        // A trace with no endpoint prediction holds no curve; one asking for an endpoint twice
        // does not say which is the curve.
        let without = report_of(
            "typical_for_subject",
            &document,
            rows(),
            json!([{"id": "cl", "source": {"kind": "individual_parameter", "parameter": "CL"}}]),
        );
        assert_eq!(
            build(&document, &[without], &typical(&["a"])).unwrap_err(),
            "the typical_for_subject trace has no endpoint_prediction quantity: it holds no curve"
        );
        let twice = report_of(
            "typical_for_subject",
            &document,
            rows(),
            json!([
                endpoint_quantity("conc", "DV"),
                endpoint_quantity("conc2", "DV")
            ]),
        );
        let error = build(&document, &[twice], &typical(&["a"])).unwrap_err();
        assert!(
            error.starts_with("the typical_for_subject trace asks for endpoint `DV` twice"),
            "{error}"
        );
    }

    #[test]
    fn the_sources_must_name_one_fit_run_and_one_fit() {
        let document = two_bolus_subject();
        let rows = || vec![row("a", 1.0, "after", None, Some(6.0), 0)];
        let typical_trace = report("typical_for_subject", &document, rows());
        let diagnostics = diagnostics(&["a"], json!([]));
        // The diagnostics report and a trace from different fit runs.
        assert_eq!(
            profile(
                &document,
                &[(&typical_trace, Some("run-2"))],
                &typical(&["a"]),
                Some((&diagnostics, Some("run-1"))),
                None,
            )
            .unwrap_err(),
            "the diagnostics report is of fit run run-1 and the typical_for_subject trace of fit \
             run run-2: a profile reads one fit"
        );
        // The same run named twice is one fit.
        assert!(profile(
            &document,
            &[(&typical_trace, Some("run-1"))],
            &typical(&["a"]),
            Some((&diagnostics, Some("run-1"))),
            None,
        )
        .is_ok());
        // A diagnostics report of another model.
        let mut refitted = diagnostics.clone();
        refitted.model_hash = "another".into();
        assert_eq!(
            profile(
                &document,
                &[(&typical_trace, None)],
                &typical(&["a"]),
                Some((&refitted, None)),
                None,
            )
            .unwrap_err(),
            "the diagnostics report is of model another and the traces of model model-hash: a \
             fit's diagnostics and its traces are of its fitted model"
        );
        // A trace read from one run whose estimates name another.
        let fit = |digest: &str, bundle: Option<&str>| {
            Some(
                serde_json::from_value(json!({
                    "digest": digest, "bundle_id": bundle, "objective": "LaplaceContinuous"
                }))
                .unwrap(),
            )
        };
        let mut estimated = typical_trace.clone();
        estimated.provenance.fit = fit("sha256:aa", Some("run-3"));
        let error = profile(
            &document,
            &[(&estimated, Some("run-1"))],
            &typical(&["a"]),
            None,
            None,
        )
        .unwrap_err();
        assert_eq!(
            error,
            "the typical_for_subject trace is of fit run run-1 and the typical_for_subject \
             trace's fit of fit run run-3: a profile reads one fit"
        );
        // Two traces evaluated at different estimates.
        let both = ProfileRequest::new(vec!["a".into()], Curve::ALL.to_vec());
        let mut modes = report("conditional_modes", &document, rows());
        modes.provenance.fit = fit("sha256:bb", None);
        estimated.provenance.fit = fit("sha256:aa", None);
        assert_eq!(
            profile(
                &document,
                &[(&estimated, None), (&modes, None)],
                &both,
                None,
                None
            )
            .unwrap_err(),
            "the conditional_modes trace was evaluated at the fit sha256:bb and the \
             typical_for_subject trace at the fit sha256:aa: a profile reads one fit"
        );
        // At the same estimates: drawn, the objective read from them unless the caller names it.
        modes.provenance.fit = fit("sha256:aa", None);
        let figure = profile(
            &document,
            &[(&estimated, None), (&modes, None)],
            &both,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            figure.provenance.objective.as_deref(),
            Some("LaplaceContinuous")
        );
        // Two traces: no single request digest stands for the figure.
        assert_eq!(figure.provenance.request_digest, None);
        let traces = &figure.extensions[0].payload["traces"];
        assert_eq!(traces[0]["curve"], "individual");
        assert_eq!(traces[0]["fit"]["digest"], "sha256:aa");
        assert_eq!(traces[0]["report_digest"], "sha256:report");
        let named = profile(
            &document,
            &[(&estimated, None), (&modes, None)],
            &both,
            None,
            Some("map(LaplaceContinuous)"),
        )
        .unwrap();
        assert_eq!(
            named.provenance.objective.as_deref(),
            Some("map(LaplaceContinuous)")
        );
    }

    #[test]
    fn fitted_record_predictions_are_drawn_beside_the_curves_and_a_missing_one_is_counted() {
        let document = two_bolus_subject();
        let rows = || vec![row("a", 1.0, "after", None, Some(6.0), 0)];
        let typical_trace = report("typical_for_subject", &document, rows());
        let modes = report("conditional_modes", &document, rows());
        let mut request = ProfileRequest::new(vec!["a".into()], Curve::ALL.to_vec());
        request.record_predictions = true;
        let report = diagnostics(
            &["a"],
            json!([
                residual("a", 1.0, 1, None, Some(5.5), Some(6.2)),
                residual("a", 3.0, 3, None, Some(8.0), None),
            ]),
        );
        let figure = profile(
            &document,
            &[(&typical_trace, None), (&modes, None)],
            &request,
            Some((&report, None)),
            None,
        )
        .unwrap();
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
        assert_eq!(
            points_of(&figure, "IPRED at fitted records (conditional modes)"),
            [(1.0, 6.2)]
        );
        assert_eq!(
            points_of(&figure, "PRED at fitted records (random effects zero)"),
            [(1.0, 5.5), (3.0, 8.0)]
        );
        assert!(figure
            .notes
            .contains(&"1 fitted records have no IPRED to draw".to_string()));
        assert!(!figure.notes.iter().any(|n| n.contains("no PRED")));
        // A subject the report does not have, and a report whose records are not these events'.
        let elsewhere = diagnostics(&[], json!([]));
        assert_eq!(
            profile(
                &document,
                &[(&typical_trace, None), (&modes, None)],
                &request,
                Some((&elsewhere, None)),
                None,
            )
            .unwrap_err(),
            "subject `a` is not in the diagnostics report"
        );
        let at_a_dose = diagnostics(
            &["a"],
            json!([residual("a", 0.0, 0, None, Some(1.0), None)]),
        );
        let error = profile(
            &document,
            &[(&typical_trace, None), (&modes, None)],
            &request,
            Some((&at_a_dose, None)),
            None,
        )
        .unwrap_err();
        assert!(
            error.starts_with(
                "the diagnostics report's record at source row 0 of subject `a` is not an \
                 observation-class record of the given events"
            ),
            "{error}"
        );
    }

    /// Subjects `a` and `b`, each a dose then a PK and a PD observation at 1 and a PK one at 2.
    fn two_endpoint_events() -> CanonicalEventDocument {
        let mut records = Vec::new();
        for (k, subject) in ["a", "b"].iter().enumerate() {
            let r = 4 * k as u64;
            let mut pk = record(subject, 1.0, r + 1, observed(5.0));
            pk["endpoint"] = json!("PK");
            let mut pd = record(subject, 1.0, r + 2, observed(2.0));
            pd["endpoint"] = json!("PD");
            let mut late = record(subject, 2.0, r + 3, observed(3.0));
            late["endpoint"] = json!("PK");
            records.extend([record(subject, 0.0, r, bolus(100.0)), pk, pd, late]);
        }
        events(Value::Array(records))
    }

    fn two_endpoint_trace(
        document: &CanonicalEventDocument,
        endpoints: &[&str],
    ) -> OutputTraceReport {
        let mut rows = Vec::new();
        for subject in ["a", "b"] {
            for (n, t) in [0.5, 1.5].iter().enumerate() {
                let values: Vec<Value> = endpoints
                    .iter()
                    .map(|e| ok(&e.to_lowercase(), 10.0 * t))
                    .collect();
                rows.push(probe(subject, *t, n, Value::Array(values)));
            }
        }
        let quantities: Vec<Value> = endpoints
            .iter()
            .map(|e| endpoint_quantity(&e.to_lowercase(), e))
            .collect();
        report_of(
            "typical_for_subject",
            document,
            rows,
            Value::Array(quantities),
        )
    }

    #[test]
    fn endpoints_are_panels_with_their_own_y_or_overlaid_and_records_of_no_curve_are_named() {
        let document = two_endpoint_events();
        let trace = two_endpoint_trace(&document, &["PK", "PD"]);
        let traces = std::slice::from_ref(&trace);
        // One subject: a panel per endpoint, each with its own y.
        let figure = build(&document, traces, &typical(&["a"])).unwrap();
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
        match &figure.facet {
            Some(Facet::Wrap {
                variables, scales, ..
            }) => {
                assert_eq!(variables.len(), 1);
                assert_eq!(variables[0].column, "endpoint");
                assert_eq!(variables[0].levels, ["PK", "PD"]);
                assert_eq!(*scales, FacetScales::FreeY);
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(figure.provenance.endpoint, None);
        // Two subjects: subject by endpoint, a column per endpoint.
        let figure = build(&document, traces, &typical(&["a", "b"])).unwrap();
        match &figure.facet {
            Some(Facet::Wrap {
                variables, columns, ..
            }) => {
                let named: Vec<&str> = variables.iter().map(|v| v.column.as_str()).collect();
                assert_eq!(named, ["subject", "endpoint"]);
                assert_eq!(*columns, 2);
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(figure.panels().len(), 4);
        // The endpoints overlaid in their own colours; never both groupings at once.
        let mut overlay = typical(&["a"]);
        overlay.endpoint_layout = GroupLayout::Overlay;
        let figure = build(&document, traces, &overlay).unwrap();
        assert!(figure.facet.is_none());
        assert!(
            matches!(&figure.fill, Some(ColorScale::Discrete { label, levels })
            if label == "endpoint" && levels == &["PK", "PD"])
        );
        let mut both = typical(&["a", "b"]);
        both.endpoint_layout = GroupLayout::Overlay;
        both.subject_layout = GroupLayout::Overlay;
        assert!(build(&document, traces, &both)
            .unwrap_err()
            .starts_with("the subjects and the endpoints cannot both be overlaid"));
        // A declared endpoint: the other endpoint's records are counted, not drawn.
        let mut pk = typical(&["a"]);
        pk.endpoints = vec!["PK".into()];
        pk.record_predictions = true;
        let report = diagnostics(
            &["a"],
            json!([
                residual("a", 1.0, 1, Some("PK"), Some(4.5), None),
                residual("a", 1.0, 2, Some("PD"), Some(2.5), None),
            ]),
        );
        let figure = profile(
            &document,
            &[(&trace, None)],
            &pk,
            Some((&report, None)),
            None,
        )
        .unwrap();
        assert!(figure.facet.is_none());
        assert_eq!(points_of(&figure, "observed"), [(1.0, 5.0), (2.0, 3.0)]);
        assert_eq!(
            points_of(&figure, "PRED at fitted records (random effects zero)"),
            [(1.0, 4.5)]
        );
        assert!(figure.notes.contains(
            &"1 records of endpoint PD are not drawn: no curve of it was requested".to_string()
        ));
        assert_eq!(figure.provenance.endpoint.as_deref(), Some("PK"));
        // Records of an endpoint no trace predicts, undeclared, are refused.
        let pk_only = two_endpoint_trace(&document, &["PK"]);
        assert_eq!(
            build(&document, &[pk_only], &typical(&["a"])).unwrap_err(),
            "subject `a` has records of endpoint `PD`, which the traces predict no curve of"
        );
        // A record naming no endpoint, beside curves of two.
        let unnamed = events(json!([
            record("a", 0.0, 0, bolus(100.0)),
            record("a", 1.0, 1, observed(5.0)),
        ]));
        let trace = two_endpoint_trace(&unnamed, &["PK", "PD"]);
        assert_eq!(
            build(&unnamed, &[trace], &typical(&["a"])).unwrap_err(),
            "the record at source row 1 of subject `a` names no endpoint, and the curves are of 2 \
             endpoints"
        );
    }

    #[test]
    fn a_subject_a_trace_failed_is_named_in_its_own_panel_and_approximations_are_stated() {
        let document = events(json!([
            record("a", 0.0, 0, bolus(100.0)),
            record("a", 1.0, 1, observed(6.0)),
            record("b", 0.0, 2, bolus(100.0)),
            record("b", 1.0, 3, observed(7.0)),
        ]));
        let mut trace = report(
            "typical_for_subject",
            &document,
            vec![
                row("a", 0.5, "after", None, Some(8.0), 0),
                row("a", 1.0, "after", None, Some(6.0), 1),
            ],
        );
        trace.failures = serde_json::from_value(
            json!([{"subject": "b", "message": "the solver stopped at t = 0.2"}]),
        )
        .unwrap();
        trace.failed_subjects = 1;
        trace.provenance.approximations = vec!["series resampled at event times".into()];
        let mut request = typical(&["a", "b"]);
        request.mark_sampled_maximum = true;
        let figure = build(&document, &[trace], &request).unwrap();
        assert!(figure.notes.contains(
            &"typical curve: subject `b` failed in the typical_for_subject trace: the solver \
              stopped at t = 0.2"
                .to_string()
        ));
        assert!(
            figure
                .notes
                .iter()
                .any(|n| n.starts_with("typical curve: endpoint_prediction")
                    && n.ends_with("; approximations: series resampled at event times")),
            "{:?}",
            figure.notes
        );
        let notes: Vec<(Option<&str>, &str)> = figure
            .panel_notes
            .iter()
            .map(|n| (n.panel.level_of("subject"), n.text.as_str()))
            .collect();
        assert_eq!(
            notes,
            [(Some("b"), "no typical curve for b: it failed in the trace")]
        );
        // Only the subject with a curve has a sampled maximum.
        assert_eq!(
            points_of(&figure, "sampled-grid maximum (not Cmax)"),
            [(0.5, 8.0)]
        );
    }

    #[test]
    fn every_probe_without_a_value_is_counted_by_status_with_its_reasons_once() {
        let document = two_bolus_subject();
        let status = |s: &str, reason: Option<&str>| {
            let mut v = json!({"id": "conc", "status": s});
            if let Some(r) = reason {
                v["reason"] = json!(r);
            }
            json!([v])
        };
        let rows = vec![
            probe("a", 0.25, 0, json!([ok("conc", 9.0)])),
            probe("a", 0.5, 1, status("non_finite", None)),
            probe(
                "a",
                0.75,
                2,
                status("unavailable", Some("before the first record")),
            ),
            probe("a", 1.0, 3, status("failed", Some("the solver stopped"))),
            probe("a", 1.25, 4, status("failed", Some("the solver stopped"))),
            probe("a", 1.5, 5, json!([ok("conc", 5.0)])),
        ];
        let trace = report("typical_for_subject", &document, rows);
        let figure = build(&document, &[trace], &typical(&["a"])).unwrap();
        assert!(
            figure.notes.contains(
                &"typical curve: 4 of 6 probes have no value (2 failed, 1 non_finite, 1 \
                  unavailable) and break the line: before the first record; the solver stopped"
                    .to_string()
            ),
            "{:?}",
            figure.notes
        );
        let layer = curve_layer(&figure, Curve::Typical);
        let table = figure.table(layer.table.as_ref().unwrap()).unwrap();
        let statuses: Vec<&str> = (0..table.rows())
            .map(|r| table.column("status").unwrap().values.text_at(r).unwrap())
            .collect();
        assert_eq!(
            statuses,
            ["ok", "non_finite", "unavailable", "failed", "failed", "ok"]
        );
        // Without a reason, the note ends at the break.
        let trace = report(
            "typical_for_subject",
            &document,
            vec![
                probe("a", 0.25, 0, json!([ok("conc", 9.0)])),
                probe("a", 0.5, 1, status("non_finite", None)),
            ],
        );
        let figure = build(&document, &[trace], &typical(&["a"])).unwrap();
        assert!(figure.notes.contains(
            &"typical curve: 1 of 2 probes have no value (1 non_finite) and break the line"
                .to_string()
        ));
    }

    #[test]
    fn probes_at_one_time_and_side_keep_their_requested_order() {
        let document = two_bolus_subject();
        let rows = vec![
            row("a", 0.5, "after", None, Some(8.0), 1),
            row("a", 0.5, "after", None, Some(7.0), 0),
            row("a", 0.25, "after", None, Some(9.0), 2),
        ];
        let trace = report("typical_for_subject", &document, rows);
        let figure = build(&document, &[trace], &typical(&["a"])).unwrap();
        let ys: Vec<Option<f64>> = curve_rows(&figure, Curve::Typical)
            .iter()
            .map(|r| r.1)
            .collect();
        assert_eq!(ys, [Some(9.0), Some(7.0), Some(8.0)]);
    }

    #[test]
    fn a_monotone_x_quantity_places_observations_and_fitted_records_at_their_own_rows() {
        let document = two_bolus_subject();
        let with_effect = |mut row: Value, effect: Option<f64>| {
            row["values"].as_array_mut().unwrap().push(match effect {
                Some(e) => json!({"id": "effect", "status": "ok", "value": e, "unit": "ng/mL"}),
                None => json!({"id": "effect", "status": "unavailable"}),
            });
            row
        };
        let rows = vec![
            with_effect(row("a", 0.5, "after", None, Some(8.0), 0), Some(1.0)),
            // The observation at row 1 has its own row: it is drawn at that row's x.
            with_effect(
                row("a", 1.0, "after", Some((1, "observed")), Some(6.1), 1),
                Some(1.5),
            ),
            // A probe whose x did not evaluate breaks the line and is counted.
            with_effect(row("a", 1.5, "after", None, Some(5.0), 2), None),
        ];
        let trace = report_of(
            "typical_for_subject",
            &document,
            rows,
            json!([
                endpoint_quantity("conc", "DV"),
                {"id": "effect", "source": {"kind": "individual_parameter", "parameter": "E"}}
            ]),
        );
        let mut request = typical(&["a"]);
        request.x = XAxis::Quantity {
            id: "effect".into(),
            path: XPath::Refuse,
        };
        request.record_predictions = true;
        let report = diagnostics(
            &["a"],
            json!([
                residual("a", 1.0, 1, None, Some(5.9), None),
                residual("a", 3.0, 3, None, Some(8.8), None),
            ]),
        );
        let figure = profile(
            &document,
            &[(&trace, None)],
            &request,
            Some((&report, None)),
            None,
        )
        .unwrap();
        assert_eq!(figure.x.label(), "effect");
        assert_eq!(figure.x.unit(), Some("ng/mL"));
        // The observation at row 3 has no row to read its x from: counted, not drawn.
        assert_eq!(points_of(&figure, "observed"), [(1.5, 6.0)]);
        assert_eq!(
            points_of(&figure, "PRED at fitted records (random effects zero)"),
            [(1.5, 5.9)]
        );
        let notes = figure.notes.join("\n");
        for expected in [
            "1 observation records have no trace row to read their x from and are not drawn",
            "1 fitted records have no PRED to draw",
            "typical curve: 1 of 3 probes have no value (1 without x) and break the line",
            "each curve is monotone in `effect` within every segment; observations are placed at \
             `effect` read from the typical_for_subject trace's row at their record",
        ] {
            assert!(notes.contains(expected), "{expected}\n{notes}");
        }
    }

    #[test]
    fn aggregate_records_are_drawn_at_their_summary_or_their_limit() {
        let document = json!({
            "schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "summary_statistics": [{"id": "n", "value": {"type": "numeric", "unit": "1",
                "lower": 1.0}, "missingness": {"policy": "forbidden"}}],
            "records": [
                record("a", 0.0, 0, bolus(100.0)),
                record("a", 1.0, 1, json!({"kind": "aggregate_observation", "value": 12.5,
                    "statistics": {"n": 24.0}})),
                record("a", 2.0, 2, json!({"kind": "aggregate_observation", "lloq": 0.1,
                    "statistics": {"n": 16.0}})),
            ],
        });
        let document = mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .document;
        let trace = report(
            "typical_for_subject",
            &document,
            vec![row("a", 1.0, "after", None, Some(12.0), 0)],
        );
        let figure = build(&document, &[trace], &typical(&["a"])).unwrap();
        let layer = &figure.layers[0];
        assert_eq!(layer.role, SeriesRole::Aggregate);
        assert_eq!(points_of(&figure, &layer.name), [(1.0, 12.5), (2.0, 0.1)]);
        assert!(figure.notes.iter().any(|n| {
            n
            == "records of the selected subjects: 0 observed, 0 censored, 2 aggregate, 0 missing, \
                0 excluded, 1 dose"
        }));
    }

    #[test]
    fn a_categorical_covariate_annotates_its_level_and_an_absent_value_is_said() {
        let document = json!({
            "schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "covariates": [{"id": "SEX", "value": {"type": "categorical",
                "levels": ["MALE", "FEMALE"]}, "missingness": {"policy": "explicit_states",
                "states": ["not_recorded"]}}],
            "records": [
                record("a", 0.0, 0, bolus(100.0)),
                record("a", 0.0, 1, json!({"kind": "covariate_value", "covariate": "SEX",
                    "value": "FEMALE"})),
                record("a", 1.0, 2, observed(6.0)),
                record("b", 0.0, 3, bolus(100.0)),
                record("b", 0.0, 4, json!({"kind": "covariate_value", "covariate": "SEX",
                    "missing": "not_recorded"})),
                record("b", 1.0, 5, observed(7.0)),
            ],
        });
        let document = mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .document;
        let rows = vec![
            row("a", 0.5, "after", None, Some(8.0), 0),
            row("b", 0.5, "after", None, Some(9.0), 0),
        ];
        let trace = report("typical_for_subject", &document, rows);
        let mut request = typical(&["a", "b"]);
        request.annotate = vec!["SEX".into()];
        let figure = build(&document, &[trace], &request).unwrap();
        let notes: Vec<(Option<&str>, &str)> = figure
            .panel_notes
            .iter()
            .map(|n| (n.panel.level_of("subject"), n.text.as_str()))
            .collect();
        assert_eq!(
            notes,
            [
                (Some("a"), "SEX = FEMALE"),
                (Some("b"), "SEX: no declared value")
            ]
        );
    }

    #[test]
    fn a_number_is_written_without_trailing_zeros_and_never_as_negative_zero() {
        assert_eq!(format_number(84.0), "84");
        assert_eq!(format_number(61.5), "61.5");
        assert_eq!(format_number(-0.25), "-0.25");
        assert_eq!(format_number(0.0), "0");
        assert_eq!(format_number(1e-9), "0");
        assert_eq!(format_number(-1e-9), "0");
        assert_eq!(format_number(1.0 / 3.0), "0.333333");
    }
}
