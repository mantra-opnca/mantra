//! Portable plots: a `mantra.plot-spec/v1alpha1` drawn on a braille canvas, every role with its
//! glyph, a cursor whose point is highlighted and whose exact value is printed, a time window
//! that clips what is drawn and counts what it leaves out, and a note for whatever else the
//! terminal could not show (log scale on a non-positive value, markers thinned to the width).
//! A timeline is drawn as lanes, one per record state, with the state's word beside its lane.
use mantra_types::math;

use super::{clip, fmt_num};
use crate::theme::{StateKind, Theme};
use mantra_api::plot::v1alpha1::{Marker as PlotMarker, PlotKind, PlotSpec, Series};
use mantra_api::plot::SeriesRole;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::symbols::Marker;
use ratatui::text::{Line, Span};
use ratatui::widgets::canvas::{self, Canvas};
use ratatui::widgets::Paragraph;
use ratatui::Frame;

#[derive(Debug, Clone, Copy)]
pub struct PlotOptions {
    pub log_y: bool,
    /// Index into `cursor_points`: the x-sorted marker points (or, on a line plot, the first
    /// series' points) inside the window.
    pub cursor: Option<usize>,
    /// Each series scaled to its own range (a fit trace's objective beside its gradient norm).
    pub normalize_per_series: bool,
    pub focused: bool,
    /// The x range shown; points outside are counted, not drawn.
    pub x_window: Option<(f64, f64)>,
}

/// The point under the cursor, for the inspector and the strip.
#[derive(Debug, Clone, PartialEq)]
pub struct CursorPoint {
    pub series: String,
    pub role: SeriesRole,
    pub x: f64,
    pub y: f64,
    pub label: Option<String>,
    /// The record's subject, source row and endpoint, from the figure's record identity (a
    /// v1alpha1 document, which has none, from its label `<subject> row N`).
    pub subject: Option<String>,
    pub source_row: Option<u64>,
    pub endpoint: Option<String>,
}

fn role_color(role: SeriesRole, theme: &Theme) -> Color {
    let style = match role {
        SeriesRole::Observed
        | SeriesRole::Iteration
        | SeriesRole::Eigenvalue
        | SeriesRole::PopulationPredicted
        | SeriesRole::CovariateMeasurement
        | SeriesRole::ObservedStatistic => theme.state(StateKind::Neutral),
        SeriesRole::Predicted
        | SeriesRole::Other
        | SeriesRole::Estimate
        | SeriesRole::SimulatedStatistic
        | SeriesRole::Distribution => theme.accent(),
        SeriesRole::Censored => theme.state(StateKind::Warn),
        SeriesRole::Excluded | SeriesRole::RejectedIteration | SeriesRole::Failed => {
            theme.state(StateKind::Fail)
        }
        SeriesRole::Missing => theme.state(StateKind::Running),
        SeriesRole::Dose => theme.state(StateKind::Ok),
        SeriesRole::Reset
        | SeriesRole::Event
        | SeriesRole::Aggregate
        | SeriesRole::Simulated
        | SeriesRole::Reference => theme.dim(),
    };
    style.fg.unwrap_or(Color::Reset)
}

/// Whether a series is drawn as a polyline: a line marker (a spaghetti of replicates, an
/// interval's edge), or a role that is a line wherever it appears.
fn is_line(series: &Series) -> bool {
    series.marker == PlotMarker::Line
        || matches!(
            series.role,
            SeriesRole::Predicted
                | SeriesRole::PopulationPredicted
                | SeriesRole::Iteration
                | SeriesRole::SimulatedStatistic
                | SeriesRole::Reference
        )
}

/// The marker glyph of the series at `index`: its role's glyph, except that the second, third
/// and later estimate or eigenvalue series of one plot (a comparison's candidates beside its
/// reference) take glyphs of their own, so runs of one role stay apart on the canvas and in
/// the legend.
fn marker_glyph(spec: &PlotSpec, index: usize, theme: &Theme) -> &'static str {
    let s = &spec.series[index];
    if !matches!(s.role, SeriesRole::Estimate | SeriesRole::Eigenvalue) {
        return theme.glyph(s.role.glyph(), s.role.ascii());
    }
    let repeat = spec.series[..index]
        .iter()
        .filter(|t| t.role == s.role)
        .count();
    const RING: [(&str, &str); 3] = [("■", "%"), ("▲", "&"), ("●", "@")];
    match repeat {
        0 => theme.glyph(s.role.glyph(), s.role.ascii()),
        n => {
            let (glyph, ascii) = RING[(n - 1) % RING.len()];
            theme.glyph(glyph, ascii)
        }
    }
}

/// A point after the y transform: x, y and the index into the series' points.
type Transformed = (f64, f64, usize);

fn in_window(x: f64, window: Option<(f64, f64)>) -> bool {
    window.is_none_or(|(lo, hi)| x >= lo && x <= hi)
}

/// A series' finite points after the y transform, x-sorted, with the count that could not be
/// shown on a log axis.
fn transformed(series: &Series, log_y: bool) -> (Vec<Transformed>, usize) {
    let mut dropped = 0;
    let mut points: Vec<(f64, f64, usize)> = series
        .points
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            if !p.x.is_finite() || !p.y.is_finite() {
                return None;
            }
            if log_y {
                if p.y > 0.0 {
                    Some((p.x, math::log10(p.y), i))
                } else {
                    dropped += 1;
                    None
                }
            } else {
                Some((p.x, p.y, i))
            }
        })
        .collect();
    points.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    (points, dropped)
}

/// The points inside the window, keeping one neighbour outside on each side of a line so the
/// segment that crosses the edge is still drawn (the canvas clips it); the count left out.
fn windowed(
    points: Vec<Transformed>,
    line: bool,
    window: Option<(f64, f64)>,
) -> (Vec<Transformed>, usize) {
    let Some((lo, hi)) = window else {
        return (points, 0);
    };
    let first_in = points.iter().position(|p| p.0 >= lo);
    let last_in = points.iter().rposition(|p| p.0 <= hi);
    let (Some(first), Some(last)) = (first_in, last_in) else {
        return (Vec::new(), points.len());
    };
    if first > last {
        return (Vec::new(), points.len());
    }
    let outside = points.len() - (last + 1 - first);
    let (start, end) = if line {
        (first.saturating_sub(1), (last + 2).min(points.len()))
    } else {
        (first, last + 1)
    };
    (points[start..end].to_vec(), outside)
}

fn range(values: impl Iterator<Item = f64>) -> Option<(f64, f64)> {
    let mut range: Option<(f64, f64)> = None;
    for v in values {
        range = Some(match range {
            None => (v, v),
            Some((lo, hi)) => (lo.min(v), hi.max(v)),
        });
    }
    range.map(|(lo, hi)| {
        if lo == hi {
            (lo - 0.5, hi + 0.5)
        } else {
            (lo, hi)
        }
    })
}

/// Round tick values across `lo..hi`, about `target` of them, and their spacing: a step of
/// 1, 2, 2.5 or 5 times a power of ten, the ticks its multiples inside the range.
pub fn nice_ticks(lo: f64, hi: f64, target: u16) -> (Vec<f64>, f64) {
    if !(lo.is_finite() && hi.is_finite() && hi > lo) {
        return (Vec::new(), 1.0);
    }
    let raw = (hi - lo) / f64::from(target.max(1));
    let magnitude = math::powf(10.0, math::log10(raw).floor());
    let step = [1.0, 2.0, 2.5, 5.0, 10.0]
        .into_iter()
        .map(|m| m * magnitude)
        .find(|step| *step >= raw)
        .unwrap_or(10.0 * magnitude);
    let first = (lo / step).ceil();
    let last = (hi / step).floor();
    let count = (last - first) as usize + 1;
    if !(1..=64).contains(&count) {
        return (Vec::new(), step);
    }
    (
        (0..count).map(|k| (first + k as f64) * step).collect(),
        step,
    )
}

/// A tick's text: as many decimals as its spacing needs and no more; on a log axis the value
/// the decade stands for.
pub fn tick_label(value: f64, step: f64, log_y: bool) -> String {
    if log_y {
        let shown = math::powf(10.0, value);
        return if (1e-3..1e5).contains(&shown) {
            let text = format!("{shown:.3}");
            text.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            format!("{shown:.0e}")
        };
    }
    // A multiple of the step that should be zero is zero, not the rounding left of it.
    let value = if value.abs() < step * 1e-9 {
        0.0
    } else {
        value
    };
    let magnitude = value.abs();
    if magnitude >= 1e6 || (magnitude != 0.0 && magnitude < 1e-4) {
        return format!("{value:.1e}");
    }
    let exponent = math::log10(step).floor();
    let mantissa = step / math::powf(10.0, exponent);
    let halves = usize::from((mantissa - 2.5).abs() < 1e-9);
    let decimals = if exponent < 0.0 {
        (-exponent) as usize + halves
    } else if exponent == 0.0 {
        halves
    } else {
        0
    };
    format!("{value:.decimals$}")
}

fn label(value: f64, log_y: bool) -> String {
    if log_y {
        // The axis is in decades; the label is the value.
        fmt_num(math::powf(10.0, value))
    } else {
        fmt_num(value)
    }
}

/// The series the cursor walks: on a line plot the first series; otherwise every marker series,
/// or the first series where there is no marker series.
fn cursor_series(spec: &PlotSpec) -> Vec<usize> {
    if spec.kind == PlotKind::Line {
        return (!spec.series.is_empty()).then_some(0).into_iter().collect();
    }
    let markers: Vec<usize> = spec
        .series
        .iter()
        .enumerate()
        .filter(|(_, s)| !is_line(s) && s.marker != PlotMarker::Bar)
        .map(|(i, _)| i)
        .collect();
    if markers.is_empty() {
        (!spec.series.is_empty()).then_some(0).into_iter().collect()
    } else {
        markers
    }
}

/// The cursor's stops: `(series index, point index)` over the finite points of the cursor
/// series inside the window, x-sorted (ties in series order).
pub fn cursor_points(spec: &PlotSpec, window: Option<(f64, f64)>) -> Vec<(usize, usize)> {
    let mut stops: Vec<(f64, usize, usize)> = Vec::new();
    for s in cursor_series(spec) {
        for (k, p) in spec.series[s].points.iter().enumerate() {
            if p.x.is_finite() && p.y.is_finite() && in_window(p.x, window) {
                stops.push((p.x, s, k));
            }
        }
    }
    stops.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    stops.into_iter().map(|(_, s, k)| (s, k)).collect()
}

pub fn cursor_count(spec: &PlotSpec, window: Option<(f64, f64)>) -> usize {
    cursor_points(spec, window).len()
}

/// The subject and source row a v1alpha1 point's label names (`<subject> row N`): read only for
/// a document that carries no record identity.
pub fn record_of(label: &str) -> Option<(Option<String>, u64)> {
    let (head, number) = label.trim_end().rsplit_once(' ')?;
    let subject = head.strip_suffix("row")?.trim_end();
    let row = number.parse().ok()?;
    Some(((!subject.is_empty()).then(|| subject.to_string()), row))
}

pub fn source_row_of(label: &str) -> Option<u64> {
    record_of(label).map(|(_, row)| row)
}

/// The exact point under the cursor.
pub fn cursor_point(
    spec: &PlotSpec,
    window: Option<(f64, f64)>,
    cursor: usize,
) -> Option<CursorPoint> {
    let (s, k) = *cursor_points(spec, window).get(cursor)?;
    let series = &spec.series[s];
    let point = series.points[k];
    let label = series.labels.get(k).cloned();
    let (subject, source_row, endpoint) = match series.records.get(k) {
        Some(r) => (r.subject.clone(), r.source_row, r.endpoint.clone()),
        None => {
            let record = label.as_deref().and_then(record_of);
            (
                record.as_ref().and_then(|(subject, _)| subject.clone()),
                record.map(|(_, row)| row),
                None,
            )
        }
    };
    Some(CursorPoint {
        series: series.name.clone(),
        role: series.role,
        x: point.x,
        y: point.y,
        subject,
        source_row,
        endpoint,
        label,
    })
}

/// The cursor stop whose label names `source_row`, for the strip's row to move the cursor.
pub fn cursor_for_row(
    spec: &PlotSpec,
    window: Option<(f64, f64)>,
    source_row: u64,
) -> Option<usize> {
    cursor_points(spec, window).iter().position(|&(s, k)| {
        let series = &spec.series[s];
        match series.records.get(k) {
            Some(r) => r.source_row == Some(source_row),
            None => series.labels.get(k).and_then(|l| source_row_of(l)) == Some(source_row),
        }
    })
}

/// The legend's entries packed into rows of at most `width` columns, an entry never split.
/// The legend in at most `max_rows` rows of `width`, an entry never split (issue #423): where
/// the series do not fit, the last row ends with how many more there are, so no series is left
/// out of it without a word.
fn legend_rows<'a>(spec: &PlotSpec, width: usize, max_rows: usize, theme: &Theme) -> Vec<Line<'a>> {
    // (glyph, its colour, text, width) per entry.
    let mut entries: Vec<(&'static str, ratatui::style::Color, String, usize)> = Vec::new();
    for (index, s) in spec.series.iter().enumerate() {
        // A curve drawn in segments (issue #327) is several series of one name and role: one
        // entry, its points counted over them all.
        if spec.series[..index]
            .iter()
            .any(|e| e.name == s.name && e.role == s.role)
        {
            continue;
        }
        let points: usize = spec
            .series
            .iter()
            .filter(|e| e.name == s.name && e.role == s.role)
            .map(|e| e.points.len())
            .sum();
        let glyph = if is_line(s)
            && !matches!(
                s.role,
                SeriesRole::Predicted | SeriesRole::PopulationPredicted
            ) {
            theme.glyph("─", "-")
        } else {
            marker_glyph(spec, index, theme)
        };
        let text = format!("{} ({points})  ", s.name);
        let entry_width = glyph.chars().count() + 1 + text.chars().count();
        entries.push((glyph, role_color(s.role, theme), text, entry_width));
    }
    // Rows of entry indices.
    let mut rows: Vec<Vec<usize>> = Vec::new();
    let mut used = 0usize;
    for (k, entry) in entries.iter().enumerate() {
        if rows.is_empty() || (!rows.last().unwrap().is_empty() && used + entry.3 > width) {
            rows.push(Vec::new());
            used = 0;
        }
        rows.last_mut().unwrap().push(k);
        used += entry.3;
    }
    let max_rows = max_rows.max(1);
    let mut more = 0usize;
    if rows.len() > max_rows {
        more = rows[max_rows..].iter().map(Vec::len).sum();
        rows.truncate(max_rows);
        // Room for the count on the last row, an entry at a time.
        let last = rows.last_mut().unwrap();
        loop {
            let tail = format!("+{more} more").chars().count();
            let used: usize = last.iter().map(|&k| entries[k].3).sum();
            if used + tail <= width || last.len() <= 1 {
                break;
            }
            last.pop();
            more += 1;
        }
    }
    let count = rows.len();
    rows.into_iter()
        .enumerate()
        .map(|(r, row)| {
            let mut spans: Vec<Span> = Vec::new();
            for k in row {
                let (glyph, color, text, _) = &entries[k];
                spans.push(Span::styled(
                    format!("{glyph} "),
                    Style::default().fg(*color),
                ));
                spans.push(Span::raw(text.clone()));
            }
            if more > 0 && r + 1 == count {
                spans.push(Span::styled(format!("+{more} more"), theme.dim()));
            }
            Line::from(spans)
        })
        .collect()
}

/// Draws the plot; returns its canvas and the data range across it, where it drew one, so a
/// click on the canvas can be read as an x.
pub fn render(
    frame: &mut Frame,
    area: Rect,
    spec: &PlotSpec,
    options: PlotOptions,
    theme: &Theme,
) -> Option<(Rect, (f64, f64))> {
    render_named(frame, area, spec, options, theme, &[])
}

/// `render` for a figure whose y is a row index: `y_names[i]` is written beside row `i` in
/// place of the number.
pub fn render_named(
    frame: &mut Frame,
    area: Rect,
    spec: &PlotSpec,
    options: PlotOptions,
    theme: &Theme,
    y_names: &[String],
) -> Option<(Rect, (f64, f64))> {
    let context = spec
        .provenance
        .subject
        .as_ref()
        .map(|subject| format!("subject {subject} {} Esc all", theme.glyph("·", "-")));
    let block = super::panel_fit(&spec.title, context, options.focused, theme, area.width);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height < 4 || inner.width < 10 {
        frame.render_widget(
            Paragraph::new(Span::styled("too small for a plot", theme.dim())),
            inner,
        );
        return None;
    }
    if spec.series.iter().all(|s| s.points.is_empty()) {
        let text = if spec.notes.is_empty() {
            "no points yet".to_string()
        } else {
            spec.notes.join("; ")
        };
        frame.render_widget(Paragraph::new(Span::styled(text, theme.dim())), inner);
        return None;
    }
    // The legend takes up to three rows where the plot has the height, an entry never split,
    // and says how many series it could not list.
    let legend_rows_allowed = if inner.height >= 12 {
        3
    } else if inner.height >= 6 {
        2
    } else {
        1
    };
    let legend = legend_rows(spec, inner.width as usize, legend_rows_allowed, theme);
    let legend_height = (legend.len() as u16).clamp(1, legend_rows_allowed as u16);
    // Notes that do not fit beside the axis get a row of their own under it.
    let note_row = inner.height >= 7;
    // Tick labels along x have a row of their own where the plot has the height for it.
    let x_tick_row = inner.height >= 10 && inner.width >= 30;
    let [legend_area, plot_area, x_ticks_area, axis_area, notes_area] = Layout::vertical([
        Constraint::Length(legend_height),
        Constraint::Min(2),
        Constraint::Length(u16::from(x_tick_row)),
        Constraint::Length(1),
        Constraint::Length(u16::from(note_row)),
    ])
    .areas(inner);
    frame.render_widget(Paragraph::new(legend), legend_area);

    let timeline = spec.kind == PlotKind::Timeline;
    // A timeline keeps a column for the lane labels beside the canvas.
    let (lanes_area, canvas_area) = if timeline {
        let width = (plot_area.width / 4).clamp(6, 12);
        let [lanes, canvas] =
            Layout::horizontal([Constraint::Length(width), Constraint::Min(4)]).areas(plot_area);
        (Some(lanes), canvas)
    } else {
        (None, plot_area)
    };

    let mut notes: Vec<String> = spec.notes.clone();
    let mut outside = 0usize;
    let series: Vec<(&Series, Vec<Transformed>)> = spec
        .series
        .iter()
        .map(|s| {
            let (points, dropped) = transformed(s, options.log_y);
            if dropped > 0 {
                notes.push(format!("{dropped} {} points not on a log axis", s.name));
            }
            let (points, left_out) = windowed(points, is_line(s), options.x_window);
            if !is_line(s) {
                outside += left_out;
            }
            (s, points)
        })
        .collect();
    if outside > 0 {
        notes.push(format!("{outside} markers outside the window"));
    }
    // The x range holds every marker and, where whiskers are drawn, every whisker end: a
    // standard deviation wider than the differences is then the picture, not a line off the
    // canvas.
    let whisker_x = spec
        .series
        .iter()
        .filter(|_| !options.log_y)
        .filter_map(|s| s.uncertainty.as_ref())
        .flat_map(|band| band.lower.iter().chain(band.upper.iter()).map(|q| q.x));
    let data_x = range(
        series
            .iter()
            .flat_map(|(_, p)| p.iter().map(|q| q.0))
            .chain(whisker_x),
    )
    .unwrap_or((0.0, 1.0));
    let x_range = options.x_window.unwrap_or(data_x);
    let y_shared =
        range(series.iter().flat_map(|(_, p)| p.iter().map(|q| q.1))).unwrap_or((0.0, 1.0));
    let per_series: Vec<(f64, f64)> = series
        .iter()
        .map(|(_, p)| range(p.iter().map(|q| q.1)).unwrap_or((0.0, 1.0)))
        .collect();
    let lanes = spec.series.len();
    let y_bounds = if options.normalize_per_series {
        (0.0, 1.0)
    } else if timeline {
        (-0.5, lanes as f64 - 0.5)
    } else {
        y_shared
    };
    let scale = |i: usize, y: f64| -> f64 {
        if options.normalize_per_series {
            let (lo, hi) = per_series[i];
            (y - lo) / (hi - lo)
        } else {
            y
        }
    };
    let y_pad = if timeline {
        0.0
    } else {
        (y_bounds.1 - y_bounds.0) * 0.05
    };
    // Tick labels along y take a gutter left of the canvas: on a shared axis only (a trace
    // scaled per series has no one axis, and a timeline's lanes have their words).
    let y_ticks = if !y_names.is_empty() && plot_area.width >= 34 {
        let room = (plot_area.width as usize / 3).clamp(6, 24);
        y_names
            .iter()
            .enumerate()
            .map(|(row, name)| (row as f64, super::clip_middle(name, room, theme)))
            .collect::<Vec<_>>()
    } else if !timeline
        && !options.normalize_per_series
        && plot_area.height >= 5
        && plot_area.width >= 34
    {
        let (ticks, step) = nice_ticks(y_bounds.0, y_bounds.1, (plot_area.height / 3).clamp(3, 6));
        ticks
            .into_iter()
            .map(|v| (v, tick_label(v, step, options.log_y)))
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let canvas_area = if y_ticks.is_empty() {
        canvas_area
    } else {
        let gutter = y_ticks
            .iter()
            .map(|(_, label)| label.chars().count())
            .max()
            .unwrap_or(0) as u16
            + 1;
        let [gutter_area, canvas] =
            Layout::horizontal([Constraint::Length(gutter), Constraint::Min(10)])
                .areas(canvas_area);
        let (bottom, top) = (y_bounds.0 - y_pad, y_bounds.1 + y_pad);
        let rows = f64::from(canvas.height.max(1) - 1);
        let mut taken = vec![false; canvas.height as usize];
        for (value, label) in &y_ticks {
            let row = ((top - value) / (top - bottom) * rows).round();
            if !(0.0..=rows).contains(&row) || std::mem::replace(&mut taken[row as usize], true) {
                continue;
            }
            frame.render_widget(
                Paragraph::new(Span::styled(
                    format!("{label:>width$}", width = (gutter - 1) as usize),
                    theme.dim(),
                )),
                Rect::new(gutter_area.x, gutter_area.y + row as u16, gutter - 1, 1),
            );
        }
        canvas
    };
    if x_tick_row && x_range.1 > x_range.0 {
        let (ticks, step) = nice_ticks(x_range.0, x_range.1, (canvas_area.width / 10).clamp(3, 8));
        let columns = f64::from(canvas_area.width.max(1) - 1);
        let mut free_from = x_ticks_area.x;
        for value in ticks {
            let label = tick_label(value, step, false);
            let width = label.chars().count() as u16;
            let at = ((value - x_range.0) / (x_range.1 - x_range.0) * columns).round() as u16;
            // Centred under its column, held inside the row, and left out where it would
            // run into the one before it.
            let start = (canvas_area.x + at)
                .saturating_sub(width / 2)
                .max(x_ticks_area.x)
                .min(x_ticks_area.right().saturating_sub(width));
            if start < free_from {
                continue;
            }
            frame.render_widget(
                Paragraph::new(Span::styled(label, theme.dim())),
                Rect::new(start, x_ticks_area.y, width.min(x_ticks_area.width), 1),
            );
            free_from = start + width + 1;
        }
    }
    // Markers are thinned to the columns available, keeping each series' extrema.
    let columns = canvas_area.width as usize * 2;
    let stops = cursor_points(spec, options.x_window);
    let cursor_stop = options.cursor.and_then(|c| stops.get(c).copied());
    let cursor_x = cursor_stop.map(|(s, k)| spec.series[s].points[k].x);
    let canvas = Canvas::default()
        .x_bounds([x_range.0, x_range.1])
        .y_bounds([y_bounds.0 - y_pad, y_bounds.1 + y_pad])
        .marker(if theme.glyphs {
            Marker::Braille
        } else {
            Marker::Dot
        })
        .paint(|ctx| {
            if let Some(x) = cursor_x {
                ctx.draw(&canvas::Line {
                    x1: x,
                    y1: y_bounds.0 - y_pad,
                    x2: x,
                    y2: y_bounds.1 + y_pad,
                    color: theme.dim().fg.unwrap_or(Color::Reset),
                });
            }
            for (i, (s, points)) in series.iter().enumerate() {
                let color = role_color(s.role, theme);
                // The declared interval of each point, as a whisker along x.
                if let Some(band) = &s.uncertainty {
                    if !options.log_y {
                        for (lower, upper) in band.lower.iter().zip(&band.upper) {
                            if lower.x.is_finite() && upper.x.is_finite() && lower.y.is_finite() {
                                ctx.draw(&canvas::Line {
                                    x1: lower.x,
                                    y1: scale(i, lower.y),
                                    x2: upper.x,
                                    y2: scale(i, lower.y),
                                    color,
                                });
                            }
                        }
                    }
                }
                if s.marker == PlotMarker::Bar {
                    // A bar from the axis to the value.
                    for (x, y, _) in points {
                        ctx.draw(&canvas::Line {
                            x1: *x,
                            y1: scale(i, 0.0_f64.max(y_bounds.0)),
                            x2: *x,
                            y2: scale(i, *y),
                            color,
                        });
                    }
                    continue;
                }
                if is_line(s) {
                    for pair in points.windows(2) {
                        ctx.draw(&canvas::Line {
                            x1: pair[0].0,
                            y1: scale(i, pair[0].1),
                            x2: pair[1].0,
                            y2: scale(i, pair[1].1),
                            color,
                        });
                    }
                }
            }
            ctx.layer();
            for (i, (s, points)) in series.iter().enumerate() {
                if is_line(s) {
                    continue;
                }
                let glyph = if s.marker == PlotMarker::Bar {
                    theme.glyph("▀", "^")
                } else {
                    marker_glyph(spec, i, theme)
                };
                let color = role_color(s.role, theme);
                let every = (points.len() / columns.max(1)).max(1);
                let (lo_i, hi_i) = extrema(points);
                for (k, (x, y, _)) in points.iter().enumerate() {
                    if k % every != 0 && k != lo_i && k != hi_i {
                        continue;
                    }
                    ctx.print(
                        *x,
                        scale(i, *y),
                        Span::styled(glyph.to_string(), Style::default().fg(color)),
                    );
                }
            }
            // The point under the cursor, in the accent, over everything else.
            if let Some((s, k)) = cursor_stop {
                let point = spec.series[s].points[k];
                let y = if options.log_y {
                    (point.y > 0.0).then(|| math::log10(point.y))
                } else {
                    Some(point.y)
                };
                if let Some(y) = y {
                    let glyph = if is_line(&spec.series[s]) {
                        theme.glyph("●", "*")
                    } else {
                        marker_glyph(spec, s, theme)
                    };
                    ctx.layer();
                    ctx.print(
                        point.x,
                        scale(s, y),
                        Span::styled(glyph.to_string(), theme.accent()),
                    );
                }
            }
        });
    frame.render_widget(canvas, canvas_area);
    if let Some(lanes_area) = lanes_area {
        render_lanes(frame, lanes_area, spec, theme);
    }
    let thinned: Vec<String> = series
        .iter()
        .filter(|(s, p)| !is_line(s) && p.len() > columns)
        .map(|(s, p)| {
            format!(
                "{} shows 1 of {} markers, extrema kept",
                s.name,
                (p.len() / columns.max(1)).max(1)
            )
        })
        .collect();
    notes.extend(thinned);

    let x_unit = spec.x.unit.as_deref().unwrap_or("");
    let unit_suffix = if x_unit.is_empty() {
        String::new()
    } else {
        format!(" {x_unit}")
    };
    let left = format!("{} {}{}", spec.x.label, fmt_num(x_range.0), unit_suffix);
    let right = format!(
        "{}{}{}",
        fmt_num(x_range.1),
        unit_suffix,
        if options.x_window.is_some() {
            " (window)"
        } else {
            ""
        }
    );
    let y_text = if options.normalize_per_series {
        series
            .iter()
            .enumerate()
            .map(|(i, (s, _))| {
                format!(
                    "{}: {} … {}",
                    s.name,
                    label(per_series[i].0, options.log_y),
                    label(per_series[i].1, options.log_y)
                )
            })
            .collect::<Vec<_>>()
            .join(" · ")
    } else if timeline {
        "one lane per record state".to_string()
    } else {
        format!(
            "{}{} {} … {}{}",
            spec.y.label,
            if options.log_y { " (log)" } else { "" },
            label(y_shared.0, options.log_y),
            label(y_shared.1, options.log_y),
            spec.y
                .unit
                .as_deref()
                .map(|u| format!(" {u}"))
                .unwrap_or_default()
        )
    };
    let note_text = if notes.is_empty() {
        String::new()
    } else {
        format!("  [{}]", notes.join("; "))
    };
    let middle_width =
        (axis_area.width as usize).saturating_sub(left.chars().count() + right.chars().count() + 2);
    let fits = y_text.chars().count() + note_text.chars().count() <= middle_width;
    let middle = if fits || !note_row {
        clip(&format!("{y_text}{note_text}"), middle_width)
    } else {
        clip(&y_text, middle_width)
    };
    let axis = Line::from(vec![
        Span::styled(left, theme.dim()),
        Span::raw(" "),
        Span::styled(middle, theme.dim()),
        Span::raw(" "),
        Span::styled(right, theme.dim()),
    ]);
    frame.render_widget(Paragraph::new(axis), axis_area);
    if note_row && !fits {
        frame.render_widget(
            Paragraph::new(Span::styled(
                clip(note_text.trim_start(), notes_area.width as usize),
                theme.dim(),
            )),
            notes_area,
        );
    }
    Some((canvas_area, x_range))
}

/// The lane labels of a timeline: each series' word on the row its lane is drawn at (the
/// builder puts the `i`-th of `n` series at `y = n - 1 - i`, so the first is the top lane).
fn render_lanes(frame: &mut Frame, area: Rect, spec: &PlotSpec, theme: &Theme) {
    let lanes = spec.series.len();
    if lanes == 0 || area.height == 0 {
        return;
    }
    let height = area.height as usize;
    let mut lines: Vec<Line> = vec![Line::from(""); height];
    for (i, series) in spec.series.iter().enumerate() {
        // The lane's centre, from the top: y = n - 1 - i on bounds (-0.5, n - 0.5).
        let row = (((i as f64) + 0.5) * height as f64 / lanes as f64).floor() as usize;
        let row = row.min(height - 1);
        let text = clip(&series.name, area.width.saturating_sub(1) as usize);
        lines[row] = Line::from(Span::styled(
            text,
            Style::default()
                .fg(role_color(series.role, theme))
                .add_modifier(Modifier::BOLD),
        ));
    }
    frame.render_widget(Paragraph::new(lines), area);
}

fn extrema(points: &[Transformed]) -> (usize, usize) {
    let mut lo = 0;
    let mut hi = 0;
    for (k, p) in points.iter().enumerate() {
        if p.1 < points[lo].1 {
            lo = k;
        }
        if p.1 > points[hi].1 {
            hi = k;
        }
    }
    (lo, hi)
}
