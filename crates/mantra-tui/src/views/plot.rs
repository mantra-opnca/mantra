//! Portable plots: a `mantra.plot-spec/v1alpha1` drawn on a braille canvas, every role with its
//! glyph, a cursor whose exact value is printed, and a note for whatever the terminal could not
//! show (log scale on a non-positive value, markers thinned to the width).

use super::{clip, fmt_num, panel};
use crate::theme::{StateKind, Theme};
use mantra_api::plot::{Marker as PlotMarker, PlotSpec, Series, SeriesRole};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Color;
use ratatui::symbols::Marker;
use ratatui::text::{Line, Span};
use ratatui::widgets::canvas::{self, Canvas};
use ratatui::widgets::Paragraph;
use ratatui::Frame;

#[derive(Debug, Clone, Copy)]
pub struct PlotOptions {
    pub log_y: bool,
    /// Index into the x-sorted points of the first series.
    pub cursor: Option<usize>,
    /// Each series scaled to its own range (a fit trace's objective beside its gradient norm).
    pub normalize_per_series: bool,
    pub focused: bool,
}

fn role_color(role: SeriesRole, theme: &Theme) -> Color {
    let style = match role {
        SeriesRole::Observed | SeriesRole::Iteration | SeriesRole::Eigenvalue => {
            theme.state(StateKind::Neutral)
        }
        SeriesRole::Predicted | SeriesRole::Other => theme.accent(),
        SeriesRole::Censored => theme.state(StateKind::Warn),
        SeriesRole::Excluded | SeriesRole::RejectedIteration => theme.state(StateKind::Fail),
        SeriesRole::Missing => theme.state(StateKind::Running),
        SeriesRole::Dose => theme.state(StateKind::Ok),
        SeriesRole::Reset | SeriesRole::Event | SeriesRole::Aggregate => theme.dim(),
    };
    style.fg.unwrap_or(Color::Reset)
}

fn is_line(role: SeriesRole) -> bool {
    matches!(
        role,
        SeriesRole::Predicted | SeriesRole::Iteration | SeriesRole::Other
    )
}

/// A point after the y transform: x, y and the index into the series' points.
type Transformed = (f64, f64, usize);

/// A series' points after the y transform, x-sorted; with the count that could not be shown.
fn transformed(series: &Series, log_y: bool) -> (Vec<Transformed>, usize) {
    let mut dropped = 0;
    let mut points: Vec<(f64, f64, usize)> = series
        .points
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            if !p.x.is_finite() || !p.y.is_finite() {
                dropped += 1;
                return None;
            }
            if log_y {
                if p.y > 0.0 {
                    Some((p.x, p.y.log10(), i))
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

fn label(value: f64, log_y: bool) -> String {
    if log_y {
        format!("1e{}", fmt_num(value))
    } else {
        fmt_num(value)
    }
}

/// The exact point under the cursor, for the inspector: series name, x, y and label.
pub fn cursor_point(spec: &PlotSpec, cursor: usize) -> Option<(String, f64, f64, Option<String>)> {
    let first = spec.series.first()?;
    let (points, _) = transformed(first, false);
    let (x, y, index) = *points.get(cursor)?;
    Some((first.name.clone(), x, y, first.labels.get(index).cloned()))
}

pub fn cursor_count(spec: &PlotSpec) -> usize {
    spec.series.first().map(|s| s.points.len()).unwrap_or(0)
}

pub fn render(frame: &mut Frame, area: Rect, spec: &PlotSpec, options: PlotOptions, theme: &Theme) {
    let legend: Vec<Span> = spec
        .series
        .iter()
        .flat_map(|s| {
            let glyph = if is_line(s.role) {
                theme.glyph("─", "-")
            } else {
                theme.glyph(s.role.glyph(), s.role.ascii())
            };
            vec![
                Span::styled(
                    format!("{glyph} "),
                    ratatui::style::Style::default().fg(role_color(s.role, theme)),
                ),
                Span::raw(format!("{} ({})  ", s.name, s.points.len())),
            ]
        })
        .collect();
    let context = spec
        .provenance
        .subject
        .as_ref()
        .map(|subject| format!("subject {subject}"));
    let block = panel(&spec.title, context, options.focused, theme);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height < 4 || inner.width < 10 {
        frame.render_widget(
            Paragraph::new(Span::styled("too small for a plot", theme.dim())),
            inner,
        );
        return;
    }
    if spec.series.iter().all(|s| s.points.is_empty()) {
        let text = if spec.notes.is_empty() {
            "no points yet".to_string()
        } else {
            spec.notes.join("; ")
        };
        frame.render_widget(Paragraph::new(Span::styled(text, theme.dim())), inner);
        return;
    }
    let [legend_area, canvas_area, axis_area] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Min(2),
        Constraint::Length(1),
    ])
    .areas(inner);
    frame.render_widget(Paragraph::new(Line::from(legend)), legend_area);

    let mut notes: Vec<String> = spec.notes.clone();
    let series: Vec<(&Series, Vec<Transformed>)> = spec
        .series
        .iter()
        .map(|s| {
            let (points, dropped) = transformed(s, options.log_y);
            if dropped > 0 {
                notes.push(format!("{dropped} {} points not on a log axis", s.name));
            }
            (s, points)
        })
        .collect();
    let x_range =
        range(series.iter().flat_map(|(_, p)| p.iter().map(|q| q.0))).unwrap_or((0.0, 1.0));
    let y_shared =
        range(series.iter().flat_map(|(_, p)| p.iter().map(|q| q.1))).unwrap_or((0.0, 1.0));
    let per_series: Vec<(f64, f64)> = series
        .iter()
        .map(|(_, p)| range(p.iter().map(|q| q.1)).unwrap_or((0.0, 1.0)))
        .collect();
    let y_bounds = if options.normalize_per_series {
        (0.0, 1.0)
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
    // Markers are thinned to the columns available, keeping each series' extrema.
    let columns = canvas_area.width as usize * 2;
    let cursor_x = options
        .cursor
        .and_then(|c| series.first().and_then(|(_, p)| p.get(c)).map(|q| q.0));
    let y_pad = (y_bounds.1 - y_bounds.0) * 0.05;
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
                if is_line(s.role) {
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
                if is_line(s.role) {
                    continue;
                }
                let glyph = if s.marker == PlotMarker::Bar {
                    theme.glyph("▀", "^")
                } else {
                    theme.glyph(s.role.glyph(), s.role.ascii())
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
                        Span::styled(
                            glyph.to_string(),
                            ratatui::style::Style::default().fg(color),
                        ),
                    );
                }
            }
        });
    frame.render_widget(canvas, canvas_area);
    let thinned: Vec<String> = series
        .iter()
        .filter(|(s, p)| !is_line(s.role) && p.len() > columns)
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
    let left = format!(
        "{} {}{}",
        spec.x.label,
        fmt_num(x_range.0),
        if x_unit.is_empty() {
            String::new()
        } else {
            format!(" {x_unit}")
        }
    );
    let right = format!(
        "{}{}",
        fmt_num(x_range.1),
        if x_unit.is_empty() {
            String::new()
        } else {
            format!(" {x_unit}")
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
    } else {
        format!(
            "{} {} … {}{}",
            spec.y.label,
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
    let axis = Line::from(vec![
        Span::styled(left, theme.dim()),
        Span::raw(" "),
        Span::styled(
            clip(&format!("{y_text}{note_text}"), middle_width),
            theme.dim(),
        ),
        Span::raw(" "),
        Span::styled(right, theme.dim()),
    ]);
    frame.render_widget(Paragraph::new(axis), axis_area);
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
