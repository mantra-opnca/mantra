//! Geometry slices (issue #87): the objective along declared directions of parameter space, read
//! from the reports that evaluated it. A surface exploration (`mantra explore`, issue #65) on a
//! tensor grid over one coordinate is a curve (held or profiled, its Wilks threshold where the
//! request asked for a profile confidence set), over two a tiled surface; the profile probes of a
//! geometry report (`mantra geometry`, issue #47) are one panel per weak eigendirection, the
//! profiled objective's change against the declared information's quadratic prediction. Each
//! figure names its evaluand, chart, nuisance and random-effect treatment; a point that failed or
//! whose profile did not converge is drawn apart or counted, never dropped. Nothing is
//! evaluated here.

use crate::contour::{add_contour_view, ContourRequest, Grid, SurfaceView};
use crate::{
    builder, ColorScale, Column, ColumnRole, DataTable, FacetScales, Figure, Geom, GroupLayout,
    Layer, Mapping, PaletteKind, ReferenceLine, Scale, SeriesRole,
};
use mantra_explore::{ExplorationReport, PointRecord, PointStatus, SummaryResult};
use mantra_fit::metric_spectrum::EigenvalueSign;
use mantra_geometry::profile_probes::ProfileProbePointStatus;
use mantra_geometry::GeometryReport;

/// An information kind as its report writes it.
pub(crate) fn kind_word<K: serde::Serialize + std::fmt::Debug>(kind: &K) -> String {
    serde_json::to_value(kind)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| format!("{kind:?}"))
}

fn status_word(status: PointStatus) -> &'static str {
    match status {
        PointStatus::Evaluated => "evaluated",
        PointStatus::ProfileNotConverged => "profile not converged",
        PointStatus::ProfileAtBound => "profile at a bound",
        PointStatus::EvaluationFailed => "evaluation failed",
    }
}

fn role_of(word: &str) -> SeriesRole {
    match word {
        "evaluated" => SeriesRole::Observed,
        "profile not converged" => SeriesRole::Failed,
        "profile at a bound" => SeriesRole::Censored,
        _ => SeriesRole::Other,
    }
}

fn layer(id: &str, name: &str, role: SeriesRole, geom: Geom, table: &str, m: Mapping) -> Layer {
    let mut l = Layer::new(id, name, role, geom);
    l.table = Some(table.into());
    l.mapping = m;
    l
}

/// The evaluand's name and its unit-free label.
fn evaluand(report: &ExplorationReport) -> String {
    report
        .evaluands
        .first()
        .map(|e| e.kind.replace('_', " "))
        .unwrap_or_else(|| "value".into())
}

/// A surface exploration's slice: a curve over one tensor-grid axis, or a tiled surface over two.
/// Any other design (Sobol', Saltelli, Fisher-radial) has no slice and is refused by name, its
/// summaries being the report's to show.
pub fn exploration_slice(
    report: &ExplorationReport,
    points: &[PointRecord],
) -> Result<Figure, String> {
    exploration_surface(
        report,
        points,
        SurfaceView::Tiles,
        &ContourRequest::default(),
    )
}

/// [`exploration_slice`] with a two-coordinate surface drawn as `view` (issue #351): tiles, or
/// a contour view of the tensor grid under `request` (`docs/plotting.md`, "Contour and field
/// views"). A failed point is a vertex without a value, refused unless the request masks its
/// cells; a slice over one coordinate has no contour view.
pub fn exploration_surface(
    report: &ExplorationReport,
    points: &[PointRecord],
    view: SurfaceView,
    request: &ContourRequest,
) -> Result<Figure, String> {
    if view != SurfaceView::Tiles && report.axes.len() != 2 {
        return Err(format!(
            "the `{}` view is of a surface over two coordinates; this exploration scanned {}",
            view.name().replace('_', "-"),
            report.axes.len()
        ));
    }
    if !report.design.starts_with("tensor_grid") {
        return Err(format!(
            "a `{}` design has no slice to draw: a slice is a tensor grid over one or two coordinates",
            report.design
        ));
    }
    if let Some(frame) = &report.frame_axis {
        return Err(format!(
            "the exploration repeats its grid over {} frames of `{}`: a slice holds one, so draw it with `mantra plot surface` (`plot render --frame` draws one frame, `plot frames` each)",
            frame.values.len(),
            frame.coordinate
        ));
    }
    let failed: Vec<&PointRecord> = points
        .iter()
        .filter(|p| p.status == PointStatus::EvaluationFailed || p.value.is_none())
        .collect();
    let what = evaluand(report);
    let mut figure = match report.axes.as_slice() {
        [axis] => {
            let title = match report.nuisance_treatment.as_str() {
                "profiled" => format!("Profile of the {what} along {}", axis.coordinate),
                _ => format!("Slice of the {what} along {}", axis.coordinate),
            };
            let mut figure = Figure::new(
                title,
                Scale::continuous(format!("{} ({})", axis.coordinate, axis.chart)),
                Scale::continuous(what.clone()),
            );
            builder::stamp(&mut figure, "exploration_slice");
            let mut words: Vec<&'static str> = Vec::new();
            let (mut x, mut y, mut state, mut row) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut sorted: Vec<&PointRecord> = points
                .iter()
                .filter(|p| p.value.is_some() && p.status != PointStatus::EvaluationFailed)
                .collect();
            sorted.sort_by(|a, b| a.axis_values[0].total_cmp(&b.axis_values[0]));
            for p in &sorted {
                let word = status_word(p.status);
                if !words.contains(&word) {
                    words.push(word);
                }
                x.push(p.axis_values[0]);
                y.push(p.value.unwrap_or(f64::NAN));
                state.push(Some(word.to_string()));
                row.push(p.point_id as f64);
            }
            figure.tables.push(
                DataTable::new("points")
                    .with(Column::finite("x", x.clone()))
                    .with(Column::finite("y", y.clone()))
                    .with(Column::text("state", ColumnRole::Value, state.clone()))
                    .with(Column::finite("point", row).with_role(ColumnRole::SourceRow)),
            );
            figure.layers.push(layer(
                "line",
                &what,
                SeriesRole::Predicted,
                Geom::Line,
                "points",
                Mapping::xy("x", "y"),
            ));
            for (i, word) in words.iter().enumerate() {
                let table = format!("state{i}");
                let keep: Vec<usize> = (0..state.len())
                    .filter(|r| state[*r].as_deref() == Some(*word))
                    .collect();
                figure.tables.push(
                    DataTable::new(&table)
                        .with(Column::finite("x", keep.iter().map(|r| x[*r])))
                        .with(Column::finite("y", keep.iter().map(|r| y[*r]))),
                );
                figure.layers.push(layer(
                    &format!("p{i}"),
                    word,
                    role_of(word),
                    Geom::Point,
                    &table,
                    Mapping::xy("x", "y"),
                ));
            }
            figure.push_reference(
                "anchor",
                ReferenceLine::Vertical {
                    x: axis.anchor_value,
                },
            );
            for summary in &report.summaries {
                if let SummaryResult::ProfileConfidenceSet {
                    level,
                    threshold,
                    reference_minimum,
                    lower_crossing,
                    upper_crossing,
                    calibration,
                    ..
                } = summary
                {
                    figure.push_reference(
                        format!("{:.0}% profile set", 100.0 * level),
                        ReferenceLine::Horizontal {
                            y: reference_minimum + threshold,
                        },
                    );
                    let crossing = |c: &Option<f64>| {
                        c.map(|v| format!("{v:.4}"))
                            .unwrap_or_else(|| "beyond the grid".into())
                    };
                    figure.notes.push(format!(
                        "{:.0}% profile set ({calibration}): the minimum {reference_minimum:.4} plus {threshold:.4}; crossings {} and {}",
                        100.0 * level,
                        crossing(lower_crossing),
                        crossing(upper_crossing)
                    ));
                }
            }
            figure
        }
        [a, b] => {
            let mut figure = Figure::new(
                format!("The {what} over {} and {}", a.coordinate, b.coordinate),
                Scale::continuous(format!("{} ({})", a.coordinate, a.chart)),
                Scale::continuous(format!("{} ({})", b.coordinate, b.chart)),
            );
            builder::stamp(
                &mut figure,
                &match view {
                    SurfaceView::Tiles => "exploration_surface".to_string(),
                    other => format!("exploration_surface_{}", other.name()),
                },
            );
            let half = |values: &[f64], i: usize| -> (f64, f64) {
                let left = if i > 0 {
                    (values[i] - values[i - 1]) / 2.0
                } else {
                    f64::NAN
                };
                let right = if i + 1 < values.len() {
                    (values[i + 1] - values[i]) / 2.0
                } else {
                    f64::NAN
                };
                let l = if left.is_finite() { left } else { right };
                let r = if right.is_finite() { right } else { left };
                (values[i] - l.abs(), values[i] + r.abs())
            };
            let (mut x0, mut x1, mut y0, mut y1, mut v) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let tiled = matches!(view, SurfaceView::Tiles | SurfaceView::TilesContours);
            for p in points.iter().filter(|p| tiled && p.value.is_some()) {
                let (Some(i), Some(j)) = (p.grid_index.first(), p.grid_index.get(1)) else {
                    continue;
                };
                let (l, r) = half(&a.values, *i);
                let (d, u) = half(&b.values, *j);
                x0.push(l);
                x1.push(r);
                y0.push(d);
                y1.push(u);
                v.push(p.value.unwrap_or(f64::NAN));
            }
            if tiled {
                figure.tables.push(
                    DataTable::new("cells")
                        .with(Column::finite("xmin", x0))
                        .with(Column::finite("xmax", x1))
                        .with(Column::finite("ymin", y0))
                        .with(Column::finite("ymax", y1))
                        .with(Column::finite("value", v)),
                );
                figure.layers.push(layer(
                    "cells",
                    &what,
                    SeriesRole::Distribution,
                    Geom::Rect,
                    "cells",
                    Mapping {
                        xmin: Some("xmin".into()),
                        xmax: Some("xmax".into()),
                        ymin: Some("ymin".into()),
                        ymax: Some("ymax".into()),
                        fill: Some("value".into()),
                        ..Mapping::default()
                    },
                ));
                figure.fill = Some(ColorScale::Continuous {
                    label: what.clone(),
                    unit: None,
                    palette: PaletteKind::Sequential,
                    limits: None,
                    midpoint: None,
                    transform: crate::Transform::Linear,
                    breaks: None,
                    steps: None,
                    out_of_range: None,
                    numbers: None,
                });
            }
            if view != SurfaceView::Tiles {
                // The grid's vertices: each point at its grid index, a failed one without a value.
                let mut vertices = Vec::with_capacity(points.len());
                for p in points {
                    let (Some(&i), Some(&j)) = (p.grid_index.first(), p.grid_index.get(1)) else {
                        return Err(format!(
                            "point {} has no grid index: a contour view reads a tensor grid",
                            p.point_id
                        ));
                    };
                    let (Some(&x), Some(&y)) = (a.values.get(i), b.values.get(j)) else {
                        return Err(format!(
                            "point {}'s grid index ({i}, {j}) is outside the exploration's axes",
                            p.point_id
                        ));
                    };
                    let value = p
                        .value
                        .filter(|_| p.status != PointStatus::EvaluationFailed);
                    vertices.push((x, y, value));
                }
                let grid = Grid::from_vertices(
                    &vertices,
                    figure.x.transform(),
                    figure.y.transform(),
                    request.value_transform,
                    request.missing,
                )
                .map_err(|e| e.to_string())?;
                add_contour_view(&mut figure, &grid, view, request, &what, None)
                    .map_err(|e| e.to_string())?;
            }
            figure.push_reference("anchor", ReferenceLine::Vertical { x: a.anchor_value });
            figure.push_reference("anchor", ReferenceLine::Horizontal { y: b.anchor_value });
            figure
        }
        axes => {
            return Err(format!(
                "a slice is over one or two coordinates; this exploration scanned {}",
                axes.len()
            ))
        }
    };
    let d = &report.denominators;
    figure.notes.push(format!(
        "{} nuisance coordinates; {}",
        report.nuisance_treatment, report.random_effect_treatment
    ));
    if let Some(e) = report.evaluands.first() {
        figure.notes.push(e.description.clone());
    }
    figure.notes.push(format!(
        "{} of {} points evaluated ({} failed, {} profiles not converged, {} at a bound)",
        d.successful, d.requested, d.failed, d.profile_not_converged, d.profile_at_bound
    ));
    if !failed.is_empty() {
        let reasons: Vec<String> = failed
            .iter()
            .take(3)
            .map(|p| {
                format!(
                    "point {}: {}",
                    p.point_id,
                    p.failure.as_deref().unwrap_or("no value")
                )
            })
            .collect();
        figure
            .notes
            .push(format!("not drawn: {}", reasons.join("; ")));
    }
    Ok(figure)
}

/// Declares an equal aspect on a surface built by [`exploration_surface`] (issue #360,
/// `mantra plot slice --aspect equal`): a unit of one axis's chart coordinate drawn as long as a
/// unit of the other's. The report records each axis's chart but no unit, so the two axes must be
/// on one chart, and the figure says that the equality is the request's.
/// Draws an exploration's retained differentials over its own surface (issue #363): `source`'s
/// rows, read from `points` by [`exploration_gradients`](crate::vector_sources::exploration_gradients),
/// joined to the surface's points by point id. Each row's id must name one of `points` and its
/// base be that point's position on the figure's two axes, so an arrow sits on the grid point
/// whose differential it is; the figure's axes must be the source's. The panel reaches half a
/// grid step past the outer points. A note the surface already carries is not repeated.
pub fn overlay_differentials(
    figure: &mut Figure,
    report: &ExplorationReport,
    points: &[PointRecord],
    source: &crate::vector_sources::ReportVectors,
    request: &crate::vectors::VectorRequest,
) -> Result<(), String> {
    if report.axes.len() != 2 {
        return Err(format!(
            "differentials are drawn over a surface of two coordinates; this exploration scanned {}",
            report.axes.len()
        ));
    }
    let names = [&report.axes[0].coordinate, &report.axes[1].coordinate];
    if source.declaration.axes[0] != *names[0] || source.declaration.axes[1] != *names[1] {
        return Err(format!(
            "the differentials are over ({}, {}) and the surface over ({}, {})",
            source.declaration.axes[0], source.declaration.axes[1], names[0], names[1]
        ));
    }
    if figure.x.label() != source.axes.x.label() || figure.y.label() != source.axes.y.label() {
        return Err(format!(
            "the figure's axes ({}, {}) are not the differentials' ({}, {})",
            figure.x.label(),
            figure.y.label(),
            source.axes.x.label(),
            source.axes.y.label()
        ));
    }
    let by_id: std::collections::BTreeMap<usize, &PointRecord> =
        points.iter().map(|p| (p.point_id, p)).collect();
    for row in &source.rows {
        let point = row
            .id
            .parse::<usize>()
            .ok()
            .and_then(|id| by_id.get(&id))
            .ok_or_else(|| format!("the vector `{}` names no point of the surface", row.id))?;
        let at = [point.axis_values.first(), point.axis_values.get(1)];
        let same = |k: usize| at[k].is_some_and(|v| v.to_bits() == row.base[k].to_bits());
        if !(same(0) && same(1)) {
            return Err(format!(
                "the vector `{}` is at ({}, {}), not at its point's position {:?}",
                row.id, row.base[0], row.base[1], point.axis_values
            ));
        }
    }
    // An arrow at the grid's edge points off it as often as on: the panel reaches half a grid
    // step past the outer points, as the tile view's cells do, so an arrow centred on its point
    // keeps room on every side.
    for (scale, values) in [
        (&mut figure.x, &report.axes[0].values),
        (&mut figure.y, &report.axes[1].values),
    ] {
        let n = values.len();
        if n < 2 {
            continue;
        }
        let (lo, hi) = (values[0], values[n - 1]);
        let padded = [lo - (values[1] - lo) / 2.0, hi + (hi - values[n - 2]) / 2.0];
        if let crate::Scale::Continuous { limits, .. } = scale {
            if limits.is_none() || *limits == Some([lo, hi]) {
                *limits = Some(padded);
            }
        }
    }
    let before = figure.notes.len();
    crate::vectors::add_vector_layer(figure, source, request)?;
    let added: Vec<String> = figure.notes.split_off(before);
    for note in added {
        if !figure.notes.contains(&note) {
            figure.notes.push(note);
        }
    }
    Ok(())
}

pub fn declare_equal_aspect(figure: &mut Figure, report: &ExplorationReport) -> Result<(), String> {
    let [a, b] = report.axes.as_slice() else {
        return Err(format!(
            "an equal aspect is of a surface over two coordinates; this exploration scanned {}",
            report.axes.len()
        ));
    };
    if a.chart != b.chart {
        return Err(format!(
            "an equal aspect draws a unit of {} as long as a unit of {}; they are on different charts (`{}` and `{}`)",
            a.coordinate, b.coordinate, a.chart, b.chart
        ));
    }
    figure.aspect = Some(crate::Aspect::Equal);
    let problems = figure.problems(&[]);
    if !problems.is_empty() {
        figure.aspect = None;
        return Err(problems
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("; "));
    }
    figure.notes.push(format!(
        "equal aspect, as requested: a unit of {} and a unit of {} on the `{}` chart are drawn the same length",
        a.coordinate, b.coordinate, a.chart
    ));
    Ok(())
}

/// A geometry report's profile probes: per weak eigendirection a panel (or one panel, the
/// directions in their own colours) of the profiled objective's change from the evaluation point
/// against the chart distance along the unit eigenvector, beside the declared information's
/// quadratic prediction `1/2 t^2 lambda`.
pub fn profile_probe_slices(
    report: &GeometryReport,
    layout: GroupLayout,
) -> Result<Figure, String> {
    probe_slices(&report.profile_probes, &report.information, layout)
}

/// [`profile_probe_slices`] of the probes and the information they were predicted from.
pub fn probe_slices(
    probes: &[mantra_geometry::profile_probes::WeakDirectionProfileProbe],
    information: &mantra_information::InformationMatrix,
    layout: GroupLayout,
) -> Result<Figure, String> {
    if probes.is_empty() {
        return Err(
            "the geometry report holds no profile probes: request them (`profile_probes`) from `mantra geometry`"
                .into(),
        );
    }
    let mut figure = Figure::new(
        "Profile along the weak directions",
        Scale::continuous("distance along the unit eigenvector (chart coordinates)"),
        Scale::continuous("change of the profiled objective"),
    );
    builder::stamp(&mut figure, "profile_probe_slices");
    // A direction is probed under each scaling the request names; each probe is its own panel.
    let name = |p: &mantra_geometry::profile_probes::WeakDirectionProfileProbe| {
        let scaling = match p.scaling {
            mantra_geometry::ProbeScaling::FixedChartRadius => "fixed chart radius",
            mantra_geometry::ProbeScaling::UnitInformationDistance => "unit information distance",
        };
        format!(
            "direction {}, {scaling} (λ = {:.3e})",
            p.direction_index, p.eigenvalue
        )
    };
    let mut shared: Vec<String> = Vec::new();
    let mut levels = Vec::new();
    for (k, probe) in probes.iter().enumerate() {
        let level = name(probe);
        levels.push(level.clone());
        if let Some(error) = &probe.error {
            figure.notes.push(format!("{level}: not run: {error}"));
            continue;
        }
        let mut points: Vec<_> = probe.points.iter().collect();
        points.sort_by(|a, b| a.t.total_cmp(&b.t));
        let (mut t, mut change, mut q, mut state) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut failed = 0usize;
        for p in &points {
            match (p.status, p.change_from_profile_at_zero) {
                (ProfileProbePointStatus::EvaluationFailed, _) | (_, None) => failed += 1,
                (status, Some(c)) => {
                    t.push(p.t);
                    change.push(c);
                    q.push(p.quadratic_prediction);
                    state.push(Some(
                        match status {
                            ProfileProbePointStatus::Evaluated => "evaluated",
                            ProfileProbePointStatus::ProfileNotConverged => "profile not converged",
                            ProfileProbePointStatus::ProfileAtBound => "profile at a bound",
                            ProfileProbePointStatus::EvaluationFailed => "evaluation failed",
                        }
                        .to_string(),
                    ));
                }
            }
        }
        let rows = t.len();
        let table = format!("probe{k}");
        figure.tables.push(
            DataTable::new(&table)
                .with(Column::finite("t", t))
                .with(Column::finite("change", change))
                .with(Column::finite("quadratic", q))
                .with(Column::text("state", ColumnRole::Value, state))
                .with(Column::text(
                    "direction",
                    ColumnRole::Value,
                    vec![Some(level.clone()); rows],
                )),
        );
        let mut profiled = layer(
            &format!("profile{k}"),
            "profiled objective",
            SeriesRole::Observed,
            Geom::Line,
            &table,
            Mapping::xy("t", "change"),
        );
        profiled.in_legend = k == 0;
        let mut marks = layer(
            &format!("marks{k}"),
            "profiled objective",
            SeriesRole::Observed,
            Geom::Point,
            &table,
            Mapping::xy("t", "change"),
        );
        marks.in_legend = false;
        let mut quadratic = layer(
            &format!("quadratic{k}"),
            "quadratic prediction ½ t² λ",
            SeriesRole::Reference,
            Geom::Line,
            &table,
            Mapping::xy("t", "quadratic"),
        );
        quadratic.in_legend = k == 0;
        figure.layers.extend([profiled, marks, quadratic]);
        for common in [&probe.objective, &probe.nuisance_treatment] {
            if !shared.contains(common) {
                shared.push(common.clone());
            }
        }
        let mut facts = vec![level.clone()];
        if let Some(d) = &probe.denominators {
            facts.push(format!(
                "{} of {} evaluated, {} not converged, {} at a bound, {} failed",
                d.evaluated,
                d.requested,
                d.profile_not_converged,
                d.profile_at_bound,
                d.evaluation_failed
            ));
        } else if failed > 0 {
            facts.push(format!("{failed} points failed"));
        }
        if let Some(ratio) = probe.symmetric_mean_over_prediction {
            facts.push(format!("symmetric mean over prediction {ratio:.3}"));
        }
        figure.notes.push(facts.join(": "));
    }
    figure.notes.extend(shared);
    figure.notes.push(format!(
        "quadratic prediction from {} ({}; {})",
        kind_word(&information.kind),
        information.random_effect_treatment,
        information.chart
    ));
    crate::split_by(
        &mut figure,
        "direction",
        "direction",
        levels,
        layout,
        FacetScales::Free,
    )?;
    Ok(figure)
}

/// A geometry report's metric spectrum, the information it is of named on the figure.
pub fn geometry_spectrum(run: &str, report: &GeometryReport) -> Figure {
    let s = &report.spectrum;
    let information = &report.information;
    let operator = format!(
        "{} ({}; {})",
        kind_word(&information.kind),
        information.expectation,
        information.random_effect_treatment
    );
    let mut figure = crate::comparison::information_spectrum(
        &[crate::comparison::SpectrumRun {
            name: run.to_string(),
            operator,
            chart: information.chart.clone(),
            eigenvalues: s.eigenvalues.clone(),
            // The report's own rule: this information has no reference, so each eigenvalue is
            // classed by itself.
            signs: s
                .eigenvalues
                .iter()
                .map(|v| {
                    if *v > s.absolute_eigenvalue_tolerance {
                        EigenvalueSign::Positive
                    } else if *v < -s.absolute_eigenvalue_tolerance {
                        EigenvalueSign::Negative
                    } else {
                        EigenvalueSign::NumericallyZero
                    }
                })
                .collect(),
            numerical_rank: s.numerical_rank,
            rank_tolerance: s.absolute_eigenvalue_tolerance,
            outcome: format!(
                "numerical rank {} of {}",
                s.numerical_rank,
                s.eigenvalues.len()
            ),
        }],
        s.relative_eigenvalue_tolerance,
    );
    builder::stamp(&mut figure, "geometry_spectrum");
    if let Some(c) = s.resolved_condition_number {
        figure.notes.push(format!(
            "condition number over the resolved directions {c:.3e}"
        ));
    }
    figure
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn probe(direction: usize, scaling: &str, failed_at: Option<usize>) -> serde_json::Value {
        let lambda = 4.0;
        let points: Vec<serde_json::Value> = (0..5)
            .map(|i| {
                let t = (i as f64 - 2.0) * 0.1;
                if failed_at == Some(i) {
                    json!({"t": t, "status": "evaluation_failed", "profiled_objective": null,
                           "change_from_profile_at_zero": null, "quadratic_prediction": 0.5 * t * t * lambda,
                           "gradient_max_norm": null, "failure": "mode search failed"})
                } else {
                    json!({"t": t, "status": "evaluated", "profiled_objective": 1.0 + 0.45 * t * t * lambda,
                           "change_from_profile_at_zero": 0.45 * t * t * lambda,
                           "quadratic_prediction": 0.5 * t * t * lambda, "gradient_max_norm": 1e-9, "failure": null})
                }
            })
            .collect();
        json!({"direction_index": direction, "eigenvalue": lambda, "scaling": scaling, "chart_radius": 0.2,
               "capped": false, "unit_direction": [], "status": "ok", "nuisance_treatment": "profiled",
               "objective": "LaplaceContinuous", "anchor_objective": 1.0, "points": points,
               "denominators": null, "symmetric_mean_over_prediction": 0.9, "error": null})
    }

    fn information() -> mantra_information::InformationMatrix {
        serde_json::from_value(json!({
            "kind": "population_laplace_nll_observed_hessian", "parameters": ["a"], "chart": "log",
            "expectation": "none", "random_effect_treatment": "laplace", "observation_model": "normal",
            "censoring_treatment": "none", "missing_treatment": "none", "regularization": 0.0,
            "factorization_status": "ok", "values": [[4.0]]
        }))
        .unwrap()
    }

    #[test]
    fn each_probe_is_a_panel_of_its_profile_beside_its_quadratic_and_a_failed_point_is_counted() {
        let probes: Vec<mantra_geometry::profile_probes::WeakDirectionProfileProbe> = vec![
            serde_json::from_value(probe(3, "fixed_chart_radius", None)).unwrap(),
            serde_json::from_value(probe(3, "unit_information_distance", Some(4))).unwrap(),
        ];
        let figure = probe_slices(&probes, &information(), GroupLayout::Panels).unwrap();
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
        // Two scalings of one direction are two panels, never one.
        assert_eq!(figure.panels().len(), 2);
        let table = figure.table("probe1").unwrap();
        assert_eq!(table.rows(), 4);
        let column = |name: &str| -> Vec<f64> {
            let c = table.column(name).unwrap();
            (0..c.values.len())
                .filter_map(|r| c.values.number_at(r))
                .collect()
        };
        for (t, (change, quadratic)) in column("t")
            .iter()
            .zip(column("change").iter().zip(column("quadratic")))
        {
            assert!((quadratic - 2.0 * t * t).abs() < 1e-12);
            assert!((change - 0.9 * quadratic).abs() < 1e-12);
        }
        assert!(figure
            .notes
            .iter()
            .any(|n| n.contains("unit information distance") && n.contains("1 points failed")));
        let none = probe_slices(&[], &information(), GroupLayout::Panels).unwrap_err();
        assert!(none.contains("no profile probes"), "{none}");
    }
}
