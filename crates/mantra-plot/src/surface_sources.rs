//! The reports that hold a quantity on a complete rectilinear grid, read as
//! [`SurfaceGridSource`]s (issue #361): a surface exploration's tensor grid over two coordinates,
//! a decision report's declared grid of candidates, and (issue #372) the candidates a sampling
//! design's grid comparator kept. Each adapter names the exact quantity and keeps every grid point
//! with its state; none evaluates, interpolates or fills anything.

use crate::surface::{SampleState, SurfaceAxes, SurfaceGridSource, SurfaceSample};
use crate::{Frame, FrameAxis, FrameValue, Scale, SourceRef};
use mantra_design::sampling::{
    DoseSliceState, ExperimentalDesignReport, SamplingGridState, SamplingTimeGrid,
};
use mantra_design::{CandidateStatus, DecisionReport};
use mantra_explore::{ExplorationReport, PointRecord, PointStatus};

/// A source assembled by one of this module's adapters.
#[derive(Debug, Clone, PartialEq)]
pub struct GridSurface {
    pub axes: SurfaceAxes,
    pub samples: Vec<SurfaceSample>,
    pub notes: Vec<String>,
    pub source: Option<SourceRef>,
    /// The figure's title.
    pub title: String,
    /// The frames the samples are repeated over, where the report has them.
    pub frame: Option<FrameAxis>,
}

impl SurfaceGridSource for GridSurface {
    fn axes(&self) -> SurfaceAxes {
        self.axes.clone()
    }
    fn samples(&self) -> Vec<SurfaceSample> {
        self.samples.clone()
    }
    fn notes(&self) -> Vec<String> {
        self.notes.clone()
    }
    fn source(&self) -> Option<SourceRef> {
        self.source.clone()
    }
    fn frame(&self) -> Option<FrameAxis> {
        self.frame.clone()
    }
}

/// A surface exploration's evaluand over its tensor grid of two coordinates: one sample per
/// point at its axis values, a failed evaluation a hole with its reason, and a profile that did
/// not converge or stopped at a bound drawn with its value and its own state named.
pub fn exploration_surface(
    report: &ExplorationReport,
    points: &[PointRecord],
) -> Result<GridSurface, String> {
    if !report.design.starts_with("tensor_grid") {
        return Err(format!(
            "a `{}` design is not a grid: a surface is a tensor grid over two coordinates",
            report.design
        ));
    }
    let [a, b] = report.axes.as_slice() else {
        return Err(format!(
            "a surface is over two coordinates; this exploration scanned {}",
            report.axes.len()
        ));
    };
    let evaluand = report
        .evaluands
        .first()
        .ok_or("the exploration names no evaluand")?;
    let width = points
        .iter()
        .map(|p| p.point_id)
        .max()
        .unwrap_or(0)
        .to_string()
        .len();
    // A frame coordinate's values are the frames, in the report's order (issue #361).
    let frame_id = |k: usize| format!("frame {k}");
    let frame_axis = report.frame_axis.as_ref().map(|f| FrameAxis {
        label: format!("{} ({})", f.coordinate, f.chart),
        unit: None,
        frames: f
            .values
            .iter()
            .enumerate()
            .map(|(k, v)| Frame {
                id: frame_id(k),
                value: FrameValue::Number { value: *v },
                label: None,
            })
            .collect(),
        poster: None,
        domains: Default::default(),
        playback: Default::default(),
    });
    let mut samples = Vec::with_capacity(points.len());
    let mut flagged = [0usize; 3];
    for point in points {
        let (Some(x), Some(y)) = (point.axis_values.first(), point.axis_values.get(1)) else {
            return Err(format!(
                "point {} has {} axis values for 2 axes",
                point.point_id,
                point.axis_values.len()
            ));
        };
        let (state, producer) = match (point.status, point.value) {
            (PointStatus::EvaluationFailed, _) => (
                SampleState::Failed(
                    point
                        .failure
                        .clone()
                        .unwrap_or_else(|| "no reason recorded".into()),
                ),
                Some("evaluation_failed"),
            ),
            (_, None) => (SampleState::Missing, None),
            (PointStatus::Evaluated, Some(v)) => (SampleState::Finite(v), None),
            (PointStatus::ProfileNotConverged, Some(v)) => {
                flagged[0] += 1;
                (SampleState::Finite(v), Some("profile_not_converged"))
            }
            (PointStatus::ProfileAtBound, Some(v)) => {
                flagged[1] += 1;
                (SampleState::Finite(v), Some("profile_at_bound"))
            }
        };
        let producer = match (producer, point.unconverged_blocks.is_empty()) {
            (None, false) => {
                flagged[2] += 1;
                Some("unconverged_blocks")
            }
            (p, _) => p,
        };
        samples.push(SurfaceSample {
            id: format!("{:0width$}", point.point_id),
            x: *x,
            y: *y,
            state,
            producer_state: producer.map(str::to_string),
            frame: match (&frame_axis, point.frame_index) {
                (Some(_), Some(k)) => Some(frame_id(k)),
                (Some(_), None) => {
                    return Err(format!(
                        "point {} names no frame of the exploration's frame axis",
                        point.point_id
                    ))
                }
                (None, _) => None,
            },
        });
    }
    let mut notes = vec![
        format!(
            "{} nuisance coordinates; {}",
            report.nuisance_treatment, report.random_effect_treatment
        ),
        evaluand.description.clone(),
    ];
    for (count, words) in [
        (
            flagged[0],
            "profiles that did not converge, drawn at the value they reached",
        ),
        (
            flagged[1],
            "profiles at a declared bound, drawn at their bounded minimum",
        ),
        (
            flagged[2],
            "points read where a conditional-mode search stopped short",
        ),
    ] {
        if count > 0 {
            notes.push(format!("{count} {words}"));
        }
    }
    let quantity = evaluand.kind.clone();
    Ok(GridSurface {
        axes: SurfaceAxes {
            x: Scale::continuous(format!("{} ({})", a.coordinate, a.chart)),
            y: Scale::continuous(format!("{} ({})", b.coordinate, b.chart)),
            z: Scale::continuous(quantity.replace('_', " ")),
            quantity: quantity.clone(),
            objective: Some(quantity),
        },
        samples,
        notes,
        source: None,
        title: format!(
            "The {} over {} and {}",
            evaluand.kind.replace('_', " "),
            a.coordinate,
            b.coordinate
        ),
        frame: frame_axis,
    })
}

/// One axis of a decision grid, by its decision and slot (`dose` or `dose[1]`).
fn axis_index(report: &DecisionReport, name: &str) -> Result<usize, String> {
    let grid = report.grid.as_ref().ok_or(
        "the decision report declares no grid: run an `enumerate` or `points_per_axis` `scan` request with `declare_grid`",
    )?;
    let (decision, slot) = match name.split_once('[') {
        Some((d, rest)) => (
            d,
            rest.trim_end_matches(']')
                .parse::<usize>()
                .map_err(|_| format!("`{name}` is not `decision` or `decision[slot]`"))?,
        ),
        None => (name, 0),
    };
    grid.axes
        .iter()
        .position(|a| a.decision == decision && a.slot == slot)
        .ok_or_else(|| {
            format!(
                "the grid has no axis `{name}` (it has {})",
                grid.axes
                    .iter()
                    .map(|a| format!("{}[{}]", a.decision, a.slot))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
}

/// A criterion of a decision report over two axes of its declared grid, a third axis the frames
/// where `frame` names one, every other axis held at the value `fixed` names for it: a failed
/// candidate or an unevaluable criterion is a hole with its reason, and an infeasible candidate is
/// drawn with its value and named.
pub fn decision_surface(
    report: &DecisionReport,
    criterion: &str,
    x: &str,
    y: &str,
    frame: Option<&str>,
    fixed: &[(String, f64)],
) -> Result<GridSurface, String> {
    let (ix, iy) = (axis_index(report, x)?, axis_index(report, y)?);
    if ix == iy {
        return Err(format!("`{x}` is named for both axes"));
    }
    let iframe = frame.map(|f| axis_index(report, f)).transpose()?;
    if iframe.is_some_and(|k| k == ix || k == iy) {
        return Err(format!(
            "`{}` is a plotted axis; the frames step another",
            frame.unwrap_or_default()
        ));
    }
    let grid = report.grid.as_ref().expect("checked by axis_index");
    let mut held = vec![None; grid.axes.len()];
    for (name, value) in fixed {
        let k = axis_index(report, name)?;
        if k == ix || k == iy {
            return Err(format!("`{name}` is a plotted axis; it is not held"));
        }
        if Some(k) == iframe {
            return Err(format!("`{name}` is the frame axis; it is not held"));
        }
        let position = grid.axes[k]
            .values
            .iter()
            .position(|v| v == value)
            .ok_or_else(|| {
                format!(
                    "{value} is not a value of `{name}` ({:?})",
                    grid.axes[k].values
                )
            })?;
        held[k] = Some(position);
    }
    for (k, axis) in grid.axes.iter().enumerate() {
        if k != ix && k != iy && Some(k) != iframe && held[k].is_none() {
            return Err(format!(
                "the grid's axis `{}[{}]` is neither plotted, the frames, nor held: hold it at one of {:?}",
                axis.decision, axis.slot, axis.values
            ));
        }
    }
    let declared = report
        .request
        .criteria
        .iter()
        .find(|c| c.id == criterion)
        .ok_or_else(|| {
            format!(
                "the request has no criterion `{criterion}` (it has {})",
                report
                    .request
                    .criteria
                    .iter()
                    .map(|c| c.id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
    let mut samples = Vec::new();
    let mut infeasible = 0;
    for candidate in &report.candidates {
        let at = grid.coordinates(candidate.index);
        if held
            .iter()
            .enumerate()
            .any(|(k, h)| h.is_some_and(|p| at[k] != p))
        {
            continue;
        }
        let result = candidate.criteria.iter().find(|c| c.id == criterion);
        let state = match (candidate.status, result.and_then(|r| r.value)) {
            (CandidateStatus::Failed, _) => SampleState::Failed(
                candidate
                    .failure
                    .clone()
                    .unwrap_or_else(|| "the candidate failed".into()),
            ),
            (_, Some(v)) if v.is_finite() => SampleState::Finite(v),
            (_, _) => match result.and_then(|r| r.not_evaluable.clone()) {
                Some(reason) => SampleState::Failed(reason),
                None => SampleState::Missing,
            },
        };
        let producer =
            (!candidate.feasible && matches!(state, SampleState::Finite(_))).then(|| {
                infeasible += 1;
                "infeasible".to_string()
            });
        samples.push(SurfaceSample {
            id: format!("candidate {}", candidate.index),
            x: grid.axes[ix].values[at[ix]],
            y: grid.axes[iy].values[at[iy]],
            state,
            producer_state: producer,
            frame: iframe.map(|k| format!("frame {}", at[k])),
        });
    }
    let label = |k: usize| {
        let a = &grid.axes[k];
        let name = if report
            .grid
            .as_ref()
            .is_some_and(|g| g.axes.iter().filter(|b| b.decision == a.decision).count() > 1)
        {
            format!("{}[{}]", a.decision, a.slot)
        } else {
            a.decision.clone()
        };
        Scale::continuous(name).with_unit(a.unit.clone())
    };
    let mut notes = vec![format!(
        "criterion `{criterion}` ({}) of the decision request {}",
        serde_json::to_value(declared.role)
            .ok()
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_default(),
        report.request_hash
    )];
    if !fixed.is_empty() {
        notes.push(format!(
            "held: {}",
            fixed
                .iter()
                .map(|(n, v)| format!("{n} = {v}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if infeasible > 0 {
        notes.push(format!(
            "{infeasible} candidates break a hard constraint, drawn at their value"
        ));
    }
    Ok(GridSurface {
        axes: SurfaceAxes {
            x: label(ix),
            y: label(iy),
            z: Scale::continuous(criterion.to_string()),
            quantity: criterion.to_string(),
            objective: None,
        },
        samples,
        notes,
        source: None,
        title: format!(
            "Criterion {criterion} over {} and {}",
            grid.axes[ix].decision, grid.axes[iy].decision
        ),
        frame: iframe.map(|k| {
            let axis = &grid.axes[k];
            FrameAxis {
                label: axis.decision.clone(),
                unit: axis.unit.clone(),
                frames: axis
                    .values
                    .iter()
                    .enumerate()
                    .map(|(n, v)| Frame {
                        id: format!("frame {n}"),
                        value: FrameValue::Number { value: *v },
                        label: None,
                    })
                    .collect(),
                poster: None,
                domains: Default::default(),
                playback: Default::default(),
            }
        }),
    })
}

/// One searched time of a kept sampling grid, by `group:sample`, or by `sample` where no other
/// group has a sample of that id.
fn sampling_axis(grid: &SamplingTimeGrid, name: &str) -> Result<usize, String> {
    let matches: Vec<usize> = (0..grid.axes.len())
        .filter(|&k| {
            let a = &grid.axes[k];
            match name.split_once(':') {
                Some((group, sample)) => a.group == group && a.sample == sample,
                None => a.sample == name,
            }
        })
        .collect();
    let names = || {
        grid.axes
            .iter()
            .map(|a| format!("{}:{}", a.group, a.sample))
            .collect::<Vec<_>>()
            .join(", ")
    };
    match matches.as_slice() {
        [k] => Ok(*k),
        [] => Err(format!(
            "the grid has no searched time `{name}` (it has {})",
            names()
        )),
        _ => Err(format!(
            "`{name}` is a sample of more than one group: name it `group:sample` ({})",
            names()
        )),
    }
}

/// The criterion of a sampling design's grid comparator over two of its searched times (issue
/// #372), every other searched time held at the value `fixed` names for it. A selection out of
/// order is not a design and is drawn as a hole saying so; an infeasible design is a hole with the
/// constraint it breaks, and a design with no value a failed hole with its reason.
pub fn sampling_surface(
    report: &ExperimentalDesignReport,
    x: &str,
    y: &str,
    fixed: &[(String, f64)],
) -> Result<GridSurface, String> {
    let comparison = report
        .search
        .as_ref()
        .and_then(|s| s.grid_comparator.as_ref())
        .ok_or("the design report has no grid comparator: run its search with `comparators.grid_points`")?;
    let grid = comparison.grid.as_ref().ok_or_else(|| {
        comparison.skipped.as_ref().map_or_else(
            || {
                "the grid comparator kept no grid: run the search with `comparators.retain_grid`"
                    .to_string()
            },
            |why| format!("the grid comparator was skipped ({why}), so it kept no grid"),
        )
    })?;
    let (ix, iy) = (sampling_axis(grid, x)?, sampling_axis(grid, y)?);
    if ix == iy {
        return Err(format!("`{x}` is named for both axes"));
    }
    let mut held = vec![None; grid.axes.len()];
    for (name, value) in fixed {
        let k = sampling_axis(grid, name)?;
        if k == ix || k == iy {
            return Err(format!("`{name}` is a plotted axis; it is not held"));
        }
        held[k] = Some(
            grid.axes[k]
                .values
                .iter()
                .position(|v| v == value)
                .ok_or_else(|| {
                    format!(
                        "{value} is not a time of `{name}` ({:?})",
                        grid.axes[k].values
                    )
                })?,
        );
    }
    for (k, axis) in grid.axes.iter().enumerate() {
        if k != ix && k != iy && held[k].is_none() {
            return Err(format!(
                "the grid's searched time `{}:{}` is neither plotted nor held: hold it at one of {:?}",
                axis.group, axis.sample, axis.values
            ));
        }
    }
    let kept: std::collections::BTreeMap<usize, &SamplingGridState> = grid
        .candidates
        .iter()
        .map(|c| (c.index, &c.state))
        .collect();
    let (nx, ny) = (grid.axes[ix].values.len(), grid.axes[iy].values.len());
    let mut samples = Vec::with_capacity(nx * ny);
    let mut unordered = 0;
    for i in 0..nx {
        for j in 0..ny {
            let mut at: Vec<usize> = held.iter().map(|h| h.unwrap_or(0)).collect();
            at[ix] = i;
            at[iy] = j;
            let index = grid
                .axes
                .iter()
                .zip(&at)
                .fold(0, |index, (axis, k)| index * axis.values.len() + k);
            let state = match kept.get(&index) {
                Some(SamplingGridState::Evaluated { value }) if value.is_finite() => {
                    SampleState::Finite(*value)
                }
                Some(SamplingGridState::Evaluated { value }) => {
                    SampleState::Failed(format!("the criterion is {value}"))
                }
                Some(SamplingGridState::Infeasible { reason }) => {
                    SampleState::Excluded(format!("infeasible: {reason}"))
                }
                Some(SamplingGridState::NotEvaluable { reason }) => {
                    SampleState::Failed(reason.clone())
                }
                None => {
                    unordered += 1;
                    SampleState::Excluded(
                        "not a design: the times in one endpoint's sequence must strictly increase"
                            .into(),
                    )
                }
            };
            samples.push(SurfaceSample {
                id: format!("candidate {index}"),
                x: grid.axes[ix].values[i],
                y: grid.axes[iy].values[j],
                state,
                producer_state: None,
                frame: None,
            });
        }
    }
    let label = |k: usize| {
        let a = &grid.axes[k];
        let unique = grid.axes.iter().filter(|b| b.sample == a.sample).count() == 1;
        Scale::continuous(if unique {
            a.sample.clone()
        } else {
            format!("{}:{}", a.group, a.sample)
        })
    };
    let criterion = &report.criterion.name;
    let mut notes = vec![format!(
        "criterion {criterion} ({}) at the grid comparator's {} interior times of the horizon, \
the other searched times held; the design request {}",
        report.criterion.direction, comparison.grid_points, report.request_hash
    )];
    if !fixed.is_empty() {
        notes.push(format!(
            "held: {}",
            fixed
                .iter()
                .map(|(n, v)| format!("{n} = {v}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if unordered > 0 {
        notes.push(format!(
            "{unordered} grid points are selections out of order, not designs"
        ));
    }
    Ok(GridSurface {
        axes: SurfaceAxes {
            x: label(ix),
            y: label(iy),
            z: Scale::continuous(criterion.clone()),
            quantity: criterion.clone(),
            objective: None,
        },
        samples,
        notes,
        source: None,
        title: format!(
            "Criterion {criterion} over {} and {}",
            label(ix).label(),
            label(iy).label()
        ),
        frame: None,
    })
}

/// A kept grid's state at one candidate index, as a surface sample's state: an index the grid does
/// not hold is a selection out of order (`true` beside it).
fn sampling_cell(kept: Option<&SamplingGridState>) -> (SampleState, bool) {
    match kept {
        Some(SamplingGridState::Evaluated { value }) if value.is_finite() => {
            (SampleState::Finite(*value), false)
        }
        Some(SamplingGridState::Evaluated { value }) => (
            SampleState::Failed(format!("the criterion is {value}")),
            false,
        ),
        Some(SamplingGridState::Infeasible { reason }) => (
            SampleState::Excluded(format!("infeasible: {reason}")),
            false,
        ),
        Some(SamplingGridState::NotEvaluable { reason }) => {
            (SampleState::Failed(reason.clone()), false)
        }
        None => (
            SampleState::Excluded(
                "not a design: the times in one endpoint's sequence must strictly increase".into(),
            ),
            true,
        ),
    }
}

/// The criterion of a sampling design's grid comparator over dose and one searched time (issue
/// #429): `comparators.dose_axis` kept the grid at each declared dose, and every other searched
/// time is held at the value `fixed` names for it. A dose whose design kept no grid is a failed
/// row with its reason; a selection out of order, an infeasible design and a design with no value
/// are holes saying so, as on [`sampling_surface`].
pub fn dose_time_surface(
    report: &ExperimentalDesignReport,
    time: &str,
    fixed: &[(String, f64)],
) -> Result<GridSurface, String> {
    let comparison = report
        .search
        .as_ref()
        .and_then(|s| s.grid_comparator.as_ref())
        .ok_or("the design report has no grid comparator: run its search with `comparators.grid_points`")?;
    let doses = comparison.dose_grid.as_ref().ok_or(
        "the grid comparator kept no grid by dose: run the search with `comparators.dose_axis`",
    )?;
    let grid = comparison
        .grid
        .as_ref()
        .ok_or("the grid comparator kept no grid: run the search with `comparators.retain_grid`")?;
    let iy = sampling_axis(grid, time)?;
    let mut held = vec![None; grid.axes.len()];
    for (name, value) in fixed {
        let k = sampling_axis(grid, name)?;
        if k == iy {
            return Err(format!("`{name}` is the plotted time; it is not held"));
        }
        held[k] = Some(
            grid.axes[k]
                .values
                .iter()
                .position(|v| v == value)
                .ok_or_else(|| {
                    format!(
                        "{value} is not a time of `{name}` ({:?})",
                        grid.axes[k].values
                    )
                })?,
        );
    }
    for (k, axis) in grid.axes.iter().enumerate() {
        if k != iy && held[k].is_none() {
            return Err(format!(
                "the grid's searched time `{}:{}` is neither plotted nor held: hold it at one of {:?}",
                axis.group, axis.sample, axis.values
            ));
        }
    }
    let ny = grid.axes[iy].values.len();
    let mut samples = Vec::with_capacity(doses.slices.len() * ny);
    let (mut unordered, mut failed_doses) = (0, 0);
    for slice in &doses.slices {
        let kept: Option<std::collections::BTreeMap<usize, &SamplingGridState>> = match &slice.state
        {
            DoseSliceState::Kept { grid } => Some(
                grid.candidates
                    .iter()
                    .map(|c| (c.index, &c.state))
                    .collect(),
            ),
            DoseSliceState::Failed { .. } => {
                failed_doses += 1;
                None
            }
        };
        for j in 0..ny {
            let mut at: Vec<usize> = held.iter().map(|h| h.unwrap_or(0)).collect();
            at[iy] = j;
            let index = grid
                .axes
                .iter()
                .zip(&at)
                .fold(0, |index, (axis, k)| index * axis.values.len() + k);
            let state = match (&kept, &slice.state) {
                (Some(kept), _) => {
                    let (state, out_of_order) = sampling_cell(kept.get(&index).copied());
                    unordered += usize::from(out_of_order);
                    state
                }
                (None, DoseSliceState::Failed { reason }) => SampleState::Failed(reason.clone()),
                (None, DoseSliceState::Kept { .. }) => unreachable!("a kept slice has its map"),
            };
            samples.push(SurfaceSample {
                id: format!("dose {} candidate {index}", slice.amount),
                x: slice.amount,
                y: grid.axes[iy].values[j],
                state,
                producer_state: None,
                frame: None,
            });
        }
    }
    let a = &grid.axes[iy];
    let time_label = if grid.axes.iter().filter(|b| b.sample == a.sample).count() == 1 {
        a.sample.clone()
    } else {
        format!("{}:{}", a.group, a.sample)
    };
    let criterion = &report.criterion.name;
    let mut notes = vec![format!(
        "criterion {criterion} ({}) at the grid comparator's {} interior times of the horizon, the \
design rerun with every template dose at each amount; the design request {}",
        report.criterion.direction, comparison.grid_points, report.request_hash
    )];
    if !fixed.is_empty() {
        notes.push(format!(
            "held: {}",
            fixed
                .iter()
                .map(|(n, v)| format!("{n} = {v}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if failed_doses > 0 {
        notes.push(format!(
            "{failed_doses} doses have no grid (each hole says why)"
        ));
    }
    if unordered > 0 {
        notes.push(format!(
            "{unordered} grid points are selections out of order, not designs"
        ));
    }
    Ok(GridSurface {
        axes: SurfaceAxes {
            x: Scale::continuous("dose").with_unit(Some(doses.unit.clone())),
            y: Scale::continuous(time_label.clone()),
            z: Scale::continuous(criterion.clone()),
            quantity: criterion.clone(),
            objective: None,
        },
        samples,
        notes,
        source: None,
        title: format!("Criterion {criterion} over dose and {time_label}"),
        frame: None,
    })
}

/// Lifts an exploration's retained differentials onto its own surface (issue #361): `figure` is
/// `exploration_surface`'s figure of the same report, `source` the report's
/// [`exploration_differentials_lifted`](crate::vector_sources::exploration_differentials_lifted).
/// Each arrow sits on its point's vertex, joined by point id (the figure's validation holds it
/// there to the bit, by x, y, height and frame), and climbs the surface by the exploration's own
/// derivative along it. `bias_px` declares a lift off the graph. The surface's notes are not
/// repeated.
pub fn lift_differentials(
    figure: &mut crate::Figure,
    report: &ExplorationReport,
    source: &crate::vector_sources::ReportVectors,
    request: &crate::vectors::VectorRequest,
    bias_px: Option<f64>,
) -> Result<(), String> {
    let surface = figure
        .layers
        .iter()
        .find(|l| l.geom == crate::Geom::Surface)
        .ok_or("differentials are lifted onto a surface; the figure has none")?
        .id
        .clone();
    if figure.x.label() != source.axes.x.label() || figure.y.label() != source.axes.y.label() {
        return Err(format!(
            "the surface's axes ({}, {}) are not the differentials' ({}, {})",
            figure.x.label(),
            figure.y.label(),
            source.axes.x.label(),
            source.axes.y.label()
        ));
    }
    let evaluand = report
        .evaluands
        .first()
        .map_or("surface's quantity", |e| e.kind.as_str());
    let lift = crate::vectors::LiftRequest {
        surface,
        height_derivative: format!(
            "the {evaluand}'s change along each arrow: the point's retained gradient times the arrow's components (the exploration's own derivative, never the mesh's)"
        ),
        bias_px,
    };
    let before = figure.notes.len();
    crate::vectors::add_lifted_vector_layer(figure, source, request, &lift)?;
    let added: Vec<String> = figure.notes.split_off(before);
    for note in added {
        if !figure.notes.contains(&note) {
            figure.notes.push(note);
        }
    }
    let problems = figure.problems(&[]);
    if !problems.is_empty() {
        return Err(problems
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("; "));
    }
    Ok(())
}
