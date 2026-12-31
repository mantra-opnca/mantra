//! The reports that hold vectors, read as [`VectorLayerSource`]s (issue #363): a surface
//! exploration's retained differentials and its Fisher-radial directions, and a geometry
//! report's geodesic initial tangents, weak-direction steps and eigendirections. Each adapter
//! says what its rows are in the report's own terms and keeps every row the report holds; none
//! computes a derivative, and the one that raises a differential does so through
//! [`raise`](crate::vectors::raise) with a metric it names.

use crate::slices::kind_word;
use crate::source::Axes;
use crate::vectors::{raise, VectorDeclaration, VectorLayerSource, VectorRow, VectorState};
use crate::{
    MetricBase, MetricDeclaration, Qualification, Representation, Restriction, Scale, Sense,
    SourceRef, VectorKind,
};
use mantra_explore::{ExplorationReport, PointRecord, PointStatus, ResolvedAxis, SummaryResult};
use mantra_geometry::GeometryReport;
use mantra_information::InformationMatrix;
use mantra_model::{ChartCoordinate, ChartLaw, CoordinateTarget};
use mantra_types::Status;

/// A source assembled by one of this module's adapters.
#[derive(Debug, Clone, PartialEq)]
pub struct ReportVectors {
    pub declaration: VectorDeclaration,
    pub axes: Axes,
    pub rows: Vec<VectorRow>,
    pub notes: Vec<String>,
    pub source: Option<SourceRef>,
    /// The figure's title.
    pub title: String,
    /// The layer's short name in the legend; the declaration's quantity says the rest.
    pub name: String,
}

impl VectorLayerSource for ReportVectors {
    fn declaration(&self) -> VectorDeclaration {
        self.declaration.clone()
    }
    fn axes(&self) -> Axes {
        self.axes.clone()
    }
    fn rows(&self) -> Vec<VectorRow> {
        self.rows.clone()
    }
    fn notes(&self) -> Vec<String> {
        self.notes.clone()
    }
    fn source(&self) -> Option<SourceRef> {
        self.source.clone()
    }
}

/// What each coordinate a report plots is, by declared id (issue #507): `None` where the report
/// was written before it said so.
type Targets = Vec<Option<CoordinateTarget>>;

/// The two plotted coordinates' positions: the ones asked for, by the declared thing each moves, or
/// the only two. `names` are the report's own display names, which name nothing.
fn plotted(
    names: &[String],
    targets: &Targets,
    asked: Option<&[CoordinateTarget; 2]>,
    what: &str,
) -> Result<[usize; 2], String> {
    let listed = || {
        names
            .iter()
            .enumerate()
            .map(|(i, name)| match targets.get(i) {
                Some(Some(target)) => target.to_string(),
                _ => name.clone(),
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    let Some(asked) = asked else {
        return match names {
            [_, _] => Ok([0, 1]),
            _ => Err(format!(
                "{what} has {} coordinates ({}): name the two to plot",
                names.len(),
                listed()
            )),
        };
    };
    if targets.len() != names.len() || targets.iter().all(Option::is_none) {
        return Err(format!(
            "{what} was written before a report recorded which declared parameter or effect each \
             coordinate moves: write the report again to choose its axes"
        ));
    }
    let find = |target: &CoordinateTarget| {
        targets
            .iter()
            .position(|own| own.as_ref().is_some_and(|own| names_it(own, target)))
            .ok_or_else(|| {
                format!(
                    "{what} has no coordinate for {target} (it has {})",
                    listed()
                )
            })
    };
    let at = [find(&asked[0])?, find(&asked[1])?];
    if at[0] == at[1] {
        return Err(format!("{} is named for both axes", asked[0]));
    }
    Ok(at)
}

/// Whether `asked` names the coordinate that moves `own`, by the one rule every reader takes.
fn names_it(own: &CoordinateTarget, asked: &CoordinateTarget) -> bool {
    ChartCoordinate {
        target: own.clone(),
        law: ChartLaw::FactorEntry,
        label: String::new(),
    }
    .is_named_by(asked)
}

/// What a scanned axis moves. An exploration written before its axes said so still lists the
/// natural name of each coordinate, which is the parameter's id; a covariance coordinate has none.
fn axis_target(report: &ExplorationReport, axis: &ResolvedAxis) -> Option<CoordinateTarget> {
    axis.target.clone().or_else(|| {
        // The charts of a covariance, a threshold gap and a class weight are no one parameter's.
        (!["spd_log_cholesky", "log_threshold_gap", "simplex_alr"].contains(&axis.chart.as_str()))
            .then(|| report.natural_parameter_names.get(axis.coordinate_index))
            .flatten()
            .map(CoordinateTarget::parameter)
    })
}

/// What each of a geometry report's coordinates moves.
fn report_targets(report: &GeometryReport) -> Targets {
    report
        .coordinate_targets
        .iter()
        .cloned()
        .map(Some)
        .collect()
}

fn omitted(names: &[String], plotted: [usize; 2]) -> Vec<usize> {
    (0..names.len()).filter(|i| !plotted.contains(i)).collect()
}

/// Ids that sort as the numbers they are.
fn padded(id: usize, largest: usize) -> String {
    let width = largest.to_string().len();
    format!("{id:0width$}")
}

/// How a retained differential is shown.
#[derive(Debug, Clone, PartialEq)]
pub enum DifferentialDisplay<'a> {
    /// The differential's components drawn as an arrow by reading the chart as Euclidean: the
    /// request's own declaration, valid in this chart only and never a gradient.
    IdentityChartEuclidean,
    /// Raised on the plotted slice by the principal block of `information`, an information
    /// matrix evaluated at one point and used unchanged at every row.
    RaisedOnSlice {
        information: &'a InformationMatrix,
        /// `sha256:<hex>` of the report the matrix was read from.
        digest: Option<String>,
        /// Where the matrix was evaluated, in words.
        point: String,
        sense: Sense,
    },
}

/// The differentials a surface exploration retained at its points (`gradient_activity` or
/// `grid_differential`): one row per point, its id the point's id, at its position on the two
/// plotted axes, the differential's components on those axes, and the point's own status. A
/// point that failed, whose gradient failed, or whose profile or conditional modes did not
/// converge keeps its row and its reason.
pub fn exploration_gradients(
    report: &ExplorationReport,
    points: &[PointRecord],
    axes: Option<&[CoordinateTarget; 2]>,
    display: &DifferentialDisplay,
) -> Result<ReportVectors, String> {
    differentials(report, points, axes, display, false)
}

/// An exploration's retained differentials to be lifted onto its own surface (issue #361): the
/// rows of [`exploration_gradients`], each with its point's frame (where the grid repeats over
/// frames, named as `surface_sources::exploration_surface` names them), its height (the point's
/// value, the surface's own) and its height change along the drawn components, `g . (u, v)` for
/// `g` the point's retained gradient on the scanned axes: the exploration's own derivative.
pub fn exploration_differentials_lifted(
    report: &ExplorationReport,
    points: &[PointRecord],
    display: &DifferentialDisplay,
) -> Result<ReportVectors, String> {
    differentials(report, points, None, display, true)
}

fn differentials(
    report: &ExplorationReport,
    points: &[PointRecord],
    axes: Option<&[CoordinateTarget; 2]>,
    display: &DifferentialDisplay,
    lifted: bool,
) -> Result<ReportVectors, String> {
    let Some(gradient) = report.summaries.iter().find_map(|s| match s {
        SummaryResult::GradientActivity(g) => Some(&g.gradient),
        SummaryResult::GridDifferential(g) => Some(&g.gradient),
        _ => None,
    }) else {
        return Err(
            "the exploration retained no differentials: they are kept by its `gradient_activity` or `grid_differential` summary"
                .into(),
        );
    };
    if let Some(frame) = report.frame_axis.as_ref().filter(|_| !lifted) {
        return Err(format!(
            "the exploration repeats its grid over {} frames of `{}`: a plane holds one frame's differentials, so they are drawn on its surface, a frame at a time",
            frame.values.len(),
            frame.coordinate
        ));
    }
    let names: Vec<String> = report.axes.iter().map(|a| a.coordinate.clone()).collect();
    let targets = report
        .axes
        .iter()
        .map(|axis| axis_target(report, axis))
        .collect();
    let at = plotted(&names, &targets, axes, "the exploration")?;
    let (a, b) = (&report.axes[at[0]], &report.axes[at[1]]);
    let chart = if a.chart == b.chart {
        a.chart.clone()
    } else {
        format!(
            "{} ({}), {} ({})",
            a.coordinate, a.chart, b.coordinate, b.chart
        )
    };
    let objective = report.evaluands.first().map(|e| e.kind.clone());
    let largest = points.iter().map(|p| p.point_id).max().unwrap_or(0);
    let mut rows = Vec::with_capacity(points.len());
    let mut raw: Vec<Option<[f64; 2]>> = Vec::with_capacity(points.len());
    for point in points {
        let id = padded(point.point_id, largest);
        let (Some(x), Some(y)) = (point.axis_values.get(at[0]), point.axis_values.get(at[1]))
        else {
            return Err(format!(
                "point {} has {} axis values for {} axes",
                point.point_id,
                point.axis_values.len(),
                names.len()
            ));
        };
        let base = [*x, *y];
        let held = point.axis_gradient.as_ref().map(|g| {
            if g.len() == names.len() {
                Ok([g[at[0]], g[at[1]]])
            } else {
                Err(format!(
                    "point {} has a gradient of {} components for {} axes",
                    point.point_id,
                    g.len(),
                    names.len()
                ))
            }
        });
        let components = held.transpose()?;
        let mut row = match (point.status, components) {
            (PointStatus::EvaluationFailed, _) => VectorRow::without(
                id,
                base,
                VectorState::FailedDerivative(format!(
                    "the point's evaluation failed: {}",
                    point.failure.as_deref().unwrap_or("no reason recorded")
                )),
            ),
            (_, None) => VectorRow::without(
                id,
                base,
                match &point.gradient_failure {
                    Some(reason) => VectorState::FailedDerivative(reason.clone()),
                    None => VectorState::Missing,
                },
            ),
            (status, Some(c)) => {
                let mut row = VectorRow::at(id, base, c);
                // A differential the report holds at a point it does not qualify is kept, and
                // is not an arrow.
                if status == PointStatus::ProfileNotConverged {
                    row.state = VectorState::Unqualified(
                        "the point's nuisance profile did not converge: the envelope theorem does not apply there"
                            .into(),
                    );
                } else if !point.unconverged_blocks.is_empty() {
                    row.state = VectorState::Unqualified(format!(
                        "read where a conditional-mode search stopped short ({})",
                        point.unconverged_blocks.join(", ")
                    ));
                }
                row
            }
        };
        row.magnitude = point.value;
        if lifted {
            row.height = point.value;
            row.frame = point.frame_index.map(|k| format!("frame {k}"));
        }
        // The differential itself, kept to read the height change once the components are drawn.
        raw.push(components);
        // A tensor grid's point keeps its place on the grid, so a stride can thin it.
        if point.grid_index.len() == names.len() {
            row.grid_index = Some([point.grid_index[at[0]], point.grid_index[at[1]]]);
        }
        rows.push(row);
    }
    let mut notes = vec![
        format!(
            "{} nuisance coordinates; {}",
            report.nuisance_treatment, report.random_effect_treatment
        ),
        gradient.clone(),
        format!("design {}", report.design),
    ];
    let others = omitted(&names, at);
    if !others.is_empty() {
        notes.push(format!(
            "each row is at its own values of the scanned coordinates not plotted ({}): the rows do not lie in one plane",
            others
                .iter()
                .map(|&i| names[i].as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let evaluand = objective.clone().unwrap_or_else(|| "value".into());
    let mut declaration = VectorDeclaration {
        kind: VectorKind::Covector,
        sense: Sense::Signed,
        quantity: format!("d({evaluand})"),
        objective,
        chart,
        axes: [a.coordinate.clone(), b.coordinate.clone()],
        omitted_axes: Vec::new(),
        reference_scales: None,
        metric: None,
        restriction: Restriction::Restricted,
        representation: Representation::IdentityChartEuclidean,
        sampled_field: true,
        approximate: None,
        magnitude: Some(format!("the {evaluand} at the point")),
        qualification: Qualification::Qualified,
    };
    let title;
    match display {
        DifferentialDisplay::IdentityChartEuclidean => {
            title = format!("Differentials over {} and {}", a.coordinate, b.coordinate);
            notes.push(
                "the arrows are the differential's components read in this chart as if it were Euclidean (declared by the request): not a gradient, and not invariant under a change of chart"
                    .into(),
            );
        }
        DifferentialDisplay::RaisedOnSlice {
            information,
            digest,
            point,
            sense,
        } => {
            if report.nuisance_treatment == "profiled" {
                return Err(
                    "a profiled complement's slice has its own differential and pullback metric (a Schur complement at each point), which the exploration does not hold: its differentials are not raised by a fixed-complement block"
                        .into(),
                );
            }
            let find = |name: &String| {
                information
                    .parameters
                    .iter()
                    .position(|p| p == name)
                    .ok_or_else(|| {
                        format!(
                            "the information matrix has no coordinate `{name}` (it is over {})",
                            information.parameters.join(", ")
                        )
                    })
            };
            let selected = [find(&a.coordinate)?, find(&b.coordinate)?];
            let n = information.parameters.len();
            let kind = kind_word(&information.kind);
            for row in &mut rows {
                let Some(c) = row.components else { continue };
                // The differential is known on the scanned axes only: the slice's own direction
                // needs no more, since its restriction to the slice is those two components.
                let mut b_full = vec![0.0; n];
                b_full[selected[0]] = c[0];
                b_full[selected[1]] = c[1];
                match raise(
                    &b_full,
                    &information.values,
                    &selected,
                    Restriction::RestrictedThenRaised,
                    *sense,
                ) {
                    Ok(raised) => {
                        row.components = Some([raised.components[0], raised.components[1]]);
                        row.full_norm = Some(raised.norm);
                        if row.state == VectorState::Valid && row.components == Some([0.0, 0.0]) {
                            row.state = VectorState::ExactZero;
                        }
                    }
                    Err(reason) => {
                        row.components = None;
                        row.state = VectorState::FailedMetric(reason);
                    }
                }
            }
            declaration.kind = VectorKind::RaisedDirection;
            declaration.sense = *sense;
            declaration.representation = Representation::Tangent;
            declaration.restriction = Restriction::RestrictedThenRaised;
            declaration.quantity = format!(
                "metric gradient of the {evaluand} under {kind} frozen at {point} ({})",
                sense.name()
            );
            declaration.metric = Some(MetricDeclaration {
                kind: kind.clone(),
                chart: information.chart.clone(),
                expectation: Some(information.expectation.clone()),
                random_effect_treatment: Some(information.random_effect_treatment.clone()),
                regularization: Some(if information.regularization == 0.0 {
                    "none".into()
                } else {
                    format!("information-layer damping {}", information.regularization)
                }),
                base: MetricBase::FrozenAt {
                    point: point.clone(),
                },
                digest: digest.clone(),
            });
            title = format!(
                "Metric {} directions over {} and {}",
                sense.name(),
                a.coordinate,
                b.coordinate
            );
            notes.push(format!(
                "raised on the plotted slice by the {kind} block over ({}, {}), evaluated at {point} and used unchanged at every row: a metric gradient under that frozen operator, not the metric at each row's own point",
                a.coordinate, b.coordinate
            ));
        }
    }
    if lifted {
        for (row, g) in rows.iter_mut().zip(&raw) {
            row.height_change = match (row.components, g) {
                (Some(c), Some(g)) => Some(g[0] * c[0] + g[1] * c[1]),
                _ => None,
            };
        }
    }
    Ok(ReportVectors {
        declaration,
        axes: Axes {
            x: Scale::continuous(format!("{} ({})", a.coordinate, a.chart)),
            y: Scale::continuous(format!("{} ({})", b.coordinate, b.chart)),
        },
        rows,
        notes,
        source: None,
        title,
        name: match display {
            DifferentialDisplay::IdentityChartEuclidean => "differential".into(),
            DifferentialDisplay::RaisedOnSlice { sense, .. } => {
                format!("{} direction", sense.name())
            }
        },
    })
}

/// The unit-Fisher-norm directions of a surface exploration's Fisher-radial audit, each a tangent
/// at the anchor in the audit's own metric.
pub fn radial_directions(
    report: &ExplorationReport,
    axes: Option<&[CoordinateTarget; 2]>,
) -> Result<ReportVectors, String> {
    let Some(audit) = report.summaries.iter().find_map(|s| match s {
        SummaryResult::FisherRadialAudit(a) => Some(a),
        _ => None,
    }) else {
        return Err(
            "the exploration holds no Fisher-radial audit: its directions are that summary's"
                .into(),
        );
    };
    let names = &audit.coordinates;
    let targets = names
        .iter()
        .map(|name| {
            let axis = report.axes.iter().find(|axis| &axis.coordinate == name)?;
            axis_target(report, axis)
        })
        .collect();
    let at = plotted(names, &targets, axes, "the Fisher-radial audit")?;
    let others = omitted(names, at);
    let anchor = |name: &String| {
        report
            .axes
            .iter()
            .find(|a| &a.coordinate == name)
            .ok_or_else(|| format!("the audit's coordinate `{name}` is not a scanned axis"))
    };
    let (a, b) = (anchor(&names[at[0]])?, anchor(&names[at[1]])?);
    let mut rows = Vec::new();
    for direction in &audit.directions {
        if direction.vector.len() != names.len() {
            return Err(format!(
                "the direction `{}` has {} components for {} coordinates",
                direction.label,
                direction.vector.len(),
                names.len()
            ));
        }
        let mut row = VectorRow::at(
            direction.label.clone(),
            [a.anchor_value, b.anchor_value],
            [direction.vector[at[0]], direction.vector[at[1]]],
        );
        row.omitted = others.iter().map(|&i| direction.vector[i]).collect();
        row.full_norm = Some(1.0);
        rows.push(row);
    }
    let chart = if a.chart == b.chart {
        a.chart.clone()
    } else {
        format!(
            "{} ({}), {} ({})",
            a.coordinate, a.chart, b.coordinate, b.chart
        )
    };
    Ok(ReportVectors {
        declaration: VectorDeclaration {
            kind: VectorKind::PointTangent,
            sense: Sense::Signed,
            quantity: "Fisher-radial audit direction (unit norm in the audit's metric)".into(),
            objective: Some(audit.evaluand.clone()),
            chart,
            axes: [a.coordinate.clone(), b.coordinate.clone()],
            omitted_axes: others.iter().map(|&i| names[i].clone()).collect(),
            reference_scales: None,
            metric: Some(MetricDeclaration {
                kind: audit.metric.clone(),
                chart: a.chart.clone(),
                expectation: None,
                random_effect_treatment: Some(report.random_effect_treatment.clone()),
                regularization: None,
                base: MetricBase::PerPoint,
                digest: None,
            }),
            restriction: if others.is_empty() {
                Restriction::FullChart
            } else {
                Restriction::ProjectedAmbient
            },
            representation: Representation::Tangent,
            sampled_field: false,
            approximate: None,
            magnitude: None,
            qualification: Qualification::Qualified,
        },
        axes: Axes {
            x: Scale::continuous(format!("{} ({})", a.coordinate, a.chart)),
            y: Scale::continuous(format!("{} ({})", b.coordinate, b.chart)),
        },
        rows,
        notes: vec![
            format!("metric: {}", audit.metric),
            format!(
                "{} nuisance coordinates; {}",
                report.nuisance_treatment, report.random_effect_treatment
            ),
        ],
        source: None,
        title: format!(
            "Fisher-radial directions at the anchor over {} and {}",
            a.coordinate, b.coordinate
        ),
        name: "radial direction".into(),
    })
}

/// The chart's coordinate names and the report's evaluation point on them.
fn chart_point(report: &GeometryReport) -> (Vec<String>, Vec<f64>) {
    (
        report
            .evaluation_coordinates
            .iter()
            .map(|c| c.parameter.clone())
            .collect(),
        report
            .evaluation_coordinates
            .iter()
            .map(|c| c.value)
            .collect(),
    )
}

/// The declared information of a geometry report as a metric declaration.
fn metric_of(report: &GeometryReport) -> MetricDeclaration {
    let info = &report.information;
    let regularization = match &report.metric_field_provenance {
        Some(p) => match p.regularization {
            mantra_geometry::curvature::MetricRegularization::None => "none".into(),
            mantra_geometry::curvature::MetricRegularization::Ridge { lambda } => {
                format!("ridge {lambda}")
            }
        },
        None if info.regularization == 0.0 => "none".into(),
        None => format!("information-layer damping {}", info.regularization),
    };
    MetricDeclaration {
        kind: kind_word(&info.kind),
        chart: info.chart.clone(),
        expectation: Some(info.expectation.clone()),
        random_effect_treatment: Some(info.random_effect_treatment.clone()),
        regularization: Some(regularization),
        base: MetricBase::PerPoint,
        digest: None,
    }
}

fn geometry_axes(report: &GeometryReport, names: &[String], at: [usize; 2]) -> Axes {
    let chart = &report.information.chart;
    Axes {
        x: Scale::continuous(format!("{} ({chart})", names[at[0]])),
        y: Scale::continuous(format!("{} ({chart})", names[at[1]])),
    }
}

fn sign_word(sign: i8) -> &'static str {
    if sign < 0 {
        "-"
    } else {
        "+"
    }
}

/// Which of a geodesic branch's two tangents is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TangentScale {
    /// `initial_tangent`: the signed, metric-normalized tangent in chart coordinates.
    Chart,
    /// `natural_scale_tangent`: its image on the natural parameter scale, which the report forms
    /// by a central difference: an approximation, labelled as one, with its own unavailable state.
    NaturalApproximate,
}

/// The initial tangents of a geometry report's geodesic probes: a signed tangent of unit metric
/// norm at the report's point for each branch, shown on two of the chart's coordinates. What
/// became of the path integrated from it is noted beside it and takes nothing from the tangent.
pub fn geodesic_tangents(
    report: &GeometryReport,
    axes: Option<&[CoordinateTarget; 2]>,
    scale: TangentScale,
) -> Result<ReportVectors, String> {
    let Some(probes) = &report.geodesic_probes else {
        return Err("the geometry report holds no geodesic probes: request them with the report's curvature options".into());
    };
    let (chart_names, _) = chart_point(report);
    let mut notes = Vec::new();
    let mut rows = Vec::new();
    let natural = scale == TangentScale::NaturalApproximate;
    // The natural scale's names are the branches' own.
    let names: Vec<String> = if natural {
        let named = probes
            .probes
            .iter()
            .flat_map(|p| &p.branches)
            .find(|b| !b.initial_natural_values.is_empty())
            .map(|b| {
                b.initial_natural_values
                    .iter()
                    .map(|v| v.parameter.clone())
                    .collect::<Vec<_>>()
            });
        match named {
            Some(names) => names,
            None => {
                return Err(
                    "the geometry report records no natural-scale base point for its geodesic branches (written from this version on): the natural-scale tangent has nowhere to be drawn"
                        .into(),
                )
            }
        }
    } else {
        chart_names.clone()
    };
    let what = if natural {
        "the natural parameter scale"
    } else {
        "the report's chart"
    };
    // The natural values are listed in the chart's own order, one for each coordinate.
    let at = plotted(&names, &report_targets(report), axes, what)?;
    let others = omitted(&names, at);
    for probe in &probes.probes {
        for branch in &probe.branches {
            let id = format!(
                "direction {}{}",
                probe.direction_index,
                sign_word(branch.sign)
            );
            let (base, tangent): (Vec<f64>, Option<Vec<f64>>) = if natural {
                let base: Vec<f64> = branch
                    .initial_natural_values
                    .iter()
                    .map(|v| v.value)
                    .collect();
                let tangent: Vec<f64> = branch
                    .natural_scale_tangent
                    .iter()
                    .map(|v| v.value)
                    .collect();
                (base, (tangent.len() == names.len()).then_some(tangent))
            } else {
                (
                    branch.initial_coordinates.clone(),
                    Some(branch.initial_tangent.clone()),
                )
            };
            if base.len() != names.len() {
                return Err(format!(
                    "the branch `{id}` has a base point of {} coordinates for {}",
                    base.len(),
                    names.len()
                ));
            }
            let point = [base[at[0]], base[at[1]]];
            let mut row = match tangent {
                Some(t) if t.len() == names.len() => {
                    let mut row = VectorRow::at(id.clone(), point, [t[at[0]], t[at[1]]]);
                    row.omitted = others.iter().map(|&i| t[i]).collect();
                    row
                }
                _ => VectorRow::without(
                    id.clone(),
                    point,
                    match &branch.natural_scale_tangent_failure {
                        Some(reason) => VectorState::FailedDerivative(reason.clone()),
                        None => VectorState::Missing,
                    },
                ),
            };
            if !natural && row.components.is_some() {
                row.full_norm = Some(1.0);
            }
            row.magnitude = Some(probe.eigenvalue);
            rows.push(row);
            if branch.status != Status::Ok || branch.termination.reason != "completed" {
                notes.push(format!(
                    "`{id}`: the path integrated from this tangent ended as `{}`{}; the tangent at the point is the report's own and is drawn",
                    branch.termination.reason,
                    branch
                        .termination
                        .message
                        .as_deref()
                        .map(|m| format!(" ({m})"))
                        .unwrap_or_default()
                ));
            }
        }
    }
    let info = &report.information;
    let mut metric = metric_of(report);
    if natural {
        metric.chart = format!("{} (the tangent's norm is taken there)", metric.chart);
    }
    Ok(ReportVectors {
        declaration: VectorDeclaration {
            kind: VectorKind::PointTangent,
            sense: Sense::Signed,
            quantity: if natural {
                "geodesic initial tangent on the natural scale (approximate)".into()
            } else {
                "geodesic initial tangent (unit norm in the declared information)".into()
            },
            objective: report.provenance.objective.clone(),
            chart: if natural {
                "natural".into()
            } else {
                info.chart.clone()
            },
            axes: [names[at[0]].clone(), names[at[1]].clone()],
            omitted_axes: others.iter().map(|&i| names[i].clone()).collect(),
            reference_scales: None,
            metric: Some(metric),
            restriction: if others.is_empty() {
                Restriction::FullChart
            } else {
                Restriction::ProjectedAmbient
            },
            representation: Representation::Tangent,
            sampled_field: false,
            approximate: natural.then(|| {
                "the chart tangent carried to the natural scale by a central difference of the chart map, eps = 1e-6: not an exact pushforward"
                    .to_string()
            }),
            magnitude: Some(format!(
                "eigenvalue of the {} along the probe's direction",
                kind_word(&info.kind)
            )),
            qualification: Qualification::Qualified,
        },
        axes: if natural {
            Axes {
                x: Scale::continuous(names[at[0]].clone()),
                y: Scale::continuous(names[at[1]].clone()),
            }
        } else {
            geometry_axes(report, &names, at)
        },
        rows,
        notes: {
            let mut all = vec![format!(
                "{}; {}; {} of {} branches' paths completed",
                info.expectation,
                info.random_effect_treatment,
                probes.completed_branches,
                probes.attempted_branches
            )];
            all.extend(notes);
            all
        },
        source: None,
        title: format!(
            "Geodesic initial tangents over {} and {}",
            names[at[0]], names[at[1]]
        ),
        name: if natural { "natural tangent (approx.)".into() } else { "initial tangent".into() },
    })
}

/// The finite steps of a geometry report's weak-direction probes: each branch's `chart_delta`
/// from the report's point, a displacement and never a tangent.
pub fn weak_direction_displacements(
    report: &GeometryReport,
    axes: Option<&[CoordinateTarget; 2]>,
) -> Result<ReportVectors, String> {
    if report.weak_direction_probes.is_empty() {
        return Err("the geometry report holds no weak-direction probes".into());
    }
    let (names, point) = chart_point(report);
    let at = plotted(&names, &report_targets(report), axes, "the report's chart")?;
    let others = omitted(&names, at);
    let mut rows = Vec::new();
    let mut notes = Vec::new();
    for probe in &report.weak_direction_probes {
        for branch in &probe.branches {
            let id = format!(
                "direction {} {}{}",
                probe.direction_index,
                kind_word(&probe.scaling),
                sign_word(branch.sign)
            );
            if branch.chart_delta.len() != names.len() {
                return Err(format!(
                    "the step `{id}` has {} components for {} coordinates",
                    branch.chart_delta.len(),
                    names.len()
                ));
            }
            let mut row = VectorRow::at(
                id.clone(),
                [point[at[0]], point[at[1]]],
                [branch.chart_delta[at[0]], branch.chart_delta[at[1]]],
            );
            row.omitted = others.iter().map(|&i| branch.chart_delta[i]).collect();
            row.full_norm = Some(probe.achieved_information_distance);
            row.magnitude = branch.objective_change;
            rows.push(row);
            if let Some(error) = &branch.error {
                notes.push(format!(
                    "`{id}`: the evaluation at the step's end failed ({error}); the step itself is the report's and is drawn"
                ));
            }
        }
    }
    let info = &report.information;
    Ok(ReportVectors {
        declaration: VectorDeclaration {
            kind: VectorKind::Displacement,
            sense: Sense::Signed,
            quantity: "weak-direction probe step (a finite displacement in the chart)".into(),
            objective: report.provenance.objective.clone(),
            chart: info.chart.clone(),
            axes: [names[at[0]].clone(), names[at[1]].clone()],
            omitted_axes: others.iter().map(|&i| names[i].clone()).collect(),
            reference_scales: None,
            metric: Some(metric_of(report)),
            restriction: if others.is_empty() {
                Restriction::FullChart
            } else {
                Restriction::ProjectedAmbient
            },
            representation: Representation::Tangent,
            sampled_field: false,
            approximate: None,
            magnitude: Some("the objective's change at the step's end".into()),
            qualification: Qualification::Qualified,
        },
        axes: geometry_axes(report, &names, at),
        rows,
        notes: {
            let mut all = vec![format!(
                "each step's full norm is the information distance it achieved; {}; {}",
                info.expectation, info.random_effect_treatment
            )];
            all.extend(notes);
            all
        },
        source: None,
        title: format!(
            "Weak-direction probe steps over {} and {}",
            names[at[0]], names[at[1]]
        ),
        name: "probe step".into(),
    })
}

/// The eigendirections of a geometry report's declared information at its point, as axes: an
/// eigenvector has no sign, so each is a headless line. A direction whose eigenvalue is tied with
/// another's within the report's own eigenvalue tolerances spans a subspace with it, in which no
/// single axis is determined: its row is kept and not qualified.
pub fn eigenaxes(
    report: &GeometryReport,
    axes: Option<&[CoordinateTarget; 2]>,
) -> Result<ReportVectors, String> {
    let (names, point) = chart_point(report);
    let at = plotted(&names, &report_targets(report), axes, "the report's chart")?;
    let others = omitted(&names, at);
    let spectrum = &report.spectrum;
    let largest = spectrum
        .eigenvalues
        .iter()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    let tolerance = spectrum
        .absolute_eigenvalue_tolerance
        .max(spectrum.relative_eigenvalue_tolerance * largest);
    let mut rows = Vec::new();
    for direction in &spectrum.directions {
        let component = |name: &String| {
            direction
                .loadings
                .iter()
                .find(|l| &l.parameter == name)
                .map(|l| l.loading)
                .ok_or_else(|| format!("direction {} has no loading on `{name}`", direction.index))
        };
        let all: Vec<f64> = names.iter().map(component).collect::<Result<_, _>>()?;
        let mut row = VectorRow::at(
            format!("direction {}", direction.index),
            [point[at[0]], point[at[1]]],
            [all[at[0]], all[at[1]]],
        );
        row.omitted = others.iter().map(|&i| all[i]).collect();
        row.full_norm = Some(all.iter().map(|v| v * v).sum::<f64>().sqrt());
        row.magnitude = Some(direction.eigenvalue);
        if let Some(other) = spectrum.directions.iter().find(|o| {
            o.index != direction.index && (o.eigenvalue - direction.eigenvalue).abs() <= tolerance
        }) {
            row.state = VectorState::Unqualified(format!(
                "its eigenvalue {} is within the report's tolerance {tolerance:.3e} of direction {}'s ({}): the two span a subspace in which no single axis is determined",
                direction.eigenvalue, other.index, other.eigenvalue
            ));
        }
        rows.push(row);
    }
    let info = &report.information;
    let kind = kind_word(&info.kind);
    Ok(ReportVectors {
        declaration: VectorDeclaration {
            kind: VectorKind::Eigenaxis,
            sense: Sense::Unsigned,
            quantity: format!("eigendirection of the {kind}"),
            objective: report.provenance.objective.clone(),
            chart: info.chart.clone(),
            axes: [names[at[0]].clone(), names[at[1]].clone()],
            omitted_axes: others.iter().map(|&i| names[i].clone()).collect(),
            reference_scales: None,
            metric: Some(metric_of(report)),
            restriction: if others.is_empty() {
                Restriction::FullChart
            } else {
                Restriction::ProjectedAmbient
            },
            representation: Representation::Tangent,
            sampled_field: false,
            approximate: None,
            magnitude: Some(format!("eigenvalue of the {kind}")),
            qualification: Qualification::Qualified,
        },
        axes: geometry_axes(report, &names, at),
        rows,
        notes: vec![
            format!(
                "eigenvectors of the {kind} in the {} chart's coordinates, each of unit Euclidean length there; the sign of an eigenvector is arbitrary, so each is drawn as an axis",
                info.chart
            ),
            format!(
                "tie rule: two eigenvalues within max({:.3e}, {:.0e} x the largest) = {tolerance:.3e} of each other (the report's eigenvalue tolerances)",
                spectrum.absolute_eigenvalue_tolerance, spectrum.relative_eigenvalue_tolerance
            ),
            format!("{}; {}", info.expectation, info.random_effect_treatment),
        ],
        source: None,
        title: format!("Eigendirections over {} and {}", names[at[0]], names[at[1]]),
        name: "eigenaxis".into(),
    })
}
