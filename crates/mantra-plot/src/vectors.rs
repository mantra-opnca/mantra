//! Vector layers (issue #363; `docs/plotting.md`, "Vector layers"): typed vector rows drawn as
//! arrows that claim no more than the rows are.
//!
//! A [`VectorLayerSource`] offers rows over two plotted coordinates with what they are (a
//! covector, a raised direction, a point tangent, a displacement, an eigenaxis, a supplied
//! vector), the chart and metric they are stated in, and each row's state. [`add_vector_layer`]
//! writes every row to one table, draws the valid rows a declared selection keeps, and gives each
//! other state a layer of its own at the rows' base points. Nothing here differentiates a plotted
//! value, chooses a metric or fills a failed row: [`raise`] is the one place a metric is applied,
//! by an adapter that names it, and a metric it cannot factor is a failed row, never a ridge.

use crate::source::Axes;
use crate::{
    builder, bytes_digest, ArrowGeometry, Column, ColumnRole, DataTable, Figure, Geom, GraphLift,
    Layer, MagnitudeDeclaration, Mapping, MetricDeclaration, Qualification, Representation,
    Restriction, Sense, SeriesRole, SourceRef, StatRecord, VectorAnchor, VectorDisplay, VectorHead,
    VectorKind, VectorLength, VectorSemantics,
};
use std::collections::BTreeMap;

/// What one row is, apart from how any rendering shows it.
#[derive(Debug, Clone, PartialEq)]
pub enum VectorState {
    /// Components the source qualifies.
    Valid,
    /// Both plotted components exactly zero: a fact, drawn as a mark, never as a tiny arrow.
    ExactZero,
    /// The source holds no vector for the row and gives no reason.
    Missing,
    FailedDerivative(String),
    FailedMetric(String),
    Unsupported(String),
    /// The source holds components it does not qualify (a gradient at a point that did not
    /// converge): kept in the table, not drawn as an arrow.
    Unqualified(String),
    Excluded(String),
    OutOfBounds(String),
    MaskedBySource(String),
}

impl VectorState {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Valid => "valid",
            Self::ExactZero => "exact_zero",
            Self::Missing => "missing",
            Self::FailedDerivative(_) => "failed_derivative",
            Self::FailedMetric(_) => "failed_metric",
            Self::Unsupported(_) => "unsupported",
            Self::Unqualified(_) => "unqualified",
            Self::Excluded(_) => "excluded",
            Self::OutOfBounds(_) => "out_of_bounds",
            Self::MaskedBySource(_) => "masked_by_source",
        }
    }

    pub fn reason(&self) -> Option<&str> {
        match self {
            Self::Valid | Self::ExactZero | Self::Missing => None,
            Self::FailedDerivative(r)
            | Self::FailedMetric(r)
            | Self::Unsupported(r)
            | Self::Unqualified(r)
            | Self::Excluded(r)
            | Self::OutOfBounds(r)
            | Self::MaskedBySource(r) => Some(r),
        }
    }

    /// The legend's words for the rows in this state, and the role they are drawn in.
    fn words(&self) -> (&'static str, SeriesRole) {
        match self {
            Self::Valid => ("valid", SeriesRole::Estimate),
            Self::ExactZero => ("exactly zero", SeriesRole::Other),
            Self::Missing => ("no vector", SeriesRole::Missing),
            Self::FailedDerivative(_) => ("derivative failed", SeriesRole::Failed),
            Self::FailedMetric(_) => ("metric failed", SeriesRole::Failed),
            Self::Unsupported(_) => ("not supported", SeriesRole::Other),
            Self::Unqualified(_) => ("not qualified", SeriesRole::Other),
            // Not the `excluded` role: the theme draws it as it draws `failed`, and the two states
            // are told apart here.
            Self::Excluded(_) => ("excluded", SeriesRole::Other),
            Self::OutOfBounds(_) => ("out of bounds", SeriesRole::Other),
            Self::MaskedBySource(_) => ("masked by the source", SeriesRole::Other),
        }
    }
}

/// Every state's name, in the order tables and notes list them.
const STATES: [&str; 10] = [
    "valid",
    "exact_zero",
    "missing",
    "failed_derivative",
    "failed_metric",
    "unsupported",
    "unqualified",
    "excluded",
    "out_of_bounds",
    "masked_by_source",
];

/// One vector at one base point of the plotted chart.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorRow {
    /// Stable in the source: what selection, joins and a rendering's outcomes are keyed by.
    pub id: String,
    /// The base point on the plotted axes.
    pub base: [f64; 2],
    /// The signed components on the plotted axes; a displacement's are its step.
    pub components: Option<[f64; 2]>,
    /// The components on the declaration's omitted axes, in their order, where the vector has any.
    pub omitted: Vec<f64>,
    /// The norm of the whole vector, in the declared metric or reference scales.
    pub full_norm: Option<f64>,
    /// A scalar the source owns for the row, as the declaration's magnitude definition says.
    pub magnitude: Option<f64>,
    /// The row's index on a regular grid, where the source has one.
    pub grid_index: Option<[usize; 2]>,
    pub state: VectorState,
    /// The frame the row belongs to, where its source repeats over frames (issue #361).
    pub frame: Option<String>,
    /// The surface's height at the row's base, where the row is lifted onto a surface.
    pub height: Option<f64>,
    /// The height's change along the drawn components, from the source's own derivative.
    pub height_change: Option<f64>,
}

impl VectorRow {
    /// A valid row, or an exact zero where both components are.
    pub fn at(id: impl Into<String>, base: [f64; 2], components: [f64; 2]) -> Self {
        Self {
            id: id.into(),
            base,
            components: Some(components),
            omitted: Vec::new(),
            full_norm: None,
            magnitude: None,
            grid_index: None,
            frame: None,
            height: None,
            height_change: None,
            state: if components == [0.0, 0.0] {
                VectorState::ExactZero
            } else {
                VectorState::Valid
            },
        }
    }

    /// A row with no vector, in `state`.
    pub fn without(id: impl Into<String>, base: [f64; 2], state: VectorState) -> Self {
        Self {
            id: id.into(),
            base,
            components: None,
            omitted: Vec::new(),
            full_norm: None,
            magnitude: None,
            grid_index: None,
            frame: None,
            height: None,
            height_change: None,
            state,
        }
    }
}

/// What a source's rows are: everything of a [`VectorSemantics`] but how it is drawn.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorDeclaration {
    pub kind: VectorKind,
    pub sense: Sense,
    pub quantity: String,
    pub objective: Option<String>,
    pub chart: String,
    pub axes: [String; 2],
    pub omitted_axes: Vec<String>,
    pub reference_scales: Option<[f64; 2]>,
    pub metric: Option<MetricDeclaration>,
    pub restriction: Restriction,
    pub representation: Representation,
    pub sampled_field: bool,
    pub approximate: Option<String>,
    /// What each row's `magnitude` is, where rows carry one.
    pub magnitude: Option<String>,
    pub qualification: Qualification,
}

/// A result that offers typed vector rows over two plotted coordinates.
pub trait VectorLayerSource {
    fn declaration(&self) -> VectorDeclaration;
    fn axes(&self) -> Axes;
    fn rows(&self) -> Vec<VectorRow>;
    fn notes(&self) -> Vec<String> {
        Vec::new()
    }
    fn source(&self) -> Option<SourceRef> {
        None
    }
}

/// Which rows are drawn. A choice of display density over the rows the source supplied, by their
/// ids alone: it never reads a component, a state or a magnitude, so the anchors it keeps do not
/// move when a neighbour's value or a mask changes.
#[derive(Debug, Clone, PartialEq)]
pub enum Selection {
    All,
    /// These rows; an id the source does not supply is refused.
    Ids(Vec<String>),
    /// Rows whose grid index is `offset` plus a multiple of `stride` on each axis.
    GridStride {
        stride: [usize; 2],
        offset: [usize; 2],
    },
    /// The `budget` rows ranked first by the digest of (`seed`, id).
    SeededRankV1 {
        seed: u64,
        budget: usize,
    },
}

impl Selection {
    fn algorithm(&self) -> &'static str {
        match self {
            Self::All => "all_v1",
            Self::Ids(_) => "ids_v1",
            Self::GridStride { .. } => "grid_stride_v1",
            Self::SeededRankV1 { .. } => "seeded_rank_v1",
        }
    }

    /// The ids kept, among `rows` (sorted by id).
    fn keep(&self, rows: &[VectorRow]) -> Result<Vec<String>, String> {
        match self {
            Self::All => Ok(rows.iter().map(|r| r.id.clone()).collect()),
            Self::Ids(ids) => {
                for id in ids {
                    if !rows.iter().any(|r| &r.id == id) {
                        return Err(format!("the source supplies no vector `{id}`"));
                    }
                }
                Ok(rows
                    .iter()
                    .filter(|r| ids.contains(&r.id))
                    .map(|r| r.id.clone())
                    .collect())
            }
            Self::GridStride { stride, offset } => {
                if stride.contains(&0) {
                    return Err("a grid stride is at least one on each axis".into());
                }
                let mut kept = Vec::new();
                for row in rows {
                    let Some(index) = row.grid_index else {
                        return Err(format!(
                            "a grid stride selects by grid index; the vector `{}` has none",
                            row.id
                        ));
                    };
                    if (0..2).all(|a| {
                        index[a] >= offset[a] && (index[a] - offset[a]).is_multiple_of(stride[a])
                    }) {
                        kept.push(row.id.clone());
                    }
                }
                Ok(kept)
            }
            Self::SeededRankV1 { seed, budget } => {
                let mut ranked: Vec<(String, &str)> = rows
                    .iter()
                    .map(|r| {
                        (
                            bytes_digest(
                                format!("glyph_selection/seeded_rank_v1/{seed}/{}", r.id)
                                    .as_bytes(),
                            ),
                            r.id.as_str(),
                        )
                    })
                    .collect();
                ranked.sort();
                let mut kept: Vec<String> = ranked
                    .into_iter()
                    .take(*budget)
                    .map(|(_, id)| id.to_string())
                    .collect();
                kept.sort();
                Ok(kept)
            }
        }
    }
}

/// How a vector layer is drawn.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorRequest {
    /// The layer's name in the legend; absent is the declaration's quantity.
    pub name: Option<String>,
    pub length: VectorLength,
    pub anchor: VectorAnchor,
    /// The head's length in CSS pixels.
    pub head_px: f64,
    pub selection: Selection,
}

impl VectorRequest {
    /// Every row, from its tail, at `length`.
    pub fn new(length: VectorLength) -> Self {
        Self {
            name: None,
            length,
            anchor: VectorAnchor::Tail,
            head_px: 7.0,
            selection: Selection::All,
        }
    }
}

/// A figure of one vector layer on the source's axes.
pub fn vectors(
    title: &str,
    source: &dyn VectorLayerSource,
    request: &VectorRequest,
) -> Result<Figure, String> {
    let axes = source.axes();
    let mut figure = Figure::new(title, axes.x, axes.y);
    builder::stamp(&mut figure, "vectors");
    add_vector_layer(&mut figure, source, request)?;
    Ok(figure)
}

/// What a vector layer lifted onto a surface of a 3-D scene declares (issue #361): the surface
/// layer it is drawn on, what each row's height change is, and an optional bias off the graph.
#[derive(Debug, Clone, PartialEq)]
pub struct LiftRequest {
    pub surface: String,
    pub height_derivative: String,
    pub bias_px: Option<f64>,
}

/// Adds the source's rows to `figure` (whose axes are the source's): the table of every row, the
/// arrows of the valid rows the request selects, a layer of marks for each other state, and the
/// counts as notes.
pub fn add_vector_layer(
    figure: &mut Figure,
    source: &dyn VectorLayerSource,
    request: &VectorRequest,
) -> Result<(), String> {
    add_layer(figure, source, request, None)
}

/// [`add_vector_layer`] onto a surface of `figure`'s scene: every table also holds each row's
/// height (and frame, where the rows have frames), the arrows their height change, and the
/// arrow and mark layers declare the lift. A valid row without a height change is refused: its
/// arrow could not be lifted.
pub fn add_lifted_vector_layer(
    figure: &mut Figure,
    source: &dyn VectorLayerSource,
    request: &VectorRequest,
    lift: &LiftRequest,
) -> Result<(), String> {
    add_layer(figure, source, request, Some(lift))
}

fn add_layer(
    figure: &mut Figure,
    source: &dyn VectorLayerSource,
    request: &VectorRequest,
    lift: Option<&LiftRequest>,
) -> Result<(), String> {
    let declaration = source.declaration();
    let mut rows = source.rows();
    rows.sort_by(|a, b| a.id.cmp(&b.id));
    if let Some(pair) = rows.windows(2).find(|w| w[0].id == w[1].id) {
        return Err(format!("the vector id `{}` is supplied twice", pair[0].id));
    }
    for row in &rows {
        let has = row.components.is_some();
        let consistent = match row.state {
            VectorState::Valid => {
                has && row.components != Some([0.0, 0.0])
                    && row
                        .components
                        .is_some_and(|c| c.iter().all(|v| v.is_finite()))
            }
            VectorState::ExactZero => row.components == Some([0.0, 0.0]),
            VectorState::Unqualified(_) => true,
            _ => !has,
        };
        if !consistent {
            return Err(format!(
                "the vector `{}` is `{}` with components {:?}",
                row.id,
                row.state.name(),
                row.components
            ));
        }
        if row.omitted.len() != declaration.omitted_axes.len() && !row.omitted.is_empty() {
            return Err(format!(
                "the vector `{}` has {} omitted components for {} omitted axes",
                row.id,
                row.omitted.len(),
                declaration.omitted_axes.len()
            ));
        }
    }
    if lift.is_some() {
        if declaration.kind == VectorKind::Displacement {
            return Err(
                "a displacement ends at another point, whose height the surface's samples would have to supply: it is not lifted onto a surface"
                    .into(),
            );
        }
        if let Some(row) = rows
            .iter()
            .find(|r| r.state == VectorState::Valid && !r.height_change.is_some_and(f64::is_finite))
        {
            return Err(format!(
                "the vector `{}` has no change in height along it: it cannot be lifted onto the surface",
                row.id
            ));
        }
    }
    let framed = lift.is_some() && rows.iter().any(|r| r.frame.is_some());
    // The columns a lift adds to a table of `of`: the heights (and the height changes), and the
    // frames.
    let lifted = |table: DataTable, of: &[&VectorRow], change: bool| {
        if lift.is_none() {
            return table;
        }
        let mut table = table.with(Column::number(
            "z",
            of.iter()
                .map(|r| r.height.filter(|v| v.is_finite()))
                .collect(),
        ));
        if change {
            table = table.with(Column::number(
                "w",
                of.iter()
                    .map(|r| r.height_change.filter(|v| v.is_finite()))
                    .collect(),
            ));
        }
        if framed {
            table = table.with(Column::text(
                "frame",
                ColumnRole::Value,
                of.iter().map(|r| r.frame.clone()).collect(),
            ));
        }
        table
    };
    let lift_mapping = |mapping: &mut Mapping, change: bool| {
        if lift.is_some() {
            mapping.z = Some("z".into());
            if change {
                mapping.w = Some("w".into());
            }
            if framed {
                mapping.frame = Some("frame".into());
            }
        }
    };
    let kept = request.selection.keep(&rows)?;
    let headless = declaration.sense == Sense::Unsigned;
    let k = figure
        .layers
        .iter()
        .filter(|l| l.geom == Geom::Vector)
        .count();
    let suffix = if k == 0 { String::new() } else { k.to_string() };
    let name = request
        .name
        .clone()
        .unwrap_or_else(|| declaration.quantity.clone());
    let displacement = declaration.kind == VectorKind::Displacement;

    // Every row the source supplied, drawn or not.
    let all = format!("vectors{suffix}");
    let selected = |row: &VectorRow| kept.contains(&row.id);
    let component = |a: usize| {
        Column::number(
            ["u", "v"][a],
            rows.iter()
                .map(|r| r.components.map(|c| c[a]).filter(|v| v.is_finite()))
                .collect(),
        )
    };
    let mut table = DataTable::new(&all)
        .with(Column::text(
            "id",
            ColumnRole::SourceRow,
            rows.iter().map(|r| Some(r.id.clone())).collect(),
        ))
        .with(Column::finite("x", rows.iter().map(|r| r.base[0])))
        .with(Column::finite("y", rows.iter().map(|r| r.base[1])))
        .with(component(0))
        .with(component(1))
        .with(Column::category(
            "state",
            STATES.iter().map(|s| s.to_string()).collect(),
            rows.iter()
                .map(|r| {
                    STATES
                        .iter()
                        .position(|s| *s == r.state.name())
                        .map(|i| i as u32)
                })
                .collect(),
        ))
        .with(Column::text(
            "reason",
            ColumnRole::Label,
            rows.iter()
                .map(|r| r.state.reason().map(ToString::to_string))
                .collect(),
        ))
        .with(Column::category(
            "selection",
            vec!["selected".into(), "thinned".into()],
            rows.iter()
                .map(|r| Some(if selected(r) { 0 } else { 1 }))
                .collect(),
        ));
    for (a, axis) in declaration.omitted_axes.iter().enumerate() {
        table = table.with(Column::number(
            format!("omitted_{axis}"),
            rows.iter()
                .map(|r| r.omitted.get(a).copied().filter(|v| v.is_finite()))
                .collect(),
        ));
    }
    let every: Vec<&VectorRow> = rows.iter().collect();
    table = lifted(table, &every, false);
    for (column, of) in [
        (
            "full_norm",
            &(|r: &VectorRow| r.full_norm) as &dyn Fn(&VectorRow) -> Option<f64>,
        ),
        ("magnitude", &|r: &VectorRow| r.magnitude),
    ] {
        if rows.iter().any(|r| of(r).is_some()) {
            table = table.with(Column::number(
                column,
                rows.iter()
                    .map(|r| of(r).filter(|v| v.is_finite()))
                    .collect(),
            ));
        }
    }
    figure.tables.push(table);

    // The arrows: the valid rows the selection keeps.
    let drawn: Vec<&VectorRow> = rows
        .iter()
        .filter(|r| r.state == VectorState::Valid && selected(r))
        .collect();
    let arrows = format!("arrows{suffix}");
    let has_magnitude = drawn.iter().any(|r| r.magnitude.is_some());
    let mut table = DataTable::new(&arrows)
        .with(Column::text(
            "id",
            ColumnRole::SourceRow,
            drawn.iter().map(|r| Some(r.id.clone())).collect(),
        ))
        .with(Column::finite("x", drawn.iter().map(|r| r.base[0])))
        .with(Column::finite("y", drawn.iter().map(|r| r.base[1])));
    let part = |a: usize| {
        drawn
            .iter()
            .map(move |r| r.components.map_or(f64::NAN, |c| c[a]))
    };
    let mut mapping = Mapping {
        id: Some("id".into()),
        ..Mapping::xy("x", "y")
    };
    if displacement {
        table = table
            .with(Column::finite(
                "xend",
                drawn.iter().zip(part(0)).map(|(r, d)| r.base[0] + d),
            ))
            .with(Column::finite(
                "yend",
                drawn.iter().zip(part(1)).map(|(r, d)| r.base[1] + d),
            ));
        mapping.xend = Some("xend".into());
        mapping.yend = Some("yend".into());
    } else {
        table = table
            .with(Column::finite("u", part(0)))
            .with(Column::finite("v", part(1)));
        mapping.u = Some("u".into());
        mapping.v = Some("v".into());
    }
    if has_magnitude {
        table = table.with(Column::number(
            "magnitude",
            drawn
                .iter()
                .map(|r| r.magnitude.filter(|v| v.is_finite()))
                .collect(),
        ));
    }
    table = lifted(table, &drawn, true);
    lift_mapping(&mut mapping, true);
    figure.tables.push(table);

    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for row in &rows {
        *counts.entry(row.state.name()).or_default() += 1;
    }
    let valid = counts.get("valid").copied().unwrap_or(0);
    let mut layer = Layer::new(
        format!("vector{suffix}"),
        &name,
        SeriesRole::Estimate,
        Geom::Vector,
    );
    layer.table = Some(arrows);
    layer.mapping = mapping;
    let mut parameters: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    parameters.insert("supplied".into(), rows.len().into());
    parameters.insert("eligible".into(), valid.into());
    parameters.insert("selected".into(), kept.len().into());
    parameters.insert("drawn".into(), drawn.len().into());
    parameters.insert("selected_ids".into(), serde_json::Value::from(kept.clone()));
    parameters.insert(
        "states".into(),
        serde_json::Value::Object(
            STATES
                .iter()
                .filter_map(|s| counts.get(s).map(|n| (s.to_string(), (*n).into())))
                .collect(),
        ),
    );
    match &request.selection {
        Selection::All | Selection::Ids(_) => {}
        Selection::GridStride { stride, offset } => {
            parameters.insert("stride".into(), serde_json::json!(stride));
            parameters.insert("offset".into(), serde_json::json!(offset));
        }
        Selection::SeededRankV1 { seed, budget } => {
            parameters.insert("seed".into(), (*seed).into());
            parameters.insert("requested_budget".into(), (*budget).into());
        }
    }
    layer.stat = StatRecord {
        transform: "glyph_selection".into(),
        algorithm: Some(request.selection.algorithm().into()),
        parameters,
        source_table: Some(all.clone()),
    };
    layer.vector = Some(VectorSemantics {
        kind: declaration.kind,
        sense: declaration.sense,
        quantity: declaration.quantity.clone(),
        objective: declaration.objective.clone(),
        chart: declaration.chart.clone(),
        axes: declaration.axes.to_vec(),
        omitted_axes: declaration.omitted_axes.clone(),
        reference_scales: declaration.reference_scales.map(|s| s.to_vec()),
        metric: declaration.metric.clone(),
        restriction: declaration.restriction,
        representation: declaration.representation,
        sampled_field: declaration.sampled_field,
        approximate: declaration.approximate.clone(),
        magnitude: match (&declaration.magnitude, has_magnitude) {
            (Some(definition), true) => Some(MagnitudeDeclaration {
                column: "magnitude".into(),
                definition: definition.clone(),
            }),
            _ => None,
        },
        qualification: declaration.qualification.clone(),
        display: VectorDisplay {
            length: if displacement {
                VectorLength::SignedRaw { scale: 1.0 }
            } else {
                request.length.clone()
            },
            anchor: if displacement {
                VectorAnchor::Tail
            } else {
                request.anchor
            },
            head: if headless {
                VectorHead::Headless
            } else {
                VectorHead::Arrow
            },
            head_px: request.head_px,
            geometry: ArrowGeometry::ArrowV1,
        },
    });
    layer.graph_lift = lift.map(|l| GraphLift {
        surface: l.surface.clone(),
        height_derivative: Some(l.height_derivative.clone()),
        bias_px: l.bias_px,
    });
    figure.layers.push(layer);

    // Every other state at its base points, a layer each: never a short arrow, never dropped.
    for state in STATES.iter().skip(1) {
        let of: Vec<&VectorRow> = rows
            .iter()
            .filter(|r| r.state.name() == *state && selected(r))
            .collect();
        let Some(first) = of.first() else { continue };
        let (words, role) = first.state.words();
        let id = format!("{state}{suffix}");
        figure.tables.push(lifted(
            DataTable::new(&id)
                .with(Column::text(
                    "id",
                    ColumnRole::SourceRow,
                    of.iter().map(|r| Some(r.id.clone())).collect(),
                ))
                .with(Column::finite("x", of.iter().map(|r| r.base[0])))
                .with(Column::finite("y", of.iter().map(|r| r.base[1])))
                .with(Column::text(
                    "reason",
                    ColumnRole::Label,
                    of.iter()
                        .map(|r| r.state.reason().map(ToString::to_string))
                        .collect(),
                )),
            &of,
            false,
        ));
        // With one vector layer the legend names the state alone; beside another, its layer too.
        let label = if suffix.is_empty() {
            words.to_string()
        } else {
            format!("{name}: {words}")
        };
        let mut marks = Layer::new(&id, label, role, Geom::Point);
        marks.table = Some(id);
        marks.mapping = Mapping {
            id: Some("id".into()),
            ..Mapping::xy("x", "y")
        };
        lift_mapping(&mut marks.mapping, false);
        marks.graph_lift = lift.map(|l| GraphLift {
            surface: l.surface.clone(),
            height_derivative: None,
            bias_px: l.bias_px,
        });
        marks.stat.source_table = Some(all.clone());
        figure.layers.push(marks);
    }

    // The denominators, and why the rows not drawn as arrows are not.
    let mut line = format!(
        "{name}: {} vectors supplied, {valid} valid, {} drawn",
        rows.len(),
        drawn.len()
    );
    if request.selection != Selection::All {
        line.push_str(&format!(
            " ({}: {} selected)",
            request.selection.algorithm(),
            kept.len()
        ));
    }
    for state in STATES.iter().skip(1) {
        if let Some(n) = counts.get(state) {
            line.push_str(&format!("; {n} {}", state.replace('_', " ")));
        }
    }
    figure.notes.push(line);
    if !displacement {
        figure.notes.push(match &request.length {
            VectorLength::SignedRaw { scale } => format!(
                "{name}: each arrow is {scale} x its components in the axes' units; lengths compare"
            ),
            VectorLength::DirectionOnly { .. } => format!(
                "{name}: direction only, every arrow drawn the same length; the components are in the figure's table"
            ),
            VectorLength::FixedLength { .. } => format!(
                "{name}: every arrow drawn at one fixed length, which is not a quantity; the components are in the figure's table"
            ),
        });
    }
    for row in rows.iter().filter(|r| r.state.reason().is_some()).take(3) {
        figure.notes.push(format!(
            "{name}: `{}` {}: {}",
            row.id,
            row.state.name().replace('_', " "),
            row.state.reason().unwrap_or_default()
        ));
    }
    figure.notes.extend(source.notes());
    figure.provenance.sources.extend(source.source());
    if figure.provenance.objective.is_none() {
        figure.provenance.objective = declaration.objective;
    }
    Ok(())
}

/// A tangent raised from the differential `b` by the metric `g`, on the `selected` coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct Raised {
    /// The components on the selected coordinates, in their order.
    pub components: Vec<f64>,
    /// The components on every other coordinate, in index order; empty for a restricted raise.
    pub omitted: Vec<f64>,
    /// The metric norm of the vector raised: of the slice's tangent under the restricted metric,
    /// or of the ambient direction under the full one.
    pub norm: f64,
}

/// Raises the differential `b` with the metric `g` (both over one chart), as `how` says:
/// `restricted_then_raised` restricts both to `selected` and solves there (`G_s v_s = J^T b`,
/// `G_s = J^T G J` for the coordinate selection `J`); `projected_ambient` solves in the full
/// space and keeps the selected components. The two differ wherever `g` couples a selected
/// coordinate to an omitted one. A descent direction is the negative. A metric that is not
/// numerically positive definite is an error for the caller to record as a failed row: nothing
/// is ridged, pseudo-inverted or replaced by the identity.
pub fn raise(
    b: &[f64],
    g: &[Vec<f64>],
    selected: &[usize],
    how: Restriction,
    sense: Sense,
) -> Result<Raised, String> {
    let n = b.len();
    if g.len() != n || g.iter().any(|row| row.len() != n) {
        return Err(format!(
            "a differential of {n} coordinates and a metric of {} rows",
            g.len()
        ));
    }
    if selected.iter().any(|&i| i >= n)
        || selected
            .iter()
            .enumerate()
            .any(|(k, i)| selected[..k].contains(i))
    {
        return Err(format!(
            "{selected:?} does not select distinct coordinates of {n}"
        ));
    }
    let sign = match sense {
        Sense::Ascent => 1.0,
        Sense::Descent => -1.0,
        other => {
            return Err(format!(
                "a raised direction is an ascent or a descent direction, not `{}`",
                other.name()
            ))
        }
    };
    let solve = |matrix: &[Vec<f64>], rhs: &[f64]| -> Result<(Vec<f64>, f64), String> {
        let lower = mantra_model::cholesky(matrix).map_err(|e| e.to_string())?;
        let v = mantra_engine::solve_cholesky(&lower, rhs).map_err(|e| e.to_string())?;
        // v' G v = b' v.
        let norm = rhs.iter().zip(&v).map(|(b, v)| b * v).sum::<f64>().sqrt();
        Ok((v, norm))
    };
    match how {
        Restriction::RestrictedThenRaised => {
            let block: Vec<Vec<f64>> = selected
                .iter()
                .map(|&i| selected.iter().map(|&j| g[i][j]).collect())
                .collect();
            let rhs: Vec<f64> = selected.iter().map(|&i| b[i]).collect();
            let (v, norm) = solve(&block, &rhs)?;
            Ok(Raised {
                components: v.iter().map(|v| sign * v).collect(),
                omitted: Vec::new(),
                norm,
            })
        }
        Restriction::ProjectedAmbient | Restriction::FullChart => {
            if how == Restriction::FullChart && selected.len() != n {
                return Err(format!(
                    "`full_chart` plots every coordinate; {} of {n} are selected",
                    selected.len()
                ));
            }
            let (v, norm) = solve(g, b)?;
            Ok(Raised {
                components: selected.iter().map(|&i| sign * v[i]).collect(),
                omitted: (0..n)
                    .filter(|i| !selected.contains(i))
                    .map(|i| sign * v[i])
                    .collect(),
                norm,
            })
        }
        Restriction::Restricted => {
            Err("`restricted` is a differential's restriction: nothing is raised under it".into())
        }
        Restriction::GOrthogonalProjection | Restriction::ComponentView => Err(format!(
            "`{}` is its source's own: it is supplied, never formed by raising here",
            how.name()
        )),
    }
}
