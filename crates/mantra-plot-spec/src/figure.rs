//! `mantra.plot-spec/v1alpha2` (issue #87): a figure is data tables, layers that draw them with a
//! declared geometry, scales, an optional facet layout, annotations, notes and provenance.
//!
//! Every scientifically relevant value is in the tables, and every statistic a builder computed
//! is recorded on its layer ([`StatRecord`]); a renderer reads columns and draws, it never
//! computes a statistic. Style is not here: a theme resolves it at render time.

use crate::{SeriesRole, PLOT_SPEC_SCHEMA};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// What a column holds about the record a row comes from. A value column is data; the others
/// keep a mark's record identity so an inspector, a filter or a source export can find the record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ColumnRole {
    #[default]
    Value,
    Subject,
    SourceRow,
    Replicate,
    Endpoint,
    /// A label printed for the mark (an inspector's line, a direct label).
    Label,
}

/// A column's values. A number is `null` where the record has no finite value; the mark is not
/// drawn and the builder says why in a note.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ColumnValues {
    Number {
        /// One number per row; `null` where the record has no finite value (no mark is drawn).
        data: Vec<Option<f64>>,
    },
    Text {
        /// One text per row; `null` where the record has none.
        data: Vec<Option<String>>,
    },
    /// A categorical variable with its declared level order; `codes` index `levels`.
    Category {
        /// The categories in their declared order.
        levels: Vec<String>,
        /// One index into `levels` per row; `null` where the record has no category.
        codes: Vec<Option<u32>>,
    },
}

impl ColumnValues {
    pub fn len(&self) -> usize {
        match self {
            Self::Number { data } => data.len(),
            Self::Text { data } => data.len(),
            Self::Category { codes, .. } => codes.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Number { .. } => "number",
            Self::Text { .. } => "text",
            Self::Category { .. } => "category",
        }
    }

    /// The value at `row` as text, for a category or text column.
    pub fn text_at(&self, row: usize) -> Option<&str> {
        match self {
            Self::Text { data } => data.get(row).and_then(|v| v.as_deref()),
            Self::Category { levels, codes } => codes
                .get(row)
                .copied()
                .flatten()
                .and_then(|c| levels.get(c as usize))
                .map(String::as_str),
            Self::Number { .. } => None,
        }
    }

    pub fn number_at(&self, row: usize) -> Option<f64> {
        match self {
            Self::Number { data } => data.get(row).copied().flatten(),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Column {
    /// The column's name, unique in its table: what a layer's mapping and a facet name.
    pub name: String,
    #[serde(default, skip_serializing_if = "is_default")]
    pub role: ColumnRole,
    /// The unit of the column's values; absent where none is stated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    pub values: ColumnValues,
}

pub(crate) fn is_default<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

impl Column {
    pub fn number(name: impl Into<String>, data: Vec<Option<f64>>) -> Self {
        Self {
            name: name.into(),
            role: ColumnRole::Value,
            unit: None,
            values: ColumnValues::Number { data },
        }
    }

    /// A number column from plain values; a non-finite value becomes `null`.
    pub fn finite(name: impl Into<String>, values: impl IntoIterator<Item = f64>) -> Self {
        Self::number(
            name,
            values
                .into_iter()
                .map(|v| v.is_finite().then_some(v))
                .collect(),
        )
    }

    pub fn text(name: impl Into<String>, role: ColumnRole, data: Vec<Option<String>>) -> Self {
        Self {
            name: name.into(),
            role,
            unit: None,
            values: ColumnValues::Text { data },
        }
    }

    pub fn category(name: impl Into<String>, levels: Vec<String>, codes: Vec<Option<u32>>) -> Self {
        Self {
            name: name.into(),
            role: ColumnRole::Value,
            unit: None,
            values: ColumnValues::Category { levels, codes },
        }
    }

    pub fn with_role(mut self, role: ColumnRole) -> Self {
        self.role = role;
        self
    }

    pub fn with_unit(mut self, unit: Option<String>) -> Self {
        self.unit = unit;
        self
    }
}

/// A named, columnar table. Every column has the table's row count.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DataTable {
    /// The table's id, unique in the figure: what a layer's `table` names.
    pub id: String,
    /// The table's columns, each holding one value per row of the table.
    pub columns: Vec<Column>,
}

impl DataTable {
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            columns: Vec::new(),
        }
    }

    pub fn with(mut self, column: Column) -> Self {
        self.columns.push(column);
        self
    }

    pub fn column(&self, name: &str) -> Option<&Column> {
        self.columns.iter().find(|c| c.name == name)
    }

    pub fn rows(&self) -> usize {
        self.columns.first().map_or(0, |c| c.values.len())
    }
}

/// How marks are drawn. Each geometry reads the mapped columns it names; a renderer that cannot
/// draw one refuses it by name rather than drawing something else.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Geom {
    /// A mark at (x, y), shaped by the role; with `xmin`/`xmax` or `ymin`/`ymax` mapped, the
    /// layer's interval is drawn as whiskers.
    Point,
    /// A polyline through (x, y) in row order, one per `group`.
    Line,
    /// A step function through (x, y); `hv` holds y until the next x.
    Step {
        /// Which way each step turns: `hv` holds y until the next x, `vh` moves to the next y
        /// first.
        direction: StepDirection,
    },
    /// A bar from `baseline` to y at x.
    Bar {
        /// The y value every bar starts from, in the y scale's data units; absent is 0.
        #[serde(default)]
        baseline: f64,
        /// Width in x units; absent is a fraction of the closest spacing.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        width: Option<f64>,
    },
    /// A short vertical mark at x (an event on a timeline).
    Tick,
    /// A filled band between `ymin` and `ymax` along x: an interval, so the layer must carry one.
    Ribbon,
    /// Whiskers alone, from (`xmin` or x, `ymin` or y) to (`xmax` or x, `ymax` or y): an
    /// interval, so the layer must carry one.
    ErrorBar,
    /// A filled area from `baseline` to y along x (a density).
    Area {
        /// The y value the area is filled from, in the y scale's data units; absent is 0.
        #[serde(default)]
        baseline: f64,
    },
    /// A rectangle per row from (`xmin`, `ymin`) to (`xmax`, `ymax`) (a histogram bin).
    Rect,
    /// A segment per row from (x, y) to (`xend`, `yend`).
    Segment,
    /// The `label` column's text at (x, y).
    Text,
    /// A reference line, drawn across the panel; it reads no table.
    Reference {
        /// The line or band drawn, in the scales' data units.
        line: ReferenceLine,
    },
    /// A closed region through (x, y) in row order, one per `group` (a violin, a ridge).
    Polygon,
    /// A continuous colour field over a complete rectilinear grid (`docs/plotting.md`, "Contour
    /// and field views"): one vertex per row at (`x`, `y`) with its `fill` value; each cell is
    /// coloured by `interpolation` of its four vertices through the figure's continuous fill
    /// scale, inside the grid only (never extrapolated), and a cell with a vertex without a value
    /// is not drawn. A renderer draws it in horizontal strips `strip_height` CSS pixels high, each
    /// evaluated on its centre line and exact along it.
    Field {
        interpolation: FieldInterpolation,
        /// The height of each horizontal strip the field is drawn in, in CSS pixels; positive.
        strip_height: f64,
    },
    /// A vector per row at (x, y) (issue #363; `docs/plotting.md`, "Vector layers"): a tangent
    /// with components (`u`, `v`) in the axes' coordinates, or a displacement to (`xend`,
    /// `yend`). The layer's [`VectorSemantics`](crate::VectorSemantics) says what the rows are and
    /// how long they are drawn. A tangent is carried through an axis transform by the transform's
    /// derivative at (x, y); a displacement by its two ends.
    Vector,
    /// A height surface over a complete rectilinear grid (issue #361; `docs/plotting.md`,
    /// "Surfaces"): one vertex per row at (`x`, `y`) with its height `z`, drawn in the figure's
    /// declared [`Scene3d`](crate::Scene3d) and coloured by its `fill`. A vertex without a height is
    /// a hole: every triangle touching it is left undrawn.
    Surface,
}

/// How a [`Geom::Field`] is coloured between its grid vertices: a display interpolation, never
/// a claim that the response is smooth between the points evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FieldInterpolation {
    /// Within each cell, the bilinear interpolant of its four vertices' values (on the fill
    /// scale's transformed values) in the axes' plotted coordinates: equal to every vertex's value
    /// at the vertex, linear along every cell edge, so adjacent cells agree on their shared edge.
    BilinearV1,
}

impl FieldInterpolation {
    pub fn name(self) -> &'static str {
        match self {
            Self::BilinearV1 => "bilinear_v1",
        }
    }
}

impl Geom {
    /// A filled region: its `opacity` is the fill's, and it can take an outline opacity.
    pub fn is_region(&self) -> bool {
        matches!(
            self,
            Self::Polygon
                | Self::Ribbon
                | Self::Area { .. }
                | Self::Bar { .. }
                | Self::Rect
                | Self::Field { .. }
                | Self::Surface
        )
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Point => "point",
            Self::Line => "line",
            Self::Step { .. } => "step",
            Self::Bar { .. } => "bar",
            Self::Tick => "tick",
            Self::Ribbon => "ribbon",
            Self::ErrorBar => "error_bar",
            Self::Area { .. } => "area",
            Self::Rect => "rect",
            Self::Segment => "segment",
            Self::Text => "text",
            Self::Reference { .. } => "reference",
            Self::Polygon => "polygon",
            Self::Field { .. } => "field",
            Self::Vector => "vector",
            Self::Surface => "surface",
        }
    }

    /// Whether the geometry connects its rows (a line, step, ribbon or area).
    pub fn is_connected(&self) -> bool {
        matches!(
            self,
            Self::Line | Self::Step { .. } | Self::Ribbon | Self::Area { .. }
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StepDirection {
    /// Horizontal then vertical: the value holds until the next x.
    Hv,
    /// Vertical then horizontal.
    Vh,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReferenceLine {
    Horizontal {
        /// The y value the line is drawn at, across the panel.
        y: f64,
    },
    Vertical {
        /// The x value the line is drawn at, up the panel.
        x: f64,
    },
    /// y = x.
    Identity,
    /// y = intercept + slope x.
    Line {
        /// The line's y value at x = 0.
        intercept: f64,
        /// The line's change in y per unit of x.
        slope: f64,
    },
    /// A declared range of x shaded across the panel (an equivalence band such as 0.80 to 1.25).
    VerticalBand {
        /// The band's low x end; less than `to`.
        from: f64,
        /// The band's high x end.
        to: f64,
    },
}

/// Which columns a layer reads for each position. Only the ones its geometry uses are set.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Mapping {
    /// The column of each mark's x position, on the x scale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<String>,
    /// The column of each mark's y position, on the y scale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<String>,
    /// The column of an interval's low end along x (a whisker's or a rectangle's left end).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xmin: Option<String>,
    /// The column of an interval's high end along x (a whisker's or a rectangle's right end).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xmax: Option<String>,
    /// The column of an interval's low end along y (a whisker, a ribbon's or a rectangle's
    /// lower edge).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ymin: Option<String>,
    /// The column of an interval's high end along y (a whisker, a ribbon's or a rectangle's
    /// upper edge).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ymax: Option<String>,
    /// The column of the x a segment or a displacement vector ends at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xend: Option<String>,
    /// The column of the y a segment or a displacement vector ends at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yend: Option<String>,
    /// Rows with the same group value form one line, step or ribbon.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    /// The column of the text a `text` layer prints at each (x, y).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Offsets added to x and y: a position adjustment (jitter, dodge), in data units on a
    /// continuous scale and in band widths on a discrete one. They move marks, never values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_offset: Option<String>,
    /// The number column of offsets added to y, read as `x_offset` is along x.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y_offset: Option<String>,
    /// The column a mark's fill colour is read from, on the figure's `fill` scale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fill: Option<String>,
    /// A surface vertex's height, on the figure's z scale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z: Option<String>,
    /// The id of the frame a row belongs to, on the figure's frame axis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<String>,
    /// A vector's components along x and y, in the axes' own coordinates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub u: Option<String>,
    /// A vector's component along y, in the y axis's own coordinates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v: Option<String>,
    /// A lifted vector's change in height along `(u, v)`, on the z scale's units: the
    /// producer's derivative, read only on a layer with a [`crate::GraphLift`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub w: Option<String>,
    /// The column holding each row's stable id in its source: what a rendering's per-row
    /// outcomes are keyed by.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
}

impl Mapping {
    pub fn xy(x: impl Into<String>, y: impl Into<String>) -> Self {
        Self {
            x: Some(x.into()),
            y: Some(y.into()),
            ..Self::default()
        }
    }

    /// Every mapped column name with the aesthetic it serves.
    pub fn columns(&self) -> Vec<(&'static str, &str)> {
        let pairs: [(&'static str, &Option<String>); 19] = [
            ("x", &self.x),
            ("y", &self.y),
            ("xmin", &self.xmin),
            ("xmax", &self.xmax),
            ("ymin", &self.ymin),
            ("ymax", &self.ymax),
            ("xend", &self.xend),
            ("yend", &self.yend),
            ("group", &self.group),
            ("label", &self.label),
            ("x_offset", &self.x_offset),
            ("y_offset", &self.y_offset),
            ("fill", &self.fill),
            ("z", &self.z),
            ("frame", &self.frame),
            ("u", &self.u),
            ("v", &self.v),
            ("w", &self.w),
            ("id", &self.id),
        ];
        pairs
            .into_iter()
            .filter_map(|(k, v)| v.as_deref().map(|v| (k, v)))
            .collect()
    }

    pub fn has_interval(&self) -> bool {
        self.xmin.is_some() || self.xmax.is_some() || self.ymin.is_some() || self.ymax.is_some()
    }
}

/// Whether an interval may be read as the uncertainty its definition names.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum Qualification {
    /// The source qualified it (a full-rank metric, every draw evaluated).
    Qualified,
    /// The source produced it but did not qualify it (a ridged metric, failed draws): drawn,
    /// and labelled with the reason.
    Unqualified {
        /// Why the source did not qualify it (a ridged metric, failed draws), printed with it.
        reason: String,
    },
    /// The source states no qualification (a figure migrated from v1alpha1).
    NotStated,
}

/// What an interval is: never a bare pair of numbers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IntervalDefinition {
    /// The words a legend or inspector prints (`95% interval of 500 replicates' 5th percentile`).
    pub description: String,
    /// Where the interval comes from (`reported covariance`, `simulation replicates`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Its nominal level, in (0, 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<f64>,
    /// The chart or scale it was formed on (`log`, `natural`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<String>,
    pub qualification: Qualification,
}

impl IntervalDefinition {
    pub fn described(description: impl Into<String>) -> Self {
        Self {
            description: description.into(),
            source: None,
            level: None,
            scale: None,
            qualification: Qualification::NotStated,
        }
    }
}

/// The statistic a builder computed for a layer, recorded so the figure says what it shows.
/// `identity` is the data as it is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StatRecord {
    /// The statistic the builder computed (`vpc`, `kaplan_meier`, `isobands`), or `identity`
    /// for the data as it is.
    pub transform: String,
    /// How the statistic was computed, in words or by a versioned rule's name; absent where the
    /// builder states none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub algorithm: Option<String>,
    /// The statistic's settings by name; absent is none.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parameters: BTreeMap<String, serde_json::Value>,
    /// The table the statistic was computed from, where the figure carries it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_table: Option<String>,
}

impl StatRecord {
    pub fn identity() -> Self {
        Self {
            transform: "identity".to_string(),
            algorithm: None,
            parameters: BTreeMap::new(),
            source_table: None,
        }
    }

    pub fn is_identity(&self) -> bool {
        self.transform == "identity" && self.algorithm.is_none() && self.parameters.is_empty()
    }
}

impl Default for StatRecord {
    fn default() -> Self {
        Self::identity()
    }
}

fn stat_is_identity(stat: &StatRecord) -> bool {
    stat.is_identity() && stat.source_table.is_none()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    /// The layer's id, unique in the figure: what another layer's `attached_to` and
    /// `graph_lift` name.
    pub id: String,
    /// The legend's name for the layer.
    pub name: String,
    pub role: SeriesRole,
    pub geom: Geom,
    /// The table the layer draws; absent only for a reference line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub table: Option<String>,
    #[serde(default)]
    pub mapping: Mapping,
    #[serde(default, skip_serializing_if = "stat_is_identity")]
    pub stat: StatRecord,
    /// Required where the mapping names an interval or the geometry is a ribbon.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval: Option<IntervalDefinition>,
    /// Whether the legend lists the layer (a reference line usually is not).
    #[serde(default = "yes", skip_serializing_if = "is_true")]
    pub in_legend: bool,
    /// The layer whose marks this one's intervals belong to (whiskers kept apart from their
    /// estimates because they cannot be paired row by row).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attached_to: Option<String>,
    /// The position adjustment its offsets record (`jitter` with its seed and width, `dodge`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<PositionRecord>,
    /// The fill opacity of a filled geometry (polygon, ribbon, area, bar, rectangle), in [0, 1],
    /// where the layer declares one: near-opaque ridges hide the ones behind them, overlaid groups
    /// show through each other. On any other mark (points, lines) the marks' own opacity, in
    /// (0, 1]: records drawn faint beneath the statistics formed from them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opacity: Option<f64>,
    /// Filled regions are painted with the panel's own colour and outlined in the layer's (or the
    /// fill's) colour, so each later region hides what it covers and every outline stays
    /// readable (a dense ridgeline).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub occlude: bool,
    /// The outline's opacity on a filled region (a polygon, ribbon, area, bar or rectangle);
    /// zero draws no outline, as a fill `opacity` of zero draws no fill (the outline then takes
    /// the fill's colour).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outline_opacity: Option<f64>,
    /// The layer's polygon groups tile regions: non-overlapping simple pieces (a filled contour
    /// band cut along its grid cells), each region the union of the pieces sharing a fill. A
    /// renderer draws the pieces of one fill as one path, so no seam shows where two pieces meet.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub tiled: bool,
    /// What a vector layer's rows are; present exactly on a [`Geom::Vector`] layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vector: Option<crate::VectorSemantics>,
    /// The surface a vector or point layer is drawn on, in a 3-D scene.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_lift: Option<crate::GraphLift>,
}

/// A position adjustment: how a layer's offsets were made. Never a statistic.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PositionRecord {
    /// `jitter`, `dodge`, `stack`, `beeswarm`.
    pub kind: String,
    /// The adjustment's settings by name (`jitter`: `width` and `seed`); absent is none.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parameters: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PaletteKind {
    Sequential,
    Diverging,
}

/// What a continuous fill scale draws a value outside its limits as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OutOfRange {
    /// In the nearer end colour, the colour bar marking each end with an extension triangle.
    Extend,
    /// Not coloured: the mark or region is left unfilled.
    Clip,
}

/// The scale a `fill` aesthetic is read on: continuous values through a sequential or diverging
/// palette (a colour bar), or categories through the qualitative palette.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ColorScale {
    Continuous {
        /// The colour bar's title, printed with `unit` in parentheses.
        label: String,
        /// The unit printed after the colour bar's title; absent prints none.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        unit: Option<String>,
        /// The theme palette values are coloured through: `sequential`, or `diverging` about
        /// `midpoint`.
        palette: PaletteKind,
        /// Declared limits; absent is the data's range.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        limits: Option<[f64; 2]>,
        /// The value at a diverging palette's middle colour.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        midpoint: Option<f64>,
        /// The transform the palette is read on: a value's colour is at its transformed value's
        /// place between the transformed limits (`log10`: equal colour steps per decade).
        #[serde(default, skip_serializing_if = "is_default")]
        transform: Transform,
        /// Values the colour bar marks with a tick and a label (contour levels); absent marks its
        /// ends and midpoint.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        breaks: Option<Vec<f64>>,
        /// The colour bar drawn as steps between consecutive values (filled contour bands), each in
        /// the colour of its midpoint on the transformed scale; absent is a continuous bar.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        steps: Option<Vec<f64>>,
        /// What a value outside the limits is drawn as; absent clamps it to the nearer end colour,
        /// unmarked.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        out_of_range: Option<OutOfRange>,
        /// How this colour bar's numbers are written, in place of the theme's `numbers` as a whole;
        /// absent is the theme's.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        numbers: Option<crate::NumberFormat>,
    },
    Discrete {
        /// The fill legend's title.
        label: String,
        /// The categories in legend order, coloured through the theme's qualitative palette from
        /// its second colour; every mapped value is one of them.
        levels: Vec<String>,
    },
}

impl ColorScale {
    /// A continuous scale over the data's range, untransformed, with no breaks, steps or
    /// out-of-range rule.
    pub fn continuous(label: impl Into<String>, palette: PaletteKind) -> Self {
        Self::Continuous {
            label: label.into(),
            unit: None,
            palette,
            limits: None,
            midpoint: None,
            transform: Transform::Linear,
            breaks: None,
            steps: None,
            out_of_range: None,
            numbers: None,
        }
    }

    /// The colour bar's own number format, if it declares one.
    pub fn numbers(&self) -> Option<&crate::NumberFormat> {
        match self {
            Self::Continuous { numbers, .. } => numbers.as_ref(),
            Self::Discrete { .. } => None,
        }
    }
}

fn yes() -> bool {
    true
}

fn is_true(value: &bool) -> bool {
    *value
}

impl Layer {
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        role: SeriesRole,
        geom: Geom,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            role,
            geom,
            table: None,
            mapping: Mapping::default(),
            stat: StatRecord::identity(),
            interval: None,
            in_legend: true,
            attached_to: None,
            position: None,
            opacity: None,
            occlude: false,
            outline_opacity: None,
            tiled: false,
            vector: None,
            graph_lift: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Transform {
    #[default]
    Linear,
    Log10,
    Sqrt,
}

impl Transform {
    /// The transformed coordinate, or `None` where the transform is not defined.
    pub fn apply(self, value: f64) -> Option<f64> {
        match self {
            Self::Linear => value.is_finite().then_some(value),
            Self::Log10 => (value.is_finite() && value > 0.0).then(|| libm::log10(value)),
            Self::Sqrt => (value.is_finite() && value >= 0.0).then(|| value.sqrt()),
        }
    }

    /// The derivative of the transformed coordinate at `value`, where the transform is
    /// differentiable there: what carries a tangent at a point through the transform (issue
    /// #363). Mapping a finite step's two ends would give a displacement, not this.
    pub fn derivative(self, value: f64) -> Option<f64> {
        match self {
            Self::Linear => value.is_finite().then_some(1.0),
            Self::Log10 => {
                (value.is_finite() && value > 0.0).then(|| 1.0 / (value * std::f64::consts::LN_10))
            }
            Self::Sqrt => (value.is_finite() && value > 0.0).then(|| 0.5 / value.sqrt()),
        }
    }

    pub fn invert(self, value: f64) -> f64 {
        match self {
            Self::Linear => value,
            Self::Log10 => libm::pow(10.0, value),
            Self::Sqrt => value * value,
        }
    }
}

/// A position scale. A continuous scale carries its unit and transform; a discrete one its
/// level order (drawn from the origin: left to right on x, top to bottom on y).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Scale {
    Continuous {
        /// The axis title, printed with `unit` in parentheses.
        label: String,
        /// The unit printed after the axis title; absent prints none.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        unit: Option<String>,
        /// What values are placed by: `linear`, `log10` or `sqrt`; absent is `linear`. A value
        /// the transform does not take (zero or below on `log10`) is counted, not drawn.
        #[serde(default, skip_serializing_if = "is_default")]
        transform: Transform,
        /// Declared limits; absent is the data's range.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        limits: Option<[f64; 2]>,
        /// Declared breaks; absent is the renderer's tick rule.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        breaks: Option<Vec<f64>>,
        /// Drawn high to low: on y, the scale's low end at the top (time running down a page).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        reverse: bool,
        /// How this axis's numbers are written, in place of the theme's `numbers` as a whole;
        /// absent is the theme's.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        numbers: Option<crate::NumberFormat>,
    },
    Discrete {
        /// The axis title.
        label: String,
        /// The levels in drawing order from the origin (left to right on x, top to bottom on
        /// y); every value mapped to the axis is one of them.
        levels: Vec<String>,
    },
}

impl Scale {
    pub fn continuous(label: impl Into<String>) -> Self {
        Self::Continuous {
            label: label.into(),
            unit: None,
            transform: Transform::Linear,
            limits: None,
            breaks: None,
            reverse: false,
            numbers: None,
        }
    }

    /// The scale's own number format, if it declares one.
    pub fn numbers(&self) -> Option<&crate::NumberFormat> {
        match self {
            Self::Continuous { numbers, .. } => numbers.as_ref(),
            Self::Discrete { .. } => None,
        }
    }

    /// Whether the scale is drawn high to low.
    pub fn reversed(&self) -> bool {
        matches!(self, Self::Continuous { reverse: true, .. })
    }

    pub fn with_reverse(mut self, value: bool) -> Self {
        if let Self::Continuous { reverse, .. } = &mut self {
            *reverse = value;
        }
        self
    }

    pub fn label(&self) -> &str {
        match self {
            Self::Continuous { label, .. } | Self::Discrete { label, .. } => label,
        }
    }

    pub fn unit(&self) -> Option<&str> {
        match self {
            Self::Continuous { unit, .. } => unit.as_deref(),
            Self::Discrete { .. } => None,
        }
    }

    pub fn transform(&self) -> Transform {
        match self {
            Self::Continuous { transform, .. } => *transform,
            Self::Discrete { .. } => Transform::Linear,
        }
    }

    pub fn with_unit(mut self, value: Option<String>) -> Self {
        if let Self::Continuous { unit, .. } = &mut self {
            *unit = value;
        }
        self
    }

    pub fn with_transform(mut self, value: Transform) -> Self {
        if let Self::Continuous { transform, .. } = &mut self {
            *transform = value;
        }
        self
    }

    /// The position of `level` on a discrete scale.
    pub fn level_index(&self, level: &str) -> Option<usize> {
        match self {
            Self::Discrete { levels, .. } => levels.iter().position(|l| l == level),
            Self::Continuous { .. } => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FacetScales {
    #[default]
    Fixed,
    FreeX,
    FreeY,
    Free,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EmptyPanels {
    /// An empty panel is drawn, labelled empty: the level exists and has no data.
    #[default]
    Show,
    Drop,
}

/// A facet variable: a category or text column name every faceted table carries, and its level
/// order. A table without the column is drawn in every panel (a reference, a shared summary).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FacetVariable {
    /// The category or text column the variable's values are read from.
    pub column: String,
    /// The variable's name, printed once in the figure's notes (`panels by ...`); a strip
    /// prints only the level.
    pub label: String,
    /// The levels in panel order; every value of the column is one of them.
    pub levels: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Facet {
    /// One or two variables on rows and columns.
    Grid {
        /// The variable whose levels are the rows of panels, named in a strip on the right;
        /// absent is one row.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rows: Option<FacetVariable>,
        /// The variable whose levels are the columns of panels, named in a strip above each;
        /// absent is one column.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cols: Option<FacetVariable>,
        /// Whether the panels share their x and y domains (`fixed`, the default) or each has its
        /// own along x (`free_x`), y (`free_y`) or both (`free`).
        #[serde(default, skip_serializing_if = "is_default")]
        scales: FacetScales,
        /// A panel with no rows: drawn labelled empty (`show`, the default) or left out (`drop`).
        #[serde(default, skip_serializing_if = "is_default")]
        empty: EmptyPanels,
    },
    /// One or two variables' combinations wrapped into `columns` columns.
    Wrap {
        /// The variables whose level combinations are the panels, in order.
        variables: Vec<FacetVariable>,
        /// How many columns the panels are wrapped into; at least one.
        columns: u32,
        /// Whether the panels share their x and y domains (`fixed`, the default) or each has its
        /// own along x (`free_x`), y (`free_y`) or both (`free`).
        #[serde(default, skip_serializing_if = "is_default")]
        scales: FacetScales,
        /// A panel with no rows: drawn labelled empty (`show`, the default) or left out (`drop`).
        #[serde(default, skip_serializing_if = "is_default")]
        empty: EmptyPanels,
    },
}

impl Facet {
    pub fn variables(&self) -> Vec<&FacetVariable> {
        match self {
            Self::Grid { rows, cols, .. } => rows.iter().chain(cols.iter()).collect(),
            Self::Wrap { variables, .. } => variables.iter().collect(),
        }
    }

    pub fn scales(&self) -> FacetScales {
        match self {
            Self::Grid { scales, .. } | Self::Wrap { scales, .. } => *scales,
        }
    }

    pub fn empty(&self) -> EmptyPanels {
        match self {
            Self::Grid { empty, .. } | Self::Wrap { empty, .. } => *empty,
        }
    }
}

/// One panel: a level of each facet variable, in the facet's variable order. The unfaceted
/// figure has one panel with no levels.
#[derive(
    Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
pub struct PanelKey(pub Vec<(String, String)>);

impl PanelKey {
    pub fn level_of(&self, column: &str) -> Option<&str> {
        self.0
            .iter()
            .find(|(c, _)| c == column)
            .map(|(_, l)| l.as_str())
    }

    pub fn describe(&self) -> String {
        self.0
            .iter()
            .map(|(c, l)| format!("{c} = {l}"))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// A fact printed in one panel (its sample size, failures, an undefined statistic).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PanelNote {
    pub panel: PanelKey,
    /// The fact, printed in the panel's strip (with the figure's notes for the unfaceted panel).
    pub text: String,
}

/// Text placed in data coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Annotation {
    /// The text printed, starting at (x, y).
    pub text: String,
    /// Where the text starts along x, in the x scale's data units.
    pub x: f64,
    /// Where the text sits along y, in the y scale's data units.
    pub y: f64,
    /// The panel it belongs to; absent is every panel.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub panel: Option<PanelKey>,
}

/// A source artifact a figure was built from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SourceRef {
    /// `run_bundle`, `simulation_report`, `event_document`, `project_attempt`, ...
    pub kind: String,
    /// The source's own id (a bundle id, a comparison id); absent where it has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// `sha256:<hex>` of the bytes read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
}

/// The builder that wrote a figure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BuilderId {
    /// The program's name (`mantra-plot::vpc`, `mantra-plot-render`).
    pub name: String,
    /// The program's version.
    pub version: String,
}

/// What the data came from, so an exported figure still says what it shows.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    /// The id of the model the data came from; absent where none was read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// That model's semantic hash, of which the footer prints a 12-character prefix; absent
    /// where none was read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_semantic_hash: Option<String>,
    /// The fingerprint of the events the data came from; absent where none were read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub events_fingerprint: Option<String>,
    /// The run bundle the data came from; absent where none was read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    /// The project run the data came from; absent outside a project.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// The project attempt the data came from, stamped by a plotset rendering where every run
    /// it read shares one; absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt_id: Option<String>,
    /// The project revision the data came from, stamped by a plotset rendering where every run
    /// it read shares one; absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_revision: Option<String>,
    /// The objective or approximation a derived result is of (`LaplaceContinuous`), or the
    /// simulation's definition.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<String>,
    /// `sha256:<hex>` of the analysis request (a VPC request) the figure was built under.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_digest: Option<String>,
    /// The builder that wrote the figure and its version; absent where none is named.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub builder: Option<BuilderId>,
    /// The subject shown, where the figure is of one subject.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
    /// The endpoint shown, where the figure is of one endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    /// Every source artifact read, with the digest of its bytes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<SourceRef>,
}

/// A versioned extension: a capability a reader must know (`required`) or may ignore.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Extension {
    /// `<name>/v<N>`.
    pub capability: String,
    /// Whether a reader must know the capability: one that does not refuses the figure by name;
    /// an optional one it may ignore.
    pub required: bool,
    /// The capability's own data, read only by a drawer that knows it; absent is `null`.
    #[serde(default)]
    pub payload: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra plot specification")]
pub struct Figure {
    /// Always `mantra.plot-spec/v1alpha2`.
    pub schema_version: String,
    /// The figure's title, printed above the panels and in the footer's `title` field.
    pub title: String,
    /// The analysis the figure shows (`residuals_vs_time`, `vpc`), for a footer and a manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analysis: Option<String>,
    /// The data the layers draw, each table by a unique id: every value the figure shows.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tables: Vec<DataTable>,
    /// The layers, drawn in this order (a later one over an earlier), each clipped to its panel.
    pub layers: Vec<Layer>,
    pub x: Scale,
    pub y: Scale,
    /// How the data is split into panels; absent is one panel.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facet: Option<Facet>,
    /// Text placed in data coordinates; absent is none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub annotations: Vec<Annotation>,
    /// Facts printed beside the figure (`3 missing records not drawn`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    /// Facts printed in one panel's strip (its counts, its failures); absent is none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub panel_notes: Vec<PanelNote>,
    #[serde(default)]
    pub provenance: Provenance,
    /// Versioned extensions; a reader refuses a required one it does not know by name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extensions: Vec<Extension>,
    /// The scale of any layer's `fill` aesthetic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fill: Option<ColorScale>,
    /// How the panels' sides are proportioned (issue #360); absent sizes x and y each to the
    /// space they have.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aspect: Option<Aspect>,
    /// The height scale of a figure whose layers are surfaces (issue #361).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z: Option<Scale>,
    /// The declared 3-D presentation of a figure whose layers are surfaces: present exactly
    /// where a layer is a [`Geom::Surface`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<crate::Scene3d>,
    /// A fourth coordinate of a scene (issue #361): the frames its surfaces are drawn in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<crate::FrameAxis>,
}

/// A declared proportion between a panel's axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Aspect {
    /// One unit of x's plotted coordinate is drawn the same length as one unit of y's (after
    /// each axis's transform, which must be the same): a circle in data space is drawn as a
    /// circle. The panels shrink along one side to hold it; the data range is never widened.
    Equal,
}

impl Aspect {
    pub fn name(self) -> &'static str {
        match self {
            Self::Equal => "equal",
        }
    }
}

impl Figure {
    pub fn new(title: impl Into<String>, x: Scale, y: Scale) -> Self {
        Self {
            schema_version: PLOT_SPEC_SCHEMA.to_string(),
            title: title.into(),
            analysis: None,
            tables: Vec::new(),
            layers: Vec::new(),
            x,
            y,
            facet: None,
            annotations: Vec::new(),
            notes: Vec::new(),
            panel_notes: Vec::new(),
            provenance: Provenance::default(),
            extensions: Vec::new(),
            fill: None,
            aspect: None,
            z: None,
            scene: None,
            frame: None,
        }
    }

    pub fn table(&self, id: &str) -> Option<&DataTable> {
        self.tables.iter().find(|t| t.id == id)
    }

    pub fn layer(&self, id: &str) -> Option<&Layer> {
        self.layers.iter().find(|l| l.id == id)
    }

    /// The panels in layout order: one empty key without a facet, otherwise every combination
    /// of the facet variables' levels (rows before columns), less the empty ones where the facet
    /// drops them.
    pub fn panels(&self) -> Vec<PanelKey> {
        let Some(facet) = &self.facet else {
            return vec![PanelKey::default()];
        };
        let mut keys = vec![PanelKey::default()];
        for variable in facet.variables() {
            let mut next = Vec::new();
            for key in &keys {
                for level in &variable.levels {
                    let mut k = key.clone();
                    k.0.push((variable.column.clone(), level.clone()));
                    next.push(k);
                }
            }
            keys = next;
        }
        if facet.empty() == EmptyPanels::Drop {
            keys.retain(|k| self.panel_row_count(k) > 0);
        }
        keys
    }

    /// Whether `row` of `table` belongs to `panel`. A table without a facet variable's column
    /// belongs to every panel.
    pub fn row_in_panel(&self, table: &DataTable, row: usize, panel: &PanelKey) -> bool {
        panel
            .0
            .iter()
            .all(|(column, level)| match table.column(column) {
                None => true,
                Some(c) => c.values.text_at(row) == Some(level.as_str()),
            })
    }

    /// The number of rows of faceted tables in `panel`.
    pub fn panel_row_count(&self, panel: &PanelKey) -> usize {
        self.tables
            .iter()
            .filter(|t| panel.0.iter().any(|(c, _)| t.column(c).is_some()))
            .map(|t| {
                (0..t.rows())
                    .filter(|&r| self.row_in_panel(t, r, panel))
                    .count()
            })
            .sum()
    }

    /// The capabilities of `required` extensions not in `supported`.
    pub fn unsupported_extensions(&self, supported: &[&str]) -> Vec<String> {
        self.extensions
            .iter()
            .filter(|e| e.required && !supported.contains(&e.capability.as_str()))
            .map(|e| e.capability.clone())
            .collect()
    }

    /// `sha256:<hex>` of the figure's canonical JSON (RFC 8785): its scientific identity, apart
    /// from any rendering of it.
    pub fn digest(&self) -> String {
        crate::canonical_digest(self)
    }
}

pub const PLOT_RENDER_SCHEMA: &str = "mantra.plot-render/v1alpha1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RenderFormat {
    Svg,
    Png,
    /// One self-contained page with an interactive 3-D scene (issue #361).
    Html,
}

/// What one rendering of a figure was: the figure and theme it drew, the settings, and the
/// bytes it wrote. The byte digest is kept apart from the figure's: a font or DPI change alters
/// the bytes and not the figure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra plot rendering record")]
pub struct RenderRecord {
    /// Always `mantra.plot-render/v1alpha1`.
    pub schema_version: String,
    pub format: RenderFormat,
    /// Where the bytes were written, as given.
    pub output: String,
    /// CSS pixels.
    pub width: f64,
    pub height: f64,
    /// Pixels per inch of a raster; recorded for an SVG too, as the size it was laid out for.
    pub dpi: f64,
    pub byte_size: u64,
    /// `sha256:<hex>` of the bytes written.
    pub byte_digest: String,
    /// The figure's own digest ([`Figure::digest`]).
    pub figure_digest: String,
    pub theme_name: String,
    pub theme_digest: String,
    pub renderer: BuilderId,
    pub font: String,
    /// What the rendering could not draw, as printed on the figure.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rendered_notes: Vec<String>,
    /// Each id the theme's display labels wrote otherwise, and the rule that did.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub display_labels: Vec<crate::labels::AppliedLabel>,
    /// What became of each row of each vector layer in this drawing, by the row's id.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub glyphs: Vec<crate::GlyphOutcome>,
    /// What each surface layer of a scene drew (issue #361).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scenes: Vec<crate::SceneOutcome>,
    /// The frame drawn, where the figure has a frame axis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<String>,
    /// Each frame's digest drawn alone, in the declared order: what a rendering of any frame, or
    /// of the sequence, is of.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub frames: Vec<FrameDigest>,
    /// The viewer an HTML rendering carries (issue #361).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub viewer: Option<ViewerRecord>,
}

/// The interactive viewer a page carries: its name, version and the digest of its script and
/// style.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ViewerRecord {
    pub name: String,
    pub version: String,
    pub digest: String,
}

/// A frame's id and the digest of the figure of that frame alone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FrameDigest {
    pub id: String,
    pub digest: String,
}
