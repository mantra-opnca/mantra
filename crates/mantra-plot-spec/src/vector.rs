//! What a vector layer's rows are (issue #363; `docs/plotting.md`, "Vector layers").
//!
//! An arrow says more than a pair of numbers: a differential is not a tangent until a declared
//! metric raises it, a finite displacement is not a point tangent, and an eigenvector is an axis
//! with no sign. A [`Geom::Vector`](crate::Geom::Vector) layer therefore carries a
//! [`VectorSemantics`] naming the kind of object its rows hold, the chart and metric they are
//! stated in, how they were restricted to the plotted coordinates and how their length is drawn.
//! A renderer derives the arrow's shaft and head from these and from the rows; it computes no
//! derivative, raises nothing and chooses no metric.

use crate::Qualification;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The mathematical kind of every row of a vector layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VectorKind {
    /// The coordinates of a differential `dF`. Not a tangent: it is drawn as an arrow only under
    /// the explicit [`Representation::IdentityChartEuclidean`].
    Covector,
    /// A tangent `G^-1 b` or `-G^-1 b` raised from a differential by the declared metric.
    RaisedDirection,
    /// A tangent at one declared base point (a geodesic's initial tangent).
    PointTangent,
    /// A finite step from (x, y) to (`xend`, `yend`): a delta, a secant, a trial. Never a tangent.
    Displacement,
    /// An eigenvector's axis: a line through its base point with no direction along it.
    Eigenaxis,
    /// A vector whose meaning its author declares in `quantity`.
    SuppliedVector,
}

impl VectorKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Covector => "covector",
            Self::RaisedDirection => "raised_direction",
            Self::PointTangent => "point_tangent",
            Self::Displacement => "displacement",
            Self::Eigenaxis => "eigenaxis",
            Self::SuppliedVector => "supplied_vector",
        }
    }
}

/// What the arrow's direction means for the quantity it is of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Sense {
    /// The direction in which the quantity increases.
    Ascent,
    /// The direction in which it decreases.
    Descent,
    /// A signed vector with no ascent or descent reading (a tangent, a displacement).
    Signed,
    /// No direction along the line (an eigenaxis): drawn without a head.
    Unsigned,
}

impl Sense {
    pub fn name(self) -> &'static str {
        match self {
            Self::Ascent => "ascent",
            Self::Descent => "descent",
            Self::Signed => "signed",
            Self::Unsigned => "unsigned",
        }
    }
}

/// How a vector of the full chart became one over the plotted coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Restriction {
    /// A differential restricted to the plotted slice (`J^T b`): its components on the plotted
    /// coordinates, with nothing raised.
    Restricted,
    /// The differential and the metric were restricted to the slice first (`J^T b`, `J^T G J`)
    /// and the tangent solved there: the slice's own direction under its pullback metric.
    RestrictedThenRaised,
    /// A direction raised in the full space, of which the plotted components are shown; the
    /// omitted components and the full norm are in the table.
    ProjectedAmbient,
    /// A metric-orthogonal projection its source supplied.
    GOrthogonalProjection,
    /// Selected components shown for inspection, with no restricted-direction claim.
    ComponentView,
    /// The plotted coordinates are the whole chart: nothing was restricted.
    FullChart,
}

impl Restriction {
    pub fn name(self) -> &'static str {
        match self {
            Self::Restricted => "restricted",
            Self::RestrictedThenRaised => "restricted_then_raised",
            Self::ProjectedAmbient => "projected_ambient",
            Self::GOrthogonalProjection => "g_orthogonal_projection",
            Self::ComponentView => "component_view",
            Self::FullChart => "full_chart",
        }
    }
}

/// Where a metric was evaluated for the rows it raised.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MetricBase {
    /// At each row's own base point.
    PerPoint,
    /// At one named point, and used unchanged at every row: not the metric at the rows' points.
    FrozenAt {
        /// The name of the point the metric was evaluated at.
        point: String,
    },
}

/// The metric or operator a direction was raised with, or a norm taken in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricDeclaration {
    /// The operator's own name (`expected_fisher_information`, `identity`).
    pub kind: String,
    /// The chart its entries are stated in.
    pub chart: String,
    /// The expectation the operator is taken under, as its source names it; absent where the
    /// source names none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expectation: Option<String>,
    /// How the operator treats the random effects, as its source names it; absent where the
    /// source names none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub random_effect_treatment: Option<String>,
    /// Any regularization the source applied (`none` where it states so).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regularization: Option<String>,
    pub base: MetricBase,
    /// `sha256:<hex>` of the artifact the operator was read from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
}

/// Whether the rows are drawn as the tangents they are, or under a declared stand-in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Representation {
    /// The rows are tangents (or displacements, or axes) and are drawn as such.
    #[default]
    Tangent,
    /// A covector's coordinates drawn as an arrow by reading the chart as Euclidean: a picture of
    /// the differential's components, valid in this chart only and never a gradient.
    IdentityChartEuclidean,
}

/// How long an arrow is drawn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum VectorLength {
    /// The components times one declared factor, in the axes' units: lengths compare between
    /// arrows, and the factor never depends on the rows drawn.
    SignedRaw {
        /// The factor the components are multiplied by; positive, and 1 for a displacement.
        scale: f64,
    },
    /// Every arrow the same length on the page: direction only. The components and the declared
    /// magnitude stay in the table.
    DirectionOnly {
        /// Every arrow's length on the page, in CSS pixels; positive.
        length_px: f64,
    },
    /// A fixed length on the page for a sparse diagnostic, with no quantity read from it.
    FixedLength {
        /// Every arrow's length on the page, in CSS pixels; positive.
        length_px: f64,
    },
}

impl VectorLength {
    pub fn name(&self) -> &'static str {
        match self {
            Self::SignedRaw { .. } => "signed_raw",
            Self::DirectionOnly { .. } => "direction_only",
            Self::FixedLength { .. } => "fixed_length",
        }
    }
}

/// The point of an arrow that sits at its row's (x, y).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VectorAnchor {
    #[default]
    Tail,
    Middle,
    Tip,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VectorHead {
    /// A head at the tip.
    Arrow,
    /// No head: an axis, read in both directions.
    Headless,
}

/// The arrow geometry a renderer derives; everything here is display, never data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VectorDisplay {
    pub length: VectorLength,
    #[serde(default, skip_serializing_if = "crate::figure::is_default")]
    pub anchor: VectorAnchor,
    /// Whether the arrow has a head at its tip: `headless` exactly for an `unsigned` axis.
    pub head: VectorHead,
    /// The head's length in CSS pixels.
    pub head_px: f64,
    /// The versioned rule shaft and head are built by.
    pub geometry: ArrowGeometry,
}

/// A versioned arrow construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ArrowGeometry {
    /// A straight shaft from tail to tip and, with a head, an isosceles triangle whose apex is
    /// the tip, `head_px` long along the shaft and `0.7 head_px` wide, the shaft ending at its
    /// base. An arrow shorter than its head is drawn as the head alone, scaled to the arrow's
    /// length.
    ArrowV1,
}

impl ArrowGeometry {
    pub fn name(self) -> &'static str {
        match self {
            Self::ArrowV1 => "arrow_v1",
        }
    }
}

/// The scalar a row's `magnitude` column holds, where the table carries one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MagnitudeDeclaration {
    /// The table column.
    pub column: String,
    /// What it is (`metric norm under the restricted expected information`).
    pub definition: String,
}

/// What a vector layer's rows are and how they are drawn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VectorSemantics {
    pub kind: VectorKind,
    pub sense: Sense,
    /// The exact quantity the rows are of (`d(LaplaceContinuous observed NLL)`, `geodesic initial
    /// tangent of direction 0`).
    pub quantity: String,
    /// The objective, law or criterion behind the quantity, by its own name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<String>,
    /// The chart and basis the components are stated in.
    pub chart: String,
    /// The plotted coordinates, x then y.
    pub axes: Vec<String>,
    /// The chart's coordinates not plotted, where the vector has components on them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted_axes: Vec<String>,
    /// A reference scale per plotted coordinate, where a norm across them is taken: without one,
    /// no Euclidean norm of components in different units is formed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_scales: Option<Vec<f64>>,
    /// The metric the rows were raised with or a norm taken in; required on a
    /// `raised_direction`, absent where no metric was used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric: Option<MetricDeclaration>,
    pub restriction: Restriction,
    #[serde(default, skip_serializing_if = "crate::figure::is_default")]
    pub representation: Representation,
    /// The source declares the rows samples of one field. Rows drawn in one chart are otherwise
    /// separate vectors: no transport between them, and no average of them, is implied.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sampled_field: bool,
    /// How the rows are approximate, where they are (`central difference, eps = 1e-6`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approximate: Option<String>,
    /// The table column holding each row's scalar magnitude and what it is; absent where the
    /// table carries none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub magnitude: Option<MagnitudeDeclaration>,
    pub qualification: Qualification,
    pub display: VectorDisplay,
}

impl VectorSemantics {
    /// The words a legend adds to the layer's name: how its length is to be read.
    pub fn length_words(&self) -> String {
        match &self.display.length {
            VectorLength::SignedRaw { scale } => format!("{scale} x components"),
            VectorLength::DirectionOnly { .. } => "direction only".to_string(),
            VectorLength::FixedLength { .. } => "fixed length".to_string(),
        }
    }
}

/// A vector or point layer drawn on a surface's graph in a 3-D scene (issue #361): each row sits
/// at a vertex of the named surface, at that vertex's height, and a vector's tangent is lifted
/// onto the graph as `(u, v, w)`, where `w` (the mapping's) is the height's change along `(u, v)`
/// from the producer's own derivative. A renderer never differences the mesh for it: a surface's
/// triangles are a picture of its samples, not of its derivative.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GraphLift {
    /// The surface layer whose graph the rows lie on, by id. Every row names one of its vertices
    /// by id and repeats its x, y and height (and frame) exactly.
    pub surface: String,
    /// What a vector layer's `w` is, in words (`the directional derivative of the observed NLL
    /// along each arrow, from the exploration's retained gradient`). Required on a vector layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height_derivative: Option<String>,
    /// A declared lift of every glyph above the surface, along the box's z axis, in pixels at the
    /// declared camera's scale. Absent, a glyph is on the graph itself, where a tangent on a
    /// convex surface seen from above lies under the mesh's chords and is drawn hidden: the bias
    /// moves it off the graph, and the figure says by how much.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bias_px: Option<f64>,
}

/// What a rendering did with one row of a vector layer. A display outcome, kept apart from the
/// row's scientific state: a vector that is exactly zero, one whose arrow is shorter than the
/// page can show and one cut by the panel's edge are three different facts.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum GlyphDisplay {
    /// Drawn whole inside the panel.
    Drawn,
    /// Drawn, and cut by the panel's edge.
    Clipped,
    /// Wholly outside the panel: nothing of it shows.
    OutsideView,
    /// A vector that is not zero whose arrow is shorter than a hundredth of a pixel.
    ZeroPixels,
    /// Both components exactly zero: there is no direction to draw.
    ZeroVector,
    /// The row has no position, component or end the scales can place.
    NotPlaced,
    /// Drawn on a surface in a 3-D scene, and partly hidden behind it: more than half a pixel
    /// of its shaft lies under triangles painted after it.
    PartlyHidden,
    /// Drawn on a surface in a 3-D scene, and hidden behind it: less than half a pixel of its
    /// shaft (or none of its mark) is uncovered.
    Hidden,
}

impl GlyphDisplay {
    pub fn name(self) -> &'static str {
        match self {
            Self::Drawn => "drawn",
            Self::Clipped => "clipped",
            Self::OutsideView => "outside_view",
            Self::ZeroPixels => "zero_pixels",
            Self::ZeroVector => "zero_vector",
            Self::NotPlaced => "not_placed",
            Self::PartlyHidden => "partly_hidden",
            Self::Hidden => "hidden",
        }
    }
}

/// One row of a vector layer in one rendering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GlyphOutcome {
    pub layer: String,
    /// The panel, where the figure is faceted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub panel: Option<String>,
    /// The row of the layer's table.
    pub row: usize,
    /// The row's id in its source, where the layer maps one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub outcome: GlyphDisplay,
}
