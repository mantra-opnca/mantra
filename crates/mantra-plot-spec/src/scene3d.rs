//! A 3-D scene (issue #361; `docs/plotting.md`, "Surfaces"): a height surface over a complete
//! rectilinear grid, drawn in a declared box through a declared camera.
//!
//! A [`Geom::Surface`](crate::Geom::Surface) layer reads one vertex per row at (`x`, `y`) with its
//! height `z`; the figure's [`Scene3d`] says how the box is proportioned, where the camera is, how
//! the grid is cut into triangles and in what order they are painted. Every one of these is a
//! versioned rule a renderer follows; none is chosen by the renderer. A vertex without a height is
//! a hole: every triangle touching it is left undrawn, never filled from its neighbours.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// How a surface's grid cells are cut into triangles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Tessellation {
    /// Each cell between grid lines `i, i+1` and `j, j+1` (in increasing order of the data values)
    /// is cut along the diagonal from `(i, j)` to `(i+1, j+1)`: a fixed diagonal, never one chosen
    /// by the camera, the heights or a backend.
    #[default]
    QuadSplitV1,
}

impl Tessellation {
    pub fn name(self) -> &'static str {
        match self {
            Self::QuadSplitV1 => "quad_split_v1",
        }
    }
}

/// How hidden parts of a surface are resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DepthRule {
    /// The height-field painter's order: a surface over a grid whose display map is separable and
    /// monotone on each axis is a height field in the box, and a point can hide another only if its
    /// footprint lies between the other's and the eye's in the grid's plane. Cells are painted far
    /// to near by grid column, then by grid row within a column (under perspective, outward-in
    /// toward the eye's footprint from each side, the cell holding it last), and the triangle of a
    /// cell on the far side of its diagonal first. Exact for both projections; the box's back faces
    /// are painted before the surface, and its front edges not at all.
    #[default]
    HeightFieldPainterV1,
}

impl DepthRule {
    pub fn name(self) -> &'static str {
        match self {
            Self::HeightFieldPainterV1 => "height_field_painter_v1",
        }
    }
}

/// How a triangle is coloured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Shading {
    /// One colour per triangle: the fill scale's colour at the mean of its three vertices' values
    /// on the scale's transformed axis. No lighting. A triangle is edged in its own colour, half a
    /// pixel wide, so no seam shows between neighbours. Both sides of the surface look alike; the
    /// record still counts the triangles whose underside the eye sees.
    #[default]
    FlatV1,
    /// On request: `flat_v1` where the eye sees the surface's top (the side facing up the box's z
    /// axis); where it sees the underside, that colour mixed [`UNDERSIDE_SHADE`] of the way toward
    /// the theme's text colour, and the drawing says how many triangles it shaded so.
    TwoSidedV1,
}

/// How far an underside's colour is mixed toward the theme's text colour under `two_sided_v1`.
pub const UNDERSIDE_SHADE: f64 = 0.4;

impl Shading {
    pub fn name(self) -> &'static str {
        match self {
            Self::FlatV1 => "flat_v1",
            Self::TwoSidedV1 => "two_sided_v1",
        }
    }
}

/// How the box is projected onto the page.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Projection {
    /// Parallel lines stay parallel; the box's size on the page does not depend on depth.
    Orthographic,
    /// From an eye `distance` box units from the box's centre along the camera's direction. The
    /// whole box must be in front of the eye: `distance` exceeds the box's half-diagonal.
    Perspective {
        /// The eye's distance from the box's centre, in box units; more than the box's
        /// half-diagonal.
        distance: f64,
    },
}

impl Projection {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Orthographic => "orthographic",
            Self::Perspective { .. } => "perspective",
        }
    }
}

/// Where the camera looks from. The box is centred on the origin; the eye's direction is
/// `(cos e cos a, cos e sin a, sin e)` for azimuth `a` (from +x toward +y) and elevation `e` (from
/// the grid's plane, positive above it), and the page's vertical is the box's +z turned by `roll`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Camera {
    /// The eye's direction around the box, in degrees from +x toward +y.
    pub azimuth_deg: f64,
    /// The eye's direction above the grid's plane, in degrees in [-90, 90] (negative is below).
    pub elevation_deg: f64,
    /// The angle in degrees the page's vertical is turned from the box's +z; absent is 0.
    #[serde(default, skip_serializing_if = "crate::figure::is_default")]
    pub roll_deg: f64,
    pub projection: Projection,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            azimuth_deg: -60.0,
            elevation_deg: 30.0,
            roll_deg: 0.0,
            projection: Projection::Orthographic,
        }
    }
}

/// The declared 3-D presentation of a figure whose layers are surfaces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Scene3d {
    pub camera: Camera,
    /// The box's extent along x, y and z in box units: each axis's plotted domain is mapped onto
    /// it, so the third entry is the height's exaggeration against the grid.
    pub box_aspect: [f64; 3],
    #[serde(default, skip_serializing_if = "crate::figure::is_default")]
    pub tessellation: Tessellation,
    #[serde(default, skip_serializing_if = "crate::figure::is_default")]
    pub depth: DepthRule,
    #[serde(default, skip_serializing_if = "crate::figure::is_default")]
    pub shading: Shading,
    /// Each grid cell's outline drawn over its triangles.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub mesh_lines: bool,
    /// The most grid cells a surface layer may have; more is refused, never decimated.
    pub max_cells: usize,
}

/// The largest surface a scene draws by default.
pub const DEFAULT_MAX_CELLS: usize = 40_000;

impl Default for Scene3d {
    fn default() -> Self {
        Self {
            camera: Camera::default(),
            box_aspect: [1.0, 1.0, 0.7],
            tessellation: Tessellation::default(),
            depth: DepthRule::default(),
            shading: Shading::default(),
            mesh_lines: false,
            max_cells: DEFAULT_MAX_CELLS,
        }
    }
}

impl Scene3d {
    /// Half the box's diagonal: the nearest an eye may be to the box's centre.
    pub fn half_diagonal(&self) -> f64 {
        0.5 * self.box_aspect.iter().map(|a| a * a).sum::<f64>().sqrt()
    }
}

/// What a rendering of a scene drew, for its record.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SceneOutcome {
    pub layer: String,
    /// The grid's vertices on x and y.
    pub grid: [usize; 2],
    pub cells: usize,
    /// Cells with a vertex without a height, or one off the z scale: left undrawn.
    pub hole_cells: usize,
    pub triangles_drawn: usize,
    /// Triangles wholly outside the box's declared limits.
    pub triangles_outside: usize,
    /// Triangles cut by the box's declared limits.
    pub triangles_clipped: usize,
    /// Triangles left unfilled by a fill scale's `clip` rule or a vertex without a fill value.
    pub triangles_unfilled: usize,
    /// Triangles drawn whose underside the eye sees (shaded as such under `two_sided_v1`).
    #[serde(default)]
    pub triangles_underside: usize,
}

impl crate::Figure {
    /// The same figure seen from straight above, in two dimensions (issue #361): each surface
    /// becomes a bilinear colour field of its fill (its height where it maps none), its holes cells
    /// left undrawn as they are in the scene, and nothing else changes. `None` for a figure with no
    /// scene. The scene and the height scale are dropped, and a note says what the view is; a figure
    /// with a frame axis is seen at its poster frame ([`Self::select_frame`]).
    pub fn top_down(&self) -> Option<crate::Figure> {
        self.scene.as_ref()?;
        // A figure with a frame axis is seen from above one frame at a time: its poster.
        if let Some(axis) = &self.frame {
            return self.select_frame(axis.poster_id()?).ok()?.top_down();
        }
        let mut flat = self.clone();
        flat.scene = None;
        let z = flat.z.take();
        let mut lifted = false;
        for layer in &mut flat.layers {
            // A layer lifted onto the surface is seen from above at its base points: an arrow's
            // (u, v), its change in height not drawn.
            if layer.graph_lift.take().is_some() {
                lifted |= layer.mapping.w.is_some();
                layer.mapping.z = None;
                layer.mapping.w = None;
                continue;
            }
            if layer.geom != crate::Geom::Surface {
                continue;
            }
            layer.geom = crate::Geom::Field {
                interpolation: crate::FieldInterpolation::BilinearV1,
                strip_height: 1.0,
            };
            if layer.mapping.fill.is_none() {
                layer.mapping.fill = layer.mapping.z.clone();
            }
            layer.mapping.z = None;
            // Its colours are the colour bar's, as they were the surface's.
            layer.in_legend = false;
            layer.stat = crate::StatRecord {
                transform: "bilinear_field".into(),
                algorithm: Some(crate::FieldInterpolation::BilinearV1.name().into()),
                parameters: Default::default(),
                source_table: layer.table.clone(),
            };
        }
        if flat.fill.is_none() {
            if let Some(z) = &z {
                flat.fill = Some(crate::ColorScale::Continuous {
                    label: z.label().to_string(),
                    unit: z.unit().map(str::to_string),
                    palette: crate::PaletteKind::Sequential,
                    limits: None,
                    midpoint: None,
                    transform: z.transform(),
                    breaks: None,
                    steps: None,
                    out_of_range: None,
                });
            }
        }
        flat.notes.insert(
            0,
            "top-down view of a 3-D surface: each cell coloured by the bilinear interpolant of its vertices' values, a cell with a vertex without a value left undrawn"
                .into(),
        );
        if lifted {
            flat.notes.insert(
                1,
                "seen from above, each arrow lifted onto the surface is its (u, v): its change in height is in the figure's table"
                    .into(),
            );
        }
        Some(flat)
    }
}

/// A frame's exact value on the frame axis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FrameValue {
    Number {
        /// The frame's finite value on the axis, in the axis's unit.
        value: f64,
    },
    Level {
        /// The frame's level on the axis.
        value: String,
    },
}

impl FrameValue {
    /// The value as the ticker prints it.
    pub fn words(&self) -> String {
        match self {
            Self::Number { value } => format!("{value}"),
            Self::Level { value } => value.clone(),
        }
    }
}

/// One frame: a stable id the frame column names, its exact value and an optional label.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Frame {
    /// The frame's id, unique on the axis: what a surface's frame column names for each row.
    pub id: String,
    pub value: FrameValue,
    /// The words the ticker prints for the frame in place of its value and unit; absent prints
    /// the value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// How an axis's or the colour scale's domain is set across frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DomainPolicy {
    /// The union over every frame (or the scale's declared limits): the same in every frame, so a
    /// change between frames is a change in the data.
    #[default]
    GlobalData,
    /// Each frame's own range: said on every frame, never implied.
    PerFrame,
}

/// How a frame axis's domains are set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FrameDomains {
    #[serde(default, skip_serializing_if = "crate::figure::is_default")]
    pub axes: DomainPolicy,
    #[serde(default, skip_serializing_if = "crate::figure::is_default")]
    pub color: DomainPolicy,
}

/// How an interactive view steps through the frames. There is no autoplay: a view opens paused
/// on its poster frame, and plays only when asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Playback {
    /// Milliseconds each frame is shown while playing, at speed 1.
    pub interval_ms: u32,
    /// Start again from the first frame after the last.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub repeat: bool,
}

impl Default for Playback {
    fn default() -> Self {
        Self {
            interval_ms: 800,
            repeat: false,
        }
    }
}

/// A fourth coordinate (issue #361): the scene drawn once per declared frame, each frame exactly
/// the rows its frame column names, in the declared order; nothing is drawn between frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FrameAxis {
    /// The quantity the frames step through (`clearance`).
    pub label: String,
    /// The unit the ticker prints after a frame's value; absent prints none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// The frames in drawing order: at least one, ids and values distinct, the values all
    /// numbers or all levels.
    pub frames: Vec<Frame>,
    /// The frame a static rendering shows and an interactive view opens on; absent is the first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub poster: Option<String>,
    #[serde(default, skip_serializing_if = "crate::figure::is_default")]
    pub domains: FrameDomains,
    #[serde(default)]
    pub playback: Playback,
}

impl FrameAxis {
    /// What a reader is told where a domain is the frame's own: absent where every domain is
    /// global.
    pub fn rescaled(&self) -> Option<String> {
        let rescaled: Vec<&str> = [
            (self.domains.axes == DomainPolicy::PerFrame, "axes"),
            (self.domains.color == DomainPolicy::PerFrame, "colour"),
        ]
        .iter()
        .filter(|(on, _)| *on)
        .map(|(_, w)| *w)
        .collect();
        (!rescaled.is_empty()).then(|| {
            format!(
                "{} rescaled per frame: a change between frames may be a change of scale",
                rescaled.join(" and ")
            )
        })
    }

    /// The ticker's words for a frame: `clearance = 4.5 L/h (2 of 5)`.
    pub fn ticker(&self, frame: &Frame) -> String {
        let position = self
            .frames
            .iter()
            .position(|f| f.id == frame.id)
            .map_or(0, |k| k + 1);
        let value = frame.label.clone().unwrap_or_else(|| match &self.unit {
            Some(unit) => format!("{} {unit}", frame.value.words()),
            None => frame.value.words(),
        });
        format!(
            "{} = {value} ({position} of {})",
            self.label,
            self.frames.len()
        )
    }

    /// The poster frame's id.
    pub fn poster_id(&self) -> Option<&str> {
        self.poster
            .as_deref()
            .or_else(|| self.frames.first().map(|f| f.id.as_str()))
    }
}

/// The transformed range of the finite values of `column` over `rows` of a table, on `scale`.
fn range_of(
    table: &crate::DataTable,
    column: &str,
    rows: &[usize],
    transform: crate::Transform,
) -> Option<(f64, f64)> {
    let c = table.column(column)?;
    let mut out: Option<(f64, f64)> = None;
    for &r in rows {
        if let Some(v) = c.values.number_at(r) {
            if transform.apply(v).is_some() {
                out = Some(match out {
                    None => (v, v),
                    Some((a, b)) => (a.min(v), b.max(v)),
                });
            }
        }
    }
    out
}

fn with_limits(scale: &crate::Scale, limits: [f64; 2]) -> crate::Scale {
    match scale {
        crate::Scale::Continuous {
            label,
            unit,
            transform,
            breaks,
            reverse,
            ..
        } => crate::Scale::Continuous {
            label: label.clone(),
            unit: unit.clone(),
            transform: *transform,
            limits: Some(limits),
            breaks: breaks.clone(),
            reverse: *reverse,
        },
        other => other.clone(),
    }
}

impl crate::Figure {
    /// The frame ids in their declared order; empty without a frame axis.
    pub fn frame_ids(&self) -> Vec<&str> {
        self.frame
            .as_ref()
            .map(|f| f.frames.iter().map(|f| f.id.as_str()).collect())
            .unwrap_or_default()
    }

    /// One frame of a figure with a frame axis, as an ordinary scene: the surface rows its frame
    /// column names, every domain the axis declares global written as the scale's limits (the
    /// union over every frame, or the declared limits), and the ticker as the first note. A frame
    /// drawn alone is therefore the frame inside the sequence, to the byte.
    pub fn select_frame(&self, id: &str) -> Result<crate::Figure, String> {
        let axis = self.frame.as_ref().ok_or("the figure has no frame axis")?;
        let frame = axis.frames.iter().find(|f| f.id == id).ok_or_else(|| {
            format!(
                "the figure has no frame `{id}` (it has {})",
                axis.frames
                    .iter()
                    .map(|f| f.id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
        let mut out = self.clone();
        out.frame = None;
        // Global domains first, over every frame's rows.
        let surfaces: Vec<&crate::Layer> = self
            .layers
            .iter()
            .filter(|l| l.geom == crate::Geom::Surface)
            .collect();
        let union = |aesthetic: fn(&crate::Mapping) -> &Option<String>, scale: &crate::Scale| {
            let mut out: Option<(f64, f64)> = None;
            for layer in &surfaces {
                let (Some(table), Some(column)) = (
                    layer.table.as_ref().and_then(|t| self.table(t)),
                    aesthetic(&layer.mapping),
                ) else {
                    continue;
                };
                let rows: Vec<usize> = (0..table.rows()).collect();
                if let Some((a, b)) = range_of(table, column, &rows, scale.transform()) {
                    out = Some(match out {
                        None => (a, b),
                        Some((c, d)) => (a.min(c), b.max(d)),
                    });
                }
            }
            out
        };
        let declared = |scale: &crate::Scale| {
            matches!(
                scale,
                crate::Scale::Continuous {
                    limits: Some(_),
                    ..
                }
            )
        };
        if axis.domains.axes == DomainPolicy::GlobalData {
            if !declared(&self.x) {
                if let Some((a, b)) = union(|m| &m.x, &self.x) {
                    out.x = with_limits(&self.x, [a, b]);
                }
            }
            if !declared(&self.y) {
                if let Some((a, b)) = union(|m| &m.y, &self.y) {
                    out.y = with_limits(&self.y, [a, b]);
                }
            }
            if let Some(z) = &self.z {
                if !declared(z) {
                    if let Some((a, b)) = union(|m| &m.z, z) {
                        out.z = Some(with_limits(z, [a, b]));
                    }
                }
            }
        }
        if axis.domains.color == DomainPolicy::GlobalData {
            if let Some(crate::ColorScale::Continuous {
                limits, transform, ..
            }) = &mut out.fill
            {
                if limits.is_none() {
                    let scale = crate::Scale::continuous("fill").with_transform(*transform);
                    if let Some((a, b)) = union(|m| &m.fill, &scale) {
                        *limits = Some([a, b]);
                    }
                }
            }
        }
        // Then this frame's rows of every table a layer reads through its frame column (a
        // surface, and a layer lifted onto it), and of the table of every row a layer's marks
        // were selected from.
        let mut framed: Vec<(&String, &String)> = Vec::new();
        for layer in &self.layers {
            let Some(column) = &layer.mapping.frame else {
                continue;
            };
            for table_id in [&layer.table, &layer.stat.source_table]
                .into_iter()
                .flatten()
            {
                if !framed.iter().any(|(t, _)| *t == table_id) {
                    framed.push((table_id, column));
                }
            }
        }
        for (table_id, column) in framed {
            if let Some(table) = out.tables.iter_mut().find(|t| &t.id == table_id) {
                // A table without the column is not split by frame (validation requires it of
                // every table a framed layer draws).
                let Some(c) = table.column(column) else {
                    continue;
                };
                let keep: Vec<usize> = (0..table.rows())
                    .filter(|&r| c.values.text_at(r) == Some(id))
                    .collect();
                for c in &mut table.columns {
                    c.values = match &c.values {
                        crate::ColumnValues::Number { data } => crate::ColumnValues::Number {
                            data: keep.iter().map(|&r| data[r]).collect(),
                        },
                        crate::ColumnValues::Text { data } => crate::ColumnValues::Text {
                            data: keep.iter().map(|&r| data[r].clone()).collect(),
                        },
                        crate::ColumnValues::Category { levels, codes } => {
                            crate::ColumnValues::Category {
                                levels: levels.clone(),
                                codes: keep.iter().map(|&r| codes[r]).collect(),
                            }
                        }
                    };
                }
            }
        }
        for layer in &mut out.layers {
            layer.mapping.frame = None;
        }
        let mut notes = vec![axis.ticker(frame)];
        notes.extend(axis.rescaled());
        notes.extend(out.notes);
        out.notes = notes;
        Ok(out)
    }

    /// `sha256:<hex>` of each frame drawn alone ([`Self::select_frame`]), in the declared order.
    pub fn frame_digests(&self) -> Vec<(String, String)> {
        self.frame_ids()
            .into_iter()
            .filter_map(|id| Some((id.to_string(), self.select_frame(id).ok()?.digest())))
            .collect()
    }
}
