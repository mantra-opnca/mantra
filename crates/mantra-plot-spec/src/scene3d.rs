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
    /// pixel wide, so no seam shows between neighbours.
    #[default]
    FlatV1,
}

impl Shading {
    pub fn name(self) -> &'static str {
        match self {
            Self::FlatV1 => "flat_v1",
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
    Perspective { distance: f64 },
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
    pub azimuth_deg: f64,
    pub elevation_deg: f64,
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
}

impl crate::Figure {
    /// The same figure seen from straight above, in two dimensions (issue #361): each surface
    /// becomes a bilinear colour field of its fill (its height where it maps none), its holes cells
    /// left undrawn as they are in the scene, and nothing else changes. `None` for a figure with no
    /// scene. The scene and the height scale are dropped, and a note says what the view is.
    pub fn top_down(&self) -> Option<crate::Figure> {
        self.scene.as_ref()?;
        let mut flat = self.clone();
        flat.scene = None;
        let z = flat.z.take();
        for layer in &mut flat.layers {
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
        Some(flat)
    }
}
