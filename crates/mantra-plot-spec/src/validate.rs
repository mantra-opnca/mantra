//! What a figure must satisfy before anything draws it. Every problem names the field it is in.

use crate::{ColumnValues, Figure, Geom, Scale, PLOT_SPEC_SCHEMA};
use std::collections::{BTreeMap, BTreeSet};

/// One way a figure is not well formed, with the path of the field it is in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FigureProblem {
    pub path: String,
    pub message: String,
}

impl std::fmt::Display for FigureProblem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.path, self.message)
    }
}

fn problem(path: impl Into<String>, message: impl Into<String>) -> FigureProblem {
    FigureProblem {
        path: path.into(),
        message: message.into(),
    }
}

/// The aesthetics a layer of the geometry always maps. An error bar maps a pair along either axis,
/// and a vector its components or its end by its kind: both are checked with the figure.
pub fn required_aesthetics(geom: &Geom) -> &'static [&'static str] {
    match geom {
        Geom::Point | Geom::Line | Geom::Step { .. } | Geom::Bar { .. } | Geom::Area { .. } => {
            &["x", "y"]
        }
        Geom::Tick => &["x", "y"],
        Geom::Ribbon => &["x", "ymin", "ymax"],
        // A reference line reads no table, so it is never asked.
        Geom::ErrorBar | Geom::Reference { .. } => &[],
        Geom::Rect => &["xmin", "xmax", "ymin", "ymax"],
        Geom::Segment => &["x", "y", "xend", "yend"],
        Geom::Text => &["x", "y", "label"],
        Geom::Polygon => &["x", "y"],
        Geom::Field { .. } => &["x", "y", "fill"],
        // Its components or its end are asked by its kind (`vector_problems`).
        Geom::Vector => &["x", "y"],
        Geom::Surface => &["x", "y", "z"],
    }
}

/// The rows of `table` whose `column` names `id`, as a table of their own.
fn rows_named(table: &crate::DataTable, column: &str, id: &str) -> crate::DataTable {
    let keep: Vec<usize> = match table.column(column) {
        Some(c) => (0..table.rows())
            .filter(|&r| c.values.text_at(r) == Some(id))
            .collect(),
        None => Vec::new(),
    };
    let mut out = crate::DataTable::new(&table.id);
    for c in &table.columns {
        let values = match &c.values {
            ColumnValues::Number { data } => ColumnValues::Number {
                data: keep.iter().map(|&r| data[r]).collect(),
            },
            ColumnValues::Text { data } => ColumnValues::Text {
                data: keep.iter().map(|&r| data[r].clone()).collect(),
            },
            ColumnValues::Category { levels, codes } => ColumnValues::Category {
                levels: levels.clone(),
                codes: keep.iter().map(|&r| codes[r]).collect(),
            },
        };
        out.columns.push(crate::Column {
            values,
            ..c.clone()
        });
    }
    out
}

/// What a frame axis needs (issue #361): declared frames with distinct ids and values of one kind,
/// a poster among them, a frame column on every surface naming only declared frames, each frame's
/// rows one complete grid with the first frame's positions, and no per-frame rescaling of a scale
/// whose limits are declared.
fn frame_problems(figure: &Figure) -> Vec<FigureProblem> {
    let mut out = Vec::new();
    let Some(axis) = &figure.frame else {
        for (l, layer) in figure.layers.iter().enumerate() {
            if layer.mapping.frame.is_some() {
                out.push(problem(
                    format!("layers[{l}].mapping.frame"),
                    "a frame column names frames of the figure's frame axis; it has none",
                ));
            }
        }
        return out;
    };
    if axis.frames.is_empty() {
        out.push(problem(
            "frame.frames",
            "a frame axis declares at least one frame",
        ));
        return out;
    }
    let mut ids = BTreeSet::new();
    for (k, frame) in axis.frames.iter().enumerate() {
        if !ids.insert(frame.id.as_str()) {
            out.push(problem(
                format!("frame.frames[{k}].id"),
                format!("the frame id `{}` is declared twice", frame.id),
            ));
        }
    }
    let numbers: Vec<f64> = axis
        .frames
        .iter()
        .filter_map(|f| match f.value {
            crate::FrameValue::Number { value } => Some(value),
            crate::FrameValue::Level { .. } => None,
        })
        .collect();
    if !numbers.is_empty() && numbers.len() != axis.frames.len() {
        out.push(problem(
            "frame.frames",
            "the frames' values are all numbers or all levels",
        ));
    }
    if let Some(v) = numbers.iter().find(|v| !v.is_finite()) {
        out.push(problem(
            "frame.frames",
            format!("{v} is not a finite frame value"),
        ));
    }
    let mut values = BTreeSet::new();
    for frame in &axis.frames {
        let key = match &frame.value {
            crate::FrameValue::Number { value } => format!("n{}", value.to_bits()),
            crate::FrameValue::Level { value } => format!("l{value}"),
        };
        if !values.insert(key) {
            out.push(problem(
                "frame.frames",
                format!(
                    "the value {} names two frames: a frame is ambiguous",
                    frame.value.words()
                ),
            ));
        }
    }
    if let Some(poster) = &axis.poster {
        if !ids.contains(poster.as_str()) {
            out.push(problem(
                "frame.poster",
                format!("the poster `{poster}` is not a declared frame"),
            ));
        }
    }
    if axis.playback.interval_ms == 0 {
        out.push(problem(
            "frame.playback.interval_ms",
            "a frame is shown for at least a millisecond",
        ));
    }
    let limited = |scale: &Scale| {
        matches!(
            scale,
            Scale::Continuous {
                limits: Some(_),
                ..
            }
        )
    };
    if axis.domains.axes == crate::DomainPolicy::PerFrame
        && (limited(&figure.x) || limited(&figure.y) || figure.z.as_ref().is_some_and(limited))
    {
        out.push(problem(
            "frame.domains.axes",
            "a scale's declared limits hold in every frame: `per_frame` axes would not rescale it",
        ));
    }
    if axis.domains.color == crate::DomainPolicy::PerFrame
        && matches!(
            figure.fill,
            Some(crate::ColorScale::Continuous {
                limits: Some(_),
                ..
            })
        )
    {
        out.push(problem(
            "frame.domains.color",
            "the colour scale's declared limits hold in every frame: a `per_frame` colour would not rescale it",
        ));
    }
    let cap = figure.scene.as_ref().map_or(usize::MAX, |s| s.max_cells);
    for (l, layer) in figure.layers.iter().enumerate() {
        if layer.geom != Geom::Surface {
            continue;
        }
        let Some(column) = &layer.mapping.frame else {
            out.push(problem(
                format!("layers[{l}].mapping.frame"),
                "a surface of a figure with a frame axis maps the frame each row belongs to",
            ));
            continue;
        };
        let (Some(table), Some(x), Some(y)) = (
            layer.table.as_ref().and_then(|t| figure.table(t)),
            &layer.mapping.x,
            &layer.mapping.y,
        ) else {
            continue;
        };
        let Some(c) = table.column(column) else {
            continue;
        };
        if let Some(row) =
            (0..table.rows()).find(|&r| c.values.text_at(r).is_none_or(|v| !ids.contains(v)))
        {
            out.push(problem(
                format!("layers[{l}].mapping.frame"),
                format!(
                    "row {row} names the frame `{}`, which the axis does not declare",
                    c.values.text_at(row).unwrap_or("(none)")
                ),
            ));
            continue;
        }
        let positions = |t: &crate::DataTable| {
            let mut p: Vec<(u64, u64)> = (0..t.rows())
                .filter_map(|r| {
                    Some((
                        t.column(x)?.values.number_at(r)?.to_bits(),
                        t.column(y)?.values.number_at(r)?.to_bits(),
                    ))
                })
                .collect();
            p.sort_unstable();
            p
        };
        let mut first: Option<Vec<(u64, u64)>> = None;
        for frame in &axis.frames {
            let rows = rows_named(table, column, &frame.id);
            if let Some(message) = field_grid_problem(&rows, x, y) {
                out.push(problem(
                    format!("layers[{l}].table"),
                    format!("frame `{}`: {message}", frame.id),
                ));
                continue;
            }
            let here = positions(&rows);
            let count = |k: usize| {
                let mut v: Vec<u64> = here
                    .iter()
                    .map(|p| if k == 0 { p.0 } else { p.1 })
                    .collect();
                v.sort_unstable();
                v.dedup();
                v.len()
            };
            let cells = (count(0) - 1) * (count(1) - 1);
            if cells > cap {
                out.push(problem(
                    format!("layers[{l}].table"),
                    format!(
                        "frame `{}`: {cells} cells where the scene draws at most {cap}: a surface is refused, never decimated",
                        frame.id
                    ),
                ));
            }
            match &first {
                None => first = Some(here),
                Some(grid) if *grid != here => out.push(problem(
                    format!("layers[{l}].table"),
                    format!(
                        "frame `{}` is not on the first frame's grid: every frame has the same positions",
                        frame.id
                    ),
                )),
                Some(_) => {}
            }
        }
    }
    out
}

/// What a 3-D scene needs (issue #361): surface layers and only those, continuous x, y and z
/// scales, no facet or aspect, a camera that sees the whole box, and each surface one complete
/// rectilinear grid no larger than the scene's declared cap.
fn scene_problems(figure: &Figure) -> Vec<FigureProblem> {
    let mut out = Vec::new();
    let surfaces = figure.layers.iter().any(|l| l.geom == Geom::Surface);
    let Some(scene) = &figure.scene else {
        if surfaces {
            out.push(problem(
                "scene",
                "a surface is drawn in a declared scene: the figure's `scene` says how",
            ));
        }
        if figure.z.is_some() {
            out.push(problem(
                "z",
                "`z` is a scene's height scale; the figure has no scene",
            ));
        }
        if figure.frame.is_some() {
            out.push(problem(
                "frame",
                "a frame axis steps a scene; the figure has no scene",
            ));
        }
        return out;
    };
    if !surfaces {
        out.push(problem(
            "scene",
            "a scene draws surface layers; the figure has none",
        ));
    }
    out.extend(frame_problems(figure));
    for (l, layer) in figure.layers.iter().enumerate() {
        let lifted = layer.graph_lift.is_some() && matches!(layer.geom, Geom::Vector | Geom::Point);
        if layer.geom != Geom::Surface && !lifted {
            out.push(problem(
                format!("layers[{l}].geom"),
                format!(
                    "a {} layer is not drawn in a 3-D scene{}",
                    layer.geom.name(),
                    if matches!(layer.geom, Geom::Vector | Geom::Point) {
                        " unless it declares the surface it is lifted onto (`graph_lift`)"
                    } else {
                        ""
                    }
                ),
            ));
        }
    }
    match &figure.z {
        Some(Scale::Continuous { .. }) => {}
        Some(Scale::Discrete { .. }) => {
            out.push(problem("z", "a scene's height scale is continuous"))
        }
        None => out.push(problem(
            "z",
            "a scene draws its heights on the figure's `z` scale",
        )),
    }
    for (axis, scale) in [("x", &figure.x), ("y", &figure.y)] {
        if matches!(scale, Scale::Discrete { .. }) {
            out.push(problem(
                axis,
                format!("a scene's {axis} scale is continuous"),
            ));
        }
    }
    if figure.facet.is_some() {
        out.push(problem("facet", "a scene is one panel: it takes no facet"));
    }
    if figure.aspect.is_some() {
        out.push(problem(
            "aspect",
            "a scene's proportions are its `box_aspect`, not a panel aspect",
        ));
    }
    let camera = &scene.camera;
    for (field, value) in [
        ("azimuth_deg", camera.azimuth_deg),
        ("roll_deg", camera.roll_deg),
    ] {
        if !value.is_finite() {
            out.push(problem(
                format!("scene.camera.{field}"),
                format!("{value} is not a finite angle"),
            ));
        }
    }
    if !(camera.elevation_deg.is_finite() && (-90.0..=90.0).contains(&camera.elevation_deg)) {
        out.push(problem(
            "scene.camera.elevation_deg",
            format!("{} is not in [-90, 90]", camera.elevation_deg),
        ));
    }
    if scene
        .box_aspect
        .iter()
        .any(|a| !(a.is_finite() && *a > 0.0))
    {
        out.push(problem(
            "scene.box_aspect",
            "each of the box's extents is a positive finite number",
        ));
    } else if let crate::Projection::Perspective { distance } = camera.projection {
        let reach = scene.half_diagonal();
        if !(distance.is_finite() && distance > reach) {
            out.push(problem(
                "scene.camera.projection.distance",
                format!(
                    "{distance} box units from the centre puts part of the box behind the eye: it must exceed the box's half-diagonal, {reach}"
                ),
            ));
        }
    }
    if scene.max_cells == 0 {
        out.push(problem(
            "scene.max_cells",
            "a scene draws at least one cell",
        ));
    }
    for (l, layer) in figure.layers.iter().enumerate() {
        if layer.geom != Geom::Surface {
            continue;
        }
        let (Some(table), Some(x), Some(y)) = (
            layer.table.as_ref().and_then(|t| figure.table(t)),
            &layer.mapping.x,
            &layer.mapping.y,
        ) else {
            continue;
        };
        // With a frame axis, each frame's rows are the grid (`frame_problems`).
        if figure.frame.is_some() && layer.mapping.frame.is_some() {
            continue;
        }
        if let Some(message) = field_grid_problem(table, x, y) {
            out.push(problem(format!("layers[{l}].table"), message));
            continue;
        }
        let distinct = |name: &str| {
            let mut v: Vec<u64> = table
                .column(name)
                .map(|c| {
                    (0..table.rows())
                        .filter_map(|r| c.values.number_at(r))
                        .map(f64::to_bits)
                        .collect()
                })
                .unwrap_or_default();
            v.sort_unstable();
            v.dedup();
            v.len()
        };
        let cells = (distinct(x) - 1) * (distinct(y) - 1);
        if cells > scene.max_cells {
            out.push(problem(
                format!("layers[{l}].table"),
                format!(
                    "{cells} cells where the scene draws at most {}: a surface is refused, never decimated",
                    scene.max_cells
                ),
            ));
        }
    }
    out
}

/// What a layer lifted onto a surface's graph must agree on (issue #361): it is a vector or point
/// layer of a scene, names a surface layer, maps what the lift reads, and every row sits exactly
/// on a vertex of that surface, by id, at its x, y, height and frame. A row that does not is
/// refused by name: a glyph is never moved onto the mesh, nor drawn at a height of its own.
fn graph_lift_problems(figure: &Figure) -> Vec<FigureProblem> {
    let mut out = Vec::new();
    for (l, layer) in figure.layers.iter().enumerate() {
        let Some(lift) = &layer.graph_lift else {
            for (aesthetic, column) in [("w", &layer.mapping.w)] {
                if column.is_some() && layer.geom != Geom::Surface {
                    out.push(problem(
                        format!("layers[{l}].mapping.{aesthetic}"),
                        "`w` is a lifted vector's change in height: the layer declares no `graph_lift`",
                    ));
                }
            }
            continue;
        };
        let path = format!("layers[{l}]");
        if figure.scene.is_none() {
            out.push(problem(
                format!("{path}.graph_lift"),
                "a graph lift draws on a scene's surface; the figure has no scene",
            ));
            continue;
        }
        if !matches!(layer.geom, Geom::Vector | Geom::Point) {
            out.push(problem(
                format!("{path}.graph_lift"),
                format!(
                    "a {} layer is not lifted onto a surface: vectors and points are",
                    layer.geom.name()
                ),
            ));
            continue;
        }
        let Some(surface) = figure
            .layers
            .iter()
            .find(|s| s.id == lift.surface && s.geom == Geom::Surface)
        else {
            out.push(problem(
                format!("{path}.graph_lift.surface"),
                format!("`{}` is not a surface layer of the figure", lift.surface),
            ));
            continue;
        };
        if let Some(bias) = lift.bias_px {
            if !(bias.is_finite() && bias > 0.0) {
                out.push(problem(
                    format!("{path}.graph_lift.bias_px"),
                    format!("{bias} is not a lift above the surface: a bias is a positive number of pixels"),
                ));
            }
        }
        let m = &layer.mapping;
        let mut required = vec![("z", &m.z), ("id", &m.id)];
        if layer.geom == Geom::Vector {
            required.push(("w", &m.w));
            if layer
                .vector
                .as_ref()
                .is_some_and(|v| v.kind == crate::VectorKind::Displacement)
            {
                out.push(problem(
                    format!("{path}.graph_lift"),
                    "a displacement ends at another point, whose height the surface's samples would have to supply: it is not lifted as a tangent",
                ));
            }
            if lift.height_derivative.is_none() {
                out.push(problem(
                    format!("{path}.graph_lift.height_derivative"),
                    "a lifted vector says what its height change `w` is",
                ));
            }
        } else if m.w.is_some() {
            out.push(problem(
                format!("{path}.mapping.w"),
                "a lifted point has no change in height to read",
            ));
        }
        if figure.frame.is_some() && m.frame.is_none() {
            required.push(("frame", &m.frame));
        }
        let mut complete = true;
        for (aesthetic, column) in required {
            if column.is_none() {
                complete = false;
                out.push(problem(
                    format!("{path}.mapping.{aesthetic}"),
                    format!("a layer lifted onto a surface maps `{aesthetic}`"),
                ));
            }
        }
        let (Some(table), Some(surface_table)) = (
            layer.table.as_ref().and_then(|t| figure.table(t)),
            surface.table.as_ref().and_then(|t| figure.table(t)),
        ) else {
            continue;
        };
        if !complete || surface.mapping.id.is_none() {
            if surface.mapping.id.is_none() {
                out.push(problem(
                    format!("{path}.graph_lift.surface"),
                    format!(
                        "the surface `{}` maps no id: a lifted row is joined to its vertex by id",
                        surface.id
                    ),
                ));
            }
            continue;
        }
        let column = |t: &'_ crate::DataTable, name: &Option<String>| -> Option<crate::Column> {
            name.as_ref().and_then(|n| t.column(n)).cloned()
        };
        let sm = &surface.mapping;
        let (Some(sid), Some(sx), Some(sy), Some(sz)) = (
            column(surface_table, &sm.id),
            column(surface_table, &sm.x),
            column(surface_table, &sm.y),
            column(surface_table, &sm.z),
        ) else {
            continue;
        };
        let sframe = column(surface_table, &sm.frame);
        let (Some(id), Some(x), Some(y), Some(z)) = (
            column(table, &m.id),
            column(table, &m.x),
            column(table, &m.y),
            column(table, &m.z),
        ) else {
            continue;
        };
        let frame = column(table, &m.frame);
        let mut vertex: BTreeMap<&str, usize> = BTreeMap::new();
        for r in 0..surface_table.rows() {
            if let Some(v) = sid.values.text_at(r) {
                vertex.insert(v, r);
            }
        }
        let bits = |c: &crate::Column, r: usize| c.values.number_at(r).map(f64::to_bits);
        for r in 0..table.rows() {
            let name = id.values.text_at(r).unwrap_or("(none)");
            let Some(&s_row) = vertex.get(name) else {
                out.push(problem(
                    format!("{path}.table"),
                    format!(
                        "row `{name}` names no vertex of the surface `{}`",
                        surface.id
                    ),
                ));
                continue;
            };
            let mut differs = Vec::new();
            if bits(&x, r) != bits(&sx, s_row) || bits(&y, r) != bits(&sy, s_row) {
                differs.push("x, y");
            }
            if bits(&z, r) != bits(&sz, s_row) {
                differs.push("height");
            }
            if let (Some(f), Some(sf)) = (&frame, &sframe) {
                if f.values.text_at(r) != sf.values.text_at(s_row) {
                    differs.push("frame");
                }
            }
            if !differs.is_empty() {
                out.push(problem(
                    format!("{path}.table"),
                    format!(
                        "row `{name}` is not at its vertex of the surface `{}`: it differs in {}",
                        surface.id,
                        differs.join(" and ")
                    ),
                ));
            }
        }
    }
    out
}

/// What a vector layer's declaration and mapping must agree on (issue #363): the columns its
/// kind reads, and that the arrow drawn claims no more than the rows are.
fn vector_problems(
    figure: &Figure,
    layer: &crate::Layer,
    table: &crate::DataTable,
    path: &str,
) -> Vec<FigureProblem> {
    use crate::{Representation, Sense, VectorHead, VectorKind, VectorLength};
    let mut out = Vec::new();
    let Some(vector) = &layer.vector else {
        out.push(problem(
            format!("{path}.vector"),
            "a vector layer says what its rows are",
        ));
        return out;
    };
    let at = format!("{path}.vector");
    let kind = vector.kind.name();
    for (axis, scale) in [("x", &figure.x), ("y", &figure.y)] {
        if matches!(scale, Scale::Discrete { .. }) {
            out.push(problem(
                path,
                format!("a vector layer needs continuous scales; {axis} is discrete"),
            ));
        }
    }
    let m = &layer.mapping;
    let components = [("u", &m.u), ("v", &m.v)];
    let ends = [("xend", &m.xend), ("yend", &m.yend)];
    let (read, unread, what) = if vector.kind == VectorKind::Displacement {
        (ends, components, "its end")
    } else {
        (components, ends, "its components")
    };
    for (aesthetic, column) in read {
        match column {
            None => out.push(problem(
                format!("{path}.mapping.{aesthetic}"),
                format!("a `{kind}` reads {what}: it maps `{aesthetic}`"),
            )),
            Some(column) => {
                if let Some(c) = table.column(column) {
                    if !matches!(c.values, ColumnValues::Number { .. }) {
                        out.push(problem(
                            format!("{path}.mapping.{aesthetic}"),
                            format!(
                                "`{column}` is a {} column; a vector's {aesthetic} is a number",
                                c.values.kind_name()
                            ),
                        ));
                    }
                }
            }
        }
    }
    for (aesthetic, column) in unread {
        if column.is_some() {
            out.push(problem(
                format!("{path}.mapping.{aesthetic}"),
                format!("a `{kind}` reads {what}, never `{aesthetic}`"),
            ));
        }
    }
    if vector.kind == VectorKind::Displacement
        && vector.display.length != (VectorLength::SignedRaw { scale: 1.0 })
    {
        out.push(problem(
            format!("{at}.display.length"),
            "a displacement is drawn from its start to its end: its length is `signed_raw` with scale 1",
        ));
    }
    if vector.kind == VectorKind::Displacement && vector.display.anchor != crate::VectorAnchor::Tail
    {
        out.push(problem(
            format!("{at}.display.anchor"),
            "a displacement starts at its row's (x, y): its anchor is `tail`",
        ));
    }
    match (vector.kind, vector.representation) {
        (VectorKind::Covector, Representation::Tangent) => out.push(problem(
            format!("{at}.representation"),
            "a covector is not a tangent: it is drawn as an arrow only under the declared `identity_chart_euclidean` representation, or raised by a declared metric into a `raised_direction`",
        )),
        (k, Representation::IdentityChartEuclidean) if k != VectorKind::Covector => {
            out.push(problem(
                format!("{at}.representation"),
                format!("`identity_chart_euclidean` is a covector's representation; the rows are a `{kind}`"),
            ));
        }
        _ => {}
    }
    if vector.kind == VectorKind::RaisedDirection {
        if vector.metric.is_none() {
            out.push(problem(
                format!("{at}.metric"),
                "a raised direction names the metric that raised it",
            ));
        }
        if !matches!(vector.sense, Sense::Ascent | Sense::Descent) {
            out.push(problem(
                format!("{at}.sense"),
                "a raised direction is an ascent or a descent direction",
            ));
        }
    }
    if vector.kind == VectorKind::Eigenaxis && vector.sense != Sense::Unsigned {
        out.push(problem(
            format!("{at}.sense"),
            "an eigenaxis has no sign: its sense is `unsigned`",
        ));
    }
    match (vector.sense, vector.display.head) {
        (Sense::Unsigned, VectorHead::Arrow) => out.push(problem(
            format!("{at}.display.head"),
            "an unsigned axis is drawn `headless`: a head would give it a direction",
        )),
        (s, VectorHead::Headless) if s != Sense::Unsigned => out.push(problem(
            format!("{at}.display.head"),
            format!(
                "a `{}` vector is drawn with its head: `headless` is an unsigned axis's",
                s.name()
            ),
        )),
        _ => {}
    }
    if vector.axes.len() != 2 {
        out.push(problem(
            format!("{at}.axes"),
            format!(
                "{} coordinates named for the two plotted axes",
                vector.axes.len()
            ),
        ));
    }
    if let Some(scales) = &vector.reference_scales {
        if scales.len() != 2 || scales.iter().any(|s| !(s.is_finite() && *s > 0.0)) {
            out.push(problem(
                format!("{at}.reference_scales"),
                "one positive finite scale for each plotted coordinate",
            ));
        }
    }
    let (field, length) = match &vector.display.length {
        VectorLength::SignedRaw { scale } => ("scale", *scale),
        VectorLength::DirectionOnly { length_px } | VectorLength::FixedLength { length_px } => {
            ("length_px", *length_px)
        }
    };
    if !(length.is_finite() && length > 0.0) {
        out.push(problem(
            format!("{at}.display.length.{field}"),
            format!("{length} is not a positive finite number"),
        ));
    }
    let head = vector.display.head_px;
    if !(head.is_finite() && head >= 0.0) {
        out.push(problem(
            format!("{at}.display.head_px"),
            format!("{head} is not a finite number of pixels"),
        ));
    }
    if let Some(magnitude) = &vector.magnitude {
        match table.column(&magnitude.column) {
            None => out.push(problem(
                format!("{at}.magnitude.column"),
                format!("table `{}` has no column `{}`", table.id, magnitude.column),
            )),
            Some(c) if !matches!(c.values, ColumnValues::Number { .. }) => out.push(problem(
                format!("{at}.magnitude.column"),
                format!(
                    "`{}` is a {} column; a magnitude is a number",
                    magnitude.column,
                    c.values.kind_name()
                ),
            )),
            Some(_) => {}
        }
    }
    out
}

/// Why the `x`/`y` columns of a field's table are not one complete rectilinear grid, if they are
/// not: every coordinate finite, at least two distinct values on each axis, and each pair of them
/// exactly once.
pub fn field_grid_problem(table: &crate::DataTable, x: &str, y: &str) -> Option<String> {
    let (Some(xc), Some(yc)) = (table.column(x), table.column(y)) else {
        return None;
    };
    let mut pairs = Vec::with_capacity(table.rows());
    for r in 0..table.rows() {
        match (xc.values.number_at(r), yc.values.number_at(r)) {
            (Some(a), Some(b)) if a.is_finite() && b.is_finite() => pairs.push((a, b)),
            _ => return Some(format!("row {r} has no finite position")),
        }
    }
    let distinct = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.dedup();
        v
    };
    let xs = distinct(pairs.iter().map(|p| p.0).collect());
    let ys = distinct(pairs.iter().map(|p| p.1).collect());
    if xs.len() < 2 || ys.len() < 2 {
        return Some(format!(
            "{} distinct x and {} distinct y: a grid has at least two on each axis",
            xs.len(),
            ys.len()
        ));
    }
    let mut seen = BTreeSet::new();
    for (a, b) in &pairs {
        if !seen.insert((a.to_bits(), b.to_bits())) {
            return Some(format!("the vertex ({a}, {b}) appears twice"));
        }
    }
    if pairs.len() != xs.len() * ys.len() {
        return Some(format!(
            "{} vertices on {} x and {} y: an irregular or scattered table is not a rectilinear grid",
            pairs.len(),
            xs.len(),
            ys.len()
        ));
    }
    None
}

/// Why a scale's own number format is not usable, if it is not.
fn number_problems(path: &str, numbers: Option<&crate::NumberFormat>) -> Vec<FigureProblem> {
    numbers
        .into_iter()
        .flat_map(crate::NumberFormat::problems)
        .map(|p| problem(format!("{path}.numbers"), p))
        .collect()
}

/// Why a continuous fill scale's declared values are not usable, if they are not.
fn color_scale_problems(scale: &crate::ColorScale) -> Vec<FigureProblem> {
    let mut out = Vec::new();
    let crate::ColorScale::Continuous {
        limits,
        midpoint,
        transform,
        breaks,
        steps,
        numbers,
        ..
    } = scale
    else {
        return out;
    };
    out.extend(number_problems("fill", numbers.as_ref()));
    let in_domain = |v: f64| transform.apply(v).is_some();
    if let Some([a, b]) = limits {
        if *transform != crate::Transform::Linear && !(in_domain(*a) && in_domain(*b)) {
            out.push(problem(
                "fill.limits",
                format!("[{a}, {b}] is not inside the transform's domain"),
            ));
        }
    }
    if let Some(m) = midpoint {
        if *transform != crate::Transform::Linear && !in_domain(*m) {
            out.push(problem(
                "fill.midpoint",
                format!("{m} is not inside the transform's domain"),
            ));
        }
    }
    for (field, values, least) in [("breaks", breaks, 1usize), ("steps", steps, 2usize)] {
        let Some(values) = values else { continue };
        if values.len() < least {
            out.push(problem(
                format!("fill.{field}"),
                format!("needs at least {least} values"),
            ));
        }
        if let Some(v) = values.iter().find(|v| !in_domain(**v)) {
            out.push(problem(
                format!("fill.{field}"),
                format!("{v} is not a finite value inside the transform's domain"),
            ));
        }
        if values
            .windows(2)
            .any(|w| w[0].partial_cmp(&w[1]) != Some(std::cmp::Ordering::Less))
        {
            out.push(problem(
                format!("fill.{field}"),
                "values are not strictly increasing",
            ));
        }
    }
    out
}

/// What a declared aspect needs (issue #360): two continuous scales on one transform, so a unit
/// of each is the same kind of length, and one domain shared by every panel.
fn aspect_problems(figure: &crate::Figure, aspect: crate::Aspect) -> Vec<FigureProblem> {
    let mut out = Vec::new();
    let path = "aspect";
    let name = aspect.name();
    for (axis, scale) in [("x", &figure.x), ("y", &figure.y)] {
        if matches!(scale, Scale::Discrete { .. }) {
            out.push(problem(
                path,
                format!("an `{name}` aspect needs continuous scales; {axis} is discrete"),
            ));
        }
    }
    if let (Scale::Continuous { .. }, Scale::Continuous { .. }) = (&figure.x, &figure.y) {
        let (tx, ty) = (figure.x.transform(), figure.y.transform());
        if tx != ty {
            out.push(problem(
                path,
                format!(
                    "an `{name}` aspect holds a unit of x to a unit of y; x is on a {} scale and y on a {} one",
                    transform_word(tx),
                    transform_word(ty)
                ),
            ));
        }
    }
    if let Some(facet) = &figure.facet {
        if facet.scales() != crate::FacetScales::Fixed {
            out.push(problem(
                path,
                format!(
                    "an `{name}` aspect needs one domain in every panel; the facet's scales are free"
                ),
            ));
        }
    }
    out
}

fn transform_word(t: crate::Transform) -> &'static str {
    match t {
        crate::Transform::Linear => "linear",
        crate::Transform::Log10 => "log10",
        crate::Transform::Sqrt => "sqrt",
    }
}

impl Figure {
    /// Every problem with the figure; empty when it is well formed. `supported` lists the
    /// extension capabilities the reader knows.
    pub fn problems(&self, supported: &[&str]) -> Vec<FigureProblem> {
        let mut out = Vec::new();
        if self.schema_version != PLOT_SPEC_SCHEMA {
            out.push(problem(
                "schema_version",
                format!("expected {PLOT_SPEC_SCHEMA}, found {}", self.schema_version),
            ));
        }
        let mut tables = BTreeSet::new();
        for (t, table) in self.tables.iter().enumerate() {
            let path = format!("tables[{t}]");
            if !tables.insert(table.id.as_str()) {
                out.push(problem(&path, format!("duplicate table id `{}`", table.id)));
            }
            let rows = table.rows();
            let mut names = BTreeSet::new();
            for (c, column) in table.columns.iter().enumerate() {
                let cpath = format!("{path}.columns[{c}]");
                if !names.insert(column.name.as_str()) {
                    out.push(problem(
                        &cpath,
                        format!("duplicate column `{}`", column.name),
                    ));
                }
                if column.values.len() != rows {
                    out.push(problem(
                        &cpath,
                        format!(
                            "column `{}` has {} rows where the table has {rows}",
                            column.name,
                            column.values.len()
                        ),
                    ));
                }
                if let ColumnValues::Category { levels, codes } = &column.values {
                    if let Some(code) = codes
                        .iter()
                        .flatten()
                        .find(|&&c| c as usize >= levels.len())
                    {
                        out.push(problem(
                            &cpath,
                            format!("code {code} has no level (there are {})", levels.len()),
                        ));
                    }
                }
            }
        }
        let mut layers = BTreeSet::new();
        for (l, layer) in self.layers.iter().enumerate() {
            let path = format!("layers[{l}]");
            if !layers.insert(layer.id.as_str()) {
                out.push(problem(&path, format!("duplicate layer id `{}`", layer.id)));
            }
            if let Geom::Reference { line } = &layer.geom {
                if layer.table.is_some() {
                    out.push(problem(&path, "a reference line reads no table"));
                }
                if let crate::ReferenceLine::VerticalBand { from, to } = line {
                    if from.partial_cmp(to) != Some(std::cmp::Ordering::Less) {
                        out.push(problem(&path, format!("the band [{from}, {to}] is empty")));
                    }
                }
                continue;
            }
            let Some(table_id) = &layer.table else {
                out.push(problem(
                    &path,
                    format!("a {} layer needs a table", layer.geom.name()),
                ));
                continue;
            };
            let Some(table) = self.table(table_id) else {
                out.push(problem(&path, format!("no table `{table_id}`")));
                continue;
            };
            let mapped = layer.mapping.columns();
            for need in required_aesthetics(&layer.geom) {
                if !mapped.iter().any(|(k, _)| k == need) {
                    out.push(problem(
                        format!("{path}.mapping.{need}"),
                        format!("a {} layer maps `{need}`", layer.geom.name()),
                    ));
                }
            }
            for (aesthetic, column) in mapped {
                let Some(c) = table.column(column) else {
                    out.push(problem(
                        format!("{path}.mapping.{aesthetic}"),
                        format!("table `{table_id}` has no column `{column}`"),
                    ));
                    continue;
                };
                if matches!(aesthetic, "x_offset" | "y_offset")
                    && !matches!(c.values, ColumnValues::Number { .. })
                {
                    out.push(problem(
                        format!("{path}.mapping.{aesthetic}"),
                        format!(
                            "`{column}` is a {} column; an offset is a number",
                            c.values.kind_name()
                        ),
                    ));
                }
                if aesthetic == "fill" {
                    match (&self.fill, &c.values) {
                        (None, _) => out.push(problem(
                            format!("{path}.mapping.fill"),
                            "a fill is mapped, so the figure declares its fill scale",
                        )),
                        (
                            Some(crate::ColorScale::Continuous { .. }),
                            ColumnValues::Number { .. },
                        ) => {}
                        (Some(crate::ColorScale::Discrete { levels, .. }), values)
                            if !matches!(values, ColumnValues::Number { .. }) =>
                        {
                            if let Some(row) = (0..values.len()).find(|&r| {
                                values
                                    .text_at(r)
                                    .is_some_and(|v| !levels.iter().any(|l| l == v))
                            }) {
                                out.push(problem(
                                    format!("{path}.mapping.fill"),
                                    format!(
                                        "`{}` (row {row}) is not a level of the fill scale",
                                        values.text_at(row).unwrap_or_default()
                                    ),
                                ));
                            }
                        }
                        (Some(_), values) => out.push(problem(
                            format!("{path}.mapping.fill"),
                            format!(
                                "`{column}` is a {} column on the wrong kind of fill scale",
                                values.kind_name()
                            ),
                        )),
                    }
                }
                if aesthetic == "z" && !matches!(c.values, ColumnValues::Number { .. }) {
                    out.push(problem(
                        format!("{path}.mapping.z"),
                        format!(
                            "`{column}` is a {} column; a height is a number",
                            c.values.kind_name()
                        ),
                    ));
                }
                let scale = match aesthetic {
                    "x" | "xmin" | "xmax" | "xend" => Some(&self.x),
                    "y" | "ymin" | "ymax" | "yend" => Some(&self.y),
                    _ => None,
                };
                match (scale, &c.values) {
                    (Some(Scale::Continuous { .. }), ColumnValues::Number { .. }) => {}
                    (Some(Scale::Continuous { .. }), other) => out.push(problem(
                        format!("{path}.mapping.{aesthetic}"),
                        format!(
                            "`{column}` is a {} column on a continuous scale",
                            other.kind_name()
                        ),
                    )),
                    (Some(Scale::Discrete { levels, .. }), values) => {
                        if matches!(values, ColumnValues::Number { .. }) {
                            out.push(problem(
                                format!("{path}.mapping.{aesthetic}"),
                                format!("`{column}` is a number column on a discrete scale"),
                            ));
                        } else if let Some(row) = (0..values.len()).find(|&r| {
                            values
                                .text_at(r)
                                .is_some_and(|v| !levels.iter().any(|l| l == v))
                        }) {
                            out.push(problem(
                                format!("{path}.mapping.{aesthetic}"),
                                format!(
                                    "`{}` (row {row}) is not a level of the scale",
                                    values.text_at(row).unwrap_or_default()
                                ),
                            ));
                        }
                    }
                    (None, _) => {}
                }
            }
            if let Geom::Field { strip_height, .. } = &layer.geom {
                if !(strip_height.is_finite() && *strip_height > 0.0) {
                    out.push(problem(
                        format!("{path}.geom.strip_height"),
                        format!("{strip_height} is not a positive number of pixels"),
                    ));
                }
                if !matches!(self.fill, Some(crate::ColorScale::Continuous { .. })) {
                    out.push(problem(
                        format!("{path}.geom"),
                        "a field is coloured on a continuous fill scale",
                    ));
                }
                if let (Some(x), Some(y)) = (&layer.mapping.x, &layer.mapping.y) {
                    if let Some(message) = field_grid_problem(table, x, y) {
                        out.push(problem(format!("{path}.table"), message));
                    }
                }
            }
            if layer.geom == Geom::Vector {
                out.extend(vector_problems(self, layer, table, &path));
            } else if layer.vector.is_some() {
                out.push(problem(
                    format!("{path}.vector"),
                    format!("a {} layer is not a vector layer", layer.geom.name()),
                ));
            }
            if layer.tiled && !(layer.geom == Geom::Polygon && layer.mapping.fill.is_some()) {
                out.push(problem(
                    format!("{path}.tiled"),
                    "only a polygon layer with a mapped fill tiles regions",
                ));
            }
            let ranged = layer.mapping.has_interval()
                && !matches!(layer.geom, Geom::Rect | Geom::Segment | Geom::Vector);
            if layer.geom == Geom::ErrorBar
                && !(layer.mapping.xmin.is_some() && layer.mapping.xmax.is_some()
                    || layer.mapping.ymin.is_some() && layer.mapping.ymax.is_some())
            {
                out.push(problem(
                    format!("{path}.mapping"),
                    "an error bar maps `xmin` and `xmax`, or `ymin` and `ymax`",
                ));
            }
            if let Some(parent) = &layer.attached_to {
                if self.layer(parent).is_none() {
                    out.push(problem(
                        format!("{path}.attached_to"),
                        format!("no layer `{parent}`"),
                    ));
                }
            }
            if (ranged || matches!(layer.geom, Geom::Ribbon | Geom::ErrorBar))
                && layer.interval.is_none()
            {
                out.push(problem(
                    format!("{path}.interval"),
                    "an interval is drawn, so the layer says what it is",
                ));
            }
            for (field, value) in [
                ("opacity", layer.opacity),
                ("outline_opacity", layer.outline_opacity),
            ] {
                if let Some(o) = value {
                    if !(0.0..=1.0).contains(&o) {
                        out.push(problem(
                            format!("{path}.{field}"),
                            format!("{o} is not in [0, 1]"),
                        ));
                    }
                }
            }
            if layer.opacity == Some(0.0) && layer.outline_opacity == Some(0.0) {
                out.push(problem(
                    &path,
                    "a fill and an outline both fully transparent draw nothing",
                ));
            }
            if layer.opacity == Some(0.0) && !layer.geom.is_region() {
                out.push(problem(
                    format!("{path}.opacity"),
                    "a mark that is not a filled region has nothing but its stroke: fully transparent, it draws nothing",
                ));
            }
            if layer.occlude && layer.opacity == Some(0.0) {
                out.push(problem(
                    &path,
                    "an occluding layer paints its fill: it takes no transparent one",
                ));
            }
            if let Some(level) = layer.interval.as_ref().and_then(|i| i.level) {
                if !(level > 0.0 && level < 1.0) {
                    out.push(problem(
                        format!("{path}.interval.level"),
                        format!("{level} is not in (0, 1)"),
                    ));
                }
            }
        }
        if let Some(facet) = &self.facet {
            for variable in facet.variables() {
                let carried = self
                    .tables
                    .iter()
                    .filter_map(|t| t.column(&variable.column))
                    .collect::<Vec<_>>();
                if carried.is_empty() {
                    out.push(problem(
                        "facet",
                        format!("no table carries the facet column `{}`", variable.column),
                    ));
                }
                for column in carried {
                    if matches!(column.values, ColumnValues::Number { .. }) {
                        out.push(problem(
                            "facet",
                            format!("the facet column `{}` is a number column", variable.column),
                        ));
                    }
                    for r in 0..column.values.len() {
                        if let Some(v) = column.values.text_at(r) {
                            if !variable.levels.iter().any(|l| l == v) {
                                out.push(problem(
                                    "facet",
                                    format!(
                                        "`{v}` of `{}` is not one of the facet's levels",
                                        variable.column
                                    ),
                                ));
                                break;
                            }
                        }
                    }
                }
            }
            if let crate::Facet::Wrap { columns, .. } = facet {
                if *columns == 0 {
                    out.push(problem("facet.columns", "a wrap needs at least one column"));
                }
            }
        }
        if let Some(scale) = &self.fill {
            out.extend(color_scale_problems(scale));
        }
        for (axis, scale) in [
            ("x", Some(&self.x)),
            ("y", Some(&self.y)),
            ("z", self.z.as_ref()),
        ] {
            out.extend(number_problems(axis, scale.and_then(Scale::numbers)));
        }
        if let Some(aspect) = self.aspect {
            if self.scene.is_none() {
                out.extend(aspect_problems(self, aspect));
            }
        }
        out.extend(scene_problems(self));
        out.extend(graph_lift_problems(self));
        for capability in self.unsupported_extensions(supported) {
            out.push(problem(
                "extensions",
                format!("the required capability `{capability}` is not supported by this reader"),
            ));
        }
        out
    }
}
