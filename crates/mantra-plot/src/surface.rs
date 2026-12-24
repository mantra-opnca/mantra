//! Surfaces (issue #361; `docs/plotting.md`, "Surfaces"): a quantity over one complete
//! rectilinear grid drawn as a height in a declared box.
//!
//! A [`SurfaceGridSource`] offers the grid's samples, each with a typed state, the axes with the
//! exact quantity's name, and where it came from. [`surface`] writes every sample to one table and
//! draws the finite heights as a surface layer (a sample without one is a hole: never filled), and
//! writes the counts and reasons as notes. It refuses an irregular or scattered set of samples by
//! name, and computes no extremum, interpolates nothing and evaluates nothing.

use crate::{
    builder, field_grid_problem, ColorScale, Column, ColumnRole, DataTable, Figure, FrameAxis,
    FrameDomains, Geom, Layer, Mapping, PaletteKind, Playback, Scale, Scene3d, SeriesRole,
    SourceRef,
};
use std::collections::BTreeMap;

/// What one grid sample is.
#[derive(Debug, Clone, PartialEq)]
pub enum SampleState {
    /// A finite value.
    Finite(f64),
    /// The source holds no value and gives no reason.
    Missing,
    Failed(String),
    Excluded(String),
    OutOfBounds(String),
}

impl SampleState {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Finite(_) => "finite",
            Self::Missing => "missing",
            Self::Failed(_) => "failed",
            Self::Excluded(_) => "excluded",
            Self::OutOfBounds(_) => "out_of_bounds",
        }
    }

    pub fn reason(&self) -> Option<&str> {
        match self {
            Self::Finite(_) | Self::Missing => None,
            Self::Failed(r) | Self::Excluded(r) | Self::OutOfBounds(r) => Some(r),
        }
    }

    pub fn value(&self) -> Option<f64> {
        match self {
            Self::Finite(v) => Some(*v),
            _ => None,
        }
    }
}

const STATES: [&str; 5] = ["finite", "missing", "failed", "excluded", "out_of_bounds"];

/// One sample of the grid.
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceSample {
    /// Stable in the source.
    pub id: String,
    pub x: f64,
    pub y: f64,
    pub state: SampleState,
    /// The source's own word for the sample's state, where it has a finer one (`profile_at_bound`).
    pub producer_state: Option<String>,
    /// The frame the sample belongs to, where the source has a frame axis.
    pub frame: Option<String>,
}

/// The axes of a surface and what its height is.
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceAxes {
    pub x: Scale,
    pub y: Scale,
    pub z: Scale,
    /// The exact quantity the height is (`laplace_continuous_observed_nll`): never a bare
    /// "likelihood".
    pub quantity: String,
    /// The objective, law or criterion behind it, by its own name.
    pub objective: Option<String>,
}

/// A result that offers a quantity on a complete rectilinear grid.
pub trait SurfaceGridSource {
    fn axes(&self) -> SurfaceAxes;
    fn samples(&self) -> Vec<SurfaceSample>;
    fn notes(&self) -> Vec<String> {
        Vec::new()
    }
    fn source(&self) -> Option<SourceRef> {
        None
    }
    /// A fourth coordinate the samples are repeated over (issue #361): its declared, ordered
    /// frames, each sample naming its own.
    fn frame(&self) -> Option<FrameAxis> {
        None
    }
}

/// How a surface is drawn.
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceRequest {
    pub scene: Scene3d,
    pub palette: PaletteKind,
    /// The colour scale's limits; absent is the finite heights' range.
    pub color_limits: Option<[f64; 2]>,
    pub midpoint: Option<f64>,
    /// Where the source has a frame axis: the frame shown first and statically (absent: the
    /// first), how the domains are set across frames, and how a view plays them.
    pub poster: Option<String>,
    pub domains: FrameDomains,
    pub playback: Playback,
}

impl Default for SurfaceRequest {
    fn default() -> Self {
        Self {
            scene: Scene3d::default(),
            palette: PaletteKind::Sequential,
            color_limits: None,
            midpoint: None,
            poster: None,
            domains: FrameDomains::default(),
            playback: Playback::default(),
        }
    }
}

/// A figure of the source's surface in a scene.
pub fn surface(
    title: &str,
    source: &dyn SurfaceGridSource,
    request: &SurfaceRequest,
) -> Result<Figure, String> {
    let axes = source.axes();
    let frame_axis = source.frame();
    let mut samples = source.samples();
    // In the frames' declared order, then by position.
    let order = |s: &SurfaceSample| {
        frame_axis.as_ref().map_or(0, |axis| {
            axis.frames
                .iter()
                .position(|f| Some(&f.id) == s.frame.as_ref())
                .unwrap_or(usize::MAX)
        })
    };
    samples.sort_by(|a, b| {
        order(a)
            .cmp(&order(b))
            .then(a.y.total_cmp(&b.y))
            .then(a.x.total_cmp(&b.x))
    });
    match &frame_axis {
        Some(axis) => {
            if let Some(s) = samples.iter().find(|s| {
                s.frame
                    .as_ref()
                    .is_none_or(|f| !axis.frames.iter().any(|d| &d.id == f))
            }) {
                return Err(format!(
                    "the sample `{}` names {}, not a declared frame",
                    s.id,
                    s.frame
                        .as_ref()
                        .map_or("no frame".to_string(), |f| format!("the frame `{f}`"))
                ));
            }
        }
        None => {
            if let Some(s) = samples.iter().find(|s| s.frame.is_some()) {
                return Err(format!(
                    "the sample `{}` names a frame; the source declares no frame axis",
                    s.id
                ));
            }
        }
    }
    let mut ids: Vec<&str> = samples.iter().map(|s| s.id.as_str()).collect();
    ids.sort_unstable();
    if let Some(pair) = ids.windows(2).find(|w| w[0] == w[1]) {
        return Err(format!("the sample id `{}` is supplied twice", pair[0]));
    }
    for s in &samples {
        if let SampleState::Finite(v) = s.state {
            if !v.is_finite() {
                return Err(format!(
                    "the sample `{}` is `finite` with the value {v}: a non-finite value is a state, not a number",
                    s.id
                ));
            }
        }
    }
    let table = DataTable::new("samples")
        .with(Column::text(
            "id",
            ColumnRole::SourceRow,
            samples.iter().map(|s| Some(s.id.clone())).collect(),
        ))
        .with(Column::finite("x", samples.iter().map(|s| s.x)))
        .with(Column::finite("y", samples.iter().map(|s| s.y)))
        .with(Column::number(
            "z",
            samples.iter().map(|s| s.state.value()).collect(),
        ))
        .with(Column::category(
            "state",
            STATES.iter().map(|s| s.to_string()).collect(),
            samples
                .iter()
                .map(|s| {
                    STATES
                        .iter()
                        .position(|n| *n == s.state.name())
                        .map(|i| i as u32)
                })
                .collect(),
        ))
        .with(Column::text(
            "reason",
            ColumnRole::Label,
            samples
                .iter()
                .map(|s| s.state.reason().map(ToString::to_string))
                .collect(),
        ))
        .with(Column::text(
            "producer_state",
            ColumnRole::Label,
            samples.iter().map(|s| s.producer_state.clone()).collect(),
        ));
    let table = match &frame_axis {
        Some(_) => table.with(Column::text(
            "frame",
            ColumnRole::Value,
            samples.iter().map(|s| s.frame.clone()).collect(),
        )),
        None => table,
    };
    // One complete rectilinear grid, or refused by name: never a scattered set drawn as one. With
    // a frame axis, each frame's (checked below with the figure).
    if frame_axis.is_none() {
        if let Some(problem) = field_grid_problem(&table, "x", "y") {
            return Err(format!("the samples are not one complete grid: {problem}"));
        }
    }
    let distinct = |v: Vec<f64>| {
        let mut v: Vec<u64> = v.into_iter().map(f64::to_bits).collect();
        v.sort_unstable();
        v.dedup();
        v.len()
    };
    let nx = distinct(samples.iter().map(|s| s.x).collect());
    let ny = distinct(samples.iter().map(|s| s.y).collect());
    let cells = nx.saturating_sub(1) * ny.saturating_sub(1);
    if frame_axis.is_none() && cells > request.scene.max_cells {
        return Err(format!(
            "the surface has {cells} cells; the scene draws at most {} (`max_cells`): a surface is never decimated",
            request.scene.max_cells
        ));
    }
    let mut figure = Figure::new(title, axes.x, axes.y);
    builder::stamp(&mut figure, "surface");
    figure.tables.push(table);
    let mut layer = Layer::new(
        "surface",
        axes.quantity.clone(),
        SeriesRole::Distribution,
        Geom::Surface,
    );
    layer.table = Some("samples".into());
    layer.mapping = Mapping {
        z: Some("z".into()),
        fill: Some("z".into()),
        id: Some("id".into()),
        frame: frame_axis.as_ref().map(|_| "frame".to_string()),
        ..Mapping::xy("x", "y")
    };
    figure.layers.push(layer);
    figure.fill = Some(ColorScale::Continuous {
        label: axes.z.label().to_string(),
        unit: axes.z.unit().map(str::to_string),
        palette: request.palette,
        limits: request.color_limits,
        midpoint: request.midpoint,
        transform: axes.z.transform(),
        breaks: None,
        steps: None,
        out_of_range: None,
        numbers: None,
    });
    figure.z = Some(axes.z);
    figure.scene = Some(request.scene.clone());
    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for s in &samples {
        *counts.entry(s.state.name()).or_default() += 1;
    }
    let finite = counts.get("finite").copied().unwrap_or(0);
    let mut line = match &frame_axis {
        None => format!(
            "{}: {} samples on a {nx} x {ny} grid ({cells} cells), {finite} finite",
            axes.quantity,
            samples.len(),
        ),
        Some(axis) => format!(
            "{}: {} samples in {} frames of {}, {finite} finite",
            axes.quantity,
            samples.len(),
            axis.frames.len(),
            axis.label,
        ),
    };
    for state in STATES.iter().skip(1) {
        if let Some(n) = counts.get(state) {
            line.push_str(&format!("; {n} {}", state.replace('_', " ")));
        }
    }
    figure.notes.push(line);
    if finite < samples.len() {
        figure.notes.push(
            "a sample without a finite value is a hole: every triangle touching it is left undrawn, and nothing is filled in"
                .into(),
        );
    }
    for s in samples
        .iter()
        .filter(|s| s.state.reason().is_some())
        .take(3)
    {
        figure.notes.push(format!(
            "`{}` {}: {}",
            s.id,
            s.state.name().replace('_', " "),
            s.state.reason().unwrap_or_default()
        ));
    }
    figure.notes.extend(source.notes());
    figure.provenance.sources.extend(source.source());
    figure.provenance.objective = axes.objective;
    if let Some(mut axis) = frame_axis {
        axis.poster = request.poster.clone();
        axis.domains = request.domains;
        axis.playback = request.playback;
        figure.frame = Some(axis);
        // Each frame one complete grid on the first frame's positions, within the cap: the
        // figure's own rules, refused by name.
        let problems = figure.problems(&[]);
        if !problems.is_empty() {
            return Err(problems
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; "));
        }
    }
    Ok(figure)
}
