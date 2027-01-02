//! `mantra plot` (issue #87, `docs/plotting.md`): build a `mantra.plot-spec/v1alpha2` figure from
//! a run artifact, check or migrate one, and draw one as SVG or PNG. A builder reads a verified
//! run bundle (or the standalone report a command wrote with `--output`) and writes a figure;
//! `render` reads a figure and a theme and writes the image and a rendering record.

use super::{Ctx, Exit};
use anyhow::{anyhow, bail, Context, Result};
use clap::{Subcommand, ValueEnum};
use mantra_api::data::CanonicalEventDocument;
use mantra_api::engine::diagnostics::PopulationDiagnostics;
use mantra_api::engine::output_trace::OutputTraceReport;
use mantra_api::engine::SimulationReport;
use mantra_api::fit::uncertainty::ParameterUncertaintyReport as UncertaintyReport;
use mantra_api::interop::bundle::{self, RunBundleManifest};
use mantra_api::model::CoordinateTarget;
use mantra_api::plot::diagnostics::{PredictionKind, ResidualAxis, ResidualKind};
use mantra_api::plot::theme::{resolve, Theme};
use mantra_api::plot::{self, BuilderId, Figure, RenderFormat, RenderRecord, Scale, SourceRef};
use mantra_api::plot_render::{self, RenderSettings};
use std::fs;
use std::path::{Path, PathBuf};

#[path = "covariate_plot_cli.rs"]
pub mod covariates;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Against {
    Time,
    Prediction,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum IntervalScaleArg {
    Natural,
    Chart,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum RidgeFillArg {
    Occlude,
    Translucent,
    Transparent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SimulatedValues {
    Observations,
    Predictions,
}

impl From<SimulatedValues> for plot::simulation::SampledValue {
    fn from(values: SimulatedValues) -> Self {
        match values {
            SimulatedValues::Observations => Self::Observations,
            SimulatedValues::Predictions => Self::Predictions,
        }
    }
}

/// What `plot posterior-trace` draws of each draw (issue #487).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DrawTransformArg {
    /// The number the sampler stepped in.
    Identity,
    /// The model's own number, by the coordinate's declared inverse.
    Natural,
    /// The exponential, whatever the coordinate is.
    Exp,
}

/// Where `plot observations` takes its prediction curves from (issue #327).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CurveSource {
    /// The predictions at the records of a diagnostics report, joined by lines (one subject).
    Record,
    /// Sampled output traces (`--trace`): residual-free curves at declared probe times.
    Trace,
}

/// A prediction curve of an observation–prediction profile, by its latent context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CurveArg {
    /// From a `conditional_modes` trace: the fitted package at the fit's modes.
    Individual,
    /// From a `typical_for_subject` trace: the fitted package, every random effect zero.
    Typical,
}

impl From<CurveArg> for plot::profiles::Curve {
    fn from(curve: CurveArg) -> Self {
        match curve {
            CurveArg::Individual => Self::Individual,
            CurveArg::Typical => Self::Typical,
        }
    }
}

/// How a curve is drawn against a non-time x that is not monotone within a segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum XPathArg {
    /// Refuse it by name.
    Refuse,
    /// A path joined in time order.
    TimeOrdered,
    /// Points, joined by nothing.
    Points,
}

impl From<XPathArg> for plot::profiles::XPath {
    fn from(path: XPathArg) -> Self {
        match path {
            XPathArg::Refuse => Self::Refuse,
            XPathArg::TimeOrdered => Self::TimeOrdered,
            XPathArg::Points => Self::Points,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum NcaView {
    /// The replicates' population statistic against the observed one.
    Statistics,
    /// Each observed profile's percentile among its own simulations.
    Percentiles,
}

/// How a figure shows the groups it splits by (endpoints, strata, sources, effects).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum LayoutArg {
    /// One panel per group.
    Panels,
    /// Every group in one panel, each in its own colour.
    Overlay,
}

/// The scale of a VPC's y axis (issue #395).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum YScaleArg {
    Linear,
    /// Base-10 logarithmic: a value at or below zero is not drawn, and is counted in a note.
    Log10,
}

impl From<LayoutArg> for plot::GroupLayout {
    fn from(layout: LayoutArg) -> Self {
        match layout {
            LayoutArg::Panels => Self::Panels,
            LayoutArg::Overlay => Self::Overlay,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum EffectView {
    /// Each effect's estimates as a density histogram with the prior N(0, omega) over it (and
    /// the SHASH density the diagnostic fitted, where it fitted one).
    Distribution,
    /// The omega-standardized estimates against standard-normal quantiles.
    Qq,
    /// The estimates against a declared baseline covariate (`--covariate`).
    Covariate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum EffectLevel {
    /// Subject-level effects (etas).
    Subject,
    /// Occasion-level effects (kappas), pooled per effect across occasions.
    Occasion,
    /// Group-level effects (group kappas), one per group.
    Group,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ComparisonViewArg {
    /// Every candidate's estimates beside the reference's.
    Estimates,
    /// Every run's metric spectrum.
    Spectrum,
    /// One candidate's subject (or group) terms against the reference's.
    Subjects,
}

/// How `plot slice` draws a surface over two coordinates (issue #351).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SurfaceViewArg {
    /// A tile per grid point, centred on it, coloured by its value.
    Tiles,
    /// Isolines coloured by their level.
    Contours,
    /// Filled bands between consecutive levels, holes kept.
    FilledContours,
    /// The tiles, unchanged, with isolines over them.
    TilesContours,
    /// A bilinear colour field between the grid's vertices with isolines over it.
    GradientContours,
}

impl From<SurfaceViewArg> for plot::contour::SurfaceView {
    fn from(view: SurfaceViewArg) -> Self {
        match view {
            SurfaceViewArg::Tiles => Self::Tiles,
            SurfaceViewArg::Contours => Self::Contours,
            SurfaceViewArg::FilledContours => Self::FilledContours,
            SurfaceViewArg::TilesContours => Self::TilesContours,
            SurfaceViewArg::GradientContours => Self::GradientContours,
        }
    }
}

/// Which vectors of a report `plot vectors` draws (issue #363).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum VectorSourceArg {
    /// A surface exploration's retained differentials (its `gradient_activity` summary):
    /// covectors, drawn only under `--representation` or raised by `--metric`.
    Gradients,
    /// A surface exploration's Fisher-radial audit directions: tangents at the anchor.
    Radial,
    /// A geometry report's geodesic initial tangents: signed, of unit metric norm.
    Tangents,
    /// The same tangents on the natural scale, which the report forms by a central
    /// difference: an approximation, labelled as one.
    NaturalTangents,
    /// A geometry report's weak-direction probe steps: finite displacements.
    Displacements,
    /// A geometry report's eigendirections: headless axes.
    Eigenaxes,
}

/// The declared stand-in a covector is drawn under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum RepresentationArg {
    /// The differential's components read in the chart as if it were Euclidean: a picture of
    /// the components, valid in this chart only and never a gradient.
    IdentityChartEuclidean,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SenseArg {
    Ascent,
    Descent,
}

/// How long `plot vectors` draws its arrows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum VectorLengthArg {
    /// The components times `--scale`, in the axes' units: lengths compare.
    Signed,
    /// Every arrow `--length-px` long: direction only.
    Direction,
    /// Every arrow `--length-px` long, with no quantity read from it.
    Fixed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum VectorAnchorArg {
    Tail,
    Middle,
    Tip,
}

/// The arguments of `plot vectors`.
#[derive(Debug, Clone, clap::Args)]
pub struct VectorsArgs {
    /// A surface exploration's run bundle or report, or a geometry report (or a run bundle
    /// holding one).
    source: PathBuf,
    /// Which of the report's vectors to draw.
    #[arg(long, value_enum)]
    from: VectorSourceArg,
    /// The exploration's point table (`points.ndjson`), where SOURCE is its report and
    /// `--from gradients` reads its points.
    #[arg(long)]
    points: Option<PathBuf>,
    /// The two coordinates to plot, `A,B` (default: the source's only two): each a parameter by its
    /// declared id (`CL`), or `variance(EFFECT)`, `factor(EFFECT, EFFECT)`, `weight(CLASS)`.
    #[arg(long)]
    axes: Option<String>,
    #[command(flatten)]
    draw: VectorDrawArgs,
    #[arg(long)]
    output: Option<PathBuf>,
}

/// How vectors are represented, sized and selected: `plot vectors`, `plot slice --vectors` and
/// `plot surface --vectors`.
#[derive(Debug, Clone, Default, clap::Args)]
pub struct VectorDrawArgs {
    /// Draw a differential's covectors under this declared representation.
    #[arg(long, value_enum)]
    representation: Option<RepresentationArg>,
    /// Raise a differential on the plotted slice with this geometry report's declared
    /// information, evaluated at that report's point and used unchanged at every row.
    #[arg(long)]
    metric: Option<PathBuf>,
    /// The direction a raised differential is drawn in; required with `--metric`.
    #[arg(long, value_enum)]
    sense: Option<SenseArg>,
    /// How long the arrows are (default: fixed for tangents and axes, direction for a
    /// sampled field; a displacement always runs to its end).
    #[arg(long, value_enum)]
    length: Option<VectorLengthArg>,
    /// The factor of `--length signed`: axis units per unit component. Never chosen from the
    /// rows drawn.
    #[arg(long)]
    scale: Option<f64>,
    /// The arrows' length in CSS pixels under `--length direction` or `fixed` (default 28).
    #[arg(long)]
    length_px: Option<f64>,
    /// Where each arrow sits on its point (default tail; middle over a `plot slice` or `plot
    /// surface` surface).
    #[arg(long, value_enum)]
    anchor: Option<VectorAnchorArg>,
    /// The head's length in CSS pixels (default 7).
    #[arg(long)]
    head_px: Option<f64>,
    /// Draw these rows only, by id (`ID,ID,...`).
    #[arg(long, conflicts_with_all = ["budget", "stride"])]
    ids: Option<String>,
    /// Draw at most this many rows, ranked by the digest of `--seed` and each row's id: the
    /// rows kept do not depend on any row's value or state.
    #[arg(long, conflicts_with = "stride")]
    budget: Option<usize>,
    /// The seed of `--budget` (default 0).
    #[arg(long, requires = "budget")]
    seed: Option<u64>,
    /// Draw every `I,J`-th row of a regular grid by grid index.
    #[arg(long)]
    stride: Option<String>,
    /// The first grid index of `--stride` on each axis, `I,J` (default `0,0`).
    #[arg(long, requires = "stride")]
    offset: Option<String>,
}

impl VectorDrawArgs {
    /// The flags given, by name.
    fn given(&self) -> Vec<&'static str> {
        [
            (self.representation.is_some(), "--representation"),
            (self.metric.is_some(), "--metric"),
            (self.sense.is_some(), "--sense"),
            (self.length.is_some(), "--length"),
            (self.scale.is_some(), "--scale"),
            (self.length_px.is_some(), "--length-px"),
            (self.anchor.is_some(), "--anchor"),
            (self.head_px.is_some(), "--head-px"),
            (self.ids.is_some(), "--ids"),
            (self.budget.is_some(), "--budget"),
            (self.seed.is_some(), "--seed"),
            (self.stride.is_some(), "--stride"),
            (self.offset.is_some(), "--offset"),
        ]
        .into_iter()
        .filter_map(|(given, flag)| given.then_some(flag))
        .collect()
    }
}

/// How a scene's box is projected (issue #361).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ProjectionArg {
    Orthographic,
    /// From `--distance` box units away; the distance must exceed the box's half-diagonal.
    Perspective,
}

/// How a surface's triangles are coloured (issue #361).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ShadingArg {
    Flat,
    TwoSided,
}

/// How `plot render` draws a figure with a 3-D scene (issue #361).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ViewArg {
    /// The scene through its declared camera.
    Scene,
    /// From straight above, the surface as a bilinear colour field.
    TopDown,
}

/// How a domain is set across a frame axis's frames (issue #361).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DomainArg {
    /// The union over every frame: the same in every frame.
    Global,
    /// Each frame's own range, said on every frame.
    PerFrame,
}

impl From<DomainArg> for plot::DomainPolicy {
    fn from(arg: DomainArg) -> Self {
        match arg {
            DomainArg::Global => Self::GlobalData,
            DomainArg::PerFrame => Self::PerFrame,
        }
    }
}

/// The arguments of `plot frames`.
#[derive(Debug, Clone, clap::Args)]
pub struct FramesArgs {
    /// A `mantra.plot-spec` figure with a frame axis.
    spec: PathBuf,
    #[arg(long, value_enum)]
    format: Format,
    /// The directory each frame is written into, as `<position>.<format>` in declared order.
    #[arg(long)]
    output_dir: PathBuf,
    #[arg(long, default_value_t = 720.0)]
    width: f64,
    #[arg(long, default_value_t = 480.0)]
    height: f64,
    #[arg(long, default_value_t = 192.0)]
    dpi: f64,
    #[arg(long, default_value = "light")]
    theme: String,
}

/// The arguments of `plot surface`.
#[derive(Debug, Clone, clap::Args)]
pub struct SurfaceArgs {
    /// A surface exploration's run bundle (or its report, with `--points`) over a tensor grid of
    /// two coordinates, a decision report whose `enumerate` or `points_per_axis` `scan` request
    /// declared its grid, or an experimental design report whose grid comparator kept its
    /// candidates (`comparators.retain_grid`).
    source: PathBuf,
    /// The exploration's point table (`points.ndjson`), where SOURCE is its report.
    #[arg(long)]
    points: Option<PathBuf>,
    /// A decision report's criterion drawn as the height.
    #[arg(long)]
    criterion: Option<String>,
    /// A decision grid's axis on x (`decision` or `decision[slot]`), a design grid's searched
    /// time (`sample` or `group:sample`), or `dose` for a design grid kept by dose (#429).
    #[arg(long)]
    x: Option<String>,
    /// A decision or design grid's axis on y.
    #[arg(long)]
    y: Option<String>,
    /// Hold a grid's other axis at one of its values: `axis=value` (repeatable).
    #[arg(long)]
    hold: Vec<String>,
    /// A decision grid's axis drawn as the frames (a fourth coordinate) rather than held.
    #[arg(long)]
    frame_axis: Option<String>,
    /// The frame a static rendering shows and a viewer opens on (default: the first).
    #[arg(long)]
    poster: Option<String>,
    /// How the x, y and z domains are set across frames (default global: the union).
    #[arg(long, value_enum, default_value_t = DomainArg::Global)]
    axes_domain: DomainArg,
    /// How the colour scale's domain is set across frames (default global: the union).
    #[arg(long, value_enum, default_value_t = DomainArg::Global)]
    color_domain: DomainArg,
    /// Milliseconds each frame is shown while a viewer plays them.
    #[arg(long, default_value_t = 800)]
    interval_ms: u32,
    /// A viewer starts again from the first frame after the last (the figure's `repeat`).
    #[arg(id = "loop", long = "loop")]
    looping: bool,
    /// The camera's azimuth in degrees, from +x toward +y.
    #[arg(long, default_value_t = -60.0, allow_hyphen_values = true)]
    azimuth: f64,
    /// The camera's elevation in degrees above the grid's plane, in [-90, 90].
    #[arg(long, default_value_t = 30.0, allow_hyphen_values = true)]
    elevation: f64,
    #[arg(long, value_enum, default_value_t = ProjectionArg::Orthographic)]
    projection: ProjectionArg,
    /// The eye's distance from the box's centre in box units, for `--projection perspective`.
    #[arg(long)]
    distance: Option<f64>,
    /// The box's extents along x, y and z, `X,Y,Z` (default `1,1,0.7`): the third is the
    /// height's exaggeration.
    #[arg(long)]
    box_aspect: Option<String>,
    /// Each grid cell's outline over its triangles.
    #[arg(long)]
    mesh_lines: bool,
    /// How a triangle is coloured: `flat` (both sides alike), or `two-sided` (where the camera
    /// sees the surface's underside, its colour darkened toward the theme's ink, and said).
    #[arg(long, value_enum, default_value_t = ShadingArg::Flat)]
    shading: ShadingArg,
    /// The most cells drawn; a larger surface is refused, never decimated.
    #[arg(long, default_value_t = mantra_api::plot::DEFAULT_MAX_CELLS)]
    max_cells: usize,
    /// The colour scale's palette (default sequential).
    #[arg(long, value_enum)]
    palette: Option<PaletteArg>,
    /// The colour scale's limits, `LOW,HIGH` (default: the finite heights' range).
    #[arg(long, allow_hyphen_values = true)]
    limits: Option<String>,
    /// A diverging palette's middle value.
    #[arg(long, allow_hyphen_values = true)]
    midpoint: Option<f64>,
    /// Draw the differentials the exploration retained (its `grid_differential` summary) on the
    /// surface, each at its point's vertex, joined by point id, climbing the surface by the
    /// exploration's own derivative along it; shown under `--representation` or raised by
    /// `--metric`, sized and selected as `plot vectors` does (default `--length direction`,
    /// `--anchor middle`). A tangent of a convex surface lies under the mesh and is drawn hidden.
    #[arg(long)]
    vectors: bool,
    #[command(flatten)]
    draw: VectorDrawArgs,
    /// Lift every arrow and mark this many pixels above the surface (at the declared camera's
    /// scale), off the graph: declared on the figure and said in its notes.
    #[arg(long)]
    bias_px: Option<f64>,
    #[arg(long)]
    output: Option<PathBuf>,
}

/// A declared proportion between a panel's axes (issue #360).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum AspectArg {
    /// A unit of x drawn as long as a unit of y: the two axes must be on one chart.
    Equal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ValueTransformArg {
    Linear,
    Log10,
    Sqrt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum PaletteArg {
    Sequential,
    /// Needs `--midpoint`.
    Diverging,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OutOfRangeArg {
    /// In the nearer end colour, the colour bar marking each end.
    Extend,
    /// Left unfilled.
    Clip,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ContourMissingArg {
    /// A grid point without a value refuses the view.
    Refuse,
    /// Every cell with a grid point without a value is left undrawn, and counted.
    Mask,
}

/// The contour options of `plot slice`, as given.
struct ContourArgs {
    levels: Option<String>,
    value_transform: Option<ValueTransformArg>,
    palette: Option<PaletteArg>,
    limits: Option<String>,
    midpoint: Option<String>,
    out_of_range: Option<OutOfRangeArg>,
    missing: Option<ContourMissingArg>,
    strip_height: Option<f64>,
}

impl ContourArgs {
    /// The flags given, by name.
    fn given(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        for (name, set) in [
            ("--contour-levels", self.levels.is_some()),
            ("--value-transform", self.value_transform.is_some()),
            ("--palette", self.palette.is_some()),
            ("--limits", self.limits.is_some()),
            ("--midpoint", self.midpoint.is_some()),
            ("--out-of-range", self.out_of_range.is_some()),
            ("--contour-missing", self.missing.is_some()),
            ("--strip-height", self.strip_height.is_some()),
        ] {
            if set {
                out.push(name);
            }
        }
        out
    }

    fn request(&self) -> Result<plot::contour::ContourRequest> {
        let mut request = plot::contour::ContourRequest::default();
        if let Some(levels) = &self.levels {
            request.levels = plot::contour::LevelRule::parse(levels)
                .map_err(|e| anyhow!("--contour-levels: {e}"))?;
        }
        if let Some(t) = self.value_transform {
            request.value_transform = match t {
                ValueTransformArg::Linear => plot::Transform::Linear,
                ValueTransformArg::Log10 => plot::Transform::Log10,
                ValueTransformArg::Sqrt => plot::Transform::Sqrt,
            };
        }
        if let Some(p) = self.palette {
            request.palette = match p {
                PaletteArg::Sequential => plot::PaletteKind::Sequential,
                PaletteArg::Diverging => plot::PaletteKind::Diverging,
            };
        }
        if let Some(text) = &self.limits {
            let parts: Vec<&str> = text.split(',').collect();
            let parsed: Option<Vec<f64>> = parts.iter().map(|p| p.trim().parse().ok()).collect();
            match parsed.as_deref() {
                Some([a, b]) => request.limits = Some([*a, *b]),
                _ => bail!("--limits takes two numbers, LOW,HIGH; got `{text}`"),
            }
        }
        if let Some(text) = &self.midpoint {
            request.midpoint = Some(
                text.trim()
                    .parse()
                    .map_err(|_| anyhow!("--midpoint takes a number; got `{text}`"))?,
            );
        }
        if let Some(o) = self.out_of_range {
            request.out_of_range = match o {
                OutOfRangeArg::Extend => plot::OutOfRange::Extend,
                OutOfRangeArg::Clip => plot::OutOfRange::Clip,
            };
        }
        if let Some(m) = self.missing {
            request.missing = match m {
                ContourMissingArg::Refuse => plot::contour::MissingPolicy::Refuse,
                ContourMissingArg::Mask => plot::contour::MissingPolicy::Mask,
            };
        }
        if let Some(h) = self.strip_height {
            request.strip_height = h;
        }
        Ok(request)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SensitivityView {
    /// Each parameter's sensitivity of a subject's prediction against time.
    Trajectory,
    /// A one-at-a-time tornado of a subject's derived metric.
    Tornado,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum MetricQuantity {
    Value,
    Time,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Format {
    Svg,
    Png,
    /// One self-contained page with the scene to turn and step through (a figure with a 3-D
    /// scene only).
    Html,
}

#[derive(Debug, Subcommand)]
pub enum PlotCommand {
    /// Every record of an event document (or of a run bundle's events) as a marker on the time
    /// axis, one lane per record state.
    Timeline {
        /// An event document or a run bundle directory.
        events: PathBuf,
        #[arg(long)]
        subject: Option<String>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Observation-class records against time by record state; with `--diagnostics`, the
    /// selected subject's individual and population predictions drawn over them. With
    /// `--curve-source trace` (issue #327), a declared set of subjects' observation–prediction
    /// profiles: residual-free individual and typical curves read from verified output traces,
    /// split at every discontinuity, never interpolated.
    Observations {
        /// An event document or a run bundle directory.
        events: PathBuf,
        /// The subject drawn; with `--curve-source trace`, repeat it to declare a set.
        #[arg(long)]
        subject: Vec<String>,
        /// A diagnostics report, or a run bundle holding one.
        #[arg(long)]
        diagnostics: Option<PathBuf>,
        /// Several endpoints in a panel each, or overlaid in their own colours.
        #[arg(long, value_enum, default_value_t = LayoutArg::Panels)]
        layout: LayoutArg,
        /// `record`: the diagnostics report's predictions at its records (the default);
        /// `trace`: the curves of `--trace`.
        #[arg(long, value_enum, default_value_t = CurveSource::Record)]
        curve_source: CurveSource,
        /// An output-trace report, or a run bundle (every output-trace report it holds);
        /// repeatable. Each is verified and matched to the events, the diagnostics and the
        /// other traces.
        #[arg(long)]
        trace: Vec<PathBuf>,
        /// A curve to draw (repeatable; default both): each needs its trace, and a missing one
        /// is named, never replaced by the other.
        #[arg(long, value_enum)]
        curve: Vec<CurveArg>,
        /// An endpoint to draw (repeatable; default every endpoint the traces predict).
        #[arg(long)]
        endpoint: Vec<String>,
        /// Several subjects in a panel each, or overlaid in their own colours.
        #[arg(long, value_enum, default_value_t = LayoutArg::Panels)]
        subject_layout: LayoutArg,
        /// Also draw the diagnostics report's IPRED and PRED at the fitted records, as points.
        #[arg(long)]
        record_predictions: bool,
        /// Draw against this row quantity of the traces instead of time.
        #[arg(long)]
        x_quantity: Option<String>,
        /// How a curve is drawn against an `--x-quantity` that is not monotone in a segment.
        #[arg(long, value_enum, default_value_t = XPathArg::Refuse)]
        x_path: XPathArg,
        /// Mark each curve's largest probe value as a sampled-grid maximum (never Cmax).
        #[arg(long)]
        mark_sampled_maximum: bool,
        /// A declared time-invariant covariate printed in each subject's panel (repeatable).
        #[arg(long)]
        annotate_covariate: Vec<String>,
        /// The most subjects a trace profile draws.
        #[arg(long, default_value_t = plot::profiles::DEFAULT_MAX_SUBJECTS)]
        max_subjects: usize,
        #[command(flatten)]
        grouping: GroupingArgs,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// A residual against time or the population prediction, by record state, with a zero line;
    /// records without the residual are counted.
    Residuals {
        /// A diagnostics report, or a run bundle holding one.
        source: PathBuf,
        /// cwres, npde, iwres, wres, res, ires, devres or geodesic.
        #[arg(long, default_value = "cwres")]
        kind: String,
        #[arg(long, value_enum, default_value_t = Against::Time)]
        against: Against,
        #[arg(long)]
        subject: Option<String>,
        /// Several endpoints in a panel each, or overlaid in their own colours.
        #[arg(long, value_enum, default_value_t = LayoutArg::Panels)]
        layout: LayoutArg,
        #[command(flatten)]
        grouping: GroupingArgs,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Observations against a prediction (issue #439): `pred` (E[Y] at eta = 0), `ipred` (at
    /// the conditional mode) or `cpred` (the first-order linearization about the mode, read at
    /// eta = 0; never NONMEM's CPRED) or `epred` (the mean of a simulation's replicates), with
    /// an identity line and each kind's definition. A censored record is drawn at its declared
    /// limit with its own marker; missing and excluded records are counted. One panel per
    /// endpoint on its own scales. A discrete endpoint takes `--view calibration`.
    GoodnessOfFit {
        /// A diagnostics report, or a run bundle holding one.
        source: PathBuf,
        /// pred, ipred, cpred, or epred (read from --simulation).
        #[arg(long, default_value = "pred")]
        against: String,
        /// `scatter` (each observed record against the prediction) or `calibration` (records
        /// binned by the prediction's rank, mean observation against mean prediction; the view a
        /// discrete endpoint takes).
        #[arg(long, default_value = "scatter")]
        view: String,
        /// The calibration view's number of equal-count bins (declared, never defaulted).
        #[arg(long)]
        bins: Option<usize>,
        /// A simulation of the fitted model (`simulate --fit`, random effects and residual error
        /// drawn) whose replicates' mean is each record's EPRED.
        #[arg(long)]
        simulation: Option<PathBuf>,
        /// Keep one endpoint of a multi-endpoint report.
        #[arg(long)]
        endpoint: Option<String>,
        /// Both axes on log10; records with a non-positive coordinate are counted.
        #[arg(long)]
        log: bool,
        #[command(flatten)]
        grouping: GroupingArgs,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// The random effects' empirical Bayes estimates against their prior: each effect's
    /// distribution with N(0, omega), the QQ of the standardized estimates, or the estimates
    /// against a declared baseline covariate; each panel states its effect's shrinkage.
    RandomEffects {
        /// A diagnostics report, or a run bundle holding one.
        source: PathBuf,
        #[arg(long, value_enum, default_value_t = EffectView::Distribution)]
        view: EffectView,
        #[arg(long, value_enum, default_value_t = EffectLevel::Subject)]
        level: EffectLevel,
        /// The declared covariate of `--view covariate`.
        #[arg(long)]
        covariate: Option<String>,
        /// The event document the covariate is read from (default: the bundle's events).
        #[arg(long)]
        events: Option<PathBuf>,
        /// Each estimate over its prior SD (the QQ view always is).
        #[arg(long)]
        standardized: bool,
        /// The effects in a panel each, or overlaid in their own colours.
        #[arg(long, value_enum, default_value_t = LayoutArg::Panels)]
        layout: LayoutArg,
        /// At most this many effects, in the report's order; the rest are counted.
        #[arg(long, default_value_t = 12)]
        max_panels: usize,
        #[command(flatten)]
        grouping: GroupingArgs,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// SD shrinkage per random effect.
    Shrinkage {
        /// A diagnostics report, or a run bundle holding one.
        source: PathBuf,
        #[command(flatten)]
        grouping: GroupingArgs,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Simulated observations against time by record state, failures counted.
    Simulation {
        /// A simulation report, one with parameter uncertainty included (`simulate
        /// --parameter-uncertainty-report`), or a run bundle holding one.
        source: PathBuf,
        #[arg(long)]
        subject: Option<String>,
        #[arg(long)]
        replicate: Option<usize>,
        /// Draw the simulated observations, or the predictions, which carry no residual noise and
        /// which a sample scheduled without a value (`generate-events`) has as well.
        #[arg(long, value_enum, default_value_t = SimulatedValues::Observations)]
        values: SimulatedValues,
        /// Several endpoints in a panel each, or overlaid in their own colours.
        #[arg(long, value_enum, default_value_t = LayoutArg::Panels)]
        layout: LayoutArg,
        #[command(flatten)]
        grouping: GroupingArgs,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// A fit's objective and gradient norm per outer iteration, rejected steps marked.
    Trace {
        /// A fit result (`estimates.json`), or a fit's run bundle.
        source: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// The retained draws of a posterior sample by chain (`fit --optimizer nuts` or
    /// `metropolis-gibbs`): one coordinate against the draw's index, a line per chain, with the
    /// run's qualification and the coordinate's split R-hat and effective sample sizes. An
    /// unqualified run is drawn and says so.
    PosteriorTrace {
        /// A posterior stage result (its draws inline, or in the artifact beside it), or a fit's
        /// run bundle. Draws that do not match their recorded digest are refused.
        source: PathBuf,
        /// What is drawn: a parameter by its declared id (`CL`), or `variance(EFFECT)`,
        /// `factor(EFFECT, EFFECT)`, `weight(CLASS)`. One the sample lacks lists what it has.
        #[arg(
            long,
            value_name = "TARGET",
            required_unless_present = "hyperparameter"
        )]
        coordinate: Option<String>,
        /// A hyperparameter of a hierarchical prior factor, by the name the result lists, in place
        /// of a coordinate.
        #[arg(long, value_name = "NAME", conflicts_with = "coordinate")]
        hyperparameter: Option<String>,
        /// Draw each draw as the sampler stepped in it, on the model's own scale (a clearance
        /// from its logarithm), or as its exponential. The diagnostics stay the coordinate's own.
        #[arg(long, value_enum, default_value_t = DrawTransformArg::Identity)]
        transform: DrawTransformArg,
        /// The value axis's title, unit included; the coordinate's name without it.
        #[arg(long)]
        label: Option<String>,
        /// The value axis's lower limit, with `--y-max`: two samplers' traces on one scale. Draws
        /// outside the limits are counted.
        #[arg(long, requires = "y_max", allow_negative_numbers = true)]
        y_min: Option<f64>,
        /// The value axis's upper limit, with `--y-min`.
        #[arg(long, requires = "y_min", allow_negative_numbers = true)]
        y_max: Option<f64>,
        /// The chains overlaid in their own colours, or a panel each.
        #[arg(long, value_enum, default_value_t = LayoutArg::Overlay)]
        layout: LayoutArg,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// A residual's distribution over observed records: a density histogram (Freedman–Diaconis
    /// bins) with the standard normal density drawn over it.
    ResidualHistogram {
        /// A diagnostics report, or a run bundle holding one.
        source: PathBuf,
        #[arg(long, default_value = "cwres")]
        kind: String,
        #[arg(long)]
        subject: Option<String>,
        #[command(flatten)]
        grouping: GroupingArgs,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// A residual over observed records against standard-normal quantiles, with the line
    /// through the quartiles.
    ResidualQq {
        /// A diagnostics report, or a run bundle holding one.
        source: PathBuf,
        #[arg(long, default_value = "cwres")]
        kind: String,
        #[arg(long)]
        subject: Option<String>,
        #[command(flatten)]
        grouping: GroupingArgs,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Estimates with Wald intervals from one or more parameter uncertainty reports (or fit
    /// bundles holding one): a panel per parameter with the runs as rows, or every run relative
    /// to one on a ratio axis; each interval labelled with its definition and the report's
    /// qualification, optionally with a half-eye of each estimate's distribution.
    Forest {
        /// Uncertainty reports or run bundles; a run is named by its file or bundle.
        sources: Vec<PathBuf>,
        #[arg(long, default_value_t = 0.95)]
        level: f64,
        #[arg(long, value_enum, default_value_t = IntervalScaleArg::Natural)]
        scale: IntervalScaleArg,
        /// Every run's estimates divided by this run's, on one ratio axis (a run is named by its
        /// bundle id or file stem); otherwise a panel per parameter.
        #[arg(long)]
        relative_to: Option<String>,
        /// Each estimate's distribution above it: the report's parameter draws, else the normal
        /// its interval implies (labelled as such).
        #[arg(long)]
        half_eye: bool,
        /// With `--relative-to`: the runs side by side in each row (`overlay`), or a panel each.
        #[arg(long, value_enum, default_value_t = LayoutArg::Overlay)]
        layout: LayoutArg,
        #[command(flatten)]
        grouping: GroupingArgs,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Exposure ratios by scenario: each labelled derived-metric report's metrics over the
    /// reference scenario's (a covariate level, an interaction, a regimen), the median ratio with
    /// a central interval of the realisations' ratios, the metrics side by side in each row.
    ExposureForest {
        /// `LABEL=PATH`: a derived metric report (`mantra metrics`) or a run bundle holding one.
        #[arg(long = "source", required = true)]
        sources: Vec<String>,
        /// The label of the scenario every ratio is formed against.
        #[arg(long)]
        reference: String,
        /// Metric ids to draw (default: every metric of the reference's request).
        #[arg(long = "metric")]
        metrics: Vec<String>,
        #[arg(long, default_value_t = 0.9)]
        level: f64,
        /// `FROM:TO`: a declared band shaded across the panel (an equivalence range).
        #[arg(long)]
        band: Option<String>,
        #[arg(long, default_value = "equivalence band")]
        band_label: String,
        /// Ratio of each realisation to the reference's same realisation (same subjects, draws
        /// and seed; refused otherwise) instead of to the reference's median.
        #[arg(long)]
        paired: bool,
        #[arg(long)]
        half_eye: bool,
        /// The metrics side by side in each row (`overlay`), or a panel each.
        #[arg(long, value_enum, default_value_t = LayoutArg::Overlay)]
        layout: LayoutArg,
        #[command(flatten)]
        grouping: GroupingArgs,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// The correlation of the estimates (natural scale) as a ranked list of pairs, each once,
    /// from the highest r to the lowest; pairs with |r| below `--minimum-abs` are counted, not
    /// listed.
    Correlation {
        /// A parameter uncertainty report, or a run bundle holding one.
        source: PathBuf,
        #[arg(long, default_value_t = 0.05)]
        minimum_abs: f64,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// The metric's eigenvalues, sorted, with the null cutoff, under its operator and chart.
    Spectrum {
        /// A parameter uncertainty report or a geometry report, or a run bundle holding one.
        source: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// A project comparison (`mantra project compare`) as the workspace draws it: every
    /// candidate's estimates beside the reference's, every run's metric spectrum, or one
    /// candidate's subject terms against the reference's; an incompatible pair says why.
    Comparison {
        /// The project directory.
        #[arg(long)]
        project: PathBuf,
        /// A comparison id or ref name.
        comparison: String,
        #[arg(long, value_enum, default_value_t = ComparisonViewArg::Estimates)]
        view: ComparisonViewArg,
        /// The candidate attempt the subjects view draws (default: the first compared).
        #[arg(long)]
        candidate: Option<String>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// The objective along declared directions: a surface exploration's tensor-grid slice (a
    /// curve over one coordinate, held or profiled, a surface over two), or a geometry report's
    /// profile probes along its weak eigendirections beside their quadratic prediction.
    Slice {
        /// A surface exploration's run bundle (or its report, with `--points`), a `mantra qsp
        /// profile` result (with `--points`), or a geometry report with profile probes (or a run
        /// bundle holding one).
        source: PathBuf,
        /// The exploration's point table (`points.ndjson`), where SOURCE is its report.
        #[arg(long)]
        points: Option<PathBuf>,
        /// A geometry report's directions in a panel each, or overlaid in their own colours.
        #[arg(long, value_enum, default_value_t = LayoutArg::Panels)]
        layout: LayoutArg,
        /// How a surface over two coordinates is drawn: tiles, or a contour view of its complete
        /// tensor grid (`docs/plotting.md`, "Contour and field views").
        #[arg(long, value_enum, default_value_t = SurfaceViewArg::Tiles)]
        view: SurfaceViewArg,
        /// A contour view's levels: a list (`0.1,0.5,0.9`), `equal:N`, `pretty:N` or
        /// `quantile:N` (default `pretty:8`).
        #[arg(long, allow_hyphen_values = true)]
        contour_levels: Option<String>,
        /// The value scale a contour view's levels, interpolation and colours are on (default
        /// linear).
        #[arg(long, value_enum)]
        value_transform: Option<ValueTransformArg>,
        /// A contour view's palette (default sequential).
        #[arg(long, value_enum)]
        palette: Option<PaletteArg>,
        /// A contour view's colour limits, `LOW,HIGH` (default: the values' range, widened to
        /// every level).
        #[arg(long, allow_hyphen_values = true)]
        limits: Option<String>,
        /// A diverging palette's middle value.
        #[arg(long, allow_hyphen_values = true)]
        midpoint: Option<String>,
        /// What a contour view draws a value outside the limits as (default extend).
        #[arg(long, value_enum)]
        out_of_range: Option<OutOfRangeArg>,
        /// What a grid point without a value does to a contour view (default refuse).
        #[arg(long, value_enum)]
        contour_missing: Option<ContourMissingArg>,
        /// The gradient view's strip height in CSS pixels (default 1).
        #[arg(long)]
        strip_height: Option<f64>,
        /// A surface's panel proportioned so a unit of each axis is drawn the same length; both
        /// axes must be on one chart (default: each axis sized to its space).
        #[arg(long, value_enum)]
        aspect: Option<AspectArg>,
        /// Draw the differentials the exploration retained (its `grid_differential` or
        /// `gradient_activity` summary) over its surface, each at its grid point, joined by
        /// point id; shown under `--representation` or raised by `--metric`, sized and
        /// selected as `plot vectors` does (default `--length direction`, `--anchor middle`).
        #[arg(long)]
        vectors: bool,
        #[command(flatten)]
        draw: VectorDrawArgs,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Typed vectors of a report as arrows (issue #363): a surface exploration's retained
    /// differentials or radial directions, or a geometry report's geodesic tangents, probe
    /// steps or eigendirections, over two coordinates. Each layer says what its rows are; a
    /// differential is drawn only under a declared representation or raised by a named metric,
    /// a step is never called a tangent, an eigendirection has no head, and every row the
    /// report holds keeps its state and its place in the counts.
    Vectors(VectorsArgs),
    /// Covariate effects (issue #380): the labelled contrasts of a covariate analysis as a
    /// forest, a ridgeline of their draws, the two side by side on the same rows and effect
    /// axis, or one continuous covariate's effect profile. Reads a FREM report (marginal and
    /// mutually adjusted effects apart), a PostRe full model or a PostRe selection's reference
    /// draws; effects of different estimands are different series and share a row only where
    /// covariate, value, reference and scale are the same.
    CovariateEffects(covariates::EffectsArgs),
    /// A fitted FREM model's remaining variability (issue #380): for each response effect and
    /// conditioning subset of the covariates, the fraction of its variance the subset explains
    /// or the variance that remains, with the report's interval.
    FremVariability(covariates::VariabilityArgs),
    /// A covariate search's path and candidate evidence (issue #380): the steps in order, each
    /// candidate's statistic against the threshold it was read against, and what became of it
    /// (chosen, met its threshold and not chosen, did not meet it, unqualified, failed,
    /// refused; a candidate with no statistic is named, never drawn). A LASSO is drawn as its
    /// penalty path and a projection as its held-out score by size.
    CovariateSearch(covariates::SearchArgs),
    /// The candidates of a decision report whose combination is `pareto` (`mantra design`, issue
    /// #350): two objectives against each other, every objective against a decision, or a line
    /// per archive member over all the objectives. Nondominated, dominated, repeated, infeasible
    /// and failed candidates, a declared reference and the chosen member are told apart as the
    /// report states them; nothing is simulated or compared again.
    Decision(DecisionArgs),
    /// A covariate analysis's correlation matrix (issue #380): the observed baseline
    /// covariates of the events, each pair over the subjects with both values and its support
    /// named, or a fitted FREM model's joint correlation of its response effects and covariate
    /// coordinates. (The estimates' correlations are `plot correlation`.)
    CovariateCorrelation(covariates::CorrelationArgs),
    /// A quantity over one complete rectilinear grid as a 3-D surface (issue #361): a surface
    /// exploration's evaluand over its tensor grid of two coordinates, or a decision report's
    /// criterion over two axes of its declared grid. A grid point without a finite value is a
    /// hole, every state is kept in the figure's table, and the camera, box and rules are declared
    /// in the figure; `plot render --view top-down` draws it from straight above.
    Surface(SurfaceArgs),
    /// Each frame of a figure with a frame axis drawn alone, in the declared order (issue #361):
    /// every frame with every frame's domains, so a frame written here is the frame inside the
    /// sequence. Prints the rendering record of each.
    Frames(FramesArgs),
    /// A local sensitivity report (`mantra explore-sensitivity`): each parameter's sensitivity of
    /// a subject's prediction against time, or a one-at-a-time tornado of a subject's derived
    /// metric; the report's statement of what every number is printed with it.
    Sensitivity {
        /// A local sensitivity report.
        source: PathBuf,
        #[arg(long, value_enum, default_value_t = SensitivityView::Trajectory)]
        view: SensitivityView,
        /// The subject (default: the report's first).
        #[arg(long)]
        subject: Option<String>,
        /// The tornado's metric (default: the subject's first).
        #[arg(long)]
        metric: Option<String>,
        #[arg(long, value_enum, default_value_t = MetricQuantity::Value)]
        quantity: MetricQuantity,
        /// The trajectory's parameters overlaid in their own colours, or a panel each.
        #[arg(long, value_enum, default_value_t = LayoutArg::Overlay)]
        layout: LayoutArg,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// A QSP calibration's fitted view (`mantra qsp simulate --fit`, issue #329): a panel per
    /// experiment and endpoint with the fitted trajectory, each observed record (a validation
    /// experiment's as a held-out protocol prediction), each record's band when one was written,
    /// and every missing, excluded or censored record at its prediction.
    QspFit {
        /// The `mantra.qsp-trajectories/v1alpha1` written with `--fit`.
        source: PathBuf,
        #[command(flatten)]
        grouping: GroupingArgs,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Every subject-replicate's prediction against time, the first `--limit` in replicate order.
    Trajectories {
        /// A simulation report, one with parameter uncertainty included (`simulate
        /// --parameter-uncertainty-report`), or a run bundle holding one.
        source: PathBuf,
        #[arg(long)]
        subject: Option<String>,
        #[arg(long, default_value_t = 200)]
        limit: usize,
        /// Several endpoints in a panel each, or overlaid in their own colours.
        #[arg(long, value_enum, default_value_t = LayoutArg::Panels)]
        layout: LayoutArg,
        #[command(flatten)]
        grouping: GroupingArgs,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Quantiles of the simulated observations (or predictions) pooled at each distinct time: a ribbon and the
    /// median (not a VPC: no binning and no observed statistic).
    Envelope {
        /// A simulation report, one with parameter uncertainty included (`simulate
        /// --parameter-uncertainty-report`), or a run bundle holding one.
        source: PathBuf,
        #[arg(long, default_value_t = 0.05)]
        lower: f64,
        #[arg(long, default_value_t = 0.95)]
        upper: f64,
        /// Times with fewer simulated values have no envelope point and are named.
        #[arg(long, default_value_t = 10)]
        minimum: usize,
        /// Draw the simulated observations, or the predictions, which carry no residual noise and
        /// which a sample scheduled without a value (`generate-events`) has as well.
        #[arg(long, value_enum, default_value_t = SimulatedValues::Observations)]
        values: SimulatedValues,
        /// Several endpoints in a panel each, or overlaid in their own colours.
        #[arg(long, value_enum, default_value_t = LayoutArg::Panels)]
        layout: LayoutArg,
        #[command(flatten)]
        grouping: GroupingArgs,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// The distribution of simulated values at each time as overlapping ridges, time running down
    /// the page: one or more labelled simulations (a dense `simulate --sample-grid`), each
    /// optionally within a window re-based to its start (a first dose against a steady state).
    Ridgeline {
        /// `LABEL=PATH`: a simulation report, one with parameter uncertainty included, or a run
        /// bundle holding one; repeat for groups.
        #[arg(long = "source", required = true)]
        sources: Vec<String>,
        /// `LABEL=START:END`: that source's window, its times re-based to START.
        #[arg(long = "window")]
        windows: Vec<String>,
        /// Draw simulated observations (with residual noise) or predictions (without).
        #[arg(long, value_enum, default_value_t = SimulatedValues::Observations)]
        values: SimulatedValues,
        /// The design's records as well as the time grid's.
        #[arg(long)]
        design_records: bool,
        /// A log10 value axis (densities formed on log10 of the positive values).
        #[arg(long)]
        log: bool,
        /// The tallest ridge's height in time steps.
        #[arg(long, default_value_t = 3.0)]
        overlap: f64,
        /// Grid points of each ridge's density.
        #[arg(long, default_value_t = 256)]
        points: usize,
        /// The sources in one panel told apart by colour (`overlay`), or a panel each.
        #[arg(long, value_enum, default_value_t = LayoutArg::Overlay)]
        layout: LayoutArg,
        /// Every ridge on one density scale (heights compare) instead of each scaled to its own
        /// peak (shapes compare).
        #[arg(long)]
        shared_heights: bool,
        /// How ridges are filled (default: occlude for one group or panels, transparent for
        /// overlaid groups).
        #[arg(long, value_enum)]
        fill: Option<RidgeFillArg>,
        /// The value axis's label.
        #[arg(long, default_value = "Concentration")]
        label: String,
        #[arg(long)]
        unit: Option<String>,
        #[arg(long)]
        time_unit: Option<String>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// A visual predictive check from its summary (`mantra vpc`): each percentile's simulated
    /// interval and median against the observed percentile, strata in panels or overlaid in
    /// colours; with `--censored-fraction` the fraction below the limit per bin instead.
    Vpc {
        /// A `mantra.vpc-summary/v1alpha1`, or a categorical, Kaplan-Meier, event-process or
        /// derived-metric check's summary.
        source: PathBuf,
        /// The compared records themselves, beneath the statistics.
        #[arg(long)]
        points: bool,
        /// Strata in a panel each, or in one panel told apart by colour (`overlay`).
        #[arg(long, value_enum, default_value_t = LayoutArg::Panels)]
        layout: LayoutArg,
        /// The fraction of records below the limit per bin, observed against simulated.
        #[arg(long)]
        censored_fraction: bool,
        /// The endpoint's unit (the time unit is the events').
        #[arg(long)]
        unit: Option<String>,
        /// The y axis of a continuous check (issue #395): `log10` draws a concentration on a log
        /// scale; a percentile, interval bound or record at or below zero is then not drawn and is
        /// counted in a note, never clipped. Refused with `--censored-fraction` and for a
        /// categorical, Kaplan-Meier, event-process or derived-metric check.
        #[arg(long, value_enum, default_value_t = YScaleArg::Linear)]
        y_scale: YScaleArg,
        /// For a derived-metric check, the view drawn, by name (the first where absent).
        #[arg(long)]
        view: Option<String>,
        /// For a derived-metric check's `comparison` view: each subject's percentile among its own
        /// simulations, instead of the statistics across subjects.
        #[arg(long)]
        percentiles: bool,
        /// A second summary of the same check under another model (issue #380): the two are
        /// drawn side by side, a column per model and a row per stratum. Refused unless request,
        /// observed events, endpoint and strata are the same.
        #[arg(long, requires = "labels")]
        against: Option<PathBuf>,
        /// The two models' names, `SOURCE's,AGAINST's` (`base,refit`).
        #[arg(long, requires = "against")]
        labels: Option<String>,
        #[command(flatten)]
        grouping: GroupingArgs,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// An NCA predictive check (`mantra nca-check`), a panel per metric: the replicates' value of a
    /// population statistic against the observed one, or with `--view percentiles` each observed
    /// profile's percentile among its own simulations against the uniform.
    NcaCheck {
        /// A `mantra.nca-check-summary/v1alpha1`.
        source: PathBuf,
        #[arg(long, value_enum, default_value = "statistics")]
        view: NcaView,
        /// The statistic drawn (`p50`, `p5`, `mean`, `geometric mean`); the median by default.
        #[arg(long)]
        statistic: Option<String>,
        /// Bins of the percentile histogram on [0, 1].
        #[arg(long, default_value_t = 10)]
        bins: usize,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// A model's structural map (`mantra model show --view map`) as a figure: the matrix, row
    /// source -> column target, its cells filled by relation kind, and the ledger as notes. With
    /// `--tile-columns`, one tile of that many whole columns in the map's order.
    ModelMap {
        /// A model package, or a model map document it was projected to: a map
        /// (`mantra.model-map/v1alpha2`, or `v1alpha1` migrated on reading) or its flat tables
        /// (`mantra.model-map-tables/v1alpha2` or `v1alpha1`).
        model: PathBuf,
        /// Columns per tile; the whole matrix where absent.
        #[arg(long)]
        tile_columns: Option<usize>,
        /// Which tile, from 1 (with `--tile-columns`).
        #[arg(long, default_value_t = 1)]
        tile: usize,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Draw a figure as SVG or PNG under a theme, and print the rendering record.
    Render {
        /// A `mantra.plot-spec` figure (v1alpha2, or v1alpha1 migrated on reading).
        spec: PathBuf,
        #[arg(long, value_enum)]
        format: Format,
        #[arg(long)]
        output: PathBuf,
        /// CSS pixels (96 per inch).
        #[arg(long, default_value_t = 720.0)]
        width: f64,
        #[arg(long, default_value_t = 480.0)]
        height: f64,
        /// Pixels per inch of a PNG.
        #[arg(long, default_value_t = 192.0)]
        dpi: f64,
        /// A built-in theme (light, dark, print) or a theme file.
        #[arg(long, default_value = "light")]
        theme: String,
        /// JSON merge patches applied to the theme in order (RFC 7396).
        #[arg(long)]
        theme_patch: Vec<PathBuf>,
        /// The lifecycle status the footer prints (draft, reviewed, final).
        #[arg(long)]
        status: Option<String>,
        /// A watermark's text.
        #[arg(long)]
        watermark: Option<String>,
        /// How a figure with a 3-D scene is drawn; any other figure takes `scene`.
        #[arg(long, value_enum, default_value_t = ViewArg::Scene)]
        view: ViewArg,
        /// The frame of a figure with a frame axis to draw (default: its poster).
        #[arg(long)]
        frame: Option<String>,
    },
    /// Check a figure against the specification and print what was found.
    Validate { spec: PathBuf },
    /// Read a figure of any known version and write it as v1alpha2.
    Migrate {
        spec: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Print a built-in theme (light, dark, print), to start a theme of one's own from.
    Theme {
        name: String,
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

impl PlotCommand {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Timeline { .. } => "plot-timeline",
            Self::Observations { .. } => "plot-observations",
            Self::Residuals { .. } => "plot-residuals",
            Self::GoodnessOfFit { .. } => "plot-goodness-of-fit",
            Self::RandomEffects { .. } => "plot-random-effects",
            Self::Shrinkage { .. } => "plot-shrinkage",
            Self::Simulation { .. } => "plot-simulation",
            Self::Trace { .. } => "plot-trace",
            Self::PosteriorTrace { .. } => "plot-posterior-trace",
            Self::ResidualHistogram { .. } => "plot-residual-histogram",
            Self::ResidualQq { .. } => "plot-residual-qq",
            Self::Forest { .. } => "plot-forest",
            Self::ExposureForest { .. } => "plot-exposure-forest",
            Self::Correlation { .. } => "plot-correlation",
            Self::Spectrum { .. } => "plot-spectrum",
            Self::Comparison { .. } => "plot-comparison",
            Self::Slice { .. } => "plot-slice",
            Self::Vectors(_) => "plot-vectors",
            Self::CovariateEffects(_) => "plot-covariate-effects",
            Self::FremVariability(_) => "plot-frem-variability",
            Self::CovariateSearch(_) => "plot-covariate-search",
            Self::CovariateCorrelation(_) => "plot-covariate-correlation",
            Self::Decision(_) => "plot-decision",
            Self::Surface(_) => "plot-surface",
            Self::Frames(_) => "plot-frames",
            Self::Sensitivity { .. } => "plot-sensitivity",
            Self::QspFit { .. } => "plot-qsp-fit",
            Self::Trajectories { .. } => "plot-trajectories",
            Self::Envelope { .. } => "plot-envelope",
            Self::Ridgeline { .. } => "plot-ridgeline",
            Self::Vpc { .. } => "plot-vpc",
            Self::NcaCheck { .. } => "plot-nca-check",
            Self::ModelMap { .. } => "plot-model-map",
            Self::Render { .. } => "plot-render",
            Self::Validate { .. } => "plot-validate",
            Self::Migrate { .. } => "plot-migrate",
            Self::Theme { .. } => "plot-theme",
        }
    }
}

/// Colour and panels by named variables (issue #441), one set of flags for every record-level
/// figure (`plot::grouping`, `docs/plotting.md` "Grouping").
#[derive(Debug, Clone, Default, clap::Args)]
pub struct GroupingArgs {
    /// Colour the records by a variable: `subject`, `endpoint`, `record_state`, `replicate`,
    /// `occasion`, `dose_group`, a column of the figure, or a declared covariate or series of the
    /// event document (read at each record's time).
    #[arg(long, help_heading = "Grouping")]
    color_by: Option<String>,
    /// Panels by one variable, or two as `ROWS,COLUMNS`; a figure already in panels (by endpoint)
    /// takes one more.
    #[arg(long, value_delimiter = ',', help_heading = "Grouping")]
    facet_by: Vec<String>,
    /// Cap a variable at N levels: the first N - 1 kept, the rest drawn as one level, named in the
    /// notes. Without it, a variable with more levels than a colour scale (8) or a panel grid (12)
    /// shows is refused.
    #[arg(long, help_heading = "Grouping")]
    max_levels: Option<usize>,
    /// `VAR=A,B,...`: bin a numeric variable at these increasing cut points (repeatable); never
    /// binned otherwise.
    #[arg(long, help_heading = "Grouping")]
    cuts: Vec<String>,
    /// Colour by a numeric `--color-by` on a continuous colour bar.
    #[arg(long, help_heading = "Grouping")]
    continuous_color: bool,
    /// The event document covariates and dose groups are read from (default: the source's own,
    /// where it is a run bundle or an event document).
    #[arg(long, help_heading = "Grouping")]
    grouping_events: Option<PathBuf>,
    /// The model package whose occasion rule `occasion` is read through (default: a run
    /// bundle's model).
    #[arg(long, help_heading = "Grouping")]
    grouping_model: Option<PathBuf>,
}

impl GroupingArgs {
    fn request(&self) -> Result<plot::grouping::GroupingRequest> {
        use plot::grouping::{GroupingRequest, Variable};
        let parse = |t: &str| Variable::parse(t).map_err(anyhow::Error::msg);
        let mut cuts = std::collections::BTreeMap::new();
        for text in &self.cuts {
            let (name, points) = text
                .split_once('=')
                .ok_or_else(|| anyhow!("--cuts `{text}` is not VAR=A,B,..."))?;
            let points: Vec<f64> = points
                .split(',')
                .map(|p| {
                    p.trim()
                        .parse::<f64>()
                        .map_err(|_| anyhow!("--cuts {name}: `{p}` is not a number"))
                })
                .collect::<Result<_>>()?;
            if cuts.insert(name.trim().to_string(), points).is_some() {
                bail!("--cuts names `{name}` twice");
            }
        }
        let request = GroupingRequest {
            color: self.color_by.as_deref().map(parse).transpose()?,
            facet: self
                .facet_by
                .iter()
                .map(|t| parse(t))
                .collect::<Result<_>>()?,
            max_levels: self.max_levels,
            cuts,
            continuous: self.continuous_color,
        };
        if request.is_empty()
            && (self.grouping_events.is_some()
                || self.grouping_model.is_some()
                || self.max_levels.is_some()
                || !self.cuts.is_empty()
                || self.continuous_color)
        {
            bail!("the grouping flags are read with --color-by or --facet-by");
        }
        request.validate().map_err(anyhow::Error::msg)?;
        Ok(request)
    }

    /// The records' context: `--grouping-events` or the source's own events (a bundle's, or the
    /// event document a figure was drawn from); `--grouping-model` or a bundle's model.
    fn context(
        &self,
        request: &plot::grouping::GroupingRequest,
        source: Option<&Path>,
        document: Option<&CanonicalEventDocument>,
    ) -> Result<plot::grouping::RecordContext> {
        use plot::grouping::RecordContext;
        if request.is_empty() {
            return Ok(RecordContext::without_events());
        }
        let bundle = source.filter(|p| p.is_dir());
        let owned = match (&self.grouping_events, bundle, document) {
            (Some(path), _, _) => Some(events_of(&read_source(
                path,
                &["events"],
                "event document",
            )?)?),
            (None, Some(dir), None) => Some(events_of(&read_source(
                dir,
                &["events"],
                "event document",
            )?)?),
            _ => None,
        };
        let plan = match self.grouping_model.as_deref().or(bundle) {
            Some(path) => Some(grouping_plan(path)?),
            None => None,
        };
        match owned.as_ref().or(document) {
            Some(document) => {
                RecordContext::from_events(document, plan.as_ref()).map_err(anyhow::Error::msg)
            }
            None => Ok(RecordContext::without_events()),
        }
    }
}

/// A model package (a file, or a run bundle's model) compiled for its occasion rule.
fn grouping_plan(path: &Path) -> Result<mantra_api::model::ExecutableModelPlan> {
    let bytes = if path.is_dir() {
        let manifest = verified_manifest(path)?;
        fs::read(path.join(&manifest.model.path))
            .with_context(|| format!("read {}", manifest.model.path))?
    } else {
        fs::read(path).with_context(|| format!("read {}", path.display()))?
    };
    let package = mantra_api::model::load_model_package(&bytes)
        .map_err(anyhow::Error::msg)?
        .package;
    package.compile().map_err(|e| anyhow!("{e}"))
}

/// Each residual record of a diagnostics report, for the counts of records a figure does not draw.
fn diagnostics_universe(report: &PopulationDiagnostics) -> Vec<plot::grouping::CountedRecord> {
    report
        .residuals
        .iter()
        .map(|r| plot::grouping::CountedRecord {
            identity: plot::RecordIdentity {
                subject: Some(r.subject.0.clone()),
                source_row: Some(r.source_row as u64),
                replicate: None,
                endpoint: r.endpoint.as_ref().map(|e| e.0.clone()),
            },
            state: state_name(r.record_state),
        })
        .collect()
}

fn state_name(state: mantra_api::engine::PredictionRecordState) -> String {
    serde_json::to_value(state)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default()
}

fn residual_identity(
    r: &mantra_api::engine::diagnostics::ResidualRecord,
) -> plot::grouping::RowIdentity {
    plot::grouping::RowIdentity {
        subject: Some(r.subject.0.clone()),
        source_row: Some(r.source_row as u64),
        replicate: None,
        endpoint: r.endpoint.as_ref().map(|e| e.0.clone()),
        state: Some(state_name(r.record_state)),
        time: Some(r.time),
    }
}

fn group(
    figure: &mut Figure,
    request: &plot::grouping::GroupingRequest,
    context: &plot::grouping::RecordContext,
) -> Result<()> {
    plot::grouping::apply(figure, request, context).map_err(anyhow::Error::msg)
}

/// An artifact read for a figure: its bytes, where they came from, and the verified bundle
/// manifest when it came from one.
pub(super) struct Source {
    pub bytes: Vec<u8>,
    pub reference: SourceRef,
    manifest: Option<RunBundleManifest>,
}

pub(super) fn verified_manifest(dir: &Path) -> Result<RunBundleManifest> {
    let report = bundle::verify_run_bundle(dir).map_err(anyhow::Error::msg)?;
    if !report.valid {
        bail!(
            "{} is not a valid run bundle: {}",
            dir.display(),
            report.errors.join("; ")
        );
    }
    let bytes = fs::read(dir.join("manifest.json")).context("read the bundle's manifest")?;
    serde_json::from_slice(&bytes).context("parse the bundle's manifest")
}

/// Reads `path`: a file as it is, or from a verified bundle the artifact of the first of
/// `kinds` it holds (`events` names the bundle's events file).
pub(super) fn read_source(path: &Path, kinds: &[&str], what: &str) -> Result<Source> {
    if path.is_dir() {
        let manifest = verified_manifest(path)?;
        let file = kinds
            .iter()
            .find_map(|kind| {
                if *kind == "events" {
                    return Some(manifest.events.path.clone());
                }
                manifest
                    .artifacts
                    .iter()
                    .find(|a| a.kind == *kind)
                    .map(|a| a.path.clone())
            })
            .ok_or_else(|| {
                anyhow!(
                    "the bundle {} holds no {what} (an artifact of kind {})",
                    path.display(),
                    kinds.join(" or ")
                )
            })?;
        let bytes = fs::read(path.join(&file)).with_context(|| format!("read {file}"))?;
        return Ok(Source {
            reference: SourceRef {
                kind: format!("run_bundle:{}", kinds[0]),
                id: Some(manifest.bundle_id.clone()),
                digest: Some(plot::bytes_digest(&bytes)),
            },
            bytes,
            manifest: Some(manifest),
        });
    }
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    Ok(Source {
        reference: SourceRef {
            kind: kinds[0].to_string(),
            id: None,
            digest: Some(plot::bytes_digest(&bytes)),
        },
        bytes,
        manifest: None,
    })
}

/// Names on `figure` the source it was built from.
fn stamp_source(figure: &mut Figure, source: &Source) {
    if let Some(manifest) = &source.manifest {
        figure.provenance.bundle_id = Some(manifest.bundle_id.clone());
        figure.provenance.run_id = Some(manifest.bundle_id.clone());
        // The bundle's model is the one the command read; a report built at another point (a
        // fit's diagnostics, at the fitted model) has named its own, and keeps it.
        if figure.provenance.model_semantic_hash.is_none() {
            figure.provenance.model_id = Some(manifest.model.model_id.clone());
            figure.provenance.model_semantic_hash = Some(manifest.model.semantic_hash.clone());
        }
    }
    figure.provenance.sources.push(source.reference.clone());
}

fn events_of(source: &Source) -> Result<CanonicalEventDocument> {
    Ok(mantra_api::data::load_event_document(&source.bytes)
        .map_err(anyhow::Error::msg)?
        .document)
}

/// The layout-insensitive fingerprint of an event document's records.
fn events_fingerprint(document: &CanonicalEventDocument) -> Result<String> {
    mantra_api::data::semantic_fingerprint(document).map_err(anyhow::Error::msg)
}

pub(super) fn diagnostics_of(path: &Path) -> Result<(PopulationDiagnostics, Source)> {
    let source = match read_source(path, &["population_diagnostics"], "diagnostics report") {
        Ok(source) => source,
        Err(error) => {
            // A fit's bundle without a diagnostics report: its estimates say why (issue #87).
            if let Some(reason) = fit_in_estimates(path).and_then(|fit| {
                fit.single_level()
                    .and_then(|r| r.diagnostics_unavailable.clone())
            }) {
                bail!("{} has no diagnostics report: {reason}", path.display());
            }
            return Err(error);
        }
    };
    let report: PopulationDiagnostics = serde_json::from_slice(&source.bytes)
        .with_context(|| format!("{} is not a diagnostics report", path.display()))?;
    Ok((report, source))
}

fn residual_kind(kind: &str) -> Result<ResidualKind> {
    ResidualKind::parse(kind).ok_or_else(|| {
        anyhow!(
            "unknown residual `{kind}`: one of {}",
            ResidualKind::ALL
                .iter()
                .map(|k| k.name())
                .collect::<Vec<_>>()
                .join(", ")
        )
    })
}

/// A fit's bundle's estimates, read as the typed fit result (issue #339), for why a report is
/// missing (issue #323).
fn fit_in_estimates(path: &Path) -> Option<mantra_api::fit::AnyFitResult> {
    let fit = read_source(
        path,
        &[mantra_api::interop::bundle::FIT_ESTIMATES_KIND],
        "fit result",
    )
    .ok()?;
    mantra_api::fit::AnyFitResult::from_json(&fit.bytes).ok()
}

fn uncertainty_of(path: &Path) -> Result<(UncertaintyReport, Source)> {
    let source = match read_source(
        path,
        &["parameter_uncertainty_report"],
        "parameter uncertainty report",
    ) {
        Ok(source) => source,
        Err(error) => {
            // A fit's bundle whose uncertainty step ended in a named error (issue #323).
            if let Some(reason) = fit_in_estimates(path)
                .and_then(|fit| fit.uncertainty_unavailable().map(str::to_string))
            {
                bail!(
                    "{} has no parameter uncertainty report: {reason}",
                    path.display()
                );
            }
            return Err(error);
        }
    };
    let report: UncertaintyReport = serde_json::from_slice(&source.bytes)
        .with_context(|| format!("{} is not a parameter uncertainty report", path.display()))?;
    Ok((report, source))
}

/// The artifact kind of a simulation whose replicates each draw their parameters from an
/// uncertainty report (`simulate --parameter-uncertainty-report`).
const UNCERTAINTY_SIMULATION_KIND: &str = "parameter_uncertainty_simulation_report";

/// A simulation read for a figure: its report, its source and, where each replicate drew its
/// parameters from an uncertainty report, the note that says so.
type ReadSimulated = (SimulationReport, Source, Option<String>);

/// A simulation report, or a simulation with parameter uncertainty (issue #469), whose wrapped
/// simulation report is what a figure draws: a file of either, or a bundle holding one. The
/// second is never drawn as the first silently: its source is named by its own kind and the
/// figure carries a note.
fn simulation_of(path: &Path) -> Result<ReadSimulated> {
    let mut source = read_source(
        path,
        &["simulation_report", UNCERTAINTY_SIMULATION_KIND],
        "simulation report",
    )?;
    let value: serde_json::Value = serde_json::from_slice(&source.bytes)
        .with_context(|| format!("{} is not a simulation report", path.display()))?;
    if value
        .get("schema_version")
        .and_then(serde_json::Value::as_str)
        != Some(mantra_api::fit::PARAMETER_UNCERTAINTY_SIMULATION_REPORT_SCHEMA)
    {
        let report: SimulationReport = serde_json::from_value(value)
            .with_context(|| format!("{} is not a simulation report", path.display()))?;
        return Ok((report, source, None));
    }
    let wrapped: mantra_api::fit::UncertaintySimulationReport = serde_json::from_value(value)
        .with_context(|| {
            format!(
                "{} is not a simulation with parameter uncertainty",
                path.display()
            )
        })?;
    source.reference.kind = match source.manifest {
        Some(_) => format!("run_bundle:{UNCERTAINTY_SIMULATION_KIND}"),
        None => UNCERTAINTY_SIMULATION_KIND.to_string(),
    };
    let draws = if wrapped.source.qualified {
        "a qualified parameter uncertainty report"
    } else {
        "a parameter uncertainty report that is not qualified, which the simulation accepted"
    };
    let note = format!("each replicate simulates its own parameter draw from {draws}");
    Ok((wrapped.simulation, source, Some(note)))
}

/// An output-trace report read for a profile: the report, its source, the fit run it belongs to
/// where its bundle holds a fit, and that fit's objective.
type ReadTrace = (OutputTraceReport, Source, Option<String>, Option<String>);

/// The output-trace reports at `path` (issue #327): a report file, or every
/// `output_trace_report` artifact of a verified run bundle, in the manifest's order.
fn traces_of(path: &Path) -> Result<Vec<ReadTrace>> {
    let parse = |bytes: &[u8], what: &str| -> Result<OutputTraceReport> {
        serde_json::from_slice(bytes)
            .with_context(|| format!("{what} is not an output-trace report"))
    };
    if !path.is_dir() {
        let source = read_source(path, &["output_trace_report"], "output-trace report")?;
        let report = parse(&source.bytes, &path.display().to_string())?;
        return Ok(vec![(report, source, None, None)]);
    }
    let manifest = verified_manifest(path)?;
    let fit = fit_in_estimates(path);
    let objective = fit.as_ref().map(|f| f.objective_name());
    let fit_run = fit.as_ref().map(|_| manifest.bundle_id.clone());
    let mut out = Vec::new();
    for artifact in manifest
        .artifacts
        .iter()
        .filter(|a| a.kind == "output_trace_report")
    {
        let bytes = fs::read(path.join(&artifact.path))
            .with_context(|| format!("read {}", artifact.path))?;
        let report = parse(&bytes, &format!("{} in {}", artifact.path, path.display()))?;
        let source = Source {
            reference: SourceRef {
                kind: "run_bundle:output_trace_report".into(),
                id: Some(format!("{}/{}", manifest.bundle_id, artifact.path)),
                digest: Some(plot::bytes_digest(&bytes)),
            },
            bytes,
            manifest: Some(manifest.clone()),
        };
        out.push((report, source, fit_run.clone(), objective.clone()));
    }
    if out.is_empty() {
        bail!(
            "the bundle {} holds no output-trace report (an artifact of kind output_trace_report)",
            path.display()
        );
    }
    Ok(out)
}

/// `plot observations --curve-source trace` (issue #327): the events, the diagnostics and the
/// traces read and verified, the profile built by `mantra-plot`'s builder, every source named.
fn observation_profiles(
    events: &Path,
    diagnostics: Option<&Path>,
    traces: &[PathBuf],
    request: &plot::profiles::ProfileRequest,
) -> Result<Figure> {
    let source = read_source(events, &["events"], "event document")?;
    let document = events_of(&source)?;
    let fingerprint = events_fingerprint(&document)?;
    let diagnostics = diagnostics
        .map(|path| -> Result<_> {
            let (report, read) = diagnostics_of(path)?;
            let fit = if path.is_dir() {
                fit_in_estimates(path)
            } else {
                None
            };
            let run = fit
                .as_ref()
                .and_then(|_| read.manifest.as_ref().map(|m| m.bundle_id.clone()));
            Ok((report, read, run, fit.map(|f| f.objective_name())))
        })
        .transpose()?;
    if traces.is_empty() {
        bail!("`--curve-source trace` reads its curves from output-trace reports: give --trace");
    }
    let mut read = Vec::new();
    for path in traces {
        read.extend(traces_of(path)?);
    }
    let objective = diagnostics
        .as_ref()
        .and_then(|(_, _, _, o)| o.clone())
        .or_else(|| read.iter().find_map(|(_, _, _, o)| o.clone()));
    let sources = plot::profiles::ProfileSources {
        events: &document,
        events_fingerprint: &fingerprint,
        diagnostics: diagnostics
            .as_ref()
            .map(|(report, _, run, _)| (report, run.clone())),
        traces: read
            .iter()
            .map(|(report, source, run, _)| plot::profiles::ProfileTrace {
                report,
                digest: source.reference.digest.clone(),
                fit_bundle: run.clone(),
            })
            .collect(),
        objective,
    };
    let mut figure =
        plot::profiles::observation_profiles(request, &sources).map_err(anyhow::Error::msg)?;
    stamp_source(&mut figure, &source);
    if let Some((_, read, _, _)) = &diagnostics {
        stamp_source(&mut figure, read);
    }
    for (_, source, _, _) in &read {
        stamp_source(&mut figure, source);
    }
    Ok(figure)
}

/// A run's name: its bundle's id, or its file's stem.
fn run_name(path: &Path, source: &Source) -> String {
    match &source.manifest {
        Some(m) => m.bundle_id.clone(),
        None => path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string()),
    }
}

fn write_figure(ctx: &Ctx, figure: &Figure, output: Option<&Path>) -> Result<()> {
    let problems = figure.problems(plot_render::SUPPORTED_CAPABILITIES);
    if !problems.is_empty() {
        let text: Vec<String> = problems.iter().map(ToString::to_string).collect();
        bail!("the builder wrote an invalid figure: {}", text.join("; "));
    }
    ctx.write_json(figure, output)
}

/// The `schema_version` a JSON document declares, or empty.
/// `A,B` as two values of `T`.
fn pair<T: std::str::FromStr>(text: &str, flag: &str) -> Result<[T; 2]> {
    let parts: Vec<&str> = text.split(',').map(str::trim).collect();
    match parts.as_slice() {
        [a, b] if !a.is_empty() && !b.is_empty() => match (a.parse(), b.parse()) {
            (Ok(a), Ok(b)) => Ok([a, b]),
            _ => bail!("{flag} takes two values `A,B`; `{text}` is not that"),
        },
        _ => bail!("{flag} takes two values `A,B`; `{text}` is not that"),
    }
}

/// `--axes`' two targets: the text cut at the one comma that is inside no parenthesis or brace, so
/// `factor(A, B)` and a target written as JSON stay whole.
fn axis_targets(text: &str) -> Result<[CoordinateTarget; 2]> {
    let mut depth = 0i32;
    let mut parts = vec![String::new()];
    for c in text.chars() {
        match c {
            '(' | '{' | '[' => depth += 1,
            ')' | '}' | ']' => depth -= 1,
            _ => {}
        }
        if c == ',' && depth == 0 {
            parts.push(String::new());
        } else if let Some(part) = parts.last_mut() {
            part.push(c);
        }
    }
    let [a, b] = parts.as_slice() else {
        bail!("--axes takes two values `A,B`; `{text}` is not that");
    };
    let target = |part: &str| {
        part.parse::<CoordinateTarget>()
            .map_err(|reason| anyhow!("--axes takes two values `A,B`: {reason}"))
    };
    Ok([target(a)?, target(b)?])
}

/// An exploration report with its verified point table.
fn exploration_points(
    source: &Path,
    read: &Source,
    points: Option<&PathBuf>,
) -> Result<(
    mantra_api::explore::ExplorationReport,
    Vec<mantra_api::explore::PointRecord>,
    SourceRef,
)> {
    // A `mantra qsp profile` result carries the explorer's report whole (issue #329); its points
    // are the table the profile wrote beside it.
    let report: mantra_api::explore::ExplorationReport = if schema_of(&read.bytes)
        == mantra_api::qsp::profile::QSP_PROFILE_RESULT_SCHEMA
    {
        let result: mantra_api::qsp::profile::QspProfileResult =
            serde_json::from_slice(&read.bytes)
                .with_context(|| format!("{} is not a QSP profile result", source.display()))?;
        result.exploration
    } else {
        serde_json::from_slice(&read.bytes)
            .with_context(|| format!("{} is not a surface exploration report", source.display()))?
    };
    let table = match (points, source.is_dir()) {
        (Some(path), _) => path.clone(),
        (None, true) => source.join(&report.point_table.filename),
        (None, false) => bail!(
            "a surface exploration report's points are its point table: pass --points, or the run bundle"
        ),
    };
    let text = fs::read_to_string(&table).with_context(|| format!("read {}", table.display()))?;
    let digest = plot::bytes_digest(text.as_bytes());
    if digest != format!("sha256:{}", report.point_table.sha256) {
        bail!(
            "{} is not the report's point table: its digest is {digest}, the report names sha256:{}",
            table.display(),
            report.point_table.sha256
        );
    }
    let (_, rows) = mantra_api::explore::parse_point_stream(&text)
        .map_err(|e| anyhow!("{}: {e}", table.display()))?;
    let reference = SourceRef {
        kind: "surface_exploration_points".into(),
        id: None,
        digest: Some(digest),
    };
    Ok((report, rows, reference))
}

/// How a surface exploration's retained differentials are shown: under the declared Euclidean
/// representation, or raised by a geometry report's information (pushed to `extra`).
fn differential_display(
    draw: &VectorDrawArgs,
    extra: &mut Vec<SourceRef>,
) -> Result<
    Option<(
        mantra_api::geometry::GeometryReport,
        Option<String>,
        SenseArg,
    )>,
> {
    match (&draw.metric, draw.representation, draw.sense) {
        (None, None, _) => bail!(
            "a differential is not a tangent: draw it with `--representation identity-chart-euclidean` (its components, in this chart only), or raise it with `--metric GEOMETRY_REPORT --sense ascent|descent`"
        ),
        (Some(_), Some(_), _) => {
            bail!("--representation draws the differential itself and --metric raises it: give one")
        }
        (None, Some(RepresentationArg::IdentityChartEuclidean), Some(_)) => bail!(
            "--sense is a raised direction's; the differential's components are drawn as they are"
        ),
        (None, Some(RepresentationArg::IdentityChartEuclidean), None) => Ok(None),
        (Some(_), None, None) => {
            bail!("--metric raises the differential: say which way with --sense ascent|descent")
        }
        (Some(path), None, Some(sense)) => {
            let metric = read_source(path, &["geometry_report"], "geometry report")?;
            let report: mantra_api::geometry::GeometryReport =
                serde_json::from_slice(&metric.bytes)
                    .with_context(|| format!("{} is not a geometry report", path.display()))?;
            extra.push(metric.reference.clone());
            Ok(Some((report, metric.reference.digest, sense)))
        }
    }
}

/// A surface exploration's retained differentials over two of its axes, shown as `draw` says.
fn exploration_differentials(
    report: &mantra_api::explore::ExplorationReport,
    rows: &[mantra_api::explore::PointRecord],
    axes: Option<&[CoordinateTarget; 2]>,
    draw: &VectorDrawArgs,
    extra: &mut Vec<SourceRef>,
) -> Result<plot::vector_sources::ReportVectors> {
    differentials_shown(report, rows, axes, draw, extra, false)
}

/// The differentials of [`exploration_differentials`], or with `lifted` each with its frame,
/// height and height change, to be drawn on the exploration's own surface.
fn differentials_shown(
    report: &mantra_api::explore::ExplorationReport,
    rows: &[mantra_api::explore::PointRecord],
    axes: Option<&[CoordinateTarget; 2]>,
    draw: &VectorDrawArgs,
    extra: &mut Vec<SourceRef>,
    lifted: bool,
) -> Result<plot::vector_sources::ReportVectors> {
    use plot::vector_sources as sources;
    let metric = differential_display(draw, extra)?;
    let display = match &metric {
        None => sources::DifferentialDisplay::IdentityChartEuclidean,
        Some((geometry, digest, sense)) => sources::DifferentialDisplay::RaisedOnSlice {
            information: &geometry.information,
            digest: digest.clone(),
            point: "the geometry report's evaluation point".into(),
            sense: match sense {
                SenseArg::Ascent => plot::Sense::Ascent,
                SenseArg::Descent => plot::Sense::Descent,
            },
        },
    };
    if lifted {
        sources::exploration_differentials_lifted(report, rows, &display)
    } else {
        sources::exploration_gradients(report, rows, axes, &display)
    }
    .map_err(anyhow::Error::msg)
}

/// The length, anchor, head and selection `draw` declares, `default` the length where it
/// names none.
fn vector_request(
    draw: &VectorDrawArgs,
    name: &str,
    default: VectorLengthArg,
    default_anchor: VectorAnchorArg,
) -> Result<plot::vectors::VectorRequest> {
    use plot::vectors::Selection;
    let length = match draw.length.unwrap_or(default) {
        VectorLengthArg::Signed => {
            if draw.length_px.is_some() {
                bail!("--length-px is a fixed or direction-only length; `--length signed` takes --scale");
            }
            let Some(scale) = draw.scale else {
                bail!("`--length signed` draws components times a declared factor: give --scale (it is never chosen from the rows)");
            };
            plot::VectorLength::SignedRaw { scale }
        }
        fixed => {
            if draw.scale.is_some() {
                bail!("--scale is the factor of `--length signed`");
            }
            let length_px = draw.length_px.unwrap_or(28.0);
            if fixed == VectorLengthArg::Direction {
                plot::VectorLength::DirectionOnly { length_px }
            } else {
                plot::VectorLength::FixedLength { length_px }
            }
        }
    };
    let selection = match (&draw.ids, draw.budget, &draw.stride) {
        (Some(ids), _, _) => Selection::Ids(
            ids.split(',')
                .map(|id| id.trim().to_string())
                .filter(|id| !id.is_empty())
                .collect(),
        ),
        (None, Some(budget), _) => Selection::SeededRankV1 {
            seed: draw.seed.unwrap_or(0),
            budget,
        },
        (None, None, Some(stride)) => Selection::GridStride {
            stride: pair(stride, "--stride")?,
            offset: match &draw.offset {
                Some(offset) => pair(offset, "--offset")?,
                None => [0, 0],
            },
        },
        (None, None, None) => Selection::All,
    };
    Ok(plot::vectors::VectorRequest {
        name: Some(name.to_string()),
        length,
        anchor: match draw.anchor.unwrap_or(default_anchor) {
            VectorAnchorArg::Tail => plot::VectorAnchor::Tail,
            VectorAnchorArg::Middle => plot::VectorAnchor::Middle,
            VectorAnchorArg::Tip => plot::VectorAnchor::Tip,
        },
        head_px: draw.head_px.unwrap_or(7.0),
        selection,
    })
}

/// The figure of `plot vectors` and where it is written.
fn vectors_figure(args: VectorsArgs) -> Result<(Figure, Option<PathBuf>)> {
    use plot::vector_sources as sources;
    let axes = args.axes.as_deref().map(axis_targets).transpose()?;
    let from_exploration = matches!(
        args.from,
        VectorSourceArg::Gradients | VectorSourceArg::Radial
    );
    if args.from != VectorSourceArg::Gradients {
        for (given, flag) in [
            (args.draw.representation.is_some(), "--representation"),
            (args.draw.metric.is_some(), "--metric"),
            (args.draw.sense.is_some(), "--sense"),
            (args.points.is_some(), "--points"),
        ] {
            if given {
                bail!("{flag} applies to `--from gradients`: a differential is what is represented or raised");
            }
        }
    }
    let read = if from_exploration {
        read_source(
            &args.source,
            &["surface_exploration_report"],
            "surface exploration report",
        )?
    } else {
        read_source(&args.source, &["geometry_report"], "geometry report")?
    };
    let mut extra: Vec<SourceRef> = Vec::new();
    let geometry = |bytes: &[u8], path: &Path| -> Result<mantra_api::geometry::GeometryReport> {
        serde_json::from_slice(bytes)
            .with_context(|| format!("{} is not a geometry report", path.display()))
    };
    let source = match args.from {
        VectorSourceArg::Gradients => {
            let (report, rows, table) =
                exploration_points(&args.source, &read, args.points.as_ref())?;
            extra.push(table);
            exploration_differentials(&report, &rows, axes.as_ref(), &args.draw, &mut extra)?
        }
        VectorSourceArg::Radial => {
            let report: mantra_api::explore::ExplorationReport =
                serde_json::from_slice(&read.bytes).with_context(|| {
                    format!(
                        "{} is not a surface exploration report",
                        args.source.display()
                    )
                })?;
            sources::radial_directions(&report, axes.as_ref()).map_err(anyhow::Error::msg)?
        }
        VectorSourceArg::Tangents => sources::geodesic_tangents(
            &geometry(&read.bytes, &args.source)?,
            axes.as_ref(),
            sources::TangentScale::Chart,
        )
        .map_err(anyhow::Error::msg)?,
        VectorSourceArg::NaturalTangents => sources::geodesic_tangents(
            &geometry(&read.bytes, &args.source)?,
            axes.as_ref(),
            sources::TangentScale::NaturalApproximate,
        )
        .map_err(anyhow::Error::msg)?,
        VectorSourceArg::Displacements => sources::weak_direction_displacements(
            &geometry(&read.bytes, &args.source)?,
            axes.as_ref(),
        )
        .map_err(anyhow::Error::msg)?,
        VectorSourceArg::Eigenaxes => {
            sources::eigenaxes(&geometry(&read.bytes, &args.source)?, axes.as_ref())
                .map_err(anyhow::Error::msg)?
        }
    };
    let default = match args.from {
        VectorSourceArg::Gradients => VectorLengthArg::Direction,
        _ => VectorLengthArg::Fixed,
    };
    let request = vector_request(&args.draw, &source.name, default, VectorAnchorArg::Tail)?;
    let mut figure =
        plot::vectors::vectors(&source.title, &source, &request).map_err(anyhow::Error::msg)?;
    let problems = figure.problems(plot_render::SUPPORTED_CAPABILITIES);
    if let Some(first) = problems.first() {
        bail!("{first}");
    }
    stamp_source(&mut figure, &read);
    figure.provenance.sources.extend(extra);
    Ok((figure, args.output))
}

/// The figure of `plot surface` and where it is written.
/// How `plot decision` lays the candidates out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DecisionViewArg {
    /// Two objectives against each other (`--x`, `--y`; default: the first two).
    Objectives,
    /// Every objective against one decision (`--x`; default: the first).
    Decisions,
    /// A line per archive member over every objective, each scaled over the archive.
    Parallel,
}

/// The arguments of `plot decision`.
#[derive(Debug, Clone, clap::Args)]
pub struct DecisionArgs {
    /// A decision report, or the run bundle holding it.
    source: PathBuf,
    #[arg(long, value_enum, default_value_t = DecisionViewArg::Objectives)]
    view: DecisionViewArg,
    /// `--view objectives`: the objective on x. `--view decisions`: the decision on x (`dose`, or
    /// `dose[1]` for the second value of a banded one).
    #[arg(long)]
    x: Option<String>,
    /// `--view objectives`: the objective on y.
    #[arg(long)]
    y: Option<String>,
    #[arg(long)]
    output: Option<PathBuf>,
}

fn decision_figure(args: &DecisionArgs) -> Result<Figure> {
    use plot::decision::{decision_figure, DecisionView};
    let read = read_source(&args.source, &["decision_report"], "decision report")?;
    let report: mantra_api::design::DecisionReport = serde_json::from_slice(&read.bytes)
        .with_context(|| format!("{} is not a decision report", args.source.display()))?;
    let objective = |k: usize| {
        report
            .pareto
            .as_ref()
            .and_then(|p| p.objectives.get(k))
            .map(|o| o.criterion.clone())
            .unwrap_or_default()
    };
    if args.y.is_some() && args.view != DecisionViewArg::Objectives {
        bail!("--y names the second objective of `--view objectives`");
    }
    let view = match args.view {
        DecisionViewArg::Objectives => DecisionView::Objectives {
            x: args.x.clone().unwrap_or_else(|| objective(0)),
            y: args.y.clone().unwrap_or_else(|| objective(1)),
        },
        DecisionViewArg::Decisions => DecisionView::Decisions {
            coordinate: args.x.clone().unwrap_or_else(|| {
                report
                    .request
                    .decisions
                    .first()
                    .map(|d| d.id.clone())
                    .unwrap_or_default()
            }),
        },
        DecisionViewArg::Parallel if args.x.is_some() => {
            bail!("`--view parallel` draws every objective: it takes no --x")
        }
        DecisionViewArg::Parallel => DecisionView::Parallel,
    };
    decision_figure("decision candidates", &report, &view).map_err(|m| anyhow!(m))
}

fn surface_figure(args: SurfaceArgs) -> Result<(Figure, Option<PathBuf>)> {
    use plot::surface::{surface, SurfaceRequest};
    use plot::surface_sources as sources;
    let read = read_source(
        &args.source,
        &[
            "surface_exploration_report",
            "decision_report",
            "experimental_design_report",
        ],
        "surface exploration, decision or experimental design report",
    )?;
    let schema = schema_of(&read.bytes);
    let sampling = schema == mantra_api::design::sampling::EXPERIMENTAL_DESIGN_REPORT_SCHEMA;
    let decision = sampling || schema == mantra_api::design::DECISION_REPORT_SCHEMA;
    if !args.vectors {
        let mut given = args.draw.given();
        if args.bias_px.is_some() {
            given.push("--bias-px");
        }
        if !given.is_empty() {
            bail!(
                "{} draws the exploration's differentials: give --vectors",
                given.join(", ")
            );
        }
    } else if decision {
        bail!("--vectors draws the differentials a surface exploration retained; a decision or design report holds none");
    }
    let mut extra = Vec::new();
    let mut exploration = None;
    let source = if decision {
        if args.points.is_some() {
            bail!("--points is an exploration's point table; a decision or design report holds its candidates");
        }
        let mut held = Vec::new();
        for hold in &args.hold {
            let (name, value) = hold
                .split_once('=')
                .ok_or_else(|| anyhow!("--hold takes `axis=value`; `{hold}` is not that"))?;
            let value: f64 = value
                .trim()
                .parse()
                .map_err(|_| anyhow!("--hold takes `axis=value`; `{hold}` is not that"))?;
            held.push((name.trim().to_string(), value));
        }
        if sampling {
            // Issue #372: the candidates a design search's grid comparator kept.
            let report: mantra_api::design::sampling::ExperimentalDesignReport =
                serde_json::from_slice(&read.bytes).with_context(|| {
                    format!("{} is not an experimental design report", args.source.display())
                })?;
            if args.criterion.is_some() {
                bail!("--criterion chooses a decision report's criterion; a design report's grid holds its one criterion");
            }
            if args.frame_axis.is_some() {
                bail!("--frame-axis steps a decision grid's axis; hold a design grid's other searched times with --hold");
            }
            let (Some(x), Some(y)) = (&args.x, &args.y) else {
                bail!("a design report's surface is its criterion over two searched times, or over `dose` and one searched time: give --x and --y (`sample`, `group:sample` or, on --x, `dose`)");
            };
            if y == "dose" {
                bail!("dose is drawn on the x axis: give --x dose and the searched time as --y");
            }
            if x == "dose" {
                // Issue #429: the grid the search kept at each dose of its dose axis.
                sources::dose_time_surface(&report, y, &held)
            } else {
                sources::sampling_surface(&report, x, y, &held)
            }
        } else {
            let report: mantra_api::design::DecisionReport = serde_json::from_slice(&read.bytes)
                .with_context(|| format!("{} is not a decision report", args.source.display()))?;
            let (Some(criterion), Some(x), Some(y)) = (&args.criterion, &args.x, &args.y) else {
                bail!("a decision report's surface is a criterion over two axes of its grid: give --criterion, --x and --y");
            };
            sources::decision_surface(&report, criterion, x, y, args.frame_axis.as_deref(), &held)
        }
    } else {
        for (given, flag) in [
            (args.criterion.is_some(), "--criterion"),
            (args.x.is_some(), "--x"),
            (args.y.is_some(), "--y"),
            (!args.hold.is_empty(), "--hold"),
            (args.frame_axis.is_some(), "--frame-axis"),
        ] {
            if given {
                bail!("{flag} chooses a decision report's criterion and axes; an exploration's surface is its evaluand over its two coordinates");
            }
        }
        let (report, rows, table) = exploration_points(&args.source, &read, args.points.as_ref())?;
        extra.push(table);
        let source = sources::exploration_surface(&report, &rows);
        exploration = Some((report, rows));
        source
    }
    .map_err(anyhow::Error::msg)?;
    let projection = match (args.projection, args.distance) {
        (ProjectionArg::Orthographic, None) => plot::Projection::Orthographic,
        (ProjectionArg::Orthographic, Some(_)) => {
            bail!("--distance is a perspective camera's; give --projection perspective")
        }
        (ProjectionArg::Perspective, Some(distance)) => plot::Projection::Perspective { distance },
        (ProjectionArg::Perspective, None) => {
            bail!("a perspective camera stands --distance box units from the box's centre: give it")
        }
    };
    let mut scene = plot::Scene3d {
        camera: plot::Camera {
            azimuth_deg: args.azimuth,
            elevation_deg: args.elevation,
            roll_deg: 0.0,
            projection,
        },
        mesh_lines: args.mesh_lines,
        max_cells: args.max_cells,
        shading: match args.shading {
            ShadingArg::Flat => plot::Shading::FlatV1,
            ShadingArg::TwoSided => plot::Shading::TwoSidedV1,
        },
        ..plot::Scene3d::default()
    };
    if let Some(text) = &args.box_aspect {
        let parts: Vec<f64> = text
            .split(',')
            .map(|p| p.trim().parse::<f64>())
            .collect::<std::result::Result<_, _>>()
            .map_err(|_| anyhow!("--box-aspect takes `X,Y,Z`; `{text}` is not that"))?;
        let [a, b, c] = parts.as_slice() else {
            bail!("--box-aspect takes `X,Y,Z`; `{text}` is not that");
        };
        scene.box_aspect = [*a, *b, *c];
    }
    let request = SurfaceRequest {
        scene,
        palette: match args.palette {
            Some(PaletteArg::Diverging) => plot::PaletteKind::Diverging,
            _ => plot::PaletteKind::Sequential,
        },
        color_limits: args
            .limits
            .as_deref()
            .map(|l| pair::<f64>(l, "--limits"))
            .transpose()?,
        midpoint: args.midpoint,
        poster: args.poster.clone(),
        domains: plot::FrameDomains {
            axes: args.axes_domain.into(),
            color: args.color_domain.into(),
        },
        playback: plot::Playback {
            interval_ms: args.interval_ms,
            repeat: args.looping,
        },
    };
    let framed = source.frame.is_some();
    if !framed
        && (args.poster.is_some()
            || args.axes_domain != DomainArg::Global
            || args.color_domain != DomainArg::Global
            || args.looping)
    {
        bail!("--poster, --axes-domain, --color-domain and --loop set a frame axis; this surface has none");
    }
    let mut figure = surface(&source.title, &source, &request).map_err(anyhow::Error::msg)?;
    if let (true, Some((report, rows))) = (args.vectors, &exploration) {
        let vectors = differentials_shown(report, rows, None, &args.draw, &mut extra, true)?;
        let request = vector_request(
            &args.draw,
            &vectors.name,
            VectorLengthArg::Direction,
            VectorAnchorArg::Middle,
        )?;
        sources::lift_differentials(&mut figure, report, &vectors, &request, args.bias_px)
            .map_err(anyhow::Error::msg)?;
    }
    let problems = figure.problems(plot_render::SUPPORTED_CAPABILITIES);
    if let Some(first) = problems.first() {
        bail!("{first}");
    }
    stamp_source(&mut figure, &read);
    figure.provenance.sources.extend(extra);
    Ok((figure, args.output))
}

/// Draws `figure` in `format` to `output` and returns what the rendering was.
fn draw_to(
    figure: &Figure,
    resolved: &plot::theme::ResolvedTheme,
    settings: &RenderSettings,
    format: Format,
    output: &Path,
) -> Result<RenderRecord> {
    let mut viewer = None;
    let (bytes, rendered) = match format {
        Format::Svg => {
            let rendered = plot_render::render_svg(figure, resolved, settings)?;
            (rendered.svg.clone().into_bytes(), rendered)
        }
        Format::Png => plot_render::render_png(figure, resolved, settings)?,
        Format::Html => {
            let page = plot_render::render_html(figure, resolved, settings)?;
            viewer = Some(plot::ViewerRecord {
                name: plot_render::VIEWER_NAME.into(),
                version: plot_render::VERSION.into(),
                digest: page.viewer_digest.clone(),
            });
            (page.html.into_bytes(), page.poster)
        }
    };
    mantra_api::jobs::write_file_atomically(output, &bytes)
        .with_context(|| format!("write {}", output.display()))?;
    Ok(RenderRecord {
        schema_version: plot::PLOT_RENDER_SCHEMA.into(),
        format: match format {
            Format::Svg => RenderFormat::Svg,
            Format::Png => RenderFormat::Png,
            Format::Html => RenderFormat::Html,
        },
        output: output.display().to_string(),
        width: settings.width,
        height: settings.height,
        dpi: settings.dpi,
        byte_size: bytes.len() as u64,
        byte_digest: plot::bytes_digest(&bytes),
        figure_digest: rendered.figure_digest,
        theme_name: resolved.theme.name.clone(),
        theme_digest: resolved.digest.clone(),
        renderer: BuilderId {
            name: "mantra-plot-render".into(),
            version: plot_render::VERSION.into(),
        },
        font: plot_render::text::FAMILY.into(),
        rendered_notes: rendered.rendered_notes,
        display_labels: rendered.display_labels,
        glyphs: rendered.glyphs,
        scenes: rendered.scenes,
        frame: rendered.frame,
        frames: figure
            .frame_digests()
            .into_iter()
            .map(|(id, digest)| plot::FrameDigest { id, digest })
            .collect(),
        viewer,
    })
}

fn schema_of(bytes: &[u8]) -> String {
    serde_json::from_slice::<serde_json::Value>(bytes)
        .ok()
        .and_then(|v| {
            v.get("schema_version")
                .and_then(|s| s.as_str())
                .map(str::to_string)
        })
        .unwrap_or_default()
}

fn read_spec(path: &Path) -> Result<Figure> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    plot::read_figure(&bytes, plot_render::SUPPORTED_CAPABILITIES)
        .map_err(|e| anyhow!("{}: {e}", path.display()))
}

fn read_theme(name: &str) -> Result<Theme> {
    if let Some(theme) = Theme::built_in(name) {
        return Ok(theme);
    }
    let path = Path::new(name);
    if !path.exists() {
        bail!(
            "`{name}` is neither a built-in theme ({}) nor a theme file",
            Theme::BUILT_IN.join(", ")
        );
    }
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(&bytes)
        .with_context(|| format!("{} is not a plot theme", path.display()))
}

pub(crate) fn run(ctx: &Ctx, action: PlotCommand) -> Result<Exit> {
    match action {
        PlotCommand::Timeline {
            events,
            subject,
            output,
        } => {
            let source = read_source(&events, &["events"], "event document")?;
            let document = events_of(&source)?;
            let mut figure = plot::timeline::event_timeline(&document, subject.as_deref());
            figure.provenance.events_fingerprint = Some(events_fingerprint(&document)?);
            stamp_source(&mut figure, &source);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Observations {
            events,
            subject,
            diagnostics,
            layout,
            curve_source: CurveSource::Trace,
            trace,
            curve,
            endpoint,
            subject_layout,
            record_predictions,
            x_quantity,
            x_path,
            mark_sampled_maximum,
            annotate_covariate,
            max_subjects,
            grouping,
            output,
        } => {
            let curves: Vec<plot::profiles::Curve> = if curve.is_empty() {
                plot::profiles::Curve::ALL.to_vec()
            } else {
                curve.into_iter().map(Into::into).collect()
            };
            let request = plot::profiles::ProfileRequest {
                subjects: subject,
                curves,
                endpoints: endpoint,
                subject_layout: subject_layout.into(),
                endpoint_layout: layout.into(),
                record_predictions,
                x: match x_quantity {
                    Some(id) => plot::profiles::XAxis::Quantity {
                        id,
                        path: x_path.into(),
                    },
                    None => plot::profiles::XAxis::Time,
                },
                mark_sampled_maximum,
                annotate: annotate_covariate,
                max_subjects,
            };
            let mut figure =
                observation_profiles(&events, diagnostics.as_deref(), &trace, &request)?;
            let grouping_request = grouping.request()?;
            if !grouping_request.is_empty() {
                let document = events_of(&read_source(&events, &["events"], "event document")?)?;
                let context =
                    grouping.context(&grouping_request, Some(&events), Some(&document))?;
                group(&mut figure, &grouping_request, &context)?;
            }
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Observations {
            events,
            subject,
            diagnostics,
            layout,
            curve_source: CurveSource::Record,
            trace,
            curve,
            endpoint,
            subject_layout,
            record_predictions,
            x_quantity,
            x_path,
            mark_sampled_maximum,
            annotate_covariate,
            max_subjects,
            grouping,
            output,
        } => {
            // The trace profile's options mean nothing to the record overlay: refused by name.
            for (given, flag) in [
                (!trace.is_empty(), "--trace"),
                (!curve.is_empty(), "--curve"),
                (!endpoint.is_empty(), "--endpoint"),
                (subject_layout != LayoutArg::Panels, "--subject-layout"),
                (record_predictions, "--record-predictions"),
                (x_quantity.is_some(), "--x-quantity"),
                (x_path != XPathArg::Refuse, "--x-path"),
                (mark_sampled_maximum, "--mark-sampled-maximum"),
                (!annotate_covariate.is_empty(), "--annotate-covariate"),
                (
                    max_subjects != plot::profiles::DEFAULT_MAX_SUBJECTS,
                    "--max-subjects",
                ),
            ] {
                if given {
                    bail!("{flag} is read with `--curve-source trace`; the record source draws the diagnostics report's predictions at its records");
                }
            }
            if subject.len() > 1 {
                bail!(
                    "the record source draws one subject's predictions; declare a set of {} subjects with `--curve-source trace`",
                    subject.len()
                );
            }
            let subject = subject.into_iter().next();
            let source = read_source(&events, &["events"], "event document")?;
            let document = events_of(&source)?;
            let mut figure = plot::timeline::observations_vs_time(&document, subject.as_deref());
            figure.provenance.events_fingerprint = Some(events_fingerprint(&document)?);
            stamp_source(&mut figure, &source);
            if let Some(path) = diagnostics {
                let (report, diagnostics_source) = diagnostics_of(&path)?;
                let title = match subject.as_deref() {
                    Some(id) => format!("Observations (subject {id})"),
                    None => "Observations".to_string(),
                };
                let mut fitted =
                    plot::diagnostics::observations_with_predictions(&report, subject.as_deref());
                fitted.title = title;
                figure = plot::fit::overlay_predictions(figure, &fitted);
                figure.provenance.model_id = Some(report.model_id.clone());
                figure.provenance.model_semantic_hash = Some(report.model_hash.clone());
                stamp_source(&mut figure, &diagnostics_source);
            }
            plot::split_by_endpoint(&mut figure, layout.into()).map_err(anyhow::Error::msg)?;
            let grouping_request = grouping.request()?;
            let context = grouping.context(&grouping_request, Some(&events), Some(&document))?;
            group(&mut figure, &grouping_request, &context)?;
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Residuals {
            source,
            kind,
            against,
            subject,
            layout,
            grouping,
            output,
        } => {
            let kind = ResidualKind::parse(&kind).ok_or_else(|| {
                anyhow!(
                    "unknown residual `{kind}`: one of {}",
                    ResidualKind::ALL
                        .iter()
                        .map(|k| k.name())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })?;
            let (report, read) = diagnostics_of(&source)?;
            let against = match against {
                Against::Time => ResidualAxis::Time,
                Against::Prediction => ResidualAxis::Prediction,
            };
            let mut figure =
                plot::diagnostics::residuals(&report, kind, against, subject.as_deref());
            plot::split_by_endpoint(&mut figure, layout.into()).map_err(anyhow::Error::msg)?;
            let grouping_request = grouping.request()?;
            let context = grouping
                .context(&grouping_request, Some(&source), None)?
                .with_universe(diagnostics_universe(&report));
            group(&mut figure, &grouping_request, &context)?;
            figure.provenance.model_id = Some(report.model_id.clone());
            figure.provenance.model_semantic_hash = Some(report.model_hash.clone());
            stamp_source(&mut figure, &read);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::GoodnessOfFit {
            source,
            against,
            view,
            bins,
            simulation,
            endpoint,
            log,
            grouping,
            output,
        } => {
            let kind = PredictionKind::parse(&against).ok_or_else(|| {
                anyhow!(
                    "unknown prediction `{against}`: one of {}",
                    PredictionKind::ALL
                        .iter()
                        .map(|k| k.name())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })?;
            let (report, read) = diagnostics_of(&source)?;
            let means = match (&simulation, kind) {
                (Some(path), PredictionKind::Epred) => {
                    let (simulated, _, drawn) = simulation_of(path)?;
                    if drawn.is_some() {
                        bail!(
                            "{} is a simulation with parameter uncertainty; an EPRED is the mean over replicates of one set of parameter values",
                            path.display()
                        );
                    }
                    Some(
                        plot::diagnostics::SimulationMeans::from_simulation(
                            &simulated,
                            &report.model_hash,
                        )
                        .map_err(anyhow::Error::msg)?,
                    )
                }
                (Some(_), _) => bail!("--simulation is read only for --against epred"),
                (None, _) => None,
            };
            let grouping_request = grouping.request()?;
            let context = grouping
                .context(&grouping_request, Some(&source), None)?
                .with_universe(diagnostics_universe(&report));
            let mut figure = match (view.as_str(), bins) {
                ("scatter", None) => plot::diagnostics::goodness_of_fit(
                    &report,
                    kind,
                    endpoint.as_deref(),
                    log,
                    means.as_ref(),
                )
                .and_then(|mut figure| {
                    plot::grouping::apply(&mut figure, &grouping_request, &context)?;
                    Ok(figure)
                }),
                ("scatter", Some(_)) => bail!("--bins belongs to --view calibration"),
                ("calibration", Some(bins)) => {
                    if log {
                        bail!("--log belongs to --view scatter");
                    }
                    // Each group's bins are formed from its own records (issue #441).
                    plot::grouping::regroup(
                        &report.residuals,
                        residual_identity,
                        &grouping_request,
                        &context,
                        true,
                        "record",
                        |subset| {
                            let mut part = report.clone();
                            part.residuals = subset.to_vec();
                            plot::diagnostics::calibration(
                                &part,
                                kind,
                                endpoint.as_deref(),
                                bins,
                                means.as_ref(),
                            )
                        },
                    )
                }
                ("calibration", None) => {
                    bail!("--view calibration needs a declared --bins")
                }
                (other, _) => bail!("unknown view `{other}`: scatter or calibration"),
            }
            .map_err(anyhow::Error::msg)?;
            figure.provenance.model_id = Some(report.model_id.clone());
            figure.provenance.model_semantic_hash = Some(report.model_hash.clone());
            stamp_source(&mut figure, &read);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::RandomEffects {
            source,
            view,
            level,
            covariate,
            events,
            standardized,
            layout,
            max_panels,
            grouping,
            output,
        } => {
            use plot::random_effects as effects;
            if max_panels == 0 {
                bail!("--max-panels: at least one");
            }
            if covariate.is_some() != (view == EffectView::Covariate) {
                bail!("--covariate names the covariate of `--view covariate`, and that view needs one");
            }
            if events.is_some() && view != EffectView::Covariate {
                bail!("--events is read by `--view covariate` only");
            }
            let (report, read) = diagnostics_of(&source)?;
            let level = match level {
                EffectLevel::Subject => effects::Level::Subject,
                EffectLevel::Occasion => effects::Level::Occasion,
                EffectLevel::Group => effects::Level::Group,
            };
            let samples = match level {
                effects::Level::Subject => effects::eta_samples(&report),
                effects::Level::Occasion => effects::kappa_samples(&report),
                effects::Level::Group => effects::group_kappa_samples(&report),
            }
            .map_err(|e| anyhow!("{}: {e}", source.display()))?;
            let views = effects::EffectViews {
                level,
                layout: layout.into(),
                max_panels,
                standardized,
            };
            let mut event_source = None;
            let grouping_request = grouping.request()?;
            let context = grouping.context(&grouping_request, Some(&source), None)?;
            let mut figure = match view {
                EffectView::Distribution | EffectView::Qq if !grouping_request.is_empty() => {
                    // Each group's distribution is formed from its own estimates (issue #441);
                    // shrinkage and the SHASH diagnostic are the report's, over every subject,
                    // so a group's panel states neither.
                    let flat: Vec<(usize, usize)> = samples
                        .iter()
                        .enumerate()
                        .flat_map(|(k, s)| (0..s.values.len()).map(move |i| (k, i)))
                        .collect();
                    plot::grouping::regroup(
                        &flat,
                        |&(k, i)| plot::grouping::RowIdentity::of(&samples[k].identity[i], None),
                        &grouping_request,
                        &context,
                        view == EffectView::Qq,
                        "estimate",
                        |subset| {
                            let mut parts: Vec<effects::EffectSample> = samples
                                .iter()
                                .map(|s| effects::EffectSample {
                                    values: Vec::new(),
                                    identity: Vec::new(),
                                    labels: Vec::new(),
                                    shrinkage_percent: None,
                                    shash: None,
                                    shash_note: None,
                                    shash_classification: None,
                                    ..s.clone()
                                })
                                .collect();
                            for &(k, i) in subset {
                                parts[k].values.push(samples[k].values[i]);
                                parts[k].identity.push(samples[k].identity[i].clone());
                                parts[k].labels.push(samples[k].labels[i].clone());
                            }
                            parts.retain(|p| !p.values.is_empty());
                            match view {
                                EffectView::Qq => effects::qq_figure(&parts, &views),
                                _ => effects::distribution_figure(&parts, &views),
                            }
                        },
                    )
                    .map(|mut figure| {
                        figure.notes.push(
                            "shrinkage and the SHASH diagnostic are the report's, over every \
                             subject: no group's panel states them"
                                .into(),
                        );
                        figure
                    })
                }
                EffectView::Distribution => effects::distribution_figure(&samples, &views),
                EffectView::Qq => effects::qq_figure(&samples, &views),
                EffectView::Covariate => {
                    let path = events.as_deref().unwrap_or(&source);
                    // The hint covers both failures: a file that cannot be read, and one that is
                    // read but is not an event document (issue #324: only the first had it).
                    let hint = "--view covariate reads the covariate from an event document: pass --events, or a run bundle";
                    let events_read = read_source(path, &["events"], "event document").context(hint)?;
                    let document = events_of(&events_read).context(hint)?;
                    let declared = effects::baseline_covariate(
                        &document,
                        covariate.as_deref().unwrap_or_default(),
                    )
                    .map_err(anyhow::Error::msg)?;
                    let figure = effects::covariate_figure(&samples, &views, &declared)
                        .and_then(|mut figure| {
                            plot::grouping::apply(&mut figure, &grouping_request, &context)?;
                            Ok(figure)
                        });
                    event_source = Some((events_read, events_fingerprint(&document)?));
                    figure
                }
            }
            .map_err(anyhow::Error::msg)?;
            figure.provenance.model_id = Some(report.model_id.clone());
            figure.provenance.model_semantic_hash = Some(report.model_hash.clone());
            stamp_source(&mut figure, &read);
            if let Some((events_read, fingerprint)) = event_source {
                figure.provenance.events_fingerprint = Some(fingerprint);
                if events_read.reference != read.reference {
                    stamp_source(&mut figure, &events_read);
                }
            }
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Shrinkage {
            source,
            grouping,
            output,
        } => {
            plot::grouping::refuse(
                &grouping.request()?,
                "shrinkage",
                "it is one statistic over every subject, computed by the diagnostics; a shrinkage \
                 per group is an analysis of its own, not a grouping of the figure",
            )
            .map_err(anyhow::Error::msg)?;
            let (report, read) = diagnostics_of(&source)?;
            let mut figure = plot::diagnostics::eta_shrinkage(&report);
            figure.provenance.model_id = Some(report.model_id.clone());
            figure.provenance.model_semantic_hash = Some(report.model_hash.clone());
            stamp_source(&mut figure, &read);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Simulation {
            source,
            subject,
            replicate,
            values,
            layout,
            grouping,
            output,
        } => {
            let (report, read, drawn) = simulation_of(&source)?;
            let mut figure = plot::simulation::simulated_observations(
                &report,
                subject.as_deref(),
                replicate,
                values.into(),
                layout.into(),
            )
            .map_err(anyhow::Error::msg)?;
            let grouping_request = grouping.request()?;
            let context = grouping.context(&grouping_request, Some(&source), None)?;
            group(&mut figure, &grouping_request, &context)?;
            figure.notes.extend(drawn);
            stamp_source(&mut figure, &read);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::PosteriorTrace {
            source,
            coordinate,
            hyperparameter,
            transform,
            label,
            y_min,
            y_max,
            layout,
            output,
        } => {
            let read = crate::posterior_cli::read_posterior_draws(&source)?;
            let traced = match (coordinate, hyperparameter) {
                (Some(target), _) => plot::posterior::Traced::Coordinate(
                    target
                        .parse()
                        .map_err(|m: String| anyhow!("--coordinate: {m}"))?,
                ),
                (None, Some(name)) => plot::posterior::Traced::Hyperparameter(name),
                (None, None) => bail!("name what to draw with --coordinate or --hyperparameter"),
            };
            let options = plot::posterior::TraceOptions {
                transform: match transform {
                    DrawTransformArg::Identity => plot::posterior::DrawTransform::Identity,
                    DrawTransformArg::Natural => plot::posterior::DrawTransform::Natural,
                    DrawTransformArg::Exp => plot::posterior::DrawTransform::Exp,
                },
                label,
                limits: y_min.zip(y_max).map(|(low, high)| [low, high]),
            };
            let mut figure = plot::posterior::posterior_trace(
                &read.sample,
                &read.draws,
                &traced,
                &options,
                layout.into(),
            )
            .map_err(anyhow::Error::msg)?;
            figure.provenance.bundle_id = read.bundle_id.clone();
            figure.provenance.run_id = read.bundle_id.clone();
            figure.provenance.sources.push(SourceRef {
                kind: match &read.bundle_id {
                    Some(_) => format!("run_bundle:{}", bundle::FIT_STAGE_RESULT_KIND),
                    None => bundle::FIT_STAGE_RESULT_KIND.to_string(),
                },
                id: read.bundle_id,
                digest: Some(read.digest),
            });
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Trace { source, output } => {
            let read = read_source(&source, &[bundle::FIT_ESTIMATES_KIND], "fit result")?;
            let value: serde_json::Value = serde_json::from_slice(&read.bytes)
                .with_context(|| format!("{} is not JSON", source.display()))?;
            let iterations = plot::fit::trace_of_result(&value).ok_or_else(|| {
                anyhow!(
                    "{} holds no `iterations`: it is not a fit result with a trace",
                    source.display()
                )
            })?;
            let objective = value
                .get("marginal_approximation")
                .and_then(|m| m.get("kind").or(Some(m)))
                .and_then(|k| k.as_str())
                .map(str::to_string);
            let title = match &objective {
                Some(o) => format!("Fit trace · {o}"),
                None => "Fit trace".to_string(),
            };
            let mut figure = plot::fit::fit_trace(&title, &iterations);
            figure.provenance.objective = objective;
            stamp_source(&mut figure, &read);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::ResidualHistogram {
            source,
            kind,
            subject,
            grouping,
            output,
        } => {
            let kind = residual_kind(&kind)?;
            let (report, read) = diagnostics_of(&source)?;
            let grouping_request = grouping.request()?;
            let context = grouping.context(&grouping_request, Some(&source), None)?;
            // Each group's bins are formed from its own records (issue #441).
            let mut figure = plot::grouping::regroup(
                &report.residuals,
                residual_identity,
                &grouping_request,
                &context,
                false,
                "record",
                |subset| {
                    let mut part = report.clone();
                    part.residuals = subset.to_vec();
                    plot::diagnostics::residual_histogram(&part, kind, subject.as_deref())
                        .map_err(|e| e.to_string())
                },
            )
            .map_err(|e| anyhow!("{e}"))?;
            figure.provenance.model_id = Some(report.model_id.clone());
            stamp_source(&mut figure, &read);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::ResidualQq {
            source,
            kind,
            subject,
            grouping,
            output,
        } => {
            let kind = residual_kind(&kind)?;
            let (report, read) = diagnostics_of(&source)?;
            let grouping_request = grouping.request()?;
            let context = grouping.context(&grouping_request, Some(&source), None)?;
            // Each group's quantiles are formed from its own records (issue #441).
            let mut figure = plot::grouping::regroup(
                &report.residuals,
                residual_identity,
                &grouping_request,
                &context,
                true,
                "record",
                |subset| {
                    let mut part = report.clone();
                    part.residuals = subset.to_vec();
                    plot::diagnostics::residual_qq(&part, kind, subject.as_deref())
                        .map_err(|e| e.to_string())
                },
            )
            .map_err(|e| anyhow!("{e}"))?;
            figure.provenance.model_id = Some(report.model_id.clone());
            stamp_source(&mut figure, &read);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Forest {
            sources,
            level,
            scale,
            relative_to,
            half_eye,
            layout,
            grouping,
            output,
        } => {
            if sources.is_empty() {
                bail!("a forest needs at least one uncertainty report or run bundle");
            }
            if !(level > 0.0 && level < 1.0) {
                bail!("--level {level} is not in (0, 1)");
            }
            let read = sources
                .iter()
                .map(|p| uncertainty_of(p).map(|(r, s)| (run_name(p, &s), r, s)))
                .collect::<Result<Vec<_>>>()?;
            let runs: Vec<plot::uncertainty::NamedReport> = read
                .iter()
                .map(|(name, report, source)| plot::uncertainty::NamedReport {
                    name: name.clone(),
                    report,
                    source: Some(source.reference.clone()),
                })
                .collect();
            let scale = match scale {
                IntervalScaleArg::Natural => plot::uncertainty::IntervalScale::Natural,
                IntervalScaleArg::Chart => plot::uncertainty::IntervalScale::Chart,
            };
            let mut figure = plot::uncertainty::forest(
                "Estimates",
                &runs,
                &plot::uncertainty::ModelForest {
                    level,
                    scale,
                    relative_to,
                    half_eye,
                    layout: layout.into(),
                },
            )
            .map_err(|e| anyhow!("{e}"))?;
            let grouping_request = grouping.request()?;
            let context = grouping.context(&grouping_request, None, None)?;
            group(&mut figure, &grouping_request, &context)?;
            if let [(_, _, source)] = read.as_slice() {
                stamp_source(&mut figure, source);
                figure.provenance.sources.dedup();
            }
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::ExposureForest {
            sources,
            reference,
            metrics,
            level,
            band,
            band_label,
            paired,
            half_eye,
            layout,
            grouping,
            output,
        } => {
            let mut read = Vec::new();
            for source in &sources {
                let (label, path) = source
                    .split_once('=')
                    .ok_or_else(|| anyhow!("`{source}` is not LABEL=PATH"))?;
                let source = read_source(
                    Path::new(path),
                    &["derived_metric_report"],
                    "derived metric report",
                )?;
                let report: mantra_api::engine::derived_metrics::DerivedMetricReport =
                    serde_json::from_slice(&source.bytes)
                        .with_context(|| format!("{path} is not a derived metric report"))?;
                read.push((label.to_string(), report, source));
            }
            let metric_sources: Vec<plot::forest::MetricSource> = read
                .iter()
                .map(|(label, report, _)| plot::forest::MetricSource {
                    label: label.clone(),
                    report,
                })
                .collect();
            let (rows, notes) = plot::forest::exposure_rows(
                &metric_sources,
                &reference,
                &metrics,
                level,
                if paired {
                    plot::forest::Pairing::ByRealisation
                } else {
                    plot::forest::Pairing::ReferenceMedian
                },
            )
            .map_err(|e| anyhow!("{e}"))?;
            let mut request = plot::forest::ForestRequest::new(
                Scale::continuous(format!("ratio to {reference}"))
                    .with_transform(plot::Transform::Log10),
            );
            request.reference = Some(1.0);
            request.half_eye = half_eye;
            request.layout = layout.into();
            if let Some(band) = band {
                let (a, b) = band
                    .split_once(':')
                    .ok_or_else(|| anyhow!("--band `{band}` is not FROM:TO"))?;
                request.band = Some(plot::forest::Band {
                    from: a.trim().parse()?,
                    to: b.trim().parse()?,
                    label: band_label,
                });
            }
            let mut figure = plot::forest::forest("Exposure by scenario", &rows, &request)
                .map_err(|e| anyhow!("{e}"))?;
            let grouping_request = grouping.request()?;
            let context = grouping.context(&grouping_request, None, None)?;
            group(&mut figure, &grouping_request, &context)?;
            figure.notes.extend(notes);
            for (_, _, source) in &read {
                stamp_source(&mut figure, source);
            }
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Correlation {
            source,
            minimum_abs,
            output,
        } => {
            let (report, read) = uncertainty_of(&source)?;
            let mut figure = plot::uncertainty::correlation(
                "Correlation of the estimates",
                &report,
                minimum_abs,
            )
            .ok_or_else(|| anyhow!("{} reports no correlation matrix", source.display()))?;
            stamp_source(&mut figure, &read);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Spectrum { source, output } => {
            let read = read_source(
                &source,
                &["parameter_uncertainty_report", "geometry_report"],
                "parameter uncertainty or geometry report",
            )?;
            let name = run_name(&source, &read);
            let mut figure =
                if schema_of(&read.bytes) == mantra_api::geometry::GEOMETRY_REPORT_SCHEMA {
                    let report: mantra_api::geometry::GeometryReport =
                        serde_json::from_slice(&read.bytes).with_context(|| {
                            format!("{} is not a geometry report", source.display())
                        })?;
                    plot::slices::geometry_spectrum(&name, &report)
                } else {
                    let (report, _) = uncertainty_of(&source)?;
                    plot::uncertainty::spectrum(&name, &report)
                        .ok_or_else(|| anyhow!("{} reports no metric spectrum", source.display()))?
                };
            stamp_source(&mut figure, &read);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Comparison {
            project,
            comparison,
            view,
            candidate,
            output,
        } => {
            let store = mantra_api::project::Store::open(&project).map_err(anyhow::Error::msg)?;
            let id = store.resolve(&comparison).map_err(anyhow::Error::msg)?;
            let record = store.comparison(&id).map_err(anyhow::Error::msg)?;
            let index = match &candidate {
                None => 1,
                Some(attempt) => record
                    .results
                    .iter()
                    .position(|r| &r.attempt_id == attempt)
                    .filter(|i| *i > 0)
                    .ok_or_else(|| {
                        anyhow!(
                            "{attempt} is not a compared candidate of {id} (candidates: {})",
                            record.results[1..]
                                .iter()
                                .map(|r| r.attempt_id.as_str())
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    })?,
            };
            if candidate.is_some() && view != ComparisonViewArg::Subjects {
                bail!("--candidate chooses the subjects view's candidate; the other views draw every run");
            }
            let view = match view {
                ComparisonViewArg::Estimates => plot::project_comparison::ComparisonView::Estimates,
                ComparisonViewArg::Spectrum => plot::project_comparison::ComparisonView::Spectrum,
                ComparisonViewArg::Subjects => plot::project_comparison::ComparisonView::Subjects,
            };
            let mut figure = plot::project_comparison::comparison_figure(&record, view, index)
                .map_err(anyhow::Error::msg)?;
            figure.provenance.sources.push(SourceRef {
                kind: "comparison".into(),
                id: Some(id.clone()),
                digest: None,
            });
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Slice {
            source,
            points,
            layout,
            view,
            contour_levels,
            value_transform,
            palette,
            limits,
            midpoint,
            out_of_range,
            contour_missing,
            strip_height,
            aspect,
            vectors,
            draw,
            output,
        } => {
            if !vectors {
                let given = draw.given();
                if !given.is_empty() {
                    bail!(
                        "{} draws the exploration's differentials: give --vectors",
                        given.join(", ")
                    );
                }
            }
            let contour = ContourArgs {
                levels: contour_levels,
                value_transform,
                palette,
                limits,
                midpoint,
                out_of_range,
                missing: contour_missing,
                strip_height,
            };
            let given = contour.given();
            if view == SurfaceViewArg::Tiles && !given.is_empty() {
                bail!(
                    "{} applies to a contour view (--view contours, filled-contours, tiles-contours or gradient-contours); the tile view takes none",
                    given.join(", ")
                );
            }
            if view != SurfaceViewArg::GradientContours && contour.strip_height.is_some() {
                bail!("--strip-height applies to the gradient-contours view only");
            }
            let request = contour.request()?;
            let mut extra: Vec<SourceRef> = Vec::new();
            let mut read = read_source(
                &source,
                &["surface_exploration_report", "geometry_report"],
                "surface exploration or geometry report",
            )?;
            let schema = schema_of(&read.bytes);
            if schema == mantra_api::qsp::profile::QSP_PROFILE_RESULT_SCHEMA {
                read.reference.kind = "qsp_profile_result".into();
            }
            let mut figure = if schema == mantra_api::geometry::GEOMETRY_REPORT_SCHEMA {
                if points.is_some() {
                    bail!("--points is a surface exploration's point table; a geometry report holds its probes");
                }
                if view != SurfaceViewArg::Tiles {
                    bail!("a geometry report's profile probes are curves: a contour view is of a surface exploration over two coordinates");
                }
                if aspect.is_some() {
                    bail!("--aspect is of a surface exploration over two coordinates; a geometry report's profile probes are curves");
                }
                if vectors {
                    bail!("--vectors draws a surface exploration's differentials over its surface; a geometry report's profile probes are curves");
                }
                let report: mantra_api::geometry::GeometryReport =
                    serde_json::from_slice(&read.bytes).with_context(|| {
                        format!("{} is not a geometry report", source.display())
                    })?;
                plot::slices::profile_probe_slices(&report, layout.into())
                    .map_err(anyhow::Error::msg)?
            } else {
                let (report, rows, table) = exploration_points(&source, &read, points.as_ref())?;
                let mut figure =
                    plot::slices::exploration_surface(&report, &rows, view.into(), &request)
                        .map_err(anyhow::Error::msg)?;
                if let Some(AspectArg::Equal) = aspect {
                    plot::slices::declare_equal_aspect(&mut figure, &report)
                        .map_err(|e| anyhow!("--aspect equal: {e}"))?;
                }
                if vectors {
                    extra.push(table);
                    let differentials =
                        exploration_differentials(&report, &rows, None, &draw, &mut extra)?;
                    let request = vector_request(
                        &draw,
                        &differentials.name,
                        VectorLengthArg::Direction,
                        VectorAnchorArg::Middle,
                    )?;
                    plot::slices::overlay_differentials(
                        &mut figure,
                        &report,
                        &rows,
                        &differentials,
                        &request,
                    )
                    .map_err(anyhow::Error::msg)?;
                    let problems = figure.problems(plot_render::SUPPORTED_CAPABILITIES);
                    if let Some(first) = problems.first() {
                        bail!("{first}");
                    }
                }
                figure
            };
            stamp_source(&mut figure, &read);
            figure.provenance.sources.extend(extra);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::CovariateEffects(args) => covariates::run_effects(ctx, args)?,
        PlotCommand::FremVariability(args) => covariates::run_variability(ctx, args)?,
        PlotCommand::CovariateSearch(args) => covariates::run_search(ctx, args)?,
        PlotCommand::CovariateCorrelation(args) => covariates::run_correlation(ctx, args)?,
        PlotCommand::Decision(args) => {
            let figure = decision_figure(&args)?;
            write_figure(ctx, &figure, args.output.as_deref())?;
        }
        PlotCommand::Vectors(args) => {
            let (figure, output) = vectors_figure(args)?;
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Surface(args) => {
            let (figure, output) = surface_figure(args)?;
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Frames(args) => {
            let figure = read_spec(&args.spec)?;
            if figure.frame.is_none() {
                bail!(
                    "{} has no frame axis: draw it with `plot render`",
                    args.spec.display()
                );
            }
            let resolved = resolve(&read_theme(&args.theme)?, &[])
                .map_err(|problems| anyhow!("the theme is invalid: {}", problems.join("; ")))?;
            fs::create_dir_all(&args.output_dir)
                .with_context(|| format!("create {}", args.output_dir.display()))?;
            let extension = match args.format {
                Format::Svg => "svg",
                Format::Png => "png",
                Format::Html => bail!(
                    "one HTML page holds every frame: draw it with `plot render --format html`"
                ),
            };
            let ids: Vec<String> = figure.frame_ids().iter().map(|s| s.to_string()).collect();
            let width = ids.len().to_string().len();
            let mut records = Vec::new();
            for (k, id) in ids.iter().enumerate() {
                let settings = RenderSettings {
                    width: args.width,
                    height: args.height,
                    dpi: args.dpi,
                    frame: Some(id.clone()),
                    ..RenderSettings::default()
                };
                let output = args
                    .output_dir
                    .join(format!("{:0width$}.{extension}", k + 1));
                records.push(draw_to(
                    &figure,
                    &resolved,
                    &settings,
                    args.format,
                    &output,
                )?);
            }
            ctx.write_json(&records, None)?;
        }
        PlotCommand::Sensitivity {
            source,
            view,
            subject,
            metric,
            quantity,
            layout,
            output,
        } => {
            let read = read_source(
                &source,
                &["local_sensitivity_report"],
                "local sensitivity report",
            )?;
            let report: mantra_api::explore::SensitivityReport =
                serde_json::from_slice(&read.bytes).with_context(|| {
                    format!("{} is not a local sensitivity report", source.display())
                })?;
            let mut figure = match view {
                SensitivityView::Trajectory => {
                    if metric.is_some() || quantity != MetricQuantity::Value {
                        bail!("--metric and --quantity choose the tornado's metric");
                    }
                    plot::sensitivity::trajectory_figure(&report, subject.as_deref(), layout.into())
                }
                SensitivityView::Tornado => plot::sensitivity::tornado_figure(
                    &report,
                    subject.as_deref(),
                    metric.as_deref(),
                    match quantity {
                        MetricQuantity::Value => "value",
                        MetricQuantity::Time => "time",
                    },
                ),
            }
            .map_err(anyhow::Error::msg)?;
            stamp_source(&mut figure, &read);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::QspFit {
            source,
            grouping,
            output,
        } => {
            let bytes =
                std::fs::read(&source).with_context(|| format!("read {}", source.display()))?;
            let view: mantra_api::qsp::trajectories::Trajectories = serde_json::from_slice(&bytes)
                .with_context(|| format!("parse {} as QSP trajectories", source.display()))?;
            let mut figure = plot::qsp::fitted(&view).map_err(anyhow::Error::msg)?;
            let grouping_request = grouping.request()?;
            let context = grouping.context(&grouping_request, None, None)?;
            group(&mut figure, &grouping_request, &context)?;
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Trajectories {
            source,
            subject,
            limit,
            layout,
            grouping,
            output,
        } => {
            let (report, read, drawn) = simulation_of(&source)?;
            let mut figure =
                plot::simulation::trajectories(&report, subject.as_deref(), limit, layout.into())
                    .map_err(anyhow::Error::msg)?;
            let grouping_request = grouping.request()?;
            let context = grouping.context(&grouping_request, Some(&source), None)?;
            group(&mut figure, &grouping_request, &context)?;
            figure.notes.extend(drawn);
            stamp_source(&mut figure, &read);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Envelope {
            source,
            lower,
            upper,
            minimum,
            values,
            layout,
            grouping,
            output,
        } => {
            if !(0.0..1.0).contains(&lower) || !(lower < upper && upper <= 1.0) {
                bail!(
                    "--lower {lower} and --upper {upper} are not probabilities with lower < upper"
                );
            }
            let (report, read, drawn) = simulation_of(&source)?;
            let grouping_request = grouping.request()?;
            let context = grouping.context(&grouping_request, Some(&source), None)?;
            // Each group's envelope is formed from its own subjects (issue #441).
            let mut figure = plot::grouping::regroup(
                &report.records,
                |r| plot::grouping::RowIdentity {
                    subject: Some(r.subject.0.clone()),
                    source_row: Some(r.source_row as u64),
                    replicate: Some(r.replicate as u64),
                    endpoint: r.endpoint.as_ref().map(|e| e.0.clone()),
                    state: Some(state_name(r.record_state)),
                    time: Some(r.time),
                },
                &grouping_request,
                &context,
                true,
                "record",
                |subset| {
                    let mut part = report.clone();
                    part.records = subset.to_vec();
                    plot::simulation::envelope(
                        &part,
                        lower,
                        upper,
                        minimum,
                        values.into(),
                        layout.into(),
                    )
                },
            )
            .map_err(anyhow::Error::msg)?;
            figure.notes.extend(drawn);
            stamp_source(&mut figure, &read);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Ridgeline {
            sources,
            windows,
            values,
            design_records,
            log,
            overlap,
            points,
            layout,
            shared_heights,
            fill,
            label,
            unit,
            time_unit,
            output,
        } => {
            let split = |text: &str, what: &str| -> Result<(String, String)> {
                text.split_once('=')
                    .map(|(a, b)| (a.to_string(), b.to_string()))
                    .ok_or_else(|| anyhow!("`{text}` is not LABEL={what}"))
            };
            let mut window_of = std::collections::BTreeMap::new();
            for w in &windows {
                let (label, range) = split(w, "START:END")?;
                let (a, b) = range
                    .split_once(':')
                    .ok_or_else(|| anyhow!("the window `{w}` is not LABEL=START:END"))?;
                let (a, b): (f64, f64) = (a.trim().parse()?, b.trim().parse()?);
                if b.partial_cmp(&a) != Some(std::cmp::Ordering::Greater) {
                    bail!("the window `{w}` is empty");
                }
                window_of.insert(label, (a, b));
            }
            let mut samples = Vec::new();
            let mut notes = Vec::new();
            let mut reads = Vec::new();
            for source in &sources {
                let (label, path) = split(source, "PATH")?;
                let (report, read, drawn) = simulation_of(Path::new(&path))?;
                let (mut s, n) = plot::simulation::time_samples(
                    &report,
                    &label,
                    values.into(),
                    window_of.remove(&label),
                    !design_records,
                );
                samples.append(&mut s);
                notes.extend(n);
                notes.extend(drawn.map(|note| format!("{label}: {note}")));
                reads.push(read);
            }
            if let Some(unused) = window_of.keys().next() {
                bail!("the window for `{unused}` names no --source");
            }
            let value_scale = Scale::continuous(label)
                .with_unit(unit)
                .with_transform(if log {
                    plot::Transform::Log10
                } else {
                    plot::Transform::Linear
                });
            let mut figure = plot::distribution::time_ridgeline(
                "Simulated distribution over time",
                value_scale,
                Scale::continuous("Time").with_unit(time_unit),
                &samples,
                &plot::distribution::TimeRidgeRequest {
                    density: plot::stat::DensityRequest {
                        cut: 1.0,
                        points,
                        ..plot::stat::DensityRequest::default()
                    },
                    fill: fill.map(|f| match f {
                        RidgeFillArg::Occlude => plot::distribution::RidgeFill::Occlude,
                        RidgeFillArg::Translucent => plot::distribution::RidgeFill::Translucent,
                        RidgeFillArg::Transparent => plot::distribution::RidgeFill::Transparent,
                    }),
                    heights: if shared_heights {
                        plot::distribution::RidgeHeights::Shared
                    } else {
                        plot::distribution::RidgeHeights::PerRidge
                    },
                    overlap,
                    layout: layout.into(),
                },
            )
            .map_err(|e| anyhow!("{e}"))?;
            figure.notes.extend(notes);
            for read in &reads {
                stamp_source(&mut figure, read);
            }
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Vpc {
            source,
            points,
            layout,
            censored_fraction,
            unit,
            y_scale,
            view,
            percentiles,
            against,
            labels,
            grouping,
            output,
        } => {
            plot::grouping::refuse(
                &grouping.request()?,
                "a VPC",
                "its groups are the request's strata (`mantra vpc`, the request's `strata`), \
                 which form each stratum's simulated intervals; the figure draws them",
            )
            .map_err(anyhow::Error::msg)?;
            let read = read_source(&source, &["vpc_summary"], "VPC summary")?;
            let schema = serde_json::from_slice::<serde_json::Value>(&read.bytes)
                .ok()
                .and_then(|v| {
                    v.get("schema_version")
                        .and_then(|s| s.as_str())
                        .map(str::to_string)
                })
                .unwrap_or_default();
            let layout: plot::GroupLayout = layout.into();
            use mantra_api::predictive_check::{categorical, derived, event_process, survival};
            if against.is_some() && schema != mantra_api::predictive_check::vpc::VPC_SUMMARY_SCHEMA
            {
                bail!("--against draws a matched pair of continuous VPC summaries; this summary is {schema}");
            }
            if y_scale != YScaleArg::Linear
                && schema != mantra_api::predictive_check::vpc::VPC_SUMMARY_SCHEMA
            {
                bail!(
                    "--y-scale log10 draws a continuous check's values; this summary is {schema}, whose \
                     proportions, survival probabilities or derived values it does not take"
                );
            }
            if y_scale != YScaleArg::Linear && censored_fraction {
                bail!(
                    "--y-scale log10 draws the check's percentiles; the censored fraction is a \
                     proportion that is zero wherever nothing is censored, so it takes no log axis"
                );
            }
            let derived_metric = derived::is_summary_schema(&schema);
            if !derived_metric && view.is_some() {
                bail!("--view names a view of a derived-metric check; this summary is {schema}");
            }
            if !derived_metric && percentiles {
                bail!(
                    "--percentiles draws a comparison view of a derived-metric check; this summary is {schema}"
                );
            }
            if derived_metric {
                if points || censored_fraction || unit.is_some() {
                    bail!("--points, --censored-fraction and --unit draw a continuous VPC; this summary is {schema}");
                }
                let summary: derived::DerivedMetricVpcSummary = serde_json::from_slice(&read.bytes)
                    .with_context(|| {
                        format!("{} is not a derived-metric VPC summary", source.display())
                    })?;
                let index = plot::vpc_derived::view_index(&summary, view.as_deref())
                    .map_err(anyhow::Error::msg)?;
                let mut figure = if percentiles {
                    plot::vpc_derived::comparison_percentiles_figure(&summary, index)
                } else {
                    plot::vpc_derived::derived_figure(&summary, index, layout)
                }
                .map_err(anyhow::Error::msg)?;
                stamp_source(&mut figure, &read);
                write_figure(ctx, &figure, output.as_deref())?;
                return Ok(Exit::Success);
            }
            if schema
                == mantra_api::predictive_check::state_occupancy::STATE_OCCUPANCY_VPC_SUMMARY_SCHEMA
            {
                if points || censored_fraction || unit.is_some() {
                    bail!("--points, --censored-fraction and --unit draw a continuous VPC; this summary is {schema}");
                }
                let summary: mantra_api::predictive_check::state_occupancy::StateOccupancyVpcSummary =
                    serde_json::from_slice(&read.bytes).with_context(|| {
                        format!("{} is not a state-occupancy VPC summary", source.display())
                    })?;
                let mut figure = plot::vpc_discrete::state_occupancy_figure(&summary, layout);
                stamp_source(&mut figure, &read);
                write_figure(ctx, &figure, output.as_deref())?;
                return Ok(Exit::Success);
            }
            if schema == categorical::CATEGORICAL_VPC_SUMMARY_SCHEMA
                || schema == survival::SURVIVAL_VPC_SUMMARY_SCHEMA
                || schema == event_process::EVENT_PROCESS_VPC_SUMMARY_SCHEMA
            {
                if points || censored_fraction || unit.is_some() {
                    bail!("--points, --censored-fraction and --unit draw a continuous VPC; this summary is {schema}");
                }
                let mut figure = if schema == categorical::CATEGORICAL_VPC_SUMMARY_SCHEMA {
                    let summary: categorical::CategoricalVpcSummary =
                        serde_json::from_slice(&read.bytes).with_context(|| {
                            format!("{} is not a categorical VPC summary", source.display())
                        })?;
                    plot::vpc_discrete::categorical_figure(&summary, layout)
                } else if schema == event_process::EVENT_PROCESS_VPC_SUMMARY_SCHEMA {
                    let summary: event_process::EventProcessVpcSummary =
                        serde_json::from_slice(&read.bytes).with_context(|| {
                            format!("{} is not an event-process VPC summary", source.display())
                        })?;
                    plot::event_process::event_process_figure(&summary, layout)
                } else {
                    let summary: survival::SurvivalVpcSummary = serde_json::from_slice(&read.bytes)
                        .with_context(|| {
                            format!("{} is not a Kaplan-Meier VPC summary", source.display())
                        })?;
                    plot::vpc_discrete::survival_figure(&summary, layout)
                };
                stamp_source(&mut figure, &read);
                write_figure(ctx, &figure, output.as_deref())?;
                return Ok(Exit::Success);
            }
            let summary: mantra_api::predictive_check::vpc::VpcSummary =
                serde_json::from_slice(&read.bytes)
                    .with_context(|| format!("{} is not a VPC summary", source.display()))?;
            let options = plot::vpc::VpcFigure {
                x_unit: summary.time_unit.clone(),
                y_unit: unit,
                points,
                layout,
                y_transform: match y_scale {
                    YScaleArg::Linear => plot::Transform::Linear,
                    YScaleArg::Log10 => plot::Transform::Log10,
                },
            };
            let mut second = None;
            let mut figure = if let (Some(against), Some(labels)) = (&against, &labels) {
                if censored_fraction {
                    bail!(
                        "--against draws the check's percentiles; it takes no --censored-fraction"
                    );
                }
                let [first_label, second_label]: [String; 2] = pair(labels, "--labels")?;
                let other_read = read_source(against, &["vpc_summary"], "VPC summary")?;
                let other: mantra_api::predictive_check::vpc::VpcSummary =
                    serde_json::from_slice(&other_read.bytes).with_context(|| {
                        format!(
                            "{} is not a continuous VPC summary (a matched pair is drawn for a continuous check)",
                            against.display()
                        )
                    })?;
                let figure = plot::vpc::vpc_pair_figure(
                    (&first_label, &summary),
                    (&second_label, &other),
                    &options,
                )
                .map_err(anyhow::Error::msg)?;
                second = Some(other_read);
                figure
            } else if censored_fraction {
                plot::vpc::censored_fraction_figure(&summary, &options).ok_or_else(|| {
                    anyhow!("nothing in the check is censored: it has no censored fraction to draw")
                })?
            } else {
                plot::vpc::vpc_figure(&summary, &options)
            };
            stamp_source(&mut figure, &read);
            if let Some(other) = &second {
                stamp_source(&mut figure, other);
            }
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::NcaCheck {
            source,
            view,
            statistic,
            bins,
            output,
        } => {
            let read = read_source(&source, &["nca_check_summary"], "NCA check summary")?;
            let summary: mantra_api::predictive_check::nca::NcaCheckSummary =
                serde_json::from_slice(&read.bytes)
                    .with_context(|| format!("{} is not an NCA check summary", source.display()))?;
            let mut figure = match view {
                NcaView::Statistics => {
                    let index = plot::nca::statistic_index(&summary, statistic.as_deref())
                        .map_err(anyhow::Error::msg)?;
                    plot::nca::statistics_figure(&summary, index)
                }
                NcaView::Percentiles => {
                    if statistic.is_some() {
                        bail!("--statistic chooses the statistics view's statistic; the percentiles view has none");
                    }
                    if bins == 0 {
                        bail!("--bins: at least one");
                    }
                    plot::nca::percentiles_figure(&summary, bins)
                }
            }
            .map_err(anyhow::Error::msg)?;
            stamp_source(&mut figure, &read);
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::ModelMap {
            model,
            tile_columns,
            tile,
            output,
        } => {
            let bytes = fs::read(&model).with_context(|| format!("read {}", model.display()))?;
            // A model map document (any version the reader knows) is drawn as it is read; anything
            // else is a model package, projected here.
            let document = schema_of(&bytes).starts_with("mantra.model-map");
            let map = if document {
                mantra_api::authoring::model_map::read(&bytes).map_err(anyhow::Error::msg)?
            } else {
                let package = super::model_cli::load_package(&model)?;
                mantra_api::authoring::model_map::project(&package).map_err(anyhow::Error::msg)?
            };
            let tiles = tile_columns.map(|per| plot::model_map::tiles(&map, per));
            if tile_columns == Some(0) {
                bail!("--tile-columns: at least one");
            }
            if tile == 0 || (tiles.is_none() && tile != 1) {
                bail!("--tile counts from 1 and is read with --tile-columns");
            }
            let mut figure =
                plot::model_map::figure(&map, tiles.as_deref().map(|bands| (tile - 1, bands)))
                    .map_err(anyhow::Error::msg)?;
            figure.provenance.sources.push(SourceRef {
                kind: if document {
                    "model_map"
                } else {
                    "model_package"
                }
                .to_string(),
                id: Some(map.scientific_model.clone()),
                digest: Some(plot::bytes_digest(&bytes)),
            });
            write_figure(ctx, &figure, output.as_deref())?;
        }
        PlotCommand::Render {
            spec,
            format,
            output,
            width,
            height,
            dpi,
            theme,
            theme_patch,
            status,
            watermark,
            view,
            frame,
        } => {
            let figure = read_spec(&spec)?;
            let base = read_theme(&theme)?;
            let patches = theme_patch
                .iter()
                .map(|p| {
                    let bytes = fs::read(p).with_context(|| format!("read {}", p.display()))?;
                    serde_json::from_slice(&bytes)
                        .with_context(|| format!("{} is not JSON", p.display()))
                })
                .collect::<Result<Vec<serde_json::Value>>>()?;
            let resolved = resolve(&base, &patches)
                .map_err(|problems| anyhow!("the theme is invalid: {}", problems.join("; ")))?;
            let settings = RenderSettings {
                width,
                height,
                dpi,
                status,
                watermark,
                view: match view {
                    ViewArg::Scene => plot_render::View::Scene,
                    ViewArg::TopDown => plot_render::View::TopDown,
                },
                frame,
                ..RenderSettings::default()
            };
            let record = draw_to(&figure, &resolved, &settings, format, &output)?;
            ctx.write_json(&record, None)?;
        }
        PlotCommand::Validate { spec } => {
            let bytes = fs::read(&spec).with_context(|| format!("read {}", spec.display()))?;
            let version = serde_json::from_slice::<serde_json::Value>(&bytes)
                .ok()
                .and_then(|v| {
                    v.get("schema_version")
                        .and_then(|s| s.as_str())
                        .map(str::to_string)
                });
            let report = match plot::read_figure(&bytes, plot_render::SUPPORTED_CAPABILITIES) {
                Ok(figure) => serde_json::json!({
                    "valid": true,
                    "schema_version": version,
                    "migrated": version.as_deref() != Some(plot::PLOT_SPEC_SCHEMA),
                    "digest": figure.digest(),
                    "panels": figure.panels().len(),
                    "layers": figure.layers.len(),
                    "problems": [],
                }),
                Err(plot::ReadError::Invalid(problems)) => serde_json::json!({
                    "valid": false,
                    "schema_version": version,
                    "problems": problems.iter().map(ToString::to_string).collect::<Vec<_>>(),
                }),
                Err(other) => serde_json::json!({
                    "valid": false,
                    "schema_version": version,
                    "problems": [other.to_string()],
                }),
            };
            let valid = report["valid"].as_bool().unwrap_or(false);
            ctx.write_json(&report, None)?;
            if !valid {
                return Ok(Exit::Failure);
            }
        }
        PlotCommand::Migrate { spec, output } => {
            let figure = read_spec(&spec)?;
            ctx.write_json(&figure, output.as_deref())?;
        }
        PlotCommand::Theme { name, output } => {
            let theme = Theme::built_in(&name).ok_or_else(|| {
                anyhow!(
                    "no built-in theme `{name}`: one of {}",
                    Theme::BUILT_IN.join(", ")
                )
            })?;
            ctx.write_json(&theme, output.as_deref())?;
        }
    }
    Ok(Exit::Success)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_theme_name_that_is_neither_built_in_nor_a_file_is_refused_by_name() {
        let error = read_theme("sepia").unwrap_err().to_string();
        assert!(error.contains("light, dark, print"), "{error}");
    }
}
