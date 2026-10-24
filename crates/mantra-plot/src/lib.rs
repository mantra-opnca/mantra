//! Plot specifications (issue #189; `docs/tui.md`).
//!
//! A plot is data plus a declaration of what the data is, independent of what draws it: the
//! terminal renderer in `mantra-tui` and a raster renderer (issue #87) consume the same
//! `mantra.plot-spec/v1alpha1`. Downsampling belongs to a renderer, which says on the rendered
//! view what it dropped; a spec always carries every point it was built from.

pub mod comparison;
pub mod diagnostics;
pub mod fit;
pub mod simulation;
pub mod timeline;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const PLOT_SPEC_SCHEMA: &str = "mantra.plot-spec/v1alpha1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PlotKind {
    Scatter,
    Line,
    /// Markers along one axis: an event timeline.
    Timeline,
    /// Sorted values, as an eigenvalue spectrum.
    Spectrum,
    Bar,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AxisScale {
    #[default]
    Linear,
    Log10,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Axis {
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(default)]
    pub scale: AxisScale,
}

impl Axis {
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            unit: None,
            scale: AxisScale::Linear,
        }
    }
}

/// What a series stands for. A renderer maps the role to one glyph everywhere: `↑` dose,
/// `○` observed, `△` censored, `✕` excluded, `□` missing, `◇` aggregate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SeriesRole {
    Observed,
    /// An individual prediction (at the subject's conditional mode).
    Predicted,
    /// A population prediction (random effects at their prior mean).
    PopulationPredicted,
    Censored,
    Excluded,
    Missing,
    Aggregate,
    Dose,
    Reset,
    /// A series event or covariate value: no state action.
    Event,
    /// A measurement of a covariate process (issue #212), observed or a named missing one.
    CovariateMeasurement,
    Iteration,
    /// An iteration whose step was rejected.
    RejectedIteration,
    Eigenvalue,
    /// A subject whose evaluation failed: in the denominator, with no value.
    Failed,
    /// A parameter estimate (a comparison's candidate beside its reference).
    Estimate,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Marker {
    #[default]
    Point,
    Line,
    Tick,
    Bar,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

/// An uncertainty band around a series, with the definition the values carry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Band {
    /// `95% interval from the reported covariance`, ... — never a bare number.
    pub definition: String,
    pub lower: Vec<Point>,
    pub upper: Vec<Point>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Series {
    pub name: String,
    pub role: SeriesRole,
    #[serde(default)]
    pub marker: Marker,
    pub points: Vec<Point>,
    /// One label per point, where a point has one (a subject id, a record's source row).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub labels: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<Band>,
}

/// What the data came from, so an exported plot still says what it shows.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlotProvenance {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_semantic_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub events_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra plot specification")]
pub struct PlotSpec {
    /// Always `mantra.plot-spec/v1alpha1`.
    pub schema_version: String,
    pub title: String,
    pub kind: PlotKind,
    pub x: Axis,
    pub y: Axis,
    pub series: Vec<Series>,
    /// Facts the renderer prints beside the plot (`3 missing records not drawn`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    #[serde(default)]
    pub provenance: PlotProvenance,
}

impl PlotSpec {
    pub fn new(title: impl Into<String>, kind: PlotKind, x: Axis, y: Axis) -> Self {
        Self {
            schema_version: PLOT_SPEC_SCHEMA.to_string(),
            title: title.into(),
            kind,
            x,
            y,
            series: Vec::new(),
            notes: Vec::new(),
            provenance: PlotProvenance::default(),
        }
    }

    /// The x and y ranges over every finite point, or `None` for an empty spec.
    pub fn bounds(&self) -> Option<((f64, f64), (f64, f64))> {
        let mut bounds: Option<((f64, f64), (f64, f64))> = None;
        for point in self.series.iter().flat_map(|s| s.points.iter()) {
            if !point.x.is_finite() || !point.y.is_finite() {
                continue;
            }
            bounds = Some(match bounds {
                None => ((point.x, point.x), (point.y, point.y)),
                Some(((x0, x1), (y0, y1))) => (
                    (x0.min(point.x), x1.max(point.x)),
                    (y0.min(point.y), y1.max(point.y)),
                ),
            });
        }
        bounds
    }

    pub fn point_count(&self) -> usize {
        self.series.iter().map(|s| s.points.len()).sum()
    }
}

impl SeriesRole {
    /// The glyph every renderer uses for the role.
    pub fn glyph(self) -> &'static str {
        match self {
            Self::Observed => "○",
            Self::Predicted => "─",
            Self::PopulationPredicted => "┄",
            Self::Censored => "△",
            Self::Excluded => "✕",
            Self::Missing => "□",
            Self::Aggregate => "◇",
            Self::Dose => "↑",
            Self::Reset => "↺",
            Self::Event => "·",
            Self::CovariateMeasurement => "◎",
            Self::Iteration => "•",
            Self::RejectedIteration => "✕",
            Self::Eigenvalue => "•",
            Self::Failed => "✕",
            Self::Estimate => "◆",
            Self::Other => "•",
        }
    }

    /// The ASCII fallback for a terminal without the glyph.
    pub fn ascii(self) -> &'static str {
        match self {
            Self::Observed => "o",
            Self::Predicted => "-",
            Self::PopulationPredicted => "~",
            Self::Censored => "^",
            Self::Excluded => "x",
            Self::Missing => "#",
            Self::Aggregate => "<>",
            Self::Dose => "|",
            Self::Reset => "@",
            Self::Event => ".",
            Self::CovariateMeasurement => "%",
            Self::Iteration => "*",
            Self::RejectedIteration => "x",
            Self::Eigenvalue => "*",
            Self::Failed => "x",
            Self::Estimate => "#",
            Self::Other => "*",
        }
    }

    /// The word a legend prints beside the glyph.
    pub fn word(self) -> &'static str {
        match self {
            Self::Observed => "observed",
            Self::Predicted => "individual prediction",
            Self::PopulationPredicted => "population prediction",
            Self::Censored => "censored",
            Self::Excluded => "excluded",
            Self::Missing => "missing",
            Self::Aggregate => "aggregate",
            Self::Dose => "dose",
            Self::Reset => "reset",
            Self::Event => "event",
            Self::CovariateMeasurement => "covariate measurement",
            Self::Iteration => "iteration",
            Self::RejectedIteration => "rejected step",
            Self::Eigenvalue => "eigenvalue",
            Self::Failed => "failed",
            Self::Estimate => "estimate",
            Self::Other => "other",
        }
    }
}
