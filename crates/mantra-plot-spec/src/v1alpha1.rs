//! `mantra.plot-spec/v1alpha1` (issue #189, Stage 0): one x/y pair and role-tagged series. A
//! read-only migration input since v1alpha2 (issue #87): [`crate::read_figure`] reads it and
//! [`crate::migrate::from_v1alpha1`] carries it forward without loss. Its shape is also the
//! *flat view* of one panel of a v1alpha2 figure ([`crate::Figure::flatten`]), which is what the
//! terminal renderer draws.

use crate::SeriesRole;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const PLOT_SPEC_V1ALPHA1: &str = "mantra.plot-spec/v1alpha1";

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
    /// One record per point, where the figure's table names the record a mark comes from (the
    /// flat view of a v1alpha2 figure; a v1alpha1 document has none): a reader takes a point's
    /// subject, source row, replicate and endpoint from here, never from its label's words.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub records: Vec<PointRecord>,
}

/// The record a flat point comes from.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PointRecord {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_row: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replicate: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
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
#[schemars(title = "mantra plot specification v1alpha1")]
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
            schema_version: PLOT_SPEC_V1ALPHA1.to_string(),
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
