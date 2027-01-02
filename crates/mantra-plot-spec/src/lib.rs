//! The portable plot specification (issue #87; `docs/plotting.md`).
//!
//! A figure is data plus a declaration of what the data is, independent of what draws it: the
//! terminal renderer in `mantra-tui` and the SVG/PNG renderer in `mantra-plot-render` read the
//! same `mantra.plot-spec/v1alpha2`. This crate depends on no model, engine or renderer crate.
//! Downsampling belongs to a renderer, which says on the rendered view what it dropped; a figure
//! always carries every value it was built from.
//!
//! `v1alpha1` (issue #189) is a read-only migration input: [`read_figure`] reads either version
//! and returns a v1alpha2 [`Figure`].

mod figure;
mod flat;
pub mod labels;
pub mod migrate;
mod numbers;
mod role;
mod scene3d;
mod series;
pub mod theme;
pub mod v1alpha1;
mod validate;
mod vector;

/// The group column of a line drawn in segments (issue #327): each value is a polyline of its own,
/// never joined to another, and a flat view names every segment by its layer alone, since the
/// segments are one curve broken at its discontinuities, not groups of their own.
pub const SEGMENT_GROUP: &str = "segment_group";

pub use figure::*;
pub use labels::{AppliedLabel, DisplayLabels, LabelRule, Labeller};
pub use numbers::{DigitRule, Digits, NumberFormat};
pub use role::SeriesRole;
pub use scene3d::*;
pub use series::{Positions, RecordIdentity, SeriesData, SeriesInterval};
pub use theme::{Theme, PLOT_THEME_SCHEMA};
pub use validate::{field_grid_problem, required_aesthetics, FigureProblem};
pub use vector::*;

use sha2::{Digest, Sha256};

pub const PLOT_SPEC_SCHEMA: &str = "mantra.plot-spec/v1alpha2";

/// The statistics of the contour views (`docs/plotting.md`, "Contour and field views"): a layer
/// recording one belongs to a view a flat (terminal) reader cannot draw faithfully.
pub const CONTOUR_STATISTICS: &[&str] = &["isolines", "isobands", "bilinear_field"];

/// Why a document is not a figure this reader can use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadError {
    /// Not JSON, or not the shape its schema version names.
    Malformed(String),
    /// A `schema_version` this reader does not know.
    UnknownVersion(String),
    /// Well formed JSON whose content breaks the specification.
    Invalid(Vec<FigureProblem>),
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Malformed(m) => write!(f, "not a plot specification: {m}"),
            Self::UnknownVersion(v) => write!(
                f,
                "unknown plot specification version `{v}` (this reader knows \
                 {PLOT_SPEC_SCHEMA} and {})",
                v1alpha1::PLOT_SPEC_V1ALPHA1
            ),
            Self::Invalid(problems) => {
                write!(f, "invalid plot specification: ")?;
                let text: Vec<String> = problems.iter().map(ToString::to_string).collect();
                write!(f, "{}", text.join("; "))
            }
        }
    }
}

impl std::error::Error for ReadError {}

/// Reads a v1alpha2 figure, or a v1alpha1 specification migrated to one, and checks it.
/// `supported` lists the extension capabilities the caller knows.
pub fn read_figure(bytes: &[u8], supported: &[&str]) -> Result<Figure, ReadError> {
    let value: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| ReadError::Malformed(e.to_string()))?;
    let version = value
        .get("schema_version")
        .and_then(|v| v.as_str())
        .ok_or_else(|| ReadError::Malformed("no `schema_version`".into()))?
        .to_string();
    let figure = match version.as_str() {
        PLOT_SPEC_SCHEMA => serde_json::from_value::<Figure>(value)
            .map_err(|e| ReadError::Malformed(e.to_string()))?,
        v1alpha1::PLOT_SPEC_V1ALPHA1 => {
            let old = serde_json::from_value::<v1alpha1::PlotSpec>(value)
                .map_err(|e| ReadError::Malformed(e.to_string()))?;
            migrate::from_v1alpha1(&old)
        }
        _ => return Err(ReadError::UnknownVersion(version)),
    };
    let problems = figure.problems(supported);
    if problems.is_empty() {
        Ok(figure)
    } else {
        Err(ReadError::Invalid(problems))
    }
}

/// The hex characters of a project figure id (`fig:<64 hex>`) a footer prints: enough to resolve
/// it among a project's figures (`mantra project resolve-figure`), short enough to read.
pub const SHORT_FIGURE_ID_HEX: usize = 12;

/// A project figure id as a footer prints it (`fig:` and its first hex characters); any other id
/// as it is.
pub fn short_figure_id(id: &str) -> String {
    match id.strip_prefix("fig:") {
        Some(hex) if hex.len() > SHORT_FIGURE_ID_HEX => {
            format!("fig:{}", &hex[..SHORT_FIGURE_ID_HEX])
        }
        _ => id.to_string(),
    }
}

/// `sha256:<hex>` of a value's canonical JSON (RFC 8785).
pub fn canonical_digest<T: serde::Serialize>(value: &T) -> String {
    let bytes = serde_json_canonicalizer::to_vec(value).expect("a plot value serializes");
    format!("sha256:{}", hex(&Sha256::digest(bytes)))
}

/// `sha256:<hex>` of bytes.
pub fn bytes_digest(bytes: &[u8]) -> String {
    format!("sha256:{}", hex(&Sha256::digest(bytes)))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The pretty JSON a figure is written as, with a trailing newline.
pub fn to_json(figure: &Figure) -> Vec<u8> {
    let mut out = serde_json::to_vec_pretty(figure).expect("a figure serializes");
    out.push(b'\n');
    out
}
