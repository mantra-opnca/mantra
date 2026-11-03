//! Plot builders (issues #189 and #87; `docs/plotting.md`).
//!
//! The builders read typed scientific artifacts (event documents, simulation and diagnostics
//! reports, fit traces, comparisons) and write `mantra.plot-spec/v1alpha2` figures
//! (`mantra-plot-spec`, re-exported here). A builder computes whatever summary the figure
//! shows once, records it on the layer, and keeps every value it was built from; renderers only
//! draw.

pub mod comparison;
pub mod diagnostics;
pub mod distribution;
pub mod fit;
pub mod forest;
pub mod nca;
pub mod simulation;
pub mod source;
pub mod stat;
pub mod timeline;
pub mod uncertainty;
pub mod vpc;
pub mod vpc_derived;
pub mod vpc_discrete;

pub use mantra_plot_spec::*;

/// Shared builder plumbing.
pub mod builder {
    use crate::{BuilderId, Figure};

    /// The version builders stamp on what they write: the workspace version.
    pub const VERSION: &str = env!("CARGO_PKG_VERSION");

    /// Names the builder and the analysis on `figure`.
    pub fn stamp(figure: &mut Figure, name: &str) {
        figure.analysis = Some(name.to_string());
        figure.provenance.builder = Some(BuilderId {
            name: format!("mantra-plot::{name}"),
            version: VERSION.to_string(),
        });
    }
}

/// The flat view of an unfaceted figure's one panel.
pub fn flat(figure: &Figure) -> v1alpha1::PlotSpec {
    figure.flatten(&PanelKey::default())
}
