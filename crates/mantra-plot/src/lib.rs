//! Plot builders (issues #189 and #87; `docs/plotting.md`).
//!
//! The builders read typed scientific artifacts (event documents, simulation and diagnostics
//! reports, fit traces, comparisons) and write `mantra.plot-spec/v1alpha2` figures
//! (`mantra-plot-spec`, re-exported here). A builder computes whatever summary the figure
//! shows once, records it on the layer, and keeps every value it was built from; renderers only
//! draw.

pub mod comparison;
pub mod contour;
pub mod covariate_correlation;
pub mod covariate_effects;
pub mod covariate_search;
pub mod decision;
pub mod diagnostics;
pub mod distribution;
pub mod event_process;
pub mod fit;
pub mod forest;
pub mod grouping;
pub mod model_map;
pub mod nca;
mod placement;
pub mod posterior;
pub mod profiles;
pub mod project_comparison;
pub mod qsp;
pub mod random_effects;
pub mod sensitivity;
pub mod simulation;
pub mod slices;
pub mod source;
pub mod stat;
pub mod surface;
pub mod surface_sources;
pub mod timeline;
pub mod uncertainty;
pub mod vector_sources;
pub mod vectors;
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

/// How a builder shows the groups it splits by (strata, sources, effects, endpoints, scenarios):
/// a panel each, or one panel with each group's marks in its own colour. Every builder that
/// splits by a group offers both (issue #87); which is its default is the builder's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GroupLayout {
    /// One panel per group.
    #[default]
    Panels,
    /// Every group in one panel, each in its own colour.
    Overlay,
}

/// The levels of the text or category column `column` over every table that carries it, in
/// the order first met, or `None` where no table carries it.
pub fn column_levels(figure: &Figure, column: &str) -> Option<Vec<String>> {
    let mut levels: Vec<String> = Vec::new();
    let mut carried = false;
    for table in &figure.tables {
        let Some(c) = table.column(column) else {
            continue;
        };
        carried = true;
        for r in 0..c.values.len() {
            if let Some(v) = c.values.text_at(r) {
                if !levels.iter().any(|l| l == v) {
                    levels.push(v.to_string());
                }
            }
        }
    }
    carried.then_some(levels)
}

/// Splits `figure` by the text or category column `column` wherever its tables carry it, at
/// `levels` (in that order): one panel per level, or one panel with each layer reading the column
/// coloured by its level (a line, step or ribbon also drawn one per level). Nothing changes where
/// fewer than two levels are given. An overlay needs the figure's fill scale, so one already in
/// use is refused by name, never replaced.
pub fn split_by(
    figure: &mut Figure,
    column: &str,
    label: &str,
    levels: Vec<String>,
    layout: GroupLayout,
    scales: FacetScales,
) -> Result<(), String> {
    if levels.len() < 2 {
        return Ok(());
    }
    match layout {
        GroupLayout::Panels => {
            figure.facet = Some(Facet::Wrap {
                columns: (levels.len() as f64).sqrt().ceil() as u32,
                variables: vec![FacetVariable {
                    column: column.into(),
                    label: label.into(),
                    levels,
                }],
                scales,
                empty: EmptyPanels::Show,
            });
        }
        GroupLayout::Overlay => {
            if figure.fill.is_some() {
                return Err(format!(
                    "the {label} cannot be overlaid: the figure's colours already show another variable; draw them in panels"
                ));
            }
            figure.fill = Some(ColorScale::Discrete {
                label: label.into(),
                levels,
            });
            let carrying: Vec<String> = figure
                .tables
                .iter()
                .filter(|t| t.column(column).is_some())
                .map(|t| t.id.clone())
                .collect();
            for layer in &mut figure.layers {
                if !layer.table.as_ref().is_some_and(|t| carrying.contains(t)) {
                    continue;
                }
                if layer.mapping.fill.is_none() {
                    layer.mapping.fill = Some(column.into());
                }
                let joined = matches!(
                    layer.geom,
                    Geom::Line | Geom::Step { .. } | Geom::Ribbon | Geom::Area { .. }
                );
                if joined && layer.mapping.group.is_none() {
                    layer.mapping.group = Some(column.into());
                }
            }
        }
    }
    Ok(())
}

/// Splits a figure whose records name several endpoints by endpoint (the `endpoint` identity
/// column `Figure::push_series` writes): a panel each, on its own y scale since endpoints keep
/// their own units, or overlaid in their own colours.
pub fn split_by_endpoint(figure: &mut Figure, layout: GroupLayout) -> Result<(), String> {
    let levels = column_levels(figure, "endpoint").unwrap_or_default();
    split_by(
        figure,
        "endpoint",
        "endpoint",
        levels,
        layout,
        FacetScales::FreeY,
    )
}

/// The flat view of an unfaceted figure's one panel.
pub fn flat(figure: &Figure) -> v1alpha1::PlotSpec {
    figure.flatten(&PanelKey::default())
}
