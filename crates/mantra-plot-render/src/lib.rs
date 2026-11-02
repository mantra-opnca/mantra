//! Draws a `mantra.plot-spec/v1alpha2` figure as SVG and PNG (issue #87; `docs/plotting.md`).
//!
//! Layout builds a scene from the figure and a resolved theme; the SVG writer writes it with
//! its title, description and provenance metadata; the PNG is that SVG rasterized with the
//! bundled font. One drawing path serves both formats, so they show the same marks. Nothing here
//! computes a statistic: a figure's tables are drawn as they are, and anything this renderer
//! could not place (a non-positive value on a log scale, a reference line outside the scale) is
//! written on the figure as a note and in its metadata.

mod fill;
mod layout;
pub mod raster;
pub mod scene;
pub mod text;
mod ticks;

pub use layout::{footer_text, ExtensionDrawer, PanelGeometry, SUPPORTED_CAPABILITIES};

use mantra_plot_spec::theme::ResolvedTheme;
use mantra_plot_spec::Figure;
use std::collections::BTreeMap;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// The schema of the JSON an SVG carries in `<metadata id="mantra-provenance">`.
pub const RENDERED_METADATA_SCHEMA: &str = "mantra.rendered-figure/v1alpha1";

/// How a figure is drawn: its size, its raster resolution, and what the footer and watermark
/// say. None of it changes the figure.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderSettings {
    /// In CSS pixels (96 per inch).
    pub width: f64,
    pub height: f64,
    /// Pixels per inch of a PNG.
    pub dpi: f64,
    /// The lifecycle status the footer prints (`draft`).
    pub status: Option<String>,
    /// The short figure id the footer prints.
    pub figure_id: Option<String>,
    /// A watermark's text; absent is the theme's.
    pub watermark: Option<String>,
    /// The software line of the footer.
    pub software: String,
    /// Display aliases for ids printed in the footer (a public figure's run id).
    pub aliases: BTreeMap<String, String>,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            width: 720.0,
            height: 480.0,
            dpi: 192.0,
            status: None,
            figure_id: None,
            watermark: None,
            software: format!("mantra {VERSION}"),
            aliases: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenderError {
    /// The figure breaks its specification; each problem names its field.
    Invalid(Vec<String>),
    /// The panels do not fit the size asked for.
    TooSmall(String),
    Settings(String),
    Raster(String),
    /// An extension drawer refused its payload: the capability and why.
    Extension(String, String),
}

impl std::fmt::Display for RenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(problems) => write!(f, "the figure is invalid: {}", problems.join("; ")),
            Self::TooSmall(m) => write!(f, "the figure does not fit: {m}"),
            Self::Settings(m) => write!(f, "render settings: {m}"),
            Self::Raster(m) => write!(f, "rasterizing: {m}"),
            Self::Extension(c, m) => write!(f, "the extension `{c}`: {m}"),
        }
    }
}

impl std::error::Error for RenderError {}

/// A figure drawn as SVG, with what the drawing could not show.
#[derive(Debug, Clone, PartialEq)]
pub struct Rendered {
    pub svg: String,
    /// Facts about this rendering (values off a log scale, ...), also printed on the figure.
    pub rendered_notes: Vec<String>,
    pub figure_digest: String,
    pub theme_digest: String,
}

/// Draws `figure` as SVG under `theme`.
pub fn render_svg(
    figure: &Figure,
    theme: &ResolvedTheme,
    settings: &RenderSettings,
) -> Result<Rendered, RenderError> {
    render_svg_with(figure, theme, settings, &[])
}

/// [`render_svg`] with drawers for extension capabilities the caller defines.
pub fn render_svg_with(
    figure: &Figure,
    theme: &ResolvedTheme,
    settings: &RenderSettings,
    drawers: &[&dyn ExtensionDrawer],
) -> Result<Rendered, RenderError> {
    if !(settings.width.is_finite()
        && settings.height.is_finite()
        && settings.width > 0.0
        && settings.height > 0.0)
    {
        return Err(RenderError::Settings(format!(
            "size {}x{} is not positive",
            settings.width, settings.height
        )));
    }
    let (scene, rendered_notes) = layout::layout(figure, theme, settings, drawers)?;
    Ok(Rendered {
        svg: scene.to_svg(),
        rendered_notes,
        figure_digest: figure.digest(),
        theme_digest: theme.digest.clone(),
    })
}

/// Draws `figure` as PNG under `theme`: the SVG of [`render_svg`], rasterized.
pub fn render_png(
    figure: &Figure,
    theme: &ResolvedTheme,
    settings: &RenderSettings,
) -> Result<(Vec<u8>, Rendered), RenderError> {
    render_png_with(figure, theme, settings, &[])
}

/// [`render_png`] with drawers for extension capabilities the caller defines.
pub fn render_png_with(
    figure: &Figure,
    theme: &ResolvedTheme,
    settings: &RenderSettings,
    drawers: &[&dyn ExtensionDrawer],
) -> Result<(Vec<u8>, Rendered), RenderError> {
    let rendered = render_svg_with(figure, theme, settings, drawers)?;
    let png = raster::rasterize(&rendered.svg, settings.dpi)?;
    Ok((png, rendered))
}
