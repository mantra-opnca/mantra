//! Draws a `mantra.plot-spec/v1alpha2` figure as SVG and PNG (issue #87; `docs/plotting.md`).
//!
//! Layout builds a scene from the figure and a resolved theme; the SVG writer writes it with
//! its title, description and provenance metadata; the PNG is that SVG rasterized with the
//! bundled font. One drawing path serves both formats, so they show the same marks. Nothing here
//! computes a statistic: a figure's tables are drawn as they are, and anything this renderer
//! could not place (a non-positive value on a log scale, a reference line outside the scale) is
//! written on the figure as a note and in its metadata.

mod arrow;
mod fill;
mod html;
mod layout;
mod lift;
pub mod raster;
pub mod scene;
mod surface;
pub mod text;
mod ticks;

pub use html::{render_html, viewer_digest, RenderedHtml, VIEWER_NAME, VIEWER_PAYLOAD_SCHEMA};
pub use layout::{
    footer_text, ExtensionDrawer, PanelGeometry, MIN_SCENE_HEIGHT_SHARE, SUPPORTED_CAPABILITIES,
};
pub use mantra_plot_spec::{short_figure_id, SHORT_FIGURE_ID_HEX};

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
    /// How a figure with a 3-D scene is drawn (issue #361); any other figure takes `Scene`.
    pub view: View,
    /// The frame of a figure with a frame axis to draw; absent is its poster.
    pub frame: Option<String>,
    /// Put before every id the SVG declares and every reference to one, so two renderings can
    /// stand inline in one document (the HTML page's top-down view beside its poster); empty for
    /// an SVG that stands alone. It changes no drawing.
    pub id_prefix: String,
}

/// How a figure with a 3-D scene is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum View {
    /// The scene, through its declared camera.
    #[default]
    Scene,
    /// From straight above, in two dimensions: the surface as a bilinear colour field
    /// ([`mantra_plot_spec::Figure::top_down`]).
    TopDown,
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
            view: View::Scene,
            frame: None,
            id_prefix: String::new(),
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
    /// Each id the theme's display labels wrote otherwise (`mantra_plot_spec::labels`).
    pub display_labels: Vec<mantra_plot_spec::AppliedLabel>,
    /// What became of each row of each vector layer (issue #363), by the row's id.
    pub glyphs: Vec<mantra_plot_spec::GlyphOutcome>,
    /// What each surface layer of a scene drew (issue #361).
    pub scenes: Vec<mantra_plot_spec::SceneOutcome>,
    /// The frame drawn, where the figure has a frame axis.
    pub frame: Option<String>,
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
    // A figure with a frame axis is drawn one frame at a time: the one asked for, or its poster
    // (issue #361). The frame alone carries every frame's domains, so it is drawn as it is in the
    // sequence.
    // The digest is always the figure's as given: a frame is a view of it.
    let figure_digest = figure.digest();
    let selected;
    let frame = match (&figure.frame, &settings.frame) {
        (None, None) => None,
        (None, Some(id)) => {
            return Err(RenderError::Settings(format!(
                "the frame `{id}` was asked for; the figure has no frame axis"
            )))
        }
        (Some(axis), asked) => Some(
            asked
                .clone()
                .or_else(|| axis.poster_id().map(str::to_string))
                .ok_or_else(|| RenderError::Invalid(vec!["the frame axis has no frame".into()]))?,
        ),
    };
    let figure = match &frame {
        Some(id) => {
            let problems = figure.problems(&layout::supported_with(drawers));
            if !problems.is_empty() {
                return Err(RenderError::Invalid(
                    problems.iter().map(ToString::to_string).collect(),
                ));
            }
            selected = figure.select_frame(id).map_err(RenderError::Settings)?;
            &selected
        }
        None => figure,
    };
    // The top-down view is the scene's figure in two dimensions (issue #361).
    let flat;
    let figure = match settings.view {
        View::Scene => figure,
        View::TopDown => {
            flat = figure.top_down().ok_or_else(|| {
                RenderError::Settings(
                    "the top-down view is of a figure with a 3-D scene; this one has none".into(),
                )
            })?;
            &flat
        }
    };
    let (scene, rendered_notes, display_labels, glyphs, scenes) =
        layout::layout(figure, theme, settings, drawers)?;
    Ok(Rendered {
        svg: scene.to_svg_with_ids(&settings.id_prefix),
        rendered_notes,
        display_labels,
        glyphs,
        scenes,
        frame,
        figure_digest,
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
    // A project figure's id goes into the PNG as text, so a copy detached from its project still
    // names its manifest; a figure without one is rasterized as it always was.
    let text: Vec<(&str, &str)> = settings
        .figure_id
        .as_deref()
        .map(|id| vec![(FIGURE_ID_KEYWORD, id)])
        .unwrap_or_default();
    let png = raster::rasterize_with_text(&rendered.svg, settings.dpi, &text)?;
    Ok((png, rendered))
}

/// The PNG text keyword under which a project figure's id is written.
pub const FIGURE_ID_KEYWORD: &str = "mantra:figure";

/// The project figure id a rendering carries: from an SVG's provenance metadata, or from a PNG's
/// text. `None` for bytes that are neither, or that carry no id.
pub fn embedded_figure_id(bytes: &[u8]) -> Option<String> {
    if bytes.starts_with(b"\x89PNG") {
        return raster::text_chunks(bytes)
            .ok()?
            .into_iter()
            .find(|(keyword, _)| keyword == FIGURE_ID_KEYWORD)
            .map(|(_, text)| text);
    }
    let text = std::str::from_utf8(bytes).ok()?;
    // A page names its figure in its head; its poster SVG may carry the id too, but the head is
    // what a page is read by.
    if text.starts_with("<!doctype html") {
        let marker = "<meta name=\"mantra:figure\" content=\"";
        let head = &text[..text.find("</head>")?];
        let rest = &head[head.find(marker)? + marker.len()..];
        return Some(rest[..rest.find('"')?].to_string());
    }
    let start = text.find("<metadata id=\"mantra-provenance\"><![CDATA[")?;
    let rest = &text[start + "<metadata id=\"mantra-provenance\"><![CDATA[".len()..];
    let end = rest.find("]]></metadata>")?;
    let json = rest[..end].replace("]]]]><![CDATA[>", "]]>");
    let value: serde_json::Value = serde_json::from_str(&json).ok()?;
    value
        .get("figure_id")
        .and_then(|id| id.as_str())
        .map(str::to_string)
}
