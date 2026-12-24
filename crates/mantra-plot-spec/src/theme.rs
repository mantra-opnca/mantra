//! Themes (`mantra.plot-theme/v1alpha1`, issue #87): every style token a renderer reads, apart
//! from the figure. A theme never changes a figure's digest.
//!
//! Resolution is a chain of JSON merge patches (RFC 7396) over a built-in theme: built-in →
//! project → plotset → plot → export settings. [`resolve`] applies them in order, checks the
//! result and returns it with its digest, which an export records.

use crate::{canonical_digest, SeriesRole};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const PLOT_THEME_SCHEMA: &str = "mantra.plot-theme/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Typography {
    /// The family written into an SVG; the rasterizer uses the bundled font of that name.
    pub family: String,
    /// Families an SVG viewer may fall back to.
    pub fallback: Vec<String>,
    /// Sizes in CSS pixels.
    pub title: f64,
    /// The axis titles' size, in CSS pixels.
    pub axis_title: f64,
    /// The tick labels' size (on the axes and the colour bar), in CSS pixels.
    pub tick: f64,
    /// The legend's size (its titles and entries), in CSS pixels.
    pub legend: f64,
    /// The facet strips' size, in CSS pixels.
    pub strip: f64,
    /// The size of the notes under the panels, the annotations and an empty panel's message, in
    /// CSS pixels.
    pub note: f64,
    /// The footer caption's size, in CSS pixels.
    pub footer: f64,
}

/// Colours as `#rrggbb`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Colors {
    /// The canvas behind the panels, legend, notes and footer.
    pub background: String,
    /// The panels' fill, which an occluding region is also painted with.
    pub panel: String,
    /// The ink of titles, tick labels, the legend and annotations.
    pub text: String,
    /// Secondary ink: the notes under the panels, an empty panel's message, a colour bar's
    /// leader lines.
    pub muted: String,
    /// The axis lines and ticks, and the casing under a stroke coloured by value.
    pub axis: String,
    /// The major grid lines.
    pub grid: String,
    /// The facet strips' fill.
    pub strip_background: String,
    /// The facet strips' text.
    pub strip_text: String,
    /// The footer caption's text.
    pub footer: String,
    /// The watermark's text.
    pub watermark: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Palettes {
    /// Categorical colours; a role names one by index.
    pub qualitative: Vec<String>,
    /// Low to high, for a tile's value.
    pub sequential: Vec<String>,
    /// Low through midpoint to high.
    pub diverging: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Lines {
    /// The axis lines' width, in CSS pixels.
    pub axis: f64,
    /// The major grid lines' width, in CSS pixels.
    pub grid: f64,
    /// The width of data strokes (lines, steps, ticks, vector shafts), in CSS pixels.
    pub data: f64,
    /// The reference lines' width, in CSS pixels.
    pub reference: f64,
    /// The width of interval strokes (whiskers, error bars), in CSS pixels.
    pub interval: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MarkerShape {
    Circle,
    Triangle,
    Square,
    Diamond,
    Cross,
    Plus,
    /// An upward arrow (a dose).
    Arrow,
    /// A filled shape of the same outline as `circle`.
    Disc,
    FilledDiamond,
    FilledTriangle,
    FilledSquare,
    /// A ring inside a ring (a covariate measurement).
    Ring,
    /// No mark: a role drawn only as a line.
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Dash {
    Solid,
    Dashed,
    Dotted,
    DashDot,
}

impl Dash {
    /// The SVG `stroke-dasharray` in multiples of the stroke width, or `None` for solid.
    pub fn pattern(self) -> Option<&'static [f64]> {
        match self {
            Self::Solid => None,
            Self::Dashed => Some(&[4.0, 2.5]),
            Self::Dotted => Some(&[1.0, 2.0]),
            Self::DashDot => Some(&[4.0, 2.0, 1.0, 2.0]),
        }
    }
}

/// How a role is drawn: a palette colour, a marker shape and a line dash, so no role is told
/// apart by colour alone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RoleStyle {
    pub role: SeriesRole,
    /// An index into the qualitative palette.
    pub color: usize,
    /// The marker the role's points are drawn with; `none` draws the role as a line only.
    pub shape: MarkerShape,
    /// The dash the role's lines are drawn with.
    pub dash: Dash,
    /// In (0, 1].
    pub opacity: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Spacing {
    /// Around the whole figure, in CSS pixels.
    pub margin: f64,
    /// The gap between neighbouring panels, in CSS pixels.
    pub panel_gap: f64,
    /// The gap between the panels and a legend on the right, in CSS pixels.
    pub legend_gap: f64,
    /// A marker's width, in CSS pixels.
    pub marker_size: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LegendPosition {
    Right,
    Bottom,
    Hidden,
}

/// A field of the footer caption, in the order the theme lists them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FooterField {
    /// The figure's title and analysis.
    Title,
    /// The model id and a short semantic-hash prefix.
    Model,
    /// The run, bundle or attempt id.
    Run,
    /// The project revision.
    Revision,
    /// The endpoint, stratum or subject shown.
    Endpoint,
    /// The objective or simulation definition.
    Objective,
    /// The figure's lifecycle status.
    Status,
    /// The short figure id that resolves to its manifest.
    FigureId,
    /// The software that drew it.
    Software,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Footer {
    /// Hiding the caption never removes the machine-readable provenance.
    pub visible: bool,
    /// The caption's fields in the order printed; a field with no value is left out.
    pub fields: Vec<FooterField>,
    /// The text printed between two fields.
    pub separator: String,
}

/// How much of a figure's notes is printed under its panels. Every note is kept in the SVG's
/// metadata whatever is printed, and an interval the source did not qualify is dashed on the mark
/// itself, so hiding the notes never hides a qualification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NotesDisplay {
    /// Every note, wrapped to the figure's width.
    #[default]
    Full,
    /// One line: how many notes the figure's metadata holds.
    Count,
    /// None.
    Hidden,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Watermark {
    /// The text, where one is drawn; a lifecycle state supplies it otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Whether a watermark is drawn at all.
    pub visible: bool,
    /// In [0, 1].
    pub opacity: f64,
    /// Degrees, counter-clockwise.
    pub angle: f64,
    /// The text's size, in CSS pixels.
    pub size: f64,
    /// The text each lifecycle state draws where neither the rendering nor `text` gives one.
    /// Absent in a theme file is the default (`DRAFT`, `REVIEWED`, none when final), and the
    /// default is not written, so a theme's digest does not move with it.
    #[serde(default, skip_serializing_if = "LifecycleMarks::is_default")]
    pub lifecycle: LifecycleMarks,
}

/// A watermark's text for each lifecycle state of a project figure (`draft`, `reviewed`,
/// `final`); an empty text draws none in that state. A field absent from a theme file takes its
/// default, so a patch names only the states it changes (`{"draft": ""}` draws no draft mark).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct LifecycleMarks {
    /// A draft figure's mark; absent is `DRAFT`.
    pub draft: String,
    /// A reviewed figure's mark; absent is `REVIEWED`.
    pub reviewed: String,
    /// A final figure's mark; absent is empty, so none is drawn.
    #[serde(rename = "final")]
    pub final_: String,
}

impl Default for LifecycleMarks {
    fn default() -> Self {
        Self {
            draft: "DRAFT".into(),
            reviewed: "REVIEWED".into(),
            final_: String::new(),
        }
    }
}

impl LifecycleMarks {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// The mark of a lifecycle state by its word; an unknown word or an empty text draws none.
    pub fn of(&self, status: &str) -> Option<&str> {
        let text = match status {
            "draft" => &self.draft,
            "reviewed" => &self.reviewed,
            "final" => &self.final_,
            _ => return None,
        };
        (!text.trim().is_empty()).then_some(text.as_str())
    }
}

/// Which titles are drawn on the canvas. A figure set under a caption of its own can leave its
/// title out, and small multiples their axis titles. The title stays in the SVG's metadata
/// whatever is drawn, as a hidden footer's fields do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Titles {
    /// Whether the figure's title is drawn above the panels; absent is `true`.
    pub figure: bool,
    /// Whether the x and y axis titles of a 2-D figure are drawn beside the panels; absent is
    /// `true`. A 3-D scene names its axes inside its own panel and is not affected.
    pub axes: bool,
}

impl Default for Titles {
    fn default() -> Self {
        Self {
            figure: true,
            axes: true,
        }
    }
}

impl Titles {
    /// Both drawn: the default, which a theme file does not write, so a theme's digest does not
    /// move with it.
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra plot theme")]
pub struct Theme {
    /// Always `mantra.plot-theme/v1alpha1`.
    pub schema_version: String,
    /// The theme's name (`light`, `dark`, `print`, a project's own), recorded with each
    /// rendering beside the resolved theme's digest.
    pub name: String,
    /// The font family and the text sizes.
    pub typography: Typography,
    pub colors: Colors,
    /// The qualitative, sequential and diverging palettes, each colour `#rrggbb`.
    pub palette: Palettes,
    /// Stroke widths.
    pub lines: Lines,
    /// The figure's margin, the gaps between its parts and the marker size.
    pub spacing: Spacing,
    /// Whether each panel draws grid lines at its major ticks.
    pub major_grid: bool,
    /// The ribbon fill's opacity.
    pub interval_opacity: f64,
    /// Where the legend is drawn: `right`, `bottom` or `hidden`.
    pub legend: LegendPosition,
    /// One style for every record role, each role styled exactly once.
    pub roles: Vec<RoleStyle>,
    /// The caption printed inside the canvas under the notes.
    pub footer: Footer,
    /// Absent in a theme file is `full`.
    #[serde(default)]
    pub notes: NotesDisplay,
    /// Which titles are drawn; absent in a theme file is all of them.
    #[serde(default, skip_serializing_if = "Titles::is_default")]
    pub titles: Titles,
    /// How the numbers of tick labels and colour bars are written, where a figure's scale does not
    /// say; absent in a theme file is the renderer's own rule.
    #[serde(default, skip_serializing_if = "crate::NumberFormat::is_default")]
    pub numbers: crate::NumberFormat,
    /// A presentation mark drawn over the panels, never evidence of qualification.
    pub watermark: Watermark,
    /// How ids are written on the figure (`crate::labels`); absent substitutes nothing.
    #[serde(
        default,
        skip_serializing_if = "crate::labels::DisplayLabels::is_default"
    )]
    pub labels: crate::labels::DisplayLabels,
}

fn role_styles(dark: bool) -> Vec<RoleStyle> {
    use MarkerShape as M;
    use SeriesRole as R;
    let style = |role, color, shape, dash, opacity| RoleStyle {
        role,
        color,
        shape,
        dash,
        opacity,
    };
    // Palette index 0 is the ink; 1 blue, 2 vermillion/orange, 3 green, 4 purple, 5 grey.
    let simulated_opacity = if dark { 0.45 } else { 0.35 };
    vec![
        style(R::Observed, 0, M::Circle, Dash::Solid, 1.0),
        style(R::Predicted, 1, M::None, Dash::Solid, 1.0),
        style(R::PopulationPredicted, 2, M::None, Dash::Dashed, 1.0),
        style(R::Censored, 4, M::Triangle, Dash::Solid, 1.0),
        style(R::Excluded, 2, M::Cross, Dash::Solid, 1.0),
        style(R::Missing, 5, M::Square, Dash::Solid, 1.0),
        style(R::Aggregate, 3, M::Diamond, Dash::Solid, 1.0),
        style(R::Dose, 0, M::Arrow, Dash::Solid, 1.0),
        style(R::Reset, 5, M::Ring, Dash::Solid, 1.0),
        style(R::Event, 5, M::Plus, Dash::Solid, 1.0),
        style(R::CovariateMeasurement, 3, M::Ring, Dash::Solid, 1.0),
        style(R::Iteration, 1, M::None, Dash::Solid, 1.0),
        style(R::RejectedIteration, 2, M::Cross, Dash::Solid, 1.0),
        style(R::Eigenvalue, 1, M::Disc, Dash::Solid, 1.0),
        style(R::Failed, 2, M::Cross, Dash::Solid, 1.0),
        style(R::Estimate, 1, M::FilledDiamond, Dash::Solid, 1.0),
        style(R::Simulated, 5, M::Disc, Dash::Solid, simulated_opacity),
        style(R::ObservedStatistic, 0, M::Disc, Dash::Solid, 1.0),
        style(R::SimulatedStatistic, 1, M::None, Dash::Dashed, 1.0),
        style(R::Reference, 5, M::None, Dash::Dotted, 1.0),
        style(R::Distribution, 1, M::None, Dash::Solid, 1.0),
        style(R::Other, 3, M::FilledSquare, Dash::DashDot, 1.0),
    ]
}

fn strings(values: &[&str]) -> Vec<String> {
    values.iter().map(|v| v.to_string()).collect()
}

impl Theme {
    /// The built-in light theme: dark ink on white, a qualitative palette from the Okabe–Ito
    /// hues each at 3:1 or more against the background.
    pub fn light() -> Self {
        Self {
            schema_version: PLOT_THEME_SCHEMA.into(),
            name: "light".into(),
            typography: Typography {
                family: "DejaVu Sans".into(),
                fallback: strings(&["Helvetica", "Arial", "sans-serif"]),
                title: 15.0,
                axis_title: 12.0,
                tick: 10.5,
                legend: 11.0,
                strip: 11.0,
                note: 10.0,
                footer: 9.0,
            },
            colors: Colors {
                background: "#FFFFFF".into(),
                panel: "#FFFFFF".into(),
                text: "#1A1A1A".into(),
                muted: "#555555".into(),
                axis: "#444444".into(),
                grid: "#E3E3E3".into(),
                strip_background: "#EFEFEF".into(),
                strip_text: "#1A1A1A".into(),
                footer: "#555555".into(),
                watermark: "#9A9A9A".into(),
            },
            palette: Palettes {
                qualitative: strings(&[
                    "#000000", "#0072B2", "#D55E00", "#009E73", "#CA73A3", "#5A5A5A",
                ]),
                sequential: strings(&["#F7FBFF", "#9ECAE1", "#4292C6", "#08519C", "#08306B"]),
                diverging: strings(&["#B2182B", "#EF8A62", "#F7F7F7", "#67A9CF", "#2166AC"]),
            },
            lines: Lines {
                axis: 1.0,
                grid: 0.6,
                data: 1.6,
                reference: 1.0,
                interval: 1.2,
            },
            spacing: Spacing {
                margin: 14.0,
                panel_gap: 14.0,
                legend_gap: 16.0,
                marker_size: 6.0,
            },
            major_grid: true,
            interval_opacity: 0.22,
            legend: LegendPosition::Right,
            roles: role_styles(false),
            footer: Footer {
                visible: true,
                fields: vec![
                    FooterField::Title,
                    FooterField::Model,
                    FooterField::Run,
                    FooterField::Revision,
                    FooterField::Endpoint,
                    FooterField::Objective,
                    FooterField::Status,
                    FooterField::FigureId,
                ],
                separator: " · ".into(),
            },
            notes: NotesDisplay::Full,
            titles: Titles::default(),
            numbers: crate::NumberFormat::default(),
            watermark: Watermark {
                text: None,
                visible: true,
                opacity: 0.12,
                angle: 30.0,
                size: 64.0,
                lifecycle: LifecycleMarks::default(),
            },
            labels: crate::labels::DisplayLabels::default(),
        }
    }

    /// The built-in dark theme: light ink on a near-black panel.
    pub fn dark() -> Self {
        let mut theme = Self::light();
        theme.name = "dark".into();
        theme.colors = Colors {
            background: "#14171C".into(),
            panel: "#14171C".into(),
            text: "#E6E6E6".into(),
            muted: "#A8ADB4".into(),
            axis: "#9AA0A6".into(),
            grid: "#2A3038".into(),
            strip_background: "#232830".into(),
            strip_text: "#E6E6E6".into(),
            footer: "#A8ADB4".into(),
            watermark: "#6B7078".into(),
        };
        theme.palette.qualitative = strings(&[
            "#E6E6E6", "#56B4E9", "#E69F00", "#CC79A7", "#D55E00", "#0072B2",
        ]);
        theme.palette.sequential =
            strings(&["#0B1F33", "#08519C", "#4292C6", "#9ECAE1", "#F7FBFF"]);
        theme.interval_opacity = 0.28;
        theme.roles = role_styles(true);
        theme
    }

    /// The built-in print theme: greys only, so every role is told apart by shape and dash.
    pub fn print() -> Self {
        let mut theme = Self::light();
        theme.name = "print".into();
        theme.colors.grid = "#E6E6E6".into();
        theme.palette.qualitative = strings(&[
            "#000000", "#000000", "#5A5A5A", "#8C8C8C", "#5A5A5A", "#8C8C8C",
        ]);
        theme.palette.sequential =
            strings(&["#FFFFFF", "#BDBDBD", "#8C8C8C", "#5A5A5A", "#000000"]);
        theme.palette.diverging = strings(&["#000000", "#8C8C8C", "#FFFFFF", "#8C8C8C", "#000000"]);
        theme.interval_opacity = 0.18;
        theme
    }

    pub fn built_in(name: &str) -> Option<Self> {
        match name {
            "light" => Some(Self::light()),
            "dark" => Some(Self::dark()),
            "print" => Some(Self::print()),
            _ => None,
        }
    }

    pub const BUILT_IN: [&'static str; 3] = ["light", "dark", "print"];

    pub fn role(&self, role: SeriesRole) -> &RoleStyle {
        self.roles
            .iter()
            .find(|r| r.role == role)
            .expect("a checked theme styles every role")
    }

    /// Every problem with the theme; empty when a renderer can use it.
    pub fn problems(&self) -> Vec<String> {
        let mut out = self.labels.problems();
        if self.schema_version != PLOT_THEME_SCHEMA {
            out.push(format!(
                "schema_version: expected {PLOT_THEME_SCHEMA}, found {}",
                self.schema_version
            ));
        }
        out.extend(
            self.numbers
                .problems()
                .into_iter()
                .map(|p| format!("numbers.{p}")),
        );
        let c = &self.colors;
        for (name, value) in [
            ("background", &c.background),
            ("panel", &c.panel),
            ("text", &c.text),
            ("muted", &c.muted),
            ("axis", &c.axis),
            ("grid", &c.grid),
            ("strip_background", &c.strip_background),
            ("strip_text", &c.strip_text),
            ("footer", &c.footer),
            ("watermark", &c.watermark),
        ] {
            if parse_hex(value).is_none() {
                out.push(format!("colors.{name}: `{value}` is not #rrggbb"));
            }
        }
        for (name, palette) in [
            ("qualitative", &self.palette.qualitative),
            ("sequential", &self.palette.sequential),
            ("diverging", &self.palette.diverging),
        ] {
            if palette.is_empty() {
                out.push(format!("palette.{name}: empty"));
            }
            for value in palette {
                if parse_hex(value).is_none() {
                    out.push(format!("palette.{name}: `{value}` is not #rrggbb"));
                }
            }
        }
        let t = &self.typography;
        for (name, size) in [
            ("title", t.title),
            ("axis_title", t.axis_title),
            ("tick", t.tick),
            ("legend", t.legend),
            ("strip", t.strip),
            ("note", t.note),
            ("footer", t.footer),
        ] {
            if !(size.is_finite() && size > 0.0) {
                out.push(format!("typography.{name}: {size} is not a positive size"));
            }
        }
        for role in SeriesRole::ALL {
            match self.roles.iter().filter(|r| r.role == role).count() {
                0 => out.push(format!("roles: no style for `{}`", role.word())),
                1 => {}
                _ => out.push(format!("roles: more than one style for `{}`", role.word())),
            }
        }
        for style in &self.roles {
            if style.color >= self.palette.qualitative.len() {
                out.push(format!(
                    "roles: `{}` names colour {} of a palette of {}",
                    style.role.word(),
                    style.color,
                    self.palette.qualitative.len()
                ));
            }
            if !(style.opacity > 0.0 && style.opacity <= 1.0) {
                out.push(format!(
                    "roles: `{}` opacity {} is not in (0, 1]",
                    style.role.word(),
                    style.opacity
                ));
            }
        }
        for (name, value) in [
            ("interval_opacity", self.interval_opacity),
            ("watermark.opacity", self.watermark.opacity),
        ] {
            if !(0.0..=1.0).contains(&value) {
                out.push(format!("{name}: {value} is not in [0, 1]"));
            }
        }
        out
    }

    pub fn digest(&self) -> String {
        canonical_digest(self)
    }
}

/// `#rrggbb` as its three channels.
pub fn parse_hex(value: &str) -> Option<[u8; 3]> {
    let hex = value.strip_prefix('#')?;
    if hex.len() != 6 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let channel = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).ok();
    Some([channel(0)?, channel(2)?, channel(4)?])
}

/// A theme after its overrides, with what it was made from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResolvedTheme {
    pub theme: Theme,
    /// The base theme's name and the digest of each patch applied, in order.
    pub base: String,
    pub patch_digests: Vec<String>,
    /// `sha256:<hex>` of the resolved theme's canonical JSON.
    pub digest: String,
}

/// Applies `patches` (JSON merge patches, RFC 7396) to `base` in order and checks the result.
pub fn resolve(base: &Theme, patches: &[serde_json::Value]) -> Result<ResolvedTheme, Vec<String>> {
    let mut value = serde_json::to_value(base).expect("a theme serializes");
    for patch in patches {
        merge_patch(&mut value, patch);
    }
    let theme: Theme = serde_json::from_value(value).map_err(|e| vec![e.to_string()])?;
    let problems = theme.problems();
    if !problems.is_empty() {
        return Err(problems);
    }
    Ok(ResolvedTheme {
        digest: theme.digest(),
        base: base.name.clone(),
        patch_digests: patches.iter().map(canonical_digest).collect(),
        theme,
    })
}

/// RFC 7396: an object merges key by key, `null` removes a key, anything else replaces.
pub fn merge_patch(target: &mut serde_json::Value, patch: &serde_json::Value) {
    match patch {
        serde_json::Value::Object(entries) => {
            if !target.is_object() {
                *target = serde_json::Value::Object(Default::default());
            }
            let map = target.as_object_mut().expect("an object");
            for (key, value) in entries {
                if value.is_null() {
                    map.remove(key);
                } else {
                    merge_patch(
                        map.entry(key.clone()).or_insert(serde_json::Value::Null),
                        value,
                    );
                }
            }
        }
        other => *target = other.clone(),
    }
}
