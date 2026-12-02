//! What layout produces and the SVG writer draws: a tree of primitives in CSS pixels. Numbers
//! are written with two decimals and every id is derived from the figure, so the same figure,
//! theme and settings always give the same bytes.

use std::fmt::Write as _;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Anchor {
    Start,
    Middle,
    End,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stroke {
    pub color: String,
    pub width: f64,
    /// Dash lengths in pixels; empty is solid.
    pub dash: Vec<f64>,
    pub opacity: f64,
}

impl Stroke {
    pub fn solid(color: &str, width: f64) -> Self {
        Self {
            color: color.to_string(),
            width,
            dash: Vec::new(),
            opacity: 1.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Fill {
    pub color: String,
    pub opacity: f64,
}

impl Fill {
    pub fn solid(color: &str) -> Self {
        Self {
            color: color.to_string(),
            opacity: 1.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Element {
    Group {
        id: Option<String>,
        class: Option<String>,
        /// An accessible name (`<title>`).
        title: Option<String>,
        /// The id of a clip rectangle defined in the scene.
        clip: Option<String>,
        /// `data-*` attributes (a layer's table, a mark's row).
        data: Vec<(String, String)>,
        children: Vec<Element>,
    },
    Rect {
        x: f64,
        y: f64,
        w: f64,
        h: f64,
        fill: Option<Fill>,
        stroke: Option<Stroke>,
        data: Vec<(String, String)>,
    },
    Path {
        d: String,
        fill: Option<Fill>,
        stroke: Option<Stroke>,
        data: Vec<(String, String)>,
    },
    Text {
        x: f64,
        y: f64,
        text: String,
        size: f64,
        anchor: Anchor,
        bold: bool,
        color: String,
        opacity: f64,
        /// Degrees, clockwise, about (x, y).
        rotate: f64,
    },
    /// A horizontal linear gradient in user space from `x1` to `x2`, referenced by a fill
    /// `url(#id)`; written in a `<defs>` of its own where it stands.
    LinearGradient {
        id: String,
        x1: f64,
        x2: f64,
        /// (offset in [0, 1], `#rrggbb`, opacity).
        stops: Vec<(f64, String, f64)>,
    },
}

/// A gradient stop's offset: five decimals at most, no trailing zeros.
fn offset(value: f64) -> String {
    let rounded = (value.clamp(0.0, 1.0) * 1e5).round() / 1e5;
    let mut text = format!("{rounded:.5}");
    while text.ends_with('0') {
        text.pop();
    }
    if text.ends_with('.') {
        text.pop();
    }
    text
}

/// A clip rectangle, referenced by id.
#[derive(Debug, Clone, PartialEq)]
pub struct Clip {
    pub id: String,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    pub width: f64,
    pub height: f64,
    pub title: String,
    /// The accessible description: what the figure shows and what it is built from.
    pub description: String,
    /// Machine-readable provenance, written into `<metadata>` as JSON.
    pub metadata: serde_json::Value,
    pub font_family: String,
    pub clips: Vec<Clip>,
    pub elements: Vec<Element>,
}

/// A number as SVG writes it: two decimals at most, no trailing zeros, never `-0`.
pub fn num(value: f64) -> String {
    let rounded = (value * 100.0).round() / 100.0;
    let rounded = if rounded == 0.0 { 0.0 } else { rounded };
    let mut text = format!("{rounded:.2}");
    while text.ends_with('0') {
        text.pop();
    }
    if text.ends_with('.') {
        text.pop();
    }
    text
}

pub fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
    out
}

/// A paint as written: a `url(#id)` reference takes the ids' prefix, a colour is itself.
fn colour<'a>(ids: &str, color: &'a str) -> std::borrow::Cow<'a, str> {
    match color.strip_prefix("url(#") {
        Some(rest) if !ids.is_empty() => format!("url(#{ids}{rest}").into(),
        _ => color.into(),
    }
}

fn paint(out: &mut String, ids: &str, fill: &Option<Fill>, stroke: &Option<Stroke>) {
    match fill {
        Some(f) => {
            let _ = write!(out, " fill=\"{}\"", colour(ids, &f.color));
            if f.opacity < 1.0 {
                let _ = write!(out, " fill-opacity=\"{}\"", num(f.opacity));
            }
        }
        None => out.push_str(" fill=\"none\""),
    }
    if let Some(s) = stroke {
        let _ = write!(
            out,
            " stroke=\"{}\" stroke-width=\"{}\"",
            colour(ids, &s.color),
            num(s.width)
        );
        if !s.dash.is_empty() {
            let dash: Vec<String> = s.dash.iter().map(|d| num(*d)).collect();
            let _ = write!(out, " stroke-dasharray=\"{}\"", dash.join(" "));
        }
        if s.opacity < 1.0 {
            let _ = write!(out, " stroke-opacity=\"{}\"", num(s.opacity));
        }
        out.push_str(" stroke-linejoin=\"round\" stroke-linecap=\"butt\"");
    }
}

fn data_attrs(out: &mut String, data: &[(String, String)]) {
    for (k, v) in data {
        let _ = write!(out, " data-{k}=\"{}\"", escape(v));
    }
}

fn write_element(out: &mut String, ids: &str, element: &Element, depth: usize) {
    let indent = "  ".repeat(depth);
    match element {
        Element::Group {
            id,
            class,
            title,
            clip,
            data,
            children,
        } => {
            out.push_str(&indent);
            out.push_str("<g");
            if let Some(id) = id {
                let _ = write!(out, " id=\"{ids}{}\"", escape(id));
            }
            if let Some(class) = class {
                let _ = write!(out, " class=\"{}\"", escape(class));
            }
            if let Some(clip) = clip {
                let _ = write!(out, " clip-path=\"url(#{ids}{clip})\"");
            }
            data_attrs(out, data);
            out.push_str(">\n");
            if let Some(title) = title {
                let _ = writeln!(out, "{indent}  <title>{}</title>", escape(title));
            }
            for child in children {
                write_element(out, ids, child, depth + 1);
            }
            let _ = writeln!(out, "{indent}</g>");
        }
        Element::Rect {
            x,
            y,
            w,
            h,
            fill,
            stroke,
            data,
        } => {
            let _ = write!(
                out,
                "{indent}<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\"",
                num(*x),
                num(*y),
                num(w.max(0.0)),
                num(h.max(0.0))
            );
            paint(out, ids, fill, stroke);
            data_attrs(out, data);
            out.push_str("/>\n");
        }
        Element::Path {
            d,
            fill,
            stroke,
            data,
        } => {
            let _ = write!(out, "{indent}<path d=\"{d}\"");
            paint(out, ids, fill, stroke);
            data_attrs(out, data);
            out.push_str("/>\n");
        }
        Element::Text {
            x,
            y,
            text,
            size,
            anchor,
            bold,
            color,
            opacity,
            rotate,
        } => {
            let _ = write!(
                out,
                "{indent}<text x=\"{}\" y=\"{}\" font-size=\"{}\" fill=\"{}\"",
                num(*x),
                num(*y),
                num(*size),
                colour(ids, color)
            );
            match anchor {
                Anchor::Start => {}
                Anchor::Middle => out.push_str(" text-anchor=\"middle\""),
                Anchor::End => out.push_str(" text-anchor=\"end\""),
            }
            if *bold {
                out.push_str(" font-weight=\"bold\"");
            }
            if *opacity < 1.0 {
                let _ = write!(out, " fill-opacity=\"{}\"", num(*opacity));
            }
            if *rotate != 0.0 {
                let _ = write!(
                    out,
                    " transform=\"rotate({} {} {})\"",
                    num(*rotate),
                    num(*x),
                    num(*y)
                );
            }
            let _ = writeln!(out, ">{}</text>", escape(text));
        }
        Element::LinearGradient { id, x1, x2, stops } => {
            let _ = writeln!(
                out,
                "{indent}<defs><linearGradient id=\"{ids}{}\" gradientUnits=\"userSpaceOnUse\" x1=\"{}\" y1=\"0\" x2=\"{}\" y2=\"0\">",
                escape(id),
                num(*x1),
                num(*x2)
            );
            for (at, color, opacity) in stops {
                let _ = write!(
                    out,
                    "{indent}  <stop offset=\"{}\" stop-color=\"{color}\"",
                    offset(*at)
                );
                if *opacity < 1.0 {
                    let _ = write!(out, " stop-opacity=\"{}\"", num(*opacity));
                }
                out.push_str("/>\n");
            }
            let _ = writeln!(out, "{indent}</linearGradient></defs>");
        }
    }
}

impl Scene {
    /// The scene as an SVG document.
    pub fn to_svg(&self) -> String {
        self.to_svg_with_ids("")
    }

    /// The scene as an SVG document whose every id, and every reference to one, starts with
    /// `ids`, so it can stand inline in a document beside another rendering.
    pub fn to_svg_with_ids(&self, ids: &str) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>");
        let _ = writeln!(
            out,
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" role=\"img\" aria-labelledby=\"{ids}figure-title {ids}figure-desc\" font-family=\"{}\">",
            escape(&self.font_family),
            w = num(self.width),
            h = num(self.height)
        );
        let _ = writeln!(
            out,
            "  <title id=\"{ids}figure-title\">{}</title>",
            escape(&self.title)
        );
        let _ = writeln!(
            out,
            "  <desc id=\"{ids}figure-desc\">{}</desc>",
            escape(&self.description)
        );
        let metadata = serde_json::to_string(&self.metadata).expect("metadata serializes");
        // `]]>` cannot occur inside CDATA; split it where a value happens to hold it.
        let _ = writeln!(
            out,
            "  <metadata id=\"{ids}mantra-provenance\"><![CDATA[{}]]></metadata>",
            metadata.replace("]]>", "]]]]><![CDATA[>")
        );
        if !self.clips.is_empty() {
            out.push_str("  <defs>\n");
            for clip in &self.clips {
                let _ = writeln!(
                    out,
                    "    <clipPath id=\"{ids}{}\"><rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\"/></clipPath>",
                    clip.id,
                    num(clip.x),
                    num(clip.y),
                    num(clip.w),
                    num(clip.h)
                );
            }
            out.push_str("  </defs>\n");
        }
        for element in &self.elements {
            write_element(&mut out, ids, element, 1);
        }
        out.push_str("</svg>\n");
        out
    }
}

/// A path through `points`: `M x y L x y ...`.
pub fn polyline(points: &[(f64, f64)]) -> String {
    let mut d = String::new();
    for (i, (x, y)) in points.iter().enumerate() {
        let _ = write!(
            d,
            "{}{} {}",
            if i == 0 { "M" } else { " L" },
            num(*x),
            num(*y)
        );
    }
    d
}

/// A closed path through `points`.
pub fn polygon(points: &[(f64, f64)]) -> String {
    let mut d = polyline(points);
    d.push_str(" Z");
    d
}
