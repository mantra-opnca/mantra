//! An HTML rendering of a scene (issue #361): one self-contained page whose poster is the SVG
//! `plot render` writes, whose payload holds every frame's triangles exactly as the scene model
//! counts them, whose bytes repeat, and which reaches nothing outside itself.

use mantra_plot_render::{
    embedded_figure_id, render_html, render_svg, viewer_digest, RenderSettings, View,
    VIEWER_PAYLOAD_SCHEMA,
};
use mantra_plot_spec::theme::{resolve, ResolvedTheme};
use mantra_plot_spec::*;
use serde_json::Value;

fn light() -> ResolvedTheme {
    resolve(&Theme::light(), &[]).unwrap()
}

/// Three frames of `k (x^2 + y^2)` on a 5 x 4 grid, the last frame with a hole.
fn framed(domains: FrameDomains) -> Figure {
    let (mut xs, mut ys, mut zs, mut ids, mut frames) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for k in 1..=3 {
        for j in 0..4 {
            for i in 0..5 {
                let (x, y) = (-1.0 + 0.5 * i as f64, -1.0 + 2.0 * j as f64 / 3.0);
                xs.push(x);
                ys.push(y);
                zs.push((k != 3 || (i, j) != (2, 1)).then_some(k as f64 * (x * x + y * y)));
                ids.push(Some(format!("k{k}-{i}-{j}")));
                frames.push(Some(format!("k{k}")));
            }
        }
    }
    let mut figure = Figure::new(
        "A bowl that deepens",
        Scale::continuous("x"),
        Scale::continuous("y"),
    );
    figure.tables.push(
        DataTable::new("samples")
            .with(Column::text("id", ColumnRole::SourceRow, ids))
            .with(Column::finite("x", xs))
            .with(Column::finite("y", ys))
            .with(Column::number("z", zs))
            .with(Column::text("frame", ColumnRole::Value, frames)),
    );
    let mut layer = Layer::new(
        "bowl",
        "height <&> \"depth\"",
        SeriesRole::Distribution,
        Geom::Surface,
    );
    layer.table = Some("samples".into());
    layer.mapping = Mapping {
        z: Some("z".into()),
        fill: Some("z".into()),
        id: Some("id".into()),
        frame: Some("frame".into()),
        ..Mapping::xy("x", "y")
    };
    figure.layers.push(layer);
    figure.fill = Some(ColorScale::continuous("height", PaletteKind::Sequential));
    figure.z = Some(Scale::continuous("height"));
    figure.scene = Some(Scene3d {
        mesh_lines: true,
        ..Scene3d::default()
    });
    figure.frame = Some(FrameAxis {
        label: "depth".into(),
        unit: Some("m".into()),
        frames: (1..=3)
            .map(|k| Frame {
                id: format!("k{k}"),
                value: FrameValue::Number { value: k as f64 },
                label: None,
            })
            .collect(),
        poster: Some("k2".into()),
        domains,
        playback: Playback::default(),
    });
    figure
}

fn page(figure: &Figure, settings: &RenderSettings) -> String {
    assert_eq!(figure.problems(&[]), Vec::new());
    render_html(figure, &light(), settings).unwrap().html
}

/// The JSON a page carries for its viewer.
fn payload(html: &str) -> Value {
    let open = "<script type=\"application/json\" id=\"mantra-figure\">";
    let start = html.find(open).unwrap() + open.len();
    let end = start + html[start..].find("</script>").unwrap();
    serde_json::from_str(&html[start..end]).unwrap()
}

fn base64(text: &str) -> Vec<u8> {
    let value = |c: u8| match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' => 62,
        _ => 63,
    };
    let digits: Vec<u8> = text.bytes().filter(|c| *c != b'=').map(value).collect();
    let mut out = Vec::new();
    for chunk in digits.chunks(4) {
        let n = chunk
            .iter()
            .enumerate()
            .fold(0u32, |n, (k, d)| n | (u32::from(*d) << (18 - 6 * k)));
        for k in 0..chunk.len() - 1 {
            out.push((n >> (16 - 8 * k)) as u8);
        }
    }
    out
}

#[test]
fn a_page_holds_the_poster_svg_every_frame_s_triangles_and_repeats_its_bytes() {
    let figure = framed(FrameDomains::default());
    let settings = RenderSettings::default();
    let html = page(&figure, &settings);
    assert_eq!(html, page(&figure, &settings));
    assert!(html.starts_with("<!doctype html>\n<html lang=\"en\">"));
    // The poster is the SVG `plot render` writes of the poster frame, byte for byte.
    let svg = render_svg(&figure, &light(), &settings).unwrap();
    assert_eq!(svg.frame.as_deref(), Some("k2"));
    let body = svg
        .svg
        .strip_prefix("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n")
        .unwrap();
    assert!(html.contains(&format!(
        "<figure id=\"mantra-poster\" class=\"poster\">\n{body}"
    )));
    assert!(html.contains(&format!(
        "<meta name=\"mantra:figure-digest\" content=\"{}\">",
        figure.digest()
    )));
    assert!(html.contains(&viewer_digest()));
    // The payload: every frame, the poster's index, every triangle the scene model drew.
    let p = payload(&html);
    assert_eq!(p["schema"], VIEWER_PAYLOAD_SCHEMA);
    assert_eq!(p["poster"], 1);
    let frames = p["frames"].as_array().unwrap();
    assert_eq!(frames.len(), 3);
    for (k, frame) in frames.iter().enumerate() {
        assert_eq!(frame["id"], format!("k{}", k + 1));
        assert_eq!(
            frame["ticker"],
            format!("depth = {} m ({} of 3)", k + 1, k + 1)
        );
        let drawn = render_svg(
            &figure,
            &light(),
            &RenderSettings {
                frame: Some(format!("k{}", k + 1)),
                ..RenderSettings::default()
            },
        )
        .unwrap()
        .scenes;
        let triangles: usize = frame["surfaces"][0]["cells"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| usize::from(!c[4].is_null()) + usize::from(!c[5].is_null()))
            .sum();
        assert_eq!(triangles, drawn[0].triangles_drawn);
        assert_eq!(frame["outcomes"][0]["hole_cells"], drawn[0].hole_cells);
        assert_eq!(
            frame["outcomes"][0]["triangles_underside"],
            drawn[0].triangles_underside
        );
        // Each triangle: its top and underside colours, its normal up the box, its corners in it.
        for cell in frame["surfaces"][0]["cells"].as_array().unwrap() {
            for t in [&cell[4], &cell[5]].into_iter().filter(|t| !t.is_null()) {
                let t = t.as_array().unwrap();
                assert!(t[0].as_str().unwrap().starts_with('#'));
                assert!(t[1].as_str().unwrap().starts_with('#'));
                assert_eq!(t[0], t[1], "flat shading by default: both sides alike");
                assert!(t[4].as_f64().unwrap() > 0.0);
                assert_eq!((t.len() - 5) % 3, 0);
                for (m, v) in t[5..].iter().enumerate() {
                    let h = [0.5, 0.5, 0.35][m % 3];
                    assert!(v.as_f64().unwrap().abs() <= h * (1.0 + 1e-12));
                }
            }
        }
        // A frame's notes are its scene's; the ticker is the page's own line.
        assert!(!frame["notes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n == &frame["ticker"]));
    }
    assert_eq!(frames[2]["outcomes"][0]["hole_cells"], 4);
    assert!(frames[2]["notes"].as_array().unwrap().iter().any(|n| n
        .as_str()
        .unwrap()
        .contains("4 of 12 cells have a vertex without a height")));
    // Under global domains, the same box ticks in every frame.
    assert_eq!(frames[0]["ticks"], frames[2]["ticks"]);
    assert!(!html.contains("mantra-rescaled"));
    // The data: every frame's rows, as a table and as a CSV that reads back.
    assert_eq!(html.matches("<tr><td>").count(), 60);
    let marker = "href=\"data:text/csv;charset=utf-8;base64,";
    let start = html.find(marker).unwrap() + marker.len();
    let csv = String::from_utf8(base64(
        &html[start..start + html[start..].find('"').unwrap()],
    ))
    .unwrap();
    let lines: Vec<&str> = csv.split("\r\n").filter(|l| !l.is_empty()).collect();
    assert_eq!(lines[0], "id,x,y,z,frame");
    assert_eq!(lines.len(), 61);
    assert_eq!(lines[1], "k1-0-0,-1,-1,2,k1");
    // The hole is an empty cell, never a number.
    assert!(lines.contains(&"k3-2-1,0,-0.33333333333333337,,k3"));
    // Nothing outside the page: no source, link or style is fetched from anywhere.
    for attribute in [
        "src=\"http",
        "href=\"http",
        "src=\"//",
        "href=\"//",
        "@import",
        "url(http",
    ] {
        assert!(!html.contains(attribute), "{attribute}");
    }
    // Text is escaped where it is written; the payload cannot close its element.
    assert!(html.contains("height &lt;&amp;&gt; &quot;depth&quot;"));
    assert!(!payload_text(&html).contains('<'));
    // The summary names every frame and each frame's extremes, collapsed as the data is.
    assert!(html.contains(
        "<details id=\"mantra-summary\" class=\"summary\"><summary>Summary (3 frames)</summary>"
    ));
    assert!(!html.contains("<details open"));
    assert!(html.contains("<th scope=\"row\">depth = 3 m (3 of 3)</th>"));
    assert!(html.contains("6 at k3-0-0"));
}

fn payload_text(html: &str) -> &str {
    let open = "<script type=\"application/json\" id=\"mantra-figure\">";
    let start = html.find(open).unwrap() + open.len();
    &html[start..start + html[start..].find("</script>").unwrap()]
}

#[test]
fn a_per_frame_domain_is_said_once_and_each_frame_carries_its_own_scale() {
    let html = page(
        &framed(FrameDomains {
            axes: DomainPolicy::PerFrame,
            color: DomainPolicy::PerFrame,
        }),
        &RenderSettings::default(),
    );
    let warning =
        "axes and colour rescaled per frame: a change between frames may be a change of scale";
    assert_eq!(html.matches("id=\"mantra-rescaled\"").count(), 1);
    assert!(html.contains(&format!(
        "<p id=\"mantra-rescaled\" class=\"warning\" role=\"note\">{warning}</p>"
    )));
    let p = payload(&html);
    let frames = p["frames"].as_array().unwrap();
    for frame in frames {
        assert!(!frame["notes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n == warning));
    }
    assert_ne!(frames[0]["ticks"][2], frames[2]["ticks"][2]);
    assert_ne!(frames[0]["legend"], frames[2]["legend"]);
}

#[test]
fn a_page_is_of_a_scene_names_its_project_figure_and_is_refused_otherwise() {
    let figure = framed(FrameDomains::default());
    let named = page(
        &figure,
        &RenderSettings {
            figure_id: Some("fig:0123abcd".into()),
            ..RenderSettings::default()
        },
    );
    assert_eq!(
        embedded_figure_id(named.as_bytes()).as_deref(),
        Some("fig:0123abcd")
    );
    assert_eq!(
        embedded_figure_id(page(&figure, &RenderSettings::default()).as_bytes()),
        None
    );
    // The frame asked for is the one the page opens on.
    let opened = page(
        &figure,
        &RenderSettings {
            frame: Some("k3".into()),
            ..RenderSettings::default()
        },
    );
    assert_eq!(payload(&opened)["poster"], 2);
    // A figure without a scene, or the top-down view, is no page.
    let flat = figure.select_frame("k1").unwrap().top_down().unwrap();
    assert_eq!(
        render_html(&flat, &light(), &RenderSettings::default())
            .unwrap_err()
            .to_string(),
        "render settings: an HTML rendering is a 3-D scene to turn and step through; this figure has no scene: draw it as SVG or PNG"
    );
    assert_eq!(
        render_html(
            &figure,
            &light(),
            &RenderSettings {
                view: View::TopDown,
                ..RenderSettings::default()
            }
        )
        .unwrap_err()
        .to_string(),
        "render settings: an HTML rendering carries its own top-down view; draw it with the scene view"
    );
    // A page without frames has no frame controls, and opens on its one scene.
    let single = figure.select_frame("k1").unwrap();
    let html = page(&single, &RenderSettings::default());
    assert!(!html.contains("id=\"mantra-play\"") && !html.contains("id=\"mantra-scrub\""));
    let p = payload(&html);
    assert_eq!(p["frames"].as_array().unwrap().len(), 1);
    assert!(p["frames"][0]["id"].is_null() && p["frame_axis"].is_null());
}

/// Every `id="..."` written outside the payload.
fn ids_in(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(at) = rest.find(" id=\"") {
        rest = &rest[at + 5..];
        let end = rest.find('"').unwrap();
        out.push(rest[..end].to_string());
        rest = &rest[end..];
    }
    out
}

/// Every id `text` refers to: `url(#...)`, `href="#..."` and `aria-labelledby`.
fn references_in(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (open, close) in [("url(#", ')'), ("href=\"#", '"')] {
        let mut rest = text;
        while let Some(at) = rest.find(open) {
            rest = &rest[at + open.len()..];
            let end = rest.find(close).unwrap();
            out.push(rest[..end].to_string());
        }
    }
    let mut rest = text;
    while let Some(at) = rest.find("aria-labelledby=\"") {
        rest = &rest[at + 17..];
        let end = rest.find('"').unwrap();
        out.extend(rest[..end].split(' ').map(str::to_string));
    }
    out
}

#[test]
fn every_id_in_a_page_is_its_own_and_every_reference_finds_its_element() {
    let figure = framed(FrameDomains::default());
    let settings = RenderSettings::default();
    let html = page(&figure, &settings);
    // The top-down view stands inline, as the poster does: no image of it.
    assert!(html
        .contains("<details id=\"mantra-top-down\"><summary>Top-down view of depth = 2 m (2 of 3)</summary>\n<svg xmlns="));
    assert!(!html.contains("<img"));
    // Drawn once, at the poster frame, it says which; the viewer's own camera turns straight down.
    assert!(html.contains("<summary>Top-down view of depth = 2 m (2 of 3)</summary>"));
    assert!(html.contains("<button id=\"mantra-above\" type=\"button\">View from above</button>"));
    assert!(!html.contains("image/svg+xml"));
    // It is the top-down SVG with its ids prefixed, and the prefix changes nothing else.
    let top = |prefix: &str| {
        render_svg(
            &figure,
            &light(),
            &RenderSettings {
                view: View::TopDown,
                id_prefix: prefix.into(),
                ..RenderSettings::default()
            },
        )
        .unwrap()
        .svg
    };
    let prefixed = top("top-down-");
    let body = prefixed
        .strip_prefix("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n")
        .unwrap();
    assert!(html.contains(body));
    assert!(prefixed.contains("url(#top-down-"));
    assert_eq!(prefixed.replace("top-down-", ""), top(""));
    // The page as a browser holds it, each frame's colour scale in place in turn: every id is
    // declared once, and every reference is to an id the page declares.
    let open = "<script type=\"application/json\" id=\"mantra-figure\">";
    let script = html.find(open).unwrap();
    let outside = &html[..script + open.len()];
    let p = payload(&html);
    for frame in p["frames"].as_array().unwrap() {
        let legend = frame["legend"].as_str().unwrap();
        assert!(legend.contains("id=\"legend-figure-title\""));
        let document = format!("{outside}{legend}");
        let ids = ids_in(&document);
        let mut unique = ids.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), ids.len(), "an id is declared twice");
        for reference in references_in(&document) {
            assert!(ids.contains(&reference), "#{reference} names nothing");
        }
    }
}
