//! The fill scale's less travelled branches (issue #351): the colour bar laid under the panels
//! with its steps, extension triangles, break ticks and label anchors; labels moved apart and
//! joined to their ticks where two levels are close, and thinned, the rest named in a note, where
//! the breaks are too dense for that; a scale with no values to show; fields with a vertex without a value,
//! a coordinate the scale cannot place, or a facet that cuts the grid; a diverging field read
//! through its midpoint; a one-colour palette; a constant value; clipped tiles and regions.

use mantra_plot_render::{render_svg, text, RenderSettings, Rendered};
use mantra_plot_spec::theme::{resolve, ResolvedTheme};
use mantra_plot_spec::*;
use serde_json::json;

fn light(patches: &[serde_json::Value]) -> ResolvedTheme {
    resolve(&Theme::light(), patches).unwrap()
}

fn render(figure: &Figure, theme: &ResolvedTheme) -> Rendered {
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    render_svg(figure, theme, &RenderSettings::default()).unwrap()
}

/// The children of the group with id `id`.
fn group<'a>(svg: &'a str, id: &str) -> &'a str {
    let open = format!("id=\"{id}\"");
    let start = svg
        .find(&open)
        .unwrap_or_else(|| panic!("no group {id} in {svg}"));
    &svg[start..start + svg[start..].find("</g>").unwrap()]
}

/// The lines of `svg` that carry `needle`.
fn lines_with<'a>(svg: &'a str, needle: &str) -> Vec<&'a str> {
    svg.lines().filter(|l| l.contains(needle)).collect()
}

fn attr<'a>(line: &'a str, name: &str) -> &'a str {
    let key = format!(" {name}=\"");
    let start = line
        .find(&key)
        .unwrap_or_else(|| panic!("no {name} in {line}"))
        + key.len();
    &line[start..start + line[start..].find('"').unwrap()]
}

fn number(line: &str, name: &str) -> f64 {
    attr(line, name).parse().unwrap()
}

/// The vertices of a path's `d`.
fn vertices(line: &str) -> Vec<(f64, f64)> {
    attr(line, "d")
        .split(['M', 'L', 'Z'])
        .filter(|p| !p.trim().is_empty())
        .map(|p| {
            let mut v = p.split_whitespace().map(|v| v.parse::<f64>().unwrap());
            (v.next().unwrap(), v.next().unwrap())
        })
        .collect()
}

/// The text of a `<text>` line.
fn content(line: &str) -> &str {
    let start = line.find('>').unwrap() + 1;
    &line[start..line.rfind("</text>").unwrap()]
}

/// A continuous scale `value` with no breaks or steps.
fn continuous(
    palette: PaletteKind,
    limits: Option<[f64; 2]>,
    midpoint: Option<f64>,
    out_of_range: Option<OutOfRange>,
) -> ColorScale {
    ColorScale::Continuous {
        label: "value".into(),
        unit: None,
        palette,
        limits,
        midpoint,
        transform: Transform::Linear,
        breaks: None,
        steps: None,
        out_of_range,
        numbers: None,
    }
}

/// A figure of points coloured by `value` on `fill`.
fn coloured_points(fill: ColorScale, values: Vec<Option<f64>>) -> Figure {
    let n = values.len();
    let mut figure = Figure::new("bar", Scale::continuous("x"), Scale::continuous("y"));
    figure.tables.push(
        DataTable::new("t")
            .with(Column::finite("x", (0..n).map(|i| i as f64)))
            .with(Column::finite("y", (0..n).map(|i| i as f64)))
            .with(Column::number("value", values)),
    );
    let mut layer = Layer::new("obs", "obs", SeriesRole::Observed, Geom::Point);
    layer.table = Some("t".into());
    layer.mapping = Mapping::xy("x", "y");
    layer.mapping.fill = Some("value".into());
    figure.layers.push(layer);
    figure.fill = Some(fill);
    figure
}

fn level_scale(
    breaks: Vec<f64>,
    steps: Option<Vec<f64>>,
    out_of_range: Option<OutOfRange>,
) -> ColorScale {
    ColorScale::Continuous {
        label: "level".into(),
        unit: None,
        palette: PaletteKind::Diverging,
        limits: Some([0.0, 10.0]),
        midpoint: Some(5.0),
        transform: Transform::Linear,
        breaks: Some(breaks),
        steps,
        out_of_range,
        numbers: None,
    }
}

#[test]
fn a_bottom_colour_bar_draws_its_steps_extensions_breaks_and_label_anchors() {
    let figure = coloured_points(
        level_scale(
            vec![2.0, 4.0, 6.0, 8.0, 12.0],
            Some(vec![0.0, 2.5, 5.0, 7.5, 10.0]),
            Some(OutOfRange::Extend),
        ),
        vec![Some(-1.0), Some(3.0), Some(11.0)],
    );
    let svg = render(&figure, &light(&[json!({"legend": "bottom"})])).svg;
    let legend = group(&svg, "legend");
    // One cell per pair of consecutive steps, left to right, touching, each its own colour.
    let cells = lines_with(legend, "<rect ");
    assert_eq!(cells.len(), 4, "{legend}");
    let (bar_y, bar_h) = (number(cells[0], "y"), number(cells[0], "height"));
    for pair in cells.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        assert!(number(b, "x") > number(a, "x"));
        assert!(
            (number(a, "x") + number(a, "width") - 0.3 - number(b, "x")).abs() < 0.02,
            "{a} | {b}"
        );
        assert_ne!(attr(a, "fill"), attr(b, "fill"));
        assert_eq!(number(b, "y"), bar_y);
    }
    let left = number(cells[0], "x");
    let right = number(cells[3], "x") + number(cells[3], "width") - 0.3;
    // An extension triangle at each end, pointing out of the bar, in the end colours.
    let triangles = lines_with(legend, "data-extension=\"true\"");
    assert_eq!(triangles.len(), 2, "{legend}");
    let (low, high) = (vertices(triangles[0]), vertices(triangles[1]));
    assert_eq!(low.len(), 3);
    assert!((low[0].0 - left).abs() < 0.02 && (low[1].0 - left).abs() < 0.02);
    assert!(low[2].0 < left - 1.0, "{low:?}");
    assert!((low[2].1 - (bar_y + bar_h / 2.0)).abs() < 0.02);
    assert!(
        (high[0].0 - right).abs() < 0.02 && high[2].0 > right + 1.0,
        "{high:?}"
    );
    assert!((low[2].0 - left + (high[2].0 - right)).abs() < 0.02);
    assert_eq!(attr(triangles[0], "fill"), "#B2182B");
    assert_eq!(attr(triangles[1], "fill"), "#2166AC");
    // A tick under the bar at each break inside the limits, at its place on it; 12 has none.
    let ticks = lines_with(legend, "data-break=");
    let marked: Vec<&str> = ticks.iter().map(|l| attr(l, "data-break")).collect();
    assert_eq!(marked, ["2", "4", "6", "8"]);
    for tick in &ticks {
        let at: f64 = attr(tick, "data-break").parse().unwrap();
        let p = vertices(tick);
        let expected = left + (right - left) * at / 10.0;
        assert!((p[0].0 - expected).abs() < 0.02, "{tick}");
        assert!(p[0].1 >= bar_y + bar_h - 0.02 && p[1].1 > p[0].1);
    }
    // The limits are labelled at the ends, anchored inwards; the breaks and the midpoint centred.
    let labels: Vec<&str> = lines_with(legend, "<text ")
        .into_iter()
        .filter(|l| content(l).parse::<f64>().is_ok())
        .collect();
    let by = |value: &str| {
        *labels
            .iter()
            .find(|l| content(l) == value)
            .unwrap_or_else(|| panic!("no label {value} in {labels:?}"))
    };
    assert_eq!(labels.len(), 7, "{labels:?}");
    assert!(!by("0").contains("text-anchor"));
    assert!((number(by("0"), "x") - left).abs() < 0.02);
    assert!(by("10").contains("text-anchor=\"end\""));
    assert!((number(by("10"), "x") - right).abs() < 0.02);
    for middle in ["2", "4", "5", "6", "8"] {
        assert!(by(middle).contains("text-anchor=\"middle\""), "{middle}");
        assert!(number(by(middle), "y") > bar_y + bar_h);
    }
    // Upright on the right, the same breaks are marked, high at the top.
    let svg = render(&figure, &light(&[])).svg;
    let legend = group(&svg, "legend");
    let ticks = lines_with(legend, "data-break=");
    let marked: Vec<&str> = ticks.iter().map(|l| attr(l, "data-break")).collect();
    assert_eq!(marked, ["2", "4", "6", "8"]);
    let heights: Vec<f64> = ticks.iter().map(|t| vertices(t)[0].1).collect();
    assert!(heights.windows(2).all(|w| w[1] < w[0]), "{heights:?}");
    assert_eq!(lines_with(legend, "data-extension=\"true\"").len(), 2);
}

#[test]
fn dense_breaks_keep_every_tick_and_label_every_kth_without_overlap() {
    let breaks: Vec<f64> = (0..=20).map(|k| k as f64 * 0.5).collect();
    let figure = coloured_points(
        level_scale(breaks.clone(), None, None),
        vec![Some(1.0), Some(9.0)],
    );
    for position in ["bottom", "right"] {
        let svg = render(&figure, &light(&[json!({"legend": position})])).svg;
        let legend = group(&svg, "legend");
        assert_eq!(lines_with(legend, "data-break=").len(), 21, "{position}");
        // No out-of-range rule: a plain outline, no extension marks.
        assert!(!legend.contains("data-extension"), "{position}");
        let labels: Vec<(f64, &str, f64)> = lines_with(legend, "<text ")
            .into_iter()
            .filter(|l| content(l).parse::<f64>().is_ok())
            .map(|l| {
                let along = if position == "bottom" {
                    number(l, "x")
                } else {
                    number(l, "y")
                };
                (along, content(l), number(l, "font-size"))
            })
            .collect();
        // Thinned: fewer labels than breaks, every one a break, on one stride.
        assert!(
            labels.len() > 2 && labels.len() < breaks.len(),
            "{position}: {labels:?}"
        );
        let values: Vec<f64> = labels.iter().map(|l| l.1.parse().unwrap()).collect();
        let stride = values[1] - values[0];
        assert!(stride > 0.5, "{position}: {values:?}");
        for pair in values.windows(2) {
            assert!((pair[1] - pair[0] - stride).abs() < 1e-9, "{values:?}");
        }
        for pair in labels.windows(2) {
            let ((a, ta, size), (b, tb, _)) = (pair[0], pair[1]);
            let room = if position == "bottom" {
                0.5 * (text::width(ta, size, false) + text::width(tb, size, false)) + 6.0
            } else {
                size * 1.1
            };
            assert!((a - b).abs() >= room - 0.02, "{position}: {ta} {tb}");
        }
        // Every level left without a label is named in one rendered note; its tick is drawn.
        let rendered = render(&figure, &light(&[json!({"legend": position})])).rendered_notes;
        let note = rendered
            .iter()
            .find(|n| n.starts_with("colour bar: the levels "))
            .unwrap_or_else(|| panic!("{position}: {rendered:?}"));
        for value in &breaks {
            let text = format!("{value}");
            let labelled = values.contains(value);
            let named = note
                .trim_start_matches("colour bar: the levels ")
                .split(" are not")
                .next()
                .unwrap()
                .split(", ")
                .any(|t| t == text);
            assert!(
                labelled != named,
                "{position}: {text} labelled {labelled}, named {named}"
            );
        }
    }
}

/// The saddle case of issue #360: two levels 6 pixels apart on a 120-pixel bar, which stride
/// thinning cut to one label.
#[test]
fn levels_too_close_for_their_labels_are_moved_apart_and_joined_to_their_ticks() {
    let scale = ColorScale::Continuous {
        label: "f".into(),
        unit: None,
        palette: PaletteKind::Diverging,
        limits: Some([-1.0, 1.0]),
        midpoint: Some(0.0),
        transform: Transform::Linear,
        breaks: Some(vec![-0.05, 0.05]),
        steps: Some(vec![-1.0, -0.05, 0.05, 1.0]),
        out_of_range: None,
        numbers: None,
    };
    let figure = coloured_points(scale, vec![Some(-0.5), Some(0.5)]);
    for position in ["right", "bottom"] {
        let rendered = render(&figure, &light(&[json!({"legend": position})]));
        assert!(
            !rendered
                .rendered_notes
                .iter()
                .any(|n| n.starts_with("colour bar")),
            "{position}: {:?}",
            rendered.rendered_notes
        );
        let legend = group(&rendered.svg, "legend");
        let label = |value: &str| {
            *lines_with(legend, "<text ")
                .iter()
                .find(|l| content(l) == value)
                .unwrap_or_else(|| panic!("{position}: no label {value} in {legend}"))
        };
        let along = |l: &str| {
            if position == "bottom" {
                number(l, "x")
            } else {
                number(l, "y")
            }
        };
        let (low, high) = (label("-0.05"), label("0.05"));
        let size = number(low, "font-size");
        let room = if position == "bottom" {
            0.5 * (text::width("-0.05", size, false) + text::width("0.05", size, false)) + 6.0
        } else {
            size * 1.1
        };
        assert!(
            (along(low) - along(high)).abs() >= room - 0.02,
            "{position}"
        );
        // A leader from each tick to its label: it starts at the tick and ends at the label.
        assert_eq!(
            lines_with(legend, "data-leader=").len(),
            2,
            "{position}: {legend}"
        );
        for (value, text_line) in [("-0.05", low), ("0.05", high)] {
            let leader = lines_with(legend, &format!("data-leader=\"{value}\""))[0];
            let tick = lines_with(legend, &format!("data-break=\"{value}\""))[0];
            let (from, to) = (vertices(leader)[0], vertices(leader)[1]);
            if position == "bottom" {
                assert!(
                    (from.0 - vertices(tick)[0].0).abs() < 0.02,
                    "{leader} {tick}"
                );
                assert!((to.0 - number(text_line, "x")).abs() < 0.02, "{leader}");
            } else {
                assert!(
                    (from.1 - vertices(tick)[0].1).abs() < 0.02,
                    "{leader} {tick}"
                );
                assert!(to.0 < number(text_line, "x"), "{leader}");
            }
        }
        // The labels are moved symmetrically about the midpoint they straddle.
        let ticks: Vec<f64> = lines_with(legend, "data-break=")
            .iter()
            .map(|t| {
                if position == "bottom" {
                    vertices(t)[0].0
                } else {
                    vertices(t)[0].1
                }
            })
            .collect();
        // An upright bar's text sits on a baseline a fixed share of its ascent below its place.
        let baseline = if position == "bottom" {
            0.0
        } else {
            text::ascent(size) * 0.35
        };
        let (d0, d1) = (
            along(low) - ticks[0] - baseline,
            along(high) - ticks[1] - baseline,
        );
        assert!(
            (d0 + d1).abs() < 0.03 && d0.abs() > 1.0,
            "{position}: {d0} {d1}"
        );
    }
    // Levels whose labels already fit are drawn on their ticks, with no leader.
    let spaced = coloured_points(
        level_scale(vec![2.0, 8.0], None, None),
        vec![Some(1.0), Some(9.0)],
    );
    for position in ["right", "bottom"] {
        let svg = render(&spaced, &light(&[json!({"legend": position})])).svg;
        assert!(!svg.contains("data-leader"), "{position}");
    }
}

#[test]
fn a_colour_bar_with_no_value_to_show_draws_only_its_title() {
    let plain = coloured_points(
        continuous(PaletteKind::Sequential, None, None, None),
        vec![None],
    );
    let legend = render(&plain, &light(&[])).svg;
    let legend = group(&legend, "legend");
    assert!(
        legend.contains(">value<") && !legend.contains("<rect "),
        "{legend}"
    );
    let figure = coloured_points(
        ColorScale::Continuous {
            label: "level".into(),
            unit: None,
            palette: PaletteKind::Sequential,
            limits: None,
            midpoint: None,
            transform: Transform::Linear,
            breaks: Some(vec![1.0, 2.0]),
            steps: None,
            out_of_range: Some(OutOfRange::Extend),
            numbers: None,
        },
        vec![None, None],
    );
    for position in ["bottom", "right"] {
        let svg = render(&figure, &light(&[json!({"legend": position})])).svg;
        let legend = group(&svg, "legend");
        assert!(legend.contains(">level<"), "{position}: {legend}");
        assert!(!legend.contains("<rect "), "{position}: {legend}");
        assert!(!legend.contains("data-break"), "{position}: {legend}");
        assert!(!legend.contains("data-extension"), "{position}: {legend}");
    }
}

#[test]
fn a_bottom_key_of_many_levels_wraps_onto_rows() {
    let levels: Vec<String> = (0..12).map(|i| format!("a long category {i}")).collect();
    let mut figure = Figure::new("levels", Scale::continuous("x"), Scale::continuous("y"));
    figure.tables.push(
        DataTable::new("t")
            .with(Column::finite("x", (0..12).map(|i| i as f64)))
            .with(Column::finite("y", (0..12).map(|i| i as f64)))
            .with(Column::category(
                "kind",
                levels.clone(),
                (0..12).map(Some).collect(),
            )),
    );
    let mut layer = Layer::new("obs", "obs", SeriesRole::Observed, Geom::Point);
    layer.table = Some("t".into());
    layer.mapping = Mapping::xy("x", "y");
    layer.mapping.fill = Some("kind".into());
    figure.layers.push(layer);
    figure.fill = Some(ColorScale::Discrete {
        label: "kind".into(),
        levels: levels.clone(),
    });
    let svg = render(&figure, &light(&[json!({"legend": "bottom"})])).svg;
    let legend = group(&svg, "legend");
    let swatches = lines_with(legend, "<rect ");
    assert_eq!(swatches.len(), 12, "{legend}");
    let mut rows: Vec<f64> = swatches.iter().map(|s| number(s, "y")).collect();
    rows.dedup();
    assert!(rows.len() > 1, "{rows:?}");
    // A new row starts back at the first swatch's place.
    let first_x = number(swatches[0], "x");
    let starts: Vec<f64> = swatches
        .windows(2)
        .filter(|w| number(w[1], "y") != number(w[0], "y"))
        .map(|w| number(w[1], "x"))
        .collect();
    assert_eq!(starts.len(), rows.len() - 1);
    assert!(
        starts.iter().all(|x| (x - first_x).abs() < 0.02),
        "{starts:?}"
    );
    for level in &levels {
        assert!(legend.contains(&format!(">{level}<")), "{level}");
    }
}

/// A field on the grid `xs` by `ys` whose values are `value(x, y)`.
fn field(xs: &[f64], ys: &[f64], value: impl Fn(f64, f64) -> Option<f64>) -> Figure {
    let mut figure = Figure::new("field", Scale::continuous("x"), Scale::continuous("y"));
    let (mut gx, mut gy, mut gv) = (Vec::new(), Vec::new(), Vec::new());
    for &y in ys {
        for &x in xs {
            gx.push(x);
            gy.push(y);
            gv.push(value(x, y));
        }
    }
    figure.tables.push(
        DataTable::new("g")
            .with(Column::finite("x", gx))
            .with(Column::finite("y", gy))
            .with(Column::number("value", gv)),
    );
    let mut layer = Layer::new(
        "f",
        "f",
        SeriesRole::Estimate,
        Geom::Field {
            interpolation: FieldInterpolation::BilinearV1,
            strip_height: 20.0,
        },
    );
    layer.table = Some("g".into());
    layer.mapping = Mapping::xy("x", "y");
    layer.mapping.fill = Some("value".into());
    figure.layers.push(layer);
    figure.fill = Some(ColorScale::continuous("value", PaletteKind::Sequential));
    figure
}

#[test]
fn a_field_vertex_without_a_value_breaks_every_strip_around_its_cells() {
    let xs = [0.0, 1.0, 2.0, 3.0, 4.0];
    let figure = field(&xs, &[0.0, 1.0], |x, y| {
        (!(x == 2.0 && y == 0.0)).then_some(x + y)
    });
    let svg = render(&figure, &light(&[])).svg;
    let strips = lines_with(&svg, "fill=\"url(#field-f-all-");
    assert!(
        strips.len() >= 4 && strips.len().is_multiple_of(2),
        "{strips:?}"
    );
    for pair in strips.chunks(2) {
        let (a, b) = (pair[0], pair[1]);
        let id = |l: &str| attr(l, "fill").to_string();
        assert!(id(a).ends_with("-0)"), "{a}");
        assert!(id(b).ends_with("-1)"), "{b}");
        assert_eq!(number(a, "y"), number(b, "y"));
        // Each run is one cell wide, and the two cells either side of the vertex are not drawn.
        let cell = number(a, "width");
        assert!((number(b, "width") - cell).abs() < 0.02);
        let gap = number(b, "x") - (number(a, "x") + cell);
        assert!((gap - 2.0 * cell).abs() < 0.05, "{a} | {b}");
    }
    assert!(!svg.contains("-2)\""));
}

#[test]
fn a_field_the_scale_cannot_place_or_a_facet_cuts_is_said_and_not_drawn() {
    let mut on_log = field(&[0.0, 1.0, 10.0], &[1.0, 2.0], |x, _| Some(x));
    on_log.x = Scale::continuous("x").with_transform(Transform::Log10);
    let rendered = render(&on_log, &light(&[]));
    assert!(
        rendered
            .rendered_notes
            .iter()
            .any(|n| n == "f: a grid coordinate is not on the scale: not drawn"),
        "{:?}",
        rendered.rendered_notes
    );
    assert!(!rendered.svg.contains("url(#field-"));

    let mut cut = field(&[0.0, 1.0], &[0.0, 1.0], |x, y| Some(x + y));
    let side =
        |codes: Vec<Option<u32>>| Column::category("side", vec!["a".into(), "b".into()], codes);
    let table = cut.tables.pop().unwrap();
    cut.tables
        .push(table.with(side(vec![Some(0), Some(0), Some(0), Some(1)])));
    cut.facet = Some(Facet::Wrap {
        variables: vec![FacetVariable {
            column: "side".into(),
            label: "side".into(),
            levels: vec!["a".into(), "b".into()],
        }],
        columns: 2,
        scales: FacetScales::Fixed,
        empty: EmptyPanels::Show,
    });
    let rendered = render(&cut, &light(&[]));
    assert!(
        rendered
            .rendered_notes
            .iter()
            .any(|n| n == "f: not a complete rectilinear grid in this panel: not drawn"),
        "{:?}",
        rendered.rendered_notes
    );
    assert!(!rendered.svg.contains("url(#field-"));
}

#[test]
fn a_diverging_field_bends_its_colour_at_the_palette_stops_either_side_of_the_midpoint() {
    let mut figure = field(&[0.0, 1.0], &[0.0, 1.0], |x, _| Some(-1.0 + 4.0 * x));
    figure.fill = Some(continuous(PaletteKind::Diverging, None, Some(0.0), None));
    let svg = render(&figure, &light(&[])).svg;
    let start = svg.find("<linearGradient id=\"field-f-all-0-0\"").unwrap();
    let gradient = &svg[start..start + svg[start..].find("</linearGradient>").unwrap()];
    let stops: Vec<(&str, &str)> = lines_with(gradient, "<stop ")
        .into_iter()
        .map(|l| (attr(l, "offset"), attr(l, "stop-color")))
        .collect();
    // From -1 to 3 along the strip: the palette's five stops at -1, -0.5, 0, 1.5 and 3.
    assert_eq!(
        stops,
        [
            ("0", "#B2182B"),
            ("0.125", "#EF8A62"),
            ("0.25", "#F7F7F7"),
            ("0.625", "#67A9CF"),
            ("1", "#2166AC"),
        ]
    );
}

#[test]
fn a_one_colour_palette_colours_every_value_and_its_bar_alike() {
    let figure = field(&[0.0, 1.0, 2.0], &[0.0, 1.0], |x, y| Some(x * y));
    let svg = render(
        &figure,
        &light(&[json!({"palette": {"sequential": ["#336699"]}})]),
    )
    .svg;
    let stops = lines_with(&svg, "<stop ");
    assert!(!stops.is_empty());
    assert!(
        stops.iter().all(|s| attr(s, "stop-color") == "#336699"),
        "{stops:?}"
    );
    let bar = lines_with(group(&svg, "legend"), "<rect ");
    assert!(!bar.is_empty());
    assert!(bar.iter().all(|r| attr(r, "fill") == "#336699"));
}

/// Rectangle tiles coloured by `value` on `fill`, one per value.
fn tiles(fill: ColorScale, values: &[f64]) -> Figure {
    let n = values.len();
    let mut figure = Figure::new("tiles", Scale::continuous("x"), Scale::continuous("y"));
    figure.tables.push(
        DataTable::new("t")
            .with(Column::finite("x0", (0..n).map(|i| i as f64)))
            .with(Column::finite("x1", (0..n).map(|i| i as f64 + 1.0)))
            .with(Column::finite("y0", vec![0.0; n]))
            .with(Column::finite("y1", vec![1.0; n]))
            .with(Column::finite("value", values.iter().copied())),
    );
    let mut layer = Layer::new("tiles", "tiles", SeriesRole::Estimate, Geom::Rect);
    layer.table = Some("t".into());
    layer.mapping = Mapping {
        xmin: Some("x0".into()),
        xmax: Some("x1".into()),
        ymin: Some("y0".into()),
        ymax: Some("y1".into()),
        fill: Some("value".into()),
        ..Mapping::default()
    };
    figure.layers.push(layer);
    figure.fill = Some(fill);
    figure
}

#[test]
fn one_value_takes_the_middle_colour_and_a_clipped_tile_is_not_drawn() {
    let constant = tiles(
        ColorScale::continuous("value", PaletteKind::Sequential),
        &[7.0, 7.0],
    );
    let svg = render(&constant, &light(&[])).svg;
    let drawn = lines_with(group(&svg, "layer-tiles-all"), "data-row=");
    assert_eq!(drawn.len(), 2);
    // The light sequential palette's middle stop.
    assert!(
        drawn.iter().all(|t| attr(t, "fill") == "#4292C6"),
        "{drawn:?}"
    );

    let clipped = tiles(
        continuous(
            PaletteKind::Sequential,
            Some([0.0, 5.0]),
            None,
            Some(OutOfRange::Clip),
        ),
        &[1.0, 9.0, 3.0],
    );
    let svg = render(&clipped, &light(&[])).svg;
    let drawn: Vec<&str> = lines_with(group(&svg, "layer-tiles-all"), "data-row=")
        .into_iter()
        .map(|t| attr(t, "data-row"))
        .collect();
    assert_eq!(drawn, ["0", "2"]);
}

/// Regions: group `a` a triangle valued 1, `b` a triangle valued `b`, `c` two points valued 1.
fn regions(b: Option<f64>, tiled: bool, fill: ColorScale) -> Figure {
    let mut figure = Figure::new("regions", Scale::continuous("x"), Scale::continuous("y"));
    let group = |g: &str| Some(g.to_string());
    figure.tables.push(
        DataTable::new("r")
            .with(Column::finite(
                "x",
                [0.0, 1.0, 0.0, 2.0, 3.0, 2.0, 4.0, 5.0],
            ))
            .with(Column::finite(
                "y",
                [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            ))
            .with(Column::text(
                "piece",
                ColumnRole::Value,
                vec![
                    group("a"),
                    group("a"),
                    group("a"),
                    group("b"),
                    group("b"),
                    group("b"),
                    group("c"),
                    group("c"),
                ],
            ))
            .with(Column::number(
                "value",
                vec![
                    Some(1.0),
                    Some(1.0),
                    Some(1.0),
                    b,
                    b,
                    b,
                    Some(1.0),
                    Some(1.0),
                ],
            )),
    );
    let mut layer = Layer::new("reg", "reg", SeriesRole::Estimate, Geom::Polygon);
    layer.table = Some("r".into());
    layer.mapping = Mapping::xy("x", "y");
    layer.mapping.group = Some("piece".into());
    layer.mapping.fill = Some("value".into());
    layer.tiled = tiled;
    figure.layers.push(layer);
    figure.fill = Some(fill);
    figure
}

#[test]
fn a_region_without_a_colour_or_three_vertices_is_not_drawn() {
    let plain = continuous(PaletteKind::Sequential, Some([0.0, 2.0]), None, None);
    // Tiled: `b` has no value and so no colour, `c` is no polygon; only `a` is drawn.
    let svg = render(&regions(None, true, plain), &light(&[])).svg;
    let paths = lines_with(group(&svg, "layer-reg-all"), "<path ");
    assert_eq!(paths.len(), 1, "{paths:?}");
    assert_eq!(attr(paths[0], "data-pieces"), "1");
    assert_eq!(vertices(paths[0]).len(), 3);
    // 1 is the middle of the limits: the light sequential palette's middle stop.
    assert_eq!(attr(paths[0], "fill"), "#4292C6");

    // Not tiled, under `clip`: `b` is outside the limits, `c` is no polygon.
    let clip = continuous(
        PaletteKind::Sequential,
        Some([0.0, 2.0]),
        None,
        Some(OutOfRange::Clip),
    );
    let svg = render(&regions(Some(5.0), false, clip), &light(&[])).svg;
    let paths = lines_with(group(&svg, "layer-reg-all"), "<path ");
    assert_eq!(paths.len(), 1, "{paths:?}");
    assert_eq!(vertices(paths[0]).len(), 3);
}

/// The rule of issue #360: a stroke coloured on a continuous scale keeps an ink edge whatever
/// its value, a run of one point included; on a discrete scale the qualitative palette's colours
/// need none.
#[test]
fn a_stroke_coloured_by_a_continuous_value_keeps_an_ink_edge_even_as_a_single_point() {
    let lines = |fill: ColorScale, group: Vec<Option<String>>| {
        let n = group.len();
        let mut figure = Figure::new("lines", Scale::continuous("x"), Scale::continuous("y"));
        figure.tables.push(
            DataTable::new("t")
                .with(Column::finite("x", (0..n).map(|i| i as f64)))
                .with(Column::finite("y", (0..n).map(|i| (i % 2) as f64)))
                .with(Column::text("g", ColumnRole::Value, group.clone()))
                .with(Column::finite(
                    "value",
                    group
                        .iter()
                        .map(|g| if g.as_deref() == Some("a") { 0.0 } else { 1.0 }),
                )),
        );
        let mut layer = Layer::new("l", "l", SeriesRole::Predicted, Geom::Line);
        layer.table = Some("t".into());
        layer.mapping = Mapping::xy("x", "y");
        layer.mapping.group = Some("g".into());
        layer.mapping.fill = Some(if matches!(fill, ColorScale::Discrete { .. }) {
            "g".into()
        } else {
            "value".into()
        });
        figure.layers.push(layer);
        figure.fill = Some(fill);
        render(&figure, &light(&[])).svg
    };
    let groups = vec![
        Some("a".into()),
        Some("a".into()),
        Some("a".into()),
        Some("b".into()),
    ];
    let svg = lines(
        continuous(PaletteKind::Sequential, None, None, None),
        groups.clone(),
    );
    let layer = group(&svg, "layer-l-all");
    // The three-point group: its casing beneath its stroke, in the axis ink.
    let casings = lines_with(layer, "data-casing=\"true\"");
    assert_eq!(casings.len(), 1, "{layer}");
    assert!(casings[0].contains(&Theme::light().colors.axis));
    let casing_at = layer.find("data-casing").unwrap();
    let low = Theme::light().palette.sequential[0].clone();
    let stroke_at = layer
        .find(&format!("stroke=\"{low}\""))
        .expect("the pale stroke");
    assert!(casing_at < stroke_at, "the casing is drawn first");
    // The one-point group: a dot with an ink ring over it.
    let rings: Vec<&str> = lines_with(layer, "<path ")
        .into_iter()
        .filter(|l| l.contains(&format!("stroke=\"{}\"", Theme::light().colors.axis)))
        .filter(|l| !l.contains("data-casing"))
        .collect();
    assert_eq!(rings.len(), 1, "{layer}");
    // On a discrete scale neither is drawn.
    let discrete = ColorScale::Discrete {
        label: "g".into(),
        levels: vec!["a".into(), "b".into()],
    };
    let svg = lines(discrete, groups);
    let layer = group(&svg, "layer-l-all");
    assert!(!layer.contains("data-casing"), "{layer}");
}
