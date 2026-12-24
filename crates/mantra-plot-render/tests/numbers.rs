//! Number formats (issue #471): a theme's, one scale's own, and where each reaches.

use mantra_plot_render::{render_html, render_svg, RenderSettings};
use mantra_plot_spec::theme::{resolve, ResolvedTheme};
use mantra_plot_spec::*;
use serde_json::{json, Value};

fn light(patch: Value) -> ResolvedTheme {
    resolve(&Theme::light(), &[patch]).unwrap()
}

/// The texts of a figure's SVG, in drawing order.
fn texts(figure: &Figure, theme: &ResolvedTheme) -> Vec<String> {
    render_svg(figure, theme, &RenderSettings::default())
        .unwrap()
        .svg
        .lines()
        .filter(|l| l.contains("<text"))
        .map(|l| {
            let start = l.find('>').unwrap() + 1;
            l[start..l.rfind("</text>").unwrap()].to_string()
        })
        .collect()
}

/// Points over [0, 10] by [0, 40000], coloured by a value from 0 to 1 on a scale with `breaks`.
fn points(breaks: Option<Vec<f64>>) -> Figure {
    let mut figure = Figure::new("points", Scale::continuous("x"), Scale::continuous("y"));
    figure.tables.push(
        DataTable::new("t")
            .with(Column::finite("x", [0.0, 5.0, 10.0]))
            .with(Column::finite("y", [0.0, 20000.0, 40000.0]))
            .with(Column::finite("value", [0.0, 0.25, 1.0])),
    );
    let mut layer = Layer::new("obs", "obs", SeriesRole::Observed, Geom::Point);
    layer.table = Some("t".into());
    layer.mapping = Mapping::xy("x", "y");
    layer.mapping.fill = Some("value".into());
    figure.layers.push(layer);
    let mut fill = ColorScale::continuous("value", PaletteKind::Sequential);
    if let ColorScale::Continuous { breaks: b, .. } = &mut fill {
        *b = breaks;
    }
    figure.fill = Some(fill);
    figure
}

fn has(texts: &[String], wanted: &[&str]) {
    for w in wanted {
        assert!(texts.iter().any(|t| t == w), "no `{w}` in {texts:?}");
    }
}

#[test]
fn a_theme_s_format_reaches_the_ticks_and_both_colour_bars() {
    let format = json!({"numbers": {"digits": {"rule": "fixed", "count": 1}, "thousands": ","}});
    let plain = points(None);
    has(
        &texts(&plain, &light(json!({}))),
        &["0", "10", "40000", "1"],
    );
    let drawn = texts(&plain, &light(format.clone()));
    // The axes' ticks, and the colour bar's limits.
    has(&drawn, &["0.0", "10.0", "40,000.0", "1.0"]);
    assert!(!drawn.iter().any(|t| t == "40000" || t == "0"), "{drawn:?}");
    // The bar under the panels, and a bar with levels: 0.28 beside 0.3 needs the second digit,
    // which the bar's limits take too.
    for legend in ["right", "bottom"] {
        let mut patch = format.clone();
        patch["legend"] = json!(legend);
        has(&texts(&plain, &light(patch.clone())), &["1.0"]);
        let levels = points(Some(vec![0.28, 0.3, 0.75]));
        has(
            &texts(&levels, &light(patch)),
            &["0.28", "0.30", "0.75", "1.00", "10.0"],
        );
    }
}

#[test]
fn a_scale_s_own_format_stands_in_place_of_the_theme_s() {
    let mut figure = points(None);
    let own = NumberFormat {
        digits: Some(Digits {
            rule: DigitRule::Fixed,
            count: 3,
        }),
        ..NumberFormat::default()
    };
    if let Scale::Continuous { numbers, .. } = &mut figure.x {
        *numbers = Some(own.clone());
    }
    let theme = light(json!({"numbers": {"thousands": ",", "trailing_zeros": true}}));
    let drawn = texts(&figure, &theme);
    has(&drawn, &["10.000", "40,000", "1"]);
    if let Some(ColorScale::Continuous { numbers, .. }) = &mut figure.fill {
        *numbers = Some(own.clone());
    }
    has(&texts(&figure, &theme), &["1.000", "40,000"]);
    // A scale's format is checked, and named where it is.
    if let Scale::Continuous { numbers, .. } = &mut figure.y {
        *numbers = Some(NumberFormat {
            thousands: ", ".into(),
            ..NumberFormat::default()
        });
    }
    let problems: Vec<String> = figure
        .problems(&[])
        .iter()
        .map(ToString::to_string)
        .collect();
    assert_eq!(
        problems,
        ["y.numbers: thousands: `, ` is more than one character"]
    );
}

/// A surface over [0, 2] by [0, 2].
fn scene() -> Figure {
    let mut figure = Figure::new(
        "a titled scene",
        Scale::continuous("x"),
        Scale::continuous("y"),
    );
    figure.z = Some(Scale::continuous("height"));
    figure.scene = Some(Scene3d::default());
    let grid: Vec<(f64, f64)> = (0..3)
        .flat_map(|j| (0..3).map(move |i| (i as f64, j as f64)))
        .collect();
    figure.tables.push(
        DataTable::new("t")
            .with(Column::finite("x", grid.iter().map(|p| p.0)))
            .with(Column::finite("y", grid.iter().map(|p| p.1)))
            .with(Column::finite(
                "z",
                grid.iter().map(|p| 1000.0 * (p.0 + p.1)),
            )),
    );
    let mut layer = Layer::new("s", "s", SeriesRole::Other, Geom::Surface);
    layer.table = Some("t".into());
    layer.mapping = Mapping {
        z: Some("z".into()),
        ..Mapping::xy("x", "y")
    };
    figure.layers.push(layer);
    figure
}

#[test]
fn a_scene_s_axes_and_its_page_take_the_format_and_a_hidden_title_leaves_the_page() {
    let figure = scene();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    has(&texts(&figure, &light(json!({}))), &["4000"]);
    let format = json!({"numbers": {"thousands": " "}});
    has(&texts(&figure, &light(format.clone())), &["4 000"]);
    let page = |patch: Value| {
        render_html(&figure, &light(patch), &RenderSettings::default())
            .unwrap()
            .html
    };
    // The viewer's own ticks, beside the poster's.
    assert!(page(format).contains("\"4 000\"]"));
    let heading = "<h1>a titled scene</h1>";
    let (full, hidden) = (page(json!({})), page(json!({"titles": {"figure": false}})));
    assert!(full.contains(heading));
    assert!(!hidden.contains("<h1>"));
    // The document and the viewer's description still name it.
    assert!(hidden.contains("<title>a titled scene</title>"));
    assert!(hidden.contains("aria-label=\"a titled scene: the arrow keys"));
}
