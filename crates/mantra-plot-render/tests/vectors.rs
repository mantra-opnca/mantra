//! Vector layers (issue #363): one arrow construction places every arrow. A tangent is carried
//! through each axis by the transform's derivative at its base, a displacement by its two ends,
//! and the two differ on a log axis; a reversed axis, an unequal aspect, each anchor, a headless
//! axis, the ink casing over a value scale and a dashed unqualified shaft are read off the SVG's
//! own coordinates; and what the panel did with each row (drawn, cut, outside, too short, exactly
//! zero, not placed) is kept apart, by row id.

use mantra_plot_render::{render_png, render_svg, RenderSettings, Rendered};
use mantra_plot_spec::theme::{resolve, ResolvedTheme};
use mantra_plot_spec::*;

fn light() -> ResolvedTheme {
    resolve(&Theme::light(), &[]).unwrap()
}

fn render(figure: &Figure) -> Rendered {
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    render_svg(figure, &light(), &RenderSettings::default()).unwrap()
}

fn attr<'a>(line: &'a str, name: &str) -> &'a str {
    let key = format!(" {name}=\"");
    let start = line
        .find(&key)
        .unwrap_or_else(|| panic!("no {name} in {line}"))
        + key.len();
    &line[start..start + line[start..].find('"').unwrap()]
}

/// The first panel's clip rectangle: (x, y, width, height).
fn panel(svg: &str) -> (f64, f64, f64, f64) {
    let line = svg
        .lines()
        .find(|l| l.contains("<clipPath id=\"clip-0\">"))
        .unwrap();
    let rect = &line[line.find("<rect").unwrap()..];
    let n = |name| attr(rect, name).parse::<f64>().unwrap();
    (n("x"), n("y"), n("width"), n("height"))
}

/// The vertices of a path's `d`.
fn vertices(line: &str) -> Vec<(f64, f64)> {
    let numbers: Vec<f64> = attr(line, "d")
        .split(|c: char| c.is_whitespace() || c == 'M' || c == 'L' || c == 'Z')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect();
    numbers.chunks(2).map(|p| (p[0], p[1])).collect()
}

/// The lines of the arrow drawn for the row with id `id`.
fn arrow<'a>(svg: &'a str, id: &str) -> Vec<&'a str> {
    let key = format!("data-id=\"{id}\"");
    let start = svg
        .find(&key)
        .unwrap_or_else(|| panic!("no arrow {id} in {svg}"));
    let body = &svg[start..start + svg[start..].find("</g>").unwrap()];
    body.lines().skip(1).collect()
}

fn part<'a>(lines: &[&'a str], name: &str) -> Option<&'a str> {
    let key = format!("data-part=\"{name}\"");
    lines.iter().copied().find(|l| l.contains(&key))
}

/// The arrow's tail and tip: the shaft's start (the head's base centre without a shaft) and the
/// head's apex (the shaft's end without a head).
fn tail_and_tip(svg: &str, id: &str) -> ((f64, f64), (f64, f64)) {
    let lines = arrow(svg, id);
    let shaft = part(&lines, "shaft").map(vertices);
    let head = part(&lines, "head").map(vertices);
    let tail = match (&shaft, &head) {
        (Some(s), _) => s[0],
        (None, Some(h)) => (0.5 * (h[1].0 + h[2].0), 0.5 * (h[1].1 + h[2].1)),
        (None, None) => panic!("an arrow with neither part"),
    };
    let tip = match (&head, &shaft) {
        (Some(h), _) => h[0],
        (None, Some(s)) => s[1],
        (None, None) => unreachable!(),
    };
    (tail, tip)
}

fn within(found: (f64, f64), expected: (f64, f64), tolerance: f64) {
    assert!(
        (found.0 - expected.0).abs() <= tolerance && (found.1 - expected.1).abs() <= tolerance,
        "{found:?} vs {expected:?}"
    );
}

/// A point the scene wrote, to its two decimals.
fn close(found: (f64, f64), expected: (f64, f64)) {
    within(found, expected, 0.0051);
}

/// The difference of two points the scene wrote: each end is rounded.
fn close_span(found: (f64, f64), expected: (f64, f64)) {
    within(found, expected, 0.0101);
}

fn semantics(kind: VectorKind, length: VectorLength) -> VectorSemantics {
    VectorSemantics {
        kind,
        sense: Sense::Signed,
        quantity: "a supplied direction".into(),
        objective: None,
        chart: "natural".into(),
        axes: vec!["a".into(), "b".into()],
        omitted_axes: Vec::new(),
        reference_scales: None,
        metric: None,
        restriction: Restriction::FullChart,
        representation: Representation::Tangent,
        sampled_field: false,
        approximate: None,
        magnitude: None,
        qualification: Qualification::Qualified,
        display: VectorDisplay {
            length,
            anchor: VectorAnchor::Tail,
            head: VectorHead::Arrow,
            head_px: 6.0,
            geometry: ArrowGeometry::ArrowV1,
        },
    }
}

struct Row {
    id: &'static str,
    at: (f64, f64),
    /// Components of a tangent, the end of a displacement.
    to: (Option<f64>, Option<f64>),
}

fn row(id: &'static str, at: (f64, f64), to: (f64, f64)) -> Row {
    Row {
        id,
        at,
        to: (Some(to.0), Some(to.1)),
    }
}

fn limits(label: &str, transform: Transform, limits: [f64; 2]) -> Scale {
    Scale::Continuous {
        label: label.into(),
        unit: None,
        transform,
        limits: Some(limits),
        breaks: None,
        reverse: false,
        numbers: None,
    }
}

fn figure(x: Scale, y: Scale, vector: VectorSemantics, rows: &[Row]) -> Figure {
    let displacement = vector.kind == VectorKind::Displacement;
    let (first, second) = if displacement {
        ("xend", "yend")
    } else {
        ("u", "v")
    };
    let mut figure = Figure::new("vectors", x, y);
    figure.tables.push(
        DataTable::new("arrows")
            .with(Column::finite("x", rows.iter().map(|r| r.at.0)))
            .with(Column::finite("y", rows.iter().map(|r| r.at.1)))
            .with(Column::number(first, rows.iter().map(|r| r.to.0).collect()))
            .with(Column::number(
                second,
                rows.iter().map(|r| r.to.1).collect(),
            ))
            .with(Column::text(
                "id",
                ColumnRole::SourceRow,
                rows.iter().map(|r| Some(r.id.to_string())).collect(),
            )),
    );
    let mut layer = Layer::new("v", "directions", SeriesRole::Estimate, Geom::Vector);
    layer.table = Some("arrows".into());
    layer.mapping = Mapping {
        id: Some("id".into()),
        ..Mapping::xy("x", "y")
    };
    if displacement {
        layer.mapping.xend = Some("xend".into());
        layer.mapping.yend = Some("yend".into());
    } else {
        layer.mapping.u = Some("u".into());
        layer.mapping.v = Some("v".into());
    }
    layer.vector = Some(vector);
    figure.layers.push(layer);
    figure
}

fn outcomes(rendered: &Rendered) -> Vec<(&str, GlyphDisplay)> {
    rendered
        .glyphs
        .iter()
        .map(|g| (g.id.as_deref().unwrap(), g.outcome))
        .collect()
}

#[test]
fn a_signed_arrow_runs_from_its_base_to_its_base_plus_its_components() {
    let f = figure(
        limits("a", Transform::Linear, [0.0, 10.0]),
        limits("b", Transform::Linear, [0.0, 10.0]),
        semantics(
            VectorKind::PointTangent,
            VectorLength::SignedRaw { scale: 1.0 },
        ),
        &[
            row("right", (2.0, 3.0), (4.0, 0.0)),
            row("down", (5.0, 8.0), (0.0, -3.0)),
            row("diagonal", (6.0, 2.0), (-2.0, 4.0)),
            // The same direction at a quarter of the length: lengths compare.
            row("short", (8.0, 6.0), (-0.5, 1.0)),
        ],
    );
    let rendered = render(&f);
    let (x, y, w, h) = panel(&rendered.svg);
    let at = |a: f64, b: f64| (x + a / 10.0 * w, y + (1.0 - b / 10.0) * h);
    for (id, tail, tip) in [
        ("right", at(2.0, 3.0), at(6.0, 3.0)),
        ("down", at(5.0, 8.0), at(5.0, 5.0)),
        ("diagonal", at(6.0, 2.0), at(4.0, 6.0)),
        ("short", at(8.0, 6.0), at(7.5, 7.0)),
    ] {
        let (found_tail, found_tip) = tail_and_tip(&rendered.svg, id);
        close(found_tail, tail);
        close(found_tip, tip);
    }
    assert!(outcomes(&rendered)
        .iter()
        .all(|(_, o)| *o == GlyphDisplay::Drawn));
    assert!(
        rendered.rendered_notes.is_empty(),
        "{:?}",
        rendered.rendered_notes
    );
    // The head: an isosceles triangle 6 px long and 4.2 px wide, its apex the tip.
    let lines = arrow(&rendered.svg, "right");
    let head = vertices(part(&lines, "head").unwrap());
    let tip = at(6.0, 3.0);
    close(head[1], (tip.0 - 6.0, tip.1 + 2.1));
    close(head[2], (tip.0 - 6.0, tip.1 - 2.1));
    let shaft = vertices(part(&lines, "shaft").unwrap());
    close(shaft[1], (tip.0 - 6.0, tip.1));
    // The legend says how the length is read, and nothing is cased or dashed here.
    assert!(rendered.svg.contains("directions (1 x components)"));
    assert!(!rendered.svg.contains("data-casing"));
    assert!(!part(&lines, "shaft").unwrap().contains("stroke-dasharray"));
    // The PNG is the same scene.
    let (png, again) = render_png(&f, &light(), &RenderSettings::default()).unwrap();
    assert_eq!(again.svg, rendered.svg);
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
}

#[test]
fn a_tangent_crosses_a_log_axis_by_the_derivative_and_a_displacement_by_its_ends() {
    let x = || limits("a", Transform::Log10, [1.0, 100.0]);
    let y = || limits("b", Transform::Linear, [0.0, 10.0]);
    // At a = 10 the tangent 10 d/da is 1/ln(10) = 0.4343 decades; the step from 10 to 20 is
    // log10(2) = 0.3010 decades.
    let tangent = render(&figure(
        x(),
        y(),
        semantics(
            VectorKind::PointTangent,
            VectorLength::SignedRaw { scale: 1.0 },
        ),
        &[row("t", (10.0, 5.0), (10.0, 0.0))],
    ));
    let (px, py, w, h) = panel(&tangent.svg);
    let decade = w / 2.0;
    let base = (px + decade, py + 0.5 * h);
    let (tail, tip) = tail_and_tip(&tangent.svg, "t");
    close(tail, base);
    close(tip, (base.0 + decade / std::f64::consts::LN_10, base.1));
    let mut step = semantics(
        VectorKind::Displacement,
        VectorLength::SignedRaw { scale: 1.0 },
    );
    step.sense = Sense::Signed;
    let displacement = render(&figure(
        x(),
        y(),
        step,
        &[row("t", (10.0, 5.0), (20.0, 5.0))],
    ));
    let (tail, end) = tail_and_tip(&displacement.svg, "t");
    close(tail, base);
    close(end, (base.0 + decade * std::f64::consts::LOG10_2, base.1));
    assert!(tip.0 - end.0 > 0.13 * decade);
    // A square-root axis: d sqrt(a)/da at 4 is 1/4.
    let root = render(&figure(
        limits("a", Transform::Sqrt, [0.0, 16.0]),
        y(),
        semantics(
            VectorKind::PointTangent,
            VectorLength::SignedRaw { scale: 1.0 },
        ),
        &[row("t", (4.0, 5.0), (4.0, 0.0))],
    ));
    let (px, _, w, _) = panel(&root.svg);
    let (tail, tip) = tail_and_tip(&root.svg, "t");
    close((tail.0, 0.0), (px + 0.5 * w, 0.0));
    close((tip.0, 0.0), (px + 0.75 * w, 0.0));
}

#[test]
fn a_reversed_axis_turns_the_arrow_with_it() {
    let f = figure(
        limits("a", Transform::Linear, [0.0, 10.0]).with_reverse(true),
        limits("b", Transform::Linear, [0.0, 10.0]).with_reverse(true),
        semantics(
            VectorKind::PointTangent,
            VectorLength::SignedRaw { scale: 1.0 },
        ),
        &[row("t", (2.0, 3.0), (4.0, 2.0))],
    );
    let rendered = render(&f);
    let (x, y, w, h) = panel(&rendered.svg);
    // Reversed: a runs right to left and b down the page.
    let at = |a: f64, b: f64| (x + (1.0 - a / 10.0) * w, y + b / 10.0 * h);
    let (tail, tip) = tail_and_tip(&rendered.svg, "t");
    close(tail, at(2.0, 3.0));
    close(tip, at(6.0, 5.0));
    assert!(tip.0 < tail.0 && tip.1 > tail.1);
}

#[test]
fn a_direction_only_arrow_keeps_the_direction_the_axes_show_at_one_length() {
    // The panel is wider than tall and the ranges differ: (1, 1) is not at 45 degrees.
    let rows = [
        row("unit", (2.0, 20.0), (1.0, 1.0)),
        row("large", (5.0, 50.0), (1000.0, 1000.0)),
        row("steep", (7.0, 30.0), (0.0, -0.001)),
    ];
    for length in [
        VectorLength::DirectionOnly { length_px: 25.0 },
        VectorLength::FixedLength { length_px: 25.0 },
    ] {
        let words = match length {
            VectorLength::DirectionOnly { .. } => "directions (direction only)",
            _ => "directions (fixed length)",
        };
        let f = figure(
            limits("a", Transform::Linear, [0.0, 10.0]),
            limits("b", Transform::Linear, [0.0, 100.0]),
            semantics(VectorKind::PointTangent, length),
            &rows,
        );
        let rendered = render(&f);
        let (_, _, w, h) = panel(&rendered.svg);
        // One unit of a is w/10 px to the right; one of b is h/100 px up.
        let direction = (w / 10.0, -h / 100.0);
        let norm = (direction.0 * direction.0 + direction.1 * direction.1).sqrt();
        for id in ["unit", "large"] {
            let (tail, tip) = tail_and_tip(&rendered.svg, id);
            close_span(
                (tip.0 - tail.0, tip.1 - tail.1),
                (25.0 * direction.0 / norm, 25.0 * direction.1 / norm),
            );
        }
        let (tail, tip) = tail_and_tip(&rendered.svg, "steep");
        close_span((tip.0 - tail.0, tip.1 - tail.1), (0.0, 25.0));
        assert!(rendered.svg.contains(words), "{words}");
    }
}

#[test]
fn an_eigenaxis_is_a_headless_line_centred_on_its_base_and_anchors_move_the_arrow() {
    let mut axis = semantics(
        VectorKind::Eigenaxis,
        VectorLength::FixedLength { length_px: 40.0 },
    );
    axis.sense = Sense::Unsigned;
    axis.display.head = VectorHead::Headless;
    axis.display.anchor = VectorAnchor::Middle;
    let x = || limits("a", Transform::Linear, [0.0, 10.0]);
    let rendered = render(&figure(x(), x(), axis, &[row("e", (5.0, 5.0), (1.0, 0.0))]));
    let (px, py, w, h) = panel(&rendered.svg);
    let base = (px + 0.5 * w, py + 0.5 * h);
    let lines = arrow(&rendered.svg, "e");
    assert!(part(&lines, "head").is_none());
    let shaft = vertices(part(&lines, "shaft").unwrap());
    close(shaft[0], (base.0 - 20.0, base.1));
    close(shaft[1], (base.0 + 20.0, base.1));
    // The legend's swatch has no head either: one path before the entry's text.
    let mut tip = semantics(
        VectorKind::PointTangent,
        VectorLength::FixedLength { length_px: 40.0 },
    );
    tip.display.anchor = VectorAnchor::Tip;
    let rendered = render(&figure(x(), x(), tip, &[row("e", (5.0, 5.0), (1.0, 0.0))]));
    let (tail, end) = tail_and_tip(&rendered.svg, "e");
    close(end, base);
    close(tail, (base.0 - 40.0, base.1));
}

#[test]
fn what_the_panel_did_with_each_row_is_kept_apart_by_id() {
    let mut rows = vec![
        row("inside", (5.0, 5.0), (1.0, 1.0)),
        row("cut", (9.0, 5.0), (3.0, 0.0)),
        row("beyond", (20.0, 5.0), (1.0, 0.0)),
        row("zero", (3.0, 3.0), (0.0, 0.0)),
        row("tiny", (4.0, 4.0), (1e-9, 0.0)),
    ];
    rows.push(Row {
        id: "no_component",
        at: (6.0, 6.0),
        to: (None, Some(1.0)),
    });
    let f = figure(
        limits("a", Transform::Linear, [0.0, 10.0]),
        limits("b", Transform::Linear, [0.0, 10.0]),
        semantics(
            VectorKind::PointTangent,
            VectorLength::SignedRaw { scale: 1.0 },
        ),
        &rows,
    );
    let rendered = render(&f);
    assert_eq!(
        outcomes(&rendered),
        [
            ("inside", GlyphDisplay::Drawn),
            ("cut", GlyphDisplay::Clipped),
            ("beyond", GlyphDisplay::OutsideView),
            ("zero", GlyphDisplay::ZeroVector),
            ("tiny", GlyphDisplay::ZeroPixels),
            ("no_component", GlyphDisplay::NotPlaced),
        ]
    );
    assert_eq!(
        rendered.rendered_notes,
        [
            "directions: 1 of 6 vectors cut by the panel's edge",
            "directions: 1 of 6 vectors outside the panel",
            "directions: 1 of 6 vectors too short to draw",
            "directions: 1 of 6 vectors exactly zero, with no direction to draw",
            "directions: 1 of 6 vectors not placed by the scales",
        ]
    );
    // Only what shows is drawn, each with its row, id and outcome.
    assert_eq!(rendered.svg.matches("class=\"vector\"").count(), 2);
    assert!(rendered
        .svg
        .contains("data-row=\"1\" data-id=\"cut\" data-outcome=\"clipped\""));
    assert!(rendered
        .svg
        .contains("data-row=\"0\" data-id=\"inside\" data-outcome=\"drawn\""));
    for g in &rendered.glyphs {
        assert_eq!((g.layer.as_str(), g.panel.as_deref()), ("v", None));
    }
    // A base a log axis cannot place, and a derivative it has none of, are not placed.
    let f = figure(
        limits("a", Transform::Log10, [1.0, 100.0]),
        limits("b", Transform::Sqrt, [0.0, 10.0]),
        semantics(
            VectorKind::PointTangent,
            VectorLength::SignedRaw { scale: 1.0 },
        ),
        &[
            row("off_log", (-1.0, 5.0), (1.0, 0.0)),
            row("at_root_zero", (10.0, 0.0), (0.0, 1.0)),
        ],
    );
    let rendered = render(&f);
    assert_eq!(
        outcomes(&rendered),
        [
            ("off_log", GlyphDisplay::NotPlaced),
            ("at_root_zero", GlyphDisplay::NotPlaced),
        ]
    );
}

#[test]
fn without_declared_limits_a_signed_tangent_is_inside_the_panel_from_either_anchor() {
    for anchor in [VectorAnchor::Tail, VectorAnchor::Middle, VectorAnchor::Tip] {
        let mut declared = semantics(
            VectorKind::PointTangent,
            VectorLength::SignedRaw { scale: 2.0 },
        );
        declared.display.anchor = anchor;
        let f = figure(
            Scale::continuous("a").with_transform(Transform::Log10),
            Scale::continuous("b"),
            declared,
            &[
                row("p", (1.0, 1.0), (-0.4, 3.0)),
                row("q", (2.0, 2.0), (5.0, -3.0)),
            ],
        );
        let rendered = render(&f);
        assert_eq!(
            outcomes(&rendered),
            [("p", GlyphDisplay::Drawn), ("q", GlyphDisplay::Drawn)],
            "{anchor:?}"
        );
    }
}

#[test]
fn an_arrow_over_a_value_scale_is_cased_in_ink_and_an_unqualified_one_is_dashed() {
    let mut declared = semantics(
        VectorKind::PointTangent,
        VectorLength::FixedLength { length_px: 30.0 },
    );
    declared.qualification = Qualification::Unqualified {
        reason: "the point's profile did not converge".into(),
    };
    let mut f = figure(
        limits("a", Transform::Linear, [0.0, 10.0]),
        limits("b", Transform::Linear, [0.0, 10.0]),
        declared,
        &[
            row("p", (2.0, 2.0), (1.0, 1.0)),
            row("q", (6.0, 6.0), (1.0, 0.0)),
        ],
    );
    f.tables[0].columns.push(Column::finite("size", [1.0, 3.0]));
    f.layers[0].mapping.fill = Some("size".into());
    f.fill = Some(ColorScale::continuous("size", PaletteKind::Sequential));
    let rendered = render(&f);
    let theme = Theme::light();
    for id in ["p", "q"] {
        let lines = arrow(&rendered.svg, id);
        let casing = lines.iter().find(|l| l.contains("data-casing")).unwrap();
        assert_eq!(attr(casing, "stroke"), theme.colors.axis);
        let shaft = part(&lines, "shaft").unwrap();
        assert!(shaft.contains("stroke-dasharray"), "{shaft}");
        let head = part(&lines, "head").unwrap();
        // The head is filled in the row's colour and edged in ink.
        assert_eq!(attr(head, "fill"), attr(shaft, "stroke"));
        assert_eq!(attr(head, "stroke"), theme.colors.axis);
    }
    let colour = |id| attr(part(&arrow(&rendered.svg, id), "shaft").unwrap(), "stroke").to_string();
    assert_ne!(colour("p"), colour("q"));
}

#[test]
fn each_panel_of_a_facet_records_its_own_rows() {
    let mut f = figure(
        limits("a", Transform::Linear, [0.0, 10.0]),
        limits("b", Transform::Linear, [0.0, 10.0]),
        semantics(
            VectorKind::PointTangent,
            VectorLength::SignedRaw { scale: 1.0 },
        ),
        &[
            row("p", (2.0, 2.0), (1.0, 1.0)),
            row("q", (6.0, 6.0), (1.0, 0.0)),
        ],
    );
    f.tables[0].columns.push(Column::category(
        "arm",
        vec!["one".into(), "two".into()],
        vec![Some(0), Some(1)],
    ));
    f.facet = Some(Facet::Wrap {
        variables: vec![FacetVariable {
            column: "arm".into(),
            label: "arm".into(),
            levels: vec!["one".into(), "two".into()],
        }],
        columns: 2,
        scales: FacetScales::Fixed,
        empty: EmptyPanels::Show,
    });
    let rendered = render(&f);
    let found: Vec<_> = rendered
        .glyphs
        .iter()
        .map(|g| (g.panel.as_deref().unwrap(), g.id.as_deref().unwrap(), g.row))
        .collect();
    assert_eq!(found, [("arm = one", "p", 0), ("arm = two", "q", 1)]);
}

#[test]
fn an_arrow_coloured_by_its_role_over_a_value_view_is_drawn_in_ink_with_a_halo() {
    let mut f = figure(
        limits("a", Transform::Linear, [0.0, 10.0]),
        limits("b", Transform::Linear, [0.0, 10.0]),
        semantics(
            VectorKind::PointTangent,
            VectorLength::FixedLength { length_px: 30.0 },
        ),
        &[
            row("p", (2.0, 2.0), (1.0, 1.0)),
            row("q", (6.0, 6.0), (1.0, 0.0)),
        ],
    );
    // Another layer's value colours the view; the arrows are coloured by their role.
    f.fill = Some(ColorScale::continuous("value", PaletteKind::Sequential));
    let rendered = render(&f);
    let theme = Theme::light();
    for id in ["p", "q"] {
        let lines = arrow(&rendered.svg, id);
        assert!(!lines.iter().any(|l| l.contains("data-casing")));
        let halo = lines.iter().find(|l| l.contains("data-halo")).unwrap();
        assert_eq!(attr(halo, "stroke"), theme.colors.panel);
        let shaft = part(&lines, "shaft").unwrap();
        assert_eq!(attr(shaft, "stroke"), theme.colors.text);
        let head = part(&lines, "head").unwrap();
        assert_eq!(attr(head, "fill"), theme.colors.text);
        assert_eq!(attr(head, "stroke"), theme.colors.panel);
        // The halo is under the shaft.
        let at = |needle: &str| lines.iter().position(|l| l.contains(needle)).unwrap();
        assert!(at("data-halo") < at("data-part=\"shaft\""));
    }
    // The legend's swatch is in the same ink: two shafts and the swatch.
    let inked = rendered
        .svg
        .lines()
        .filter(|l| l.contains(&format!("stroke=\"{}\"", theme.colors.text)))
        .count();
    assert_eq!(inked, 3, "{}", rendered.svg);

    // With no value scale the role's own colour, unhaloed.
    f.fill = None;
    let plain = render(&f);
    let shaft = part(&arrow(&plain.svg, "p"), "shaft").unwrap().to_string();
    assert_ne!(attr(&shaft, "stroke"), theme.colors.text);
    assert!(!plain.svg.contains("data-halo"));
}
