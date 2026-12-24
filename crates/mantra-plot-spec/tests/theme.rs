//! The built-in themes' accessibility (issue #87): WCAG 2.2 contrast for text (1.4.3, 4.5:1)
//! and for meaningful non-text marks (1.4.11, 3:1) against each background, the qualitative
//! palette's separation under simulated protan, deutan and tritan vision (Machado, Oliveira &
//! Fernandes 2009, severity 1), and no record state told apart by colour alone. Human review of
//! dense figures is still owed: these are the automated checks.

use mantra_plot_spec::theme::{parse_hex, resolve, Theme};
use mantra_plot_spec::SeriesRole;
use serde_json::json;

fn linear(c: u8) -> f64 {
    let c = c as f64 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        libm::pow((c + 0.055) / 1.055, 2.4)
    }
}

fn luminance(rgb: [u8; 3]) -> f64 {
    0.2126 * linear(rgb[0]) + 0.7152 * linear(rgb[1]) + 0.0722 * linear(rgb[2])
}

fn contrast(a: &str, b: &str) -> f64 {
    let (la, lb) = (
        luminance(parse_hex(a).unwrap()),
        luminance(parse_hex(b).unwrap()),
    );
    (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
}

/// Machado et al. 2009, severity 1.0, applied to linear RGB.
const PROTAN: [[f64; 3]; 3] = [
    [0.152286, 1.052583, -0.204868],
    [0.114503, 0.786281, 0.099216],
    [-0.003882, -0.048116, 1.051998],
];
const DEUTAN: [[f64; 3]; 3] = [
    [0.367322, 0.860646, -0.227968],
    [0.280085, 0.672501, 0.047413],
    [-0.011820, 0.042940, 0.968881],
];
const TRITAN: [[f64; 3]; 3] = [
    [1.255528, -0.076749, -0.178779],
    [-0.078411, 0.930809, 0.147602],
    [0.004733, 0.691367, 0.303900],
];

fn simulate(rgb: [u8; 3], m: Option<&[[f64; 3]; 3]>) -> [f64; 3] {
    let l = [linear(rgb[0]), linear(rgb[1]), linear(rgb[2])];
    match m {
        None => l,
        Some(m) => {
            let mut out = [0.0; 3];
            for (i, row) in m.iter().enumerate() {
                out[i] = (row[0] * l[0] + row[1] * l[1] + row[2] * l[2]).clamp(0.0, 1.0);
            }
            out
        }
    }
}

/// CIE L*a*b* (D65) of linear RGB.
fn lab(l: [f64; 3]) -> [f64; 3] {
    let x = (0.4124 * l[0] + 0.3576 * l[1] + 0.1805 * l[2]) / 0.95047;
    let y = 0.2126 * l[0] + 0.7152 * l[1] + 0.0722 * l[2];
    let z = (0.0193 * l[0] + 0.1192 * l[1] + 0.9505 * l[2]) / 1.08883;
    let f = |t: f64| {
        if t > 0.008856 {
            libm::cbrt(t)
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    [
        116.0 * f(y) - 16.0,
        500.0 * (f(x) - f(y)),
        200.0 * (f(y) - f(z)),
    ]
}

fn delta_e(a: [f64; 3], b: [f64; 3]) -> f64 {
    let (p, q) = (lab(a), lab(b));
    ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
}

#[test]
fn every_built_in_theme_resolves_and_styles_every_role_once() {
    for name in Theme::BUILT_IN {
        let theme = Theme::built_in(name).unwrap();
        assert!(
            theme.problems().is_empty(),
            "{name}: {:?}",
            theme.problems()
        );
        assert_eq!(resolve(&theme, &[]).unwrap().digest, theme.digest());
    }
}

#[test]
fn text_and_marks_meet_wcag_contrast_on_every_built_in_background() {
    for name in Theme::BUILT_IN {
        let t = Theme::built_in(name).unwrap();
        let bg = &t.colors.background;
        for (what, color, minimum) in [
            ("text", &t.colors.text, 4.5),
            ("muted text (notes)", &t.colors.muted, 4.5),
            ("footer", &t.colors.footer, 4.5),
            ("strip text", &t.colors.strip_text, 4.5),
            ("axis", &t.colors.axis, 3.0),
        ] {
            let c = contrast(color, bg);
            assert!(
                c >= minimum,
                "{name}: {what} {color} on {bg} is {c:.2}:1, below {minimum}:1"
            );
        }
        assert!(
            contrast(&t.colors.strip_text, &t.colors.strip_background) >= 4.5,
            "{name}: strip text"
        );
        for color in &t.palette.qualitative {
            let c = contrast(color, bg);
            assert!(
                c >= 3.0,
                "{name}: palette colour {color} on {bg} is {c:.2}:1, below 3:1"
            );
        }
    }
}

#[test]
fn the_qualitative_palettes_stay_apart_under_simulated_colour_vision_deficiency() {
    for name in ["light", "dark"] {
        let t = Theme::built_in(name).unwrap();
        let palette: Vec<[u8; 3]> = t
            .palette
            .qualitative
            .iter()
            .map(|c| parse_hex(c).unwrap())
            .collect();
        let mut worst = (f64::INFINITY, "", 0, 0);
        for (vision, m) in [
            ("normal", None),
            ("protan", Some(&PROTAN)),
            ("deutan", Some(&DEUTAN)),
            ("tritan", Some(&TRITAN)),
        ] {
            for i in 0..palette.len() {
                for j in i + 1..palette.len() {
                    let d = delta_e(simulate(palette[i], m), simulate(palette[j], m));
                    if d < worst.0 {
                        worst = (d, vision, i, j);
                    }
                }
            }
        }
        // ΔE*ab 15 is a clearly visible difference between flat patches; the palettes were chosen
        // at 17.0 (light) and 17.2 (dark).
        assert!(
            worst.0 >= 15.0,
            "{name}: colours {} and {} are ΔE {:.1} apart under {} vision",
            worst.2,
            worst.3,
            worst.0,
            worst.1
        );
    }
}

#[test]
fn no_record_state_is_told_apart_by_colour_alone() {
    let states = [
        SeriesRole::Observed,
        SeriesRole::Censored,
        SeriesRole::Excluded,
        SeriesRole::Missing,
        SeriesRole::Aggregate,
        SeriesRole::Dose,
    ];
    let lines = [
        SeriesRole::Predicted,
        SeriesRole::PopulationPredicted,
        SeriesRole::SimulatedStatistic,
        SeriesRole::Reference,
    ];
    for name in Theme::BUILT_IN {
        let t = Theme::built_in(name).unwrap();
        for (i, a) in states.iter().enumerate() {
            for b in &states[i + 1..] {
                assert_ne!(
                    t.role(*a).shape,
                    t.role(*b).shape,
                    "{name}: {a:?} and {b:?} share a shape"
                );
            }
        }
        // Lines told apart by dash or, where two share a dash, by the print theme's greys too.
        let individual = t.role(SeriesRole::Predicted);
        let population = t.role(SeriesRole::PopulationPredicted);
        assert_ne!(
            individual.dash, population.dash,
            "{name}: IPRED and PRED share a dash"
        );
        for role in lines {
            assert_eq!(
                t.role(role).shape,
                mantra_plot_spec::theme::MarkerShape::None,
                "{name}: {role:?} is a line"
            );
        }
    }
}

#[test]
fn a_patch_overrides_a_token_and_an_invalid_one_is_refused_by_name() {
    let base = Theme::light();
    let resolved = resolve(
        &base,
        &[serde_json::json!({"colors": {"background": "#FAFAFA"}, "footer": {"visible": false}})],
    )
    .unwrap();
    assert_eq!(resolved.theme.colors.background, "#FAFAFA");
    assert!(!resolved.theme.footer.visible);
    assert_eq!(resolved.patch_digests.len(), 1);
    assert_ne!(resolved.digest, base.digest());
    let error = resolve(&base, &[serde_json::json!({"colors": {"text": "black"}})]).unwrap_err();
    assert_eq!(error, ["colors.text: `black` is not #rrggbb"]);
    let error = resolve(
        &base,
        &[serde_json::json!({"palette": {"qualitative": ["#000000"]}})],
    )
    .unwrap_err();
    assert!(
        error
            .iter()
            .any(|e| e.contains("names colour 5 of a palette of 1")),
        "{error:?}"
    );
}

#[test]
fn every_broken_token_of_a_theme_is_named() {
    let mut theme = Theme::light();
    theme.schema_version = "mantra.plot-theme/v0".into();
    theme.palette.sequential.clear();
    theme.palette.diverging[0] = "teal".into();
    theme.typography.tick = 0.0;
    let duplicate = theme.roles[0].clone();
    theme.roles.push(duplicate);
    let missing = theme.roles.remove(1).role;
    theme.roles[0].opacity = 1.5;
    theme.interval_opacity = -0.1;
    let problems = theme.problems();
    let has = |text: &str| problems.iter().any(|p| p.contains(text));
    assert!(has("schema_version: expected"), "{problems:?}");
    assert!(has("palette.sequential: empty"), "{problems:?}");
    assert!(
        has("palette.diverging: `teal` is not #rrggbb"),
        "{problems:?}"
    );
    assert!(
        has("typography.tick: 0 is not a positive size"),
        "{problems:?}"
    );
    assert!(
        has(&format!("no style for `{}`", missing.word())),
        "{problems:?}"
    );
    assert!(has("more than one style"), "{problems:?}");
    assert!(has("is not in (0, 1]"), "{problems:?}");
    assert!(
        has("interval_opacity: -0.1 is not in [0, 1]"),
        "{problems:?}"
    );
    // A lifecycle state the marks do not know draws none.
    assert_eq!(theme.watermark.lifecycle.of("archived"), None);
}

/// The rule for strokes coloured by a continuous value (issue #360): a continuous palette's end is
/// near the panel colour, so such a stroke is cased in the axis ink, which every built-in theme
/// holds at 3:1 against its panel.
#[test]
fn the_ink_that_cases_a_stroke_coloured_by_value_stands_out_where_a_palette_end_does_not() {
    for name in Theme::BUILT_IN {
        let t = Theme::built_in(name).unwrap();
        let panel = &t.colors.panel;
        let c = contrast(&t.colors.axis, panel);
        assert!(
            c >= 3.0,
            "{name}: casing ink {} on {panel} is {c:.2}:1",
            t.colors.axis
        );
    }
    let light = Theme::light();
    let pale = contrast(&light.palette.sequential[0], &light.colors.panel);
    assert!(
        pale < 1.5,
        "the light sequential palette's low end is {pale:.2}:1 on the panel"
    );
    let middle = &light.palette.diverging[light.palette.diverging.len() / 2];
    assert!(contrast(middle, &light.colors.panel) < 1.5);
}

#[test]
fn a_number_format_is_written_only_where_declared_and_checked_by_member() {
    use mantra_plot_spec::{NumberFormat, Scale};
    // Neither the theme's default nor a scale without one is written, so no recorded digest moves.
    let light = Theme::light();
    let value = serde_json::to_value(&light).unwrap();
    assert!(value.get("numbers").is_none());
    let scale = serde_json::to_value(Scale::continuous("x")).unwrap();
    assert_eq!(scale, json!({"kind": "continuous", "label": "x"}));
    let same = resolve(&light, &[json!({"numbers": {"scientific_from": 1e5}})]).unwrap();
    assert_eq!(same.digest, light.digest());
    let changed = resolve(&light, &[json!({"numbers": {"trailing_zeros": true}})]).unwrap();
    assert_ne!(changed.digest, light.digest());
    // A later patch changes the digit rule whole: the count and what it counts are one object.
    let digits = |rule: &str| json!({"numbers": {"digits": {"rule": rule, "count": 3}}});
    let twice = resolve(&light, &[digits("fixed"), digits("significant")]).unwrap();
    assert_eq!(
        serde_json::to_value(&twice.theme.numbers).unwrap()["digits"],
        json!({"rule": "significant", "count": 3})
    );
    let refused =
        |numbers: serde_json::Value| resolve(&light, &[json!({"numbers": numbers})]).unwrap_err();
    assert_eq!(
        refused(
            json!({"digits": {"rule": "significant", "count": 0}, "scientific_below": 10.0, "scientific_from": 1.0, "thousands": "."})
        ),
        [
            "numbers.digits.count: 0 is not from 1 to 15",
            "numbers.scientific_below: 10 is above scientific_from, 1",
            "numbers.thousands: `.` would read as part of the number",
        ]
    );
    assert_eq!(
        refused(
            json!({"digits": {"rule": "fixed", "count": 13}, "scientific_below": -1.0, "scientific_from": 0.0})
        ),
        [
            "numbers.digits.count: 13 is not from 0 to 12",
            "numbers.scientific_below: -1 is not zero or more",
            "numbers.scientific_from: 0 is not positive",
        ]
    );
    assert_eq!(NumberFormat::default().problems(), Vec::<String>::new());
}
