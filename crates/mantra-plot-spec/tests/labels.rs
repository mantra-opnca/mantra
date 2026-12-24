//! Display labels (issue #87): malformed settings are refused field by field, and a figure is
//! shown through its labels everywhere a reader sees text (fill and facet levels, panel notes,
//! annotations), its ids kept exact.

use mantra_plot_spec::*;

fn rule(pattern: &str, unicode: &str, ascii: &str) -> LabelRule {
    LabelRule {
        pattern: pattern.into(),
        unicode: unicode.into(),
        ascii: ascii.into(),
    }
}

#[test]
fn every_malformed_setting_is_named_and_no_labeller_is_compiled() {
    let labels = DisplayLabels {
        rule_sets: vec!["latin".into()],
        rules: vec![
            rule("ETA_{a}", "η_{b}", "eta_{a:lower}"),
            rule("X_{a-b}", "x", "x"),
            rule("", "x", "x"),
            rule("{a}{b}", "x", "x"),
            rule("P_{a", "x", "x"),
        ],
        abbreviations: [("".to_string(), "none".to_string())].into(),
        ascii: false,
    };
    let problems = labels.problems();
    assert_eq!(
        problems,
        [
            "labels.rule_sets: no built-in rule set `latin` (one of greek)",
            "labels.rules[0].unicode: `{b}` is not a placeholder of the pattern",
            "labels.rules[1].pattern: `{a-b}` is not a placeholder name",
            "labels.rules[2].pattern: an empty pattern",
            "labels.rules[3].pattern: two placeholders with nothing between them",
            "labels.rules[4].pattern: an unclosed `{`",
            "labels.abbreviations: an empty name or abbreviation",
        ]
    );
    assert_eq!(labels.labeller().unwrap_err(), problems);
}

#[test]
fn a_declared_rule_and_an_abbreviation_rewrite_words_and_say_what_wrote_them() {
    let labels = DisplayLabels {
        rules: vec![rule("WT_{a}", "weight {a}", "weight {a:lower}")],
        abbreviations: [("CL".to_string(), "clearance".to_string())].into(),
        ..DisplayLabels::default()
    };
    let l = labels.labeller().unwrap();
    let (shown, applied) = l.show("WT_KG and CL");
    assert_eq!(shown, "weight KG and clearance");
    assert_eq!(applied.len(), 2);
    assert!(applied
        .iter()
        .any(|a| a.exact == "CL" && a.shown == "clearance" && a.rule == "abbreviation"));
    assert!(applied
        .iter()
        .any(|a| a.exact == "WT_KG" && a.rule == "declared: WT_{a}"));
    let ascii = DisplayLabels {
        ascii: true,
        ..labels
    }
    .labeller()
    .unwrap();
    assert_eq!(ascii.show("WT_KG").0, "weight kg");
}

#[test]
fn a_figure_is_shown_through_its_labels_in_fill_facets_panel_notes_and_annotations() {
    let mut figure = Figure::new("ETA_CL", Scale::continuous("x"), Scale::continuous("y"));
    figure.tables.push(
        DataTable::new("t")
            .with(Column::finite("x", [1.0, 2.0]))
            .with(Column::finite("y", [1.0, 2.0]))
            .with(Column::category(
                "effect",
                vec!["ETA_CL".into(), "ETA_V".into()],
                vec![Some(0), Some(1)],
            )),
    );
    let mut layer = Layer::new("l", "ETA_CL", SeriesRole::Estimate, Geom::Point);
    layer.table = Some("t".into());
    layer.mapping = Mapping {
        fill: Some("effect".into()),
        ..Mapping::xy("x", "y")
    };
    figure.layers.push(layer);
    figure.fill = Some(ColorScale::Discrete {
        label: "ETA_V".into(),
        levels: vec!["ETA_CL".into(), "ETA_V".into()],
    });
    let variable = FacetVariable {
        column: "effect".into(),
        label: "SIGMA_ADD".into(),
        levels: vec!["ETA_CL".into(), "ETA_V".into()],
    };
    figure.facet = Some(Facet::Grid {
        rows: Some(variable.clone()),
        cols: None,
        scales: FacetScales::Fixed,
        empty: EmptyPanels::Show,
    });
    let panel = PanelKey(vec![("effect".into(), "ETA_V".into())]);
    figure.panel_notes.push(PanelNote {
        panel: panel.clone(),
        text: "ETA_V".into(),
    });
    figure.annotations.push(Annotation {
        text: "THETA_KA".into(),
        x: 1.0,
        y: 1.0,
        panel: Some(panel),
    });
    figure.annotations.push(Annotation {
        text: "KAPPA_OCC".into(),
        x: 2.0,
        y: 2.0,
        panel: None,
    });
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    let greek = DisplayLabels::greek(false).labeller().unwrap();
    let (shown, applied) = greek.display(&figure);
    assert_eq!(shown.title, "η_CL");
    assert!(matches!(
        &shown.fill,
        Some(ColorScale::Discrete { label, levels }) if label == "η_V" && levels == &["η_CL", "η_V"]
    ));
    match shown.facet.as_ref().unwrap() {
        Facet::Grid { rows, .. } => {
            let rows = rows.as_ref().unwrap();
            assert_eq!(rows.label, "σ_add");
            assert_eq!(rows.levels, ["η_CL", "η_V"]);
            // The column it reads keeps its exact name.
            assert_eq!(rows.column, "effect");
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(shown.panel_notes[0].panel.0[0].1, "η_V");
    assert_eq!(shown.panel_notes[0].text, "η_V");
    assert_eq!(shown.annotations[0].text, "θ_KA");
    assert_eq!(shown.annotations[0].panel.as_ref().unwrap().0[0].1, "η_V");
    assert_eq!(shown.annotations[1].text, "κ_OCC");
    assert!(applied
        .iter()
        .any(|a| a.exact == "SIGMA_ADD" && a.shown == "σ_add"));
    // The specification keeps every id exact.
    assert_eq!(figure.title, "ETA_CL");

    // A wrapped facet and a continuous fill are shown the same way.
    let mut wrapped = figure.clone();
    wrapped.facet = Some(Facet::Wrap {
        variables: vec![variable],
        columns: 2,
        scales: FacetScales::Fixed,
        empty: EmptyPanels::Show,
    });
    wrapped.fill = Some(ColorScale::Continuous {
        label: "THETA_CL".into(),
        unit: None,
        palette: PaletteKind::Sequential,
        limits: None,
        midpoint: None,
        transform: Transform::Linear,
        breaks: None,
        steps: None,
        out_of_range: None,
        numbers: None,
    });
    let (shown, _) = greek.display(&wrapped);
    match shown.facet.as_ref().unwrap() {
        Facet::Wrap { variables, .. } => assert_eq!(variables[0].levels, ["η_CL", "η_V"]),
        other => panic!("{other:?}"),
    }
    assert!(matches!(
        &shown.fill,
        Some(ColorScale::Continuous { label, .. }) if label == "θ_CL"
    ));
}
