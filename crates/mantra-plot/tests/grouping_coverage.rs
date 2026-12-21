//! Grouping by named variables (issue #441) on the paths the module's own tests and the CLI's do
//! not reach: each variable's own word, the request's refusals, the model's occasion rule (observed
//! and inferred), the identity variables (endpoint, record state, replicate) with their caps, bins,
//! colour bar and missing values, a document with no covariates, a marker series and a covariate
//! measured with error, a layer that already colours its marks, two panel variables at once, the
//! records a subject spanning two levels does not attribute, and the per-group statistic's joins.

use mantra_data::CanonicalEventDocument;
use mantra_plot::grouping::{
    apply, refuse, regroup, CountedRecord, GroupingRequest, RecordContext, RowIdentity, Variable,
    NO_VALUE,
};
use mantra_plot::{
    ColorScale, Facet, FacetScales, FacetVariable, Figure, Geom, PanelKey, PanelNote,
    RecordIdentity, ReferenceLine, Scale, SeriesData, SeriesRole,
};

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/../../{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

fn events(name: &str) -> CanonicalEventDocument {
    mantra_data::load_event_document(&fixture(name))
        .unwrap()
        .document
}

fn plan(name: &str) -> mantra_model::ExecutableModelPlan {
    mantra_model::load_model_package(&fixture(name))
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn request(color: Option<&str>, facet: &[&str]) -> GroupingRequest {
    GroupingRequest {
        color: color.map(|c| Variable::parse(c).unwrap()),
        facet: facet.iter().map(|f| Variable::parse(f).unwrap()).collect(),
        ..GroupingRequest::default()
    }
}

fn identity(subject: &str, row: u64) -> RecordIdentity {
    RecordIdentity {
        subject: Some(subject.into()),
        source_row: Some(row),
        ..RecordIdentity::default()
    }
}

/// Every observation of `document` as an observed point with its identity.
fn observation_figure(document: &CanonicalEventDocument) -> Figure {
    let mut figure = Figure::new("t", Scale::continuous("x"), Scale::continuous("y"));
    let mut points = SeriesData::new("observed", SeriesRole::Observed, Geom::Point);
    for record in &document.records {
        if matches!(record.event, mantra_data::EventKind::Observation { .. }) {
            points.push_record(
                record.time,
                1.0,
                "",
                identity(&record.subject.0, record.source_row as u64),
            );
        }
    }
    figure.push_series(points);
    figure
}

fn texts(figure: &Figure, table: &str, column: &str) -> Vec<String> {
    let t = figure.table(table).unwrap();
    let c = t.column(column).unwrap();
    (0..t.rows())
        .map(|r| c.values.text_at(r).unwrap_or("-").to_string())
        .collect()
}

#[test]
fn a_variable_is_named_by_its_own_word_and_a_request_is_refused_for_each_defect() {
    assert_eq!(
        Variable::parse("  ").unwrap_err(),
        "a grouping variable needs a name"
    );
    for (text, variable) in [
        ("subject", Variable::Subject),
        ("endpoint", Variable::Endpoint),
        ("record_state", Variable::RecordState),
        ("replicate", Variable::Replicate),
        ("occasion", Variable::Occasion),
        ("dose_group", Variable::DoseGroup),
        ("WT", Variable::Named("WT".into())),
    ] {
        let parsed = Variable::parse(&format!(" {text} ")).unwrap();
        assert_eq!(parsed, variable);
        assert_eq!(parsed.name(), text);
        assert_eq!(parsed.column(), format!("by:{text}"));
    }
    let base = request(Some("WT"), &[]);
    base.validate().unwrap();
    let refused = |edit: &dyn Fn(&mut GroupingRequest)| {
        let mut r = base.clone();
        edit(&mut r);
        r.validate().unwrap_err()
    };
    assert_eq!(
        refused(&|r| r.max_levels = Some(1)),
        "--max-levels must be at least 2"
    );
    assert_eq!(
        refused(&|r| {
            r.cuts.insert("AGE".into(), vec![1.0]);
        }),
        "--cuts names `AGE`, which is neither the colour nor a panel variable"
    );
    for cuts in [vec![], vec![1.0, f64::NAN]] {
        assert_eq!(
            refused(&|r| {
                r.cuts.insert("WT".into(), cuts.clone());
            }),
            "--cuts WT: finite cut points are required"
        );
    }
    assert_eq!(
        refused(&|r| {
            r.cuts.insert("WT".into(), vec![2.0, 2.0]);
        }),
        "--cuts WT: the cut points must increase"
    );
    assert_eq!(
        refused(&|r| {
            r.continuous = true;
            r.cuts.insert("WT".into(), vec![60.0]);
        }),
        "`WT` is declared both binned (--cuts) and continuous (--continuous-color)"
    );
    // A builder whose groups belong to an analysis request refuses a grouping, and only then.
    refuse(&GroupingRequest::default(), "a VPC", "its strata").unwrap();
    assert_eq!(
        refuse(&base, "a VPC", "its groups are the request's strata").unwrap_err(),
        "a VPC cannot be grouped by --color-by or --facet-by: its groups are the request's strata"
    );
}

#[test]
fn an_occasion_is_each_records_occasion_under_the_models_observed_rule() {
    let document = events("fixtures/one_compartment_oral_iov.events.json");
    let observed = plan("fixtures/one_compartment_oral_iov_formulation.model.json");
    let context = RecordContext::from_events(&document, Some(&observed)).unwrap();
    let mut figure = observation_figure(&document);
    apply(&mut figure, &request(None, &["occasion"]), &context).unwrap();
    let rows: Vec<u64> = (0..figure.tables[0].rows())
        .map(|r| {
            figure.tables[0]
                .column("source_row")
                .unwrap()
                .values
                .number_at(r)
                .unwrap() as u64
        })
        .collect();
    let levels = texts(&figure, "t0", "by:occasion");
    let level_at = |row: u64| levels[rows.iter().position(|r| *r == row).unwrap()].clone();
    // subject-1: tablet from 0 h, solution from 168 h. The records after the first dose share
    // its occasion; those after the change to solution are in another.
    assert_eq!(level_at(1), level_at(2));
    assert_ne!(level_at(1), level_at(5));
    assert_eq!(level_at(5), level_at(6));
    assert!(levels.iter().all(|l| l != NO_VALUE), "{levels:?}");
    assert!(figure
        .notes
        .iter()
        .any(|n| n == "occasion: each record's occasion under the model's occasion rule"));
    let Some(Facet::Wrap { variables, .. }) = &figure.facet else {
        panic!("{:?}", figure.facet)
    };
    assert_eq!(variables[0].column, "by:occasion");
    assert!(variables[0].levels.len() >= 2);

    // A model whose occasions are inferred from the data (issue #293) has none to group by.
    let inferred = plan("fixtures/one_compartment_oral_segmented_iov.model.json");
    let context = RecordContext::from_events(&document, Some(&inferred)).unwrap();
    let error = apply(
        &mut observation_figure(&document),
        &request(Some("occasion"), &[]),
        &context,
    )
    .unwrap_err();
    assert!(
        error.contains("the model's occasions are inferred"),
        "{error}"
    );
}

/// Two endpoints, observed and censored layers, and a replicate per row (`replicates` distinct
/// values; the last row of the censored layer has none).
fn identity_figure(replicates: u64) -> Figure {
    let mut figure = Figure::new("t", Scale::continuous("x"), Scale::continuous("y"));
    let mut observed = SeriesData::new("observed", SeriesRole::Observed, Geom::Point);
    for i in 0..replicates {
        observed.push_record(
            i as f64,
            1.0,
            "",
            RecordIdentity {
                subject: Some("s1".into()),
                source_row: Some(i),
                replicate: Some(i + 1),
                endpoint: Some(if i % 2 == 0 { "CP" } else { "PD" }.into()),
            },
        );
    }
    let mut censored = SeriesData::new("censored", SeriesRole::Censored, Geom::Point);
    censored.push_record(
        0.0,
        0.5,
        "",
        RecordIdentity {
            subject: Some("s1".into()),
            source_row: Some(100),
            replicate: Some(1),
            endpoint: Some("CP".into()),
        },
    );
    censored.push_record(
        1.0,
        0.5,
        "",
        RecordIdentity {
            subject: Some("s1".into()),
            source_row: Some(101),
            replicate: None,
            endpoint: Some("PD".into()),
        },
    );
    figure.push_series(observed);
    figure.push_series(censored);
    figure
}

#[test]
fn the_identity_variables_are_read_from_each_rows_own_columns() {
    let context = RecordContext::without_events();
    // Endpoint as a colour, record state as panels: each from the row and its layer.
    let mut figure = identity_figure(4);
    apply(
        &mut figure,
        &request(Some("endpoint"), &["record_state"]),
        &context,
    )
    .unwrap();
    assert_eq!(
        figure.fill,
        Some(ColorScale::Discrete {
            label: "endpoint".into(),
            levels: vec!["CP".into(), "PD".into()]
        })
    );
    assert_eq!(
        texts(&figure, "t0", "by:endpoint"),
        ["CP", "PD", "CP", "PD"]
    );
    assert_eq!(texts(&figure, "t1", "by:record_state"), ["censored"; 2]);
    let Some(Facet::Wrap { variables, .. }) = &figure.facet else {
        panic!("{:?}", figure.facet)
    };
    assert_eq!(variables[0].levels, ["observed", "censored"]);
    let panel_texts: Vec<&str> = figure.panel_notes.iter().map(|n| n.text.as_str()).collect();
    assert_eq!(panel_texts, ["4 observed drawn", "2 censored drawn"]);
    assert!(figure
        .notes
        .iter()
        .any(|n| n == "endpoint = CP: 1 censored, 2 observed drawn"));

    // A replicate with a row that has none: its level is named and counted.
    let mut figure = identity_figure(4);
    apply(&mut figure, &request(Some("replicate"), &[]), &context).unwrap();
    assert_eq!(
        figure.fill,
        Some(ColorScale::Discrete {
            label: "replicate".into(),
            levels: vec![
                "1".into(),
                "2".into(),
                "3".into(),
                "4".into(),
                NO_VALUE.into()
            ]
        })
    );
    assert_eq!(texts(&figure, "t1", "by:replicate"), ["1", NO_VALUE]);
    assert!(figure
        .notes
        .iter()
        .any(|n| n == "1 row has no replicate, drawn as (no value)"));

    // Binned at declared cuts, the row without a value its own level.
    let mut binned = request(Some("replicate"), &[]);
    binned.cuts.insert("replicate".into(), vec![2.0]);
    let mut figure = identity_figure(4);
    apply(&mut figure, &binned, &context).unwrap();
    assert_eq!(
        texts(&figure, "t0", "by:replicate"),
        ["< 2", ">= 2", ">= 2", ">= 2"]
    );
    assert_eq!(texts(&figure, "t1", "by:replicate"), ["< 2", NO_VALUE]);
    assert!(
        matches!(&figure.fill, Some(ColorScale::Discrete { levels, .. })
        if levels == &["< 2", ">= 2", NO_VALUE])
    );

    // On a colour bar: the number itself, none where the row has none, and no unit.
    let mut bar = request(Some("replicate"), &[]);
    bar.continuous = true;
    let mut figure = identity_figure(4);
    apply(&mut figure, &bar, &context).unwrap();
    assert!(matches!(
        &figure.fill,
        Some(ColorScale::Continuous { unit: None, label, .. }) if label == "replicate"
    ));
    let column = figure.tables[1].column("by:replicate").unwrap();
    assert_eq!(column.values.number_at(0), Some(1.0));
    assert_eq!(column.values.number_at(1), None);
}

#[test]
fn a_numeric_variable_past_its_cap_is_refused_with_the_ways_out() {
    let context = RecordContext::without_events();
    let error = apply(
        &mut identity_figure(9),
        &request(Some("replicate"), &[]),
        &context,
    )
    .unwrap_err();
    assert_eq!(
        error,
        "`replicate` has 9 levels, more than the 8 a colour scale shows: declare --max-levels N \
         to cap it (the levels past the first N - 1 drawn as one), bin it with --cuts \
         replicate=A,B,..., or draw it on a continuous scale with --continuous-color"
    );
    let error = apply(
        &mut identity_figure(13),
        &request(None, &["replicate"]),
        &context,
    )
    .unwrap_err();
    assert_eq!(
        error,
        "`replicate` has 13 levels, more than the 12 a panel grid shows: declare --max-levels N \
         to cap it (the levels past the first N - 1 drawn as one), bin it with --cuts \
         replicate=A,B,..."
    );
}

#[test]
fn a_layer_that_already_colours_its_marks_refuses_a_colour_and_joined_layers_are_grouped() {
    let context = RecordContext::without_events();
    let mut figure = identity_figure(2);
    figure.layers[0].mapping.fill = Some("x".into());
    let error = apply(&mut figure, &request(Some("endpoint"), &[]), &context).unwrap_err();
    assert_eq!(
        error,
        "layer `observed` already colours its marks by `x`: colour by `endpoint` is refused"
    );
    // A line, a step and a ribbon with no group of their own are grouped by the colour.
    for geom in [
        Geom::Line,
        Geom::Ribbon,
        Geom::Step {
            direction: mantra_plot::StepDirection::Hv,
        },
    ] {
        let mut figure = Figure::new("t", Scale::continuous("x"), Scale::continuous("y"));
        let mut line = SeriesData::new("simulated", SeriesRole::Simulated, geom);
        line.push_record(0.0, 1.0, "", identity("s1", 0));
        line.push_record(1.0, 2.0, "", identity("s2", 1));
        figure.push_series(line);
        apply(&mut figure, &request(Some("subject"), &[]), &context).unwrap();
        assert_eq!(
            figure.layers[0].mapping.group.as_deref(),
            Some("by:subject")
        );
        assert_eq!(figure.layers[0].mapping.fill.as_deref(), Some("by:subject"));
    }
}

#[test]
fn two_panel_variables_are_rows_by_columns_with_a_note_per_panel_in_level_order() {
    let context = RecordContext::without_events();
    let mut figure = identity_figure(4);
    apply(
        &mut figure,
        &request(None, &["endpoint", "record_state"]),
        &context,
    )
    .unwrap();
    let Some(Facet::Grid { rows, cols, .. }) = &figure.facet else {
        panic!("{:?}", figure.facet)
    };
    assert_eq!(rows.as_ref().unwrap().column, "by:endpoint");
    assert_eq!(cols.as_ref().unwrap().column, "by:record_state");
    let notes: Vec<(Vec<(String, String)>, String)> = figure
        .panel_notes
        .iter()
        .map(|n| (n.panel.0.clone(), n.text.clone()))
        .collect();
    let key = |e: &str, s: &str| {
        vec![
            ("by:endpoint".to_string(), e.to_string()),
            ("by:record_state".to_string(), s.to_string()),
        ]
    };
    assert_eq!(
        notes,
        [
            (key("CP", "observed"), "2 observed drawn".to_string()),
            (key("CP", "censored"), "1 censored drawn".to_string()),
            (key("PD", "observed"), "2 observed drawn".to_string()),
            (key("PD", "censored"), "1 censored drawn".to_string()),
        ]
    );
}

/// Two subjects, no units: `a1` dosed 50 with a measured weight, `a2` never dosed and with a
/// marker event; one observation each. No covariate or valued series is declared.
fn bare_document() -> CanonicalEventDocument {
    serde_json::from_value(serde_json::json!({
        "schema_version": "mantra.events/v1alpha5",
        "series": [{"id": "FLAG", "value": {"type": "marker"},
                    "missingness": {"policy": "forbidden"}}],
        "measured_covariates": [{"id": "MWT", "value": {"type": "numeric", "unit": "kg"},
                                 "missingness": {"policy": "forbidden"}}],
        "records": [
            {"subject": "a1", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
             "administration": "iv", "amount": 50.0},
            {"subject": "a1", "time": 0.5, "order": null, "source_row": 1,
             "kind": "covariate_measurement", "covariate": "MWT", "value": 70.0},
            {"subject": "a1", "time": 1.0, "order": null, "source_row": 2,
             "kind": "observation", "value": 1.0},
            {"subject": "a2", "time": 0.5, "order": null, "source_row": 3,
             "kind": "series_event", "series": "FLAG"},
            {"subject": "a2", "time": 1.0, "order": null, "source_row": 4,
             "kind": "observation", "value": 1.0}
        ]
    }))
    .unwrap()
}

#[test]
fn a_document_without_covariates_names_none_and_a_measured_covariate_has_no_record_value() {
    let document = bare_document();
    let context = RecordContext::from_events(&document, None).unwrap();
    // A marker series has no value to group by: it is not offered.
    let error = apply(
        &mut observation_figure(&document),
        &request(Some("FLAG"), &[]),
        &context,
    )
    .unwrap_err();
    assert_eq!(
        error,
        "the figure has no column `FLAG` and the events declare no covariate or series `FLAG` \
         (declared: none)"
    );
    let error = apply(
        &mut observation_figure(&document),
        &request(Some("MWT"), &[]),
        &context,
    )
    .unwrap_err();
    assert_eq!(
        error,
        "`MWT` is a covariate measured with error: it has no value at a record"
    );
    // A subject never dosed is its own dose group; with no units, amounts carry none.
    let mut figure = observation_figure(&document);
    apply(&mut figure, &request(None, &["dose_group"]), &context).unwrap();
    assert_eq!(texts(&figure, "t0", "by:dose_group"), ["50", "no dose"]);
    assert!(figure
        .notes
        .iter()
        .any(|n| n == "dose_group: each subject's distinct dose amounts, in record order"));
}

/// Four subjects, two arms, and a `DOSELVL` series that changes at 12 h for `s4`.
fn arm_document() -> CanonicalEventDocument {
    let mut records = Vec::new();
    let mut row = 0;
    for (i, (subject, arm)) in [("s1", "A"), ("s2", "A"), ("s3", "B"), ("s4", "B")]
        .into_iter()
        .enumerate()
    {
        let mut push = |mut value: serde_json::Value| {
            value["subject"] = subject.into();
            value["source_row"] = row.into();
            row += 1;
            records.push(value);
        };
        push(
            serde_json::json!({"time": 0.0, "order": null, "kind": "covariate_value",
                                "covariate": "ARM", "value": arm}),
        );
        push(
            serde_json::json!({"time": 0.0, "order": 1, "kind": "series_event",
                                "series": "DOSELVL", "value": "low"}),
        );
        if i == 3 {
            push(
                serde_json::json!({"time": 12.0, "order": 1, "kind": "series_event",
                                    "series": "DOSELVL", "value": "high"}),
            );
        }
        push(serde_json::json!({"time": 0.0, "order": 0, "kind": "dose",
                                "administration": "iv", "amount": 100.0}));
        for t in [1.0, 24.0] {
            push(
                serde_json::json!({"time": t, "order": null, "kind": "observation",
                                    "value": 1.0}),
            );
        }
    }
    serde_json::from_value(serde_json::json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "ARM", "value": {"type": "categorical", "levels": ["A", "B"]},
                        "missingness": {"policy": "forbidden"}}],
        "series": [{"id": "DOSELVL", "value": {"type": "categorical", "levels": ["low", "high"]},
                    "missingness": {"policy": "forbidden"}}],
        "records": records
    }))
    .unwrap()
}

fn observation_rows(document: &CanonicalEventDocument) -> Vec<(String, u64, f64)> {
    document
        .records
        .iter()
        .filter(|r| matches!(r.event, mantra_data::EventKind::Observation { .. }))
        .map(|r| (r.subject.0.clone(), r.source_row as u64, r.time))
        .collect()
}

#[test]
fn an_undrawn_record_of_a_subject_spanning_two_levels_is_attributed_to_neither() {
    let document = arm_document();
    let rows = observation_rows(&document);
    let mut universe: Vec<CountedRecord> = rows
        .iter()
        .map(|(s, r, _)| CountedRecord {
            identity: identity(s, *r),
            state: "observed".into(),
        })
        .collect();
    for (subject, row) in [("s4", 900), ("s1", 901)] {
        universe.push(CountedRecord {
            identity: identity(subject, row),
            state: "missing".into(),
        });
    }
    // A subject the figure does not draw, and a record with no source row, are not counted.
    universe.push(CountedRecord {
        identity: identity("s9", 902),
        state: "missing".into(),
    });
    universe.push(CountedRecord {
        identity: RecordIdentity {
            subject: Some("s1".into()),
            ..RecordIdentity::default()
        },
        state: "missing".into(),
    });
    let context = RecordContext::from_events(&document, None)
        .unwrap()
        .with_universe(universe);
    let mut figure = observation_figure(&document);
    apply(&mut figure, &request(Some("DOSELVL"), &[]), &context).unwrap();
    // s4's records are in both levels, so its undrawn record has no level; s1's has one.
    assert!(
        figure
            .notes
            .iter()
            .any(|n| n == "DOSELVL = low: 7 observed drawn; 1 missing not drawn"),
        "{:?}",
        figure.notes
    );
    assert!(figure
        .notes
        .iter()
        .any(|n| n == "DOSELVL = high: 1 observed drawn"));
}

/// A part of a per-group statistic: a point per item, a reference line, a layer attached to the
/// points, a panel note and a note naming the count.
fn part(items: &[(String, u64, f64)]) -> Result<Figure, String> {
    let mut figure = Figure::new("part", Scale::continuous("x"), Scale::continuous("y"));
    let mut points = SeriesData::new("points", SeriesRole::Distribution, Geom::Point);
    points.push(0.0, items.len() as f64);
    let points_id = figure.push_series(points);
    figure.push_reference("zero", ReferenceLine::Horizontal { y: 0.0 });
    let mut label = SeriesData::new("label", SeriesRole::Distribution, Geom::Point);
    label.push(0.0, 0.0);
    let label_id = figure.push_series(label);
    let attached = figure.layers.iter_mut().find(|l| l.id == label_id).unwrap();
    attached.attached_to = Some(points_id);
    figure.panel_notes.push(PanelNote {
        panel: PanelKey(Vec::new()),
        text: "a part's note".into(),
    });
    figure.notes.push(format!("{} items", items.len()));
    figure.notes.push("shared".into());
    Ok(figure)
}

fn row_of(item: &(String, u64, f64)) -> RowIdentity {
    RowIdentity {
        subject: Some(item.0.clone()),
        source_row: Some(item.1),
        time: Some(item.2),
        ..RowIdentity::default()
    }
}

#[test]
fn a_statistic_overlaid_in_colour_keeps_one_reference_and_one_legend_entry_per_layer() {
    let document = arm_document();
    let context = RecordContext::from_events(&document, None).unwrap();
    let rows = observation_rows(&document);
    // The series is read at the row's own stated time: s4's 24 h record is `high`.
    let figure = regroup(
        &rows,
        row_of,
        &request(Some("DOSELVL"), &[]),
        &context,
        true,
        "record",
        part,
    )
    .unwrap();
    let ids: Vec<&str> = figure.layers.iter().map(|l| l.id.as_str()).collect();
    assert_eq!(ids, ["l0_g0", "l1_g0", "l2_g0", "l0_g1", "l2_g1"]);
    // The reference is drawn once; the second part's layers stay out of the legend; an attached
    // layer follows its own part's layer.
    assert_eq!(figure.layers[4].attached_to.as_deref(), Some("l0_g1"));
    assert!(!figure.layers[3].in_legend && !figure.layers[4].in_legend);
    assert!(figure.layers[0].in_legend);
    assert_eq!(
        figure.fill,
        Some(ColorScale::Discrete {
            label: "DOSELVL".into(),
            levels: vec!["low".into(), "high".into()]
        })
    );
    for note in [
        "DOSELVL = low: 7 records in the group",
        "DOSELVL = high: 1 record in the group",
        "shared",
        "DOSELVL = low: 7 items",
        "DOSELVL = high: 1 items",
    ] {
        assert!(
            figure.notes.iter().any(|n| n == note),
            "{note}: {:?}",
            figure.notes
        );
    }
    assert_eq!(figure.notes.iter().filter(|n| *n == "shared").count(), 1);
    // A part's own panel notes keep their text, one per part.
    assert_eq!(
        figure
            .panel_notes
            .iter()
            .filter(|n| n.text == "a part's note")
            .count(),
        2
    );
}

#[test]
fn a_statistic_in_panels_of_its_own_states_its_counts_in_the_notes() {
    let document = arm_document();
    let context = RecordContext::from_events(&document, None).unwrap();
    let rows = observation_rows(&document);
    let faceted = |items: &[(String, u64, f64)]| -> Result<Figure, String> {
        let mut figure = part(items)?;
        figure.facet = Some(Facet::Wrap {
            variables: vec![FacetVariable {
                column: "effect".into(),
                label: "effect".into(),
                levels: vec!["CL".into()],
            }],
            columns: 1,
            scales: FacetScales::FreeY,
            empty: Default::default(),
        });
        Ok(figure)
    };
    let figure = regroup(
        &rows,
        row_of,
        &request(None, &["ARM"]),
        &context,
        false,
        "estimate",
        faceted,
    )
    .unwrap();
    let Some(Facet::Grid {
        rows, cols, scales, ..
    }) = &figure.facet
    else {
        panic!("{:?}", figure.facet)
    };
    assert_eq!(rows.as_ref().unwrap().column, "effect");
    assert_eq!(cols.as_ref().unwrap().column, "by:ARM");
    assert_eq!(*scales, FacetScales::FreeY);
    assert!(figure
        .notes
        .iter()
        .any(|n| n == "ARM = A: 4 estimates in the group"));
    // Each part's panel note is placed in its group's panel.
    assert!(figure.panel_notes.iter().any(
        |n| n.text == "a part's note" && n.panel.0 == [("by:ARM".to_string(), "B".to_string())]
    ));
}

type Item = (String, u64, f64);
type Build = dyn Fn(&[Item]) -> Result<Figure, String>;

#[test]
fn a_statistic_that_cannot_be_formed_per_group_is_refused_by_name() {
    let document = arm_document();
    let context = RecordContext::from_events(&document, None).unwrap();
    let rows = observation_rows(&document);
    let run = |request: &GroupingRequest,
               identity: &dyn Fn(&(String, u64, f64)) -> RowIdentity,
               build: &Build| {
        regroup(&rows, identity, request, &context, true, "record", build).unwrap_err()
    };
    let mut invalid = request(Some("ARM"), &[]);
    invalid.max_levels = Some(1);
    assert_eq!(
        run(&invalid, &row_of, &part),
        "--max-levels must be at least 2"
    );
    let mut continuous = request(Some("ARM"), &[]);
    continuous.continuous = true;
    assert!(run(&continuous, &row_of, &part).contains("declare --cuts, not --continuous-color"));
    let anonymous = |_: &(String, u64, f64)| RowIdentity::default();
    assert_eq!(
        run(&request(None, &["ARM"]), &anonymous, &part),
        "no record of this figure has a value of `ARM`"
    );
    let never = |_: &[(String, u64, f64)]| -> Result<Figure, String> { Err("empty".into()) };
    assert_eq!(
        run(&request(None, &["ARM"]), &row_of, &never),
        "no group could be drawn: ARM = A: not drawn (empty); ARM = B: not drawn (empty)"
    );
    let coloured = |items: &[(String, u64, f64)]| -> Result<Figure, String> {
        let mut figure = part(items)?;
        figure.fill = Some(ColorScale::Discrete {
            label: "effect".into(),
            levels: vec!["CL".into()],
        });
        Ok(figure)
    };
    assert!(run(&request(Some("ARM"), &[]), &row_of, &coloured)
        .contains("the figure's colours already show another variable"));
}
