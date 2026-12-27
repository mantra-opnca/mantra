//! Derived-metric VPC figures (issue #87): one view of a summary at a time, every mark the
//! summary's own statistic, each cause, stratum and quantile a panel or a colour, and every
//! subject count and record left out said.

#[path = "support/predictive.rs"]
mod predictive;

use mantra_plot::vpc_derived::{comparison_percentiles_figure, derived_figure, view_index};
use mantra_plot::{ColorScale, Facet, GroupLayout, Qualification, Scale};
use mantra_predictive_check::derived::DerivedMetricVpcSummary;
use predictive::{geoms, has_note, json, layer_ids, load, numbers, renders, texts, typed};
use serde_json::{json, Value};

fn view(raw: &Value, name: &str) -> usize {
    raw["views"]
        .as_array()
        .unwrap()
        .iter()
        .position(|v| v["name"] == name)
        .unwrap()
}

#[test]
fn a_view_is_found_by_name_and_an_unknown_one_is_refused_naming_every_view() {
    let summary: DerivedMetricVpcSummary = load("derived.json");
    assert_eq!(view_index(&summary, None), Ok(0));
    assert_eq!(view_index(&summary, Some("cmax")), Ok(5));
    assert_eq!(view_index(&summary, Some("grade_episodes")), Ok(7));
    let error = view_index(&summary, Some("auc")).unwrap_err();
    assert_eq!(
        error,
        "the summary has no view `auc` (it has `cfb`, `fall_25`, `grade_3_or_dropout`, `cp_episode`, `responder_8h`, `cmax`, `time_above_2`, `grade_episodes`)"
    );
    let error = derived_figure(&summary, 8, GroupLayout::Panels).unwrap_err();
    assert_eq!(error, "the summary has no view 8");
}

#[test]
fn every_view_of_a_summary_draws() {
    let summary: DerivedMetricVpcSummary = load("derived.json");
    for index in 0..summary.views.len() {
        for layout in [GroupLayout::Panels, GroupLayout::Overlay] {
            let figure = derived_figure(&summary, index, layout).unwrap();
            renders(&figure);
            assert!(figure.title.starts_with("Derived-metric VPC · "));
            // Every view, the series one included, carries the check's own provenance and notes
            // (issue #324: the series view took its inner summary's, which has no sources).
            assert_eq!(
                figure.provenance.objective.as_deref(),
                Some("200 replicates, seed 287")
            );
            assert_eq!(
                figure.provenance.model_semantic_hash,
                summary.sources.get("model_hash").cloned()
            );
            assert!(figure.provenance.model_semantic_hash.is_some());
            assert!(has_note(&figure, "fixed-estimate check"));
            assert!(has_note(&figure, "design assumptions: "));
        }
    }
}

#[test]
fn a_series_view_is_the_continuous_vpc_of_the_series_with_its_unknown_values_said() {
    let mut raw = json("derived.json");
    let series = view(&raw, "cfb");
    raw["views"][series]["unknown_values"] = json!(4);
    let summary: DerivedMetricVpcSummary = typed(raw.clone());
    let figure = derived_figure(&summary, series, GroupLayout::Panels).unwrap();
    renders(&figure);
    assert_eq!(figure.title, "Derived-metric VPC · cfb");
    assert_eq!(figure.x.unit(), Some("h"));
    // The records are not drawn: a series view draws statistics only.
    assert!(!layer_ids(&figure).contains(&"records"));
    let bins = raw["views"][series]["summary"]["strata"][0]["bins"]
        .as_array()
        .unwrap();
    let medians: Vec<Option<f64>> = bins
        .iter()
        .map(|b| b["simulated"][1]["median"].as_f64())
        .collect();
    assert_eq!(numbers(&figure, "p1", "median"), medians);
    assert!(has_note(
        &figure,
        "4 observed visits have no known derived value (a censored visit or reference) and are not compared"
    ));
    // None is said where every value is known.
    let summary: DerivedMetricVpcSummary = load("derived.json");
    let figure = derived_figure(&summary, series, GroupLayout::Panels).unwrap();
    assert!(!has_note(&figure, "no known derived value"));
}

/// The observed step function the figure draws for one stratum and cause.
fn observed_steps(stratum: &Value, cause: usize, start: f64) -> Vec<(f64, f64)> {
    let curve = stratum["observed_curve"].as_array().unwrap();
    let first = curve
        .first()
        .map_or(start, |s| s["time"].as_f64().unwrap().min(start));
    let mut out = vec![(first, 0.0)];
    for step in curve {
        out.push((
            step["time"].as_f64().unwrap(),
            step["incidence"][cause].as_f64().unwrap(),
        ));
    }
    let end = curve
        .last()
        .map_or(0.0, |s| s["incidence"][cause].as_f64().unwrap());
    out.push((stratum["observed_last"].as_f64().unwrap(), end));
    out
}

fn drawn_steps(figure: &mantra_plot::Figure) -> Vec<(f64, f64)> {
    numbers(figure, "observed", "time")
        .into_iter()
        .zip(numbers(figure, "observed", "incidence"))
        .map(|(t, v)| (t.unwrap(), v.unwrap()))
        .collect()
}

#[test]
fn a_competing_incidence_view_is_a_panel_per_cause_of_its_aalen_johansen_curves() {
    let mut raw = json("derived.json");
    let index = view(&raw, "fall_25");
    let observed = &mut raw["views"][index]["strata"][0]["observed"];
    observed["prevalent"] = json!(3);
    observed["indeterminate"] = json!({"censored_reference": 2, "no_visit": 3});
    raw["other_states"] = json!({"missing": 2});
    let summary: DerivedMetricVpcSummary = typed(raw.clone());
    let figure = derived_figure(&summary, index, GroupLayout::Overlay).unwrap();
    renders(&figure);
    assert_eq!(figure.title, "Derived-metric VPC · fall_25");
    assert_eq!(figure.y.label(), "Cumulative incidence");
    assert_eq!(layer_ids(&figure), ["interval", "median", "observed"]);
    assert_eq!(geoms(&figure), ["ribbon", "line", "step"]);
    assert_eq!(figure.layers[2].stat.transform, "aalen_johansen");
    assert!(figure.layers[0]
        .stat
        .algorithm
        .as_deref()
        .unwrap()
        .contains("Aalen-Johansen cumulative incidence of each cause"));
    // One stratum: a panel per cause, no colours, whatever the layout.
    match figure.facet.as_ref().unwrap() {
        Facet::Wrap {
            variables, columns, ..
        } => {
            assert_eq!(variables[0].column, "cause");
            assert_eq!(variables[0].levels, ["25% fall held 4 h", "dropout"]);
            assert_eq!(*columns, 2);
        }
        other => panic!("{other:?}"),
    }
    assert!(figure.fill.is_none());
    // The simulated points: each time, each cause.
    let stratum = &raw["views"][index]["strata"][0];
    let mut upper = Vec::new();
    for p in stratum["points"].as_array().unwrap() {
        for c in p["causes"].as_array().unwrap() {
            upper.push(c["upper"].as_f64());
        }
    }
    assert_eq!(numbers(&figure, "simulated", "upper"), upper);
    let groups = texts(&figure, "simulated", "group");
    assert_eq!(groups[0].as_deref(), Some("all|25% fall held 4 h"));
    assert_eq!(groups[1].as_deref(), Some("all|dropout"));
    let expected: Vec<(f64, f64)> = observed_steps(stratum, 0, 0.0)
        .into_iter()
        .chain(observed_steps(stratum, 1, 0.0))
        .collect();
    assert_eq!(drawn_steps(&figure), expected);
    assert!(has_note(
        &figure,
        "all: 60 subjects, 46 25% fall held 4 h, 2 dropout, 12 censored, 3 prevalent, 5 indeterminate"
    ));
    assert!(has_note(&figure, "not visits: 2 missing"));
}

#[test]
fn a_single_cause_incidence_view_is_one_kaplan_meier_panel() {
    let summary: DerivedMetricVpcSummary = load("derived.json");
    let index = view_index(&summary, Some("grade_3_or_dropout")).unwrap();
    let figure = derived_figure(&summary, index, GroupLayout::Panels).unwrap();
    renders(&figure);
    assert!(figure.facet.is_none() && figure.fill.is_none());
    assert_eq!(figure.layers[2].stat.transform, "kaplan_meier");
    assert!(figure.layers[0]
        .interval
        .as_ref()
        .unwrap()
        .description
        .contains("(1 - Kaplan-Meier) over 200 replicates"));
    assert!(has_note(
        &figure,
        "all: 60 subjects, 55 grade 3 or dropout, 5 censored"
    ));
    assert!(!has_note(&figure, "prevalent"));
}

#[test]
fn stratified_incidence_is_a_grid_of_strata_and_causes_or_overlaid_by_stratum() {
    let mut raw = json("derived_stratified.json");
    let index = view(&raw, "fall_25");
    // The declared times start at 3: a curve whose first step is earlier starts there instead.
    raw["request"]["views"][index]["times"][0] = json!(3.0);
    raw["views"][index]["strata"][1]["simulated"]["absent"] = json!(6);
    let summary: DerivedMetricVpcSummary = typed(raw.clone());
    let panels = derived_figure(&summary, index, GroupLayout::Panels).unwrap();
    renders(&panels);
    match panels.facet.as_ref().unwrap() {
        Facet::Grid { rows, cols, .. } => {
            let rows = rows.as_ref().unwrap();
            assert_eq!(rows.column, "stratum");
            assert_eq!(rows.label, "DOSEGRP");
            assert_eq!(rows.levels.len(), 3);
            assert_eq!(cols.as_ref().unwrap().column, "cause");
        }
        other => panic!("{other:?}"),
    }
    let strata = raw["views"][index]["strata"].as_array().unwrap();
    let mut expected = Vec::new();
    for stratum in strata {
        for cause in 0..2 {
            expected.extend(observed_steps(stratum, cause, 3.0));
        }
    }
    let drawn = drawn_steps(&panels);
    assert_eq!(drawn, expected);
    // The first stratum's first step is at 4: it starts at the declared 3; the second's at 2.
    assert_eq!(drawn[0], (3.0, 0.0));
    assert_eq!(drawn[10], (2.0, 0.0));
    assert!(matches!(
        &panels.layers[0].interval.as_ref().unwrap().qualification,
        Qualification::Unqualified { reason } if reason.starts_with("6 simulated values absent")
    ));
    let overlaid = derived_figure(&summary, index, GroupLayout::Overlay).unwrap();
    renders(&overlaid);
    match overlaid.facet.as_ref().unwrap() {
        Facet::Wrap { variables, .. } => assert_eq!(variables[0].column, "cause"),
        other => panic!("{other:?}"),
    }
    assert!(matches!(
        &overlaid.fill,
        Some(ColorScale::Discrete { label, levels }) if label == "DOSEGRP" && levels.len() == 3
    ));
    assert!(overlaid
        .layers
        .iter()
        .all(|l| l.mapping.fill.as_deref() == Some("stratum")));
}

#[test]
fn stratified_single_cause_incidence_is_a_panel_per_stratum() {
    let mut raw = json("derived_stratified.json");
    let index = view(&raw, "fall_25");
    let v = &mut raw["views"][index];
    v["causes"] = json!([v["causes"][0].clone()]);
    for stratum in v["strata"].as_array_mut().unwrap() {
        stratum["observed"]["events"] = json!([stratum["observed"]["events"][0].clone()]);
        stratum["simulated"]["events"] = json!([stratum["simulated"]["events"][0].clone()]);
        for step in stratum["observed_curve"].as_array_mut().unwrap() {
            step["incidence"] = json!([step["incidence"][0].clone()]);
            step["events"] = json!([step["events"][0].clone()]);
        }
        for p in stratum["points"].as_array_mut().unwrap() {
            p["causes"] = json!([p["causes"][0].clone()]);
        }
    }
    // The last stratum observed nothing: its curve is flat at zero to its last time.
    v["strata"][2]["observed_curve"] = json!([]);
    let summary: DerivedMetricVpcSummary = typed(raw);
    let figure = derived_figure(&summary, index, GroupLayout::Panels).unwrap();
    renders(&figure);
    match figure.facet.as_ref().unwrap() {
        Facet::Wrap {
            variables, columns, ..
        } => {
            assert_eq!(variables[0].column, "stratum");
            assert_eq!(*columns, 3);
        }
        other => panic!("{other:?}"),
    }
    let drawn = drawn_steps(&figure);
    assert_eq!(drawn[drawn.len() - 2..], [(0.0, 0.0), (8.0, 0.0)]);
}

#[test]
fn a_proportion_view_draws_whiskers_a_median_and_the_observed_share() {
    let mut raw = json("derived.json");
    let index = view(&raw, "responder_8h");
    raw["simulated_absent"] = json!(3);
    let summary: DerivedMetricVpcSummary = typed(raw);
    let figure = derived_figure(&summary, index, GroupLayout::Panels).unwrap();
    renders(&figure);
    assert_eq!(figure.title, "Derived-metric VPC · responder_8h");
    assert!(
        matches!(&figure.x, Scale::Discrete { label, levels } if label == "stratum" && levels == &["all"])
    );
    assert_eq!(figure.y.label(), "Share of subjects with `responder_8h`");
    assert!(matches!(
        &figure.y,
        Scale::Continuous { limits: Some([lo, hi]), .. } if *lo == 0.0 && *hi == 1.0
    ));
    assert_eq!(layer_ids(&figure), ["interval", "median", "observed"]);
    assert_eq!(geoms(&figure), ["error_bar", "point", "point"]);
    assert_eq!(
        numbers(&figure, "statistics", "observed"),
        [Some(0.7333333333333333)]
    );
    assert_eq!(
        numbers(&figure, "statistics", "lower"),
        [Some(0.5890667115902966)]
    );
    assert_eq!(
        numbers(&figure, "statistics", "upper"),
        [Some(0.7857142857142857)]
    );
    assert!(figure.facet.is_none());
    assert!(has_note(&figure, "all: 44 held, 16 not, 0 undecided"));
    assert!(matches!(
        &figure.layers[0].interval.as_ref().unwrap().qualification,
        Qualification::Unqualified { reason } if reason.starts_with("3 simulated values absent")
    ));
}

#[test]
fn a_distribution_view_draws_each_quantile_and_strata_are_panels() {
    let raw = json("derived.json");
    let index = view(&raw, "cmax");
    let summary: DerivedMetricVpcSummary = typed(raw.clone());
    let figure = derived_figure(&summary, index, GroupLayout::Panels).unwrap();
    renders(&figure);
    assert!(
        matches!(&figure.x, Scale::Discrete { label, levels } if label == "quantile" && levels == &["p10", "p50", "p90"])
    );
    assert_eq!(figure.y.label(), "`cmax` across subjects");
    assert!(matches!(&figure.y, Scale::Continuous { limits: None, .. }));
    assert_eq!(
        numbers(&figure, "statistics", "median"),
        [
            Some(1.7779797069454732),
            Some(3.9767082075515447),
            Some(9.04180330028058)
        ]
    );
    assert!(has_note(
        &figure,
        "all: 60 subjects with a value, 0 without"
    ));
    // Two strata: a panel each, the quantiles shared.
    let mut two = raw;
    two["request"]["stratify"] = json!({"covariate": "SEX"});
    let mut a = two["views"][index]["strata"][0].clone();
    a["name"] = json!("SEX = F");
    let mut b = a.clone();
    b["name"] = json!("SEX = M");
    b["values"] = json!(52);
    b["without_value"] = json!(8);
    b["quantiles"] = json!([b["quantiles"][1].clone()]);
    two["views"][index]["strata"] = json!([a, b]);
    let figure = derived_figure(&typed(two), index, GroupLayout::Panels).unwrap();
    renders(&figure);
    assert_eq!(figure.tables[0].rows(), 4);
    assert_eq!(
        texts(&figure, "statistics", "panel"),
        [
            Some("SEX = F".to_string()),
            Some("SEX = F".to_string()),
            Some("SEX = F".to_string()),
            Some("SEX = M".to_string())
        ]
    );
    assert_eq!(texts(&figure, "statistics", "x")[3].as_deref(), Some("p50"));
    match figure.facet.as_ref().unwrap() {
        Facet::Wrap {
            variables, columns, ..
        } => {
            assert_eq!(variables[0].label, "SEX");
            assert_eq!(variables[0].levels, ["SEX = F", "SEX = M"]);
            assert_eq!(*columns, 3);
        }
        other => panic!("{other:?}"),
    }
    assert!(has_note(
        &figure,
        "SEX = M: 52 subjects with a value, 8 without"
    ));
}

/// The frozen summary with a comparison view added: two strata, three replicates. In `low` the
/// subjects' percentiles are 0.25, 0.95 and 1 and no value ties; in `high` one subject ties and
/// one has no observed value.
fn with_comparison() -> Value {
    let mut raw = json("derived.json");
    let subject = |id: &str, percentile: Option<f64>, tied: usize| match percentile {
        Some(p) => json!({"subject": id, "placed": {"observed": 4.0, "defined_replicates": 3,
            "tied_replicates": tied, "median": 4.0, "lower": 3.0, "upper": 5.0, "percentile": p}}),
        None => json!({"subject": id, "placed": {"observed_undefined": "no_records",
            "defined_replicates": 3, "tied_replicates": 0, "median": 4.0, "lower": 3.0,
            "upper": 5.0, "percentile_undefined": "no observed value: no_records"}}),
    };
    let stratum = |name: &str,
                   observed: f64,
                   percentile: f64,
                   subjects: Vec<Value>,
                   defined: usize| {
        let attempted = subjects.len();
        json!({
            "name": name,
            "observed_attempted": attempted, "observed_defined": defined,
            "observed_undefined": if defined < attempted { json!({"no_records": 1}) } else { json!({}) },
            "simulated_attempted": 3 * attempted, "simulated_defined": 3 * attempted,
            "simulated_undefined": {}, "simulated_defined_range": [attempted, attempted],
            "statistics": [{
                "statistic": {"kind": "quantile", "probability": 0.5},
                "replicates": [{"replicate": 0, "value": 2.0}, {"replicate": 1, "value": 3.0},
                               {"replicate": 2, "value": 4.0}],
                "placed": {"observed": observed, "defined_replicates": 3, "tied_replicates": 0,
                           "median": 3.0, "lower": 2.1, "upper": 3.9, "percentile": percentile}}],
            "subjects": subjects,
        })
    };
    let low = vec![
        subject("1", Some(0.25), 0),
        subject("2", Some(0.95), 0),
        subject("3", Some(1.0), 0),
    ];
    let high = vec![subject("4", Some(0.5), 2), subject("5", None, 0)];
    raw["schema_version"] = json!("mantra.derived-metric-vpc-summary/v1alpha2");
    raw["replicates"] = json!(3);
    raw["request"]["interval"] = json!(0.9);
    raw["views"].as_array_mut().unwrap().push(json!({
        "kind": "comparison", "name": "ranks", "metric": "cmax",
        "strata": [stratum("low", 9.0, 1.0, low, 3), stratum("high", 3.5, 0.6666666666666666, high, 1)],
    }));
    raw
}

#[test]
fn a_comparison_view_draws_each_statistics_replicates_and_the_observed_ones_place() {
    let raw = with_comparison();
    let index = view(&raw, "ranks");
    let summary: DerivedMetricVpcSummary = typed(raw);
    let figure = derived_figure(&summary, index, GroupLayout::Panels).unwrap();
    renders(&figure);
    assert_eq!(
        numbers(&figure, "hist0", "count")
            .iter()
            .flatten()
            .sum::<f64>(),
        3.0
    );
    assert_eq!(numbers(&figure, "interval1", "lower"), [Some(2.1)]);
    assert_eq!(numbers(&figure, "observed0", "x"), [Some(9.0)]);
    assert_eq!(numbers(&figure, "observed1", "x"), [Some(3.5)]);
    assert!(has_note(
        &figure,
        "low · p50: observed p50 above every one of 3 replicates"
    ));
    assert!(has_note(
        &figure,
        "high · p50: observed p50 at the 67th percentile of 3 replicates"
    ));
    assert!(has_note(
        &figure,
        "high: 1 of 2 observed subjects with a value"
    ));
}

#[test]
fn a_comparison_views_percentiles_drop_the_uniform_line_where_subjects_tie() {
    let raw = with_comparison();
    let index = view(&raw, "ranks");
    let summary: DerivedMetricVpcSummary = typed(raw.clone());
    let figure = comparison_percentiles_figure(&summary, index).unwrap();
    renders(&figure);
    // 0.25 in the third bin, 0.95 and 1 in the last, which holds its right edge.
    let count = numbers(&figure, "hist0", "count");
    assert_eq!(count.len(), 10);
    assert_eq!((count[2], count[9]), (Some(1.0), Some(2.0)));
    // Outside the central 90%: only the subject above every simulation.
    assert!(has_note(
        &figure,
        "low: 3 subjects, 1 with a percentile outside the central 90%"
    ));
    assert!(has_note(
        &figure,
        "high: 1 subjects tie with simulated values"
    ));
    let uniform = |f: &mantra_plot::Figure| f.layers.iter().any(|l| l.name == "uniform");
    assert!(!uniform(&figure));

    // Without a tie the density a calibrated model gives is drawn.
    let mut untied = raw;
    untied["views"][index]["strata"][1]["subjects"][0]["placed"]["tied_replicates"] = json!(0);
    let summary: DerivedMetricVpcSummary = typed(untied);
    let figure = comparison_percentiles_figure(&summary, index).unwrap();
    assert!(uniform(&figure));

    // Another view compares no subject with itself.
    let error = comparison_percentiles_figure(&summary, view(&json("derived.json"), "cmax"));
    assert!(error
        .unwrap_err()
        .contains("only a comparison view has percentiles"));
}
