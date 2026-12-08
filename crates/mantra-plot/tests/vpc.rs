//! Continuous VPC figures (issue #87) from frozen summaries: a binless check says what smoothed
//! it, a corrected check is titled as such, and every undefined percentile, censored record and
//! uncompared record is said.

#[path = "support/predictive.rs"]
mod predictive;

use mantra_plot::vpc::{censored_fraction_figure, vpc_figure, vpc_pair_figure, VpcFigure};
use mantra_plot::{ColorScale, Facet, GroupLayout};
use mantra_predictive_check::vpc::VpcSummary;
use predictive::{has_note, json, layer_ids, numbers, renders, texts, typed};
use serde_json::json;

fn options() -> VpcFigure {
    VpcFigure {
        x_unit: Some("h".into()),
        y_unit: Some("mg/L".into()),
        ..VpcFigure::default()
    }
}

#[test]
fn a_kernel_check_states_its_bandwidth_and_draws_curves_without_points() {
    let raw = json("vpc_binless_kernel.json");
    let summary: VpcSummary = typed(raw.clone());
    let figure = vpc_figure(&summary, &options());
    renders(&figure);
    assert_eq!(figure.title, "VPC · DV");
    assert_eq!(
        figure.notes[0],
        "binless: Gaussian-kernel weighted quantiles; bandwidth 1.359 h (Silverman's rule)"
    );
    // Three ribbons, three medians, three observed curves: no point marks on a curve.
    assert_eq!(
        layer_ids(&figure),
        [
            "interval0",
            "interval1",
            "interval2",
            "median0",
            "median1",
            "median2",
            "observed0",
            "observed1",
            "observed2"
        ]
    );
    let bins = raw["strata"][0]["bins"].as_array().unwrap();
    for (i, field) in [(0, "lower"), (1, "median"), (2, "upper")] {
        let expected: Vec<Option<f64>> = bins
            .iter()
            .map(|b| b["simulated"][i][field].as_f64())
            .collect();
        assert_eq!(numbers(&figure, &format!("p{i}"), field), expected);
    }
    // Without a time unit the bandwidth has none.
    let mut bare = raw;
    bare.as_object_mut().unwrap().remove("time_unit");
    let figure = vpc_figure(&typed(bare), &options());
    assert_eq!(
        figure.notes[0],
        "binless: Gaussian-kernel weighted quantiles; bandwidth 1.359 (Silverman's rule)"
    );
}

#[test]
fn an_additive_quantile_regression_names_each_percentiles_lambda() {
    let raw = json("vpc_binless_aqr.json");
    let figure = vpc_figure(&typed(raw.clone()), &options());
    renders(&figure);
    assert_eq!(
        figure.notes[0],
        "binless: additive quantile regression; lambda 0.3 (5th), 10 (50th), 0.3 (95th), chosen by AIC on the observed records"
    );
    // A stratified check with one lambda says it once per stratum.
    let figure = vpc_figure(&typed(json("vpc_binless_aqr_stratified.json")), &options());
    renders(&figure);
    assert_eq!(
        figure.notes[0],
        "binless: additive quantile regression; WT < 70: lambda 0.3; WT >= 70: lambda 0.3"
    );
    // No smoothing parameter at all is said as none.
    let mut none = raw;
    none["strata"][0]["smoothing"]["lambdas"] = json!([]);
    let figure = vpc_figure(&typed(none), &options());
    assert_eq!(
        figure.notes[0],
        "binless: additive quantile regression; lambda none, chosen by AIC on the observed records"
    );
}

#[test]
fn a_reference_corrected_check_is_titled_and_says_its_reference() {
    let mut raw = json("vpc_rcvpc_variability.json");
    let figure = vpc_figure(&typed(raw.clone()), &options());
    renders(&figure);
    assert_eq!(figure.title, "Reference-corrected VPC · DV");
    assert_eq!(figure.y.label(), "Reference-corrected DV");
    assert_eq!(figure.y.unit(), Some("mg/L"));
    assert!(has_note(
        &figure,
        "reference: every subject on 100 mg; variability corrected"
    ));
    raw["request"]["correction"]["variability"] = json!(false);
    let figure = vpc_figure(&typed(raw), &options());
    assert!(figure
        .notes
        .iter()
        .any(|n| n == "reference: every subject on 100 mg"));
}

#[test]
fn undefined_percentiles_censored_records_and_other_states_are_said() {
    let mut raw = json("vpc_edges_tad.json");
    raw["request"]["quantiles"] = json!([0.05, 0.5]);
    for b in 0..2 {
        raw["strata"][0]["bins"][b]["observed"][0]
            .as_object_mut()
            .unwrap()
            .remove("value");
    }
    raw["strata"][0]["bins"][2]["simulated"][1]["defined_replicates"] = json!(150);
    raw["strata"][0]["points"][0]["censored"] = json!(true);
    raw["strata"][0]["points"][3]["censored"] = json!(true);
    raw["other_states"] = json!({"missing": 2});
    let summary: VpcSummary = typed(raw.clone());
    let figure = vpc_figure(
        &summary,
        &VpcFigure {
            points: true,
            ..options()
        },
    );
    renders(&figure);
    assert_eq!(figure.x.label(), "Time after dose");
    // The one outer percentile is named alone.
    assert_eq!(figure.layers[1].name, "simulated 5th percentile");
    assert_eq!(figure.layers[2].name, "simulated median");
    assert!(has_note(
        &figure,
        "observed 5th percentile undefined at 2 bins (too few records, or among censored records)"
    ));
    assert!(has_note(
        &figure,
        "simulated 50th percentile defined in fewer than 200 replicates at 1 bin"
    ));
    assert!(has_note(
        &figure,
        "2 censored records are not drawn as points; they count in every percentile"
    ));
    assert!(has_note(&figure, "not compared: 2 missing"));
    // The records beneath: every uncensored point, faint, with its subject and row.
    assert_eq!(figure.layers[0].id, "records");
    let points = raw["strata"][0]["points"].as_array().unwrap();
    let kept: Vec<_> = points.iter().filter(|p| p["censored"] == false).collect();
    assert_eq!(
        numbers(&figure, "records", "y"),
        kept.iter().map(|p| p["value"].as_f64()).collect::<Vec<_>>()
    );
    assert_eq!(
        texts(&figure, "records", "subject"),
        kept.iter()
            .map(|p| p["subject"].as_str().map(str::to_string))
            .collect::<Vec<_>>()
    );
    assert_eq!(numbers(&figure, "p0", "observed")[..2], [None, None]);
    // Nothing censored on a bin: no censored-fraction figure.
    assert!(censored_fraction_figure(&summary, &options()).is_none());
}

#[test]
fn one_undefined_percentile_is_singular() {
    let mut raw = json("vpc_edges_tad.json");
    raw["strata"][0]["bins"][0]["observed"][2]
        .as_object_mut()
        .unwrap()
        .remove("value");
    raw["strata"][0]["bins"][0]["simulated"][2]["defined_replicates"] = json!(10);
    let figure = vpc_figure(&typed(raw), &options());
    assert!(has_note(
        &figure,
        "observed 95th percentile undefined at 1 bin ("
    ));
    assert!(has_note(
        &figure,
        "simulated 95th percentile defined in fewer than 200 replicates at 1 bin"
    ));
}

#[test]
fn the_censored_fraction_is_drawn_per_stratum_in_panels_or_colours() {
    let kernel = json("vpc_binless_kernel.json");
    let fraction = kernel["strata"][0]["bins"][0]["censored_fraction"].clone();
    let mut raw = json("vpc_binless_aqr_stratified.json");
    for s in 0..2 {
        raw["strata"][s]["bins"][1]["censored_fraction"] = fraction.clone();
    }
    raw["request"]["x"] = json!({"kind": "time_after_dose"});
    let summary: VpcSummary = typed(raw.clone());
    let panels = censored_fraction_figure(&summary, &options()).unwrap();
    renders(&panels);
    assert_eq!(panels.title, "Censored fraction · DV");
    assert_eq!(panels.x.label(), "Time after dose");
    assert!(matches!(panels.facet, Some(Facet::Wrap { .. })));
    // A bin with nothing censored is a fraction of zero on both sides.
    let observed = numbers(&panels, "fraction", "observed");
    assert_eq!(observed.len(), 8);
    assert_eq!(observed[0], Some(0.0));
    assert_eq!(observed[1], fraction["observed"].as_f64());
    assert_eq!(
        numbers(&panels, "fraction", "upper")[5],
        fraction["simulated_upper"].as_f64()
    );
    let overlaid = censored_fraction_figure(
        &summary,
        &VpcFigure {
            layout: GroupLayout::Overlay,
            ..options()
        },
    )
    .unwrap();
    renders(&overlaid);
    assert!(overlaid.facet.is_none());
    assert!(matches!(
        &overlaid.fill,
        Some(ColorScale::Discrete { levels, .. }) if levels == &["WT < 70", "WT >= 70"]
    ));
    assert!(overlaid
        .layers
        .iter()
        .all(|l| l.mapping.fill.as_deref() == Some("stratum")));
    // The VPC itself overlaid: every layer coloured by stratum.
    let vpc = vpc_figure(
        &summary,
        &VpcFigure {
            layout: GroupLayout::Overlay,
            points: true,
            ..options()
        },
    );
    renders(&vpc);
    assert!(vpc.facet.is_none());
    assert!(vpc
        .layers
        .iter()
        .all(|l| l.mapping.fill.as_deref() == Some("stratum")));
}

#[test]
fn a_pair_of_binless_checks_counts_grid_points_and_names_every_difference() {
    let base: VpcSummary = typed(json("vpc_binless_aqr_stratified.json"));
    let mut full = base.clone();
    full.sources
        .insert("model_hash".into(), "0123456789abcdef0123".into());
    full.strata[0].simulated_absent = 4;
    full.replicates = base.replicates + 5;
    let figure = vpc_pair_figure(("base", &base), ("full", &full), &options()).unwrap();
    assert!(
        figure.title.ends_with(" · base vs full"),
        "{}",
        figure.title
    );
    match &figure.facet {
        Some(Facet::Grid { rows, cols, .. }) => {
            let rows = rows.as_ref().unwrap();
            assert_eq!(rows.label, "WT");
            assert_eq!(rows.levels, ["WT < 70", "WT >= 70"]);
            let cols = cols.as_ref().unwrap();
            assert_eq!(cols.column, "model");
            assert_eq!(cols.levels, ["base", "full"]);
        }
        other => panic!("{other:?}"),
    }
    // A binless check has grid points, not bins; only the model that lacks values is named.
    assert_eq!(
        figure
            .notes
            .iter()
            .filter(|n| n.starts_with("WT "))
            .collect::<Vec<_>>(),
        [
            "WT < 70: 1 subjects, 6 records; full: 4 absent simulated values, 0 of 4 grid points with an undefined simulated percentile",
            "WT >= 70: 1 subjects, 6 records",
        ]
    );
    assert!(has_note(
        &figure,
        "base is model ec6d74c918c1, full is model 0123456789ab"
    ));
    assert!(!has_note(&figure, "(the same model)"));
    assert!(has_note(
        &figure,
        &format!(
            "base: {} replicates; full: {} replicates",
            base.replicates, full.replicates
        )
    ));
    // The second model's tables and layers are its own, and take no second legend entry.
    let second: Vec<_> = figure
        .layers
        .iter()
        .filter(|l| l.id.starts_with("b."))
        .collect();
    assert!(!second.is_empty());
    assert!(second
        .iter()
        .all(|l| !l.in_legend && l.table.as_deref().is_some_and(|t| t.starts_with("b."))));
    for table in &figure.tables {
        let code = if table.id.starts_with("b.") {
            "full"
        } else {
            "base"
        };
        let model = &table.column("model").unwrap().values;
        assert!((0..table.rows()).all(|r| model.text_at(r) == Some(code)));
    }

    // Another endpoint, or a summary that does not say which events it read, is not the same
    // check: each difference is named.
    let mut other = full.clone();
    other.endpoint = "EFFECT".into();
    other.sources.remove("events_fingerprint");
    let refused = vpc_pair_figure(("base", &base), ("full", &other), &options()).unwrap_err();
    assert_eq!(
        refused,
        "the two summaries are not one check of two models: a summary does not record its events' fingerprint; the endpoints differ (DV and EFFECT)"
    );
}
