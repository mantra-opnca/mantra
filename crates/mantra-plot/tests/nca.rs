//! NCA predictive check figures (issue #87): the replicates' statistic as a histogram per
//! metric with its interval and the observed value, and each profile's percentile against the
//! uniform; every undefined value, unestimable profile and absent simulation is said.

#[path = "support/predictive.rs"]
mod predictive;

use mantra_plot::nca::{metric_label, percentiles_figure, statistic_index, statistics_figure};
use mantra_plot::{Facet, FacetScales, Qualification};
use mantra_predictive_check::nca::{NcaCheckSummary, NcaMetric};
use predictive::{has_note, json, numbers, renders, texts, typed};
use serde_json::{json, Value};

fn summary() -> NcaCheckSummary {
    typed(json("nca_first_dose.json"))
}

#[test]
fn every_metric_has_its_own_label() {
    let tokens = [
        ("cmax", "Cmax"),
        ("tmax", "Tmax"),
        ("cmin", "Cmin"),
        ("tmin", "Tmin"),
        ("clast", "Clast"),
        ("tlast", "Tlast"),
        ("auclast", "AUClast"),
        ("lambda_z", "λz"),
        ("half_life", "t½"),
        ("aucinf_obs", "AUCinf,obs"),
        ("aucinf_pred", "AUCinf,pred"),
        ("pct_auc_extrapolated", "AUC extrapolated (%)"),
        ("cl", "CL"),
        ("cl_f", "CL/F"),
        ("vz", "Vz"),
        ("vz_f", "Vz/F"),
        ("mrt_inf", "MRTinf"),
        ("auctau", "AUCtau"),
        ("cavgss", "Cavg,ss"),
        ("fluctuation_pct", "Fluctuation (%)"),
        ("swing_pct", "Swing (%)"),
    ];
    for (token, label) in tokens {
        let metric: NcaMetric = serde_json::from_value(json!(token)).unwrap();
        assert_eq!(metric_label(metric), label, "{token}");
    }
}

#[test]
fn a_statistic_is_found_by_label_or_the_median_and_an_unknown_one_is_refused() {
    let s = summary();
    assert_eq!(statistic_index(&s, None), Ok(1));
    assert_eq!(statistic_index(&s, Some("mean")), Ok(3));
    assert_eq!(statistic_index(&s, Some("geometric mean")), Ok(4));
    assert_eq!(statistic_index(&s, Some("p95")), Ok(2));
    assert_eq!(
        statistic_index(&s, Some("p42")).unwrap_err(),
        "the check has no statistic `p42` (it has p5, p50, p95, mean, geometric mean)"
    );
    // Without a median the first statistic is drawn.
    let mut raw = json("nca_first_dose.json");
    raw["request"]["statistics"] =
        json!([{"kind": "mean"}, {"kind": "quantile", "probability": 0.9}]);
    assert_eq!(statistic_index(&typed(raw), None), Ok(0));
    assert_eq!(
        statistics_figure(&s, 9).unwrap_err(),
        "the check has no statistic 9"
    );
}

#[test]
fn the_median_figure_draws_each_metrics_replicates_interval_and_observed_value() {
    let raw = json("nca_first_dose.json");
    let s: NcaCheckSummary = typed(raw.clone());
    let figure = statistics_figure(&s, 1).unwrap();
    renders(&figure);
    assert_eq!(figure.title, "NCA check · Median across profiles · DV");
    match figure.facet.as_ref().unwrap() {
        Facet::Wrap {
            variables,
            columns,
            scales,
            ..
        } => {
            assert_eq!(variables[0].levels, ["Cmax", "Tmax", "AUClast"]);
            assert_eq!(*columns, 2);
            assert_eq!(*scales, FacetScales::Free);
        }
        other => panic!("{other:?}"),
    }
    for (panel, metric) in raw["metrics"].as_array().unwrap().iter().enumerate() {
        let sim = &metric["simulated"][1];
        let values: Vec<f64> = sim["replicate_values"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_f64)
            .collect();
        // Every replicate's value is in exactly one bar.
        let hist = format!("hist{panel}");
        let counts: f64 = numbers(&figure, &hist, "count")
            .into_iter()
            .map(Option::unwrap)
            .sum();
        assert_eq!(counts, values.len() as f64, "{hist}");
        let xmin = numbers(&figure, &hist, "xmin");
        let xmax = numbers(&figure, &hist, "xmax");
        let low = values.iter().copied().fold(f64::INFINITY, f64::min);
        let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(xmin[0].unwrap() <= low && xmax.last().unwrap().unwrap() >= high);
        let interval = format!("interval{panel}");
        assert_eq!(
            numbers(&figure, &interval, "median"),
            [sim["median"].as_f64()]
        );
        assert_eq!(
            numbers(&figure, &interval, "lower"),
            [sim["lower"].as_f64()]
        );
        assert_eq!(
            numbers(&figure, &interval, "upper"),
            [sim["upper"].as_f64()]
        );
        let observed = format!("observed{panel}");
        assert_eq!(
            numbers(&figure, &observed, "x"),
            [metric["observed"][1]["value"].as_f64()]
        );
        assert_eq!(
            texts(&figure, &hist, "metric")[0].as_deref(),
            Some(["Cmax", "Tmax", "AUClast"][panel])
        );
    }
    // Tmax takes five values (the sampling times): a bar per value, each centred on it.
    let tmax_counts = numbers(&figure, "hist1", "count");
    assert_eq!(tmax_counts.iter().filter(|c| c.unwrap() > 0.0).count(), 5);
    // Only the first panel's layers are in the legend.
    let legend: Vec<&str> = figure
        .layers
        .iter()
        .filter(|l| l.in_legend)
        .map(|l| l.id.as_str())
        .collect();
    assert_eq!(legend, ["replicates0", "interval0", "observed0"]);
    let interval = figure
        .layer("interval0")
        .unwrap()
        .interval
        .as_ref()
        .unwrap();
    assert_eq!(interval.qualification, Qualification::Qualified);
    assert_eq!(
        interval.description,
        "90% interval of the p50 over 200 of 200 replicates"
    );
    assert!(has_note(
        &figure,
        "Cmax: observed p50 at the 71st percentile of 200 replicates"
    ));
    assert!(has_note(
        &figure,
        "Tmax: observed p50 at the 92nd percentile of 200 replicates"
    ));
    assert!(has_note(
        &figure,
        "AUClast: observed p50 at the 38th percentile of 200 replicates"
    ));
    assert!(has_note(
        &figure,
        "design assumptions: two doses 24 h apart"
    ));
    assert_eq!(
        figure.provenance.objective.as_deref(),
        Some("200 replicates, seed 87")
    );
}

#[test]
fn every_statistic_is_titled_and_a_statistic_undefined_in_every_replicate_is_said() {
    let s = summary();
    let titles: Vec<String> = (0..5)
        .map(|i| statistics_figure(&s, i).unwrap().title)
        .collect();
    assert_eq!(
        titles,
        [
            "NCA check · 5th percentile across profiles · DV",
            "NCA check · Median across profiles · DV",
            "NCA check · 95th percentile across profiles · DV",
            "NCA check · Mean across profiles · DV",
            "NCA check · Geometric mean across profiles · DV",
        ]
    );
    // The geometric mean of a time is not formed: its panel is left out, and said.
    let figure = statistics_figure(&s, 4).unwrap();
    renders(&figure);
    assert!(figure.table("hist1").is_none());
    assert!(figure.table("hist0").is_some() && figure.table("hist2").is_some());
    assert!(has_note(
        &figure,
        "Tmax: the geometric mean is undefined in every replicate (a geometric mean of a time is not formed)"
    ));
    // A one-sided percentile: 5% lies at the 9th, 95% at the 1st (never 0th).
    let figure = statistics_figure(&s, 0).unwrap();
    assert!(has_note(&figure, "Cmax: observed p5 at the 9th percentile"));
    let figure = statistics_figure(&s, 2).unwrap();
    assert!(has_note(
        &figure,
        "Cmax: observed p95 at the 1st percentile"
    ));
}

#[test]
fn places_beyond_every_replicate_undefined_observations_and_short_denominators_are_said() {
    let mut raw = json("nca_first_dose.json");
    raw["absent_simulated_profiles"] = json!(4);
    raw["metrics"][0]["simulated"][1]["observed_percentile"] = json!(1.0);
    raw["metrics"][1]["simulated"][1]["observed_percentile"] = json!(0.0);
    raw["metrics"][2]["observed"][1]
        .as_object_mut()
        .unwrap()
        .remove("value");
    raw["metrics"][2]["observed"][1]["undefined"] = json!("fewer than 5 profiles");
    raw["metrics"][2]["simulated"][1]["defined_replicates"] = json!(180);
    raw["metrics"][0]["observed_estimable"] = json!(6);
    raw["metrics"][0]["observed_not_estimable"] = json!({"no_samples": 1, "all_blq": 1});
    raw["metrics"][1]["simulated_not_estimable"] = json!({"all_blq": 12});
    raw["metrics"][1]["simulated_estimable_range"] = json!([6, 8]);
    let figure = statistics_figure(&typed(raw), 1).unwrap();
    renders(&figure);
    assert!(has_note(
        &figure,
        "Cmax: observed p50 above every one of 200 replicates"
    ));
    assert!(has_note(
        &figure,
        "Tmax: observed p50 below every one of 200 replicates"
    ));
    assert!(has_note(
        &figure,
        "AUClast: observed p50 undefined (fewer than 5 profiles)"
    ));
    assert!(figure.table("observed2").is_none());
    assert!(has_note(
        &figure,
        "AUClast: the p50 is defined in 180 of 200 replicates"
    ));
    assert!(has_note(
        &figure,
        "Cmax: 6 of 8 observed profiles estimable (1 all_blq, 1 no_samples)"
    ));
    assert!(has_note(
        &figure,
        "Tmax: 6 to 8 of 8 simulated profiles estimable per replicate (12 all_blq)"
    ));
    assert!(matches!(
        &figure.layer("interval0").unwrap().interval.as_ref().unwrap().qualification,
        Qualification::Unqualified { reason }
            if reason == "4 simulated profiles absent (failed subject simulations), kept in the denominator"
    ));
}

#[test]
fn ordinals_take_their_english_suffix() {
    let mut raw = json("nca_first_dose.json");
    for (m, p) in [(0, 0.22), (1, 0.12), (2, 0.03)] {
        raw["metrics"][m]["simulated"][1]["observed_percentile"] = json!(p);
    }
    let figure = statistics_figure(&typed(raw.clone()), 1).unwrap();
    assert!(has_note(
        &figure,
        "Cmax: observed p50 at the 22nd percentile"
    ));
    assert!(has_note(
        &figure,
        "Tmax: observed p50 at the 12th percentile"
    ));
    assert!(has_note(
        &figure,
        "AUClast: observed p50 at the 3rd percentile"
    ));
    for (m, p) in [(0, 0.11), (1, 0.13), (2, 0.04)] {
        raw["metrics"][m]["simulated"][1]["observed_percentile"] = json!(p);
    }
    let figure = statistics_figure(&typed(raw), 1).unwrap();
    assert!(has_note(
        &figure,
        "Cmax: observed p50 at the 11th percentile"
    ));
    assert!(has_note(
        &figure,
        "Tmax: observed p50 at the 13th percentile"
    ));
    assert!(has_note(
        &figure,
        "AUClast: observed p50 at the 4th percentile"
    ));
}

#[test]
fn a_metric_from_two_providers_is_two_panels_named_by_provider() {
    let mut raw = json("nca_first_dose.json");
    let mut opnca = raw["metrics"][0].clone();
    opnca["provider"] = json!("opnca");
    raw["metrics"].as_array_mut().unwrap().insert(1, opnca);
    let figure = statistics_figure(&typed(raw), 1).unwrap();
    renders(&figure);
    match figure.facet.as_ref().unwrap() {
        Facet::Wrap {
            variables, columns, ..
        } => {
            assert_eq!(
                variables[0].levels,
                ["Cmax · mantra", "Cmax · opnca", "Tmax", "AUClast"]
            );
            assert_eq!(*columns, 2);
        }
        other => panic!("{other:?}"),
    }
    assert!(has_note(
        &figure,
        "Cmax · opnca: observed p50 at the 71st percentile"
    ));
}

#[test]
fn a_constant_or_heavy_tailed_statistic_still_takes_bounded_bins() {
    let mut raw = json("nca_first_dose.json");
    // Cmax: one value in every replicate, a single bar around it.
    raw["metrics"][0]["simulated"][1]["replicate_values"] = json!(vec![4.0; 40]);
    // AUClast: tightly spread values and one far outlier, which Freedman-Diaconis would cut
    // into thousands of bins: at most forty.
    let mut tail: Vec<f64> = (0..39).map(|i| 25.0 + i as f64 * 0.001).collect();
    tail.push(5000.0);
    raw["metrics"][2]["simulated"][1]["replicate_values"] = json!(tail);
    let figure = statistics_figure(&typed(raw), 1).unwrap();
    renders(&figure);
    assert_eq!(numbers(&figure, "hist0", "count"), [Some(40.0)]);
    assert_eq!(numbers(&figure, "hist0", "xmin"), [Some(3.5)]);
    assert_eq!(numbers(&figure, "hist0", "xmax"), [Some(4.5)]);
    let counts = numbers(&figure, "hist2", "count");
    assert_eq!(counts.len(), 40);
    assert_eq!(counts.iter().map(|c| c.unwrap()).sum::<f64>(), 40.0);
}

#[test]
fn a_statistic_undefined_for_every_metric_is_refused() {
    let mut raw = json("nca_first_dose.json");
    for m in raw["metrics"].as_array_mut().unwrap() {
        m["simulated"][3]["replicate_values"] = json!(vec![Value::Null; 40]);
    }
    let error = statistics_figure(&typed(raw), 3).unwrap_err();
    assert_eq!(
        error,
        "the mean is undefined for every metric in every replicate: there is nothing to draw"
    );
}

#[test]
fn each_profiles_percentile_is_a_density_against_the_uniform() {
    let raw = json("nca_first_dose.json");
    let figure = percentiles_figure(&typed(raw.clone()), 10).unwrap();
    renders(&figure);
    assert_eq!(
        figure.title,
        "NCA check · each profile against its simulations · DV"
    );
    match figure.facet.as_ref().unwrap() {
        Facet::Wrap { scales, .. } => assert_eq!(*scales, FacetScales::FreeY),
        other => panic!("{other:?}"),
    }
    let names = ["Cmax", "Tmax", "AUClast"];
    for (panel, metric) in raw["metrics"].as_array().unwrap().iter().enumerate() {
        let percentiles: Vec<f64> = metric["profiles"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|p| p["percentile"].as_f64())
            .collect();
        let hist = format!("hist{panel}");
        let xmin = numbers(&figure, &hist, "xmin");
        assert_eq!(xmin.len(), 10);
        assert_eq!(xmin[0], Some(0.0));
        assert_eq!(numbers(&figure, &hist, "xmax")[9], Some(1.0));
        // A density: the bars' areas sum to one.
        let area: f64 = numbers(&figure, &hist, "ymax")
            .iter()
            .map(|d| d.unwrap() * 0.1)
            .sum();
        assert!((area - 1.0).abs() < 1e-12, "{area}");
        let outside = percentiles
            .iter()
            .filter(|p| **p < 0.05 || **p > 0.95)
            .count();
        assert!(has_note(
            &figure,
            &format!(
                "{}: {} profiles, {outside} with a percentile outside the central 90% of their simulations (expected about 0.8)",
                names[panel],
                percentiles.len()
            )
        ));
    }
    let reference = figure
        .layers
        .iter()
        .find(|l| l.name == "uniform")
        .expect("the uniform density is drawn");
    assert!(matches!(
        reference.geom,
        mantra_plot::Geom::Reference {
            line: mantra_plot::ReferenceLine::Horizontal { y }
        } if y == 1.0
    ));
}

#[test]
fn a_metric_with_no_profile_percentile_is_said_and_none_at_all_is_refused() {
    let mut raw = json("nca_first_dose.json");
    for p in raw["metrics"][1]["profiles"].as_array_mut().unwrap() {
        p.as_object_mut().unwrap().remove("percentile");
    }
    let figure = percentiles_figure(&typed(raw.clone()), 5).unwrap();
    renders(&figure);
    assert!(figure.table("hist1").is_none());
    assert!(has_note(
        &figure,
        "Tmax: no profile has an observed and simulated value"
    ));
    for m in [0, 2] {
        for p in raw["metrics"][m]["profiles"].as_array_mut().unwrap() {
            p.as_object_mut().unwrap().remove("percentile");
        }
    }
    assert_eq!(
        percentiles_figure(&typed(raw), 5).unwrap_err(),
        "no metric has a profile with an observed and simulated value"
    );
}
