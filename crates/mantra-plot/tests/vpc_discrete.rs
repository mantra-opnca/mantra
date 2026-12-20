//! Categorical and Kaplan-Meier VPC figures (issue #87): drawn from their summaries, every mark
//! is the summary's own number, every stratum and category is a panel or a colour, and every
//! absent value, undefined proportion and uncompared record is said.

#[path = "support/predictive.rs"]
mod predictive;

use mantra_plot::vpc_discrete::{categorical_figure, state_occupancy_figure, survival_figure};
use mantra_plot::{ColorScale, Facet, GroupLayout, Qualification};
use mantra_predictive_check::categorical::CategoricalVpcSummary;
use mantra_predictive_check::state_occupancy::StateOccupancyVpcSummary;
use mantra_predictive_check::survival::SurvivalVpcSummary;
use predictive::{geoms, has_note, json, layer_ids, load, numbers, renders, texts, typed};
use serde_json::json;

/// Each proportion of a binned or binless summary in the order the figure writes them:
/// stratum, then bin (or grid point), then category.
fn proportions(summary: &serde_json::Value, field: &str) -> Vec<Option<f64>> {
    let mut out = Vec::new();
    for stratum in summary["strata"].as_array().unwrap() {
        let mut at: Vec<&serde_json::Value> = stratum["bins"]
            .as_array()
            .map(|b| b.iter().collect())
            .unwrap_or_default();
        if let Some(points) = stratum["binless"]["points"].as_array() {
            at.extend(points.iter());
        }
        for bin in at {
            for p in bin["proportions"].as_array().unwrap() {
                out.push(p[field].as_f64());
            }
        }
    }
    out
}

#[test]
fn a_stratified_categorical_check_is_a_grid_of_stratum_rows_and_category_columns() {
    let raw = json("categorical_counts_stratified.json");
    let summary: CategoricalVpcSummary = typed(raw.clone());
    let figure = categorical_figure(&summary, GroupLayout::Panels);
    renders(&figure);
    assert_eq!(figure.title, "Categorical VPC · DV");
    assert_eq!(figure.x.label(), "Time");
    assert_eq!(figure.x.unit(), Some("h"));
    assert_eq!(figure.y.label(), "Proportion of records");
    assert_eq!(
        layer_ids(&figure),
        ["interval", "median", "observed", "observed_points"]
    );
    assert_eq!(geoms(&figure), ["ribbon", "line", "line", "point"]);
    // Three strata of three bins of three categories: every proportion is a row, in order.
    assert_eq!(figure.tables[0].rows(), 27);
    for field in ["lower", "median", "upper", "observed"] {
        assert_eq!(
            numbers(&figure, "proportions", field),
            proportions(&raw, field),
            "{field}"
        );
    }
    let x = numbers(&figure, "proportions", "x");
    assert_eq!(&x[..4], [Some(0.75), Some(0.75), Some(0.75), Some(3.0)]);
    let group = texts(&figure, "proportions", "group");
    assert_eq!(group[0].as_deref(), Some("DOSEGRP = 25 mg|0"));
    assert_eq!(group[26].as_deref(), Some("DOSEGRP = 100 mg|>= 2"));
    match figure.facet.as_ref().unwrap() {
        Facet::Grid { rows, cols, .. } => {
            let rows = rows.as_ref().unwrap();
            assert_eq!(rows.label, "DOSEGRP");
            assert_eq!(
                rows.levels,
                ["DOSEGRP = 25 mg", "DOSEGRP = 50 mg", "DOSEGRP = 100 mg"]
            );
            assert_eq!(cols.as_ref().unwrap().levels, ["0", "1", ">= 2"]);
        }
        other => panic!("{other:?}"),
    }
    assert!(figure.fill.is_none());
    let interval = figure.layers[0].interval.as_ref().unwrap();
    assert_eq!(interval.qualification, Qualification::Qualified);
    assert_eq!(
        interval.description,
        "90% interval of the proportion over 200 replicates, their median dashed"
    );
    assert!(figure.layers[0]
        .stat
        .algorithm
        .as_deref()
        .unwrap()
        .contains("proportion of the bin's records in the category"));
    assert!(has_note(
        &figure,
        "design assumptions: doses and sampling as recorded; no dropout"
    ));
    assert_eq!(
        figure.provenance.model_semantic_hash.as_deref(),
        raw["sources"]["model_hash"].as_str()
    );
    assert_eq!(
        figure.provenance.objective.as_deref(),
        Some("200 replicates, seed 87")
    );
}

#[test]
fn overlaid_strata_take_colours_and_the_categories_are_wrapped() {
    let summary: CategoricalVpcSummary = load("categorical_counts_stratified.json");
    let figure = categorical_figure(&summary, GroupLayout::Overlay);
    renders(&figure);
    match figure.facet.as_ref().unwrap() {
        Facet::Wrap {
            variables, columns, ..
        } => {
            assert_eq!(variables[0].column, "category");
            assert_eq!(*columns, 3);
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(
        &figure.fill,
        Some(ColorScale::Discrete { label, levels }) if label == "DOSEGRP" && levels.len() == 3
    ));
    assert!(figure
        .layers
        .iter()
        .all(|l| l.mapping.fill.as_deref() == Some("stratum")));
}

#[test]
fn absent_values_undefined_proportions_and_other_records_are_said() {
    let mut raw = json("categorical_counts_stratified.json");
    raw["request"]["x"] = json!({"kind": "time_after_dose"});
    raw["strata"][0]["bins"][1]["simulated_absent"] = json!(7);
    raw["strata"][2]["bins"][0]["simulated_absent"] = json!(2);
    let p = &mut raw["strata"][1]["bins"][2]["proportions"][1];
    p.as_object_mut().unwrap().remove("observed");
    raw["other_states"] = json!({"missing": 3, "excluded": 1});
    let summary: CategoricalVpcSummary = typed(raw);
    let figure = categorical_figure(&summary, GroupLayout::Panels);
    renders(&figure);
    assert_eq!(figure.x.label(), "Time after dose");
    match &figure.layers[0].interval.as_ref().unwrap().qualification {
        Qualification::Unqualified { reason } => assert!(
            reason.starts_with("9 simulated values absent (failed subject simulations)"),
            "{reason}"
        ),
        other => panic!("{other:?}"),
    }
    // The undefined proportion is kept as a row with no observed value.
    let observed = numbers(&figure, "proportions", "observed");
    assert_eq!(observed.len(), 27);
    assert_eq!(observed[9 + 2 * 3 + 1], None);
    assert_eq!(observed.iter().filter(|v| v.is_none()).count(), 1);
    assert!(has_note(
        &figure,
        "observed proportion undefined at 1 bin-categories (fewer than 5 records)"
    ));
    assert!(has_note(&figure, "not compared: 1 excluded, 3 missing"));
}

#[test]
fn an_at_least_check_on_one_stratum_wraps_its_categories() {
    let summary: CategoricalVpcSummary = load("responders.json");
    let figure = categorical_figure(&summary, GroupLayout::Overlay);
    renders(&figure);
    assert_eq!(figure.y.label(), "Proportion of records at or above");
    assert_eq!(figure.title, "Categorical VPC · GRADE");
    // One stratum: no colour scale even when overlay is asked for.
    assert!(figure.fill.is_none());
    match figure.facet.as_ref().unwrap() {
        Facet::Wrap {
            variables, columns, ..
        } => {
            assert_eq!(variables[0].levels, [">= 1", ">= 2", ">= 3", ">= 4"]);
            assert_eq!(*columns, 4);
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_binless_logit_check_draws_curves_and_says_how_it_smoothed() {
    let mut raw = json("categorical_counts_logit.json");
    let points = raw["strata"][0]["binless"]["points"]
        .as_array()
        .unwrap()
        .len();
    raw["strata"][0]["binless"]["points"][0]["proportions"][3]
        .as_object_mut()
        .unwrap()
        .remove("observed");
    raw["strata"][0]["binless"]["simulated_absent"] = json!(4);
    let summary: CategoricalVpcSummary = typed(raw.clone());
    let figure = categorical_figure(&summary, GroupLayout::Panels);
    renders(&figure);
    // A curve has no point marks.
    assert_eq!(layer_ids(&figure), ["interval", "median", "observed"]);
    assert_eq!(figure.tables[0].rows(), points * 5);
    assert_eq!(
        numbers(&figure, "proportions", "median"),
        proportions(&raw, "median")
    );
    assert!(figure.layers[0]
        .stat
        .algorithm
        .as_deref()
        .unwrap()
        .contains("smoothed proportion in the category at each grid point"));
    assert!(has_note(
        &figure,
        "all: penalized multinomial logit, 8 cubic P-spline coefficients, lambda 0.01, lambda by AIC of 3 candidates over 315 records"
    ));
    assert!(has_note(
        &figure,
        "observed proportion undefined at 1 grid-point categories"
    ));
    assert!(matches!(
        &figure.layers[0].interval.as_ref().unwrap().qualification,
        Qualification::Unqualified { reason } if reason.starts_with("4 simulated values absent")
    ));
    // A lambda given, not chosen, says no candidates.
    let mut one = raw.clone();
    let smoothing = &mut one["strata"][0]["binless"]["smoothing"];
    smoothing["criterion"] = json!([smoothing["criterion"][0].clone()]);
    let figure = categorical_figure(&typed(one), GroupLayout::Panels);
    assert!(has_note(
        &figure,
        "all: penalized multinomial logit, 8 cubic P-spline coefficients, lambda 0.01 over 315 records"
    ));
}

#[test]
fn a_binless_kernel_check_states_its_bandwidth_or_its_method() {
    let raw = json("categorical_counts_kernel.json");
    let figure = categorical_figure(&typed(raw.clone()), GroupLayout::Panels);
    renders(&figure);
    let records = raw["strata"][0]["binless"]["records"].as_u64().unwrap();
    assert!(has_note(
        &figure,
        &format!("all: kernel proportions, Gaussian bandwidth 1.9702 over {records} records")
    ));
    let mut bare = raw;
    bare["strata"][0]["binless"]["smoothing"]
        .as_object_mut()
        .unwrap()
        .remove("bandwidth");
    let figure = categorical_figure(&typed(bare), GroupLayout::Panels);
    assert!(has_note(
        &figure,
        &format!("all: kernel_proportion over {records} records")
    ));
}

/// The observed step function the figure draws for stratum `s`: from (0, 1) through each step
/// to the last time.
fn observed_steps(raw: &serde_json::Value, s: usize) -> Vec<(f64, f64)> {
    let stratum = &raw["strata"][s];
    let mut out = vec![(0.0, 1.0)];
    let curve = stratum["observed_curve"].as_array().unwrap();
    for step in curve {
        out.push((
            step["time"].as_f64().unwrap(),
            step["survival"].as_f64().unwrap(),
        ));
    }
    let end = curve
        .last()
        .map_or(1.0, |s| s["survival"].as_f64().unwrap());
    out.push((stratum["observed_last"].as_f64().unwrap(), end));
    out
}

#[test]
fn a_stratified_kaplan_meier_check_is_a_panel_per_stratum_of_its_own_curves() {
    let raw = json("survival_stratified.json");
    let summary: SurvivalVpcSummary = typed(raw.clone());
    let figure = survival_figure(&summary, GroupLayout::Panels);
    renders(&figure);
    assert_eq!(figure.title, "Kaplan-Meier VPC · T");
    assert_eq!(figure.y.label(), "Survival");
    assert_eq!(layer_ids(&figure), ["interval", "median", "observed"]);
    assert_eq!(geoms(&figure), ["ribbon", "line", "step"]);
    assert_eq!(figure.layers[2].stat.transform, "kaplan_meier");
    // The simulated points, stratum by stratum.
    let mut lower = Vec::new();
    for s in raw["strata"].as_array().unwrap() {
        for p in s["points"].as_array().unwrap() {
            lower.push(p["lower"].as_f64());
        }
    }
    assert_eq!(numbers(&figure, "simulated", "lower"), lower);
    // The observed curves, each from (0, 1) to its last time.
    let expected: Vec<(f64, f64)> = observed_steps(&raw, 0)
        .into_iter()
        .chain(observed_steps(&raw, 1))
        .collect();
    let t = numbers(&figure, "observed", "time");
    let s = numbers(&figure, "observed", "survival");
    let drawn: Vec<(f64, f64)> = t
        .iter()
        .zip(&s)
        .map(|(t, s)| (t.unwrap(), s.unwrap()))
        .collect();
    assert_eq!(drawn, expected);
    let strata = texts(&figure, "observed", "stratum");
    assert_eq!(strata[0].as_deref(), Some("DOSEGRP = 1 mg"));
    assert_eq!(strata.last().unwrap().as_deref(), Some("DOSEGRP = 2 mg"));
    match figure.facet.as_ref().unwrap() {
        Facet::Wrap {
            variables, columns, ..
        } => {
            assert_eq!(variables[0].column, "stratum");
            assert_eq!(*columns, 2);
        }
        other => panic!("{other:?}"),
    }
    assert!(has_note(
        &figure,
        "DOSEGRP = 1 mg: 30 subjects, 25 events, 5 censored"
    ));
    assert!(has_note(
        &figure,
        "DOSEGRP = 2 mg: 30 subjects, 28 events, 2 censored"
    ));
    assert!(has_note(
        &figure,
        "design assumptions: every subject followed for 8 h; no other dropout"
    ));
    assert_eq!(
        figure.layers[0].interval.as_ref().unwrap().qualification,
        Qualification::Qualified
    );
}

#[test]
fn overlaid_kaplan_meier_strata_take_colours_and_absent_values_unqualify() {
    let mut raw = json("survival_stratified.json");
    raw["strata"][1]["simulated_absent"] = json!(5);
    let figure = survival_figure(&typed(raw), GroupLayout::Overlay);
    renders(&figure);
    assert!(figure.facet.is_none());
    assert!(matches!(
        &figure.fill,
        Some(ColorScale::Discrete { levels, .. }) if levels == &["DOSEGRP = 1 mg", "DOSEGRP = 2 mg"]
    ));
    assert!(figure
        .layers
        .iter()
        .all(|l| l.mapping.fill.as_deref() == Some("stratum")));
    assert!(matches!(
        &figure.layers[0].interval.as_ref().unwrap().qualification,
        Qualification::Unqualified { reason } if reason.starts_with("5 simulated values absent")
    ));
}

#[test]
fn an_unstratified_curve_with_no_event_runs_flat_to_its_last_time() {
    let mut raw = json("survival_stratified.json");
    raw["request"].as_object_mut().unwrap().remove("stratify");
    let mut only = raw["strata"][0].clone();
    only["name"] = json!("all");
    only["observed_curve"] = json!([]);
    only["observed_last"] = json!(6.5);
    raw["strata"] = json!([only]);
    let figure = survival_figure(&typed(raw), GroupLayout::Overlay);
    renders(&figure);
    assert!(figure.facet.is_none() && figure.fill.is_none());
    assert_eq!(numbers(&figure, "observed", "time"), [Some(0.0), Some(6.5)]);
    assert_eq!(
        numbers(&figure, "observed", "survival"),
        [Some(1.0), Some(1.0)]
    );
}

/// Each decoded share of a state-occupancy summary in the order the figure writes them: stratum,
/// then bin, then state.
fn decoded_shares(summary: &serde_json::Value) -> Vec<Option<f64>> {
    let mut out = Vec::new();
    for stratum in summary["strata"].as_array().unwrap() {
        for bin in stratum["bins"].as_array().unwrap() {
            for share in bin["shares"].as_array().unwrap() {
                out.push(share["decoded"].as_f64());
            }
        }
    }
    out
}

#[test]
fn a_state_occupancy_check_is_drawn_as_shares_of_visits_with_both_sides_named() {
    let raw = json("occupancy_decoded_viterbi.json");
    let summary: StateOccupancyVpcSummary = typed(raw.clone());
    let figure = state_occupancy_figure(&summary, GroupLayout::Panels);
    renders(&figure);
    assert_eq!(figure.title, "State-occupancy VPC · FEV1");
    assert_eq!(figure.y.label(), "Share of visits in the state");
    assert_eq!(figure.analysis.as_deref(), Some("state_occupancy_vpc"));
    assert_eq!(
        layer_ids(&figure),
        ["interval", "median", "observed", "observed_points"]
    );
    let names: Vec<&str> = figure.layers.iter().map(|l| l.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "decoded, each replicate",
            "decoded, each replicate",
            "decoded from the data",
            "decoded from the data"
        ]
    );
    assert!(figure
        .layers
        .iter()
        .all(|l| l.stat.transform == "state_occupancy_vpc"));
    let interval = figure.layers[0].interval.as_ref().unwrap();
    assert_eq!(
        interval.description,
        "90% interval of the share of visits over 100 replicates, their median dashed"
    );
    assert_eq!(interval.scale.as_deref(), Some("share of visits"));
    assert_eq!(interval.qualification, Qualification::Qualified);
    // A panel per state, labelled as the decoded state, never the chain's endpoint.
    match figure.facet.as_ref().unwrap() {
        Facet::Wrap { variables, .. } => {
            assert_eq!(variables[0].column, "category");
            assert_eq!(variables[0].label, "decoded state");
            assert_eq!(variables[0].levels, ["remission", "exacerbation"]);
        }
        other => panic!("{other:?}"),
    }
    // Six bins of two states: each decoded share is its row's observed value, in order.
    assert_eq!(figure.tables[0].rows(), 12);
    assert_eq!(
        numbers(&figure, "proportions", "observed"),
        decoded_shares(&raw)
    );
    assert!(has_note(
        &figure,
        &format!(
            "design assumptions: {}",
            raw["request"]["design_assumptions"].as_str().unwrap()
        )
    ));
    assert_eq!(
        figure.provenance.objective.as_deref(),
        Some("100 replicates, seed 405")
    );
    assert!(!has_note(&figure, "replicate subjects have no visits"));
}

#[test]
fn drawn_paths_name_their_side_and_every_binning_and_failure_is_carried() {
    let mut raw = json("occupancy_drawn_smoothed.json");
    // An undefined decoded share is said as a share, never as an observed proportion.
    raw["strata"][0]["bins"][2]["shares"][1]
        .as_object_mut()
        .unwrap()
        .remove("decoded");
    raw["failed_replicate_subjects"] = json!([
        {"replicate": 3, "subject": "S07", "reason": "no visits survived the dropout"},
        {"replicate": 9, "subject": "S12", "reason": "no visits survived the dropout"}
    ]);
    let summary: StateOccupancyVpcSummary = typed(raw.clone());
    let figure = state_occupancy_figure(&summary, GroupLayout::Panels);
    renders(&figure);
    assert_eq!(figure.layers[0].name, "drawn, each replicate");
    assert_eq!(figure.layers[2].name, "decoded from the data");
    assert!(has_note(
        &figure,
        "decoded share undefined at 1 bin-categories (fewer than 5 records)"
    ));
    assert!(!has_note(&figure, "observed proportion"));
    assert!(has_note(
        &figure,
        "2 replicate subjects have no visits in a replicate (first: replicate 3 subject S07, \
         no visits survived the dropout)"
    ));
    let observed = numbers(&figure, "proportions", "observed");
    assert_eq!(observed[2 * 2 + 1], None);
    assert_eq!(observed.iter().filter(|v| v.is_none()).count(), 1);
    // Declared edges, distinct x and a binless request are each read; the shares drawn are the
    // summary's own whatever the request's binning.
    for binning in [
        json!({"kind": "edges", "edges": [0.0, 6.0, 12.0, 26.0], "closed": "left"}),
        json!({"kind": "distinct_x", "maximum": 30}),
        json!({
            "kind": "binless",
            "method": {"kind": "kernel_quantile", "bandwidth": {"kind": "silverman"}},
            "grid_points": 20
        }),
    ] {
        let mut edited = raw.clone();
        edited["request"]["binning"] = binning.clone();
        let summary: StateOccupancyVpcSummary = typed(edited);
        let other = state_occupancy_figure(&summary, GroupLayout::Overlay);
        assert_eq!(
            numbers(&other, "proportions", "observed"),
            observed,
            "{binning}"
        );
        assert_eq!(other.layers[0].name, "drawn, each replicate");
    }
}
