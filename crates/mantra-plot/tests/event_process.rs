//! The event-process VPC figure (issue #401) from frozen summaries: every mark is the summary's
//! own number, a cause or a stratum is a panel of its own (or a colour), and assessed events give
//! two bounds and no median.

#[path = "support/predictive.rs"]
mod predictive;

use mantra_plot::event_process::event_process_figure;
use mantra_plot::{ColorScale, Facet, GroupLayout};
use predictive::{geoms, has_note, json, layer_ids, numbers, renders, texts, typed};
use serde_json::{json, Value};

fn curves(raw: &Value) -> Vec<&Value> {
    raw["strata"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|s| s["curves"].as_array().unwrap())
        .collect()
}

/// Every simulated point's `field`, curve by curve.
fn points(raw: &Value, field: &str) -> Vec<Option<f64>> {
    curves(raw)
        .into_iter()
        .flat_map(|c| c["points"].as_array().unwrap())
        .map(|p| p[field].as_f64())
        .collect()
}

#[test]
fn a_mean_count_starts_at_zero_and_is_drawn_to_the_end_of_follow_up() {
    let raw = json("event_process_recurrent_gap.json");
    let figure = event_process_figure(&typed(raw.clone()), GroupLayout::Panels);
    renders(&figure);
    assert_eq!(figure.title, "Event-process VPC · EVENT");
    assert_eq!(figure.y.label(), "Mean cumulative count");
    assert_eq!(figure.x.unit(), Some("h"));
    assert_eq!(layer_ids(&figure), ["interval", "median", "observed"]);
    assert_eq!(geoms(&figure), ["ribbon", "line", "step"]);
    assert!(figure.facet.is_none());
    for field in ["lower", "median", "upper"] {
        assert_eq!(numbers(&figure, "simulated", field), points(&raw, field));
    }
    let steps = curves(&raw)[0]["observed_steps"].as_array().unwrap();
    let mut time = vec![Some(0.0)];
    let mut value = vec![Some(0.0)];
    time.extend(steps.iter().map(|s| s["time"].as_f64()));
    value.extend(steps.iter().map(|s| s["value"].as_f64()));
    time.push(raw["strata"][0]["observed_last"].as_f64());
    value.push(*value.last().unwrap());
    assert_eq!(numbers(&figure, "observed", "time"), time);
    assert_eq!(numbers(&figure, "observed", "value"), value);
    assert!(has_note(&figure, "all: 150 subjects, 428 events"));
}

#[test]
fn each_competing_cause_is_a_panel_and_strata_add_rows_or_colours() {
    let raw = json("event_process_causes.json");
    let figure = event_process_figure(&typed(raw.clone()), GroupLayout::Panels);
    renders(&figure);
    assert_eq!(figure.y.label(), "Cumulative incidence");
    let Some(Facet::Wrap { variables, .. }) = &figure.facet else {
        panic!("{:?}", figure.facet)
    };
    assert_eq!(variables[0].levels, ["background", "drug"]);
    assert_eq!(
        numbers(&figure, "simulated", "median"),
        points(&raw, "median")
    );
    let causes = texts(&figure, "simulated", "cause");
    assert_eq!(causes[0].as_deref(), Some("background"));
    assert_eq!(causes.last().unwrap().as_deref(), Some("drug"));

    // Two strata, the second with a replicate-subject absent.
    let mut two = raw.clone();
    let mut second = raw["strata"][0].clone();
    two["strata"][0]["name"] = json!("ARM = a");
    second["name"] = json!("ARM = b");
    second["simulated_absent"] = json!(3);
    two["strata"].as_array_mut().unwrap().push(second);
    two["request"]["stratify"] = json!({"covariate": "ARM"});
    let panels = event_process_figure(&typed(two.clone()), GroupLayout::Panels);
    renders(&panels);
    let Some(Facet::Grid { rows, cols, .. }) = &panels.facet else {
        panic!("{:?}", panels.facet)
    };
    assert_eq!(rows.as_ref().unwrap().levels, ["ARM = a", "ARM = b"]);
    assert_eq!(cols.as_ref().unwrap().column, "cause");
    let overlay = event_process_figure(&typed(two.clone()), GroupLayout::Overlay);
    renders(&overlay);
    assert!(
        matches!(&overlay.facet, Some(Facet::Wrap { variables, .. }) if variables[0].column == "cause")
    );
    assert!(
        matches!(&overlay.fill, Some(ColorScale::Discrete { label, levels })
        if label == "ARM" && levels.len() == 2)
    );
    let interval = |f: &mantra_plot::Figure| {
        format!("{:?}", f.layers[0].interval.as_ref().unwrap().qualification)
    };
    assert_ne!(interval(&panels), interval(&figure), "the absent are said");

    // Strata of a single curve are panels of their own.
    let mut one = json("event_process_recurrent_gap.json");
    let mut second = one["strata"][0].clone();
    second["name"] = json!("other");
    one["strata"].as_array_mut().unwrap().push(second);
    one["request"]["stratify"] = json!({"covariate": "ARM"});
    let figure = event_process_figure(&typed(one), GroupLayout::Panels);
    renders(&figure);
    assert!(
        matches!(&figure.facet, Some(Facet::Wrap { variables, .. }) if variables[0].column == "stratum")
    );
}

#[test]
fn assessed_events_give_the_two_bounds_of_the_estimate_and_no_median() {
    let raw = json("event_process_assessed.json");
    let figure = event_process_figure(&typed(raw.clone()), GroupLayout::Panels);
    renders(&figure);
    assert_eq!(layer_ids(&figure), ["interval", "observed"]);
    // Each interval's mass leaves the lower bound where it may first have happened and the upper
    // bound where it must have.
    let intervals = curves(&raw)[0]["observed_intervals"].as_array().unwrap();
    let last = raw["strata"][0]["observed_last"].as_f64().unwrap();
    let mut expected = Vec::new();
    for end in ["after", "by"] {
        let mut left = 1.0;
        expected.push((0.0, 1.0));
        for i in intervals {
            let Some(t) = i[end].as_f64().filter(|t| *t <= last) else {
                continue;
            };
            left -= i["mass"].as_f64().unwrap();
            expected.push((t, f64::max(left, 0.0)));
        }
        expected.push((last, f64::max(left, 0.0)));
    }
    let drawn: Vec<(f64, f64)> = numbers(&figure, "observed", "time")
        .into_iter()
        .zip(numbers(&figure, "observed", "value"))
        .map(|(t, v)| (t.unwrap(), v.unwrap()))
        .collect();
    assert_eq!(drawn, expected);
    let groups = texts(&figure, "observed", "group");
    assert_ne!(groups.first(), groups.last(), "two step functions");
}
