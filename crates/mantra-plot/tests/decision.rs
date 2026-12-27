//! The figure of a decision report's candidates (issue #350), held to the report it reads.

use mantra_design::{run_decision, DecisionReport, DecisionRequest};
use mantra_model::{load_model_package, RuntimePolicy};
use mantra_plot::decision::{decision_figure, DecisionView};
use mantra_plot::Figure;
use serde_json::{json, Value};

fn loss(id: &str, level: &str) -> Value {
    json!({"id": id, "role": "objective",
        "scope": {"kind": "dose_tag", "tag": "GROUP", "level": level},
        "statistic": {"kind": "target_loss", "error": "log_ratio", "target": 12.0,
            "reduction": "rmse",
            "metric": {"target": {"endpoint": "DV"},
                "trajectory": {"kind": "continuous_prediction",
                    "window": {"start": 0.0, "end": 12.0}, "event_side": "after"},
                "metric": {"kind": "integral"}}}})
}

/// Doses of 5 to 100 mg under a cap on the highest exposure, a reference dose and a choice.
fn report(strategy: Value, combination: &str) -> DecisionReport {
    let root = format!(
        "{}/../../validation/decision/fixtures",
        env!("CARGO_MANIFEST_DIR")
    );
    let package =
        load_model_package(&std::fs::read(format!("{root}/decision_oral.model.json")).unwrap())
            .unwrap()
            .package;
    let events = mantra_data::load_event_document(
        &std::fs::read(format!("{root}/decision_oral.events.json")).unwrap(),
    )
    .unwrap()
    .document;
    let mut heavy = loss("heavy", "HEAVY");
    if combination != "pareto" {
        heavy["role"] = json!("report");
    }
    let mut cap = loss("cap", "LIGHT");
    cap["role"] = json!("hard_constraint");
    cap["relation"] = json!("<=");
    cap["bound"] = json!(1.5);
    let domain = if strategy["kind"] == "enumerate" {
        json!({"kind": "discrete", "values": [5.0, 10.0, 20.0, 40.0, 80.0, 400.0]})
    } else {
        json!({"kind": "continuous", "lower": 1.0, "upper": 500.0, "initial": 30.0})
    };
    let request: DecisionRequest = serde_json::from_value(json!({
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [{"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
                       "domain": domain, "unit": "mg"}],
        "criteria": [loss("light", "LIGHT"), heavy, cap],
        "combination": {"kind": combination}, "strategy": strategy}))
    .unwrap();
    run_decision(
        &package.compile().unwrap(),
        &events,
        &request,
        &RuntimePolicy::default(),
        &package.semantic_hash().unwrap(),
    )
    .unwrap()
}

fn searched() -> DecisionReport {
    report(
        json!({"kind": "pareto_optimize",
            "algorithm": {"kind": "epsilon_constraint", "primary_objective": "light",
                          "caps_per_objective": 4},
            "selection": {"kind": "no_worse_than_reference", "reference": {"dose": [60.0]}}}),
        "pareto",
    )
}

fn column(figure: &Figure, layer: &str, name: &str) -> Vec<f64> {
    let layer = figure.layers.iter().find(|l| l.name == layer).unwrap();
    let table = figure
        .tables
        .iter()
        .find(|t| Some(&t.id) == layer.table.as_ref())
        .unwrap();
    let values = &table.column(name).unwrap().values;
    (0..values.len())
        .map(|r| values.number_at(r).unwrap())
        .collect()
}

#[test]
fn every_candidate_is_drawn_once_under_the_status_the_report_gives_it() {
    let report = report(json!({"kind": "enumerate"}), "pareto");
    let view = DecisionView::Objectives {
        x: "light".into(),
        y: "heavy".into(),
    };
    let figure = decision_figure("t", &report, &view).unwrap();
    let mut drawn = Vec::new();
    for layer in &figure.layers {
        for index in column(&figure, &layer.name, "candidate") {
            drawn.push(index as usize);
            let c = &report.candidates[index as usize];
            let expected = if !c.feasible {
                "violates a hard constraint"
            } else if report.selection.front.contains(&c.index) {
                "nondominated"
            } else {
                "dominated"
            };
            assert_eq!(layer.name, expected);
        }
    }
    drawn.sort_unstable();
    assert_eq!(drawn, (0..report.candidates.len()).collect::<Vec<_>>());
    let of = |k: usize| -> Vec<f64> {
        report
            .selection
            .front
            .iter()
            .map(|i| report.candidates[*i].criteria[k].value.unwrap())
            .collect()
    };
    let sorted = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v
    };
    assert_eq!(sorted(column(&figure, "nondominated", "x")), sorted(of(0)));
    assert_eq!(sorted(column(&figure, "nondominated", "y")), sorted(of(1)));
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
}

#[test]
fn a_choice_and_its_reference_are_marks_of_their_own() {
    let report = searched();
    let choice = report
        .pareto_search
        .as_ref()
        .unwrap()
        .choice
        .as_ref()
        .unwrap();
    let objectives = DecisionView::Objectives {
        x: "light".into(),
        y: "heavy".into(),
    };
    let figure = decision_figure("t", &report, &objectives).unwrap();
    assert_eq!(
        column(&figure, "chosen", "candidate"),
        [choice.selected.unwrap() as f64]
    );
    let scored = choice.reference.as_ref().unwrap();
    assert_eq!(
        column(&figure, "reference regimen", "x"),
        [scored.criteria[0].value.unwrap()]
    );
    assert!(figure.notes.iter().any(|n| n.contains("approximation")));

    // A panel per objective over the dose.
    let decisions = DecisionView::Decisions {
        coordinate: "dose".into(),
    };
    let figure = decision_figure("t", &report, &decisions).unwrap();
    let doses = column(&figure, "nondominated", "x");
    assert_eq!(doses.len(), 2 * report.selection.front.len());
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );

    // Over the archive every objective runs from 0 to 1.
    let figure = decision_figure("t", &report, &DecisionView::Parallel).unwrap();
    let shares = column(&figure, "nondominated", "share");
    let extreme = |f: fn(f64, f64) -> f64, from| shares.iter().copied().fold(from, f);
    assert_eq!(extreme(f64::min, 1.0), 0.0);
    assert_eq!(extreme(f64::max, 0.0), 1.0);
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
}

#[test]
fn a_report_or_axis_it_cannot_draw_is_refused_by_name() {
    let single = report(json!({"kind": "optimize"}), "constrained_objective");
    let refused = decision_figure("t", &single, &DecisionView::Parallel).unwrap_err();
    assert!(refused.contains("`combination` is `pareto`"), "{refused}");
    let archive = searched();
    let view = |x: &str, y: &str| DecisionView::Objectives {
        x: x.into(),
        y: y.into(),
    };
    let refused = decision_figure("t", &archive, &view("light", "cap")).unwrap_err();
    assert!(
        refused.contains("no objective `cap` (it has light, heavy)"),
        "{refused}"
    );
    assert!(decision_figure("t", &archive, &view("light", "light")).is_err());
    for coordinate in ["interval", "dose[3]", "dose[x]"] {
        let view = DecisionView::Decisions {
            coordinate: coordinate.into(),
        };
        assert!(
            decision_figure("t", &archive, &view).is_err(),
            "{coordinate}"
        );
    }
}

/// A candidate the report could not evaluate is drawn nowhere and named with its reason, and a
/// report with nothing to draw is refused.
#[test]
fn a_candidate_with_no_value_is_named_and_never_drawn() {
    let mut report = report(json!({"kind": "enumerate"}), "pareto");
    let view = DecisionView::Objectives {
        x: "light".into(),
        y: "heavy".into(),
    };
    let total = report.candidates.len();
    let k = (0..total)
        .find(|k| !report.selection.front.contains(k))
        .unwrap();
    let lose = |candidate: &mut mantra_design::CandidateResult| {
        candidate.status = mantra_design::CandidateStatus::Failed;
        candidate.failure = Some("the solve failed".into());
        for criterion in &mut candidate.criteria {
            criterion.value = None;
        }
    };
    lose(&mut report.candidates[k]);
    let figure = decision_figure("t", &report, &view).unwrap();
    for layer in &figure.layers {
        assert!(!column(&figure, &layer.name, "candidate").contains(&(k as f64)));
    }
    let said = |words: &str| figure.notes.iter().any(|n| n.contains(words));
    assert!(
        said(&format!(
            "1 failed with no value to draw; the first, candidate {k}: the solve failed"
        )),
        "{:?}",
        figure.notes
    );
    assert!(said("1 failed"), "{:?}", figure.notes);

    report.candidates.iter_mut().for_each(lose);
    let refused = decision_figure("t", &report, &view).unwrap_err();
    assert!(
        refused.contains(&format!("none of the {total} candidates has a value")),
        "{refused}"
    );
    report.selection.front.clear();
    let refused = decision_figure("t", &report, &DecisionView::Parallel).unwrap_err();
    assert!(refused.contains("the archive has no member"), "{refused}");
}
