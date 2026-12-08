//! Covariate search figures (issue #380). Each source lowers to the same evidence: a stepwise
//! candidate's status follows its phase's rule (forward: at least its threshold; backward: less
//! than it), a screened candidate's statistic is `-log10` of its gate's p-value, and a candidate
//! with no statistic is named, never drawn. A penalty path and a projection path draw what was
//! solved or scored and name the rest.

use mantra_plot::covariate_search::{
    lasso_figure, projpred_figure, screening_evidence, search_evidence, search_figure,
    stepwise_evidence, Candidate, CandidateStatus, SearchEvidence, SearchView, Step,
};
use mantra_plot::*;
use mantra_postre::methods::{LassoReport, StepwiseReport};
use mantra_postre::projpred::ProjpredReport;
use mantra_screening::covariate_score::report::{
    CandidateOutcome, CovariateScreeningReport, GateDecision,
};
use mantra_screening::covariate_search::search::CovariateSearchReport;
use serde_json::{json, Value};

fn near(found: Option<f64>, expected: f64) {
    let found = found.unwrap_or_else(|| panic!("no value where {expected} was expected"));
    assert!((found - expected).abs() < 1e-12, "{found} vs {expected}");
}

fn numbers(figure: &Figure, table: &str, column: &str) -> Vec<Option<f64>> {
    let table = figure
        .table(table)
        .unwrap_or_else(|| panic!("no table {table}"));
    let values = &table.column(column).expect("the column").values;
    (0..table.rows()).map(|r| values.number_at(r)).collect()
}

fn texts(figure: &Figure, table: &str, column: &str) -> Vec<String> {
    let table = figure
        .table(table)
        .unwrap_or_else(|| panic!("no table {table}"));
    let values = &table.column(column).expect("the column").values;
    (0..table.rows())
        .map(|r| values.text_at(r).unwrap_or("").to_string())
        .collect()
}

fn reference(figure: &Figure, name: &str) -> Option<ReferenceLine> {
    figure.layers.iter().find_map(|l| match &l.geom {
        Geom::Reference { line } if l.name == name => Some(line.clone()),
        _ => None,
    })
}

fn limits(scale: &Scale) -> Option<[f64; 2]> {
    match scale {
        Scale::Continuous { limits, .. } => *limits,
        _ => None,
    }
}

fn point_layers(figure: &Figure) -> Vec<&str> {
    figure
        .layers
        .iter()
        .filter(|l| matches!(l.geom, Geom::Point))
        .map(|l| l.name.as_str())
        .collect()
}

fn has_note(figure: &Figure, text: &str) {
    assert!(
        figure.notes.iter().any(|n| n.contains(text)),
        "no note with `{text}` among {:#?}",
        figure.notes
    );
}

fn stepwise_candidate(change: &str, delta: Option<f64>, threshold: f64) -> Value {
    let mut c = json!({
        "change": change,
        "structure": format!("base+{change}"),
        "df": 1,
        "threshold": threshold,
    });
    if let Some(delta) = delta {
        c["delta_ofv"] = json!(delta);
    }
    c
}

fn dictionary() -> Value {
    json!({"groups": [], "refused": []})
}

/// A forward step, a backward step and a retest step that fitted nothing.
fn stepwise_report() -> StepwiseReport {
    let mut chosen = stepwise_candidate("CL~WT", Some(13.8), 3.84);
    chosen["delta_standard_error"] = json!(1.5);
    let mut failed = stepwise_candidate("V~SEX", Some(9.0), 3.84);
    failed["failure"] = json!("singular");
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-stepwise/v1alpha1",
        "maturity": "research",
        "bank_digest": "d",
        "objective": "ImportanceRecycledMarginalContinuous",
        "request": {},
        "steps": [
            {
                "phase": "forward",
                "from": "base",
                "candidates": [
                    chosen,
                    stepwise_candidate("V~WT", Some(5.0), 3.84),
                    stepwise_candidate("CL~AGE", Some(0.2), 3.84),
                    failed,
                    stepwise_candidate("KA~WT", None, 3.84),
                ],
                "chosen": "CL~WT",
                "stashed": ["KA~AGE"],
            },
            {
                "phase": "backward",
                "from": "base+CL~WT+V~WT",
                "candidates": [
                    stepwise_candidate("CL~WT", Some(12.0), 6.63),
                    stepwise_candidate("V~WT", Some(1.0), 6.63),
                    stepwise_candidate("CL~AGE", Some(2.0), 6.63),
                ],
                "chosen": "V~WT",
            },
            {"phase": "forward_retest", "from": "base+CL~WT", "candidates": []},
        ],
        "selected": "base+CL~WT",
        "selected_groups": ["CL~WT"],
        "coefficient_labels": ["CL~WT:linear"],
        "fits": 9,
        "failed_fits": 2,
        "dictionary": dictionary(),
        "note": "n",
    }))
    .expect("a stepwise report")
}

#[test]
fn a_stepwise_candidate_is_read_by_its_phases_rule() {
    let evidence = stepwise_evidence(&stepwise_report());
    assert_eq!(evidence.method, "stepwise");
    assert_eq!(evidence.objective, "ImportanceRecycledMarginalContinuous");
    assert_eq!(evidence.deferred, "stashed by the scope reduction");
    let labels: Vec<&str> = evidence.steps.iter().map(|s| s.label.as_str()).collect();
    assert_eq!(labels, ["1 forward", "2 backward", "3 forward retest"]);
    let statuses = |step: usize| -> Vec<CandidateStatus> {
        evidence.steps[step]
            .candidates
            .iter()
            .map(|c| c.status)
            .collect()
    };
    // Forward: at or above the threshold is eligible; a failure or a missing change is failed.
    assert_eq!(
        statuses(0),
        [
            CandidateStatus::Chosen,
            CandidateStatus::Eligible,
            CandidateStatus::NotPassed,
            CandidateStatus::Failed,
            CandidateStatus::Failed,
        ]
    );
    // Backward: a removal that raises the objective by its threshold or more is not eligible.
    assert_eq!(
        statuses(1),
        [
            CandidateStatus::NotPassed,
            CandidateStatus::Chosen,
            CandidateStatus::Eligible,
        ]
    );
    assert!(evidence.steps[2].candidates.is_empty());
    let first = &evidence.steps[0].candidates;
    assert_eq!(first[0].statistic, Some(13.8));
    assert_eq!(first[0].standard_error, Some(1.5));
    assert_eq!(first[0].threshold, Some(3.84));
    // A failed fit has no statistic even where the report carries a number for it.
    assert_eq!(first[3].statistic, None);
    assert_eq!(first[3].reason.as_deref(), Some("singular"));
    assert_eq!(first[4].statistic, None);
    assert_eq!(first[4].reason, None);
    assert_eq!(evidence.steps[0].deferred, ["KA~AGE"]);
    assert!(evidence.steps[1].deferred.is_empty());
    assert_eq!(
        evidence.notes[0],
        "9 distinct structures fitted, 2 with no fit"
    );
    assert_eq!(evidence.notes.last().unwrap(), "selected: base+CL~WT");

    let mut unselected = stepwise_report();
    unselected.selected = None;
    unselected.failure = Some("the starting structure has no fit".into());
    let evidence = stepwise_evidence(&unselected);
    assert_eq!(
        evidence.notes.last().unwrap(),
        "no structure selected: the starting structure has no fit"
    );
    unselected.failure = None;
    assert_eq!(
        stepwise_evidence(&unselected).notes.last().unwrap(),
        "no structure selected"
    );
}

#[test]
fn a_stepwise_path_draws_each_status_once_with_its_monte_carlo_error() {
    let evidence = stepwise_evidence(&stepwise_report());
    let path = search_figure("s", &evidence, SearchView::Path).unwrap();
    assert_eq!(
        point_layers(&path),
        [
            "chosen",
            "met its threshold, not chosen",
            "did not meet its threshold"
        ]
    );
    // The chosen candidates of both steps, in step order; only the first has an error.
    assert_eq!(texts(&path, "status0", "change"), ["CL~WT", "V~WT"]);
    assert_eq!(texts(&path, "status0", "step"), ["1 forward", "2 backward"]);
    assert_eq!(numbers(&path, "status0", "value"), [Some(13.8), Some(1.0)]);
    let lower = numbers(&path, "status0", "lower");
    let upper = numbers(&path, "status0", "upper");
    near(lower[0], 12.3);
    near(upper[0], 15.3);
    assert_eq!((lower[1], upper[1]), (None, None));
    let chosen = path.layer("status0").unwrap();
    assert_eq!(chosen.mapping.x.as_deref(), Some("step"));
    assert_eq!(chosen.mapping.y.as_deref(), Some("value"));
    assert_eq!(chosen.mapping.ymin.as_deref(), Some("lower"));
    assert_eq!(chosen.mapping.ymax.as_deref(), Some("upper"));
    let interval = chosen.interval.as_ref().expect("the error's definition");
    assert!(
        interval.description.contains("Monte Carlo standard error"),
        "{}",
        interval.description
    );
    assert_eq!(
        interval.source.as_deref(),
        Some("ImportanceRecycledMarginalContinuous backend")
    );
    // A status with no error among its candidates has neither bounds nor an interval.
    let eligible = path.layer("status1").unwrap();
    assert!(eligible.interval.is_none());
    assert!(eligible.mapping.ymin.is_none());
    assert!(path.table("status1").unwrap().column("lower").is_none());
    assert_eq!(texts(&path, "status1", "change"), ["V~WT", "CL~AGE"]);
    assert_eq!(texts(&path, "status2", "change"), ["CL~AGE", "CL~WT"]);
    // The step that fitted nothing has no column.
    match &path.x {
        Scale::Discrete { levels, .. } => assert_eq!(levels, &["1 forward", "2 backward"]),
        other => panic!("{other:?}"),
    }
    has_note(&path, "1 forward: chose CL~WT");
    has_note(&path, "2 backward: chose V~WT");
    has_note(
        &path,
        "1 forward: no statistic for V~SEX (failed: singular); KA~WT (failed)",
    );
    has_note(&path, "1 forward: stashed by the scope reduction: KA~AGE");
    has_note(&path, "steps that fitted no candidate: 3 forward retest");
    has_note(&path, "thresholds differ by candidate (3.84, 6.63)");
    has_note(&path, "stepwise on ImportanceRecycledMarginalContinuous");
    assert!(path.table("thresholds").is_none());
    assert!(path.problems(&[]).is_empty(), "{:?}", path.problems(&[]));

    let rows = search_figure("s", &evidence, SearchView::Candidates).unwrap();
    let chosen = rows.layer("status0").unwrap();
    assert_eq!(chosen.mapping.y.as_deref(), Some("candidate"));
    assert_eq!(chosen.mapping.x.as_deref(), Some("value"));
    assert_eq!(chosen.mapping.xmin.as_deref(), Some("lower"));
    assert_eq!(chosen.mapping.xmax.as_deref(), Some("upper"));
    assert!(chosen.mapping.ymin.is_none());
    // Every drawn candidate's threshold on its own row, in step order.
    assert_eq!(
        numbers(&rows, "thresholds", "value"),
        [
            Some(3.84),
            Some(3.84),
            Some(3.84),
            Some(6.63),
            Some(6.63),
            Some(6.63)
        ]
    );
    let ticks = rows.layer("thresholds").unwrap();
    assert!(matches!(ticks.geom, Geom::Tick));
    assert!(ticks.mapping.xmin.is_none());
    match &rows.facet {
        Some(Facet::Wrap {
            variables, columns, ..
        }) => {
            assert_eq!(variables[0].column, "step");
            assert_eq!(variables[0].levels, ["1 forward", "2 backward"]);
            assert_eq!(*columns, 2);
        }
        other => panic!("{other:?}"),
    }
    // The candidates in first-drawn order, each once.
    match &rows.y {
        Scale::Discrete { levels, .. } => assert_eq!(levels, &["CL~WT", "V~WT", "CL~AGE"]),
        other => panic!("{other:?}"),
    }
    assert!(!rows.notes.iter().any(|n| n.contains("chose")));
    assert!(rows.problems(&[]).is_empty(), "{:?}", rows.problems(&[]));
}

#[test]
fn one_threshold_is_a_line_on_an_axis_that_spans_the_errors() {
    let candidate = |label: &str, value: f64, error: Option<f64>, status| Candidate {
        label: label.into(),
        statistic: Some(value),
        threshold: Some(3.84),
        standard_error: error,
        status,
        reason: None,
    };
    let evidence = SearchEvidence {
        method: "cossac".into(),
        objective: "StochasticApproximationEm".into(),
        statistic: "change in 2 x the objective".into(),
        deferred: "not queued".into(),
        steps: vec![Step {
            label: "1 forward".into(),
            candidates: vec![
                candidate("CL~WT", 5.0, Some(2.0), CandidateStatus::Chosen),
                candidate("V~WT", 1.0, None, CandidateStatus::NotPassed),
            ],
            deferred: Vec::new(),
        }],
        notes: Vec::new(),
    };
    // Low is the smallest statistic (1), high the largest statistic plus its error (7).
    let path = search_figure("s", &evidence, SearchView::Path).unwrap();
    assert_eq!(
        reference(&path, "threshold"),
        Some(ReferenceLine::Horizontal { y: 3.84 })
    );
    let found = limits(&path.y).expect("limits on the value axis");
    near(Some(found[0]), 0.7);
    near(Some(found[1]), 7.3);
    assert_eq!(limits(&path.x), None);
    has_note(
        &path,
        "line: the threshold every candidate was read against, 3.84",
    );
    let rows = search_figure("s", &evidence, SearchView::Candidates).unwrap();
    assert_eq!(
        reference(&rows, "threshold"),
        Some(ReferenceLine::Vertical { x: 3.84 })
    );
    let found = limits(&rows.x).expect("limits on the value axis");
    near(Some(found[0]), 0.7);
    near(Some(found[1]), 7.3);
    // One step: no panel, the step named.
    assert!(rows.facet.is_none());
    has_note(&rows, "step: 1 forward");
    assert!(rows.table("thresholds").is_none());
}

fn search_report() -> CovariateSearchReport {
    serde_json::from_value(json!({
        "schema_version": "mantra.covariate-search/v1alpha1",
        "method": "cossac_like",
        "objective": "LaplaceContinuous",
        "request": {"method": "cossac_like", "seed": 3},
        "steps": [
            {
                "iteration": 1,
                "phase": "forward",
                "from": "base",
                "tests": [
                    {"group": "CL~WT", "statistic": 9.0, "df": [1, 20], "p_value": 0.007, "queued": true},
                    {"group": "V~AGE", "statistic": 0.1, "df": [1, 20], "p_value": 0.75, "queued": false},
                    {"group": "KA~SEX", "queued": false},
                ],
                "candidates": [stepwise_candidate("CL~WT", Some(7.5), 3.84)],
                "chosen": "CL~WT",
            },
            {
                "iteration": 2,
                "phase": "backward",
                "from": "base+CL~WT",
                "candidates": [stepwise_candidate("CL~WT", Some(7.5), 6.63)],
            },
        ],
        "stop": "no_candidate_queued",
        "selected_groups": [],
        "coefficient_labels": [],
        "failure": "the base model has no fit",
        "fits": 2,
        "failed_fits": 1,
        "dictionary": dictionary(),
        "note": "n",
    }))
    .expect("a search report")
}

#[test]
fn a_structure_search_names_its_unqueued_groups_and_why_it_selected_nothing() {
    let report = search_report();
    let evidence = search_evidence(&report);
    assert_eq!(evidence.method, "cossac_like");
    assert_eq!(evidence.steps[0].label, "1 forward");
    assert_eq!(evidence.steps[1].label, "2 backward");
    // The groups a test did not queue, in the tests' order; the queued one is a candidate.
    assert_eq!(evidence.steps[0].deferred, ["V~AGE", "KA~SEX"]);
    assert_eq!(
        evidence.steps[0].candidates[0].status,
        CandidateStatus::Chosen
    );
    // Not chosen backward, and its removal costs more than the threshold.
    assert_eq!(
        evidence.steps[1].candidates[0].status,
        CandidateStatus::NotPassed
    );
    assert_eq!(
        evidence.notes,
        [
            "2 distinct structures fitted, 1 with no fit",
            "forward: a candidate meets its threshold where adding it lowers 2 x the objective by at least that much; backward: where removing it raises it by less",
            "stop: no_candidate_queued",
            "no structure selected: the base model has no fit",
        ]
    );
    let figure = search_figure("s", &evidence, SearchView::Path).unwrap();
    has_note(
        &figure,
        "1 forward: not queued by the test on the conditional samples: V~AGE, KA~SEX",
    );
    let mut selected = report;
    selected.failure = None;
    selected.selected = Some("base+CL~WT".into());
    assert_eq!(
        search_evidence(&selected).notes.last().unwrap(),
        "selected: base+CL~WT"
    );
}

fn screening_report() -> CovariateScreeningReport {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/screening/wt_covariates.covariate-screening-report.json"
    );
    serde_json::from_slice(&std::fs::read(path).unwrap()).expect("the committed screening report")
}

#[test]
fn a_screen_is_one_step_of_gate_p_values_against_the_gates_alpha() {
    let report = screening_report();
    let evidence = screening_evidence(&report);
    assert_eq!(evidence.method, "score screen");
    assert_eq!(evidence.objective, "LaplaceContinuous");
    assert_eq!(evidence.steps.len(), 1);
    let candidates = &evidence.steps[0].candidates;
    let ids: Vec<&str> = candidates.iter().map(|c| c.label.as_str()).collect();
    assert_eq!(
        ids,
        [
            "CL_i~WT:linear-log",
            "CL_i~WT:fp(0.5)",
            "CL_i~WT:rcs3-log",
            "V_i~WT:linear-log"
        ]
    );
    let statuses: Vec<CandidateStatus> = candidates.iter().map(|c| c.status).collect();
    assert_eq!(
        statuses,
        [
            CandidateStatus::Chosen,
            CandidateStatus::Chosen,
            CandidateStatus::Chosen,
            CandidateStatus::NotPassed
        ]
    );
    // The multiplicity-adjusted p-value, not the raw one.
    near(
        candidates[0].statistic,
        -mantra_types::math::log10(0.0023091616004425677),
    );
    near(
        candidates[3].statistic,
        -mantra_types::math::log10(0.759503862469237),
    );
    for c in candidates {
        near(c.threshold, -mantra_types::math::log10(0.05));
        assert_eq!(c.standard_error, None);
    }
    assert!(
        evidence.notes[0].contains("alpha 0.05"),
        "{:?}",
        evidence.notes
    );
    assert!(
        evidence.notes[0]
            .contains("over 4 declared candidates; reference chi_square_first_order_asymptotic"),
        "{:?}",
        evidence.notes
    );
    assert_eq!(
        evidence.notes[1],
        "4 declared: 0 refused, 0 failed, 4 evaluated (4 qualified, 0 unqualified); 3 passed, 1 not passed, 0 not decided"
    );
    // One alpha: a line, the passed candidates above it and the other below.
    let figure = search_figure("screen", &evidence, SearchView::Path).unwrap();
    assert_eq!(
        point_layers(&figure),
        ["chosen", "did not meet its threshold"]
    );
    let line = match reference(&figure, "threshold") {
        Some(ReferenceLine::Horizontal { y }) => y,
        other => panic!("{other:?}"),
    };
    near(Some(line), -mantra_types::math::log10(0.05));
    assert!(numbers(&figure, "status0", "value")
        .iter()
        .all(|v| v.unwrap() > line));
    assert!(numbers(&figure, "status2", "value")
        .iter()
        .all(|v| v.unwrap() < line));
}

#[test]
fn a_screened_candidate_the_gate_did_not_decide_keeps_its_own_status() {
    let mut report = screening_report();
    // Refused before evaluation: no p-value.
    report.candidates[1].outcome = CandidateOutcome::Refused;
    report.candidates[1].gate.p_value = None;
    report.candidates[1].gate.adjusted_p_value = None;
    report.candidates[1].gate.decision = GateDecision::NotDecided;
    // Failed in evaluation, whatever its gate says.
    report.candidates[2].outcome = CandidateOutcome::EvaluationFailed;
    report.candidates[2].error = Some("subject 7 has no mode".into());
    report.candidates[2].gate.p_value = None;
    report.candidates[2].gate.adjusted_p_value = None;
    // Evaluated and unqualified: the raw p-value is what it has.
    report.candidates[3].gate.decision = GateDecision::NotDecided;
    report.candidates[3].gate.adjusted_p_value = None;
    report.candidates[3].gate.p_value = Some(0.01);
    report.candidates[3].unqualified_because =
        vec!["null direction".into(), "flagged subjects".into()];
    // A p-value of zero has no logarithm: no statistic, never an infinite one.
    let mut zero = report.candidates[0].clone();
    zero.id = "KA_i~WT:linear-log".into();
    zero.gate.adjusted_p_value = Some(0.0);
    report.candidates.push(zero);

    let evidence = screening_evidence(&report);
    let c = &evidence.steps[0].candidates;
    assert_eq!(c[0].status, CandidateStatus::Chosen);
    assert_eq!(c[1].status, CandidateStatus::Refused);
    assert_eq!((c[1].statistic, c[1].reason.clone()), (None, None));
    assert_eq!(c[2].status, CandidateStatus::Failed);
    assert_eq!(c[2].statistic, None);
    assert_eq!(c[2].reason.as_deref(), Some("subject 7 has no mode"));
    assert_eq!(c[3].status, CandidateStatus::Unqualified);
    near(c[3].statistic, 2.0);
    assert_eq!(
        c[3].reason.as_deref(),
        Some("null direction; flagged subjects")
    );
    assert_eq!(c[4].status, CandidateStatus::Chosen);
    assert_eq!(c[4].statistic, None);

    let figure = search_figure("screen", &evidence, SearchView::Candidates).unwrap();
    assert_eq!(point_layers(&figure), ["chosen", "unqualified"]);
    assert_eq!(texts(&figure, "status0", "change"), ["CL_i~WT:linear-log"]);
    assert_eq!(texts(&figure, "status3", "change"), ["V_i~WT:linear-log"]);
    has_note(
        &figure,
        "score test at the fitted null: no statistic for CL_i~WT:fp(0.5) (refused); CL_i~WT:rcs3-log (failed: subject 7 has no mode); KA_i~WT:linear-log (chosen)",
    );
    has_note(&figure, "step: score test at the fitted null");

    // Nothing with a statistic: refused by name, with the counts.
    for candidate in &mut report.candidates {
        candidate.gate.p_value = None;
        candidate.gate.adjusted_p_value = None;
    }
    let refused =
        search_figure("screen", &screening_evidence(&report), SearchView::Path).unwrap_err();
    assert_eq!(
        refused,
        "insufficient inputs: the score screen report has no candidate with a statistic (1 steps, 5 candidates)"
    );
}

fn lasso_point(lambda: f64, coefficients: [f64; 2]) -> Value {
    json!({
        "lambda": lambda,
        "point": {
            "lambda": lambda,
            "coefficients": coefficients,
            "active_groups": [],
            "value": 100.0,
            "penalty": 0.0,
            "iterations": 3,
        },
    })
}

fn lasso_report() -> LassoReport {
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-lasso/v1alpha1",
        "maturity": "research",
        "bank_digest": "d",
        "objective": "ImportanceRecycledMarginalContinuous",
        "request": {"fold_seed": 1},
        "coefficient_labels": ["CL_i~WT:linear", "V_i~AGE:linear"],
        "units": [2.0, 10.0],
        "unpenalized": ["CL_i~SEX"],
        "lambda_max": 1.0,
        "path": [
            lasso_point(1.0, [0.0, 0.0]),
            lasso_point(0.5, [0.2, 0.0]),
            {"lambda": 0.25, "failure": "no convergence"},
            lasso_point(0.125, [0.4, -0.01]),
        ],
        "folds": [[0, 1], [2, 3]],
        "lambda_chosen": 0.5,
        "selected_groups": ["CL_i~WT"],
        "rule": "one_se",
        "below_cutoff": ["V_i~AGE"],
        "note": "n",
    }))
    .expect("a LASSO report")
}

#[test]
fn a_penalty_path_draws_each_coefficient_in_the_penaltys_units() {
    let report = lasso_report();
    let figure = lasso_figure("lasso", &report).unwrap();
    assert_eq!(figure.x.transform(), Transform::Log10);
    let lines: Vec<&str> = figure
        .layers
        .iter()
        .filter(|l| matches!(l.geom, Geom::Line))
        .map(|l| l.name.as_str())
        .collect();
    assert_eq!(lines, ["CL_i~WT:linear", "V_i~AGE:linear"]);
    // The solved penalties alone, in path order; each coefficient times its unit.
    assert_eq!(
        numbers(&figure, "coefficient0", "lambda"),
        [Some(1.0), Some(0.5), Some(0.125)]
    );
    let first = numbers(&figure, "coefficient0", "coefficient");
    near(first[0], 0.0);
    near(first[1], 0.4);
    near(first[2], 0.8);
    let second = numbers(&figure, "coefficient1", "coefficient");
    near(second[1], 0.0);
    near(second[2], -0.1);
    assert_eq!(
        reference(&figure, "zero"),
        Some(ReferenceLine::Horizontal { y: 0.0 })
    );
    assert_eq!(
        reference(&figure, "chosen penalty"),
        Some(ReferenceLine::Vertical { x: 0.5 })
    );
    has_note(
        &figure,
        "vertical line: the chosen penalty, 0.5 (rule OneSe); selected: CL_i~WT",
    );
    has_note(
        &figure,
        "4 penalties, 3 solved; no solution at 0.25 (no convergence)",
    );
    has_note(&figure, "unpenalized (forced): CL_i~SEX");
    has_note(
        &figure,
        "active at the chosen penalty and below the coefficient cutoff, not selected: V_i~AGE",
    );
    has_note(
        &figure,
        "group LASSO on ImportanceRecycledMarginalContinuous",
    );
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );

    // A chosen penalty that selects nothing says so; forced and cut-off groups are named only
    // where there are any.
    let mut empty = report.clone();
    empty.selected_groups.clear();
    empty.unpenalized.clear();
    empty.below_cutoff.clear();
    empty.path.remove(2);
    let figure = lasso_figure("lasso", &empty).unwrap();
    has_note(&figure, "(rule OneSe); selected: no group");
    assert!(figure.notes.iter().any(|n| n == "3 penalties, 3 solved"));
    assert!(!figure.notes.iter().any(|n| n.contains("unpenalized")));
    assert!(!figure.notes.iter().any(|n| n.contains("cutoff")));

    // No chosen penalty: no vertical line, and the report's reason.
    let mut unchosen = report.clone();
    unchosen.lambda_chosen = None;
    unchosen.failure = Some("no penalty has a held-out score".into());
    let figure = lasso_figure("lasso", &unchosen).unwrap();
    assert_eq!(reference(&figure, "chosen penalty"), None);
    has_note(
        &figure,
        "no penalty was chosen: no penalty has a held-out score",
    );

    // One solved penalty is not a path.
    let mut short = unchosen;
    short.path.truncate(1);
    assert_eq!(
        lasso_figure("lasso", &short).unwrap_err(),
        "insufficient inputs: a penalty path needs two solved penalties, and this report has 1 (no penalty has a held-out score)"
    );
}

fn path_step(size: usize, added: Option<&str>, difference: Option<(f64, f64)>) -> Value {
    let mut step = json!({
        "size": size,
        "structure": [0, 0],
        "label": format!("size {size}"),
        "coefficients": size,
        "failed_draws": size,
        "folds_agreeing": 5,
        "held_out_draws_without_term": 0,
    });
    if let Some(added) = added {
        step["added"] = json!(added);
    }
    if let Some((difference, se)) = difference {
        step["difference_from_best"] = json!(difference);
        step["difference_from_best_se"] = json!(se);
    }
    step
}

fn projpred_report() -> ProjpredReport {
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-projpred/v1alpha1",
        "maturity": "research",
        "bank_digest": "d",
        "objective": "ImportanceRecycledMarginalContinuous",
        "method": "drawwise_projection(latent_gaussian_kl)",
        "dictionary": dictionary(),
        "reference": {
            "objective": "draw_map(gaussian_group)",
            "labels": [],
            "point": [],
            "point_kind": "mode",
            "draws": 20,
            "draws_out_of_support": 0,
            "qualified": true,
        },
        "folds": [[0], [1]],
        "path": [
            path_step(0, None, Some((6.0, 2.0))),
            path_step(1, Some("CL_i~WT"), Some((0.0, 0.0))),
            path_step(2, Some("V_i~AGE"), None),
            path_step(3, Some("KA_i~SEX"), Some((0.5, 1.5))),
        ],
        "baseline": "best",
        "selected_size": 1,
        "selected_groups": ["CL_i~WT"],
        "failures": ["size 2: a fold has no projection"],
        "note": "n",
    }))
    .expect("a projpred report")
}

#[test]
fn a_projection_path_draws_the_scored_sizes_with_their_paired_errors() {
    let report = projpred_report();
    let figure = projpred_figure("projpred", &report).unwrap();
    // The size with no held-out score is not a point of the path.
    assert_eq!(
        numbers(&figure, "path", "size"),
        [Some(0.0), Some(1.0), Some(3.0)]
    );
    assert_eq!(
        numbers(&figure, "path", "difference"),
        [Some(6.0), Some(0.0), Some(0.5)]
    );
    assert_eq!(
        numbers(&figure, "path", "lower"),
        [Some(4.0), Some(0.0), Some(-1.0)]
    );
    assert_eq!(
        numbers(&figure, "path", "upper"),
        [Some(8.0), Some(0.0), Some(2.0)]
    );
    assert_eq!(texts(&figure, "path", "added"), ["", "CL_i~WT", "KA_i~SEX"]);
    let line = figure.layer("line").unwrap();
    assert!(matches!(line.geom, Geom::Line));
    assert!(line.mapping.ymin.is_none());
    let points = figure.layer("sizes").unwrap();
    assert!(matches!(points.geom, Geom::Point));
    assert_eq!(points.mapping.ymin.as_deref(), Some("lower"));
    assert_eq!(points.mapping.ymax.as_deref(), Some("upper"));
    assert!(!line.in_legend && !points.in_legend);
    let interval = points.interval.as_ref().unwrap();
    assert!(
        interval
            .description
            .contains("paired difference's standard error"),
        "{}",
        interval.description
    );
    assert_eq!(
        reference(&figure, "best"),
        Some(ReferenceLine::Horizontal { y: 0.0 })
    );
    assert_eq!(
        reference(&figure, "selected size"),
        Some(ReferenceLine::Vertical { x: 1.0 })
    );
    has_note(
        &figure,
        "vertical line: the selected size, 1 (baseline Best): CL_i~WT",
    );
    has_note(&figure, "order raised: 1 CL_i~WT, 2 V_i~AGE, 3 KA_i~SEX");
    has_note(
        &figure,
        "4 sizes, 1 with no held-out score; 6 search draws with no projection over the path",
    );
    has_note(&figure, "size 2: a fold has no projection");
    has_note(
        &figure,
        "drawwise_projection(latent_gaussian_kl) on ImportanceRecycledMarginalContinuous",
    );
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );

    // The forced-only structure selected: no group; no selection: said, and no line.
    let mut forced = report.clone();
    forced.selected_size = Some(0);
    forced.selected_groups.clear();
    let figure = projpred_figure("projpred", &forced).unwrap();
    has_note(&figure, "the selected size, 0 (baseline Best): no group");
    let mut unselected = report.clone();
    unselected.selected_size = None;
    let figure = projpred_figure("projpred", &unselected).unwrap();
    assert_eq!(reference(&figure, "selected size"), None);
    assert!(figure.notes.iter().any(|n| n == "no size was selected"));

    // No scored size: refused with the report's own failures, or with none to give.
    let mut unscored = report;
    for step in &mut unscored.path {
        step.difference_from_best = None;
    }
    assert_eq!(
        projpred_figure("projpred", &unscored).unwrap_err(),
        "insufficient inputs: no size of the projection path has a held-out score (size 2: a fold has no projection)"
    );
    unscored.failures.clear();
    assert_eq!(
        projpred_figure("projpred", &unscored).unwrap_err(),
        "insufficient inputs: no size of the projection path has a held-out score"
    );
}
