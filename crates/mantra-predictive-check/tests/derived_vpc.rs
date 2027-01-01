//! The derived-metric check (issue #87, `docs/vpc.md`, "Derived-metric checks") on hand-built
//! records and replicates whose metrics, shares, quantiles and incidence curves are recomputed here
//! from the values written in the test: one subject at a time on each side, then each replicate's
//! statistic, then the replicates' median and interval.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::{PredictionRecordState as S, SimulatedRecord, SimulationReport};
use mantra_predictive_check::derived::{
    summarize, DerivedInputs, DerivedMetricVpcRequest, DerivedMetricVpcSummary, ViewSummary,
};
use mantra_predictive_check::incidence::{Estimator, EventStratum};
use mantra_predictive_check::records::CheckRecord;
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------------------------
// Builders
// ---------------------------------------------------------------------------------------------

/// Hyndman-Fan type 7, written out.
fn q7(values: &[f64], p: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let h = (v.len() - 1) as f64 * p;
    let lo = h.floor() as usize;
    let hi = (lo + 1).min(v.len() - 1);
    v[lo] + (h - lo as f64) * (v[hi] - v[lo])
}

fn close(a: Option<f64>, b: f64) {
    let a = a.unwrap_or_else(|| panic!("expected {b}, found none"));
    assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} != {b}");
}

/// Subjects `ids`, each dosed at time 0, with a categorical covariate `ARM`.
fn population(ids: &[&str]) -> SegmentedPopulation {
    let mut records = Vec::new();
    let mut row = 1000;
    for (i, id) in ids.iter().enumerate() {
        records.push(
            json!({"subject": id, "time": 0.0, "order": 0, "source_row": row,
                            "kind": "dose", "administration": "iv", "amount": 100.0}),
        );
        row += 1;
        records.push(
            json!({"subject": id, "time": 0.0, "order": null, "source_row": row,
                            "kind": "covariate_value", "covariate": "ARM",
                            "value": if i % 2 == 0 { "a" } else { "b" }}),
        );
        row += 1;
    }
    let doc = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "ARM", "value": {"type": "categorical", "levels": ["a", "b"]},
                        "missingness": {"policy": "forbidden"}}],
        "records": records,
    });
    let bytes = serde_json::to_vec(&doc).unwrap();
    compile_event_document(&load_event_document(&bytes).unwrap().document).unwrap()
}

fn observed(subject: &str, row: usize, endpoint: &str, time: f64, value: f64) -> CheckRecord {
    CheckRecord {
        subject: subject.into(),
        source_row: row,
        endpoint: endpoint.into(),
        time,
        pred: None,
        state: S::Observed,
        value: Some(value),
        lloq: None,
        uloq: None,
    }
}

fn censored(
    subject: &str,
    row: usize,
    endpoint: &str,
    time: f64,
    lloq: Option<f64>,
    uloq: Option<f64>,
) -> CheckRecord {
    CheckRecord {
        state: S::Censored,
        value: None,
        lloq,
        uloq,
        ..observed(subject, row, endpoint, time, 0.0)
    }
}

fn other(subject: &str, row: usize, endpoint: &str, time: f64, state: S) -> CheckRecord {
    CheckRecord {
        state,
        value: None,
        ..observed(subject, row, endpoint, time, 0.0)
    }
}

/// A drawn value of the record `r` in replicate `rep`.
fn draw(rep: usize, r: &CheckRecord, value: f64) -> SimulatedRecord {
    SimulatedRecord {
        cause: None,
        replicate: rep,
        subject: SubjectId(r.subject.clone()),
        time: r.time,
        source_row: r.source_row,
        endpoint: Some(SemanticId(r.endpoint.clone())),
        prediction: 0.0,
        simulated_observation: Some(value),
        record_state: r.state,
        lloq: r.lloq,
        uloq: r.uloq,
        hidden_state: None,
        eta: Vec::new(),
        mixture_class: None,
        grid: false,
    }
}

/// A drawn value below or above the template's limit (the simulator re-derives the state).
fn draw_censored(rep: usize, r: &CheckRecord, value: Option<f64>) -> SimulatedRecord {
    SimulatedRecord {
        simulated_observation: value,
        record_state: S::Censored,
        ..draw(rep, r, 0.0)
    }
}

fn report(replicates: usize, records: Vec<SimulatedRecord>) -> SimulationReport {
    SimulationReport {
        frem: None,
        schema_version: "mantra.simulation-report/v1alpha1".into(),
        model_id: SemanticId("hand-built".into()),
        model_hash: "sha256:hand-built".into(),
        provenance: mantra_engine::simulate::SimulationProvenance {
            process_noise: None,
            event_processes: None,
            rng_algorithm: "none".into(),
            seed: 1,
            replicates,
            with_random_effects: true,
            with_residual_noise: true,
            execution: Default::default(),
            threads: 1,
            sample_grid: None,
            fitted_estimates: None,
        },
        records,
        failures: Vec::new(),
        simulation_failure: None,
        model_events: Vec::new(),
        segmentations: Vec::new(),
    }
}

/// Every record drawn in every replicate from `values[rep][record]`.
fn draws(records: &[CheckRecord], values: &[Vec<f64>]) -> Vec<SimulatedRecord> {
    let mut out = Vec::new();
    for (rep, row) in values.iter().enumerate() {
        for (r, v) in records.iter().zip(row) {
            out.push(draw(rep, r, *v));
        }
    }
    out
}

fn request(derived: Value, views: Value) -> DerivedMetricVpcRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.derived-metric-vpc-request/v1alpha1",
        "derived": derived,
        "views": views,
        "quantile_type": "type7",
        "interval": 0.5,
        "design_assumptions": "visits as recorded",
        "failure_policy": "keep_in_denominator",
    }))
    .unwrap()
}

fn with(mut r: DerivedMetricVpcRequest, f: impl FnOnce(&mut Value)) -> DerivedMetricVpcRequest {
    let mut v = serde_json::to_value(&r).unwrap();
    f(&mut v);
    r = serde_json::from_value(v).unwrap();
    r
}

fn run(
    request: &DerivedMetricVpcRequest,
    records: &[CheckRecord],
    population: &SegmentedPopulation,
    strata: &BTreeMap<String, String>,
    simulation: &SimulationReport,
) -> Result<DerivedMetricVpcSummary, String> {
    summarize(
        request,
        &DerivedInputs {
            records,
            population,
            strata,
            simulation,
            first_endpoint: "CP",
        },
    )
}

fn view<'a>(summary: &'a DerivedMetricVpcSummary, name: &str) -> &'a ViewSummary {
    summary
        .views
        .iter()
        .find(|v| v.name() == name)
        .unwrap_or_else(|| panic!("no view {name}"))
}

fn incidence<'a>(
    summary: &'a DerivedMetricVpcSummary,
    name: &str,
) -> (&'a [EventStratum], Estimator) {
    match view(summary, name) {
        ViewSummary::Incidence {
            strata, estimator, ..
        } => (strata, *estimator),
        other => panic!("{other:?}"),
    }
}

// ---------------------------------------------------------------------------------------------
// One endpoint: maxima, a responder, a first attainment and the endpoint's own values
// ---------------------------------------------------------------------------------------------

/// CP at 1, 2 and 4 h of subjects A, B and C.
const OBSERVED: [[f64; 3]; 3] = [[2.0, 5.0, 1.0], [1.0, 3.0, 4.0], [6.0, 2.0, 0.5]];
const TIMES: [f64; 3] = [1.0, 2.0, 4.0];
const SUBJECTS: [&str; 3] = ["A", "B", "C"];

fn cp_records() -> Vec<CheckRecord> {
    let mut out = Vec::new();
    for (s, values) in SUBJECTS.iter().zip(OBSERVED) {
        for (j, (t, v)) in TIMES.iter().zip(values).enumerate() {
            let row = 10 * (out.len() / 3 + 1) + j;
            out.push(observed(s, row, "CP", *t, v));
        }
    }
    out
}

/// Three replicates, each subject's three visits in record order.
fn cp_replicates() -> Vec<Vec<f64>> {
    vec![
        // A: max 3, resp (>=3 at 2) yes, >=4 never. B: max 4, resp no, >=4 at 4. C: max 5,
        // resp no, >=4 prevalent.
        vec![1.0, 3.0, 2.0, 2.0, 2.0, 4.0, 5.0, 1.0, 1.0],
        // A: max 7, resp yes, >=4 at 2. B: max 2, resp no, never. C: max 3, resp yes, never.
        vec![1.0, 7.0, 1.0, 2.0, 1.0, 1.5, 1.0, 3.0, 2.5],
        // A: max 4, resp yes, >=4 prevalent. B: max 6, resp yes, >=4 at 2. C: max 2.5, resp no,
        // never.
        vec![4.0, 3.5, 1.0, 1.0, 6.0, 2.0, 2.5, 0.5, 0.25],
    ]
}

fn cp_request() -> DerivedMetricVpcRequest {
    request(
        json!([{"endpoint": "CP", "interpolation": "linear_trapezoid", "metrics": [
            {"id": "cmax", "kind": "maximum"},
            {"id": "resp", "kind": "condition_at_time", "time": 2.0,
             "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0}},
            {"id": "reach_4", "kind": "first_attainment", "detection": "visit_time",
             "prevalent": "already_met",
             "condition": {"comparison": "greater_than_or_equal", "threshold": 4.0}}]}]),
        json!([
            {"kind": "proportion", "name": "responders", "metric": "resp"},
            {"kind": "distribution", "name": "cmax", "metric": "cmax", "quantiles": [0.5, 0.25]},
            {"kind": "incidence", "name": "reach_4", "times": [1.0, 2.0, 3.0, 4.0, 5.0],
             "event": {"name": "CP >= 4", "source": {"kind": "metric", "metric": "reach_4"}}},
            {"kind": "series", "name": "cp", "endpoint": "CP", "x": {"kind": "time"},
             "binning": {"kind": "distinct_x", "maximum": 10}, "quantiles": [0.5],
             "minimum_records": 1}
        ]),
    )
}

#[test]
fn proportions_quantiles_and_incidence_are_formed_per_replicate_then_summarized() {
    let records = cp_records();
    let reps = cp_replicates();
    let population = population(&SUBJECTS);
    let simulation = report(3, draws(&records, &reps));
    let summary = run(
        &cp_request(),
        &records,
        &population,
        &BTreeMap::new(),
        &simulation,
    )
    .unwrap();
    assert_eq!(
        summary.schema_version,
        "mantra.derived-metric-vpc-summary/v1alpha1"
    );
    assert_eq!((summary.subjects, summary.replicates), (3, 3));
    assert_eq!(summary.visits.observed, 9);
    assert_eq!(summary.visits.simulated_first_replicate, 9);
    assert_eq!(summary.simulated_absent, 0);
    assert!(summary.notes.is_empty(), "{:?}", summary.notes);
    assert_eq!(summary.resolved_metrics.len(), 3);

    // Responders at 2 h: observed A (5) and B (3) of three; the replicates 1/3, 2/3, 2/3.
    let ViewSummary::Proportion { strata, metric, .. } = view(&summary, "responders") else {
        panic!()
    };
    assert_eq!(metric, "resp");
    let s = &strata[0];
    assert_eq!(
        (s.name.as_str(), s.held, s.not_held, s.undecided),
        ("all", 2, 1, 0)
    );
    let shares = [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0];
    close(s.proportion.observed, 2.0 / 3.0);
    close(s.proportion.median, q7(&shares, 0.5));
    close(s.proportion.lower, q7(&shares, 0.25));
    close(s.proportion.upper, q7(&shares, 0.75));
    assert_eq!(s.proportion.defined_replicates, 3);

    // Cmax over subjects: observed 5, 4, 6; replicates (3, 4, 5), (7, 2, 3), (4, 6, 2.5).
    let ViewSummary::Distribution { strata, .. } = view(&summary, "cmax") else {
        panic!()
    };
    let s = &strata[0];
    assert_eq!((s.values, s.without_value), (3, 0));
    let observed_max = [5.0, 4.0, 6.0];
    let rep_max = [[3.0, 4.0, 5.0], [7.0, 2.0, 3.0], [4.0, 6.0, 2.5]];
    for (q, p) in s.quantiles.iter().zip([0.5, 0.25]) {
        assert_eq!(q.p, p);
        close(q.value.observed, q7(&observed_max, p));
        let per_rep: Vec<f64> = rep_max.iter().map(|m| q7(m, p)).collect();
        close(q.value.median, q7(&per_rep, 0.5));
        close(q.value.lower, q7(&per_rep, 0.25));
        close(q.value.upper, q7(&per_rep, 0.75));
        assert_eq!(q.value.defined_replicates, 3);
    }

    // First CP >= 4: A at 2, B at 4, C prevalent. Kaplan-Meier over two at risk: 1/2 at 2, all
    // by 4; nobody is left event-free, so the curve holds past its last time.
    let (strata, estimator) = incidence(&summary, "reach_4");
    assert_eq!(estimator, Estimator::KaplanMeier);
    let s = &strata[0];
    assert_eq!(s.observed.subjects, 3);
    assert_eq!(s.observed.events, vec![2]);
    assert_eq!((s.observed.prevalent, s.observed.censored), (1, 0));
    assert_eq!(s.observed_last, 4.0);
    let observed_at = [0.0, 0.5, 0.5, 1.0, 1.0];
    let at_risk = [2, 2, 1, 1, 0];
    // Replicates: (censored A, B at 4, C prevalent): KM over A censored at 4 and B at 4 -> 1/2
    // from 4. (A at 2, B and C censored at 4): 1/3 from 2. (A prevalent, B at 2, C censored
    // at 4): 1/2 from 2. Censorings are at the last visit, where the condition was last false.
    let rep_curves = [
        [0.0, 0.0, 0.0, 0.5, f64::NAN],
        [0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, f64::NAN],
        [0.0, 0.5, 0.5, 0.5, f64::NAN],
    ];
    for (i, point) in s.points.iter().enumerate() {
        assert_eq!(point.at_risk, at_risk[i], "at {}", point.time);
        let c = &point.causes[0];
        assert_eq!(c.cause, "CP >= 4");
        close(c.observed, observed_at[i]);
        let defined: Vec<f64> = rep_curves
            .iter()
            .map(|r| r[i])
            .filter(|v| !v.is_nan())
            .collect();
        assert_eq!(c.defined_replicates, defined.len(), "at {}", point.time);
        if defined.is_empty() {
            assert_eq!(c.median, None);
        } else {
            close(c.median, q7(&defined, 0.5));
        }
    }
    // The prevalent share: 1/3 observed, 1/3, 0 and 1/3 simulated.
    let prevalent = s.prevalent.as_ref().unwrap();
    close(Some(prevalent.observed), 1.0 / 3.0);
    close(prevalent.median, 1.0 / 3.0);
    assert_eq!(s.simulated.subjects, 9);
    assert_eq!(s.simulated.prevalent, 2);
    assert_eq!(s.simulated.events, vec![3]);
    assert_eq!(s.simulated.censored, 4);

    // The endpoint's own values as a VPC: each visit time a bin, the median of three subjects.
    let ViewSummary::Series {
        summary: series,
        unknown_values,
        ..
    } = view(&summary, "cp")
    else {
        panic!()
    };
    assert_eq!(*unknown_values, 0);
    assert_eq!(series.endpoint, "cp");
    let bins = &series.strata[0].bins;
    assert_eq!(bins.len(), 3);
    for (j, bin) in bins.iter().enumerate() {
        let column: Vec<f64> = OBSERVED.iter().map(|v| v[j]).collect();
        assert_eq!(bin.records, 3);
        close(bin.observed[0].value, q7(&column, 0.5));
        let medians: Vec<f64> = reps
            .iter()
            .map(|r| q7(&[r[j], r[3 + j], r[6 + j]], 0.5))
            .collect();
        close(bin.simulated[0].median, q7(&medians, 0.5));
    }

    // Every metric's results by status: nine ok in the replicates and three observed.
    for m in &summary.metrics {
        assert_eq!(m.endpoint, "CP");
        assert_eq!(m.statuses.observed.values().sum::<usize>(), 3, "{m:?}");
        assert_eq!(m.statuses.simulated.values().sum::<usize>(), 9, "{m:?}");
        assert_eq!(m.statuses.first_failure, None);
    }
    let cmax = summary.metrics.iter().find(|m| m.metric == "cmax").unwrap();
    assert_eq!(cmax.statuses.observed.get("ok"), Some(&3));
}

// ---------------------------------------------------------------------------------------------
// A biomarker's change from baseline, a dropout that ends follow-up and competes
// ---------------------------------------------------------------------------------------------

const BIO_TIMES: [f64; 4] = [0.0, 2.0, 4.0, 8.0];
const BIO: [[f64; 4]; 4] = [
    [10.0, 9.0, 7.0, 6.0],
    [10.0, 7.0, 8.0, 9.0],
    [10.0, 10.0, 11.0, 10.0],
    [10.0, 9.0, 12.0, 3.0],
];
const QUAD: [&str; 4] = ["A", "B", "C", "D"];

/// BIO at 0, 2, 4 and 8 h, then each subject's DROP: A drops out at 5, B and C are censored at
/// 10, D drops out at 3.
fn bio_records() -> Vec<CheckRecord> {
    let mut out = Vec::new();
    for (i, s) in QUAD.iter().enumerate() {
        for (j, t) in BIO_TIMES.iter().enumerate() {
            out.push(observed(s, 100 * (i + 1) + j, "BIO", *t, BIO[i][j]));
        }
        let row = 100 * (i + 1) + 50;
        out.push(match *s {
            "A" => observed(s, row, "DROP", 10.0, 5.0),
            "D" => observed(s, row, "DROP", 10.0, 3.0),
            _ => censored(s, row, "DROP", 10.0, None, Some(10.0)),
        });
    }
    out
}

fn draw_as(rep: usize, r: &CheckRecord, value: f64, state: S) -> SimulatedRecord {
    SimulatedRecord {
        record_state: state,
        ..draw(rep, r, value)
    }
}

/// Replicate 0 draws the observed values; replicate 1 the same BIO values, with A's dropout
/// censored at 10, B's at 1 and D's at 9.
fn bio_simulation(records: &[CheckRecord]) -> SimulationReport {
    let mut out = Vec::new();
    for r in records {
        out.push(match r.value {
            Some(v) => draw_as(0, r, v, S::Observed),
            None => draw_censored(0, r, Some(11.0)),
        });
        if r.endpoint == "DROP" {
            out.push(match r.subject.as_str() {
                "A" | "C" => SimulatedRecord {
                    uloq: Some(10.0),
                    ..draw_censored(1, r, Some(12.0))
                },
                "B" => draw_as(1, r, 1.0, S::Observed),
                _ => draw_as(1, r, 9.0, S::Observed),
            });
        } else {
            out.push(draw_as(1, r, r.value.unwrap(), S::Observed));
        }
    }
    report(2, out)
}

fn bio_request() -> DerivedMetricVpcRequest {
    let mut r = request(
        json!([{"endpoint": "BIO", "interpolation": "linear_trapezoid",
            "series": [{"id": "cfb", "transform": {"kind": "absolute_change_from_reference",
                "direction": "increase", "reference": {"kind": "observed_schedule_value", "time": 0.0}}}],
            "metrics": [
                {"id": "fall", "kind": "first_attainment", "detection": "visit_time",
                 "condition": {"series": "cfb", "comparison": "less_than_or_equal", "threshold": -2.0}},
                {"id": "resp8", "kind": "condition_at_time", "time": 8.0,
                 "condition": {"series": "cfb", "comparison": "less_than_or_equal", "threshold": -2.0}}]}]),
        json!([
            {"kind": "incidence", "name": "fall", "times": [2.0, 4.0, 6.0],
             "administrative_censoring": 6.0,
             "event": {"name": "fall of 2", "source": {"kind": "metric", "metric": "fall"}},
             "competing": [{"name": "dropout",
                            "source": {"kind": "endpoint_event_time", "endpoint": "DROP"}}]},
            {"kind": "incidence", "name": "fall_or_drop", "times": [2.0, 4.0, 6.0],
             "event": {"name": "fall or dropout", "source": {"kind": "first_of", "sources": [
                 {"kind": "metric", "metric": "fall"},
                 {"kind": "endpoint_event_time", "endpoint": "DROP"}]}}},
            {"kind": "series", "name": "cfb", "endpoint": "BIO", "series": "cfb",
             "x": {"kind": "time"}, "binning": {"kind": "distinct_x", "maximum": 10},
             "quantiles": [0.5], "minimum_records": 1},
            {"kind": "proportion", "name": "resp8", "metric": "resp8"}
        ]),
    );
    r.follow_up_ends_at = vec!["DROP".into()];
    r
}

#[test]
fn a_terminal_event_ends_follow_up_competes_and_censors_what_could_no_longer_be_seen() {
    let records = bio_records();
    let population = population(&QUAD);
    let simulation = bio_simulation(&records);
    let summary = run(
        &bio_request(),
        &records,
        &population,
        &BTreeMap::new(),
        &simulation,
    )
    .unwrap();
    // Observed: A falls by 2 at 4 and drops out at 5 (its 8 h visit unread); B falls at 2; C never
    // falls (censored at its last visit, 8, then administratively at 6); D drops out at 3 before
    // any fall, and the fall it could no longer see is censored at 3, where the dropout is the
    // event (an event at a censoring time comes first).
    let (strata, estimator) = incidence(&summary, "fall");
    assert_eq!(estimator, Estimator::AalenJohansen);
    let s = &strata[0];
    assert_eq!(s.observed.events, vec![2, 1]);
    assert_eq!((s.observed.censored, s.observed.follow_up_ended), (1, 2));
    // Aalen-Johansen: 4 at risk at 2 (a fall), 3 at 3 (a dropout), 2 at 4 (a fall), censored 6.
    let f_fall = [0.25, 0.25 + 0.5 * 0.5, 0.5];
    let f_drop = [0.0, 0.75 / 3.0, 0.75 / 3.0];
    let at_risk = [4, 2, 1];
    // Replicate 1: A falls at 4, B drops out at 1 (its fall censored at 1), C censored at 6,
    // D falls at 8 (administratively censored at 6) before its dropout at 9.
    let rep_fall = [0.0, 0.75 / 3.0, 0.75 / 3.0];
    let rep_drop = [0.25, 0.25, 0.25];
    for (i, point) in s.points.iter().enumerate() {
        assert_eq!(point.at_risk, at_risk[i]);
        close(point.causes[0].observed, f_fall[i]);
        close(point.causes[1].observed, f_drop[i]);
        close(point.causes[0].median, 0.5 * (f_fall[i] + rep_fall[i]));
        close(point.causes[1].median, 0.5 * (f_drop[i] + rep_drop[i]));
        close(point.causes[0].lower, q7(&[f_fall[i], rep_fall[i]], 0.25));
    }
    let last = s.observed_curve.last().unwrap();
    assert_eq!(
        (last.time, last.at_risk, last.events.clone()),
        (4.0, 2, vec![1, 0])
    );
    close(Some(last.event_free), 0.25);
    assert_eq!(s.simulated.events, vec![3, 2]);
    assert_eq!((s.simulated.censored, s.simulated.follow_up_ended), (3, 3));
    assert_eq!(s.prevalent, None);

    // The first of the two, one cause: Kaplan-Meier with C censored at 8.
    let (strata, estimator) = incidence(&summary, "fall_or_drop");
    assert_eq!(estimator, Estimator::KaplanMeier);
    let s = &strata[0];
    assert_eq!(
        (s.observed.events.clone(), s.observed.censored),
        (vec![3], 1)
    );
    let observed_km = [0.25, 0.75, 0.75];
    let rep_km = [0.25, 0.5, 0.5];
    for (i, point) in s.points.iter().enumerate() {
        close(point.causes[0].observed, observed_km[i]);
        close(point.causes[0].median, 0.5 * (observed_km[i] + rep_km[i]));
    }
    assert_eq!(s.simulated.events, vec![6]);

    // The change from baseline at each visit read; the visits after a dropout are not compared,
    // and a replicate's visit after its own dropout is unfollowed, not absent.
    let ViewSummary::Series {
        summary: series, ..
    } = view(&summary, "cfb")
    else {
        panic!()
    };
    let stratum = &series.strata[0];
    assert_eq!(stratum.simulated_unfollowed, 3);
    assert_eq!(stratum.simulated_absent, 0);
    let observed_cfb: [&[f64]; 4] = [
        &[0.0; 4],
        &[-1.0, -3.0, 0.0, -1.0],
        &[-3.0, -2.0, 1.0],
        &[-1.0, 0.0],
    ];
    let replicate_1: [&[f64]; 4] = [&[0.0; 4], &[-1.0, 0.0, -1.0], &[-3.0, 1.0], &[0.0]];
    for (j, bin) in stratum.bins.iter().enumerate() {
        assert_eq!(bin.x, BIO_TIMES[j]);
        assert_eq!(bin.records, observed_cfb[j].len());
        close(bin.observed[0].value, q7(observed_cfb[j], 0.5));
        let medians = [q7(observed_cfb[j], 0.5), q7(replicate_1[j], 0.5)];
        close(bin.simulated[0].median, q7(&medians, 0.5));
        assert_eq!(bin.simulated_unfollowed, usize::from(j > 0));
    }

    // A responder at 8 h cannot be read where follow-up ended before it: it fails alone, and
    // stays in the denominators.
    let ViewSummary::Proportion { strata, .. } = view(&summary, "resp8") else {
        panic!()
    };
    let s = &strata[0];
    assert_eq!((s.held, s.not_held, s.undecided), (0, 2, 2));
    close(s.proportion.observed, 0.0);
    close(s.proportion.median, 0.5 * (0.0 + 2.0 / 3.0));
    let resp8 = summary
        .metrics
        .iter()
        .find(|m| m.metric == "resp8")
        .unwrap();
    assert_eq!(resp8.statuses.observed.get("failed"), Some(&2));
    assert_eq!(resp8.statuses.simulated.get("failed"), Some(&3));
    assert!(resp8
        .statuses
        .first_failure
        .as_deref()
        .is_some_and(|f| f.contains("t=8 is not one of the scheduled times")));
    assert_eq!(
        (
            summary.follow_up_ended.observed,
            summary.follow_up_ended.simulated
        ),
        (2, 3)
    );
    assert_eq!(summary.visits.observed, 16);
    assert!(summary.notes[0].contains("simulated on the observed design"));
    assert!(summary.notes[1]
        .contains("(2 observed subjects, 3 simulated subject-replicates had a later visit)"));

    // Follow-up ended by the simulator (`--follow-up-ends-at`, issue #401) is the same check: the
    // visits it excluded after the event are the ones this check would not have read.
    let mut ended = simulation.clone();
    let events: BTreeMap<(usize, String), f64> = simulation
        .records
        .iter()
        .filter(|r| r.endpoint.as_ref().unwrap().0 == "DROP" && r.record_state == S::Observed)
        .map(|r| {
            (
                (r.replicate, r.subject.0.clone()),
                r.simulated_observation.unwrap(),
            )
        })
        .collect();
    let mut excluded = 0;
    for r in &mut ended.records {
        let end = events.get(&(r.replicate, r.subject.0.clone()));
        if r.endpoint.as_ref().unwrap().0 == "BIO" && end.is_some_and(|e| r.time > *e) {
            r.record_state = S::Excluded;
            r.simulated_observation = None;
            excluded += 1;
        }
    }
    assert!(excluded > 0);
    ended.provenance.event_processes = Some(mantra_engine::simulate::EventProcessProvenance {
        entry_law: None,
        follow_up_ends_at: Some(SemanticId("DROP".into())),
    });
    let none = BTreeMap::new();
    let same = run(&bio_request(), &records, &population, &none, &ended).unwrap();
    assert_eq!(
        serde_json::to_value(&same).unwrap(),
        serde_json::to_value(&summary).unwrap()
    );
    // A request that would read on past that event on the observed side alone is refused.
    let mut reads_on = bio_request();
    reads_on.follow_up_ends_at.clear();
    let error = run(&reads_on, &records, &population, &none, &ended).unwrap_err();
    assert!(
        error.contains("ended each subject's follow-up at its event of `DROP`"),
        "{error}"
    );
}

// ---------------------------------------------------------------------------------------------
// Requests refused by name
// ---------------------------------------------------------------------------------------------

#[test]
fn every_problem_of_a_request_is_named() {
    let mut bad = request(
        json!([
            {"endpoint": "CP", "interpolation": "linear_trapezoid", "metrics": [
                {"id": "cmax", "kind": "maximum"},
                {"id": "resp", "kind": "condition_at_time", "time": 2.0,
                 "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0}},
                {"id": "seen", "kind": "first_attainment", "detection": "interval",
                 "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0}}]},
            {"endpoint": "CP", "interpolation": "linear_trapezoid", "metrics": [
                {"id": "cmax", "kind": "maximum"},
                {"id": "p", "kind": "probability_of_condition", "time": 1.0,
                 "condition": {"comparison": "greater_than", "threshold": 1.0}}]}
        ]),
        json!([
            {"kind": "series", "name": "", "endpoint": "BIO", "x": {"kind": "time"},
             "binning": {"kind": "distinct_x", "maximum": 10}, "quantiles": [0.5],
             "minimum_records": 1},
            {"kind": "series", "name": "s", "endpoint": "CP", "series": "nope",
             "x": {"kind": "time"}, "binning": {"kind": "distinct_x", "maximum": 10},
             "quantiles": [], "minimum_records": 1},
            {"kind": "series", "name": "s", "endpoint": "CP", "x": {"kind": "time"},
             "binning": {"kind": "distinct_x", "maximum": 10}, "quantiles": [0.5],
             "minimum_records": 1},
            {"kind": "incidence", "name": "i", "times": [2.0, 1.0],
             "event": {"name": "", "source": {"kind": "metric", "metric": "missing"}},
             "competing": [
                 {"name": "x", "source": {"kind": "metric", "metric": "seen"}},
                 {"name": "x", "source": {"kind": "metric", "metric": "cmax"}},
                 {"name": "y", "source": {"kind": "endpoint_event_time", "endpoint": " "}},
                 {"name": "z", "source": {"kind": "first_of", "sources": [
                     {"kind": "endpoint_event_time", "endpoint": "CP"}]}}]},
            {"kind": "proportion", "name": "p1", "metric": "missing"},
            {"kind": "proportion", "name": "p2", "metric": "cmax"},
            {"kind": "distribution", "name": "d1", "metric": "missing", "quantiles": [0.5]},
            {"kind": "distribution", "name": "d2", "metric": "resp", "quantiles": [0.0]},
            {"kind": "distribution", "name": "d3", "metric": "cmax", "quantiles": []}
        ]),
    );
    bad.schema_version = "mantra.derived-metric-vpc-request/v0".into();
    bad.interval = 1.0;
    bad.design_assumptions = "  ".into();
    bad.select = Some(serde_json::from_value(json!({"time": {"on": {"kind": "time"}}})).unwrap());
    if let mantra_predictive_check::derived::View::Incidence {
        administrative_censoring,
        ..
    } = &mut bad.views[3]
    {
        *administrative_censoring = Some(f64::INFINITY);
    }
    let problems = bad.problems();
    for expected in [
        "schema_version: expected mantra.derived-metric-vpc-request/v1alpha1, mantra.derived-metric-vpc-request/v1alpha2 or mantra.derived-metric-vpc-request/v1alpha3, found mantra.derived-metric-vpc-request/v0",
        "derived[1].endpoint: `CP` is declared twice",
        "derived[1]: metric `cmax` is declared twice",
        "derived[1] (`CP`): ",
        "views[0].name: name the view",
        "views[0].endpoint: `BIO` is not one of the derived endpoints",
        "views[1].series: `nope` is not declared for `CP`",
        "views[1]: quantiles",
        "views[2].name: `s` is named twice",
        "views[3].event.name: name the event",
        "views[3].event.source: no metric `missing` is declared",
        "views[3].competing[0].source: `seen` declares interval detection",
        "views[3].competing[1].name: `x` is named twice",
        "views[3].competing[1].source: `cmax` is not an event",
        "views[3].competing[2].source.endpoint: name an endpoint",
        "views[3].competing[3].source.sources: a first-of composite of at least two",
        "views[3].times: one or more strictly increasing finite times",
        "views[3].administrative_censoring: not a finite time",
        "views[4].metric: no metric `missing` is declared",
        "views[5].metric: `cmax` is not an indicator",
        "views[6].metric: no metric `missing` is declared",
        "views[7].metric: `resp` is not a scalar, time, fraction or count",
        "views[7].quantiles: one or more in (0, 1)",
        "views[8].quantiles: one or more in (0, 1)",
        "`CP` is read both as visits (derived metrics) and as an event time",
        "interval: 1 is not in (0, 1)",
        "design_assumptions: say what the simulations assume",
        "select: a derived-metric check selects subjects by baseline covariates only",
        "select.time: declare `from`, `to` or both",
    ] {
        assert!(
            problems.iter().any(|p| p.contains(expected)),
            "missing `{expected}` in {problems:#?}"
        );
    }
    // The probability of a condition needs a trajectory a recorded visit does not have.
    assert!(
        problems
            .iter()
            .any(|p| p.starts_with("derived[1] (`CP`): ") && p.contains("probability_of_condition")),
        "{problems:#?}"
    );

    let empty = request(json!([]), json!([]));
    let problems = empty.problems();
    assert!(
        problems.contains(&"derived: declare what is derived from at least one endpoint".into())
    );
    assert!(problems.contains(&"views: at least one".into()));

    // The check refuses an invalid request before it reads anything.
    let records = cp_records();
    let err = run(
        &empty,
        &records,
        &population(&SUBJECTS),
        &BTreeMap::new(),
        &report(2, Vec::new()),
    )
    .unwrap_err();
    assert!(
        err.starts_with("the derived-metric VPC request is invalid: "),
        "{err}"
    );
}

#[test]
fn records_and_replicates_the_check_cannot_read_are_refused_by_name() {
    let refusal = |request: &DerivedMetricVpcRequest,
                   records: &[CheckRecord],
                   ids: &[&str],
                   simulation: SimulationReport| {
        run(
            request,
            records,
            &population(ids),
            &BTreeMap::new(),
            &simulation,
        )
        .unwrap_err()
    };
    let cp = cp_request();
    let records = cp_records();
    let reps = cp_replicates();

    // A simulated subject the observed events do not have.
    let mut sim = draws(&records, &reps[..1]);
    sim.push(SimulatedRecord {
        subject: SubjectId("Z".into()),
        ..sim[0].clone()
    });
    let err = refusal(&cp, &records, &SUBJECTS, report(1, sim));
    assert!(
        err.contains("the simulation has subject Z the observed events do not"),
        "{err}"
    );

    // A replicate beyond those declared.
    let mut sim = draws(&records, &reps[..1]);
    sim.push(SimulatedRecord {
        replicate: 1,
        ..sim[0].clone()
    });
    let err = refusal(&cp, &records, &SUBJECTS, report(1, sim));
    assert!(
        err.contains("a record of replicate 1 but declares 1 replicates"),
        "{err}"
    );

    // No record of any endpoint read.
    let elsewhere: Vec<CheckRecord> = records
        .iter()
        .map(|r| CheckRecord {
            endpoint: "OTHER".into(),
            ..r.clone()
        })
        .collect();
    let err = refusal(&cp, &elsewhere, &SUBJECTS, report(1, Vec::new()));
    assert_eq!(
        err,
        "no subject has a record of the endpoints the request reads"
    );

    // A visit censored between two limits has no derived value.
    let mut between = records.clone();
    between[1] = censored("A", 11, "CP", 2.0, Some(1.0), Some(5.0));
    let err = refusal(&cp, &between, &SUBJECTS, report(1, Vec::new()));
    assert!(
        err.contains("subject A source row 11: a visit censored between two limits"),
        "{err}"
    );

    // A simulated value censored below a limit its record does not have.
    let mut sim = draws(&records, &reps[..1]);
    sim[0] = draw_censored(0, &records[0], None);
    let err = refusal(&cp, &records, &SUBJECTS, report(1, sim));
    assert!(
        err.contains(
            "subject A source row 10 in replicate 0: drawn below a limit the record does not have"
        ),
        "{err}"
    );

    // Event-time endpoints: one observed record per subject, right-censored at most.
    let bio = bio_request();
    let records = bio_records();
    let mut twice = records.clone();
    twice.push(observed("B", 999, "DROP", 10.0, 4.0));
    let err = refusal(&bio, &twice, &QUAD, bio_simulation(&records));
    assert!(
        err.contains("subject B has more than one record of the event-time endpoint `DROP`"),
        "{err}"
    );
    let without: Vec<CheckRecord> = records
        .iter()
        .filter(|r| !(r.subject == "C" && r.endpoint == "DROP"))
        .cloned()
        .collect();
    let err = refusal(&bio, &without, &QUAD, bio_simulation(&records));
    assert!(
        err.contains(
            "subject C has no observed or right-censored record of the event-time endpoint `DROP`"
        ),
        "{err}"
    );
    let mut left = records.clone();
    let c_drop = left
        .iter()
        .position(|r| r.subject == "C" && r.endpoint == "DROP")
        .unwrap();
    left[c_drop] = censored("C", 350, "DROP", 10.0, Some(1.0), None);
    let err = refusal(&bio, &left, &QUAD, bio_simulation(&records));
    assert!(
        err.contains(
            "subject C source row 350: a left- or interval-censored event time has no treatment"
        ),
        "{err}"
    );

    // ... and one simulated record per subject and replicate.
    let mut sim = bio_simulation(&records);
    let extra = sim
        .records
        .iter()
        .find(|r| r.replicate == 0 && r.subject.0 == "A" && r.source_row == 150)
        .unwrap()
        .clone();
    sim.records.push(extra);
    let err = refusal(&bio, &records, &QUAD, sim);
    assert!(
        err.contains("subject A source row 150 in replicate 0: a second record of the event-time endpoint `DROP`"),
        "{err}"
    );
    let mut sim = bio_simulation(&records);
    sim.records
        .retain(|r| !(r.replicate == 1 && r.subject.0 == "B" && r.source_row == 250));
    let err = refusal(&bio, &records, &QUAD, sim);
    assert!(
        err.contains("no record of the event-time endpoint `DROP` for subject B in replicate 1"),
        "{err}"
    );
    let mut sim = bio_simulation(&records);
    for r in sim.records.iter_mut() {
        if r.replicate == 1 && r.subject.0 == "A" && r.source_row == 150 {
            r.uloq = None;
        }
    }
    let err = refusal(&bio, &records, &QUAD, sim);
    assert!(
        err.contains("the simulated event time of subject A source row 150 in replicate 1 is censored below a limit"),
        "{err}"
    );
}

/// A derived value a replicate cannot form (its reference is below the limit) is undefined: not
/// compared and not a failure (issue #324: it was counted absent, a failed subject simulation).
#[test]
fn a_derived_value_with_a_censored_reference_is_undefined_not_absent() {
    let records = bio_records();
    let population = population(&QUAD);
    let mut simulation = bio_simulation(&records);
    // C's baseline in replicate 1 is drawn below the limit of 5 the request now declares.
    for r in &mut simulation.records {
        if r.replicate == 1
            && r.subject.0 == "C"
            && r.endpoint.as_ref().is_some_and(|e| e.0 == "BIO")
            && r.time == 0.0
        {
            r.simulated_observation = Some(1.0);
        }
    }
    let request = with(bio_request(), |v| {
        v["derived"][0]["simulated_lloq"] = json!(5.0)
    });
    let summary = run(
        &request,
        &records,
        &population,
        &BTreeMap::new(),
        &simulation,
    )
    .unwrap();
    assert_eq!(summary.simulated_absent, 0);
    let ViewSummary::Series {
        summary: series,
        unknown_values,
        ..
    } = view(&summary, "cfb")
    else {
        panic!()
    };
    // Every observed value is known; C's four visits in replicate 1 have no change from baseline.
    // (D's 8 h draw of 3 is below 5 too, but D's observed follow-up ends at its dropout at 3, so
    // that visit is compared on neither side.)
    assert_eq!(*unknown_values, 0);
    let undefined: usize = series.strata.iter().map(|s| s.simulated_undefined).sum();
    let absent: usize = series.strata.iter().map(|s| s.simulated_absent).sum();
    assert_eq!((undefined, absent), (4, 0));
    assert!(series.notes.iter().any(|n| n
        == "4 simulated derived values are not known (a censored visit or reference) and are not compared"));
    assert!(
        !series.notes.iter().any(|n| n.contains("absent")),
        "{:?}",
        series.notes
    );
}

/// A failed subject simulation is absent when the check reads no event time too (issue #324: only
/// an event-time endpoint marked it, and the subject's metrics were counted failed, "no visit").
#[test]
fn a_failed_subject_simulation_with_no_event_time_read_is_absent() {
    let records = cp_records();
    let reps = cp_replicates();
    let population = population(&SUBJECTS);
    let mut simulation = report(3, draws(&records, &reps));
    simulation
        .records
        .retain(|r| !(r.replicate == 1 && r.subject.0 == "B"));
    let summary = run(
        &cp_request(),
        &records,
        &population,
        &BTreeMap::new(),
        &simulation,
    )
    .unwrap();
    assert_eq!(summary.simulated_absent, 1);
    // Eight simulated results of each metric, none of them failed: the absent one has none.
    for m in &summary.metrics {
        assert_eq!(m.statuses.simulated.values().sum::<usize>(), 8, "{m:?}");
        assert!(
            !m.statuses.simulated.keys().any(|k| k.contains("failed")),
            "{m:?}"
        );
    }
    let refuse = with(cp_request(), |v| v["failure_policy"] = json!("refuse"));
    let error = run(
        &refuse,
        &records,
        &population,
        &BTreeMap::new(),
        &simulation,
    )
    .unwrap_err();
    assert!(
        error.starts_with("1 simulated subject-replicates are absent"),
        "{error}"
    );
}

#[test]
fn a_failed_subject_simulation_is_absent_and_counted_or_refused() {
    let records = bio_records();
    let population = population(&QUAD);
    // Subject C has no record in replicate 1 (its simulation failed there).
    let mut simulation = bio_simulation(&records);
    simulation
        .records
        .retain(|r| !(r.replicate == 1 && r.subject.0 == "C"));
    let summary = run(
        &bio_request(),
        &records,
        &population,
        &BTreeMap::new(),
        &simulation,
    )
    .unwrap();
    assert_eq!(summary.simulated_absent, 1);
    assert!(summary.notes.iter().any(|n| n.starts_with(
        "1 simulated subject-replicates absent (failed subject simulations), left out of their replicate and counted"
    )));
    // Replicate 1's responders at 8 h: A (-4) and D (-7) of the two decided (B's visit at 8 is
    // after its dropout); C is absent, not undecided.
    let ViewSummary::Proportion { strata, .. } = view(&summary, "resp8") else {
        panic!()
    };
    close(strata[0].proportion.median, 0.5);
    // Seven simulated results of each metric: the absent subject-replicate has none.
    for m in &summary.metrics {
        assert_eq!(m.statuses.simulated.values().sum::<usize>(), 7, "{m:?}");
    }
    let (strata, _) = incidence(&summary, "fall");
    assert_eq!(strata[0].simulated.absent, 1);
    assert_eq!(strata[0].simulated.subjects, 8);
    // Replicate 1 without C: A falls at 4, B drops out at 1, D censored at 6. Aalen-Johansen:
    // 3 at risk at 1 (a dropout), 2 at 4 (a fall).
    let at_4 = &strata[0].points[1].causes;
    close(at_4[0].median, 0.5 * (0.5 + (2.0 / 3.0) * 0.5));
    close(at_4[1].median, 0.5 * (0.25 + 1.0 / 3.0));
    // The series view: C's four visits absent in one replicate.
    let ViewSummary::Series {
        summary: series, ..
    } = view(&summary, "cfb")
    else {
        panic!()
    };
    assert_eq!(series.strata[0].simulated_absent, 4);

    let refuse = with(bio_request(), |v| v["failure_policy"] = json!("refuse"));
    let err = run(
        &refuse,
        &records,
        &population,
        &BTreeMap::new(),
        &simulation,
    )
    .unwrap_err();
    assert_eq!(
        err,
        "1 simulated subject-replicates are absent and the failure policy refuses the check"
    );
}

// ---------------------------------------------------------------------------------------------
// Censored visits, episodes, strata and a planned design
// ---------------------------------------------------------------------------------------------

const EP_TIMES: [f64; 5] = [1.0, 2.0, 3.0, 4.0, 6.0];

/// What a visit holds in the hand-built table: a value, below 0.5, or missing.
#[derive(Clone, Copy)]
enum V {
    K(f64),
    B,
    M,
}

const EP: [[V; 5]; 4] = [
    [V::B, V::K(4.0), V::K(5.0), V::K(2.0), V::K(1.0)],
    [V::K(1.0), V::M, V::K(3.5), V::K(3.5), V::B],
    [V::K(5.0), V::K(5.0), V::K(1.0), V::K(1.0), V::K(1.0)],
    [V::K(1.0), V::K(1.0), V::K(1.0), V::K(1.0), V::K(1.0)],
];

fn ep_records() -> Vec<CheckRecord> {
    let mut out = Vec::new();
    for (i, s) in QUAD.iter().enumerate() {
        for (j, t) in EP_TIMES.iter().enumerate() {
            let row = 100 * (i + 1) + j;
            out.push(match EP[i][j] {
                V::K(v) => observed(s, row, "CP", *t, v),
                V::B => censored(s, row, "CP", *t, Some(0.5), None),
                V::M => other(s, row, "CP", *t, S::Missing),
            });
        }
    }
    out.push(other("C", 399, "CP", 5.0, S::Excluded));
    out
}

fn ep_request() -> DerivedMetricVpcRequest {
    request(
        json!([{"endpoint": "CP", "interpolation": "linear_trapezoid", "simulated_lloq": 0.75,
            "metrics": [
                {"id": "ep", "kind": "episodes", "detection": "visit_time", "prevalent": "already_met",
                 "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0},
                 "events": {"exit_threshold": 2.5, "minimum_dwell": 1.5}},
                {"id": "n_ep", "kind": "episode_count", "detection": "visit_time",
                 "prevalent": "count_as_incident",
                 "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0}},
                {"id": "cmax", "kind": "maximum"},
                {"id": "reach3", "kind": "first_attainment", "detection": "visit_time",
                 "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0}},
                {"id": "all_low", "kind": "all_condition", "times": [1.0, 6.0],
                 "condition": {"comparison": "less_than", "threshold": 3.0}}]}]),
        json!([
            {"kind": "incidence", "name": "ep", "times": [2.0, 3.0, 6.0],
             "event": {"name": "episode", "source": {"kind": "metric", "metric": "ep"}}},
            {"kind": "incidence", "name": "either", "times": [2.0, 6.0],
             "event": {"name": "either", "source": {"kind": "first_of", "sources": [
                 {"kind": "metric", "metric": "reach3"}, {"kind": "metric", "metric": "ep"}]}}},
            {"kind": "distribution", "name": "n_ep", "metric": "n_ep", "quantiles": [0.5]},
            {"kind": "distribution", "name": "cmax", "metric": "cmax", "quantiles": [0.5]},
            {"kind": "proportion", "name": "all_low", "metric": "all_low"},
            {"kind": "series", "name": "cp", "endpoint": "CP", "x": {"kind": "time_after_dose"},
             "binning": {"kind": "distinct_x", "maximum": 10}, "quantiles": [0.5],
             "minimum_records": 1}
        ]),
    )
}

/// Replicate 0 draws the observed values (a below-limit visit at 0.1, under the request's limit),
/// replicate 1 everything halved; both add a visit at 8 h (a planned design).
fn ep_simulation(records: &[CheckRecord]) -> SimulationReport {
    let mut out = Vec::new();
    for rep in 0..2 {
        let scale = if rep == 0 { 1.0 } else { 0.5 };
        for r in records {
            out.push(match r.state {
                S::Observed => draw_as(rep, r, r.value.unwrap() * scale, S::Observed),
                S::Censored => draw_as(rep, r, 0.1, S::Observed),
                _ => SimulatedRecord {
                    simulated_observation: None,
                    ..draw(rep, r, 0.0)
                },
            });
        }
        for (i, s) in QUAD.iter().enumerate() {
            let extra = observed(s, 100 * (i + 1) + 9, "CP", 8.0, 0.0);
            out.push(draw_as(rep, &extra, 2.0 * scale, S::Observed));
        }
    }
    report(2, out)
}

#[test]
fn censored_visits_episodes_and_strata_on_a_planned_design() {
    let records = ep_records();
    let population = population(&QUAD);
    let strata: BTreeMap<String, String> = QUAD
        .iter()
        .enumerate()
        .map(|(i, s)| {
            (
                s.to_string(),
                if i % 2 == 0 { "arm a" } else { "arm b" }.into(),
            )
        })
        .collect();
    let simulation = ep_simulation(&records);
    let summary = run(&ep_request(), &records, &population, &strata, &simulation).unwrap();
    // A missing and an excluded record are not visits; the planned design has a fifth visit.
    assert_eq!(
        summary.other_states,
        BTreeMap::from([("excluded".to_string(), 1), ("missing".to_string(), 1)])
    );
    assert_eq!(summary.visits.observed, 19);
    assert_eq!(summary.visits.simulated_first_replicate, 23);
    assert_eq!(summary.notes.len(), 1);
    assert!(summary.notes[0].starts_with(
        "the replicates are simulated on a design of 23 visits (the first replicate) where the observed data hold 19"
    ));

    // The first counted episode of CP >= 3 (exit below 2.5, at least 1.5 h): A's from 2 to 4, B's
    // from 3 to 6 (a value below 0.5 ends it); C's is prevalent, D has none (censored at its last
    // visit). In replicate 1 (halved) no subject reaches 3.
    let (by_arm, _) = incidence(&summary, "ep");
    let (a, b) = (&by_arm[0], &by_arm[1]);
    assert_eq!((a.name.as_str(), b.name.as_str()), ("arm a", "arm b"));
    assert_eq!(a.observed.events, vec![1]);
    assert_eq!((a.observed.prevalent, a.observed.censored), (1, 0));
    assert_eq!(b.observed.events, vec![1]);
    assert_eq!((b.observed.prevalent, b.observed.censored), (0, 1));
    assert_eq!(
        (
            a.simulated.events.clone(),
            a.simulated.prevalent,
            a.simulated.censored
        ),
        (vec![1], 1, 2)
    );
    assert_eq!(
        (
            b.simulated.events.clone(),
            b.simulated.prevalent,
            b.simulated.censored
        ),
        (vec![1], 0, 3)
    );
    for (point, at_risk) in a.points.iter().zip([1, 0, 0]) {
        assert_eq!(point.at_risk, at_risk);
        close(point.causes[0].observed, 1.0);
        close(point.causes[0].median, 0.5);
    }
    for (point, (at_risk, f)) in b.points.iter().zip([(2, 0.0), (2, 0.5), (1, 0.5)]) {
        assert_eq!(point.at_risk, at_risk);
        close(point.causes[0].observed, f);
        close(point.causes[0].median, 0.5 * f);
    }
    let prevalent = a.prevalent.as_ref().unwrap();
    close(Some(prevalent.observed), 0.5);
    close(prevalent.median, 0.25);
    assert_eq!(b.prevalent, None);
    // The first of a first attainment and the episode is the same outcome here.
    let (either, _) = incidence(&summary, "either");
    assert_eq!(either[0].observed, a.observed);
    assert_eq!(either[1].simulated, b.simulated);

    // Episodes counted (prevalent ones as incident): A 1, C 1; B 1, D 0. Replicate 1 has none.
    let distribution = |name: &str| match view(&summary, name) {
        ViewSummary::Distribution { strata, .. } => strata.clone(),
        other => panic!("{other:?}"),
    };
    let n_ep = distribution("n_ep");
    close(n_ep[0].quantiles[0].value.observed, 1.0);
    close(n_ep[0].quantiles[0].value.median, 0.5);
    close(n_ep[1].quantiles[0].value.observed, 0.5);
    close(n_ep[1].quantiles[0].value.median, 0.25);
    // Cmax: arm a 5 and 5, arm b 3.5 and 1. In replicate 1, D's values but the 8 h one fall
    // below the request's limit, leaving one sample and no maximum: arm b's median is B's 1.75.
    let cmax = distribution("cmax");
    close(cmax[0].quantiles[0].value.observed, 5.0);
    close(cmax[0].quantiles[0].value.median, 0.5 * (5.0 + 2.5));
    close(cmax[1].quantiles[0].value.observed, 2.25);
    close(
        cmax[1].quantiles[0].value.median,
        0.5 * (q7(&[3.5, 2.0], 0.5) + 1.75),
    );
    let statuses = &summary
        .metrics
        .iter()
        .find(|m| m.metric == "cmax")
        .unwrap()
        .statuses;
    assert_eq!(statuses.simulated.get("empty_window"), Some(&1));
    assert_eq!(statuses.simulated.get("ok"), Some(&7));

    // Below 3 at 1 and 6 h: a value below 0.5 settles it.
    let ViewSummary::Proportion { strata: low, .. } = view(&summary, "all_low") else {
        panic!()
    };
    assert_eq!((low[0].held, low[0].not_held), (1, 1));
    assert_eq!((low[1].held, low[1].not_held), (2, 0));
    close(low[0].proportion.median, 0.75);
    close(low[1].proportion.median, 1.0);

    // CP itself against time after the dose: its own values keep their censoring on both sides
    // (issue #324: a censored visit was unknown on the observed side, and a simulated value below
    // the limit was counted absent, a failed simulation). A bin holding a censored value has no
    // median of two: type 7 interpolates to the censored one.
    let ViewSummary::Series {
        summary: series,
        unknown_values,
        ..
    } = view(&summary, "cp")
    else {
        panic!()
    };
    assert_eq!(*unknown_values, 0);
    let observed_bins: [[(usize, usize, Option<f64>); 5]; 2] = [
        [
            (2, 1, None),
            (2, 0, Some(4.5)),
            (2, 0, Some(3.0)),
            (2, 0, Some(1.5)),
            (2, 0, Some(1.0)),
        ],
        [
            (2, 0, Some(1.0)),
            (1, 0, Some(1.0)),
            (2, 0, Some(2.25)),
            (2, 0, Some(2.25)),
            (2, 1, None),
        ],
    ];
    for (stratum, expected) in series.strata.iter().zip(observed_bins) {
        for (bin, (records, censored, value)) in stratum.bins.iter().zip(expected) {
            let at = format!("{} at {}", stratum.name, bin.x);
            assert_eq!(
                (bin.records, bin.observed_censored),
                (records, censored),
                "{at}"
            );
            match value {
                Some(v) => close(bin.observed[0].value, v),
                None => assert_eq!(bin.observed[0].value, None, "{at}"),
            }
        }
    }
    let arm_a = &series.strata[0].bins;
    // At 1 h A's draw of 0.1 is below the request's 0.75 in both replicates: censored, so no median.
    assert_eq!(arm_a[0].simulated[0].median, None);
    close(arm_a[1].simulated[0].median, 0.5 * (4.5 + 2.25));
    // No simulation failed: nothing absent, nothing undefined, and no note says otherwise.
    for stratum in &series.strata {
        assert_eq!(
            (stratum.simulated_absent, stratum.simulated_undefined),
            (0, 0)
        );
    }
    assert!(
        !series.notes.iter().any(|n| n.contains("absent")),
        "{:?}",
        series.notes
    );
}

// ---------------------------------------------------------------------------------------------
// Outcomes the records do not settle
// ---------------------------------------------------------------------------------------------

/// Each subject's CP visits (time, value) and its dropout (`Some` an event, else censored at 10).
type Table = [(&'static str, &'static [(f64, V)], Option<f64>)];

const UNSETTLED: &Table = &[
    // A censored visit between a false one and the attainment: interval-censored.
    (
        "P",
        &[(1.0, V::K(1.0)), (2.0, V::B), (3.0, V::K(4.0))],
        None,
    ),
    // The first visit unknown, then attained.
    ("Q", &[(1.0, V::B), (2.0, V::K(4.0))], None),
    // An episode still going at the last visit, shorter than the dwell.
    (
        "R",
        &[(1.0, V::K(1.0)), (2.0, V::K(4.0)), (3.0, V::K(4.0))],
        None,
    ),
    // A prevalent episode, longer than the dwell.
    (
        "S",
        &[(1.0, V::K(4.0)), (7.0, V::K(4.0)), (8.0, V::K(1.0))],
        None,
    ),
    // Dropped out before its first visit.
    ("E", &[(1.0, V::K(4.0)), (2.0, V::K(4.0))], Some(0.5)),
    // Dropped out at 3 with every visit read below 3: censored at the dropout.
    (
        "F",
        &[(1.0, V::K(1.0)), (2.0, V::K(1.0)), (4.0, V::K(8.0))],
        Some(3.0),
    ),
];

fn table_records(table: &Table, below: f64) -> Vec<CheckRecord> {
    let mut out = Vec::new();
    for (i, (s, visits, drop)) in table.iter().enumerate() {
        for (j, (t, v)) in visits.iter().enumerate() {
            let row = 100 * (i + 1) + j;
            out.push(match v {
                V::K(x) => observed(s, row, "CP", *t, *x),
                V::B => censored(s, row, "CP", *t, Some(below), None),
                V::M => other(s, row, "CP", *t, S::Missing),
            });
        }
        let row = 100 * (i + 1) + 50;
        out.push(match drop {
            Some(t) => observed(s, row, "DROP", 10.0, *t),
            None => censored(s, row, "DROP", 10.0, None, Some(10.0)),
        });
    }
    out
}

/// Two replicates drawing exactly the observed records (a censored visit at its limit's side).
fn replay(records: &[CheckRecord]) -> SimulationReport {
    let mut out = Vec::new();
    for rep in 0..2 {
        for r in records {
            out.push(match (r.state, r.value, r.lloq, r.uloq) {
                (S::Observed, Some(v), _, _) => draw_as(rep, r, v, S::Observed),
                (_, _, Some(l), None) => draw_censored(rep, r, Some(l / 2.0)),
                (_, _, _, Some(u)) => draw_censored(rep, r, Some(u + 1.0)),
                _ => unreachable!(),
            });
        }
    }
    report(2, out)
}

#[test]
fn outcomes_the_records_do_not_settle_are_counted_by_reason() {
    let records = table_records(UNSETTLED, 5.0);
    let ids: Vec<&str> = UNSETTLED.iter().map(|r| r.0).collect();
    let mut request = request(
        json!([{"endpoint": "CP", "interpolation": "linear_trapezoid", "metrics": [
            {"id": "reach", "kind": "first_attainment", "detection": "visit_time",
             "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0}},
            {"id": "ep", "kind": "episodes", "detection": "visit_time",
             "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0},
             "events": {"exit_threshold": 2.0, "minimum_dwell": 5.0}}]}]),
        json!([
            {"kind": "incidence", "name": "reach", "times": [1.0, 2.0, 3.0],
             "event": {"name": "reach", "source": {"kind": "metric", "metric": "reach"}}},
            {"kind": "incidence", "name": "ep", "times": [1.0, 2.0, 3.0],
             "event": {"name": "ep", "source": {"kind": "metric", "metric": "ep"}}}
        ]),
    );
    request.follow_up_ends_at = vec!["DROP".into()];
    let summary = run(
        &request,
        &records,
        &population(&ids),
        &BTreeMap::new(),
        &replay(&records),
    )
    .unwrap();
    // First CP >= 3: P interval-censored, Q unknown at its first visit, R at 2, S prevalent, E
    // censored at its dropout (no visit before it), F censored at its dropout (every visit read
    // below 3). Kaplan-Meier: E's censoring at 0.5, then R's event among two at risk.
    let (strata, _) = incidence(&summary, "reach");
    let s = &strata[0];
    assert_eq!(s.observed.events, vec![1]);
    assert_eq!((s.observed.censored, s.observed.prevalent), (2, 1));
    assert_eq!(s.observed.follow_up_ended, 2);
    assert_eq!(
        s.observed.indeterminate,
        BTreeMap::from([
            (
                "reach: interval-censored (a censored visit before the event)".to_string(),
                1
            ),
            (
                "reach: whether the condition held at the first visit is unknown".to_string(),
                1
            ),
        ])
    );
    for (point, (at_risk, f)) in s.points.iter().zip([(2, 0.0), (2, 0.5), (1, 0.5)]) {
        assert_eq!(point.at_risk, at_risk);
        close(point.causes[0].observed, f);
        close(point.causes[0].median, f);
    }
    assert_eq!(s.simulated.subjects, 12);
    assert_eq!(s.simulated.indeterminate.values().sum::<usize>(), 4);
    close(Some(s.prevalent.as_ref().unwrap().observed), 1.0 / 6.0);

    // The first episode of at least 5 h: none is counted. R's is still going at its last visit
    // (censored at its start), S's is prevalent, E and F are censored at their dropouts, and P's and
    // Q's are undetermined by their censored visits.
    let (strata, _) = incidence(&summary, "ep");
    let s = &strata[0];
    assert_eq!(s.observed.events, vec![0]);
    assert_eq!((s.observed.censored, s.observed.prevalent), (3, 1));
    assert_eq!(
        s.observed.indeterminate,
        BTreeMap::from([("ep: indeterminate".to_string(), 2)])
    );
    assert!(s.observed_curve.is_empty());
    for (point, at_risk) in s.points.iter().zip([2, 2, 1]) {
        assert_eq!(point.at_risk, at_risk);
        close(point.causes[0].observed, 0.0);
    }
    let reach = &summary.metrics[0].statuses;
    assert_eq!(reach.observed.get("failed"), Some(&1));
    assert_eq!(reach.first_failure.as_deref(), Some("no visit of `CP`"));
    let ep = &summary.metrics[1].statuses;
    assert_eq!(ep.observed.get("indeterminate"), Some(&2));
    assert_eq!(ep.simulated.get("indeterminate"), Some(&4));
}

#[test]
fn a_visit_above_its_limit_settles_a_condition_beyond_it() {
    let records = vec![
        observed("U", 1, "CP", 1.0, 1.0),
        censored("U", 2, "CP", 2.0, None, Some(6.0)),
        observed("V", 3, "CP", 1.0, 1.0),
        observed("V", 4, "CP", 2.0, 2.0),
    ];
    let request = request(
        json!([{"endpoint": "CP", "interpolation": "linear_trapezoid", "metrics": [
            {"id": "reach", "kind": "first_attainment", "detection": "visit_time",
             "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0}},
            {"id": "far", "kind": "first_attainment", "detection": "visit_time",
             "condition": {"comparison": "greater_than_or_equal", "threshold": 9.0}}]}]),
        json!([
            {"kind": "incidence", "name": "reach", "times": [2.0],
             "event": {"name": "reach", "source": {"kind": "metric", "metric": "reach"}}},
            {"kind": "incidence", "name": "far", "times": [2.0],
             "event": {"name": "far", "source": {"kind": "metric", "metric": "far"}}}
        ]),
    );
    let summary = run(
        &request,
        &records,
        &population(&["U", "V"]),
        &BTreeMap::new(),
        &replay(&records),
    )
    .unwrap();
    // Above 6 is at least 3: U attains at 2, V is censored at 2; one of two at risk.
    let (strata, _) = incidence(&summary, "reach");
    assert_eq!(strata[0].observed.events, vec![1]);
    assert_eq!(strata[0].simulated.events, vec![2]);
    close(strata[0].points[0].causes[0].observed, 0.5);
    close(strata[0].points[0].causes[0].median, 0.5);
    // Above 6 says nothing of 9: U is censored at 1, its last visit known below 9, V at 2.
    let (strata, _) = incidence(&summary, "far");
    assert_eq!(strata[0].observed.censored, 2);
    assert_eq!(strata[0].simulated.censored, 4);
    assert!(strata[0].observed.indeterminate.is_empty());
    assert_eq!(strata[0].points[0].at_risk, 1);
}

/// A time-to-condition metric with interval detection cannot be an incidence event, and a
/// composite score's id is declared once.
#[test]
fn an_interval_detected_condition_and_a_twice_declared_score_are_problems() {
    let score = json!({
        "schema_version": "mantra.score-definition/v1alpha1",
        "id": "MINI", "unit": "{points}", "orientation": "higher_is_worse",
        "items": [{"id": "ori", "endpoint": "ORI", "map": {"kind": "identity", "values": [0, 1]}}],
        "nodes": [{"id": "t", "op": {"kind": "sum", "terms": [{"of": "ori"}]}}],
        "output": "t",
        "support": {"kind": "lattice", "lower": 0, "upper": 1, "step": 1}
    });
    let r = with(
        request(
            json!([{"endpoint": "CP", "interpolation": "linear_trapezoid", "metrics": [
                {"id": "ttc", "kind": "time_to_condition", "origin": 0.0, "horizon": 24.0,
                 "detection": "interval",
                 "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0}}]}]),
            json!([{"kind": "incidence", "name": "i", "times": [1.0, 2.0],
                    "event": {"name": "CP >= 3",
                              "source": {"kind": "metric", "metric": "ttc"}}}]),
        ),
        |v| {
            v["schema_version"] = json!("mantra.derived-metric-vpc-request/v1alpha2");
            v["scores"] = json!([score.clone(), score]);
        },
    );
    let problems = r.problems();
    assert!(
        problems.iter().any(|p| p.starts_with(
            "views[0].event.source: `ttc` declares interval detection, which makes every event \
             time interval-censored"
        )),
        "{problems:#?}"
    );
    assert!(
        problems.contains(&"scores[1].id: `MINI` is declared twice".to_string()),
        "{problems:#?}"
    );
}

/// A series view of an endpoint's own values keeps a visit censored above its limit censored on
/// both sides: counted in its bin, in the censored fraction, never as unknown.
#[test]
fn a_series_view_keeps_a_value_above_its_limit_censored_on_both_sides() {
    let records = vec![
        observed("U", 1, "CP", 1.0, 1.0),
        censored("U", 2, "CP", 2.0, None, Some(6.0)),
        observed("V", 3, "CP", 1.0, 1.0),
        observed("V", 4, "CP", 2.0, 2.0),
    ];
    let request = request(
        json!([{"endpoint": "CP", "interpolation": "linear_trapezoid", "metrics": [
            {"id": "cmax", "kind": "maximum"}]}]),
        json!([{"kind": "series", "name": "cp", "endpoint": "CP", "x": {"kind": "time"},
                "binning": {"kind": "distinct_x", "maximum": 10}, "quantiles": [0.25],
                "minimum_records": 1}]),
    );
    let summary = run(
        &request,
        &records,
        &population(&["U", "V"]),
        &BTreeMap::new(),
        &replay(&records),
    )
    .unwrap();
    let ViewSummary::Series {
        summary: series, ..
    } = view(&summary, "cp")
    else {
        panic!("not a series view");
    };
    let bins = &series.strata[0].bins;
    assert_eq!(bins.len(), 2);
    // x = 2: V's 2 and U's value above 6, on both sides.
    let at_two = &bins[1];
    assert_eq!(
        (at_two.x, at_two.records, at_two.observed_censored),
        (2.0, 2, 1)
    );
    assert_eq!(at_two.simulated_undefined, 0);
    // Only a value below a limit counts in the simulated censored fraction.
    let fraction = at_two.censored_fraction.as_ref().unwrap();
    assert_eq!(fraction.simulated_median, 0.0);
    // The value above 6 sits above V's 2, so the lower quartile reaches it; at x = 1 it is 1.
    assert_eq!(
        at_two.observed[0].undefined.as_deref(),
        Some("falls among censored records")
    );
    assert_eq!(bins[0].observed[0].value, Some(1.0));
    assert_eq!(bins[0].observed_censored, 0);
    assert!(bins[0].censored_fraction.is_none());
}
