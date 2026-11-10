//! The Kaplan-Meier VPC's computation on hand-built event times (issue #87, `docs/vpc.md`,
//! "Time-to-event endpoints"): the observed and each replicate's curve recomputed here, read at
//! the declared times, administrative censoring applied alike on both sides, absent draws counted,
//! and every untreatable record refused by name.

mod support;

use mantra_engine::PredictionRecordState;
use mantra_predictive_check::records::{CheckRecord, RecordKey, SimulatedValue};
use mantra_predictive_check::selection::{CovariateCondition, RecordSelection, TimeWindow};
use mantra_predictive_check::survival::{
    summarize, SurvivalInputs, SurvivalVpcRequest, SurvivalVpcSummary, SURVIVAL_VPC_REQUEST_SCHEMA,
    SURVIVAL_VPC_SUMMARY_SCHEMA,
};
use mantra_predictive_check::vpc::{FailurePolicy, XVariable};
use mantra_types::quantile::QuantileType;
use std::collections::BTreeMap;
use support::{above, below, close, observed, other, type7};

const E: &str = "T";

fn request(times: Vec<f64>) -> SurvivalVpcRequest {
    SurvivalVpcRequest {
        schema_version: SURVIVAL_VPC_REQUEST_SCHEMA.into(),
        endpoint: None,
        times,
        administrative_censoring: None,
        quantile_type: QuantileType::Type7,
        interval: 0.5,
        stratify: None,
        select: None,
        design_assumptions: "follow-up to 8 h, no dropout".into(),
        failure_policy: FailurePolicy::KeepInDenominator,
    }
}

struct Case {
    records: Vec<CheckRecord>,
    strata: BTreeMap<RecordKey, String>,
    simulated: BTreeMap<RecordKey, Vec<SimulatedValue>>,
    replicates: usize,
}

impl Case {
    fn run(&self, request: &SurvivalVpcRequest) -> Result<SurvivalVpcSummary, String> {
        summarize(
            request,
            E,
            &SurvivalInputs {
                records: &self.records,
                strata: &self.strata,
                simulated: &self.simulated,
                replicates: self.replicates,
            },
        )
    }
}

use SimulatedValue::{Absent, CensoredAbove, Value};

/// Events at 1, 2 and 3; right-censored at 2 and at 4. Three replicates: every subject's event at
/// 1 .. 5; every event at 2; one event at 1, the censoring at 2 and three events at 10.
fn case() -> Case {
    let records = vec![
        observed("a", 1, E, 0.0, 1.0),
        observed("b", 1, E, 0.0, 2.0),
        above("c", 1, E, 0.0, 2.0),
        observed("d", 1, E, 0.0, 3.0),
        above("e", 1, E, 0.0, 4.0),
    ];
    let replicates = [
        vec![Value(1.0), Value(2.0), Value(3.0), Value(4.0), Value(5.0)],
        vec![Value(2.0); 5],
        vec![
            Value(1.0),
            Value(10.0),
            CensoredAbove,
            Value(10.0),
            Value(10.0),
        ],
    ];
    Case {
        simulated: support::simulated_by_replicate(&records, &replicates),
        records,
        strata: BTreeMap::new(),
        replicates: 3,
    }
}

/// The Kaplan-Meier survival at `t` of `(time, event)`, written out here: events before
/// censorings at one time, undefined beyond the largest time unless it reached zero.
fn km(observations: &[(f64, bool)], t: f64) -> Option<f64> {
    let mut times: Vec<f64> = observations.iter().filter(|o| o.1).map(|o| o.0).collect();
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    times.dedup();
    let mut s = 1.0;
    for u in times.iter().filter(|u| **u <= t) {
        let at_risk = observations.iter().filter(|o| o.0 >= *u).count() as f64;
        let events = observations.iter().filter(|o| o.1 && o.0 == *u).count() as f64;
        s *= 1.0 - events / at_risk;
    }
    let last = observations.iter().map(|o| o.0).fold(0.0, f64::max);
    (t <= last || s == 0.0).then_some(s)
}

#[test]
fn the_observed_and_each_replicates_curve_are_read_at_the_declared_times() {
    let times = vec![0.5, 2.5, 3.5, 5.0];
    let s = case().run(&request(times.clone())).unwrap();
    assert_eq!(s.schema_version, SURVIVAL_VPC_SUMMARY_SCHEMA);
    assert_eq!((s.endpoint.as_str(), s.replicates), ("T", 3));
    let stratum = &s.strata[0];
    assert_eq!(stratum.name, "all");
    assert_eq!(
        (stratum.subjects, stratum.events, stratum.censored),
        (5, 3, 2)
    );
    assert_eq!(stratum.observed_last, 4.0);
    // Steps at 1 (5 at risk), 2 (4 at risk: the censoring at 2 is still at risk), 3 (2 at risk).
    let steps: Vec<(f64, usize, usize)> = stratum
        .observed_curve
        .iter()
        .map(|s| (s.time, s.at_risk, s.events))
        .collect();
    assert_eq!(steps, vec![(1.0, 5, 1), (2.0, 4, 1), (3.0, 2, 1)]);
    assert!(close(
        stratum.observed_curve[2].survival,
        0.8 * 0.75 * 0.5,
        1e-15
    ));
    let observed = [
        (1.0, true),
        (2.0, true),
        (2.0, false),
        (3.0, true),
        (4.0, false),
    ];
    let replicates: [&[(f64, bool)]; 3] = [
        &[
            (1.0, true),
            (2.0, true),
            (3.0, true),
            (4.0, true),
            (5.0, true),
        ],
        &[(2.0, true); 5],
        &[
            (1.0, true),
            (10.0, true),
            (2.0, false),
            (10.0, true),
            (10.0, true),
        ],
    ];
    for (point, t) in stratum.points.iter().zip(&times) {
        assert_eq!(point.time, *t);
        match (point.observed, km(&observed, *t)) {
            (Some(a), Some(b)) => assert!(close(a, b, 1e-15), "{t}: {a} {b}"),
            (a, b) => assert_eq!(a, b, "{t}"),
        }
        assert_eq!(
            point.at_risk,
            observed.iter().filter(|o| o.0 >= *t).count(),
            "{t}"
        );
        let reps: Vec<f64> = replicates.iter().filter_map(|r| km(r, *t)).collect();
        assert_eq!(point.defined_replicates, reps.len());
        assert!(
            close(point.median.unwrap(), type7(&reps, 0.5), 1e-12),
            "{t}"
        );
        assert!(
            close(point.lower.unwrap(), type7(&reps, 0.25), 1e-12),
            "{t}"
        );
        assert!(
            close(point.upper.unwrap(), type7(&reps, 0.75), 1e-12),
            "{t}"
        );
    }
    // Beyond the observed curve's last time (4) it is undefined; replicate 0's reached zero.
    assert_eq!(stratum.points[3].observed, None);
    assert!(close(
        stratum.points[1].observed.unwrap(),
        0.8 * 0.75,
        1e-15
    ));
    assert!(s.notes.is_empty(), "{:?}", s.notes);
}

#[test]
fn administrative_censoring_censors_both_sides_alike() {
    let mut r = request(vec![3.0, 5.0]);
    r.administrative_censoring = Some(3.5);
    let s = case().run(&r).unwrap();
    let stratum = &s.strata[0];
    // The censoring at 4 is now at 3.5, which is the largest time.
    assert_eq!(stratum.observed_last, 3.5);
    assert_eq!(stratum.points[1].observed, None);
    // Replicate 0: events 1, 2, 3 then two censorings at 3.5: 0.8 x 0.75 x (2/3) at 3, and
    // undefined at 5; replicate 1 reached zero at 2; replicate 2: an event at 1 and censorings.
    let at_three = [0.8 * 0.75 * (2.0 / 3.0), 0.0, 0.8];
    let point = &stratum.points[0];
    assert!(close(point.median.unwrap(), type7(&at_three, 0.5), 1e-12));
    assert_eq!(stratum.points[1].defined_replicates, 1);
    assert_eq!(stratum.points[1].median, Some(0.0));
    assert!(s.notes.contains(
        &"event times beyond 3.5 censored at 3.5, observed and simulated alike".to_string()
    ));
}

#[test]
fn an_absent_draw_leaves_its_replicates_curve_and_is_counted() {
    let mut c = case();
    c.simulated.get_mut(&c.records[0].key()).unwrap()[1] = Absent;
    let s = c.run(&request(vec![1.5])).unwrap();
    assert_eq!(s.strata[0].simulated_absent, 1);
    // Replicate 1 is four events at 2, still 1 at 1.5; the others 0.8 and 0.8.
    let point = &s.strata[0].points[0];
    assert!(close(point.median.unwrap(), 0.8, 1e-15));
    assert!(close(
        point.upper.unwrap(),
        type7(&[0.8, 1.0, 0.8], 0.75),
        1e-15
    ));
    assert_eq!(point.defined_replicates, 3);
    assert!(s.notes.contains(
        &"1 simulated event times absent (failed subject simulations), left out of their replicate's curve and counted"
            .to_string()
    ));
    let mut r = request(vec![1.5]);
    r.failure_policy = FailurePolicy::Refuse;
    assert_eq!(
        c.run(&r).unwrap_err(),
        "1 simulated event times are absent and the failure policy refuses the check"
    );
}

#[test]
fn records_without_an_event_time_treatment_are_refused_or_counted_by_name() {
    // A draw censored below a limit has no event-time treatment.
    let mut c = case();
    c.simulated.get_mut(&c.records[1].key()).unwrap()[2] = SimulatedValue::Censored;
    let error = c.run(&request(vec![1.0])).unwrap_err();
    assert!(
        error.starts_with("the simulated event time of subject b source row 1 in replicate 2 is censored below a limit"),
        "{error}"
    );
    // A draw censored above a limit its record does not declare (another design's simulation)
    // has no censoring time: refused by name, where it was a panic.
    let mut c = case();
    c.simulated.get_mut(&c.records[0].key()).unwrap()[1] = CensoredAbove;
    assert_eq!(
        c.run(&request(vec![1.0])).unwrap_err(),
        "subject a source row 1 in replicate 1: the simulated event time is censored above a \
         limit, and its record declares no upper limit: the simulation is not of the record's \
         events"
    );
    // A left-censored observed record neither.
    let mut c = case();
    c.records[3] = below("d", 1, E, 0.0, 3.0);
    let error = c.run(&request(vec![1.0])).unwrap_err();
    assert_eq!(
        error,
        "subject d source row 1: a left- or interval-censored event time has no treatment (only a right-censored one does)"
    );
    // A negative event time is not a time.
    let mut c = case();
    c.records[0].value = Some(-1.0);
    assert_eq!(
        c.run(&request(vec![1.0])).unwrap_err(),
        "subject a source row 1: the event time -1 is not a nonnegative time"
    );
    // A missing record is counted under its state; another endpoint's is not read.
    let mut c = case();
    c.records
        .push(other("f", 1, E, 0.0, PredictionRecordState::Missing));
    c.records.push(observed("g", 1, "other", 0.0, 1.0));
    let s = c.run(&request(vec![1.0])).unwrap();
    assert_eq!(s.other_states, BTreeMap::from([("missing".to_string(), 1)]));
    assert_eq!(s.strata[0].subjects, 5);
    // Nothing to compare is refused.
    let mut c = case();
    for r in &mut c.records {
        r.state = PredictionRecordState::Excluded;
    }
    assert_eq!(
        c.run(&request(vec![1.0])).unwrap_err(),
        "the endpoint `T` has no event or right-censored record to check"
    );
}

#[test]
fn strata_have_their_own_curves() {
    let mut c = case();
    for (i, name) in ["x", "y", "x", "y", "x"].iter().enumerate() {
        c.strata.insert(c.records[i].key(), (*name).into());
    }
    let s = c.run(&request(vec![2.5])).unwrap();
    let names: Vec<(&str, usize, usize)> = s
        .strata
        .iter()
        .map(|s| (s.name.as_str(), s.subjects, s.events))
        .collect();
    assert_eq!(names, vec![("x", 3, 1), ("y", 2, 2)]);
    // Stratum x: an event at 1 of 3, then censorings at 2 and 4: 2/3 at 2.5.
    assert!(close(
        s.strata[0].points[0].observed.unwrap(),
        2.0 / 3.0,
        1e-15
    ));
    // Stratum y: events at 2 and 3, the curve 1/2 at 2.5.
    assert_eq!(s.strata[1].points[0].observed, Some(0.5));
}

#[test]
fn every_problem_of_a_request_is_named() {
    let mut r = request(vec![2.0, 1.0]);
    r.schema_version = "y".into();
    r.administrative_censoring = Some(0.0);
    r.interval = 1.5;
    r.design_assumptions = " ".into();
    r.select = Some(RecordSelection {
        time: Some(TimeWindow {
            on: XVariable::Time,
            from: Some(1.0),
            to: None,
        }),
        ..Default::default()
    });
    let problems = r.problems();
    for says in [
        "schema_version: expected mantra.survival-vpc-request/v1alpha1, found y",
        "times: one or more strictly increasing nonnegative times",
        "administrative_censoring: 0 is not a positive time",
        "interval: 1.5 is not in (0, 1)",
        "design_assumptions: say what the simulations assume of follow-up and dropout",
    ] {
        assert!(problems.iter().any(|p| p == says), "{says}: {problems:?}");
    }
    assert!(problems.iter().any(|p| p
        .starts_with("select: a Kaplan-Meier check selects subjects by baseline covariates only")));
    assert_eq!(problems.len(), 6, "{problems:?}");
    assert!(case()
        .run(&r)
        .unwrap_err()
        .starts_with("the Kaplan-Meier VPC request is invalid: "));
    // A covariate selection reads no record time, and its own problems are named.
    let mut r = request(vec![-1.0]);
    r.select = Some(RecordSelection {
        covariates: vec![CovariateCondition::Levels {
            covariate: "ARM".into(),
            levels: vec![],
        }],
        ..Default::default()
    });
    assert_eq!(
        r.problems(),
        vec![
            "times: one or more strictly increasing nonnegative times",
            "select.covariates[0].levels: one or more"
        ]
    );
}
