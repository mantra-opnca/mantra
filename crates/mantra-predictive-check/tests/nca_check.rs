//! The NCA check (issue #87, `docs/nca-check.md`) on hand-built profiles and replicates: the
//! below-limit rule applied once, before any provider; each metric from MANTRA's sampled
//! reducers, recomputed here by hand (trapezoids, maxima, last positive samples); each replicate's
//! statistic formed from its own profiles first, then summarized; every profile without a value
//! kept in its denominator with its reason.

use mantra_data::SegmentedPopulation;
use mantra_engine::derived_metrics::sampled_profile::SampleInterpolation;
use mantra_engine::simulate::SimulationProvenance;
use mantra_engine::{PredictionRecordState, SimulatedRecord, SimulationReport};
use mantra_predictive_check::nca::{
    self, BlqCounts, BlqRule, BlqTreatment, DoseSelection, IvBolusC0, MetricCheck, MetricRequest,
    NcaCheckRequest, NcaMetric, NcaTime, ProfileEnd, ProfileRule, ProfileValue, Provider, Route,
    Statistic, NCA_REQUEST_SCHEMA,
};
use mantra_predictive_check::vpc::FailurePolicy;
use mantra_predictive_check::{nca_check, NcaSources};
use mantra_types::quantile::QuantileType;
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

fn close(a: Option<f64>, b: f64) {
    let a = a.unwrap_or_else(|| panic!("expected {b}, found none"));
    assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} != {b}");
}

/// Hyndman-Fan type 7, written out.
fn q7(values: &[f64], p: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let h = (v.len() - 1) as f64 * p;
    let lo = h.floor() as usize;
    let hi = (lo + 1).min(v.len() - 1);
    v[lo] + (h - lo as f64) * (v[hi] - v[lo])
}

fn trapezoid(samples: &[(f64, f64)]) -> f64 {
    samples
        .windows(2)
        .map(|w| 0.5 * (w[0].1 + w[1].1) * (w[1].0 - w[0].0))
        .sum()
}

/// A population read straight from its subjects' records (no event-document validation, so a
/// legacy dose kind can be given as it would be migrated).
fn population(subjects: Value) -> SegmentedPopulation {
    let total = subjects
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["events"].as_array().unwrap().len())
        .sum::<usize>();
    serde_json::from_value(json!({"subjects": subjects, "total_records": total})).unwrap()
}

fn rec(subject: &str, row: usize, time: f64, event: Value) -> Value {
    let mut r = json!({"subject": subject, "time": time, "order": null, "source_row": row});
    for (k, v) in event.as_object().unwrap() {
        r[k] = v.clone();
    }
    r
}

fn obs(subject: &str, row: usize, time: f64, value: f64) -> Value {
    rec(
        subject,
        row,
        time,
        json!({"kind": "observation", "value": value}),
    )
}

fn blq(subject: &str, row: usize, time: f64) -> Value {
    rec(
        subject,
        row,
        time,
        json!({"kind": "censored_observation", "direction": "left", "lloq": 0.5}),
    )
}

fn oral(subject: &str, row: usize, time: f64, amount: f64) -> Value {
    rec(
        subject,
        row,
        time,
        json!({"kind": "dose", "administration": "extravascular", "amount": amount}),
    )
}

/// n1: oral 100 at 0, a predose sample below the limit, a missing and an excluded record, a
/// terminal sample below the limit. n2: an IV bolus of 50 with a sample below the limit between
/// quantifiable ones. n3: two oral doses, one sample before the second. n4: a dose and nothing.
fn design() -> SegmentedPopulation {
    population(json!([
        {"subject": "n1", "events": [
            oral("n1", 1, 0.0, 100.0), blq("n1", 2, 0.0), obs("n1", 3, 1.0, 4.0),
            obs("n1", 4, 2.0, 6.0), obs("n1", 5, 4.0, 3.0),
            rec("n1", 6, 6.0, json!({"kind": "missing_observation"})),
            obs("n1", 7, 8.0, 1.0),
            rec("n1", 8, 10.0, json!({"kind": "excluded_observation", "reason": "hemolysed"})),
            blq("n1", 9, 12.0)]},
        {"subject": "n2", "events": [
            rec("n2", 11, 0.0, json!({"kind": "dose", "administration": "iv", "amount": 50.0})),
            obs("n2", 12, 1.0, 8.0), obs("n2", 13, 2.0, 4.0), obs("n2", 14, 4.0, 2.0),
            blq("n2", 15, 8.0), obs("n2", 16, 12.0, 0.6)]},
        {"subject": "n3", "events": [
            oral("n3", 21, 0.0, 100.0), obs("n3", 22, 2.0, 5.0), oral("n3", 23, 24.0, 100.0),
            obs("n3", 24, 26.0, 7.0), obs("n3", 25, 30.0, 2.0)]},
        {"subject": "n4", "events": [oral("n4", 31, 0.0, 100.0)]}
    ]))
}

/// The observed records of `design` (subject, row, observed value or `None` below the limit).
const RECORDS: [(&str, usize, Option<f64>); 13] = [
    ("n1", 2, None),
    ("n1", 3, Some(4.0)),
    ("n1", 4, Some(6.0)),
    ("n1", 5, Some(3.0)),
    ("n1", 7, Some(1.0)),
    ("n1", 9, None),
    ("n2", 12, Some(8.0)),
    ("n2", 13, Some(4.0)),
    ("n2", 14, Some(2.0)),
    ("n2", 15, None),
    ("n2", 16, Some(0.6)),
    ("n3", 22, Some(5.0)),
    ("n3", 24, Some(7.0)),
];

/// Replicate r draws (1 + r) times each observed value, 0.2 where the observed value is below the
/// limit (below the request's 0.5 there too); n3's sample after its second dose and n1's missing
/// and excluded records are drawn as well. `absent` subject-replicates have no record.
fn simulation(replicates: usize, absent: &[(&str, usize)]) -> SimulationReport {
    let mut records = Vec::new();
    for rep in 0..replicates {
        let extra = [
            ("n1", 6, Some(9.0)),
            ("n1", 8, Some(9.0)),
            ("n3", 25, Some(2.0)),
        ];
        for (s, row, value) in RECORDS.iter().chain(&extra) {
            if absent.contains(&(*s, rep)) {
                continue;
            }
            records.push(SimulatedRecord {
                cause: None,
                replicate: rep,
                subject: SubjectId(s.to_string()),
                time: 0.0,
                source_row: *row,
                endpoint: None,
                prediction: 0.0,
                simulated_observation: Some(value.map_or(0.2, |v| v * (1 + rep) as f64)),
                record_state: PredictionRecordState::Observed,
                lloq: None,
                uloq: None,
                hidden_state: None,
                eta: Vec::new(),
                mixture_class: None,
                grid: false,
            });
        }
    }
    SimulationReport {
        frem: None,
        schema_version: "mantra.simulation-report/v1alpha1".into(),
        model_id: SemanticId("nca".into()),
        model_hash: "sha256:model".into(),
        provenance: SimulationProvenance {
            process_noise: None,
            event_processes: None,
            rng_algorithm: "none".into(),
            seed: 87,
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

fn mantra(metric: NcaMetric) -> MetricRequest {
    MetricRequest {
        metric,
        provider: Provider::Mantra,
    }
}

fn request() -> NcaCheckRequest {
    NcaCheckRequest {
        schema_version: NCA_REQUEST_SCHEMA.into(),
        endpoint: None,
        time: NcaTime::Actual,
        profiles: ProfileRule {
            doses: DoseSelection::First,
            end: ProfileEnd::NextDose,
        },
        metrics: [
            NcaMetric::Cmax,
            NcaMetric::Tmax,
            NcaMetric::Cmin,
            NcaMetric::Tmin,
            NcaMetric::Clast,
            NcaMetric::Tlast,
            NcaMetric::Auclast,
        ]
        .into_iter()
        .map(mantra)
        .collect(),
        integration: SampleInterpolation::LinearTrapezoid,
        blq: BlqRule {
            predose: BlqTreatment::Zero,
            postdose: BlqTreatment::HalfLloq,
            terminal: BlqTreatment::Exclude,
        },
        simulated_lloq: Some(0.5),
        terminal: None,
        iv_bolus_c0: IvBolusC0::None,
        tau: None,
        statistics: vec![
            Statistic::Mean,
            Statistic::Quantile { probability: 0.5 },
            Statistic::GeometricMean,
        ],
        quantile_type: QuantileType::Type7,
        interval: 0.5,
        minimum_profiles: 2,
        design_assumptions: "dosing and sampling as recorded".into(),
        failure_policy: FailurePolicy::KeepInDenominator,
    }
}

fn check(
    population: &SegmentedPopulation,
    simulation: &SimulationReport,
    request: &NcaCheckRequest,
) -> Result<nca::NcaCheckSummary, String> {
    nca_check(
        NcaSources {
            endpoints: &["DV".to_string()],
            model_hash: "sha256:model",
            population,
            time_unit: Some("h".into()),
            simulation,
        },
        request,
        None,
    )
}

fn metric(summary: &nca::NcaCheckSummary, m: NcaMetric) -> &MetricCheck {
    summary.metrics.iter().find(|c| c.metric == m).unwrap()
}

/// n1's and n2's samples after the below-limit rule, the values scaled by `k`: n1's predose
/// sample is zero and its terminal one left out; n2's sample between quantifiable ones is half
/// the limit.
fn treated(k: f64) -> [Vec<(f64, f64)>; 2] {
    [
        vec![
            (0.0, 0.0),
            (1.0, 4.0 * k),
            (2.0, 6.0 * k),
            (4.0, 3.0 * k),
            (8.0, 1.0 * k),
        ],
        vec![
            (1.0, 8.0 * k),
            (2.0, 4.0 * k),
            (4.0, 2.0 * k),
            (8.0, 0.25),
            (12.0, 0.6 * k),
        ],
    ]
}

#[test]
fn each_metric_is_checked_per_profile_and_per_replicate_statistic() {
    let population = design();
    // Replicate 2 has no record of n2 (its simulation failed).
    let simulation = simulation(3, &[("n2", 2)]);
    let summary = check(&population, &simulation, &request()).unwrap();
    assert_eq!(summary.schema_version, "mantra.nca-check-summary/v1alpha1");
    assert_eq!((summary.endpoint.as_str(), summary.replicates), ("DV", 3));
    assert_eq!(summary.time_unit.as_deref(), Some("h"));
    assert_eq!(summary.absent_simulated_profiles, 1);
    assert!(summary.notes[0].starts_with("1 simulated profiles have no value at some record"));

    // The profiles: the first dose of n1, n2 and n3; n4 has no record.
    let ids: Vec<&str> = summary.profiles.iter().map(|p| p.id.as_str()).collect();
    assert_eq!(ids, ["n1#1", "n2#1", "n3#1"]);
    let n1 = &summary.profiles[0];
    assert_eq!((n1.records, n1.missing, n1.excluded), (6, 1, 1));
    assert_eq!(n1.route, Route::Extravascular);
    assert_eq!(n1.dose_amount, Some(100.0));
    assert_eq!(
        n1.blq,
        BlqCounts {
            predose: 1,
            postdose: 0,
            terminal: 1,
            substituted: 1,
            excluded: 1
        }
    );
    let n2 = &summary.profiles[1];
    assert_eq!(n2.route, Route::IvBolus);
    assert_eq!(
        n2.blq,
        BlqCounts {
            postdose: 1,
            substituted: 1,
            ..BlqCounts::default()
        }
    );
    // n3's first profile ends at its second dose: one sample.
    assert_eq!(summary.profiles[2].records, 1);

    // Each metric by hand on n1 and n2; n3's single sample has none.
    let expect = |k: f64| -> Vec<[f64; 7]> {
        treated(k)
            .iter()
            .map(|s| {
                let (tmax, cmax) =
                    s.iter().fold(
                        (0.0, f64::MIN),
                        |m, x| if x.1 > m.1 { (x.0, x.1) } else { m },
                    );
                let (tmin, cmin) =
                    s.iter().fold(
                        (0.0, f64::MAX),
                        |m, x| if x.1 < m.1 { (x.0, x.1) } else { m },
                    );
                let last = *s.iter().rev().find(|x| x.1 > 0.0).unwrap();
                [cmax, tmax, cmin, tmin, last.1, last.0, trapezoid(s)]
            })
            .collect()
    };
    let order = [
        NcaMetric::Cmax,
        NcaMetric::Tmax,
        NcaMetric::Cmin,
        NcaMetric::Tmin,
        NcaMetric::Clast,
        NcaMetric::Tlast,
        NcaMetric::Auclast,
    ];
    let observed = expect(1.0);
    // AUClast of n1 by hand: 2 + 5 + 9 + 8.
    assert_eq!(observed[0][6], 24.0);
    let reps = [expect(1.0), expect(2.0), expect(3.0)];
    for (m, name) in order.iter().enumerate() {
        let c = metric(&summary, *name);
        assert_eq!(c.provider, Provider::Mantra);
        assert_eq!(c.observed_estimable, 2, "{name:?}");
        assert_eq!(
            c.observed_not_estimable.values().sum::<usize>(),
            1,
            "{name:?}"
        );
        // n3 in each replicate, and n2 in replicate 2.
        assert_eq!(
            c.simulated_not_estimable.values().sum::<usize>(),
            4,
            "{name:?}"
        );
        assert_eq!(c.simulated_not_estimable.get("simulation_absent"), Some(&1));
        assert_eq!(c.simulated_estimable_range, [1, 2]);
        let values = [observed[0][m], observed[1][m]];
        // Mean, median and (for a concentration) the geometric mean of the two observed values.
        close(c.observed[0].value, 0.5 * (values[0] + values[1]));
        close(c.observed[1].value, q7(&values, 0.5));
        if name.is_time() {
            assert_eq!(
                c.observed[2].undefined.as_deref(),
                Some("a geometric mean of a time is not formed")
            );
            assert_eq!(c.simulated[2].defined_replicates, 0);
        } else if values.iter().any(|v| *v <= 0.0) {
            // n1's Cmin is its predose zero.
            assert_eq!(
                c.observed[2].undefined.as_deref(),
                Some("a value not positive")
            );
        } else {
            close(c.observed[2].value, (values[0] * values[1]).sqrt());
        }
        // Each replicate's mean of its own profiles; replicate 2 has one estimable profile, fewer
        // than the two a statistic needs.
        let means: Vec<f64> = reps[..2]
            .iter()
            .map(|r| 0.5 * (r[0][m] + r[1][m]))
            .collect();
        let s = &c.simulated[0];
        assert_eq!(s.replicate_values.len(), 3);
        assert_eq!(s.replicate_values[2], None);
        assert_eq!(s.defined_replicates, 2);
        close(s.median, q7(&means, 0.5));
        close(s.lower, q7(&means, 0.25));
        close(s.upper, q7(&means, 0.75));
        let mean = 0.5 * (values[0] + values[1]);
        let below = means.iter().filter(|v| **v < mean).count() as f64;
        let ties = means.iter().filter(|v| **v == mean).count() as f64;
        close(s.observed_percentile, (below + 0.5 * ties) / 2.0);
        // n1's own profile in its three replicates.
        let p = &c.profiles[0];
        assert_eq!(p.profile, "n1#1");
        assert_eq!(p.defined_replicates, 3);
        close(p.observed.value, observed[0][m]);
        let sims: Vec<f64> = reps.iter().map(|r| r[0][m]).collect();
        close(p.median, q7(&sims, 0.5));
        // n3 has no value and no percentile.
        assert_eq!(c.profiles[2].observed.value, None);
        assert_eq!(c.profiles[2].percentile, None);
    }
    // The IV bolus profile starts after its dose: its area misses the leading part.
    let auc = metric(&summary, NcaMetric::Auclast);
    assert_eq!(
        auc.profiles[1].observed.flags,
        vec!["leading_area_missing".to_string()]
    );
    assert!(auc.profiles[0].observed.flags.is_empty());

    assert_eq!(summary.providers.len(), 1);
    assert_eq!(summary.providers[0].provider, Provider::Mantra);
    assert_eq!(summary.sources["model_hash"], "sha256:model");
    assert_eq!(summary.sources["simulation_seed"], "87");
}

// ---------------------------------------------------------------------------------------------
// Profiles: which doses start one and where it ends
// ---------------------------------------------------------------------------------------------

fn rule(doses: DoseSelection, end: ProfileEnd) -> NcaCheckRequest {
    NcaCheckRequest {
        profiles: ProfileRule { doses, end },
        ..request()
    }
}

/// Each profile's id and its records' times after the dose.
fn windows(population: &SegmentedPopulation, request: &NcaCheckRequest) -> Vec<(String, Vec<f64>)> {
    nca::profiles(population, "DV", "DV", request)
        .unwrap()
        .into_iter()
        .map(|p| (p.id, p.records.iter().map(|r| r.1).collect()))
        .collect()
}

fn two_doses() -> SegmentedPopulation {
    let mut other = obs("m", 9, 5.0, 99.0);
    other["endpoint"] = json!("OTHER");
    let mut other_right = rec(
        "m",
        10,
        6.0,
        json!({"kind": "censored_observation", "direction": "right", "uloq": 3.0}),
    );
    other_right["endpoint"] = json!("OTHER");
    population(json!([{"subject": "m", "events": [
        // Two records at one time are one dose of their summed amount.
        oral("m", 1, 0.0, 50.0), oral("m", 2, 0.0, 50.0),
        obs("m", 3, 1.0, 2.0), obs("m", 4, 4.0, 3.0), other, other_right, obs("m", 5, 11.0, 1.0),
        oral("m", 6, 12.0, 80.0),
        obs("m", 7, 13.0, 5.0), obs("m", 8, 20.0, 2.0), obs("m", 11, 30.0, 1.0)]}]))
}

#[test]
fn a_profile_is_a_dose_s_window_by_the_declared_rule() {
    let p = two_doses();
    let w = |doses, end| windows(&p, &rule(doses, end));
    use DoseSelection::{Each, First, Last};
    use ProfileEnd::{Duration, LastRecord, NextDose};
    assert_eq!(
        w(First, NextDose),
        vec![("m#1".into(), vec![1.0, 4.0, 11.0])]
    );
    assert_eq!(
        w(Last, NextDose),
        vec![("m#2".into(), vec![1.0, 8.0, 18.0])]
    );
    assert_eq!(
        w(Each, NextDose),
        vec![
            ("m#1".into(), vec![1.0, 4.0, 11.0]),
            ("m#2".into(), vec![1.0, 8.0, 18.0])
        ]
    );
    assert_eq!(
        w(First, LastRecord),
        vec![("m#1".into(), vec![1.0, 4.0, 11.0, 13.0, 20.0, 30.0])]
    );
    // A duration includes its end, and stops before a next dose that comes first.
    assert_eq!(
        w(Each, Duration { length: 4.0 }),
        vec![("m#1".into(), vec![1.0, 4.0]), ("m#2".into(), vec![1.0])]
    );
    assert_eq!(
        w(Each, Duration { length: 15.0 }),
        vec![
            ("m#1".into(), vec![1.0, 4.0, 11.0]),
            ("m#2".into(), vec![1.0, 8.0])
        ]
    );
    let profiles = nca::profiles(&p, "DV", "DV", &rule(Each, NextDose)).unwrap();
    assert_eq!(profiles[0].dose_amount, Some(100.0));
    assert_eq!(profiles[1].dose_amount, Some(80.0));
    assert_eq!((profiles[1].dose_index, profiles[1].dose_time), (2, 12.0));
}

#[test]
fn a_dose_s_route_and_amount_are_read_from_its_record() {
    let route_of = |dose: Value| {
        let p = population(json!([{"subject": "r", "events": [
            rec("r", 1, 0.0, dose), obs("r", 2, 1.0, 1.0)]}]));
        nca::profiles(&p, "DV", "DV", &request()).map(|v| (v[0].route, v[0].dose_amount))
    };
    assert_eq!(
        route_of(json!({"kind": "dose", "administration": "iv", "amount": 10.0, "duration": 2.0})),
        Ok((Route::IvInfusion { duration: 2.0 }, Some(10.0)))
    );
    assert_eq!(
        route_of(json!({"kind": "dose", "administration": "iv", "amount": 10.0, "rate": 4.0})),
        Ok((Route::IvInfusion { duration: 2.5 }, Some(10.0)))
    );
    // A rate and a duration give the amount.
    assert_eq!(
        route_of(json!({"kind": "dose", "administration": "iv", "rate": 4.0, "duration": 2.0})),
        Ok((Route::IvInfusion { duration: 2.0 }, Some(8.0)))
    );
    assert_eq!(
        route_of(json!({"kind": "bolus_dose", "amount": 3.0})),
        Ok((Route::IvBolus, Some(3.0)))
    );
    assert_eq!(
        route_of(json!({"kind": "extravascular_dose", "amount": 4.0})),
        Ok((Route::Extravascular, Some(4.0)))
    );
    let err = route_of(json!({"kind": "infusion_start", "rate": 1.0})).unwrap_err();
    assert!(
        err.contains("subject r source row 1: a legacy infusion record carries no amount"),
        "{err}"
    );
    let mixed = population(json!([{"subject": "x", "events": [
        oral("x", 1, 0.0, 1.0),
        rec("x", 2, 0.0, json!({"kind": "dose", "administration": "iv", "amount": 1.0})),
        obs("x", 3, 1.0, 1.0)]}]));
    let err = nca::profiles(&mixed, "DV", "DV", &request()).unwrap_err();
    assert_eq!(
        err,
        "subject x at time 0: doses of different routes at one time make no NCA profile"
    );
}

#[test]
fn records_with_no_nca_treatment_are_refused_by_name() {
    let refused = |record: Value| {
        let p = population(json!([{"subject": "q", "events": [oral("q", 1, 0.0, 1.0), record]}]));
        nca::profiles(&p, "DV", "DV", &request()).unwrap_err()
    };
    let err = refused(rec(
        "q",
        2,
        1.0,
        json!({"kind": "censored_observation", "direction": "right", "uloq": 3.0}),
    ));
    assert!(
        err.contains("subject q source row 2: a Right-censored record has no NCA treatment"),
        "{err}"
    );
    let err = refused(rec(
        "q",
        3,
        1.0,
        json!({"kind": "aggregate_observation", "value": 2.0}),
    ));
    assert!(
        err.contains("subject q source row 3: an aggregate record summarizes a sample"),
        "{err}"
    );
}

#[test]
fn nominal_times_are_read_where_declared_and_never_filled_in() {
    let nominal = NcaCheckRequest {
        time: NcaTime::Nominal,
        ..request()
    };
    let with_nominal = |v: Value, t: f64| {
        let mut v = v;
        v["nominal_time"] = json!(t);
        v
    };
    let p = population(json!([{"subject": "t", "events": [
        with_nominal(oral("t", 1, 0.2, 1.0), 0.0),
        with_nominal(obs("t", 2, 1.1, 1.0), 1.0),
        with_nominal(obs("t", 3, 2.3, 1.0), 2.0)]}]));
    assert_eq!(windows(&p, &nominal), vec![("t#1".into(), vec![1.0, 2.0])]);
    assert_eq!(windows(&p, &request())[0].1, vec![1.1 - 0.2, 2.3 - 0.2]);
    let p = population(json!([{"subject": "t", "events": [
        with_nominal(oral("t", 1, 0.0, 1.0), 0.0), obs("t", 2, 1.0, 1.0)]}]));
    let err = nca::profiles(&p, "DV", "DV", &nominal).unwrap_err();
    assert!(
        err.contains("subject t source row 2: the record has no nominal_time"),
        "{err}"
    );
    let p = population(json!([{"subject": "t", "events": [
        oral("t", 1, 0.0, 1.0), with_nominal(obs("t", 2, 1.0, 1.0), 1.0)]}]));
    let err = nca::profiles(&p, "DV", "DV", &nominal).unwrap_err();
    assert!(
        err.contains(
            "subject t: the dose at time 0 has no nominal_time and the check reads nominal times"
        ),
        "{err}"
    );
}

// ---------------------------------------------------------------------------------------------
// Requests and sources refused by name
// ---------------------------------------------------------------------------------------------

#[test]
fn every_problem_of_a_request_is_named() {
    let bad = NcaCheckRequest {
        schema_version: "mantra.nca-check-request/v0".into(),
        metrics: vec![
            mantra(NcaMetric::Cmax),
            mantra(NcaMetric::Cmax),
            mantra(NcaMetric::LambdaZ),
            MetricRequest {
                metric: NcaMetric::Auctau,
                provider: Provider::Opnca,
            },
            mantra(NcaMetric::Auclast),
        ],
        iv_bolus_c0: IvBolusC0::BackExtrapolate,
        profiles: ProfileRule {
            doses: DoseSelection::First,
            end: ProfileEnd::Duration { length: -1.0 },
        },
        statistics: vec![Statistic::Quantile { probability: 1.0 }],
        interval: 0.0,
        minimum_profiles: 0,
        design_assumptions: " ".into(),
        ..request()
    };
    let problems = bad.problems();
    for expected in [
        "schema_version: expected mantra.nca-check-request/v1alpha1, found mantra.nca-check-request/v0",
        "metrics: cmax from Mantra is requested twice",
        "metrics: MANTRA's sampled reducers do not compute lambda_z",
        "terminal: lambda_z reads the terminal slope; declare its selection rule",
        "tau: auctau is a steady-state metric; declare the dosing interval",
        "iv_bolus_c0: MANTRA's reducers do not back-extrapolate",
        "profiles.end.length: -1 is not a positive length",
        "statistics: probability 1 is not in (0, 1)",
        "interval: 0 is not in (0, 1)",
        "minimum_profiles: at least one",
        "design_assumptions: say what the simulations assume",
    ] {
        assert!(
            problems.iter().any(|p| p.contains(expected)),
            "missing `{expected}` in {problems:#?}"
        );
    }
    let bad = NcaCheckRequest {
        metrics: Vec::new(),
        statistics: Vec::new(),
        terminal: Some(nca::TerminalRule {
            minimum_points: 1,
            adjusted_r2_tolerance: -1.0,
            exclude_tmax: false,
            minimum_adjusted_r2: None,
            maximum_extrapolated_percent: None,
        }),
        tau: Some(f64::INFINITY),
        ..request()
    };
    let problems = bad.problems();
    for expected in [
        "metrics: at least one",
        "statistics: at least one",
        "terminal.minimum_points: at least two",
        "terminal.adjusted_r2_tolerance: not negative",
        "tau: inf is not a positive length",
    ] {
        assert!(
            problems.iter().any(|p| p == expected),
            "missing `{expected}` in {problems:#?}"
        );
    }
    assert!(request().problems().is_empty());
}

#[test]
fn what_the_check_cannot_read_is_refused_by_name() {
    let population = design();
    let simulation = simulation(2, &[]);
    let err = check(
        &population,
        &SimulationReport {
            model_hash: "sha256:other".into(),
            ..simulation.clone()
        },
        &request(),
    )
    .unwrap_err();
    assert_eq!(
        err,
        "the simulation is of the model with semantic hash sha256:other, not the checked model (sha256:model)"
    );
    let err = check(
        &population,
        &simulation,
        &NcaCheckRequest {
            interval: 2.0,
            ..request()
        },
    )
    .unwrap_err();
    assert_eq!(
        err,
        "the NCA check request is invalid: interval: 2 is not in (0, 1)"
    );
    let err = check(
        &population,
        &simulation,
        &NcaCheckRequest {
            endpoint: Some("CP".into()),
            ..request()
        },
    )
    .unwrap_err();
    assert_eq!(err, "the model has no endpoint `CP` (it has DV)");
    let err = nca_check(
        NcaSources {
            endpoints: &["DV".to_string(), "CP".to_string()],
            model_hash: "sha256:model",
            population: &population,
            time_unit: None,
            simulation: &simulation,
        },
        &request(),
        None,
    )
    .unwrap_err();
    assert_eq!(err, "the model has 2 endpoints: name one (DV, CP)");
    let doses_only =
        self::population(json!([{"subject": "n4", "events": [oral("n4", 31, 0.0, 1.0)]}]));
    let err = check(&doses_only, &simulation, &request()).unwrap_err();
    assert_eq!(
        err,
        "no subject has a record of `DV` after a dose: there is no profile to check"
    );
    let one = self::simulation(1, &[]);
    let err = check(&population, &one, &request()).unwrap_err();
    assert_eq!(
        err,
        "an NCA check needs at least two simulated replicates (1 given)"
    );
    let with_opnca = NcaCheckRequest {
        metrics: vec![MetricRequest {
            metric: NcaMetric::Cmax,
            provider: Provider::Opnca,
        }],
        ..request()
    };
    let err = check(&population, &simulation, &with_opnca).unwrap_err();
    assert_eq!(
        err,
        "the request names opnca as a provider and no opnca binary was given"
    );
    let refuse = NcaCheckRequest {
        failure_policy: FailurePolicy::Refuse,
        ..request()
    };
    let absent = self::simulation(2, &[("n1", 1)]);
    let err = check(&population, &absent, &refuse).unwrap_err();
    assert_eq!(
        err,
        "profile n1#1 has no simulated value in replicate 1 and the failure policy refuses"
    );
    // A simulated record the design does not have.
    let mut stray = simulation.clone();
    let mut extra = stray.records[0].clone();
    extra.source_row = 999;
    stray.records.push(extra);
    let err = check(&population, &stray, &request()).unwrap_err();
    assert!(
        err.contains("(subject n1, row 999, endpoint DV) the observed design does not"),
        "{err}"
    );
}

// ---------------------------------------------------------------------------------------------
// The treatments and reducers on their own
// ---------------------------------------------------------------------------------------------

#[test]
fn simulated_values_beyond_a_limit_take_the_profile_s_treatment() {
    let population = design();
    let mut simulation = simulation(2, &[]);
    for r in simulation.records.iter_mut() {
        // n1's predose sample censored below its own limit in replicate 0; n2's 12 h sample above
        // an upper limit in replicate 1.
        if r.replicate == 0 && r.subject.0 == "n1" && r.source_row == 2 {
            r.record_state = PredictionRecordState::Censored;
            r.lloq = Some(0.5);
        }
        if r.replicate == 1 && r.subject.0 == "n2" && r.source_row == 16 {
            r.record_state = PredictionRecordState::Censored;
            r.uloq = Some(1.0);
            r.simulated_observation = Some(1.2);
        }
    }
    let request = NcaCheckRequest {
        blq: BlqRule {
            predose: BlqTreatment::LloqOverSqrt2,
            postdose: BlqTreatment::Zero,
            terminal: BlqTreatment::Exclude,
        },
        ..request()
    };
    let summary = check(&population, &simulation, &request).unwrap();
    let cmin = metric(&summary, NcaMetric::Cmin);
    // n1's predose sample is the limit over sqrt 2, on both sides; n2's sample between
    // quantifiable ones is zero.
    close(cmin.profiles[0].observed.value, 0.5 / 2f64.sqrt());
    close(cmin.profiles[0].median, 0.5 / 2f64.sqrt());
    close(cmin.profiles[1].observed.value, 0.0);
    // n2 above its upper limit in replicate 1 has no profile there.
    let cmax = metric(&summary, NcaMetric::Cmax);
    assert_eq!(
        cmax.simulated_not_estimable.get("above_upper_limit"),
        Some(&1)
    );
    assert_eq!(cmax.profiles[1].defined_replicates, 1);
}

#[test]
fn the_reducers_follow_the_nca_conventions() {
    use nca::mantra_metric;
    let linear = SampleInterpolation::LinearTrapezoid;
    let s = [(0.0, 0.0), (1.0, 4.0), (2.0, 2.0), (4.0, 1.0), (6.0, 0.0)];
    // AUClast to the last positive sample: by log-down on the falling segments.
    let log_down = |y1: f64, y2: f64, dt: f64| (y1 - y2) * dt / mantra_types::math::ln(y1 / y2);
    let a = mantra_metric(
        NcaMetric::Auclast,
        &s,
        Route::Extravascular,
        SampleInterpolation::LinearUpLogDown,
    );
    close(
        a.value,
        2.0 + log_down(4.0, 2.0, 1.0) + log_down(2.0, 1.0, 2.0),
    );
    let a = mantra_metric(NcaMetric::Auclast, &s, Route::Extravascular, linear);
    close(a.value, 2.0 + 3.0 + 3.0);
    // One positive sample at the start: no area.
    let one = mantra_metric(
        NcaMetric::Auclast,
        &[(1.0, 3.0), (2.0, 0.0)],
        Route::Extravascular,
        linear,
    );
    assert_eq!(
        (one.value, one.status.as_str()),
        (None, "one_sample_to_tlast")
    );
    // No positive sample: no last sample and no area.
    let none = mantra_metric(
        NcaMetric::Auclast,
        &[(1.0, 0.0), (2.0, 0.0)],
        Route::Extravascular,
        linear,
    );
    assert_eq!(none.status, "no_positive_sample");
    let none = mantra_metric(
        NcaMetric::Tlast,
        &[(1.0, 0.0), (2.0, 0.0)],
        Route::Extravascular,
        linear,
    );
    assert_eq!(none.status, "no_positive_sample");
    let other = mantra_metric(NcaMetric::HalfLife, &s, Route::Extravascular, linear);
    assert_eq!(other.status, "MANTRA does not compute half_life");
    let tmin = mantra_metric(NcaMetric::Tmin, &s[1..], Route::Extravascular, linear);
    close(tmin.value, 6.0);

    // The tokens a request and opnca share, and opnca's names.
    let all = [
        (NcaMetric::Cmax, "cmax", "Cmax"),
        (NcaMetric::Tmax, "tmax", "Tmax"),
        (NcaMetric::Cmin, "cmin", "Cmin"),
        (NcaMetric::Tmin, "tmin", "Tmin"),
        (NcaMetric::Clast, "clast", "Clast"),
        (NcaMetric::Tlast, "tlast", "Tlast"),
        (NcaMetric::Auclast, "auclast", "AucLast"),
        (NcaMetric::LambdaZ, "lambda_z", "LambdaZ"),
        (NcaMetric::HalfLife, "half_life", "HalfLife"),
        (NcaMetric::AucinfObs, "aucinf_obs", "AucInfObs"),
        (NcaMetric::AucinfPred, "aucinf_pred", "AucInfPred"),
        (
            NcaMetric::PctAucExtrapolated,
            "pct_auc_extrapolated",
            "PctAucExtrapolated",
        ),
        (NcaMetric::Cl, "cl", "Cl"),
        (NcaMetric::ClF, "cl_f", "ClOverF"),
        (NcaMetric::Vz, "vz", "Vz"),
        (NcaMetric::VzF, "vz_f", "VzOverF"),
        (NcaMetric::MrtInf, "mrt_inf", "MrtInf"),
        (NcaMetric::Auctau, "auctau", "AucTau"),
        (NcaMetric::Cavgss, "cavgss", "Cavgss"),
        (
            NcaMetric::FluctuationPct,
            "fluctuation_pct",
            "FluctuationPct",
        ),
        (NcaMetric::SwingPct, "swing_pct", "SwingPct"),
    ];
    for (m, token, name) in all {
        assert_eq!((m.token().as_str(), m.opnca_name()), (token, name));
    }
    let count = |f: fn(NcaMetric) -> bool| all.iter().filter(|(m, ..)| f(*m)).count();
    assert_eq!(count(NcaMetric::mantra_computes), 7);
    assert_eq!(count(NcaMetric::terminal), 10);
    assert_eq!(count(NcaMetric::steady_state), 4);
    assert_eq!(count(NcaMetric::dose_dependent), 4);
    assert_eq!(count(NcaMetric::is_time), 3);
    assert_eq!(Statistic::Quantile { probability: 0.05 }.label(), "p5");
    assert_eq!(Statistic::Mean.label(), "mean");
    assert_eq!(Statistic::GeometricMean.label(), "geometric mean");
    assert_eq!(nca::percentile_of(1.0, &[]), None);
    assert_eq!(
        nca::treat(
            &[(1.0, ProfileValue::Value(1.0)), (2.0, ProfileValue::Above)],
            &request().blq
        )
        .samples,
        Err("above_upper_limit".to_string())
    );
    let predose_without_limit = nca::treat(
        &[
            (0.0, ProfileValue::Below { lloq: None }),
            (1.0, ProfileValue::Value(1.0)),
        ],
        &BlqRule {
            predose: BlqTreatment::LloqOverSqrt2,
            postdose: BlqTreatment::Zero,
            terminal: BlqTreatment::Zero,
        },
    );
    assert_eq!(
        predose_without_limit.samples,
        Err("below_limit_without_limit".to_string())
    );
    assert_eq!(predose_without_limit.blq.predose, 1);
}

/// A time-grid record of the simulation is not of the design: it is left out of every profile,
/// whatever it drew, and counted in a note.
#[test]
fn a_time_grid_record_is_left_out_of_the_profiles_and_counted() {
    let population = design();
    let simulation = simulation(3, &[]);
    let plain = check(&population, &simulation, &request()).unwrap();
    let mut gridded = simulation.clone();
    let mut grid = gridded.records[0].clone();
    grid.grid = true;
    grid.simulated_observation = Some(1.0e6);
    gridded.records.push(grid);
    let summary = check(&population, &gridded, &request()).unwrap();
    assert_eq!(summary.metrics, plain.metrics);
    assert_eq!(
        summary.notes[0],
        "1 time-grid records of the simulation are not profiled: the check profiles the design's \
         records"
    );
    assert!(!plain.notes.iter().any(|n| n.contains("time-grid")));
}
