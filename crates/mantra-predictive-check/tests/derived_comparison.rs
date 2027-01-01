//! The `comparison` view of a derived-metric check (issue #486, `docs/vpc.md`): each subject's
//! metric among its own simulations and each population statistic among the replicates', on
//! hand-built visits whose maxima, episode counts, ranks and statistics are written out here.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::{PredictionRecordState as S, SimulatedRecord, SimulationReport};
use mantra_predictive_check::derived::{
    summarize, ComparisonStratum, DerivedInputs, DerivedMetricVpcRequest, DerivedMetricVpcSummary,
    ViewSummary, SIMULATION_ABSENT,
};
use mantra_predictive_check::records::CheckRecord;
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};
use std::collections::BTreeMap;

const TIMES: [f64; 3] = [1.0, 2.0, 4.0];

fn population(ids: &[&str]) -> SegmentedPopulation {
    let records: Vec<Value> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| {
            json!({"subject": id, "time": 0.0, "order": 0, "source_row": 1000 + i,
                   "kind": "dose", "administration": "iv", "amount": 100.0})
        })
        .collect();
    let doc = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [],
        "records": records,
    });
    let bytes = serde_json::to_vec(&doc).unwrap();
    compile_event_document(&load_event_document(&bytes).unwrap().document).unwrap()
}

/// Each subject's visits at 1, 2 and 4 h; `None` is a missing visit.
fn records(table: &[(&str, [Option<f64>; 3])]) -> Vec<CheckRecord> {
    let mut out = Vec::new();
    for (i, (s, values)) in table.iter().enumerate() {
        for (j, v) in values.iter().enumerate() {
            out.push(CheckRecord {
                subject: (*s).into(),
                source_row: 10 * (i + 1) + j,
                endpoint: "CP".into(),
                time: TIMES[j],
                pred: None,
                state: if v.is_some() { S::Observed } else { S::Missing },
                value: *v,
                lloq: None,
                uloq: None,
            });
        }
    }
    out
}

fn draw(replicate: usize, r: &CheckRecord, value: f64) -> SimulatedRecord {
    SimulatedRecord {
        cause: None,
        replicate,
        subject: SubjectId(r.subject.clone()),
        time: r.time,
        source_row: r.source_row,
        endpoint: Some(SemanticId(r.endpoint.clone())),
        prediction: 0.0,
        simulated_observation: r.value.map(|_| value),
        record_state: r.state,
        lloq: r.lloq,
        uloq: r.uloq,
        hidden_state: None,
        eta: Vec::new(),
        mixture_class: None,
        grid: false,
    }
}

/// `values[replicate][record]`.
fn simulation(records: &[CheckRecord], values: &[Vec<f64>]) -> SimulationReport {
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
            replicates: values.len(),
            with_random_effects: true,
            with_residual_noise: true,
            execution: Default::default(),
            threads: 1,
            sample_grid: None,
            fitted_estimates: None,
        },
        records: values
            .iter()
            .enumerate()
            .flat_map(|(rep, row)| records.iter().zip(row).map(move |(r, v)| draw(rep, r, *v)))
            .collect(),
        failures: Vec::new(),
        simulation_failure: None,
        model_events: Vec::new(),
        segmentations: Vec::new(),
    }
}

fn request(statistics: Value, metric: &str) -> Value {
    json!({
        "schema_version": "mantra.derived-metric-vpc-request/v1alpha3",
        "derived": [{"endpoint": "CP", "interpolation": "linear_trapezoid", "metrics": [
            {"id": "cmax", "kind": "maximum"},
            {"id": "tmax", "kind": "time_of_maximum", "tie": "first"},
            {"id": "n_high", "kind": "episode_count", "detection": "visit_time",
             "prevalent": "count_as_incident",
             "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0}},
            {"id": "resp", "kind": "condition_at_time", "time": 2.0,
             "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0}}]}],
        "views": [{"kind": "comparison", "name": "ranks", "metric": metric,
                   "statistics": statistics, "minimum_subjects": 1}],
        "quantile_type": "type7",
        "interval": 0.5,
        "design_assumptions": "visits as recorded",
        "failure_policy": "keep_in_denominator",
    })
}

fn run(
    request: &Value,
    records: &[CheckRecord],
    ids: &[&str],
    strata: &BTreeMap<String, String>,
    simulation: &SimulationReport,
) -> Result<DerivedMetricVpcSummary, String> {
    let request: DerivedMetricVpcRequest = serde_json::from_value(request.clone()).unwrap();
    summarize(
        &request,
        &DerivedInputs {
            records,
            population: &population(ids),
            strata,
            simulation,
            first_endpoint: "CP",
        },
    )
}

fn strata_of(summary: &DerivedMetricVpcSummary) -> &[ComparisonStratum] {
    match &summary.views[0] {
        ViewSummary::Comparison { strata, .. } => strata,
        other => panic!("{other:?}"),
    }
}

fn close(a: Option<f64>, b: f64) {
    let a = a.unwrap_or_else(|| panic!("expected {b}, found none"));
    assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} != {b}");
}

const IDS: [&str; 3] = ["A", "B", "C"];

fn cp() -> Vec<CheckRecord> {
    records(&[
        ("A", [Some(2.0), Some(5.0), Some(1.0)]),
        ("B", [Some(1.0), Some(3.0), Some(4.0)]),
        ("C", [Some(6.0), Some(2.0), Some(0.5)]),
    ])
}

/// Maxima by replicate (A, B, C): (3, 4, 5), (7, 2, 3), (4, 6, 2.5).
fn cp_replicates() -> Vec<Vec<f64>> {
    vec![
        vec![1.0, 3.0, 2.0, 2.0, 2.0, 4.0, 5.0, 1.0, 1.0],
        vec![1.0, 7.0, 1.0, 2.0, 1.0, 1.5, 1.0, 3.0, 2.5],
        vec![4.0, 3.5, 1.0, 1.0, 6.0, 2.0, 2.5, 0.5, 0.25],
    ]
}

fn cmax_statistics() -> Value {
    json!([{"kind": "quantile", "probability": 0.25}, {"kind": "mean"}, {"kind": "geometric_mean"}])
}

#[test]
fn each_subject_is_ranked_in_its_own_simulations_and_each_statistic_among_the_replicates() {
    let records = cp();
    let simulated = simulation(&records, &cp_replicates());
    let request = request(cmax_statistics(), "cmax");
    let summary = run(&request, &records, &IDS, &BTreeMap::new(), &simulated).unwrap();
    assert_eq!(
        summary.schema_version,
        "mantra.derived-metric-vpc-summary/v1alpha2"
    );
    let s = &strata_of(&summary)[0];
    assert_eq!((s.observed_attempted, s.observed_defined), (3, 3));
    assert_eq!((s.simulated_attempted, s.simulated_defined), (9, 9));
    // A: 5 against 3, 7, 4. B: 4 against 4, 2, 6, one tie. C: 6 against 5, 3, 2.5.
    let expected = [
        ("A", 5.0, 2.0 / 3.0, 0, 4.0),
        ("B", 4.0, 0.5, 1, 4.0),
        ("C", 6.0, 1.0, 0, 3.0),
    ];
    for (u, (id, observed, percentile, tied, median)) in s.subjects.iter().zip(expected) {
        assert_eq!((u.subject.as_str(), u.placed.tied_replicates), (id, tied));
        close(u.placed.observed, observed);
        close(u.placed.percentile, percentile);
        close(u.placed.median, median);
        assert_eq!(u.placed.defined_replicates, 3);
    }
    // The lower quartile of each replicate's three maxima is 3.5, 2.5 and 3.25, whose median is
    // 3.25; the nine maxima pooled have 3.0.
    let p25 = &s.statistics[0];
    let values: Vec<f64> = p25.replicates.iter().map(|r| r.value.unwrap()).collect();
    assert_eq!(values, [3.5, 2.5, 3.25]);
    assert_eq!(
        p25.replicates
            .iter()
            .map(|r| r.replicate)
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );
    close(p25.placed.median, 3.25);
    close(p25.placed.lower, 2.875);
    close(p25.placed.upper, 3.375);
    close(p25.placed.observed, 4.5);
    close(p25.placed.percentile, 1.0);
    close(s.statistics[1].placed.median, 4.0);
    close(s.statistics[1].placed.observed, 5.0);
    // The cube of a geometric mean of three is their product.
    let geometric = s.statistics[2].placed.observed.unwrap();
    close(Some(geometric * geometric * geometric), 4.0 * 5.0 * 6.0);
    // The simulated records in another order are the same check, bit for bit.
    let mut shuffled = simulated.clone();
    shuffled.records.reverse();
    let again = run(&request, &records, &IDS, &BTreeMap::new(), &shuffled).unwrap();
    assert_eq!(again.views, summary.views);
    // The summary round-trips, and an older one is not turned into this version.
    let text = serde_json::to_string(&summary).unwrap();
    let read: DerivedMetricVpcSummary = serde_json::from_str(&text).unwrap();
    assert_eq!(read, summary);
}

#[test]
fn a_failed_simulation_a_missing_subject_value_and_a_stratum_keep_their_counts() {
    // C has no visit that was not missing: no observed maximum, and none simulated.
    let records = records(&[
        ("A", [Some(2.0), Some(5.0), Some(1.0)]),
        ("B", [Some(1.0), Some(3.0), Some(4.0)]),
        ("C", [None, None, None]),
    ]);
    let mut simulated = simulation(&records, &cp_replicates());
    simulated
        .records
        .retain(|r| !(r.replicate == 1 && r.subject.0 == "A"));
    let strata: BTreeMap<String, String> = [("A", "one"), ("B", "two"), ("C", "two")]
        .into_iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect();
    let mut request = request(json!([{"kind": "mean"}]), "cmax");
    request["stratify"] = json!({"covariate": "ARM"});
    let summary = run(&request, &records, &IDS, &strata, &simulated).unwrap();
    let s = strata_of(&summary);
    assert_eq!((s[0].name.as_str(), s[1].name.as_str()), ("one", "two"));
    // A's own three replicates: one failed, its statistic undefined there and never carried over.
    assert_eq!((s[0].simulated_attempted, s[0].simulated_defined), (3, 2));
    assert_eq!(s[0].simulated_undefined[SIMULATION_ABSENT], 1);
    assert_eq!(s[0].simulated_defined_range, [0, 1]);
    let of_1 = &s[0].statistics[0].replicates[1];
    assert_eq!(of_1.value, None);
    assert_eq!(
        of_1.undefined.as_deref(),
        Some("0 estimable subjects, fewer than 1")
    );
    assert_eq!(s[0].subjects[0].placed.defined_replicates, 2);
    close(s[0].subjects[0].placed.percentile, 1.0);
    // C is counted on both sides with the metric's own reason, which is not a failed simulation.
    assert_eq!((s[1].observed_attempted, s[1].observed_defined), (2, 1));
    assert_eq!(s[1].observed_undefined.values().sum::<usize>(), 1);
    assert!(!s[1].simulated_undefined.contains_key(SIMULATION_ABSENT));
    assert_eq!(s[1].simulated_undefined.values().sum::<usize>(), 3);
    let c = &s[1].subjects[1].placed;
    assert_eq!((c.percentile, c.defined_replicates), (None, 0));
    assert!(c
        .percentile_undefined
        .as_ref()
        .unwrap()
        .starts_with("no observed value: "));
    request["failure_policy"] = json!("refuse");
    assert!(run(&request, &records, &IDS, &strata, &simulated).is_err());
}

#[test]
fn tied_counts_are_midranks_and_a_statistic_outside_its_domain_says_so() {
    let records = cp();
    // Episodes at or above 3: observed A one, B one, C one. Simulated: A 1, 1, 1 (the last starts
    // high); B 1, 0, 1; C 1, 1, 0.
    let simulated = simulation(&records, &cp_replicates());
    let mut counts = request(
        json!([{"kind": "geometric_mean"}, {"kind": "mean"}]),
        "n_high",
    );
    let summary = run(&counts, &records, &IDS, &BTreeMap::new(), &simulated).unwrap();
    let s = &strata_of(&summary)[0];
    let expected = [(0.5, 3), (4.0 / 6.0, 2), (4.0 / 6.0, 2)];
    for (u, (percentile, tied)) in s.subjects.iter().zip(expected) {
        close(u.placed.percentile, percentile);
        assert_eq!(u.placed.tied_replicates, tied, "{}", u.subject);
    }
    // A zero count has no geometric mean: replicates 1 and 2 are undefined, by reason, and stay.
    let replicates = &s.statistics[0].replicates;
    assert_eq!(replicates[0].value, Some(1.0));
    for r in &replicates[1..] {
        assert_eq!(r.undefined.as_deref(), Some("a value not positive"));
    }
    assert_eq!(s.statistics[0].placed.defined_replicates, 1);
    // Fewer subjects than declared: every statistic is undefined, every subject still ranked.
    counts["views"][0]["minimum_subjects"] = json!(4);
    let summary = run(&counts, &records, &IDS, &BTreeMap::new(), &simulated).unwrap();
    let s = &strata_of(&summary)[0];
    let mean = &s.statistics[1].placed;
    assert_eq!((mean.defined_replicates, mean.observed), (0, None));
    assert_eq!(
        mean.observed_undefined.as_deref(),
        Some("3 estimable subjects, fewer than 4")
    );
    close(s.subjects[0].placed.percentile, 0.5);
}

#[test]
fn a_comparison_the_values_do_not_support_is_refused_by_name() {
    let problems = |r: Value| {
        serde_json::from_value::<DerivedMetricVpcRequest>(r)
            .unwrap()
            .problems()
            .join("\n")
    };
    let geometric = json!([{"kind": "geometric_mean"}]);
    assert!(problems(request(geometric.clone(), "tmax")).contains("geometric mean is not formed"));
    assert!(problems(request(geometric.clone(), "cmax")).is_empty());
    assert!(problems(request(geometric.clone(), "resp")).contains("an indicator a proportion"));
    assert!(problems(request(geometric.clone(), "nope")).contains("no metric `nope`"));
    let twice = json!([{"kind": "mean"}, {"kind": "mean"},
                       {"kind": "quantile", "probability": 1.0}]);
    let said = problems(request(twice, "cmax"));
    assert!(said.contains("`mean` is named twice"), "{said}");
    assert!(said.contains("1 is not in (0, 1)"), "{said}");
    let mut none = request(json!([]), "cmax");
    none["views"][0]["minimum_subjects"] = json!(0);
    let said = problems(none);
    assert!(said.contains("statistics: at least one"), "{said}");
    assert!(said.contains("minimum_subjects: at least one"), "{said}");
    let mut older = request(geometric, "cmax");
    older["schema_version"] = json!("mantra.derived-metric-vpc-request/v1alpha2");
    assert!(problems(older).contains("a comparison view is a"));
}
