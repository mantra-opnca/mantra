//! What a derived-metric check reads (issue #87, `docs/vpc.md`, "Derived-metric checks"): the
//! fitted plan's endpoints, each read as visits or as an event time by its family, the observed
//! events with their strata and declared selection, and a simulation of the same model; anything
//! else is refused by name.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::simulate::{FittedEstimates, SimulationFailure, SimulationProvenance};
use mantra_engine::{PredictionRecordState, SimulatedRecord, SimulationReport};
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage};
use mantra_predictive_check::derived::{DerivedMetricVpcRequest, ViewSummary};
use mantra_predictive_check::{derived_metric_vpc, Reference, VpcSources};
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

const MODEL: &[u8] = include_bytes!("../../../validation/basic/fixtures/simple_initial.model.json");
/// CP, BIO (continuous), GRADE (poisson) and DROP (weibull_ph), read here only up to the
/// endpoint checks.
const MULTI: &[u8] =
    include_bytes!("../../../validation/vpc/fixtures/derived_endpoints.model.json");
const POISSON: &[u8] = include_bytes!(
    "../../../validation/custom_likelihood/fixtures/one_compartment_poisson.model.json"
);

fn package(bytes: &[u8]) -> ModelPackage {
    load_model_package(bytes).unwrap().package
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

fn close(a: Option<f64>, b: f64) {
    let a = a.unwrap_or_else(|| panic!("expected {b}, found none"));
    assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} != {b}");
}

const TIMES: [f64; 3] = [1.0, 2.0, 4.0];
/// Subjects s1..s4: arm, weight and DV at 1, 2 and 4 h.
const SUBJECTS: [(&str, &str, f64, [f64; 3]); 4] = [
    ("s1", "a", 50.0, [2.0, 5.0, 1.0]),
    ("s2", "b", 60.0, [1.0, 3.0, 4.0]),
    ("s3", "a", 80.0, [6.0, 2.0, 0.5]),
    ("s4", "b", 90.0, [1.0, 1.0, 1.0]),
];

fn row(subject: usize, visit: usize) -> usize {
    10 * (subject + 1) + visit
}

fn events() -> SegmentedPopulation {
    let mut records = Vec::new();
    for (i, (s, arm, wt, values)) in SUBJECTS.iter().enumerate() {
        records.push(
            json!({"subject": s, "time": 0.0, "order": 0, "source_row": 100 + 3 * i,
                            "kind": "dose", "administration": "extravascular", "amount": 100.0}),
        );
        records.push(
            json!({"subject": s, "time": 0.0, "order": null, "source_row": 101 + 3 * i,
                            "kind": "covariate_value", "covariate": "ARM", "value": arm}),
        );
        records.push(json!({"subject": s, "time": 0.0, "order": null,
                            "source_row": 102 + 3 * i, "kind": "covariate_value",
                            "covariate": "WT", "value": wt}));
        for (j, (t, v)) in TIMES.iter().zip(values).enumerate() {
            records.push(
                json!({"subject": s, "time": t, "order": null, "source_row": row(i, j),
                                "kind": "observation", "value": v}),
            );
        }
    }
    let doc = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [
            {"id": "ARM", "value": {"type": "categorical", "levels": ["a", "b"]},
             "missingness": {"policy": "forbidden"}},
            {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
             "missingness": {"policy": "forbidden"}}],
        "records": records,
    });
    let bytes = serde_json::to_vec(&doc).unwrap();
    compile_event_document(&load_event_document(&bytes).unwrap().document).unwrap()
}

/// Replicate 0 draws the observed values, replicate 1 twice them; one time-grid record.
fn simulation(hash: &str) -> SimulationReport {
    let mut records = Vec::new();
    for rep in 0..2 {
        for (i, (s, _, _, values)) in SUBJECTS.iter().enumerate() {
            for (j, (t, v)) in TIMES.iter().zip(values).enumerate() {
                records.push(SimulatedRecord {
                    replicate: rep,
                    subject: SubjectId(s.to_string()),
                    time: *t,
                    source_row: row(i, j),
                    endpoint: None,
                    prediction: 0.0,
                    simulated_observation: Some(v * (1 + rep) as f64),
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
    }
    records.push(SimulatedRecord {
        grid: true,
        time: 3.0,
        source_row: 0,
        ..records[0].clone()
    });
    SimulationReport {
        schema_version: "mantra.simulation-report/v1alpha1".into(),
        model_id: SemanticId("simple".into()),
        model_hash: hash.into(),
        provenance: SimulationProvenance {
            rng_algorithm: "none".into(),
            seed: 41,
            replicates: 2,
            with_random_effects: true,
            with_residual_noise: true,
            execution: Default::default(),
            threads: 1,
            sample_grid: None,
            fitted_estimates: Some(FittedEstimates {
                digest: "sha256:estimates".into(),
                bundle_id: Some("bundle-1".into()),
                objective: None,
            }),
        },
        records,
        failures: vec![SimulationFailure {
            replicate: 1,
            subject: SubjectId("s1".into()),
            error_kind: mantra_engine::simulate::SimulationErrorKind::Other,
            message: "boom".into(),
            eta: None,
        }],
        simulation_failure: None,
        model_events: Vec::new(),
        segmentations: Vec::new(),
    }
}

fn request(overrides: Value) -> DerivedMetricVpcRequest {
    let mut base = json!({
        "schema_version": "mantra.derived-metric-vpc-request/v1alpha1",
        "derived": [{"endpoint": "DV", "interpolation": "linear_trapezoid", "metrics": [
            {"id": "cmax", "kind": "maximum"},
            {"id": "resp", "kind": "condition_at_time", "time": 2.0,
             "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0}}]}],
        "views": [
            {"kind": "distribution", "name": "cmax", "metric": "cmax", "quantiles": [0.5]},
            {"kind": "proportion", "name": "resp", "metric": "resp"},
            {"kind": "series", "name": "dv", "endpoint": "DV", "x": {"kind": "time"},
             "binning": {"kind": "distinct_x", "maximum": 10}, "quantiles": [0.5],
             "minimum_records": 1}],
        "quantile_type": "type7",
        "interval": 0.9,
        "design_assumptions": "visits as recorded",
        "failure_policy": "keep_in_denominator",
    });
    for (k, v) in overrides.as_object().unwrap() {
        base[k] = v.clone();
    }
    serde_json::from_value(base).unwrap()
}

fn sources<'a>(
    plan: &'a ExecutableModelPlan,
    hash: &'a str,
    population: &'a SegmentedPopulation,
    simulation: &'a SimulationReport,
) -> VpcSources<'a> {
    VpcSources {
        plan,
        model_hash: hash,
        population,
        time_unit: Some("h".into()),
        simulation,
        reference: None,
    }
}

#[test]
fn a_selected_and_stratified_check_reads_the_fitted_plan_and_records_its_sources() {
    let fitted = package(MODEL);
    let plan = fitted.compile().unwrap();
    let hash = fitted.semantic_hash().unwrap();
    let population = events();
    let simulation = simulation(&hash);
    let request = request(json!({
        "stratify": {"covariate": "ARM"},
        "select": {"covariates": [{"kind": "range", "covariate": "WT", "from": 55.0}]},
    }));
    let summary =
        derived_metric_vpc(sources(&plan, &hash, &population, &simulation), &request).unwrap();
    // s1 (50 kg) is left out; s2 and s4 are arm b, s3 arm a, in the order their records come.
    assert_eq!(summary.subjects, 3);
    let selection = summary.selection.as_ref().unwrap();
    assert_eq!((selection.records, selection.kept), (12, 9));
    assert_eq!((selection.subjects, selection.kept_subjects), (4, 3));
    let ViewSummary::Distribution { strata, .. } = &summary.views[0] else {
        panic!()
    };
    assert_eq!(strata[0].name, "ARM = b");
    assert_eq!(strata[1].name, "ARM = a");
    // Cmax: arm b 4 and 1 (twice that in replicate 1), arm a 6.
    close(strata[0].quantiles[0].value.observed, 2.5);
    close(strata[0].quantiles[0].value.median, 0.5 * (2.5 + 5.0));
    close(strata[1].quantiles[0].value.observed, 6.0);
    close(strata[1].quantiles[0].value.upper, q7(&[6.0, 12.0], 0.95));
    // DV >= 3 at 2 h: arm b s2 only, in both replicates (s4 reaches 2); arm a's s3 only in
    // replicate 1.
    let ViewSummary::Proportion { strata, .. } = &summary.views[1] else {
        panic!()
    };
    assert_eq!((strata[0].held, strata[0].not_held), (1, 1));
    close(strata[0].proportion.median, 0.5);
    assert_eq!((strata[1].held, strata[1].not_held), (0, 1));
    close(strata[1].proportion.observed, 0.0);
    close(strata[1].proportion.median, 0.5);
    // The time unit reaches the summary and its series view.
    assert_eq!(summary.time_unit.as_deref(), Some("h"));
    let ViewSummary::Series {
        summary: series, ..
    } = &summary.views[2]
    else {
        panic!()
    };
    assert_eq!(series.time_unit.as_deref(), Some("h"));
    assert_eq!(series.strata.len(), 2);
    // Every source is recorded, the grid record and the failure are noted, and the selection.
    assert_eq!(summary.sources["model_hash"], hash);
    assert_eq!(summary.sources["simulation_seed"], "41");
    assert_eq!(summary.sources["fitted_estimates"], "sha256:estimates");
    assert_eq!(summary.sources["fit_bundle"], "bundle-1");
    assert_eq!(
        summary.sources["events_fingerprint"],
        mantra_data::scenario_fingerprint(&population).unwrap()
    );
    for note in [
        "1 time-grid records of the simulation are not compared: a VPC compares the design's records",
        "1 subject-replicate simulations failed: subject s1 replicate 1 (boom)",
        "declared selection: 9 of 12 records (3 of 4 subjects) compared; left out 3 by covariate",
    ] {
        assert!(summary.notes.iter().any(|n| n == note), "{note} in {:?}", summary.notes);
    }
}

#[test]
fn numeric_strata_are_read_from_declared_breaks_and_refused_without_them() {
    let fitted = package(MODEL);
    let plan = fitted.compile().unwrap();
    let hash = fitted.semantic_hash().unwrap();
    let population = events();
    let simulation = simulation(&hash);
    let run = |stratify: Value, population: &SegmentedPopulation| {
        derived_metric_vpc(
            sources(&plan, &hash, population, &simulation),
            &request(json!({"stratify": stratify})),
        )
    };
    let summary = run(
        json!({"covariate": "WT", "breaks": [55.0, 85.0]}),
        &population,
    )
    .unwrap();
    let ViewSummary::Distribution { strata, .. } = &summary.views[0] else {
        panic!()
    };
    let names: Vec<&str> = strata.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["WT < 55", "WT in [55, 85)", "WT >= 85"]);
    // s2 (4) and s3 (6) between the breaks.
    close(strata[1].quantiles[0].value.observed, 5.0);
    let err = run(json!({"covariate": "WT"}), &population).unwrap_err();
    assert_eq!(err, "`WT` is numeric: declare its breaks");
    let err = run(json!({"covariate": "ARM", "breaks": [1.0]}), &population).unwrap_err();
    assert_eq!(err, "`ARM` is a categorical covariate: it takes no breaks");
    let err = run(json!({"covariate": "HT", "breaks": [55.0]}), &population).unwrap_err();
    assert!(
        err.starts_with(
            "subject s1 has no baseline value of `HT`: a stratum is read from a declared covariate"
        ),
        "{err}"
    );
}

#[test]
fn what_the_check_cannot_read_is_refused_by_name() {
    let fitted = package(MODEL);
    let plan = fitted.compile().unwrap();
    let hash = fitted.semantic_hash().unwrap();
    let population = events();
    let simulation = simulation(&hash);
    let run = |request: &DerivedMetricVpcRequest, simulation: &SimulationReport| {
        derived_metric_vpc(sources(&plan, &hash, &population, simulation), request).unwrap_err()
    };
    let plain = request(json!({}));

    let other = simulation_with(&simulation, |s| s.model_hash = "sha256:other".into());
    let err = run(&plain, &other);
    assert!(
        err.contains("semantic hash sha256:other, not the fitted model"),
        "{err}"
    );
    assert!(err.contains("mantra simulate --fit"), "{err}");

    let err = derived_metric_vpc(
        VpcSources {
            reference: Some(Reference {
                population: &population,
                simulation: None,
            }),
            ..sources(&plan, &hash, &population, &simulation)
        },
        &plain,
    )
    .unwrap_err();
    assert_eq!(err, "a reference dataset corrects a continuous VPC only");

    let err = run(&request(json!({"interval": 2.0})), &simulation);
    assert!(
        err.starts_with("the derived-metric VPC request is invalid: ")
            && err.contains("; interval: 2 is not in (0, 1)"),
        "{err}"
    );

    let mut elsewhere = plain.clone();
    elsewhere.derived[0].endpoint = "CP".into();
    elsewhere.views.pop();
    let err = run(&elsewhere, &simulation);
    assert_eq!(err, "the model has no endpoint `CP` (it has DV)");

    let no_effects = simulation_with(&simulation, |s| s.provenance.with_random_effects = false);
    let err = run(&plain, &no_effects);
    assert!(
        err.contains("the simulation drew no random effects"),
        "{err}"
    );

    let one = simulation_with(&simulation, |s| {
        s.provenance.replicates = 1;
        s.records.retain(|r| r.replicate == 0);
    });
    let err = run(&plain, &one);
    assert_eq!(
        err,
        "a VPC needs at least two simulated replicates (1 given)"
    );

    // Each endpoint is read by its family: a time-to-event one as an event time, never as
    // visits; a continuous or discrete one as visits, never as an event time.
    let multi = package(MULTI);
    let multi_plan = multi.compile().unwrap();
    let multi_hash = multi.semantic_hash().unwrap();
    let multi_sim = simulation_with(&simulation, |s| s.model_hash = multi_hash.clone());
    let multi_run = |derived: &str, event: Option<&str>| {
        let views = match event {
            Some(e) => json!([{"kind": "incidence", "name": "e", "times": [1.0],
                "event": {"name": "e", "source": {"kind": "endpoint_event_time", "endpoint": e}}}]),
            None => json!([{"kind": "distribution", "name": "cmax", "metric": "cmax",
                            "quantiles": [0.5]}]),
        };
        let request = request(json!({
            "derived": [{"endpoint": derived, "interpolation": "linear_trapezoid",
                         "metrics": [{"id": "cmax", "kind": "maximum"}]}],
            "views": views,
        }));
        derived_metric_vpc(
            sources(&multi_plan, &multi_hash, &population, &multi_sim),
            &request,
        )
        .unwrap_err()
    };
    let err = multi_run("DROP", None);
    assert!(
        err.contains("endpoint `DROP` is a time-to-event endpoint: its record is an event time"),
        "{err}"
    );
    let err = multi_run("BIO", Some("CP"));
    assert!(
        err.contains("endpoint `CP` has a continuous residual error, not an event time"),
        "{err}"
    );
    let err = multi_run("BIO", Some("GRADE"));
    assert!(
        err.contains(
            "endpoint `GRADE` has a poisson likelihood, not one of the time-to-event families"
        ),
        "{err}"
    );

    // A hidden-Markov member's records are compared by a VPC of quantiles; no derived metric
    // reads them (issue #405).
    let chain = package(include_bytes!(
        "../../../fixtures/hidden_markov_shared_chain_bivariate.model.json"
    ));
    let chain_plan = chain.compile().unwrap();
    let chain_hash = chain.semantic_hash().unwrap();
    let chain_sim = simulation_with(&simulation, |s| s.model_hash = chain_hash.clone());
    let request = request(json!({
        "derived": [{"endpoint": "FEV1", "interpolation": "linear_trapezoid",
                     "metrics": [{"id": "cmax", "kind": "maximum"}]}],
        "views": [{"kind": "distribution", "name": "cmax", "metric": "cmax", "quantiles": [0.5]}],
    }));
    let err = derived_metric_vpc(
        sources(&chain_plan, &chain_hash, &population, &chain_sim),
        &request,
    )
    .unwrap_err();
    assert!(
        err.contains(
            "endpoint `FEV1` has a hidden-Markov likelihood: derived metrics of a latent state \
             chain's records are not built"
        ),
        "{err}"
    );
}

#[test]
fn a_discrete_endpoint_s_values_are_derived_like_a_continuous_one() {
    let poisson = package(POISSON);
    let plan = poisson.compile().unwrap();
    let hash = poisson.semantic_hash().unwrap();
    let population = events();
    let simulation = simulation(&hash);
    let summary = derived_metric_vpc(
        sources(&plan, &hash, &population, &simulation),
        &request(json!({})),
    )
    .unwrap();
    // Cmax of 5, 4, 6 and 1 over the four subjects.
    let ViewSummary::Distribution { strata, .. } = &summary.views[0] else {
        panic!()
    };
    close(
        strata[0].quantiles[0].value.observed,
        q7(&[5.0, 4.0, 6.0, 1.0], 0.5),
    );
    assert_eq!(strata[0].values, 4);
}

fn simulation_with(
    simulation: &SimulationReport,
    f: impl FnOnce(&mut SimulationReport),
) -> SimulationReport {
    let mut s = simulation.clone();
    f(&mut s);
    s
}
