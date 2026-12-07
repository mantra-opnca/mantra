//! The checks read from artifacts (issue #87, `docs/vpc.md`): a compiled plan, events built here
//! and a stochastic simulation of them in process. The observed side is recomputed from the
//! events written here and the simulated side from the simulation's own records, so what the
//! library reads, strata, x and simulated values, is held to what the artifacts say.

mod support;

use mantra_data::SegmentedPopulation;
use mantra_engine::simulate::{FittedEstimates, SimulationConfig};
use mantra_engine::{
    PredictionRecordState, SimulationErrorKind, SimulationFailure, SimulationReport,
};
use mantra_model::RuntimePolicy;
use mantra_predictive_check::categorical::{
    CategoricalBinning, CategoricalStatistic, CategoricalVpcRequest, Categories,
    CATEGORICAL_VPC_REQUEST_SCHEMA,
};
use mantra_predictive_check::selection::{
    CovariateCondition, LeftOutReason, RecordSelection, TimeWindow,
};
use mantra_predictive_check::survival::{SurvivalVpcRequest, SURVIVAL_VPC_REQUEST_SCHEMA};
use mantra_predictive_check::vpc::{
    Binning, Correction, FailurePolicy, Stratify, VpcRequest, XVariable, VPC_REQUEST_SCHEMA,
};
use mantra_predictive_check::{categorical_vpc, survival_vpc, vpc, Reference, VpcSources};
use mantra_types::quantile::QuantileType;
use mantra_types::SubjectId;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use support::{close, config, fitted, population_of, simulate, sources, type7, Fitted};

const REPLICATES: usize = 12;

/// An event document of `records` (each without subject, row and order) per subject, with the
/// study arm and weight as baseline covariates.
fn events(concentration: &str, subjects: &[(&str, &str, f64, Vec<Value>)]) -> Value {
    let mut records = Vec::new();
    let mut row = 0;
    for (subject, study, wt, list) in subjects {
        let mut push = |mut v: Value| {
            v["subject"] = (*subject).into();
            v["source_row"] = row.into();
            if v.get("order").is_none() {
                v["order"] = Value::Null;
            }
            records.push(v);
            row += 1;
        };
        push(json!({"time": 0.0, "kind": "covariate_value", "covariate": "STUDY", "value": study}));
        push(json!({"time": 0.0, "kind": "covariate_value", "covariate": "WT", "value": wt}));
        for v in list {
            push(v.clone());
        }
    }
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": concentration},
        "covariates": [
            {"id": "STUDY", "value": {"type": "categorical", "levels": ["A", "B"]}, "missingness": {"policy": "forbidden"}},
            {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0}, "missingness": {"policy": "forbidden"}}
        ],
        "records": records,
    })
}

fn dose(time: f64, administration: &str, amount: f64) -> Value {
    json!({"time": time, "order": 0, "kind": "dose", "administration": administration, "amount": amount})
}

fn obs(time: f64, value: f64) -> Value {
    json!({"time": time, "kind": "observation", "value": value})
}

/// A simulated record's value, state and upper limit.
type Draw = (f64, PredictionRecordState, Option<f64>);

/// Each design record's simulated values by replicate, read here from the simulation's records.
fn drawn(simulation: &SimulationReport) -> BTreeMap<(String, usize), Vec<Option<Draw>>> {
    let mut out: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for r in &simulation.records {
        let slots = out
            .entry((r.subject.0.clone(), r.source_row))
            .or_insert_with(|| vec![None; simulation.provenance.replicates]);
        slots[r.replicate] = r.simulated_observation.map(|v| (v, r.record_state, r.uloq));
    }
    out
}

/// The source rows of `subject`'s observations, in order.
fn rows_of(population: &SegmentedPopulation, subject: &str) -> Vec<usize> {
    population
        .subjects
        .iter()
        .find(|s| s.subject.0 == subject)
        .unwrap()
        .events
        .iter()
        .filter(|e| matches!(e.event, mantra_data::EventKind::Observation { .. }))
        .map(|e| e.source_row)
        .collect()
}

// --- Continuous -------------------------------------------------------------------------------

/// Four subjects of a one-compartment oral model: `c` dosed again at 12, `d` dosed first at 1
/// with a record before it.
fn continuous_events() -> Value {
    let ev = "extravascular";
    events(
        "mg/L",
        &[
            (
                "a",
                "A",
                50.0,
                vec![
                    dose(0.0, ev, 100.0),
                    obs(1.0, 2.0),
                    obs(2.0, 3.0),
                    obs(4.0, 2.5),
                ],
            ),
            (
                "b",
                "A",
                70.0,
                vec![
                    dose(0.0, ev, 100.0),
                    obs(1.0, 2.2),
                    obs(2.0, 3.1),
                    obs(4.0, 2.4),
                ],
            ),
            (
                "c",
                "B",
                90.0,
                vec![
                    dose(0.0, ev, 100.0),
                    obs(1.0, 1.8),
                    obs(2.0, 2.9),
                    obs(4.0, 2.6),
                    dose(12.0, ev, 100.0),
                    obs(13.0, 2.7),
                ],
            ),
            (
                "d",
                "B",
                65.0,
                vec![
                    obs(0.5, 0.1),
                    dose(1.0, ev, 100.0),
                    obs(2.0, 1.9),
                    obs(4.0, 3.0),
                ],
            ),
        ],
    )
}

fn vpc_request() -> VpcRequest {
    VpcRequest {
        schema_version: VPC_REQUEST_SCHEMA.into(),
        endpoint: None,
        x: XVariable::Time,
        binning: Binning::DistinctX { maximum: 20 },
        quantiles: vec![0.1, 0.5, 0.9],
        quantile_type: QuantileType::Type7,
        interval: 0.8,
        stratify: None,
        select: None,
        correction: Correction::None,
        simulated_lloq: None,
        minimum_records: 1,
        design_assumptions: "dosing and sampling as recorded; no dropout".into(),
        failure_policy: FailurePolicy::KeepInDenominator,
    }
}

struct Continuous {
    model: Fitted,
    population: SegmentedPopulation,
    simulation: SimulationReport,
}

fn continuous() -> Continuous {
    let model = fitted(support::CONTINUOUS);
    let population = population_of(&continuous_events());
    let simulation = simulate(&model.plan, &population, config(REPLICATES), &model.hash);
    Continuous {
        model,
        population,
        simulation,
    }
}

impl Continuous {
    fn sources(&self) -> VpcSources<'_> {
        sources(
            &self.model.plan,
            &self.model.hash,
            &self.population,
            &self.simulation,
        )
    }
}

#[test]
fn a_numeric_stratum_is_the_interval_between_declared_breaks() {
    let c = continuous();
    let mut r = vpc_request();
    r.stratify = Some(Stratify {
        covariate: "WT".into(),
        breaks: Some(vec![60.0, 80.0]),
        ..Default::default()
    });
    let s = vpc(c.sources(), &r, &RuntimePolicy::default()).unwrap();
    let names: Vec<(&str, usize)> = s
        .strata
        .iter()
        .map(|s| (s.name.as_str(), s.points.len()))
        .collect();
    assert_eq!(
        names,
        vec![("WT < 60", 3), ("WT in [60, 80)", 6), ("WT >= 80", 4)]
    );
    // Subject c alone is above 80: each of its bins holds one record, whose observed quantiles
    // are its value and whose replicates' are its simulated values.
    let drawn = drawn(&c.simulation);
    let rows = rows_of(&c.population, "c");
    let stratum = &s.strata[2];
    for (bin, (row, value)) in stratum
        .bins
        .iter()
        .zip(rows.iter().zip([1.8, 2.9, 2.6, 2.7]))
    {
        assert_eq!(bin.records, 1);
        assert_eq!(bin.observed[1].value, Some(value));
        let sims: Vec<f64> = drawn[&("c".to_string(), *row)]
            .iter()
            .map(|v| v.unwrap().0)
            .collect();
        let sim = &bin.simulated[1];
        assert!(close(sim.median.unwrap(), type7(&sims, 0.5), 1e-12));
        assert!(close(sim.lower.unwrap(), type7(&sims, 0.1), 1e-12));
        assert!(close(sim.upper.unwrap(), type7(&sims, 0.9), 1e-12));
        assert_eq!(bin.simulated_expected, REPLICATES);
    }
    assert_eq!(s.time_unit.as_deref(), Some("h"));
    assert_eq!(s.sources["model_hash"], c.model.hash);
    assert_eq!(s.sources["simulation_seed"], "87");
    assert!(s.sources["events_fingerprint"].len() > 10);
    // A categorical stratum is its level.
    r.stratify = Some(Stratify {
        covariate: "STUDY".into(),
        breaks: None,
        ..Default::default()
    });
    let s = vpc(c.sources(), &r, &RuntimePolicy::default()).unwrap();
    let names: Vec<&str> = s.strata.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, vec!["STUDY = A", "STUDY = B"]);
}

#[test]
fn a_stratum_is_read_from_a_declared_covariate_or_refused_by_name() {
    let c = continuous();
    let refused = |covariate: &str, breaks: Option<Vec<f64>>| {
        let mut r = vpc_request();
        r.stratify = Some(Stratify {
            covariate: covariate.into(),
            breaks,
            ..Default::default()
        });
        vpc(c.sources(), &r, &RuntimePolicy::default()).unwrap_err()
    };
    assert_eq!(refused("WT", None), "`WT` is numeric: declare its breaks");
    assert_eq!(
        refused("STUDY", Some(vec![1.0])),
        "`STUDY` is a categorical covariate: it takes no breaks"
    );
    assert_eq!(
        refused("AGE", None),
        "subject a has no baseline value of `AGE`: a stratum is read from a declared covariate, never inferred (`stratify.missing: stratum` makes these subjects a stratum of their own)"
    );
}

#[test]
fn time_after_dose_reads_the_most_recent_dose_and_names_a_record_before_every_dose() {
    let c = continuous();
    let mut r = vpc_request();
    r.x = XVariable::TimeAfterDose;
    let s = vpc(c.sources(), &r, &RuntimePolicy::default()).unwrap();
    let before = rows_of(&c.population, "d")[0];
    assert_eq!(s.excluded.len(), 1);
    assert_eq!(
        (s.excluded[0].subject.as_str(), s.excluded[0].source_row),
        ("d", before)
    );
    assert_eq!(
        s.excluded[0].reason,
        "no dose at or before the record (time after dose)"
    );
    let x_of = |subject: &str, row: usize| {
        s.strata[0]
            .points
            .iter()
            .find(|p| p.subject == subject && p.source_row == row)
            .unwrap()
            .x
    };
    let c_rows = rows_of(&c.population, "c");
    let d_rows = rows_of(&c.population, "d");
    assert_eq!(x_of("c", c_rows[3]), 1.0);
    assert_eq!(x_of("d", d_rows[1]), 1.0);
    assert_eq!(x_of("d", d_rows[2]), 3.0);
    // Time after dose 1, 2, 3 and 4.
    let xs: Vec<f64> = s.strata[0].bins.iter().map(|b| b.x).collect();
    assert_eq!(xs, vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(s.strata[0].bins[0].records, 5);
}

#[test]
fn a_reference_dataset_equal_to_the_analysis_one_corrects_nothing() {
    let c = continuous();
    let policy = RuntimePolicy::default();
    let plain = vpc(c.sources(), &vpc_request(), &policy).unwrap();
    let mut r = vpc_request();
    r.correction = Correction::Reference {
        reference_description: "the analysis dataset itself".into(),
        variability: true,
    };
    let mut sources = c.sources();
    sources.reference = Some(Reference {
        population: &c.population,
        simulation: Some(&c.simulation),
    });
    let corrected = vpc(sources, &r, &policy).unwrap();
    assert_eq!(corrected.kind, "rcvpc");
    // Subject d's record before its dose has PRED 0: no reference correction, excluded by name.
    let before = rows_of(&c.population, "d")[0];
    assert_eq!(corrected.excluded.len(), 1);
    assert_eq!(corrected.excluded[0].source_row, before);
    assert_eq!(
        corrected.excluded[0].reason,
        "no valid rcvpc correction (PRED 0, PRED_ref 0)"
    );
    let bins = &corrected.strata[0].bins;
    assert_eq!((bins[0].x, bins[0].records), (0.5, 0));
    assert_eq!(plain.strata[0].bins[0].records, 1);
    for (a, b) in bins.iter().zip(&plain.strata[0].bins).skip(1) {
        assert_eq!(a.records, b.records);
        for (p, q) in a.observed.iter().zip(&b.observed) {
            assert!(close(p.value.unwrap(), q.value.unwrap(), 1e-12));
        }
        for (p, q) in a.simulated.iter().zip(&b.simulated) {
            assert!(close(p.median.unwrap(), q.median.unwrap(), 1e-12));
        }
    }
}

#[test]
fn a_reference_of_another_design_or_model_is_refused_by_name() {
    let c = continuous();
    let policy = RuntimePolicy::default();
    let mut r = vpc_request();
    r.correction = Correction::Reference {
        reference_description: "one record fewer".into(),
        variability: false,
    };
    let mut fewer = continuous_events();
    fewer["records"].as_array_mut().unwrap().pop();
    let fewer = population_of(&fewer);
    let mut sources = c.sources();
    sources.reference = Some(Reference {
        population: &fewer,
        simulation: None,
    });
    let error = vpc(sources, &r, &policy).unwrap_err();
    assert!(
        error.starts_with("the reference dataset is not record-matched to the analysis dataset (12 records against 13; unmatched: subject d row "),
        "{error}"
    );
    let truth = fitted(support::TRUTH);
    let other = simulate(&truth.plan, &c.population, config(2), &truth.hash);
    let mut sources = c.sources();
    sources.reference = Some(Reference {
        population: &c.population,
        simulation: Some(&other),
    });
    let error = vpc(sources, &r, &policy).unwrap_err();
    assert!(
        error.starts_with("the reference simulation is of the model with semantic hash"),
        "{error}"
    );
}

#[test]
fn a_selection_failures_and_fitted_estimates_are_recorded_on_the_summary() {
    let mut c = continuous();
    c.simulation.failures.push(SimulationFailure {
        replicate: 3,
        subject: SubjectId("b".into()),
        error_kind: SimulationErrorKind::Other,
        message: "a test failure".into(),
        eta: None,
    });
    c.simulation.provenance.fitted_estimates = Some(FittedEstimates {
        digest: "sha256:estimates".into(),
        bundle_id: Some("bundle-1".into()),
        objective: None,
    });
    let mut r = vpc_request();
    r.select = Some(RecordSelection {
        time: Some(TimeWindow {
            on: XVariable::Time,
            from: Some(1.5),
            to: None,
        }),
        ..Default::default()
    });
    let s = vpc(c.sources(), &r, &RuntimePolicy::default()).unwrap();
    let selection = s.selection.as_ref().unwrap();
    // Records at 0.5 and 1 are before the window: four of thirteen.
    assert_eq!((selection.records, selection.kept), (13, 9));
    assert_eq!(selection.left_out[0].reason, LeftOutReason::TimeWindow);
    assert_eq!(selection.left_out[0].records, 4);
    assert!(s.notes.contains(&selection.note()));
    assert!(s.notes.contains(
        &"1 subject-replicate simulations failed: subject b replicate 3 (a test failure)"
            .to_string()
    ));
    assert_eq!(s.sources["fitted_estimates"], "sha256:estimates");
    assert_eq!(s.sources["fit_bundle"], "bundle-1");
    let xs: Vec<f64> = s.strata[0].bins.iter().map(|b| b.x).collect();
    assert_eq!(xs, vec![2.0, 4.0, 13.0]);
}

#[test]
fn an_invalid_request_an_unknown_endpoint_and_one_replicate_are_refused() {
    let c = continuous();
    let policy = RuntimePolicy::default();
    let mut r = vpc_request();
    r.interval = 2.0;
    assert_eq!(
        vpc(c.sources(), &r, &policy).unwrap_err(),
        "the VPC request is invalid: interval: 2 is not in (0, 1)"
    );
    let mut r = vpc_request();
    r.endpoint = Some("CP".into());
    assert_eq!(
        vpc(c.sources(), &r, &policy).unwrap_err(),
        "the model has no endpoint `CP` (it has DV)"
    );
    let one = simulate(&c.model.plan, &c.population, config(1), &c.model.hash);
    let error = vpc(
        sources(&c.model.plan, &c.model.hash, &c.population, &one),
        &vpc_request(),
        &policy,
    )
    .unwrap_err();
    assert_eq!(
        error,
        "a VPC needs at least two simulated replicates (1 given)"
    );
}

// --- Counts -----------------------------------------------------------------------------------

/// Six subjects of a Poisson count model, two arms; counts at 1, 2 and 4 h.
fn count_events() -> (Value, Vec<Vec<f64>>) {
    let counts = vec![
        vec![2.0, 3.0, 1.0],
        vec![0.0, 4.0, 2.0],
        vec![1.0, 1.0, 0.0],
        vec![5.0, 2.0, 3.0],
        vec![3.0, 0.0, 1.0],
        vec![2.0, 2.0, 2.0],
    ];
    let subjects: Vec<(String, &str, f64, Vec<Value>)> = counts
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let mut list = vec![dose(0.0, "extravascular", if i < 3 { 50.0 } else { 100.0 })];
            list.extend([1.0, 2.0, 4.0].iter().zip(c).map(|(t, v)| obs(*t, *v)));
            (
                format!("p{i}"),
                if i < 3 { "A" } else { "B" },
                60.0 + 5.0 * i as f64,
                list,
            )
        })
        .collect();
    let refs: Vec<(&str, &str, f64, Vec<Value>)> = subjects
        .iter()
        .map(|(s, a, w, l)| (s.as_str(), *a, *w, l.clone()))
        .collect();
    (events("1", &refs), counts)
}

fn categorical_request() -> CategoricalVpcRequest {
    CategoricalVpcRequest {
        schema_version: CATEGORICAL_VPC_REQUEST_SCHEMA.into(),
        endpoint: None,
        x: XVariable::Time,
        binning: CategoricalBinning::DistinctX { maximum: 10 },
        categories: Categories::Counts { maximum: 3 },
        statistic: CategoricalStatistic::Proportion,
        quantile_type: QuantileType::Type7,
        interval: 0.8,
        stratify: Some(Stratify {
            covariate: "STUDY".into(),
            breaks: None,
            ..Default::default()
        }),
        select: None,
        minimum_records: 1,
        design_assumptions: "doses and visits as recorded".into(),
        failure_policy: FailurePolicy::KeepInDenominator,
    }
}

#[test]
fn a_count_check_compares_each_arms_category_shares_with_the_simulations() {
    let model = fitted(support::POISSON);
    let (document, counts) = count_events();
    let population = population_of(&document);
    let simulation = simulate(&model.plan, &population, config(REPLICATES), &model.hash);
    let s = categorical_vpc(
        sources(&model.plan, &model.hash, &population, &simulation),
        &categorical_request(),
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert_eq!(s.categories, vec!["0", "1", "2", ">= 3"]);
    assert_eq!(s.time_unit.as_deref(), Some("h"));
    assert_eq!(s.sources["simulation_seed"], "87");
    let names: Vec<&str> = s.strata.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, vec!["STUDY = A", "STUDY = B"]);
    let drawn = drawn(&simulation);
    for (arm, stratum) in s.strata.iter().enumerate() {
        let subjects: Vec<usize> = (3 * arm..3 * arm + 3).collect();
        for (t, bin) in stratum.bins.iter().enumerate() {
            assert_eq!(bin.x, [1.0, 2.0, 4.0][t]);
            let mut observed = [0usize; 4];
            for i in &subjects {
                observed[(counts[*i][t] as usize).min(3)] += 1;
            }
            assert_eq!(bin.observed_counts, observed.to_vec());
            assert_eq!((bin.records, bin.simulated_expected), (3, 3 * REPLICATES));
            // Each replicate's shares from the simulation's own records.
            let mut shares = vec![Vec::new(); 4];
            for k in 0..REPLICATES {
                let mut n = [0usize; 4];
                for i in &subjects {
                    let row = rows_of(&population, &format!("p{i}"))[t];
                    let v = drawn[&(format!("p{i}"), row)].get(k).unwrap().unwrap().0;
                    n[(v as usize).min(3)] += 1;
                }
                for c in 0..4 {
                    shares[c].push(n[c] as f64 / 3.0);
                }
            }
            for (c, p) in bin.proportions.iter().enumerate() {
                assert_eq!(p.observed, Some(observed[c] as f64 / 3.0));
                assert!(close(p.median.unwrap(), type7(&shares[c], 0.5), 1e-12));
                assert!(close(p.lower.unwrap(), type7(&shares[c], 0.1), 1e-12));
                assert!(close(p.upper.unwrap(), type7(&shares[c], 0.9), 1e-12));
                assert_eq!(p.defined_replicates, REPLICATES);
            }
        }
    }
}

#[test]
fn a_count_checks_selection_failures_and_grid_records_are_noted() {
    let model = fitted(support::POISSON);
    let (document, _) = count_events();
    let population = population_of(&document);
    let mut simulation = simulate(&model.plan, &population, config(4), &model.hash);
    // One simulated record of the design marked a grid record: left out, so its slot is absent.
    let first = rows_of(&population, "p0")[0];
    let grid = simulation
        .records
        .iter_mut()
        .find(|r| r.subject.0 == "p0" && r.source_row == first && r.replicate == 0)
        .unwrap();
    grid.grid = true;
    simulation.failures.push(SimulationFailure {
        replicate: 0,
        subject: SubjectId("p0".into()),
        error_kind: SimulationErrorKind::PredictionFailed,
        message: "no prediction".into(),
        eta: None,
    });
    simulation.provenance.fitted_estimates = Some(FittedEstimates {
        digest: "sha256:fit".into(),
        bundle_id: None,
        objective: None,
    });
    let mut r = categorical_request();
    r.stratify = None;
    r.select = Some(RecordSelection {
        covariates: vec![CovariateCondition::Range {
            covariate: "WT".into(),
            from: None,
            to: Some(70.0),
        }],
        ..Default::default()
    });
    let s = categorical_vpc(
        sources(&model.plan, &model.hash, &population, &simulation),
        &r,
        &RuntimePolicy::default(),
    )
    .unwrap();
    // Weights 60, 65 are below 70: subjects p0 and p1, six of eighteen records.
    let selection = s.selection.as_ref().unwrap();
    assert_eq!(
        (selection.records, selection.kept, selection.kept_subjects),
        (18, 6, 2)
    );
    assert_eq!(selection.left_out[0].reason, LeftOutReason::Covariate);
    assert_eq!(s.strata[0].bins[0].simulated_absent, 1);
    for says in [
        "1 time-grid records of the simulation are not compared: a VPC compares the design's records",
        "1 subject-replicate simulations failed: subject p0 replicate 0 (no prediction)",
        "1 simulated values absent (failed subject simulations), left out of their replicate's proportions and counted",
    ] {
        assert!(s.notes.iter().any(|n| n == says), "{says}: {:?}", s.notes);
    }
    assert!(s.notes.contains(&selection.note()));
    assert_eq!(s.sources["fitted_estimates"], "sha256:fit");
    assert!(!s.sources.contains_key("fit_bundle"));
}

#[test]
fn a_check_of_the_wrong_kind_of_endpoint_is_refused_by_name() {
    let policy = RuntimePolicy::default();
    let continuous = continuous();
    let count = fitted(support::POISSON);
    let (document, _) = count_events();
    let count_population = population_of(&document);
    let count_simulation = simulate(&count.plan, &count_population, config(2), &count.hash);
    let count_sources = || {
        sources(
            &count.plan,
            &count.hash,
            &count_population,
            &count_simulation,
        )
    };
    let error = categorical_vpc(continuous.sources(), &categorical_request(), &policy).unwrap_err();
    assert!(
        error.starts_with("endpoint `DV` is continuous: a categorical check compares a discrete endpoint's categories"),
        "{error}"
    );
    let error = survival_vpc(continuous.sources(), &survival_request(), &policy).unwrap_err();
    assert!(
        error.starts_with("endpoint `DV` has a continuous residual error, not an event time"),
        "{error}"
    );
    let error = survival_vpc(count_sources(), &survival_request(), &policy).unwrap_err();
    assert!(
        error.contains(
            "likelihood, not one of the time-to-event families a Kaplan-Meier check reads"
        ),
        "{error}"
    );
    // The fitted model's simulation, two replicates, no reference dataset, a named endpoint.
    let mut other = count_sources();
    other.model_hash = &continuous.model.hash;
    assert!(categorical_vpc(other, &categorical_request(), &policy)
        .unwrap_err()
        .contains("not the fitted model"));
    let mut with_reference = count_sources();
    with_reference.reference = Some(Reference {
        population: &count_population,
        simulation: None,
    });
    assert_eq!(
        categorical_vpc(with_reference, &categorical_request(), &policy).unwrap_err(),
        "a reference dataset corrects a continuous VPC only"
    );
    let mut r = categorical_request();
    r.endpoint = Some("Y".into());
    assert_eq!(
        categorical_vpc(count_sources(), &r, &policy).unwrap_err(),
        "the model has no endpoint `Y` (it has DV)"
    );
    let one = simulate(&count.plan, &count_population, config(1), &count.hash);
    assert_eq!(
        categorical_vpc(
            sources(&count.plan, &count.hash, &count_population, &one),
            &categorical_request(),
            &policy
        )
        .unwrap_err(),
        "a VPC needs at least two simulated replicates (1 given)"
    );
}

// --- Event times ------------------------------------------------------------------------------

const FOLLOW_UP: f64 = 8.0;

/// Eight subjects of a Weibull proportional-hazards model: an event time, or right-censored at
/// the end of follow-up.
fn event_events() -> (Value, Vec<Option<f64>>) {
    let times = vec![
        Some(1.5),
        Some(3.0),
        None,
        Some(0.7),
        Some(5.2),
        None,
        Some(2.2),
        Some(6.1),
    ];
    let subjects: Vec<(String, &str, f64, Vec<Value>)> = times
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let record = match t {
                Some(t) => json!({"time": 0.0, "order": 1, "kind": "observation", "value": t}),
                None => json!({"time": 0.0, "order": 1, "kind": "censored_observation", "direction": "right", "uloq": FOLLOW_UP}),
            };
            (
                format!("e{i}"),
                if i % 2 == 0 { "A" } else { "B" },
                70.0,
                vec![dose(0.0, "iv", if i % 2 == 0 { 1.0 } else { 2.0 }), record],
            )
        })
        .collect();
    let refs: Vec<(&str, &str, f64, Vec<Value>)> = subjects
        .iter()
        .map(|(s, a, w, l)| (s.as_str(), *a, *w, l.clone()))
        .collect();
    (events("1", &refs), times)
}

fn survival_request() -> SurvivalVpcRequest {
    SurvivalVpcRequest {
        schema_version: SURVIVAL_VPC_REQUEST_SCHEMA.into(),
        endpoint: None,
        times: vec![0.0, 1.0, 2.0, 4.0, 8.0],
        administrative_censoring: Some(FOLLOW_UP),
        quantile_type: QuantileType::Type7,
        interval: 0.8,
        stratify: None,
        select: None,
        design_assumptions: "follow-up to 8 h, no dropout".into(),
        failure_policy: FailurePolicy::KeepInDenominator,
    }
}

/// The Kaplan-Meier survival at `t`, written out here (see `survival_summary.rs`).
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
fn an_event_time_check_compares_kaplan_meier_curves_with_the_simulations() {
    let model = fitted(support::WEIBULL);
    let (document, times) = event_events();
    let population = population_of(&document);
    let simulation = simulate(&model.plan, &population, config(REPLICATES), &model.hash);
    let s = survival_vpc(
        sources(&model.plan, &model.hash, &population, &simulation),
        &survival_request(),
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert_eq!(s.time_unit.as_deref(), Some("h"));
    let stratum = &s.strata[0];
    assert_eq!(
        (stratum.subjects, stratum.events, stratum.censored),
        (8, 6, 2)
    );
    let observed: Vec<(f64, bool)> = times
        .iter()
        .map(|t| t.map_or((FOLLOW_UP, false), |t| (t, true)))
        .collect();
    // Each replicate's curve from the simulation's own records: a draw above its template's
    // limit is censored there, and every time beyond follow-up is censored at it.
    let drawn = drawn(&simulation);
    let replicates: Vec<Vec<(f64, bool)>> = (0..REPLICATES)
        .map(|k| {
            (0..8)
                .map(|i| {
                    let row = rows_of_any(&population, &format!("e{i}"));
                    let (v, state, uloq) = drawn[&(format!("e{i}"), row)][k].unwrap();
                    let (t, event) = match (state, uloq) {
                        (PredictionRecordState::Censored, Some(u)) if v > u => (u, false),
                        (PredictionRecordState::Observed, _) => (v, true),
                        other => panic!("an untreated draw {other:?}"),
                    };
                    if t > FOLLOW_UP {
                        (FOLLOW_UP, false)
                    } else {
                        (t, event)
                    }
                })
                .collect()
        })
        .collect();
    for point in &stratum.points {
        let t = point.time;
        match (point.observed, km(&observed, t)) {
            (Some(a), Some(b)) => assert!(close(a, b, 1e-15), "{t}"),
            (a, b) => assert_eq!(a, b, "{t}"),
        }
        assert_eq!(point.at_risk, observed.iter().filter(|o| o.0 >= t).count());
        let reps: Vec<f64> = replicates.iter().filter_map(|r| km(r, t)).collect();
        assert_eq!(point.defined_replicates, reps.len(), "{t}");
        if reps.is_empty() {
            assert_eq!(point.median, None, "{t}");
            continue;
        }
        assert!(
            close(point.median.unwrap(), type7(&reps, 0.5), 1e-12),
            "{t}"
        );
        assert!(close(point.lower.unwrap(), type7(&reps, 0.1), 1e-12), "{t}");
        assert!(close(point.upper.unwrap(), type7(&reps, 0.9), 1e-12), "{t}");
    }
    assert_eq!(stratum.points[0].observed, Some(1.0));
    assert!(s
        .notes
        .contains(&"event times beyond 8 censored at 8, observed and simulated alike".to_string()));
    // Stratified by arm, with a covariate selection recorded.
    let mut r = survival_request();
    r.stratify = Some(Stratify {
        covariate: "STUDY".into(),
        breaks: None,
        ..Default::default()
    });
    r.select = Some(RecordSelection {
        covariates: vec![CovariateCondition::Levels {
            covariate: "STUDY".into(),
            levels: vec!["A".into(), "B".into()],
        }],
        ..Default::default()
    });
    let s = survival_vpc(
        sources(&model.plan, &model.hash, &population, &simulation),
        &r,
        &RuntimePolicy::default(),
    )
    .unwrap();
    let strata: Vec<(&str, usize, usize)> = s
        .strata
        .iter()
        .map(|s| (s.name.as_str(), s.subjects, s.events))
        .collect();
    assert_eq!(strata, vec![("STUDY = A", 4, 3), ("STUDY = B", 4, 3)]);
    assert_eq!(s.selection.as_ref().unwrap().kept, 8);
    assert!(s.notes.contains(&s.selection.as_ref().unwrap().note()));
    assert_eq!(s.sources["simulation_seed"], "87");
}

/// The source row of `subject`'s one observation-class record.
fn rows_of_any(population: &SegmentedPopulation, subject: &str) -> usize {
    use mantra_data::EventKind as E;
    population
        .subjects
        .iter()
        .find(|s| s.subject.0 == subject)
        .unwrap()
        .events
        .iter()
        .find(|e| {
            matches!(
                e.event,
                E::Observation { .. } | E::CensoredObservation { .. }
            )
        })
        .unwrap()
        .source_row
}

#[test]
fn event_time_records_without_a_treatment_and_the_wrong_checks_are_refused() {
    let policy = RuntimePolicy::default();
    let model = fitted(support::WEIBULL);
    // The committed design has an interval-censored event time.
    let population = support::population(support::RIGHT_CENSORED_EVENTS);
    let simulation = simulate(&model.plan, &population, config(2), &model.hash);
    let error = survival_vpc(
        sources(&model.plan, &model.hash, &population, &simulation),
        &survival_request(),
        &policy,
    )
    .unwrap_err();
    assert!(
        error.ends_with("a left- or interval-censored event time has no treatment (only a right-censored one does)"),
        "{error}"
    );
    let categorical = categorical_vpc(
        sources(&model.plan, &model.hash, &population, &simulation),
        &categorical_request(),
        &policy,
    )
    .unwrap_err();
    assert!(
        categorical.contains("likelihood, which is not discrete"),
        "{categorical}"
    );
    // A quantile VPC of an event-time-only family points to the Kaplan-Meier check (issue #324:
    // `weibull_ph` was compared as a continuous variable).
    let quantile = vpc(
        sources(&model.plan, &model.hash, &population, &simulation),
        &vpc_request(),
        &policy,
    )
    .unwrap_err();
    assert!(
        quantile.contains("weibull_ph likelihood (time to event)")
            && quantile.contains("needs a Kaplan-Meier check"),
        "{quantile}"
    );
    // A time window selects on the outcome of an event record.
    let mut r = survival_request();
    r.select = Some(RecordSelection {
        time: Some(TimeWindow {
            on: XVariable::Time,
            from: Some(0.0),
            to: None,
        }),
        ..Default::default()
    });
    let error = survival_vpc(
        sources(&model.plan, &model.hash, &population, &simulation),
        &r,
        &policy,
    )
    .unwrap_err();
    assert!(
        error.starts_with("the Kaplan-Meier VPC request is invalid: select:"),
        "{error}"
    );
}

#[test]
fn a_simulation_without_random_effects_is_refused_by_every_check() {
    let model = fitted(support::POISSON);
    let (document, _) = count_events();
    let population = population_of(&document);
    let simulation = simulate(
        &model.plan,
        &population,
        SimulationConfig {
            with_random_effects: false,
            ..config(2)
        },
        &model.hash,
    );
    let error = categorical_vpc(
        sources(&model.plan, &model.hash, &population, &simulation),
        &categorical_request(),
        &RuntimePolicy::default(),
    )
    .unwrap_err();
    assert!(
        error.contains("the simulation drew no random effects"),
        "{error}"
    );
}
