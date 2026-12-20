//! The continuous VPC's computation on hand-built records (issue #87, `docs/vpc.md`): binned and
//! binless statistics recomputed here from the inputs, the variability correction, censoring on
//! both sides, every denominator, and the request's problems by name.

mod support;

use mantra_engine::PredictionRecordState;
use mantra_predictive_check::records::{CheckRecord, RecordKey, SimulatedValue};
use mantra_predictive_check::selection::{RecordSelection, TimeWindow};
use mantra_predictive_check::vpc::{
    summarize, Bandwidth, BinlessMethod, Binning, Closed, Correction, FailurePolicy, Lambda,
    Stratify, VpcInputs, VpcRequest, VpcSummary, XVariable, VPC_REQUEST_SCHEMA,
};
use mantra_types::math::ln;
use mantra_types::quantile::QuantileType;
use std::collections::BTreeMap;
use support::{above, below, close, observed, other, simulated_by_replicate, type7, values};

const E: &str = "conc";

fn request(binning: Binning) -> VpcRequest {
    VpcRequest {
        schema_version: VPC_REQUEST_SCHEMA.into(),
        endpoint: None,
        x: XVariable::Time,
        binning,
        quantiles: vec![0.5],
        quantile_type: QuantileType::Type7,
        interval: 0.5,
        stratify: None,
        select: None,
        correction: Correction::None,
        reference_prediction: None,
        simulated_lloq: None,
        minimum_records: 1,
        design_assumptions: "fixed dosing and sampling as recorded".into(),
        failure_policy: FailurePolicy::KeepInDenominator,
    }
}

struct Case {
    records: Vec<CheckRecord>,
    x: BTreeMap<RecordKey, f64>,
    strata: BTreeMap<RecordKey, String>,
    simulated: BTreeMap<RecordKey, Vec<SimulatedValue>>,
    replicates: usize,
    reference_pred: Option<BTreeMap<RecordKey, f64>>,
    reference_simulated: Option<BTreeMap<RecordKey, Vec<SimulatedValue>>>,
}

impl Case {
    /// Records at `x` with values `y`; replicate k simulates each `y + k`.
    fn new(xs: &[f64], ys: &[f64], replicates: usize) -> Self {
        let records: Vec<CheckRecord> = xs
            .iter()
            .zip(ys)
            .enumerate()
            .map(|(i, (x, y))| observed(&format!("s{i}"), i, E, *x, *y))
            .collect();
        let reps: Vec<Vec<SimulatedValue>> = (0..replicates)
            .map(|k| values(&ys.iter().map(|y| y + k as f64).collect::<Vec<_>>()))
            .collect();
        Self {
            x: support::x_of_time(&records),
            simulated: simulated_by_replicate(&records, &reps),
            records,
            strata: BTreeMap::new(),
            replicates,
            reference_pred: None,
            reference_simulated: None,
        }
    }

    fn run(&self, request: &VpcRequest) -> Result<VpcSummary, String> {
        summarize(
            request,
            E,
            &VpcInputs {
                records: &self.records,
                x: &self.x,
                strata: &self.strata,
                simulated: &self.simulated,
                replicates: self.replicates,
                reference_pred: self.reference_pred.as_ref(),
                reference_simulated: self.reference_simulated.as_ref(),
                atoms: &[],
            },
        )
    }

    fn set(&mut self, record: usize, replicate: usize, value: SimulatedValue) {
        let key = self.records[record].key();
        self.simulated.get_mut(&key).unwrap()[replicate] = value;
    }
}

// --- The request -------------------------------------------------------------------------------

#[test]
fn every_problem_of_a_request_is_named_and_refuses_the_check() {
    let case = Case::new(&[1.0], &[1.0], 2);
    let mut r = request(Binning::Edges {
        edges: vec![1.0, 1.0],
        closed: Closed::Left,
    });
    r.schema_version = "mantra.vpc-request/v0".into();
    r.interval = 1.0;
    r.minimum_records = 0;
    r.correction = Correction::Prediction {
        lower_bound: f64::INFINITY,
    };
    r.stratify = Some(Stratify {
        covariate: "WT".into(),
        breaks: Some(vec![70.0, 60.0]),
        ..Default::default()
    });
    r.select = Some(RecordSelection {
        time: Some(TimeWindow {
            on: XVariable::Time,
            from: None,
            to: None,
        }),
        ..Default::default()
    });
    let problems = r.problems();
    for says in [
        "schema_version: expected mantra.vpc-request/v1alpha1, found mantra.vpc-request/v0",
        "interval: 1 is not in (0, 1)",
        "binning.edges: at least two strictly increasing edges",
        "correction.lower_bound: a finite bound",
        "stratify.breaks: strictly increasing",
        "select.time: declare `from`, `to` or both",
        "minimum_records: at least one",
    ] {
        assert!(problems.iter().any(|p| p == says), "{says}: {problems:?}");
    }
    assert_eq!(problems.len(), 7, "{problems:?}");
    let error = case.run(&r).unwrap_err();
    assert!(
        error.starts_with("the VPC request is invalid: schema_version"),
        "{error}"
    );

    let binless = |method: BinlessMethod, grid_points: usize| {
        request(Binning::Binless {
            method,
            grid_points,
        })
        .problems()
    };
    assert_eq!(
        binless(
            BinlessMethod::KernelQuantile {
                bandwidth: Bandwidth::Value { h: 0.0 }
            },
            1
        ),
        vec![
            "binning.grid_points: at least two".to_string(),
            "binning.method.bandwidth.h: 0 is not positive".to_string()
        ]
    );
    assert_eq!(
        binless(
            BinlessMethod::AdditiveQuantileRegression {
                lambda: Lambda::Value { lambda: -1.0 }
            },
            5
        ),
        vec!["binning.method.lambda: -1 is not nonnegative".to_string()]
    );
    for candidates in [vec![], vec![1.0, f64::NAN]] {
        assert_eq!(
            binless(
                BinlessMethod::AdditiveQuantileRegression {
                    lambda: Lambda::Aic { candidates }
                },
                5
            ),
            vec!["binning.method.lambda.candidates: one or more nonnegative values".to_string()]
        );
    }
    assert!(binless(
        BinlessMethod::KernelQuantile {
            bandwidth: Bandwidth::Silverman
        },
        2
    )
    .is_empty());
}

// --- Binned checks -----------------------------------------------------------------------------

#[test]
fn right_closed_edges_put_an_edge_value_in_the_bin_below_and_an_empty_bin_is_undefined() {
    let case = Case::new(&[1.0, 1.0, 2.0, 2.0], &[1.0, 3.0, 5.0, 7.0], 3);
    let edges = vec![0.0, 1.0, 2.0, 3.0];
    let right = case
        .run(&request(Binning::Edges {
            edges: edges.clone(),
            closed: Closed::Right,
        }))
        .unwrap();
    let left = case
        .run(&request(Binning::Edges {
            edges,
            closed: Closed::Left,
        }))
        .unwrap();
    let counts = |s: &VpcSummary| {
        s.strata[0]
            .bins
            .iter()
            .map(|b| b.records)
            .collect::<Vec<_>>()
    };
    // (0, 1] holds x = 1 and (1, 2] holds x = 2; [1, 2) holds x = 1 and [2, 3] x = 2.
    assert_eq!(counts(&right), vec![2, 2, 0]);
    assert_eq!(counts(&left), vec![0, 2, 2]);
    // The first right-closed bin is closed on both sides: x = 1 on its lower edge is in it.
    let first = case
        .run(&request(Binning::Edges {
            edges: vec![1.0, 2.0],
            closed: Closed::Right,
        }))
        .unwrap();
    assert_eq!(counts(&first), vec![4]);
    // The empty bin's x is its midpoint and nothing in it is defined.
    let empty = &left.strata[0].bins[0];
    assert_eq!(empty.x, 0.5);
    assert_eq!(
        empty.observed[0].undefined.as_deref(),
        Some("fewer than 1 records")
    );
    assert_eq!(empty.simulated[0].defined_replicates, 0);
    assert_eq!(empty.simulated[0].median, None);
    assert_eq!(empty.simulated_expected, 0);
    // (1, 2] of the right-closed check: observed median of {5, 7} is 6, replicate k's is 6 + k.
    let bin = &right.strata[0].bins[1];
    assert_eq!(bin.observed[0].value, Some(6.0));
    assert_eq!(
        (
            bin.simulated[0].lower,
            bin.simulated[0].median,
            bin.simulated[0].upper
        ),
        (Some(6.5), Some(7.0), Some(7.5))
    );
}

#[test]
fn equal_count_bins_on_one_x_value_are_one_bin() {
    let case = Case::new(&[2.0, 2.0, 2.0], &[1.0, 2.0, 9.0], 2);
    let s = case.run(&request(Binning::EqualCount { bins: 4 })).unwrap();
    let bins = &s.strata[0].bins;
    assert_eq!(bins.len(), 1);
    assert_eq!(
        (bins[0].lower, bins[0].upper, bins[0].records),
        (2.0, 2.0, 3)
    );
    assert_eq!(bins[0].observed[0].value, Some(2.0));
}

#[test]
fn records_of_other_states_and_without_an_x_are_counted_by_name() {
    let mut case = Case::new(&[1.0, 1.0, 2.0], &[1.0, 2.0, 3.0], 2);
    case.records
        .push(other("s9", 9, E, 1.0, PredictionRecordState::Missing));
    case.records
        .push(other("s9", 10, E, 1.0, PredictionRecordState::Excluded));
    case.records
        .push(other("s9", 11, E, 2.0, PredictionRecordState::Missing));
    // Another endpoint's record is not this check's.
    case.records.push(observed("s9", 12, "other", 1.0, 4.0));
    // A record without an x (time after dose, before any dose).
    case.x.remove(&case.records[0].key());
    let s = case
        .run(&request(Binning::DistinctX { maximum: 5 }))
        .unwrap();
    assert_eq!(
        s.other_states,
        BTreeMap::from([("excluded".to_string(), 1), ("missing".to_string(), 2)])
    );
    assert_eq!(s.excluded.len(), 1);
    assert_eq!(
        (s.excluded[0].subject.as_str(), s.excluded[0].source_row),
        ("s0", 0)
    );
    assert_eq!(
        s.excluded[0].reason,
        "no dose at or before the record (time after dose)"
    );
    assert!(s
        .notes
        .contains(&"1 records excluded, each named in the summary".to_string()));
    assert_eq!(
        s.notes.last().unwrap(),
        "design assumptions: fixed dosing and sampling as recorded"
    );
    assert_eq!(
        s.strata[0]
            .bins
            .iter()
            .map(|b| b.records)
            .collect::<Vec<_>>(),
        vec![1, 1]
    );
    // Nothing left to compare is refused by name.
    let mut empty = Case::new(&[1.0], &[1.0], 2);
    empty.records[0].state = PredictionRecordState::Missing;
    assert!(empty
        .run(&request(Binning::DistinctX { maximum: 5 }))
        .unwrap_err()
        .contains("the endpoint `conc` has no observed or censored record to check"));
}

#[test]
fn a_record_censored_above_sits_above_every_value_on_both_sides() {
    let mut case = Case::new(&[1.0, 1.0, 1.0, 1.0], &[1.0, 2.0, 3.0, 4.0], 4);
    case.records[3] = above("s3", 3, E, 1.0, 10.0);
    // Replicate 0 draws the record above its limit, replicate 1 below the declared one.
    case.set(3, 0, SimulatedValue::CensoredAbove);
    case.set(0, 1, SimulatedValue::Censored);
    case.set(2, 3, SimulatedValue::Unfollowed);
    let mut r = request(Binning::DistinctX { maximum: 5 });
    r.quantiles = vec![0.5, 0.95];
    let s = case.run(&r).unwrap();
    let bin = &s.strata[0].bins[0];
    // Observed {1, 2, 3, +inf}: the median 2.5; the 95th percentile reaches the censored record.
    assert_eq!(bin.observed[0].value, Some(2.5));
    assert_eq!(
        bin.observed[1].undefined.as_deref(),
        Some("falls among censored records")
    );
    assert_eq!(bin.observed_censored, 1);
    // Replicate medians: {1, 2, 3, +inf} -> 2.5; {-inf, 3, 4, 5} -> 3.5; {3, 4, 5, 6} -> 4.5;
    // {4, 5, 7} (one unfollowed) -> 5.
    let medians = [2.5, 3.5, 4.5, 5.0];
    let sim = &bin.simulated[0];
    assert_eq!(sim.median, Some(type7(&medians, 0.5)));
    assert_eq!(sim.lower, Some(type7(&medians, 0.25)));
    assert_eq!(sim.defined_replicates, 4);
    // The 95th percentile reaches the value above the limit in replicate 0 alone.
    assert_eq!(bin.simulated[1].defined_replicates, 3);
    // Only values below a limit count as censored, on both sides (issue #442): the observed
    // record above its limit does not, and in the replicates only replicate 1's one of four does.
    let fraction = bin.censored_fraction.as_ref().unwrap();
    assert_eq!(fraction.observed, 0.0);
    assert_eq!(
        fraction.simulated_upper,
        type7(&[0.0, 0.25, 0.0, 0.0], 0.75)
    );
    assert_eq!(bin.simulated_unfollowed, 1);
    assert_eq!(s.strata[0].simulated_unfollowed, 1);
    assert!(s.notes.contains(
        &"1 simulated values come after their subject's follow-up ended (a terminal event) and are not compared"
            .to_string()
    ));
}

#[test]
fn a_bin_counts_only_its_observed_records_below_a_limit_in_the_censored_fraction() {
    // Issue #442: one record censored below, one above, two observed. The fraction is 1/4 on
    // the observed side, as the simulated side counts it; both stay in `observed_censored`.
    let mut case = Case::new(&[1.0, 1.0, 1.0, 1.0], &[1.0, 2.0, 3.0, 4.0], 2);
    case.records[0] = below("s0", 0, E, 1.0, 0.5);
    case.records[3] = above("s3", 3, E, 1.0, 10.0);
    case.set(0, 0, SimulatedValue::Censored);
    case.set(3, 0, SimulatedValue::CensoredAbove);
    let mut r = request(Binning::DistinctX { maximum: 5 });
    r.simulated_lloq = Some(0.5);
    let s = case.run(&r).unwrap();
    let bin = &s.strata[0].bins[0];
    assert_eq!(bin.observed_censored, 2);
    let fraction = bin.censored_fraction.as_ref().unwrap();
    assert_eq!(fraction.observed, 0.25);
    // Replicate 0: one below of four; replicate 1: none.
    assert_eq!(fraction.simulated_upper, type7(&[0.25, 0.0], 0.75));
}

#[test]
fn strata_are_summarized_apart_in_their_order_of_appearance() {
    let mut case = Case::new(&[1.0, 1.0, 1.0, 1.0], &[1.0, 2.0, 10.0, 20.0], 2);
    for (i, name) in ["b", "b", "a", "a"].iter().enumerate() {
        case.strata.insert(case.records[i].key(), (*name).into());
    }
    let s = case
        .run(&request(Binning::DistinctX { maximum: 5 }))
        .unwrap();
    let names: Vec<&str> = s.strata.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, vec!["b", "a"]);
    assert_eq!(s.strata[0].bins[0].observed[0].value, Some(1.5));
    assert_eq!(s.strata[1].bins[0].observed[0].value, Some(15.0));
    assert_eq!(s.strata[1].points.len(), 2);
}

#[test]
fn declared_strata_come_in_their_declared_order_with_the_missing_stratum_last() {
    use mantra_predictive_check::vpc::{order_strata, MissingStratum};
    let by_breaks = Stratify {
        covariate: "WT".into(),
        breaks: Some(vec![60.0, 80.0]),
        missing: MissingStratum::Stratum,
        ..Default::default()
    };
    let met = |names: &[&str]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();
    assert_eq!(
        order_strata(
            Some(&by_breaks),
            met(&["WT >= 80", "WT missing", "WT < 60", "WT in [60, 80)"])
        ),
        ["WT < 60", "WT in [60, 80)", "WT >= 80", "WT missing"]
    );
    let by_levels = Stratify {
        covariate: "SEX".into(),
        levels: Some(vec!["F".into(), "M".into()]),
        ..Default::default()
    };
    assert_eq!(
        order_strata(Some(&by_levels), met(&["SEX = M", "SEX = F"])),
        ["SEX = F", "SEX = M"]
    );
    // Undeclared levels keep the order they were met in; no declaration, no reordering.
    let undeclared = Stratify {
        covariate: "SEX".into(),
        ..Default::default()
    };
    assert_eq!(
        order_strata(Some(&undeclared), met(&["SEX = M", "SEX = F"])),
        ["SEX = M", "SEX = F"]
    );
    assert_eq!(order_strata(None, met(&["b", "a"])), ["b", "a"]);
    // And the summary itself reports them so.
    let mut case = Case::new(&[1.0, 1.0, 1.0, 1.0], &[1.0, 2.0, 10.0, 20.0], 2);
    for (i, name) in ["SEX = M", "SEX = M", "SEX = F", "SEX = F"]
        .iter()
        .enumerate()
    {
        case.strata.insert(case.records[i].key(), (*name).into());
    }
    let mut r = request(Binning::DistinctX { maximum: 5 });
    r.stratify = Some(by_levels.clone());
    let s = case.run(&r).unwrap();
    let names: Vec<&str> = s.strata.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["SEX = F", "SEX = M"]);
    let both = Stratify {
        breaks: Some(vec![1.0]),
        levels: Some(vec!["F".into(), "F".into()]),
        ..by_levels
    };
    assert_eq!(
        both.problems(),
        [
            "stratify: breaks (a numeric covariate) or levels (a categorical one), not both",
            "stratify.levels: each level once"
        ]
    );
}

// --- The variability correction ----------------------------------------------------------------

const ONE_E: f64 = std::f64::consts::E;

/// One record with PRED 2 and PRED_ref 4; analysis replicates `1, e, e^2` (log SD 1) and reference
/// replicates `1, e^2, e^4` (log SD 2), so the ratio is 2; a second record whose reference has one
/// value only, so it takes none.
fn variability_case() -> Case {
    let mut case = Case::new(&[1.0, 2.0], &[1.0, 1.0], 3);
    case.records[0].pred = Some(2.0);
    case.records[1].pred = Some(2.0);
    let (a, b) = (case.records[0].key(), case.records[1].key());
    case.simulated
        .insert(a.clone(), values(&[1.0, ONE_E, ONE_E * ONE_E]));
    case.simulated.insert(b.clone(), values(&[1.0, 2.0, 4.0]));
    case.reference_pred = Some(BTreeMap::from([(a.clone(), 4.0), (b.clone(), 4.0)]));
    case.reference_simulated = Some(BTreeMap::from([
        (a, values(&[1.0, ONE_E.powi(2), ONE_E.powi(4)])),
        (
            b,
            vec![
                SimulatedValue::Value(3.0),
                SimulatedValue::Absent,
                SimulatedValue::Censored,
            ],
        ),
    ]));
    case
}

fn reference(variability: bool) -> Correction {
    Correction::Reference {
        reference_description: "70 kg, 100 mg".into(),
        variability,
    }
}

#[test]
fn the_variability_correction_scales_about_the_reference_prediction_by_the_log_sd_ratio() {
    let case = variability_case();
    let mut r = request(Binning::DistinctX { maximum: 5 });
    r.correction = reference(true);
    let s = case.run(&r).unwrap();
    assert_eq!(s.kind, "rcvpc");
    // Record 0: y = 1 corrects to 1 x 4/2 = 2, then exp(ln 4 + (ln 2 - ln 4) x 2) = 1. Each
    // simulated x corrects to 2x, then 4 (2x / 4)^2 = x^2: 1, e^2, e^4.
    let bin = &s.strata[0].bins[0];
    assert!(close(bin.observed[0].value.unwrap(), 1.0, 1e-12));
    let sim = &bin.simulated[0];
    assert!(close(sim.median.unwrap(), ONE_E.powi(2), 1e-12));
    assert!(close(
        sim.lower.unwrap(),
        0.5 * (1.0 + ONE_E.powi(2)),
        1e-12
    ));
    assert!(close(
        sim.upper.unwrap(),
        0.5 * (ONE_E.powi(2) + ONE_E.powi(4)),
        1e-12
    ));
    // Record 1 has one positive reference value: the reference correction alone, 1 x 4/2.
    assert_eq!(s.strata[0].bins[1].observed[0].value, Some(2.0));
    assert!(s.notes.iter().any(|n| n.starts_with(
        "1 records have fewer than two positive uncensored simulated values on a side"
    )));
    // Without the variability correction record 0 is 2 and its replicates 2, 2e, 2e^2.
    r.correction = reference(false);
    let plain = case.run(&r).unwrap();
    assert_eq!(plain.strata[0].bins[0].observed[0].value, Some(2.0));
    assert!(close(
        plain.strata[0].bins[0].simulated[0].median.unwrap(),
        2.0 * ONE_E,
        1e-12
    ));
}

#[test]
fn the_variability_correction_needs_the_reference_simulations() {
    let mut case = variability_case();
    case.reference_simulated = None;
    let mut r = request(Binning::DistinctX { maximum: 5 });
    r.correction = reference(true);
    assert_eq!(
        case.run(&r).unwrap_err(),
        "the reference variability correction needs simulations of the reference dataset"
    );
    // A record without a reference prediction has no valid correction and is excluded by name.
    let mut case = variability_case();
    let key = case.records[1].key();
    case.reference_pred.as_mut().unwrap().remove(&key);
    r.correction = reference(false);
    let s = case.run(&r).unwrap();
    assert_eq!(s.excluded.len(), 1);
    assert_eq!(s.excluded[0].reason, "no valid rcvpc correction (PRED 2)");
}

// --- Binless: kernel quantiles -----------------------------------------------------------------

fn kernel(bandwidth: Bandwidth, grid_points: usize) -> VpcRequest {
    request(Binning::Binless {
        method: BinlessMethod::KernelQuantile { bandwidth },
        grid_points,
    })
}

#[test]
fn a_wide_kernel_gives_every_grid_point_the_strata_type_5_quantile() {
    let case = Case::new(
        &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        5,
    );
    let s = case.run(&kernel(Bandwidth::Value { h: 1e6 }, 3)).unwrap();
    let stratum = &s.strata[0];
    let smoothing = stratum.smoothing.as_ref().unwrap();
    assert_eq!(smoothing.method, "kernel_quantile");
    assert_eq!(smoothing.bandwidth, Some(1e6));
    let xs: Vec<f64> = stratum.bins.iter().map(|b| b.x).collect();
    assert_eq!(xs, vec![0.0, 2.5, 5.0]);
    for bin in &stratum.bins {
        // Equal weights: Hyndman-Fan type 5 of 1..6, (3 + 4) / 2; replicate k's 3.5 + k.
        assert!(close(bin.observed[0].value.unwrap(), 3.5, 1e-9));
        assert!(close(bin.effective_records.unwrap(), 6.0, 1e-9));
        let sim = &bin.simulated[0];
        assert!(close(sim.median.unwrap(), 5.5, 1e-9));
        assert!(close(sim.lower.unwrap(), 4.5, 1e-9));
        assert!(close(sim.upper.unwrap(), 6.5, 1e-9));
        assert_eq!((bin.records, bin.simulated_expected), (6, 30));
        assert_eq!((bin.lower, bin.upper), (bin.x, bin.x));
    }
    assert_eq!(stratum.points.len(), 6);
}

#[test]
fn a_narrow_kernel_reads_each_record_alone_and_counts_its_effective_records() {
    let case = Case::new(&[0.0, 1.0, 2.0], &[5.0, 7.0, 9.0], 2);
    let s = case.run(&kernel(Bandwidth::Value { h: 1e-3 }, 3)).unwrap();
    let observed: Vec<f64> = s.strata[0]
        .bins
        .iter()
        .map(|b| b.observed[0].value.unwrap())
        .collect();
    assert_eq!(observed, vec![5.0, 7.0, 9.0]);
    assert!(s.strata[0]
        .bins
        .iter()
        .all(|b| b.effective_records == Some(1.0)));
    // At least two effective records leaves every grid point undefined on both sides.
    let mut r = kernel(Bandwidth::Value { h: 1e-3 }, 3);
    r.minimum_records = 2;
    let s = case.run(&r).unwrap();
    for bin in &s.strata[0].bins {
        assert_eq!(
            bin.observed[0].undefined.as_deref(),
            Some("fewer than 2 effective records")
        );
        assert_eq!(bin.simulated[0].defined_replicates, 0);
    }
}

#[test]
fn silvermans_bandwidth_is_the_rule_of_thumb_and_needs_two_distinct_x() {
    let xs = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let case = Case::new(&xs, &[1.0; 6], 2);
    let s = case.run(&kernel(Bandwidth::Silverman, 4)).unwrap();
    // sd = sqrt(3.5); IQR (type 7) = 3.75 - 1.25 = 2.5; min(sd, IQR / 1.34) = 2.5 / 1.34.
    let want = 0.9 * (2.5_f64 / 1.34).min(3.5_f64.sqrt()) * mantra_types::math::powf(6.0, -0.2);
    let h = s.strata[0].smoothing.as_ref().unwrap().bandwidth.unwrap();
    assert!(close(h, want, 1e-12), "{h} {want}");
    let one = Case::new(&[3.0], &[1.0], 2);
    assert_eq!(
        one.run(&kernel(Bandwidth::Silverman, 4)).unwrap_err(),
        "Silverman's bandwidth needs at least two x values"
    );
    let same = Case::new(&[3.0, 3.0], &[1.0, 2.0], 2);
    assert!(same
        .run(&kernel(Bandwidth::Silverman, 4))
        .unwrap_err()
        .contains("every x is the same; declare one"));
    // A stratum on one x value has one grid point, whatever the request's count.
    let s = same.run(&kernel(Bandwidth::Value { h: 1.0 }, 4)).unwrap();
    assert_eq!(s.strata[0].bins.len(), 1);
    assert_eq!(s.strata[0].bins[0].x, 3.0);
}

#[test]
fn kernel_censoring_is_counted_by_weight_and_leaves_a_low_percentile_undefined() {
    let mut case = Case::new(
        &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        5,
    );
    case.records[0] = below("s0", 0, E, 0.0, 1.5);
    // Two failures: replicate 2 has no value of record 1, replicate 3 none past follow-up.
    case.set(1, 2, SimulatedValue::Absent);
    case.set(4, 3, SimulatedValue::Unfollowed);
    let mut r = kernel(Bandwidth::Value { h: 1e6 }, 2);
    r.quantiles = vec![0.05, 0.5];
    r.interval = 0.9;
    r.simulated_lloq = Some(1.5);
    let s = case.run(&r).unwrap();
    let bin = &s.strata[0].bins[0];
    assert_eq!(
        bin.observed[0].undefined.as_deref(),
        Some("falls among censored records")
    );
    // {-inf, 2, 3, 4, 5, 6}: type 5 at 0.5 lies between 3 and 4.
    assert!(close(bin.observed[1].value.unwrap(), 3.5, 1e-9));
    assert_eq!(bin.observed_censored, 1);
    let points = &s.strata[0].points;
    assert_eq!(points[0].value, None);
    assert!(points[0].censored);
    // Replicate 0 simulates 1 below 1.5: one sixth of the weight; the others none.
    let fraction = bin.censored_fraction.as_ref().unwrap();
    assert!(close(fraction.observed, 1.0 / 6.0, 1e-9));
    let fractions = [1.0 / 6.0, 0.0, 0.0, 0.0, 0.0];
    assert!(close(
        fraction.simulated_upper,
        type7(&fractions, 0.95),
        1e-9
    ));
    assert_eq!(fraction.simulated_median, 0.0);
    assert_eq!(
        (bin.simulated_absent, bin.replicates_with_absent_values),
        (1, 1)
    );
    assert_eq!(s.strata[0].simulated_unfollowed, 1);
    assert!(s
        .notes
        .iter()
        .any(|n| n.starts_with("1 simulated values are absent")));
}

#[test]
fn kernel_prediction_correction_reads_the_kernel_median_of_the_predictions() {
    // Three records at each of x = 0, 1, 2 with PRED 1, 2, 4: a wide kernel's median PRED is 2,
    // so y = (1, 4, 4) corrects to (2, 4, 2).
    let xs = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
    let ys = [1.0, 4.0, 4.0, 1.0, 4.0, 4.0, 1.0, 4.0, 4.0];
    let mut case = Case::new(&xs, &ys, 2);
    for (i, r) in case.records.iter_mut().enumerate() {
        r.pred = Some([1.0, 2.0, 4.0][i % 3]);
    }
    let mut r = kernel(Bandwidth::Value { h: 1e6 }, 2);
    r.correction = Correction::Prediction { lower_bound: 0.0 };
    let s = case.run(&r).unwrap();
    assert_eq!(s.kind, "pcvpc");
    let mut corrected: Vec<f64> = s.strata[0]
        .points
        .iter()
        .map(|p| p.value.unwrap())
        .collect();
    corrected.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let want = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 4.0, 4.0, 4.0];
    for (a, b) in corrected.iter().zip(want) {
        assert!(close(*a, b, 1e-9), "{corrected:?}");
    }
    // Uncorrected the median would be 4; corrected it is 2.
    assert!(close(
        s.strata[0].bins[0].observed[0].value.unwrap(),
        2.0,
        1e-9
    ));
}

#[test]
fn binless_reference_correction_with_variability_matches_the_binned_one() {
    let case = variability_case();
    let mut r = kernel(Bandwidth::Value { h: 1e-3 }, 2);
    r.correction = reference(true);
    let s = case.run(&r).unwrap();
    let bins = &s.strata[0].bins;
    assert!(close(bins[0].observed[0].value.unwrap(), 1.0, 1e-12));
    assert!(close(
        bins[0].simulated[0].median.unwrap(),
        ONE_E.powi(2),
        1e-12
    ));
    assert!(close(bins[1].observed[0].value.unwrap(), 2.0, 1e-12));
    assert!(s
        .notes
        .iter()
        .any(|n| n.starts_with("1 records have fewer than two positive")));
    // A record with no valid correction is excluded by name, here as in a binned check.
    let mut case = variability_case();
    case.records[1].pred = Some(0.0);
    r.correction = reference(false);
    let s = case.run(&r).unwrap();
    assert_eq!(s.excluded[0].reason, "no valid rcvpc correction (PRED 0)");
    assert_eq!(s.strata[0].bins[0].records, 1);
}

// --- Binless: additive quantile regression -----------------------------------------------------

fn aqr(lambda: Lambda, grid_points: usize) -> VpcRequest {
    request(Binning::Binless {
        method: BinlessMethod::AdditiveQuantileRegression { lambda },
        grid_points,
    })
}

#[test]
fn a_heavily_penalized_regression_on_a_line_is_that_line_for_every_percentile() {
    let xs = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let ys: Vec<f64> = xs.iter().map(|x| 1.0 + 2.0 * x).collect();
    let case = Case::new(&xs, &ys, 5);
    let mut r = aqr(Lambda::Value { lambda: 1e6 }, 3);
    r.quantiles = vec![0.1, 0.5, 0.9];
    let s = case.run(&r).unwrap();
    let stratum = &s.strata[0];
    let smoothing = stratum.smoothing.as_ref().unwrap();
    assert_eq!(smoothing.method, "additive_quantile_regression");
    assert_eq!(smoothing.bandwidth, None);
    assert_eq!(smoothing.lambdas.len(), 3);
    for q in &smoothing.lambdas {
        assert_eq!(q.lambda, 1e6);
        assert!(q.criterion.is_empty());
        assert!(q.observed_objective.unwrap().abs() < 1e-6);
        assert_eq!(q.replicate_objectives.len(), 5);
    }
    for (bin, at) in stratum.bins.iter().zip([0.0, 2.5, 5.0]) {
        assert_eq!(bin.x, at);
        assert_eq!(bin.effective_records, None);
        for (o, sim) in bin.observed.iter().zip(&bin.simulated) {
            assert!(close(o.value.unwrap(), 1.0 + 2.0 * at, 1e-6), "{o:?}");
            // Replicate k is the line plus k: k = 0..4 has median 2, quartiles 1 and 3.
            assert!(close(sim.median.unwrap(), 3.0 + 2.0 * at, 1e-6));
            assert!(close(sim.lower.unwrap(), 2.0 + 2.0 * at, 1e-6));
            assert!(close(sim.upper.unwrap(), 4.0 + 2.0 * at, 1e-6));
        }
    }
}

#[test]
fn the_aic_chooses_the_candidate_that_leaves_check_loss_and_records_each_score() {
    // y = x + (0, 1, 0, -1, 0): unpenalized, each knot interpolates its record (no loss, no AIC);
    // heavily penalized, the least-absolute-deviation line is y = x, loss (1 + 1) / 2 = 1, three
    // records interpolated.
    let xs = [0.0, 1.0, 2.0, 3.0, 4.0];
    let ys = [0.0, 2.0, 2.0, 2.0, 4.0];
    let case = Case::new(&xs, &ys, 2);
    let s = case
        .run(&aqr(
            Lambda::Aic {
                candidates: vec![0.0, 1e6],
            },
            5,
        ))
        .unwrap();
    let q = &s.strata[0].smoothing.as_ref().unwrap().lambdas[0];
    assert_eq!(q.lambda, 1e6);
    assert_eq!(q.criterion.len(), 2);
    assert_eq!((q.criterion[0].lambda, q.criterion[0].aic), (0.0, None));
    let n: f64 = 5.0;
    let want = -2.0 * n * (ln(0.25) - 1.0 - ln(1.0 / n)) + 2.0 * 3.0;
    assert!(close(q.criterion[1].aic.unwrap(), want, 1e-6), "{q:?}");
    for (bin, at) in s.strata[0].bins.iter().zip(xs) {
        assert!(close(bin.observed[0].value.unwrap(), at, 1e-6));
    }
    // Where every candidate interpolates every record, no AIC chooses one.
    let error = case
        .run(&aqr(
            Lambda::Aic {
                candidates: vec![0.0],
            },
            5,
        ))
        .unwrap_err();
    assert!(
        error.contains("no candidate smoothing parameter of the 0.5 quantile has an AIC"),
        "{error}"
    );
}

#[test]
fn prediction_correction_reads_the_regressions_median_prediction() {
    let xs = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
    let ys = [1.0, 4.0, 4.0, 1.0, 4.0, 4.0, 1.0, 4.0, 4.0];
    let mut case = Case::new(&xs, &ys, 2);
    for (i, r) in case.records.iter_mut().enumerate() {
        r.pred = Some([1.0, 2.0, 4.0][i % 3]);
    }
    let mut r = aqr(Lambda::Value { lambda: 0.0 }, 3);
    r.correction = Correction::Prediction { lower_bound: 0.0 };
    r.quantiles = vec![0.5, 0.9];
    let s = case.run(&r).unwrap();
    let smoothing = s.strata[0].smoothing.as_ref().unwrap();
    assert_eq!(smoothing.prediction_lambda, Some(0.0));
    // The median PRED at each x is 2, so each x's records correct to {2, 4, 2}: the median 2
    // (the second of three) and the 0.9 quantile 4 (the third, 0.9 x 3 = 2.7).
    for bin in &s.strata[0].bins {
        assert!(close(bin.observed[0].value.unwrap(), 2.0, 1e-6), "{bin:?}");
        assert!(close(bin.observed[1].value.unwrap(), 4.0, 1e-6), "{bin:?}");
    }
}

#[test]
fn censored_records_enter_at_their_limit_and_a_percentile_at_it_is_undefined() {
    let xs = [0.0, 1.0, 2.0, 3.0, 4.0];
    let mut case = Case::new(&xs, &[0.2, 1.0, 2.0, 3.0, 4.0], 3);
    case.records[0] = below("s0", 0, E, 0.0, 0.5);
    let mut r = aqr(Lambda::Value { lambda: 1e6 }, 5);
    r.simulated_lloq = Some(0.5);
    let s = case.run(&r).unwrap();
    let bins = &s.strata[0].bins;
    // The line through (1, 1) ... (4, 4) is y = x; at x = 0 it is at or below the limit 0.5.
    assert_eq!(
        bins[0].observed[0].undefined.as_deref(),
        Some("at or below the limit of the censored records")
    );
    for (bin, at) in bins.iter().zip(xs).skip(1) {
        assert!(close(bin.observed[0].value.unwrap(), at, 1e-6), "{bin:?}");
    }
    // Replicate 0 draws 0.2 below the limit, its line through 0.5 and 1 .. 4; replicates 1 and 2
    // are lines shifted by 1 and 2, above the limit at x = 0 too.
    assert_eq!(bins[0].simulated[0].defined_replicates, 2);
    assert_eq!(bins[4].simulated[0].defined_replicates, 3);
    assert_eq!(bins[0].censored_fraction, None);
    assert_eq!(s.strata[0].points[0].value, None);
    // Fewer records than the minimum leave the observed curve undefined, and each replicate's.
    r.minimum_records = 6;
    let s = case.run(&r).unwrap();
    let q = &s.strata[0].smoothing.as_ref().unwrap().lambdas[0];
    assert_eq!(q.observed_objective, None);
    assert_eq!(q.replicate_objectives, vec![None, None, None]);
    assert!(s.strata[0]
        .bins
        .iter()
        .all(
            |b| b.observed[0].undefined.as_deref() == Some("fewer than 6 records")
                && b.simulated[0].defined_replicates == 0
        ));
}

#[test]
fn the_regression_refuses_right_censoring_and_a_corrected_check_with_censoring() {
    let mut case = Case::new(&[0.0, 1.0, 2.0], &[1.0, 2.0, 3.0], 2);
    case.records[2] = above("s2", 2, E, 2.0, 2.5);
    let error = case
        .run(&aqr(Lambda::Value { lambda: 1.0 }, 3))
        .unwrap_err();
    assert!(
        error.contains("takes records censored below a limit only"),
        "{error}"
    );
    let mut case = Case::new(&[0.0, 1.0, 2.0], &[1.0, 2.0, 3.0], 2);
    case.records[0] = below("s0", 0, E, 0.0, 0.5);
    let mut r = aqr(Lambda::Value { lambda: 1.0 }, 3);
    r.simulated_lloq = Some(0.5);
    r.correction = Correction::Prediction { lower_bound: 0.0 };
    let error = case.run(&r).unwrap_err();
    assert!(
        error.contains("defined for an uncorrected check, not a pcvpc"),
        "{error}"
    );
    // A simulation whose records are censored where the observed ones are not (another design's
    // simulation): below a limit no one declares, or above one, is refused by name, never
    // entered at a made-up limit.
    let mut case = Case::new(&[0.0, 1.0, 2.0], &[1.0, 2.0, 3.0], 2);
    case.set(1, 1, SimulatedValue::Censored);
    let r = aqr(Lambda::Value { lambda: 1.0 }, 3);
    assert_eq!(
        case.run(&r).unwrap_err(),
        "the simulated value of subject s1 source row 1 in replicate 1 is censored below a limit \
         that neither the record nor the request (simulated_lloq) declares"
    );
    let mut declared = r.clone();
    declared.simulated_lloq = Some(0.5);
    assert!(case.run(&declared).is_ok());
    let mut case = Case::new(&[0.0, 1.0, 2.0], &[1.0, 2.0, 3.0], 2);
    case.set(2, 0, SimulatedValue::CensoredAbove);
    assert_eq!(
        case.run(&r).unwrap_err(),
        "the simulated value of subject s2 source row 2 in replicate 0 is censored above a limit; \
         binless additive quantile regression takes records censored below a limit only (use \
         kernel_quantile)"
    );
}

// --- Coverage of the remaining refusals and wire rules (issue #432) -----------------------------

#[test]
fn an_empty_level_list_is_a_problem_of_the_stratification() {
    let stratify = Stratify {
        covariate: "SEX".into(),
        levels: Some(vec![]),
        ..Default::default()
    };
    assert_eq!(
        stratify.problems(),
        vec!["stratify.levels: at least one level".to_string()]
    );
}

#[test]
fn an_absent_simulated_value_refuses_the_check_under_the_refuse_policy() {
    let mut case = Case::new(&[0.0, 1.0, 2.0], &[1.0, 2.0, 3.0], 3);
    case.set(0, 1, SimulatedValue::Absent);
    case.set(2, 2, SimulatedValue::Absent);
    let mut r = request(Binning::DistinctX { maximum: 5 });
    r.failure_policy = FailurePolicy::Refuse;
    assert_eq!(
        case.run(&r).unwrap_err(),
        "2 simulated values are absent and the failure policy refuses the check"
    );
    // Kept in the denominator, the same values are counted and the check runs.
    r.failure_policy = FailurePolicy::KeepInDenominator;
    let s = case.run(&r).unwrap();
    assert_eq!(s.strata[0].simulated_absent, 2);
}

/// An absent simulated value in a binless regression stays out of its replicate's fit and in the
/// denominator: the replicate's curve is fitted on the records it has.
#[test]
fn an_absent_value_in_a_quantile_regression_is_left_out_of_its_replicate_only() {
    let xs = [0.0, 1.0, 2.0, 3.0, 4.0];
    let mut case = Case::new(&xs, &[0.0, 1.0, 2.0, 3.0, 4.0], 2);
    case.set(4, 1, SimulatedValue::Absent);
    let s = case.run(&aqr(Lambda::Value { lambda: 1e6 }, 5)).unwrap();
    let stratum = &s.strata[0];
    assert_eq!(stratum.simulated_absent, 1);
    // Replicate 1 draws y + 1 on the four records it has: its line is still y = x + 1 over
    // [0, 3], so the median of the two replicates' lines is x + 0.5 there. Its fit ends at its
    // last record, x = 3: at x = 4 only replicate 0's line (y = x) is defined.
    for (bin, at) in stratum.bins.iter().zip(xs).take(4) {
        assert_eq!(bin.simulated[0].defined_replicates, 2, "{bin:?}");
        assert!(
            close(bin.simulated[0].median.unwrap(), at + 0.5, 1e-6),
            "{bin:?}"
        );
    }
    let last = &stratum.bins[4].simulated[0];
    assert_eq!(last.defined_replicates, 1, "{last:?}");
    assert!(close(last.median.unwrap(), 4.0, 1e-6), "{last:?}");
    assert_eq!(
        (
            stratum.bins[4].simulated_absent,
            stratum.bins[4].replicates_with_absent_values
        ),
        (1, 1)
    );
}

/// The follow-up and undefined counts are written only where they are not zero: a summary of a
/// check that has none reads as one written before the counts existed.
#[test]
fn zero_follow_up_counts_are_left_out_of_the_written_summary() {
    let mut case = Case::new(&[0.0, 1.0], &[1.0, 2.0], 2);
    let s = case
        .run(&request(Binning::DistinctX { maximum: 5 }))
        .unwrap();
    let written = serde_json::to_value(&s).unwrap();
    let stratum = &written["strata"][0];
    for key in ["simulated_unfollowed", "simulated_undefined"] {
        assert!(stratum.get(key).is_none(), "{key}: {stratum}");
        assert!(stratum["bins"][0].get(key).is_none(), "{key}: {stratum}");
    }
    assert_eq!(stratum["simulated_absent"], 0);
    case.set(1, 0, SimulatedValue::Unfollowed);
    case.set(1, 1, SimulatedValue::Undefined);
    let s = case
        .run(&request(Binning::DistinctX { maximum: 5 }))
        .unwrap();
    let written = serde_json::to_value(&s).unwrap();
    let stratum = &written["strata"][0];
    assert_eq!(stratum["simulated_unfollowed"], 1);
    assert_eq!(stratum["simulated_undefined"], 1);
    assert_eq!(stratum["bins"][1]["simulated_unfollowed"], 1);
    assert_eq!(stratum["bins"][1]["simulated_undefined"], 1);
    assert!(stratum["bins"][0].get("simulated_unfollowed").is_none());
    let back: VpcSummary = serde_json::from_value(written).unwrap();
    assert_eq!(back, s);
}
