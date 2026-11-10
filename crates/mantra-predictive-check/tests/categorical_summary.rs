//! The categorical VPC's computation on hand-built records (issue #87, `docs/vpc.md`,
//! "Categorical and count endpoints"): each bin's or grid point's category proportions recomputed
//! here, each replicate first and then across replicates, absent values out of their replicate's
//! denominator and counted, and the penalized multinomial logit's choices and failures by name.

mod support;

use mantra_engine::PredictionRecordState;
use mantra_predictive_check::categorical::{
    summarize, CategoricalBinning, CategoricalInputs, CategoricalSmoother, CategoricalStatistic,
    CategoricalVpcRequest, CategoricalVpcSummary, Categories, LogitLambda,
    CATEGORICAL_VPC_REQUEST_SCHEMA, CATEGORICAL_VPC_SUMMARY_SCHEMA,
};
use mantra_predictive_check::records::{CheckRecord, RecordKey, SimulatedValue};
use mantra_predictive_check::selection::{DoseNumber, RecordSelection};
use mantra_predictive_check::vpc::{Bandwidth, Binning, Closed, FailurePolicy, XVariable};
use mantra_types::quantile::QuantileType;
use std::collections::BTreeMap;
use support::{close, observed, other, simulated_by_replicate, type7, values};

const E: &str = "DV";

fn request(binning: CategoricalBinning, categories: Categories) -> CategoricalVpcRequest {
    CategoricalVpcRequest {
        schema_version: CATEGORICAL_VPC_REQUEST_SCHEMA.into(),
        endpoint: None,
        x: XVariable::Time,
        binning,
        categories,
        statistic: CategoricalStatistic::Proportion,
        quantile_type: QuantileType::Type7,
        interval: 0.5,
        stratify: None,
        select: None,
        minimum_records: 1,
        design_assumptions: "doses and visits as recorded".into(),
        failure_policy: FailurePolicy::KeepInDenominator,
    }
}

fn distinct() -> CategoricalBinning {
    CategoricalBinning::DistinctX { maximum: 10 }
}

fn counts(maximum: u32) -> Categories {
    Categories::Counts { maximum }
}

struct Case {
    records: Vec<CheckRecord>,
    x: BTreeMap<RecordKey, f64>,
    strata: BTreeMap<RecordKey, String>,
    simulated: BTreeMap<RecordKey, Vec<SimulatedValue>>,
    replicates: usize,
}

impl Case {
    fn new(xs: &[f64], ys: &[f64], replicates: &[Vec<f64>]) -> Self {
        let records: Vec<CheckRecord> = xs
            .iter()
            .zip(ys)
            .enumerate()
            .map(|(i, (x, y))| observed(&format!("s{i}"), i, E, *x, *y))
            .collect();
        let reps: Vec<Vec<SimulatedValue>> = replicates.iter().map(|r| values(r)).collect();
        Self {
            x: support::x_of_time(&records),
            simulated: simulated_by_replicate(&records, &reps),
            records,
            strata: BTreeMap::new(),
            replicates: replicates.len(),
        }
    }

    fn run(&self, request: &CategoricalVpcRequest) -> Result<CategoricalVpcSummary, String> {
        summarize(
            request,
            E,
            &CategoricalInputs {
                records: &self.records,
                x: &self.x,
                strata: &self.strata,
                simulated: &self.simulated,
                replicates: self.replicates,
            },
        )
    }

    fn set(&mut self, record: usize, replicate: usize, value: SimulatedValue) {
        let key = self.records[record].key();
        self.simulated.get_mut(&key).unwrap()[replicate] = value;
    }
}

/// Four records at x = 1 (counts 0, 1, 2, 5) and two at x = 2 (0, 0), in three replicates.
fn counts_case() -> Case {
    Case::new(
        &[1.0, 1.0, 1.0, 1.0, 2.0, 2.0],
        &[0.0, 1.0, 2.0, 5.0, 0.0, 0.0],
        &[
            vec![0.0, 0.0, 1.0, 3.0, 0.0, 1.0],
            vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
            vec![0.0, 2.0, 2.0, 2.0, 1.0, 1.0],
        ],
    )
}

/// The median and interval of each reported share across replicates.
fn across(replicates: &[Vec<f64>], c: usize) -> (f64, f64, f64) {
    let column: Vec<f64> = replicates.iter().map(|r| r[c]).collect();
    (
        type7(&column, 0.25),
        type7(&column, 0.5),
        type7(&column, 0.75),
    )
}

#[test]
fn each_bins_proportions_are_formed_per_replicate_then_summarized() {
    let s = counts_case().run(&request(distinct(), counts(2))).unwrap();
    assert_eq!(s.schema_version, CATEGORICAL_VPC_SUMMARY_SCHEMA);
    assert_eq!(s.categories, vec!["0", "1", ">= 2"]);
    assert_eq!(s.replicates, 3);
    let bins = &s.strata[0].bins;
    assert_eq!(bins.len(), 2);
    // x = 1: observed counts 1, 1, 2 (5 is ">= 2"); replicate shares by hand.
    let bin = &bins[0];
    assert_eq!((bin.x, bin.records), (1.0, 4));
    assert_eq!(bin.observed_counts, vec![1, 1, 2]);
    let reps = [
        vec![0.5, 0.25, 0.25],
        vec![0.0, 1.0, 0.0],
        vec![0.25, 0.0, 0.75],
    ];
    for (c, (p, want)) in bin.proportions.iter().zip([0.25, 0.25, 0.5]).enumerate() {
        assert_eq!(p.observed, Some(want));
        let (lower, median, upper) = across(&reps, c);
        assert_eq!(
            (p.lower, p.median, p.upper),
            (Some(lower), Some(median), Some(upper)),
            "{c}"
        );
        assert_eq!(p.defined_replicates, 3);
    }
    assert_eq!((bin.simulated_expected, bin.simulated_absent), (12, 0));
    // x = 2: both observed 0; replicates (1/2, 1/2, 0), (1, 0, 0), (0, 1, 0).
    let bin = &bins[1];
    assert_eq!(bin.observed_counts, vec![2, 0, 0]);
    assert_eq!(bin.proportions[0].observed, Some(1.0));
    assert_eq!(bin.proportions[0].median, Some(0.5));
    assert_eq!(bin.proportions[2].upper, Some(0.0));
    assert!(s.notes.is_empty(), "{:?}", s.notes);
    assert!(s.request_digest.starts_with("sha256:"));
}

#[test]
fn at_least_sums_each_replicates_tail_before_the_interval() {
    let mut r = request(distinct(), counts(2));
    r.statistic = CategoricalStatistic::AtLeast;
    let s = counts_case().run(&r).unwrap();
    assert_eq!(s.categories, vec![">= 1", ">= 2"]);
    let bin = &s.strata[0].bins[0];
    // The counts are still per category.
    assert_eq!(bin.observed_counts, vec![1, 1, 2]);
    let reps = [vec![0.5, 0.25], vec![1.0, 0.0], vec![0.75, 0.75]];
    for (c, (p, want)) in bin.proportions.iter().zip([0.75, 0.5]).enumerate() {
        assert_eq!(p.observed, Some(want));
        let (lower, median, upper) = across(&reps, c);
        assert_eq!(
            (p.lower, p.median, p.upper),
            (Some(lower), Some(median), Some(upper))
        );
    }
    // The tail of the medians (0.25 + 0.25) is not the median of the tails (0.75).
    assert_eq!(bin.proportions[0].median, Some(0.75));
    // Levels read in their declared order.
    let mut r = request(
        distinct(),
        Categories::Levels {
            levels: vec![0.0, 1.0, 2.0, 3.0, 5.0],
        },
    );
    r.statistic = CategoricalStatistic::AtLeast;
    assert_eq!(r.reported_labels(), vec![">= 1", ">= 2", ">= 3", ">= 5"]);
    let s = counts_case().run(&r).unwrap();
    let observed: Vec<f64> = s.strata[0].bins[0]
        .proportions
        .iter()
        .map(|p| p.observed.unwrap())
        .collect();
    assert_eq!(observed, vec![0.75, 0.5, 0.25, 0.25]);
}

#[test]
fn an_absent_value_leaves_its_replicates_denominator_and_is_counted() {
    let mut case = counts_case();
    case.set(0, 1, SimulatedValue::Absent);
    // A value drawn censored has no category either.
    case.set(4, 2, SimulatedValue::Censored);
    let s = case.run(&request(distinct(), counts(2))).unwrap();
    let bin = &s.strata[0].bins[0];
    // Replicate 1 now has three values, all 1.
    assert_eq!(bin.simulated_absent, 1);
    assert_eq!(s.strata[0].bins[1].simulated_absent, 1);
    let reps = [
        vec![0.5, 0.25, 0.25],
        vec![0.0, 1.0, 0.0],
        vec![0.25, 0.0, 0.75],
    ];
    assert_eq!(bin.proportions[1].upper, Some(across(&reps, 1).2));
    assert!(s.notes.contains(
        &"2 simulated values absent (failed subject simulations), left out of their replicate's proportions and counted"
            .to_string()
    ));
    // With four values required, replicate 1 is undefined in the first bin and no side of the
    // second bin (two records) is defined.
    let mut r = request(distinct(), counts(2));
    r.minimum_records = 4;
    let s = case.run(&r).unwrap();
    assert_eq!(s.strata[0].bins[0].proportions[0].defined_replicates, 2);
    assert_eq!(s.strata[0].bins[0].proportions[0].observed, Some(0.25));
    assert_eq!(s.strata[0].bins[1].proportions[0].observed, None);
    assert_eq!(s.strata[0].bins[1].proportions[0].defined_replicates, 0);
    r.failure_policy = FailurePolicy::Refuse;
    assert_eq!(
        case.run(&r).unwrap_err(),
        "1 simulated values are absent and the failure policy refuses the check"
    );
}

#[test]
fn a_value_outside_the_declared_categories_is_refused_by_name_on_either_side() {
    let levels = Categories::Levels {
        levels: vec![0.0, 1.0, 2.0],
    };
    let error = counts_case()
        .run(&request(distinct(), levels.clone()))
        .unwrap_err();
    assert_eq!(
        error,
        "subject s3 source row 3: the value 5 is none of the declared levels; declare every level the endpoint takes"
    );
    let mut case = counts_case();
    case.records[3].value = Some(2.0);
    let error = case.run(&request(distinct(), levels)).unwrap_err();
    assert!(
        error.starts_with(
            "the simulated value of subject s3 source row 3 in replicate 0: the value 3"
        ),
        "{error}"
    );
    let mut case = counts_case();
    case.records[1].value = Some(1.5);
    assert_eq!(
        case.run(&request(distinct(), counts(2))).unwrap_err(),
        "subject s1 source row 1: the value 1.5 is not a count"
    );
}

#[test]
fn records_of_other_states_without_an_x_or_outside_the_edges_are_counted_by_name() {
    let mut case = counts_case();
    case.records
        .push(other("s9", 9, E, 1.0, PredictionRecordState::Censored));
    case.records
        .push(other("s9", 10, E, 1.0, PredictionRecordState::Missing));
    case.records.push(observed("s9", 11, "other", 1.0, 7.0));
    case.x.remove(&case.records[4].key());
    let edges = CategoricalBinning::Edges {
        edges: vec![0.0, 1.5],
        closed: Closed::Left,
    };
    let s = case.run(&request(edges, counts(2))).unwrap();
    assert_eq!(
        s.other_states,
        BTreeMap::from([("censored".to_string(), 1), ("missing".to_string(), 1)])
    );
    let reasons: Vec<(usize, &str)> = s
        .excluded
        .iter()
        .map(|e| (e.source_row, e.reason.as_str()))
        .collect();
    assert_eq!(
        reasons,
        vec![
            (4, "no dose at or before the record (time after dose)"),
            (5, "outside the declared bin edges")
        ]
    );
    let bins = &s.strata[0].bins;
    assert_eq!(bins.len(), 1);
    assert_eq!(
        (bins[0].lower, bins[0].upper, bins[0].records),
        (0.0, 1.5, 4)
    );
    // Equal-count bins split the six records' x at their type 7 quantiles.
    let s = counts_case()
        .run(&request(
            CategoricalBinning::EqualCount { bins: 2 },
            counts(2),
        ))
        .unwrap();
    let records: usize = s.strata[0].bins.iter().map(|b| b.records).sum();
    assert_eq!(records, 6);
    // Nothing observed to compare is refused.
    let mut empty = counts_case();
    for r in &mut empty.records {
        r.state = PredictionRecordState::Missing;
    }
    assert_eq!(
        empty.run(&request(distinct(), counts(2))).unwrap_err(),
        "the endpoint `DV` has no observed record to check"
    );
}

#[test]
fn strata_are_checked_apart() {
    let mut case = counts_case();
    for (i, name) in ["a", "a", "b", "b", "a", "b"].iter().enumerate() {
        case.strata.insert(case.records[i].key(), (*name).into());
    }
    let s = case.run(&request(distinct(), counts(2))).unwrap();
    let names: Vec<&str> = s.strata.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, vec!["a", "b"]);
    // Stratum a holds values 0, 1 at x = 1 and 0 at x = 2.
    assert_eq!(s.strata[0].bins[0].observed_counts, vec![1, 1, 0]);
    assert_eq!(s.strata[0].bins[1].observed_counts, vec![1, 0, 0]);
    assert_eq!(s.strata[1].bins[0].observed_counts, vec![0, 0, 2]);
}

#[test]
fn every_problem_of_a_request_is_named() {
    let mut r = request(
        CategoricalBinning::Edges {
            edges: vec![2.0, 1.0],
            closed: Closed::Right,
        },
        Categories::Levels {
            levels: vec![1.0, 1.0],
        },
    );
    r.schema_version = "x".into();
    r.interval = 0.0;
    r.minimum_records = 0;
    r.design_assumptions = "".into();
    r.statistic = CategoricalStatistic::AtLeast;
    r.select = Some(RecordSelection {
        doses: Some(DoseNumber::Range {
            from: 3,
            to: Some(1),
        }),
        ..Default::default()
    });
    let problems = r.problems();
    for says in [
        "schema_version: expected mantra.categorical-vpc-request/v1alpha1, found x",
        "binning.edges: at least two strictly increasing edges",
        "categories.levels: distinct finite values",
        "statistic: at_least reads ordered categories; declare the levels ascending",
        "interval: 0 is not in (0, 1)",
        "minimum_records: at least one",
        "design_assumptions: say what the simulations assume of dosing, sampling and dropout",
        "select.doses: `from` 3 is after `to` 1",
    ] {
        assert!(problems.iter().any(|p| p == says), "{says}: {problems:?}");
    }
    assert_eq!(problems.len(), 8, "{problems:?}");
    assert!(counts_case()
        .run(&r)
        .unwrap_err()
        .starts_with("the categorical VPC request is invalid: schema_version"));

    let one = |binning: CategoricalBinning, categories: Categories| {
        request(binning, categories).problems()
    };
    assert_eq!(
        one(CategoricalBinning::EqualCount { bins: 0 }, counts(0)),
        vec![
            "binning.bins: at least one bin",
            "categories.maximum: at least one"
        ]
    );
    assert_eq!(
        one(
            distinct(),
            Categories::Levels {
                levels: vec![f64::NAN]
            }
        ),
        vec![
            "categories.levels: at least two",
            "categories.levels: distinct finite values"
        ]
    );
    assert_eq!(
        one(
            CategoricalBinning::Binless {
                method: CategoricalSmoother::KernelProportion {
                    bandwidth: Bandwidth::Value { h: -1.0 }
                },
                grid_points: 1
            },
            counts(1)
        ),
        vec![
            "binning.grid_points: at least two",
            "binning.method.bandwidth: -1 is not positive"
        ]
    );
    assert_eq!(
        one(
            CategoricalBinning::Binless {
                method: CategoricalSmoother::PenalizedMultinomialLogit {
                    coefficients: 3,
                    lambda: LogitLambda::Aic { candidates: vec![] }
                },
                grid_points: 5
            },
            counts(1)
        ),
        vec![
            "binning.method.coefficients: a cubic P-spline needs at least four",
            "binning.method.lambda.candidates: at least one"
        ]
    );
    assert_eq!(
        one(
            CategoricalBinning::Binless {
                method: CategoricalSmoother::PenalizedMultinomialLogit {
                    coefficients: 4,
                    lambda: LogitLambda::Value { lambda: -2.0 }
                },
                grid_points: 5
            },
            counts(1)
        ),
        vec!["binning.method.lambda: every smoothing parameter finite and at least zero"]
    );
    // The binned forms are a continuous check's binning; a binless one has none.
    assert_eq!(
        CategoricalBinning::EqualCount { bins: 3 }.binned(),
        Some(Binning::EqualCount { bins: 3 })
    );
    assert_eq!(
        CategoricalBinning::Edges {
            edges: vec![0.0, 1.0],
            closed: Closed::Right
        }
        .binned(),
        Some(Binning::Edges {
            edges: vec![0.0, 1.0],
            closed: Closed::Right
        })
    );
}

// --- Binless: kernel proportions ---------------------------------------------------------------

fn kernel(bandwidth: Bandwidth, grid_points: usize) -> CategoricalBinning {
    CategoricalBinning::Binless {
        method: CategoricalSmoother::KernelProportion { bandwidth },
        grid_points,
    }
}

/// Five records at x = 0 .. 4 (counts 0, 1, 1, 2, 0) in three replicates.
fn binless_case() -> Case {
    Case::new(
        &[0.0, 1.0, 2.0, 3.0, 4.0],
        &[0.0, 1.0, 1.0, 2.0, 0.0],
        &[vec![0.0; 5], vec![1.0; 5], vec![0.0, 1.0, 2.0, 2.0, 2.0]],
    )
}

#[test]
fn a_wide_kernel_gives_every_grid_point_the_strata_proportions() {
    let s = binless_case()
        .run(&request(kernel(Bandwidth::Value { h: 1e6 }, 3), counts(2)))
        .unwrap();
    let binless = s.strata[0].binless.as_ref().unwrap();
    assert!(s.strata[0].bins.is_empty());
    assert_eq!(binless.smoothing.method, "kernel_proportion");
    assert_eq!(binless.smoothing.bandwidth, Some(1e6));
    assert_eq!(binless.observed_counts, vec![2, 2, 1]);
    assert_eq!((binless.records, binless.simulated_expected), (5, 15));
    let xs: Vec<f64> = binless.points.iter().map(|p| p.x).collect();
    assert_eq!(xs, vec![0.0, 2.0, 4.0]);
    let reps = [
        vec![1.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.2, 0.2, 0.6],
    ];
    for point in &binless.points {
        assert!(close(point.effective_records.unwrap(), 5.0, 1e-9));
        assert_eq!(point.observed_undefined, None);
        for (c, (p, want)) in point.proportions.iter().zip([0.4, 0.4, 0.2]).enumerate() {
            assert!(close(p.observed.unwrap(), want, 1e-9));
            let (lower, median, upper) = across(&reps, c);
            assert!(close(p.median.unwrap(), median, 1e-9));
            assert!(close(p.lower.unwrap(), lower, 1e-9));
            assert!(close(p.upper.unwrap(), upper, 1e-9));
        }
    }
}

#[test]
fn a_narrow_kernel_reads_each_record_alone_and_holds_the_effective_minimum() {
    let case = binless_case();
    let s = case
        .run(&request(kernel(Bandwidth::Value { h: 1e-3 }, 5), counts(2)))
        .unwrap();
    let points = &s.strata[0].binless.as_ref().unwrap().points;
    let observed: Vec<Vec<f64>> = points
        .iter()
        .map(|p| p.proportions.iter().map(|q| q.observed.unwrap()).collect())
        .collect();
    assert_eq!(observed[1], vec![0.0, 1.0, 0.0]);
    assert_eq!(observed[3], vec![0.0, 0.0, 1.0]);
    assert!(points.iter().all(|p| p.effective_records == Some(1.0)));
    let mut r = request(kernel(Bandwidth::Value { h: 1e-3 }, 5), counts(2));
    r.minimum_records = 2;
    let s = case.run(&r).unwrap();
    for point in &s.strata[0].binless.as_ref().unwrap().points {
        assert_eq!(
            point.observed_undefined.as_deref(),
            Some("fewer than 2 effective records")
        );
        assert!(point
            .proportions
            .iter()
            .all(|p| p.observed.is_none() && p.defined_replicates == 0));
    }
}

#[test]
fn silvermans_bandwidth_and_a_single_x_stratum() {
    let s = binless_case()
        .run(&request(kernel(Bandwidth::Silverman, 3), counts(2)))
        .unwrap();
    // x = 0 .. 4: sd sqrt(2.5), IQR (type 7) 2, so the spread is 2 / 1.34.
    let want = 0.9 * (2.0_f64 / 1.34).min(2.5_f64.sqrt()) * mantra_types::math::powf(5.0, -0.2);
    let h = s.strata[0]
        .binless
        .as_ref()
        .unwrap()
        .smoothing
        .bandwidth
        .unwrap();
    assert!(close(h, want, 1e-12), "{h} {want}");
    let one_x = Case::new(&[2.0, 2.0], &[0.0, 1.0], &[vec![0.0, 0.0], vec![1.0, 1.0]]);
    let error = one_x
        .run(&request(kernel(Bandwidth::Silverman, 3), counts(2)))
        .unwrap_err();
    assert_eq!(
        error,
        "stratum `all`: Silverman's bandwidth is zero: every x is the same; declare one"
    );
    let s = one_x
        .run(&request(kernel(Bandwidth::Value { h: 1.0 }, 3), counts(2)))
        .unwrap();
    let points = &s.strata[0].binless.as_ref().unwrap().points;
    assert_eq!(points.len(), 1);
    assert_eq!(points[0].proportions[0].observed, Some(0.5));
    assert_eq!(points[0].proportions[0].median, Some(0.5));
}

#[test]
fn binless_absent_values_are_counted_and_may_refuse_the_check() {
    let mut case = binless_case();
    case.set(2, 0, SimulatedValue::Absent);
    let s = case
        .run(&request(kernel(Bandwidth::Value { h: 1e6 }, 2), counts(2)))
        .unwrap();
    assert_eq!(s.strata[0].binless.as_ref().unwrap().simulated_absent, 1);
    assert!(s
        .notes
        .iter()
        .any(|n| n.starts_with("1 simulated values absent")));
    let mut r = request(kernel(Bandwidth::Value { h: 1e6 }, 2), counts(2));
    r.failure_policy = FailurePolicy::Refuse;
    assert_eq!(
        case.run(&r).unwrap_err(),
        "stratum `all`: 1 simulated values are absent and the failure policy refuses the check"
    );
    let mut case = binless_case();
    case.set(2, 1, SimulatedValue::Value(0.5));
    let error = case
        .run(&request(kernel(Bandwidth::Value { h: 1.0 }, 2), counts(2)))
        .unwrap_err();
    assert_eq!(
        error,
        "stratum `all`: the simulated value of subject s2 source row 2 in replicate 1: the value 0.5 is not a count"
    );
}

// --- Binless: the penalized multinomial logit --------------------------------------------------

fn logit(coefficients: usize, lambda: LogitLambda) -> CategoricalBinning {
    CategoricalBinning::Binless {
        method: CategoricalSmoother::PenalizedMultinomialLogit {
            coefficients,
            lambda,
        },
        grid_points: 3,
    }
}

/// One record of each category at each of x = 0 .. 4; replicates balanced, all 0 and all 1.
fn balanced() -> Case {
    let xs: Vec<f64> = (0..10).map(|i| (i / 2) as f64).collect();
    let ys: Vec<f64> = (0..10).map(|i| (i % 2) as f64).collect();
    Case::new(&xs, &ys, &[ys.clone(), vec![0.0; 10], vec![1.0; 10]])
}

#[test]
fn a_balanced_design_fits_one_half_everywhere_and_one_category_fits_certainty() {
    let s = balanced()
        .run(&request(
            logit(4, LogitLambda::Value { lambda: 1.0 }),
            counts(1),
        ))
        .unwrap();
    let binless = s.strata[0].binless.as_ref().unwrap();
    let smoothing = &binless.smoothing;
    assert_eq!(smoothing.method, "penalized_multinomial_logit");
    assert_eq!(
        (smoothing.coefficients, smoothing.lambda),
        (Some(4), Some(1.0))
    );
    // The fit is the start: shares one half at every x, the likelihood 10 ln 2, no penalty.
    let score = &smoothing.criterion[0];
    let nll = 10.0 * std::f64::consts::LN_2;
    assert!(close(score.negative_log_likelihood.unwrap(), nll, 1e-12));
    assert!(close(score.objective.unwrap(), nll, 1e-12));
    assert_eq!(score.newton_steps, Some(0));
    assert!(score.absent_categories.is_empty());
    let edf = score.edf.unwrap();
    assert!(edf > 2.0 && edf <= 4.0 + 1e-9, "{edf}");
    assert!(close(score.aic.unwrap(), 2.0 * nll + 2.0 * edf, 1e-12));
    // Replicate 0 refits the balanced records; replicates 1 and 2 have one category each.
    assert_eq!(smoothing.replicate_objectives.len(), 3);
    assert!(close(
        smoothing.replicate_objectives[0].unwrap(),
        nll,
        1e-12
    ));
    assert_eq!(smoothing.replicate_objectives[1], Some(0.0));
    assert_eq!(smoothing.replicate_objectives[2], Some(0.0));
    for point in &binless.points {
        let p = &point.proportions;
        assert!(close(p[0].observed.unwrap(), 0.5, 1e-12));
        assert!(close(p[1].observed.unwrap(), 0.5, 1e-12));
        // Replicate shares of category 0: 1/2, 1, 0.
        assert!(close(p[0].median.unwrap(), 0.5, 1e-12));
        assert!(close(p[0].lower.unwrap(), 0.25, 1e-12));
        assert!(close(p[0].upper.unwrap(), 0.75, 1e-12));
        assert_eq!(p[0].defined_replicates, 3);
    }
}

#[test]
fn the_aic_prefers_the_smoother_fit_of_equal_likelihood_and_says_it_chose_an_end() {
    let s = balanced()
        .run(&request(
            logit(
                4,
                LogitLambda::Aic {
                    candidates: vec![0.1, 10.0, 1000.0],
                },
            ),
            counts(1),
        ))
        .unwrap();
    let smoothing = &s.strata[0].binless.as_ref().unwrap().smoothing;
    let edf: Vec<f64> = smoothing.criterion.iter().map(|c| c.edf.unwrap()).collect();
    // One likelihood at every candidate; the edf falls as the penalty grows.
    assert!(edf[0] > edf[1] && edf[1] > edf[2], "{edf:?}");
    assert_eq!(smoothing.lambda, Some(1000.0));
    assert!(s.notes.contains(
        &"all: AIC chose lambda 1000, the greatest candidate; a wider range may choose another"
            .to_string()
    ));
}

#[test]
fn a_category_with_no_record_has_probability_zero_and_is_named() {
    let s = balanced()
        .run(&request(
            logit(4, LogitLambda::Value { lambda: 1.0 }),
            counts(2),
        ))
        .unwrap();
    let binless = s.strata[0].binless.as_ref().unwrap();
    assert_eq!(
        binless.smoothing.criterion[0].absent_categories,
        vec![">= 2".to_string()]
    );
    for point in &binless.points {
        assert_eq!(point.proportions[2].observed, Some(0.0));
        assert_eq!(point.proportions[2].median, Some(0.0));
    }
}

/// Category 0 below x = 10 and 1 from it, at x = 0 .. 19: separated along a line.
fn separated() -> Case {
    let xs: Vec<f64> = (0..20).map(f64::from).collect();
    let ys: Vec<f64> = (0..20).map(|i| f64::from(u8::from(i >= 10))).collect();
    Case::new(&xs, &ys, &[ys.clone(), ys.clone()])
}

#[test]
fn separated_records_fail_the_fit_by_name_on_either_side() {
    let s = separated()
        .run(&request(
            logit(6, LogitLambda::Value { lambda: 1.0 }),
            counts(1),
        ))
        .unwrap();
    let binless = s.strata[0].binless.as_ref().unwrap();
    let failure = binless.smoothing.criterion[0].failure.clone().unwrap();
    assert!(failure.contains("separate the categories"), "{failure}");
    for point in &binless.points {
        assert_eq!(point.observed_undefined.as_deref(), Some(failure.as_str()));
        assert!(point
            .proportions
            .iter()
            .all(|p| p.observed.is_none() && p.defined_replicates == 0));
    }
    let failed: Vec<usize> = binless
        .smoothing
        .failed_fits
        .iter()
        .map(|f| f.replicate)
        .collect();
    assert_eq!(failed, vec![0, 1]);
    assert_eq!(binless.smoothing.replicate_objectives, vec![None, None]);
    assert!(s
        .notes
        .iter()
        .any(|n| n.starts_with("all: 2 replicate fits failed (")
            && n.ends_with("they stay in the replicate count and are left out of the intervals")));
    // Chosen by the AIC, no candidate fits, and the check is refused.
    let error = separated()
        .run(&request(
            logit(
                6,
                LogitLambda::Aic {
                    candidates: vec![1.0],
                },
            ),
            counts(1),
        ))
        .unwrap_err();
    assert!(
        error.starts_with(
            "stratum `all`: no candidate smoothing parameter fits the observed records: "
        ) && error.contains("separate the categories"),
        "{error}"
    );
}

#[test]
fn too_few_records_or_one_x_value_leave_the_logit_undefined_or_refused() {
    let mut r = request(logit(4, LogitLambda::Value { lambda: 1.0 }), counts(1));
    r.minimum_records = 11;
    let s = balanced().run(&r).unwrap();
    let binless = s.strata[0].binless.as_ref().unwrap();
    assert_eq!(
        binless.smoothing.criterion[0].failure.as_deref(),
        Some("fewer than 11 observed records")
    );
    assert_eq!(
        binless.smoothing.replicate_objectives,
        vec![None, None, None]
    );
    assert!(binless
        .points
        .iter()
        .all(|p| p.observed_undefined.as_deref() == Some("fewer than 11 observed records")));
    let one_x = Case::new(&[2.0, 2.0], &[0.0, 1.0], &[vec![0.0, 1.0], vec![1.0, 0.0]]);
    assert_eq!(
        one_x
            .run(&request(logit(4, LogitLambda::Value { lambda: 1.0 }), counts(1)))
            .unwrap_err(),
        "stratum `all`: a binless categorical fit needs at least two distinct x values in the stratum"
    );
}
