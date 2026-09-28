//! End-to-end derived-metric requests (issue #64 stage 1) against closed-form solutions computed
//! here independently of any production formula: the one-compartment oral (Bateman) trajectory
//! `C(t) = D*Ka/(V*(Ka-k)) * (exp(-k t) - exp(-Ka t))` with `k = CL/V`.

use mantra_data::compile_event_document;
use mantra_engine::derived_metrics::{
    compute_derived_metrics, BoundaryConvention, CrossingDirection, DerivedMetricReport,
    DerivedMetricRequest, EndpointTarget, EventSide, IndividualEffectSource, MetricKind,
    MetricSpec, MetricStatus, NumericsPolicy, PopulationSpec, SampleInterpolation, Scale,
    TiePolicy, TrajectorySpec, Window, DERIVED_METRIC_REQUEST_SCHEMA,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::SemanticId;

const DOSE: f64 = 100.0;
const CL: f64 = 4.0;
const V: f64 = 20.0;
const KA: f64 = 1.2;

fn fixture() -> (
    ExecutableModelPlan,
    mantra_data::SegmentedPopulation,
    String,
) {
    let package = load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
    .package;
    let hash = package.semantic_hash().unwrap();
    let model = package.compile().unwrap();
    let document = mantra_data::load_event_document(include_bytes!(
        "../../../fixtures/one_compartment_oral.events.json"
    ))
    .unwrap()
    .document;
    (model, compile_event_document(&document).unwrap(), hash)
}

fn conc(t: f64) -> f64 {
    let k = CL / V;
    DOSE * KA / (V * (KA - k)) * ((-k * t).exp() - (-KA * t).exp())
}

fn auc(t: f64) -> f64 {
    let k = CL / V;
    DOSE * KA / (V * (KA - k)) * ((1.0 - (-k * t).exp()) / k - (1.0 - (-KA * t).exp()) / KA)
}

fn request(metrics: Vec<(&str, MetricKind)>, end: f64) -> DerivedMetricRequest {
    DerivedMetricRequest {
        schema_version: DERIVED_METRIC_REQUEST_SCHEMA.into(),
        target: EndpointTarget {
            endpoint: SemanticId("DV".into()),
            scale: None,
        },
        trajectory: TrajectorySpec::ContinuousPrediction {
            window: Window { start: 0.0, end },
            event_side: Some(EventSide::After),
        },
        metrics: metrics
            .into_iter()
            .map(|(id, kind)| MetricSpec {
                id: id.into(),
                kind,
            })
            .collect(),
        population: PopulationSpec::Typical,
        numerics: NumericsPolicy::default(),
        regimen: None,
    }
}

fn run(request: &DerivedMetricRequest) -> DerivedMetricReport {
    let (model, population, hash) = fixture();
    compute_derived_metrics(
        &model,
        &population,
        request,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap()
}

fn metric<'a>(
    report: &'a DerivedMetricReport,
    subject: usize,
    id: &str,
) -> &'a mantra_engine::derived_metrics::MetricResult {
    report.results[subject]
        .metrics
        .iter()
        .find(|m| m.id == id)
        .unwrap()
}

#[test]
fn finite_window_auc_cmax_tmax_match_the_closed_form_oral_solution() {
    let report = run(&request(
        vec![
            ("auc", MetricKind::Integral),
            ("cmax", MetricKind::Maximum),
            (
                "tmax",
                MetricKind::TimeOfMaximum {
                    tie: TiePolicy::First,
                },
            ),
            ("twa", MetricKind::TimeWeightedAverage),
        ],
        24.0,
    ));
    let k = CL / V;
    let tmax = (KA / k).ln() / (KA - k);
    for subject in 0..report.results.len() {
        let auc_result = metric(&report, subject, "auc");
        assert_eq!(auc_result.status, MetricStatus::Ok);
        assert!((auc_result.value.unwrap() - auc(24.0)).abs() < 1e-6);
        assert!(auc_result.certificate.evaluations > 0);
        assert_eq!(auc_result.certificate.discontinuities_considered, vec![0.0]);
        assert!((metric(&report, subject, "cmax").value.unwrap() - conc(tmax)).abs() < 1e-9);
        let tmax_result = metric(&report, subject, "tmax");
        assert!((tmax_result.time.unwrap() - tmax).abs() < 1e-5);
        assert!((metric(&report, subject, "twa").value.unwrap() - auc(24.0) / 24.0).abs() < 1e-7);
    }
}

#[test]
fn crossings_and_durations_match_an_independent_bisection() {
    let report = run(&request(
        vec![
            (
                "rise",
                MetricKind::FirstCrossing {
                    threshold: 2.0,
                    direction: CrossingDirection::Rising,
                },
            ),
            (
                "fall",
                MetricKind::FirstCrossing {
                    threshold: 2.0,
                    direction: CrossingDirection::Falling,
                },
            ),
            (
                "above",
                MetricKind::DurationAbove {
                    threshold: 2.0,
                    boundary: BoundaryConvention::Strict,
                },
            ),
            (
                "below",
                MetricKind::DurationBelow {
                    threshold: 2.0,
                    boundary: BoundaryConvention::Strict,
                },
            ),
            (
                "never",
                MetricKind::FirstCrossing {
                    threshold: 50.0,
                    direction: CrossingDirection::Either,
                },
            ),
        ],
        24.0,
    ));
    let k = CL / V;
    let tmax = (KA / k).ln() / (KA - k);
    let bisect = |mut lo: f64, mut hi: f64| {
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if (conc(mid) - 2.0) * (conc(lo) - 2.0) <= 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        0.5 * (lo + hi)
    };
    let (rise, fall) = (bisect(0.0, tmax), bisect(tmax, 24.0));
    assert!((metric(&report, 0, "rise").time.unwrap() - rise).abs() < 1e-8);
    assert!((metric(&report, 0, "fall").time.unwrap() - fall).abs() < 1e-8);
    assert!((metric(&report, 0, "above").value.unwrap() - (fall - rise)).abs() < 1e-8);
    assert!((metric(&report, 0, "below").value.unwrap() - (24.0 - (fall - rise))).abs() < 1e-8);
    assert_eq!(metric(&report, 0, "never").status, MetricStatus::NoCrossing);
}

#[test]
fn a_window_edge_on_a_dose_requires_an_explicit_event_side() {
    let (model, population, hash) = fixture();
    let mut request = request(vec![("auc", MetricKind::Integral)], 24.0);
    request.trajectory = TrajectorySpec::ContinuousPrediction {
        window: Window {
            start: 0.0,
            end: 24.0,
        },
        event_side: None,
    };
    let error = compute_derived_metrics(
        &model,
        &population,
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("event_side"), "{error}");
}

#[test]
fn continuous_and_sampled_extrema_differ_and_are_labelled_apart() {
    let mut sampled = request(
        vec![
            ("cmax", MetricKind::Maximum),
            (
                "tmax",
                MetricKind::TimeOfMaximum {
                    tie: TiePolicy::First,
                },
            ),
        ],
        24.0,
    );
    sampled.trajectory = TrajectorySpec::SampledPrediction {
        times: vec![0.5, 4.0, 8.0, 24.0],
        interpolation: SampleInterpolation::LinearTrapezoid,
        event_side: Some(EventSide::After),
    };
    let sampled_report = run(&sampled);
    let continuous_report = run(&request(vec![("cmax", MetricKind::Maximum)], 24.0));
    let sampled_cmax = metric(&sampled_report, 0, "cmax").value.unwrap();
    let continuous_cmax = metric(&continuous_report, 0, "cmax").value.unwrap();
    assert!((sampled_cmax - conc(4.0)).abs() < 1e-9, "a sample extremum");
    assert!(continuous_cmax > sampled_cmax + 1e-3);
    assert_eq!(metric(&sampled_report, 0, "tmax").time, Some(4.0));
    assert!(matches!(
        sampled_report.provenance.trajectory_semantics,
        TrajectorySpec::SampledPrediction { .. }
    ));
    assert_eq!(
        metric(&sampled_report, 0, "cmax")
            .certificate
            .termination_reason,
        "sample_extremum"
    );
}

#[test]
fn an_explicit_scale_multiplies_the_trajectory_and_states_its_unit() {
    let mut scaled = request(
        vec![("auc", MetricKind::Integral), ("cmax", MetricKind::Maximum)],
        24.0,
    );
    scaled.target.scale = Some(Scale {
        factor: 1000.0,
        output_unit: "ug/L".into(),
    });
    let report = run(&scaled);
    assert!((metric(&report, 0, "auc").value.unwrap() - 1000.0 * auc(24.0)).abs() < 1e-3);
    assert_eq!(report.scale.as_ref().unwrap().output_unit, "ug/L");
}

#[test]
fn an_explicit_individual_eta_moves_the_trajectory_the_typical_one_does_not() {
    let (model, population, hash) = fixture();
    let typical = run(&request(vec![("auc", MetricKind::Integral)], 24.0));
    let mut individual = request(vec![("auc", MetricKind::Integral)], 24.0);
    individual.population = PopulationSpec::Individual {
        source: IndividualEffectSource::Explicit {
            eta: vec![0.0, 0.0, 0.0],
        },
    };
    let zero = compute_derived_metrics(
        &model,
        &population,
        &individual,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap();
    assert_eq!(
        metric(&typical, 0, "auc").value,
        metric(&zero, 0, "auc").value
    );

    // ETA_CL = ln 2 doubles clearance: k = 2 CL / V.
    individual.population = PopulationSpec::Individual {
        source: IndividualEffectSource::Explicit {
            eta: vec![2.0_f64.ln(), 0.0, 0.0],
        },
    };
    let moved = compute_derived_metrics(
        &model,
        &population,
        &individual,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap();
    let k = 2.0 * CL / V;
    let expected = DOSE * KA / (V * (KA - k))
        * ((1.0 - (-k * 24.0).exp()) / k - (1.0 - (-KA * 24.0).exp()) / KA);
    assert!((metric(&moved, 0, "auc").value.unwrap() - expected).abs() < 1e-6);
}

#[test]
fn later_stage_layers_are_explicit_unsupported_errors_not_silent_fallbacks() {
    let (model, population, hash) = fixture();
    let mut draws = request(vec![("auc", MetricKind::Integral)], 24.0);
    draws.population = PopulationSpec::Population {
        draws: 10,
        quantiles: vec![0.5],
        seed: Some(1),
    };
    let mut uncertainty = request(vec![("auc", MetricKind::Integral)], 24.0);
    uncertainty.population = PopulationSpec::ParameterUncertainty {
        variability_draws: 5,
        quantiles: vec![],
        seed: None,
    };
    let mut regimen = request(vec![("auc", MetricKind::Integral)], 24.0);
    regimen.regimen = Some(mantra_engine::derived_metrics::PeriodicRegimen {
        cycle: vec![],
        period: 12.0,
        burn_in: mantra_engine::derived_metrics::BurnInPolicy::FixedCycles { count: 3 },
    });
    for bad in [draws, uncertainty, regimen] {
        let error =
            compute_derived_metrics(&model, &population, &bad, &RuntimePolicy::default(), &hash)
                .unwrap_err()
                .to_string();
        assert!(error.contains("not implemented"), "{error}");
    }
}

#[test]
fn reports_are_bitwise_identical_across_thread_counts_and_carry_provenance() {
    let (model, population, hash) = fixture();
    let request = request(
        vec![("auc", MetricKind::Integral), ("cmax", MetricKind::Maximum)],
        24.0,
    );
    let policy = |threads| RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    let one = compute_derived_metrics(&model, &population, &request, &policy(1), &hash).unwrap();
    let four = compute_derived_metrics(&model, &population, &request, &policy(4), &hash).unwrap();
    assert_eq!(one.results, four.results);
    assert_eq!(one.request_hash, four.request_hash);
    assert_eq!(one.scenario_fingerprint, four.scenario_fingerprint);
    assert_eq!(one.model_hash, hash);
    assert_eq!(one.provenance.threads, 1);
    assert_eq!(four.provenance.threads, 4);
}

#[test]
fn changing_only_the_request_never_changes_the_model_or_scenario_provenance() {
    let a = run(&request(vec![("auc", MetricKind::Integral)], 24.0));
    let b = run(&request(vec![("cmax", MetricKind::Maximum)], 12.0));
    assert_eq!(a.model_hash, b.model_hash);
    assert_eq!(a.scenario_fingerprint, b.scenario_fingerprint);
    assert_ne!(a.request_hash, b.request_hash);
}

#[test]
fn a_request_document_round_trips_and_rejects_unknown_metric_fields() {
    let json = r#"{
        "schema_version": "mantra.derived-metric-request/v1alpha1",
        "target": {"endpoint": "DV"},
        "trajectory": {"kind": "continuous_prediction",
                       "window": {"start": 0.0, "end": 24.0}, "event_side": "after"},
        "metrics": [{"id": "tmax", "kind": "time_of_maximum", "tie": "first"}]
    }"#;
    let parsed: DerivedMetricRequest = serde_json::from_str(json).unwrap();
    assert_eq!(parsed.population, PopulationSpec::Typical);
    assert_eq!(
        parsed.metrics[0].kind,
        MetricKind::TimeOfMaximum {
            tie: TiePolicy::First
        }
    );
    let again: DerivedMetricRequest =
        serde_json::from_str(&serde_json::to_string(&parsed).unwrap()).unwrap();
    assert_eq!(parsed, again);

    let bad = json.replace(r#""tie": "first""#, r#""tie": "first", "bogus": 1"#);
    assert!(serde_json::from_str::<DerivedMetricRequest>(&bad).is_err());
    let unknown_kind = json.replace("time_of_maximum", "auc_infinity");
    assert!(serde_json::from_str::<DerivedMetricRequest>(&unknown_kind).is_err());
}
